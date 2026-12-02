# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information
"""A bounded, two-cache home for KOSMOS MoE saved state (proof of concept).

The tiers nest: ``all = xp + (g, a)``. The pool splits a training call's saved state into two
fixed-size block classes:

- the **xp cache**: ``xp_blocks`` blocks, each one call's floor at the pool's rows: ``xp``, ``y`` and
  the route record (what tier ``xp`` keeps). A call always gets one; it is never evicted. Without
  ``xp_blocks`` the cache grows: a call that finds every block in use gets a new one, also during
  CUDA graph capture (the block then belongs to the graphs). Each block is its own allocation, so
  growing never moves a block a captured graph uses. The count reaches the schedule's peak of live
  calls in the first step (or in the warm-up and capture of ``make_graphed_callables``) and stays.
- the **ga cache**: ``ga_blocks`` blocks, each one call's ``g`` and ``a``. A call gets one if one is
  free, else (``evict="lru"``) it takes the least recently acquired one; the evicted call falls back
  to tier ``xp``. With ``evict="none"`` a call that finds the ga cache full keeps ``xp`` itself.

Every block is sized for the pool's rows (the capacity by default), so any call fits one block and
the layout never depends on routing: the saved state is bounded by
``xp_blocks * floor_bytes + ga_blocks * ga_bytes`` whatever the routing or the forward / backward
order, and the worst a call degrades to is ``xp`` (a local GEMM1 recompute), never ``none`` (the
backward sending the tokens again). Which calls keep ``all`` is a function of the call order and the
block counts only, so it is the same on every EP rank and the same at every replay of a captured
schedule.

**Lifetime.** The buffers a call hands to autograd are tensors whose storage holds a lease on its
blocks: the lease is returned when autograd frees the saved tensors (after the backward, when the
graph is dropped, or when a saved-tensor hook such as checkpointing or offload packs them away). No
hook, callback or explicit free is needed, and a forward whose backward never runs leaves nothing
held.

**Eviction.** KOSMOS's backward reads the tier its forward kept from the route record's header
(int32 word 0: 2 all, 1 xp, 0 nothing), and both tiers 1 and 2 keep ``xp``. Evicting a call's
``g``/``a`` enqueues a one-word ``clamp(max=1)`` of that call's header on the current stream, ahead of
the forward that reuses the block: its backward then recomputes GEMM1 from its own ``xp``, with the
same results (KOSMOS's tiers are bit for bit equal). The clamp is an ordinary stream op: capturable.

**CUDA graphs.** Blocks a capture takes leave the eager free lists for good (like the caching
allocator's graph-private pool): a graph replays writes into them whatever the host-side pool
believes, so eager calls must never get them. Captures reuse among themselves, as captured graphs
replay in capture order. :meth:`SavedStatePool.release_graph_blocks` gives them back once the graphs
are gone.
"""

import threading
import warnings
from collections import OrderedDict
from typing import Dict, List, Optional

import torch

__all__ = ["SavedStatePool"]

_ALIGN = 256
_ROW = 256
# KOSMOS route record: int32 header word 0 is the tier the forward kept (moe_fwd_dev.cuh,
# ROUTE_HDR_KEPT)
_ROUTE_HDR_KEPT = 0


def _align(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


class _View:
    """A ``__cuda_array_interface__`` over ``nbytes`` at ``ptr`` whose tensor's storage keeps
    ``lease`` alive: the lease dies with the last tensor (or view of one) made from it."""

    __slots__ = ("__cuda_array_interface__", "lease")

    def __init__(self, ptr: int, nbytes: int, lease):
        self.lease = lease
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
            "stream": None,
        }


class _Lease:
    """One training call's blocks. Returned to the pool when the last tensor over them dies."""

    __slots__ = ("pool", "serial", "xp", "ga", "graph", "__weakref__")

    def __init__(self, pool, serial: int, xp: int, ga: Optional[int], graph: bool):
        self.pool = pool
        self.serial = serial
        self.xp = xp
        self.ga = ga
        self.graph = graph

    def __del__(self):
        try:
            self.pool._release(self)
        except Exception:  # pylint: disable=broad-except
            # interpreter shutdown: the pool's slabs go with it
            pass


class SavedStatePool:
    """The saved state of the KOSMOS MoE calls of one configuration (one instance), in two caches
    shared by every layer that passes it to :func:`kosmos_moe`.

    Parameters
    ----------
    xp_blocks : int, optional
        A fixed xp cache: saved states that may be live at once (layers x microbatches in flight on
        this GPU). A call that finds every block in use raises (on every rank alike: it depends on
        the call order only). Default: the cache grows to the schedule's peak of live calls (see the
        module docstring); nothing to size.
    ga_blocks : int, optional
        A fixed ga cache: calls that may hold ``g`` and ``a`` (tier ``all``) at once. Default: as
        many as ``budget_bytes`` allows; without a budget, as many as the xp cache has (every call
        keeps ``all``).
    budget_bytes : int, optional
        With ``ga_blocks`` None: the ga cache grows only while both caches together stay within it,
        and only after the first step (until then every call keeps ``xp``, so the xp cache finds its
        size first). The xp cache is never limited by it (the floor is always kept); with a fixed
        ``xp_blocks`` that does not fit, raises.
    rows : int, optional
        Rows every block is sized for (default: the instance's capacity). A call whose busiest rank
        receives more keeps nothing (KOSMOS status bit 32); calls over the capacity run in rounds
        and keep nothing whatever this is.
    evict : {"lru", "none"}
        ``"lru"``: a call that finds the ga cache full takes the least recently acquired block (the
        most recent calls keep ``all``: best when backwards run last-in first-out, as layers do).
        ``"none"``: it keeps ``xp`` (the earliest calls keep ``all``: best when backwards run
        first-in first-out, as 1F1B microbatches do).
    """

    def __init__(
        self,
        xp_blocks: Optional[int] = None,
        ga_blocks: Optional[int] = None,
        *,
        budget_bytes: Optional[int] = None,
        rows: Optional[int] = None,
        evict: str = "lru",
    ):
        if xp_blocks is not None and xp_blocks < 1:
            raise ValueError(f"xp_blocks must be >= 1, got {xp_blocks}")
        if ga_blocks is not None and ga_blocks < 0:
            raise ValueError(f"ga_blocks must be >= 0, got {ga_blocks}")
        if xp_blocks is not None and ga_blocks is not None and ga_blocks > xp_blocks:
            raise ValueError(f"ga_blocks must be in [0, xp_blocks={xp_blocks}], got {ga_blocks}")
        if evict not in ("lru", "none"):
            raise ValueError(f"evict must be 'lru' or 'none', got {evict!r}")
        self.fixed_xp = xp_blocks
        self.fixed_ga = ga_blocks
        self.budget_bytes = budget_bytes
        self.rows = rows
        self.evict = evict
        self.inst = None
        self._settled = False  # no call has been live at some point since the first one
        self._lock = threading.RLock()
        self._serial = 0
        self.stats: Dict[str, int] = {}
        self.reset_stats()

    @property
    def xp_blocks(self) -> int:
        """Blocks in the xp cache now."""
        return len(self._xp_blk) if self.inst is not None else (self.fixed_xp or 0)

    @property
    def ga_blocks(self) -> int:
        """Blocks in the ga cache now."""
        return len(self._ga_blk) if self.inst is not None else (self.fixed_ga or 0)

    # ------------------------------------------------------------------ #
    # binding: sizes; fixed caches are allocated here, growing ones on demand
    # ------------------------------------------------------------------ #
    def bind(self, inst) -> None:
        """Sizes the blocks for ``inst`` (eager: the first call with this pool)."""
        if self.inst is not None:
            if self.inst is not inst:
                raise ValueError(
                    "KOSMOS MoE: a SavedStatePool serves one configuration (one instance); this one"
                    f" is bound to [{self.inst.describe()}], called with [{inst.describe()}]"
                )
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "KOSMOS MoE: a SavedStatePool is set up on its first call, which cannot be"
                " captured in a CUDA graph; make one eager call with the pool before capturing"
            )
        rows = inst.capacity_rows if self.rows is None else -(-int(self.rows) // _ROW) * _ROW
        if not 1 <= rows <= inst.capacity_rows:
            raise ValueError(f"rows must be in [1, capacity_rows={inst.capacity_rows}], got {rows}")
        nb = inst.saved_bytes(rows)
        # floor block: xp | y | route; ga block: g | a (each sub-buffer 256-byte aligned)
        self._fl_off = {"xp": 0}
        self._fl_off["y"] = _align(nb["xp"])
        self._fl_off["route"] = self._fl_off["y"] + _align(nb["y"])
        self.floor_bytes = _align(self._fl_off["route"] + nb["route"])
        self._ga_off = {"g": 0, "a": _align(nb["g"])}
        self.ga_bytes = _align(self._ga_off["a"] + nb["a"])
        self._nb = nb
        self.tier_all = inst.tiers["all"]
        self.tier_xp = inst.tiers["xp"]
        self._device = inst.device
        # blocks; free lists (eager, and graph-private); the ga blocks held (block -> owner) in
        # acquisition order for LRU; per block the event its last eager release recorded
        self._xp_blk: List[torch.Tensor] = []
        self._ga_blk: List[torch.Tensor] = []
        self._xp_free: List[int] = []
        self._ga_free: List[int] = []
        self._xp_gfree: List[int] = []
        self._ga_gfree: List[int] = []
        self._xp_graph = set()
        self._ga_graph = set()
        self._ga_held: "OrderedDict[int, tuple]" = OrderedDict()  # block -> (serial, xp block)
        self._xp_event: Dict[int, torch.cuda.Event] = {}
        self._ga_event: Dict[int, torch.cuda.Event] = {}
        self.rows_ = rows
        self.inst = inst
        m = self.fixed_ga
        if self.fixed_xp is not None:
            n = self.fixed_xp
            if self.budget_bytes is not None and n * self.floor_bytes > self.budget_bytes:
                raise RuntimeError(
                    f"KOSMOS MoE: the xp cache alone ({n} x {self.floor_bytes} bytes) exceeds"
                    f" budget_bytes={self.budget_bytes}: fewer saved states must be live at"
                    " once (activation checkpointing), or the budget raised"
                )
            if m is None:
                m = n
                if self.budget_bytes is not None:
                    m = min(n, (self.budget_bytes - n * self.floor_bytes) // self.ga_bytes)
                self.fixed_ga = m
            for _ in range(n):
                self._xp_free.insert(0, self._new_block(self._xp_blk, self.floor_bytes))
        if m is not None:
            for _ in range(m):
                self._ga_free.insert(0, self._new_block(self._ga_blk, self.ga_bytes))

    def _new_block(self, blocks, nbytes) -> int:
        """Allocates one block (its own allocation: growing never moves another block). Under
        capture it comes from the graph's memory pool; the caller marks it as the graphs'."""
        blocks.append(torch.empty(nbytes, dtype=torch.uint8, device=self._device))
        return len(blocks) - 1

    def _ga_may_grow(self) -> bool:
        if self.fixed_ga is not None:
            return False
        if self.budget_bytes is None:
            return len(self._ga_blk) < len(self._xp_blk)
        if not self._settled:
            # the first step: the xp cache is still finding its size, and the floor comes first
            return False
        total = len(self._xp_blk) * self.floor_bytes + (len(self._ga_blk) + 1) * self.ga_bytes
        return total <= self.budget_bytes

    def _grown(self, kind: str, capturing: bool, graph_set) -> int:
        blocks, nbytes = (
            (self._xp_blk, self.floor_bytes) if kind == "xp" else (self._ga_blk, self.ga_bytes)
        )
        b = self._new_block(blocks, nbytes)
        if capturing:
            graph_set.add(b)
        self.stats["grown_" + kind] += 1
        if kind == "xp" and self._settled:
            warnings.warn(
                f"KOSMOS MoE: SavedStatePool xp cache grew to {len(blocks)} blocks: more calls are"
                " live at once than earlier (the schedule changed, e.g. more microbatches in"
                " flight)",
                stacklevel=4,
            )
        return b

    # ------------------------------------------------------------------ #
    # acquire / release
    # ------------------------------------------------------------------ #
    def _take(self, free, gfree, graph_set, capturing, events) -> Optional[int]:
        if capturing:
            if gfree:
                return gfree.pop()
            if free:
                b = free.pop()
                graph_set.add(b)
                return b
            return None
        if not free:
            return None
        b = free.pop()
        ev = events.pop(b, None)
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        return b

    def _evict_lru(self, capturing: bool) -> Optional[int]:
        """The least recently acquired held ga block of this mode (eager blocks for an eager call,
        graph blocks under capture); its holder's route header clamped to tier xp on the stream."""
        for blk, (_, owner_xp) in self._ga_held.items():
            if (blk in self._ga_graph) == capturing:
                del self._ga_held[blk]
                self._kept_word(owner_xp).clamp_(max=self.tier_xp)
                self.stats["evictions"] += 1
                return blk
        return None

    def _kept_word(self, xp_blk: int) -> torch.Tensor:
        off = self._fl_off["route"]
        word = self._xp_blk[xp_blk][off : off + 4].view(torch.int32)
        return word[_ROUTE_HDR_KEPT : _ROUTE_HDR_KEPT + 1]

    def acquire(self, save: str):
        """The saved state of one training call: tier ``all`` with a ga block, else ``xp``."""
        from ._instance import SavedState  # pylint: disable=import-outside-toplevel

        if save not in ("all", "xp"):
            raise ValueError(f"with a SavedStatePool, save must be 'all' or 'xp', got {save!r}")
        capturing = torch.cuda.is_current_stream_capturing()
        with self._lock:
            xp = self._take(
                self._xp_free, self._xp_gfree, self._xp_graph, capturing, self._xp_event
            )
            if xp is None and self.fixed_xp is None:
                xp = self._grown("xp", capturing, self._xp_graph)
            if xp is None:
                raise RuntimeError(
                    f"KOSMOS MoE: SavedStatePool xp cache exhausted: {self.fixed_xp} saved states"
                    " are live; raise xp_blocks to the layers x microbatches in flight, or leave it"
                    " unset to let the cache grow"
                )
            ga = None
            if save == "all":
                ga = self._take(
                    self._ga_free, self._ga_gfree, self._ga_graph, capturing, self._ga_event
                )
                if ga is None and self._ga_may_grow():
                    ga = self._grown("ga", capturing, self._ga_graph)
                if ga is None and self.evict == "lru":
                    ga = self._evict_lru(capturing)
            self._serial += 1
            lease = _Lease(self, self._serial, xp, ga, capturing)
            if ga is not None:
                self._ga_held[ga] = (lease.serial, xp)
                self.stats["calls_all"] += 1
            else:
                self.stats["calls_xp"] += 1
            self.stats["live"] += 1
            self.stats["peak_live"] = max(self.stats["peak_live"], self.stats["live"])

        def view(block, off, name):
            return torch.as_tensor(
                _View(block.data_ptr() + off[name], self._nb[name], lease), device=block.device
            )

        fb = self._xp_blk[xp]
        bufs = {n: view(fb, self._fl_off, n) for n in ("xp", "y", "route")}
        if ga is not None:
            gb = self._ga_blk[ga]
            bufs.update({n: view(gb, self._ga_off, n) for n in ("g", "a")})
            tier = self.tier_all
        else:
            bufs.update(g=None, a=None)
            tier = self.tier_xp
        del lease  # held by the views only
        return SavedState(tier, self.rows_, **bufs)

    def _release(self, lease: _Lease) -> None:
        with self._lock:
            ev = None
            if not lease.graph and not torch.cuda.is_current_stream_capturing():
                ev = torch.cuda.Event()
                ev.record()
            if lease.graph:
                self._xp_gfree.append(lease.xp)
            else:
                self._xp_free.append(lease.xp)
                self._xp_event[lease.xp] = ev
            if lease.ga is not None and self._ga_held.get(lease.ga, (None,))[0] == lease.serial:
                del self._ga_held[lease.ga]
                if lease.graph:
                    self._ga_gfree.append(lease.ga)
                else:
                    self._ga_free.append(lease.ga)
                    self._ga_event[lease.ga] = ev
            self.stats["live"] -= 1
            if self.stats["live"] == 0:
                self._settled = True
                # Nothing held: back to a canonical order, so the blocks (not only the tiers) a step
                # gets are a function of the call order alone, the same at every step.
                for lst in (self._xp_free, self._ga_free, self._xp_gfree, self._ga_gfree):
                    lst.sort(reverse=True)

    def release_graph_blocks(self) -> None:
        """Returns the blocks captures took to the eager free lists. Only once every graph that
        used them is destroyed and nothing captured holds a block."""
        with self._lock:
            if self.inst is None:
                return
            if len(self._xp_gfree) != len(self._xp_graph):
                raise RuntimeError("KOSMOS MoE: captured calls still hold pool blocks")
            self._xp_free += self._xp_gfree
            self._ga_free += self._ga_gfree
            self._xp_gfree, self._ga_gfree = [], []
            self._xp_graph, self._ga_graph = set(), set()

    # ------------------------------------------------------------------ #
    # reporting
    # ------------------------------------------------------------------ #
    def reset_stats(self) -> None:
        live = self.stats.get("live", 0)
        self.stats = {
            "calls_all": 0,
            "calls_xp": 0,
            "evictions": 0,
            "grown_xp": 0,
            "grown_ga": 0,
            "live": live,
            "peak_live": live,
        }

    def total_bytes(self) -> int:
        """Bytes both caches hold (0 before the first call)."""
        if self.inst is None:
            return 0
        return len(self._xp_blk) * self.floor_bytes + len(self._ga_blk) * self.ga_bytes

    def memory_report(self) -> dict:
        return {
            "rows": getattr(self, "rows_", None),
            "xp_blocks": self.xp_blocks,
            "ga_blocks": self.ga_blocks,
            "xp_graph_blocks": len(self._xp_graph) if self.inst is not None else 0,
            "growing": self.fixed_xp is None,
            "floor_bytes": getattr(self, "floor_bytes", None),
            "ga_bytes": getattr(self, "ga_bytes", None),
            "total_bytes": self.total_bytes(),
            "evict": self.evict,
            **self.stats,
        }
