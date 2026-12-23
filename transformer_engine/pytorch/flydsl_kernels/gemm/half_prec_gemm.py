# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.

"""FlyDSL half-precision (FP16/BF16) TN/NN/NT 4-wave GEMM kernel for Transformer Engine.

FP16 and BF16 share one source-level kernel generator: the algorithm is
identical and only the ``v_mfma_f32_16x16x32_{f16,bf16}`` opcode differs. That
opcode is selected at compile time via ``mfma_suffix``, so each (dtype,
output, layout) combination still compiles to its own cached binary with no
runtime dtype branch.

K is a runtime argument; binaries are compiled per K-tile parity, not per K.

All supported layouts share the same generator while compiling to separate
cached binaries:

    TN: A [M,K] normal read,    B [N,K] normal read
    NN: A [M,K] normal read,    B [K,N] transpose read
    NT: A [K,M] transpose read, B [K,N] transpose read

The layout is a Python-only cache key. Global addressing and LDS fragment
reconstruction are selected while building each specialization, so no runtime
layout branch is emitted in the GEMM kernel.

This module imports ``flydsl`` at import time and must therefore be imported
lazily only after FlyDSL availability has been confirmed.
"""

import functools
import json
import os
import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.autotune import do_bench
from flydsl.expr import arith, const_expr, gpu, math, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

# Transformer Engine-local FlyDSL utilities.
from .cu_reservation import gemm_stream
from .exceptions import FlyDSLUnsupportedError
from .gemm_common_utils import (
    LoopLaneRoots,
    dummy_buffer,
    launch_compiled,
    require_block_tiling,
    require_launch_size,
    scf_for_i32,
)
from .fp16_gemm_utils import (
    G2SLoader,
    S2RLoader,
    compute_global_transpose_swizzle,
    compute_global_swizzle,
    divmod,
    make_byte_buffer_tensor,
    swizzle_128,
    swizzle_tr,
    xcd_swizzle,
    barrier,
)

# FP16 and BF16 differ only in the MFMA opcode suffix.
_MFMA_SUFFIX = {torch.float16: "f16", torch.bfloat16: "bf16"}


def _gelu_tanh(x):
    # tanh-approx GELU (matches PyTorch approximate='tanh' and the FlyDSL preshuffle reference),
    # expressed through a non-positive exponent so exp() cannot overflow:
    #   0.5*x*(1 + tanh(y)),  y = sqrt(2/pi)*(x + 0.044715*x^3)
    half_f32 = fx.Float32(0.5)
    one_f32 = fx.Float32(1.0)
    zero_f32 = fx.Float32(0.0)
    two_f32 = fx.Float32(2.0)
    x3 = x * x * x
    y = fx.Float32(0.7978845608) * (x + fx.Float32(0.044715) * x3)
    abs_y = fx.Float32(y).maximumf(zero_f32 - y)
    e_neg2abs = math.exp(fx.Float32(-2.0) * abs_y)
    denom = one_f32 + e_neg2abs
    numerator = (y > zero_f32).select(two_f32, two_f32 * e_neg2abs)
    return half_f32 * x * (numerator * (one_f32 / denom))


# LDS stages each operand K tile as K64 slabs: 128-byte rows of 16-bit values, XOR-swizzled.
SLAB_K = 64
# BLOCK_K choices, and the LDS bytes per CTA that bound them: two pages of (BLOCK_M + BLOCK_N) x
# BLOCK_K 16-bit values must fit.
_BLOCK_KS = (64, 128)
_LDS_BYTES = 160 << 10

NUM_THREADS = 256
WARP_SIZE = 64
NUM_WAVES = NUM_THREADS // WARP_SIZE

# K tiles per runtime K-loop iteration (one per LDS page).
K_LOOP_BODY = 2

# DO NOT CHANGE THE FOLLOWING LINE.
assert NUM_THREADS == 256

# gfx950 16-bit MFMA shapes (M, N, K) -> issue passes (4 cycles each). Every shape reads one
# 16-byte operand fragment per lane per K-step and accumulates M*N/64 fp32 values per lane.
_MFMA_PASSES = {(16, 16, 32): 8, (32, 32, 16): 16}
_MFMA_SHAPE = tuple(int(x) for x in os.environ.get("NVTE_FLYDSL_HALF_MFMA", "16x16x32").split("x"))
# MFMA issue order over each K-step's (A fragment, B fragment) pairs; see _kstep_order().
_MFMA_ORDER = os.environ.get("NVTE_FLYDSL_HALF_ORDER", "alt")
# The operand ring holds this many K-steps of A and B fragments (prefetch depth + 1).
_RING_KSTEPS = int(os.environ.get("NVTE_FLYDSL_HALF_RING_KSTEPS", "2"))
# Approximate LDS read latency and bandwidth (per CU), used to place the fragment reads.
_LDS_READ_CYCLES = 128
_LDS_BYTES_PER_CYCLE = 128


def _kstep_order(order, kk, n_a, n_b, quad_frags):
    """(A fragment, B fragment) pairs of one K-step, in MFMA issue order."""
    row = [(r, c) for r in range(n_a) for c in range(n_b)]
    col = [(r, c) for c in range(n_b) for r in range(n_a)]
    if order == "row":
        return row
    if order == "col":
        return col
    if order == "alt":
        # Row-major on even K-steps, column-major on odd ones: A fragments die one row at a time,
        # then B fragments one column at a time.
        return row if kk % 2 == 0 else col
    if order == "quad":
        return sorted(row, key=lambda rc: (rc[0] // quad_frags, rc[1] // quad_frags, rc))
    raise ValueError(f"Unsupported MFMA order: {order}")


def _ring_schedule(
    n_a,
    n_b,
    k_steps,
    order,
    ring_frags,
    frag_dsrd,
    lead,
    read_window,
    refill_ops,
    refill_span,
    quad_frags,
):
    """Software-pipeline schedule of one K tile, from the MFMA order and the operand ring.

    One wave issues ``k_steps * n_a * n_b`` MFMAs per K tile; MFMA (kk, r, c) reads A fragment
    (kk, r) and B fragment (kk, c), each one of the ``ring_frags`` ring positions. The generator
    walks the MFMA list over consecutive K tiles and places:

      * the fragment reads, in first-use order. The j-th of K tile t's reads targets an even
        spread over ``read_window`` MFMAs ending ``lead`` MFMAs before the tile starts, and
        issues at the first MFMA from its target where a ring position is free (its occupant's
        last MFMA has issued). ``frag_dsrd`` = (A, B) LDS instructions per fragment;
      * a "ready" barrier before tile t's first read (its LDS page has landed in every wave),
        and a "free" barrier ``lead`` MFMAs after its last read (every wave has read the page);
      * the ``refill_ops`` global->LDS passes of tile t+2 into tile t's page, spread over
        ``refill_span`` MFMAs from tile t's free barrier.

    With two LDS pages a refill has about two K tiles, less the read window and the refill
    span, to land. The steady-state K tile ("period") is returned as one event list per MFMA,
    emitted before that MFMA: ("ready", vmcnt), ("free", lgkmcnt), ("refill", dt, pass) and
    ("read", dt, kk, op, idx), with dt the K-tile offset from the period's tile and the wait
    counts those of the steady state. ``carried`` lists the fragments live across a period
    boundary.
    """
    nm = k_steps * n_a * n_b
    seq = [
        (kk, r, c)
        for kk in range(k_steps)
        for r, c in _kstep_order(order, kk, n_a, n_b, quad_frags)
    ]
    tile_frags = k_steps * (n_a + n_b)
    n_sim = 12
    first, last = {}, {}
    for t in range(n_sim):
        for i, (kk, r, c) in enumerate(seq):
            for key in (("a", t, kk, r), ("b", t, kk, c)):
                first.setdefault(key, t * nm + i)
                last[key] = t * nm + i
    free_at = [0] * ring_frags
    # (MFMA, tile order, step, event); events of one MFMA run in (tile order, step) order.
    events = []
    free_entry, ready_entry, refill_end, last_read, issue = {}, {}, {}, {}, {}
    prev = 0
    for key in sorted(first, key=lambda k: (first[k], k)):
        op, t, kk, idx = key
        if t > 0 and (t - 1) not in free_entry:
            f = last_read[t - 1] + lead
            free_entry[t - 1] = f
            events.append((f, 2 * t - 1, 0, ("free", t - 1)))
            for p in range(refill_ops):
                e = f + p * refill_span // refill_ops
                events.append((e, 2 * t - 1, 1, ("refill", t + 1, p)))
            refill_end[t + 1] = f + (refill_ops - 1) * refill_span // refill_ops
        j = sum(1 for k in issue if k[1] == t)
        lo = max(prev, t * nm - lead - read_window + j * read_window // tile_frags)
        if t in refill_end:
            lo = max(lo, refill_end[t] + 1)
        pos = min(range(ring_frags), key=lambda q: (max(free_at[q], lo), q))
        e = max(free_at[pos], lo)
        if e > first[key]:
            raise ValueError(f"An operand ring of {ring_frags} fragments cannot hold the schedule")
        if j == 0:
            ready_entry[t] = e
            events.append((e, 2 * t, 0, ("ready", t)))
        events.append((e, 2 * t, 1, ("read", t, kk, op, idx)))
        free_at[pos] = last[key] + 1
        issue[key] = e
        prev = e
        last_read[t] = e
    events.sort(key=lambda ev: ev[:3])

    # Steady-state wait counts: the loads (reads) issued after the awaited tile's last one.
    loads, reads = [], []
    for n, (e, k0, k1, ev) in enumerate(events):
        if ev[0] == "refill":
            loads.append(ev[1])
        elif ev[0] == "read":
            reads.extend([ev[1]] * frag_dsrd[ev[3] == "b"])
        elif ev[0] == "ready":
            after = loads[::-1].index(ev[1]) if ev[1] in loads else 0
            events[n] = (e, k0, k1, ("ready", after))
        else:
            after = reads[::-1].index(ev[1]) if ev[1] in reads else 0
            events[n] = (e, k0, k1, ("free", after))

    def period(p):
        out = [[] for _ in range(nm)]
        for e, _, _, ev in events:
            if e // nm == p:
                if ev[0] in ("refill", "read"):
                    ev = (ev[0], ev[1] - p) + ev[2:]
                out[e % nm].append(ev)
        return out

    def carried(p):
        return sorted((k[1] - p, k[2], k[0], k[3]) for k in issue if issue[k] < p * nm <= last[k])

    p = n_sim // 2
    if period(p) != period(p + 1) or carried(p) != carried(p + 1):
        raise ValueError("The MFMA schedule did not reach a steady state")
    steady = period(p)
    return {
        "seq": seq,
        "period": steady,
        "carried": carried(p),
        "max_dt": max(ev[1] for evs in steady for ev in evs if ev[0] in ("refill", "read")),
        # MFMAs between a read's issue and its first use, and between the end of a tile's
        # refill and its ready barrier.
        "min_lead": min(first[k] - issue[k] for k in issue if k[1] == p),
        "refill_cover": min(ready_entry[t] - refill_end[t] for t in (p, p + 1)),
    }


def _lds_fits(tile):
    """Whether two LDS pages of a (BLOCK_M, BLOCK_N, BLOCK_K) tile's 16-bit operands fit."""
    return 2 * (tile[0] + tile[1]) * tile[2] * 2 <= _LDS_BYTES


class _LdsView:
    """LDS bytes at a constant offset into an LDS array, addressed like it through ``.ptr``."""

    def __init__(self, base, offset):
        self.ptr = fx.add_offset(base.ptr, fx.make_int_tuple(offset))


def _kernel_schedule(tile, mfma_shape, layout):
    """K-loop schedule of one kernel specialization (see _ring_schedule)."""
    mfma_m, mfma_n, mfma_k = mfma_shape
    k_steps = tile[2] // mfma_k
    # Per K-step a wave reads one fragment per 16 rows of each operand half it covers: a 64-row
    # subtile of each 128-row half-page.
    n_a = tile[0] // 128 * (64 // mfma_m)
    n_b = tile[1] // 128 * (64 // mfma_n)
    # Transpose reads take two LDS instructions per fragment.
    frag_dsrd = (2 if layout == "NT" else 1, 2 if layout in ("NN", "NT") else 1)
    mfma_cycles = _MFMA_PASSES[tuple(mfma_shape)] * 4
    # Reads and the free barrier trail/lead by about one LDS read latency. A tile's reads are
    # spread over the time the LDS needs to serve all four waves' fragments of it, the shortest
    # window that does not saturate it, leaving the refills the most time to land. Refills
    # (16-byte global->LDS passes over both operand tiles) are spread over one K-step of MFMAs.
    tile_read_bytes = NUM_THREADS * 16 * k_steps * (n_a + n_b)
    return _ring_schedule(
        n_a,
        n_b,
        k_steps,
        _MFMA_ORDER,
        _RING_KSTEPS * (n_a + n_b),
        frag_dsrd,
        -(-_LDS_READ_CYCLES // mfma_cycles),
        -(-tile_read_bytes // (_LDS_BYTES_PER_CYCLE * mfma_cycles)),
        (tile[0] + tile[1]) * tile[2] * 2 // (NUM_THREADS * 16),
        n_a * n_b,
        64 // mfma_m,
    )

def _compile_kernel(
    K_REM: int,
    output_dtype: torch.dtype,
    layout: str,
    mfma_suffix: str,
    use_xcd_remap: bool = True,
    epilogue: str = "DEFAULT",
    pointer_args: bool = False,
    tile: tuple = (256, 256, 64),
    split_k: int = 1,
    mfma_shape: tuple = (16, 16, 32),
):
    """Build one compile-time-specialized TN, NN, or NT half-precision kernel.

    ``mfma_shape`` (M, N, K) and ``mfma_suffix`` select the
    ``v_mfma_f32_{M}x{N}x{K}_{f16,bf16}`` opcode; the K-loop schedule is generated
    from the tile and MFMA geometry (see ``_ring_schedule``).
    ``tile`` is (BLOCK_M, BLOCK_N, BLOCK_K). ``K_REM`` is the K-tile count mod
    ``K_LOOP_BODY``; runtime K must contain at least four K tiles. Runtime M/N
    are expected to be exact multiples of ``BLOCK_M``/``BLOCK_N``; the kernel
    has no edge masks.

    ``epilogue`` selects the fused post-GEMM stages, resolved at compile time
    so the store loop stays branch-free:

        DEFAULT        plain matmul
        BIAS           + per-output-feature bias vector (indexed by N)
        GELU_AUX       GELU(A@B), saving the pre-activation to the Aux output
        GELU_AUX_BIAS  GELU(A@B + bias), saving the pre-activation to Aux

    The GELU modes write a second M x N output (pre-activation, tanh-approx
    GELU applied to C) for the backward pass.

    With ``pointer_args`` the launcher takes A, B, C, Bias and Aux as raw
    device addresses of contiguous buffers rather than tensors, which launches
    with less host work; the unused Bias and Aux may be null.
    """
    if layout not in ("TN", "NN", "NT"):
        raise ValueError(f"Unsupported half-precision kernel layout: {layout}")
    if mfma_suffix not in ("f16", "bf16"):
        raise ValueError(f"Unsupported MFMA suffix: {mfma_suffix}")
    if epilogue not in ("DEFAULT", "BIAS", "GELU_AUX", "GELU_AUX_BIAS"):
        raise ValueError(f"Unsupported half-precision epilogue: {epilogue}")
    has_bias = epilogue in ("BIAS", "GELU_AUX_BIAS")
    has_gelu = epilogue in ("GELU_AUX", "GELU_AUX_BIAS")
    # Split-K: grid row y runs the K-loop over its 1/split_k of K and stores its fp32 partial
    # tile to plane y of C (split_k x M x N); split_reduce_launcher() sums the planes and applies
    # the epilogue.
    if split_k > 1 and (output_dtype != torch.float32 or epilogue != "DEFAULT"):
        raise ValueError("Split-K partials are stored as fp32 without an epilogue")

    a_transpose_read = layout == "NT"
    b_transpose_read = layout in ("NN", "NT")
    has_normal_read = not (a_transpose_read and b_transpose_read)

    BLOCK_M, BLOCK_N, BLOCK_K = tile
    if (
        BLOCK_M not in (128, 256)
        or BLOCK_N not in (128, 256)
        or BLOCK_K not in _BLOCK_KS
        or not _lds_fits(tile)
    ):
        raise ValueError(f"Unsupported half-precision tile: {BLOCK_M}x{BLOCK_N}x{BLOCK_K}")
    # Operands are staged as 128-row LDS half-pages, each BLOCK_K / SLAB_K K64 slabs; a tile has
    # one or two per operand, and each wave owns one 64x64 subtile per (A half-page, B
    # half-page) pair.
    HALF_ROWS = 128
    M_HALVES = BLOCK_M // HALF_ROWS
    N_HALVES = BLOCK_N // HALF_ROWS
    NUM_THREADS = 256
    WARP_SIZE = 64

    SUBTILE_M = 64
    SUBTILE_N = 64

    if tuple(mfma_shape) not in _MFMA_PASSES:
        raise ValueError(f"Unsupported half-precision MFMA shape: {mfma_shape}")
    MFMA_M, MFMA_N, MFMA_K = mfma_shape
    # The shared operand ring assumes A and B fragments of the same size.
    assert MFMA_M == MFMA_N
    # Transpose reads assemble the 16x16x32 operand layout only.
    if (a_transpose_read or b_transpose_read) and tuple(mfma_shape) != (16, 16, 32):
        raise ValueError(f"{layout} supports only the 16x16x32 MFMA, got {mfma_shape}")
    K_STEPS = BLOCK_K // MFMA_K
    KSTEPS_PER_SLAB = SLAB_K // MFMA_K
    # fp32 accumulator values per lane of one MFMA.
    ACC_REGS = MFMA_M * MFMA_N // WARP_SIZE

    SUBTILES_PER_WAVE = M_HALVES * N_HALVES
    MFMA_M_PER_SUBTILE = SUBTILE_M // MFMA_M
    MFMA_N_PER_SUBTILE = SUBTILE_N // MFMA_N
    ACCS_PER_WAVE = SUBTILES_PER_WAVE * MFMA_M_PER_SUBTILE * MFMA_N_PER_SUBTILE

    ELEM_BYTES = 2
    VEC_BYTES = 16

    if output_dtype == torch.float16:
        output_element_bytes = 2
        output_fx_dtype = fx.Float16
    elif output_dtype == torch.bfloat16:
        output_element_bytes = 2
        output_fx_dtype = fx.BFloat16
    elif output_dtype == torch.float32:
        output_element_bytes = 4
        output_fx_dtype = fx.Float32
    else:
        raise TypeError(
            "FlyDSL half-precision GEMM output dtype must be torch.float16, "
            f"torch.bfloat16, or torch.float32, got {output_dtype}"
        )

    assert K_REM in range(K_LOOP_BODY), f"K_REM must be in [0, {K_LOOP_BODY}), got {K_REM}"

    K_SLABS = BLOCK_K // SLAB_K
    SLAB_BYTES = HALF_ROWS * SLAB_K * ELEM_BYTES
    LDS_BYTES_HALF = K_SLABS * SLAB_BYTES
    # Global->LDS passes (16 bytes per thread) per slab.
    LOAD_PASSES_SLAB = SLAB_BYTES // (NUM_THREADS * VEC_BYTES)

    # Resolve layout-specific global addressing before capture.

    if a_transpose_read:

        def _a_leading_dim_bytes(c_m, c_k):
            del c_k
            return c_m * ELEM_BYTES

        def _a_global_base_bytes(k_base, subtile, c_m, c_k, bx_m_idx):
            del c_k
            return k_base * fx.Index(c_m * ELEM_BYTES) + (
                bx_m_idx + fx.Index(subtile * HALF_ROWS)
            ) * fx.Index(ELEM_BYTES)

    else:

        def _a_leading_dim_bytes(c_m, c_k):
            del c_m
            return c_k * ELEM_BYTES

        def _a_global_base_bytes(k_base, subtile, c_m, c_k, bx_m_idx):
            del c_m
            return (bx_m_idx + fx.Index(subtile * HALF_ROWS)) * fx.Index(
                c_k * ELEM_BYTES
            ) + k_base * fx.Index(ELEM_BYTES)

    if b_transpose_read:

        def _b_leading_dim_bytes(c_n, c_k):
            del c_k
            return c_n * ELEM_BYTES

        def _b_global_base_bytes(k_base, subtile, c_n, c_k, by_n_idx):
            del c_k
            return k_base * fx.Index(c_n * ELEM_BYTES) + (
                by_n_idx + fx.Index(subtile * HALF_ROWS)
            ) * fx.Index(ELEM_BYTES)

    else:

        def _b_leading_dim_bytes(c_n, c_k):
            del c_n
            return c_k * ELEM_BYTES

        def _b_global_base_bytes(k_base, subtile, c_n, c_k, by_n_idx):
            del c_n
            return (by_n_idx + fx.Index(subtile * HALF_ROWS)) * fx.Index(
                c_k * ELEM_BYTES
            ) + k_base * fx.Index(ELEM_BYTES)

    # Resolve global staging maps before FlyDSL captures ``kernel_gemm``.
    # Offsets are per K64 slab: each transpose-read slab is two independent [K64, X64] slices
    # with 128-byte physical rows.
    if a_transpose_read:

        def _a_global_offsets(lane, wave_id, c_m, c_k):
            return compute_global_transpose_swizzle(
                lane,
                wave_id,
                _a_leading_dim_bytes(c_m, c_k),
                LOAD_PASSES_SLAB,
            )

    else:

        def _a_global_offsets(lane, wave_id, c_m, c_k):
            return compute_global_swizzle(
                lane,
                wave_id,
                _a_leading_dim_bytes(c_m, c_k),
                LOAD_PASSES_SLAB,
                preshuffled=False,
            )

    if b_transpose_read:

        def _b_global_offsets(lane, wave_id, c_n, c_k):
            return compute_global_transpose_swizzle(
                lane,
                wave_id,
                _b_leading_dim_bytes(c_n, c_k),
                LOAD_PASSES_SLAB,
            )

    else:

        def _b_global_offsets(lane, wave_id, c_n, c_k):
            return compute_global_swizzle(
                lane,
                wave_id,
                _b_leading_dim_bytes(c_n, c_k),
                LOAD_PASSES_SLAB,
                preshuffled=False,
            )

    # K-loop schedule, generated from the tile and MFMA geometry (see _ring_schedule). Per K-step
    # a wave reads A_FRAGS + B_FRAGS operand fragments (one 16-byte value per lane, FRAG_DSRD LDS
    # instructions each) and issues one MFMA per accumulator.
    LOAD_PASSES_TILE = (M_HALVES + N_HALVES) * K_SLABS * LOAD_PASSES_SLAB
    A_FRAGS = M_HALVES * MFMA_M_PER_SUBTILE
    B_FRAGS = N_HALVES * MFMA_N_PER_SUBTILE
    FRAG_DSRD = {"a": 2 if a_transpose_read else 1, "b": 2 if b_transpose_read else 1}
    # Accumulators are numbered per 64x64 subtile, row-major within it, as the epilogue stores
    # them; ACC_OF maps an (A fragment, B fragment) pair to its accumulator.
    ACC_OF = {}
    for _acc in range(ACCS_PER_WAVE):
        _subtile, _local = divmod(_acc, MFMA_M_PER_SUBTILE * MFMA_N_PER_SUBTILE)
        _mi, _ni = divmod(_local, MFMA_N_PER_SUBTILE)
        _r = (_subtile // N_HALVES) * MFMA_M_PER_SUBTILE + _mi
        _c = (_subtile % N_HALVES) * MFMA_N_PER_SUBTILE + _ni
        ACC_OF[(_r, _c)] = _acc
    SCHED = _kernel_schedule(tile, mfma_shape, layout)
    SCHED_SEQ = SCHED["seq"]
    SCHED_PERIOD = SCHED["period"]
    SCHED_CARRIED = SCHED["carried"]
    # Each K tile's events reach at most MAX_DT tiles ahead; runtime K has at least four tiles.
    MAX_DT = SCHED["max_dt"]
    assert 1 <= MAX_DT <= 4
    # Final K tile: an accumulator is stored this many MFMAs after its last one.
    DRAIN_DEPTH = 4
    LAST_MFMA = {}
    for _i, (_kk, _r, _c) in enumerate(SCHED_SEQ):
        LAST_MFMA[ACC_OF[(_r, _c)]] = _i
    DRAIN_AFTER = [[] for _ in SCHED_SEQ]
    DRAIN_LATE = []
    for _acc, _i in sorted(LAST_MFMA.items(), key=lambda item: item[1]):
        if _i + DRAIN_DEPTH < len(SCHED_SEQ):
            DRAIN_AFTER[_i + DRAIN_DEPTH].append(_acc)
        else:
            DRAIN_LATE.append(_acc)

    def divmod_py(a, b):
        return a // b, a % b

    Operand = fx.Pointer if pointer_args else fx.Tensor

    def _flat_view(ptr, size):
        return fx.Tensor(fx.make_view(ptr, fx.make_layout(size, 1)))

    def lds_slab(lds_half, slab):
        # K64 slab `slab` of an LDS half-page, as the loaders address it (through `.ptr`).
        return lds_half if slab == 0 else _LdsView(lds_half, slab * SLAB_BYTES)

    # Second half-pages are unused (16-byte stubs) when the operand tile is a single half-page.
    LDS_BYTES_A_HALF1 = LDS_BYTES_HALF if M_HALVES == 2 else 16
    LDS_BYTES_B_HALF1 = LDS_BYTES_HALF if N_HALVES == 2 else 16

    @fx.struct
    class SharedStorage:
        # Preserve the passing TN byte-staging contract exactly. A half-page is K_SLABS
        # consecutive K64 slabs of 128 rows x 128 bytes = 16 KiB.
        a0_0: fx.Array[fx.Uint8, LDS_BYTES_HALF, 16]
        a0_1: fx.Array[fx.Uint8, LDS_BYTES_A_HALF1, 16]
        a1_0: fx.Array[fx.Uint8, LDS_BYTES_HALF, 16]
        a1_1: fx.Array[fx.Uint8, LDS_BYTES_A_HALF1, 16]
        b0_0: fx.Array[fx.Uint8, LDS_BYTES_HALF, 16]
        b0_1: fx.Array[fx.Uint8, LDS_BYTES_B_HALF1, 16]
        b1_0: fx.Array[fx.Uint8, LDS_BYTES_HALF, 16]
        b1_1: fx.Array[fx.Uint8, LDS_BYTES_B_HALF1, 16]

    @flyc.kernel(known_block_size=[NUM_THREADS, 1, 1])
    def kernel_gemm(
        A: Operand,
        B: Operand,
        C: Operand,
        Bias: Operand,
        Aux: Operand,
        c_m: fx.Int32,
        c_n: fx.Int32,
        c_k: fx.Int32,
    ):
        if const_expr(pointer_args):
            # Flat 1-D views over the raw buffers, as the tensor launcher gets them (A and B as
            # bytes).
            A = _flat_view(A, c_m * c_k * 2)
            B = _flat_view(B, c_n * c_k * 2)
            C = _flat_view(C, c_m * c_n * split_k)
            Bias = _flat_view(Bias, c_n)
            Aux = _flat_view(Aux, c_m * c_n)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_a0 = (lds.a0_0, lds.a0_1)
        lds_a1 = (lds.a1_0, lds.a1_1)
        lds_b0 = (lds.b0_0, lds.b0_1)
        lds_b1 = (lds.b1_0, lds.b1_1)

        # A/B arrive as contiguous uint8 byte views of the original
        # row-major half-precision tensors. This preserves the validated 16-byte
        # BufferCopyLDS128b path and byte-based address arithmetic.
        gA = make_byte_buffer_tensor(A)
        gB = make_byte_buffer_tensor(B)
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        tx = gpu.thread_id("x")

        num_blocks_m = c_m // BLOCK_M
        num_blocks_n = c_n // BLOCK_N

        if const_expr(use_xcd_remap):
            pid_m, pid_n = xcd_swizzle(num_blocks_m, num_blocks_n)
        else:
            pid_m, pid_n = divmod(fx.block_idx.x, num_blocks_n)

        bx_m = pid_m * BLOCK_M
        by_n = pid_n * BLOCK_N

        # The flattened/XCD-swizzled block coordinates are i32, while global
        # address arithmetic below is expressed in MLIR index type.  Convert
        # once here and use these index-typed tile bases for every address.
        bx_m_idx = fx.Index(bx_m)
        by_n_idx = fx.Index(by_n)

        # This CTA's K range starts at k_begin and spans c_k_split.
        if const_expr(split_k > 1):
            c_k_split = c_k // split_k
            k_begin = fx.Index(fx.block_idx.y) * fx.Index(c_k_split)
        else:
            c_k_split = c_k

        # Keep wave/lane arithmetic in i32. compute_global_swizzle() combines
        # these values with i32 constants, so Index-typed coordinates would make
        # arith.addi receive mixed operand types.
        tx_i32 = fx.Int32(tx)
        wave_id = tx_i32 // fx.Int32(WARP_SIZE)
        lane = tx_i32 % fx.Int32(WARP_SIZE)

        # Offsets are always bytes.  TN uses the original 128-byte XOR
        # swizzle.  NN/NT stage K-major 16-bit data as two [K64, X64] slices for
        # ds_read_b64_tr_b16; the layout choice was resolved before capture.
        gl_off_a = _a_global_offsets(lane, wave_id, c_m, c_k)
        gl_off_b = _b_global_offsets(lane, wave_id, c_n, c_k)

        a_g2s = G2SLoader(
            a_div,
            gl_off_a,
            LOAD_PASSES_SLAB,
            fx.Uint8.ir_type,
            wave_id,
        )
        b_g2s = G2SLoader(
            b_div,
            gl_off_b,
            LOAD_PASSES_SLAB,
            fx.Uint8.ir_type,
            wave_id,
        )
        s2r = S2RLoader(fx.Int32(0), 1)

        # MFMA lane split: lane = lane_div_m * MFMA_M + lane_mod_m. Operand lanes hold row
        # lane_mod_m and 8 K values from lane_div_m * 8; accumulator lanes hold column lane_mod_m.
        layout_lane_m = fx.make_layout((WARP_SIZE // MFMA_M, MFMA_M), (MFMA_M, 1))
        coord_lane_m = fx.idx2crd(fx.Int32(lane), layout_lane_m)
        lane_div_m = fx.get(coord_lane_m, 0)
        lane_mod_m = fx.get(coord_lane_m, 1)

        # Per-CTA tile base in C elements, folded into each store's linear
        # coordinate below (matching the scale-load addressing on this build;
        # add_offset on a dynamic Index is unsupported here).
        c_tile_base_elems = bx_m_idx * fx.Index(c_n) + by_n_idx
        if const_expr(split_k > 1):
            c_tile_base_elems = c_tile_base_elems + fx.Index(fx.block_idx.y) * fx.Index(
                c_m * c_n
            )
        gC = fx.rocdl.make_buffer_tensor(C, max_size=True)
        c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        c_store_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy32b() if output_element_bytes == 4 else fx.rocdl.BufferCopy16b(),
            output_fx_dtype,
        )

        # Bias is a length-N fp32 vector indexed by the global output-feature
        # (N) coordinate and broadcast across the M/token rows. const_expr folds
        # this compile-time flag at trace time so the setup (and load_bias) are
        # inlined into the kernel scope with no runtime dispatch branch.
        if const_expr(has_bias):
            gBias = fx.rocdl.make_buffer_tensor(Bias, max_size=True)
            bias_div = fx.logical_divide(gBias, fx.make_layout(1, 1))
            bias_ld_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)

            def load_bias(col):
                reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
                fx.copy(bias_ld_atom, fx.slice(bias_div, (None, fx.Int32(col))), reg)
                return fx.memref_load_vec(reg)[0]

        # GELU_AUX saves the pre-activation value (A@B[+bias]) to a second M x N
        # output so the backward pass can recompute the GELU gradient. Same tile
        # base / store atom shape as C; DEFAULT gets a dummy 1-element tensor.
        if const_expr(has_gelu):
            gAux = fx.rocdl.make_buffer_tensor(Aux, max_size=True)
            aux_div = fx.logical_divide(gAux, fx.make_layout(1, 1))
            aux_store_atom = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b() if output_element_bytes == 4 else fx.rocdl.BufferCopy16b(),
                output_fx_dtype,
            )

            gelu_tanh = _gelu_tanh

        PIN_ACC_BASE = 0

        def _reg_list(prefix, start, end):
            return ",".join(f"~{{{prefix}{r}}}" for r in range(start, end + 1))

        def reserve_pinned_accumulators():
            # Reserve a fixed physical AGPR bank for all accumulators. In the
            # SSA-lowered path, the compiler generated heavy AGPR <-> VGPR traffic,
            # including v_accvgpr_mov/read sequences, s_nop stalls, and accumulator
            # spills. Pinning each accumulator to a stable AGPR range keeps the
            # MFMA accumulation in place and avoids those transfers and spills.
            #
            # Each of the ACCS_PER_WAVE accumulators is ACC_REGS fp32 values, so the bank
            # is a[0 : ACC_REGS * ACCS_PER_WAVE - 1] (all 256 AGPRs for a 256x256 tile).
            clobbers = _reg_list("a", PIN_ACC_BASE, PIN_ACC_BASE + ACCS_PER_WAVE * ACC_REGS - 1)
            llvm.InlineAsmOp(
                None,
                [],
                "",
                clobbers,
                has_side_effects=True,
            )

        def zero_pinned_accumulators():
            for ai in range_constexpr(ACCS_PER_WAVE * ACC_REGS):
                llvm.InlineAsmOp(
                    None,
                    [],
                    f"v_accvgpr_write_b32 a[{PIN_ACC_BASE + ai}], 0",
                    f"~{{a{PIN_ACC_BASE + ai}}}",
                    has_side_effects=True,
                )

        def _inline_asm_i32(asm_string, constraints, operands=None):
            op = llvm.InlineAsmOp(
                T.i32,
                operands or [],
                asm_string,
                constraints,
                has_side_effects=True,
            )
            return _one_i32_result(op)

        def _one_i32_result(op):
            # Accept the result attribute names exposed by the supported MLIR Python bindings.
            return getattr(op, "result", getattr(op, "res", op.results[0]))

        def read_physical_accumulator_slot(slot_idx):
            acc_pin = PIN_ACC_BASE + slot_idx * ACC_REGS
            values = []
            for ai in range_constexpr(ACC_REGS):
                values.append(_inline_asm_i32(f"v_accvgpr_read_b32 $0, a[{acc_pin + ai}]", "=v"))
            return Vec.from_elements(values, fx.Int32).bitcast(fx.Float32)

        def stage_a_subtile_pass(k_base, subtile, slab, pass_in_slab, lds_a):
            # One pass writes 256 threads * 16 B = 4 KiB. Four passes fill one
            # 128x64 slab (16 KiB) of a half-page. Each half has its own LDS base.
            k_base = k_base + fx.Index(slab * SLAB_K)
            if const_expr(split_k > 1):
                k_base = k_base + k_begin
            global_base = _a_global_base_bytes(k_base, subtile, c_m, c_k, bx_m_idx)
            a_g2s.load_one(lds_slab(lds_a[subtile], slab), fx.Int32(global_base), pass_in_slab)

        def stage_b_subtile_pass(k_base, subtile, slab, pass_in_slab, lds_b):
            k_base = k_base + fx.Index(slab * SLAB_K)
            if const_expr(split_k > 1):
                k_base = k_base + k_begin
            global_base = _b_global_base_bytes(k_base, subtile, c_n, c_k, by_n_idx)
            b_g2s.load_one(lds_slab(lds_b[subtile], slab), fx.Int32(global_base), pass_in_slab)

        def load_transposed_frag_half(lds_page, local_x_tile, half, slab):
            # Half-precision uses v_mfma_f32_16x16x32_{f16,bf16}, not the MXFP8 K128
            # instruction.  A 128-X half-page is therefore two independent
            # swizzled [K64, X64] half-precision slices. One ds_read_b64_tr_b16 returns
            # four half-precision values/lane; two reads form one K32 MFMA fragment.
            local_x_i32 = fx.Int32(local_x_tile)
            slice_idx = local_x_i32 // fx.Int32(64)
            x_in_slice = local_x_i32 % fx.Int32(64)
            lane_div16_i32 = fx.Int32(lane_div_m)
            lane_in16_i32 = fx.Int32(lane_mod_m)

            source_k = lane_div16_i32 * fx.Int32(8) + lane_in16_i32 // fx.Int32(4)
            source_x_byte = x_in_slice * fx.Int32(ELEM_BYTES) + (
                lane_in16_i32 % fx.Int32(4)
            ) * fx.Int32(8)

            physical_k, physical_x = swizzle_tr(source_k, source_x_byte)
            slice_base = slice_idx * fx.Int32(64 * 128)
            base = slice_base + physical_k * fx.Int32(128) + physical_x
            # The second read covers K rows +4, which swizzle_tr() leaves at the same column.
            other = base ^ fx.Int32(0x200)
            # K32 half `half` of K64 slab `slab`, folded into the instruction offset.
            immediate_offset = slab * SLAB_BYTES + half * 0x1000
            return s2r.load_one_transpose(
                lds_page,
                base,
                other,
                immediate_offset=immediate_offset,
            )

        def read_frag(op, idx, kk, page):
            # K-step kk operand fragment idx of A ("a") or B ("b") from LDS page `page`: MFMA_M
            # rows x MFMA_K, one 16-byte value per lane. Fragment idx lies in the operand's
            # 128-row half-page idx // MFMA_M_PER_SUBTILE, in this wave's 64-row subtile there.
            half, i = divmod_py(idx, MFMA_M_PER_SUBTILE)
            slab, kk = divmod_py(kk, KSTEPS_PER_SLAB)
            if const_expr(op == "a"):
                lds_x = lds_a0 if page == 0 else lds_a1
                subtile_idx = reg_subtile_m_idx0 + fx.Index(half * 2)
                transpose = a_transpose_read
            else:
                lds_x = lds_b0 if page == 0 else lds_b1
                subtile_idx = reg_subtile_n_idx0 + fx.Index(half * 2)
                transpose = b_transpose_read
            local_x = (
                subtile_idx * fx.Index(SUBTILE_M)
                + fx.Index(i * MFMA_M)
                - fx.Index(half * HALF_ROWS)
            )
            if const_expr(transpose):
                return load_transposed_frag_half(lds_x[half], local_x, kk, slab)
            row = local_x + lane_mod_m
            return s2r.load_one(
                lds_x[half],
                fx.Int32(
                    row * fx.Index(SLAB_K * ELEM_BYTES) + reg_lds_k_cols[kk] + slab * SLAB_BYTES
                ),
            )

        def pinned_mfma(acc_idx, a_frag, b_frag):
            acc_pin = PIN_ACC_BASE + acc_idx * ACC_REGS
            acc_range = f"a[{acc_pin}:{acc_pin + ACC_REGS - 1}]"
            llvm.InlineAsmOp(
                None,
                [arith._to_raw(a_frag), arith._to_raw(b_frag)],
                f"v_mfma_f32_{MFMA_M}x{MFMA_N}x{MFMA_K}_{mfma_suffix} "
                f"{acc_range}, $0, $1, {acc_range}",
                "v,v," + _reg_list("a", acc_pin, acc_pin + ACC_REGS - 1),
                has_side_effects=True,
            )

        def store_acc_vector_for_logical_idx(logical_acc_idx, acc):
            subtile_id = logical_acc_idx // (MFMA_M_PER_SUBTILE * MFMA_N_PER_SUBTILE)
            local_idx = logical_acc_idx % (MFMA_M_PER_SUBTILE * MFMA_N_PER_SUBTILE)
            sm = subtile_id // N_HALVES
            sn = subtile_id % N_HALVES
            mi = local_idx // MFMA_N_PER_SUBTILE
            ni = local_idx % MFMA_N_PER_SUBTILE

            subtile_m_idx = reg_subtile_m_idx0 + fx.Index(sm * 2)
            subtile_n_idx = reg_subtile_n_idx0 + fx.Index(sn * 2)
            row_base = subtile_m_idx * SUBTILE_M + fx.Index(mi * MFMA_M) + lane_div_m * 4
            col = subtile_n_idx * SUBTILE_N + fx.Index(ni * MFMA_N) + lane_mod_m

            # Bias depends only on the output-feature (N) coordinate, so read it
            # once per column (global index by_n_idx + col) and reuse across the
            # M rows below.
            if const_expr(has_bias):
                bias_value = load_bias(by_n_idx + col)

            # Accumulator value ii of a lane sits in row block ii // 4 (4 * WARP_SIZE / MFMA_N
            # rows each), row 4 * lane_div_m + ii % 4 within it.
            for ii in range_constexpr(ACC_REGS):
                row = row_base + fx.Index((ii // 4) * 4 * (WARP_SIZE // MFMA_N) + ii % 4)
                c_idx = c_tile_base_elems + row * fx.Index(c_n) + col

                # Epilogue stages run on the fp32 accumulator, in order, before
                # the output-dtype narrowing:
                #   value = acc [+ bias]           (pre-activation)
                #   GELU_AUX: save pre-activation to Aux, then value = gelu(value)
                value = Vec(acc)[ii]
                if const_expr(has_bias):
                    value = value + bias_value

                if const_expr(has_gelu):
                    aux_val = value
                    if const_expr(output_dtype != torch.float32):
                        aux_val = aux_val.to(output_fx_dtype)
                    aux_reg = fx.make_rmem_tensor(fx.make_layout(1, 1), output_fx_dtype)
                    fx.memref_store_vec(Vec.filled(1, aux_val, output_fx_dtype), aux_reg)
                    fx.copy(aux_store_atom, aux_reg, fx.slice(aux_div, (None, fx.Int32(c_idx))))
                    value = gelu_tanh(value)

                if const_expr(output_dtype != torch.float32):
                    value = value.to(output_fx_dtype)
                reg = fx.make_rmem_tensor(fx.make_layout(1, 1), output_fx_dtype)
                fx.memref_store_vec(Vec.filled(1, value, output_fx_dtype), reg)
                fx.copy(c_store_atom, reg, fx.slice(c_div, (None, fx.Int32(c_idx))))

        def store_acc(acc_idx):
            store_acc_vector_for_logical_idx(acc_idx, read_physical_accumulator_slot(acc_idx))

        # The four waves form a 2x2 grid over each 128x128 (A half-page, B half-page) quadrant:
        # wave (warp_m, warp_n) owns 64x64 subtile (warp_m + 2*sm, warp_n + 2*sn) of the tile for
        # every A half-page sm and B half-page sn.
        reg_subtile_m_idx0 = wave_id // 2
        reg_subtile_n_idx0 = wave_id % 2

        # Swizzled LDS byte column of each K-step's 16-byte operand value. The 128-byte row XOR
        # swizzle depends on row % 16 only, and every fragment row is lane_mod_m modulo 16.
        reg_lds_k_cols = []
        for kk in range_constexpr(KSTEPS_PER_SLAB):
            _, k_col = swizzle_128(lane_mod_m, lane_div_m * 16 + kk * MFMA_K * ELEM_BYTES)
            reg_lds_k_cols.append(k_col)

        reserve_pinned_accumulators()
        zero_pinned_accumulators()

        # Software pipeline over K tiles, emitted from the generated schedule: each K tile
        # ("period") interleaves its MFMAs with the operand-fragment reads, the page barriers and
        # the global->LDS refill passes the schedule places before each MFMA. Fragments live in
        # `regs`, keyed (K-tile offset dt, K-step, operand, index) relative to the period's tile.
        def generic_stage_pass(k_base, op_idx, page):
            lds_a = lds_a0 if page == 0 else lds_a1
            lds_b = lds_b0 if page == 0 else lds_b1
            half, rest = divmod_py(op_idx, K_SLABS * LOAD_PASSES_SLAB)
            slab, pass_in_slab = divmod_py(rest, LOAD_PASSES_SLAB)
            if const_expr(half < M_HALVES):
                stage_a_subtile_pass(k_base, half, slab, pass_in_slab, lds_a)
            else:
                stage_b_subtile_pass(k_base, half - M_HALVES, slab, pass_in_slab, lds_b)

        def emit_sched_groups(groups):
            # Pin the emitted order for the LLVM scheduler: (refills, LDS reads, MFMAs) per group.
            for n_vm, n_ds, n_mfma in groups:
                if const_expr(n_vm > 0):
                    rocdl.sched_vmem(n_vm)
                if const_expr(n_ds > 0):
                    rocdl.sched_dsrd(n_ds)
                if const_expr(n_mfma > 0):
                    rocdl.sched_mfma(n_mfma)

        def emit_period(tile_k, parity, dt_lo, dt_hi, regs, mfmas=True, drain=False):
            # One K tile T: tile_k(dt) is the K element offset of tile T + dt, parity = T % 2 its
            # LDS page. Reads and refills of tiles outside [T + dt_lo, T + dt_hi] are skipped (the
            # prologue and tail); `mfmas=False` emits only the loads (prologue). With `drain` the
            # accumulators are stored DRAIN_DEPTH MFMAs after their last one (final K tile).
            rocdl.sched_barrier(0)
            groups = []
            n_vm = 0
            n_ds = 0
            for i in range_constexpr(len(SCHED_SEQ)):
                for ev in SCHED_PERIOD[i]:
                    kind = ev[0]
                    if const_expr(kind in ("ready", "free")):
                        groups.append((n_vm, n_ds, 0))
                        n_vm = 0
                        n_ds = 0
                        emit_sched_groups(groups)
                        groups = []
                        rocdl.sched_barrier(0)
                        # The steady-state wait counts assume every later load was issued; the
                        # tail, which skips loads past the last tile, waits for all of them.
                        count = ev[1] if dt_hi >= MAX_DT else 0
                        if const_expr(kind == "ready"):
                            # This wave's loads of the page landed; the barrier makes it all waves'.
                            barrier(vmcnt=min(count, 63))
                        else:
                            # This wave's reads of the page returned; after the barrier, all waves'.
                            barrier(lgkmcnt=min(count, 15))
                    if const_expr(kind == "refill" and dt_lo <= ev[1] <= dt_hi):
                        generic_stage_pass(tile_k(ev[1]), ev[2], (parity + ev[1]) % 2)
                        n_vm += 1
                    if const_expr(kind == "read" and dt_lo <= ev[1] <= dt_hi):
                        _, dt, kk, op, idx = ev
                        regs[(dt, kk, op, idx)] = read_frag(op, idx, kk, (parity + dt) % 2)
                        n_ds += FRAG_DSRD[op]
                if const_expr(mfmas):
                    kk, r, c = SCHED_SEQ[i]
                    pinned_mfma(ACC_OF[(r, c)], regs[(0, kk, "a", r)], regs[(0, kk, "b", c)])
                    groups.append((n_vm, n_ds, 1))
                    n_vm = 0
                    n_ds = 0
                if const_expr(drain):
                    for acc_idx in DRAIN_AFTER[i]:
                        store_acc(acc_idx)
            groups.append((n_vm, n_ds, 0))
            if const_expr(not drain):
                emit_sched_groups(groups)
            rocdl.sched_barrier(0)
            if const_expr(drain):
                for acc_idx in DRAIN_LATE:
                    store_acc(acc_idx)
            # Advance to the next tile: fragments of this tile are dead.
            return {(key[0] - 1,) + key[1:]: v for key, v in regs.items() if key[0] > 0}

        def check_carried(regs):
            assert sorted(regs) == SCHED_CARRIED, "operand ring state differs from the schedule"

        n_tiles = c_k_split // BLOCK_K
        # Steady tiles T run every event (T + MAX_DT < n_tiles): PRE_TILES of them before the
        # loop, then K_LOOP_BODY per iteration (one per LDS page); the last MAX_DT tiles drain.
        PRE_TILES = (K_REM - MAX_DT) % K_LOOP_BODY

        # Prologue: the loads of tiles -MAX_DT .. -1, skipping negative K tiles.
        regs = {}
        for t in range_constexpr(-MAX_DT, 0):
            regs = emit_period(
                lambda dt, t=t: fx.Index((t + dt) * BLOCK_K), t % 2, -t, MAX_DT, regs, mfmas=False
            )
        for t in range_constexpr(PRE_TILES):
            regs = emit_period(lambda dt, t=t: fx.Index((t + dt) * BLOCK_K), t % 2, 0, MAX_DT, regs)
        check_carried(regs)

        lane_roots = LoopLaneRoots(
            (lane_mod_m, lane_div_m, reg_subtile_m_idx0, reg_subtile_n_idx0)
            + tuple(reg_lds_k_cols),
            bounds=(MFMA_M, WARP_SIZE // MFMA_M, NUM_WAVES // 2, 2) + (128,) * KSTEPS_PER_SLAB,
            carried=(True, True, True, True) + (has_normal_read,) * KSTEPS_PER_SLAB,
        )
        n_carried = len(SCHED_CARRIED)
        n_body = (n_tiles - MAX_DT - PRE_TILES) // K_LOOP_BODY
        init = [regs[key] for key in SCHED_CARRIED] + lane_roots.init()
        for kb, state in scf_for_i32(0, n_body, init=init):
            roots, carried = lane_roots.enter(state[n_carried:])
            lane_mod_m, lane_div_m, reg_subtile_m_idx0, reg_subtile_n_idx0 = roots[:4]
            reg_lds_k_cols = list(roots[4:])
            regs = dict(zip(SCHED_CARRIED, state[:n_carried]))
            t0 = fx.Int32(kb) * K_LOOP_BODY + PRE_TILES
            for q in range_constexpr(K_LOOP_BODY):
                regs = emit_period(
                    lambda dt, q=q: fx.Index((t0 + (q + dt)) * BLOCK_K),
                    (PRE_TILES + q) % 2,
                    0,
                    MAX_DT,
                    regs,
                )
            check_carried(regs)
            results = yield [regs[key] for key in SCHED_CARRIED] + carried
        regs = dict(zip(SCHED_CARRIED, results[:n_carried]))
        roots = lane_roots.exit(results[n_carried:])
        lane_mod_m, lane_div_m, reg_subtile_m_idx0, reg_subtile_n_idx0 = roots[:4]
        reg_lds_k_cols = list(roots[4:])

        # Tail: tiles n_tiles - MAX_DT + j skip loads past the last tile; the last one drains.
        for j in range_constexpr(MAX_DT):
            regs = emit_period(
                lambda dt, j=j: fx.Index(c_k_split - (MAX_DT - j - dt) * BLOCK_K),
                (K_REM - MAX_DT + j) % 2,
                0,
                MAX_DT - j - 1,
                regs,
                drain=j == MAX_DT - 1,
            )

    @flyc.jit
    def launch_gemm(
        A: Operand,
        B: Operand,
        C: Operand,
        Bias: Operand,
        Aux: Operand,
        c_m: fx.Int32,
        c_n: fx.Int32,
        c_k: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        # The integration only dispatches aligned shapes; no partial-tile masking exists.
        grid_x = (c_m // BLOCK_M) * (c_n // BLOCK_N)
        kernel_gemm(
            A,
            B,
            C,
            Bias,
            Aux,
            c_m,
            c_n,
            c_k,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(grid_x, split_k, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch_gemm


# CTA tiles (BLOCK_M, BLOCK_N, BLOCK_K): output tiles largest first, each with the BLOCK_Ks whose
# two LDS pages fit. Every tile accumulates each output element over K in the same order, so the
# tile never changes the result; the split-K count does.
_TILES = tuple(
    (block_m, block_n, block_k)
    for block_m, block_n in ((256, 256), (128, 256), (256, 128), (128, 128))
    for block_k in _BLOCK_KS
    if _lds_fits((block_m, block_n, block_k))
)
# Runtime K must hold at least this many K tiles (the K-loop prologue and tail).
_MIN_K_TILES = 4
_SPLIT_K_MAX = 8
# Split-K candidates may grow the grid to at most this many waves of CTAs.
_SPLIT_K_MAX_WAVES = 4
# Timings within this fraction of the fastest count as ties, resolved in candidate order (unsplit
# and larger tiles first), so measurement noise does not pick a split.
_TUNE_TIE_BAND = 0.01
# Candidates are timed rotating through operand copies totalling at least this many bytes (more
# than the L2 and MALL caches), so as on operands not already cached; at most 16 copies.
_TUNE_ROTATE_BYTES = 512 << 20
_TUNE_ROUNDS = 2
# Each candidate is timed over at least this much continuous work per round: short bursts run at
# boosted clocks that sustained load does not keep, and favor the more power-hungry tiles.
_TUNE_WINDOW_MS = 50.0


def _rotating_launcher(plan, operands, stream):
    """A launch of ``plan`` on the next of ``operands``' (a, b, c) sets each call."""
    calls = iter(range(1 << 62))

    def launch():
        a, b, c = operands[next(calls) % len(operands)]
        launch_planned(plan, a, b, c, None, None, stream)

    return launch


@functools.lru_cache(maxsize=None)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _deterministic_algorithms_required():
    """Whether bit-exact run-to-run reproducibility was asked for."""
    return (
        not bool(int(os.getenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")))
        or torch.are_deterministic_algorithms_enabled()
    )


def _tile_supports(tile, m, n, k, split_k=1):
    """Whether a (BLOCK_M, BLOCK_N, BLOCK_K) tile and split count tile an M x N x K GEMM."""
    block_m, block_n, block_k = tile
    k_tiles, k_rem = divmod(k, split_k * block_k)
    return not (m % block_m or n % block_n or k_rem or k_tiles < _MIN_K_TILES)


def _candidates(m, n, k, num_cus, split_ks):
    """The (tile, split_k) configurations supporting an M x N x K GEMM, in tie-break order."""
    configs = []
    for split_k in split_ks:
        for tile in _TILES:
            if not _tile_supports(tile, m, n, k, split_k):
                continue
            ctas = (m // tile[0]) * (n // tile[1])
            if split_k > 1 and ctas * split_k > _SPLIT_K_MAX_WAVES * num_cus:
                continue
            configs.append((tile, split_k))
    return configs


def _default_config(m, n, k, num_cus, split_k=1):
    """Untuned choice: the tile with the fewest waves x tile area (the larger, then the shallower
    BLOCK_K, on ties)."""
    best, best_cost = (128, 128, 64), None
    for tile in _TILES:
        if not _tile_supports(tile, m, n, k, split_k):
            continue
        cost = -(-(m // tile[0]) * (n // tile[1]) * split_k // num_cus) * tile[0] * tile[1]
        if best_cost is None or cost < best_cost:
            best, best_cost = tile, cost
    return best, split_k


# Tuned (tile, split_k) by GEMM signature; NVTE_FLYDSL_HALF_TUNE_FILE persists them as JSON
# [BLOCK_M, BLOCK_N, BLOCK_K, split_k] (or [BLOCK_M, BLOCK_N, split_k], BLOCK_K 64).
_TUNED = {}
# Tile-only (unsplit) tunings made while deterministic algorithms were required; never persisted.
_TUNED_UNSPLIT = {}
_TUNE_FILE_LOADED = [False]


def _tune_file():
    return os.getenv("NVTE_FLYDSL_HALF_TUNE_FILE", "")


def _load_tune_file():
    path = _tune_file()
    if _TUNE_FILE_LOADED[0] or not path:
        return
    _TUNE_FILE_LOADED[0] = True
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for key, entry in json.load(f).items():
                *tile, split_k = entry
                _TUNED.setdefault(key, ((*tile, 64)[:3], split_k))


def _save_tune_file():
    path = _tune_file()
    if path:
        entries = {key: [*tile, split_k] for key, (tile, split_k) in _TUNED.items()}
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1, sort_keys=True)
        os.replace(tmp, path)


def _tuned_config(m, n, k, layout, input_dtype, out_dtype, device_index):
    """(tile, split_k) for this GEMM, timed once per signature on the device.

    Every supported (tile, split_k) is launched on random operands, rotating through copies that
    exceed the caches, and the fastest kept. Untuned
    (_default_config, unsplit) while the stream is being captured or with
    NVTE_FLYDSL_HALF_AUTOTUNE=0. When deterministic algorithms are required only the tile is
    tuned: it never changes the result, but a timing-dependent split count could differ between
    runs; a split recorded in NVTE_FLYDSL_HALF_TUNE_FILE is still used.
    """
    num_cus = _num_cus(device_index)
    device_name = torch.cuda.get_device_properties(device_index).gcnArchName.split(":")[0]
    key = f"{device_name}/{num_cus}cu {layout} {input_dtype} {out_dtype} {m}x{n}x{k}"
    _load_tune_file()
    config = _TUNED.get(key)
    if config is not None:
        return config
    deterministic = _deterministic_algorithms_required()
    if deterministic and key in _TUNED_UNSPLIT:
        return _TUNED_UNSPLIT[key]
    split_ks = (1,) if deterministic else range(1, _SPLIT_K_MAX + 1)
    configs = _candidates(m, n, k, num_cus, split_ks)
    if (
        len(configs) < 2
        or os.getenv("NVTE_FLYDSL_HALF_AUTOTUNE", "1") == "0"
        or torch.cuda.is_current_stream_capturing()
    ):
        return _default_config(m, n, k, num_cus)

    a_shape = (k, m) if layout == "NT" else (m, k)
    b_shape = (n, k) if layout == "TN" else (k, n)
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        # A private generator leaves the caller's random state untouched.
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        set_bytes = (m * k + n * k) * input_dtype.itemsize + m * n * out_dtype.itemsize
        copies = min(16, -(-_TUNE_ROTATE_BYTES // set_bytes))
        operands = [
            (
                torch.randn(a_shape, dtype=input_dtype, device=device, generator=gen),
                torch.randn(b_shape, dtype=input_dtype, device=device, generator=gen),
                torch.empty((m, n), dtype=out_dtype, device=device),
            )
            for _ in range(copies)
        ]
        stream = torch.cuda.current_stream(device).cuda_stream
        launchers = []
        for tile, split_k in configs:
            plan = _make_plan(
                m, n, k, input_dtype, out_dtype, layout, "DEFAULT", tile, split_k
            )
            launchers.append(_rotating_launcher(plan, operands, stream))
            launchers[-1]()  # compiles
        # Bring the clocks up, then time the candidates in interleaved rounds, keeping each one's
        # best, so clock or thermal drift during tuning does not favor the later candidates.
        start = time.perf_counter()
        while time.perf_counter() - start < 0.05:
            launchers[0]()
            torch.cuda.synchronize()
        calls = [
            max(10, copies, min(2000, int(_TUNE_WINDOW_MS / do_bench(launch, 0, 3))))
            for launch in launchers
        ]
        times = [float("inf")] * len(configs)
        for _ in range(_TUNE_ROUNDS):
            for i, launch in enumerate(launchers):
                times[i] = min(times[i], do_bench(launch, 0, calls[i]))
        del operands
    fastest = min(times)
    config = next(cfg for cfg, t in zip(configs, times) if t <= fastest * (1 + _TUNE_TIE_BAND))
    if deterministic:
        # Kept apart: a later nondeterministic call may still tune the split.
        _TUNED_UNSPLIT[key] = config
        return config
    _TUNED[key] = config
    _save_tune_file()
    return config


def tile_config(m, n, k, layout, input_dtype, out_dtype, device_index):
    """(tile, split_k) for an M x N x K GEMM on this device; see _tuned_config().

    Overrides: ``NVTE_FLYDSL_HALF_TILE=<BLOCK_M>x<BLOCK_N>[x<BLOCK_K>]`` (BLOCK_M/N 128 or 256,
    BLOCK_K 64 by default) fixes the tile (unsplit unless ``NVTE_FLYDSL_HALF_SPLITK`` is also
    set); ``NVTE_FLYDSL_HALF_SPLITK=<n>`` fixes the split-K count, with the default tile for it.
    """
    tile_spec = os.getenv("NVTE_FLYDSL_HALF_TILE", "")
    split_spec = os.getenv("NVTE_FLYDSL_HALF_SPLITK", "")
    if tile_spec:
        tile = tuple(int(d) for d in tile_spec.split("x"))
        return (*tile, 64)[:3], int(split_spec or 1)
    if split_spec:
        return _default_config(m, n, k, _num_cus(device_index), int(split_spec))
    return _tuned_config(m, n, k, layout, input_dtype, out_dtype, device_index)


def k_loop_constexprs(K, block_k):
    """(K_REM,): K tiles mod K_LOOP_BODY; kernels compile per remainder, not per K."""
    return ((K // block_k) % K_LOOP_BODY,)


@functools.lru_cache(maxsize=None)
def _cached_launch(
    K_REM: int,
    output_dtype: torch.dtype,
    layout: str,
    mfma_suffix: str,
    use_xcd_remap: bool = True,
    epilogue: str = "DEFAULT",
    pointer_args: bool = False,
    tile: tuple = (256, 256, 64),
    split_k: int = 1,
):
    return _compile_kernel(
        K_REM,
        output_dtype,
        layout,
        mfma_suffix,
        use_xcd_remap=use_xcd_remap,
        epilogue=epilogue,
        pointer_args=pointer_args,
        tile=tile,
        split_k=split_k,
        # Transpose reads assemble the 16x16x32 operand layout only.
        mfma_shape=_MFMA_SHAPE if layout == "TN" else (16, 16, 32),
    )


_SPLIT_REDUCE_THREADS = 256
# Elements per thread; M x N is a multiple of 128 x 128.
_SPLIT_REDUCE_ELEMS = 4


@functools.lru_cache(maxsize=None)
def _cached_split_reduce_launch(split_k: int, output_dtype: torch.dtype, epilogue: str):
    """Build the split-K reduction: Out = epilogue(sum of the split_k fp32 planes of WS) over
    total = M x N elements, the planes added in order. Bias (fp32, N) and Aux (pre-activation,
    the output dtype) are as for the GEMM kernel. Takes raw device addresses; the unused Bias and
    Aux may be null."""
    has_bias = epilogue in ("BIAS", "GELU_AUX_BIAS")
    has_gelu = epilogue in ("GELU_AUX", "GELU_AUX_BIAS")
    out_fx = _FX_OUTPUT_TYPES[output_dtype]
    out_copy = fx.rocdl.BufferCopy32b if output_dtype == torch.float32 else fx.rocdl.BufferCopy16b
    per_block = _SPLIT_REDUCE_THREADS * _SPLIT_REDUCE_ELEMS

    @flyc.kernel(known_block_size=[_SPLIT_REDUCE_THREADS, 1, 1])
    def kernel_gemm_split_reduce(
        WS: fx.Pointer,
        Out: fx.Pointer,
        Bias: fx.Pointer,
        Aux: fx.Pointer,
        total: fx.Int32,
        n: fx.Int32,
    ):
        def flat_div(ptr, size):
            view = fx.Tensor(fx.make_view(ptr, fx.make_layout(size, 1)))
            return fx.logical_divide(
                fx.rocdl.make_buffer_tensor(view, max_size=True), fx.make_layout(1, 1)
            )

        f32_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        out_atom = fx.make_copy_atom(out_copy(), out_fx)

        def load_f32(div, idx):
            reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
            fx.copy(f32_atom, fx.slice(div, (None, fx.Int32(idx))), reg)
            return fx.memref_load_vec(reg)[0]

        def store_out(div, idx, value):
            if const_expr(output_dtype != torch.float32):
                value = value.to(out_fx)
            reg = fx.make_rmem_tensor(fx.make_layout(1, 1), out_fx)
            fx.memref_store_vec(Vec.filled(1, value, out_fx), reg)
            fx.copy(out_atom, reg, fx.slice(div, (None, fx.Int32(idx))))

        ws_div = flat_div(WS, total * split_k)
        out_div = flat_div(Out, total)
        if const_expr(has_bias):
            bias_div = flat_div(Bias, n)
        if const_expr(has_gelu):
            aux_div = flat_div(Aux, total)

        # Each pass of a block covers _SPLIT_REDUCE_THREADS consecutive elements.
        base = fx.Index(fx.block_idx.x) * fx.Index(per_block) + fx.Index(gpu.thread_id("x"))
        for j in range_constexpr(_SPLIT_REDUCE_ELEMS):
            idx = base + fx.Index(j * _SPLIT_REDUCE_THREADS)
            value = load_f32(ws_div, idx)
            for plane in range_constexpr(split_k - 1):
                value = value + load_f32(ws_div, idx + fx.Index(plane + 1) * fx.Index(total))
            if const_expr(has_bias):
                value = value + load_f32(bias_div, idx % fx.Index(n))
            if const_expr(has_gelu):
                store_out(aux_div, idx, value)
                value = _gelu_tanh(value)
            store_out(out_div, idx, value)

    @flyc.jit
    def launch_split_reduce(
        WS: fx.Pointer,
        Out: fx.Pointer,
        Bias: fx.Pointer,
        Aux: fx.Pointer,
        total: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel_gemm_split_reduce(WS, Out, Bias, Aux, total, n).launch(
            grid=(total // per_block, 1, 1),
            block=(_SPLIT_REDUCE_THREADS, 1, 1),
            stream=stream,
        )

    return launch_split_reduce


def _half_prec_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    layout: str,
    m: int,
    n: int,
    k: int,
    input_dtype: torch.dtype,
    label: str,
    stream=None,
    epilogue: str = "DEFAULT",
    bias: torch.Tensor = None,
    aux: torch.Tensor = None,
):
    """Validate operands and launch a half-precision TN/NN/NT specialization.

    ``input_dtype`` is the required FP16/BF16 operand dtype and ``label`` is the
    human-readable kernel name used in error messages.
    """
    if layout not in ("TN", "NN", "NT"):
        raise ValueError(f"Unsupported {label} layout: {layout}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"FlyDSL {label} expects rank-2 operands, got A{tuple(a.shape)} and B{tuple(b.shape)}"
        )
    if a.dtype != input_dtype or b.dtype != input_dtype:
        raise TypeError(
            f"FlyDSL {label} GEMM expects {input_dtype} operands, got A={a.dtype}, B={b.dtype}"
        )
    if not a.is_contiguous() or not b.is_contiguous():
        raise FlyDSLUnsupportedError(
            f"FlyDSL {label} {layout} requires original contiguous row-major "
            f"operands, got A stride={tuple(a.stride())}, "
            f"B stride={tuple(b.stride())}"
        )

    m = int(m)
    n = int(n)
    k = int(k)

    expected_shapes = {
        "TN": ((m, k), (n, k)),
        "NN": ((m, k), (k, n)),
        "NT": ((k, m), (k, n)),
    }
    expected_a, expected_b = expected_shapes[layout]
    if tuple(a.shape) != expected_a or tuple(b.shape) != expected_b:
        raise ValueError(
            f"FlyDSL {label} {layout} physical operands do not match contract: "
            f"A{tuple(a.shape)} expected {expected_a}; "
            f"B{tuple(b.shape)} expected {expected_b}"
        )

    if tuple(c.shape) != (m, n):
        raise ValueError(f"C shape {tuple(c.shape)} != expected {(m, n)}")
    if c.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            f"FlyDSL {label} output must be float16, bfloat16, or float32, got {c.dtype}"
        )
    if a.device != b.device or a.device != c.device:
        raise ValueError(
            f"A, B, and C must be on the same device, got {a.device}, {b.device}, and {c.device}"
        )
    if not c.is_contiguous():
        raise FlyDSLUnsupportedError(f"FlyDSL {label} GEMM requires contiguous output storage")

    doGemm(
        a,
        b,
        c,
        layout=layout,
        m=m,
        n=n,
        k=k,
        input_dtype=input_dtype,
        label=label,
        stream=stream,
        epilogue=epilogue,
        bias=bias,
        aux=aux,
    )


def fp16_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    layout: str,
    m: int,
    n: int,
    k: int,
    stream=None,
    epilogue: str = "DEFAULT",
    bias: torch.Tensor = None,
    aux: torch.Tensor = None,
):
    """Launch the wrapper-selected FP16 TN/NN/NT specialization."""
    _half_prec_matmul(
        a,
        b,
        c,
        layout=layout,
        m=m,
        n=n,
        k=k,
        input_dtype=torch.float16,
        label="FP16",
        stream=stream,
        epilogue=epilogue,
        bias=bias,
        aux=aux,
    )


def bf16_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    layout: str,
    m: int,
    n: int,
    k: int,
    stream=None,
    epilogue: str = "DEFAULT",
    bias: torch.Tensor = None,
    aux: torch.Tensor = None,
):
    """Launch the wrapper-selected BF16 TN/NN/NT specialization."""
    _half_prec_matmul(
        a,
        b,
        c,
        layout=layout,
        m=m,
        n=n,
        k=k,
        input_dtype=torch.bfloat16,
        label="BF16",
        stream=stream,
        epilogue=epilogue,
        bias=bias,
        aux=aux,
    )


def doGemm(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    *,
    layout: str,
    m: int,
    n: int,
    k: int,
    input_dtype: torch.dtype,
    label: str,
    stream=None,
    use_xcd_remap: bool = True,
    epilogue: str = "DEFAULT",
    bias: torch.Tensor = None,
    aux: torch.Tensor = None,
):
    """Launch one cached output/layout-specialized half-precision core.

    A and B are passed unchanged from ``gemm_wrappers.py``. Their pointers
    reference the original rowwise allocations:

      TN: A backing [M,K], B backing [N,K]
      NN: A backing [M,K], B backing [K,N]
      NT: A backing [K,M], B backing [K,N]

    NN/NT orientation is implemented by compile-time global addressing and
    ``ds_read_b64_tr_b16`` only.
    """
    if layout not in ("TN", "NN", "NT"):
        raise ValueError(f"Unsupported {label} layout: {layout}")

    M_runtime = int(m)
    N_runtime = int(n)
    K_runtime = int(k)

    if A.dtype != input_dtype or B.dtype != input_dtype:
        raise TypeError(
            f"{label} {layout} requires {input_dtype} inputs, got {A.dtype} and {B.dtype}"
        )
    if C.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise FlyDSLUnsupportedError(f"Unsupported {label} output dtype: {C.dtype}")

    tile, split_k = tile_config(
        M_runtime, N_runtime, K_runtime, layout, input_dtype, C.dtype, A.device.index
    )
    require_block_tiling(
        M_runtime,
        N_runtime,
        K_runtime,
        block_m=tile[0],
        block_n=tile[1],
        block_k=tile[2] * split_k,
        label=f"{label} GEMM",
        min_k_tiles=_MIN_K_TILES,
    )
    require_launch_size(f"{label} GEMM", ("A", A), ("B", B), ("C", C))

    if tuple(C.shape) != (M_runtime, N_runtime):
        raise ValueError(f"C shape {tuple(C.shape)} != expected {(M_runtime, N_runtime)}")

    if epilogue not in ("DEFAULT", "BIAS", "GELU_AUX", "GELU_AUX_BIAS"):
        raise ValueError(f"Unsupported {label} epilogue: {epilogue}")
    needs_bias = epilogue in ("BIAS", "GELU_AUX_BIAS")
    if needs_bias:
        if bias is None:
            raise ValueError(f"{label} epilogue {epilogue} requires a bias tensor")
        # Bias is indexed by the output-feature (N) axis and broadcast over M.
        if bias.dtype != torch.float32:
            raise TypeError(f"{label} bias must be float32, got {bias.dtype}")
        if bias.numel() != N_runtime:
            raise ValueError(f"{label} bias length {bias.numel()} != N (out_features) {N_runtime}")
        if bias.device != A.device:
            raise ValueError("bias must be on the same device as A, B, and C")
    elif bias is not None:
        raise ValueError(f"{label} epilogue {epilogue} does not accept a bias tensor")

    needs_aux = epilogue in ("GELU_AUX", "GELU_AUX_BIAS")
    if needs_aux:
        # Pre-activation output for the backward pass: caller-allocated M x N,
        # same dtype as C, filled in place through its buffer descriptor.
        if aux is None:
            raise ValueError(f"{label} epilogue {epilogue} requires an aux output tensor")
        if tuple(aux.shape) != (M_runtime, N_runtime):
            raise ValueError(f"{label} aux shape {tuple(aux.shape)} != {(M_runtime, N_runtime)}")
        if aux.dtype != C.dtype:
            raise TypeError(f"{label} aux dtype {aux.dtype} != C dtype {C.dtype}")
        if aux.device != A.device:
            raise ValueError("aux must be on the same device as A, B, and C")
    elif aux is not None:
        raise ValueError(f"{label} epilogue {epilogue} does not accept an aux tensor")

    if split_k > 1:
        # Split-K runs as planned: the GEMM into an fp32 workspace, then the reduction.
        plan = plan_gemm(
            tuple(A.shape), tuple(B.shape), input_dtype, C.dtype, layout=layout, epilogue=epilogue
        )
        with gemm_stream(stream) as stream:
            launch_planned(
                plan, A, B, C, bias.contiguous() if needs_bias else None, aux, stream
            )
        return

    launch = _cached_launch(
        *k_loop_constexprs(K_runtime, tile[2]),
        C.dtype,
        layout,
        _MFMA_SUFFIX[input_dtype],
        bool(use_xcd_remap),
        epilogue,
        tile=tile,
    )
    # Preserve the original validated byte-addressed G2L path. These are
    # metadata-only dtype/flatten views of the already-contiguous row-major
    # tensors selected by gemm_wrappers.py; no transpose or copy is performed.
    A_arg = A.view(torch.uint8).view(-1)
    B_arg = B.view(torch.uint8).view(-1)
    C_arg = C.view(-1)
    # DEFAULT keeps the kernel signature uniform with dummy 1-element buffers.
    if needs_bias:
        Bias_arg = bias.contiguous().view(-1)
    else:
        Bias_arg = dummy_buffer(torch.float32, A.device)
    if needs_aux:
        Aux_arg = aux.view(-1)
    else:
        Aux_arg = dummy_buffer(C.dtype, A.device)

    with gemm_stream(stream) as stream:
        launch_compiled(
            launch,
            (),
            A_arg,
            B_arg,
            C_arg,
            Bias_arg,
            Aux_arg,
            M_runtime,
            N_runtime,
            K_runtime,
            stream,
        )


_FX_OUTPUT_TYPES = {
    torch.float16: fx.Float16,
    torch.bfloat16: fx.BFloat16,
    torch.float32: fx.Float32,
}


class PlannedGemm:
    """A half-precision GEMM checked and resolved once per call signature by plan_gemm(): what
    bf16_matmul / fp16_matmul and doGemm check on every call, the GEMM kernel (taking raw device
    addresses), the element types of its pointer arguments, and after the first launch its
    compiled launcher."""

    __slots__ = (
        "m",
        "n",
        "k",
        "launcher",
        "pointer_types",
        "compiled",
        "split_k",
        "reduce_launcher",
        "reduce_pointer_types",
        "reduce_compiled",
    )


def plan_gemm(a_shape, b_shape, input_dtype, out_dtype, *, layout, epilogue):
    """Plan bf16_matmul / fp16_matmul (by input_dtype) for contiguous 2-D operands of these shapes,
    with the TN / NN / NT physical contract of _half_prec_matmul.

    Raises what those would raise for them (FlyDSLUnsupportedError for shapes the kernel doesn't
    support).
    """
    label = {torch.float16: "FP16", torch.bfloat16: "BF16"}.get(input_dtype)
    if label is None:
        raise TypeError(f"FlyDSL half-precision GEMM expects FP16 or BF16, got {input_dtype}")
    if layout == "TN":
        m, k = a_shape
        n, kb = b_shape
    elif layout == "NN":
        m, k = a_shape
        kb, n = b_shape
    elif layout == "NT":
        k, m = a_shape
        kb, n = b_shape
    else:
        raise ValueError(f"Unsupported {label} layout: {layout}")
    if kb != k:
        raise ValueError(
            f"FlyDSL {label} {layout} physical operands do not match: A{tuple(a_shape)} and "
            f"B{tuple(b_shape)}"
        )
    if out_dtype not in _FX_OUTPUT_TYPES:
        raise TypeError(
            f"FlyDSL {label} output must be float16, bfloat16, or float32, got {out_dtype}"
        )
    if epilogue not in ("DEFAULT", "BIAS", "GELU_AUX", "GELU_AUX_BIAS"):
        raise ValueError(f"Unsupported {label} epilogue: {epilogue}")
    # doGemm's checks
    tile, split_k = tile_config(
        m, n, k, layout, input_dtype, out_dtype, torch.cuda.current_device()
    )
    require_block_tiling(
        m,
        n,
        k,
        block_m=tile[0],
        block_n=tile[1],
        block_k=tile[2] * split_k,
        label=f"{label} GEMM",
        min_k_tiles=_MIN_K_TILES,
    )
    meta = functools.partial(torch.empty, device="meta")
    require_launch_size(
        f"{label} GEMM",
        ("A", meta(a_shape, dtype=input_dtype)),
        ("B", meta(b_shape, dtype=input_dtype)),
        ("C", meta((m, n), dtype=out_dtype)),
    )
    return _make_plan(
        m, n, k, input_dtype, out_dtype, layout, epilogue, tile, split_k
    )


def _make_plan(m, n, k, input_dtype, out_dtype, layout, epilogue, tile, split_k):
    """The PlannedGemm for a checked GEMM signature and kernel configuration."""
    plan = PlannedGemm()
    plan.m, plan.n, plan.k = m, n, k
    plan.split_k = split_k
    # A split GEMM stores fp32 partials; the reduction applies the epilogue.
    gemm_dtype = torch.float32 if split_k > 1 else out_dtype
    plan.launcher = _cached_launch(
        *k_loop_constexprs(k // split_k, tile[2]),
        gemm_dtype,
        layout,
        _MFMA_SUFFIX[input_dtype],
        True,
        "DEFAULT" if split_k > 1 else epilogue,
        pointer_args=True,
        tile=tile,
        split_k=split_k,
    )
    gemm_c_type = _FX_OUTPUT_TYPES[gemm_dtype]
    plan.pointer_types = (fx.Uint8, fx.Uint8, gemm_c_type, fx.Float32, gemm_c_type)
    plan.compiled = None
    plan.reduce_launcher = plan.reduce_pointer_types = plan.reduce_compiled = None
    if split_k > 1:
        plan.reduce_launcher = _cached_split_reduce_launch(split_k, out_dtype, epilogue)
        c_type = _FX_OUTPUT_TYPES[out_dtype]
        plan.reduce_pointer_types = (fx.Float32, c_type, fx.Float32, c_type)
    return plan


def launch_planned(plan, a, b, C, bias, aux, stream):
    """Run bf16_matmul / fp16_matmul as planned by plan_gemm().

    a and b must have the shapes and dtype the plan was made for and be contiguous; C
    (plan.m * plan.n elements) and aux contiguous, of the output dtype; bias a contiguous float32
    vector of plan.n elements or None; all on one device. Launches on the raw stream handle
    `stream`, which must be that device's current stream.
    """
    if plan.split_k > 1:
        _launch_planned_split(plan, a, b, C, bias, aux, stream)
        return
    ptrs = (
        a.data_ptr(),
        b.data_ptr(),
        C.data_ptr(),
        0 if bias is None else bias.data_ptr(),
        0 if aux is None else aux.data_ptr(),
    )
    if plan.compiled is not None:
        plan.compiled(*ptrs, plan.m, plan.n, plan.k, stream)
        return
    # The first launch compiles (and launches) from flydsl pointer arguments; the compiled launcher
    # takes the addresses as ints. Plans sharing a kernel share its compiled launcher.
    args = [flyc.from_c_void_p(t, p) for t, p in zip(plan.pointer_types, ptrs)]
    plan.compiled = launch_compiled(
        plan.launcher, plan.pointer_types, *args, plan.m, plan.n, plan.k, stream
    )


def _launch_planned_split(plan, a, b, C, bias, aux, stream):
    """launch_planned() for a split-K plan: the GEMM into a fresh fp32 workspace of split_k
    M x N planes, then the reduction into C (and aux)."""
    total = plan.m * plan.n
    ws = torch.empty(plan.split_k * total, dtype=torch.float32, device=a.device)
    if isinstance(stream, torch.cuda.Stream) and stream != torch.cuda.current_stream(a.device):
        ws.record_stream(stream)
    gemm_ptrs = (a.data_ptr(), b.data_ptr(), ws.data_ptr(), 0, 0)
    reduce_ptrs = (
        ws.data_ptr(),
        C.data_ptr(),
        0 if bias is None else bias.data_ptr(),
        0 if aux is None else aux.data_ptr(),
    )
    if plan.compiled is not None:
        plan.compiled(*gemm_ptrs, plan.m, plan.n, plan.k, stream)
        plan.reduce_compiled(*reduce_ptrs, total, plan.n, stream)
        return
    args = [flyc.from_c_void_p(t, p) for t, p in zip(plan.pointer_types, gemm_ptrs)]
    plan.compiled = launch_compiled(
        plan.launcher, plan.pointer_types, *args, plan.m, plan.n, plan.k, stream
    )
    args = [flyc.from_c_void_p(t, p) for t, p in zip(plan.reduce_pointer_types, reduce_ptrs)]
    plan.reduce_compiled = launch_compiled(
        plan.reduce_launcher, plan.reduce_pointer_types, *args, total, plan.n, stream
    )
