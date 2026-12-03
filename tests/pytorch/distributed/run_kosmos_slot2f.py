#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information
"""Prototype (variant 2f). Eight-rank checks of the variant-2f slot path (kosmos_moe(..., slot=) / kosmos.saved_slot).

    torchrun --nproc_per_node=8 run_kosmos_slot2f.py --test one_layer,four_layers_hot --shape small --out res.jsonl

Every slot result is compared bit for bit with the PR #817 per-call path at save="all" on the same
inputs (y, dx, dtopk_w, dW1, dW2 of every layer). The device's decision (kept tier per rank, offsets,
every rank's used bytes after each call) is compared with a host model computed from the all-gathered
routing. Mutations must change what they feed. Reuses run_kosmos_moe.py (PR #817's test helpers).
"""

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
import weakref

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_kosmos_moe as rk  # noqa: E402

from transformer_engine.pytorch import kosmos  # noqa: E402
from transformer_engine.pytorch.kosmos import functional as kf  # noqa: E402

ROW = 256
HDR = dict(kept=0, nr=1, nrow=2, mpad=3, mpadx=4, status=5, epoch=6, crows=7, magic=8, xpoff=9, goff=10, aoff=11,
           sused=12, slot=13)
ROUTE_INDEX = 9  # saved_tensors: x, topk_w, w1, w2, idx, xp, g, a, y, route


# --------------------------------------------------------------------------- #
# routing, sizes and the host model of the decision
# --------------------------------------------------------------------------- #
def make_route(env, seed, hot_rank=None, skew=0.5):
    """topk_idx [T, k] int64 and topk_w [T, k] fp32: Gumbel scores, rank hot_rank's experts biased by
    log(2 skew + 1) (None: balanced)."""
    g = rk._gen(env, seed + 29)
    u = torch.rand(env.T, env.E, generator=g, device=env.dev).clamp(1e-7, 1 - 1e-7)
    score = -torch.log(-torch.log(u))
    if hot_rank is not None:
        score[:, hot_rank * env.E_loc:(hot_rank + 1) * env.E_loc] += math.log(2 * skew + 1)
    top, idx = torch.topk(score, env.k, dim=-1)
    w = torch.softmax(top.float(), dim=-1)
    return idx.to(torch.int64), w.contiguous()


def padded_rows(env, idx):
    """Every rank's padded receive rows for this routing (every expert's total padded to 256)."""
    cnt = torch.bincount(idx[idx >= 0].view(-1), minlength=env.E)
    dist.all_reduce(cnt, group=env.group)
    pad = (cnt + ROW - 1) // ROW * ROW
    return [int(v) for v in pad.view(env.world, env.E_loc).sum(dim=1).tolist()]


def units(env, n):
    """(xp, g, a) of n padded rows in 256-byte units."""
    return (n + 1) * env.H // 128, n * env.I // 64, n * env.I // 128


def all_units(env, n):
    xu, gu, au = units(env, n)
    return xu + gu + au


def model(env, ns, cap_units, tier=2, used=None):
    """The decision per call: ns[i][d] padded rows of rank d at call i. Returns per call kept[d],
    offsets (xp, g, a) of each rank and used[d] after."""
    used = [0] * env.world if used is None else list(used)
    out = []
    for n in ns:
        u3 = [units(env, n[d]) for d in range(env.world)]
        xp_ok = tier >= 1 and all(used[d] + u3[d][0] <= cap_units for d in range(env.world))
        kept = []
        offs = []
        new = []
        for d in range(env.world):
            xu, gu, au = u3[d]
            kd = 0 if not xp_ok else (2 if tier >= 2 and used[d] + xu + gu + au <= cap_units else 1)
            kept.append(kd)
            offs.append((used[d], used[d] + xu, used[d] + xu + gu))
            new.append(used[d] + (xu if kd >= 1 else 0) + (gu + au if kd == 2 else 0))
        used = new
        out.append({"kept": kept, "off": offs, "used": list(used)})
    return out


def header(y):
    """The route record header of the op call that produced y."""
    route = y.grad_fn.saved_tensors[ROUTE_INDEX]
    torch.cuda.synchronize()
    h = route[:64].view(torch.int32).tolist()
    return {k: h[i] for k, i in HDR.items()}


def gather(env, obj):
    got = [None] * env.world
    dist.all_gather_object(got, obj, group=env.group)
    return got


# --------------------------------------------------------------------------- #
# a stack of L chained layers
# --------------------------------------------------------------------------- #
class Stack:
    """L layers, each with its own weights and routing; x of layer i+1 is y of layer i."""

    def __init__(self, env, L, seed, hot=None, skew=0.5):
        self.L = L
        self.w1 = []
        self.w1k = []
        self.w2 = []
        self.idx = []
        self.tw = []
        for i in range(L):
            w1, w2 = rk.make_weights(env, seed + 100 * i)
            self.w1.append(w1)
            self.w1k.append(kosmos.to_kosmos_w1(w1))
            self.w2.append(w2)
            hr = None if hot is None else hot[i]
            idx, w = make_route(env, seed + 100 * i, hr, skew)
            self.idx.append(idx)
            self.tw.append(w)
        x, _, _, dy = rk.make_tokens(env, seed)
        self.x0 = x
        self.dy = dy
        self.n = [padded_rows(env, idx) for idx in self.idx]


def names(L):
    out = ["y", "dx"]
    for i in range(L):
        out += [f"dtw{i}", f"dw1_{i}", f"dw2_{i}"]
    return out


def stack_forward(env, st, record=None, between=None, **kw):
    """Forwards of the stack; returns (y_last, leaves). record: a list that gets (header, used bytes)
    per call when kw has a slot (host sync after each call). between(i, slot): called after call i."""
    x = st.x0.detach().clone().requires_grad_(True)
    ws = [w.detach().clone().requires_grad_(True) for w in st.tw]
    w1s = [w.detach().clone().requires_grad_(True) for w in st.w1k]
    w2s = [w.detach().clone().requires_grad_(True) for w in st.w2]
    h = x
    for i in range(st.L):
        h = kosmos.kosmos_moe(env.group, h, st.idx[i], ws[i], w1s[i], w2s[i], **kw)
        if record is not None:
            slot = kw.get("slot") or (kf._SLOT_STACK[-1] if kf._SLOT_STACK else None)
            record.append((header(h), slot.used_bytes() if slot is not None else None))
        if between is not None:
            between(i, h)
    return h, (x, ws, w1s, w2s)


def stack_backward(st, h, leaves):
    x, ws, w1s, w2s = leaves
    h.backward(st.dy)
    torch.cuda.synchronize()
    res = {"y": h.detach(), "dx": x.grad}
    for i in range(st.L):
        res[f"dtw{i}"] = ws[i].grad
        res[f"dw1_{i}"] = w1s[i].grad
        res[f"dw2_{i}"] = w2s[i].grad
    return res


def run_stack(env, st, record=None, between=None, **kw):
    h, leaves = stack_forward(env, st, record, between, **kw)
    return stack_backward(st, h, leaves)


def same(a, b):
    return {n: bool(torch.equal(a[n], b[n])) for n in a if n in b}


def all_true(d):
    return all(d.values())


CAP_ROWS = None  # set in main: one instance for every check (capacity is part of the key)


def kw_common():
    return {"capacity_rows": CAP_ROWS}


def decisions_match(env, st, recs, cap_units, tier=2, used0=None):
    """Device headers and used bytes vs the host model, gathered from every rank."""
    want = model(env, st.n, cap_units, tier, used0)
    mine = [{"kept": h["kept"], "off": (h["xpoff"], h["goff"], h["aoff"]), "sused": h["sused"],
             "slot": h["slot"], "nr": h["nr"], "used": u} for h, u in recs]
    allr = gather(env, mine)
    ok = True
    rows = []
    for i in range(st.L):
        kept = [allr[d][i]["kept"] for d in range(env.world)]
        used_dev = [allr[d][i]["used"] for d in range(env.world)]
        # every rank's copy of the state must be identical, and equal the model (bytes = units 256)
        copies_alike = all(u == used_dev[0] for u in used_dev)
        used_model = [v * ROW for v in want[i]["used"]]
        offs_ok = all(
            allr[d][i]["kept"] == 0 or tuple(allr[d][i]["off"][:1 if allr[d][i]["kept"] == 1 else 3])
            == tuple(want[i]["off"][d][:1 if allr[d][i]["kept"] == 1 else 3])
            for d in range(env.world)
        )
        sused_ok = all(allr[d][i]["sused"] * ROW == used_model[d] for d in range(env.world))
        row_ok = (kept == want[i]["kept"] and copies_alike and used_dev[0] == used_model and offs_ok and sused_ok
                  and all(allr[d][i]["slot"] == 1 and allr[d][i]["nr"] == 1 for d in range(env.world)))
        ok &= row_ok
        rows.append({"layer": i, "n": st.n[i], "kept_dev": kept, "kept_model": want[i]["kept"],
                     "used_dev_bytes": used_dev[0], "used_model_bytes": used_model, "copies_alike": copies_alike,
                     "offsets_ok": offs_ok, "route_sused_ok": sused_ok, "ok": row_ok})
    return ok, rows


def need_bytes(env, st):
    """Bytes to keep everything: slot (max over ranks of the per-rank sums), slot sized per layer by
    its busiest rank (sum over layers of the max), PR #817 per call at exact saved_rows (busiest rank
    per layer) and at the capacity rows."""
    per_rank = [sum(all_units(env, st.n[i][d]) for i in range(st.L)) for d in range(env.world)]
    worst = sum(max(all_units(env, st.n[i][d]) for d in range(env.world)) for i in range(st.L))
    inst = rk._private_instance(env, CAP_ROWS)
    pc_exact = 0
    for i in range(st.L):
        b = inst.saved_bytes(max(st.n[i]))
        pc_exact += b["xp"] + b["g"] + b["a"]
    b = inst.saved_bytes(inst.capacity_rows)
    pc_cap = st.L * (b["xp"] + b["g"] + b["a"])
    return {"slot_actual": max(per_rank) * ROW, "per_rank": [v * ROW for v in per_rank],
            "slot_worst_rank_per_layer": worst * ROW, "pr817_exact_rows": pc_exact, "pr817_capacity_rows": pc_cap,
            "y_route_per_call": b["y"] + b["route"]}


# --------------------------------------------------------------------------- #
# checks: (passed, details), alike on every rank
# --------------------------------------------------------------------------- #
def check_one_layer(env, d):
    """One layer, slot twice what it needs. Expected: kept 2 on every rank, offsets (0, xp, xp+g),
    used = the model, bitwise equal to per-call all; status 0."""
    st = Stack(env, 1, 501)
    ref = run_stack(env, st, **kw_common())
    rk._status(env)
    need = need_bytes(env, st)
    slot = kosmos.SavedSlot(2 * need["slot_actual"])
    recs = []
    res = run_stack(env, st, record=recs, slot=slot, **kw_common())
    stat = rk._status(env)
    dec_ok, rows = decisions_match(env, st, recs, slot.nbytes // ROW)
    eq = same(res, ref)
    ok = all_true(eq) and dec_ok and stat == 0 and all(r["kept_dev"] == [2] * env.world for r in rows)
    return ok, {"bitwise": eq, "decisions": rows, "status": stat, "need": need, "slot_bytes": slot.nbytes}


def _hot_stack(env, L=4, seed=601, skew=0.5):
    return Stack(env, L, seed, hot=list(range(L)), skew=skew)


def check_four_layers_hot(env, d):
    """4 layers of one microbatch in one slot, layer i hot on rank i; slot = the max over ranks of
    the per-rank sums (exact). Expected: every layer keeps all on every rank (it fits only with
    per-rank sizes: the per-layer worst rank needs more), used = model, bitwise vs per-call all."""
    st = _hot_stack(env)
    need = need_bytes(env, st)
    ref = run_stack(env, st, **kw_common())
    rk._status(env)
    recs = []
    with kosmos.saved_slot(need["slot_actual"]) as slot:
        h, leaves = stack_forward(env, st, record=recs, **kw_common())
    res = stack_backward(st, h, leaves)
    stat = rk._status(env)
    dec_ok, rows = decisions_match(env, st, recs, need["slot_actual"] // ROW)
    eq = same(res, ref)
    all_kept = all(r["kept_dev"] == [2] * env.world for r in rows)
    worst_exceeds = need["slot_worst_rank_per_layer"] > need["slot_actual"]
    ok = all_true(eq) and dec_ok and stat == 0 and all_kept and worst_exceeds
    return ok, {"bitwise": eq, "decisions": rows, "status": stat, "need": need, "all_kept": all_kept,
                "worst_rank_sizing_exceeds_actual": worst_exceeds, "slot_bytes": slot.nbytes}


def check_smaller_slot(env, d):
    """The same hot stack in smaller slots. C1: room for layers 0-2 in full plus layer 3's Xp on the
    busiest rank: layer 3 keeps Xp only on that rank (others all). C2: room for layers 0-1 plus 256 B:
    layers 2-3 keep nothing on every rank. C0: one 256-byte unit short of exact: the last layer's
    tightest rank drops G/A. Expected: device decisions = model, every result bitwise vs per-call all."""
    st = _hot_stack(env)
    need = need_bytes(env, st)
    ref = run_stack(env, st, **kw_common())
    rk._status(env)
    W = env.world
    c1 = max(sum(all_units(env, st.n[i][dd]) for i in range(3)) + units(env, st.n[3][dd])[0] for dd in range(W))
    c2 = max(sum(all_units(env, st.n[i][dd]) for i in range(2)) for dd in range(W)) + 1
    c0 = need["slot_actual"] // ROW - 1
    details = {"need": need}
    ok = True
    for label, cap in (("C0_exact_minus_256B", c0), ("C1_xp_per_rank", c1), ("C2_uniform_none", c2)):
        recs = []
        with kosmos.saved_slot(cap * ROW):
            h, leaves = stack_forward(env, st, record=recs, **kw_common())
        res = stack_backward(st, h, leaves)
        stat = rk._status(env)
        dec_ok, rows = decisions_match(env, st, recs, cap)
        eq = same(res, ref)
        kept = [r["kept_dev"] for r in rows]
        if label.startswith("C1"):
            shape_ok = (all(k == [2] * W for k in kept[:3]) and 1 in kept[3] and 2 in kept[3])
        elif label.startswith("C2"):
            shape_ok = all(k == [2] * W for k in kept[:2]) and all(k == [0] * W for k in kept[2:])
        else:
            shape_ok = all(k == [2] * W for k in kept[:3]) and 1 in kept[3]
        ok &= all_true(eq) and dec_ok and shape_ok and not rk._errors(stat)
        details[label] = {"slot_bytes": cap * ROW, "bitwise": eq, "decisions": rows, "status": stat,
                          "shape_ok": shape_ok}
    return ok, details


def check_two_microbatches(env, d):
    """Two microbatches in flight, each a 4-layer hot stack in its own slot (explicit slot= and
    release() after the forwards, so only autograd holds the buffers); backwards FIFO, then LIFO.
    Expected: each bitwise vs its per-call reference; after a microbatch's backward its slot buffer
    is gone (weak reference dead) and the other's is not; at the end allocated is back to the start."""
    sts = [_hot_stack(env, seed=701), _hot_stack(env, seed=801)]
    refs = [run_stack(env, s, **kw_common()) for s in sts]
    rk._status(env)
    needs = [need_bytes(env, s) for s in sts]
    details = {}
    ok = True
    for label, order in (("fifo", [0, 1]), ("lifo", [1, 0]), ("fifo_repeat", [0, 1])):
        gc.collect()
        base = rk.allocated()
        slots = [kosmos.SavedSlot(n["slot_actual"]) for n in needs]
        alive = [weakref.ref(sl.buffer) for sl in slots]
        fw = []
        for s, sl in zip(sts, slots):
            fw.append(stack_forward(env, s, slot=sl, **kw_common()))
        used = [sl.used_bytes() for sl in slots]
        for sl in slots:
            sl.release()
        gc.collect()
        mem = [rk.allocated() - base]
        eqs = [None, None]
        life = []
        for i in order:
            h, leaves = fw[i]
            fw[i] = None
            res = stack_backward(sts[i], h, leaves)
            eqs[i] = same(res, refs[i])
            del h, leaves, res
            gc.collect()
            life.append([a() is not None for a in alive])
            mem.append(rk.allocated() - base)
        stat = rk._status(env)
        life_ok = life[0][order[0]] is False and life[0][order[1]] is True and life[1] == [False, False]
        del fw, slots
        gc.collect()
        end = rk.allocated() - base
        model_used = [[v * ROW for v in model(env, s.n, n["slot_actual"] // ROW)[-1]["used"]]
                      for s, n in zip(sts, needs)]
        # The first pass may leave one one-time lazily allocated block (512 B seen, 12-03); a repeat must end at 0.
        end_ok = end == 0 or (label == "fifo" and end <= 512)
        ok &= all(all_true(e) for e in eqs) and life_ok and end_ok and stat == 0 and used == model_used
        details[label] = {"bitwise": eqs, "slot_alive_after_each_backward": life, "allocated_minus_start": mem,
                          "slot_bytes": [n["slot_actual"] for n in needs], "end_minus_start": end, "status": stat,
                          "used_dev": used, "used_model": model_used}
    return ok, details


def check_dropped_forward(env, d):
    """Forwards of a 2-layer stack in a slot, then the graph is dropped without a backward.
    Expected: allocated rises by at least the slot while the graph lives and returns exactly to the
    start once the graph and the slot object are gone."""
    st = _hot_stack(env, L=2, seed=901)
    need = need_bytes(env, st)
    gc.collect()
    base = rk.allocated()
    with kosmos.saved_slot(need["slot_actual"]) as slot:
        h, leaves = stack_forward(env, st, **kw_common())
    live = rk.allocated() - base
    del h, leaves
    gc.collect()
    after_graph = rk.allocated() - base
    del slot
    gc.collect()
    after_all = rk.allocated() - base
    stat = rk._status(env)
    ok = live >= need["slot_actual"] and after_all == 0 and not rk._errors(stat)
    return ok, {"slot_bytes": need["slot_actual"], "live_minus_start": live,
                "after_graph_dropped": after_graph, "after_slot_object_dropped": after_all, "status": stat}


def check_mutation_overlap(env, d):
    """Two mutations that must fail. overlap: the slot's state zeroed after layer 0's forward, so layer
    1 is placed over layer 0 (both at offset 0). corrupt: layer 0's Xp in the slot zeroed after the
    forwards. Control: the same calls unmutated. Expected: control bitwise vs per-call; each mutation
    changes layer 0's dW1 or dW2 and leaves y unchanged."""
    st = _hot_stack(env, L=2, seed=1001)
    need = need_bytes(env, st)
    ref = run_stack(env, st, **kw_common())
    rk._status(env)
    details = {}
    slot = kosmos.SavedSlot(need["slot_actual"])
    ctl = run_stack(env, st, slot=slot, **kw_common())
    details["control_bitwise"] = same(ctl, ref)
    ok = all_true(details["control_bitwise"])

    slot = kosmos.SavedSlot(2 * need["slot_actual"])

    def zero_state(i, h, slot=slot):
        if i == 0:
            slot.state.zero_()

    recs = []
    mut = run_stack(env, st, record=recs, between=zero_state, slot=slot, **kw_common())
    eq = same(mut, ref)
    offs = [(h["xpoff"], h["goff"], h["aoff"]) for h, _ in recs]
    changed = not (eq["dw1_0"] and eq["dw2_0"])
    ok &= changed and eq["y"] and offs[0][0] == offs[1][0] == 0
    details["overlap"] = {"bitwise": eq, "layer_offsets": offs, "layer0_grads_changed": changed}

    slot = kosmos.SavedSlot(need["slot_actual"])
    recs = []
    h, leaves = stack_forward(env, st, record=recs, slot=slot, **kw_common())
    h0 = recs[0][0]
    xb = (st.n[0][env.rank] + 1) * env.H * 2
    slot.buffer[h0["xpoff"] * ROW:h0["xpoff"] * ROW + xb].zero_()
    mut = stack_backward(st, h, leaves)
    eq = same(mut, ref)
    changed = not (eq["dw1_0"] and eq["dw2_0"])
    ok &= changed and eq["y"]
    details["corrupt_xp_layer0"] = {"bitwise": eq, "layer0_grads_changed": changed}
    rk._status(env)
    return ok, details


def check_rounds(env, d):
    """A slot call over the instance's capacity runs in rounds and keeps nothing: kept 0, used
    unchanged on every rank, bitwise vs the per-call path on the same instance."""
    cap = 4096 if env.T * env.k >= 4096 else 2048
    skew, idx, w, rows = rk._skewed_routing(env, 1101, cap, over=True)
    if skew is None:
        return False, {"error": "no routing over capacity"}
    st = Stack(env, 1, 1101)
    st.idx = [idx]
    st.tw = [w]
    st.n = [padded_rows(env, idx)]
    kw = {"capacity_rows": cap}
    ref = run_stack(env, st, **kw)
    rk._status(env)
    slot = kosmos.SavedSlot(64 << 20)
    recs = []
    res = run_stack(env, st, record=recs, slot=slot, **kw)
    stat = rk._status(env)
    h, used = recs[0]
    eq = same(res, ref)
    hdrs = gather(env, (h["kept"], h["nr"], used))
    ok = (all_true(eq) and all(k == 0 and nr > 1 and u == [0] * env.world for k, nr, u in hdrs)
          and bool(stat & kf.STATUS_ROUNDS))
    return ok, {"skew": skew, "rows": rows, "capacity": cap, "bitwise": eq,
                "kept_nr_used_per_rank": hdrs, "status": stat}


def check_graph(env, d):
    """One step (forwards + backward of a 3-layer stack with a slot made inside the step) captured and
    replayed 6 times, alternating balanced and hot routing copied into the static inputs. The slot fits
    the balanced step in full but not the hot one, so the device decides differently per replay.
    Expected: each replay bitwise equal to the eager slot step and to the per-call step on the same
    routing; the replays' decisions equal the eager ones."""
    L = 3
    bal = Stack(env, L, 1201)
    hot = Stack(env, L, 1201, hot=[0, 0, 0], skew=1.0)
    hot.w1, hot.w1k, hot.w2 = bal.w1, bal.w1k, bal.w2
    hot.x0, hot.dy = bal.x0, bal.dy
    nb = need_bytes(env, bal)["slot_actual"]
    nh = need_bytes(env, hot)["slot_actual"]
    cap = max(nb, min(nh - 2 * ROW * 1024, nb + (nh - nb) // 2))
    refs = {k: run_stack(env, s, **kw_common()) for k, s in (("bal", bal), ("hot", hot))}
    eager = {}
    eager_used = {}
    for k, s in (("bal", bal), ("hot", hot)):
        sl = kosmos.SavedSlot(cap)
        eager[k] = run_stack(env, s, slot=sl, **kw_common())
        eager_used[k] = sl.used_bytes()
    rk._status(env)
    w1p = [torch.nn.Parameter(w.clone()) for w in bal.w1k]
    w2p = [torch.nn.Parameter(w.clone()) for w in bal.w2]
    x0 = bal.x0.detach().clone().requires_grad_(True)
    tws = [w.detach().clone().requires_grad_(True) for w in bal.tw]
    idxs = [i.clone() for i in bal.idx]
    dy = bal.dy.clone()
    state_box = {}

    def step():
        slot = kosmos.SavedSlot(cap)
        state_box["state"] = slot.state
        h = x0
        for i in range(L):
            h = kosmos.kosmos_moe(env.group, h, idxs[i], tws[i], w1p[i], w2p[i], slot=slot, **kw_common())
        slot.release()
        wrt = [x0] + tws + w1p + w2p
        gr = torch.autograd.grad(h, wrt, grad_outputs=dy)
        out = {"y": h.detach(), "dx": gr[0]}
        for i in range(L):
            out[f"dtw{i}"] = gr[1 + i]
            out[f"dw1_{i}"] = gr[1 + L + i]
            out[f"dw2_{i}"] = gr[1 + 2 * L + i]
        return out

    graph, static = rk._capture(step)
    rk._status(env)
    details = {"slot_bytes": cap, "need_bal": nb, "need_hot": nh, "eager_used": eager_used, "replays": []}
    ok = nh > cap >= nb
    for r in range(6):
        k = "bal" if r % 2 == 0 else "hot"
        src = bal if k == "bal" else hot
        with torch.no_grad():
            for i in range(L):
                idxs[i].copy_(src.idx[i])
                tws[i].copy_(src.tw[i])
        rk._replay(graph)
        used = [int(v) * ROW for v in state_box["state"][:env.world].tolist()]
        e1 = same(static, eager[k])
        e2 = same(static, refs[k])
        rec = {"routing": k, "bitwise_vs_eager_slot": all_true(e1), "bitwise_vs_per_call": all_true(e2),
               "used_bytes": used, "used_equals_eager": used == eager_used[k]}
        if not (all_true(e1) and all_true(e2)):
            rec["diff"] = {n: v for n, v in e1.items() if not v}
        ok &= all_true(e1) and all_true(e2) and used == eager_used[k]
        details["replays"].append(rec)
    stat = rk._status(env)
    ok &= not rk._errors(stat)
    details["status_replays"] = stat
    del graph, static
    return ok, details


CHECKS = {
    "one_layer": check_one_layer,
    "four_layers_hot": check_four_layers_hot,
    "smaller_slot": check_smaller_slot,
    "two_microbatches": check_two_microbatches,
    "dropped_forward": check_dropped_forward,
    "mutation_overlap": check_mutation_overlap,
    "rounds": check_rounds,
    "graph": check_graph,
}


def main():
    global CAP_ROWS
    p = argparse.ArgumentParser()
    p.add_argument("--test", default="all")
    p.add_argument("--shape", default="small", choices=sorted(rk.SHAPES))
    p.add_argument("--out", default=None)
    p.add_argument("--cap-mult", type=int, default=4, help="instance capacity rows = mult T k (no rounds)")
    args = p.parse_args()
    names = list(CHECKS) if args.test == "all" else args.test.split(",")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    env = rk.Env(args.shape)
    CAP_ROWS = args.cap_mult * env.T * env.k
    failed = []
    for name in names:
        t0 = time.time()
        try:
            ok, details = CHECKS[name](env, None)
            err = None
        except Exception as e:  # pylint: disable=broad-except
            ok, details, err = False, {}, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        flags = gather(env, (bool(ok), err))
        passed = all(f[0] for f in flags)
        rec = {"check": name, "shape": args.shape, "passed": passed, "seconds": round(time.time() - t0, 1),
               "rank0": rk._jsonable(details), "ranks_failed": [r for r, f in enumerate(flags) if not f[0]],
               "errors": [f[1] for f in flags if f[1]][:1]}
        if env.rank == 0:
            print(f"SLOT2F_CHECK {name}: {'PASS' if passed else 'FAIL'} ({rec['seconds']} s)", flush=True)
            if not passed:
                print(json.dumps(rec, indent=1)[:8000], flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if not passed:
            failed.append(name)
    if env.rank == 0:
        print(f"SLOT2F_DONE passed={len(names) - len(failed)}/{len(names)} failed={failed}", flush=True)
    kosmos.destroy()
    dist.destroy_process_group()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
