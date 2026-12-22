#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information
"""Drives the real SavedStatePool (tiny fake instance, one GPU) through pipeline schedules.

    python sim_schedules.py > sim.jsonl

Per schedule and per (M, policy): the share of layer calls whose backward finds tier all (no GEMM1
recompute), the peak live saved states (the xp_blocks needed), and whether every (chunk, layer,
microbatch) call gets the same blocks and tier at every training step (what lets a captured graph
per call replay a fixed assignment).
"""

import itertools
import json
import torch

from transformer_engine.pytorch.kosmos._pool import SavedStatePool


class FakeInst:
    capacity_rows = 256
    device = torch.device("cuda", 0)
    tiers = {"none": 0, "xp": 1, "all": 2}

    def saved_bytes(self, rows):
        return {"xp": 512, "g": 512, "a": 512, "y": 512, "route": 256}

    def describe(self):
        return "fake"


def interleaved_1f1b(P, s, m, v):
    """Megatron's interleaved 1F1B order on stage s: a list of ('F'|'B', chunk, microbatch)."""
    total = m * v

    def fwd_id(k):
        return (k // P) % v, (k // (P * v)) * P + k % P

    def bwd_id(k):
        c, mb = fwd_id(k)
        return v - 1 - c, mb

    if v == 1:
        warm = min(P - s - 1, total)
    else:
        warm = min((P - s - 1) * 2 + (v - 1) * P, total)
    ops = [("F", *fwd_id(k)) for k in range(warm)]
    f, b = warm, 0
    while f < total:
        ops.append(("F", *fwd_id(f)))
        f += 1
        ops.append(("B", *bwd_id(b)))
        b += 1
    while b < total:
        ops.append(("B", *bwd_id(b)))
        b += 1
    return ops


def simulate(ops, L, M, evict, steps=3):
    # find peak live first
    live = peak = 0
    for op, _, _ in ops:
        live += L if op == "F" else -L
        peak = max(peak, live)
    pool = SavedStatePool(peak, M, evict=evict)
    pool.bind(FakeInst())
    per_step = []
    kept_all = total = 0
    for _ in range(steps):
        held = {}
        assign = {}
        tiers = {}
        for op, c, mb in ops:
            layers = range(L) if op == "F" else reversed(range(L))
            for l in layers:
                key = (c, l, mb)
                if op == "F":
                    sv = pool.acquire("all")
                    held[key] = sv
                    assign[key] = (sv.xp.data_ptr(), None if sv.g is None else sv.g.data_ptr())
                else:
                    sv = held.pop(key)
                    torch.cuda.synchronize()
                    kept = int(sv.route[:4].view(torch.int32)[0].item())
                    # a fresh call would have written its header: emulate the forward writing 2 or 1
                    total += 1
                    kept_all += kept == 2
                    tiers[key] = kept
                    del sv
        per_step.append((assign, tiers))
        # the forward "kernel": headers written at acquire time below
    # the default: the xp cache grows; two steps, it must reach the peak and then stay there
    auto = SavedStatePool(None, M, evict=evict)
    auto.bind(FakeInst())
    sizes = []
    for _ in range(2):
        held = {}
        for op, c, mb in ops:
            for l in range(L) if op == "F" else reversed(range(L)):
                if op == "F":
                    held[(c, l, mb)] = auto.acquire("all")
                else:
                    del held[(c, l, mb)]
        sizes.append(auto.xp_blocks)
    auto_ok = sizes == [peak, peak]
    blocks = all(per_step[i][0] == per_step[0][0] for i in range(1, steps))
    tiers = all(per_step[i][1] == per_step[0][1] for i in range(1, steps))
    return {
        "peak_live": peak,
        "share_all": round(kept_all / total / 1, 3),
        "same_blocks_every_step": blocks,
        "same_tiers_every_step": tiers,
        "grown_xp_blocks_is_peak": auto_ok,
    }


# The pool's acquire does not write the header (the KOSMOS forward does). Emulate it: wrap acquire
# to write the tier asked for, as the forward would, before any later eviction's clamp.
_orig = SavedStatePool.acquire


def _acquire(self, save):
    sv = _orig(self, save)
    sv.route[:4].view(torch.int32)[0] = sv.tier
    return sv


SavedStatePool.acquire = _acquire


def main():
    out = []
    for P, v, m, L in ((4, 1, 8, 4), (4, 2, 8, 2), (8, 1, 16, 2), (8, 2, 16, 2)):
        for s in (0, P - 1):
            ops = interleaved_1f1b(P, s, m, v)
            peak = None
            for evict in ("lru", "none"):
                for frac in (1.0, 0.5, 0.25, 0.0):
                    live = 0
                    pk = 0
                    for op, _, _ in ops:
                        live += L if op == "F" else -L
                        pk = max(pk, live)
                    M = int(round(pk * frac))
                    r = simulate(ops, L, M, evict)
                    rec = dict(
                        P=P, v=v, microbatches=m, layers_per_chunk=L, stage=s, evict=evict, M=M, **r
                    )
                    out.append(rec)
                    print(json.dumps(rec), flush=True)
    # stack order (no pipeline): 16 layers forward then backward
    ops = [("F", 0, 0), ("B", 0, 0)]
    for evict in ("lru", "none"):
        for M in (16, 8, 4, 0):
            r = simulate(ops, 16, M, evict)
            rec = dict(
                P=1, v=1, microbatches=1, layers_per_chunk=16, stage=0, evict=evict, M=M, **r
            )
            out.append(rec)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
