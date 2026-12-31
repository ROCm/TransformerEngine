#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information
"""Two-cache SavedStatePool vs per-call saved state (yewang branch): step time and memory.

    torchrun --nproc_per_node=8 bench_pool.py --H 4096 --I 4096 --T 4096 --layers 8

A step: L MoE layers forward (y_l feeds layer l+1), then one backward through all of them, weight
gradients added into fp32 main_grad (fuse_wgrad_accumulation). Times are the slowest rank's median.
"""

import argparse
import json
import math
import os
import sys

import torch
import torch.distributed as dist

from transformer_engine.pytorch import kosmos
from transformer_engine.pytorch.kosmos import functional as kf


def gen(rank, seed, dev):
    return torch.Generator(device=dev).manual_seed(seed * 1000 + rank)


def make_layer(a, rank, dev, seed):
    g = gen(rank, seed, dev)
    w1 = (
        torch.randn(a.E_loc, 2 * a.I, a.H, generator=g, device=dev) * (2 / math.sqrt(a.H))
    ).bfloat16()
    w2 = (torch.randn(a.E_loc, a.H, a.I, generator=g, device=dev) * (2 / math.sqrt(a.I))).bfloat16()
    w1p = torch.nn.Parameter(kosmos.to_kosmos_w1(w1))
    w2p = torch.nn.Parameter(w2)
    for p in (w1p, w2p):
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=dev)
        p.grad_added_to_main_grad = False
    return w1p, w2p


def make_routing(a, rank, dev, seed, skew):
    E = a.E_loc * 8
    g = gen(rank, seed + 7, dev)
    if skew:
        u = torch.rand(a.T, E, generator=g, device=dev).clamp(1e-7, 1 - 1e-7)
        score = -torch.log(-torch.log(u))
        score[:, : a.E_loc] += math.log(2 * skew + 1)
    else:
        score = torch.randn(a.T, E, generator=g, device=dev)
    top, idx = torch.topk(score, a.k, dim=-1)
    return idx, torch.softmax(top.float(), dim=-1).contiguous()


def busiest_rows(idx, a, group):
    E = a.E_loc * 8
    cnt = torch.bincount(idx.flatten(), minlength=E).to(torch.int64)
    dist.all_reduce(cnt, group=group)
    per = cnt.view(8, a.E_loc)
    padded = ((per + 255) // 256 * 256).sum(1) + 256
    return int(padded.max()), float(cnt.sum()) / 8


def step(a, group, x0, routes, layers, dy, kw):
    x = x0.detach().requires_grad_(True)
    h = x
    for (idx, w), (w1p, w2p) in zip(routes, layers):
        h = kosmos.kosmos_moe(group, h, idx, w, w1p, w2p, fuse_wgrad_accumulation=True, **kw)
    h.backward(dy)
    return h


def run_config(a, group, x0, routes, layers, dy, kw, iters, warm):
    for _ in range(warm):
        step(a, group, x0, routes, layers, dy, kw)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        step(a, group, x0, routes, layers, dy, kw)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    peak = torch.cuda.max_memory_allocated() - base
    med = sorted(times)[len(times) // 2]
    t = torch.tensor([med, float(peak)], device=x0.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    st = kf.status(group, raise_on=(kf.STATUS_DUPLICATE, kf.STATUS_ERROR))
    return {"ms": round(t[0].item(), 3), "peak_extra_GB": round(t[1].item() / 1e9, 2), "status": st}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=4096)
    p.add_argument("--I", type=int, default=4096)
    p.add_argument("--T", type=int, default=4096)
    p.add_argument("--E_loc", type=int, default=32)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--iters", type=int, default=7)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--skew", type=float, default=0.0)
    p.add_argument("--capacity_for_skew", action="store_true")
    p.add_argument("--configs", default="percall_all,percall_xp,pool_M=L,pool_M=L/2,pool_M=0")
    p.add_argument("--json", default=None)
    p.add_argument(
        "--mem_cap_gb",
        type=float,
        default=0.0,
        help="cap each process's caching allocator (OOM demonstration)",
    )
    a = p.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    if a.mem_cap_gb:
        total = torch.cuda.get_device_properties(local).total_memory
        torch.cuda.set_per_process_memory_fraction(a.mem_cap_gb * 1e9 / total, local)
    rank = dist.get_rank()
    dev = torch.device("cuda", local)
    L = a.layers
    layers = [make_layer(a, rank, dev, 100 + l) for l in range(L)]
    routes = [make_routing(a, rank, dev, 200 + l, a.skew) for l in range(L)]
    x0 = torch.randn(a.T, a.H, generator=gen(rank, 5, dev), device=dev).bfloat16()
    dy = (torch.randn(a.T, a.H, generator=gen(rank, 6, dev), device=dev) / 8).bfloat16()
    cap_kw = {}
    rows = [busiest_rows(idx, a, group) for idx, _ in routes]
    if a.capacity_for_skew:
        cap_kw = {"capacity_rows": max(r for r, _ in rows)}
    results = {
        "args": vars(a),
        "busiest_rows_max": max(r for r, _ in rows),
        "mean_rows": rows[0][1],
    }
    pools = {}
    for name in a.configs.split(","):
        if name.startswith("percall_"):
            kw = dict(cap_kw, save=name.split("_", 1)[1])
        else:
            m = {
                "pool_M=L": L,
                "pool_M=L/2": L // 2,
                "pool_M=0": 0,
                "pool_M=1": 1,
                "pool_none_M=L/2": L // 2,
                "pool_auto": L,
            }[name]
            evict = "none" if "_none_" in name else "lru"
            pools[name] = kosmos.SavedStatePool(L, m, evict=evict)
            if name == "pool_auto":
                pools[name] = kosmos.SavedStatePool()  # the default: the xp cache sizes itself
            kw = dict(cap_kw, pool=pools[name])
        try:
            r = run_config(a, group, x0, routes, layers, dy, kw, a.iters, a.warm)
        except torch.OutOfMemoryError as e:
            # every rank allocates the same sizes, so every rank fails at the same allocation
            r = {"OOM": str(e).splitlines()[0][:160]}
            import gc

            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if rank == 0:
                print(name, r, flush=True)
            results[name] = r
            continue
        if name in pools:
            rep = pools[name].memory_report()
            r["pool_GB"] = round(rep["total_bytes"] / 1e9, 2)
            pools[name].reset_stats()
            step(a, group, x0, routes, layers, dy, kw)
            r["evictions_per_step"] = pools[name].stats["evictions"]
            r["calls_all_per_step"] = pools[name].stats["calls_all"]
        results[name] = r
        if rank == 0:
            print(name, r, flush=True)
        if name in pools:
            del pools[name]
            torch.cuda.synchronize()
    inst = kf._INSTANCES.matching(group)[0][1]
    results["saved_bytes_per_call_GB"] = {
        k: round(v / 1e9, 3) for k, v in inst.saved_bytes_per_call(inst.capacity_rows).items()
    }
    results["capacity_rows"] = inst.capacity_rows
    if rank == 0:
        print(json.dumps(results), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(results) + "\n")
    kosmos.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
