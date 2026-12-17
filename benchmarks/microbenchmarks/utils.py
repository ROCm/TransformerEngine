#!/usr/bin/env python
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared utilities for microbenchmarks: model configs, timing, throughput, CSV output."""

import csv
import functools
import gc
import itertools
import math
import mmap
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import warnings
import zlib
from pathlib import Path
from types import SimpleNamespace

# MXFP8 is gated off by default on ROCm (NVTE_ROCM_ENABLE_MXFP8=0). Enable it here, before any
# build_recipes() call caches check_mxfp8_support(): a directly run `python benchmark_*.py` builds
# its RECIPES at import time, before pytest loads conftest.py.
os.environ.setdefault("NVTE_ROCM_ENABLE_MXFP8", "1")
# Megatron's launch scripts default to 2 HW queues. With HIP's default 4, TE's high-priority compute
# streams get a 5th queue whose pending event waits slow the main stream (per-expert grouped GEMM ~2x).
os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")

import torch
import torch.utils.benchmark as benchmark

# ---------------------------------------------------------------------------
# Sequence / batch-token sizes
# ---------------------------------------------------------------------------
M_SIZE_LIST = [1024, 2048, 4096, 8192]
# Dense GEMM token counts: micro-batches of 1, 2 and 4 sequences of 8192 tokens.
GEMM_M_SIZE_LIST = [8192, 16384, 32768]

# Shared dtype sweep for TE activation benchmarks. Extend this list to add
# additional precisions such as torch.float16.
DTYPE_LIST = [torch.bfloat16]

DEFAULT_MIN_RUN_TIME_SECONDS = 0.2

# ---------------------------------------------------------------------------
# Model configurations
# ---------------------------------------------------------------------------
# (name, hidden, intermediate, num_q_heads, num_kv_heads, head_dim, tp)
#
# Sources:
# - Llama 3.1 8B   https://huggingface.co/meta-llama/Llama-3.1-8B/blob/main/config.json
# - Llama 3.1 70B  https://huggingface.co/meta-llama/Llama-3.1-70B/blob/main/config.json
# - Llama 3.1 405B https://huggingface.co/meta-llama/Llama-3.1-405B/blob/main/config.json
# - Mistral Large 2 https://huggingface.co/mistralai/Mistral-Large-Instruct-2411/blob/main/config.json
# - Qwen3 32B    https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json
# - Gemma 4 31B  https://huggingface.co/google/gemma-4-31B/blob/main/config.json
# - Qwen 2.5 7B  https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json
# - Qwen 2.5 72B https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json

MODEL_CONFIGS = [
    ("Llama3.1-8B/TP1",      4096, 14336,  32,  8, 128,  1),
    ("Llama3.1-70B/TP1",     8192, 28672,  64,  8, 128,  1),
    ("Llama3.1-70B/TP8",     8192, 28672,  64,  8, 128,  8),
    ("Llama3.1-405B/TP8",   16384, 53248, 128,  8, 128,  8),
    ("Mistral-Large-2/TP8", 12288, 28672,  96,  8, 128,  8),
    ("Qwen3-32B/TP1",        5120, 25600,  64,  8, 128,  1),
    ("Gemma4-31B/TP1",       5376, 21504,  32, 16, 256,  1),
]

# TODO: Remove the old shape set after 2027-01-31. Until then --old-shapes runs it (over
# M_SIZE_LIST), so results stay comparable with earlier runs.
OLD_MODEL_CONFIGS = [
    ("Llama3.1-8B/TP1",   4096,  14336,  32,  8, 128,  1),
    ("Llama3.1-8B/TP8",   4096,  14336,  32,  8, 128,  8),
    ("Llama3.1-70B/TP8",  8192,  28672,  64,  8, 128,  8),
    ("Llama3.1-405B/TP8", 16384, 53248, 128,  8, 128,  8),
    ("Qwen2.5-7B/TP1",  3584, 18944,  28,  4, 128,  1),
    ("Qwen2.5-72B/TP8", 8192, 29568,  64,  8, 128,  8),
]

# Unique (model_name, hidden_size) pairs for element-wise benchmarks
MODEL_HIDDEN_SIZES = [
    ("Llama3.1-8B",   4096),
    ("Llama3.1-70B",  8192),
    ("Llama3.1-405B", 16384),
    ("Qwen2.5-7B",  3584),
    ("Qwen2.5-72B", 8192),
]


def gemm_shapes(configs=None):
    """Generate {case_name: (N, K)} dict from MODEL_CONFIGS.

    Each model contributes up to four GEMM shapes:
      QKV, AttnOut, GateUp (SwiGLU), Down.
    """
    shapes = {}
    for (name, hidden, intermediate, n_q, n_kv, hd, tp) in (configs or MODEL_CONFIGS):
        shapes[f"{name}-QKV"]     = ((n_q * hd + 2 * n_kv * hd) // tp, hidden)
        shapes[f"{name}-AttnOut"] = (hidden, (n_q * hd) // tp)
        shapes[f"{name}-GateUp"]  = ((2 * intermediate) // tp, hidden)
        shapes[f"{name}-Down"]    = (hidden, intermediate // tp)
    return shapes


def generate_gemm_test_cases(configs=None, m_sizes=None, dtypes=None):
    """Generate dense GEMM benchmark cases shared by BF16 and FP8 GEMM."""
    test_cases = []
    active_shapes = gemm_shapes(configs)
    for m_value in (m_sizes or GEMM_M_SIZE_LIST):
        for case_name, (n_value, k_value) in active_shapes.items():
            for dtype in (dtypes or DTYPE_LIST):
                test_cases.append({
                    "Case": case_name,
                    "M": m_value,
                    "N": n_value,
                    "K": k_value,
                    "dtype": dtype,
                })
    return test_cases


# ---------------------------------------------------------------------------
# Low-precision recipe sweep (shared by the dense and grouped GEMM benchmarks)
# ---------------------------------------------------------------------------
# Transformer Engine imports are deferred into the helpers so importing
# utils.py stays free of a GPU / built TE (keeps the non-GEMM benchmarks and
# offline tooling importable).


def _precision_specs():
    """Ordered sweep of (name, recipe factory | None, support check | None).

    A ``None`` factory is the bf16 baseline (no autocast). The fp8 entry uses
    HYBRID delayed scaling and is shared by the dense and grouped GEMM
    benchmarks so their fp8 numbers stay comparable. fp8_block_e8m0 and
    fp8_block_fp32 are the DeepSeek-style Float8BlockScaling recipe (1x128
    activation/gradient blocks, 128x128 weight blocks) with power-of-2 (TE's
    default) or plain FP32 block scales; gfx950 has a separate GEMM kernel for each.
    """
    from transformer_engine.common.recipe import (
        DelayedScaling,
        Float8BlockScaling,
        Format,
        MXFP4BlockScaling,
        MXFP8BlockScaling,
        NVFP4BlockScaling,
    )
    from transformer_engine.pytorch.quantization import (
        check_fp8_block_scaling_support,
        check_fp8_support,
        check_mxfp4_support,
        check_mxfp8_support,
        check_nvfp4_support,
    )

    def block_scaling(fp32_scales):
        def make():
            return Float8BlockScaling(use_f32_scales=fp32_scales)

        def check():
            supported, reason = check_fp8_block_scaling_support()
            if not supported:
                return supported, reason
            # Older TE builds fix the scale format at import (NVTE_FP8_BLOCK_SCALING_FP32_SCALES).
            if make().fp8_quant_fwd_inp.power_2_scale != (not fp32_scales):
                return False, "this TE build can't choose the block scale format per recipe"
            return supported, reason

        return make, check

    return (
        ("bf16", None, None),
        (
            "fp8",
            lambda: DelayedScaling(
                fp8_format=Format.HYBRID,
                amax_history_len=16,
                amax_compute_algo="max",
            ),
            check_fp8_support,
        ),
        ("fp8_block_e8m0", *block_scaling(fp32_scales=False)),
        ("fp8_block_fp32", *block_scaling(fp32_scales=True)),
        ("mxfp8", MXFP8BlockScaling, check_mxfp8_support),
        ("mxfp4", MXFP4BlockScaling, check_mxfp4_support),
        ("nvfp4", NVFP4BlockScaling, check_nvfp4_support),
    )


def build_recipes(names=None):
    """Build an ordered ``{name: recipe_or_None}`` sweep of supported precisions.

    ``bf16`` maps to ``None`` (no autocast). Each low-precision entry is
    included only when its support check passes on the current device;
    unsupported ones are dropped with a short notice. Pass *names* to restrict
    and order the sweep, e.g. ``("bf16", "fp8", "mxfp8", "nvfp4")`` for grouped
    GEMM, which has no MXFP4 grouped kernel.
    """
    specs = _precision_specs()
    if names is not None:
        by_name = {spec[0]: spec for spec in specs}
        specs = tuple(by_name[name] for name in names)
    recipes = {}
    for name, factory, support_check in specs:
        if support_check is not None:
            supported, reason = support_check()
            if not supported:
                print(f"Skipping {name} precision: {reason}")
                continue
        recipes[name] = factory() if factory is not None else None
    return recipes


# gfx950's blockwise FP8 GEMM reads the scale format from this var on every call.
PRECISION_ENV = {
    "fp8_block_e8m0": {"NVTE_FP8_BLOCK_SCALING_FP32_SCALES": None},
    "fp8_block_fp32": {"NVTE_FP8_BLOCK_SCALING_FP32_SCALES": "1"},
}


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

# --interleave R (set via configure_interleave from conftest): every benchmark runs in R rounds
# spread over the session, each with 1/R of the timing budget; merge_rounds pools the rounds.
_ROUNDS = 1


def configure_interleave(rounds):
    """Set the number of interleave rounds (from --interleave)."""
    global _ROUNDS
    _ROUNDS = rounds


def time_func(fn, method="adaptive", min_run_time=DEFAULT_MIN_RUN_TIME_SECONDS):
    """Time *fn* and return ``(median_ms, measurement)``.

    The ``Measurement`` object carries per-sample times accessible via
    ``measurement.times`` (total wall time per run) and
    ``measurement.number_per_run``.

    method: "adaptive" uses adaptive_autorange (good for compute-bound),
            "blocked"  uses blocked_autorange  (good for memory-bound).
    Under ``--interleave R`` each round runs for 1/R of *min_run_time*.
    """
    # Untimed first (pre-warmup) call: the timers size their blocks from their first timed calls,
    # and a slow one-off first call (e.g. lazy kernel load, JIT compilation, algorithm selection,
    # autotuning) can make them pick a too-small block, so each sample includes a sync and
    # measures latency instead of throughput.
    fn()
    torch.cuda.synchronize()
    timer = benchmark.Timer(stmt="fn()", globals={"fn": fn})
    if method == "blocked":
        m = timer.blocked_autorange(min_run_time=min_run_time / _ROUNDS)
    else:
        m = timer.adaptive_autorange(min_run_time=min_run_time / _ROUNDS)
    return m.median * 1e3, m


# Dual wall + GPU-kernel timing. Off by default; enabled per run by
# --kernel-profile (set via configure_kernel_profile from conftest).
_KERNEL_PROFILE = False


def configure_kernel_profile(enabled):
    """Enable/disable dual wall+kernel timing (set from --kernel-profile)."""
    global _KERNEL_PROFILE
    _KERNEL_PROFILE = bool(enabled)


def _prepared_calls(fn, prepare, n):
    """*n* zero-arg calls of *fn*, each bound to its own ``prepare()`` result when given."""
    if prepare is None:
        return [fn] * n
    return [functools.partial(fn, prepare()) for _ in range(n)]


def _kernel_times_profiler_ms(fn, warmup=100, iters=100, prepare=None, block=None):
    """GPU kernel (device) time of each call, in ms, via torch.profiler.

    Profiles ``iters`` back-to-back calls and splits the in-order kernel list into
    per-call groups (matched against one call's kernel sequence), summing the device
    time of each call's kernels; this excludes host launch overhead and host-side
    timing noise. Accurate for single-stream ops; unreliable for concurrent
    multi-stream ops (use the "event" method there). Returns ``None`` (with a
    warning) when no call's kernels fully match. With *prepare*, each call is
    ``fn(prepare())`` with ``prepare`` run before the profiled region, in sessions
    of at most *block* calls.
    """
    from torch.autograd import DeviceType
    from torch.profiler import profile, ProfilerActivity

    def profiled_kernels(n):
        # The previous session's pause lets the GPU clock down; bring it back up first.
        start = time.perf_counter()
        while time.perf_counter() - start < 0.02:
            _prepared_calls(fn, prepare, 1)[0]()
            torch.cuda.synchronize()
        calls = _prepared_calls(fn, prepare, n)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for call in calls:
                call()
            torch.cuda.synchronize()
            # ROCm's profiler drops kernel records still being processed when the session stops.
            time.sleep(0.05)
        return sorted((e for e in prof.events() if e.device_type != DeviceType.CPU),
                      key=lambda e: e.time_range.start)

    for _ in range(warmup):
        _prepared_calls(fn, prepare, 1)[0]()
    torch.cuda.synchronize()
    pattern = max(([e.name for e in profiled_kernels(1)] for _ in range(3)), key=len)
    if not pattern:
        warnings.warn("No kernel records captured; kernel time left empty.")
        return None
    per_call_us, n_kernels = [], 0
    for start in range(0, iters, block or iters):
        kernels = profiled_kernels(min(block or iters, iters - start))
        n_kernels += len(kernels)
        # ROCm's profiler can still drop the odd kernel record, so only fully matched calls count.
        group = []
        for e in kernels:
            if e.name != pattern[len(group)]:
                group = []
                if e.name != pattern[0]:
                    continue
            group.append(e)
            if len(group) == len(pattern):
                per_call_us.append(sum(k.device_time_total for k in group))
                group = []
    if not per_call_us:
        warnings.warn(f"No profiled call matched the {len(pattern)}-kernel pattern "
                      f"({n_kernels} kernel records from {iters} calls); "
                      "kernel time left empty.")
        return None
    return [t / 1e3 for t in per_call_us]


def _kernel_times_event_ms(fn, warmup=100, iters=100, prepare=None, block=None):
    """Elapsed GPU device time of each call, in ms, via CUDA events.

    Records an event on the current stream between consecutive calls of a
    saturated loop, so concurrent multi-stream kernels are measured by their
    overlapped span rather than a per-kernel sum. Handles the multi-stream
    grouped-GEMM path (where a per-kernel sum double-counts overlapping kernels);
    converges to the wall time for device-bound ops. *prepare* / *block* are as in
    :func:`_kernel_times_profiler_ms`.
    """
    for _ in range(warmup):
        _prepared_calls(fn, prepare, 1)[0]()
    torch.cuda.synchronize()
    spans = []
    for start in range(0, iters, block or iters):
        calls = _prepared_calls(fn, prepare, min(block or iters, iters - start))
        torch.cuda.synchronize()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(calls) + 1)]
        events[0].record()
        for call, event in zip(calls, events[1:]):
            call()
            event.record()
        torch.cuda.synchronize()
        spans += [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return spans


# Kernel-time method: "profiler" (default) or "event". A benchmark opts into the
# event makespan for concurrent multi-stream ops (grouped GEMM); setting
# NVTE_MICROBENCH_KERNEL_TIME overrides the method globally for A/B testing.
_KERNEL_TIME_METHOD_ENV = "NVTE_MICROBENCH_KERNEL_TIME"


def _resolve_kernel_method(method):
    env = os.environ.get(_KERNEL_TIME_METHOD_ENV, "").strip().lower()
    if env in ("profiler", "event"):
        return env
    return method or "profiler"


def _kernel_times_ms(fn, warmup=100, iters=100, method=None, prepare=None, block=None):
    """GPU device time of each call (ms, or None) using the resolved kernel-time method.

    Under ``--interleave R`` each round profiles 1/R of *iters* calls.
    """
    iters = math.ceil(iters / _ROUNDS)
    if _resolve_kernel_method(method) == "event":
        return _kernel_times_event_ms(fn, warmup, iters, prepare, block)
    return _kernel_times_profiler_ms(fn, warmup, iters, prepare, block)


# Tensile kernel names spell out every tuning parameter (~900 chars): keep them up to the
# tile and matrix-instruction sizes, plus a checksum of the full name.
_TENSILE_NAME_RE = re.compile(r"^(Cijk_.*?_MT\d+x\d+x\d+_MI\d+x\d+x\d+)_")
# GEMM kernels of all backends, matched on the short name: hipBLASLt (Tensile Cijk_*, rocRoller
# RR_GEMM_*), Triton, CK, HipKittens (micro_tk: blockwise FP8), FlyDSL and AITER.
_GEMM_KERNEL_RE = re.compile(r"^Cijk_|gemm|matmul|gmm|wgrad|micro_tk", re.IGNORECASE)
# CK launches a kernel class through ck_tile::kentry<...>; its first sequence<M, N, K> is the block
# tile. The profiler leaves some names mangled (sequenceIJLi<M>ELi<N>ELi<K>E).
_CK_TILE_RE = re.compile(r"sequence<(\d+), (\d+), (\d+)>|8sequenceIJLi(\d+)ELi(\d+)ELi(\d+)E")


def _qualified_name(name):
    """``ns::func`` of a C++ function name, demangled or Itanium-mangled (``_ZN2ns4funcI...``)."""
    if not name.startswith("_Z"):
        name = name.removeprefix("void ").replace("(anonymous namespace)::", "")
        return re.split(r"[<(]", name, maxsplit=1)[0]
    parts, i = [], re.match(r"_ZN?[KVrL]*", name).end()
    while m := re.match(r"\d+", name[i:]):
        i += m.end() + int(m.group())
        parts.append(name[i - int(m.group()):i])
    return "::".join(p for p in parts if not p.startswith("_GLOBAL__N")) or name[:40]


def _ck_kernel_class(name):
    """The ``...Kernel`` class a CK ``kentry`` launches, from a demangled or mangled name."""
    if not name.startswith("_Z"):
        m = re.search(r"::(\w+Kernel)<", name)
        return m and m.group(1)
    for m in re.finditer(r"(?<!\d)\d+", name):
        ident = name[m.end():m.end() + int(m.group())]
        if ident.endswith("Kernel") and re.fullmatch(r"[A-Za-z_]\w*", ident):
            return ident
    return None


def _short_kernel_name(name):
    """*name* (a profiler kernel record) with a checksum of the full name where it is shortened:
    Tensile names up to the tile and matrix-instruction sizes, C++ kernels (CK, HipKittens, TE)
    to their qualified name, CK kernels to ``ck_tile::<kernel class>[<block tile>]``.
    """
    name = name.removesuffix(".kd").removesuffix(" [clone .kd]")
    crc = f"~{zlib.crc32(name.encode()):08x}"
    m = _TENSILE_NAME_RE.match(name)
    if m:
        return m.group(1) + crc
    if not (name.startswith("_Z") or "<" in name or "(" in name):
        return name
    head = _qualified_name(name)
    if head.endswith("::kentry") and (kernel := _ck_kernel_class(name)):
        head = f"{head.removesuffix('::kentry')}::{kernel}"
        if tile := _CK_TILE_RE.search(name):
            head += f"[{'x'.join(g for g in tile.groups() if g)}]"
    return head + crc


def _count_repeats(names):
    """*names* with each run of N > 1 equal consecutive names written once as ``name*N``."""
    runs = ((name, sum(1 for _ in group)) for name, group in itertools.groupby(names))
    return [name if n == 1 else f"{name}*{n}" for name, n in runs]


def _triton_config_name(name, config):
    """``name[<M>x<N>x<K> key=value ...]`` for a Triton autotuner config."""
    kw = dict(config.kwargs)
    tile = [f"BLOCK_SIZE_{d}" for d in "MNK"]
    parts = ["x".join(str(kw.pop(k)) for k in tile)] if all(k in kw for k in tile) else []
    kw.update(num_warps=config.num_warps, num_stages=config.num_stages)
    return f"{name}[{' '.join(parts + [f'{k}={v}' for k, v in kw.items()])}]"


def gemm_kernel_names(fn, prepare=None):
    """``;``-joined GEMM kernels that one call of *fn* launches, in launch order, for all
    backends (see :data:`_GEMM_KERNEL_RE`): Triton autotuned kernels with the config they run,
    long names shortened (:func:`_short_kernel_name`), and N > 1 consecutive launches of one
    kernel (the per-expert grouped GEMM) as ``name*N``. *prepare* is as in
    :func:`_kernel_times_profiler_ms`.
    """
    from torch.autograd import DeviceType
    from torch.profiler import profile, ProfilerActivity

    # A Triton kernel has one name for all its configs: record the autotuner's pick per launch.
    autotuner = sys.modules.get("triton.runtime.autotuner")
    run = autotuner.Autotuner.run if autotuner else None
    best = (False, [])
    for _ in range(3):  # ROCm's profiler can drop the odd kernel record
        launches = []

        def tracked_run(self, *args, **kwargs):
            out = run(self, *args, **kwargs)
            base, config = getattr(self, "base_fn", None), getattr(self, "best_config", None)
            if base is not None and config is not None and _GEMM_KERNEL_RE.search(base.__name__):
                launches.append((base.__name__, _triton_config_name(base.__name__, config)))
            return out

        call = _prepared_calls(fn, prepare, 1)[0]
        torch.cuda.synchronize()
        if autotuner:
            autotuner.Autotuner.run = tracked_run
        try:
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                call()
                torch.cuda.synchronize()
                time.sleep(0.05)
        finally:
            if autotuner:
                autotuner.Autotuner.run = run
        triton_configs = {}
        for name, config in launches:
            triton_configs.setdefault(name, []).append(config)
        names = []
        for e in sorted((e for e in prof.events() if e.device_type != DeviceType.CPU),
                        key=lambda e: e.time_range.start):
            name = e.name.removesuffix(".kd")
            if triton_configs.get(name):
                names.append(triton_configs[name].pop(0))
            elif _GEMM_KERNEL_RE.search(short := _short_kernel_name(name)):
                names.append(short)
        # Prefer a pass where every Triton launch matched its kernel record; two equal passes
        # are taken as complete.
        complete = not any(triton_configs.values())
        if complete and best == (True, names):
            break
        best = max(best, (complete, names), key=lambda r: (r[0], len(r[1])))
    return ";".join(_count_repeats(best[1]))


def time_func_dual(fn, method="adaptive", min_run_time=DEFAULT_MIN_RUN_TIME_SECONDS,
                   kernel_method=None):
    """Time *fn* and return ``(wall_ms, measurement, kernel_ms)``.

    ``wall_ms`` / ``measurement`` are the host wall-clock timing from
    :func:`time_func`. ``kernel_ms`` is the median GPU kernel (device) time per
    call from :func:`_kernel_times_ms` when kernel profiling is enabled
    (``--kernel-profile``); otherwise it is ``None`` and no profiler pass runs.
    It is also ``None`` when the profiler pass can't attribute kernels to calls.
    ``measurement.kernel_times`` holds the per-call kernel times (or ``None``).
    *kernel_method* selects the measurement ("profiler" default, or "event" for
    concurrent multi-stream ops such as grouped GEMM).
    """
    wall_ms, measurement = time_func(fn, method=method, min_run_time=min_run_time)
    measurement.kernel_times = (_kernel_times_ms(fn, method=kernel_method)
                                if _KERNEL_PROFILE else None)
    kernel_ms = statistics.median(measurement.kernel_times) if measurement.kernel_times else None
    return wall_ms, measurement, kernel_ms


# A backward block keeps this many forward graphs alive (fewer if they'd exceed the byte cap).
_BWD_BLOCK_CALLS = 20
_BWD_BLOCK_BYTES = 16 * 1024**3
_BWD_MIN_BLOCKS = 15


def _bwd_block_calls(fwd_func):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    fwd_out = fwd_func()
    graph_bytes = torch.cuda.memory_allocated() - before
    del fwd_out
    return max(1, min(_BWD_BLOCK_CALLS, _BWD_BLOCK_BYTES // max(graph_bytes, 1)))


def time_backward_dual(fwd_func, bwd_func, min_run_time=DEFAULT_MIN_RUN_TIME_SECONDS,
                       kernel_method=None):
    """Time the backward of *fwd_func* and return ``(wall_ms, measurement, kernel_ms)``.

    *bwd_func* takes one *fwd_func* result, runs its backward and clears the gradients
    it produced. Each block first runs its forwards, then times their backwards back to
    back, so the host runs ahead of the GPU as in the forward timing and no forward time
    is subtracted. The first block is warmup; GC is off while timing, as in
    :func:`time_func`. ``measurement.times`` holds each block's time per call;
    ``kernel_ms`` and ``measurement.kernel_times`` are as in :func:`time_func_dual`.
    Under ``--interleave R`` each round times 1/R of the blocks and of *min_run_time*.
    """
    calls = _bwd_block_calls(fwd_func)
    min_blocks = math.ceil(_BWD_MIN_BLOCKS / _ROUNDS)
    times = []
    for block in itertools.count():
        fwd_outs = [fwd_func() for _ in range(calls)]
        torch.cuda.synchronize()
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter()
            for fwd_out in fwd_outs:
                bwd_func(fwd_out)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        finally:
            if gc_enabled:
                gc.enable()
        del fwd_outs, fwd_out
        if block == 0:
            continue
        times.append(elapsed / calls)
        if len(times) >= min_blocks and sum(times) * calls >= min_run_time / _ROUNDS:
            break
    kernel_times = (_kernel_times_ms(bwd_func, method=kernel_method, prepare=fwd_func, block=calls)
                    if _KERNEL_PROFILE else None)
    kernel_ms = statistics.median(kernel_times) if kernel_times else None
    measurement = SimpleNamespace(times=times, kernel_times=kernel_times)
    return statistics.median(times) * 1e3, measurement, kernel_ms


# ---------------------------------------------------------------------------
# Rotating input buffers (on by default; disable via --no-rotating)
# ---------------------------------------------------------------------------
# Benchmark inputs are cycled through a ring of buffers so that back-to-back
# kernel launches read different input memory and don't benefit from artificial
# cache residency.  Configured from the CLI options via conftest.
_ROTATE_BUFFERS = True
_ROTATE_MB = 0  # rotation memory budget in MB; 0 => auto-size to exceed the LLC
# Ceiling on the rotation ring size. hipBLASLt-bench caps its rotating block
# count at the iteration count (max(cold_iters, iters)) so it never allocates a
# buffer it won't revisit. torch.utils.benchmark picks the iteration count
# adaptively, so there is no fixed value to cap against; we instead bound the
# ring at a fixed maximum (mirroring hipBLASLt's default cold_iters of 1000).
# With the auto budget this ceiling is never reached; it only guards a very
# large explicit --rotating budget on a small buffer, which would otherwise
# allocate a copy per few MB up to the whole budget.
_ROTATE_MAX_BUFFERS = 1000


def _last_level_cache_bytes():
    """Bytes of the last-level cache that buffer rotation must exceed.

    HIP reports ``L2_cache_size`` as the small per-XCD L2 (e.g. 4 MB on gfx950),
    but the real last-level cache is the much larger AMD Infinity Cache.

    Actual last-level/Infinity Cache sizes:
      - gfx942 / gfx950: 256 MB
      - gfx1250:         192 MB

    We use 256 MB for all devices: a slightly oversized ring is harmless (it
    only allocates a little more memory) and avoids per-arch probing.
    """
    return 256 * 1024 * 1024


def _rotation_count(bytes_per_buffer, cache_mult=2.0, min_buffers=2):
    """Number of buffers so the rotation ring spans the requested memory budget.

    With an explicit ``--rotating MB`` the budget is that many megabytes; when
    omitted it is *cache_mult* x the last-level cache (the ~256 MB AMD Infinity
    Cache), so a buffer is evicted before it is reused.  The ring is floored at
    *min_buffers* (so enabling rotation always rotates) and capped at
    ``_ROTATE_MAX_BUFFERS`` (the adaptive-timer analog of hipBLASLt-bench capping
    its block count at the iteration count, so a huge budget on a small buffer
    can't allocate an unbounded ring).
    """
    if bytes_per_buffer <= 0:
        return min_buffers
    if _ROTATE_MB and _ROTATE_MB > 0:
        budget = _ROTATE_MB * 1024 * 1024
    else:
        cache = _last_level_cache_bytes()
        if not cache:
            return min_buffers
        budget = cache_mult * cache
    count = math.ceil(budget / bytes_per_buffer)
    if _ROTATE_MAX_BUFFERS and _ROTATE_MAX_BUFFERS > 0:
        count = min(count, _ROTATE_MAX_BUFFERS)
    return max(min_buffers, count)


def _tensor_nbytes(t):
    """Byte size of a torch tensor, or 0 if it can't be determined."""
    numel = getattr(t, "numel", None)
    element_size = getattr(t, "element_size", None)
    if callable(numel) and callable(element_size):
        return int(numel()) * int(element_size())
    return 0


def rotating(build, *, bytes_per_buffer=None):
    """Return a zero-arg callable yielding an input buffer to time.

    Rotation is on by default: it builds a ring of ``build()`` buffers (spanning
    the ``--rotating MB`` budget, or ~2x the last-level cache when the size is
    omitted) and returns the next one on each call.  With ``--no-rotating`` it
    returns a single cached buffer from ``build()`` on every call, matching the
    original single-buffer behavior.

    ``build`` is a zero-arg callable returning one fresh buffer.
    ``bytes_per_buffer`` overrides the auto-sizing hint for buffers whose byte
    size can't be inferred (e.g. FP8 tensors).
    """
    first = build()
    if not _ROTATE_BUFFERS:
        return lambda: first
    nbytes = bytes_per_buffer if bytes_per_buffer is not None else _tensor_nbytes(first)
    count = _rotation_count(nbytes)
    buffers = [first] + [build() for _ in range(max(0, count - 1))]
    ring = itertools.cycle(buffers)
    return lambda: next(ring)


def make_input(shape, dtype, *, device="cuda", requires_grad=False):
    """Rotation-aware input: a zero-arg callable returning a ``randn`` tensor.

    Honors ``--rotating`` (see :func:`rotating`); on by default, so it returns
    the next tensor in the ring each call (``--no-rotating`` for a single one).
    """
    return rotating(
        lambda: torch.randn(
            *shape, dtype=dtype, device=device, requires_grad=requires_grad
        )
    )


# ---------------------------------------------------------------------------
# Throughput helpers
# ---------------------------------------------------------------------------

def compute_tflops(flops, ms):
    """TFLOPS from operation count and milliseconds."""
    return flops / (ms * 1e-3) / 1e12


def compute_gbps(nbytes, ms):
    """GB/s from byte count and milliseconds."""
    return nbytes / (ms * 1e-3) / 1e9


def make_metric_record(label, ms, unit, throughput,
                       ms_precision=4, throughput_precision=2,
                       measurement=None,
                       kernel_ms=None, kernel_throughput=None):
    """Create a structured metric record for stdout and CSV generation.

    Each record describes one benchmark line item such as "GEMM Forward".
    The harness formats these records for stdout and expands them into
    ``<label> Wall Time (ms)`` / ``<label> Wall <unit>`` columns, plus
    ``<label> Kernel Time (ms)`` / ``<label> Kernel <unit>`` when kernel timing
    is enabled (``--kernel-profile``; the cells are empty when ``kernel_ms`` is None).

    If *measurement* is provided (a ``torch.utils.benchmark.Measurement``),
    the per-sample times are available for the ``--csv-samples`` output.
    """
    return {
        "label": label,
        "ms": ms,
        "unit": unit,
        "throughput": throughput,
        "ms_precision": ms_precision,
        "throughput_precision": throughput_precision,
        "measurement": measurement,
        "kernel_ms": kernel_ms,
        "kernel_throughput": kernel_throughput,
    }


def direction_records(direction, label, unit, throughput,
                      fwd_func, bwd_func, fwd_work, bwd_work, kernel_method=None):
    """Metric records for a forward or a backward timing.

    *direction* is ``"fwd"`` or ``"bwd"``. *throughput* is ``compute_tflops`` or
    ``compute_gbps`` and *fwd_work* / *bwd_work* the matching flops / bytes.
    Forward times *fwd_func* (:func:`time_func_dual`); backward times *bwd_func* on
    *fwd_func* results (:func:`time_backward_dual`). *kernel_method* is forwarded
    ("event" for concurrent multi-stream ops).
    """
    if direction == "fwd":
        ms, measurement, kernel_ms = time_func_dual(fwd_func, kernel_method=kernel_method)
        work = fwd_work
    else:
        ms, measurement, kernel_ms = time_backward_dual(
            fwd_func, bwd_func, kernel_method=kernel_method)
        work = bwd_work
    return [make_metric_record(
        label, ms, unit, throughput(work, ms), measurement=measurement,
        kernel_ms=kernel_ms,
        kernel_throughput=throughput(work, kernel_ms) if kernel_ms else None,
    )]


def _metric_time_key(metric):
    return f"{metric['label']} Wall Time (ms)"


def _metric_throughput_key(metric):
    return f"{metric['label']} Wall {metric['unit']}"


def _metric_kernel_time_key(metric):
    return f"{metric['label']} Kernel Time (ms)"


def _metric_kernel_throughput_key(metric):
    return f"{metric['label']} Kernel {metric['unit']}"


def _format_metric_number(value, precision):
    return f"{value:.{precision}f}"


def _metric_row_from_records(metric_records):
    row = {}
    for metric in metric_records:
        # Significant digits: 4 fixed decimals are 0.1 us steps, ~1% of the shortest times.
        row[_metric_time_key(metric)] = f"{metric['ms']:.6g}"
        row[_metric_throughput_key(metric)] = _format_metric_number(
            metric["throughput"], metric.get("throughput_precision", 2)
        )
        # Kernel columns appear only under --kernel-profile, empty where unmeasured.
        if _KERNEL_PROFILE or metric.get("kernel_ms") is not None:
            km = metric.get("kernel_ms")
            row[_metric_kernel_time_key(metric)] = f"{km:.6g}" if km is not None else ""
            kt = metric.get("kernel_throughput")
            row[_metric_kernel_throughput_key(metric)] = (
                _format_metric_number(kt, metric.get("throughput_precision", 2))
                if kt is not None else ""
            )
        if "kernel_names" in metric:
            row["Kernels"] = metric["kernel_names"]
    return row


def _print_metric_records(metric_records):
    if not metric_records:
        return
    label_width = max(24, *(len(metric["label"]) for metric in metric_records))
    for metric in metric_records:
        ms_str = _format_metric_number(metric["ms"], metric.get("ms_precision", 4))
        throughput_str = _format_metric_number(
            metric["throughput"], metric.get("throughput_precision", 2)
        )
        line = (
            f"  {metric['label']:<{label_width}} {ms_str} ms | "
            f"{throughput_str} {metric['unit']}"
        )
        kernel_ms = metric.get("kernel_ms")
        if kernel_ms is not None:
            k_ms = _format_metric_number(kernel_ms, metric.get("ms_precision", 4))
            kt = metric.get("kernel_throughput")
            k_thr = (_format_metric_number(kt, metric.get("throughput_precision", 2))
                     if kt is not None else "-")
            line += f"  ||  kernel {k_ms} ms | {k_thr} {metric['unit']}"
        print(line)


# ---------------------------------------------------------------------------
# pytest-based execution support
# ---------------------------------------------------------------------------
# conftest.py drives the microbenchmarks under pytest via the framework-agnostic
# helpers below (no pytest import here, so importing utils.py never requires it).
# Results are collected per family (test module) and written with the CSV / samples
# schema the dashboard ingest consumes.

# Backward runs on the autograd device thread; spread over cores that schedutil keeps at
# partial-load clocks, launch-bound backward wall time flips up to 2x between runs.
_PIN_CPUS = 4
_CPU_SYSFS = Path("/sys/devices/system/cpu")

# Runs as a separate process: EOF on stdin without a prior message means the benchmark process
# died without calling restore(), so put the governors ("path=old" args) back.
# Reads one byte, not up to EOF: forked workers may hold the pipe open after restore().
_GOVERNOR_GUARD = r"""
import sys
if not sys.stdin.buffer.read(1):
    for arg in sys.argv[1:]:
        path, _, old = arg.rpartition("=")
        try:
            open(path, "w").write(old)
        except OSError:
            pass
"""


def _parse_cpulist(text):
    cpus = set()
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _gpu_local_cores():
    """Physical cores (one per SMT pair) on the NUMA node of cuda:0 that we may run on."""
    allowed = os.sched_getaffinity(0)
    cpus = allowed
    try:
        node = int(Path(f"/sys/bus/pci/devices/{_gpu_pci()}/numa_node").read_text())
        if node >= 0:
            node_cpus = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
            cpus = (_parse_cpulist(node_cpus) & allowed) or allowed
    except (OSError, ValueError):
        pass
    cores = []
    for cpu in sorted(cpus):
        try:
            siblings = (_CPU_SYSFS / f"cpu{cpu}/topology/thread_siblings_list").read_text()
            if cpu != min(_parse_cpulist(siblings) & cpus):
                continue
        except (OSError, ValueError):
            pass
        cores.append(cpu)
    return cores


def pin_cpus():
    """Pin the run to a few GPU-local physical cores and set them to the performance governor.

    The main thread gets the cores; threads it creates later (the autograd device thread)
    inherit them. The threads that already exist after HIP init (HIP/ROCr helpers, incl. a
    busy event-polling one) go to the cores' SMT siblings: the multi-stream grouped GEMM
    path runs ~1.6x slower when that helper lands on another CCD or socket than the main
    thread, and slower still when it shares the main thread's cores (the fallback when the
    process may not use the siblings).
    The cores are split into groups of ``_PIN_CPUS`` and the GPU id picks the group, so runs
    on other GPUs of the node use different ones (wrapping around if there are fewer groups).
    The governor needs root; without it only the pinning is applied. Returns a namespace
    with ``description`` and ``restore()``, which puts the previous governors back; if the
    process dies first (killed, crashed), a watchdog process puts them back instead.
    """
    torch.cuda.init()
    allowed = os.sched_getaffinity(0)
    cores = _gpu_local_cores()
    try:
        gpu = int((os.environ.get("HIP_VISIBLE_DEVICES", "") or "0").split(",")[0])
    except ValueError:
        gpu = 0
    groups = len(cores) // _PIN_CPUS
    if groups < 1:
        cpus = cores
    else:
        start = _PIN_CPUS * ((gpu + 1) % groups)
        cpus = cores[start:start + _PIN_CPUS]
    siblings = set()
    for cpu in cpus:
        try:
            siblings |= _parse_cpulist((_CPU_SYSFS / f"cpu{cpu}/topology/thread_siblings_list").read_text())
        except (OSError, ValueError):
            pass
    helpers = sorted((siblings & allowed) - set(cpus)) or cpus
    main = threading.get_native_id()
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != main:
            try:
                os.sched_setaffinity(int(tid), helpers)
            except OSError:
                pass
    os.sched_setaffinity(0, cpus)

    previous, error = {}, None
    for cpu in cpus:
        # CPUs that share a cpufreq policy link to the same governor file.
        path = (_CPU_SYSFS / f"cpu{cpu}/cpufreq/scaling_governor").resolve()
        if path in previous:
            continue
        try:
            old = path.read_text().strip()
            path.write_text("performance")
            previous[path] = old
        except OSError as e:
            error = e
    guard = None

    def restore():
        for path, old in previous.items():
            try:
                path.write_text(old)
            except OSError:
                pass
        if guard is not None:
            guard.communicate(b"restored")

    if previous:
        try:
            # Own session, so a terminal Ctrl-C doesn't kill the guard along with the benchmark.
            guard = subprocess.Popen(
                [sys.executable, "-c", _GOVERNOR_GUARD, *(f"{p}={old}" for p, old in previous.items())],
                stdin=subprocess.PIPE, start_new_session=True)
        except BaseException:
            restore()
            raise

    governor = "performance governor" if error is None else f"governor unchanged: {error}"
    return SimpleNamespace(
        description=f"main thread pinned to cpus {','.join(map(str, cpus))}, helper threads to "
                    f"{','.join(map(str, helpers))} ({governor})",
        restore=restore)

def configure_rotating(rotating, no_rotating):
    """Set module-level input-rotation state from parsed options."""
    global _ROTATE_BUFFERS, _ROTATE_MB
    if rotating is not None and rotating < 0:
        raise ValueError("--rotating expects a non-negative size in MB")
    _ROTATE_BUFFERS = not no_rotating
    _ROTATE_MB = rotating or 0


def apply_backend_env(monkeypatch, env):
    """Force a kernel backend for one test by setting/unsetting env vars.

    A ``None`` value unsets the var, so forcing one backend cleanly clears the
    toggles that would select a competing one; pytest restores them afterwards.
    """
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)


@functools.lru_cache(maxsize=1)
def _te_install_root():
    import transformer_engine as _te
    return Path(_te.__file__).resolve().parent


@functools.lru_cache(maxsize=1)
def _te_py_source():
    chunks = []
    for p in _te_install_root().rglob("*.py"):
        try:
            chunks.append(p.read_text(errors="ignore"))
        except OSError:
            pass
    return "\n".join(chunks)


@functools.lru_cache(maxsize=1)
def _te_loaded_libs():
    """Paths of libtransformer_engine*.so mapped into this process.

    Catches the compiled lib that a source/editable install keeps at the repo
    root -- outside the package dir _te_install_root scans.
    """
    libs = []
    seen = set()
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                parts = line.split(None, 5)
                path = parts[5].strip() if len(parts) >= 6 else ""
                if path.endswith(".so") and "libtransformer_engine" in path and path not in seen:
                    seen.add(path)
                    libs.append(Path(path))
    except OSError:
        pass
    return libs


@functools.lru_cache(maxsize=None)
def te_honors_env(varname):
    """True if the installed TE build reads *varname* (python dispatch or compiled .so).

    Lets a benchmark skip a forced backend on builds that predate its dispatch,
    instead of silently measuring the default (which shows up as a phantom
    regression in a long-running history sweep).
    """
    try:
        root = _te_install_root()
    except Exception:
        return False
    if varname in _te_py_source():
        return True
    needle = varname.encode()
    # Include the compiled TE lib actually loaded into the process: a source/
    # editable install keeps libtransformer_engine.so at the repo root, outside
    # the package dir _te_install_root scans.
    for so in list(root.rglob("*.so")) + _te_loaded_libs():
        try:
            with open(so, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                if mm.find(needle) != -1:
                    return True
        except (OSError, ValueError):
            pass
    return False


class _FamilyResults:
    """Accumulated rows / samples for one benchmark family."""

    def __init__(self):
        self.param_columns = None
        self.metric_columns = None
        self.rows = []
        self.case_metrics = []


def _stringify_params(case_params):
    return {k: (str(v) if isinstance(v, torch.dtype) else v) for k, v in case_params.items()}


def record_bench(store, family, case_params, metric_records, node_name=""):
    """Record one benchmark case into *store* (a dict keyed by *family*)."""
    fam = store.setdefault(family, _FamilyResults())
    metric_row = _metric_row_from_records(metric_records)
    metric_columns = list(metric_row.keys())
    if fam.param_columns is None:
        fam.param_columns = list(case_params.keys())
        fam.metric_columns = metric_columns
    elif metric_columns != fam.metric_columns:
        raise ValueError(
            f"Inconsistent metric columns for {family}: "
            f"expected {fam.metric_columns}, got {metric_columns}"
        )
    row = _stringify_params(case_params)
    row.update(metric_row)
    fam.rows.append(row)
    fam.case_metrics.append((_stringify_params(case_params), metric_records, node_name))


def merge_rounds(rounds):
    """Pool the metric records of one case's ``--interleave`` rounds (a list of record lists).

    Wall and kernel time are the medians of all rounds' samples. Throughputs are rescaled to
    the pooled times.
    """
    merged = []
    for parts in zip(*rounds):
        first = parts[0]
        times = [t for m in parts for t in m["measurement"].times]
        kernel_times = [t for m in parts
                        for t in getattr(m["measurement"], "kernel_times", None) or []]
        ms = statistics.median(times) * 1e3
        rec = dict(first, ms=ms, throughput=first["throughput"] * first["ms"] / ms,
                   measurement=SimpleNamespace(times=times, kernel_times=kernel_times or None))
        if kernel_times:
            ref = next(m for m in parts if m.get("kernel_ms") is not None)
            k_ms = statistics.median(kernel_times)
            k_thr = ref.get("kernel_throughput")
            rec["kernel_ms"] = k_ms
            rec["kernel_throughput"] = k_thr * ref["kernel_ms"] / k_ms if k_thr else None
        if "kernel_names" in first:
            rec["kernel_names"] = " | ".join(dict.fromkeys(m["kernel_names"] for m in parts))
        merged.append(rec)
    return merged


def print_case(case_params, metric_records):
    """Print a case header and its metric lines (reused stdout format)."""
    label = "  ".join(f"{k}={v}" for k, v in case_params.items())
    print(f"\n{'='*60}\nTesting: {label}\n{'='*60}")
    _print_metric_records(metric_records)


def _write_csv(path, rows, columns):
    """Write list-of-dict *rows* to *path* with header *columns*."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_bench_outputs(store, *, csv=None, csv_samples=None):
    """Write per-family CSV / samples outputs; return paths written."""
    # When an explicit filename is given but several families run in one session
    # (e.g. `pytest .`), insert the family name so they don't overwrite each other.
    multi = sum(1 for fam in store.values() if fam.rows) > 1

    def _dest(explicit, family, default_name):
        if not isinstance(explicit, str):
            return default_name
        if not multi:
            return explicit
        p = Path(explicit)
        return str(p.with_name(f"{p.stem}-{family}{p.suffix}"))

    written = []
    for family, fam in store.items():
        if not fam.rows:
            continue
        if csv is not None:
            out = _dest(csv, family, f"{family}.csv")
            _write_csv(out, fam.rows, fam.param_columns + fam.metric_columns)
            written.append(out)
        if csv_samples is not None:
            sout = _dest(csv_samples, family, f"{family}_samples.csv")
            sample_rows = _sample_rows(fam)
            if sample_rows:
                _write_csv(sout, sample_rows,
                           fam.param_columns + ["label", "sample_idx", "time_ms"])
                written.append(sout)
    return written


def _sample_rows(fam):
    """Flatten a family's per-iteration timing measurements into long rows."""
    rows = []
    for case_params, records, _node in fam.case_metrics:
        for metric in records:
            m = metric.get("measurement")
            if m is None:
                continue
            for i, t in enumerate(m.times):
                sr = dict(case_params)
                sr["label"] = metric["label"]
                sr["sample_idx"] = i
                sr["time_ms"] = round(t * 1e3, 6)
                rows.append(sr)
    return rows


# ---------------------------------------------------------------------------
# Dashboard run: one pytest session -> one run dir of born-tagged CSVs + samples/
# + run_info.txt, ready for the TE-dashboard ingest. Replaces the shell runner.
# ---------------------------------------------------------------------------

def _detect_gpu_model():
    """Short GPU token (e.g. ``MI355X``) from torch's device name, else None."""
    import re
    try:
        name = torch.cuda.get_device_name(0)
    except Exception:
        return None
    m = re.search(r"MI\s?\d{3,4}[A-Za-z]*", name)
    return m.group(0).replace(" ", "").upper() if m else None


def _gpu_pci():
    """PCI BDF of the active GPU (torch device 0), e.g. ``0000:75:00.0``; '' if unknown."""
    try:
        p = torch.cuda.get_device_properties(0)
        return "%04x:%02x:%02x.0" % (p.pci_domain_id, p.pci_bus_id, p.pci_device_id)
    except Exception:
        return ""


def _git(repo, *args):
    """Output of ``git -C repo args`` (stripped), or '' on failure."""
    # safe.directory=* bypasses git's dubious-ownership guard when the repo
    # is bind-mounted into a container under a different uid.
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(repo), *args],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _te_source_repo():
    """Root of the git checkout the imported TE runs from (editable install), else None."""
    try:
        pkg = _te_install_root()
    except Exception:
        return None
    top = _git(pkg, "rev-parse", "--show-toplevel")
    # A non-editable install can still sit inside some other repo (e.g. a venv in a checkout).
    return pkg.parent if top and Path(top).resolve() == pkg.parent else None


def _dashboard_run_meta(model=None, te_repo=None):
    """Run metadata: run timestamp, git sha/date, GPU model, visible GPU id, host.

    *model* overrides the auto-detected GPU model when given (e.g. --gpu-model).
    The sha/date are those of the TE checkout *te_repo* (--te-repo); by default the
    checkout of an editable TE install, else this benchmark directory's checkout.
    ``bench_sha`` is the commit of this benchmark directory.
    """
    import datetime

    here = Path(__file__).resolve().parent
    repo = te_repo or _te_source_repo() or here
    sha = _git(repo, "rev-parse", "HEAD")
    gpu = (os.environ.get("HIP_VISIBLE_DEVICES", "") or "0").split(",")[0].strip() or "0"
    now = datetime.datetime.now().astimezone()
    return {
        "run_ts": now.isoformat(timespec="seconds"),
        "stamp": now.strftime("%Y-%m-%dT%H-%M-%S"),
        "sha": sha,
        "short": sha[:12] or "unknown",
        "cdate": _git(repo, "show", "-s", "--format=%cI", "HEAD"),
        "bench_sha": _git(here, "rev-parse", "HEAD"),
        "model": model or _detect_gpu_model(),
        "gpu": gpu,
        "gpu_bdf": _gpu_pci(),
        "host": os.uname().nodename.split(".")[0],
    }


def _write_run_info(path, meta):
    """Write a small version/machine manifest alongside a run's CSVs."""
    import datetime
    import importlib

    def ver(mod):
        try:
            return getattr(importlib.import_module(mod), "__version__", "?")
        except Exception:
            return "?"

    def read(p):
        try:
            return Path(p).read_text().strip()
        except OSError:
            return ""

    rocm = read("/opt/rocm/.info/version") or getattr(torch.version, "hip", "") or "?"
    info = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": meta["host"],
        "gpu_id": meta["gpu"],
        "gpu_bdf": meta.get("gpu_bdf") or "?",
        "arch": meta["model"],
        "te_commit": meta["sha"],
        "harness": meta.get("bench_sha") or "?",
        "te": ver("transformer_engine"),
        "pytorch": ver("torch"),
        "triton": ver("triton"),
        "jax": ver("jax"),
        "rocm": rocm,
        "amdgpu_drv": read("/sys/module/amdgpu/version") or "?",
        "kernel": os.uname().release,
        "cpus": meta.get("cpus") or "unpinned",
        "hw_queues": os.environ.get("GPU_MAX_HW_QUEUES", "HIP default"),
        "interleave": meta.get("interleave", 1),
        "gpu_check": meta.get("gpu_check") or "?",
    }
    path.write_text("".join(f"{k + ':':12}{v}\n" for k, v in info.items()))


def _dashboard_run_dir(out_base, meta):
    """Run dir path from run metadata: ``<out_base>/<node>/<datetime>_<commit>/``."""
    node = f"{meta['model']}_{meta['host']}_gpu{meta['gpu']}"
    if meta["gpu_bdf"]:
        node += "_" + meta["gpu_bdf"].replace(":", "-").replace(".", "-")
    return Path(out_base) / node / f"{meta['stamp']}_{meta['short']}"


def dashboard_run_plan(out_base="results", model=None, te_repo=None):
    """Resolve (meta, run_dir) for a dashboard run without writing anything."""
    meta = _dashboard_run_meta(model=model, te_repo=te_repo)
    return SimpleNamespace(meta=meta, run_dir=_dashboard_run_dir(out_base, meta))


def write_dashboard_run(store, *, out_base="results", csv_samples=None, meta=None, model=None):
    """Write one dashboard run and return the run dir.

    Layout: ``<out_base>/<arch>_<host>_gpu<id>_<pci>/<datetime>_<commit>/``. Per-family
    CSVs are born-tagged with run_ts/commit_sha/commit_date (so dashboard_ingest.py
    consumes them directly); per-iteration samples land untagged under ``samples/``;
    ``run_info.txt`` records versions + machine. Pass *meta* from
    :func:`dashboard_run_plan` to reuse the metadata resolved at session start.
    """
    if meta is None:
        meta = _dashboard_run_meta(model=model)
    run_dir = _dashboard_run_dir(out_base, meta)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    _write_run_info(run_dir / "run_info.txt", meta)

    tag = {"run_ts": meta["run_ts"], "commit_sha": meta["sha"], "commit_date": meta["cdate"]}
    tag_cols = list(tag)
    for family, fam in store.items():
        if not fam.rows:
            continue
        rows = [{**tag, **row} for row in fam.rows]
        _write_csv(run_dir / f"{family}.csv", rows,
                   tag_cols + fam.param_columns + fam.metric_columns)
        if csv_samples is not None:
            sample_rows = _sample_rows(fam)
            if sample_rows:
                _write_csv(run_dir / "samples" / f"{family}_samples.csv", sample_rows,
                           fam.param_columns + ["label", "sample_idx", "time_ms"])
    return run_dir


def _result_rows(store):
    """Flatten *store* into (suite, name, wall_ms, wall_thr, kernel_ms, kernel_thr, unit) rows."""
    rows = []
    for family, fam in store.items():
        suite = family[len("benchmark_"):] if family.startswith("benchmark_") else family
        for _case_params, records, node_name in fam.case_metrics:
            base = node_name
            if base.endswith("]") and "[" in base:
                base = base[base.index("[") + 1 : -1]  # keep the parametrize id
            for m in records:
                name = base if len(records) == 1 else f"{base} {m['label']}"
                rows.append((
                    suite, name, m["ms"], m["throughput"],
                    m.get("kernel_ms"), m.get("kernel_throughput"), m["unit"],
                ))
    return rows


def format_results_table(store):
    """Render the results as a Markdown table (times in ms) with a caption line."""
    rows = _result_rows(store)
    if not rows:
        return ""
    has_kernel = any(r[4] is not None for r in rows)

    def ms_cell(v):
        return "-" if v is None else f"{v:.4f}"

    def thr_cell(v, unit):
        return "-" if v is None else f"{v:.2f} {unit}"

    headers = ["Benchmark", "Config", "Wall Median (ms)", "Wall Throughput"]
    if has_kernel:
        headers += ["Kernel Median (ms)", "Kernel Throughput"]
    body = []
    for suite, name, wall_ms, wall_thr, kernel_ms, kernel_thr, unit in sorted(
        rows, key=lambda r: (r[0], r[1])
    ):
        cells = [suite, name, ms_cell(wall_ms), thr_cell(wall_thr, unit)]
        if has_kernel:
            cells += [ms_cell(kernel_ms), thr_cell(kernel_thr, unit)]
        body.append(cells)
    widths = [max(len(headers[i]), *(len(r[i]) for r in body)) for i in range(len(headers))]

    def row(cells):
        # Left-align the text columns (Benchmark, Config); right-align the numerics.
        padded = [
            c.ljust(widths[i]) if i <= 1 else c.rjust(widths[i]) for i, c in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    align = [
        ":" + "-" * (widths[i] - 1) if i <= 1 else "-" * (widths[i] - 1) + ":"
        for i in range(len(headers))
    ]
    caption = f"benchmark: {len(body)} tests"
    return "\n".join(
        [caption, "", row(headers), "| " + " | ".join(align) + " |", *(row(r) for r in body)]
    )


_THROUGHPUT_UNITS = frozenset({"TFLOPS", "GB/s"})
_AGG_COLLAPSE_ALWAYS = frozenset({"Case", "dtype"})


def _aggregate_rows(store):
    """Work-weighted harmonic-mean throughput per (suite, group), collapsing shape/size axes."""
    agg = {}
    order = []
    for family, fam in store.items():
        suite = family[len("benchmark_"):] if family.startswith("benchmark_") else family
        params = fam.param_columns or []
        for case_params, records, _node in fam.case_metrics:
            group_cols = [
                c for c in params
                if c not in _AGG_COLLAPSE_ALWAYS and isinstance(case_params.get(c), str)
            ]
            group = tuple((c, case_params[c]) for c in group_cols)
            for m in records:
                if m["unit"] not in _THROUGHPUT_UNITS:
                    continue
                thr = m["throughput"]
                wall_ms = m["ms"]
                if thr is None or not (thr > 0) or not (wall_ms > 0):
                    continue
                key = (suite, m["label"], group, m["unit"])
                a = agg.get(key)
                if a is None:
                    a = agg[key] = {"wall_work": 0.0, "wall_time": 0.0,
                                    "kern_work": 0.0, "kern_time": 0.0, "n": 0, "kern_n": 0}
                    order.append(key)
                a["wall_work"] += thr * wall_ms
                a["wall_time"] += wall_ms
                a["n"] += 1
                k_ms, k_thr = m.get("kernel_ms"), m.get("kernel_throughput")
                if k_ms and k_thr and k_ms > 0:
                    a["kern_work"] += k_thr * k_ms
                    a["kern_time"] += k_ms
                    a["kern_n"] += 1
    return agg, order


def format_aggregate_table(store):
    """Render per-group aggregate throughput (work-weighted harmonic mean) below the table."""
    agg, order = _aggregate_rows(store)
    if not agg:
        return ""
    # Include the metric label in the group text only when a suite emits more than one.
    labels_per_suite = {}
    for suite, label, _group, _unit in order:
        labels_per_suite.setdefault(suite, set()).add(label)

    has_kernel = any(a["kern_time"] > 0 for a in agg.values())

    def thr_cell(work, time, unit):
        return f"{work / time:.2f} {unit}" if time > 0 else "-"

    headers = ["Benchmark", "Group", "n", "Wall Throughput"]
    if has_kernel:
        headers += ["Kernel Throughput"]
    body = []
    for key in order:
        suite, label, group, unit = key
        a = agg[key]
        parts = [f"{c}={v}" for c, v in group]
        if len(labels_per_suite[suite]) > 1:
            parts.insert(0, label)
        group_text = "  ".join(parts) or "all"
        cells = [suite, group_text, str(a["n"]), thr_cell(a["wall_work"], a["wall_time"], unit)]
        if has_kernel:
            kernel = thr_cell(a["kern_work"], a["kern_time"], unit)
            if 0 < a["kern_n"] < a["n"]:
                kernel += f" ({a['kern_n']}/{a['n']})"
            cells.append(kernel)
        body.append(cells)
    body.sort(key=lambda r: (r[0], r[1]))
    widths = [max(len(headers[i]), *(len(r[i]) for r in body)) for i in range(len(headers))]

    def row(cells):
        # Left-align the text columns (Benchmark, Group); right-align n / throughputs.
        padded = [
            c.ljust(widths[i]) if i <= 1 else c.rjust(widths[i]) for i, c in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    align = [
        ":" + "-" * (widths[i] - 1) if i <= 1 else "-" * (widths[i] - 1) + ":"
        for i in range(len(headers))
    ]
    caption = (f"aggregate throughput (work-weighted harmonic mean over shapes): "
               f"{len(body)} groups")
    if any(0 < a["kern_n"] < a["n"] for a in agg.values()):
        caption += "; (k/n): kernel throughput over the k of n shapes with a kernel time"
    return "\n".join(
        [caption, "", row(headers), "| " + " | ".join(align) + " |", *(row(r) for r in body)]
    )
