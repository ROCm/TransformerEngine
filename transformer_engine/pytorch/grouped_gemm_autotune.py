# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information

"""Opt-in on-the-fly autotuning for grouped GEMM (bf16/fp8/mxfp8, fwd + bwd).

When ``NVTE_AUTOTUNE_KERNELS=1`` (ROCm only), each grouped GEMM issued through
``general_grouped_gemm`` -- forward (TN), dgrad (NN), and wgrad (NT) -- picks the
fastest backend for its shape+layout+in_format by measuring the candidates once (GPU
time, see :func:`_do_bench_ms`) and caching the winner. TE's own pick for the format is
kept unless another backend is faster by more than ``_MIN_GAIN`` and by more than the
host time it adds per call. The candidates are the backends behind that entry point --
per-expert GEMMs on several streams (hipBLASLt or HipKittens), and the CK_Tile and
HipKittens grouped GEMMs -- plus the Triton grouped GEMM (bf16 only). The pure selection
lives in :mod:`kernel_router`; this module supplies the backend candidates and the
process-global router.

The env vars are intentionally op-agnostic (``NVTE_AUTOTUNE_KERNELS`` /
``NVTE_AUTOTUNE_KERNELS_VERBOSE``) so the same switches govern future autotuned ops.

Scope / safety:

* Forward, dgrad, and wgrad grouped GEMMs are routed; each layout is a distinct
  route key, measured independently.
* The C++ backends are selected by transiently setting env vars. Each candidate sets
  all of them, so a global setting can't change what it runs, including the
  per-expert GEMMs a grouped kernel falls back to:

  - ``hipblaslt``: per-expert hipBLASLt GEMMs (bf16, fp8, mxfp8);
  - ``hipkittens_per_expert``: per-expert HipKittens GEMMs (mxfp8 on gfx950 and
    gfx1250, bf16 on gfx1250); TE's default for mxfp8;
  - ``ck_tile``: the CK_Tile grouped GEMM (bf16, fp8, num_gemms > 1), falling back
    to per-expert hipBLASLt for shapes it doesn't take;
  - ``hipkittens_grouped``: the HipKittens grouped GEMM (mxfp8 on gfx950, num_gemms
    > 1). It needs 256-aligned expert dims; else the C++ path falls back to CK, then
    to per-expert HipKittens. It is deliberately the *only* mxfp8 cutlass-family
    candidate: the C++ HK-enable flag is a process-lifetime static frozen on first
    use, so a second competing env config could not switch backends at runtime and
    might pin the wrong one.

  Triton is a candidate for bf16. The separate global ``NVTE_USE_GROUPED_GEMM_TRITON``
  flag (which forces Triton for all layouts) is independent of and mutually exclusive
  with this path. With fewer than two candidates for a call (e.g. one group), the call
  runs un-routed.
* Only the *input* is quantized (fp8/mxfp8); the GEMM output is bf16 with no
  output quantizer, so repeated measurement never mutates quantizer amax state.
  Output-quantized calls (debug, fp8 output) are excluded and delegated.
* The Triton candidate runs TN/NN directly; NT (wgrad) runs into a fresh 3D packed
  buffer (as the ``use_grouped_gemm_triton`` path allocates) and copies the result
  back into the per-group output list.
* Timing is side-effect-free: candidates are measured into a scratch clone of the
  output with ``accumulate=False``, so re-running them can never corrupt a fused
  ``main_grad`` (wgrad accumulation) or any real output. Only the chosen winner is
  then run once into the real output with the real arguments.
* The deferred-wgrad path (``wgrad_store``) is left untouched.
* Off by default; ``NVTE_AUTOTUNE_KERNELS_VERBOSE=1`` adds per-call selection logging
  (cache hit/miss, route key, per-backend timings, winner).

"""
from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass

import torch
from torch.utils.cpp_extension import IS_HIP_EXTENSION

from .cpp_extensions import general_grouped_gemm
from .kernel_router import AutotuneRouter, RouteKey, make_route_key
from .utils import get_device_compute_capability

# Op-agnostic autotune switches, shared by any future autotuned op.
_MASTER_ENV = "NVTE_AUTOTUNE_KERNELS"
_VERBOSE_ENV = "NVTE_AUTOTUNE_KERNELS_VERBOSE"

# Untimed calls before timing, to keep first-call costs (JIT compiles, kernel loads,
# hipBLASLt's own algo tuning) out of the measured region.
_WARMUP_ITERS = 3
# GPU-only timing (see _do_bench_ms): untimed and timed GPU time per measurement, at least
# _MIN_REPS timed calls, and at most _MAX_CALLS calls (they must fit in the GPU's queues)
# or _MAX_QUEUE_MS of host time to queue them.
_WARMUP_MS = 25.0
_REP_MS = 100.0
_MIN_REPS = 5
_MAX_CALLS = 200
_MAX_QUEUE_MS = 100.0
_PROBE_SLEEP_MS = 10.0
_HOST_REPS = 5
_FLUSH_BYTES = 256 << 20
_FLUSH_HOST_MS = 0.02  # host time of the L2 flush and the two events per timed call
# A candidate replaces TE's default backend only if faster by more than this fraction (and by
# more than the host time it adds; see AutotuneRouter).
_MIN_GAIN = 0.03

_HIPBLASLT_ENV = "NVTE_ROCM_USE_HIPBLASLT"  # 1: hipBLASLt, 0: HipKittens where it can
_HIPBLASLT_MXFP8_ENV = "NVTE_ROCM_USE_HIPBLASLT_MXFP8"  # deprecated alias; 1 forces hipBLASLt

# Formats HipKittens' dense GEMMs take, per compute capability (common/gemm/kittens):
# MXFP8 on gfx950 and gfx1250, BF16/FP16 on gfx1250.
_HIPKITTENS_FORMATS = {(9, 5): ("mxfp8",), (12, 5): ("bf16", "mxfp8")}


def _autotune_enabled() -> bool:
    return IS_HIP_EXTENSION and os.getenv(_MASTER_ENV, "0") == "1"


def _verbose() -> bool:
    return os.getenv(_VERBOSE_ENV, "0") == "1"


_last_log: str | None = None


def _format_time(r) -> str:
    """``name=<GPU ms>ms`` of a timed candidate, with its host time if known."""
    host = f" (host {r.host_ms:.4f})" if r.host_ms is not None else ""
    return f"{r.name}={r.time_ms:.4f}ms{host}"


def _log_selection(sel) -> None:
    """Print one line per call: cache hit/miss, the route key, what was tried
    (timings or skip reason), and the winner. Consecutive identical lines are
    collapsed so a steady state (repeated cache hits for one shape) logs once."""
    global _last_log
    key = sel.key
    ks = (
        f"G={key.num_groups} N={key.N} K={key.K} in_format={key.in_format} "
        f"layout={key.layout} size_bin={key.size_bin}"
    )
    if sel.from_cache:
        return
    elif not sel.reports:
        line = f"[te-autotune] cache MISS [{ks}] nothing to choose -> un-routed"
    else:
        tried = []
        for r in sel.reports:
            if not r.available:
                tried.append(f"{r.name}=unavailable")
            elif r.error:
                tried.append(f"{r.name}=ERROR({r.error})")
            elif r.time_ms is None:
                tried.append(f"{r.name}=rejected")
            else:
                tried.append(_format_time(r))
        line = (
            f"[te-autotune] cache MISS [{ks}] tried: {', '.join(tried)} "
            f"-> selected {sel.winner or 'un-routed'}"
        )
    if line != _last_log:
        print(line, flush=True)
        _last_log = line


@contextlib.contextmanager
def _env(**overrides):
    """Temporarily set/unset env vars; None removes. The C++ grouped-GEMM
    dispatch reads these per call, so each invocation sets them transiently --
    backward (which does not enter this path) is never affected."""
    prev = {k: os.environ.get(k) for k in overrides}
    for k, v in overrides.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@dataclass
class _GGCall:
    """Everything needed to (re)issue one ``general_grouped_gemm`` call, for any
    of the three grouped GEMMs (fprop TN, dgrad NN, wgrad NT). ``out`` is always
    the list ``general_grouped_gemm`` expects; ``N``/``K`` are the weight dims,
    passed by the caller so the route key is stable per layer across layouts."""

    A: list
    B: list
    out: list
    quantization_params: list
    out_dtype: object
    m_splits: list
    layout: str
    N: int
    K: int
    gemm_kwargs: dict

    @property
    def num_groups(self) -> int:
        return len(self.m_splits)


class _GroupedGemmBackend:
    """A grouped-GEMM backend reached through ``general_grouped_gemm``, selected by
    transiently toggling env vars. Availability is format-gated; ``needs_multi``
    requires num_groups > 1 (the C++ path only takes the grouped fast path with more
    than one group)."""

    def __init__(self, name, env, *, formats, needs_multi=False):
        self.name = name
        self._env = dict(env)
        self._formats = frozenset(formats)
        self._needs_multi = needs_multi

    def available(self, key: RouteKey) -> bool:
        if key.in_format not in self._formats:
            return False
        if self._needs_multi and key.num_groups <= 1:
            return False
        return True

    def prepare(self, call: _GGCall):
        # Side-effect-free timing: measure into a scratch clone of the output with
        # accumulate off, so repeated timing runs never touch the real output or
        # a fused main_grad. Only the winner is run for real via run_real().
        env = self._env
        scratch = [torch.empty_like(o) for o in call.out]
        timing_kwargs = dict(call.gemm_kwargs)
        timing_kwargs["accumulate"] = False

        def run():
            with _env(**env):
                general_grouped_gemm(
                    call.A, call.B, scratch, call.quantization_params, call.out_dtype,
                    m_splits=list(call.m_splits), layout=call.layout, **timing_kwargs,
                )

        return run

    def run_real(self, call: _GGCall):
        with _env(**self._env):
            return general_grouped_gemm(
                call.A, call.B, call.out, call.quantization_params, call.out_dtype,
                m_splits=list(call.m_splits), layout=call.layout, **call.gemm_kwargs,
            )


def _triton_grouped_gemm():
    """Lazily import the Triton grouped GEMM; return None if unavailable."""
    try:
        from transformer_engine.pytorch.triton_kernels.grouped_gemm import (
            general_grouped_gemm_triton,
        )

        return general_grouped_gemm_triton
    except Exception:
        return None


class _TritonGroupedGemmBackend:
    """Triton (AITER) grouped GEMM as an autotune candidate.

    Forward (TN) and dgrad (NN) call Triton directly -- it concatenates the
    per-group inputs internally (a real cost in this pre-split path, left inside
    the timing). wgrad (NT) is supported partially: Triton wgrad writes a 3D
    packed output (like the ``use_grouped_gemm_triton`` path allocates), so it is
    run into a fresh 3D buffer and the result copied/accumulated back into the
    per-group output list this path uses. An error on any shape drops it from the
    ranking.
    """

    name = "triton"

    def available(self, key: RouteKey) -> bool:
        return (
            key.in_format == "bf16"
            and key.layout in ("TN", "NN", "NT")
            and _triton_grouped_gemm() is not None
        )

    def _run_into(self, fn, call: _GGCall, out_target):
        # TN/NN: Triton writes the per-group output list directly.
        if call.layout != "NT":
            return fn(
                call.A, call.B, out_target, call.quantization_params, call.out_dtype,
                m_splits=list(call.m_splits), layout=call.layout, **call.gemm_kwargs,
            )
        # NT (wgrad): Triton needs a 3D packed output (G, N, K). Run into a fresh
        # buffer with accumulate off, then copy (or accumulate) back into the
        # per-group targets -- so it works whether they are fresh buffers or fused
        # main_grads, and the copy-back cast bridges any dtype difference.
        num_gemms = len(out_target)
        n, k = out_target[0].shape
        out3d = torch.empty((num_gemms, n, k), dtype=call.out_dtype, device=out_target[0].device)
        kwargs = dict(call.gemm_kwargs)
        accumulate = kwargs.pop("accumulate", False)
        result = fn(
            call.A, call.B, out3d, call.quantization_params, call.out_dtype,
            m_splits=list(call.m_splits), layout="NT", accumulate=False, **kwargs,
        )
        for i, w in enumerate(out_target):
            w.add_(out3d[i]) if accumulate else w.copy_(out3d[i])
        return result

    def prepare(self, call: _GGCall):
        fn = _triton_grouped_gemm()
        assert fn is not None  # guaranteed by available()
        scratch = [torch.empty_like(o) for o in call.out]

        def run():
            self._run_into(fn, call, scratch)

        return run

    def run_real(self, call: _GGCall):
        fn = _triton_grouped_gemm()
        assert fn is not None  # guaranteed by available()
        return self._run_into(fn, call, call.out)


_router: AutotuneRouter | None = None
_backends: dict = {}

_sleep_cycles_per_ms: float | None = None
_flush_bufs: dict = {}


def _sleep_ms(ms: float) -> None:
    """Queue a GPU sleep of about ``ms`` (the spin kernel's clock, calibrated by
    :func:`_do_bench_ms`, varies by GPU)."""
    torch.cuda._sleep(max(1, int(ms * _sleep_cycles_per_ms)))


def _do_bench_ms(fn) -> tuple:
    """``(GPU ms, host ms)`` per ``fn()`` call: the median GPU time with the host's
    launch cost hidden, and that launch cost.

    Timed back to back, a call that takes longer to launch than to run (e.g. the 128
    launches of a per-expert grouped GEMM, or a Python launcher like FlyDSL's) is timed
    by the host. In a GPU-bound training step that cost is hidden, so here the calls are
    queued behind a sleep kernel: about ``_WARMUP_MS`` of untimed calls for steady
    clocks, then about ``_REP_MS`` of calls, each after an L2 flush between its own
    events. The host time, measured with the GPU idle, is returned too, as a step that
    isn't GPU-bound pays it (see the router's ``min_gain``). The ``_WARMUP_ITERS`` calls
    before that keep first-call costs (JIT compiles, kernel loads, hipBLASLt's own algo
    tuning) out of the timing.
    """
    global _sleep_cycles_per_ms
    for _ in range(_WARMUP_ITERS):
        fn()
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    if device not in _flush_bufs:
        _flush_bufs[device] = torch.empty(_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
    flush = _flush_bufs[device]

    def event():
        return torch.cuda.Event(enable_timing=True)

    if _sleep_cycles_per_ms is None:
        s, e = event(), event()
        s.record()
        torch.cuda._sleep(1_000_000)
        e.record()
        e.synchronize()
        _sleep_cycles_per_ms = 1_000_000 / max(s.elapsed_time(e), 1e-3)

    # Host time per call, with the GPU idle: a call that waits for the GPU (e.g. a copy from
    # pageable host memory) would otherwise be charged for the work queued ahead of it.
    host = []
    for _ in range(_HOST_REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        host.append((time.perf_counter() - t0) * 1e3)
    host_ms = sorted(host)[len(host) // 2]

    # Probe: GPU time per call from a few calls queued behind a short sleep, which also
    # recalibrates the sleep at the clocks the calls run at.
    probe = 3
    s0, s1, e1 = event(), event(), event()
    cycles = max(1, int(_PROBE_SLEEP_MS * _sleep_cycles_per_ms))
    s0.record()
    torch.cuda._sleep(cycles)
    s1.record()
    for _ in range(probe):
        fn()
    e1.record()
    e1.synchronize()
    _sleep_cycles_per_ms = cycles / max(s0.elapsed_time(s1), 1e-3)
    gpu_ms = max(s1.elapsed_time(e1) / probe, 1e-3)

    queue_ms = host_ms + _FLUSH_HOST_MS
    n_warm = max(1, round(_WARMUP_MS / gpu_ms))
    n_rep = max(_MIN_REPS, round(_REP_MS / gpu_ms))
    cap = min(_MAX_CALLS, max(_MIN_REPS + 1, int(_MAX_QUEUE_MS / queue_ms)))
    if n_warm + n_rep > cap:
        n_warm = max(1, min(n_warm, cap // 4))
        n_rep = max(_MIN_REPS, cap - n_warm)
    starts = [event() for _ in range(n_rep)]
    ends = [event() for _ in range(n_rep)]
    _sleep_ms(1.5 * (n_warm + n_rep) * queue_ms + 2)
    for _ in range(n_warm):
        fn()
    for s, e in zip(starts, ends):
        flush.zero_()
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2], host_ms


def _grouped_env(*, cutlass=None, ck=None, hk=None, hipblaslt=None) -> dict:
    """Every switch the grouped-GEMM dispatch reads (``None`` unsets it)."""
    return {
        "NVTE_USE_CUTLASS_GROUPED_GEMM": cutlass,
        "NVTE_USE_CK_GROUPED_GEMM": ck,
        "NVTE_USE_HIPKITTENS_GROUPED_GEMM": hk,
        _HIPBLASLT_ENV: hipblaslt,
        _HIPBLASLT_MXFP8_ENV: None,
    }


def _get_router() -> AutotuneRouter:
    global _router, _backends
    if _router is None:
        arch = get_device_compute_capability()
        candidates = [
            _GroupedGemmBackend(
                "hipblaslt", _grouped_env(hipblaslt="1"), formats=("bf16", "fp8", "mxfp8")
            ),
            _GroupedGemmBackend(
                "hipkittens_per_expert",
                _grouped_env(hipblaslt="0"),
                formats=_HIPKITTENS_FORMATS.get(arch, ()),
            ),
            _GroupedGemmBackend(
                "ck_tile",
                _grouped_env(cutlass="1", ck="1", hipblaslt="1"),
                formats=("bf16", "fp8"),
                needs_multi=True,
            ),
            # Sole cutlass-family candidate for mxfp8. The C++ path falls back to CK when
            # the expert dims are not 256-aligned, then to per-expert HipKittens. It must
            # be the ONLY mxfp8 cutlass-family candidate: the C++ HK-enable flag is a
            # process-lifetime static frozen on first use, so a second competing env
            # config (e.g. a CK-forcing candidate) would not actually switch backends and
            # could permanently pin the wrong choice. The HK grouped GEMM is gfx950 only.
            _GroupedGemmBackend(
                "hipkittens_grouped",
                _grouped_env(cutlass="1", hk="1", hipblaslt="0"),
                formats=("mxfp8",) if arch == (9, 5) else (),
                needs_multi=True,
            ),
            # Not a candidate: CK's MX grouped GEMM, the gfx1250 counterpart. It ignores the
            # GEMM-swizzled scales TE's quantizers produce on gfx1250, so its results are wrong.
            _TritonGroupedGemmBackend(),
        ]
        _backends = {c.name: c for c in candidates}
        # verifier=None: the backends are already validated by TE's grouped-GEMM
        # tests, so no per-call numerics gate (which would need an fp32 reference).
        # default=None: with nothing to choose or nothing ranked, the call runs un-routed.
        # The baseline is TE's own pick for the format, kept unless beaten (see _MIN_GAIN).
        _router = AutotuneRouter(
            candidates=candidates,
            timer=_do_bench_ms,
            verifier=None,
            default=None,
            baseline=lambda key: (
                "hipkittens_per_expert" if key.in_format == "mxfp8" else "hipblaslt"
            ),
            min_gain=_MIN_GAIN,
        )
    return _router


_FLOAT16_DTYPES = (torch.bfloat16, torch.float16)

_quant_cache = None


def _quant_classes():
    """Lazily import the quantizer/tensor classes used to classify the input format."""
    global _quant_cache
    if _quant_cache is None:
        from .tensor import (
            Float8CurrentScalingQuantizer,
            Float8Quantizer,
            MXFP8Quantizer,
            QuantizedTensorStorage,
        )

        _quant_cache = (
            (Float8Quantizer, Float8CurrentScalingQuantizer),
            MXFP8Quantizer,
            QuantizedTensorStorage,
        )
    return _quant_cache


def _in_format(A, out_dtype):
    """Classify the grouped GEMM as ``bf16`` / ``fp8`` / ``mxfp8`` from the input
    operand, or ``None`` if unsupported (fp32, nvfp4, unknown). The GEMM output is
    always bf16/fp16; the input format captures the *input* precision so a bf16 and
    an fp8 GEMM of the same shape do not collide in the cache."""
    if out_dtype not in _FLOAT16_DTYPES:
        return None
    fp8_types, mxfp8_type, storage_type = _quant_classes()
    a0 = A[0]
    if not isinstance(a0, storage_type):
        return "bf16" if getattr(a0, "dtype", None) in _FLOAT16_DTYPES else None
    q = getattr(a0, "_quantizer", None)
    if isinstance(q, mxfp8_type):
        return "mxfp8"
    if isinstance(q, fp8_types):
        return "fp8"
    return None


def _eligible(A, quantization_params, out_dtype):
    """Return the input format (bf16/fp8/mxfp8) if this call should be autotuned,
    else None. Excludes disabled autotune, output-quantized calls (debug or fp8
    output, whose quantizer amax would be corrupted by repeated measurement), and
    unsupported input formats."""
    if not _autotune_enabled():
        return None
    if any(q is not None for q in quantization_params):
        return None
    return _in_format(A, out_dtype)


def _key_dims(A, out, layout):
    """The weight dims (N, K) for the route key, from the layout-appropriate
    operand: wgrad (NT) writes them into ``out``; fprop/dgrad read them off the
    weight operand ``A``. Uses ``.size()`` so it works for quantized inputs too
    (the ``*TensorStorage`` classes expose ``.size()`` but not ``.shape``)."""
    t = out[0] if layout == "NT" else A[0]
    return t.size(0), t.size(1)


def autotuned_grouped_gemm(A, B, out, quantization_params, out_dtype, **kwargs):
    """Drop-in for :func:`general_grouped_gemm`.

    When ``NVTE_AUTOTUNE_KERNELS=1`` and the call is an autotunable grouped GEMM
    (bf16/fp8/mxfp8 inputs, unquantized output), it selects the fastest available
    backend for this shape+layout+in_format and runs it. Otherwise -- disabled,
    CUDA, debug, fp32, or an unsupported input format -- it delegates to
    ``general_grouped_gemm`` unchanged, returning its result.
    """
    in_format = _eligible(A, quantization_params, out_dtype)
    if in_format is None:
        return general_grouped_gemm(A, B, out, quantization_params, out_dtype, **kwargs)

    m_splits = kwargs.get("m_splits")
    if m_splits is None:
        return general_grouped_gemm(A, B, out, quantization_params, out_dtype, **kwargs)

    layout = kwargs.get("layout", "TN")
    N, K = _key_dims(A, out, layout)
    # layout/m_splits are tracked on the call; keep them out of the forwarded kwargs.
    gemm_kwargs = {k: v for k, v in kwargs.items() if k not in ("layout", "m_splits")}
    call = _GGCall(
        A=A,
        B=B,
        out=out,
        quantization_params=quantization_params,
        out_dtype=out_dtype,
        m_splits=list(m_splits),
        layout=layout,
        N=N,
        K=K,
        gemm_kwargs=gemm_kwargs,
    )
    key = make_route_key(len(m_splits), tuple(m_splits), N, K, str(out_dtype), layout, in_format)
    sel = _get_router().select(key, call)
    if _verbose():
        _log_selection(sel)
    if sel.winner is None:
        return general_grouped_gemm(A, B, out, quantization_params, out_dtype, **kwargs)
    # select() measures into scratch on a miss and returns only a name on a hit;
    # run the chosen backend once into the real `out` to produce the result.
    return _backends[sel.winner].run_real(call)
