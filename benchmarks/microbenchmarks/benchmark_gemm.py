#!/usr/bin/env python
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Dense GEMM micro-benchmark using te.Linear across precisions and backends.

Run with ``python benchmark_gemm.py`` (a pytest module under the hood; see
conftest.py). Sweeps the shared model GEMM shapes over BF16 (the high-precision
baseline) plus every supported low-precision recipe (FP8, blockwise FP8, MXFP8,
MXFP4, NVFP4) via te.autocast, crossed with a selectable kernel Backend. Precisions whose
hardware/runtime support is unavailable on the current device are skipped
automatically.

Examples::

    python benchmark_gemm.py --csv                   # -> benchmark_gemm.csv
    python benchmark_gemm.py -k "bf16 and QKV"       # select shapes/precisions
    python benchmark_gemm.py -k triton               # select the Triton backend
    python benchmark_gemm.py -k "not flydsl"         # skip FlyDSL (long compile times)

Output: benchmark_gemm.csv (written to cwd when --csv is passed).
"""

if __name__ == "__main__":
    # Enter pytest before torch touches the GPU, so conftest's neighbor snapshot excludes us.
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

import functools
import importlib.util
import os
import warnings

import pytest
import torch
import transformer_engine.pytorch as te
from utils import (
    PRECISION_ENV,
    build_recipes,
    generate_gemm_test_cases,
    apply_backend_env, compute_tflops, direction_records,
    gemm_kernel_names, make_input, te_honors_env,
)

BENCHMARK_LABEL = "GEMM"

RECIPES = build_recipes()

# Env recipes to force a dense-GEMM kernel backend (None unsets the var). Per the
# dispatch: bf16 defaults to hipBLASLt; Triton is NVTE_GEMM_BACKEND=TRITON (PR #676,
# unified selector) or the legacy NVTE_USE_GEMM_TRITON=1 toggle (PR #667), resolved
# per build by _triton_gemm_env. mxfp8 defaults to HipKittens; NVTE_ROCM_USE_HIPBLASLT
# (rocm_gemm.cu) selects hipBLASLt (1) or HipKittens (0) for mxfp8 and, on gfx1250, bf16
# (legacy NVTE_ROCM_USE_HIPBLASLT_MXFP8=1 forces hipBLASLt). fp8 has a single backend.
# Blockwise FP8 (fp8_block_*) has no selector: it runs FlyDSL on gfx1250 (no fallback)
# and HipKittens elsewhere (rocm_gemm.cu). FlyDSL (gfx950: BF16/FP8/MXFP8) is
# NVTE_GEMM_BACKEND=FLYDSL (cpp_extensions/gemm.py).
# mxfp4 has no selector: on gfx1250 every MXFP4 GEMM runs FlyDSL (PR #786, no fallback);
# on gfx950 it runs AITER a4w4 unless NVTE_ROCM_USE_HIPBLASLT_MXFP4=1 (cpp_extensions/
# gemm.py); that hipBLASLt path fails in the te.Linear backward, so it isn't benchmarked.
_GEMM_TRITON = "NVTE_USE_GEMM_TRITON"
_HIPBLASLT = "NVTE_ROCM_USE_HIPBLASLT"
_HIPBLASLT_MXFP8 = "NVTE_ROCM_USE_HIPBLASLT_MXFP8"
_HIPBLASLT_MXFP4 = "NVTE_ROCM_USE_HIPBLASLT_MXFP4"
_GEMM_BACKEND = "NVTE_GEMM_BACKEND"

_HIPBLASLT_TUNING = {"TE_HIPBLASLT_TUNING_RUN_COUNT": "10", "TE_HIPBLASLT_TUNING_ALGO_COUNT": "10"}

# Triton's env is resolved at runtime by _triton_gemm_env (mechanism varies by build).
GEMM_BACKENDS = {
    "hipblaslt":  {_GEMM_TRITON: None, _HIPBLASLT: "1", _HIPBLASLT_MXFP8: "1",
                   _GEMM_BACKEND: None},
    "hipkittens": {_GEMM_TRITON: None, _HIPBLASLT: "0", _HIPBLASLT_MXFP8: None,
                   _GEMM_BACKEND: None},
    "flydsl":     {_GEMM_TRITON: None, _HIPBLASLT: None, _HIPBLASLT_MXFP8: None,
                   _GEMM_BACKEND: "FLYDSL"},
    "aiter":      {_GEMM_TRITON: None, _HIPBLASLT_MXFP4: None, _GEMM_BACKEND: None},
}

# Backends with a real choice per precision (the supported-backends table).
_BACKENDS_BY_PRECISION = {
    "bf16": ["hipblaslt", "hipkittens", "triton", "flydsl"],
    "fp8": ["hipblaslt", "flydsl"],
    "fp8_block_e8m0": ["hipkittens", "flydsl"],
    "fp8_block_fp32": ["hipkittens", "flydsl"],
    "mxfp8": ["hipblaslt", "hipkittens", "flydsl"],
    "mxfp4": ["aiter", "flydsl"],
}


def _backends_for(precision):
    return _BACKENDS_BY_PRECISION.get(precision, ["hipblaslt"])


@functools.lru_cache(maxsize=1)
def _triton_gemm_env():
    """Env that forces the Triton GEMM backend on the installed build, or None.

    PR #676 unified selection under NVTE_GEMM_BACKEND=TRITON; older builds (PR
    #667) use the legacy NVTE_USE_GEMM_TRITON=1 toggle. Prefer the unified selector.
    """
    if te_honors_env(_GEMM_BACKEND):
        return {_GEMM_BACKEND: "TRITON", _GEMM_TRITON: None, _HIPBLASLT: None,
                _HIPBLASLT_MXFP8: None}
    if te_honors_env(_GEMM_TRITON):
        return {_GEMM_TRITON: "1", _GEMM_BACKEND: None, _HIPBLASLT: None, _HIPBLASLT_MXFP8: None}
    return None


def _triton_gemm_supported():
    return _triton_gemm_env() is not None


@functools.lru_cache(maxsize=1)
def _flydsl_gemm_supported():
    if not te_honors_env(_GEMM_BACKEND):
        return False
    try:
        from transformer_engine.pytorch.utils import get_device_compute_capability
        if get_device_compute_capability() != (9, 5):
            return False
        from transformer_engine.pytorch.flydsl_kernels.gemm import (  # noqa: F401
            te_generic_gemm_flydsl,
        )
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _device_cc():
    """(major, minor) compute capability of the current GPU, or None."""
    try:
        from transformer_engine.pytorch.utils import get_device_compute_capability
        return get_device_compute_capability()
    except Exception:
        return None


def _mxfp8_gemm_k_multiple():
    """Multiple hipBLASLt requires for an MXFP8 GEMM's contraction dim: 128 on
    gfx950 (swizzled scales unsupported), 32 on gfx1250 (see rocm_gemm.cu)."""
    return 32 if _device_cc() == (12, 5) else 128


def _flydsl_fell_back(fn):
    """Run *fn* once with FlyDSL fallback warnings on; True if FlyDSL fell back to C++."""
    prev = os.environ.get("NVTE_FLYDSL_GEMM_WARN_FALLBACK")
    os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = "1"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn()
        return any("FlyDSL GEMM does not support" in str(w.message) for w in caught)
    finally:
        if prev is None:
            os.environ.pop("NVTE_FLYDSL_GEMM_WARN_FALLBACK", None)
        else:
            os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = prev


def generate_cases():
    """Cross the shared dense GEMM shapes with each precision, backend, direction."""
    cases = []
    for base in generate_gemm_test_cases():
        for precision in RECIPES:
            for backend in _backends_for(precision):
                for direction in ("fwd", "bwd"):
                    cases.append({
                        "Case": base["Case"],
                        "Precision": precision,
                        "Backend": backend,
                        "Direction": direction,
                        "M": base["M"],
                        "N": base["N"],
                        "K": base["K"],
                        "dtype": base["dtype"],
                    })
    return cases


def _case_id(c):
    return f"{c['Case']}-{c['Precision']}-{c['Backend']}-{c['Direction']}-M{c['M']}"


def _known_hipblaslt_qkv_xfail(c):
    """Llama3.1-405B/TP8-QKV bf16/nvfp4 hipBLASLt GEMM hits a hipBLASLt algo bug --
    the top heuristic algo returns HIPBLASLT status 6 (INTERNAL_ERROR) at small M on
    gfx950. nvfp4 dequantizes to bf16, same GEMM."""
    return (
        c["Case"] == "Llama3.1-405B/TP8-QKV"
        and c["Backend"] == "hipblaslt"
        and c["Precision"] in ("bf16", "nvfp4")
        and c["M"] in (1024, 2048)
        and _device_cc() == (9, 5)
    )


def _marks_for(c):
    """pytest marks for one case: a temporary xfail for the known hipBLASLt QKV bug
    (remove once hipBLASLt / hipblaslt_gemm is fixed)."""
    marks = []
    if _known_hipblaslt_qkv_xfail(c):
        marks.append(pytest.mark.xfail(
            reason="known hipBLASLt algo bug on Llama3.1-405B/TP8-QKV bf16/nvfp4 at "
                   "small M (gfx950, HIPBLASLT status 6)",
            raises=RuntimeError, strict=False))
    return tuple(marks)


def bench_gemm(Case, Precision, Direction, M, N, K, dtype):
    device = "cuda"

    recipe = RECIPES[Precision]
    use_fp8 = recipe is not None

    linear = te.Linear(K, N, bias=False).to(device=device, dtype=dtype)
    next_x = make_input((M, K), dtype, device=device, requires_grad=True)

    def fwd_func():
        xb = next_x()
        with te.autocast(enabled=use_fp8, recipe=recipe):
            return linear(xb), xb

    grad_out = torch.randn_like(fwd_func()[0])

    def bwd_func(fwd_out):
        out, xb = fwd_out
        out.backward(grad_out)
        xb.grad = None
        linear.weight.grad = None

    if os.environ.get("NVTE_GEMM_BACKEND") == "FLYDSL" and _flydsl_fell_back(
        (lambda: bwd_func(fwd_func())) if Direction == "bwd" else fwd_func
    ):
        pytest.skip("FlyDSL GEMM fell back to C++ for this shape/direction")

    fwd_flops = 2 * M * N * K
    records = direction_records(
        Direction, BENCHMARK_LABEL, "TFLOPS", compute_tflops,
        fwd_func, bwd_func, fwd_flops, 2 * fwd_flops,
    )
    timed, prepare = (fwd_func, None) if Direction == "fwd" else (bwd_func, fwd_func)
    records[0]["kernel_names"] = gemm_kernel_names(timed, prepare)
    return records


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = generate_cases()
        params = [
            pytest.param(c, id=_case_id(c), marks=_marks_for(c))
            for c in cases
        ]
        metafunc.parametrize("case", params)


@pytest.mark.benchmark
def test_gemm(microbench, case, monkeypatch):
    if case["Precision"] == "mxfp4":
        # TE has no MXFP4 backend selector: it runs FlyDSL on gfx1250 (PR #786) and
        # AITER a4w4 on gfx950, so record each arch only under the backend that runs.
        mxfp4_backend = "flydsl" if _device_cc() == (12, 5) else "aiter"
        if case["Backend"] != mxfp4_backend:
            pytest.skip(f"MXFP4 GEMM always runs {mxfp4_backend} on this GPU")
        if any(dim % 32 for dim in (case["M"], case["N"], case["K"])):
            pytest.skip("MXFP4 GEMM needs M/N/K divisible by 32")
        if mxfp4_backend == "flydsl":
            # FlyDSL MXFP4 tiles 256x256x128 and can't fall back: each GEMM needs its
            # output dims divisible by 256 and its contraction dim by 128 (at least 256).
            # bwd adds dgrad (M x K over N) and wgrad (N x K over M).
            out_dims = ((case["M"], case["N"]) if case["Direction"] == "fwd"
                        else (case["M"], case["N"], case["K"]))
            if any(dim % 256 for dim in out_dims) or case["K"] % 128 or case["K"] < 256:
                pytest.skip("FlyDSL MXFP4 GEMM needs 256-aligned output dims and K "
                            "divisible by 128 (at least 256)")
    if case["Precision"] == "mxfp8":
        # Block-quantize needs every operand dim divisible by 32; the GEMM needs
        # each contraction dim divisible by _mxfp8_gemm_k_multiple() -- K for fwd,
        # plus N and M for the bwd dgrad/wgrad.
        if any(dim % 32 for dim in (case["M"], case["N"], case["K"])):
            pytest.skip("MXFP8 GEMM needs M/N/K divisible by 32")
        kmul = _mxfp8_gemm_k_multiple()
        contraction = ((case["K"],) if case["Direction"] == "fwd"
                       else (case["K"], case["N"], case["M"]))
        if any(dim % kmul for dim in contraction):
            pytest.skip(f"MXFP8 GEMM needs the contraction dim divisible by {kmul}")
    if case["Precision"].startswith("fp8_block"):
        # no blockwise FP8 backend selector: FlyDSL on gfx1250, HipKittens elsewhere
        block_backend = "flydsl" if _device_cc() == (12, 5) else "hipkittens"
        if case["Backend"] != block_backend:
            pytest.skip(f"Blockwise FP8 GEMM always runs {block_backend} on this GPU")
        if block_backend == "flydsl":
            # FlyDSL blockwise FP8 needs 256-aligned output dims and K % 128 for every GEMM
            out_dims = ((case["M"], case["N"]) if case["Direction"] == "fwd"
                        else (case["M"], case["N"], case["K"]))
            if any(dim % 256 for dim in out_dims) or case["K"] % 128:
                pytest.skip("FlyDSL blockwise FP8 GEMM needs 256-aligned output dims and K "
                            "divisible by 128")
        else:
            # HipKittens' blockwise kernel needs GEMM dims divisible by 16; gfx942 needs K % 128
            # (TE pads only the grouped GEMM), so be conservative there.
            kmul = 128 if _device_cc() == (9, 4) else 16
            if any(dim % kmul for dim in (case["M"], case["N"], case["K"])):
                pytest.skip(f"Blockwise FP8 GEMM needs M/N/K divisible by {kmul}")
    if case["Backend"] == "triton" and not _triton_gemm_supported():
        pytest.skip("Triton GEMM backend not available in this TE build")
    if case["Backend"] == "triton" and _device_cc() == (12, 5):
        pytest.skip("Triton GEMM hangs or crashes on many shapes on gfx1250")
    if case["Backend"] == "hipkittens" and not te_honors_env(_HIPBLASLT_MXFP8):
        pytest.skip("HipKittens GEMM backend not available in this TE build")
    if case["Backend"] == "hipkittens" and case["Precision"] == "bf16":
        # The NUL-terminated name matches only builds with the unified selector.
        if _device_cc() != (12, 5) or not te_honors_env(_HIPBLASLT + "\0"):
            pytest.skip("HipKittens BF16 GEMM needs gfx1250 and NVTE_ROCM_USE_HIPBLASLT")
    if (case["Backend"] == "hipkittens" and case["Precision"] == "mxfp8"
            and _device_cc() == (9, 5) and (case["N"] % 256 or case["K"] % 256)):
        pytest.skip("HipKittens MXFP8 GEMM needs 256-aligned N/K")
    if (case["Backend"] == "flydsl" and case["Precision"] != "mxfp4"
            and not case["Precision"].startswith("fp8_block")
            and not _flydsl_gemm_supported()):
        pytest.skip("FlyDSL GEMM backend not available (needs gfx950 + flydsl package)")
    if case["Backend"] == "aiter" and importlib.util.find_spec("aiter") is None:
        pytest.skip("aiter is not installed (required for the MXFP4 GEMM backend)")
    # Triton's selector varies by TE version (NVTE_GEMM_BACKEND=TRITON or legacy toggle).
    backend_env = _triton_gemm_env() if case["Backend"] == "triton" else GEMM_BACKENDS[case["Backend"]]
    apply_backend_env(monkeypatch, backend_env)
    apply_backend_env(monkeypatch, PRECISION_ENV.get(case["Precision"], {}))
    # All backends: TE's algo cache ignores the tuning env, so an untuned fallback would pin it.
    apply_backend_env(monkeypatch, _HIPBLASLT_TUNING)
    microbench.run(
        case,
        lambda: bench_gemm(
            case["Case"], case["Precision"], case["Direction"],
            case["M"], case["N"], case["K"], case["dtype"],
        ),
    )
