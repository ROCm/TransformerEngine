#!/usr/bin/env python
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Tensor-parallel comm+GEMM overlap micro-benchmark (userbuffers), on all visible GPUs.

Run with ``python benchmark_comm_overlap.py`` (a pytest module under the hood; see
conftest.py). Needs at least 2 GPUs; the tensor-parallel size is the largest power of two
up to 8 that the visible GPUs allow (``HIP_VISIBLE_DEVICES`` picks them). With fewer, the
module is skipped, so single-GPU runs of the whole suite (``pytest .``) leave it out.

Each case runs one of the distributed overlap harnesses in tests/pytorch/distributed under
``torchrun`` and records rank 0's per-iteration GPU (event) times of the overlapped op:

- ``AG+GEMM``: all-gather of the sequence-parallel input overlapped with the column-parallel
  GEMM (run_gemm_with_overlap.py --comm-type AG, split pipelined with P2P), shaped like a
  model's GateUp (FC1) GEMM: N = hidden, K = 2 x intermediate, each rank computing K / TP.
- ``GEMM+RS``: the row-parallel GEMM overlapped with the reduce-scatter of its output
  (--comm-type RS --p2p), shaped like the Down (FC2) GEMM: K = intermediate.
- ``bulk AG+GEMM``: an all-gather overlapped with an independent GEMM, as the layers overlap
  the input all-gather with the dgrad GEMM (--bulk-overlap), shaped like the GateUp dgrad.
- ``LayerNormMLP fwd+bwd``: a training step of te.LayerNormMLP (run_layer_with_overlap.py
  --benchmark; FFN size 4 x hidden, as the harness builds it) with TE's default overlap for
  the GPU: the fused kernels on gfx950, run only where they apply (elsewhere TE overlaps
  nothing there), and userbuffers on other GPUs. The case checks which regions the harness
  reports as fused or disabled, so it can't be recorded under the wrong backend.

Backends: ``userbuffers`` (the copy-engine P2P path) and ``fused`` (the fused comm+GEMM
kernels, gfx950 with TP 4 or 8 only). Precisions: BF16, plus MXFP8 for the fused backend.
Throughput is per GPU: each rank's GEMM FLOPs over the overlapped op's time.

Output: benchmark_comm_overlap.csv (written to cwd)
"""

if __name__ == "__main__":
    # Enter pytest before torch touches the GPU, so conftest's neighbor snapshot excludes us.
    import sys

    import pytest

    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

import json
import os
import signal
import statistics
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine.pytorch.cpp_extensions as tex
from torch.utils.cpp_extension import IS_HIP_EXTENSION
from transformer_engine.pytorch.utils import get_device_compute_capability
from utils import MODEL_CONFIGS, M_SIZE_LIST, compute_tflops, make_metric_record

if torch.cuda.device_count() < 2:
    pytest.skip("comm+GEMM overlap needs at least 2 GPUs", allow_module_level=True)

HARNESS_DIR = Path(__file__).resolve().parents[2] / "tests" / "pytorch" / "distributed"
BENCHMARK_LABEL = "Comm overlap"
HEAD_DIM = 128            # the harnesses take the hidden size as heads x head dim
WARMUP_ITERS = 20
TIMING_ITERS = 100        # per-iteration GPU times; the layer harness also warms up 100 steps
TIMEOUT_S = 600           # a userbuffers hang shouldn't stall the whole session

# Largest power of two up to 8 that the visible GPUs allow.
TP = 1 << (min(torch.cuda.device_count(), 8).bit_length() - 1)

# The TP8 model configs (each model once); the harness runs them at TP.
MODELS = [(name.split("/")[0], hidden, intermediate)
          for name, hidden, intermediate, *_rest, tp in MODEL_CONFIGS if tp == 8]

# (overlap, backend) -> precisions
VARIANTS = {
    ("AG+GEMM", "userbuffers"): ("bf16",),
    ("AG+GEMM", "fused"): ("bf16", "mxfp8"),
    ("GEMM+RS", "userbuffers"): ("bf16",),
    ("bulk AG+GEMM", "fused"): ("bf16", "mxfp8"),
    ("LayerNormMLP fwd+bwd", "userbuffers"): ("bf16",),
    ("LayerNormMLP fwd+bwd", "fused"): ("bf16",),
}
_SUBLAYER = {"AG+GEMM": "GateUp", "GEMM+RS": "Down", "bulk AG+GEMM": "GateUp-dgrad"}
# The layer's AG and RS overlap regions (its bulk ones, fc1_dgrad and fc1_wgrad, are fused-only
# on ROCm).
_LAYER_REGIONS = {"fc1_fprop", "fc2_fprop", "fc2_dgrad"}


def generate_cases():
    cases = []
    for (overlap, backend), precisions in VARIANTS.items():
        for precision in precisions:
            for model, hidden, intermediate in MODELS:
                sub = _SUBLAYER.get(overlap)
                if overlap == "LayerNormMLP fwd+bwd":
                    k = 4 * hidden
                else:
                    k = 2 * intermediate if sub.startswith("GateUp") else intermediate
                for m in M_SIZE_LIST:
                    cases.append({
                        "Case": model + (f"-{sub}" if sub else ""),
                        "Overlap": overlap,
                        "Backend": backend,
                        "Precision": precision,
                        "TP": TP,
                        "M": m,
                        "N": hidden,
                        "K": k,
                    })
    return cases


def _case_id(c):
    return (f"{c['Case']}-{c['Overlap'].replace(' ', '_')}-{c['Backend']}-{c['Precision']}"
            f"-M{c['M']}")


def _unsupported(case):
    """Why *case* can't run here, or None."""
    if case["Overlap"] == "LayerNormMLP fwd+bwd" and not IS_HIP_EXTENSION:
        return "run_layer_with_overlap.py reports per-iteration times on ROCm only"
    gfx950 = IS_HIP_EXTENSION and get_device_compute_capability() == (9, 5)
    if case["Overlap"] == "LayerNormMLP fwd+bwd" and case["Backend"] == "userbuffers" and gfx950:
        return "on gfx950, TE overlaps the layer with the fused kernels"
    if case["Precision"] == "mxfp8":
        ok, reason = te.is_mxfp8_available(return_reason=True)
        if not ok:
            return reason
    if case["Backend"] == "fused":
        if not gfx950:
            return "the fused comm+GEMM backend is gfx950 only"
        if TP not in (4, 8):
            return f"the fused comm+GEMM backend needs TP 4 or 8, not {TP}"
        # Both fused kernels need a 256-aligned per-rank chunk and a 256-aligned N.
        if case["M"] % (256 * TP) or case["N"] % 256:
            return "the fused comm+GEMM backend needs M % (256 x TP) == 0 and N % 256 == 0"
        # And an aligned K / TP: the AG+GEMM's output width, the bulk dgrad GEMM's inner
        # dimension. The layers check this (_fused_gemm_shape_ok in module/base.py) and don't
        # overlap where it fails; the harness calls the kernels directly, which assert.
        k_align = {"AG+GEMM": 256, "bulk AG+GEMM": 128}.get(case["Overlap"])
        if k_align and case["K"] % (k_align * TP):
            return f"the fused {case['Overlap']} kernel needs K % ({k_align} x TP) == 0"
    if case["K"] % TP or case["M"] % TP:
        return f"M and K must divide by TP {TP}"
    return None


def _harness_cmd(case, timings):
    """The harness script and its arguments for *case*."""
    m, hidden, k = case["M"], case["N"], case["K"]
    shape = ["--seq-length", str(m), "--batch-size", "1",
             "--num-heads", str(hidden // HEAD_DIM), "--head-dim", str(HEAD_DIM)]
    if case["Overlap"] == "LayerNormMLP fwd+bwd":
        return "run_layer_with_overlap.py", shape + [
            "--layer-type", "LayerNormMLP", "--num-layers", "1", "--use-bf16-params",
            "--benchmark", "--benchmark-iter", str(TIMING_ITERS), "--skip-verify",
            "--timings-json", timings,
        ]
    args = shape + ["--warmup-iters", str(WARMUP_ITERS), "--timing-iters", str(TIMING_ITERS),
                    "--quantization", "none" if case["Precision"] == "bf16" else case["Precision"],
                    "--timings-json", timings]
    if case["Overlap"] == "AG+GEMM":
        args += ["--comm-type", "AG", "--p2p", "--ffn-hidden-size", str(k)]
    elif case["Overlap"] == "GEMM+RS":
        args += ["--comm-type", "RS", "--p2p", "--ffn-hidden-size", str(k)]
    else:
        # Bulk: each rank's GEMM is the full (M, K/TP) x (K/TP, N) dgrad GEMM.
        args += ["--comm-type", "AG", "--bulk-overlap", "--ffn-hidden-size", str(k // TP)]
    if case["Backend"] == "fused":
        args.append("--fused")
    return "run_gemm_with_overlap.py", args


def _flops_per_rank(case):
    m, n, k = case["M"], case["N"], case["K"]
    if case["Overlap"] == "LayerNormMLP fwd+bwd":
        return 12 * m * n * k // TP   # FC1 + FC2, forward and both backward GEMMs
    return 2 * m * n * k // TP


def _launcher():
    if tex.ubuf_built_with_mpi():
        return ["mpirun", "-np", str(TP), "--oversubscribe", "--quiet", "python3"]
    # --standalone: a free rendezvous port, also next to other jobs on the node.
    return ["torchrun", "--standalone", f"--nproc-per-node={TP}"]


def _run_harness(case):
    """Run *case*'s harness on TP GPUs and return rank 0's per-iteration times (ms)."""
    with tempfile.TemporaryDirectory() as tmp:
        timings = os.path.join(tmp, "timings.json")
        script, args = _harness_cmd(case, timings)
        cmd = _launcher() + [str(HARNESS_DIR / script)] + args
        env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1", PYTORCH_JIT="0",
                   NVTE_TORCH_COMPILE="0")
        if not tex.device_supports_multicast():
            env["UB_SKIPMC"] = "1"
        # conftest pins this process to a few cores; the ranks would inherit them.
        pinned = os.sched_getaffinity(0)
        os.sched_setaffinity(0, range(os.cpu_count()))
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
        finally:
            os.sched_setaffinity(0, pinned)
        try:
            out, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
            pytest.fail(f"{script} timed out after {TIMEOUT_S} s:\n{out[-4000:]}")
        if proc.returncode != 0 or not os.path.exists(timings):
            pytest.fail(f"{script} exited with {proc.returncode}:\n{out[-4000:]}")
        if case["Overlap"] == "LayerNormMLP fwd+bwd":
            error = _layer_backend_error(case, out)
            if error:
                pytest.fail(f"{script}: {error}")
        with open(timings) as f:
            return json.load(f)["times_ms"]


def _reported(out, prefix):
    """The region names run_layer_with_overlap.py printed after *prefix*, or None."""
    for line in out.splitlines():
        if prefix in line:
            return set(line.split(prefix, 1)[1].split())
    return None


def _layer_backend_error(case, out):
    """Why the layer run didn't overlap its AG and RS regions with *case*'s backend, or None."""
    fused, disabled = _reported(out, "UB FUSED NAMES:"), _reported(out, "UB DISABLED NAMES:")
    if fused is None or disabled is None:
        return "printed no UB FUSED NAMES / UB DISABLED NAMES"
    expected = _LAYER_REGIONS if case["Backend"] == "fused" else set()
    if (_LAYER_REGIONS & disabled) or (_LAYER_REGIONS & fused) != expected:
        names = lambda s: " ".join(sorted(s)) or "-"
        return (f"expected {case['Backend']} overlap in {names(_LAYER_REGIONS)}; "
                f"fused: {names(fused)}; disabled: {names(disabled)}")
    return None


def bench_overlap(case):
    times_ms = _run_harness(case)
    ms = statistics.median(times_ms)
    flops = _flops_per_rank(case)
    # Seconds, as in the torch.utils.benchmark measurements the other families record.
    measurement = SimpleNamespace(times=[t * 1e-3 for t in times_ms], kernel_times=None)
    return [make_metric_record(BENCHMARK_LABEL, ms, "TFLOPS", compute_tflops(flops, ms),
                               measurement=measurement)]


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = generate_cases()
        metafunc.parametrize("case", cases, ids=[_case_id(c) for c in cases])


@pytest.mark.benchmark
def test_comm_overlap(microbench, case):
    reason = _unsupported(case)
    if reason:
        pytest.skip(reason)
    microbench.run(case, lambda: bench_overlap(case))
