# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information

"""Backend selection of the dense GEMMs of te.Linear on gfx1250 (HipKittens or hipBLASLt)."""

import re

import pytest
import torch
from torch.utils.cpp_extension import IS_HIP_EXTENSION

import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from transformer_engine.pytorch.utils import get_device_compute_capability

mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)

pytestmark = pytest.mark.skipif(
    not IS_HIP_EXTENSION or get_device_compute_capability() != (12, 5),
    reason="The HipKittens BF16 and MXFP8 GEMM routing under test requires gfx1250",
)

_BACKEND = re.compile(r"\[GEMM\] backend=(\w+)")
_MXFP8 = pytest.param(
    True, marks=pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
)


def _linear_backends(capfd, monkeypatch, mxfp8, bias):
    """Runs te.Linear forward and backward and returns the backend of each GEMM it launched."""
    torch.manual_seed(0)
    model = te.Linear(256, 512, bias=bias, params_dtype=torch.bfloat16, device="cuda")
    inp = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    ref = torch.nn.functional.linear(inp.float(), model.weight.float())
    if bias:
        ref = ref + model.bias.float()

    monkeypatch.setenv("NVTE_LOG_GEMM_CONFIG", "1")
    capfd.readouterr()
    with te.autocast(enabled=mxfp8, recipe=recipe.MXFP8BlockScaling() if mxfp8 else None):
        out = model(inp)
    out.float().sum().backward()
    torch.cuda.synchronize()
    backends = _BACKEND.findall(capfd.readouterr().out)

    torch.testing.assert_close(out.float(), ref, rtol=0.125, atol=0.5 if mxfp8 else 0.125)
    assert model.weight.grad is not None and inp.grad is not None
    return backends


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("mxfp8", [False, _MXFP8])
def test_linear_gemms_default_to_hipkittens(capfd, monkeypatch, mxfp8, bias):
    """Forward, dgrad and wgrad of BF16 and MXFP8 Linear run on HipKittens by default."""
    monkeypatch.delenv("NVTE_ROCM_USE_HIPBLASLT", raising=False)
    monkeypatch.delenv("NVTE_ROCM_USE_HIPBLASLT_MXFP8", raising=False)
    backends = _linear_backends(capfd, monkeypatch, mxfp8, bias)
    assert len(backends) == 3 and set(backends) == {"hipkittens"}, backends


@pytest.mark.parametrize("mxfp8", [False, _MXFP8])
def test_linear_gemms_honor_hipblaslt_request(capfd, monkeypatch, mxfp8):
    """NVTE_ROCM_USE_HIPBLASLT=1 moves the GEMMs that hipBLASLt supports to hipBLASLt."""
    monkeypatch.setenv("NVTE_ROCM_USE_HIPBLASLT", "1")
    backends = _linear_backends(capfd, monkeypatch, mxfp8, bias=False)
    assert len(backends) == 3 and set(backends) == {"hipblaslt"}, backends
