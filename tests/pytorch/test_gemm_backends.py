# Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# License for AMD contributions = MIT. See LICENSE for more information

"""User-facing GEMM tests for the ROCm Triton and FlyDSL backends.

Both backends are exercised through the same public entry point that TE
``Linear`` / ``LayerNormLinear`` use (``general_gemm()``), selected at runtime
by the ``NVTE_GEMM_BACKEND`` env var. Each ``*_call_gemm`` helper flips that var
per call (see ``_set_backend``), so a single collection can drive both backends.

Each family self-gates on backend *availability*:

- The ``test_triton_*`` family runs when ``pytorch-triton-rocm`` is importable
  (the Triton GEMM path has no arch gate, so it runs on gfx942 and gfx950).
- The ``test_flydsl_*`` family runs when the version-gated ``flydsl`` package is
  importable and the device is gfx950; the ``test_flydsl_*_mxfp4`` and
  ``test_flydsl_*_fp8_blockwise`` tests run on gfx1250 instead (the only arch the
  FlyDSL MXFP4 and FP8 block-scaling paths currently support).

Triton coverage: fp32 / fp16 / bf16 / same-format FP8 / mixed FP8 (skipped for a
compiler bug) / MXFP8 across TN / NN / NT, plus bias / bias-grad epilogues and a
batched-fp8 multidim case. Each Triton test compares against two references:

  1. ``torch.matmul`` on dequantized inputs -- catches functional bugs
     independent of any hipBLASLt behavior.
  2. The C++ ``tex.generic_gemm`` backend under the same TE ``general_gemm``
     surface -- catches divergence from the production path.

Complementary file: ``triton_kernels/test_gemm_kernel.py`` -- low-level
``te_gemm_triton()`` kernel-direct correctness.

FlyDSL coverage mirrors the Triton surface for the currently supported FlyDSL
config: fp32 / fp16 / bf16, same- and mixed-format tensor-wise FP8, same- and
mixed-format MXFP8, TN / NN / NT, batched multidim FP8, the fused forward BIAS
epilogue, and the fused GELU_AUX / GELU_AUX_BIAS epilogues. BGRADB and DGELU are
not implemented on any FlyDSL path yet. MXFP4 (gfx1250) covers TN / NN / NT
with FP32 / BF16 / FP16 output against a torch.matmul reference only. FP8 block
scaling (gfx1250) covers 1Dx1D and 1Dx2D, power-of-two (E8M0) and FP32 scales,
same- and mixed-format FP8, TN / NN / NT and FP32 / BF16 / FP16 output, with and
without accumulation into the output, alpha scaling and the BIAS epilogue, against a
torch.matmul reference only. FlyDSL kernels require tile-aligned
launch dimensions, so its shapes are aligned to the 256x256x128 kernel contract
rather than reusing the odd-sized Triton edge-mask cases.
"""

import importlib.util
import os
import warnings

import pytest
import torch

from transformer_engine.pytorch import Float8Tensor, is_mxfp8_available
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
from transformer_engine.pytorch.tensor.mxfp4_tensor import MXFP4Quantizer
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch import torch_version
from transformer_engine.pytorch.utils import get_gemm_backend
import transformer_engine_torch as tex


# --- Backend selection --------------------------------------------------------


def _device_capability():
    """Compute capability as (major, minor), or None on a CPU-only box.

    Deferred behind a helper so importing this module never initialises CUDA at
    collection time (which would error the whole module on a CPU-only runner
    instead of skipping it).
    """
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()


_CAP = _device_capability()

# Each family self-gates on backend *availability* so a single collection runs
# every backend the current stack supports; the ``*_call_gemm`` helpers flip
# NVTE_GEMM_BACKEND per call to pick the path under test.
#
# Triton has no arch gate in the C++ dispatch (cpp_extensions/gemm.py), so it
# runs wherever pytorch-triton-rocm is importable (gfx942 and gfx950). Probe with
# find_spec so stacks without triton (and CPU-only runners) never force the import.
_triton_available = importlib.util.find_spec("triton") is not None
requires_triton_backend = pytest.mark.skipif(
    not _triton_available,
    reason="Triton GEMM tests require pytorch-triton-rocm to be installed",
)


def _flydsl_gemm_importable():
    try:
        import transformer_engine.pytorch.flydsl_kernels.gemm  # noqa: F401
    except ImportError:
        return False
    return True


# FlyDSL is gfx950-only (matching the C++ dispatch) and version-gated at import
# time (_MIN_FLYDSL/_MAX_FLYDSL in flydsl_kernels.gemm).
_flydsl_available = _CAP == (9, 5) and _flydsl_gemm_importable()
requires_flydsl_backend = pytest.mark.skipif(
    not _flydsl_available,
    reason="FlyDSL GEMM tests require a supported flydsl version on gfx950",
)

# FlyDSL MXFP4 is gfx1250-only (matching the C++ dispatch).
_flydsl_mxfp4_available = _CAP == (12, 5) and _flydsl_gemm_importable()
requires_flydsl_mxfp4_backend = pytest.mark.skipif(
    not _flydsl_mxfp4_available,
    reason="FlyDSL MXFP4 GEMM tests require a supported flydsl version on gfx1250",
)

# FlyDSL FP8 block scaling is gfx1250-only too (matching the C++ dispatch).
_flydsl_fp8_blockwise_available = _flydsl_mxfp4_available
requires_flydsl_fp8_blockwise_backend = pytest.mark.skipif(
    not _flydsl_fp8_blockwise_available,
    reason="FlyDSL FP8 block scaling GEMM tests require a supported flydsl version on gfx1250",
)

if _flydsl_available or _flydsl_mxfp4_available:
    pytest.importorskip("flydsl", reason="FlyDSL package is not installed")

# gfx942's Triton fp32 matmul has a stable numerical divergence from
# torch.matmul (gfx950 runs cleanly). The regular/bias-forward Triton tests use
# TRITON_REGULAR_DTYPES below, whose fp32 entry carries this skip on gfx942.
_is_gfx942 = _CAP is not None and _CAP[0] == 9 and _CAP[1] < 5
_skip_gfx942_fp32 = pytest.mark.skipif(
    _is_gfx942,
    reason=(
        "gfx942 Triton fp32 GEMM has a stable numerical divergence from "
        "torch.matmul (gfx950 passes cleanly)."
    ),
)

# --- Feature detection --------------------------------------------------------

mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)

requires_mxfp8_support = pytest.mark.skipif(
    not mxfp8_available,
    reason=reason_for_no_mxfp8,
)

# tl.dot_scaled()'s current API (RHS scale in [N, K//32] layout) is only
# available from PyTorch 2.10 onwards (Triton 3.6+).
_torch_ver = torch_version()
requires_torch210 = pytest.mark.skipif(
    _torch_ver < (2, 10),
    reason=(
        "Triton tl.dot_scaled() RHS scale bug fixed in PyTorch 2.10 "
        f"(found {_torch_ver}). The TE kernel uses the new dot_scaled API "
        "(rhs_scale in [N, K//32] layout) which requires PyTorch >= 2.10."
    ),
)


# --- Test parameters ----------------------------------------------------------

# Triton shapes include odd sizes that exercise the kernel's M/N/K edge masks.
TRITON_REGULAR_FP8_SHAPES = [
    (2304, 768, 4096),
    (768, 768, 4096),
    (768, 3072, 4096),
    (229, 541, 541),
    (71, 71, 3571),
    (29, 29, 17389),
]

TRITON_MXFP8_SHAPES = [
    (128, 256, 512),
    (768, 768, 4096),
]

# FlyDSL kernels have no M/N edge masks and specialize K in K128 tiles, so every
# dimension is tile-aligned to exercise the supported production path. The K loop
# is compiled per K-tile parity, so the shapes cover both parities.
FLYDSL_SHAPES = [
    (512, 512, 512),
    (512, 1024, 512),
    (1024, 512, 1024),
    (512, 512, 1024),  # M != N: exercises the operand-swap contract asymmetrically
    (512, 640, 512),  # odd K128 tile count (FP8)
]

# FP16/BF16 tile K in K64 tiles, so their odd tile counts are not K128-aligned.
FLYDSL_REGULAR_SHAPES = FLYDSL_SHAPES + [
    (512, 576, 512),  # odd K64 tile count (FP16/BF16)
]

# FP32 tiles K in K32 tiles, so every shape above has an even FP32 tile count. An
# odd K32 count is not K64-aligned, so FP16/BF16 cannot run it and it is FP32-only.
FLYDSL_FP32_ONLY_SHAPES = [
    (512, 544, 512),  # odd K32 tile count (FP32)
]

FLYDSL_MXFP8_SHAPES = [
    (512, 512, 512),
    (512, 1024, 512),
    (512, 512, 1024),  # M != N
    (512, 640, 512),  # odd K128 tile count
]

FLYDSL_MXFP4_SHAPES = [
    (512, 512, 512),
    (512, 1024, 512),
    (512, 512, 1024),  # M != N
    (512, 640, 512),  # odd K tile count
    (512, 4096, 512),  # K > 2048: scales streamed in the K loop
    (512, 3200, 512),  # streamed scales with a partial last scale group
]

# Output dims (N, M) are multiples of the 256x256 tile, K of the 128-wide K tile (and TE block).
FLYDSL_FP8_BLOCKWISE_SHAPES = [
    (512, 512, 512),
    (256, 128, 256),  # a single K tile: no steady-state loop iteration
    (512, 640, 768),  # M != N, odd K tile count
    (256, 2304, 512),  # many K-loop iterations
]

LAYOUTS = ["TN", "NN", "NT"]

# Same-format FP8 combos, shared by both backends.
FP8_FORMAT_COMBOS = [
    (tex.DType.kFloat8E4M3, tex.DType.kFloat8E4M3),
    (tex.DType.kFloat8E5M2, tex.DType.kFloat8E5M2),
]

# Mixed FP8 formats are disabled on the Triton path due to a Triton compiler bug
# on gfx950: when the MFMA layout is transposed, operand B is packed using A's
# element type, and the instruction format encoding doesn't account for the
# operand swap. This affects both v_mfma_f32_32x32x16_{fp8|bf8} and
# v_mfma_f32_32x32x64_f8f6f4. Fixed upstream in triton-lang/triton PR #9567
# (commit eaaa75cf5, 2026-02-27). Not yet in any pytorch-triton-rocm release as
# of PyTorch 2.11.
# TODO: Re-enable once pytorch-triton-rocm includes the fix (expected 2.12+).
TRITON_FP8_MIXED_FORMAT_COMBOS = [
    (tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2),
    (tex.DType.kFloat8E5M2, tex.DType.kFloat8E4M3),
]

# FlyDSL supports mixed FP8 formats directly, so it runs the full combo matrix.
FLYDSL_FP8_FORMAT_COMBOS = [
    (tex.DType.kFloat8E4M3, tex.DType.kFloat8E4M3),
    (tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2),
    (tex.DType.kFloat8E5M2, tex.DType.kFloat8E4M3),
    (tex.DType.kFloat8E5M2, tex.DType.kFloat8E5M2),
]

FLYDSL_FP8_FORMAT_IDS = [
    "e4m3_e4m3",
    "e4m3_e5m2",
    "e5m2_e4m3",
    "e5m2_e5m2",
]

REGULAR_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# Same regular dtypes for the Triton regular/bias-forward tests, but the fp32
# variant carries the gfx942 skip (see _skip_gfx942_fp32 above).
TRITON_REGULAR_DTYPES = [
    pytest.param(torch.float32, id="fp32", marks=_skip_gfx942_fp32),
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.bfloat16, id="bf16"),
]

# (M, K, N, dtype) cases for the FlyDSL regular-dtype tests: every shared shape
# with every regular dtype, plus the FP32-only shapes with FP32.
_REGULAR_DTYPE_IDS = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
FLYDSL_REGULAR_CASES = [
    pytest.param(M, K, N, dtype, id=f"{M}-{K}-{N}-{_REGULAR_DTYPE_IDS[dtype]}")
    for dtype in REGULAR_DTYPES
    for M, K, N in FLYDSL_REGULAR_SHAPES
] + [
    pytest.param(M, K, N, torch.float32, id=f"{M}-{K}-{N}-fp32")
    for M, K, N in FLYDSL_FP32_ONLY_SHAPES
]


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def cleanup_env():
    """Save/restore GEMM-related env vars between tests.

    The per-call helpers below rewrite ``NVTE_GEMM_BACKEND`` to flip between the
    backend under test and the native C++ reference, and some MXFP8 tests set
    ``NVTE_ROCM_ENABLE_MXFP8``. Restore both so tests do not leak backend
    selection into one another.
    """
    old_backend = os.environ.get("NVTE_GEMM_BACKEND")
    old_mxfp8 = os.environ.get("NVTE_ROCM_ENABLE_MXFP8")

    yield

    if old_backend is None:
        os.environ.pop("NVTE_GEMM_BACKEND", None)
    else:
        os.environ["NVTE_GEMM_BACKEND"] = old_backend

    if old_mxfp8 is None:
        os.environ.pop("NVTE_ROCM_ENABLE_MXFP8", None)
    else:
        os.environ["NVTE_ROCM_ENABLE_MXFP8"] = old_mxfp8


# --- Shared helpers -----------------------------------------------------------


def get_shapes(layout, M, K, N):
    """Return the (A, B) storage shapes for a given TE ``general_gemm`` layout.

    The first / second letter of ``layout`` is transa / transb (``T`` =
    transposed, ``N`` = not). Every layout produces a logical ``(N, M)`` output
    (see ``compute_pytorch_reference``), so each must reference both M and N --
    otherwise NN/NT silently collapse to square outputs and never exercise the
    M/N operand-swap contract asymmetrically.
    """
    if layout == "TN":  # A transposed, B not transposed
        return (M, K), (N, K)
    if layout == "NN":  # neither transposed
        return (K, M), (N, K)
    if layout == "NT":  # A not transposed, B transposed
        return (K, M), (K, N)
    raise ValueError(f"Unsupported layout: {layout}")


def compute_pytorch_reference(A_ref, B_ref, layout):
    """torch.matmul reference producing the same ``(N, M)`` output shape as
    ``general_gemm`` for the given ``get_shapes()`` operands."""
    if layout == "TN":
        return torch.matmul(B_ref, A_ref.T)
    if layout == "NN":
        return torch.matmul(B_ref, A_ref)
    if layout == "NT":
        return torch.matmul(B_ref.T, A_ref)
    raise ValueError(f"Unsupported layout: {layout}")


def _set_backend(active, backend):
    """Point NVTE_GEMM_BACKEND at ``backend`` under test or the native default.

    ``backend`` is the raw env value (``"TRITON"`` / ``"FLYDSL"``). ``active``
    True selects it; False selects the native C++ reference by unsetting the var.
    The selection is confirmed through ``get_gemm_backend()`` -- the canonical
    resolver the dispatch reads -- so a typo or stale env can never silently
    exercise the wrong path.
    """
    if active:
        os.environ["NVTE_GEMM_BACKEND"] = backend
        assert get_gemm_backend() == backend.lower()
    else:
        os.environ.pop("NVTE_GEMM_BACKEND", None)
        assert get_gemm_backend() == "default"


def create_regular_tensors(M, K, N, layout, dtype=torch.float32):
    """Random (A, B) regular tensors sized for ``layout`` at ``(M, K, N)``.

    Values are ``randn * 0.5`` -- magnitude ~O(1). Used both as-is (regular GEMM
    tests) and as the fp32 input to the Float8 / MXFP8 quantizers.
    """
    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5
    return A, B


def create_fp8_tensors(M, K, N, layout, fp8_dtype_a, fp8_dtype_b, a_scale=1.0, b_scale=1.0):
    """Create Float8Tensor inputs and dequantized references.

    ``a_scale`` / ``b_scale`` set the per-tensor quantization scale. Non-unity
    values exercise the kernel's ``scale_inv`` fold-back -- with ``scale=1.0`` a
    bug that dropped ``scale_inv`` would still pass since ``1/scale = 1``.
    """
    A_f32, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)

    A_fp8 = Float8Quantizer(
        scale=torch.full([1], a_scale, dtype=torch.float32, device="cuda"),
        amax=torch.empty([1], dtype=torch.float32, device="cuda"),
        fp8_dtype=fp8_dtype_a,
    )(A_f32)
    B_fp8 = Float8Quantizer(
        scale=torch.full([1], b_scale, dtype=torch.float32, device="cuda"),
        amax=torch.empty([1], dtype=torch.float32, device="cuda"),
        fp8_dtype=fp8_dtype_b,
    )(B_f32)

    return A_fp8, B_fp8, A_fp8.dequantize(), B_fp8.dequantize()


def create_mxfp8_tensors(
    M, K, N, layout, fp8_dtype_a=tex.DType.kFloat8E4M3, fp8_dtype_b=tex.DType.kFloat8E4M3
):
    """Create independently typed MXFP8Tensor inputs and dequantized references."""
    A_f32, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)

    A_mxfp8 = MXFP8Quantizer(fp8_dtype=fp8_dtype_a, rowwise=True, columnwise=True)(A_f32)
    B_mxfp8 = MXFP8Quantizer(fp8_dtype=fp8_dtype_b, rowwise=True, columnwise=True)(B_f32)

    return A_mxfp8, B_mxfp8, A_mxfp8.dequantize(), B_mxfp8.dequantize()


_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _dequantize_mxfp4(data, scale):
    """Dequantize packed FP4 ``data`` [rows, K/2] with E8M0 ``scale`` (padded) to FP32."""
    data = data.view(torch.uint8)
    rows, k = data.shape[0], data.shape[1] * 2
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).reshape(rows, k).long()
    values = torch.tensor(_E2M1_MAGNITUDES, device=data.device)[codes & 7]
    values = torch.where(codes & 8 != 0, -values, values)
    scales = torch.exp2(scale[:rows, : k // 32].float() - 127.0)
    return values * scales.repeat_interleave(32, dim=1)


def create_mxfp4_tensors(M, K, N, layout):
    """Create MXFP4 inputs and references dequantized from the buffers ``layout`` consumes."""
    # the MXFP4 quantizer takes BF16 input
    A_bf16, B_bf16 = create_regular_tensors(M, K, N, layout, dtype=torch.bfloat16)
    quantizer = MXFP4Quantizer(fp4_dtype=tex.DType.kFloat4E2M1, rowwise=True, columnwise=True)
    A_mxfp4, B_mxfp4 = quantizer(A_bf16), quantizer(B_bf16)

    def reference(t, rowwise):
        if rowwise:
            return _dequantize_mxfp4(t._rowwise_data, t._rowwise_scale_inv)
        return _dequantize_mxfp4(t._columnwise_data, t._columnwise_scale_inv).T

    transa, transb = layout[0] == "T", layout[1] == "T"
    return A_mxfp4, B_mxfp4, reference(A_mxfp4, transa), reference(B_mxfp4, not transb)


_TORCH_FP8_DTYPES = {
    tex.DType.kFloat8E4M3: torch.float8_e4m3fn,
    tex.DType.kFloat8E5M2: torch.float8_e5m2,
}


def _dequantize_fp8_blockwise(data, scale, fp8_dtype, is_2d):
    """Dequantize a K-contiguous FP8 block-scaled buffer ``data`` [rows, K] to FP32.

    TE's ROCm scale_inv is [K/128, rows] for 1x128 blocks and [rows/128, K/128] for 128x128.
    """
    values = data.reshape(-1, data.shape[-1]).view(_TORCH_FP8_DTYPES[fp8_dtype]).float()
    rows, k = values.shape
    if is_2d:
        scales = scale[: (rows + 127) // 128, : k // 128].float()
        scales = scales.repeat_interleave(128, dim=0)[:rows]
    else:
        scales = scale[: k // 128, :rows].float().T
    return values * scales.repeat_interleave(128, dim=1)


def create_fp8_blockwise_tensors(
    M, K, N, layout, fp8_dtype_a, fp8_dtype_b, a_2d, pow2_scales, magnitudes=True, exact=False
):
    """Create FP8 block-scaled inputs and references dequantized from the buffers ``layout``
    consumes. TE's A takes 128x128 (``a_2d``) or 1x128 blocks, TE's B always 1x128 blocks.
    ``exact`` uses integer data in [-4, 4] and scales in {1/2, 1, 2}, exact in FP32 in any order.
    """
    A_ref, B_ref = create_regular_tensors(M, K, N, layout, dtype=torch.float32)
    if magnitudes:
        # distinct power-of-two scales per block, so a misindexed scale shows up
        for t in (A_ref, B_ref):
            t.mul_(torch.exp2(torch.randint(-4, 5, (t.shape[0], 1), device=t.device).float()))
            t.mul_(torch.exp2(torch.randint(-4, 5, (1, t.shape[1]), device=t.device).float()))

    def quantize(t, fp8_dtype, is_2d):
        quantizer = Float8BlockQuantizer(
            fp8_dtype=fp8_dtype,
            rowwise=True,
            columnwise=True,
            force_pow_2_scales=pow2_scales,
            block_scaling_dim=2 if is_2d else 1,
        )
        return quantizer(t.to(torch.bfloat16))

    A_q = quantize(A_ref, fp8_dtype_a, a_2d)
    B_q = quantize(B_ref, fp8_dtype_b, False)
    if exact:
        for t, fp8_dtype in ((A_q, fp8_dtype_a), (B_q, fp8_dtype_b)):
            for data in (t._rowwise_data, t._columnwise_data):
                ints = torch.randint(-4, 5, data.shape, device=data.device).float()
                data.copy_(ints.to(_TORCH_FP8_DTYPES[fp8_dtype]).view(data.dtype))
            for scale in (t._rowwise_scale_inv, t._columnwise_scale_inv):
                scale.copy_(torch.exp2(torch.randint(-1, 2, scale.shape, device=scale.device)))

    def reference(t, fp8_dtype, is_2d, rowwise):
        if rowwise:
            return _dequantize_fp8_blockwise(
                t._rowwise_data, t._rowwise_scale_inv, fp8_dtype, is_2d
            )
        return _dequantize_fp8_blockwise(
            t._columnwise_data, t._columnwise_scale_inv, fp8_dtype, is_2d
        ).T

    transa, transb = layout[0] == "T", layout[1] == "T"
    return (
        A_q,
        B_q,
        reference(A_q, fp8_dtype_a, a_2d, transa),
        reference(B_q, fp8_dtype_b, False, not transb),
    )


# ==============================================================================
# Triton backend (NVTE_GEMM_BACKEND=TRITON)
# ==============================================================================

# --- Triton helpers -----------------------------------------------------------


def triton_call_gemm(A, B, layout, out_dtype, use_triton=True):
    """Call general_gemm() with the Triton backend or the native C++ reference."""
    _set_backend(use_triton, "TRITON")
    output, _, _, _ = general_gemm(
        A=A,
        B=B,
        out_dtype=out_dtype,
        layout=layout,
    )
    return output


def triton_call_gemm_with_bias(A, B, layout, out_dtype, bias, grad, use_triton=True):
    """Call general_gemm() with a bias argument.

    Returns (output, bias_grad). When grad=True the GEMM uses the BGRADB
    epilogue and bias_grad contains the reduced bias gradient; otherwise it uses
    the BIAS epilogue and bias is fused into the output.
    """
    _set_backend(use_triton, "TRITON")
    output, bias_grad, _, _ = general_gemm(
        A=A,
        B=B,
        out_dtype=out_dtype,
        layout=layout,
        bias=bias,
        grad=grad,
    )
    return output, bias_grad


# --- Approach 1: Triton vs PyTorch torch.matmul reference ---------------------


@requires_triton_backend
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", TRITON_REGULAR_DTYPES)
def test_triton_vs_pytorch_regular(M, K, N, layout, dtype):
    """Test Triton GEMM vs torch.matmul for regular tensors."""
    torch.manual_seed(42)
    A, B = create_regular_tensors(M, K, N, layout, dtype=dtype)

    output = triton_call_gemm(A, B, layout, out_dtype=dtype, use_triton=True)
    expected = compute_pytorch_reference(A.float(), B.float(), layout)

    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=1e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FP8_FORMAT_COMBOS, ids=["e4m3_e4m3", "e5m2_e5m2"])
def test_triton_vs_pytorch_fp8(M, K, N, layout, fp8_format):
    """Test Triton GEMM vs torch.matmul for Float8Tensor inputs."""
    torch.manual_seed(42)
    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    output = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "a_scale, b_scale",
    [(4.0, 0.25), (16.0, 0.125), (0.5, 2.0)],
    ids=["a=4,b=0.25", "a=16,b=0.125", "a=0.5,b=2"],
)
def test_triton_vs_pytorch_fp8_scales(layout, a_scale, b_scale):
    """FP8 GEMM with non-unity per-tensor scales.

    ``test_triton_vs_pytorch_fp8`` above quantizes both operands with
    ``scale=1.0`` -- ``scale_inv=1.0`` -- so a kernel bug that dropped the
    ``accumulator *= a_scale * b_scale`` fold-back would still pass the assert.
    Use asymmetric non-unity scales (product 1 to keep output magnitude
    comparable) so any missing scale multiply produces a systematically wrong
    result. Uses a single shape to keep the parametrize matrix small.
    """
    torch.manual_seed(42)
    M, K, N = 768, 768, 4096
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M,
        K,
        N,
        layout,
        tex.DType.kFloat8E4M3,
        tex.DType.kFloat8E4M3,
        a_scale=a_scale,
        b_scale=b_scale,
    )

    output = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@pytest.mark.skip(reason="Triton compiler bug with mixed FP8 formats (triton-lang/triton#9567)")
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "fp8_format", TRITON_FP8_MIXED_FORMAT_COMBOS, ids=["e4m3_e5m2", "e5m2_e4m3"]
)
def test_triton_vs_pytorch_fp8_mixed(M, K, N, layout, fp8_format):
    """Test Triton GEMM vs torch.matmul for mixed Float8Tensor formats."""
    torch.manual_seed(42)
    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    output = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@requires_mxfp8_support
@requires_torch210
@pytest.mark.parametrize("M, K, N", TRITON_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_triton_vs_pytorch_mxfp8(M, K, N, layout):
    """Test Triton GEMM vs torch.matmul for MXFP8Tensor inputs."""
    torch.manual_seed(42)
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(M, K, N, layout)

    output = triton_call_gemm(A_mxfp8, B_mxfp8, layout, out_dtype=torch.bfloat16, use_triton=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@requires_mxfp8_support
@requires_torch210
@pytest.mark.parametrize("M, K, N", TRITON_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "alpha, beta, accumulate",
    [
        (-2.5, 0.0, False),
        (3.5, 0.0, False),
        (1.0, 1.0, True),
        (-2.5, 1.0, True),
    ],
    ids=["alpha=-2.5", "alpha=3.5", "acc-beta=1", "alpha=-2.5,acc-beta=1"],
)
def test_triton_mxfp8_alpha_beta_accumulate(M, K, N, layout, alpha, beta, accumulate):
    """MXFP8 Triton GEMM with the alpha/beta/accumulate epilogue.

    Exercises the fused-op pipeline entry points where
    ``BasicLinear._functional_forward`` folds a scale/add into the GEMM by
    passing ``alpha=<scale>, accumulate_into_out=True``. A prior version of
    ``mxfp8_matmul`` silently dropped these three parameters, so the kernel
    computed ``C = A @ B`` regardless.
    """
    torch.manual_seed(42)
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(M, K, N, layout)

    out_shape = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout).shape
    d_init = torch.randn(out_shape, dtype=torch.bfloat16, device="cuda") * 0.5

    ab = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)
    expected = alpha * ab
    if accumulate:
        expected = expected + beta * d_init.float()

    d = d_init.clone()
    _set_backend(True, "TRITON")
    out, _, _, _ = general_gemm(
        A=A_mxfp8,
        B=B_mxfp8,
        out_dtype=torch.bfloat16,
        layout=layout,
        out=d,
        alpha=alpha,
        beta=beta,
        accumulate=accumulate,
    )

    torch.testing.assert_close(
        out.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@requires_mxfp8_support
@requires_torch210
@pytest.mark.parametrize("M, K, N", TRITON_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_triton_mxfp8_bias(M, K, N, layout):
    """MXFP8 forward GEMM with the BIAS epilogue.

    ``mxfp8_matmul_kernel`` implements a BIAS path so ``TransformerLayer`` /
    ``te.ops.Linear(bias=True)`` under MXFP8 flow through Triton instead of
    falling back to hipBLASLt (which asserts on MXFP8+bias). Compares the
    fused-bias output against a plain-matmul reference with the same bias added
    post-hoc.
    """
    torch.manual_seed(42)
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(M, K, N, layout)

    out_features = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout).shape[-1]
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")

    triton_out, _ = triton_call_gemm_with_bias(
        A_mxfp8, B_mxfp8, layout, torch.bfloat16, bias, grad=False, use_triton=True
    )

    no_bias_out = triton_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.bfloat16, use_triton=True
    )
    assert not torch.allclose(
        triton_out.float(), no_bias_out.float(), atol=1e-4
    ), "Triton MXFP8 output matches no-bias output; BIAS epilogue appears inactive."

    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout) + bias.float()
    torch.testing.assert_close(
        triton_out.float(),
        expected.float(),
        atol=5e-3,
        rtol=1e-2,
    )


# --- Approach 2: Triton vs C++ tex.generic_gemm reference ---------------------


@requires_triton_backend
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", TRITON_REGULAR_DTYPES)
def test_triton_vs_cpp_regular(M, K, N, layout, dtype):
    """Test Triton GEMM vs C++ generic_gemm for regular tensors."""
    torch.manual_seed(42)
    A, B = create_regular_tensors(M, K, N, layout, dtype=dtype)

    triton_out = triton_call_gemm(A, B, layout, out_dtype=dtype, use_triton=True)
    cpp_out = triton_call_gemm(A, B, layout, out_dtype=dtype, use_triton=False)

    torch.testing.assert_close(
        triton_out.float(),
        cpp_out.float(),
        atol=1e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FP8_FORMAT_COMBOS, ids=["e4m3_e4m3", "e5m2_e5m2"])
def test_triton_vs_cpp_fp8(M, K, N, layout, fp8_format):
    """Test Triton GEMM vs C++ generic_gemm for Float8Tensor inputs."""
    torch.manual_seed(42)
    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, _, _ = create_fp8_tensors(M, K, N, layout, fp8_dtype_a, fp8_dtype_b)

    triton_out = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=True)
    cpp_out = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=False)

    torch.testing.assert_close(
        triton_out.float(),
        cpp_out.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@pytest.mark.skip(reason="Triton compiler bug with mixed FP8 formats (triton-lang/triton#9567)")
@pytest.mark.parametrize("M, K, N", TRITON_REGULAR_FP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "fp8_format", TRITON_FP8_MIXED_FORMAT_COMBOS, ids=["e4m3_e5m2", "e5m2_e4m3"]
)
def test_triton_vs_cpp_fp8_mixed(M, K, N, layout, fp8_format):
    """Test Triton GEMM vs C++ generic_gemm for mixed Float8Tensor formats."""
    torch.manual_seed(42)
    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, _, _ = create_fp8_tensors(M, K, N, layout, fp8_dtype_a, fp8_dtype_b)

    triton_out = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=True)
    cpp_out = triton_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_triton=False)

    torch.testing.assert_close(
        triton_out.float(),
        cpp_out.float(),
        atol=5e-3,
        rtol=1e-2,
    )


@requires_triton_backend
@requires_mxfp8_support
@requires_torch210
@pytest.mark.parametrize("M, K, N", TRITON_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_triton_vs_cpp_mxfp8(M, K, N, layout):
    """Test Triton GEMM vs C++ generic_gemm for MXFP8Tensor inputs."""
    torch.manual_seed(42)
    A_mxfp8, B_mxfp8, _, _ = create_mxfp8_tensors(M, K, N, layout)

    triton_out = triton_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.bfloat16, use_triton=True
    )
    cpp_out = triton_call_gemm(A_mxfp8, B_mxfp8, layout, out_dtype=torch.bfloat16, use_triton=False)

    torch.testing.assert_close(
        triton_out.float(),
        cpp_out.float(),
        atol=5e-3,
        rtol=1e-2,
    )


# --- Triton bias epilogue coverage --------------------------------------------
#
# The Triton wrapper must honor the `bias` + `grad` arguments to general_gemm:
#   - grad=False + bias present -> BIAS epilogue, bias added to output
#   - grad=True  + bias present -> BGRADB epilogue, bias gradient returned as
#                                  the second element of general_gemm's tuple
# Layout TN matches TE Linear's forward convention: A=weight[M,K],
# B=input[N,K], output[N,M]; BIAS reads bias[M], BGRADB reduces to shape [N].

TRITON_BIAS_SHAPES = [(128, 256, 512), (229, 541, 541), (71, 71, 3571)]


@requires_triton_backend
@pytest.mark.parametrize("M, K, N", TRITON_BIAS_SHAPES)
@pytest.mark.parametrize("dtype", TRITON_REGULAR_DTYPES)
def test_triton_vs_cpp_bias_forward(M, K, N, dtype):
    """Forward with BIAS epilogue: Triton must match C++ when bias is fused."""
    torch.manual_seed(42)
    A, B = create_regular_tensors(M, K, N, "TN", dtype=dtype)
    bias = torch.randn((M,), dtype=dtype, device="cuda")

    triton_out, _ = triton_call_gemm_with_bias(A, B, "TN", dtype, bias, grad=False, use_triton=True)
    cpp_out, _ = triton_call_gemm_with_bias(A, B, "TN", dtype, bias, grad=False, use_triton=False)

    no_bias_out = triton_call_gemm(A, B, "TN", out_dtype=dtype, use_triton=True)
    assert not torch.allclose(
        triton_out.float(), no_bias_out.float(), atol=1e-4
    ), "Triton output matches no-bias output; BIAS epilogue appears inactive."

    torch.testing.assert_close(
        triton_out.float(),
        cpp_out.float(),
        atol=5e-3,
        rtol=1e-2,
    )


TRITON_WGRAD_SHAPES = [
    # (batch*seq, in_features, out_features) -- TE Linear wgrad pattern
    (256, 128, 512),
    (512, 541, 229),
    (128, 3571, 71),
]


@requires_triton_backend
@pytest.mark.parametrize("batch, in_features, out_features", TRITON_WGRAD_SHAPES)
@pytest.mark.parametrize("dtype", REGULAR_DTYPES, ids=["fp32", "fp16", "bf16"])
def test_triton_vs_cpp_bias_grad(batch, in_features, out_features, dtype):
    """Backward with BGRADB epilogue: Triton must produce the correct bias gradient.

    Exercises the same call shape TE Linear uses for weight-grad:
      general_gemm(x, dy, layout="NT", bias=<weight.bias>, grad=True)
    A=x[batch, in_features], B=dy[batch, out_features].
    The reduced bias gradient is expected to equal dy.sum(dim=0).

    Regression guard for the wrapper bug where the epilogue was hardcoded to
    DEFAULT, which silently zeroed the returned bias gradient.
    """
    torch.manual_seed(42)
    A = torch.randn((batch, in_features), dtype=dtype, device="cuda") * 0.5
    B = torch.randn((batch, out_features), dtype=dtype, device="cuda") * 0.5
    bias = torch.zeros((out_features,), dtype=dtype, device="cuda")

    _, triton_bias_grad = triton_call_gemm_with_bias(
        A, B, "NT", dtype, bias, grad=True, use_triton=True
    )
    _, cpp_bias_grad = triton_call_gemm_with_bias(
        A, B, "NT", dtype, bias, grad=True, use_triton=False
    )

    assert triton_bias_grad is not None, "Triton did not return a bias gradient tensor."
    assert cpp_bias_grad is not None, "C++ did not return a bias gradient tensor."
    assert (
        triton_bias_grad.abs().sum().item() > 0
    ), "Triton bias gradient is all zeros -- BGRADB epilogue appears inactive."

    expected = B.float().sum(dim=0)
    torch.testing.assert_close(
        triton_bias_grad.float(),
        expected,
        atol=5e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        triton_bias_grad.float(),
        cpp_bias_grad.float(),
        atol=5e-3,
        rtol=1e-2,
    )


# Batched (multi-dim) FP8 coverage. The 2D fp8 case is already covered by
# test_triton_vs_pytorch_fp8 above; this exercises the backend's
# flatten-leading-dims semantics for tensors with ndim > 2.
@requires_triton_backend
@pytest.mark.parametrize(
    "batch_size, M, K, N",
    [
        (2, 128, 256, 512),
        (4, 64, 128, 256),
    ],
)
def test_triton_vs_pytorch_fp8_multidim(batch_size, M, K, N):
    torch.manual_seed(42)
    # TN layout: A=[batch, M, K], B=[batch, N, K]. Leading dims flatten.
    A_f32 = torch.randn(batch_size, M, K, dtype=torch.float32, device="cuda") * 0.5
    B_f32 = torch.randn(batch_size, N, K, dtype=torch.float32, device="cuda") * 0.5

    A_fp8 = Float8Quantizer(
        scale=torch.full([1], 1.0, dtype=torch.float32, device="cuda"),
        amax=torch.empty([1], dtype=torch.float32, device="cuda"),
        fp8_dtype=tex.DType.kFloat8E4M3,
    )(A_f32)
    B_fp8 = Float8Quantizer(
        scale=torch.full([1], 1.0, dtype=torch.float32, device="cuda"),
        amax=torch.empty([1], dtype=torch.float32, device="cuda"),
        fp8_dtype=tex.DType.kFloat8E4M3,
    )(B_f32)

    output = triton_call_gemm(A_fp8, B_fp8, layout="TN", out_dtype=torch.float32)

    # Reference: flatten leading dims, then B @ A.T (TN semantics).
    A_flat = A_fp8.dequantize().reshape(-1, K)  # [batch*M, K]
    B_flat = B_fp8.dequantize().reshape(-1, K)  # [batch*N, K]
    expected = torch.matmul(B_flat, A_flat.T).reshape(batch_size, N, batch_size * M)

    torch.testing.assert_close(
        output.to(torch.float32),
        expected.to(torch.float32),
        atol=5e-3,
        rtol=1e-2,
    )


# ==============================================================================
# FlyDSL backend (NVTE_GEMM_BACKEND=FLYDSL)
# ==============================================================================

# --- FlyDSL fallback detection ------------------------------------------------

_FLYDSL_FALLBACK_TAG = "[FLYDSL WARNING]"


def _run_capturing_fallback(fn):
    """Run ``fn`` with FlyDSL fallback warnings enabled and captured.

    Returns ``(result, fell_back)`` where ``fell_back`` is True if the dispatch
    emitted a ``[FLYDSL WARNING]`` fallback for any GEMM in ``fn``. The env var
    makes cpp_extensions/gemm.py warn (instead of silently) when a FlyDSL GEMM
    is unsupported and it falls back to the default backend.
    """
    old = os.environ.get("NVTE_FLYDSL_GEMM_WARN_FALLBACK")
    os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = "1"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn()
        fell_back = any(_FLYDSL_FALLBACK_TAG in str(w.message) for w in caught)
        return result, fell_back
    finally:
        if old is None:
            os.environ.pop("NVTE_FLYDSL_GEMM_WARN_FALLBACK", None)
        else:
            os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = old


# --- FlyDSL helpers -----------------------------------------------------------


def _assert_flydsl_ran(use_flydsl, fell_back):
    """Fail if FlyDSL was requested for a supported config but silently fell back.

    Every shape in this suite is tile-aligned and a config the backend supports,
    so a fallback means FlyDSL did not actually run and the comparison below
    would be vacuous (native vs native).
    """
    if use_flydsl and fell_back:
        pytest.fail(
            "FlyDSL GEMM unexpectedly fell back to the native backend; "
            "the FlyDSL path was not exercised."
        )


def flydsl_call_gemm(A, B, layout, out_dtype, use_flydsl=True):
    """Call ``general_gemm`` through either FlyDSL or the native C++ path."""
    _set_backend(use_flydsl, "FLYDSL")

    (output, bias_grad, gelu_input, extra_output), fell_back = _run_capturing_fallback(
        lambda: general_gemm(
            A=A,
            B=B,
            out_dtype=out_dtype,
            layout=layout,
            bias=None,
            quantization_params=None,
            gelu=False,
            grad=False,
            accumulate=False,
        )
    )
    _assert_flydsl_ran(use_flydsl, fell_back)

    assert bias_grad is None
    assert gelu_input is None
    assert extra_output is None
    return output


def flydsl_call_gemm_with_bias(A, B, layout, out_dtype, bias, use_flydsl=True):
    """Call ``general_gemm`` with a fused forward BIAS epilogue.

    Bias is a 1-D vector along the output feature axis (the last dim of the
    returned ``(*, out_features)`` tensor) and is added to the matmul result.
    """
    _set_backend(use_flydsl, "FLYDSL")

    (output, bias_grad, gelu_input, extra_output), fell_back = _run_capturing_fallback(
        lambda: general_gemm(
            A=A,
            B=B,
            out_dtype=out_dtype,
            layout=layout,
            bias=bias,
            quantization_params=None,
            gelu=False,
            grad=False,
            accumulate=False,
        )
    )
    _assert_flydsl_ran(use_flydsl, fell_back)

    assert gelu_input is None
    assert extra_output is None
    return output, bias_grad


def flydsl_call_gemm_with_gelu(A, B, layout, out_dtype, bias=None, use_flydsl=True):
    """Call ``general_gemm`` with a fused forward GELU (GELU_AUX) epilogue.

    Returns ``(output, gelu_input)`` where ``output`` is ``gelu(A@B[+bias])``
    and ``gelu_input`` is the saved pre-activation (``A@B[+bias]``) that the
    backward pass consumes.
    """
    _set_backend(use_flydsl, "FLYDSL")

    (output, bias_grad, gelu_input, extra_output), fell_back = _run_capturing_fallback(
        lambda: general_gemm(
            A=A,
            B=B,
            out_dtype=out_dtype,
            layout=layout,
            bias=bias,
            quantization_params=None,
            gelu=True,
            grad=False,
            accumulate=False,
        )
    )
    _assert_flydsl_ran(use_flydsl, fell_back)

    assert bias_grad is None
    assert extra_output is None
    return output, gelu_input


def gelu_tanh_ref(x):
    """tanh-approx GELU reference (matches the kernel and torch approximate='tanh')."""
    return torch.nn.functional.gelu(x, approximate="tanh")


def assert_gemm_close(actual, expected, *, atol, rtol):
    """Compare through FP32 so output narrowing does not hide diagnostics."""
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=atol,
        rtol=rtol,
        equal_nan=False,
    )


# --- Approach 1: FlyDSL vs PyTorch torch.matmul reference ---------------------


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_pytorch_regular(M, K, N, layout, dtype):
    """Test regular FlyDSL GEMM against an FP32 PyTorch reference."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    output = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=True)
    expected = compute_pytorch_reference(A.float(), B.float(), layout)

    assert_gemm_close(output, expected, atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_fp8(M, K, N, layout, fp8_format):
    """Test same-format and mixed-format tensor-wise FP8 FlyDSL GEMMs."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    output = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_mxfp8(M, K, N, layout, fp8_format):
    """Test same-format and mixed-format MXFP8 FlyDSL GEMMs."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    output = flydsl_call_gemm(A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True)
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
def test_flydsl_mxfp8_unsupported_shape_falls_back():
    """An MXFP8 shape FlyDSL cannot tile must fall back, not crash.

    M=128 is not a multiple of the 256-wide kernel M tile, so FlyDSL rejects it
    with ``FlyDSLUnsupportedError`` -- the only type ``general_gemm`` catches.
    Dispatch must degrade to the C++ backend rather than propagating an
    uncatchable ValueError/RuntimeError, and the fallen-back result must still
    be correct.

    An M/N-tiling mismatch is used rather than an untileable K: the C++ MXFP8
    backend shares FlyDSL's K%128 constraint, so a K-based rejection would also
    fail C++ and could never produce a comparable result. K=512 here keeps the
    scale packing and K-tile count valid, isolating the M-tiling rejection.
    """
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    _set_backend(True, "FLYDSL")
    torch.manual_seed(42)

    M, K, N = 128, 512, 256
    fp8_dtype = tex.DType.kFloat8E4M3
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, "TN", fp8_dtype, fp8_dtype
    )

    old_warn = os.environ.get("NVTE_FLYDSL_GEMM_WARN_FALLBACK")
    os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = "1"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            output, _, _, _ = general_gemm(
                A=A_mxfp8,
                B=B_mxfp8,
                out_dtype=torch.float32,
                layout="TN",
                bias=None,
                quantization_params=None,
                gelu=False,
                grad=False,
                accumulate=False,
            )
    finally:
        if old_warn is None:
            os.environ.pop("NVTE_FLYDSL_GEMM_WARN_FALLBACK", None)
        else:
            os.environ["NVTE_FLYDSL_GEMM_WARN_FALLBACK"] = old_warn

    fallback_msgs = [str(w.message) for w in caught if _FLYDSL_FALLBACK_TAG in str(w.message)]
    for msg in fallback_msgs:
        print(msg)  # visible with ``pytest -s``
    assert fallback_msgs, (
        "an untileable MXFP8 shape should fall back to the C++ backend, "
        "but no [FLYDSL WARNING] fallback was emitted"
    )
    expected = compute_pytorch_reference(A_deq.float(), B_deq.float(), "TN")
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_mxfp4_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP4_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "out_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"]
)
def test_flydsl_vs_pytorch_mxfp4(M, K, N, layout, out_dtype):
    """Test MXFP4 FlyDSL GEMMs (gfx1250) against an FP32 PyTorch reference."""
    torch.manual_seed(42)

    A_mxfp4, B_mxfp4, A_deq, B_deq = create_mxfp4_tensors(M, K, N, layout)

    output = flydsl_call_gemm(A_mxfp4, B_mxfp4, layout, out_dtype=out_dtype, use_flydsl=True)
    expected = compute_pytorch_reference(A_deq, B_deq, layout)

    assert output.dtype == out_dtype
    if out_dtype == torch.float32:
        assert_gemm_close(output, expected, atol=1e-3, rtol=1e-4)
    else:
        assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_mxfp4_backend
def test_flydsl_mxfp4_unsupported_shape_raises():
    """MXFP4 configs FlyDSL cannot run raise FlyDSLUnsupportedError.

    ``general_gemm`` raises it, as gfx1250 has no other MXFP4 GEMM.
    """
    from transformer_engine.pytorch.flydsl_kernels.gemm import (
        FlyDSLUnsupportedError,
        te_generic_gemm_flydsl,
    )

    torch.manual_seed(42)
    # M=128 is not a multiple of the 256-wide kernel tile
    A_mxfp4, B_mxfp4, _, _ = create_mxfp4_tensors(128, 512, 256, "TN")
    with pytest.raises(FlyDSLUnsupportedError):
        te_generic_gemm_flydsl(A_mxfp4, True, B_mxfp4, False, None, None, tex.DType.kBFloat16)


_FP8_BLOCKWISE_SCALES = ["e8m0", "fp32"]


def _set_fp8_blockwise_scales(monkeypatch, scales):
    """Pick the FP8 block-scaling GEMM path the way TE does: power-of-two scales run the
    E8M0-scaled WMMA, NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 the FP32 split accumulator."""
    if scales == "fp32":
        monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
    else:
        monkeypatch.delenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", raising=False)
    return scales == "e8m0"


def _assert_fp8_blockwise_close(output, A_deq, B_deq, layout, out_dtype):
    """Compare against an FP64 reference with a tolerance scaled by sum_k |a_k * b_k|: the gfx1250
    FP8 WMMAs do not accumulate a K step in full FP32 precision."""
    expected = compute_pytorch_reference(A_deq.double(), B_deq.double(), layout)
    bound = compute_pytorch_reference(A_deq.double().abs(), B_deq.double().abs(), layout)
    # rtol covers rounding to the output dtype
    rtol = {torch.float32: 0.0, torch.bfloat16: 1e-2, torch.float16: 2e-3}[out_dtype]
    tol = 1e-3 * bound + rtol * expected.abs()
    err = (output.double() - expected).abs()
    bad = err > tol
    if bad.any():
        i = (err / tol.clamp_min(torch.finfo(torch.float64).tiny)).argmax()
        r, c = divmod(i.item(), err.shape[-1])
        raise AssertionError(
            f"{bad.sum().item()} / {bad.numel()} elements out of tolerance; worst at ({r}, {c}): "
            f"output={output[r, c].item():.6g} expected={expected[r, c].item():.6g} "
            f"sum|ab|={bound[r, c].item():.6g} tol={tol[r, c].item():.6g}"
        )


def _assert_fp8_blockwise_exact(output, expected, out_dtype):
    """Bitwise check against ``expected`` (exact FP64) rounded once to ``out_dtype``."""
    expected = expected.to(out_dtype)
    bits = torch.int32 if out_dtype == torch.float32 else torch.int16
    bad = output.view(bits) != expected.view(bits)
    if bad.any():
        r, c = divmod(bad.flatten().nonzero()[0].item(), bad.shape[-1])
        raise AssertionError(
            f"{bad.sum().item()} / {bad.numel()} elements differ; first at ({r}, {c}): "
            f"output={output[r, c].item():.8g} expected={expected[r, c].item():.8g}"
        )


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_FP8_BLOCKWISE_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("a_2d", [True, False], ids=["1Dx2D", "1Dx1D"])
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
@pytest.mark.parametrize(
    "out_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"]
)
def test_flydsl_fp8_blockwise_exact(M, K, N, layout, a_2d, scales, out_dtype, monkeypatch):
    """FP8 block-scaled FlyDSL GEMMs on exactly representable inputs match FP64 bit for bit."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    e4m3 = tex.DType.kFloat8E4M3
    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        M, K, N, layout, e4m3, e4m3, a_2d, pow2, exact=True
    )
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=out_dtype, use_flydsl=True)

    assert output.dtype == out_dtype
    expected = compute_pytorch_reference(A_deq.double(), B_deq.double(), layout)
    _assert_fp8_blockwise_exact(output, expected, out_dtype)


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
def test_flydsl_fp8_blockwise_exact_formats(layout, fp8_format, scales, monkeypatch):
    """Same- and mixed-format FP8 block-scaled FlyDSL GEMMs, bitwise on exact inputs."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 640, 768, layout, *fp8_format, a_2d=True, pow2_scales=pow2, exact=True
    )
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=torch.float32, use_flydsl=True)
    expected = compute_pytorch_reference(A_deq.double(), B_deq.double(), layout)
    _assert_fp8_blockwise_exact(output, expected, torch.float32)


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_FP8_BLOCKWISE_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("a_2d", [True, False], ids=["1Dx2D", "1Dx1D"])
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
def test_flydsl_vs_pytorch_fp8_blockwise(M, K, N, layout, a_2d, scales, monkeypatch):
    """Test FP8 block-scaled FlyDSL GEMMs (gfx1250) against an FP32 PyTorch reference."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        M, K, N, layout, tex.DType.kFloat8E4M3, tex.DType.kFloat8E4M3, a_2d, pow2
    )
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=torch.float32, use_flydsl=True)

    assert output.dtype == torch.float32
    _assert_fp8_blockwise_close(output, A_deq, B_deq, layout, torch.float32)


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
def test_flydsl_vs_pytorch_fp8_blockwise_formats(layout, fp8_format, scales, monkeypatch):
    """Same- and mixed-format (hybrid recipe) FP8 block-scaled FlyDSL GEMMs."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 512, 512, layout, *fp8_format, a_2d=True, pow2_scales=pow2
    )
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=torch.float32, use_flydsl=True)
    _assert_fp8_blockwise_close(output, A_deq, B_deq, layout, torch.float32)


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "out_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"]
)
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
def test_flydsl_vs_pytorch_fp8_blockwise_out_dtype(layout, out_dtype, scales, monkeypatch):
    """FP8 block-scaled FlyDSL GEMMs with FP32 / BF16 / FP16 output."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    # unit magnitudes keep the FP16 output in range
    e4m3 = tex.DType.kFloat8E4M3
    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 512, 768, layout, e4m3, e4m3, True, pow2, magnitudes=False
    )
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=out_dtype, use_flydsl=True)

    assert output.dtype == out_dtype
    _assert_fp8_blockwise_close(output, A_deq, B_deq, layout, out_dtype)


_FP8_BLOCKWISE_EPILOGUES = [
    # (alpha, beta, accumulate, bias dtype)
    (1.0, None, True, None),
    (1.0, -0.5, True, None),
    (-2.5, None, False, None),
    (0.5, -0.5, True, None),
    (1.0, None, False, torch.bfloat16),
    (1.0, None, False, torch.float32),
    (-2.5, None, True, torch.bfloat16),
    (0.5, -0.5, True, torch.float32),
]
_FP8_BLOCKWISE_EPILOGUE_IDS = [
    "acc",
    "acc-beta=-0.5",
    "alpha=-2.5",
    "alpha=0.5,acc-beta=-0.5",
    "bias_bf16",
    "bias_fp32",
    "alpha=-2.5,acc,bias_bf16",
    "alpha=0.5,acc-beta=-0.5,bias_fp32",
]


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "out_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"]
)
@pytest.mark.parametrize("scales", _FP8_BLOCKWISE_SCALES)
@pytest.mark.parametrize(
    "alpha, beta, accumulate, bias_dtype", _FP8_BLOCKWISE_EPILOGUES, ids=_FP8_BLOCKWISE_EPILOGUE_IDS
)
def test_flydsl_vs_pytorch_fp8_blockwise_epilogue(
    layout, out_dtype, scales, alpha, beta, accumulate, bias_dtype, monkeypatch
):
    """FP8 block-scaled FlyDSL GEMM epilogues: ``D = alpha * A @ B [+ beta * D] [+ bias]``."""
    torch.manual_seed(42)
    pow2 = _set_fp8_blockwise_scales(monkeypatch, scales)

    # multiples of 1/4 keep D and bias exact through the epilogue
    e4m3 = tex.DType.kFloat8E4M3
    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 512, 768, layout, e4m3, e4m3, True, pow2, exact=True
    )
    expected = alpha * compute_pytorch_reference(A_deq.double(), B_deq.double(), layout)

    def quarters(shape, dtype):
        return (torch.randint(-64, 65, shape, device="cuda") / 4).to(dtype)

    d_init = quarters(expected.shape, out_dtype)
    bias = None if bias_dtype is None else quarters(expected.shape[-1:], bias_dtype)
    if accumulate:
        expected += (1.0 if beta is None else beta) * d_init.double()
    if bias is not None:
        expected += bias.double()

    _set_backend(True, "FLYDSL")
    d = d_init.clone()
    output, bias_grad, gelu_input, extra_output = general_gemm(
        A=A_q,
        B=B_q,
        out_dtype=out_dtype,
        layout=layout,
        out=d,
        alpha=alpha,
        beta=beta,
        accumulate=accumulate,
        bias=bias,
    )

    assert bias_grad is None and gelu_input is None and extra_output is None
    assert output.data_ptr() == d.data_ptr()
    _assert_fp8_blockwise_exact(output, expected, out_dtype)


@requires_flydsl_fp8_blockwise_backend
def test_flydsl_fp8_blockwise_unsupported_epilogues_raise():
    """FP8 block-scaled FlyDSL GEMM rejects GELU, DGELU and bias-gradient epilogues."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import FlyDSLUnsupportedError

    torch.manual_seed(42)
    e4m3 = tex.DType.kFloat8E4M3
    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 512, 768, "TN", e4m3, e4m3, True, True
    )
    shape = compute_pytorch_reference(A_deq, B_deq, "TN").shape
    bias = torch.randn(shape[-1], device="cuda")
    gelu_in = torch.randn(shape, device="cuda")
    _set_backend(True, "FLYDSL")
    kwargs = dict(A=A_q, B=B_q, out_dtype=torch.float32, layout="TN")
    for epilogue in (
        dict(gelu=True),
        dict(gelu=True, bias=bias),
        dict(gelu=True, grad=True, gelu_in=gelu_in),
        dict(bias=bias, grad=True),
    ):
        with pytest.raises(FlyDSLUnsupportedError):
            general_gemm(**kwargs, **epilogue)
    with pytest.raises(ValueError):
        general_gemm(**kwargs, bias=torch.randn(shape[0], device="cuda"))


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_fp8_blockwise_strict_split_wmma(layout, fp8_format, monkeypatch):
    """The gfx1250-strict FP32-scale path (unit-scale WMMA) is exact and matches the plain WMMA
    path bit for bit; forced here so it also runs on non-strict gfx1250."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import fp8_blocked_gemm

    torch.manual_seed(42)
    _set_fp8_blockwise_scales(monkeypatch, "fp32")
    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 640, 768, layout, *fp8_format, a_2d=True, pow2_scales=False, exact=True
    )
    A_w, B_w, _, _ = create_fp8_blockwise_tensors(
        512, 640, 768, layout, *fp8_format, a_2d=True, pow2_scales=False
    )
    plain = flydsl_call_gemm(A_w, B_w, layout, out_dtype=torch.float32, use_flydsl=True)

    monkeypatch.setattr(fp8_blocked_gemm, "strict_target", lambda: True)
    output = flydsl_call_gemm(A_q, B_q, layout, out_dtype=torch.float32, use_flydsl=True)
    expected = compute_pytorch_reference(A_deq.double(), B_deq.double(), layout)
    _assert_fp8_blockwise_exact(output, expected, torch.float32)
    strict = flydsl_call_gemm(A_w, B_w, layout, out_dtype=torch.float32, use_flydsl=True)
    assert torch.equal(strict.view(torch.int32), plain.view(torch.int32))


@requires_flydsl_fp8_blockwise_backend
def test_flydsl_fp8_blockwise_fp32_quantizer_scales_without_env(monkeypatch):
    """A quantizer that produced non-power-of-two scales gets the exact FP32 path even when
    NVTE_FP8_BLOCK_SCALING_FP32_SCALES is unset."""
    torch.manual_seed(42)
    monkeypatch.delenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", raising=False)

    A_q, B_q, A_deq, B_deq = create_fp8_blockwise_tensors(
        512, 512, 512, "TN", tex.DType.kFloat8E4M3, tex.DType.kFloat8E4M3, True, False
    )
    output = flydsl_call_gemm(A_q, B_q, "TN", out_dtype=torch.float32, use_flydsl=True)
    _assert_fp8_blockwise_close(output, A_deq, B_deq, "TN", torch.float32)


@requires_flydsl_fp8_blockwise_backend
@pytest.mark.parametrize(
    "M, K, N, a_2d, b_2d",
    [
        (128, 512, 256, True, False),  # M is not a multiple of the 256-wide kernel tile
        (512, 512, 512, True, True),  # 2D-scaled TE B (only 1Dx1D and 1Dx2D are supported)
    ],
    ids=["unaligned_M", "2D_B"],
)
def test_flydsl_fp8_blockwise_unsupported_raises(M, K, N, a_2d, b_2d):
    """FP8 block-scaling configs FlyDSL cannot run raise FlyDSLUnsupportedError.

    ``general_gemm`` raises it, as gfx1250 has no other FP8 block-scaling GEMM.
    """
    from transformer_engine.pytorch.flydsl_kernels.gemm import (
        FlyDSLUnsupportedError,
        te_generic_gemm_flydsl,
    )

    torch.manual_seed(42)
    A_ref, B_ref = create_regular_tensors(M, K, N, "TN", dtype=torch.bfloat16)

    def quantize(t, is_2d):
        return Float8BlockQuantizer(
            fp8_dtype=tex.DType.kFloat8E4M3,
            rowwise=True,
            columnwise=True,
            block_scaling_dim=2 if is_2d else 1,
        )(t)

    A_q, B_q = quantize(A_ref, a_2d), quantize(B_ref, b_2d)
    with pytest.raises(FlyDSLUnsupportedError):
        te_generic_gemm_flydsl(A_q, True, B_q, False, None, None, tex.DType.kBFloat16)


# --- Approach 2: FlyDSL vs native C++ ``generic_gemm`` reference --------------


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_cpp_regular(M, K, N, layout, dtype):
    """Test regular FlyDSL GEMM against the native C++ backend."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    flydsl_out = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=True)
    cpp_out = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=False)

    assert_gemm_close(flydsl_out, cpp_out, atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_cpp_fp8(M, K, N, layout, fp8_format):
    """Test same-format and mixed-format FP8 against native C++."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, _, _ = create_fp8_tensors(M, K, N, layout, fp8_dtype_a, fp8_dtype_b)

    flydsl_out = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True)
    cpp_out = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=False)

    assert_gemm_close(flydsl_out, cpp_out, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_cpp_mxfp8(M, K, N, layout, fp8_format):
    """Test same-format and mixed-format MXFP8 against native C++."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, _, _ = create_mxfp8_tensors(M, K, N, layout, fp8_dtype_a, fp8_dtype_b)

    flydsl_out = flydsl_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    cpp_out = flydsl_call_gemm(A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=False)

    assert_gemm_close(flydsl_out, cpp_out, atol=5e-3, rtol=1e-2)


# --- FlyDSL fused BIAS epilogue coverage --------------------------------------
#
# Every FlyDSL GEMM backend (regular fp32/fp16/bf16, tensor-wise FP8, MXFP8)
# adds bias along the output-feature (N) axis -- the last dim of the returned
# ``(M, N)`` tensor -- broadcast across the M/token rows. These guard the full
# public plumbing: general_gemm(bias=...) -> te_generic_gemm_flydsl ->
# _run_<backend> -> <backend>_matmul(epilogue="BIAS").
#
# Each backend has a vs-pytorch test (with a guard that bias actually changes
# the output, catching a silent decay to DEFAULT) and a vs-cpp cross-check.


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_pytorch_regular_bias(M, K, N, layout, dtype):
    """Regular fp32/fp16/bf16 GEMM with a fused BIAS epilogue vs PyTorch."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    expected_ab = compute_pytorch_reference(A.float(), B.float(), layout)
    out_features = expected_ab.shape[-1]
    bias = torch.randn(out_features, dtype=dtype, device="cuda")

    output, bias_grad = flydsl_call_gemm_with_bias(
        A, B, layout, out_dtype=dtype, bias=bias, use_flydsl=True
    )
    assert bias_grad is None

    no_bias_out = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_bias_out.float(), atol=1e-4
    ), "FlyDSL output matches the no-bias output; BIAS epilogue appears inactive."

    expected = expected_ab + bias.float()
    assert_gemm_close(output, expected, atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_cpp_regular_bias(M, K, N, layout, dtype):
    """Regular BIAS epilogue: FlyDSL must match the native C++ backend."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    out_features = compute_pytorch_reference(A.float(), B.float(), layout).shape[-1]
    bias = torch.randn(out_features, dtype=dtype, device="cuda")

    flydsl_out, _ = flydsl_call_gemm_with_bias(
        A, B, layout, out_dtype=dtype, bias=bias, use_flydsl=True
    )
    cpp_out, _ = flydsl_call_gemm_with_bias(
        A, B, layout, out_dtype=dtype, bias=bias, use_flydsl=False
    )

    assert_gemm_close(flydsl_out, cpp_out, atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_fp8_bias(M, K, N, layout, fp8_format):
    """Tensor-wise FP8 GEMM with a fused BIAS epilogue vs PyTorch."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    expected_ab = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)
    out_features = expected_ab.shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")

    output, bias_grad = flydsl_call_gemm_with_bias(
        A_fp8, B_fp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    assert bias_grad is None

    no_bias_out = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_bias_out.float(), atol=1e-4
    ), "FlyDSL FP8 output matches the no-bias output; BIAS epilogue appears inactive."

    expected = expected_ab + bias.float()
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_cpp_fp8_bias(M, K, N, layout, fp8_format):
    """Tensor-wise FP8 BIAS epilogue: FlyDSL must match the native C++ backend."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    out_features = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout).shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")

    flydsl_out, _ = flydsl_call_gemm_with_bias(
        A_fp8, B_fp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    cpp_out, _ = flydsl_call_gemm_with_bias(
        A_fp8, B_fp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=False
    )

    assert_gemm_close(flydsl_out, cpp_out, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_mxfp8_bias(M, K, N, layout, fp8_format):
    """MXFP8 forward GEMM with a fused BIAS epilogue vs a PyTorch reference."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    expected_ab = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)
    out_features = expected_ab.shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")

    output, bias_grad = flydsl_call_gemm_with_bias(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    assert bias_grad is None

    no_bias_out = flydsl_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    assert not torch.allclose(
        output.float(), no_bias_out.float(), atol=1e-4
    ), "FlyDSL MXFP8 output matches the no-bias output; the BIAS epilogue appears inactive."

    expected = expected_ab + bias.float()
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_cpp_mxfp8_bias(M, K, N, layout, fp8_format):
    """MXFP8 forward BIAS epilogue: FlyDSL must match the native C++ backend."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    out_features = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout).shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")

    flydsl_out, _ = flydsl_call_gemm_with_bias(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    cpp_out, _ = flydsl_call_gemm_with_bias(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=False
    )

    assert_gemm_close(flydsl_out, cpp_out, atol=5e-3, rtol=1e-2)


# --- FlyDSL fused GELU epilogue coverage --------------------------------------
#
# GELU_AUX applies tanh-approx GELU to the C output while saving the
# pre-activation (A@B, or A@B+bias for GELU_AUX_BIAS) to a second aux output
# for the backward pass. general_gemm returns the aux in the third tuple slot
# (gelu_input). Implemented across all FlyDSL backends (regular fp32/fp16/bf16,
# tensor-wise FP8, MXFP8). Each test checks output == gelu(pre_act) and
# aux == pre_act, with a guard that GELU actually changes the output.


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_pytorch_regular_gelu(M, K, N, layout, dtype):
    """Regular fp32/fp16/bf16 forward GELU_AUX vs PyTorch."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    pre_act = compute_pytorch_reference(A.float(), B.float(), layout)

    output, gelu_input = flydsl_call_gemm_with_gelu(A, B, layout, out_dtype=dtype, use_flydsl=True)
    assert gelu_input is not None, "GELU_AUX did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL output matches the no-GELU output; GELU epilogue appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=1e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N, dtype", FLYDSL_REGULAR_CASES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_vs_pytorch_regular_gelu_bias(M, K, N, layout, dtype):
    """Regular fp32/fp16/bf16 forward GELU_AUX_BIAS vs PyTorch: bias folded before GELU, aux saved."""
    torch.manual_seed(42)

    A_shape, B_shape = get_shapes(layout, M, K, N)
    A = torch.randn(A_shape, dtype=dtype, device="cuda") * 0.5
    B = torch.randn(B_shape, dtype=dtype, device="cuda") * 0.5

    ab = compute_pytorch_reference(A.float(), B.float(), layout)
    out_features = ab.shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    pre_act = ab + bias.float()

    output, gelu_input = flydsl_call_gemm_with_gelu(
        A, B, layout, out_dtype=dtype, bias=bias, use_flydsl=True
    )
    assert gelu_input is not None, "GELU_AUX_BIAS did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(A, B, layout, out_dtype=dtype, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL output matches the no-epilogue output; GELU_AUX_BIAS appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=1e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=1e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_fp8_gelu(M, K, N, layout, fp8_format):
    """Tensor-wise FP8 forward GELU_AUX vs PyTorch."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    pre_act = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    output, gelu_input = flydsl_call_gemm_with_gelu(
        A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    assert gelu_input is not None, "GELU_AUX did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL FP8 output matches the no-GELU output; GELU epilogue appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=5e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_fp8_gelu_bias(M, K, N, layout, fp8_format):
    """Tensor-wise FP8 forward GELU_AUX_BIAS vs PyTorch: bias folded before GELU, aux saved."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_fp8, B_fp8, A_deq, B_deq = create_fp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    ab = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)
    out_features = ab.shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    pre_act = ab + bias.float()

    output, gelu_input = flydsl_call_gemm_with_gelu(
        A_fp8, B_fp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    assert gelu_input is not None, "GELU_AUX_BIAS did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(A_fp8, B_fp8, layout, out_dtype=torch.float32, use_flydsl=True)
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL FP8 output matches the no-epilogue output; GELU_AUX_BIAS appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=5e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_mxfp8_gelu(M, K, N, layout, fp8_format):
    """MXFP8 forward GELU_AUX vs PyTorch: check both output and saved aux."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    pre_act = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)

    output, gelu_input = flydsl_call_gemm_with_gelu(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    assert gelu_input is not None, "GELU_AUX did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL MXFP8 output matches the no-GELU output; the GELU epilogue appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=5e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=5e-3, rtol=1e-2)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("M, K, N", FLYDSL_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_mxfp8_gelu_bias(M, K, N, layout, fp8_format):
    """MXFP8 forward GELU_AUX_BIAS vs PyTorch: bias folded before GELU, aux saved."""
    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format
    A_mxfp8, B_mxfp8, A_deq, B_deq = create_mxfp8_tensors(
        M, K, N, layout, fp8_dtype_a, fp8_dtype_b
    )

    ab = compute_pytorch_reference(A_deq.float(), B_deq.float(), layout)
    out_features = ab.shape[-1]
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    pre_act = ab + bias.float()

    output, gelu_input = flydsl_call_gemm_with_gelu(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, bias=bias, use_flydsl=True
    )
    assert gelu_input is not None, "GELU_AUX_BIAS did not return the pre-activation aux."

    no_gelu_out = flydsl_call_gemm(
        A_mxfp8, B_mxfp8, layout, out_dtype=torch.float32, use_flydsl=True
    )
    assert not torch.allclose(
        output.float(), no_gelu_out.float(), atol=1e-4
    ), "FlyDSL MXFP8 output matches the no-epilogue output; GELU_AUX_BIAS appears inactive."

    assert_gemm_close(gelu_input, pre_act, atol=5e-3, rtol=1e-2)
    assert_gemm_close(output, gelu_tanh_ref(pre_act), atol=5e-3, rtol=1e-2)


# --- FlyDSL batched multidimensional FP8 coverage -----------------------------


@requires_flydsl_backend
@pytest.mark.parametrize(
    "batch_size, M, K, N",
    [
        (2, 256, 512, 256),
        (4, 256, 512, 256),
    ],
)
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
def test_flydsl_vs_pytorch_fp8_multidim(batch_size, M, K, N, fp8_format):
    """Exercise flatten-leading-dim semantics for multidimensional FP8."""
    torch.manual_seed(42)

    fp8_dtype_a, fp8_dtype_b = fp8_format

    # TN layout: the wrapper flattens all leading dimensions into rows.
    A_f32 = torch.randn(batch_size, M, K, dtype=torch.float32, device="cuda") * 0.5
    B_f32 = torch.randn(batch_size, N, K, dtype=torch.float32, device="cuda") * 0.5

    A_fp8 = Float8Quantizer(
        scale=torch.full((1,), 1.0, dtype=torch.float32, device="cuda"),
        amax=torch.empty((1,), dtype=torch.float32, device="cuda"),
        fp8_dtype=fp8_dtype_a,
    )(A_f32)
    B_fp8 = Float8Quantizer(
        scale=torch.full((1,), 1.0, dtype=torch.float32, device="cuda"),
        amax=torch.empty((1,), dtype=torch.float32, device="cuda"),
        fp8_dtype=fp8_dtype_b,
    )(B_f32)

    output = flydsl_call_gemm(A_fp8, B_fp8, layout="TN", out_dtype=torch.float32, use_flydsl=True)

    # general_gemm keeps B's leading dims for a non-transposed B, so the output
    # is (batch, N, batch*M) while the flattened reference is (batch*N, batch*M).
    # The values are the same fully-flattened matmul; reshape to match rank.
    A_flat = A_fp8.dequantize().reshape(-1, K)
    B_flat = B_fp8.dequantize().reshape(-1, K)
    expected = torch.matmul(B_flat, A_flat.T).reshape(output.shape)

    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)
