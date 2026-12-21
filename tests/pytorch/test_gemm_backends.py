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
  ``test_flydsl_gfx1250_*`` tests run on gfx1250 instead (the only arch the FlyDSL
  MXFP4 path currently supports, and the gfx1250 MXFP8 path).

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
with FP32 / BF16 / FP16 output against a torch.matmul reference only. MXFP8 on
gfx1250 (E4M3, GEMM-swizzled scales) covers TN / NN / NT with M / N edges and FP32 /
BF16 / FP16 output against both references, every output tile shape with split-K and
the K stagger, the configurations it hands back to the C++ backend, and te.Linear
forward and backward. FlyDSL kernels require tile-aligned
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

# FlyDSL MXFP8 on gfx1250 shares that condition.
requires_flydsl_gfx1250_mxfp8_backend = pytest.mark.skipif(
    not _flydsl_mxfp4_available,
    reason="FlyDSL gfx1250 MXFP8 GEMM tests require a supported flydsl version on gfx1250",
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

# The gfx1250 MXFP8 kernel handles M / N edges and K tails (all multiples of 32).
FLYDSL_GFX1250_MXFP8_SHAPES = [
    (512, 512, 512),
    (768, 1024, 1280),  # 3 x 5 output tiles
    (7392, 512, 1024),  # output columns end mid-tile
    (544, 768, 800),  # both output dims end mid-tile
    (512, 1248, 768),  # K ends 224 into its last 256-K slice
    (544, 864, 800),  # K tail of 96 (one partial scale row), mid-tile M and N
    (256, 160, 512),  # K below one 256-K slice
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


def _record_flydsl_compiles(monkeypatch):
    """Empty launch_compiled's cache and the gfx950 fast-path plans (which hold their compiled
    launchers) and return the list of the launchers compiled from now on."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import gemm_common_utils, gemm_wrappers

    compiled, compile_ = [], gemm_common_utils.flyc.compile
    monkeypatch.setattr(gemm_common_utils, "_COMPILED_LAUNCHES", {})
    for plans in ("_FAST_PLANS_GFX950", "_FAST_FP8_PLANS_GFX950", "_FAST_HALF_PLANS_GFX950"):
        monkeypatch.setattr(gemm_wrappers, plans, {})
    monkeypatch.setattr(
        gemm_common_utils.flyc,
        "compile",
        lambda launcher, *args: compiled.append(launcher) or compile_(launcher, *args),
    )
    return compiled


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
def test_flydsl_compiles_once_per_variant(monkeypatch):
    """GEMMs of one kernel variant reuse one compiled launcher, whatever their shape: flydsl 0.5
    re-traces a launcher on every direct call."""
    compiled = _record_flydsl_compiles(monkeypatch)
    torch.manual_seed(42)
    for M, K, N in [(512, 512, 512), (1024, 512, 1024)]:  # same K: one variant
        A_shape, B_shape = get_shapes("TN", M, K, N)
        A = torch.randn(A_shape, dtype=torch.bfloat16, device="cuda") * 0.5
        B = torch.randn(B_shape, dtype=torch.bfloat16, device="cuda") * 0.5

        output = flydsl_call_gemm(A, B, "TN", out_dtype=torch.bfloat16, use_flydsl=True)
        expected = compute_pytorch_reference(A.float(), B.float(), "TN")

        assert_gemm_close(output, expected, atol=1e-3, rtol=1e-2)
    assert len(compiled) == 1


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


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("epilogue", ["plain", "out", "bias", "gelu", "gelu_bias"])
@pytest.mark.parametrize("swizzled", [False, True], ids=["compact", "gemm_flagged"])
@pytest.mark.parametrize("input_3d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize(
    "fp8_format", FLYDSL_FP8_FORMAT_COMBOS[:2], ids=FLYDSL_FP8_FORMAT_IDS[:2]
)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("workspace", ["te", "too_small"])
def test_flydsl_mxfp8_fast_path(
    layout, fp8_format, input_3d, swizzled, epilogue, workspace, monkeypatch
):
    """general_gemm runs the common gfx950 MXFP8 GEMMs (epilogues, a given output, 3-D inputs)
    through fast_gemm_gfx950, which gives what te_generic_gemm_flydsl gives, bit for bit, with
    the packed scales in TE's GEMM workspace or, if that's too small, in a new allocation."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    torch.manual_seed(42)
    M, K, N = 512, 640, 1024  # M != N, odd K128 tile count
    fp8_a, fp8_b = fp8_format
    A_f32, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)
    # gfx950 can't dequantize GEMM-flagged MXFP8, so take the output shape from the inputs.
    out_shape = compute_pytorch_reference(A_f32, B_f32, layout).shape
    if input_3d:
        B_f32 = B_f32.view(2, B_f32.shape[0] // 2, B_f32.shape[1])
    A = _mxfp8(A_f32, swizzled=swizzled, fp8_dtype=fp8_a)
    B = _mxfp8(B_f32, swizzled=swizzled, fp8_dtype=fp8_b)
    has_bias = epilogue in ("bias", "gelu_bias")
    gelu = epilogue in ("gelu", "gelu_bias")
    bias = (
        torch.randn(out_shape[-1], dtype=torch.bfloat16, device="cuda") if has_bias else None
    )

    def gemm():
        _set_backend(True, "FLYDSL")
        out = None
        if epilogue == "out":
            out = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
        (D, _, gelu_input, _), fell_back = _run_capturing_fallback(
            lambda: general_gemm(
                A=A,
                B=B,
                out_dtype=torch.bfloat16,
                layout=layout,
                out=out,
                bias=bias,
                gelu=gelu,
            )
        )
        _assert_flydsl_ran(True, fell_back)
        assert out is None or D is out
        return D, gelu_input

    gemm()  # imports the FlyDSL entry points
    fast_gfx1250, fast, generic, unsupported = gemm_module._flydsl_gemm_fns
    taken = []

    def spy(*args, **kwargs):
        if workspace == "too_small":
            args = (*args[:13], 0, *args[14:])  # workspaceSize
        result = fast(*args, **kwargs)
        taken.append(result is not None)
        return result

    monkeypatch.setattr(
        gemm_module, "_flydsl_gemm_fns", (fast_gfx1250, spy, generic, unsupported)
    )
    fast_out = gemm()
    assert taken == [True]
    monkeypatch.setattr(
        gemm_module,
        "_flydsl_gemm_fns",
        (fast_gfx1250, lambda *args, **kwargs: None, generic, unsupported),
    )
    general_out = gemm()
    for fast_t, general_t in zip(fast_out, general_out):
        assert (fast_t is None) == (general_t is None)
        if fast_t is not None:
            assert fast_t.shape == general_t.shape and fast_t.dtype == general_t.dtype
            assert torch.equal(fast_t, general_t)


@requires_flydsl_backend
@requires_mxfp8_support
@pytest.mark.parametrize("case", ["untileable", "wrong_out_dtype", "accumulate", "dgelu"])
def test_flydsl_mxfp8_fast_path_declines(case, monkeypatch):
    """fast_gemm_gfx950 leaves the MXFP8 calls it doesn't plan to te_generic_gemm_flydsl, which then
    runs, falls back from or rejects them as before, also once such a call has been seen."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    os.environ["NVTE_ROCM_ENABLE_MXFP8"] = "1"
    _set_backend(True, "FLYDSL")
    torch.manual_seed(42)
    M = 128 if case == "untileable" else 512  # M % 256 != 0: FlyDSL falls back
    A, B, _, _ = create_mxfp8_tensors(M, 512, 512, "TN")
    out = torch.zeros(M, 512, dtype=torch.float32, device="cuda")
    kwargs = {
        "untileable": {},
        "wrong_out_dtype": {"out": out},  # out is FP32, the call asks for BF16
        "accumulate": {"out": out, "accumulate": True},
        "dgelu": {"gelu": True, "grad": True},
    }[case]

    def gemm():
        try:
            general_gemm(A=A, B=B, out_dtype=torch.bfloat16, layout="TN", **kwargs)
        except Exception:  # pylint: disable=broad-except
            pass  # the generic path's outcome (fall back or raise) is not what's tested here

    gemm()  # imports the FlyDSL entry points
    fast_gfx1250, fast, generic, unsupported = gemm_module._flydsl_gemm_fns
    taken, generic_calls = [], []

    def spy(*args, **kw):
        result = fast(*args, **kw)
        taken.append(result is not None)
        return result

    def generic_spy(*args, **kw):
        generic_calls.append(True)
        return generic(*args, **kw)

    monkeypatch.setattr(
        gemm_module, "_flydsl_gemm_fns", (fast_gfx1250, spy, generic_spy, unsupported)
    )
    for _ in range(2):  # the second call hits the cached "not planned" entry
        gemm()
    assert taken == [False, False]
    assert generic_calls == [True, True]


def _fp8(t, fp8_dtype, scale):
    return Float8Quantizer(
        scale=torch.full([1], scale, dtype=torch.float32, device="cuda"),
        amax=torch.empty([1], dtype=torch.float32, device="cuda"),
        fp8_dtype=fp8_dtype,
    )(t)


def _spy_fast_gemm(gemm_module, monkeypatch, fast_fn=None):
    """Route general_gemm's gfx950 fast path through a spy; returns (taken, generic_calls)."""
    fast_gfx1250, fast, generic, unsupported = gemm_module._flydsl_gemm_fns
    taken, generic_calls = [], []

    def spy(*args, **kwargs):
        result = (fast_fn or fast)(*args, **kwargs)
        taken.append(result is not None)
        return result

    def generic_spy(*args, **kwargs):
        generic_calls.append(True)
        return generic(*args, **kwargs)

    monkeypatch.setattr(
        gemm_module, "_flydsl_gemm_fns", (fast_gfx1250, spy, generic_spy, unsupported)
    )
    return taken, generic_calls


@requires_flydsl_backend
@pytest.mark.parametrize("epilogue", ["plain", "out", "bias", "gelu", "gelu_bias"])
@pytest.mark.parametrize("input_3d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("fp8_format", FLYDSL_FP8_FORMAT_COMBOS, ids=FLYDSL_FP8_FORMAT_IDS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_fp8_fast_path(layout, fp8_format, input_3d, epilogue, monkeypatch):
    """general_gemm runs the common gfx950 tensor-wise FP8 GEMMs (epilogues, a given output, 3-D
    inputs, non-unit scales) through fast_gemm_gfx950, which gives what te_generic_gemm_flydsl
    gives, bit for bit."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    torch.manual_seed(42)
    M, K, N = 512, 640, 1024  # M != N, odd K128 tile count
    A_f32, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)
    out_shape = compute_pytorch_reference(A_f32, B_f32, layout).shape
    if input_3d:
        B_f32 = B_f32.view(2, B_f32.shape[0] // 2, B_f32.shape[1])
    A = _fp8(A_f32, fp8_format[0], 2.0)
    B = _fp8(B_f32, fp8_format[1], 0.5)
    bias = (
        torch.randn(out_shape[-1], dtype=torch.bfloat16, device="cuda")
        if epilogue in ("bias", "gelu_bias")
        else None
    )
    gelu = epilogue in ("gelu", "gelu_bias")

    def gemm():
        _set_backend(True, "FLYDSL")
        out = None
        if epilogue == "out":
            out = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
        (D, _, gelu_input, _), fell_back = _run_capturing_fallback(
            lambda: general_gemm(
                A=A, B=B, out_dtype=torch.bfloat16, layout=layout, out=out, bias=bias, gelu=gelu
            )
        )
        _assert_flydsl_ran(True, fell_back)
        assert out is None or D is out
        return D, gelu_input

    gemm()  # imports the FlyDSL entry points
    taken, _ = _spy_fast_gemm(gemm_module, monkeypatch)
    fast_out = gemm()
    assert taken == [True]
    monkeypatch.undo()
    _spy_fast_gemm(gemm_module, monkeypatch, fast_fn=lambda *args, **kwargs: None)
    general_out = gemm()
    for fast_t, general_t in zip(fast_out, general_out):
        assert (fast_t is None) == (general_t is None)
        if fast_t is not None:
            assert fast_t.shape == general_t.shape and fast_t.dtype == general_t.dtype
            assert torch.equal(fast_t, general_t)


@requires_flydsl_backend
@pytest.mark.parametrize("case", ["untileable", "accumulate", "dgelu", "no_transpose"])
def test_flydsl_fp8_fast_path_declines(case, monkeypatch):
    """fast_gemm_gfx950 leaves the FP8 calls it doesn't plan to te_generic_gemm_flydsl, which
    then runs, falls back from or rejects them as before, also once such a call has been seen."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    _set_backend(True, "FLYDSL")
    torch.manual_seed(42)
    M = 128 if case == "untileable" else 512  # M % 256 != 0: FlyDSL falls back
    layout = "NT" if case == "no_transpose" else "TN"
    A_f32, B_f32 = create_regular_tensors(M, 512, 512, layout, dtype=torch.float32)
    A, B = _fp8(A_f32, E4M3, 1.0), _fp8(B_f32, E4M3, 1.0)
    if case == "no_transpose":
        A._transpose_invalid = True
    out = torch.zeros(M, 512, dtype=torch.bfloat16, device="cuda")
    kwargs = {
        "untileable": {},
        "accumulate": {"out": out, "accumulate": True},
        "dgelu": {"gelu": True, "grad": True},
        "no_transpose": {},
    }[case]

    def gemm():
        try:
            general_gemm(A=A, B=B, out_dtype=torch.bfloat16, layout=layout, **kwargs)
        except Exception:  # pylint: disable=broad-except
            pass  # the generic path's outcome (fall back or raise) is not what's tested here

    gemm()  # imports the FlyDSL entry points
    taken, generic_calls = _spy_fast_gemm(gemm_module, monkeypatch)
    for _ in range(2):  # the second call hits the cached "not planned" entry, if any
        gemm()
    assert taken == [False, False]
    assert generic_calls == [True, True]


@requires_flydsl_backend
@pytest.mark.parametrize("epilogue", ["plain", "out", "bias", "gelu", "gelu_bias"])
@pytest.mark.parametrize("input_3d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_half_fast_path(layout, dtype, input_3d, epilogue, monkeypatch):
    """general_gemm runs the common gfx950 BF16 / FP16 GEMMs (epilogues, a given output, 3-D
    inputs) through fast_gemm_gfx950, which gives what te_generic_gemm_flydsl gives, bit for
    bit."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    torch.manual_seed(42)
    M, K, N = 512, 640, 1024  # M != N, odd K64 tile count
    A, B = create_regular_tensors(M, K, N, layout, dtype=dtype)
    out_shape = compute_pytorch_reference(A.float(), B.float(), layout).shape
    if input_3d:
        B = B.view(2, B.shape[0] // 2, B.shape[1])
        out_shape = (2, out_shape[0] // 2, out_shape[1]) if layout[1] == "N" else out_shape
    bias = (
        torch.randn(out_shape[-1], dtype=dtype, device="cuda")
        if epilogue in ("bias", "gelu_bias")
        else None
    )
    gelu = epilogue in ("gelu", "gelu_bias")

    def gemm():
        _set_backend(True, "FLYDSL")
        out = None
        if epilogue == "out":
            out = torch.empty(out_shape, dtype=dtype, device="cuda")
        (D, _, gelu_input, _), fell_back = _run_capturing_fallback(
            lambda: general_gemm(
                A=A, B=B, out_dtype=dtype, layout=layout, out=out, bias=bias, gelu=gelu
            )
        )
        _assert_flydsl_ran(True, fell_back)
        assert out is None or D is out
        return D, gelu_input

    gemm()  # imports the FlyDSL entry points
    taken, _ = _spy_fast_gemm(gemm_module, monkeypatch)
    fast_out = gemm()
    assert taken == [True]
    monkeypatch.undo()
    _spy_fast_gemm(gemm_module, monkeypatch, fast_fn=lambda *args, **kwargs: None)
    general_out = gemm()
    for fast_t, general_t in zip(fast_out, general_out):
        assert (fast_t is None) == (general_t is None)
        if fast_t is not None:
            assert fast_t.shape == general_t.shape and fast_t.dtype == general_t.dtype
            assert torch.equal(fast_t, general_t)


@requires_flydsl_backend
@pytest.mark.parametrize(
    "case", ["untileable", "accumulate", "dgelu", "out_shape", "non_contiguous"]
)
def test_flydsl_half_fast_path_declines(case, monkeypatch):
    """fast_gemm_gfx950 leaves the BF16 calls it doesn't plan or can't run as planned to
    te_generic_gemm_flydsl, which then runs, falls back from or rejects them as before."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    _set_backend(True, "FLYDSL")
    torch.manual_seed(42)
    M = 128 if case == "untileable" else 512  # M % 256 != 0: FlyDSL falls back
    A, B = create_regular_tensors(M, 512, 512, "TN", dtype=torch.bfloat16)
    if case == "non_contiguous":
        B = torch.randn(512, M, dtype=torch.bfloat16, device="cuda").t()
    out = torch.zeros(M, 512, dtype=torch.bfloat16, device="cuda")
    kwargs = {
        "untileable": {},
        "accumulate": {"out": out, "accumulate": True},
        "dgelu": {"gelu": True, "grad": True},
        "out_shape": {"out": out.view(2 * M, 256)},  # right size, wrong shape
        "non_contiguous": {},
    }[case]

    def gemm():
        try:
            general_gemm(A=A, B=B, out_dtype=torch.bfloat16, layout="TN", **kwargs)
        except Exception:  # pylint: disable=broad-except
            pass  # the generic path's outcome (fall back or raise) is not what's tested here

    gemm()  # imports the FlyDSL entry points
    taken, generic_calls = _spy_fast_gemm(gemm_module, monkeypatch)
    for _ in range(2):  # the second call hits the cached plan or "not planned" entry
        gemm()
    assert taken == [False, False]
    assert generic_calls == [True, True]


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


@requires_flydsl_mxfp4_backend
def test_flydsl_mxfp4_compiles_once_per_variant(monkeypatch):
    """MXFP4 GEMMs with the same K remainder and output dtype reuse one compiled launcher,
    whatever their shape: flydsl 0.5 re-traces a launcher on every direct call (~0.4 s)."""
    compiled = _record_flydsl_compiles(monkeypatch)
    torch.manual_seed(42)
    for M, K, N in [(512, 512, 512), (512, 512, 1024)]:  # same K: one variant
        A_mxfp4, B_mxfp4, A_deq, B_deq = create_mxfp4_tensors(M, K, N, "TN")

        output = flydsl_call_gemm(A_mxfp4, B_mxfp4, "TN", out_dtype=torch.bfloat16, use_flydsl=True)
        expected = compute_pytorch_reference(A_deq, B_deq, "TN")

        assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)
    assert len(compiled) == 1


# --- FlyDSL MXFP8 on gfx1250 --------------------------------------------------
#
# The gfx1250 kernel reads TE's MXFP8 storage as is (rowwise data K-contiguous, columnwise data
# MN-contiguous) with GEMM-swizzled scales. References dequantize each operand in the orientation
# the GEMM reads: columnwise for A when transa is False and for B when transb is True.


E4M3, E5M2 = tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2


def _mxfp8(t, *, swizzled, fp8_dtype=E4M3, rowwise=True, columnwise=True):
    quantizer = MXFP8Quantizer(fp8_dtype=fp8_dtype, rowwise=rowwise, columnwise=columnwise)
    quantizer.optimize_for_gemm = swizzled
    return quantizer(t)


def create_gfx1250_mxfp8_tensors(M, K, N, layout, fp8_dtypes=(E4M3, E4M3)):
    """GEMM-swizzled MXFP8 inputs (A and B in fp8_dtypes) plus FP32 references of the operand
    orientations used."""
    A_f32, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)
    A_col, B_col = layout[0] == "N", layout[1] == "T"
    a_fmt, b_fmt = fp8_dtypes
    A_ref = _mxfp8(A_f32, swizzled=False, fp8_dtype=a_fmt, rowwise=not A_col, columnwise=A_col)
    B_ref = _mxfp8(B_f32, swizzled=False, fp8_dtype=b_fmt, rowwise=not B_col, columnwise=B_col)
    return (
        _mxfp8(A_f32, swizzled=True, fp8_dtype=a_fmt),
        _mxfp8(B_f32, swizzled=True, fp8_dtype=b_fmt),
        A_ref.dequantize(dtype=torch.float32),
        B_ref.dequantize(dtype=torch.float32),
    )


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_GFX1250_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "out_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"]
)
def test_flydsl_gfx1250_vs_pytorch_mxfp8(M, K, N, layout, out_dtype):
    """Test gfx1250 MXFP8 FlyDSL GEMMs against an FP32 PyTorch reference."""
    torch.manual_seed(42)
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(M, K, N, layout)
    output = flydsl_call_gemm(A, B, layout, out_dtype=out_dtype, use_flydsl=True)
    expected = compute_pytorch_reference(A_ref, B_ref, layout)
    assert output.dtype == out_dtype
    # The FP8 WMMA's internal sums are not exact FP32 (HipKittens matches FlyDSL bit for bit), so
    # FP32 output uses the MXFP8 tolerance of test_flydsl_vs_pytorch_mxfp8.
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("M, K, N", FLYDSL_GFX1250_MXFP8_SHAPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_vs_cpp_mxfp8(M, K, N, layout):
    """Test gfx1250 MXFP8 FlyDSL GEMMs against native C++ (HipKittens)."""
    torch.manual_seed(42)
    A, B, _, _ = create_gfx1250_mxfp8_tensors(M, K, N, layout)
    flydsl_out = flydsl_call_gemm(A, B, layout, out_dtype=torch.float32, use_flydsl=True)
    cpp_out = flydsl_call_gemm(A, B, layout, out_dtype=torch.float32, use_flydsl=False)
    assert_gemm_close(flydsl_out, cpp_out, atol=1e-3, rtol=1e-4)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize(
    "tiles, splits, out_dtype",
    [
        ((128, 128), 1, torch.float32),
        ((256, 128), 1, torch.float32),
        ((128, 256), 1, torch.float32),
        ((256, 256), 1, torch.float32),
        ((256, 128), 2, torch.float32),
        ((128, 128), 3, torch.bfloat16),
        ((256, 256), 3, torch.float16),
    ],
    ids=lambda v: str(v).replace("torch.", "").replace(", ", "x"),
)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_mxfp8_tiles_splits(tiles, splits, out_dtype, layout, monkeypatch):
    """Each output tile shape and split-K (uneven K splits, reduced into each output dtype)
    matches the FP32 reference, with both output dims ending mid-tile, a K tail (1184 = 4 * 256 +
    160) and the K stagger forced on (step 1, so the workgroup rows take every rotation)."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import mxfp8_gemm_gfx1250

    monkeypatch.setattr(
        mxfp8_gemm_gfx1250, "plan_gemm", lambda m, n, k, num_cus, max_splits: (*tiles, splits)
    )
    monkeypatch.setattr(mxfp8_gemm_gfx1250, "_stagger_step", lambda workgroups, num_cus: 1)
    torch.manual_seed(42)
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(544, 1184, 800, layout)
    output = flydsl_call_gemm(A, B, layout, out_dtype=out_dtype, use_flydsl=True)
    expected = compute_pytorch_reference(A_ref, B_ref, layout)
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("fp8_dtypes", [(E4M3, E5M2), (E5M2, E4M3), (E5M2, E5M2)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_mxfp8_formats(fp8_dtypes, layout):
    """E5M2 operands, alone or with E4M3, against the FP32 reference and native C++ (HipKittens)."""
    torch.manual_seed(42)
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(544, 1280, 800, layout, fp8_dtypes)
    output = flydsl_call_gemm(A, B, layout, out_dtype=torch.float32, use_flydsl=True)
    expected = compute_pytorch_reference(A_ref, B_ref, layout)
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)
    cpp_out = flydsl_call_gemm(A, B, layout, out_dtype=torch.float32, use_flydsl=False)
    assert_gemm_close(output, cpp_out, atol=1e-3, rtol=1e-4)


# Epilogues: (alpha, beta, bias dtype, GELU); beta != 0 accumulates into the given output.
GFX1250_EPILOGUES = {
    "accumulate": (1.0, 1.0, None, False),
    "alpha_beta": (0.5, -0.25, None, False),
    "bias_bf16": (1.0, 0.0, torch.bfloat16, False),
    "bias_fp32_accumulate": (1.0, 1.0, torch.float32, False),
    "gelu": (1.0, 0.0, None, True),
    "gelu_bias_alpha": (0.5, 0.0, torch.bfloat16, True),
}


def _gfx1250_epilogue_gemm(A, B, layout, out_dtype, epilogue, d_init, bias, use_flydsl):
    """general_gemm with one of GFX1250_EPILOGUES; returns (output, gelu_input)."""
    alpha, beta, _, gelu = GFX1250_EPILOGUES[epilogue]
    _set_backend(use_flydsl, "FLYDSL")
    (output, bias_grad, gelu_input, _), fell_back = _run_capturing_fallback(
        lambda: general_gemm(
            A=A,
            B=B,
            out_dtype=out_dtype,
            layout=layout,
            out=d_init.clone() if beta else None,
            alpha=alpha,
            beta=beta if beta else None,
            accumulate=beta != 0,
            bias=bias,
            gelu=gelu,
        )
    )
    _assert_flydsl_ran(use_flydsl, fell_back)
    assert bias_grad is None
    assert (gelu_input is not None) == gelu
    return output, gelu_input


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("epilogue", list(GFX1250_EPILOGUES))
@pytest.mark.parametrize("splits", [None, 3], ids=["auto", "split3"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_mxfp8_epilogue(epilogue, splits, out_dtype, layout, monkeypatch):
    """D = gelu?(alpha * A B + beta * D + bias) against the FP32 reference: accumulation, also
    through the split-K reduction, alpha, BF16 and FP32 bias, and GELU with its saved input."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import mxfp8_gemm_gfx1250

    alpha, beta, bias_dtype, gelu = GFX1250_EPILOGUES[epilogue]
    if splits is not None:
        if bias_dtype is not None or gelu:
            pytest.skip("bias and GELU run without split-K")
        monkeypatch.setattr(
            mxfp8_gemm_gfx1250, "plan_gemm", lambda m, n, k, num_cus, max_splits: (128, 128, splits)
        )
    torch.manual_seed(42)
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(544, 1280, 800, layout)
    expected = alpha * compute_pytorch_reference(A_ref, B_ref, layout)
    d_init = torch.randn(expected.shape, dtype=out_dtype, device="cuda")
    bias = None
    if bias_dtype is not None:
        bias = torch.randn(expected.shape[-1], dtype=bias_dtype, device="cuda")
        expected = expected + bias.float()
    if beta:
        expected = expected + beta * d_init.float()
    output, gelu_input = _gfx1250_epilogue_gemm(
        A, B, layout, out_dtype, epilogue, d_init, bias, use_flydsl=True
    )
    assert output.dtype == out_dtype
    if gelu:
        # Like TE's C++ GEMM, the GELU input comes in the bias dtype (BF16 without bias).
        assert gelu_input.dtype == (bias_dtype or torch.bfloat16)
        assert_gemm_close(gelu_input, expected, atol=5e-3, rtol=1e-2)
        expected = gelu_tanh_ref(expected)
    assert_gemm_close(output, expected, atol=5e-3, rtol=1e-2)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("epilogue", list(GFX1250_EPILOGUES))
def test_flydsl_gfx1250_vs_cpp_mxfp8_epilogue(epilogue):
    """TN epilogues (the layout HipKittens' GELU epilogues take) match native C++."""
    torch.manual_seed(42)
    _, _, bias_dtype, gelu = GFX1250_EPILOGUES[epilogue]
    # HipKittens' bias epilogue takes the output dtype (or BF16 with FP32 output).
    out_dtype = torch.float32 if bias_dtype == torch.float32 else torch.bfloat16
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(544, 1280, 800, "TN")
    shape = compute_pytorch_reference(A_ref, B_ref, "TN").shape
    d_init = torch.randn(shape, dtype=out_dtype, device="cuda")
    bias = None
    if bias_dtype is not None:
        bias = torch.randn(shape[-1], dtype=bias_dtype, device="cuda")
    results = [
        _gfx1250_epilogue_gemm(A, B, "TN", out_dtype, epilogue, d_init, bias, use_flydsl)
        for use_flydsl in (True, False)
    ]
    assert_gemm_close(results[0][0], results[1][0], atol=5e-3, rtol=1e-2)
    if gelu:
        assert results[0][1].dtype == results[1][1].dtype
        assert_gemm_close(results[0][1], results[1][1], atol=5e-3, rtol=1e-2)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("epilogue", ["plain", *GFX1250_EPILOGUES])
@pytest.mark.parametrize("M, K, N", [(544, 1184, 800), (256, 8192, 256)], ids=["edges", "split_k"])
@pytest.mark.parametrize("input_3d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_mxfp8_fast_path(layout, input_3d, M, K, N, epilogue, monkeypatch):
    """general_gemm runs the common gfx1250 MXFP8 GEMMs (epilogues, the planner's split-K, 3-D
    inputs) through fast_mxfp8_gfx1250, which gives what te_generic_gemm_flydsl gives, bit for
    bit."""
    from transformer_engine.pytorch.cpp_extensions import gemm as gemm_module

    alpha, beta, bias_dtype, gelu = {"plain": (1.0, 0.0, None, False), **GFX1250_EPILOGUES}[
        epilogue
    ]
    torch.manual_seed(42)
    A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(M, K, N, layout)
    if input_3d:
        _, B_f32 = create_regular_tensors(M, K, N, layout, dtype=torch.float32)
        B = _mxfp8(B_f32.view(2, B_f32.shape[0] // 2, B_f32.shape[1]), swizzled=True)
    shape = compute_pytorch_reference(A_ref, B_ref, layout).shape
    d_init = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    bias = None if bias_dtype is None else torch.randn(shape[-1], dtype=bias_dtype, device="cuda")

    def gemm():
        _set_backend(True, "FLYDSL")
        (out, _, gelu_input, _), fell_back = _run_capturing_fallback(
            lambda: general_gemm(
                A=A,
                B=B,
                out_dtype=torch.bfloat16,
                layout=layout,
                out=d_init.clone() if beta else None,
                alpha=alpha,
                beta=beta if beta else None,
                accumulate=beta != 0,
                bias=bias,
                gelu=gelu,
            )
        )
        _assert_flydsl_ran(True, fell_back)
        return out, gelu_input

    gemm()  # imports the FlyDSL entry points
    fast, fast_gfx950, generic, unsupported = gemm_module._flydsl_gemm_fns
    taken = []

    def spy(*args, **kwargs):
        result = fast(*args, **kwargs)
        taken.append(result is not None)
        return result

    monkeypatch.setattr(
        gemm_module, "_flydsl_gemm_fns", (spy, fast_gfx950, generic, unsupported)
    )
    fast_out = gemm()
    assert taken == [True]
    monkeypatch.setattr(
        gemm_module,
        "_flydsl_gemm_fns",
        (lambda *args, **kwargs: None, fast_gfx950, generic, unsupported),
    )
    general_out = gemm()
    for fast_t, general_t in zip(fast_out, general_out):
        assert (fast_t is None) == (general_t is None)
        if fast_t is not None:
            assert fast_t.shape == general_t.shape and fast_t.dtype == general_t.dtype
            assert torch.equal(fast_t, general_t)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("layout", LAYOUTS)
def test_flydsl_gfx1250_mxfp8_compact_scales(layout):
    """Operands with compact scales (e.g. primary FP8 weights, which are not pre-swizzled) get
    swizzled scales for each GEMM, as in TE's C++ GEMM: results match those of GEMM-swizzled
    operands bit for bit, and the operands keep their compact scales."""
    torch.manual_seed(42)
    A_f32, B_f32 = create_regular_tensors(544, 864, 800, layout, dtype=torch.float32)
    A, B = _mxfp8(A_f32, swizzled=False), _mxfp8(B_f32, swizzled=False)
    scales = [(t._rowwise_scale_inv.clone(), t._columnwise_scale_inv.clone()) for t in (A, B)]
    A_swz, B_swz = _mxfp8(A_f32, swizzled=True), _mxfp8(B_f32, swizzled=True)
    expected = flydsl_call_gemm(A_swz, B_swz, layout, out_dtype=torch.float32)
    for operands in ((A, B_swz), (A_swz, B), (A, B)):
        assert torch.equal(flydsl_call_gemm(*operands, layout, out_dtype=torch.float32), expected)
    for t, (rowwise, columnwise) in zip((A, B), scales):
        assert not t._with_gemm_swizzled_scales
        assert torch.equal(t._rowwise_scale_inv, rowwise)
        assert torch.equal(t._columnwise_scale_inv, columnwise)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize(
    "config",
    ["bias_grad", "gelu_grad", "gelu_accumulate", "quantizer"],
)
def test_flydsl_gfx1250_mxfp8_unsupported_raises(config):
    """gfx1250 MXFP8 configs the kernel does not serve raise FlyDSLUnsupportedError (fallback)."""
    from transformer_engine.pytorch.flydsl_kernels.gemm import (
        FlyDSLUnsupportedError,
        te_generic_gemm_flydsl,
    )

    torch.manual_seed(42)
    M, K, N = 512, 512, 512
    A_f32, B_f32 = create_regular_tensors(M, K, N, "TN", dtype=torch.float32)
    A, B = _mxfp8(A_f32, swizzled=True), _mxfp8(B_f32, swizzled=True)
    D, quantizer, kwargs = None, None, {}
    if config == "bias_grad":
        kwargs = dict(bias=torch.randn(N, device="cuda", dtype=torch.bfloat16), grad=True)
    elif config == "gelu_grad":
        kwargs = dict(gelu=True, grad=True)
    elif config == "gelu_accumulate":
        D = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
        kwargs = dict(gelu=True, accumulate=True, beta=1.0, bias_type=tex.DType.kBFloat16)
    elif config == "quantizer":
        quantizer = MXFP8Quantizer(fp8_dtype=E4M3, rowwise=True, columnwise=True)
    with pytest.raises(FlyDSLUnsupportedError):
        te_generic_gemm_flydsl(A, True, B, False, D, quantizer, tex.DType.kBFloat16, **kwargs)


# Tensors above 4 GiB: operand offsets of late slot fills and output offsets need 64-bit math.
# Each case peaks at 16 GiB of GPU memory.
GFX1250_LARGE_FREE_BYTES = 24 << 30
GFX1250_LARGE_CASES = [
    "colwise_A_NN",
    "colwise_B_NT",
    "rowwise_A_TN",
    "output_gelu_bias",
    "output_accumulate",
]


def _pm1(*shape):
    """Random +-1 (BF16): MXFP8 holds +-1 exactly, so GEMMs of them are exact integer sums."""
    return torch.empty(shape, dtype=torch.bfloat16, device="cuda").bernoulli_().mul_(2).sub_(1)


@requires_flydsl_gfx1250_mxfp8_backend
@pytest.mark.parametrize("case", GFX1250_LARGE_CASES)
def test_flydsl_gfx1250_mxfp8_large_tensors(case):
    """4.5 GiB operands (MN- or K-contiguous), outputs and GELU inputs match exact references.
    Operands are +-1, so results are exact integers; a large operand is the outer product of two
    sign vectors, which makes the expected output an outer product as well."""
    if torch.cuda.mem_get_info()[0] < GFX1250_LARGE_FREE_BYTES:
        pytest.skip(f"needs {GFX1250_LARGE_FREE_BYTES >> 30} GiB of free GPU memory")
    torch.manual_seed(42)
    k_big, mn_big = 65536, 73728  # 4.5 GiB of FP8
    if case == "colwise_A_NN":  # A (K, M), read columnwise: MN-contiguous kernel operand b
        s, t, B_ref = _pm1(k_big), _pm1(mn_big), _pm1(32, k_big)
        A = _mxfp8(torch.outer(s, t), swizzled=True, rowwise=False, columnwise=True)
        B = _mxfp8(B_ref, swizzled=True, rowwise=True, columnwise=False)
        output = flydsl_call_gemm(A, B, "NN", out_dtype=torch.float32)
        assert torch.equal(output, torch.outer(B_ref.float() @ s.float(), t.float()))
        return
    if case == "colwise_B_NT":  # B (K, N), read columnwise: MN-contiguous kernel operand a
        s, u, A_ref = _pm1(k_big), _pm1(mn_big), _pm1(k_big, 32)
        A = _mxfp8(A_ref, swizzled=True, rowwise=False, columnwise=True)
        B = _mxfp8(torch.outer(s, u), swizzled=True, rowwise=False, columnwise=True)
        output = flydsl_call_gemm(A, B, "NT", out_dtype=torch.float32)
        assert torch.equal(output, torch.outer(u.float(), s.float() @ A_ref.float()))
        return
    if case == "rowwise_A_TN":  # A (M, K), read rowwise: K-contiguous kernel operand b
        s, t, B_ref = _pm1(k_big), _pm1(mn_big), _pm1(32, k_big)
        A = _mxfp8(torch.outer(t, s), swizzled=True, rowwise=True, columnwise=False)
        B = _mxfp8(B_ref, swizzled=True, rowwise=True, columnwise=False)
        output = flydsl_call_gemm(A, B, "TN", out_dtype=torch.float32)
        assert torch.equal(output, torch.outer(B_ref.float() @ s.float(), t.float()))
        return
    # TN with a BF16 output (and GELU input) of N x M = 65536 x 36864: 4.5 GiB each.
    rows, cols = 65536, 36864
    A_ref, B_ref = _pm1(cols, 32), _pm1(rows, 32)
    A = _mxfp8(A_ref, swizzled=True, rowwise=True, columnwise=False)
    B = _mxfp8(B_ref, swizzled=True, rowwise=True, columnwise=False)
    if case == "output_gelu_bias":
        bias = _pm1(cols)
        output, gelu_input = flydsl_call_gemm_with_gelu(A, B, "TN", torch.bfloat16, bias=bias)
    else:
        d_init = _pm1(rows, cols)
        output, _ = _gfx1250_epilogue_gemm(
            A, B, "TN", torch.bfloat16, "accumulate", d_init, None, use_flydsl=True
        )
    block = 8192  # rows compared at once, bounding the FP32 temporaries
    for r in range(0, rows, block):
        expected = B_ref[r : r + block].float() @ A_ref.float().T
        if case == "output_gelu_bias":
            expected += bias.float()
            assert torch.equal(gelu_input[r : r + block].float(), expected)
            expected = gelu_tanh_ref(expected)
            assert_gemm_close(output[r : r + block], expected, atol=5e-3, rtol=1e-2)
        else:
            expected += d_init[r : r + block].float()
            assert torch.equal(output[r : r + block].float(), expected)


# --- CU reservation (NVTE_EXT_MARGIN_SM) ---------------------------------------


def _gpu_time_ms(fn, reps=10):
    """GPU time of one fn() call in ms: the launches queue up behind a GPU busy-wait, so the timed
    window holds no host launch overhead."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(20_000_000)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


@pytest.mark.parametrize("kind", ["bf16", "mxfp8"])
def test_flydsl_cu_reservation(kind, monkeypatch):
    """NVTE_EXT_MARGIN_SM confines FlyDSL GEMMs to the CUs it leaves, as it does the C++ GEMMs: on
    5% of the CUs, a GEMM runs over 5x slower than on all of them and matches the reference."""
    if not (_flydsl_available if kind == "bf16" else _flydsl_mxfp4_available):
        pytest.skip(f"FlyDSL {kind} GEMMs run on {'gfx950' if kind == 'bf16' else 'gfx1250'}")
    torch.manual_seed(42)
    M, K, N = 4096, 2048, 4096
    if kind == "bf16":
        A, B = create_regular_tensors(M, K, N, "TN", dtype=torch.bfloat16)
        A_ref, B_ref, tols = A.float(), B.float(), dict(atol=1e-3, rtol=1e-2)
    else:
        A, B, A_ref, B_ref = create_gfx1250_mxfp8_tensors(M, K, N, "TN")
        tols = dict(atol=5e-3, rtol=1e-2)

    def gemm():
        return flydsl_call_gemm(A, B, "TN", out_dtype=torch.float32)

    cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    margin = str(cus - cus * 5 // 100)
    monkeypatch.setenv("NVTE_EXT_MARGIN_SM", margin)
    assert_gemm_close(gemm(), compute_pytorch_reference(A_ref, B_ref, "TN"), **tols)
    # Full and reserved samples alternate, so a clock change moves both; anything else running
    # only adds time, so the fastest sample of each is compared.
    full, reserved = [], []
    for _ in range(5):
        monkeypatch.delenv("NVTE_EXT_MARGIN_SM")
        full.append(_gpu_time_ms(gemm))
        monkeypatch.setenv("NVTE_EXT_MARGIN_SM", margin)
        reserved.append(_gpu_time_ms(gemm))
    assert min(reserved) > 5 * min(full), f"{min(reserved)} ms reserved vs {min(full)} ms full"


@requires_flydsl_gfx1250_mxfp8_backend
def test_flydsl_cu_reservation_graph_capture(monkeypatch):
    """Under NVTE_EXT_MARGIN_SM, a CUDA graph captures FlyDSL GEMMs on the capturing stream (graph
    replay does not use a stream's queue, which holds the CU mask), and they replay correctly."""
    torch.manual_seed(42)
    A, B, _, _ = create_gfx1250_mxfp8_tensors(512, 1024, 768, "TN")
    eager = flydsl_call_gemm(A, B, "TN", out_dtype=torch.float32)
    monkeypatch.setenv("NVTE_EXT_MARGIN_SM", "16")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flydsl_call_gemm(A, B, "TN", out_dtype=torch.float32)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


@requires_flydsl_gfx1250_mxfp8_backend
@requires_mxfp8_support
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("fuse_wgrad_accumulation", [False, True], ids=["wgrad", "main_grad"])
@pytest.mark.parametrize("fp8_weights", [False, True], ids=["bf16_weights", "fp8_weights"])
def test_flydsl_gfx1250_mxfp8_linear(bias, fuse_wgrad_accumulation, fp8_weights):
    """te.Linear forward and backward under the MXFP8 recipe on FlyDSL (TN fprop with its fused
    bias, NN dgrad, NT wgrad accumulating into main_grad, all run by FlyDSL) match the native C++
    backend, also with primary FP8 weights (quantized_model_init), whose scales are compact."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling

    torch.manual_seed(42)
    in_features, out_features = 1024, 768
    x0 = torch.randn(2, 512, in_features, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2, 512, out_features, device="cuda", dtype=torch.bfloat16)

    def fwd_bwd():
        torch.manual_seed(7)
        with te.quantized_model_init(enabled=fp8_weights, recipe=MXFP8BlockScaling()):
            linear = te.Linear(
                in_features,
                out_features,
                bias=bias,
                params_dtype=torch.bfloat16,
                fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            )
        if bias:
            with torch.no_grad():
                linear.bias.normal_()
        if fuse_wgrad_accumulation:
            linear.weight.main_grad = torch.full(
                linear.weight.shape, 0.5, device="cuda", dtype=torch.float32
            )
        x = x0.clone().requires_grad_(True)
        with te.autocast(enabled=True, recipe=MXFP8BlockScaling()):
            y = linear(x)
        y.backward(dy)
        wgrad = linear.weight.main_grad if fuse_wgrad_accumulation else linear.weight.grad
        return (y.detach(), x.grad, wgrad) + ((linear.bias.grad,) if bias else ())

    results = {}
    for use_flydsl in (True, False):
        _set_backend(use_flydsl, "FLYDSL")
        results[use_flydsl], fell_back = _run_capturing_fallback(fwd_bwd)
        _assert_flydsl_ran(use_flydsl, fell_back)
    for flydsl_t, cpp_t in zip(results[True], results[False]):
        assert_gemm_close(flydsl_t, cpp_t, atol=5e-3, rtol=1e-2)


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
