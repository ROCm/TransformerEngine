# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.

"""TE entry points for the FlyDSL GEMM backend."""

import functools
import os

import torch
import transformer_engine_torch as tex

from .exceptions import FlyDSLUnsupportedError

from . import half_prec_gemm
from .half_prec_gemm import bf16_matmul, fp16_matmul
from .fp32_gemm import fp32_matmul
from . import fp8_gemm
from .fp8_gemm import fp8_matmul
from . import mxfp8_gemm
from .mxfp8_gemm import mxfp8_matmul
from . import mxfp8_gemm_gfx1250 as _gfx1250
from .cu_reservation import reserved_cus
from .mxfp8_gemm_gfx1250 import mxfp8_matmul_gfx1250
from .mxfp4_gemm import mxfp4_matmul
from ...quantized_tensor import QuantizedTensorStorage as _QuantizedStorage
from ...tensor.storage.float8_tensor_storage import Float8TensorStorage as _FP8Storage
from ...tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage as _MXFP8Storage
from ...utils import get_device_compute_capability

# TODO: Some backend-independent GEMM wrapper utilities overlap with the
# Triton GEMM backend (PR#667), including operand classification, logical
# output-shape derivation, and quantized-storage inspection. Once both
# integrations stabilize, factor the genuinely common pieces into a shared
# GEMM wrapper utility module while preserving backend-specific layout and
# storage canonicalization.


def _product(shape):
    """Return the product of dimensions in ``shape``."""
    result = 1
    for dim in shape:
        result *= dim
    return result


def _get_gemm_output_shape(A, transa, B, transb) -> torch.Size:
    """Compute TE's logical GEMM output shape.

    This matches TE's generic GEMM output-shape convention: the
    physical GEMM is flattened to ``[M, N]``, while the returned tensor keeps
    B's leading dimensions when ``transb`` is false.
    """
    A_shape = A if isinstance(A, torch.Size) else A.shape
    B_shape = B if isinstance(B, torch.Size) else B.shape

    if len(A_shape) < 2 or len(B_shape) < 2:
        raise ValueError(
            "FlyDSL GEMM expects both logical operands to have rank >= 2, "
            f"got A={tuple(A_shape)} and B={tuple(B_shape)}"
        )

    A0 = _product(A_shape[:-1])
    A1 = A_shape[-1]
    B1 = B_shape[-1]

    output_shape = [B1] if transb else list(B_shape[:-1])
    output_shape.append(A0 if transa else A1)
    return torch.Size(output_shape)


def reinterpret_as_fp8_tensor(
    a: torch.Tensor,
    dtype: tex.DType,
) -> torch.Tensor:
    """View TE's uint8 payload as the native torch FP8 dtype.

    FlyDSL dispatch is gated to gfx950 (CDNA4), which supports only OCP FP8
    (e4m3fn / e5m2); the hardware has no FNUZ format. FNUZ is gfx94x-only, so
    the fnuz torch dtypes cannot occur on this path. TODO: add the FNUZ mapping
    when gfx942 support is added to the FlyDSL GEMM backends in a future PR.
    """
    if dtype == tex.DType.kFloat8E4M3:
        torch_dtype = torch.float8_e4m3fn
    elif dtype == tex.DType.kFloat8E5M2:
        torch_dtype = torch.float8_e5m2
    else:
        raise TypeError(f"Unsupported TE FP8 dtype: {dtype}")

    return a.view(torch_dtype)


def _validate_common_epilogue(
    *,
    quantizer,
    bias,
    gelu,
    grad,
    accumulate,
    alpha,
    beta,
):
    """Validate features not yet implemented by the FlyDSL GEMM backend.

    Fused forward BIAS and forward GELU_AUX are supported by all FlyDSL GEMM
    backends (mxfp8, fp8, fp16, bf16, fp32). BGRADB (fused bias gradient) and
    DGELU (fused GELU gradient) are not implemented anywhere yet.

    Unsupported configurations raise ``FlyDSLUnsupportedError`` so
    ``general_gemm`` transparently falls back to the C++ backend rather than
    crashing -- these are valid GEMM requests, just not ones FlyDSL can serve.
    """
    if quantizer is not None:
        raise FlyDSLUnsupportedError("FlyDSL GEMM output quantization is not implemented")

    if float(alpha) != 1.0 or float(beta) != 0.0:
        raise FlyDSLUnsupportedError("FlyDSL GEMM currently supports only alpha=1 and beta=0")

    # TODO: Add accumulate option
    if accumulate:
        raise FlyDSLUnsupportedError("FlyDSL GEMM accumulation is not implemented")

    # Forward BIAS is implemented across all backends; the fused bias-gradient
    # (BGRADB) path is not. TODO: add BGRADB to the FlyDSL GEMM backends.
    if grad and bias is not None and bias.numel() != 0:
        raise FlyDSLUnsupportedError("FlyDSL GEMM fused bias gradient (BGRADB) is not implemented")

    # Fused forward GELU (GELU_AUX) is supported; the backward fused GELU
    # gradient (DGELU) is not. TODO: add DGELU to the FlyDSL GEMM backends.
    if gelu and grad:
        raise FlyDSLUnsupportedError("FlyDSL GEMM fused GELU gradient (DGELU) is not implemented")


def _resolve_bias(bias, n):
    """Normalize a TE bias into the kernel's ``(epilogue, bias_arg)`` contract.

    FlyDSL kernels index bias by the output-feature (N) axis and expect a
    contiguous length-N fp32 vector. TE may hand bias in the output dtype.
    Returns ``("DEFAULT", None)`` when no bias is present.
    """
    if bias is None or bias.numel() == 0:
        return "DEFAULT", None
    if bias.numel() != n:
        raise ValueError(f"FlyDSL GEMM bias length {bias.numel()} != N (out_features) {n}")
    return "BIAS", bias.reshape(-1).to(torch.float32).contiguous()


def _resolve_epilogue(bias, n, gelu=False):
    """Resolve the ``(epilogue, bias_arg)`` contract including fused GELU.

    Combines the bias vector (see :func:`_resolve_bias`) with an optional
    forward GELU into one of DEFAULT / BIAS / GELU_AUX / GELU_AUX_BIAS. The
    GELU epilogues additionally produce a pre-activation aux output, which the
    caller allocates and passes to the kernel.
    """
    bias_epilogue, bias_arg = _resolve_bias(bias, n)
    has_bias = bias_epilogue == "BIAS"
    if gelu:
        return ("GELU_AUX_BIAS" if has_bias else "GELU_AUX"), bias_arg
    return bias_epilogue, bias_arg


def _classify_input(t):
    """Classify a GEMM operand for the FlyDSL backend."""
    try:
        from transformer_engine.pytorch.float8_tensor import Float8Tensor
        from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
            Float8TensorStorage,
        )

        if isinstance(t, (Float8Tensor, Float8TensorStorage)):
            return "fp8", t
    except ImportError:
        pass

    try:
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor
        from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import (
            MXFP8TensorStorage,
        )

        if isinstance(t, (MXFP8Tensor, MXFP8TensorStorage)):
            return "mxfp8", t
    except ImportError:
        pass

    try:
        from transformer_engine.pytorch.tensor.storage.mxfp4_tensor_storage import (
            MXFP4TensorStorage,
        )

        if isinstance(t, MXFP4TensorStorage):
            return "mxfp4", t
    except ImportError:
        pass

    try:
        from transformer_engine.pytorch.quantized_tensor import (
            QuantizedTensorStorage,
        )

        if isinstance(t, QuantizedTensorStorage):
            raise ValueError(
                "The FlyDSL GEMM backend does not support "
                f"{type(t).__name__}. Only Float8Tensor / "
                "Float8TensorStorage, MXFP8Tensor / "
                "MXFP8TensorStorage and MXFP4TensorStorage are implemented."
            )
    except ImportError:
        pass

    return "regular", None


def _reinterpret_fp8_payload(data, fp8_dtype, name):
    """Reinterpret TE's uint8 payload using its ``tex.DType`` metadata."""
    if data is None:
        raise FlyDSLUnsupportedError(f"{name} does not contain the required FP8 payload")

    if fp8_dtype not in (
        tex.DType.kFloat8E4M3,
        tex.DType.kFloat8E5M2,
    ):
        raise TypeError(f"{name} has unsupported TE FP8 dtype metadata: {fp8_dtype}")

    # TE stores Float8Tensor payloads as uint8. Use TE's shared conversion
    # helper so ROCm's correct native torch FP8 type is selected from tex.DType.
    if data.dtype == torch.uint8:
        return reinterpret_as_fp8_tensor(data, fp8_dtype)

    # A materialized payload may already have been reinterpreted. Accept it
    # only when its TE metadata is one of the recognized FP8 enum values.
    if data.element_size() == 1 and data.dtype.is_floating_point:
        return data

    raise TypeError(
        f"{name} FP8 storage must be uint8 or an already reinterpreted "
        f"one-byte floating-point tensor, got {data.dtype}"
    )


def _valid_fp8_transpose(t):
    """Return whether a TE Float8 operand has usable columnwise storage."""
    return (
        hasattr(t, "_transpose")
        and t._transpose is not None
        and not getattr(t, "_transpose_invalid", False)
    )


# Read once, at the first MXFP8 GEMM (this module is imported for the first FlyDSL GEMM), like
# NVTE_DEBUG: an environment lookup costs about 0.25 us of host time per call.
@functools.cache
def _mxfp8_debug_enabled() -> bool:
    value = os.getenv("DEBUG_FLYDSL_MXFP8_GEMM", "")
    return value.lower() not in ("", "0", "false", "no", "off")


def _mxfp8_debug(message: str) -> None:
    if _mxfp8_debug_enabled():
        print(f"[DEBUG_FLYDSL_MXFP8_GEMM] {message}")


def _fp8_debug_enabled() -> bool:
    value = os.getenv("DEBUG_FLYDSL_FP8_GEMM", "")
    return value.lower() not in ("", "0", "false", "no", "off")


def _fp8_debug(message: str) -> None:
    if _fp8_debug_enabled():
        print(f"[DEBUG_FLYDSL_FP8_GEMM] {message}")


def _fp8_tensor_debug(name: str, tensor: torch.Tensor) -> None:
    if not _fp8_debug_enabled():
        return
    _fp8_debug(
        f"{name}: shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())}, "
        f"dtype={tensor.dtype}, device={tensor.device}, "
        f"contiguous={tensor.is_contiguous()}, data_ptr=0x{tensor.data_ptr():x}"
    )


def _fp8_scale_debug(name: str, scale: torch.Tensor) -> None:
    if not _fp8_debug_enabled():
        return
    value = scale.detach().float().reshape(-1).cpu().tolist()
    _fp8_debug(
        f"{name}: shape={tuple(scale.shape)}, dtype={scale.dtype}, "
        f"device={scale.device}, data_ptr=0x{scale.data_ptr():x}, value={value}"
    )


def _flatten_rowwise(t: torch.Tensor, name: str) -> torch.Tensor:
    """Flatten all leading dimensions while preserving the final dimension."""
    if t.ndim < 2:
        raise ValueError(f"FlyDSL GEMM expects {name} to have rank >= 2, got {tuple(t.shape)}")
    return t.reshape(-1, t.shape[-1])


def _flatten_columnwise(t: torch.Tensor, name: str) -> torch.Tensor:
    """Flatten TE columnwise storage while preserving its leading dimension."""
    if t.ndim < 2:
        raise ValueError(f"FlyDSL GEMM expects {name} to have rank >= 2, got {tuple(t.shape)}")
    return t.reshape(t.shape[0], -1)


def _validate_or_allocate_output(
    D,
    *,
    shape,
    dtype,
    device,
    backend_name,
):
    if D is None:
        return torch.empty(shape, dtype=dtype, device=device)

    if tuple(D.shape) != tuple(shape):
        raise ValueError(f"D shape {tuple(D.shape)} does not match expected {tuple(shape)}")
    if D.dtype != dtype:
        raise FlyDSLUnsupportedError(
            f"FlyDSL {backend_name} requires {dtype} output, got {D.dtype}"
        )
    if D.device != device:
        raise ValueError(f"D must be on {device}, got {D.device}")
    if not D.is_contiguous():
        raise FlyDSLUnsupportedError(f"FlyDSL {backend_name} requires contiguous output storage")
    return D


def _run_bf16_gemm(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
    bias=None,
    gelu=False,
):
    """Dispatch BF16 using the original row-major operand allocations.

    No operand transpose view is created:

        TN: kernel A = TE B [M,K], kernel B = TE A [N,K]
        NN: kernel A = TE B [M,K], kernel B = TE A [K,N]
        NT: kernel A = TE B [K,M], kernel B = TE A [K,N]
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("FlyDSL BF16 GEMM expects plain torch.Tensor operands")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise TypeError(
            f"FlyDSL BF16 GEMM requires torch.bfloat16 inputs, got A={A.dtype} and B={B.dtype}"
        )
    if A.device != B.device:
        raise ValueError(f"A and B must be on the same device, got {A.device} and {B.device}")

    dispatch = {
        (True, False): "TN",
        (False, False): "NN",
        (False, True): "NT",
    }
    try:
        layout = dispatch[(bool(transa), bool(transb))]
    except KeyError as exc:
        raise FlyDSLUnsupportedError(
            "FlyDSL GEMM does not support transa=True, transb=True (TT)"
        ) from exc

    output_shape = _get_gemm_output_shape(A, transa, B, transb)

    # Preserve the original row-major storage. This only collapses leading
    # batch dimensions, matching the wrapper's existing regular-GEMM contract.
    A_data = _flatten_rowwise(A, "A")
    B_data = _flatten_rowwise(B, "B")

    # Kernel ownership is always swapped relative to TE's BLAS arguments.
    a_flydsl = B_data
    b_flydsl = A_data

    if layout == "TN":
        m, k = a_flydsl.shape
        n, kb = b_flydsl.shape
        expected_a = (m, k)
        expected_b = (n, k)
    elif layout == "NN":
        m, k = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a = (m, k)
        expected_b = (k, n)
    else:
        k, m = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a = (k, m)
        expected_b = (k, n)

    if kb != k:
        raise FlyDSLUnsupportedError(
            f"FlyDSL BF16 {layout} received incompatible row-major operands: "
            f"a={tuple(a_flydsl.shape)}, b={tuple(b_flydsl.shape)}"
        )
    if tuple(a_flydsl.shape) != expected_a or tuple(b_flydsl.shape) != expected_b:
        raise FlyDSLUnsupportedError(
            f"FlyDSL BF16 {layout} physical contract mismatch: "
            f"a={tuple(a_flydsl.shape)} expected={expected_a}; "
            f"b={tuple(b_flydsl.shape)} expected={expected_b}"
        )

    if _product(output_shape) != m * n:
        raise RuntimeError(
            f"FlyDSL BF16 logical output shape {tuple(output_shape)} "
            f"does not match kernel output {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=output_shape,
        dtype=output_dtype,
        device=A.device,
        backend_name=f"BF16 {layout}",
    )

    epilogue, bias_arg = _resolve_epilogue(bias, n, gelu=gelu)
    aux = torch.empty_like(D) if gelu else None
    bf16_matmul(
        a_flydsl,
        b_flydsl,
        D.view(m, n),
        layout=layout,
        m=m,
        n=n,
        k=k,
        epilogue=epilogue,
        bias=bias_arg,
        aux=aux.view(m, n) if aux is not None else None,
    )
    return D, aux


def _run_fp16_gemm(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
    bias=None,
    gelu=False,
):
    """Dispatch FP16 using the original row-major operand allocations.

    No operand transpose view is created:

        TN: kernel A = TE B [M,K], kernel B = TE A [N,K]
        NN: kernel A = TE B [M,K], kernel B = TE A [K,N]
        NT: kernel A = TE B [K,M], kernel B = TE A [K,N]
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("FlyDSL FP16 GEMM expects plain torch.Tensor operands")
    if A.dtype != torch.float16 or B.dtype != torch.float16:
        raise TypeError(
            f"FlyDSL FP16 GEMM requires torch.float16 inputs, got A={A.dtype} and B={B.dtype}"
        )
    if A.device != B.device:
        raise ValueError(f"A and B must be on the same device, got {A.device} and {B.device}")

    dispatch = {
        (True, False): "TN",
        (False, False): "NN",
        (False, True): "NT",
    }
    try:
        layout = dispatch[(bool(transa), bool(transb))]
    except KeyError as exc:
        raise FlyDSLUnsupportedError(
            "FlyDSL GEMM does not support transa=True, transb=True (TT)"
        ) from exc

    output_shape = _get_gemm_output_shape(A, transa, B, transb)

    # Preserve the original row-major storage. This only collapses leading
    # batch dimensions, matching the wrapper's existing regular-GEMM contract.
    A_data = _flatten_rowwise(A, "A")
    B_data = _flatten_rowwise(B, "B")

    # Kernel ownership is always swapped relative to TE's BLAS arguments.
    a_flydsl = B_data
    b_flydsl = A_data

    if layout == "TN":
        m, k = a_flydsl.shape
        n, kb = b_flydsl.shape
        expected_a = (m, k)
        expected_b = (n, k)
    elif layout == "NN":
        m, k = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a = (m, k)
        expected_b = (k, n)
    else:
        k, m = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a = (k, m)
        expected_b = (k, n)

    if kb != k:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP16 {layout} received incompatible row-major operands: "
            f"a={tuple(a_flydsl.shape)}, b={tuple(b_flydsl.shape)}"
        )
    if tuple(a_flydsl.shape) != expected_a or tuple(b_flydsl.shape) != expected_b:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP16 {layout} physical contract mismatch: "
            f"a={tuple(a_flydsl.shape)} expected={expected_a}; "
            f"b={tuple(b_flydsl.shape)} expected={expected_b}"
        )

    if _product(output_shape) != m * n:
        raise RuntimeError(
            f"FlyDSL FP16 logical output shape {tuple(output_shape)} "
            f"does not match kernel output {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=output_shape,
        dtype=output_dtype,
        device=A.device,
        backend_name=f"FP16 {layout}",
    )

    epilogue, bias_arg = _resolve_epilogue(bias, n, gelu=gelu)
    aux = torch.empty_like(D) if gelu else None
    fp16_matmul(
        a_flydsl,
        b_flydsl,
        D.view(m, n),
        layout=layout,
        m=m,
        n=n,
        k=k,
        epilogue=epilogue,
        bias=bias_arg,
        aux=aux.view(m, n) if aux is not None else None,
    )
    return D, aux


def _run_fp32_gemm(
    A,
    transa,
    B,
    transb,
    D,
    *,
    bias=None,
    gelu=False,
):
    """Normalize FP32 TN/NN/NT inputs to the current kernel's TN interface.

    The private FP32 core is TN-only and, like every other dtype backend,
    consumes its operands as:

        a_tn: [M, K]
        b_tn: [N, K]

    TE provides BLAS-shaped operands, so ownership is swapped and only the
    operands whose BLAS transpose flags require it are materialized:

        TN: a_tn = B
            b_tn = A

        NN: a_tn = B
            b_tn = A.T

        NT: a_tn = B.T
            b_tn = A.T

    ``transpose(...).contiguous()`` is therefore used only for the FP32
    operands that are not already in the TN kernel orientation. The core
    performs no internal transpose. BF16/FP16/FP8/MXFP8 dispatch is unchanged.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("FlyDSL FP32 GEMM expects plain torch.Tensor operands")
    if A.dtype != torch.float32 or B.dtype != torch.float32:
        raise TypeError(
            f"FlyDSL FP32 GEMM requires torch.float32 inputs, got A={A.dtype} and B={B.dtype}"
        )
    if A.device != B.device:
        raise ValueError(f"A and B must be on the same device, got {A.device} and {B.device}")
    if bool(transa) and bool(transb):
        raise FlyDSLUnsupportedError("FlyDSL GEMM does not support transa=True, transb=True (TT)")

    output_shape = _get_gemm_output_shape(A, transa, B, transb)

    A_flat = _flatten_rowwise(A, "A")
    B_flat = _flatten_rowwise(B, "B")

    # Swap TE's BLAS operands into the core's TN ownership and materialize the
    # NN/NT layouts into the [M, K] x [N, K] kernel contract with explicit
    # transpose copies here in the wrapper. The core (like every other dtype
    # backend) consumes b as [N, K] directly and performs no internal transpose.
    # TODO: Optimize FP32 NN/NT execution.
    if bool(transb):
        a_tn = B_flat.transpose(0, 1).contiguous()
    else:
        a_tn = B_flat

    if bool(transa):
        b_tn = A_flat
    else:
        b_tn = A_flat.transpose(0, 1).contiguous()

    if not a_tn.is_contiguous():
        a_tn = a_tn.contiguous()
    if not b_tn.is_contiguous():
        b_tn = b_tn.contiguous()

    if a_tn.ndim != 2 or b_tn.ndim != 2:
        raise RuntimeError(
            "FlyDSL FP32 TN normalization produced rank mismatch: "
            f"a={tuple(a_tn.shape)}, b={tuple(b_tn.shape)}"
        )

    m, k = a_tn.shape
    n, kb = b_tn.shape
    if kb != k:
        layout = f"{'T' if transa else 'N'}{'T' if transb else 'N'}"
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP32 {layout} could not normalize to TN: "
            f"a_tn={tuple(a_tn.shape)}, b_tn={tuple(b_tn.shape)}"
        )

    if _product(output_shape) != m * n:
        raise RuntimeError(
            f"FlyDSL FP32 logical output shape {tuple(output_shape)} "
            f"does not match normalized TN output {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=output_shape,
        dtype=torch.float32,
        device=A.device,
        backend_name="FP32 via TN core",
    )

    epilogue, bias_arg = _resolve_epilogue(bias, n, gelu=gelu)
    aux = torch.empty_like(D) if gelu else None
    fp32_matmul(
        a_tn,
        b_tn,
        D.view(m, n),
        epilogue=epilogue,
        bias=bias_arg,
        aux=aux.view(m, n) if aux is not None else None,
    )
    return D, aux


def _get_fp8_rowwise_payload(t, name):
    """Return TE's existing rowwise ``_data`` payload without copying."""
    data = getattr(t, "_data", None)
    if data is None:
        raise FlyDSLUnsupportedError(f"FlyDSL FP8 requires existing {name} rowwise (_data) storage")
    return _reinterpret_fp8_payload(
        data,
        getattr(t, "_fp8_dtype", None),
        f"{name}._data",
    )


def _get_fp8_columnwise_payload(t, name):
    """Return TE's existing columnwise ``_transpose`` payload without copying."""
    if not _valid_fp8_transpose(t):
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 requires valid {name} columnwise (_transpose) storage"
        )
    return _reinterpret_fp8_payload(
        t._transpose,
        getattr(t, "_fp8_dtype", None),
        f"{name}._transpose",
    )


def _validate_fp8_kernel_operands(
    kernel_a,
    kernel_b,
    *,
    layout,
    a_storage,
    b_storage,
):
    """Validate zero-copy physical operands before launching an FP8 kernel."""
    if kernel_a.ndim != 2 or kernel_b.ndim != 2:
        raise ValueError(
            f"FlyDSL FP8 {layout} expects rank-2 kernel operands, got "
            f"{a_storage}={tuple(kernel_a.shape)} and "
            f"{b_storage}={tuple(kernel_b.shape)}"
        )
    if not kernel_a.is_contiguous() or not kernel_b.is_contiguous():
        raise ValueError(
            f"FlyDSL FP8 {layout} requires contiguous {a_storage} and "
            f"{b_storage}; refusing to materialize replacement operands"
        )
    if kernel_a.device != kernel_b.device:
        raise ValueError(
            f"FlyDSL FP8 {layout} operands must be on the same device, got "
            f"{kernel_a.device} and {kernel_b.device}"
        )


def _fp8_output_shape(D, m, n):
    """Preserve TE's logical output shape when D is preallocated."""
    output_shape = D.shape if D is not None else torch.Size((m, n))
    if _product(output_shape) != m * n:
        raise RuntimeError(
            f"FlyDSL FP8 logical output shape {tuple(output_shape)} does not "
            f"match flattened kernel shape {(m, n)}"
        )
    return output_shape


def _select_mxfp8_data_and_scale(
    t,
    *,
    will_transpose: bool,
    name: str,
):
    """Select the TE MXFP8 representation required by BLAS semantics."""
    if will_transpose:
        data = getattr(t, "_columnwise_data", None)
        scale = getattr(t, "_columnwise_scale_inv", None)
        orientation = "columnwise"
    else:
        data = getattr(t, "_rowwise_data", None)
        scale = getattr(t, "_rowwise_scale_inv", None)
        orientation = "rowwise"

    # Build debug messages only when enabled: formatting them costs ~1 us per operand and GEMM.
    debug = _mxfp8_debug_enabled()
    if debug:
        _mxfp8_debug(
            f"{name}: will_transpose={will_transpose}, "
            f"selected={orientation}, data_present={data is not None}, "
            f"scale_present={scale is not None}"
        )

    if data is None or scale is None:
        raise RuntimeError(f"{name} does not contain required {orientation} MXFP8 data and scales")

    if debug:
        _mxfp8_debug(
            f"{name} selected data shape={tuple(data.shape)}, "
            f"dtype={data.dtype}, stride={tuple(data.stride())}; "
            f"scale shape={tuple(scale.shape)}, dtype={scale.dtype}, "
            f"stride={tuple(scale.stride())}"
        )
    return data, scale


def _mxfp8_logical_shape(t, name: str) -> torch.Size:
    """Return MXFP8 logical shape from a populated backing tensor.

    MXFP8TensorStorage is not a torch.Tensor and does not expose ``.shape``.
    Rowwise and columnwise MXFP8 payloads retain the same logical row-major
    shape, so either populated backing is sufficient for shape derivation.
    """
    data = getattr(t, "_rowwise_data", None)
    if data is None:
        data = getattr(t, "_columnwise_data", None)
    if data is None:
        raise FlyDSLUnsupportedError(f"{name} has neither rowwise nor columnwise MXFP8 data")
    return torch.Size(data.shape)


def _flatten_mxfp8_scale(
    t: torch.Tensor,
    name: str,
    *,
    source_colwise: bool,
) -> torch.Tensor:
    """Flatten a raw TE MXFP8 scale tensor without changing orientation.

    Rowwise source:
        [..., K/32] -> [outer, K/32]

    Columnwise source:
        [K/32, ...] -> [K/32, outer]
    """
    if t.ndim < 2:
        raise ValueError(f"FlyDSL MXFP8 expects {name} scale rank >= 2, got {tuple(t.shape)}")

    original_shape = tuple(t.shape)
    if source_colwise:
        t = t.reshape(t.shape[0], -1)
        orientation = "columnwise"
    else:
        t = t.reshape(-1, t.shape[-1])
        orientation = "rowwise"

    if _mxfp8_debug_enabled():
        _mxfp8_debug(
            f"{name} {orientation} scale flatten: "
            f"{original_shape} -> {tuple(t.shape)}, "
            f"contiguous={t.is_contiguous()}"
        )
    return t


_GFX1250_FP8_DTYPES = (tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2)
_GFX1250_OUTPUT_DTYPES = {
    None: torch.float16,
    tex.DType.kFloat16: torch.float16,
    tex.DType.kBFloat16: torch.bfloat16,
    tex.DType.kFloat32: torch.float32,
}
_GFX1250_EPILOGUE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_GFX1250_GELU_DTYPES = {
    tex.DType.kFloat32: torch.float32,
    tex.DType.kBFloat16: torch.bfloat16,
    tex.DType.kFloat16: torch.float16,
}


def _gemm_swizzled_scale(t, data, scale, columnwise):
    """``t``'s rowwise or columnwise MXFP8 scales (``scale``, for ``data``) in the GEMM-swizzled
    layout. Compact scales are swizzled into a new tensor for this GEMM, as TE's C++ GEMM does
    (swizzle_scales_for_gemm); ``t`` keeps them, since a primary FP8 weight's master-weight cast
    writes compact scales."""
    if getattr(t, "_with_gemm_swizzled_scales", False):
        return scale
    if columnwise:
        one = _MXFP8Storage(None, None, data, scale, t._fp8_dtype, None, False)
    else:
        one = _MXFP8Storage(data, scale, None, None, t._fp8_dtype, None, False)
    tex.swizzle_scales_for_gemm_(one)
    return one._columnwise_scale_inv if columnwise else one._rowwise_scale_inv


def _as_2d_uint8(t, name):
    """``t`` as a 2-D uint8 tensor (TE's MXFP8 payloads are uint8), skipping no-op views."""
    if t.ndim != 2:
        t = _flatten_rowwise(t, name)
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _run_mxfp8_gfx1250(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
    bias=None,
    gelu=False,
    gelu_dtype=None,
    alpha=1.0,
    beta=0.0,
    workspace=None,
):
    """Dispatch gfx1250 MXFP8 TN/NN/NT to the TDM/WMMA kernel on TE's storage as is.

    Operand selection and ownership follow :func:`_run_mxfp8` (kernel a <- TE B, kernel b <- TE A).
    The kernel reads rowwise payloads as K-contiguous [MN, K] and columnwise payloads, which keep
    the logical shape, as MN-contiguous [K, MN]; either orientation's scales GEMM-swizzled
    ([K/128][MN][4]), compact ones swizzled for this call. D = gelu?(alpha * A B + beta * D + bias);
    like TE's C++ GEMM, GELU also returns its input, in ``gelu_dtype`` (TE's bias dtype). Returns
    ``(D, gelu_input)``.
    """
    a_fp8 = getattr(A, "_fp8_dtype", None)
    b_fp8 = getattr(B, "_fp8_dtype", None)
    if a_fp8 not in _GFX1250_FP8_DTYPES or b_fp8 not in _GFX1250_FP8_DTYPES:
        name, fp8_dtype = ("B", b_fp8) if a_fp8 in _GFX1250_FP8_DTYPES else ("A", a_fp8)
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 supports E4M3 and E5M2, {name} is {fp8_dtype}"
        )
    if bias is not None and bias.numel() == 0:
        bias = None
    if bias is not None and bias.dtype not in _GFX1250_EPILOGUE_DTYPES:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 bias must be FP32/BF16/FP16, got {bias.dtype}"
        )
    if gelu and gelu_dtype not in _GFX1250_GELU_DTYPES:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 GELU input must be FP32/BF16/FP16, got {gelu_dtype}"
        )
    if beta != 0.0 and D is None:
        raise FlyDSLUnsupportedError("FlyDSL gfx1250 MXFP8 accumulation needs an output tensor")

    A_source_colwise = not bool(transa)
    B_source_colwise = bool(transb)
    A_data, A_scale = _select_mxfp8_data_and_scale(A, will_transpose=A_source_colwise, name="A")
    B_data, B_scale = _select_mxfp8_data_and_scale(B, will_transpose=B_source_colwise, name="B")
    A_scale = _gemm_swizzled_scale(A, A_data, A_scale, A_source_colwise)
    B_scale = _gemm_swizzled_scale(B, B_data, B_scale, B_source_colwise)
    a = _as_2d_uint8(B_data, "B MXFP8 payload")
    b = _as_2d_uint8(A_data, "A MXFP8 payload")
    m = a.shape[1] if B_source_colwise else a.shape[0]
    n = b.shape[1] if A_source_colwise else b.shape[0]

    if D is None:
        # TE's logical output shape (_get_gemm_output_shape), from the selected payloads, which keep
        # their tensor's logical shape: [m, n], or B's leading dimensions and n if B is not
        # transposed and has more than two dimensions.
        shape = (m, n) if B_source_colwise or B_data.ndim == 2 else (*B_data.shape[:-1], n)
        D = torch.empty(shape, dtype=output_dtype, device=a.device)
    else:
        if D.numel() != m * n:
            raise FlyDSLUnsupportedError(
                f"FlyDSL gfx1250 MXFP8 logical output shape {tuple(D.shape)} does not match "
                f"kernel output {(m, n)}"
            )
        D = _validate_or_allocate_output(
            D, shape=D.shape, dtype=output_dtype, device=a.device, backend_name="gfx1250 MXFP8"
        )
    gelu_input = None
    if gelu:
        gelu_input = torch.empty(D.shape, dtype=_GFX1250_GELU_DTYPES[gelu_dtype], device=a.device)
    mxfp8_matmul_gfx1250(
        a,
        B_scale,
        B_source_colwise,
        b,
        A_scale,
        A_source_colwise,
        D if D.ndim == 2 else D.view(m, n),
        a_e5m2=b_fp8 == tex.DType.kFloat8E5M2,
        b_e5m2=a_fp8 == tex.DType.kFloat8E5M2,
        alpha=alpha,
        beta=beta,
        bias=bias.contiguous() if bias is not None else None,
        gelu_input=gelu_input.view(m, n) if gelu else None,
        workspace=workspace,
    )
    return D, gelu_input


# fast_mxfp8_gfx1250's launch plans by call signature, with the planner functions that made them.
_FAST_PLANS = {}


def _new_fast_plan(planner, key, has_bias, gelu):
    """Plan the gfx1250 MXFP8 GEMM of fast_mxfp8_gfx1250 call signature `key` and cache it, or
    return None if te_generic_gemm_flydsl has to handle such calls."""
    (m, n, k, transa, transb, te_a_fp8, te_b_fp8, output_dtype, bias_dtype, gelu_dtype) = key[:10]
    epi_alpha, epi_beta, device, ws_bytes, has_workspace = key[10:]
    out_dtype = _GFX1250_OUTPUT_DTYPES.get(output_dtype)
    aux_dtype = _GFX1250_GELU_DTYPES.get(gelu_dtype) if gelu else None
    if _mxfp8_debug_enabled() or get_device_compute_capability() != (12, 5):
        return None
    if te_a_fp8 not in _GFX1250_FP8_DTYPES or te_b_fp8 not in _GFX1250_FP8_DTYPES:
        return None
    if out_dtype is None or (has_bias and bias_dtype not in _GFX1250_EPILOGUE_DTYPES):
        return None
    if gelu and (aux_dtype is None or epi_beta):
        return None
    try:
        _gfx1250.check_mxfp8_gfx1250_shape(m, n, k)
        plan = _gfx1250._plan_launch(
            device,
            m,
            n,
            k,
            bool(transb),
            not transa,
            _gfx1250.OUT_KINDS[out_dtype],
            int(te_b_fp8 == tex.DType.kFloat8E5M2),
            int(te_a_fp8 == tex.DType.kFloat8E5M2),
            epi_alpha,
            epi_beta,
            _gfx1250.OUT_KINDS[bias_dtype] if has_bias else -1,
            _gfx1250.OUT_KINDS[aux_dtype] if gelu else -1,
            0,
            _gfx1250._max_splits(m, n, ws_bytes, has_workspace, has_bias or gelu),
        )
    except (FlyDSLUnsupportedError, ValueError):
        return None
    # Scale bytes each operand needs: [ceil(K/128)][M or N][4].
    entry = (planner, plan, out_dtype, aux_dtype, -(-k // 128) * m * 4, -(-k // 128) * n * 4)
    _FAST_PLANS[key] = entry
    return entry


def fast_mxfp8_gfx1250(
    A,
    transa,
    B,
    transb,
    D,
    quantizer,
    output_dtype,
    bias=None,
    bias_type=None,
    gelu=False,
    gelu_in=None,
    grad=False,
    workspace=None,
    workspaceSize=0,
    accumulate=False,
    use_split_accumulator=False,
    comm_overlap=None,
    comm_type=None,
    extra_output=None,
    bulk_overlap=False,
    alpha=1.0,
    beta=0.0,
):
    """te_generic_gemm_flydsl for the common gfx1250 MXFP8 GEMM with less host time: MXFP8 operands
    with GEMM-swizzled scales, no output quantization or comm overlap, no CU reservation. The launch
    is planned once per call signature (as _run_mxfp8_gfx1250 and mxfp8_matmul_gfx1250 would plan
    it); each call checks the operands and launches. Returns None for any other call, which
    te_generic_gemm_flydsl then validates and runs, falls back from or rejects."""
    del gelu_in, workspaceSize, use_split_accumulator
    if (
        not isinstance(A, _MXFP8Storage)
        or not isinstance(B, _MXFP8Storage)
        or quantizer is not None
    ):
        return None
    if comm_overlap is not None or comm_type is not None or extra_output is not None:
        return None
    if bulk_overlap or (transa and transb):
        return None
    if bias is not None and bias.numel() == 0:
        bias = None
    if grad and (bias is not None or gelu):
        return None
    if beta is None:
        beta = 1.0 if accumulate else 0.0
    # Kernel a <- TE B, b <- TE A (see _run_mxfp8): rowwise payloads [MN, K], columnwise [K, MN].
    if transb:
        a, a_scale = B._columnwise_data, B._columnwise_scale_inv
    else:
        a, a_scale = B._rowwise_data, B._rowwise_scale_inv
    if transa:
        b, b_scale = A._rowwise_data, A._rowwise_scale_inv
    else:
        b, b_scale = A._columnwise_data, A._columnwise_scale_inv
    if a is None or b is None or a_scale is None or b_scale is None:
        return None
    if not (getattr(A, "_with_gemm_swizzled_scales", False) and B._with_gemm_swizzled_scales):
        return None
    a_shape, b_shape = a.shape, b.shape
    a_lead = a_shape[0] if len(a_shape) == 2 else _product(a_shape[:-1])
    b_lead = b_shape[0] if len(b_shape) == 2 else _product(b_shape[:-1])
    m, k = (a_shape[-1], a_lead) if transb else (a_lead, a_shape[-1])
    n, k_b = (b_lead, b_shape[-1]) if transa else (b_shape[-1], b_lead)
    device = a.get_device()
    if k_b != k or reserved_cus(device):
        return None
    ws_bytes = workspace.numel() * workspace.element_size() if workspace is not None else 0
    key = (
        m,
        n,
        k,
        transa,
        transb,
        A._fp8_dtype,
        B._fp8_dtype,
        output_dtype,
        None if bias is None else bias.dtype,
        bias_type if gelu else None,
        alpha != 1.0,
        beta != 0.0,
        device,
        ws_bytes,
        workspace is not None,
    )
    planner = (_gfx1250.plan_gemm, _gfx1250._cluster_shape, _gfx1250._stagger_step)
    entry = _FAST_PLANS.get(key)
    if entry is None or entry[0] != planner:
        entry = _new_fast_plan(planner, key, bias is not None, gelu)
        if entry is None:
            return None
    _, plan, out_dtype, aux_dtype, a_scale_bytes, b_scale_bytes = entry

    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and a_scale.is_contiguous()
        and b_scale.is_contiguous()
    ):
        return None
    if a_scale.dtype is not torch.uint8 or b_scale.dtype is not torch.uint8:
        return None
    if a_scale.numel() < a_scale_bytes or b_scale.numel() < b_scale_bytes:
        return None
    a_ptr, b_ptr, a_scale_ptr, b_scale_ptr = (
        a.data_ptr(),
        b.data_ptr(),
        a_scale.data_ptr(),
        b_scale.data_ptr(),
    )
    ptrs = a_ptr | b_ptr | a_scale_ptr | b_scale_ptr
    bias_ptr = 0
    if bias is not None:
        if not bias.is_contiguous() or bias.numel() != n:
            return None
        bias_ptr = bias.data_ptr()
    if D is not None:
        if (
            D.dtype is not out_dtype
            or D.numel() != m * n
            or not D.is_contiguous()
            or D.get_device() != device
        ):
            return None
        ptrs |= D.data_ptr()
    ws_ptr = workspace.data_ptr() if plan.splits > 1 else 0
    if (ptrs | bias_ptr | ws_ptr) % 16:
        return None
    if D is None:
        # TE's logical output shape (_get_gemm_output_shape): B's leading dimensions if B is not
        # transposed and has more than two.
        shape = (m, n) if transb or len(a_shape) == 2 else (*a_shape[:-1], n)
        D = torch.empty(shape, dtype=out_dtype, device=a.device)
    d_ptr = D.data_ptr()
    gelu_input, aux_ptr = None, d_ptr
    if gelu:
        gelu_input = torch.empty(D.shape, dtype=aux_dtype, device=a.device)
        aux_ptr = gelu_input.data_ptr()
    _gfx1250._launch_planned(
        plan,
        (d_ptr, a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, bias_ptr or d_ptr, aux_ptr),
        float(alpha),
        float(beta),
        torch._C._cuda_getCurrentRawStream(device),
        ws_ptr,
    )
    return D, None, gelu_input, None


_GFX950_FP8_DTYPES = {
    tex.DType.kFloat8E4M3: torch.float8_e4m3fn,
    tex.DType.kFloat8E5M2: torch.float8_e5m2,
}
_GFX950_OUTPUT_DTYPES = {
    None: torch.float16,
    tex.DType.kFloat16: torch.float16,
    tex.DType.kBFloat16: torch.bfloat16,
    tex.DType.kFloat32: torch.float32,
}
_GFX950_EPILOGUES = {
    (False, False): "DEFAULT",
    (True, False): "BIAS",
    (False, True): "GELU_AUX",
    (True, True): "GELU_AUX_BIAS",
}
# Planned gfx950 MXFP8 GEMMs by call signature (see _fast_mxfp8_gfx950): (output dtype, TE's logical
# output shape, torch device, plan), or None for a signature te_generic_gemm_flydsl has to handle.
_FAST_PLANS_GFX950 = {}


def _new_fast_plan_gfx950(key, a_kernel_dtype, b_kernel_dtype):
    """Plan the gfx950 MXFP8 GEMM of call signature `key` as _run_mxfp8 would run it; None if
    te_generic_gemm_flydsl has to handle such calls (unsupported, or an error to raise)."""
    (a_shape, b_shape, a_scale_shape, b_scale_shape) = key[:4]
    transa, transb, output_dtype, has_bias, gelu, device = key[6:8] + key[10:]
    if _mxfp8_debug_enabled() or get_device_compute_capability() != (9, 5):
        return None
    out_dtype = _GFX950_OUTPUT_DTYPES.get(output_dtype)
    if out_dtype is None or a_kernel_dtype is None or b_kernel_dtype is None:
        _FAST_PLANS_GFX950[key] = None
        return None
    layout = "TN" if transa else ("NT" if transb else "NN")
    # As in _run_mxfp8: kernel a <- TE B, b <- TE A; the payloads are flattened to 2D, rowwise
    # scales to [outer, K/32] and columnwise scales to [K/32, outer].
    a2 = (_product(a_shape[:-1]), a_shape[-1])
    b2 = (_product(b_shape[:-1]), b_shape[-1])
    a_scale2 = (
        (a_scale_shape[0], _product(a_scale_shape[1:]))
        if transb
        else (_product(a_scale_shape[:-1]), a_scale_shape[-1])
    )
    b_scale2 = (
        (_product(b_scale_shape[:-1]), b_scale_shape[-1])
        if transa
        else (b_scale_shape[0], _product(b_scale_shape[1:]))
    )
    try:
        plan = mxfp8_gemm.plan_gemm(
            a2,
            a_kernel_dtype,
            a_scale2,
            b2,
            b_kernel_dtype,
            b_scale2,
            out_dtype,
            layout=layout,
            epilogue=_GFX950_EPILOGUES[(has_bias, gelu)],
        )
        # The selected payloads keep their tensors' logical shapes.
        output_shape = _get_gemm_output_shape(b_shape, transa, a_shape, transb)
    except (FlyDSLUnsupportedError, ValueError, TypeError):
        plan = None
    if plan is None or _product(output_shape) != plan.m * plan.n:
        _FAST_PLANS_GFX950[key] = None
        return None
    entry = (out_dtype, output_shape, torch.device("cuda", device), plan)
    _FAST_PLANS_GFX950[key] = entry
    return entry


def fast_gemm_gfx950(
    A,
    transa,
    B,
    transb,
    D,
    quantizer,
    output_dtype,
    bias=None,
    bias_type=None,
    gelu=False,
    gelu_in=None,
    grad=False,
    workspace=None,
    workspaceSize=0,
    accumulate=False,
    use_split_accumulator=False,
    comm_overlap=None,
    comm_type=None,
    extra_output=None,
    bulk_overlap=False,
    alpha=1.0,
    beta=0.0,
):
    """te_generic_gemm_flydsl for the gfx950 MXFP8, tensor-wise FP8, BF16 and FP16 GEMMs with less
    host time: MXFP8 or FP8 operands with contiguous payloads and scales, or contiguous BF16 / FP16
    tensors, no output quantization, accumulation or comm overlap, no CU reservation. What
    _run_mxfp8 / _run_fp8 / _run_bf16_gemm / _run_fp16_gemm and the kernel modules check and
    resolve on every call is planned once per call signature; each call checks the operands,
    allocates the outputs and launches. Returns None for any other call, which
    te_generic_gemm_flydsl then validates and runs, falls back from or rejects."""
    del bias_type, gelu_in, use_split_accumulator
    if quantizer is not None or (transa and transb):
        return None
    if comm_overlap is not None or comm_type is not None or extra_output is not None:
        return None
    if bulk_overlap or accumulate or alpha != 1.0 or beta != 0.0:
        return None
    if bias is not None and bias.numel() == 0:
        bias = None
    if grad and (bias is not None or gelu):
        return None
    if isinstance(A, _MXFP8Storage) and isinstance(B, _MXFP8Storage):
        return _fast_mxfp8_gfx950(
            A, transa, B, transb, D, output_dtype, bias, gelu, workspace, workspaceSize
        )
    if isinstance(A, _FP8Storage) and isinstance(B, _FP8Storage):
        return _fast_fp8_gfx950(A, transa, B, transb, D, output_dtype, bias, gelu)
    if (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and not isinstance(A, _QuantizedStorage)
        and not isinstance(B, _QuantizedStorage)
    ):
        return _fast_half_gfx950(A, transa, B, transb, D, output_dtype, bias, gelu)
    return None


def _fast_outputs(entry, m, n, D, device, bias, gelu, exact_shape=False):
    """The output, FP32 bias and GELU aux of a planned gfx950 GEMM: (D, bias, aux), or None for
    a given D or bias te_generic_gemm_flydsl has to handle. With exact_shape a given D must have
    the planned output shape, else only as many elements."""
    out_dtype, output_shape, torch_device, _ = entry
    if D is None:
        D = torch.empty(output_shape, dtype=out_dtype, device=torch_device)
    elif (
        D.dtype is not out_dtype
        or (D.shape != output_shape if exact_shape else D.numel() != m * n)
        or not D.is_contiguous()
        or D.get_device() != device
    ):
        return None
    if bias is not None:
        if bias.numel() != n:
            return None
        # As _resolve_bias: the kernels take a contiguous FP32 vector.
        bias = bias.reshape(-1).to(torch.float32).contiguous()
    return D, bias, torch.empty_like(D) if gelu else None


def _fast_mxfp8_gfx950(A, transa, B, transb, D, output_dtype, bias, gelu, workspace, ws_size):
    """fast_gemm_gfx950 for MXFP8 operands."""
    # Kernel a <- TE B, b <- TE A (see _run_mxfp8).
    if transb:
        a, a_scale = B._columnwise_data, B._columnwise_scale_inv
    else:
        a, a_scale = B._rowwise_data, B._rowwise_scale_inv
    if transa:
        b, b_scale = A._rowwise_data, A._rowwise_scale_inv
    else:
        b, b_scale = A._columnwise_data, A._columnwise_scale_inv
    if a is None or b is None or a_scale is None or b_scale is None:
        return None
    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and a_scale.is_contiguous()
        and b_scale.is_contiguous()
    ):
        return None
    if a_scale.dtype is not torch.uint8 or b_scale.dtype is not torch.uint8:
        return None
    device = a.get_device()
    if b.get_device() != device or reserved_cus(device):
        return None
    key = (
        a.shape,
        b.shape,
        a_scale.shape,
        b_scale.shape,
        a.dtype,
        b.dtype,
        bool(transa),
        bool(transb),
        A._fp8_dtype,
        B._fp8_dtype,
        output_dtype,
        bias is not None,
        bool(gelu),
        device,
    )
    entry = _FAST_PLANS_GFX950.get(key, False)
    if entry is False:
        # _run_mxfp8 reinterprets uint8 payloads as the TE FP8 dtype and takes others as they are.
        entry = _new_fast_plan_gfx950(
            key,
            _GFX950_FP8_DTYPES.get(B._fp8_dtype) if a.dtype == torch.uint8 else a.dtype,
            _GFX950_FP8_DTYPES.get(A._fp8_dtype) if b.dtype == torch.uint8 else b.dtype,
        )
    if entry is None:
        return None
    plan = entry[3]
    outputs = _fast_outputs(entry, plan.m, plan.n, D, device, bias, gelu)
    if outputs is None:
        return None
    D, bias, aux = outputs
    mxfp8_gemm.launch_planned(
        plan,
        entry[2],
        a,
        a_scale,
        b,
        b_scale,
        D,
        bias,
        aux,
        torch._C._cuda_getCurrentRawStream(device),
        # As the HipKittens MXFP8 GEMM, pack the scales into TE's GEMM workspace if it fits.
        workspace if workspace is not None and ws_size >= plan.packed_bytes else None,
    )
    return D, None, aux, None


# Planned gfx950 tensor-wise FP8 GEMMs by call signature (see _fast_fp8_gfx950), as
# _FAST_PLANS_GFX950.
_FAST_FP8_PLANS_GFX950 = {}


def _new_fast_fp8_plan_gfx950(key, a_kernel_dtype, b_kernel_dtype):
    """Plan the gfx950 FP8 GEMM of call signature `key` as _run_fp8 would run it; None if
    te_generic_gemm_flydsl has to handle such calls (unsupported, or an error to raise)."""
    a_shape, b_shape = key[:2]
    transa, transb, output_dtype, has_bias, gelu, device = key[6:8] + key[10:]
    if _fp8_debug_enabled() or get_device_compute_capability() != (9, 5):
        return None
    out_dtype = _GFX950_OUTPUT_DTYPES.get(output_dtype)
    if (
        out_dtype is None
        or a_kernel_dtype is None
        or b_kernel_dtype is None
        or len(a_shape) < 2
        or len(b_shape) < 2
    ):
        _FAST_FP8_PLANS_GFX950[key] = None
        return None
    # As in _run_fp8: kernel a <- TE B, b <- TE A; rowwise payloads (_data) are flattened to
    # [outer, K], columnwise ones (_transpose) to [K-major leading dim, rest].
    a2 = (a_shape[0], _product(a_shape[1:])) if transb else (_product(a_shape[:-1]), a_shape[-1])
    b2 = (_product(b_shape[:-1]), b_shape[-1]) if transa else (b_shape[0], _product(b_shape[1:]))
    try:
        plan = fp8_gemm.plan_gemm(
            a2,
            a_kernel_dtype,
            b2,
            b_kernel_dtype,
            out_dtype,
            epilogue=_GFX950_EPILOGUES[(has_bias, gelu)],
        )
    except (FlyDSLUnsupportedError, ValueError, TypeError):
        plan = None
    if plan is None:
        _FAST_FP8_PLANS_GFX950[key] = None
        return None
    # _run_fp8's output shape: [M, N] for NT, else B._data's (a's) leading dimensions and N.
    output_shape = torch.Size((plan.m, plan.n) if transb else (*a_shape[:-1], plan.n))
    if _product(output_shape) != plan.m * plan.n:
        _FAST_FP8_PLANS_GFX950[key] = None
        return None
    entry = (out_dtype, output_shape, torch.device("cuda", device), plan)
    _FAST_FP8_PLANS_GFX950[key] = entry
    return entry


def _fast_fp8_gfx950(A, transa, B, transb, D, output_dtype, bias, gelu):
    """fast_gemm_gfx950 for tensor-wise FP8 operands."""
    # Kernel a <- TE B, b <- TE A; columnwise operands are the materialized transposes (see
    # _select_fp8_storage_for_layout).
    if transb:
        if B._transpose is None or B._transpose_invalid:
            return None
        a = B._transpose
    else:
        a = B._data
    if transa:
        b = A._data
    else:
        if A._transpose is None or A._transpose_invalid:
            return None
        b = A._transpose
    a_scale, b_scale = B._scale_inv, A._scale_inv
    if a is None or b is None or a_scale is None or b_scale is None:
        return None
    if not (a.is_contiguous() and b.is_contiguous()):
        return None
    if a_scale.dtype is not torch.float32 or b_scale.dtype is not torch.float32:
        return None
    device = a.get_device()
    if (
        b.get_device() != device
        or a_scale.get_device() != device
        or b_scale.get_device() != device
        or reserved_cus(device)
    ):
        return None
    key = (
        a.shape,
        b.shape,
        a_scale.shape,
        b_scale.shape,
        a.dtype,
        b.dtype,
        bool(transa),
        bool(transb),
        A._fp8_dtype,
        B._fp8_dtype,
        output_dtype,
        bias is not None,
        bool(gelu),
        device,
    )
    entry = _FAST_FP8_PLANS_GFX950.get(key, False)
    if entry is False:
        if a_scale.numel() != 1 or b_scale.numel() != 1:
            _FAST_FP8_PLANS_GFX950[key] = None
            return None
        # _run_fp8 reinterprets uint8 payloads as the TE FP8 dtype and takes others as they are.
        entry = _new_fast_fp8_plan_gfx950(
            key,
            _GFX950_FP8_DTYPES.get(B._fp8_dtype) if a.dtype == torch.uint8 else a.dtype,
            _GFX950_FP8_DTYPES.get(A._fp8_dtype) if b.dtype == torch.uint8 else b.dtype,
        )
    if entry is None:
        return None
    plan = entry[3]
    outputs = _fast_outputs(entry, plan.m, plan.n, D, device, bias, gelu)
    if outputs is None:
        return None
    D, bias, aux = outputs
    fp8_gemm.launch_planned(
        plan, a, a_scale, b, b_scale, D, bias, aux, torch._C._cuda_getCurrentRawStream(device)
    )
    return D, None, aux, None


# By input dtype; as te_generic_gemm_flydsl, the output dtype defaults to the input dtype.
_GFX950_HALF_OUTPUT_DTYPES = {
    torch.bfloat16: {**_GFX950_OUTPUT_DTYPES, None: torch.bfloat16},
    torch.float16: _GFX950_OUTPUT_DTYPES,
}
# Planned gfx950 BF16 / FP16 GEMMs by call signature (see _fast_half_gfx950), as
# _FAST_PLANS_GFX950.
_FAST_HALF_PLANS_GFX950 = {}


def _new_fast_half_plan_gfx950(key):
    """Plan the gfx950 BF16 / FP16 GEMM of call signature `key` as _run_bf16_gemm /
    _run_fp16_gemm would run it; None if te_generic_gemm_flydsl has to handle such calls
    (unsupported, or an error to raise)."""
    A_shape, B_shape, dtype, transa, transb, output_dtype, has_bias, gelu, device = key
    if get_device_compute_capability() != (9, 5):
        return None
    out_dtype = _GFX950_HALF_OUTPUT_DTYPES[dtype].get(output_dtype)
    if out_dtype is None or len(A_shape) < 2 or len(B_shape) < 2:
        _FAST_HALF_PLANS_GFX950[key] = None
        return None
    layout = "TN" if transa else ("NT" if transb else "NN")
    # As in _run_bf16_gemm: kernel a <- TE B, b <- TE A, leading dimensions flattened.
    try:
        plan = half_prec_gemm.plan_gemm(
            (_product(B_shape[:-1]), B_shape[-1]),
            (_product(A_shape[:-1]), A_shape[-1]),
            dtype,
            out_dtype,
            layout=layout,
            epilogue=_GFX950_EPILOGUES[(has_bias, gelu)],
        )
        output_shape = _get_gemm_output_shape(A_shape, transa, B_shape, transb)
    except (FlyDSLUnsupportedError, ValueError, TypeError):
        plan = None
    if plan is None or _product(output_shape) != plan.m * plan.n:
        _FAST_HALF_PLANS_GFX950[key] = None
        return None
    entry = (out_dtype, output_shape, torch.device("cuda", device), plan)
    _FAST_HALF_PLANS_GFX950[key] = entry
    return entry


def _fast_half_gfx950(A, transa, B, transb, D, output_dtype, bias, gelu):
    """fast_gemm_gfx950 for BF16 / FP16 tensors."""
    dtype = A.dtype
    if (dtype is not torch.bfloat16 and dtype is not torch.float16) or B.dtype is not dtype:
        return None
    if not (A.is_contiguous() and B.is_contiguous()):
        return None
    device = A.get_device()
    if device < 0 or B.get_device() != device or reserved_cus(device):
        return None
    key = (
        A.shape,
        B.shape,
        dtype,
        bool(transa),
        bool(transb),
        output_dtype,
        bias is not None,
        bool(gelu),
        device,
    )
    entry = _FAST_HALF_PLANS_GFX950.get(key, False)
    if entry is False:
        entry = _new_fast_half_plan_gfx950(key)
    if entry is None:
        return None
    plan = entry[3]
    outputs = _fast_outputs(entry, plan.m, plan.n, D, device, bias, gelu, exact_shape=True)
    if outputs is None:
        return None
    D, bias, aux = outputs
    # Kernel a <- TE B, b <- TE A.
    half_prec_gemm.launch_planned(
        plan, B, A, D, bias, aux, torch._C._cuda_getCurrentRawStream(device)
    )
    return D, None, aux, None


def _run_mxfp8(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
    bias=None,
    gelu=False,
):
    """Dispatch MXFP8 through exact TN/NN/NT physical contracts.

    TE owns BLAS-shaped operands. After the usual ownership swap, FlyDSL
    kernels consume the selected backing directly:

        TN: a = B.rowwise      [M, K]
            b = A.rowwise      [N, K]

        NN: a = B.rowwise      [M, K]
            b = A.columnwise   [K, N]

        NT: a = B.columnwise   [K, M]
            b = A.columnwise   [K, N]

    MXFP8 rowwise and columnwise payloads retain the same logical row-major
    shape. Columnwise selection changes the quantization axis; the specialized
    NN/NT kernels provide the required transpose-read semantics.
    """
    a_fp8_dtype = getattr(A, "_fp8_dtype", None)
    b_fp8_dtype = getattr(B, "_fp8_dtype", None)
    supported_fp8_dtypes = (
        tex.DType.kFloat8E4M3,
        tex.DType.kFloat8E5M2,
    )
    if a_fp8_dtype not in supported_fp8_dtypes or b_fp8_dtype not in supported_fp8_dtypes:
        raise FlyDSLUnsupportedError(
            "FlyDSL MXFP8 supports E4M3 and E5M2 independently for A/B; "
            f"got A={a_fp8_dtype} and B={b_fp8_dtype}"
        )

    layout = f"{'T' if transa else 'N'}{'T' if transb else 'N'}"
    dispatch = {
        (True, False): "TN",
        (False, False): "NN",
        (False, True): "NT",
    }
    try:
        kernel_layout = dispatch[(bool(transa), bool(transb))]
    except KeyError as exc:
        raise FlyDSLUnsupportedError(
            "FlyDSL GEMM does not support transa=True, transb=True (TT)"
        ) from exc

    if _mxfp8_debug_enabled():
        _mxfp8_debug(
            f"entry: layout={layout}, common_kernel="
            f"{mxfp8_matmul.__module__}.{mxfp8_matmul.__name__}, "
            f"A_type={type(A).__name__}, B_type={type(B).__name__}, "
            f"D_provided={D is not None}"
        )

    # Resolve public shapes from actual payload tensors. Never access
    # MXFP8TensorStorage.shape: the storage wrapper has no such attribute.
    A_logical_shape = _mxfp8_logical_shape(A, "A")
    B_logical_shape = _mxfp8_logical_shape(B, "B")

    # Match TE/C++ MXFP8 representation selection exactly:
    #   A: transa=True  -> rowwise;  transa=False -> columnwise
    #   B: transb=False -> rowwise;  transb=True  -> columnwise
    A_source_colwise = not bool(transa)
    B_source_colwise = bool(transb)

    A_data, A_scale = _select_mxfp8_data_and_scale(
        A,
        will_transpose=A_source_colwise,
        name="A",
    )
    B_data, B_scale = _select_mxfp8_data_and_scale(
        B,
        will_transpose=B_source_colwise,
        name="B",
    )

    # Both MXFP8 payload orientations are stored row-major with the original
    # logical shape. Flatten leading dimensions only; do not transpose or
    # materialize selected columnwise payloads.
    A_data = _flatten_rowwise(A_data, "A MXFP8 payload")
    B_data = _flatten_rowwise(B_data, "B MXFP8 payload")

    if A_data.dtype == torch.uint8:
        A_data = reinterpret_as_fp8_tensor(A_data, a_fp8_dtype)
    if B_data.dtype == torch.uint8:
        B_data = reinterpret_as_fp8_tensor(B_data, b_fp8_dtype)

    A_scale = _flatten_mxfp8_scale(
        A_scale,
        "A",
        source_colwise=A_source_colwise,
    )
    B_scale = _flatten_mxfp8_scale(
        B_scale,
        "B",
        source_colwise=B_source_colwise,
    )

    # Kernel operand ownership is always swapped relative to TE:
    #   kernel a <- TE B
    #   kernel b <- TE A
    if kernel_layout == "TN":
        # Selected rowwise backings already match the TN normal-read contract:
        #   a [M,K], b [N,K]
        a_flydsl = B_data
        b_flydsl = A_data
        a_scale = B_scale
        b_scale = A_scale

        m, k = a_flydsl.shape
        n, kb = b_flydsl.shape
        expected_a_scale = (m, k // 32)
        expected_b_scale = (n, k // 32)

    elif kernel_layout == "NN":
        # A's columnwise MXFP8 payload is still row-major in its original
        # shape, which is exactly the NN kernel's K-major [K,N] source.
        a_flydsl = B_data
        b_flydsl = A_data
        a_scale = B_scale
        b_scale = A_scale

        m, k = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a_scale = (m, k // 32)
        expected_b_scale = (k // 32, n)

    else:
        # Both selected columnwise payloads directly satisfy the NT kernel's
        # K-major contracts without tensor transposes or copies.
        a_flydsl = B_data
        b_flydsl = A_data
        a_scale = B_scale
        b_scale = A_scale

        k, m = a_flydsl.shape
        kb, n = b_flydsl.shape
        expected_a_scale = (k // 32, m)
        expected_b_scale = (k // 32, n)

    if kb != k:
        raise FlyDSLUnsupportedError(
            f"FlyDSL MXFP8 {layout} selected incompatible payloads: "
            f"a={tuple(a_flydsl.shape)} and b={tuple(b_flydsl.shape)}"
        )

    if a_flydsl.device != b_flydsl.device:
        raise ValueError(
            f"FlyDSL MXFP8 {layout} operands must be on the same device, got "
            f"{a_flydsl.device} and {b_flydsl.device}"
        )

    if k % 32 != 0:
        raise FlyDSLUnsupportedError(f"K={k} must be divisible by MXFP8 scale group size 32")

    if tuple(a_scale.shape) != expected_a_scale:
        raise ValueError(
            f"FlyDSL MXFP8 {layout} a_scale shape "
            f"{tuple(a_scale.shape)} != expected {expected_a_scale}"
        )
    if tuple(b_scale.shape) != expected_b_scale:
        raise ValueError(
            f"FlyDSL MXFP8 {layout} b_scale shape "
            f"{tuple(b_scale.shape)} != expected {expected_b_scale}"
        )
    if a_scale.dtype != torch.uint8 or b_scale.dtype != torch.uint8:
        raise TypeError("FlyDSL MXFP8 expects raw E8M0 scales as torch.uint8")

    # Derive the public result shape from payload shapes, not storage wrappers.
    if D is not None:
        output_shape = torch.Size(D.shape)
    else:
        output_shape = _get_gemm_output_shape(
            A_logical_shape,
            transa,
            B_logical_shape,
            transb,
        )
    if _product(output_shape) != m * n:
        raise FlyDSLUnsupportedError(
            f"FlyDSL MXFP8 {layout} logical output shape "
            f"{tuple(output_shape)} does not match kernel output {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=output_shape,
        dtype=output_dtype,
        device=a_flydsl.device,
        backend_name=f"MXFP8 {kernel_layout}",
    )

    if _mxfp8_debug_enabled():
        _mxfp8_debug(
            f"dispatch layout={layout}: "
            f"a={tuple(a_flydsl.shape)}, stride={tuple(a_flydsl.stride())}; "
            f"b={tuple(b_flydsl.shape)}, stride={tuple(b_flydsl.stride())}; "
            f"a_scale={tuple(a_scale.shape)}; "
            f"b_scale={tuple(b_scale.shape)}; "
            f"M={m}, N={n}, K={k}"
        )

    epilogue, bias_arg = _resolve_epilogue(bias, n, gelu=gelu)
    # GELU_AUX modes emit a pre-activation aux output (M x N, output dtype)
    # for the backward pass; the wrapper allocates it and the kernel fills it
    # in place. Return it so the dispatcher can hand it back as gelu_input.
    aux = torch.empty_like(D) if gelu else None
    mxfp8_matmul(
        a_flydsl,
        a_scale,
        b_flydsl,
        b_scale,
        D.view(m, n),
        layout=kernel_layout,
        epilogue=epilogue,
        bias=bias_arg,
        aux=aux.view(m, n) if aux is not None else None,
    )
    return D, aux


def _select_mxfp4_storage_for_layout(A, transa, B, transb):
    """Select TE MXFP4 data and scales for a layout."""

    def select(t, rowwise, name):
        orientation = "rowwise" if rowwise else "columnwise"
        data = t._rowwise_data if rowwise else t._columnwise_data
        scale = t._rowwise_scale_inv if rowwise else t._columnwise_scale_inv
        if data is None or scale is None:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP4 requires existing {name} {orientation} data and scales"
            )
        if t._shuffle_rowwise_data if rowwise else t._shuffle_columnwise_data:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP4 requires plain FP4 data; {name} {orientation} data is shuffled"
            )
        if t._with_gemm_swizzled_scales:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP4 requires plain E8M0 scales; {name} scales are GEMM-swizzled"
            )
        if t._fp4_dtype != tex.DType.kFloat4E2M1:
            raise FlyDSLUnsupportedError(f"FlyDSL MXFP4 requires E2M1 {name}, got {t._fp4_dtype}")
        flatten = _flatten_rowwise if rowwise else _flatten_columnwise
        return flatten(data.view(torch.uint8), f"{name}.{orientation}"), scale, data

    A_data, A_scale, _ = select(A, bool(transa), "A")
    B_data, B_scale, B_payload = select(B, not bool(transb), "B")
    return A_data, A_scale, B_data, B_scale, B_payload


def _run_mxfp4(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
):
    """Dispatch MXFP4 (gfx1250) through the single TN kernel for TN/NN/NT."""
    layout = f"{'T' if transa else 'N'}{'T' if transb else 'N'}"
    A_data, A_scale, B_data, B_scale, B_payload = _select_mxfp4_storage_for_layout(
        A, transa, B, transb
    )

    # Kernel operand ownership is always swapped relative to TE
    a_flydsl, a_scale = B_data, B_scale
    b_flydsl, b_scale = A_data, A_scale
    m, n = a_flydsl.shape[0], b_flydsl.shape[0]
    if a_flydsl.shape[1] != b_flydsl.shape[1]:
        raise FlyDSLUnsupportedError(
            f"FlyDSL MXFP4 {layout} selected incompatible payloads: "
            f"a={tuple(a_flydsl.shape)} and b={tuple(b_flydsl.shape)}"
        )
    if a_flydsl.device != b_flydsl.device:
        raise ValueError(
            f"FlyDSL MXFP4 {layout} operands must be on the same device, got "
            f"{a_flydsl.device} and {b_flydsl.device}"
        )

    if D is not None:
        output_shape = torch.Size(D.shape)
    elif transb:
        output_shape = torch.Size((m, n))
    else:
        output_shape = torch.Size((*B_payload.shape[:-1], n))
    if _product(output_shape) != m * n:
        raise FlyDSLUnsupportedError(
            f"FlyDSL MXFP4 {layout} logical output shape "
            f"{tuple(output_shape)} does not match kernel output {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=output_shape,
        dtype=output_dtype,
        device=a_flydsl.device,
        backend_name=f"MXFP4 {layout}",
    )
    mxfp4_matmul(a_flydsl, a_scale, b_flydsl, b_scale, D.view(m, n))
    return D


def _select_fp8_storage_for_layout(A, transa, B, transb):
    """Select existing TE FP8 backings and normalize to one core contract.

    Tensor-wise FP8 columnwise storage is a materialized transpose, unlike
    MXFP8 columnwise storage, which denotes a different quantization direction.

    After selecting the required TE backing and swapping BLAS operand ownership,
    every supported layout produces the same kernel-visible operands:

        TN: B._data      [M,K], A._data      [N,K]
        NN: B._data      [M,K], A._transpose [N,K]
        NT: B._transpose [M,K], A._transpose [N,K]

    No kernel-side transpose, transpose staging, or transpose-read is needed.
    """
    layout = (bool(transa), bool(transb))

    if layout == (True, False):  # TN
        A_payload = _get_fp8_rowwise_payload(A, "A")
        A_storage = "A._data"
        A_data = _flatten_rowwise(A_payload, A_storage)

        B_payload = _get_fp8_rowwise_payload(B, "B")
        B_storage = "B._data"
        B_data = _flatten_rowwise(B_payload, B_storage)

    elif layout == (False, False):  # NN
        A_payload = _get_fp8_columnwise_payload(A, "A")
        A_storage = "A._transpose"
        A_data = _flatten_columnwise(A_payload, A_storage)

        B_payload = _get_fp8_rowwise_payload(B, "B")
        B_storage = "B._data"
        B_data = _flatten_rowwise(B_payload, B_storage)

    elif layout == (False, True):  # NT / dW
        # Both selected transpose allocations are already materialized
        # row-major [outer,K] backings for the normalized common core.
        A_payload = _get_fp8_columnwise_payload(A, "A")
        A_storage = "A._transpose"
        A_data = _flatten_columnwise(A_payload, A_storage)

        B_payload = _get_fp8_columnwise_payload(B, "B")
        B_storage = "B._transpose"
        B_data = _flatten_columnwise(B_payload, B_storage)

    else:
        raise FlyDSLUnsupportedError("FlyDSL GEMM does not support transa=True, transb=True (TT)")

    return (
        A_data,
        A_storage,
        torch.Size(A_payload.shape),
        B_data,
        B_storage,
        torch.Size(B_payload.shape),
    )


def _run_fp8(
    A,
    transa,
    B,
    transb,
    D,
    *,
    output_dtype: torch.dtype,
    bias=None,
    gelu=False,
):
    """Normalize tensor-wise FP8 storage and invoke the common FP8 core."""
    supported_fp8_dtypes = (
        tex.DType.kFloat8E4M3,
        tex.DType.kFloat8E5M2,
    )
    a_fp8_dtype = getattr(A, "_fp8_dtype", None)
    b_fp8_dtype = getattr(B, "_fp8_dtype", None)
    if a_fp8_dtype not in supported_fp8_dtypes or b_fp8_dtype not in supported_fp8_dtypes:
        raise FlyDSLUnsupportedError(
            "FlyDSL FP8 supports E4M3 and E5M2 independently for A/B; "
            f"got A={a_fp8_dtype} and B={b_fp8_dtype}"
        )

    A_scale_inv = getattr(A, "_scale_inv", None)
    B_scale_inv = getattr(B, "_scale_inv", None)
    for name, scale in (
        ("A._scale_inv", A_scale_inv),
        ("B._scale_inv", B_scale_inv),
    ):
        if not isinstance(scale, torch.Tensor):
            raise FlyDSLUnsupportedError(f"{name} is not populated")
        if scale.dtype != torch.float32 or scale.numel() != 1:
            raise FlyDSLUnsupportedError(
                f"{name} must contain exactly one FP32 tensor-wise inverse "
                f"scale, got dtype={scale.dtype}, shape={tuple(scale.shape)}"
            )

    layout = f"{'T' if transa else 'N'}{'T' if transb else 'N'}"

    (
        A_data,
        A_storage,
        A_payload_shape,
        B_data,
        B_storage,
        B_payload_shape,
    ) = _select_fp8_storage_for_layout(
        A,
        bool(transa),
        B,
        bool(transb),
    )

    _validate_fp8_kernel_operands(
        A_data,
        B_data,
        layout=layout,
        a_storage=A_storage,
        b_storage=B_storage,
    )

    a_scale = B_scale_inv
    b_scale = A_scale_inv

    # Storage selection is layout-specific; execution is not. Tensor-wise FP8
    # transpose backing is already a materialized row-major transpose, so all
    # supported layouts normalize to the common [M,K] x [N,K] core contract.
    matmul = fp8_matmul
    kernel_layout = "common"

    a_flydsl = B_data
    b_flydsl = A_data

    m, k = a_flydsl.shape
    n, kb = b_flydsl.shape

    if not a_flydsl.is_contiguous() or not b_flydsl.is_contiguous():
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 {layout} kernel contract requires contiguous final "
            f"operands, got a={tuple(a_flydsl.shape)} "
            f"stride={tuple(a_flydsl.stride())} and "
            f"b={tuple(b_flydsl.shape)} stride={tuple(b_flydsl.stride())}"
        )

    if kb != k:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 {layout} selected incompatible physical backings: "
            f"{B_storage}={tuple(B_data.shape)} and "
            f"{A_storage}={tuple(A_data.shape)}; "
            f"kernel operands are {tuple(a_flydsl.shape)} and "
            f"{tuple(b_flydsl.shape)}"
        )

    if D is not None:
        logical_output_shape = torch.Size(D.shape)
    elif layout in ("TN", "NN"):
        logical_output_shape = torch.Size((*B_payload_shape[:-1], n))
    else:
        logical_output_shape = torch.Size((m, n))
    if _product(logical_output_shape) != m * n:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 {layout} logical output shape "
            f"{tuple(logical_output_shape)} does not match kernel output "
            f"shape {(m, n)}"
        )

    D = _validate_or_allocate_output(
        D,
        shape=logical_output_shape,
        dtype=output_dtype,
        device=a_flydsl.device,
        backend_name=f"FP8 {layout} via {kernel_layout} core",
    )

    _fp8_debug(
        f"dispatch entry: transa={bool(transa)}, transb={bool(transb)}, "
        f"layout={layout}, normalized_core={matmul.__module__}.{matmul.__name__}"
    )
    _fp8_debug(f"selected TE storage: A={A_storage}, B={B_storage}")
    _fp8_tensor_debug(f"selected/{A_storage}", A_data)
    _fp8_tensor_debug(f"selected/{B_storage}", B_data)
    _fp8_tensor_debug("a_flydsl", a_flydsl)
    _fp8_tensor_debug("b_flydsl", b_flydsl)
    _fp8_scale_debug("a_scale", a_scale)
    _fp8_scale_debug("b_scale", b_scale)
    _fp8_debug(f"derived M={m}, N={n}, K={k}")
    _fp8_tensor_debug("output/D", D)

    epilogue, bias_arg = _resolve_epilogue(bias, n, gelu=gelu)
    aux = torch.empty_like(D) if gelu else None
    matmul(
        a_flydsl,
        a_scale,
        b_flydsl,
        b_scale,
        D.view(m, n),
        epilogue=epilogue,
        bias=bias_arg,
        aux=aux.view(m, n) if aux is not None else None,
    )
    return D, aux


def te_generic_gemm_flydsl(
    A,
    transa,
    B,
    transb,
    D,
    quantizer,
    output_dtype,
    bias=None,
    bias_type=None,
    gelu=False,
    gelu_in=None,
    grad=False,
    workspace=None,
    workspaceSize=0,
    accumulate=False,
    use_split_accumulator=False,
    comm_overlap=None,
    comm_type=None,
    extra_output=None,
    bulk_overlap=False,
    alpha=1.0,
    beta=0.0,
):
    """Run a supported FlyDSL GEMM through TE's generic GEMM interface.

    Supported layouts:
      - TN: transa=True,  transb=False
      - NN: transa=False, transb=False
      - NT: transa=False, transb=True

    TT is intentionally rejected.

    Supported dtypes:
      - MXFP4 E2M1 A/B (gfx1250) with FP16, BF16, or FP32 output
      - MXFP8 E4M3/E5M2 A/B combinations with FP16, BF16, or FP32 output; on gfx1250 also
        accumulation (alpha/beta) and forward bias / GELU epilogues
      - tensor-wise E4M3/E5M2 FP8 A/B combinations with FP16, BF16, or FP32 output
      - BF16 input with FP16, BF16, or FP32 output
      - FP16 input with FP16, BF16, or FP32 output
      - FP32 input with FP32 output
    """
    # These are hints or unused given the epilogue/dtype guards below: gelu_in is only for
    # DGELU (rejected), FlyDSL has no split-accumulator path, and only gfx1250 MXFP8 uses
    # bias_type (GELU input dtype) and the workspace (split-K partial sums).
    del gelu_in
    del workspaceSize
    del use_split_accumulator

    # Comm+GEMM overlap (tensor-parallel) is not implemented. These carry real
    # side effects -- extra_output is the reduce-scatter destination -- so they
    # must be rejected, not dropped: silently discarding them would no-op the
    # collective and return wrong results. Raise FlyDSLUnsupportedError so
    # general_gemm falls back to the C++ backend.
    if (
        comm_overlap is not None
        or comm_type is not None
        or extra_output is not None
        or bulk_overlap
    ):
        raise FlyDSLUnsupportedError("FlyDSL GEMM does not support comm+GEMM overlap")

    on_gfx1250 = get_device_compute_capability() == (12, 5)
    if on_gfx1250 and isinstance(A, _MXFP8Storage) and isinstance(B, _MXFP8Storage):
        # The common gfx1250 case, without _classify_input's per-call imports (an MXFP8Tensor is
        # an MXFP8TensorStorage).
        a_kind = b_kind = "mxfp8"
    else:
        a_kind, _ = _classify_input(A)
        b_kind, _ = _classify_input(B)

    if transa and transb:
        raise FlyDSLUnsupportedError("FlyDSL GEMM does not support transa=True, transb=True (TT)")

    if on_gfx1250 and (a_kind == "mxfp8" or b_kind == "mxfp8"):
        if a_kind != b_kind:
            raise ValueError("Mixed MXFP8 and non-MXFP8 FlyDSL GEMM inputs are not supported")
        if quantizer is not None:
            raise FlyDSLUnsupportedError("FlyDSL GEMM output quantization is not implemented")
        if grad and bias is not None and bias.numel() != 0:
            raise FlyDSLUnsupportedError(
                "FlyDSL GEMM fused bias gradient (BGRADB) is not implemented"
            )
        if gelu and grad:
            raise FlyDSLUnsupportedError(
                "FlyDSL GEMM fused GELU gradient (DGELU) is not implemented"
            )
        if output_dtype not in _GFX1250_OUTPUT_DTYPES:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP8 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )
        D, gelu_input = _run_mxfp8_gfx1250(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=_GFX1250_OUTPUT_DTYPES[output_dtype],
            bias=bias,
            gelu=gelu,
            gelu_dtype=bias_type,
            alpha=alpha,
            beta=beta if beta is not None else (1.0 if accumulate else 0.0),
            workspace=workspace,
        )
        return D, None, gelu_input, None

    _validate_common_epilogue(
        quantizer=quantizer,
        bias=bias,
        gelu=gelu,
        grad=grad,
        accumulate=accumulate,
        alpha=alpha,
        beta=beta,
    )

    if a_kind == "mxfp4" or b_kind == "mxfp4":
        if a_kind != b_kind:
            raise ValueError("Mixed MXFP4 and non-MXFP4 FlyDSL GEMM inputs are not supported")
        if bias is not None:
            raise FlyDSLUnsupportedError("FlyDSL MXFP4 GEMM fused bias is not implemented")
        if gelu:
            raise FlyDSLUnsupportedError("FlyDSL MXFP4 GEMM fused GELU is not implemented")

        mxfp4_output_dtypes = {
            None: torch.bfloat16,
            tex.DType.kFloat16: torch.float16,
            tex.DType.kBFloat16: torch.bfloat16,
            tex.DType.kFloat32: torch.float32,
        }
        if output_dtype not in mxfp4_output_dtypes:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP4 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )

        D = _run_mxfp4(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=mxfp4_output_dtypes[output_dtype],
        )
        return D, None, None, None

    if on_gfx1250:
        raise FlyDSLUnsupportedError(
            f"FlyDSL GEMM on gfx1250 supports MXFP4 and MXFP8 only, got {a_kind} and"
            f" {b_kind} operands"
        )

    if a_kind == "mxfp8" or b_kind == "mxfp8":
        # Validate both are MXFP8
        if a_kind != b_kind:
            raise ValueError("Mixed MXFP8 and non-MXFP8 FlyDSL GEMM inputs are not supported")

        # Sanity: both operands must have at least one pre-quantized copy.
        if (
            getattr(A, "_rowwise_data", None) is None
            and getattr(A, "_columnwise_data", None) is None
        ):
            raise RuntimeError("MXFP8Tensor has neither rowwise nor columnwise data")
        if (
            getattr(B, "_rowwise_data", None) is None
            and getattr(B, "_columnwise_data", None) is None
        ):
            raise RuntimeError("MXFP8Tensor has neither rowwise nor columnwise data")

        mxfp8_output_dtypes = {
            None: torch.float16,
            tex.DType.kFloat16: torch.float16,
            tex.DType.kBFloat16: torch.bfloat16,
            tex.DType.kFloat32: torch.float32,
        }
        if output_dtype not in mxfp8_output_dtypes:
            raise FlyDSLUnsupportedError(
                f"FlyDSL MXFP8 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )

        D, gelu_input = _run_mxfp8(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=mxfp8_output_dtypes[output_dtype],
            bias=bias,
            gelu=gelu,
        )
        return D, None, gelu_input, None

    if a_kind == "fp8" or b_kind == "fp8":
        if a_kind != b_kind:
            raise ValueError("Mixed regular FP8 and non-FP8 FlyDSL GEMM inputs are not supported")

        fp8_output_dtypes = {
            None: torch.float16,
            tex.DType.kFloat16: torch.float16,
            tex.DType.kBFloat16: torch.bfloat16,
            tex.DType.kFloat32: torch.float32,
        }
        if output_dtype not in fp8_output_dtypes:
            raise FlyDSLUnsupportedError(
                f"FlyDSL tensor-wise FP8 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )

        D, gelu_input = _run_fp8(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=fp8_output_dtypes[output_dtype],
            bias=bias,
            gelu=gelu,
        )
        return D, None, gelu_input, None

    if a_kind != "regular" or b_kind != "regular":
        raise TypeError(
            f"Unsupported FlyDSL GEMM operand types: {type(A).__name__} and {type(B).__name__}"
        )
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("FlyDSL regular GEMM expects plain torch.Tensor operands")

    if A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16:
        bf16_output_dtypes = {
            None: torch.bfloat16,
            tex.DType.kFloat16: torch.float16,
            tex.DType.kBFloat16: torch.bfloat16,
            tex.DType.kFloat32: torch.float32,
        }
        if output_dtype not in bf16_output_dtypes:
            raise FlyDSLUnsupportedError(
                f"FlyDSL BF16 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )
        D, gelu_input = _run_bf16_gemm(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=bf16_output_dtypes[output_dtype],
            bias=bias,
            gelu=gelu,
        )
        return D, None, gelu_input, None

    if A.dtype == torch.float16 and B.dtype == torch.float16:
        fp16_output_dtypes = {
            None: torch.float16,
            tex.DType.kFloat16: torch.float16,
            tex.DType.kBFloat16: torch.bfloat16,
            tex.DType.kFloat32: torch.float32,
        }
        if output_dtype not in fp16_output_dtypes:
            raise FlyDSLUnsupportedError(
                f"FlyDSL FP16 supports FP16, BF16, or FP32 output, got {output_dtype}"
            )
        D, gelu_input = _run_fp16_gemm(
            A,
            transa,
            B,
            transb,
            D,
            output_dtype=fp16_output_dtypes[output_dtype],
            bias=bias,
            gelu=gelu,
        )
        return D, None, gelu_input, None

    if A.dtype == torch.float32 and B.dtype == torch.float32:
        if output_dtype not in (None, tex.DType.kFloat32):
            raise FlyDSLUnsupportedError(
                f"FlyDSL FP32 currently supports only FP32 output, got {output_dtype}"
            )
        D, gelu_input = _run_fp32_gemm(
            A,
            transa,
            B,
            transb,
            D,
            bias=bias,
            gelu=gelu,
        )
        return D, None, gelu_input, None

    raise FlyDSLUnsupportedError(
        "FlyDSL GEMM currently supports only MXFP8, tensor-wise E4M3 FP8, "
        "BF16, FP16, or FP32 inputs; "
        f"got A={A.dtype} and B={B.dtype}"
    )
