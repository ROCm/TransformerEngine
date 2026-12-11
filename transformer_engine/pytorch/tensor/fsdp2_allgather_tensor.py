#!/usr/bin/python3
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""FSDP2 all-gather wrapper tensor for FP8/MXFP8 parameter transport."""
# pylint: disable=missing-function-docstring

from typing import Any, Optional, Tuple, cast

import torch
from torch import nn
import torch.utils._pytree as pytree

from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

_ops_to_preserve_subclass = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class FSDPAGTensor(torch.Tensor):
    """A wrapper subclass for stateful FSDP transport"""

    @staticmethod
    def __new__(cls, elem: torch.Tensor, **kwargs):
        # Build an "empty" wrapper with the same meta as elem
        return torch.Tensor._make_wrapper_subclass(
            cls,
            elem.size(),
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
            dtype=elem.dtype,
            layout=elem.layout,
            requires_grad=elem.requires_grad,
            device=elem.device,
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        module: nn.Module,
        fp8_meta_index: str,
        keep_fp8_weight_transpose_cache: bool,
    ):
        # The underlying tensor
        self._data = tensor
        # Where quantizers are present
        self._module = module
        # Which quantizer to use within module.quantizers["scaling_fwd"][idx]
        self._fp8_meta_index = fp8_meta_index
        # Disable or enable transpose cache for fp8 weights
        self._keep_fp8_weight_transpose_cache = keep_fp8_weight_transpose_cache

    @property
    def data(self) -> torch.Tensor:
        return self._data.detach()

    def __repr__(self):
        """String form for debugging."""
        return (
            f"FSDPAGTensor("
            f"elem={self._data}, "
            f"module={self._module.__class__.__name__}, "
            f"fp8_meta_index={self._fp8_meta_index})"
        )

    def __tensor_flatten__(self):
        """
        Makes some ops (view/as_strided, etc.) and serialization friendlier for wrapper subclasses.
        Return (names_of_inner_tensors, flatten_spec_metadata).
        """
        # We only carry the one inner tensor.
        # We store (module, fp8_meta_index, keep_fp8_weight_transpose_cache) as metadata to reconstruct.
        return ["_data"], (self._module, self._fp8_meta_index, self._keep_fp8_weight_transpose_cache)

    @staticmethod
    def __tensor_unflatten__(inner_tensors, flatten_spec, _outer_size, _outer_stride):
        module, fp8_meta_index, keep_fp8_weight_transpose_cache = flatten_spec
        return FSDPAGTensor(
            inner_tensors["_data"],
            module=module,
            fp8_meta_index=fp8_meta_index,
            keep_fp8_weight_transpose_cache=keep_fp8_weight_transpose_cache,
        )

    @classmethod
    def __torch_dispatch__(cls, func, _types, args, kwargs=None):
        if kwargs is None:
            kwargs = {}

        # detach
        if func is torch.ops.aten.detach.default:
            t = args[0]
            assert isinstance(t, cls), f"Unexpected detach input type: {type(t)}"
            detached = t._data.detach()
            return cls(
                detached,
                module=t._module,
                fp8_meta_index=t._fp8_meta_index,
                keep_fp8_weight_transpose_cache=t._keep_fp8_weight_transpose_cache,
            )

        # Unwrap only our subclass; capture shared metadata for rewrapping
        meta: Optional[tuple[nn.Module, str, bool]] = None

        def unwrap(x):
            nonlocal meta
            if isinstance(x, cls):
                if meta is None:
                    meta = (x._module, x._fp8_meta_index, x._keep_fp8_weight_transpose_cache)
                return x._data
            return x

        unwrapped_args, unwrapped_kwargs = pytree.tree_map_only(cls, unwrap, (args, kwargs))

        # Run the actual op on internal tensors
        out = func(*unwrapped_args, **unwrapped_kwargs)

        # Rewrap outputs only for ops that need to preserve subclass identity
        if func not in _ops_to_preserve_subclass or meta is None:
            return out

        narrowed_meta = cast(tuple[nn.Module, str, bool], meta)

        def rewrap(x):
            if isinstance(x, torch.Tensor):
                return cls(
                    x,
                    module=narrowed_meta[0],
                    fp8_meta_index=narrowed_meta[1],
                    keep_fp8_weight_transpose_cache=narrowed_meta[2],
                )
            return x

        out = pytree.tree_map_only(torch.Tensor, rewrap, out)
        return out

    # Must return (list_of_tensors_to_all_gather, user_metadata)
    def fsdp_pre_all_gather(self, _mesh):
        """Return sharded FP8/MXFP8 pieces and metadata for FSDP all-gather."""
        # If metadata isn't initialized yet, we can't access the quantizers
        if not self._module.fp8:
            module_class_name = self._module.__class__.__name__
            if "LayerNormMLP" in module_class_name:
                num_gemms = 2
            else:  # Linear, LayerNormLinear, etc.
                num_gemms = 1

            self._module.init_fp8_metadata(num_gemms=num_gemms)
        if not self._module.fp8:
            return (self._data,), (self._data.requires_grad, None)
        # Use the actual data
        base = self._data
        # Access the quantizer using fp8_meta_index
        quantizer = self._module.quantizers["scaling_fwd"][self._fp8_meta_index]
        if not isinstance(quantizer, MXFP8Quantizer) and not self._keep_fp8_weight_transpose_cache:
            quantizer.set_usage(columnwise=False)
        if isinstance(quantizer, Float8CurrentScalingQuantizer):
            quantizer.with_amax_reduction = True
        sharded_fp8_tensor = quantizer(base)
        if isinstance(quantizer, MXFP8Quantizer):
            rowwise_data = sharded_fp8_tensor._rowwise_data if quantizer.rowwise_usage else torch.empty(0, dtype=torch.uint8, device=base.device)
            rowwise_scale_inv = sharded_fp8_tensor._rowwise_scale_inv if quantizer.rowwise_usage else torch.empty(0, dtype=torch.uint8, device=base.device)
            columnwise_data = sharded_fp8_tensor._columnwise_data if quantizer.columnwise_usage else torch.empty(0, dtype=torch.uint8, device=base.device)
            columnwise_scale_inv = sharded_fp8_tensor._columnwise_scale_inv if quantizer.columnwise_usage else torch.empty(0, dtype=torch.uint8, device=base.device)
            return (rowwise_data, rowwise_scale_inv, columnwise_data, columnwise_scale_inv, ), (base.requires_grad, None)
        # Current scaling has no quantizer.scale; pass the tensor's scale_inv to post_all_gather.
        scale_inv = sharded_fp8_tensor._scale_inv if isinstance(quantizer, Float8CurrentScalingQuantizer) else None
        return (sharded_fp8_tensor._data,), (base.requires_grad, scale_inv)

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: Tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: Optional[torch.Tensor] = None,
    ):
        (requires_grad, scale_inv) = metadata
        if not self._module.fp8:
            (data,) = all_gather_outputs
            return data, all_gather_outputs
        # Retrieve the same quantizer you used in pre_all_gather
        quantizer = self._module.quantizers["scaling_fwd"][self._fp8_meta_index]
        shape = None
        if (
            not isinstance(quantizer, MXFP8Quantizer)
            and not self._keep_fp8_weight_transpose_cache
        ):
            quantizer.set_usage(columnwise=False)
        if isinstance(quantizer, MXFP8Quantizer):
            (
                rowwise_data,
                rowwise_scale_inv,
                columnwise_data,
                columnwise_scale_inv,
            ) = all_gather_outputs
            shape = rowwise_data.shape
        else:
            (data,) = all_gather_outputs
            shape = data.shape

        # Construct a new low precision tensor subclass that will wrap the gathered data
        if out is None:
            out = quantizer.make_empty(shape=shape, dtype=param_dtype, requires_grad=requires_grad)

        if isinstance(quantizer, MXFP8Quantizer):
            out._rowwise_data = rowwise_data
            out._rowwise_scale_inv = rowwise_scale_inv
            out._columnwise_data = None if columnwise_data.numel() == 0 else columnwise_data
            out._columnwise_scale_inv =  None if columnwise_scale_inv.numel() == 0 else columnwise_scale_inv
        elif isinstance(quantizer, Float8CurrentScalingQuantizer):
            out._scale_inv = scale_inv
            out._data = data
        else:
            out._scale_inv = 1 / quantizer.scale
            out._data = data
        return out, all_gather_outputs
