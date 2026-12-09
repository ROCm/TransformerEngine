/*************************************************************************
 * This file was modified for portability to AMDGPU
 * Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/recipe.h>

#include <algorithm>
#include <limits>
#include <type_traits>

#include "../cast/fp8/group_amax_fp8.cuh"
#include "../common.h"
#include "../util/logging.h"
#include "../util/vectorized_pointwise.h"
#include "recipe_common.cuh"
#ifdef __HIP_PLATFORM_AMD__
#include "../util/cuda_runtime.h"
#include "../util/system.h"
#include "../cast/core/rocm_tdm_common.cuh"
#endif  //__HIP_PLATFORM_AMD__

namespace transformer_engine {
namespace {

#ifndef __HIP_PLATFORM_AMD__
using bf16__ = __nv_bfloat16;
#else
using bf16__ = __hip_bfloat16;
#endif //__HIP_PLATFORM_AMD__

constexpr int amax_kernel_threads = 512;

<<<<<<< HEAD
#ifdef __HIP_PLATFORM_AMD__

template <int BLOCK_THREADS>
__global__ void amax_final_reduce(const float* __restrict__ block_amax,
                                  float* __restrict__ global_amax,
                                  int num_blocks) {
  float val = 0.f;

  for (int i = threadIdx.x; i < num_blocks; i += BLOCK_THREADS) {
    val = fmaxf(val, block_amax[i]);
  }

  const int warp_id = threadIdx.x / THREADS_PER_WARP;
  const float block_max =
      reduce_max<BLOCK_THREADS / THREADS_PER_WARP>(val, warp_id);

  if (threadIdx.x == 0) {
    *global_amax = block_max;
  }
}

#endif

__launch_bounds__(1) __global__ void zero_amax_kernel(float *amax_ptr, const float *noop_ptr) {
=======
__launch_bounds__(1) __global__
    void zero_amax_kernel(float *rowwise_amax_ptr, float *colwise_amax_ptr, const float *noop_ptr) {
>>>>>>> ef7f51595
  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }
  *rowwise_amax_ptr = 0;
  if (colwise_amax_ptr != nullptr) {
    *colwise_amax_ptr = 0;
  }
}

template <int nvec, bool aligned, typename InputType>
__launch_bounds__(amax_kernel_threads) __global__
<<<<<<< HEAD
    void amax_kernel(const InputType *input, float *amax,
#ifdef __HIP_PLATFORM_AMD__
                     float* __restrict__ block_amax,
#else
                     [[maybe_unused]] void* __restrict__ block_amax,
#endif
                     const size_t N, const size_t num_aligned_elements, const float *noop_ptr) {
=======
    void amax_kernel(const InputType *input, float *amax, float *columnwise_amax, const size_t N,
                     const size_t num_aligned_elements, const float *noop_ptr) {
>>>>>>> ef7f51595
  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }

  VectorizedLoader<InputType, nvec, aligned> loader(input, N);
  InputType max{0.f};
  const int warp_id = threadIdx.x / THREADS_PER_WARP;
  const size_t M = num_aligned_elements;

  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < M; tid += gridDim.x * blockDim.x) {
    loader.load(tid, N);
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
      const InputType val = static_cast<InputType>(loader.separate()[i]);
      __builtin_assume(max >= InputType{0.f});
      if constexpr (std::is_same_v<InputType, bf16__>) {
#ifndef __HIP_PLATFORM_AMD__
#if __CUDA_ARCH__ >= 800
        max = __hmax(__habs(val), max);
#else  // Turing
        max = static_cast<bf16__>(
            fmaxf(fabsf(static_cast<float>(val)), static_cast<float>(max)));
#endif
#else
        max = __hmax(__habs(val), max);
#endif
      } else if constexpr (std::is_same_v<InputType, __half>) {
        max = __hmax(__habs(val), max);
      } else {
        max = fmaxf(fabsf(val), max);
      }
    }
  }

  // Reduce amax over block
  max = reduce_max<amax_kernel_threads / THREADS_PER_WARP>(max, warp_id);
  if (threadIdx.x == 0) {
#ifdef __HIP_PLATFORM_AMD__
    if (block_amax != nullptr) {
      // 2-stage: write per-block result
      block_amax[blockIdx.x] = max;
    } else {
      // Atomic path: directly update global amax
      atomicMaxFloat(amax, max);
    }
#else
    atomicMaxFloat(amax, max);
<<<<<<< HEAD
#endif
=======
    if (columnwise_amax != nullptr) {
      atomicMaxFloat(columnwise_amax, max);
    }
>>>>>>> ef7f51595
  }
}

template <int nvec, typename InputType>
<<<<<<< HEAD
void launch_amax_kernel(const InputType *input, float *amax, const size_t N,
#ifdef __HIP_PLATFORM_AMD__
                        float *block_amax, size_t block_capacity,
#endif
                        const float *noop_ptr, cudaStream_t stream) {
  // Zero out amax so we can update with atomic max
  zero_amax_kernel<<<1, 1, 0, stream>>>(amax, noop_ptr);
=======
void launch_amax_kernel(const InputType *input, float *amax, const size_t N, const float *noop_ptr,
                        cudaStream_t stream, float *columnwise_amax = nullptr) {
  // Zero out amax (and the optional columnwise_amax) so we can update with atomic max
  zero_amax_kernel<<<1, 1, 0, stream>>>(amax, columnwise_amax, noop_ptr);
>>>>>>> ef7f51595
  NVTE_CHECK_CUDA(cudaGetLastError());

  // Return immediately if tensor is empty
  if (N == 0) {
    return;
  }
#ifdef __HIP_PLATFORM_AMD__
  if (dispatch::common::compute_amax_tdm(input, amax, N, noop_ptr, stream)) {
    return;
  }
#endif  //__HIP_PLATFORM_AMD__

  // Figure out alignment
  auto align = CheckAlignment(N, nvec, input);
  size_t num_aligned_elements = get_num_aligned_elements(input, N, nvec, sizeof(InputType));

#ifndef __HIP_PLATFORM_AMD__
  // Figure out CUDA blocks
  constexpr size_t threads = amax_kernel_threads;
  size_t num_blocks = DIVUP(num_aligned_elements, threads);
  constexpr size_t max_blocks = 65535;
  num_blocks = std::min(num_blocks, max_blocks);
  constexpr void* block_amax = nullptr;
#else
  constexpr size_t threads = amax_kernel_threads;
  size_t num_blocks = nvte_amax_workspace_num_blocks(num_aligned_elements);
  if (block_capacity < num_blocks)
    block_amax = nullptr;
#endif

  // Launch kernel
  switch (align) {
    case Alignment::SAME_ALIGNED:
<<<<<<< HEAD
      amax_kernel<nvec, true, InputType>
          <<<num_blocks, threads, 0, stream>>>(input, amax, block_amax, N, num_aligned_elements, noop_ptr);
      break;
    case Alignment::SAME_UNALIGNED:
      amax_kernel<nvec, false, InputType>
          <<<num_blocks, threads, 0, stream>>>(input, amax, block_amax, N, num_aligned_elements, noop_ptr);
=======
      amax_kernel<nvec, true, InputType><<<num_blocks, threads, 0, stream>>>(
          input, amax, columnwise_amax, N, num_aligned_elements, noop_ptr);
      break;
    case Alignment::SAME_UNALIGNED:
      amax_kernel<nvec, false, InputType><<<num_blocks, threads, 0, stream>>>(
          input, amax, columnwise_amax, N, num_aligned_elements, noop_ptr);
>>>>>>> ef7f51595
      break;
    case Alignment::DIFFERENT: {
      // This case is a logic error, since there is only one pointer (input)
      // in the alignment check. Still safe to process without vectorization.
      amax_kernel<1, true, InputType>
<<<<<<< HEAD
          <<<num_blocks, threads, 0, stream>>>(input, amax, block_amax, N, N, noop_ptr);
=======
          <<<num_blocks, threads, 0, stream>>>(input, amax, columnwise_amax, N, N, noop_ptr);
>>>>>>> ef7f51595
      break;
    }
  }

#ifdef __HIP_PLATFORM_AMD__
  if (block_amax != nullptr) {
    constexpr int FINAL_REDUCE_THREADS = 256;
    dim3 fr_block(FINAL_REDUCE_THREADS);
    dim3 fr_grid(1);

    amax_final_reduce<FINAL_REDUCE_THREADS>
        <<<fr_grid, fr_block, 0, stream>>>(block_amax, amax, static_cast<int>(num_blocks));
  }
#endif

  // Check results
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace
}  // namespace transformer_engine


#ifdef __HIP_PLATFORM_AMD__

size_t nvte_amax_workspace_num_blocks(size_t N) {
  constexpr size_t max_blocks_hw = 65535;

  size_t max_blocks = transformer_engine::DIVUP(N, static_cast<size_t>(amax_kernel_threads));
  size_t workspace_blocks = std::min(max_blocks, max_blocks_hw);
  return workspace_blocks;
}

#endif

namespace {

void compute_amax_impl(const NVTETensor input_, const NVTETensor output_, cudaStream_t stream,
#ifdef __HIP_PLATFORM_AMD__
                       const NVTETensor workspace_,
#else
                       [[maybe_unused]] const NVTETensor workspace_,
#endif
                       const NVTEQuantizationConfig config_) {
  using namespace transformer_engine;

  // Check input tensor
  NVTE_CHECK(input_ != nullptr, "Invalid input tensor (got NULL)");
  const auto &input = *convertNVTETensorCheck(input_);
  NVTE_CHECK(input.scaling_mode == NVTE_DELAYED_TENSOR_SCALING,
             "Input tensor for amax computation must unquantized, "
             "but got scaling_mode=",
             to_string(input.scaling_mode));
  NVTE_CHECK(!is_fp8_dtype(input.data.dtype),
             "Input tensor for amax computation must be unquantized, but got dtype=",
             to_string(input.data.dtype));
  NVTE_CHECK(input.data.dptr != nullptr, "Input tensor for amax computation has no data");
  CheckInputTensor(input, "input_compute_amax");

  // Check output tensor
  NVTE_CHECK(output_ != nullptr, "Invalid output tensor (got NULL)");
  auto &output = *convertNVTETensorCheck(output_);
  NVTE_CHECK(output.scaling_mode == NVTE_DELAYED_TENSOR_SCALING ||
                 output.scaling_mode == NVTE_NVFP4_1D_SCALING,
             "Output tensor for amax computation must be FP8 tensor with per-tensor scaling or "
             "NVFP4 1D scaling, "
             "but got scaling_mode=",
             to_string(output.scaling_mode));
  NVTE_CHECK(output.amax.numel() == 1,
             "Output tensor for amax computation has invalid amax tensor "
             "(expected 1 entry, got shape=",
             output.amax.shape, ")");
  NVTE_CHECK(output.amax.dptr != nullptr || output.columnwise_amax.dptr != nullptr,
             "Output tensor for amax computation has amax tensor without data");
  NVTE_CHECK(output.amax.dtype == DType::kFloat32,
             "Output tensor for amax computation has invalid amax tensor  "
             "(expected FP32, got dtype=",
             to_string(output.amax.dtype), ")");
  CheckOutputTensor(output, "output_compute_amax", true);

#ifdef __HIP_PLATFORM_AMD__
  // Optional workspace
  float* block_amax = nullptr;
  size_t block_capacity = 0;

  if (workspace_ != nullptr) {
    auto &workspace = *convertNVTETensorCheck(workspace_);
    if (workspace.data.dptr != nullptr) {
      NVTE_CHECK(workspace.data.dtype == DType::kFloat32,
                "Workspace tensor for amax computation must be FP32, got dtype=",
                to_string(workspace.data.dtype));
      block_amax     = reinterpret_cast<float*>(workspace.data.dptr);
      block_capacity = workspace.data.numel();
    }
  }
#endif

  float *noop_ptr = nullptr;
  if (config_ != nullptr) {
    const QuantizationConfig *config_cpp = reinterpret_cast<const QuantizationConfig *>(config_);

    // extract noop tensor from quant_config_cpp if it's not null
    const NVTETensor noop = config_cpp ? config_cpp->noop_tensor : nullptr;
    noop_ptr = reinterpret_cast<float *>(
        (noop != nullptr ? convertNVTETensorCheck(noop)->data.dptr : nullptr));
  }

  // Compute amax
  float *amax_ptr = reinterpret_cast<float *>(
      (output.amax.dptr != nullptr) ? output.amax.dptr : output.columnwise_amax.dptr);
  // Tensor with a distinct column-wise amax get the same value written there as well
  float *columnwise_amax = nullptr;
  if (output.scaling_mode == NVTE_NVFP4_1D_SCALING && output.columnwise_amax.dptr != nullptr &&
      output.columnwise_amax.dptr != amax_ptr) {
    columnwise_amax = reinterpret_cast<float *>(output.columnwise_amax.dptr);
  }
  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
<<<<<<< HEAD
      input.data.dtype, IType, constexpr int nvec = 32 / sizeof(IType);
      launch_amax_kernel<nvec>(
          reinterpret_cast<const IType *>(input.data.dptr), amax_ptr, input.data.numel(),
#ifdef __HIP_PLATFORM_AMD__
          block_amax, block_capacity,
#endif
          noop_ptr, stream););  // NOLINT(*)
=======
      input.data.dtype, IType, constexpr int nvec = 32 / sizeof(IType); launch_amax_kernel<nvec>(
          reinterpret_cast<const IType *>(input.data.dptr), amax_ptr, input.data.numel(), noop_ptr,
          stream, columnwise_amax););  // NOLINT(*)
>>>>>>> ef7f51595
}

void group_compute_amax_impl(const NVTEGroupedTensor input_, NVTEGroupedTensor output_,
                             const NVTEQuantizationConfig config_, cudaStream_t stream) {
  using namespace transformer_engine;

  NVTE_CHECK(input_ != nullptr, "Invalid grouped input tensor (got NULL)");
  const auto &input = *convertNVTEGroupedTensorCheck(input_);
  NVTE_CHECK(output_ != nullptr, "Invalid grouped output tensor (got NULL)");
  auto &output = *convertNVTEGroupedTensorCheck(output_);
  NVTE_CHECK(input.num_tensors == output.num_tensors,
             "Number of grouped input and output tensors must match.");
  NVTE_CHECK(input.has_data(), "Grouped amax input must have rowwise data.");
  NVTE_CHECK(!is_fp8_dtype(input.data.dtype),
             "Grouped amax input must be unquantized, but got dtype=", to_string(input.data.dtype));
  NVTE_CHECK(output.amax.has_data() || output.columnwise_amax.has_data(),
             "Grouped amax output must have an amax buffer.");

  CheckInputGroupedTensor(input, "group_compute_amax_input");
  CheckOutputGroupedTensor(output, "group_compute_amax_output", true);

  ShapeRepresentation shape_rep = ShapeRepresentation::SAME_BOTH_DIMS;
  if (output.all_same_shape()) {
    shape_rep = ShapeRepresentation::SAME_BOTH_DIMS;
  } else if (output.all_same_last_dim()) {
    shape_rep = ShapeRepresentation::VARYING_FIRST_DIM;
  } else if (output.all_same_first_dim()) {
    shape_rep = ShapeRepresentation::VARYING_LAST_DIM;
  } else {
    shape_rep = ShapeRepresentation::VARYING_BOTH_DIMS;
  }

  const int64_t *offsets_ptr = reinterpret_cast<const int64_t *>(output.tensor_offsets.dptr);
  const int64_t *first_dims_ptr = reinterpret_cast<const int64_t *>(output.first_dims.dptr);
  const int64_t *last_dims_ptr = reinterpret_cast<const int64_t *>(output.last_dims.dptr);
  if (shape_rep != ShapeRepresentation::SAME_BOTH_DIMS) {
    NVTE_CHECK(offsets_ptr != nullptr,
               "Grouped amax requires tensor_offsets when a grouped dimension varies.");
  }
  if (shape_rep == ShapeRepresentation::VARYING_FIRST_DIM ||
      shape_rep == ShapeRepresentation::VARYING_BOTH_DIMS) {
    NVTE_CHECK(first_dims_ptr != nullptr,
               "Grouped amax requires first_dims for varying first dimensions.");
  }
  if (shape_rep == ShapeRepresentation::VARYING_LAST_DIM ||
      shape_rep == ShapeRepresentation::VARYING_BOTH_DIMS) {
    NVTE_CHECK(last_dims_ptr != nullptr,
               "Grouped amax requires last_dims for varying last dimensions.");
  }

  float *noop_ptr = nullptr;
  if (config_ != nullptr) {
    const QuantizationConfig *config_cpp = reinterpret_cast<const QuantizationConfig *>(config_);
    const NVTETensor noop = config_cpp ? config_cpp->noop_tensor : nullptr;
    noop_ptr = reinterpret_cast<float *>(
        (noop != nullptr ? convertNVTETensorCheck(noop)->data.dptr : nullptr));
  }

  float *amax_ptr = reinterpret_cast<float *>(
      output.amax.dptr != nullptr ? output.amax.dptr : output.columnwise_amax.dptr);
  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
      input.data.dtype, IType,
      dispatch::fp8::launch_grouped_amax_kernel(
          reinterpret_cast<const IType *>(input.data.dptr), amax_ptr, output.num_tensors,
          output.logical_shape.data[0], output.logical_shape.data[1], shape_rep, offsets_ptr,
          first_dims_ptr, last_dims_ptr, noop_ptr, stream););  // NOLINT(*)
}

}  // anonymous namespace

void nvte_compute_amax(const NVTETensor input_, const NVTETensor output_, cudaStream_t stream) {
  NVTE_API_CALL(nvte_compute_amax);
  compute_amax_impl(input_, output_, stream, nullptr, nullptr);
}

void nvte_compute_amax_with_config(const NVTETensor input_, const NVTETensor output_,
                                   const NVTEQuantizationConfig config_, cudaStream_t stream) {
  NVTE_API_CALL(nvte_compute_amax_with_config);
  compute_amax_impl(input_, output_, stream, nullptr, config_);
}

#ifdef __HIP_PLATFORM_AMD__
void nvte_compute_amax_with_workspace(const NVTETensor input_, const NVTETensor output_,
                                      NVTETensor workspace_, const NVTEQuantizationConfig config_,
                                      cudaStream_t stream) {
  NVTE_API_CALL(nvte_compute_amax_with_workspace);
  compute_amax_impl(input_, output_, stream, workspace_, config_);
}
#endif

void nvte_group_compute_amax_with_config(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                                         const NVTEQuantizationConfig config, cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_compute_amax_with_config);
  group_compute_amax_impl(input, output, config, stream);
}

namespace transformer_engine {
namespace {

__global__ void compute_scale_from_amax_kernel(const float *amax_ptr, float *scale_ptr,
                                               const float max_fp8, const bool force_pow_2_scales,
                                               const float epsilon, const float *noop_ptr) {
  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }

  *scale_ptr = compute_scale_from_amax(*amax_ptr, max_fp8, force_pow_2_scales, epsilon,
                                       std::numeric_limits<float>::max());
}

}  // namespace
}  // namespace transformer_engine

void nvte_compute_scale_from_amax(NVTETensor output_, const NVTEQuantizationConfig config_,
                                  cudaStream_t stream) {
  NVTE_API_CALL(nvte_compute_scale_from_amax);
  using namespace transformer_engine;

  // Check output tensor
  NVTE_CHECK(output_ != nullptr, "Invalid output tensor (got NULL)");
  auto &output = *convertNVTETensorCheck(output_);
  NVTE_CHECK(output.scaling_mode == NVTE_DELAYED_TENSOR_SCALING,
             "Tensor must be FP8 tensor with per-tensor scaling, "
             "but got scaling_mode=",
             to_string(output.scaling_mode));
  NVTE_CHECK(is_fp8_dtype(output.data.dtype),
             "Tensor must be FP8, but got dtype=", to_string(output.data.dtype));
  NVTE_CHECK(output.amax.numel() == 1,
             "Tensor has invalid amax tensor (expected 1 entry, got shape=", output.amax.shape,
             ")");
  NVTE_CHECK(output.amax.dptr != nullptr, "Tensor has amax tensor without data");
  NVTE_CHECK(output.amax.dtype == DType::kFloat32,
             "Tensor has invalid amax tensor (expected FP32, got dtype=",
             to_string(output.amax.dtype), ")");
  NVTE_CHECK(output.scale.numel() == 1,
             "Tensor has invalid scale tensor (expected 1 entry, got shape=", output.scale.shape,
             ")");
  NVTE_CHECK(output.scale.dptr != nullptr, "Tensor has scale tensor without data");
  NVTE_CHECK(output.scale.dtype == DType::kFloat32,
             "Tensor has invalid scale tensor (expected FP32, got dtype=",
             to_string(output.scale.dtype), ")");

  // Check config
  NVTE_CHECK(config_ != nullptr, "Invalid config (got NULL)");
  const auto &config = *reinterpret_cast<const QuantizationConfig *>(config_);

  // Maximum FP8 value
  float max_fp8 = 0.f;
  TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(output.data.dtype, DType,
                                         max_fp8 = Quantized_Limits<DType>::max_norm;);

  // noop tensor for cuda graph
  float *noop_ptr = nullptr;
  if (config_ != nullptr) {
    const QuantizationConfig *config_cpp = reinterpret_cast<const QuantizationConfig *>(config_);

    // extract noop tensor from quant_config_cpp if it's not null
    const NVTETensor noop = config_cpp ? config_cpp->noop_tensor : nullptr;
    noop_ptr = reinterpret_cast<float *>(
        (noop != nullptr ? convertNVTETensorCheck(noop)->data.dptr : nullptr));
  }

  // Update scale
  compute_scale_from_amax_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const float *>(output.amax.dptr),
      reinterpret_cast<float *>(output.scale.dptr), max_fp8, config.force_pow_2_scales,
      config.amax_epsilon, noop_ptr);
  NVTE_CHECK_CUDA(cudaGetLastError());
}
