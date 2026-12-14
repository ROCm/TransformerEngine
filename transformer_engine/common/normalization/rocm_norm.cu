/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include "rocm_norm.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <utility>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/system.h"
#include "rocm_norm_bwd.cuh"
#include "rocm_norm_fwd.cuh"

namespace transformer_engine {
namespace normalization {
namespace rocm {
namespace {

using FwdKernel = void (*)(ForwardKernelParams, RowSplit, float *);
using Mxfp8Kernel = void (*)(ForwardKernelParams, Mxfp8Out);
using Fp8TransposeKernel = void (*)(ForwardKernelParams, void *, float *);
using BwdKernel = void (*)(BackwardKernelParams, RowSplit);
using PlanKernel = std::function<void(LaunchParams<ForwardKernelParams> &, const bool)>;
using BwdPlanKernel = std::function<void(LaunchParams<BackwardKernelParams> &, const bool)>;

bool is_float(const DType t) {
  return t == DType::kFloat32 || t == DType::kBFloat16 || t == DType::kFloat16;
}

// Whether the ROCm kernels support these types, which the TE kernels support too: weights of the
// input type, and outputs of it, FP8 or, from FP32, 16-bit.
bool types_supported(const DType wtype, const DType itype, const DType otype) {
  return wtype == itype && is_float(itype) &&
         (otype == itype || is_fp8_dtype(otype) || (itype == DType::kFloat32 && is_float(otype)));
}

// The split of the kernels, which spreads few rows over more waves, for about TARGET_WAVES_PER_CU
// waves per CU.
RowSplit row_split(const size_t rows, const size_t cols, const DType itype, const int sm_count,
                   const int max_vecs_per_lane = MAX_VECS_PER_LANE) {
  constexpr size_t TARGET_WAVES_PER_CU = 16;
  const size_t min_waves_per_row =
      DIVUP(TARGET_WAVES_PER_CU * sm_count, std::max<size_t>(rows, 1));
  return make_row_split(cols, typeToSize(itype),
                        static_cast<int>(std::min<size_t>(min_waves_per_row, MAX_WAVES)),
                        max_vecs_per_lane);
}

template <int MAX_WAVES_PER_BLOCK>
FwdKernel fwd_kernel(const bool rms, const DType itype, const DType otype) {
  FwdKernel kernel = nullptr;
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      itype, IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_OUTPUT(
          otype, OType,
          if constexpr (std::is_same_v<IType, OType> || is_fp8<OType>::value ||
                        std::is_same_v<IType, fp32>) {
            if (rms) {
              kernel = norm_fwd_kernel<true, IType, IType, OType, MAX_WAVES_PER_BLOCK>;
            } else {
              kernel = norm_fwd_kernel<false, IType, IType, OType, MAX_WAVES_PER_BLOCK>;
            }
          }););
  return kernel;
}

// norm_fwd_kernel writing the statistics only
template <int MAX_WAVES_PER_BLOCK>
FwdKernel fwd_stats_kernel(const bool rms, const DType itype) {
  FwdKernel kernel = nullptr;
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      itype, IType,
      kernel = rms ? norm_fwd_kernel<true, IType, IType, IType, MAX_WAVES_PER_BLOCK, true>
                   : norm_fwd_kernel<false, IType, IType, IType, MAX_WAVES_PER_BLOCK, true>;);
  return kernel;
}

template <bool COLWISE, bool PAIRED>
Mxfp8Kernel mxfp8_kernel(const bool rms, const DType itype, const DType otype) {
  Mxfp8Kernel kernel = nullptr;
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      itype, IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          otype, OType,
          if constexpr (PAIRED) {
            kernel = rms ? norm_mxfp8_pair_kernel<true, IType, IType, OType, COLWISE>
                         : norm_mxfp8_pair_kernel<false, IType, IType, OType, COLWISE>;
          } else {
            kernel = rms ? norm_mxfp8_kernel<true, IType, IType, OType, COLWISE>
                         : norm_mxfp8_kernel<false, IType, IType, OType, COLWISE>;
          }););
  return kernel;
}

Fp8TransposeKernel fp8_transpose_kernel(const bool rms, const DType itype, const DType otype) {
  Fp8TransposeKernel kernel = nullptr;
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      itype, IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          otype, OType,
          kernel = rms ? norm_fp8_transpose_kernel<true, IType, IType, OType>
                       : norm_fp8_transpose_kernel<false, IType, IType, OType>;););
  return kernel;
}

// Sets the dynamic LDS limit of kernel on the current device to the largest smem requested so far:
// plans of all sizes share the kernel and may launch it later, with more LDS or on another device.
void raise_dynamic_lds(const void *const kernel, const size_t smem) {
  static std::mutex &mutex = *new std::mutex;
  static auto &limits = *new std::map<std::pair<const void *, int>, size_t>;
  const int device = cuda::current_device();
  std::lock_guard<std::mutex> lock(mutex);
  size_t &limit = limits[{kernel, device}];
  if (smem > limit) {
    NVTE_CHECK_CUDA(hipFuncSetAttribute(kernel, hipFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
    limit = smem;
  }
}

// Raises the dynamic LDS limit of kernel and returns how many of its blocks of threads fit on a CU.
template <typename Kernel>
int blocks_per_cu(const Kernel kernel, const int threads, const size_t smem) {
  raise_dynamic_lds(reinterpret_cast<const void *>(kernel), smem);
  int blocks = 0;
  NVTE_CHECK_CUDA(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem));
  return blocks;
}

// The persistent blocks of a norm_fwd_kernel for the split, at least one to set the scale inverse,
// or 0 where none fits on a CU.
size_t fwd_blocks(const FwdKernel kernel, const RowSplit &split, const size_t rows,
                  const int sm_count) {
  const int occupancy =
      blocks_per_cu(kernel, block_waves(split) * WAVE_SIZE, block_slice_bytes(split));
  if (occupancy == 0) {
    return 0;
  }
  return std::max<size_t>(1, std::min(DIVUP(rows, static_cast<size_t>(split.rows_per_step)),
                                      static_cast<size_t>(occupancy) * sm_count));
}

// The statistics of norm_fwd_kernel, then norm_mxfp8_kernel, with columnwise output where the plan
// is for training
PlanKernel get_fwd_mxfp8_kernel(const bool rms, const DType itype, const DType otype,
                                const size_t rows, const size_t cols, const RowSplit &split,
                                const int sm_count) {
  const FwdKernel stats_kernel = block_waves(split) <= SMALL_BLOCK_WAVES
                                     ? fwd_stats_kernel<SMALL_BLOCK_WAVES>(rms, itype)
                                     : fwd_stats_kernel<MAX_WAVES>(rms, itype);
  const size_t stats_blocks = fwd_blocks(stats_kernel, split, rows, sm_count);
  if (stats_blocks == 0) {
    return {};
  }
  const int stats_threads = block_waves(split) * WAVE_SIZE;
  const size_t stats_smem = block_slice_bytes(split);
  const bool paired = mxfp8_tdm::wide_tdm_blocks();
  const Mxfp8Kernel rowwise_kernel = paired ? mxfp8_kernel<false, true>(rms, itype, otype)
                                            : mxfp8_kernel<false, false>(rms, itype, otype);
  const Mxfp8Kernel both_kernel = paired ? mxfp8_kernel<true, true>(rms, itype, otype)
                                         : mxfp8_kernel<true, false>(rms, itype, otype);
  const int threads = paired ? mxfp8_tdm::PAIR_THREADS : mxfp8_tdm::THREADS_PER_CHUNK;
  const dim3 grid(DIVUP(cols, paired ? mxfp8_tdm::PAIR_DIM_X : mxfp8_tdm::CHUNK_DIM_X),
                  DIVUP(rows, mxfp8_tdm::CHUNK_DIM_Y));
  return [=](LaunchParams<ForwardKernelParams> &lp, const bool configure) {
    if (configure || rows == 0) {
      return;
    }
    const Tensor &z = *lp.z_tensor;
    NVTE_CHECK(z.data.dptr != nullptr, "MXFP8 normalization output must have rowwise data.");
    raise_dynamic_lds(reinterpret_cast<const void *>(stats_kernel), stats_smem);
    stats_kernel<<<stats_blocks, stats_threads, stats_smem, lp.stream>>>(lp.params, split,
                                                                          nullptr);
    NVTE_CHECK_CUDA(hipGetLastError());
    // TDM implies gfx1250, whose GEMM reads the scales pre-swizzled where z asks for that.
    const bool preswizzled = z.with_gemm_swizzled_scales;
    dispatch::mxfp8::ScalePadding padding(nullptr, lp.stream);
    const Mxfp8Out out{
        z.data.dptr,
        z.columnwise_data.dptr,
        static_cast<e8m0_t *>(z.scale_inv.dptr),
        static_cast<e8m0_t *>(z.columnwise_scale_inv.dptr),
        dispatch::mxfp8::prepare_scales(z.scale_inv, false, preswizzled, rows,
                                        DIVUP(cols, size_t{32}), padding),
        lp.training ? dispatch::mxfp8::prepare_scales(z.columnwise_scale_inv, true, preswizzled,
                                                      cols, DIVUP(rows, size_t{32}), padding)
                    : dispatch::mxfp8::ScaleLayout{}};
    padding.fill();
    const Mxfp8Kernel kernel = lp.training ? both_kernel : rowwise_kernel;
    kernel<<<grid, threads, 0, lp.stream>>>(lp.params, out);
    NVTE_CHECK_CUDA(hipGetLastError());
  };
}

// Whether TE's tuned forward kernel is faster than the ROCm one, from per-call times of both in CUDA
// graphs on gfx1250 A0 and B0, for 128 to 16384 columns and inputs of up to 256 MiB. FP8 plans serve
// outputs with and without the transpose, so their rules balance both.
bool te_faster(const bool rms, const bool fp8_out, const DType itype, const size_t rows,
               const size_t cols) {
  constexpr size_t MiB = size_t{1} << 20;
  const size_t bytes = rows * cols * typeToSize(itype);
  const bool b0 = dispatch::common::asic_revision() > 0;
  if (cols > 8192) {
    return false;
  }
  if (fp8_out) {
    // rows * cols is the size of the FP8 output
    return b0 && rows >= (cols < 768 ? 16384 : 128) && (cols <= 1536 || rows * cols <= 16 * MiB);
  }
  if (cols < 768) {
    return b0 ? bytes <= 64 * MiB : rows >= 2048;
  }
  if (itype != DType::kBFloat16) {
    return bytes <= (b0 ? 32 : 128) * MiB;
  }
  if (rms) {
    return b0 && cols <= 1024 && rows >= 2048 && bytes <= 16 * MiB;
  }
  // TE's LayerNorm kernels for 3072 to 6144 columns load 16 bytes per lane, except for 3840 columns.
  const bool te_wide_loads = cols % 1024 == 0;
  if (b0) {
    return (cols <= 1024 && bytes <= 32 * MiB) ||
           (cols >= 3072 && cols <= 5120 && te_wide_loads && bytes <= 16 * MiB);
  }
  return cols >= 3072 && cols <= 6144 && te_wide_loads && rows >= 512 && bytes <= 16 * MiB;
}

template <int MAX_WAVES_PER_BLOCK>
BwdKernel bwd_kernel(const bool rms, const bool add, const DType itype) {
  BwdKernel kernel = nullptr;
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      itype, IType,
      if (!rms) {
        kernel = norm_bwd_kernel<false, IType, MAX_WAVES_PER_BLOCK, false>;
      } else if (add) {
        kernel = norm_bwd_kernel<true, IType, MAX_WAVES_PER_BLOCK, true>;
      } else {
        kernel = norm_bwd_kernel<true, IType, MAX_WAVES_PER_BLOCK, false>;
      });
  return kernel;
}

}  // namespace

PlanKernel get_fwd_kernel(const NVTE_Norm_Type norm_type, const DType wtype, const DType itype,
                          const DType otype, const LaunchParams<ForwardKernelParams> &launch_params,
                          const bool aligned, const bool te_tuned) {
  const auto &params = launch_params.params;
  if (!aligned || !types_supported(wtype, itype, otype) ||
      !dispatch::common::use_tdm(params.rows, params.cols, {})) {
    return {};
  }
  const bool rms = norm_type == NVTE_Norm_Type::RMSNorm;
  const RowSplit split =
      row_split(params.rows, params.cols, itype, launch_params.multiprocessorCount);
  if (split.waves_per_row == 0) {
    return {};
  }
  // The TE path for MXFP8 writes a float buffer and quantizes it separately.
  if (params.mxfp8_out) {
    return get_fwd_mxfp8_kernel(rms, itype, otype, params.rows, params.cols, split,
                                launch_params.multiprocessorCount);
  }
  if (te_tuned && te_faster(rms, params.fp8_out, itype, params.rows, params.cols)) {
    return {};
  }
  const int threads = block_waves(split) * WAVE_SIZE;
  const FwdKernel kernel = block_waves(split) <= SMALL_BLOCK_WAVES
                               ? fwd_kernel<SMALL_BLOCK_WAVES>(rms, itype, otype)
                               : fwd_kernel<MAX_WAVES>(rms, itype, otype);
  const size_t smem = block_slice_bytes(split);
  const size_t blocks =
      fwd_blocks(kernel, split, params.rows, launch_params.multiprocessorCount);
  if (blocks == 0) {
    return {};
  }
  // FP8 outputs with a transpose take the statistics, then norm_fp8_transpose_kernel.
  Fp8TransposeKernel transpose_kernel = nullptr;
  FwdKernel stats_kernel = nullptr;
  size_t stats_blocks = 0;
  if (params.fp8_out) {
    transpose_kernel = fp8_transpose_kernel(rms, itype, otype);
    stats_kernel = block_waves(split) <= SMALL_BLOCK_WAVES
                       ? fwd_stats_kernel<SMALL_BLOCK_WAVES>(rms, itype)
                       : fwd_stats_kernel<MAX_WAVES>(rms, itype);
    stats_blocks = fwd_blocks(stats_kernel, split, params.rows, launch_params.multiprocessorCount);
  }
  const size_t rows = params.rows;
  const dim3 chunks(DIVUP(static_cast<size_t>(params.cols), mxfp8_tdm::CHUNK_DIM_X),
                    DIVUP(rows, mxfp8_tdm::CHUNK_DIM_Y));
  return [=](LaunchParams<ForwardKernelParams> &lp, const bool configure) {
    if (configure) {
      return;
    }
    float *const amax = static_cast<float *>(lp.params.amax);
    void *const z_t = stats_blocks > 0 ? lp.z_tensor->columnwise_data.dptr : nullptr;
    if (z_t != nullptr && rows > 0) {
      raise_dynamic_lds(reinterpret_cast<const void *>(stats_kernel), smem);
      stats_kernel<<<stats_blocks, threads, smem, lp.stream>>>(lp.params, split, nullptr);
      NVTE_CHECK_CUDA(hipGetLastError());
      float *const amax_slots =
          amax != nullptr ? rocm_amax_slots(chunks.x * chunks.y, lp.stream) : nullptr;
      transpose_kernel<<<chunks, mxfp8_tdm::THREADS_PER_CHUNK, 0, lp.stream>>>(lp.params, z_t,
                                                                               amax_slots);
      NVTE_CHECK_CUDA(hipGetLastError());
      if (amax_slots != nullptr) {
        rocm_amax_finalize(amax_slots, amax, nullptr, lp.stream);
      }
      lp.z_transpose_written = true;
      return;
    }
    float *const amax_slots = amax != nullptr ? rocm_amax_slots(blocks, lp.stream) : nullptr;
    raise_dynamic_lds(reinterpret_cast<const void *>(kernel), smem);
    kernel<<<blocks, threads, smem, lp.stream>>>(lp.params, split, amax_slots);
    NVTE_CHECK_CUDA(hipGetLastError());
    if (amax_slots != nullptr) {
      rocm_amax_finalize(amax_slots, amax, nullptr, lp.stream);
    }
  };
}

BwdPlanKernel get_bwd_kernel(const NVTE_Norm_Type norm_type, const NVTE_Norm_Stage norm_stage,
                             const DType wtype, const DType itype, const DType otype,
                             const LaunchParams<BackwardKernelParams> &launch_params,
                             const bool aligned) {
  const auto &params = launch_params.params;
  if (!aligned || wtype != itype || otype != itype || !is_float(itype) ||
      !dispatch::common::use_tdm(params.rows, params.cols, {})) {
    return {};
  }
  const bool rms = norm_type == NVTE_Norm_Type::RMSNorm;
  const bool add = norm_stage == NVTE_Norm_Stage::BackwardAdd;
  if (add && !rms) {
    return {};
  }
  const RowSplit split = row_split(params.rows, params.cols, itype,
                                   launch_params.multiprocessorCount, BWD_VECS_PER_LANE);
  if (split.waves_per_row == 0) {
    return {};
  }
  const int threads = block_waves(split) * WAVE_SIZE;
  const BwdKernel kernel = block_waves(split) <= SMALL_BLOCK_WAVES
                               ? bwd_kernel<SMALL_BLOCK_WAVES>(rms, add, itype)
                               : bwd_kernel<MAX_WAVES>(rms, add, itype);
  const size_t smem = bwd_block_slice_bytes(split, add);
  const int occupancy = blocks_per_cu(kernel, threads, smem);
  if (occupancy == 0) {
    return {};
  }
  // Persistent blocks, at least one to zero the partials
  const size_t rows = params.rows;
  const size_t cols = params.cols;
  const size_t blocks = std::max<size_t>(
      1, std::min(DIVUP(rows, static_cast<size_t>(split.rows_per_step)),
                  static_cast<size_t>(occupancy) * launch_params.multiprocessorCount));
  const size_t partial_rows = blocks;
  return [=](LaunchParams<BackwardKernelParams> &lp, const bool configure) {
    if (configure) {
      lp.dgamma_part_bytes = partial_rows * cols * sizeof(float);
      return;
    }
    raise_dynamic_lds(reinterpret_cast<const void *>(kernel), smem);
    kernel<<<blocks, threads, smem, lp.stream>>>(lp.params, split);
    NVTE_CHECK_CUDA(hipGetLastError());
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        itype, WType,
        dispatch::common::reduce_dbias_tdm(static_cast<WType *>(lp.params.dgamma),
                                           static_cast<const float *>(lp.params.dgamma_part), cols,
                                           1, partial_rows, nullptr, nullptr, lp.stream);
        if (!rms) {
          dispatch::common::reduce_dbias_tdm(static_cast<WType *>(lp.params.dbeta),
                                             static_cast<const float *>(lp.params.dbeta_part),
                                             cols, 1, partial_rows, nullptr, nullptr, lp.stream);
        });
  };
}

}  // namespace rocm
}  // namespace normalization
}  // namespace transformer_engine

bool nvte_norm_fwd_mxfp8_fused_supported(const NVTETensor x, const NVTETensor gamma) {
  using namespace transformer_engine;
  using namespace transformer_engine::normalization::rocm;
  const Tensor &input = *convertNVTETensorCheck(x);
  const Tensor &weight = *convertNVTETensorCheck(gamma);
  const auto [rows, cols] = input.flat_2d_dims();
  return types_supported(weight.dtype(), input.dtype(), DType::kFloat8E4M3) &&
         dispatch::common::use_tdm(rows, cols, {input.data.dptr, weight.data.dptr}) &&
         make_row_split(cols, typeToSize(input.dtype())).waves_per_row != 0;
}
