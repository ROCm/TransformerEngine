/*************************************************************************
 * This file was modified for portability to AMDGPU
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cuda/barrier>
#include <utility>

#include "common/cast/nvfp4/core_nvfp4.cuh"
#include "common/common.h"
#include "common/recipe/recipe_common.cuh"
#include "common/transpose/cast_transpose.h"
#include "common/util/curanddx.hpp"
#include "common/util/ptx.cuh"
#include "common/utils.cuh"
#ifdef __HIP_PLATFORM_AMD__
#include "common/util/cuda_runtime.h"
#include "common/util/system.h"
// After the util headers it uses.
#include "common/cast/core/rocm_tdm_common.cuh"
#endif

namespace transformer_engine {
// The 4over6 body exists only on ROCm; expanding both arms on CUDA would instantiate every
// specialization twice for a branch it cannot take.
#ifdef __HIP_PLATFORM_AMD__
#define NVTE_SWITCH_4OVER6(CONDITION, FLAG, ...) \
  TRANSFORMER_ENGINE_SWITCH_CONDITION(CONDITION, FLAG, __VA_ARGS__)
#else
#define NVTE_SWITCH_4OVER6(CONDITION, FLAG, ...) \
  {                                              \
    constexpr bool FLAG = false;                 \
    { __VA_ARGS__ }                              \
  }
#endif


#if defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION >= 12080
namespace quantize_transpose_nvfp4 {
namespace {

using std::int32_t;
using std::uint32_t;
using std::uint8_t;

using transformer_engine::detail::TypeExtrema;

// clang-format off
/*

Step 1: Load input to shared memory
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 8 times
* What each thread does in each loop:
    * 8 elements are read from the input at a time
    * 2 elements are written to the shared memory at a time, for a total of 4 times
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|  T0   |  T1   |  T2   |  T3   |  T4   |  T5   |  T6   |  T7   |  T8   |  T9   |  T10  |  T11  |  T12  |  T13  |  T14  |  T15  |
|  T16  |  T17  |  T18  |  T19  |  T20  |  T21  |  T22  |  T23  |  T24  |  T25  |  T26  |  T27  |  T28  |  T29  |  T30  |  T31  |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                             Warp 1                                                            |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                             Warp 7                                                            |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                          Loop 8 times                                                         |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+

Step 2: Cast and store to output_c
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 4 times
* What each thread does in each loop:
    * 2 elements are read from the shared memory at a time, for a total of 8 times
    * Every 8 consecutive threads do reduction and calculate the amax of each row
    * 16 elements are quantized and write to output_c at a time
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|      T0       |      T1       |      T2       |      T3       |      T4       |      T5       |      T6       |      T7       |
|      T8       |      T9       |      T10      |      T11      |      T12      |      T13      |      T14      |      T15      |
|      T16      |      T17      |      T18      |      T19      |      T20      |      T21      |      T22      |      T23      |
|      T24      |      T25      |      T26      |      T27      |      T28      |      T29      |      T30      |      T31      |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                                                                                               |
|                                                             Warp 1                                                            |
|                                                                                                                               |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                                                                                               |
|                                                             Warp 7                                                            |
|                                                                                                                               |
|                                                                                                                               |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                          Loop 4 times                                                         |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
|                                                              ...                                                              |
+-------------------------------+-------------------------------+-------------------------------+-------------------------------+

Step 3: Transpose, cast and store to output_t
* shard memory: 128x128 elements with type=InputType (below graph doesn't consider padding)
* 8 warps
* Loop 2 times
* What each thread does in each loop:
    * 2 elements (in a row) are read from the shared memory at a time, for a total of 16 times
    * Every 8 consecutive threads do reduction and calculate the amax of each column
    * 16 elements are quantized and write to output_c at a time, for a total of 2 times
+------8 elements-------+------8 elements-------+-----40 elements-------+------8 elements-------+------8 elements-------+------8 elements-------+-----40 elements-------+------8 elements-------+
| T0  | T8  | T16 | T24 |                       |                       |                       | T0  | T8  | T16 | T24 |                       |                       |                       |
| T1  | T9  | T17 | T25 |                       |                       |                       | T1  | T9  | T17 | T25 |                       |                       |                       |
| T2  | T10 | T18 | T26 |                       |                       |                       | T2  | T10 | T18 | T26 |                       |                       |                       |
| T3  | T11 | T19 | T27 |        Warp 1         |         ...           |        Warp 7         | T3  | T11 | T19 | T27 |        Warp 1         |         ...           |        Warp 7         |
| T4  | T12 | T20 | T28 |                       |                       |                       | T4  | T12 | T20 | T28 |                       |                       |                       |
| T5  | T13 | T21 | T29 |                       |                       |                       | T5  | T13 | T21 | T29 |                       |                       |                       |
| T6  | T14 | T22 | T30 |                       |                       |                       | T6  | T14 | T22 | T30 |                       |                       |                       |
| T7  | T15 | T23 | T31 |                       |                       |                       | T7  | T15 | T23 | T31 |                       |                       |                       |
+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+-----------------------+

*/
// clang-format on

constexpr int kThreadsPerWarp = 32;

// for fp4, we use uint8_t to store 2 fp4 numbers
constexpr int kNFP4PerContainer = 2;

// Hyperparameters for performance tuning
#ifndef __HIP_PLATFORM_AMD__
constexpr int kTileDim = 128;
#endif
// constexpr int kScaleDim = 32;
constexpr int kNVecIn = 8;             // The number of elements each LDG touches
constexpr int kNVecOut = 16;           // The number of elements each STG touches
constexpr int kNVecSMem = 2;           // The number of elements each LDS/STS touches
#ifndef __HIP_PLATFORM_AMD__
constexpr int kThreadsPerBlock = 256;  // Thread block size, 8 warps in total
#endif

// Tile dimension and thread block size:
//   gfx942:            kTileDim=64  (64 KB LDS, kThreadsPerBlock=128, 4 warps)
//   gfx950/gfx1250/NV: kTileDim=128 (128 KB LDS, kThreadsPerBlock=256, 8 warps)
// Keep this in sync with the host's runtime choice (cuda::sm_arch() >= 95 ? 128 : 64) below.
#ifdef __HIP_PLATFORM_AMD__
constexpr int kTileDimGfx950 = 128;
constexpr int kTileDimGfx942 = 64;
#if defined(__gfx942__)
constexpr int kTileDim = kTileDimGfx942;
#else
constexpr int kTileDim = kTileDimGfx950;
#endif
constexpr int kThreadsPerBlock = 2 * kTileDim;
#endif

// Auto-calculated constants, do not modify directly)
static_assert(kNVecIn % kNVecSMem == 0, "kNVecIn must be divisible by kNVecSMem");
static_assert(kNVecOut % kNVecSMem == 0, "kNVecOut must be divisible by kNVecSMem");
constexpr int kSMemRow = kTileDim;
constexpr int kSMemCol = (kTileDim / kNVecSMem) + 1;
constexpr int kSMemSize = kSMemRow * kSMemCol * kNVecSMem;
constexpr int kNumThreadsLoad = kTileDim / kNVecIn;    // 16
constexpr int kNumThreadsStore = kTileDim / kNVecOut;  // 8
// constexpr int kNumThreadsReduce = kScaleDim / kNVecOut;
static_assert(kNumThreadsLoad <= kThreadsPerWarp, "kNumThreadsLoad must be <= kThreadsPerWarp");
static_assert(kNumThreadsStore <= kThreadsPerWarp, "kNumThreadsStore must be <= kThreadsPerWarp");

#ifdef __HIP_PLATFORM_AMD__
// Host-side helper: computes shared memory size for a runtime tile dimension.
// Needed because the host determines tile_dim at runtime via cuda::sm_arch().
constexpr int smem_size_for_tile(int tile_dim) {
  return tile_dim * ((tile_dim / kNVecSMem) + 1) * kNVecSMem;
}
#endif

// for 2D block scaling, we need to reduce amax in warp
static __device__ constexpr unsigned int WARP_REDUCE_AMAX_GROUP_MASKS[8] = {
    0x01010101, 0x02020202, 0x04040404, 0x08080808, 0x10101010, 0x20202020, 0x40404040, 0x80808080};

#ifdef __HIP_PLATFORM_AMD__
// Upstream's tree order: pair rows 8 apart, then 4, 2, 1
// (quantize_4over6_nvfp4.cuh::reduce_group_sum_16). Staged in shared memory because a
// ROCm warp owns 4 rows, not 16.
template <int kBlockSize, typename CType>
__device__ __forceinline__ float reduceBlockError(const CType* staged) {
  float v[kBlockSize];
#pragma unroll
  for (int i = 0; i < kBlockSize; ++i) {
    v[i] = static_cast<float>(staged[i]);
  }
#pragma unroll
  for (int stride = kBlockSize / 2; stride > 0; stride /= 2) {
#pragma unroll
    for (int i = 0; i < stride; ++i) {
      v[i] = __fadd_rn(v[i], v[i + stride]);
    }
  }
  return v[0];
}
#endif

// max for every group_size elements in warp
template <int group_size, int shfl_down_stride>
__device__ __forceinline__ float groupMax(float val, unsigned int groupMask) {
  for (int offset = group_size / 2; offset > 0; offset /= 2) {
#ifdef __HIP_PLATFORM_AMD__
    (void)groupMask;  // unused on AMD, __shfl_down does not take a mask
    val = max(val, __shfl_down(val, offset * shfl_down_stride, kThreadsPerWarp));
#else
    val = max(val, __shfl_down_sync(groupMask, val, offset * shfl_down_stride));
#endif
  }
  return val;
}

template <typename ScaleType>
__device__ __forceinline__ float ComputeEncodeScaleFP4(ScaleType decode_scale,
                                                       const float global_decode_scale) {
  return fminf(1.0f / (static_cast<float>(decode_scale) * global_decode_scale),
               TypeExtrema<float>::max);
}

#ifdef __HIP_PLATFORM_AMD__
__device__ __forceinline__ float fp4_decode_e2m1(const __hip_fp4_storage_t q) {
  constexpr float kMagnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMagnitude[q & 0x7];
  return (q & 0x8) ? -m : m;
}

// The block-error term of x, which FP4 reconstructs as dequant at scale sf. _rn intrinsics and
// upstream's operand order (quantize_4over6_nvfp4.cuh:199): an FMA contraction here flips
// near-ties.
__device__ __forceinline__ float fp4_dequant_err(const float dequant, const float x, const float sf,
                                                 const float global_amax, const float err_denom,
                                                 const bool use_mse) {
  const float val = __fdiv_rn(__fmul_rn(__fmul_rn(dequant, sf), global_amax), err_denom);
  const float diff = __fsub_rn(val, x);
  return use_mse ? __fmul_rn(diff, diff) : fabsf(diff);
}

// Round-trip one value through FP4 at a given scale, returning its block-error term.
__device__ __forceinline__ float fp4_roundtrip_err(const float x, const float block_scale_inverse,
                                                   const float sf, const float global_amax,
                                                   const float err_denom, const bool use_mse) {
  const __hip_fp4_storage_t q =
      __hip_cvt_float_to_fp4(__fmul_rn(x, block_scale_inverse), __HIP_E2M1, hipRoundNearest);
  return fp4_dequant_err(fp4_decode_e2m1(q), x, sf, global_amax, err_denom, use_mse);
}

#ifdef __GFX12__
// err plus the fp4_roundtrip_err of x[0..8), added in order, with one conversion each way for all
// 8 values.
__device__ __forceinline__ float fp4_roundtrip_err_8x(const float* x,
                                                      const float block_scale_inverse,
                                                      const float sf, const float global_amax,
                                                      const float err_denom, const bool use_mse,
                                                      float err) {
  float scaled[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    scaled[i] = __fmul_rn(x[i], block_scale_inverse);
  }
  const dispatch::common::f32x8 dequant =
      dispatch::common::cvt_fp4_to_8x(dispatch::common::cvt_8x_to_fp4(scaled, 1.0f));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    err = __fadd_rn(err, fp4_dequant_err(dequant[i], x[i], sf, global_amax, err_denom, use_mse));
  }
  return err;
}
#endif  // __GFX12__

// 4over6: score a block scale expanded by 1.5x (block max onto FP4 code 4) against the
// plain one, and keep whichever reconstructs the block with less error.
template <typename ScaleType>
__device__ __forceinline__ void Compute4Over6Scales(const float amax,
                                                    const float global_decode_scale,
                                                    const float global_encode_scale,
                                                    ScaleType* sf6_out, ScaleType* sf4_out,
                                                    float* enc6_out, float* enc4_out) {
  // Both candidates come off upstream's base expression, amax/6*S expanded by 1.5 for
  // map-to-4 (quantize_4over6_nvfp4.cuh:129). Folding the /6 into the multiplier the way
  // the non-4over6 path does rounds differently and moves blocks across E4M3 codes.
  const float base = __fmul_rn(__fdiv_rn(amax, 6.0f), global_encode_scale);
  const ScaleType sf6 = static_cast<ScaleType>(fminf(base, TypeExtrema<float>::max));
  const ScaleType sf4 =
      static_cast<ScaleType>(fminf(__fmul_rn(base, 1.5f), TypeExtrema<float>::max));
  *sf6_out = sf6;
  *sf4_out = sf4;
  *enc6_out = ComputeEncodeScaleFP4<ScaleType>(sf6, global_decode_scale);
  *enc4_out = ComputeEncodeScaleFP4<ScaleType>(sf4, global_decode_scale);
}

template <typename ScaleType>
__device__ __forceinline__ void Compute4Over6Candidates(
    const float* x, const int n, const float amax, const float global_decode_scale,
    const bool use_mse, const float global_encode_scale, const float true_global_amax,
    const float err_denom, ScaleType* sf6_out, ScaleType* sf4_out, float* enc6_out, float* enc4_out,
    float* err6_out, float* err4_out) {
  Compute4Over6Scales<ScaleType>(amax, global_decode_scale, global_encode_scale, sf6_out, sf4_out,
                                 enc6_out, enc4_out);
  const ScaleType sf6 = *sf6_out;
  const ScaleType sf4 = *sf4_out;
  const float enc6 = *enc6_out;
  const float enc4 = *enc4_out;
  // Dequantisation is val = dequant * sf * global_amax / (fp4_max * e4m3_max). Take the
  // amax the encode scale was derived from; dividing err_denom back out costs a bit, and
  // selection compares sums that are often equal to within one.
  const float global_amax = true_global_amax;

  float err6 = 0.0f;
  float err4 = 0.0f;
  int i = 0;
#ifdef __GFX12__
  // gfx1250 converts 8 values per instruction each way. The groups of 8 go through a rolled loop,
  // so that one copy of the code scores both candidates, and selects pick each group's values, so
  // that x stays in registers; this takes x to hold 16 values. A remainder goes one at a time below.
  const int n8 = n / 8 * 8;
#pragma unroll 1
  for (int g = 0; g < n8; g += 8) {
    float xg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xg[j] = g == 0 ? x[j] : x[j + 8];
    }
    err6 = fp4_roundtrip_err_8x(xg, enc6, static_cast<float>(sf6), global_amax, err_denom, use_mse,
                                err6);
    err4 = fp4_roundtrip_err_8x(xg, enc4, static_cast<float>(sf4), global_amax, err_denom, use_mse,
                                err4);
  }
  i = n8;
#endif
  for (; i < n; ++i) {
    err6 = __fadd_rn(err6, fp4_roundtrip_err(x[i], enc6, static_cast<float>(sf6), global_amax,
                                             err_denom, use_mse));
    err4 = __fadd_rn(err4, fp4_roundtrip_err(x[i], enc4, static_cast<float>(sf4), global_amax,
                                             err_denom, use_mse));
  }
  *err6_out = err6;
  *err4_out = err4;
}

#endif  // __HIP_PLATFORM_AMD__

template <typename IType, typename ScaleType>
__device__ __forceinline__ float ComputeOutputFP4(IType input, float encode_scale) {
  return static_cast<float>(input) * encode_scale;
}

__device__ __forceinline__ float ComputeGlobalEncodeScaleFP4(const float global_amax,
                                                             const float e4m3_max) {
  const float fp8_max = e4m3_max;
  constexpr float fp4_max = TypeExtrema<fp4e2m1>::max;
  float global_encode_scale = fp8_max * fp4_max / global_amax;
  // If scale is infinity, return max value of float32
  global_encode_scale = fminf(global_encode_scale, TypeExtrema<float>::max);
  // If global amax is 0 or infinity, return 1
  if (global_amax == 0.f || global_encode_scale == 0.f) {
    return 1.f;
  }
  return global_encode_scale;
}

__device__ __forceinline__ uint32_t get_rbits(
    transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS>&
        rng,  // NVTE_BUILD_NUM_PHILOX_ROUNDS rounds of philox4x32
    uint4& random_uint4, int& rnd_idx) {
  if (rnd_idx == 4) {
    rnd_idx = 0;
    random_uint4 = rng.generate4();
  }

  // Treat uint4 as an array of 4x uint32_t elements for indexing
  const uint32_t* const rbits_arr = reinterpret_cast<uint32_t*>(&random_uint4);
  const uint32_t rbits = rbits_arr[rnd_idx++];
  return rbits;
}

template <class ScaleType>
__device__ __forceinline__ size_t scale_factor_swizzled_offset(size_t row_idx, size_t col_idx,
                                                               uint32_t col_length) {
  // This function takes in indices from the scale factor matrix and returns an offset in the
  // swizzled format. row_idx, col_idx are original indices from the scale factor matrix (unswizzled
  // index). col_length is the column length of the scale factor matrix. tile_scales_inv is the
  // pointer to the scale factor matrix.

  // https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md#scale-factor-layouts
  // For any scale factor matrix, it's 512B base block. Each base block consists of 128 rows and 4
  // columns. Base block is divided into 4 column blocks, each column block has 32 rows and 4
  // columns.

  // NOTE: There are not a lot of good illustrations about the swizzled scale factor matrix.
  // To think in high level, the swizzled scale factor matrix could be composed as:
  // unswizzled_scale_factor_matrix = torch.empty((M, N // 16), dtype=torch.uint8)
  // cbg_cnt = N // 16 // 4  # Assuming N is divisible by 64
  // rb_cnt = M // 128  # Assuming M is divisible by 128
  // tmp = unswizzled_scale_factor_matrix.reshape(rb_cnt, 4, 32, cbg_cnt, 4)
  // tmp = torch.permute(tmp, (0, 3, 2, 1, 4))
  // swizzled_scale_factor_matrix = tmp.reshape((-1, 128, 4))

  constexpr uint32_t kTotalRowsPerBaseBlock = 128;
  constexpr uint32_t kRowsPerBaseBlockCol = 32;
  constexpr uint32_t kColsPerBaseBlockCol = 4;

  const size_t rb = row_idx / kTotalRowsPerBaseBlock;
  const size_t rem = row_idx % kTotalRowsPerBaseBlock;
  const size_t d4 = rem / kRowsPerBaseBlockCol;
  const size_t d3 = rem % kRowsPerBaseBlockCol;
  const size_t cbg = col_idx / kColsPerBaseBlockCol;
  const size_t d5 = col_idx % kColsPerBaseBlockCol;

  const size_t cbg_cnt = DIVUP(col_length, kColsPerBaseBlockCol);
  // row-major offset in the logical shape
  // (rb_cnt , cbg_cnt , 32 , 4 , 4)
  // Magic number 16 below comes from the fact we have kColsPerBaseBlockCol = 4, and d4 ([0-128] /
  // 32 = [0-4])
  return ((rb * cbg_cnt + cbg) * kRowsPerBaseBlockCol + d3) * 16 + d4 * kColsPerBaseBlockCol + d5;
}

__device__ __forceinline__ __nv_fp4x4_e2m1 cvt_fp32_to_fp4_4x_with_stochastic_rounding(
    const float2 in01, const float2 in23, const uint32_t rbits) {
#ifndef __HIP_PLATFORM_AMD__
  constexpr bool has_rs = ARCH_HAS_STOCHASTIC_ROUNDING;
  if constexpr (has_rs) {
    uint16_t out_4x;
    asm volatile(
        "{\n"
        "cvt.rs.satfinite.e2m1x4.f32 %0, {%3, %4, %1, %2}, %5; \n\t"
        "}"
        : "=h"(out_4x)
        : "f"(in01.y), "f"(in01.x), "f"(in23.y), "f"(in23.x), "r"(rbits));
    return *reinterpret_cast<__nv_fp4x4_e2m1*>(&out_4x);
  } else {
    const float q0 = ptx::stochastic_round_fp4_e2m1(in01.x, rbits);
    const float q1 = ptx::stochastic_round_fp4_e2m1(in01.y, rbits >> 8);
    const float q2 = ptx::stochastic_round_fp4_e2m1(in23.x, rbits >> 16);
    const float q3 = ptx::stochastic_round_fp4_e2m1(in23.y, rbits >> 24);
    return __nv_fp4x4_e2m1(make_float4(q0, q1, q2, q3));
  }
#else
  // It is like ptx.cuh::mul_cvt_fp32_to_fp4_4x_with_stochastic_rounding but w/o scaling
  // TODO: should ptx.cuh method be reused?
#if ARCH_HAS_STOCHASTIC_ROUNDING
  // opsel=1 always writes to byte 1, result read from fp4x2[1]
  // Matches HIP's own usage, see e.g. https://github.com/ROCm/clr/blob/3dbb5f1c5e0734d21dd2424a38255e61ee0a73e0/hipamd/include/hip/amd_detail/amd_hip_ocp_fp.hpp#L1858-L1890
  union { uint32_t ui32; __hip_fp4x2_storage_t fp4x2[4]; } u{0};
  __amd_floatx2_storage_t packed01{in01.x, in01.y};
  __amd_floatx2_storage_t packed23{in23.x, in23.y};
  u.ui32 = __builtin_amdgcn_cvt_scalef32_sr_pk_fp4_f32(u.ui32, packed01, rbits, 1.0f, 1);
  const __hip_fp4x2_storage_t lo = u.fp4x2[1];
  u.ui32 = __builtin_amdgcn_cvt_scalef32_sr_pk_fp4_f32(u.ui32, packed23, rbits, 1.0f, 1);
  const __hip_fp4x2_storage_t hi = u.fp4x2[1];
  __hip_fp4x4_e2m1 result;
  result.__x = static_cast<__hip_fp4x4_storage_t>(lo | (static_cast<__hip_fp4x4_storage_t>(hi) << 8));
  return result;
#else
  // Stochastic rounding fallback for AMD GPUs without native
  // FP4 SR instructions (e.g. gfx942).
  //
  // FP4 E2M1 has 8 non-negative magnitudes whose 3-bit codes happen to
  // be sorted: {0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0,
  //             6->4.0, 7->6.0}.
  //
  // For each value we:
  //  1. Clamp |x| into [0, 6] (the FP4 representable range).
  //  2. Find the floor index fi in the FP4 grid via branchless
  //     comparisons (sum of (|x| >= threshold) for each level).
  //  3. Compute the fractional position within [kV[fi], kV[ci]]
  //     where ci = min(fi+1, 7) is the ceiling index.
  //  4. Draw a uniform random value r in [0,1) from 8 bits of rbits.
  //  5. Round up to ci if r < frac, otherwise keep fi.
  //     This gives E[round(x)] = x (unbiased).
  //  6. Set the sign bit (bit 3) if the original value was negative.
  {
    constexpr float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float vals[4] = {in01.x, in01.y, in23.x, in23.y};
    __hip_fp4_storage_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float av = fminf(fabsf(vals[i]), 6.0f);
      const int fi = int(av >= 0.5f) + int(av >= 1.0f) + int(av >= 1.5f) +
                     int(av >= 2.0f) + int(av >= 3.0f) + int(av >= 4.0f) + int(av >= 6.0f);
      const int ci = min(fi + 1, 7);
      const float gap = kV[ci] - kV[fi];
      const float frac = (gap > 0.0f) ? (av - kV[fi]) / gap : 0.0f;
      const float r = static_cast<float>((rbits >> (8 * i)) & 0xFFu) * (1.0f / 256.0f);
      const int ri = (r < frac) ? ci : fi;
      q[i] = static_cast<__hip_fp4_storage_t>((vals[i] < 0.0f) ? (ri | 0x8) : ri);
    }
    __nv_fp4x4_e2m1 result;
    result.__x = static_cast<__hip_fp4x4_storage_t>(
        (q[0] & 0xFu) | ((q[1] & 0xFu) << 4) |
        ((q[2] & 0xFu) << 8) | ((q[3] & 0xFu) << 12));
    return result;
  }
#endif // ARCH_HAS_STOCHASTIC_ROUNDING
#endif // !__HIP_PLATFORM_AMD__
}


__device__ __forceinline__ __nv_fp4x4_e2m1 cvt_fp32_to_fp4_4x_with_rn(const float2 in01,
                                                                      const float2 in23,
                                                                      const uint32_t rbits) {
#ifdef __HIP_PLATFORM_AMD__
  // It is like ptx.cuh::mul_cvt_fp32_to_fp4_4x_with_rn but w/o scaling
  // TODO: should ptx.cuh method be reused?
  const __hip_fp4_storage_t q0 = __hip_cvt_float_to_fp4(in01.x, __HIP_E2M1, hipRoundNearest);
  const __hip_fp4_storage_t q1 = __hip_cvt_float_to_fp4(in01.y, __HIP_E2M1, hipRoundNearest);
  const __hip_fp4_storage_t q2 = __hip_cvt_float_to_fp4(in23.x, __HIP_E2M1, hipRoundNearest);
  const __hip_fp4_storage_t q3 = __hip_cvt_float_to_fp4(in23.y, __HIP_E2M1, hipRoundNearest);

  __hip_fp4x4_e2m1 result;
  result.__x = static_cast<__hip_fp4x4_storage_t>(
        (q0 & 0xFu) | ((q1 & 0xFu) << 4) | ((q2 & 0xFu) << 8) | ((q3 & 0xFu) << 12));
  return result;
#else
  constexpr bool has_fp4 = ARCH_BLACKWELL_FAMILY;
  if constexpr (has_fp4) {
    // NOTE: rbits unused for rn.
    uint32_t out_4x;  // Only need 16 bit. Using 32 bit container for packing.
    asm volatile(
        "{\n"
        ".reg.b8 f0; \n\t"
        ".reg.b8 f1; \n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f0, %1, %2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f1, %3, %4;\n\t"
        "mov.b32 %0, {f0, f1, f0, f1};\n\t"
        "}"
        : "=r"(out_4x)
        : "f"(in01.y), "f"(in01.x), "f"(in23.y), "f"(in23.x));
    return reinterpret_cast<__nv_fp4x4_e2m1*>(&out_4x)[0];
  } else {
    NVTE_DEVICE_ERROR(
        "FP4 cvt PTX instructions are architecture-specific. "
        "Try recompiling with sm_XXXa instead of sm_XXX.");
    uint16_t dummy = 0;
    return *reinterpret_cast<__nv_fp4x4_e2m1*>(&dummy);
  }
  #endif
}

template <bool kApplyStochasticRounding>
__device__ __forceinline__ __nv_fp4x4_e2m1 cvt_fp32_to_fp4_4x(const float2 in01, const float2 in23,
                                                              const uint32_t rbits) {
  if constexpr (kApplyStochasticRounding) {
    return cvt_fp32_to_fp4_4x_with_stochastic_rounding(in01, in23, rbits);
  } else {
    return cvt_fp32_to_fp4_4x_with_rn(in01, in23, rbits);
  }
}

template <bool kReturnIdentity, bool kReturnTranspose, bool kIsE8Scaling, bool kAligned,
          typename CType, typename IType, typename OType, typename ScaleType, bool kSwizzledScale,
          bool kApplyStochasticRounding, bool kIs2DBlockScaling, bool kRowScaledNVFP4,
          bool kUse4Over6>
__global__ void __launch_bounds__(kThreadsPerBlock) block_scaled_1d_cast_transpose_kernel(
    const IType* const input, const float* global_amax, OType* const output_c,
    OType* const output_t, ScaleType* const tile_scales_inv_c, ScaleType* const tile_scales_inv_t,
    const size_t row_length, const size_t num_rows, const size_t scale_stride_x,
    const size_t scale_stride_y, const size_t scale_t_stride_x, const size_t scale_t_stride_y,
    const size_t kScaleBlockDim, const float epsilon, const size_t* rng_state,
    const float* noop_ptr, const float e4m3_max, const bool use_mse) {
  constexpr int kNVecContainer = kNVecOut / kNFP4PerContainer;
  using SMemVec = Vec<IType, kNVecSMem>;
  using OVec = Vec<OType, kNVecContainer>;
  union IVec {
    Vec<IType, kNVecIn> input_type;
    Vec<SMemVec, kNVecIn / kNVecSMem> smem_type;
  };

  if (noop_ptr != nullptr && noop_ptr[0] == 1.0f) {
    return;
  }

  const size_t block_idx_x = blockIdx.x;
  const size_t block_idx_y = blockIdx.y;
  const size_t rng_sequence =
      threadIdx.x + block_idx_x * kThreadsPerBlock + block_idx_y * gridDim.x * kThreadsPerBlock;
  const size_t rng_seed = rng_state != nullptr ? rng_state[0] : 0;
  const size_t rng_offset = rng_state != nullptr ? rng_state[1] : 0;

  transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS> rng;
  rng.init(rng_seed, rng_sequence, rng_offset);
  uint4 random_uint4 = kApplyStochasticRounding ? rng.generate4() : uint4{0, 0, 0, 0};

  int rnd_idx =
      0;  // Index of the random number. It increments each time when used and resets to 0 if reaches 4x

  extern __shared__ char smem_base[];
  SMemVec* smem = reinterpret_cast<SMemVec*>(&smem_base[0]);

  // 2D block scaling is not supported for E8 scaling MXFP4.
  // Instead of static_assert, return early if this invalid mode is detected.
  if constexpr (kIs2DBlockScaling && kIsE8Scaling) {
    return;
  }
  // for 128x128 block, 2D block scaling means there will be 8x8 amax values for nvfp4, 4x4 for 2D mxfp4
  // use constexpr to define the size, when not using 2D, use minimal size 1x1
  constexpr int kFP4BlockScalingSize = 16;
  constexpr float kFp4Max = 6.0f;  // TypeExtrema<fp4e2m1>::max
  constexpr int k2DBlockAmaxDim = kIs2DBlockScaling ? (kTileDim / kFP4BlockScalingSize) : 1;
  constexpr int kNumRowsPerWarp = kThreadsPerWarp / kNumThreadsStore;  // 4
  constexpr int k2DBlockAmaxReduceDim =
      kIs2DBlockScaling ? (kFP4BlockScalingSize / kNumRowsPerWarp) : 1;
  __shared__ CType amax_smem_red[k2DBlockAmaxDim][k2DBlockAmaxDim][k2DBlockAmaxReduceDim];
  __shared__ CType amax_smem[k2DBlockAmaxDim][k2DBlockAmaxDim];
  // Unlike the amax, all 16 rows are staged: the fp32 sum is not associative.
  constexpr int k4Over6Dim = kUse4Over6 ? k2DBlockAmaxDim : 1;
  constexpr int k4Over6RowDim = kUse4Over6 ? kFP4BlockScalingSize : 1;
  __shared__ CType err_smem_red[2][k4Over6Dim][k4Over6Dim][k4Over6RowDim];
  __shared__ CType err_smem[2][k4Over6Dim][k4Over6Dim];

  // Step 1: Load input to shared memory
  {
    constexpr int r_stride = kThreadsPerBlock / kNumThreadsLoad;  // stride in rows of shared memory
    constexpr int num_iterations = kTileDim / r_stride;
    const int c_s =
        (threadIdx.x % kNumThreadsLoad) * (kNVecIn / kNVecSMem);         // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsLoad;                             // Row in shared memory
    const size_t c_g = block_idx_x * kTileDim + c_s * kNVecSMem;         // Column in global memory
    size_t r_g = block_idx_y * kTileDim + r_s;                           // Row in global memory
    const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
    const size_t num_ele = (c_g < row_length ? min(static_cast<size_t>(kNVecIn), row_length - c_g)
                                             : 0);          // For not aligned case
    const IType* input_g = &input[r_g * row_length + c_g];  // Input address in global memory
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      IVec input_vec;
      // Step 1.1: Load from global memory (input) to registers
      if constexpr (kAligned) {
        input_vec.input_type.load_from(input_g);
      } else {
        if (r_g < num_rows) {
          input_vec.input_type.load_from_elts(input_g, 0, num_ele);
        } else {
          input_vec.input_type.clear();
        }
      }
      // Step 1.2: Write to shared memory
#pragma unroll
      for (int i = 0; i < kNVecIn / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem[r * kSMemCol + c] = input_vec.smem_type.data.elt[i];
      }
      // Step 1.3: Update input address, row index of shared memory, (and row index of global memory
      // for not aligned case)
      input_g += stride_g;
      r_s += r_stride;
      if constexpr (!kAligned) {
        r_g += r_stride;
      }
    }
  }

  __syncthreads();

  const int kNumThreadsReduce = kScaleBlockDim / kNVecOut;
  const float global_encode_scale = (kIsE8Scaling || global_amax == nullptr)
                                        ? 1.0f
                                        : ComputeGlobalEncodeScaleFP4(global_amax[0], e4m3_max);
  // Mirrors the global_encode_scale guard exactly: where that falls back to 1.0f the
  // dequantisation denominator is err_denom, so the equivalent amax is err_denom itself.
  const float block_true_global_amax =
      (kIsE8Scaling || global_amax == nullptr) ? kFp4Max * e4m3_max : global_amax[0];
  const float global_decode_scale = 1.0 / global_encode_scale;

  // Step 2: Cast and store to output_c
  if constexpr (kReturnIdentity) {
    constexpr int r_stride =
        kThreadsPerBlock / kNumThreadsStore;  // stride in rows of shared memory
    constexpr int num_iterations = kTileDim / r_stride;
    const int c_s =
        (threadIdx.x % kNumThreadsStore) * (kNVecOut / kNVecSMem);       // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsStore;                            // Row in shared memory
    const size_t c_g = block_idx_x * kTileDim + c_s * kNVecSMem;         // Column in global memory
    size_t r_g = block_idx_y * kTileDim + r_s;                           // Row in global memory
    const size_t stride_g = static_cast<size_t>(r_stride) * row_length;  // Stride in global memory
    const size_t num_ele =
        (c_g < row_length ? min(static_cast<size_t>(kNVecOut / kNFP4PerContainer),
                                (row_length - c_g) / kNFP4PerContainer)
                          : 0);  // For not aligned case
    OType* output_g =
        &output_c[(r_g * row_length + c_g) / kNFP4PerContainer];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane =
        (threadIdx.x % kThreadsPerWarp) / kNumThreadsReduce * kNumThreadsReduce;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsReduce) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsReduce) == 0;
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut / kNVecSMem];
      // Step 2.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem_vec[i] = smem[r * kSMemCol + c];
      }
      // Step 2.2: Compute local amax
      CType amax = 0;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {
          __builtin_assume(amax >= 0);
          amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[j]));
        }
      }
      // Step 2.3: Reduce amax
      if constexpr (kIsE8Scaling) {
#pragma unroll
        for (int delta = kNumThreadsReduce / 2; delta > 0; delta /= 2) {
          const float other_amax = __shfl_down_sync(mask, amax, delta);
          __builtin_assume(amax >= 0);
          __builtin_assume(other_amax >= 0);
          amax = fmaxf(amax, other_amax);
        }
        amax = __shfl_sync(mask, amax, src_lane);
      }
      // doing shuffle sync for 2D block scaling (not applicable for E8 scaling)
      if constexpr (kIs2DBlockScaling) {
        // first amax shuffle sync in warp, then reduce in smem
        // T0 T8 T16 T24 should do amax reduction together
        constexpr int kNumRowsPerIter = kThreadsPerBlock / kNumThreadsStore;  // 32
        int warp_idx = threadIdx.x / kThreadsPerWarp;                         // 0 ~ 7
        int tid_in_warp_x = threadIdx.x % kNumThreadsStore;
        int tid_in_warp_y = (threadIdx.x / kNumThreadsStore) % kNumRowsPerWarp;
        CType amax_warp_reduced = groupMax<kNumRowsPerWarp, kNumThreadsStore>(
            amax, WARP_REDUCE_AMAX_GROUP_MASKS[tid_in_warp_x]);
        // now T0 ~ T8 in each warp has the reduced amax values
        int data_row_idx = iter * kNumRowsPerIter + warp_idx * kNumRowsPerWarp + tid_in_warp_y;
        if (tid_in_warp_y == 0) {
          amax_smem_red[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x]
                       [warp_idx % k2DBlockAmaxReduceDim] = amax_warp_reduced;
        }
        __syncthreads();

        if (data_row_idx % kFP4BlockScalingSize == 0) {
          CType amax_2d = 0.0;
          for (int i = 0; i < k2DBlockAmaxReduceDim; i++) {
            amax_2d = fmaxf(amax_2d,
                            amax_smem_red[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x][i]);
          }
          amax_smem[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x] = amax_2d;
        }
        __syncthreads();
        // every thread now knows 2D amax
        amax = amax_smem[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x];
      }
      // Step 2.4: Compute scale
      const size_t row_idx = block_idx_y * kTileDim + r_s;
      float row_global_encode_scale = global_encode_scale;
      if constexpr (kRowScaledNVFP4) {
        row_global_encode_scale =
            row_idx < num_rows ? ComputeGlobalEncodeScaleFP4(global_amax[row_idx], e4m3_max) : 1.0f;
      }
      float row_true_global_amax = block_true_global_amax;
      if constexpr (kRowScaledNVFP4) {
        row_true_global_amax = row_idx < num_rows ? global_amax[row_idx] : kFp4Max * e4m3_max;
      }
      const float row_global_decode_scale =
          kRowScaledNVFP4 ? 1.0f / row_global_encode_scale : global_decode_scale;
      ScaleType scale_inv;
      float encode_scale;
#ifdef __HIP_PLATFORM_AMD__
      // 4over6 lives here only on ROCm; CUDA dispatches it to upstream's own kernel,
      // so the helpers below are not defined there.
      if constexpr (kUse4Over6) {
        float blk[kNVecOut];
#pragma unroll
        for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
          for (int j = 0; j < kNVecSMem; ++j) {
            blk[i * kNVecSMem + j] = static_cast<float>(smem_vec[i].data.elt[j]);
          }
        }
        ScaleType sf6, sf4;
        float enc6, enc4, err6, err4;
        Compute4Over6Candidates<ScaleType>(
            blk, kNVecOut, amax, row_global_decode_scale, use_mse, row_global_encode_scale,
            row_true_global_amax, kFp4Max * e4m3_max, &sf6, &sf4, &enc6, &enc4, &err6, &err4);
        if constexpr (kIs2DBlockScaling) {
          // The scale spans a 16x16 block, so the error must too. Stage this row's
          // error and let one thread run upstream's tree over the 16; indices
          // recomputed rather than hoisted so the non-4over6 code is untouched.
          constexpr int kNumRowsPerIter2 = kThreadsPerBlock / kNumThreadsStore;
          const int warp_i = threadIdx.x / kThreadsPerWarp;
          const int tx = threadIdx.x % kNumThreadsStore;
          const int ty = (threadIdx.x / kNumThreadsStore) % kNumRowsPerWarp;
          const int row_i = iter * kNumRowsPerIter2 + warp_i * kNumRowsPerWarp + ty;
          const int blk_i = row_i / kFP4BlockScalingSize;
          const int row_in_blk = row_i % kFP4BlockScalingSize;
          err_smem_red[0][blk_i][tx][row_in_blk] = err6;
          err_smem_red[1][blk_i][tx][row_in_blk] = err4;
          __syncthreads();
          if (row_in_blk == 0) {
            err_smem[0][blk_i][tx] =
                reduceBlockError<kFP4BlockScalingSize>(err_smem_red[0][blk_i][tx]);
            err_smem[1][blk_i][tx] =
                reduceBlockError<kFP4BlockScalingSize>(err_smem_red[1][blk_i][tx]);
          }
          __syncthreads();
          err6 = err_smem[0][blk_i][tx];
          err4 = err_smem[1][blk_i][tx];
        }
        const bool pick4 = err4 < err6;  // tie keeps map-to-6, matching upstream
        scale_inv = pick4 ? sf4 : sf6;
        encode_scale = pick4 ? enc4 : enc6;
      } else  // NOLINT(readability/braces)
#endif
      {
        scale_inv = dispatch::nvfp4::core::compute_decoding_scaling_factor<ScaleType>(
            amax, row_global_encode_scale);
        encode_scale = ComputeEncodeScaleFP4<ScaleType>(scale_inv, row_global_decode_scale);
      }
      // Step 2.5: Write scale_inv
      bool write_scale_inv = is_src_lane;
      if constexpr (!kAligned) {
        write_scale_inv &= (r_g < num_rows);
        write_scale_inv &= (c_g < row_length);
      }
      if (write_scale_inv) {
        size_t row_idx = block_idx_y * kTileDim + r_s;
        size_t col_idx = block_idx_x * (kNumThreadsStore / kNumThreadsReduce) +
                         (threadIdx.x % kNumThreadsStore) / kNumThreadsReduce;
        if constexpr (kSwizzledScale) {
          size_t offset = scale_factor_swizzled_offset<ScaleType>(
              row_idx, col_idx, DIVUP(row_length, kScaleBlockDim));
          tile_scales_inv_c[offset] = scale_inv;
        } else {
          tile_scales_inv_c[row_idx * scale_stride_y + col_idx * scale_stride_x] = scale_inv;
        }
      }
      // Step 2.6: Quantize
      OVec output_vec;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; i += 2) {
        // Pack two elements into __nv_bfloat162
        float2 f2_a;
        float2 f2_b;
        f2_a.x = ComputeOutputFP4<IType, ScaleType>(smem_vec[i].data.elt[0], encode_scale);
        f2_a.y = ComputeOutputFP4<IType, ScaleType>(smem_vec[i].data.elt[1], encode_scale);
        f2_b.x = ComputeOutputFP4<IType, ScaleType>(smem_vec[i + 1].data.elt[0], encode_scale);
        f2_b.y = ComputeOutputFP4<IType, ScaleType>(smem_vec[i + 1].data.elt[1], encode_scale);
        const uint32_t rbits = kApplyStochasticRounding ? get_rbits(rng, random_uint4, rnd_idx) : 0;
        // Convert to __nv_fp4x4_e2m1
        __nv_fp4x4_e2m1 out_4x = cvt_fp32_to_fp4_4x<kApplyStochasticRounding>(f2_a, f2_b, rbits);

        output_vec.data.elt[i] = reinterpret_cast<__nv_fp4x2_storage_t*>(&out_4x)[0];
        output_vec.data.elt[i + 1] = reinterpret_cast<__nv_fp4x2_storage_t*>(&out_4x)[1];
      }
      // Step 2.7: Store output_c
      if constexpr (kAligned) {
        output_vec.store_to(output_g);
      } else {
        if (r_g < num_rows) {
          output_vec.store_to_elts(output_g, 0, num_ele);
        }
      }
      // Step 2.8: Update output address, row index of shared memory (and row index of global memory
      // for not aligned case)
      output_g += stride_g / kNFP4PerContainer;
      r_s += r_stride;
      if constexpr (!kAligned) {
        r_g += r_stride;
      }
    }
  }

  // Step 2b: 2D-amax-only pass for columnwise-only mode.
  // When only the transposed output is requested but 2D block scaling is enabled, the columnwise
  // reads in Step 3 below still need amax_smem populated. Re-run the load + local-amax
  // + 2D warp/smem reduction from Step 2 (steps 2.1-2.3), skipping the rowwise scale/quantize/store
  // writes that Step 2 normally does. Same amax_smem values as the rowwise-enabled path, so the
  // dgrad/wgrad columnwise output of (rowwise=False, columnwise=True, 2D) is bitwise identical to
  // the columnwise half of (rowwise=True, columnwise=True, 2D).
  if constexpr (!kReturnIdentity && kIs2DBlockScaling) {
    constexpr int r_stride =
        kThreadsPerBlock / kNumThreadsStore;             // stride in rows of shared memory
    constexpr int num_iterations = kTileDim / r_stride;  // 4 iterations for kTileDim=128
    const int c_s =
        (threadIdx.x % kNumThreadsStore) * (kNVecOut / kNVecSMem);  // Column in shared memory
    int r_s = threadIdx.x / kNumThreadsStore;                       // Row in shared memory
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut / kNVecSMem];
      // Step 2.1 (amax-only): Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
        int c = c_s + i;
        int r = r_s;
        smem_vec[i] = smem[r * kSMemCol + c];
      }
      // Step 2.2 (amax-only): Compute local amax
      CType amax = 0;
#pragma unroll
      for (int i = 0; i < kNVecOut / kNVecSMem; ++i) {
#pragma unroll
        for (int j = 0; j < kNVecSMem; ++j) {
          __builtin_assume(amax >= 0);
          amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[j]));
        }
      }
      // Step 2.3 (amax-only): 2D warp + smem amax reduction (mirrors Step 2's 2D path)
      constexpr int kNumRowsPerIter = kThreadsPerBlock / kNumThreadsStore;  // 32
      int warp_idx = threadIdx.x / kThreadsPerWarp;                         // 0 ~ 7
      int tid_in_warp_x = threadIdx.x % kNumThreadsStore;
      int tid_in_warp_y = (threadIdx.x / kNumThreadsStore) % kNumRowsPerWarp;
      CType amax_warp_reduced = groupMax<kNumRowsPerWarp, kNumThreadsStore>(
          amax, WARP_REDUCE_AMAX_GROUP_MASKS[tid_in_warp_x]);
      int data_row_idx = iter * kNumRowsPerIter + warp_idx * kNumRowsPerWarp + tid_in_warp_y;
      if (tid_in_warp_y == 0) {
        amax_smem_red[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x]
                     [warp_idx % k2DBlockAmaxReduceDim] = amax_warp_reduced;
      }
      __syncthreads();

      if (data_row_idx % kFP4BlockScalingSize == 0) {
        CType amax_2d = 0.0;
        for (int i = 0; i < k2DBlockAmaxReduceDim; i++) {
          amax_2d =
              fmaxf(amax_2d, amax_smem_red[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x][i]);
        }
        amax_smem[data_row_idx / kFP4BlockScalingSize][tid_in_warp_x] = amax_2d;
      }
      __syncthreads();
      // No 4over6 work here: Step 3 scores the columnwise candidates on their own
      // column groups, so it only needs amax_smem from this pass.
      r_s += r_stride;
    }
  }

  // Step 3: Transpose, cast and store to output_t
  if constexpr (kReturnTranspose) {
    constexpr int c_stride =
        kThreadsPerBlock / kNumThreadsStore;  // Stride in columns of shared memory
    constexpr int num_iterations = kTileDim / (c_stride * kNVecSMem);
    const int r_s = (threadIdx.x % kNumThreadsStore) * kNVecOut;  // Row in shared memory
    int c_s = threadIdx.x / kNumThreadsStore;                     // Column in shared memory
    size_t r_g = block_idx_x * kTileDim + c_s * kNVecSMem;        // Row in global memory
    const size_t c_g = block_idx_y * kTileDim + r_s;              // Column in global memory
    const size_t stride_g =
        static_cast<size_t>(c_stride) * kNVecSMem * num_rows;  // Stride in global memory
    const size_t num_ele = (c_g < num_rows ? min(static_cast<size_t>(kNVecOut / kNFP4PerContainer),
                                                 (num_rows - c_g) / kNFP4PerContainer)
                                           : 0);  // For not aligned case
    OType* output_g =
        &output_t[(r_g * num_rows + c_g) / kNFP4PerContainer];  // Output address in global memory
    // Each kNumThreadsStore threads form a warp process one row, we need to find the lane id of
    // the first thread to do the reduction.
    const unsigned src_lane =
        (threadIdx.x % kThreadsPerWarp) / kNumThreadsReduce * kNumThreadsReduce;
    // This mask represents which threads should do the reduction together.
    const unsigned mask = ((1 << kNumThreadsReduce) - 1) << src_lane;
    const bool is_src_lane = (threadIdx.x % kNumThreadsReduce) == 0;
#ifdef __HIP_PLATFORM_AMD__
    // Step 3.0: 4over6 block errors for the whole tile. Scored on their own column groups
    // per upstream (quantize_4over6_nvfp4.cuh::quantize_stage_colwise); kept out of the loop
    // below because a block's 16 columns span both smem_idx halves.
    if constexpr (kUse4Over6 && kIs2DBlockScaling) {
      const int row_blk = threadIdx.x % kNumThreadsStore;
      int c = c_s;
#pragma unroll
      for (int iter = 0; iter < num_iterations; ++iter, c += c_stride) {
#pragma unroll
        for (int smem_idx = 0; smem_idx < kNVecSMem; ++smem_idx) {
          const int col_in_tile = c * kNVecSMem + smem_idx;
          float blk[kNVecOut];
#pragma unroll
          for (int i = 0; i < kNVecOut; ++i) {
            blk[i] = static_cast<float>(smem[(r_s + i) * kSMemCol + c].data.elt[smem_idx]);
          }
          ScaleType sf6, sf4;
          float enc6, enc4, err6, err4;
          Compute4Over6Candidates<ScaleType>(
              blk, kNVecOut, amax_smem[row_blk][col_in_tile / kFP4BlockScalingSize],
              global_decode_scale, use_mse, global_encode_scale, block_true_global_amax,
              kFp4Max * e4m3_max, &sf6, &sf4, &enc6, &enc4, &err6, &err4);
          err_smem_red[0][row_blk][col_in_tile / kFP4BlockScalingSize]
                      [col_in_tile % kFP4BlockScalingSize] = err6;
          err_smem_red[1][row_blk][col_in_tile / kFP4BlockScalingSize]
                      [col_in_tile % kFP4BlockScalingSize] = err4;
        }
      }
      __syncthreads();
      // One thread per (row block, column block) runs upstream's tree over the 16 staged
      // column errors; the columns paired first are 8 apart and so live in different
      // warps, exactly as the rows do in the rowwise pass.
      for (int idx = threadIdx.x; idx < k2DBlockAmaxDim * k2DBlockAmaxDim; idx += blockDim.x) {
        const int rb = idx / k2DBlockAmaxDim;
        const int cb = idx % k2DBlockAmaxDim;
        err_smem[0][rb][cb] = reduceBlockError<kFP4BlockScalingSize>(err_smem_red[0][rb][cb]);
        err_smem[1][rb][cb] = reduceBlockError<kFP4BlockScalingSize>(err_smem_red[1][rb][cb]);
      }
      __syncthreads();
    }
#endif
#pragma unroll
    for (int iter = 0; iter < num_iterations; ++iter) {
      SMemVec smem_vec[kNVecOut];
      // Step 3.1: Load from shared memory to registers
#pragma unroll
      for (int i = 0; i < kNVecOut; ++i) {
        int r = r_s + i;
        int c = c_s;
        smem_vec[i] = smem[r * kSMemCol + c];
      }
#pragma unroll
      for (int smem_idx = 0; smem_idx < kNVecSMem; ++smem_idx) {
        // Step 3.2: Compute local amax
        CType amax = 0;
        if constexpr (kIs2DBlockScaling) {
          // TODO(zhongbo): 2D block scaling, directly read from amax_smem
          int warp_idx = threadIdx.x / kThreadsPerWarp;  // 0 ~ 7
          constexpr int kNumColsPerWarp =
              kThreadsPerWarp / kNumThreadsStore * kNVecSMem;  // 8 elements
          constexpr int kNumWarpsPerBlock =
              kThreadsPerBlock / kThreadsPerWarp;  // 8 warps per block
          constexpr int kNumColsPerIter = kNumColsPerWarp * kNumWarpsPerBlock;
          int tid_in_warp_x = (threadIdx.x / kNumThreadsStore) % kNumColsPerWarp;
          int tid_in_warp_y = (threadIdx.x % kThreadsPerWarp) % kNumThreadsStore;
          int data_col_idx = iter * kNumColsPerIter + warp_idx * kNumColsPerWarp + tid_in_warp_x;
          amax = amax_smem[tid_in_warp_y][data_col_idx / kFP4BlockScalingSize];
        } else {
#pragma unroll
          for (int i = 0; i < kNVecOut; ++i) {
            amax = fmaxf(amax, fabsf(smem_vec[i].data.elt[smem_idx]));
          }
        }
        // Step 3.3: Reduce amax
        if constexpr (kIsE8Scaling) {
#pragma unroll
          for (int delta = kNumThreadsReduce / 2; delta > 0; delta /= 2) {
            const float other_amax = __shfl_down_sync(mask, amax, delta);
            __builtin_assume(amax >= 0);
            __builtin_assume(other_amax >= 0);
            amax = fmaxf(amax, other_amax);
          }
          amax = __shfl_sync(mask, amax, src_lane);
        }
        // Step 3.4: Compute scale
        ScaleType scale_inv;
        float encode_scale;
#ifdef __HIP_PLATFORM_AMD__
        if constexpr (kUse4Over6) {
          ScaleType sf6, sf4;
          float enc6, enc4, err6, err4;
          if constexpr (kIs2DBlockScaling) {
            // Step 3.0 already scored this block; only the two scales are needed here.
            const int row_blk = threadIdx.x % kNumThreadsStore;
            const int col_blk = (c_s * kNVecSMem + smem_idx) / kFP4BlockScalingSize;
            err6 = err_smem[0][row_blk][col_blk];
            err4 = err_smem[1][row_blk][col_blk];
            Compute4Over6Scales<ScaleType>(amax, global_decode_scale, global_encode_scale, &sf6,
                                           &sf4, &enc6, &enc4);
          } else {
            float blk[kNVecOut];
#pragma unroll
            for (int i = 0; i < kNVecOut; ++i) {
              blk[i] = static_cast<float>(smem_vec[i].data.elt[smem_idx]);
            }
            Compute4Over6Candidates<ScaleType>(
                blk, kNVecOut, amax, global_decode_scale, use_mse, global_encode_scale,
                block_true_global_amax, kFp4Max * e4m3_max, &sf6, &sf4, &enc6, &enc4, &err6, &err4);
          }
          const bool pick4 = err4 < err6;  // tie keeps map-to-6, matching upstream
          scale_inv = pick4 ? sf4 : sf6;
          encode_scale = pick4 ? enc4 : enc6;
        } else  // NOLINT(readability/braces)
#endif
        {
          scale_inv = dispatch::nvfp4::core::compute_decoding_scaling_factor<ScaleType>(
              amax, global_encode_scale);
          encode_scale = ComputeEncodeScaleFP4<ScaleType>(scale_inv, global_decode_scale);
        }
        // Step 3.5: Write scale_inv_t
        bool write_scale_inv = is_src_lane;
        if constexpr (!kAligned) {
          write_scale_inv &= (r_g + smem_idx < row_length);
          write_scale_inv &= (c_g < num_rows);
        }
        if (write_scale_inv) {
          size_t row_idx = block_idx_x * kTileDim + c_s * kNVecSMem + smem_idx;
          size_t col_idx = (block_idx_y * (kNumThreadsStore / kNumThreadsReduce) +
                            (threadIdx.x % kNumThreadsStore) / kNumThreadsReduce);
          if constexpr (kSwizzledScale) {
            size_t offset = scale_factor_swizzled_offset<ScaleType>(
                row_idx, col_idx, DIVUP(num_rows, kScaleBlockDim));
            tile_scales_inv_t[offset] = scale_inv;
          } else {
            tile_scales_inv_t[row_idx * scale_t_stride_y + col_idx * scale_t_stride_x] = scale_inv;
          }
        }
        // Step 3.6: Quantize
        OVec output_vec;
#pragma unroll
        for (int i = 0; i < kNVecOut / kNFP4PerContainer; i += 2) {
          // Pack two elements into __nv_bfloat162
          float2 f2_a;
          float2 f2_b;
          f2_a.x =
              ComputeOutputFP4<IType, ScaleType>(smem_vec[2 * i].data.elt[smem_idx], encode_scale);
          f2_a.y = ComputeOutputFP4<IType, ScaleType>(smem_vec[2 * i + 1].data.elt[smem_idx],
                                                      encode_scale);
          f2_b.x = ComputeOutputFP4<IType, ScaleType>(smem_vec[2 * (i + 1)].data.elt[smem_idx],
                                                      encode_scale);
          f2_b.y = ComputeOutputFP4<IType, ScaleType>(smem_vec[2 * (i + 1) + 1].data.elt[smem_idx],
                                                      encode_scale);
          const uint32_t rbits =
              kApplyStochasticRounding ? get_rbits(rng, random_uint4, rnd_idx) : 0;
          // Convert to __nv_fp4x4_e2m1
          __nv_fp4x4_e2m1 out_4x = cvt_fp32_to_fp4_4x<kApplyStochasticRounding>(f2_a, f2_b, rbits);

          output_vec.data.elt[i] = reinterpret_cast<__nv_fp4x2_storage_t*>(&out_4x)[0];
          output_vec.data.elt[i + 1] = reinterpret_cast<__nv_fp4x2_storage_t*>(&out_4x)[1];
        }
        // Step 3.7: Store output_t
        if constexpr (kAligned) {
          output_vec.store_to(output_g + smem_idx * num_rows / kNFP4PerContainer);
        } else {
          if (r_g + smem_idx < row_length) {
            output_vec.store_to_elts(output_g + smem_idx * num_rows / kNFP4PerContainer, 0,
                                     num_ele);
          }
        }
      }
      // Step 3.8: Update output address, column index of shared memory (and row index of global
      // memory for not aligned case)
      output_g += stride_g / kNFP4PerContainer;
      c_s += c_stride;
      if constexpr (!kAligned) {
        r_g += c_stride * kNVecSMem;
      }
    }
  }
}  // NOLINT(readability/fn_size) 4over6 grows upstream's kernel past 500 lines

#ifdef __HIP_PLATFORM_AMD__
#include "common/transpose/rocm_quantize_nvfp4_tdm.cuh"
#endif

}  // namespace
}  // namespace quantize_transpose_nvfp4
#endif  // CUDA_VERSION >= 12080

namespace detail {

template <typename ScaleType>
void quantize_transpose_vector_blockwise_fp4_impl(
    const SimpleTensor& input, const SimpleTensor& global_amax, SimpleTensor& scale_inv,
    SimpleTensor& scale_inv_t, SimpleTensor& output, SimpleTensor& output_t, const float epsilon,
    const bool return_identity, const bool return_transpose, const bool pow2_scale,
    const bool swizzled_scale, const bool use_stochastic_rounding,
    const NVTETensor rng_state_tensor, const bool use_2d_quantization, const bool row_scaled_nvfp4,
    const SimpleTensor& noop_tensor, const int nvfp4_e4m3_max,
    const NVTENVFP44Over6Mode nvfp4_4over6_mode, cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION >= 12080

  // pow 2 scale is for MXFP4 since it's using E8M0 scaling
  // raise error if pow2_scale is true
  NVTE_CHECK(!pow2_scale, "No support for pow2_scale for MXFP4 for now");

  NVTE_CHECK(return_identity || return_transpose,
             "At least one of return_identity or return_transpose must be true.");

  NVTE_CHECK(!row_scaled_nvfp4 || (return_identity && !return_transpose),
             "Row-scaled NVFP4 quantization only supports rowwise quantization.");
  NVTE_CHECK(!row_scaled_nvfp4 || !use_2d_quantization,
             "Row-scaled NVFP4 quantization does not support 2D quantization.");

  const size_t row_length = input.shape.size() > 0 ? input.shape.at(input.shape.size() - 1) : 1u;
  size_t num_elements = row_length;
  size_t num_rows = 1;
  for (size_t i = 0; (i < input.shape.size() - 1) && (input.shape.size() > 0); ++i) {
    num_rows *= input.shape.at(i);
    num_elements *= input.shape.at(i);
  }

  // Early return if the input tensor is empty
  if (num_elements == 0) {
    return;
  }

  // gfx942 stores E4M3 as FNUZ (max 240), gfx950 as OCP (max 448). The quantizer must use the
  // same bound the GEMM's dequant does (rocm_gemm.cu:539), or the two disagree by 448/240.
#ifdef __HIP_PLATFORM_AMD__
  const float e4m3_max_for_arch = te_fp8_fnuz() ? 240.0f : static_cast<float>(nvfp4_e4m3_max);
#else
  const float e4m3_max_for_arch = static_cast<float>(nvfp4_e4m3_max);
#endif

  size_t scale_stride_x = 0;
  size_t scale_stride_y = 0;

  if (return_identity) {
    scale_stride_x = 1;
    scale_stride_y = scale_inv.shape[1];
  }

  size_t scale_t_stride_x = 0;
  size_t scale_t_stride_y = 0;

  if (return_transpose) {
    scale_t_stride_x = 1;
    scale_t_stride_y = scale_inv_t.shape[1];
  }

  using namespace transformer_engine::quantize_transpose_nvfp4;

#ifdef __HIP_PLATFORM_AMD__
  // Tile dimension is selected at compile time based on the target architecture.
  // The host still needs the runtime value for grid/smem computation.
  const int tile_dim = (cuda::sm_arch() >= 95) ? kTileDimGfx950 : kTileDimGfx942;
  const size_t num_blocks_x = DIVUP(row_length, static_cast<size_t>(tile_dim));
  const size_t num_blocks_y = DIVUP(num_rows, static_cast<size_t>(tile_dim));
#else
  const size_t num_blocks_x = DIVUP(row_length, static_cast<size_t>(kTileDim));
  const size_t num_blocks_y = DIVUP(num_rows, static_cast<size_t>(kTileDim));
#endif

  // noop tensor for cuda graph
  const float* noop_ptr = reinterpret_cast<const float*>(noop_tensor.dptr);

  const size_t* rng_state = nullptr;
  if (rng_state_tensor != nullptr) {
    Tensor& rng_state_te_tensor = *convertNVTETensor(rng_state_tensor);
    NVTE_CHECK(rng_state_te_tensor.dtype() == DType::kInt64,
               "RNG state should contain 2 64-bit values.");
    NVTE_CHECK(rng_state_te_tensor.data.shape == Shape{2},
               "Shape of the RNG state should be [2], but got ", rng_state_te_tensor.data.shape);
    rng_state = reinterpret_cast<const size_t*>(rng_state_te_tensor.data.dptr);
  }

#ifdef __HIP_PLATFORM_AMD__
  if (nvfp4_tdm::quantize(input, global_amax, scale_inv, scale_inv_t, output, output_t, num_rows,
                          row_length, return_identity, return_transpose, swizzled_scale,
                          use_stochastic_rounding, rng_state, use_2d_quantization,
                          row_scaled_nvfp4, nvfp4_4over6_mode, noop_ptr, e4m3_max_for_arch,
                          stream)) {
    return;
  }
#endif

  TRANSFORMER_ENGINE_TYPE_SWITCH_INPUT(
      input.dtype, InputType,

      TRANSFORMER_ENGINE_TYPE_SWITCH_FP4x2_ONLY(
          return_identity ? output.dtype : output_t.dtype, 2, OutputType,

          dim3 grid(num_blocks_x, num_blocks_y, 1);

          constexpr int kScaleBlockDim = 16; constexpr bool kPow2Scale = false;

#ifdef __HIP_PLATFORM_AMD__
          const bool full_tile = row_length % tile_dim == 0 && num_rows % tile_dim == 0;
#else
          const bool full_tile = row_length % kTileDim == 0 && num_rows % kTileDim == 0;
#endif

          TRANSFORMER_ENGINE_SWITCH_CONDITION(
              return_identity, kReturnIdentity,

              TRANSFORMER_ENGINE_SWITCH_CONDITION(
                  return_transpose, kReturnTranspose,

                  TRANSFORMER_ENGINE_SWITCH_CONDITION(
                      full_tile, kAligned,

                      TRANSFORMER_ENGINE_SWITCH_CONDITION(
                          swizzled_scale, kSwizzledScale,

                          TRANSFORMER_ENGINE_SWITCH_CONDITION(
                              use_stochastic_rounding, kApplyStochasticRounding,

                              TRANSFORMER_ENGINE_SWITCH_CONDITION(
                                  use_2d_quantization, kIs2DBlockScaling,

                                  TRANSFORMER_ENGINE_SWITCH_CONDITION(
                                      row_scaled_nvfp4, kRowScaledNVFP4,

                                      NVTE_SWITCH_4OVER6(
                                          nvfp4_4over6_mode != kNVTENVFP44Over6Disabled, kUse4Over6,

#ifdef __HIP_PLATFORM_AMD__
                                          size_t smem_bytes =
                                              smem_size_for_tile(tile_dim) * sizeof(InputType);
#else
                                          size_t smem_bytes = kSMemSize * sizeof(InputType);
#endif
                                          auto kernel = block_scaled_1d_cast_transpose_kernel<
                                              kReturnIdentity, kReturnTranspose, kPow2Scale,
                                              kAligned, float, InputType, OutputType, ScaleType,
                                              kSwizzledScale, kApplyStochasticRounding,
                                              kIs2DBlockScaling, kRowScaledNVFP4, kUse4Over6>;
                                          if (smem_bytes >= 48 * 1024) {
                                            cudaError_t err = cudaFuncSetAttribute(
                                                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                smem_bytes);
                                            NVTE_CHECK(err == cudaSuccess,
                                                       "Failed to set dynamic shared memory size.");
#ifdef __HIP_PLATFORM_AMD__
                                          } kernel<<<grid, tile_dim * 2, smem_bytes,
                                                     stream>>>(
#else
                                          } kernel<<<grid, kThreadsPerBlock, smem_bytes,
                                                     stream>>>(
#endif
                                              reinterpret_cast<const InputType*>(input.dptr),
                                              reinterpret_cast<const float*>(global_amax.dptr),
                                              reinterpret_cast<OutputType*>(output.dptr),
                                              reinterpret_cast<OutputType*>(output_t.dptr),
                                              reinterpret_cast<ScaleType*>(scale_inv.dptr),
                                              reinterpret_cast<ScaleType*>(scale_inv_t.dptr),
                                              row_length, num_rows, scale_stride_x, scale_stride_y,
                                              scale_t_stride_x, scale_t_stride_y, kScaleBlockDim,
                                              epsilon, rng_state, noop_ptr, e4m3_max_for_arch,
                                              nvfp4_4over6_mode ==
                                                  kNVTENVFP44Over6MinMSE);)  // kUse4Over6
                                      )                                      // kRowScaledNVFP4
                                  )                                          // kIs2DBlockScaling
                              )  // kApplyStochasticRounding
                          )      // kSwizzledScale
                      )          // kAligned
                  )              // kReturnTranspose
              )                  // kReturnIdentity
          )                      // OutputType
      )                          // InputType

  NVTE_CHECK_CUDA(cudaGetLastError());
#else
  NVTE_ERROR("FP4 support requires CUDA 12.8+, but compile-time CUDA version is ", CUDA_VERSION);
#endif  // CUDA_VERSION >= 12080
}

void quantize_transpose_vector_blockwise_fp4(
    const SimpleTensor& input, const SimpleTensor& global_amax, SimpleTensor& scale_inv,
    SimpleTensor& scale_inv_t, SimpleTensor& output, SimpleTensor& output_t, const float epsilon,
    const bool return_identity, const bool return_transpose, const bool pow2_scale,
    const bool swizzled_scale, const bool use_stochastic_rounding,
    const NVTETensor rng_state_tensor, const bool use_2d_quantization, const bool row_scaled_nvfp4,
    const SimpleTensor& noop_tensor, const int nvfp4_e4m3_max,
    const NVTENVFP44Over6Mode nvfp4_4over6_mode, cudaStream_t stream) {
  NVTE_API_CALL(quantize_transpose_vector_blockwise_fp4);

  NVTE_CHECK(return_identity || return_transpose,
             "At least one of return_identity or return_transpose must be true.");
  const DType scale_dtype = return_identity ? scale_inv.dtype : scale_inv_t.dtype;
  if (return_identity && return_transpose) {
    NVTE_CHECK(scale_inv.dtype == scale_inv_t.dtype,
               "Rowwise and columnwise NVFP4 scale tensors must have the same dtype (got ",
               to_string(scale_inv.dtype), " and ", to_string(scale_inv_t.dtype), ").");
  }

  TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(
      scale_dtype, ScaleType,
      quantize_transpose_vector_blockwise_fp4_impl<ScaleType>(
          input, global_amax, scale_inv, scale_inv_t, output, output_t, epsilon, return_identity,
          return_transpose, pow2_scale, swizzled_scale, use_stochastic_rounding, rng_state_tensor,
          use_2d_quantization, row_scaled_nvfp4, noop_tensor, nvfp4_e4m3_max, nvfp4_4over6_mode,
          stream);)
}

#ifdef __HIP_PLATFORM_AMD__
bool quantize_with_hadamard_transform_supported(const Tensor& input, const Tensor& output,
                                                const QuantizationConfig& config) {
  using namespace transformer_engine::quantize_transpose_nvfp4;
  const auto [num_rows, row_length] = input.flat_2d_dims();
  return config.nvfp4_4over6_mode == kNVTENVFP44Over6Disabled && !output.row_scaled_nvfp4 &&
         nvfp4_tdm::supported_rht(input.data, output.data, output.columnwise_data,
                                  output.scale_inv, output.columnwise_scale_inv, num_rows,
                                  row_length, config.nvfp4_2d_quantization,
                                  output.with_gemm_swizzled_scales);
}

void quantize_with_hadamard_transform(const Tensor& input, Tensor& output,
                                      const Tensor& hadamard_matrix,
                                      const QuantizationConfig& config, cudaStream_t stream) {
  using namespace transformer_engine::quantize_transpose_nvfp4;
  NVTE_CHECK(quantize_with_hadamard_transform_supported(input, output, config),
             "NVFP4 quantize with Hadamard transform does not support these tensors here.");
  NVTE_CHECK(hadamard_matrix.dtype() == DType::kBFloat16 &&
                 (hadamard_matrix.shape() == std::vector<size_t>{16, 16}),
             "Hadamard matrix must be a 16x16 BF16 tensor.");
  const auto [num_rows, row_length] = input.flat_2d_dims();
  const size_t* rng_state = nullptr;
  if (config.rng_state != nullptr) {
    const Tensor& rng_state_tensor = *convertNVTETensorCheck(config.rng_state);
    NVTE_CHECK(rng_state_tensor.dtype() == DType::kInt64 && rng_state_tensor.numel() == 2,
               "RNG state should contain 2 64-bit values.");
    rng_state = reinterpret_cast<const size_t*>(rng_state_tensor.data.dptr);
  }
  const float* noop = config.noop_tensor != nullptr
                          ? reinterpret_cast<const float*>(
                                convertNVTETensorCheck(config.noop_tensor)->data.dptr)
                          : nullptr;
  const float e4m3_max = static_cast<float>(output.get_nvfp4_scale_max());
  nvfp4_tdm::quantize_rht(input.data, output.amax, output.columnwise_amax, hadamard_matrix.data,
                          output.scale_inv, output.columnwise_scale_inv, output.data,
                          output.columnwise_data, num_rows, row_length, config.stochastic_rounding,
                          rng_state, noop, e4m3_max, stream);
}

bool group_quantize_nvfp4_tdm(const Tensor& input, const std::vector<Tensor*>& outputs,
                              const size_t* split_sections, const bool with_rht,
                              const uint16_t sign_mask, const QuantizationConfig& config,
                              cudaStream_t stream) {
  using namespace transformer_engine::quantize_transpose_nvfp4;
  return nvfp4_tdm::group_quantize(input, outputs, split_sections, with_rht, sign_mask, config,
                                   stream);
}
#endif  // __HIP_PLATFORM_AMD__

}  // namespace detail
}  // namespace transformer_engine
