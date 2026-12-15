/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/
#pragma once
//#include "hip/hip_runtime.h" //dummy include to prevent hipification adding this header

// gfx1250 MXFP8 quantize with the Tensor Data Mover: each wave moves its own BAND_Y-row band of a
// 128x128 chunk global->LDS->global and derives both scalings from LDS, so the waves only
// synchronize to combine dbias. The launchers at the end return false where TDM does not apply,
// leaving the work to the generic kernels. Like the other rocm_ headers, this expects its includer
// to have included the common headers.

#include "../../util/rocm_device_utils.cuh"
#include "../core/rocm_tdm_common.cuh"
#include "rocm_scale_layout.cuh"

namespace transformer_engine {
namespace dispatch {
namespace mxfp8 {
namespace tdm_kernel {

using common::find_group_chunk;
using common::find_tensor_from_offsets;
using common::reduce_dbias_tdm;
using common::use_tdm;
using common::wide_tdm_blocks;

constexpr size_t CHUNK_DIM_Y       = 128;
constexpr size_t CHUNK_DIM_X       = 128;
constexpr size_t THREADS_PER_CHUNK = 128;
constexpr size_t WAVE_SIZE         = 32;
constexpr size_t WAVES             = THREADS_PER_CHUNK / WAVE_SIZE;  // 4
constexpr size_t BAND_Y            = CHUNK_DIM_Y / WAVES;            // 32
constexpr size_t COLS_PER_LANE     = CHUNK_DIM_X / WAVE_SIZE;        // 4
constexpr size_t TILE_2D           = 32;  // 2D scaling shares a scale per TILE_2D x TILE_2D tile
constexpr size_t MULTI_MAX_TENSORS = 1024;
static_assert(CHUNK_DIM_Y == common::tdm_dbias_kernel::CHUNK_DIM_Y,
              "A dbias partial row covers a chunk");
// A paired block quantizes two adjacent chunks, so that its output rows and scale runs are 256
// bytes wide: on gfx1250 B0, narrower global and TDM stores reach about half the write bandwidth.
constexpr size_t PAIR_DIM_X   = 2 * CHUNK_DIM_X;
constexpr size_t PAIR_THREADS = 2 * THREADS_PER_CHUNK;

template <typename T>
using band_t = T[BAND_Y][CHUNK_DIM_X];
template <typename T>
using pair_band_t = T[BAND_Y][PAIR_DIM_X];

#ifdef __GFX12__
using common::cvt_from_float;

// The e8m0 scale rounds up, so scaled finite values stay within the FP8 range and need no clamp:
// this matches static_cast<OType> bit for bit, including Inf and NaN, at two values per instruction.
template <typename OType>
__device__ __forceinline__ uint32_t cvt_4x_to_fp8(const float x0, const float x1, const float x2,
                                                  const float x3) {
  int packed = 0;
  if constexpr (std::is_same_v<OType, transformer_engine::fp8e4m3>) {
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(x0, x1, packed, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(x2, x3, packed, true);
  } else {
    packed = __builtin_amdgcn_cvt_pk_bf8_f32(x0, x1, packed, false);
    packed = __builtin_amdgcn_cvt_pk_bf8_f32(x2, x3, packed, true);
  }
  return static_cast<uint32_t>(packed);
}

// With 2D scaling, byte t of tile_exponents is the biased exponent of the band's tile t; this
// returns the one of band column x.
__device__ __forceinline__ e8m0_t tile_exponent(const uint32_t tile_exponents, const int x) {
  return static_cast<e8m0_t>(tile_exponents >> (x / static_cast<int>(TILE_2D) * 8));
}

// Rowwise MXFP8 of a band in LDS into the first CHUNK_DIM_X columns of out: per step, 8 lanes cover
// a row with 16 elements each and a lane pair shares a scale, or with IS_2D the one of its tile.
// Writes the scales of the first valid_rows rows and valid_scales scale columns from first_scale
// on, at their offsets in layout from scales, and returns the lane's amax, which IS_2D leaves at 0.
template <typename IType, typename OType, size_t SCALE_DIM_X, bool IS_2D = false,
          size_t OUT_COLS = CHUNK_DIM_X>
__device__ __forceinline__ float quantize_band_rowwise(const band_t<IType> &in,
                                                       OType (&out)[BAND_Y][OUT_COLS],
                                                       e8m0_t *const scales,
                                                       const ScaleLayout &layout,
                                                       const size_t first_scale,
                                                       const size_t valid_rows,
                                                       const size_t valid_scales,
                                                       const uint32_t tile_exponents = 0) {
  constexpr size_t ELEMS           = 16;
  constexpr size_t LANES_PER_ROW   = CHUNK_DIM_X / ELEMS;        // 8
  constexpr size_t ROWS_PER_STEP   = WAVE_SIZE / LANES_PER_ROW;  // 4
  constexpr size_t LANES_PER_SCALE = SCALE_DIM_X / ELEMS;        // 2
  const int lane          = threadIdx.x % WAVE_SIZE;
  const int lane_offset_Y = lane / LANES_PER_ROW;
  const int lane_offset_X = (lane % LANES_PER_ROW) * ELEMS;
  const size_t scale_offset_X = lane_offset_X / SCALE_DIM_X;
  float amax = 0;
#pragma unroll
  for (int step = 0; step < BAND_Y / ROWS_PER_STEP; step++) {
    const size_t y = step * ROWS_PER_STEP + lane_offset_Y;
    Vec<IType, ELEMS> x;
    x.load_from(&in[y][lane_offset_X]);
    e8m0_t biased_exponent;
    if constexpr (IS_2D) {
      biased_exponent = tile_exponent(tile_exponents, lane_offset_X);
    } else {
      // Initial amax as NaN, which loses all comparisons unless the other value is also NaN,
      // so per-block amax will be NaN if all values in the block are NaN.
      float thread_amax = __int_as_float(0x7FC00000);
#pragma unroll
      for (int j = 0; j < ELEMS; j++) {
        thread_amax = fmaxf(thread_amax, fabsf(static_cast<float>(x.data.elt[j])));
      }
      amax = fmaxf(amax, thread_amax);
      const float scale_amax = rocm_subwarp_allreduce<LANES_PER_SCALE>(thread_amax, rocm_op::max{});
      biased_exponent = ptx::float_to_e8m0(scale_amax * Quantized_Limits<OType>::max_norm_rcp);
    }
    if (lane % LANES_PER_SCALE == 0 && y < valid_rows && scale_offset_X < valid_scales) {
      scales[layout.offset(y, first_scale + scale_offset_X)] = biased_exponent;
    }
    const float block_scale_inverse = ptx::exp2f_rcp<float>(biased_exponent);
    uint32_t packed[ELEMS / 4];
#pragma unroll
    for (int p = 0; p < ELEMS / 4; p++) {
      packed[p] = cvt_4x_to_fp8<OType>(static_cast<float>(x.data.elt[4 * p]) * block_scale_inverse,
                                       static_cast<float>(x.data.elt[4 * p + 1]) * block_scale_inverse,
                                       static_cast<float>(x.data.elt[4 * p + 2]) * block_scale_inverse,
                                       static_cast<float>(x.data.elt[4 * p + 3]) * block_scale_inverse);
    }
    Vec<OType, ELEMS> o;
    memcpy(&o.data, packed, sizeof(packed));
    o.store_to(&out[y][lane_offset_X]);
  }
  return amax;
}

// Raises col_amax to the amaxes of the lane's COLS_PER_LANE adjacent columns of a band in LDS.
template <typename IType>
__device__ __forceinline__ void band_column_amaxes(const band_t<IType> &in,
                                                   float (&col_amax)[COLS_PER_LANE]) {
  const int lane_offset_X = (threadIdx.x % WAVE_SIZE) * COLS_PER_LANE;
#pragma unroll
  for (int y = 0; y < BAND_Y; y++) {
    Vec<IType, COLS_PER_LANE> x;
    x.load_from(&in[y][lane_offset_X]);
#pragma unroll
    for (int i = 0; i < COLS_PER_LANE; i++) {
      col_amax[i] = fmaxf(col_amax[i], fabsf(static_cast<float>(x.data.elt[i])));
    }
  }
}

// Colwise MXFP8 of a band in LDS into the first CHUNK_DIM_X columns of out: each lane owns
// COLS_PER_LANE adjacent columns, with one pass for the amaxes and one to convert, or with IS_2D
// only the latter, with the scales of the tiles. Writes the scales of the first valid_cols columns,
// col_stride apart from scales, and returns the lane's amax, which IS_2D leaves at 0.
template <typename IType, typename OType, bool IS_2D = false, size_t OUT_COLS = CHUNK_DIM_X>
__device__ __forceinline__ float quantize_band_colwise(const band_t<IType> &in,
                                                       OType (&out)[BAND_Y][OUT_COLS],
                                                       e8m0_t *const scales,
                                                       const size_t col_stride,
                                                       const size_t valid_cols,
                                                       const uint32_t tile_exponents = 0) {
  const int lane_offset_X = (threadIdx.x % WAVE_SIZE) * COLS_PER_LANE;
  // NaN-seeded as in quantize_band_rowwise; the lane's amax below still ignores NaN.
  float col_amax[COLS_PER_LANE];
#pragma unroll
  for (int i = 0; i < COLS_PER_LANE; i++) {
    col_amax[i] = __int_as_float(0x7FC00000);
  }
  if constexpr (!IS_2D) {
    band_column_amaxes(in, col_amax);
  }
  float amax = 0;
  float block_scale_inverse[COLS_PER_LANE];
#pragma unroll
  for (int i = 0; i < COLS_PER_LANE; i++) {
    amax = fmaxf(amax, col_amax[i]);
    const e8m0_t biased_exponent =
        IS_2D ? tile_exponent(tile_exponents, lane_offset_X)
              : ptx::float_to_e8m0(col_amax[i] * Quantized_Limits<OType>::max_norm_rcp);
    if (static_cast<size_t>(lane_offset_X + i) < valid_cols) {
      scales[(lane_offset_X + i) * col_stride] = biased_exponent;
    }
    block_scale_inverse[i] = ptx::exp2f_rcp<float>(biased_exponent);
  }
#pragma unroll
  for (int y = 0; y < BAND_Y; y++) {
    Vec<IType, COLS_PER_LANE> x;
    x.load_from(&in[y][lane_offset_X]);
    Vec<OType, COLS_PER_LANE> o;
    o.data.vec = cvt_4x_to_fp8<OType>(static_cast<float>(x.data.elt[0]) * block_scale_inverse[0],
                                      static_cast<float>(x.data.elt[1]) * block_scale_inverse[1],
                                      static_cast<float>(x.data.elt[2]) * block_scale_inverse[2],
                                      static_cast<float>(x.data.elt[3]) * block_scale_inverse[3]);
    o.store_to(&out[y][lane_offset_X]);
  }
  return amax;
}

constexpr size_t PAIR_SCALES = PAIR_DIM_X / 32;  // rowwise scales per row of a paired block

// Writes a paired block's rowwise scales from stage[row][j], those of the first valid_rows rows and
// valid_scales scales, to scales in layout, which points at the block's first row and scale (a
// multiple of 4). With all of them valid, a row's 8 compact scales, or 4 rows of a pre-swizzled
// group, go out in one store.
__device__ __forceinline__ void store_rowwise_scales(
    const e8m0_t (&stage)[CHUNK_DIM_Y][PAIR_SCALES], e8m0_t *const scales,
    const ScaleLayout &layout, const size_t valid_rows, const size_t valid_scales) {
  const int t = threadIdx.x;
  if (valid_rows == CHUNK_DIM_Y && valid_scales == PAIR_SCALES) {
    if (layout.preswizzled) {
      constexpr int THREADS_PER_GROUP = CHUNK_DIM_Y / 4;
      if (t >= PAIR_SCALES / 4 * THREADS_PER_GROUP) {
        return;
      }
      const int group = t / THREADS_PER_GROUP;
      const int row   = t % THREADS_PER_GROUP * 4;
      e8m0_t *const dst = scales + layout.offset(row, group * 4);
      uint32_t words[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        memcpy(&words[i], &stage[row + i][group * 4], sizeof(uint32_t));
      }
      if (reinterpret_cast<uintptr_t>(dst) % sizeof(uint4) == 0) {
        *reinterpret_cast<uint4 *>(dst) = uint4{words[0], words[1], words[2], words[3]};
      } else {
        memcpy(dst, words, sizeof(words));
      }
    } else if (t < CHUNK_DIM_Y) {
      e8m0_t *const dst = scales + layout.offset(t, 0);
      if (reinterpret_cast<uintptr_t>(dst) % sizeof(uint2) == 0) {
        *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(stage[t]);
      } else {
        memcpy(dst, stage[t], PAIR_SCALES);
      }
    }
    return;
  }
  for (size_t i = t; i < CHUNK_DIM_Y * PAIR_SCALES; i += PAIR_THREADS) {
    const size_t row = i / PAIR_SCALES;
    const size_t j   = i % PAIR_SCALES;
    if (row < valid_rows && j < valid_scales) {
      scales[layout.offset(row, j)] = stage[row][j];
    }
  }
}

// Writes a paired block's colwise scales from stage[band][col], those of the first valid_bands
// bands and valid_cols columns, to scales in layout, which points at the block's first column and
// scale row (a multiple of 4). With all of them valid, 8 compact scales of a band, or the 4 bands'
// scales of 4 pre-swizzled columns, go out in one store.
__device__ __forceinline__ void store_colwise_scales(const e8m0_t (&stage)[WAVES][PAIR_DIM_X],
                                                     e8m0_t *const scales,
                                                     const ScaleLayout &layout,
                                                     const size_t valid_bands,
                                                     const size_t valid_cols) {
  static_assert(WAVES == 4, "The bands of a chunk are one pre-swizzled group");
  const int t = threadIdx.x;
  if (valid_bands == WAVES && valid_cols == PAIR_DIM_X) {
    if (layout.preswizzled) {
      if (t >= PAIR_DIM_X / 4) {
        return;
      }
      const int col = t * 4;
      e8m0_t *const dst = scales + layout.offset(col, 0);
      uint32_t words[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        words[i] = static_cast<uint32_t>(stage[0][col + i]) |
                   static_cast<uint32_t>(stage[1][col + i]) << 8 |
                   static_cast<uint32_t>(stage[2][col + i]) << 16 |
                   static_cast<uint32_t>(stage[3][col + i]) << 24;
      }
      if (reinterpret_cast<uintptr_t>(dst) % sizeof(uint4) == 0) {
        *reinterpret_cast<uint4 *>(dst) = uint4{words[0], words[1], words[2], words[3]};
      } else {
        memcpy(dst, words, sizeof(words));
      }
    } else {
      constexpr int THREADS_PER_BAND = PAIR_DIM_X / sizeof(uint2);
      if (t >= WAVES * THREADS_PER_BAND) {
        return;
      }
      const int band = t / THREADS_PER_BAND;
      const int col  = t % THREADS_PER_BAND * sizeof(uint2);
      e8m0_t *const dst = scales + layout.offset(col, band);
      if (reinterpret_cast<uintptr_t>(dst) % sizeof(uint2) == 0) {
        *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(&stage[band][col]);
      } else {
        memcpy(dst, &stage[band][col], sizeof(uint2));
      }
    }
    return;
  }
  for (size_t i = t; i < WAVES * PAIR_DIM_X; i += PAIR_THREADS) {
    const size_t band = i / PAIR_DIM_X;
    const size_t col  = i % PAIR_DIM_X;
    if (band < valid_bands && col < valid_cols) {
      scales[layout.offset(col, band)] = stage[band][col];
    }
  }
}

// After the barrier that completes a paired block's tiles and staged scales (rowwise_stage as
// [CHUNK_DIM_Y][PAIR_SCALES], colwise_stage as [WAVES][PAIR_DIM_X]): the two waves of band each
// store half of its rows, all PAIR_DIM_X columns, and the block writes the scales. The block starts
// at row chunk_offset_Y, within the tensor, and column pair_offset_X.
template <typename OType, bool ROWWISE, bool COLWISE>
__device__ __forceinline__ void store_pair(
    OType *const output_rowwise, OType *const output_colwise,
    const pair_band_t<OType> &pair_rowwise, const pair_band_t<OType> &pair_colwise,
    const e8m0_t *const rowwise_stage, const e8m0_t *const colwise_stage,
    e8m0_t *const scales_rowwise, e8m0_t *const scales_colwise, const ScaleLayout &rowwise_scales,
    const ScaleLayout &colwise_scales, const size_t rows, const size_t cols,
    const size_t chunk_offset_Y, const size_t pair_offset_X, const int band, const int half) {
  constexpr size_t SCALE_DIM = PAIR_DIM_X / PAIR_SCALES;
  using half_band_t = OType[BAND_Y / 2][PAIR_DIM_X];
  const size_t band_offset_Y = chunk_offset_Y + band * BAND_Y;
  if (band_offset_Y < rows) {
    const size_t row = band_offset_Y + half * (BAND_Y / 2);
    if constexpr (ROWWISE) {
      tdm::store_2d(output_rowwise,
                    *reinterpret_cast<const half_band_t *>(pair_rowwise[half * (BAND_Y / 2)]),
                    rows, cols, cols, row, pair_offset_X);
    }
    if constexpr (COLWISE) {
      tdm::store_2d(output_colwise,
                    *reinterpret_cast<const half_band_t *>(pair_colwise[half * (BAND_Y / 2)]),
                    rows, cols, cols, row, pair_offset_X);
    }
  }
  const size_t valid_rows =
      rows - chunk_offset_Y < CHUNK_DIM_Y ? rows - chunk_offset_Y : CHUNK_DIM_Y;
  if constexpr (ROWWISE) {
    const size_t first_scale = pair_offset_X / SCALE_DIM;
    // Like the 128-wide chunks of the generic kernel, compact scales also fill the scale padding.
    const size_t scales_end =
        rowwise_scales.preswizzled ? DIVUP(cols, SCALE_DIM) : rowwise_scales.m_stride;
    const size_t valid_scales = scales_end <= first_scale ? 0
                                : scales_end - first_scale < PAIR_SCALES
                                    ? scales_end - first_scale
                                    : PAIR_SCALES;
    store_rowwise_scales(
        *reinterpret_cast<const e8m0_t(*)[CHUNK_DIM_Y][PAIR_SCALES]>(rowwise_stage),
        scales_rowwise + rowwise_scales.offset(chunk_offset_Y, first_scale), rowwise_scales,
        valid_rows, valid_scales);
  }
  if constexpr (COLWISE) {
    const size_t valid_cols =
        cols - pair_offset_X < PAIR_DIM_X ? cols - pair_offset_X : PAIR_DIM_X;
    store_colwise_scales(
        *reinterpret_cast<const e8m0_t(*)[WAVES][PAIR_DIM_X]>(colwise_stage),
        scales_colwise + colwise_scales.offset(pair_offset_X, chunk_offset_Y / SCALE_DIM),
        colwise_scales, DIVUP(valid_rows, BAND_Y), valid_cols);
  }
}
#endif  // __GFX12__

// Quantizes chunk (chunk_Y, chunk_X) of a rows x cols tensor, or with PAIRED, a block of twice the
// waves, chunks (chunk_Y, chunk_X) and (chunk_Y, chunk_X + 1), and writes the dbias partials to row
// dbias_row of dbias_workspace. IS_2D scales TILE_2D x TILE_2D tiles instead of rows and columns.
// PAIRED blocks stage each band's outputs and scales in LDS, so that its two waves store them as
// 256-byte runs after a barrier.
template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType, size_t SCALE_DIM_Y,
          size_t SCALE_DIM_X, bool IS_2D, bool PAIRED>
__device__ __forceinline__ void quantize_chunk(
    const IType *input_ptr, const IType *act_input_ptr, OType *output_rowwise,
    OType *output_colwise, e8m0_t *scales_rowwise, e8m0_t *scales_colwise,
    float *dbias_workspace, float *amax_ptr, const size_t rows, const size_t cols,
    const ScaleLayout &rowwise_scales, const ScaleLayout &colwise_scales, const size_t chunk_Y,
    const size_t chunk_X, const size_t dbias_row) {
#ifdef __GFX12__
  constexpr bool USE_ROWWISE_SCALING = SCALE_DIM_X > 1;
  constexpr bool USE_COLWISE_SCALING = SCALE_DIM_Y > 1;
  constexpr bool COMPUTE_ACTIVATIONS = IS_ACT || IS_DACT;
  constexpr size_t BLOCK_WAVES    = PAIRED ? 2 * WAVES : WAVES;
  constexpr size_t OUT_BAND_BYTES = sizeof(band_t<OType>);
  constexpr size_t OUT_BYTES      = (USE_ROWWISE_SCALING + USE_COLWISE_SCALING) * OUT_BAND_BYTES;
  constexpr size_t ACT_BYTES      = IS_DACT ? sizeof(band_t<IType>) : 0;
  constexpr size_t AUX_BYTES      = std::max({OUT_BYTES, ACT_BYTES, size_t{1}});
  static_assert(!USE_COLWISE_SCALING || SCALE_DIM_Y == BAND_Y,
                "A band must be one colwise scale block");
  static_assert(!IS_2D || TILE_2D == BAND_Y, "A band must be one row of tiles");
  static_assert(!PAIRED || !USE_ROWWISE_SCALING || SCALE_DIM_X == PAIR_DIM_X / PAIR_SCALES,
                "PAIR_SCALES are the rowwise scales of a paired row");

  __shared__ alignas(128) band_t<IType> in_sh[BLOCK_WAVES];
  // Stages the activation input of DACT, then holds the outputs once in_sh has the activations.
  // With PAIRED, the two waves of a band are adjacent and share their outputs as pair_band_t.
  __shared__ alignas(128) unsigned char aux_sh[BLOCK_WAVES][AUX_BYTES];
  __shared__ alignas(16) e8m0_t rowwise_stage[PAIRED && USE_ROWWISE_SCALING ? CHUNK_DIM_Y : 1]
                                             [PAIR_SCALES];
  __shared__ alignas(16) e8m0_t colwise_stage[PAIRED && USE_COLWISE_SCALING ? WAVES : 1]
                                             [PAIR_DIM_X];

  const int wave          = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE_SIZE);
  const int band          = PAIRED ? wave % WAVES : wave;
  const int half          = PAIRED ? wave / WAVES : 0;
  const int slot          = PAIRED ? band * 2 + half : wave;
  const int lane          = threadIdx.x % WAVE_SIZE;
  const int lane_offset_X = lane * COLS_PER_LANE;
  const size_t band_offset_Y  = chunk_Y * CHUNK_DIM_Y + band * BAND_Y;
  const size_t pair_offset_X  = chunk_X * CHUNK_DIM_X;
  const size_t chunk_offset_X = (chunk_X + half) * CHUNK_DIM_X;
  auto &in          = in_sh[wave];
  auto &act_in      = *reinterpret_cast<band_t<IType> *>(aux_sh[slot]);
  auto &out_rowwise = *reinterpret_cast<band_t<OType> *>(aux_sh[slot]);
  auto &out_colwise =
      *reinterpret_cast<band_t<OType> *>(aux_sh[slot] + (USE_ROWWISE_SCALING ? OUT_BAND_BYTES : 0));
  auto &pair_rowwise = *reinterpret_cast<pair_band_t<OType> *>(aux_sh[PAIRED ? band * 2 : 0]);
  auto &pair_colwise = *reinterpret_cast<pair_band_t<OType> *>(
      aux_sh[PAIRED ? band * 2 : 0] + (USE_ROWWISE_SCALING ? sizeof(pair_band_t<OType>) : 0));
  // A wave's half of its band's pair_band_t: its CHUNK_DIM_X columns, with the pair's row pitch.
  using pair_view_t = OType[BAND_Y][PAIR_DIM_X];
  auto &half_rowwise = *reinterpret_cast<pair_view_t *>(&pair_rowwise[0][half * CHUNK_DIM_X]);
  auto &half_colwise = *reinterpret_cast<pair_view_t *>(&pair_colwise[0][half * CHUNK_DIM_X]);
  // Out-of-bounds elements are zero in LDS and every activation (or derivative times a zero
  // gradient) keeps them zero, so they leave the amaxes and dbias unchanged.
  float amax = 0;
  float partial_dbias[COLS_PER_LANE] = {};
  // A paired block's second chunk may lie past the last column.
  const bool active = band_offset_Y < rows && chunk_offset_X < cols;

  if (active) {
    tdm::load_2d(in, input_ptr, rows, cols, cols, band_offset_Y, chunk_offset_X);
    if constexpr (IS_DACT) {
      tdm::load_2d(act_in, act_input_ptr, rows, cols, cols, band_offset_Y, chunk_offset_X);
    }
    tdm::wait<0>();

    if constexpr (COMPUTE_ACTIVATIONS || IS_DBIAS) {
      // Activations in place; a lane owns COLS_PER_LANE columns, so it also sums their dbias.
#pragma unroll
      for (int y = 0; y < BAND_Y; y++) {
        Vec<IType, COLS_PER_LANE> x;
        Vec<IType, COLS_PER_LANE> a;
        x.load_from(&in[y][lane_offset_X]);
        if constexpr (IS_DACT) {
          a.load_from(&act_in[y][lane_offset_X]);
        }
#pragma unroll
        for (int i = 0; i < COLS_PER_LANE; i++) {
          float elt = static_cast<float>(x.data.elt[i]);
          if constexpr (IS_ACT) {
            elt = OP(elt, {});
          }
          if constexpr (IS_DACT) {
            elt *= OP(static_cast<float>(a.data.elt[i]), {});
          }
          if constexpr (IS_DBIAS) {
            partial_dbias[i] += elt;
          }
          if constexpr (COMPUTE_ACTIVATIONS) {
            x.data.elt[i] = cvt_from_float<IType>(elt);
          }
        }
        if constexpr (COMPUTE_ACTIVATIONS) {
          x.store_to(&in[y][lane_offset_X]);
        }
      }
      if constexpr (IS_DACT) {
        asm volatile("" ::: "memory");  // the outputs overwrite act_in through another type
      }
    }
  }
  if constexpr (PAIRED && IS_DACT) {
    __syncthreads();  // a band's outputs overwrite the act_in of both of its waves
  }

  if (active) {
    // The amax of a tile scales all its elements; in the colwise layout, its lanes are adjacent.
    uint32_t tile_exponents = 0;
    if constexpr (IS_2D) {
      constexpr int TILE_LANES = TILE_2D / COLS_PER_LANE;  // 8
      // NaN-seeded so that an all-NaN tile gets the NaN scale; amax below still ignores NaN.
      float col_amax[COLS_PER_LANE];
#pragma unroll
      for (int i = 0; i < COLS_PER_LANE; i++) {
        col_amax[i] = __int_as_float(0x7FC00000);
      }
      band_column_amaxes(in, col_amax);
      float lane_amax = __int_as_float(0x7FC00000);
#pragma unroll
      for (int i = 0; i < COLS_PER_LANE; i++) {
        lane_amax = fmaxf(lane_amax, col_amax[i]);
      }
      amax = fmaxf(amax, lane_amax);
      const int biased_exponent =
          ptx::float_to_e8m0(rocm_subwarp_allreduce<TILE_LANES>(lane_amax, rocm_op::max{}) *
                             Quantized_Limits<OType>::max_norm_rcp);
#pragma unroll
      for (int t = 0; t < CHUNK_DIM_X / TILE_2D; t++) {
        tile_exponents |=
            static_cast<uint32_t>(__builtin_amdgcn_readlane(biased_exponent, t * TILE_LANES))
            << (8 * t);
      }
    }

    if constexpr (USE_ROWWISE_SCALING) {
      if constexpr (PAIRED) {
        amax = fmaxf(amax, quantize_band_rowwise<IType, OType, SCALE_DIM_X, IS_2D>(
                               in, half_rowwise, rowwise_stage[band * BAND_Y],
                               compact_scale_layout(PAIR_SCALES, false),
                               half * (CHUNK_DIM_X / SCALE_DIM_X), BAND_Y,
                               CHUNK_DIM_X / SCALE_DIM_X, tile_exponents));
      } else {
        const size_t first_scale = chunk_offset_X / SCALE_DIM_X;
        // Like the 128-wide chunks of the generic kernel, compact scales also fill the scale
        // padding.
        const size_t scales_end =
            rowwise_scales.preswizzled ? DIVUP(cols, SCALE_DIM_X) : rowwise_scales.m_stride;
        amax = fmaxf(amax, quantize_band_rowwise<IType, OType, SCALE_DIM_X, IS_2D>(
                               in, out_rowwise,
                               scales_rowwise + rowwise_scales.offset(band_offset_Y, 0),
                               rowwise_scales, first_scale, rows - band_offset_Y,
                               scales_end - first_scale, tile_exponents));
        tdm::store_2d(output_rowwise, out_rowwise, rows, cols, cols, band_offset_Y,
                      chunk_offset_X);
      }
    }
    if constexpr (USE_COLWISE_SCALING) {
      if constexpr (PAIRED) {
        amax = fmaxf(amax, quantize_band_colwise<IType, OType, IS_2D>(
                               in, half_colwise, &colwise_stage[band][half * CHUNK_DIM_X], 1,
                               CHUNK_DIM_X, tile_exponents));
      } else {
        amax = fmaxf(amax, quantize_band_colwise<IType, OType, IS_2D>(
                               in, out_colwise,
                               scales_colwise + colwise_scales.offset(
                                                    chunk_offset_X, band_offset_Y / SCALE_DIM_Y),
                               colwise_scales.m_stride, cols - chunk_offset_X, tile_exponents));
        tdm::store_2d(output_colwise, out_colwise, rows, cols, cols, band_offset_Y,
                      chunk_offset_X);
      }
    }
  }

  if constexpr (PAIRED) {
    __syncthreads();
    store_pair<OType, USE_ROWWISE_SCALING, USE_COLWISE_SCALING>(
        output_rowwise, output_colwise, pair_rowwise, pair_colwise, &rowwise_stage[0][0],
        &colwise_stage[0][0], scales_rowwise, scales_colwise, rowwise_scales, colwise_scales, rows,
        cols, chunk_Y * CHUNK_DIM_Y, pair_offset_X, band, half);
  }

  if constexpr (IS_DBIAS) {
    // Every wave leaves its column sums in its consumed in_sh band.
    asm volatile("" ::: "memory");  // in_sh is reused as float
    Vec<float, COLS_PER_LANE> partial;
#pragma unroll
    for (int i = 0; i < COLS_PER_LANE; i++) {
      partial.data.elt[i] = partial_dbias[i];
    }
    partial.store_to(reinterpret_cast<float *>(in_sh[wave]) + lane_offset_X);
    __syncthreads();
    // A thread per column; the waves of a block's chunk half are half * WAVES + band.
    const int col_half     = PAIRED ? threadIdx.x / CHUNK_DIM_X : 0;
    const int col_in_chunk = threadIdx.x % CHUNK_DIM_X;
    const size_t col = pair_offset_X + col_half * CHUNK_DIM_X + col_in_chunk;
    if (col < cols) {
      float dbias = 0;
#pragma unroll
      for (int w = 0; w < WAVES; w++) {
        dbias += reinterpret_cast<const float *>(in_sh[col_half * WAVES + w])[col_in_chunk];
      }
      dbias_workspace[dbias_row * cols + col] = dbias;
    }
  }

  if (amax_ptr != nullptr) {
    const float wave_amax = rocm_subwarp_allreduce<WAVE_SIZE>(amax, rocm_op::max{});
    if (lane == 0) {
      rocm_raise_amax(amax_ptr, nullptr, 0, wave_amax);
    }
  }
  tdm::wait<0>();
#endif  // __GFX12__
}

template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType, size_t SCALE_DIM_Y,
          size_t SCALE_DIM_X, bool IS_2D, bool PAIRED>
__global__ void __launch_bounds__(PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK)
    quantize_mxfp8_tdm_kernel(const IType *input, const IType *act_input, OType *output_rowwise,
                              OType *output_colwise, e8m0_t *scales_rowwise,
                              e8m0_t *scales_colwise, const float *noop, float *dbias_workspace,
                              float *amax, const size_t rows, const size_t cols,
                              const ScaleLayout rowwise_scales, const ScaleLayout colwise_scales) {
  if constexpr (!IS_DBIAS && !IS_DACT && !IS_ACT) {
    if (noop != nullptr && noop[0] == 1.0f) {
      return;
    }
  }
  quantize_chunk<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType, OType, SCALE_DIM_Y, SCALE_DIM_X,
                 IS_2D, PAIRED>(input, act_input, output_rowwise, output_colwise, scales_rowwise,
                                scales_colwise, dbias_workspace, amax, rows, cols, rowwise_scales,
                                colwise_scales, blockIdx.y, PAIRED ? 2 * blockIdx.x : blockIdx.x,
                                blockIdx.y);
}

// With a common last dimension, the tensors each have a multiple of CHUNK_DIM_Y rows, so no chunk
// of the 2D grid of PAIRED blocks straddles two of them, and the dbias partials of chunk row
// blockIdx.y go to that workspace row. Otherwise, the 1D grid has a block per chunk of
// find_group_chunk and no dbias.
template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &), typename IType, typename OType, size_t SCALE_DIM_Y,
          size_t SCALE_DIM_X, bool IS_2D, bool PAIRED>
__global__ void __launch_bounds__(PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK)
    grouped_quantize_mxfp8_tdm_kernel(const IType *input, const IType *act_input,
                                      OType *output_rowwise, OType *output_colwise,
                                      e8m0_t *scales_rowwise, e8m0_t *scales_colwise,
                                      const float *noop, float *dbias_workspace, float *amax,
                                      const size_t first_logical_dim, const size_t last_logical_dim,
                                      const size_t num_tensors, const int64_t *offsets_ptr,
                                      const int64_t *first_dims_ptr,
                                      const int64_t *last_dims_ptr) {
  if constexpr (!IS_DBIAS && !IS_DACT && !IS_ACT) {
    if (noop != nullptr && noop[0] == 1.0f) {
      return;
    }
  }
  size_t tensor_offset;
  size_t rows;
  size_t cols;
  size_t chunk_Y;
  size_t chunk_X;
  size_t scales_offset_rowwise;
  size_t scales_offset_colwise;
  if (PAIRED || last_dims_ptr == nullptr) {
    cols = last_logical_dim;
    const size_t chunk_offset_Y = static_cast<size_t>(blockIdx.y) * CHUNK_DIM_Y;
    size_t tensor_id;
    if (offsets_ptr == nullptr) {
      const size_t rows_per_tensor = first_logical_dim / num_tensors;
      tensor_id = chunk_offset_Y / rows_per_tensor;
      tensor_offset = tensor_id * rows_per_tensor * cols;
    } else {
      tensor_id = find_tensor_from_offsets(offsets_ptr, num_tensors, chunk_offset_Y * cols);
      tensor_offset = static_cast<size_t>(offsets_ptr[tensor_id]);
    }
    rows = first_dims_ptr != nullptr ? static_cast<size_t>(first_dims_ptr[tensor_id])
                                     : first_logical_dim / num_tensors;
    const size_t tensor_offset_Y = tensor_offset / cols;
    chunk_Y = blockIdx.y - tensor_offset_Y / CHUNK_DIM_Y;
    chunk_X = PAIRED ? 2 * blockIdx.x : blockIdx.x;
    scales_offset_rowwise = tensor_offset_Y * DIVUP(cols, SCALE_DIM_X);
    scales_offset_colwise = tensor_offset_Y / SCALE_DIM_Y * cols;
  } else {
    const auto chunk = find_group_chunk<CHUNK_DIM_Y, CHUNK_DIM_X>(
        blockIdx.x, num_tensors, first_logical_dim, offsets_ptr, first_dims_ptr, last_dims_ptr);
    tensor_offset = chunk.offset;
    rows = chunk.rows;
    cols = chunk.cols;
    chunk_Y = chunk.chunk_Y;
    chunk_X = chunk.chunk_X;
    // Both dimensions are divisible by the scale blocks.
    scales_offset_rowwise = tensor_offset / SCALE_DIM_X;
    scales_offset_colwise = tensor_offset / SCALE_DIM_Y;
  }
  if (chunk_Y * CHUNK_DIM_Y >= rows) {
    return;
  }
  constexpr bool ROWWISE = SCALE_DIM_X > 1;
  constexpr bool COLWISE = SCALE_DIM_Y > 1;
  quantize_chunk<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType, OType, SCALE_DIM_Y, SCALE_DIM_X,
                 IS_2D, PAIRED>(input + tensor_offset,
                                IS_DACT ? act_input + tensor_offset : nullptr,
                        ROWWISE ? output_rowwise + tensor_offset : nullptr,
                        COLWISE ? output_colwise + tensor_offset : nullptr,
                        ROWWISE ? scales_rowwise + scales_offset_rowwise : nullptr,
                        COLWISE ? scales_colwise + scales_offset_colwise : nullptr,
                        dbias_workspace, amax, rows, cols,
                        compact_scale_layout(DIVUP(cols, SCALE_DIM_X), false),
                        compact_scale_layout(cols, true), chunk_Y, chunk_X, blockIdx.y);
}

struct MultiQuantizeArgs {
  const void *input[MULTI_MAX_TENSORS];
  void *output_rowwise[MULTI_MAX_TENSORS];
  void *output_colwise[MULTI_MAX_TENSORS];
  void *scales_rowwise[MULTI_MAX_TENSORS];
  void *scales_colwise[MULTI_MAX_TENSORS];
  float *amax[MULTI_MAX_TENSORS];
  uint32_t rows[MULTI_MAX_TENSORS];
  uint32_t cols[MULTI_MAX_TENSORS];
  uint32_t scale_stride_rowwise[MULTI_MAX_TENSORS];
  uint32_t scale_stride_colwise[MULTI_MAX_TENSORS];
  // The padded rows of pre-swizzled rowwise scales
  uint32_t scale_rows_rowwise[MULTI_MAX_TENSORS];
  // Tensor t owns chunk rows [first_chunk_Y[t], first_chunk_Y[t + 1]).
  uint32_t first_chunk_Y[MULTI_MAX_TENSORS + 1];
  int num_tensors;
  bool preswizzled;
};

template <typename IType, typename OType, size_t SCALE_DIM_Y, size_t SCALE_DIM_X, bool PAIRED>
__global__ void __launch_bounds__(PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK)
    multi_quantize_mxfp8_tdm_kernel(const MultiQuantizeArgs args) {
  int t  = 0;
  int hi = args.num_tensors - 1;
  while (t < hi) {
    const int mid = t + (hi - t) / 2;
    if (args.first_chunk_Y[mid + 1] <= blockIdx.y) {
      t = mid + 1;
    } else {
      hi = mid;
    }
  }
  const size_t rows    = args.rows[t];
  const size_t cols    = args.cols[t];
  const size_t chunk_Y = blockIdx.y - args.first_chunk_Y[t];
  if (chunk_Y * CHUNK_DIM_Y >= rows || blockIdx.x * (PAIRED ? PAIR_DIM_X : CHUNK_DIM_X) >= cols) {
    return;
  }
  const ScaleLayout rowwise_scales =
      args.preswizzled ? preswizzled_scale_layout(args.scale_rows_rowwise[t])
                       : compact_scale_layout(args.scale_stride_rowwise[t], false);
  // The row stride of pre-swizzled colwise scales is their padded m.
  const ScaleLayout colwise_scales =
      args.preswizzled ? preswizzled_scale_layout(args.scale_stride_colwise[t])
                       : compact_scale_layout(args.scale_stride_colwise[t], true);
  quantize_chunk<false, false, false, Empty, nullptr, IType, OType, SCALE_DIM_Y, SCALE_DIM_X,
                 false, PAIRED>(
      static_cast<const IType *>(args.input[t]), nullptr,
      static_cast<OType *>(args.output_rowwise[t]), static_cast<OType *>(args.output_colwise[t]),
      static_cast<e8m0_t *>(args.scales_rowwise[t]), static_cast<e8m0_t *>(args.scales_colwise[t]),
      nullptr, args.amax[t], rows, cols, rowwise_scales, colwise_scales, chunk_Y,
      PAIRED ? 2 * blockIdx.x : blockIdx.x, 0);
}

}  // namespace tdm_kernel

template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &)>
bool quantize_tdm(const Tensor &input, const Tensor *act_input, const Tensor *noop, Tensor *output,
                  Tensor *dbias, Tensor *workspace, const bool use_2d_quantization,
                  hipStream_t stream) {
  using namespace tdm_kernel;
  const bool rowwise = output->has_data();
  const bool colwise = output->has_columnwise_data();
  const auto [rows, cols] = input.flat_2d_dims();
  // The dbias workspace query takes the generic path, whose workspace has at least as many rows.
  if (!(rowwise || colwise) ||
      (IS_DBIAS && (workspace == nullptr || workspace->data.dptr == nullptr)) ||
      !use_tdm(rows, cols,
               {input.data.dptr, IS_DACT ? act_input->data.dptr : nullptr, output->data.dptr,
                output->columnwise_data.dptr, IS_DBIAS ? workspace->data.dptr : nullptr})) {
    return false;
  }
  if constexpr (IS_DBIAS) {
    NVTE_CHECK(dbias->data.dtype == input.dtype(), "DBias must have the same type as input.");
    NVTE_CHECK(dbias->data.shape == std::vector<size_t>{cols}, "Wrong shape of DBias.");
  }
  float *const workspace_ptr = IS_DBIAS ? reinterpret_cast<float *>(workspace->data.dptr) : nullptr;
  const bool paired = wide_tdm_blocks();
  const dim3 grid(DIVUP(cols, paired ? PAIR_DIM_X : CHUNK_DIM_X), DIVUP(rows, CHUNK_DIM_Y));
  // TDM implies gfx1250, whose GEMM reads the scales pre-swizzled where the output asks for that.
  const bool preswizzled = output->with_gemm_swizzled_scales;
  // Like the quantization, the fill obeys noop only without fusions.
  ScalePadding padding(
      (IS_DBIAS || IS_DACT || IS_ACT) ? nullptr : reinterpret_cast<const float *>(noop->data.dptr),
      stream);
  const ScaleLayout rowwise_scales =
      rowwise ? prepare_scales(output->scale_inv, false, preswizzled, rows, DIVUP(cols, size_t{32}),
                               padding)
              : ScaleLayout{};
  const ScaleLayout colwise_scales =
      colwise ? prepare_scales(output->columnwise_scale_inv, true, preswizzled, cols,
                               DIVUP(rows, size_t{32}), padding)
              : ScaleLayout{};
  padding.fill();
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input.dtype(), IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output->dtype(), OType,
          TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
              (colwise ? 32 : 1), SCALE_DIM_Y,
              TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
                  (rowwise ? 32 : 1), SCALE_DIM_X,
                  TRANSFORMER_ENGINE_SWITCH_CONDITION(
                      use_2d_quantization, IS_2D,
                      TRANSFORMER_ENGINE_SWITCH_CONDITION(
                          paired, PAIRED,
                          quantize_mxfp8_tdm_kernel<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP, IType,
                                                    OType, SCALE_DIM_Y, SCALE_DIM_X, IS_2D, PAIRED>
                          <<<grid, PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK, 0, stream>>>(
                              reinterpret_cast<const IType *>(input.data.dptr),
                              IS_DACT ? reinterpret_cast<const IType *>(act_input->data.dptr)
                                      : nullptr,
                              reinterpret_cast<OType *>(output->data.dptr),
                              reinterpret_cast<OType *>(output->columnwise_data.dptr),
                              reinterpret_cast<e8m0_t *>(output->scale_inv.dptr),
                              reinterpret_cast<e8m0_t *>(output->columnwise_scale_inv.dptr),
                              reinterpret_cast<const float *>(noop->data.dptr), workspace_ptr,
                              reinterpret_cast<float *>(output->amax.dptr), rows, cols,
                              rowwise_scales, colwise_scales);))))));  // NOLINT(*)
  NVTE_CHECK_CUDA(hipGetLastError());
  if constexpr (IS_DBIAS) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        input.dtype(), IType,
        reduce_dbias_tdm<IType>(reinterpret_cast<IType *>(dbias->data.dptr), workspace_ptr, cols,
                                1, grid.y, nullptr, nullptr, stream););
  }
  return true;
}

// Called after the dbias workspace query: the generic chunks it sized for are not taller than TDM's.
template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &)>
bool group_quantize_tdm(const GroupedTensor *input, const GroupedTensor *activations,
                        const Tensor *noop, GroupedTensor *output, GroupedTensor *dbias,
                        Tensor *workspace, const bool use_2d_quantization, hipStream_t stream) {
  using namespace tdm_kernel;
  const bool rowwise = output->has_data();
  const bool colwise = output->has_columnwise_data();
  const size_t first_logical_dim = input->logical_shape.data[0];
  const size_t last_logical_dim  = input->logical_shape.data[1];
  const size_t num_tensors       = input->num_tensors;
  const bool same_shape    = output->all_same_shape();
  const bool same_last_dim = output->all_same_last_dim();
  const int64_t *const offsets_ptr = reinterpret_cast<const int64_t *>(output->tensor_offsets.dptr);
  // Varying dimensions are device-side and, as upstream requires, divisible by 128. Upstream also
  // has no dbias for varying last dimensions. GEMM-swizzled scales take the generic path.
  const size_t tensor_rows = same_shape ? first_logical_dim / num_tensors : first_logical_dim;
  if (output->with_gemm_swizzled_scales ||
      (!output->varying_both_dims() && tensor_rows % CHUNK_DIM_Y != 0) ||
      (!same_last_dim && (IS_DBIAS || offsets_ptr == nullptr)) ||
      !use_tdm(first_logical_dim, last_logical_dim,
               {input->data.dptr, IS_DACT ? activations->data.dptr : nullptr,
                rowwise ? output->data.dptr : nullptr,
                colwise ? output->columnwise_data.dptr : nullptr,
                IS_DBIAS ? workspace->data.dptr : nullptr})) {
    return false;
  }
  const int64_t *const first_dims_ptr = reinterpret_cast<const int64_t *>(output->first_dims.dptr);
  const int64_t *const last_dims_ptr  = reinterpret_cast<const int64_t *>(output->last_dims.dptr);
  float *const workspace_ptr = IS_DBIAS ? reinterpret_cast<float *>(workspace->data.dptr) : nullptr;
  const bool paired = same_last_dim && wide_tdm_blocks();
  const dim3 grid = same_last_dim ? dim3(DIVUP(last_logical_dim, paired ? PAIR_DIM_X : CHUNK_DIM_X),
                                         DIVUP(first_logical_dim, CHUNK_DIM_Y))
                                  : dim3(DIVUP(first_logical_dim * last_logical_dim,
                                               CHUNK_DIM_Y * CHUNK_DIM_X));
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input->dtype(), IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output->dtype(), OType,
          TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
              (colwise ? 32 : 1), SCALE_DIM_Y,
              TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
                  (rowwise ? 32 : 1), SCALE_DIM_X,
                  TRANSFORMER_ENGINE_SWITCH_CONDITION(
                      use_2d_quantization, IS_2D,
                      TRANSFORMER_ENGINE_SWITCH_CONDITION(
                          paired, PAIRED,
                          grouped_quantize_mxfp8_tdm_kernel<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP,
                                                            IType, OType, SCALE_DIM_Y, SCALE_DIM_X,
                                                            IS_2D, PAIRED>
                          <<<grid, PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK, 0, stream>>>(
                              reinterpret_cast<const IType *>(input->data.dptr),
                              IS_DACT ? reinterpret_cast<const IType *>(activations->data.dptr)
                                      : nullptr,
                              reinterpret_cast<OType *>(output->data.dptr),
                              reinterpret_cast<OType *>(output->columnwise_data.dptr),
                              reinterpret_cast<e8m0_t *>(output->scale_inv.dptr),
                              reinterpret_cast<e8m0_t *>(output->columnwise_scale_inv.dptr),
                              reinterpret_cast<const float *>(noop->data.dptr), workspace_ptr,
                              reinterpret_cast<float *>(output->amax.dptr), first_logical_dim,
                              last_logical_dim, num_tensors, offsets_ptr, first_dims_ptr,
                              last_dims_ptr);))))));  // NOLINT(*)
  NVTE_CHECK_CUDA(hipGetLastError());
  if constexpr (IS_DBIAS) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        input->dtype(), IType,
        reduce_dbias_tdm<IType>(reinterpret_cast<IType *>(dbias->data.dptr), workspace_ptr,
                                last_logical_dim, num_tensors, grid.y,
                                same_shape ? nullptr : offsets_ptr,
                                same_shape ? nullptr : first_dims_ptr, stream););
  }
  return true;
}

// TDM only if every tensor qualifies, as one launch covers them all.
inline bool multi_quantize_tdm(const std::vector<Tensor *> &input_list,
                               std::vector<Tensor *> &output_list, hipStream_t stream) {
  using namespace tdm_kernel;
  const size_t num_tensors = input_list.size();
  const bool rowwise = output_list[0]->has_data();
  const bool colwise = output_list[0]->has_columnwise_data();
  // TDM implies gfx1250, whose GEMM reads the scales pre-swizzled where the outputs ask for that.
  const bool preswizzled = output_list[0]->with_gemm_swizzled_scales;
  if (num_tensors > MULTI_MAX_TENSORS) {
    return false;
  }
  for (size_t i = 0; i < num_tensors; i++) {
    if (output_list[i]->with_gemm_swizzled_scales != preswizzled ||
        !use_tdm(input_list[i]->flat_first_dim(), input_list[i]->flat_last_dim(),
                 {input_list[i]->data.dptr, rowwise ? output_list[i]->data.dptr : nullptr,
                  colwise ? output_list[i]->columnwise_data.dptr : nullptr})) {
      return false;
    }
  }
  MultiQuantizeArgs args;
  args.num_tensors = num_tensors;
  args.preswizzled = preswizzled;
  args.first_chunk_Y[0] = 0;
  ScalePadding padding(nullptr, stream);
  const bool paired = wide_tdm_blocks();
  size_t chunks_X = 0;
  for (size_t i = 0; i < num_tensors; i++) {
    const size_t rows = input_list[i]->flat_first_dim();
    const size_t cols = input_list[i]->flat_last_dim();
    args.input[i] = input_list[i]->data.dptr;
    args.output_rowwise[i] = rowwise ? output_list[i]->data.dptr : nullptr;
    args.output_colwise[i] = colwise ? output_list[i]->columnwise_data.dptr : nullptr;
    args.scales_rowwise[i] = rowwise ? output_list[i]->scale_inv.dptr : nullptr;
    args.scales_colwise[i] = colwise ? output_list[i]->columnwise_scale_inv.dptr : nullptr;
    args.amax[i] = reinterpret_cast<float *>(output_list[i]->amax.dptr);
    args.rows[i] = rows;
    args.cols[i] = cols;
    args.scale_stride_rowwise[i] = rowwise ? output_list[i]->scale_inv.shape[1] : 0;
    args.scale_stride_colwise[i] = colwise ? output_list[i]->columnwise_scale_inv.shape[1] : 0;
    args.scale_rows_rowwise[i] = rowwise ? output_list[i]->scale_inv.shape[0] : 0;
    // The kernel lays out the scales as prepare_scales does.
    if (preswizzled && rowwise) {
      prepare_scales(output_list[i]->scale_inv, false, true, rows, DIVUP(cols, size_t{32}),
                     padding);
    }
    if (preswizzled && colwise) {
      prepare_scales(output_list[i]->columnwise_scale_inv, true, true, cols,
                     DIVUP(rows, size_t{32}), padding);
    }
    args.first_chunk_Y[i + 1] = args.first_chunk_Y[i] + DIVUP(rows, CHUNK_DIM_Y);
    chunks_X = std::max(chunks_X, DIVUP(cols, paired ? PAIR_DIM_X : CHUNK_DIM_X));
  }
  padding.fill();
  const dim3 grid(chunks_X, args.first_chunk_Y[num_tensors]);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input_list[0]->data.dtype, IType,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          output_list[0]->dtype(), OType,
          TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
              (colwise ? 32 : 1), SCALE_DIM_Y,
              TRANSFORMER_ENGINE_MX_SCALE_DIM_SWITCH(
                  (rowwise ? 32 : 1), SCALE_DIM_X,
                  TRANSFORMER_ENGINE_SWITCH_CONDITION(
                      paired, PAIRED,
                      multi_quantize_mxfp8_tdm_kernel<IType, OType, SCALE_DIM_Y, SCALE_DIM_X,
                                                      PAIRED>
                      <<<grid, PAIRED ? PAIR_THREADS : THREADS_PER_CHUNK, 0, stream>>>(
                          args);)))));  // NOLINT(*)
  NVTE_CHECK_CUDA(hipGetLastError());
  return true;
}

}  // namespace mxfp8
}  // namespace dispatch
}  // namespace transformer_engine
