/*************************************************************************
 * Copyright (c) 2023-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/
#include <type_traits>
#include <transformer_engine/gemm.h>
#include <transformer_engine/multi_stream.h>
#include <transformer_engine/transpose.h>
#include <transformer_engine/transformer_engine.h>
#include <map>
#include <set>
#include <unistd.h>
#include <vector>
#include <forward_list>
#include <mutex>
#include <unordered_map>
#include <sstream>
#include <fstream>
#include <chrono>
#include <optional>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <iostream>
#include <cstdlib>
#include <string>
#include <cstdint>
#include <cstring>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/vectorized_pointwise.h"
#include "../util/logging.h"
#include "../util/system.h"

#ifdef USE_HIPKITTENS_GEMM
#include "kittens/kittens_common.h"

// Kittens enums mirror NVTE enums by value because kittens lib is built without TE.
static_assert(KITTENS_FLOAT32  == static_cast<int>(transformer_engine::DType::kFloat32), "KittensDType out of sync with NVTEDType");
static_assert(KITTENS_FLOAT16  == static_cast<int>(transformer_engine::DType::kFloat16), "KittensDType out of sync with NVTEDType");
static_assert(KITTENS_BFLOAT16 == static_cast<int>(transformer_engine::DType::kBFloat16), "KittensDType out of sync with NVTEDType");
static_assert(KITTENS_FP8E4M3  == static_cast<int>(transformer_engine::DType::kFloat8E4M3), "KittensDType out of sync with NVTEDType");
static_assert(KITTENS_FP8E5M2  == static_cast<int>(transformer_engine::DType::kFloat8E5M2), "KittensDType out of sync with NVTEDType");
static_assert(static_cast<int>(KITTENS_BLOCK_SCALING_1D) == static_cast<int>(NVTE_BLOCK_SCALING_1D), "KittensScalingMode out of sync with NVTEScalingMode");
static_assert(static_cast<int>(KITTENS_BLOCK_SCALING_2D) == static_cast<int>(NVTE_BLOCK_SCALING_2D), "KittensScalingMode out of sync with NVTEScalingMode");
#endif

namespace transformer_engine {

namespace {

template<typename T> 
struct CacheEntry {
  T value;
  hipEvent_t event;

  constexpr CacheEntry() : value(), event(nullptr) {}
  
  bool isValid() const { return event != nullptr; }

  bool isAvailable() const
  {
    if (event == nullptr)
      return false;

    hipError_t err = hipEventQuery(event);
    if (err == hipSuccess)
    {
      return true;
    }
    else if (err == hipErrorNotReady)
    {
      return false;
    }
    else
    {
      NVTE_ERROR("Invalid event: err=", std::to_string(err), " ", hipGetErrorString(err));
      return false;
    }
  }
};

template<typename T, typename K> 
class ObjCache {
public:
  using Data = std::unordered_map<K, std::unordered_map<hipStream_t, CacheEntry<T>>>;
  static constexpr CacheEntry<T> invalidEntry{};

  const CacheEntry<T>& get(const K& key, const hipStream_t stream) const
  {
    auto key_itr = data.find(key); 
    if (key_itr == data.end())
      return invalidEntry;

    auto key_item = key_itr->second;

    if (auto itr = key_item.find(stream); itr != key_item.end())
      return itr->second;

    return invalidEntry;
  }

  CacheEntry<T> acquire(const K& key, hipStream_t stream, bool get_available = true)
  {
    auto key_itr = data.find(key); 
    if (key_itr == data.end())
      return invalidEntry;

    auto key_item = key_itr->second;

    if (auto itr = key_item.find(stream); itr != key_item.end())
    {
      auto ret = itr->second;
      key_item.erase(itr);
      return ret;
    }
    
    if (!get_available)
      return invalidEntry;

    for (auto itr = key_item.begin(); itr != key_item.end(); ++itr) {
      if (itr->second.isAvailable()) {
        auto ret = itr->second;
        key_item.erase(itr);
        return ret;
      }
    }
    return invalidEntry;
  }

  void set(const K& key, hipStream_t stream, const CacheEntry<T>& item)
  { 
    data[key][stream] = item; 
  }

  ObjCache(void (*a_offload)(const Data&)): offload(a_offload) {}

  ~ObjCache()
  {
    if (!data.empty() && offload != nullptr)
    {
      offload(data);
    }
  }

protected:
  void (*offload)(const Data&);
  Data data;
};

template<typename T, typename K>
class ObjPool: public ObjCache<T, K> {
  public:
    const CacheEntry<T>& get(const K& key, const hipStream_t stream) const
    {
      std::lock_guard<std::mutex> lock(mt);
      return ObjCache<T, K>::get(key, stream);
    }

    CacheEntry<T> acquire(const K& key, const hipStream_t stream, bool get_available = true)
    {
      std::lock_guard<std::mutex> lock(mt);
      return ObjCache<T, K>::acquire(key, stream, get_available);
    }

    void store(const typename ObjCache<T, K>::Data &cache)
    {
      std::lock_guard<std::mutex> lock(mt);
      for (const auto &it: cache)
      {
        for (const auto &it2: it.second)
        {
          ObjCache<T, K>::set(it.first, it2.first, it2.second);
        }
      }
    }

  ObjPool(): ObjCache<T, K>(nullptr) {}

  private:
    mutable std::mutex mt;
};
  

static hipDataType get_hipblaslt_dtype(const transformer_engine::DType t) {
  switch (t) {
    case DType::kFloat16:
      return HIP_R_16F;
    case DType::kFloat32:
      return HIP_R_32F;
    case DType::kBFloat16:
      return HIP_R_16BF;
    case DType::kFloat8E4M3:
      return te_fp8_fnuz() ? HIP_R_8F_E4M3_FNUZ : HIP_R_8F_E4M3;
    case DType::kFloat8E5M2:
      return te_fp8_fnuz() ? HIP_R_8F_E5M2_FNUZ: HIP_R_8F_E5M2;
    case DType::kFloat4E2M1:
      return HIP_R_4F_E2M1;
    default:
      NVTE_ERROR("Invalid type");
  }
}

//TODO: merge duplicated logics with cublaslt_gemm.cu
struct GemmParam {
  void *A = nullptr;
  void *B = nullptr;
  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_N;
  transformer_engine::DType Atype = transformer_engine::DType::kNumTypes;
  transformer_engine::DType Btype = transformer_engine::DType::kNumTypes;
  void *A_scale_inv = nullptr;
  void *B_scale_inv = nullptr;
  int lda = 0;  // A column strides
  int ldb = 0;  // B column strides
  // Blockwise FP8 only
  int A_scaling_mode = -1;
  int B_scaling_mode = -1;
};

constexpr int kMXFP8BlockSize = 32;
constexpr int kMXFP8ScaleGroupSize = 4;

// Transpose a 2D matrix using the optimized tiled nvte_transpose kernel.
static void launch_transpose(const void* input, void* output,
                             const size_t rows, const size_t cols,
                             const DType dtype, hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return;
  TensorWrapper input_tw(const_cast<void*>(input), std::vector<size_t>{rows, cols}, dtype);
  TensorWrapper output_tw(output, std::vector<size_t>{cols, rows}, dtype);
  nvte_transpose(input_tw.data(), output_tw.data(), stream);
}

__global__ void mxfp8_colwise_scale_to_rowwise_kernel(const uint8_t* __restrict__ input,
                                                      uint8_t* __restrict__ output,
                                                      const size_t k_scale,
                                                      const size_t padded_m,
                                                      const size_t valid_k_scale,
                                                      const size_t valid_m,
                                                      const bool input_swizzled,
                                                      const bool output_swizzled) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = k_scale * padded_m;
  if (idx >= total) return;

  const size_t m = idx / k_scale;
  const size_t k = idx % k_scale;
  const size_t group = k / kMXFP8ScaleGroupSize;
  const size_t within = k % kMXFP8ScaleGroupSize;
  const size_t swizzled_idx = group * (padded_m * kMXFP8ScaleGroupSize)
                              + m * kMXFP8ScaleGroupSize + within;
  const size_t in_idx = input_swizzled ? swizzled_idx : k * padded_m + m;
  const size_t out_idx = output_swizzled ? swizzled_idx : m * k_scale + k;
  output[out_idx] = (k < valid_k_scale && m < valid_m) ? input[in_idx] : 127;
}



void launch_mxfp8_colwise_scale_to_rowwise(const void* input, void* output,
                                           const size_t k_scale, const size_t padded_m,
                                           const size_t valid_k_scale, const size_t valid_m,
                                           const bool input_swizzled,
                                           const bool output_swizzled,
                                           hipStream_t stream) {
  constexpr int kBlockSize = 256;
  const size_t total = k_scale * padded_m;
  if (total == 0) return;
  const int grid = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
  mxfp8_colwise_scale_to_rowwise_kernel<<<grid, kBlockSize, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(input), reinterpret_cast<uint8_t*>(output), k_scale,
      padded_m, valid_k_scale, valid_m, input_swizzled, output_swizzled);
  NVTE_CHECK_CUDA(hipGetLastError());
}

void* allocate_async_temp(std::vector<void*>& buffers, const size_t bytes, hipStream_t stream) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  NVTE_CHECK_CUDA(hipMallocAsync(&ptr, bytes, stream));
  buffers.push_back(ptr);
  return ptr;
}

void free_async_temps(const std::vector<void*>& buffers, hipStream_t stream) {
  for (void* ptr : buffers) {
    if (ptr != nullptr) {
      NVTE_CHECK_CUDA(hipFreeAsync(ptr, stream));
    }
  }
}

Tensor make_mxfp8_rowwise_from_columnwise(const Tensor& input, std::vector<void*>& buffers,
                                          hipStream_t stream) {
  NVTE_CHECK(input.has_columnwise_data(), "MXFP8 transpose-to-TN requires column-wise data.");
  NVTE_CHECK(input.columnwise_scale_inv.has_data(),
             "MXFP8 transpose-to-TN requires column-wise scales.");

  const auto& data_shape = input.columnwise_data.shape;
  NVTE_CHECK(data_shape.size() >= 2, "MXFP8 transpose-to-TN expects at least 2D data.");
  const size_t cols = data_shape.back();
  const size_t rows = product(data_shape) / cols;
  const size_t data_bytes = rows * cols * typeToSize(input.columnwise_data.dtype);
  void* rowwise_data = allocate_async_temp(buffers, data_bytes, stream);
  launch_transpose(input.columnwise_data.dptr, rowwise_data, rows, cols,
                   input.columnwise_data.dtype, stream);

  const auto& scale_shape = input.columnwise_scale_inv.shape;
  NVTE_CHECK(scale_shape.size() == 2, "MXFP8 transpose-to-TN expects 2D column-wise scales.");
  const size_t k_scale = scale_shape[0];
  const size_t padded_m = scale_shape[1];
  const size_t valid_k_scale = (rows + kMXFP8BlockSize - 1) / kMXFP8BlockSize;
  const size_t valid_m = cols;
  // On gfx1250 (the only arch that calls this function), hipBLASLt always requires
  // swizzled scales. If the input scales are already swizzled, reuse them directly.
  void* rowwise_scale = nullptr;
  if (input.with_gemm_swizzled_scales) {
    rowwise_scale = input.columnwise_scale_inv.dptr;
  } else {
    const size_t scale_bytes = k_scale * padded_m * typeToSize(input.columnwise_scale_inv.dtype);
    rowwise_scale = allocate_async_temp(buffers, scale_bytes, stream);
    launch_mxfp8_colwise_scale_to_rowwise(input.columnwise_scale_inv.dptr, rowwise_scale, k_scale,
                                          padded_m, valid_k_scale, valid_m,
                                          input.with_gemm_swizzled_scales,
                                          /*output_swizzled=*/true, stream);
  }

  Tensor output;
  output.clear();
  output.scaling_mode = NVTE_MXFP8_1D_SCALING;
  output.data = SimpleTensor(rowwise_data, std::vector<size_t>{cols, rows}, input.columnwise_data.dtype);
  output.scale_inv = SimpleTensor(rowwise_scale, std::vector<size_t>{padded_m, k_scale},
                                  input.columnwise_scale_inv.dtype);
  output.with_gemm_swizzled_scales = true;
  return output;
}

// Dequantize FP4 (e2m1) packed data with FP8 (E4M3 or UE5M3) block scales to BF16.
// Only applies block scales: output = fp4_value * block_scale.
// The per-tensor amax correction is applied separately via the GEMM alpha scalar.
//
// This is used on architectures where hipBLASLt cannot consume NVFP4 block scales
// natively (everything except gfx1250); see hipblaslt_gemm() for the dispatch.
//
// Scale layout: 2D tensor of shape {num_rows_padded, scale_stride} where
// scale_stride = roundup(num_cols / 16, 4).  Each scale covers a block of 16
// consecutive elements along the fast (column) dimension.
//
// Each thread converts one such block: 8 bytes of FP4 in, one scale decode, 32 bytes of BF16 out.
template <typename ScaleType>
__global__ void __launch_bounds__(256) dequant_fp4_to_bf16_kernel(
    const uint2* __restrict__ data,
    const ScaleType* __restrict__ scale_inv,
    uint4* __restrict__ output,
    uint64_t num_blocks,
    uint64_t blocks_per_row,
    uint64_t scale_stride)
{
  using fp32x2 = float __attribute__((ext_vector_type(2)));
  using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));

  const uint64_t block = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (block >= num_blocks) {
    return;
  }
  uint64_t scale_idx = block;
  if (scale_stride != blocks_per_row) {
    const uint64_t row = block / blocks_per_row;
    scale_idx = row * scale_stride + (block - row * blocks_per_row);
  }

  // E2M1 magnitudes are k/2 with k in {0, 1, 2, 3, 4, 6, 8, 12}, one k per nibble of 0xC8643210.
  // k * (scale/2) rounds once, exactly like the table value times the scale.
  const float half_scale = 0.5f * static_cast<float>(scale_inv[scale_idx]);
  auto dequant = [half_scale](uint32_t nibble) {
    const float mag = static_cast<float>((0xC8643210u >> ((nibble & 7u) * 4)) & 0xFu) * half_scale;
    return __uint_as_float(__float_as_uint(mag) ^ ((nibble & 8u) << 28));
  };

  const uint2 packed = data[block];
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t byte = ((i < 4 ? packed.x : packed.y) >> (8 * (i % 4))) & 0xFFu;
    const fp32x2 pair{dequant(byte & 0xFu), dequant(byte >> 4)};
    out[i] = __builtin_bit_cast(uint32_t, __builtin_convertvector(pair, bf16x2));
  }
  output[2 * block]     = make_uint4(out[0], out[1], out[2], out[3]);
  output[2 * block + 1] = make_uint4(out[4], out[5], out[6], out[7]);
}

// Launch helper for dequant kernel. The output must be 16-byte aligned (see dequant_fp4_gemm_inputs).
static void launch_dequant_fp4_to_bf16(
    const void* data, const void* scale_inv, DType scale_dtype,
    void* output, int64_t total_elements,
    int64_t num_cols, int64_t scale_stride,
    hipStream_t stream)
{
  NVTE_CHECK(num_cols % 16 == 0, "NVFP4 GEMM requires the FP4 row length (", num_cols,
             ") to be a multiple of 16.");
  NVTE_CHECK(reinterpret_cast<uintptr_t>(data) % 8 == 0, "NVFP4 GEMM requires 8-byte aligned FP4 data.");
  constexpr int kBlockSize = 256;
  const int64_t num_scale_blocks = total_elements / 16;
  const int64_t num_blocks = (num_scale_blocks + kBlockSize - 1) / kBlockSize;

  if (scale_dtype == DType::kFloat8UE5M3) {
    dequant_fp4_to_bf16_kernel<<<num_blocks, kBlockSize, 0, stream>>>(
        reinterpret_cast<const uint2*>(data),
        reinterpret_cast<const fp8ue5m3*>(scale_inv),
        reinterpret_cast<uint4*>(output),
        num_scale_blocks, num_cols / 16, scale_stride);
  } else {
    NVTE_CHECK(scale_dtype == DType::kFloat8E4M3, "Unsupported NVFP4 scale dtype ",
               to_string(scale_dtype));
    dequant_fp4_to_bf16_kernel<<<num_blocks, kBlockSize, 0, stream>>>(
        reinterpret_cast<const uint2*>(data),
        reinterpret_cast<const fp8e4m3*>(scale_inv),
        reinterpret_cast<uint4*>(output),
        num_scale_blocks, num_cols / 16, scale_stride);
  }
}

// Compute per-row alpha vector on device for NVFP4 GEMM:
//   alpha_out[i] = alpha_in * amax_A * amax_B / (fp4_max^2 * fp8_max_A * fp8_max_B)  for i in [0, m)
// Used with HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST, which
// expects a device vector of length m for alpha, while beta stays on the host.
// A null amax (second-level scale disabled) means a unit global scale: amax = fp4_max * fp8_max.
__global__ void compute_fp4_alpha_vector_kernel(float alpha_in, const float* __restrict__ amax_A,
                                                const float* __restrict__ amax_B,
                                                float default_amax_A, float default_amax_B,
                                                float factor_inv, float* __restrict__ alpha_out,
                                                int m) {
  const float amax_A_val = (amax_A != nullptr) ? *amax_A : default_amax_A;
  const float amax_B_val = (amax_B != nullptr) ? *amax_B : default_amax_B;
  const float alpha_val  = alpha_in * amax_A_val * amax_B_val * factor_inv;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x) {
    alpha_out[i] = alpha_val;
  }
}

// Fused NVFP4 native-GEMM prep in a single launch: re-lay both operands' FP8 (E4M3) block scales
// into the layout hipBLASLt reads and compute the per-tensor correction c0 on device.
//
// hipBLASLt reads the scales K-tiled: a stack of ceil(k/128) slabs (K-tile outer), each slab
// [dim x 8] row-major with block stride 8 (one 128-element K-tile == 8 blocks of 16), dim rows tall
// (NOT padded to 128). Iterating over the OUTPUT writes every byte once -- valid scale or 0 for the
// padded blocks of the last K-tile -- so no separate zeroing memset is needed. Both operands are
// processed in one grid; thread 0 also writes
// c0 = alpha * amax_A * amax_B / (fp4_max^2 * fp8_max_A * fp8_max_B).
__global__ void nvfp4_prep_kernel(const uint8_t* __restrict__ inA, uint8_t* __restrict__ outA,
                                  int dimA, int in_strideA, const uint8_t* __restrict__ inB,
                                  uint8_t* __restrict__ outB, int dimB, int in_strideB, int k_scale,
                                  int num_ktiles, const float* __restrict__ amax_A,
                                  const float* __restrict__ amax_B, float default_amax_A,
                                  float default_amax_B, float alpha_in, float factor_inv,
                                  float* __restrict__ c0_out) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid == 0) {
    const float amax_A_val = (amax_A != nullptr) ? *amax_A : default_amax_A;
    const float amax_B_val = (amax_B != nullptr) ? *amax_B : default_amax_B;
    *c0_out = alpha_in * amax_A_val * amax_B_val * factor_inv;
  }
  const int64_t outA_elems = static_cast<int64_t>(num_ktiles) * dimA * 8;
  const int64_t total = outA_elems + static_cast<int64_t>(num_ktiles) * dimB * 8;
  for (int64_t idx = tid; idx < total; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const bool is_a = idx < outA_elems;
    const uint8_t* in = is_a ? inA : inB;
    uint8_t* out = is_a ? outA : outB;
    const int dim = is_a ? dimA : dimB;
    const int in_stride = is_a ? in_strideA : in_strideB;
    const int64_t o = is_a ? idx : idx - outA_elems;

    const int64_t slab = static_cast<int64_t>(dim) * 8;
    const int ktile = static_cast<int>(o / slab);
    const int within = static_cast<int>(o % slab);
    const int row = within >> 3;
    const int block = ktile * 8 + (within & 7);
    out[o] = (block < k_scale) ? in[static_cast<int64_t>(row) * in_stride + block]
                               : static_cast<uint8_t>(0);
  }
}

static void launch_nvfp4_prep(const void* inA, void* outA, int dimA, int in_strideA,
                              const void* inB, void* outB, int dimB, int in_strideB, int k_scale,
                              int num_ktiles, const float* amax_A, const float* amax_B,
                              float default_amax_A, float default_amax_B, float alpha_in,
                              float factor_inv, float* c0_out, hipStream_t stream) {
  const int64_t total = (static_cast<int64_t>(dimA) + dimB) * num_ktiles * 8;
  constexpr int kBlockSize = 256;
  const int64_t blocks = (total + kBlockSize - 1) / kBlockSize;
  const int grid = static_cast<int>(blocks < 1 ? 1 : (blocks > 65535 ? 65535 : blocks));
  nvfp4_prep_kernel<<<grid, kBlockSize, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(inA), reinterpret_cast<uint8_t*>(outA), dimA, in_strideA,
      reinterpret_cast<const uint8_t*>(inB), reinterpret_cast<uint8_t*>(outB), dimB, in_strideB,
      k_scale, num_ktiles, amax_A, amax_B, default_amax_A, default_amax_B, alpha_in, factor_inv,
      c0_out);
  NVTE_CHECK_CUDA(hipGetLastError());
}

GemmParam CanonicalizeGemmInput(const transformer_engine::Tensor &A, const cublasOperation_t transA,
                                const transformer_engine::Tensor &B, const cublasOperation_t transB,
                                const int m, const int n, const int k) {
  using namespace transformer_engine;
  const bool a_blockwise = is_fp8_block_scaling(A.scaling_mode);
  const bool b_blockwise = is_fp8_block_scaling(B.scaling_mode);
  NVTE_CHECK((a_blockwise && b_blockwise) || A.scaling_mode == B.scaling_mode,
             "Inputs A and B to GEMM need to have the same scaling mode!");
  NVTE_CHECK(A.has_data() || A.has_columnwise_data(), "Input A does not hold any data!");
  NVTE_CHECK(B.has_data() || B.has_columnwise_data(), "Input B does not hold any data!");
  GemmParam ret;

  // Transpose mode with column-major ordering
  bool is_A_transposed = transA == CUBLAS_OP_T;
  bool is_B_transposed = transB == CUBLAS_OP_T;


  if (is_tensor_scaling(A.scaling_mode)) {
    // Unscaled or FP8 tensor scaling
    ret.A = A.data.dptr;
    ret.transA = transA;
    ret.Atype = A.data.dtype;
    ret.A_scale_inv = A.scale_inv.dptr;
    ret.lda = is_A_transposed ? k : m;
    if (!nvte_is_non_tn_fp8_gemm_supported() && !is_A_transposed) {
      if (A.has_columnwise_data() && is_fp8_dtype(A.columnwise_data.dtype)) {
        ret.A = A.columnwise_data.dptr;
        ret.transA = CUBLAS_OP_T;
        ret.Atype = A.columnwise_data.dtype;
        ret.A_scale_inv = A.columnwise_scale_inv.dptr;
        ret.lda = k;
      } else {
        NVTE_CHECK(!is_fp8_dtype(ret.Atype), "Input A is missing column-wise usage");
      }
    }
  } else if (is_mxfp_scaling(A.scaling_mode)) {
    // MXFP8, MXFP4
    // Note: Row-wise and column-wise data are scaled along different
    // dimensions (with matrix interpreted in row-major order).
    if (is_A_transposed) {
      NVTE_CHECK(A.has_data(), "Input A is missing row-wise usage");
    } else {
      NVTE_CHECK(A.has_columnwise_data(), "Input A is missing column-wise usage");
    }
    ret.A = is_A_transposed ? A.data.dptr : A.columnwise_data.dptr;
    ret.Atype = is_A_transposed ? A.data.dtype : A.columnwise_data.dtype;
    ret.A_scale_inv = is_A_transposed ? A.scale_inv.dptr : A.columnwise_scale_inv.dptr;
    if (is_mxfp4_scaling(A.scaling_mode)) {
      // MXFP4 (two FP4 values per byte): the column-wise buffer must be presented in TN-internal
      // form (OP_T, lda=k) so hipBLASLt's UE8M0 (VEC32_UE8M0) block-scale indexing aligns with
      // TE's column-wise scale layout (cf. the NVFP4 branch below). Consuming it with the caller's
      // OP_N/lda=m transposes the scale indexing and yields wrong results. MXFP8 (one byte per
      // element) keeps its original presentation, which is already correct.
      ret.transA = CUBLAS_OP_T;
      ret.lda = k;
    } else {
      ret.transA = transA;
      ret.lda = is_A_transposed ? k : m;
    }
  } else if (is_nvfp_scaling(A.scaling_mode)) {
    // NVFP4 is always run in TN layout (native block-scaled GEMM on gfx1250, or the
    // FP4->BF16 dequant fallback elsewhere), but the source data may come from either
    // the rowwise or columnwise buffers.
    ret.A = is_A_transposed ? A.data.dptr : A.columnwise_data.dptr;
    ret.transA = CUBLAS_OP_T;  // NVFP4 gemm is always TN layout
    ret.Atype = is_A_transposed ? A.data.dtype : A.columnwise_data.dtype;
    ret.A_scale_inv = is_A_transposed ? A.scale_inv.dptr : A.columnwise_scale_inv.dptr;
    ret.lda = k;
  } else if (is_fp8_block_scaling(A.scaling_mode)) {
    ret.A = is_A_transposed ? A.data.dptr : A.columnwise_data.dptr;
    ret.transA = transA;
    ret.Atype = is_A_transposed ? A.data.dtype : A.columnwise_data.dtype;
    ret.A_scale_inv = is_A_transposed ? A.scale_inv.dptr : A.columnwise_scale_inv.dptr;
    ret.A_scaling_mode = static_cast<int>(A.scaling_mode);
    ret.lda = is_A_transposed ? k : m;
  } else {
    NVTE_ERROR("A has unsupported scaling mode");
  }

  // Configure B matrix
  if (is_tensor_scaling(B.scaling_mode)) {
    // Unscaled or FP8 tensor scaling
    ret.B = B.data.dptr;
    ret.transB = transB;
    ret.Btype = B.data.dtype;
    ret.B_scale_inv = B.scale_inv.dptr;
    ret.ldb = is_B_transposed ? n : k;
    if (!nvte_is_non_tn_fp8_gemm_supported() && is_B_transposed) {
      if (B.has_columnwise_data() && is_fp8_dtype(B.columnwise_data.dtype)) {
        ret.B = B.columnwise_data.dptr;
        ret.transB = CUBLAS_OP_N;
        ret.Btype = B.columnwise_data.dtype;
        ret.B_scale_inv = B.columnwise_scale_inv.dptr;
        ret.ldb = k;
      } else {
        NVTE_CHECK(!is_fp8_dtype(ret.Btype), "Input B is missing column-wise usage");
      }
    }
  } else if (is_mxfp_scaling(B.scaling_mode)) {
    // MXFP8, MXFP4
    // Note: Row-wise and column-wise data are scaled along different
    // dimensions (with matrix interpreted in row-major order).
    if (is_B_transposed) {
      NVTE_CHECK(B.has_columnwise_data(), "Input B is missing column-wise usage");
    } else {
      NVTE_CHECK(B.has_data(), "Input B is missing row-wise usage");
    }
    ret.B = is_B_transposed ? B.columnwise_data.dptr : B.data.dptr;
    ret.Btype = is_B_transposed ? B.columnwise_data.dtype : B.data.dtype;
    ret.B_scale_inv = is_B_transposed ? B.columnwise_scale_inv.dptr : B.scale_inv.dptr;
    if (is_mxfp4_scaling(B.scaling_mode)) {
      // MXFP4: present B in TN-internal form (OP_N, ldb=k); see the A branch. MXFP8 keeps its
      // original presentation.
      ret.transB = CUBLAS_OP_N;
      ret.ldb = k;
    } else {
      ret.transB = transB;
      ret.ldb = is_B_transposed ? n : k;
    }
  } else if (is_nvfp_scaling(B.scaling_mode)) {
    // NVFP4 is always run in TN layout (native block-scaled GEMM on gfx1250, or the
    // FP4->BF16 dequant fallback elsewhere), but the source data may come from either
    // the rowwise or columnwise buffers.
    ret.B = is_B_transposed ? B.columnwise_data.dptr : B.data.dptr;
    ret.transB = CUBLAS_OP_N;  // NVFP4 gemm is always TN layout
    ret.Btype = is_B_transposed ? B.columnwise_data.dtype : B.data.dtype;
    ret.B_scale_inv = is_B_transposed ? B.columnwise_scale_inv.dptr : B.scale_inv.dptr;
    ret.ldb = k;
  } else if (is_fp8_block_scaling(B.scaling_mode)) {
    ret.B = is_B_transposed ? B.columnwise_data.dptr : B.data.dptr;
    ret.transB = transB;
    ret.Btype = is_B_transposed ? B.columnwise_data.dtype : B.data.dtype;
    ret.B_scale_inv = is_B_transposed ? B.columnwise_scale_inv.dptr : B.scale_inv.dptr;
    ret.B_scaling_mode = static_cast<int>(B.scaling_mode);
    ret.ldb = is_B_transposed ? n : k;
  } else {
    NVTE_ERROR("B has unsupported scaling mode");
  }

  return ret;
}

// Prepare a native (gfx1250) NVFP4 hipBLASLt GEMM: swizzle the block scales and compute the
// per-tensor amax correction on device.
//
// hipBLASLt applies the FP8 (E4M3) block scales. A single fused kernel swizzles both operands'
// scales and forms
//   c0 = alpha * amax_A * amax_B / (fp4_max^2 * fp8_max_A * fp8_max_B)
// in device memory. c0 is then used as the GEMM alpha, so the GEMM computes c0*(A*B) + beta*C in
// its fp32 accumulator with a single round to the output dtype (matching the reference addmm).
// No post-GEMM scaling or C copy is needed. hipblaslt_gemm() passes c0 as a device scalar alpha
// when hipBLASLt has a matching solution and otherwise reads it back to the host.
static void setup_nvfp4_gemm_native(
    const transformer_engine::Tensor& inputA, cublasOperation_t transa,
    const transformer_engine::Tensor& inputB, cublasOperation_t transb,
    int m, int n, int k, float alpha_in,
    void* workspace, size_t& workspaceSize, const float** c0_dev_out,
    const void** a_scale_swz_out, const void** b_scale_swz_out,
    hipStream_t stream) {

  const float fp4_max = 6.0f;
  // 4over6 tensors carry an E4M3 bound of 256, not 448.
  const float fp8_max_A = static_cast<float>(inputA.get_nvfp4_scale_max());
  const float fp8_max_B = static_cast<float>(inputB.get_nvfp4_scale_max());
  const float factor_inv = 1.0f / (fp4_max * fp4_max * fp8_max_A * fp8_max_B);

  const float* amax_A = (transa == CUBLAS_OP_T)
      ? reinterpret_cast<const float*>(inputA.amax.dptr)
      : reinterpret_cast<const float*>(inputA.columnwise_amax.dptr);
  const float* amax_B = (transb == CUBLAS_OP_N)
      ? reinterpret_cast<const float*>(inputB.amax.dptr)
      : reinterpret_cast<const float*>(inputB.columnwise_amax.dptr);

  // hipBLASLt reads the FP8 (E4M3) block scales in a K-tiled layout, not the row-major layout TE
  // emits. Source buffer selection mirrors CanonicalizeGemmInput's NVFP4 branch; TE's originals are
  // left untouched.
  const auto& a_sinv = (transa == CUBLAS_OP_T) ? inputA.scale_inv : inputA.columnwise_scale_inv;
  const auto& b_sinv = (transb == CUBLAS_OP_N) ? inputB.scale_inv : inputB.columnwise_scale_inv;
  NVTE_CHECK(a_sinv.shape.size() == 2 && b_sinv.shape.size() == 2,
             "NVFP4 GEMM expects 2D block-scale tensors");

  const int k_scale = k / 16;                // NVFP4 block = 16 elements along K
  const int num_ktiles = (k_scale + 7) / 8;  // one 128-element K-tile == 8 blocks of 16
  // Slab rows are the unpadded m / n (hipBLASLt reads the K-tile slabs dim rows tall, not 128-padded).
  const size_t swz_a_bytes = static_cast<size_t>(num_ktiles) * m * 8;
  const size_t swz_b_bytes = static_cast<size_t>(num_ktiles) * n * 8;

  auto align256 = [](size_t x) { return (x + 255) & ~static_cast<size_t>(255); };
  const size_t res_a = align256(swz_a_bytes);
  const size_t res_b = align256(swz_b_bytes);
  const size_t res_c0 = 256;  // device scratch for the c0 scalar
  const size_t reserve = res_a + res_b + res_c0;
  const size_t aligned_ws = workspaceSize & ~static_cast<size_t>(255);
  NVTE_CHECK(aligned_ws >= reserve,
             "NVFP4 native GEMM needs at least ", reserve,
             " bytes workspace for swizzled block scales, but only ", workspaceSize,
             " are available.");
  workspaceSize = aligned_ws - reserve;

  uint8_t* base = reinterpret_cast<uint8_t*>(workspace) + workspaceSize;
  void* swz_a = base;
  void* swz_b = base + res_a;
  float* c0_dev = reinterpret_cast<float*>(base + res_a + res_b);

  // One fused launch swizzles both operands' scales (padding written inline, no memset) and forms
  // c0 on device.
  launch_nvfp4_prep(a_sinv.dptr, swz_a, m, static_cast<int>(a_sinv.shape[1]), b_sinv.dptr, swz_b, n,
                    static_cast<int>(b_sinv.shape[1]), k_scale, num_ktiles, amax_A, amax_B,
                    fp4_max * fp8_max_A, fp4_max * fp8_max_B, alpha_in, factor_inv, c0_dev, stream);
  *c0_dev_out = c0_dev;
  *a_scale_swz_out = swz_a;
  *b_scale_swz_out = swz_b;
}

// Dequantize FP4 inputs to BF16 in-place within the workspace and set up
// the alpha device vector for the subsequent hipBLASLt GEMM.
// After this call, param.A/B point to BF16 buffers within workspace,
// param.Atype/Btype are kBFloat16, and *alpha_ptr_out points to a device vector.
//
// This is the fallback path used on every architecture except gfx1250, where
// hipBLASLt cannot consume NVFP4 block scales natively; see hipblaslt_gemm().
static void dequant_fp4_gemm_inputs(
    GemmParam& param,
    const transformer_engine::Tensor& inputA, cublasOperation_t transa,
    const transformer_engine::Tensor& inputB, cublasOperation_t transb,
    int m, int n, int k, float alpha,
    void* workspace, size_t& workspaceSize,
    const void** alpha_ptr_out, hipStream_t stream) {

  const float fp4_max = 6.0f;
  // Read the bound per operand as upstream does: 4over6 tensors carry 256, not 448.
  const float fp8_max_A = static_cast<float>(inputA.get_nvfp4_scale_max());
  const float fp8_max_B = static_cast<float>(inputB.get_nvfp4_scale_max());
  const float factor_inv = 1.0f / (fp4_max * fp4_max * fp8_max_A * fp8_max_B);

  const float* amax_A = (transa == CUBLAS_OP_T)
      ? reinterpret_cast<const float*>(inputA.amax.dptr)
      : reinterpret_cast<const float*>(inputA.columnwise_amax.dptr);
  const float* amax_B = (transb == CUBLAS_OP_N)
      ? reinterpret_cast<const float*>(inputB.amax.dptr)
      : reinterpret_cast<const float*>(inputB.columnwise_amax.dptr);

  // Compute total extra bytes needed from the workspace, each region rounded up to 16 bytes
  // (the dequant kernel stores 16-byte vectors):
  //   alpha vector:  m * sizeof(float)
  //   dequant A:     m * k * sizeof(bf16)   (if A is FP4)
  //   dequant B:     k * n * sizeof(bf16)   (if B is FP4)
  constexpr size_t kRegionAlign = 16;
  auto align_up = [](size_t bytes) { return (bytes + kRegionAlign - 1) / kRegionAlign * kRegionAlign; };
  const size_t alpha_vec_bytes = align_up(static_cast<size_t>(m) * sizeof(float));
  const size_t a_bf16_bytes = is_fp4_dtype(param.Atype)
      ? align_up(static_cast<size_t>(m) * k * sizeof(hip_bfloat16)) : 0;
  const size_t b_bf16_bytes = is_fp4_dtype(param.Btype)
      ? align_up(static_cast<size_t>(k) * n * sizeof(hip_bfloat16)) : 0;
  const size_t fp4_total_bytes = alpha_vec_bytes + a_bf16_bytes + b_bf16_bytes;
  const uintptr_t ws_begin = reinterpret_cast<uintptr_t>(workspace);
  const uintptr_t ws_end = (ws_begin + workspaceSize) / kRegionAlign * kRegionAlign;
  NVTE_CHECK(ws_end >= ws_begin + fp4_total_bytes,
             "NVFP4 GEMM requires at least ", fp4_total_bytes, " bytes workspace (",
             fp4_total_bytes / (1024 * 1024), " MiB) for alpha vector + BF16 dequant buffers, "
             "but only ", workspaceSize, " bytes (", workspaceSize / (1024 * 1024),
             " MiB) available. Increase the cuBLAS workspace size.");

  // Carve regions from the (16-byte aligned) end of the workspace.
  // Layout: [cublas workspace ... | alpha_vec | dequant_a | dequant_b]
  workspaceSize = ws_end - fp4_total_bytes - ws_begin;
  uint8_t* ws_ptr = reinterpret_cast<uint8_t*>(ws_end - fp4_total_bytes);

  float* device_alpha_vec = reinterpret_cast<float*>(ws_ptr);
  ws_ptr += alpha_vec_bytes;

  constexpr int kBlockSize = 256;
  const int num_blocks = (m + kBlockSize - 1) / kBlockSize;
  compute_fp4_alpha_vector_kernel<<<num_blocks, kBlockSize, 0, stream>>>(
      alpha, amax_A, amax_B, fp4_max * fp8_max_A, fp4_max * fp8_max_B, factor_inv,
      device_alpha_vec, m);
  *alpha_ptr_out = static_cast<const void*>(device_alpha_vec);

  // Stage FP4 operand: dequantize to BF16 in workspace and update GEMM param.
  auto stage_fp4_operand = [&](DType& op_type, void*& op_data,
                               void*& op_scale_inv,
                               const transformer_engine::Tensor& input,
                               bool use_rowwise, int64_t rows, int64_t cols,
                               size_t bf16_bytes) {
    if (!is_fp4_dtype(op_type))
      return;

    hip_bfloat16* bf16_buf = reinterpret_cast<hip_bfloat16*>(ws_ptr);
    ws_ptr += bf16_bytes;
    const auto& sinv = use_rowwise ? input.scale_inv : input.columnwise_scale_inv;
    const int64_t num_cols = use_rowwise ? input.data.shape.back()
                                        : input.columnwise_data.shape.back();
    const int64_t scale_stride = (sinv.shape.size() >= 2) ? sinv.shape[1] : (num_cols / 16);
    launch_dequant_fp4_to_bf16(op_data, op_scale_inv, sinv.dtype, bf16_buf,
                               rows * cols, num_cols, scale_stride, stream);
    op_data = bf16_buf;
    op_type = DType::kBFloat16;
    op_scale_inv = nullptr;
  };

  // Dequantize FP4 -> BF16 (block scales only, no amax folded in)
  stage_fp4_operand(param.Atype, param.A, param.A_scale_inv,
                    inputA, transa == CUBLAS_OP_T, m, k, a_bf16_bytes);
  stage_fp4_operand(param.Btype, param.B, param.B_scale_inv,
                    inputB, transb == CUBLAS_OP_N, k, n, b_bf16_bytes);
}

#if (HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3)
// Whether hipBLASLt has native UE5M3 NVFP4 kernels for this output type. A small TN problem that
// allows no workspace answers it for every GEMM, so the result is cached per (device, output type).
static bool nvfp4_ue5m3_native_available(hipblasLtHandle_t handle, int device_id,
                                         hipDataType d_type) {
  static std::mutex mutex;
  static std::map<std::pair<int, int>, bool> cache;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(device_id, static_cast<int>(d_type));
  if (auto it = cache.find(key); it != cache.end()) {
    return it->second;
  }

  constexpr int dim = 256;
  hipblasLtMatrixLayout_t a_desc, b_desc, d_desc;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&a_desc, HIP_R_4F_E2M1, dim, dim, dim));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&b_desc, HIP_R_4F_E2M1, dim, dim, dim));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&d_desc, d_type, dim, dim, dim));
  hipblasLtMatmulDesc_t op_desc;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescCreate(&op_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  const hipblasOperation_t trans_a = HIPBLAS_OP_T;
  const hipblasOperation_t trans_b = HIPBLAS_OP_N;
  const hipblasLtMatmulMatrixScale_t scale_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                       &trans_a, sizeof(trans_a)));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                                       &trans_b, sizeof(trans_b)));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                       &scale_mode, sizeof(scale_mode)));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(op_desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                       &scale_mode, sizeof(scale_mode)));
  hipblasLtMatmulPreference_t pref;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceCreate(&pref));
  const size_t no_workspace = 0;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &no_workspace, sizeof(no_workspace)));
  hipblasLtMatmulHeuristicResult_t result{};
  int count = 0;
  const bool available =
      hipblasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 1,
                                      &result, &count) == HIPBLAS_STATUS_SUCCESS &&
      count > 0;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceDestroy(pref));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescDestroy(op_desc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(d_desc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(b_desc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(a_desc));
  cache[key] = available;
  return available;
}
#endif


static class HandlePool {
public:
  hipblasLtHandle_t get(int device_id) 
  {
    std::lock_guard<std::mutex> lock(mt);

    if (pool.empty())
    {
      int device_count = 0; 
      NVTE_CHECK_CUDA(hipGetDeviceCount(&device_count));
      pool.resize(device_count);
      return nullptr;
    }

    if (!pool[device_id].empty())
    {
      hipblasLtHandle_t h = pool[device_id].front();
      pool[device_id].pop_front();
      return h;
    }

    return nullptr;
  }

  hipblasLtHandle_t obtain(int device_id) 
  {
    hipblasLtHandle_t h = get(device_id);
    if (h == nullptr)
    {
      NVTE_CHECK_HIPBLASLT(hipblasLtCreate(&h));
    }
    return h;
  }

  void store(const std::vector<hipblasLtHandle_t>& handles)
  {
    std::lock_guard<std::mutex> lock(mt);
    if (pool.empty())
    {
      std::cout << "[ERROR] Attempt to store handles to invalid pool" << std::endl;
    }
    for (unsigned int i=0; i<pool.size(); i++)
    {
      if (handles[i] != nullptr)
      {
        pool[i].push_front(handles[i]);
      }
    }
  }

  ~HandlePool() {
#if DESTROY_HIPBLASLT_HANDLES_POOL
    std::lock_guard<std::mutex> lock(mt);
    for (auto & hlist : pool)
    {
      for (auto & h : hlist)
      {
        hipblasLtDestroy(h);
      }
    }
    pool.clear();
#endif
  }

  inline size_t get_size() const
  {
    return pool.size();
  }

private:
  std::mutex mt;
  using Pool = std::vector<std::forward_list<hipblasLtHandle_t>>;
  // Order of destructors between thread_local and global is not actually guaranteed
  // As a simple w/a make pool storage "leaky"
  // Just do not destruct it and do not destroy hipbladLt handles
  // Let OS deal with it on application exit
#if DESTROY_HIPBLASLT_HANDLES_POOL
  Pool pool;
#else
  Pool &pool = *new Pool();
#endif
} handle_pool;


thread_local static class HandleCache {
public:
  hipblasLtHandle_t get(int device_id) const
  {
    return d.empty() ? nullptr : d[device_id];
  }

  hipblasLtHandle_t obtain(int device_id)
  {
    hipblasLtHandle_t h = get(device_id);
    if (h)
    {
      return h;
    }
    h = handle_pool.obtain(device_id);
    set(device_id, h);
    return h;
  }

  void set(int device_id, hipblasLtHandle_t h) 
  { 
    if (d.empty())
    {
      d.resize(handle_pool.get_size());
    }
    d[device_id] = h;
  }

  ~HandleCache()
  {
    if (!d.empty())
    {
      handle_pool.store(d);
    }
  }

private:
  std::vector<hipblasLtHandle_t> d;
} cached_handles;


class csv_helper
{
public:
  struct start {};
  struct end {};

  csv_helper(std::ostream& os, char sep_val) : m_os{ os }, m_sep_val(sep_val), m_start(true), m_sep("") {}

  csv_helper& operator << (const start&)
  {
    m_start = true;
    return *this;
  }

  csv_helper& operator << (const end&)
  {
    m_sep="";
    m_start = false;
    return *this;
  }

  template< typename T>
  csv_helper& operator<<(const T& v)
  {
    m_os << m_sep << v;
    if (m_start)
    {
      m_start = false;
      m_sep = m_sep_val;
    }
    return *this;
  }

private:
  std::ostream& m_os;
  char m_sep_val;
  bool m_start;
  std::string m_sep;
};


template<typename T>
class NameMapper
{
public:
  NameMapper(const std::unordered_map<T, std::string_view>& name_map): map(name_map) {}
  const std::string_view &getName(const T &val) {
    return map.at(val);
  }
  T getValue(const std::string& name, const char *label="", std::function<bool(const T&)> filter = nullptr)
  {
    for (auto iter = map.begin(); iter != map.end(); ++iter)
    {
      if ((name == iter->second) && (!filter || filter(iter->first))) return iter->first;
    }
    NVTE_ERROR("Invalid ", label, " name: ", name);
  }
protected: 
  const std::unordered_map<T, std::string_view> &map;
};

static std::unordered_map<hipDataType, std::string_view> type_name_map = {
  {HIP_R_32F, "float32"},
  {HIP_R_16F, "float16"},
  {HIP_R_16BF, "bfloat16"},
  {HIP_R_8F_E4M3_FNUZ, "float8e4m3"},
  {HIP_R_8F_E5M2_FNUZ, "float8e5m2"},
  {HIP_R_8F_E4M3, "float8e4m3"},
  {HIP_R_8F_E5M2, "float8e5m2"},
  {HIP_R_4F_E2M1, "float4e2m1"},
};
static NameMapper<hipDataType> typeNameMapper(type_name_map);

static std::unordered_map<hipblasOperation_t, std::string_view> trans_name_map = {
  {HIPBLAS_OP_N, "N"},
  {HIPBLAS_OP_T, "T"}
};
static NameMapper<hipblasOperation_t> transposeNameMapper(trans_name_map);

static std::unordered_map<hipblasLtEpilogue_t, std::string_view> epi_name_map = {
  {HIPBLASLT_EPILOGUE_DEFAULT, "-"},
  {HIPBLASLT_EPILOGUE_BIAS, "bias"},
  {HIPBLASLT_EPILOGUE_GELU_AUX, "geluaux"},
  {HIPBLASLT_EPILOGUE_GELU_AUX_BIAS, "geluauxbias"},
  {HIPBLASLT_EPILOGUE_DGELU, "dgelu"},
  {HIPBLASLT_EPILOGUE_DGELU_BGRAD, "dgelubgrad"},
  {HIPBLASLT_EPILOGUE_BGRADB, "bgradb"}
};
static NameMapper<hipblasLtEpilogue_t> epilogueNameMapper(epi_name_map);

static std::unordered_map<hipblasComputeType_t, std::string_view> comp_name_map = {
  {HIPBLAS_COMPUTE_32F, "f32"}
};
static NameMapper<hipblasComputeType_t> computeNameMapper(comp_name_map);

static class GemmAlgoCache {
public:
  // Device ID used to key cached algos: legacy ID (major*100 + minor) * 100 + variant.
  // The variant distinguishes targets sharing major/minor: 1 = gfx1250-strict (A0), 0 = default.
  static int device_cap_id(const hipDeviceProp_t &prop)
  {
    const int legacy_id = prop.major * 100 + prop.minor;
    int variant = 0;
    if (legacy_id == 1205)
    {
      // gfx1250 A0 is reported as gfx1250-strict
      variant = std::strstr(prop.gcnArchName, "-strict") ? 1 : 0;
    }
    return legacy_id * 100 + variant;
  }

  struct Key {
    int deviceCap;
    hipDataType a_type, b_type, d_type, bias_type, aux_type;
    int m, n, k;
    int lda, ldb, ldd;
    hipblasOperation_t transa, transb;
    //Make it int instead of hipblasLtMatmulMatrixScale_t for compatibility with old hipblasLt
    int scaling_mode;
    hipblasLtEpilogue_t epilogue;
    bool fp4_alpha_device_vector;  // FP4 uses ALPHA_DEVICE_VECTOR pointer mode

    Key(int deviceCap_,
        hipDataType a_type_, hipDataType b_type_,
        hipDataType d_type_, hipDataType bias_type_, hipDataType aux_type_,
        int m_, int n_, int k_, int lda_, int ldb_, int ldd_,
        hipblasOperation_t transa_, hipblasOperation_t transb_,
        int scaling_mode_, hipblasLtEpilogue_t epilogue_,
        bool fp4_alpha_device_vector_)
    {
      // Zero the whole object (including padding bytes) BEFORE assigning the
      // members, so the byte-wise Comp below never compares stack garbage.
      std::memset(this, 0, sizeof(*this));
      deviceCap = deviceCap_;
      a_type = a_type_; b_type = b_type_;
      d_type = d_type_; bias_type = bias_type_; aux_type = aux_type_;
      m = m_; n = n_; k = k_; lda = lda_; ldb = ldb_; ldd = ldd_;
      transa = transa_; transb = transb_;
      scaling_mode = scaling_mode_; epilogue = epilogue_;
      fp4_alpha_device_vector = fp4_alpha_device_vector_;
    }

    Key() { std::memset(this, 0, sizeof(*this)); }

    bool operator==(const Key &val) const
    {
      return ((deviceCap == val.deviceCap)
      && (a_type == val.a_type) && (b_type == val.b_type)
      && (d_type == val.d_type) && (bias_type == val.bias_type)
      && (aux_type == val.aux_type)
      && (m == val.m) && (n == val.n) && (k == val.k)
      && (lda == val.lda) && (ldb == val.ldb) && (ldd == val.ldd)
      && (transa == val.transa) && (transb == val.transb)
      && (scaling_mode == val.scaling_mode) && (epilogue == val.epilogue)
      && (fp4_alpha_device_vector == val.fp4_alpha_device_vector) );
    }

    struct Comp
    {
      bool operator()(const Key& lhs, const Key& rhs) const
      {
        // Safe because Key zero-inits all padding in its constructors, so the
        // byte representation is fully determined by the logical fields.
        return ::std::string_view((const char*)&lhs, sizeof(lhs)) < ::std::string_view((const char*)&rhs, sizeof(rhs));
      }
    };
  };

  void init()
  {
    std::lock_guard<std::mutex> lock(mt);
    int device_count = 0; 
    NVTE_CHECK_CUDA(hipGetDeviceCount(&device_count));
    dev_cap.resize(device_count);
    for (int i=0; i<device_count; i++)
    {
      hipDeviceProp_t prop;
      NVTE_CHECK_CUDA(hipGetDeviceProperties(&prop, i));
      dev_cap[i] = device_cap_id(prop);
    }
    load_();
    save_();
  }

  inline int device_cap(int device_id)
  {
    if (dev_cap.empty())
      init();
    return dev_cap[device_id];
  }

  struct Algo {
    std::optional<hipblasLtMatmulAlgo_t> algo;
    int64_t algoId;
    int index;
    size_t ws_size_min;
    size_t ws_size_max;
    bool device_scalar_alpha = false;  // Native NVFP4: algo was selected with a device scalar alpha
    Algo(): algo(), index(-1), algoId(), ws_size_min(0), ws_size_max(0) {}
    Algo(int idx, int64_t id, size_t ws_min, size_t ws_max): algo(), index(idx), algoId(id), ws_size_min(ws_min), ws_size_max(ws_max) {}
    inline bool hasId() { return index>=0; } const
    static inline int64_t getAlgoId(const hipblasLtMatmulAlgo_t &algo)
    {
      return *(const int64_t*)&algo;
    }
  };

  bool find(const Key &cfg, size_t ws_size, Algo &algo)
  {
    std::lock_guard<std::mutex> lock(mt);
    if (auto *pentry = find_(cfg, ws_size, ws_size); pentry != nullptr)
    {
      algo = *pentry;
      return true;
    }
    return false;
  }

  void store(const Key &cfg, const Algo &algo)
  {
    size_t ws_size_min = algo.ws_size_min;
    size_t ws_size_max = algo.ws_size_max;
    NVTE_CHECK(ws_size_max >= ws_size_min, "Invalid WS size");
    std::lock_guard<std::mutex> lock(mt);

    //Remove overlapping with existing entries;
    while (auto* pentry = find_(cfg, ws_size_min, ws_size_max)) {
      if (pentry->ws_size_min <= ws_size_min && pentry->ws_size_max >= ws_size_max)
      {
        *pentry = algo;
        save_();
        return;
      }

      if (ws_size_max > pentry->ws_size_max)
      {
        ws_size_min = pentry->ws_size_max + 1;
      }
      else if (ws_size_min < pentry->ws_size_min)
      {
        ws_size_max = pentry->ws_size_min - 1;
      }
      else
      {
        //Should never be here
        NVTE_ERROR("Cannot merge WS size range");
      }
    }

    //Merge to adjusted entry if possible
    auto* pentry = find_(cfg, ws_size_min - 1, ws_size_min);
    if (pentry && pentry->algoId == algo.algoId && pentry->device_scalar_alpha == algo.device_scalar_alpha)
    {
      pentry->algo = algo.algo;
      pentry->ws_size_max = ws_size_max;
      save_();
    }
    else
    {
      auto it = d.emplace(cfg, algo);
      it->second.ws_size_min = ws_size_min;
      it->second.ws_size_max = ws_size_max;
      save_(it->first, it->second);
    }
  }

protected:

  Algo* find_(const Key &cfg, size_t ws_min, size_t ws_max)
  {
    const auto key_range = d.equal_range(cfg);
    for (auto i = key_range.first; i != key_range.second; i++)
    {
      if (ws_min <= i->second.ws_size_max && ws_max >= i->second.ws_size_min)
      {
        return &i->second;
      }
    }
    return nullptr;
  }

  void header_(std::ostream& ofs)
  {
    csv_helper fs(ofs, csv_sep);
    fs << "dev_cap" << "m" << "n"  << "k" << "trans_a" << "trans_b" 
    << "type_a" << "type_b" << "type_d" << "bias_type" << "aux_type"
    << "lda" << "ldb" << "ldd" << "scale_mode" << "epi" << "comp" << "scale_type"
    << "fp4_alpha" << "dev_scalar_alpha" << "ws_min" << "ws_max" << "algo_id" << "aidx";
  }
  
  void load_()
  {
    const char* env = std::getenv("TE_HIPBLASLT_ALGO_LOAD");
    if (env == nullptr || env[0] == '\0')
    {
      return;
    }
    std::ifstream ifs{env};
    if (!ifs.is_open())
    {
      std::cerr << "Could not load autotune results storage " << env << "\n";
      return;
    }
    std::cout << "Loading autotune results from " << env << "\n";

    Key cfg;
    std::string line;
    std::getline(ifs, line); // the first line with legend
    {
      std::ostringstream hline;
      header_(hline);
      if (hline.str() != line) {
        std::cerr << "Incorrect algo storage legend. Expected " << hline.str() << "\n";
        return;
      }
    }

    while(std::getline(ifs, line)) 
    {
      line.erase(0, line.find_first_not_of(" \t\n\r\f\v"));
      if (auto pos = line.find_last_not_of(" \t\n\r\f\v"); pos != std::string::npos)
      {
        line.resize(pos+1);
      }
      if (line.empty() || line[0] == '#') continue;
      std::istringstream is(line);
      char c;
      std::string type_a, type_b, type_d, bias_type, aux_type, trans_a, trans_b, epi, comp, scale;
      int64_t algo_id;
      int algo_idx;
      size_t ws_min, ws_max;

      is >> std::skipws;
      is >> cfg.deviceCap >> c >> cfg.m >> c >> cfg.n >> c >> cfg.k >> c;
      // Caches saved before the variant was added store the legacy ID (e.g. 904); convert it.
      // Legacy gfx1250 entries (1205) are intentionally not converted (pre-strict tunings)
      // and are dropped by the device filter below.
      if (cfg.deviceCap < 1000)
      {
        cfg.deviceCap *= 100;
      }

      //Filter out entries for devices not presented on the curent system
      bool b_found = false;
      for (int i=0; i<dev_cap.size(); i++)
      {
        if (dev_cap[i] == cfg.deviceCap)
        {
          b_found = true;
          break;
        }
      }
      if (!b_found) continue;

      std::getline(is, trans_a, csv_sep);
      std::getline(is, trans_b, csv_sep);
      std::getline(is, type_a, csv_sep);
      std::getline(is, type_b, csv_sep);
      std::getline(is, type_d, csv_sep);
      std::getline(is, bias_type, csv_sep);
      std::getline(is, aux_type, csv_sep);
      is >> cfg.lda >> c >> cfg.ldb >> c >> cfg.ldd >> c >> cfg.scaling_mode >> c;
      std::getline(is, epi, csv_sep);
      std::getline(is, comp, csv_sep);
      std::getline(is, scale, csv_sep);
      int fp4_alpha = 0;
      int dev_scalar_alpha = 0;
      is >> fp4_alpha >> c >> dev_scalar_alpha >> c >> ws_min >> c >> ws_max >> c >> algo_id >> c >> algo_idx;
      cfg.fp4_alpha_device_vector = (fp4_alpha != 0);
  
      if (is.bad())
      {
        std::cerr << "Parsing CSV line failed: " << line << "\n";
        return;
      }

      if (ws_min > ws_max)
      {
        std::cout << "[WARNING] Invalid WS size at " << line << "\n";
        continue;
      }

      //Check and filter out compute and scale types
      if (computeNameMapper.getValue(comp, "comp") != HIPBLAS_COMPUTE_32F ||
        typeNameMapper.getValue(scale, "scale") != HIP_R_32F)
      {
        continue;
      }

#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
      if (cfg.scaling_mode < 0 || cfg.scaling_mode >= (int)HIPBLASLT_MATMUL_MATRIX_SCALE_END)
#else
      if (cfg.scaling_mode != 0)
#endif
      {
        std::cout << "[WARNING] Unsupported scaling mode at " << line << "\n";
        continue;
      }

      auto fp8_filter = te_fp8_fnuz()
                            ? [](const hipDataType& val) 
                                { return (val != HIP_R_8F_E4M3 && val != HIP_R_8F_E5M2); }
                            : [](const hipDataType& val) {
                                return (val != HIP_R_8F_E4M3_FNUZ && val != HIP_R_8F_E5M2_FNUZ);
                              };

      cfg.a_type = typeNameMapper.getValue(type_a, "type_a", fp8_filter);
      cfg.b_type = typeNameMapper.getValue(type_b, "type_b", fp8_filter);
      cfg.d_type = typeNameMapper.getValue(type_d, "type_d", fp8_filter);
      cfg.bias_type = (bias_type == "-")
                          ? (hipDataType)-1
                          : typeNameMapper.getValue(bias_type, "bias_type", fp8_filter);
      cfg.aux_type = (aux_type == "-")
                          ? (hipDataType)-1
                          : typeNameMapper.getValue(aux_type, "aux_type", fp8_filter);

      cfg.transa = transposeNameMapper.getValue(trans_a, "trans_a");
      cfg.transb = transposeNameMapper.getValue(trans_b, "trans_b");

      cfg.epilogue = epilogueNameMapper.getValue(epi, "epi");

      if (find_(cfg, ws_min, ws_max))
      {
          std::cout << "[WARNING] Duplicated/overlapped entry in algo cache\n";
          continue;
      }

      Algo algo(algo_idx, algo_id, ws_min, ws_max);
      algo.device_scalar_alpha = (dev_scalar_alpha != 0);
      d.emplace(cfg, algo);
    }
  }

  bool can_save_(bool reopen = false)
  {
    if (!save_fs)
    {
      const char* temp = std::getenv("TE_HIPBLASLT_ALGO_SAVE");
      if (temp == nullptr || temp[0] == '\0')
      {
        return false;
      }

      save_fs_name = temp;

      pid_t pid = getpid();

      size_t pos = 0;
      while ((pos = save_fs_name.find("%i", pos)) != std::string::npos) {
        save_fs_name.replace(pos, 2, std::to_string(pid));
      }

      save_fs = std::make_unique<std::ofstream>();
      std::cout << "Saving autotune results to " << save_fs_name << "\n";
    }

    if (reopen)
    {
      if (save_fs->is_open())
      {
        save_fs->close();
      }
      save_fs->open(save_fs_name, std::ios_base::trunc);
    }

    if (save_fs->is_open() && !save_fs->bad())
    {
      return true;
    }
    else
    {
      if (reopen) std::cerr << "Could not open autotune results storage " << save_fs_name << "\n";
      return false;
    }
  }

  void save_()
  {
    if (!can_save_(true))
    {
      return;
    }
    header_(*save_fs);
    *save_fs << "\n";

    for (const auto &elem: d)
    {
      save_(elem.first, elem.second);
    }
  }

  void save_(const Key &cfg, const Algo &algo)
  {
    if (!can_save_())
    {
      return;
    }
    csv_helper csv(*save_fs, csv_sep);
    csv << cfg.deviceCap << cfg.m << cfg.n << cfg.k 
      << transposeNameMapper.getName(cfg.transa) << transposeNameMapper.getName(cfg.transb)
      << typeNameMapper.getName(cfg.a_type) << typeNameMapper.getName(cfg.b_type) << typeNameMapper.getName(cfg.d_type)
      << ((cfg.bias_type == (hipDataType)-1) ? "-" : typeNameMapper.getName(cfg.bias_type))
      << ((cfg.aux_type == (hipDataType)-1) ? "-" : typeNameMapper.getName(cfg.aux_type))
      << cfg.lda << cfg.ldb << cfg.ldd << cfg.scaling_mode << epilogueNameMapper.getName(cfg.epilogue)
      << computeNameMapper.getName(HIPBLAS_COMPUTE_32F) << typeNameMapper.getName(HIP_R_32F)
      << (cfg.fp4_alpha_device_vector ? 1 : 0)
      << (algo.device_scalar_alpha ? 1 : 0)
      << algo.ws_size_min << algo.ws_size_max << algo.algoId << algo.index
      << csv_helper::end() << "\n";
  }

private:
  std::vector<int> dev_cap;
  constexpr static char csv_sep = ','; 
  std::unique_ptr<std::ofstream> save_fs;
  std::string save_fs_name;
  std::mutex mt;
  /* Map of problem config to tuple of ws_size and Algo
   * When searching, elements matching Key are filtered 
   * for requested WS size be between Algo.ws_size and pair.first
   */
  std::multimap<Key, Algo, Key::Comp> d;
} algoCache;

static inline int getIntEnv(const char *name, int defval, int minval)
{
  int val = defval;
  const char* env = std::getenv(name);
  if (env != nullptr && env[0] != '\0')
  {
     val = atoi(env);
     if (val < minval)
     {
        val = minval;
     }
  }
  return val;
}


/* Warning: only call once per device!
 * When calling nvte_multi_stream_cublas_gemm with hipblaslt backend
 * need to create multiple handles corresponding to compute_streams
 * to avoid a handle be used by multi-streams concurrently.
 */
static void init_hipblaslt_handles(hipblasLtHandle_t* hipblaslt_handles) {
  NVTE_CHECK(hipblaslt_handles != nullptr);
  for (int i = 0; i < nvte_get_num_compute_streams(); i++) {
    NVTE_CHECK_HIPBLASLT(hipblasLtCreate(&hipblaslt_handles[i]));
  }
}

// Select device scalar alpha for a native NVFP4 GEMM if hipBLASLt has a kernel for this config (not all
// NVFP4 kernels support it yet). `cached` is the mode stored with a known algo and is applied as is; without
// one, hipBLASLt is probed. Returns false and leaves host pointer mode otherwise.
static bool use_device_scalar_alpha(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t operationDesc,
                                    hipblasLtMatrixLayout_t Adesc, hipblasLtMatrixLayout_t Bdesc,
                                    hipblasLtMatrixLayout_t Ddesc, size_t workspaceSize,
                                    const GemmAlgoCache::Key& cfg, std::optional<bool> cached) {
#ifdef NVTE_HIPBLASLT_DEVICE_SCALAR_ALPHA
  if (cached.has_value() && !*cached) {
    return false;
  }
  int32_t pointer_mode = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
      operationDesc, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));
  if (cached.has_value()) {
    return true;
  }

  hipblasLtMatmulPreference_t preference = nullptr;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceCreate(&preference));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceSize, sizeof(workspaceSize)));
  hipblasLtMatmulHeuristicResult_t result;
  int count = 0;
  const hipblasStatus_t status = hipblasLtMatmulAlgoGetHeuristic(
      handle, operationDesc, Adesc, Bdesc, Ddesc, Ddesc, preference, 1, &result, &count);
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceDestroy(preference));
  if (status == HIPBLAS_STATUS_SUCCESS && count > 0) {
    return true;
  }

  {
    // Shapes vary with MoE routing but kernel availability does not, so warn once per shape-free config.
    static std::mutex mt;
    static std::set<GemmAlgoCache::Key, GemmAlgoCache::Key::Comp> warned;
    GemmAlgoCache::Key family = cfg;
    family.m = family.n = family.k = family.lda = family.ldb = family.ldd = 0;
    std::lock_guard<std::mutex> lock(mt);
    if (warned.insert(family).second) {
      // std::string because concat_strings would print a string_view char by char.
      const std::string d_type(typeNameMapper.getName(cfg.d_type));
      const std::string epilogue(cfg.epilogue == HIPBLASLT_EPILOGUE_DEFAULT
                                     ? "none" : epilogueNameMapper.getName(cfg.epilogue));
      NVTE_WARN("hipBLASLt has no device scalar alpha kernel for NVFP4 GEMM d_type=", d_type,
                " epilogue=", epilogue, " (first seen at m=", cfg.m, " n=", cfg.n, " k=", cfg.k,
                "); falling back to host alpha, which synchronizes the stream on every call.");
    }
  }

  pointer_mode = HIPBLASLT_POINTER_MODE_HOST;
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
      operationDesc, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));
  return false;
#else
  return false;
#endif
}


void hipblaslt_gemm(const Tensor *inputA,
                    const Tensor *inputB,
                    Tensor *outputD,
                    const Tensor *inputBias,
                    Tensor *outputPreGelu,
                    int m, int n, int k,
                    int lda, int ldb, int ldd,
                    hipblasOperation_t transa,
                    hipblasOperation_t transb,
                    bool grad,
                    void* workspace,
                    size_t workspaceSize,
                    float alpha, float beta,
                    bool use_split_accumulator,
                    int math_sm_count,
                    hipStream_t stream,
                    hipblasLtHandle_t handle
) {
  // Return immediately if GEMM is trivial
  if (m <= 0 || n <= 0) {
    return;
  }
  NVTE_CHECK(k > 0);

  GemmParam param = CanonicalizeGemmInput(*inputA, transa, *inputB, transb, m, n, k);

  // NVFP4 GEMM. On gfx1250 hipBLASLt consumes the FP4 (E2M1) data and the FP8 (E4M3)
  // per-16-element block scales natively, so we hand the operands to the GEMM unchanged.
  // On every other architecture hipBLASLt cannot consume the block scales, so we fall
  // back to dequantizing FP4 -> BF16 (block scales only) and running a standard BF16 GEMM.
  //
  // The per-tensor amax correction c0 = alpha * amax_A * amax_B / (fp4_max^2 * fp8_max_A * fp8_max_B)
  // is folded into the GEMM alpha. The native path passes c0 as a device scalar alpha
  // (HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT) when hipBLASLt has a solution for it
  // and otherwise reads c0 back to a host scalar alpha; the BF16 dequant fallback uses a device
  // alpha vector (HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST).
  //
  // Only NVFP4 uses this dequant fallback. MXFP4 (also an FP4 data dtype) has a native
  // hipBLASLt path, so gate on the scaling mode rather than the FP4 data dtype (which
  // would match both).
  const bool use_nvfp4 =
      is_nvfp_scaling(inputA->scaling_mode) || is_nvfp_scaling(inputB->scaling_mode);
  // Block-scale dtype of each NVFP4 operand as read (mirrors CanonicalizeGemmInput).
  auto nvfp4_scale_dtype = [](const Tensor* t, bool rowwise) {
    if (!is_nvfp_scaling(t->scaling_mode)) {
      return DType::kFloat8E4M3;
    }
    return rowwise ? t->scale_inv.dtype : t->columnwise_scale_inv.dtype;
  };
  const DType nvfp4_a_scale_dtype = nvfp4_scale_dtype(inputA, transa == CUBLAS_OP_T);
  const DType nvfp4_b_scale_dtype = nvfp4_scale_dtype(inputB, transb == CUBLAS_OP_N);

  // Needed before the NVFP4 path decision: the UE5M3 kernel probe queries hipBLASLt.
  int device_id;
  NVTE_CHECK_CUDA(hipGetDevice(&device_id));

  if (handle == nullptr) {
    handle = cached_handles.get(device_id);
    if (handle == nullptr)
    {
      handle = cached_handles.obtain(device_id);
    }
  }

  // Native NVFP4 GEMM on gfx1250: hipBLASLt consumes the FP8 (E4M3 or UE5M3) block scales directly,
  // but it reads them in a K-tiled layout (setup_nvfp4_gemm_native re-lays TE's row-major scales
  // into it). Everything else, including UE5M3 GEMMs hipBLASLt has no kernels for, uses the BF16
  // dequant fallback.
#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
  bool use_nvfp4_native = use_nvfp4 && cuda::sm_arch() == 125;
  if (use_nvfp4_native && (nvfp4_a_scale_dtype == DType::kFloat8UE5M3 ||
                           nvfp4_b_scale_dtype == DType::kFloat8UE5M3)) {
#if (HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3)
    use_nvfp4_native = nvfp4_a_scale_dtype == nvfp4_b_scale_dtype &&
                       nvfp4_ue5m3_native_available(handle, device_id,
                                                    get_hipblaslt_dtype(outputD->data.dtype));
#else
    use_nvfp4_native = false;
#endif
  }
#else
  const bool use_nvfp4_native = false;
#endif
  const void* alpha_ptr = static_cast<const void*>(&alpha);
  const void* beta_ptr  = static_cast<const void*>(&beta);

  // Native NVFP4 (gfx1250) uses c0 as alpha so hipBLASLt computes c0*(A*B) + beta*C in one
  // fp32-accumulated round; beta stays the caller's. alpha_ptr is set once the pointer mode is known.
  float nvfp4_c0 = 1.0f;
  const float* nvfp4_c0_dev = nullptr;
  const void* nvfp4_scaleA_swz = nullptr;
  const void* nvfp4_scaleB_swz = nullptr;
  if (use_nvfp4_native) {
    setup_nvfp4_gemm_native(*inputA, transa, *inputB, transb, m, n, k, alpha,
                            workspace, workspaceSize, &nvfp4_c0_dev,
                            &nvfp4_scaleA_swz, &nvfp4_scaleB_swz, stream);
  } else if (use_nvfp4) {
    dequant_fp4_gemm_inputs(param, *inputA, transa, *inputB, transb,
                            m, n, k, alpha, workspace, workspaceSize,
                            &alpha_ptr, stream);
  }

  bool nvte_log_gemm_config = false;
  if (const char* env_p = std::getenv("NVTE_LOG_GEMM_CONFIG") ) {
      nvte_log_gemm_config = (strcmp(env_p, "1") == 0);
  }

  if (nvte_log_gemm_config) {
    const bool use_fp8 = is_fp8_dtype(param.Atype) || is_fp8_dtype(param.Btype);
    const bool a_tensor = is_tensor_scaling(inputA->scaling_mode);
    const bool a_block  = is_block_scaling(inputA->scaling_mode);

    std::cout << "m=" << m << " k=" << k << " n=" << n 
        << " transa=" << (param.transA == HIPBLAS_OP_T ? "T" : "N")
        << " transb=" << (param.transB == HIPBLAS_OP_T ? "T" : "N")
        << " A_type=" << (int)(param.Atype)
        << " B_type=" << (int)(param.Btype)
        << " D_type=" << (int)outputD->data.dtype
        << " bias_type=" << (int)inputBias->data.dtype
        << " grad=" << grad
        << " bias=" << (inputBias->data.dptr != nullptr)
        << " gelu=" << (outputPreGelu->data.dptr != nullptr)
        << " use_fp8=" << use_fp8
        << " scale_mode=" << (a_tensor ? "tensor" : a_block ? "mxfp8" : "unsupported")
        << " alpha=" << alpha << " beta=" << beta
        << std::endl;
  }
  
  void *D = outputD->data.dptr;
  void *C = D;
  void *D_scale = outputD->scale.dptr;
  void *D_amax = outputD->amax.dptr;
  void *bias_ptr = inputBias->data.dptr;
  const bool bias = bias_ptr != nullptr;
  void *pre_gelu_out = outputPreGelu->data.dptr;
  const bool gelu = pre_gelu_out != nullptr;
  const bool use_fp8 = is_fp8_dtype(param.Atype) || is_fp8_dtype(param.Btype);
  const bool use_mxfp4 = is_mxfp4_scaling(inputA->scaling_mode);

  const hipDataType A_type = get_hipblaslt_dtype(param.Atype);
  const hipDataType B_type = get_hipblaslt_dtype(param.Btype);
  const hipDataType D_type = get_hipblaslt_dtype(outputD->data.dtype);
  const hipDataType bias_type = get_hipblaslt_dtype(inputBias->data.dtype);
  const hipDataType aux_type = get_hipblaslt_dtype(outputPreGelu->data.dtype);

  NVTE_CHECK(!is_fp8_dtype(param.Atype) || param.A_scale_inv != nullptr,
             "FP8 input to GEMM requires inverse of scale!");
  NVTE_CHECK(!is_fp8_dtype(param.Btype) || param.B_scale_inv != nullptr,
             "FP8 input to GEMM requires inverse of scale!");
  // For the native NVFP4 path the FP4 operands keep their block scales; the dequant
  // fallback clears these (param.Atype/Btype become BF16) so the checks below are no-ops there.
  NVTE_CHECK(!is_fp4_dtype(param.Atype) || param.A_scale_inv != nullptr,
             "NVFP4 input to GEMM requires inverse of scale!");
  NVTE_CHECK(!is_fp4_dtype(param.Btype) || param.B_scale_inv != nullptr,
             "NVFP4 input to GEMM requires inverse of scale!");

#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
  if (use_fp8 && gelu) {
    hipDeviceProp_t prop;
    NVTE_CHECK_CUDA(hipGetDeviceProperties(&prop, 0));
    // Currently hipblasLT only supports fp8 gemm + gelu fusion only on MI300
    if (prop.major == 9 && prop.minor == 4) {
      bool allow_fp8_gemm = (param.Atype == DType::kFloat8E4M3) &&
                          (param.Btype == DType::kFloat8E4M3) &&
                          (outputD->data.dtype == DType::kFloat8E4M3) &&
                          (!bias || inputBias->data.dtype == DType::kFloat16) &&
                          (outputPreGelu->data.dtype == DType::kFloat16 || outputPreGelu->data.dtype == outputD->data.dtype);
      NVTE_CHECK(allow_fp8_gemm, "fp8 gemm + gelu fusion is unavailable with current config!");
    } else {
      NVTE_CHECK(false, "fp8 gemm + gelu fusion is unavailable right now!");
    }
  }
#else
  // fp8 + gelu fusion + fp8 aux is unavailable right now.
  if (use_fp8) {
    NVTE_CHECK(!gelu, "fp8 gemm + gelu fusion is unavailable right now!");
  }
#endif

  hipblasLtMatmulDesc_t       operationDesc = nullptr;
  hipblasLtMatrixLayout_t     Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_DEFAULT;

  int64_t ld_gelumat = (int64_t) ldd;

  // default to tf32 except for e5m2 inputs where the config is not supported
  hipblasComputeType_t gemm_compute_type = HIPBLAS_COMPUTE_32F;

  // Create matrix descriptors. Not setting any extra attributes.
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&Adesc, A_type,
                                                   param.transA == HIPBLAS_OP_N ? m : k,
                                                   param.transA == HIPBLAS_OP_N ? k : m,
                                                   param.lda));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&Bdesc, B_type,
                                                   param.transB == HIPBLAS_OP_N ? k : n,
                                                   param.transB == HIPBLAS_OP_N ? n : k,
                                                   param.ldb));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutCreate(&Ddesc, D_type, m, n, ldd));
  Cdesc = Ddesc;

  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescCreate(&operationDesc, gemm_compute_type, HIP_R_32F));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                       &param.transA, sizeof(param.transA)));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                                       &param.transB, sizeof(param.transB)));

  // set fp8 attributes -- input and output types should already be set to fp8 as appropriate
  // Note: gelu fusion is available for certain config from rocm 7.0
  // amax(D) either (next op is high precision).
#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
    hipblasLtMatmulMatrixScale_t scaling_mode = (hipblasLtMatmulMatrixScale_t)0;
#else
    constexpr int scaling_mode = 0;
#endif
  if (use_fp8 || use_mxfp4) {
    // Split accumulator.
    const int8_t fastAccuMode = (use_split_accumulator) ? 0 : 1;
    /*
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                     HIPBLASLT_MATMUL_DESC_FAST_ACCUM, //TODO: We don't have fast accum mode yet
                                                     &fastAccuMode,
                                                     sizeof(fastAccuMode)));
    */
    if ((is_delayed_tensor_scaling(inputA->scaling_mode) &&
         is_delayed_tensor_scaling(inputB->scaling_mode))) {
#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
      scaling_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    } else if ((is_block_scaling(inputA->scaling_mode) && is_block_scaling(inputB->scaling_mode))) {
      // Block scaling: MXFP8 and MXFP4 both use UE8M0 block-32 scales.
      // MXFP4 can additionally use hipBLASLt's pre-swizzled UE8M0 scale mode
      // (BLK32_UE8M0_32_8_EXT).
      const bool mxfp4_swizzled = use_mxfp4 && inputA->with_gemm_swizzled_scales;
#if (HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3)
      scaling_mode = mxfp4_swizzled ? HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT
                                    : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
#else
      NVTE_CHECK(!mxfp4_swizzled,
                 "MXFP4 pre-swizzled scale mode (1001) requires hipBLASLt >= 1.3.");
      scaling_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
#endif
      NVTE_CHECK(!is_fp8_dtype(outputD->data.dtype), "FP8 output is not supported with block scaling mode.");
#endif
    } else {
      NVTE_ERROR("Not implemented scaling modes: " + to_string(inputA->scaling_mode) + " and  " +
                 to_string(inputB->scaling_mode) + ".");
    }
    NVTE_CHECK_HIPBLASLT(
        hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                        &param.A_scale_inv, sizeof(param.A_scale_inv)));
    NVTE_CHECK_HIPBLASLT(
        hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                        &param.B_scale_inv, sizeof(param.B_scale_inv)));
#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaling_mode, sizeof(scaling_mode)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaling_mode, sizeof(scaling_mode)));
#endif

    if (is_fp8_dtype(outputD->data.dtype)) {
      NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER, &D_scale, sizeof(D_scale)));
      NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER, &D_amax, sizeof(D_amax)));
    }
    if (bias) {
      NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                       HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                       &bias_type, sizeof(bias_type)));
    }
#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
    if (gelu){
      NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                        HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
                                                        &aux_type,
                                                        sizeof(aux_type)));
    }
#endif
  }

#if HIPBLASLT_VERSION_MAJOR > 0 || HIPBLASLT_VERSION_MINOR >= 15
  if (use_nvfp4_native) {
    // Native NVFP4 GEMM (gfx1250): the FP4 (E2M1) operands carry FP8 (E4M3 or UE5M3) scales, one
    // per 16-element block along the contraction (innermost) dimension. hipBLASLt applies these
    // block scales (K-tiled, see setup_nvfp4_gemm_native); the per-tensor amax correction rides on
    // the alpha (c0) so it is folded into the GEMM itself.
#if (HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3)
    scaling_mode = (nvfp4_a_scale_dtype == DType::kFloat8UE5M3)
                       ? HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT
                       : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
#else
    scaling_mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
#endif
    NVTE_CHECK_HIPBLASLT(
        hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                        &nvfp4_scaleA_swz, sizeof(nvfp4_scaleA_swz)));
    NVTE_CHECK_HIPBLASLT(
        hipblasLtMatmulDescSetAttribute(operationDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                        &nvfp4_scaleB_swz, sizeof(nvfp4_scaleB_swz)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaling_mode, sizeof(scaling_mode)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaling_mode, sizeof(scaling_mode)));
  }
#endif

  if (bias && gelu) {
    if (grad) {
      epilogue = HIPBLASLT_EPILOGUE_DGELU_BGRAD;
    } else {
      epilogue = HIPBLASLT_EPILOGUE_GELU_AUX_BIAS;
    }
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                      HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                      &bias_ptr, sizeof(bias_ptr)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
                            operationDesc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                            &pre_gelu_out, sizeof(pre_gelu_out)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                      HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD,
                                                      &ld_gelumat, sizeof(ld_gelumat)));
    // TODO: future enablement
    //const hipDataType aux_type = get_hipblaslt_dtype(outputPreGelu->data.dtype);
    //NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
    //  operationDesc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, &aux_type, sizeof(aux_type)));
  } else if (bias) {
    if (grad) {
      // grad output is always input B
      epilogue = HIPBLASLT_EPILOGUE_BGRADB;
    } else {
      epilogue = HIPBLASLT_EPILOGUE_BIAS;
    }
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                      HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                      &bias_ptr, sizeof(bias_ptr)));
  } else if (gelu) {
    if (grad) {
      epilogue = HIPBLASLT_EPILOGUE_DGELU;
    } else {
      epilogue = HIPBLASLT_EPILOGUE_GELU_AUX;
    }
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
                            operationDesc, HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                            &pre_gelu_out, sizeof(pre_gelu_out)));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                     HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD,
                                                     &ld_gelumat, sizeof(ld_gelumat)));
  }

  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(operationDesc,
                                                   HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                                   &epilogue, sizeof(epilogue)));

  // Only the BF16 dequant fallback uses the device alpha vector; the native NVFP4 path selects its
  // pointer mode below.
  if (use_nvfp4 && !use_nvfp4_native) {
    int32_t pointer_mode = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        operationDesc, HIPBLASLT_MATMUL_DESC_POINTER_MODE,
        &pointer_mode, sizeof(pointer_mode)));
  }

  GemmAlgoCache::Key gemm_cfg(algoCache.device_cap(device_id), A_type, B_type, D_type,
    (use_fp8 || use_mxfp4) ? bias_type : (hipDataType)-1,
    ((use_fp8 || use_mxfp4) && gelu) ? aux_type : (hipDataType)-1,
    m, n, k, param.lda, param.ldb, ldd, param.transA, param.transB, scaling_mode, epilogue,
    use_nvfp4 && !use_nvfp4_native);

  GemmAlgoCache::Algo cached_algo;
  algoCache.find(gemm_cfg, workspaceSize, cached_algo);

  // Native NVFP4: put the alpha mode on the matmul descriptor; std::nullopt probes hipBLASLt.
  auto set_nvfp4_alpha_mode = [&](std::optional<bool> device_scalar_alpha) {
    cached_algo.device_scalar_alpha = use_device_scalar_alpha(
        handle, operationDesc, Adesc, Bdesc, Ddesc, workspaceSize, gemm_cfg, device_scalar_alpha);
    if (cached_algo.device_scalar_alpha) {
      alpha_ptr = static_cast<const void*>(nvfp4_c0_dev);
    } else {
      NVTE_CHECK_CUDA(hipMemcpyAsync(&nvfp4_c0, nvfp4_c0_dev, sizeof(float), hipMemcpyDeviceToHost,
                                     stream));
      NVTE_CHECK_CUDA(hipStreamSynchronize(stream));
      alpha_ptr = static_cast<const void*>(&nvfp4_c0);
    }
  };

  if (use_nvfp4_native) {
    // A known algo (cached or loaded via TE_HIPBLASLT_ALGO_LOAD) runs in its stored mode.
    set_nvfp4_alpha_mode(cached_algo.hasId() ? std::optional<bool>(cached_algo.device_scalar_alpha)
                                             : std::nullopt);
  }

  if (!cached_algo.algo.has_value())
  {
    bool logTuning = getIntEnv("TE_HIPBLASLT_LOG_TUNING", 0, 0) != 0;

    // Find algo base algo_id directly if tuning file is set.
    if (cached_algo.hasId())
    {
      std::vector<hipblasLtMatmulHeuristicResult_t> algo_arr;
      std::vector<int> algo_index{static_cast<int>(cached_algo.algoId)};
      
      if (hipblaslt_ext::getAlgosFromIndex(handle, algo_index, algo_arr) == HIPBLAS_STATUS_SUCCESS &&
          algo_arr[0].state == HIPBLAS_STATUS_SUCCESS) {
        size_t ws_size_min = 0;
        if (HIPBLAS_STATUS_SUCCESS == hipblaslt_ext::matmulIsAlgoSupported(
          handle,
          operationDesc, 
          alpha_ptr,
          Adesc, 
          Bdesc, 
          beta_ptr,
          Ddesc,
          Ddesc,
          algo_arr[0].algo,
          ws_size_min
        )) {

          if (ws_size_min <= workspaceSize && ws_size_min <= algo_arr[0].workspaceSize) {
            cached_algo.algo = algo_arr[0].algo;
            if (cached_algo.ws_size_min != algo_arr[0].workspaceSize) {
              cached_algo.ws_size_min = algo_arr[0].workspaceSize;
              algoCache.store(gemm_cfg, cached_algo);
            }
          }
        }
      }

      if (logTuning && !cached_algo.algo.has_value()) {
        std::cout << "[WARNING] Cannot get corresponding solution from cached algoId " << cached_algo.algoId << std::endl;
      }

      // Stored algo not usable here (e.g. other hipBLASLt): choose the alpha mode for a new algo.
      if (use_nvfp4_native && !cached_algo.algo.has_value()) {
        set_nvfp4_alpha_mode(std::nullopt);
      }
    }

    int firstAlgo = getIntEnv("TE_HIPBLASLT_ALGO_SELECTION", 0, 0);
    int tuneLoopCount = getIntEnv("TE_HIPBLASLT_TUNING_RUN_COUNT", 0, 0);
    int algoTuneCount = 1;
    std::vector<hipblasLtMatmulHeuristicResult_t> algoArr;

    if (tuneLoopCount)
    {
      /* HIPBLASLT may return hundreds of algos for some configs
       * Limit amount by default. User may override with env
       */
      static const int defaultAlgoCount = 16;
      algoTuneCount = getIntEnv("TE_HIPBLASLT_TUNING_ALGO_COUNT", defaultAlgoCount, 1);
    }
    algoTuneCount += firstAlgo;
    algoArr.resize(algoTuneCount);

    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceCreate(&preference));
    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceSetAttribute(
                            preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &workspaceSize, sizeof(workspaceSize)));

    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulAlgoGetHeuristic(handle, operationDesc, Adesc, Bdesc, Cdesc,
                                                    Ddesc, preference, algoTuneCount, algoArr.data(),
                                                    &algoTuneCount));
    algoArr.resize(algoTuneCount);

    NVTE_CHECK_HIPBLASLT(hipblasLtMatmulPreferenceDestroy(preference));

    //No suitable entry in autotune cache or could not find matched algo in hipBLASLt results
    if (!cached_algo.algo.has_value())
    {

      int bestAlgo = -1;
      if (tuneLoopCount > 0)
      {
        if (logTuning)
          std::cout << "[INFO] Perform hipBLASLt algo selection on GPU" << device_id
                    << " in range [" << firstAlgo << "-" << (algoTuneCount - 1) << "] with "
                    << tuneLoopCount << " loops " << std::endl;

        NVTE_CHECK_CUDA(hipStreamSynchronize(stream));
        hipStream_t &profilingStream = stream; // Reuse the stream for profiling
        using tuning_clock = std::chrono::steady_clock;
        tuning_clock::now(); //the first call takes little longer so do it outside the loop
        tuning_clock::duration bestTime = tuning_clock::duration::max();

        for (int algo=firstAlgo; algo<algoTuneCount; algo++)
        {
            if (algoArr[algo].state != HIPBLAS_STATUS_SUCCESS)
            {
              continue;
            }
            // Warm-up call
            NVTE_CHECK_HIPBLASLT(hipblasLtMatmul(handle,
                                            operationDesc,
                                            alpha_ptr,                                /* alpha */
                                            param.A,                                      /* A */
                                            Adesc,
                                            param.B,                                      /* B */
                                            Bdesc,
                                            beta_ptr,                                 /* beta */
                                            C,                                      /* C */
                                            Cdesc,
                                            D,                                      /* D */
                                            Ddesc,
                                            &algoArr[algo].algo,                    /* algo */
                                            workspace,                              /* workspace */
                                            workspaceSize,
                                            profilingStream));                       /* stream */
          NVTE_CHECK_CUDA(hipStreamSynchronize(profilingStream));

          //Profiling loop
          tuning_clock::time_point startTime = tuning_clock::now();
          for (int loop=0; loop<tuneLoopCount; loop++)
          {
            NVTE_CHECK_HIPBLASLT(hipblasLtMatmul(handle,
                                            operationDesc,
                                            alpha_ptr,                                /* alpha */
                                            param.A,                                      /* A */
                                            Adesc,
                                            param.B,                                      /* B */
                                            Bdesc,
                                            beta_ptr,                                 /* beta */
                                            C,                                      /* C */
                                            Cdesc,
                                            D,                                      /* D */
                                            Ddesc,
                                            &algoArr[algo].algo,                    /* algo */
                                            workspace,                              /* workspace */
                                            workspaceSize,
                                            profilingStream));                       /* stream */
          }
          NVTE_CHECK_CUDA(hipStreamSynchronize(profilingStream));
          tuning_clock::duration algoTime = tuning_clock::now() - startTime; 
          if (algoTime < bestTime)
          {
            bestAlgo = algo;
            bestTime = algoTime;
          }
        }

        if (bestAlgo >= 0)
        {
          if (logTuning)
            std::cout << "[INFO] Select hipBLASLt algo " << bestAlgo << " with time "
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(bestTime).count() / tuneLoopCount
                      << " ns" << std::endl;
        }
      }
      else if (firstAlgo < algoTuneCount)
      {
        bestAlgo = firstAlgo;
      }

      if (bestAlgo < 0) {
        NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Ddesc));
        NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Bdesc));
        NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Adesc));
        NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescDestroy(operationDesc));
        throw std::runtime_error("Unable to find any suitable algorithms");
      }
      cached_algo.algo = algoArr[bestAlgo].algo;
      cached_algo.index = bestAlgo;
      cached_algo.algoId = cached_algo.getAlgoId(algoArr[bestAlgo].algo);
      cached_algo.ws_size_min = algoArr[bestAlgo].workspaceSize;
      cached_algo.ws_size_max = workspaceSize;

      algoCache.store(gemm_cfg, cached_algo);
    }

    if (logTuning) {
      std::cout << "[INFO] Use hipBLASLt algo [" << cached_algo.index << "] " << cached_algo.algoId << std::endl;
    }
  }

  // D = alpha * (A * B) + beta * C
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmul(handle,
                                   operationDesc,
                                   alpha_ptr,                              /* alpha */
                                   param.A,                                      /* A */
                                   Adesc,
                                   param.B,                                      /* B */
                                   Bdesc,
                                   beta_ptr,                               /* beta */
                                   C,                                      /* C */
                                   Cdesc,
                                   D,                                      /* D */
                                   Ddesc,
                                   &cached_algo.algo.value(),              /* algo */
                                   workspace,                              /* workspace */
                                   workspaceSize,
                                   stream));                               /* stream */

  // Update FP8 scale-inv in output tensor
  // Note: This is a WAR for the case when we have fp8 output but D->scale_inv is not allocated.
  // TODO: Changing gemm interface so that D->scale_inv is allocated and the scale_inv can be
  // calculated here.
  if (is_fp8_dtype(outputD->data.dtype) && outputD->scale_inv.dptr) {
    update_tensor_scale_inv(outputD, stream);
  }

  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Ddesc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Bdesc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatrixLayoutDestroy(Adesc));
  NVTE_CHECK_HIPBLASLT(hipblasLtMatmulDescDestroy(operationDesc));
}


typedef unsigned long long ServiceStreamKey;

ServiceStreamKey make_service_stream_key(const int device_id, const int cu_count) {
  return (static_cast<ServiceStreamKey>(device_id) << 32) | static_cast<ServiceStreamKey>(cu_count);
}

std::pair<int, int> parse_service_stream_key(const ServiceStreamKey &key) {
  int device_id = static_cast<int>(key >> 32);
  int cu_count = static_cast<int>(key & 0xFFFFFFFF);
  return std::make_pair(device_id, cu_count);
}

static ObjPool<hipStream_t, ServiceStreamKey> service_stream_pool;

thread_local static ObjCache<hipStream_t, ServiceStreamKey> service_stream_cache(
  [](const ObjCache<hipStream_t, ServiceStreamKey>::Data &d) { service_stream_pool.store(d); }
);

struct ServiceStreamCtl {
  hipStream_t stream;
  hipEvent_t start_event;
  hipEvent_t end_event;
};


bool get_service_stream(int math_sm_count, hipStream_t stream, struct ServiceStreamCtl &ctl)
{
  if (math_sm_count == 0)
    return false; // No service stream needed

  int device_id;
  int device_cu_count = 0;
  NVTE_CHECK_CUDA(hipGetDevice(&device_id));
  NVTE_CHECK_CUDA(hipDeviceGetAttribute(&device_cu_count, hipDeviceAttributeMultiprocessorCount, device_id));
  if (math_sm_count < 0 || math_sm_count > device_cu_count)
  {
    std::cerr << "[WARNING] Invalid math_sm_count: " << math_sm_count << std::endl;
    return false; // Invalid math_sm_count
  }
  else if (math_sm_count == device_cu_count)
  {
    return false; // math_sm_count == device_cu_count is equivalent to math_sm_count == 0
  }

  // Check if stream is capturing
  hipStreamCaptureStatus captureStatus;
  NVTE_CHECK_CUDA(hipStreamIsCapturing(stream, &captureStatus));
  if (captureStatus != hipStreamCaptureStatusNone)
  {
    std::cerr << "[WARNING] Cannot use math_sm_count with captured stream" << std::endl;
    return false; // Cannot use service stream with captured stream
  }

  ServiceStreamKey key = make_service_stream_key(device_id, math_sm_count);
  CacheEntry<hipStream_t> streamEntry = service_stream_cache.get(key, stream);
  if (!streamEntry.isValid()) {
    /* There is no entry in the cache, try the following:
      * 1. Try to acquire any available stream form the cache.
      * 2. If not available, try to acquire any available stream form the pool.
      * 3. If still not available, create a new stream and event. */
    bool b_log = false;
    if (const char* env_p = std::getenv("NVTE_LOG_MATH_SM_COUNT") ) {
      b_log = (env_p != nullptr) && (std::string(env_p) == "1");
    }
    streamEntry = service_stream_cache.acquire(key, stream);
    if (!streamEntry.isValid()) {
      streamEntry = service_stream_pool.acquire(key, stream);
    }
    if (!streamEntry.isValid())
    {
      const uint32_t maskSize = (math_sm_count + 31) / 32;
      std::vector<uint32_t> mask(maskSize, (uint32_t)-1);
      if (math_sm_count % 32 != 0)
      {
        mask[maskSize-1] = (1UL << (math_sm_count % 32)) - 1;
      }
      NVTE_CHECK_CUDA(hipExtStreamCreateWithCUMask(&streamEntry.value, maskSize, mask.data()));
      NVTE_CHECK_CUDA(hipEventCreateWithFlags(&streamEntry.event, hipEventDisableTiming));
      if (b_log)
      {
        std::cout << "[DEBUG] Created service stream for device " << device_id
                  << " with " << math_sm_count << " CUs" << std::endl;
      }
    }
    else if (b_log)
    {
      std::cout << "[DEBUG] Reusing service stream for device " << device_id
                << " with " << math_sm_count << " CUs" << std::endl;
    }
    service_stream_cache.set(key, stream, streamEntry);
  }

  ctl.stream = streamEntry.value;
  ctl.end_event = streamEntry.event;
  NVTE_CHECK_CUDA(hipEventCreateWithFlags(&ctl.start_event, hipEventDisableTiming));
  NVTE_CHECK_CUDA(hipEventRecord(ctl.start_event, stream));
  NVTE_CHECK_CUDA(hipStreamWaitEvent(ctl.stream, ctl.start_event, 0));
  return true; 
}

void release_service_stream(hipStream_t stream, struct ServiceStreamCtl &ctl)
{
    NVTE_CHECK_CUDA(hipEventRecord(ctl.end_event, ctl.stream));
    NVTE_CHECK_CUDA(hipStreamWaitEvent(stream, ctl.end_event, 0));
    //TODO: when event are really destroyed (documentation says on device synchronize) and how much overhead is to create them
    //May need to store event in eventPool and reuse them after thy are recorded
    NVTE_CHECK_CUDA(hipEventDestroy(ctl.start_event));
}

// On gfx1250, hipBLASLt MXFP8 kernels only support TN layout. This function handles
// NN (DGRAD) and NT (WGRAD) by physically transposing the MXFP8 data+scales into a
// rowwise layout suitable for a TN call. We always need columnwise data for the
// non-transposed operands; having rowwise data as well doesn't help because MXFP8
// rowwise/columnwise scales cover different dimensions and are not interchangeable.
bool try_mxfp8_non_tn_transpose_to_tn(const Tensor *inputA, const Tensor *inputB, Tensor *outputD,
                                      const Tensor *inputBias, Tensor *outputPreGelu,
                                      cublasOperation_t transa, cublasOperation_t transb,
                                      bool grad, void *workspace, size_t workspaceSize,
                                      float alpha, float beta, bool use_split_accumulator,
                                      int math_sm_count, hipStream_t stream,
                                      hipblasLtHandle_t handle, int m, int n, int k) {
  if (inputA->scaling_mode != NVTE_MXFP8_1D_SCALING ||
      inputB->scaling_mode != NVTE_MXFP8_1D_SCALING) {
    return false;
  }

  if (cuda::sm_arch() != 125) {
    return false;
  }

  if (!((transa == CUBLAS_OP_N && transb == CUBLAS_OP_N) ||
        (transa == CUBLAS_OP_N && transb == CUBLAS_OP_T))) {
    return false;
  }
  if (beta != 0.0f || inputBias->data.dptr != nullptr || outputPreGelu->data.dptr != nullptr) {
    return false;
  }

  std::vector<void*> temp_buffers;
  bool launched = false;
  try {
    const Tensor A_tn = make_mxfp8_rowwise_from_columnwise(*inputA, temp_buffers, stream);
    Tensor B_tn;
    const Tensor *A_for_gemm = &A_tn;
    const Tensor *B_for_gemm = nullptr;
    Tensor D_tn;
    Tensor *D_for_gemm = outputD;
    int tn_m = m;
    int tn_n = n;
    int tn_ldd = m;

    if (transb == CUBLAS_OP_T) {
      B_tn = make_mxfp8_rowwise_from_columnwise(*inputB, temp_buffers, stream);
      A_for_gemm = &B_tn;
      B_for_gemm = &A_tn;

      const size_t d_bytes = static_cast<size_t>(m) * n * typeToSize(outputD->data.dtype);
      void* d_tn_ptr = allocate_async_temp(temp_buffers, d_bytes, stream);
      D_tn.clear();
      D_tn.data = SimpleTensor(d_tn_ptr, std::vector<size_t>{static_cast<size_t>(m),
                                                            static_cast<size_t>(n)},
                               outputD->data.dtype);
      D_for_gemm = &D_tn;
      tn_m = n;
      tn_n = m;
      tn_ldd = n;
    } else {
      B_for_gemm = inputB;
    }

    Tensor empty_bias;
    Tensor empty_pre_gelu;
    hipblaslt_gemm(A_for_gemm, B_for_gemm, D_for_gemm, &empty_bias, &empty_pre_gelu, tn_m, tn_n, k,
                   k, k, tn_ldd, CUBLAS_OP_T, CUBLAS_OP_N, grad, workspace, workspaceSize, alpha,
                   0.0f, use_split_accumulator, math_sm_count, stream, handle);

    if (transb == CUBLAS_OP_T) {
      launch_transpose(D_tn.data.dptr, outputD->data.dptr,
                       static_cast<size_t>(m), static_cast<size_t>(n),
                       outputD->data.dtype, stream);
    }
    launched = true;
  } catch (...) {
    free_async_temps(temp_buffers, stream);
    throw;
  }
  free_async_temps(temp_buffers, stream);
  return launched;
}

bool log_gemm_config() {
  const char *env_p = std::getenv("NVTE_LOG_GEMM_CONFIG");
  return env_p != nullptr && strcmp(env_p, "1") == 0;
}

#ifdef USE_HIPKITTENS_GEMM
void warn_legacy_hipblaslt_env() {
  NVTE_WARN("NVTE_ROCM_USE_HIPBLASLT_MXFP8 is deprecated and will be removed in a future "
            "release. Please migrate to NVTE_ROCM_USE_HIPBLASLT, which applies to dense BF16, "
            "FP16 and MXFP8 GEMMs.");
}

bool use_hipblaslt() {
  const char *legacy = std::getenv("NVTE_ROCM_USE_HIPBLASLT_MXFP8");
  if (legacy != nullptr) {
    static std::once_flag warned;
    std::call_once(warned, warn_legacy_hipblaslt_env);
  }
  return getenv<bool>("NVTE_ROCM_USE_HIPBLASLT", false) ||
         (legacy != nullptr && strcmp(legacy, "1") == 0);
}
#endif

// Where a dense GEMM runs. Both backends are described here so that the choice, the fallback
// and the error for a GEMM that neither can run are decided in one place.
struct GemmRoute {
  bool is_16bit = false;                        // BF16 x BF16 or FP16 x FP16, tensor scaling
  bool is_mxfp8 = false;
  bool try_kittens = false;                     // run on HipKittens if it accepts the GEMM
  const char *kittens_skipped = nullptr;        // why HipKittens is not tried
  const char *hipblaslt_unsupported = nullptr;  // why hipBLASLt cannot run the GEMM
};

GemmRoute route_gemm(const Tensor *inputA, cublasOperation_t transa, const Tensor *inputB,
                     cublasOperation_t transb, const Tensor *inputBias, const Tensor *outputPreGelu,
                     bool grad, float beta) {
  GemmRoute route;
  const bool gfx1250   = cuda::sm_arch() == 125;
  const DType a_dtype  = inputA->data.dtype;
  const bool tn_layout = transa == CUBLAS_OP_T && transb != CUBLAS_OP_T;
  const bool nn_layout = transa != CUBLAS_OP_T && transb != CUBLAS_OP_T;
  const bool has_bias  = inputBias->data.dptr != nullptr;
  const bool has_gelu  = outputPreGelu->data.dptr != nullptr;
  route.is_16bit = is_tensor_scaling(inputA->scaling_mode) && is_tensor_scaling(inputB->scaling_mode) &&
                   (a_dtype == DType::kBFloat16 || a_dtype == DType::kFloat16) &&
                   inputB->data.dtype == a_dtype;
  route.is_mxfp8 = inputA->scaling_mode == NVTE_MXFP8_1D_SCALING ||
                   inputB->scaling_mode == NVTE_MXFP8_1D_SCALING;

  if (route.is_mxfp8 && has_bias) {
    route.hipblaslt_unsupported = "MXFP8 GEMMs with bias";
  } else if (gfx1250 && route.is_mxfp8 && beta != 0.0f && !tn_layout) {
    route.hipblaslt_unsupported = "MXFP8 NN/NT GEMMs that accumulate into the output on gfx1250";
  } else if (gfx1250 && route.is_16bit && has_gelu && ((!grad && tn_layout) || (grad && nn_layout))) {
    route.hipblaslt_unsupported = "BF16/FP16 GEMMs with a GELU epilogue on gfx1250";
  }

#ifdef USE_HIPKITTENS_GEMM
  const bool available = route.is_16bit ? kittens_bf16_supported()
                                        : route.is_mxfp8 && kittens_mxfp8_supported();
  // On gfx1250 a GEMM that hipBLASLt cannot run uses HipKittens even if hipBLASLt is requested.
  const bool required  = gfx1250 && route.hipblaslt_unsupported != nullptr;
  if (!available) {
    route.kittens_skipped = "HipKittens has no kernel for these operand types on this GPU";
  } else if (!required && use_hipblaslt()) {
    route.kittens_skipped = "hipBLASLt is requested with NVTE_ROCM_USE_HIPBLASLT";
  } else {
    route.try_kittens = true;
  }
#else
  route.kittens_skipped = "TE was built without USE_HIPKITTENS_GEMM";
#endif
  return route;
}

#ifdef USE_HIPKITTENS_GEMM
bool kittens_gemm(const GemmRoute &route, const Tensor *inputA, cublasOperation_t transa,
                  const Tensor *inputB, cublasOperation_t transb, Tensor *outputD,
                  const Tensor *inputBias, Tensor *outputPreGelu, int m, int n, int k, bool grad,
                  float alpha, float beta, void *workspace, size_t workspaceSize, int cu_count,
                  hipStream_t stream, KittensGemmInfo *info) {
  const GemmParam p = CanonicalizeGemmInput(*inputA, transa, *inputB, transb, m, n, k);
  if (route.is_16bit) {
    return kittens_bf16_gemm(p.A, p.B, outputD->data.dptr, m, n, k, transa == CUBLAS_OP_T,
                             transb == CUBLAS_OP_T, static_cast<int>(p.Atype),
                             static_cast<int>(p.Btype), inputBias->data.dptr,
                             static_cast<int>(inputBias->data.dtype), outputPreGelu->data.dptr,
                             static_cast<int>(outputD->data.dtype),
                             static_cast<int>(outputPreGelu->data.dtype), grad, alpha, beta, cu_count,
                             workspace, workspaceSize, stream, info);
  }
  return kittens_mxfp8_gemm(p.A, p.B, outputD->data.dptr, p.A_scale_inv, p.B_scale_inv, m, n, k,
                            transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                            static_cast<int>(p.Atype), static_cast<int>(p.Btype),
                            inputBias->data.dptr, static_cast<int>(inputBias->data.dtype),
                            outputPreGelu->data.dptr, static_cast<int>(outputD->data.dtype),
                            static_cast<int>(outputPreGelu->data.dtype), grad, alpha, beta, cu_count,
                            workspace, workspaceSize, stream, info);
}
#endif

std::string describe_gemm(const Tensor *inputA, cublasOperation_t transa, const Tensor *inputB,
                          cublasOperation_t transb, const Tensor *outputD, const Tensor *inputBias,
                          const Tensor *outputPreGelu, int m, int n, int k, bool grad, float alpha,
                          float beta) {
  std::ostringstream os;
  os << "m=" << m << " n=" << n << " k=" << k << " layout=" << (transa == CUBLAS_OP_T ? "T" : "N")
     << (transb == CUBLAS_OP_T ? "T" : "N") << " A=" << to_string(inputA->dtype())
     << " B=" << to_string(inputB->dtype()) << " D=" << to_string(outputD->data.dtype)
     << " scaling=" << to_string(inputA->scaling_mode) << " bias="
     << (inputBias->data.dptr != nullptr ? to_string(inputBias->data.dtype) : "none")
     << " pre_gelu="
     << (outputPreGelu->data.dptr != nullptr ? to_string(outputPreGelu->data.dtype) : "none")
     << " grad=" << grad << " alpha=" << alpha << " beta=" << beta;
  return os.str();
}

} // namespace


// FP8 block scaling on ROCm: K must be a whole number of 128-element blocks (callers pad), and the
// A/B data the GEMM reads must be 128-byte aligned.
void check_blockwise_fp8_gemm(const Tensor *inputA, const Tensor *inputB, bool transa, bool transb,
                              size_t k) {
  NVTE_CHECK(k % 128 == 0,
             "GEMM K dimension must be multiple of 128 for blockwise FP8 scaling (got K=", k, ")");
  const uintptr_t a_offset =
      reinterpret_cast<uintptr_t>(transa ? inputA->data.dptr : inputA->columnwise_data.dptr) % 128;
  const uintptr_t b_offset =
      reinterpret_cast<uintptr_t>(transb ? inputB->columnwise_data.dptr : inputB->data.dptr) % 128;
  NVTE_CHECK(a_offset == 0 && b_offset == 0,
             "Blockwise FP8 GEMM requires 128-byte aligned A and B data (got A offset ", a_offset,
             ", B offset ", b_offset, " bytes)");
}

#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wmissing-declarations"

void cublas_gemm(const Tensor *inputA, const Tensor *inputB, Tensor *outputD,
                 const Tensor *inputBias, Tensor *outputPreGelu, cublasOperation_t transa,
                 cublasOperation_t transb, bool grad, void *workspace, size_t workspaceSize,
                 const void* alpha_ptr, const void* beta_ptr, bool alpha_beta_on_device,
                 bool use_split_accumulator, int math_sm_count,
                 [[maybe_unused]] int m_split, [[maybe_unused]] int n_split,
                 [[maybe_unused]] bool gemm_producer, [[maybe_unused]] const Tensor *inputCounter,
                 hipStream_t stream, int compute_stream_offset)
{
  NVTE_CHECK(!alpha_beta_on_device, "Device-side alpha/beta is not supported by hipBLASLt.");
  // As with cuBLASLt, a non-FP8/FP4 GEMM reads the bias in the output dtype; a narrower bias
  // buffer would be reinterpreted and read out of bounds.
  if (inputBias->data.dptr != nullptr) {
    const bool low_precision = is_fp8_dtype(inputA->dtype()) || is_fp8_dtype(inputB->dtype()) ||
                               is_fp4_dtype(inputA->dtype()) || is_fp4_dtype(inputB->dtype());
    if (!low_precision) {
      NVTE_CHECK(inputBias->data.dtype == outputD->data.dtype,
                 "Non-FP8/FP4 GEMM bias dtype must match output dtype. Got bias=",
                 to_string(inputBias->data.dtype), " D=", to_string(outputD->data.dtype),
                 ". Cast bias to the output dtype before calling.");
    }
  }
  // Tensor dims in row-major order
  const int A0 = inputA->flat_first_dim();
  const int A1 = inputA->flat_last_dim();
  const int B0 = inputB->flat_first_dim();
  const int B1 = inputB->flat_last_dim();

  const bool is_transa = transa == CUBLAS_OP_T;
  const bool is_transb = transb == CUBLAS_OP_T;

  // GEMM dims in column-major order
  const int m = is_transa ? A0 : A1;
  const int n = is_transb ? B1 : B0;
  const int k = is_transa ? A1 : A0;
  NVTE_CHECK((is_transb ? B0 : B1) == k,
             "GEMM inputs have incompatible dimensions (A is ", A0, "x", A1, ", B is ", B0, "x", B1,
             ")");
  // Check that K is compatible with the MXFP8 scale layout, and M/N are multiples of 16
  if (inputA->scaling_mode == NVTE_MXFP8_1D_SCALING || inputB->scaling_mode == NVTE_MXFP8_1D_SCALING) {
    const bool is_gfx1250 = cuda::sm_arch() == 125;
    // TODO: Also use 32 for gfx950 once hipBLASLt (and TE) support MXFP8 GEMM with
    // swizzled scales on that architecture.
    const int required_k_multiple = is_gfx1250 ? 32 : 128;
    NVTE_CHECK((k % required_k_multiple) == 0,
               "GEMM K dimension must be multiple of ", required_k_multiple,
               " for MXFP8 scaling (got K=", k, ")");
    NVTE_CHECK((m % 16) == 0, "GEMM M dimension must be multiple of 16 for MXFP8 scaling (got M=", m, ")");
    NVTE_CHECK((n % 16) == 0, "GEMM N dimension must be multiple of 16 for MXFP8 scaling (got N=", n, ")");
    NVTE_CHECK(!is_gfx1250 || (inputA->with_gemm_swizzled_scales && inputB->with_gemm_swizzled_scales),
               "MXFP8 GEMM on gfx1250 requires GEMM-swizzled scales on both operands.");
  }
  // MXFP4 GEMM capability gate. hipBLASLt shipped the MXFP4 kernels in >=1.3.
  if (inputA->scaling_mode == NVTE_MXFP4_1D_SCALING ||
      inputB->scaling_mode == NVTE_MXFP4_1D_SCALING) {
#if (HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3)
    NVTE_CHECK(cuda::sm_arch() == 95, "MXFP4 GEMM is only supported on gfx950");
    NVTE_CHECK(!(is_transa ? inputA->mxfp4_shuffle_rowwise_data
                           : inputA->mxfp4_shuffle_columnwise_data),
               "hipBLASLt MXFP4 GEMM requires plain (un-shuffled) A data");
    NVTE_CHECK(!(is_transb ? inputB->mxfp4_shuffle_columnwise_data
                           : inputB->mxfp4_shuffle_rowwise_data),
               "hipBLASLt MXFP4 GEMM requires plain (un-shuffled) B data");
    NVTE_CHECK(inputA->with_gemm_swizzled_scales == inputB->with_gemm_swizzled_scales,
               "Inputs A and B to MXFP4 GEMM need to have the same scale layout "
               "(both plain or both pre-swizzled)!");
    NVTE_CHECK((k % 256) == 0,
               "hipBLASLt MXFP4 GEMM requires K to be a multiple of 256 (got K=", k, ")");
    NVTE_CHECK((m % 32) == 0, "hipBLASLt MXFP4 GEMM requires M to be a multiple of 32 (got M=", m, ")");
    NVTE_CHECK((n % 32) == 0, "hipBLASLt MXFP4 GEMM requires N to be a multiple of 32 (got N=", n, ")");
    NVTE_CHECK(outputD->data.dtype == DType::kBFloat16 || outputD->data.dtype == DType::kFloat32,
               "hipBLASLt MXFP4 GEMM supports only BF16 or FP32 output");
    NVTE_CHECK(inputBias->data.dptr == nullptr,
               "hipBLASLt MXFP4 GEMM does not support fused bias");
    NVTE_CHECK(outputPreGelu->data.dptr == nullptr,
               "hipBLASLt MXFP4 GEMM does not support fused GELU");
    NVTE_CHECK(*reinterpret_cast<const float *>(beta_ptr) == 0.0f,
               "hipBLASLt MXFP4 GEMM does not support accumulate (beta != 0)");
#else
    NVTE_ERROR("MXFP4 GEMM requires hipBLASLt >= 1.3");
#endif
  }
#ifdef USE_HIPKITTENS_GEMM
  if (is_fp8_block_scaling(inputA->scaling_mode) || is_fp8_block_scaling(inputB->scaling_mode)) {
    check_blockwise_fp8_gemm(inputA, inputB, is_transa, is_transb, k);
  }
#endif

  const int lda = is_transa ? k : m;
  const int ldb = is_transb ? n : k;
  const int ldd = m;

  float alpha = *reinterpret_cast<const float *>(alpha_ptr);  // Assumed to be on CPU
  float beta = *reinterpret_cast<const float *>(beta_ptr);  // Assumed to be on CPU

  ServiceStreamCtl ss_ctl;
  bool use_service_stream =
      (math_sm_count != 0) ? get_service_stream(math_sm_count, stream, ss_ctl) : false;
  hipStream_t gemm_stream = use_service_stream ? ss_ctl.stream : stream;

  int num_streams = nvte_get_num_compute_streams();
  NVTE_CHECK(compute_stream_offset >= -1 && compute_stream_offset < num_streams);

  hipblasLtHandle_t handle = nullptr;
  if (compute_stream_offset != -1) {
    // Init hipblaslt handles (once, globally)
    static std::once_flag init_flag;
    static std::vector<hipblasLtHandle_t> hipblaslt_handles(num_streams);
    std::call_once(init_flag, init_hipblaslt_handles, hipblaslt_handles.data());

    handle = hipblaslt_handles[compute_stream_offset];
  }

#ifdef USE_HIPKITTENS_GEMM
  {
    const bool inputA_blockwise = is_fp8_block_scaling(inputA->scaling_mode);
    const bool inputB_blockwise = is_fp8_block_scaling(inputB->scaling_mode);
    if (inputA_blockwise && inputB_blockwise) {
      const bool has_bias        = (inputBias->data.dptr != nullptr);
      const bool has_gelu        = (outputPreGelu->data.dptr != nullptr);

      NVTE_CHECK(outputD->data.dtype == DType::kBFloat16 ||
                 outputD->data.dtype == DType::kFloat32  ||
                 outputD->data.dtype == DType::kFloat16,
                 "Blockwise FP8 GEMM only supports bfloat16/float32/float16 output");
      NVTE_CHECK(inputB->scaling_mode == NVTE_BLOCK_SCALING_1D,
                 "Only 1D by 1D and 1D by 2D block scaling GEMM is supported");
      NVTE_CHECK(!(is_transa && is_transb),
                 "Blockwise FP8 GEMM does not support TT layout");
      NVTE_CHECK(!has_gelu || grad,
                 "Blockwise FP8 GEMM only supports DGELU grad epilogue");
      NVTE_CHECK(!(has_bias && grad),
                 "Blockwise FP8 GEMM does not support bias with grad");
      NVTE_CHECK(!has_gelu || outputD->data.dtype == DType::kBFloat16,
                 "Blockwise FP8 GEMM DGELU epilogue only supports bfloat16 output");
      NVTE_CHECK(use_split_accumulator,
                 "Blockwise FP8 GEMM requires split accumulator");
      NVTE_CHECK((m % 16) == 0,
                 "GEMM M dimension must be multiple of 16 for blockwise FP8 scaling (got M=", m, ")");

      const bool has_accum       = (beta != 0.0f);
      const void *bias           = has_bias  ? inputBias->data.dptr     : nullptr;
      const int   bias_dtype     = static_cast<int>(inputBias->data.dtype);
      const void *gelu_aux       = has_gelu  ? outputPreGelu->data.dptr : nullptr;
      const int   gelu_aux_dtype = static_cast<int>(outputPreGelu->data.dtype);
      const void *c_in           = has_accum ? outputD->data.dptr       : nullptr;
      hipStream_t s = use_service_stream ? ss_ctl.stream : stream;

      // Canonical A/B/M/N (no swap); each arch impl absorbs its own swap.
      GemmParam p = CanonicalizeGemmInput(*inputA, transa, *inputB, transb, m, n, k);
      NVTE_CHECK(p.A != nullptr && p.A_scale_inv != nullptr &&
                 p.B != nullptr && p.B_scale_inv != nullptr,
                 "Blockwise FP8 GEMM: missing rowwise or columnwise data/scale pointer.");
      kittens_blockwise_fp8_gemm(
          p.A, p.B, outputD->data.dptr,
          p.A_scale_inv, p.B_scale_inv,
          m, n, k,
          static_cast<int>(p.Atype), static_cast<int>(p.Btype),
          p.A_scaling_mode, p.B_scaling_mode,
          static_cast<int>(outputD->data.dtype),
          bias, bias_dtype, gelu_aux, gelu_aux_dtype, c_in, beta,
          workspace, workspaceSize, s);

      if (use_service_stream)
      {
        release_service_stream(stream, ss_ctl);
      }
      return;
    }
  }
#else
  NVTE_CHECK(!(is_fp8_block_scaling(inputA->scaling_mode) &&
               is_fp8_block_scaling(inputB->scaling_mode)),
             "Blockwise FP8 GEMM requires the HipKittens GEMM backend "
             "(build with USE_HIPKITTENS_GEMM).");
#endif
  const GemmRoute route = route_gemm(inputA, transa, inputB, transb, inputBias, outputPreGelu, grad, beta);
  bool kittens_done   = false;
  std::string decline = route.kittens_skipped != nullptr ? route.kittens_skipped : "";
  std::string plan;
#ifdef USE_HIPKITTENS_GEMM
  if (route.try_kittens) {
    const int cu_count = use_service_stream ? math_sm_count : cuda::sm_count();
    KittensGemmInfo info;
    kittens_done = kittens_gemm(route, inputA, transa, inputB, transb, outputD, inputBias, outputPreGelu,
                                m, n, k, grad, alpha, beta, workspace, workspaceSize, cu_count,
                                gemm_stream, &info);
    if (kittens_done) {
      plan = " tile=" + std::to_string(info.tile_m) + "x" + std::to_string(info.tile_n) +
             " splits=" + std::to_string(info.splits) + " persistent=" + std::to_string(info.persistent) +
             " multicast=" + std::to_string(info.multicast);
    } else {
      decline = std::string("HipKittens declined: ") + (info.decline != nullptr ? info.decline : "no reason given");
    }
  }
#endif
  if (!kittens_done && route.hipblaslt_unsupported != nullptr) {
    NVTE_ERROR("No GEMM backend can run this GEMM (",
               describe_gemm(inputA, transa, inputB, transb, outputD, inputBias, outputPreGelu, m, n, k,
                             grad, alpha, beta),
               "). hipBLASLt does not support ", route.hipblaslt_unsupported, ". ", decline, ".");
  }
  if (log_gemm_config()) {
    std::cout << "[GEMM] backend=" << (kittens_done ? "hipkittens" : "hipblaslt") << " "
              << describe_gemm(inputA, transa, inputB, transb, outputD, inputBias, outputPreGelu, m, n,
                               k, grad, alpha, beta)
              << (kittens_done ? plan : " (" + decline + ")") << std::endl;
  }

  if (!kittens_done) {
    // FIXME(https://amd-hub.atlassian.net/browse/ROCM-26110): Remove this workaround once hipBLASLt supports NN/NT
    // layouts for MXFP8 on gfx1250.
    bool handled = try_mxfp8_non_tn_transpose_to_tn(inputA, inputB, outputD, inputBias,
                                                    outputPreGelu, transa, transb, grad,
                                                    workspace, workspaceSize, alpha, beta,
                                                    use_split_accumulator, math_sm_count,
                                                    gemm_stream, handle, m, n, k);
    if (!handled) {
      hipblaslt_gemm(inputA, inputB, outputD, inputBias, outputPreGelu, m, n, k, lda, ldb, ldd, transa,
                     transb, grad, workspace, workspaceSize, alpha, beta, use_split_accumulator,
                     math_sm_count, gemm_stream, handle);
    }
  }

  if (use_service_stream) {
    release_service_stream(stream, ss_ctl);
  }
}

#pragma GCC diagnostic pop

#ifdef USE_HIPKITTENS_GEMM
static bool kittens_env_set(const char *name) {
    const char *v = std::getenv(name);
    return v && v[0] == '1';
}

static bool kittens_grouped_mxfp8_enabled() {
    static bool enabled = [] {
        if (!kittens_mxfp8_supported() || cuda::sm_arch() != 95) {
            return false;
        }
        bool use    = kittens_env_set("NVTE_USE_CUTLASS_GROUPED_GEMM");
        bool use_hk = kittens_env_set("NVTE_USE_HIPKITTENS_GROUPED_GEMM");
        bool use_ck = kittens_env_set("NVTE_USE_CK_GROUPED_GEMM");
        if (use_hk && use_ck) {
            fprintf(stderr, "[HK-grouped] both NVTE_USE_HIPKITTENS_GROUPED_GEMM and "
                    "NVTE_USE_CK_GROUPED_GEMM set; defaulting to HipKittens\n");
        }
        return use_hk || (use && !use_ck);
    }();
    return enabled;
}

static bool kittens_grouped_warn_fallback() {
    static bool warn = kittens_env_set("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK");
    return warn;
}

// gfx1250 runs grouped GEMMs on HipKittens unless NVTE_USE_HIPKITTENS_GROUPED_GEMM=0 or CK is selected
// with NVTE_USE_CK_GROUPED_GEMM=1. The flags are read per call since tests toggle them.
static bool kittens_grouped_default() {
    if (cuda::sm_arch() != 125) {
        return false;
    }
    const char *hk = std::getenv("NVTE_USE_HIPKITTENS_GROUPED_GEMM");
    return hk != nullptr ? hk[0] == '1' : !kittens_env_set("NVTE_USE_CK_GROUPED_GEMM");
}

static int kittens_grouped_cu_count(int math_sm_count) {
    return (math_sm_count > 0 && math_sm_count < cuda::sm_count()) ? math_sm_count : cuda::sm_count();
}

static bool grouped_mxfp8_gemm(const NVTETensor *A, const NVTETensor *B, NVTETensor *D,
    int num_gemms, bool transa, bool transb, NVTETensor *workspace,
    bool accumulate, cudaStream_t stream, int cu_count, KittensGemmInfo *info) {
    if (accumulate || num_gemms <= 1) return false;

    const bool warn_fallback = kittens_grouped_warn_fallback();
    const bool gfx1250       = cuda::sm_arch() == 125;

    std::vector<const void *> a_ptrs(num_gemms), b_ptrs(num_gemms), c_ptrs(num_gemms);
    std::vector<const void *> sa_ptrs(num_gemms), sb_ptrs(num_gemms);
    std::vector<int> n_arr(num_gemms);

    int ref_m = -1, ref_k = -1;
    int out_dtype = -1, a_dtype = -1, b_dtype = -1;

    for (int i = 0; i < num_gemms; i++) {
        const auto *tA = convertNVTETensorCheck(A[i]);
        const auto *tB = convertNVTETensorCheck(B[i]);
        auto *tD = convertNVTETensorCheck(D[i]);

        const void *a_data  = transa ? tA->data.dptr : tA->columnwise_data.dptr;
        const void *a_scale = transa ? tA->scale_inv.dptr : tA->columnwise_scale_inv.dptr;
        const void *b_data  = transb ? tB->columnwise_data.dptr : tB->data.dptr;
        const void *b_scale = transb ? tB->columnwise_scale_inv.dptr : tB->scale_inv.dptr;

        // gfx1250 skips a group without rows, whose B and D have no data
        const bool empty = gfx1250 && (transb ? tB->columnwise_data : tB->data).numel() == 0;
        if (!a_data || (!b_data && !empty)) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped] null data pointer at expert %d\n", i);
            }
            info->decline = "null data pointer";
            return false;
        }
        if (gfx1250 && !(tA->with_gemm_swizzled_scales && (tB->with_gemm_swizzled_scales || empty))) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped] scales are not GEMM-swizzled at expert %d\n", i);
            }
            info->decline = "MXFP8 scales are not GEMM-swizzled";
            return false;
        }

        const auto &a_shape = transa ? tA->data.shape : tA->columnwise_data.shape;
        const auto &b_shape = transb ? tB->columnwise_data.shape : tB->data.shape;
        int A0 = a_shape[0], A1 = a_shape[1];
        int B0 = b_shape[0], B1 = b_shape[1];
        int m_i = transa ? A0 : A1;
        int n_i = transb ? B1 : B0;
        int k_i = transa ? A1 : A0;

        if (i == 0) {
            ref_m = m_i;
            ref_k = k_i;
            out_dtype = static_cast<int>(tD->data.dtype);
            a_dtype = static_cast<int>(transa ? tA->data.dtype : tA->columnwise_data.dtype);
            b_dtype = static_cast<int>(transb ? tB->columnwise_data.dtype : tB->data.dtype);
        } else {
            if (m_i != ref_m || k_i != ref_k) {
                if (warn_fallback) {
                    fprintf(stderr, "[HK-grouped] M or K varies across experts\n");
                }
                info->decline = "M or K varies across the groups";
                return false;
            }
        }

        a_ptrs[i]  = a_data;
        b_ptrs[i]  = b_data;
        c_ptrs[i]  = tD->data.dptr;
        sa_ptrs[i] = a_scale;
        sb_ptrs[i] = b_scale;
        n_arr[i]   = n_i;
    }

    // On gfx950, activation data (B), activation scales (SB), and output (D) must be contiguous.
    // Weight data and scales are passed per-expert via pointer arrays.
    int scale_K = ref_k / 32;
    size_t n_offset = 0;
    for (int i = 0; i < num_gemms && !gfx1250; i++) {
        size_t b_expect  = n_offset * ref_k;
        size_t c_expect  = n_offset * ref_m * typeToSize(static_cast<DType>(out_dtype));
        size_t sb_expect = n_offset * scale_K;

        size_t b_actual  = (const uint8_t *)b_ptrs[i]  - (const uint8_t *)b_ptrs[0];
        size_t c_actual  = (const uint8_t *)c_ptrs[i]  - (const uint8_t *)c_ptrs[0];
        size_t sb_actual = (const uint8_t *)sb_ptrs[i] - (const uint8_t *)sb_ptrs[0];

        if (b_actual != b_expect || c_actual != c_expect || sb_actual != sb_expect) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped] non-contiguous activation/output at expert %d, "
                        "falling back\n", i);
            }
            return false;
        }
        n_offset += n_arr[i];
    }

    auto *ws = convertNVTETensorCheck(workspace[0]);

    return kittens_grouped_mxfp8_gemm(
        a_ptrs.data(), b_ptrs.data(), (void *const *)c_ptrs.data(),
        sa_ptrs.data(), sb_ptrs.data(),
        ref_m, n_arr.data(), ref_k,
        num_gemms, transa, transb,
        a_dtype, b_dtype, out_dtype,
        ws->data.dptr, ws->data.shape[0], stream, cu_count, info);
}

bool try_kittens_grouped_mxfp8_gemm(const NVTETensor *A, const NVTETensor *B, NVTETensor *D,
    int num_gemms, bool transa, bool transb, NVTETensor *workspace,
    bool accumulate, cudaStream_t stream) {
    KittensGemmInfo info;
    return kittens_grouped_mxfp8_enabled() &&
           grouped_mxfp8_gemm(A, B, D, num_gemms, transa, transb, workspace, accumulate, stream, 0, &info);
}

static bool grouped_mxfp8_wgrad(const NVTETensor *A, const NVTETensor *B, NVTETensor *D,
    int num_gemms, bool transa, bool transb, NVTETensor *workspace,
    bool accumulate, cudaStream_t stream, int cu_count, KittensGemmInfo *info) {
    // NT only
    if (transa || !transb) return false;
    if (num_gemms <= 1) return false;

    const bool warn_fallback = kittens_grouped_warn_fallback();

    std::vector<const void *> a_ptrs(num_gemms), b_ptrs(num_gemms);
    std::vector<void *>       d_ptrs(num_gemms);
    std::vector<const void *> sa_ptrs(num_gemms), sb_ptrs(num_gemms);
    std::vector<int>          m_arr(num_gemms);

    int ref_n = -1, ref_k = -1;
    int out_dtype = -1, a_dtype = -1, b_dtype = -1;

    for (int i = 0; i < num_gemms; i++) {
        const auto *tA = convertNVTETensorCheck(A[i]);
        const auto *tB = convertNVTETensorCheck(B[i]);
        auto       *tD = convertNVTETensorCheck(D[i]);

        const void *a_data  = tA->columnwise_data.dptr;
        const void *a_scale = tA->columnwise_scale_inv.dptr;
        const void *b_data  = tB->columnwise_data.dptr;
        const void *b_scale = tB->columnwise_scale_inv.dptr;

        int A0 = tA->columnwise_data.shape[0], A1 = tA->columnwise_data.shape[1];
        int B0 = tB->columnwise_data.shape[0], B1 = tB->columnwise_data.shape[1];
        int M_i = A0;   // tokens (reduction dim, varies)
        int N_i = A1;   // hidden (uniform)
        int K_i = B1;   // ffn_hidden (uniform)

        if (M_i == 0) {
            a_ptrs[i]  = nullptr;
            b_ptrs[i]  = nullptr;
            d_ptrs[i]  = tD->data.dptr;
            sa_ptrs[i] = nullptr;
            sb_ptrs[i] = nullptr;
            m_arr[i]   = 0;
            continue;
        }

        if (!a_data || !b_data) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-wgrad] null data pointer at expert %d\n", i);
            }
            info->decline = "null data pointer";
            return false;
        }
        if (cuda::sm_arch() == 125 && !(tA->with_gemm_swizzled_scales && tB->with_gemm_swizzled_scales)) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-wgrad] scales are not GEMM-swizzled at expert %d\n", i);
            }
            info->decline = "MXFP8 scales are not GEMM-swizzled";
            return false;
        }

        if (ref_n < 0) {
            ref_n     = N_i;
            ref_k     = K_i;
            out_dtype = static_cast<int>(tD->data.dtype);
            a_dtype   = static_cast<int>(tA->columnwise_data.dtype);
            b_dtype   = static_cast<int>(tB->columnwise_data.dtype);
        } else {
            if (N_i != ref_n || K_i != ref_k) {
                if (warn_fallback) {
                    fprintf(stderr, "[HK-wgrad] N or K varies across experts\n");
                }
                info->decline = "N or K varies across the groups";
                return false;
            }
        }

        a_ptrs[i]  = a_data;
        b_ptrs[i]  = b_data;
        d_ptrs[i]  = tD->data.dptr;
        sa_ptrs[i] = a_scale;
        sb_ptrs[i] = b_scale;
        m_arr[i]   = M_i;
    }

    if (ref_n < 0) return false;

    auto *ws = convertNVTETensorCheck(workspace[0]);

    return kittens_grouped_mxfp8_wgrad(
        a_ptrs.data(), b_ptrs.data(), d_ptrs.data(),
        sa_ptrs.data(), sb_ptrs.data(),
        ref_n, ref_k, m_arr.data(), num_gemms,
        a_dtype, b_dtype, out_dtype,
        accumulate,
        ws->data.dptr, ws->data.shape[0], stream, cu_count, info);
}

bool try_kittens_grouped_mxfp8_wgrad(const NVTETensor *A, const NVTETensor *B, NVTETensor *D,
    int num_gemms, bool transa, bool transb, NVTETensor *workspace,
    bool accumulate, cudaStream_t stream) {
    KittensGemmInfo info;
    return kittens_grouped_mxfp8_enabled() &&
           grouped_mxfp8_wgrad(A, B, D, num_gemms, transa, transb, workspace, accumulate, stream, 0, &info);
}

// BF16/FP16 grouped GEMM (TN fprop, NN dgrad, NT wgrad)
static bool grouped_f16_gemm(const NVTETensor *A, const NVTETensor *B, NVTETensor *D, const NVTETensor *bias,
    int num_gemms, bool transa, bool transb, bool grad, NVTETensor *workspace,
    bool accumulate, int math_sm_count, cudaStream_t stream, KittensGemmInfo *info) {
    if (num_gemms <= 1 || !kittens_grouped_f16_gemm_supported(cuda::sm_arch())) {
        return false;
    }

    const auto *tA0 = convertNVTETensorCheck(A[0]);
    const auto *tB0 = convertNVTETensorCheck(B[0]);
    const auto *tD0 = convertNVTETensorCheck(D[0]);
    if (!tA0->has_data() || !tB0->has_data() || !is_fp16_dtype(tA0->data.dtype)) {
        info->decline = "first group has no data";
        return false;
    }

    const bool warn_fallback = kittens_env_set("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK");

    // Uniform weight [N][K]: A for TN and NN, D for NT
    const auto *tW0 = convertNVTETensorCheck((transa || !transb) ? A[0] : D[0]);
    if (tW0->data.shape.size() != 2 || tW0->data.shape[0] > INT32_MAX || tW0->data.shape[1] > INT32_MAX) {
        if (warn_fallback) {
            fprintf(stderr, "[HK-grouped_f16] weight is not 2D or exceeds int\n");
        }
        info->decline = "weight is not 2D or exceeds int";
        return false;
    }
    const size_t ref_n = tW0->data.shape[0];
    const size_t ref_k = tW0->data.shape[1];

    const DType in_dtype  = tA0->data.dtype;
    const DType out_dtype = tD0->data.dtype;
    DType bias_dtype = in_dtype;
    bool with_bias = false;

    std::vector<const void *> a_ptrs(num_gemms), b_ptrs(num_gemms), bias_ptrs(num_gemms);
    std::vector<void *> d_ptrs(num_gemms);
    std::vector<int64_t> m_arr(num_gemms);

    for (int i = 0; i < num_gemms; i++) {
        const auto *tA    = convertNVTETensorCheck(A[i]);
        const auto *tB    = convertNVTETensorCheck(B[i]);
        const auto *tD    = convertNVTETensorCheck(D[i]);
        const auto *tBias = convertNVTETensorCheck(bias[i]);

        if (!is_delayed_tensor_scaling(tA->scaling_mode) || !is_delayed_tensor_scaling(tB->scaling_mode) ||
            !tA->has_data() || !tB->has_data() || !tD->has_data() ||
            tA->data.dtype != in_dtype || tB->data.dtype != in_dtype || tD->data.dtype != out_dtype) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped_f16] scaled, missing or mixed-type operand at expert %d\n", i);
            }
            info->decline = "scaled, missing or mixed-type operand";
            return false;
        }

        const auto &sa = tA->data.shape;
        const auto &sb = tB->data.shape;
        const auto &sd = tD->data.shape;
        size_t m_i = 0;
        bool shapes_ok = sa.size() == 2 && sb.size() == 2 && sd.size() == 2;
        if (shapes_ok && transa && !transb) {
            m_i = sb[0];
            shapes_ok = sa[0] == ref_n && sa[1] == ref_k && sb[1] == ref_k && sd[0] == m_i && sd[1] == ref_n;
        } else if (shapes_ok && !transa && !transb) {
            m_i = sb[0];
            shapes_ok = sa[0] == ref_n && sa[1] == ref_k && sb[1] == ref_n && sd[0] == m_i && sd[1] == ref_k;
        } else if (shapes_ok && !transa && transb) {
            m_i = sa[0];
            shapes_ok = sa[1] == ref_k && sb[0] == m_i && sb[1] == ref_n && sd[0] == ref_n && sd[1] == ref_k;
        } else {
            shapes_ok = false;
        }
        if (!shapes_ok) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped_f16] layout or shapes not covered at expert %d\n", i);
            }
            info->decline = "layout or shapes not covered";
            return false;
        }

        if (i == 0 && tBias->has_data()) {
            with_bias  = true;
            bias_dtype = tBias->data.dtype;
        }
        if (tBias->has_data() != with_bias ||
            (with_bias && (tBias->data.dtype != bias_dtype || tBias->data.numel() != ref_n))) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped_f16] bias missing, misshaped or mixed-type at expert %d\n", i);
            }
            info->decline = "bias missing, misshaped or mixed-type";
            return false;
        }
        if (m_i > 0 && (!is_aligned_tensor_data(*tA, 16) || !is_aligned_tensor_data(*tB, 16) ||
                        !is_aligned_tensor_data(*tD, 16) || (with_bias && !is_aligned_tensor_data(*tBias, 16)))) {
            if (warn_fallback) {
                fprintf(stderr, "[HK-grouped_f16] operand not 16 B aligned at expert %d\n", i);
            }
            info->decline = "operand not 16 B aligned";
            return false;
        }

        a_ptrs[i]    = tA->data.dptr;
        b_ptrs[i]    = tB->data.dptr;
        d_ptrs[i]    = tD->data.dptr;
        bias_ptrs[i] = tBias->data.dptr;
        m_arr[i]     = static_cast<int64_t>(m_i);
    }

    auto *ws = convertNVTETensorCheck(workspace[0]);

    GroupedF16GemmArgs args{
        a_ptrs.data(), b_ptrs.data(), d_ptrs.data(), with_bias ? bias_ptrs.data() : nullptr, m_arr.data(),
        num_gemms, static_cast<int>(ref_n), static_cast<int>(ref_k), transa, transb,
        static_cast<int>(in_dtype), static_cast<int>(out_dtype), static_cast<int>(bias_dtype),
        grad, accumulate, kittens_grouped_cu_count(math_sm_count), ws->data.dptr, ws->data.shape[0], stream, info};
    return kittens_grouped_f16_gemm(args);
}

// The selection flags are read per call since tests toggle them; gfx1250 is dispatched by kittens_grouped_gemm_default
bool try_kittens_grouped_f16_gemm(const NVTETensor *A, const NVTETensor *B, NVTETensor *D, const NVTETensor *bias,
    int num_gemms, bool transa, bool transb, bool grad, NVTETensor *workspace,
    bool accumulate, int math_sm_count, cudaStream_t stream) {
    const bool use_hk = kittens_env_set("NVTE_USE_HIPKITTENS_GROUPED_GEMM");
    if (cuda::sm_arch() == 125 || (!use_hk && (!kittens_env_set("NVTE_USE_CUTLASS_GROUPED_GEMM") ||
                                               kittens_env_set("NVTE_USE_CK_GROUPED_GEMM")))) {
        return false;
    }
    KittensGemmInfo info;
    return grouped_f16_gemm(A, B, D, bias, num_gemms, transa, transb, grad, workspace, accumulate, math_sm_count,
                            stream, &info);
}

// gfx1250: runs the grouped GEMM in one HipKittens launch and returns true. Returns false for a grouped GEMM that is
// not dispatched here or that HipKittens declines; the caller then runs one GEMM per group, or tries CK if
// `use_cutlass`, i.e. a variable asking for a single launch is set.
bool kittens_grouped_gemm_default(const NVTETensor *A, const NVTETensor *B, NVTETensor *D, const NVTETensor *bias,
    const NVTETensor *pre_gelu_out, int num_gemms, bool transa, bool transb, bool grad, NVTETensor *workspace,
    bool accumulate, int math_sm_count, bool use_cutlass, cudaStream_t stream) {
    if (!kittens_grouped_default()) {
        return false;
    }
    auto empty = [&](const NVTETensor *p) {
        for (int i = 0; p != nullptr && i < num_gemms; i++) {
            if (convertNVTETensorCheck(p[i])->has_data()) {
                return false;
            }
        }
        return true;
    };
    const auto *tA      = convertNVTETensorCheck(A[0]);
    const auto *tB      = convertNVTETensorCheck(B[0]);
    const DType a_dtype = tA->has_data() ? tA->data.dtype : tA->columnwise_data.dtype;
    const bool mxfp8    = is_mxfp8_scaling(tA->scaling_mode) && is_mxfp8_scaling(tB->scaling_mode);
    const bool f16      = is_delayed_tensor_scaling(tA->scaling_mode) && is_fp16_dtype(a_dtype);
    if (!mxfp8 && !f16) {
        return false;
    }
    KittensGemmInfo info;
    bool done = false;
    if (!empty(pre_gelu_out)) {
        info.decline = "grouped GEMM with a GELU epilogue";
    } else if (transa && transb) {
        info.decline = "TT layout";
    } else if (f16) {
        done = grouped_f16_gemm(A, B, D, bias, num_gemms, transa, transb, grad, workspace, accumulate, math_sm_count,
                                stream, &info);
    } else if (!empty(bias)) {
        info.decline = "grouped MXFP8 GEMM with bias";
    } else if (accumulate && !transb) {
        info.decline = "grouped MXFP8 TN / NN: accumulate is NT only";
    } else {
        const int cu_count = kittens_grouped_cu_count(math_sm_count);
        done = transb ? grouped_mxfp8_wgrad(A, B, D, num_gemms, transa, transb, workspace, accumulate, stream,
                                            cu_count, &info)
                      : grouped_mxfp8_gemm(A, B, D, num_gemms, transa, transb, workspace, accumulate, stream,
                                           cu_count, &info);
    }
    if (log_gemm_config()) {
        std::cout << "[GEMM] " << (done ? "backend=hipkittens" : use_cutlass ? "ck" : "per-group")
                  << " grouped groups=" << num_gemms
                  << " layout=" << (transa ? "T" : "N") << (transb ? "T" : "N") << " A=" << to_string(a_dtype)
                  << " D=" << to_string(convertNVTETensorCheck(D[0])->data.dtype) << " bias=" << !empty(bias)
                  << " grad=" << grad << " accumulate=" << accumulate;
        if (done) {
            std::cout << " tile=" << info.tile_m << "x" << info.tile_n << " splits=" << info.splits
                      << " multicast=" << info.multicast << " spread=" << info.spread << std::endl;
        } else {
            std::cout << " (HipKittens declined: "
                      << (info.decline != nullptr ? info.decline : "operands not eligible for the grouped kernel")
                      << ")" << std::endl;
        }
    }
    if (!done && !use_cutlass && kittens_env_set("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK")) {
        NVTE_WARN("Fallback to cuBLAS grouped GEMM.");
    }
    return done;
}
#endif

} //namespace transformer_engine
