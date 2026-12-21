/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include "ck_grouped_gemm_common.h"
#include "ck_grouped_gemm_fp16.h"
#include "ck_grouped_gemm_fp8.h"

#include <cstring>
#include <mutex>

namespace transformer_engine {
namespace grouped_gemm {

namespace {

// A buffer is reused only after its last copy completed; when all are in flight the pool grows
// instead of waiting on the GPU. Buffers are never freed.
class PinnedKargsPool {
 public:
  void copy(void* dst, const void* src, size_t bytes, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    Slot& slot = acquire(bytes);
    std::memcpy(slot.host, src, bytes);
    NVTE_CHECK_CUDA(hipMemcpyAsync(dst, slot.host, bytes, hipMemcpyHostToDevice, stream));
    NVTE_CHECK_CUDA(hipEventRecord(slot.done, stream));
  }

 private:
  struct Slot {
    void*      host  = nullptr;
    size_t     bytes = 0;
    hipEvent_t done  = nullptr;
  };

  Slot& acquire(size_t bytes) {
    const size_t n = slots_.size();
    for (size_t i = 0; i < n; ++i) {
      Slot& slot = slots_[(next_ + i) % n];
      const hipError_t status = hipEventQuery(slot.done);
      if (status == hipErrorNotReady) {
        continue;
      }
      NVTE_CHECK_CUDA(status);
      next_ = (next_ + i + 1) % n;
      if (slot.bytes < bytes) {
        NVTE_CHECK_CUDA(hipHostFree(slot.host));
        NVTE_CHECK_CUDA(hipHostMalloc(&slot.host, bytes, hipHostMallocDefault));
        slot.bytes = bytes;
      }
      return slot;
    }
    Slot slot;
    slot.bytes = std::max(bytes, kMinSlotBytes);
    NVTE_CHECK_CUDA(hipHostMalloc(&slot.host, slot.bytes, hipHostMallocDefault));
    NVTE_CHECK_CUDA(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming));
    slots_.push_back(slot);
    return slots_.back();
  }

  static constexpr size_t kMinSlotBytes = 16 * 1024;
  std::mutex        mutex_;
  std::vector<Slot> slots_;
  size_t            next_ = 0;
};

}  // namespace

void copy_kargs_to_device_async(void* dst, const void* src, size_t bytes, hipStream_t stream) {
  if (bytes == 0) {
    return;
  }
  // A graph replay would read a staging buffer that has since been reused.
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  NVTE_CHECK_CUDA(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) {
    NVTE_CHECK_CUDA(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
    return;
  }

  int device = 0;
  NVTE_CHECK_CUDA(hipGetDevice(&device));
  static std::mutex                                    pools_mutex;
  static std::vector<std::unique_ptr<PinnedKargsPool>> pools;
  PinnedKargsPool*                                     pool = nullptr;
  {
    std::lock_guard<std::mutex> lock(pools_mutex);
    if (pools.size() <= static_cast<size_t>(device)) {
      pools.resize(device + 1);
    }
    if (!pools[device]) {
      pools[device] = std::make_unique<PinnedKargsPool>();
    }
    pool = pools[device].get();
  }
  pool->copy(dst, src, bytes, stream);
}

}  // namespace grouped_gemm
}  // namespace transformer_engine

bool ck_tile_grouped_gemm(const NVTETensor* A,
                          const NVTETensor* B,
                          NVTETensor* D,
                          int group_num,
                          bool transA,
                          bool transB,
                          NVTETensor* workspace,
                          bool accumulate,
                          hipStream_t stream) {
  if (group_num <= 0) {
    return true;
  }

  using namespace transformer_engine;
  using namespace transformer_engine::grouped_gemm;

  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  if (workspace) {
    auto* ws_te = convertNVTETensorCheck(*workspace);
    ws_ptr = ws_te->data.dptr;
    ws_bytes = ws_te->data.numel() * typeToSize(ws_te->data.dtype);
  }

  // Normalize similar to upstream
  // See https://github.com/NVIDIA/TransformerEngine/blob/59f6f3876767d07045152bfae07b5dd4c54e1725/transformer_engine/common/gemm/cutlass_grouped_gemm.cu#L54-L68
  // I.e., swap A and B, as well as transa and transb.
  const NVTETensor* A_use = B;
  const NVTETensor* B_use = A;
  bool transA_use = transB;
  bool transB_use = transA;
  bool use_a_colwise_data = false;
  bool use_b_colwise_data = false;

  const auto caller_a_dtype = convertNVTETensorCheck(A[0])->dtype();
  const bool is_8bit_float = is_fp8_dtype(caller_a_dtype);
  const bool is_16bit_float = is_fp16_dtype(caller_a_dtype);
  
  Tensor* A0_te = convertNVTETensorCheck(A_use[0]);
  Tensor* B0_te = convertNVTETensorCheck(B_use[0]);

  const bool warn_fallback =
      getenv<bool>("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK", false);

  // Currently the accumulate path is only supported on fp16
  if (accumulate && is_8bit_float) {
    if (warn_fallback) {
      NVTE_WARN("ck_tile_grouped_gemm: accumulate is currently unsupported on fp8");
    }
  	return false;
  }

  // FP8 special handling.
  //
  // A_use/B_use and transA_use/transB_use have already gone through the
  // upstream-style grouped GEMM normalization above. CK FP8 grouped GEMM is
  // compiled only for the preferred NT presentation:
  //
  //   transA_use = false
  //   transB_use = true
  //
  // This block rewrites the normalized presentation into that NT form by
  // selecting columnwise_data when needed. If the required columnwise_data view
  // is unavailable, this CK FP8 backend cannot represent the GEMM in its
  // supported layout form, so we fall back instead of compiling/running an
  // unsupported layout variant.
  //
  // Rewrite cases:
  //   NN -> rewrite B only
  //   TN -> rewrite A and B
  //   NT -> already in target form
  //   TT -> rewrite A only
  //
  // This preserves the intended math and only changes the physical
  // storage/transpose-flag encoding seen by CK.
  if (is_8bit_float) {
    const bool has_a_col = A0_te->has_columnwise_data();
    const bool has_b_col = B0_te->has_columnwise_data();

    const bool can_make_a_nt = !transA_use || has_a_col;
    const bool can_make_b_nt = transB_use || has_b_col;

    if (!can_make_a_nt || !can_make_b_nt) {
      NVTE_WARN("ck_tile_grouped_gemm: FP8 grouped GEMM requires NT presentation. "
                "Missing required columnwise_data for layout rewrite; falling back.");
      return false;
    }

    if (transA_use) {
      use_a_colwise_data = true;
      transA_use = false;
    }

    if (!transB_use) {
      use_b_colwise_data = true;
      transB_use = true;
    }
  }

  const auto& A0_data = use_a_colwise_data ? A0_te->columnwise_data : A0_te->data;
  const auto& B0_data = use_b_colwise_data ? B0_te->columnwise_data : B0_te->data;

  const auto a_dtype = A0_data.dtype;
  const auto b_dtype = B0_data.dtype;

  Tensor* D0_te = convertNVTETensorCheck(D[0]);
  const auto d_dtype = D0_te->dtype();

  int64_t a0 = 0, a1 = 0;
  int64_t b0 = 0, b1 = 0;
  int64_t d0 = 0, d1 = 0;

  if (use_a_colwise_data) {
    if (!get_columnwise_storage_2d_dims(A0_te->columnwise_data, a0, a1)) {
      NVTE_ERROR("ck_tile_grouped_gemm: expected 2D columnwise_data for A_use[0]");
      return false;
    }
  } else {
    if (!get_flat_2d_dims(*A0_te, a0, a1)) {
      NVTE_ERROR("ck_tile_grouped_gemm: expected rank>=2 for normalized A_use[0]");
      return false;
    }
  }

  if (use_b_colwise_data) {
    if (!get_columnwise_storage_2d_dims(B0_te->columnwise_data, b0, b1)) {
      NVTE_ERROR("ck_tile_grouped_gemm: expected 2D columnwise_data for B_use[0]");
      return false;
    }
  } else {
    if (!get_flat_2d_dims(*B0_te, b0, b1)) {
      NVTE_ERROR("ck_tile_grouped_gemm: expected rank>=2 for normalized B_use[0]");
      return false;
    }
  }

  if (!get_flat_2d_dims(*D0_te, d0, d1)) {
    NVTE_ERROR("ck_tile_grouped_gemm: expected rank>=2 for D[0]");
    return false;
  }

  const int64_t m  = transA_use ? a1 : a0;
  const int64_t kA = transA_use ? a0 : a1;

  const int64_t kB = transB_use ? b1 : b0;
  const int64_t n  = transB_use ? b0 : b1;

  if (kA != kB) {
    NVTE_ERROR("ck_tile_grouped_gemm: normalized GEMM K mismatch: op(A_use) is ",
               m, "x", kA, ", op(B_use) is ", kB, "x", n);
    return false;
  }

  if (d0 != m || d1 != n) {
    NVTE_ERROR("ck_tile_grouped_gemm: D shape mismatch for normalized GEMM. "
               "D is ", d0, "x", d1, " but expected ", m, "x", n);
    return false;
  }

  GroupedGemmRunContext ctx = {
      A_use,
      B_use,
      D,
      n,
      detect_gpu_arch(),
      group_num,
      transA_use,
      transB_use,
      ws_ptr,
      ws_bytes,
      stream,
      use_a_colwise_data,
      use_b_colwise_data,
      accumulate};

  if (is_16bit_float) {
    return ck_tile_grouped_gemm_fp16_dispatch(a_dtype, b_dtype, d_dtype, ctx);
  } else if (is_8bit_float) {
    return ck_tile_grouped_gemm_fp8_dispatch(a_dtype, b_dtype, d_dtype, ctx);
  }
  if (warn_fallback) {
    NVTE_WARN("ck_tile_grouped_gemm: input dtype is neither fp16 nor fp8.");
  }
  return false;
}
