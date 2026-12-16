/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#ifdef USE_FUSED_ATTN_MI450
// ATTN_NS (the namespace of the library's exported symbols) comes from the mi450_attn target
#include <attn_abi.h>
#endif  // USE_FUSED_ATTN_MI450
#include "../util/cuda_runtime.h"
#include "../util/system.h"
#include "fused_attn_mi450.h"
#include "utils.h"

#ifdef USE_FUSED_ATTN_MI450
namespace {

// The least workspace requested, even when the library needs none: a non-empty request makes the sizing pass (null
// workspace) unambiguous for every framework, including those that hand back a null buffer for a 0-byte workspace.
constexpr size_t kMI450MinWorkspaceBytes = 256;
// attn_abi.h: the workspace is 256-byte aligned.
constexpr uintptr_t kMI450WorkspaceAlignment = 256;

int to_attn_layout(NVTE_QKV_Layout qkv_layout) {
  switch (nvte_get_qkv_format(qkv_layout)) {
    case NVTE_QKV_Format::NVTE_BSHD:
      return ATTN_BSHD;
    case NVTE_QKV_Format::NVTE_SBHD:
      return ATTN_SBHD;
    case NVTE_QKV_Format::NVTE_THD:
      return ATTN_THD;
    default:
      NVTE_ERROR("MI450 fused attn: unsupported qkv_layout.");
  }
}

}  // namespace
#endif  // USE_FUSED_ATTN_MI450

namespace transformer_engine {
namespace fused_attn_rocm {

// check the fused attn config to see whether the mi450 backend supports it
//
// Two layers decide. First the conventions of the C ABI of te-mi450-attn-kernels
// (kernels/attn_abi.h), which TE has to map its config onto: bf16, no bias/dropout/sink, separate contiguous Q/K/V
// in one of bshd/sbhd/thd (thd may have padding between sequences: cu_seqlens_*_padded), no per-sequence padding
// for the batch layouts, and a bottom-right aligned (left, right) window with causal folded in as right = 0. Then
// the support queries of the library's dispatcher (attn_fwd_supported, plus attn_bwd_supported when training),
// which accept a config when one of its backends implements it (head dims included: d_qk != d_v is theirs to take).
//
// The queries do not see what is only known at the call (thd padding between sequences, the batch); a backend may
// refuse such a call and the dispatcher then tries the next. A call every backend refuses fails (check_status).
// The packed QKV / KV layouts (bs3hd, bshd_bs2hd, ...) would reach the library as strided views, but the kernels
// refuse most of those at the call, so they stay with the other backends.
bool is_mi450_backend_supported(
  bool is_training,
  bool deterministic,
  NVTEDType q_dtype,
  NVTEDType kv_dtype,
  NVTE_QKV_Layout qkv_layout,
  NVTE_Bias_Type bias_type,
  NVTE_Mask_Type attn_mask_type,
  NVTE_Softmax_Type softmax_type,
  float dropout,
  size_t num_attn_heads, size_t num_gqa_groups,
  size_t max_seqlen_q, size_t max_seqlen_kv,
  size_t head_dim_qk,
  size_t head_dim_v,
  int64_t window_size_left,
  int64_t window_size_right,
  std::string* reason) {

#ifdef USE_FUSED_ATTN_MI450
  const bool nvte_log_mi450_config = getenv<bool>("NVTE_LOG_MI450_CONFIG");
  auto reject = [&](const std::string& why) {
    if (nvte_log_mi450_config) {
      std::cout << "MI450 fused attn: " << why << std::endl;
    }
    if (reason != nullptr) {
      *reason = why;
    }
    return false;
  };

  // The kernels are built for gfx1250 only.
  if (cuda::sm_arch(cuda::current_device()) != 125) {
    return reject("requires gfx1250");
  }
  if (q_dtype != kv_dtype || q_dtype != NVTEDType::kNVTEBFloat16) {
    return reject("q, k, v data type has to be bf16");
  }
  if (bias_type != NVTE_Bias_Type::NVTE_NO_BIAS) {
    return reject("bias is not supported");
  }
  if (softmax_type != NVTE_VANILLA_SOFTMAX) {
    return reject("only vanilla softmax is supported");
  }
  if (dropout != 0.f) {
    return reject("dropout is not supported");
  }
  if (num_gqa_groups == 0 || num_attn_heads % num_gqa_groups != 0) {
    return reject("num of attention heads must be divisible by num of gqa groups");
  }

  // Q, K and V are separate tensors in the same format.
  if (!(qkv_layout == NVTE_QKV_Layout::NVTE_BSHD_BSHD_BSHD || qkv_layout == NVTE_QKV_Layout::NVTE_SBHD_SBHD_SBHD ||
        qkv_layout == NVTE_QKV_Layout::NVTE_THD_THD_THD)) {
    return reject("qkv_layout must be one of bshd_bshd_bshd, sbhd_sbhd_sbhd, thd_thd_thd");
  }

  // THD carries the sequence lengths; the batch layouts have no per-sequence lengths in the ABI.
  const bool is_ragged  = nvte_get_qkv_format(qkv_layout) == NVTE_QKV_Format::NVTE_THD;
  const bool is_padding = is_padding_mask(attn_mask_type);
  if (is_ragged != is_padding) {
    return reject("thd requires a padding mask; bshd and sbhd require a non-padding mask");
  }

  // window size must follow check_set_window_size
  const bool is_causal = is_causal_mask(attn_mask_type);
  if (is_causal) {
    if (window_size_left < -1 || window_size_right != 0) {
      return reject("when mask contains causal, window size should be (-1, 0) or (>=0, 0)");
    }
  } else if (!((window_size_left == -1 && window_size_right == -1) ||
               (window_size_left >= 0 && window_size_right >= 0))) {
    return reject("when no causal mask, window size should be (-1, -1) or (>=0, >=0)");
  }

  // The ABI aligns masks bottom-right. Top-left causal is the same mask only when every sequence has
  // s_q == s_kv, which is known here for the batch layouts but not for thd.
  const bool is_top_left_causal = attn_mask_type == NVTE_Mask_Type::NVTE_CAUSAL_MASK ||
                                  attn_mask_type == NVTE_Mask_Type::NVTE_PADDING_CAUSAL_MASK;
  if (is_top_left_causal && (is_ragged || max_seqlen_q != max_seqlen_kv)) {
    return reject("top-left causal needs s_q == s_kv (use causal_bottom_right, or bshd/sbhd)");
  }

  // What the kernels implement, as declared by the library.
  const int layout = to_attn_layout(qkv_layout);
  const int h_q    = static_cast<int>(num_attn_heads);
  const int h_kv   = static_cast<int>(num_gqa_groups);
  const int d_qk   = static_cast<int>(head_dim_qk);
  const int d_v    = static_cast<int>(head_dim_v);
  const int s_q    = static_cast<int>(max_seqlen_q);
  const int s_kv   = static_cast<int>(max_seqlen_kv);
  const int left   = static_cast<int>(window_size_left);
  const int right  = static_cast<int>(window_size_right);
  const int det    = deterministic ? 1 : 0;

  // The dispatcher's reason lists every backend's.
  const char* why = nullptr;
  if (ATTN_SYM(attn_fwd_supported)(layout, h_q, h_kv, d_qk, d_v, s_q, s_kv, left, right, &why) != ATTN_OK) {
    return reject(std::string("attn_fwd_supported: ") + (why != nullptr ? why : "not supported"));
  }
  if (is_training &&
      ATTN_SYM(attn_bwd_supported)(layout, h_q, h_kv, d_qk, d_v, s_q, s_kv, left, right, det, &why) != ATTN_OK) {
    return reject(std::string("attn_bwd_supported: ") + (why != nullptr ? why : "not supported"));
  }
  if (nvte_log_mi450_config) {
    std::cout << "MI450 fused attn: fwd on "
              << ATTN_SYM(attn_backend_name)(
                     ATTN_SYM(attn_fwd_backend)(layout, h_q, h_kv, d_qk, d_v, s_q, s_kv, left, right, nullptr));
    if (is_training) {
      std::cout << ", bwd on "
                << ATTN_SYM(attn_backend_name)(
                       ATTN_SYM(attn_bwd_backend)(layout, h_q, h_kv, d_qk, d_v, s_q, s_kv, left, right, det, nullptr));
    }
    std::cout << std::endl;
  }
  return true;
#else
  if (reason != nullptr) {
    *reason = "MI450 fused attn backend not compiled";
  }
  return false;
#endif  // USE_FUSED_ATTN_MI450
}

}  // namespace fused_attn_rocm

#ifdef USE_FUSED_ATTN_MI450
namespace {

// The ABI's sequence arguments: all null for the batch layouts. For thd, cu_seqlens_* (the prefix sums of the
// lengths) and seq_offsets_* (the row where each sequence starts: cu_seqlens_*_padded, as CK's seqstart). The
// library writes the padding rows between sequences (O = 0, LSE = -inf, dQ/dK/dV = 0). seq_offsets_* is null when
// TE passes no padded offsets or cu_seqlens_* itself (packed), so backends that refuse padding at the call still
// take packed calls.
struct AbiSeqlens {
  const int* cu_seqlens_q = nullptr;
  const int* cu_seqlens_kv = nullptr;
  const int* seq_offsets_q = nullptr;
  const int* seq_offsets_kv = nullptr;
};

AbiSeqlens abi_seqlens(
  bool is_ragged,
  const transformer_engine::Tensor* input_cu_seqlens_q,
  const transformer_engine::Tensor* input_cu_seqlens_kv,
  const transformer_engine::Tensor* input_cu_seqlens_q_padded,
  const transformer_engine::Tensor* input_cu_seqlens_kv_padded) {
  if (!is_ragged) {
    return {};
  }
  auto ptr = [](const transformer_engine::Tensor* t) {
    return t == nullptr ? nullptr : static_cast<const int*>(t->data.dptr);
  };
  auto offsets = [&](const transformer_engine::Tensor* cu_seqlens, const transformer_engine::Tensor* padded) {
    return ptr(padded) == ptr(cu_seqlens) ? nullptr : ptr(padded);
  };
  return {ptr(input_cu_seqlens_q), ptr(input_cu_seqlens_kv),
          offsets(input_cu_seqlens_q, input_cu_seqlens_q_padded),
          offsets(input_cu_seqlens_kv, input_cu_seqlens_kv_padded)};
}

// The caller's workspace as the ABI takes it: its pointer and size in bytes.
std::pair<void*, size_t> abi_workspace(const transformer_engine::Tensor* workspace) {
  NVTE_CHECK(reinterpret_cast<uintptr_t>(workspace->data.dptr) % kMI450WorkspaceAlignment == 0,
             "MI450 fused attn: the workspace must be 256-byte aligned.");
  return {workspace->data.dptr,
          workspace->data.numel() * transformer_engine::typeToSize(workspace->data.dtype)};
}

// The workspace size to request: the dispatcher's answer for the call (the most any backend that may run it
// needs), at least kMI450MinWorkspaceBytes.
size_t mi450_workspace_bytes(int status, size_t bytes, const char* query) {
  NVTE_CHECK(status == ATTN_OK, std::string("MI450 fused attn: ") + query + " returned " + std::to_string(status) +
                                    " for a configuration the support query accepted.");
  return std::max(bytes, kMI450MinWorkspaceBytes);
}

// The ABI aligns sliding windows bottom-right; a top-left window differs whenever s_q != s_kv.
void check_window_alignment(
  bool is_ragged, size_t max_seqlen_q, size_t max_seqlen_kv,
  int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal) {
  const bool has_window   = window_size_left >= 0 || window_size_right > 0;
  const bool may_be_cross = is_ragged || max_seqlen_q != max_seqlen_kv;
  NVTE_CHECK(!(has_window && may_be_cross && !bottom_right_diagonal),
             "MI450 fused attn: sliding window must be bottom-right aligned when s_q != s_kv.");
}

void check_status(int status, const char* entry) {
  if (status == ATTN_NOT_IMPLEMENTED) {
    // The support query accepted the config; every backend that implements it refused this call for what the
    // query cannot see (attn_abi.h): padding between thd sequences, the batch, softmax_scale, pointer alignment.
    NVTE_ERROR(std::string("MI450 fused attn: every library backend that supports this configuration refused the "
                           "call to ") +
               entry + " (thd padding between sequences, batch size, softmax scale or alignment); "
               "set NVTE_FUSED_ATTN_MI450=0 to use another backend.");
  }
  NVTE_CHECK(status != ATTN_LAUNCH_ERROR, std::string("MI450 fused attn: ") + entry + " failed to launch.");
  NVTE_CHECK(status != ATTN_INVALID_ARGUMENT,
             std::string("MI450 fused attn: ") + entry + " rejected its arguments (workspace size or alignment).");
  NVTE_CHECK(status == ATTN_OK, std::string("MI450 fused attn: ") + entry + " returned " + std::to_string(status));
}

}  // namespace
#endif  // USE_FUSED_ATTN_MI450

using namespace transformer_engine::fused_attn_rocm;

void fused_attn_mi450_fwd(
  size_t b, size_t h_q, size_t h_kv, size_t max_seqlen_q, size_t max_seqlen_kv, size_t d_qk, size_t d_v,
  float attn_scale, int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  NVTE_QKV_Layout qkv_layout,
  const Tensor* input_Q, const Tensor* input_K, const Tensor* input_V,
  Tensor* output_O, NVTETensorPack* Aux_CTX_Tensors,
  const Tensor* input_cu_seqlens_q,
  const Tensor* input_cu_seqlens_kv,
  const Tensor* input_cu_seqlens_q_padded,
  const Tensor* input_cu_seqlens_kv_padded,
  const Tensor* rng_state,
  Tensor* workspace,
  cudaStream_t stream) {

#ifdef USE_FUSED_ATTN_MI450
  NVTE_CHECK(input_Q->data.dtype == DType::kBFloat16 && input_K->data.dtype == DType::kBFloat16 &&
                 input_V->data.dtype == DType::kBFloat16 && output_O->data.dtype == DType::kBFloat16,
             "MI450 fused attn requires bf16 Q, K, V and O.");

  const int layout = to_attn_layout(qkv_layout);
  const bool is_ragged = nvte_get_qkv_format(qkv_layout) == NVTE_QKV_Format::NVTE_THD;
  // softmax LSE in the ABI layout: [b, h_q, s_q] for bshd/sbhd, [t_q, h_q] for thd
  const size_t max_tokens_q = input_Q->data.numel() / h_q / d_qk;
  auto workspace_bytes = [&] {
    size_t bytes = 0;
    const int status = ATTN_SYM(attn_fwd_workspace_size)(
        layout, static_cast<int>(b), static_cast<int>(h_q), static_cast<int>(h_kv), static_cast<int>(d_qk),
        static_cast<int>(d_v), static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_kv),
        static_cast<int>(window_size_left), static_cast<int>(window_size_right), &bytes);
    return mi450_workspace_bytes(status, bytes, "attn_fwd_workspace_size");
  };

  if (Aux_CTX_Tensors->size == 0) {
    Aux_CTX_Tensors->size = 2;
    Tensor* output_S = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[0]);
    output_S->data.dptr = nullptr;
    if (is_ragged) {
      output_S->data.shape = {max_tokens_q, h_q, 1};
    } else {
      output_S->data.shape = {b, h_q, max_seqlen_q, 1};
    }
    output_S->data.dtype = DType::kFloat32;
    Tensor* output_rng_state = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[1]);
    output_rng_state->data.dptr  = nullptr;
    output_rng_state->data.shape = {2};
    output_rng_state->data.dtype = DType::kInt64;
    // sizing pass: the caller allocates the aux tensors and calls again
    set_workspace_size(workspace, workspace_bytes());
    return;
  }
  NVTE_CHECK(Aux_CTX_Tensors->size == 2, "Unexpected Aux_CTX_Tensors->size.");
  Tensor* output_S = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[0]);
  Tensor* output_rng_state = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[1]);
  output_rng_state->data.dptr = rng_state->data.dptr;
  if (workspace->data.dptr == nullptr) {
    set_workspace_size(workspace, workspace_bytes());
    return;
  }

  check_window_alignment(is_ragged, max_seqlen_q, max_seqlen_kv, window_size_left, window_size_right,
                         bottom_right_diagonal);
  const AbiSeqlens seqs = abi_seqlens(
      is_ragged, input_cu_seqlens_q, input_cu_seqlens_kv, input_cu_seqlens_q_padded, input_cu_seqlens_kv_padded);
  const auto [ws, ws_bytes] = abi_workspace(workspace);

  // Q, K, V and O are contiguous in the layout's format (separate tensors): null strides (attn_abi.h).
  const int status = ATTN_SYM(attn_fwd)(
      layout, input_Q->data.dptr, input_K->data.dptr, input_V->data.dptr, output_O->data.dptr,
      static_cast<float*>(output_S->data.dptr), /*strides=*/nullptr, seqs.cu_seqlens_q, seqs.cu_seqlens_kv,
      seqs.seq_offsets_q, seqs.seq_offsets_kv, static_cast<int>(b), static_cast<int>(h_q), static_cast<int>(h_kv),
      static_cast<int>(d_qk), static_cast<int>(d_v), static_cast<int>(max_seqlen_q),
      static_cast<int>(max_seqlen_kv), attn_scale, static_cast<int>(window_size_left),
      static_cast<int>(window_size_right), ws, ws_bytes, stream);
  check_status(status, "attn_fwd");
#else
  NVTE_ERROR("MI450 fused attn backend not compiled.");
#endif  // USE_FUSED_ATTN_MI450
}

void fused_attn_mi450_bwd(
  size_t b, size_t h_q, size_t h_kv, size_t max_seqlen_q, size_t max_seqlen_kv, size_t d_qk, size_t d_v,
  float attn_scale, int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  bool deterministic,
  NVTE_QKV_Layout qkv_layout,
  const Tensor* input_Q, const Tensor* input_K, const Tensor* input_V,
  const Tensor* input_O, const Tensor* input_dO, const Tensor* input_S,
  Tensor* output_dQ, Tensor* output_dK, Tensor* output_dV,
  const Tensor* input_cu_seqlens_q,
  const Tensor* input_cu_seqlens_kv,
  const Tensor* input_cu_seqlens_q_padded,
  const Tensor* input_cu_seqlens_kv_padded,
  Tensor* workspace,
  cudaStream_t stream) {

#ifdef USE_FUSED_ATTN_MI450
  const int layout = to_attn_layout(qkv_layout);
  const int det = deterministic ? 1 : 0;
  if (workspace->data.dptr == nullptr) {
    // sizing pass: the library's scratch (e.g. an fp32 dQ accumulator) is allocated by the caller
    size_t bytes = 0;
    const int status = ATTN_SYM(attn_bwd_workspace_size)(
        layout, static_cast<int>(b), static_cast<int>(h_q), static_cast<int>(h_kv), static_cast<int>(d_qk),
        static_cast<int>(d_v), static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_kv),
        static_cast<int>(window_size_left), static_cast<int>(window_size_right), det, &bytes);
    set_workspace_size(workspace, mi450_workspace_bytes(status, bytes, "attn_bwd_workspace_size"));
    return;
  }
  NVTE_CHECK(input_Q->data.dtype == DType::kBFloat16 && input_K->data.dtype == DType::kBFloat16 &&
                 input_V->data.dtype == DType::kBFloat16 && input_O->data.dtype == DType::kBFloat16 &&
                 input_dO->data.dtype == DType::kBFloat16,
             "MI450 fused attn requires bf16 Q, K, V, O and dO.");
  NVTE_CHECK(input_S->data.dtype == DType::kFloat32, "MI450 fused attn requires an fp32 softmax LSE.");

  const bool is_ragged = nvte_get_qkv_format(qkv_layout) == NVTE_QKV_Format::NVTE_THD;
  check_window_alignment(is_ragged, max_seqlen_q, max_seqlen_kv, window_size_left, window_size_right,
                         bottom_right_diagonal);
  const AbiSeqlens seqs = abi_seqlens(
      is_ragged, input_cu_seqlens_q, input_cu_seqlens_kv, input_cu_seqlens_q_padded, input_cu_seqlens_kv_padded);
  const auto [ws, ws_bytes] = abi_workspace(workspace);

  // Every tensor is contiguous in the layout's format (separate tensors): null strides (attn_abi.h).
  const int status = ATTN_SYM(attn_bwd)(
      layout, input_Q->data.dptr, input_K->data.dptr, input_V->data.dptr, input_O->data.dptr,
      static_cast<const float*>(input_S->data.dptr), input_dO->data.dptr, output_dQ->data.dptr,
      output_dK->data.dptr, output_dV->data.dptr, /*strides=*/nullptr, seqs.cu_seqlens_q, seqs.cu_seqlens_kv,
      seqs.seq_offsets_q, seqs.seq_offsets_kv, static_cast<int>(b), static_cast<int>(h_q), static_cast<int>(h_kv),
      static_cast<int>(d_qk), static_cast<int>(d_v), static_cast<int>(max_seqlen_q),
      static_cast<int>(max_seqlen_kv), attn_scale, static_cast<int>(window_size_left),
      static_cast<int>(window_size_right), det, ws, ws_bytes, stream);
  check_status(status, "attn_bwd");
#else
  NVTE_ERROR("MI450 fused attn backend not compiled.");
#endif  // USE_FUSED_ATTN_MI450
}


}  // namespace transformer_engine
