/*************************************************************************
 * Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include <atomic>
#include <iostream>
#include <string>
#include <numeric> // Required for std::accumulate
#ifdef USE_FUSED_ATTN_CK
#include <ck_fused_attn/ck_fused_attn.hpp>
#endif // USE_FUSED_ATTN_CK
#include "../util/cuda_runtime.h"
#include "../util/system.h"
#include "fused_attn_ck.h"
#include "utils.h"

namespace transformer_engine {
namespace fused_attn_rocm {

// check the fused attn config to see whether it's ck backend supported
// single filtering followed by joint filtering
bool is_ck_backend_supported(
  bool is_training,
  NVTEDType q_dtype,
  NVTEDType kv_dtype,
  NVTE_QKV_Layout qkv_layout,
  NVTE_Bias_Type bias_type,
  NVTE_Mask_Type attn_mask_type,
  float dropout,
  size_t num_attn_heads, size_t num_gqa_groups,
  size_t max_seqlen_q, size_t max_seqlen_kv,
  size_t head_dim_qk,
  size_t head_dim_v,
  int64_t window_size_left,
  int64_t window_size_right,
  bool return_max_logit) {

#ifdef USE_FUSED_ATTN_CK

  // debug info setting
  const bool nvte_log_ck_config = getenv<bool>("NVTE_LOG_CK_CONFIG");

  // Only ck returns the max logit, from its fp16/bf16 tile kernels without bias or dropout on the
  // archs whose pipelines write it.
  if(return_max_logit){
    const char* unsupported = nullptr;
    if(cuda::sm_arch() != 94 && cuda::sm_arch() != 95){
      unsupported = "on this arch";
    }else if(bias_type != NVTE_Bias_Type::NVTE_NO_BIAS){
      unsupported = "with bias";
    }else if(dropout != 0.0f){
      unsupported = "with dropout";
    }else if(q_dtype == NVTEDType::kNVTEFloat8E4M3){
      unsupported = "with FP8 inputs";
    }
    if(unsupported){
      if(nvte_log_ck_config){
        std::cout<<"return_max_logit: ck does not return the max logit "<<unsupported<<std::endl;
      }
      static std::atomic<bool> warned{false};
      if(!warned.exchange(true)){
        NVTE_WARN("return_max_logit: ck does not return the max logit ", unsupported,
                  ", so fused attention is not used for this configuration.");
      }
      return false;
    }
  }

  // single filters
  
  // filter based on num_heads and num_gqa_groups
  if(num_gqa_groups == 0 || num_attn_heads%num_gqa_groups != 0){
    if(nvte_log_ck_config){
      std::cout<<"Num of attention heads must be divisible by num of gqa groups"<<std::endl;
    }
    return false;
  }

  const bool is_fp8 = q_dtype == NVTEDType::kNVTEFloat8E4M3;
  const bool is_16bit =
      q_dtype == NVTEDType::kNVTEFloat16 || q_dtype == NVTEDType::kNVTEBFloat16;
  //  q and kv have to have same dtype: FP16/BF16  or FP8 E4M3 
  if(q_dtype != kv_dtype || (!is_16bit && !is_fp8)){
    if(nvte_log_ck_config){
      std::cout<<"q, k, v data type has to be fp16, bf16, or fp8 e4m3"<<std::endl;
    }
    return false;
  }

  // filter based on bias type
  // CK does not support pre_scale bias
  if(!(bias_type == NVTE_Bias_Type::NVTE_NO_BIAS || bias_type == NVTE_Bias_Type::NVTE_ALIBI || bias_type == NVTE_Bias_Type::NVTE_POST_SCALE_BIAS)){
    if(nvte_log_ck_config){
      std::cout<<"CK fused attn does not support pre_scale bias"<<std::endl;
    }
    return false;
  }

  // filter based on head_dim
  // AITER/ck does not support hdim>=512
  if(head_dim_qk >= 512 || head_dim_v >= 512){
    if(nvte_log_ck_config){
      std::cout<<"AITER/CK fused attn does not support head dim >=512 yet"<<std::endl;
    }
    return false;
  }

  // AITER/CK has no dropout instance of the (192, 128) tile, which serves every
  // 128 < head_dim_qk <= 192 with head_dim_v <= 128 (MLA's 192/128 among them):
  // mha_fwd returns "not supported" at launch. Measured on gfx950: (192,128),
  // (192,96), (192,64), (160,128), (136,128) fail with dropout and run without it;
  // (192,129), (192,160), (192,192), (256,128), (128,64) run with dropout.
  if(dropout != 0.f && head_dim_qk > 128 && head_dim_qk <= 192 && head_dim_v <= 128){
    if(nvte_log_ck_config){
      std::cout<<"AITER/CK fused attn has no dropout kernel for 128<head_dim_qk<=192 "
                 "with head_dim_v<=128"<<std::endl;
    }
    return false;
  }

  // joint filter based on sliding window and attn_mask
  bool is_causal = is_causal_mask(attn_mask_type);
  if(is_causal){
    // causal mask window must be with causal top left or causal bottom right mask type
    if (!((window_size_left ==-1 || window_size_left >=0) && window_size_right ==0 )){
      if(nvte_log_ck_config){
        std::cout<<"When mask contains causal, window size should be (-1, 0) or (>=0, 0)"<<std::endl;
      }
      return false;
    }
  }else if(attn_mask_type==NVTE_Mask_Type::NVTE_NO_MASK || attn_mask_type==NVTE_Mask_Type::NVTE_PADDING_MASK){
    // no mask must be with either (-1, -1) or (>=0, >=0)
    if (!((window_size_left == -1 && window_size_right == -1)||(window_size_left >= 0 && window_size_right >= 0))){
      if(nvte_log_ck_config){
        std::cout<<"When no mask, window size should be (-1, -1) or (>=0, >=0)"<<std::endl;
      }
      return false;
    }
  }

  // joint filter that MQA/GQA does not work with qkvpacked layout
  NVTE_QKV_Layout_Group layout_group = nvte_get_qkv_layout_group(qkv_layout);
  bool is_qkvpacked = layout_group==NVTE_QKV_Layout_Group::NVTE_3HD ||layout_group==NVTE_QKV_Layout_Group::NVTE_H3D;
  bool is_mqa_gqa = num_attn_heads > num_gqa_groups;
  if(is_mqa_gqa && is_qkvpacked){
    if(nvte_log_ck_config){
      std::cout<<"MQA/GQA cannot work with qkvpacked layout"<<std::endl;
    }
    return false;
  }
  
  // joint filter that qkvpacked layout requires seq length to be the same
  if(is_qkvpacked && max_seqlen_q!=max_seqlen_kv){
    if(nvte_log_ck_config){
      std::cout<<"qkv packed layout requires seqlen_q==seqlen_kv"<<std::endl;
    }
    return false;
  }

  // joint filter that THD layout should imply padding mask  
  NVTE_QKV_Format qkv_format = nvte_get_qkv_format(qkv_layout);
  bool is_ragged = qkv_format==NVTE_QKV_Format::NVTE_THD;
  // in NVTE, padding can happen in both THD format or BSHD/SBHD format
  // For THD format, padding is natural
  // For BSHD/SBHD, padding can be inferred by a cu_seqlen which shows the actual seqlen for each batch, while the dim(S) is the max_seqlen
  bool is_padding = is_padding_mask(attn_mask_type);
  if(is_ragged && !is_padding){
    if(nvte_log_ck_config){
      std::cout<<"Ragged QKV input requires padding mask"<<std::endl;
    }
    return false;
  }
  
  // joint filter that THD/padding does not work with ALIBI bias or post_scale_bias
  if(is_padding && (bias_type==NVTE_Bias_Type::NVTE_POST_SCALE_BIAS || bias_type==NVTE_Bias_Type::NVTE_ALIBI)){
    if(nvte_log_ck_config){
      std::cout<<"padding mask cannot work with post_scale_bias or alibi"<<std::endl;
    }
    return false;
  }
  if(is_fp8){
    // FP8 is wired to AITER v3 ASM only. CK tile FP8 is not enabled, so turning
    // ASM off must report unsupported and let the caller select NVTE_No_Backend.
    // A later PR that enables CK FP8 can fall back to that path here instead.
    if(getenv<int>("NVTE_CK_USES_FWD_V3", 1) == 0){
      if(nvte_log_ck_config){
        std::cout<<"AITER FP8 ASM fwd is disabled by NVTE_CK_USES_FWD_V3=0"<<std::endl;
      }
      return false;
    }
    const bool fp8_hdim_supported =
        (head_dim_qk == 128 && head_dim_v == 128) ||
        (head_dim_qk == 256 && head_dim_v == 256);
    const bool fp8_window_supported =
        is_causal ? (window_size_left == -1 && window_size_right == 0)
                  : (window_size_left == -1 && window_size_right == -1);
    if(cuda::sm_arch() != 95 || is_training || !fp8_hdim_supported ||
       !fp8_window_supported || dropout != 0.f ||
       bias_type != NVTE_Bias_Type::NVTE_NO_BIAS ||
       (is_padding && !is_ragged)){
      if(nvte_log_ck_config){
        std::cout<<"AITER FP8 ASM fwd requires gfx950 inference, hd128/hd256, "
                   "no bias/dropout/sliding-window, and THD for padding masks"<<std::endl;
      }
      return false;
    }
  }
  return true;
#else
  return false;
#endif // USE_FUSED_ATTN_CK
}

bool is_small_seq_supported_static(DType dtype,
                                   NVTE_QKV_Layout qkv_layout,
                                   NVTE_Bias_Type bias_type,
                                   NVTE_Mask_Type mask_type,
                                   float dropout,
                                   size_t max_seqlen_q,
                                   size_t max_seqlen_kv,
                                   size_t head_dim_qk,
                                   size_t head_dim_v,
                                   size_t num_attn_heads,
                                   size_t num_gqa_groups,
                                   NVTE_Softmax_Type softmax_type,
                                   int64_t window_size_left,
                                   int64_t window_size_right,
                                   bool return_max_logit) {
  if(getenv<std::string>("NVTE_FUSED_ATTN_CK_SMALLSEQ") != "1") return false;
  if(cuda::sm_arch() != 94 && cuda::sm_arch() != 95) return false;
  // the small-seq kernels do not write the max logit
  if(return_max_logit) return false;
  if(dropout != 0.0f) return false;
  if(bias_type != NVTE_Bias_Type::NVTE_NO_BIAS) return false;
  if(softmax_type != NVTE_VANILLA_SOFTMAX) return false;
  if(dtype != DType::kBFloat16) return false;
  if(head_dim_qk != head_dim_v) return false;
  if(head_dim_qk != 128 && head_dim_qk != 256) return false;
  if(num_gqa_groups == 0 || num_attn_heads % num_gqa_groups != 0) return false;
  if(num_attn_heads != num_gqa_groups) return false;
  if(num_attn_heads != 16 && num_attn_heads != 32) return false;
  // the small-seq kernels take Q, K and V as separate tensors without strides
  if(nvte_get_qkv_layout_group(qkv_layout) != NVTE_QKV_Layout_Group::NVTE_HD_HD_HD) return false;
  // they apply no causal mask or sliding window
  if(mask_type != NVTE_Mask_Type::NVTE_NO_MASK && mask_type != NVTE_Mask_Type::NVTE_PADDING_MASK) return false;
  if(window_size_left != -1 || window_size_right != -1) return false;
  const NVTE_QKV_Format qkv_format = nvte_get_qkv_format(qkv_layout);
  if(qkv_format == NVTE_QKV_Format::NVTE_THD) return true;
  // the BSHD ones take no sequence lengths
  return qkv_format == NVTE_QKV_Format::NVTE_BSHD && !is_padding_mask(mask_type) &&
         max_seqlen_q == max_seqlen_kv && max_seqlen_q >= 2 && max_seqlen_q <= kSmallSeqMaxSeqlen;
}

bool is_small_seq_supported_runtime(size_t runtime_max_seqlen_q,
                                    size_t runtime_max_seqlen_kv) {
  return runtime_max_seqlen_q > 0 && runtime_max_seqlen_q <= kSmallSeqMaxSeqlen &&
         runtime_max_seqlen_kv > 0 && runtime_max_seqlen_kv <= kSmallSeqMaxSeqlen;
}


#ifdef USE_FUSED_ATTN_CK
ck_fused_attn::DType nvte_to_ck_dtype(DType t_dtype){
#define CAST_TYPE(aname, dtname) if (t_dtype == DType::aname) return ck_fused_attn::DType::dtname
  CAST_TYPE(kFloat16, kFloat16);
  CAST_TYPE(kBFloat16, kBFloat16);
  CAST_TYPE(kFloat8E4M3, kFloat8);
  return ck_fused_attn::DType::kNumTypes;
#undef CAST_TYPE
}

ck_fused_attn::BiasType nvte_to_ck_bias_type(NVTE_Bias_Type t_bias_type){
#define CAST_TYPE(aname, dtname) if (t_bias_type == NVTE_Bias_Type::aname) return ck_fused_attn::BiasType::dtname
  CAST_TYPE(NVTE_NO_BIAS, no_bias);
  CAST_TYPE(NVTE_POST_SCALE_BIAS, elementwise_bias);
  CAST_TYPE(NVTE_ALIBI, alibi);
  return ck_fused_attn::BiasType::no_bias;
#undef CAST_TYPE
}

//         attn_mask_type                              |   window_size
//    -------------------------------------------------------------------------
//    no_mask, padding, arbitrary                      | (-1, -1) or (>=0, >=0)
//    causal, padding_causal                           | (-1,  0) or (>=0, 0)
//    causal_bottom_right, padding_causal_bottom_right | (-1,  0) or (>=0, 0)

// set the ck mask type based on nvte mask type and window size table above
ck_fused_attn::MaskType set_ck_mask(NVTE_Mask_Type nvte_mask_type, int64_t nvte_window_size_left, int64_t nvte_window_size_right,
                                    bool bottom_right_diagonal){
  if (nvte_mask_type==NVTE_Mask_Type::NVTE_NO_MASK || nvte_mask_type==NVTE_Mask_Type::NVTE_PADDING_MASK){
    // window size in NVTE_NO_Mask can be (-1, -1) and (>=0, >=0)
    if(nvte_window_size_left==-1 && nvte_window_size_right==-1){
      // (-1, -1)
      return ck_fused_attn::MaskType::no_mask;
    }else{
      // (>=0, >=0): the sliding window is aligned to the top-left or bottom-right corner of each
      // q/kv segment pair, as requested; the two differ whenever seqlen_q != seqlen_kv.
      return bottom_right_diagonal ? ck_fused_attn::MaskType::mask_bottom_right
                                   : ck_fused_attn::MaskType::mask_top_left;
    }
  }else if (nvte_mask_type == NVTE_Mask_Type::NVTE_CAUSAL_MASK || nvte_mask_type == NVTE_Mask_Type::NVTE_PADDING_CAUSAL_MASK){
    // nvte causal mask can map to (-1, 0) or (>=0, 0)
    return ck_fused_attn::MaskType::mask_top_left;
  }else if (nvte_mask_type == NVTE_Mask_Type::NVTE_CAUSAL_BOTTOM_RIGHT_MASK || nvte_mask_type == NVTE_Mask_Type::NVTE_PADDING_CAUSAL_BOTTOM_RIGHT_MASK){
    return ck_fused_attn::MaskType::mask_bottom_right;
  }
  return ck_fused_attn::MaskType::window_generic;
}

// Single-pass workspace allocator. In sizing mode (constructed with base==nullptr)
// allocate() returns nullptr but still accumulates total(); in execution mode it
// hands out chunks of the user-provided buffer. Same call sequence runs in both
// modes, so the size pass and the use pass cannot drift.
class WorkspacePlanner {
 public:
  explicit WorkspacePlanner(void* base)
    : cursor_(static_cast<int8_t*>(base)), is_sizing_(base == nullptr) {}

  void* allocate(size_t bytes) {
    void* ptr = is_sizing_ ? nullptr : static_cast<void*>(cursor_);
    if (!is_sizing_) cursor_ += bytes;
    total_ += bytes;
    return ptr;
  }

  size_t total() const { return total_; }
  bool is_sizing() const { return is_sizing_; }

 private:
  int8_t* cursor_;
  size_t total_ = 0;
  bool is_sizing_;
};

// nullptr-safe byte arithmetic for carving sub-buffers out of a planner allocation.
inline void* byte_offset(void* ptr, ptrdiff_t n) {
  return ptr ? static_cast<void*>(static_cast<int8_t*>(ptr) + n) : nullptr;
}
inline ptrdiff_t byte_diff(const void* a, const void* b) {
  return static_cast<const int8_t*>(a) - static_cast<const int8_t*>(b);
}

__global__
void generate_cu_seqlen_padded_kernel(
  uint32_t s_q, uint32_t s_kv, uint32_t b,
  int32_t* cu_seqlen_q_padded_ptr,
  int32_t* cu_seqlen_kv_padded_ptr
){
  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < b+1; i += blockDim.x * gridDim.x){
    cu_seqlen_q_padded_ptr[i] = s_q * i;
    cu_seqlen_kv_padded_ptr[i] = s_kv * i;
  }
}

void generate_cu_seqlen_padded(
  uint32_t s_q, uint32_t s_kv, uint32_t b,
  void* cu_seqlen_q_padded_ptr,
  void* cu_seqlen_kv_padded_ptr,
  hipStream_t stream
){
  constexpr int THREADS_PER_BLOCK = 256;
  dim3 block(THREADS_PER_BLOCK);
  dim3 grid(ceil(1.0 * (b+1)/THREADS_PER_BLOCK));
  generate_cu_seqlen_padded_kernel<<<grid, block, 0, stream>>>(
    s_q, s_kv, b,
    static_cast<int32_t*>(cu_seqlen_q_padded_ptr),
    static_cast<int32_t*>(cu_seqlen_kv_padded_ptr)
  );
}

__global__ 
void generate_alibi_slope(uint64_t h, float* alibi_slope_ptr){
  for(int id = blockIdx.x * blockDim.x + threadIdx.x; id < h; id += blockDim.x * gridDim.x){
    int n = exp2(floor(log2(h)));
    double m_0 = exp2(-8.0/n);
    if(id < n){
      //first n elements are pow(m_0, [1, 2, 3, ... n])
      alibi_slope_ptr[id] = pow(m_0, id + 1);
    }else{
      double m_hat_0 = exp2(-4.0/n);
      //(n+1, ... h) elements are pow(m_hat_0, [1, 3, 5, ...])
      alibi_slope_ptr[id] = pow(m_hat_0, 1 + (id - n)*2);
    }
  }
}

// no device std::upper_bound
// in an increasing array with given size len, search for the index that:
// array[index] <= target < array[index+1]
// guaranteed that target >=0 and target <= cu_seqlen[end-1]
__forceinline__ __device__ int binary_search(int32_t target, const int32_t *array, int len) {
  int left = 1, right = len - 1;
  while (left < right) {
    int mid = (left + right) / 2;
    if (array[mid] <= target) {
      left = mid + 1;
    } else {
      right = mid;
    }
  }
  return left - 1;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX12__)
constexpr int THREADS_PER_WAVEFRONT = 32;
#else
constexpr int THREADS_PER_WAVEFRONT = 64;
#endif
// Direction for pad_remap / pad_remap_lse:
//   Remove: padded -> unpadded
//   Add   : unpadded -> padded
enum class PadDirection { Remove, Add };

// kernel to copy q, k, v, o (dq, dk, dv, do) between padded and unpadded layouts.
// each wavefront is in charge of one token index (h*d*sizeof(DataType) bytes copy)
// one workitem (thread) in one wavefront is charge of one element in 32 segment trunk of h*d
template<typename DataType, bool is_ragged, PadDirection dir>
__global__ void pad_remap_kernel(
  // b guaranteed to be correct, extracted from input_cu_seqlens->data.shape[0] - 1
  uint64_t b, uint64_t h, uint64_t s, uint64_t d,
  uint64_t stride_b, uint64_t stride_h, uint64_t stride_s, //stride_d is 1
  DataType* padded_ptr,
  const int32_t* cu_seqlen_ptr, const int32_t* cu_seqlen_padded_ptr,
  DataType* unpadded_ptr){

  int wavefront_idx = (blockIdx.x * blockDim.x + threadIdx.x) / THREADS_PER_WAVEFRONT;
  int workitem_idx = threadIdx.x % THREADS_PER_WAVEFRONT;
  int num_wavefronts = (blockDim.x * gridDim.x) / THREADS_PER_WAVEFRONT;
  int num_total_tokens = cu_seqlen_ptr[b];
  //BSHD SBHD --> THD (BSHD)
  uint64_t stride_total_seqlen = std::min(stride_b, stride_s);
  for(int token_id = wavefront_idx; token_id<num_total_tokens; token_id += num_wavefronts){
    int b_idx = binary_search(token_id, cu_seqlen_ptr, b+1);
    int s_idx = token_id - cu_seqlen_ptr[b_idx];
    DataType* unpadded_cur = nullptr;
    DataType* padded_cur = nullptr;
    if constexpr(is_ragged){
      unpadded_cur = unpadded_ptr + stride_s* token_id;
      padded_cur = padded_ptr + (cu_seqlen_padded_ptr[b_idx] + s_idx)*stride_s;
    }else{
      unpadded_cur = unpadded_ptr + stride_total_seqlen* token_id;
      padded_cur = padded_ptr + (b_idx * stride_b + s_idx*stride_s);
    }
    for(int hd_idx = workitem_idx; hd_idx < h*d; hd_idx+=THREADS_PER_WAVEFRONT){
      int h_idx = hd_idx/d;
      int d_idx = hd_idx%d;
      if constexpr(dir == PadDirection::Add){
        padded_cur[h_idx*stride_h + d_idx] = unpadded_cur[h_idx*stride_h + d_idx];
      }else{
        unpadded_cur[h_idx*stride_h + d_idx] = padded_cur[h_idx*stride_h + d_idx];
      }
    }
  }
}

// kernel launcher for q, k, v, o (dq, dk, dv, do) padded<->unpadded copy
template<PadDirection dir>
void pad_remap(
  DType dtype,
  uint64_t b, uint64_t h, uint64_t s, uint64_t d,
  uint64_t max_tokens,
  bool is_ragged,
  uint64_t stride_b, uint64_t stride_h, uint64_t stride_s, //stride_d is 1
  void* padded_ptr,
  const void* cu_seqlen_ptr, const void* cu_seqlen_padded_ptr,
  void* unpadded_ptr,
  hipStream_t stream){

  // cu_seqlen_padded_ptr can be nullptr
  assert(cu_seqlen_ptr!=nullptr);
  constexpr int THREADS_PER_BLOCK = 256;
  // parallel over h*d dimension
  dim3 block(THREADS_PER_BLOCK);
  dim3 grid(ceil(1.0 * max_tokens * cuda::warp_size()/THREADS_PER_BLOCK));

  TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(dtype, DataType,
    if(is_ragged){
      pad_remap_kernel<DataType, true, dir><<<grid, block, 0, stream>>>(
        b, h, s, d,
        stride_b, stride_h, stride_s,
        static_cast<DataType*>(padded_ptr),
        static_cast<const int32_t*>(cu_seqlen_ptr),
        static_cast<const int32_t*>(cu_seqlen_padded_ptr),
        static_cast<DataType*>(unpadded_ptr));
    }else{
      pad_remap_kernel<DataType, false, dir><<<grid, block, 0, stream>>>(
        b, h, s, d,
        stride_b, stride_h, stride_s,
        static_cast<DataType*>(padded_ptr),
        static_cast<const int32_t*>(cu_seqlen_ptr),
        static_cast<const int32_t*>(cu_seqlen_padded_ptr),
        static_cast<DataType*>(unpadded_ptr));
    });
}

// Cuda kernel to copy softmax lse between padded and unpadded layouts.
// padded layout (selected by is_ragged):
//   is_ragged=false: [b, h, s_q]
//   is_ragged=true : [max_tokens_q with padding, h]
// unpadded layout (selected by token_major):
//   token_major=false: [h, max_tokens_q], as the CK kernels write it
//   token_major=true : [max_tokens_q, h], as the small-seq kernels write it
// One wavefront in charge of one token index (h*sizeof(float) bytes)
// One workitem (thread) in one wavefront is charge of one element in THREADS_PER_WAVE_FRONT(64) segment trunk of h
template<bool is_ragged, PadDirection dir, bool token_major>
__global__ void pad_remap_lse_kernel(
  uint64_t b, uint64_t h, uint64_t s_q,
  uint64_t max_tokens_q,
  float* padded_lse_ptr,
  const int32_t* cu_seqlen_q_ptr, const int32_t* cu_seqlen_q_padded_ptr,
  float* unpadded_lse_ptr){

  int wavefront_idx = (blockIdx.x * blockDim.x + threadIdx.x) / THREADS_PER_WAVEFRONT;
  int workitem_idx = threadIdx.x % THREADS_PER_WAVEFRONT;
  int num_wavefronts = (blockDim.x * gridDim.x) / THREADS_PER_WAVEFRONT;
  // the BSHD small-seq kernels take no sequence lengths and write all b*s_q rows
  constexpr bool dense = token_major && !is_ragged;
  int num_total_tokens = dense ? b*s_q : cu_seqlen_q_ptr[b];

  for(int token_id = wavefront_idx; token_id < num_total_tokens; token_id += num_wavefronts){
    int b_idx, s_idx;
    if constexpr(dense){
      b_idx = token_id / s_q;
      s_idx = token_id % s_q;
    }else{
      b_idx = binary_search(token_id, cu_seqlen_q_ptr, b+1);
      s_idx = token_id - cu_seqlen_q_ptr[b_idx];
    }

    for(int h_idx = workitem_idx; h_idx < h; h_idx += THREADS_PER_WAVEFRONT){
      uint64_t padded_idx;
      if constexpr(is_ragged){
        padded_idx = (cu_seqlen_q_padded_ptr[b_idx]+s_idx)*h + h_idx;
      }else{
        padded_idx = b_idx*h*s_q + h_idx*s_q + s_idx;
      }
      uint64_t unpadded_idx;
      if constexpr(token_major){
        unpadded_idx = token_id*h + h_idx;
      }else{
        unpadded_idx = h_idx * max_tokens_q + token_id;
      }
      if constexpr(dir == PadDirection::Add){
        padded_lse_ptr[padded_idx] = unpadded_lse_ptr[unpadded_idx];
      }else{
        unpadded_lse_ptr[unpadded_idx] = padded_lse_ptr[padded_idx];
      }
    }
  }
}

// kernel launcher for softmax_lse padded<->unpadded copy
template<PadDirection dir, bool token_major = false>
void pad_remap_lse(
  uint64_t b, uint64_t h, uint64_t s_q,
  uint64_t max_tokens_q,
  bool is_ragged,
  void* padded_lse_ptr,
  const void* cu_seqlen_q_ptr, const void* cu_seqlen_q_padded_ptr,
  void* unpadded_lse_ptr,
  hipStream_t stream){

  constexpr int THREADS_PER_BLOCK = 256;
  dim3 block(THREADS_PER_BLOCK);
  dim3 grid(ceil(1.0 * max_tokens_q * cuda::warp_size()/THREADS_PER_BLOCK));
  if(is_ragged){
    pad_remap_lse_kernel<true, dir, token_major><<<grid, block, 0, stream>>>(
      b, h, s_q, max_tokens_q,
      static_cast<float*>(padded_lse_ptr),
      static_cast<const int32_t*>(cu_seqlen_q_ptr),
      static_cast<const int32_t*>(cu_seqlen_q_padded_ptr),
      static_cast<float*>(unpadded_lse_ptr));
  }else{
    pad_remap_lse_kernel<false, dir, token_major><<<grid, block, 0, stream>>>(
      b, h, s_q, max_tokens_q,
      static_cast<float*>(padded_lse_ptr),
      static_cast<const int32_t*>(cu_seqlen_q_ptr),
      static_cast<const int32_t*>(cu_seqlen_q_padded_ptr),
      static_cast<float*>(unpadded_lse_ptr));
  }
}

// fill n floats with -inf (bit pattern 0xFF800000)
void fill_neg_inf(void* ptr, size_t n, cudaStream_t stream){
  NVTE_CHECK_CUDA(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(ptr), 0xFF800000u, n, stream));
}

// actual fwd implementation, calling ck api directly
void fused_attn_ck_fwd_impl(
  uint64_t b, uint64_t h, uint64_t hg, uint64_t s_q, uint64_t s_kv, uint64_t d_qk, uint64_t d_v, uint64_t bias_b, uint64_t bias_h,
  size_t max_tokens_q, size_t max_tokens_kv,
  bool is_training, bool return_max_logit, float scaling_factor, float dropout_probability,
  NVTE_QKV_Layout layout,
  NVTE_Bias_Type bias_type, NVTE_Mask_Type mask_type,
  NVTE_Softmax_Type softmax_type,
  int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  void *devPtrQ, void *devPtrK, void *devPtrV, void* devPtrBias,
  void *devPtrSoftmaxOffset,
  void *devPtrSoftmaxAux, void *devPtrMax, void *devPtrO,
  void* devPtrDropoutSeed, void* devPtrDropoutOffset,
  void* devPtrCuSeqlensQ, void* devPtrCuSeqlensKV,
  void* devPtrSeqOffsetsQ, void* devPtrSeqOffsetsKV,
  void* devPtrDescaleQ, void* devPtrDescaleK, void* devPtrDescaleV,
  DType dtype, DType output_dtype,
  void *workspace, 
  size_t *workspace_size,
  cudaStream_t stream){

  const bool has_sink = softmax_type != NVTE_VANILLA_SOFTMAX;
  const bool nvte_log_ck_config = getenv<bool>("NVTE_LOG_CK_CONFIG");

  // ASM v3 supports neither sink nor the max logit; force CK tile path.
  // This also turns off the native split-KV path, which is only used together with v3.
  bool nvte_ck_uses_fwd_v3 = !has_sink && !return_max_logit && getenv<int>("NVTE_CK_USES_FWD_V3", 1) &&
                             (cuda::sm_arch() != 125 || !cuda::sm_arch_name().starts_with("gfx1250-strict"));
  int nvte_ck_how_v3_bf16_cvt = getenv<int>("NVTE_CK_HOW_V3_BF16_CVT", 1);
  bool nvte_ck_zero_out_pad = getenv<int>("NVTE_CK_ZERO_OUT_PAD", 1);
  NVTE_QKV_Format qkv_format = nvte_get_qkv_format(layout);
  bool is_ragged = qkv_format==NVTE_QKV_Format::NVTE_THD;
  bool is_SBHD = qkv_format==NVTE_QKV_Format::NVTE_SBHD || qkv_format==NVTE_QKV_Format::NVTE_SBHD_2BSHD;
  bool is_BSHD = qkv_format==NVTE_QKV_Format::NVTE_BSHD;

  bool is_padding = is_padding_mask(mask_type);
  bool bshd_to_thd = is_BSHD && is_padding;

  const bool ck_small_seq_enabled =
      is_small_seq_supported_static(dtype, layout, bias_type, mask_type, dropout_probability, s_q,
                                    s_kv, d_qk, d_v, h, hg, softmax_type, window_size_left,
                                    window_size_right, return_max_logit);
  void* ck_smallseq_workspace_prefix = nullptr;

  // extract the qkv and o storage bytes to allocate buffer for padding removing
  // b from cu_seqlen is not the actual storage batch for pad_between_seqs case
  size_t q_storage_bytes = max_tokens_q*h*d_qk*nvte_dtype_size(dtype);
  size_t k_storage_bytes = max_tokens_kv*hg*d_qk*nvte_dtype_size(dtype);
  size_t v_storage_bytes = max_tokens_kv*hg*d_v*nvte_dtype_size(dtype);
  size_t o_storage_bytes = max_tokens_q*h*d_v*nvte_dtype_size(output_dtype);

  // Reserve workspace chunks. Same allocation sequence runs in sizing mode
  // (planner returns nullptr, accumulates total) and execution mode.
  WorkspacePlanner planner(workspace);
  // A real FP8 launch must carry the inverse scale with each input. Workspace
  // sizing passes null tensors, so that pass does not require scales.
  if(dtype == DType::kFloat8E4M3 && !planner.is_sizing()){
    NVTE_CHECK(devPtrDescaleQ != nullptr && devPtrDescaleK != nullptr &&
                   devPtrDescaleV != nullptr,
               "AITER FP8 ASM fused attention requires one FP32 scale_inv for each of Q, K, and V.");
  }

  if(ck_small_seq_enabled && is_ragged) {
    ck_smallseq_workspace_prefix =
        planner.allocate(ck_fused_attn::small_seq_thd_extra_workspace_bytes());
  }

  void* devPtrAlibiSlope = nullptr;
  if(bias_type == NVTE_Bias_Type::NVTE_ALIBI){
    // ck requires an alibi slope array even if in standard (vanilla) mode
    devPtrAlibiSlope = planner.allocate(h*sizeof(float));
  }

  void* devPtrSoftmaxLSEWithoutPadding = nullptr;
  if((is_SBHD && is_padding) || bshd_to_thd || is_ragged || ck_small_seq_enabled){
    devPtrSoftmaxLSEWithoutPadding = planner.allocate(h*max_tokens_q*sizeof(float));
  }
  // the max logit has the lse layout, so the group mode paths need the same scratch and remap
  void* devPtrMaxWithoutPadding = nullptr;
  if(return_max_logit && ((is_SBHD && is_padding) || bshd_to_thd || is_ragged)){
    devPtrMaxWithoutPadding = planner.allocate(h*max_tokens_q*sizeof(float));
  }

  void* devPtrQWithoutPadding = nullptr;
  void* devPtrKWithoutPadding = nullptr;
  void* devPtrVWithoutPadding = nullptr;
  void* devPtrOWithoutPadding = nullptr;
  void* devPtrCuSeqlenPaddedQ = devPtrSeqOffsetsQ;
  void* devPtrCuSeqlenPaddedKV = devPtrSeqOffsetsKV;

  if(is_SBHD && is_padding){
    NVTE_QKV_Layout_Group layout_group = nvte_get_qkv_layout_group(layout);
    if(layout_group==NVTE_QKV_Layout_Group::NVTE_3HD || layout_group==NVTE_QKV_Layout_Group::NVTE_H3D){
      // qkv packed: one combined buffer; carve k/v at the same byte offsets as the input qkv tensor
      void* qkv_buf = planner.allocate(q_storage_bytes + k_storage_bytes + v_storage_bytes);
      devPtrQWithoutPadding = qkv_buf;
      devPtrKWithoutPadding = byte_offset(qkv_buf, byte_diff(devPtrK, devPtrQ));
      devPtrVWithoutPadding = byte_offset(qkv_buf, byte_diff(devPtrV, devPtrQ));
    }else if(layout_group==NVTE_QKV_Layout_Group::NVTE_HD_2HD || layout_group==NVTE_QKV_Layout_Group::NVTE_HD_H2D){
      // kv packed: separate q buffer, combined kv buffer
      devPtrQWithoutPadding = planner.allocate(q_storage_bytes);
      void* kv_buf = planner.allocate(k_storage_bytes + v_storage_bytes);
      devPtrKWithoutPadding = kv_buf;
      devPtrVWithoutPadding = byte_offset(kv_buf, byte_diff(devPtrV, devPtrK));
    }else{
      // qkv separated
      devPtrQWithoutPadding = planner.allocate(q_storage_bytes);
      devPtrKWithoutPadding = planner.allocate(k_storage_bytes);
      devPtrVWithoutPadding = planner.allocate(v_storage_bytes);
    }
    devPtrOWithoutPadding = planner.allocate(o_storage_bytes);
  }else if(bshd_to_thd){
    devPtrCuSeqlenPaddedQ = planner.allocate((b+1)*sizeof(int32_t));
    devPtrCuSeqlenPaddedKV = planner.allocate((b+1)*sizeof(int32_t));
  }

  // Common fields filled here; mode-specific fields are overwritten below.
  ck_fused_attn::CKAttnFwdArgs ck_args;
  ck_args.dtype = nvte_to_ck_dtype(dtype);
  ck_args.o_dtype = nvte_to_ck_dtype(output_dtype);
  ck_args.q_descale_ptr = devPtrDescaleQ;
  ck_args.k_descale_ptr = devPtrDescaleK;
  ck_args.v_descale_ptr = devPtrDescaleV;
  ck_args.b = b; ck_args.h = h; ck_args.hg = hg;
  ck_args.s_q = s_q; ck_args.s_kv = s_kv; ck_args.d_qk = d_qk; ck_args.d_v = d_v;
  ck_args.is_training = is_training;
  ck_args.scaling_factor = scaling_factor;
  ck_args.dropout_probability = dropout_probability;
  ck_args.philox_seed_ptr = devPtrDropoutSeed;
  ck_args.philox_offset_ptr = devPtrDropoutOffset;
  ck_args.attn_mask_type = set_ck_mask(mask_type, window_size_left, window_size_right, bottom_right_diagonal);
  ck_args.window_size_left = window_size_left;
  ck_args.window_size_right = window_size_right;
  ck_args.uses_fwd_v3 = nvte_ck_uses_fwd_v3;
  ck_args.how_v3_bf16_cvt = nvte_ck_how_v3_bf16_cvt;
  ck_args.has_sink = has_sink;
  ck_args.sink_ptr = has_sink ? devPtrSoftmaxOffset : nullptr;

  //This condition should match actual if/else conditions for group_mode
  if ((is_SBHD && is_padding) || bshd_to_thd || is_ragged)
  {
    //ptr itself is not needed for nsplit calculation but to properly set is_group_mode
    ck_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
  }

  ck_args.num_splits =
      (ck_args.uses_fwd_v3 && !has_sink && dtype != DType::kFloat8E4M3)
          ? ck_attn_fwd_num_splits(ck_args)
          : 0;
  if (ck_args.num_splits > 0)
  {
    size_t splitkv_workspace_bytes = ck_attn_fwd_workspace_size(ck_args);
    if (splitkv_workspace_bytes > 0) {
      ck_args.splitkv_workspace_ptr = planner.allocate(splitkv_workspace_bytes);
    }
  }

  // Sizing-only path: report and exit before any kernel/memset.
  if(planner.is_sizing()){
    *workspace_size = planner.total();
    if(nvte_log_ck_config){
      std::cout<<std::endl<<"attn_fwd(ck) requested workspace of size "<<*workspace_size<<std::endl;
    }
    return;
  }

  NVTE_CHECK(!has_sink || devPtrSoftmaxOffset != nullptr,
           "softmax_offset is required for non-vanilla softmax");
  NVTE_CHECK(!return_max_logit || devPtrMax != nullptr, "Max is required when return_max_logit is set");

  std::array<uint64_t, 4> q_stride;
  std::array<uint64_t, 4> k_stride;
  std::array<uint64_t, 4> v_stride;
  generateMatrixStrides(b, h, s_q, s_kv, d_qk, q_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_Q_Matrix);
  generateMatrixStrides(b, hg, s_q, s_kv, d_qk, k_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_K_Matrix);
  generateMatrixStrides(b, hg, s_q, s_kv, d_v, v_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_V_Matrix);

  std::array<uint64_t, 4> o_stride;
  generateMatrixStrides(b, h, s_q, s_kv, d_v, o_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_O_Matrix);

  // Initialize workspace buffers.
  if(devPtrAlibiSlope){
    dim3 block, grid;
    block.x = 1024;
    grid.x = ceil(h/1024.);
    hipLaunchKernelGGL(generate_alibi_slope, grid, block, 0, stream, h, static_cast<float*>(devPtrAlibiSlope));
  }
  if(bshd_to_thd){
    generate_cu_seqlen_padded(s_q, s_kv, b, devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedKV, stream);
    if(nvte_log_ck_config){
      std::cout << "\nattn_fwd(ck): generating cu_seqlen_padded in BSHD+padding to THD+padding conversion.\n";
    }
  }
  if(is_padding && nvte_ck_zero_out_pad){
    // reset the final results since padded places need to be 0
    NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrO, 0, o_storage_bytes, stream));
  }
  if(devPtrSoftmaxLSEWithoutPadding){
    // ck only writes the lse of the tokens covered by cu_seqlens, but pad_remap_lse below
    // copies the whole padded range back into devPtrSoftmaxAux. Prefill the buffer with
    // 0xF0 (a large negative number, same sentinel the framework layers use) so that the
    // padded rows end up with a well defined -inf like lse instead of stale workspace data.
    // Consumers that combine lse across calls, e.g. the jax ring attention softmax
    // correction, produce NaNs when they read that garbage.
    NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrSoftmaxLSEWithoutPadding, 0xF0, h*max_tokens_q*sizeof(float), stream));
  }
  if(return_max_logit){
    // Rows that ck does not write (padding) must not contribute to the max: use -inf. In batch
    // mode ck writes every row and the BSHD->THD remap copies every row back, but the SBHD+padding
    // remap copies only the valid tokens and THD leaves the rows past the last sequence.
    if((is_SBHD && is_padding) || is_ragged){
      fill_neg_inf(devPtrMax, is_ragged ? max_tokens_q*h : b*h*s_q, stream);
    }
    if(devPtrMaxWithoutPadding){
      fill_neg_inf(devPtrMaxWithoutPadding, h*max_tokens_q, stream);
    }
  }

  if (nvte_log_ck_config) {
    std::cout<<std::endl<<"attn_fwd(ck): ";
    std::cout<<"layout: "<<layout<<", ";
    std::cout<<"max_tokens_q: "<<max_tokens_q<<", ";
    std::cout<<"max_tokens_kv: "<<max_tokens_kv<<", ";
    std::cout<<"is_ragged: "<<is_ragged<<", ";
    std::cout<<"is_padding: "<<is_padding<<", ";
    std::cout<<"is_SBHD: "<<is_SBHD<<", ";
    std::cout<<"is_BSHD: "<<is_BSHD<<", ";
    std::cout<<"bshd_to_thd: "<<bshd_to_thd<<", ";
    std::cout<<"q_shape: ("<<b<<", "<<h<<", "<<s_q<<", "<<d_qk<<"), ";
    std::cout<<"q_stride: ("<<q_stride[0]<<", "<<q_stride[1]<<", "<<q_stride[2]<<", "<<q_stride[3]<<"), ";
    std::cout<<"k_shape: ("<<b<<", "<<hg<<", "<<s_kv<<", "<<d_qk<<"), ";
    std::cout<<"k_stride: ("<<k_stride[0]<<", "<<k_stride[1]<<", "<<k_stride[2]<<", "<<k_stride[3]<<"), ";
    std::cout<<"v_shape: ("<<b<<", "<<hg<<", "<<s_kv<<", "<<d_v<<"), ";
    std::cout<<"v_stride: ("<<v_stride[0]<<", "<<v_stride[1]<<", "<<v_stride[2]<<", "<<v_stride[3]<<"), ";
    std::cout<<"o_shape: ("<<b<<", "<<h<<", "<<s_q<<", "<<d_v<<"), ";
    std::cout<<"o_stride: ("<<o_stride[0]<<", "<<o_stride[1]<<", "<<o_stride[2]<<", "<<o_stride[3]<<"), ";
    std::cout<<"scaling_factor: "<<scaling_factor<<", ";
    if(is_ragged){
      std::cout<<"M_shape: ("<<h<<", "<<max_tokens_q<<"), ";
      std::cout<<"M_stride: ("<<max_tokens_q<<", "<<1<<"), ";
    }else{
      std::cout<<"M_shape: ("<<b<<", "<<h<<", "<<s_q<<"), ";
      std::cout<<"M_stride: ("<<h*s_q<<", "<<s_q<<", "<<1<<"), ";
    }
    std::cout<<"is_training: "<<is_training<<", ";
    std::cout<<"dropout_p: "<<dropout_probability<<", ";
    std::cout<<"philox_seed_ptr: "<<devPtrDropoutSeed<<", philox_offset_ptr: "<<devPtrDropoutOffset<<", ";
    std::cout<<"bias_type: "<<bias_type<<", ";
    std::cout<<"(bias_b, bias_h): ("<<bias_b<<", "<<bias_h<<"), ";
    std::cout<<"mask_type: "<<mask_type<<", ";
    std::cout<<"window_size: ("<<window_size_left<<", "<<window_size_right<<")"<<", ";
    std::cout<<"nvte_ck_uses_fwd_v3: "<<nvte_ck_uses_fwd_v3<<", ";
    std::cout<<"num_splits: "<<ck_args.num_splits<<", ";
    std::cout<<"has_sink: "<<has_sink<<", ";
    std::cout<<"sink_ptr: "<<(has_sink ? devPtrSoftmaxOffset : nullptr)<<", ";
    std::cout<<"return_max_logit: "<<return_max_logit<<std::endl;
  }

  // ---------------------------------------------------------------------------
  // CK small-seq forward (NVTE_FUSED_ATTN_CK_SMALLSEQ). Entered only when
  // ck_small_seq_enabled (env, gfx942/950, and is_small_seq_supported_static).
  //
  // BSHD (is_BSHD): uniform s_q in [2, 17], ck_attn_smallseq_fwd_bshd on Q/K/V/O;
  //   LSE [tokens,h] -> pad_remap_lse -> devPtrSoftmaxAux [b,h,s].
  //
  // THD (is_ragged): probe runtime max seqlen via cu_seqlens; if <= 17,
  //   ck_attn_smallseq_fwd_thd with cu_seqlens; LSE [tokens,h] -> pad_remap_lse -> devPtrSoftmaxAux [tokens,h].
  //
  // ---------------------------------------------------------------------------
  if(ck_small_seq_enabled) {
    if(is_BSHD) {
      if(nvte_log_ck_config) {
        std::cout << std::endl << "attn_fwd(ck small-seq, BSHD self-attn)"
                  << std::endl;
      }
      ck_fused_attn::ck_attn_smallseq_fwd_bshd(
          b, h, s_q, s_kv, d_qk, scaling_factor, devPtrQ, devPtrK, devPtrV, devPtrO,
          devPtrSoftmaxLSEWithoutPadding, nvte_to_ck_dtype(dtype), stream);
      pad_remap_lse<PadDirection::Add, true>(b, h, s_q, max_tokens_q, false, devPtrSoftmaxAux,
                                             devPtrCuSeqlensQ, devPtrSeqOffsetsQ,
                                             devPtrSoftmaxLSEWithoutPadding, stream);
      return;
    } else {
      void* max_seqlen_workspace_q = ck_smallseq_workspace_prefix;
      void* max_seqlen_workspace_kv =
          static_cast<void*>(static_cast<int8_t*>(ck_smallseq_workspace_prefix) + sizeof(uint64_t));
      const size_t runtime_max_seqlen_q = static_cast<size_t>(ck_fused_attn::get_runtime_max_seqlen(
          b, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, max_seqlen_workspace_q, stream));
      const size_t runtime_max_seqlen_kv = static_cast<size_t>(ck_fused_attn::get_runtime_max_seqlen(
          b, devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV, max_seqlen_workspace_kv, stream));
      const bool run_smallseq =
          is_small_seq_supported_runtime(runtime_max_seqlen_q, runtime_max_seqlen_kv);
      if(nvte_log_ck_config) {
        std::cout << std::endl << "attn_fwd(ck small-seq, THD): runtime_max_seqlen_q: "
                  << runtime_max_seqlen_q << ", runtime_max_seqlen_kv: " << runtime_max_seqlen_kv
                  << ", flow: " << (run_smallseq ? "ck-smallseq" : "regular ck/aiter") << std::endl;
      }

      if(run_smallseq) {
        ck_fused_attn::ck_attn_smallseq_fwd_thd(
            b, h, d_qk, max_tokens_q, max_tokens_kv, scaling_factor, devPtrQ, devPtrK, devPtrV,
            devPtrO, devPtrSoftmaxLSEWithoutPadding, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ,
            devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV, nvte_to_ck_dtype(dtype), stream);
        pad_remap_lse<PadDirection::Add, true>(b, h, s_q, max_tokens_q, true, devPtrSoftmaxAux,
                                               devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedQ,
                                               devPtrSoftmaxLSEWithoutPadding, stream);
        return;
      }
    }
  }

  if(is_SBHD && is_padding){
    // remove padding for q, k, v
    pad_remap<PadDirection::Remove>(dtype, b, h, s_q, d_qk, max_tokens_q, false, q_stride[0], q_stride[1], q_stride[2], devPtrQ, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, devPtrQWithoutPadding, stream);
    pad_remap<PadDirection::Remove>(dtype, b, hg, s_kv, d_qk, max_tokens_kv, false, k_stride[0], k_stride[1], k_stride[2], devPtrK, devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV, devPtrKWithoutPadding, stream);
    pad_remap<PadDirection::Remove>(dtype, b, hg, s_kv, d_v, max_tokens_kv, false, v_stride[0], v_stride[1], v_stride[2], devPtrV, devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV, devPtrVWithoutPadding, stream);
    // call varlen api using without_padding ptrs
    // for BSHD/SBHD, after padding removal, THD require stride_s update
    ck_args.max_tokens_q = max_tokens_q;
    ck_args.q_ptr = devPtrQWithoutPadding;
    ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[0];
    ck_args.k_ptr = devPtrKWithoutPadding;
    ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = std::min(k_stride[0], k_stride[2]);
    ck_args.v_ptr = devPtrVWithoutPadding;
    ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = std::min(v_stride[0], v_stride[2]);
    ck_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
    ck_args.cu_seqlen_kv_ptr = devPtrCuSeqlensKV;
    ck_args.o_ptr = devPtrOWithoutPadding;
    ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[0];
    ck_args.lse_ptr = devPtrSoftmaxLSEWithoutPadding;
    ck_args.max_ptr = devPtrMaxWithoutPadding;
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_fwd(ck_args, stream));
    // add padding for o and softmax_lse
    pad_remap<PadDirection::Add>(dtype, b, h, s_q, d_v, max_tokens_q, false, o_stride[0], o_stride[1], o_stride[2], devPtrO, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, devPtrOWithoutPadding, stream);
    pad_remap_lse<PadDirection::Add>(b, h, s_q, max_tokens_q, false, devPtrSoftmaxAux, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, devPtrSoftmaxLSEWithoutPadding, stream);
    if(return_max_logit){
      pad_remap_lse<PadDirection::Add>(b, h, s_q, max_tokens_q, false, devPtrMax, devPtrCuSeqlensQ,
                                       devPtrCuSeqlenPaddedQ, devPtrMaxWithoutPadding, stream);
    }
  }else if(bshd_to_thd || is_ragged){
    ck_args.max_tokens_q = max_tokens_q;
    ck_args.q_ptr = devPtrQ;
    ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[2];
    ck_args.k_ptr = devPtrK;
    ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = k_stride[2];
    ck_args.v_ptr = devPtrV;
    ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = v_stride[2];
    ck_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
    ck_args.cu_seqlen_kv_ptr = devPtrCuSeqlensKV;
    ck_args.cu_seqlen_q_padded_ptr = devPtrCuSeqlenPaddedQ;
    ck_args.cu_seqlen_kv_padded_ptr = devPtrCuSeqlenPaddedKV;
    ck_args.o_ptr = devPtrO;
    ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[2];
    ck_args.lse_ptr = devPtrSoftmaxLSEWithoutPadding;
    ck_args.max_ptr = devPtrMaxWithoutPadding;
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_fwd(ck_args, stream));
    // aiter asm output softmax_lse with padding
    pad_remap_lse<PadDirection::Add>(b, h, s_q, max_tokens_q, is_ragged, devPtrSoftmaxAux, devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedQ, devPtrSoftmaxLSEWithoutPadding, stream);
    if(return_max_logit){
      pad_remap_lse<PadDirection::Add>(b, h, s_q, max_tokens_q, is_ragged, devPtrMax, devPtrCuSeqlenPaddedQ,
                                       devPtrCuSeqlenPaddedQ, devPtrMaxWithoutPadding, stream);
    }
  }else{
    ck_args.bias_b = bias_b; ck_args.bias_h = bias_h;
    ck_args.q_ptr = devPtrQ;
    ck_args.stride_b_q = q_stride[0]; ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[2];
    ck_args.k_ptr = devPtrK;
    ck_args.stride_b_k = k_stride[0]; ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = k_stride[2];
    ck_args.v_ptr = devPtrV;
    ck_args.stride_b_v = v_stride[0]; ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = v_stride[2];
    ck_args.bias_ptr = devPtrBias;
    ck_args.alibi_slope_ptr = devPtrAlibiSlope;
    ck_args.attn_bias_type = nvte_to_ck_bias_type(bias_type);
    ck_args.o_ptr = devPtrO;
    ck_args.stride_b_o = o_stride[0]; ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[2];
    ck_args.lse_ptr = devPtrSoftmaxAux;
    ck_args.max_ptr = return_max_logit ? devPtrMax : nullptr;
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_fwd(ck_args, stream));
  }
}

void fused_attn_ck_bwd_impl(
  uint64_t b, uint64_t h, uint64_t hg, uint64_t s_q, uint64_t s_kv, uint64_t d_qk, uint64_t d_v, uint64_t bias_b, uint64_t bias_h,
  size_t max_tokens_q, size_t max_tokens_kv,
  float scaling_factor, float dropout_probability, 
  NVTE_QKV_Layout layout,
  NVTE_Bias_Type bias_type, NVTE_Mask_Type mask_type,
  NVTE_Softmax_Type softmax_type,
  int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  bool deterministic,
  void* devPtrQ, void* devPtrK, void* devPtrV,
  void* devPtrO, void* devPtrSoftmaxAux, void* devPtrBias,
  void* devPtrSoftmaxOffset,
  void* devPtrdQ, void* devPtrdK, void* devPtrdV, 
  void* devPtrdO, 
  void* devPtrdBias,
  void* devPtrDSoftmaxOffset,
  void* devPtrDropoutSeed, 
  void* devPtrDropoutOffset,
  void* devPtrCuSeqlensQ, void* devPtrCuSeqlensKV,
  void* devPtrSeqOffsetsQ, void* devPtrSeqOffsetsKV,
  DType dtype,
  void *workspace,
  size_t *workspace_size,
  cudaStream_t stream) {
  
  const bool has_sink = softmax_type != NVTE_VANILLA_SOFTMAX;
  const bool nvte_log_ck_config = getenv<bool>("NVTE_LOG_CK_CONFIG");
  // bwd v3 is optional by enabling the following envs
  // default values follows the ck example setting
  // ASM v3 bwd does not compute the sink gradient; force the CK tile path so
  // has_sink users still get a correct (if slower) d_sink, mirroring the fwd
  // ASM v3 sink guard above.
  bool nvte_ck_uses_bwd_v3 = !has_sink && getenv<int>("NVTE_CK_USES_BWD_V3", 1) &&
                             (cuda::sm_arch() != 125 || !cuda::sm_arch_name().starts_with("gfx1250-strict"));
  bool nvte_ck_is_v3_atomic_fp32 = getenv<int>("NVTE_CK_IS_V3_ATOMIC_FP32", 1);
  int nvte_ck_how_v3_bf16_cvt = getenv<int>("NVTE_CK_HOW_V3_BF16_CVT", 1);

  bool is_mqa_gqa = (h > hg);

  NVTE_QKV_Format qkv_format = nvte_get_qkv_format(layout);
  bool is_ragged = qkv_format==NVTE_QKV_Format::NVTE_THD;
  bool is_SBHD = qkv_format==NVTE_QKV_Format::NVTE_SBHD || qkv_format==NVTE_QKV_Format::NVTE_SBHD_2BSHD;
  bool is_BSHD = qkv_format==NVTE_QKV_Format::NVTE_BSHD;
  bool is_padding = is_padding_mask(mask_type);
  bool bshd_to_thd = is_BSHD && is_padding;
  NVTE_QKV_Layout_Group layout_group = nvte_get_qkv_layout_group(layout);

  // The backward does not know whether the forward returned the max logit. It need not: every
  // ck forward saves the LSE in the layout the small-seq backward reads.
  const bool ck_small_seq_enabled =
      is_small_seq_supported_static(dtype, layout, bias_type, mask_type, dropout_probability, s_q,
                                    s_kv, d_qk, d_v, h, hg, softmax_type, window_size_left,
                                    window_size_right, false);
  void* ck_smallseq_workspace_prefix = nullptr;

  // extract the qkv and o storage bytes to allocate buffer for padding removing
  // b from cu_seqlen is not the actual storage batch for pad_between_seqs case
  size_t q_storage_bytes = max_tokens_q*h*d_qk*nvte_dtype_size(dtype);
  size_t k_storage_bytes = max_tokens_kv*hg*d_qk*nvte_dtype_size(dtype);
  size_t v_storage_bytes = max_tokens_kv*hg*d_v*nvte_dtype_size(dtype);
  size_t o_storage_bytes = max_tokens_q*h*d_v*nvte_dtype_size(dtype);

  // Reserve workspace chunks. Same allocation sequence runs in sizing mode
  // (planner returns nullptr, accumulates total) and execution mode.
  WorkspacePlanner planner(workspace);

  if(ck_small_seq_enabled && is_ragged) {
    ck_smallseq_workspace_prefix =
        planner.allocate(ck_fused_attn::small_seq_thd_extra_workspace_bytes());
  }

  // First h*max_tokens_q*sizeof(float) is the lse-d buffer (passed as softmax_lsed)
  void* lse_workspace = planner.allocate(h*max_tokens_q*sizeof(float));

  // Reserve AOT scratch for AITER's internal bwd workspace (launcher metadata +
  // dq_acc accumulator), carved by ck_attn_bwd's workspace_alloc callback instead
  // of allocated per call. The size is a pure host-side query; the full ck_args
  // built below (execution pass only) carries the pointer into the dispatch, so
  // assemble just the trait-bearing fields here.
  ck_fused_attn::CkAttnBwdArgs ws_size_args;
  ws_size_args.dtype = nvte_to_ck_dtype(dtype);
  ws_size_args.b = b; ws_size_args.h = h; ws_size_args.hg = hg;
  ws_size_args.s_q = s_q; ws_size_args.s_kv = s_kv; ws_size_args.d_qk = d_qk; ws_size_args.d_v = d_v;
  ws_size_args.max_tokens_q = max_tokens_q; ws_size_args.max_tokens_kv = max_tokens_kv;
  ws_size_args.attn_mask_type = set_ck_mask(mask_type, window_size_left, window_size_right, bottom_right_diagonal);
  ws_size_args.dropout_probability = dropout_probability;
  ws_size_args.deterministic = deterministic;
  ws_size_args.uses_bwd_v3 = nvte_ck_uses_bwd_v3;
  ws_size_args.is_v3_atomic_fp32 = nvte_ck_is_v3_atomic_fp32;
  ws_size_args.how_v3_bf16_cvt = nvte_ck_how_v3_bf16_cvt;
  ws_size_args.dbias_ptr = devPtrdBias;
  if((is_SBHD && is_padding) || bshd_to_thd || is_ragged){
    // group mode: a non-null cu_seqlen flips is_group_mode(); bias is forced off
    ws_size_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
  }else{
    // batch mode: bias shape feeds the trait/workspace sizing
    ws_size_args.attn_bias_type = nvte_to_ck_bias_type(bias_type);
    ws_size_args.bias_b = bias_b; ws_size_args.bias_h = bias_h;
  }
  const size_t aiter_workspace_bytes = ck_fused_attn::ck_attn_bwd_workspace_size(ws_size_args);
  void* aiter_workspace = planner.allocate(aiter_workspace_bytes);

  void* dk_expanded_ptr = nullptr;
  void* dv_expanded_ptr = nullptr;
  std::array<uint64_t, 4> dk_expanded_stride;
  std::array<uint64_t, 4> dv_expanded_stride;
  if(is_mqa_gqa){
    // generate kv expanded stride as if h_kv = h_q
    generateMatrixStrides(b, h, s_q, s_kv, d_qk, dk_expanded_stride.data(),
                          layout, NVTE_QKV_Matrix::NVTE_K_Matrix);
    generateMatrixStrides(b, h, s_q, s_kv, d_v, dv_expanded_stride.data(),
                          layout, NVTE_QKV_Matrix::NVTE_V_Matrix);

    // dk_expanded and dv_expanded share one combined buffer; carve dv at the
    // same byte offset as the input v relative to k
    void* dkv_expanded_buf = planner.allocate(max_tokens_kv*h*(d_qk+d_v)*nvte_dtype_size(dtype));
    dk_expanded_ptr = dkv_expanded_buf;
    if(layout_group == NVTE_QKV_Layout_Group::NVTE_HD_2HD){
      dv_expanded_ptr = byte_offset(dkv_expanded_buf, nvte_dtype_size(dtype)*h*d_qk);
    } else if(layout_group == NVTE_QKV_Layout_Group::NVTE_HD_H2D){
      dv_expanded_ptr = byte_offset(dkv_expanded_buf, nvte_dtype_size(dtype)*d_qk);
    } else if(layout_group == NVTE_QKV_Layout_Group::NVTE_HD_HD_HD){
      dv_expanded_ptr = byte_offset(dkv_expanded_buf, nvte_dtype_size(dtype)*max_tokens_kv*h*d_qk);
    } else{
      NVTE_ERROR("NVTE_3HD NVTE_H3D should have h=hg.");
    }
  }

  void* devPtrAlibiSlope = nullptr;
  void* dbias_expanded_ptr = nullptr;
  if(bias_type == NVTE_Bias_Type::NVTE_ALIBI){
    // ck requires an alibi slope array even if in standard (vanilla) mode
    devPtrAlibiSlope = planner.allocate(h*sizeof(float));
  }else if(bias_type==NVTE_Bias_Type::NVTE_POST_SCALE_BIAS){
    if(bias_b!=b || bias_h!= h){
      // ck requires a buffer dbias_expanded of size BHSS if bias is not BHSS
      dbias_expanded_ptr = planner.allocate(b*h*s_q*s_kv*nvte_dtype_size(dtype));
    }
  }

  void* devPtrSoftmaxLSEWithoutPadding = nullptr;
  void* devPtrQWithoutPadding = nullptr;
  void* devPtrKWithoutPadding = nullptr;
  void* devPtrVWithoutPadding = nullptr;
  void* devPtrOWithoutPadding = nullptr;
  void* devPtrdOWithoutPadding = nullptr;
  void* devPtrdQWithoutPadding = nullptr;
  void* devPtrdKWithoutPadding = nullptr;
  void* devPtrdVWithoutPadding = nullptr;
  void* devPtrCuSeqlenPaddedQ = devPtrSeqOffsetsQ;
  void* devPtrCuSeqlenPaddedKV = devPtrSeqOffsetsKV;

  if((is_SBHD && is_padding) || bshd_to_thd || is_ragged || ck_small_seq_enabled){
    devPtrSoftmaxLSEWithoutPadding = planner.allocate(h*max_tokens_q*sizeof(float));
  }
  if(is_SBHD && is_padding){
    // qkv inputs without padding
    if(layout_group==NVTE_QKV_Layout_Group::NVTE_3HD || layout_group==NVTE_QKV_Layout_Group::NVTE_H3D){
      void* qkv_buf = planner.allocate(q_storage_bytes + k_storage_bytes + v_storage_bytes);
      devPtrQWithoutPadding = qkv_buf;
      devPtrKWithoutPadding = byte_offset(qkv_buf, byte_diff(devPtrK, devPtrQ));
      devPtrVWithoutPadding = byte_offset(qkv_buf, byte_diff(devPtrV, devPtrQ));
    }else if(layout_group==NVTE_QKV_Layout_Group::NVTE_HD_2HD || layout_group==NVTE_QKV_Layout_Group::NVTE_HD_H2D){
      devPtrQWithoutPadding = planner.allocate(q_storage_bytes);
      void* kv_buf = planner.allocate(k_storage_bytes + v_storage_bytes);
      devPtrKWithoutPadding = kv_buf;
      devPtrVWithoutPadding = byte_offset(kv_buf, byte_diff(devPtrV, devPtrK));
    }else{
      devPtrQWithoutPadding = planner.allocate(q_storage_bytes);
      devPtrKWithoutPadding = planner.allocate(k_storage_bytes);
      devPtrVWithoutPadding = planner.allocate(v_storage_bytes);
    }
    // o, do without padding
    devPtrOWithoutPadding = planner.allocate(o_storage_bytes);
    devPtrdOWithoutPadding = planner.allocate(o_storage_bytes);
    // dq, dk, dv outputs without padding (same layout-dependent carving as inputs)
    if(layout_group==NVTE_QKV_Layout_Group::NVTE_3HD || layout_group==NVTE_QKV_Layout_Group::NVTE_H3D){
      void* dqkv_buf = planner.allocate(q_storage_bytes + k_storage_bytes + v_storage_bytes);
      devPtrdQWithoutPadding = dqkv_buf;
      devPtrdKWithoutPadding = byte_offset(dqkv_buf, byte_diff(devPtrK, devPtrQ));
      devPtrdVWithoutPadding = byte_offset(dqkv_buf, byte_diff(devPtrV, devPtrQ));
    }else if(layout_group==NVTE_QKV_Layout_Group::NVTE_HD_2HD || layout_group==NVTE_QKV_Layout_Group::NVTE_HD_H2D){
      devPtrdQWithoutPadding = planner.allocate(q_storage_bytes);
      void* dkv_buf = planner.allocate(k_storage_bytes + v_storage_bytes);
      devPtrdKWithoutPadding = dkv_buf;
      devPtrdVWithoutPadding = byte_offset(dkv_buf, byte_diff(devPtrV, devPtrK));
    }else{
      devPtrdQWithoutPadding = planner.allocate(q_storage_bytes);
      devPtrdKWithoutPadding = planner.allocate(k_storage_bytes);
      devPtrdVWithoutPadding = planner.allocate(v_storage_bytes);
    }
  }else if(bshd_to_thd){
    devPtrCuSeqlenPaddedQ = planner.allocate((b+1)*sizeof(int32_t));
    devPtrCuSeqlenPaddedKV = planner.allocate((b+1)*sizeof(int32_t));
  }

  // Sizing-only path: report and exit before any kernel/memset.
  if(planner.is_sizing()){
    *workspace_size = planner.total();
    if(nvte_log_ck_config){
      if(is_SBHD && is_padding){
        std::cout<<std::endl<<"attn_bwd(ck) need padding/unpadding workaround"<<std::endl;
      }
      std::cout<<std::endl<<"attn_bwd(ck) requested workspace of size "<<*workspace_size<<std::endl;
    }
    return;
  }

  std::array<uint64_t, 4> q_stride;
  std::array<uint64_t, 4> k_stride;
  std::array<uint64_t, 4> v_stride;
  std::array<uint64_t, 4> o_stride;
  generateMatrixStrides(b, h, s_q, s_kv, d_qk, q_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_Q_Matrix);
  generateMatrixStrides(b, hg, s_q, s_kv, d_qk, k_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_K_Matrix);
  generateMatrixStrides(b, hg, s_q, s_kv, d_v, v_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_V_Matrix);
  generateMatrixStrides(b, h, s_q, s_kv, d_v, o_stride.data(),
                        layout, NVTE_QKV_Matrix::NVTE_O_Matrix);

  //q and o are having the same seqlen but o has the same head_dim with v
  //k and v are having the same seqlen but k has the same head_dim with q
  //x and dx are having the same shape and stride

  // Initialize user-output dq/dk/dv buffers (CK uses atomic ops on dq, and the small-seq backward
  // skips sequences without keys, leaving their dQ rows to this memset).
  //TODO: remove the memset after ck fixes the atomic operations, but keep zeroing dq for the small-seq path
  if((layout_group == NVTE_QKV_Layout_Group::NVTE_3HD) || (layout_group == NVTE_QKV_Layout_Group::NVTE_H3D)){
    NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdQ, 0, q_storage_bytes + k_storage_bytes+ v_storage_bytes, stream));
  }else{
    NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdQ, 0, q_storage_bytes, stream));
    if(is_padding){
      if(layout_group==NVTE_QKV_Layout_Group::NVTE_HD_2HD ||layout_group==NVTE_QKV_Layout_Group::NVTE_HD_H2D){
        NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdK, 0, k_storage_bytes + v_storage_bytes, stream));
      }else{
        NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdK, 0, k_storage_bytes, stream));
        NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdV, 0, v_storage_bytes, stream));
      }
    }
  }

  // Initialize workspace buffers.
  if(has_sink){
    // CK accumulates the sink gradient via atomicAdd (one scalar per head); requires zeroing
    NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrDSoftmaxOffset, 0, sizeof(float)*h, stream));
  }
  // dk_expanded/dv_expanded scratch is written only for valid KV rows by the GQA
  // main kernel, but the post-dispatch reduction reads every row; pre-zero so
  // masked/padded rows don't feed uninitialized workspace into dk/dv (-> NaN).
  if(dk_expanded_ptr){
    NVTE_CHECK_CUDA(cudaMemsetAsync(dk_expanded_ptr, 0,
        max_tokens_kv*h*(d_qk+d_v)*nvte_dtype_size(dtype), stream));
  }
  if(devPtrAlibiSlope){
    dim3 block, grid;
    block.x = 1024;
    grid.x = ceil(h/1024.);
    hipLaunchKernelGGL(generate_alibi_slope, grid, block, 0, stream, h, static_cast<float*>(devPtrAlibiSlope));
  }
  if(bias_type==NVTE_Bias_Type::NVTE_POST_SCALE_BIAS && devPtrdBias!=nullptr){
    if(dbias_expanded_ptr){
      // CK requires zeroing dbias_expanded
      NVTE_CHECK_CUDA(cudaMemsetAsync(dbias_expanded_ptr, 0, nvte_dtype_size(dtype)*b*h*s_q*s_kv, stream));
    }else{
      // dbias is BHSS; zero in-place
      NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdBias, 0, nvte_dtype_size(dtype)*bias_b*bias_h*s_q*s_kv, stream));
    }
  }
  if(is_SBHD && is_padding){
    // zero the workspace dqkv buffers (CK atomic ops requirement, mirroring user-output init above)
    if(layout_group==NVTE_QKV_Layout_Group::NVTE_3HD || layout_group==NVTE_QKV_Layout_Group::NVTE_H3D){
      NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdQWithoutPadding, 0, q_storage_bytes + k_storage_bytes + v_storage_bytes, stream));
    }else{
      NVTE_CHECK_CUDA(cudaMemsetAsync(devPtrdQWithoutPadding, 0, q_storage_bytes, stream));
    }
  }
  if(bshd_to_thd){
    generate_cu_seqlen_padded(s_q, s_kv, b, devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedKV, stream);
    if(nvte_log_ck_config){
      std::cout << "\nattn_bwd(ck): generating cu_seqlen_padded in BSHD+padding to THD+padding conversion.\n";
    }
  }

  if (nvte_log_ck_config) {
    std::cout<<std::endl<<"attn_bwd(ck): ";
    std::cout<<"layout: "<<layout<<", ";
    std::cout<<"max_tokens_q: "<<max_tokens_q<<", ";
    std::cout<<"max_tokens_kv: "<<max_tokens_kv<<", ";
    std::cout<<"is_ragged: "<<is_ragged<<", ";
    std::cout<<"is_padding: "<<is_padding<<", ";
    std::cout<<"bshd_to_thd: "<<bshd_to_thd<<", ";
    std::cout<<"q_shape: ("<<b<<", "<<h<<", "<<s_q<<", "<<d_qk<<"), ";
    std::cout<<"q_stride: ("<<q_stride[0]<<", "<<q_stride[1]<<", "<<q_stride[2]<<", "<<q_stride[3]<<"), ";
    std::cout<<"k_shape: ("<<b<<", "<<hg<<", "<<s_kv<<", "<<d_qk<<"), ";
    std::cout<<"k_stride: ("<<k_stride[0]<<", "<<k_stride[1]<<", "<<k_stride[2]<<", "<<k_stride[3]<<"), ";
    std::cout<<"v_shape: ("<<b<<", "<<hg<<", "<<s_kv<<", "<<d_v<<"), ";
    std::cout<<"v_stride: ("<<v_stride[0]<<", "<<v_stride[1]<<", "<<v_stride[2]<<", "<<v_stride[3]<<"), ";
    std::cout<<"o_shape: ("<<b<<", "<<h<<", "<<s_q<<", "<<d_v<<"), ";
    std::cout<<"o_stride: ("<<o_stride[0]<<", "<<o_stride[1]<<", "<<o_stride[2]<<", "<<o_stride[3]<<"), ";
    std::cout<<"scaling_factor: "<<scaling_factor<<", ";
    if(is_ragged){
      std::cout<<"M_shape: ("<<h<<", "<<max_tokens_q<<"), ";
      std::cout<<"M_stride: ("<<max_tokens_q<<", "<<1<<"), ";
    }else{
      std::cout<<"M_shape: ("<<b<<", "<<h<<", "<<s_q<<"), ";
      std::cout<<"M_stride: ("<<h*s_q<<", "<<s_q<<", "<<1<<"), ";
    }
    std::cout<<"dropout_p: "<<dropout_probability<<", ";
    std::cout<<"philox_seed_ptr: "<<devPtrDropoutSeed<<", philox_offset_ptr: "<<devPtrDropoutOffset<<", ";
    std::cout<<"bias_type: "<<bias_type<<", ";
    std::cout<<"(bias_b, bias_h): ("<<bias_b<<", "<<bias_h<<"), ";
    std::cout<<"mask_type: "<<mask_type<<", ";
    std::cout<<"window_size: ("<<window_size_left<<", "<<window_size_right<<"), ";
    std::cout<<"deterministic: "<<deterministic<<", ";
    std::cout<<"nvte_ck_uses_bwd_v3: "<<nvte_ck_uses_bwd_v3<<", ";
    std::cout<<"nvte_ck_is_v3_atomic_fp32: "<<nvte_ck_is_v3_atomic_fp32<<", ";
    std::cout<<"nvte_ck_how_v3_bf16_cvt: "<<nvte_ck_how_v3_bf16_cvt<<", ";
    std::cout<<"has_sink: "<<has_sink<<", ";
    std::cout<<"sink_ptr: "<<(has_sink ? devPtrSoftmaxOffset : nullptr)<<", ";
    std::cout<<"d_sink_ptr: "<<(has_sink ? devPtrDSoftmaxOffset : nullptr)<<std::endl;
  }
  // Common fields filled here; mode-specific fields are overwritten below.
  ck_fused_attn::CkAttnBwdArgs ck_args;
  ck_args.dtype = nvte_to_ck_dtype(dtype);
  ck_args.b = b; ck_args.h = h; ck_args.hg = hg;
  ck_args.s_q = s_q; ck_args.s_kv = s_kv; ck_args.d_qk = d_qk; ck_args.d_v = d_v;
  ck_args.scaling_factor = scaling_factor;
  ck_args.dropout_probability = dropout_probability;
  ck_args.philox_seed_ptr = devPtrDropoutSeed;
  ck_args.philox_offset_ptr = devPtrDropoutOffset;
  ck_args.attn_mask_type = set_ck_mask(mask_type, window_size_left, window_size_right, bottom_right_diagonal);
  ck_args.window_size_left = window_size_left;
  ck_args.window_size_right = window_size_right;
  ck_args.dk_expanded_ptr = dk_expanded_ptr;
  ck_args.dv_expanded_ptr = dv_expanded_ptr;
  ck_args.lse_workspace_ptr = lse_workspace;
  ck_args.aiter_workspace_ptr = aiter_workspace;
  ck_args.aiter_workspace_bytes = aiter_workspace_bytes;
  ck_args.deterministic = deterministic;
  ck_args.uses_bwd_v3 = nvte_ck_uses_bwd_v3;
  ck_args.is_v3_atomic_fp32 = nvte_ck_is_v3_atomic_fp32;
  ck_args.how_v3_bf16_cvt = nvte_ck_how_v3_bf16_cvt;
  ck_args.has_sink = has_sink;
  ck_args.sink_ptr = has_sink ? devPtrSoftmaxOffset : nullptr;
  ck_args.d_sink_ptr = has_sink ? devPtrDSoftmaxOffset : nullptr;

  // ---------------------------------------------------------------------------
  // CK small-seq backward (mirrors forward). 
  // ---------------------------------------------------------------------------
  if(ck_small_seq_enabled) {
    if(is_BSHD) {
      if(nvte_log_ck_config) {
        std::cout << std::endl << "attn_bwd(ck small-seq, BSHD self-attn)"
                  << std::endl;
      }
      pad_remap_lse<PadDirection::Remove, true>(b, h, s_q, max_tokens_q, false, devPtrSoftmaxAux,
                                                devPtrCuSeqlensQ, devPtrSeqOffsetsQ,
                                                devPtrSoftmaxLSEWithoutPadding, stream);
      ck_fused_attn::ck_attn_smallseq_bwd_bshd(
          b, h, s_q, s_kv, d_qk, scaling_factor, devPtrQ, devPtrK, devPtrV, devPtrdO,
          devPtrSoftmaxLSEWithoutPadding, devPtrdQ, devPtrdK, devPtrdV, nvte_to_ck_dtype(dtype),
          stream);
      return;
    } else {
      void* max_seqlen_workspace_q = ck_smallseq_workspace_prefix;
      void* max_seqlen_workspace_kv =
          static_cast<void*>(static_cast<int8_t*>(ck_smallseq_workspace_prefix) + sizeof(uint64_t));
      const size_t runtime_max_seqlen_q = static_cast<size_t>(ck_fused_attn::get_runtime_max_seqlen(
          b, devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, max_seqlen_workspace_q, stream));
      const size_t runtime_max_seqlen_kv = static_cast<size_t>(ck_fused_attn::get_runtime_max_seqlen(
          b, devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV, max_seqlen_workspace_kv, stream));
      const bool run_smallseq =
          is_small_seq_supported_runtime(runtime_max_seqlen_q, runtime_max_seqlen_kv);
      if(nvte_log_ck_config) {
        std::cout << std::endl << "attn_bwd(ck small-seq, THD): runtime_max_seqlen_q: "
                  << runtime_max_seqlen_q << ", runtime_max_seqlen_kv: " << runtime_max_seqlen_kv
                  << ", flow: " << (run_smallseq ? "ck-smallseq" : "regular ck/aiter") << std::endl;
      }

      if(run_smallseq) {
        pad_remap_lse<PadDirection::Remove, true>(b, h, s_q, max_tokens_q, true, devPtrSoftmaxAux,
                                                  devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedQ,
                                                  devPtrSoftmaxLSEWithoutPadding, stream);
        ck_fused_attn::ck_attn_smallseq_bwd_thd(
            b, h, d_qk, max_tokens_q, max_tokens_kv, scaling_factor, devPtrQ, devPtrK, devPtrV,
            devPtrdO, devPtrSoftmaxLSEWithoutPadding, devPtrdQ, devPtrdK, devPtrdV,
            devPtrCuSeqlensQ, devPtrCuSeqlenPaddedQ, devPtrCuSeqlensKV, devPtrCuSeqlenPaddedKV,
            nvte_to_ck_dtype(dtype), stream);
        return;
      }
    }
  }

  if(is_SBHD && is_padding){
    // remove padding for q, k, v, o, do
    pad_remap<PadDirection::Remove>(dtype, b, h, s_q, d_qk, max_tokens_q, false, q_stride[0], q_stride[1], q_stride[2], devPtrQ, devPtrCuSeqlensQ, devPtrSeqOffsetsQ, devPtrQWithoutPadding, stream);
    pad_remap<PadDirection::Remove>(dtype, b, hg, s_kv, d_qk, max_tokens_kv, false, k_stride[0], k_stride[1], k_stride[2], devPtrK, devPtrCuSeqlensKV, devPtrSeqOffsetsKV, devPtrKWithoutPadding, stream);
    pad_remap<PadDirection::Remove>(dtype, b, hg, s_kv, d_v, max_tokens_kv, false, v_stride[0], v_stride[1], v_stride[2], devPtrV, devPtrCuSeqlensKV, devPtrSeqOffsetsKV, devPtrVWithoutPadding, stream);
    // o and do should be of same shape as q
    pad_remap<PadDirection::Remove>(dtype, b, h, s_q, d_v, max_tokens_q, false, o_stride[0], o_stride[1], o_stride[2], devPtrO, devPtrCuSeqlensQ, devPtrSeqOffsetsQ, devPtrOWithoutPadding, stream);
    pad_remap<PadDirection::Remove>(dtype, b, h, s_q, d_v, max_tokens_q, false, o_stride[0], o_stride[1], o_stride[2], devPtrdO, devPtrCuSeqlensQ, devPtrSeqOffsetsQ, devPtrdOWithoutPadding, stream);
    // also remove the padding for softmax lse
    pad_remap_lse<PadDirection::Remove>(b, h, s_q, max_tokens_q, false, devPtrSoftmaxAux, devPtrCuSeqlensQ, devPtrSeqOffsetsQ, devPtrSoftmaxLSEWithoutPadding, stream);
    ck_args.max_tokens_q = max_tokens_q; ck_args.max_tokens_kv = max_tokens_kv;
    ck_args.q_ptr = devPtrQWithoutPadding;
    ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[0];
    ck_args.k_ptr = devPtrKWithoutPadding;
    ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = std::min(k_stride[0], k_stride[2]);
    ck_args.v_ptr = devPtrVWithoutPadding;
    ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = std::min(v_stride[0], v_stride[2]);
    ck_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
    ck_args.cu_seqlen_kv_ptr = devPtrCuSeqlensKV;
    ck_args.o_ptr = devPtrOWithoutPadding;
    ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[0];
    ck_args.lse_ptr = devPtrSoftmaxLSEWithoutPadding;
    // dO and O share the same stride in TE
    ck_args.do_ptr = devPtrdOWithoutPadding;
    ck_args.stride_h_do = o_stride[1]; ck_args.stride_s_do = o_stride[0];
    // dQ/dK/dV share strides with Q/K/V
    ck_args.dq_ptr = devPtrdQWithoutPadding;
    ck_args.stride_h_dq = q_stride[1]; ck_args.stride_s_dq = q_stride[0];
    ck_args.stride_h_dk_expanded = dk_expanded_stride[1];
    ck_args.stride_s_dk_expanded = std::min(dk_expanded_stride[0], dk_expanded_stride[2]);
    ck_args.stride_h_dv_expanded = dv_expanded_stride[1];
    ck_args.stride_s_dv_expanded = std::min(dv_expanded_stride[0], dv_expanded_stride[2]);
    ck_args.dk_ptr = devPtrdKWithoutPadding;
    ck_args.stride_h_dk = k_stride[1]; ck_args.stride_s_dk = std::min(k_stride[0], k_stride[2]);
    ck_args.dv_ptr = devPtrdVWithoutPadding;
    ck_args.stride_h_dv = v_stride[1]; ck_args.stride_s_dv = std::min(v_stride[0], v_stride[2]);
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_bwd(ck_args, stream));
    // add padding for dq, dk, dv
    // dq, dk, dv of same shape as q, k, v
    pad_remap<PadDirection::Add>(dtype, b, h, s_q, d_qk, max_tokens_q, is_ragged, q_stride[0], q_stride[1], q_stride[2], devPtrdQ, devPtrCuSeqlensQ, devPtrSeqOffsetsQ, devPtrdQWithoutPadding, stream);
    pad_remap<PadDirection::Add>(dtype, b, hg, s_kv, d_qk, max_tokens_kv, is_ragged, k_stride[0], k_stride[1], k_stride[2], devPtrdK, devPtrCuSeqlensKV, devPtrSeqOffsetsKV, devPtrdKWithoutPadding, stream);
    pad_remap<PadDirection::Add>(dtype, b, hg, s_kv, d_v, max_tokens_kv, is_ragged, v_stride[0], v_stride[1], v_stride[2], devPtrdV, devPtrCuSeqlensKV, devPtrSeqOffsetsKV, devPtrdVWithoutPadding, stream);
  }else if(bshd_to_thd || is_ragged){
    pad_remap_lse<PadDirection::Remove>(b, h, s_q, max_tokens_q, is_ragged, devPtrSoftmaxAux, devPtrCuSeqlenPaddedQ, devPtrCuSeqlenPaddedQ, devPtrSoftmaxLSEWithoutPadding, stream);
    ck_args.max_tokens_q = max_tokens_q; ck_args.max_tokens_kv = max_tokens_kv;
    ck_args.q_ptr = devPtrQ;
    ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[2];
    ck_args.k_ptr = devPtrK;
    ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = k_stride[2];
    ck_args.v_ptr = devPtrV;
    ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = v_stride[2];
    ck_args.cu_seqlen_q_ptr = devPtrCuSeqlensQ;
    ck_args.cu_seqlen_kv_ptr = devPtrCuSeqlensKV;
    ck_args.cu_seqlen_q_padded_ptr = devPtrCuSeqlenPaddedQ;
    ck_args.cu_seqlen_kv_padded_ptr = devPtrCuSeqlenPaddedKV;
    ck_args.o_ptr = devPtrO;
    ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[2];
    ck_args.lse_ptr = devPtrSoftmaxLSEWithoutPadding;
    // dO and O share the same stride
    ck_args.do_ptr = devPtrdO;
    ck_args.stride_h_do = o_stride[1]; ck_args.stride_s_do = o_stride[2];
    ck_args.dq_ptr = devPtrdQ;
    ck_args.stride_h_dq = q_stride[1]; ck_args.stride_s_dq = q_stride[2];
    ck_args.stride_h_dk_expanded = dk_expanded_stride[1]; ck_args.stride_s_dk_expanded = dk_expanded_stride[2];
    ck_args.stride_h_dv_expanded = dv_expanded_stride[1]; ck_args.stride_s_dv_expanded = dv_expanded_stride[2];
    ck_args.dk_ptr = devPtrdK;
    ck_args.stride_h_dk = k_stride[1]; ck_args.stride_s_dk = k_stride[2];
    ck_args.dv_ptr = devPtrdV;
    ck_args.stride_h_dv = v_stride[1]; ck_args.stride_s_dv = v_stride[2];
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_bwd(ck_args, stream));
  }else{
    ck_args.bias_b = bias_b; ck_args.bias_h = bias_h;
    ck_args.q_ptr = devPtrQ;
    ck_args.stride_b_q = q_stride[0]; ck_args.stride_h_q = q_stride[1]; ck_args.stride_s_q = q_stride[2];
    ck_args.k_ptr = devPtrK;
    ck_args.stride_b_k = k_stride[0]; ck_args.stride_h_k = k_stride[1]; ck_args.stride_s_k = k_stride[2];
    ck_args.v_ptr = devPtrV;
    ck_args.stride_b_v = v_stride[0]; ck_args.stride_h_v = v_stride[1]; ck_args.stride_s_v = v_stride[2];
    ck_args.bias_ptr = devPtrBias;
    ck_args.alibi_slope_ptr = devPtrAlibiSlope;
    ck_args.attn_bias_type = nvte_to_ck_bias_type(bias_type);
    ck_args.o_ptr = devPtrO;
    ck_args.stride_b_o = o_stride[0]; ck_args.stride_h_o = o_stride[1]; ck_args.stride_s_o = o_stride[2];
    ck_args.lse_ptr = devPtrSoftmaxAux;
    // dO and O share the same stride
    ck_args.do_ptr = devPtrdO;
    ck_args.stride_b_do = o_stride[0]; ck_args.stride_h_do = o_stride[1]; ck_args.stride_s_do = o_stride[2];
    ck_args.dq_ptr = devPtrdQ;
    ck_args.stride_b_dq = q_stride[0]; ck_args.stride_h_dq = q_stride[1]; ck_args.stride_s_dq = q_stride[2];
    ck_args.stride_b_dk_expanded = dk_expanded_stride[0];
    ck_args.stride_h_dk_expanded = dk_expanded_stride[1];
    ck_args.stride_s_dk_expanded = dk_expanded_stride[2];
    ck_args.stride_b_dv_expanded = dv_expanded_stride[0];
    ck_args.stride_h_dv_expanded = dv_expanded_stride[1];
    ck_args.stride_s_dv_expanded = dv_expanded_stride[2];
    ck_args.dk_ptr = devPtrdK;
    ck_args.stride_b_dk = k_stride[0]; ck_args.stride_h_dk = k_stride[1]; ck_args.stride_s_dk = k_stride[2];
    ck_args.dv_ptr = devPtrdV;
    ck_args.stride_b_dv = v_stride[0]; ck_args.stride_h_dv = v_stride[1]; ck_args.stride_s_dv = v_stride[2];
    ck_args.dbias_expanded_ptr = dbias_expanded_ptr;
    ck_args.dbias_ptr = devPtrdBias;
    NVTE_CHECK_CUDA(ck_fused_attn::ck_attn_bwd(ck_args, stream));
  }
}
#endif // USE_FUSED_ATTN_CK
}  // namespace fused_attn_rocm

using namespace transformer_engine::fused_attn_rocm;

void fused_attn_ck_fwd(
  size_t b, size_t h_q, size_t h_kv, size_t max_seqlen_q, size_t max_seqlen_kv, size_t d_qk, size_t d_v,
  bool is_training, bool return_max_logit, float attn_scale, float dropout,
  NVTE_QKV_Layout qkv_layout, NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type,
  NVTE_Softmax_Type softmax_type,
  int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  const Tensor* input_Q, const Tensor* input_K, const Tensor* input_V, const Tensor* input_Bias,
  const Tensor* input_SoftmaxOffset,
  Tensor* output_O, NVTETensorPack *Aux_CTX_Tensors,
  const Tensor* input_cu_seqlens_q,
  const Tensor* input_cu_seqlens_kv,
  const Tensor* input_cu_seqlens_q_padded,
  const Tensor* input_cu_seqlens_kv_padded,
  const Tensor* rng_state,
  Tensor *workspace,
  cudaStream_t stream){

#ifdef USE_FUSED_ATTN_CK
  const DType QKV_type = input_Q->data.dtype;
  const DType O_type = output_O->data.dtype;
  const bool is_fp8 = QKV_type == DType::kFloat8E4M3;

  NVTE_CHECK(input_K->data.dtype == QKV_type && input_V->data.dtype == QKV_type,
             "ROCm fused attention requires Q, K, and V to have the same dtype.");
  if(is_fp8){
    NVTE_CHECK(!is_training, "AITER FP8 ASM fused attention is forward-inference only.");
    // FP8 E4M3 input is accepted only with BF16 output for AITER fp8bf16 kernels.
    NVTE_CHECK(O_type == DType::kBFloat16,
               "AITER fp8bf16 fused attention requires BF16 output.");
    NVTE_CHECK(input_Q->scaling_mode == NVTE_DELAYED_TENSOR_SCALING &&
                   input_K->scaling_mode == NVTE_DELAYED_TENSOR_SCALING &&
                   input_V->scaling_mode == NVTE_DELAYED_TENSOR_SCALING,
               "AITER FP8 ASM fused attention supports delayed tensor scaling only.");
    auto valid_descale = [](const Tensor* tensor) {
      return tensor->scale_inv.dptr != nullptr &&
             tensor->scale_inv.dtype == DType::kFloat32 &&
             tensor->scale_inv.numel() == 1;
    };
    const bool all_descales_present =
        valid_descale(input_Q) && valid_descale(input_K) && valid_descale(input_V);
    // Workspace sizing uses null tensors. A real launch must carry the scales.
    if(input_Q->data.dptr != nullptr){
      NVTE_CHECK(all_descales_present,
                 "AITER FP8 ASM fused attention requires one FP32 scale_inv for each of Q, K, and V.");
    }
  }

  void *devPtrQ = input_Q->data.dptr;
  void *devPtrK = input_K->data.dptr;
  void *devPtrV = input_V->data.dptr;
  void *devPtrO = output_O->data.dptr;
  void *devPtrDescaleQ = is_fp8 ? input_Q->scale_inv.dptr : nullptr;
  void *devPtrDescaleK = is_fp8 ? input_K->scale_inv.dptr : nullptr;
  void *devPtrDescaleV = is_fp8 ? input_V->scale_inv.dptr : nullptr;
  void *devPtrS = nullptr;
  void *devPtrBias = nullptr;
  size_t bias_b = 0;
  size_t bias_h = 0;
  if ((bias_type != NVTE_Bias_Type::NVTE_NO_BIAS) && (bias_type != NVTE_Bias_Type::NVTE_ALIBI)) {
    devPtrBias = input_Bias->data.dptr;
    bias_b = input_Bias->data.shape[0];
    bias_h = input_Bias->data.shape[1];
  }

  void *devPtrSoftmaxOffset = nullptr;
  if (softmax_type != NVTE_VANILLA_SOFTMAX) {
    devPtrSoftmaxOffset = input_SoftmaxOffset->data.dptr;
  }

  void *devPtrCuSeqlensQ = input_cu_seqlens_q->data.dptr;
  void *devPtrCuSeqlensKV = input_cu_seqlens_kv->data.dptr;
  void *devPtrSeqOffsetsQ = input_cu_seqlens_q_padded->data.dptr;
  void *devPtrSeqOffsetsKV = input_cu_seqlens_kv_padded->data.dptr;

  size_t max_tokens_q = std::accumulate((input_Q->data).shape.begin(), (input_Q->data).shape.end(), static_cast<size_t>(1), std::multiplies<size_t>())/h_q/d_qk;
  size_t max_tokens_kv = std::accumulate((input_K->data).shape.begin(), (input_K->data).shape.end(), static_cast<size_t>(1), std::multiplies<size_t>())/h_kv/d_qk;

  bool is_ragged = nvte_get_qkv_format(qkv_layout)==NVTE_QKV_Format::NVTE_THD;
  const bool has_bias_tensor    = (bias_type != NVTE_NO_BIAS) && (bias_type != NVTE_ALIBI);
  const bool has_softmax_offset = softmax_type != NVTE_VANILLA_SOFTMAX;
  void *devPtrMax = nullptr;
  size_t i = 0;
  if (Aux_CTX_Tensors->size == 0) {
    Tensor *output_S = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
    output_S->data.dptr = nullptr;
    if(is_ragged){
      output_S->data.shape = {max_tokens_q, h_q, 1};
    }else{
      output_S->data.shape = {b, h_q, max_seqlen_q, 1};
    }
    output_S->data.dtype = DType::kFloat32;

    // Max (per-row max logit) has the same shape and type as S and follows it in the pack
    if (return_max_logit) {
      Tensor *output_Max = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      output_Max->data.dptr = nullptr;
      output_Max->data.shape = output_S->data.shape;
      output_Max->data.dtype = DType::kFloat32;
    }

    Tensor *output_rng_state = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
    output_rng_state->data.dptr = nullptr;
    output_rng_state->data.shape = {2};
    output_rng_state->data.dtype = DType::kInt64;

    if (has_bias_tensor) {
      Tensor *output_bias = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      output_bias->data.dptr = nullptr;
      output_bias->data.shape = {bias_b, bias_h, max_seqlen_q, max_seqlen_kv};
      output_bias->data.dtype = QKV_type;
    }

    if (has_softmax_offset) {
      Tensor *output_softmax_offset = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      output_softmax_offset->data.dptr = nullptr;
      output_softmax_offset->data.shape = {1, h_q, 1, 1};
      output_softmax_offset->data.dtype = DType::kFloat32;
    }

    Aux_CTX_Tensors->size = i;
  } else if (Aux_CTX_Tensors->size >= 2) {
    Tensor *output_S = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
    devPtrS = output_S->data.dptr;
    if (return_max_logit) {
      // a caller that sized the pack without Max would have rng_state in this slot
      const size_t expected_size = 3 + has_bias_tensor + has_softmax_offset;
      NVTE_CHECK(Aux_CTX_Tensors->size == expected_size, "Expected ", expected_size,
                 " aux tensors with return_max_logit, got ", Aux_CTX_Tensors->size, ".");
      Tensor *output_Max = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      const size_t max_numel = is_ragged ? max_tokens_q * h_q : b * h_q * max_seqlen_q;
      NVTE_CHECK(output_Max->data.dtype == DType::kFloat32 && output_Max->numel() == max_numel,
                 "Max must be fp32 with ", max_numel, " elements.");
      devPtrMax = output_Max->data.dptr;
    }
    Tensor *output_rng_state = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
    output_rng_state->data.dptr = rng_state->data.dptr;
    if (has_bias_tensor) {
      Tensor *output_bias = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      output_bias->data.dptr = devPtrBias;
    }
    if (has_softmax_offset) {
      Tensor *output_softmax_offset = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[i++]);
      output_softmax_offset->data.dptr = devPtrSoftmaxOffset;
    }
  } else {
    NVTE_ERROR("Unexpected Aux_CTX_Tensors->size.");
  }
  size_t workspace_size = 0;

  fused_attn_ck_fwd_impl(
    b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v, bias_b, bias_h,
    max_tokens_q, max_tokens_kv,
    is_training, return_max_logit, attn_scale, dropout,
    qkv_layout,
    bias_type, attn_mask_type, softmax_type,
    window_size_left, window_size_right, bottom_right_diagonal,
    devPtrQ, devPtrK, devPtrV, devPtrBias,
    devPtrSoftmaxOffset,
    devPtrS, devPtrMax, devPtrO,
    rng_state->data.dptr, 
    reinterpret_cast<void *>(reinterpret_cast<uint64_t *>(rng_state->data.dptr) + 1),
    devPtrCuSeqlensQ, devPtrCuSeqlensKV,
    devPtrSeqOffsetsQ, devPtrSeqOffsetsKV,
    devPtrDescaleQ, devPtrDescaleK, devPtrDescaleV,
    QKV_type, O_type,
    workspace->data.dptr,
    &workspace_size,
    stream);

  set_workspace_size(workspace, workspace_size);
  return;
#else
  NVTE_ERROR("CK fused attn backend not compiled.");
#endif // USE_FUSED_ATTN_CK
}

void fused_attn_ck_bwd(
  size_t b, size_t h_q, size_t h_kv, size_t max_seqlen_q, size_t max_seqlen_kv, size_t d_qk, size_t d_v,
  float attn_scale, float dropout, 
  NVTE_QKV_Layout qkv_layout, NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type,
  NVTE_Softmax_Type softmax_type,
  int64_t window_size_left, int64_t window_size_right, bool bottom_right_diagonal,
  bool deterministic,
  const Tensor* input_Q, const Tensor* input_K, const Tensor* input_V, const Tensor* input_O, const Tensor* input_dO, const Tensor* input_Bias, 
  const Tensor* input_SoftmaxOffset,
  const Tensor* output_S,
  Tensor* output_dQ, Tensor* output_dK, Tensor* output_dV,
  Tensor* output_dBias,
  Tensor* output_dSoftmaxOffset,
  const Tensor* input_cu_seqlens_q,
  const Tensor* input_cu_seqlens_kv,
  const Tensor* input_cu_seqlens_q_padded,
  const Tensor* input_cu_seqlens_kv_padded,
  const Tensor* rng_state,
  Tensor* workspace,
  cudaStream_t stream){
#ifdef USE_FUSED_ATTN_CK
  const DType QKV_type = input_Q->data.dtype;

  void *devPtrQ = input_Q->data.dptr;
  void *devPtrK = input_K->data.dptr;
  void *devPtrV = input_V->data.dptr;
  void *devPtrO = input_O->data.dptr;
  void *devPtrdO = input_dO->data.dptr;
  void *devPtrBias = nullptr;
  void *devPtrdBias = nullptr;
  size_t bias_b = 0;
  size_t bias_h = 0;
  if ((bias_type != NVTE_Bias_Type::NVTE_NO_BIAS) && (bias_type != NVTE_Bias_Type::NVTE_ALIBI)) {
    devPtrBias = input_Bias->data.dptr;
    devPtrdBias = output_dBias->data.dptr;
    bias_b = output_dBias->data.shape[0];
    bias_h = output_dBias->data.shape[1];
  }

  void *devPtrSoftmaxOffset = nullptr;
  void *devPtrDSoftmaxOffset = nullptr;
  if (softmax_type != NVTE_VANILLA_SOFTMAX) {
    devPtrSoftmaxOffset = input_SoftmaxOffset->data.dptr;
    devPtrDSoftmaxOffset = output_dSoftmaxOffset->data.dptr;
  }

  void *devPtrdQ = output_dQ->data.dptr;
  void *devPtrdK = output_dK->data.dptr;
  void *devPtrdV = output_dV->data.dptr;
  void *devPtrSoftmaxStats = output_S->data.dptr;

  void *devPtrCuSeqlensQ = input_cu_seqlens_q->data.dptr;
  void *devPtrCuSeqlensKV = input_cu_seqlens_kv->data.dptr;
  void *devPtrSeqOffsetsQ = input_cu_seqlens_q_padded->data.dptr;
  void *devPtrSeqOffsetsKV = input_cu_seqlens_kv_padded->data.dptr;

  size_t workspace_size = 0;

  // extract the max_tokens for padding/unpadding and softmax_lse buffer
  // b from cu_seqlen and max_seqlen are not the actual storage batch and seqlen for pad_between_seqs case
  size_t max_tokens_q = std::accumulate((input_Q->data).shape.begin(), (input_Q->data).shape.end(), static_cast<size_t>(1), std::multiplies<size_t>())/h_q/d_qk;
  size_t max_tokens_kv = std::accumulate((input_K->data).shape.begin(), (input_K->data).shape.end(), static_cast<size_t>(1), std::multiplies<size_t>())/h_kv/d_qk;

  fused_attn_ck_bwd_impl(
    b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v, bias_b, bias_h,
    max_tokens_q, max_tokens_kv,
    attn_scale, dropout, 
    qkv_layout,
    bias_type, attn_mask_type,
    softmax_type,
    window_size_left, window_size_right, bottom_right_diagonal,
    deterministic,
    devPtrQ, devPtrK, devPtrV, 
    devPtrO, devPtrSoftmaxStats, devPtrBias,
    devPtrSoftmaxOffset,
    devPtrdQ, devPtrdK, devPtrdV, 
    devPtrdO, devPtrdBias,
    devPtrDSoftmaxOffset,
    rng_state->data.dptr, 
    reinterpret_cast<void *>(reinterpret_cast<uint64_t *>(rng_state->data.dptr) + 1),
    devPtrCuSeqlensQ, devPtrCuSeqlensKV, 
    devPtrSeqOffsetsQ, devPtrSeqOffsetsKV,
    QKV_type,
    workspace->data.dptr,
    &workspace_size,
    stream);

  set_workspace_size(workspace, workspace_size);
  return;
#else
  NVTE_ERROR("CK fused attn backend not compiled.");
#endif // USE_FUSED_ATTN_CK
}

}  // namespace transformer_engine
