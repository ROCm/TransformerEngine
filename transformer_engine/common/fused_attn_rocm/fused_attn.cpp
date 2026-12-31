/*************************************************************************
 * Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include <iostream>
#include <string>
#include <tuple>
#include "transformer_engine/fused_attn.h"
#include "fused_attn_aotriton.h"
#include "fused_attn_ck.h"
#include "fused_attn_mi450.h"
#include "../common.h"
#include "../fused_attn/config_and_params.h"
#include "../util/cuda_runtime.h" //cuda::sm_arch
#include "../util/system.h" //getenv
#include "utils.h"

// map NVTE_QKV_Layout to NVTE_QKV_Layout_Group
NVTE_QKV_Layout_Group nvte_get_qkv_layout_group(NVTE_QKV_Layout qkv_layout) {
  switch (qkv_layout) {
    case NVTE_QKV_Layout::NVTE_SB3HD:
    case NVTE_QKV_Layout::NVTE_BS3HD:
    case NVTE_QKV_Layout::NVTE_T3HD:
      return NVTE_QKV_Layout_Group::NVTE_3HD;
    case NVTE_QKV_Layout::NVTE_SBH3D:
    case NVTE_QKV_Layout::NVTE_BSH3D:
    case NVTE_QKV_Layout::NVTE_TH3D:
      return NVTE_QKV_Layout_Group::NVTE_H3D;
    case NVTE_QKV_Layout::NVTE_SBHD_SB2HD:
    case NVTE_QKV_Layout::NVTE_BSHD_BS2HD:
    case NVTE_QKV_Layout::NVTE_THD_T2HD:
      return NVTE_QKV_Layout_Group::NVTE_HD_2HD;
    case NVTE_QKV_Layout::NVTE_SBHD_SBH2D:
    case NVTE_QKV_Layout::NVTE_BSHD_BSH2D:
    case NVTE_QKV_Layout::NVTE_THD_TH2D:
      return NVTE_QKV_Layout_Group::NVTE_HD_H2D;
    case NVTE_QKV_Layout::NVTE_SBHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_BSHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_THD_THD_THD:
    case NVTE_QKV_Layout::NVTE_SBHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_BSHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_THD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_THD_BSHD_BSHD:
      return NVTE_QKV_Layout_Group::NVTE_HD_HD_HD;
    case NVTE_QKV_Layout::NVTE_Paged_KV_BSHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_SBHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_THD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_BSHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_SBHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_THD_SBHD_SBHD:
      return NVTE_QKV_Layout_Group::NVTE_Paged_KV_HD_HD_HD;
    default:
      NVTE_ERROR("qkv_layout not supported!");
  }
}

// map NVTE_QKV_Layout to NVTE_QKV_Format
NVTE_QKV_Format nvte_get_qkv_format(NVTE_QKV_Layout qkv_layout) {
  switch (qkv_layout) {
    case NVTE_QKV_Layout::NVTE_SB3HD:
    case NVTE_QKV_Layout::NVTE_SBH3D:
    case NVTE_QKV_Layout::NVTE_SBHD_SB2HD:
    case NVTE_QKV_Layout::NVTE_SBHD_SBH2D:
    case NVTE_QKV_Layout::NVTE_SBHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_SBHD_SBHD_SBHD:
      return NVTE_QKV_Format::NVTE_SBHD;
    case NVTE_QKV_Layout::NVTE_BS3HD:
    case NVTE_QKV_Layout::NVTE_BSH3D:
    case NVTE_QKV_Layout::NVTE_BSHD_BS2HD:
    case NVTE_QKV_Layout::NVTE_BSHD_BSH2D:
    case NVTE_QKV_Layout::NVTE_BSHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_BSHD_BSHD_BSHD:
      return NVTE_QKV_Format::NVTE_BSHD;
    case NVTE_QKV_Layout::NVTE_T3HD:
    case NVTE_QKV_Layout::NVTE_TH3D:
    case NVTE_QKV_Layout::NVTE_THD_T2HD:
    case NVTE_QKV_Layout::NVTE_THD_TH2D:
    case NVTE_QKV_Layout::NVTE_THD_THD_THD:
      return NVTE_QKV_Format::NVTE_THD;
    case NVTE_QKV_Layout::NVTE_SBHD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_SBHD_BSHD_BSHD:
      return NVTE_QKV_Format::NVTE_SBHD_2BSHD;
    case NVTE_QKV_Layout::NVTE_BSHD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_BSHD_SBHD_SBHD:
      return NVTE_QKV_Format::NVTE_BSHD_2SBHD;
    case NVTE_QKV_Layout::NVTE_THD_BSHD_BSHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_THD_BSHD_BSHD:
      return NVTE_QKV_Format::NVTE_THD_2BSHD;
    case NVTE_QKV_Layout::NVTE_THD_SBHD_SBHD:
    case NVTE_QKV_Layout::NVTE_Paged_KV_THD_SBHD_SBHD:
      return NVTE_QKV_Format::NVTE_THD_2SBHD;
    default:
      NVTE_ERROR("qkv_layout not supported!");
  }
}


// map NVTE_QKV_Layout to NVTE_QKV_Format for Q
NVTE_QKV_Format nvte_get_q_format(NVTE_QKV_Layout qkv_layout) {
  NVTE_QKV_Format qkv_format = nvte_get_qkv_format(qkv_layout);
  switch (qkv_format) {
    case NVTE_QKV_Format::NVTE_SBHD:
    case NVTE_QKV_Format::NVTE_SBHD_2BSHD:
      return NVTE_QKV_Format::NVTE_SBHD;
    case NVTE_QKV_Format::NVTE_BSHD:
    case NVTE_QKV_Format::NVTE_BSHD_2SBHD:
      return NVTE_QKV_Format::NVTE_BSHD;
    case NVTE_QKV_Format::NVTE_THD:
    case NVTE_QKV_Format::NVTE_THD_2BSHD:
    case NVTE_QKV_Format::NVTE_THD_2SBHD:
      return NVTE_QKV_Format::NVTE_THD;
    default:
      NVTE_ERROR("qkv_layout not supported!");
  }
}

// map NVTE_QKV_Layout to NVTE_QKV_Format for KV
NVTE_QKV_Format nvte_get_kv_format(NVTE_QKV_Layout qkv_layout) {
  NVTE_QKV_Format qkv_format = nvte_get_qkv_format(qkv_layout);
  switch (qkv_format) {
    case NVTE_QKV_Format::NVTE_SBHD:
    case NVTE_QKV_Format::NVTE_BSHD_2SBHD:
    case NVTE_QKV_Format::NVTE_THD_2SBHD:
      return NVTE_QKV_Format::NVTE_SBHD;
    case NVTE_QKV_Format::NVTE_BSHD:
    case NVTE_QKV_Format::NVTE_SBHD_2BSHD:
    case NVTE_QKV_Format::NVTE_THD_2BSHD:
      return NVTE_QKV_Format::NVTE_BSHD;
    case NVTE_QKV_Format::NVTE_THD:
      return NVTE_QKV_Format::NVTE_THD;
    default:
      NVTE_ERROR("qkv_layout not supported!");
  }
}

// check if sliding window size is compliant with attention mask type
// Follow from upstream NVTE pytorch check_set_window_size (https://github.com/NVIDIA/TransformerEngine/blob/7b284fef07cd3093d2670142c67cdd548828634b/transformer_engine/pytorch/attention.py#L5129)
//         attn_mask_type                              |   window_size
//    -------------------------------------------------------------------------
//    no_mask, padding, arbitrary                      | (-1, -1) or (>=0, >=0)
//    causal, padding_causal                           | (-1,  0) or (>=0, 0)
//    causal_bottom_right, padding_causal_bottom_right | (-1,  0) or (>=0, 0)
std::pair<int64_t, int64_t> check_set_window_size(NVTE_Mask_Type attn_mask_type, std::pair<int64_t, int64_t> window_size){
  //mask_type contain causal
  const bool nvte_log_fused_attn_config =
      transformer_engine::getenv<bool>("NVTE_LOG_FUSED_ATTN_CONFIG");
  if(transformer_engine::fused_attn_rocm::is_causal_mask(attn_mask_type)){
    if(window_size==std::make_pair<int64_t, int64_t>(-1, -1) || (window_size.first >=0 && window_size.second!=0)){
      //TODO: better INFO logging
      if(nvte_log_fused_attn_config){
        std::cout<<"window_size should be (-1, 0) or (>=0, 0) for attn_mask_type="<<attn_mask_type<<std::endl;
      }
      window_size.second = 0;
      return window_size;
    }else if( window_size!=std::make_pair<int64_t, int64_t>(-1, 0) && (window_size.first < 0 || window_size.second != 0)){
      NVTE_ERROR("window_size should be (-1, 0) or (>=0, 0) for attn_mask_type=" + std::to_string(attn_mask_type));
    }
  }else if(attn_mask_type==NVTE_NO_MASK || attn_mask_type==NVTE_PADDING_MASK){
    //no_mask and padding mask
    if(window_size==std::make_pair<int64_t, int64_t>(-1, 0)){
      //TODO: better INFO logging
      if(nvte_log_fused_attn_config){
        std::cout<<"window_size should be (-1, -1) or (>=0, >=0) for attn_mask_type="<<attn_mask_type<<std::endl;
      }
      window_size.second=-1;
      return window_size;
    }else if(window_size!=std::make_pair<int64_t, int64_t>(-1, -1) && (window_size.first < 0 or window_size.second < 0)){
      NVTE_ERROR("window_size should be (-1, -1) or (>=0, >=0) for attn_mask_type=" + std::to_string(attn_mask_type)); 
    }
  }else{
    NVTE_ERROR("Invalid attn_mask_type: " + std::to_string(attn_mask_type));
  }
  return window_size;
}

// for printing NVTEDType in log_fused_attn_config
const std::unordered_map<NVTEDType, std::string> mNVTEDTypeStr = {
  {NVTEDType::kNVTEByte, "Byte"},
  {NVTEDType::kNVTEInt32, "Int32"},
  {NVTEDType::kNVTEInt64, "Int64"},
  {NVTEDType::kNVTEFloat32, "Float32"},
  {NVTEDType::kNVTEFloat16, "Float16"},
  {NVTEDType::kNVTEBFloat16, "BFloat16"},
  {NVTEDType::kNVTEFloat8E4M3, "Float8E4M3"},
  {NVTEDType::kNVTEFloat8E5M2, "Float8E5M2"},
  {NVTEDType::kNVTEFloat8E8M0, "Float8E8M0"},
};

// for printing qkv_layout in log_fused_attn_config
const std::unordered_map<NVTE_QKV_Layout, std::string> mNVTEQKVLayoutStr = {
  {NVTE_QKV_Layout::NVTE_SB3HD, "SB3HD"},
  {NVTE_QKV_Layout::NVTE_SBH3D, "SBH3D"},
  {NVTE_QKV_Layout::NVTE_SBHD_SB2HD, "SBHD_SB2HD"},
  {NVTE_QKV_Layout::NVTE_SBHD_SBH2D, "SBHD_SBH2D"},
  {NVTE_QKV_Layout::NVTE_SBHD_SBHD_SBHD, "SBHD_SBHD_SBHD"},
  {NVTE_QKV_Layout::NVTE_BS3HD, "BS3HD"},
  {NVTE_QKV_Layout::NVTE_BSH3D, "BSH3D"},
  {NVTE_QKV_Layout::NVTE_BSHD_BS2HD, "BSHD_BS2HD"},
  {NVTE_QKV_Layout::NVTE_BSHD_BSH2D, "BSHD_BSH2D"},
  {NVTE_QKV_Layout::NVTE_BSHD_BSHD_BSHD, "BSHD_BSHD_BSHD"},
  {NVTE_QKV_Layout::NVTE_T3HD, "T3HD"},
  {NVTE_QKV_Layout::NVTE_TH3D, "TH3D"},
  {NVTE_QKV_Layout::NVTE_THD_T2HD, "THD_T2HD"},
  {NVTE_QKV_Layout::NVTE_THD_TH2D, "THD_TH2D"},
  {NVTE_QKV_Layout::NVTE_THD_THD_THD, "THD_THD_THD"},
  {NVTE_QKV_Layout::NVTE_SBHD_BSHD_BSHD, "SBHD_BSHD_BSHD"},
  {NVTE_QKV_Layout::NVTE_BSHD_SBHD_SBHD, "BSHD_SBHD_SBHD"},
  {NVTE_QKV_Layout::NVTE_THD_BSHD_BSHD, "THD_BSHD_BSHD"},
  {NVTE_QKV_Layout::NVTE_THD_SBHD_SBHD, "THD_SBHD_SBHD"},
  {NVTE_QKV_Layout::NVTE_BHSD_BHSD_BHSD, "BHSD_BHSD_BHSD"},
};

// for printing bias_type in log_fused_attn_config
const std::unordered_map<NVTE_Bias_Type, std::string> mNVTEBiasTypeStr = {
  {NVTE_Bias_Type::NVTE_NO_BIAS, "NO_BIAS"},
  {NVTE_Bias_Type::NVTE_PRE_SCALE_BIAS, "PRE_SCALE_BIAS"},
  {NVTE_Bias_Type::NVTE_POST_SCALE_BIAS, "POST_SCALE_BIAS"},
  {NVTE_Bias_Type::NVTE_ALIBI, "ALIBI"},
};

// for printing mask_type in log_fused_attn_config
const std::unordered_map<NVTE_Mask_Type, std::string> mNVTEMaskTypeStr = {
  {NVTE_Mask_Type::NVTE_NO_MASK, "NO_MASK"},
  {NVTE_Mask_Type::NVTE_PADDING_MASK, "PADDING_MASK"},
  {NVTE_Mask_Type::NVTE_CAUSAL_MASK, "CAUSAL_MASK"},
  {NVTE_Mask_Type::NVTE_PADDING_CAUSAL_MASK, "PADDING_CAUSAL_MASK"},
  {NVTE_Mask_Type::NVTE_CAUSAL_BOTTOM_RIGHT_MASK, "CAUSAL_BOTTOM_RIGHT_MASK"},
  {NVTE_Mask_Type::NVTE_PADDING_CAUSAL_BOTTOM_RIGHT_MASK, "PADDING_CAUSAL_BOTTOM_RIGHT_MASK"},
};

void log_fused_attn_config(
    const char* func_name, NVTEDType q_dtype, NVTEDType kv_dtype, NVTE_QKV_Layout qkv_layout, 
    NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type, float dropout, size_t batch_size, 
    size_t num_attn_heads, size_t num_gqa_groups, size_t max_seqlen_q, size_t max_seqlen_kv, 
    size_t head_dim_qk, size_t head_dim_v, int64_t window_size_left, int64_t window_size_right) {

  //log the fused attn config at NVTE common level
  const bool nvte_log_fused_attn_config =
      transformer_engine::getenv<bool>("NVTE_LOG_FUSED_ATTN_CONFIG");
  if(!nvte_log_fused_attn_config){
    return;
  }

  std::cout<<func_name<<", ";
  std::cout<<"q_dtype: "<<mNVTEDTypeStr.at(q_dtype)<<", ";
  std::cout<<"kv_dtype: "<<mNVTEDTypeStr.at(kv_dtype)<<", ";
  std::cout<<"qkv_layout: "<<mNVTEQKVLayoutStr.at(qkv_layout)<<", ";
  std::cout<<"bias_type: "<<mNVTEBiasTypeStr.at(bias_type)<<", ";
  std::cout<<"mask_type: "<<mNVTEMaskTypeStr.at(attn_mask_type)<<", ";
  std::cout<<"dropout_p: "<<dropout<<", ";
  std::cout<<"b: "<<batch_size<<", ";
  std::cout<<"h_q: "<<num_attn_heads<<", ";
  std::cout<<"h_kv: "<<num_gqa_groups<<", ";
  if(num_attn_heads!=num_gqa_groups){
    std::cout<<"(GQA/MQA), ";
  }
  std::cout<<"s_q: "<<max_seqlen_q<<", ";
  std::cout<<"s_kv: "<<max_seqlen_kv<<", ";
  if(max_seqlen_q == max_seqlen_kv){
    std::cout<<"(self_attn), ";
  }else{
    std::cout<<"(cross_attn), ";
  }
  std::cout<<"d_qk: "<<head_dim_qk<<", ";
  std::cout<<"d_v: "<<head_dim_v<<", ";
  std::cout<<"(window_size_left, window_size_right): ("<<window_size_left<<", "<<window_size_right<<") ";
  if(window_size_left >0 or window_size_right >0){
    std::cout<<", (sliding window)";
  }
  std::cout<<std::endl;
}

#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wmissing-prototypes"
#pragma GCC diagnostic error "-Wmissing-declarations"

namespace {

// select a backend for fused attention; bottom_right_diagonal aligns a sliding window (MI450 sees it, the others
// follow the mask type)
NVTE_Fused_Attn_Backend select_fused_attn_backend(
    bool is_training, NVTEDType q_dtype, NVTEDType kv_dtype, NVTE_QKV_Layout qkv_layout,
    NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
    float dropout, size_t num_attn_heads, size_t num_gqa_groups, size_t max_seqlen_q,
    size_t max_seqlen_kv, size_t head_dim_qk, size_t head_dim_v, int64_t window_size_left,
    int64_t window_size_right, bool bottom_right_diagonal, bool return_max_logit, bool deterministic) {
  using namespace transformer_engine;

  // by default, fused attn is enabled
  const bool nvte_fused_attn = getenv<bool>("NVTE_FUSED_ATTN", true);

  // by default, both ck and aotriton backends inherit the master toggle
  const bool nvte_fused_attn_ck = nvte_fused_attn && getenv<bool>("NVTE_FUSED_ATTN_CK", true);
  const bool nvte_fused_attn_aotriton =
      nvte_fused_attn && getenv<bool>("NVTE_FUSED_ATTN_AOTRITON", true);
  // the mi450 backend is opt-in while its kernels are under development
  const bool nvte_fused_attn_mi450 =
      nvte_fused_attn && getenv<bool>("NVTE_FUSED_ATTN_MI450", false);

  // fix the incompatible window size from upstream frameworks pytorch/jax
  std::tie(window_size_left, window_size_right) = check_set_window_size(attn_mask_type, std::make_pair(window_size_left, window_size_right));

  // when opted in, mi450 takes precedence; then check ck, then aotriton
  if(!return_max_logit && nvte_fused_attn_mi450 && fused_attn_rocm::is_mi450_backend_supported(
        is_training,
        deterministic,
        q_dtype,
        kv_dtype,
        qkv_layout,
        bias_type,
        attn_mask_type,
        softmax_type,
        dropout,
        num_attn_heads, num_gqa_groups,
        max_seqlen_q, max_seqlen_kv,
        head_dim_qk,
        head_dim_v,
        window_size_left,
        window_size_right,
        bottom_right_diagonal)){
    return NVTE_Fused_Attn_Backend::NVTE_MI450;
  }else if(nvte_fused_attn_ck && fused_attn_rocm::is_ck_backend_supported(
        is_training,
        q_dtype,
        kv_dtype,
        qkv_layout,
        bias_type,
        attn_mask_type,
        dropout,
        num_attn_heads, num_gqa_groups,
        max_seqlen_q, max_seqlen_kv,
        head_dim_qk,
        head_dim_v,
        window_size_left,
        window_size_right,
        return_max_logit)){
    return NVTE_Fused_Attn_Backend::NVTE_CK;
  }else if(!return_max_logit && nvte_fused_attn_aotriton && fused_attn_rocm::is_aotriton_backend_supported(
              q_dtype,
              kv_dtype,
              qkv_layout,
              bias_type,
              attn_mask_type,
              softmax_type,
              dropout,
              num_attn_heads, num_gqa_groups,
              max_seqlen_q, max_seqlen_kv,
              head_dim_qk, 
              head_dim_v, 
              window_size_left,
              window_size_right)){
    return NVTE_Fused_Attn_Backend::NVTE_AOTriton;
  }
  return NVTE_Fused_Attn_Backend::NVTE_No_Backend;
}

}  // namespace

// select a backend for fused attention. This entry has no bottom_right_diagonal: it takes PyTorch's default
// (top-left for causal / padding_causal, bottom-right otherwise); nvte_get_fused_attn_backend_v2 takes the config's.
NVTE_Fused_Attn_Backend nvte_get_fused_attn_backend(
    bool is_training, NVTEDType q_dtype, NVTEDType kv_dtype, NVTE_QKV_Layout qkv_layout,
    NVTE_Bias_Type bias_type, NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
    float dropout, size_t num_attn_heads, size_t num_gqa_groups, size_t max_seqlen_q, 
    size_t max_seqlen_kv, size_t head_dim_qk, size_t head_dim_v, int64_t window_size_left, 
    int64_t window_size_right, bool return_max_logit, bool /*cuda_graph*/, bool deterministic) {
  const bool top_left = attn_mask_type == NVTE_Mask_Type::NVTE_CAUSAL_MASK ||
                        attn_mask_type == NVTE_Mask_Type::NVTE_PADDING_CAUSAL_MASK;
  return select_fused_attn_backend(is_training, q_dtype, kv_dtype, qkv_layout, bias_type, attn_mask_type,
                                   softmax_type, dropout, num_attn_heads, num_gqa_groups, max_seqlen_q,
                                   max_seqlen_kv, head_dim_qk, head_dim_v, window_size_left, window_size_right,
                                   !top_left, return_max_logit, deterministic);
}


// NVTE fused attention FWD with separate Q, K and V
void nvte_fused_attn_fwd(const NVTETensor Q, const NVTETensor K, const NVTETensor V,
                         const NVTETensor Bias, const NVTETensor SoftmaxOffset, NVTETensor S,
                         NVTETensor O, NVTETensorPack *Aux_CTX_Tensors,
                         const NVTETensor cu_seqlens_q, const NVTETensor cu_seqlens_kv,
                         const NVTETensor cu_seqlens_q_padded,
                         const NVTETensor cu_seqlens_kv_padded, const NVTETensor page_table_k,
                         const NVTETensor page_table_v, const NVTETensor rng_state,
                         size_t max_seqlen_q, size_t max_seqlen_kv, bool is_training,
                         bool return_max_logit, bool /*cuda_graph*/, float attn_scale, float dropout,
                         NVTE_QKV_Layout qkv_layout, NVTE_QKV_Format o_format,
                         NVTE_QKV_Format qkv_scale_inv_format, NVTE_Bias_Type bias_type,
                         NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
                         int64_t window_size_left, int64_t window_size_right,
                         bool bottom_right_diagonal, NVTETensor workspace, cudaStream_t stream) {
  NVTE_API_CALL(nvte_flash_attn_fwd);
  using namespace transformer_engine;
  // ROCm output is always in the Q format; FP8 scale-inv formats are unused.
  NVTE_CHECK(o_format == nvte_get_q_format(qkv_layout),
             "ROCm fused attention: unsupported o_format.");
  (void)qkv_scale_inv_format;
  const Tensor *input_cu_seqlens_q = convertNVTETensorCheck(cu_seqlens_q);
  const Tensor *input_cu_seqlens_kv = convertNVTETensorCheck(cu_seqlens_kv);
  const Tensor *input_cu_seqlens_q_padded = convertNVTETensorCheck(cu_seqlens_q_padded);
  const Tensor *input_cu_seqlens_kv_padded = convertNVTETensorCheck(cu_seqlens_kv_padded);
  const Tensor *input_page_table_k = convertNVTETensorCheck(page_table_k);
  const Tensor *input_page_table_v = convertNVTETensorCheck(page_table_v);
  const Tensor *input_rng_state = convertNVTETensorCheck(rng_state);
  const Tensor *input_Q = convertNVTETensorCheck(Q);
  const Tensor *input_K = convertNVTETensorCheck(K);
  const Tensor *input_V = convertNVTETensorCheck(V);
  const Tensor *input_Bias = convertNVTETensorCheck(Bias);
  const Tensor *input_SoftmaxOffset = convertNVTETensorCheck(SoftmaxOffset);
  Tensor *output_O = convertNVTETensorCheck(O);
  Tensor *wkspace = convertNVTETensorCheck(workspace);

  auto ndim = input_Q->data.shape.size();
  size_t b = input_cu_seqlens_q->data.shape[0] - 1;
  size_t h_q = input_Q->data.shape[ndim - 2];
  size_t h_kv = input_K->data.shape[ndim - 2];
  size_t d_qk = input_Q->data.shape[ndim - 1];
  size_t d_v = input_V->data.shape[ndim - 1];

  const NVTEDType Q_type = static_cast<NVTEDType>(input_Q->data.dtype);
  const NVTEDType KV_type = static_cast<NVTEDType>(input_K->data.dtype);

  //log the fused attn config at NVTE common level
  log_fused_attn_config(
    __FUNCTION__,
    Q_type, KV_type, qkv_layout, bias_type, attn_mask_type, dropout, b, h_q, h_kv, max_seqlen_q,
    max_seqlen_kv, d_qk, d_v, window_size_left, window_size_right);

  // fix the incompatible window size from upstream frameworks pytorch/jax
  std::tie(window_size_left, window_size_right) = check_set_window_size(attn_mask_type, std::make_pair(window_size_left, window_size_right));

  NVTE_Fused_Attn_Backend fused_attention_backend = select_fused_attn_backend(
      is_training, Q_type, KV_type, qkv_layout, bias_type, attn_mask_type, softmax_type, dropout,
      h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v, window_size_left, window_size_right,
      bottom_right_diagonal, return_max_logit, false);

  if (fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_CK) {
    fused_attn_ck_fwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v,
      is_training, return_max_logit, attn_scale, dropout,
      qkv_layout, bias_type, attn_mask_type, softmax_type,
      window_size_left, window_size_right, bottom_right_diagonal,
      input_Q, input_K, input_V, input_Bias, input_SoftmaxOffset,
      output_O, Aux_CTX_Tensors,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_cu_seqlens_q_padded,
      input_cu_seqlens_kv_padded,
      input_rng_state,
      wkspace,
      stream);
  } else if(fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_AOTriton){
    NVTE_CHECK(!return_max_logit, "AOTriton fused attention does not return the max logit.");
    fused_attn_aotriton_fwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk,
      is_training, attn_scale, dropout, 
      window_size_left, window_size_right,
      qkv_layout, bias_type, attn_mask_type,
      input_Q, input_K, input_V, 
      output_O, Aux_CTX_Tensors,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_rng_state,
      wkspace,
      stream);
  } else if(fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_MI450){
    fused_attn_mi450_fwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v,
      attn_scale,
      window_size_left, window_size_right,
      fused_attn_rocm::mi450_bottom_right_diagonal(attn_mask_type, bottom_right_diagonal),
      qkv_layout,
      input_Q, input_K, input_V,
      output_O, Aux_CTX_Tensors,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_cu_seqlens_q_padded,
      input_cu_seqlens_kv_padded,
      input_rng_state,
      wkspace,
      stream);
  }else{
    NVTE_ERROR("Invalid combination of data type and sequence length for rocm fused attention. \n");
  }
}

// NVTE fused attention BWD with separate Q, K and V
void nvte_fused_attn_bwd(const NVTETensor Q, const NVTETensor K, const NVTETensor V,
                         const NVTETensor O, const NVTETensor dO, const NVTETensor S, NVTETensor dP,
                         const NVTETensorPack *Aux_CTX_Tensors, NVTETensor dQ, NVTETensor dK,
                         NVTETensor dV, NVTETensor dBias, NVTETensor dSoftmaxOffset,
                         const NVTETensor cu_seqlens_q, const NVTETensor cu_seqlens_kv,
                         const NVTETensor cu_seqlens_q_padded,
                         const NVTETensor cu_seqlens_kv_padded, size_t max_seqlen_q,
                         size_t max_seqlen_kv, float attn_scale, float dropout,
                         NVTE_QKV_Layout qkv_layout, NVTE_QKV_Format o_format,
                         NVTE_QKV_Format do_format, NVTE_QKV_Layout dqkv_layout,
                         NVTE_QKV_Format qkv_scale_inv_format, NVTE_QKV_Format do_scale_inv_format,
                         NVTE_Bias_Type bias_type,
                         NVTE_Mask_Type attn_mask_type, NVTE_Softmax_Type softmax_type,
                         int64_t window_size_left, int64_t window_size_right,
                         bool bottom_right_diagonal, bool deterministic, bool /*cuda_graph*/,
                         NVTETensor workspace, cudaStream_t stream) {
  NVTE_API_CALL(nvte_flash_attn_bwd);
  using namespace transformer_engine;
  // ROCm output/grads follow the Q format / qkv_layout; FP8 scale-inv formats are unused.
  NVTE_CHECK(o_format == nvte_get_q_format(qkv_layout) &&
                 do_format == nvte_get_q_format(qkv_layout) && dqkv_layout == qkv_layout,
             "ROCm fused attention: unsupported output/grad format.");
  (void)qkv_scale_inv_format;
  (void)do_scale_inv_format;
  const Tensor *input_cu_seqlens_q = convertNVTETensorCheck(cu_seqlens_q);
  const Tensor *input_cu_seqlens_kv = convertNVTETensorCheck(cu_seqlens_kv);
  const Tensor *input_cu_seqlens_q_padded = convertNVTETensorCheck(cu_seqlens_q_padded);
  const Tensor *input_cu_seqlens_kv_padded = convertNVTETensorCheck(cu_seqlens_kv_padded);
  const Tensor *input_Q = convertNVTETensorCheck(Q);
  const Tensor *input_K = convertNVTETensorCheck(K);
  const Tensor *input_V = convertNVTETensorCheck(V);
  const Tensor *input_O = convertNVTETensorCheck(O);
  const Tensor *input_dO = convertNVTETensorCheck(dO);

  Tensor *output_dQ = convertNVTETensorCheck(dQ);
  Tensor *output_dK = convertNVTETensorCheck(dK);
  Tensor *output_dV = convertNVTETensorCheck(dV);
  Tensor *output_dBias = convertNVTETensorCheck(dBias);
  Tensor *wkspace = convertNVTETensorCheck(workspace);

  const Tensor *output_S = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[0]); //softmax lse
  const Tensor *input_rng_state = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[1]);
  Tensor *input_Bias = nullptr;
  Tensor *input_SoftmaxOffset = nullptr;
  Tensor *output_dSoftmaxOffset = convertNVTETensorCheck(dSoftmaxOffset);

  auto ndim = input_Q->data.shape.size();
  size_t b = input_cu_seqlens_q->data.shape[0] - 1;
  size_t h_q = input_Q->data.shape[ndim - 2];
  size_t h_kv = input_K->data.shape[ndim - 2];
  size_t d_qk = input_Q->data.shape[ndim - 1];
  size_t d_v = input_V->data.shape[ndim - 1];

  const NVTEDType Q_type = static_cast<NVTEDType>(input_Q->data.dtype);
  const NVTEDType KV_type = static_cast<NVTEDType>(input_K->data.dtype);

  //log the fused attn config at NVTE common level
  log_fused_attn_config(
    __FUNCTION__,
    Q_type, KV_type, qkv_layout, bias_type, attn_mask_type, dropout, b, h_q, h_kv, max_seqlen_q,
    max_seqlen_kv, d_qk, d_v, window_size_left, window_size_right);

  // fix the incompatible window size from upstream frameworks pytorch/jax
  std::tie(window_size_left, window_size_right) = check_set_window_size(attn_mask_type, std::make_pair(window_size_left, window_size_right));

  NVTE_Fused_Attn_Backend fused_attention_backend = select_fused_attn_backend(
      true, Q_type, KV_type, qkv_layout, bias_type, attn_mask_type, softmax_type, dropout, h_q,
      h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v, window_size_left, window_size_right,
      bottom_right_diagonal, false, deterministic);

  if (fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_CK) {
    size_t ctx_next_id = 2;
    if ((bias_type != NVTE_NO_BIAS) && (bias_type != NVTE_ALIBI)) {
      input_Bias = convertNVTETensorCheck(Aux_CTX_Tensors->tensors[ctx_next_id++]);
    }
    if (softmax_type != NVTE_VANILLA_SOFTMAX) {
      input_SoftmaxOffset =
          convertNVTETensorCheck(Aux_CTX_Tensors->tensors[ctx_next_id++]);
    }
    fused_attn_ck_bwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v,
      attn_scale, dropout, 
      qkv_layout, bias_type, attn_mask_type,
      softmax_type,
      window_size_left, window_size_right, bottom_right_diagonal,
      deterministic,
      input_Q, input_K, input_V, input_O, input_dO, input_Bias, 
      input_SoftmaxOffset,
      output_S,
      output_dQ, output_dK, output_dV, output_dBias,
      output_dSoftmaxOffset,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_cu_seqlens_q_padded,
      input_cu_seqlens_kv_padded,
      input_rng_state,
      wkspace,
      stream);
  } else if(fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_AOTriton){
    // currently aotriton bwd is deterministic
    fused_attn_aotriton_bwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk,
      attn_scale, dropout, 
      window_size_left, window_size_right,
      qkv_layout, bias_type, attn_mask_type,
      input_Q, input_K, input_V, input_O, input_dO,
      output_S,
      output_dQ, output_dK, output_dV,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_rng_state,
      wkspace,
      stream);
  } else if(fused_attention_backend == NVTE_Fused_Attn_Backend::NVTE_MI450){
    fused_attn_mi450_bwd(
      b, h_q, h_kv, max_seqlen_q, max_seqlen_kv, d_qk, d_v,
      attn_scale,
      window_size_left, window_size_right,
      fused_attn_rocm::mi450_bottom_right_diagonal(attn_mask_type, bottom_right_diagonal),
      deterministic,
      qkv_layout,
      input_Q, input_K, input_V, input_O, input_dO,
      output_S,
      output_dQ, output_dK, output_dV,
      input_cu_seqlens_q,
      input_cu_seqlens_kv,
      input_cu_seqlens_q_padded,
      input_cu_seqlens_kv_padded,
      wkspace,
      stream);
  }else{
    NVTE_ERROR("Invalid combination of data type and sequence length for rocm fused attention. \n");
  }
}

// Parameter-object entry points: unpack and dispatch to the ROCm implementations above
NVTE_Fused_Attn_Backend nvte_get_fused_attn_backend_v2(NVTEFusedAttnConfig config,
                                                       const char **message) {
  NVTE_API_CALL(nvte_get_fused_attn_backend_v2);
  const auto &cfg = *transformer_engine::fused_attn::get_fused_attn_config(config);
  const NVTE_Fused_Attn_Backend backend = select_fused_attn_backend(
      cfg.is_training, cfg.qkv_dtype, cfg.qkv_dtype, cfg.qkv_layout, cfg.bias_type,
      cfg.attn_mask_type, cfg.softmax_type, cfg.dropout, cfg.num_attn_heads, cfg.num_gqa_groups,
      cfg.max_seqlen_q, cfg.max_seqlen_kv, cfg.head_dim_qk, cfg.head_dim_v, cfg.window_size_left,
      cfg.window_size_right, cfg.bottom_right_diagonal, cfg.return_max_logit, cfg.deterministic);
  if (message != nullptr) {
    static thread_local std::string reject_message;
    reject_message.clear();
    if (backend == NVTE_Fused_Attn_Backend::NVTE_No_Backend) {
      reject_message = "No ROCm fused attention backend (MI450, CK, AOTriton) supports this configuration.";
      // MI450 is opt-in: when it was asked for, say why it declined (the library's own reason included)
      if (transformer_engine::getenv<bool>("NVTE_FUSED_ATTN", true) &&
          transformer_engine::getenv<bool>("NVTE_FUSED_ATTN_MI450", false) && !cfg.return_max_logit) {
        const auto [window_left, window_right] = check_set_window_size(
            cfg.attn_mask_type, std::make_pair(cfg.window_size_left, cfg.window_size_right));
        std::string mi450_reason;
        transformer_engine::fused_attn_rocm::is_mi450_backend_supported(
            cfg.is_training, cfg.deterministic, cfg.qkv_dtype, cfg.qkv_dtype, cfg.qkv_layout, cfg.bias_type,
            cfg.attn_mask_type, cfg.softmax_type, cfg.dropout, cfg.num_attn_heads, cfg.num_gqa_groups,
            cfg.max_seqlen_q, cfg.max_seqlen_kv, cfg.head_dim_qk, cfg.head_dim_v, window_left, window_right,
            cfg.bottom_right_diagonal, &mi450_reason);
        reject_message += " MI450: " + mi450_reason;
      }
    }
    *message = reject_message.c_str();
  }
  return backend;
}

void nvte_fused_attn_fwd_v2(NVTEFusedAttnFwdParams params) {
  NVTE_API_CALL(nvte_fused_attn_fwd_v2);
  const auto &p = *transformer_engine::fused_attn::get_fused_attn_fwd_params(params);
  nvte_fused_attn_fwd(p.Q, p.K, p.V, p.Bias, p.SoftmaxOffset, p.S, p.O, p.Aux_CTX_Tensors,
                      p.cu_seqlens_q, p.cu_seqlens_kv, p.cu_seqlens_q_padded,
                      p.cu_seqlens_kv_padded, p.page_table_k, p.page_table_v, p.rng_state,
                      p.max_seqlen_q, p.max_seqlen_kv, p.is_training, p.return_max_logit,
                      p.cuda_graph, p.attn_scale, p.dropout, p.qkv_layout, p.o_format,
                      p.qkv_scale_inv_format, p.bias_type, p.attn_mask_type, p.softmax_type,
                      p.window_size_left, p.window_size_right, p.bottom_right_diagonal,
                      p.workspace, p.stream);
}

void nvte_fused_attn_bwd_v2(NVTEFusedAttnBwdParams params) {
  NVTE_API_CALL(nvte_fused_attn_bwd_v2);
  const auto &p = *transformer_engine::fused_attn::get_fused_attn_bwd_params(params);
  nvte_fused_attn_bwd(p.Q, p.K, p.V, p.O, p.dO, p.S, p.dP, p.Aux_CTX_Tensors, p.dQ, p.dK, p.dV,
                      p.dBias, p.dSoftmaxOffset, p.cu_seqlens_q, p.cu_seqlens_kv,
                      p.cu_seqlens_q_padded, p.cu_seqlens_kv_padded, p.max_seqlen_q,
                      p.max_seqlen_kv, p.attn_scale, p.dropout, p.qkv_layout, p.o_format,
                      p.do_format, p.dqkv_layout, p.qkv_scale_inv_format, p.do_scale_inv_format,
                      p.bias_type, p.attn_mask_type, p.softmax_type, p.window_size_left,
                      p.window_size_right, p.bottom_right_diagonal, p.deterministic,
                      p.cuda_graph, p.workspace, p.stream);
}

uint32_t nvte_get_runtime_num_segments(NVTETensor cu_seqlen, NVTETensor workspace, size_t max_batch_size,
                                       cudaStream_t stream) {
  NVTE_API_CALL(nvte_get_runtime_num_segments);
  return transformer_engine::fused_attn_rocm::GetRuntimeNumSegments(cu_seqlen, workspace, max_batch_size, stream);
}

void nvte_populate_rng_state_async(NVTETensor rng_state_dst, const NVTETensor seed,
                                   size_t q_max_seqlen, size_t kv_max_seqlen,
                                   NVTE_Fused_Attn_Backend backend, cudaStream_t stream) {
  NVTE_API_CALL(nvte_populate_rng_state_async);
  using namespace transformer_engine::fused_attn_rocm;
  PopulateRngStateAsync(rng_state_dst, seed, q_max_seqlen, kv_max_seqlen, backend, stream);
}

#pragma GCC diagnostic pop
