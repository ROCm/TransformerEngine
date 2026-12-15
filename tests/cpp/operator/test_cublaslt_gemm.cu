/*************************************************************************
 * Copyright (c) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/cast.h>
#include <transformer_engine/gemm.h>
#include <transformer_engine/multi_stream.h>
#include <transformer_engine/swizzle.h>
#include <transformer_engine/transformer_engine.h>
#include "../test_common.h"

#ifdef __HIP_PLATFORM_AMD__
#include <hipblaslt/hipblaslt.h>  // HIPBLASLT_VERSION_{MAJOR,MINOR} for the MXFP4 capability gate
#include <hip/hip_runtime.h>      // virtual-memory APIs, for the scale-boundary regression test
#endif

using namespace transformer_engine;
using namespace test; 

namespace { 
//m, k, n
std::vector<std::tuple<size_t, size_t, size_t>> test_case_sizes = {
  {2304, 768, 4096},
  {768, 768, 4096},
  {768, 3072, 4096},
  {229, 541, 541}, //primes
  {71, 71, 3571}, //primes
  {29, 29, 17389}, //primes
}; 

std::vector<std::tuple<size_t, size_t, size_t>> test_case_sizes_mxfp8 = {
  {32, 128, 16},
  {256, 256, 256},
  {768, 3072, 4096},
  {4096, 16384, 4096},
  {4112, 512, 4112},
  {2064, 16416, 768},
  {4096, 8224, 2048},
};

// MXFP4 (m, k, n): M/N multiples of 32 (block size), K a multiple of 256 (see rocm_gemm.cu
// gate).
std::vector<std::tuple<size_t, size_t, size_t>> test_case_sizes_mxfp4 = {
  {256, 256, 256},
  {128, 256, 512},
  {768, 3072, 4096},
  {4096, 512, 3072},
};

// ============================================================================
// Production LLM MXFP8 GEMM shapes.
// ============================================================================

struct ProdGemmConfig {
  const char* label;
  size_t m;
  size_t n;
  size_t k;
  bool transa;
  bool transb;
};

static const ProdGemmConfig prod_gemm_sweep[] = {
    // Format: label, M, N, K, transa, transb
    // DeepSeek3
    {"DeepSeek3_Linear0_fwd_mbs1_TN", 4096, 1536, 7168, true, false},
    {"DeepSeek3_Linear0_fwd_mbs2_TN", 8192, 1536, 7168, true, false},
    {"DeepSeek3_Linear0_fwd_mbs4_TN", 16384, 1536, 7168, true, false},
    {"DeepSeek3_Linear1_fwd_mbs1_TN", 4096, 576, 7168, true, false},
    {"DeepSeek3_Linear1_fwd_mbs2_TN", 8192, 576, 7168, true, false},
    {"DeepSeek3_Linear1_fwd_mbs4_TN", 16384, 576, 7168, true, false},
    {"DeepSeek3_LNLinear0_fwd_mbs1_TN", 4096, 24576, 1536, true, false},
    {"DeepSeek3_LNLinear0_fwd_mbs2_TN", 8192, 24576, 1536, true, false},
    {"DeepSeek3_LNLinear0_fwd_mbs4_TN", 16384, 24576, 1536, true, false},
    {"DeepSeek3_LNLinear1_fwd_mbs1_TN", 4096, 32768, 512, true, false},
    {"DeepSeek3_LNLinear1_fwd_mbs2_TN", 8192, 32768, 512, true, false},
    {"DeepSeek3_LNLinear1_fwd_mbs4_TN", 16384, 32768, 512, true, false},
    {"DeepSeek3_Linear_attn_fwd_mbs1_TN", 4096, 7168, 16384, true, false},
    {"DeepSeek3_Linear_attn_fwd_mbs2_TN", 8192, 7168, 16384, true, false},
    {"DeepSeek3_Linear_attn_fwd_mbs4_TN", 16384, 7168, 16384, true, false},
    {"DeepSeek3_LNMLP_gateup_fwd_mbs1_TN", 4096, 36864, 7168, true, false},
    {"DeepSeek3_LNMLP_gateup_fwd_mbs2_TN", 8192, 36864, 7168, true, false},
    {"DeepSeek3_LNMLP_gateup_fwd_mbs4_TN", 16384, 36864, 7168, true, false},
    {"DeepSeek3_LNMLP_down_fwd_mbs1_TN", 4096, 7168, 18432, true, false},
    {"DeepSeek3_LNMLP_down_fwd_mbs2_TN", 8192, 7168, 18432, true, false},
    {"DeepSeek3_LNMLP_down_fwd_mbs4_TN", 16384, 7168, 18432, true, false},
    {"DeepSeek3_ExpertMLP_gu_fwd_mbs1_TN", 4096, 4096, 7168, true, false},
    {"DeepSeek3_ExpertMLP_gu_fwd_mbs2_TN", 8192, 4096, 7168, true, false},
    {"DeepSeek3_ExpertMLP_gu_fwd_mbs4_TN", 16384, 4096, 7168, true, false},
    {"DeepSeek3_ExpertMLP_dn_fwd_mbs1_TN", 4096, 7168, 2048, true, false},
    {"DeepSeek3_ExpertMLP_dn_fwd_mbs2_TN", 8192, 7168, 2048, true, false},
    {"DeepSeek3_ExpertMLP_dn_fwd_mbs4_TN", 16384, 7168, 2048, true, false},
    {"DeepSeek3_LNMLP_down_wgrad_mbs1_NT", 18432, 7168, 4096, false, true},
    {"DeepSeek3_LNMLP_down_wgrad_mbs2_NT", 18432, 7168, 8192, false, true},
    {"DeepSeek3_LNMLP_down_wgrad_mbs4_NT", 18432, 7168, 16384, false, true},
    {"DeepSeek3_LNMLP_gateup_wgrad_mbs1_NT", 7168, 36864, 4096, false, true},
    {"DeepSeek3_LNMLP_gateup_wgrad_mbs2_NT", 7168, 36864, 8192, false, true},
    {"DeepSeek3_LNMLP_gateup_wgrad_mbs4_NT", 7168, 36864, 16384, false, true},
    {"DeepSeek3_Linear_attn_wgrad_mbs1_NT", 16384, 7168, 4096, false, true},
    {"DeepSeek3_Linear_attn_wgrad_mbs2_NT", 16384, 7168, 8192, false, true},
    {"DeepSeek3_LNLinear1_wgrad_mbs1_NT", 512, 32768, 4096, false, true},
    {"DeepSeek3_LNLinear1_wgrad_mbs2_NT", 512, 32768, 8192, false, true},
    {"DeepSeek3_LNLinear1_wgrad_mbs4_NT", 512, 32768, 16384, false, true},
    {"DeepSeek3_LNLinear0_wgrad_mbs1_NT", 1536, 24576, 4096, false, true},
    {"DeepSeek3_LNLinear0_wgrad_mbs2_NT", 1536, 24576, 8192, false, true},
    {"DeepSeek3_LNLinear0_wgrad_mbs4_NT", 1536, 24576, 16384, false, true},
    {"DeepSeek3_Linear1_wgrad_mbs1_NT", 7168, 576, 4096, false, true},
    {"DeepSeek3_Linear1_wgrad_mbs2_NT", 7168, 576, 8192, false, true},
    {"DeepSeek3_Linear1_wgrad_mbs4_NT", 7168, 576, 16384, false, true},
    {"DeepSeek3_Linear0_wgrad_mbs1_NT", 7168, 1536, 4096, false, true},
    {"DeepSeek3_Linear0_wgrad_mbs2_NT", 7168, 1536, 8192, false, true},
    {"DeepSeek3_Linear0_wgrad_mbs4_NT", 7168, 1536, 16384, false, true},
    {"DeepSeek3_ExpertMLP_gu_dgrad_mbs1_NN", 4096, 7168, 4096, false, false},
    {"DeepSeek3_ExpertMLP_gu_dgrad_mbs2_NN", 8192, 7168, 4096, false, false},
    {"DeepSeek3_ExpertMLP_gu_wgrad_mbs1_NT", 7168, 4096, 4096, false, true},
    {"DeepSeek3_ExpertMLP_gu_wgrad_mbs2_NT", 7168, 4096, 8192, false, true},
    {"DeepSeek3_ExpertMLP_gu_wgrad_mbs4_NT", 7168, 4096, 16384, false, true},
    {"DeepSeek3_ExpertMLP_dn_dgrad_mbs1_NN", 4096, 2048, 7168, false, false},
    {"DeepSeek3_ExpertMLP_dn_dgrad_mbs2_NN", 8192, 2048, 7168, false, false},
    {"DeepSeek3_ExpertMLP_dn_dgrad_mbs4_NN", 16384, 2048, 7168, false, false},
    {"DeepSeek3_ExpertMLP_dn_wgrad_mbs1_NT", 2048, 7168, 4096, false, true},
    {"DeepSeek3_ExpertMLP_dn_wgrad_mbs2_NT", 2048, 7168, 8192, false, true},
    {"DeepSeek3_ExpertMLP_dn_wgrad_mbs4_NT", 2048, 7168, 16384, false, true},
    // DeepSeek4 (from https://amd-hub.atlassian.net/browse/AIHPBLAS-3861)
    {"DeepSeek4_M6144_N32_K7168_TN", 6144, 32, 7168, true, false},
    {"DeepSeek4_M6144_N64_K7168_TN", 6144, 64, 7168, true, false},
    {"DeepSeek4_M6144_N96_K7168_TN", 6144, 96, 7168, true, false},
    {"DeepSeek4_M6144_N128_K7168_TN", 6144, 128, 7168, true, false},
    {"DeepSeek4_M6144_N160_K7168_TN", 6144, 160, 7168, true, false},
    {"DeepSeek4_M6144_N192_K7168_TN", 6144, 192, 7168, true, false},
    {"DeepSeek4_M6144_N224_K7168_TN", 6144, 224, 7168, true, false},
    {"DeepSeek4_M6144_N256_K7168_TN", 6144, 256, 7168, true, false},
    {"DeepSeek4_M6144_N288_K7168_TN", 6144, 288, 7168, true, false},
    {"DeepSeek4_M6144_N320_K7168_TN", 6144, 320, 7168, true, false},
    {"DeepSeek4_M6144_N352_K7168_TN", 6144, 352, 7168, true, false},
    {"DeepSeek4_M6144_N384_K7168_TN", 6144, 384, 7168, true, false},
    {"DeepSeek4_M6144_N416_K7168_TN", 6144, 416, 7168, true, false},
    {"DeepSeek4_M6144_N448_K7168_TN", 6144, 448, 7168, true, false},
    {"DeepSeek4_M6144_N480_K7168_TN", 6144, 480, 7168, true, false},
    {"DeepSeek4_M6144_N512_K7168_TN", 6144, 512, 7168, true, false},
    {"DeepSeek4_M6144_N544_K7168_TN", 6144, 544, 7168, true, false},
    {"DeepSeek4_M6144_N576_K7168_TN", 6144, 576, 7168, true, false},
    {"DeepSeek4_M6144_N640_K7168_TN", 6144, 640, 7168, true, false},
    {"DeepSeek4_M6144_N800_K7168_TN", 6144, 800, 7168, true, false},
    {"DeepSeek4_M6144_N832_K7168_TN", 6144, 832, 7168, true, false},
    {"DeepSeek4_M7168_N32_K3072_TN", 7168, 32, 3072, true, false},
    {"DeepSeek4_M7168_N64_K3072_TN", 7168, 64, 3072, true, false},
    {"DeepSeek4_M7168_N96_K3072_TN", 7168, 96, 3072, true, false},
    {"DeepSeek4_M7168_N128_K3072_TN", 7168, 128, 3072, true, false},
    {"DeepSeek4_M7168_N160_K3072_TN", 7168, 160, 3072, true, false},
    {"DeepSeek4_M7168_N192_K3072_TN", 7168, 192, 3072, true, false},
    {"DeepSeek4_M7168_N224_K3072_TN", 7168, 224, 3072, true, false},
    {"DeepSeek4_M7168_N256_K3072_TN", 7168, 256, 3072, true, false},
    {"DeepSeek4_M7168_N288_K3072_TN", 7168, 288, 3072, true, false},
    {"DeepSeek4_M7168_N320_K3072_TN", 7168, 320, 3072, true, false},
    {"DeepSeek4_M7168_N352_K3072_TN", 7168, 352, 3072, true, false},
    {"DeepSeek4_M7168_N384_K3072_TN", 7168, 384, 3072, true, false},
    {"DeepSeek4_M7168_N416_K3072_TN", 7168, 416, 3072, true, false},
    {"DeepSeek4_M7168_N448_K3072_TN", 7168, 448, 3072, true, false},
    {"DeepSeek4_M7168_N480_K3072_TN", 7168, 480, 3072, true, false},
    {"DeepSeek4_M7168_N512_K3072_TN", 7168, 512, 3072, true, false},
    {"DeepSeek4_M7168_N544_K3072_TN", 7168, 544, 3072, true, false},
    {"DeepSeek4_M7168_N576_K3072_TN", 7168, 576, 3072, true, false},
    {"DeepSeek4_M7168_N640_K3072_TN", 7168, 640, 3072, true, false},
    {"DeepSeek4_M7168_N800_K3072_TN", 7168, 800, 3072, true, false},
    {"DeepSeek4_M7168_N832_K3072_TN", 7168, 832, 3072, true, false},
    // Qwen3
    {"Qwen3_LNLinear_QKV_fwd_mbs1_TN", 4096, 9216, 4096, true, false},
    {"Qwen3_LNLinear_QKV_fwd_mbs2_TN", 8192, 9216, 4096, true, false},
    {"Qwen3_LNLinear_QKV_fwd_mbs4_TN", 16384, 9216, 4096, true, false},
    {"Qwen3_Linear_attn_fwd_mbs1_TN", 4096, 4096, 8192, true, false},
    {"Qwen3_Linear_attn_fwd_mbs2_TN", 8192, 4096, 8192, true, false},
    {"Qwen3_Linear_attn_fwd_mbs4_TN", 16384, 4096, 8192, true, false},
    {"Qwen3_Linear_attn_wgrad_mbs1_NT", 8192, 4096, 4096, false, true},
    {"Qwen3_Linear_attn_wgrad_mbs4_NT", 8192, 4096, 16384, false, true},
    {"Qwen3_LNLinear_QKV_wgrad_mbs2_NT", 4096, 9216, 8192, false, true},
    {"Qwen3_LNLinear_QKV_wgrad_mbs4_NT", 4096, 9216, 16384, false, true},
};

//  A, B, Bias, Gelu, D
//  Bias type choose as bf16 in use_fp8, D_type otherwise
//  Gelu type the same as Bias_Type

using fp32=float;
using fp8=fp8e4m3;
using bf8=fp8e5m2;

using Layout = std::pair<bool,bool>;// {transa, transb}
static const Layout kNN{false,false};
static const Layout kTN{true ,false};
static const Layout kNT{false,true };
static const Layout kTT{true ,true };

static const std::vector<Layout> kLayouts = { kNN, kTN, kNT };

using TShape = std::vector<size_t>;

// Sets an environment variable and restores its previous state on destruction, so that a test
// does not change the GEMM backend of the tests that run after it.
class ScopedEnv {
 public:
  // A null `value` unsets the variable.
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      old_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (old_) {
      setenv(name_.c_str(), old_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> old_;
};

static const char* const kHipKittens = "hipkittens";
static const char* const kHipBLASLt = "hipblaslt";

// Runs `gemm` and, if `backend` is not null, checks that every dense GEMM it launched ran on that
// backend. TE reports the backend of each GEMM on stdout under NVTE_LOG_GEMM_CONFIG=1; that log is
// returned.
template <typename Gemm>
std::string run_gemm_on(const char* backend, const Gemm& gemm) {
  if (backend == nullptr) {
    gemm();
    return "";
  }
  const std::string tag = "[GEMM] backend=";
  std::string log;
  {
    ScopedEnv log_config("NVTE_LOG_GEMM_CONFIG", "1");
    testing::internal::CaptureStdout();
    try {
      gemm();
    } catch (...) {
      std::cout << testing::internal::GetCapturedStdout();
      throw;
    }
    log = testing::internal::GetCapturedStdout();
  }
  size_t launched = 0;
  for (size_t pos = log.find(tag); pos != std::string::npos; pos = log.find(tag, pos + 1)) {
    const size_t begin = pos + tag.size();
    EXPECT_EQ(log.substr(begin, log.find(' ', begin) - begin), backend)
        << log.substr(pos, log.find('\n', pos) - pos);
    launched++;
  }
  EXPECT_GT(launched, 0u) << "TE did not report a GEMM backend";
  return log;
}

// Checks the kernel that HipKittens reported for a GEMM: `plan` is the tail of the log line,
// "tile=<M>x<N> splits=<S> persistent=<0|1> multicast=<0|1>". The plans are those of gfx1250;
// gfx1250-strict has no cluster kernels and picks other plans, so nothing is asserted there.
static void expect_gemm_plan(const std::string& log, const cudaDeviceProp& prop, const char* plan) {
#ifdef __HIP_PLATFORM_AMD__
  if (std::string(prop.gcnArchName).find("-strict") != std::string::npos) {
    return;
  }
#endif
  EXPECT_NE(log.find(std::string(" ") + plan + "\n"), std::string::npos) << "expected " << plan << ", got " << log;
}

// The backend a test must run on: asserted on gfx1250, where it is known for every GEMM a test
// launches. On other GPUs HipKittens can decline a shape and fall back, so nothing is asserted.
static const char* expected_backend(const cudaDeviceProp& prop, bool force_hipblaslt) {
#ifdef __HIP_PLATFORM_AMD__
  if (prop.major == 12 && prop.minor == 5) {
    return force_hipblaslt ? kHipBLASLt : kHipKittens;
  }
#endif
  return nullptr;
}
}  // namespace


__device__ __host__ __forceinline__ float ref_gelu(float x){
  float cdf = 0.5f * (1.0f + tanhf((0.7978845608028654f * (x + 0.044715f * x * x * x))));
  return x * cdf;
}

template <typename A_Type, typename B_Type, typename Bias_Type,
          typename Gelu_Type, typename D_Type>
__global__ void compute_ref_kernel(
  const A_Type* __restrict__ a_data,
  const B_Type* __restrict__ b_data,
  float a_scale_inv_scalar,                       // used when mxfp8 == false
  float b_scale_inv_scalar,
  const fp8e8m0* __restrict__ a_scale_inv_mxfp8,  // used when mxfp8 == true
  const fp8e8m0* __restrict__ b_scale_inv_mxfp8,
  size_t a_scale_ld,
  size_t b_scale_ld,
  bool a_scale_is_colwise,
  bool b_scale_is_colwise,
  const Bias_Type* __restrict__ bias_data,
  float d_scale,
  size_t m, size_t k, size_t n,
  D_Type* __restrict__ d_data,
  float* __restrict__ d_amax,
  Gelu_Type* __restrict__ gelu_data,
  bool transa,
  bool transb,
  bool is_fp8_output,
  bool a_is_colwise,
  bool b_is_colwise,
  bool use_mxfp8)
{
  const size_t jj = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t ii = blockIdx.y * blockDim.y + threadIdx.y;

  const bool in_range = (ii < m) && (jj < n);

  float val = 0.0f;

  if (in_range) {
    for (size_t kk = 0; kk < k; ++kk) {
      size_t a_idx = 0;
      size_t b_idx = 0;

      if (use_mxfp8) {
        a_idx = transa ? (ii * k + kk) : (kk * m + ii);
        b_idx = transb ? (kk * n + jj) : (jj * k + kk);
      } else {
        // Non-MXFP8 FP8 path may use explicit transpose buffers (cpu_rowwise_to_columnwise),
        // so indexing depends on which backing buffer is passed in.
        a_idx = a_is_colwise ? (ii * k + kk)
                             : (transa ? (ii * k + kk) : (kk * m + ii));

        b_idx = b_is_colwise ? (jj * k + kk)
                             : (transb ? (kk * n + jj) : (jj * k + kk));
      }

      float a_scale_inv_val = a_scale_inv_scalar;
      float b_scale_inv_val = b_scale_inv_scalar;

      if (a_scale_inv_mxfp8) {
        const size_t kc = kk / 32;

        const size_t a_scale_idx =
            a_scale_is_colwise ? (kc * a_scale_ld + ii) : (ii * a_scale_ld + kc);
        const size_t b_scale_idx =
            b_scale_is_colwise ? (kc * b_scale_ld + jj) : (jj * b_scale_ld + kc);

        a_scale_inv_val = exp2f(a_scale_inv_mxfp8[a_scale_idx] - 127.0f);
        b_scale_inv_val = exp2f(b_scale_inv_mxfp8[b_scale_idx] - 127.0f);
      }

      const float a_val = static_cast<float>(a_data[a_idx]);
      const float b_val = static_cast<float>(b_data[b_idx]);

      val += a_scale_inv_val * a_val * b_scale_inv_val * b_val;
    }

    if (bias_data) {
      val += static_cast<float>(bias_data[ii]);
    }

    if (gelu_data) {
      gelu_data[ii + jj * m] = static_cast<Gelu_Type>(val);
      val = ref_gelu(val);
    }

    const float scaled = val * d_scale;
    d_data[ii + jj * m] = static_cast<D_Type>(scaled);
  }

  // Blockwise reduction for amax
  if (is_fp8_output && d_amax) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    extern __shared__ float s_amax[];

    // Out-of-range threads contribute 0
    s_amax[tid] = in_range ? fabsf(val) : 0.0f;
    __syncthreads();

    for (int offset = nthreads / 2; offset > 0; offset /= 2) {
      if (tid < offset) {
        s_amax[tid] = fmaxf(s_amax[tid], s_amax[tid + offset]);
      }
      __syncthreads();
    }

    if (tid == 0) {
      const float block_max = s_amax[0];
      atomicMax(d_amax, block_max);
    }
  }
}



struct TestParams {
  size_t m;
  size_t k;
  size_t n;
  bool use_bias;
  bool use_gelu;
  bool transa;
  bool transb;
  NVTEScalingMode scaling_mode;
  bool force_hipblaslt;
  bool mxfp4_swizzled = false;  // MXFP4 only: emit pre-swizzled scales + GEMM mode 1001
};


template <typename A_Type, typename B_Type, typename Bias_Type,
          typename Gelu_Type, typename D_Type>
static void run_reference(
    const TestParams& params,
    Tensor& A,
    Tensor& B,
    const Tensor* Bias,                 // nullable
    Tensor& D_for_scale,
    Tensor& RefD,
    Tensor* RefPreGeluOut)              // nullable
{
  const bool use_mxfp8 = (params.scaling_mode == NVTE_MXFP8_1D_SCALING);

  const bool is_fp8_output = test::isFp8Type(test::TypeInfo<D_Type>::dtype);

  // Only FP8 output has a scale (set via setRandomScale); non-FP8 output is unscaled.
  const float d_scale = is_fp8_output ? D_for_scale.scale() : 1.0f;

  const bool a_use_colwise = (!params.transa) && A.columnwise();
  const bool b_use_colwise = ( params.transb) && B.columnwise();

  const A_Type* a_dev = static_cast<const A_Type*>(
      a_use_colwise ? A.columnwise_dptr() : A.rowwise_dptr());

  const B_Type* b_dev = static_cast<const B_Type*>(
      b_use_colwise ? B.columnwise_dptr() : B.rowwise_dptr());

  // scaling inputs
  float a_scale_inv_scalar = 1.0f;
  float b_scale_inv_scalar = 1.0f;

  const fp8e8m0* a_scale_dev = nullptr;
  const fp8e8m0* b_scale_dev = nullptr;
  size_t a_scale_ld = 0;
  size_t b_scale_ld = 0;
  bool a_scale_is_colwise = !params.transa;
  bool b_scale_is_colwise =  params.transb;

  if (use_mxfp8) {
    a_scale_dev = static_cast<const fp8e8m0*>(
        a_scale_is_colwise ? A.columnwise_scale_inv_dptr() : A.rowwise_scale_inv_dptr());
    b_scale_dev = static_cast<const fp8e8m0*>(
        b_scale_is_colwise ? B.columnwise_scale_inv_dptr() : B.rowwise_scale_inv_dptr());

    const NVTEShape a_s = a_scale_is_colwise ? A.columnwise_scale_inv_shape() : A.rowwise_scale_inv_shape();
    const NVTEShape b_s = b_scale_is_colwise ? B.columnwise_scale_inv_shape() : B.rowwise_scale_inv_shape();
    NVTE_CHECK(a_s.ndim == 2 && b_s.ndim == 2, "Expected 2D MXFP8 scale_inv");
    a_scale_ld = a_s.data[1];
    b_scale_ld = b_s.data[1];
  } else {
    // Per-tensor scale_inv exists only for FP8 inputs; non-FP8 inputs stay at 1.0.
    if (test::isFp8Type(test::TypeInfo<A_Type>::dtype)) a_scale_inv_scalar = A.rowwise_scale_inv();
    if (test::isFp8Type(test::TypeInfo<B_Type>::dtype)) b_scale_inv_scalar = B.rowwise_scale_inv();
  }

  // optional bias device pointer
  const Bias_Type* bias_dev = nullptr;
  if (Bias) {
    bias_dev = static_cast<const Bias_Type*>(Bias->rowwise_dptr());
  }

  D_Type* d_refD = static_cast<D_Type*>(RefD.rowwise_dptr());

  Gelu_Type* d_refGelu = nullptr;
  float* d_refAmax = nullptr;

  if (RefPreGeluOut) {
    d_refGelu = static_cast<Gelu_Type*>(RefPreGeluOut->rowwise_dptr());
  }

  if (is_fp8_output) {
    d_refAmax = static_cast<float*>(RefD.amax_dptr());
    if (d_refAmax)
      NVTE_CHECK_CUDA(cudaMemset(d_refAmax, 0, sizeof(float)));
  }

  // Kernel launch
  dim3 block(16, 16);
  dim3 grid((unsigned)((params.n + block.x - 1) / block.x),
            (unsigned)((params.m + block.y - 1) / block.y));

  const size_t shmem_bytes = size_t(block.x) * size_t(block.y) * sizeof(float);

  compute_ref_kernel<A_Type, B_Type, Bias_Type, Gelu_Type, D_Type>
      <<<grid, block, shmem_bytes, 0>>>(
          a_dev,
          b_dev,
          a_scale_inv_scalar,
          b_scale_inv_scalar,
          a_scale_dev,
          b_scale_dev,
          a_scale_ld,
          b_scale_ld,
          a_scale_is_colwise,
          b_scale_is_colwise,
          bias_dev,
          d_scale,
          params.m, params.k, params.n,
          d_refD,
          d_refAmax,
          d_refGelu,
          params.transa,
          params.transb,
          is_fp8_output,
          a_use_colwise,
          b_use_colwise,
          use_mxfp8);

  NVTE_CHECK_CUDA(cudaGetLastError());
}


constexpr size_t kBlockLen = 128;

// Blockwise FP8 reference, TN layout: D[j*m + i] = sum_kk sA * sB * A[i*k + kk] * B[j*k + kk]
// Both FP8 encodings are one byte, so operands are read as bytes and decoded per element rather
// than adding a template axis that would multiply with the output type.
__device__ inline float ref_fp8_read(const uint8_t* p, size_t idx, bool is_e5m2) {
  if (is_e5m2) return static_cast<float>(reinterpret_cast<const fp8e5m2*>(p)[idx]);
  return static_cast<float>(reinterpret_cast<const fp8e4m3*>(p)[idx]);
}

__global__ void blockwise_ref_kernel(const uint8_t* __restrict__ a,
                                     const uint8_t* __restrict__ b,
                                     const float* __restrict__ a_scale,
                                     const float* __restrict__ b_scale,
                                     size_t m, size_t k, size_t n, bool a_2d,
                                     bool a_is_e5m2, bool b_is_e5m2,
                                     float* __restrict__ d) {
  const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= m || j >= n) return;

  const size_t k_blocks = (k + kBlockLen - 1) / kBlockLen;
  float acc = 0.0f;
  for (size_t kk = 0; kk < k; ++kk) {
    const size_t kb = kk / kBlockLen;
    const float sa = a_2d ? a_scale[(i / kBlockLen) * k_blocks + kb] : a_scale[kb * m + i];
    acc += sa * b_scale[kb * n + j] * ref_fp8_read(a, i * k + kk, a_is_e5m2) *
           ref_fp8_read(b, j * k + kk, b_is_e5m2);
  }
  // FP32, not the output type: the epilogue runs on the unrounded product.
  d[j * m + i] = acc;
}

// dgelu, written out rather than taken from common/util/math.h: a reference that calls the
// implementation's own function cannot catch a bug in it.
__device__ __host__ inline float ref_dgelu(float x) {
  const float t = tanhf(0.79788456f * x * (1.f + 0.044715f * x * x));
  return 0.5f * x * ((1.f - t * t) * (0.79788456f + 0.1070322243f * x * x)) + 0.5f * (1.f + t);
}

// out_dtype is only ever one of these three -- BlockwiseParams allows no other, and the kernel's
// own dispatch agrees.  test_common.h's TYPE_SWITCH_ALL would additionally instantiate the fp8,
// fp4 and integer cases, which cannot occur here and for which the float conversions below are
// not meaningful.  A local switch keeps this test to its own domain without reaching into
// transformer_engine/common/common.h, which is not a public header.
#define BLOCKWISE_OUT_TYPE_SWITCH(dtype, type, ...)                            \
  switch (dtype) {                                                             \
    case DType::kFloat32: { using type = float; { __VA_ARGS__ } } break;       \
    case DType::kFloat16: { using type = fp16;  { __VA_ARGS__ } } break;       \
    case DType::kBFloat16: { using type = bf16; { __VA_ARGS__ } } break;       \
    default: GTEST_FAIL() << "unsupported blockwise output dtype";             \
  }

// The fused epilogue, applied to that product and then converted to the output type.
//
// The order is the kernel's and is not arbitrary: the accumulate term rounds to the output type
// before adding the prior value, so bias must go in before that rounding.
//
// `d` is [n][m], so (i, j) is d[j * m + i] and bias is indexed by i, the contiguous axis.
template <typename OutType>
__global__ void blockwise_ref_epilogue(const float* __restrict__ product,
                                       const bf16* __restrict__ bias,
                                       const OutType* __restrict__ gelu_aux,
                                       const OutType* __restrict__ d_prior, float beta,
                                       size_t m, size_t n, OutType* __restrict__ d) {
  const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= m || j >= n) return;
  const size_t idx = j * m + i;

  float x = product[idx];
  if (bias != nullptr) x += static_cast<float>(bias[i]);
  if (beta != 0.0f) {
    x = static_cast<float>(static_cast<OutType>(x));
    x += beta * static_cast<float>(d_prior[idx]);
  }
  if (gelu_aux != nullptr) x *= ref_dgelu(static_cast<float>(gelu_aux[idx]));
  d[idx] = static_cast<OutType>(x);
}


template <typename Type>
void cpu_rowwise_to_columnwise(
  size_t m, size_t n,
  const Type* rowwise_ptr, 
  Type* columnwise_ptr){
  
  for(size_t ii = 0; ii < m; ii++){
    for(size_t jj = 0; jj < n; jj++){
      columnwise_ptr[jj*m + ii] = rowwise_ptr[ii*n + jj];
    }
  }
}

// Swizzle MXFP8 scale_inv of a test::Tensor in-place for gfx1250.
static void swizzle_mxfp8_scales(test::Tensor &t, bool rowwise) {
  using namespace transformer_engine;
  void *scale_ptr = rowwise ? t.rowwise_scale_inv_dptr()
                            : t.columnwise_scale_inv_dptr();
  if (!scale_ptr) return;
  const NVTEShape scale_shape = rowwise ? t.rowwise_scale_inv_shape()
                                        : t.columnwise_scale_inv_shape();
  const NVTEShape data_shape = rowwise ? t.rowwise_shape()
                                       : t.columnwise_shape();
  size_t num_scales = 1;
  for (size_t d = 0; d < scale_shape.ndim; d++) num_scales *= scale_shape.data[d];
  uint8_t *d_tmp = nullptr;
  NVTE_CHECK_CUDA(cudaMalloc(&d_tmp, num_scales));
  TensorWrapper input_tw(NVTE_MXFP8_1D_SCALING);
  TensorWrapper output_tw(NVTE_MXFP8_1D_SCALING);
  output_tw.set_with_gemm_swizzled_scales(true);
  if (rowwise) {
    input_tw.set_rowwise_data(nullptr, t.dtype(), data_shape);
    input_tw.set_rowwise_scale_inv(scale_ptr, DType::kFloat8E8M0, scale_shape);
    output_tw.set_rowwise_data(nullptr, t.dtype(), data_shape);
    output_tw.set_rowwise_scale_inv(d_tmp, DType::kFloat8E8M0, scale_shape);
  } else {
    input_tw.set_columnwise_data(nullptr, t.dtype(), data_shape);
    input_tw.set_columnwise_scale_inv(scale_ptr, DType::kFloat8E8M0, scale_shape);
    output_tw.set_columnwise_data(nullptr, t.dtype(), data_shape);
    output_tw.set_columnwise_scale_inv(d_tmp, DType::kFloat8E8M0, scale_shape);
  }
  nvte_swizzle_scaling_factors(input_tw.data(), output_tw.data(), 0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  NVTE_CHECK_CUDA(cudaMemcpy(scale_ptr, d_tmp, num_scales, cudaMemcpyDeviceToDevice));
  t.set_with_gemm_swizzled_scales(true);
  NVTE_CHECK_CUDA(cudaFree(d_tmp));
}

std::pair<double, double> getTestTolerances(const DType type, bool use_fp8, bool use_mxfp8) {
  auto [atol, rtol] = getTolerances(type);

  //relax for certain prime number gemm
  if (type == DType::kFloat32) {
    atol = 1e-5;
  }
  // relax for certain FP8 gemm with hipblaslt
  if (use_mxfp8) {
    atol = 1e-3;
    rtol = std::max(rtol, 1e-3);
    // gfx950 MXFP8 GEMMs can show larger numerical variance
    // Relax tolerances to avoid flaky failures.
    cudaDeviceProp prop;
    (void)cudaGetDeviceProperties(&prop, 0);
    if (prop.major == 9 && prop.minor == 5) {
      rtol = std::max(rtol, 6e-2);
    }
  }
  else if (use_fp8) {
    atol = 1e-3;
    rtol = std::max(rtol, 1e-2);
    // gfx950 FP8 GEMMs can show larger numerical variance
    cudaDeviceProp prop;
    (void)cudaGetDeviceProperties(&prop, 0);
    if (prop.major == 9 && prop.minor == 5) {
      atol = std::max(atol, 3e-3);
      rtol = std::max(rtol, 2e-2);
    }
  }
  else if (type == DType::kBFloat16) {
    //relax for certain prime number TN gemm
    rtol = 5e-2;
  }
  else if (type == DType::kFloat32) {
    rtol = 1e-5;
  }
  return {atol, rtol};
}


std::optional<std::string> checkMxFP8Support(const TestParams& params, const cudaDeviceProp& prop) {
  if (params.scaling_mode != NVTEScalingMode::NVTE_MXFP8_1D_SCALING) {
    return std::nullopt;
  }
#ifdef __HIP_PLATFORM_AMD__
  if (!(prop.major == 9 && prop.minor >= 5) && !(prop.major == 12 && prop.minor >= 5)) {
    return "MXFP8 requires gfx950 or newer";
  }
#endif
  if (params.m % 16 || params.n % 16) {
    return "MXFP8 requires M & N to be multiples of 16";
  }

#ifdef __HIP_PLATFORM_AMD__
  const size_t required_k_multiple = (prop.major == 12 && prop.minor == 5) ? 32 : 128;
#else
  const size_t required_k_multiple = 128;
#endif
  if (params.k % required_k_multiple) {
    return "MXFP8 requires K to be a multiple of " + std::to_string(required_k_multiple);
  }

  if (params.force_hipblaslt) {
    return std::nullopt;
  }
#ifdef __HIP_PLATFORM_AMD__
  if (prop.major == 12 && prop.minor == 5) {
    if (params.use_gelu && !(params.transa && !params.transb)) {
      return "HipKittens on gfx1250 has GELU epilogues for TN only";
    }
    return std::nullopt;
  }
  if (!(prop.major == 9 && (prop.minor == 4 || prop.minor == 5))) {
    return "HipKittens requires gfx942 or gfx950";
  }
  if (params.m % 256 || params.n % 256 || params.k < 256) {
    return "HipKittens requires M and N 256-aligned, K >= 256";
  }
  return std::nullopt;
#else
  return "HipKittens requires ROCm";
#endif
}


template <typename A_Type, typename B_Type, typename Bias_Type, typename Gelu_Type, typename D_Type>
void performTest(const TestParams& params) {
  DType atype = TypeInfo<A_Type>::dtype;
  DType btype = TypeInfo<B_Type>::dtype;
  DType bias_type = TypeInfo<Bias_Type>::dtype;
  DType gelu_type = TypeInfo<Gelu_Type>::dtype;
  DType dtype = TypeInfo<D_Type>::dtype;

  const bool has_fp8 = isFp8Type(atype) || isFp8Type(btype);

  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);

  const bool use_mxfp8 = (params.scaling_mode == NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  const bool use_hipkittens_mxfp8 = use_mxfp8 && !params.force_hipblaslt;
  if (use_mxfp8)
  {
    if (!has_fp8) {
      GTEST_SKIP() << "MXFP8 scaling mode requires Float8 types";
    }
    if (auto reason = checkMxFP8Support(params, prop))
    {
      GTEST_SKIP() << *reason;
    }
  }

#ifdef __HIP_PLATFORM_AMD__
  if (!use_mxfp8 && !params.force_hipblaslt &&
      !(prop.major == 12 && prop.minor == 5 && (atype == DType::kBFloat16 || atype == DType::kFloat16))) {
    GTEST_SKIP() << "HipKittens 16-bit GEMM requires gfx1250 and BF16 or FP16 inputs";
  }
  if (!use_mxfp8 && !params.force_hipblaslt && params.use_gelu && !(params.transa && !params.transb)) {
    GTEST_SKIP() << "HipKittens 16-bit GEMM with GELU is TN only";
  }

  #if HIP_VERSION < 70200000
    if (prop.major == 9 && prop.minor == 5 &&
        params.transa && !params.transb &&
        params.m == 2304 && params.k == 768 && params.n == 4096) {
      GTEST_SKIP() << "Skip TN 2304x768x4096 on gfx950 for ROCm < 7.2";
    }
  #endif

  // Enable FP8 GEMM + GELU fusion tests only on MI300 (gfx942) with ROCm > 7.0.
  // hipBLASLt currently supports this config only
  bool fp8_gelu_fusion_config = false;
  #if HIP_VERSION >= 70000000
    if (prop.major == 9 && prop.minor == 4)
    {
      fp8_gelu_fusion_config = atype == DType::kFloat8E4M3 &&
                              btype == DType::kFloat8E4M3 &&
                              dtype == DType::kFloat8E4M3 &&
                              (params.use_gelu && gelu_type == DType::kFloat16) &&
                              (!params.use_bias || bias_type == DType::kFloat16);
    }
  #endif

  if (has_fp8)
  {
    const bool fp8_supported = (prop.major == 9 && prop.minor >= 4) || prop.major >= 12;
    if (!fp8_supported) {
      GTEST_SKIP() << "FP8 is not supported in current config";
    }
    if (params.use_gelu && !fp8_gelu_fusion_config && !use_hipkittens_mxfp8) {
      GTEST_SKIP() << "FP8 GEMM with GELU is not supported in current config";
    }
    if (params.use_bias && dtype == DType::kFloat16) {
      GTEST_SKIP() << "FP8 GEMM with bias and FP16 output is not supported";
    }
  }
  //hipBLASLt specific MXFP8 limitations
  if (use_mxfp8 && !use_hipkittens_mxfp8) {
    if (isFp8Type(dtype)) {
      GTEST_SKIP() << "MXFP8 GEMM with float8 output is not supported by hipBLASLt";
    }
    if (params.use_bias) {
      GTEST_SKIP() << "MXFP8 GEMM with bias is not supported by hipBLASLt";
    }
  }

  if (prop.major == 9 && prop.minor == 5) //gfx950 specific hipblasLt limitations
  {
    if (isFp8Type(dtype)) {
      GTEST_SKIP() << "GEMM with float8 output is not supported";
    }
    if (params.use_gelu && dtype == DType::kBFloat16 && !use_hipkittens_mxfp8) {
      GTEST_SKIP() << "BF16 GEMM with GELU is not supported in current config";
    }
    if constexpr ((std::is_same_v<A_Type, bf8> || std::is_same_v<B_Type, bf8>) &&
                   std::is_same_v<D_Type, fp32>) {
      if (params.use_bias) {
        GTEST_SKIP() << "FP8 GEMM with bias is not supported in current config";
      }
    }
  }
  else if (prop.major == 9 && prop.minor == 4) //gfx942 specific hipblasLt limitations
  {
#if HIP_VERSION < 70100000
    if (params.use_gelu && dtype == DType::kBFloat16 && !params.transa) {
      GTEST_SKIP() << "BF16 GEMM with GELU is not supported in current config";
    }
#endif
    if constexpr (std::is_same_v<D_Type, fp8> && std::is_same_v<Bias_Type, bf16>) {
      if (params.use_bias && !fp8_gelu_fusion_config) {
        GTEST_SKIP() << "GEMM with BF16 bias and FP8 output is not supported in current config";
      }
    }
  }
  else if (prop.major == 12 && prop.minor == 5) //gfx1250 specific hipblasLt limitations
  {
    if (isFp8Type(dtype)) {
      GTEST_SKIP() << "GEMM with float8 output is not supported";
    }
    const bool hk_gelu = !params.force_hipblaslt && params.transa && !params.transb;
    if (params.use_gelu && (dtype == DType::kFloat32 || dtype == DType::kBFloat16) && !hk_gelu) {
      GTEST_SKIP() << "FP32 and BF16 GEMM with GELU is not supported in current config";
    }
    if (params.use_gelu && params.force_hipblaslt && !has_fp8 && atype == DType::kFloat16 &&
        params.transa && !params.transb) {
      GTEST_SKIP() << "FP16 TN GEMM with GELU runs on HipKittens even if hipBLASLt is requested";
    }
  }
#endif

  // FP8 GEMM path needs columnwise data for A/B tensor with non TN layout
  const bool a_colwise = !params.transa && isFp8Type(atype);
  const bool b_colwise = params.transb && isFp8Type(btype);
  Tensor A("A", params.transa ? TShape{ params.m, params.k } : TShape{ params.k, params.m },
    atype, (!a_colwise || !use_mxfp8), a_colwise, params.scaling_mode);
  Tensor B("B", params.transb ? TShape{ params.k, params.n } : TShape{ params.n, params.k },
    btype, (!b_colwise || !use_mxfp8), b_colwise, params.scaling_mode);

  Tensor D("D", TShape{ params.n, params.m }, dtype);
  Tensor bias;
  if(params.use_bias){
    bias = Tensor("bias", TShape{params.m}, bias_type);
  }
  Tensor pre_gelu_out;
  if(params.use_gelu){
    pre_gelu_out = Tensor("pre_gelu_out", TShape{ params.n, params.m }, gelu_type);
  }
  
  //initialize the data and scale inv of A, B
  //fillUniform does not initialize columnwise data if rowwise data exist
  fillUniform(&A);
  if (a_colwise && !use_mxfp8) {
    // A must be of shape k, m
    cpu_rowwise_to_columnwise(params.k, params.m,
      A.rowwise_cpu_dptr<A_Type>(), A.columnwise_cpu_dptr<A_Type>());
    // sync the columnwise data on GPU as well
    A.from_cpu();
  }
  fillUniform(&B);
  if (b_colwise && !use_mxfp8) {
    // B must be of shape k, n
    cpu_rowwise_to_columnwise(params.k, params.n,
      B.rowwise_cpu_dptr<B_Type>(), B.columnwise_cpu_dptr<B_Type>());
    // sync the columnwise data on GPU as well
    B.from_cpu();
  }
  if(params.use_bias){
    fillUniform(&bias);
  }
  //initialize the scale of D
  if(isFp8Type(dtype)){
    setRandomScale(&D);
  }
  bool grad = false;
  bool accumulate = false;

  size_t workspace_size = 33'554'432;
#ifdef __HIP_PLATFORM_AMD__
  if ((prop.major == 9 && prop.minor == 5) || prop.major >= 12) {
    workspace_size = 134'217'728;
  }
#endif
  Tensor Workspace("Workspace", TShape{ workspace_size }, DType::kByte);

  //perform the reference gemm on GPU (before swizzle, which modifies scales in-place)
  Tensor RefD("RefD", TShape{ params.n, params.m }, dtype);
  Tensor RefPreGeluOut;

  if (params.use_gelu) {
    RefPreGeluOut = Tensor("RefPreGeluOut", TShape{ params.n, params.m }, gelu_type);
  }

  run_reference<A_Type, B_Type, Bias_Type, Gelu_Type, D_Type>(
    params,
    A,
    B,
    params.use_bias ? &bias : nullptr,
    D,
    RefD,
    params.use_gelu ? &RefPreGeluOut : nullptr);

  // On gfx1250, MXFP8 GEMMs expect pre-swizzled scales.
  if (use_mxfp8 && prop.major == 12 && prop.minor == 5) {
    swizzle_mxfp8_scales(A, !a_colwise);
    swizzle_mxfp8_scales(B, !b_colwise);
  }

  //perform the gemm in GPU
  run_gemm_on(expected_backend(prop, params.force_hipblaslt), [&] {
    nvte_cublas_gemm(A.data(),
                     B.data(),
                     D.data(),
                     bias.data(),
                     pre_gelu_out.data(),
                     params.transa,
                     params.transb,
                     grad,
                     Workspace.data(),
                     accumulate,
                     false,
                     prop.multiProcessorCount,
                     //default stream
                     0);
  });
  //copy the output results from GPU memory to CPU memory
  D.to_cpu();
  if(params.use_gelu){
    pre_gelu_out.to_cpu();
  }

  // check if error message happens in running                             
  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  //compare results
  auto [atol_amax, rtol_amax] = getTolerances(DType::kFloat32);
  if (isFp8Type(dtype)) {
    const float ref_amax_d = RefD.amax();
    compareResults("D_amax", D.amax(), ref_amax_d, atol_amax, rtol_amax);
  }

  auto [atol, rtol] = getTestTolerances(dtype, has_fp8, use_mxfp8);
  RefD.to_cpu();
  compareResults("D", D, RefD.rowwise_cpu_dptr<D_Type>(), true, atol, rtol);

  if(params.use_gelu){
    auto [atol, rtol] = getTestTolerances(gelu_type, has_fp8, use_mxfp8);
    RefPreGeluOut.to_cpu();
    compareResults("gelu", pre_gelu_out, RefPreGeluOut.rowwise_cpu_dptr<Gelu_Type>(), true, atol, rtol);
  }
}

#ifdef __HIP_PLATFORM_AMD__
template <typename A_Type, typename B_Type, typename D_Type>
void performDqTest(const TestParams &params) {
  DType atype = TypeInfo<A_Type>::dtype;
  DType btype = TypeInfo<B_Type>::dtype;
  DType dtype = TypeInfo<D_Type>::dtype;

  GTEST_ASSERT_TRUE(isFp8Type(atype) && isFp8Type(btype)) << "FP8/BF8 input datatype is expected";
  GTEST_ASSERT_FALSE(isFp8Type(dtype)) << "Non FP8/BF8 output datatype is expected";

  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);

  if (auto reason = checkMxFP8Support(params, prop))
  {
    GTEST_SKIP() << *reason;
  }
  if (params.use_bias || params.use_gelu) {
    GTEST_SKIP() << "DqGEMMTestSuite does not yet have reference for bias/gelu epilogues";
  }

  // hipBLASLt on gfx950 produces incorrect results for certain MXFP8
  // GEMMs with non-TN layouts.
  if (prop.major == 9 && prop.minor == 5) {
    const bool is_NT = !params.transa && params.transb;
    if (is_NT && params.m == 7168 && params.n == 576) {
      GTEST_SKIP() << "hipBLASLt MXFP8 non-TN GEMM with certain M/N is not supported on gfx950";
    }
  }

  DType ref_type = dtype;
  TShape a_shape = params.transa ? TShape{params.m, params.k} : TShape{params.k, params.m};
  TShape b_shape = params.transb ? TShape{params.k, params.n} : TShape{params.n, params.k};

  Tensor A_src("A", a_shape, ref_type);
  Tensor B_src("B", b_shape, ref_type);
  //initialize A, B
  fillUniform(&A_src);
  fillUniform(&B_src);

  // FP8 GEMM path needs columnwise data for A/B tensor with non TN layout
  Tensor A_fp8("A_fp8", a_shape, atype, params.transa, !params.transa,
               NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  Tensor B_fp8("B_fp8", b_shape, btype, !params.transb, params.transb,
               NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  nvte_quantize(A_src.data(), A_fp8.data(), 0);
  nvte_quantize(B_src.data(), B_fp8.data(), 0);

  Tensor A_ref("A_ref", a_shape, ref_type);
  Tensor B_ref("B_ref", b_shape, ref_type);
  nvte_dequantize(A_fp8.data(), A_ref.data(), 0);
  nvte_dequantize(B_fp8.data(), B_ref.data(), 0);

  // On gfx1250, MXFP8 GEMMs expect pre-swizzled scales.
  const bool a_colwise = !params.transa;
  const bool b_colwise = params.transb;
  if (prop.major == 12 && prop.minor == 5) {
    swizzle_mxfp8_scales(A_fp8, !a_colwise);
    swizzle_mxfp8_scales(B_fp8, !b_colwise);
  }

  Tensor bias;
  Tensor pre_gelu_out;

  Tensor Workspace("Workspace", TShape{67'108'864}, DType::kByte);

  //perform FP8 gemm and copy the output results from GPU memory to CPU memory
  Tensor D("D", TShape{params.n, params.m}, dtype);
  run_gemm_on(expected_backend(prop, params.force_hipblaslt), [&] {
    nvte_cublas_gemm(A_fp8.data(), B_fp8.data(), D.data(), bias.data(), pre_gelu_out.data(),
                     params.transa, params.transb, false, Workspace.data(), false, false,
                     prop.multiProcessorCount, 0);
  });
  D.to_cpu();


  //perform non-FP8 gemm and copy the output results from GPU memory to CPU memory
  // The reference always runs on hipBLASLt: a HipKittens reference would share the tile mapping,
  // epilogue and split-K code with the HipKittens MXFP8 GEMM under test and hide errors in them.
  Tensor D_ref("D", TShape{params.n, params.m}, dtype);
  {
    ScopedEnv reference_backend("NVTE_ROCM_USE_HIPBLASLT", "1");
    run_gemm_on(expected_backend(prop, true), [&] {
      nvte_cublas_gemm(A_ref.data(), B_ref.data(), D_ref.data(), bias.data(), pre_gelu_out.data(),
                       params.transa, params.transb, false, Workspace.data(), false, false,
                       prop.multiProcessorCount, 0);
    });
  }
  D_ref.to_cpu();

  // check if error message happens in running
  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  //compare results
  auto [atol, rtol] = getTestTolerances(dtype, true, true);
  compareResults("D", D, D_ref.rowwise_cpu_dptr<D_Type>(), true, atol, rtol);
}

// Native MXFP4 GEMM needs hipBLASLt >= 1.3. 
#define NVTE_HIPBLASLT_MXFP4_GEMM_SUPPORTED \
  ((HIPBLASLT_VERSION_MAJOR > 1) || (HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR >= 3))

#if NVTE_HIPBLASLT_MXFP4_GEMM_SUPPORTED
#include "gemm/rocm_fp4_e2m1_table.h"

// FP4 E2M1 value table
static const float kHostFP4E2M1Table[16] = NVTE_ROCM_FP4_E2M1_VALUES;

// Host replica of compute_scale_shuffle_index (cast_transpose_mxfp4_shuffled.cuh): maps a
// (data-row, scale-column) pair into the 32x8-tiled offset used by both the AITER a4w4 layout
// and hipBLASLt's pre-swizzled scale mode (BLK32_UE8M0_32_8_EXT, "1001"). scale_n_pad is the
// padded number of scale columns (== scale_inv shape[1]).
static inline size_t mxfp4_scale_shuffle_index(size_t row, size_t col, size_t scale_n_pad) {
  const size_t i0 = row / 32;
  const size_t i1 = (row % 32) / 16;
  const size_t i2 = row % 16;
  const size_t i3 = col / 8;
  const size_t i4 = (col % 8) / 4;
  const size_t i5 = col % 4;
  return i0 * (scale_n_pad / 8) * 256 + i3 * 256 + i5 * 64 + i2 * 4 + i4 * 2 + i1;  // 256 = 32*8
}

// CPU-dequantize an MXFP4 test::Tensor into the *logical* [R, C] operand (row-major, bf16),
// reading either its row-wise or its column-wise buffer.
//
// Both buffers have the same structure: FP4 values packed two-per-byte as [S, P/2], with one
// UE8M0 block scale per 32 elements along the packed dimension P. The views differ only in how
// (S, P) map to the logical (row, col):
//   - row-wise:    S = R, P = C  ->  logical (r, c) = (s, p)
//   - column-wise: S = C, P = R  ->  logical (r, c) = (p, s)  (buffer physically holds the
//                                    transpose [C, R/2])
// Writing dst in logical [R, C] order yields exactly what nvte_dequantize produces for MXFP8,
// which is what CanonicalizeGemmInput consumes for the non-transposed operand in non-TN layouts.
//
// When the tensor carries pre-swizzled scales (with_gemm_swizzled_scales), the E8M0 bytes are
// read through the 32x8 tile mapping instead of the plain linear layout.
static void dequantize_mxfp4_to_bf16(test::Tensor &src_fp4, test::Tensor &dst_bf16,
                                     bool swizzled_scales, bool columnwise) {
  const NVTEShape data_shape = columnwise ? src_fp4.columnwise_shape() : src_fp4.rowwise_shape();
  NVTE_CHECK(data_shape.ndim == 2, "Expected 2D MXFP4 data");
  const size_t R = data_shape.data[0];   // logical rows
  const size_t C = data_shape.data[1];   // logical cols
  const size_t S = columnwise ? C : R;   // stored-major dimension
  const size_t P = columnwise ? R : C;   // packed/scaled dimension (two FP4 per byte)
  NVTE_CHECK((P % 2) == 0, "MXFP4 packed dimension must be even (two-per-byte packing)");

  const size_t packed_bytes = S * (P / 2);
  std::vector<uint8_t> h_data(packed_bytes);
  NVTE_CHECK_CUDA(cudaMemcpy(h_data.data(),
                             columnwise ? src_fp4.columnwise_dptr() : src_fp4.rowwise_dptr(),
                             packed_bytes, cudaMemcpyDeviceToHost));

  const NVTEShape scale_shape =
      columnwise ? src_fp4.columnwise_scale_inv_shape() : src_fp4.rowwise_scale_inv_shape();
  NVTE_CHECK(scale_shape.ndim == 2, "Expected 2D MXFP4 scale_inv");
  const size_t x_pad = scale_shape.data[1];  // padded scale columns
  const size_t num_scales = scale_shape.data[0] * scale_shape.data[1];
  std::vector<uint8_t> h_scale(num_scales);
  NVTE_CHECK_CUDA(cudaMemcpy(h_scale.data(),
                             columnwise ? src_fp4.columnwise_scale_inv_dptr()
                                        : src_fp4.rowwise_scale_inv_dptr(),
                             num_scales, cudaMemcpyDeviceToHost));

  bf16 *dst = dst_bf16.rowwise_cpu_dptr<bf16>();  // logical [R, C], row-major
  for (size_t s = 0; s < S; ++s) {
    for (size_t p = 0; p < P; ++p) {
      const uint8_t byte = h_data[s * (P / 2) + p / 2];
      const uint8_t nib = (p & 1) ? (byte >> 4) : (byte & 0xF);
      const size_t scale_idx = swizzled_scales
          ? mxfp4_scale_shuffle_index(s, p / 32, x_pad)
          : (s * x_pad + p / 32);
      const uint8_t e8m0 = h_scale[scale_idx];
      const float scale = exp2f(static_cast<float>(e8m0) - 127.0f);
      const size_t r = columnwise ? p : s;   // logical (r, c): row-wise -> (s, p),
      const size_t c = columnwise ? s : p;   //                 column-wise -> (p, s)
      dst[r * C + c] = static_cast<bf16>(kHostFP4E2M1Table[nib] * scale);
    }
  }
  dst_bf16.from_cpu();
}

// Native MXFP4 (hipBLASLt) GEMM vs a BF16 reference GEMM built by dequantizing the same MXFP4 operands.
template <typename D_Type>
void performMxfp4Test(const TestParams &params) {
  DType dtype = TypeInfo<D_Type>::dtype;

  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);

  if (!(prop.major == 9 && prop.minor == 5)) {
    GTEST_SKIP() << "MXFP4 GEMM is only supported on gfx950";
  }
  // Shapes follow the GEMM transpose (same convention as the MXFP8 test)
  TShape a_shape = params.transa ? TShape{params.m, params.k} : TShape{params.k, params.m};
  TShape b_shape = params.transb ? TShape{params.k, params.n} : TShape{params.n, params.k};
  const bool a_rowwise = params.transa;
  const bool b_rowwise = !params.transb;

  Tensor A_src("A", a_shape, DType::kBFloat16);
  Tensor B_src("B", b_shape, DType::kBFloat16);
  fillUniform(&A_src);
  fillUniform(&B_src);

  Tensor A_fp4("A_fp4", a_shape, DType::kFloat4E2M1, /*rowwise=*/true, /*columnwise=*/true,
               NVTE_MXFP4_1D_SCALING);
  Tensor B_fp4("B_fp4", b_shape, DType::kFloat4E2M1, /*rowwise=*/true, /*columnwise=*/true,
               NVTE_MXFP4_1D_SCALING);
  // When exercising the pre-swizzled scale path, tag the outputs so the quantizer emits scales
  // in the 32x8 tile order and the GEMM selects hipBLASLt scale mode 1001. FP4 data stays plain.
  if (params.mxfp4_swizzled) {
    A_fp4.set_with_gemm_swizzled_scales(true);
    B_fp4.set_with_gemm_swizzled_scales(true);
  }
  nvte_quantize(A_src.data(), A_fp4.data(), 0);
  nvte_quantize(B_src.data(), B_fp4.data(), 0);

  // High-precision reference operands = exact dequant of the SAME MXFP4 buffer the GEMM
  // consumes (row-wise if that operand is transposed, else column-wise), swizzle-aware.
  Tensor A_ref("A_ref", a_shape, DType::kBFloat16);
  Tensor B_ref("B_ref", b_shape, DType::kBFloat16);
  dequantize_mxfp4_to_bf16(A_fp4, A_ref, params.mxfp4_swizzled, /*columnwise=*/!a_rowwise);
  dequantize_mxfp4_to_bf16(B_fp4, B_ref, params.mxfp4_swizzled, /*columnwise=*/!b_rowwise);

  Tensor bias;  // MXFP4 GEMM does not support a fused bias epilogue; always empty.
  Tensor pre_gelu_out;
  Tensor Workspace("Workspace", TShape{67'108'864}, DType::kByte);

  Tensor D("D", TShape{params.n, params.m}, dtype);
  nvte_cublas_gemm(A_fp4.data(), B_fp4.data(), D.data(), bias.data(), pre_gelu_out.data(),
                   params.transa, params.transb, false, Workspace.data(), false, false,
                   prop.multiProcessorCount, 0);
  D.to_cpu();

  Tensor D_ref("D_ref", TShape{params.n, params.m}, dtype);
  nvte_cublas_gemm(A_ref.data(), B_ref.data(), D_ref.data(), bias.data(), pre_gelu_out.data(),
                   params.transa, params.transb, false, Workspace.data(), false, false,
                   prop.multiProcessorCount, 0);
  D_ref.to_cpu();

  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  // FP4 is coarse; the native kernel and the BF16 reference differ mainly in accumulation.
  const double atol = 3e-2;
  const double rtol = 6e-2;
  compareResults("D", D, D_ref.rowwise_cpu_dptr<D_Type>(), true, atol, rtol);
}
#endif // NVTE_HIPBLASLT_MXFP4_GEMM_SUPPORTED
#endif // __HIP_PLATFORM_AMD__

#define MAKE_TEST_PARAMS(P_)                                                    \
  bool force_hipblaslt_ = std::get<5>(GetParam());                              \
  ScopedEnv backend_env_("NVTE_ROCM_USE_HIPBLASLT", force_hipblaslt_ ? "1" : "0"); \
  TestParams P_ = {.m = std::get<0>(std::get<0>(GetParam())),                   \
                   .k = std::get<1>(std::get<0>(GetParam())),                   \
                   .n = std::get<2>(std::get<0>(GetParam())),                   \
                   .use_bias = std::get<1>(GetParam()),                         \
                   .use_gelu = std::get<2>(GetParam()),                         \
                   .transa = std::get<3>(GetParam()).first,                     \
                   .transb = std::get<3>(GetParam()).second,                    \
                   .scaling_mode = std::get<4>(GetParam())                      \
                                 ? NVTEScalingMode::NVTE_MXFP8_1D_SCALING       \
                                 : NVTEScalingMode::NVTE_DELAYED_TENSOR_SCALING,\
                   .force_hipblaslt = force_hipblaslt_}

// <m, k, n>, use_bias, use_gelu, Layout, fp8_scaling, force_hipblaslt
class GEMMTestSuite
    : public ::testing::TestWithParam<
          std::tuple<std::tuple<size_t, size_t, size_t>, bool, bool, Layout, NVTEScalingMode, bool>> {};

#define MAKE_GEMM_TEST(SUITE_, NAME_, A_, B_, BIAS_, GELU_, D_)              \
  TEST_P(SUITE_, NAME_) {                                                   \
    MAKE_TEST_PARAMS(test_params);                                          \
    using A_Type = A_;                                                      \
    using B_Type = B_;                                                      \
    using Bias_Type = BIAS_;                                                \
    using Gelu_Type = GELU_;                                                \
    using D_Type = D_;                                                      \
    performTest<A_Type, B_Type, Bias_Type, Gelu_Type, D_Type>(test_params); \
  }

// Non-FP8 types
MAKE_GEMM_TEST(GEMMTestSuite, Testfp32xfp32xfp32xfp32xfp32, fp32, fp32, fp32, fp32, fp32);
MAKE_GEMM_TEST(GEMMTestSuite, Testfp16xfp16xfp16xfp16xfp16, fp16, fp16, fp16, fp16, fp16);
MAKE_GEMM_TEST(GEMMTestSuite, Testbf16xbf16xbf16xbf16xbf16, bf16, bf16, bf16, bf16, bf16);

// FP8 types — used by both OperatorTest and OperatorTestMXFP8 suites
class FP8GEMMTestSuite
    : public ::testing::TestWithParam<
          std::tuple<std::tuple<size_t, size_t, size_t>, bool, bool, Layout, NVTEScalingMode, bool>> {};

MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xbf16xbf16xfp32, fp8, fp8, bf16, bf16, fp32);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xbf16xbf16xfp16, fp8, fp8, bf16, bf16, fp16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xbf16xbf16xbf16, fp8, fp8, bf16, bf16, bf16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xbf16xbf16xfp8, fp8, fp8, bf16, bf16, fp8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xbf16xbf16xbf8, fp8, fp8, bf16, bf16, bf8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xbf8xbf16xbf16xfp32, fp8, bf8, bf16, bf16, fp32);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xbf8xbf16xbf16xfp16, fp8, bf8, bf16, bf16, fp16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xbf8xbf16xbf16xbf16, fp8, bf8, bf16, bf16, bf16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xbf8xbf16xbf16xfp8, fp8, bf8, bf16, bf16, fp8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xbf8xbf16xbf16xbf8, fp8, bf8, bf16, bf16, bf8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testbf8xfp8xbf16xbf16xfp32, bf8, fp8, bf16, bf16, fp32);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testbf8xfp8xbf16xbf16xfp16, bf8, fp8, bf16, bf16, fp16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testbf8xfp8xbf16xbf16xbf16, bf8, fp8, bf16, bf16, bf16);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testbf8xfp8xbf16xbf16xfp8, bf8, fp8, bf16, bf16, fp8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testbf8xfp8xbf16xbf16xbf8, bf8, fp8, bf16, bf16, bf8);
MAKE_GEMM_TEST(FP8GEMMTestSuite, Testfp8xfp8xfp16xfp16xfp8, fp8, fp8, fp16, fp16, fp8);

static inline auto TN(const Layout& layout) {
  static const char* map[2][2] = {{"NN", "NT"}, {"TN", "TT"}};
  return std::string(map[layout.first][layout.second]);
}

static inline auto MKN(const std::tuple<size_t, size_t, size_t>& shape) {
  return std::to_string(std::get<0>(shape)) + "x" + std::to_string(std::get<1>(shape)) + "x" +
         std::to_string(std::get<2>(shape));
}

static std::string GEMMTestName(const testing::TestParamInfo<GEMMTestSuite::ParamType>& info) {
  return MKN(std::get<0>(info.param)) + "x" +
         std::to_string(std::get<1>(info.param)) + "x" +
         std::to_string(std::get<2>(info.param)) + "x" +
         TN(std::get<3>(info.param)) + "x" +
         (std::get<4>(info.param) ? "M" : "S") + "x" +
         (std::get<5>(info.param) ? "HB" : "HK");
}

INSTANTIATE_TEST_SUITE_P(OperatorTest, GEMMTestSuite,
                         ::testing::Combine(::testing::ValuesIn(test_case_sizes),
                                            ::testing::Values(false, true),   //use bias
                                            ::testing::Values(false, true),   //use_gelu
                                            ::testing::ValuesIn(kLayouts),    //transa,transb
                                            ::testing::Values(false),         //use mxfp8
                                            ::testing::Values(false, true)),  //force hipblaslt
                         GEMMTestName);

INSTANTIATE_TEST_SUITE_P(OperatorTestFP8, FP8GEMMTestSuite,
                         ::testing::Combine(::testing::ValuesIn(test_case_sizes),
                                            ::testing::Values(false, true),   //use bias
                                            ::testing::Values(false, true),   //use_gelu
                                            ::testing::ValuesIn(kLayouts),    //transa,transb
                                            ::testing::Values(false),         //use mxfp8
                                            ::testing::Values(true)),        //force hipblaslt
                         GEMMTestName);

INSTANTIATE_TEST_SUITE_P(OperatorTestMXFP8, FP8GEMMTestSuite,
                         ::testing::Combine(::testing::ValuesIn(test_case_sizes),
                                            ::testing::Values(false, true),   //use bias
                                            ::testing::Values(false, true),   //use_gelu
                                            ::testing::ValuesIn(kLayouts),    //transa,transb
                                            ::testing::Values(true),          //use mxfp8
                                            ::testing::Values(false, true)),  //force hipblaslt
                         GEMMTestName);

#ifdef __HIP_PLATFORM_AMD__
class DqGEMMTestSuite: public FP8GEMMTestSuite {};

#define MAKE_DQ_GEMM_TEST(NAME_, A_, B_, D_)            \
  TEST_P(DqGEMMTestSuite, NAME_) {                      \
    MAKE_TEST_PARAMS(test_params);                      \
    using A_Type = A_;                                  \
    using B_Type = B_;                                  \
    using D_Type = D_;                                  \
    performDqTest<A_Type, B_Type, D_Type>(test_params); \
  }

MAKE_DQ_GEMM_TEST(Testfp8xfp8xfp16, fp8, fp8, fp16)

INSTANTIATE_TEST_SUITE_P(OperatorTestMXFP8, DqGEMMTestSuite,
                         ::testing::Combine(::testing::ValuesIn(test_case_sizes_mxfp8),
                                            ::testing::Values(false),        // use bias
                                            ::testing::Values(false),        // use gelu
                                            ::testing::ValuesIn(kLayouts),   // transa,transb
                                            ::testing::Values(true),         // use mxfp8
                                            ::testing::Values(false, true)), // force hipblaslt
                         [](const testing::TestParamInfo<DqGEMMTestSuite::ParamType>& info) {
                           return MKN(std::get<0>(info.param)) + "x" +
                                  TN(std::get<3>(info.param)) + "x" +
                                  (std::get<5>(info.param) ? "HB" : "HK");
                         });

// ============================================================================
// Native MXFP4 (hipBLASLt) GEMM tests
// ============================================================================
#if NVTE_HIPBLASLT_MXFP4_GEMM_SUPPORTED
class Mxfp4GEMMTestSuite
    : public ::testing::TestWithParam<
          std::tuple<std::tuple<size_t, size_t, size_t>, Layout, bool>> {};

#define MAKE_MXFP4_GEMM_TEST(NAME_, D_)                                        \
  TEST_P(Mxfp4GEMMTestSuite, NAME_) {                                          \
    const auto shape = std::get<0>(GetParam());                               \
    TestParams params = {.m = std::get<0>(shape),                             \
                         .k = std::get<1>(shape),                             \
                         .n = std::get<2>(shape),                             \
                         .use_bias = false,                                   \
                         .use_gelu = false,                                   \
                         .transa = std::get<1>(GetParam()).first,             \
                         .transb = std::get<1>(GetParam()).second,            \
                         .scaling_mode = NVTEScalingMode::NVTE_MXFP4_1D_SCALING, \
                         .force_hipblaslt = false,                            \
                         .mxfp4_swizzled = std::get<2>(GetParam())};          \
    performMxfp4Test<D_>(params);                                             \
  }

MAKE_MXFP4_GEMM_TEST(Testbf16, bf16)
MAKE_MXFP4_GEMM_TEST(Testfp32, fp32)

INSTANTIATE_TEST_SUITE_P(OperatorTestMXFP4, Mxfp4GEMMTestSuite,
                         ::testing::Combine(::testing::ValuesIn(test_case_sizes_mxfp4),
                                            ::testing::Values(kTN, kNN, kNT, kTT),  // all layouts
                                            ::testing::Values(false, true)),  // plain / swizzled scales
                         [](const testing::TestParamInfo<Mxfp4GEMMTestSuite::ParamType>& info) {
                           return MKN(std::get<0>(info.param)) + "x" +
                                  TN(std::get<1>(info.param)) + "x" +
                                  (std::get<2>(info.param) ? "swizzled" : "plain");
                         });
#endif // NVTE_HIPBLASLT_MXFP4_GEMM_SUPPORTED

// ============================================================================
// Production GEMM shape instantiations (run with --gtest_filter='ProdGemm*')
// ============================================================================

class ProdGEMMTestSuite : public ::testing::TestWithParam<ProdGemmConfig> {};

TEST_P(ProdGEMMTestSuite, TestMxfp8Dq) {
  const auto& config = GetParam();
  ScopedEnv backend_env("NVTE_ROCM_USE_HIPBLASLT", "0");

  TestParams params = {.m = config.m, .k = config.k, .n = config.n,
                       .use_bias = false, .use_gelu = false,
                       .transa = config.transa, .transb = config.transb,
                       .scaling_mode = NVTEScalingMode::NVTE_MXFP8_1D_SCALING,
                       .force_hipblaslt = false};

  performDqTest<fp8, fp8, bf16>(params);
}

static auto prodTestName = [](const testing::TestParamInfo<ProdGemmConfig>& info) {
  return std::string(info.param.label);
};

INSTANTIATE_TEST_SUITE_P(ProdGemmSweep, ProdGEMMTestSuite,
    ::testing::ValuesIn(prod_gemm_sweep),
    prodTestName);

TEST(InputGenTest, FillUniform_DoesNotGetOverwrittenByFromCpu) {
  const size_t rows = 128;
  const size_t cols = 256;
  const size_t N = rows * cols;

  test::Tensor t("fillUniform_regression_fp32",
           std::vector<size_t>{rows, cols},
           transformer_engine::DType::kFloat32,
           /*rowwise=*/true,
           /*columnwise=*/false);

  // Tensor constructor initializes CPU mirror + device to zero.
  // If GPU generation happens but CPU mirror is not updated,
  // any later test::Tensor::from_cpu() will overwrite device back to zeros.
  fillUniform(&t);

  // Check the CPU mirror has *actual* generated values, not all zeros
  const float* cpu = t.rowwise_cpu_dptr<float>();

  bool any_nonzero = false;
  for (size_t i = 0; i < N; ++i) {
    any_nonzero |= (cpu[i] != 0.0f);
    if (any_nonzero)
      break;
  }

  ASSERT_TRUE(any_nonzero) << "CPU mirror is all zeros. "
                           << "Likely GPU-generated data got overwritten by from_cpu().";

  // Check device matches CPU mirror after fillUniform completes
  std::vector<float> dev(N, 0.0f);
  NVTE_CHECK_CUDA(cudaMemcpy(dev.data(),
                           t.rowwise_dptr(),
                           N * sizeof(float),
                           cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < N; ++i) {
    ASSERT_EQ(dev[i], cpu[i]) << "Mismatch at i=" << i
                              << " dev=" << dev[i] << " cpu=" << cpu[i];
  }
}

// ============================== Blockwise FP8 GEMM ==============================
namespace {

struct BlockwiseParams {
  size_t m, k, n;
  bool a_2d_scaled;
  bool fp32_scales;
  float amax_epsilon;
  bool degenerate;
  float src_scale;
  // Fused epilogue, output type and operand types; defaulted so the older cases read unchanged.
  // nvte_cublas_gemm rejects bias with grad and requires grad plus a bf16 output for dgelu, so
  // use_gelu implies grad and forbids bias.
  bool use_bias = false;
  bool use_gelu = false;
  bool accumulate = false;
  DType out_dtype = DType::kBFloat16;
  DType a_dtype = DType::kFloat8E4M3;
  DType b_dtype = DType::kFloat8E4M3;
};

void scale_source(Tensor* src, size_t n_elems, float factor) {
  src->to_cpu();
  bf16* p = src->rowwise_cpu_dptr<bf16>();
  for (size_t i = 0; i < n_elems; ++i) {
    p[i] = static_cast<bf16>(static_cast<float>(p[i]) * factor);
  }
  src->from_cpu();
}

// k-block 1 quantizes to a subnormal scale_inv and k-block 2 to ~22, so prev/curr spans >1e39.
void inject_degenerate_kblocks(Tensor* src, size_t rows, size_t cols) {
  src->to_cpu();
  bf16* p = src->rowwise_cpu_dptr<bf16>();
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = kBlockLen; c < 3 * kBlockLen && c < cols; ++c) {
      p[r * cols + c] = static_cast<bf16>(c < 2 * kBlockLen ? 1e-37f : 1e4f);
    }
  }
  src->from_cpu();
}

Tensor make_blockwise_operand(const std::string& name, const std::vector<size_t>& shape,
                              NVTEScalingMode mode, bool force_pow2, float amax_epsilon,
                              bool degenerate, float src_scale,
                              DType dtype = DType::kFloat8E4M3, bool columnwise = false) {
  Tensor src(name + "_bf16", shape, DType::kBFloat16);
  fillUniform(&src);
  if (src_scale != 0.0f) scale_source(&src, shape[0] * shape[1], src_scale);
  if (degenerate) inject_degenerate_kblocks(&src, shape[0], shape[1]);

  Tensor out(name, shape, dtype, /*rowwise=*/true, columnwise, mode);
  QuantizationConfigWrapper cfg;
  cfg.set_force_pow_2_scales(force_pow2);
  cfg.set_amax_epsilon(amax_epsilon);
  nvte_quantize_v2(src.data(), out.data(), cfg, 0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  return out;
}

// Messages of the blockwise FP8 GEMM operand checks.
constexpr const char* kBlockwiseKError = "must be multiple of 128 for blockwise FP8 scaling";
constexpr const char* kBlockwiseAlignError = "requires 128-byte aligned A and B data";

// Runs `gemm`, which must fail with an error containing `expected`.
template <typename Gemm>
void expect_blockwise_error(const Gemm& gemm, const char* expected) {
  try {
    gemm();
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
    return;
  }
  ADD_FAILURE() << "Blockwise FP8 GEMM was not rejected";
}

void performBlockwiseTest(const BlockwiseParams& p) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);

  const bool is_gfx950 = (prop.major == 9 && prop.minor == 5);
  if (!(prop.major == 9 && prop.minor >= 4)) {
    GTEST_SKIP() << "Blockwise FP8 GEMM is supported only on gfx942 and gfx950";
  }
  if (p.fp32_scales && !is_gfx950) {
    GTEST_SKIP() << "The continuous fp32-scale kernel exists only on gfx950";
  }
  if (p.m % 16 != 0 || p.k % 128 != 0) {
    GTEST_SKIP() << "Blockwise FP8 GEMM requires M to be a multiple of 16 and K of 128";
  }
  if (p.degenerate && p.k <= 3 * kBlockLen) {
    GTEST_SKIP() << "Degenerate case needs K > 384 to hold both injected k-blocks";
  }

  if (p.fp32_scales) {
    setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1", 1);
  } else {
    unsetenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES");
  }

  const bool force_pow2 = !p.fp32_scales;
  const NVTEScalingMode a_mode =
      p.a_2d_scaled ? NVTE_BLOCK_SCALING_2D : NVTE_BLOCK_SCALING_1D;

  Tensor A = make_blockwise_operand("A", {p.m, p.k}, a_mode, force_pow2, p.amax_epsilon,
                                    p.degenerate, p.src_scale, p.a_dtype);
  Tensor B = make_blockwise_operand("B", {p.n, p.k}, NVTE_BLOCK_SCALING_1D, force_pow2,
                                    p.amax_epsilon, p.degenerate, /*src_scale=*/0.0f, p.b_dtype);

  Tensor D("D", TShape{p.n, p.m}, p.out_dtype);
  Tensor RefD("RefD", TShape{p.n, p.m}, p.out_dtype);
  // FP32, so the epilogue is applied before any rounding.
  Tensor Product("Product", TShape{p.n, p.m}, DType::kFloat32);

  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned>((p.n + block.x - 1) / block.x),
                  static_cast<unsigned>((p.m + block.y - 1) / block.y));
  blockwise_ref_kernel<<<grid, block, 0, 0>>>(
      static_cast<const uint8_t*>(A.rowwise_dptr()),
      static_cast<const uint8_t*>(B.rowwise_dptr()),
      static_cast<const float*>(A.rowwise_scale_inv_dptr()),
      static_cast<const float*>(B.rowwise_scale_inv_dptr()),
      p.m, p.k, p.n, p.a_2d_scaled,
      p.a_dtype == DType::kFloat8E5M2, p.b_dtype == DType::kFloat8E5M2,
      static_cast<float*>(Product.rowwise_dptr()));
  NVTE_CHECK_CUDA(cudaGetLastError());

  // bias is indexed by m, the output's contiguous axis.  Its profile has a period dividing
  // neither the 4 elements a lane holds nor the 16 or 128 of a tile, so a misplaced bias fails.
  Tensor bias;
  if (p.use_bias) {
    bias = Tensor("bias", TShape{p.m}, DType::kBFloat16);
    std::vector<bf16> h(p.m);
    for (size_t i = 0; i < p.m; ++i) {
      h[i] = static_cast<bf16>(0.5f * std::sin(0.37f * static_cast<float>(i)) +
                               0.03f * static_cast<float>(i % 7));
    }
    NVTE_CHECK_CUDA(cudaMemcpy(bias.rowwise_dptr(), h.data(), p.m * sizeof(bf16),
                               cudaMemcpyHostToDevice));
  }

  // Filled rather than left uninitialised: dgelu is not linear, so a NaN here would decide
  // whether the comparison means anything at all.
  Tensor pre_gelu_out;
  if (p.use_gelu) {
    pre_gelu_out = Tensor("pre_gelu_out", TShape{p.n, p.m}, p.out_dtype);
    fillUniform(&pre_gelu_out);
  }

  // accumulate is beta = 1 against whatever D holds, so D is filled and copied verbatim -- the
  // reference must see the same bytes, not the same generator.
  Tensor DPrior;
  if (p.accumulate) {
    fillUniform(&D);
    DPrior = Tensor("DPrior", TShape{p.n, p.m}, p.out_dtype);
    NVTE_CHECK_CUDA(cudaMemcpy(DPrior.rowwise_dptr(), D.rowwise_dptr(),
                               p.n * p.m * (typeToNumBits(p.out_dtype) / 8), cudaMemcpyDeviceToDevice));
  }

  // dgelu is fused into a backward GEMM, and bias is rejected there, so the two never coincide.
  const bool grad = p.use_gelu;
  const float beta = p.accumulate ? 1.0f : 0.0f;

  BLOCKWISE_OUT_TYPE_SWITCH(p.out_dtype, OutType,
    blockwise_ref_epilogue<OutType><<<grid, block, 0, 0>>>(
        static_cast<const float*>(Product.rowwise_dptr()),
        p.use_bias ? static_cast<const bf16*>(bias.rowwise_dptr()) : nullptr,
        p.use_gelu ? static_cast<const OutType*>(pre_gelu_out.rowwise_dptr()) : nullptr,
        p.accumulate ? static_cast<const OutType*>(DPrior.rowwise_dptr()) : nullptr,
        beta, p.m, p.n, static_cast<OutType*>(RefD.rowwise_dptr()));
  );
  NVTE_CHECK_CUDA(cudaGetLastError());

  Tensor Workspace("Workspace", TShape{static_cast<size_t>(67'108'864)}, DType::kByte);

  nvte_cublas_gemm(A.data(), B.data(), D.data(), bias.data(), pre_gelu_out.data(),
                   /*transa=*/true, /*transb=*/false, grad, Workspace.data(),
                   p.accumulate, /*use_split_accumulator=*/true,
                   prop.multiProcessorCount, /*stream=*/0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  RefD.to_cpu();
  BLOCKWISE_OUT_TYPE_SWITCH(p.out_dtype, OutType,
    compareResults("D", D, RefD.rowwise_cpu_dptr<OutType>(), /*rowwise=*/true,
                   /*atol=*/1e-3, /*rtol=*/6e-2);
  );
}

}  // namespace

class BlockwiseGEMMTestSuite : public ::testing::TestWithParam<BlockwiseParams> {};

TEST_P(BlockwiseGEMMTestSuite, TestFp8Blockwise) {
  performBlockwiseTest(GetParam());
}

static std::string BlockwiseTestName(
    const testing::TestParamInfo<BlockwiseGEMMTestSuite::ParamType>& info) {
  const auto& p = info.param;
  // Operand and output types lead the name, spelled the way the rest of this file spells them
  // (fp8 = e4m3, bf8 = e5m2), so these read like the FP8GEMMTestSuite cases above.
  auto fp8_name = [](DType t) { return t == DType::kFloat8E5M2 ? "bf8" : "fp8"; };
  auto out_name = [](DType t) {
    return t == DType::kFloat32 ? "fp32" : (t == DType::kFloat16 ? "fp16" : "bf16");
  };
  std::string name = std::string(fp8_name(p.a_dtype)) + "x" + fp8_name(p.b_dtype) + "x" +
                     out_name(p.out_dtype) + "x" +
                     std::to_string(p.m) + "x" + std::to_string(p.k) + "x" +
                     std::to_string(p.n) + "x" + (p.a_2d_scaled ? "1Dx2D" : "1Dx1D") + "x" +
                     (p.fp32_scales ? "fp32scales" : "pow2scales");
  name += p.amax_epsilon > 0.0f ? "xeps" : "xnoeps";
  if (p.degenerate) name += "xdegenerate";
  if (p.src_scale != 0.0f) name += "xsmallmagnitude";
  if (p.use_bias) name += "xbias";
  if (p.use_gelu) name += "xdgelu";
  if (p.accumulate) name += "xaccumulate";
  return name;
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTestBlockwise, BlockwiseGEMMTestSuite,
    ::testing::Values(
        BlockwiseParams{256, 256, 256, false, false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 256, 256, false, true,  1e-4f, false, 0.0f},
        BlockwiseParams{256, 256, 256, true,  false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 256, 256, true,  true,  1e-4f, false, 0.0f},
        BlockwiseParams{320, 512, 336, false, false, 1e-4f, false, 0.0f},
        BlockwiseParams{320, 512, 336, false, true,  1e-4f, false, 0.0f},
        BlockwiseParams{1024, 4096, 1024, false, true, 1e-4f, false, 0.0f},
        // Extreme dynamic range across K: pins kMinScaleInv from below.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, true,  0.0f},
        BlockwiseParams{256, 512, 256, false, true,  0.0f,  true,  0.0f},
        BlockwiseParams{256, 512, 256, false, false, 0.0f,  true,  0.0f},
        // Real-wgrad magnitudes.
        BlockwiseParams{256, 512, 256, false, true,  0.0f,  false, 1e-9f},
        BlockwiseParams{256, 512, 256, false, false, 0.0f,  false, 1e-9f},

        // ---- fused epilogue ------------------------------------------------------------
        //
        // The cases above reach two kernel instantiations, both with no epilogue.  The epilogue
        // is a template parameter, so each combination below is separately generated code and a
        // pass under one says nothing about another.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, true},
        BlockwiseParams{256, 512, 256, false, false, 1e-4f, false, 0.0f, true},
        BlockwiseParams{256, 512, 256, true,  true,  1e-4f, false, 0.0f, true},
        BlockwiseParams{256, 512, 256, true,  false, 1e-4f, false, 0.0f, true},
        // Partial tiles on both axes: 272 = 256 + 16, so the last block along each is short and
        // the epilogue has to stop where the output does.
        BlockwiseParams{272, 512, 272, false, true,  1e-4f, false, 0.0f, true},
        // The same shape under 1Dx2D.  Worth having separately: with the weights blocked 128x128
        // the second half of the last 256-wide output block has no scale group of its own, which
        // is the case the scale-pointer clamp exists for.  The 1Dx1D variant above cannot reach
        // it, because there the scale layout makes that read in bounds.
        BlockwiseParams{272, 512, 272, true,  true,  1e-4f, false, 0.0f, true},
        BlockwiseParams{272, 512, 272, true,  true,  1e-4f, false, 0.0f},

        // dgelu: implies grad, forbids bias, bf16 output only.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, true},
        BlockwiseParams{256, 512, 256, true,  true,  1e-4f, false, 0.0f, false, true},

        // accumulate, alone and with bias -- the kernel rounds before adding the prior value,
        // so bias on the wrong side of that rounding is invisible to the accumulate-only case.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, false, true},
        BlockwiseParams{256, 512, 256, true,  true,  1e-4f, false, 0.0f, false, false, true},
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, true,  false, true},
        // dgelu with accumulate: the heaviest epilogue, with both a per-element auxiliary input
        // and the prior output live at once.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, true,  true},
        BlockwiseParams{256, 512, 256, true,  true,  1e-4f, false, 0.0f, false, true,  true},

        // ---- output types: fp32 and fp16 were both unreached ----------------------------
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, false, false,
                        DType::kFloat32},
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, false, false,
                        DType::kFloat16},
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, true,  false, false,
                        DType::kFloat32},
        // fp16 output with pow2 scales, which gfx942 (no fp32-scale kernel) also runs.
        BlockwiseParams{256, 512, 256, false, false, 1e-4f, false, 0.0f, false, false, false,
                        DType::kFloat16},
        BlockwiseParams{256, 512, 256, true,  false, 1e-4f, false, 0.0f, false, false, false,
                        DType::kFloat16},

        // ---- e5m2 operands, which select the MFMA's cbsz/blgp codes ---------------------
        //
        // fp8_format=HYBRID quantises the backward grad to e5m2, so these run in a real backward
        // pass.  Both operands e5m2 at once is rejected by the GEMM.
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, false, false,
                        DType::kBFloat16, DType::kFloat8E5M2, DType::kFloat8E4M3},
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, false, false, false,
                        DType::kBFloat16, DType::kFloat8E4M3, DType::kFloat8E5M2},
        BlockwiseParams{256, 512, 256, true,  true,  1e-4f, false, 0.0f, false, false, false,
                        DType::kBFloat16, DType::kFloat8E5M2, DType::kFloat8E4M3},
        BlockwiseParams{256, 512, 256, false, true,  1e-4f, false, 0.0f, true,  false, false,
                        DType::kBFloat16, DType::kFloat8E5M2, DType::kFloat8E4M3},

        // ---- K = 128 and an odd number of k-blocks -------------------------------------
        //
        // K = 128 is the only legal K that takes gfx950's partial-K kernel, and a single k-step
        // on gfx942.  K = 384 is an odd number of k-blocks, so gfx950's double-buffered k-loop
        // drains from the other buffer.
        BlockwiseParams{256, 128, 256, false, false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 128, 256, true,  false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 128, 256, false, true,  1e-4f, false, 0.0f},
        BlockwiseParams{256, 384, 256, false, false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 384, 256, false, true,  1e-4f, false, 0.0f},
        BlockwiseParams{256, 384, 256, true,  false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 384, 256, true,  true,  1e-4f, false, 0.0f},

        // ---- large K: FP8 row strides of 16 KiB and more -------------------------------------
        //
        // HipKittens buffer descriptors keep 14 stride bits: K = 16384 wraps to 0 (no cache
        // swizzle), 20480 to 4096 and 28672 to 12288.  K = 20480 also runs with FP32 scales,
        // which take gfx950's other main kernel.
        BlockwiseParams{256, 16384, 256, false, false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 20480, 256, true,  false, 1e-4f, false, 0.0f},
        BlockwiseParams{256, 20480, 256, true,  true,  1e-4f, false, 0.0f},
        BlockwiseParams{256, 28672, 256, false, false, 1e-4f, false, 0.0f}),
    BlockwiseTestName);

// ---- regression: the 1Dx2D scale read must stay inside the scale tensor ---------------------
//
// None of the cases above can catch an overrun here, and it is worth saying why rather than
// adding another shape and assuming.  The out-of-bounds value only reaches the accumulator
// halves that store_output_t masks off, so poisoning the memory past the scale tensor leaves the
// output bit-identical -- any test that compares results against a reference passes either way.
// What is observable is the access itself, so this test makes the memory immediately after the
// scale tensor unreadable and checks that the kernel still completes.
//
// The GEMM swaps its operands, so the kernel's N is the caller's m and the kernel's scale_B is
// the caller's A scale.  m = 272 = 256 + 16 is the shape that reaches the bug: the last 256-wide
// output block's second half begins past the end, so it has no 128-column scale group of its
// own, and an unclamped `+ scale_K` addresses one that does not exist.
//
// Runs in a child process, because a GPU memory fault aborts the process and no assertion in
// this one can survive it.  The "threadsafe" death-test style re-executes the binary rather than
// only forking, which matters twice: the HIP runtime does not survive a bare fork, and
// NVTE_FP8_BLOCK_SCALING_FP32_SCALES is read once into a function-local static, so only a
// freshly started process picks it up.
namespace {

#define OOB_CHECK_HIP(expr)                                                                 \
  do {                                                                                      \
    hipError_t status = (expr);                                                             \
    if (status != hipSuccess) {                                                             \
      std::cerr << "probe setup failed: " #expr " -> " << hipGetErrorString(status) << "\n"; \
      std::exit(2);                                                                         \
    }                                                                                       \
  } while (0)

void scale_b_boundary_probe() {
  constexpr size_t kM = 272;   // the kernel's N
  constexpr size_t kK = 512;
  constexpr size_t kN = 272;

  setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1", 1);

  cudaDeviceProp dev_prop;
  NVTE_CHECK_CUDA(cudaGetDeviceProperties(&dev_prop, 0));

  Tensor A = make_blockwise_operand("A", {kM, kK}, NVTE_BLOCK_SCALING_2D, /*force_pow2=*/false,
                                    /*amax_epsilon=*/1e-4f, /*degenerate=*/false,
                                    /*src_scale=*/0.0f);
  Tensor B = make_blockwise_operand("B", {kN, kK}, NVTE_BLOCK_SCALING_1D, /*force_pow2=*/false,
                                    /*amax_epsilon=*/1e-4f, /*degenerate=*/false,
                                    /*src_scale=*/0.0f);

  // Taken from the tensor rather than recomputed, so the shape and dtype stay whatever TE chose
  // and only the pointer moves.
  NVTEBasicTensor scale = nvte_get_tensor_param(A.data(), kNVTERowwiseScaleInv);
  size_t scale_elems = 1;
  for (size_t i = 0; i < scale.shape.ndim; ++i) {
    scale_elems *= scale.shape.data[i];
  }
  const size_t scale_bytes = scale_elems * sizeof(float);

  // The premise of this test is that the scale tensor is exactly ceil(M/128) x (K/128) with no
  // padding -- CUDA pads these dimensions to a multiple of 4 and ROCm does not.  If that ever
  // changes the overrun moves and the test stops testing anything, so say so loudly.
  const size_t expect_elems = ((kM + 127) / 128) * (kK / 128);
  if (scale_elems != expect_elems) {
    std::cerr << "probe premise broken: scale has " << scale_elems << " elements, expected "
              << expect_elems << " -- the scale layout changed\n";
    std::exit(3);
  }

  int device = 0;
  NVTE_CHECK_CUDA(cudaGetDevice(&device));

  hipMemAllocationProp alloc_prop = {};
  alloc_prop.type = hipMemAllocationTypePinned;
  alloc_prop.location.type = hipMemLocationTypeDevice;
  alloc_prop.location.id = device;

  size_t granularity = 0;
  OOB_CHECK_HIP(hipMemGetAllocationGranularity(&granularity, &alloc_prop,
                                               hipMemAllocationGranularityMinimum));

  // Two pages of address space, only the first backed.
  void* base = nullptr;
  OOB_CHECK_HIP(hipMemAddressReserve(&base, 2 * granularity, granularity, nullptr, 0));
  hipMemGenericAllocationHandle_t handle;
  OOB_CHECK_HIP(hipMemCreate(&handle, granularity, &alloc_prop, 0));
  OOB_CHECK_HIP(hipMemMap(base, granularity, 0, handle, 0));
  hipMemAccessDesc access = {};
  access.location = alloc_prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  OOB_CHECK_HIP(hipMemSetAccess(base, granularity, &access, 1));

  // The scale tensor now ends on the mapped page's last byte, so the first float past it is the
  // first byte of the reserved-but-unbacked page.
  void* scale_at_edge = static_cast<char*>(base) + granularity - scale_bytes;
  NVTE_CHECK_CUDA(cudaMemcpy(scale_at_edge, scale.data_ptr, scale_bytes, cudaMemcpyDeviceToDevice));
  scale.data_ptr = scale_at_edge;
  nvte_set_tensor_param_v2(A.data(), kNVTERowwiseScaleInv, &scale, sizeof(scale));

  Tensor D("D", TShape{kN, kM}, DType::kBFloat16);
  Tensor bias;
  Tensor pre_gelu_out;
  Tensor Workspace("Workspace", TShape{static_cast<size_t>(67'108'864)}, DType::kByte);

  nvte_cublas_gemm(A.data(), B.data(), D.data(), bias.data(), pre_gelu_out.data(),
                   /*transa=*/true, /*transb=*/false, /*grad=*/false, Workspace.data(),
                   /*accumulate=*/false, /*use_split_accumulator=*/true,
                   dev_prop.multiProcessorCount, /*stream=*/0);
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());

  std::cerr << "blockwise-oob-probe: clean\n";
  std::exit(0);
}

#undef OOB_CHECK_HIP

}  // namespace

TEST(BlockwiseGEMMBoundaryTest, ScaleReadStaysInsideScaleTensor) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 9 && prop.minor == 5)) {
    GTEST_SKIP() << "The continuous fp32-scale kernel exists only on gfx950";
  }
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(scale_b_boundary_probe(), ::testing::ExitedWithCode(0),
              "blockwise-oob-probe: clean");
}

// ---- blockwise FP8 GEMMs reject A/B data not aligned to 128 B ------------------------------
//
// The gfx942 kernel's cache-swizzled prefetch returns wrong data for rows that do not start on a
// 128-byte line. The GEMM reads A columnwise unless transa, and B columnwise if transb.
namespace {

struct UnalignedRowsParams {
  bool transa;
  bool transb;
  bool a_2d_scaled;
  size_t a_offset;  // bytes
  size_t b_offset;  // bytes
};

constexpr size_t kUnalignedRowsMNK = 256;

// Re-points t's rowwise or columnwise data `offset` bytes into a fresh allocation.
void move_data(Tensor* t, bool columnwise, size_t offset, CudaPtr<>* storage) {
  const NVTEShape shape = columnwise ? t->columnwise_shape() : t->rowwise_shape();
  *storage = cuda_alloc(bytes(shape, t->dtype()) + offset);
  const NVTEBasicTensor data{static_cast<char*>(storage->get()) + offset,
                             static_cast<NVTEDType>(t->dtype()), shape};
  nvte_set_tensor_param_v2(t->data(), columnwise ? kNVTEColumnwiseData : kNVTERowwiseData, &data,
                           sizeof(data));
}

void performBlockwiseUnalignedRowsTest(const UnalignedRowsParams& p) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 9 && prop.minor >= 4)) {
    GTEST_SKIP() << "Blockwise FP8 GEMM is supported only on gfx942 and gfx950";
  }
  unsetenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES");

  // M = N = K, so A and B have the same shape in every layout.
  const size_t dim = kUnalignedRowsMNK;
  Tensor A = make_blockwise_operand(
      "A", {dim, dim}, p.a_2d_scaled ? NVTE_BLOCK_SCALING_2D : NVTE_BLOCK_SCALING_1D,
      /*force_pow2=*/true, /*amax_epsilon=*/1e-4f, /*degenerate=*/false, /*src_scale=*/0.0f,
      DType::kFloat8E4M3, /*columnwise=*/!p.transa);
  Tensor B = make_blockwise_operand("B", {dim, dim}, NVTE_BLOCK_SCALING_1D, /*force_pow2=*/true,
                                    /*amax_epsilon=*/1e-4f, /*degenerate=*/false,
                                    /*src_scale=*/0.0f, DType::kFloat8E4M3,
                                    /*columnwise=*/p.transb);
  CudaPtr<> a_storage, b_storage;
  if (p.a_offset != 0) {
    move_data(&A, /*columnwise=*/!p.transa, p.a_offset, &a_storage);
  }
  if (p.b_offset != 0) {
    move_data(&B, /*columnwise=*/p.transb, p.b_offset, &b_storage);
  }

  Tensor D("D", TShape{dim, dim}, DType::kBFloat16);
  Tensor bias;
  Tensor pre_gelu_out;
  Tensor Workspace("Workspace", TShape{static_cast<size_t>(67'108'864)}, DType::kByte);
  expect_blockwise_error([&]() {
    nvte_cublas_gemm(A.data(), B.data(), D.data(), bias.data(), pre_gelu_out.data(), p.transa,
                     p.transb, /*grad=*/false, Workspace.data(), /*accumulate=*/false,
                     /*use_split_accumulator=*/true, prop.multiProcessorCount, /*stream=*/0);
  }, kBlockwiseAlignError);
}

}  // namespace

class BlockwiseUnalignedRowsGEMMTestSuite
    : public ::testing::TestWithParam<UnalignedRowsParams> {};

TEST_P(BlockwiseUnalignedRowsGEMMTestSuite, TestFp8Blockwise) {
  performBlockwiseUnalignedRowsTest(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTestBlockwise, BlockwiseUnalignedRowsGEMMTestSuite,
    ::testing::Values(UnalignedRowsParams{true, false, false, 16, 0},
                      UnalignedRowsParams{true, false, false, 0, 16},
                      UnalignedRowsParams{true, false, true, 16, 0},
                      UnalignedRowsParams{true, false, true, 0, 16},
                      UnalignedRowsParams{false, false, false, 16, 0},
                      UnalignedRowsParams{false, true, false, 0, 16}),
    [](const testing::TestParamInfo<UnalignedRowsParams>& info) {
      const auto& p = info.param;
      std::string name = std::string(p.transa ? "T" : "N") + (p.transb ? "T" : "N") +
                         (p.a_2d_scaled ? "x1Dx2D" : "x1Dx1D");
      if (p.a_offset != 0) {
        name += "xAoffset" + std::to_string(p.a_offset);
      }
      if (p.b_offset != 0) {
        name += "xBoffset" + std::to_string(p.b_offset);
      }
      return name;
    });

// ---- blockwise FP8 GEMMs reject K % 128 != 0 -----------------------------------------------
TEST(BlockwiseRulesGEMMTestSuite, RejectsKNotMultipleOf128) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 9 && prop.minor >= 4)) {
    GTEST_SKIP() << "Blockwise FP8 GEMM is supported only on gfx942 and gfx950";
  }

  constexpr size_t kM = 256;
  constexpr size_t kN = 256;
  Tensor D("D", TShape{kN, kM}, DType::kBFloat16);
  Tensor bias;
  Tensor pre_gelu_out;
  Tensor Workspace("Workspace", TShape{static_cast<size_t>(67'108'864)}, DType::kByte);
  // Multiples of 16 but not of 128.
  for (const size_t k : {64, 192, 320}) {
    for (const bool a_2d_scaled : {false, true}) {
      SCOPED_TRACE("K=" + std::to_string(k) + (a_2d_scaled ? " 1Dx2D" : " 1Dx1D"));
      Tensor A = make_blockwise_operand(
          "A", {kM, k}, a_2d_scaled ? NVTE_BLOCK_SCALING_2D : NVTE_BLOCK_SCALING_1D,
          /*force_pow2=*/true, /*amax_epsilon=*/1e-4f, /*degenerate=*/false, /*src_scale=*/0.0f);
      Tensor B = make_blockwise_operand("B", {kN, k}, NVTE_BLOCK_SCALING_1D, /*force_pow2=*/true,
                                        /*amax_epsilon=*/1e-4f, /*degenerate=*/false,
                                        /*src_scale=*/0.0f);
      expect_blockwise_error([&]() {
        nvte_cublas_gemm(A.data(), B.data(), D.data(), bias.data(), pre_gelu_out.data(),
                         /*transa=*/true, /*transb=*/false, /*grad=*/false, Workspace.data(),
                         /*accumulate=*/false, /*use_split_accumulator=*/true,
                         prop.multiProcessorCount, /*stream=*/0);
      }, kBlockwiseKError);
    }
  }
}

namespace {

// With the single-launch grouped GEMMs requested, blockwise FP8 must still run per GEMM, and a
// grouped GEMM with one bad operand must be rejected before any of its GEMMs launches. Only the
// second GEMM breaks a rule: its K is k1, and its B data is moved by b1_offset bytes.
void performGroupedRejectsTest(size_t k1, size_t b1_offset, const char* expected) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 9 && prop.minor >= 4)) {
    GTEST_SKIP() << "Blockwise FP8 GEMM is supported only on gfx942 and gfx950";
  }

  constexpr size_t kM = 256;
  constexpr size_t kN = 256;
  const std::vector<size_t> ks = {256, k1};
  const int num_gemms = static_cast<int>(ks.size());
  std::vector<Tensor> A, B, D;
  std::vector<Tensor> bias(num_gemms), pre_gelu_out(num_gemms);
  for (int i = 0; i < num_gemms; ++i) {
    const std::string idx = std::to_string(i);
    A.push_back(make_blockwise_operand("A" + idx, {kM, ks[i]}, NVTE_BLOCK_SCALING_1D,
                                       /*force_pow2=*/true, /*amax_epsilon=*/1e-4f,
                                       /*degenerate=*/false, /*src_scale=*/0.0f));
    B.push_back(make_blockwise_operand("B" + idx, {kN, ks[i]}, NVTE_BLOCK_SCALING_1D,
                                       /*force_pow2=*/true, /*amax_epsilon=*/1e-4f,
                                       /*degenerate=*/false, /*src_scale=*/0.0f));
    D.emplace_back("D" + idx, TShape{kN, kM}, DType::kBFloat16);
    // Sentinel fill, so a GEMM that ran shows up.
    NVTE_CHECK_CUDA(cudaMemset(D[i].rowwise_dptr(), 0x7B, kN * kM * sizeof(bf16)));
  }
  CudaPtr<> b1_storage;
  if (b1_offset != 0) {
    move_data(&B[1], /*columnwise=*/false, b1_offset, &b1_storage);
  }
  std::vector<NVTETensor> A_ptrs, B_ptrs, D_ptrs, bias_ptrs, gelu_ptrs;
  for (int i = 0; i < num_gemms; ++i) {
    A_ptrs.push_back(A[i].data());
    B_ptrs.push_back(B[i].data());
    D_ptrs.push_back(D[i].data());
    bias_ptrs.push_back(bias[i].data());
    gelu_ptrs.push_back(pre_gelu_out[i].data());
  }
  // The per-GEMM path takes workspace[i % num_streams].
  const int num_streams = nvte_get_num_compute_streams();
  std::vector<Tensor> workspaces;
  for (int s = 0; s < num_streams; ++s) {
    workspaces.emplace_back("Workspace" + std::to_string(s),
                            TShape{static_cast<size_t>(67'108'864)}, DType::kByte);
  }
  std::vector<NVTETensor> workspace_ptrs;
  for (const Tensor& w : workspaces) {
    workspace_ptrs.push_back(w.data());
  }

  setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1", 1);
  expect_blockwise_error([&]() {
    nvte_multi_tensor_gemm(A_ptrs.data(), B_ptrs.data(), D_ptrs.data(), bias_ptrs.data(),
                           gelu_ptrs.data(), num_gemms, /*transa=*/true, /*transb=*/false,
                           /*grad=*/false, workspace_ptrs.data(), /*accumulate=*/false,
                           /*use_split_accumulator=*/true, prop.multiProcessorCount,
                           /*stream=*/0);
  }, expected);
  unsetenv("NVTE_USE_CUTLASS_GROUPED_GEMM");

  // The valid first GEMM must not have run either.
  NVTE_CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<uint8_t> d0(kN * kM * sizeof(bf16));
  NVTE_CHECK_CUDA(cudaMemcpy(d0.data(), D[0].rowwise_dptr(), d0.size(), cudaMemcpyDeviceToHost));
  size_t changed = 0;
  for (const uint8_t byte : d0) {
    changed += byte == 0x7B ? 0 : 1;
  }
  EXPECT_EQ(changed, 0u);
}

}  // namespace

TEST(BlockwiseRulesGEMMTestSuite, GroupedRejectsKNotMultipleOf128) {
  performGroupedRejectsTest(/*k1=*/192, /*b1_offset=*/0, kBlockwiseKError);
}

TEST(BlockwiseRulesGEMMTestSuite, GroupedRejectsUnalignedData) {
  performGroupedRejectsTest(/*k1=*/256, /*b1_offset=*/16, kBlockwiseAlignError);
}

// HipKittens gfx1250 GEMM cases that the generic suites do not reach. Each case asserts the kernel
// that the planner in kittens/cdna5 picks for it on gfx1250 (non-strict). The shapes are small so
// that the cases also run under emulation; cases named *Large are not. The tiles that need a GEMM
// larger than the device are reached by giving the GEMM a few CUs only (sm_count), as the
// comm-overlap GEMMs do. Such a GEMM must not use the split-K and multicast kernels.
struct HkEpilogueParams {
  const char* name;
  size_t m, k, n;
  Layout layout;
  bool bias_grad;
  bool dgelu;
  float alpha;
  float beta;
  bool fp32_output;
  const char* plan;  // see expect_gemm_plan
  int sm_count = 0;  // CUs the GEMM may use, 0 for the whole device
};

static int hk_sm_count(const cudaDeviceProp& prop, int sm_count) {
  return sm_count == 0 ? prop.multiProcessorCount : sm_count;
}

template <typename In_Type, typename D_Type>
void performHkEpilogueTest(const HkEpilogueParams& p) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 12 && prop.minor == 5)) {
    GTEST_SKIP() << "HipKittens 16-bit GEMM requires gfx1250";
  }
  ScopedEnv backend_env("NVTE_ROCM_USE_HIPBLASLT", "0");
  const DType in_dtype = TypeInfo<In_Type>::dtype;
  const DType dtype = TypeInfo<D_Type>::dtype;
  const TestParams params = {p.m, p.k, p.n, false, false, p.layout.first, p.layout.second,
                             NVTEScalingMode::NVTE_DELAYED_TENSOR_SCALING, false};
  Tensor A("A", params.transa ? TShape{p.m, p.k} : TShape{p.k, p.m}, in_dtype);
  Tensor B("B", params.transb ? TShape{p.k, p.n} : TShape{p.n, p.k}, in_dtype);
  Tensor D("D", TShape{p.n, p.m}, dtype);
  Tensor product("product", TShape{p.n, p.m}, DType::kFloat32);
  Tensor bias_grad, gelu_aux;
  Tensor Workspace("Workspace", TShape{134'217'728}, DType::kByte);
  fillUniform(&A);
  fillUniform(&B);
  fillUniform(&D);
  if (p.bias_grad) {
    bias_grad = Tensor("bias_grad", TShape{p.n}, dtype);
  }
  if (p.dgelu) {
    gelu_aux = Tensor("gelu_aux", TShape{p.n, p.m}, in_dtype);
    fillUniform(&gelu_aux);
  }

  run_reference<In_Type, In_Type, In_Type, In_Type, fp32>(params, A, B, nullptr, product, product, nullptr);
  product.to_cpu();
  std::vector<D_Type> ref_d(p.m * p.n);
  for (size_t i = 0; i < p.m * p.n; ++i) {
    float x = p.alpha * product.rowwise_cpu_dptr<fp32>()[i] +
              p.beta * static_cast<float>(D.rowwise_cpu_dptr<D_Type>()[i]);
    if (p.dgelu) {
      x *= ref_dgelu(static_cast<float>(gelu_aux.rowwise_cpu_dptr<In_Type>()[i]));
    }
    ref_d[i] = static_cast<D_Type>(x);
  }

  const std::string log = run_gemm_on(kHipKittens, [&] {
    nvte_cublas_gemm_scaled(A.data(), B.data(), D.data(), bias_grad.data(), gelu_aux.data(),
                            params.transa, params.transb, p.bias_grad || p.dgelu, Workspace.data(),
                            p.alpha, p.beta, false, hk_sm_count(prop, p.sm_count), 0);
  });
  expect_gemm_plan(log, prop, p.plan);
  D.to_cpu();
  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  auto [atol, rtol] = getTestTolerances(DType::kBFloat16, false, false);
  compareResults("D", D, ref_d.data(), true, atol, rtol);
  if (p.bias_grad) {
    std::vector<D_Type> ref_bias_grad(p.n);
    for (size_t j = 0; j < p.n; ++j) {
      float sum = 0.0f;
      for (size_t kk = 0; kk < p.k; ++kk) {
        const size_t idx = params.transb ? kk * p.n + j : j * p.k + kk;
        sum += static_cast<float>(B.rowwise_cpu_dptr<In_Type>()[idx]);
      }
      ref_bias_grad[j] = static_cast<D_Type>(sum);
    }
    bias_grad.to_cpu();
    compareResults("bias_grad", bias_grad, ref_bias_grad.data(), true, atol, rtol);
  }
}

class HkEpilogueGEMMTestSuite : public ::testing::TestWithParam<HkEpilogueParams> {};

TEST_P(HkEpilogueGEMMTestSuite, Testbf16xbf16) {
  if (GetParam().fp32_output) {
    performHkEpilogueTest<bf16, fp32>(GetParam());
  } else {
    performHkEpilogueTest<bf16, bf16>(GetParam());
  }
}

TEST_P(HkEpilogueGEMMTestSuite, Testfp16xfp16) {
  if (GetParam().fp32_output) {
    performHkEpilogueTest<fp16, fp32>(GetParam());
  } else {
    performHkEpilogueTest<fp16, fp16>(GetParam());
  }
}

#define HK_PLAN(TILE_, SPLITS_, PERSISTENT_, MULTICAST_) \
  "tile=" TILE_ " splits=" #SPLITS_ " persistent=" #PERSISTENT_ " multicast=" #MULTICAST_

INSTANTIATE_TEST_SUITE_P(
    OperatorTestHK, HkEpilogueGEMMTestSuite,
    ::testing::Values(
        // bias-gradient epilogue with accumulation into an FP32 output, dGELU epilogue
        HkEpilogueParams{"BiasGradAccumulateFp32", 520, 200, 1000, kNT, true, false, 1.0f, 1.0f, true,
                         HK_PLAN("256x256", 1, 0, 0)},
        HkEpilogueParams{"AlphaDGelu", 520, 200, 1000, kNN, false, true, 0.5f, 0.0f, false,
                         HK_PLAN("256x256", 1, 0, 0)},
        // single-launch split-K; the 4-split cases have edge tiles or many tiles
        HkEpilogueParams{"SplitKAlphaAccumulate", 768, 4096, 1024, kTN, false, false, 0.5f, 1.0f, false,
                         HK_PLAN("128x128", 4, 0, 0)},
        HkEpilogueParams{"SplitK2", 128, 2048, 128, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("128x128", 2, 0, 0)},
        HkEpilogueParams{"SplitK4AlphaFp32", 136, 4096, 120, kNN, false, false, 0.5f, 0.0f, true,
                         HK_PLAN("128x128", 4, 0, 0)},
        HkEpilogueParams{"SplitK8Accumulate", 128, 8192, 128, kNT, false, false, 1.0f, 1.0f, false,
                         HK_PLAN("128x128", 8, 0, 0)},
        // multicast clusters of 2x2 workgroups
        HkEpilogueParams{"MulticastTN", 512, 256, 1024, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("128x128", 1, 0, 1)},
        HkEpilogueParams{"MulticastNN", 512, 256, 1024, kNN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("128x128", 1, 0, 1)},
        HkEpilogueParams{"MulticastNT", 512, 256, 1024, kNT, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("128x128", 1, 0, 1)},
        // persistent kernel: 9 tiles on 8 CUs
        HkEpilogueParams{"Persistent", 768, 96, 768, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x256", 1, 1, 0), 8},
        // persistent kernel with multicast clusters of 4x4 workgroups: 512 tiles on the whole device
        HkEpilogueParams{"PersistentMulticastLarge", 8192, 256, 4096, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x256", 1, 1, 1)},
        // The same kernel must not be picked on a few CUs: 128 tiles on 16 CUs used to hang.
        HkEpilogueParams{"PersistentReducedCusLarge", 2048, 256, 4096, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x256", 1, 1, 0), 16},
        // 160x256 tile (TN only): 10 tiles on 8 CUs
        HkEpilogueParams{"Tile160x256", 320, 128, 1280, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("160x256", 1, 0, 0), 8},
        // 256x128 tile: 8 tiles on 8 CUs
        HkEpilogueParams{"Tile256x128", 512, 96, 512, kNN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x128", 1, 0, 0), 8},
        HkEpilogueParams{"Tile256x128Accumulate", 512, 128, 512, kNT, false, false, 0.5f, 1.0f, false,
                         HK_PLAN("256x128", 1, 0, 0), 8},
        // 256x256 tile without an epilogue: 6 tiles on 8 CUs
        HkEpilogueParams{"Tile256x256", 512, 96, 768, kNN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x256", 1, 0, 0), 8},
        // the SplitK2 and MulticastTN shapes on 8 CUs: no split-K, no multicast
        HkEpilogueParams{"NoSplitKReducedCus", 128, 2048, 128, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("128x128", 1, 0, 0), 8},
        HkEpilogueParams{"NoMulticastReducedCus", 512, 256, 1024, kTN, false, false, 1.0f, 0.0f, false,
                         HK_PLAN("256x256", 1, 0, 0), 8}),
    [](const testing::TestParamInfo<HkEpilogueParams>& info) { return std::string(info.param.name); });

struct HkMxfp8Params {
  const char* name;
  size_t m, k, n;
  Layout layout;
  bool bias;
  float alpha;
  float beta;
  bool fp32_output;
  const char* plan;  // see expect_gemm_plan
  int sm_count = 0;  // CUs the GEMM may use, 0 for the whole device
};

// MXFP8 GEMM on HipKittens against the reference kernel run on the dequantized operands, which
// shares no code with either GEMM backend.
template <typename D_Type>
void performHkMxfp8Test(const HkMxfp8Params& p) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 12 && prop.minor == 5)) {
    GTEST_SKIP() << "HipKittens MXFP8 GEMM accumulate, alpha and tile cases require gfx1250";
  }
  ScopedEnv backend_env("NVTE_ROCM_USE_HIPBLASLT", "0");
  const DType dtype = TypeInfo<D_Type>::dtype;
  const bool transa = p.layout.first;
  const bool transb = p.layout.second;
  const TestParams params = {p.m, p.k, p.n, false, false, transa, transb,
                             NVTEScalingMode::NVTE_DELAYED_TENSOR_SCALING, false};
  const TShape a_shape = transa ? TShape{p.m, p.k} : TShape{p.k, p.m};
  const TShape b_shape = transb ? TShape{p.k, p.n} : TShape{p.n, p.k};

  Tensor A_src("A", a_shape, DType::kBFloat16);
  Tensor B_src("B", b_shape, DType::kBFloat16);
  fillUniform(&A_src);
  fillUniform(&B_src);
  Tensor A_fp8("A_fp8", a_shape, DType::kFloat8E4M3, transa, !transa, NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  Tensor B_fp8("B_fp8", b_shape, DType::kFloat8E4M3, !transb, transb, NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  nvte_quantize(A_src.data(), A_fp8.data(), 0);
  nvte_quantize(B_src.data(), B_fp8.data(), 0);
  Tensor A_ref("A_ref", a_shape, DType::kBFloat16);
  Tensor B_ref("B_ref", b_shape, DType::kBFloat16);
  nvte_dequantize(A_fp8.data(), A_ref.data(), 0);
  nvte_dequantize(B_fp8.data(), B_ref.data(), 0);
  swizzle_mxfp8_scales(A_fp8, transa);
  swizzle_mxfp8_scales(B_fp8, !transb);

  Tensor D("D", TShape{p.n, p.m}, dtype);
  Tensor product("product", TShape{p.n, p.m}, DType::kFloat32);
  Tensor bias, pre_gelu_out;
  Tensor Workspace("Workspace", TShape{134'217'728}, DType::kByte);
  fillUniform(&D);
  if (p.bias) {
    bias = Tensor("bias", TShape{p.m}, DType::kBFloat16);
    fillUniform(&bias);
  }

  run_reference<bf16, bf16, bf16, bf16, fp32>(params, A_ref, B_ref, nullptr, product, product, nullptr);
  product.to_cpu();
  std::vector<D_Type> ref_d(p.m * p.n);
  for (size_t i = 0; i < p.m * p.n; ++i) {
    float x = p.alpha * product.rowwise_cpu_dptr<fp32>()[i] +
              p.beta * static_cast<float>(D.rowwise_cpu_dptr<D_Type>()[i]);
    if (p.bias) {
      x += static_cast<float>(bias.rowwise_cpu_dptr<bf16>()[i % p.m]);
    }
    ref_d[i] = static_cast<D_Type>(x);
  }

  const std::string log = run_gemm_on(kHipKittens, [&] {
    nvte_cublas_gemm_scaled(A_fp8.data(), B_fp8.data(), D.data(), bias.data(), pre_gelu_out.data(),
                            transa, transb, false, Workspace.data(), p.alpha, p.beta, false,
                            hk_sm_count(prop, p.sm_count), 0);
  });
  expect_gemm_plan(log, prop, p.plan);
  D.to_cpu();
  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  auto [atol, rtol] = getTestTolerances(dtype, true, true);
  compareResults("D", D, ref_d.data(), true, atol, rtol);
}

class HkMxfp8GEMMTestSuite : public ::testing::TestWithParam<HkMxfp8Params> {};

TEST_P(HkMxfp8GEMMTestSuite, Testfp8xfp8) {
  if (GetParam().fp32_output) {
    performHkMxfp8Test<fp32>(GetParam());
  } else {
    performHkMxfp8Test<bf16>(GetParam());
  }
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTestHK, HkMxfp8GEMMTestSuite,
    ::testing::Values(
        // accumulate and alpha in each layout (NT is wgrad into main_grad)
        HkMxfp8Params{"AccumulateTN", 256, 256, 256, kTN, false, 1.0f, 1.0f, false, HK_PLAN("128x128", 1, 0, 0)},
        HkMxfp8Params{"AlphaAccumulateNN", 256, 256, 256, kNN, false, 0.5f, 1.0f, false,
                      HK_PLAN("128x128", 1, 0, 0)},
        HkMxfp8Params{"AlphaAccumulateNTFp32", 272, 256, 304, kNT, false, 0.5f, 1.0f, true,
                      HK_PLAN("128x128", 1, 0, 0)},
        HkMxfp8Params{"Alpha", 256, 256, 256, kTN, false, 0.5f, 0.0f, false, HK_PLAN("128x128", 1, 0, 0)},
        // bias epilogue with accumulation (TN only)
        HkMxfp8Params{"BiasAccumulate", 256, 256, 256, kTN, true, 1.0f, 1.0f, false, HK_PLAN("256x256", 1, 0, 0)},
        HkMxfp8Params{"BiasAccumulateFp32", 272, 256, 304, kTN, true, 1.0f, 1.0f, true,
                      HK_PLAN("256x256", 1, 0, 0)},
        // 256x256 tile because K is not a multiple of 128
        HkMxfp8Params{"KTail", 256, 160, 256, kTN, false, 1.0f, 0.0f, false, HK_PLAN("256x256", 1, 0, 0)},
        // single-launch split-K on both kernels
        HkMxfp8Params{"SplitK2", 128, 6144, 128, kTN, false, 1.0f, 0.0f, false, HK_PLAN("256x256", 2, 0, 0)},
        HkMxfp8Params{"SplitK2AlphaAccumulate", 256, 6144, 128, kNT, false, 0.5f, 1.0f, false,
                      HK_PLAN("128x128", 2, 0, 0)},
        HkMxfp8Params{"SplitK4Large", 128, 12288, 128, kNN, false, 1.0f, 0.0f, true, HK_PLAN("256x256", 4, 0, 0)},
        HkMxfp8Params{"SplitK8Large", 128, 24576, 128, kNT, false, 1.0f, 0.0f, false, HK_PLAN("256x256", 8, 0, 0)},
        // multicast clusters of 2x2 workgroups need a tile per CU: 256 tiles on the whole device
        HkMxfp8Params{"MulticastTNLarge", 4096, 256, 4096, kTN, false, 1.0f, 0.0f, false,
                      HK_PLAN("256x256", 1, 0, 1)},
        HkMxfp8Params{"MulticastNTLarge", 4096, 256, 4096, kNT, false, 1.0f, 0.0f, false,
                      HK_PLAN("256x256", 1, 0, 1)},
        // 256x128 tile: 6 tiles on 8 CUs
        HkMxfp8Params{"Tile256x128", 512, 256, 384, kTN, false, 1.0f, 0.0f, false, HK_PLAN("256x128", 1, 0, 0), 8},
        // 256x256 tile: 4 tiles on 8 CUs
        HkMxfp8Params{"Tile256x256", 512, 256, 512, kNN, false, 1.0f, 0.0f, false, HK_PLAN("256x256", 1, 0, 0), 8},
        // a tile per CU and the SplitK2 shape on a few CUs: no multicast, no split-K
        HkMxfp8Params{"NoMulticastReducedCus", 512, 256, 512, kTN, false, 1.0f, 0.0f, false,
                      HK_PLAN("256x256", 1, 0, 0), 4},
        HkMxfp8Params{"NoSplitKReducedCus", 128, 6144, 128, kTN, false, 1.0f, 0.0f, false,
                      HK_PLAN("128x128", 1, 0, 0), 8}),
    [](const testing::TestParamInfo<HkMxfp8Params>& info) { return std::string(info.param.name); });

// GEMMs that hipBLASLt cannot run and that HipKittens declines. They must fail with an error that
// names the limitation of each backend (for HipKittens, the reason the kernel side gives), not
// with an error from the hipBLASLt path.
struct HkDeclineParams {
  const char* name;
  bool mxfp8;
  Layout layout;
  bool bias;
  bool gelu;
  bool grad;
  float beta;
  bool fp32_output;
  bool swizzled_scales;
  const char* hipblaslt_reason;
  const char* hipkittens_reason;
};

constexpr const char* kNoBackendError = "No GEMM backend can run this GEMM";
constexpr const char* kHipBLASLtBias = "hipBLASLt does not support MXFP8 GEMMs with bias";
constexpr const char* kHipBLASLtGelu =
    "hipBLASLt does not support BF16/FP16 GEMMs with a GELU epilogue on gfx1250";
constexpr const char* kHipKittensDeclined = "HipKittens declined: ";
constexpr const char* kPlainScalesError = "MXFP8 GEMM on gfx1250 requires GEMM-swizzled scales on both operands";

class HkDeclineGEMMTestSuite : public ::testing::TestWithParam<HkDeclineParams> {};

TEST_P(HkDeclineGEMMTestSuite, ReportsBothBackends) {
  const HkDeclineParams& p = GetParam();
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 12 && prop.minor == 5)) {
    GTEST_SKIP() << "The gfx1250 GEMM routing requires gfx1250";
  }
  ScopedEnv backend_env("NVTE_ROCM_USE_HIPBLASLT", "0");
  const size_t m = 64, k = 64, n = 64;
  const bool transa = p.layout.first;
  const bool transb = p.layout.second;
  const TShape a_shape = transa ? TShape{m, k} : TShape{k, m};
  const TShape b_shape = transb ? TShape{k, n} : TShape{n, k};
  const DType dtype = p.fp32_output ? DType::kFloat32 : DType::kBFloat16;

  Tensor A_src("A", a_shape, DType::kBFloat16);
  Tensor B_src("B", b_shape, DType::kBFloat16);
  fillUniform(&A_src);
  fillUniform(&B_src);
  Tensor A_fp8("A_fp8", a_shape, DType::kFloat8E4M3, transa, !transa, NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  Tensor B_fp8("B_fp8", b_shape, DType::kFloat8E4M3, !transb, transb, NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
  if (p.mxfp8) {
    nvte_quantize(A_src.data(), A_fp8.data(), 0);
    nvte_quantize(B_src.data(), B_fp8.data(), 0);
    if (p.swizzled_scales) {
      swizzle_mxfp8_scales(A_fp8, transa);
      swizzle_mxfp8_scales(B_fp8, !transb);
    }
  }
  Tensor D("D", TShape{n, m}, dtype);
  Tensor bias, pre_gelu_out;
  Tensor Workspace("Workspace", TShape{33'554'432}, DType::kByte);
  fillUniform(&D);
  if (p.bias) {
    bias = Tensor("bias", TShape{p.grad ? n : m}, p.mxfp8 ? DType::kBFloat16 : dtype);
    fillUniform(&bias);
  }
  if (p.gelu) {
    pre_gelu_out = Tensor("pre_gelu_out", TShape{n, m}, DType::kBFloat16);
    fillUniform(&pre_gelu_out);
  }

  std::string error;
  try {
    nvte_cublas_gemm_scaled((p.mxfp8 ? A_fp8 : A_src).data(), (p.mxfp8 ? B_fp8 : B_src).data(), D.data(),
                            bias.data(), pre_gelu_out.data(), transa, transb, p.grad, Workspace.data(), 1.0f,
                            p.beta, false, prop.multiProcessorCount, 0);
  } catch (const std::runtime_error& e) {
    error = e.what();
  }
  (void)cudaDeviceSynchronize();
  ASSERT_FALSE(error.empty()) << "The GEMM was not rejected";
  RecordProperty("error", error);
  if (p.hipblaslt_reason != nullptr) {
    EXPECT_NE(error.find(kNoBackendError), std::string::npos) << error;
    EXPECT_NE(error.find(p.hipblaslt_reason), std::string::npos) << error;
    EXPECT_NE(error.find(kHipKittensDeclined), std::string::npos) << error;
  }
  EXPECT_NE(error.find(p.hipkittens_reason), std::string::npos) << error;
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTestHK, HkDeclineGEMMTestSuite,
    ::testing::Values(
        HkDeclineParams{"Mxfp8BiasAccumulateNN", true, kNN, true, false, false, 1.0f, false, true,
                        kHipBLASLtBias, "bias with accumulate is TN only"},
        HkDeclineParams{"Mxfp8BiasAccumulateNT", true, kNT, true, false, false, 1.0f, false, true,
                        kHipBLASLtBias, "bias with accumulate is TN only"},
        HkDeclineParams{"Mxfp8BiasGradNT", true, kNT, true, false, true, 0.0f, false, true,
                        kHipBLASLtBias, "grad epilogues (bias-grad, DGELU) are not implemented for MXFP8"},
        // Not a backend decision: plain scales are rejected before the GEMM is routed.
        HkDeclineParams{"Mxfp8AccumulateNTPlainScales", true, kNT, false, false, false, 1.0f, false, false,
                        nullptr, kPlainScalesError},
        HkDeclineParams{"Bf16GeluFp32TN", false, kTN, false, true, false, 0.0f, true, true,
                        kHipBLASLtGelu, "GELU epilogue needs aux dtype = operand dtype, 16-bit output, beta = 0"},
        HkDeclineParams{"Bf16GeluAccumulateTN", false, kTN, false, true, false, 1.0f, false, true,
                        kHipBLASLtGelu, "GELU epilogue needs aux dtype = operand dtype, 16-bit output, beta = 0"},
        HkDeclineParams{"Bf16DGeluFp32NN", false, kNN, false, true, true, 0.0f, true, true,
                        kHipBLASLtGelu, "DGELU epilogue is NN only, aux dtype = operand dtype, 16-bit output"}),
    [](const testing::TestParamInfo<HkDeclineParams>& info) { return std::string(info.param.name); });

// Grouped GEMMs (the GEMMs of GroupedLinear) on gfx1250. One HipKittens launch runs all the groups
// unless NVTE_USE_HIPKITTENS_GROUPED_GEMM=0; a grouped GEMM that HipKittens declines runs one GEMM
// per group. The groups share M, and N (K for NT, the weight gradient) differs from group to
// group. Each group is checked against the reference kernel, which shares no code with HipKittens.
struct HkGroupedParams {
  const char* name;
  bool mxfp8;
  Layout layout;
  size_t m, k, n;              // the ragged dimension is taken from `ragged`
  std::vector<size_t> ragged;  // N of each group, K for NT; 0 is an empty group
  bool fp32_output;
  bool accumulate;
  bool bias;                      // bias for TN, bias gradient for NT
  const char* plan;               // HK_GROUPED_PLAN of the grouped launch on gfx1250
  const char* decline = nullptr;  // reason HipKittens must give for running one GEMM per group
  int sm_count        = 0;        // CUs the GEMM may use, 0 for the whole device
  bool disable        = false;    // run with NVTE_USE_HIPKITTENS_GROUPED_GEMM=0
};

static size_t count_in(const std::string& log, const std::string& what) {
  size_t count = 0;
  for (size_t pos = log.find(what); pos != std::string::npos; pos = log.find(what, pos + 1)) {
    count++;
  }
  return count;
}

template <typename In_Type, typename D_Type>
void performHkGroupedTest(const HkGroupedParams& p) {
  cudaDeviceProp prop;
  (void)cudaGetDeviceProperties(&prop, 0);
  if (!(prop.major == 12 && prop.minor == 5)) {
    GTEST_SKIP() << "HipKittens grouped GEMM by default requires gfx1250";
  }
  ScopedEnv backend_env("NVTE_ROCM_USE_HIPBLASLT", "0");
  // The default selection: no grouped GEMM variable is set, whatever earlier tests left behind.
  ScopedEnv grouped_env("NVTE_USE_HIPKITTENS_GROUPED_GEMM", p.disable ? "0" : nullptr);
  ScopedEnv cutlass_env("NVTE_USE_CUTLASS_GROUPED_GEMM", nullptr);
  ScopedEnv ck_env("NVTE_USE_CK_GROUPED_GEMM", nullptr);
  const DType in_dtype = TypeInfo<In_Type>::dtype;
  const DType dtype    = TypeInfo<D_Type>::dtype;
  const bool transa    = p.layout.first;
  const bool transb    = p.layout.second;
  const int num_gemms  = static_cast<int>(p.ragged.size());

  std::vector<Tensor> A, B, D;
  std::vector<Tensor> bias(num_gemms), pre_gelu_out(num_gemms);
  std::vector<std::vector<D_Type>> ref_d(num_gemms), ref_bias_grad(num_gemms);
  size_t launched = 0;
  for (int i = 0; i < num_gemms; ++i) {
    const std::string idx = std::to_string(i);
    const size_t n        = transb ? p.n : p.ragged[i];
    const size_t k        = transb ? p.ragged[i] : p.k;
    const bool empty      = n * k == 0;
    const TestParams params = {p.m, k, n, false, false, transa, transb,
                               NVTEScalingMode::NVTE_DELAYED_TENSOR_SCALING, false};
    const TShape a_shape = transa ? TShape{p.m, k} : TShape{k, p.m};
    const TShape b_shape = transb ? TShape{k, n} : TShape{n, k};
    Tensor A_ref("A" + idx, a_shape, in_dtype);
    Tensor B_ref("B" + idx, b_shape, in_dtype);
    if (p.mxfp8) {
      Tensor A_fp8("A_fp8" + idx, a_shape, DType::kFloat8E4M3, transa, !transa,
                   NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
      Tensor B_fp8("B_fp8" + idx, b_shape, DType::kFloat8E4M3, !transb, transb,
                   NVTEScalingMode::NVTE_MXFP8_1D_SCALING);
      if (p.m * k != 0) {
        Tensor A_src("A_src" + idx, a_shape, in_dtype);
        fillUniform(&A_src);
        nvte_quantize(A_src.data(), A_fp8.data(), 0);
        nvte_dequantize(A_fp8.data(), A_ref.data(), 0);
        swizzle_mxfp8_scales(A_fp8, transa);
      }
      if (!empty) {
        Tensor B_src("B_src" + idx, b_shape, in_dtype);
        fillUniform(&B_src);
        nvte_quantize(B_src.data(), B_fp8.data(), 0);
        nvte_dequantize(B_fp8.data(), B_ref.data(), 0);
        swizzle_mxfp8_scales(B_fp8, !transb);
      }
      A.push_back(std::move(A_fp8));
      B.push_back(std::move(B_fp8));
    } else if (!empty) {
      fillUniform(&A_ref);
      fillUniform(&B_ref);
    }
    D.emplace_back("D" + idx, TShape{n, p.m}, dtype);
    if (n != 0) {
      fillUniform(&D[i]);
    }
    if (p.bias && !transb) {
      bias[i] = Tensor("bias" + idx, TShape{p.m}, in_dtype);
      fillUniform(&bias[i]);
    }
    if (p.bias && transb) {
      bias[i] = Tensor("bias_grad" + idx, TShape{n}, dtype);
    }

    std::vector<fp32> ref_product(p.m * n, 0.0f);
    if (!empty) {
      Tensor product("product" + idx, TShape{n, p.m}, DType::kFloat32);
      run_reference<In_Type, In_Type, In_Type, In_Type, fp32>(params, A_ref, B_ref, nullptr, product, product,
                                                              nullptr);
      product.to_cpu();
      std::copy_n(product.rowwise_cpu_dptr<fp32>(), ref_product.size(), ref_product.begin());
      launched++;
    }
    ref_d[i].resize(p.m * n);
    for (size_t j = 0; j < p.m * n; ++j) {
      float x = ref_product[j];
      if (p.accumulate) {
        x += static_cast<float>(D[i].rowwise_cpu_dptr<D_Type>()[j]);
      }
      if (p.bias && !transb) {
        x += static_cast<float>(bias[i].rowwise_cpu_dptr<In_Type>()[j % p.m]);
      }
      ref_d[i][j] = static_cast<D_Type>(x);
    }
    if (p.bias && transb) {
      B_ref.to_cpu();
      ref_bias_grad[i].resize(n);
      for (size_t j = 0; j < n; ++j) {
        float sum = 0.0f;
        for (size_t kk = 0; kk < k; ++kk) {
          sum += static_cast<float>(B_ref.rowwise_cpu_dptr<In_Type>()[kk * n + j]);
        }
        ref_bias_grad[i][j] = static_cast<D_Type>(sum);
      }
    }
    if (!p.mxfp8) {
      A.push_back(std::move(A_ref));
      B.push_back(std::move(B_ref));
    }
  }

  std::vector<NVTETensor> A_ptrs, B_ptrs, D_ptrs, bias_ptrs, gelu_ptrs;
  for (int i = 0; i < num_gemms; ++i) {
    A_ptrs.push_back(A[i].data());
    B_ptrs.push_back(B[i].data());
    D_ptrs.push_back(D[i].data());
    bias_ptrs.push_back(bias[i].data());
    gelu_ptrs.push_back(pre_gelu_out[i].data());
  }
  // The per-GEMM path takes workspace[i % num_streams].
  const int num_streams = nvte_get_num_compute_streams();
  std::vector<Tensor> workspaces;
  std::vector<NVTETensor> workspace_ptrs;
  for (int s = 0; s < num_streams; ++s) {
    workspaces.emplace_back("Workspace" + std::to_string(s), TShape{static_cast<size_t>(33'554'432)},
                            DType::kByte);
  }
  for (const Tensor& w : workspaces) {
    workspace_ptrs.push_back(w.data());
  }

  const std::string log = run_gemm_on(kHipKittens, [&] {
    nvte_multi_tensor_gemm(A_ptrs.data(), B_ptrs.data(), D_ptrs.data(), bias_ptrs.data(), gelu_ptrs.data(),
                           num_gemms, transa, transb, transb || !transa, workspace_ptrs.data(), p.accumulate,
                           false, hk_sm_count(prop, p.sm_count), 0);
  });
  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

  const std::string groups = " grouped groups=" + std::to_string(num_gemms) + " ";
  if (p.disable) {
    EXPECT_EQ(count_in(log, " grouped "), 0u) << log;
    EXPECT_EQ(count_in(log, "[GEMM] backend=hipkittens m="), launched) << log;
  } else if (p.decline != nullptr) {
    EXPECT_EQ(count_in(log, "[GEMM] per-group" + groups), 1u) << log;
    EXPECT_NE(log.find(std::string("(HipKittens declined: ") + p.decline + ")\n"), std::string::npos) << log;
    EXPECT_EQ(count_in(log, "[GEMM] backend=hipkittens m="), launched) << log;
  } else {
    EXPECT_EQ(count_in(log, "[GEMM] "), 1u) << log;
    EXPECT_EQ(count_in(log, "[GEMM] backend=hipkittens" + groups), 1u) << log;
    expect_gemm_plan(log, prop, p.plan);
  }

  auto [atol, rtol] = p.mxfp8 ? getTestTolerances(dtype, true, true)
                              : getTestTolerances(DType::kBFloat16, false, false);
  for (int i = 0; i < num_gemms; ++i) {
    SCOPED_TRACE("group " + std::to_string(i));
    if (!ref_d[i].empty()) {
      compareResults("D", D[i], ref_d[i].data(), true, atol, rtol);
    }
    if (!ref_bias_grad[i].empty()) {
      compareResults("bias_grad", bias[i], ref_bias_grad[i].data(), true, atol, rtol);
    }
  }
}

class HkGroupedGEMMTestSuite : public ::testing::TestWithParam<HkGroupedParams> {};

TEST_P(HkGroupedGEMMTestSuite, Testbf16) {
  if (GetParam().fp32_output) {
    performHkGroupedTest<bf16, fp32>(GetParam());
  } else {
    performHkGroupedTest<bf16, bf16>(GetParam());
  }
}

TEST_P(HkGroupedGEMMTestSuite, Testfp16) {
  if (GetParam().mxfp8) {
    GTEST_SKIP() << "MXFP8 cases run with BF16 outputs";
  }
  if (GetParam().fp32_output) {
    performHkGroupedTest<fp16, fp32>(GetParam());
  } else {
    performHkGroupedTest<fp16, fp16>(GetParam());
  }
}

// multicast: the units of the launch are clusters; spread: the groups are seated one after the other
#define HK_GROUPED_PLAN(TILE_, SPLITS_, MULTICAST_, SPREAD_) \
  "tile=" TILE_ " splits=" #SPLITS_ " multicast=" #MULTICAST_ " spread=" #SPREAD_

// `first` groups of `first_dim` followed by `rest` groups of `rest_dim`
static std::vector<size_t> ragged_groups(size_t first, size_t first_dim, size_t rest, size_t rest_dim) {
  std::vector<size_t> dims(first, first_dim);
  dims.insert(dims.end(), rest, rest_dim);
  return dims;
}

static const char* const kGroupedReducedCus = "grouped GEMM on a reduced CU count";
static const char* const kGroupedTableFull  = "more groups than the grouped GEMM table holds";

INSTANTIATE_TEST_SUITE_P(
    OperatorTestHK, HkGroupedGEMMTestSuite,
    ::testing::Values(
        // forward (TN), dgrad (NN) and wgrad (NT) with ragged groups
        HkGroupedParams{"Forward", false, kTN, 256, 192, 0, {57, 160, 1, 291}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"ForwardBias", false, kTN, 256, 192, 0, {57, 160, 1, 291}, false, false, true,
                        HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Dgrad", false, kNN, 192, 256, 0, {57, 160, 1, 291}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"Wgrad", false, kNT, 192, 0, 256, {57, 160, 1, 291}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"WgradBiasGradAccumulate", false, kNT, 192, 0, 256, {57, 160, 1, 291}, false, true, true,
                        HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        // an empty group: nothing to write for TN, the output is kept for NT with accumulate
        HkGroupedParams{"ForwardEmptyGroup", false, kTN, 256, 192, 0, {57, 0, 160}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"WgradAccumulateFp32EmptyGroup", false, kNT, 192, 0, 256, {100, 0, 37}, true, true, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        // single-launch split-K
        HkGroupedParams{"ForwardSplitK", false, kTN, 128, 4096, 0, {128, 64}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 4, 0, 0)},
        HkGroupedParams{"WgradSplitK", false, kNT, 128, 0, 128, {4096, 2048}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 2, 0, 0)},
        // more groups than the 64 of the first grouped kernels, and the largest group table
        HkGroupedParams{"Forward65Groups", false, kTN, 128, 64, 0, std::vector<size_t>(65, 24), false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"Wgrad1024GroupsLarge", false, kNT, 64, 0, 64, std::vector<size_t>(1024, 16), false, false,
                        false, HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        // multicast clusters seated per group, the last group with a partial cluster
        HkGroupedParams{"ForwardMulticast", false, kTN, 256, 128, 0, ragged_groups(15, 256, 1, 100), false, false,
                        false, HK_GROUPED_PLAN("128x128", 1, 1, 0)},
        HkGroupedParams{"ForwardMulticast65GroupsLarge", false, kTN, 1024, 128, 0, std::vector<size_t>(65, 1024),
                        false, false, false, HK_GROUPED_PLAN("256x256", 1, 1, 0)},
        // wgrad with a few long groups: the groups are seated one after the other
        HkGroupedParams{"WgradSkewedGroupsLarge", false, kNT, 1024, 0, 1024, ragged_groups(4, 1024, 28, 64), false,
                        false, false, HK_GROUPED_PLAN("256x256", 1, 1, 1)},
        HkGroupedParams{"WgradSkewedAccumulateFp32Large", false, kNT, 1024, 0, 1024, ragged_groups(4, 1024, 28, 64),
                        true, true, false, HK_GROUPED_PLAN("256x256", 1, 0, 1)},
        // declined by HipKittens: one GEMM per group
        HkGroupedParams{"Forward1025GroupsLarge", false, kTN, 64, 64, 0, std::vector<size_t>(1025, 8), false, false,
                        false, nullptr, kGroupedTableFull},
        HkGroupedParams{"ForwardReducedCus", false, kTN, 256, 192, 0, {57, 160, 1, 291}, false, false, false,
                        nullptr, kGroupedReducedCus, 8},
        HkGroupedParams{"ForwardFp32", false, kTN, 256, 192, 0, {57, 160, 1, 291}, true, false, false, nullptr,
                        "grouped TN / NN: fp32 output and accumulate are NT only"},
        HkGroupedParams{"ForwardDisabled", false, kTN, 256, 192, 0, {57, 160, 1, 291}, false, false, false,
                        nullptr, nullptr, 0, true},
        // MXFP8: the groups are multiples of 4 rows, of 32 along K; the per-group GEMMs need multiples of 16
        HkGroupedParams{"Mxfp8Forward", true, kTN, 256, 256, 0, {64, 160, 4, 292}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"Mxfp8ForwardKTail", true, kTN, 256, 160, 0, {64, 160, 4, 292}, false, false, false,
                        HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Mxfp8Dgrad", true, kNN, 256, 256, 0, {64, 160, 4, 292}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"Mxfp8Wgrad", true, kNT, 256, 0, 256, {64, 160, 32, 288}, false, false, false,
                        HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Mxfp8WgradAccumulateFp32EmptyGroup", true, kNT, 256, 0, 256, {96, 0, 32}, true, true, false,
                        HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Mxfp8ForwardEmptyGroup", true, kTN, 256, 256, 0, {64, 0, 160}, false, false, false,
                        HK_GROUPED_PLAN("128x128", 1, 0, 0)},
        HkGroupedParams{"Mxfp8WgradSplitK", true, kNT, 128, 0, 128, {12288, 12288}, false, false, false,
                        HK_GROUPED_PLAN("256x128", 4, 0, 0)},
        HkGroupedParams{"Mxfp8Forward65Groups", true, kTN, 128, 64, 0, std::vector<size_t>(65, 24), false, false,
                        false, HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Mxfp8Wgrad1024GroupsLarge", true, kNT, 64, 0, 64, std::vector<size_t>(1024, 32), false,
                        false, false, HK_GROUPED_PLAN("256x256", 1, 0, 0)},
        HkGroupedParams{"Mxfp8ForwardMulticast65GroupsLarge", true, kTN, 512, 256, 0, std::vector<size_t>(65, 512),
                        false, false, false, HK_GROUPED_PLAN("256x256", 1, 1, 0)},
        HkGroupedParams{"Mxfp8WgradSkewedGroupsLarge", true, kNT, 1024, 0, 1024, ragged_groups(4, 1024, 28, 128),
                        false, false, false, HK_GROUPED_PLAN("256x256", 1, 1, 1)},
        HkGroupedParams{"Mxfp8Forward1025GroupsLarge", true, kTN, 64, 64, 0, std::vector<size_t>(1025, 16), false,
                        false, false, nullptr, kGroupedTableFull},
        HkGroupedParams{"Mxfp8ForwardReducedCus", true, kTN, 256, 256, 0, {64, 160, 16, 304}, false, false, false,
                        nullptr, kGroupedReducedCus, 8},
        HkGroupedParams{"Mxfp8ForwardDisabled", true, kTN, 256, 256, 0, {64, 160, 16, 304}, false, false, false,
                        nullptr, nullptr, 0, true}),
    [](const testing::TestParamInfo<HkGroupedParams>& info) { return std::string(info.param.name); });

#endif  // __HIP_PLATFORM_AMD__
