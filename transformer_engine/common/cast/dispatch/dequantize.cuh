/*************************************************************************
 * This file was modified for portability to AMDGPU
 * Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file dequantize.cuh
 *  \brief Dequantize dispatcher.
 */

#ifndef TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_
#define TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_

#include <transformer_engine/transformer_engine.h>

#include "../../common.h"
#include "../fp8/dequantize_fp8.cuh"
#ifndef __HIP_PLATFORM_AMD__
// Grouped FP8 block-scaling dequantize pulls in the block-scaling quantize
// header, which uses Hopper TMA (CUtensorMap), CUDA-only.
#include "../fp8_blockwise/group_dequantize_fp8_blockwise.cuh"
#endif
#include "../mxfp8/dequantize_mxfp8.cuh"
#include "../mxfp8/group_dequantize_mxfp8.cuh"
#include "../nvfp4/dequantize_nvfp4.cuh"
#ifdef __HIP_PLATFORM_AMD__
#include "../../util/cuda_runtime.h"
#include "../../util/system.h"
#include "../fp8/rocm_quantize_fp8_tdm.cuh"
#endif  // #ifdef __HIP_PLATFORM_AMD__

#ifdef NVTE_WITH_CUTEDSL
#include "../mxfp8/dequantize_mxfp8_cutedsl.cuh"
#endif

namespace transformer_engine {
namespace dispatch {

inline void dequantize_helper(const Tensor &input, Tensor *output, cudaStream_t stream) {
  CheckInputTensor(input, "cast_input");
  CheckOutputTensor(*output, "cast_output");

  if (input.numel() == 0) {
    return;
  }

  switch (input.scaling_mode) {
    case NVTE_DELAYED_TENSOR_SCALING: {
      NVTE_CHECK(is_fp8_dtype(input.dtype()), "Input must have FP8 type.");
      NVTE_CHECK(!is_fp8_dtype(output->dtype()), "Output must be in higher precision.");
      NVTE_CHECK(output->shape() == input.shape(), "Input and output shapes need to match.");
#ifdef __HIP_PLATFORM_AMD__
      if (fp8::dequantize_tdm(input, output, stream)) {
        break;
      }
#endif  // #ifdef __HIP_PLATFORM_AMD__
      fp8::dequantize(input, output, stream);
      break;
    }
    case NVTE_MXFP8_1D_SCALING: {
#ifndef __HIP_PLATFORM_AMD__
      if (is_supported_by_CC_100()) {
<<<<<<< HEAD
#endif  //#ifndef __HIP_PLATFORM_AMD__
        mxfp8::dequantize(input, output, stream);
#ifndef __HIP_PLATFORM_AMD__
=======
        bool dequantized_with_cutedsl = false;
#ifdef NVTE_WITH_CUTEDSL
        dequantized_with_cutedsl = cutedsl_backend::mxfp8_dequantize_cutedsl(input, output, stream);
#endif
        if (!dequantized_with_cutedsl) {
          mxfp8::dequantize(input, output, stream);
        }
>>>>>>> ef7f51595
      } else {
        NVTE_ERROR("MXFP8 Dequantization is NOT supported by architectures < 10.0");
      }
#endif  //#ifndef __HIP_PLATFORM_AMD__
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      nvfp4::dequantize(input, output, stream);
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(input.scaling_mode) + ".");
  }
}

inline void group_dequantize_helper(const GroupedTensor &input, GroupedTensor *output,
                                    cudaStream_t stream) {
  CheckInputGroupedTensor(input, "group_dequantize_input");
  CheckOutputGroupedTensor(*output, "group_dequantize_output");

  switch (input.scaling_mode) {
    case NVTE_MXFP8_1D_SCALING: {
#ifndef __HIP_PLATFORM_AMD__
      if (is_supported_by_CC_100()) {
#endif  //#ifndef __HIP_PLATFORM_AMD__
        mxfp8::group_dequantize(&input, output, stream);
#ifndef __HIP_PLATFORM_AMD__
      } else {
        NVTE_ERROR("MXFP8 Grouped Dequantization is NOT supported by architectures < 10.0");
      }
#endif  //#ifndef __HIP_PLATFORM_AMD__
      break;
    }
    case NVTE_BLOCK_SCALING_1D:
    case NVTE_BLOCK_SCALING_2D: {
#ifndef __HIP_PLATFORM_AMD__
      fp8_blockwise::group_dequantize(&input, output, stream);
#else
      NVTE_ERROR("Grouped FP8 block-scaling dequantization is not supported on ROCm.");
#endif
      break;
    }
    default:
      NVTE_ERROR("Grouped dequantize not implemented for scaling mode: " +
                 to_string(input.scaling_mode) + ".");
  }
}

}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_
