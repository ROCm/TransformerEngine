# This file was modified for portability to AMDGPU
# Copyright (c) 2022-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

add_executable(test_operator
               test_cast.cu
               test_cast_current_scaling.cu
               test_cast_current_scaling_grouped.cu #CUDA-only test
               test_cast_dbias.cu
               test_cast_dbias_dgelu.cu
               test_cast_gated_swiglu.cu
               test_cast_mxfp8_gated_swiglu.cu
               test_qdq.cu
               test_cast_mxfp8.cu
               test_cast_mxfp8_grouped.cu
               test_cast_mxfp8_grouped_scaled_swiglu.cu
               test_cast_nvfp4_transpose.cu
<<<<<<< HEAD
               test_row_scaled_nvfp4_grouped_amax.cu #CUDA-only test
=======
               test_row_scaled_nvfp4_grouped_amax.cu
               test_row_scaled_nvfp4_grouped_cast.cu
>>>>>>> ef7f51595
               test_cast_float8blockwise.cu
               test_cast_float8blockwise_grouped.cu #CUDA-only test
               test_dequantize_mxfp8.cu
               test_dequantize_mxfp8_grouped.cu
<<<<<<< HEAD
               test_fused_group_requantize_mxfp8.cu
               test_dequantize_float8blockwise_grouped.cu #CUDA-only test
=======
               test_requantize_mxfp8_grouped.cu
               test_dequantize_float8blockwise_grouped.cu
>>>>>>> ef7f51595
               test_dequantize_nvfp4.cu
               test_transpose.cu
               test_cast_transpose.cu
               test_cast_transpose_current_scaling.cu
               test_cast_transpose_dbias.cu
               test_cast_transpose_dbias_dgelu.cu
               test_cast_transpose_dgeglu.cu
               test_act.cu
               test_scaled_activation.cu
               test_normalization.cu
               test_normalization_mxfp8.cu
               test_fused_moe_aux_loss.cpp
               test_memset.cu
               test_splits_to_offsets.cu
               test_multi_cast_transpose.cu
               test_multi_padding.cu
               test_multi_unpadding.cu
               test_softmax.cu
               test_causal_softmax.cu
               test_swizzle.cu
               test_multi_swizzle.cu
               test_swizzle_block_scaling.cu
               test_swap_first_dims.cu
<<<<<<< HEAD
               test_grouped_gemm.cu #CUDA-only test
=======
               test_gemm.cu
               test_grouped_gemm.cu
>>>>>>> ef7f51595
               ../test_common.cu)

if(USE_ROCM)
  get_target_property(test_cuda_sources test_operator SOURCES)
  # Remove CUDA-only tests and add ROCm specific ones
  list(REMOVE_ITEM test_cuda_sources
              test_grouped_gemm.cu
              test_row_scaled_nvfp4_grouped_amax.cu
              test_cast_current_scaling_grouped.cu
              test_cast_float8blockwise_grouped.cu
              test_dequantize_float8blockwise_grouped.cu)
  list(APPEND test_cuda_sources
              test_multi_tensor_transpose_bhsd.cu
              test_dequantize_nvfp4.cu
              test_cublaslt_gemm.cu
              test_ck_grouped_gemm.cu
              test_ck_grouped_mxfp8.cu
              test_cast_mxfp4_transpose.cu
              test_multi_quantize_mxfp8.cu)

  TE_GetHipifiedSources("${test_cuda_sources}" ${CMAKE_CURRENT_SOURCE_DIR} test_hip_sources)
  TE_AddHipifyDeps("${test_cuda_sources}" ${CMAKE_CURRENT_SOURCE_DIR})
  message("${message_line}")
  message(STATUS "test_operator hipified sources: ${test_hip_sources}")
  set_target_properties(test_operator PROPERTIES SOURCES "${test_hip_sources}")
  TE_GetHipifiedSources("test_ck_grouped_mxfp8.cu" ${CMAKE_CURRENT_SOURCE_DIR} ck_mxfp8_hip_source)
  # -Wno-unknown-warning-option suppresses warning about -Wlifetime-safety-lifetimebound-violation
  # pragma in CK headers which is not supported by the compiler used to build TE.
  set_source_files_properties(${ck_mxfp8_hip_source} PROPERTIES
      INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/composable_kernel/include"
      COMPILE_OPTIONS "-Wno-unknown-warning-option")

endif()

# Find required packages
find_package(OpenMP REQUIRED)
if(USE_CUDA)
  list(APPEND test_operator_LINKER_LIBS CUDA::cudart GTest::gtest_main ${TE_LIB} CUDA::nvrtc CUDNN::cudnn)
  target_link_libraries(test_operator PUBLIC ${test_operator_LINKER_LIBS} OpenMP::OpenMP_CXX)
else()
  target_link_libraries(test_operator PUBLIC GTest::gtest_main ${TE_LIB} OpenMP::OpenMP_CXX ${TE_ROCM_TEST_LIBS})
endif()
target_compile_options(test_operator PRIVATE -O2 -fopenmp)

if(USE_ROCM)
# ci/core.sh splits ctest runs by GTest suite name (-R/-E GEMMTestSuite) with a per-test timeout
include(GoogleTest)
gtest_discover_tests(test_operator DISCOVERY_TIMEOUT 600)
else()
# Keep all operator tests in one process so CUDA initialization and, when enabled,
# the embedded Python interpreter and CuTeDSL kernel cache are initialized only once.
# TODO(kainingz): This will only use 1 CPU and 1 GPU. Make it able to utilize all CPUs and GPUs later
<<<<<<< HEAD
add_test(NAME test_operator COMMAND test_operator)
=======
# For debugging, configure with NVTE_TEST_DEBUG_CPP_UT_IN_PARALLEL=1 to register each GoogleTest case as
# its own ctest test, so failures are reported per case and can be selected with `ctest -R`.
if("$ENV{NVTE_TEST_DEBUG_CPP_UT_IN_PARALLEL}" STREQUAL "1")
  include(GoogleTest)
  gtest_discover_tests(test_operator DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)
else()
  add_test(NAME test_operator COMMAND test_operator)
>>>>>>> ef7f51595
endif()
