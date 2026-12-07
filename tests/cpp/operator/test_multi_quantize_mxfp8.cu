/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include <algorithm>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <transformer_engine/cast.h>
#ifdef __HIP_PLATFORM_AMD__
#include <transformer_engine/swizzle.h>
#endif
#include <transformer_engine/transformer_engine.h>
#include "../test_common.h"

using namespace transformer_engine;
using namespace test;

namespace {

template <typename IType, typename OType>
void performTest(const std::vector<std::pair<size_t, size_t>> &tensor_dims,
                 bool rowwise, bool colwise) {
  const DType itype = TypeInfo<IType>::dtype;
  const DType otype = TypeInfo<OType>::dtype;
  const size_t num_tensors = tensor_dims.size();

  std::vector<Tensor> inputs, outputs_multi, outputs_ref;

  for (size_t i = 0; i < num_tensors; i++) {
    auto [rows, cols] = tensor_dims[i];
    inputs.emplace_back("input_" + std::to_string(i),
                        std::vector<size_t>{rows, cols}, itype);
    outputs_multi.emplace_back("output_multi_" + std::to_string(i),
                               std::vector<size_t>{rows, cols}, otype,
                               rowwise, colwise, NVTE_MXFP8_1D_SCALING);
    outputs_ref.emplace_back("output_ref_" + std::to_string(i),
                             std::vector<size_t>{rows, cols}, otype,
                             rowwise, colwise, NVTE_MXFP8_1D_SCALING);
    fillUniform(&inputs.back());
  }

  std::vector<NVTETensor> nvte_inputs, nvte_outputs_multi;
  for (auto &t : inputs) {
    nvte_inputs.push_back(t.data());
  }
  for (auto &t : outputs_multi) {
    nvte_outputs_multi.push_back(t.data());
  }

  nvte_multi_tensor_quantize(nvte_inputs.data(), nvte_outputs_multi.data(),
                             nullptr, num_tensors, 0);

  for (size_t i = 0; i < num_tensors; i++) {
    if (tensor_dims[i].first > 0 && tensor_dims[i].second > 0)
      nvte_quantize(inputs[i].data(), outputs_ref[i].data(), 0);
  }
  cudaDeviceSynchronize();

  for (size_t i = 0; i < num_tensors; i++) {
    auto [rows, cols] = tensor_dims[i];
    if (rows == 0 || cols == 0) continue;
    outputs_multi[i].to_cpu();
    outputs_ref[i].to_cpu();
    if (rowwise) {
      auto *multi_data = outputs_multi[i].rowwise_cpu_dptr<OType>();
      auto *ref_data   = outputs_ref[i].rowwise_cpu_dptr<OType>();
      for (size_t j = 0; j < rows * cols; j++) {
        ASSERT_EQ(static_cast<uint8_t>(multi_data[j]),
                  static_cast<uint8_t>(ref_data[j]))
            << "Mismatch at tensor " << i << " element " << j;
      }
      auto *multi_scales = outputs_multi[i].rowwise_cpu_scale_inv_ptr<uint8_t>();
      auto *ref_scales   = outputs_ref[i].rowwise_cpu_scale_inv_ptr<uint8_t>();
      const size_t stride = outputs_ref[i].rowwise_scale_inv_shape().data[1];
      for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < (cols + 31) / 32; c++) {
          ASSERT_EQ(multi_scales[r * stride + c], ref_scales[r * stride + c])
              << "Scale mismatch at tensor " << i << " row " << r << " scale " << c;
        }
      }
    }
    if (colwise) {
      auto *multi_data = outputs_multi[i].columnwise_cpu_dptr<OType>();
      auto *ref_data   = outputs_ref[i].columnwise_cpu_dptr<OType>();
      for (size_t j = 0; j < rows * cols; j++) {
        ASSERT_EQ(static_cast<uint8_t>(multi_data[j]),
                  static_cast<uint8_t>(ref_data[j]))
            << "Colwise mismatch at tensor " << i << " element " << j;
      }
      auto *multi_scales = outputs_multi[i].columnwise_cpu_scale_inv_ptr<uint8_t>();
      auto *ref_scales   = outputs_ref[i].columnwise_cpu_scale_inv_ptr<uint8_t>();
      const size_t stride = outputs_ref[i].columnwise_scale_inv_shape().data[1];
      for (size_t r = 0; r < (rows + 31) / 32; r++) {
        for (size_t c = 0; c < cols; c++) {
          ASSERT_EQ(multi_scales[r * stride + c], ref_scales[r * stride + c])
              << "Colwise scale mismatch at tensor " << i << " row " << r << " col " << c;
        }
      }
    }
  }
}

std::vector<std::pair<size_t, size_t>> getTestDims(int config) {
  switch (config) {
    case 0:
      return {{128, 128},
              {256, 256},
              {128, 512},
              {512, 128}};
    case 1:
      return {{128, 4096},
              {128, 4096},
              {384, 4096},
              {256, 4096},
              {256, 4096}};
    case 2:
      return {{0, 128},
              {128, 256},
              {256, 128}};
    // Scale strides gfx1250 pads to a multiple of 4: rowwise, and in case 4 colwise too
    case 3:
      return {{96, 160},
              {64, 96},
              {160, 224}};
    case 4:
      return {{64, 98},
              {32, 50}};
    default:
      return {};
  }
}

enum ScalingMode {
  Rowwise = 0,
  Colwise = 1,
  Both = 2
};

class MultiQuantizeMXFP8TestSuite
    : public ::testing::TestWithParam<
          std::tuple<transformer_engine::DType, transformer_engine::DType, int, ScalingMode>> {};

TEST_P(MultiQuantizeMXFP8TestSuite, Test) {
  auto [itype, otype, config, mode] = GetParam();
  auto dims = getTestDims(config);
  bool rowwise = (mode == Rowwise || mode == Both);
  bool colwise = (mode == Colwise || mode == Both);

  TRANSFORMER_ENGINE_TYPE_SWITCH_FP16_FP32_ONLY(itype, IType,
    TRANSFORMER_ENGINE_TYPE_SWITCH_FP8_ONLY(otype, OType,
      performTest<IType, OType>(dims, rowwise, colwise);
    )
  )
}

static const char *scalingModeName(ScalingMode mode) {
  switch (mode) {
    case Rowwise: return "rowwise";
    case Colwise: return "colwise";
    case Both:    return "both";
    default:      return "unknown";
  }
}

INSTANTIATE_TEST_SUITE_P(
    OperatorTest, MultiQuantizeMXFP8TestSuite,
    ::testing::Combine(
        ::testing::Values(DType::kBFloat16, DType::kFloat16, DType::kFloat32),
        ::testing::Values(DType::kFloat8E4M3, DType::kFloat8E5M2),
        ::testing::Values(0, 1, 2, 3, 4),
        ::testing::Values(Rowwise, Colwise, Both)),
    [](const testing::TestParamInfo<MultiQuantizeMXFP8TestSuite::ParamType> &info) {
      return test::typeName(std::get<0>(info.param)) + "_" +
             test::typeName(std::get<1>(info.param)) + "_config" +
             std::to_string(std::get<2>(info.param)) + "_" +
             scalingModeName(std::get<3>(info.param));
    });

}  // namespace

#ifdef __HIP_PLATFORM_AMD__
// Multi-tensor quantize into GEMM-swizzled scales, padded scale tensors included, gives the scales
// of single-tensor quantizes swizzled by nvte_swizzle_scaling_factors.
TEST(OperatorTest_MultiQuantizeMXFP8_Swizzled, MatchesSwizzledCompactCast) {
  if (getDeviceComputeCapability() != 125) {
    GTEST_SKIP();
  }

  // 98 rows pad the rowwise scales to 100 rows. 416 columns give 13 rowwise scale columns, padded
  // to 16, and 160 rows give 5 colwise scale rows, padded to 8.
  const std::vector<std::pair<size_t, size_t>> dims = {{98, 256}, {160, 416}, {128, 512}};
  auto expect_same_bytes = [](const uint8_t *test, const uint8_t *expected, const size_t n,
                              const char *what) {
    const size_t i = std::mismatch(test, test + n, expected).first - test;
    EXPECT_EQ(i, n) << what << " mismatch at offset " << i << ": " << static_cast<int>(test[i])
                    << " vs " << static_cast<int>(expected[i]);
  };
  for (const bool rowwise : {true, false}) {
    SCOPED_TRACE(rowwise ? "rowwise" : "colwise");
    std::vector<Tensor> inputs, compact, swizzled, ref;
    for (size_t i = 0; i < dims.size(); i++) {
      const std::vector<size_t> shape = {dims[i].first, dims[i].second};
      const std::string suffix = "_" + std::to_string(i);
      inputs.emplace_back("input" + suffix, shape, DType::kBFloat16);
      fillUniform(&inputs.back());
      compact.emplace_back("compact" + suffix, shape, DType::kFloat8E4M3, rowwise, !rowwise,
                           NVTE_MXFP8_1D_SCALING);
      swizzled.emplace_back("swizzled" + suffix, shape, DType::kFloat8E4M3, rowwise, !rowwise,
                            NVTE_MXFP8_1D_SCALING);
      swizzled.back().set_with_gemm_swizzled_scales(true);
      ref.emplace_back("ref" + suffix, shape, DType::kFloat8E4M3, rowwise, !rowwise,
                       NVTE_MXFP8_1D_SCALING);
      ref.back().set_with_gemm_swizzled_scales(true);
    }
    std::vector<NVTETensor> nvte_inputs, nvte_swizzled;
    for (size_t i = 0; i < dims.size(); i++) {
      nvte_inputs.push_back(inputs[i].data());
      nvte_swizzled.push_back(swizzled[i].data());
    }
    nvte_multi_tensor_quantize(nvte_inputs.data(), nvte_swizzled.data(), nullptr, dims.size(), 0);
    for (size_t i = 0; i < dims.size(); i++) {
      nvte_quantize(inputs[i].data(), compact[i].data(), 0);
      nvte_swizzle_scaling_factors(compact[i].data(), ref[i].data(), 0);
    }
    cudaDeviceSynchronize();
    auto err = cudaGetLastError();
    ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);

    for (size_t i = 0; i < dims.size(); i++) {
      SCOPED_TRACE("tensor " + std::to_string(i));
      compact[i].to_cpu();
      swizzled[i].to_cpu();
      const size_t elts = dims[i].first * dims[i].second;
      if (rowwise) {
        expect_same_bytes(
            reinterpret_cast<const uint8_t *>(swizzled[i].rowwise_cpu_dptr<fp8e4m3>()),
            reinterpret_cast<const uint8_t *>(compact[i].rowwise_cpu_dptr<fp8e4m3>()), elts,
            "rowwise data");
        expect_same_bytes(swizzled[i].rowwise_cpu_scale_inv_ptr<fp8e8m0>(),
                          ref[i].rowwise_cpu_scale_inv_ptr<fp8e8m0>(),
                          product(swizzled[i].rowwise_scale_inv_shape()), "rowwise scales");
      } else {
        expect_same_bytes(
            reinterpret_cast<const uint8_t *>(swizzled[i].columnwise_cpu_dptr<fp8e4m3>()),
            reinterpret_cast<const uint8_t *>(compact[i].columnwise_cpu_dptr<fp8e4m3>()), elts,
            "colwise data");
        expect_same_bytes(swizzled[i].columnwise_cpu_scale_inv_ptr<fp8e8m0>(),
                          ref[i].columnwise_cpu_scale_inv_ptr<fp8e8m0>(),
                          product(swizzled[i].columnwise_scale_inv_shape()), "colwise scales");
      }
    }
  }
}
#endif  // #ifdef __HIP_PLATFORM_AMD__
