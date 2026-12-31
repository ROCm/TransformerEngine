/*************************************************************************
 * This file was modified for portability to AMDGPU
 * Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <transformer_engine/transpose.h>
#include "../test_common.h"

using namespace transformer_engine;

namespace {

template <typename Type>
void compute_ref(const Type *data,  Type *output,
                 const size_t N, const size_t H) {
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < H; ++j) {
      output[j * N + i] = data[i * H + j];
    }
  }
}

template <typename Type>
void performTest(const std::vector<size_t> &shape) {
  using namespace test;

  DType dtype = TypeInfo<Type>::dtype;
  // The transpose of (D1, ..., Dn) is (Dn, D1, ..., Dn-1), that of its flattening to 2-D
  const size_t H = shape.back();
  const size_t N = product(shape) / H;
  std::vector<size_t> output_shape = {H};
  output_shape.insert(output_shape.end(), shape.begin(), shape.end() - 1);

  Tensor input("input", shape, dtype);
  Tensor output("output", output_shape, dtype);

  std::unique_ptr<Type[]> ref_output = std::make_unique<Type[]>(N * H);

  fillUniform(&input);

  nvte_transpose(input.data(), output.data(), 0);

  compute_ref<Type>(input.rowwise_cpu_dptr<Type>(), ref_output.get(), N, H);

  (void)cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
  auto [atol, rtol] = getTolerances(dtype);
  compareResults("output", output, ref_output.get(), true, atol, rtol);
}

std::vector<std::pair<size_t, size_t>> test_cases = {{2048, 12288},
                                                     {768, 1024},
                                                     {256, 65536},
                                                     {65536, 128},
                                                     {256, 256},
                                                     {120, 2080},
                                                     {8, 8},
                                                     {1223, 1583}, // Primes 200, 250
                                                     {1, 541},     // Prime 100
#ifdef __HIP_PLATFORM_AMD__
                                                     // Multiples of 16 with partial 128-row and 128-byte chunks (gfx1250 TDM)
                                                     {144, 400},
                                                     {4112, 48},
#endif  // #ifdef __HIP_PLATFORM_AMD__
                                                     {1987, 1}};   // Prime 300
}  // namespace

class TTestSuite : public ::testing::TestWithParam<std::tuple<transformer_engine::DType,
                                                              std::pair<size_t, size_t>>> {};

TEST_P(TTestSuite, TestTranspose) {
  using namespace transformer_engine;
  using namespace test;

  const DType type = std::get<0>(GetParam());
  const auto size = std::get<1>(GetParam());

  TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(type, T,
    performTest<T>({size.first, size.second});
  );
}



INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  TTestSuite,
  ::testing::Combine(
      ::testing::ValuesIn(test::all_fp_types),
      ::testing::ValuesIn(test_cases)),
  [](const testing::TestParamInfo<TTestSuite::ParamType>& info) {
    std::string name = test::typeName(std::get<0>(info.param)) + "X" +
                       std::to_string(std::get<1>(info.param).first) + "X" +
                       std::to_string(std::get<1>(info.param).second);
    return name;
  });

#ifdef __HIP_PLATFORM_AMD__
// N-D tensors, which the gfx1250 TDM transpose takes for flattened rows in multiples of 16
class TTestSuiteND : public ::testing::TestWithParam<std::tuple<transformer_engine::DType,
                                                                std::vector<size_t>>> {};

TEST_P(TTestSuiteND, TestTranspose) {
  using namespace transformer_engine;
  using namespace test;

  const DType type = std::get<0>(GetParam());
  const auto &shape = std::get<1>(GetParam());

  TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(type, T,
    performTest<T>(shape);
  );
}

INSTANTIATE_TEST_SUITE_P(
  OperatorTest,
  TTestSuiteND,
  ::testing::Combine(
      ::testing::ValuesIn(test::all_fp_types),
      ::testing::Values(std::vector<size_t>{16, 16, 1024},
                        std::vector<size_t>{4, 36, 400},  // partial TDM chunks, as 144x400
                        std::vector<size_t>{2, 3, 8, 48},
                        std::vector<size_t>{3, 5, 7})),   // not TDM
  [](const testing::TestParamInfo<TTestSuiteND::ParamType>& info) {
    std::string name = test::typeName(std::get<0>(info.param));
    for (const size_t dim : std::get<1>(info.param)) {
      name += "X" + std::to_string(dim);
    }
    return name;
  });
#endif  // #ifdef __HIP_PLATFORM_AMD__
