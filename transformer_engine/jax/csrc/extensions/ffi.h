/*************************************************************************
 * This file was modified for portability to AMDGPU
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/transformer_engine.h>
#include <xla/ffi/api/ffi.h>

#include <numeric>
#include <string>

#include "common/util/logging.h"

#ifdef USE_ROCM
namespace transformer_engine {
namespace jax {
namespace detail {

// Tag type selecting the CtxDecoding specialization below. Carries no state; `T` is the stream
// type the handler receives, exactly as with xla::ffi::PlatformStream<T>.
template <typename T>
struct PlatformStreamWithStaleErrorReset {};

}  // namespace detail
}  // namespace jax
}  // namespace transformer_engine

namespace xla {
namespace ffi {

// Clears the thread-local last-error slot before each handler body runs.
//
// Why this exists
// ---------------
// hipGetLastError() returns the last non-success status from *any* HIP call on the calling
// thread. Successful calls do not clear it; only a read does. So TE's error checks -- both
// ffi_with_cuda_error_check() at handler exit and the NVTE_CHECK_CUDA sites the handler reaches
// in the common library -- only report this handler's own work if the slot was empty on entry.
//
// It frequently is not. XLA sizes its device memory pool by letting hipMalloc fail and retrying
// 10% smaller until one succeeds; it handles those failures by return value and never drains the
// slot. hipErrorOutOfMemory then sits there until the next TE handler reads it and reports it as
// its own failure, which is the JAX CI flake that kills one random test per process (reading
// clears the slot, so only the first handler after the probe is affected).
//
// CtxDecoding runs once per handler invocation, before the handler body, for every handler that
// binds .Ctx<FFI_Stream_Type>(). Hooking it here covers the whole TE-JAX surface -- current and
// future handlers alike -- from one place, instead of an explicit drain at every handler entry.
//
// CUDA does not need this: XLA allocates through the driver API (cuMemAlloc), which has no
// last-error slot, while TE reads the runtime API slot. Two independent channels. HIP
// deliberately unifies driver and runtime into one API with one error channel, so the hipified
// XLA executor dirties the exact slot TE reads.
//
// When this can be removed
// ------------------------
// Delete this specialization and point FFI_Stream_Type back at xla::ffi::PlatformStream<T> once
// ROCm's XLA fork stops leaving handled failures in the slot -- concretely, when
// RocmExecutor::Allocate (xla/stream_executor/rocm/rocm_executor.cc) clears the last error after
// a hipMalloc it has already reported through its return value. Any other XLA-side fix that
// guarantees the slot is clean on entry to an FFI handler has the same effect.
//
// Caveat for future handlers: a handler that reaches an error check without binding
// .Ctx<FFI_Stream_Type>() is not covered and needs `(void)cudaGetLastError();` at its entry. As
// of this writing every such handler in the ROCm build binds the stream; the three that do not
// (CublasHandleInitFFI, CudnnHandleInitFFI, GemmInitV2FFI) are inside #ifndef USE_ROCM.
template <typename T>
struct CtxDecoding<transformer_engine::jax::detail::PlatformStreamWithStaleErrorReset<T>> {
  using Type = T;

  static std::optional<Type> Decode(const XLA_FFI_Api* api, XLA_FFI_InvokeContext* ctx,
                                    DiagnosticEngine& diagnostic) {
    (void)cudaGetLastError();
    return CtxDecoding<PlatformStream<T>>::Decode(api, ctx, diagnostic);
  }
};

}  // namespace ffi
}  // namespace xla
#endif  // USE_ROCM

namespace transformer_engine {
namespace jax {

using Buffer_Type = xla::ffi::AnyBuffer;
using Result_Type = xla::ffi::Result<xla::ffi::AnyBuffer>;
using Variadic_Buffer_Type = xla::ffi::RemainingArgs;
using Variadic_Result_Type = xla::ffi::RemainingRets;
using Error_Type = xla::ffi::Error;
template <typename T>
using Span_Type = xla::ffi::Span<const T>;
using FFI = xla::ffi::Ffi;
#ifdef USE_ROCM
// Drains stale last-error state before each handler body; see the CtxDecoding specialization
// above. Handlers are unaffected: they still receive a plain cudaStream_t.
using FFI_Stream_Type = detail::PlatformStreamWithStaleErrorReset<cudaStream_t>;
#else
using FFI_Stream_Type = xla::ffi::PlatformStream<cudaStream_t>;
#endif
using Dictionary = xla::ffi::Dictionary;

constexpr auto FFI_Prepare = xla::ffi::ExecutionStage::kPrepare;
constexpr auto FFI_Initialize = xla::ffi::ExecutionStage::kInitialize;
constexpr auto FFI_CudaGraph_Traits = {xla::ffi::Traits::kCmdBufferCompatible};

DType convert_ffi_datatype_to_te_dtype(const xla::ffi::DataType& type);

Error_Type ffi_with_cuda_error_check();

// Wraps a caught std::exception as an Error_Type, prefixed with `context`.
Error_Type ffi_internal_error(const std::string& context, const std::exception& e);

// source_location is not available in C++17, so we implement it ourselves
#if defined(__GNUC__) || defined(__clang__)
#define CURRENT_FILE __builtin_FILE()
#define CURRENT_LINE __builtin_LINE()
#define CURRENT_FUNCTION __builtin_FUNCTION()
#else
#define CURRENT_FILE __FILE__
#define CURRENT_LINE __LINE__
#define CURRENT_FUNCTION __func__
#endif

class source_location {
 public:
  static source_location current(const char* file = CURRENT_FILE, int line = CURRENT_LINE,
                                 const char* function = CURRENT_FUNCTION) {
    return source_location(file, line, function);
  }

  constexpr const char* file_name() const { return file_; }
  constexpr int line() const { return line_; }
  constexpr const char* function_name() const { return function_; }

 private:
  constexpr source_location(const char* file, int line, const char* function)
      : file_(file), line_(line), function_(function) {}

  const char* file_;
  int line_;
  const char* function_;
};

template <typename T>
T get_attr_value(Dictionary& attrs, std::string attr_name,
                 const source_location& loc = source_location::current()) {
  auto attr = attrs.get<T>(attr_name);
  if (attr.has_error()) {
    NVTE_ERROR("Failure in getting attribute value of '", attr_name, "'\n",
               "Called from: ", loc.file_name(), ":", loc.line(), "\n",
               "In function: ", loc.function_name(), "\n",
               "Please ensure the attribute name and datatype match between C++ and Python APIs.");
  }
  return attr.value();
}

template <typename T>
T get_attr_value_or_default(Dictionary& attrs, std::string attr_name, T default_value,
                            const source_location& loc = source_location::current()) {
  auto attr = attrs.get<T>(attr_name);
  if (attr.has_error()) {
    NVTE_WARN("Failure in getting attribute value of '", attr_name, "'\n",
              "Called from: ", loc.file_name(), ":", loc.line(), "\n",
              "In function: ", loc.function_name(), "\n",
              "Please ensure the attribute name and datatype match between C++ and Python APIs. "
              "Currently falling back to a default value.");
    return default_value;
  }
  return attr.value();
}

inline size_t product(const xla::ffi::Span<const int64_t>& data, size_t start_idx = 0,
                      size_t end_idx = 0) {
  end_idx = (end_idx == 0) ? data.size() : end_idx;
  return std::accumulate(data.begin() + start_idx, data.begin() + end_idx, size_t(1),
                         std::multiplies<size_t>());
}

inline static size_t te_dtype_bytes(const DType& type) {
  switch (type) {
    case DType::kByte:
      return 1;
    case DType::kInt32:
      return 4;
    case DType::kInt64:
      return 8;
    case DType::kFloat32:
      return 4;
    case DType::kFloat16:
      return 2;
    case DType::kBFloat16:
      return 2;
    case DType::kFloat8E5M2:
      return 1;
    case DType::kFloat8E4M3:
      return 1;
    case DType::kFloat8E8M0:
      return 1;
    case DType::kFloat4E2M1:
      return 1;
    default:
      NVTE_ERROR("Unsupported DType: ", static_cast<int>(type));
  }
}

template <typename... Args>
Error_Type wrapInStreamCapture(std::function<Error_Type(cudaStream_t, Args...)> func,
                               cudaStream_t stream, Args... args) {
  cudaGraph_t graph{};
  NVTE_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));

  Error_Type error = func(stream, std::forward<Args>(args)...);

  NVTE_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  NVTE_CHECK_CUDA(cudaGraphDestroy(graph));

  return error;
}

}  // namespace jax
}  // namespace transformer_engine
