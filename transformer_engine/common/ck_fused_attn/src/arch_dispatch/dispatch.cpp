/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

#include <stdexcept>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
// No AITER header needed here; dispatch.hpp gets the forward-declared argument
// types from QoLA and the generated fill function lives in the build dir's
// arch_dispatch_fill.cpp.
#include "dispatch.hpp"

namespace ck_fused_attn {

namespace {

void check_hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("ck_fused_attn: ") + what + " failed: " +
                             hipGetErrorString(err));
  }
}

int device_count() {
  static const int count = [] {
    int n = 0;
    check_hip(hipGetDeviceCount(&n), "hipGetDeviceCount");
    return n;
  }();
  return count;
}

int current_device() {
  int device_id = 0;
  check_hip(hipGetDevice(&device_id), "hipGetDevice");
  return device_id;
}

ArchDispatch make_arch_dispatch(int device_id) {
  hipDeviceProp_t prop;
  check_hip(hipGetDeviceProperties(&prop, device_id), "hipGetDeviceProperties");

  ArchDispatch d;
  // gcnArchName up to the first ':' -- HIP reports target-ID features such as
  // "gfx942:sramecc+:xnack-", but the generated fill functions match the bare
  // CMAKE_HIP_ARCHITECTURES strings (same truncation as AITER's own get_gpu_arch()).
  const std::string full_name = prop.gcnArchName;
  d.arch_name = full_name.substr(0, full_name.find(':'));
  // Same encoding as TE's cuda::sm_arch().
  d.sm_arch = 10 * prop.major + prop.minor;

  // Each per-family .so only carries code objects for its own arch family, so an arch neither
  // fill function knows cannot be served. NOT an error here: every visible device is resolved
  // eagerly on the first call, and a node routinely shows devices TE will never run attention on;
  d.supported = arch_dispatch_fill(d.arch_name, d);
  return d;
}

// Resolve every visible device once.
std::vector<ArchDispatch> build_cache() {
  const int n = device_count();
  if (n == 0) {
    throw std::runtime_error(
        "ck_fused_attn: no HIP devices visible (hipGetDeviceCount returned 0).");
  }
  std::vector<ArchDispatch> cache;
  cache.reserve(n);
  for (int device_id = 0; device_id < n; ++device_id) {
    cache.push_back(make_arch_dispatch(device_id));
  }
  return cache;
}

}  // namespace

const ArchDispatch& arch_dispatch(int device_id) {
  static const std::vector<ArchDispatch> cache = build_cache();
  if (device_id < 0) {
    device_id = current_device();
  }
  if (device_id < 0 || device_id >= static_cast<int>(cache.size())) {
    throw std::runtime_error("ck_fused_attn: invalid HIP device ID " + std::to_string(device_id) +
                             " (" + std::to_string(cache.size()) + " device(s) visible).");
  }
  const ArchDispatch& d = cache[device_id];
  if (!d.supported) {
    throw std::runtime_error("ck_fused_attn: GPU " + std::to_string(device_id) + " arch '" +
                             d.arch_name + "' was not compiled into this TE build.");
  }
  return d;
}

}  // namespace ck_fused_attn
