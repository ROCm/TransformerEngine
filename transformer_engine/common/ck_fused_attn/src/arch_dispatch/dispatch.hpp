/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * License for AMD contributions = MIT. See LICENSE for more information
 ************************************************************************/

// Per-device dispatch into the per-arch-family AITER/QoLA libraries linked into this build.
//
// This header deliberately includes NO AITER/CK header. AITER's mha_fwd.h and mha_bwd.h cannot
// share a translation unit (CK's fmha_fwd.hpp and fmha_bwd.hpp both define FmhaMasks), so the
// argument types below are only forward-declared; the TUs that call through the pointers include
// the one AITER header they need.

#ifndef CK_FUSED_ATTN_ARCH_DISPATCH_HPP
#define CK_FUSED_ATTN_ARCH_DISPATCH_HPP

#include <cstddef>
#include <string>
#include "qola_aiter_types.h"  // aiter::mha_{fwd,bwd}_args, ck_tile::stream_config, fmha_bwd_traits

namespace ck_fused_attn {

// Everything ck_fused_attn knows about one device, resolved once: the arch, and one function
// pointer per QoLA entry point of the arch family's te_<family>_libmha_{fwd,bwd}.so that serves
// it. Eveything is filled by generated arch_dispatch_fill();
struct ArchDispatch {
  std::string arch_name;  // gcnArchName up to the first ':' -- e.g. "gfx950", "gfx1250-strict"
  int sm_arch = 0;        // 10*major + minor, as TE's cuda::sm_arch() -- e.g. 95, 125
  bool supported = false;

  // fwd
  float (*mha_fwd)(const aiter::mha_fwd_args&, const ck_tile::stream_config&) = nullptr;
  int (*mha_fwd_calculate_num_splits)(const aiter::mha_fwd_args&) = nullptr;
  size_t (*mha_fwd_workspace_size)(const aiter::mha_fwd_args&) = nullptr;
  bool (*mha_fwd_with_sink_asm_supported)(const aiter::mha_fwd_args&) = nullptr;

  // bwd
  float (*mha_bwd)(const aiter::mha_bwd_args&, const ck_tile::stream_config&) = nullptr;
  size_t (*mha_bwd_workspace_size)(const fmha_bwd_traits&) = nullptr;
};

// device_id < 0 means the current HIP device. All visible devices are resolved on the first call;
// throws std::runtime_error if the device's arch was not compiled into this build.
const ArchDispatch& arch_dispatch(int device_id = -1);

// GENERATED into the build dir by ck_fused_attn/generate_arch_dispatch.py as arch_dispatch_fill.cpp
// Used by dispatch.cpp only.
bool arch_dispatch_fill(const std::string& arch_name, ArchDispatch& d);

}  // namespace ck_fused_attn

#endif  // CK_FUSED_ATTN_ARCH_DISPATCH_HPP
