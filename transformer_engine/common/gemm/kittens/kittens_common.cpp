/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

#include "hip/hip_runtime.h"
#include "comm_gemm.h"
#include "kittens_common.h"

#ifdef KITTENS_HAVE_CDNA4
bool kittens_fused_ag_gemm_bf16_cdna4(const KittensAgGemmArgs &args);
bool kittens_fused_ag_gemm_mxfp8_cdna4(const KittensAgGemmArgs &args);
bool kittens_bulk_ag_gemm_bf16_cdna4(const KittensAgGemmArgs &args);
bool kittens_bulk_ag_gemm_mxfp8_cdna4(const KittensAgGemmArgs &args);
bool kittens_bulk_rs_gemm_bf16_cdna4(const KittensRsGemmArgs &args);
bool kittens_bulk_rs_gemm_mxfp8_cdna4(const KittensRsGemmArgs &args);
bool kittens_fused_rs_gemm_bf16_cdna4(const KittensRsGemmArgs &args);
bool kittens_fused_rs_gemm_mxfp8_cdna4(const KittensRsGemmArgs &args);
bool kittens_fused_rs_gemm_shape_ok_cdna4(int tokens, int hidden, int k, int tp_size);
size_t kittens_fused_rs_region_bytes_cdna4(size_t chunk_bytes, int tp_size);
void kittens_persistent_plans_reset_cdna4();
bool kittens_grouped_f16_gemm_cdna4(const GroupedF16GemmArgs &args);
#endif

bool kittens_fused_ag_gemm_supported(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return true;
    }
#endif
    static_cast<void>(sm_arch);
    return false;
}

void kittens_comm_gemm_reset() {
#ifdef KITTENS_HAVE_CDNA4
    kittens_persistent_plans_reset_cdna4();
#endif
}

bool kittens_fused_ag_gemm_bf16(const KittensAgGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_ag_gemm_bf16_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_fused_ag_gemm_mxfp8(const KittensAgGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_ag_gemm_mxfp8_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_bulk_ag_gemm_bf16(const KittensAgGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_bulk_ag_gemm_bf16_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_bulk_ag_gemm_mxfp8(const KittensAgGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_bulk_ag_gemm_mxfp8_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_bulk_rs_gemm_supported(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return true;
    }
#endif
    static_cast<void>(sm_arch);
    return false;
}

bool kittens_bulk_rs_gemm_bf16(const KittensRsGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_bulk_rs_gemm_bf16_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_bulk_rs_gemm_mxfp8(const KittensRsGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_bulk_rs_gemm_mxfp8_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_fused_rs_gemm_supported(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return true;
    }
#endif
    static_cast<void>(sm_arch);
    return false;
}

size_t kittens_fused_rs_region_bytes(size_t chunk_bytes, int tp_size) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_rs_region_bytes_cdna4(chunk_bytes, tp_size);
#else
    static_cast<void>(chunk_bytes);
    static_cast<void>(tp_size);
    return 0;
#endif
}

bool kittens_fused_rs_gemm_shape_ok(int tokens, int hidden, int k, int tp_size) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_rs_gemm_shape_ok_cdna4(tokens, hidden, k, tp_size);
#else
    static_cast<void>(tokens);
    static_cast<void>(hidden);
    static_cast<void>(k);
    static_cast<void>(tp_size);
    return false;
#endif
}

bool kittens_fused_rs_gemm_bf16(const KittensRsGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_rs_gemm_bf16_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

bool kittens_fused_rs_gemm_mxfp8(const KittensRsGemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_fused_rs_gemm_mxfp8_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

void kittens_warn_fallback(const char *tag, const char *reason) {
    const char *v = std::getenv("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK");
    if (v && v[0] == '1') {
        fprintf(stderr, "[%s] falling back: %s\n", tag, reason);
    }
}

bool kittens_grouped_f16_gemm_supported(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return true;
    }
#endif
    static_cast<void>(sm_arch);
    return false;
}

bool kittens_grouped_f16_gemm(const GroupedF16GemmArgs &args) {
#ifdef KITTENS_HAVE_CDNA4
    return kittens_grouped_f16_gemm_cdna4(args);
#else
    static_cast<void>(args);
    return false;
#endif
}

BlockwiseGemmBackend *BlockwiseGemmBackend::get_for_arch(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return get_cdna4();
    }
#endif
#ifdef KITTENS_HAVE_CDNA3
    if (sm_arch == 94) {
        return get_cdna3();
    }
#endif
    static_cast<void>(sm_arch);
    return nullptr;
}

MXFP8GemmBackend *MXFP8GemmBackend::get_for_arch(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA4
    if (sm_arch == 95) {
        return get_cdna4();
    }
#endif
#ifdef KITTENS_HAVE_CDNA5
    if (sm_arch == 125) {
        return get_cdna5();
    }
#endif
    static_cast<void>(sm_arch);
    return nullptr;
}

Bf16GemmBackend *Bf16GemmBackend::get_for_arch(int sm_arch) {
#ifdef KITTENS_HAVE_CDNA5
    if (sm_arch == 125) {
        return get_cdna5();
    }
#endif
    static_cast<void>(sm_arch);
    return nullptr;
}
