/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "gemm_common.cuh"

namespace te_kittens::cdna5::mxfp8 {

constexpr int BLOCK_K   = 256;
constexpr int K_STEP    = 128;
constexpr int K_STEPS   = BLOCK_K / K_STEP;
constexpr int STAGES    = 2;
constexpr int OP_LD     = BLOCK_K + 16;
constexpr int SC_K      = BLOCK_K / 32;

constexpr int FRAG_VGPRS                   = 16;
constexpr int STRICT_WMMA_SCALE_VGPR_LIMIT = 256;

constexpr int split_dim(GemmEpilogue epilogue, int dim) {
    return !STRICT_ISA && epilogue == GemmEpilogue::SPLIT_K ? dim : 0;
}

constexpr int op_stage(int rows) { return BLOCK_K * (rows + 16); }
constexpr int sc_stage(int rows) { return SC_K * (rows + 32); }
constexpr int lds_bytes(int bm, int bn) { return STAGES * (op_stage(bm) + op_stage(bn) + sc_stage(bm) + sc_stage(bn)); }
constexpr TileShape W4_TILE[]  = {{256, 256, 1}};
constexpr TileShape MX_TILES[] = {{256, 256, 1}, {256, 128, 1}, {128, 128, 1}};
constexpr SplitRule MX_SPLIT   = {4096, 3072, 8192};
constexpr SplitRule MX_SPLIT1  = {3072, 2048, 4096, SPLIT_CLUSTER};
static_assert(MX_SPLIT.min_k_per_split >= BLOCK_K && MX_SPLIT1.min_k_per_split >= BLOCK_K);

using kittens::v4u32;
using kittens::v8u32;

using FragT = kittens::rt_base<kittens::fp8e4m3, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x128>;
static_assert(sizeof(FragT) == FRAG_VGPRS * sizeof(uint32_t));

__device__ __forceinline__ kittens::i32x2 load_tr8(uint32_t addr) {
    return __builtin_amdgcn_ds_load_tr8_b64_v2i32(lds_ptr<kittens::i32x2>(addr));
}

template <bool MN, int LD>
__device__ __forceinline__ void load_frag(FragT &dst, uint32_t base, int frag, int ks) {
    if constexpr (MN) {
        kittens::i32x2 *d = reinterpret_cast<kittens::i32x2 *>(dst.data);
#pragma unroll
        for (int l = 0; l < 8; l++) {
            d[l] = load_tr8(base + ks * K_STEP * LD + frag * 16 + l * 16 * LD);
        }
    } else {
        const uint32_t addr = base + frag * 16 * LD + ks * K_STEP;
        kittens::u32x4 *d   = reinterpret_cast<kittens::u32x4 *>(dst.data);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            d[l] = *lds_ptr<kittens::u32x4>(addr + l * 32);
        }
    }
}

__device__ __forceinline__ void tdm_load(uint32_t count, uint32_t lds, uint64_t gaddr, const v8u32 &g1,
                                         const v4u32 &g2, const v4u32 &g3) {
    const v4u32 g0 = {count, lds, static_cast<uint32_t>(gaddr),
                      (static_cast<uint32_t>(gaddr >> 32) & 0x01FFFFFFu) | (2u << 30)};
    kittens::emit_tensor_load_to_lds(g0, g1, g2, g3);
}

struct TdmPart {
    v8u32 g1[2];
    v4u32 g2;
    v4u32 g3[2];
    uint32_t cnt[2];
    uint32_t lds;
    uint32_t stage;
    uint64_t src;
    uint64_t gaddr;
    uint64_t step;
};

template <bool TRANSA, bool TRANSB, int BM, int BN>
__device__ __forceinline__ TdmPart make_tdm_part(const uint8_t *A, const uint8_t *B, int M, int N, int K, int m_tile,
                                                 int n_tile, int k0, int k_head, uint32_t lds0, bool is_b, int part,
                                                 int nparts, uint32_t mask = 0u) {
    constexpr int OFF_B = STAGES * op_stage(BM);
    TdmPart t;
    const bool mn    = is_b ? TRANSB : !TRANSA;
    const int tile   = is_b ? n_tile : m_tile;
    const int t_rows = is_b ? BN : BM;
    const uint32_t rows    = is_b ? N : M;
    const int rem          = int(rows) - tile * t_rows;
    const uint32_t k_shift = mn ? 5 : 2;
    const int q_rows       = (mn ? BLOCK_K : t_rows) / nparts;
    const int r0           = part * q_rows;
    const uint32_t lds_row = mn ? t_rows + 16 : OP_LD;
    const uint64_t gl_row  = mn ? rows : K;
    const uint32_t pad_int = __builtin_ctz(mn ? t_rows : BLOCK_K) - 3;
    t.step  = mn ? uint64_t(BLOCK_K) * rows : BLOCK_K;
    t.stage = op_stage(t_rows);
    t.lds   = lds0 + is_b * OFF_B + r0 * lds_row;
    const uint8_t *src = (is_b ? B : A) +
                         (mn ? size_t(tile) * t_rows + size_t(k0) * rows : size_t(tile) * t_rows * K + k0) +
                         size_t(r0) * gl_row;
    t.src   = reinterpret_cast<uint64_t>(src);
    t.gaddr = t.src - t.step * (BLOCK_K - k_head) / BLOCK_K;
    const uint32_t flags   = mask | 2u << 16 | 1u << 20 | pad_int << 22 | 3u << 25;
    const uint32_t tile0   = (mn ? t_rows : BLOCK_K) >> 2;
    const uint32_t tile1   = mn ? 8 : q_rows;
    const uint32_t tile4   = mn ? q_rows / 32 : 0;
    const uint32_t dim23   = mn ? 2 : 0;
    const uint64_t stride0 = (mn ? rows : K) >> 2;
    const uint64_t stride1 = mn ? 4ull * rows : 0;
    const uint64_t stride2 = mn ? 2ull * rows : 0;
    const uint64_t stride3 = mn ? 8ull * rows : 0;
    t.g2 = {dim23, dim23, uint32_t(stride2), uint32_t(stride2 >> 32) | dim23 << 16};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        const int kq      = (full ? BLOCK_K : k_head) >> k_shift;
        const int left    = mn ? kq - r0 / 32 : rem - r0;
        const bool valid  = left > 0;
        const uint32_t lv = valid ? uint32_t(left) : 0u;
        const uint32_t dim0 = mn ? uint32_t(rem) / 4 : uint32_t(kq);
        const uint32_t dim1 = mn ? 8u : lv;
        const uint32_t dim4 = mn ? lv : 0u;
        t.g1[full] = {flags,
                      dim0 << 16,
                      dim0 >> 16 | dim1 << 16,
                      dim1 >> 16 | tile0 << 16,
                      tile1 | dim23 << 16,
                      uint32_t(stride0),
                      uint32_t(stride0 >> 32) | uint32_t(stride1) << 16,
                      uint32_t(stride1 >> 16)};
        t.g3[full]  = {uint32_t(stride3), uint32_t(stride3 >> 32) | dim4 << 16, dim4 >> 16 | tile4 << 16, 0};
        t.cnt[full] = valid ? 1u : 0u;
    }
    return t;
}

template <int BM, int BN, int SPLIT = 1>
__device__ __forceinline__ TdmPart make_tdm_sws(const uint8_t *scale_A, const uint8_t *scale_B, int M, int N,
                                                int m_tile, int n_tile, int k0, uint32_t lds0, bool is_b, int part,
                                                int ng, int kg, uint32_t mask = 0u) {
    constexpr int OFF_SA = STAGES * (op_stage(BM) + op_stage(BN));
    TdmPart t;
    const int tile   = is_b ? n_tile : m_tile;
    const int br     = is_b ? BN : BM;
    const int sr     = is_b ? N : M;
    const int rem    = sr - tile * br;
    const bool valid = part < K_STEPS / ng && rem > 0;
    const int g      = valid ? part * ng : 0;
    t.step  = uint64_t(K_STEPS) * uint64_t(sr) * 4;
    t.stage = sc_stage(br);
    t.lds   = lds0 + OFF_SA + (is_b ? STAGES * sc_stage(BM) : 0) + g * br * 4;
    t.src   = reinterpret_cast<uint64_t>((is_b ? scale_B : scale_A) +
                                         (size_t(k0 / K_STEP + g) * sr + size_t(tile) * br) * 4);
    const uint32_t dim0    = valid ? uint32_t(rem) * 4 : 0u;
    const uint32_t dim1    = uint32_t(std::min(ng, kg));
    const uint32_t tile0   = uint32_t(br) * 4;
    const uint64_t stride0 = uint64_t(sr) * 4;
    t.g2 = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        if constexpr (SPLIT > 1) {
            const uint32_t rs  = ng == 1 && rem >= br ? uint32_t(SPLIT) : 1u;
            const uint32_t row = tile0 / rs;
            const uint32_t d0  = rs > 1 ? row : dim0;
            const uint32_t d1  = rs > 1 ? rs : dim1;
            const uint64_t s0  = rs > 1 ? uint64_t(row) : stride0;
            t.g1[full] = {mask, d0 << 16, d0 >> 16 | d1 << 16, d1 >> 16 | row << 16, uint32_t(ng) * rs,
                          uint32_t(s0), uint32_t(s0 >> 32), 0u};
        } else {
            t.g1[full] = {mask, dim0 << 16, dim0 >> 16 | dim1 << 16, dim1 >> 16 | tile0 << 16, uint32_t(ng),
                          uint32_t(stride0), uint32_t(stride0 >> 32), 0u};
        }
        t.g3[full]  = {0u, 0u, 0u, 0u};
        t.cnt[full] = valid ? 1u : 0u;
    }
    return t;
}

__device__ __forceinline__ void tdm_block(const TdmPart &op, const TdmPart &sc, int blk, int st, bool pred, int su,
                                          int k_iters) {
    const uint64_t pb = pred ? uint64_t(stagger_k(blk, su, k_iters)) : 0;
    tdm_load(pred ? op.cnt[1] : 0u, op.lds + st * op.stage, op.gaddr + pb * op.step, op.g1[1], op.g2, op.g3[1]);
    tdm_load(pred ? sc.cnt[1] : 0u, sc.lds + st * sc.stage, sc.gaddr + pb * sc.step, sc.g1[1], sc.g2, sc.g3[1]);
}

struct SliceCoord {
    TileCoord tc;
    int tile;
    bool idle;
};

__device__ __forceinline__ SliceCoord cluster_slice(int gx, int gy, int splits) {
    const int shift = __builtin_ctz(splits);
    const int slots = SPLIT_CLUSTER >> shift;
    const int slot  = int(blockIdx.z) >> shift;
    const int tile  = xcd_order(blockIdx.x, gridDim.x) * slots + slot;
    const bool idle = slot >= slots || tile >= gx * gy;
    TileCoord tc    = tile_at(idle ? 0 : tile, gx, gy);
    tc.z            = int(blockIdx.z) & (splits - 1);
    return SliceCoord{tc, tile, idle};
}

template <bool SHIFT>
__device__ __forceinline__ int slice_block(int nb, int z, int splits) {
    return SHIFT ? int(uint32_t(nb * z) >> __builtin_ctz(splits)) : nb * z / splits;
}

template <bool RAGGED_K>
struct GroupTab {
    const uint8_t *a[MAX_GROUPS];
    const uint8_t *b[MAX_GROUPS];
    const uint8_t *scale_a[MAX_GROUPS];
    const uint8_t *scale_b[MAX_GROUPS];
    void *d[MAX_GROUPS];
    int dim[MAX_GROUPS];
    int end[MAX_GROUPS];
    int groups;
    int cl;
    int spread;
};

template <bool SKC, int BM, int BN, int CL, bool RAGGED_K>
__device__ __forceinline__ SliceCoord group_slice(int splits, const uint8_t *&A, const uint8_t *&B,
                                                  const uint8_t *&scale_A, const uint8_t *&scale_B, void *&D, int M,
                                                  int &N, int &K, const GroupTab<RAGGED_K> &tab) {
    const int shift = SKC ? __builtin_ctz(splits) : 0;
    const int slots = SPLIT_CLUSTER >> shift;
    const int slot  = int(blockIdx.z) >> shift;
    const int unit  = SKC ? xcd_order(blockIdx.x, gridDim.x) * slots + slot
                      : tab.spread ? int(blockIdx.x) / CL
                                   : xcd_order(int(blockIdx.x) / CL, int(gridDim.x) / CL);
    const bool idle = SKC && (slot >= slots || unit >= tab.end[tab.groups - 1]);
    int g  = 0;
    int hi = tab.groups - 1;
    while (g < hi) {
        const int mid = (g + hi) >> 1;
        if (unit >= tab.end[mid]) {
            g = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int first = g > 0 ? tab.end[g - 1] : 0;
    const int seat  = SKC || !tab.spread ? unit - first : xcd_order(unit - first, tab.end[g] - first);
    A       = tab.a[g];
    B       = tab.b[g];
    scale_A = tab.scale_a[g];
    scale_B = tab.scale_b[g];
    D       = tab.d[g];
    if constexpr (RAGGED_K) {
        K = tab.dim[g];
    } else {
        N = tab.dim[g];
    }
    TileCoord tc = tile_at(seat, kittens::ceil_div(kittens::ceil_div(M, BM), CL),
                           kittens::ceil_div(kittens::ceil_div(N, BN), CL));
    tc.z         = SKC ? int(blockIdx.z) & (splits - 1) : 0;
    return SliceCoord{tc, unit, idle};
}

constexpr int split_arg(int splits, int out_dtype) { return splits | out_dtype << 8; }
constexpr int split_count(int split) { return split & 0xff; }
constexpr int split_dtype(int split) { return split >> 8; }

template <int BM, int BN, typename ACC>
__device__ __forceinline__ void split_epilogue(uint32_t lds0, const ACC &acc, int row0, int col0, bool edge, void *d,
                                               int out_dtype, float alpha, float beta, int M, int N, int m_tile,
                                               int n_tile) {
    kittens::sync::sync();
    stage_acc<BM / 32, BN / 32, BM, float>(lds0, acc, row0, col0, alpha, false);
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    with_out_type(out_dtype, [&](auto out) {
        using OutT = decltype(out);
        KITTENS_BOOL_SWITCH(beta != 0.f, ACCUMULATE,
            KITTENS_BOOL_SWITCH(edge, EDGE,
                gemm_epilogue<BM, BN, float, GemmEpilogue::DEFAULT, ACCUMULATE, OutT, OutT, false, EDGE, THREADS>(
                    lds0, static_cast<OutT *>(d), nullptr, nullptr, alpha, beta, M, N, m_tile, n_tile);
        )) // NOLINT(*)
    });
}

template <bool TRANSA, bool TRANSB, int FM, int FN, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT>
struct W4tmCfg {
    static constexpr int BM    = 32 * FM;
    static constexpr int BN    = 32 * FN;
    static constexpr bool T44  = FM == 4 && FN == 4;
    static constexpr int NBS   = T44 ? 4 : 2 * FN;
    static_assert(!T44 || (2 * FM + NBS) * FRAG_VGPRS < STRICT_WMMA_SCALE_VGPR_LIMIT,
                  "gfx1250-strict: WMMA scale operands need free VGPRs below v256");
    static constexpr int GUARD = T44 ? 4 : 5;
    using S = LoadSched<FM, FN, K_STEPS, 2 * FM, NBS, 4, 8, GUARD>;
    static constexpr typename S::Table TB = T44 ? S::build_search() : S::build_fixed();
    static_assert(S::check(TB), "w4tm: generated load schedule violates its WAR / RAW / stage invariants");
    using StT = std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    static constexpr int OPS = lds_bytes(BM, BN);
    static constexpr int EPI = stage_bytes<StT>(BM, BN);
    static constexpr int PARK = ((OPS > EPI ? OPS : EPI) + 15) / 16 * 16;
    static constexpr int LDS  = PARK + 48;
    static_assert(LDS <= CU_LDS_BYTES);
};

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int FM, int FN, typename... TAB>
__global__ __cluster_dims__((split_dim(EPILOGUE, 1)), (split_dim(EPILOGUE, 1)), (split_dim(EPILOGUE, SPLIT_CLUSTER)))
__launch_bounds__(THREADS, 1)
__attribute__((amdgpu_waves_per_eu(1, 1)))
void w4tm_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                      const void *bias, void *aux, float alpha, float beta, int M, int N, int K, int split,
                      TAB... tab) {
    using CFG = W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>;
    using S   = typename CFG::S;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    constexpr bool SKC = !STRICT_ISA && EPILOGUE == GemmEpilogue::SPLIT_K;
    const int slices   = split_count(split);
    constexpr int BM     = CFG::BM;
    constexpr int BN     = CFG::BN;
    constexpr int W      = S::W;
    constexpr int NA     = S::NA;
    constexpr int A_LD   = TRANSA ? OP_LD : BM + 16;
    constexpr int B_LD   = TRANSB ? BN + 16 : OP_LD;
    constexpr int OFF_B  = STAGES * op_stage(BM);
    constexpr int OFF_SA = OFF_B + STAGES * op_stage(BN);
    constexpr int OFF_SB = OFF_SA + STAGES * sc_stage(BM);
    constexpr int SWS_SPLIT = !STRICT_ISA && !TRANSA && TRANSB ? SC_K / K_STEPS : 1;
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    SliceCoord sk = SKC ? cluster_slice(kittens::ceil_div(M, BM), kittens::ceil_div(N, BN), slices)
                        : SliceCoord{workgroup_tile(), 0, false};
    if constexpr (sizeof...(TAB) != 0) {
        sk = group_slice<SKC, BM, BN, 1>(slices, A, B, scale_A, scale_B, D, M, N, K, tab...);
    }
    const TileCoord tc = sk.tc;
    const int m_tile = tc.m;
    const int n_tile = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = SKC ? slices : gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int kh     = K % BLOCK_K;
        const int b0     = slice_block<SKC>(nb, z, splits);
        const int b1     = slice_block<SKC>(nb, z + 1, splits);
        k0 = z == 0 ? 0 : kh + b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == 0 ? kh : 0);
    }
    const int tiles_M = kittens::ceil_div(M, BM);
    const int tiles_N = kittens::ceil_div(N, BN);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_head  = kz % BLOCK_K ? kz % BLOCK_K : BLOCK_K;
    const int su      = stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if constexpr (SKC) {
        if (sk.idle) {
            cluster_rendezvous();
            return;
        }
    } else if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
        return;
    }

    const int lane   = kittens::laneid();
    const int wid    = warpid_uniform();
    const int m0     = wid / 2 * (BM / 2);
    const int n0     = wid % 2 * (BN / 2);
    const int s      = lane % 16;
    const int h      = lane / 16;
    const int tr_row = (s & 3) + 4 * (s >> 3);
    const int tr_col = 8 * ((s >> 2) & 1);
    const uint32_t a_lane  = lds0 + (TRANSA ? (m0 + s) * A_LD + 16 * h : (8 * h + tr_row) * A_LD + m0 + tr_col);
    const uint32_t b_lane  = lds0 + OFF_B + (TRANSB ? (8 * h + tr_row) * B_LD + n0 + tr_col : (n0 + s) * B_LD + 16 * h);
    const uint32_t sa_lane = lds0 + OFF_SA + (m0 + lane) * 4;
    const uint32_t sb_lane = lds0 + OFF_SB + (n0 + lane) * 4;

    const bool is_b = (wid & 1) != 0;
    auto make_part = [=](int part, int nparts) {
        return make_tdm_part<TRANSA, TRANSB, BM, BN>(A, B, M, N, K, m_tile, n_tile, k0, k_head, lds0, is_b, part,
                                                     nparts);
    };
    auto make_sws = [=](int part, int ng) {
        TdmPart t = make_tdm_sws<BM, BN, SWS_SPLIT>(scale_A, scale_B, M, N, m_tile, n_tile, k0, lds0, is_b, part, ng,
                                                    k_head / K_STEP);
        t.gaddr = t.src - t.step * (BLOCK_K - k_head) / BLOCK_K;
        return t;
    };
    {
        const TdmPart t_h = wid < 2 ? make_part(0, 1) : make_sws(0, K_STEPS);
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sched::compiler_fence();
    const TdmPart t_op = make_part(wid >> 1, 2);
    const TdmPart t_sc = make_sws(wid >> 1, 1);
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
    tdm_block(t_op, t_sc, 1, 1, k_iters > 1, su, k_iters);
    kittens::sched::compiler_fence();

    uint32_t a_st[STAGES];
    uint32_t b_st[STAGES];
    uint32_t sa_st[STAGES];
    uint32_t sb_st[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; st++) {
        a_st[st]  = a_lane + st * op_stage(BM);
        b_st[st]  = b_lane + st * op_stage(BN);
        sa_st[st] = sa_lane + st * sc_stage(BM);
        sb_st[st] = sb_lane + st * sc_stage(BN);
        own_vgpr(a_st[st]);
        own_vgpr(b_st[st]);
        own_vgpr(sa_st[st]);
        own_vgpr(sb_st[st]);
    }
    kittens::i32x2 sca[2][FM / 2];
    kittens::i32x2 scb[2][FN / 2];
    auto load_scales = [&](int sp, int st) {
#pragma unroll
        for (int p = 0; p < FM / 2; p++) {
            sca[sp][p] = {*lds_ptr<int>(sa_st[st] + p * 128), *lds_ptr<int>(sa_st[st] + p * 128 + BM * 4)};
        }
#pragma unroll
        for (int p = 0; p < FN / 2; p++) {
            scb[sp][p] = {*lds_ptr<int>(sb_st[st] + p * 128), *lds_ptr<int>(sb_st[st] + p * 128 + BN * 4)};
        }
    };

    kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);
    rt_ring<FragT, NA> fa;
    rt_ring<FragT, CFG::NBS> fb;
    auto load = [&](auto P, auto ST) {
        constexpr LoadEv ev = CFG::TB.at[decltype(P)::value];
        constexpr int st    = decltype(ST)::value;
        if constexpr (ev.kind == A_CUR) {
            load_frag<!TRANSA, A_LD>(fa.template slot<S::dst_slot(ev)>(), a_st[st], ev.idx, ev.ks);
        } else if constexpr (ev.kind == B_CUR) {
            load_frag<TRANSB, B_LD>(fb.template slot<S::dst_slot(ev) - NA>(), b_st[st], ev.idx, ev.ks);
        } else if constexpr (ev.kind == A_NXT) {
            load_frag<!TRANSA, A_LD>(fa.template slot<S::dst_slot(ev)>(), a_st[st ^ 1], ev.idx, ev.ks);
        } else if constexpr (ev.kind == B_NXT) {
            load_frag<TRANSB, B_LD>(fb.template slot<S::dst_slot(ev) - NA>(), b_st[st ^ 1], ev.idx, ev.ks);
        }
    };
    load_scales(0, 0);
    static_for<S::MMAS>([&](auto P) {
        constexpr int kind = CFG::TB.at[decltype(P)::value].kind;
        if constexpr (kind == A_NXT || kind == B_NXT) {
            load(P, std::integral_constant<int, 1>{});
        }
    });
    kittens::sched::compiler_fence();

    if (wid == 0 && lane == 0) {
        const uint64_t dp = reinterpret_cast<uint64_t>(D);
        *lds_ptr<v4i>(lds0 + CFG::PARK)      = v4i{M, N, m_tile, n_tile};
        *lds_ptr<v4i>(lds0 + CFG::PARK + 16) = v4i{tc.z, int(uint32_t(dp)), int(uint32_t(dp >> 32)),
                                                   __builtin_bit_cast(int, alpha)};
        *lds_ptr<int>(lds0 + CFG::PARK + 32) = __builtin_bit_cast(int, beta);
        if constexpr (SKC) {
            const uint64_t ws = reinterpret_cast<uint64_t>(static_cast<float *>(aux) +
                                                           size_t(sk.tile) * (slices - 1) * (BM * BN));
            *lds_ptr<int>(lds0 + CFG::PARK + 36) = split;
            *lds_ptr<int>(lds0 + CFG::PARK + 40) = int(uint32_t(ws));
            *lds_ptr<int>(lds0 + CFG::PARK + 44) = int(uint32_t(ws >> 32));
        }
    }
    kittens::sched::compiler_fence();

    pipelined_k_loop<S::MMAS, CFG::GUARD, 2, CFG::TB>(
        k_iters,
        [&](auto P, auto PAR) {
            constexpr int p  = decltype(P)::value;
            constexpr int ks = p / W;
            constexpr int b  = p % W / FM;
            constexpr int a  = p % FM;
            kittens::mma_ABt_base_mx<FMT_A, FMT_B, a % 2, b % 2, false, (a + 1 < FM)>(
                acc.tiles[a][b], fa.template slot<S::slot_a(ks, a)>(), fb.template slot<S::slot_b(ks, b) - NA>(),
                acc.tiles[a][b], sca[decltype(PAR)::value][a / 2][ks], scb[decltype(PAR)::value][b / 2][ks]);
            kittens::sched::compiler_fence();
        },
        load,
        [&](auto PAR, int it) { tdm_block(t_op, t_sc, it + 2, decltype(PAR)::value, it + 2 < k_iters, su, k_iters); },
        [&](auto PAR) {
            load_scales(decltype(PAR)::value ^ 1, decltype(PAR)::value ^ 1);
            kittens::sched::compiler_fence();
        },
        [&](auto Q) {
            constexpr int q  = decltype(Q)::value;
            constexpr int qk = q / W;
            keep_live(fb.template slot<S::slot_b(qk, q % W / FM) - NA>());
            if constexpr (q % W >= W - FM) {
                keep_live(fa.template slot<S::slot_a(qk, q % FM)>());
            }
        });

    const int row0 = m0 + 8 * h;
    const int col0 = n0 + s;
    kittens::sched::compiler_fence();
    const v4i ep0  = *lds_ptr<v4i>(lds0 + CFG::PARK);
    const v4i ep1  = *lds_ptr<v4i>(lds0 + CFG::PARK + 16);
    const int eM   = __builtin_amdgcn_readfirstlane(ep0[0]);
    const int eN   = __builtin_amdgcn_readfirstlane(ep0[1]);
    const int em   = __builtin_amdgcn_readfirstlane(ep0[2]);
    const int en   = __builtin_amdgcn_readfirstlane(ep0[3]);
    void *ep_d     = global_ptr<void>(uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(ep1[2]))) << 32 |
                                      uint32_t(__builtin_amdgcn_readfirstlane(ep1[1])));
    const bool edge = (em + 1) * BM > eM || (en + 1) * BN > eN || eM % 8 != 0;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    if constexpr (SKC) {
        const v4i ep2 = *lds_ptr<v4i>(lds0 + CFG::PARK + 32);
        float *ws     = global_ptr<float>(uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(ep2[3]))) << 32 |
                                          uint32_t(__builtin_amdgcn_readfirstlane(ep2[2])));
        const int e_split = __builtin_amdgcn_readfirstlane(ep2[1]);
        if (reduce_slices<FM, FN>(ws, __builtin_amdgcn_readfirstlane(ep1[0]), split_count(e_split), acc)) {
            const float e_alpha = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(ep1[3]));
            split_epilogue<BM, BN>(lds0, acc, row0, col0, edge, ep_d, split_dtype(e_split), e_alpha,
                                   __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(ep2[0])), eM, eN, em, en);
        }
    } else if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int ez = __builtin_amdgcn_readfirstlane(ep1[0]);
        float *d     = static_cast<float *>(ep_d) + size_t(ez) * eM * eN + size_t(en) * BN * eM + size_t(em) * BM;
        store_partials<FM, FN>(d, acc, row0, col0, eM, edge, eM - em * BM, eN - en * BN);
    } else {
        const float e_alpha = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(ep1[3]));
        const float e_beta  =
            __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(*lds_ptr<int>(lds0 + CFG::PARK + 32)));
        staged_epilogue<BM, BN, FM, FN, typename CFG::StT, EPILOGUE, ACCUMULATE, OutT, AuxT, !TRANSA>(
            lds0, acc, row0, col0, TRANSA && e_alpha != 1.f, edge, static_cast<OutT *>(ep_d),
            static_cast<const AuxT *>(bias), static_cast<AuxT *>(aux), e_alpha, e_beta, eM, eN, em, en);
    }
}

namespace w4 {

constexpr int FR      = 8;
constexpr int TILE    = 32 * FR;
constexpr int W       = FR * FR;
constexpr int MMAS    = K_STEPS * W;
constexpr int P1      = 55;
constexpr int P2      = 79;
constexpr int GUARD   = 9;
constexpr int FIRST   = 14;
constexpr int OP_STG  = op_stage(TILE);
constexpr int SC_STG  = sc_stage(TILE);
constexpr int OFF_B   = STAGES * OP_STG;
constexpr int OFF_SA  = 2 * OFF_B;
constexpr int OFF_SB  = OFF_SA + STAGES * SC_STG;
constexpr int LDS     = lds_bytes(TILE, TILE);
static_assert(TILE == MAX_TILE && K_STEPS == 2 && OFF_SB + STAGES * SC_STG == LDS);

constexpr int CLUSTER        = 2;
constexpr int CLUSTER_PITCH  = 256;
constexpr int CLUSTER_SIGNAL = P1 - 48;
static_assert(CLUSTER_SIGNAL >= 0 && CLUSTER * CLUSTER <= 16 && CLUSTER <= 5);

enum Kind { NONE, A_CUR, B_CUR, SC_CUR, A_NXT, B_NXT, SC_NXT };
struct Ev {
    int kind;
    int idx;
};

constexpr int b_slot(int ks, int b) { return ks == 0 || b < 4 ? b : b + 4; }

constexpr Ev load_at(int p) {
    constexpr int ph[34][3] = {{14, A_CUR, 0},  {15, SC_CUR, 1}, {16, A_CUR, 1},  {18, A_CUR, 2},  {20, A_CUR, 3},
                               {22, A_CUR, 4},  {24, B_CUR, 0},  {26, A_CUR, 5},  {28, A_CUR, 6},  {30, A_CUR, 7},
                               {32, B_CUR, 1},  {34, B_CUR, 4},  {36, B_CUR, 2},  {38, B_CUR, 5},  {40, B_CUR, 3},
                               {41, B_CUR, 6},  {43, B_CUR, 7},  {80, A_NXT, 0},  {82, A_NXT, 1},  {84, A_NXT, 2},
                               {86, A_NXT, 3},  {88, A_NXT, 4},  {90, A_NXT, 5},  {92, A_NXT, 6},  {94, A_NXT, 7},
                               {96, B_NXT, 0},  {98, B_NXT, 1},  {100, SC_NXT, 0}, {102, B_NXT, 2}, {104, B_NXT, 3},
                               {108, B_NXT, 4}, {112, B_NXT, 5}, {116, B_NXT, 6}, {120, B_NXT, 7}};
    for (const auto &e : ph) {
        if (e[0] == p) {
            return {e[1], e[2]};
        }
    }
    return {NONE, 0};
}

constexpr int dst_slot(Ev e) {
    switch (e.kind) {
    case A_CUR: return FR + e.idx;
    case A_NXT: return e.idx;
    case B_CUR: return 16 + b_slot(1, e.idx);
    case B_NXT: return 16 + e.idx;
    default: return -1;
    }
}

constexpr bool reads(int slot, int q) {
    q = (q % MMAS + MMAS) % MMAS;
    const int ks = q / W;
    return slot < 16 ? slot == ks * FR + q % FR : slot - 16 == b_slot(ks, q % W / FR);
}

constexpr bool schedule_ok() {
    if (!(P1 >= 44 && P1 < P2 && P2 < 80)) {
        return false;
    }
    for (int p = 0; p < MMAS; p++) {
        const Ev e = load_at(p);
        if (e.kind == NONE) {
            continue;
        }
        if (p < FIRST || ((e.kind == A_CUR || e.kind == B_CUR || e.kind == SC_CUR) ? p >= P1 : p <= P2)) {
            return false;
        }
        const int s = dst_slot(e);
        if (s < 0) {
            continue;
        }
        for (int k = 0; k < GUARD; k++) {
            if (reads(s, p - k)) {
                return false;
            }
        }
        int use = 1;
        while (!reads(s, p + use)) {
            use++;
        }
        for (int k = 1; k < use; k++) {
            if (dst_slot(load_at((p + k) % MMAS)) == s) {
                return false;
            }
        }
        if (use < 16) {
            return false;
        }
    }
    return true;
}
static_assert(schedule_ok(), "4-wave MXFP8 load schedule violates its WAR / RAW / stage invariants");

struct Table {
    Ev at[MMAS];
    int p1;
    int p2;
};
constexpr Table make_table() {
    Table t{{}, P1, P2};
    for (int p = 0; p < MMAS; p++) {
        t.at[p] = load_at(p);
    }
    return t;
}
constexpr Table TABLE = make_table();

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool MC = false, typename... TAB>
__global__ KITTENS_CLUSTER_DIMS((MC ? CLUSTER : split_dim(EPILOGUE, 1)), (MC ? CLUSTER : split_dim(EPILOGUE, 1)),
                                (MC ? 1 : split_dim(EPILOGUE, SPLIT_CLUSTER)))
__launch_bounds__(THREADS, 1)
__attribute__((amdgpu_waves_per_eu(1, 1)))
void w4_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                    const void *bias, void *aux, float alpha, float beta, int M, int N, int K, int split,
                    TAB... tab) {
    constexpr bool A_MN = !TRANSA;
    constexpr bool B_MN = TRANSB;
    constexpr bool SKC  = !STRICT_ISA && EPILOGUE == GemmEpilogue::SPLIT_K;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    static_assert(!MC || !SKC);
    const int slices = split_count(split);
    static_assert(stage_bytes<float>(TILE, TILE) <= LDS, "float staging of the 256x256 tile fits the LDS");
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    SliceCoord sk = SKC ? cluster_slice(kittens::ceil_div(M, TILE), kittens::ceil_div(N, TILE), slices)
                        : SliceCoord{workgroup_tile(), 0, false};
    if constexpr (sizeof...(TAB) != 0) {
        sk = group_slice<SKC, TILE, TILE, MC ? CLUSTER : 1>(slices, A, B, scale_A, scale_B, D, M, N, K, tab...);
    }
    TileCoord tc    = sk.tc;
    uint32_t a_mask = 0u;
    uint32_t b_mask = 0u;
    if constexpr (MC) {
        const int cx  = blockIdx.x % CLUSTER;
        const int cy  = blockIdx.y % CLUSTER;
        const int cgx = gridDim.x / CLUSTER;
        const int cgy = gridDim.y / CLUSTER;
        const TileCoord cc = sizeof...(TAB) != 0 ? sk.tc
                                                 : tile_of(blockIdx.x / CLUSTER +
                                                           cgx * (blockIdx.y / CLUSTER + cgy * blockIdx.z),
                                                           cgx, cgy, gridDim.z);
        tc = TileCoord{cc.m * CLUSTER + cx, cc.n * CLUSTER + cy, cc.z};
        const int in_x = std::min(kittens::ceil_div(M, TILE) - cc.m * CLUSTER, CLUSTER);
        const int in_y = std::min(kittens::ceil_div(N, TILE) - cc.n * CLUSTER, CLUSTER);
        if (in_y > 1) {
#pragma unroll
            for (int j = 0; j < CLUSTER; j++) {
                a_mask |= j < in_y ? 1u << (cx + CLUSTER * j) : 0u;
            }
        }
        if (in_x > 1) {
            b_mask = ((1u << in_x) - 1u) << (CLUSTER * cy);
        }
    }
    const int m_tile = tc.m;
    const int n_tile = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = SKC ? slices : gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int b0     = slice_block<SKC>(nb, z, splits);
        const int b1     = slice_block<SKC>(nb, z + 1, splits);
        k0 = b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == splits - 1 ? K % BLOCK_K : 0);
        if constexpr (!SKC) {
            D = static_cast<float *>(D) + size_t(z) * M * N;
        }
    }
    const int tiles_M = kittens::ceil_div(M, TILE);
    const int tiles_N = kittens::ceil_div(N, TILE);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_tail  = kz % BLOCK_K;
    const int k_head  = k_tail != 0 ? k_tail : BLOCK_K;
    const int k_h0    = k_tail != 0 ? k0 + (k_iters - 1) * BLOCK_K : k0;
    const int su      = MC ? 0 : stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if constexpr (SKC) {
        if (sk.idle) {
            cluster_rendezvous();
            return;
        }
    } else if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
        return;
    }

    const int lane = kittens::laneid();
    const int wid  = warpid_uniform();
    const int m0   = wid / 2 * (FR * 16);
    const int n0   = wid % 2 * (FR * 16);
    const int s    = lane % 16;
    const int h    = lane / 16;

    const bool is_b  = (wid & 1) != 0;
    const bool back  = k_tail != 0;
    const uint32_t mask = is_b ? b_mask : a_mask;
    auto make_part = [=](int part, int nparts, int kb0, int kh) {
        TdmPart t = make_tdm_part<TRANSA, TRANSB, TILE, TILE>(A, B, M, N, K, m_tile, n_tile, kb0, kh, lds0, is_b, part,
                                                            nparts, mask);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    auto make_sws = [=](int part, int ng, int kb0, int kg) {
        TdmPart t = make_tdm_sws<TILE, TILE>(scale_A, scale_B, M, N, m_tile, n_tile, kb0, lds0, is_b, part, ng, kg,
                                           mask);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    const TdmPart t_op = make_part(wid >> 1, 2, k0, BLOCK_K);
    const TdmPart t_sc = make_sws(wid >> 1, 1, k0, K_STEPS);

    kittens::rt_fl<FR * 16, FR * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);

    {
        const TdmPart t_h = wid < 2 ? make_part(0, 1, k_h0, k_head)
                                    : make_sws(0, K_STEPS, k_h0, kittens::ceil_div(k_head, K_STEP));
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
    if constexpr (MC) {
        if (wid == 0) {
            kittens::cluster::arrive();
        }
        kittens::cluster::wait();
        kittens::sched::compiler_fence();
    }
    tdm_block(t_op, t_sc, 1, 1, k_iters > 1, su, k_iters);
    kittens::sched::compiler_fence();

    uint32_t a_st[STAGES];
    uint32_t b_st[STAGES];
#pragma unroll
    for (int st = 0; st < STAGES; st++) {
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        a_st[st] = lds0 + (A_MN ? (8 * h + tr_row) * OP_LD + m0 + tr_col : (m0 + s) * OP_LD + 16 * h) + st * OP_STG;
        b_st[st] = lds0 + OFF_B + (B_MN ? (8 * h + tr_row) * OP_LD + n0 + tr_col : (n0 + s) * OP_LD + 16 * h) +
                   st * OP_STG;
        own_vgpr(a_st[st]);
        own_vgpr(b_st[st]);
    }
    uint32_t sa_base[2];
    uint32_t sb_base[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
        sa_base[e] = lds0 + OFF_SA + (m0 + lane) * 4 + e * 128;
        sb_base[e] = lds0 + OFF_SB + (n0 + lane) * 4 + e * 128;
        own_vgpr(sa_base[e]);
        own_vgpr(sb_base[e]);
    }

    rt_ring<FragT, 2 * FR> fa;
    rt_ring<FragT, FR + 4> fb;
    int sca[K_STEPS][FR / 2];
    int scb[K_STEPS][FR / 2];
    auto load_scales = [&](int st, int ks) {
#pragma unroll
        for (int p = 0; p < FR / 2; p++) {
            sca[ks][p] = *lds_ptr<int>(sa_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256);
            scb[ks][p] = *lds_ptr<int>(sb_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256);
        }
    };
    auto load = [&](auto P, auto PAR) {
        constexpr Ev ev   = load_at(decltype(P)::value);
        constexpr int par = decltype(PAR)::value;
        if constexpr (ev.kind == A_CUR) {
            load_frag<A_MN, OP_LD>(fa.template slot<FR + ev.idx>(), a_st[par], ev.idx, 1);
        } else if constexpr (ev.kind == B_CUR) {
            load_frag<B_MN, OP_LD>(fb.template slot<b_slot(1, ev.idx)>(), b_st[par], ev.idx, 1);
        } else if constexpr (ev.kind == A_NXT) {
            load_frag<A_MN, OP_LD>(fa.template slot<ev.idx>(), a_st[par ^ 1], ev.idx, 0);
        } else if constexpr (ev.kind == B_NXT) {
            load_frag<B_MN, OP_LD>(fb.template slot<ev.idx>(), b_st[par ^ 1], ev.idx, 0);
        } else if constexpr (ev.kind == SC_CUR) {
            load_scales(par, 1);
        } else if constexpr (ev.kind == SC_NXT) {
            load_scales(par ^ 1, 0);
        }
    };
    static_for<MMAS>([&](auto P) {
        constexpr int kind = load_at(decltype(P)::value).kind;
        if constexpr (kind == A_NXT || kind == B_NXT || kind == SC_NXT) {
            load(P, std::integral_constant<int, 1>{});
        }
    });
    kittens::sched::compiler_fence();

    pipelined_k_loop<MMAS, GUARD, 2, TABLE>(
        k_iters,
        [&](auto P, auto) {
            constexpr int p  = decltype(P)::value;
            constexpr int ks = p / W;
            constexpr int b  = p % W / FR;
            constexpr int a  = p % FR;
            kittens::mma_ABt_base_mx<FMT_A, FMT_B, a % 2, b % 2, false, (a + 1 < FR)>(
                acc.tiles[a][b], fa.template slot<ks * FR + a>(), fb.template slot<b_slot(ks, b)>(), acc.tiles[a][b],
                sca[ks][a / 2], scb[ks][b / 2]);
            kittens::sched::compiler_fence();
            if constexpr (MC) {
                if constexpr (p == CLUSTER_SIGNAL) {
                    if (wid == 0) {
                        kittens::cluster::arrive();
                    }
                }
            }
        },
        load,
        [&](auto PAR, int it) {
            if constexpr (MC) {
                kittens::cluster::wait();
                kittens::sched::compiler_fence();
            }
            tdm_block(t_op, t_sc, it + 2, decltype(PAR)::value, it + 2 < k_iters, su, k_iters);
        },
        [](auto) {},
        [&](auto Q) {
            constexpr int q  = decltype(Q)::value;
            constexpr int qk = q / W;
            keep_live(fb.template slot<b_slot(qk, q % W / FR)>());
            if constexpr (q % W >= W - FR) {
                keep_live(fa.template slot<qk * FR + q % FR>());
            }
        });

    const int row0  = m0 + 8 * h;
    const int col0  = n0 + s;
    const bool edge = (m_tile + 1) * TILE > M || (n_tile + 1) * TILE > N || M % 8 != 0;
    if constexpr (SKC) {
        kittens::sync::wait_tdm<0>();
        kittens::sync::wait_ds<0>();
        float *ws = static_cast<float *>(aux) + size_t(sk.tile) * (slices - 1) * (TILE * TILE);
        if (reduce_slices<FR, FR>(ws, tc.z, slices, acc)) {
            split_epilogue<TILE, TILE>(lds0, acc, row0, col0, edge, D, split_dtype(split), alpha, beta, M, N, m_tile,
                                     n_tile);
        }
        return;
    } else if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        float *d = static_cast<float *>(D) + size_t(n_tile) * TILE * M + size_t(m_tile) * TILE;
        store_partials<FR, FR>(d, acc, row0, col0, M, edge, M - m_tile * TILE, N - n_tile * TILE);
        return;
    }

    using StT =
        std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    staged_epilogue<TILE, TILE, FR, FR, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(
        lds0, acc, row0, col0, !TRANSA || alpha != 1.f, edge, static_cast<OutT *>(D), static_cast<const AuxT *>(bias),
        static_cast<AuxT *>(aux), alpha, beta, M, N, m_tile, n_tile);
}

static bool use_cluster(dim3 grid, int cu_count, int pitch_a, int pitch_b) {
    return !strict_device() && !reduced_cus(cu_count) && int(grid.x * grid.y) >= cu_count && grid.x >= CLUSTER &&
           grid.y >= CLUSTER && grid.z == 1 && pitch_a % CLUSTER_PITCH == 0 && pitch_b % CLUSTER_PITCH == 0;
}

}  // namespace w4

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int BM = 256, int BN = 256, typename... TAB>
static void launch_gemm(const MXFP8GemmArgs &args, void *d, int splits, void *aux, bool cluster = false,
                        const TAB &...tab) {
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    constexpr bool GROUPED = sizeof...(TAB) != 0;
    const int tiles = unit_count(kittens::ceil_div(args.M, BM) * kittens::ceil_div(args.N, BN), tab...);
    const int split = split_arg(splits, args.out_dtype);
    const dim3 grid = cluster   ? dim3(kittens::ceil_div(tiles, SPLIT_CLUSTER / splits), 1, SPLIT_CLUSTER)
                      : GROUPED ? dim3(tiles)
                                : dim3(kittens::ceil_div(args.M, BM), kittens::ceil_div(args.N, BN), splits);
    auto launch = [&](auto kernel, dim3 g, int lds, bool multicast) {
        *args.info = {nullptr, BM, BN, splits, false, multicast, unit_spread(tab...)};
        launch_kernel(kernel, g, THREADS, lds, args.stream, static_cast<const uint8_t *>(args.A),
                      static_cast<const uint8_t *>(args.B), static_cast<const uint8_t *>(args.scale_A),
                      static_cast<const uint8_t *>(args.scale_B), d, args.bias, aux, args.alpha, args.beta, args.M,
                      args.N, args.K, split, tab...);
    };
    if constexpr (BM == w4::TILE && BN == w4::TILE) {
        if constexpr (!STRICT_ISA && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && GROUPED) {
            if (unit_cluster(tab...) > 1) {
                launch(w4::w4_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, true,
                                          TAB...>,
                       dim3(tiles * w4::CLUSTER, w4::CLUSTER), w4::LDS, true);
                return;
            }
        }
        if constexpr (!STRICT_ISA && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && !GROUPED) {
            if (w4::use_cluster(grid, args.cu_count, TRANSA ? args.K : args.M, TRANSB ? args.N : args.K)) {
                launch(w4::w4_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, true>,
                       dim3(kittens::ceil_div(int(grid.x), w4::CLUSTER) * w4::CLUSTER,
                            kittens::ceil_div(int(grid.y), w4::CLUSTER) * w4::CLUSTER, 1),
                       w4::LDS, true);
                return;
            }
        }
        launch(w4::w4_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, false, TAB...>,
               grid, w4::LDS, false);
    } else {
        constexpr int FM = BM / 32;
        constexpr int FN = BN / 32;
        launch(w4tm_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, TAB...>, grid,
               W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>::LDS, false);
    }
}

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, bool ACCUMULATE, typename... TAB>
static bool dispatch_gemm(const MXFP8GemmArgs &args, const GemmPlan &plan, const TAB &...tab) {
    auto launch = [&](auto epi, auto out, auto aux) {
        constexpr GemmEpilogue EPI = decltype(epi)::value;
        using OutT                 = decltype(out);
        using AuxT                 = decltype(aux);
        launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, EPI, ACCUMULATE, OutT, AuxT>(args, args.C, 1, args.aux_gelu);
        return true;
    };
    using Epi = GemmEpilogue;
    switch (plan.epilogue) {
    case Epi::DEFAULT: {
        auto tile = [&](auto BM, auto BN) {
            constexpr int bm = decltype(BM)::value;
            constexpr int bn = decltype(BN)::value;
            if (plan.splits > 1 && strict_device()) {
                launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, Epi::SPLIT_K, false, float, float, bm, bn>(
                    args, plan.workspace, plan.splits, nullptr);
                launch_reduce(args, plan.workspace, plan.splits);
                return true;
            }
            const size_t tiles = unit_count(kittens::ceil_div(args.M, bm) * kittens::ceil_div(args.N, bn), tab...);
            const size_t parts = tiles * (plan.splits - 1) * bm * bn * sizeof(float);
            if (plan.splits > 1 && SPLIT_CLUSTER % plan.splits == 0 && parts <= plan.workspace_size) {
                launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, Epi::SPLIT_K, false, float, float, bm, bn>(
                    args, args.C, plan.splits, plan.workspace, true, tab...);
                return true;
            }
            return with_out_type(args.out_dtype, [&](auto out) {
                using OutT = decltype(out);
                launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, Epi::DEFAULT, ACCUMULATE, OutT, OutT, bm, bn>(
                    args, args.C, 1, args.aux_gelu, false, tab...);
                return true;
            });
        };
        using I = std::integral_constant<int, 256>;
        using H = std::integral_constant<int, 128>;
        return plan.bn == 256 ? tile(I{}, I{}) : plan.bm == 256 ? tile(I{}, H{}) : tile(H{}, H{});
    }
    case Epi::BIAS:
        if constexpr (TRANSA || !ACCUMULATE) {
            return with_out_type(args.out_dtype, [&](auto out) {
                using OutT = decltype(out);
                if (args.bias_dtype == args.out_dtype) {
                    return launch(std::integral_constant<Epi, Epi::BIAS>{}, OutT{}, OutT{});
                }
                if (std::is_same_v<OutT, float> && args.bias_dtype == KITTENS_BFLOAT16) {
                    return launch(std::integral_constant<Epi, Epi::BIAS>{}, float{}, __bf16{});
                }
                return kittens_decline(args, "bias dtype must be the output dtype (or bf16 for fp32 output)");
            });
        }
        return kittens_decline(args, "bias with accumulate is TN only");
    case Epi::GELU_AUX:
        if constexpr (TRANSA && !ACCUMULATE) {
            if (args.aux_dtype != KITTENS_BFLOAT16) {
                return kittens_decline(args, "GELU aux dtype must be bf16");
            }
            return with_out_type(args.out_dtype, [&](auto out) {
                return launch(std::integral_constant<Epi, Epi::GELU_AUX>{}, out, __bf16{});
            });
        }
        return kittens_decline(args, "GELU epilogue is TN only, no accumulate");
    case Epi::GELU_AUX_BIAS:
        if constexpr (TRANSA && !ACCUMULATE) {
            return with_out_type(args.out_dtype, [&](auto out) {
                using OutT  = decltype(out);
                using BiasT = std::conditional_t<std::is_same_v<OutT, float>, __bf16, OutT>;
                if (args.bias_dtype != (std::is_same_v<OutT, float> ? KITTENS_BFLOAT16 : args.out_dtype)) {
                    return kittens_decline(args, "GELU bias dtype must be the output dtype (bf16 for fp32 output)");
                }
                return launch(std::integral_constant<Epi, Epi::GELU_AUX_BIAS>{}, OutT{}, BiasT{});
            });
        }
        return kittens_decline(args, "GELU epilogue is TN only, no accumulate");
    default:
        return kittens_decline(args, "unsupported epilogue");
    }
}

template <bool TRANSA, bool TRANSB>
static bool mxfp8_gemm_impl(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    const bool accumulate = args.beta != 0.f;
    const bool a_e5m2     = args.a_dtype == KITTENS_FP8E5M2;
    const bool b_e5m2     = args.b_dtype == KITTENS_FP8E5M2;
    bool ok = false;
    KITTENS_BOOL_SWITCH(a_e5m2, FMT_A,
        KITTENS_BOOL_SWITCH(b_e5m2, FMT_B,
            KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
                ok = dispatch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE>(args, plan);
    ))) // NOLINT(*)
    return ok;
}

template <bool TRANSA, bool TRANSB, bool RAGGED_K>
static bool grouped_gemm_impl(const MXFP8GemmArgs &args, const GemmPlan &plan, const GroupTab<RAGGED_K> &tab) {
    const bool accumulate = args.beta != 0.f;
    const bool b_e5m2     = args.b_dtype == KITTENS_FP8E5M2;
    bool ok = false;
    KITTENS_BOOL_SWITCH(b_e5m2, FMT_B,
        KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
            if constexpr ((!FMT_B || !TRANSA) && (!ACCUMULATE || RAGGED_K)) {
                ok = dispatch_gemm<TRANSA, TRANSB, false, FMT_B, ACCUMULATE>(args, plan, tab);
            } else {
                ok = kittens_decline(args, "grouped MXFP8: E5M2 B is NN / NT only and accumulate is NT only");
            }
    )) // NOLINT(*)
    return ok;
}

template <bool RAGGED_K>
static bool grouped_gemm(const MXFP8GemmArgs &args, GroupTab<RAGGED_K> &tab) {
    const bool out_ok = args.out_dtype == KITTENS_FLOAT32 || args.out_dtype == KITTENS_FLOAT16 ||
                        args.out_dtype == KITTENS_BFLOAT16;
    if (!out_ok || args.a_dtype != KITTENS_FP8E4M3 ||
        (args.b_dtype != KITTENS_FP8E4M3 && args.b_dtype != KITTENS_FP8E5M2)) {
        return kittens_decline(args, "grouped MXFP8: A must be E4M3, B E4M3 / E5M2, the output fp32, fp16 or bf16");
    }
    if (args.transb != RAGGED_K || (args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.M % 4 != 0 ||
        args.N % 4 != 0) {
        return kittens_decline(args, "grouped MXFP8: TT layout, or M / N not a positive multiple of 4");
    }
    if (reduced_cus(args.cu_count)) {
        return kittens_decline(args, "grouped GEMM on a reduced CU count");
    }
    int k_min     = args.K;
    int k_all     = 0;
    int64_t n_sum = 0;
    for (int g = 0; g < tab.groups; g++) {
        const int n = RAGGED_K ? args.N : tab.dim[g];
        const int k = RAGGED_K ? tab.dim[g] : args.K;
        if (n <= 0 || n % 4 != 0 || k <= 0 || k % 32 != 0) {
            return kittens_decline(args, "grouped MXFP8: group rows must be a multiple of 4 (32 along K)");
        }
        if (tab.a[g] == nullptr || tab.b[g] == nullptr || tab.scale_a[g] == nullptr || tab.scale_b[g] == nullptr ||
            tab.d[g] == nullptr || !aligned16(tab.a[g], tab.b[g], tab.scale_a[g], tab.scale_b[g], tab.d[g])) {
            return kittens_decline(args, "operand, scale and output pointers must be non-null and 16-byte aligned");
        }
        k_min = std::min(k_min, k);
        k_all |= k;
        n_sum += n;
    }
    if (n_sum > INT32_MAX) {
        return kittens_decline(args, "grouped GEMM extent exceeds int");
    }
    GemmPlan plan;
    if (!plan_gemm(args, &plan)) {
        return false;
    }
    const SplitRule &rule = strict_device() ? NO_SPLIT : MX_SPLIT1;
    if (k_all % K_STEP != 0) {
        plan_tile(W4_TILE, rule, args.M, int(n_sum), k_min, args.cu_count, &plan);
    } else {
        plan_tile(MX_TILES, rule, args.M, int(n_sum), k_min, args.cu_count, &plan);
    }
    const int64_t units = seat_groups<RAGGED_K>(tab, args.M, args.N, plan, 1);
    if (units > INT32_MAX) {
        return kittens_decline(args, "grouped GEMM extent exceeds int");
    }
    const int rows = kittens::ceil_div(args.M, w4::TILE);
    if (plan.splits == 1 && plan.bn == w4::TILE && args.beta == 0.f &&
        w4::use_cluster(dim3(rows, int(units) / rows), args.cu_count, args.transa ? args.K : args.M,
                        args.transb ? args.N : args.K)) {
        seat_groups<RAGGED_K>(tab, args.M, args.N, plan, w4::CLUSTER);
    }
    tab.spread = RAGGED_K && spread_groups(tab, plan, args.cu_count);
    if constexpr (RAGGED_K) {
        return grouped_gemm_impl<false, true>(args, plan, tab);
    } else {
        return args.transa ? grouped_gemm_impl<true, false>(args, plan, tab)
                           : grouped_gemm_impl<false, false>(args, plan, tab);
    }
}

template <bool RAGGED_K, typename Args>
static bool grouped_entry(const Args &args, void *const *d_array, const int *dim_array, int M, int N, int K,
                          bool transa, bool accumulate) {
    KittensGemmInfo local;
    KittensGemmInfo *info = args.info != nullptr ? args.info : &local;
    *info                 = KittensGemmInfo{};
    GroupTab<RAGGED_K> tab{};
    for (int g = 0; g < args.num_experts; g++) {
        if (dim_array[g] == 0 && (!RAGGED_K || accumulate)) {
            continue;
        }
        if (tab.groups == MAX_GROUPS) {
            info->decline = "more groups than the grouped GEMM table holds";
            return false;
        }
        const int i    = tab.groups++;
        tab.a[i]       = static_cast<const uint8_t *>(args.A_array[g]);
        tab.b[i]       = static_cast<const uint8_t *>(args.B_array[g]);
        tab.scale_a[i] = static_cast<const uint8_t *>(args.scale_A_array[g]);
        tab.scale_b[i] = static_cast<const uint8_t *>(args.scale_B_array[g]);
        tab.d[i]       = d_array[g];
        tab.dim[i]     = dim_array[g];
    }
    if (tab.groups == 0) {
        return true;
    }
    const int cu_count = args.cu_count > 0 ? args.cu_count : transformer_engine::cuda::sm_count();
    return grouped_gemm(
        MXFP8GemmArgs{nullptr, nullptr, nullptr, nullptr, nullptr, M, RAGGED_K ? N : tab.dim[0],
                      RAGGED_K ? tab.dim[0] : K, transa, RAGGED_K, args.a_dtype, args.b_dtype, nullptr, 0, nullptr,
                      args.out_dtype, 0, false, 1.f, accumulate ? 1.f : 0.f, cu_count, args.workspace,
                      args.workspace_size, args.stream, info},
        tab);
}

class MXFP8GemmCdna5 final : public MXFP8GemmBackend {
 public:
    bool gemm(const MXFP8GemmArgs &args) override {
        auto fp8 = [](int dtype) { return dtype == KITTENS_FP8E4M3 || dtype == KITTENS_FP8E5M2; };
        const bool out_ok = args.out_dtype == KITTENS_FLOAT32 || args.out_dtype == KITTENS_FLOAT16 ||
                            args.out_dtype == KITTENS_BFLOAT16;
        if (!out_ok || !fp8(args.a_dtype) || !fp8(args.b_dtype)) {
            return kittens_decline(args, "operands must be FP8 E4M3 / E5M2 and the output fp32, fp16 or bf16");
        }
        if ((args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.K <= 0) {
            return kittens_decline(args, "TT layout or empty dimension");
        }
        if (args.M % 4 != 0 || args.N % 4 != 0 || args.K % 32 != 0) {
            return kittens_decline(args, "M and N must be multiples of 4 and K a multiple of 32");
        }
        if (args.grad && (args.bias != nullptr || args.aux_gelu != nullptr)) {
            return kittens_decline(args, "grad epilogues (bias-grad, DGELU) are not implemented for MXFP8");
        }
        if (!aligned16(args.A, args.B, args.C, args.scale_A, args.scale_B, args.bias, args.aux_gelu)) {
            return kittens_decline(args, "operand, scale, output, bias and aux pointers must be 16-byte aligned");
        }
        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            const SplitRule &rule = strict_device() ? MX_SPLIT : reduced_cus(args.cu_count) ? NO_SPLIT : MX_SPLIT1;
            if (args.K % K_STEP != 0) {
                plan_tile(W4_TILE, rule, args.M, args.N, args.K, args.cu_count, &plan);
            } else {
                plan_tile(MX_TILES, rule, args.M, args.N, args.K, args.cu_count, &plan);
            }
        }
        return args.transa && !args.transb ? mxfp8_gemm_impl<true, false>(args, plan)
               : args.transb               ? mxfp8_gemm_impl<false, true>(args, plan)
                                           : mxfp8_gemm_impl<false, false>(args, plan);
    }

    bool grouped_gemm(const MXFP8GroupedGemmArgs &args) override {
        return grouped_entry<false>(args, args.C_array, args.N_array, args.M, 0, args.K, args.transa, false);
    }

    bool grouped_wgrad(const MXFP8WgradArgs &args) override {
        return grouped_entry<true>(args, args.D_array, args.M_array, args.N, args.K, 0, false, args.accumulate);
    }
};

}  // namespace te_kittens::cdna5::mxfp8

MXFP8GemmBackend *MXFP8GemmBackend::get_cdna5() {
    static te_kittens::cdna5::mxfp8::MXFP8GemmCdna5 impl;
    return &impl;
}
