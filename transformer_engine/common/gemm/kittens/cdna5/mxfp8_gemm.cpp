/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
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

constexpr int op_stage(int rows) { return BLOCK_K * (rows + 16); }
constexpr int sc_stage(int rows) { return SC_K * (rows + 32); }
constexpr int lds_bytes(int bm, int bn) { return STAGES * (op_stage(bm) + op_stage(bn) + sc_stage(bm) + sc_stage(bn)); }
constexpr TileModel MX_TILES[] = {{256, 256, 1, 8, 1.627, 1.944, 5.47},
                                  {256, 128, 1, 4, 0.996, 1.840, 5.58},
                                  {128, 128, 1, 8, 0.904, 1.030, 5.00}};
constexpr TileCosts MX_COSTS   = {0., 4.0e-4, 4.00, 0};
constexpr int MX_SPLITS[]      = {1, 2, 3, 4, 6, 8};
constexpr double MX_SW0        = 3.00;
constexpr double MX_SW1        = 7.00;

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

using kittens::mma_ABt_base_mx;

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
__device__ __forceinline__ TdmPart make_tdm_part(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A,
                                                 const uint8_t *scale_B, int M, int N, int K, int m_tile, int n_tile,
                                                 int k0, int k_head, uint32_t lds0, bool is_b, bool scales,
                                                 int part, int nparts) {
    constexpr int OFF_B  = STAGES * op_stage(BM);
    constexpr int OFF_SA = OFF_B + STAGES * op_stage(BN);
    TdmPart t;
    const bool mn    = is_b ? TRANSB : !TRANSA;
    const bool perm  = mn && !scales;
    const int tile   = is_b ? n_tile : m_tile;
    const int t_rows = is_b ? BN : BM;
    const uint32_t dsize   = scales && !mn && K % 128 != 0 ? 0 : 2;
    const uint32_t rows    = is_b ? N : M;
    const int rem          = int(rows) - tile * t_rows;
    const uint32_t ld      = scales ? (K / 32 + 3) / 4 * 4 : K;
    const uint32_t k_bytes = scales ? SC_K : BLOCK_K;
    const uint32_t k_shift = (mn || scales ? 5 : 0) + (mn ? 0 : dsize);
    const int q_rows       = (mn ? (scales ? SC_K : BLOCK_K) : t_rows) / nparts;
    const int r0           = part * q_rows;
    const uint32_t lds_row = mn ? t_rows + (scales ? 32 : 16) : (scales ? SC_K : OP_LD);
    const uint64_t gl_row  = mn ? rows : ld;
    const uint32_t pad_int = __builtin_ctz(mn ? t_rows : BLOCK_K) - 3;
    t.step  = mn ? uint64_t(k_bytes) * rows : k_bytes;
    t.stage = scales ? sc_stage(t_rows) : op_stage(t_rows);
    t.lds   = lds0 + (scales ? OFF_SA + is_b * STAGES * sc_stage(BM) : is_b * OFF_B) + r0 * lds_row;
    const size_t k_off = scales ? k0 / 32 : k0;
    const uint8_t *src = (is_b ? (scales ? scale_B : B) : (scales ? scale_A : A)) +
                         (mn ? size_t(tile) * t_rows + k_off * rows : size_t(tile) * t_rows * ld + k_off) +
                         size_t(r0) * gl_row;
    t.src   = reinterpret_cast<uint64_t>(src);
    t.gaddr = t.src - t.step * (BLOCK_K - k_head) / BLOCK_K;
    const uint32_t flags = dsize << 16 | (scales && !mn ? 0 : 1u << 20 | pad_int << 22 | (scales ? 7u : 3u) << 25);
    const uint32_t tile0   = (mn ? t_rows : k_bytes) >> dsize;
    const uint32_t tile1   = mn ? (scales ? q_rows : 8) : q_rows;
    const uint32_t tile4   = perm ? q_rows / 32 : 0;
    const uint32_t dim23   = perm ? 2 : 0;
    const uint64_t stride0 = (mn ? rows : ld) >> dsize;
    const uint64_t stride1 = perm ? 4ull * rows : 0;
    const uint64_t stride2 = perm ? 2ull * rows : 0;
    const uint64_t stride3 = perm ? 8ull * rows : 0;
    t.g2 = {dim23, dim23, uint32_t(stride2), uint32_t(stride2 >> 32) | dim23 << 16};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        const int kq      = (full ? BLOCK_K : k_head) >> k_shift;
        const int left    = mn ? kq - (scales ? r0 : r0 / 32) : rem - r0;
        const bool valid  = left > 0;
        const uint32_t lv = valid ? uint32_t(left) : 0u;
        const uint32_t dim0 = mn ? uint32_t(rem) / 4 : uint32_t(kq);
        const uint32_t dim1 = mn ? (scales ? lv : 8u) : lv;
        const uint32_t dim4 = perm ? lv : 0u;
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

__device__ __forceinline__ void tdm_block(const TdmPart &op, const TdmPart &sc, int blk, int st, bool pred, int su,
                                          int k_iters) {
    const uint64_t pb = pred ? uint64_t(stagger_k(blk, su, k_iters)) : 0;
    tdm_load(pred ? op.cnt[1] : 0u, op.lds + st * op.stage, op.gaddr + pb * op.step, op.g1[1], op.g2, op.g3[1]);
    tdm_load(pred ? sc.cnt[1] : 0u, sc.lds + st * sc.stage, sc.gaddr + pb * sc.step, sc.g1[1], sc.g2, sc.g3[1]);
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
    static constexpr int EPI = BN * (BM * int(sizeof(StT)) + 16);
    static constexpr int PARK = ((OPS > EPI ? OPS : EPI) + 15) / 16 * 16;
    static constexpr int LDS  = PARK + 48;
    static_assert(LDS <= CU_LDS_BYTES);
};

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int FM, int FN>
__global__ __cluster_dims__(0, 0, 0) __launch_bounds__(THREADS, 1) __attribute__((amdgpu_waves_per_eu(1, 1)))
void w4tm_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                      const void *bias, void *aux, float alpha, float beta, int M, int N, int K) {
    using CFG = W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>;
    using S   = typename CFG::S;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    constexpr int BM     = CFG::BM;
    constexpr int BN     = CFG::BN;
    constexpr int W      = S::W;
    constexpr int NA     = S::NA;
    constexpr int A_LD   = TRANSA ? OP_LD : BM + 16;
    constexpr int B_LD   = TRANSB ? BN + 16 : OP_LD;
    constexpr int OFF_B  = STAGES * op_stage(BM);
    constexpr int OFF_SA = OFF_B + STAGES * op_stage(BN);
    constexpr int OFF_SB = OFF_SA + STAGES * sc_stage(BM);
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    const TileCoord tc = workgroup_tile();
    const int m_tile = tc.m;
    const int n_tile = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int kh     = K % BLOCK_K;
        const int b0     = nb * z / splits;
        const int b1     = nb * (z + 1) / splits;
        k0 = z == 0 ? 0 : kh + b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == 0 ? kh : 0);
    }
    const int tiles_M = kittens::ceil_div(M, BM);
    const int tiles_N = kittens::ceil_div(N, BN);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_head  = kz % BLOCK_K ? kz % BLOCK_K : BLOCK_K;
    const int su      = stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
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
    const uint32_t sa_lane = lds0 + OFF_SA + (TRANSA ? (m0 + lane) * SC_K : tr_row * (BM + 32) + m0 + 16 * h + tr_col);
    const uint32_t sb_lane = lds0 + OFF_SB + (TRANSB ? tr_row * (BN + 32) + n0 + 16 * h + tr_col : (n0 + lane) * SC_K);

    auto make_part = [&](bool is_b, bool scales, int part, int nparts) {
        return make_tdm_part<TRANSA, TRANSB, BM, BN>(A, B, scale_A, scale_B, M, N, K, m_tile, n_tile, k0, k_head, lds0,
                                                     is_b, scales, part, nparts);
    };
    {
        const TdmPart t_h = make_part((wid & 1) != 0, wid >= 2, 0, 1);
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sched::compiler_fence();
    const TdmPart t_op = make_part((wid & 1) != 0, false, wid >> 1, 2);
    const TdmPart t_sc = make_part((wid & 1) != 0, true, wid >> 1, 2);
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
            sca[sp][p] = TRANSA ? *lds_ptr<kittens::i32x2>(sa_st[st] + p * 32 * SC_K)
                                : load_tr8(sa_st[st] + p * 32);
        }
#pragma unroll
        for (int p = 0; p < FN / 2; p++) {
            scb[sp][p] = TRANSB ? load_tr8(sb_st[st] + p * 32)
                                : *lds_ptr<kittens::i32x2>(sb_st[st] + p * 32 * SC_K);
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
    void *ep_d     = reinterpret_cast<void *>(uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(ep1[2]))) << 32 |
                                              uint32_t(__builtin_amdgcn_readfirstlane(ep1[1])));
    const bool edge = (em + 1) * BM > eM || (en + 1) * BN > eN || eM % 8 != 0;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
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
constexpr int MMAS    = K_STEPS * FR * FR;
constexpr int P1      = 55;
constexpr int P2      = 79;
constexpr int GUARD   = 9;
constexpr int FIRST   = 14;
constexpr int OP_STG  = op_stage(256);
constexpr int SC_STG  = sc_stage(256);
constexpr int OFF_B   = STAGES * OP_STG;
constexpr int OFF_SA  = 2 * OFF_B;
constexpr int OFF_SB  = OFF_SA + STAGES * SC_STG;
constexpr int LDS     = lds_bytes(256, 256);
static_assert(FR * 16 * 2 == 256 && K_STEPS == 2 && OFF_SB + STAGES * SC_STG == LDS);

constexpr uint32_t E8M0_ONE_X4 = 0x7f7f7f7fu;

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
    const int ks = q / 64;
    return slot < 16 ? slot == ks * FR + q % FR : slot - 16 == b_slot(ks, q % 64 / FR);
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

__device__ __forceinline__ TdmPart make_tdm_sws(const uint8_t *scale_A, const uint8_t *scale_B, int M, int N,
                                                int m_tile, int n_tile, int k0, uint32_t lds0, bool is_b, int part,
                                                int ng, int sr, int kg = 2) {
    TdmPart t;
    const int tile   = is_b ? n_tile : m_tile;
    const int rem    = (is_b ? N : M) - tile * 256;
    const bool valid = part < 2 / ng && rem > 0;
    const int g      = valid ? part * ng : 0;
    t.step  = uint64_t(2) * uint64_t(sr) * 4;
    t.stage = SC_STG;
    t.lds   = lds0 + OFF_SA + (is_b ? STAGES * SC_STG : 0) + g * 256 * 4;
    t.src   = reinterpret_cast<uint64_t>((is_b ? scale_B : scale_A) + (size_t(k0 / 128 + g) * sr + size_t(tile) * 256) * 4);
    t.gaddr = t.src;
    const uint32_t dim0    = valid ? uint32_t(rem) * 4 : 0u;
    const uint32_t dim1    = uint32_t(std::min(ng, kg));
    const uint32_t tile0   = 256u * 4;
    const uint64_t stride0 = uint64_t(sr) * 4;
    t.g2 = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int full = 0; full < 2; full++) {
        t.g1[full]  = {0u, dim0 << 16, dim0 >> 16 | dim1 << 16, dim1 >> 16 | tile0 << 16, uint32_t(ng),
                       uint32_t(stride0), uint32_t(stride0 >> 32), 0u};
        t.g3[full]  = {0u, 0u, 0u, 0u};
        t.cnt[full] = valid ? 1u : 0u;
    }
    return t;
}

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT>
__global__ __launch_bounds__(THREADS, 1) __attribute__((amdgpu_waves_per_eu(1, 1)))
void w4_gemm_kernel(const uint8_t *A, const uint8_t *B, const uint8_t *scale_A, const uint8_t *scale_B, void *D,
                    const void *bias, void *aux, float alpha, float beta, int M, int N, int K, int sr_a, int sr_b) {
    constexpr bool A_MN = !TRANSA;
    constexpr bool B_MN = TRANSB;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    static_assert(256 * (256 * sizeof(float) + 16) <= LDS, "float staging of the 256x256 tile fits the LDS");
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));

    kittens::sched::lock_simd();

    const TileCoord tc = workgroup_tile();
    const int m_tile   = tc.m;
    const int n_tile   = tc.n;
    int k0 = 0;
    int kz = K;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = gridDim.z;
        const int z      = tc.z;
        const int nb     = K / BLOCK_K;
        const int b0     = nb * z / splits;
        const int b1     = nb * (z + 1) / splits;
        k0 = b0 * BLOCK_K;
        kz = (b1 - b0) * BLOCK_K + (z == splits - 1 ? K % BLOCK_K : 0);
        D  = static_cast<float *>(D) + size_t(z) * M * N;
    }
    const int tiles_M = kittens::ceil_div(M, 256);
    const int tiles_N = kittens::ceil_div(N, 256);
    const int k_iters = kittens::ceil_div(kz, BLOCK_K);
    const int k_tail  = kz % BLOCK_K;
    const int k_head  = k_tail != 0 ? k_tail : BLOCK_K;
    const int k_h0    = k_tail != 0 ? k0 + (k_iters - 1) * BLOCK_K : k0;
    const int su      = stagger_shift(K >= STAGGER_KEY_N_MIN_K ? n_tile : m_tile, k_iters);
    if (k_iters <= 0 || m_tile >= tiles_M || n_tile >= tiles_N) {
        return;
    }

    const int lane = kittens::laneid();
    const int wid  = warpid_uniform();
    const int m0   = wid / 2 * (FR * 16);
    const int n0   = wid % 2 * (FR * 16);
    const int s    = lane % 16;
    const int h    = lane / 16;

    const bool is_b  = (wid & 1) != 0;
    const int sr_w   = is_b ? sr_b : sr_a;
    const bool back  = k_tail != 0;
    auto make_part = [=](bool scales, int part, int nparts, int kb0, int kh) {
        TdmPart t = make_tdm_part<TRANSA, TRANSB, 256, 256>(A, B, scale_A, scale_B, M, N, K, m_tile, n_tile, kb0, kh,
                                                            lds0, is_b, scales, part, nparts);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    auto make_sws = [=](int part, int ng, int kb0, int kg) {
        TdmPart t = make_tdm_sws(scale_A, scale_B, M, N, m_tile, n_tile, kb0, lds0, is_b, part, ng, sr_w, kg);
        t.gaddr = t.src - (back ? t.step : 0);
        return t;
    };
    const bool sc_cw   = (wid & 1) ? B_MN : A_MN;
    const TdmPart t_op = make_part(false, wid >> 1, 2, k0, BLOCK_K);
    const TdmPart t_sc = sc_cw ? make_part(true, wid >> 1, 2, k0, BLOCK_K) : make_sws(wid >> 1, 1, k0, 2);

    kittens::rt_fl<FR * 16, FR * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);

    {
        const TdmPart t_h = wid < 2 ? make_part(false, 0, 1, k_h0, k_head)
                            : sc_cw  ? make_part(true, 0, 1, k_h0, k_head)
                                     : make_sws(0, 2, k_h0, (k_head + 127) / 128);
        tdm_load(t_h.cnt[0], t_h.lds, t_h.src, t_h.g1[0], t_h.g2, t_h.g3[0]);
    }
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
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
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        sa_base[e] = lds0 + OFF_SA + (A_MN ? tr_row * (256 + 32) + m0 + 16 * h + tr_col : (m0 + lane) * 4 + e * 128);
        sb_base[e] = lds0 + OFF_SB + (B_MN ? tr_row * (256 + 32) + n0 + 16 * h + tr_col : (n0 + lane) * 4 + e * 128);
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
            if constexpr (A_MN) {
                sca[ks][p] = load_tr8(sa_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                sca[ks][p] = *lds_ptr<int>(sa_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256);
            }
            if constexpr (B_MN) {
                scb[ks][p] = load_tr8(sb_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                scb[ks][p] = *lds_ptr<int>(sb_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256);
            }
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
            constexpr int ks = p / 64;
            constexpr int b  = p % 64 / FR;
            constexpr int a  = p % FR;
            mma_ABt_base_mx<FMT_A, FMT_B, a % 2, b % 2, false, (a + 1 < FR)>(
                acc.tiles[a][b], fa.template slot<ks * FR + a>(), fb.template slot<b_slot(ks, b)>(), acc.tiles[a][b],
                sca[ks][a / 2], scb[ks][b / 2]);
            kittens::sched::compiler_fence();
        },
        load,
        [&](auto PAR, int it) { tdm_block(t_op, t_sc, it + 2, decltype(PAR)::value, it + 2 < k_iters, su, k_iters); },
        [](auto) {},
        [&](auto Q) {
            constexpr int q  = decltype(Q)::value;
            constexpr int qk = q / 64;
            keep_live(fb.template slot<b_slot(qk, q % 64 / FR)>());
            if constexpr (q % 64 >= 64 - FR) {
                keep_live(fa.template slot<qk * FR + q % FR>());
            }
        });

    const int row0  = m0 + 8 * h;
    const int col0  = n0 + s;
    const bool edge = (m_tile + 1) * 256 > M || (n_tile + 1) * 256 > N || M % 8 != 0;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        float *d = static_cast<float *>(D) + size_t(n_tile) * 256 * M + size_t(m_tile) * 256;
        store_partials<FR, FR>(d, acc, row0, col0, M, edge, M - m_tile * 256, N - n_tile * 256);
        return;
    }

    using StT =
        std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    staged_epilogue<256, 256, FR, FR, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(
        lds0, acc, row0, col0, !TRANSA || alpha != 1.f, edge, static_cast<OutT *>(D), static_cast<const AuxT *>(bias),
        static_cast<AuxT *>(aux), alpha, beta, M, N, m_tile, n_tile);
}

__global__ void __launch_bounds__(256) swizzle_scales_kernel(const uint8_t *in_a, uint32_t *out_a, int rows_a,
                                                             int sr_a, const uint8_t *in_b, uint32_t *out_b,
                                                             int rows_b, int sr_b, int ld, int groups, int k32) {
    const bool zb     = blockIdx.z != 0;
    const uint8_t *in = zb ? in_b : in_a;
    uint32_t *out     = zb ? out_b : out_a;
    const int rows    = zb ? rows_b : rows_a;
    const int sr      = zb ? sr_b : sr_a;
    const int r0      = blockIdx.x * 64;
    const int g0      = blockIdx.y * 16;
    if (r0 >= sr) {
        return;
    }
    __shared__ uint32_t t[64][17];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = threadIdx.x + 256 * i;
        const int rr  = idx / 16;
        const int gg  = idx % 16;
        const int r   = r0 + rr;
        const int g   = g0 + gg;
        uint32_t v = E8M0_ONE_X4;
        if (r < rows && g < groups) {
            v = *reinterpret_cast<const uint32_t *>(in + size_t(r) * ld + 4 * g);
            const int valid = k32 - 4 * g;
            if (valid < 4) {
                const uint32_t keep = (1u << (8 * valid)) - 1u;
                v = (v & keep) | (E8M0_ONE_X4 & ~keep);
            }
        }
        t[rr][gg] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int idx = threadIdx.x + 256 * i;
        const int gg  = idx / 64;
        const int rr  = idx % 64;
        if (g0 + gg < groups && r0 + rr < sr) {
            out[size_t(g0 + gg) * sr + r0 + rr] = t[rr][gg];
        }
    }
}

}  // namespace w4

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, int BM = 256, int BN = 256>
static void launch_gemm(const MXFP8GemmArgs &args, void *d, int splits, const GemmPlan &plan) {
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    const dim3 grid(kittens::ceil_div(args.M, BM), kittens::ceil_div(args.N, BN), splits);
    const auto *a = static_cast<const uint8_t *>(args.A);
    const auto *b = static_cast<const uint8_t *>(args.B);
    if constexpr (BM == 256 && BN == 256) {
        launch_kernel(w4::w4_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT>, grid, w4::LDS,
                      args.stream, a, b, static_cast<const uint8_t *>(plan.scale_a),
                      static_cast<const uint8_t *>(plan.scale_b), d, args.bias, args.aux_gelu, args.alpha, args.beta,
                      args.M, args.N, args.K, plan.sr_a, plan.sr_b);
    } else {
        constexpr int FM = BM / 32;
        constexpr int FN = BN / 32;
        launch_kernel(w4tm_gemm_kernel<TRANSA, TRANSB, FMT_A, FMT_B, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN>, grid,
                      W4tmCfg<TRANSA, TRANSB, FM, FN, EPILOGUE, ACCUMULATE, OutT>::LDS, args.stream, a, b,
                      static_cast<const uint8_t *>(args.scale_A), static_cast<const uint8_t *>(args.scale_B), d,
                      args.bias, args.aux_gelu, args.alpha, args.beta, args.M, args.N, args.K);
    }
}

template <typename F>
static bool with_out_type(int dtype, F &&f) {
    switch (dtype) {
    case KITTENS_FLOAT32: return f(float{});
    case KITTENS_FLOAT16: return f(_Float16{});
    case KITTENS_BFLOAT16: return f(__bf16{});
    }
    return false;
}

template <bool TRANSA, bool TRANSB, int FMT_A, int FMT_B, bool ACCUMULATE>
static bool dispatch_gemm(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    auto launch = [&](auto epi, auto out, auto aux) {
        constexpr GemmEpilogue EPI = decltype(epi)::value;
        using OutT                 = decltype(out);
        using AuxT                 = decltype(aux);
        launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, EPI, ACCUMULATE, OutT, AuxT>(args, args.C, 1, plan);
        return true;
    };
    using Epi = GemmEpilogue;
    switch (plan.epilogue) {
    case Epi::DEFAULT: {
        auto tile = [&](auto BM, auto BN) {
            constexpr int bm = decltype(BM)::value;
            constexpr int bn = decltype(BN)::value;
            if (plan.splits > 1) {
                launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, Epi::SPLIT_K, false, float, float, bm, bn>(
                    args, plan.workspace, plan.splits, plan);
                launch_reduce(args, plan.workspace, plan.splits);
                return true;
            }
            return with_out_type(args.out_dtype, [&](auto out) {
                using OutT = decltype(out);
                launch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, Epi::DEFAULT, ACCUMULATE, OutT, OutT, bm, bn>(args, args.C, 1,
                                                                                                    plan);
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
                return std::is_same_v<OutT, float> && args.bias_dtype == KITTENS_BFLOAT16 &&
                       launch(std::integral_constant<Epi, Epi::BIAS>{}, float{}, __bf16{});
            });
        }
        return false;
    case Epi::GELU_AUX:
        if constexpr (TRANSA && !ACCUMULATE) {
            return args.aux_dtype == KITTENS_BFLOAT16 && with_out_type(args.out_dtype, [&](auto out) {
                return launch(std::integral_constant<Epi, Epi::GELU_AUX>{}, out, __bf16{});
            });
        }
        return false;
    case Epi::GELU_AUX_BIAS:
        if constexpr (TRANSA && !ACCUMULATE) {
            return with_out_type(args.out_dtype, [&](auto out) {
                using OutT  = decltype(out);
                using BiasT = std::conditional_t<std::is_same_v<OutT, float>, __bf16, OutT>;
                return args.bias_dtype == (std::is_same_v<OutT, float> ? KITTENS_BFLOAT16 : args.out_dtype) &&
                       launch(std::integral_constant<Epi, Epi::GELU_AUX_BIAS>{}, OutT{}, BiasT{});
            });
        }
        return false;
    default:
        return false;
    }
}

template <bool TRANSA, bool TRANSB>
static bool mxfp8_gemm_impl(const MXFP8GemmArgs &args, const GemmPlan &plan) {
    const bool accumulate = args.beta != 0.f;
    const bool a_fp8      = fp8_code(static_cast<KittensDType>(args.a_dtype)) != 0;
    const bool b_fp8      = fp8_code(static_cast<KittensDType>(args.b_dtype)) != 0;
    bool ok = false;
    KITTENS_BOOL_SWITCH(a_fp8, FMT_A,
        KITTENS_BOOL_SWITCH(b_fp8, FMT_B,
            KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
                ok = dispatch_gemm<TRANSA, TRANSB, FMT_A, FMT_B, ACCUMULATE>(args, plan);
    ))) // NOLINT(*)
    return ok;
}

static bool plan_w4_scales(const MXFP8GemmArgs &args, GemmPlan &plan, void **temp) {
    const bool a_k       = args.transa;
    const bool b_k       = !args.transb;
    const int k32        = args.K / 32;
    const int ld         = (k32 + 3) / 4 * 4;
    const int groups     = ld / 4;
    const int sr_a       = kittens::ceil_div(args.M, 128) * 128;
    const int sr_b       = kittens::ceil_div(args.N, 128) * 128;
    const size_t bytes_a = a_k ? (size_t(groups) * sr_a * 4 + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN : 0;
    const size_t need    = bytes_a + (b_k ? size_t(groups) * sr_b * 4 : 0);
    uint8_t *buf = nullptr;
    if (need > 0) {
        const size_t used = plan.splits > 1 ? size_t(plan.splits) * args.M * args.N * sizeof(float) : 0;
        if (plan.workspace_size >= used + need + WS_ALIGN) {
            buf = static_cast<uint8_t *>(plan.workspace) + (used + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN;
        } else if (hipMallocAsync(temp, need, args.stream) == hipSuccess) {
            buf = static_cast<uint8_t *>(*temp);
        } else {
            *temp = nullptr;
            return false;
        }
    }
    uint32_t *oa = reinterpret_cast<uint32_t *>(buf);
    uint32_t *ob = reinterpret_cast<uint32_t *>(buf + bytes_a);
    const auto *sa = static_cast<const uint8_t *>(args.scale_A);
    const auto *sb = static_cast<const uint8_t *>(args.scale_B);
    if (a_k && b_k) {
        hipLaunchKernelGGL(w4::swizzle_scales_kernel, dim3((std::max(sr_a, sr_b) + 63) / 64, (groups + 15) / 16, 2),
                           dim3(256), 0, args.stream, sa, oa, args.M, sr_a, sb, ob, args.N, sr_b, ld, groups, k32);
    } else if (a_k || b_k) {
        const uint8_t *src = a_k ? sa : sb;
        uint32_t *dst      = a_k ? oa : ob;
        const int rows     = a_k ? args.M : args.N;
        const int sr       = a_k ? sr_a : sr_b;
        hipLaunchKernelGGL(w4::swizzle_scales_kernel, dim3((sr + 63) / 64, (groups + 15) / 16, 1), dim3(256), 0,
                           args.stream, src, dst, rows, sr, src, dst, rows, sr, ld, groups, k32);
    }
    plan.scale_a = a_k ? static_cast<const void *>(oa) : args.scale_A;
    plan.scale_b = b_k ? static_cast<const void *>(ob) : args.scale_B;
    plan.sr_a    = a_k ? sr_a : 0;
    plan.sr_b    = b_k ? sr_b : 0;
    return true;
}

class MXFP8GemmCdna5 final : public MXFP8GemmBackend {
 public:
    bool gemm(const MXFP8GemmArgs &args) override {
        const bool out_ok = args.out_dtype == KITTENS_FLOAT32 || args.out_dtype == KITTENS_FLOAT16 ||
                            args.out_dtype == KITTENS_BFLOAT16;
        if (!out_ok || (args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.K <= 0 ||
            args.M % 4 != 0 || args.N % 4 != 0 || args.K % 32 != 0 ||
            (args.grad && (args.bias != nullptr || args.aux_gelu != nullptr)) ||
            !aligned16(args.A, args.B, args.C, args.scale_A, args.scale_B, args.bias, args.aux_gelu)) {
            return false;
        }
        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            const int swz_rows = (args.transa ? args.M : 0) + (!args.transb ? args.N : 0);
            const double swz   = swz_rows > 0 ? MX_SW0 + MX_SW1 * double(swz_rows) * args.K / 32 / 1e6 : 0.;
            plan_tile(MX_TILES, MX_SPLITS, MX_COSTS, BLOCK_K, swz, args.M, args.N, args.K, args.cu_count, &plan);
        }
        void *temp = nullptr;
        if (plan.bm == 256 && plan.bn == 256 && !plan_w4_scales(args, plan, &temp)) {
            return false;
        }
        const bool ok = args.transa && !args.transb ? mxfp8_gemm_impl<true, false>(args, plan)
                        : args.transb               ? mxfp8_gemm_impl<false, true>(args, plan)
                                                    : mxfp8_gemm_impl<false, false>(args, plan);
        if (temp != nullptr) {
            hipFreeAsync(temp, args.stream);
        }
        return ok;
    }

    bool grouped_gemm(const MXFP8GroupedGemmArgs &) override { return false; }
    bool grouped_wgrad(const MXFP8WgradArgs &) override { return false; }
};

}  // namespace te_kittens::cdna5::mxfp8

MXFP8GemmBackend *MXFP8GemmBackend::get_cdna5() {
    static te_kittens::cdna5::mxfp8::MXFP8GemmCdna5 impl;
    return &impl;
}
