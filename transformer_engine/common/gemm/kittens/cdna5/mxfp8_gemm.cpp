/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// MXFP8 (block-scaled FP8) GEMM for gfx1250: 4-wave kernels, TDM-filled LDS double buffer, scaled 16x16x128 WMMA.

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

// LDS stage of a ROWS-wide operand: MN-major [BLOCK_K][ROWS + 16] or K-major [ROWS][OP_LD], whichever is larger.
constexpr int op_stage(int rows) { return BLOCK_K * (rows + 16); }
constexpr int sc_stage(int rows) { return SC_K * (rows + 32); }
constexpr int lds_bytes(int bm, int bn) { return STAGES * (op_stage(bm) + op_stage(bn) + sc_stage(bm) + sc_stage(bn)); }
// Tiles: 256x256 runs w4 (every epilogue; the epilogue-fused GEMMs always run it), 256x128 / 128x128 run w4tm
// (DEFAULT / split-K partials). plan_tile picks the tile and split of DEFAULT GEMMs (TileModel; one workgroup per CU);
// 256x256 costs MX_SW0 + MX_SW1 x rows x K / 32 / 1e6 more for the in-call swizzle of compact K-major scales.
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

// One 16x128 operand fragment: MN-major with 8 x ds_load_tr8_b64 (one per 16 K rows), else 4 x ds_load_b128.
template <bool MN, int LD>
__device__ __forceinline__ void load_frag(FragT &dst, uint32_t base, int frag, int ks) {
    if constexpr (MN) {
        kittens::load_lds_f8_tr<LD>(dst, base + ks * K_STEP * LD + frag * 16);
    } else {
        const uint32_t addr = base + frag * 16 * LD + ks * K_STEP;
        kittens::u32x4 *d   = reinterpret_cast<kittens::u32x4 *>(dst.data);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            d[l] = *lds_ptr<kittens::u32x4>(addr + l * 32);
        }
    }
}

using kittens::mma_ABt_base_mx;  // SEL_*: lane half holding the e8m0 scales; REUSE_*: previous WMMA same A (B)
using kittens::sched::keep_live;  // empty register use: the next load cannot take these VGPRs (no wait on a WMMA)

// TDM load from prebuilt descriptor groups 1-3; count 0 is the NULL descriptor.
__device__ __forceinline__ void tdm_load(uint32_t count, uint32_t lds, uint64_t gaddr, const v8u32 &g1,
                                         const v4u32 &g2, const v4u32 &g3) {
    const v4u32 g0 = {count, lds, static_cast<uint32_t>(gaddr),
                      (static_cast<uint32_t>(gaddr >> 32) & 0x01FFFFFFu) | (2u << 30)};
    kittens::emit_tensor_load_to_lds(g0, g1, g2, g3);
}

// TDM descriptor groups 1-3 of one wave's part of an operand or scale tile: [0] head block, [1] full blocks.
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
        // Extent left from this part's origin along the split dimension (MN-major operand K: 32-row blocks).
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

// Logical K block blk >= 1 into stage st; !pred is the NULL descriptor (moves nothing).
__device__ __forceinline__ void tdm_block(const TdmPart &op, const TdmPart &sc, int blk, int st, bool pred, int su,
                                          int k_iters) {
    const uint64_t pb = pred ? uint64_t(stagger_k(blk, su, k_iters)) : 0;
    tdm_load(pred ? op.cnt[1] : 0u, op.lds + st * op.stage, op.gaddr + pb * op.step, op.g1[1], op.g2, op.g3[1]);
    tdm_load(pred ? sc.cnt[1] : 0u, sc.lds + st * sc.stage, sc.gaddr + pb * sc.step, sc.g1[1], sc.g2, sc.g3[1]);
}

// ---------------------------------------------------------------------------------------------------------------
// w4tm: 4-wave MXFP8 kernels for the tiles below 256x256 (256x128, 128x128), TN / NN / NT, compact (rowwise K-major /
// columnwise MN-major) scales as given. 2 x 2 waves of (16 FM) x (16 FN), a BM x BN LDS layout and TDM parts (wave w
// moves part w >> 1 of 2 of operand w & 1 and of its scale tile; head block: whole tiles on waves 0-3), 2 stages (P1:
// TDM of block it + 2 into the freed stage; P2: wait_tdm<2> + barrier, then the next block's scales and next-stage
// fragments), fragment ring of 2 K steps (128-K fp8 fragments), generated load schedule (LoadSched; MXFP8 WMMAs take
// 16 cycles: RAW >= 8 WMMAs, no load in the first 4 of a block, WAR guard 5). Scales: both K steps of a block per lane
// row in one i32x2, double-buffered by block parity in registers.
// The 128x128 B ring has 4 slots (one K step: 12 fragments instead of 16, keeps the low-256 VGPRs the WMMA scale
// operands need free under gfx1250-strict; WAR guard 4) and the searched schedule (build_search).
template <bool TRANSA, bool TRANSB, int FM, int FN, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT>
struct W4tmCfg {
    static constexpr int BM    = 32 * FM;
    static constexpr int BN    = 32 * FN;
    static constexpr bool T44  = FM == 4 && FN == 4;
    static constexpr int NBS   = T44 ? 4 : 2 * FN;
    static constexpr int GUARD = T44 ? 4 : 5;
    using S = LoadSched<FM, FN, K_STEPS, 2 * FM, NBS, 4, 8, GUARD>;
    static constexpr typename S::Table TB = T44 ? S::build_search() : S::build_fixed();
    static_assert(S::check(TB), "w4tm: generated load schedule violates its WAR / RAW / stage invariants");
    using StT = std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2, OutT, float>;
    static constexpr int OPS = lds_bytes(BM, BN);
    static constexpr int EPI = BN * (BM * int(sizeof(StT)) + 16);
    // PARK: 36 B of epilogue scalars kept in LDS across the K loop (beyond the stages and the epilogue staging)
    static constexpr int PARK = ((OPS > EPI ? OPS : EPI) + 15) / 16 * 16;
    static constexpr int LDS  = PARK + 48;
    static_assert(LDS <= 320 * 1024);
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
        // (D is offset by the split in the epilogue: keeps the D argument out of SGPRs across the K loop)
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
    // Head block first (its descriptor dies before the loop's are built: lower SGPR peak).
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
        kittens::sched::own_vgpr(a_st[st]);
        kittens::sched::own_vgpr(b_st[st]);
        kittens::sched::own_vgpr(sa_st[st]);
        kittens::sched::own_vgpr(sb_st[st]);
    }
    // Scales of a block: lane row word pair {K step 0, K step 1} per two fragments, parity-buffered.
    kittens::i32x2 sca[2][FM / 2];
    kittens::i32x2 scb[2][FN / 2];
    auto load_scales = [&](int sp, int st) {
#pragma unroll
        for (int p = 0; p < FM / 2; p++) {
            sca[sp][p] = TRANSA ? *lds_ptr<kittens::i32x2>(sa_st[st] + p * 32 * SC_K)
                                : kittens::load_lds_scale_tr(sa_st[st] + p * 32);
        }
#pragma unroll
        for (int p = 0; p < FN / 2; p++) {
            scb[sp][p] = TRANSB ? kittens::load_lds_scale_tr(sb_st[st] + p * 32)
                                : *lds_ptr<kittens::i32x2>(sb_st[st] + p * 32 * SC_K);
        }
    };

    kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);
    kittens::rt_ring<FragT, NA> fa;
    kittens::rt_ring<FragT, CFG::NBS> fb;
    // Load ev of the table into its slot, from stage st (st ^ 1 for next-stage loads).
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

    // Epilogue scalars parked in LDS (CFG::PARK, outside the stages and the epilogue staging) across the K loop, whose
    // TDM descriptors need the SGPRs (NN: both descriptor kinds; 2-6 SGPRs spilled to VGPR lanes otherwise); read
    // back after it (the loop's barriers order the write) and made scalar (kittens::uniform).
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
            load_scales(decltype(PAR)::value ^ 1, decltype(PAR)::value ^ 1);  // block it + 1 (its stage has landed)
            kittens::sched::compiler_fence();
        },
        [&](auto Q) {
            constexpr int q  = decltype(Q)::value;
            constexpr int qk = q / W;
            kittens::sched::keep_live(fb.template slot<S::slot_b(qk, q % W / FM) - NA>());
            if constexpr (q % W >= W - FM) {
                kittens::sched::keep_live(fa.template slot<S::slot_a(qk, q % FM)>());
            }
        });

    const int row0 = m0 + 8 * h;
    const int col0 = n0 + s;
    kittens::sched::compiler_fence();
    const v4i ep0  = *lds_ptr<v4i>(lds0 + CFG::PARK);
    const v4i ep1  = *lds_ptr<v4i>(lds0 + CFG::PARK + 16);
    const int eM   = kittens::uniform(ep0[0]);
    const int eN   = kittens::uniform(ep0[1]);
    const int em   = kittens::uniform(ep0[2]);
    const int en   = kittens::uniform(ep0[3]);
    void *ep_d     = reinterpret_cast<void *>(uint64_t(uint32_t(kittens::uniform(ep1[2]))) << 32 |
                                              uint32_t(kittens::uniform(ep1[1])));
    const bool edge = (em + 1) * BM > eM || (en + 1) * BN > eN || eM % 8 != 0;
    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int ez = kittens::uniform(ep1[0]);
        float *d     = static_cast<float *>(ep_d) + size_t(ez) * eM * eN + size_t(en) * BN * eM + size_t(em) * BM;
        store_partials<FM, FN>(d, acc, row0, col0, eM, edge, eM - em * BM, eN - en * BN);
    } else {
        const float e_alpha = __builtin_bit_cast(float, kittens::uniform(ep1[3]));
        const float e_beta  = __builtin_bit_cast(float, kittens::uniform(*lds_ptr<int>(lds0 + CFG::PARK + 32)));
        // TN plain (bf16 / fp16) staging with alpha != 1: alpha before the rounding (TN has no PLAIN_ALPHA epilogue;
        // NN / NT apply it in gemm_epilogue), as the 256x256 kernel. Uniform branch.
        staged_epilogue<BM, BN, FM, FN, typename CFG::StT, EPILOGUE, ACCUMULATE, OutT, AuxT, !TRANSA>(
            lds0, acc, row0, col0, TRANSA && e_alpha != 1.f, edge, static_cast<OutT *>(ep_d),
            static_cast<const AuxT *>(bias), static_cast<AuxT *>(aux), e_alpha, e_beta, eM, eN, em, en);
    }
}

// =====================================================================================================================
// w4: 4-wave MXFP8 256x256x256 kernel (hipBLASLt-style): 4 waves (one per SIMD, 1 WG/CU) x 128x128, the whole A K tile
// register-resident (16-slot ring) + a 12-slot B ring, 2 LDS stages; per tile 128 scaled WMMAs in B-outer runs of 8
// (B reuse). Barrier 1 at P1 (after the last read of the tile's stage) -> TDM of block j+2 into it; an LDS-quiet
// window; wait_tdm<2> + barrier 2 at P2 (only block j+2 still in flight: the TDM queue never drains); then the next
// tile's step-0 reads. Scales are group-major ([K/128][rows][4 B], the gfx1250 "pre-swizzled" layout): one contiguous
// 1 KB TDM run per wave and block (operand w & 1, 128-K group w >> 1). Compact K-major scales stream too slowly at 4
// waves (the TDM row requests of 8-byte scale rows), so they are swizzled in the call.
// =====================================================================================================================
namespace w4 {

constexpr int FR      = 8;                    // 16-row fragments per wave per operand
constexpr int MMAS    = K_STEPS * FR * FR;    // 128 WMMAs per 256-K tile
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

enum Kind { NONE, A_CUR, B_CUR, SC_CUR, A_NXT, B_NXT, SC_NXT };
struct Ev {
    int kind;
    int idx;
};

// B ring slot of fragment b in K step ks (step 0: b; step 1: b < 4 reuse step 0's slots, others 8..11).
constexpr int b_slot(int ks, int b) { return ks == 0 || b < 4 ? b : b + 4; }

// Load issued after WMMA p (ks = p / 64, b = p % 64 / 8, a = p % 8): phase 1 reads step 1 of this tile (stage of
// the tile), phase 3 reads step 0 and the step-0 scales of the next tile (other stage).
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

// Ring slot written by a load (-1: scales): 0..15 A (ks * 8 + a), 16..27 B.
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

// The LoadSched invariants (WAR GUARD, RAW 16, stage windows, FIRST) for this schedule's ring (b_slot) and scale loads.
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

// TDM descriptor of a group-major scale tile (a K-major operand's rowwise scales, swizzled in the call): source
// [K/128][sr][4 B] (sr >= rows), `ng` 128-K groups of the tile's 256 rows (1 KB contiguous per group) from group
// part * ng of the block (part >= 2 / ng: NULL). LDS per stage [2 groups][256 rows][4 B]. Rows beyond M / N are
// zero-filled, and so are groups >= kg (the partial K block: kg = its 128-K groups that exist; the bytes of a partial
// group beyond K are padding, E8M0 1.0 by the in-call swizzle).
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
    // Byte elements, no padding, no multicast mask.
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

// TN (both operands K-major), NN (A MN-major) or NT (A and B MN-major). K-major operands read group-major scales
// (sr_a / sr_b: row pitch (rows) of a group); MN-major ones read their compact columnwise scales ([K / 32][rows], TDM
// rows of 256 B, ds_load_tr8 scale loads); MN-major fragments always ds_load_tr8. Same schedule, barriers and TDM ring
// for every layout.
// Any K % 32 == 0: a partial K block (kz % 256 != 0, kz = this split's K) is logical block 0, loaded whole in the
// prologue with its K extent (the TDM zero-fills the rest of the 256-K block: zero data, zero or padding scales) from
// the END of the split's K range, so the full blocks 1 .. k_iters - 1 stay 256-aligned (128-K scale groups intact).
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
        // Split z: full blocks b0 .. b1 - 1; the last split also takes the partial block (splits <= K / 256).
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
    const int k_tail  = kz % BLOCK_K;  // != 0: logical block 0 = the partial block at k0 + (k_iters - 1) * 256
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

    // Wave w moves half w / 2 of A (even w) or B and group w / 2 of that operand's scales: two transfers per wave and
    // block, no role branch. Block 0: whole operand tiles (waves 0 / 1) and whole scale tiles (waves 2 / 3).
    // Full blocks: logical block it >= 1 is physical 256-K block stagger_k(it) - (k_tail != 0) from k0. (Lambdas
    // capture by value: by-reference captures put kernel arguments on the stack under gfx1250-strict.)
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
    const bool sc_cw   = (wid & 1) ? B_MN : A_MN;  // this wave's operand has compact columnwise scales
    const TdmPart t_op = make_part(false, wid >> 1, 2, k0, BLOCK_K);
    const TdmPart t_sc = sc_cw ? make_part(true, wid >> 1, 2, k0, BLOCK_K) : make_sws(wid >> 1, 1, k0, 2);

    kittens::rt_fl<FR * 16, FR * 16, kittens::col_l, kittens::rt_16x16_s> acc;
    kittens::zero(acc);

    {
        // Block 0 (the partial block if any: K extent k_head from k_h0, 128-K groups ceil(k_head / 128)).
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
        // K-major: row s, 16 K bytes at 16 * h; MN-major (tr8): K row 8 * h + tr_row, 8 bytes at tr_col
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        a_st[st] = lds0 + (A_MN ? (8 * h + tr_row) * OP_LD + m0 + tr_col : (m0 + s) * OP_LD + 16 * h) + st * OP_STG;
        b_st[st] = lds0 + OFF_B + (B_MN ? (8 * h + tr_row) * OP_LD + n0 + tr_col : (n0 + s) * OP_LD + 16 * h) +
                   st * OP_STG;
        kittens::sched::own_vgpr(a_st[st]);
        kittens::sched::own_vgpr(b_st[st]);
    }
    // Scale bases for row pairs p even / odd (+128 B): every scale load offset (stage, group 1024 B, 256 * (p / 2))
    // is a multiple of 256 B, so loads pair into ds_load_2addr_stride64_b32 with no address VALU.
    uint32_t sa_base[2];
    uint32_t sb_base[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
        // MN-major: columnwise scales [8 K groups][256 + 32], tr8 lane base (both K steps from one load)
        const int tr_row = (s & 3) + 4 * (s >> 3);
        const int tr_col = 8 * ((s >> 2) & 1);
        sa_base[e] = lds0 + OFF_SA + (A_MN ? tr_row * (256 + 32) + m0 + 16 * h + tr_col : (m0 + lane) * 4 + e * 128);
        sb_base[e] = lds0 + OFF_SB + (B_MN ? tr_row * (256 + 32) + n0 + 16 * h + tr_col : (n0 + lane) * 4 + e * 128);
        kittens::sched::own_vgpr(sa_base[e]);
        kittens::sched::own_vgpr(sb_base[e]);
    }

    kittens::rt_ring<FragT, 2 * FR> fa;
    kittens::rt_ring<FragT, FR + 4> fb;
    int sca[K_STEPS][FR / 2];
    int scb[K_STEPS][FR / 2];
    auto load_scales = [&](int st, int ks) {
#pragma unroll
        for (int p = 0; p < FR / 2; p++) {
            if constexpr (A_MN) {
                sca[ks][p] = kittens::load_lds_scale_tr(sa_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                sca[ks][p] = kittens::load_lds_scale_step(sa_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256, 0);
            }
            if constexpr (B_MN) {
                scb[ks][p] = kittens::load_lds_scale_tr(sb_base[0] + st * SC_STG + p * 32)[ks];
            } else {
                scb[ks][p] = kittens::load_lds_scale_step(sb_base[p % 2] + st * SC_STG + ks * 1024 + p / 2 * 256, 0);
            }
        }
    };
    // Load TB.at[p] (current stage par, next stage par ^ 1).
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
    // Prologue: step 0 of block 0 in phase 3's order (the loop head then merges equal s_wait_dscnt states).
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
            kittens::mma_mx_run_b<FMT_A, FMT_B, FR, a, b % 2>(acc.tiles[a][b], fa.template slot<ks * FR + a>(),
                                                              fb.template slot<b_slot(ks, b)>(), sca[ks][a / 2],
                                                              scb[ks][b / 2]);
            kittens::sched::compiler_fence();
        },
        load,
        [&](auto PAR, int it) { tdm_block(t_op, t_sc, it + 2, decltype(PAR)::value, it + 2 < k_iters, su, k_iters); },
        [](auto) {},
        [&](auto Q) {
            // B slots read by the last GUARD WMMAs; an A slot only after the last read of its K step (pinning all of
            // them spills).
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
    // Plain (bf16 / fp16) staging: alpha applied before the one rounding (no PLAIN_ALPHA epilogue); NN / NT always,
    // TN only for alpha != 1 (a uniform branch: the alpha == 1 loop is the unscaled one).
    staged_epilogue<256, 256, FR, FR, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(
        lds0, acc, row0, col0, !TRANSA || alpha != 1.f, edge, static_cast<OutT *>(D), static_cast<const AuxT *>(bias),
        static_cast<AuxT *>(aux), alpha, beta, M, N, m_tile, n_tile);
}

// Compact row-major scales [rows][ld] (ld = K/32 rounded up to 4) -> group-major [ld / 4][sr][4 B], both operands in
// one launch (blockIdx.z = operand); a block moves 64 rows x 16 groups through LDS (64-byte row reads, 256-byte group
// writes). Rows rows..sr-1 get E8M0 1.0 (never read: the GEMM's TDM zero-fills rows beyond M / N), and so do the
// padding bytes k32 .. ld - 1 of the last group (K % 128 != 0: the 4-wave kernel reads them against zero data, so
// they must not be NaN, whatever the compact tensor's padding holds).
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
        uint32_t v = 0x7f7f7f7fu;
        if (r < rows && g < groups) {
            v = *reinterpret_cast<const uint32_t *>(in + size_t(r) * ld + 4 * g);
            const int valid = k32 - 4 * g;  // scale bytes of this group inside K (>= 1)
            if (valid < 4) {
                const uint32_t keep = (1u << (8 * valid)) - 1u;
                v = (v & keep) | (0x7f7f7f7fu & ~keep);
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

// 256x256: w4 (TN / NN / NT, DEFAULT / SPLIT_K / BIAS / GELU; K-major scales group-major, MN-major ones columnwise
// compact); 256x128 / 128x128: w4tm (DEFAULT / SPLIT_K, compact scales as given).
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

// f(OutT{}) for D's dtype (fp32, fp16 or bf16).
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
    // EPI with D type OutT and bias / aux type AuxT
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
        // bias dtype == D dtype, or bf16 bias with fp32 D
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
        // bf16 aux
        if constexpr (TRANSA && !ACCUMULATE) {
            return args.aux_dtype == KITTENS_BFLOAT16 && with_out_type(args.out_dtype, [&](auto out) {
                return launch(std::integral_constant<Epi, Epi::GELU_AUX>{}, out, __bf16{});
            });
        }
        return false;
    case Epi::GELU_AUX_BIAS:
        // bias (and aux) dtype: D dtype, bf16 with fp32 D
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

// Scales of a 256x256 plan: the K-major operands' compact scales swizzled to group-major (A and B in one launch) into
// the workspace after the split-K partials, else a stream-ordered temporary (*temp); MN-major operands' compact
// columnwise scales as given. false: no memory (plan unchanged).
static bool plan_w4_scales(const MXFP8GemmArgs &args, GemmPlan &plan, void **temp) {
    const bool a_k       = args.transa;   // A K-major (rowwise scales)
    const bool b_k       = !args.transb;  // B K-major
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
    // Compact scales (rowwise K-major [rows][K/32 rounded up to 4], columnwise MN-major [K/32][rows]); TE's
    // GEMM-swizzled scales go to hipBLASLt (rocm_gemm.cu).
    bool gemm(const MXFP8GemmArgs &args) override {
        // High-precision output only (an FP8 D would need scale / amax handling, and the split-K reduce writes
        // 2-byte values): FP8 D stays with hipBLASLt.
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
            // 256x256 swizzles the K-major scales in the call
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
