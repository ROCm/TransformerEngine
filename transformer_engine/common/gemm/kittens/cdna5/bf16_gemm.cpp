/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// BF16 / FP16 GEMM for gfx1250: 4-wave kernels (one wave per SIMD), TDM-filled LDS double buffer, 16x16x32 WMMA.

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "gemm_common.cuh"

namespace te_kittens::cdna5::bf16 {

constexpr int BLOCK_K = 128;
constexpr int K_STEP  = 32;

constexpr int lds_bytes(int bm, int bn) { return 2 * BLOCK_K * (bm + 16 + bn + 16) * 2; }

// Tiles: 256x256 runs the w4bf kernel (every epilogue; persistent for plain TN), 256x128 and 128x128 the w4t kernels
// (DEFAULT / split-K partials; 128x128 two workgroups per CU). The planner (plan_tile) picks the tile and split with a
// per-CU time model: a workgroup takes kb x max(share x tc, tb x act) + share x f us for kb = ceil(ceil(K / 128) / s)
// K blocks, tc = compute-bound time per block, tb = per-block time when every CU streams (scaled by act, the
// workgroups resident per CU), f = fixed cost (head latency, epilogue), share = 1 alone or 2 x BF_F2 for two
// co-resident workgroups; full rounds then the last one; + BF_SA x s x M x N / CUs + BF_SB for split-K's partials and
// reduce. Constants fitted on measured tile x split sweeps.
struct BfTile {
    int bm;
    int bn;
    int occ;
    double tc;
    double tb;
    double f;
};
constexpr BfTile BF_TILES[] = {{256, 256, 1, 1.532, 1.816, 5.80},
                               {256, 128, 1, 0.858, 1.215, 6.50},
                               {128, 128, 2, 0.766, 0.722, 4.50}};
constexpr double BF_F2 = 0.65;
constexpr double BF_SA = 2.5e-4;
constexpr double BF_SB = 5.0;
constexpr int BF_SPLIT_ROUND_KB = 64;

template <typename T>
using in_t = std::conditional_t<std::is_same_v<T, kittens::half>, _Float16, __bf16>;

// An MN-major 128-wide operand pads 32 B per 256 B row: 16 B leaves ds_load_tr16_b128 2-way bank-conflicted.
template <bool MN, int WIDTH>
using op_shape = std::conditional_t<MN && WIDTH == 128, kittens::ducks::st_shape::st_16x32_padded<128, 16>,
                                    kittens::ducks::st_shape::st_16x32_padded<>>;

// TDM load of row band `part` of PARTS of dst. A band wholly beyond tensor_rows is the NULL descriptor and keeps
// stale LDS rows, so split only along M / N (rows outside the output), never along K.
template <int PARTS, typename T, int ROWS, int COLS, typename Shape, typename GL>
__device__ inline void tdm_load_part(kittens::st<T, ROWS, COLS, Shape> &dst, const GL &src, const kittens::coord<> &idx,
                                     int tensor_rows, int tensor_cols, int row_stride, int part, uint32_t count) {
    using ST = kittens::st<T, ROWS, COLS, Shape>;
    constexpr int R = ROWS / PARTS;
    static_assert(ROWS % PARTS == 0 && (R * COLS) % Shape::pad_interval == 0);
    const int r0        = part * R;
    const int64_t row   = (int64_t(idx.b) * src.depth() + idx.d) * src.rows() + idx.r * ROWS + r0;
    const T *base       = src.raw_ptr + (row * src.cols() + idx.c * COLS);
    const int rows_left = tensor_rows - r0;
    kittens::v4u32 g0;
    kittens::v8u32 g1;
    kittens::build_tdm_descriptor_2d<Shape, R, COLS, T, false>(g0, g1, base, &dst.data[ST::idx(r0, 0)],
                                                               rows_left > 0 ? rows_left : 0, tensor_cols, row_stride,
                                                               0u, 0, rows_left > 0 ? count : 0u);
    kittens::v4u32 g2 = {0, 0, 0, 0};
    kittens::v4u32 g3 = {0, 0, 0, 0};
    kittens::emit_tensor_load_to_lds(g0, g1, g2, g3);
}

// =====================================================================================================================
// 4-wave bf16 / fp16 TN kernel (256x256x128 tile, hipBLASLt-style): 4 waves (one per SIMD, 1 WG/CU) x 128x128, 2 LDS
// stages, register rings A 16 + B 16 fragments (two K steps), 256 WMMAs per tile in B-outer runs of 8 (B reuse), one
// TDM per wave per tile (operand w & 1, 128-row half w >> 1). Barrier 1 at P1 (after the last read of the tile's
// stage) -> TDM of block j+2 into it; LDS-quiet window; wait_tdm<1> + barrier 2 at P2 (only block j+2 still in
// flight: never drains); then step 0 of the next tile. StaggerU key n_tile.
// =====================================================================================================================
namespace w4bf {

constexpr int THREADS = 128;
constexpr int FR      = 8;               // 16-row fragments per wave per operand (128 rows)
constexpr int KS      = BLOCK_K / K_STEP;  // 4 K steps of 32 per 128-K tile
constexpr int MMAS    = KS * FR * FR;    // 256
constexpr int P1      = 168;  // barrier 1 16 WMMAs after the last current-stage load (152: drained them)
constexpr int P2      = 222;
constexpr int GUARD   = 9;
constexpr int FIRST   = 14;
static_assert(KS == 4 && MMAS == 256);

enum Kind { NONE, A_CUR, B_CUR, A_NXT, B_NXT };
struct Ev {
    int kind;
    int ks;
    int idx;
};

// Loads issued after WMMA p (B-outer: ks = p / 64, b = p % 64 / 8, a = p % 8). Current stage: B fragments 4-7
// of step 0 (p 14-20), steps 1-3 (A then B) during the step before; next stage (after P2): A of step 0, B 0-3.
constexpr Ev load_at(int p) {
    if (p >= 14 && p <= 20 && p % 2 == 0) {
        return {B_CUR, 0, 4 + (p - 14) / 2};
    }
    if (p >= 22 && p <= 52 && p % 2 == 0) {
        const int i = (p - 22) / 2;
        return {i < 8 ? A_CUR : B_CUR, 1, i % 8};
    }
    if (p >= 72 && p <= 102 && p % 2 == 0) {
        const int i = (p - 72) / 2;
        return {i < 8 ? A_CUR : B_CUR, 2, i % 8};
    }
    if (p >= 136 && p <= 151) {
        const int i = p - 136;
        return {i < 8 ? A_CUR : B_CUR, 3, i % 8};
    }
    if (p >= 224 && p <= 238 && p % 2 == 0) {
        return {A_NXT, 0, (p - 224) / 2};
    }
    if (p >= 240 && p <= 246 && p % 2 == 0) {
        return {B_NXT, 0, (p - 240) / 2};
    }
    return {NONE, 0, 0};
}

// Ring slots: A 0..15 = (ks % 2) * 8 + a, B 16..31 = 16 + (ks % 2) * 8 + b.
constexpr int dst_slot(Ev e) {
    if (e.kind == A_CUR || e.kind == A_NXT) {
        return (e.ks % 2) * FR + e.idx;
    }
    if (e.kind == B_CUR || e.kind == B_NXT) {
        return 16 + (e.ks % 2) * FR + e.idx;
    }
    return -1;
}
constexpr bool reads(int slot, int q) {
    q = (q % MMAS + MMAS) % MMAS;
    const int ks = q / 64;
    return slot < 16 ? slot == (ks % 2) * FR + q % FR : slot - 16 == (ks % 2) * FR + q % 64 / FR;
}
// Fragment (ks, idx) that WMMA q reads through `slot`.
constexpr bool loads_fragment(Ev e, int q) {
    q = (q % MMAS + MMAS) % MMAS;
    const int ks = q / 64;
    if (e.kind == A_CUR || e.kind == A_NXT) {
        return ks == e.ks && q % FR == e.idx;
    }
    return ks == e.ks && q % 64 / FR == e.idx;
}
// Invariants (compile time): WAR >= GUARD WMMAs after the slot's last read; RAW: the slot's next reader (>= 16
// WMMAs later) reads exactly the loaded fragment and no other load hits the slot in between; current-stage loads
// before P1, next-stage loads after P2; none in the first FIRST WMMAs of a tile; every fragment of a tile loaded.
constexpr bool schedule_ok() {
    if (!(P1 > 151 && P1 < P2 && P2 < 224)) {
        return false;
    }
    int count = 0;
    for (int p = 0; p < MMAS; p++) {
        const Ev e = load_at(p);
        if (e.kind == NONE) {
            continue;
        }
        count++;
        if (p < FIRST) {
            return false;
        }
        if ((e.kind == A_CUR || e.kind == B_CUR) ? p >= P1 : p <= P2) {
            return false;
        }
        const int s = dst_slot(e);
        for (int k = 0; k < GUARD; k++) {
            if (reads(s, p - k)) {
                return false;
            }
        }
        int use = 1;
        while (!reads(s, p + use)) {
            use++;
        }
        if (use < 16 || !loads_fragment(e, p + use)) {
            return false;
        }
        for (int k = 1; k < use; k++) {
            if (dst_slot(load_at((p + k) % MMAS)) == s) {
                return false;
            }
        }
    }
    return count == 2 * KS * FR;
}
static_assert(schedule_ok(), "w4bf load schedule violates its WAR / RAW / stage invariants");

}  // namespace w4bf

// One 16x32 K-major fragment (2 x ds_load_b128) at a lane address.
template <typename FRAG>
__device__ __forceinline__ void load_frag16(FRAG &dst, uint32_t addr) {
    kittens::u32x4 *d = reinterpret_cast<kittens::u32x4 *>(dst.tiles[0][0].data);
    d[0] = *lds_ptr<kittens::u32x4>(addr);
    d[1] = *lds_ptr<kittens::u32x4>(addr + 16);
}

// One 16x32 MN-major fragment f (16 M / N columns) of K step ks: 2 x ds_load_tr16_b128 at this lane's base (as
// load_k_step<true>).
template <typename ST, typename FRAG>
__device__ __forceinline__ void load_k_step_tr16(FRAG &dst, uint32_t base, int f, int ks) {
#pragma unroll
    for (int x = 0; x < 2; x++) {
        kittens::load_lds_tr16(&dst.tiles[0][0].data[4 * x], base + 2 * ST::idx(ks * K_STEP + 8 * x, 16 * f));
    }
}

// Empty register use: keeps a fragment's VGPRs live so the next load cannot take them (and wait on a recent WMMA).
template <typename FRAG>
__device__ __forceinline__ void keep_live16(const FRAG &t) {
    kittens::sched::keep_live(t.tiles[0][0]);
}

// TN, NN (A MN-major) or NT (A and B MN-major): MN-major fragments by ds_load_tr16_b128 (as many loads as the K-major
// 2 x ds_load_b128, so the load schedule is the same for every layout).
// PERSIST: one workgroup per CU (1-D grid) loops over the tiles (tile_of of the tile id); for even k_iters and
// K % 128 == 0, the second-to-last P1 barrier of a tile issues the next tile's K block 0 into stage 0 and phase 3 of
// the last iteration loads its step-0 fragments; the epilogue stages C through the free stage 1 (coalesced copy-out,
// as the non-persistent kernel), then the next tile issues its block 1 and starts. DEFAULT plain 16-bit output,
// alpha 1, no split.
template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          bool PERSIST = false>
__global__ __launch_bounds__(w4bf::THREADS, 1) __attribute__((amdgpu_waves_per_eu(1, 1)))
void w4bf_gemm_kernel(const kittens::gl<T, -1, -1, -1, -1> ga, const kittens::gl<T, -1, -1, -1, -1> gb,
                      OutT *__restrict__ D, AuxT *__restrict__ bias, AuxT *__restrict__ aux, float alpha, float beta,
                      int M, int N, int K) {
    using namespace w4bf;
    constexpr int BR = 256;
    constexpr int BC = 256;
    constexpr bool A_MN = !TRANSA;
    constexpr bool B_MN = TRANSB;
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    using ST_A = kittens::st<T, A_MN ? BLOCK_K : BR, A_MN ? BR : BLOCK_K, op_shape<A_MN, BR>>;
    using ST_B = kittens::st<T, B_MN ? BLOCK_K : BC, B_MN ? BC : BLOCK_K, op_shape<B_MN, BC>>;
    using FRAG = kittens::rt<T, 16, K_STEP, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x32>;
    using RT_C = kittens::rt_fl<FR * 16, FR * 16, kittens::col_l, kittens::rt_16x16_s>;
    using StT  = std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && std::is_same_v<OutT, in_t<T>>,
                                   OutT, float>;
    // K-major: bytes between consecutive 16-row fragments
    constexpr uint32_t TILE16_A = A_MN ? 0 : 2 * ST_A::idx(16, 0);
    constexpr uint32_t TILE16_B = B_MN ? 0 : 2 * ST_B::idx(16, 0);
    static_assert(2 * sizeof(ST_A) + 2 * sizeof(ST_B) <= lds_bytes(BR, BC) &&
                  BC * (BR * sizeof(float) + 16) <= lds_bytes(BR, BC));
    static_assert(A_MN || ST_A::cols == ST_A::shape::pad_interval);
    static_assert(B_MN || ST_B::cols == ST_B::shape::pad_interval);

    extern __shared__ kittens::alignment_dummy __shm[];
    kittens::shared_allocator al(reinterpret_cast<int *>(&__shm[0]));
    ST_A &as0 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs0 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A &as1 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs1 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A *As[2] = {&as0, &as1};
    ST_B *Bs[2] = {&bs0, &bs1};

    kittens::sched::lock_simd();

    static_assert(!PERSIST || (EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2),
                  "persistent: DEFAULT plain 16-bit output only");
    // Accumulators and fragment rings live across the persistent tile loop.
    RT_C c;
    kittens::rt_ring<FRAG, 16> fa;
    kittens::rt_ring<FRAG, 16> fb;
    const int n_tiles = kittens::ceil_div(M, BR) * kittens::ceil_div(N, BC);
    int t_id          = blockIdx.x;
    bool prefetched   = false;
    // Persistent: the operand this wave moves (wave w & 1: A / B), selected once outside the tile loop.
    const auto g_pw = (warpid_uniform() & 1) != 0 ? gb : ga;
    for (;;) {
    const TileCoord tc = PERSIST ? tile_of(t_id, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1)
                                 : workgroup_tile();
    const int m_tile   = tc.m;
    const int n_tile   = tc.n;
    const int wid      = warpid_uniform();
    const int warp_m   = wid / 2;
    const int warp_n   = wid % 2;
    const int num_kb   = kittens::ceil_div(K, BLOCK_K);
    int kb0     = 0;
    int k_iters = num_kb;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = gridDim.z;
        kb0     = num_kb * tc.z / splits;
        k_iters = num_kb * (tc.z + 1) / splits - kb0;
    }
    if (k_iters <= 0 || m_tile >= kittens::ceil_div(M, BR) || n_tile >= kittens::ceil_div(N, BC)) {
        return;
    }
    const int su   = stagger_shift(n_tile, k_iters);
    const int lane = kittens::laneid();

    uint32_t a_base[2];
    uint32_t b_base[2];
#pragma unroll
    for (int st = 0; st < 2; st++) {
        // K-major: row lane % 16, 16 columns at 16 * (lane / 16); MN-major (tr16): as the 8-wave kernel
        const int g = lane / 8;
        a_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(As[st]->data)) +
                     2 * (A_MN ? ST_A::idx(lane % 8 + 16 * (g / 2), warp_m * 128 + 8 * (g % 2))
                               : ST_A::idx(warp_m * 128 + lane % 16, 16 * (lane / 16)));
        b_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Bs[st]->data)) +
                     2 * (B_MN ? ST_B::idx(lane % 8 + 16 * (g / 2), warp_n * 128 + 8 * (g % 2))
                               : ST_B::idx(warp_n * 128 + lane % 16, 16 * (lane / 16)));
        kittens::sched::own_vgpr(a_base[st]);
        kittens::sched::own_vgpr(b_base[st]);
    }

    const int m_rem  = M - m_tile * BR;
    const int n_rem  = N - n_tile * BC;
    const int k_head = K % BLOCK_K;
    const int back   = k_head ? BLOCK_K - k_head : 0;
    auto ga_k = ga;
    auto gb_k = gb;
    ga_k.raw_ptr -= size_t(back) * (A_MN ? M : 1);
    gb_k.raw_ptr -= size_t(back) * (B_MN ? N : 1);
    const int kx0 = kb0 == 0 && k_head ? k_head : K;
    // Full K blocks: wave w moves 128-row half w >> 1 of operand w & 1 (one transfer per wave per block, wave-uniform;
    // A and B tiles have the same type for TN). Head block: whole tiles on waves 0 / 1 (zero-filled short K).
    const bool is_b = (wid & 1) != 0;
    const int half  = wid >> 1;
    // Persistent TN: each wave keeps only the operand it moves (one tensor, one LDS stage pair) live across the tile
    // loop, so the A / B descriptors are not both held in scalar registers.
    constexpr bool PW = PERSIST && std::is_same_v<ST_A, ST_B> && !A_MN && !B_MN;
    auto g_op         = g_pw;
    g_op.raw_ptr -= size_t(back);  // used by the K-major persistent path only
    const int op_tile = is_b ? n_tile : m_tile;
    const int op_rem  = is_b ? n_rem : m_rem;
    // Parts split the tile's rows: M / N rows of a K-major tile, K rows of an MN-major one (wave-uniform branch).
    auto fill = [&](int st, int i) {
        const int kblk     = kb0 + (i < k_iters ? stagger_k(i, su, k_iters) : 0);
        const uint32_t cnt = uint32_t(i < k_iters);
        if constexpr (PW) {
            tdm_load_part<2>(*(is_b ? reinterpret_cast<ST_A *>(Bs[st]) : As[st]), g_op, {0, 0, op_tile, kblk}, op_rem,
                             K, K, half, cnt);
        } else if (is_b) {
            tdm_load_part<2>(*Bs[st], gb_k, {0, 0, B_MN ? kblk : n_tile, B_MN ? n_tile : kblk}, B_MN ? K : n_rem,
                             B_MN ? n_rem : K, B_MN ? N : K, half, cnt);
        } else {
            tdm_load_part<2>(*As[st], ga_k, {0, 0, A_MN ? kblk : m_tile, A_MN ? m_tile : kblk}, A_MN ? K : m_rem,
                             A_MN ? m_rem : K, A_MN ? M : K, half, cnt);
        }
    };
    // Persistent: the next tile of this workgroup, its block 0 prefetched into stage 0 when the block parity matches
    // (even k_iters) and the head block is a full block (K % BLOCK_K == 0).
    const int t_next = t_id + int(gridDim.x);
    const bool pf    = PERSIST && t_next < n_tiles && k_iters % 2 == 0 && k_head == 0;
    // The next tile's coordinates, computed here (scalar; off the P1 register peak).
    const TileCoord tn = pf ? tile_of(t_next, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1) : tc;
    const int t_op_n   = is_b ? tn.n : tn.m;  // this wave's operand tile of the next tile (per-wave path)
    auto fill_next = [&](int st) {
        constexpr int kblk = 0;  // block 0 is never staggered
        if constexpr (PW) {
            tdm_load_part<2>(*(is_b ? reinterpret_cast<ST_A *>(Bs[st]) : As[st]), g_op, {0, 0, t_op_n, kblk},
                             (is_b ? N : M) - t_op_n * BR, K, K, half, 1u);
        } else if (is_b) {
            tdm_load_part<2>(*Bs[st], gb_k, {0, 0, B_MN ? kblk : tn.n, B_MN ? tn.n : kblk}, B_MN ? K : N - tn.n * BC,
                             B_MN ? N - tn.n * BC : K, B_MN ? N : K, half, 1u);
        } else {
            tdm_load_part<2>(*As[st], ga_k, {0, 0, A_MN ? kblk : tn.m, A_MN ? tn.m : kblk}, A_MN ? K : M - tn.m * BR,
                             A_MN ? M - tn.m * BR : K, A_MN ? M : K, half, 1u);
        }
    };
    if constexpr (PW) {
        if (!prefetched && wid < 2) {
            kittens::tdm::load_async(*(is_b ? reinterpret_cast<ST_A *>(Bs[0]) : As[0]), g_pw, {0, 0, op_tile, 0},
                                     op_rem, kx0, K, 0u, 1);
        }
    }
    if (!PERSIST || !prefetched) {
        if (!PW && wid == 0) {
            kittens::tdm::load_async(*As[0], kb0 == 0 ? ga : ga_k, {0, 0, A_MN ? kb0 : m_tile, A_MN ? m_tile : kb0},
                                     A_MN ? kx0 : m_rem, A_MN ? m_rem : kx0, A_MN ? M : K, 0u, 1);
        }
        if (!PW && wid == 1) {
            kittens::tdm::load_async(*Bs[0], kb0 == 0 ? gb : gb_k, {0, 0, B_MN ? kb0 : n_tile, B_MN ? n_tile : kb0},
                                     B_MN ? kx0 : n_rem, B_MN ? n_rem : kx0, B_MN ? N : K, 0u, 1);
        }
        kittens::sync::wait_tdm<0>();
        kittens::sched::compiler_fence();
        kittens::sync::sync();
        kittens::sched::compiler_fence();
    }
    fill(1, 1);  // prefetched persistent tile: stage 1 is free again (the previous tile's copy-out has finished)
    kittens::sched::compiler_fence();

    kittens::zero(c);
    constexpr bool BG = EPILOGUE == GemmEpilogue::BGRADB;
    const bool bg_on  = BG && m_tile == 0;  // the m_tile 0 row of workgroups sums each N column of B once
    float bsum[BG ? FR : 1] = {};
    // Fragment f (16 M / N rows) of K step ks: K-major 2 x ds_load_b128, MN-major 2 x ds_load_tr16_b128.
    auto load_a = [&](FRAG &dst, int st, int f, int ks) {
        if constexpr (A_MN) {
            load_k_step_tr16<ST_A>(dst, a_base[st], f, ks);
        } else {
            load_frag16(dst, a_base[st] + f * TILE16_A + 2 * ks * K_STEP);
        }
    };
    auto load_b = [&](FRAG &dst, int st, int f, int ks) {
        if constexpr (B_MN) {
            load_k_step_tr16<ST_B>(dst, b_base[st], f, ks);
        } else {
            load_frag16(dst, b_base[st] + f * TILE16_B + 2 * ks * K_STEP);
        }
    };
    // Prologue: step 0 of block 0 as phase 3 issues it for the next tile (A 0-7, B 0-3; B 4-7 follow at p 14-20). A
    // prefetched persistent tile has them already (the previous tile's last phase 3).
    if (!PERSIST || !prefetched) {
        static_for<MMAS>([&](auto P) {
            constexpr Ev ev = load_at(decltype(P)::value);
            if constexpr (ev.kind == A_NXT) {
                load_a(fa.template slot<dst_slot(ev)>(), 0, ev.idx, 0);
            } else if constexpr (ev.kind == B_NXT) {
                load_b(fb.template slot<dst_slot(ev) - 16>(), 0, ev.idx, 0);
            }
        });
    }
    kittens::sched::compiler_fence();

    for (int kb2 = 0; kb2 < k_iters; kb2 += 2) {
        static_for<2>([&](auto PAR) {
            constexpr int par = decltype(PAR)::value;
            if (par == 1 && kb2 + 1 >= k_iters) {
                return;
            }
            const int it = kb2 + par;
            static_for<MMAS>([&](auto P) {
                constexpr int p  = decltype(P)::value;
                constexpr int ks = p / 64;
                constexpr int b  = p % 64 / FR;
                constexpr int a  = p % FR;
                kittens::mma_ABt_base<false, (a + 1 < FR)>(c.tiles[a][b], fa.template slot<(ks % 2) * FR + a>().tiles[0][0],
                                                          fb.template slot<(ks % 2) * FR + b>().tiles[0][0], c.tiles[a][b]);
                kittens::sched::compiler_fence();
                if constexpr (BG && a == 0) {
                    // BGRADB: column sums of B (bias gradient), at the first use of each B fragment; the two waves
                    // sharing an N half split the K steps (warp_m 0: steps 0-1, warp_m 1: steps 2-3)
                    if (bg_on && ks / 2 == warp_m) {
                        kittens::row_sum_partial(bsum[b], fb.template slot<(ks % 2) * FR + b>().tiles[0][0]);
                    }
                }
                if constexpr (p == P1) {
                    kittens::sync::wait_ds<0>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    if (PERSIST && pf && it + 2 == k_iters) {
                        fill_next(par);  // the next tile's block 0 (stage par = 0); the last P1 issues a NULL
                    } else {
                        fill(par, it + 2);
                    }
                    kittens::sched::compiler_fence();
                }
                if constexpr (p == P2) {
                    kittens::sync::wait_tdm<1>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                }
                constexpr Ev ev = load_at(p);
                if constexpr (ev.kind == A_CUR) {
                    load_a(fa.template slot<dst_slot(ev)>(), par, ev.idx, ev.ks);
                } else if constexpr (ev.kind == B_CUR) {
                    load_b(fb.template slot<dst_slot(ev) - 16>(), par, ev.idx, ev.ks);
                } else if constexpr (ev.kind == A_NXT) {
                    load_a(fa.template slot<dst_slot(ev)>(), par ^ 1, ev.idx, 0);
                } else if constexpr (ev.kind == B_NXT) {
                    load_b(fb.template slot<dst_slot(ev) - 16>(), par ^ 1, ev.idx, 0);
                }
                if constexpr (ev.kind != NONE) {
                    // Slots read by the last GUARD WMMAs stay live past this load (no full va_vdst wait).
                    static_for<GUARD>([&](auto Q) {
                        constexpr int q  = (p - GUARD + 1 + decltype(Q)::value + MMAS) % MMAS;
                        constexpr int qk = q / 64;
                        keep_live16(fb.template slot<(qk % 2) * FR + q % 64 / FR>());
                        if constexpr (q % 64 >= 64 - FR) {
                            keep_live16(fa.template slot<(qk % 2) * FR + q % FR>());
                        }
                    });
                }
                kittens::sched::compiler_fence();
            });
        });
    }

    if constexpr (!PERSIST) {
        kittens::sync::wait_tdm<0>();
    }
    kittens::sync::wait_ds<0>();
    const int row0  = warp_m * 128 + 8 * (lane / 16);
    const int col0  = warp_n * 128 + lane % 16;
    const bool edge = (m_tile + 1) * BR > M || (n_tile + 1) * BC > N || M % 8 != 0;
    if constexpr (PERSIST) {
        // Staged through stage 1 (136 KB; the next tile's block 0 is in stage 0) and copied out coalesced, as the
        // non-persistent epilogue; the global stores drain under the next tile.
        static_assert(BC * (BR * sizeof(StT) + 16) <= sizeof(ST_A) + sizeof(ST_B));
        const uint32_t lds1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(As[1]->data));
        // The tile's coordinates again, from an opaque tile id: nothing of them stays live across the K loop.
        int t_cur = t_id;
        kittens::sched::own_sgpr(t_cur);
        const TileCoord te = tile_of(t_cur, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1);
        const int e_rem_m  = M - te.m * BR;
        const int e_rem_n  = N - te.n * BC;
        const bool e_edge  = e_rem_m < BR || e_rem_n < BC || M % 8 != 0;
        kittens::sync::sync();  // every wave has finished reading stage 1 (wait_ds above)
        auto stage_p = [&](auto SCALE) {
#pragma unroll
            for (int i = 0; i < FR; i++) {
#pragma unroll
                for (int j = 0; j < FR; j++) {
                    const auto &d = c.tiles[i][j].data;
                    v8f v{d[0].x, d[0].y, d[1].x, d[1].y, d[2].x, d[2].y, d[3].x, d[3].y};
                    if constexpr (decltype(SCALE)::value) {
                        v = v * alpha;
                    }
                    const uint32_t addr =
                        lds1 + (col0 + 16 * j) * (BR * sizeof(StT) + 16) + (row0 + 16 * i) * sizeof(StT);
                    *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
                }
            }
        };
        stage_p(std::false_type{});  // alpha == 1 (launcher)
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        if (e_edge) {
            // Edge tile: the in-range rows / columns only (8 rows of one column per thread and pass).
            const int m8 = threadIdx.x % 32;
            const int r  = m8 * 8;
            OutT *dt     = D + size_t(te.n) * BC * M + size_t(te.m) * BR + r;
            const int nc = e_rem_n < BC ? e_rem_n : BC;
            if (r < e_rem_m) {
                for (int col = threadIdx.x / 32; col < nc; col += THREADS / 32) {
                    const vec8<OutT> v = *lds_ptr<vec8<OutT>>(lds1 + col * (BR * sizeof(StT) + 16) + r * sizeof(StT));
                    store8(dt + size_t(col) * M, v, e_rem_m - r, e_rem_m - r >= 8 && M % 8 == 0);
                }
            }
        } else {
            w4_copy_out<THREADS, BR * sizeof(StT) + 16>(lds1, D, M, te.m, te.n);  // M < 2^23 (launcher)
        }
        if (t_cur + int(gridDim.x) >= n_tiles) {
            kittens::sync::wait_tdm<0>();
            return;
        }
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();  // the copy-out has read stage 1 before the next tile's block 1 lands there
        t_id       = t_cur + int(gridDim.x);
        prefetched = pf;
        continue;
    }
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        float *ws = reinterpret_cast<float *>(D) + size_t(tc.z) * M * N + size_t(n_tile) * BC * M + size_t(m_tile) * BR;
#pragma unroll
        for (int i = 0; i < FR; i++) {
#pragma unroll
            for (int j = 0; j < FR; j++) {
                const auto &d = c.tiles[i][j].data;
                const int row = row0 + 16 * i;
                const int col = col0 + 16 * j;
                if (!edge || (row < m_rem && col < n_rem)) {
                    *reinterpret_cast<v8f *>(ws + size_t(col) * M + row) =
                        v8f{d[0].x, d[0].y, d[1].x, d[1].y, d[2].x, d[2].y, d[3].x, d[3].y};
                }
            }
        }
        return;
    }
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&__shm[0]));
    if constexpr (BG) {
        // BGRADB: combine the 4 lane-partial sums of every N column (2 K halves x 2 waves) through LDS, then store the
        // column sums of this N tile (m_tile 0 workgroups only).
        if (bg_on) {
            kittens::sync::sync();
#pragma unroll
            for (int t = 0; t < FR; t++) {
                const int p = (warp_m * 2 + lane / 16) * BC + warp_n * 128 + t * 16 + lane % 16;
                *lds_ptr<float>(lds0 + p * sizeof(float)) = bsum[t];
            }
            kittens::sync::wait_ds<0>();
            kittens::sync::sync();
            for (int col = threadIdx.x; col < BC; col += THREADS) {
                float sum = 0.f;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    sum += *lds_ptr<float>(lds0 + (q * BC + col) * sizeof(float));
                }
                if (col < n_rem) {
                    bias[n_tile * BC + col] = static_cast<AuxT>(sum);
                }
            }
        }
    }
    kittens::sync::sync();
    // Plain (bf16 / fp16) staging: alpha applied before the one rounding (no PLAIN_ALPHA epilogue); NN / NT always,
    // TN only for alpha != 1 (a uniform branch: the alpha == 1 loop is the unscaled one).
    auto stage = [&](auto SCALE) {
#pragma unroll
        for (int i = 0; i < FR; i++) {
#pragma unroll
            for (int j = 0; j < FR; j++) {
                const auto &d = c.tiles[i][j].data;
                v8f v{d[0].x, d[0].y, d[1].x, d[1].y, d[2].x, d[2].y, d[3].x, d[3].y};
                if constexpr (decltype(SCALE)::value) {
                    v = v * alpha;
                }
                const uint32_t addr =
                    lds0 + (col0 + 16 * j) * (BR * sizeof(StT) + 16) + (row0 + 16 * i) * sizeof(StT);
                *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
            }
        }
    };
    if (!std::is_same_v<StT, float> && (!TRANSA || alpha != 1.f)) {
        stage(std::bool_constant<!std::is_same_v<StT, float>>{});
    } else {
        stage(std::false_type{});
    }
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    if (edge) {
        gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, true, THREADS>(lds0, D, bias, aux, alpha,
                                                                                         beta, M, N, m_tile, n_tile);
    } else {
        if constexpr (EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && std::is_same_v<StT, OutT> &&
                      sizeof(OutT) == 2) {
            if (M < (1 << 23)) {
                w4_copy_out<THREADS, BR * sizeof(StT) + 16>(lds0, D, M, m_tile, n_tile);
                return;
            }
        }
        gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, false, THREADS>(lds0, D, bias, aux, alpha,
                                                                                          beta, M, N, m_tile, n_tile);
    }
    return;
    }  // tile loop
}

// ---------------------------------------------------------------------------------------------------------------
// w4t: 4-wave kernels for the tiles below 256x256. 2 x 2 waves of (16 FM) x (16 FN): tile (32 FM) x (32 FN), the w4bf
// pipeline (2 LDS stages of BLOCK_K, TDM never drained, barrier 1 at P1 before the next-but-one block is issued into
// the freed stage, barrier 2 at P2 after its predecessor landed), a register ring of R K steps per operand. The load
// schedule is generated at compile time (w4t::Sched) under w4bf's invariants and checked independently: WAR >= GUARD
// WMMAs after a slot's last read, RAW >= D WMMAs reading exactly the loaded fragment, current-stage loads before P1,
// next-stage loads after P2, none in the first FIRST WMMAs of a block; the first n0 K steps of a block are
// next-stage loads (issued in the previous block's phase 3, or the prologue).
namespace w4t {

// Workgroups per CU: 128x128 runs two (<= 512 VGPRs, 2 x its LDS <= 320 KB), the other tiles one.
constexpr int occ(int fm, int fn) { return fm == 4 && fn == 4 ? 2 : 1; }

constexpr int THREADS = 128;
constexpr int GUARD   = 9;
constexpr int FIRST   = 14;
constexpr int D       = 16;

enum Kind { NONE, A_CUR, B_CUR, A_NXT, B_NXT };
struct Ev {
    int kind;
    int ks;
    int idx;
};

template <int FM, int FN, int KB, int R>
struct Sched {
    static constexpr int KS   = KB / K_STEP;
    static constexpr int W    = FM * FN;
    static constexpr int MMAS = KS * W;
    static constexpr int NA   = R * FM;  // A slots 0 .. NA - 1, B slots NA .. NA + R * FN - 1
    static constexpr int NEV  = KS * (FM + FN);
    static_assert(KS % R == 0 && R >= 2, "the ring must tile the K steps of a block");

    // WMMA p (B-outer): ks = p / W, b = p % W / FM, a = p % FM
    static constexpr int slot_a(int ks, int a) { return (ks % R) * FM + a; }
    static constexpr int slot_b(int ks, int b) { return NA + (ks % R) * FN + b; }
    static constexpr bool is_a(int kind) { return kind == A_CUR || kind == A_NXT; }
    static constexpr int dst_slot(Ev e) { return is_a(e.kind) ? slot_a(e.ks, e.idx) : slot_b(e.ks, e.idx); }
    static constexpr bool reads(int slot, int q) {
        q = (q % MMAS + MMAS) % MMAS;
        const int ks = q / W;
        return slot == slot_a(ks, q % FM) || slot == slot_b(ks, q % W / FM);
    }
    static constexpr int first_use(int kind, int ks, int idx) { return ks * W + (is_a(kind) ? idx : idx * FM); }
    static constexpr int last_read(int kind, int ks, int idx) {
        return ks * W + (is_a(kind) ? (FN - 1) * FM + idx : idx * FM + FM - 1);
    }

    struct Table {
        Ev at[MMAS];
        int p1;
        int p2;
        int n0;
        bool ok;
    };

    // Earliest-deadline-first placement of n loads into positions [lo, hi), one per WMMA; false if a deadline misses.
    static constexpr bool place(Table &t, const Ev *ev, const int *rel, const int *dl, int n, int lo, int hi) {
        bool done[NEV] = {};
        int left = n;
        for (int p = lo; p < hi && left > 0; p++) {
            int best = -1;
            for (int i = 0; i < n; i++) {
                if (!done[i] && rel[i] <= p && (best < 0 || dl[i] < dl[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                continue;
            }
            if (dl[best] < p) {
                return false;
            }
            t.at[p]    = ev[best];
            done[best] = true;
            left--;
        }
        return left == 0;
    }

    static constexpr Table build_n0(int n0, int gap) {
        Table t{};
        for (int p = 0; p < MMAS; p++) {
            t.at[p] = {NONE, 0, 0};
        }
        t.ok = false;
        t.n0 = n0;
        Ev ev[NEV]  = {};
        int rel[NEV] = {};
        int dl[NEV]  = {};
        int n = 0;
        for (int ks = n0; ks < KS; ks++) {  // current stage: K steps n0 .. KS - 1
            for (int x = 0; x < FM + FN; x++) {
                const int kind = x < FM ? A_CUR : B_CUR;
                const int idx  = x < FM ? x : x - FM;
                const int prev = ks - R;  // previous content of the slot (< 0: read in the previous block)
                ev[n]  = {kind, ks, idx};
                rel[n] = prev >= 0 ? last_read(kind, prev, idx) + GUARD : FIRST;
                rel[n] = rel[n] < FIRST ? FIRST : rel[n];
                dl[n]  = first_use(kind, ks, idx) - D;
                n++;
            }
        }
        if (!place(t, ev, rel, dl, n, FIRST, MMAS)) {
            return t;
        }
        int last = FIRST;
        for (int p = 0; p < MMAS; p++) {
            if (t.at[p].kind != NONE) {
                last = p;
            }
        }
        t.p1 = last + 1;
        t.p2 = t.p1 + gap;
        n = 0;
        for (int ks = 0; ks < n0; ks++) {  // next stage: K steps 0 .. n0 - 1 of the next block, after P2
            for (int x = 0; x < FM + FN; x++) {
                const int kind = x < FM ? A_NXT : B_NXT;
                const int idx  = x < FM ? x : x - FM;
                ev[n]  = {kind, ks, idx};
                rel[n] = last_read(kind, KS - R + ks, idx) + GUARD;
                rel[n] = rel[n] <= t.p2 ? t.p2 + 1 : rel[n];
                dl[n]  = MMAS + first_use(kind, ks, idx) - D;
                n++;
            }
        }
        if (t.p2 >= MMAS - 1 || !place(t, ev, rel, dl, n, t.p2 + 1, MMAS)) {
            return t;
        }
        t.ok = true;
        return t;
    }

    // Smallest n0 that schedules, with the widest P1 -> P2 window (one K step, halved until it fits).
    static constexpr Table build() {
        for (int n0 = 1; n0 < KS; n0++) {
            for (int gap = W; gap >= 1; gap /= 2) {
                const Table t = build_n0(n0, gap);
                if (t.ok) {
                    return t;
                }
            }
        }
        return Table{};
    }

    // Independent check of a generated table (as w4bf's schedule_ok).
    static constexpr bool check(const Table &T) {
        if (!T.ok || !(T.p1 < T.p2 && T.p2 < MMAS)) {
            return false;
        }
        int count = 0;
        for (int p = 0; p < MMAS; p++) {
            const Ev e = T.at[p];
            if (e.kind == NONE) {
                continue;
            }
            count++;
            if (p < FIRST || ((e.kind == A_CUR || e.kind == B_CUR) ? p >= T.p1 : p <= T.p2)) {
                return false;
            }
            const int s = dst_slot(e);
            for (int k = 0; k < GUARD; k++) {
                if (reads(s, p - k)) {
                    return false;
                }
            }
            int use = 1;
            while (!reads(s, p + use)) {
                use++;
            }
            const int q     = (p + use) % MMAS;
            const bool frag = q / W == e.ks && (is_a(e.kind) ? q % FM == e.idx : q % W / FM == e.idx);
            if (use < D || !frag) {
                return false;
            }
            for (int k = 1; k < use; k++) {
                const Ev o = T.at[(p + k) % MMAS];
                if (o.kind != NONE && dst_slot(o) == s) {
                    return false;
                }
            }
        }
        return count == NEV;
    }
};

template <int FM, int FN, int KB, int R>
constexpr typename Sched<FM, FN, KB, R>::Table table = Sched<FM, FN, KB, R>::build();

}  // namespace w4t

template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, int FM, int FN>
struct W4tCfg {
    static constexpr int BR    = 32 * FM;
    static constexpr int BC    = 32 * FN;
    static constexpr bool A_MN = !TRANSA;
    static constexpr bool B_MN = TRANSB;
    using ST_A = kittens::st<T, A_MN ? BLOCK_K : BR, A_MN ? BR : BLOCK_K, op_shape<A_MN, BR>>;
    using ST_B = kittens::st<T, B_MN ? BLOCK_K : BC, B_MN ? BC : BLOCK_K, op_shape<B_MN, BC>>;
    using StT  = std::conditional_t<EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && std::is_same_v<OutT, in_t<T>>,
                                   OutT, float>;
    static constexpr int OPS = 2 * int(sizeof(ST_A)) + 2 * int(sizeof(ST_B));
    static constexpr int EPI = BC * (BR * int(sizeof(StT)) + 16);
    static constexpr int LDS = OPS > EPI ? OPS : EPI;
    static_assert(LDS <= 320 * 1024);
};

// TN, NN (A MN-major) or NT (A and B MN-major); DEFAULT (any output / accumulate) or SPLIT_K partials.
template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int FM, int FN, int R>
__global__ __launch_bounds__(w4t::THREADS, (w4t::occ(FM, FN)))
__attribute__((amdgpu_waves_per_eu((w4t::occ(FM, FN)), (w4t::occ(FM, FN)))))
void w4t_gemm_kernel(const kittens::gl<T, -1, -1, -1, -1> ga, const kittens::gl<T, -1, -1, -1, -1> gb,
                     OutT *__restrict__ D, AuxT *__restrict__ bias, AuxT *__restrict__ aux, float alpha, float beta,
                     int M, int N, int K) {
    using namespace w4t;
    using S   = Sched<FM, FN, BLOCK_K, R>;
    using CFG = W4tCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN>;
    constexpr auto &TB = table<FM, FN, BLOCK_K, R>;
    static_assert(S::check(TB), "w4t: generated load schedule violates its WAR / RAW / stage invariants");
    static_assert(EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K);
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    constexpr int BR    = CFG::BR;
    constexpr int BC    = CFG::BC;
    constexpr int W     = S::W;
    constexpr int MMAS  = S::MMAS;
    constexpr int NA    = S::NA;
    constexpr int P1    = TB.p1;
    constexpr int P2    = TB.p2;
    constexpr bool A_MN = CFG::A_MN;
    constexpr bool B_MN = CFG::B_MN;
    using ST_A = typename CFG::ST_A;
    using ST_B = typename CFG::ST_B;
    using StT  = typename CFG::StT;
    using FRAG = kittens::rt<T, 16, K_STEP, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x32>;
    using RT_C = kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s>;
    constexpr uint32_t TILE16_A = A_MN ? 0 : 2 * ST_A::idx(16, 0);
    constexpr uint32_t TILE16_B = B_MN ? 0 : 2 * ST_B::idx(16, 0);
    static_assert(A_MN || ST_A::cols == ST_A::shape::pad_interval);
    static_assert(B_MN || ST_B::cols == ST_B::shape::pad_interval);

    extern __shared__ kittens::alignment_dummy __shm[];
    kittens::shared_allocator al(reinterpret_cast<int *>(&__shm[0]));
    ST_A &as0 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs0 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A &as1 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs1 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A *As[2] = {&as0, &as1};
    ST_B *Bs[2] = {&bs0, &bs1};

    kittens::sched::lock_simd();

    const TileCoord tc = workgroup_tile();
    const int m_tile   = tc.m;
    const int n_tile   = tc.n;
    const int wid      = warpid_uniform();
    const int warp_m   = wid / 2;
    const int warp_n   = wid % 2;
    const int num_kb   = kittens::ceil_div(K, BLOCK_K);
    int kb0     = 0;
    int k_iters = num_kb;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        const int splits = gridDim.z;
        kb0     = num_kb * tc.z / splits;
        k_iters = num_kb * (tc.z + 1) / splits - kb0;
    }
    if (k_iters <= 0 || m_tile >= kittens::ceil_div(M, BR) || n_tile >= kittens::ceil_div(N, BC)) {
        return;
    }
    const int su   = stagger_shift(n_tile, k_iters);
    const int lane = kittens::laneid();

    uint32_t a_base[2];
    uint32_t b_base[2];
#pragma unroll
    for (int st = 0; st < 2; st++) {
        // K-major: row lane % 16, 16 columns at 16 * (lane / 16); MN-major (tr16): as the 8-wave kernel
        const int g = lane / 8;
        a_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(As[st]->data)) +
                     2 * (A_MN ? ST_A::idx(lane % 8 + 16 * (g / 2), warp_m * 16 * FM + 8 * (g % 2))
                               : ST_A::idx(warp_m * 16 * FM + lane % 16, 16 * (lane / 16)));
        b_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Bs[st]->data)) +
                     2 * (B_MN ? ST_B::idx(lane % 8 + 16 * (g / 2), warp_n * 16 * FN + 8 * (g % 2))
                               : ST_B::idx(warp_n * 16 * FN + lane % 16, 16 * (lane / 16)));
        kittens::sched::own_vgpr(a_base[st]);
        kittens::sched::own_vgpr(b_base[st]);
    }

    const int m_rem  = M - m_tile * BR;
    const int n_rem  = N - n_tile * BC;
    const int k_head = K % BLOCK_K;
    const int back   = k_head ? BLOCK_K - k_head : 0;
    auto ga_k = ga;
    auto gb_k = gb;
    ga_k.raw_ptr -= size_t(back) * (A_MN ? M : 1);
    gb_k.raw_ptr -= size_t(back) * (B_MN ? N : 1);
    const int kx0 = kb0 == 0 && k_head ? k_head : K;
    // Full K blocks: wave w moves row band w >> 1 (of 2) of operand w & 1, one transfer per wave per block; head
    // block: whole tiles on waves 0 / 1 (zero-filled short K).
    const bool is_b = (wid & 1) != 0;
    const int half  = wid >> 1;
    auto fill = [&](int st, int i) {
        const int kblk     = kb0 + (i < k_iters ? stagger_k(i, su, k_iters) : 0);
        const uint32_t cnt = uint32_t(i < k_iters);
        if (is_b) {
            tdm_load_part<2>(*Bs[st], gb_k, {0, 0, B_MN ? kblk : n_tile, B_MN ? n_tile : kblk}, B_MN ? K : n_rem,
                             B_MN ? n_rem : K, B_MN ? N : K, half, cnt);
        } else {
            tdm_load_part<2>(*As[st], ga_k, {0, 0, A_MN ? kblk : m_tile, A_MN ? m_tile : kblk}, A_MN ? K : m_rem,
                             A_MN ? m_rem : K, A_MN ? M : K, half, cnt);
        }
    };
    if (wid == 0) {
        kittens::tdm::load_async(*As[0], kb0 == 0 ? ga : ga_k, {0, 0, A_MN ? kb0 : m_tile, A_MN ? m_tile : kb0},
                                 A_MN ? kx0 : m_rem, A_MN ? m_rem : kx0, A_MN ? M : K, 0u, 1);
    }
    if (wid == 1) {
        kittens::tdm::load_async(*Bs[0], kb0 == 0 ? gb : gb_k, {0, 0, B_MN ? kb0 : n_tile, B_MN ? n_tile : kb0},
                                 B_MN ? kx0 : n_rem, B_MN ? n_rem : kx0, B_MN ? N : K, 0u, 1);
    }
    kittens::sync::wait_tdm<0>();
    kittens::sched::compiler_fence();
    kittens::sync::sync();
    kittens::sched::compiler_fence();
    fill(1, 1);
    kittens::sched::compiler_fence();

    RT_C c;
    kittens::zero(c);
    kittens::rt_ring<FRAG, NA> fa;
    kittens::rt_ring<FRAG, R * FN> fb;
    auto load_a = [&](FRAG &dst, int st, int f, int ks) {
        if constexpr (A_MN) {
            load_k_step_tr16<ST_A>(dst, a_base[st], f, ks);
        } else {
            load_frag16(dst, a_base[st] + f * TILE16_A + 2 * ks * K_STEP);
        }
    };
    auto load_b = [&](FRAG &dst, int st, int f, int ks) {
        if constexpr (B_MN) {
            load_k_step_tr16<ST_B>(dst, b_base[st], f, ks);
        } else {
            load_frag16(dst, b_base[st] + f * TILE16_B + 2 * ks * K_STEP);
        }
    };
    // Prologue: the next-stage loads of block 0, in the order phase 3 issues them.
    static_for<MMAS>([&](auto P) {
        constexpr Ev ev = table<FM, FN, BLOCK_K, R>.at[decltype(P)::value];
        if constexpr (ev.kind == A_NXT) {
            load_a(fa.template slot<S::dst_slot(ev)>(), 0, ev.idx, ev.ks);
        } else if constexpr (ev.kind == B_NXT) {
            load_b(fb.template slot<S::dst_slot(ev) - NA>(), 0, ev.idx, ev.ks);
        }
    });
    kittens::sched::compiler_fence();

    for (int kb2 = 0; kb2 < k_iters; kb2 += 2) {
        static_for<2>([&](auto PAR) {
            constexpr int par = decltype(PAR)::value;
            if (par == 1 && kb2 + 1 >= k_iters) {
                return;
            }
            const int it = kb2 + par;
            static_for<MMAS>([&](auto P) {
                constexpr int p  = decltype(P)::value;
                constexpr int ks = p / W;
                constexpr int b  = p % W / FM;
                constexpr int a  = p % FM;
                kittens::mma_ABt_base<false, (a + 1 < FM)>(c.tiles[a][b],
                                                          fa.template slot<S::slot_a(ks, a)>().tiles[0][0],
                                                          fb.template slot<S::slot_b(ks, b) - NA>().tiles[0][0],
                                                          c.tiles[a][b]);
                kittens::sched::compiler_fence();
                if constexpr (p == P1) {
                    kittens::sync::wait_ds<0>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    fill(par, it + 2);
                    kittens::sched::compiler_fence();
                }
                if constexpr (p == P2) {
                    kittens::sync::wait_tdm<1>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                }
                constexpr Ev ev = table<FM, FN, BLOCK_K, R>.at[p];
                if constexpr (ev.kind == A_CUR) {
                    load_a(fa.template slot<S::dst_slot(ev)>(), par, ev.idx, ev.ks);
                } else if constexpr (ev.kind == B_CUR) {
                    load_b(fb.template slot<S::dst_slot(ev) - NA>(), par, ev.idx, ev.ks);
                } else if constexpr (ev.kind == A_NXT) {
                    load_a(fa.template slot<S::dst_slot(ev)>(), par ^ 1, ev.idx, ev.ks);
                } else if constexpr (ev.kind == B_NXT) {
                    load_b(fb.template slot<S::dst_slot(ev) - NA>(), par ^ 1, ev.idx, ev.ks);
                }
                if constexpr (ev.kind != NONE) {
                    // Slots read by the last GUARD WMMAs stay live past this load (no full va_vdst wait); A slots
                    // only at their last read of a K step (as w4bf).
                    static_for<GUARD>([&](auto Q) {
                        constexpr int q  = (p - GUARD + 1 + decltype(Q)::value + MMAS) % MMAS;
                        constexpr int qk = q / W;
                        keep_live16(fb.template slot<S::slot_b(qk, q % W / FM) - NA>());
                        if constexpr (q % W >= W - FM) {
                            keep_live16(fa.template slot<S::slot_a(qk, q % FM)>());
                        }
                    });
                }
                kittens::sched::compiler_fence();
            });
        });
    }

    kittens::sync::wait_tdm<0>();
    kittens::sync::wait_ds<0>();
    const int row0  = warp_m * 16 * FM + 8 * (lane / 16);
    const int col0  = warp_n * 16 * FN + lane % 16;
    const bool edge = (m_tile + 1) * BR > M || (n_tile + 1) * BC > N || M % 8 != 0;
    if constexpr (EPILOGUE == GemmEpilogue::SPLIT_K) {
        // uniform tile base + 32-bit lane / fragment offsets while BC * M fits (M < 2^22), else 64-bit
        float *ws = reinterpret_cast<float *>(D) + size_t(tc.z) * M * N + size_t(n_tile) * BC * M + size_t(m_tile) * BR;
        const bool small = M < (1 << 22);
#pragma unroll
        for (int i = 0; i < FM; i++) {
#pragma unroll
            for (int j = 0; j < FN; j++) {
                const auto &d = c.tiles[i][j].data;
                const int row = row0 + 16 * i;
                const int col = col0 + 16 * j;
                if (!edge || (row < m_rem && col < n_rem)) {
                    float *dst = small ? ws + (uint32_t(col) * uint32_t(M) + uint32_t(row))
                                       : ws + (size_t(col) * M + row);
                    *reinterpret_cast<v8f *>(dst) = v8f{d[0].x, d[0].y, d[1].x, d[1].y, d[2].x, d[2].y, d[3].x, d[3].y};
                }
            }
        }
        return;
    } else {
        const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&__shm[0]));
        kittens::sync::sync();
        // Plain (bf16 / fp16) staging: alpha applied before the one rounding (as w4bf); fp32 staging: the epilogue
        // applies alpha / beta.
        auto stage = [&](auto SCALE) {
#pragma unroll
            for (int i = 0; i < FM; i++) {
#pragma unroll
                for (int j = 0; j < FN; j++) {
                    const auto &d = c.tiles[i][j].data;
                    v8f v{d[0].x, d[0].y, d[1].x, d[1].y, d[2].x, d[2].y, d[3].x, d[3].y};
                    if constexpr (decltype(SCALE)::value) {
                        v = v * alpha;
                    }
                    const uint32_t addr =
                        lds0 + (col0 + 16 * j) * (BR * sizeof(StT) + 16) + (row0 + 16 * i) * sizeof(StT);
                    *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
                }
            }
        };
        if (!std::is_same_v<StT, float> && (!TRANSA || alpha != 1.f)) {
            stage(std::bool_constant<!std::is_same_v<StT, float>>{});
        } else {
            stage(std::false_type{});
        }
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        if (edge) {
            gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, true, THREADS>(
                lds0, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
        } else {
            gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, false, THREADS>(
                lds0, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
        }
    }
}

template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int FM, int FN, int R>
static void launch_w4t(const Bf16GemmArgs &args, void *d, int splits) {
    using CFG = W4tCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN>;
    const auto kernel = w4t_gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R>;
    hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, CFG::LDS);
    const kittens::gl<T, -1, -1, -1, -1> ga(static_cast<T *>(const_cast<void *>(args.A)), 1, 1,
                                            TRANSA ? args.M : args.K, TRANSA ? args.K : args.M);
    const kittens::gl<T, -1, -1, -1, -1> gb(static_cast<T *>(const_cast<void *>(args.B)), 1, 1,
                                            TRANSB ? args.K : args.N, TRANSB ? args.N : args.K);
    hipLaunchKernelGGL(kernel, dim3(kittens::ceil_div(args.M, CFG::BR), kittens::ceil_div(args.N, CFG::BC), splits),
                       dim3(w4t::THREADS), CFG::LDS, args.stream, ga, gb, static_cast<OutT *>(d),
                       static_cast<AuxT *>(const_cast<void *>(args.bias)), static_cast<AuxT *>(args.aux_gelu),
                       args.alpha, args.beta, args.M, args.N, args.K);
}

template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int BLOCK_ROW = 256, int BLOCK_COL = 256>
static void launch_gemm(const Bf16GemmArgs &args, void *d, int splits) {
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    if constexpr (BLOCK_ROW == 256 && BLOCK_COL == 256) {
        constexpr int LDS4 = lds_bytes(256, 256);
        const kittens::gl<T, -1, -1, -1, -1> ga(static_cast<T *>(const_cast<void *>(args.A)), 1, 1,
                                                TRANSA ? args.M : args.K, TRANSA ? args.K : args.M);
        const kittens::gl<T, -1, -1, -1, -1> gb(static_cast<T *>(const_cast<void *>(args.B)), 1, 1,
                                                TRANSB ? args.K : args.N, TRANSB ? args.N : args.K);
        if constexpr (TRANSA && !TRANSB && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && sizeof(OutT) == 2) {
            const int tiles = kittens::ceil_div(args.M, 256) * kittens::ceil_div(args.N, 256);
            // a multiple of NUM_XCDS (tile_of's XCD order), at most one workgroup per CU; one tile per workgroup
            // or less: the non-persistent kernel
            const int cus = std::max(args.cu_count, NUM_XCDS) / NUM_XCDS * NUM_XCDS;
            if (splits == 1 && tiles > cus && args.M < (1 << 23) && args.alpha == 1.f) {
                const auto kp = w4bf_gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, true>;
                hipFuncSetAttribute(reinterpret_cast<const void *>(kp), hipFuncAttributeMaxDynamicSharedMemorySize,
                                    LDS4);
                hipLaunchKernelGGL(kp, dim3(std::min(tiles, cus)), dim3(w4bf::THREADS), LDS4, args.stream, ga, gb,
                                   static_cast<OutT *>(d), static_cast<AuxT *>(const_cast<void *>(args.bias)),
                                   static_cast<AuxT *>(args.aux_gelu), args.alpha, args.beta, args.M, args.N, args.K);
                return;
            }
        }
        const auto kernel = w4bf_gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT>;
        hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, LDS4);
        hipLaunchKernelGGL(kernel, dim3(kittens::ceil_div(args.M, 256), kittens::ceil_div(args.N, 256), splits),
                           dim3(w4bf::THREADS), LDS4, args.stream, ga, gb, static_cast<OutT *>(d),
                           static_cast<AuxT *>(const_cast<void *>(args.bias)), static_cast<AuxT *>(args.aux_gelu),
                           args.alpha, args.beta, args.M, args.N, args.K);
    } else {
        // 256x128 / 128x128 (DEFAULT / split-K partials): w4t, 2 x 2 waves, fragment ring of 2 (256x128) / 4 K steps
        static_assert(BLOCK_COL == 128 && (BLOCK_ROW == 128 || BLOCK_ROW == 256));
        static_assert(EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K);
        launch_w4t<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, BLOCK_ROW / 32, 4, BLOCK_ROW == 256 ? 2 : 4>(
            args, d, splits);
    }
}

template <bool TRANSA, bool TRANSB, typename T, int BM, int BN>
static void dispatch_default(const Bf16GemmArgs &args, const GemmPlan &plan) {
    const bool accumulate = args.beta != 0.f;
    const bool f32        = args.out_dtype == KITTENS_FLOAT32;
    if (plan.splits > 1) {
        launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::SPLIT_K, false, float, float, BM, BN>(
            args, plan.workspace, plan.splits);
        if (f32) {
            launch_reduce<float>(args, plan.workspace, plan.splits);
        } else {
            launch_reduce<in_t<T>>(args, plan.workspace, plan.splits);
        }
        return;
    }
    KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
        KITTENS_BOOL_SWITCH(f32, F32,
            using OutT = std::conditional_t<F32, float, in_t<T>>;
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DEFAULT, ACCUMULATE, OutT, OutT, BM, BN>(
                args, args.C, 1);
    )) // NOLINT(*)
}

template <bool TRANSA, bool TRANSB, typename T>
static bool dispatch_gemm(const Bf16GemmArgs &args, const GemmPlan &plan) {
    const int in_dtype = std::is_same_v<T, kittens::half> ? KITTENS_FLOAT16 : KITTENS_BFLOAT16;
    const bool accumulate = args.beta != 0.f;
    const bool f32        = args.out_dtype == KITTENS_FLOAT32;
    if (!f32 && args.out_dtype != in_dtype) {
        return false;
    }
    switch (plan.epilogue) {
    case GemmEpilogue::DEFAULT:
        if (plan.bn == 256) {
            dispatch_default<TRANSA, TRANSB, T, 256, 256>(args, plan);
        } else if (plan.bm == 256) {
            dispatch_default<TRANSA, TRANSB, T, 256, 128>(args, plan);
        } else {
            dispatch_default<TRANSA, TRANSB, T, 128, 128>(args, plan);
        }
        return true;
    case GemmEpilogue::BIAS:
        // TE's contract for 16-bit GEMMs: bias dtype == D dtype (fp32 bias with fp32 D).
        if (args.bias_dtype != (f32 ? KITTENS_FLOAT32 : in_dtype) || (accumulate && (f32 || !TRANSA))) {
            return false;
        }
        if (f32) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, false, float, float>(args, args.C, 1);
        } else if (!accumulate) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, false, in_t<T>, in_t<T>>(args, args.C, 1);
        } else if constexpr (TRANSA) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, true, in_t<T>, in_t<T>>(args, args.C, 1);
        }
        return true;
    case GemmEpilogue::GELU_AUX:
        if constexpr (TRANSA) {
            if (args.aux_dtype == in_dtype && !accumulate && !f32) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX, false, in_t<T>, in_t<T>>(
                    args, args.C, 1);
                return true;
            }
        }
        return false;
    case GemmEpilogue::GELU_AUX_BIAS:
        if constexpr (TRANSA) {
            if (args.bias_dtype == in_dtype && !accumulate && !f32) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX_BIAS, false, in_t<T>, in_t<T>>(
                    args, args.C, 1);
                return true;
            }
        }
        return false;
    case GemmEpilogue::DGELU:
        if constexpr (!TRANSA && !TRANSB) {
            if (args.aux_dtype == in_dtype && !accumulate && !f32) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DGELU, false, in_t<T>, in_t<T>>(
                    args, args.C, 1);
                return true;
            }
        }
        return false;
    case GemmEpilogue::BGRADB:
        if constexpr (TRANSB) {
            if (args.bias_dtype != args.out_dtype) {
                return false;
            }
            KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
                KITTENS_BOOL_SWITCH(f32, F32,
                    using OutT = std::conditional_t<F32, float, in_t<T>>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BGRADB, ACCUMULATE, OutT, OutT>(
                        args, args.C, 1);
            )) // NOLINT(*)
            return true;
        }
        return false;
    default:
        return false;
    }
}

// DEFAULT GEMMs: the BF_TILES tile x split (1-6, 8; every split >= 1 K block, partials within the workspace; a split
// grid beyond one occupancy round only with >= BF_SPLIT_ROUND_KB K blocks per split) with the least modelled
// busiest-CU time; ties keep the earlier candidate.
static void plan_tile(const Bf16GemmArgs &args, GemmPlan *plan) {
    const int M          = args.M;
    const int N          = args.N;
    const int cu         = std::max(args.cu_count, 1);
    const int nb         = kittens::ceil_div(args.K, BLOCK_K);
    const size_t part    = size_t(M) * N * sizeof(float);
    const int max_splits = M % 8 == 0 ? int(std::min<size_t>(plan->workspace_size / part, MAX_SPLITS)) : 1;
    const int ts[7]      = {1, 2, 3, 4, 5, 6, 8};
    double best = 0;
    for (const BfTile &c : BF_TILES) {
        for (int s : ts) {
            if (s > 1 && (s > args.K / BLOCK_K || s > max_splits)) {
                continue;
            }
            const double wgs  = double(kittens::ceil_div(M, c.bm)) * kittens::ceil_div(N, c.bn) * s;
            const int kb      = kittens::ceil_div(nb, s);
            if (s > 1 && wgs > double(c.occ) * cu && kb < BF_SPLIT_ROUND_KB) {
                continue;
            }
            auto wg_time = [&](double act, double share) {
                return kb * std::max(share * c.tc, c.tb * act) + share * c.f;
            };
            const double slots  = double(cu) * c.occ;
            const double rounds = std::ceil(wgs / slots);
            const double last   = wgs - (rounds - 1) * slots;
            const double full   = c.occ == 2 ? wg_time(2.0, 2.0 * BF_F2) : wg_time(1.0, 1.0);
            const double tail   = last > cu ? wg_time(last / cu, 2.0 * BF_F2) : wg_time(last / cu, 1.0);
            double time = (rounds - 1) * full + tail;
            if (s > 1) {
                time += BF_SA * s * double(M) * N / cu + BF_SB;
            }
            if (best == 0 || time < best) {
                best         = time;
                plan->bm     = c.bm;
                plan->bn     = c.bn;
                plan->splits = s;
            }
        }
    }
}

class Bf16GemmCdna5 final : public Bf16GemmBackend {
 public:
    bool gemm(const Bf16GemmArgs &args) override {
        if (args.a_dtype != args.b_dtype || (args.a_dtype != KITTENS_BFLOAT16 && args.a_dtype != KITTENS_FLOAT16) ||
            (args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.K <= 0) {
            return false;
        }
        const uintptr_t ptrs = reinterpret_cast<uintptr_t>(args.A) | reinterpret_cast<uintptr_t>(args.B) |
                               reinterpret_cast<uintptr_t>(args.C) | reinterpret_cast<uintptr_t>(args.bias) |
                               reinterpret_cast<uintptr_t>(args.aux_gelu);
        if (ptrs % 16 != 0) {
            return false;
        }

        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            plan_tile(args, &plan);
        }
        const bool fp16 = args.a_dtype == KITTENS_FLOAT16;
        if (args.transa && !args.transb) {
            return fp16 ? dispatch_gemm<true, false, kittens::half>(args, plan)
                        : dispatch_gemm<true, false, kittens::bf16>(args, plan);
        }
        if (!args.transa && args.transb) {
            return fp16 ? dispatch_gemm<false, true, kittens::half>(args, plan)
                        : dispatch_gemm<false, true, kittens::bf16>(args, plan);
        }
        return fp16 ? dispatch_gemm<false, false, kittens::half>(args, plan)
                    : dispatch_gemm<false, false, kittens::bf16>(args, plan);
    }
};

}  // namespace te_kittens::cdna5::bf16

Bf16GemmBackend *Bf16GemmBackend::get_cdna5() {
    static te_kittens::cdna5::bf16::Bf16GemmCdna5 impl;
    return &impl;
}
