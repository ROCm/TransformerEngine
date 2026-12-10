/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// BF16 / FP16 GEMM for gfx1250: 4-wave kernels (one wave per SIMD), TDM-filled LDS double buffer, 16x16x32 WMMA.

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "gemm_common.cuh"

namespace te_kittens::cdna5::bf16 {

constexpr int BLOCK_K = 128;
constexpr int K_STEP  = 32;

constexpr int lds_bytes(int bm, int bn) { return 2 * BLOCK_K * (bm + 16 + bn + 16) * 2; }

// Tiles (one 4-wave kernel): 256x256 (every epilogue; persistent for plain TN), 256x128 and 128x128 (DEFAULT /
// split-K partials; 128x128 two workgroups per CU). plan_tile picks the tile and split of DEFAULT GEMMs
// (TileModel; splits 1-6, 8; a split grid beyond one occupancy round only with >= 64 K blocks per split).
constexpr TileModel BF_TILES[] = {{256, 256, 1, 8, 1.532, 1.816, 5.80},
                                  {256, 128, 1, 8, 0.858, 1.215, 6.50},
                                  {128, 128, 2, 8, 0.766, 0.722, 4.50}};
constexpr TileCosts BF_COSTS   = {0.65, 2.5e-4, 5.0, 64};
constexpr int BF_SPLITS[]      = {1, 2, 3, 4, 5, 6, 8};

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


// Load schedules (LoadSched): no load in the first 14 WMMAs of a block, RAW distance 16, WAR guard 9. 256x256 (8 x 8
// fragments per wave, ring of 2 K steps) is hand-tuned: after WMMA p (ks = p / 64, b = p % 64 / 8, a = p % 8), the
// current stage's B fragments 4-7 of step 0 (p 14-20), steps 1-3 (A then B) during the step before; next stage (after
// P2): A of step 0, B 0-3. P1 = 168 is 16 WMMAs after the last current-stage load (152: drained them). The smaller
// tiles' schedules are generated (build_fixed).
constexpr int FIRST = 14;
constexpr int RAW_D = 16;
constexpr int GUARD = 9;

template <typename S>
constexpr typename S::Table table_256() {
    typename S::Table t{};
    t.p1 = 168;
    t.p2 = 222;
    t.ok = true;
    for (int p = 0; p < S::MMAS; p++) {
        if (p >= 14 && p <= 20 && p % 2 == 0) {
            t.at[p] = {B_CUR, 0, 4 + (p - 14) / 2};
        } else if (((p >= 22 && p <= 52) || (p >= 72 && p <= 102)) && p % 2 == 0) {
            const int i = (p - (p <= 52 ? 22 : 72)) / 2;
            t.at[p]     = {i < 8 ? A_CUR : B_CUR, p <= 52 ? 1 : 2, i % 8};
        } else if (p >= 136 && p <= 151) {
            t.at[p] = {p - 136 < 8 ? A_CUR : B_CUR, 3, (p - 136) % 8};
        } else if (p >= 224 && p <= 246 && p % 2 == 0) {
            t.at[p] = {p < 240 ? A_NXT : B_NXT, 0, (p - (p < 240 ? 224 : 240)) / 2};
        }
    }
    return t;
}

// Workgroups per CU: 128x128 runs two (<= 512 VGPRs, 2 x its LDS <= 320 KB), the other tiles one.
constexpr int occ(int fm, int fn) { return fm == 4 && fn == 4 ? 2 : 1; }

// Tile (32 FM) x (32 FN): 2 x 2 waves of (16 FM) x (16 FN), a fragment ring of R K steps per operand.
template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, int FM, int FN,
          int R>
struct TileCfg {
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
    static constexpr int LDS = FM == 8 && FN == 8 ? lds_bytes(256, 256) : OPS > EPI ? OPS : EPI;
    static_assert(OPS <= LDS && EPI <= LDS && LDS <= 320 * 1024);
    using S = LoadSched<FM, FN, BLOCK_K / K_STEP, R * FM, R * FN, FIRST, RAW_D, GUARD>;
    static constexpr typename S::Table TB = FM == 8 && FN == 8 ? table_256<S>() : S::build_fixed();
    static_assert(S::check(TB), "load schedule violates its WAR / RAW / stage invariants");
};

// TN, NN (A MN-major) or NT (A and B MN-major): MN-major fragments by ds_load_tr16_b128 (as many loads as the K-major
// 2 x ds_load_b128, so the load schedule is the same for every layout). 2 LDS stages, one TDM per wave per block (row
// band w >> 1 of operand w & 1), the pipelined_k_loop barriers (wait_tdm<1> at P2: only block j + 2 in flight, never
// drains), StaggerU key n_tile. 256x256 runs every epilogue, the smaller tiles DEFAULT / SPLIT_K.
// PERSIST (256x256 plain 16-bit TN, alpha 1, no split): one workgroup per CU (1-D grid) loops over the tiles (tile_of
// of the tile id); for even k_iters and K % 128 == 0, the second-to-last P1 barrier of a tile issues the next tile's
// K block 0 into stage 0 and phase 3 of the last iteration loads its step-0 fragments; the epilogue stages C through
// the free stage 1 (coalesced copy-out), then the next tile issues its block 1 and starts.
template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int FM, int FN, int R, bool PERSIST = false>
__global__ __launch_bounds__(THREADS, (occ(FM, FN))) __attribute__((amdgpu_waves_per_eu((occ(FM, FN)), (occ(FM, FN)))))
void gemm_kernel(const kittens::gl<T, -1, -1, -1, -1> ga, const kittens::gl<T, -1, -1, -1, -1> gb,
                 OutT *__restrict__ D, AuxT *__restrict__ bias, AuxT *__restrict__ aux, float alpha, float beta,
                 int M, int N, int K) {
    using CFG = TileCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN, R>;
    using S   = typename CFG::S;
    constexpr int BR    = CFG::BR;
    constexpr int BC    = CFG::BC;
    constexpr bool A_MN = CFG::A_MN;
    constexpr bool B_MN = CFG::B_MN;
    constexpr bool BG   = EPILOGUE == GemmEpilogue::BGRADB;
    using ST_A = typename CFG::ST_A;
    using ST_B = typename CFG::ST_B;
    using StT  = typename CFG::StT;
    using FRAG = kittens::rt<T, 16, K_STEP, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x32>;
    // K-major: bytes between consecutive 16-row fragments
    constexpr uint32_t TILE16_A = A_MN ? 0 : 2 * ST_A::idx(16, 0);
    constexpr uint32_t TILE16_B = B_MN ? 0 : 2 * ST_B::idx(16, 0);
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    static_assert(A_MN || ST_A::cols == ST_A::shape::pad_interval);
    static_assert(B_MN || ST_B::cols == ST_B::shape::pad_interval);
    static_assert((FM == 8 && FN == 8) || EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K);
    static_assert(!PERSIST || (FM == 8 && FN == 8 && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE &&
                               sizeof(OutT) == 2), "persistent: 256x256 DEFAULT plain 16-bit output only");

    extern __shared__ kittens::alignment_dummy __shm[];
    kittens::shared_allocator al(reinterpret_cast<int *>(&__shm[0]));
    ST_A &as0 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs0 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A &as1 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs1 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A *As[2] = {&as0, &as1};
    ST_B *Bs[2] = {&bs0, &bs1};

    kittens::sched::lock_simd();

    // Accumulators and fragment rings live across the persistent tile loop.
    kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s> c;
    kittens::rt_ring<FRAG, R * FM> fa;
    kittens::rt_ring<FRAG, R * FN> fb;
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
        // K-major: row lane % 16, 16 columns at 16 * (lane / 16); MN-major (tr16): K row lane % 8 + 16 * (g / 2)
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
    // Full K blocks: wave w moves row band w >> 1 (of 2) of operand w & 1, one transfer per wave per block,
    // wave-uniform. Head block: whole tiles on waves 0 / 1 (zero-filled short K).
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
    const bool bg_on = BG && m_tile == 0;  // the m_tile 0 row of workgroups sums each N column of B once
    float bsum[BG ? FN : 1] = {};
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
    // Load TB.at[p] into its ring slot (current stage par, next stage par ^ 1).
    auto load = [&](auto P, auto PAR) {
        constexpr LoadEv ev = CFG::TB.at[decltype(P)::value];
        constexpr int st    = ev.kind == A_NXT || ev.kind == B_NXT ? decltype(PAR)::value ^ 1 : decltype(PAR)::value;
        if constexpr (ev.kind == A_CUR || ev.kind == A_NXT) {
            load_a(fa.template slot<S::dst_slot(ev)>(), st, ev.idx, ev.ks);
        } else {
            load_b(fb.template slot<S::dst_slot(ev) - S::NA>(), st, ev.idx, ev.ks);
        }
    };
    // Prologue: the next-stage loads of block 0, in the order phase 3 issues them. A prefetched persistent tile has
    // them already (the previous tile's last phase 3).
    if (!PERSIST || !prefetched) {
        static_for<S::MMAS>([&](auto P) {
            constexpr int kind = CFG::TB.at[decltype(P)::value].kind;
            if constexpr (kind == A_NXT || kind == B_NXT) {
                load(P, std::integral_constant<int, 1>{});
            }
        });
    }
    kittens::sched::compiler_fence();

    pipelined_k_loop<S::MMAS, GUARD, 1, CFG::TB>(
        k_iters,
        [&](auto P, auto) {
            constexpr int p  = decltype(P)::value;
            constexpr int ks = p / S::W;
            constexpr int b  = p % S::W / FM;
            constexpr int a  = p % FM;
            kittens::mma_ABt_base<false, (a + 1 < FM)>(c.tiles[a][b], fa.template slot<S::slot_a(ks, a)>().tiles[0][0],
                                                      fb.template slot<S::slot_b(ks, b) - S::NA>().tiles[0][0],
                                                      c.tiles[a][b]);
            kittens::sched::compiler_fence();
            if constexpr (BG && a == 0) {
                // BGRADB: column sums of B (bias gradient), at the first use of each B fragment; the two waves
                // sharing an N half split the K steps (warp_m 0: steps 0-1, warp_m 1: steps 2-3)
                if (bg_on && ks / 2 == warp_m) {
                    kittens::row_sum_partial(bsum[b], fb.template slot<S::slot_b(ks, b) - S::NA>().tiles[0][0]);
                }
            }
        },
        load,
        [&](auto PAR, int it) {
            if (PERSIST && pf && it + 2 == k_iters) {
                fill_next(PAR);  // the next tile's block 0 (stage 0); the last P1 issues a NULL
            } else {
                fill(PAR, it + 2);
            }
        },
        [](auto) {},
        [&](auto Q) {
            // A slots only at their last read of a K step
            constexpr int q  = decltype(Q)::value;
            constexpr int qk = q / S::W;
            keep_live16(fb.template slot<S::slot_b(qk, q % S::W / FM) - S::NA>());
            if constexpr (q % S::W >= S::W - FM) {
                keep_live16(fa.template slot<S::slot_a(qk, q % FM)>());
            }
        });

    if constexpr (!PERSIST) {
        kittens::sync::wait_tdm<0>();
    }
    kittens::sync::wait_ds<0>();
    const int row0  = warp_m * 16 * FM + 8 * (lane / 16);
    const int col0  = warp_n * 16 * FN + lane % 16;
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
        kittens::sync::sync();  // every wave has finished reading stage 1 (wait_ds above)
        stage_acc<FM, FN, BR, StT>(lds1, c, row0, col0, alpha, false);  // alpha == 1 (launcher)
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        if (e_rem_m < BR || e_rem_n < BC || M % 8 != 0) {
            gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, true, THREADS>(
                lds1, D, bias, aux, alpha, beta, M, N, te.m, te.n);
        } else {
            w4_copy_out<BR * sizeof(StT) + 16>(lds1, D, M, te.m, te.n);  // M < 2^23 (launcher)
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
        store_partials<FM, FN>(ws, c, row0, col0, M, edge, m_rem, n_rem);
        return;
    }
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&__shm[0]));
    if constexpr (BG) {
        // BGRADB: combine the 4 lane-partial sums of every N column (2 K halves x 2 waves) through LDS, then store the
        // column sums of this N tile (m_tile 0 workgroups only).
        if (bg_on) {
            kittens::sync::sync();
#pragma unroll
            for (int t = 0; t < FN; t++) {
                const int p = (warp_m * 2 + lane / 16) * BC + warp_n * 16 * FN + t * 16 + lane % 16;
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
    // Plain (bf16 / fp16) staging: alpha applied before the one rounding (no PLAIN_ALPHA epilogue); NN / NT always,
    // TN only for alpha != 1 (a uniform branch: the alpha == 1 loop is the unscaled one).
    staged_epilogue<BR, BC, FM, FN, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(
        lds0, c, row0, col0, !TRANSA || alpha != 1.f, edge, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
    return;
    }  // tile loop
}

// BM x BN tile: 256x256 (persistent for plain TN when the tiles outnumber the CUs), 256x128 / 128x128 (DEFAULT /
// split-K partials; fragment ring of 2 / 4 K steps).
template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int BM = 256, int BN = 256>
static void launch_gemm(const Bf16GemmArgs &args, void *d, int splits) {
    constexpr int FM = BM / 32;
    constexpr int FN = BN / 32;
    constexpr int R  = BM == 256 ? 2 : 4;
    const kittens::gl<T, -1, -1, -1, -1> ga(static_cast<T *>(const_cast<void *>(args.A)), 1, 1,
                                            TRANSA ? args.M : args.K, TRANSA ? args.K : args.M);
    const kittens::gl<T, -1, -1, -1, -1> gb(static_cast<T *>(const_cast<void *>(args.B)), 1, 1,
                                            TRANSB ? args.K : args.N, TRANSB ? args.N : args.K);
    auto launch = [&](auto kernel, dim3 grid) {
        launch_kernel(kernel, grid, TileCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN, R>::LDS, args.stream,
                      ga, gb, static_cast<OutT *>(d), static_cast<AuxT *>(const_cast<void *>(args.bias)),
                      static_cast<AuxT *>(args.aux_gelu), args.alpha, args.beta, args.M, args.N, args.K);
    };
    if constexpr (BM == 256 && BN == 256 && TRANSA && !TRANSB && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE &&
                  sizeof(OutT) == 2) {
        // a multiple of NUM_XCDS (tile_of's XCD order), at most one workgroup per CU; one tile per workgroup or less:
        // the non-persistent kernel
        const int tiles = kittens::ceil_div(args.M, 256) * kittens::ceil_div(args.N, 256);
        const int cus   = std::max(args.cu_count, NUM_XCDS) / NUM_XCDS * NUM_XCDS;
        if (splits == 1 && tiles > cus && args.M < (1 << 23) && args.alpha == 1.f) {
            launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R, true>,
                   dim3(std::min(tiles, cus)));
            return;
        }
    }
    launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R>,
           dim3(kittens::ceil_div(args.M, BM), kittens::ceil_div(args.N, BN), splits));
}

template <bool TRANSA, bool TRANSB, typename T, int BM, int BN>
static void dispatch_default(const Bf16GemmArgs &args, const GemmPlan &plan) {
    if (plan.splits > 1) {
        launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::SPLIT_K, false, float, float, BM, BN>(args, plan.workspace,
                                                                                           plan.splits);
        launch_reduce(args, plan.workspace, plan.splits);
        return;
    }
    KITTENS_BOOL_SWITCH(args.beta != 0.f, ACCUMULATE,
        KITTENS_BOOL_SWITCH(args.out_dtype == KITTENS_FLOAT32, F32,
            using OutT = std::conditional_t<F32, float, in_t<T>>;
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DEFAULT, ACCUMULATE, OutT, OutT, BM, BN>(args, args.C, 1);
    )) // NOLINT(*)
}

template <bool TRANSA, bool TRANSB, typename T>
static bool dispatch_gemm(const Bf16GemmArgs &args, const GemmPlan &plan) {
    using IT              = in_t<T>;
    const int in_dtype    = std::is_same_v<T, kittens::half> ? KITTENS_FLOAT16 : KITTENS_BFLOAT16;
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
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, false, IT, IT>(args, args.C, 1);
        } else if constexpr (TRANSA) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, true, IT, IT>(args, args.C, 1);
        }
        return true;
    case GemmEpilogue::GELU_AUX:
    case GemmEpilogue::GELU_AUX_BIAS:
        // TN, 16-bit D and aux (GELU_AUX_BIAS: bias dtype == aux dtype, plan_gemm)
        if constexpr (TRANSA) {
            if (args.aux_dtype != in_dtype || accumulate || f32) {
                return false;
            }
            if (plan.epilogue == GemmEpilogue::GELU_AUX) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX, false, IT, IT>(args, args.C, 1);
            } else {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX_BIAS, false, IT, IT>(args, args.C, 1);
            }
            return true;
        }
        return false;
    case GemmEpilogue::DGELU:
        if constexpr (!TRANSA && !TRANSB) {
            if (args.aux_dtype == in_dtype && !accumulate && !f32) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DGELU, false, IT, IT>(args, args.C, 1);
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
                    using OutT = std::conditional_t<F32, float, IT>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BGRADB, ACCUMULATE, OutT, OutT>(args, args.C, 1);
            )) // NOLINT(*)
            return true;
        }
        return false;
    default:
        return false;
    }
}

class Bf16GemmCdna5 final : public Bf16GemmBackend {
 public:
    bool gemm(const Bf16GemmArgs &args) override {
        if (args.a_dtype != args.b_dtype || (args.a_dtype != KITTENS_BFLOAT16 && args.a_dtype != KITTENS_FLOAT16) ||
            (args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.K <= 0 ||
            !aligned16(args.A, args.B, args.C, args.bias, args.aux_gelu)) {
            return false;
        }
        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            plan_tile(BF_TILES, BF_SPLITS, BF_COSTS, BLOCK_K, 0., args.M, args.N, args.K, args.cu_count, &plan);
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
