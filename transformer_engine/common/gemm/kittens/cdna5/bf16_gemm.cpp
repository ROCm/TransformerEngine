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

namespace te_kittens::cdna5::bf16 {

constexpr int BLOCK_K = 128;
constexpr int K_STEP  = 32;

constexpr int lds_bytes(int bm, int bn) { return 2 * BLOCK_K * (bm + 16 + bn + 16) * 2; }

constexpr int FILL_LEAD   = 8;
constexpr int MC_SIGNAL   = 48;
constexpr int MC_CLUSTERS = 8;
constexpr int MC_FILL_NUM = 15;
constexpr int MC_FILL_DEN = 16;
constexpr int MC_PITCH    = 128;
constexpr int NARROW_BM   = 160;
constexpr int NARROW_P1   = 37;
constexpr int NARROW_P2   = 114;
constexpr int mc_dim(int fm, int fn) { return STRICT_ISA ? 1 : fm == 8 || fn == 8 ? 4 : fm == 4 && fn == 4 ? 2 : 1; }
constexpr bool CLUSTER_SPLIT = !STRICT_ISA;
#ifdef __HIP_DEVICE_COMPILE__
constexpr bool REDUCE_SPLIT = STRICT_ISA;
#else
constexpr bool REDUCE_SPLIT = true;
#endif

constexpr SplitRule BF_SPLIT_CLUSTER = {1024, 0, 0, SPLIT_CLUSTER};
constexpr SplitRule BF_SPLIT_REDUCE  = {4096, 3072, 8192};

template <typename T>
using in_t = std::conditional_t<std::is_same_v<T, kittens::half>, _Float16, __bf16>;

template <bool MN, int WIDTH>
using op_shape = std::conditional_t<MN && WIDTH == 128, kittens::ducks::st_shape::st_16x32_padded<128, 16>,
                                    kittens::ducks::st_shape::st_16x32_padded<>>;

template <int PARTS, typename T, int ROWS, int COLS, typename Shape, typename GL>
__device__ inline void tdm_part_desc(kittens::v4u32 &g0, kittens::v8u32 &g1, kittens::st<T, ROWS, COLS, Shape> &dst,
                                     const GL &src, const kittens::coord<> &idx, int tensor_rows, int tensor_cols,
                                     int row_stride, int part, uint32_t count, uint32_t mask = 0u) {
    using ST = kittens::st<T, ROWS, COLS, Shape>;
    constexpr int R = ROWS / PARTS;
    static_assert(ROWS % PARTS == 0 && (R * COLS) % Shape::pad_interval == 0);
    const int r0        = part * R;
    const int64_t row   = (int64_t(idx.b) * src.depth() + idx.d) * src.rows() + idx.r * ROWS + r0;
    const T *base       = src.raw_ptr + (row * src.cols() + idx.c * COLS);
    const int rows_left = tensor_rows - r0;
    kittens::build_tdm_descriptor_2d<Shape, R, COLS, T, false>(g0, g1, base, &dst.data[ST::idx(r0, 0)],
                                                               rows_left > 0 ? rows_left : 0, tensor_cols, row_stride,
                                                               mask, 0, rows_left > 0 ? count : 0u);
}

__device__ __forceinline__ void tdm_issue(const kittens::v4u32 &g0, const kittens::v8u32 &g1) {
    kittens::v4u32 g2 = {0, 0, 0, 0};
    kittens::v4u32 g3 = {0, 0, 0, 0};
    kittens::emit_tensor_load_to_lds(g0, g1, g2, g3);
}

template <typename FRAG>
__device__ __forceinline__ void load_frag16(FRAG &dst, uint32_t addr) {
    kittens::u32x4 *d = reinterpret_cast<kittens::u32x4 *>(dst.tiles[0][0].data);
    d[0] = *lds_ptr<kittens::u32x4>(addr);
    d[1] = *lds_ptr<kittens::u32x4>(addr + 16);
}

template <typename ST, typename FRAG>
__device__ __forceinline__ void load_k_step_tr16(FRAG &dst, uint32_t base, int f, int ks) {
#pragma unroll
    for (int x = 0; x < 2; x++) {
        *reinterpret_cast<vec8<short> *>(&dst.tiles[0][0].data[4 * x]) = __builtin_amdgcn_ds_load_tr16_b128_v8i16(
            lds_ptr<vec8<short>>(base + 2 * ST::idx(ks * K_STEP + 8 * x, 16 * f)));
    }
}

template <typename FRAG>
__device__ __forceinline__ void keep_live16(const FRAG &t) {
    keep_live(t.tiles[0][0]);
}

template <typename FRAG>
__device__ __forceinline__ void row_sum_partial(float &acc, const FRAG &t) {
    const uint32_t *w = reinterpret_cast<const uint32_t *>(t.tiles[0][0].data);
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 8; r++) {
        if constexpr (std::is_same_v<typename FRAG::T, kittens::bf16>) {
            s += __uint_as_float(w[r] << 16) + __uint_as_float(w[r] & 0xffff0000u);
        } else {
            const auto h = __builtin_bit_cast(_Float16 __attribute__((ext_vector_type(2))), w[r]);
            s += static_cast<float>(h[0]) + static_cast<float>(h[1]);
        }
    }
    acc += s;
}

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

constexpr int occ(int fm, int fn) { return fm == 4 && fn == 4 ? 2 : 1; }

template <int CL>
__device__ __forceinline__ TileCoord cluster_tile(int id, int gx, int gy, int gz) {
    if constexpr (CL == 1) {
        return tile_of(id, gx, gy, gz);
    } else {
        const TileCoord c = tile_of(id, gx / CL, gy / CL, gz);
        return TileCoord{c.m * CL + int(blockIdx.x % CL), c.n * CL + int(blockIdx.y % CL), c.z};
    }
}

template <bool RAGGED_K>
struct GroupTab {
    const void *a[MAX_GROUPS];
    const void *b[MAX_GROUPS];
    void *d[MAX_GROUPS];
    void *bias[MAX_GROUPS];
    int dim[MAX_GROUPS];
    int end[MAX_GROUPS];
    int groups;
    int cl;
    int spread;
};

template <bool SKC, int CL, typename GL, typename OutT, typename AuxT, bool RAGGED_K>
__device__ __forceinline__ int group_seat(int splits, GL &ga, GL &gb, OutT *__restrict__ &D, AuxT *__restrict__ &bias,
                                          int &N, int &K, const GroupTab<RAGGED_K> &tab) {
    const int unit = SKC ? (xcd_order(blockIdx.x, gridDim.x) * SPLIT_CLUSTER + int(blockIdx.z)) / splits
                     : tab.spread ? int(blockIdx.x) / CL
                                  : xcd_order(int(blockIdx.x) / CL, int(gridDim.x) / CL);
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
    ga.raw_ptr = static_cast<decltype(ga.raw_ptr)>(const_cast<void *>(tab.a[g]));
    gb.raw_ptr = static_cast<decltype(gb.raw_ptr)>(const_cast<void *>(tab.b[g]));
    D          = static_cast<OutT *>(tab.d[g]);
    bias       = static_cast<AuxT *>(tab.bias[g]);
    if constexpr (RAGGED_K) {
        K                = tab.dim[g];
        ga.rows_internal = K;
    } else {
        N = tab.dim[g];
    }
    gb.rows_internal = tab.dim[g];
    return SKC || !tab.spread ? unit - first : xcd_order(unit - first, tab.end[g] - first);
}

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
    static constexpr int EPI = stage_bytes<StT>(BR, BC);
    static constexpr int LDS = FM == 8 && FN == 8 ? lds_bytes(256, 256) : OPS > EPI ? OPS : EPI;
    static_assert(OPS <= LDS && EPI <= LDS && occ(FM, FN) * LDS <= CU_LDS_BYTES);
    using S = LoadSched<FM, FN, BLOCK_K / K_STEP, R * FM, R * FN, FIRST, RAW_D, GUARD>;
    static constexpr typename S::Table TB = FM == 8 && FN == 8      ? table_256<S>()
                                            : 32 * FM == NARROW_BM ? S::build_p(NARROW_P1, NARROW_P2)
                                                                   : S::build_fixed();
    static_assert(S::check(TB), "load schedule violates its WAR / RAW / stage invariants");
};

template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int FM, int FN, int R, bool PERSIST = false, bool CLUSTER = false, typename... TAB>
__global__ KITTENS_CLUSTER_DIMS((!CLUSTER ? 0 : EPILOGUE == GemmEpilogue::SPLIT_K ? 1 : mc_dim(FM, FN)),
                                (!CLUSTER ? 0 : EPILOGUE == GemmEpilogue::SPLIT_K ? 1 : mc_dim(FM, FN)),
                                (!CLUSTER ? 0 : EPILOGUE == GemmEpilogue::SPLIT_K ? SPLIT_CLUSTER : 1))
__launch_bounds__(THREADS, (occ(FM, FN))) __attribute__((amdgpu_waves_per_eu((occ(FM, FN)), (occ(FM, FN)))))
void gemm_kernel(kittens::gl<T, -1, -1, -1, -1> ga, kittens::gl<T, -1, -1, -1, -1> gb, OutT *__restrict__ D,
                 AuxT *__restrict__ bias, AuxT *__restrict__ aux, float alpha, float beta, int M, int N, int K,
                 int splits, TAB... tab) {
    using CFG = TileCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN, R>;
    using S   = typename CFG::S;
    constexpr int BR    = CFG::BR;
    constexpr int BC    = CFG::BC;
    constexpr bool A_MN = CFG::A_MN;
    constexpr bool B_MN = CFG::B_MN;
    constexpr bool BG      = EPILOGUE == GemmEpilogue::BGRADB;
    constexpr bool SPLIT   = EPILOGUE == GemmEpilogue::SPLIT_K;
    constexpr bool MC      = CLUSTER && !SPLIT;
    constexpr bool SKC     = CLUSTER && SPLIT;
    constexpr bool GROUPED = sizeof...(TAB) != 0;
    using ST_A = typename CFG::ST_A;
    using ST_B = typename CFG::ST_B;
    using StT  = typename CFG::StT;
    using FRAG = kittens::rt<T, 16, K_STEP, kittens::ducks::rt_layout::row, kittens::ducks::rt_shape::rt_16x32>;
    constexpr uint32_t TILE16_A = A_MN ? 0 : 2 * ST_A::idx(16, 0);
    constexpr uint32_t TILE16_B = B_MN ? 0 : 2 * ST_B::idx(16, 0);
    static_assert(!(TRANSA && TRANSB), "TN / NN / NT only");
    static_assert(A_MN || ST_A::cols == ST_A::shape::pad_interval);
    static_assert(B_MN || ST_B::cols == ST_B::shape::pad_interval);
    static_assert((FM == 8 && FN == 8) || EPILOGUE == GemmEpilogue::DEFAULT || EPILOGUE == GemmEpilogue::SPLIT_K);
    static_assert(!PERSIST || (FM == 8 && FN == 8 && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE &&
                               sizeof(OutT) == 2), "persistent: 256x256 DEFAULT plain 16-bit output only");
    static_assert(!MC || (!BG && mc_dim(FM, FN) > 1));
    static_assert(!GROUPED || !PERSIST);
    static_assert(!SKC || (std::is_same_v<AuxT, float> && !ACCUMULATE && SPLIT_CLUSTER == MAX_SPLITS));
    constexpr int CL = MC ? mc_dim(FM, FN) : 1;

    extern __shared__ kittens::alignment_dummy __shm[];
    kittens::shared_allocator al(reinterpret_cast<int *>(&__shm[0]));
    ST_A &as0 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs0 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A &as1 = al.allocate_in<kittens::segment<0>, ST_A>();
    ST_B &bs1 = al.allocate_in<kittens::segment<0>, ST_B>();
    ST_A *As[2] = {&as0, &as1};
    ST_B *Bs[2] = {&bs0, &bs1};

    kittens::sched::lock_simd();

    kittens::rt_fl<FM * 16, FN * 16, kittens::col_l, kittens::rt_16x16_s> c;
    rt_ring<FRAG, R * FM> fa;
    rt_ring<FRAG, R * FN> fb;
    int g_tile = 0;
    if constexpr (GROUPED) {
        g_tile = group_seat<SKC, CL>(splits, ga, gb, D, bias, N, K, tab...);
    }
    const int n_tiles = kittens::ceil_div(M, BR) * kittens::ceil_div(N, BC) / (CL * CL);
    const TileCoord gc = GROUPED && MC ? tile_at(g_tile, kittens::ceil_div(kittens::ceil_div(M, BR), CL),
                                                 kittens::ceil_div(kittens::ceil_div(N, BC), CL))
                                       : TileCoord{};
    const int in_m = GROUPED ? std::min(kittens::ceil_div(M, BR) - gc.m * CL, CL) : CL;
    const int in_n = GROUPED ? std::min(kittens::ceil_div(N, BC) - gc.n * CL, CL) : CL;
    const uint32_t a_all  = ((1u << CL * CL) - 1u) / ((1u << CL) - 1u);
    const uint32_t a_mask = !MC ? 0u : !GROUPED ? a_all << blockIdx.x % CL
                            : in_n > 1 ? (a_all & ((1u << CL * in_n) - 1u)) << blockIdx.x % CL : 0u;
    const uint32_t b_mask = !MC ? 0u : !GROUPED ? ((1u << CL) - 1u) << CL * (blockIdx.y % CL)
                            : in_m > 1 ? ((1u << in_m) - 1u) << CL * (blockIdx.y % CL) : 0u;
    int t_id          = blockIdx.x / CL;
    bool prefetched   = false;
    const auto g_pw = (warpid_uniform() & 1) != 0 ? gb : ga;
    for (;;) {
    const int sk_tile  = SKC ? (xcd_order(blockIdx.x, gridDim.x) * SPLIT_CLUSTER + int(blockIdx.z)) / splits : 0;
    const bool sk_idle = SKC && sk_tile >= unit_count(n_tiles, tab...);
    TileCoord tc = PERSIST ? cluster_tile<CL>(t_id, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1)
                   : MC    ? cluster_tile<CL>(blockIdx.x / CL + gridDim.x / CL * (blockIdx.y / CL +
                                                                                 gridDim.y / CL * blockIdx.z),
                                              gridDim.x, gridDim.y, gridDim.z)
                   : SKC   ? tile_at(sk_idle ? 0 : sk_tile, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC))
                           : workgroup_tile();
    if constexpr (GROUPED && MC) {
        tc = TileCoord{gc.m * CL + int(blockIdx.x % CL), gc.n * CL + int(blockIdx.y % CL), 0};
    } else if constexpr (GROUPED) {
        tc = tile_at(sk_idle ? 0 : g_tile, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC));
    }
    if constexpr (SKC) {
        tc.z = int(blockIdx.z) % splits;
    }
    const int m_tile   = tc.m;
    const int n_tile   = tc.n;
    const int wid      = warpid_uniform();
    const int warp_m   = wid / 2;
    const int warp_n   = wid % 2;
    const int num_kb   = kittens::ceil_div(K, BLOCK_K);
    int kb0     = 0;
    int k_iters = num_kb;
    if constexpr (SPLIT) {
        const int slices = SKC ? splits : int(gridDim.z);
        kb0     = num_kb * tc.z / slices;
        k_iters = num_kb * (tc.z + 1) / slices - kb0;
    }
    if constexpr (SKC) {
        if (sk_idle || k_iters <= 0) {
            kittens::sync::sync();
            if (wid == 0) {
                kittens::cluster::arrive();
            }
            kittens::cluster::wait();
            return;
        }
    } else if (k_iters <= 0 || m_tile >= kittens::ceil_div(M, BR) || n_tile >= kittens::ceil_div(N, BC)) {
        return;
    }
    const int su   = MC && CL == 2 ? 0 : stagger_shift(n_tile / CL, k_iters);
    const int lane = kittens::laneid();

    uint32_t a_base[2];
    uint32_t b_base[2];
#pragma unroll
    for (int st = 0; st < 2; st++) {
        const int g = lane / 8;
        a_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(As[st]->data)) +
                     2 * (A_MN ? ST_A::idx(lane % 8 + 16 * (g / 2), warp_m * 16 * FM + 8 * (g % 2))
                               : ST_A::idx(warp_m * 16 * FM + lane % 16, 16 * (lane / 16)));
        b_base[st] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Bs[st]->data)) +
                     2 * (B_MN ? ST_B::idx(lane % 8 + 16 * (g / 2), warp_n * 16 * FN + 8 * (g % 2))
                               : ST_B::idx(warp_n * 16 * FN + lane % 16, 16 * (lane / 16)));
        own_vgpr(a_base[st]);
        own_vgpr(b_base[st]);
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
    const bool is_b = (wid & 1) != 0;
    const int half  = wid >> 1;
    constexpr bool PW = PERSIST && std::is_same_v<ST_A, ST_B> && !A_MN && !B_MN;
    auto g_op         = g_pw;
    g_op.raw_ptr -= size_t(back);
    const int op_tile = is_b ? n_tile : m_tile;
    const int op_rem  = PERSIST && MC ? BR : is_b ? n_rem : m_rem;
    const uint32_t op_mask = is_b ? b_mask : a_mask;
    const int t_next = t_id + int(gridDim.x) / CL;
    const bool pf    = PERSIST && t_next < n_tiles && k_iters % 2 == 0 && k_head == 0;
    const TileCoord tn = pf ? cluster_tile<CL>(t_next, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1) : tc;
    const int t_op_n   = is_b ? tn.n : tn.m;
    kittens::v4u32 fg0;
    kittens::v8u32 fg1;
    auto fill_desc = [&](int st, int i) {
        const bool nx      = pf && i == k_iters;
        const int kblk     = nx ? 0 : kb0 + stagger_k(i, su, k_iters);
        const uint32_t cnt = uint32_t(nx || i < k_iters);
        if constexpr (PW) {
            tdm_part_desc<2>(fg0, fg1, *(is_b ? reinterpret_cast<ST_A *>(Bs[st]) : As[st]), g_op,
                             {0, 0, nx ? t_op_n : op_tile, kblk},
                             nx ? (MC ? BR : (is_b ? N : M) - t_op_n * BR) : op_rem, K, K, half, cnt, op_mask);
        } else if (is_b) {
            const int nt = nx ? tn.n : n_tile;
            const int nr = N - nt * BC;
            tdm_part_desc<2>(fg0, fg1, *Bs[st], gb_k, {0, 0, B_MN ? kblk : nt, B_MN ? nt : kblk}, B_MN ? K : nr,
                             B_MN ? nr : K, B_MN ? N : K, half, cnt, b_mask);
        } else {
            const int mt = nx ? tn.m : m_tile;
            const int mr = M - mt * BR;
            tdm_part_desc<2>(fg0, fg1, *As[st], ga_k, {0, 0, A_MN ? kblk : mt, A_MN ? mt : kblk}, A_MN ? K : mr,
                             A_MN ? mr : K, A_MN ? M : K, half, cnt, a_mask);
        }
    };
    if constexpr (MC) {
        if (wid == 0) {
            kittens::cluster::arrive();
        }
        kittens::cluster::wait();
        kittens::sched::compiler_fence();
    }
    if constexpr (PW) {
        if (!prefetched && wid < 2) {
            kittens::tdm::load_async(*(is_b ? reinterpret_cast<ST_A *>(Bs[0]) : As[0]), g_pw, {0, 0, op_tile, 0},
                                     op_rem, kx0, K, op_mask, 1);
        }
    }
    if (!PERSIST || !prefetched) {
        if (!PW && wid == 0) {
            kittens::tdm::load_async(*As[0], kb0 == 0 ? ga : ga_k, {0, 0, A_MN ? kb0 : m_tile, A_MN ? m_tile : kb0},
                                     A_MN ? kx0 : m_rem, A_MN ? m_rem : kx0, A_MN ? M : K, a_mask, 1);
        }
        if (!PW && wid == 1) {
            kittens::tdm::load_async(*Bs[0], kb0 == 0 ? gb : gb_k, {0, 0, B_MN ? kb0 : n_tile, B_MN ? n_tile : kb0},
                                     B_MN ? kx0 : n_rem, B_MN ? n_rem : kx0, B_MN ? N : K, b_mask, 1);
        }
        kittens::sync::wait_tdm<0>();
        kittens::sched::compiler_fence();
        kittens::sync::sync();
        kittens::sched::compiler_fence();
    }
    fill_desc(1, 1);
    tdm_issue(fg0, fg1);
    kittens::sched::compiler_fence();

    kittens::zero(c);
    const bool bg_on = BG && m_tile == 0;
    float bsum[BG ? FN : 1] = {};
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
    auto load = [&](auto P, auto PAR) {
        constexpr LoadEv ev = CFG::TB.at[decltype(P)::value];
        constexpr int st    = ev.kind == A_NXT || ev.kind == B_NXT ? decltype(PAR)::value ^ 1 : decltype(PAR)::value;
        if constexpr (ev.kind == A_CUR || ev.kind == A_NXT) {
            load_a(fa.template slot<S::dst_slot(ev)>(), st, ev.idx, ev.ks);
        } else {
            load_b(fb.template slot<S::dst_slot(ev) - S::NA>(), st, ev.idx, ev.ks);
        }
    };
    if (!PERSIST || !prefetched) {
        static_for<S::MMAS>([&](auto P) {
            constexpr int kind = CFG::TB.at[decltype(P)::value].kind;
            if constexpr (kind == A_NXT || kind == B_NXT) {
                load(P, std::integral_constant<int, 1>{});
            }
        });
    }
    kittens::sched::compiler_fence();

    int it_cur = 0;
    pipelined_k_loop<S::MMAS, GUARD, 1, CFG::TB>(
        k_iters,
        [&](auto P, auto PAR) {
            constexpr int p  = decltype(P)::value;
            constexpr int ks = p / S::W;
            constexpr int b  = p % S::W / FM;
            constexpr int a  = p % FM;
            kittens::mma_ABt_base<false, (a + 1 < FM)>(c.tiles[a][b], fa.template slot<S::slot_a(ks, a)>().tiles[0][0],
                                                      fb.template slot<S::slot_b(ks, b) - S::NA>().tiles[0][0],
                                                      c.tiles[a][b]);
            kittens::sched::compiler_fence();
            if constexpr (MC) {
                if constexpr (p == (CFG::TB.p1 >= MC_SIGNAL ? CFG::TB.p1 - MC_SIGNAL : 0)) {
                    if (wid == 0) {
                        kittens::cluster::arrive();
                    }
                }
            }
            if constexpr (BG && a == 0) {
                if (bg_on && ks / 2 == warp_m) {
                    row_sum_partial(bsum[b], fb.template slot<S::slot_b(ks, b) - S::NA>());
                }
            }
            if constexpr (p == CFG::TB.p1 - FILL_LEAD) {
                fill_desc(decltype(PAR)::value, it_cur + 2);
                kittens::sched::compiler_fence();
            }
        },
        load,
        [&](auto, int it) {
            if constexpr (MC) {
                kittens::cluster::wait();
                kittens::sched::compiler_fence();
            }
            tdm_issue(fg0, fg1);
            it_cur = it + 1;
        },
        [](auto) {},
        [&](auto Q) {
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
        static_assert(stage_bytes<StT>(BR, BC) <= sizeof(ST_A) + sizeof(ST_B));
        const uint32_t lds1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(As[1]->data));
        int t_cur = t_id;
        asm volatile("" : "+s"(t_cur));
        const TileCoord te = cluster_tile<CL>(t_cur, kittens::ceil_div(M, BR), kittens::ceil_div(N, BC), 1);
        const int e_rem_m  = M - te.m * BR;
        const int e_rem_n  = N - te.n * BC;
        kittens::sync::sync();
        stage_acc<FM, FN, BR, StT>(lds1, c, row0, col0, alpha, false);
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        if constexpr (MC) {
            w4_copy_out<stage_stride<StT>(BR)>(lds1, D, M, te.m, te.n);
        } else if (e_rem_m < BR || e_rem_n < BC || M % 8 != 0) {
            gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false, true, THREADS>(
                lds1, D, bias, aux, alpha, beta, M, N, te.m, te.n);
        } else {
            w4_copy_out<stage_stride<StT>(BR)>(lds1, D, M, te.m, te.n);
        }
        if (t_cur + int(gridDim.x) / CL >= n_tiles) {
            kittens::sync::wait_tdm<0>();
            return;
        }
        kittens::sync::wait_ds<0>();
        kittens::sync::sync();
        t_id       = t_cur + int(gridDim.x) / CL;
        prefetched = pf;
        continue;
    }
    const uint32_t lds0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&__shm[0]));
    if constexpr (SKC) {
        float *part = slice_frags<FM, FN>(aux, size_t(sk_tile) * (splits - 1));
        if (tc.z > 0) {
            store_slice<FM, FN>(part + (tc.z - 1) * (BR * BC), c);
            kittens::sync::wait_store<0>();
        }
        kittens::sched::compiler_fence();
        kittens::sync::sync();
        if (wid == 0) {
            kittens::cluster::arrive();
        }
        kittens::cluster::wait();
        kittens::sched::compiler_fence();
        if (tc.z > 0) {
            return;
        }
        for (int z = 1; z < splits; z++) {
            add_slice<FM, FN>(c, part + (z - 1) * (BR * BC));
        }
        using PlT = std::conditional_t<std::is_same_v<OutT, in_t<T>>, OutT, float>;
        if (beta != 0.f) {
            staged_epilogue<BR, BC, FM, FN, float, GemmEpilogue::DEFAULT, true, OutT, AuxT, false>(
                lds0, c, row0, col0, false, edge, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
        } else {
            staged_epilogue<BR, BC, FM, FN, PlT, GemmEpilogue::DEFAULT, false, OutT, AuxT, false>(
                lds0, c, row0, col0, !TRANSA || alpha != 1.f, edge, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
        }
        return;
    } else if constexpr (SPLIT) {
        float *ws = reinterpret_cast<float *>(D) + size_t(tc.z) * M * N + size_t(n_tile) * BC * M + size_t(m_tile) * BR;
        store_partials<FM, FN>(ws, c, row0, col0, M, edge, m_rem, n_rem);
        return;
    }
    if constexpr (BG) {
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
    staged_epilogue<BR, BC, FM, FN, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, false>(
        lds0, c, row0, col0, !TRANSA || alpha != 1.f, edge, D, bias, aux, alpha, beta, M, N, m_tile, n_tile);
    return;
    }
}

static bool mc_pitch(const Bf16GemmArgs &args) {
    return (args.transa ? args.K : args.M) % MC_PITCH == 0 && (args.transb ? args.N : args.K) % MC_PITCH == 0 &&
           !strict_device();
}

static bool mc_grid(const Bf16GemmArgs &args, int cl, dim3 grid) {
    return cl > 1 && grid.x % cl == 0 && grid.y % cl == 0 && int(grid.x * grid.y * grid.z) >= MC_CLUSTERS * cl * cl &&
           mc_pitch(args) && !reduced_cus(args.cu_count);
}

template <bool TRANSA, bool TRANSB, typename T, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT, typename AuxT,
          int BM = 256, int BN = 256, bool SKC = false, typename... TAB>
static void launch_gemm(const Bf16GemmArgs &args, void *d, int splits, void *workspace = nullptr,
                        const TAB &...tab) {
    constexpr int FM = BM / 32;
    constexpr int FN = BN / 32;
    constexpr int R  = BM == 256 ? 2 : 4;
    constexpr bool GROUPED = sizeof...(TAB) != 0;
    const kittens::gl<T, -1, -1, -1, -1> ga(static_cast<T *>(const_cast<void *>(args.A)), 1, 1,
                                            TRANSA ? args.M : args.K, TRANSA ? args.K : args.M);
    const kittens::gl<T, -1, -1, -1, -1> gb(static_cast<T *>(const_cast<void *>(args.B)), 1, 1,
                                            TRANSB ? args.K : args.N, TRANSB ? args.N : args.K);
    auto launch = [&](auto kernel, dim3 grid, bool persistent, bool multicast) {
        *args.info = {nullptr, BM, BN, splits, persistent, multicast, unit_spread(tab...)};
        launch_kernel(kernel, grid, THREADS, TileCfg<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, FM, FN, R>::LDS,
                      args.stream, ga, gb, static_cast<OutT *>(d), static_cast<AuxT *>(const_cast<void *>(args.bias)),
                      static_cast<AuxT *>(SKC ? workspace : args.aux_gelu), args.alpha, args.beta, args.M, args.N,
                      args.K, splits, tab...);
    };
    constexpr int CL = mc_dim(FM, FN);
    const int tiles  = unit_count(kittens::ceil_div(args.M, BM) * kittens::ceil_div(args.N, BN), tab...);
    const dim3 grid  = SKC       ? dim3(kittens::ceil_div(tiles * splits, SPLIT_CLUSTER), 1, SPLIT_CLUSTER)
                       : GROUPED ? dim3(tiles)
                                 : dim3(kittens::ceil_div(args.M, BM), kittens::ceil_div(args.N, BN), splits);
    const bool mc    = !GROUPED && mc_grid(args, CL, grid);
    if constexpr (BM == 256 && BN == 256 && TRANSA && !TRANSB && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE &&
                  sizeof(OutT) == 2 && !GROUPED) {
        const int cus = std::max(args.cu_count, NUM_XCDS) / NUM_XCDS * NUM_XCDS;
        if (splits == 1 && tiles > cus && tile_offsets_fit_u32<OutT>(args.M) && args.alpha == 1.f) {
            if constexpr (CL > 1) {
                if (mc && args.M % BM == 0 && args.N % BN == 0 && cus % (CL * CL) == 0) {
                    launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R, true, true>,
                           dim3(std::min(tiles, cus) / CL, CL), true, true);
                    return;
                }
            }
            launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R, true>,
                   dim3(std::min(tiles, cus)), true, false);
            return;
        }
    }
    if constexpr (CL > 1 && !ACCUMULATE && EPILOGUE == GemmEpilogue::DEFAULT && sizeof(OutT) == 2) {
        if (mc || unit_cluster(tab...) > 1) {
            launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R, false, true, TAB...>,
                   GROUPED ? dim3(tiles * CL, CL) : grid, false, true);
            return;
        }
    }
    launch(gemm_kernel<TRANSA, TRANSB, T, EPILOGUE, ACCUMULATE, OutT, AuxT, FM, FN, R, false, SKC, TAB...>, grid,
           false, false);
}

template <bool TRANSA, bool TRANSB, typename T, int BM, int BN>
static void dispatch_default(const Bf16GemmArgs &args, const GemmPlan &plan) {
    if (plan.splits > 1) {
        if constexpr (CLUSTER_SPLIT) {
            if (!strict_device()) {
                KITTENS_BOOL_SWITCH(args.out_dtype == KITTENS_FLOAT32, F32,
                    using OutT = std::conditional_t<F32, float, in_t<T>>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::SPLIT_K, false, OutT, float, BM, BN, true>(
                        args, args.C, plan.splits, plan.workspace);
                ) // NOLINT(*)
                return;
            }
        }
        if constexpr (REDUCE_SPLIT) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::SPLIT_K, false, float, float, BM, BN>(args, plan.workspace,
                                                                                               plan.splits);
            launch_reduce(args, plan.workspace, plan.splits);
        }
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
        return kittens_decline(args, "output dtype must be fp32 or the operand dtype");
    }
    switch (plan.epilogue) {
    case GemmEpilogue::DEFAULT:
        if (plan.bm == NARROW_BM) {
            if constexpr (TRANSA && !TRANSB && CLUSTER_SPLIT) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DEFAULT, false, IT, IT, NARROW_BM, 256>(args, args.C, 1);
            }
        } else if (plan.bn == 256) {
            dispatch_default<TRANSA, TRANSB, T, 256, 256>(args, plan);
        } else if (plan.bm == 256) {
            dispatch_default<TRANSA, TRANSB, T, 256, 128>(args, plan);
        } else {
            dispatch_default<TRANSA, TRANSB, T, 128, 128>(args, plan);
        }
        return true;
    case GemmEpilogue::BIAS:
        if (args.bias_dtype != (f32 ? KITTENS_FLOAT32 : in_dtype)) {
            return kittens_decline(args, "bias dtype must be fp32 for fp32 output, else the operand dtype");
        }
        if (accumulate && (f32 || !TRANSA)) {
            return kittens_decline(args, "bias with accumulate needs TN layout and 16-bit output");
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
        if constexpr (TRANSA) {
            if (args.aux_dtype != in_dtype || accumulate || f32) {
                return kittens_decline(args, "GELU epilogue needs aux dtype = operand dtype, 16-bit output, beta = 0");
            }
            if (plan.epilogue == GemmEpilogue::GELU_AUX) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX, false, IT, IT>(args, args.C, 1);
            } else {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::GELU_AUX_BIAS, false, IT, IT>(args, args.C, 1);
            }
            return true;
        }
        return kittens_decline(args, "GELU epilogue is TN only");
    case GemmEpilogue::DGELU:
        if constexpr (!TRANSA && !TRANSB) {
            if (args.aux_dtype == in_dtype && !accumulate && !f32) {
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DGELU, false, IT, IT>(args, args.C, 1);
                return true;
            }
        }
        return kittens_decline(args, "DGELU epilogue is NN only, aux dtype = operand dtype, 16-bit output, beta = 0");
    case GemmEpilogue::BGRADB:
        if constexpr (TRANSB) {
            if (args.bias_dtype != args.out_dtype) {
                return kittens_decline(args, "bias-grad dtype must match the output dtype");
            }
            KITTENS_BOOL_SWITCH(accumulate, ACCUMULATE,
                KITTENS_BOOL_SWITCH(f32, F32,
                    using OutT = std::conditional_t<F32, float, IT>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BGRADB, ACCUMULATE, OutT, OutT>(args, args.C, 1);
            )) // NOLINT(*)
            return true;
        }
        return kittens_decline(args, "bias-grad epilogue is NT only");
    default:
        return kittens_decline(args, "unsupported epilogue");
    }
}

template <bool TRANSA, bool TRANSB, typename T, int BM, int BN, bool RAGGED_K>
static void launch_grouped(const Bf16GemmArgs &args, const GemmPlan &plan, const GroupTab<RAGGED_K> &tab) {
    using TAB = GroupTab<RAGGED_K>;
    if (plan.splits > 1) {
        if constexpr (CLUSTER_SPLIT) {
            KITTENS_BOOL_SWITCH(args.out_dtype == KITTENS_FLOAT32, F32,
                if constexpr (RAGGED_K || !F32) {
                    using OutT = std::conditional_t<F32, float, in_t<T>>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::SPLIT_K, false, OutT, float, BM, BN, true, TAB>(
                        args, nullptr, plan.splits, plan.workspace, tab);
                }
            ) // NOLINT(*)
        }
        return;
    }
    KITTENS_BOOL_SWITCH(args.beta != 0.f, ACCUMULATE,
        KITTENS_BOOL_SWITCH(args.out_dtype == KITTENS_FLOAT32, F32,
            if constexpr (RAGGED_K || (!ACCUMULATE && !F32)) {
                using OutT = std::conditional_t<F32, float, in_t<T>>;
                launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::DEFAULT, ACCUMULATE, OutT, OutT, BM, BN, false, TAB>(
                    args, nullptr, 1, nullptr, tab);
            }
    )) // NOLINT(*)
}

template <bool TRANSA, bool TRANSB, typename T, bool RAGGED_K>
static bool dispatch_grouped(const Bf16GemmArgs &args, const GemmPlan &plan, const GroupTab<RAGGED_K> &tab) {
    using IT  = in_t<T>;
    using TAB = GroupTab<RAGGED_K>;
    switch (plan.epilogue) {
    case GemmEpilogue::DEFAULT:
        if (plan.bn == 256) {
            launch_grouped<TRANSA, TRANSB, T, 256, 256>(args, plan, tab);
        } else if (plan.bm == 256) {
            launch_grouped<TRANSA, TRANSB, T, 256, 128>(args, plan, tab);
        } else {
            launch_grouped<TRANSA, TRANSB, T, 128, 128>(args, plan, tab);
        }
        return true;
    case GemmEpilogue::BIAS:
        if constexpr (TRANSA) {
            launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BIAS, false, IT, IT, 256, 256, false, TAB>(args, nullptr, 1,
                                                                                                    nullptr, tab);
            return true;
        }
        return kittens_decline(args, "grouped epilogue not covered for this layout");
    case GemmEpilogue::BGRADB:
        if constexpr (TRANSB) {
            KITTENS_BOOL_SWITCH(args.beta != 0.f, ACCUMULATE,
                KITTENS_BOOL_SWITCH(args.out_dtype == KITTENS_FLOAT32, F32,
                    using OutT = std::conditional_t<F32, float, IT>;
                    launch_gemm<TRANSA, TRANSB, T, GemmEpilogue::BGRADB, ACCUMULATE, OutT, OutT, 256, 256, false, TAB>(
                        args, nullptr, 1, nullptr, tab);
            )) // NOLINT(*)
            return true;
        }
        return kittens_decline(args, "grouped epilogue not covered for this layout");
    default:
        return kittens_decline(args, "grouped epilogue not covered for this layout");
    }
}

template <bool RAGGED_K>
static bool plan_grouped(const Bf16GemmArgs &args, int n_sum, int k_min, GroupTab<RAGGED_K> &tab, GemmPlan *plan) {
    const bool mc = plan->epilogue == GemmEpilogue::DEFAULT && args.out_dtype != KITTENS_FLOAT32 &&
                    args.beta == 0.f && mc_pitch(args);
    for (int pass = 0; pass < 2; pass++) {
        if (plan->epilogue == GemmEpilogue::DEFAULT) {
            const TileShape tiles[] = {{256, 256, 1, 8192}, {256, 128, 1, 4096, true}, {128, 128, 1}};
            plan_tile(tiles, strict_device() || pass > 0 ? NO_SPLIT : BF_SPLIT_CLUSTER, args.M, n_sum, k_min,
                      args.cu_count, plan);
        }
        const int cl = mc && plan->splits == 1 ? mc_dim(plan->bm / 32, plan->bn / 32) : 1;
        int64_t units = seat_groups<RAGGED_K>(tab, args.M, args.N, *plan, 1);
        if (cl > 1) {
            const int64_t clusters = seat_groups<RAGGED_K>(tab, args.M, args.N, *plan, cl);
            if (clusters >= MC_CLUSTERS && units * MC_FILL_DEN >= clusters * cl * cl * MC_FILL_NUM) {
                units = clusters;
            } else {
                seat_groups<RAGGED_K>(tab, args.M, args.N, *plan, 1);
            }
        }
        if (units * SPLIT_CLUSTER > INT32_MAX) {
            return kittens_decline(args, "grouped GEMM extent exceeds int");
        }
        if (size_t(units) * (plan->splits - 1) * plan->bm * plan->bn * sizeof(float) <= plan->workspace_size) {
            break;
        }
    }
    tab.spread = RAGGED_K && spread_groups(tab, *plan, args.cu_count);
    return true;
}

template <bool RAGGED_K>
static bool grouped_gemm(const GroupedF16GemmArgs &ga, KittensGemmInfo *info) {
    auto decline = [&](const char *reason) {
        info->decline = reason;
        return false;
    };
    const bool fp16 = ga.in_dtype == KITTENS_FLOAT16;
    const bool f32  = ga.out_dtype == KITTENS_FLOAT32;
    if ((!fp16 && ga.in_dtype != KITTENS_BFLOAT16) || (!f32 && ga.out_dtype != ga.in_dtype)) {
        return decline("operands must both be bf16 or both fp16, the output fp32 or the operand dtype");
    }
    if (ga.N <= 0 || ga.K <= 0) {
        return decline("empty dimension");
    }
    if (!RAGGED_K && (f32 || ga.accumulate)) {
        return decline("grouped TN / NN: fp32 output and accumulate are NT only");
    }
    if (reduced_cus(ga.cu_count)) {
        return decline("grouped GEMM on a reduced CU count");
    }
    bool bias = false;
    for (int g = 0; ga.bias_array != nullptr && g < ga.num_experts; g++) {
        bias = bias || ga.bias_array[g] != nullptr;
    }
    if (bias && (RAGGED_K ? !ga.grad || ga.bias_dtype != ga.out_dtype
                          : !ga.transa || ga.grad || ga.bias_dtype != ga.in_dtype)) {
        return decline("grouped bias is TN with the operand dtype, bias-grad is NT with the output dtype");
    }
    GroupTab<RAGGED_K> tab{};
    int64_t dim_sum = 0;
    int dim_min     = INT32_MAX;
    for (int g = 0; g < ga.num_experts; g++) {
        const int64_t rows = ga.M_array[g];
        if (rows == 0 && (!RAGGED_K || (ga.accumulate && !bias))) {
            continue;
        }
        void *bias_g = bias ? const_cast<void *>(ga.bias_array[g]) : nullptr;
        if (rows == 0) {
            return decline("grouped NT: an empty group needs accumulate and no bias-grad");
        }
        if (rows < 0 || rows > INT32_MAX) {
            return decline("group size is negative or exceeds int");
        }
        if (tab.groups == MAX_GROUPS) {
            return decline("more groups than the grouped GEMM table holds");
        }
        if (ga.A_array[g] == nullptr || ga.B_array[g] == nullptr || ga.D_array[g] == nullptr ||
            (bias && bias_g == nullptr) || !aligned16(ga.A_array[g], ga.B_array[g], ga.D_array[g], bias_g)) {
            return decline("operand, output and bias pointers must be non-null and 16-byte aligned");
        }
        const int i = tab.groups++;
        tab.a[i]    = ga.A_array[g];
        tab.b[i]    = ga.B_array[g];
        tab.d[i]    = ga.D_array[g];
        tab.bias[i] = bias_g;
        tab.dim[i]  = int(rows);
        dim_sum += rows;
        dim_min = std::min(dim_min, int(rows));
    }
    if (tab.groups == 0) {
        return true;
    }
    const int M = ga.transa ? ga.N : ga.K;
    const int N = RAGGED_K ? ga.N : tab.dim[0];
    const int K = RAGGED_K ? tab.dim[0] : ga.transa ? ga.K : ga.N;
    const int64_t n_sum = RAGGED_K ? int64_t(N) * tab.groups : dim_sum;
    if (n_sum > INT32_MAX) {
        return decline("grouped GEMM extent exceeds int");
    }
    const Bf16GemmArgs args{tab.a[0], tab.b[0], tab.d[0], nullptr, nullptr, M, N, K, ga.transa, ga.transb,
                            ga.in_dtype, ga.in_dtype, tab.bias[0], ga.bias_dtype, nullptr, ga.out_dtype, 0,
                            bias && ga.grad, 1.f, ga.accumulate ? 1.f : 0.f, ga.cu_count, ga.workspace,
                            ga.workspace_size, ga.stream, info};
    GemmPlan plan;
    if (!plan_gemm(args, &plan) || !plan_grouped(args, int(n_sum), RAGGED_K ? dim_min : K, tab, &plan)) {
        return false;
    }
    if constexpr (RAGGED_K) {
        return fp16 ? dispatch_grouped<false, true, kittens::half>(args, plan, tab)
                    : dispatch_grouped<false, true, kittens::bf16>(args, plan, tab);
    } else {
        if (ga.transa) {
            return fp16 ? dispatch_grouped<true, false, kittens::half>(args, plan, tab)
                        : dispatch_grouped<true, false, kittens::bf16>(args, plan, tab);
        }
        return fp16 ? dispatch_grouped<false, false, kittens::half>(args, plan, tab)
                    : dispatch_grouped<false, false, kittens::bf16>(args, plan, tab);
    }
}

class Bf16GemmCdna5 final : public Bf16GemmBackend {
 public:
    bool gemm(const Bf16GemmArgs &args) override {
        if (args.a_dtype != args.b_dtype || (args.a_dtype != KITTENS_BFLOAT16 && args.a_dtype != KITTENS_FLOAT16)) {
            return kittens_decline(args, "operands must both be bf16 or both fp16");
        }
        if ((args.transa && args.transb) || args.M <= 0 || args.N <= 0 || args.K <= 0) {
            return kittens_decline(args, "TT layout or empty dimension");
        }
        if (!aligned16(args.A, args.B, args.C, args.bias, args.aux_gelu)) {
            return kittens_decline(args, "operand, output, bias and aux pointers must be 16-byte aligned");
        }
        GemmPlan plan;
        if (!plan_gemm(args, &plan)) {
            return false;
        }
        if (plan.epilogue == GemmEpilogue::DEFAULT) {
            const bool mc           = mc_pitch(args) && args.beta == 0.f && args.out_dtype != KITTENS_FLOAT32;
            const TileShape tiles[] = {{256, 256, 1, 8192}, {256, 128, 1, 4096, true}, {128, 128, mc ? 2 : 1}};
            const SplitRule &rule   = strict_device()                ? BF_SPLIT_REDUCE
                                      : reduced_cus(args.cu_count) ? NO_SPLIT
                                                                   : BF_SPLIT_CLUSTER;
            plan_tile(tiles, rule, args.M, args.N, args.K, args.cu_count, &plan);
            auto rounds = [&](int bm) {
                return kittens::ceil_div(kittens::ceil_div(args.M, bm) * kittens::ceil_div(args.N, 256),
                                         std::max(args.cu_count, 1));
            };
            if (mc && args.transa && !args.transb && plan.splits == 1 && plan.bn == 256 &&
                rounds(NARROW_BM) <= rounds(256)) {
                plan.bm = NARROW_BM;
            }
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

bool kittens_grouped_f16_gemm_cdna5(const GroupedF16GemmArgs &args) {
    KittensGemmInfo local;
    KittensGemmInfo *info = args.info != nullptr ? args.info : &local;
    *info                 = KittensGemmInfo{};
    if (args.transa && args.transb) {
        info->decline = "TT layout";
        return false;
    }
    return args.transb ? te_kittens::cdna5::bf16::grouped_gemm<true>(args, info)
                       : te_kittens::cdna5::bf16::grouped_gemm<false>(args, info);
}

Bf16GemmBackend *Bf16GemmBackend::get_cdna5() {
    static te_kittens::cdna5::bf16::Bf16GemmCdna5 impl;
    return &impl;
}
