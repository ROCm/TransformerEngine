/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

#pragma once

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "../kittens_kernel_common.cuh"

namespace te_kittens::cdna5 {

typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
template <typename T> using vec8 = T __attribute__((ext_vector_type(8)));

enum struct GemmEpilogue {
    DEFAULT,
    BIAS,
    GELU_AUX,
    GELU_AUX_BIAS,
    DGELU,
    BGRADB,
    SPLIT_K,
};

constexpr int THREADS           = 128;
constexpr int REDUCE_THREADS    = 256;
constexpr int REDUCE_MAX_BLOCKS = 65536;
constexpr int MAX_SPLITS        = 8;
constexpr int SPLIT_CLUSTER     = MAX_SPLITS;
constexpr int WS_ALIGN          = 256;
constexpr int NUM_XCDS          = 8;
constexpr int XCD_CHUNK         = 32;
constexpr int XCD_SKEW_NUM      = 13;
constexpr int XCD_SKEW_DEN      = 10;
constexpr int SPREAD_WGS_PER_CU = 2;
constexpr int MAX_GROUPS        = 1024;
constexpr int WGM               = 8;
constexpr int STAGGER_U         = 64;
constexpr int STAGGER_STEP      = 2;
constexpr int CU_LDS_BYTES      = 320 * 1024;
constexpr int MAX_TILE          = 256;
constexpr int STAGE_PAD         = 16;

#ifdef __gfx1250_strict__
constexpr bool STRICT_ISA = true;
#define KITTENS_CLUSTER_DIMS(X, Y, Z)
#else
constexpr bool STRICT_ISA = false;
#define KITTENS_CLUSTER_DIMS(X, Y, Z) __cluster_dims__((X), (Y), (Z))
#endif

constexpr int STAGGER_KEY_N_MIN_K = 8192;

__host__ __device__ __forceinline__ int stagger_shift(int key, int k_iters) {
    return k_iters < 3 ? 0 : key % STAGGER_U * STAGGER_STEP % (k_iters - 1);
}

template <typename StT>
constexpr int stage_stride(int rows) {
    return rows * int(sizeof(StT)) + STAGE_PAD;
}

template <typename StT>
constexpr int stage_bytes(int rows, int cols) {
    return cols * stage_stride<StT>(rows);
}

template <typename T>
constexpr bool tile_offsets_fit_u32(int M) {
    return M < int((uint64_t(1) << 32) / (MAX_TILE * sizeof(T)));
}

template <typename F>
__host__ __device__ __forceinline__ decltype(auto) with_out_type(int dtype, F &&f) {
    if (dtype == KITTENS_FLOAT32) {
        return f(float{});
    }
    if (dtype == KITTENS_FLOAT16) {
        return f(_Float16{});
    }
    return f(__bf16{});
}

template <int N, typename F>
__device__ __forceinline__ void static_for(F &&f) {
    [&]<int... I>(std::integer_sequence<int, I...>) {
        (f(std::integral_constant<int, I>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(3))) T *lds_ptr(uint32_t addr) {
    return reinterpret_cast<__attribute__((address_space(3))) T *>(static_cast<uintptr_t>(addr));
}

template <typename T>
__device__ __forceinline__ T *global_ptr(uint64_t addr) {
    return (T *)reinterpret_cast<T __attribute__((address_space(1))) *>(addr);
}

template <typename T>
__device__ __forceinline__ v8f load8(const T *p, int n, bool vec) {
    if (vec) {
        return __builtin_convertvector(*reinterpret_cast<const vec8<T> *>(p), v8f);
    }
    v8f v{};
#pragma unroll
    for (int e = 0; e < 8; e++) {
        if (e < n) {
            v[e] = static_cast<float>(p[e]);
        }
    }
    return v;
}

template <typename T, typename V>
__device__ __forceinline__ void store8(T *p, const V &v, int n, bool vec) {
    if (vec) {
        *reinterpret_cast<vec8<T> *>(p) = __builtin_convertvector(v, vec8<T>);
        return;
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
        if (e < n) {
            p[e] = static_cast<T>(v[e]);
        }
    }
}

__device__ __forceinline__ int warpid_uniform() { return __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); }

template <typename T>
__device__ __forceinline__ void own_vgpr(T &x) {
    asm volatile("" : "+v"(x));
}

template <kittens::ducks::rt_base::all RT>
__device__ __forceinline__ void keep_live(const RT &t) {
    const kittens::u32x4 *v = reinterpret_cast<const kittens::u32x4 *>(t.data);
    if constexpr (RT::registers_per_thread == 16) {
        asm volatile("" :: "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]));
    } else {
        static_assert(RT::registers_per_thread == 8);
        asm volatile("" :: "v"(v[0]), "v"(v[1]));
    }
}

template <typename RT, int SLOTS>
struct rt_ring {
    RT r[SLOTS];
    template <int I>
    __device__ __forceinline__ RT &slot() {
        static_assert(I >= 0 && I < SLOTS);
        return r[I];
    }
};

struct TileCoord {
    int m;
    int n;
    int z;
};

__device__ __forceinline__ int xcd_order(int wg, int nwg) {
    constexpr int BLOCK = NUM_XCDS * XCD_CHUNK;
    const int full  = nwg / BLOCK * BLOCK;
    const int xcd   = wg % NUM_XCDS;
    int id;
    if (wg < full) {
        id = wg / BLOCK * BLOCK + xcd * XCD_CHUNK + wg / NUM_XCDS % XCD_CHUNK;
    } else {
        const int rest = nwg - full;
        const int lo   = rest % NUM_XCDS;
        id = full + xcd * (rest / NUM_XCDS) + (xcd < lo ? xcd : lo) + (wg - full) / NUM_XCDS;
    }
    return id;
}

__device__ __forceinline__ TileCoord tile_at(int id, int gx, int gy) {
    const int plane = gx * gy;
    const int p     = id % plane;
    const int group = WGM * gx;
    const int n0    = p / group * WGM;
    const int r     = p % group;
    const int w     = gy - n0 < WGM ? gy - n0 : WGM;
    return TileCoord{r / w, n0 + r % w, id / plane};
}

__device__ __forceinline__ TileCoord tile_of(int wg, int gx, int gy, int gz) {
    return tile_at(xcd_order(wg, gx * gy * gz), gx, gy);
}

__device__ __forceinline__ TileCoord workgroup_tile() {
    return tile_of(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), gridDim.x, gridDim.y, gridDim.z);
}

__host__ __device__ constexpr int unit_count(int tiles) { return tiles; }
template <typename TAB>
__host__ __device__ __forceinline__ int unit_count(int, const TAB &tab) {
    return tab.end[tab.groups - 1];
}

constexpr int unit_cluster() { return 1; }
template <typename TAB>
static int unit_cluster(const TAB &tab) {
    return tab.cl;
}

constexpr bool unit_spread() { return false; }
template <typename TAB>
static bool unit_spread(const TAB &tab) {
    return tab.spread != 0;
}

__device__ __forceinline__ int stagger_k(int it, int shift, int k_iters) {
    const int p = it + shift;
    return p < k_iters ? p : p - (k_iters - 1);
}

enum LoadKind { NONE, A_CUR, B_CUR, A_NXT, B_NXT };
struct LoadEv {
    int kind;
    int ks;
    int idx;
};

template <int FM, int FN, int KS, int NAS, int NBS, int FIRST, int D, int GUARD>
struct LoadSched {
    static constexpr int W    = FM * FN;
    static constexpr int MMAS = KS * W;
    static constexpr int NA   = NAS;
    static constexpr int NL   = KS * (FM + FN);
    static_assert((KS * FM) % NAS == 0 && (KS * FN) % NBS == 0, "slot rings must be periodic per block");

    static constexpr int mod(int x, int m) { return (x % m + m) % m; }
    static constexpr int slot_a(int ks, int a) { return mod(ks * FM + a, NAS); }
    static constexpr int slot_b(int ks, int b) { return NAS + mod(ks * FN + b, NBS); }
    static constexpr bool is_a(int kind) { return kind == A_CUR || kind == A_NXT; }
    static constexpr int dst_slot(LoadEv e) { return is_a(e.kind) ? slot_a(e.ks, e.idx) : slot_b(e.ks, e.idx); }
    static constexpr bool reads(int slot, int q) {
        q = mod(q, MMAS);
        const int ks = q / W;
        return slot == slot_a(ks, q % FM) || slot == slot_b(ks, q % W / FM);
    }
    static constexpr int first_use(bool a, int ks, int idx) { return ks * W + (a ? idx : idx * FM); }
    static constexpr int last_read(bool a, int ks, int idx) {
        return ks * W + (a ? (FN - 1) * FM + idx : idx * FM + FM - 1);
    }
    static constexpr int prev_last_read(bool a, int ks, int idx) {
        const int n  = a ? FM : FN;
        const int g  = ks * n + idx - (a ? NAS : NBS);
        const int pk = g >= 0 ? g / n : -((-g + n - 1) / n);
        return last_read(a, pk, g - pk * n);
    }

    struct Table {
        LoadEv at[MMAS];
        int p1;
        int p2;
        int slack;
        bool ok;
    };

    static constexpr bool place(Table &t, const LoadEv *ev, const int *rel, const int *dl, int n, int lo, int hi) {
        bool done[NL] = {};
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
        LoadEv ev[NL] = {};
        int rel[NL]   = {};
        int dl[NL]    = {};
        int n         = 0;
        for (int ks = n0; ks < KS; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                const bool a = x < FM;
                const int idx = a ? x : x - FM;
                ev[n]  = {a ? A_CUR : B_CUR, ks, idx};
                rel[n] = std::max(prev_last_read(a, ks, idx) + GUARD, FIRST);
                dl[n]  = first_use(a, ks, idx) - D;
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
        n    = 0;
        for (int ks = 0; ks < n0; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                const bool a = x < FM;
                const int idx = a ? x : x - FM;
                ev[n]  = {a ? A_NXT : B_NXT, ks, idx};
                rel[n] = std::max(MMAS + prev_last_read(a, ks, idx) + GUARD, t.p2 + 1);
                dl[n]  = MMAS + first_use(a, ks, idx) - D;
                n++;
            }
        }
        t.ok = t.p2 < MMAS - 1 && place(t, ev, rel, dl, n, t.p2 + 1, MMAS);
        return t;
    }

    static constexpr Table build_fixed() {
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

    static constexpr Table build_p(int p1, int p2) {
        Table t{};
        for (int p = 0; p < MMAS; p++) {
            t.at[p] = {NONE, 0, 0};
        }
        t.ok = false;
        t.p1 = p1;
        t.p2 = p2;
        bool done[NL] = {};
        int rel[NL]   = {};
        int dl[NL]    = {};
        LoadEv ev[NL] = {};
        int n         = 0;
        for (int ks = 0; ks < KS; ks++) {
            for (int x = 0; x < FM + FN; x++) {
                const bool a = x < FM;
                ev[n]  = {a ? A_CUR : B_CUR, ks, a ? x : x - FM};
                rel[n] = prev_last_read(a, ks, ev[n].idx) + GUARD;
                dl[n]  = first_use(a, ks, ev[n].idx) - D;
                n++;
            }
        }
        int left     = NL;
        int last_cur = -MMAS;
        for (int q = p2 - MMAS + 1; q < p1 && left > 0; q++) {
            if (q >= 0 && q < FIRST) {
                continue;
            }
            int best = -1;
            for (int i = 0; i < NL; i++) {
                if (!done[i] && rel[i] <= q && (best < 0 || dl[i] < dl[best])) {
                    best = i;
                }
            }
            if (best < 0) {
                continue;
            }
            if (dl[best] < q) {
                return t;
            }
            done[best] = true;
            left--;
            if (q < 0) {
                t.at[q + MMAS] = {is_a(ev[best].kind) ? A_NXT : B_NXT, ev[best].ks, ev[best].idx};
            } else {
                t.at[q]  = ev[best];
                last_cur = q;
            }
        }
        t.slack = p1 - 1 - last_cur;
        t.ok    = left == 0;
        return t;
    }

    static constexpr Table build_search() {
        Table best{};
        best.ok = false;
        for (int p1 = FIRST + 1; p1 < MMAS - 1; p1++) {
            for (int gap = 1; gap <= 16 && p1 + gap < MMAS - 1; gap *= 2) {
                const Table t = build_p(p1, p1 + gap);
                if (t.ok && (!best.ok || t.slack > best.slack || (t.slack == best.slack && t.p2 < best.p2))) {
                    best = t;
                }
            }
        }
        return best;
    }

    static constexpr bool check(const Table &T) {
        if (!T.ok || !(T.p1 < T.p2 && T.p2 < MMAS)) {
            return false;
        }
        int count     = 0;
        bool seen[NL] = {};
        for (int p = 0; p < MMAS; p++) {
            const LoadEv e = T.at[p];
            if (e.kind == NONE) {
                continue;
            }
            count++;
            const bool a  = is_a(e.kind);
            const bool nx = e.kind == A_NXT || e.kind == B_NXT;
            const int id  = e.ks * (FM + FN) + (a ? e.idx : FM + e.idx);
            if (seen[id] || p < FIRST || (nx ? p <= T.p2 : p >= T.p1)) {
                return false;
            }
            seen[id]     = true;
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
            const int q     = mod(p + use, MMAS);
            const bool frag = q / W == e.ks && (a ? q % FM == e.idx : q % W / FM == e.idx);
            if (use < D || !frag || nx != (p + use >= MMAS)) {
                return false;
            }
            for (int k = 1; k < use; k++) {
                const LoadEv o = T.at[(p + k) % MMAS];
                if (o.kind != NONE && dst_slot(o) == s) {
                    return false;
                }
            }
        }
        return count == NL;
    }
};

template <int MMAS, int GUARD, int WAIT_TDM, const auto &TB, typename Mma, typename Load, typename P1, typename P2,
          typename Keep>
__device__ __forceinline__ void pipelined_k_loop(int k_iters, Mma &&mma, Load &&load, P1 &&at_p1, P2 &&at_p2,
                                                 Keep &&keep) {
    for (int kb2 = 0; kb2 < k_iters; kb2 += 2) {
        static_for<2>([&](auto PAR) {
            constexpr int par = decltype(PAR)::value;
            if (par == 1 && kb2 + 1 >= k_iters) {
                return;
            }
            const int it = kb2 + par;
            static_for<MMAS>([&](auto P) {
                constexpr int p = decltype(P)::value;
                mma(P, PAR);
                if constexpr (p == TB.p1) {
                    kittens::sync::wait_ds<0>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    at_p1(PAR, it);
                    kittens::sched::compiler_fence();
                }
                if constexpr (p == TB.p2) {
                    kittens::sync::wait_tdm<WAIT_TDM>();
                    kittens::sched::compiler_fence();
                    kittens::sync::sync();
                    kittens::sched::compiler_fence();
                    at_p2(PAR);
                }
                if constexpr (TB.at[p].kind != NONE) {
                    load(P, PAR);
                    static_for<GUARD>([&](auto Q) {
                        keep(std::integral_constant<int, (p - GUARD + 1 + decltype(Q)::value + MMAS) % MMAS>{});
                    });
                }
                kittens::sched::compiler_fence();
            });
        });
    }
}

template <typename RT>
__device__ __forceinline__ v8f frag8(const RT &t) {
    return *reinterpret_cast<const v8f *>(t.data);
}

template <int FM, int FN, typename ACC>
__device__ __forceinline__ void store_partials(float *ws, const ACC &acc, int row0, int col0, int M, bool edge,
                                               int m_rem, int n_rem) {
    const bool small = tile_offsets_fit_u32<float>(M);
#pragma unroll
    for (int i = 0; i < FM; i++) {
#pragma unroll
        for (int j = 0; j < FN; j++) {
            const int row = row0 + 16 * i;
            const int col = col0 + 16 * j;
            if (!edge || (row < m_rem && col < n_rem)) {
                float *dst = small ? ws + (uint32_t(col) * uint32_t(M) + uint32_t(row)) : ws + (size_t(col) * M + row);
                *reinterpret_cast<v8f *>(dst) = frag8(acc.tiles[i][j]);
            }
        }
    }
}

template <int FM, int FN>
__device__ __forceinline__ float *slice_frags(float *ws, size_t slice) {
    constexpr int FRAG = 16 * 16;
    return ws + (slice * (THREADS / 32) + warpid_uniform()) * (FM * FN * FRAG) + kittens::laneid() * 8;
}

template <int FM, int FN, typename ACC>
__device__ __forceinline__ void store_slice(float *dst, const ACC &acc) {
#pragma unroll
    for (int i = 0; i < FM; i++) {
#pragma unroll
        for (int j = 0; j < FN; j++) {
            *reinterpret_cast<v8f *>(dst + (i * FN + j) * 256) = frag8(acc.tiles[i][j]);
        }
    }
}

template <int FM, int FN, typename ACC>
__device__ __forceinline__ void add_slice(ACC &acc, const float *src) {
    constexpr int BATCH = FM * FN < 32 ? FM * FN : 32;
    static_for<FM * FN / BATCH>([&](auto B) {
        constexpr int f0 = decltype(B)::value * BATCH;
        v8f part[BATCH];
#pragma unroll
        for (int f = 0; f < BATCH; f++) {
            part[f] = *reinterpret_cast<const v8f *>(src + (f0 + f) * 256);
        }
#pragma unroll
        for (int f = 0; f < BATCH; f++) {
            *reinterpret_cast<v8f *>(acc.tiles[(f0 + f) / FN][(f0 + f) % FN].data) += part[f];
        }
        kittens::sched::compiler_fence();
    });
}

__device__ __forceinline__ void cluster_rendezvous() {
    kittens::sync::sync();
    if (warpid_uniform() == 0) {
        kittens::cluster::arrive();
    }
    kittens::cluster::wait();
}

template <int FM, int FN, typename ACC>
__device__ __forceinline__ bool reduce_slices(float *ws, int slice, int splits, ACC &acc) {
    if (slice > 0) {
        store_slice<FM, FN>(slice_frags<FM, FN>(ws, slice - 1), acc);
        kittens::sync::wait_store<0>();
    }
    kittens::sched::compiler_fence();
    cluster_rendezvous();
    kittens::sched::compiler_fence();
    if (slice > 0) {
        return false;
    }
    for (int z = 1; z < splits; z++) {
        add_slice<FM, FN>(acc, slice_frags<FM, FN>(ws, z - 1));
    }
    return true;
}

template <int FM, int FN, int BR, typename StT, typename ACC>
__device__ __forceinline__ void stage_acc(uint32_t lds, const ACC &acc, int row0, int col0, float alpha, bool scale) {
    auto stage = [&](auto SCALE) {
#pragma unroll
        for (int i = 0; i < FM; i++) {
#pragma unroll
            for (int j = 0; j < FN; j++) {
                const uint32_t addr = lds + (col0 + 16 * j) * stage_stride<StT>(BR) + (row0 + 16 * i) * sizeof(StT);
                v8f v = frag8(acc.tiles[i][j]);
                if constexpr (decltype(SCALE)::value) {
                    v = v * alpha;
                }
                *lds_ptr<vec8<StT>>(addr) = __builtin_convertvector(v, vec8<StT>);
            }
        }
    };
    if (!std::is_same_v<StT, float> && scale) {
        stage(std::bool_constant<!std::is_same_v<StT, float>>{});
    } else {
        stage(std::false_type{});
    }
}

template <int BLOCK_ROW, int BLOCK_COL, typename StT, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool PLAIN_ALPHA, bool EDGE, int EPI_THREADS>
__device__ __forceinline__ void gemm_epilogue(uint32_t lds0, OutT *__restrict__ d, const AuxT *__restrict__ bias,
                                              AuxT *__restrict__ aux, float alpha, float beta, int M, int N,
                                              int m_tile, int n_tile) {
    constexpr bool PLAIN    = !std::is_same_v<StT, float>;
    constexpr bool HAS_BIAS = EPILOGUE == GemmEpilogue::BIAS || EPILOGUE == GemmEpilogue::GELU_AUX_BIAS;
    constexpr bool HAS_GELU = EPILOGUE == GemmEpilogue::GELU_AUX || EPILOGUE == GemmEpilogue::GELU_AUX_BIAS;
    constexpr int STRIDE      = stage_stride<StT>(BLOCK_ROW);
    constexpr int ROW_CHUNKS  = BLOCK_ROW / 8;
    constexpr int UNROLL      = HAS_GELU || EPILOGUE == GemmEpilogue::DGELU || EDGE ? 1 : 4;
    constexpr int NUM_THREADS = EPI_THREADS;
    const int m8 = threadIdx.x % ROW_CHUNKS;
    const size_t tile = size_t(n_tile) * BLOCK_COL * M + size_t(m_tile) * BLOCK_ROW + m8 * 8;
    const int rows = EDGE ? std::clamp(M - m_tile * BLOCK_ROW - m8 * 8, 0, 8) : 8;
    const int cols = EDGE ? std::min(N - n_tile * BLOCK_COL, BLOCK_COL) : BLOCK_COL;
    const bool vec = !EDGE || (rows == 8 && M % 8 == 0);
    v8f b8{};
    if constexpr (HAS_BIAS) {
        b8 = load8(bias + m_tile * BLOCK_ROW + m8 * 8, rows, vec);
    }
#pragma unroll UNROLL
    for (int col = threadIdx.x / ROW_CHUNKS; col < cols; col += NUM_THREADS / ROW_CHUNKS) {
        const size_t off = tile + size_t(col) * M;
        const uint32_t src = lds0 + col * STRIDE + m8 * 8 * sizeof(StT);
        if constexpr (PLAIN) {
            if (vec && (!PLAIN_ALPHA || alpha == 1.f)) {
                *reinterpret_cast<v4i *>(d + off) = *lds_ptr<v4i>(src);
            } else if constexpr (PLAIN_ALPHA) {
                store8(d + off, alpha * __builtin_convertvector(*lds_ptr<vec8<StT>>(src), v8f), rows, vec);
            } else {
                store8(d + off, *lds_ptr<vec8<StT>>(src), rows, false);
            }
        } else {
            v8f v = alpha * *lds_ptr<v8f>(src);
            if constexpr (ACCUMULATE) {
                v += beta * load8(d + off, rows, vec);
            }
            if constexpr (HAS_BIAS) {
                v += b8;
            }
            if constexpr (HAS_GELU) {
                store8(aux + off, v, rows, vec);
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    v[e] = kittens::base_ops::gelu::op<float>(v[e]);
                }
            }
            if constexpr (EPILOGUE == GemmEpilogue::DGELU) {
                const v8f g = load8(aux + off, rows, vec);
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    v[e] *= kittens::base_ops::dgelu::op<float>(g[e]);
                }
            }
            store8(d + off, v, rows, vec);
        }
    }
}

template <int STRIDE, int BR = 256, typename OutT>
__device__ __forceinline__ void w4_copy_out(uint32_t lds0, OutT *d, int M, int m_tile, int n_tile) {
    constexpr int ROW_CHUNKS = 32;
    constexpr int CPI        = THREADS / ROW_CHUNKS;
    constexpr int NB         = 8;
    constexpr int BATCHES    = 256 / CPI / NB;
    static_assert(sizeof(OutT) == 2 && BATCHES * NB * CPI == 256 && BR % 8 == 0 && BR <= 8 * ROW_CHUNKS);
    const int m8 = threadIdx.x % ROW_CHUNKS;
    const int c0 = threadIdx.x / ROW_CHUNKS;
    if constexpr (BR < 8 * ROW_CHUNKS) {
        if (m8 >= BR / 8) {
            return;
        }
    }
    char *base = reinterpret_cast<char *>(d + (size_t(n_tile) * 256 * M + size_t(m_tile) * BR));
    const uint32_t off0 = (uint32_t(c0) * uint32_t(M) + uint32_t(m8) * 8) * 2;
    const uint32_t step = uint32_t(CPI) * uint32_t(M) * 2;
    const uint32_t src0 = lds0 + c0 * STRIDE + m8 * 16;
    v4i buf[2][NB];
    auto load_batch = [&](auto B) {
        constexpr int b = decltype(B)::value;
        static_for<NB>([&](auto J) {
            constexpr int c = b * NB + decltype(J)::value;
            buf[b % 2][decltype(J)::value] = *lds_ptr<v4i>(src0 + c * CPI * STRIDE);
        });
    };
    load_batch(std::integral_constant<int, 0>{});
    static_for<BATCHES>([&](auto B) {
        constexpr int b = decltype(B)::value;
        if constexpr (b + 1 < BATCHES) {
            load_batch(std::integral_constant<int, b + 1>{});
        }
        static_for<NB>([&](auto J) {
            constexpr int c = b * NB + decltype(J)::value;
            *reinterpret_cast<v4i *>(base + (off0 + uint32_t(c) * step)) = buf[b % 2][decltype(J)::value];
        });
    });
}

template <int BR, int BC, int FM, int FN, typename StT, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool PLAIN_ALPHA, typename ACC>
__device__ __forceinline__ void staged_epilogue(uint32_t lds0, const ACC &acc, int row0, int col0, bool scale,
                                                bool edge, OutT *d, const AuxT *bias, AuxT *aux, float alpha,
                                                float beta, int M, int N, int m_tile, int n_tile) {
    kittens::sync::sync();
    stage_acc<FM, FN, BR, StT>(lds0, acc, row0, col0, alpha, scale);
    kittens::sync::wait_ds<0>();
    kittens::sync::sync();
    if (edge) {
        gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, PLAIN_ALPHA, true, THREADS>(
            lds0, d, bias, aux, alpha, beta, M, N, m_tile, n_tile);
        return;
    }
    if constexpr (BC == 256 && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE && std::is_same_v<StT, OutT> &&
                  sizeof(OutT) == 2) {
        if (tile_offsets_fit_u32<OutT>(M)) {
            w4_copy_out<stage_stride<StT>(BR), BR>(lds0, d, M, m_tile, n_tile);
            return;
        }
    }
    gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, PLAIN_ALPHA, false, THREADS>(
        lds0, d, bias, aux, alpha, beta, M, N, m_tile, n_tile);
}

template <typename OutT, bool ACC>
__global__ void __launch_bounds__(REDUCE_THREADS)
splitk_reduce_kernel(const float *__restrict__ ws, OutT *__restrict__ D, float alpha, float beta, size_t mn,
                     int splits) {
    for (size_t i = (size_t(blockIdx.x) * REDUCE_THREADS + threadIdx.x) * 8; i < mn;
         i += size_t(gridDim.x) * REDUCE_THREADS * 8) {
        v8f p[MAX_SPLITS];
#pragma unroll
        for (int z = 0; z < MAX_SPLITS; z++) {
            if (z < splits) {
                p[z] = *reinterpret_cast<const v8f *>(ws + z * mn + i);
            }
        }
        v8f v = p[0];
#pragma unroll
        for (int z = 1; z < MAX_SPLITS; z++) {
            if (z < splits) {
                v += p[z];
            }
        }
        v *= alpha;
        if constexpr (ACC) {
            v += beta * __builtin_convertvector(*reinterpret_cast<const vec8<OutT> *>(D + i), v8f);
        }
        *reinterpret_cast<vec8<OutT> *>(D + i) = __builtin_convertvector(v, vec8<OutT>);
    }
}

static void check_hip(hipError_t status, const char *call) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("HipKittens GEMM: ") + call + " failed: " + hipGetErrorString(status));
    }
}

template <typename... KArgs>
static void launch_kernel(void (*kernel)(KArgs...), dim3 grid, int threads, int lds, hipStream_t stream,
                          std::type_identity_t<KArgs>... args) {
    const void *fn = reinterpret_cast<const void *>(kernel);
    void *argv[]   = {const_cast<void *>(static_cast<const void *>(&args))...};
    if (lds > 0) {
        check_hip(hipFuncSetAttribute(fn, hipFuncAttributeMaxDynamicSharedMemorySize, lds), "hipFuncSetAttribute");
    }
    check_hip(hipLaunchKernel(fn, grid, dim3(threads), argv, lds, stream), "hipLaunchKernel");
}

template <typename Args>
static void launch_reduce(const Args &args, const void *workspace, int splits) {
    with_out_type(args.out_dtype, [&](auto out) {
        using OutT          = decltype(out);
        const size_t mn     = size_t(args.M) * args.N;
        const size_t blocks = std::min<size_t>((mn / 8 + REDUCE_THREADS - 1) / REDUCE_THREADS, REDUCE_MAX_BLOCKS);
        const auto kernel = args.beta != 0.f ? splitk_reduce_kernel<OutT, true> : splitk_reduce_kernel<OutT, false>;
        launch_kernel(kernel, dim3(blocks), REDUCE_THREADS, 0, args.stream, static_cast<const float *>(workspace),
                      static_cast<OutT *>(args.C), args.alpha, args.beta, mn, splits);
    });
}

template <typename... P>
static bool aligned16(const P *...p) {
    return (reinterpret_cast<uintptr_t>(p) | ...) % 16 == 0;
}

struct GemmPlan {
    GemmEpilogue epilogue = GemmEpilogue::DEFAULT;
    int splits            = 1;
    int bm                = 256;
    int bn                = 256;
    void *workspace       = nullptr;
    size_t workspace_size = 0;
};

template <typename Args>
static bool plan_gemm(const Args &args, GemmPlan *plan) {
    const bool bias = args.bias != nullptr;
    const bool aux  = args.aux_gelu != nullptr;
    if (bias && aux && args.bias_dtype != args.aux_dtype) {
        return kittens_decline(args, "bias and GELU aux dtypes differ");
    }
    if (args.grad && bias && aux) {
        return kittens_decline(args, "grad epilogue with both bias and GELU aux");
    }
    GemmEpilogue epilogue = GemmEpilogue::DEFAULT;
    if (args.grad) {
        epilogue = bias ? GemmEpilogue::BGRADB : aux ? GemmEpilogue::DGELU : GemmEpilogue::DEFAULT;
    } else if (bias || aux) {
        epilogue = !aux ? GemmEpilogue::BIAS : bias ? GemmEpilogue::GELU_AUX_BIAS : GemmEpilogue::GELU_AUX;
    }
    const uintptr_t ws_raw = reinterpret_cast<uintptr_t>(args.workspace);
    const uintptr_t ws     = (ws_raw + WS_ALIGN - 1) & ~uintptr_t(WS_ALIGN - 1);
    const size_t pad       = ws - ws_raw;
    plan->epilogue         = epilogue;
    plan->workspace        = reinterpret_cast<void *>(ws);
    plan->workspace_size   = args.workspace_size > pad ? args.workspace_size - pad : 0;
    return true;
}

static bool strict_device() {
    return transformer_engine::cuda::sm_arch_name().find("-strict") != std::string::npos;
}

static bool reduced_cus(int cu_count) {
    return cu_count < transformer_engine::cuda::sm_count();
}

struct TileShape {
    int bm;
    int bn;
    int wgs_per_cu;
    int min_k_per_split = 0;
    bool fill_cus       = false;
};
struct SplitRule {
    int min_k_per_split;
    int launch_k;
    int reduce_k_per_cu;
    int cluster = 0;
};

constexpr SplitRule NO_SPLIT = {std::numeric_limits<int>::max(), 0, 0};

template <size_t NT>
static void plan_tile(const TileShape (&tiles)[NT], const SplitRule &rule, int M, int N, int K, int cu_count,
                      GemmPlan *plan) {
    const int cu      = std::max(cu_count, 1);
    const size_t part = size_t(M) * N * sizeof(float);
    auto slots = [&](const TileShape &c) { return int64_t(cu) * c.wgs_per_cu; };
    auto wgs   = [&](const TileShape &c) { return int64_t(kittens::ceil_div(M, c.bm)) * kittens::ceil_div(N, c.bn); };
    int64_t filled = 0;
    int splits     = 1;
    bool roomy     = false;
    for (const TileShape &c : tiles) {
        const int min_k  = std::max(rule.min_k_per_split, c.min_k_per_split);
        const size_t fit = std::min<size_t>(plan->workspace_size / part, K / min_k);
        int64_t s        = M % 8 == 0 ? std::min<int64_t>({cu / wgs(c), int64_t(fit), MAX_SPLITS}) : 1;
        if (rule.cluster > 0) {
            const size_t slice = size_t(wgs(c)) * c.bm * c.bn * sizeof(float);
            while (s > 1 && (rule.cluster % s != 0 || (s - 1) * slice > plan->workspace_size)) {
                s--;
            }
        }
        const bool wide = rule.cluster > 0 && s > 1 && K / s >= 2 * rule.min_k_per_split;
        if (s > 1 && (wgs(c) * s > filled || (wgs(c) * s == filled && wide && !roomy))) {
            filled   = wgs(c) * s;
            roomy    = wide;
            splits   = int(s);
            plan->bm = c.bm;
            plan->bn = c.bn;
        }
    }
    const int64_t cu_area  = int64_t(cu) * tiles[0].bm * tiles[0].bn;
    const int64_t reduce_k = rule.launch_k + rule.reduce_k_per_cu * splits * int64_t(M) * N / cu_area;
    if (splits > 1 && K - kittens::ceil_div(K, splits) >= reduce_k) {
        plan->splits = splits;
        return;
    }
    plan->bm     = tiles[0].bm;
    plan->bn     = tiles[0].bn;
    plan->splits = 1;
    for (const TileShape &c : tiles) {
        if (c.bm == c.bn || c.fill_cus ? wgs(c) <= slots(c) : wgs(c) < slots(c)) {
            plan->bm = c.bm;
            plan->bn = c.bn;
        }
    }
}

template <bool RAGGED_K, typename TAB>
static int64_t seat_groups(TAB &tab, int M, int N, const GemmPlan &plan, int cl) {
    int64_t units = 0;
    for (int g = 0; g < tab.groups; g++) {
        units += int64_t(kittens::ceil_div(kittens::ceil_div(M, plan.bm), cl)) *
                 kittens::ceil_div(kittens::ceil_div(RAGGED_K ? N : tab.dim[g], plan.bn), cl);
        tab.end[g] = int(std::min<int64_t>(units, INT32_MAX));
    }
    tab.cl = cl;
    return units;
}

static bool xcd_skewed(const int *work, int groups, int per_group) {
    constexpr int BLOCK = NUM_XCDS * XCD_CHUNK;
    const int64_t units = int64_t(groups) * per_group;
    int64_t load[NUM_XCDS] = {};
    for (int64_t pos = 0; pos < units;) {
        const int64_t rest = std::min<int64_t>(units - pos, BLOCK);
        for (int xcd = 0; xcd < NUM_XCDS; xcd++) {
            const int64_t end = pos + rest / NUM_XCDS + (xcd < rest % NUM_XCDS ? 1 : 0);
            while (pos < end) {
                const int64_t g = pos / per_group;
                const int64_t n = std::min(end, (g + 1) * per_group) - pos;
                load[xcd] += n * work[g];
                pos += n;
            }
        }
    }
    int64_t total = 0;
    int64_t peak  = 0;
    for (int xcd = 0; xcd < NUM_XCDS; xcd++) {
        total += load[xcd];
        peak = std::max(peak, load[xcd]);
    }
    return peak * NUM_XCDS * XCD_SKEW_DEN >= total * XCD_SKEW_NUM;
}

template <typename TAB>
static bool spread_groups(const TAB &tab, const GemmPlan &plan, int cu_count) {
    return plan.splits == 1 &&
           int64_t(tab.end[tab.groups - 1]) * tab.cl * tab.cl >= int64_t(SPREAD_WGS_PER_CU) * cu_count &&
           xcd_skewed(tab.dim, tab.groups, tab.end[0]);
}

}  // namespace te_kittens::cdna5
