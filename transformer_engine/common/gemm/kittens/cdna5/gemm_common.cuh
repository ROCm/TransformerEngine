/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// Shared workgroup mapping, load schedules, epilogue and host planning of the gfx1250 GEMM kernels.

#pragma once

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

constexpr int THREADS           = 128;  // the GEMM kernels: 4 waves, one per SIMD
constexpr int REDUCE_THREADS    = 256;
constexpr int REDUCE_MAX_BLOCKS = 65536;
constexpr int MAX_SPLITS        = 8;
constexpr int WS_ALIGN          = 256;
constexpr int NUM_XCDS          = 8;
constexpr int XCD_CHUNK         = 32;
constexpr int WGM               = 8;
constexpr int STAGGER_U         = 64;
constexpr int STAGGER_STEP      = 2;

// MXFP8: StaggerU key n_tile instead of m_tile for K >= STAGGER_KEY_N_MIN_K (helps long K, hurts small compact GEMMs).
constexpr int STAGGER_KEY_N_MIN_K = 8192;

// K-loop rotation (StaggerU) of a tile: (key % STAGGER_U) * STAGGER_STEP blocks, modulo k_iters - 1.
__host__ __device__ __forceinline__ int stagger_shift(int key, int k_iters) {
    return k_iters < 3 ? 0 : key % STAGGER_U * STAGGER_STEP % (k_iters - 1);
}

// Compile-time loop: f(std::integral_constant<int, I>{}) for I = 0 .. N-1, in order.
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

// 8 consecutive elements as floats (n < 8 valid ones unless vec).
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

// A function rather than inline at the call site: the kernels' codegen depends on it.
__device__ __forceinline__ int warpid_uniform() { return kittens::warpid_uniform(); }

struct TileCoord {
    int m;
    int n;
    int z;
};

// XCD remap of the dispatch id (runs of XCD_CHUNK ids per XCD share its L2), split-major, then a raster grouped by
// WGM tile columns. A bijection of the gx x gy x gz grid. Persistent kernels pass tile id t = wg + i * (grid size, a
// multiple of NUM_XCDS) and the tile grid: t % NUM_XCDS is still the XCD the workgroup runs on.
__device__ __forceinline__ TileCoord tile_of(int wg, int gx, int gy, int gz) {
    constexpr int BLOCK = NUM_XCDS * XCD_CHUNK;
    const int plane = gx * gy;
    const int nwg   = plane * gz;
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
    const int p     = id % plane;
    const int group = WGM * gx;
    const int n0    = p / group * WGM;
    const int r     = p % group;
    const int w     = gy - n0 < WGM ? gy - n0 : WGM;
    return TileCoord{r / w, n0 + r % w, id / plane};
}

__device__ __forceinline__ TileCoord workgroup_tile() {
    return tile_of(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), gridDim.x, gridDim.y, gridDim.z);
}

// StaggerU: physical K block of logical block it >= 1 (block 0, the partial head, never moves).
__device__ __forceinline__ int stagger_k(int it, int shift, int k_iters) {
    const int p = it + shift;
    return p < k_iters ? p : p - (k_iters - 1);
}

// =====================================================================================================================
// Fragment load schedules of the 4-wave kernels (2 LDS stages, TDM never drained). Per K block of KS K steps the waves
// run MMAS = KS x W WMMAs (W = FM x FN, B-outer: WMMA p is K step p / W, B fragment p % W / FM, A fragment p % FM);
// table.at[p] is the LDS -> register load issued after WMMA p. Barrier 1 at P1 (after the block's last current-stage
// load) precedes the TDM of the next-but-one block into the freed stage, barrier 2 at P2 follows the arrival of the
// next block; the loads after P2 fill the first K steps of the next block. Fragment (ks, idx) of A goes to ring slot
// (ks x FM + idx) % NAS, of B to NAS + (ks x FN + idx) % NBS. Invariants (check): WAR >= GUARD WMMAs after the slot's
// last read; RAW >= D WMMAs reading exactly the loaded fragment, no other load into the slot in between;
// current-stage loads before P1, next-stage loads after P2 (read in the next block); none in the first FIRST WMMAs of
// a block (a block starts a basic block, where the compiler forgets the WMMAs in flight); every fragment loaded once.
// =====================================================================================================================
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
    // block-relative last read of the previous content of fragment (ks, idx)'s slot (< 0: the previous block)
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

    // Earliest-deadline-first placement of n loads into positions [lo, hi), one per WMMA; false if a deadline misses.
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

    // K steps n0 .. KS - 1 as current-stage loads from FIRST, P1 right after the last of them, P2 = P1 + gap, then K
    // steps 0 .. n0 - 1 of the next block as next-stage loads.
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

    // The smallest n0 that schedules, with the widest P1 -> P2 window (one K step, halved until it fits).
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

    // Every load in its window [previous content's last read + GUARD, first use - D] (block-relative; negative = a
    // next-stage load in the previous block), EDF over the positions (P2 - MMAS, 0) and [FIRST, P1).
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

    // All P1 and P2 - P1 in {1, 2, 4, 8, 16}: the most slack before P1 (wait_ds 0), then the earliest P2.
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

// Software-pipelined K loop of the 4-wave kernels over k_iters blocks of the schedule TB (block it in stage it % 2):
// mma(p, par): WMMA p, then a compiler fence (and what may follow it); at_p1(par, it): after barrier 1, the TDM of
// block it + 2 into stage par; at_p2(par): after barrier 2 (wait_tdm<WAIT_TDM>: block it + 1 has landed);
// load(p, par): the load TB.at[p] (current stage par, next stage par ^ 1); keep(q): keep the slots WMMA q reads live
// past it (called for the GUARD WMMAs before the load; no full va_vdst wait).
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

// =====================================================================================================================
// Epilogue
// =====================================================================================================================
// Accumulator fragment (16x16 fp32, rt_16x16_s) of this lane as 8 floats.
template <typename RT>
__device__ __forceinline__ v8f frag8(const RT &t) {
    return *reinterpret_cast<const v8f *>(t.data);
}

// Split-K partials: the fp32 fragments (FM x FN per wave, lane rows row0 + 16 i, columns col0 + 16 j) straight to the
// workspace tile ws (column-major, ld M), 32-bit offsets from the uniform tile base while they fit (M < 2^22).
template <int FM, int FN, typename ACC>
__device__ __forceinline__ void store_partials(float *ws, const ACC &acc, int row0, int col0, int M, bool edge,
                                               int m_rem, int n_rem) {
    const bool small = M < (1 << 22);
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

// Stage the accumulators to LDS as StT, column c at c * (BR * sizeof(StT) + 16); scale (16-bit staging, a uniform
// branch): alpha applied before the one rounding.
template <int FM, int FN, int BR, typename StT, typename ACC>
__device__ __forceinline__ void stage_acc(uint32_t lds, const ACC &acc, int row0, int col0, float alpha, bool scale) {
    auto stage = [&](auto SCALE) {
#pragma unroll
        for (int i = 0; i < FM; i++) {
#pragma unroll
            for (int j = 0; j < FN; j++) {
                const uint32_t addr = lds + (col0 + 16 * j) * (BR * sizeof(StT) + 16) + (row0 + 16 * i) * sizeof(StT);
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

// EPI_THREADS: threads of the workgroup storing the tile.
template <int BLOCK_ROW, int BLOCK_COL, typename StT, GemmEpilogue EPILOGUE, bool ACCUMULATE, typename OutT,
          typename AuxT, bool PLAIN_ALPHA, bool EDGE, int EPI_THREADS>
__device__ __forceinline__ void gemm_epilogue(uint32_t lds0, OutT *__restrict__ d, const AuxT *__restrict__ bias,
                                              AuxT *__restrict__ aux, float alpha, float beta, int M, int N,
                                              int m_tile, int n_tile) {
    constexpr bool PLAIN    = !std::is_same_v<StT, float>;
    constexpr bool HAS_BIAS = EPILOGUE == GemmEpilogue::BIAS || EPILOGUE == GemmEpilogue::GELU_AUX_BIAS;
    constexpr bool HAS_GELU = EPILOGUE == GemmEpilogue::GELU_AUX || EPILOGUE == GemmEpilogue::GELU_AUX_BIAS;
    constexpr int STRIDE      = BLOCK_ROW * sizeof(StT) + 16;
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

// Copy the LDS-staged 256x256 tile (column c at c * STRIDE, 2-byte rows) to D (column-major, ld M) for the non-edge
// plain epilogue. Per thread 64 columns of 16 B, software-pipelined in batches of 8: batch b + 1 is read from LDS
// before batch b is stored, so a batch's registers are reused only a batch after its stores issued (gemm_epilogue's
// loop reuses them at once: one s_wait_xcnt 0 per 4 stores), and a uniform base + 32-bit lane offset needs one 64-bit
// add per store instead of 64-bit multiply-adds. Needs 512 * M < 2^32 (callers check M < 2^23).
template <int STRIDE, typename OutT>
__device__ __forceinline__ void w4_copy_out(uint32_t lds0, OutT *d, int M, int m_tile, int n_tile) {
    constexpr int ROW_CHUNKS = 32;
    constexpr int CPI        = THREADS / ROW_CHUNKS;
    constexpr int NB         = 8;
    constexpr int BATCHES    = 256 / CPI / NB;
    static_assert(sizeof(OutT) == 2 && BATCHES * NB * CPI == 256);
    const int m8 = threadIdx.x % ROW_CHUNKS;
    const int c0 = threadIdx.x / ROW_CHUNKS;
    char *base = reinterpret_cast<char *>(d + (size_t(n_tile) * 256 * M + size_t(m_tile) * 256));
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

// Staged epilogue of a BR x BC tile: accumulators -> LDS at lds0 (stage_acc), then D (and bias / aux) from LDS
// (gemm_epilogue; plain 16-bit interior 256x256 tiles by w4_copy_out).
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
    if constexpr (BR == 256 && BC == 256 && EPILOGUE == GemmEpilogue::DEFAULT && !ACCUMULATE &&
                  std::is_same_v<StT, OutT> && sizeof(OutT) == 2) {
        if (M < (1 << 23)) {
            w4_copy_out<BR * sizeof(StT) + 16>(lds0, d, M, m_tile, n_tile);
            return;
        }
    }
    gemm_epilogue<BR, BC, StT, EPILOGUE, ACCUMULATE, OutT, AuxT, PLAIN_ALPHA, false, THREADS>(
        lds0, d, bias, aux, alpha, beta, M, N, m_tile, n_tile);
}

// All partials of an element are loaded before the first add; fixed z order keeps the sum deterministic.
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

// =====================================================================================================================
// Host
// =====================================================================================================================
// Launch a GEMM kernel (THREADS threads) with `lds` bytes of dynamic LDS.
template <typename... KArgs, typename... Args>
static void launch_kernel(void (*kernel)(KArgs...), dim3 grid, int lds, hipStream_t stream, Args &&...args) {
    hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, lds);
    hipLaunchKernelGGL(kernel, grid, dim3(THREADS), lds, stream, std::forward<Args>(args)...);
}

// The split-K reduce of the fp32 partials at workspace into D (fp32, fp16 or bf16).
template <typename Args>
static void launch_reduce(const Args &args, const void *workspace, int splits) {
    auto launch = [&](auto out) {
        using OutT          = decltype(out);
        const size_t mn     = size_t(args.M) * args.N;
        const size_t blocks = std::min<size_t>((mn / 8 + REDUCE_THREADS - 1) / REDUCE_THREADS, REDUCE_MAX_BLOCKS);
        const auto kernel = args.beta != 0.f ? splitk_reduce_kernel<OutT, true> : splitk_reduce_kernel<OutT, false>;
        hipLaunchKernelGGL(kernel, dim3(blocks), dim3(REDUCE_THREADS), 0, args.stream,
                           static_cast<const float *>(workspace), static_cast<OutT *>(args.C), args.alpha, args.beta,
                           mn, splits);
    };
    if (args.out_dtype == KITTENS_FLOAT32) {
        launch(float{});
    } else if (args.out_dtype == KITTENS_FLOAT16) {
        launch(_Float16{});
    } else {
        launch(__bf16{});
    }
}

// Every pointer 16-byte aligned (nullptr included).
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
    size_t workspace_size = 0;  // usable bytes at workspace (aligned)
    // MXFP8 256x256: the scale tensors to launch it with (K-major: group-major, row pitch sr_a / sr_b)
    const void *scale_a = nullptr;
    const void *scale_b = nullptr;
    int sr_a            = 0;
    int sr_b            = 0;
};

// Epilogue and workspace of a GEMM; the tile is 256x256, unsplit (the epilogue-fused GEMMs run it), and plan_tile
// chooses the tile and split of DEFAULT GEMMs.
template <typename Args>
static bool plan_gemm(const Args &args, GemmPlan *plan) {
    const bool bias = args.bias != nullptr;
    const bool aux  = args.aux_gelu != nullptr;
    if ((bias && aux && args.bias_dtype != args.aux_dtype) || (args.grad && bias && aux)) {
        return false;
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

// Per-CU time model of a tile (fitted on measured tile x split sweeps): a workgroup takes
// kb x max(share x tc, tb x act) + share x f us for kb = ceil(K blocks / s) (tc = compute-bound time per block, tb =
// per-block time when every CU streams, scaled by act = workgroups resident per CU, f = fixed cost: head latency,
// epilogue; share = 1 alone or 2 x f2 for occ = 2 co-resident workgroups); full rounds then the last one;
// + sa x s x M x N / CUs + sb for split-K's partials and reduce.
struct TileModel {
    int bm;
    int bn;
    int occ;
    int max_split;
    double tc;
    double tb;
    double f;
};
struct TileCosts {
    double f2;
    double sa;
    double sb;
    int split_round_kb;  // a split grid beyond one occupancy round only with >= split_round_kb K blocks per split
};

// DEFAULT GEMMs: the tile x split (from `splits`, up to the tile's max_split; every split >= 1 K block, partials
// within the workspace) with the least modelled busiest-CU time; extra_256 is added to the 256x256 tile's. Ties keep
// the earlier candidate.
template <size_t NT, size_t NS>
static void plan_tile(const TileModel (&tiles)[NT], const int (&splits)[NS], const TileCosts &k, int block_k,
                      double extra_256, int M, int N, int K, int cu_count, GemmPlan *plan) {
    const int cu         = std::max(cu_count, 1);
    const int nb         = kittens::ceil_div(K, block_k);
    const size_t part    = size_t(M) * N * sizeof(float);
    const int max_splits = M % 8 == 0 ? int(std::min<size_t>(plan->workspace_size / part, MAX_SPLITS)) : 1;
    double best = 0;
    for (const TileModel &c : tiles) {
        for (int s : splits) {
            if (s > c.max_split || (s > 1 && (s > K / block_k || s > max_splits))) {
                continue;
            }
            const double wgs = double(kittens::ceil_div(M, c.bm)) * kittens::ceil_div(N, c.bn) * s;
            const int kb     = kittens::ceil_div(nb, s);
            if (s > 1 && wgs > double(c.occ) * cu && kb < k.split_round_kb) {
                continue;
            }
            auto wg_time = [&](double act, double share) {
                return kb * std::max(share * c.tc, c.tb * act) + share * c.f;
            };
            const double slots  = double(cu) * c.occ;
            const double rounds = std::ceil(wgs / slots);
            const double last   = wgs - (rounds - 1) * slots;
            const double full   = c.occ == 2 ? wg_time(2.0, 2.0 * k.f2) : wg_time(1.0, 1.0);
            const double tail   = last > cu ? wg_time(last / cu, 2.0 * k.f2) : wg_time(last / cu, 1.0);
            double time = (rounds - 1) * full + tail;
            if (s > 1) {
                time += k.sa * s * double(M) * N / cu + k.sb;
            }
            if (c.bm == 256 && c.bn == 256 && extra_256 > 0) {
                time += extra_256;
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

}  // namespace te_kittens::cdna5
