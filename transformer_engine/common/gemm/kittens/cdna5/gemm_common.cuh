/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/

// Shared workgroup mapping, epilogue and host planning of the gfx1250 GEMM kernels.

#pragma once

#include "hip/hip_runtime.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include "kittens.cuh"
#include "../kittens_common.h"
#include "../kittens_kernel_common.cuh"

namespace te_kittens::cdna5 {

enum struct GemmEpilogue {
    DEFAULT,
    BIAS,
    GELU_AUX,
    GELU_AUX_BIAS,
    DGELU,
    BGRADB,
    SPLIT_K,
};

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

typedef int v4i __attribute__((ext_vector_type(4)));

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

// EPI_THREADS: threads of the workgroup storing the tile (the 4-wave kernels store a 256x256 tile with 128).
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

// 4-wave kernels: copy the LDS-staged 256x256 tile (column c at c * STRIDE, 2-byte rows) to D (column-major, ld
// M) for the non-edge plain epilogue. Per thread 64 columns of 16 B, software-pipelined in batches of 8: batch b + 1
// is read from LDS before batch b is stored, so a batch's registers are reused only a batch after its stores issued
// (gemm_epilogue's loop reuses them at once: one s_wait_xcnt 0 per 4 stores), and a uniform base + 32-bit lane
// offset needs one 64-bit add per store instead of 64-bit multiply-adds. Needs 512 * M < 2^32 (callers check
// M < 2^23).
template <int THREADS, int STRIDE, typename OutT>
__device__ __forceinline__ void w4_copy_out(uint32_t lds0, OutT *d, int M, int m_tile, int n_tile) {
    constexpr int ROW_CHUNKS = 32;
    constexpr int CPI        = THREADS / ROW_CHUNKS;
    constexpr int NB         = 8;
    constexpr int BATCHES    = 256 / CPI / NB;
    static_assert(sizeof(OutT) == 2 && THREADS == 128 && BATCHES * NB * CPI == 256);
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

template <typename OutT, typename Args>
static void launch_reduce(const Args &args, const void *workspace, int splits) {
    const size_t mn     = size_t(args.M) * args.N;
    const size_t blocks = std::min<size_t>((mn / 8 + REDUCE_THREADS - 1) / REDUCE_THREADS, REDUCE_MAX_BLOCKS);
    const auto kernel = args.beta != 0.f ? splitk_reduce_kernel<OutT, true> : splitk_reduce_kernel<OutT, false>;
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(REDUCE_THREADS), 0, args.stream,
                       static_cast<const float *>(workspace), static_cast<OutT *>(args.C), args.alpha, args.beta,
                       mn, splits);
}

struct GemmPlan {
    GemmEpilogue epilogue;
    int splits;
    int bm;
    int bn;
    void *workspace;
    size_t workspace_size;  // usable bytes at workspace (aligned)
    // MXFP8 4-wave path: group-major scale tensors (row pitches sr_a / sr_b) to launch it with, else w4 = false.
    bool w4;
    const void *w4_scale_a;
    const void *w4_scale_b;
    int w4_sr_a;
    int w4_sr_b;
    bool w4_mn_sw;  // MXFP8 4-wave NN / NT: the MN-major operands' scales are group-major (else columnwise compact)
};

// Epilogue and workspace of a GEMM; the tile is 256x256, unsplit (the epilogue-fused GEMMs run it), and the kernels'
// plan_tile chooses the tile and split of DEFAULT GEMMs.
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
    const size_t pad         = ws - ws_raw;
    const size_t ws_size     = args.workspace_size > pad ? args.workspace_size - pad : 0;
    plan->epilogue = epilogue;
    plan->splits   = 1;
    plan->bm       = 256;
    plan->bn       = 256;
    plan->workspace      = reinterpret_cast<void *>(ws);
    plan->workspace_size = ws_size;
    plan->w4             = false;
    plan->w4_scale_a     = nullptr;
    plan->w4_scale_b     = nullptr;
    plan->w4_sr_a        = 0;
    plan->w4_sr_b        = 0;
    plan->w4_mn_sw       = false;
    return true;
}

}  // namespace te_kittens::cdna5
