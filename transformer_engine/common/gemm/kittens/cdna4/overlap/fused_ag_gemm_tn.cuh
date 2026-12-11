/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * License for AMD contributions = MIT. See LICENSE for more information
*************************************************************************/
#pragma once

#include "hip/hip_runtime.h"
#include "kittens.cuh"
#include "overlap_common.cuh"
#include "../mxfp8_gemm_helper.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace hk_ag_tn {

using namespace kittens;
using namespace hk_overlap;

// Per-PE pointer to each peer's [M,K] A buffer.
using PeerPtrs = hk_overlap::PeerPtrsT<bf16>;

struct TileDesc {
    int chunk_id;
    int tile_m;
    int tile_n;
};


__global__ __launch_bounds__(NUM_THREADS, 2)
void persistent_ag_bf16_gemm(const gl<bf16, 1, 1, -1, -1> A, const gl<bf16, 1, 1, -1, -1> B,
                             const gl<bf16, 1, 1, -1, -1> C, const TileDesc *__restrict__ work_queue, int num_tiles,
                             int *__restrict__ tile_counter, const PeerPtrs peers, unsigned int *__restrict__ arrive,
                             int my_pe, int tp_size, int gath_wg, int tiles_per_chunk, size_t chunk_bytes,
                             int xcd_bucket, const XcdBuckets buckets, int *__restrict__ bucket_ctr) {
    const int M       = A.rows();
    const int K       = A.cols();
    const int N_TOTAL = B.rows();
    const int k_tiles = K / K_STEP;

#include "tn_prologue.inc"
    bf16 *c_base           = reinterpret_cast<bf16 *>(&C[{0, 0, 0, 0}]);

    const int NGATH = (tp_size - 1) * gath_wg;
    if (static_cast<int>(blockIdx.x) < NGATH) {
        char *gb = reinterpret_cast<char *>(&A[{0, 0, 0, 0}]);
        gather_all<1, true>(my_pe, gath_wg, tiles_per_chunk, gb, peers, chunk_bytes, arrive);
    }

    const bool static_sched = (num_tiles <= SCHED_ROUNDS * static_cast<int>(gridDim.x));
    int sched_iter = 0;
    while (true) {
        __shared__ int s_tile_idx;
        if (threadIdx.x == 0) {
            if (xcd_bucket) {
#include "../xcd_steal.inc"
            } else {
                s_tile_idx = static_sched ? static_cast<int>(blockIdx.x + static_cast<int64_t>(sched_iter) * gridDim.x)
                                          : atomicAdd(tile_counter, 1);
            }
        }
        __syncthreads();
        int tile_idx = s_tile_idx;
        sched_iter++;
        if (tile_idx >= num_tiles) break;

        TileDesc desc = work_queue[tile_idx];
        if (desc.chunk_id != my_pe) {
            const int tm                   = desc.tile_m - desc.chunk_id * tiles_per_chunk;
            const unsigned needed_arrivals = (unsigned)gath_wg;
            unsigned int *f                = &arrive[static_cast<size_t>(desc.chunk_id) * tiles_per_chunk + tm];
            if (threadIdx.x == 0) {
                do {
                } while (AG_SPIN(f) < needed_arrivals);
                AG_ACQUIRE(f);
            }
            __syncthreads();
        }

        int block_row = desc.tile_m;
        int block_col = desc.tile_n;

        RT_A a_tile;
        RT_B b_tile_0, b_tile_1;
        RT_C c00, c01, c10, c11;
        zero(c00); zero(c01); zero(c10); zero(c11);

        int tic = 0, toc = 1;

        // Prologue: K-tile 0 into stage 0, K-tile 1 into stage 1 (As[1][1] is filled by the first main-loop body).
        G_group::load(Bs[tic][0], B, {0, 0, block_col * 2,     0}, sw_B, b_srd, b_base, b_lds_00);
        G_group::load(As[tic][0], A, {0, 0, block_row * 2,     0}, sw_A, a_srd, a_base, a_lds_00);
        G_group::load(Bs[tic][1], B, {0, 0, block_col * 2 + 1, 0}, sw_B, b_srd, b_base, b_lds_01);
        G_group::load(As[tic][1], A, {0, 0, block_row * 2 + 1, 0}, sw_A, a_srd, a_base, a_lds_01);

        if (warp_m == 1) {
            __builtin_amdgcn_s_barrier();
        }

        asm volatile("s_waitcnt vmcnt(4)");
        __builtin_amdgcn_s_barrier();

        G_group::load(Bs[toc][0], B, {0, 0, block_col * 2,     1}, sw_B, b_srd, b_base, b_lds_10);
        G_group::load(As[toc][0], A, {0, 0, block_row * 2,     1}, sw_A, a_srd, a_base, a_lds_10);
        G_group::load(Bs[toc][1], B, {0, 0, block_col * 2 + 1, 1}, sw_B, b_srd, b_base, b_lds_11);

        asm volatile("s_waitcnt vmcnt(4)");
        __builtin_amdgcn_s_barrier();

#pragma unroll 1
#include "tn_mainloop.inc"

        const int rf0 = __builtin_amdgcn_readfirstlane(block_row * WARPS_ROW * 2 + warp_m);
        const int rf1 = __builtin_amdgcn_readfirstlane(block_row * WARPS_ROW * 2 + WARPS_ROW + warp_m);
        const int cf0 = __builtin_amdgcn_readfirstlane(block_col * WARPS_COL * 2 + warp_n);
        const int cf1 = __builtin_amdgcn_readfirstlane(block_col * WARPS_COL * 2 + WARPS_COL + warp_n);
        int lane_epi  = kittens::laneid();
        asm volatile("" : "+v"(lane_epi));

        store_c_tile<bf16>(c_base, c00, rf0, cf0, N_TOTAL, lane_epi);
        store_c_tile<bf16>(c_base, c01, rf0, cf1, N_TOTAL, lane_epi);
        store_c_tile<bf16>(c_base, c10, rf1, cf0, N_TOTAL, lane_epi);
        store_c_tile<bf16>(c_base, c11, rf1, cf1, N_TOTAL, lane_epi);

    } // end persistent loop
}

static std::vector<TileDesc> build_work_queue(int M, int N_total, int K, int tp_size, int my_pe) {
    (void)K;
    const int tiles_N         = N_total / BLOCK_COL;
    const int m_local         = M / tp_size;
    const int tiles_per_chunk = m_local / BLOCK_ROW;

    std::vector<TileDesc> queue;
    queue.reserve(static_cast<size_t>(tiles_N) * tiles_per_chunk * tp_size);

    const int N_GROUP = 16;

    auto emit = [&](int chunk, int tm, int n0, int n1) {
        for (int tn = n0; tn < n1; tn++) {
            TileDesc td{};
            td.chunk_id = chunk;
            td.tile_m   = chunk * tiles_per_chunk + tm;
            td.tile_n   = tn;
            queue.push_back(td);
        }
    };

    const int nstep = (N_GROUP > 0 && N_GROUP < tiles_N) ? N_GROUP : tiles_N;

    // Local chunk first, then remote
    for (int n0 = 0; n0 < tiles_N; n0 += nstep) {
        const int n1 = std::min(n0 + nstep, tiles_N);
        for (int tm = 0; tm < tiles_per_chunk; tm++) emit(my_pe, tm, n0, n1);
    }
    for (int n0 = 0; n0 < tiles_N; n0 += nstep) {
        const int n1 = std::min(n0 + nstep, tiles_N);
        for (int tm = 0; tm < tiles_per_chunk; tm++) {
            for (int c = 0; c < tp_size; c++) {
                if (c != my_pe) emit(c, tm, n0, n1);
            }
        }
    }

    return queue;
}

static void launch_persistent(int M, int N_TOTAL, int K, bf16 *d_a, bf16 *d_b, bf16 *d_c, TileDesc *d_queue,
                              int num_tiles, int *d_tile_counter, PeerPtrs peers, unsigned int *d_arrive, int my_pe,
                              int tp_size, int gath_wg, int m_local, size_t chunk_bytes, int xcd_bucket,
                              XcdBuckets buckets, int *d_bucket_ctr, hipStream_t stream) {
    const int tiles_M         = M / BLOCK_ROW;
    const int tiles_N         = N_TOTAL / BLOCK_COL;
    const int tiles_per_chunk = m_local / BLOCK_ROW;

    gl<bf16, 1, 1, -1, -1> A_gl(d_a, nullptr, nullptr, static_cast<size_t>(M),       static_cast<size_t>(K));
    gl<bf16, 1, 1, -1, -1> B_gl(d_b, nullptr, nullptr, static_cast<size_t>(N_TOTAL), static_cast<size_t>(K));
    gl<bf16, 1, 1, -1, -1> C_gl(d_c, nullptr, nullptr, static_cast<size_t>(M),       static_cast<size_t>(N_TOTAL));

    // Gatherers are dedicated (blockIdx < NGATH) and only join the compute queue once their peer's chunk has landed.
    const int NGATH = (tp_size - 1) * gath_wg;
    int grid = tiles_M * tiles_N + NGATH;
    if (grid > GRID_CAP) grid = GRID_CAP;
    if (grid < NGATH) grid = NGATH;

    persistent_ag_bf16_gemm<<<grid, NUM_THREADS, 0, stream>>>(
        A_gl, B_gl, C_gl, d_queue, num_tiles, d_tile_counter, peers,
        d_arrive, my_pe, tp_size, gath_wg, tiles_per_chunk, chunk_bytes,
        xcd_bucket, buckets, d_bucket_ctr);
}

using persistent_fn_t = void (*)(int, int, int, bf16 *, bf16 *, bf16 *, TileDesc *, int, int *, PeerPtrs,
                                 unsigned int *, int, int, int, int, size_t, int,
                                 XcdBuckets, int *, hipStream_t);

static persistent_fn_t get_persistent_fn(int M, int N, int K) {
    (void)M; (void)N; (void)K;
    return launch_persistent;
}

}  // namespace hk_ag_tn

namespace hk_mxfp8_ag_tn {

using namespace kittens;
using namespace hk_overlap;
using namespace te_kittens::cdna4::mxfp8;

// Per-PE pointer to each peer's [N,K] B buffer (the gathered activation).
using PeerPtrs = hk_overlap::PeerPtrsT<fp8e4m3>;

using G = kittens::group<NUM_WARPS>;

struct TileDesc {
    int chunk_id;
    int tile_m;
    int tile_n;
};

constexpr int BLOCK_K = 128;

// MFMA cbsz/blgp format codes: 0 = e4m3, 1 = e5m2, per operand -- HYBRID recipes mix them, so the
// kernel is templated and get_persistent_fn() dispatches. CBSZ is the A operand (weights), BLGP
// the B operand (gathered activations).

// Scale tile shared by mxfp8 kernels; one fp8e8m0_4 per (group, lane)
using ST_Scale = kittens::st<kittens::fp8e8m0, 16, 64, kittens::st_16x64_s>;

// Reads the pre-packed lane-native scale for group lg on this lane
__device__ __forceinline__ kittens::fp8e8m0_4 lane_rd(const ST_Scale &s, int lg) {
    return reinterpret_cast<const uint32_t *>(s.data)[lg * 64 + kittens::laneid()];
}

// Epilogue for the AG path: C is [N_TOTAL, M], the same orientation mxfp8_gemm.cpp writes, so the
// col_l accumulators are transposed before the store. No bias/gelu/accumulate on this path.
template<typename RT_C, typename RT_C_T, typename OutGL>
__device__ __forceinline__ void gemm_epilogue(
    RT_C &cA, RT_C &cB, RT_C &cC, RT_C &cD,
    const OutGL &C, int block_row, int block_col, int warp_m, int warp_n) {

    auto oc = [&](int n_off, int m_off) {
        return kittens::coord<RT_C_T>{0, 0, block_col * WARPS_COL * 2 + n_off,
                                            block_row * WARPS_ROW * 2 + m_off};
    };

    RT_C_T oA, oB, oC, oD;
    kittens::transpose(oA, cA); kittens::transpose(oB, cB);
    kittens::transpose(oC, cC); kittens::transpose(oD, cD);

    kittens::store(C, oA, oc(warp_n, warp_m));
    kittens::store(C, oB, oc(WARPS_COL + warp_n, warp_m));
    kittens::store(C, oC, oc(warp_n, WARPS_ROW + warp_m));
    kittens::store(C, oD, oc(WARPS_COL + warp_n, WARPS_ROW + warp_m));
}

template <int CBSZ, int BLGP>
__global__ __launch_bounds__(NUM_THREADS, 2)
void persistent_ag_mxfp8_gemm(const gl<fp8e4m3, 1, 1, -1, -1> A, const gl<fp8e4m3, 1, 1, -1, -1> B,
    const gl<bf16, 1, 1, -1, -1> C, const gl<fp8e8m0, -1, 1, 16, 64> scale_A_gl,
    const gl<fp8e8m0, -1, 1, 16, 64> scale_B_gl, const TileDesc *__restrict__ work_queue,
    int num_tiles, int *__restrict__ tile_counter, const PeerPtrs peers, unsigned int *__restrict__ arrive,
    int my_pe, int tp_size, int gath_wg, int tiles_per_chunk, size_t chunk_bytes,
    int xcd_bucket, const XcdBuckets buckets, int *__restrict__ bucket_ctr,
    uint32_t *__restrict__ packed_sb_raw, size_t scale_base, size_t scale_chunk_bytes,
    int scale_K, int interleave_scales,
    // TN never carries a second all-gather; these exist so NN and TN share persistent_fn_t.
    [[maybe_unused]] const PeerPtrs aux_peers, [[maybe_unused]] char *__restrict__ aux_dst) {

    const int M       = A.rows();
    const int K       = A.cols();
    const int N_TOTAL = B.rows();
    const int k_iters = K / BLOCK_K;
#include "mxfp8_tn_prologue.inc"

    const int NGATH = (tp_size - 1) * gath_wg;
    if (static_cast<int>(blockIdx.x) < NGATH) {
        char *gb = reinterpret_cast<char *>(&B[{0, 0, 0, 0}]);
        if (interleave_scales) {
            // scale_smem is untouched until this block joins the compute queue, which it cannot
            // do before the gather finishes -- so stage the pack there rather than grow the LDS.
            static_assert(sizeof(scale_smem) >= 2 * 256 * sizeof(uint32_t),
                          "scale_smem too small for pack_tile_scales_from staging");
            gather_all_plus_scales<1, true, 32, 8>(
                my_pe, gath_wg, tiles_per_chunk, gb, peers, chunk_bytes, arrive,
                scale_base, scale_chunk_bytes, scale_K, packed_sb_raw, tiles_N, k_iters,
                reinterpret_cast<uint32_t *>(&scale_smem[0][0]));
        } else {
            gather_all<1, true>(my_pe, gath_wg, tiles_per_chunk, gb, peers, chunk_bytes, arrive);
        }
    }

    const bool static_sched = (num_tiles <= SCHED_ROUNDS * static_cast<int>(gridDim.x));
    int sched_iter = 0;
    while (true) {
        __shared__ int s_tile_idx;
        if (threadIdx.x == 0) {
            if (xcd_bucket) {
#include "../xcd_steal.inc"
            } else {
                s_tile_idx = static_sched ? static_cast<int>(blockIdx.x + static_cast<int64_t>(sched_iter) * gridDim.x)
                                          : atomicAdd(tile_counter, 1);
            }
        }
        __syncthreads();
        int tile_idx = s_tile_idx;
        sched_iter++;
        if (tile_idx >= num_tiles) break;

        TileDesc desc = work_queue[tile_idx];
        if (desc.chunk_id != my_pe) {
            const int tn                   = desc.tile_n - desc.chunk_id * tiles_per_chunk;
            const unsigned needed_arrivals = (unsigned)gath_wg;
            unsigned int *f                = &arrive[static_cast<size_t>(desc.chunk_id) * tiles_per_chunk + tn];
            if (threadIdx.x == 0) {
                do {
                } while (AG_SPIN(f) < needed_arrivals);
                AG_ACQUIRE(f);
            }
            __syncthreads();
        }

        int block_row = desc.tile_m;
        int block_col = desc.tile_n;

        int sa_stride = tiles_M;
        int sb_stride = tiles_N;
        int sa_batch = block_row;
        int sb_batch = block_col;

        RT_A a;
        RT_B b0, b1;
        RT_C cA, cB, cC, cD;
        kittens::zero(cA); kittens::zero(cB); kittens::zero(cC); kittens::zero(cD);

        const TileLoad a_dma = prefill_tile_load<NUM_WARPS>(&A_local[{0, 0, block_row * BLOCK_ROW, 0}],
                                                            HALF_ROW * a_row_stride, BLOCK_K * sizeof(T),
                                                            HALF_ROW * a_row_stride, a_row_stride, As);
        const TileLoad b_dma = prefill_tile_load<NUM_WARPS>(&B_local[{0, 0, block_col * BLOCK_COL, 0}],
                                                            HALF_COL * b_row_stride, BLOCK_K * sizeof(T),
                                                            HALF_COL * b_row_stride, b_row_stride, Bs);
        const ScaleLoad s_dma = prefill_scale_load(scale_A_gl, scale_B_gl, sa_batch, 2 * sb_batch, sa_stride,
                                                   2 * sb_stride, scale_smem);

        tile_load_m0(b_dma, s0, 0, 0);
        tile_load_m0(a_dma, s0, 0, 0);
        tile_load_m0(b_dma, s0, 1, 0);
        tile_load_m0(a_dma, s0, 1, 0);

        if (warp_m == 1) {
            __builtin_amdgcn_s_barrier();
        }
        asm volatile("s_waitcnt vmcnt(4)"); // wait for tic[0] halves; tic[1] halves still in flight
        __builtin_amdgcn_s_barrier();

        tile_load_m0(a_dma, !s0, 0, 1);
        tile_load_m0(b_dma, !s0, 0, 1);
        tile_load_m0(b_dma, !s0, 1, 1);
        asm volatile("s_waitcnt vmcnt(6)"); // wait for tic[1] halves; 3 toc loads + scales in flight
        __builtin_amdgcn_s_barrier();

        scale_load_m0(s_dma, s0, 0);
        asm volatile("s_waitcnt vmcnt(0)"); // drain all VMEM before first MMA
        asm volatile("s_waitcnt lgkmcnt(0)");
        __builtin_amdgcn_s_barrier();

        // The AG path opens a warp_m skew in its prologue; the shared main loop closes it under
        // this guard. The standalone GEMM includes the same file without defining it.
#define MXFP8_AG_SKEW_CLOSE 1
#include "../mxfp8_tn_mainloop.inc"
#undef MXFP8_AG_SKEW_CLOSE

        gemm_epilogue<RT_C, RT_C_T>(cA, cB, cC, cD, C, block_row, block_col, warp_m, warp_n);

    } // end persistent loop
}

static std::vector<TileDesc> build_work_queue(int M, int N_total, int K, int tp_size, int my_pe) {
    (void)K;
    const int tiles_M         = M / BLOCK_ROW;
    const int n_local         = N_total / tp_size;
    const int tiles_per_chunk = n_local / BLOCK_COL;

    std::vector<TileDesc> queue;
    queue.reserve(static_cast<size_t>(tiles_M) * tiles_per_chunk * tp_size);

    // Grouping runs over the free axis, which is M now that the gather chunks N.
    const int M_GROUP = 16;

    auto emit = [&](int chunk, int tn, int m0, int m1) {
        for (int tm = m0; tm < m1; tm++) {
            TileDesc td{};
            td.chunk_id = chunk;
            td.tile_n   = chunk * tiles_per_chunk + tn;
            td.tile_m   = tm;
            queue.push_back(td);
        }
    };

    const int mstep = (M_GROUP > 0 && M_GROUP < tiles_M) ? M_GROUP : tiles_M;

    // Local chunk first, then remote
    for (int m0 = 0; m0 < tiles_M; m0 += mstep) {
        const int m1 = std::min(m0 + mstep, tiles_M);
        for (int tn = 0; tn < tiles_per_chunk; tn++) emit(my_pe, tn, m0, m1);
    }
    for (int m0 = 0; m0 < tiles_M; m0 += mstep) {
        const int m1 = std::min(m0 + mstep, tiles_M);
        for (int tn = 0; tn < tiles_per_chunk; tn++) {
            for (int c = 0; c < tp_size; c++) {
                if (c != my_pe) emit(c, tn, m0, m1);
            }
        }
    }

    return queue;
}

template <int CBSZ, int BLGP>
static void launch_persistent(int M, int N_TOTAL, int K, fp8e4m3 *d_a, fp8e4m3 *d_b, bf16 *d_c, uint32_t *packed_sa,
                              uint32_t *packed_sb, TileDesc *d_queue, int num_tiles, int *d_tile_counter,
                              PeerPtrs peers, unsigned int *d_arrive, int my_pe, int tp_size, int gath_wg, int n_local,
                              size_t chunk_bytes, int xcd_bucket, XcdBuckets buckets, int *d_bucket_ctr,
                              size_t scale_base, size_t scale_chunk_bytes, int interleave_scales, PeerPtrs aux_peers,
                              char *d_aux_dst, hipStream_t stream) {
    const int tiles_M         = M / BLOCK_ROW;
    const int tiles_N         = N_TOTAL / BLOCK_COL;
    const int tiles_per_chunk = n_local / BLOCK_COL;
    const int k_iters = K / BLOCK_K;

    gl<fp8e4m3, 1, 1, -1, -1> A_gl(d_a, nullptr, nullptr, static_cast<size_t>(M),       static_cast<size_t>(K));
    gl<fp8e4m3, 1, 1, -1, -1> B_gl(d_b, nullptr, nullptr, static_cast<size_t>(N_TOTAL), static_cast<size_t>(K));
    gl<bf16, 1, 1, -1, -1> C_gl(d_c, nullptr, nullptr, static_cast<size_t>(N_TOTAL), static_cast<size_t>(M));

    gl<fp8e8m0, -1, 1, 16, 64> SA_gl(reinterpret_cast<kittens::fp8e8m0 *>(const_cast<uint32_t *>(packed_sa)),
                                     k_iters * tiles_M, nullptr, nullptr, nullptr);

    // B scale buffer is 2 tiles for the hi/lo group split
    gl<fp8e8m0, -1, 1, 16, 64> SB_gl(reinterpret_cast<kittens::fp8e8m0 *>(const_cast<uint32_t *>(packed_sb)),
                                     2 * k_iters * tiles_N, nullptr, nullptr, nullptr);

    // Gatherers are dedicated (blockIdx < NGATH) and only join the compute queue once their peer's chunk has landed.
    const int NGATH = (tp_size - 1) * gath_wg;
    int grid = tiles_M * tiles_N + NGATH;
    if (grid > GRID_CAP) grid = GRID_CAP;
    if (grid < NGATH) grid = NGATH;

    persistent_ag_mxfp8_gemm<CBSZ, BLGP><<<grid, NUM_THREADS, 0, stream>>>(
        A_gl, B_gl, C_gl, SA_gl, SB_gl, d_queue, num_tiles, d_tile_counter, peers,
        d_arrive, my_pe, tp_size, gath_wg, tiles_per_chunk, chunk_bytes,
        xcd_bucket, buckets, d_bucket_ctr,
        packed_sb, scale_base, scale_chunk_bytes, K / 32, interleave_scales, aux_peers,
        d_aux_dst);
}

using persistent_fn_t = void (*)(int, int, int, fp8e4m3 *, fp8e4m3 *, bf16 *, uint32_t *, uint32_t *, TileDesc *, int,
                              int *, PeerPtrs, unsigned int *, int, int, int, int, size_t, int, XcdBuckets, int *,
                              size_t, size_t, int, PeerPtrs, char *, hipStream_t);

// 4-way dispatch on the operand formats, mirroring dispatch_gemm() in mxfp8_gemm.cpp.
static persistent_fn_t get_persistent_fn(int M, int N, int K, KittensDType a_dt, KittensDType b_dt) {
    (void)M; (void)N; (void)K;
    const int a_fp8_code = fp8_code(a_dt), b_fp8_code = fp8_code(b_dt);
    if (a_fp8_code == 0 && b_fp8_code == 0) return launch_persistent<0, 0>;
    if (a_fp8_code == 0 && b_fp8_code == 1) return launch_persistent<0, 1>;
    if (a_fp8_code == 1 && b_fp8_code == 0) return launch_persistent<1, 0>;
    if (a_fp8_code == 1 && b_fp8_code == 1) return launch_persistent<1, 1>;
    return nullptr;
}

} // namespace hk_mxfp8_ag_tn
