# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted by AMD from the FlyDSL project's gfx1250 A8W8 GEMM
# (kernels/gemm/gemm_a8w8_256x256_gfx1250.py).

"""FlyDSL MXFP8 TN/NN/NT GEMM for gfx1250.

D[M, N] = gelu?(alpha * dequant(a) @ dequant(b)^T + beta * D + bias) for the kernel operands a (TE's
B) and b (TE's A), E4M3 or E5M2, read in TE's MXFP8 storage: rowwise data is K-contiguous ([MN, K]),
columnwise data keeps the logical shape and is MN-contiguous ([K, MN]); either orientation's scales
are the gfx1250 GEMM-swizzled E8M0 layout [ceil(K/128)][MN][4 B]. M, N and K are multiples of 32;
addresses are 64-bit, so operands and outputs may exceed 4 GiB.

Epilogues: alpha, beta (D's current tile comes in by TDM load) and bias apply in registers before
the TDM store. GELU stages its FP32 input in LDS, from where 8-column chunks go out as the GELU
input and, through GELU, as D. With split-K, the reduction applies alpha and beta; bias and GELU
run without split-K.

plan_gemm() picks output tiles of 256 or 128 rows by 256 or 128 columns and splits K up to 8 ways
from a fitted cost model: smaller tiles and split-K fill the GPU on small outputs, and split-K has
to save more than the host time of its extra launch. Split-K writes FP32 partial sums to a
workspace that a second kernel reduces into D, and grids of more than one wave stagger the start of
each cluster row's K loop. A workgroup has 4 waves (2x2) and LDS slots of 256 K (two 128-K
WMMA steps), as many as fit up to 2 for 256x256 tiles, 3 for mixed ones and 4 for 128x128. Each wave
owns one TDM descriptor (a, b, a scales or b scales) and refills the slot it consumed behind a split
barrier. K-contiguous tiles arrive as 256-byte rows padded to 272 bytes. MN-contiguous tiles arrive
as 256 K rows of the tile width along MN (padded by 16 B) whose K rows, in each group of 32, a 5-D
descriptor stores in the order 0-7, 16-23, 8-15, 24-31, so eight conflict-free ds_load_tr8_b64 build
a WMMA fragment. The WMMA is v_wmma_scale_f32_16x16x128_f8f6f4 with b as its first operand, so each
lane holds 8 consecutive output columns. On B0, 2-wide workgroup clusters share a and b tiles
through TDM multicast. The output is staged in LDS and written by TDM stores; M and N tails are
zero-filled on load and clipped on store. A K tail (K % 256) is the last slot fill, loaded through
descriptors whose K extent ends at K, so the TDM zero-fills the rest of the slot. Under a CU
reservation (NVTE_EXT_MARGIN_SM), the kernels run on a stream limited to the CUs left, planned for
those CUs, and without clusters if fewer than half of the CUs are left.
"""

import contextlib
import ctypes
import functools
import itertools
from typing import NamedTuple, Optional

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, gpu, math, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import Constexpr, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from .cu_reservation import reserved_cus, reserved_stream
from .exceptions import FlyDSLUnsupportedError

TILES = (128, 256)  # output tile rows / columns
WMMA_K = 128
KPAIR = 2  # WMMA K steps per LDS slot
SLOT_K = WMMA_K * KPAIR
LDS_PAD = 16
K_ROW = SLOT_K + LDS_PAD  # LDS bytes per row of a K-contiguous tile
LDS_BYTES = 320 * 1024


def _stage_bytes(tile, mn_major):
    """LDS bytes per slot of one operand: 256 K rows of the tile width or tile rows of 256 K."""
    return SLOT_K * (tile + LDS_PAD) if mn_major else tile * K_ROW


def _num_slots(tile_m, tile_n, a_mn, b_mn):
    """LDS slots: up to 2 / 3 / 4 for 256x256 / mixed / 128x128 tiles, as many as fit."""
    per_slot = (
        _stage_bytes(tile_m, a_mn) + _stage_bytes(tile_n, b_mn) + KPAIR * (tile_m + tile_n) * 4
    )
    preferred = {512: 2, 384: 3, 256: 4}[tile_m + tile_n]
    return max(n for n in range(2, preferred + 1) if n * per_slot <= LDS_BYTES)


OUT_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}  # also bias and GELU input
_ELEMS = (fx.Float32, fx.BFloat16, fx.Float16)  # by OUT_KINDS value
_FP8_ELEMS = (fx.Float8E4M3FN, fx.Float8E5M2)  # operand formats: 0 = E4M3, 1 = E5M2
CLUSTER_SYNC_REVS = 8
SPLITS = (1, 2, 3, 4, 6, 8)  # K splits the planner considers
REDUCE_THREADS = 256
REDUCE_VEC = 8  # outputs per thread of the split-K reduction
# Planner cost model, fitted on MI455X B0 (256 CUs) to the dense GEMM benchmark's MXFP8 shapes:
# microseconds per 256-K slot fill and fixed per workgroup for each tile shape; split-K adds
# microseconds fixed and per partial sum output element.
_TILE_COST = {
    (128, 128): (0.571, 1.87),
    (256, 128): (0.729, 2.64),
    (128, 256): (0.683, 2.84),
    (256, 256): (0.891, 3.87),
}
_SPLIT_COST = (2.19, 0.855e-6)
# Host time of the split-K reduction's launch (MI455X B0: 12.0 instead of 8.5 us per general_gemm
# call). Split-K has to save more GPU time than that: small GEMMs are host bound, so their wall time
# includes it in full.
_SPLIT_LAUNCH_COST = 3.5
# hipDeviceAttributeAsicRevision (hip_runtime_api.h); TE's C++ reads the same field
# (asic_revision()).
_HIP_ATTRIBUTE_ASIC_REVISION = 10012


def _lds_copy_ops(bits):
    """Load / store callables for one bits-wide LDS access at a byte address."""
    layout = fx.make_layout(bits // 32, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=bits // 8
    )

    def _view(addr, offset):
        return fx.Tensor(
            fx.make_view(fx.inttoptr(ptr_ty, fx.Int32(addr) + fx.Int32(offset)), layout)
        )

    def load(addr, offset):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy(atom, _view(addr, offset), rmem)
        return rmem.load()

    def store(addr, offset, data):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        rmem.store(data)
        fx.copy(atom, rmem, _view(addr, offset))

    return load, store


def _lds_load_tr8(addr, offset):
    """ds_load_tr8_b64: eight bytes per lane, transposed across each 16-lane row group."""
    ptr = _llvm.inttoptr(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(addr) + fx.Int32(offset))
    )
    return Vec(_rocdl_ops.ds_load_tr8_b64(T.vec(2, T.i32), ptr))


def _lds_flush():
    """Drain the LDS write queue before a TDM op (gfx1250 hardware bug, see TE's lds_flush()).

    DS writes (and indirect-path TDM writes) leave the queue after s_wait_dscnt returns, and TDM
    copies do not wait for it; six lanes OR-ing zero into one dword serialize behind every queued
    write. In expert scheduling mode the hardware does not interlock ALU results and the compiler
    adds no waits inside inline asm, so the sequence waits for each EXEC and VGPR write itself
    (s_wait_alu 0).
    """
    _llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [],
        "s_mov_b32 $0, exec_lo\n"
        "s_mov_b32 exec_lo, 0x3f\n"
        "s_wait_alu 0x0\n"
        "v_mov_b32 $1, 0\n"
        "s_wait_alu 0x0\n"
        "ds_or_b32 $1, $1\n"
        "s_mov_b32 exec_lo, $0\n"
        "s_wait_alu 0x0\n"
        "s_wait_dscnt 0x0",
        "=&s,=&v,~{memory}",
        has_side_effects=True,
    )


def _fence_signal(outstanding):
    rocdl.s_wait_tensorcnt(outstanding)
    rocdl.s_barrier_signal(-1)


def _fence_wait():
    rocdl.s_barrier_wait(-1)


def _fence(outstanding, use_cluster):
    rocdl.s_wait_tensorcnt(outstanding)
    if use_cluster:
        cluster.cluster_barrier()
    else:
        gpu.barrier()


def _mcast_masks(local_x, local_y, cluster_m, cluster_n):
    """TDM workgroup masks: a goes to the cluster's row (same local_x), b to its column."""
    a_pattern = sum(1 << (ly * cluster_m) for ly in range(cluster_n))
    a_mask = fx.Int32(a_pattern) << fx.Int32(local_x)
    b_mask = fx.Int32((1 << cluster_m) - 1) << (fx.Int32(local_y) * cluster_m)
    return a_mask.ir_value(), b_mask.ir_value()


def _gelu_tanh(x):
    """tanh-approximation GELU (PyTorch approximate='tanh'), through exp of a non-positive argument:
    0.5 x (1 + tanh(y)), y = sqrt(2/pi) (x + 0.044715 x^3)."""
    y = fx.Float32(0.7978845608) * (x + fx.Float32(0.044715) * x * x * x)
    e = math.exp(fx.Float32(-2.0) * fx.Float32(y).maximumf(fx.Float32(0.0) - y))
    num = (y > fx.Float32(0.0)).select(fx.Float32(2.0), fx.Float32(2.0) * e)
    return fx.Float32(0.5) * x * (num / (fx.Float32(1.0) + e))


@flyc.jit
def _launch_mxfp8_gemm(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_sa: fx.Pointer,
    arg_sb: fx.Pointer,
    arg_bias: fx.Pointer,
    arg_aux: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    i32_k: fx.Int32,
    i32_splits: fx.Int32,
    i32_stagger: fx.Int32,
    f32_alpha: fx.Float32,
    f32_beta: fx.Float32,
    grid_m: fx.Int32,
    grid_n: fx.Int32,
    stream: fx.Stream,
    A_MN: Constexpr[bool],
    B_MN: Constexpr[bool],
    OUT_KIND: Constexpr[int],
    CLUSTER_M: Constexpr[int],
    CLUSTER_N: Constexpr[int],
    TILE_M: Constexpr[int],
    TILE_N: Constexpr[int],
    A_FMT: Constexpr[int],
    B_FMT: Constexpr[int],
    EPI_ALPHA: Constexpr[bool],
    EPI_BETA: Constexpr[bool],
    BIAS_KIND: Constexpr[int],
    AUX_KIND: Constexpr[int],
):
    tile_m, tile_n = TILE_M, TILE_N
    kpair, num_slots = KPAIR, _num_slots(TILE_M, TILE_N, A_MN, B_MN)
    m_warp, n_warp = 2, 2
    UNROLL = num_slots * kpair  # WMMA K steps per steady-state revolution
    use_cluster = CLUSTER_M * CLUSTER_N > 1
    WMMA_M = WMMA_N = 16
    WAVE = fx.num_warp_threads()
    warp_tile_m, warp_tile_n = tile_m // m_warp, tile_n // n_warp
    wmma_m_rep, wmma_n_rep = warp_tile_m // WMMA_M, warp_tile_n // WMMA_N
    half_m, half_n = wmma_m_rep // 2, wmma_n_rep // 2
    n_acc = wmma_m_rep * wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE
    out_elem = _ELEMS[OUT_KIND]
    out_bytes = 4 if OUT_KIND == 0 else 2
    C_LDS_ROW = tile_n + 8
    # Epilogue: D = gelu?(alpha * acc + beta * D + bias); GELU also writes its input to aux.
    has_bias, has_gelu = BIAS_KIND >= 0, AUX_KIND >= 0
    G_LDS_ROW = tile_n + 4  # FP32 GELU-input staging row
    # LDS row bytes and rows per slot: K-contiguous tiles hold tile rows of 256 K, MN-contiguous
    # ones 256 K rows.
    ROW_A, ROW_B = (tile_m + LDS_PAD if A_MN else K_ROW), (tile_n + LDS_PAD if B_MN else K_ROW)
    STAGE_A, STAGE_B = _stage_bytes(tile_m, A_MN), _stage_bytes(tile_n, B_MN)
    # Scales: one dword (4 E8M0 = 128 K) per row and K step; a slot holds [kpair][rows][4].
    STAGE_SA, STAGE_SB = kpair * tile_m * 4, kpair * tile_n * 4
    PLANAR_B_BASE = 0
    PLANAR_A_BASE = PLANAR_B_BASE + num_slots * STAGE_B
    PLANAR_SA_BASE = PLANAR_A_BASE + num_slots * STAGE_A
    PLANAR_SB_BASE = PLANAR_SA_BASE + num_slots * STAGE_SA
    PLANAR_END = PLANAR_SB_BASE + num_slots * STAGE_SB
    ARENA = max(PLANAR_END, tile_m * (G_LDS_ROW * 4 if has_gelu else C_LDS_ROW * out_bytes))
    kinds = ("f32", "bf16", "f16")
    epi_name = (
        ("_alpha" if EPI_ALPHA else "")
        + ("_beta" if EPI_BETA else "")
        + (f"_bias{kinds[BIAS_KIND]}" if has_bias else "")
        + (f"_gelu{kinds[AUX_KIND]}" if has_gelu else "")
    )
    kernel_name = (
        f"te_flydsl_mxfp8_gemm_gfx1250_{'N' if B_MN else 'T'}{'T' if A_MN else 'N'}"
        f"_{'e5' if A_FMT else 'e4'}{'e5' if B_FMT else 'e4'}_{kinds[OUT_KIND]}{epi_name}"
        f"_t{tile_m}x{tile_n}_cm{CLUSTER_M}_cn{CLUSTER_N}"
    )

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_aux: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_splits: fx.Int32,
        i32_stagger: fx.Int32,
        f32_alpha: fx.Float32,
        f32_beta: fx.Float32,
    ):
        m64, n64, k64 = fx.Int64(i32_m), fx.Int64(i32_n), fx.Int64(i32_k)

        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, bid_z = fx.block_idx
        # Split-K: workgroup z reduces LDS slot fills [fill0, fill0 + SUPERS) of K into partial sum
        # z of D.
        # K is a multiple of 32; the last fill (the partial one if K % 256) loads with descriptors
        # whose K extent ends at K, so the TDM zero-fills the rest of the slot.
        fills = (i32_k + SLOT_K - 1) // SLOT_K
        k_rem = i32_k % SLOT_K
        tail_fill = (k_rem != 0).select(fills - 1, fx.Int32(-1))
        split = fx.Int32(bid_z)
        fill0 = fx.Int32(rocdl.readfirstlane(T.i32, fills * split // i32_splits))
        SUPERS = fx.Int32(rocdl.readfirstlane(T.i32, fills * (split + 1) // i32_splits)) - fill0
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // WAVE))
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp
        a_mask, b_mask = 0, 0
        if const_expr(use_cluster):
            local_x, local_y = cluster.compute_cluster_position()
            a_mask, b_mask = _mcast_masks(local_x, local_y, CLUSTER_M, CLUSTER_N)
        blk_m = bid_x * tile_m
        blk_n = bid_y * tile_n
        blk_m64, blk_n64 = fx.Int64(blk_m), fx.Int64(blk_n)
        m_left = i32_m - blk_m  # rows of a, D from this tile on
        n_left = i32_n - blk_n

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA)
        base_ptr = arena.base_ptr

        def _planar_base(offset, stride, stage):
            return fx.Int64(fx.ptrtoint(fx.add_offset(base_ptr, offset + stage * stride)))

        def _view(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        def _gv(base, off, shape, stride):
            return _view(fx.add_offset(base, off), shape, stride)

        zero4, zero8 = fx.full(4, 0, fx.Int32), fx.full(8, 0, fx.Int32)

        def _desc_2d(tensor, lds_off, shape, gstride, mask, pad, outer_left=None, inner_left=None):
            d = tdm_ops.make_tensor_descriptor_2d(
                global_ptr=tensor,
                lds_memref=_view(fx.add_offset(base_ptr, lds_off), shape, (shape[1] + pad, 1)),
                global_offset=(0, 0),
                tensor_shape=shape,
                strides=(gstride, 1),
                tile_shape=shape,
                elem_bytes=1,
                pad_interval=shape[1] if pad else 0,
                pad_amount=pad,
                num_warps=1,
                workgroup_mask=mask,
                early_timeout=use_cluster,
                oob_outer_bound=outer_left,
                oob_inner_bound=inner_left,
            )
            return Vec(d.dgroup0), Vec(d.dgroup1), zero4, zero4

        def _desc_mn(base, blk64, mn_left, mn_total, lds_off, mask, tile):
            """[K=256][MN=tile] tile of an MN-contiguous operand, K rows permuted in groups of 32.

            Dwords: dim0 = MN (OOB beyond the tensor reads zero), dim1 = 8 rows (stride 1 row), dim2
            = 2 (16 rows), dim3 = 2 (8 rows), dim4 = 32-row groups; LDS takes them in that order, 16
            B padded after each row of tile bytes. Returns the descriptor groups plus the tail
            fill's group 3, whose dim4 extent holds only the K rows left.
            """
            addr = fx.Int64(fx.ptrtoint(fx.add_offset(base, blk64)))
            lds = fx.Int32(fx.ptrtoint(fx.add_offset(base_ptr, lds_off)))
            dim0 = fx.Int32(rocdl.readfirstlane(T.i32, mn_left // 4))
            row = fx.Int32(mn_total) // 4  # dwords per K row
            pad_interval = (tile // 4).bit_length() - 2  # log2(row dwords) - 1
            flags = (
                (2 << 16)
                | (1 << 20)
                | (pad_interval << 22)
                | (3 << 25)
                | ((1 if use_cluster else 0) << 21)
            )
            g0 = Vec.from_elements(
                [fx.Int32(1), lds, fx.Int32(addr), fx.Int32(addr >> 32) | fx.Int32(-(1 << 31))],
                fx.Int32,
            )
            g1 = Vec.from_elements(
                [
                    fx.Int32(flags) | (fx.Int32(mask) & 0xFFFF),
                    (dim0 & 0xFFFF) << 16,
                    ((dim0 >> 16) & 0xFFFF) | fx.Int32(8 << 16),
                    fx.Int32((tile // 4) << 16),
                    fx.Int32(8 | (2 << 16)),
                    row,
                    (row * 16 & 0xFFFF) << 16,
                    (row * 16) >> 16,
                ],
                fx.Int32,
            )
            g2 = Vec.from_elements([fx.Int32(2), fx.Int32(2), row * 8, fx.Int32(2 << 16)], fx.Int32)
            g3 = Vec.from_elements(
                [row * 32, fx.Int32(8 << 16), fx.Int32(8 << 16), fx.Int32(0)], fx.Int32
            )
            g3_tail = Vec.from_elements(
                [row * 32, (k_rem // 32) << 16, fx.Int32(8 << 16), fx.Int32(0)], fx.Int32
            )
            return g0, g1, g2, g3, g3_tail

        a_base8, b_base8 = fx.recast_iter(fx.Int8, arg_a), fx.recast_iter(fx.Int8, arg_b)

        def _kmajor_desc(base8, blk64, rows, lds_off, mask, left):
            g = _gv(base8, blk64 * k64, (rows, SLOT_K), (SLOT_K, 1))
            d = _desc_2d(g, lds_off, (rows, SLOT_K), i32_k, mask, LDS_PAD, outer_left=left)
            tail = _desc_2d(
                g, lds_off, (rows, SLOT_K), i32_k, mask, LDS_PAD, outer_left=left, inner_left=k_rem
            )
            return (*d, tail[1], d[3])

        def _wave_desc(w):
            """Wave w's descriptor groups (a, b, a scales, b scales), groups 1 and 3 for the tail
            fill, and its per-slot LDS and global strides."""
            if const_expr(w == 0):
                if const_expr(A_MN):
                    g0, g1, g2, g3, g3_tail = _desc_mn(
                        a_base8, blk_m64, m_left, i32_m, PLANAR_A_BASE, a_mask, tile_m
                    )
                    return (g0, g1, g2, g3, g1, g3_tail, fx.Int32(STAGE_A), m64 * SLOT_K)
                d = _kmajor_desc(a_base8, blk_m64, tile_m, PLANAR_A_BASE, a_mask, m_left)
                return (*d, fx.Int32(STAGE_A), fx.Int64(SLOT_K))
            if const_expr(w == 1):
                if const_expr(B_MN):
                    g0, g1, g2, g3, g3_tail = _desc_mn(
                        b_base8, blk_n64, n_left, i32_n, PLANAR_B_BASE, b_mask, tile_n
                    )
                    return (g0, g1, g2, g3, g1, g3_tail, fx.Int32(STAGE_B), n64 * SLOT_K)
                d = _kmajor_desc(b_base8, blk_n64, tile_n, PLANAR_B_BASE, b_mask, n_left)
                return (*d, fx.Int32(STAGE_B), fx.Int64(SLOT_K))
            # Scales: kpair rows of [rows][4 B] each, MN * 4 bytes apart in TE's layout; the tail
            # fill has one row per 128 K left.
            blk64, sc, base, rows_total, left, mask, tile, stage = (
                (blk_m64, arg_sa, PLANAR_SA_BASE, i32_m, m_left, a_mask, tile_m, STAGE_SA)
                if w == 2
                else (blk_n64, arg_sb, PLANAR_SB_BASE, i32_n, n_left, b_mask, tile_n, STAGE_SB)
            )
            shape = (kpair, tile * 4)
            g = _gv(sc, blk64 * 4, shape, (shape[1], 1))
            d = _desc_2d(g, base, shape, rows_total * 4, mask, 0, inner_left=left * 4)
            tail = _desc_2d(
                g,
                base,
                shape,
                rows_total * 4,
                mask,
                0,
                outer_left=(k_rem + 127) // 128,
                inner_left=left * 4,
            )
            return (*d, tail[1], d[3], fx.Int32(stage), fx.Int64(rows_total) * (4 * kpair))

        d0, d1, d2, d3, d1_tail, d3_tail = zero4, zero8, zero4, zero4, zero8, zero4
        d_lds, d_step = fx.Int32(0), fx.Int64(0)
        if wave == 0:
            d0, d1, d2, d3, d1_tail, d3_tail, d_lds, d_step = _wave_desc(0)
        elif wave == 1:
            d0, d1, d2, d3, d1_tail, d3_tail, d_lds, d_step = _wave_desc(1)
        elif wave == 2:
            d0, d1, d2, d3, d1_tail, d3_tail, d_lds, d_step = _wave_desc(2)
        else:
            d0, d1, d2, d3, d1_tail, d3_tail, d_lds, d_step = _wave_desc(3)
        tdm_base_lds, tdm_base_lo, tdm_base_hi = d0[1], d0[2], d0[3]
        # 64-bit address math: a fill's offset reaches the operand's size, which may exceed 4 GiB.
        # Dword 3 holds address bits 32-61 in its bits [29:0] and the descriptor type in [31:30].
        tdm_base64 = (fx.Int64(tdm_base_hi & fx.Int32(0x3FFFFFFF)) << 32) | (
            fx.Int64(tdm_base_lo) & fx.Int64(0xFFFFFFFF)
        )
        tdm_flags = tdm_base_hi & fx.Int32(-(1 << 30))

        def _prepare_tdm(slot, j):
            """This wave's descriptor and group 3 for LDS slot `slot` and slot fill `j` (K offset
            j * 256), with the tail fill's K extents if j is the partial last fill."""
            tail = j == tail_fill
            desc = tdm_ops.TDMDescriptor2D(as_ir_value(d0), as_ir_value(tail.select(d1_tail, d1)))
            desc = tdm_ops.update_tensor_descriptor_2d_lds_addr(desc, tdm_base_lds + d_lds * slot)
            addr = tdm_base64 + fx.Int64(j) * d_step
            desc = tdm_ops.update_tensor_descriptor_2d_addr_lo_hi(
                desc,
                as_ir_value(fx.Int32(addr)),
                as_ir_value((fx.Int32(addr >> 32) & fx.Int32(0x3FFFFFFF)) | tdm_flags),
            )
            return desc, tail.select(d3_tail, d3)

        def _issue(prepared):
            desc, g3 = prepared
            _lds_flush()
            rocdl.tensor_load_to_lds(
                as_ir_value(desc.dgroup0),
                as_ir_value(desc.dgroup1),
                as_ir_value(d2),
                as_ir_value(g3),
                as_ir_value(zero8),
            )

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n

        # b is the WMMA's A operand: each lane then owns 8 consecutive N columns of one M row of D.
        wmma_atoms = [
            [
                fx.make_mma_atom(
                    fx.rocdl.WMMAScale(
                        WMMA_M,
                        WMMA_N,
                        WMMA_K,
                        _FP8_ELEMS[B_FMT],
                        _FP8_ELEMS[A_FMT],
                        fx.Float32,
                        opsel_a=sb_sel,
                        opsel_b=sa_sel,
                    )
                )
                for sa_sel in range_constexpr(2)
            ]
            for sb_sel in range_constexpr(2)
        ]
        c_frags = [None] * n_acc
        for qm, qn, im, jn in itertools.product(range(2), range(2), range(half_m), range(half_n)):
            c_frags[(qm * half_m + im) * wmma_n_rep + qn * half_n + jn] = fx.make_rmem_tensor(
                8, fx.Float32
            )
        for cf in c_frags:
            cf.store(fx.full(8, 0.0, fx.Float32))

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        def _mma_one(wm, wn, act, wt, sa_k, sb_k):
            idx = wm * wmma_n_rep + wn
            fx.gemm(
                wmma_atoms[wn % 2][wm % 2],
                c_frags[idx],
                wt,
                act,
                c_frags[idx],
                scale_a=sb_k[wn // 2],
                scale_b=sa_k[wm // 2],
            )

        if const_expr(use_cluster):
            cluster.cluster_barrier()

        # Fragment geometry per operand orientation. K-contiguous: lane16 picks the row, kgrp the 16
        # B K chunk parity; four ds_load_b128 32 B apart. MN-contiguous (HK's ds_load_tr8_b64
        # pattern): lanes point at 8 B row pieces of an 8 x 16 block, eight loads 16 K rows apart.
        tr_row = (lane16 & 3) + 4 * (lane16 >> 3)
        tr_col = 8 * ((lane16 >> 2) & 1)

        def _lane_byte(mn, w0, row):
            if const_expr(mn):
                return fx.Int64((8 * kgrp + tr_row) * row + w0 + tr_col)
            return fx.Int64((w0 + lane16) * row + kgrp * 16)

        par_a = WMMA_K * ROW_A if A_MN else WMMA_K  # next WMMA K step within a slot
        par_b = WMMA_K * ROW_B if B_MN else WMMA_K
        a_byte, b_byte = _lane_byte(A_MN, wmb, ROW_A), _lane_byte(B_MN, wnb, ROW_B)
        sa_byte = fx.Int64((wmb + lane) * 4)
        sb_byte = fx.Int64((wnb + lane) * 4)
        stage_a_addr, stage_b_addr, stage_sa_addr, stage_sb_addr = [], [], [], []
        for addr_stage in range_constexpr(UNROLL):
            slot, par = addr_stage // kpair, addr_stage % kpair
            stage_a_addr.append(_planar_base(PLANAR_A_BASE, STAGE_A, slot) + a_byte + par * par_a)
            stage_b_addr.append(_planar_base(PLANAR_B_BASE, STAGE_B, slot) + b_byte + par * par_b)
            stage_sa_addr.append(
                _planar_base(PLANAR_SA_BASE, STAGE_SA, slot) + sa_byte + par * tile_m * 4
            )
            stage_sb_addr.append(
                _planar_base(PLANAR_SB_BASE, STAGE_SB, slot) + sb_byte + par * tile_n * 4
            )

        lds_load_b32, _ = _lds_copy_ops(32)
        lds_load_b128, _ = _lds_copy_ops(128)
        n_slots = half_m * half_n  # WMMAs per 64x64 quadrant

        def _is_mn(kind):
            return A_MN if kind == "a" else B_MN

        def _ds_per_frag(kind):
            return 8 if _is_mn(kind) else 4

        def _frag_base(kind, stage):
            return stage_a_addr[stage] if const_expr(kind == "a") else stage_b_addr[stage]

        def _join(v, n):
            """Concatenate the 4 (n = 4) or 8 (n = 2) n-dword pieces v into a 16-dword fragment."""
            pairs = [
                v[2 * i].shuffle(v[2 * i + 1], list(range(2 * n)))
                for i in range_constexpr(len(v) // 2)
            ]
            quads = [
                pairs[2 * i].shuffle(pairs[2 * i + 1], list(range(4 * n)))
                for i in range_constexpr(len(pairs) // 2)
            ]
            if const_expr(len(quads) == 1):
                return quads[0]
            return quads[0].shuffle(quads[1], list(range(8 * n)))

        def _frag_load(kind, addr, idx, j):
            """Load j of fragment idx (16 MN rows or columns of this wave's tile)."""
            row = ROW_A if kind == "a" else ROW_B
            if const_expr(_is_mn(kind)):
                return _lds_load_tr8(addr, idx * 16 + j * 16 * row)
            return Vec(lds_load_b128(addr, idx * 16 * row + 32 * j))

        def _piece(kind):
            return 2 if _is_mn(kind) else 4  # dwords per load

        def _stage_load_frag(kind, stage, idx):
            addr = _frag_base(kind, stage)
            loads = [_frag_load(kind, addr, idx, j) for j in range_constexpr(_ds_per_frag(kind))]
            return _join(loads, _piece(kind))

        def _stage_load_sa(stage, sm):
            return lds_load_b32(stage_sa_addr[stage], sm * 128)[0]

        def _stage_load_sb(stage, sn):
            return lds_load_b32(stage_sb_addr[stage], sn * 128)[0]

        seed_a = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(half_m)]
        seed_b = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(half_n)]
        seed_sa = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(half_m)]
        seed_sb = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(half_n)]

        def _seed_thunks(stage):
            """Seed loads of the next K step, one producer per WMMA slot: (early, tail)."""
            head = [
                lambda sm=sm: seed_sa[sm].store(
                    Vec.from_elements([_stage_load_sa(stage, sm)], fx.Int32)
                )
                for sm in range_constexpr(half_m)
            ] + [
                lambda sn=sn: seed_sb[sn].store(
                    Vec.from_elements([_stage_load_sb(stage, sn)], fx.Int32)
                )
                for sn in range_constexpr(half_n)
            ]
            a_thunks = [
                lambda wm=wm: seed_a[wm].store(_stage_load_frag("a", stage, wm))
                for wm in range_constexpr(half_m)
            ]
            b_thunks = [
                lambda wn=wn: seed_b[wn].store(_stage_load_frag("b", stage, wn))
                for wn in range_constexpr(half_n)
            ]
            early, tail = a_thunks, b_thunks
            if const_expr(len(head) + len(early) - (n_slots - n_slots // 4) > n_slots - len(tail)):
                head = [
                    (lambda a=head[i], b=head[half_m + i]: (a(), b()))
                    for i in range_constexpr(half_m)
                ]
            return head + early, tail

        def _compute_stage(stage, future, fence_outstanding, has_next):
            """One K step, four 64x64 quadrants, at most three fragment groups live."""
            next_stage = (stage + 1) % UNROLL
            boundary = stage % kpair == kpair - 1  # last K step of its LDS slot
            sa_k = [seed_sa[sm].load()[0] for sm in range_constexpr(half_m)]
            sb_k = [seed_sb[sn].load()[0] for sn in range_constexpr(half_n)]

            rocdl.sched_barrier(0)

            refill = const_expr(boundary and future is not None)
            prepared = _prepare_tdm(stage // kpair, future) if const_expr(refill) else None

            def _quad(wm0, wn0, act, wt, produce, n_fast, ds_per, pre=None):
                assert all(pos < n_slots for pos in produce), "producers overflow the quadrant"
                if const_expr(pre is not None):
                    pre()
                last = max(produce) if produce else -1
                for pos in range_constexpr(n_slots):
                    i, j = (
                        (pos // len(wt), pos % len(wt))
                        if n_fast
                        else (pos % len(act), pos // len(act))
                    )
                    _mma_one(wm0 + i, wn0 + j, act[i], wt[j], sa_k, sb_k)
                    if const_expr(pos in produce):
                        produce[pos]()
                    if const_expr(pos == last):
                        for _ in range_constexpr(2 * len(produce)):
                            rocdl.sched_mfma(1)
                            rocdl.sched_dsrd(ds_per // 2)
                        rocdl.sched_barrier(0)

            def _second_half(kind):
                """Producers of the other a or b half, one per WMMA slot."""
                n = half_m if kind == "a" else half_n
                addr = _frag_base(kind, stage)
                frags, parts = [None] * n, [[] for _ in range_constexpr(n)]
                per = _ds_per_frag(kind)

                def _load(i, j):
                    parts[i].append(_frag_load(kind, addr, n + i, j))
                    if const_expr(j == per - 1):
                        frags[i] = _rmem(16, _join(parts[i], _piece(kind)))

                thunks = [
                    (lambda i=i: [_load(i, j) for j in range_constexpr(per)])
                    for i in range_constexpr(n)
                ]
                return dict(enumerate(thunks)), frags

            def _fence_only():
                rocdl.sched_barrier(0)

            def _signal():
                rocdl.sched_barrier(0)
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)
                if const_expr(boundary and has_next):
                    _fence_signal(fence_outstanding)
                rocdl.sched_barrier(0)

            def _wait_refill():
                if const_expr(boundary and has_next):
                    _fence_wait()
                    if const_expr(refill):
                        _issue(prepared)
                rocdl.sched_barrier(0)

            # Q2 waits for READY after a quarter of its WMMAs; the next K step's seeds fill Q2 and
            # Q3.
            slack = n_slots // 4
            early, tail = _seed_thunks(next_stage) if const_expr(has_next) else ([], [])
            n_q2 = n_slots - slack
            q2 = {slack - 1: _wait_refill}
            q2.update({slack + i: t for i, t in enumerate(early[:n_q2])})
            q3 = dict(enumerate(early[n_q2:]))
            tail_at = [n_slots - len(tail) + i for i in range_constexpr(len(tail))]
            assert not (set(tail_at) & set(q3)), "tail seeds collide with the Q3 early seeds"
            q3.update(zip(tail_at, tail))
            ds_seed = max(_ds_per_frag("a"), _ds_per_frag("b"))

            # Quadrant order (A0,B0) -> (A0,B1) -> (A1,B1) -> (A1,B0), producing b1 then a1, on
            # every wave. Upstream mirrors the order on odd waves; that second copy of the
            # steady-state code is evicted from the instruction cache by other kernels (5-7 us per
            # launch after one).
            produce_b, b1 = _second_half("b")
            _quad(0, 0, seed_a, seed_b, produce_b, False, _ds_per_frag("b"))
            produce_a, a1 = _second_half("a")
            _quad(0, half_n, seed_a, b1, produce_a, True, _ds_per_frag("a"), _fence_only)
            _quad(half_m, half_n, a1, b1, q2, True, ds_seed, _signal)
            _quad(half_m, 0, a1, seed_b, q3, True, ds_seed, _fence_only)

        last_j = SUPERS - 1
        # K stagger (HK's): with i32_stagger set, the workgroups of each cluster row visit slot
        # fills 1.. rotated by their own shift, spreading the loads of multi-wave grids over K.
        # Clusters keep one shift for their multicasts.
        rot_n = (last_j > 0).select(last_j, fx.Int32(1))
        key = fx.Int32(bid_x) // CLUSTER_M
        shift = fx.Int32(rocdl.readfirstlane(T.i32, key % 64 * i32_stagger % rot_n))

        def _fill(j):
            """Clamped, staggered slot fill; fills past the end reload the last K slice."""
            j = fx.Int32(j)
            j = (j < last_j).select(j, last_j)
            r = j - 1 + shift
            r = (r >= rot_n).select(r - rot_n, r)
            return fill0 + (j > 0).select(r + 1, fx.Int32(0))

        for i in range_constexpr(num_slots):
            _issue(_prepare_tdm(i, _fill(i)))
        _fence(num_slots - 1, use_cluster=False)
        for group in _seed_thunks(0):
            for thunk in group:
                thunk()

        n_full = (SUPERS + num_slots - 1) // num_slots - 1
        drain_s = SUPERS - n_full * num_slots  # 1..num_slots

        for rev in range(n_full):
            for g in range_constexpr(UNROLL):
                _compute_stage(
                    g, _fill(rev * num_slots + num_slots + g // kpair), num_slots - 2, True
                )
            if const_expr(use_cluster):
                if (rev % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 1):
                    cluster.cluster_barrier()

        rocdl.s_wait_dscnt(0)
        rocdl.sched_barrier(0)
        for g in range_constexpr(UNROLL):
            if g < drain_s * kpair:
                _compute_stage(g, None, num_slots - 2 - g // kpair, g < UNROLL - 1)
        accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
        if const_expr(EPI_ALPHA):
            accs = [acc * f32_alpha for acc in accs]
        bias8 = [None] * wmma_n_rep
        if const_expr(has_bias):
            # The bias of each lane's 8 columns; columns past N (clipped on store) load in bounds.
            bias_p = fx.recast_iter(_ELEMS[BIAS_KIND], arg_bias)
            for wn in range_constexpr(wmma_n_rep):
                col = blk_n + wnb + wn * 16 + kgrp * 8
                col = (col < i32_n - 8).select(col, i32_n - 8)
                b8 = fx.ptr_load(
                    fx.add_offset(bias_p, fx.Int64(col)), Vec.make_type(8, _ELEMS[BIAS_KIND])
                )
                bias8[wn] = b8.to(fx.Float32)

        def _frag_addr(wm, wn, row_elems, elem_bytes):
            row_rel = wmb + wm * 16 + lane16
            col_rel = wnb + wn * 16 + kgrp * 8
            return base_ptr + (row_rel * row_elems + col_rel) * elem_bytes

        _fence(0, use_cluster)
        n_valid = (n_left < tile_n).select(n_left, fx.Int32(tile_n))
        c_off = fx.Int64(split) * m64 * n64 + blk_m64 * n64 + blk_n64
        if const_expr(has_gelu):
            # GELU: stage the FP32 GELU input, then 8-column chunks of it (one column per thread)
            # go out as aux and, through GELU, as D.
            for wm in range_constexpr(wmma_m_rep):
                for wn in range_constexpr(wmma_n_rep):
                    v = accs[wm * wmma_n_rep + wn]
                    if const_expr(has_bias):
                        v = v + bias8[wn]
                    fx.ptr_store(v.bitcast(fx.Int8), _frag_addr(wm, wn, G_LDS_ROW, 4))
            gpu.barrier()
            chunks_row = tile_n // 8
            rows_step = block // chunks_row
            g_col = (tid % chunks_row) * 8
            m_valid = (m_left < tile_m).select(m_left, fx.Int32(tile_m))
            aux_p = fx.recast_iter(_ELEMS[AUX_KIND], arg_aux)
            out_p = fx.recast_iter(out_elem, arg_c)

            def _gelu_chunk(row):
                v = fx.ptr_load(
                    base_ptr + (row * G_LDS_ROW + g_col) * 4, Vec.make_type(32, fx.Int8)
                ).bitcast(fx.Float32)
                g = c_off + fx.Int64(row) * n64 + fx.Int64(g_col)
                fx.ptr_store(v.to(_ELEMS[AUX_KIND]), fx.add_offset(aux_p, g))
                d = Vec.from_elements([_gelu_tanh(v[i]) for i in range_constexpr(8)], fx.Float32)
                fx.ptr_store(d.to(out_elem), fx.add_offset(out_p, g))

            def _gelu_rows(n_pass):
                for p in range(n_pass):
                    _gelu_chunk(tid // chunks_row + fx.Int32(p) * rows_step)

            # M and N are multiples of 32: every thread has the same rows, all of a column or none.
            if g_col < n_valid:
                _gelu_rows(m_valid // rows_step)
        else:
            # The TDM copies clip rows past M and columns past N (the view's extents), as well as
            # the LDS pad.
            C_TILE = (tile_m, C_LDS_ROW)
            gtC = _gv(fx.recast_iter(out_elem, arg_c), c_off, (m_left, n_valid), (n64, 1))
            sC = _view(
                fx.recast_iter(out_elem, base_ptr),
                (C_TILE, 1),
                ((C_LDS_ROW, 1), tile_m * C_LDS_ROW),
            )

            def _tdm_c(op):
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    op, gtC, fx.make_layout(C_TILE, (C_LDS_ROW, 1)), C_TILE, num_warps=num_waves
                )
                blk = fx.zipped_divide(coord, C_TILE)[None, (0, None)]
                ts, tg = fx.rocdl.cdna5.tdm_partition(
                    atom, wave, fx.make_layout(num_waves, 1), sC, blk
                )
                return atom, ts[None, 0], tg[None, 0]

            if const_expr(EPI_BETA):
                # D's current tile comes into the staging tile, where each lane updates its values.
                atomL, tLs, tLg = _tdm_c(fx.rocdl.TensorLoad())
                _lds_flush()
                fx.copy(atomL, tLg, tLs)
                rocdl.s_wait_tensorcnt(0)
                gpu.barrier()
            for wm in range_constexpr(wmma_m_rep):
                for wn in range_constexpr(wmma_n_rep):
                    v = accs[wm * wmma_n_rep + wn]
                    addr = _frag_addr(wm, wn, C_LDS_ROW, out_bytes)
                    if const_expr(EPI_BETA):
                        old = fx.ptr_load(addr, Vec.make_type(8 * out_bytes, fx.Int8))
                        v = v + old.bitcast(out_elem).to(fx.Float32) * f32_beta
                    if const_expr(has_bias):
                        v = v + bias8[wn]
                    fx.ptr_store(v.to(out_elem).bitcast(fx.Int8), addr)
            gpu.barrier()
            atomC, tCs, tCg = _tdm_c(fx.rocdl.TensorStore())
            _lds_flush()
            fx.copy(atomC, tCs, tCg)
            rocdl.s_wait_tensorcnt(0)

    kernel(
        arg_c,
        arg_a,
        arg_b,
        arg_sa,
        arg_sb,
        arg_bias,
        arg_aux,
        i32_m,
        i32_n,
        i32_k,
        i32_splits,
        i32_stagger,
        f32_alpha,
        f32_beta,
        value_attrs={"rocdl.cluster_dims": f"{CLUSTER_M},{CLUSTER_N},1" if use_cluster else None},
    ).launch(
        grid=(grid_m, grid_n, i32_splits),
        block=(block, 1, 1),
        stream=stream,
        cluster=(CLUSTER_M, CLUSTER_N, 1) if use_cluster else None,
    )


# Expert scheduling mode sets SCHED_MODE at kernel entry: the hardware stops interlocking VALU/WMMA
# dependencies and the compiler resolves them with s_wait_alu waits (~1.5x faster here; HK uses it
# too).
_launch_mxfp8_gemm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": True,
    "amdgpu-kernarg-preload-count": 32,
}


@flyc.jit
def _launch_splitk_reduce(
    arg_d: fx.Pointer,
    arg_ws: fx.Pointer,
    i32_groups: fx.Int32,
    i32_mn: fx.Int32,
    f32_alpha: fx.Float32,
    f32_beta: fx.Float32,
    grid_x: fx.Int32,
    stream: fx.Stream,
    SPLITS_: Constexpr[int],
    OUT_KIND: Constexpr[int],
    EPI_ALPHA: Constexpr[bool],
    EPI_BETA: Constexpr[bool],
):
    """D = alpha * (sum of the SPLITS_ FP32 partial sums [SPLITS_][M * N] in ws) + beta * D, 8
    outputs per thread."""
    out_elem = _ELEMS[OUT_KIND]
    vec_f32 = Vec.make_type(REDUCE_VEC, fx.Float32)

    @flyc.kernel(
        name=(
            f"te_flydsl_mxfp8_gemm_gfx1250_splitk_reduce_s{SPLITS_}"
            f"_{('f32', 'bf16', 'f16')[OUT_KIND]}{'_alpha' if EPI_ALPHA else ''}"
            f"{'_beta' if EPI_BETA else ''}"
        ),
        known_block_size=[REDUCE_THREADS, 1, 1],
    )
    def kernel(
        arg_d: fx.Pointer,
        arg_ws: fx.Pointer,
        i32_groups: fx.Int32,
        i32_mn: fx.Int32,
        f32_alpha: fx.Float32,
        f32_beta: fx.Float32,
    ):
        group = fx.Int32(fx.block_idx.x) * REDUCE_THREADS + fx.Int32(fx.thread_idx.x)
        if group < i32_groups:
            ws = fx.recast_iter(fx.Float32, arg_ws)
            d = fx.recast_iter(out_elem, arg_d)
            off = fx.Int64(group) * REDUCE_VEC
            acc = fx.ptr_load(fx.add_offset(ws, off), vec_f32)
            for z in range_constexpr(1, SPLITS_):
                acc = acc + fx.ptr_load(fx.add_offset(ws, off + fx.Int64(i32_mn) * z), vec_f32)
            if const_expr(EPI_ALPHA):
                acc = acc * f32_alpha
            if const_expr(EPI_BETA):
                old = fx.ptr_load(fx.add_offset(d, off), Vec.make_type(REDUCE_VEC, out_elem))
                acc = acc + old.to(fx.Float32) * f32_beta
            fx.ptr_store(acc.to(out_elem), fx.add_offset(d, off))

    kernel(arg_d, arg_ws, i32_groups, i32_mn, f32_alpha, f32_beta).launch(
        grid=(grid_x, 1, 1), block=(REDUCE_THREADS, 1, 1), stream=stream
    )


@functools.lru_cache(maxsize=None)
def _asic_revision(device_index: int) -> int:
    """GPU ASIC revision from HIP (gfx1250: 0 on A0, more on B0), or -1 if unavailable."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = [line.split()[-1] for line in maps if "libamdhip64.so" in line]
        if not paths:
            return -1
        value = ctypes.c_int(-1)
        status = ctypes.CDLL(paths[0]).hipDeviceGetAttribute(
            ctypes.byref(value), _HIP_ATTRIBUTE_ASIC_REVISION, device_index
        )
        return value.value if status == 0 else -1
    except OSError:
        return -1


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=4096)
def plan_gemm(m: int, n: int, k: int, num_cus: int = 256, max_splits: int = SPLITS[-1]):
    """(tile rows, tile columns, K splits) with the least estimated time for D[m, n] over depth k.

    The estimate is rounds of workgroups over the CUs times a workgroup's time (per 256-K slot fill
    and fixed, by tile shape), plus, for split-K, the reduction and the host time of its launch.
    Smaller tiles reuse operands less but fill more CUs; split-K fills CUs on small outputs with
    long K. At most max_splits K splits.
    """
    fills = -(-k // SLOT_K)
    best = None
    for (tile_m, tile_n), (per_fill, fixed) in _TILE_COST.items():
        tiles = -(-m // tile_m) * -(-n // tile_n)
        for splits in SPLITS:
            if splits > min(fills, max_splits) or (splits > 1 and splits * m * n * 4 >= 2**31):
                break
            est = -(-tiles * splits // num_cus) * (-(-fills // splits) * per_fill + fixed)
            if splits > 1:
                est += _SPLIT_COST[0] + _SPLIT_COST[1] * splits * m * n + _SPLIT_LAUNCH_COST
            if best is None or est < best[0]:
                best = (est, tile_m, tile_n, splits)
    return best[1:]


def _stagger_step(workgroups: int, num_cus: int) -> int:
    """HipKittens' K stagger for a grid of `workgroups` on `num_cus` CUs: each cluster row starts its
    K loop this many slot fills further along than the one before (row index modulo 64). None for at
    most one workgroup per CU, 1 up to 4 and 2 beyond. On MI455X B0, 1 instead of none made the
    dense GEMM benchmark's MXFP8 GEMMs of 1 to 4 waves 0.9% faster; 4 beyond 4 waves was not faster
    than 2."""
    if workgroups > 4 * num_cus:
        return 2
    return 1 if workgroups > num_cus else 0


def _cluster_shape(device_index: int, grid_m: int, grid_n: int, cus: int = 0):
    """2-wide clusters along each grid dimension they divide. None on A0 (cluster kernels hung) or
    under a CU reservation that leaves fewer than half of the CUs: on B0, cluster launches on a
    stream limited to the first 48 of 256 CUs hung, while 64 to 255 CUs ran."""
    if _asic_revision(device_index) <= 0 or 0 < cus < (_num_cus(device_index) + 1) // 2:
        return 1, 1
    return (2 if grid_m % 2 == 0 else 1), (2 if grid_n % 2 == 0 else 1)


_COMPILED = {}


def _run(launcher, key, ptrs, rest):
    """Launch the kernel compiled for key with device addresses ptrs and the other arguments rest.

    The first call compiles it (flyc.compile also launches it) from FlyDSL pointer arguments; later
    calls pass the addresses as ints, which the compiled launcher accepts without the ~0.25 us
    per pointer argument object.
    """
    compiled = _COMPILED.get(key)
    if compiled is None:
        args = [flyc.from_c_void_p(fx.Int8, p, assumed_align=16) for p in ptrs]
        _COMPILED[key] = flyc.compile(launcher, *args, *rest)
    else:
        compiled(*ptrs, *rest)


class _LaunchPlan(NamedTuple):
    """A GEMM's launch parameters: the kernel's compile key, (m, n, k, splits, stagger), grid and
    compile-time arguments, and with split-K the reduction's (compile key, dimensions, grid,
    compile-time arguments)."""

    key: tuple
    dims: tuple
    grid: tuple
    consts: tuple
    splits: int
    reduce: Optional[tuple]


def _max_splits(m: int, n: int, ws_bytes: int, has_workspace: bool, epilogue: bool) -> int:
    """The most K splits plan_gemm() may pick: none with bias or GELU and, like HipKittens, as many
    partial sums as the workspace holds."""
    if epilogue:
        return 1
    if has_workspace:
        return max(1, min(SPLITS[-1], ws_bytes // (m * n * 4)))
    return SPLITS[-1]


def _plan_launch(
    device: int,
    m: int,
    n: int,
    k: int,
    a_mn_major: bool,
    b_mn_major: bool,
    out_kind: int,
    a_fmt: int,
    b_fmt: int,
    epi_alpha: bool,
    epi_beta: bool,
    bias_kind: int,
    aux_kind: int,
    cus: int,
    max_splits: int,
    tiles=None,
    splits=None,
) -> _LaunchPlan:
    """Plan a GEMM launch (tiles and K splits by plan_gemm() unless given, clusters, K stagger).
    `cus` is the CUs a reservation leaves, 0 for all of them."""
    num_cus = cus or _num_cus(device)
    if tiles is None or splits is None:
        planned = plan_gemm(m, n, k, num_cus, max_splits)
        tiles = tiles if tiles is not None else planned[:2]
        splits = splits if splits is not None else planned[2]
    tile_m, tile_n = tiles
    if tile_m not in TILES or tile_n not in TILES:
        raise ValueError(f"FlyDSL gfx1250 MXFP8 tiles must be 128 or 256, got {tile_m}x{tile_n}")
    if not 1 <= splits <= -(-k // SLOT_K) or (splits > 1 and splits * m * n * 4 >= 2**31):
        raise ValueError(
            f"FlyDSL gfx1250 MXFP8 splits must be in [1, ceil(K / {SLOT_K})] with a workspace below"
            " 2 GiB"
        )
    if splits > 1 and (bias_kind >= 0 or aux_kind >= 0):
        raise ValueError("FlyDSL gfx1250 MXFP8 bias and GELU run without split-K")
    grid_m, grid_n = -(-m // tile_m), -(-n // tile_n)
    cm, cn = _cluster_shape(device, grid_m, grid_n, cus)
    stagger = _stagger_step(grid_m * grid_n * splits, num_cus)
    gemm_out, gemm_epi, reduce = out_kind, (epi_alpha, epi_beta, bias_kind, aux_kind), None
    if splits > 1:
        # FP32 partial sums: the reduction applies alpha and beta.
        gemm_out, gemm_epi = OUT_KINDS[torch.float32], (False, False, -1, -1)
        groups = m * n // REDUCE_VEC
        red = (splits, out_kind, epi_alpha, epi_beta)
        reduce = (("reduce", device, *red), (groups, m * n), -(-groups // REDUCE_THREADS), red)
    consts = (a_mn_major, b_mn_major, gemm_out, cm, cn, tile_m, tile_n, a_fmt, b_fmt, *gemm_epi)
    return _LaunchPlan(
        (device, *consts), (m, n, k, splits, stagger), (grid_m, grid_n), consts, splits, reduce
    )


def _launch_planned(plan: _LaunchPlan, ptrs, alpha, beta, stream, ws_ptr):
    """Launch a planned GEMM on raw stream handle `stream`. ptrs: the addresses of D, a, b, a's and
    b's scales, the bias and the GELU input (D's for unused ones); ws_ptr: the FP32 partial sums of
    split-K."""
    key, dims, grid, consts, splits, reduce = plan
    d_ptr = ptrs[0]
    if splits > 1:
        ptrs = (ws_ptr, *ptrs[1:])
    _run(_launch_mxfp8_gemm, key, ptrs, (*dims, alpha, beta, *grid, stream, *consts))
    if reduce is not None:
        rkey, rdims, rgrid, rconsts = reduce
        _run(
            _launch_splitk_reduce,
            rkey,
            (d_ptr, ws_ptr),
            (*rdims, alpha, beta, rgrid, stream, *rconsts),
        )


def check_mxfp8_gfx1250_shape(m: int, n: int, k: int):
    """Raise FlyDSLUnsupportedError unless the kernel supports D[m, n] with reduction depth k."""
    if k % 32 or k == 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 needs K a positive multiple of 32, got K={k}"
        )
    if m % 32 or n % 32 or m == 0 or n == 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 needs M, N positive multiples of 32, got {m}, {n}"
        )


def mxfp8_matmul_gfx1250(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    a_mn_major: bool,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    b_mn_major: bool,
    D: torch.Tensor,
    stream=None,
    tiles=None,
    splits=None,
    *,
    a_e5m2: bool = False,
    b_e5m2: bool = False,
    alpha: float = 1.0,
    beta: float = 0.0,
    bias=None,
    gelu_input=None,
    workspace=None,
):
    """D[M, N] = gelu?(alpha * dequant(a) @ dequant(b)^T + beta * D + bias) on gfx1250.

    a is [M, K] (K-contiguous) or, if a_mn_major, [K, M]; likewise b with N. Each is E4M3, or E5M2
    with a_e5m2 / b_e5m2. Scales are contiguous uint8 tensors of any shape holding the
    GEMM-swizzled E8M0 bytes [K/128][M or N][4]. D is a contiguous [M, N] float32, bfloat16 or
    float16 tensor, also read if beta is nonzero. bias (N values) and gelu_input (M x N) are
    contiguous float32, bfloat16 or float16 tensors; gelu_input receives GELU's input and applies
    GELU (tanh approximation) to D, which needs beta == 0. workspace (uint8) holds split-K partial
    sums when large enough. stream is a torch.cuda.Stream; by default the current stream, or a
    stream limited to the CUs NVTE_EXT_MARGIN_SM leaves (cu_reservation). tiles (rows, columns) and
    splits (K splits) override plan_gemm(); bias and GELU run without split-K.
    """
    if a.ndim != 2 or b.ndim != 2 or D.ndim != 2:
        raise ValueError(
            f"FlyDSL MXFP8 expects rank-2 a, b, D; got {a.shape}, {b.shape}, {D.shape}"
        )
    (k, m) = a.shape if a_mn_major else a.shape[::-1]
    (kb, n) = b.shape if b_mn_major else b.shape[::-1]
    if kb != k or tuple(D.shape) != (m, n):
        raise ValueError(
            f"Incompatible MXFP8 operands a{tuple(a.shape)}, b{tuple(b.shape)}, D{tuple(D.shape)}"
        )
    if D.dtype not in OUT_KINDS:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 output must be FP32, BF16 or FP16, got {D.dtype}"
        )
    if not (a.is_contiguous() and b.is_contiguous() and D.is_contiguous()):
        raise FlyDSLUnsupportedError("FlyDSL gfx1250 MXFP8 requires contiguous a, b and D")
    check_mxfp8_gfx1250_shape(m, n, k)
    for name, s, rows in (("a", a_scale, m), ("b", b_scale, n)):
        if s.dtype != torch.uint8 or s.numel() < -(-k // 128) * rows * 4 or not s.is_contiguous():
            raise FlyDSLUnsupportedError(
                f"FlyDSL gfx1250 MXFP8 {name} scales do not cover [ceil(K/128)][{rows}][4]"
            )
    alpha, beta = float(alpha), float(beta)
    gelu = gelu_input is not None
    if gelu and beta != 0.0:
        raise FlyDSLUnsupportedError("FlyDSL gfx1250 MXFP8 GELU needs beta == 0")
    if bias is not None or gelu:
        for name, t, numel in (("bias", bias, n), ("gelu_input", gelu_input, m * n)):
            if t is not None and (
                t.dtype not in OUT_KINDS or t.numel() != numel or not t.is_contiguous()
            ):
                raise FlyDSLUnsupportedError(
                    f"FlyDSL gfx1250 MXFP8 {name} must be a contiguous FP32, BF16 or FP16 tensor"
                    f" of {numel} elements"
                )
    d_ptr, a_ptr, b_ptr = D.data_ptr(), a.data_ptr(), b.data_ptr()
    sa_ptr, sb_ptr = a_scale.data_ptr(), b_scale.data_ptr()
    bias_ptr = bias.data_ptr() if bias is not None else d_ptr  # unused without bias / GELU
    aux_ptr = gelu_input.data_ptr() if gelu else d_ptr
    if (d_ptr | a_ptr | b_ptr | sa_ptr | sb_ptr | bias_ptr | aux_ptr) % 16:
        raise FlyDSLUnsupportedError(
            "FlyDSL gfx1250 MXFP8 needs 16-byte aligned operands, scales, bias and outputs"
        )

    device = a.device.index
    if device is None:
        device = torch.cuda.current_device()
    # A CU reservation (NVTE_EXT_MARGIN_SM) leaves the GEMM `cus` CUs, 0 meaning all of them.
    cus = reserved_cus(device) if stream is None else 0
    # The raw handle: torch.cuda.current_stream() builds a Stream object per call (~1 us).
    raw_stream = (
        torch._C._cuda_getCurrentRawStream(device) if stream is None else stream.cuda_stream
    )
    ws_bytes = workspace.numel() * workspace.element_size() if workspace is not None else 0
    plan = _plan_launch(
        device,
        m,
        n,
        k,
        bool(a_mn_major),
        bool(b_mn_major),
        OUT_KINDS[D.dtype],
        int(bool(a_e5m2)),
        int(bool(b_e5m2)),
        alpha != 1.0,
        beta != 0.0,
        OUT_KINDS[bias.dtype] if bias is not None else -1,
        OUT_KINDS[gelu_input.dtype] if gelu else -1,
        cus,
        _max_splits(m, n, ws_bytes, workspace is not None, bias is not None or gelu),
        tuple(tiles) if tiles is not None else None,
        splits,
    )
    ws_ptr = d_ptr
    if plan.splits > 1:
        if ws_bytes >= plan.splits * m * n * 4 and workspace.data_ptr() % 16 == 0:
            ws_ptr = workspace.data_ptr()
        else:
            # On the launch stream, so the caching allocator does not reuse it while the kernels
            # run.
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                ws = torch.empty((plan.splits, m, n), dtype=torch.float32, device=D.device)
            ws_ptr = ws.data_ptr()
    with reserved_stream(device, cus) if cus else contextlib.nullcontext() as service:
        _launch_planned(
            plan,
            (d_ptr, a_ptr, b_ptr, sa_ptr, sb_ptr, bias_ptr, aux_ptr),
            alpha,
            beta,
            service.cuda_stream if cus else raw_stream,
            ws_ptr,
        )
    return D


__all__ = ["check_mxfp8_gfx1250_shape", "mxfp8_matmul_gfx1250", "plan_gemm"]
