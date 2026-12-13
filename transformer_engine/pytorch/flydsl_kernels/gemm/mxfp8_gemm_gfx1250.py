# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted by AMD from the FlyDSL project's gfx1250 A8W8 GEMM
# (kernels/gemm/gemm_a8w8_256x256_gfx1250.py).

"""FlyDSL MXFP8 TN/NN/NT GEMM for gfx1250.

D[M, N] = dequant(a) @ dequant(b)^T for the kernel operands a (TE's B) and b (TE's A), read in TE's
MXFP8 storage: rowwise data is K-contiguous ([MN, K]), columnwise data keeps the logical shape and
is MN-contiguous ([K, MN]); either orientation's scales are the gfx1250 GEMM-swizzled E8M0 layout
[K/128][MN][4 B].

plan_gemm() picks output tiles of 256 or 128 rows by 256 or 128 columns and splits K up to 8 ways
from a fitted cost model: smaller tiles and split-K fill the GPU on small outputs. Split-K writes
FP32 partial sums to a workspace that a second kernel reduces into D, and large grids stagger the
start of each cluster row's K loop. A workgroup has 4 waves (2x2) and LDS slots of 256 K (two 128-K
WMMA steps), as many as fit up to 2 for 256x256 tiles, 3 for mixed ones and 4 for 128x128. Each wave
owns one TDM descriptor (a, b, a scales or b scales) and refills the slot it consumed behind a split
barrier. K-contiguous tiles arrive as 256-byte rows padded to 272 bytes. MN-contiguous tiles arrive
as 256 K rows of the tile width along MN (padded by 16 B) whose K rows, in each group of 32, a 5-D
descriptor stores in the order 0-7, 16-23, 8-15, 24-31, so eight conflict-free ds_load_tr8_b64 build
a WMMA fragment. The WMMA is v_wmma_scale_f32_16x16x128_f8f6f4 with b as its first operand, so each
lane holds 8 consecutive output columns. On B0, 2-wide workgroup clusters share a and b tiles
through TDM multicast. The output is staged in LDS and written by TDM stores; M and N tails are
zero-filled on load and clipped on store.
"""

import contextlib
import ctypes
import functools
import itertools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import Constexpr, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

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


OUT_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
CLUSTER_SYNC_REVS = 8
SPLITS = (1, 2, 3, 4, 6, 8)  # K splits the planner considers
# HipKittens' K stagger, on grids of more than STAGGER_MIN_WAVES workgroups per CU: each cluster row
# starts its K loop STAGGER_STEP slot fills further along (row index modulo 64).
STAGGER_STEP = 2
STAGGER_MIN_WAVES = 4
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


@flyc.jit
def _launch_mxfp8_gemm(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_sa: fx.Pointer,
    arg_sb: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    i32_k: fx.Int32,
    i32_splits: fx.Int32,
    i32_stagger: fx.Int32,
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
    out_elem = (fx.Float32, fx.BFloat16, fx.Float16)[OUT_KIND]
    out_bytes = 4 if OUT_KIND == 0 else 2
    C_LDS_ROW = tile_n + 8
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
    ARENA = max(PLANAR_END, tile_m * C_LDS_ROW * out_bytes)
    kernel_name = (
        f"te_flydsl_mxfp8_gemm_gfx1250_{'N' if B_MN else 'T'}{'T' if A_MN else 'N'}"
        f"_{('f32', 'bf16', 'f16')[OUT_KIND]}"
        f"_t{tile_m}x{tile_n}_cm{CLUSTER_M}_cn{CLUSTER_N}"
    )

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_splits: fx.Int32,
        i32_stagger: fx.Int32,
    ):
        m64, n64, k64 = fx.Int64(i32_m), fx.Int64(i32_n), fx.Int64(i32_k)

        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, bid_z = fx.block_idx
        # Split-K: workgroup z reduces LDS slot fills [fill0, fill0 + SUPERS) of K into partial sum
        # z of D.
        fills = i32_k // SLOT_K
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
            B padded after each row of tile bytes.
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
            return g0, g1, g2, g3

        a_base8, b_base8 = fx.recast_iter(fx.Int8, arg_a), fx.recast_iter(fx.Int8, arg_b)

        def _wave_desc(w):
            """Wave w's descriptor (a, b, a scales, b scales), per-slot LDS and global strides."""
            if const_expr(w == 0):
                if const_expr(A_MN):
                    d = _desc_mn(a_base8, blk_m64, m_left, i32_m, PLANAR_A_BASE, a_mask, tile_m)
                    return (*d, fx.Int32(STAGE_A), i32_m * SLOT_K)
                g = _gv(a_base8, blk_m64 * k64, (tile_m, SLOT_K), (SLOT_K, 1))
                d = _desc_2d(
                    g, PLANAR_A_BASE, (tile_m, SLOT_K), i32_k, a_mask, LDS_PAD, outer_left=m_left
                )
                return (*d, fx.Int32(STAGE_A), fx.Int32(SLOT_K))
            if const_expr(w == 1):
                if const_expr(B_MN):
                    d = _desc_mn(b_base8, blk_n64, n_left, i32_n, PLANAR_B_BASE, b_mask, tile_n)
                    return (*d, fx.Int32(STAGE_B), i32_n * SLOT_K)
                g = _gv(b_base8, blk_n64 * k64, (tile_n, SLOT_K), (SLOT_K, 1))
                d = _desc_2d(
                    g, PLANAR_B_BASE, (tile_n, SLOT_K), i32_k, b_mask, LDS_PAD, outer_left=n_left
                )
                return (*d, fx.Int32(STAGE_B), fx.Int32(SLOT_K))
            # Scales: kpair rows of [rows][4 B] each, MN * 4 bytes apart in TE's layout.
            blk64, sc, base, rows_total, left, mask, tile, stage = (
                (blk_m64, arg_sa, PLANAR_SA_BASE, i32_m, m_left, a_mask, tile_m, STAGE_SA)
                if w == 2
                else (blk_n64, arg_sb, PLANAR_SB_BASE, i32_n, n_left, b_mask, tile_n, STAGE_SB)
            )
            shape = (kpair, tile * 4)
            g = _gv(sc, blk64 * 4, shape, (shape[1], 1))
            d = _desc_2d(g, base, shape, rows_total * 4, mask, 0, inner_left=left * 4)
            return (*d, fx.Int32(stage), rows_total * (4 * kpair))

        d0, d1, d2, d3, d_lds, d_step = zero4, zero8, zero4, zero4, fx.Int32(0), fx.Int32(0)
        if wave == 0:
            d0, d1, d2, d3, d_lds, d_step = _wave_desc(0)
        elif wave == 1:
            d0, d1, d2, d3, d_lds, d_step = _wave_desc(1)
        elif wave == 2:
            d0, d1, d2, d3, d_lds, d_step = _wave_desc(2)
        else:
            d0, d1, d2, d3, d_lds, d_step = _wave_desc(3)
        tdm_desc = tdm_ops.TDMDescriptor2D(as_ir_value(d0), as_ir_value(d1))
        tdm_base_lds, tdm_base_lo, tdm_base_hi = d0[1], d0[2], d0[3]

        def _prepare_tdm(slot, j):
            """This wave's descriptor for LDS slot `slot` and slot fill `j` (K offset j * 256)."""
            desc = tdm_ops.update_tensor_descriptor_2d_lds_addr(
                tdm_desc, tdm_base_lds + d_lds * slot
            )
            return tdm_ops.update_tensor_descriptor_2d_addr64(
                desc, tdm_base_lo, tdm_base_hi, j * d_step
            )

        def _issue(desc):
            _lds_flush()
            rocdl.tensor_load_to_lds(
                as_ir_value(desc.dgroup0),
                as_ir_value(desc.dgroup1),
                as_ir_value(d2),
                as_ir_value(d3),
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
                        fx.Float8E4M3FN,
                        fx.Float8E4M3FN,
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
        # fills 1.. rotated by their own shift, spreading the loads of large grids over K. Clusters
        # keep one shift for their multicasts.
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

        _fence(0, use_cluster)
        for wm in range_constexpr(wmma_m_rep):
            row_rel = wmb + wm * 16 + lane16
            for wn in range_constexpr(wmma_n_rep):
                col_rel = wnb + wn * 16 + kgrp * 8
                h = accs[wm * wmma_n_rep + wn].to(out_elem)
                fx.ptr_store(
                    h.bitcast(fx.Int8), base_ptr + (row_rel * C_LDS_ROW + col_rel) * out_bytes
                )
        gpu.barrier()
        # The TDM store clips rows past M and columns past N (the view's extents), as well as the
        # LDS pad.
        n_valid = (n_left < tile_n).select(n_left, fx.Int32(tile_n))
        C_TILE = (tile_m, C_LDS_ROW)
        c_off = fx.Int64(split) * m64 * n64 + blk_m64 * n64 + blk_n64
        gtC = _gv(fx.recast_iter(out_elem, arg_c), c_off, (m_left, n_valid), (n64, 1))
        atomC, coordC = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(),
            gtC,
            fx.make_layout(C_TILE, (C_LDS_ROW, 1)),
            C_TILE,
            num_warps=num_waves,
        )
        blkC = fx.zipped_divide(coordC, C_TILE)[None, (0, None)]
        sC = _view(
            fx.recast_iter(out_elem, base_ptr), (C_TILE, 1), ((C_LDS_ROW, 1), tile_m * C_LDS_ROW)
        )
        tCs, tCg = fx.rocdl.cdna5.tdm_partition(atomC, wave, fx.make_layout(num_waves, 1), sC, blkC)
        _lds_flush()
        fx.copy(atomC, tCs[None, 0], tCg[None, 0])
        rocdl.s_wait_tensorcnt(0)

    kernel(
        arg_c,
        arg_a,
        arg_b,
        arg_sa,
        arg_sb,
        i32_m,
        i32_n,
        i32_k,
        i32_splits,
        i32_stagger,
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
    grid_x: fx.Int32,
    stream: fx.Stream,
    SPLITS_: Constexpr[int],
    OUT_KIND: Constexpr[int],
):
    """D = sum of the SPLITS_ FP32 partial sums [SPLITS_][M * N] in ws, 8 outputs per thread."""
    out_elem = (fx.Float32, fx.BFloat16, fx.Float16)[OUT_KIND]
    vec_f32 = Vec.make_type(REDUCE_VEC, fx.Float32)

    @flyc.kernel(
        name=(
            f"te_flydsl_mxfp8_gemm_gfx1250_splitk_reduce_s{SPLITS_}"
            f"_{('f32', 'bf16', 'f16')[OUT_KIND]}"
        ),
        known_block_size=[REDUCE_THREADS, 1, 1],
    )
    def kernel(arg_d: fx.Pointer, arg_ws: fx.Pointer, i32_groups: fx.Int32, i32_mn: fx.Int32):
        group = fx.Int32(fx.block_idx.x) * REDUCE_THREADS + fx.Int32(fx.thread_idx.x)
        if group < i32_groups:
            ws = fx.recast_iter(fx.Float32, arg_ws)
            off = fx.Int64(group) * REDUCE_VEC
            acc = fx.ptr_load(fx.add_offset(ws, off), vec_f32)
            for z in range_constexpr(1, SPLITS_):
                acc = acc + fx.ptr_load(fx.add_offset(ws, off + fx.Int64(i32_mn) * z), vec_f32)
            fx.ptr_store(acc.to(out_elem), fx.add_offset(fx.recast_iter(out_elem, arg_d), off))

    kernel(arg_d, arg_ws, i32_groups, i32_mn).launch(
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
def plan_gemm(m: int, n: int, k: int, num_cus: int = 256):
    """(tile rows, tile columns, K splits) with the least estimated time for D[m, n] over depth k.

    The estimate is rounds of workgroups over the CUs times a workgroup's time (per 256-K slot fill
    and fixed, by tile shape), plus the split-K reduction. Smaller tiles reuse operands less but
    fill more CUs; split-K fills CUs on small outputs with long K.
    """
    fills = k // SLOT_K
    best = None
    for (tile_m, tile_n), (per_fill, fixed) in _TILE_COST.items():
        tiles = -(-m // tile_m) * -(-n // tile_n)
        for splits in SPLITS:
            if splits > fills or (splits > 1 and splits * m * n * 4 >= 2**31):
                break
            est = -(-tiles * splits // num_cus) * (-(-fills // splits) * per_fill + fixed)
            if splits > 1:
                est += _SPLIT_COST[0] + _SPLIT_COST[1] * splits * m * n
            if best is None or est < best[0]:
                best = (est, tile_m, tile_n, splits)
    return best[1:]


def _cluster_shape(device_index: int, grid_m: int, grid_n: int):
    """2-wide clusters along each grid dimension they divide; none on A0 (cluster kernels hung)."""
    if _asic_revision(device_index) <= 0:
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


def check_mxfp8_gfx1250_shape(m: int, n: int, k: int):
    """Raise FlyDSLUnsupportedError unless the kernel supports D[m, n] with reduction depth k."""
    if k % SLOT_K or k == 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL gfx1250 MXFP8 needs K a positive multiple of {SLOT_K}, got K={k}"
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
):
    """D[M, N] = dequant(a) @ dequant(b)^T on gfx1250.

    a is [M, K] (K-contiguous) or, if a_mn_major, [K, M]; likewise b with N. Both E4M3; scales are
    contiguous uint8 tensors of any shape holding the GEMM-swizzled E8M0 bytes [K/128][M or N][4];
    D is a contiguous [M, N] float32, bfloat16 or float16 tensor. stream is a torch.cuda.Stream
    (default: the current stream). tiles (rows, columns) and splits (K splits: FP32 partial sums in
    a workspace, then reduced into D) override the choice of plan_gemm().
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
        if s.dtype != torch.uint8 or s.numel() < (k // 128) * rows * 4 or not s.is_contiguous():
            raise FlyDSLUnsupportedError(
                f"FlyDSL gfx1250 MXFP8 {name} scales do not cover [K/128][{rows}][4]"
            )
    if max(a.numel(), b.numel(), D.numel() * D.element_size()) >= 2**31:
        raise FlyDSLUnsupportedError("FlyDSL gfx1250 MXFP8 needs operands and output below 2 GiB")
    d_ptr, a_ptr, b_ptr, sa_ptr, sb_ptr = (t.data_ptr() for t in (D, a, b, a_scale, b_scale))
    if (d_ptr | a_ptr | b_ptr | sa_ptr | sb_ptr) % 16:
        raise FlyDSLUnsupportedError(
            "FlyDSL gfx1250 MXFP8 needs 16-byte aligned operands, scales and output"
        )

    device = a.device.index if a.device.index is not None else torch.cuda.current_device()
    # The raw handle: torch.cuda.current_stream() builds a Stream object per call (~1 us).
    raw_stream = (
        torch._C._cuda_getCurrentRawStream(device) if stream is None else stream.cuda_stream
    )
    plan = plan_gemm(m, n, k, _num_cus(device)) if tiles is None or splits is None else None
    tile_m, tile_n = tiles if tiles is not None else plan[:2]
    splits = splits if splits is not None else plan[2]
    if tile_m not in TILES or tile_n not in TILES:
        raise ValueError(f"FlyDSL gfx1250 MXFP8 tiles must be 128 or 256, got {tile_m}x{tile_n}")
    if not 1 <= splits <= k // SLOT_K or (splits > 1 and splits * m * n * 4 >= 2**31):
        raise ValueError(
            f"FlyDSL gfx1250 MXFP8 splits must be in [1, K / {SLOT_K}] with a workspace below 2 GiB"
        )
    grid_m, grid_n = -(-m // tile_m), -(-n // tile_n)
    cm, cn = _cluster_shape(device, grid_m, grid_n)
    big_grid = grid_m * grid_n * splits > STAGGER_MIN_WAVES * _num_cus(device)
    stagger = STAGGER_STEP if big_grid else 0
    out_ptr, out_kind = d_ptr, OUT_KINDS[D.dtype]
    if splits > 1:
        # On the launch stream, so the caching allocator does not reuse it while the kernels run.
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            ws = torch.empty((splits, m, n), dtype=torch.float32, device=D.device)
        out_ptr, out_kind = ws.data_ptr(), OUT_KINDS[torch.float32]
    consts = (bool(a_mn_major), bool(b_mn_major), out_kind, cm, cn, tile_m, tile_n)
    _run(
        _launch_mxfp8_gemm,
        (device, *consts),
        (out_ptr, a_ptr, b_ptr, sa_ptr, sb_ptr),
        (m, n, k, splits, stagger, grid_m, grid_n, raw_stream, *consts),
    )
    if splits > 1:
        groups = m * n // REDUCE_VEC
        grid = -(-groups // REDUCE_THREADS)
        _run(
            _launch_splitk_reduce,
            ("reduce", device, splits, OUT_KINDS[D.dtype]),
            (d_ptr, out_ptr),
            (groups, m * n, grid, raw_stream, splits, OUT_KINDS[D.dtype]),
        )
    return D


__all__ = ["check_mxfp8_gfx1250_shape", "mxfp8_matmul_gfx1250", "plan_gemm"]
