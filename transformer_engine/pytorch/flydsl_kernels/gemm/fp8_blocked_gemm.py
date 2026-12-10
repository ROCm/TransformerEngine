# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information

"""FlyDSL FP8 block-scaled TN GEMM for gfx1250.

D[M, N] = dequant(a)[M, K] @ dequant(b)[N, K]^T with K-contiguous FP8 (E4M3/E5M2, any mix) operands
and TE's FP32 block scales: a is 1x128-scaled, b is 1x128- (1Dx1D) or 128x128-scaled (1Dx2D).
TE's blockwise columnwise storage is a materialized transpose, so this one kernel serves TN/NN/NT.

Power-of-two scales (TE's default) are folded into V_WMMA_SCALE_F32_16X16X128_F8F6F4 as E8M0: the
exponent byte of the FP32 scale, replicated over the four 32-wide WMMA scale blocks of one 128-wide
TE block. With NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 the scales are arbitrary FP32, so each K tile is
a plain V_WMMA_F32_16X16X128_{FP8,BF8}_{FP8,BF8} into a temporary that is scaled by sA * sB and
added to the accumulator (split accumulator). gfx1250-strict (A0) lacks the plain FP8 WMMAs and
uses the scaled one with unit scales instead.

One K tile is BLOCK_K = 128 = one WMMA K step = one TE scale block. Tiles and their scales are
staged with TDM into an NUM_STAGES-deep LDS ring; C is written back through LDS by TDM.
"""

import functools
import os

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.runtime.device import get_rocm_arch

from .exceptions import FlyDSLUnsupportedError

FP8_BLOCK_SIZE = 128
BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 128
NUM_WAVES = 8
WAVE_32 = 32
NUM_THREADS = NUM_WAVES * WAVE_32
DEFAULT_NUM_STAGES = 4
# Default (cluster=None): 2 x 2 WG clusters multicast the A/B loads when K <= MCAST_MAX_K, else no
# cluster. Measured on gfx1250 over the benchmark_gemm shapes (fwd/dgrad/wgrad, M 1024-8192): 2 x 2
# is a geomean x1.020 (worst x0.974) for K <= 8192, but x0.988 with 18 of 32 GEMMs slower above.
DEFAULT_CLUSTER = (2, 2)
MCAST_MAX_K = 8192
DEFAULT_CLUSTER_SYNC = 0  # K tiles between in-loop cluster barriers; 0 = none
A_REPS, B_REPS = 8, 4  # 16x16 WMMA tiles per wave along M and N (wave tile 128 x 64)
A_FRAG_ROWS, B_FRAG_ROWS = 32, 64  # tile rows between a wave's consecutive A / B fragments
ROW_GROUP = 2  # A fragment rows per scheduling group: a K tile is A_REPS // ROW_GROUP groups
SCHED_TAIL_MMAS = 4  # WMMAs of each group left after its interleaved LDS reads
DSRD_GROUP_MMAS = 4  # WMMAs between LDS-read groups
# A/B LDS rows: 32 words (128 FP8) padded to 36 by the TDM, so ds_load_b128 reads avoid bank conflicts
ROW_WORDS = BLOCK_K // 4
LDS_ROW_WORDS = ROW_WORDS + 4
# one LDS page holds one K tile: [A tile | B tile | A scales | B scales], all in words
PAGE_A_OFF = 0
PAGE_B_OFF = BLOCK_M * LDS_ROW_WORDS
PAGE_SA_OFF = PAGE_B_OFF + BLOCK_N * LDS_ROW_WORDS
PAGE_SB_OFF = PAGE_SA_OFF + BLOCK_M
PAGE_WORDS = PAGE_SB_OFF + BLOCK_N
OUT_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
FP8_FMTS = {torch.float8_e4m3fn: 0, torch.float8_e5m2: 1}
FP32_SCALES_ENV = "NVTE_FP8_BLOCK_SCALING_FP32_SCALES"
MAX_CLUSTER_WGS = 16  # gfx1250 multicast workgroup_mask is 16 bits


def mcast_masks(local_x, local_y, cluster_m, cluster_n):
    """TDM multicast workgroup_masks (a_mask, b_mask) of this WG in a cluster_m x cluster_n cluster.

    The flat WG index in a cluster is local_x + local_y * cluster_m (x inner). A tiles are shared by
    the WGs of one cluster row (same local_x), B tiles by those of one cluster column (same
    local_y). Same as upstream FlyDSL's kernels/common/gfx1250_cluster.compute_mcast_masks.
    A multicast load only merges the requests of the masked WGs that issue it: every WG still
    issues its own load and only its own LDS is written, so LDS reuse needs no cluster sync.
    """
    a_mask = fx.Int32(sum(1 << (ly * cluster_m) for ly in range(cluster_n))) << fx.Int32(local_x)
    b_mask = fx.Int32((1 << cluster_m) - 1) << (fx.Int32(local_y) * cluster_m)
    return a_mask.ir_value(), b_mask.ir_value()


@flyc.kernel
def gemm_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    A_s: fx.Tensor,
    B_s: fx.Tensor,
    C: fx.Tensor,
    Bias: fx.Tensor,
    M: fx.Int32,
    N: fx.Int32,
    K: fx.Int32,
    As_ld: fx.Int32,
    Bs_ld: fx.Int32,
    alpha: fx.Float32,
    beta: fx.Float32,
    SCALED: fx.Constexpr[int],
    B_2D: fx.Constexpr[int],
    FMT_A: fx.Constexpr[int],
    FMT_B: fx.Constexpr[int],
    OUT_KIND: fx.Constexpr[int],
    NUM_STAGES: fx.Constexpr[int],
    TAIL: fx.Constexpr[int],
    CLUSTER_M: fx.Constexpr[int],
    CLUSTER_N: fx.Constexpr[int],
    CLUSTER_SYNC: fx.Constexpr[int],
    ACC: fx.Constexpr[int],
    SCALE: fx.Constexpr[int],
    BIAS: fx.Constexpr[int],
    STRICT: fx.Constexpr[int],
):
    # CLUSTER_M x CLUSTER_N WG clusters multicast the A/B tile and scale loads; 1 x 1 is the plain
    # kernel. CLUSTER_SYNC > 0 adds a cluster barrier every CLUSTER_SYNC K tiles to keep the
    # cluster's WGs in step so their loads merge (not needed for correctness); 0 never syncs.
    USE_CLUSTER = CLUSTER_M * CLUSTER_N > 1

    def as_words(t, rows, words_per_row):
        src = fx.get_iter(t)
        ptr = fx.recast_iter(fx.PointerType.get(fx.Int32.ir_type, src.memspace, 4), src)
        return fx.make_view(ptr, fx.make_layout((rows, words_per_row), (words_per_row, 1)))

    def word_ptr(t):
        src = fx.get_iter(t)
        return fx.recast_iter(fx.PointerType.get(fx.Int32.ir_type, src.memspace, 4), src)

    out_fx = (fx.Float32, fx.BFloat16, fx.Float16)[OUT_KIND]
    fp8_fx = (fx.Float8E4M3FN, fx.Float8E5M2)

    tid = fx.thread_idx.x
    if const_expr(USE_CLUSTER):
        # 2D grid: cluster dims (CLUSTER_M, CLUSTER_N) tile (block_idx.x, block_idx.y)
        bid_m = fx.block_idx.x
        bid_n = fx.block_idx.y
    else:
        bid = fx.block_idx.x
        blocks_n = N // BLOCK_N
        bid_m = bid // blocks_n
        bid_n = bid % blocks_n

    # wave-uniform, so TDM descriptors derived from it stay in SGPRs
    lane = tid % 32
    wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
    lane_mod16, khalf = lane % 16, lane // 16
    wm, wn = wave % 2, wave // 2

    k_words = K // 4
    K_iters = K // BLOCK_K
    # global offsets in 64 bits: rows * k_words and rows * N exceed 2^31 for large shapes
    k_words64, N64 = fx.Int64(k_words), fx.Int64(N)
    A_words = as_words(A, M, k_words)
    B_words = as_words(B, N, k_words)

    # LDS: NUM_STAGES pages, tile t in page t % NUM_STAGES; C is staged from offset 0 after the loop
    smem = fx.SharedAllocator(static=False)
    lds = smem.allocate(fx.Array[fx.Int32, NUM_STAGES * PAGE_WORDS]).peek()
    lds_ptr = lds.ptr
    lds_C_ptr = fx.recast_iter(out_fx, smem.base_ptr)

    # Per-lane LDS word offsets within a page. A operand fragment i (rows wm*16 + 32i + lane_mod16)
    # and B fragment j (rows wn*16 + 64j + lane_mod16): this lane holds the 16 B chunks
    # khalf, khalf + 2, khalf + 4, khalf + 6 of the row. That is the scaled-WMMA 8-bit layout; the
    # plain WMMA's layout differs only by a K permutation applied identically to A and B, which
    # leaves the dot product unchanged.
    a_lane = PAGE_A_OFF + (wm * 16 + lane_mod16) * LDS_ROW_WORDS + 4 * khalf
    b_lane = PAGE_B_OFF + (wn * 16 + lane_mod16) * LDS_ROW_WORDS + 4 * khalf
    if const_expr(SCALED):
        # E8M0 scale VGPR, SCL_OPSEL = 0: lane r < 16 scales row/column r of the fragment
        sa_lane = PAGE_SA_OFF + wm * 16 + lane_mod16
    else:
        # split accumulator: this lane's 8 C rows are wm*16 + 32i + 8*khalf + (0..7)
        sa_lane = PAGE_SA_OFF + wm * 16 + 8 * khalf
    sb_lane = PAGE_SB_OFF if B_2D else PAGE_SB_OFF + wn * 16 + lane_mod16

    # ---- TDM: one op per K tile and operand, each issued by its own wave (waves 0-3) ----
    tile_box = fx.make_layout((BLOCK_M, ROW_WORDS), (ROW_WORDS, 1))
    lds_tile_box = fx.make_layout((BLOCK_M, ROW_WORDS), (LDS_ROW_WORDS, 1))
    pad = dict(pad_interval=ROW_WORDS, pad_amount=LDS_ROW_WORDS - ROW_WORDS)
    gA0 = fx.add_offset(fx.get_iter(A_words), fx.Int64(bid_m * BLOCK_M) * k_words64)
    gB0 = fx.add_offset(fx.get_iter(B_words), fx.Int64(bid_n * BLOCK_N) * k_words64)
    tdm_A = fx.rocdl.make_tdm_atom(
        fx.make_view(gA0, tile_box), [None, None], strides=[k_words64, None], num_warps=1, **pad
    )
    tdm_B = fx.rocdl.make_tdm_atom(
        fx.make_view(gB0, tile_box), [None, None], strides=[k_words64, None], num_warps=1, **pad
    )
    # A scales [K/128][M] (row stride As_ld): tile t is the 256 contiguous words at row t
    s_box = fx.make_layout((1, BLOCK_M), (BLOCK_M, 1))
    gSA0 = fx.add_offset(word_ptr(A_s), bid_m * BLOCK_M)
    tdm_SA = fx.rocdl.make_tdm_atom(
        fx.make_view(gSA0, s_box), [None, None], strides=[fx.Int64(As_ld), None], num_warps=1
    )
    if const_expr(B_2D):
        # B scales [ceil(N/128)][K/128] (row stride Bs_ld): tile t is column t of rows 2*bid_n, +1
        sb_box = fx.make_layout((2, 1), (1, 1))
        gSB0 = fx.add_offset(word_ptr(B_s), bid_n * 2 * Bs_ld)
    else:
        sb_box = s_box
        gSB0 = fx.add_offset(word_ptr(B_s), bid_n * BLOCK_N)
    tdm_SB = fx.rocdl.make_tdm_atom(
        fx.make_view(gSB0, sb_box), [None, None], strides=[fx.Int64(Bs_ld), None], num_warps=1
    )

    if const_expr(USE_CLUSTER):
        local_x, local_y = cluster.compute_cluster_position()
        a_mask, b_mask = mcast_masks(local_x, local_y, CLUSTER_M, CLUSTER_N)
        tdm_A = fx.atom_set_value(tdm_A, "workgroup_mask", a_mask)
        tdm_SA = fx.atom_set_value(tdm_SA, "workgroup_mask", a_mask)
        tdm_B = fx.atom_set_value(tdm_B, "workgroup_mask", b_mask)
        tdm_SB = fx.atom_set_value(tdm_SB, "workgroup_mask", b_mask)

    def page_words(t):
        return (t % NUM_STAGES) * PAGE_WORDS

    def issue_tile(t):
        """Stage K tile t (runtime index) into its page. Waves 0-3 each issue one TDM op."""
        pw = page_words(t)
        if wave < 2:
            if wave == 0:
                fx.copy(
                    tdm_A,
                    fx.make_view(fx.add_offset(gA0, t * ROW_WORDS), tile_box),
                    fx.make_view(fx.add_offset(lds_ptr, pw + PAGE_A_OFF), lds_tile_box),
                )
            else:
                fx.copy(
                    tdm_B,
                    fx.make_view(fx.add_offset(gB0, t * ROW_WORDS), tile_box),
                    fx.make_view(fx.add_offset(lds_ptr, pw + PAGE_B_OFF), lds_tile_box),
                )
        else:
            if wave == 2:
                fx.copy(
                    tdm_SA,
                    fx.make_view(fx.add_offset(gSA0, t * As_ld), s_box),
                    fx.make_view(fx.add_offset(lds_ptr, pw + PAGE_SA_OFF), s_box),
                )
            else:
                if wave == 3:
                    sb_step = t if B_2D else t * Bs_ld
                    fx.copy(
                        tdm_SB,
                        fx.make_view(fx.add_offset(gSB0, sb_step), sb_box),
                        fx.make_view(fx.add_offset(lds_ptr, pw + PAGE_SB_OFF), sb_box),
                    )

    # ---- WMMA ----
    if const_expr(SCALED or STRICT):
        mma_atom = fx.make_mma_atom(fx.rocdl.WMMAScale(16, 16, 128, fp8_fx[FMT_A], fp8_fx[FMT_B]))
    else:
        mma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(16, 16, 128, fp8_fx[FMT_A], elem_ty_b=fp8_fx[FMT_B])
        )

    copy_atom_i32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    copy_atom_s32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
    copy_atom_f128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    copy_atom_f32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    copy_atom_c = fx.make_copy_atom(
        fx.UniversalCopy32b() if OUT_KIND == 0 else fx.UniversalCopy16b(), out_fx
    )

    frag_tile = fx.make_layout((16, 1, 1), (1, 0, 0))
    acc_tile = fx.make_layout((8, 1, 1), (1, 0, 0))
    scale_tile = fx.make_layout((1, 1, 1), (0, 0, 0))
    frag_acc = [
        [fx.make_rmem_tensor(acc_tile, fx.Float32) for _ in range(B_REPS)] for _ in range(A_REPS)
    ]
    for acc_row in frag_acc:
        for acc in acc_row:
            acc.fill(0)
    if const_expr(not SCALED):
        zero_acc = fx.make_rmem_tensor(acc_tile, fx.Float32)
        zero_acc.fill(0)
    if const_expr(not SCALED and STRICT):
        unit_scale = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
        unit_scale.fill(0x7F7F7F7F)  # E8M0 1.0 in all 4 scale blocks

    def frag_view(t, off, layout):
        return fx.make_view(fx.add_offset(fx.get_iter(t), off), layout)

    def lds_view(off, layout):
        return fx.make_view(fx.add_offset(lds_ptr, off), layout)

    def load_frags(base, first, n, frag_rows):
        # fragments first .. first+n-1 (frag_rows tile rows apart) into one tensor, fragment f at
        # words 16f; chunk c of a fragment is its words 4c .. 4c+3
        frag = fx.make_rmem_tensor(fx.make_layout((16 * n,), (1,)), fx.Int32)
        for c in range_constexpr(4):
            fx.copy(
                copy_atom_i32,
                lds_view(
                    base + first * frag_rows * LDS_ROW_WORDS + 8 * c,
                    fx.make_layout((4, n), (1, frag_rows * LDS_ROW_WORDS)),
                ),
                frag_view(frag, 4 * c, fx.make_layout((4, n), (1, 16))),
            )
        return frag

    def e8m0_x4(frag):
        # FP32 power-of-two scale -> its biased exponent, replicated over the 4 scale blocks
        v = frag.load()
        frag.store(((v >> 23) & 0xFF) * 0x01010101)

    def load_words(off, stride, n, dtype):
        # one 32-bit LDS read per element (strided rank-1 copies are not lowered)
        frag = fx.make_rmem_tensor(fx.make_layout((n,), (1,)), dtype)
        src = lds_ptr if dtype is fx.Int32 else fx.recast_iter(dtype, lds_ptr)
        atom = copy_atom_s32 if dtype is fx.Int32 else copy_atom_f32
        for e in range_constexpr(n):
            fx.copy(
                atom,
                fx.make_view(fx.add_offset(src, off + stride * e), fx.make_layout(1, 1)),
                frag_view(frag, e, fx.make_layout(1, 1)),
            )
        return frag

    N_SB = 2 if B_2D else B_REPS

    def load_sb(pw):
        dtype = fx.Int32 if SCALED else fx.Float32
        return load_words(pw + sb_lane, 1 if B_2D else B_FRAG_ROWS, N_SB, dtype)

    def load_sa_split(pw, i):
        # this lane's 8 contiguous C-row scales of A fragment i, shaped like an accumulator tile
        sa = fx.make_rmem_tensor(acc_tile, fx.Float32)
        fx.copy(
            copy_atom_f128,
            fx.make_view(
                fx.add_offset(fx.recast_iter(fx.Float32, lds_ptr), pw + sa_lane + A_FRAG_ROWS * i),
                fx.make_layout((4, 2), (1, 4)),
            ),
            frag_view(sa, 0, fx.make_layout((4, 2), (1, 4))),
        )
        return sa

    def sb_index(j):
        # 2D: fragment j covers tile columns 64j + wn*16 .. +15, all in 128-column block j // 2
        return j // 2 if B_2D else j

    # The K tile is computed in A_REPS // ROW_GROUP groups of ROW_GROUP A fragment rows x B_REPS.
    # Carried from tile t - 1 into tile t: all of B(t), A fragments 0 .. ROW_GROUP - 1 and the
    # scales (power-of-two: raw FP32 sa / sb, E8M0-converted on use; split: sa of the carried A
    # rows, and sb). The groups read ahead: group 0 reads A rows 2-5, group 1 A rows 6-7 of tile
    # t; group 2 reads B and the scales of t + 1, group 3 A rows 0-1 of t + 1.
    N_GROUPS = A_REPS // ROW_GROUP

    def load_carry(pw):
        B_all = load_frags(pw + b_lane, 0, B_REPS, B_FRAG_ROWS)
        A_c = load_frags(pw + a_lane, 0, ROW_GROUP, A_FRAG_ROWS)
        if const_expr(SCALED):
            sa = load_words(pw + sa_lane, A_FRAG_ROWS, A_REPS, fx.Int32)
            return [B_all, A_c, sa, load_sb(pw)]
        return [B_all, A_c, load_sb(pw)] + [load_sa_split(pw, i) for i in range(ROW_GROUP)]

    def from_carry(vals):
        cur = [
            fx.make_rmem_tensor(fx.make_layout((16 * B_REPS,), (1,)), fx.Int32),
            fx.make_rmem_tensor(fx.make_layout((16 * ROW_GROUP,), (1,)), fx.Int32),
        ]
        if const_expr(SCALED):
            cur += [
                fx.make_rmem_tensor(fx.make_layout((A_REPS,), (1,)), fx.Int32),
                fx.make_rmem_tensor(fx.make_layout((N_SB,), (1,)), fx.Int32),
            ]
        else:
            cur += [fx.make_rmem_tensor(fx.make_layout((N_SB,), (1,)), fx.Float32)]
            cur += [fx.make_rmem_tensor(acc_tile, fx.Float32) for _ in range(ROW_GROUP)]
        for t, v in zip(cur, vals):
            t.store(v)
        return cur

    def group_scheduler(n_dsrd):
        # Spread this group's LDS reads (issued ahead of its WMMAs in program order) over its
        # first WMMAs in groups, keeping a WMMA tail to cover their latency.
        n_mma = ROW_GROUP * B_REPS
        n_groups = max(1, (n_mma - SCHED_TAIL_MMAS) // DSRD_GROUP_MMAS)
        issued = 0
        for g in range_constexpr(n_groups):
            want = (g + 1) * n_dsrd // n_groups
            if want > issued:
                fx.rocdl.sched_dsrd(want - issued)
                issued = want
            fx.rocdl.sched_mfma(DSRD_GROUP_MMAS)
        fx.rocdl.sched_mfma(n_mma - n_groups * DSRD_GROUP_MMAS)
        fx.rocdl.sched_barrier(0)

    def rows_scaled(A_rows, i0, B_all, sa, sb):
        for ii in range_constexpr(ROW_GROUP):
            i = i0 + ii
            for j in range_constexpr(B_REPS):
                fx.gemm(
                    mma_atom,
                    frag_acc[i][j],
                    [frag_view(A_rows, 16 * ii, frag_tile), frag_view(sa, i, scale_tile)],
                    [frag_view(B_all, 16 * j, frag_tile), frag_view(sb, sb_index(j), scale_tile)],
                    frag_acc[i][j],
                )

    def fold(prev):
        # acc[i][j] += partial[j] * sA[i] * sB[j]
        i, part, sa_i, sb = prev
        sa_v = sa_i.load()
        for j in range_constexpr(B_REPS):
            s = sa_v * sb[sb_index(j)]
            frag_acc[i][j].store(frag_acc[i][j].load() + part[j].load() * s)

    def rows_split(A_rows, i0, B_all, sa_rows, sb, prev):
        # row i's WMMAs are issued before the previous row's partials are folded
        for ii in range_constexpr(ROW_GROUP):
            i = i0 + ii
            part = [fx.make_rmem_tensor(acc_tile, fx.Float32) for _ in range(B_REPS)]
            for j in range_constexpr(B_REPS):
                a_op = frag_view(A_rows, 16 * ii, frag_tile)
                b_op = frag_view(B_all, 16 * j, frag_tile)
                if const_expr(STRICT):
                    a_op = [a_op, frag_view(unit_scale, 0, scale_tile)]
                    b_op = [b_op, frag_view(unit_scale, 0, scale_tile)]
                fx.gemm(mma_atom, part[j], a_op, b_op, zero_acc)
            if const_expr(prev is not None):
                fold(prev)
            prev = (i, part, sa_rows[ii], sb)
        return prev

    # Power-of-two scales: tile t + 1's carry is read ahead during tile t and tile t + 1 is synced
    # mid-tile (next_tile_sync, after group 1), refilling tile t's own page: NUM_STAGES - 1 tiles of
    # TDM lead. Split accumulator: its partials and per-row scales leave no registers for a carry
    # (it spills), so each tile reads its own carry after a sync at the top of the tile (tile_head),
    # which refills tile t - 1's page: NUM_STAGES - 2 tiles of lead.
    PREFETCH = SCALED

    def next_tile_sync(t, pending, issue):
        # As in mxfp8_gemm.py: wait for tile t + 1 right before its first reads, leaving the later
        # tiles' TDM ops in flight. After group 1 nothing reads tile t's page any more, so once
        # those reads retire and every wave is past the barrier, it is refilled with tile
        # t + NUM_STAGES.
        fx.rocdl.sched_barrier(0)
        fx.rocdl.s_wait_tensorcnt(pending)
        fx.rocdl.s_wait_dscnt(0)
        fx.barrier()
        fx.rocdl.sched_barrier(0)
        if const_expr(issue):
            issue_tile(t + NUM_STAGES)

    def tile_head(t, pending, issue):
        # wait for tile t and for every wave to be done with tile t - 1 (its reads were all
        # consumed by WMMAs, so no LDS drain), then refill that page with tile t + NUM_STAGES - 1
        fx.rocdl.sched_barrier(0)
        fx.rocdl.s_wait_tensorcnt(pending)
        fx.barrier()
        fx.rocdl.sched_barrier(0)
        if const_expr(issue):
            issue_tile(t + (NUM_STAGES - 1))

    def compute_tile(t, cur, prefetch, pending=0, issue=False):
        """K tile t from page t % NUM_STAGES; returns the carry for tile t + 1 (None without
        prefetch). With prefetch, tile t + 1 is synced after group 1."""
        pw = page_words(t)
        pn = page_words(t + 1)
        a_base, an_base = pw + a_lane, pn + a_lane
        B_all, A01 = cur[0], cur[1]
        nxt = None
        # A fragment rows 2-5 and 6-7 of this tile (group 0 reads both, group 1 the rest)
        if const_expr(SCALED):
            sa, sb = cur[2], cur[3]
            e8m0_x4(sa)
            e8m0_x4(sb)
            fx.rocdl.sched_barrier(0)
            A23 = load_frags(a_base, 2, 2, A_FRAG_ROWS)
            A45 = load_frags(a_base, 4, 2, A_FRAG_ROWS)
            rows_scaled(A01, 0, B_all, sa, sb)
            group_scheduler(16)
            A67 = load_frags(a_base, 6, 2, A_FRAG_ROWS)
            rows_scaled(A23, 2, B_all, sa, sb)
            group_scheduler(8)
            if const_expr(prefetch):
                next_tile_sync(t, pending, issue)
                nsa = load_words(pn + sa_lane, A_FRAG_ROWS, A_REPS, fx.Int32)
                nsb = load_sb(pn)
                nB = load_frags(pn + b_lane, 0, B_REPS, B_FRAG_ROWS)
            rows_scaled(A45, 4, B_all, sa, sb)
            group_scheduler(16 + A_REPS + N_SB if prefetch else 0)
            if const_expr(prefetch):
                nA01 = load_frags(an_base, 0, 2, A_FRAG_ROWS)
                nxt = [nB, nA01, nsa, nsb]
            rows_scaled(A67, 6, B_all, sa, sb)
            group_scheduler(8 if prefetch else 0)
        else:
            # one group read ahead only: the partials and per-row scales leave no room for more.
            # No read/WMMA pinning here: it slows this VALU-heavy (fold) path down.
            sb_v = cur[2].load()
            sa01 = cur[3:5]
            A23 = load_frags(a_base, 2, 2, A_FRAG_ROWS)
            sa23 = [load_sa_split(pw, i) for i in (2, 3)]
            prev = rows_split(A01, 0, B_all, sa01, sb_v, None)
            fx.rocdl.sched_barrier(0)
            A45 = load_frags(a_base, 4, 2, A_FRAG_ROWS)
            sa45 = [load_sa_split(pw, i) for i in (4, 5)]
            prev = rows_split(A23, 2, B_all, sa23, sb_v, prev)
            fx.rocdl.sched_barrier(0)
            A67 = load_frags(a_base, 6, 2, A_FRAG_ROWS)
            sa67 = [load_sa_split(pw, i) for i in (6, 7)]
            prev = rows_split(A45, 4, B_all, sa45, sb_v, prev)
            fx.rocdl.sched_barrier(0)
            prev = rows_split(A67, 6, B_all, sa67, sb_v, prev)
            fx.rocdl.sched_barrier(0)
            fold(prev)
        return nxt

    def loop_state(cur):
        return [x.load() for x in cur] + [acc.load() for acc_row in frag_acc for acc in acc_row]

    def from_state(vals):
        n_c = len(vals) - A_REPS * B_REPS
        for idx in range_constexpr(A_REPS * B_REPS):
            frag_acc[idx // B_REPS][idx % B_REPS].store(vals[n_c + idx])
        return from_carry(vals[:n_c]) if n_c else []

    # prologue: tiles 0 .. TAIL - 1 (TAIL = min(K_iters, NUM_STAGES), or NUM_STAGES - 1 without
    # PREFETCH); with PREFETCH, then read tile 0's carry
    if const_expr(USE_CLUSTER):
        # start the cluster's WGs together so their first loads merge
        cluster.cluster_barrier()
    for s in range_constexpr(TAIL):
        issue_tile(fx.Int32(s))
    cur = []
    if const_expr(PREFETCH):
        fx.rocdl.s_wait_tensorcnt(TAIL - 1)
        fx.barrier()
        cur = load_carry(page_words(fx.Int32(0)))

    # steady state: step t computes tile t, syncs tile t + 1 and refills the free page
    n_steady = K_iters - TAIL
    for t, state in range(0, n_steady, 1, init=loop_state(cur)):
        cur = from_state(state)
        if const_expr(PREFETCH):
            cur = compute_tile(fx.Int32(t), cur, True, NUM_STAGES - 2, True)
        else:
            tile_head(fx.Int32(t), NUM_STAGES - 2, True)
            compute_tile(fx.Int32(t), load_carry(page_words(fx.Int32(t))), False)
        if const_expr(USE_CLUSTER and CLUSTER_SYNC > 0):
            if fx.Int32(t) % CLUSTER_SYNC == CLUSTER_SYNC - 1:
                cluster.cluster_barrier()
        results = yield loop_state(cur)
    cur = from_state(results)

    # drain: the remaining tiles are already in flight; nothing left to issue
    if const_expr(PREFETCH):
        for t, state in range(n_steady, K_iters - 1, 1, init=loop_state(cur)):
            cur = from_state(state)
            cur = compute_tile(fx.Int32(t), cur, True, 0, False)
            results = yield loop_state(cur)
        cur = from_state(results)
        # last tile: its page is resident and its carry loaded, nothing to read ahead
        compute_tile(K_iters - 1, cur, False)
    else:
        for t, state in range(n_steady, K_iters, 1, init=loop_state(cur)):
            from_state(state)
            tile_head(fx.Int32(t), 0, False)
            compute_tile(fx.Int32(t), load_carry(page_words(fx.Int32(t))), False)
            results = yield loop_state(cur)
        from_state(results)

    # C (and bias) staged through LDS in one pass if it fits the ring, else two; with ACC each wave
    # TDM-loads its old D rows there first and lanes overwrite them in place.
    EPI = ACC or SCALE or BIAS
    out_bytes = (4, 2, 2)[OUT_KIND]
    c_tile_bytes = BLOCK_M * BLOCK_N * out_bytes
    C_PASSES = 1 if c_tile_bytes + BLOCK_N * 4 <= NUM_STAGES * PAGE_WORDS * 4 else 2
    C_PASS_ROWS = BLOCK_M // C_PASSES
    C_WAVE_ROWS = C_PASS_ROWS // NUM_WAVES
    C_PASS_REPS = A_REPS // C_PASSES
    c_wave_box = fx.make_layout((C_WAVE_ROWS, BLOCK_N), (BLOCK_N, 1))
    c_wave_row = bid_m * BLOCK_M + wave * C_WAVE_ROWS
    gC_wave = [
        fx.make_view(
            fx.add_offset(
                fx.get_iter(C),
                fx.Int64(c_wave_row + h * C_PASS_ROWS) * N64 + fx.Int64(bid_n * BLOCK_N),
            ),
            c_wave_box,
        )
        for h in range(C_PASSES)
    ]
    tdm_C = fx.rocdl.make_tdm_atom(gC_wave[0], [None, None], strides=[N64, None], num_warps=1)
    lds_C_wave = fx.make_view(fx.add_offset(lds_C_ptr, wave * C_WAVE_ROWS * BLOCK_N), c_wave_box)
    if const_expr(BIAS):
        lds_bias = fx.add_offset(
            fx.recast_iter(fx.Float32, smem.base_ptr), c_tile_bytes // C_PASSES // 4
        )
        bias_box = fx.make_layout((1, BLOCK_N), (BLOCK_N, 1))
        gBias = fx.make_view(fx.add_offset(fx.get_iter(Bias), bid_n * BLOCK_N), bias_box)
        tdm_bias = fx.rocdl.make_tdm_atom(
            gBias, [None, None], strides=[fx.Int64(BLOCK_N), None], num_warps=1
        )

        def bias_at(j):
            # re-read per use: holding B_REPS bias values costs VGPRs
            reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
            fx.copy(
                copy_atom_f32,
                fx.make_view(
                    fx.add_offset(lds_bias, wn * 16 + lane_mod16 + 64 * j), fx.make_layout(1, 1)
                ),
                reg,
            )
            return reg.load()[0]

    if const_expr(OUT_KIND == 0):
        frag_c = frag_acc
    else:
        if const_expr(not EPI):
            frag_c = [
                [fx.make_fragment_like(acc, out_fx) for acc in acc_row] for acc_row in frag_acc
            ]
            for i in range_constexpr(A_REPS):
                for j in range_constexpr(B_REPS):
                    frag_c[i][j].store(frag_acc[i][j].load().to(out_fx))

    # accumulator (v, j, i) is tile row wm*16 + 8*khalf + v + 32*i, column wn*16 + lane_mod16 + 64*j
    fx.rocdl.s_wait_dscnt(0)
    fx.barrier()
    if const_expr(BIAS):
        if wave == 0:
            fx.copy(tdm_bias, gBias, fx.make_view(lds_bias, bias_box))
    lane_c = (wm * 16 + 8 * khalf) * BLOCK_N + wn * 16 + lane_mod16

    def c_view(ii, j, v):
        return fx.make_view(
            fx.add_offset(lds_C_ptr, lane_c + (32 * ii + v) * BLOCK_N + 64 * j),
            fx.make_layout(1, 1),
        )

    for h in range_constexpr(C_PASSES):
        if h > 0:
            fx.rocdl.s_wait_tensorcnt(0)
            fx.barrier()
        if const_expr(ACC):
            fx.copy(tdm_C, gC_wave[h], lds_C_wave)
        if const_expr(ACC or (BIAS and h == 0)):
            fx.rocdl.s_wait_tensorcnt(0)
            fx.barrier()
        # sched_barrier(0x7FF) keeps the LDS accesses from being merged into ds_*_2addr
        for ii in range_constexpr(C_PASS_REPS):
            for j in range_constexpr(B_REPS):
                if const_expr(EPI):
                    acc = frag_acc[C_PASS_REPS * h + ii][j]
                    vals = acc.load()
                    if const_expr(SCALE):
                        vals = vals * alpha
                    if const_expr(ACC):
                        old = fx.make_fragment_like(acc, out_fx)
                        for v in range_constexpr(8):
                            dst = frag_view(old, v, fx.make_layout(1, 1))
                            fx.copy(copy_atom_c, c_view(ii, j, v), dst)
                            fx.rocdl.sched_barrier(0x7FF)
                        old_vals = old.load()
                        if const_expr(OUT_KIND != 0):
                            old_vals = old_vals.to(fx.Float32)
                        vals = vals + old_vals * beta
                    if const_expr(BIAS):
                        vals = vals + bias_at(j)
                    src = fx.make_fragment_like(acc, out_fx)
                    src.store(vals if OUT_KIND == 0 else vals.to(out_fx))
                else:
                    src = frag_c[C_PASS_REPS * h + ii][j]
                for v in range_constexpr(8):
                    fx.copy(copy_atom_c, frag_view(src, v, fx.make_layout(1, 1)), c_view(ii, j, v))
                    fx.rocdl.sched_barrier(0x7FF)
        fx.rocdl.s_wait_dscnt(0)
        fx.barrier()
        fx.copy(tdm_C, lds_C_wave, gC_wave[h])
    fx.rocdl.s_wait_tensorcnt(0)

@flyc.jit
def launch_gemm(
    A: fx.Tensor,
    B: fx.Tensor,
    A_s: fx.Tensor,
    B_s: fx.Tensor,
    C: fx.Tensor,
    Bias: fx.Tensor,
    M: fx.Int32,
    N: fx.Int32,
    K: fx.Int32,
    As_ld: fx.Int32,
    Bs_ld: fx.Int32,
    alpha: fx.Float32,
    beta: fx.Float32,
    SCALED: fx.Constexpr[int],
    B_2D: fx.Constexpr[int],
    FMT_A: fx.Constexpr[int],
    FMT_B: fx.Constexpr[int],
    OUT_KIND: fx.Constexpr[int],
    NUM_STAGES: fx.Constexpr[int],
    TAIL: fx.Constexpr[int],
    CLUSTER_M: fx.Constexpr[int],
    CLUSTER_N: fx.Constexpr[int],
    CLUSTER_SYNC: fx.Constexpr[int],
    ACC: fx.Constexpr[int],
    SCALE: fx.Constexpr[int],
    BIAS: fx.Constexpr[int],
    STRICT: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    kernel = gemm_kernel(
        A,
        B,
        A_s,
        B_s,
        C,
        Bias,
        M,
        N,
        K,
        As_ld,
        Bs_ld,
        alpha,
        beta,
        SCALED,
        B_2D,
        FMT_A,
        FMT_B,
        OUT_KIND,
        NUM_STAGES,
        TAIL,
        CLUSTER_M,
        CLUSTER_N,
        CLUSTER_SYNC,
        ACC,
        SCALE,
        BIAS,
        STRICT,
        value_attrs=(
            {"rocdl.cluster_dims": f"{CLUSTER_M},{CLUSTER_N},1"}
            if const_expr(CLUSTER_M * CLUSTER_N > 1)
            else {}
        ),
    )
    if const_expr(CLUSTER_M * CLUSTER_N > 1):
        kernel.launch(
            grid=(M // BLOCK_M, N // BLOCK_N, 1),
            block=(NUM_THREADS, 1, 1),
            stream=stream,
            cluster=(CLUSTER_M, CLUSTER_N, 1),
        )
    else:
        grid_tot = (M // BLOCK_M) * (N // BLOCK_N)
        kernel.launch(grid=(grid_tot, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)


@functools.lru_cache(maxsize=None)
def strict_target():
    """Whether FlyDSL compiles for gfx1250-strict (A0), which lacks the plain FP8 WMMAs."""
    return get_rocm_arch().endswith("-strict")


def use_pow2_scales():
    """TE's FP8 block scaling uses power-of-two scales unless NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1."""
    return os.getenv(FP32_SCALES_ENV, "0") != "1"


# Per-key cache of flyc.compile'd launchers. Calling the @flyc.jit launch_gemm directly re-traces
# the whole kernel on every call before its artifact cache is consulted (~100 ms here on flydsl
# 0.5.x). flyc.compile returns a CompiledFunction whose __call__ skips tracing (ctypes
# pointer/scalar update + invoke, ~5 us). Constexpr arguments are baked in at compile time and
# ignored on later calls, so the key must hold every Constexpr of launch_gemm; tensors, M/N/K, the
# scale strides and the stream are runtime arguments and stay out of it.
# NOTE: the fast path bypasses flydsl's globals-drift check; this module never mutates its
# captured globals between launches.
_COMPILED_LAUNCH_CACHE = {}


def _compiled_launch(key, args):
    """Return (and cache) a flyc.compile'd launch_gemm for ``key``, compiled from ``args``."""
    # A compiled launcher is built for the current device; key on it so a launch on another
    # device compiles its own instead of reusing this one.
    key = (key, torch.cuda.current_device())
    cf = _COMPILED_LAUNCH_CACHE.get(key)
    if cf is None:
        # compile_only: with live device arguments flyc.compile would otherwise also launch,
        # running the GEMM twice on the first call.
        cf = flyc.compile(launch_gemm, *args, compile_only=True)
        _COMPILED_LAUNCH_CACHE[key] = cf
    return cf


def _scale_ld(scale, rows, cols, name):
    """Row stride (in FP32 words) of a row-major FP32 scale tensor covering [rows, cols]."""
    if scale.dtype != torch.float32 or scale.ndim != 2:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling expects 2D float32 {name} scales, "
            f"got {scale.dtype} {tuple(scale.shape)}"
        )
    if scale.shape[0] < rows or scale.shape[1] < cols:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling {name} scales {tuple(scale.shape)} do not cover "
            f"({rows}, {cols})"
        )
    if scale.stride(1) != 1 or scale.data_ptr() % 4 != 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling needs row-major {name} scales, got strides {scale.stride()}"
        )
    if rows * scale.stride(0) > 2**31 - 1:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling {name} scale offsets exceed 32 bits"
        )
    return scale.stride(0)


def check_fp8_blocked_shape(m, n, k):
    """Raise FlyDSLUnsupportedError unless the kernel supports C[m, n] with reduction depth k."""
    if m % BLOCK_M or n % BLOCK_N:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling needs M, N multiples of {BLOCK_M}, got M={m}, N={n}"
        )
    if k % BLOCK_K or k == 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling needs K a positive multiple of {BLOCK_K}, got K={k}"
        )


def fp8_blocked_matmul(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    D: torch.Tensor,
    *,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    b_2d: bool,
    pow2_scales=None,
    num_stages: int = DEFAULT_NUM_STAGES,
    cluster=None,
    cluster_sync: int = DEFAULT_CLUSTER_SYNC,
    stream=None,
    accumulate: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
    bias: torch.Tensor = None,
):
    """D[M, N] = alpha * dequant(a, a_scale) @ dequant(b, b_scale)^T (+ beta * D) (+ bias).

    a [M, K] and b [N, K] FP8 bytes (uint8 or a float8 view) of type a_dtype / b_dtype
    (torch.float8_e4m3fn or torch.float8_e5m2). Scales are TE's FP32 scale_inv:
      a_scale  1x128 blocks, [K/128, >= M]
      b_scale  1x128 blocks, [K/128, >= N]            (b_2d=False)
               128x128 blocks, [N/128, >= K/128]      (b_2d=True)
    pow2_scales=None reads NVTE_FP8_BLOCK_SCALING_FP32_SCALES. D float32, bfloat16 or float16;
    bias float32 [N]. accumulate adds beta * D (beta == 0 does not read D, as in hipBLASLt).
    cluster = (cluster_m, cluster_n) multicasts the A/B loads across WG clusters; None picks
    DEFAULT_CLUSTER for K <= MCAST_MAX_K, else (1, 1). A dimension whose tile count the cluster does
    not divide falls back to 1. cluster_sync: K tiles between in-loop cluster barriers (0 = none;
    power-of-two scales only, the FP32-scale kernel spills with it).
    """
    if a.ndim != 2 or b.ndim != 2 or D.ndim != 2:
        raise ValueError(
            "FlyDSL FP8 block scaling expects rank-2 a, b, D; got "
            f"{tuple(a.shape)}, {tuple(b.shape)}, {tuple(D.shape)}"
        )
    m, k = a.shape
    n, kb = b.shape
    if kb != k:
        raise ValueError(f"Incompatible FP8 operands: a{tuple(a.shape)} and b{tuple(b.shape)}")
    if tuple(D.shape) != (m, n):
        raise ValueError(f"D shape {tuple(D.shape)} != expected {(m, n)}")
    if D.dtype not in OUT_KINDS:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling output must be float32, bfloat16 or float16, got {D.dtype}"
        )
    if a_dtype not in FP8_FMTS or b_dtype not in FP8_FMTS:
        raise FlyDSLUnsupportedError(
            f"FlyDSL FP8 block scaling needs E4M3/E5M2 operands, got {a_dtype}, {b_dtype}"
        )
    if a.element_size() != 1 or b.element_size() != 1:
        raise ValueError("FlyDSL FP8 block scaling expects 1-byte FP8 operands")
    if not (a.is_contiguous() and b.is_contiguous() and D.is_contiguous()):
        raise FlyDSLUnsupportedError("FlyDSL FP8 block scaling requires contiguous a, b and D")
    if len({a.device, b.device, a_scale.device, b_scale.device, D.device}) != 1:
        raise ValueError("a, b, scales and D must be on the same device")
    if num_stages not in (2, 3, 4):
        raise ValueError(f"num_stages must be 2, 3 or 4, got {num_stages}")
    if cluster is None:
        cluster = DEFAULT_CLUSTER if k <= MCAST_MAX_K else (1, 1)
    cluster_m, cluster_n = (int(c) for c in cluster)
    if cluster_m < 1 or cluster_n < 1 or cluster_m * cluster_n > MAX_CLUSTER_WGS:
        raise ValueError(
            f"cluster must be >= 1 per dim with at most {MAX_CLUSTER_WGS} WGs, got {cluster}"
        )
    if cluster_sync < 0:
        raise ValueError(f"cluster_sync must be >= 0, got {cluster_sync}")
    if bias is not None:
        if bias.dtype != torch.float32 or bias.numel() != n or bias.device != D.device:
            raise ValueError(
                f"bias {tuple(bias.shape)} {bias.dtype} on {bias.device} must be float32 of "
                f"length N={n} on {D.device}"
            )
        if not bias.is_contiguous():
            raise FlyDSLUnsupportedError("FlyDSL FP8 block scaling requires a contiguous bias")
    check_fp8_blocked_shape(m, n, k)

    k_tiles = k // BLOCK_K
    as_ld = _scale_ld(a_scale, k_tiles, m, "a")
    if b_2d:
        bs_ld = _scale_ld(b_scale, n // FP8_BLOCK_SIZE, k_tiles, "b")
    else:
        bs_ld = _scale_ld(b_scale, k_tiles, n, "b")
    if pow2_scales is None:
        pow2_scales = use_pow2_scales()
    if cluster_sync and not pow2_scales:
        raise FlyDSLUnsupportedError(
            "FlyDSL FP8 block scaling cluster_sync needs power-of-two scales (the FP32-scale "
            "kernel spills registers with in-loop cluster barriers)"
        )
    if (m // BLOCK_M) % cluster_m:
        cluster_m = 1
    if (n // BLOCK_N) % cluster_n:
        cluster_n = 1
    use_cluster = cluster_m * cluster_n > 1

    if stream is None:
        stream = torch.cuda.current_stream(a.device)
    # launch_gemm's Constexpr arguments, in signature order
    constexprs = (
        int(bool(pow2_scales)),
        int(bool(b_2d)),
        FP8_FMTS[a_dtype],
        FP8_FMTS[b_dtype],
        OUT_KINDS[D.dtype],
        num_stages,
        min(k_tiles, num_stages if pow2_scales else num_stages - 1),
        cluster_m,
        cluster_n,
        cluster_sync if use_cluster else 0,
        int(accumulate and float(beta) != 0.0),
        int(float(alpha) != 1.0),
        int(bias is not None),
        int(not pow2_scales and strict_target()),
    )
    args = (
        a.view(torch.uint8),
        b.view(torch.uint8),
        a_scale,
        b_scale,
        D,
        bias.view(-1) if bias is not None else D,
        m,
        n,
        k,
        as_ld,
        bs_ld,
        float(alpha),
        float(beta),
        *constexprs,
        stream,
    )
    _compiled_launch(constexprs, args)(*args)
    return D


__all__ = [
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "FP8_BLOCK_SIZE",
    "check_fp8_blocked_shape",
    "fp8_blocked_matmul",
    "use_pow2_scales",
]
