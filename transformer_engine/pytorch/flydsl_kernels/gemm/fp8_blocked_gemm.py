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
added to the accumulator (split accumulator).

One K tile is BLOCK_K = 128 = one WMMA K step = one TE scale block. Tiles and their scales are
staged with TDM into an NUM_STAGES-deep LDS ring; C is written back through LDS by TDM.
"""

import os

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from .exceptions import FlyDSLUnsupportedError

FP8_BLOCK_SIZE = 128
BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 128
NUM_WAVES = 8
WAVE_32 = 32
NUM_THREADS = NUM_WAVES * WAVE_32
DEFAULT_NUM_STAGES = 3
A_REPS, B_REPS = 8, 4  # 16x16 WMMA tiles per wave along M and N (wave tile 128 x 64)
# A/B LDS rows: 32 words (128 FP8) padded to 36 by the TDM, so ds_load_b128 reads avoid bank conflicts
ROW_WORDS = BLOCK_K // 4
LDS_ROW_WORDS = ROW_WORDS + 4
# one LDS page holds one K tile: [A tile | B tile | A scales | B scales], all in words
PAGE_A_OFF = 0
PAGE_B_OFF = BLOCK_M * LDS_ROW_WORDS
PAGE_SA_OFF = PAGE_B_OFF + BLOCK_N * LDS_ROW_WORDS
PAGE_SB_OFF = PAGE_SA_OFF + BLOCK_M
PAGE_WORDS = PAGE_SB_OFF + BLOCK_N
C_HALF_ROWS = BLOCK_M // 2  # C is stored in two halves
C_WAVE_ROWS = C_HALF_ROWS // NUM_WAVES
OUT_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
FP8_FMTS = {torch.float8_e4m3fn: 0, torch.float8_e5m2: 1}
FP32_SCALES_ENV = "NVTE_FP8_BLOCK_SCALING_FP32_SCALES"


@flyc.kernel
def gemm_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    A_s: fx.Tensor,
    B_s: fx.Tensor,
    C: fx.Tensor,
    M: fx.Int32,
    N: fx.Int32,
    K: fx.Int32,
    As_ld: fx.Int32,
    Bs_ld: fx.Int32,
    SCALED: fx.Constexpr[int],
    B_2D: fx.Constexpr[int],
    FMT_A: fx.Constexpr[int],
    FMT_B: fx.Constexpr[int],
    OUT_KIND: fx.Constexpr[int],
    NUM_STAGES: fx.Constexpr[int],
    TAIL: fx.Constexpr[int],
):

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
    if const_expr(SCALED):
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

    def frag_view(t, off, layout):
        return fx.make_view(fx.add_offset(fx.get_iter(t), off), layout)

    def lds_view(off, layout):
        return fx.make_view(fx.add_offset(lds_ptr, off), layout)

    def load_B(base):
        # fragment j is words 16j..16j+15: chunk c (4 words) of rows 64j apart
        frag = fx.make_rmem_tensor(fx.make_layout((16 * B_REPS,), (1,)), fx.Int32)
        for c in range_constexpr(4):
            fx.copy(
                copy_atom_i32,
                lds_view(base + 8 * c, fx.make_layout((4, B_REPS), (1, 64 * LDS_ROW_WORDS))),
                frag_view(frag, 4 * c, fx.make_layout((4, B_REPS), (1, 16))),
            )
        return frag

    def load_A(base, i):
        frag = fx.make_rmem_tensor(fx.make_layout((16,), (1,)), fx.Int32)
        fx.copy(
            copy_atom_i32,
            lds_view(base + 32 * i * LDS_ROW_WORDS, fx.make_layout((4, 4), (1, 8))),
            frag_view(frag, 0, fx.make_layout((4, 4), (1, 4))),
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

    def load_scales_scaled(pw):
        sa = load_words(pw + sa_lane, 32, A_REPS, fx.Int32)
        e8m0_x4(sa)
        sb = load_words(pw + sb_lane, 1 if B_2D else 64, 2 if B_2D else B_REPS, fx.Int32)
        e8m0_x4(sb)
        return sa, sb

    def load_sa_split(pw, i):
        # this lane's 8 contiguous C-row scales, shaped like an accumulator tile
        sa = fx.make_rmem_tensor(acc_tile, fx.Float32)
        fx.copy(
            copy_atom_f128,
            fx.make_view(
                fx.add_offset(fx.recast_iter(fx.Float32, lds_ptr), pw + sa_lane + 32 * i),
                fx.make_layout((4, 2), (1, 4)),
            ),
            frag_view(sa, 0, fx.make_layout((4, 2), (1, 4))),
        )
        return sa

    def load_sb_split(pw):
        return load_words(pw + sb_lane, 1 if B_2D else 64, 2 if B_2D else B_REPS, fx.Float32)

    def sb_index(j):
        # 2D: fragment j covers tile columns 64j + wn*16 .. +15, all in 128-column block j // 2
        return j // 2 if B_2D else j

    def compute_tile(t):
        pw = page_words(t)
        a_base = pw + a_lane
        frag_B = load_B(pw + b_lane)
        frag_A = [None] * A_REPS
        frag_A[0] = load_A(a_base, 0)
        if const_expr(SCALED):
            sa, sb = load_scales_scaled(pw)
            for i in range_constexpr(A_REPS):
                if const_expr(i + 1 < A_REPS):
                    frag_A[i + 1] = load_A(a_base, i + 1)
                for j in range_constexpr(B_REPS):
                    fx.gemm(
                        mma_atom,
                        frag_acc[i][j],
                        [frag_view(frag_A[i], 0, frag_tile), frag_view(sa, i, scale_tile)],
                        [
                            frag_view(frag_B, 16 * j, frag_tile),
                            frag_view(sb, sb_index(j), scale_tile),
                        ],
                        frag_acc[i][j],
                    )
                fx.rocdl.sched_barrier(0)
        else:
            sb = load_sb_split(pw).load()
            sa = [None] * A_REPS
            sa[0] = load_sa_split(pw, 0)
            prev = None
            # row i's WMMAs are issued before row i-1's partials are folded into the accumulators
            for i in range_constexpr(A_REPS + 1):
                cur = None
                if const_expr(i < A_REPS):
                    if const_expr(i + 1 < A_REPS):
                        frag_A[i + 1] = load_A(a_base, i + 1)
                        sa[i + 1] = load_sa_split(pw, i + 1)
                    cur = [fx.make_rmem_tensor(acc_tile, fx.Float32) for _ in range(B_REPS)]
                    for j in range_constexpr(B_REPS):
                        fx.gemm(
                            mma_atom,
                            cur[j],
                            frag_view(frag_A[i], 0, frag_tile),
                            frag_view(frag_B, 16 * j, frag_tile),
                            zero_acc,
                        )
                if const_expr(prev is not None):
                    sa_v = sa[i - 1].load()
                    for j in range_constexpr(B_REPS):
                        s = sa_v * sb[sb_index(j)]
                        frag_acc[i - 1][j].store(frag_acc[i - 1][j].load() + prev[j].load() * s)
                prev = cur
                fx.rocdl.sched_barrier(0)

    def k_step(t, issue, pending):
        fx.rocdl.sched_barrier(0)
        fx.rocdl.s_wait_tensorcnt(pending)
        fx.rocdl.s_wait_dscnt(0)
        fx.barrier()
        fx.rocdl.sched_barrier(0)
        if const_expr(issue):
            issue_tile(t + (NUM_STAGES - 1))
        compute_tile(t)

    # prologue: tiles 0 .. TAIL - 1 (TAIL = min(K_iters, NUM_STAGES - 1))
    for s in range_constexpr(TAIL):
        issue_tile(fx.Int32(s))

    # steady state: each step waits for tile t, refills tile t + NUM_STAGES - 1, computes tile t
    n_loop = K_iters - TAIL
    init = [acc.load() for acc_row in frag_acc for acc in acc_row]
    for t, state in range(0, n_loop, 1, init=init):
        for idx in range_constexpr(A_REPS * B_REPS):
            frag_acc[idx // B_REPS][idx % B_REPS].store(state[idx])
        k_step(fx.Int32(t), True, NUM_STAGES - 2)
        results = yield [acc.load() for acc_row in frag_acc for acc in acc_row]
    for idx in range_constexpr(A_REPS * B_REPS):
        frag_acc[idx // B_REPS][idx % B_REPS].store(results[idx])

    # drain: the last TAIL tiles are already in flight
    for e in range_constexpr(TAIL):
        k_step(n_loop + e, False, min(NUM_STAGES - 2, TAIL - 1 - e))

    # C store: each wave writes C_WAVE_ROWS rows of each half
    c_wave_box = fx.make_layout((C_WAVE_ROWS, BLOCK_N), (BLOCK_N, 1))
    c_wave_row = bid_m * BLOCK_M + wave * C_WAVE_ROWS
    gC_wave = [
        fx.make_view(
            fx.add_offset(
                fx.get_iter(C),
                fx.Int64(c_wave_row + h * C_HALF_ROWS) * N64 + fx.Int64(bid_n * BLOCK_N),
            ),
            c_wave_box,
        )
        for h in range(2)
    ]
    tdm_C = fx.rocdl.make_tdm_atom(gC_wave[0], [None, None], strides=[N64, None], num_warps=1)
    lds_C_wave = fx.make_view(fx.add_offset(lds_C_ptr, wave * C_WAVE_ROWS * BLOCK_N), c_wave_box)

    if const_expr(OUT_KIND == 0):
        frag_c = frag_acc
    else:
        frag_c = [[fx.make_fragment_like(acc, out_fx) for acc in acc_row] for acc_row in frag_acc]
        for i in range_constexpr(A_REPS):
            for j in range_constexpr(B_REPS):
                frag_c[i][j].store(frag_acc[i][j].load().to(out_fx))

    # accumulator (v, j, i) is tile row wm*16 + 8*khalf + v + 32*i, column wn*16 + lane_mod16 + 64*j
    fx.rocdl.s_wait_dscnt(0)
    fx.barrier()
    lane_c = (wm * 16 + 8 * khalf) * BLOCK_N + wn * 16 + lane_mod16
    for h in range_constexpr(2):
        if h > 0:
            fx.rocdl.s_wait_tensorcnt(0)
            fx.barrier()
        # sched_barrier(0x7FF) keeps the stores from being merged into ds_store_2addr
        for ii in range_constexpr(4):
            for j in range_constexpr(4):
                for v in range_constexpr(8):
                    src_c = frag_view(frag_c[4 * h + ii][j], v, fx.make_layout(1, 1))
                    dst_c = fx.make_view(
                        fx.add_offset(lds_C_ptr, lane_c + (32 * ii + v) * BLOCK_N + 64 * j),
                        fx.make_layout(1, 1),
                    )
                    fx.copy(copy_atom_c, src_c, dst_c)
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
    M: fx.Int32,
    N: fx.Int32,
    K: fx.Int32,
    As_ld: fx.Int32,
    Bs_ld: fx.Int32,
    SCALED: fx.Constexpr[int],
    B_2D: fx.Constexpr[int],
    FMT_A: fx.Constexpr[int],
    FMT_B: fx.Constexpr[int],
    OUT_KIND: fx.Constexpr[int],
    NUM_STAGES: fx.Constexpr[int],
    TAIL: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    grid_tot = (M // BLOCK_M) * (N // BLOCK_N)
    gemm_kernel(
        A,
        B,
        A_s,
        B_s,
        C,
        M,
        N,
        K,
        As_ld,
        Bs_ld,
        SCALED,
        B_2D,
        FMT_A,
        FMT_B,
        OUT_KIND,
        NUM_STAGES,
        TAIL,
    ).launch(grid=(grid_tot, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)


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
    stream=None,
):
    """D[M, N] = dequant(a, a_scale) @ dequant(b, b_scale)^T.

    a [M, K] and b [N, K] FP8 bytes (uint8 or a float8 view) of type a_dtype / b_dtype
    (torch.float8_e4m3fn or torch.float8_e5m2). Scales are TE's FP32 scale_inv:
      a_scale  1x128 blocks, [K/128, >= M]
      b_scale  1x128 blocks, [K/128, >= N]            (b_2d=False)
               128x128 blocks, [N/128, >= K/128]      (b_2d=True)
    pow2_scales=None reads NVTE_FP8_BLOCK_SCALING_FP32_SCALES. D float32, bfloat16 or float16.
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
    if num_stages not in (2, 3):
        raise ValueError(f"num_stages must be 2 or 3, got {num_stages}")
    check_fp8_blocked_shape(m, n, k)

    k_tiles = k // BLOCK_K
    as_ld = _scale_ld(a_scale, k_tiles, m, "a")
    if b_2d:
        bs_ld = _scale_ld(b_scale, n // FP8_BLOCK_SIZE, k_tiles, "b")
    else:
        bs_ld = _scale_ld(b_scale, k_tiles, n, "b")
    if pow2_scales is None:
        pow2_scales = use_pow2_scales()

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
        min(k_tiles, num_stages - 1),
    )
    args = (
        a.view(torch.uint8),
        b.view(torch.uint8),
        a_scale,
        b_scale,
        D,
        m,
        n,
        k,
        as_ld,
        bs_ld,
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
