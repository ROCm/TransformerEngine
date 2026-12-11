# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information

"""Grouped MXFP4 GEMM Triton persistent kernels (gfx950, gfx1250).

Adapted for TransformerEngine from Primus-Turbo.

- _grouped_mxfp4_persistent_gemm_kernel:      Forward (NT)  C[g] = A[g] @ B[g]^T
- grouped_gemm_mxfp4_triton_kernel:           Forward public API
- _grouped_mxfp4_variable_k_gemm_kernel:      Backward wgrad C[g] = LHS[g] @ RHS[g]^T
- grouped_gemm_mxfp4_variable_k_triton_kernel: Backward (variable-K) public API
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from ..utils import get_device_compute_capability
from .common import _amd_compiler_knobs


# ===============================================================================
# AMD Triton compiler knobs
#
# The grouped FP4 kernels want the arch-specific knob set (see
# common._amd_knob_overrides) active only while they compile/launch, then
# restored so they never leak into other Triton kernels. These knobs are read at
# compile time and are not part of Triton's compile cache key.
# ===============================================================================


def _scoped_amd_knobs(*, is_tn):
    """Decorator applying the scoped, arch-specific AMD compiler knobs (common.py)
    around a launch. ``is_tn`` selects the gfx942 layout-gated set; the gfx1250
    async_copy override lives in :func:`common._amd_knob_overrides`.
    """

    def deco(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with _amd_compiler_knobs(is_tn=is_tn):
                return func(*args, **kwargs)

        return wrapper

    return deco


# ===============================================================================
# Chiplet transform: map the AMD round-robin program_id onto XCD-contiguous
# chunks so a band of programs shares B columns in L2.
# ===============================================================================

NUM_XCDS = 8  # gfx942/gfx950 chiplet count


def _num_xcds():
    """Chiplet-remap width. gfx1250 measured faster with the plain round-robin pid
    order (up to ~15% on MoE grouped GEMMs), so the remap is skipped there."""
    return 1 if get_device_compute_capability() == (12, 5) else NUM_XCDS


@triton.jit
def _chiplet_transform_chunked(
    pid,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,  # pylint: disable=redefined-outer-name
    CHUNK_SIZE: tl.constexpr,
):
    if pid > (NUM_SMS // (NUM_XCDS * CHUNK_SIZE)) * (NUM_XCDS * CHUNK_SIZE):
        return pid
    local_pid = pid // NUM_XCDS
    chunk_idx = local_pid // CHUNK_SIZE
    pos_in_chunk = local_pid % CHUNK_SIZE
    xcd = pid % NUM_XCDS
    return chunk_idx * NUM_XCDS * CHUNK_SIZE + xcd * CHUNK_SIZE + pos_in_chunk


# E8M0 block size: one scale per 1x32 logical-element block (same as MXFP8).
# tl.dot_scaled consumes the "e2m1" FP4 format string (inlined in the kernels;
# @triton.jit cannot read module globals).
VEC_SIZE = 32


# ###########################################################################
#  Launch-param autotuning. Each shape is swept over a few (BLOCK_K, num_warps,
#  num_stages, nonkdim, waves_per_eu) configs via @triton.autotune and the
#  fastest is cached. Set TRITON_PRINT_AUTOTUNING=1 to log the winner. Neither
#  BLOCK_K nor nonkdim (the scaled-MFMA size) changes the grid.
# ###########################################################################

# (BLOCK_K, num_warps, num_stages, matrix_instr_nonkdim, waves_per_eu).
# The nonkdim=32 rows use the 32x32 scaled-MFMA, which is faster for a8w4
# (e4m3 x e2m1); fp4 x fp4 stays on the 16x16 op the tuner already prefers.
_FWD_CONFIGS = [
    (128, 8, 2, 16, 0),
    (128, 8, 3, 16, 2),
    (128, 8, 4, 16, 2),
    (128, 4, 2, 16, 0),
    (256, 8, 2, 16, 0),
    (256, 8, 3, 16, 2),
    (128, 8, 2, 32, 0),
    (128, 8, 3, 32, 2),
]
# gfx950: wrong, nondeterministic output with SCALE_TRANSPOSED (plain scales are exact).
_FWD_CONFIGS_BAD_SCALE_TRANSPOSED = {(128, 8, 2, 16, 0)}
_VARK_CONFIGS = [
    (128, 8, 3, 16, 2),
    (128, 8, 2, 16, 0),
    (128, 8, 4, 16, 2),
    (128, 4, 3, 16, 2),
    (128, 8, 3, 16, 0),
    (256, 8, 2, 16, 0),
    (256, 8, 3, 16, 2),
]
# gfx1250 forward configs. num_warps=16 spreads the 256x256 fp32 accumulator over
# twice the waves, so fp4 x fp4 fits 256 VGPRs at 4 waves/SIMD (num_warps=8 needs
# ~360 VGPRs, 2 waves/SIMD); e4m3 x e2m1 spills at num_warps=16 and is fastest at
# num_warps=8 with BLOCK_K=256. The BLOCK_K=128 rows cover K % 256 != 0.
_FWD_CONFIGS_GFX1250 = [
    (256, 16, 3, 16, 0),
    (256, 16, 2, 16, 0),
    (256, 8, 3, 16, 0),
    (256, 8, 2, 16, 0),
    (512, 8, 3, 16, 0),
    (128, 16, 2, 16, 0),
    (128, 8, 2, 16, 0),
]
# gfx1250 wgrad configs (host tile 128x256 there). BLOCK_K=256 needs every padded
# group length 256-divisible (see _wgrad_pad_multiple in grouped_gemm_mxfp4_impl.py).
_VARK_CONFIGS_GFX1250 = [
    (256, 16, 3, 16, 0),
    (256, 16, 2, 16, 0),
    (128, 16, 3, 16, 0),
    (128, 8, 2, 16, 0),
]


def _make_configs(specs):
    """Build a ``triton.Config`` list from (BLOCK_K, warps, stages, nonkdim,
    waves) tuples. ``kpack=1`` is deprecated on gfx950; ``matrix_instr_nonkdim``
    selects the scaled-MFMA size (16 or 32).
    """
    return [
        triton.Config(
            {"BLOCK_SIZE_K": bk, "waves_per_eu": wpe, "matrix_instr_nonkdim": nonk, "kpack": 1},
            num_warps=nw,
            num_stages=ns,
        )
        for (bk, nw, ns, nonk, wpe) in specs
    ]


_FWD_TRITON_CONFIGS = _make_configs(_FWD_CONFIGS)
_FWD_TRITON_CONFIGS_SCALE_TRANSPOSED = [
    c for spec, c in zip(_FWD_CONFIGS, _FWD_TRITON_CONFIGS)
    if spec not in _FWD_CONFIGS_BAD_SCALE_TRANSPOSED
]
_FWD_TRITON_CONFIGS_GFX1250 = _make_configs(_FWD_CONFIGS_GFX1250)
_VARK_TRITON_CONFIGS = _make_configs(_VARK_CONFIGS)
_VARK_TRITON_CONFIGS_GFX1250 = _make_configs(_VARK_CONFIGS_GFX1250)


def _prune_fwd_by_k(configs, named_args, **kwargs):
    """Keep only the current arch's configs whose BLOCK_K divides K (the fwd
    reduction loop is unmasked), minus those unsafe for the scale layout."""
    K = named_args["K"]
    if get_device_compute_capability() == (12, 5):
        configs = _FWD_TRITON_CONFIGS_GFX1250
    elif kwargs.get("SCALE_TRANSPOSED", False):
        configs = _FWD_TRITON_CONFIGS_SCALE_TRANSPOSED
    else:
        configs = _FWD_TRITON_CONFIGS
    return [c for c in configs if K % c.kwargs["BLOCK_SIZE_K"] == 0]


def _prune_vark_by_pad(configs, named_args, **kwargs):  # pylint: disable=unused-argument
    """Keep the current arch's configs; drop BLOCK_K=256 unless every padded group
    length is 256-divisible (can256)."""
    is_gfx1250 = get_device_compute_capability() == (12, 5)
    configs = _VARK_TRITON_CONFIGS_GFX1250 if is_gfx1250 else _VARK_TRITON_CONFIGS
    if named_args["can256"]:
        return list(configs)
    return [c for c in configs if c.kwargs["BLOCK_SIZE_K"] != 256]


def _fwd_do_bench(kernel_call, quantiles):
    if get_device_compute_capability() == (12, 5):
        # gfx1250 downclocks under back-to-back load, which do_bench's per-launch L2 flush hides.
        return triton.testing.do_bench_cudagraph(kernel_call, rep=100, quantiles=quantiles)
    return triton.runtime.driver.active.get_benchmarker()(kernel_call, quantiles=quantiles)


# ###########################################################################
#  Forward (NT):   C[g] = A[g] @ B[g]^T
#    A (total_M, K/2) fp4-packed, A_scale (total_M, K/32) e8m0
#    B (G, N, K/2)    fp4-packed, B_scale (G, N, K/32)   e8m0
# ###########################################################################


@triton.autotune(
    configs=_FWD_TRITON_CONFIGS + _FWD_TRITON_CONFIGS_GFX1250,
    key=["N", "K", "G", "A_PACK", "B_PACK", "SCALE_TRANSPOSED"],
    prune_configs_by={"early_config_prune": _prune_fwd_by_k},
    do_bench=_fwd_do_bench,
)
@triton.jit
def _grouped_mxfp4_persistent_gemm_kernel(
    A,
    B,
    C,
    A_scale,  # (total_M, K//32) uint8 e8m0
    B_scale,  # (G, N, K//32) uint8 e8m0
    rd_offs_ptr,  # (G+1) int64 — read base along M (A / A_scale)
    out_offs_ptr,  # (G+1) int64 — write base along M (C, tile count)
    G,
    N,
    K,  # logical contraction size (multiple of BLOCK_SIZE_K)
    stride_am,
    stride_ak,  # along packed K bytes
    stride_bg,
    stride_bn,
    stride_bk,  # along packed K bytes
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsg,
    stride_bsn,
    stride_bsk,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # logical K per iter
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,  # pylint: disable=redefined-outer-name
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    VEC: tl.constexpr,
    A_PACK: tl.constexpr = 2,  # elems/byte along K: 2 => fp4 (K/2 bytes/iter), 1 => fp8 (K bytes)
    B_PACK: tl.constexpr = 2,
    A_FMT: tl.constexpr = "e2m1",  # per-operand tl.dot_scaled format ("e2m1"/"e4m3"/"e5m2")
    B_FMT: tl.constexpr = "e2m1",
    SCALE_TRANSPOSED: tl.constexpr = False,  # scales pre-transposed ([K/32,M]/[G,K/32,N]):
    #                                          load (BM,BK/32)/(BN,BK/32) directly
):
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    total_tiles: tl.int32 = 0
    for _g in range(G):
        m_g = (tl.load(out_offs_ptr + _g + 1) - tl.load(out_offs_ptr + _g)).to(tl.int32)
        total_tiles += tl.cdiv(m_g, BLOCK_SIZE_M) * num_pid_n

    tl.assume(stride_am > 0)
    tl.assume(stride_cm > 0)

    BK_A: tl.constexpr = BLOCK_SIZE_K // A_PACK  # A bytes per K-iter (fp4=K/2, fp8=K)
    BK_B: tl.constexpr = BLOCK_SIZE_K // B_PACK  # B bytes per K-iter
    BK_SCALE: tl.constexpr = BLOCK_SIZE_K // VEC  # scale entries per K-iter

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        # ── locate group (linear scan) ──
        group_idx: tl.int32 = 0
        tile_start: tl.int32 = 0
        cumsum: tl.int32 = 0
        for _g in range(G):
            m_g_i = (tl.load(out_offs_ptr + _g + 1) - tl.load(out_offs_ptr + _g)).to(tl.int32)
            tiles_g = tl.cdiv(m_g_i, BLOCK_SIZE_M) * num_pid_n
            new_cumsum = cumsum + tiles_g
            if global_tile_id >= new_cumsum:
                group_idx = _g + 1
                tile_start = new_cumsum
            cumsum = new_cumsum

        local_tile = global_tile_id - tile_start
        m_rd = tl.load(rd_offs_ptr + group_idx)  # int64 read base (A / A_scale)
        m_out = tl.load(out_offs_ptr + group_idx)  # int64 write base (C)
        M_g = (tl.load(out_offs_ptr + group_idx + 1) - m_out).to(tl.int32)
        tiles_m_g = tl.cdiv(M_g, BLOCK_SIZE_M)

        # ── swizzle ──
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m_g - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rk_a = tl.arange(0, BK_A)  # A bytes along K
        rk_b = tl.arange(0, BK_B)  # B bytes along K
        rks = tl.arange(0, BK_SCALE)  # scale entries
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        A_BASE = A + (m_rd + rm[:, None]) * stride_am + rk_a[None, :] * stride_ak
        B_BASE = B + group_idx.to(tl.int64) * stride_bg + rk_b[:, None] * stride_bk + rn[None, :] * stride_bn
        if SCALE_TRANSPOSED:
            # scales stored [K/32, M] / [G, K/32, N] -> a (BM, BK/32) / (BN, BK/32) tile loads
            # directly (M/N contiguous)
            AS_BASE = A_scale + (m_rd + rm[:, None]) * stride_asm + rks[None, :] * stride_ask
            BS_BASE = (
                B_scale
                + group_idx.to(tl.int64) * stride_bsg
                + rn[:, None] * stride_bsn
                + rks[None, :] * stride_bsk
            )
        else:
            AS_BASE = A_scale + rks[:, None] * stride_ask + (m_rd + rm[None, :]) * stride_asm
            BS_BASE = (
                B_scale
                + group_idx.to(tl.int64) * stride_bsg
                + rks[:, None] * stride_bsk
                + rn[None, :] * stride_bsn
            )

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        loop_k = K // BLOCK_SIZE_K
        for ki in range(0, loop_k):  # pylint: disable=unused-variable
            a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK_A)
            b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK_B, BN)
            if SCALE_TRANSPOSED:
                a_s = tl.load(AS_BASE)  # (BM, BK/32) directly
                b_s = tl.load(BS_BASE)  # (BN, BK/32) directly
            else:
                a_s = tl.trans(tl.load(AS_BASE))  # (BK/32, BM) -> (BM, BK/32)
                b_s = tl.trans(tl.load(BS_BASE))  # (BK/32, BN) -> (BN, BK/32)
            acc = tl.dot_scaled(a, a_s, A_FMT, b, b_s, B_FMT, acc)
            A_BASE += BK_A * stride_ak
            B_BASE += BK_B * stride_bk
            AS_BASE += BK_SCALE * stride_ask
            BS_BASE += BK_SCALE * stride_bsk

        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        C_ = C + (m_out + rm_s[:, None]) * stride_cm + rn_s[None, :] * stride_cn
        tl.store(C_, c, c_mask)


def _scale_strides(a_s, b_s, transposed):
    """(stride_asm, stride_ask, stride_bsg, stride_bsn, stride_bsk) for the persistent
    kernel. Plain scales are [M,K/32] / [G,N,K/32]; when ``transposed`` they are
    [K/32,M] / [G,K/32,N] so the kernel loads (BM/BN, BK/32) directly."""
    if transposed:
        return a_s.stride(1), a_s.stride(0), b_s.stride(0), b_s.stride(2), b_s.stride(1)
    return a_s.stride(0), a_s.stride(1), b_s.stride(0), b_s.stride(1), b_s.stride(2)


@_scoped_amd_knobs(is_tn=False)
def grouped_gemm_mxfp4_triton_kernel(
    a,
    a_scale,
    b,
    b_scale,
    group_offs,
    N,
    K,
    group_offs_out=None,
    out_dtype=torch.bfloat16,
    num_cu=None,
    scale_transposed=False,
    out=None,
):
    """A(total_M, K/2) @ B(G, N, K/2)^T -> C. FP4-packed data, e8m0 uint8 scales.

    group_offs:     read offsets along M for A / A_scale.
    group_offs_out: write offsets along M for C (defaults to group_offs).
    K is the logical contraction size (must be a multiple of 128).
    """
    if group_offs_out is None:
        group_offs_out = group_offs
    G = b.shape[0]
    c = out if out is not None else torch.empty((a.shape[0], N), dtype=out_dtype, device=a.device)
    a_s = a_scale.view(torch.uint8)
    b_s = b_scale.view(torch.uint8)
    a_u8 = a.view(torch.uint8)
    b_u8 = b.view(torch.uint8)
    stride_asm, stride_ask, stride_bsg, stride_bsn, stride_bsk = _scale_strides(
        a_s, b_s, scale_transposed
    )
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(a.device).multi_processor_count
    BM, BN = 256, 256
    m_alloc = a.shape[0]
    avg_m = max(m_alloc // max(G, 1), 1)
    tiles_n = (N + BN - 1) // BN
    GM = 8 if min((avg_m + BM - 1) // BM, tiles_n) < 16 else 4
    total_tiles = ((m_alloc + BM - 1) // BM + G) * tiles_n
    num_sms = min(total_tiles, cu)
    num_xcds = _num_xcds()
    chunk = 64 if num_sms >= num_xcds * 64 else 32

    # BLOCK_SIZE_K / num_warps / num_stages / waves_per_eu / matrix_instr_nonkdim /
    # kpack come from the @triton.autotune config; the grid and the host-chosen
    # tiles (BLOCK_M/N, GROUP_M, CHUNK, NUM_SMS) are passed here.
    _grouped_mxfp4_persistent_gemm_kernel[(num_sms,)](
        a_u8,
        b_u8,
        c,
        a_s,
        b_s,
        group_offs,
        group_offs_out,
        G,
        N,
        K,
        a_u8.stride(0),
        a_u8.stride(1),
        b_u8.stride(0),
        b_u8.stride(1),
        b_u8.stride(2),
        c.stride(0),
        c.stride(1),
        stride_asm,  # a_s is (total_M, K/32) plain, or (K/32, total_M) transposed
        stride_ask,
        stride_bsg,
        stride_bsn,  # b_s is (G, N, K/32) plain, or (G, K/32, N) transposed
        stride_bsk,
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        GROUP_SIZE_M=GM,
        NUM_SMS=num_sms,
        NUM_XCDS=num_xcds,
        CHUNK_SIZE=chunk,
        CACHE_MODIFIER=".ca",
        VEC=VEC_SIZE,
        A_PACK=2,  # fp4 A; passed explicitly so A_PACK/B_PACK bind into the autotune key
        B_PACK=2,
        SCALE_TRANSPOSED=scale_transposed,
    )
    return c


@_scoped_amd_knobs(is_tn=False)
def grouped_gemm_a8w4_triton_kernel(
    a,  # activation MXFP8 e4m3, (total_M, K) float8_e4m3fn
    a_scale,  # (total_M, K/32) uint8 e8m0
    b,  # weight MXFP4 e2m1, (G, N, K/2) uint8-packed
    b_scale,  # (G, N, K/32) uint8 e8m0
    group_offs,
    N,
    K,
    group_offs_out=None,
    out_dtype=torch.bfloat16,
    num_cu=None,
    scale_transposed=False,
    out=None,
):
    """a8w4 forward: C = A(e4m3) @ B(e2m1)^T, grouped along M (routed experts).

    Same persistent NT kernel as the FP4xFP4 path, but the A operand is MXFP8
    (1 byte/elem, K bytes/row) instead of packed MXFP4. Both operands carry E8M0
    (VEC_SIZE=32) scales along K; K is the logical contraction (multiple of 128).

    group_offs:     read offsets along M for A / A_scale.
    group_offs_out: write offsets along M for C (defaults to group_offs).
    """
    if group_offs_out is None:
        group_offs_out = group_offs
    G = b.shape[0]
    c = out if out is not None else torch.empty((a.shape[0], N), dtype=out_dtype, device=a.device)
    a_s = a_scale.view(torch.uint8)
    b_s = b_scale.view(torch.uint8)
    a_e4m3 = a.view(torch.float8_e4m3fn)  # e4m3 operand, unpacked (K bytes/row)
    b_u8 = b.view(torch.uint8)  # e2m1 packed (K/2 bytes/row)
    stride_asm, stride_ask, stride_bsg, stride_bsn, stride_bsk = _scale_strides(
        a_s, b_s, scale_transposed
    )
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(a.device).multi_processor_count
    BM, BN = 256, 256
    m_alloc = a.shape[0]
    avg_m = max(m_alloc // max(G, 1), 1)
    tiles_n = (N + BN - 1) // BN
    GM = 8 if min((avg_m + BM - 1) // BM, tiles_n) < 16 else 4
    total_tiles = ((m_alloc + BM - 1) // BM + G) * tiles_n
    num_sms = min(total_tiles, cu)
    num_xcds = _num_xcds()
    chunk = 64 if num_sms >= num_xcds * 64 else 32

    _grouped_mxfp4_persistent_gemm_kernel[(num_sms,)](
        a_e4m3,
        b_u8,
        c,
        a_s,
        b_s,
        group_offs,
        group_offs_out,
        G,
        N,
        K,
        a_e4m3.stride(0),
        a_e4m3.stride(1),  # stride_ak: 1 e4m3 byte per K element
        b_u8.stride(0),
        b_u8.stride(1),
        b_u8.stride(2),  # stride_bk: packed K/2 bytes
        c.stride(0),
        c.stride(1),
        stride_asm,
        stride_ask,
        stride_bsg,
        stride_bsn,
        stride_bsk,
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        GROUP_SIZE_M=GM,
        NUM_SMS=num_sms,
        NUM_XCDS=num_xcds,
        CHUNK_SIZE=chunk,
        CACHE_MODIFIER=".ca",
        VEC=VEC_SIZE,
        A_PACK=1,  # e4m3: 1 elem/byte -> K bytes per K-iter
        A_FMT="e4m3",
        B_PACK=2,  # e2m1: 2 elems/byte -> K/2 bytes
        B_FMT="e2m1",
        SCALE_TRANSPOSED=scale_transposed,
    )
    return c


# ###########################################################################
#  Variable-K backward (wgrad): C[g] = LHS[g] @ RHS[g]^T, reduction over M_g
#    LHS (OUT_M, M_total/2) fp4-packed, LHS_scale (OUT_M, M_total/32) e8m0
#    RHS (OUT_N, M_total/2) fp4-packed, RHS_scale (OUT_N, M_total/32) e8m0
#    C   (G, OUT_M, OUT_N)
#    go_pad: padded per-group offsets along M (each M_g a multiple of 128)
# ###########################################################################


@triton.autotune(
    configs=_VARK_TRITON_CONFIGS + _VARK_TRITON_CONFIGS_GFX1250,
    key=["OUT_M", "OUT_N", "G", "can256"],
    prune_configs_by={"early_config_prune": _prune_vark_by_pad},
    restore_value=["C"],
)
@triton.jit
def _grouped_mxfp4_variable_k_gemm_kernel(
    LHS,
    RHS,
    C,
    LHS_scale,
    RHS_scale,
    go_pad_ptr,
    G,
    OUT_M,
    OUT_N,
    can256,  # 1 if every padded group length is 256-divisible (autotune key only)  # pylint: disable=unused-argument
    stride_lm,
    stride_lk,  # along packed M bytes
    stride_rm,
    stride_rk,  # along packed M bytes
    stride_cg,
    stride_cm,
    stride_cn,
    stride_lsm,
    stride_lsk,
    stride_rsm,
    stride_rsk,
    BLOCK_SIZE_M: tl.constexpr,  # over OUT_M
    BLOCK_SIZE_N: tl.constexpr,  # over OUT_N
    BLOCK_SIZE_K: tl.constexpr,  # logical reduction over M_g
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,  # pylint: disable=redefined-outer-name
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    VEC: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group

    tl.assume(stride_lm > 0)
    tl.assume(stride_rm > 0)
    tl.assume(stride_cm > 0)

    BK_PACK: tl.constexpr = BLOCK_SIZE_K // 2
    BK_SCALE: tl.constexpr = BLOCK_SIZE_K // VEC

    for global_tile in range(pid, total_tiles, NUM_SMS):
        group_idx = global_tile // tiles_per_group
        local_tile = global_tile - group_idx * tiles_per_group

        num_pid_in_group = GROUP_SIZE_M * tiles_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        m_start = tl.load(go_pad_ptr + group_idx)  # int64 (logical M, multiple of 128)
        M_g = (tl.load(go_pad_ptr + group_idx + 1) - m_start).to(tl.int32)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BK_PACK)
        rks = tl.arange(0, BK_SCALE)
        rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # packed M offset = m_start // 2 (M_g multiple of 128 -> even)
        mp0 = (m_start // 2).to(tl.int64)
        L_BASE = LHS + rm[:, None] * stride_lm + (mp0 + rk[None, :]) * stride_lk
        R_BASE = RHS + (mp0 + rk[:, None]) * stride_rk + rn[None, :] * stride_rm
        sk0 = (m_start // VEC).to(tl.int32)
        LS_BASE = LHS_scale + (sk0 + rks[:, None]) * stride_lsk + rm[None, :] * stride_lsm
        RS_BASE = RHS_scale + (sk0 + rks[:, None]) * stride_rsk + rn[None, :] * stride_rsm

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        loop_k = M_g // BLOCK_SIZE_K  # padded -> no mask
        for _ in range(loop_k):
            l = tl.load(tl.multiple_of(L_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK/2)
            r = tl.load(tl.multiple_of(R_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK/2, BN)
            ls = tl.trans(tl.load(LS_BASE))  # (BK/32, BM) -> (BM, BK/32)
            rs = tl.trans(tl.load(RS_BASE))
            acc = tl.dot_scaled(l, ls, "e2m1", r, rs, "e2m1", acc)
            L_BASE += BK_PACK * stride_lk
            R_BASE += BK_PACK * stride_rk
            LS_BASE += BK_SCALE * stride_lsk
            RS_BASE += BK_SCALE * stride_rsk

        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        cmask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if ACCUMULATE:  # beta=1: fold into the existing buffer (e.g. main_grad)
            acc += tl.load(C_, mask=cmask, other=0.0).to(tl.float32)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, cmask)


@_scoped_amd_knobs(is_tn=True)
def grouped_gemm_mxfp4_variable_k_triton_kernel(
    lhs, lhs_scale, rhs, rhs_scale, go_pad, OUT_M, OUT_N, G,
    out_dtype=torch.bfloat16, num_cu=None, out=None, accumulate=False, can256=None,
):
    """C[g] (OUT_M, OUT_N) = lhs[:,g] @ rhs[:,g]^T.

    lhs (OUT_M, M_total/2) fp4-packed, rhs (OUT_N, M_total/2) fp4-packed.
    go_pad: padded per-group offsets along M (each M_g a multiple of 128).
    ``out`` (G, OUT_M, OUT_N): reuse this caller buffer instead of allocating; with
    ``accumulate=True`` the result is added into it (beta=1, e.g. main_grad).
    """
    if out is not None:
        assert tuple(out.shape) == (G, OUT_M, OUT_N), (
            f"out shape {tuple(out.shape)} != {(G, OUT_M, OUT_N)}"
        )
        assert out.device == lhs.device, f"out device {out.device} != operand device {lhs.device}"
        c = out
    else:
        assert not accumulate, "accumulate=True requires an existing out buffer"
        c = torch.empty((G, OUT_M, OUT_N), dtype=out_dtype, device=lhs.device)
    ls = lhs_scale.view(torch.uint8)
    rs = rhs_scale.view(torch.uint8)
    l_u8 = lhs.view(torch.uint8)
    r_u8 = rhs.view(torch.uint8)
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(lhs.device).multi_processor_count
    BM, BN = (128, 256) if get_device_compute_capability() == (12, 5) else (256, 128)
    tiles_m = (OUT_M + BM - 1) // BM
    tiles_n = (OUT_N + BN - 1) // BN
    GM = 8 if min(tiles_m, tiles_n) < 16 else 4
    total_tiles = G * tiles_m * tiles_n
    num_sms = min(total_tiles, cu)
    num_xcds = _num_xcds()
    chunk = 64 if num_sms >= num_xcds * 64 else 32

    # can256 (256-divisibility of every padded group length) is part of the
    # autotune key so a cached BLOCK_K=256 config is never reused on a shape that
    # can't take it. The op supplies it (no sync); fall back to a go_pad read here.
    if can256 is None:
        _lens = [b - a for a, b in zip(go_pad.tolist(), go_pad[1:].tolist())]
        can256 = 1 if all(n % 256 == 0 for n in _lens) else 0

    # BLOCK_SIZE_K / warps / stages / waves come from @triton.autotune; restore_value
    # on the kernel keeps the beta=1 accumulate buffer intact across benchmark reps.
    _grouped_mxfp4_variable_k_gemm_kernel[(num_sms,)](
        l_u8,
        r_u8,
        c,
        ls,
        rs,
        go_pad,
        G,
        OUT_M,
        OUT_N,
        can256,
        l_u8.stride(0),
        l_u8.stride(1),
        r_u8.stride(0),
        r_u8.stride(1),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        ls.stride(0),  # stride_lsm (OUT_M); ls is (OUT_M, M/32)
        ls.stride(1),  # stride_lsk (M/32 contiguous)
        rs.stride(0),  # stride_rsm (OUT_N); rs is (OUT_N, M/32)
        rs.stride(1),  # stride_rsk (M/32 contiguous)
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        GROUP_SIZE_M=GM,
        NUM_SMS=num_sms,
        NUM_XCDS=num_xcds,
        CHUNK_SIZE=chunk,
        CACHE_MODIFIER=".ca",
        VEC=VEC_SIZE,
        ACCUMULATE=accumulate,
    )
    return c
