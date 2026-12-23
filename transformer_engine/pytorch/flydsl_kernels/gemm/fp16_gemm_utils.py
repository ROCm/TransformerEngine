# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted by AMD from the FlyDSL project's GEMM utility helpers.
"""Byte-level staging helpers for the four-wave GEMM kernels.

These loaders and swizzle helpers operate on flat byte views and carry no dtype
label, so the half-precision (FP16/BF16) and FP32 cores all share them; each
core selects its own MFMA opcode. The module keeps its historical
``fp16_gemm_utils`` filename.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm, rocdl as _rocdl, vector
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

# Dtype-independent primitives live in the shared module; re-export them so the
# GEMM kernels can keep importing them from this per-dtype module unchanged.
from .gemm_common_utils import (
    barrier,
    cdiv,
    ceildiv,
    compute_global_swizzle,
    divmod,
    encode_waitcnt,
    min,
    pack_i32x4_i32x8,
    swizzle_128,
    xcd_swizzle,
)


def make_byte_buffer_tensor(arg):
    """Create a BufferDesc directly from the wrapper-provided tensor.

    Dtype-independent: the operand is consumed as a flat byte view, so FP16,
    BF16, and FP32 all share this maker.
    """
    return fx.rocdl.make_buffer_tensor(arg, max_size=False)


def swizzle_tr(row, col_in_bytes):
    """XOR swizzle of a transpose-read [K64, X64] slice (128-byte rows); self-inverse.

    Returns (row, swizzled byte column): the 32-byte column chunk is XORed with row bits 1
    and 3. Each LDS cycle of a ``ds_read_b64_tr_b16`` serves rows k..k+3 and k+8..k+11, 32
    bytes each; with 64 4-byte banks, rows k and k+2 (and k+8, k+10) would otherwise hit the
    same banks. Bits 0 and 2 are left out, so rows k+1 (the other 128 bytes of the banks) and
    k+4 (the second read of the pair) keep the chunk: row k+4 sits at a constant 0x200 offset.
    """
    key = (row // 2) % 2 + ((row // 8) % 2) * 2
    return row, col_in_bytes ^ (key * 32)


def compute_global_transpose_swizzle(
    lane_id,
    wave_id,
    leading_dim_bytes,
    n_rounds,
):
    """Offsets for a K-major 16-bit source staged for ``ds_read_b64_tr_b16``.

    One 128-row output half-page is represented in LDS as two independent
    swizzled ``[K64, X64]`` slices. Each slice is 64 rows by 128 bytes, so the
    complete half-page remains 16 KiB and preserves the existing four-pass
    16-byte/thread DMA cadence.

    The returned offsets are relative to the source tile base:
      ``source[k, x_base]`` for a contiguous K-major 16-bit matrix.
    """
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        linear_row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
        col_bytes = (lane_id % 8) * 16

        slice_idx = linear_row // 64
        physical_k = linear_row % 64

        # XOR swizzle is self-inverse for this layout. Map the physical LDS
        # chunk back to its logical K/X-byte source coordinate.
        logical_k, logical_x_bytes = swizzle_tr(physical_k, col_bytes)
        offsets.append(logical_k * leading_dim_bytes + slice_idx * 64 * 2 + logical_x_bytes)
    return offsets


class G2SLoader:
    """Issue native 16-byte BufferDesc-to-LDS copies."""

    def __init__(self, gl_src, gl_offsets, n_load_steps, lds_dtype, wave_id):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        # readfirstlane keeps the LDS destination (M0) scalar and loop-invariant.
        self.wave_id = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(wave_id)))
        self.n_waves = fx.block_dim.x // 64

    def _lds_dst_at(self, lds_dst, step):
        step_off = self.wave_id * 1024 + step * (self.n_waves * 1024)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        lds_ptr = fx.inttoptr(
            self.LdsPtr_t,
            base_i32 + fx.Int32(step_off),
        )
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, byte_offset):
        for step in range_constexpr(self.n_load_steps):
            src = fx.slice(
                self.gl_src,
                (None, fx.Int32(self.gl_offsets[step])),
            )
            fx.copy(
                self.g2lds_atom,
                src,
                self._lds_dst_at(lds_dst, step),
                soffset=fx.Int32(byte_offset),
            )

    def load_one(self, lds_dst, byte_offset, step):
        src = fx.slice(
            self.gl_src,
            (None, fx.Int32(self.gl_offsets[step])),
        )
        fx.copy(
            self.g2lds_atom,
            src,
            self._lds_dst_at(lds_dst, step),
            soffset=fx.Int32(byte_offset),
        )


class S2RLoader:
    """LDS readers used to assemble 16-bit K64 fragments."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _vec_load_16bytes(self, lds_src, offset):
        ptr_off = fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset))
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        return fx.make_view(i8_iter, fx.make_layout(16, 1)).load()

    def load_one(self, lds_src, lds_offset):
        return self._vec_load_16bytes(
            lds_src,
            lds_offset,
        ).bitcast(fx.Int32)

    def _ds_read_b64_tr_b16(
        self,
        lds_src,
        byte_offset,
        immediate_offset=0,
    ):
        """Issue one gfx950 ``ds_read_b64_tr_b16`` and return i32x2."""
        # The DS instruction offset is an unsigned 16-bit byte count.
        if not 0 <= immediate_offset < 0x10000 or immediate_offset % 8:
            raise ValueError(
                "ds_read_b64_tr_b16 supports 8-byte aligned immediate offsets below 0x10000, "
                f"got {immediate_offset:#x}"
            )
        # The ROCDL intrinsic (not inline asm) lets LLVM see the LDS read, so the waitcnt
        # inserter orders every use of the result after the data lands. The pointer is derived
        # from the LDS buffer (no inttoptr), so LLVM can tell the read from in-flight DMA writes to
        # other buffers and does not wait for them. The immediate offset is a constant GEP, which
        # LLVM folds into the instruction's offset field.
        ptr = fx.to_llvm_ptr(fx.add_offset(lds_src.ptr, fx.make_int_tuple(byte_offset)))
        ptr_type = ptr.type
        if immediate_offset:
            i8 = ir.IntegerType.get_signless(8)
            ptr = _llvm.GEPOp(ptr_type, ptr, [], [immediate_offset], i8, None).result
        raw_type = ir.VectorType.get([4], ir.IntegerType.get_signless(16))
        raw = _rocdl.ds_read_tr16_b64(raw_type, ptr)
        i32x2 = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
        return Vec(vector.BitCastOp(i32x2, raw).result, (2,), fx.Int32)

    def load_one_transpose(
        self,
        lds_src,
        first_byte_offset,
        second_byte_offset,
        immediate_offset=0,
    ):
        """Return one i32x4 K32 16-bit fragment from two transpose reads."""
        lo = self._ds_read_b64_tr_b16(
            lds_src,
            first_byte_offset,
            immediate_offset,
        )
        hi = self._ds_read_b64_tr_b16(
            lds_src,
            second_byte_offset,
            immediate_offset,
        )
        return lo.shuffle(hi, [0, 1, 2, 3])
