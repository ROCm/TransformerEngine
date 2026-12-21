# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted by AMD from the FlyDSL project's GEMM utility helpers.
"""Dtype-independent primitives shared by the FlyDSL GEMM kernels.

These helpers carry no dtype specialization, so the per-dtype utils modules
(``fp16_gemm_utils`` / ``fp8_gemm_utils``) re-export them instead of keeping
private copies. Anything that varies by element type (global-swizzle layouts,
G2S/S2R loaders, buffer-tensor makers) stays in the per-dtype modules.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from .exceptions import FlyDSLUnsupportedError


def scf_for_i32(start, stop, *, init):
    """``range(start, stop, init=init)`` with an i32 IV, keeping loop control on the SALU."""
    i32 = lambda v: as_ir_value(fx.Int32(v))  # noqa: E731
    for_op = scf.ForOp(i32(start), i32(stop), i32(1), [as_ir_value(v) for v in init])
    with ir.InsertionPoint(for_op.body):
        yield for_op.induction_variable, list(for_op.inner_iter_args)


def opaque_lane_values(values, bounds):
    """Pass each value through an empty asm (blocks LICM), masked to its power-of-two bound."""
    out = []
    for v, bound in zip(values, bounds):
        assert bound & (bound - 1) == 0, f"bound must be a power of two, got {bound}"
        op = llvm.InlineAsmOp(T.i32, [as_ir_value(fx.Int32(v))], "", "=v,0", has_side_effects=True)
        out.append(fx.Int32(op.results[0]) & (bound - 1))
    return out


class LoopLaneRoots:
    """Per-lane LDS roots carried opaquely through the K loop so LLVM cannot hoist addresses."""

    def __init__(self, roots, bounds, carried):
        self.roots, self.bounds, self.carried = tuple(roots), tuple(bounds), tuple(carried)
        assert len(self.roots) == len(self.bounds) == len(self.carried)

    def _rebuild(self, values):
        it = iter(values)
        out = []
        for root, carried in zip(self.roots, self.carried):
            if carried:
                v = next(it)
                out.append(fx.Int32(v) if isinstance(root, fx.Int32) else fx.Index(v))
            else:
                out.append(root)
        return tuple(out)

    def init(self):
        return [fx.Int32(r) for r, c in zip(self.roots, self.carried) if c]

    def enter(self, state):
        """iter_args -> (roots for the body, values to yield)."""
        bounds = [b for b, c in zip(self.bounds, self.carried) if c]
        values = opaque_lane_values(state, bounds)
        return self._rebuild(values), values

    def exit(self, results):
        return self._rebuild(results)


def require_block_tiling(m, n, k, *, block_m, block_n, block_k, label, min_k_tiles=4):
    """Validate the host-side M/N/K tiling contract shared by every GEMM core.

    ``label`` is the human-readable kernel identifier used in the error text
    (e.g. ``"FP16 GEMM"`` or ``"MXFP8 TN GEMM"``). Raises
    ``FlyDSLUnsupportedError`` so callers fall back to the default backend on
    unsupported shapes. Returns the number of K tiles.
    """
    if m % block_m != 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL {label} requires M to be a multiple of {block_m}, got M={m}"
        )
    if n % block_n != 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL {label} requires N to be a multiple of {block_n}, got N={n}"
        )
    if k % block_k != 0:
        raise FlyDSLUnsupportedError(
            f"FlyDSL {label} requires K to be a multiple of {block_k}, got K={k}"
        )
    num_k_tiles = k // block_k
    if num_k_tiles < min_k_tiles:
        raise FlyDSLUnsupportedError(
            f"FlyDSL {label} requires at least {min_k_tiles} K{block_k} tiles, "
            f"got K={k} ({num_k_tiles} tiles)"
        )
    return num_k_tiles


# FlyDSL packs flat operand byte views into an int32 launch signature, so any
# single operand of >= 2 GiB overflows the 'i' pack format at launch. Guard for
# it up front so oversized shapes fall back to the default backend instead of
# aborting with an unrecoverable struct.error.
_MAX_LAUNCH_BYTES = 2**31 - 1


def require_launch_size(label, *tensors):
    """Reject operands whose byte size exceeds the int32 launch-argument limit.

    ``tensors`` is an iterable of ``(name, tensor)`` pairs. Raises
    ``FlyDSLUnsupportedError`` (so ``general_gemm`` falls back to the C++
    backend) for the first operand at or above ``_MAX_LAUNCH_BYTES``; skips
    ``None`` tensors (e.g. an absent bias/aux).
    """
    for name, t in tensors:
        if t is None:
            continue
        nbytes = t.numel() * t.element_size()
        if nbytes > _MAX_LAUNCH_BYTES:
            raise FlyDSLUnsupportedError(
                f"FlyDSL {label} operand {name} is {nbytes} bytes, which exceeds "
                f"the int32 launch-argument limit of {_MAX_LAUNCH_BYTES}"
            )


# Compiled launchers by variant (see launch_compiled).
_COMPILED_LAUNCHES = {}


def _launch_arg_variant(arg):
    if isinstance(arg, torch.Tensor):
        strides = arg.stride()
        return arg.dtype, arg.device, len(strides), strides.index(1) if 1 in strides else -1
    return type(arg)


def launch_compiled(launcher, key, *args):
    """Launch the ``@flyc.jit`` function ``launcher`` with the positional ``args``, compiled once
    per variant.

    flydsl 0.5 traces a ``@flyc.jit`` function on every direct call, even when its kernel is
    cached (about 0.4 s per gfx1250 MXFP4 GEMM); only a ``flyc.compile`` result skips that. A
    variant is the launcher, ``key`` (whatever else its code depends on, such as its constexpr
    arguments, which a compiled launcher ignores) and each argument's type, or a tensor's dtype,
    device, rank and stride-1 dimension: flydsl compiles torch tensors with dynamic shapes and
    strides, so one compile serves every shape, as flydsl's own cache does. The compiling call
    launches the kernel too.

    Returns the compiled launcher (None in flydsl's compile-only mode), which a caller that has
    checked its arguments' variant itself may call directly with the same kinds of arguments.
    """
    variant = (launcher, key, *map(_launch_arg_variant, args))
    compiled = _COMPILED_LAUNCHES.get(variant)
    if compiled is not None:
        compiled(*args)
        return compiled
    compiled = flyc.compile(launcher, *args)
    if compiled is not None:  # None in flydsl's compile-only mode
        _COMPILED_LAUNCHES[variant] = compiled
    return compiled


# One zeroed 1-element tensor per (dtype, device), by dummy_buffer.
_DUMMY_BUFFERS = {}


def dummy_buffer(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A zeroed 1-element tensor for a kernel's unused optional operand (bias or aux).

    The kernels read bias and write aux only in the epilogues that use them, so one tensor per
    dtype and device can stand in for every call, saving an allocation and a fill kernel per
    GEMM. While a CUDA graph is being captured a new tensor is returned instead: caching one
    allocated in the graph's private pool would tie it to that graph.
    """
    key = (dtype, device)
    buf = _DUMMY_BUFFERS.get(key)
    if buf is None:
        buf = torch.zeros(1, dtype=dtype, device=device)
        if torch.cuda.is_current_stream_capturing():
            return buf
        _DUMMY_BUFFERS[key] = buf
    return buf


def cdiv(numer: int, denom: int) -> int:
    return (numer + denom - 1) // denom


ceildiv = cdiv


def divmod(a, b):  # pylint: disable=redefined-builtin
    """Integer divmod that works on DSL values (e.g. ``Int32``).

    The builtin ``divmod`` rejects DSL scalar types, so this uses the overloaded
    ``//`` / ``%`` operators to emit the corresponding ops.
    """
    return (a // b, a % b)


def min(a, b):  # pylint: disable=redefined-builtin
    return arith.select(a < b, a, b)


def encode_waitcnt(vmcnt=63, lgkmcnt=15):
    """Encode the CDNA4/gfx950 ``S_WAITCNT`` SIMM16 operand.

    ``rocdl.s_waitcnt`` accepts the raw 16-bit immediate operand of the
    32-bit ``S_WAITCNT`` ISA instruction. On CDNA4, that SIMM16 field is:

        SIMM16[3:0]   = vmcnt[3:0]
        SIMM16[6:4]   = expcnt[2:0]
        SIMM16[11:8]  = lgkmcnt[3:0]
        SIMM16[15:14] = vmcnt[5:4]

    ``vmcnt`` is therefore one six-bit counter split across two noncontiguous
    fields; bits [5:4] are placed in SIMM16[15:14], while bits [3:0] remain
    in SIMM16[3:0].

    A wait-counter field set to its maximum representable value is effectively
    unconstrained: the instruction does not wait on that counter. This helper
    always encodes ``expcnt=7`` and defaults to ``vmcnt=63`` and ``lgkmcnt=15``,
    so callers specify only the counters on which they intend to wait.

    For example, ``encode_waitcnt(lgkmcnt=0)`` returns ``0xC07F``, which the
    assembler renders as ``s_waitcnt lgkmcnt(0)``.
    See: https://llvm.org/docs/AMDGPU/gfx9_waitcnt.html
    """
    if not 0 <= vmcnt <= 63:
        raise ValueError(f"vmcnt must be in [0, 63], got {vmcnt}")
    if not 0 <= lgkmcnt <= 15:
        raise ValueError(f"lgkmcnt must be in [0, 15], got {lgkmcnt}")

    return (
        (7 << 4)  # expcnt=7 -> SIMM16[6:4] (unconstrained)
        | (vmcnt & 0x0F)  # vmcnt[3:0] -> SIMM16[3:0]
        | ((lgkmcnt & 0x0F) << 8)  # lgkmcnt[3:0] -> SIMM16[11:8]
        | ((vmcnt & 0x30) << 10)  # vmcnt[5:4] -> SIMM16[15:14]
    )


# Keep the documented gfx950 encoding invariant executable and import-time cheap.
assert encode_waitcnt(lgkmcnt=0) == 0xC07F


def barrier(vmcnt=63, lgkmcnt=15):
    if vmcnt != 63 or lgkmcnt != 15:
        rocdl.s_waitcnt(encode_waitcnt(vmcnt=vmcnt, lgkmcnt=lgkmcnt))
    rocdl.s_barrier()


# Swizzle assumes gfx950 in SPX mode (full 8-XCD config).
def xcd_swizzle(num_pid_m, num_pid_n):
    NUM_XCDS = 8
    WGM = 4
    NUM_CUS = 32 * NUM_XCDS
    SWIZZLE_THRESHOLD = 4 * NUM_CUS

    wgid = fx.block_idx.x
    num_wg = num_pid_m * num_pid_n

    # Simple row-major path.
    simple_m, simple_n = divmod(wgid, num_pid_n)

    # XCD-remapped grouped-M path.
    intra_xcd, xcd = divmod(wgid, NUM_XCDS)
    wgid_remap = xcd * (num_wg // NUM_XCDS) + intra_xcd
    num_wgid_in_group = WGM * num_pid_n
    group_id, intra_group = divmod(wgid_remap, num_wgid_in_group)
    first_pid_m = group_id * WGM
    group_size_m = min(num_pid_m - first_pid_m, WGM)
    pid_n, intra_group_m = divmod(intra_group, group_size_m)
    pid_m = first_pid_m + intra_group_m

    use_simple = (num_wg < SWIZZLE_THRESHOLD) | (num_wg % NUM_XCDS != 0)
    return (
        arith.select(use_simple, simple_m, pid_m),
        arith.select(use_simple, simple_n, pid_n),
    )


# XOR swizzle over a 128-wide tile: col ^= ((row//2) % 8) * 16, row unchanged.
# Equivalent to CuTe Swizzle<B=3, M=4, S=4> (vec=16, perPhase=2, maxPhase=8).
# Callers must keep col < 128 so the XOR stays within the row. Self-inverse, so
# the same call is used on both the LDS store (via compute_global_swizzle) and
# the MFMA-feeding LDS read (S2RLoader). ``col_in_bytes`` is a byte coordinate.
def swizzle_128(row, col_in_bytes):
    """HK 128-byte row XOR swizzle; ``col_in_bytes`` is a byte coordinate."""
    offset = row * 128 + col_in_bytes
    swizzle = ((offset % (16 * 128)) >> 8) << 4
    swizzled_offset = offset ^ swizzle
    return swizzled_offset // 128, swizzled_offset % 128


def pack_i32x4_i32x8(lo, hi):
    # Pack two i32x4 as one i32x8
    return lo.shuffle(hi, list(range(8)))


# Returns, for one lane (lane_id, wave_id), a list of n_rounds swizzled flat
# global offsets indexed by DMA pass: offsets[step] = r*row_stride + c where
# (r, c) = swizzle_128(row, col). Each is the static per-thread/per-pass source
# of one 16-byte load; the dynamic K-tile base is added later as soffset.
# ``row_stride`` is the global row stride in element units matching the operand
# view (a byte stride for the flat-byte 16-bit/FP32 cores, an element stride for
# the FP8 cores), not the 128-wide tile width. Dtype-independent: the swizzle
# operates on a flat 16-byte-per-lane staging layout shared by every core.
#
# ``preshuffled=True`` selects the AITER preshuffled operand layout, in which the
# source tile is already permuted into the MFMA-friendly order, so the offsets
# are computed directly instead of via ``swizzle_128``.
def compute_global_swizzle(lane_id, wave_id, row_stride, n_rounds, preshuffled=False):
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (row_stride * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id % 8) * 16
            r, c = swizzle_128(row, col)
            offsets.append(r * row_stride + c)
    return offsets
