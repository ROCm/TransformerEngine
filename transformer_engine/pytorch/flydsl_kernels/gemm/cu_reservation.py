# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# License for AMD contributions = MIT. See LICENSE for more information

"""CU reservation for FlyDSL GEMMs (NVTE_EXT_MARGIN_SM), as in TE's C++ GEMMs on ROCm.

NVTE_EXT_MARGIN_SM=N leaves N CUs to other kernels, typically communication: GEMM kernels launch on
a stream limited to the device's first CUs - N CUs (hipExtStreamCreateWithCUMask), which waits for
the current stream's work so far and which the current stream waits for in turn, like the service
stream of the C++ GEMM (rocm_gemm.cu). Only the launches move: tensors are allocated and prepared
on the current stream, so the caching allocator keeps them in its pool. While a CUDA graph is being
captured, GEMMs stay on the current stream (a CU mask belongs to the stream's queue, which graph
replay does not use).
"""

import contextlib
import ctypes
import functools
import os
import threading
import warnings

import torch

_local = threading.local()
_warned = set()


def _warn_once(message):
    if message not in _warned:
        _warned.add(message)
        warnings.warn(message, stacklevel=3)


@functools.lru_cache(maxsize=None)
def device_cus(device: int) -> int:
    """The device's CU count."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def reserved_cus(device: int) -> int:
    """The CUs a GEMM may use under NVTE_EXT_MARGIN_SM, or 0 if it may use all of them."""
    margin = os.environ.get("NVTE_EXT_MARGIN_SM")
    if not margin:
        return 0
    total = device_cus(device)
    cus = total - int(margin)
    if cus in (total, 0):
        return 0
    if not 0 < cus < total:
        _warn_once(f"NVTE_EXT_MARGIN_SM={margin} leaves {cus} of {total} CUs; ignored")
        return 0
    if torch.cuda.is_current_stream_capturing():
        _warn_once("NVTE_EXT_MARGIN_SM is ignored for GEMMs captured in a CUDA graph")
        return 0
    return cus


@functools.lru_cache(maxsize=None)
def _create_stream_with_cu_mask():
    # The HIP runtime PyTorch uses: a separately loaded copy would not know its streams.
    with open("/proc/self/maps", encoding="utf-8") as maps:
        path = next((line.split()[-1] for line in maps if "libamdhip64.so" in line), None)
    if path is None:
        raise RuntimeError(
            "CU reservation needs the HIP runtime (libamdhip64), which is not loaded"
        )
    create = ctypes.CDLL(path).hipExtStreamCreateWithCUMask
    create.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    create.restype = ctypes.c_int
    return create


class _ServiceStream:
    """A stream limited to a device's first `cus` CUs and the events that order it."""

    def __init__(self, device: int, cus: int):
        words = (cus + 31) // 32
        mask = (ctypes.c_uint32 * words)(*([0xFFFFFFFF] * words))
        if cus % 32:
            mask[words - 1] = (1 << (cus % 32)) - 1
        handle = ctypes.c_void_p()
        with torch.cuda.device(device):
            err = _create_stream_with_cu_mask()(ctypes.byref(handle), words, mask)
        if err:
            raise RuntimeError(f"hipExtStreamCreateWithCUMask failed with HIP error {err}")
        self.stream = torch.cuda.ExternalStream(handle.value, device=device)
        self.start = torch.cuda.Event()
        self.end = torch.cuda.Event()


@contextlib.contextmanager
def reserved_stream(device: int, cus: int):
    """Yield a stream limited to the device's first `cus` CUs that runs after the current stream's
    work so far and before its work to come."""
    streams = _local.__dict__.setdefault("streams", {})
    service = streams.get((device, cus))
    if service is None:
        service = streams[(device, cus)] = _ServiceStream(device, cus)
    current = torch.cuda.current_stream(device)
    service.start.record(current)
    service.stream.wait_event(service.start)
    try:
        yield service.stream
    finally:
        service.end.record(service.stream)
        current.wait_event(service.end)


@contextlib.contextmanager
def gemm_stream(stream=None, device=None):
    """Yield the stream to launch a GEMM kernel on: `stream` if given, otherwise the current stream
    or, while NVTE_EXT_MARGIN_SM reserves CUs, reserved_stream()."""
    if stream is not None:
        yield stream
        return
    current = torch.cuda.current_stream(device)
    cus = reserved_cus(current.device_index)
    if not cus:
        yield current
        return
    with reserved_stream(current.device_index, cus) as service:
        yield service
