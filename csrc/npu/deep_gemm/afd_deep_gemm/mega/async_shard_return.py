# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""AICPU gates CCU reads from three peers on a stream per slot."""

import ctypes as c
from pathlib import Path

import torch

from .async_mega import ATTENTION, SLOTS, AsyncMegaBuffer


class ReturnService:
    def __init__(self, buf: AsyncMegaBuffer, names: list[str]):
        path = (
            Path(__file__).resolve().parents[2]
            / "build"
            / "return-ccu"
            / "libdg_shard_return.so"
        )
        self.lib = c.CDLL(str(path))
        initialize = self.lib.DgOpenCcu
        initialize.argtypes = [
            c.POINTER(c.c_void_p),
            c.c_char_p,
            c.c_uint32,
            c.POINTER(c.c_char_p),
            c.POINTER(c.c_void_p),
        ]
        self.lib.DgPost.argtypes = [
            c.c_void_p,
            c.c_uint32,
            c.c_uint64,
            c.c_void_p,
            c.c_uint32,
            c.c_uint32,
        ]
        self.lib.DgClose.argtypes = [c.c_void_p]
        self.lib.DgClose.restype = None
        self.ctx = c.c_void_p()
        self.streams = [torch.npu.Stream() for _ in range(SLOTS)]
        assert len(names) == 1
        domains = (c.c_char_p * len(names))(*(name.encode() for name in names))
        args = buf.endpoint.return_args(0, 10, 45)
        handles = (c.c_void_p * SLOTS)(*(s.npu_stream for s in self.streams))
        rc = initialize(
            c.byref(self.ctx), args, buf.rank, domains, handles
        )
        if rc:
            raise RuntimeError(f"ShardReturn setup failed {rc}")

    def post(self, slot: int, tag: int) -> None:
        stream = self.streams[slot]
        rc = self.lib.DgPost(
            self.ctx, slot, tag, stream.npu_stream, self.poll_us, self.timeout_s
        )
        if rc:
            raise RuntimeError(f"ShardReturn post failed {rc}")

    def synchronize(self) -> None:
        for stream in self.streams:
            stream.synchronize()

    def close(self) -> None:
        self.lib.DgClose(self.ctx)
        self.ctx = c.c_void_p()


def async_shard_return(
    buffer: AsyncMegaBuffer, *, jobs: int = 0, poll_us: int = 10, timeout_s: int = 45
) -> None:
    """Arm source-side returns. Send supplies the exact slot, tag and size.

    Each ticket queues an AICPU wait, CCU READs and
    an AICPU ready store. jobs=0 leaves the service armed until finish().
    """
    buffer.check_active()
    if buffer.rank >= ATTENTION or buffer.return_stream is not None:
        raise RuntimeError("Only one ShardReturn service per A endpoint")
    if not 0 <= jobs < 2**32 or not 0 <= poll_us <= 10000 or not 1 <= timeout_s <= 300:
        raise ValueError("Invalid return service limits")
    service = buffer.return_service
    service.poll_us = poll_us
    service.timeout_s = timeout_s
    buffer.return_stream = service
    buffer.return_limit = jobs
    buffer.return_issued = 0
