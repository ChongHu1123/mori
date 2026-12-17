# SPDX-License-Identifier: MIT
"""Bounded native I/O and sampling. Loaded only by the enabled Linux provider."""

import ctypes as C
from functools import lru_cache

import numpy as np

from .placement import PAGE


@lru_cache
def library():
    from . import _aio

    lib = C.CDLL(_aio.__file__, use_errno=True)
    v, i = C.c_void_p, C.c_int
    for name, args, ret in [
        ("sample", [v, i, i, C.c_uint32], v),
        ("drain", [v], C.c_uint64),
        ("delete", [v], None),
        ("create", [i] * 4 + [v] * 7, v),
        ("read", [v], None),
        ("count", [v], C.c_int64),
        ("destroy", [v], i),
    ]:
        f = getattr(lib, "planner_" + name)
        f.argtypes = args
        f.restype = ret
    return lib


class Sample:
    def __init__(self, opt):
        self.handle = None
        self.data = None
        if opt.mode == "auto":
            self.data = np.empty((opt.sample_batches, opt.sample_pages), dtype=np.int32)
            self.handle = library().planner_sample(
                self.data.ctypes.data, *self.data.shape, opt.seed
            )
            if not self.handle:
                raise MemoryError("reservoir allocation")

    def drain(self):
        if not self.handle:
            return 0, None
        seen = library().planner_drain(self.handle)
        return seen, self.data[: min(seen, len(self.data))]

    def close(self):
        if self.handle:
            library().planner_delete(self.handle)
            self.handle = None


class NativeQueue:
    """Synchronous on the HIP callback thread. Caller must drain before close."""

    def __init__(self, writer, source, sample, ids, size, status, data):
        self.writer = writer
        self.sample = sample
        self.keepalive = (ids, size, status, data)
        n = writer.layout.pages
        if not 0 <= source < writer.layout.sources:
            raise ValueError("source")
        for arr, shape, dtype in (
            (ids, (n,), np.int32),
            (size, (1,), np.int32),
            (status, (1,), np.int32),
            (data, (n, PAGE), np.uint8),
        ):
            if (
                arr.shape != shape
                or arr.dtype != dtype
                or not arr.flags.c_contiguous
                or not arr.flags.writeable
            ):
                raise ValueError("invalid queue buffer")
        self.handle = library().planner_create(
            writer.sink.fd,
            writer.layout.total,
            source * n,
            n,
            writer.table.ctypes.data,
            writer.ready.ctypes.data,
            ids.ctypes.data,
            size.ctypes.data,
            status.ctypes.data,
            data.ctypes.data,
            sample.handle,
        )
        if not self.handle:
            raise OSError(C.get_errno(), "unable to create direct AIO queue")

    def count(self):
        if not self.handle:
            raise RuntimeError("queue closed")
        value = library().planner_count(self.handle)
        if value < 0:
            raise OSError("read failed, discard cohort")
        return value

    def close(self):
        if self.handle:
            if library().planner_destroy(self.handle):
                raise OSError("queue still in use")
            self.handle = None
