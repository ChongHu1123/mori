# SPDX-License-Identifier: MIT
"""Linux/ROCm host-proxy provider. No model or framework ownership."""

import ctypes as C
from contextlib import ExitStack

import torch
import triton
import triton.language as tl
from mori.umbp_sparse.mapped import device_pointer
from mori.umbp_sparse.mflash_window import MFlashWindow

from .native import NativeQueue, Sample, library
from .placement import PAGE, Layout
from .segments import DirectFile, Segments

hip = C.CDLL("libamdhip64.so")
hip.hipLaunchHostFunc.argtypes = [C.c_void_p] * 3


@triton.jit
def _commit(src, status, slots, count, out, error, N: tl.constexpr):
    j = tl.program_id(0)
    stat = tl.load(status.to(tl.pointer_type(tl.int32)))
    if stat != 0:
        if j == 0:
            tl.atomic_or(error, 1)
        return
    if j >= tl.load(count):
        return
    page = tl.load(slots + j)
    if (page < 0) | (page >= N):
        tl.atomic_or(error, 2)
        return
    x = tl.arange(0, 1024)
    v = tl.load(src.to(tl.pointer_type(tl.int32)) + j * 1024 + x)
    tl.store(out.to(tl.pointer_type(tl.int32)) + page * 1024 + x, v)


class _Binding:
    def __init__(self, writer, src, sample):
        self.writer = writer
        self.src = src
        self.device = torch.device("cuda", torch.cuda.current_device())
        n = self.capacity = writer.layout.pages
        self.ids = torch.empty(n, dtype=torch.int32, pin_memory=True)
        self.size = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        raw = torch.empty((n + 1) * PAGE, dtype=torch.uint8, pin_memory=True)
        pad = (-raw.data_ptr()) % PAGE
        self.data = raw[pad : pad + n * PAGE].view(-1, PAGE)
        self.addr = device_pointer(self.data)
        self.status_addr = device_pointer(self.status)
        self.queue = NativeQueue(
            writer,
            src,
            sample,
            self.ids.numpy(),
            self.size.numpy(),
            self.status.numpy(),
            self.data.numpy(),
        )

    def publish(self, blocks):
        if len(blocks) != 1:
            raise ValueError("requires one request")
        self.writer.publish(self.src, blocks[0])

    def issue(self, ids, count):
        self.ids.copy_(ids, non_blocking=True)
        self.size.copy_(count, non_blocking=True)
        if hip.hipLaunchHostFunc(
            torch.cuda.current_stream().cuda_stream,
            C.cast(library().planner_read, C.c_void_p),
            self.queue.handle,
        ):
            raise RuntimeError("host node registration failed")

    def finish(self, out, errors):
        _commit[(self.capacity,)](
            self.addr, self.status_addr, self.keys, self.num, out, errors, self.capacity
        )

    def close(self):
        self.queue.close()


class FileOwner:
    """One stable mapping, one bounded writer and one optional reservoir per worker."""

    def __init__(self, options, sources, pages, directory, groups=None):
        self.bindings = {}
        layout = Layout(options, sources, pages, groups)
        with ExitStack() as stack:
            sink = DirectFile(directory, layout.total)
            stack.callback(sink.close)
            self.writer = Segments(layout, sink)
            stack.callback(self.writer.close)
            self.sample = Sample(options)
            stack.callback(self.sample.close)
            self.resources = stack.pop_all()

    def factory(self, src):
        if not 0 <= src < self.writer.layout.sources:
            raise ValueError("unknown binding")

        def bind(destination, history):
            if (
                src in self.bindings
                or len(destination) != 1
                or history != self.writer.layout.pages
            ):
                raise ValueError("expected one independent B1 window")
            q = _Binding(self.writer, src, self.sample)
            self.resources.callback(q.close)
            self.bindings[src] = q
            window = MFlashWindow(destination, history, q)
            q.keys, q.num = window.slots, window.count
            return window

        return bind

    def begin(self):
        if len(self.bindings) != self.writer.layout.sources:
            raise RuntimeError("incomplete provider coverage")
        self.writer.begin()

    def drained(self, misses):
        actual = sum(b.queue.count() for b in self.bindings.values())
        if actual != misses:
            raise RuntimeError("compact miss count and AIO traffic differ")
        seen, samples = self.sample.drain()
        report = self.writer.drained(self.writer.generation, samples)
        report.update(
            observed_batches=seen,
            sampled_batches=0 if samples is None else len(samples),
            sample_bytes=0 if samples is None else self.sample.data.nbytes,
        )
        return report

    def close(self):
        self.resources.close()
        self.bindings.clear()
