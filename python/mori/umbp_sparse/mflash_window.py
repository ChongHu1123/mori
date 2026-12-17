# SPDX-License-Identifier: MIT
# Copyright Advanced Micro Devices, Inc.
"""Single-flight device queue binding. No file or drive addresses in the engine."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact(
    ids,
    stride,
    step,
    step_stride,
    tags,
    reuse,
    stats,
    active,
    slots,
    size,
    history,
    K: tl.constexpr,
):
    i = tl.program_id(0)
    row = i // K
    page = tl.load(ids + row * stride + i % K).to(tl.int64)
    if (tl.load(active) == 0) | (page < 0) | (page >= history):
        return
    key = row * history + page
    stamp = tl.load(step + row * step_stride) + 2
    old = tl.atomic_xchg(tags + key, stamp, sem="relaxed")
    if old == stamp:
        return
    hit = (old == stamp - 1) & (tl.load(reuse) != 0)
    tl.atomic_add(stats + 2 * row + hit.to(tl.int32), 1, sem="relaxed")
    if not hit:
        slot = tl.atomic_add(size, 1, sem="relaxed")
        tl.store(slots + slot, key)


class MFlashWindow:
    """Offline graph binding to an exclusive, pre-registered read-only queue.

    The provider validates the immutable publication outside capture. issue and
    finish only enqueue device work on the current stream. The caller must join
    the issue stream before finish and drain all consumers before reuse. One
    binding per independent queue, one in-flight batch. Never serve output until
    check() succeeds. A failed trial must be discarded and the binding closed.
    """

    def __init__(self, destination, history, queue):
        n = len(destination) * history
        if n > queue.capacity or n <= 0 or destination.device != queue.device:
            raise ValueError("invalid queue capacity or device")
        self.out = destination
        self.history = history
        self.queue = queue
        self.tags = destination.new_zeros(
            (len(destination), history), dtype=torch.int32
        )
        self.stats = self.tags.new_zeros((len(destination), 2))
        self.active = self.tags.new_zeros(1)
        self.reuse = self.tags.new_zeros(1)
        self.errors = self.tags.new_zeros(1)
        self.slots = self.tags.new_zeros(n)
        self.count = self.tags.new_zeros(1)
        self.pending = None
        self.batch = 0
        self.building = False

    def check(self):
        if self.queue is None or self.pending is not None:
            raise RuntimeError("closed or outstanding read")
        torch.cuda.synchronize(self.out.device)
        if self.errors.item():
            raise RuntimeError("device read failed, discard cohort")

    def reset(self, *, reuse=False, building=False):
        self.check()
        self.active.zero_()
        self.tags.zero_()
        self.stats.zero_()
        self.reuse.fill_(int(reuse))
        self.batch = 0
        self.building = building

    def publish(self, blocks):
        if (
            self.queue is None
            or self.batch
            or self.building
            or self.pending is not None
        ):
            raise RuntimeError("invalid publication state")
        if (
            not 0 < len(blocks) <= len(self.out)
            or blocks.shape[1:] != (self.history, 4096)
            or blocks.dtype != torch.uint8
        ):
            raise ValueError("invalid publication")
        self.queue.publish(blocks)
        self.batch = len(blocks)
        self.active.fill_(1)

    def issue(self, ids, ordinal):
        if self.queue is None or self.pending is not None:
            raise RuntimeError("closed or outstanding read")
        if (
            ids.ndim != 2
            or not 0 < len(ids) <= len(self.out)
            or (not self.building and len(ids) != self.batch)
            or ids.stride(1) != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != self.out.device
            or not ids.size(1)
            or ordinal.shape != (len(ids),)
            or ordinal.dtype != torch.int32
            or ordinal.device != ids.device
        ):
            raise ValueError("invalid selection or ordinal")
        self.count.zero_()
        _compact[(ids.numel(),)](
            ids,
            ids.stride(0),
            ordinal,
            ordinal.stride(0),
            self.tags,
            self.reuse,
            self.stats,
            self.active,
            self.slots,
            self.count,
            self.history,
            ids.size(1),
        )
        self.queue.issue(self.slots, self.count)
        self.pending = object()
        return self.pending

    def finish(self, ticket):
        if ticket is None or ticket is not self.pending:
            raise RuntimeError("stale or foreign read ticket")
        self.queue.finish(self.out, self.errors)
        self.pending = None

    def refill(self, ids, ordinal):
        self.finish(self.issue(ids, ordinal))

    def close(self):
        if self.queue is not None:
            if self.pending is not None:
                torch.cuda.synchronize(self.out.device)
                self.finish(self.pending)
            torch.cuda.synchronize(self.out.device)
            self.queue.close()
            self.queue = None
            self.batch = 0
