# SPDX-License-Identifier: MIT
# Copyright Advanced Micro Devices, Inc.
"""Run on HIP or with TRITON_INTERPRET=1 on CPU."""

import os

import pytest
import torch


@pytest.mark.parametrize("name", ["xio", "mflashkv"])
def test_legacy_registration_is_independent_of_window(name, monkeypatch):
    from mori.umbp_sparse import mflash
    from mori.umbp_sparse.backends import make_tier

    assert mflash.MFlashTier.__name__ == "MFlashTier"
    marker = object()

    def constructor(backend, device, **opts):
        assert (backend, device.type, opts) == (name, "cpu", {"block_count": 4})
        return marker

    monkeypatch.setattr(mflash, "MFlashTier", constructor)
    assert make_tier({"backend": name, "block_count": 4}, "cpu") is marker


class Queue:
    capacity = 6

    def __init__(self, device):
        self.device = device
        self.calls = []
        self.closed = False

    def publish(self, blocks):
        self.source = blocks

    def issue(self, slots, size):
        self.items = slots[: size.item()].tolist()
        self.calls.append(sorted(self.items))

    def finish(self, out, errors):
        for page in self.items:
            row, col = divmod(page, 3)
            out[row, col] = self.source[row, col]

    def close(self):
        self.closed = True


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1"
    and not (torch.version.hip and torch.cuda.is_available()),
    reason="requires the Triton interpreter or ROCm",
)
def test_device_plan_ticket_publication_and_error(monkeypatch):
    from mori.umbp_sparse.mflash_window import MFlashWindow

    device = "cuda" if torch.version.hip and torch.cuda.is_available() else "cpu"
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    out = torch.zeros((2, 4, 4096), dtype=torch.uint8, device=device)
    seed = torch.arange(1, 7, device=device, dtype=torch.uint8).view(2, 3, 1)
    q = Queue(out.device)
    w = MFlashWindow(out, 3, q)
    ids = torch.tensor([[1, 1, 0, 3], [-1, 2, 1, 1]], device=device)
    step = torch.zeros((2, 4), device=device, dtype=torch.int32)[:, 0]
    with pytest.raises(ValueError):
        w.issue(ids, step)
    w.reset(building=True)
    w.refill(ids, step)
    assert q.calls == [[]]
    w.reset(reuse=True)
    w.publish(seed.expand(-1, -1, 4096))
    ticket = w.issue(ids, step)
    with pytest.raises(RuntimeError):
        w.reset()
    with pytest.raises(RuntimeError):
        w.issue(ids, step)
    with pytest.raises(RuntimeError):
        w.finish(object())
    assert not out.any()
    w.finish(ticket)
    with pytest.raises(RuntimeError):
        w.finish(ticket)
    assert out[:, :, 0].tolist() == [[1, 2, 0, 0], [0, 5, 6, 0]]
    step.add_(1)
    w.refill(ids, step)
    assert w.stats.tolist() == [[2, 2], [2, 2]]
    assert q.calls[1:] == [[0, 1, 4, 5], []]
    w.reset(reuse=True)
    w.publish((seed + 8).expand(-1, -1, 4096))
    w.refill(ids, step.zero_())
    assert out[1, 2, 0].item() == 14
    w.errors.fill_(1)
    with pytest.raises(RuntimeError, match="discard"):
        w.reset()
    w.close()
    assert q.closed
