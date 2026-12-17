# SPDX-License-Identifier: MIT
"""MoRI-side seams for future integration, without modifying SparseKV."""

from contextlib import contextmanager
from typing import Protocol


class Owner(Protocol):
    """Bound outside temporary SparseKV stores and shared only within one worker."""

    def factory(self, source: int): ...
    def begin(self) -> None: ...
    def drained(self, misses: int) -> dict: ...
    def close(self) -> None: ...


@contextmanager
def window_hooks(options, layer_ids, *, original=None, create):
    """P1: pass factories to the existing bind_window(provider=...) seam.
    Hook lifetime must enclose every graph and pending consumer. Opt-out passes
    the original object through, even when it contains pre-existing providers.
    """
    if options.mode == "off":
        yield original, None
        return
    if original:
        raise ValueError("refuse to replace installed window providers")
    ids = tuple(layer_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected distinct source bindings")
    owner: Owner = create(len(ids))
    try:
        yield {layer: owner.factory(src) for src, layer in enumerate(ids)}, owner
    finally:
        owner.close()
