# SPDX-License-Identifier: MIT
"""Driver side. The only messages exchanged with workers are control messages."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class Options:
    mode: Literal["off", "blind", "auto", "hint"] = "off"
    buffer_mib: int = 8
    sample_batches: int = 128
    sample_pages: int = 128
    seed: int = 20261215
    on_unavailable: Literal["error", "original"] = "error"

    def __post_init__(self):
        if self.mode not in ("off", "blind", "auto", "hint"):
            raise ValueError("invalid planner mode")
        if self.on_unavailable not in ("error", "original"):
            raise ValueError("invalid fallback")
        for key, lo, hi in (
            ("buffer_mib", 1, 2**20),
            ("seed", 0, 2**32 - 1),
            ("sample_batches", 1, 4096),
            ("sample_pages", 1, 512),
        ):
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")

    @classmethod
    def from_sparse_config(cls, config):
        if not config or config.get("enabled", False) is False:
            return cls()
        if config.get("enabled") is not True:
            raise ValueError("enabled must be bool")
        return cls(**config.get("planner", {}))


def _dispatch(worker, op, args):
    from .worker import dispatch

    return dispatch(worker, op, args)


class _Session:
    def __init__(self, engine, reason=None):
        self.engine = engine
        self.reason = reason
        self.active = False
        self.closed = False

    def call(self, op, **kw):
        replies = self.engine.collective_rpc(_dispatch, args=(op, kw))
        if op == "install" and len(replies) > 1:
            # All ranks must reject in preflight, before installing any state.
            if all(isinstance(r, str) for r in replies):
                return replies[0]
            self.engine.collective_rpc(_dispatch, args=("close", {}))
            raise RuntimeError("unexpected multi-worker installation")
        (result,) = replies
        return result

    def close(self):
        if not self.closed and self.engine is not None:
            self.call("close")
        self.closed = True


@contextmanager
def optional(
    engine,
    options=None,
    *,
    directory=None,
    prompt=None,
    steps=None,
    groups=None,
    verify=False,
):
    """Install after the native graph is ready, outside generation. One worker, B1."""
    opt = options or Options()
    session = _Session(None, "off")
    if opt.mode != "off":
        if directory is None:
            raise ValueError("worker-local storage directory required")
        session = _Session(engine)
        reason = session.call(
            "install",
            options=asdict(opt),
            directory=str(directory),
            prompt=prompt,
            steps=steps,
            groups=groups,
            verify=verify,
        )
        if reason is not None:
            if opt.on_unavailable != "original":
                raise RuntimeError(reason)
            session = _Session(None, reason)
    try:
        yield session
    finally:
        session.close()


@contextmanager
def run_cohort(session):
    """One fixed, fully drained offline generation. Inspect stats only after exit."""
    if session.active or session.closed:
        raise RuntimeError("session closed or busy")
    report = {"active": session.engine is not None, "reason": session.reason}
    session.active = True
    try:
        if session.engine is not None:
            session.call("begin")
        yield report
        if session.engine is not None:
            report.update(session.call("end"))
    except BaseException:
        session.close()
        raise
    finally:
        session.active = False
