# SPDX-License-Identifier: MIT
"""Ordered publication for a single drained cohort, independent of the inference engine."""

import mmap

import numpy as np

from .placement import PAGE, Layout, SegmentSink


class Segments:
    def __init__(self, layout: Layout, sink: SegmentSink):
        self.layout = layout
        self.sink = sink
        # The graph captures this address once. Only begin may rewrite entries.
        self.table = np.full(layout.total, -1, dtype=np.int32)
        self.ready = np.zeros(1, dtype=np.int32)
        self.buffer = mmap.mmap(-1, layout.span * PAGE)
        self.generation = 0
        self.state = "idle"

    def begin(self):
        if self.state != "idle":
            raise RuntimeError("previous generation not drained")
        self.state = "writing"
        self.generation += 1
        self.choice = self.layout.choice
        self.next = self.written = self.commits = self.peak = 0
        self.table.fill(-1)

    def publish(self, source, blocks):
        """blocks is either a NumPy byte matrix or a dense device byte matrix."""
        l = self.layout
        if self.state != "writing" or source != self.next:
            raise RuntimeError("out of order publication")
        if tuple(blocks.shape) != (l.pages, PAGE):
            raise ValueError("expected full logical source")
        try:
            cursor = source * l.pages
            stop = cursor + l.pages
            while cursor < stop:
                seg = l.segment(cursor // l.span, self.generation)
                if seg.first == cursor:
                    self.table[cursor : cursor + seg.count] = cursor + l.offsets(
                        seg, self.choice
                    )
                end = min(stop, seg.first + seg.count)
                # A device snapshot never materializes the whole history on the host.
                while cursor < end:
                    count = min(end - cursor, 256)
                    j = cursor - source * l.pages
                    a = blocks[j : j + count]
                    if not isinstance(a, np.ndarray):
                        a = a.detach().cpu().numpy()
                    if a.dtype != np.uint8:
                        raise ValueError("expected byte pages")
                    idx = self.table[cursor : cursor + count] - seg.first
                    view = np.ndarray((seg.count, PAGE), np.uint8, buffer=self.buffer)
                    view[idx] = a
                    del view
                    cursor += count
                self.peak = max(self.peak, (cursor - seg.first) * PAGE)
                if cursor == seg.first + seg.count:
                    with memoryview(self.buffer)[: seg.count * PAGE] as chunk:
                        if self.sink.write(seg, chunk) != len(chunk):
                            raise OSError("short segment write")
                    self.written += seg.count * PAGE
                    self.commits += 1
            self.next += 1
            if self.next == l.sources:
                if self.written != l.total * PAGE or self.commits != l.segments:
                    raise RuntimeError("incomplete coverage")
                self.sink.seal(self.generation)
                self.ready[0] = 1
                self.state = "ready"
        except BaseException:
            self.state = "failed"
            raise

    def drained(self, generation, batches=None):
        if self.state != "ready" or generation != self.generation:
            raise RuntimeError("stale or incomplete generation")
        self.ready[0] = 0
        if batches is not None:
            self.layout.observe(batches)
        self.state = "idle"
        return {
            "generation": generation,
            "choice": self.choice,
            "next_choice": self.layout.choice,
            "segments": self.commits,
            "write_bytes": self.written,
            "peak_bytes": self.peak,
            "history_pages": self.layout.total,
        }

    def close(self):
        if self.state != "closed":
            self.state = "closed"
            self.ready[0] = 0
            self.buffer.close()


class DirectFile:
    """Worker-local private, unlinked scratch file. No paths or fds in engine APIs."""

    def __init__(self, directory, pages):
        import fcntl
        import os
        import tempfile

        if not directory:
            raise ValueError("explicit scratch directory required")
        # Owned by the worker's ExitStack across publication and all replays.
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)  # noqa: SIM115
        self.fd = self.file.fileno()
        try:
            os.posix_fallocate(self.fd, 0, pages * PAGE)
            fcntl.fcntl(
                self.fd,
                fcntl.F_SETFL,
                fcntl.fcntl(self.fd, fcntl.F_GETFL) | os.O_DIRECT,
            )
        except BaseException:
            self.close()
            raise

    def write(self, segment, data):
        import os

        return os.pwritev(self.fd, [data], segment.first * PAGE)

    def seal(self, generation):
        import os

        os.fsync(self.fd)

    def close(self):
        self.file.close()
