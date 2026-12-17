# SPDX-License-Identifier: MIT
"""Model-independent logical page placement. No engine or storage imports."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .api import Options

PAGE = 4096


@dataclass(frozen=True)
class Segment:
    generation: int
    number: int
    first: int
    count: int


class SegmentSink(Protocol):
    """P1 hook. write must consume the view before returning, or own a copy."""

    def write(self, segment: Segment, data: memoryview) -> int: ...
    def seal(self, generation: int) -> None: ...


class Feedback(Protocol):
    """P2 hook. Samples are anonymous logical page IDs, padded with -1."""

    def observe(self, batches: np.ndarray) -> None: ...


class Layout:
    """One resource domain, equal-size sources. Only metadata scales with history."""

    def __init__(self, options: Options, sources: int, pages: int, groups=None):
        if options.mode == "off":
            raise ValueError("off must bypass placement")
        if (
            type(sources) is not int
            or type(pages) is not int
            or min(sources, pages) < 1
            or sources * pages > np.iinfo(np.int32).max
        ):
            raise ValueError("invalid int32 page domain")
        self.options = options
        self.sources = sources
        self.pages = pages
        self.total = sources * pages
        budget = options.buffer_mib * (2**20) // PAGE
        # Never need a whole source in memory. Where possible, group full
        # sources to retain cross-source placement and avoid partial epochs.
        self.span = min(self.total, (budget // pages) * pages or budget)
        self.segments = (self.total + self.span - 1) // self.span
        self.choice = "blind"
        self.joint = np.zeros(sources, dtype=bool)
        self.scores = {}
        if options.mode == "hint":
            if groups is None:
                raise ValueError("hint requires a partition")
            seen = set()
            for group in groups:
                if not group:
                    raise ValueError("empty hint group")
                for source in group:
                    if (
                        type(source) is not int
                        or not 0 <= source < sources
                        or source in seen
                    ):
                        raise ValueError("invalid hint")
                    seen.add(source)
                    self.joint[source] = len(group) > 1
            if len(seen) != sources:
                raise ValueError("incomplete hints")
            self.choice = "phase" if self.joint.any() else "round"
        elif groups is not None:
            raise ValueError("only hint mode accepts groups")

    def segment(self, index, generation):
        if not 0 <= index < self.segments:
            raise IndexError(index)
        first = index * self.span
        return Segment(generation, index, first, min(self.span, self.total - first))

    def offsets(self, segment, style):
        n = segment.count
        if style == "blind":
            rng = np.random.default_rng([self.options.seed, segment.number])
            return rng.permutation(np.arange(n, dtype=np.int32))
        if self.span < self.pages:
            return np.arange(n, dtype=np.int32)
        base = segment.first // self.pages
        count = n // self.pages
        source = np.arange(count, dtype=np.int64)[:, None]
        phase = (
            source * 37 * self.joint[base : base + count, None]
            if style == "phase"
            else 0
        )
        row = (np.arange(self.pages, dtype=np.int64) + phase) % self.pages
        return (row * count + source).astype(np.int32).ravel()

    def _score(self, batches, style):
        # Score only sampled rows. Neither the sample nor the scratch map
        # grows to the size of the whole history.
        valid = batches >= 0
        logical = batches[valid]
        physical = np.empty_like(logical)
        indices = logical // self.span
        for i in np.unique(indices):
            seg = self.segment(int(i), 0)
            sel = indices == i
            offsets = self.offsets(seg, style)
            physical[sel] = seg.first + offsets[logical[sel] - seg.first]
        loc = np.full(batches.shape, self.total, dtype=np.int64)
        loc[valid] = physical
        loc.sort(axis=1)
        gaps = np.diff(loc, axis=1)
        pairs = loc[:, 1:] < self.total
        return sum(np.count_nonzero(pairs & (gaps < d)) for d in (8, 16, 32)) / max(
            1, 3 * np.count_nonzero(pairs)
        )

    def observe(self, batches):
        """Consume a bounded, drained sample. Change only the NEXT generation."""
        opt = self.options
        if opt.mode != "auto":
            raise ValueError("feedback disabled")
        if (
            batches.ndim != 2
            or batches.shape[0] > opt.sample_batches
            or not 0 < batches.shape[1] <= opt.sample_pages
            or batches.dtype != np.int32
        ):
            raise ValueError("invalid sample bounds")
        if len(batches) == 0:
            return
        if batches.min() < -1 or batches.max() >= self.total:
            raise ValueError("sample outside domain")
        rows = np.sort(batches, axis=1)
        rows[:, 1:][rows[:, 1:] == rows[:, :-1]] = -1
        if not np.any(np.count_nonzero(rows >= 0, axis=1) > 1):
            # With no adjacent pair, a tied score conveys no layout signal.
            return
        masks = {}
        # Track co-occurrence with bit sets of bounded sample indices.
        for i, row in enumerate(rows):
            sources = np.unique(row[row >= 0] // self.pages)
            for s in sources:
                masks[int(s)] = masks.get(int(s), 0) | (1 << i)
        if not masks:
            return
        self.joint.fill(False)
        # Only consider peers appearing in the same sampled batch.
        for row in rows:
            src = np.unique(row[row >= 0] // self.pages).tolist()
            for s in src:
                if self.joint[s]:
                    continue
                threshold = max(2, (masks[s].bit_count() + 1) // 2)
                self.joint[s] = any(
                    (masks[s] & masks[t]).bit_count() >= threshold
                    for t in src
                    if t != s
                )
        styles = ["round", "blind"]
        if self.joint.any():
            styles.insert(1, "phase")
        self.scores = {style: self._score(rows, style) for style in styles}
        self.choice = min(styles, key=self.scores.get)
