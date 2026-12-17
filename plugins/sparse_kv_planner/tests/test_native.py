# SPDX-License-Identifier: MIT
"""Linux-only integration tests on a private scratch directory (set PLANNER_TEST_DIR)."""

import mmap
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from mori_sparse_planner import Options
from mori_sparse_planner.native import NativeQueue, Sample, library
from mori_sparse_planner.placement import PAGE, Layout
from mori_sparse_planner.segments import DirectFile, Segments


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.getenv("PLANNER_TEST_DIR"),
    "explicit Linux scratch required",
)
class DirectTests(unittest.TestCase):
    def setup_domain(self, opt, sources, pages):
        folder = Path(os.environ["PLANNER_TEST_DIR"])
        self.assertTrue(folder.is_dir())
        self.layout = Layout(opt, sources, pages)
        f = DirectFile(folder, self.layout.total)
        self.addCleanup(f.close)
        self.assertEqual(os.fstat(f.fd).st_nlink, 0)
        self.w = Segments(self.layout, f)
        self.addCleanup(self.w.close)
        self.sample = Sample(opt)
        self.addCleanup(self.sample.close)
        self.ids = np.zeros(pages, np.int32)
        self.size = np.zeros(1, np.int32)
        self.status = np.zeros(1, np.int32)
        # mmap guarantees alignment for O_DIRECT.
        self.data = np.ndarray(
            (pages, PAGE), dtype=np.uint8, buffer=mmap.mmap(-1, pages * PAGE)
        )

    def queue(self, source):
        q = NativeQueue(
            self.w, source, self.sample, self.ids, self.size, self.status, self.data
        )
        self.addCleanup(q.close)
        return q

    def publish(self):
        self.w.begin()
        for i in range(self.layout.sources):
            ids = (
                np.arange(self.layout.pages, dtype=np.int32)
                + self.layout.pages * i
                + 100000 * self.w.generation
            )
            data = np.repeat(ids[:, None], PAGE // 4, axis=1).view(np.uint8)
            self.w.publish(i, data)
        self.assertEqual(self.w.state, "ready")

    def read(self, q, idx):
        self.size[0] = len(idx)
        self.ids[: len(idx)] = idx
        library().planner_read(q.handle)
        self.assertEqual(self.status[0], 0)

    def test_real_large_read_segment_splits_and_sampling(self):
        self.setup_domain(
            Options("auto", buffer_mib=1, sample_batches=7, sample_pages=9), 9, 1031
        )
        q = self.queue(8)
        q0 = self.queue(0)
        self.assertEqual(self.sample.data.nbytes, 7 * 9 * 4)
        for gen in (1, 2):
            self.publish()
            order = np.random.default_rng(gen).permutation(1031)
            self.read(q, order)
            expected = order + 8 * 1031 + gen * 100000
            np.testing.assert_array_equal(
                self.data.view(np.int32),
                np.repeat(expected[:, None], PAGE // 4, axis=1),
            )
            self.read(q, [])
            for _ in range(60):
                self.read(q0, order[:32])
            self.assertEqual(q.count(), 1031)
            self.assertEqual(q0.count(), 60 * 32)
            seen, records = self.sample.drain()
            self.assertEqual(seen, 61)
            self.assertEqual(records.shape, (7, 9))
            self.assertTrue((records >= 0).all())
            self.assertTrue((records < 9 * 1031).all())
            r = self.w.drained(gen, records)
            self.assertEqual(r["write_bytes"], 9 * 1031 * PAGE)
            self.assertEqual(r["segments"], 37)
            self.assertEqual(r["peak_bytes"], 1 << 20)

    def test_no_log_no_step_limit(self):
        self.setup_domain(Options("blind", buffer_mib=8), 66, 256)
        self.assertIsNone(self.sample.data)
        self.publish()
        q = self.queue(65)
        for i in range(4111):
            self.read(q, [i % 256])
        self.assertEqual(q.count(), 4111)
        self.assertEqual(self.sample.drain(), (0, None))
        self.assertEqual(self.w.drained(1)["segments"], 9)

    def test_success_does_not_clear_a_concurrent_error(self):
        self.setup_domain(Options("blind"), 1, 8)
        q = self.queue(0)
        self.publish()
        self.status[0] = 8
        library().planner_read(q.handle)
        self.assertEqual(self.status[0], 8)

    def test_early_and_invalid_reads_fail_closed(self):
        self.setup_domain(Options("auto"), 2, 64)
        q = self.queue(0)
        self.size[0] = 1
        library().planner_read(q.handle)
        self.assertNotEqual(self.status[0], 0)
        self.publish()
        self.assertRaises(OSError, q.count)
        other = self.queue(1)
        self.ids[0] = 64
        library().planner_read(other.handle)
        self.assertRaises(OSError, other.count)
        self.assertEqual(self.sample.drain()[0], 0)
