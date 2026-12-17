# SPDX-License-Identifier: MIT
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np

from mori_sparse_planner import Options, optional, run_cohort
from mori_sparse_planner.hooks import window_hooks
from mori_sparse_planner.placement import PAGE, Layout
from mori_sparse_planner.segments import Segments


class PlacementTests(unittest.TestCase):
    def test_off_without_optional_imports(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                """
import sys
from mori_sparse_planner import optional,run_cohort,Options
for cfg in [None,{},{"enabled":False,"planner":{"mode":"auto"}},{"enabled":True}]:
    with optional(object(),Options.from_sparse_config(cfg)) as p, run_cohort(p) as result:
        assert not result["active"]
assert not set(sys.modules).intersection({"torch","numpy","triton","mori","vllm","mori_sparse_planner._aio","mori_sparse_planner.native"})
""",
            ],
            check=True,
        )

    def test_passthrough_and_cleanup(self):
        create = Mock()
        original = {2: object()}
        with window_hooks(Options(), [2], original=original, create=create) as (
            providers,
            owner,
        ):
            self.assertIs(providers, original)
            self.assertIsNone(owner)
        create.assert_not_called()
        with (
            self.assertRaises(ValueError),
            window_hooks(Options("auto"), [2], original=original, create=create),
        ):
            pass
        create.return_value.factory.side_effect = [object(), ValueError("partial")]
        with (
            self.assertRaises(ValueError),
            window_hooks(Options("auto"), [2, 3], create=create),
        ):
            pass
        create.return_value.close.assert_called_once()

    def test_driver_lifecycle(self):
        llm = Mock()
        llm.collective_rpc.side_effect = [[None], [None], [{"misses": 12}], [None]]
        with optional(
            llm, Options("auto"), directory="/worker", prompt=128, steps=2
        ) as p:
            with run_cohort(p) as r:  # noqa: SIM117 - check report after cohort exit
                with self.assertRaises(RuntimeError), run_cohort(p):
                    pass
            self.assertEqual(r["misses"], 12)
        self.assertEqual(
            [x.kwargs["args"][0] for x in llm.collective_rpc.call_args_list],
            ["install", "begin", "end", "close"],
        )
        with self.assertRaises(RuntimeError), run_cohort(p):
            pass

    def test_factory_failure_preserves_cause(self):
        error = OSError("no scratch")
        with (
            self.assertRaises(OSError) as raised,
            window_hooks(Options("auto"), [0], create=Mock(side_effect=error)),
        ):
            pass
        self.assertIs(raised.exception, error)

    def test_multiple_ranks_fall_back_before_publication(self):
        engine = Mock()
        engine.collective_rpc.return_value = ["phase A supports one rank"] * 2
        with (
            optional(
                engine, Options("auto", on_unavailable="original"), directory="x"
            ) as p,
            run_cohort(p) as stats,
        ):
            self.assertFalse(stats["active"])
            self.assertIn("one rank", stats["reason"])
        engine.collective_rpc.assert_called_once()

    def test_preflight_and_midflight_errors(self):
        llm = Mock()
        llm.collective_rpc.side_effect = [
            ["unsupported"],
            ["unsupported"],
            [None],
            [None],
            OSError("read"),
            [None],
        ]
        with (
            self.assertRaises(RuntimeError),
            optional(llm, Options("hint"), directory="x"),
        ):
            pass
        opt = Options("auto", on_unavailable="original")
        with optional(llm, opt, directory="x") as p, run_cohort(p) as stats:
            self.assertFalse(stats["active"])
            self.assertEqual(stats["reason"], "unsupported")
        with (
            self.assertRaises(OSError),
            optional(llm, opt, directory="x") as p,
            run_cohort(p),
        ):
            pass
        self.assertEqual(
            llm.collective_rpc.call_args_list[-1].kwargs["args"][0], "close"
        )

    def test_unbounded_history_bounded_segment(self):
        for sources, pages in [
            (66, 256),
            (16, 1024),
            (2, 8193),
            (7, 252),
            (1, 1),
            (9, 127),
        ]:
            for policy in ("blind", "auto", "hint"):
                n = sources * pages
                l = Layout(
                    Options(policy, buffer_mib=1),
                    sources,
                    pages,
                    [list(range(sources))] if policy == "hint" else None,
                )
                sink = Mock()
                counter = 0
                w = Segments(l, sink)
                self.addCleanup(w.close)

                def write(segment, view, writer=w):
                    nonlocal counter
                    self.assertEqual(segment.first, counter)
                    self.assertLessEqual(len(view), 2**20)
                    pos = np.frombuffer(view, dtype=np.int32).reshape(-1, PAGE // 4)
                    np.testing.assert_array_equal(pos[:, 0], pos[:, -1])
                    ix = (
                        writer.table[segment.first : segment.first + segment.count]
                        - segment.first
                    )
                    np.testing.assert_array_equal(np.sort(ix), np.arange(segment.count))
                    np.testing.assert_array_equal(
                        pos[ix, 0], np.arange(counter, counter + segment.count)
                    )
                    counter += len(pos)
                    return len(view)

                sink.write.side_effect = write
                w.begin()
                for j in range(sources):
                    ids = np.arange(j * pages, (j + 1) * pages, dtype=np.int32)
                    # Broadcast one integer per page to keep test memory bounded.
                    a = np.broadcast_to(
                        ids.view(np.uint8).reshape(-1, 1, 4), (pages, 1024, 4)
                    ).reshape(-1, PAGE)
                    w.publish(j, a)
                report = w.drained(1)
                self.assertEqual(counter, n)
                self.assertEqual(report["write_bytes"], n * PAGE)
                self.assertLessEqual(report["peak_bytes"], 2**20)
                self.assertEqual(report["segments"], l.segments)
                sink.seal.assert_called_once_with(1)
                w.close()

    def test_error_is_terminal(self):
        for fault in ("short", "seal"):
            s = Mock()
            s.write.side_effect = lambda seg, d, short=(fault == "short"): (
                len(d) - short
            )
            if fault == "seal":
                s.seal.side_effect = OSError("sync")
            w = Segments(Layout(Options("blind"), 1, 7), s)
            self.addCleanup(w.close)
            w.begin()
            with self.assertRaises(OSError):
                w.publish(0, np.zeros((7, PAGE), np.uint8))
            self.assertFalse(w.ready[0])
            for fn in (w.begin, lambda writer=w: writer.drained(1)):
                with self.assertRaises(RuntimeError):
                    fn()

    def test_generation_and_feedback(self):
        s = Mock()
        s.write.side_effect = lambda seg, d: len(d)
        l = Layout(
            Options("auto", buffer_mib=1, sample_batches=3, sample_pages=7), 4, 8
        )
        w = Segments(l, s)
        self.addCleanup(w.close)
        ptr = w.table.ctypes.data
        for epoch in (1, 2):
            w.begin()
            self.assertFalse(w.ready[0])
            with self.assertRaises(RuntimeError):
                w.begin()
            with self.assertRaises(RuntimeError):
                w.drained(epoch)
            with self.assertRaises(RuntimeError):
                w.publish(1, None)
            for x in range(4):
                w.publish(x, np.zeros((8, PAGE), np.uint8))
            self.assertTrue(w.ready[0])
            before = w.table.copy()
            with self.assertRaises(RuntimeError):
                w.drained(epoch - 1)
            report = w.drained(
                epoch, np.array([[0, 0, 9, 17, -1], [1, 9, 17, -1, -1]], np.int32)
            )
            self.assertEqual(l.joint.tolist(), [True, True, True, False])
            np.testing.assert_array_equal(before, w.table)
            self.assertEqual(ptr, w.table.ctypes.data)
            if epoch == 1:
                self.assertEqual(report["choice"], "blind")
                choice = report["next_choice"]
            else:
                self.assertEqual(report["choice"], choice)

    def test_limits(self):
        no_pairs = Layout(Options("auto", sample_pages=1), 2, 16)
        no_pairs.observe(np.array([[1], [3], [19]], np.int32))
        self.assertEqual(no_pairs.choice, "blind")
        for bad in (
            {"sample_batches": 0},
            {"sample_pages": 513},
            {"sample_batches": 4097},
            {"buffer_mib": False},
            {"mode": "other"},
        ):
            with self.assertRaises(ValueError):
                Options(**bad)
        for bad in (None, [], [[0]], [[0, 0], [1]], [[0], [2]]):
            with self.assertRaises(ValueError):
                Layout(Options("hint"), 2, 4, bad)
        l = Layout(Options("auto", sample_batches=2, sample_pages=2), 3, 4)
        for bad in (
            np.zeros((3, 2), np.int32),
            np.zeros((1, 3), np.int32),
            np.array([[12]], np.int32),
            np.array([[-2]], np.int32),
        ):
            with self.assertRaises(ValueError):
                l.observe(bad)
