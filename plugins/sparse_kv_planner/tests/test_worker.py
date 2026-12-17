# SPDX-License-Identifier: MIT
"""Resource failures are injectable without loading the engine or torch."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mori_sparse_planner import Options, optional, run_cohort


class OfflineWorker(unittest.TestCase):
    def setUp(self):
        module = "example_engine.decoder."

        class Decoder:
            __module__ = module + "model"
            lookahead_start = 0
            indexer_ahead = None
            layers = (
                SimpleNamespace(
                    self_attn=SimpleNamespace(impl=SimpleNamespace(sparse_refill=None))
                ),
            )

        g = Mock()
        g.captured_token_counts.return_value = [1]
        self.worker = Mock()
        self.worker.model_runner.cudagraph_manager = g
        self.worker.get_model.return_value.modules.return_value = [Decoder()]
        self.worker.vllm_config.parallel_config = SimpleNamespace(
            world_size=1, data_parallel_size=1
        )
        self.engine = Mock()
        self.engine.collective_rpc.side_effect = lambda fn, args: [
            fn(self.worker, *args)
        ]
        self.worker._mori_optional_window_planner = None
        self.graphs = Mock()
        self.owner = Mock()
        self.torch = Mock()
        self.torch.inference_mode.return_value = nullcontext()
        modules = {
            "torch": self.torch,
            module + "umbp_window": SimpleNamespace(WindowGraphs=self.graphs),
            "mori_sparse_planner.provider": SimpleNamespace(FileOwner=self.owner),
            "mori_sparse_planner.native": SimpleNamespace(library=Mock()),
        }
        p = patch.dict(sys.modules, modules)
        p.start()
        self.addCleanup(p.stop)

    def test_reject_ambiguous_decoder(self):
        modules = self.worker.get_model.return_value.modules
        modules.return_value *= 2
        with (
            optional(
                self.engine,
                Options("auto", on_unavailable="original"),
                directory="x",
                prompt=32,
                steps=1,
            ) as p,
            run_cohort(p) as report,
        ):
            self.assertFalse(report["active"])
            self.assertIn("one window-compatible decoder", report["reason"])
        self.owner.assert_not_called()

    def test_only_complete_pages_are_published(self):
        self.graphs.return_value.end.return_value = (1, 1, 2, 0)
        self.graphs.return_value.sessions = [object()]
        self.owner.return_value.drained.return_value = {}
        with (
            optional(
                self.engine, Options("auto"), directory="x", prompt=33, steps=1
            ) as p,
            run_cohort(p) as report,
        ):
            self.assertTrue(report["active"])
        self.assertEqual(self.owner.call_args.args[2], 2)
        self.assertEqual(self.graphs.call_args.args[2], 33)
        self.assertEqual(report["misses"], 2)
        self.graphs.return_value.close.assert_called_once()
        self.owner.return_value.close.assert_called_once()

    def test_unavailable_before_capture(self):
        self.graphs.side_effect = OSError("io_setup")
        with (
            optional(
                self.engine,
                Options("auto", on_unavailable="original"),
                directory="x",
                prompt=32,
                steps=1,
            ) as p,
            run_cohort(p) as report,
        ):
            self.assertFalse(report["active"])
            self.assertIn("OSError", report["reason"])
            self.assertNotIn("io_setup", report["reason"])
            self.owner.return_value.close.assert_called_once()
        self.torch.cuda.synchronize.assert_called_once()
        self.assertIsNone(self.worker._mori_optional_window_planner)

    def test_never_fall_back_after_capture_starts(self):
        self.graphs.return_value.capture.side_effect = OSError("capture error")
        with (
            self.assertRaisesRegex(OSError, "capture error"),
            optional(
                self.engine,
                Options("auto", on_unavailable="original"),
                directory="x",
                prompt=32,
                steps=1,
            ),
        ):
            pass
        self.graphs.return_value.close.assert_called_once()
        self.owner.return_value.close.assert_called_once()
        self.assertIsNone(self.worker._mori_optional_window_planner)
