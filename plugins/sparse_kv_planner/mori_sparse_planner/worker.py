# SPDX-License-Identifier: MIT
"""Offline worker adapter. Nothing is registered in the worker or model on import."""

from contextlib import ExitStack
from importlib import import_module

from .api import Options
from .hooks import window_hooks

_KEY = "_mori_optional_window_planner"


def _install(worker, options, directory, prompt, steps, groups, verify):
    if getattr(worker, _KEY, None) is not None:
        raise RuntimeError("worker already has a planner")
    if type(prompt) is not int or prompt < 16 or type(steps) is not int or steps < 1:
        raise ValueError("expected positive decoded steps and at least 16 input tokens")
    config = Options(**options)
    if config.mode == "off":
        raise ValueError("off must bypass worker installation")
    parallel = worker.vllm_config.parallel_config
    if parallel.world_size != 1 or parallel.data_parallel_size != 1:
        return "phase A supports one rank"
    try:
        import torch

        from .native import library
        from .provider import FileOwner

        library()
    except (ImportError, OSError) as exc:
        return f"optional runtime unavailable: {type(exc).__name__}"
    models = [
        m
        for m in worker.get_model().modules()
        if type(m).__module__.endswith(".model")
        and all(hasattr(m, k) for k in ("lookahead_start", "indexer_ahead", "layers"))
    ]
    if len(models) != 1:
        return "expected one window-compatible decoder"
    model = models[0]
    # The engine adapter is a sibling of the decoder module. Keep the
    # optional package independent of any one model or private checkout.
    package = type(model).__module__.rsplit(".", 1)[0]
    try:
        WindowGraphs = import_module(".umbp_window", package).WindowGraphs
    except (ImportError, AttributeError, OSError) as exc:
        return f"window adapter unavailable: {type(exc).__name__}"
    runner = worker.model_runner
    manager = runner.cudagraph_manager
    if (
        manager is None
        or not manager.graphs
        or set(manager.captured_token_counts()) != {1}
    ):
        return "expected native B1-only decode graph"
    if model.indexer_ahead is not None:
        return "existing indexer_ahead must remain untouched"
    ids = range(model.lookahead_start, len(model.layers))
    if any(
        layer.self_attn.impl.sparse_refill is not None
        for layer in model.layers[model.lookahead_start :]
    ):
        return "sparse session already installed"
    if config.mode == "hint" and groups is None:
        groups = [[i] for i in range(len(ids))]

    def create(count):
        return FileOwner(config, count, prompt // 16, directory, groups)

    # Owner outlives every graph. Unwind partial construction in reverse order.
    with ExitStack() as stack:
        try:
            factories, owner = stack.enter_context(
                window_hooks(config, ids, create=create)
            )
        except (OSError, MemoryError) as exc:
            return f"worker storage unavailable: {type(exc).__name__}"
        stack.callback(torch.cuda.synchronize)
        try:
            graphs = WindowGraphs(
                runner, model, prompt, steps, window_providers=factories, debug_width=0
            )
        except (OSError, MemoryError) as exc:
            # The constructor has not installed a graph. ExitStack synchronizes
            # and closes even partially bound queues before the driver receives
            # a reason. Capture failures below are deliberately not recoverable.
            return f"worker binding unavailable: {type(exc).__name__}"
        stack.callback(graphs.close)
        key = "verify" if verify else "ahead"
        with torch.inference_mode():
            graphs.capture(key)
        setattr(worker, _KEY, (owner, graphs, key, steps, stack.pop_all()))
    return None


def dispatch(worker, op, args):
    if op == "install":
        return _install(worker, **args)
    installed = getattr(worker, _KEY, None)
    if installed is None:
        if op == "close":
            return
        raise RuntimeError("no active installation")
    owner, graphs, key, steps, cleanup = installed
    if op == "close":
        delattr(worker, _KEY)
        cleanup.close()
    elif op == "begin":
        owner.begin()
        graphs.begin(key, 1, reuse=True)
    elif op == "end":
        total, ahead, misses, hits = graphs.end(steps)
        if total != ahead or total != steps * len(graphs.sessions):
            raise RuntimeError("unexpected graph fallback")
        report = owner.drained(misses)
        report.update(misses=misses, hits=hits, layer_steps=total)
        return report
    else:
        raise ValueError(op)
