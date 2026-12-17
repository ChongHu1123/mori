# Optional sparse KV planner

This package is independent of the MoRI build. It uses the existing
`SparseKV.bind_window(provider=...)` and engine `WindowGraphs(window_providers=...)`
hooks. It does not register an entry point or patch the worker, attention,
scheduler, RPC implementation or model classes. The engine adapter is for one
drained, offline B1 generation at a time.

## Install

Use the companion MoRI sparse window API and a compatible decoder. The
worker expects exactly one decoder defined in a model module with layers,
lookahead_start and indexer_ahead. Its package must provide a sibling
umbp_window module exporting WindowGraphs. An unsupported decoder will
fail preflight. Build separately from this directory.

```shell
python -m pip install .
```

Linux builds the native host callback with Python development headers, a
C++17 compiler and the Linux AIO headers. Runtime requirements for the file
provider include ROCm PyTorch, Triton and a worker-local filesystem supporting
anonymous or unlinked temporary files, preallocation and 4 KiB O_DIRECT.
The control API and opt-out path import only the standard library.

## Use with an existing offline engine LLM

Create the LLM normally. For the enabled path use one rank, DCP1, a single
unpartitioned model, FP8 KV, FULL_DECODE_ONLY with capture sizes [1],
no prefix caching, one uniform prefill and exactly one decode token per step.
Disable async scheduling and competing indexer-ahead owners. Keep the model
idle during installation, removal and between cohorts. Use a private scratch
directory accessible to the worker. The file descriptor stays inside the worker.

```python
from mori_sparse_planner import Options, optional, run_cohort
from vllm import SamplingParams


def generate(llm, prompts, worker_directory, sparse_config):
    # Each input is a separate list of exactly 4096 token IDs.
    params = SamplingParams(temperature=0, max_tokens=65, ignore_eos=True)
    options = Options.from_sparse_config(sparse_config)
    with optional(
        llm, options, directory=worker_directory, prompt=4096, steps=64
    ) as owner:
        for ids in prompts:
            if len(ids) != 4096:
                raise ValueError("unexpected prompt length")
            with run_cohort(owner) as stats:
                result = llm.generate([{"prompt_token_ids": ids}], params)
            # Release output only after the graph and I/O checks have passed.
            yield result, stats
```

Keep the iterator inside a managed lifetime and close it if consumption stops
early. No configuration or `{"enabled": True}` leaves the original provider
untouched. An example enabled configuration is

```json
{"enabled":true,"planner":{"mode":"auto","buffer_mib":8,"sample_batches":128,"sample_pages":128}}
```

- `off` is the default. No worker RPC, installation, graph, file, queue or
  telemetry is created. An application can also omit the package entirely and
  keep using its normal generation path.
- `blind` permutes the valid pages of each write segment using the configured seed.
- `auto` starts with blind placement. The native callback takes a worker-wide
  reservoir sample of nonempty miss batches and subsamples long batches. Only
  after drain does the policy score candidate distances and choose the next
  generation's layout. No device-specific latency target is inferred.
- `hint` accepts `groups=[[0,1],[2,3],...]` as a complete partition of anonymous
  source indices in binding order. engine defaults to independent sources. A
  shared group skews the starts of the corresponding sources. Equal selection
  indices never imply equal KV contents.

Use `on_unavailable="original"` to allow reported preflight rejections (for
example an unavailable storage directory) to preserve the existing route.
The default is `"error"`. Configuration, capture and in-flight failures raise.
Do not emit results from a failed generation. A failed cohort closes its
installation. This adapter does not install an online scheduler or support
streaming, request overlap, preemption or automatic multi-rank fallback.

## Resource and lifecycle contracts

- One stable logical-to-file page map costs four bytes per history page. The
  current logical domain fits in signed int32. A file is preallocated to the
  actual history size. Each cohort replaces the last one only after drain.
- The packing buffer is bounded by `buffer_mib` per worker domain. Sources are
  published once in binding order. Whole sources are grouped when they fit.
  A source larger than the budget spans consecutive segments. The last write
  includes only valid pages. The host transfer slice is at most 256 pages.
  A segment write must consume its view synchronously. A short write or failed
  seal prevents the reader from accepting that generation.
- The read queue splits large selections into Linux AIO submissions of at
  most 256 pages. The graph reads through a HIP host callback and pinned
  staging, followed by a device scatter. Read staging, device scratch and
  the original KV cache still scale with history. This is not a GPU-direct
  storage implementation or a total memory limit.
- Default auto sampling holds 128 × 128 int32 page IDs (64 KiB total across
  bindings), with hard limits of 4096 batches and 512 IDs per batch. Scratch
  for scoring is separate. Non-learning modes allocate no sample matrix.
  The worker reports counts and sizes only. No prompt or KV content is logged.
- `hooks.window_hooks` is the P1 seam for another MoRI-side factory. It yields
  the original provider map by identity on opt-out and owns the new provider
  for the full graph lifetime on opt-in. `placement.SegmentSink` accepts writes
  and a generation seal. `placement.Feedback` is the P2 policy seam for
  bounded, drained logical page batches with -1 padding. The file owner uses
  `Layout.observe` for this contract. Each engine callback is a single binding.
  A different adapter must supply a real co-read group to learn cross-source
  relationships or pass the optional hint.

## Tests

From the package root, run the portable tests first. For native tests, build
the extension in place and explicitly select a private, local scratch directory.

```shell
python -B -m unittest discover -s tests
python setup.py build_ext --inplace
PLANNER_TEST_DIR="$PWD" python -B -m unittest discover -s tests
```
