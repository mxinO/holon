"""Session-wide test environment, set before any test module initializes CUDA (docs/dev/release.md §22).

- The suite sharded over idle GPUs with pytest-xdist: with several GPUs in CUDA_VISIBLE_DEVICES, worker `gw<n>`
  keeps the n-th of them (cycling), so each worker has one GPU to itself, and its share of the CPUs for torch's
  threads (the CPU-engine tests ran up to 30× slower with every worker using all of them):

      CUDA_VISIBLE_DEVICES=0,1,2,3 pytest -m "" -n 4 --dist loadfile

  With fewer GPUs listed than workers, workers share GPUs (warned). A worker keeps its session fixtures, e.g.
  plugins/tests' shared Qwen3-0.6B engine (≈ 2 GB of VRAM), until it ends, in every worker that ran a test using it.

- FlashInfer's JIT modules cached per environment: their build files name the environment's paths, so environments
  sharing the home directory's cache (one per worktree) rebuild every module the other one built last.

- Two per-engine costs the suite pays hundreds of times, paid once: a GPU engine's start pins its units' code
  (`Engine._jit_marker`), parsing every source file (≈ 1 s an engine), so the parse is cached on each file's bytes; and
  what imports and collection made (≈ 0.44 M objects) is frozen out of the garbage collector, so plugins/tests'
  per-test collection walks only what tests made since (≈ 0.12–0.25 s a test before).

- A test engine leaves its warm-up marker even when some of its kernels loaded before its start, as every start did
  before docs/dev/v1-draft-start.md D9 (iv), so later builds of its plan replay the recorded steps rather than each
  warming up in full: a start now writes one only when every kernel it launched also loaded in it (else its loaded
  bytes would be short), which a test process, loading kernels for earlier engines, never meets. The steps are still
  every step that launched a kernel. A test marked `strict_warm_marker` (D9's own) keeps the rule."""
import functools
import gc
import importlib
import os
import sys

import pytest

os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", sys.prefix)
if worker := os.environ.get("PYTEST_XDIST_WORKER"):
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, len(os.sched_getaffinity(0)) // workers)))
    if "," in (gpus := os.environ.get("CUDA_VISIBLE_DEVICES", "")):
        ids = gpus.split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = ids[int(worker.removeprefix("gw")) % len(ids)]


def pytest_configure(config: pytest.Config) -> None:
    from holon.core import plans

    plans._python = functools.lru_cache(maxsize=4096)(plans._python)  # on the bytes: an edited unit hashes anew
    from holon.core.executor import Executor

    Executor.state_memory = _test_marks(Executor.state_memory)
    config.addinivalue_line("markers", "strict_warm_marker: a start writes its warm-up marker only when every "
                            "kernel it launched loaded in it (D9 (iv)), as served")
    workers = getattr(config.option, "numprocesses", None)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    if "PYTEST_XDIST_WORKER" not in os.environ and isinstance(workers, int) and workers > len(gpus):
        config.issue_config_time_warning(pytest.PytestConfigWarning(
            f"{workers} workers and {len(gpus) or 'no'} GPUs listed in CUDA_VISIBLE_DEVICES: workers share GPUs "
            "(list one idle GPU per worker)"), stacklevel=2)


_STRICT = [False]        # a `strict_warm_marker` test running


def _test_marks(state_memory):
    """Test engines keep their warm-up's recorded steps even when an earlier test in the process loaded some kernel
    first (unless `strict_warm_marker`). Such a marker, written to the run's Triton cache (the user's unless
    `TRITON_CACHE_DIR` is set), carries short `loaded` bytes, so a later start of that plan over-reserves slack."""
    @functools.wraps(state_memory)
    def wrapper(self, ledger, fraction, steps=None, given=None):
        recorded = []
        warm_up = self.warm_up
        self.warm_up = lambda *a: (warm_up(*a), recorded.append(self.warm_steps))[0]
        try:
            out = state_memory(self, ledger, fraction, steps, given)
        finally:
            del self.warm_up
        if steps is None and self.warm_steps is None and recorded and not _STRICT[0]:
            self.warm_steps = recorded[0]
        return out
    return wrapper


@pytest.fixture(autouse=True)
def _strict_warm_marker(request):
    _STRICT[0] = request.node.get_closest_marker("strict_warm_marker") is not None
    yield
    _STRICT[0] = False


@pytest.fixture(scope="session", autouse=True)
def _frozen_imports():
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


@pytest.fixture(scope="module", autouse=True)
def _prebuilt(request):
    """The engine never compiles (a missing prebuilt module raises `HostError` naming the add-on and `holon
    prebuild`), so a test module lists the native extensions it needs in `PREBUILT` (e.g. `("expert_io",)`) and any
    missing one is built here for the visible GPU's SM, into the user cache, before its tests run: a fresh cache does
    not fail them."""
    names = getattr(request.module, "PREBUILT", ())
    if not names:
        return
    import torch
    if not torch.cuda.is_available():
        return
    major, minor = torch.cuda.get_device_capability()
    build_missing(names, 10 * major + minor)


def build_missing(names, sm: int) -> None:
    """Build each of the extensions `names` whose `load` finds no module for `sm` (a `HostError`); ggml_cpu, keyed by
    CPU tier rather than SM, has its missing tiers built by its prebuild."""
    from holon.api import HostError

    for name in names:
        if name == "ggml_cpu":
            importlib.import_module("holon_plugins.kernels.ggml_cpu.prebuild").main([])
            continue
        ext = importlib.import_module(f"holon_plugins.kernels.{name}.extension")
        try:
            ext.load(sm)
        except HostError:
            ext.build(sm, os.cpu_count()) if name == "ggml_cuda" else ext.build(sm)
