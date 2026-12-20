"""The bench's Holon engines as `holon serve` runs the model: every in-process tool with its host memory budget (an arm
with a host pool, e.g. `rows.place=token_embd:host`, needs one) and records naming it "auto", perf_smoke's arms
with one budget, and text prompts from a .gguf's own tokenizer."""
import argparse
import asyncio
import contextlib
import importlib
import json
import pathlib
import runpy
import sys

import gguf
import holon.core.engine
import holon.core.supervisor
import numpy as np
import pytest
from holon.core import platform

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))          # (the tools import bench/run.py, bench/driver.py, … by name)
from backends import text  # noqa: E402

MAINS = {"llama_bench", "clock_check", "holon_tg", "fusion_ab", "step_profile", "mixed_step", "prefill_idle"}
CALLS = {"backends.holon", "gate_cost", "fp8_kernels", "ledger", "timeline", "processor_overhead", "restart"}
SCRIPTS = {"loan_need", "decode_kernels", "decode_overlap"}       # (they run on import: run here, not imported)
FLAGLESS = {"fp8_kernels", "processor_overhead", "restart", "decode_kernels", "decode_overlap"}   # (their own config)
MODULES = {name: importlib.import_module(name) for name in sorted(MAINS | CALLS | {"perf_smoke", "serve_memory"})}
sys.path.remove(str(ROOT / "bench"))


class Built(Exception):
    """Raised by the stub Engine (and supervisor) with the config the tool built."""


def _build(name: str, given: str, monkeypatch) -> None:
    """Run `name` up to its Engine with `given` engine flags."""
    module = MODULES.get(name)
    monkeypatch.setattr(sys, "path", [str(ROOT / "bench"), *sys.path])     # (as `python bench/<tool>.py`)
    if name == "backends.holon":
        monkeypatch.setenv("HOLON_ENGINE_ARGS", given)
        module.Backend("m", 1, 64, 16)
    elif name == "gate_cost":
        module._engine(argparse.Namespace(model="m", engine_args=given), "none", None)
    elif name in ("ledger", "timeline"):
        module.engine("m", given)
    elif name == "fp8_kernels":
        module.q8_0_profile("m")
    elif name == "processor_overhead":
        module.measure("m", False, None)
    elif name == "restart":
        asyncio.run(module.measure("m", 1, 1))
    elif name in MAINS:
        monkeypatch.setattr(sys, "argv", [name, "--model", "m", "--engine-args", given])
        module.main()
    else:
        argv = ["m", given, "r.json"] if name == "loan_need" else ["--model", "m"]
        monkeypatch.setattr(sys, "argv", [name, *argv])
        runpy.run_path(str(ROOT / "bench" / f"{name}.py"))


@pytest.mark.parametrize("name", sorted(MAINS | CALLS | SCRIPTS))
def test_in_process_holon_takes_serves_host_budget_unless_given(name, monkeypatch):
    def engine(cfg, *args, **kw):
        raise Built(cfg)

    @contextlib.asynccontextmanager
    async def supervised(configs, *args, **kw):
        raise Built(configs[0][0])
        yield

    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(holon.core.engine, "Engine", engine)            # (tools importing it where they build)
    monkeypatch.setattr(holon.core.supervisor, "supervised", supervised)
    if hasattr(MODULES.get(name), "Engine"):
        monkeypatch.setattr(MODULES[name], "Engine", engine)
    cases = [("", (40 << 30) - platform.host_headroom(64 << 30)), ("--host-memory 123", 123)]
    for given, want in cases[:1] if name in FLAGLESS else cases:
        with pytest.raises(Built) as built:
            _build(name, given, monkeypatch)
        cfg = built.value.args[0]
        assert cfg.host_memory == want
        assert MODULES["backends.holon"].recorded(cfg)["host_memory"] == (want if given else "auto")


def test_perf_smoke_gives_both_arms_one_host_memory(monkeypatch):
    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    budget = (40 << 30) - platform.host_headroom(64 << 30)
    smoke = MODULES["perf_smoke"]
    assert smoke.engine_args("--max-seqs 2") == f"--max-seqs 2 --host-memory {budget}"
    assert smoke.engine_args("--host-memory=123 --max-seqs 2") == "--host-memory=123 --max-seqs 2"


@pytest.mark.parametrize("given, want", [({}, "auto"), ({"host_memory": 123}, 123), ({"host_memory": 0}, 0)])
def test_serve_memory_records_a_derived_host_budget_as_auto(given, want, tmp_path, monkeypatch):
    from holon.core import cli
    from holon.core.executor import Executor
    from holon.core.memory import Ledger

    class Engine:
        def __init__(self, cfg):
            self.cfg = cfg

        def close(self):
            pass

    async def serve(argv):                   # `holon serve` as far as the engine: its budget read, then the start
        cli.host_budget(given)
        async with cli.engine_process(holon.core.engine.EngineConfig(model="m")):
            pass

    module = MODULES["serve_memory"]
    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(holon.core.engine, "Engine", Engine)
    monkeypatch.setattr(module, "run", lambda engine, a, rec: True)
    monkeypatch.setattr(module.gc, "freeze", lambda: None)
    for owner, names in ((cli, ("_main", "host_budget", "engine_process")), (Executor, ("slack", "capture_graphs")),
                         (Ledger, ("_pin_paged",)), (platform, ("held_memory",))):
        for name in names:                   # (serve_memory replaces them: restored after)
            monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(cli, "_main", lambda argv: asyncio.run(serve(argv)))
    monkeypatch.setattr(sys, "argv", ["serve_memory", "m", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit):
        module.main()
    host = json.loads((tmp_path / "r.json").read_text())["host"]
    assert host["budget"] == want and host["derived"] == (not given) and not {"available", "total"} & set(host)


def test_text_prompts_read_a_ggufs_own_tokenizer(tmp_path):
    w = gguf.GGUFWriter(path := tmp_path / "m.gguf", "llama")      # no tokenizer.json beside it
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(["a", "b", "Ġ", "Ġa", "<|end|>"])
    w.add_token_merges(["Ġ a"])
    w.add_token_types([1, 1, 1, 1, 3])
    w.add_tensor("t", np.zeros((2, 32), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    prompts = text.Prompts(str(path))
    assert prompts.tok.decode([3, 1]) == " ab" and prompts.stand_in == 3
