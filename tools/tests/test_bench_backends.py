"""The bench's Holon engines as `holon serve` runs the model: every in-process tool with its host memory budget (an arm
with a host pool, e.g. `rows.place=token_embd:host`, needs one), and text prompts from a .gguf's own tokenizer."""
import argparse
import importlib
import pathlib
import sys

import gguf
import holon.core.engine
import numpy as np
import pytest
from holon.core import platform

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))          # (the tools import bench/run.py, bench/driver.py, … by name)
from backends import text  # noqa: E402

TOOLS = {"backends.holon", "llama_bench", "clock_check", "holon_tg", "gate_cost", "fusion_ab", "fp8_kernels"}
MODULES = {name: importlib.import_module(name) for name in sorted(TOOLS)}
sys.path.remove(str(ROOT / "bench"))


class Built(Exception):
    """Raised by the stub Engine with the config the tool built."""


def _build(name: str, given: str, monkeypatch) -> None:
    """Run `name` up to its Engine with `given` engine flags."""
    module = MODULES[name]
    if name == "backends.holon":
        monkeypatch.setenv("HOLON_ENGINE_ARGS", given)
        module.Backend("m", 1, 64, 16)
    elif name == "gate_cost":
        module._engine(argparse.Namespace(model="m", engine_args=given), "none", None)
    elif name == "fp8_kernels":
        monkeypatch.setattr(sys, "path", list(sys.path))       # (it puts bench/ on the path)
        module.q8_0_profile("m")                     # (its own flags only)
    else:
        monkeypatch.setattr(sys, "argv", [name, "--model", "m", "--engine-args", given])
        module.main()


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_in_process_holon_takes_serves_host_budget_unless_given(name, monkeypatch):
    def engine(cfg, *args, **kw):
        raise Built(cfg)

    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(holon.core.engine, "Engine", engine)            # (tools importing it where they build)
    if hasattr(MODULES[name], "Engine"):
        monkeypatch.setattr(MODULES[name], "Engine", engine)
    cases = [("", (40 << 30) - platform.host_headroom(64 << 30)), ("--host-memory 123", 123)]
    for given, want in cases[:1] if name == "fp8_kernels" else cases:
        with pytest.raises(Built) as built:
            _build(name, given, monkeypatch)
        assert built.value.args[0].host_memory == want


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
