"""The bench's Holon backends as `holon serve` runs the model: in process with its host memory budget (an arm with a
host pool, e.g. `rows.place=token_embd:host`, needs one), and text prompts from a .gguf's own tokenizer."""
import pathlib
import sys

import gguf
import numpy as np
from holon.core import platform

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))          # (the backends import bench/driver.py as `driver`)
from backends import holon, text  # noqa: E402

sys.path.remove(str(ROOT / "bench"))


def test_in_process_holon_takes_serves_host_budget_unless_given(monkeypatch):
    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(holon, "Engine", lambda cfg: cfg)
    for given, want in (("", (40 << 30) - platform.host_headroom(64 << 30)), ("--host-memory 123", 123)):
        monkeypatch.setenv("HOLON_ENGINE_ARGS", given)
        assert holon.Backend("m", 1, 64, 16).engine.host_memory == want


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
