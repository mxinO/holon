"""`holon_judge kv-length`'s record: each arm's host memory as `holon serve` derives it, written "auto" (the derived
bytes read the host's RAM), and a given one as given. The engines and the judging are stubbed."""
import json
import pathlib
import types

import holon.core.assembly
import holon.core.engine
import pytest
from holon.core import plans, platform
from holon_judge import golden, kv_length
from holon_judge.__main__ import main


@pytest.mark.parametrize("given, want", [("", "auto"), ("--host-memory 123", 123)])
def test_kv_length_records_a_derived_host_budget_as_auto(given, want, tmp_path, monkeypatch):
    class Engine:
        def __init__(self, cfg):
            self.cfg = cfg

        def close(self):
            pass

    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(holon.core.engine, "Engine", Engine)
    monkeypatch.setattr(holon.core.assembly, "resolve_model", lambda plugins, cfg: (types.SimpleNamespace(
        tokenizer=lambda: None), None))
    monkeypatch.setattr(golden, "resolve_model", lambda model: pathlib.Path(model))
    monkeypatch.setattr(golden, "model_meta", lambda path: {"model": "m"})
    monkeypatch.setattr(golden, "hardware", lambda device: {})
    monkeypatch.setattr(plans, "plan_of", lambda engine: types.SimpleNamespace(plan_id="p"))
    monkeypatch.setattr(kv_length, "documents", lambda *args: [])
    monkeypatch.setattr(kv_length, "prompt_set", lambda docs, lengths: types.SimpleNamespace(prompts=[]))
    monkeypatch.setattr(kv_length, "record", lambda *args: (None, {}))
    monkeypatch.setattr(kv_length, "judge", lambda *args: {"passed": True})
    monkeypatch.setattr(kv_length, "table", lambda report: "")
    out = tmp_path / "kv.json"
    assert main(["kv-length", "--model", "m", "--lengths", "16", "--positions", "4", "--engine-args", given,
                 "--json", str(out)]) == 0
    assert {arm["host_memory"] for arm in json.loads(out.read_text())["arms"].values()} == {want}
