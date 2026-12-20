"""The task gate's runner (judge/tasks/run.py): `score` refuses runs that rendered an item's prompt differently (a
template may render the day's date, or other `--template-kwargs`), and `--template-kwargs` names a malformed token."""
import importlib.util
import pathlib
import sys

import pytest

_spec = importlib.util.spec_from_file_location("task_run", pathlib.Path(__file__).parents[1] / "tasks" / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


class _Bundle:
    """Renders the template's date into the ids, as Muse Glimmer's does."""

    class tokenizer:                                      # noqa: N801
        decode = staticmethod(lambda ids: "Final answer: B")

    def render_chat(self, messages, **kwargs):
        return [1, 2, int(str(kwargs["current_date"]).replace("-", ""))]


def test_score_refuses_runs_of_different_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "bundle_and_eos", lambda model: (_Bundle(), (0,)))
    monkeypatch.setattr(run, "llama", lambda a, prompts, eos: [{"tokens": [5], "finish": "stop", "wall_s": 0.0}
                                                               for _ in prompts])

    def main(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["run.py", *argv])
        run.main()

    for name, date in (("holon", "2026-12-18"), ("llama", "2026-12-18"), ("late", "2026-12-19")):
        main("generate", "--engine", "llama", "--model", "m.gguf", "--only", "reasoning-02", "--template-kwargs",
             f"reasoning_effort=high current_date={date}", "--out", str(tmp_path / f"{name}.jsonl"))
    score = ("score", "--only", "reasoning-02", "--out", str(tmp_path / "score.json"), "--answers")
    main(*score, f"holon={tmp_path / 'holon.jsonl'}", f"llama={tmp_path / 'llama.jsonl'}")
    with pytest.raises(SystemExit, match="reasoning-02: the runs rendered different prompts"):
        main(*score, f"holon={tmp_path / 'holon.jsonl'}", f"llama={tmp_path / 'late.jsonl'}")
    with pytest.raises(ValueError, match="'high' is not key=value"):
        run.template_kwargs("high")
