"""`bench/offload_ctx.py compare` (docs/dev/v1-qwen4-lookup.md D8), which decides that milestone's acceptance 2 and 3:
each arm's window ends with the step that emitted the last common token (a step's tokens share a stamp), a request
parted before `least` common tokens is reported, not judged, a short reply alike to its end is judged whole, and a
kind pools its judged requests, and again with each one's ratio capped at 1 (no gain pays for another's loss)."""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))          # (it imports bench/run.py's record helpers as `run`)
spec = importlib.util.spec_from_file_location("offload_ctx", ROOT / "bench/offload_ctx.py")
offload_ctx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offload_ctx)
sys.path.remove(str(ROOT / "bench"))


def _arm(ids, stamps, prompt_ms=None):
    return {"ids": ids, "stamps": stamps, "prefill_tps": 1000.0} | ({"prompt_ms": prompt_ms} if prompt_ms else {})


def test_compare_ends_windows_at_steps_and_pools_kinds():
    base = {"a/long": _arm(list(range(6)), [0, 10, 20, 30, 40, 50], [10, 12, 30]),
            "a/parted": _arm([1, 2, 3, 4], [0, 10, 20, 30]),
            "a/slow": _arm([1, 2, 3], [0, 10, 20]),
            "b/short": _arm([5, 6, 7], [0, 10, 20])}
    arm = {"a/long": _arm([0, 1, 2, 3, 9, 9], [0, 10, 10, 10, 10, 20], [12, 11, 13]),  # parts at 4, mid-step
           "a/parted": _arm([1, 7, 7, 7], [0, 5, 5, 5]),
           "a/slow": _arm([1, 2, 3], [0, 20, 40]),                                        # half the speed
           "b/short": _arm([5, 6, 7], [0, 5, 10])}
    rows = [{"round": 0, "arm": "mtp", "results": base}, {"round": 0, "arm": "hyb", "results": arm}]
    got = offload_ctx.compare(rows, "mtp", "hyb", least=3)[0]
    cells = got["cells"]
    # a/long: common prefix 4; the base's window ends at token 3 (3 tokens, 30 ms), the arm's at the end of the step
    # that emitted token 3 (token 4: 4 tokens, 10 ms), not cut inside it
    assert cells["a/long"] == {"parted": 4, "prefill": 1.0, "prompt": 1.0, "decode": 4.0}
    assert cells["a/parted"] == {"parted": 1, "prefill": 1.0}                              # under `least`: reported
    assert cells["b/short"]["decode"] == 2.0                                               # alike to its end: whole
    assert cells["a/slow"]["decode"] == 0.5
    # kind a pooled: 6 tokens in 50 ms against 5 in 50 ms; capped: 50 ms of base over 30 / 1 + 20 / 0.5
    assert got["kinds"]["a"] == {"decode": 1.2, "capped": round(50 / 70, 4), "judged": round(7 / 13, 3)}
    assert got["kinds"]["b"] == {"decode": 2.0, "capped": 1.0, "judged": 1.0}
    assert got["decode"] == round((1.2 * 2.0) ** 0.5, 4)
