"""Lock files and lock history (design §4.4): format round trip, append/newest/heads, nearest-class fallback."""
import dataclasses

import pytest
import torch
from holon.api import Binding, Fingerprint, Lock, Plan, UnitPin
from holon.core import plans
from holon_tools import locks

MODEL = "org/model@0123456789abcdef"


def _plan(cls="rtx-a5000/cu130-torch2.11", decode="kernels.fast", src="aaaa", commit="c1", step=4096) -> Plan:
    facts = {"heads": 4, "eps": 1e-6, "theta": 1e6, "dtype": "bfloat16", "quoted \"key\"": True}
    return Plan(model_id=MODEL, fingerprint_class=cls, recipe="sha256:r", commit=commit, uv_lock="none",
                units={"holon": UnitPin("0.0.1", "core"), "std.ops": UnitPin("1.0.0", src, "sha256:sem"),
                       "kernels.fast": UnitPin("1.0.0", "ffff")},
                sites={"kv/attention.paged_decode@1": Binding(decode, {"facts": facts, "props": ["deterministic"]}),
                       "std.ops.rmsnorm[dim=64]/rmsnorm@1": Binding("std.ops", {"facts": facts, "props": []})},
                engine={"dtype": "bfloat16", "max_step_tokens": step, "cuda_graphs": True})


def test_lock_round_trip_is_exact():
    lock = Lock(_plan(), "sha256:snap", ("std.ops.rmsnorm[dim=64]/rmsnorm@1",), sm=86, vram_gib=24)
    text = locks.dumps(lock)
    back = plans.loads(text)
    assert back.plan.plan_id == lock.plan.plan_id and locks.dumps(back) == text
    assert (back.snapshot, back.uncovered, back.sm, back.vram_gib) == (lock.snapshot, lock.uncovered, 86, 24)
    assert plans.loads(locks.dumps(Lock(_plan()))).snapshot is None


def test_round_trip_of_nested_tuples_and_unicode():
    plan = _plan()
    odd = Binding("kernels.fast", {"facts": {"shape": (1, (2, 3)), "név": "ünï\tcode", "neg": -1.5e-300},
                                   "launch": {"tiles": [64, 128], "split": {"k": 2}}})
    plan = dataclasses.replace(plan, sites=plan.sites | {"ü site/rmsnorm@1": odd})
    back = plans.loads(locks.dumps(Lock(plan)))
    assert back.plan.plan_id == plan.plan_id


@pytest.mark.parametrize("edit", [('"kernels.fast" }', '"std.mixers.gqa" }'),     # a binding (in the plan)
                                  ("sm = 86", "sm = 89"),                           # verification results
                                  ('trace = "sha256:snap"', 'trace = "sha256:other"'),
                                  ("uncovered = [", 'uncovered = ["kv/attention.paged_decode@1", ')])
def test_hand_edits_are_rejected(tmp_path, edit):
    text = locks.dumps(Lock(_plan(), "sha256:snap", ("std.ops.rmsnorm[dim=64]/rmsnorm@1",), sm=86))
    assert edit[0] in text
    path = tmp_path / "1.lock"
    path.write_text(text.replace(*edit))
    with pytest.raises(ValueError, match="edited by hand"):
        plans.read(path)
    path.write_text(text.replace("# Written", "# A comment edit is harmless. Written"))
    assert plans.read(path).sm == 86


def test_unwritable_values_fail_loudly():
    bad = dataclasses.replace(_plan(), sites={"s/rmsnorm@1": Binding("x", {"facts": {"none": None}})})
    with pytest.raises(TypeError, match="NoneType"):
        locks.dumps(Lock(bad))


def test_history_append_newest_heads(tmp_path):
    cls = "rtx-a5000/cu130-torch2.11"
    assert plans.newest(tmp_path, MODEL, cls) is None
    first = locks.append(tmp_path, Lock(_plan()))
    second = locks.append(tmp_path, Lock(_plan(decode="std.mixers.gqa")))
    assert (first.name, second.name) == ("1.lock", "2.lock")
    assert first.relative_to(tmp_path).as_posix() == f"{MODEL}/{cls}/1.lock"
    assert plans.newest(tmp_path, MODEL, cls).plan.sites["kv/attention.paged_decode@1"].impl == "std.mixers.gqa"
    assert plans.history(tmp_path, MODEL, cls) == [first, second]      # rollback = the one before the newest
    locks.append(tmp_path, Lock(_plan(cls="rtx-4090/cu130-torch2.11")))
    assert sorted(lk.plan.fingerprint_class for lk in locks.heads(tmp_path)) == ["rtx-4090/cu130-torch2.11", cls]
    with pytest.raises(ValueError, match="not a model id"):
        plans.history(tmp_path, "../escape", cls)


def test_nearest_class_prefers_own_then_same_gpu_then_same_sm(tmp_path):
    fp = Fingerprint(gpu="rtx-3090", sm=86, vram_gib=24, toolchain="cu130-torch2.11")
    assert plans.nearest_class(tmp_path, MODEL, fp) is None
    locks.append(tmp_path, Lock(_plan(cls="rtx-5090/cu130-torch2.11"), sm=120))
    assert plans.nearest_class(tmp_path, MODEL, fp)[0].plan.fingerprint_class == "rtx-5090/cu130-torch2.11"
    locks.append(tmp_path, Lock(_plan(cls="rtx-a5000/cu128-torch2.10"), sm=86))
    lock, unverified, path = plans.nearest_class(tmp_path, MODEL, fp)
    assert path.parent.name == "cu128-torch2.10" and path.name == "1.lock"
    assert lock.plan.fingerprint_class == "rtx-a5000/cu128-torch2.10" and unverified       # same SM beats toolchain
    locks.append(tmp_path, Lock(_plan(cls="rtx-3090/cu128-torch2.10"), sm=86))
    assert plans.nearest_class(tmp_path, MODEL, fp)[0].plan.fingerprint_class == "rtx-3090/cu128-torch2.10"
    locks.append(tmp_path, Lock(_plan(cls=fp.cls), sm=86))
    lock, unverified, _ = plans.nearest_class(tmp_path, MODEL, fp)
    assert lock.plan.fingerprint_class == fp.cls and not unverified


@pytest.mark.parametrize("sm, vram, lender", [
    (120, 96, "rtx-5090"),     # both SM 120 locks fit: the nearer VRAM (an RTX PRO 6000 serves the resident one)
    (120, 24, "rtx-5080"),     # the RTX 5090's does not fit
    (89, 16, "rtx-4090"),      # the same SM comes before fitting
    (86, 24, "rtx-4090"),      # no SM 86 lock: of those that fit, the nearer VRAM
])
def test_nearest_class_borrows_the_class_that_fits_nearest(tmp_path, sm, vram, lender):
    for cls, lock_sm, lock_vram in (("rtx-5080", 120, 16), ("rtx-5090", 120, 32), ("rtx-4090", 89, 24)):
        locks.append(tmp_path, Lock(_plan(cls=f"{cls}/cu130-torch2.11"), sm=lock_sm, vram_gib=lock_vram))
    fp = Fingerprint(gpu="other", sm=sm, vram_gib=vram, toolchain="cu130-torch2.11")
    lock, unverified, _ = plans.nearest_class(tmp_path, MODEL, fp)
    assert lock.plan.fingerprint_class == f"{lender}/cu130-torch2.11" and lock.vram_gib and unverified


def test_nearest_class_prefers_the_cpu_tier_then_no_tier_then_another_tier(tmp_path):
    """A lock running CPU kernels has the CPU's tier in its class (docs/dev/v1-offload.md S5): a host of tier t takes
    `gpu+t/…`, then `gpu/…` (both verified), then another tier's lock, unverified."""
    fp = Fingerprint(gpu="rtx-5080", sm=120, vram_gib=16, toolchain="cu130-torch2.11", cpu_isa="x86-avx2")
    assert plans.lock_class(fp, cpu_kernels=True) == "rtx-5080+x86-avx2/cu130-torch2.11"
    assert plans.lock_class(fp, cpu_kernels=False) == plans.lock_class(dataclasses.replace(fp, cpu_isa=""), True) \
        == fp.cls
    want = []
    for cls in ("rtx-5080+x86-avx512/cu130-torch2.11", fp.cls, "rtx-5080+x86-avx2/cu130-torch2.11"):
        locks.append(tmp_path, Lock(_plan(cls=cls), sm=120))
        lock, unverified, _ = plans.nearest_class(tmp_path, MODEL, fp)
        want.append((lock.plan.fingerprint_class, unverified))
    assert want == [("rtx-5080+x86-avx512/cu130-torch2.11", True), (fp.cls, False),
                    ("rtx-5080+x86-avx2/cu130-torch2.11", False)]


def test_outdated_locks_are_served_unverified_after_current_ones(tmp_path):
    """Design §4.4: a lock pinning the installed code first, from any class; then one pinning other code, unverified
    even on its own class; never one pinning a unit that is not installed."""
    fp = Fingerprint(gpu="rtx-a5000", sm=86, vram_gib=24, toolchain="cu130-torch2.11")
    locks.append(tmp_path, Lock(_plan(src="old"), sm=86))
    locks.append(tmp_path, Lock(_plan(cls="rtx-3090/cu130-torch2.11", src="new"), sm=86))
    current = {"holon": "core", "std.ops": "new", "kernels.fast": "ffff"}
    lock, unverified, _ = plans.nearest_class(tmp_path, MODEL, fp, current)
    assert lock.plan.fingerprint_class == "rtx-3090/cu130-torch2.11" and unverified
    lock, unverified, _ = plans.nearest_class(tmp_path, MODEL, fp, current | {"std.ops": "newer"})
    assert lock.plan.fingerprint_class == fp.cls and unverified and plans.outdated(lock, current) == ["std.ops"]
    assert plans.nearest_class(tmp_path, MODEL, fp, {"holon": "core", "std.ops": "new"}) is None


def test_diff_lists_changed_units_and_sites():
    a, b = _plan(), _plan(decode="std.mixers.gqa", src="bbbb", commit="c2", step=512)
    d = plans.diff(a, b)
    assert sorted(d) == ["commit", "engine:max_step_tokens", "site:kv/attention.paged_decode@1", "unit:std.ops"]
    assert d["unit:std.ops"][1].src == "bbbb" and d["engine:max_step_tokens"] == (4096, 512)
    smaller = dataclasses.replace(a, units={k: v for k, v in a.units.items() if k != "kernels.fast"})
    assert plans.diff(a, smaller) == {"unit:kernels.fast": (a.units["kernels.fast"], None)}
    assert plans.diff(a, a) == {}


def test_lock_overrides_rebuild_settings_and_prefer_each_op():
    assert plans.lock_overrides(Lock(_plan())) == {
        "dtype": torch.bfloat16, "max_step_tokens": 4096, "cuda_graphs": True,
        "kernel_preferences": {"attention.paged_decode": "kernels.fast", "rmsnorm": "std.ops"}}
    plan = _plan()       # an op bound to two providers (preferences are per op) is left to default priority
    split = dataclasses.replace(plan, sites=plan.sites | {"other/rmsnorm@1": Binding("kernels.fast")})
    assert plans.lock_overrides(Lock(split))["kernel_preferences"] == {"attention.paged_decode": "kernels.fast"}


def test_uncovered_sites_lack_determinism():
    assert locks.uncovered(_plan()) == ("std.ops.rmsnorm[dim=64]/rmsnorm@1",)


def test_source_records_the_revision_once(tmp_path, monkeypatch):
    """`source.toml` (`locks.record_source`): from the hub-cache path a lock was measured on (a file in a snapshot's
    subdirectory included), the commit and its date (UTC); written once, never edited; not written offline, nor for
    another build (naming both) or another repository (a mirror); nothing for a local path."""
    import datetime

    import huggingface_hub
    from huggingface_hub import constants

    commits = []
    plus2 = datetime.timezone(datetime.timedelta(hours=2))

    def listed(api, repo, revision):
        commits.append((repo, revision))
        return [type("Commit", (), {"created_at": datetime.datetime(2025, 7, 1, 14, 30, 5, 7, plus2)})()]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_commits", listed)
    model_id, rev = "org/repo/M-Q4_K_M@0123456789abcdef", "a" * 40
    snapshot = tmp_path / "hub" / "models--org--repo" / "snapshots" / rev
    gguf, path = snapshot / "Q4" / "M-Q4_K_M.gguf", tmp_path / "plans" / model_id / "source.toml"
    plans_dir = tmp_path / "plans"
    assert locks.record_source(plans_dir, model_id, tmp_path / "M.gguf", model_id) == ""
    assert f"is org/repo/M-Q4_K_M@fedcba9876543210, not the lock's {model_id}" in locks.record_source(
        plans_dir, model_id, gguf, "org/repo/M-Q4_K_M@fedcba9876543210")
    mirror = "org/mirror/M-Q4_K_M@0123456789abcdef"
    assert f"org/repo is not {mirror}'s repository" in locks.record_source(plans_dir, mirror, gguf, model_id)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)                 # offline: nothing written, no hub call
    assert "revision not recorded (offline)" in locks.record_source(plans_dir, model_id, gguf, model_id)
    assert not path.exists() and commits == []
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert "wrote" in locks.record_source(plans_dir, model_id, gguf, model_id) and commits == [("org/repo", rev)]
    text = path.read_text()
    assert text.startswith("# Written by the holon tools; never edit by hand\n")
    assert plans.source(plans_dir, model_id) == {"revision": rev, "date": datetime.datetime(2025, 7, 1, 12, 30, 5,
                                                                                            tzinfo=datetime.UTC)}
    other = tmp_path / "hub" / "models--org--repo" / "snapshots" / ("b" * 40) / "M-Q4_K_M.gguf"
    assert "this lock's revision is bbbb" in locks.record_source(plans_dir, model_id, other, model_id)
    assert "kept" in locks.record_source(plans_dir, model_id, gguf, model_id) and path.read_text() == text
    hf = tmp_path / "hub" / "models--org--hf" / "snapshots" / rev                    # a safetensors directory
    assert "wrote" in locks.record_source(plans_dir, "org/hf@0123456789abcdef", hf, "org/hf@0123456789abcdef")
