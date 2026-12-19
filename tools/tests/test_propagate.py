"""`propagate`: the outcomes of design §4.6 with scripted checks, and the command line end to end on a CPU model."""
import argparse
import dataclasses
import pathlib
import weakref

import pytest
import torch
from holon.api import Binding, Fingerprint, Lock, Plan, UnitPin
from holon.core import plans
from holon.core.engine import EngineConfig
from holon.core.memory import Ledger
from holon.core.plugins import PluginSet
from holon_judge import golden
from holon_judge.snapshot import Snapshot
from holon_tools import locks, propagate
from holon_tools.__main__ import _start, main

SITE = "kv/attention.paged_decode@1"
FP = Fingerprint("rtx-a5000", 86, 24, "cu130-torch2.11")


def _plan(src="aaaa", commit="c1", props=("deterministic",)) -> Plan:
    return Plan("org/m@1", "rtx-a5000/cu130-torch2.11", "sha256:r", commit, "none",
                {"holon": UnitPin("0.0.1", "core"), "kern": UnitPin("1.0.0", src)},
                {SITE: Binding("kern", {"facts": {"heads": 4}, "props": list(props)})})


def _snap(token=7) -> Snapshot:
    return Snapshot(streams=[[[token, 8]]], steps=[[], [[0, 0, f"{token:064x}"]]])


@dataclasses.dataclass
class Scripted:
    """Checks that return given results and count how often each ran."""

    new: Plan
    snaps: list
    l2_passed: bool = True
    calls: list = dataclasses.field(default_factory=list)

    def plan(self):
        self.calls.append("plan")
        return self.new

    def snapshot(self):
        self.calls.append("snapshot")
        return self.snaps.pop(0)

    def l2(self):
        self.calls.append("l2")
        return self.l2_passed, "L2 " + ("PASS" if self.l2_passed else "FAIL")

    def judged(self):
        return {"form": "reference", "recordings": ["m/v1-reference.safetensors@" + "ab" * 32],
                "budgets": ["m/v1-reference.budgets.json@" + "cd" * 32]}


@pytest.fixture
def current():
    return Lock(_plan(), propagate.trace_hash(_snap()), (), sm=86)


def test_unchanged_closure_writes_nothing(current):
    checks = Scripted(_plan(commit="c2"), [])
    out = propagate.decide(current, checks, FP)
    assert out.verdict == "unchanged" and out.lock is None and checks.calls == ["plan"]


def test_identical_snapshot_advances_without_l2(current):
    checks = Scripted(_plan(src="bbbb", commit="c2"), [_snap(), _snap()])
    out = propagate.decide(current, checks, FP)
    assert out.verdict == "advance" and checks.calls == ["plan", "snapshot", "snapshot"]
    assert out.lock.snapshot == current.snapshot and out.lock.plan.units["kern"].src == "bbbb"
    assert list(out.changes) == ["commit", "unit:kern"]


def test_identical_snapshot_with_a_settings_change_needs_approval_without_l2(current):
    # e.g. a longer max_model_len: the trace cannot show the pools' margin at it
    plan = dataclasses.replace(_plan(src="bbbb"), engine={"max_model_len": 49152})
    checks = Scripted(plan, [_snap(), _snap()])
    out = propagate.decide(current, checks, FP)
    assert out.verdict == "approve" and "l2" not in checks.calls and out.lock.snapshot == current.snapshot
    assert out.evidence[0].endswith("not only code changed: ['engine:max_model_len'] (an approval; no L2)")


@pytest.mark.parametrize("plan, snaps, ok, says", [
    (_plan(commit="c2"), [_snap(), _snap()], True, "byte-identical"),       # another install of the same code
    (_plan(commit="c2"), [_snap(9), _snap(9)], False, "differs from the lock's"),
    (_plan(src="bbbb"), [_snap(), _snap()], False, "unit:kern"),            # the plan built here is another
    (_plan(), [_snap(), _snap(9)], False, "not run-identical"),
])
def test_verify_checks_the_lock_and_writes_nothing(current, plan, snaps, ok, says):
    checks = Scripted(plan, snaps)
    got, lines = propagate.verify(current, checks)
    assert got is ok and checks.calls == ["plan", "snapshot", "snapshot"] and any(says in line for line in lines)


def test_bounded_change_needs_approval(current):
    out = propagate.decide(current, Scripted(_plan(src="bbbb"), [_snap(9), _snap(9)]), FP, previous=_snap())
    assert out.verdict == "approve" and out.lock.snapshot == propagate.trace_hash(_snap(9))
    assert out.evidence == ["snapshot trace differs from the lock's: step 1: deltas differ for (request, sequence) "
                            "[(0, 0)]", "trace covered step widths -, prefix tokens saved -", "L2 PASS"]


def test_l2_failure_fails(current):
    out = propagate.decide(current, Scripted(_plan(src="bbbb"), [_snap(9), _snap(9)], l2_passed=False), FP)
    assert out.verdict == "fail" and out.lock is None and out.evidence[-1] == "L2 FAIL"


@pytest.mark.parametrize("runs", [2, 3])
def test_a_snapshot_that_is_not_run_identical_fails(current, runs):
    checks = Scripted(_plan(src="bbbb"), [_snap(9)] * (runs - 1) + [_snap(10)])     # the opt-in third run decides
    out = propagate.decide(current, checks, FP, runs=runs)
    assert out.verdict == "fail" and "not run-identical" in out.evidence[0] and "l2" not in checks.calls
    assert checks.calls.count("snapshot") == runs


def test_changed_uncovered_site_never_advances():
    racy = _plan(props=())
    current = Lock(racy, propagate.trace_hash(_snap()), locks.uncovered(racy), sm=86)
    out = propagate.decide(current, Scripted(_plan(src="bbbb", props=()), [_snap(), _snap()]), FP)
    assert out.verdict == "approve" and "uncovered sites changed" in out.evidence[0]


def test_newly_nondeterministic_site_never_advances(current):
    out = propagate.decide(current, Scripted(_plan(props=()), [_snap(), _snap()]), FP)
    assert out.verdict == "approve" and out.evidence[0].endswith(f"uncovered sites changed: ['{SITE}']")


def test_unstable_snapshot_with_uncovered_sites_goes_to_l2(current, tmp_path):
    out = propagate.decide(current, Scripted(_plan(props=()), [_snap(9), _snap(10)]), FP)
    assert out.verdict == "approve" and out.lock.snapshot is None and out.snapshot is None
    assert "not run-identical" in out.evidence[0] and SITE in out.evidence[0]
    propagate.write(tmp_path, out)
    assert locks.heads(tmp_path)[0].snapshot is None and not list(tmp_path.rglob("snapshots"))


def test_a_changed_trace_is_named(current):
    new = dataclasses.replace(_snap(9), meta={"trace": "b"})
    previous = dataclasses.replace(_snap(), meta={"trace": "a"})
    out = propagate.decide(current, Scripted(_plan(src="bbbb"), [new, new]), FP, previous=previous)
    assert "the trace's requests changed" in out.evidence[0]


def test_new_model_always_needs_approval():
    out = propagate.decide(None, Scripted(_plan(), [_snap(), _snap()]), FP)
    assert out.verdict == "approve" and out.evidence[0] == "new model: first lock" and out.evidence[-1] == "L2 PASS"


def test_write_stores_lock_and_snapshot(tmp_path, current):
    out = propagate.decide(None, Scripted(_plan(), [_snap(), _snap()]), FP)
    path = propagate.write(tmp_path, out)
    assert path.name == "1.lock" and plans.read(path).plan.plan_id == out.lock.plan.plan_id
    stored = Snapshot.load(propagate.snapshot_path(tmp_path, out.lock.plan, out.lock.snapshot))
    assert propagate.trace_hash(stored) == out.lock.snapshot
    with pytest.raises(ValueError, match="nothing to write"):
        propagate.write(tmp_path, propagate.Outcome("unchanged", {}, []))
    # A plan binding an `approx` plugin (A1's tail skip, as installed) is a human gate, never a default lock: refused
    # whatever its verdict, written only with the explicit override.
    plan = _plan()
    approx = dataclasses.replace(plan, units=plan.units | {"transforms.tail_skip": UnitPin("1.0.0", "bbbb")})
    out = propagate.decide(None, Scripted(approx, [_snap(), _snap()]), FP)
    assert out.verdict == "approve" and propagate.approx(approx) == ["transforms.tail_skip"]
    with pytest.raises(ValueError, match=r"binds approx plugins \['transforms.tail_skip'\]"):
        propagate.write(tmp_path, out)
    assert propagate.write(tmp_path, out, allow_approx=True).name == "2.lock"


def test_a_lock_records_how_it_was_judged_and_an_advance_inherits_it(tmp_path, current):
    """D15a (B-M1): the L2 that judged a lock is its `[judged]` table, beside `holon.api.Lock` (unchanged); a lock
    advanced without L2 carries its predecessor's byte for byte, its digest still checking; none passes none on."""
    first = propagate.write(tmp_path, propagate.decide(None, Scripted(_plan(), [_snap(), _snap()]), FP))
    judged = locks.judged_of(first)
    assert judged == Scripted(_plan(), []).judged() and plans.read(first).plan.plan_id == _plan().plan_id
    advanced = propagate.decide(plans.read(first), Scripted(_plan(src="bbbb", commit="c2"), [_snap(), _snap()]), FP)
    assert advanced.verdict == "advance" and advanced.judged is None
    second = propagate.write(tmp_path, advanced, inherited=locks.judged_of(first))
    table = lambda p: p.read_text().partition("[judged]")[2].partition("\n\n")[0]       # noqa: E731
    assert table(second) == table(first) != "" and plans.read(second).plan.units["kern"].src == "bbbb"
    bare = propagate.write(tmp_path, propagate.decide(plans.read(second), Scripted(
        _plan(src="cccc", commit="c3"), [_snap(), _snap()]), FP))
    assert locks.judged_of(bare) is None and plans.read(bare).plan.units["kern"].src == "cccc"


def test_snapshot_engines_share_one_pool_size(monkeypatch, capsys):
    # Pool sizes set the schedule a trace records: every snapshot engine gets the first one's pools (a later build would
    # measure less free memory), or those of the lock's stored snapshot (recorded in another process). A host pool has
    # its own budget: it is no device memory to pass on.
    built = []

    class Measuring:                                             # each build would measure 10 bytes less
        def __init__(self, config):
            capacity = config.state_memory or 1000 - 10 * len(built)
            self.ledger = Ledger(torch.device("cpu"), host_memory=64)
            self.ledger.request("kv", unit_bytes=1, min_units=capacity, pref_units=capacity)
            self.ledger.plugin_pool("tier", unit_bytes=64, min_units=1, device="host")
            self.ledger.materialize(None)
            built.append(config.state_memory)

        def has_work(self):
            return False

        def close(self):
            closed.append(len(built))

    closed = []
    monkeypatch.setattr(propagate, "Engine", Measuring)
    checks = propagate.EngineChecks(EngineConfig(model="m"), [], None)
    first, again = checks.snapshot(), checks.snapshot()
    assert built == [None, 1000] and first.meta["pool_bytes"] == again.meta["pool_bytes"] == 1000
    assert closed == [1]               # the first engine closed before the second was built (its host pools gone)
    propagate.EngineChecks(EngineConfig(model="m"), [], None, pool_bytes=990).snapshot()
    assert built[-1] == 990
    # a check engine whose steps overflowed an activation loan is refused (docs/dev/v1-glm.md D8w)
    class Overflowing(Measuring):
        def __init__(self, config):
            super().__init__(config)
            self.ctx = type("Ctx", (), {"shared_objects": {"moe": type("S", (), {"loan_overflows": 2,
                                                                                  "loan_overflow_most": 5 << 20})()}})()
    monkeypatch.setattr(propagate, "Engine", Overflowing)
    with pytest.raises(RuntimeError, match="2 check steps overflowed their activation loan, by up to 5 MiB"):
        propagate.EngineChecks(EngineConfig(model="m"), [], None).snapshot()
    monkeypatch.setattr(propagate, "Engine", Measuring)
    # a deployment that lends its step-peak loan measures every engine's pools (its loan, and the activation_loan@1
    # site a real start selects, come from that profile), and records what each measured, not the figure carried in
    for lend in ("on", "require"):
        lent = EngineConfig(model="m", plugin_options={"moe.lend_peak": lend})
        checks = propagate.EngineChecks(lent, [], None, pool_bytes=990)
        snaps = checks.snapshot(), checks.snapshot()
        assert built[-2:] == [None, None], lend
        assert [s.meta["pool_bytes"] for s in snaps] == [1000 - 10 * (len(built) - 2), 1000 - 10 * (len(built) - 1)]
    # On a GPU a snapshot records the headroom at the trace's peak, logged under 0.5 GiB (docs/dev/v1-arena-tables.md
    # D11)
    class OnGpu(Measuring):
        def __init__(self, config):
            super().__init__(config)
            self.ledger.device = torch.device("cuda")
    monkeypatch.setattr(propagate, "Engine", OnGpu)
    monkeypatch.setattr(propagate.platform, "free_memory", lambda device: 5 << 28)
    monkeypatch.setattr(propagate.platform, "peak_memory", lambda device, fn: fn() or 1 << 30)
    assert propagate.EngineChecks(EngineConfig(model="m"), [], None, 990).snapshot().meta["headroom_gib"] == 0.25
    assert "0.25 GiB free at the trace's peak, under 0.5 (pools 0.00 GiB); recorded only" in capsys.readouterr().out
    # a deployment that sizes its own pools logs those, not the figure carried in (GLM's RTX 5090: 18.lock's 22.64 GiB)
    monkeypatch.setattr(Ledger, "device_bytes", lambda self: 3 << 30)
    lent = EngineConfig(model="m", plugin_options={"moe.lend_peak": "on"})
    assert propagate.EngineChecks(lent, [], None, 22 << 30).snapshot().meta["pool_bytes"] == 3 << 30
    assert "(pools 3.00 GiB); recorded only" in capsys.readouterr().out


def test_from_refuses_a_planned_setting_and_supersedes_needs_a_new_model(tiny_checkpoint, tmp_path):
    """D1: beside `--from` the lock's plan is the config, so a flag for a planned setting or a kernel pin is refused
    (the not-planned ones the procedure passes stay), and the plan built must have the lock's engine settings and
    sites before any snapshot or L2 runs (bar 2), else nothing is written, and `same-recordings` passes no comparison
    of nothing; D2: `--supersedes` marks an old build only from a new build's first lock."""
    from holon_tools.__main__ import _Against

    lock = tmp_path / "1.lock"
    with pytest.raises(SystemExit, match="the lock's plan sets the engine; drop --max-step-tokens, --page-size"):
        main(["propagate", str(tiny_checkpoint), "--from", str(lock), "--memory-fraction", "0.5",
              "--max-step-tokens", "8", "--page-size", "4"])
    with pytest.raises(SystemExit, match="drop --kernels$"):
        main(["propagate", str(tiny_checkpoint), "--from", str(lock), "--kernels", "qlinear=kernels.ggml_cuda"])
    plan = Plan("org/m@1", "cpu/x", "r", "c1", "none", {}, {"a/qlinear@2": Binding("p")},
                {"page_size": 16})
    lock = locks.append(tmp_path / "plans", Lock(plan))

    class Checks:
        def __init__(self, built):
            self.built = built

        def plan(self):
            return self.built

        def snapshot(self):
            raise AssertionError("ran a snapshot")
    with pytest.raises(SystemExit, match=r"differ at \['engine:page_size'\]; no lock written"):
        propagate.decide(None, _Against(Checks(dataclasses.replace(plan, engine={"page_size": 32})), lock), FP)
    with pytest.raises(SystemExit, match=r"differ at \['site:a/qlinear@2'\]"):
        propagate.decide(None, _Against(Checks(dataclasses.replace(
            plan, model_id="org/m@2", sites={"a/qlinear@2": Binding("q")})), lock), FP)
    with pytest.raises(AssertionError, match="ran a snapshot"):     # another build, the same engine and sites
        propagate.decide(None, _Against(Checks(dataclasses.replace(plan, model_id="org/m@2")), lock), FP)
    (tmp_path / "none").mkdir(), (tmp_path / "empty").mkdir()
    assert main(["same-recordings", str(tmp_path / "none"), str(tmp_path / "empty")]) == 1
    with pytest.raises(SystemExit, match=r"--supersedes: .*\(--new-model\)"):
        main(["propagate", str(tiny_checkpoint), "--supersedes", "org/old@1"])


@pytest.mark.parametrize("command", ["propagate", "propagate --from", "tune", "profile", "draft-vocab"])
def test_lock_tools_take_serves_host_budget_unless_given(command, tiny_checkpoint, tmp_path, monkeypatch):
    """`holon serve`'s host budget (`cli.host_budget`) unless --host-memory overrides it, on a GPU (a CPU run keeps 0);
    never in `a.given`, whose not-planned settings reach the draft A/B's arms and records."""
    import holon_tools.__main__ as cli
    from holon.core import platform

    class Built(Exception):
        pass

    def capture(build):
        def run(a):
            raise Built(build(a), a)
        return run

    monkeypatch.setattr(platform, "host_ram", lambda: (40 << 30, 64 << 30, "test"))
    monkeypatch.setattr(cli, "_config", capture(cli._config))
    monkeypatch.setattr(cli, "_served", capture(cli._served))
    lock = locks.append(tmp_path / "plans", Lock(Plan("org/m@1", "cpu/x", "r", "c1", "none", {}, {},
                                                      {"page_size": 16})))
    name, _, extra = command.partition(" ")
    argv = [name, str(tiny_checkpoint), *{"--from": ["--from", str(lock)], "": []}[extra],
            *(["--no-lock"] if name in ("profile", "draft-vocab") else [])]
    for given, want in (([], (40 << 30) - platform.host_headroom(64 << 30)), (["--host-memory", "123"], 123),
                        (["--device", "cpu"], 0)):
        with pytest.raises(Built) as built:
            main([*argv, *given])
        config, a = built.value.args
        assert (config[0] if isinstance(config, tuple) else config).host_memory == want
        if hasattr(a, "given"):                     # (propagate's and tune's: the flags given)
            assert a.given.get("host_memory") == (123 if want == 123 else None)


def test_a_superseded_build_is_read_back_and_its_successor_checked_at_release(tmp_path, monkeypatch):
    """D2 (scripts/ci/check_locks.py): a superseded history is only re-read with its digests (a stale lock with an
    undeclared option passes), in every mode; `--release` asks its successor for a current newest lock of every class
    it had, and fails on a missing class or an outdated lock."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "ci"))
    import check_locks
    from holon.core.plugins import discover

    found = plans.numbered(pathlib.Path(__file__).resolve().parents[2] / "plans" / "nvidia" /
                           "Qwen3-8B-NVFP4@70613544a162fdd3" / "rtx-5080" / "cu130-torch2.11")
    lock, installed = plans.read(found[-1]), discover()
    current = plans.current_srcs(installed)
    old, new, root = lock.plan.model_id, "nvidia/Qwen3-8B-NVFP4@00000000000000aa", tmp_path / "plans"
    engine = lock.plan.engine | {"plugin_options": {"no.such.option": "1"}}
    locks.append(root, dataclasses.replace(lock, plan=dataclasses.replace(lock.plan, engine=engine)))
    with pytest.raises(ValueError, match="no lock history of another build"):
        locks.supersede(root, new, old)
    assert check_locks.check(root, False, installed) == [f"plans/{old}/rtx-5080/cu130-torch2.11/1.lock: no installed "
                                                         "plugin declares the option no.such.option"]
    assert locks.supersede(root, old, new).endswith(f"superseded by {new}")
    assert locks.supersede(root, old, new).endswith("kept (superseded by nvidia/Qwen3-8B-NVFP4@00000000000000aa)")
    assert check_locks.check(root, False, installed) == []
    assert check_locks.check(root, True, installed, current) == [f"{old} is superseded by {new}, which has no "
                                                                 "rtx-5080/cu130-torch2.11 lock"]
    units = {k: dataclasses.replace(u, src=current.get(k, u.src)) for k, u in lock.plan.units.items()}
    successor = locks.append(root, dataclasses.replace(lock, plan=dataclasses.replace(lock.plan, model_id=new,
                                                                                      units=units)))
    assert check_locks.check(root, True, installed, current) == []
    stale = dict(current, holon="src2:other")
    assert check_locks.check(root, True, installed, stale) == [
        f"plans/{new}/rtx-5080/cu130-torch2.11/1.lock: holon differs from this tree",
        f"{old} is superseded by {new}, whose newest rtx-5080/cu130-torch2.11 lock is outdated: holon differs from "
        "this tree"]
    successor.write_text(successor.read_text().replace("rtx-5080", "rtx-5090"))      # a hand edit: still refused
    assert "does not match the content" in check_locks.check(root, False, installed)[0]
    with pytest.raises(ValueError, match="superseded by .* already"):
        locks.supersede(root, old, "nvidia/Qwen3-8B-NVFP4@00000000000000bb")


@pytest.mark.slow
def test_cli_on_cpu(tiny_checkpoint, tiny_prompts, tiny_prompts_file, cpu_flags, tmp_path, capsys, monkeypatch):
    gold, floor = tmp_path / "gold.safetensors", tmp_path / "floor.safetensors"
    pools, checks = [], propagate.EngineChecks          # the stored pools each run's checks start from
    monkeypatch.setattr(propagate, "EngineChecks", lambda *a: pools.append(a[3]) or checks(*a))
    golden.record(str(tiny_checkpoint), tiny_prompts).save(gold)
    golden.record(str(tiny_checkpoint), tiny_prompts, dtype=torch.bfloat16).save(floor)

    def run(plans_dir, *extra, **engine):
        # Room for the snapshot trace: 62 short requests of up to 32 + 65 tokens, queued four at a time.
        engine = cpu_flags | {"max_model_len": 128, "state_memory": 4 << 20} | engine
        flags = [f"--{k.replace('_', '-')}={str(v).removeprefix('torch.')}" for k, v in engine.items()]
        return main(["propagate", str(tiny_checkpoint), "--plans", str(plans_dir), "--prompts", str(tiny_prompts_file),
                     "--golden", str(gold), "--floor", str(floor), *flags, *extra])

    home = tmp_path / "plans"
    with pytest.raises(SystemExit, match="no lock yet"):
        run(home)
    assert run(home, "--new-model") == 2                       # passes L2, waits for approval
    assert run(home, "--new-model", "--approve") == 0
    assert "verdict: approve" in capsys.readouterr().out
    (first,) = home.rglob("*.lock")
    assert first.name == "1.lock" and len(list(home.rglob("snapshots/*.json"))) == 1
    with pytest.raises(SystemExit, match="has a lock already"):
        run(home, "--new-model")
    other = tmp_path / "other" / first.parents[2].relative_to(home) / "rtx-0000" / "cu0"
    other.mkdir(parents=True)
    (other / "1.lock").write_bytes(first.read_bytes())        # only another class's: a first lock here starts anew
    config = EngineConfig(model=str(tiny_checkpoint), **cpu_flags)
    assert _start(argparse.Namespace(plans=str(tmp_path / "other"), cls=None, new_model=True), config)[0] is None
    assert run(home) == 0                                       # same code and settings: nothing to do
    assert "verdict: unchanged" in capsys.readouterr().out
    assert run(home, "--verify") == 0                           # the lock checked from here, trace and all
    assert "verify: identical" in capsys.readouterr().out
    assert run(home, max_step_tokens=8) == 2                    # a settings change is a checked change
    out = capsys.readouterr().out
    assert "engine:max_step_tokens: 16 -> 8" in out
    assert pools[-1] is None and "pools measured: the stored snapshot's were sized at other" in out   # its steps'
    assert len(list(home.rglob("*.lock"))) == 1

    # Another class's lock, verified here: the trace is byte-identical, so no L2, but a new class needs an approval.
    lock = plans.read(first)
    other = dataclasses.replace(lock.plan, fingerprint_class="cpu/other-toolchain")
    away = tmp_path / "away"
    locks.append(away, dataclasses.replace(lock, plan=other))
    stored = propagate.snapshot_path(away, other, lock.snapshot)
    stored.parent.mkdir(parents=True)
    stored.write_bytes(propagate.snapshot_path(home, lock.plan, lock.snapshot).read_bytes())
    assert run(away) == 2
    out = capsys.readouterr().out
    assert "starting from cpu/other-toolchain's" in out and "verdict: approve" in out
    assert "snapshot trace byte-identical" in out and "L2 " not in out and "prefix tokens saved 0" not in out
    assert pools[-1] is None                                    # another class's pools may not fit here: measured
    assert run(away, "--approve") == 0
    assert plans.newest(away, lock.plan.model_id, lock.plan.fingerprint_class).snapshot == lock.snapshot

    def stopped(*a):                                            # the pools decided; no engine built
        pools.append(a[3])
        raise SystemExit("stopped")
    monkeypatch.setattr(propagate, "EngineChecks", stopped)
    with pytest.raises(SystemExit, match="stopped"):
        run(home, max_model_len=256)                            # the lock's class, another context: measured
    assert pools[-1] is None and "sized at other settings" in capsys.readouterr().out
    # a stored file from before its pools' settings were recorded: taken at the lock's context, as before otherwise
    stored = propagate.snapshot_path(home, lock.plan, lock.snapshot)
    old = Snapshot.load(stored)
    assert old.meta.pop("pools_at") == {"max_model_len": 128, "max_seqs": 4, "max_step_tokens": 16, "page_size": 4}
    old.save(stored)
    for engine, carried in (({"max_model_len": 256}, None), ({"max_step_tokens": 8}, 4 << 20)):
        with pytest.raises(SystemExit, match="stopped"):
            run(home, **engine)
        assert pools[-1] == carried, engine
    with pytest.raises(SystemExit, match="stopped"):
        run(home, plugin_options="mtp.vocab_min=2")             # the lock's class, another drafting: measured
    assert pools[-1] is None and "the drafting differs" in capsys.readouterr().out
    by_slot = PluginSet.by_slot                                 # no draft policy installed: no drafting either way
    monkeypatch.setattr(PluginSet, "by_slot", lambda self, slot: iter(()) if slot == "draft_policy" else
                        by_slot(self, slot))
    with pytest.raises(SystemExit, match="stopped"):
        run(home, max_draft_tokens=3)
    assert pools[-1] == 4 << 20


@pytest.mark.slow
def test_cli_first_lock_in_the_reference_form(tiny_checkpoint, tiny_prompts_file, cpu_flags, tmp_path, monkeypatch,
                                               capsys):
    """D15a end to end on CPU: a reference (the engine's own run, `kind: reference` with its oracle) and budgets from
    a pair that differs in bits; `--reference` writes the first lock with its `[judged]` table naming both files, and
    is refused beside `--golden`."""
    from holon.core.engine import Engine
    from holon_judge import reference
    from holon_judge.engine import score
    from holon_judge.recording import PromptSet

    prompts = PromptSet.load(tiny_prompts_file)
    monkeypatch.setattr(propagate, "PROMPTS", tiny_prompts_file.parent)       # where a reference's prompt set lies
    engine = cpu_flags | {"max_model_len": 128, "state_memory": 4 << 20}

    def recording(**kw):
        return score(Engine(EngineConfig(**{"model": str(tiny_checkpoint)} | engine | kw)), prompts,
                     meta={"kind": "reference", "oracle": "tools/tests/test_propagate.py"})
    ref = tmp_path / "tiny-reference.safetensors"
    recording().save(ref)
    reference.calibrate(ref, [("bf16", reference.Recording.load(ref), recording(dtype=torch.bfloat16))]).save(
        reference.budgets_path(ref))
    flags = [f"--{k.replace('_', '-')}={str(v).removeprefix('torch.')}" for k, v in engine.items()]
    base = ["propagate", str(tiny_checkpoint), "--plans", str(tmp_path / "plans"), "--prompts",
            str(tiny_prompts_file), *flags, "--new-model", "--approve"]
    # Every check engine is built once the previous one is collected, not only closed (what a closed engine still
    # holds on the device would shrink the next one's measured budget): snapshot to L2, and set to set.
    built = []

    class Collected(Engine):
        def __init__(self, config):
            assert all(e() is None for e in built), "the previous check engine outlived its close"
            super().__init__(config)
            built.append(weakref.ref(self))
    monkeypatch.setattr(propagate, "Engine", Collected)
    with pytest.raises(SystemExit, match="--reference replaces"):
        main([*base, "--reference", str(ref), "--golden", str(ref)])
    assert main([*base, "--reference", str(ref)]) == 0
    assert "L2 (reference form)" in capsys.readouterr().out
    (lock,) = (tmp_path / "plans").rglob("*.lock")
    judged = locks.judged_of(lock)
    assert judged["form"] == "reference" and judged["recordings"] == [f"{ref.name}@{reference.sha256(ref)}"]
    assert judged["budgets"] == [f"{ref.stem}.budgets.json@{reference.sha256(reference.budgets_path(ref))}"]

    # D1/D2: the lock's config scored on its checkpoint with nothing written but the candidate recording; then a new
    # build's first lock from it (its engine and sites equal), marking the old build superseded.
    flags = ["--plans", str(tmp_path / "plans"), "--prompts", str(tiny_prompts_file), "--device", "cpu",
             "--state-memory", str(4 << 20), "--from", str(lock), "--reference", str(ref)]
    # (the reference twice: two sets)
    assert main(["propagate", str(tiny_checkpoint), *flags, str(ref), "--score-only", str(tmp_path / "scored")]) == 0
    assert len(built) == 5                                   # the snapshot runs, L2's set; then the two sets
    assert (tmp_path / "scored" / ref.name).is_file() and len(list((tmp_path / "plans").rglob("*.lock"))) == 1
    # Bar 2's comparison: a second run's recordings hold the same tensors (the metadata aside); a changed one differs.
    assert main(["propagate", str(tiny_checkpoint), *flags, "--score-only", str(tmp_path / "again")]) == 0
    assert main(["same-recordings", str(tmp_path / "scored"), str(tmp_path / "again")]) == 0
    moved = reference.Recording.load(tmp_path / "again" / ref.name)
    moved.target_lp[0] += 1e-6
    moved.save(tmp_path / "again" / ref.name)
    assert main(["same-recordings", str(tmp_path / "scored"), str(tmp_path / "again")]) == 1
    copy = tmp_path / "new_build"
    copy.mkdir()
    for f in tiny_checkpoint.iterdir():          # another build: the last weight's lowest mantissa bit flipped
        data = f.read_bytes()
        (copy / f.name).write_bytes(data[:-4] + bytes([data[-4] ^ 1]) + data[-3:] if f.suffix == ".safetensors"
                                    else data)
    old = plans.read(lock).plan.model_id
    capsys.readouterr()
    assert main(["propagate", str(copy), *flags, "--new-model", "--approve", "--supersedes", old]) == 0
    out = capsys.readouterr().out
    assert "engine and sites equal" in out and "superseded by" in out
    new = plans.source(tmp_path / "plans", old)["superseded_by"]
    assert new != old and plans.newest(tmp_path / "plans", new, plans.read(lock).plan.fingerprint_class)
