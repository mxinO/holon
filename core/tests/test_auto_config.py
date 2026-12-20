"""`holon serve`'s values fitted to the machine (docs/dev/v1-auto-config.md): the host RAM it reads, the pin lock, the
shared-GPU test, the GPU slack, the history with a spill and the lock's files, restart admission, the refusal's
hints."""
import asyncio
import contextlib
import os
import sys
import threading
import types
from unittest import mock

import pytest
import torch
from holon.api import OutOfUnits, Resolved
from holon.core import build, cli, platform
from holon.core import supervisor as supervisor_module
from holon.core.executor import Executor
from holon.core.ipc import StartFailed
from holon.core.memory import Ledger
from holon.core.supervisor import Supervisor

GiB = 1 << 30


def _tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


@pytest.mark.parametrize("case", ["none", "limited", "container root", "v1", "unreadable"])
def test_host_ram_is_meminfo_and_the_cgroup_limits_less_what_they_hold(tmp_path, monkeypatch, case):
    """Clean file pages count as free (dirty and writeback pages do not); the lowest limit, an ancestor's included,
    and `memory.high`, bound both figures; a cgroup path missing here (cgroupns=host) reads the mount's root; v1 is
    not read; one that cannot be read falls back to meminfo, saying so."""
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    group = {"v1": "4:memory:/user\n0::/user.slice/app\n"}.get(case, "0::/user.slice/app\n")
    _tree(proc, {"meminfo": f"MemTotal: {64 << 20} kB\nMemAvailable: {40 << 20} kB\n", "self/cgroup": group})
    stat = f"active_file {2 * GiB}\ninactive_file {GiB}\nfile_dirty {GiB // 2}\nfile_writeback 0\n"
    level = {"memory.max": "max", "memory.high": str(24 * GiB), "memory.current": str(20 * GiB), "memory.stat": stat}
    if case == "limited":                  # the app's own cgroup has no limit; its parent's binds
        _tree(cg, {f"user.slice/{k}": v for k, v in level.items()} | {"user.slice/app/memory.max": "max"})
    if case in ("container root", "unreadable"):   # /proc/self/cgroup names a host path; the mount is the container's
        _tree(cg, level | ({"memory.stat": "not a stat\n"} if case == "unreadable" else {}))
    available, total, why = platform.host_ram(str(proc), str(cg))
    if case in ("none", "v1", "unreadable"):
        assert (available, total) == (40 * GiB, 64 * GiB) and ("cgroup v1" in why) == (case == "v1")
        assert ("cgroup not read" in why) == (case == "unreadable")
    else:                                  # 24 − 20 + 2 + 1 − 0.5
        assert (available, total) == (int(6.5 * GiB), 24 * GiB) and why.startswith("cgroup /")
    assert platform.host_headroom(total) == 6 * GiB and platform.host_headroom(256 * GiB) == int(12.8 * GiB)
    from holon.core.build import BuildContext  # (a model's minimum compares with it)
    monkeypatch.setattr(platform, "host_ram", lambda: (available, total, why))
    assert BuildContext.host_total(None) == total


@pytest.mark.parametrize("case", ["v2", "v1", "v1 container root", "none"])
def test_the_oom_kills_are_the_cgroups_count(tmp_path, case):
    """The OOM killer's kills in this process's cgroup: v2's `memory.events`, v1's `memory.oom_control` (a path
    missing here, cgroupns=host: the mount's root); None without either."""
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    _tree(proc, {"self/cgroup": "4:memory:/user\n0::/app\n" if case.startswith("v1") else "0::/app\n"})
    v1 = "memory/memory.oom_control" if case == "v1 container root" else "memory/user/memory.oom_control"
    _tree(cg, {"app/memory.events": "low 0\noom 3\noom_kill 2\n",
               v1: "oom_kill_disable 0\nunder_oom 0\noom_kill 5\n"} if case != "none" else {"app/memory.max": "max"})
    assert platform.oom_kills(str(proc), str(cg)) == {"v2": 2, "none": None}.get(case, 5)


def test_the_pin_lock_never_fails_a_start(tmp_path, monkeypatch, capsys):
    """Per user, in the cache: a second holder waits, then goes on with a warning; no cache to write is a warning."""
    monkeypatch.setattr(cli, "CACHE", tmp_path)
    with cli.pin_lock(), cli.pin_lock(wait=1):          # another file description: the second waits its 1 s
        pass
    monkeypatch.setattr(cli, "CACHE", tmp_path / "pin.lock" / "x")    # under a file: cannot be made
    with cli.pin_lock():
        pass
    err = capsys.readouterr().err
    assert "waiting for another `holon serve`" in err and err.count("WARNING: no host-memory lock") == 2


@pytest.mark.parametrize("case", ["display", "other", "own", "invisible", "no nvml"])
def test_a_gpu_is_shared_by_a_display_or_a_process_outside_holon(monkeypatch, case):
    proc = types.SimpleNamespace
    pids = {"other": [1], "own": [os.getpid(), os.getppid()], "invisible": [2**22 + 7]}.get(case, [])
    nvml = types.SimpleNamespace(
        nvmlInit=lambda: None if case != "no nvml" else 1 / 0, nvmlDeviceGetHandleByUUID=lambda uuid: "gpu",
        nvmlDeviceGetDisplayActive=lambda gpu: case == "display",
        nvmlDeviceGetComputeRunningProcesses=lambda gpu: [proc(pid=p) for p in pids],
        nvmlDeviceGetGraphicsRunningProcesses=lambda gpu: [])
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: proc(uuid="u"))
    want = {"display": "drives a display", "other": "processes [1] use it", "no nvml": None}.get(case, "")
    assert platform.gpu_shared(torch.device("cuda")) == want


@pytest.mark.parametrize(("case", "loaded"), [("no fill pool", 0), ("fill at its preference", 0)] + [
    (case, loaded) for case in ("fill short, headless", "fill short, shared") for loaded in (0, 96 << 20, 200 << 20)])
def test_the_slack_is_measured_only_where_a_cache_is_short(monkeypatch, case, loaded):
    """D2: 10% of the free memory (today's 0.9) unless a fill pool would stay below its preference there; then the
    reserve: 256 MiB less the warm-up's kernel modules (out of the free read already), at least 128 MiB, plus 768 MiB
    on a shared card, at most those 10%."""
    ledger = Ledger(torch.device("cpu"))
    ledger.request("state.kv", unit_bytes=GiB // 8, min_units=1, tokens_per_unit=16)
    if case != "no fill pool":
        ledger.plugin_pool("cache", unit_bytes=GiB // 4, pref_units=64 if "short" in case else 4, fill=True)
    monkeypatch.setattr(platform, "gpu_shared", lambda device: "drives a display" if "shared" in case else "")
    executor = types.SimpleNamespace(device=torch.device("cpu"))
    slack = Executor.slack(executor, ledger, free=10 * GiB, peak=GiB, loaded=loaded)
    reserve = max(128 << 20, (256 << 20) - loaded)
    want = {"fill short, headless": reserve, "fill short, shared": (768 << 20) + reserve}     # (the 10%: 1 GiB)
    assert slack == want.get(case, GiB) and executor.memory_note and "allocator" not in executor.memory_note


def _found(sources=None, options=None, drafts=3):
    plan = types.SimpleNamespace(sources=sources or {}, engine={"max_draft_tokens": drafts,
                                                                "plugin_options": options or {}}, sites={},
                                 fingerprint_class="rtx-5090/cu130-torch2.11")
    return types.SimpleNamespace(plan=plan), False, "plans/m/1.lock"


def test_a_lock_s_hub_source_is_fetched_and_checked(tmp_path, monkeypatch, capsys):
    """A lock's hub file (`<org>/<repo>/<stem>@<build>`, a drafter in the model's repository) is fetched through the
    weight source claiming its name, at the model's revision, else (another repository's, or one added since) the
    latest, and served when the fetched file's identity is the lock's; another build, or a fetch that fails
    (offline: the source's hint), serves without speculation, warned, never a crash."""
    ident, path = "org/repo/head@0123456789abcdef", str(tmp_path / "head.gguf")
    built, asked = [ident], []

    def claim(plugins, ref):
        asked.append(ref)
        if ref not in ("org/repo/head@abc", "org/repo/head", "other/repo/head") or plugins == "offline":
            raise cli.PluginError(f"{ref}: no weight source resolves it\n  gguf: HF_HUB_OFFLINE is set")
        return Resolved("org/repo/head.gguf", 4, lambda: path)
    monkeypatch.setattr(cli, "claim_ref", claim)
    monkeypatch.setattr(cli, "open_source", lambda plugins, p: types.SimpleNamespace(identity=lambda: built[0]))
    found = _found({"dflash.path": ident})
    assert cli.fit_lock(found, {}, [], "m", "plugins", "abc")[0] == {"plugin_options": {"dflash.path": path}}
    assert asked == ["org/repo/head@abc"]                                       # the model's revision first
    built[0] = ident = "other/repo/head@0123456789abcdef"            # not at the revision (another repository's)
    assert cli.fit_lock(_found({"dflash.path": ident}), {}, [], "m", "plugins", "abc")[0] == {
        "plugin_options": {"dflash.path": path}} and asked[1:] == ["other/repo/head@abc", "other/repo/head"]
    built[0] = "org/repo/head@fedcba9876543210"                                  # re-uploaded since the lock
    assert cli.fit_lock(found, {}, [], "m", "plugins", "abc")[0] == {"max_draft_tokens": 0}
    assert "the hub's file is org/repo/head@fedcba9876543210" in capsys.readouterr().err
    assert cli.fit_lock(found, {}, [], "m", "offline", "abc")[0] == {"max_draft_tokens": 0}
    assert "HF_HUB_OFFLINE is set): speculation off" in capsys.readouterr().err


class _Owner:
    def __init__(self, spill=None, source=None):
        self._spill, self._source, self.cards = spill, source, []

    def spill(self, options, checkpoint):
        return self._spill

    def source_hint(self, identity):
        return self._source


class _CardOwner(_Owner):
    def spill(self, options, checkpoint, *, card):          # (ABI 1.7: given to a hook naming it)
        self.cards.append(card)
        return self._spill


def test_the_lock_is_fitted_with_its_files_a_spill_and_manual_notes(tmp_path, monkeypatch, capsys):
    """D1, D5: a lock's file found by identity in the cache; one missing serves without speculation (both lock
    entries) with the plugin's hint, never a refusal, and an unreadable cache too; a spill becomes a memory-only entry
    before the lock, dropped when a flag sets one of its keys; the first owner setting an option wins (the model
    plugin, asked first: docs/dev/v1-glm-ram.md D5), one adding no option dropped with its note, the lock's class given
    to a hook naming `card`; an empty spill is
    a note for the refusal only; no defaults entry when asked; a drafting lock's spill is tried without speculation
    after it (m8)."""
    monkeypatch.setattr(cli, "CACHE", tmp_path)
    found = _found({"mtp.path": "head@0123456789abcdef"}, {"rows.place": "t:host"})
    owners = [_CardOwner(({"rows.place": "t:ssd", "moe.ram": "fit"}, "slower"), "make it so"),
              _Owner(({"moe.ram": "*=0.5", "moe.tiers": "a,b"}, "generic")), _Owner(({"moe.ram": "x"}, "adds none")),
              _Owner(({}, "manual"))]
    (pack := tmp_path / "sources" / "head@0123456789abcdef" / "head.gguf").parent.mkdir(parents=True)
    pack.write_bytes(b"head")
    extra, spill, notes, manual = cli.fit_lock(found, {}, owners, "m")
    assert extra == {"plugin_options": {"mtp.path": str(pack)}} and owners[0].cards == ["rtx-5090/cu130-torch2.11"]
    assert spill == {"rows.place": "t:ssd", "moe.ram": "fit", "moe.tiers": "a,b"} and manual == ["manual"]
    assert notes == ["rows.place=t:ssd moe.ram=fit slower", "moe.ram=*=0.5 moe.tiers=a,b generic"]
    assert cli.fit_lock(found, {"plugin_options": {"rows.place": "t:host"}}, owners, "m")[1] == {    # flags win
        "moe.ram": "*=0.5", "moe.tiers": "a,b"}
    pack.unlink()
    assert cli.fit_lock(found, {}, owners, "m")[0] == {"max_draft_tokens": 0}
    assert "head@0123456789abcdef unavailable (not in" in (err := capsys.readouterr().err) and "; make it so" in err
    assert cli.fit_lock(found, {"max_draft_tokens": 0}, owners, "m")[0] == {"plugin_options": {}}  # never looked for
    monkeypatch.setattr(cli, "CACHE", tmp_path / "unreadable")
    (tmp_path / "unreadable").write_text("")                     # a cache that is not a directory: never a crash
    assert cli.fit_lock(found, {}, owners, "m")[0] == {"max_draft_tokens": 0}
    with pytest.raises(ValueError, match="not a file identity"):
        cli.source_file("../x@0123456789abcdef", owners)
    monkeypatch.setattr(cli.plans, "lock_overrides", lambda lock: dict(lock.plan.engine))
    history = cli.serve_history("m", {"host_memory": 7}, found, 64, lock_extra={"max_draft_tokens": 0},
                                spill=(spill, notes), keep_defaults=False)
    configs = [e.config for e in history]
    assert [(c.plugin_options, c.max_draft_tokens, c.host_memory, c.memory_fraction) for c in configs] == [
        (spill, 0, 7, 0.0), ({"rows.place": "t:host"}, 0, 7, 0.0)]
    assert [e.spilled for e in history] == ["(spilled: " + "; ".join(notes) + ")", None]       # memory-only, noted
    slots = found[0].plan.engine["slots"] = {"tier": "std.state_tier", "drafter": "d"}
    history = cli.serve_history("m", {}, found, 64, spill=(spill, notes), keep_defaults=False)   # (drafting)
    configs = [e.config for e in history]
    assert [(c.plugin_options, c.max_draft_tokens, c.slots) for c in configs] == [  # a spill has no state tier
        (spill, 0, {"drafter": "d"}), (spill, 3, {"drafter": "d"}), ({"rows.place": "t:host"}, 3, slots)]


def test_a_refusal_says_what_to_do_and_a_restart_is_admitted_against_its_own_entry(tmp_path, monkeypatch):
    """The ledger's refusal names the shortfall and the override; a restart, under the pin lock, is refused (memory)
    when the RAM no longer holds what its entry pinned, and an entry never started gets its derived cap lowered to what
    is free above half the headroom, not checked against another entry's bytes (A C-M3); a pin the OS refuses is a
    memory failure too. What a unit may still pin
    (`BuildCtx.host_left`, docs/dev/v1-glm-ram.md D1) is the lesser of the budget less the host pools and the RAM
    available now less the headroom; None without a budget."""
    ledger = Ledger(torch.device("cpu"), host_memory=GiB)
    with pytest.raises(OutOfUnits, match=rf"Short by 1.0 GiB at least: .* --host-memory {2 * GiB} or more"):
        ledger.plugin_pool("big", unit_bytes=GiB, min_units=2, pref_units=2, device="host")
    ledger.plugin_pool("small", unit_bytes=1 << 20, min_units=1, pref_units=1, device="host")
    with mock.patch.object(platform, "host_memory", side_effect=OSError(12, "Cannot allocate memory")), \
            pytest.raises(OutOfUnits, match=r"pinning plugin\.refused \(1 MiB\) failed: .*Cannot allocate"):
        ledger.plugin_pool("refused", unit_bytes=1 << 20, min_units=1, pref_units=1, device="host")   # (a memory
    assert "plugin.refused" not in ledger.pools                                       # failure: A m4)
    for i in (1, 2):
        (tmp_path / f"head-0000{i}-of-00002.gguf").write_bytes(b"x" * i)
    assert cli.checkpoint_bytes(str(tmp_path / "head-00001-of-00002.gguf")) == 3
    monkeypatch.setattr(cli, "CACHE", tmp_path)
    monkeypatch.setattr(platform, "host_ram", lambda: (20 * GiB, 32 * GiB, "meminfo"))     # 17 GiB above 6 / 2
    left = lambda ledger: build.BuildContext.host_left(types.SimpleNamespace(ledger=ledger))   # noqa: E731
    assert left(ledger) == GiB - (1 << 20) and left(None) is None and left(Ledger(torch.device("cpu"))) is None
    ledger.host_memory = 30 * GiB
    assert left(ledger) == 14 * GiB                                                        # 20 − 6 available now
    config = cli.EngineConfig(model="m", host_memory=30 * GiB)
    with cli.admit_restart(config, {"host_bytes": 17 * GiB}, derived=True) as got:
        assert got is config
    with pytest.raises(StartFailed, match="a restart needs 18.0 GiB"), cli.admit_restart(
            config, {"host_bytes": 18 * GiB}, derived=True):
        pass
    with cli.admit_restart(config, None, derived=True) as got:         # never started: its cap meets the RAM now
        assert got.host_memory == 17 * GiB
    with cli.admit_restart(config, {"host_bytes": 18 * GiB}, derived=False) as got:    # --host-memory: the user's
        assert got is config


def test_a_pool_viewed_whole_keeps_no_unit_bookkeeping():
    """A host table of many rows (Qwen3.8-Flash-Next's PLE: 320M of 90 B) costs its bytes only: the free list and the
    refcounts, ≈ 40 B a unit outside the budget, are built on first use, and again after a resize."""
    pool = Ledger(torch.device("cpu"), host_memory=GiB).plugin_pool("rows", unit_bytes=1, min_units=1 << 20,
                                                                    pref_units=1 << 20, device="host")
    assert "_free" not in vars(pool) and "_refs" not in vars(pool)
    assert list(pool.alloc(2)) == [0, 1] and pool.num_free == (1 << 20) - 2 and pool.refcount([1]) == [1]
    pool._set(4)
    assert pool.num_free == 4 and "_refs" not in vars(pool)


def test_a_spill_entry_is_rolled_back_to_only_for_memory_and_restarts_are_admitted_per_entry(capsys):
    sup = Supervisor([("defaults", None), ("spill", "l"), ("lock", "l")], memory_only={1: "(spilled: x)"})
    assert sup._roll_back() and sup.version == 0                           # crashes skip the spill
    sup.version = 2
    assert sup._roll_back("memory") and sup.version == 1
    assert "after a memory failure (spilled: x)" in capsys.readouterr().err
    asked = []

    @contextlib.contextmanager
    def admit(config, ready):
        asked.append((config, ready))
        raise StartFailed("memory", "host memory: a restart needs 9 GiB")
        yield config
    sup = Supervisor([("spill", "l"), ("lock", "l")], memory_only={0: ""}, admit=admit)
    sup._start_s, sup._reports = [1.0], {1: {"host_bytes": 9 * GiB}}
    asyncio.run(sup._launch())
    assert asked == [("lock", {"host_bytes": 9 * GiB}), ("spill", None)] and "a restart needs 9 GiB" in sup._failure


@pytest.mark.parametrize("kind", ["host", "once"])
def test_a_host_failure_is_tried_once_per_configuration_then_given_up(monkeypatch, kind):
    """A "host" refusal (a plugin's HostError: no C compiler) takes the refusals' path: no retry, roll back at once,
    so each configuration starts once and the supervisor gives up naming it (docs/dev/v1-pip.md D-H). An entry marked
    to start once (a lock pinning other code, a model plugin's lockless answer: docs/dev/v1-draft-start.md D5) rolls
    back after one failed start of any kind; the others are retried as before."""
    started = []

    async def start(config, target, lock):
        started.append(config)
        raise StartFailed(kind if kind == "host" else "error", "HostError: this host has no C compiler")
    monkeypatch.setattr(supervisor_module.EngineProcess, "start", start)
    sup = Supervisor([("defaults", None), ("lock", "l")], once={1} if kind == "once" else ())
    asyncio.run(sup._launch())
    assert started == ["lock"] + ["defaults"] * (1 if kind == "host" else 4) and "no C compiler" in sup._failure


# -- serving a checkpoint larger than the card (docs/dev/v1-draft-start.md D6) ----------------------------------------
FP = platform.Fingerprint("rtx-4090", 89, 24, "cu130-torch2.11")
BUILD = "120307ba529eb243"
OFFLOAD = {"toy.store": "offload"}


class _Model:
    """A toy model plugin: an MoE (`lockless` answers the offload store unless another is given) or a dense one (no
    hook); its spill, asked with the card, adds RAM's share; its bundle is made in a thread."""

    def __init__(self, moe=True, bundle="bundle"):
        self.asked, self.cards, self._bundle, self.made = [], [], bundle, []
        if moe:
            self.lockless = self._lockless

    def _lockless(self, cfg, source, options, *, vram):
        self.asked.append((dict(options), vram))
        if options.get("toy.store", "offload") != "offload":
            return None
        return ({} if "toy.store" in options else OFFLOAD), "toy offload"

    def spill(self, options, checkpoint, *, card):
        self.cards.append(card)
        return ({"toy.ram": "fit"}, "toy fit") if options.get("toy.store") == "offload" else None

    def bundle(self, source):
        self.made.append(threading.current_thread() is threading.main_thread())
        if isinstance(self._bundle, Exception):
            raise self._bundle
        return self._bundle


class _Supervisor:
    """Records what `holon serve` hands the supervisor; `start` refuses (the test reads the record) or serves."""
    made: list = []

    def __init__(self, history, admit, memory_only, once):
        self.history, self.memory_only, self.once, self.closed = history, memory_only, once, False
        _Supervisor.made.append(self)

    async def start(self):
        if self.refuse:
            raise RuntimeError("recorded")

    async def failed(self):
        await asyncio.Event().wait()

    async def close(self):
        self.closed = True


def _serve(tmp_path, monkeypatch, argv, model, lock=None, serves=None, refuse=None):
    """`holon serve` on FP (16 GiB of RAM available) with `model` resolving a 30 GiB checkpoint (`<hub>`: a hub
    reference; else its path), `lock`'s plugin options locked for its build here (`(options, stale)`), the frontend
    serving with `serves`; the supervisor records what it was given and refuses to start (by default without
    `serves`)."""
    path, plans_dir = tmp_path / "m.gguf", tmp_path / "plans"
    with open(path, "wb") as f:
        f.truncate(30 * GiB)                               # (sparse)
    installed = {"holon": "core", "std.ops": "s1"}
    if lock is not None:
        from holon.api import Lock, Plan, UnitPin
        from holon_tools import locks
        units = {"holon": UnitPin("0.0.1", "core"), "std.ops": UnitPin("1", "s0" if lock[1] else "s1")}
        plan = Plan(f"org/repo/M@{BUILD}", FP.cls, "sha256:r", "c1", "none", units, {},
                    {"max_model_len": 4096, "max_seqs": 2, "plugin_options": lock[0]})
        locks.append(plans_dir, Lock(plan, sm=89, vram_gib=24))
    source = types.SimpleNamespace(config=lambda: {}, kind="toy", identity=lambda: f"org/repo/M@{BUILD}")
    frontend = types.SimpleNamespace(serve=serves)

    class Plugins(cli.PluginSet):
        def load(self, name):
            return frontend if name == "toy.front" else super().load(name)
    monkeypatch.setattr(cli, "PluginSet", Plugins)
    monkeypatch.setattr(cli, "Supervisor", _Supervisor)
    monkeypatch.setattr(_Supervisor, "refuse", serves is None if refuse is None else refuse, raising=False)
    monkeypatch.setattr(_Supervisor, "made", [])
    monkeypatch.setattr(cli, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(platform, "fingerprint", lambda device: FP)
    monkeypatch.setattr(platform, "host_ram", lambda: (16 * GiB, 64 * GiB, "meminfo"))
    monkeypatch.setattr(cli.plans, "current_srcs", lambda inst: installed)
    monkeypatch.setattr(cli, "claim_ref", lambda plugins, ref, kind: Resolved(ref, 30 * GiB, lambda: str(path)))
    monkeypatch.setattr(cli, "resolve_model", lambda plugins, cfg: (source, model))
    argv = [str(path) if a == "<path>" else "org/repo:M" if a == "<hub>" else a for a in argv]
    cli.main(["serve", *argv, "--plans", str(plans_dir), "--frontend", "toy.front"])


@pytest.mark.parametrize("case", ["hub", "dense hub", "dense path", "given hub", "given path", "lock", "stale lock",
                                  "host lock"])
def test_a_checkpoint_larger_than_the_card_serves_as_its_model_plugin_answers(tmp_path, monkeypatch, capsys, case):
    """`lockless`, asked with the defaults' and flags' options and the card's VRAM: no lock, [answer + its spill
    (memory-only, asked with this card's class), answer], the answer starting once; below a big model's lock (current or
    stale: then it starts once too) as its fallback, in the defaults' place (under --host-memory too). No answer: a
    hub checkpoint is refused at once with today's message (no doomed load), a local path serves defaults; options
    already naming the store (the K5 spike's `--no-lock --plugin-options …`) are answered `{}` and serve, never
    refused. Then the supervisor: a stale lock refused ("plugin") falls back to the answer, which serves; an answer
    failing at build costs one load."""
    model = _Model(moe="dense" not in case)
    argv = ["<path>" if "path" in case or "lock" in case else "<hub>"]
    argv += ["--no-lock", "--plugin-options", "toy.store=offload"] if "given" in case else []
    argv += ["--host-memory", str(40 * GiB)] if "host" in case else []
    lock = (OFFLOAD, case == "stale lock") if "lock" in case else None
    with pytest.raises(SystemExit) as stopped:
        _serve(tmp_path, monkeypatch, argv, model, lock)
    err = capsys.readouterr().err
    if case == "dense hub":
        assert "org/repo/M is 30.0 GiB, more than this GPU's 24 GiB: it cannot fit" in str(stopped.value)
        assert not _Supervisor.made
        return
    assert str(stopped.value) == "holon: recorded"
    sup = _Supervisor.made[0]
    plain = {**OFFLOAD, "toy.ram": "fit"}
    got = [(c.plugin_options, lock is not None) for c, lock in sup.history]
    if case == "dense path":
        assert got == [({}, False)] and not sup.memory_only and not sup.once
        return
    assert model.asked == [({**OFFLOAD} if "given" in case else {}, 24 * GiB)] and model.cards[-1] == FP.cls
    assert "30.0 GiB, more than this GPU's 24 GiB" + (", the lock's fallback" if lock else "") in err
    assert ("toy.store=offload toy offload" if "given" not in case else "GiB: toy offload") in err
    answer = [(plain, False), (OFFLOAD, False)]
    if lock is None:
        assert got == answer and sup.memory_only == {0: "(spilled: toy.ram=fit toy fit)"} and sup.once == {1}
        return
    assert got == answer + [(plain, True), (OFFLOAD, True)] and set(sup.memory_only) == {0, 2}
    assert sup.once == ({1, 2, 3} if case == "stale lock" else {1})
    started = []

    async def start(config, target, lock):    # the lock refused; the answer serving, or failing (no retry: given up)
        started.append(sup.history.index((config, lock)))
        if lock is not None or case != "stale lock":
            raise StartFailed("plugin" if lock else "error", "refused at build")
        return types.SimpleNamespace(client=types.SimpleNamespace(ready={}))
    monkeypatch.setattr(supervisor_module.EngineProcess, "start", start)
    real = Supervisor(sup.history, memory_only=sup.memory_only, once=sup.once)
    asyncio.run(real._launch())
    assert started == [3, 1] and (real._failure is None) == (case == "stale lock")


@pytest.mark.parametrize("case", ["serves", "bundle fails", "both fail"])
def test_the_bundle_is_made_while_the_engine_starts_and_joined_before_serving(tmp_path, monkeypatch, case):
    """The frontend's bundle is made in a thread beside the start and served once joined; one that fails fails the
    start with its own error, the engine stopped; a refused start still collects the thread (once made)."""
    served = []

    async def serves(client, bundle, host, port, options):
        served.append(bundle)
    model = _Model(moe=False, bundle=ValueError("no tokenizer here") if "fail" in case else "the bundle")
    raises = {"serves": contextlib.nullcontext(), "bundle fails": pytest.raises(ValueError, match="no tokenizer here"),
              "both fail": pytest.raises(SystemExit, match="recorded")}[case]
    with raises:
        _serve(tmp_path, monkeypatch, ["<path>"], model, serves=serves, refuse=case == "both fail")
    assert model.made == [False] and served == (["the bundle"] if case == "serves" else [])
    assert _Supervisor.made[0].closed == (case != "both fail")
