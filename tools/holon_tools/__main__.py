"""Command line: the `holon impact | propagate | tune` commands of design §4.4 and §4.6, and `profile`
(docs/dev/v1-offload.md F2).

    python -m holon_tools impact <unit | path | A..B>... [--plans plans]
    python -m holon_tools propagate <model> [--class C] [--new-model] [--approve] [--allow-approx] [--plans plans]
                                    [--verify]   # the lock checked from this install (a pip install's), no writes
                                    [--from <lock>]  # its engine settings and kernel pins are the config
                                    [--supersedes <old model id>]   # with --new-model: the build it replaces
                                    [--score-only <dir>]   # with --from and --reference: L2 only, recordings saved
                                    [--snapshot-runs 2] [--golden <fp32 golden> --floor <floor>...]
                                    [--reference <bf16 GPU reference>...]   # instead of the golden (D15a)
                                    [--prompts judge/prompts/v1.jsonl]
                                    [engine flags: --device --dtype --max-seqs ...]
    python -m holon_tools tune <model> [--ops op ...] [--batch 8] [--tokens 64] [--cpu-split] [--no-lock]
                                [--json record] [the flags of propagate]
                                [--spec-k none|<k>...] [--spec-k-t1 none|<k>...]   # D3's draft A/B, as served
                                [--draft-vocab none|<sha16>]
                                [--prefill-ref <lock> [--prefill-ref-python <python>]] [--ab-rounds 3]
                                [--draft-ab-only | --draft-options spec.k=3 mtp.vocab=<sha16> ...]  # KEY=: unset
    python -m holon_tools same-recordings <dir or recording> <dir or recording>   # tensors equal, meta aside
    python -m holon_tools profile <model> [--prompts judge/prompts/v1.jsonl] [--max-tokens 64]
                                  [--name <stem>.profile.json] [engine flags]
    python -m holon_tools draft-vocab <model> [--prompts <set>...] [--corpus <set>...] [--span 1024]
                                      [--exclude <bench requests.json> ...] [--max-tokens 8192] [--tokens 1000000]
                                      [--out .] [--json record] [engine flags]
    python -m holon_tools draft-vocab <file> --ship   # into drafters.mtp's vocab/ (mtp.vocab = "<sha16>")

`propagate` and `tune` exit 0 when nothing needs doing or the lock was written (a byte-identical trace advances
without L2), 2 when the new lock needs an approval (re-run with --approve to write it), 1 on failure — a lock binding
an `approx` plugin (docs/dev/v1-offload.md §6) included, unless --allow-approx says a human gated it. The golden and
floor
are needed only when the trace moves.

The lock's kernel pins carry over (they isolate a model from kernels installed since); engine settings come from the
flags, so changing one is a visible plan change that goes through the checks. With `--from <lock>` (e.g. a new build's
first lock from the old build's: docs/dev/v1-draft-start.md D1) the engine settings and kernel pins are that lock's,
with no re-bench; a flag for a setting a plan records (or a kernel pin) is refused beside it, the others
(`--memory-fraction`, `--host-memory` …) stay, and `propagate` stops before any snapshot or L2 when the plan's engine
settings and sites are not the lock's (bar 2), writing nothing. `--score-only <dir>` builds that config on any
checkpoint, runs L2 in its reference form and saves the candidate recordings to `<dir>` (named as their references),
writing no lock; `same-recordings` compares two such directories' tensors. `--supersedes <old model id>` marks the old
build superseded by the new one once its first lock is written (`superseded_by` in its `source.toml`).

The host memory of `propagate`, `tune`, `profile` and `draft-vocab` is, on a GPU, `holon serve`'s budget
(`cli.host_budget`: the RAM available less the headroom, docs/dev/v1-auto-config.md D1, P2's amendment) unless
`--host-memory` overrides it; a plan records no host memory (`plans.NOT_PLANNED`), so a lock never holds this machine's
figure; the draft A/B's arms take the same `--host-memory`, which their records write as "auto" where it was derived.
Unlike `holon serve`, they take no pin lock: give concurrent runs their own `--host-memory`, or run one at a time on a
host. A CPU run keeps 0.

`tune` runs D3's draft A/B first, while its process holds no CUDA context (each arm is a fresh process on the card):
on a fixed-k card the k (`--spec-k`, default 2 and 3), then the k of requests at temperature 1 or above
(`--spec-k-t1`, default 1, 2 and 3: `spec.k`'s `t1` table, docs/dev/v1-per-temp-k.md), then the draft vocabularies,
each arm the config the lock is written from with the candidate's options; then the measured settings
(`--cpu-split`, `--clock`, `--spec-cost`) and the kernels on the drafting adopted. `--draft-ab-only` stops after the
A/B, printing its outcome as the `--draft-options` a later tune takes instead of running it.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import statistics
import subprocess
import sys

import torch
from holon.api import Lock, Plan, parse_versioned
from holon.core import plans, platform
from holon.core.assembly import resolve_model
from holon.core.cli import engine_config, engine_flags, engine_settings, host_budget, layered
from holon.core.engine import Engine, EngineConfig
from holon.core.plugins import PluginSet, discover
from holon_judge.golden import resolve_model as checkpoint_dir
from holon_judge.recording import PromptSet, Recording
from holon_judge.snapshot import Snapshot, trace
from holon_std.spec.fixed_k.plugin import parse as k_tables

from . import ab, impact, locks, profile, propagate, tune, vocab

DEFAULT_PROMPTS = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts" / "v1.jsonl"
SPEC_K = (2, 3)                                  # a fixed-k card's k the draft A/B tries by default (D3)
T1_K = (1, 2, 3)                                 # and its `t1` class's k (docs/dev/v1-per-temp-k.md §2)
T1_T = 1.0                                       # that stage's arms' temperature: the class's least, the API's default
DRAFT_OPTIONS = ("spec.k", "mtp.vocab", "mtp.vocab_min")


def _impact(a: argparse.Namespace) -> int:
    try:
        units = impact.changed_units(a.changes, plans.unit_dirs(discover()), impact.repo_root())
    except ValueError as e:
        raise SystemExit(str(e)) from None
    print(f"changed units: {', '.join(sorted(units)) or '-'}")
    for lock, hit in impact.impact(locks.heads(a.plans), units):
        print(f"{lock.plan.model_id}  {lock.plan.fingerprint_class}: {', '.join(hit)}")
    return 0


def _config(a: argparse.Namespace) -> EngineConfig:
    """The engine config of `a.model`: the flags', or with `--from` the lock's settings and kernel pins under the
    flags given, none of them a setting a plan records."""
    model = str(checkpoint_dir(a.model))
    if a.from_lock is None:
        return engine_config(model, a)
    if planned := sorted(k for k in a.given if k not in plans.NOT_PLANNED or k in ("kernels", "kernel_preferences")):
        raise SystemExit(f"--from {a.from_lock}: the lock's plan sets the engine; drop "
                         + ", ".join("--" + k.replace("_", "-") for k in planned))
    lock = plans.read(a.from_lock)
    settings = plans.lock_overrides(lock)
    del settings["kernel_preferences"]                  # rebuilt as hard pins
    return EngineConfig(model=model, **layered(settings, a.given) | {"kernels": _pins(lock),
                                                                      "host_memory": a.host_memory})


def _start(a: argparse.Namespace, config: EngineConfig) -> tuple[Lock | None, dict[str, str], str]:
    """The lock to start from — the newest of `--class`, else of this machine's class, else of the nearest class
    (`--new-model` asserts there is none of `--class` or this machine's class: another class's lock does not stop a
    first one here) —, the kernel pins it implies here, and the model id to write under: the history of the
    checkpoint's build if there is one (whatever name the file has here), else its identity."""
    plugins = PluginSet(discover())
    try:
        model_id = plans.history_id(a.plans, resolve_model(plugins, config)[0].identity())
    except ValueError as e:
        raise SystemExit(str(e)) from None
    fp = platform.fingerprint(torch.device(config.device))
    if a.cls:
        start = plans.newest(a.plans, model_id, a.cls)
    elif a.new_model:                                   # this class, with or without the CPU's tier
        start = next(filter(None, (plans.newest(a.plans, model_id, plans.lock_class(fp, tier))
                                   for tier in (True, False))), None)
    else:
        start = (plans.nearest_class(a.plans, model_id, fp) or (None,))[0]
    if start is not None and a.new_model:
        raise SystemExit(f"{model_id}: has a lock already; drop --new-model")
    if start is None:
        if not a.new_model:
            raise SystemExit(f"{model_id}: no lock {f'for class {a.cls}' if a.cls else 'yet'}; use --new-model "
                             "for a first one")
        return None, {}, model_id
    pins = _pins(start)
    if start.plan.fingerprint_class != fp.cls:
        # Another class's choices are only preferences here: keep the pins this machine can run.
        print(f"no lock for {fp.cls}: starting from {start.plan.fingerprint_class}'s")
        device = torch.device(config.device).type
        pins = {op: p for op, p in pins.items() if p in plugins.installed and plugins.available(p, device)}
    return start, pins, model_id


def _pins(lock: Lock) -> dict[str, str]:
    """The lock's kernel choices, which the tools rebuild as hard pins (an op bound to two providers stays unpinned)."""
    pins = plans.lock_overrides(lock)["kernel_preferences"]
    ops = {parse_versioned(key.rpartition("/")[2])[0] for key in lock.plan.sites}
    if split := sorted(ops - pins.keys()):
        print(f"{lock.plan.model_id}: {split} bound to several providers; left to default priority")
    return pins


class _Against:
    """D1's bar 2 on `checks`: the plan built must have the `--from` lock's engine settings and sites, checked as it is
    built, before any snapshot or L2 runs; on a difference the run stops and writes no lock."""

    def __init__(self, checks: propagate.Checks, lock: pathlib.Path) -> None:
        self.checks, self.lock = checks, lock

    def plan(self) -> Plan:
        plan = self.checks.plan()
        if moved := [k for k in plans.diff(plans.read(self.lock).plan, plan) if k.startswith(("engine:", "site:"))]:
            raise SystemExit(f"against --from {self.lock}: engine and sites differ at {moved}; no lock written")
        print(f"against --from {self.lock}: engine and sites equal")
        return plan

    def __getattr__(self, name: str):
        return getattr(self.checks, name)


def _run(a: argparse.Namespace, start: Lock | None, config: EngineConfig, model_id: str,
         against: pathlib.Path | None = None) -> int:
    """Check `config` against `start` (and, `against`, a `--from` lock's engine and sites first) and write the new
    lock if the outcome allows."""
    prompts = PromptSet.load(a.prompts)
    if a.reference and (a.golden or a.floor):
        raise SystemExit("--reference replaces --golden and --floor (D15a)")
    l2 = (propagate.L2Inputs(prompts, references=tuple(a.reference)) if a.reference else
          propagate.L2Inputs(prompts, a.golden, tuple(a.floor)) if a.golden and a.floor else None)
    stored = start and start.snapshot and propagate.snapshot_path(a.plans, start.plan, start.snapshot)
    previous = Snapshot.load(stored) if stored and stored.is_file() else None
    fp = platform.fingerprint(torch.device(config.device))
    # The stored trace's pools, so the new one is recorded on the same (from another process, another day) — on its
    # own class, pool settings and drafting only: another class's card may not hold them (an RTX 4090's pools on an
    # RTX 5080), another context, rows or step size other pools (a 262,144-token tune is not a 131,072-token lock's),
    # and another drafting other arenas (k's graphs, a draft vocabulary's head), so it measures. The settings are the
    # stored file's own (a lock whose trace is unchanged reuses its predecessor's file); a file from before they were
    # recorded is taken at the lock's context.
    same = start is not None and start.plan.fingerprint_class == fp.cls
    sized = previous.meta.get("pools_at") if previous is not None else None
    if same and (sized != propagate.pools_at(config) if sized is not None else
                 start.plan.engine.get("max_model_len") != config.max_model_len):
        print("pools measured: the stored snapshot's were sized at other settings")
        same = False
    if same and _drafting(start.plan.engine) != _drafting(vars(config), requested=True):
        print("pools measured: the drafting differs from the lock's")
        same = False
    pools = previous.meta.get("pool_bytes") if previous is not None and same else None
    checks = propagate.EngineChecks(config, trace(prompts), l2, pools, model_id)
    checks = checks if against is None else _Against(checks, against)
    if getattr(a, "verify", False):            # propagate's (tune always measures)
        if start is None:
            raise SystemExit(f"{model_id}: --verify needs a lock to check")
        ok, lines = propagate.verify(start, checks, a.snapshot_runs)
        print("\n".join(lines))
        return 0 if ok else 1
    outcome = propagate.decide(start, checks, fp, previous, a.snapshot_runs)
    print(propagate.report(outcome))
    written = outcome.verdict == "advance" or (outcome.verdict == "approve" and a.approve)
    if written:
        found = start and plans.history(a.plans, start.plan.model_id, start.plan.fingerprint_class)
        inherited = locks.judged_of(found[-1]) if found and start.plan.fingerprint_class == fp.cls else None
        try:
            print(f"wrote {propagate.write(a.plans, outcome, a.allow_approx, inherited)}")
        except ValueError as e:
            raise SystemExit(str(e)) from None
    if written or outcome.verdict == "unchanged":       # the hub revision measured (a propagation round: every one)
        try:
            identity = resolve_model(PluginSet(discover()), config)[0].identity()
            if line := locks.record_source(a.plans, model_id, config.model, identity):
                print(line)
        except Exception as e:  # noqa: BLE001 — the lock is written: its run's outcome stands
            print(f"source.toml not written: {type(e).__name__}: {e}")
    return 0 if written else {"unchanged": 0, "approve": 2}.get(outcome.verdict, 1)


def _drafting(engine: dict, requested: bool = False) -> tuple:
    """An engine table's drafting: its draft tokens and the draft A/B's options; a config's (`requested`) draft tokens
    as an engine records them: 0 where no draft policy is installed (`Engine`'s drafting predicate)."""
    options, k = engine.get("plugin_options") or {}, engine.get("max_draft_tokens")
    if requested and not any(True for _ in PluginSet(discover()).by_slot("draft_policy")):
        k = 0
    return k, [options.get(o) for o in DRAFT_OPTIONS]


def _propagate(a: argparse.Namespace) -> int:
    config = _config(a)
    if a.score_only is not None:
        return _score_only(a, config)
    if a.supersedes and not a.new_model:
        raise SystemExit("--supersedes: a new build's first lock supersedes the old one (--new-model)")
    start, pins, model_id = _start(a, config)
    if a.supersedes and (a.supersedes == model_id or a.supersedes not in plans.model_ids(a.plans)):
        raise SystemExit(f"--supersedes {a.supersedes}: no lock history of another build under {a.plans}")
    done = _run(a, start, config if a.from_lock else dataclasses.replace(config, kernels=pins), model_id,
                a.from_lock)
    if done == 0 and a.supersedes:                       # the new build's first lock is written
        print(locks.supersede(a.plans, a.supersedes, model_id))
    return done


def _score_only(a: argparse.Namespace, config: EngineConfig) -> int:
    """L2 in its reference form on `config` (the `--from` lock's), each candidate recording saved; no lock."""
    if a.from_lock is None or not a.reference:
        raise SystemExit("--score-only needs --from <lock> and --reference <recording>...")
    checks = propagate.EngineChecks(config, [], propagate.L2Inputs(PromptSet.load(a.prompts),
                                                                   references=tuple(a.reference)),
                                    recordings=a.score_only)
    passed, report = checks.l2()
    print(f"{report}\ncandidate recordings in {a.score_only}")
    return 0 if passed else 1


def _tune(a: argparse.Namespace) -> int:
    config = _config(a)
    start, pins, model_id = (None, {}, None) if a.no_lock else _start(a, config)
    base = config if a.from_lock else dataclasses.replace(config, kernels=pins)
    record = {}
    # D3 first, before this process builds an engine (its arms are fresh processes on this card, which a context of
    # ours would hold memory on): what follows is measured on the drafting the lock ships
    if a.draft_options:
        adopted = _given_drafts(a.draft_options, base)
    elif start is not None and (drafts := _draft_ab(a, start, base)):
        record["drafts"], adopted = drafts
    else:
        adopted = None
    if adopted:
        options = layered({"plugin_options": base.plugin_options}, {"plugin_options": adopted["options"]})
        base = dataclasses.replace(base, plugin_options=options["plugin_options"],                # KEY=: unset
                                   max_draft_tokens=adopted.get("max_draft_tokens", base.max_draft_tokens))
    if a.draft_ab_only:
        given = " ".join(f"{k}={v}" for k, v in (adopted or {"options": {}})["options"].items())
        print(f"drafts adopted: --draft-options {given}" if given else "drafts: none adopted")
        if a.json:
            pathlib.Path(a.json).write_text(json.dumps(record, indent=1) + "\n")
        return 0
    engine = Engine(base)
    resolved = _pins(Lock(locks.plan_of(engine)))  # every tuned op starts pinned to what the base resolves to
    ops = tune.candidates(engine, tuple(a.ops))
    store = engine.ctx.shared_objects.get("std.moe.offload")
    misses = store and store.top_k * engine.verify_tokens            # a graphed pass's most
    isa = engine.ctx.fingerprint.cpu_isa
    page_unit = max((p.unit_bytes for p in engine.ledger.pools.values() if p.tokens_per_unit and not p.host),
                    default=0)                       # the SSD level's I/O unit: a page, unit-major (D10)
    engine.close()
    del engine, store
    if a.cpu_split:                                  # F5b first: the kernels are then tuned with its decision in
        if not misses:
            raise SystemExit("--cpu-split: the engine flags must offload experts (--plugin-options moe.store=…)")
        prompts = [p.ids for p in PromptSet.load(a.prompts).prompts]

        def with_options(extra: dict[str, str]) -> float:
            trial = dataclasses.replace(base, plugin_options=base.plugin_options | extra)
            return tune.decode_rate(trial, a.batch, tokens=a.tokens, prompts=prompts)
        extra, record["cpu_split"] = tune.split(with_options, misses, isa)
        print(f"F5b: F5a {record['cpu_split']['f5a']:.1f} tok/s; threads at half the misses " + ", ".join(
            f"{t}: {r:.1f}" for t, r in record["cpu_split"]["threads_at_half"].items()) + "; shares " + ", ".join(
            f"{s}: {r:.1f}" for s, r in record["cpu_split"]["shares"].items()) + f"; gain "
            f"{record['cpu_split']['gain']:+.1%}: " + (f"taken ({extra})" if extra else "F5a stays"))
        base = dataclasses.replace(base, plugin_options=base.plugin_options | extra)

    if a.ssd_rates:                                  # this host's drive (D4): the level's clock rates
        threads = int(base.plugin_options.get("state_tier.io_threads", 3))
        got = record["ssd_rates"] = tune.ssd_rates(a.ssd_rates, a.ssd_unit or page_unit, threads)
        rates = {f"state_tier.ssd.{k}": f"{got[k]:.4g}" for k in ("read", "write", "mixed", "read_beside")}
        print("ssd rates: " + ", ".join(f"{k} {v}" for k, v in rates.items()) + f" (O_DIRECT {got['o_direct']})")
        if base.plugin_options.get("state_tier.levels") == "ssd":
            base = dataclasses.replace(base, plugin_options=base.plugin_options | rates)
    if a.clock:                                      # the tier's clock, on the settings the lock will run
        if not base.slots.get("tier"):
            raise SystemExit("--clock: the engine flags must bind a tier (--slots tier=std.state_tier)")
        samples = tune.step_times(base)
        cost = ",".join(f"{v:.6g}" for v in tune.clock(samples))
        record["clock"] = {"samples": samples, "step_cost": cost}
        print("clock: " + ", ".join(f"{t} tok × {r} rows {s * 1e3:.1f} ms" for t, r, s in samples)
              + f"; step_cost {cost}")
        base = dataclasses.replace(base, plugin_options=base.plugin_options | {"state_tier.step_cost": cost})

    if a.spec_cost:                                  # the draft policy's wide step, on the settings the lock will run
        runs = tune.spec_cost(base, [p.ids for p in PromptSet.load(a.prompts).prompts])
        steps = {w: statistics.median(t) for w, t in runs.items()}
        narrow, wide = min(steps), max(steps)
        cost = f"{steps[wide] / steps[narrow]:.3g}"
        record["spec_cost"] = {"step_seconds": runs, "spec_cost": cost}
        print("spec cost: " + ", ".join(f"width {w} {t * 1e3:.2f} ms ({min(runs[w]) * 1e3:.2f}–"
                                        f"{max(runs[w]) * 1e3:.2f})" for w, t in steps.items()) + f"; spec.cost {cost}")
        base = dataclasses.replace(base, plugin_options=base.plugin_options | {"spec.cost": cost})

    def rate(trial: dict[str, str]) -> float:
        return tune.decode_rate(dataclasses.replace(base, kernels=trial), a.batch, tokens=a.tokens)

    pins, rates = tune.tune(resolved, ops, rate)
    for op, by in rates.items():
        print(f"{op}: " + ", ".join(f"{p} {r:.1f} tok/s" for p, r in sorted(by.items(), key=lambda x: -x[1])))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(record | {"kernel_rates": rates}, indent=1) + "\n")
    if a.no_lock:
        return 0
    return _run(a, start, dataclasses.replace(base, kernels=pins), model_id)


def _served(a: argparse.Namespace) -> tuple[EngineConfig, pathlib.Path | None]:
    """The model's engine config as its lock for this card (or the nearest class's) sets it, under the flags given
    (`--no-lock`: the flags alone), and the lock's file."""
    model = str(checkpoint_dir(a.model))
    flags = {k: v for k, v in engine_settings(a).items() if k != "max_model_len" or v != "auto"}
    found = None if a.no_lock else plans.nearest_class(
        a.plans, plans.history_id(a.plans, resolve_model(PluginSet(discover()), EngineConfig(model))[0].identity()),
        platform.fingerprint(torch.device(flags.get("device", "cuda"))))
    if found is not None:
        print(f"from {found[2]}, under the flags given")
    return (EngineConfig(model=model, **layered(plans.lock_overrides(found[0]) if found else {}, flags)),
            found and found[2])


def _given_drafts(items: list[str], config: EngineConfig) -> dict:
    """`--draft-options`: the draft A/B's outcome given (a fixed-k card's k, a draft vocabulary), not measured."""
    if any("=" not in i for i in items):
        raise SystemExit(f"--draft-options: expected KEY=VALUE items, got {items}")
    options = dict(i.split("=", 1) for i in items)
    if bad := sorted(set(options) - set(DRAFT_OPTIONS)):
        raise SystemExit(f"--draft-options: {bad}: only the draft A/B's options, {list(DRAFT_OPTIONS)}")
    k = options.get("spec.k")
    most = k and max(n for table in k_tables(k).values() for _, n in table)
    return {"options": options} | ({"max_draft_tokens": max(most, config.max_draft_tokens)} if k else {})


def _own_ks(spec: str) -> tuple[int, int | None] | None:
    """A fixed-k `spec.k`'s k and its `t1` table's (None: none, the class takes the k), None when a table goes by
    running requests."""
    tables = k_tables(spec)
    if any(len(t) > 1 for t in tables.values()):
        return None
    return tables[""][0][1], tables["t1"][0][1] if "t1" in tables else None


def _k_option(k: int, t1: int | None) -> str:
    """`spec.k` for k and the `t1` class's k (None, or k itself: no `t1` table)."""
    return str(k) if t1 in (None, k) else f"{k};t1={t1}"


def _spec_ks(a: argparse.Namespace, config: EngineConfig, t1: bool = False) -> list[int]:
    """The k a fixed-k card's A/B tries beside its own for every request (`--spec-k`, default SPEC_K), or for the `t1`
    class (`--spec-k-t1`, default T1_K: its own then depends on the k adopted); `none`: no such stage."""
    flag, given = ("--spec-k-t1", a.spec_k_t1) if t1 else ("--spec-k", a.spec_k)
    fixed = config.slots.get("draft_policy") == "std.spec.fixed_k"
    if given == ["none"] or not fixed and not given:
        return []
    if not fixed:
        raise SystemExit(f"{flag}: the draft policy is {config.slots.get('draft_policy')}, not std.spec.fixed_k")
    own = str(config.plugin_options.get("spec.k", config.max_draft_tokens))
    if (mine := _own_ks(own)) is None:               # fixed_k's per-rows table, "<rows>:<k>,…"
        if given:
            raise SystemExit(f"{flag}: spec.k is a per-rows table ({own}); the k A/B compares one k")
        print(f"draft A/B: no {'k-t1' if t1 else 'k'} stage (spec.k is a per-rows table, {own})")
        return []
    try:
        return [k for k in ([int(k) for k in given] if given else T1_K if t1 else SPEC_K) if t1 or k != mine[0]]
    except ValueError:
        raise SystemExit(f"{flag}: k values or none, got {given}") from None


def _tree(python: str | None) -> str | None:
    """The commit of the tree `python` imports Holon from (default: this process's)."""
    if python is None:
        return locks.commit()
    where = subprocess.run([python, "-c", "import holon, os; print(os.path.dirname(holon.__file__))"],
                           capture_output=True, text=True, check=True).stdout.strip()
    return locks.commit(pathlib.Path(where))


def _ref_checkpoint(lock: pathlib.Path, config: EngineConfig, tuned: str) -> tuple[str | None, str]:
    """The checkpoint `--prefill-ref`'s arm loads (None: the tuned one, of identity `tuned`, when the reference lock is
    of its build; else the lock's own build, from the hub cache at the revision its history's `source.toml` records)
    and its identity, checked to be the lock's build."""
    plan = plans.read(lock).plan
    want = plan.model_id
    if want.rpartition("@")[2] == tuned.rpartition("@")[2]:
        return None, tuned
    root = lock.resolve().parents[len(pathlib.PurePath(want, plan.fingerprint_class).parts)]   # the plans tree
    rev, hub = plans.source(root, want).get("revision"), locks.hub_snapshot(config.model)
    if rev is None or hub is None:
        raise SystemExit(f"--prefill-ref {lock}: its build {want} is not the tuned {tuned}, and "
                         + ("its history records no hub revision (source.toml)" if rev is None else
                            f"the tuned checkpoint is not in a hub cache ({config.model})")
                         + ": give a reference lock of the tuned build, or none (`base`)"
                         + ("" if hub else ", or tune a hub-cache checkpoint"))
    repo, snapshot, below = hub
    path = snapshot.with_name(rev) / below
    identity = path.exists() and resolve_model(PluginSet(discover()), dataclasses.replace(config, model=str(path))
                                               )[0].identity()
    if not identity or identity.rpartition("@")[2] != want.rpartition("@")[2]:
        files = f" --include '{pathlib.PurePath(below).parent}/*'" if "/" in below else f" {below}" if below else ""
        raise SystemExit(f"--prefill-ref {lock}: its build {want} is not in the hub cache at revision {rev}"
                         + (f" ({path} is {identity})" if identity else "")
                         + f" (`hf download {repo}{files} --revision {rev}` fetches it)")
    return str(path), identity


def _draft_ab(a: argparse.Namespace, start: Lock, config: EngineConfig) -> tuple[dict, dict] | None:
    """D3's A/B on `config`, the config the tune writes its lock from, as served: k first on a fixed-k card, then its
    `t1` class's k (arms at temperature T1_T, adopted by the equal-text rule: docs/dev/v1-per-temp-k.md §2; a
    candidate whose engine serves less context than base's is held, its reason recorded: `ab.held`; the winner's
    greedy decode within `ab.GREEDY_FLOOR` of base's, `ab.greedy_held`; every arm at the lock's max_seqs), then the
    draft vocabularies (the shipped files counted on this model with its tokenizer, or `--draft-vocab`'s) at the k
    adopted, each at `mtp.vocab_min` 1 and, on an offload card, at the 99.9% cut. Every arm starts from the lock
    `config` came from (`--from`'s, else the newest of the history tuned), with `config`'s other settings and the
    candidate's options as flags (`ab.flags`). The record and the options adopted; None: nothing to try."""
    if not config.max_draft_tokens or "drafter" not in config.slots:
        return None
    ks, hot, files = _spec_ks(a, config), _spec_ks(a, config, t1=True), []
    source, plugin = resolve_model(PluginSet(discover()), config)
    tokenizer = source.tokenizer()
    if a.draft_vocab != "none":
        files = vocab.matching(start.plan.model_id.rpartition("@")[0], vocab.tokenizer_digest(tokenizer),
                               plugin.recipe(source.config(), source.kind).vocab, a.draft_vocab)
    if not ks and not hot and not files:
        return None
    device = torch.device(config.device)
    cls = platform.fingerprint(device).gpu           # (device properties: no CUDA context)
    gpu = ab.card(a.ab_gpu, device, cls)
    ab.check_corpus(a.ab_corpus, tokenizer.get_vocab())
    tag = f"{cls}-{os.getpid()}"                     # two tunes from one tree: their sessions apart
    lock = a.from_lock or plans.history(a.plans, start.plan.model_id, start.plan.fingerprint_class)[-1]
    served, given = plans.lock_overrides(plans.read(lock)), set(getattr(a, "given", ()))
    ref = []                                         # the prefill floor's reference: another lock, else `base`
    record = {"lock": str(lock), "prefill_ref": {"lock": str(a.prefill_ref or "base"),
                                                 "tree": _tree(a.prefill_ref_python if a.prefill_ref else None)}}
    if a.prefill_ref is not None:
        model, record["prefill_ref"]["model"] = _ref_checkpoint(a.prefill_ref, config, source.identity())
        ref = [{"name": "ref", "engine": "holon", "lock": str(a.prefill_ref),
                "flags": f"--auto --host-memory {config.host_memory}",
                "ctx": plans.read(a.prefill_ref).plan.engine["max_model_len"]}
               | ({"model": model} if model else {})
               | ({"python": a.prefill_ref_python} if a.prefill_ref_python else {})]
    out, adopted = pathlib.Path(a.ab_out or ab.LOGS / f"tune-ab-{tag}"), {"options": {}}
    auto_host = None if "host_memory" in given else config.host_memory     # (the sessions' files write it "auto")

    def arm(name: str, options: dict[str, str], k: int | None = None) -> dict:
        trial = dataclasses.replace(config, plugin_options=config.plugin_options | adopted["options"] | options,
                                    max_draft_tokens=k or adopted.get("max_draft_tokens", config.max_draft_tokens))
        return {"name": name, "engine": "holon", "lock": str(lock), "ctx": config.max_model_len,
                "flags": ab.flags(served, trial, given | {"host_memory"})}    # (this process's budget, once)

    def decide(stage: str, candidates: dict[str, tuple[dict, int | None, int]], temperature: float | None = None
               ) -> str | None:
        arms = [arm("base", {}), *ref, *(arm(n, o, k) for n, (o, k, _) in candidates.items())]
        hot = temperature is not None           # the `t1` class's stage: its arms as many requests as the lock serves
        if hot:                                  # every arm's requests sampled alike (bench/offload_ctx.py)
            arms = [x | {"temperature": temperature, "seqs": config.max_seqs} for x in arms]
        guarded = set(candidates) if hot else set()                     # the context guard
        rows = ab.session(f"tune-{stage}-{tag}", arms, config.model, gpu, a.ab_corpus, config.max_model_len, out,
                          a.ab_rounds, cls=cls, guarded=guarded, auto_host=auto_host)
        held = {n: why for n in guarded if (why := ab.held(rows, n, config.max_model_len))}
        if auto_host:                            # (a clamped context's figures are the RAM's, as `session` writes them)
            held = {n: ab.FIGURES.sub("<n>", why) for n, why in held.items()}
        verdicts = {n: ab.verdict(rows, n, ref="ref" if ref else "base", geo=hot) for n in candidates if n not in held}
        won = ab.choose(verdicts, lambda n: candidates[n][2])
        record[stage] = {"verdicts": verdicts, "adopted": won, "declined": sorted(set(candidates) - {won})} | (
            {"held": held} if held else {})
        print(f"{stage}: " + ", ".join([*(f"{n} gain {v['gain']:.4f} prefill {v['prefill']} "
                                          f"{'adopted' if n == won else 'declined'}" for n, v in verdicts.items()),
                                        *(f"{n} declined (context: {why})" for n, why in held.items())]))
        if hot and won is not None:              # the winner's greedy decode (base's text): within the greedy floors
            two = [x | {"seqs": config.max_seqs} for x in (arm("base", {}), arm(won, *candidates[won][:2]))]
            greedy = ab.session(f"tune-{stage}-greedy-{tag}", two, config.model, gpu, a.ab_corpus,
                                config.max_model_len, out, a.ab_rounds, cls=cls, auto_host=auto_host)
            ab.same_text(greedy, won)
            why = ab.greedy_held(greedy, won)
            record[stage]["greedy"] = {"verdict": ab.verdict(greedy, won, geo=True)} | ({"held": why} if why else {})
            print(f"{stage}: {won} greedy " + (f"declined ({why})" if why else "within the floor"))
            if why:
                record[stage]["adopted"], won = None, None
                record[stage]["declined"] = sorted(candidates)
        if won is not None:
            adopted["options"] |= candidates[won][0]
            if candidates[won][1]:
                adopted["max_draft_tokens"] = candidates[won][1]
        return won

    def own() -> tuple[int, int | None]:             # `_own_ks` of the spec.k adopted so far
        return _own_ks(str(adopted["options"].get("spec.k", config.plugin_options.get("spec.k",
                                                                                        config.max_draft_tokens))))
    if ks:                                           # every request's k: a `t1` table kept as it is
        k, t = own()
        if candidates := {f"k{n}": ({"spec.k": _k_option(n, t)}, max(n, config.max_draft_tokens), 0)
                          for n in ks if n != k}:
            decide("k", candidates)
    if hot:                                          # then the `t1` class's, over the k adopted
        k, t = own()
        most = adopted.get("max_draft_tokens", config.max_draft_tokens)
        if candidates := {f"t1-k{n}": ({"spec.k": _k_option(k, n)}, max(n, most), 0)
                          for n in hot if n != (k if t is None else t)}:
            decide("k-t1", candidates, T1_T)
    offload = str(config.plugin_options.get("moe.store", "")).partition("@")[0] == "std.moe.offload"
    candidates = {}
    for sha, d in files:
        candidates[f"vocab-{sha}-1"] = ({"mtp.vocab": sha, "mtp.vocab_min": "1"}, None, len(d["ids"]))
        if offload:
            cut = vocab.cutoff(d["counts"])
            candidates[f"vocab-{sha}-{cut}"] = ({"mtp.vocab": sha, "mtp.vocab_min": str(cut)}, None,
                                                 sum(c >= cut for c in d["counts"]))
    if candidates:
        decide("vocab", candidates)
    return record, adopted


def _same_recordings(a: argparse.Namespace) -> int:
    """D1's bar 2: two runs' recordings (files, or directories of them matched by name) hold equal tensors, compared
    with `torch.equal`; their metadata (the checkpoint's hub revision, the GPU class) aside."""
    first, second = (sorted(p.iterdir()) if p.is_dir() else [p] for p in (a.first, a.second))
    if a.first.is_dir() and [p.name for p in first] != [p.name for p in second]:
        print(f"the recordings differ in name: {[p.name for p in first]} against {[p.name for p in second]}")
        return 1
    if not first:
        print(f"no recordings in {a.first}: nothing compared")
        return 1
    same = True
    for x, y in zip(first, second, strict=True):
        equal = Recording.load(x).same_tensors(Recording.load(y))
        print(f"{x.name}: {'tensors equal' if equal else 'tensors differ'}")
        same &= equal
    return 0 if same else 1


def _profile(a: argparse.Namespace) -> int:
    if a.ship:
        print(f"shipped {profile.ship(pathlib.Path(a.model))}")
        return 0
    config, _ = _served(a)
    model = config.model
    counts, directory = profile.profile(config, [p.ids for p in PromptSet.load(a.prompts).prompts], a.max_tokens)
    name = a.name or profile.default_name(pathlib.Path(model))
    print(f"wrote {profile.write(directory, name, counts)}: moe.placement.profile={name}")
    return 0


def _draft_vocab(a: argparse.Namespace) -> int:
    if a.ship:
        print(f"shipped {vocab.ship(pathlib.Path(a.model))}")
        return 0
    config, lock = _served(a)
    source, plugin = resolve_model(PluginSet(discover()), config)
    tokenizer, size = source.tokenizer(), plugin.recipe(source.config(), source.kind).vocab
    prompts, spans = vocab.prompts(tokenizer, size, a.prompts, a.corpus, a.span, a.exclude)
    outputs = vocab.count(config, prompts, a.max_tokens)
    model_id = plans.history_id(a.plans, source.identity())
    data, record = vocab.build(model_id.rpartition("@")[0], vocab.tokenizer_digest(tokenizer), size, outputs)
    record |= {"model_id": model_id, "lock": str(lock.relative_to(a.plans)) if lock else None,
               "commit": locks.commit(), "max_tokens": a.max_tokens, "span": a.span,
               "exclude": {"requests": [p.name for p in a.exclude], "spans": spans},
               "prompt_sets": [p.name for p in a.prompts], "corpus": [p.name for p in a.corpus]}
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record | {"exclude": {"requests": record["exclude"]["requests"], "spans": len(spans)}}))
    if record["counted"] < a.tokens:
        raise SystemExit(f"counted {record['counted']} emitted tokens, under --tokens {a.tokens}: more prompts "
                         "(--corpus, --span) or a longer --max-tokens; no file written")
    out = pathlib.Path(a.out) / f"{record['sha16']}.json"
    out.write_bytes(data)
    print(f"wrote {out}: mtp.vocab={record['sha16']} (ship it with --ship)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holon_tools")
    sub = ap.add_subparsers(required=True)

    i = sub.add_parser("impact", help="the newest locks that pin a changed unit")
    i.add_argument("changes", nargs="+", help="unit names, paths, or a git range A..B")
    i.add_argument("--plans", default="plans")
    i.set_defaults(run=_impact)

    for name, run, text in (("propagate", _propagate, "carry a model's lock to the checked-out code"),
                            ("tune", _tune, "pin the fastest kernel provider per decode op, then propagate")):
        p = sub.add_parser(name, help=text)
        p.add_argument("model", help="checkpoint directory or hub id")
        p.add_argument("--plans", default="plans")
        p.add_argument("--class", dest="cls", help="start from this fingerprint class's newest lock")
        p.add_argument("--new-model", action="store_true", help="write the model's first lock")
        p.add_argument("--approve", action="store_true", help="write a lock that needs an approval")
        p.add_argument("--snapshot-runs", type=int, default=2, choices=(2, 3),
                       help="runs of the snapshot trace that must be identical (3 for race-prone features)")
        p.add_argument("--allow-approx", action="store_true",
                       help="write a lock that binds an `approx` plugin (a human gate, never a default lock)")
        p.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="prompt set of L2 and the snapshot trace")
        p.add_argument("--golden", type=pathlib.Path, help="fp32 reference recording (judge golden)")
        p.add_argument("--floor", type=pathlib.Path, nargs="+",
                       help="judge floor recording(s) for the activation dtype; several: one per kernel path")
        p.add_argument("--reference", type=pathlib.Path, nargs="+",
                       help="L2's reference form instead (D15a): bf16 GPU reference recording(s), one per prompt "
                            "set, each judged by the budgets beside it")
        p.add_argument("--from", dest="from_lock", type=pathlib.Path,
                       help="a lock whose engine settings and kernel pins are the config, with no re-bench (flags for "
                            "settings a plan records, and kernel pins, are refused beside it)")
        engine_flags(p)
        p.set_defaults(run=run)
        if name == "propagate":
            p.add_argument("--verify", action="store_true",
                           help="check the newest lock from this install: the same plan and a byte-identical snapshot "
                                "trace (exit 0), else exit 1; writes nothing")
            p.add_argument("--score-only", type=pathlib.Path, metavar="DIR",
                           help="with --from and --reference: run L2 on the lock's config and save the candidate "
                                "recordings to DIR; writes no lock")
            p.add_argument("--supersedes", metavar="MODEL_ID",
                           help="with --new-model: once its first lock is written, mark this older build superseded "
                                "by the new one (superseded_by in its source.toml)")
        if name == "tune":
            p.add_argument("--ops", nargs="+", default=list(tune.OPS))
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--tokens", type=int, default=64)
            p.add_argument("--cpu-split", action="store_true", help="decide F5b (an offloaded MoE's CPU share) first")
            p.add_argument("--clock", action="store_true",
                           help="fit a tier's state_tier.step_cost to this engine's timed steps first")
            p.add_argument("--spec-cost", action="store_true",
                           help="measure the draft policy's wide verify step against its narrow one first (its "
                                "spec.cost: std.spec.cost_k)")
            p.add_argument("--ssd-rates", metavar="DIR",
                           help="measure the SSD level's rates on the drive under DIR (taken into the lock when the "
                                "engine flags bind the level, state_tier.levels=ssd)")
            p.add_argument("--ssd-unit", type=int, help="the I/O unit of --ssd-rates, bytes (default: the engine's "
                           "largest page unit)")
            p.add_argument("--no-lock", action="store_true", help="measure and report only; write no lock")
            p.add_argument("--json", help="write the measured rates here")
            p.add_argument("--spec-k", nargs="*", default=[], metavar="none|K",
                           help="a fixed-k card's k to A/B against the lock's, as served (D3; default "
                                f"{' '.join(map(str, SPEC_K))}); none: no k stage")
            p.add_argument("--spec-k-t1", nargs="*", default=[], metavar="none|K",
                           help="a fixed-k card's k for requests at temperature 1 or above (spec.k's t1 table) to "
                                f"A/B against the lock's, its arms at temperature {T1_T:g} (default "
                                f"{' '.join(map(str, T1_K))}); none: no such stage")
            p.add_argument("--draft-vocab", metavar="none|SHA16",
                           help="the draft vocabulary A/B: default the shipped files counted on this model with its "
                                "tokenizer; none: no subset; a sha16: that file (any model's with this tokenizer)")
            p.add_argument("--prefill-ref", type=pathlib.Path, metavar="LOCK",
                           help="the draft A/B's prefill floor (a candidate's MTP prefill at least "
                                f"{ab.FLOOR} of this lock's, as served, on its own build: another build's from the "
                                "hub cache at its history's revision; default: the lock tuned from, as `base` runs)")
            p.add_argument("--prefill-ref-python", metavar="PYTHON",
                           help="the interpreter --prefill-ref's arm runs in (another tree's venv; its commit is "
                                "recorded)")
            p.add_argument("--draft-options", nargs="+", metavar="KEY=VALUE",
                           help=f"the draft A/B's outcome, given instead of measured ({', '.join(DRAFT_OPTIONS)}; "
                                "KEY= deletes the lock's)")
            p.add_argument("--draft-ab-only", action="store_true",
                           help="run the draft A/B and print what it adopts as --draft-options; nothing else")
            p.add_argument("--ab-rounds", type=int, default=ab.ROUNDS, help="the draft A/B's rounds")
            p.add_argument("--ab-gpu", type=int, help="the draft A/B's GPU, its physical index (bench/offload_ctx.py "
                                                       "--gpu; default: the tuned device's)")
            p.add_argument("--ab-corpus", default="qwen4",
                           help="the draft A/B's natural-text corpus (offload_ctx's), of the model's tokenizer")
            p.add_argument("--ab-out", help="the draft A/B's sessions and records (default: bench/.out/"
                                            "tune-ab-<GPU class>-<pid>)")

    r = sub.add_parser("same-recordings", help="whether two runs' recordings hold equal tensors, metadata aside "
                                                "(docs/dev/v1-draft-start.md bar 2)")
    r.add_argument("first", type=pathlib.Path, help="a recording, or a directory of them (e.g. --score-only's)")
    r.add_argument("second", type=pathlib.Path, help="the other, matched by file name")
    r.set_defaults(run=_same_recordings)

    f = sub.add_parser("profile", help="a routing profile for the offload store's warm start, beside the checkpoint")
    f.add_argument("model", help="checkpoint file or directory, or hub id")
    f.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="prompt set whose generations are counted")
    f.add_argument("--max-tokens", type=int, default=64, help="greedy tokens generated per prompt")
    f.add_argument("--name", help="the profile's file name, beside the checkpoint (default: <stem>.profile.json)")
    f.add_argument("--plans", default="plans", help="the lock histories: the engine settings start from the model's "
                                                     "lock for this card (or the nearest class's)")
    f.add_argument("--no-lock", action="store_true", help="the engine flags alone")
    f.add_argument("--ship", action="store_true", help="<model> is a profile file: import it into std's shipped "
                                                       "profiles, which `holon serve` seeds from without one beside "
                                                       "the checkpoint (docs/dev/v1-auto-config.md D4)")
    engine_flags(f, given_only=True)
    f.set_defaults(run=_profile)

    v = sub.add_parser("draft-vocab", help="a draft vocabulary for drafters.mtp, counted from the target's own greedy "
                                           "emissions (docs/dev/v1-draft-start.md D3)")
    v.add_argument("model", help="checkpoint file or directory, or hub id (with --ship: a counted file)")
    v.add_argument("--prompts", type=pathlib.Path, nargs="*", default=[vocab.PROMPTS / n for n in vocab.SETS],
                   help="prompt sets counted by their ids")
    v.add_argument("--corpus", type=pathlib.Path, nargs="*", default=[vocab.PROMPTS / n for n in vocab.CORPUS],
                   help="prompt sets whose text, tokenized by the model, is cut into --span-token prompts (none: no "
                        "corpus)")
    v.add_argument("--span", type=int, default=1024, help="tokens per corpus prompt")
    v.add_argument("--exclude", type=pathlib.Path, nargs="*", default=[], metavar="REQUESTS_JSON",
                   help="bench/offload_ctx.py's requests.json: its timed spans kept out of the count (its corpus "
                        "checked to be this one)")
    v.add_argument("--max-tokens", type=int, default=8192, help="greedy tokens generated per prompt")
    v.add_argument("--tokens", type=int, default=1_000_000, help="the fewest counted emissions to write a file")
    v.add_argument("--out", default=".", help="the directory the file is written to, as <sha16>.json")
    v.add_argument("--json", help="the record (coverage, missing mass, provenance) to this file")
    v.add_argument("--plans", default="plans", help="the lock histories: the engine settings start from the model's "
                                                     "lock for this card (or the nearest class's)")
    v.add_argument("--no-lock", action="store_true", help="the engine flags alone")
    v.add_argument("--ship", action="store_true", help="<model> is a counted file: import it into drafters.mtp's "
                                                       "vocab/ (then mtp.vocab = its sha16)")
    engine_flags(v, given_only=True)
    v.set_defaults(run=_draft_vocab)

    a = ap.parse_args(argv)
    if a.run in (_propagate, _tune):                  # the engine flags given, not their defaults (`--from`, D3's arms)
        given = argparse.ArgumentParser(add_help=False)
        engine_flags(given, given_only=True)
        a.given = engine_settings(given.parse_known_args(sys.argv[1:] if argv is None else argv)[0])
    if a.run in (_propagate, _tune, _profile, _draft_vocab) and not getattr(a, "ship", False):
        given = a.given.get("host_memory") if hasattr(a, "given") else getattr(a, "host_memory", None)
        cuda = getattr(a, "device", "cuda") != "cpu"         # (pinned host memory is a GPU's; a CPU run keeps 0)
        budget = host_budget({} if given is None else {"host_memory": given}) if cuda else None   # (not in `a.given`)
        a.host_memory = budget if budget is not None else given or 0
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
