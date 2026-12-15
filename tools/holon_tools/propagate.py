"""`propagate`: carry a model's lock to the code checked out now, by one of the outcomes of design §4.6.

    unchanged  the closure is what the lock pins (only the commit differs): nothing to write
    advance    only code pins changed (`commit`, `uv_lock`, `unit:*`), the snapshot trace is byte-identical to the
               lock's and no uncovered site changed: appended without a human, and without L2
    approve    the trace moved, an uncovered site changed, or a first lock: judge L2 vs the recorded golden passes;
               the new lock (and its snapshot) needs one approval. A byte-identical trace with more than code changed
               (engine settings, site bindings, sources, the recipe, another class's lock) skips L2 but still needs
               the approval: an identical trace says nothing about, e.g., a pool's margin at a new length
    fail       L2 fails, or the new snapshot trace is not run-identical although every kernel claims determinism

The trace runs `runs` times (2; 3 for race-prone features) and every run must be identical. Design §4.6 also asks for
changed-line coverage before an advance; it is not recorded, and the owner accepted the byte-identical trace alone
(2026-10-21: in practice it caught what L2 caught). L2 scores against goldens recorded before; propagation never
records one.

A plan with uncovered sites (kernels that are not run-to-run deterministic) may have no run-identical snapshot; its
lock then records none, and every change to it goes through L2 and approval (design §7.10).

A plan that binds an `approx` plugin (its manifest's `numerics`, e.g. A1's route tail skip, docs/dev/v1-offload.md §6)
is
a human gate, never a default lock: `write` refuses it unless the caller passes `allow_approx` (the CLI's
`--allow-approx`), whatever the verdict.

The commit is recorded in the lock but does not make a plan "changed": a lock committed in commit C can never name
C, so counting it would make every re-run (CI's isolation-check) write another lock. The core is pinned as a unit
instead, so core changes are seen. Not yet checked for approval: "no L2 metric regresses beyond δ vs the current
lock", which needs the lock's L2 metrics recorded.
"""
from __future__ import annotations

import dataclasses
import gc
import pathlib
from typing import Any, Protocol

import torch
from holon.api import Binding, Fingerprint, Lock, Plan, UnitPin, canonical_hash
from holon.core import plans, platform
from holon.core.engine import Engine, EngineConfig
from holon.core.plugins import Installed, discover
from holon_judge import reference, snapshot
from holon_judge.compare import compare
from holon_judge.engine import score
from holon_judge.golden import model_meta
from holon_judge.recording import PromptSet, Recording
from holon_judge.snapshot import Request, Snapshot

from . import locks

PROMPTS = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts"
GOLDENS = PROMPTS.parent / "goldens"
HEADROOM = 0.5           # GiB free at a snapshot trace's peak below which its pools are checked (D11 F2)


@dataclasses.dataclass(frozen=True)
class Outcome:
    verdict: str                       # unchanged | advance | approve | fail
    changes: dict[str, tuple[Any, Any]]  # plans.diff(current lock's plan, new plan)
    evidence: list[str]
    lock: Lock | None = None           # what to append (advance; approve once approved)
    snapshot: Snapshot | None = None   # the new lock's snapshot trace (None: not run-identical)
    judged: dict | None = None         # the L2 that judged it (`Checks.judged`); None: L2 did not run (inherited)


class Checks(Protocol):
    def plan(self) -> Plan:
        """The plan the code checked out now builds under the lock's pins."""

    def snapshot(self) -> Snapshot:
        """One run of the snapshot trace on a fresh engine."""

    def l2(self) -> tuple[bool, str]:
        """The judge's bounded check against the reference: (passed, report)."""

    def judged(self) -> dict | None:
        """How `l2` judges, for the lock's `[judged]` table (D15a)."""


CODE = {"commit", "uv_lock"}       # with the `unit:*` pins, the plan keys a byte-identical trace may advance


def trace_hash(snap: Snapshot) -> str:
    return canonical_hash({"streams": snap.streams, "steps": snap.steps})


def decide(current: Lock | None, checks: Checks, fp: Fingerprint, previous: Snapshot | None = None,
           runs: int = 2) -> Outcome:
    """The outcome for a model whose newest lock is `current` (None: a new model; its first lock always needs an
    approval), the snapshot trace run `runs` times on a card of `fp` (its SM and VRAM go into the lock). `previous`
    is `current`'s stored snapshot, used only to locate a divergence."""
    plan = checks.plan()
    changes = plans.diff(current.plan, plan) if current else {}
    if current is not None and changes.keys() <= {"commit"}:
        return Outcome("unchanged", changes, [f"closure unchanged since commit {current.plan.commit}"])
    first, *again = (checks.snapshot() for _ in range(runs))
    racy = locks.uncovered(plan)
    if (unstable := next(filter(None, (snapshot.diff(first, s) for s in again)), None)) and not racy:
        return Outcome("fail", changes, [f"snapshot trace is not run-identical: {unstable}"])
    lock = Lock(plan, None if unstable else trace_hash(first), racy, fp.sm, fp.vram_gib)
    covered = (f"trace covered step widths {_widths(first.meta)}, prefix tokens saved "
               f"{first.meta.get('tokens_saved', '-')}")
    if unstable:
        evidence = [f"snapshot trace is not run-identical ({unstable}), with uncovered sites {list(racy)}"]
    elif current is None:
        evidence = ["new model: first lock"]
    elif lock.snapshot != current.snapshot:
        evidence = [f"snapshot trace differs from the lock's: {_divergence(previous, first)}"]
    elif touched := _touched(current, plan, changes):
        evidence = [f"snapshot trace identical, but uncovered sites changed: {touched}"]
    elif settings := sorted(k for k in changes if k not in CODE and not k.startswith("unit:")):
        return Outcome("approve", changes, [f"snapshot trace byte-identical, but not only code changed: {settings} "
                                            "(an approval; no L2)", covered], lock, first)
    else:
        return Outcome("advance", changes, ["snapshot trace byte-identical", covered], lock, first)
    passed, report = checks.l2()
    return Outcome("approve" if passed else "fail", changes, [*evidence, covered, report], lock if passed else None,
                   None if unstable else first, checks.judged() if passed else None)


def verify(current: Lock, checks: Checks, runs: int = 2) -> tuple[bool, list[str]]:
    """`current` checked from another install of its code (a pip install: docs/dev/v1-pip.md D12.5), writing
    nothing: the plan built here must equal the lock's but for `commit`, and the snapshot trace, run `runs` times, must
    be run-identical and byte-identical to the lock's."""
    changes = {k: v for k, v in plans.diff(current.plan, checks.plan()).items() if k != "commit"}
    first, *again = (checks.snapshot() for _ in range(runs))
    unstable = next(filter(None, (snapshot.diff(first, s) for s in again)), None)
    same = current.snapshot is not None and trace_hash(first) == current.snapshot
    lines = [f"  {key}: {_short(old)} -> {_short(new)}" for key, (old, new) in changes.items()]
    lines += [f"  snapshot trace is not run-identical: {unstable}"] if unstable else []
    lines += ["  snapshot trace byte-identical to the lock's" if same else
              f"  snapshot trace differs from the lock's ({current.snapshot or 'none recorded'})"]
    ok = same and not changes and not unstable
    return ok, [f"verify: {'identical' if ok else 'DIFFERS'}", *lines]


def _divergence(previous: Snapshot | None, new: Snapshot) -> str:
    if previous is None:
        return "trace hash differs"
    if previous.meta.get("trace") != new.meta.get("trace"):
        return "the trace's requests changed (prompt set or trace definition)"
    return snapshot.diff(previous, new) or "trace hash differs"


def _touched(current: Lock, plan: Plan, changes: dict[str, tuple[Any, Any]]) -> list[str]:
    """Uncovered sites, of the old plan or the new, whose binding or kernel code changed: identical outputs prove
    nothing about a kernel that is not run-to-run deterministic."""
    def changed(site: str) -> bool:
        return f"site:{site}" in changes or any(f"unit:{p.sites[site].impl}" in changes
                                                for p in (current.plan, plan) if site in p.sites)
    return sorted(filter(changed, set(current.uncovered) | set(locks.uncovered(plan))))


def _widths(meta: dict) -> str:
    """Step widths as ranges, e.g. "1-49, 51-57"."""
    runs: list[list[int]] = []
    for w in meta.get("step_widths", []):
        if runs and w == runs[-1][-1] + 1:
            runs[-1].append(w)
        else:
            runs.append([w])
    return ", ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs) or "-"


@dataclasses.dataclass
class L2Inputs:
    """L2's golden form (an fp32 golden and floors, one per kernel path the deployment takes: judge `compare`), or its
    reference form (D15a: bf16 GPU references, each judged by its committed budgets on its own prompt set)."""
    prompts: PromptSet
    golden: pathlib.Path | None = None
    floors: tuple[pathlib.Path, ...] = ()
    references: tuple[pathlib.Path, ...] = ()

    def judged(self) -> dict:
        """The lock's `[judged]` table: the form and every file that decided the verdict, `<name>@<sha256>` with the
        name relative to `judge/goldens/` where it lies there."""
        if self.references:
            return {"form": "reference", "recordings": [_named(r) for r in self.references],
                    "budgets": [_named(reference.budgets_path(r)) for r in self.references]}
        return {"form": "golden", "recording": _named(self.golden), "floors": [_named(f) for f in self.floors]}



def _named(path: pathlib.Path) -> str:
    path = pathlib.Path(path).resolve()
    name = path.relative_to(GOLDENS).as_posix() if path.is_relative_to(GOLDENS) else path.name
    return f"{name}@{reference.sha256(path)}"


class EngineChecks:
    """The real checks, on engines built in this process from `config` (model, device, dtype, kernel pins).

    Every snapshot engine gets the same state pools — they set admission and preemption, so the schedule the trace
    records: `pool_bytes` (the lock's stored snapshot records the bytes its pools took) or else the bytes the first
    engine's measured pools took. Engines built one after another measure different free memory (a predecessor's
    cached blocks, the process's own growth, another session's load); an explicit `config.state_memory` wins.

    On a GPU each snapshot records `headroom_gib` (unhashed meta): the memory free beside its pools less the trace's
    peak. Under HEADROOM it is logged, and stored pools (`pool_bytes` given) are refused where they are above what an
    engine sizing its own takes (docs/dev/v1-arena-tables.md D11)."""

    def __init__(self, config: EngineConfig, trace: list[Request], l2: L2Inputs | None,
                 pool_bytes: int | None = None, model_id: str | None = None,
                 recordings: pathlib.Path | None = None) -> None:
        self.config, self.trace, self.inputs, self.pool_bytes = config, trace, l2, pool_bytes
        self.stored = pool_bytes is not None   # carried from a lock's snapshot, not measured here
        self.model_id = model_id           # the build's existing history, if it has one (else the checkpoint identity)
        self.recordings = recordings       # where L2's reference form saves each candidate recording (`--score-only`)
        self._built: Engine | None = None
        self._last: Engine | None = None   # the newest engine: closed before the next is built

    def plan(self) -> Plan:
        self._built = self._pinned()
        return locks.plan_of(self._built, self.model_id)

    def snapshot(self) -> Snapshot:
        engine, self._built = self._built, None       # the plan's engine runs the first trace: one build fewer
        engine = engine or self._pinned()
        meta, device = {"trace": canonical_hash(self.trace), "pool_bytes": self.pool_bytes}, engine.ledger.device
        if device.type != "cuda":
            snap = snapshot.record(engine, self.trace, meta)
        else:
            free, runs = platform.free_memory(device), []
            peak = platform.peak_memory(device, lambda: runs.append(snapshot.record(engine, self.trace, meta)))
            snap = dataclasses.replace(runs[0], meta=runs[0].meta | {"headroom_gib": round((free - peak) / 2**30, 3)})
        _no_overflow(engine)
        engine = None                                    # (freed for the check below, which builds another)
        if (headroom := snap.meta.get("headroom_gib", HEADROOM)) < HEADROOM:
            self._check_pools(headroom)
        return snap

    def _check_pools(self, headroom: float) -> None:
        """Pools leaving `headroom` GiB at the trace's peak, under HEADROOM: logged; stored ones (not a given
        `state_memory`, nor a lending deployment's own) refused where an engine sizing its own takes less."""
        line = f"snapshot: {headroom:.3f} GiB free at the trace's peak (under {HEADROOM}); pools {self.pool_bytes}"
        if not self.stored or self.config.state_memory or _lends(self.config):
            print(f"{line}: this engine's own sizing or given; recorded")
            return
        own = self._fresh(dataclasses.replace(self.config, state_memory=None)).ledger.device_bytes()
        print(f"{line}, stored; an engine sizing its own takes {own}")
        if self.pool_bytes > own:
            raise RuntimeError(f"the stored pools ({self.pool_bytes} bytes) are above the {own} this engine sizes for "
                               f"itself and leave {headroom:.3f} GiB at the trace's peak: re-measure them (from a lock "
                               "of this drafting, or --state-memory); no lock is written")

    def _pinned(self) -> Engine:
        """An engine on the pinned pools — unless the deployment lends its steps their activations (`moe.lend_peak`
        on or require): an explicit budget skips the startup profile the loan is measured from (and the
        `activation_loan@1` site a real start selects, so the lock would lack it), so such an engine measures its own
        pools (closed predecessors leave it the same free memory)."""
        engine = self._fresh(dataclasses.replace(self.config, state_memory=self.config.state_memory or
                                                 (None if _lends(self.config) else self.pool_bytes)))
        if self.pool_bytes is None:
            self.pool_bytes = engine.ledger.device_bytes()
        return engine

    def judged(self) -> dict | None:
        return None if self.inputs is None else self.inputs.judged()

    def l2(self) -> tuple[bool, str]:
        if self.inputs is None:
            return False, "L2: no golden and floor, or reference, given (pass the model's recorded ones)"
        if self.inputs.references:
            return self._l2_reference()
        golden, prompts = Recording.load(self.inputs.golden), self.inputs.prompts
        need = max(len(p.ids) for p in prompts.prompts) + 1
        engine = self._fresh(dataclasses.replace(self.config, max_model_len=max(self.config.max_model_len, need)))
        meta = model_meta(pathlib.Path(self.config.model)) | {"dtype": str(self.config.dtype).removeprefix("torch.")}
        floors = [Recording.load(f) for f in self.inputs.floors]
        result = compare(golden, score(engine, prompts, golden.k, meta), floors)
        _no_overflow(engine)
        return bool(result.passed), result.table()

    def _l2_reference(self) -> tuple[bool, str]:
        """Each reference's prompt set scored on a fresh engine and judged by its budgets (D15a): every set must
        pass, each reported apart (a long-context error is not diluted by the short set)."""
        passed, reports = True, []
        for path in self.inputs.references:
            ref = Recording.load(path)
            if failed := reference.oracle_failures(ref.meta):
                return False, f"L2: {path.name}: {'; '.join(failed)}"
            prompts = PromptSet.load(PROMPTS / ref.meta["prompts"])
            need = max(len(p.ids) for p in prompts.prompts) + 1
            engine = self._fresh(dataclasses.replace(self.config, max_model_len=max(self.config.max_model_len, need)))
            meta = model_meta(pathlib.Path(self.config.model)) | {
                "dtype": str(self.config.dtype).removeprefix("torch."), "gpu_class": engine.ctx.fingerprint.gpu}
            budgets = reference.Budgets.load(reference.budgets_path(path))
            candidate = score(engine, prompts, ref.k, meta)
            if self.recordings is not None:
                self.recordings.mkdir(parents=True, exist_ok=True)
                candidate.save(self.recordings / path.name)
            result = reference.judge(ref, candidate, budgets, reference.sha256(path))
            _no_overflow(engine)
            passed &= result.passed
            reports.append(result.table())
            del engine                                   # freed by the next set's `_fresh` (its docstring)
        return passed, "\n".join(reports)

    def _fresh(self, config: EngineConfig) -> Engine:
        """A new engine, the previous one closed first: its pinned host pools go now, not when the collector reaches
        it (a store's helper threads keep it alive; two of a deployment's host pools need not fit at once). Callers
        drop their own reference first: a closed engine's other device tensors (weights, tables) go only when the
        collector frees it, and the next engine measures its budget on what is left."""
        self._built = None
        if self._last is not None:
            getattr(self._last, "close", lambda: None)()
        self._last = None
        gc.collect()         # free the previous engine (cached blocks too) before the next one takes memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._last = Engine(config)
        return self._last


def _lends(config: EngineConfig) -> bool:
    """Whether the deployment lends its steps their activations (`moe.lend_peak`): its engines measure their pools."""
    return config.plugin_options.get("moe.lend_peak") in ("on", "require")


def _no_overflow(engine: Engine) -> None:
    """A deployment whose check steps overflowed an activation loan into the device's own memory (a store's
    `loan_overflows`, docs/dev/v1-glm.md D8w) is refused: the reserve does not hold those bytes."""
    for name, o in getattr(getattr(engine, "ctx", None), "shared_objects", {}).items():
        if getattr(o, "loan_overflows", 0):
            raise RuntimeError(f"{name}: {o.loan_overflows} check steps overflowed their activation loan, by up to "
                               f"{o.loan_overflow_most / 2**20:.0f} MiB: raise moe.loan_fixed_mib; no lock is written")


def snapshot_path(plans_dir: str | pathlib.Path, plan: Plan, digest: str) -> pathlib.Path:
    """Where a lock's snapshot is stored: next to its history, by content."""
    return pathlib.Path(plans_dir, plan.model_id, plan.fingerprint_class, "snapshots",
                        digest.removeprefix("sha256:") + ".json")


def approx(plan: Plan, installed: dict[str, Installed] | None = None) -> list[str]:
    """The plan's plugins whose manifests declare `numerics = "approx"`."""
    installed = discover() if installed is None else installed
    return sorted(n for n in plan.units if n in installed and installed[n].manifest.numerics == "approx")


def write(plans_dir: str | pathlib.Path, outcome: Outcome, allow_approx: bool = False,
          inherited: dict | None = None) -> pathlib.Path:
    """Append the outcome's lock and store its snapshot, if it has one; a lock binding an `approx` plugin only with
    `allow_approx`. Its `[judged]` table is the outcome's L2, else `inherited`: the predecessor's, byte for byte (a
    lock with none passes none on)."""
    lock, snap = outcome.lock, outcome.snapshot
    if lock is None:
        raise ValueError(f"nothing to write for outcome {outcome.verdict!r}")
    if (found := approx(lock.plan)) and not allow_approx:
        raise ValueError(f"the plan binds approx plugins {found}: a human gate, never a default lock "
                         "(docs/dev/v1-offload.md §6); write it only with --allow-approx")
    if snap is not None and lock.snapshot is not None:
        path = snapshot_path(plans_dir, lock.plan, lock.snapshot)
        if not path.exists():
            dataclasses.replace(snap, meta=snap.meta | {"plan_id": lock.plan.plan_id}).save(path)
    return locks.append(plans_dir, lock, outcome.judged if outcome.judged is not None else inherited)


def report(outcome: Outcome) -> str:
    lines = [f"verdict: {outcome.verdict}"]
    lines += [f"  {key}: {_short(old)} -> {_short(new)}" for key, (old, new) in outcome.changes.items()]
    return "\n".join(lines + [f"  {e}" for e in outcome.evidence])


def _short(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, UnitPin):
        return f"{v.version} {v.src[:16]}"
    if isinstance(v, Binding):
        return f"{v.impl} {canonical_hash(v)[7:19]}"       # the hash tells a config change from no change
    return str(v)
