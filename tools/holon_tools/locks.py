"""Writing the lock history (design §4.3, §4.4, §4.6); plans, reading and diffs are `holon.core.plans`.

Lock files are TOML written canonically by `dumps`: a `digest` of the rest, top-level keys, then `[deploy]`,
`[engine]`, `[snapshot]`, and `[units]` and `[sites]` with one sorted line per entry, so a changed unit or binding is
one changed line in review.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import re
import subprocess
import tomllib
from typing import Any

from holon.api import Lock, Plan, canonical_hash
from holon.core import plans
from holon.core.engine import Engine
from holon.core.plans import CORE_DIR, history, loads, numbered, read


def plan_of(engine: Engine, model_id: str | None = None) -> Plan:
    """`plans.plan_of` at the checked-out commit, under `model_id` (an existing history's id for the build)."""
    return plans.plan_of(engine, model_id, commit() or "unknown")


def commit(directory: pathlib.Path = CORE_DIR) -> str | None:
    """The commit checked out where `directory` is (default: the tree this process imports); None outside git."""
    return _git(directory, "rev-parse", "HEAD")


def uncovered(plan: Plan) -> tuple[str, ...]:
    """Sites whose kernel is not run-to-run deterministic: a change touching them never auto-advances (§7.10)."""
    return tuple(sorted(s for s, b in plan.sites.items() if "deterministic" not in b.config.get("props", ())))


def dumps(lock: Lock, judged: dict | None = None) -> str:
    """The lock's text; `judged` (how its plan was judged, D15a: the L2 form and the recordings that decided it) is a
    `[judged]` table after `[snapshot]`, which `plans.loads` does not read and the digest covers."""
    p = lock.plan
    if p.uv_lock.startswith("installed:"):   # the environment drifted from uv.lock: no lock records it (v1-pip D6)
        drift = ", ".join(plans.drifted(plans.TREE / "uv.lock"))
        raise ValueError(f"installed packages differ from uv.lock ({drift}): sync the environment (uv sync --frozen) "
                         "before writing a lock")
    doc: dict[str, Any] = {"plan_id": p.plan_id, "model_id": p.model_id, "fingerprint_class": p.fingerprint_class,
                           "sm": lock.sm, "vram_gib": lock.vram_gib, "recipe": p.recipe,
                           "deploy": {"commit": p.commit, "uv_lock": p.uv_lock},
                           "engine": dict(sorted(p.engine.items())),
                           "snapshot": {"trace": lock.snapshot, "uncovered": list(lock.uncovered)}}
    if lock.snapshot is None:
        del doc["snapshot"]["trace"]
    if judged:
        doc["judged"] = dict(sorted(judged.items()))
    if p.sources:
        doc["sources"] = dict(sorted(p.sources.items()))
    doc["units"] = {k: {f: v for f, v in dataclasses.asdict(u).items() if v is not None}
                    for k, u in sorted(p.units.items())}
    doc["sites"] = {k: {f: v for f, v in dataclasses.asdict(b).items() if v} | {"impl": b.impl}
                    for k, b in sorted(p.sites.items())}
    doc = {"digest": canonical_hash(doc)} | doc
    lines = ["# Written by the holon tools; never edit by hand (AGENTS.md)."]
    lines += [f"{_key(k)} = {_inline(v)}" for k, v in doc.items() if not isinstance(v, dict)]
    for table, body in ((k, v) for k, v in doc.items() if isinstance(v, dict)):
        lines += ["", f"[{table}]", *(f"{_key(k)} = {_inline(v)}" for k, v in body.items())]
    text = "\n".join(lines) + "\n"
    loads(text)      # the digest check: anything this writer would mangle fails here, not when the lock is read
    return text


def judged_of(path: str | pathlib.Path) -> dict | None:
    """A lock file's `[judged]` table (`dumps`), or None."""
    return tomllib.loads(pathlib.Path(path).read_text()).get("judged")


def append(plans: str | pathlib.Path, lock: Lock, judged: dict | None = None) -> pathlib.Path:
    """Write `lock` as the next entry of its history (`judged`: `dumps`')."""
    found = history(plans, lock.plan.model_id, lock.plan.fingerprint_class)
    path = pathlib.Path(plans, lock.plan.model_id, lock.plan.fingerprint_class,
                        f"{int(found[-1].stem) + 1 if found else 1}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:                 # exclusive: a concurrent writer fails instead of overwriting
        f.write(dumps(lock, judged))
    return path


SOURCE = "# Written by the holon tools; never edit by hand\n"


def hub_snapshot(checkpoint: str | pathlib.Path) -> tuple[str, pathlib.Path, str] | None:
    """`checkpoint`'s hub repository, its snapshot directory (`.../models--<org>--<repo>/snapshots/<commit>`, named by
    the commit) and its path below that ("" for the snapshot itself); None outside a hub cache."""
    parts = pathlib.Path(checkpoint).absolute().parts
    at = [i for i, p in enumerate(parts[:-2]) if p.startswith("models--") and parts[i + 1] == "snapshots"]
    if not at:
        return None
    return (parts[at[-1]].removeprefix("models--").replace("--", "/", 1), pathlib.Path(*parts[:at[-1] + 3]),
            "/".join(parts[at[-1] + 3:]))


def record_source(plans_dir: str | pathlib.Path, model_id: str, checkpoint: str | pathlib.Path, identity: str) -> str:
    """Record the hub revision a lock of `model_id` was measured on, for `holon serve` to fetch (`source.toml` beside
    its history, `plans.source`: `revision` and the commit's `date`, UTC), from the hub-cache path of the `checkpoint`
    (`.../models--<org>--<repo>/snapshots/<commit>/...`); what was done, as a line ("": not a hub checkpoint). Written
    once, never edited. Not written offline (no date: the next online tune or propagate records it), nor when the
    path's repository is not the model id's (a mirror) or its build (`identity`'s) is not the lock's."""
    if (hub := hub_snapshot(checkpoint)) is None:
        return ""
    repo, rev = hub[0], hub[1].name
    path, name = pathlib.Path(plans_dir, model_id, "source.toml"), model_id.rpartition("@")[0]
    if identity.rpartition("@")[2] != model_id.rpartition("@")[2]:
        return f"{path}: not written: the checkpoint at {repo}@{rev} is {identity}, not the lock's {model_id}"
    if "/".join(name.split("/")[:2]) != repo:
        return f"{path}: not written: {repo} is not {model_id}'s repository (a copy of it?)"
    if (old := plans.source(plans_dir, model_id).get("revision")) is not None:
        return f"{path}: kept ({old})" + ("" if old == rev else f"; this lock's revision is {rev}")
    if (date := _commit_date(repo, rev)) is None:
        return f"{path}: revision not recorded (offline); the next online tune or propagate records it"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{SOURCE}revision = "{rev}"\ndate = {date}\n')
    return f"{path}: wrote {rev} of {date}"


def supersede(plans_dir: str | pathlib.Path, old: str, new: str) -> str:
    """Mark the build `old` superseded by `new` (docs/dev/v1-draft-start.md D2): `superseded_by` in `old`'s
    `source.toml`, added to what it records; what was done, as a line. `old` must have lock histories; a mark naming
    another successor is refused."""
    if old == new or old not in plans.model_ids(plans_dir):
        raise ValueError(f"--supersedes {old}: no lock history of another build under {plans_dir}")
    path, found = pathlib.Path(plans_dir, old, "source.toml"), plans.source(plans_dir, old).get("superseded_by")
    if found is not None:
        if found != new:
            raise ValueError(f"{path}: superseded by {found} already, not {new}")
        return f"{path}: kept (superseded by {new})"
    text = path.read_text() if path.is_file() else SOURCE
    path.write_text(f'{text}superseded_by = "{new}"\n')
    return f"{path}: superseded by {new}"


def _commit_date(repo: str, rev: str) -> str | None:
    """The commit's date (UTC, TOML), or None: offline, or the hub unreachable."""
    try:
        from huggingface_hub import HfApi, constants

        if constants.HF_HUB_OFFLINE:
            return None
        date = HfApi().list_repo_commits(repo, revision=rev)[0].created_at
        return date.astimezone(datetime.UTC).replace(microsecond=0).isoformat()
    except Exception:  # noqa: BLE001 — no date: no sidecar until a run online
        return None


def heads(plans: str | pathlib.Path) -> list[Lock]:
    """The newest lock of every history under `plans`."""
    dirs = sorted({p.parent for p in pathlib.Path(plans).rglob("*.lock")})
    return [read(found[-1]) for d in dirs if (found := numbered(d))]


def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k, ensure_ascii=False)


def _inline(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(map(_inline, v)) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_inline(x)}" for k, x in sorted(v.items())) + " }" if v else "{}"
    raise TypeError(f"cannot write {type(v).__name__} into a lock")


def _git(cwd: pathlib.Path, *args: str) -> str | None:
    """Output of a git command in `cwd`; None outside a repository or without git."""
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None

