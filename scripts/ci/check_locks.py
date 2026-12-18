"""The committed lock histories (`plans/`; design §4.4, release design §7):

- every lock reads back: its `digest` and `plan_id` recomputed by `canonical_hash` match (the committed locks are its
  golden vectors), so neither a hand edit nor a change to the hashing goes unseen;
- one model id per checkpoint build (`holon serve` and the tools find a lock by its build alone), named so that
  `holon serve <name>` fetches it (`<org>/<repo>` or `<org>/<repo>/<stem>`: what `holon models` prints);
- locks never pin test-only plugins (the `testing.*` distribution). The tools plan and write locks for any engine —
  their own tests write CPU locks on the reference kernels into temporary directories — so this is enforced here;
- every plugin option a lock sets is declared by an installed plugin (manifest `[options]`), with a value in its
  `choices`, so `holon serve` serves a committed lock without a warning and never drops it; none sets `moe.ram=fit`
  (sized from the host at the start: a lock's placement is fixed, docs/dev/v1-glm-ram.md D5);
- `defaults.toml` (the settings `holon serve` starts from without a lock) sets EngineConfig fields only, selects
  installed plugins of the slots it names, and sets declared plugin options;
- a lock's `[judged]` table (how L2 judged it, docs/dev/v1-glm.md D15a) names files under `judge/goldens/` that exist
  with the sha256 it records, so a moved or re-recorded reference or golden does not leave the claim dangling;
- no lock carries a CPU tier (a class `<gpu>+<cpu tier>/…`, F5b's split) until the lead decides the policy for
  benchmark-only and tier locks: the lookup ranks a lock of the host's tier first, so a committed one would become the
  default of every host of that tier (docs/plan.md §10, "F5b locks").

A superseded build (its `source.toml` names `superseded_by`, written by `holon_tools propagate --new-model
--supersedes`; docs/dev/v1-draft-start.md D2) keeps its histories, which are only re-read with their digests: nothing
else of them is checked, and they are not propagated.

`--release` (before a release tag) also checks that every newest lock pins the unit sources of this tree, and that
every superseded build's successor has a lock history of each class it had, whose newest lock pins this tree.
`--plans <dir>` checks another tree of lock histories (default: the repository's `plans/`). Run in the project
environment: `--release` refuses an environment whose holon or holon_plugins is installed from another tree (another
worktree's), whose unit sources it would compare instead."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import importlib.util
import pathlib
import sys
import tomllib

from _common import ROOT, fail
from holon.core import cli, plans
from holon.core.engine import EngineConfig
from holon.core.plugins import discover


def check(root: pathlib.Path, release: bool, installed: dict | None = None, current: dict | None = None) -> list[str]:
    """What is wrong with the lock histories under `root` (a `plans/` directory); `current` (unit -> src installed
    now, `plans.current_srcs`) is read when `release` needs it and not given."""
    installed = discover() if installed is None else installed
    declared = cli.declared_options(installed)
    superseded = {m: s["superseded_by"] for m in plans.model_ids(root)
                  if "superseded_by" in (s := plans.source(root, m))}
    msgs = []
    for path in sorted(root.rglob("*.lock")):
        try:
            lock = plans.read(path)
        except ValueError as e:
            msgs.append(str(e).replace(str(root.parent) + "/", ""))
            continue
        name = path.relative_to(root.parent)
        if path.relative_to(root).parents[2].as_posix() in superseded:
            continue                                     # a superseded build's lock: read back, nothing else
        msgs += [f"{name}: pins {unit}" for unit in lock.plan.units if unit.startswith("testing.")]
        if "+" in path.parents[1].name or "+" in lock.plan.fingerprint_class:
            msgs.append(f"{name}: carries a CPU tier ({lock.plan.fingerprint_class}): no tier locks until their policy "
                        "is decided (docs/plan.md §10, F5b locks)")
        judged = tomllib.loads(path.read_text()).get("judged") or {}
        for named in [v for k in ("recording", "recordings", "floors", "budgets") for v in
                      ([judged[k]] if isinstance(judged.get(k), str) else judged.get(k, []))]:
            file, _, digest = named.rpartition("@")
            found = ROOT / "judge" / "goldens" / file
            if not found.is_file() or hashlib.sha256(found.read_bytes()).hexdigest() != digest:
                msgs.append(f"{name}: judged by {file}, which judge/goldens/ does not hold with sha256 {digest[:12]}…")
        options = lock.plan.engine.get("plugin_options", {})
        msgs += [f"{name}: no installed plugin declares the option {key}" for key in options if key not in declared]
        msgs += [f"{name}: {bad}" for bad in cli.outside_choices(options, declared)]
        if str(options.get("moe.ram", "")).strip() == "fit":
            msgs.append(f"{name}: sets moe.ram=fit, which varies with the host: a lock's placement is fixed (fit lives "
                        "in holon serve's spills only, docs/dev/v1-glm-ram.md D5)")
    defaults = cli.serve_defaults(root)
    msgs += [f"defaults.toml: {key} is no EngineConfig field" for key in defaults
             if key not in {f.name for f in dataclasses.fields(EngineConfig)}]
    msgs += [f"defaults.toml: no installed {slot} plugin {name}" for slot, name in defaults.get("slots", {}).items()
             if name not in installed or installed[name].manifest.slot != slot]
    msgs += [f"defaults.toml: no installed plugin declares the option {key}"
             for key in defaults.get("plugin_options", {}) if key not in declared]
    builds = collections.defaultdict(list)
    for model_id in plans.model_ids(root):
        builds[model_id.rpartition("@")[2]].append(model_id)
    msgs += [f"build {b}: lock histories under several model ids {ids}" for b, ids in builds.items() if len(ids) > 1]
    msgs += [f"{model_id}: not servable by name (<org>/<repo>[/<stem>])" for model_id in plans.model_ids(root)
             if model_id not in superseded and not cli.SERVABLE.fullmatch(model_id.rpartition("@")[0])]
    if not release:
        return msgs
    current = plans.current_srcs(installed) if current is None else current

    def outdated(newest: pathlib.Path) -> list[str]:
        return [f"{name} differs from this tree" + ("" if pin.src.startswith(f"{plans.SRC_SCHEME}:") else
                                                     " (an older src scheme)")
                for name, pin in plans.read(newest).plan.units.items() if current.get(name) != pin.src]
    for directory in sorted({p.parent for p in root.rglob("*.lock")}):
        model_id, cls = (directory.relative_to(root).parents[1].as_posix(),
                         directory.relative_to(directory.parents[1]).as_posix())
        if not (found := plans.numbered(directory)):
            continue
        if model_id not in superseded:
            msgs += [f"{found[-1].relative_to(root.parent)}: {m}" for m in outdated(found[-1])]
            continue
        successor = plans.numbered(root / superseded[model_id] / cls)
        if not successor:
            msgs.append(f"{model_id} is superseded by {superseded[model_id]}, which has no {cls} lock")
        elif bad := outdated(successor[-1]):
            msgs.append(f"{model_id} is superseded by {superseded[model_id]}, whose newest {cls} lock is outdated: "
                        + "; ".join(bad))
    return msgs


if __name__ == "__main__":
    release = "--release" in sys.argv
    if release and not all(pathlib.Path(importlib.util.find_spec(m).origin).is_relative_to(ROOT)
                           for m in ("holon", "holon_plugins")):
        sys.exit("check_locks --release: holon or holon_plugins is installed from another tree; run it in this tree's "
                 "environment, or it compares the locks with that tree's sources")
    fail(check(pathlib.Path(sys.argv[sys.argv.index("--plans") + 1]) if "--plans" in sys.argv else ROOT / "plans",
               release),
         "locks read back, one servable model id per build, no test-only plugins, declared options, no fit, no CPU "
         "tier, defaults.toml valid, superseded builds read back"
         + (", newest locks pin this tree, superseded builds' successors current" if release else ""))
