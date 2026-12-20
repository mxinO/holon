"""The `holon` command. `holon serve`: the engine in its own process, kept serving by the supervisor, behind a
frontend plugin (design §7.7, §7.8). `holon models`: the models locked for the visible GPU and how `holon serve` starts
each. `holon prebuild`: build the installed plugins' native code for the visible GPUs ahead of time (release design
D1).

`holon serve <model>` takes a local path or a reference a weight-source plugin resolves (e.g. a hub id; release design
§14.3): an existing path first; then a repository reference becomes the one model under it with a verified lock for
this GPU; then the weight sources' claims, the one claim logged, refused before fetching when larger than the GPU and
the host RAM available.

`holon serve` starts from the checkpoint's lock (release design D2): the newest lock of its build for this GPU class
(or borrowed from the nearest, unverified), its settings under the flags given — flags win; dict flags merge per key
and `key=` deletes one of the lock's — and its kernel pins as preferences; a lock pinning other code than is installed
is served unverified, starting once. `--no-lock` serves without the model's lock: defaults and flags (a checkpoint
larger than the GPU as its model plugin answers, `Lockless`)."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import fcntl
import functools
import inspect
import os
import pathlib
import re
import signal
import subprocess
import sys
import textwrap
import time
import tomllib
import typing
from collections.abc import Callable, Iterator, Mapping

import torch

from holon.api import SLOTS, Cardinality, Fingerprint, Option

from . import plans, platform
from .assembly import claim_ref, open_source, resolve_model
from .engine import EngineConfig
from .ipc import StartFailed, engine_process
from .plugins import Installed, PluginError, PluginSet, discover
from .supervisor import Supervisor, _say

AUTO_CONTEXT = 32768      # `--max-model-len auto`: the model's trained context, at most this
SERVE_MAX_SEQS = 8        # `holon serve` without a lock (EngineConfig's 64 leaves a large hybrid no KV on 24 GB)
SERVE_DEFAULTS = {"max_seqs": f"`holon serve` without a lock: {SERVE_MAX_SEQS}",
                  "max_model_len": f"`holon serve`: auto = min(the model's trained context, {AUTO_CONTEXT})"}
SERVABLE = re.compile(r"[^/@\s]+/[^/@\s]+(/[^/@\s]+)?")    # a locked model's name `holon serve` accepts as it is
CACHE = pathlib.Path.home() / ".cache" / "holon"            # files derived on this machine (sources/: a lock's files)


def engine_flags(parser: argparse.ArgumentParser | argparse._ArgumentGroup, given_only: bool = False) -> None:
    """One flag per EngineConfig field, with the field's help line (bool fields as --x / --no-x; dtype by name; dict
    fields as key=value lists, e.g. `--plugin-options key=value other.key=value`). `given_only`: flags not given stay
    out of the parsed arguments (they fall to a lock's settings), and `--max-model-len` also takes `auto`."""
    hints = typing.get_type_hints(EngineConfig)
    for f in dataclasses.fields(EngineConfig):
        if f.name in ("model", "clamp_context") or (f.name == "kernel_preferences" and not given_only):
            continue                                  # `holon serve` clamps; preferences come from locks
        if not f.metadata.get("help"):
            raise TypeError(f"EngineConfig.{f.name} has no help line (`engine._setting`)")
        flag, kind = "--" + f.name.replace("_", "-"), hints[f.name]
        dict_kind = typing.get_origin(kind) is dict
        notes = [f"default: {str(f.default).removeprefix('torch.')}" if f.default is not None and not dict_kind else "",
                 "KEY= deletes the lock's" if given_only and dict_kind else "",
                 SERVE_DEFAULTS.get(f.name, "") if given_only else ""]
        notes = "; ".join(n for n in notes if n)
        add = functools.partial(parser.add_argument, flag, help=f.metadata["help"].replace("%", "%%")
                                + (f" ({notes})" if notes else ""),
                                default=argparse.SUPPRESS if given_only else [] if dict_kind else f.default)
        if kind is bool:
            add(action=argparse.BooleanOptionalAction)
        elif kind is torch.dtype:
            add(type=lambda s: getattr(torch, s))
        elif f.name == "max_model_len" and given_only:
            add(type=lambda s: s if s == "auto" else int(s))
        elif kind in (int, float, str, int | None, str | None):
            add(type={int | None: int, str | None: str}.get(kind, kind))
        elif dict_kind:
            add(nargs="*", metavar="KEY=VALUE")


def engine_settings(args: argparse.Namespace) -> dict[str, object]:
    """The EngineConfig fields among the parsed flags (dict fields' key=value lists as dicts)."""
    fields = {f.name for f in dataclasses.fields(EngineConfig)} - {"model"}
    values = {k: v for k, v in vars(args).items() if k in fields}
    for k, v in values.items():
        if isinstance(v, list):                       # a dict field's key=value list
            if any("=" not in item for item in v):
                raise SystemExit(f"--{k.replace('_', '-')}: expected KEY=VALUE items, got {v}")
            values[k] = dict(item.split("=", 1) for item in v)
    return values


def engine_config(model: str, args: argparse.Namespace) -> EngineConfig:
    """The EngineConfig of `model` from the flags `engine_flags` added."""
    return EngineConfig(model=model, **engine_settings(args))


def layered(base: dict[str, object], flags: dict[str, object]) -> dict[str, object]:
    """`flags` over `base` (a lock's settings): dict settings merge per key, and `key=` (empty) deletes a key."""
    out = dict(base)
    for k, v in flags.items():
        out[k] = {key: x for key, x in ((out.get(k) or {}) | v).items() if x != ""} if isinstance(v, dict) else v
    return out


def serve_defaults(directory: pathlib.Path) -> dict[str, object]:
    """The engine settings `holon serve` starts from without a current lock: `<plans>/defaults.toml` (written by hand,
    unlike the locks: the plugins every lock selects, so serving between propagations keeps them), else none."""
    path = directory / "defaults.toml"
    return tomllib.loads(path.read_text()) if path.is_file() else {}


class Entry(typing.NamedTuple):
    """An entry of the supervisor's history (`serve_history`)."""
    config: EngineConfig
    lock: str | None
    spilled: str | None             # a memory-only entry's note: rolled back to only after a memory failure
    once: bool                      # rolled back from after one failed start


def serve_history(model: str, flags: dict[str, object], found: tuple | None, auto: int,
                  defaults: Mapping[str, object] | None = None, *, lock_extra: Mapping[str, object] | None = None,
                  spill: tuple[Mapping[str, str], list[str]] | None = None, keep_defaults: bool = True,
                  answer: Mapping[str, str] | None = None,
                  answer_spill: tuple[Mapping[str, str], list[str]] | None = None, stale: bool = False
                  ) -> list[Entry]:
    """The supervisor's history (`Entry`), oldest first: defaults (`serve_defaults`) + flags unless not
    `keep_defaults` — or, with the model plugin's `answer` (its `lockless` options), defaults + those + flags in its
    place, starting once —, then the lock (`plans.find`'s result) + `lock_extra` + flags, starting once if `stale` (it
    pins other code). Each of the two is preceded by the same with its spill's options (`answer_spill`, `spill`: the
    options and their notes) and no state tier if any (the supervisor's memory-only entry: the host RAM goes to the
    model's pools; starting once only below a stale lock) — for a drafting config, preceded by that without
    speculation (memory-only too: a spill's start refused for memory may serve without the drafter's head). The
    requested `max_model_len` is a flag's, else the lock's, else `auto`; every config clamps it to what fits and
    derives its GPU memory's slack unless `--memory-fraction` is given. The defaults serve at most SERVE_MAX_SEQS
    sequences unless `--max-seqs` says otherwise."""
    def config(base: dict[str, object]) -> EngineConfig:
        settings = {"clamp_context": True, "memory_fraction": 0.0} | layered(base, flags)
        if settings.get("max_model_len", "auto") == "auto":
            settings["max_model_len"] = auto
        return EngineConfig(model=model, **settings)

    def entries(base: dict[str, object], lock: str | None, spill: tuple | None, once: bool, spill_once: bool
                ) -> list[Entry]:
        spilled = []
        if spill and spill[0]:
            c = config(layered(base, {"plugin_options": dict(spill[0]), "slots": {"tier": ""}}))
            first = [dataclasses.replace(c, max_draft_tokens=0)] if c.max_draft_tokens else []    # (m8)
            spilled = [Entry(x, lock, "(spilled: " + "; ".join(spill[1]) + ")", spill_once) for x in first + [c]]
        return spilled + [Entry(config(base), lock, None, once)]

    if "max_seqs" not in flags and (keep_defaults or answer is not None or found is None):
        _say(f"{'the fallback' if found else 'defaults'} without a lock: max_seqs {SERVE_MAX_SEQS} (--max-seqs)")
    base = {"max_seqs": SERVE_MAX_SEQS} | dict(defaults or {})
    if answer is not None:
        history = entries(layered(base, {"plugin_options": dict(answer)}), None, answer_spill, True, False)
    else:
        history = [Entry(config(base), None, None, False)] if keep_defaults else []
    if found is not None:
        lock = layered(plans.lock_overrides(found[0]), dict(lock_extra or {}))
        history += entries(lock, str(found[2]), spill, stale, stale)
    return history


def host_budget(flags: Mapping[str, object]) -> int | None:
    """`holon serve`'s host memory (docs/dev/v1-auto-config.md D1): the RAM available less the headroom, read once
    and logged; None under `--host-memory`, warned about where it cuts into the headroom."""
    available, total, why = platform.host_ram()
    headroom, given = platform.host_headroom(total), flags.get("host_memory")
    budget = max(0, available - headroom)
    _say(f"host memory: {'--host-memory ' if given is not None else ''}budget {(given or budget) / 2**30:.1f} GiB; "
         f"{available / 2**30:.1f} GiB available ({why}), {headroom / 2**30:.1f} kept free (max 6 GiB, 5% of "
         f"{total / 2**30:.1f})" + (": pinning past that may swap" if (given or 0) > budget else ""))
    return None if given is not None else budget


@contextlib.contextmanager
def pin_lock(wait: int = 900) -> Iterator[None]:
    """One `holon serve` of this user at a time reads the RAM and pins host memory, so a second start's reading sees
    the first one's pins (docs/dev/v1-auto-config.md D1). Never fails a start: a cache it cannot write, or a lock held
    past `wait` seconds, is warned about."""
    fd = None
    with contextlib.suppress(OSError):
        CACHE.mkdir(parents=True, exist_ok=True)
        fd = os.open(CACHE / "pin.lock", os.O_RDWR | os.O_CREAT, 0o600)     # a concurrent create opens the same file
    for waited in range(wait if fd is not None else 0):
        with contextlib.suppress(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        if not waited:
            _say("waiting for another `holon serve` to pin its host memory")
        time.sleep(1)
    else:
        _say("WARNING: no host-memory lock (no cache, or held 900 s): a concurrent start may pin past the headroom")
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


@contextlib.contextmanager
def admit_restart(config: EngineConfig, ready: Mapping[str, object] | None, derived: bool) -> Iterator[EngineConfig]:
    """A restart of a history entry, under the pin lock: refused (kind "memory") when the host memory the entry pinned
    at its last start no longer fits above half the headroom; an entry never started has its derived cap lowered to
    what is free above that."""
    with pin_lock():
        available, total, _ = platform.host_ram()
        room = available - platform.host_headroom(total) // 2
        if derived and ready and int(ready.get("host_bytes", 0)) > room:
            raise StartFailed("memory", f"host memory: a restart needs {int(ready['host_bytes']) / 2**30:.1f} GiB, "
                              f"{room / 2**30:.1f} GiB free above half the headroom")
        yield config if ready or not derived else dataclasses.replace(config, host_memory=max(0, min(
            config.host_memory, room)))


def checkpoint_bytes(path: str) -> int:
    """A checkpoint's bytes: a directory's files, a split file's shards (`-0000N-of-`), or the file."""
    p = pathlib.Path(path)
    files = [*p.iterdir()] if p.is_dir() else p.parent.glob(re.sub(r"-\d{5}-of-", "-*-of-", p.name))
    return sum(f.stat().st_size for f in files if f.is_file())


def fit_lock(found: tuple | None, flags: Mapping[str, object], owners: list, checkpoint: str,
             plugins: PluginSet | None = None, rev: str = ""
             ) -> tuple[dict[str, object], dict[str, str], list[str], list[str]]:
    """What fits the lock to this machine (docs/dev/v1-auto-config.md D1, D5), asking `owners` (the model plugin, the
    plugins declaring the lock's options and sources): settings giving the lock's `[sources]` no flag gives
    (`source_file`, through `plugins`, a hub file first at the model's revision `rev`; when one is
    missing, fails to fetch or the cache cannot be read, speculation off instead: they are drafters' heads), the
    spill (`spills`, given the lock's class) with its notes, and the notes of manual alternatives."""
    if found is None:
        return {}, {}, [], []
    given, extra = flags.get("plugin_options", {}), {"plugin_options": {}}
    for key, identity in found[0].plan.sources.items() if flags.get("max_draft_tokens") != 0 else ():
        try:
            if key not in given:
                extra["plugin_options"][key] = source_file(identity, owners, plugins, rev)
        except Exception as e:  # noqa: BLE001 — missing, unfetchable (any hub or network error) or another build
            _say(f"WARNING: {key} {identity} unavailable ({e}): speculation off")
            extra = {"max_draft_tokens": 0}
            break
    options = layered(plans.lock_overrides(found[0]), dict(flags)).get("plugin_options", {})
    return extra, *spills(options, given, owners, checkpoint, found[0].plan.fingerprint_class)


def fit_lockless(model_plugin: object, source: object, options: Mapping[str, object], flags: Mapping[str, object],
                 owners: Callable[[list[str]], list], checkpoint: str, nbytes: int, fp: Fingerprint, locked: bool
                 ) -> tuple[tuple[dict[str, str], str] | None, tuple[dict[str, str], list[str]] | None, list[str]]:
    """What serves a checkpoint larger than the GPU (`nbytes`) without a lock, or below one (`locked`) as its
    fallback (docs/dev/v1-draft-start.md D6): the model plugin's answer (`Lockless`, asked with the defaults' and
    flags' plugin `options`; None: none, or the checkpoint fits), logged, with its spill (`spills`, asked by `owners`
    of the options with this card's class) and the notes of manual alternatives."""
    ask = getattr(model_plugin, "lockless", None) if 0 < fp.vram_gib * 2**30 < nbytes else None
    answer = ask(source.config(), source.kind, options, vram=fp.vram_gib * 2**30) if ask else None
    if answer is None:
        return None, None, []
    _say(f"{nbytes / 2**30:.1f} GiB, more than this GPU's {fp.vram_gib} GiB" + (", the lock's fallback" if locked
         else "") + ": " + "".join(f"{k}={v} " for k, v in answer[0].items()) + answer[1])
    spill, notes, manual = spills(options | answer[0], flags.get("plugin_options", {}), owners([*options, *answer[0]]),
                                  checkpoint, fp.cls)
    return answer, (spill, notes), manual


def spills(options: Mapping[str, object], given: Mapping[str, object], owners: list, checkpoint: str, card: str
           ) -> tuple[dict[str, str], list[str], list[str]]:
    """The spill of a deployment's plugin `options` (`Spills`, asked with `card`) with its notes, and the notes of
    manual alternatives: the first owner to set an option wins; one setting an option a flag gives (`given`), or
    adding none, is dropped."""
    spill, notes, manual = {}, [], []
    for ask in (o.spill for o in owners if hasattr(o, "spill")):          # (`card` to a hook naming it: ABI 1.7)
        got = ask(options, checkpoint, **{"card": card} if "card" in inspect.signature(ask).parameters else {})
        if got and not set(got[0]) & set(given) and (set(got[0]) - set(spill) or not got[0]):   # (it adds an option)
            spill = got[0] | spill                  # the first owner setting an option wins: the model plugin's
            (notes if got[0] else manual).append("".join(f"{k}={v} " for k, v in got[0].items()) + got[1])
    return spill, notes, manual


def source_file(identity: str, owners: list, plugins: PluginSet | None = None, rev: str = "") -> str:
    """The file `identity` names: a hub file's (a name with "/", `<org>/<repo>/<stem>@<build>`) as the weight source
    claiming its name fetches it (`ResolvesRefs`, through `plugins`) at revision `rev` (the model's: one in its
    repository) or else the latest (another repository's, or one added since), refused unless the fetched file's
    identity is it; else the one in `CACHE/sources/<identity>/`. ValueError why not, with
    how to make it from the first owner whose `source_hint` knows."""
    if plugins is not None and "/" in identity:
        with contextlib.suppress(Exception) if rev else contextlib.nullcontext():   # at `rev`; failing, the latest
            claim = claim_ref(plugins, identity.rpartition("@")[0] + (f"@{rev}" if rev else ""))
            _say(f"{identity}: {claim.what}")
            if (got := open_source(plugins, path := claim.fetch()).identity()) != identity:
                raise ValueError(f"the hub's file is {got}")
            return path
        return source_file(identity, owners, plugins)
    if not re.fullmatch(r"[A-Za-z0-9._+-]+@[0-9a-f]{16}", identity):
        raise ValueError("not a file identity")
    directory = CACHE / "sources" / identity
    if files := sorted(f for f in directory.glob("*") if f.is_file()):
        return str(files[0])
    hint = next((h for o in owners if (h := getattr(o, "source_hint", lambda i: None)(identity))), "")
    raise ValueError(f"not in {directory}/" + (f"; {hint}" if hint else ""))


def auto_context(model_plugin: object, source: object) -> int:
    """`--max-model-len auto`: the context the checkpoint was trained for (the model plugin's optional hook), at most
    AUTO_CONTEXT."""
    trained = getattr(model_plugin, "trained_context", None)
    return min((trained and trained(source.config(), source.kind)) or AUTO_CONTEXT, AUTO_CONTEXT)


def find_lock(directory: pathlib.Path, source: object, fp: Fingerprint, current: Mapping[str, str]) -> tuple | None:
    """The lock `holon serve` starts from (loudly: which, or why none; one pinning other code, the units that differ
    and the settings dropped). A history it cannot read (two model ids for one build, a lock edited by hand) is warned
    about, and it serves without a lock."""
    found = None
    if not directory.is_dir():
        _say(f"WARNING: no lock directory {directory}: serving without a lock (install holonlm for the locks, or name "
             f"a directory with --plans)")
        return None
    if plans.INSTALLED and plans.TREE != plans.INSTALLED:
        _say(f"WARNING: the locks of the checkout this core runs from, not the installed ones in {plans.INSTALLED}")
    if drift := plans.drifted(plans.TREE / "uv.lock"):
        _say(f"WARNING: installed packages differ from the locks' environment (uv.lock): {', '.join(drift)}")
    try:
        found = plans.find(directory, source.identity(), fp, current)
    except ValueError as e:
        _say(f"WARNING: unreadable lock history: {e}; serving without a lock")
        return None
    if found is None:
        _say(f"no current lock for {source.identity()} in {directory}: serving without a lock")
    else:
        _say(f"starting from {found[2]}" + (f" (unverified: {found[0].plan.fingerprint_class}'s)" if found[1] else ""))
        if stale := plans.outdated(found[0], current):
            gone = sorted(found[0].plan.engine.keys() - plans.lock_overrides(found[0]).keys())
            dropped = f"; settings this core has no field for, dropped: {', '.join(gone)}" if gone else ""
            _say(f"WARNING: {found[2]} pins other code than is installed ({', '.join(stale)}): served unverified, "
                 f"starting once{dropped}")
    return found


def locked_models(directory: pathlib.Path, fp: Fingerprint, current: Mapping[str, str]) -> list[tuple[str, object]]:
    """Every model id with lock histories under `directory`, as `holon serve` would start it on `fp` (the same lookup:
    `plans.history_id`, `nearest_class`): with its result (None: its locks pin a unit not installed), or the
    ValueError that stops `holon serve` reading its history (e.g. two model ids for one build)."""
    rows: list[tuple[str, object]] = []
    for model_id in plans.model_ids(directory) if directory.is_dir() else ():
        try:
            rows.append((model_id, plans.nearest_class(directory, plans.history_id(directory, model_id), fp, current)))
        except ValueError as e:
            rows.append((model_id, e))
    return rows


def models_table(rows: list[tuple[str, object]]) -> list[str]:
    """`holon models`' lines, by name: this card's locks first (the files to use here), then unverified ones (another
    card's, or one pinning other code: served unverified), outdated ones (pinning a unit not installed), unreadable
    histories."""
    def row(model_id: str, found: object) -> tuple[int, str, str]:
        name = model_id.rpartition("@")[0]
        if isinstance(found, ValueError):
            rank, status = 3, f"unreadable: {found}"
        elif found is None:
            rank, status = 2, "outdated (pins a unit not installed): serves without a lock"
        else:
            lock, borrowed, path = found
            whose = f"{lock.plan.fingerprint_class.partition('/')[0]}'s lock {path.stem}, unverified" if borrowed \
                else f"this card's lock {path.stem}"
            settings = lock.plan.engine
            rank, status = int(borrowed), (f"{whose}; context {settings.get('max_model_len')}, "
                                           f"{settings.get('max_seqs')} sequences")
        return rank, name, status + ("" if SERVABLE.fullmatch(name) else "; not servable by name")
    return [f"  {name:<50} {status}" for _, name, status in sorted(row(*r) for r in rows)]


def repo_ref(ref: str, rows: list[tuple[str, object]]) -> str:
    """A repository reference (`<org>/<repo>`, at an `@<revision>` it keeps) under which exactly one locked model has a
    verified lock for this GPU names that model (whole path segments; release design §14.3) — with none, exactly one
    with an unverified lock (another card's, or one pinning other code: the lock `pinned` chose then); several are an
    error; none leaves `ref` as it is."""
    ref, at, rev = ref.rstrip("/").partition("@")
    locked = {(m.rpartition("@")[0], found[1]) for m, found in rows if isinstance(found, tuple)}
    for unverified in (False, True):
        if under := sorted(n for n, u in locked if u == unverified and ref.count("/") == 1 and n.startswith(ref + "/")):
            break
    if len(under) > 1:
        raise SystemExit(f"holon: {ref}: several models have {'an unverified' if unverified else 'a'} lock for this "
                         f"GPU, name one: {', '.join(under)}")
    if under:
        _say(f"{ref} -> {under[0]}, " + ("an unverified lock" if unverified else "this card's lock"))
    return (under[0] if under else ref) + at + rev


def pinned(ref: str, rows: list[tuple[str, object]], directory: pathlib.Path) -> tuple[str, str, str | None]:
    """`ref` at the hub revision its newest lock for this GPU was tuned at (the tools record it beside the lock
    history: `plans.source`), that revision and the model id whose lock recorded it; ("", None: none, logged why)
    when `ref` names its own `@<revision>`, or no usable lock records one. Its locks: a locked model id's
    (`<name>@<build>`); else those under its repository (the first two segments), and of those, where `ref` names a
    tag or a file, only the ones of its name or whose name ends in it. The newest (`rank`): of its exact name first,
    then (a tag) the shortest name, this card's over borrowed, then by commit date (one without: last), then by model
    id."""
    ids, usable = [m for m, _ in rows], {m: found[1] for m, found in rows if isinstance(found, tuple)}
    if "@" in ref and ref not in ids:
        return ref, "", None                                  # the user's revision
    name, parts = ref.rpartition("@")[0] or ref.rstrip("/"), re.split(r"[:/@]", ref.rstrip("/"))
    tail = re.sub(r"\.[a-z]+$", "", parts[-1].lower()) if len(parts) > 2 else ""
    under = [ref] if ref in ids else [m for m in ids if re.split(r"[:/@]", m)[:2] == parts[:2] and (
        (n := m.rpartition("@")[0]) == name or n.lower().endswith(tail))]
    src = {m: plans.source(directory, m) for m in under}

    def rank(m: str) -> tuple:                               # (a tag: the shortest name, as the resolver picks)
        n = m.rpartition("@")[0]
        return n == name, -len(n) if tail else 0, not usable[m], "date" in src[m], src[m].get("date"), m
    top = max((m for m in under if m in usable), default=None, key=rank)
    rev = src[top].get("revision", "") if top else ""
    if not rev:
        why = f"{top}'s lock records none" if top else \
            "its locks pin a unit not installed" if under else "no lock records one"
        _say(f"{ref}: the hub's latest revision ({why})")
        return name, "", None
    _say(f"{ref}: revision {rev} ({src[top].get('date', 'no date')}), {top}'s lock" + " (borrowed)" * usable[top])
    return f"{name}@{rev}", rev, top


def local_model(ref: str, plugins: PluginSet, kind: str | None, rows: list[tuple[str, object]],
                fp: Fingerprint | None, host_memory: int = 0, pinned: bool = False, ram: int = 0) -> str:
    """The local path `holon serve` serves `ref` from: an existing path as it is; else the one weight source's claim
    of `ref` (after `repo_ref`), logged, refused before fetching when larger than the GPU's memory (`fp`; None: no
    check) and the host RAM available (`ram`: the model plugin may offload what does not fit, `Lockless`) unless this
    card has a lock for it (`rows`: the lock decides what fits) or the deployment gives plugins host memory
    (`host_memory`; the build's per-pool report judges the fit then), then fetched."""
    if pathlib.Path(ref).exists():
        return ref
    try:
        claim = claim_ref(plugins, name := repo_ref(ref, rows), kind)
    except PluginError as e:                                  # a user's mistake: the message, not a traceback
        raise SystemExit(f"holon: {e}") from None
    size = f"{claim.nbytes / 2**30:.1f} GiB" if claim.nbytes else "size unknown"
    _say(f"{ref}: {claim.what} ({size})")
    locked = pinned or name in {m.rpartition("@")[0] for m, found in rows if isinstance(found, tuple)}
    if fp is not None and fp.vram_gib > 0 and not host_memory and not locked and claim.nbytes and \
            claim.nbytes > fp.vram_gib * 2**30 + ram:
        raise too_big(claim.what, claim.nbytes, fp, ram)
    return claim.fetch()


def too_big(what: str, nbytes: int, fp: Fingerprint, ram: int = 0) -> SystemExit:
    """The refusal of a checkpoint larger than the GPU's memory (and `ram`, the host RAM available, if given)."""
    room = f"this GPU's {fp.vram_gib} GiB" + (f" and the {ram / 2**30:.1f} GiB of RAM available" if ram else "")
    size = f"{nbytes / 2**30:.1f} GiB"
    return SystemExit(f"holon: {what} is {size}, more than {room}: it cannot fit (`holon models` "
                      "lists the models locked for it; --no-size-check skips this check)")


def declared_options(installed: Mapping[str, Installed]) -> dict[str, dict[str, Option]]:
    """Plugin option -> {declaring plugin: its declaration}, from the manifests (manifest `[options]`)."""
    out: dict[str, dict[str, Option]] = {}
    for name, inst in sorted(installed.items()):
        for key, option in inst.manifest.options.items():
            out.setdefault(key, {})[name] = option
    return out


def outside_choices(options: Mapping[str, object], declared: Mapping[str, Mapping[str, Option]]) -> list[str]:
    """The options whose value a declaring plugin's `choices` exclude (an empty value deletes and is not checked)."""
    return [f"{key}={value}: not one of {', '.join(o.choices)} ({name})" for key, value in sorted(options.items())
            if value != "" for name, o in declared.get(key, {}).items() if o.choices and str(value) not in o.choices]


def check_flags(flags: Mapping[str, object], declared: Mapping[str, Mapping[str, Option]]) -> None:
    """A flag's option value outside a declaring plugin's `choices` is an error, before anything is fetched."""
    if bad := outside_choices(flags.get("plugin_options", {}), declared):
        raise SystemExit("holon: --plugin-options " + "; ".join(bad))


def checked_options(history: list[Entry], declared: Mapping[str, Mapping[str, Option]]) -> list[Entry]:
    """The option checks before any start (the flags passed `check_flags`) of a history's entries: a key no plugin
    declares is warned about (it is still served and planned); a lock entry whose value is outside a declaring
    plugin's `choices` is warned about and dropped from the history, so the entries without a lock serve."""
    for key in sorted({k for entry in history for k in entry.config.plugin_options} - declared.keys()):
        _say(f"WARNING: no installed plugin declares the option {key} (`holon serve --help` lists them)")
    kept = []
    for entry in history:
        if entry.lock is not None and (bad := outside_choices(entry.config.plugin_options, declared)):
            _say(f"WARNING: {entry.lock}: {'; '.join(bad)}; serving without it")
        else:
            kept.append(entry)
    return kept


def plugins_help(installed: Mapping[str, Installed]) -> str:
    """`holon serve --help`'s epilog: the options the installed plugins declare, and the plugins `--slots` selects
    among (the slots neither bound per site nor chosen otherwise: the model by architecture, the frontend by flag)."""
    lines = ["plugin options (--plugin-options KEY=VALUE; KEY= deletes the lock's):"]
    for key, by in sorted(declared_options(installed).items()):
        for name, o in by.items():
            extra = "; ".join(x for x in (o.default and f"default: {o.default}",
                                          o.choices and f"one of: {', '.join(o.choices)}") if x)
            text = f"{o.help}" + (f" ({extra})" if extra else "") + f" [{name}]"
            lines += textwrap.wrap(text, 100, initial_indent=f"  {key:<26} ", subsequent_indent=" " * 29)
    lines.append("selectable plugins (--slots SLOT=PLUGIN):")
    for slot, cardinality in SLOTS.items():
        names = sorted(n for n, i in installed.items() if i.manifest.slot == slot)
        if names and cardinality is not Cardinality.PER_SITE and slot not in ("model", "frontend"):
            lines.append(f"  {slot:<26} {', '.join(names)}")
    return "\n".join(lines)


def list_models(directory: pathlib.Path, installed: Mapping[str, Installed]) -> None:
    """`holon models`: the locked models for the first visible GPU, as `holon serve` would start each."""
    if not platform.visible_sms():
        raise SystemExit("holon models: no visible GPU (CUDA_VISIBLE_DEVICES names the one to list for)")
    fp = platform.fingerprint(torch.device("cuda"))
    rows = locked_models(directory, fp, plans.current_srcs(installed))
    print(f"{fp.cls} (the first visible GPU); locks in {directory}")
    print("\n".join(models_table(rows)) or "  (none)")
    print("serve one: holon serve <name>")


def prebuild(sms: list[int]) -> None:
    """Run every installed plugin's build module (manifest `[build] module`) once per SM, each in its own process:
    `python -m <module> --sm N`. The modules choose their caches; the core resolves none."""
    sms = sms or platform.visible_sms()
    if not sms:
        raise SystemExit("holon prebuild: no visible GPU; name the targets with --sm")
    failed = []
    for name, inst in sorted(discover().items()):
        for sm in sms if inst.manifest.build else ():
            print(f"holon prebuild: {name} for sm {sm}", flush=True)
            module = f"{inst.package}.{inst.manifest.build}"
            if subprocess.run([sys.executable, "-m", module, "--sm", str(sm)]).returncode:
                failed.append(f"{name} (sm {sm})")
    if failed:
        raise SystemExit(f"holon prebuild: failed: {', '.join(failed)}")


def main(argv: list[str] | None = None) -> None:
    try:
        _main(argv)
    except KeyboardInterrupt:                                 # Ctrl-C (a download, a start, serving): no traceback;
        raise SystemExit(130) from None                       # `run`'s `finally`s have stopped the engine


def _main(argv: list[str] | None) -> None:
    installed = discover()
    parser = argparse.ArgumentParser(prog="holon")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prebuild", help="build the plugins' native code for the visible GPUs ahead of time")
    build.add_argument("--sm", type=int, nargs="+", default=[], help="target SMs, e.g. 86 89 120 (default: visible)")
    models = sub.add_parser("models", help="the models locked for the visible GPU, and how `holon serve` starts each")
    models.add_argument("--plans", type=pathlib.Path, default=plans.TREE / "plans", help="the lock histories")
    serve = sub.add_parser("serve", help="serve a model over a frontend plugin", epilog=plugins_help(installed),
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    launch = serve.add_argument_group("launch (never in a lock)")
    launch.add_argument("model", help="checkpoint directory or file, or a reference a weight source resolves "
                                      "(e.g. a hub id; `holon models` lists the locked ones)")
    launch.add_argument("--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)")
    launch.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
    launch.add_argument("--frontend", default=None, help="frontend plugin name (default: the one installed)")
    launch.add_argument("--supervised", action=argparse.BooleanOptionalAction, default=True,
                        help="restart a failed engine and resubmit its requests (default: on)")
    launch.add_argument("--plans", type=pathlib.Path, default=plans.TREE / "plans",
                        help="the lock histories (default: plans/ of this tree)")
    launch.add_argument("--no-lock", action="store_true", help="serve without the model's lock: defaults and flags")
    launch.add_argument("--no-size-check", action="store_true",
                        help="fetch a model reference even if it is larger than the GPU's memory")
    engine_flags(serve.add_argument_group("serving settings (flags override the model's lock, which overrides these "
                                          "defaults)"), given_only=True)
    args = parser.parse_args(argv)
    if args.command == "prebuild":
        return prebuild(args.sm)
    if args.command == "models":
        return list_models(args.plans, installed)
    flags = engine_settings(args)

    plugins, declared = PluginSet(installed), declared_options(installed)
    check_flags(flags, declared)
    device = torch.device(flags.get("device", "cuda"))
    if device.type == "cuda" and torch.version.cuda is None:
        raise SystemExit(f"holon: this torch ({torch.__version__}) has no CUDA: install the CUDA build of torch "
                         "Holon pins, as the README's install says")
    fp, current = platform.fingerprint(device), plans.current_srcs(installed)
    rows = locked_models(args.plans, fp, current)          # names this card's file even under --no-lock
    sized = None if args.no_size_check or device.type != "cuda" else fp
    ref, rev, top = (args.model, "", None) if os.path.exists(args.model) else pinned(args.model, rows, args.plans)
    ram = platform.host_ram()[0] if sized else 0            # (read silently: `host_budget` logs the one it pins by)
    model = local_model(ref, plugins, flags.get("source"), rows, sized, flags.get("host_memory", 0), bool(rev), ram)
    source, model_plugin = resolve_model(plugins, EngineConfig(model, source=flags.get("source")))
    found = None if args.no_lock else find_lock(args.plans, source, fp, current)
    # A lock's revision with no lock found: the lock's file as another build (offline: the cache's) fails; another file
    # (a tag's, the lock's ends in the tag too) serves on defaults.
    ident = source.identity() if rev and not found and not args.no_lock else top
    if ident != top and ident.rpartition("@")[0] == top.rpartition("@")[0]:
        raise SystemExit(f"holon: {ref}: the files are {ident}, not {top}'s, whose lock pinned revision {rev}: "
                         "fetch it (online; the warning above says how) or serve these without a lock: <repo>@<rev>")
    if ident != top:
        _say(f"{top}'s revision; {args.model} picks {ident}, which has no current lock here")
    # Fitted to this machine (docs/dev/v1-auto-config.md): the lock's files, a spill, the host budget (pin lock held
    # from the reading until an engine is ready), no defaults entry for a lock whose defaults cannot hold the model;
    # a checkpoint larger than the GPU served as its model plugin answers (`Lockless`; with a lock, as its fallback).
    def owners(keys: list[str]) -> list:
        out = [model_plugin]
        for n in sorted({n for k in keys for n in declared.get(k, {}) if installed[n].manifest.slot != "kernel"}):
            with contextlib.suppress(PluginError):       # a plugin that cannot load fails its engine's start instead
                out.append(plugins.load(n))
        return out

    keys = [*found[0].plan.engine.get("plugin_options", {}), *found[0].plan.sources] if found else []
    extra, spill, notes, manual = fit_lock(found, flags, owners(keys), model, plugins, rev)
    defaults = serve_defaults(args.plans)
    nbytes = checkpoint_bytes(model)
    big = 0 < fp.vram_gib * 2**30 < nbytes
    options = layered(defaults, flags).get("plugin_options", {})
    answer, answer_spill, alternatives = fit_lockless(model_plugin, source, options, flags, owners, model, nbytes, fp,
                                                      found is not None)
    if answer is None and big and sized and not found and not os.path.exists(args.model) and "host_memory" not in flags:
        raise too_big(source.identity().rpartition("@")[0], nbytes, fp)
    manual += alternatives
    pin = contextlib.ExitStack()
    pin.enter_context(pin_lock())
    budget = host_budget(flags)
    history = serve_history(model, flags | ({"host_memory": budget} if budget is not None else {}), found,
                            auto_context(model_plugin, source), defaults, lock_extra=extra, spill=(spill, notes),
                            keep_defaults=not (found and big and "host_memory" not in flags),
                            answer=None if answer is None else answer[0], answer_spill=answer_spill,
                            stale=bool(found and plans.outdated(found[0], current)))
    history = checked_options(history, declared)
    if not history:
        raise SystemExit("holon: no configuration left to serve (the lock's was refused above, and the defaults "
                         "cannot hold this model): --no-lock serves without it, on defaults and your flags")
    config, lock = history[-1].config, history[-1].lock
    admit = functools.partial(admit_restart, derived=budget is not None)

    def refused(e: object) -> SystemExit:
        hints = [*manual, "`holon models` lists the models locked for this card"] * ("host memory" in str(e))
        return SystemExit(f"holon: {e}" + "".join(f"\n  {h}" for h in hints))

    names = [m.name for m in plugins.by_slot("frontend")]
    name = args.frontend or (names[0] if len(names) == 1 else None)
    if name is None:
        raise PluginError(f"choose a frontend with --frontend among {names}")
    frontend = plugins.load(name)

    async def run() -> None:
        # A stop (kill, systemd, docker) as Ctrl-C: asyncio's handler cancels `run`, whose `finally`s stop the engine
        # (with SIGINT ignored, as in a background job, KeyboardInterrupt does it).
        sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, sigint if callable(sigint) else signal.default_int_handler)
        # The frontend's bundle (its tokenizer: seconds of imports) is made in a thread while the engine starts (a
        # spawned process: nothing forks beside it), joined before serving and collected however the start ends.
        bundle = asyncio.ensure_future(asyncio.to_thread(model_plugin.bundle, source))
        try:
            await start(bundle)
        finally:
            await asyncio.gather(bundle, return_exceptions=True)

    async def start(bundle: asyncio.Future) -> None:
        if not args.supervised:
            try:
                async with engine_process(config, lock=lock) as client:
                    pin.close()
                    await frontend.serve(client, await bundle, args.host, args.port, config.plugin_options)
            except StartFailed as e:                          # a refusal ("host", "plugin", "memory"): its reason
                if e.kind == "error":
                    raise
                raise refused(e) from None
            return
        supervisor = Supervisor([(e.config, e.lock) for e in history], admit=admit,
                                memory_only={i: e.spilled for i, e in enumerate(history) if e.spilled is not None},
                                once={i for i, e in enumerate(history) if e.once})
        try:
            await supervisor.start()
        except RuntimeError as e:
            raise refused(e) from None
        finally:
            pin.close()                                       # the first engine has pinned its host memory
        try:
            serving = asyncio.ensure_future(frontend.serve(supervisor, await bundle, args.host, args.port,
                                                           config.plugin_options))
            gave_up = asyncio.ensure_future(supervisor.failed())
            done, _ = await asyncio.wait({serving, gave_up}, return_when=asyncio.FIRST_COMPLETED)
            serving.cancel()
            gave_up.cancel()
            await asyncio.gather(serving, gave_up, return_exceptions=True)   # the frontend stops before the engine
            if gave_up in done:
                raise refused(gave_up.result())
            serving.result()                                  # re-raises whatever stopped the frontend
        finally:
            await supervisor.close()

    stop = signal.getsignal(signal.SIGTERM)
    try:
        asyncio.run(run())
    finally:
        signal.signal(signal.SIGTERM, stop)
