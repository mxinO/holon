"""Plans and the lock history on the core's side: unit source hashes, the lock `holon serve` starts from and how flags
layer over it, the engine's context clamp and soft kernel pins (release design D2). Toy locks are written with the
tools' writer."""
import dataclasses
import shutil
import types

import pytest
import torch
from holon.api import Binding, Fingerprint, Lock, Plan, SamplingParams, UnitPin
from holon.core import cli, plans
from holon.core import engine as engine_module
from holon.core.engine import Engine, EngineConfig
from holon.core.memory import OutOfUnits
from holon.core.plugins import PluginError, PluginSet, discover
from holon_std.spec.fixed_k.plugin import FixedK
from holon_tools import locks


def test_src_hash_is_content_only(tmp_path):
    unit = tmp_path / "unit"
    (unit / "sub").mkdir(parents=True)
    (unit / "a.py").write_text("x = 1\n")
    (unit / "sub" / "b.py").write_text("y = 2\n")
    first = plans.src_hash(unit)
    assert first.startswith("src2:sha256:")
    # caches, build products, hidden files and *.md are not source, nor the unit's own tests, docs and examples
    for junk in ("__pycache__/a.cpython-312.pyc", "build/lib/a.py", "x.egg-info/PKG-INFO", ".hidden/f", "k.so",
                 "sub/c.pyc", "sub/notes.md", "tests/t.py", "test_b.py", "conftest.py", "docs/d.txt", "examples/e.py",
                 "README.md"):
        (unit / junk).parent.mkdir(parents=True, exist_ok=True)
        (unit / junk).write_text("junk")
    assert plans.src_hash(unit) == first
    (unit / "sub" / "tests").mkdir()                       # below the top level (a vendored tree's), they are code
    (unit / "sub" / "tests" / "t.py").write_text("z = 1\n")
    assert plans.src_hash(unit) != first
    shutil.rmtree(unit / "sub" / "tests")
    (unit / "a.py").write_text("def f(:\n")                # a file that does not parse counts by its bytes
    broken = plans.src_hash(unit)
    (unit / "a.py").write_text("def f(: \n")
    assert plans.src_hash(unit) != broken
    (unit / "a.py").write_text("x = 1\n")
    copy = tmp_path / "installed" / "unit"                 # an installed copy elsewhere hashes the same
    shutil.copytree(unit, copy)
    assert plans.src_hash(copy) == first
    (unit / "sub" / "b.py").write_text("y = 3\n")
    assert plans.src_hash(unit) != first
    (unit / "sub" / "b.py").write_text("y = 2\n")
    assert plans.src_hash(unit) == first
    (unit / "sub" / "b.py").rename(unit / "b.py")           # paths count, not only contents
    assert plans.src_hash(unit) != first


@pytest.mark.parametrize("edit, same", [
    ('"""Module."""\nclass C:  # why\n    """Doc."""\n    x = 1\n'
     'def f(a):\n    "Doc."\n    return (a +\n            1)\n', True),
    ("class C:\n    x = 1\ndef f(a):\n    return a + 2\n", False),
    ("class C:\n    x = 1\n    'not a docstring'\ndef f(a):\n    return a + 1\n", False),
])
def test_python_src_is_its_syntax_tree_without_docstrings(tmp_path, edit, same):
    """Comments, docstrings and formatting never outdate a lock, in `src` or in `sem` (the reference module); code
    does."""
    (tmp_path / "u.py").write_text("class C:\n    x = 1\ndef f(a):\n    return a + 1\n")
    unit = types.SimpleNamespace(path=tmp_path, manifest=types.SimpleNamespace(version="1", reference="u"))
    first = plans.unit_pin(unit)
    (tmp_path / "u.py").write_text(edit)
    pin = plans.unit_pin(unit)
    assert (pin.src == first.src) is same and (pin.sem == first.sem) is same


# -- `holon serve` from the lock (release design D2) -----------------------------------------------------------------
FP = Fingerprint(gpu="rtx-4090", sm=89, vram_gib=24, toolchain="cu130-torch2.11")
INSTALLED = {"holon": "core", "std.ops": "s1"}
BUILD = "120307ba529eb243"


def _lock(root, model_id, cls="rtx-4090/cu130-torch2.11", src="s1", sm=89, unit="std.ops", engine=None):
    units = {"holon": UnitPin("0.0.1", "core"), unit: UnitPin("1", src)}
    engine = {"dtype": "bfloat16", "max_model_len": 4096, "max_seqs": 8, "plugin_options": {"a": "1", "b": "2"},
              **(engine or {})}
    plan = Plan(model_id, cls, "sha256:r", "c1", "none", units, {"s/rmsnorm@1": Binding("kernels.fast")}, engine)
    return locks.append(root, Lock(plan, sm=sm))


@pytest.mark.parametrize("case", ["lock", "flags", "borrowed", "outdated", "none", "two ids", "corrupt"])
def test_serve_starts_from_the_lock_of_its_build(tmp_path, capsys, monkeypatch, case):
    """Found by the build alone (the file downloaded under another name); flags over the lock, dict flags per key and
    `key=` deleting one; the lock's pins as preferences; defaults first in the history, at SERVE_MAX_SEQS and the
    model's `auto` length, with `defaults.toml`'s settings under the flags; a history that cannot be read is warned
    about and defaults serve. `holon models` shows the
    same verdict per model, and a repository reference names the one model under it locked for this card (an existing
    local path stays a path)."""
    written = None
    (tmp_path / "defaults.toml").write_text('slots = { logits_processor = "toy" }\nmax_seqs = 2\n')
    if case != "none":
        written = _lock(tmp_path, f"org/repo/Qwen3-8B-Q4_K_M@{BUILD}", **{
            "borrowed": {"cls": "rtx-5080/cu130-torch2.11", "sm": 120}, "outdated": {"unit": "std.gone"}}.get(case, {}))
    if case == "two ids":
        _lock(tmp_path, f"Qwen3-8B-Q4_K_M@{BUILD}")
    if case == "flags":                                    # a second file of the repository, also locked here
        _lock(tmp_path, "org/repo/Qwen3-8B-UD-IQ3_XXS@0123456789abcdef")
    if case == "corrupt":
        written.write_text(written.read_text().replace("4096", "4097"))
    listed = cli.locked_models(tmp_path, FP, INSTALLED)
    rows = dict(row.split(maxsplit=1) for row in cli.models_table(listed))
    want = {"lock": "this card's lock 1; context 4096, 8 sequences", "flags": "this card's lock 1",
            "borrowed": "rtx-5080's lock 1, unverified", "outdated": "outdated (pins a unit not installed)",
            "corrupt": "unreadable",
            "two ids": "unreadable: "}.get(case)                  # as `holon serve` reads it: two ids, one build
    assert rows["org/repo/Qwen3-8B-Q4_K_M"].startswith(want) if want else rows == {}
    assert rows.get("Qwen3-8B-Q4_K_M", "not servable by name").endswith("not servable by name")
    if case == "flags":
        with pytest.raises(SystemExit, match="several models have a lock for this GPU, name one: org/repo/Qwen3-8B-Q"):
            cli.repo_ref("org/repo", listed)
    else:
        mapped = case in ("lock", "borrowed")             # (with no lock of this card's, an unverified one maps it)
        assert cli.repo_ref("org/repo/", listed) == ("org/repo/Qwen3-8B-Q4_K_M" if mapped else "org/repo")
        assert ("Qwen3-8B-Q4_K_M, an unverified lock" in capsys.readouterr().err) == (case == "borrowed")
    assert cli.repo_ref("org/rep", listed) == "org/rep"                         # whole path segments only
    assert cli.repo_ref("org", listed) == "org"                                 # a repository, not an organisation
    monkeypatch.chdir(tmp_path)
    if case == "lock":                                     # `org/repo` is a directory here: a path, never expanded
        assert cli.local_model("org/repo", None, None, listed, FP) == "org/repo"
    source = types.SimpleNamespace(config=lambda: {"n": 1000}, kind="toy", identity=lambda: f"local@{BUILD}")
    found = cli.find_lock(tmp_path, source, FP, INSTALLED)
    if case in ("two ids", "corrupt"):
        err = capsys.readouterr().err
        assert found is None and "WARNING: unreadable lock history" in err
        assert (str(written) if case == "corrupt" else "several model ids") in err
        return
    flags = {"plugin_options": {"b": "", "c": "3"}, "kernels": {"rope": "x"}, "max_seqs": 4} if case == "flags" else {}
    model = types.SimpleNamespace(trained_context=lambda cfg, kind: cfg["n"]) if case == "none" else object()
    history = cli.serve_history("m", flags, found, cli.auto_context(model, source), cli.serve_defaults(tmp_path))
    defaults = history[0].config
    assert history[0].lock is None and defaults.clamp_context and defaults.kernel_preferences == {}
    assert defaults.max_model_len == (1000 if case == "none" else cli.AUTO_CONTEXT)
    assert defaults.max_seqs == (4 if case == "flags" else 2) and defaults.slots == {"logits_processor": "toy"}
    if case in ("outdated", "none"):                            # one pinning a unit not installed is missing
        assert found is None and len(history) == 1
        return
    config = history[1].config
    assert history[1].lock == str(written)
    assert found[1] == (case == "borrowed")                     # borrowed: unverified, the same otherwise
    assert (history[1].spilled, history[1].once) == (None, False)
    assert (config.max_model_len, config.dtype, config.kernel_preferences) == (4096, torch.bfloat16,
                                                                            {"rmsnorm": "kernels.fast"})
    assert (config.max_seqs, config.kernels, config.plugin_options) == (
        (4, {"rope": "x"}, {"a": "1", "c": "3"}) if case == "flags" else (8, {}, {"a": "1", "b": "2"}))


def test_a_lock_pinning_other_code_is_served_unverified(tmp_path, capsys):
    """Design §4.4 (docs/dev/v1-draft-start.md D5): a lock whose units are all installed but at other `src`s is served
    like a borrowed one — unverified, naming the units that differ, starting once — rather than ignored for
    defaults; an engine setting this core no longer has is dropped with a line; with no lock of this card's, it maps a
    repository reference, and two such models under one are an error. (The ranking: tools/tests/test_locks.py.)"""
    source = types.SimpleNamespace(config=lambda: {}, kind="toy", identity=lambda: f"local@{BUILD}")
    stale = _lock(tmp_path, f"org/repo/M@{BUILD}", src="s0", engine={"gone_setting": 1})
    listed = cli.locked_models(tmp_path, FP, INSTALLED)
    assert cli.models_table(listed)[0].split(maxsplit=1)[1].startswith("rtx-4090's lock 1, unverified; context 4096")
    assert cli.repo_ref("org/repo", listed) == "org/repo/M"
    found = cli.find_lock(tmp_path, source, FP, INSTALLED)
    assert found is not None and found[1] and found[2] == stale
    err = capsys.readouterr().err
    assert "pins other code than is installed (std.ops): served unverified, starting once" in err
    assert "settings this core has no field for, dropped: gone_setting" in err and "M, an unverified lock" in err
    history = cli.serve_history("m", {}, found, 64, stale=True)
    assert [(e.lock, e.once) for e in history] == [(None, False), (str(stale), True)]
    assert history[1].config.plugin_options == {"a": "1", "b": "2"}
    _lock(tmp_path, f"org/repo/N@{'0' * 16}", src="s0")
    with pytest.raises(SystemExit, match="several models have an unverified lock for this GPU, name one: org/repo/M"):
        cli.repo_ref("org/repo", cli.locked_models(tmp_path, FP, INSTALLED))


def test_serve_pins_the_revision_its_newest_lock_was_tuned_at(tmp_path, capsys, monkeypatch):
    """`holon serve <ref>` with no `@<revision>` of its own resolves `<ref>@<revision>` of its newest lock here (the
    tools' `source.toml`): this card's over borrowed, then by commit date; a locked model id is its build's; the tag
    and file forms take only their own file's locks; with none recorded (or no usable lock, each said distinctly) the
    hub's latest. `repo_ref` keeps a revision. A pinned start resolving the lock's file as another build fails; one
    resolving another file (a tag's, where the lock's name ends in the tag too) or the lock's build under another name
    serves on; the size check passes it (a lock decides what fits)."""
    q4, iq3, ud = "org/repo/M-Q4_K_M", "org/repo/M-IQ3_XXS", "org/repo/M-UD-Q4_K_M"
    card, borrowed = (None, False, None), (None, True, None)
    rows = [(f"{q4}@{'1' * 16}", card), (f"{q4}@{'2' * 16}", borrowed), (f"{q4}@{'3' * 16}", card),
            (f"{iq3}@{'4' * 16}", card), (f"org/hf@{'5' * 16}", card), (f"org/hf@{'6' * 16}", borrowed),
            (f"org/old@{'7' * 16}", None), (f"org/repo/M-Q8_0@{'8' * 16}", None), (f"{ud}@{'a' * 16}", card)]
    for build, year in (("1", 2025), ("2", 2027), ("3", 2026), ("4", 2028), ("6", 2028), ("a", 2029)):
        model_id = next(m for m, _ in rows if m.endswith("@" + build * 16))
        (tmp_path / model_id / "cls" / "tc").mkdir(parents=True)
        (tmp_path / model_id / "cls" / "tc" / "1.lock").touch()
        (tmp_path / model_id / "source.toml").write_text(f'revision = "{build * 40}"\ndate = {year}-01-01T00:00:00Z\n')
    three = f"{q4}@{'3' * 16}"
    for ref, want in ((q4, (f"{q4}@{'3' * 40}", three)),               # this card's two: the 2026 commit's
                      ("org/repo:q4_k_m", (f"org/repo:q4_k_m@{'3' * 40}", three)),   # the tag: Q4_K_M's, not the
                      ("org/repo:UD-Q4_K_M", (f"org/repo:UD-Q4_K_M@{'a' * 40}", f"{ud}@{'a' * 16}")),  # newer UD
                      (f"{q4}.gguf", (f"{q4}.gguf@{'3' * 40}", three)),
                      ("org/repo", (f"org/repo@{'a' * 40}", f"{ud}@{'a' * 16}")),       # the repository: its newest
                      (f"{q4}@{'1' * 16}", (f"{q4}@{'1' * 40}", f"{q4}@{'1' * 16}")),  # a model id: its build's
                      (f"{q4}@v2", (f"{q4}@v2", None)),                               # the user's revision: as given
                      ("org/hf", ("org/hf", None)),                                   # this card's records none
                      ("org/repo:Q8_0", ("org/repo:Q8_0", None)), ("org/repo:BF16", ("org/repo:BF16", None)),
                      ("org/old", ("org/old", None)), ("org/new", ("org/new", None))):
        assert cli.pinned(ref, rows, tmp_path) == (want[0], want[0].partition("@")[2] if want[1] else "", want[1])
    err = capsys.readouterr().err
    assert f"{q4}: revision {'3' * 40} (2026-01-01 00:00:00+00:00), {three}'s lock\n" in err
    gone = "its locks pin a unit not installed"
    for ref, why in (("org/hf", f"org/hf@{'5' * 16}'s lock records none"), ("org/old", gone),
                     ("org/repo:Q8_0", gone), ("org/repo:BF16", "no lock records one"),
                     ("org/new", "no lock records one")):
        assert f"{ref}: the hub's latest revision ({why})" in err
    assert cli.repo_ref(f"org/repo@{'4' * 40}", [rows[3]]) == f"{iq3}@{'4' * 40}"

    fetched = []
    monkeypatch.setattr(cli, "locked_models", lambda *a: rows)
    monkeypatch.setattr(cli, "local_model", lambda ref, *a: fetched.append((ref, a[5])) or "/m")
    monkeypatch.setattr(cli, "find_lock", lambda *a: None)                  # (its files match no lock here)
    monkeypatch.setattr(cli, "fit_lock", lambda *a: pytest.fail("served"))
    for ref, ident, error in ((q4, f"{q4}@{'9' * 16}", f"are {q4}@{'9' * 16}, not {three}'s, whose lock pinned"),
                              ("org/repo:q4_k_m", f"org/repo/M-UD-Q4_K_M@{'9' * 16}", "served"),
                              (q4, f"elsewhere/M-Q4_K_M@{'3' * 16}", "served")):
        source = types.SimpleNamespace(identity=ident.format)
        monkeypatch.setattr(cli, "resolve_model", lambda plugins, cfg, source=source: (source, None))
        with pytest.raises((SystemExit, pytest.fail.Exception), match=error):
            cli.main(["serve", ref, "--device", "cpu", "--plans", str(tmp_path)])
    assert [pin for _, pin in fetched] == [True] * 3
    assert f"{three}'s revision; org/repo:q4_k_m picks org/repo/M-UD-Q4_K_M@{'9' * 16}, which has no current lock" \
        in capsys.readouterr().err


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny_qwen3")
    Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                 eos_token_id=None)).save_pretrained(path)
    return path


def test_the_clamp_serves_what_the_pools_hold_and_lock_pins_are_soft(tiny):
    """KV for 32 tokens (2 layers x K, V x 2 heads x 16 dims x 4 B per token: 512 B) under a 64-token request: a pool
    sized for one full request does not fit; `clamp_context` serves 32 and plans it. A lock's pin that cannot run here
    is a preference (default priority); the same pin given as `kernels` fails."""
    cfg = EngineConfig(str(tiny), device="cpu", dtype=torch.float32, page_size=4, max_seqs=2, max_step_tokens=8,
                       max_model_len=64, state_memory=(32 + 4) * 512, kernel_preferences={"rmsnorm": "kernels.fast"})
    with pytest.raises(OutOfUnits):
        Engine(cfg)
    engine = Engine(dataclasses.replace(cfg, clamp_context=True))
    assert (engine.cfg.max_model_len, engine.sched.max_model_len, cfg.max_model_len) == (32, 32, 64)
    plan = plans.plan_of(engine)          # a lock of the requested length: the clamp is the served plan's only diff
    lock = locks.append(tiny / "plans", Lock(dataclasses.replace(plan, engine=plan.engine | {"max_model_len": 64})))
    assert plans.served(engine, str(lock))["diff"] == ["engine:max_model_len: 64 -> 32"]
    kv = next(b for b in engine.state.bound if b.spec.name == "kv")       # past the clamp: only the null unit, where
    assert (engine.state.tables[kv.spec.group].host[:, 32 // 4:] == kv.pool.null).all()   # a verify row's overflow goes
    with pytest.raises(ValueError, match="no room under max_model_len 32"):
        engine.add(list(range(32)))
    out = engine.generate([list(range(30))], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
    assert len(out[0]) == 2                                        # stopped at the clamp ("length")
    with pytest.raises(PluginError, match="pinned provider 'kernels.fast'"):
        Engine(dataclasses.replace(cfg, clamp_context=True, kernels={"rmsnorm": "kernels.fast"}))


class _Planner:
    """A toy planner that cannot run decode rows and prefill chunks in one step (no `mixes_row_kinds`)."""

    def __init__(self, planner) -> None:
        self.plan_bounds, self.prepare_device = planner.plan_bounds, planner.prepare_device


def test_mixed_steps_need_room_mixing_planners_and_no_drafter(tiny, monkeypatch):
    """docs/dev/m07-perf.md §3.1, at build: `chunk_with_decode` > 0 needs `max_step_tokens` >= max_seqs + the chunk and
    planners that mix; drafts without an installed draft policy build no drafter, so steps mix (units see
    `max_draft_tokens` 0) — with one, they alternate, nothing is checked, and units see `chunk_with_decode` 0 (the
    engine's effective value). A policy declaring a verify step's most tokens (`verify_tokens`, here 1 row of 1 + 3)
    sizes the units' (`max_verify_tokens`); a step that would pass it verifies the widest declared k that fits (0 at
    2 rows; counted), and the output is plain decoding's."""
    cfg = EngineConfig(str(tiny), device="cpu", dtype=torch.float32, page_size=4, max_seqs=2, max_step_tokens=8,
                       max_model_len=64, state_memory=1 << 20, chunk_with_decode=7)
    with pytest.raises(ValueError, match=r"must hold max_seqs decode rows and the chunk \(2 \+ 7\), not 8"):
        Engine(cfg)
    cfg = dataclasses.replace(cfg, chunk_with_decode=6)
    bind = engine_module.bind_state
    monkeypatch.setattr(engine_module, "bind_state", lambda *a: (lambda bound, planners: (
        bound, {g: _Planner(p) for g, p in planners.items()}))(*bind(*a)))
    with pytest.raises(PluginError, match=r"planners of \['kv'\] cannot run decode rows and prefill chunks"):
        Engine(cfg)
    no_policy = PluginSet({n: i for n, i in discover().items() if i.manifest.slot != "draft_policy"})
    with pytest.raises(PluginError, match="cannot run decode rows"):
        Engine(dataclasses.replace(cfg, max_draft_tokens=3), no_policy)
    monkeypatch.setattr(engine_module, "bind_state", bind)
    engine = Engine(dataclasses.replace(cfg, max_draft_tokens=3), no_policy)
    assert engine.policy is None and engine.sched.draft_k is None and engine.ctx.options["max_draft_tokens"] == 0
    assert engine.ctx.options["chunk_with_decode"] == 6
    out = engine.generate([list(range(5)), list(range(30))], SamplingParams(temperature=0.0, max_tokens=8))
    assert [len(o) for o in out] == [8, 8] and engine.stats()["mixed_steps"] > 0
    monkeypatch.setattr(FixedK, "verify_tokens", lambda self: 5, raising=False)
    drafting = Engine(dataclasses.replace(cfg, max_step_tokens=4, max_draft_tokens=3, slots={
        "drafter": "drafters.ngram", "draft_policy": "std.spec.fixed_k", "verifier": "std.spec.greedy"}))
    assert drafting.policy is not None and drafting.sched.chunk_with_decode == 6
    assert drafting.ctx.options["chunk_with_decode"] == 0 and drafting.ctx.options["max_draft_tokens"] == 3
    assert drafting.ctx.options["max_verify_tokens"] == 5 and drafting.executor._graph_widths(2) == [1]
    assert drafting._draft_k([object()]) == 3 and drafting._draft_k([object(), object()]) == 0
    assert drafting.stats()["spec_clamps"] == 1                  # (the policy's broken promise, counted)
    assert drafting.generate([list(range(5)), list(range(30))], SamplingParams(temperature=0.0, max_tokens=8)) == out


UV_LOCK = """
[[package]]
name = "holonlm-core"
version = "0.0.1"
source = { editable = "core" }
dependencies = [{ name = "torch", extra = ["cuda"] }]

[[package]]
name = "torch"
version = "2.11.0"
source = { registry = "https://example/cu130" }

[package.optional-dependencies]
cuda = [{ name = "nvrtc" }]

[[package]]
name = "nvrtc"
version = "13.0.1"
source = { registry = "https://example/simple" }

[[package]]
name = "pytest"
version = "9.0"
source = { registry = "https://example/simple" }
"""


def test_uv_lock_hashes_the_runtime_closure_extras_included(tmp_path, monkeypatch):
    monkeypatch.setattr(plans.importlib.metadata, "version", _installed({}))     # nothing installed: no drift
    def hashed(text):
        (tmp_path / "uv.lock").write_text(text)
        return plans.uv_lock(tmp_path / "uv.lock")

    base = hashed(UV_LOCK)
    assert hashed(UV_LOCK.replace('"9.0"', '"9.1"')) == base             # a dev-only pin moves no plan
    assert hashed(UV_LOCK.replace('"13.0.1"', '"13.0.2"')) != base       # reached through torch's extra
    assert plans.uv_lock(tmp_path / "absent.lock") == "none" and plans.drifted(tmp_path / "absent.lock") == []


def _installed(versions):
    def version(name):
        if name not in versions:
            raise plans.importlib.metadata.PackageNotFoundError(name)
        return versions[name]
    return version


def test_uv_lock_names_an_environment_that_drifted_from_the_lock(tmp_path, monkeypatch):
    """Only an installed package at another version than uv.lock's is drift (docs/dev/v1-pip.md D6): one not installed
    is not (the closure ignores markers: PyPy's cffi on CPython), nor a local label the lock has and PyPI's wheel does
    not (torch 2.11.0 for 2.11.0+cu130). Drift changes the plan's `uv_lock`; the tools never write it into a lock."""
    (tmp_path / "uv.lock").write_text(UV_LOCK.replace('version = "2.11.0"', 'version = "2.11.0+cu130"'))
    monkeypatch.setattr(plans.importlib.metadata, "version", _installed({}))
    clean = plans.uv_lock(tmp_path / "uv.lock")
    for same in ({"holonlm-core": "0.0.1", "torch": "2.11.0"}, {"torch": "2.11.0+cu130", "pytest": "1.0"}):
        monkeypatch.setattr(plans.importlib.metadata, "version", _installed(same))
        assert plans.drifted(tmp_path / "uv.lock") == [] and plans.uv_lock(tmp_path / "uv.lock") == clean
    monkeypatch.setattr(plans.importlib.metadata, "version", _installed({"torch": "2.11.0", "nvrtc": "13.0.2"}))
    assert plans.drifted(tmp_path / "uv.lock") == ["nvrtc 13.0.2 (lock 13.0.1)"]
    drifted = plans.uv_lock(tmp_path / "uv.lock")
    assert drifted.startswith("installed:") and drifted != clean
    lock = Lock(Plan(model_id="m@0", fingerprint_class="cpu/x", recipe="r", commit="c", uv_lock=drifted, units={},
                     sites={}, engine={}), None, (), 0)
    monkeypatch.setattr(plans, "TREE", tmp_path)
    with pytest.raises(ValueError, match=r"differ from uv.lock \(nvrtc 13.0.2 \(lock 13.0.1\)\)"):
        locks.dumps(lock)


def test_src_hash_never_reads_what_it_leaves_out(tmp_path, monkeypatch):
    """An overlay's prebuilt modules (hundreds of MB) sit in a unit's directory: `src_hash` must not read them."""
    (tmp_path / "prebuilt" / "key").mkdir(parents=True)
    (tmp_path / "prebuilt" / "key" / "m.so").write_bytes(b"\0" * 1024)
    (tmp_path / "a.py").write_text("x = 1\n")
    read, real = [], type(tmp_path).read_bytes
    monkeypatch.setattr(type(tmp_path), "read_bytes", lambda p: read.append(p.name) or real(p))
    plans.src_hash(tmp_path)
    assert read == ["a.py"]
