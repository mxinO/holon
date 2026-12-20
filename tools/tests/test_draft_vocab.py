"""D3's tools (docs/dev/v1-draft-start.md): `draft-vocab` end to end on the tiny Qwen4 (the file, its model and
tokenizer, the coverage record, `--ship`, which files a tune tries, the bench's spans kept out), and the tune's draft
A/B: its candidates and arms (the config the tune writes, as flags over its lock), D3's adoption rules, the slot-skew
rerun, its place before any engine of the tune's, on scripted sessions; and once as served on a real card."""
import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest
import torch
from holon.api import Lock, Plan, UnitPin
from holon.core import plans, platform
from holon.core.assembly import resolve_model
from holon.core.engine import EngineConfig
from holon.core.plugins import PluginSet, discover
from holon_plugins.drafters.mtp import plugin as mtp
from holon_testing import qwen4exp_files
from holon_tools import __main__ as cli
from holon_tools import ab, locks, vocab
from holon_tools.__main__ import _draft_ab, main

ENGINE = ["--device", "cpu", "--dtype", "float32", "--page-size", "16", "--max-seqs", "2", "--max-model-len", "256",
          "--max-step-tokens", "64", "--state-memory", str(16 << 20), "--max-draft-tokens", "3", "--slots",
          "drafter=drafters.mtp", "draft_policy=std.spec.fixed_k", "verifier=std.spec.greedy", "--plugin-options",
          "spec.k=3"]


@pytest.fixture(scope="module")
def qwen4(tmp_path_factory):
    directory = tmp_path_factory.mktemp("draft_vocab")
    path = qwen4exp_files.random_gguf(directory / "tiny-qwen4exp.gguf")
    g = torch.Generator().manual_seed(4)
    rows = [{"id": f"p{i}", "category": "chat", "ids": torch.randint(0, qwen4exp_files.ENDOFTEXT, (n,),
                                                                      generator=g).tolist()}
            for i, n in enumerate((12, 30, 21, 8, 17))]
    prompts = directory / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    source = resolve_model(PluginSet(discover()), EngineConfig(model=str(path)))[0]
    return path, prompts, source


def test_draft_vocab_round_trip(qwen4, tmp_path, monkeypatch, capsys):
    path, prompts, source = qwen4
    monkeypatch.setattr(mtp, "VOCABS", tmp_path / "shipped")
    out, record = tmp_path / "out", tmp_path / "record.json"
    out.mkdir()
    assert main(["draft-vocab", str(path), "--no-lock", "--prompts", str(prompts), "--corpus", "--max-tokens", "24",
                 "--tokens", "60", "--out", str(out), "--json", str(record), *ENGINE]) == 0
    (file,) = out.glob("*.json")
    d, r = vocab.read(file), json.loads(record.read_text())
    tokenizer = vocab.tokenizer_digest(source.tokenizer())
    assert (d["model"], d["tokenizer"], d["vocab"]) == (source.identity().rpartition("@")[0], tokenizer, 1024)
    assert d["ids"] == sorted(set(d["ids"])) and sum(d["counts"]) == r["counted"] == 4 * 24 and r["held_out"] == 24
    assert 0 < r["coverage_held_out"] <= 1 and 0 <= r["good_turing_missing_mass"] <= 1 and r["sha16"] == file.stem
    assert main(["draft-vocab", str(file), "--ship"]) == 0
    assert (mtp.VOCABS / file.name).read_bytes() == file.read_bytes()
    assert mtp.subset({"mtp.vocab": file.stem}, 1024) == d["ids"]
    # The tune tries the files counted on this model; another model's with the same tokenizer only when named.
    other = json.dumps(d | {"model": "other/model"}, sort_keys=True, separators=(",", ":")).encode()
    named = hashlib.sha256(other).hexdigest()[:16]
    (mtp.VOCABS / f"{named}.json").write_bytes(other)
    assert [s for s, _ in vocab.matching(d["model"], tokenizer, 1024)] == [file.stem]
    assert [s for s, _ in vocab.matching(d["model"], tokenizer, 1024, named)] == [named]
    with pytest.raises(SystemExit, match="with this model's tokenizer"):
        vocab.matching(d["model"], "0" * 16, 1024, named)
    # The bench's timed spans are kept out of the corpus, from its requests.json, refused on another token stream.
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "x" * 40}) + "\n")
    stream = list(range(40))
    bench = {"corpus_tokens": 40, "corpus_sha256": hashlib.sha256(json.dumps(stream).encode()).hexdigest(),
             "requests": [{"start": 4, "context": 8}, {"start": 36, "context": 8}]}           # the second wraps
    (requests := tmp_path / "requests.json").write_text(json.dumps(bench))
    split = lambda text, add_special_tokens: {"input_ids": stream}            # noqa: E731
    got, spans = vocab.prompts(split, 1024, [], [corpus], 4, [requests])
    assert spans == [(4, 8), (36, 8)] and got == [stream[i:i + 4] for i in range(12, 36, 4)]
    requests.write_text(json.dumps(bench | {"corpus_tokens": 41}))
    with pytest.raises(SystemExit, match="would not be the measured ones"):
        vocab.prompts(split, 1024, [], [corpus], 4, [requests])


def _rows(speed: dict[str, float], prefill: dict[str, float], rounds: int = 3, slot: dict | None = None) -> list:
    """Scripted offload_ctx rows: per arm a decode and prefill rate (scaled per round and context), on SPANS."""
    out = []
    for rnd in range(rounds):
        for arm, s in speed.items():
            out.append({"round": rnd, "arm": arm, "slots": (slot or {}).get((rnd, arm), 1000),
                        "results": {f"{c}/{k}": {"decode_tps": s(rnd, c) if callable(s) else s * (1 + k / 100),
                                                 "prefill_tps": prefill[arm] * (1 + k / 100), "ids": [c, k]}
                                    for c in ab.CONTEXTS for k in ab.SPANS}})
    return out


def test_the_draft_ab_rules(tmp_path):
    """D3's rules: adopted only on a decode gain in every round at every context and a prefill ≥ 0.97 of the reference
    lock's; the larger gain wins, the larger set within 0.003; a slot-skewed round is found by its difference from the
    arms' own cost, the slots read from the worker's whole `layout` line (the record cuts it); a context timed on fewer
    spans than the A/B's decides nothing."""
    speed = {"base": 100.0, "ref": 90.0, "fast": 104.0, "close": 103.8, "thin": 105.0,
             "dip": lambda r, c: 99.0 if (r, c) == (1, 4096) else 106.0}
    pre = {"base": 1000.0, "ref": 1000.0, "fast": 980.0, "close": 990.0, "thin": 960.0, "dip": 1000.0}
    rows = _rows(speed, pre)
    v = {n: ab.verdict(rows, n) for n in ("fast", "close", "thin", "dip")}
    assert [v[n]["adopted"] for n in ("fast", "close", "thin", "dip")] == [True, True, False, False]
    assert not v["thin"]["prefill_floor"] and v["thin"]["decode_gains_all"] and not v["dip"]["decode_gains_all"]
    assert v["fast"]["gain"] == 1.04 and v["fast"]["prefill"] == dict.fromkeys(ab.CONTEXTS, 0.98)
    assert ab.choose(v, {"fast": 100, "close": 200}.get) == "close"         # within 0.003: the larger set
    assert ab.choose(v, {"fast": 200, "close": 100}.get) == "fast"
    assert ab.choose({"thin": v["thin"]}, lambda n: 1) is None
    # Equal-text arms (the `t1` class's k): a geomean of at least 1.01 in every round, no context below 0.97
    # (base's span median: 103.5).
    more = {"sag": lambda r, c: 101.0 if (r, c) == (1, 4096) else 110.0, "low": lambda r, c: 100.0 if (r, c) == (
        1, 4096) else 110.0, "flat": 100.5}
    rows = _rows(speed | more, pre | dict.fromkeys(more, 1000.0))
    assert {n: (ab.verdict(rows, n)["adopted"], ab.verdict(rows, n, geo=True)["adopted"])
            for n in ("fast", "sag", "low", "flat", "thin")} == {
        "fast": (True, True), "sag": (False, True), "low": (False, False), "flat": (True, False),
        "thin": (False, False)}
    # ... on paired values: each span's ratio to base's, the median over spans (spans whose rates spread widely: a
    # ratio of the two arms' medians would read 0.95 here), and ranked by their geomean over the contexts.
    ratios = {"base": lambda c, k: 1.0, "pair": lambda c, k: 0.95 if k in (3, 4) else 1.03,
              "wide": lambda c, k: 1.10 if c == 32768 else 1.02, "even": lambda c, k: 1.03}
    paired = [{"round": rnd, "arm": arm, "results": {f"{c}/{k}": {"decode_tps": (100 + 10 * k) * f(c, k),
                                                                  "prefill_tps": 1000.0}
                                                     for c in ab.CONTEXTS for k in ab.SPANS}}
              for rnd in range(3) for arm, f in ratios.items()]
    v = {n: ab.verdict(paired, n, geo=True) for n in ("pair", "wide", "even")}
    assert v["pair"]["adopted"] and v["pair"]["gain"] == 1.03 and not ab.verdict(paired, "pair")["adopted"]
    assert ab.choose({n: v[n] for n in ("wide", "even")}, lambda n: 1) == "wide"      # geomean 1.046 against 1.03
    skew = {(r, "fast"): 900 + (60 if r == 2 else 0) for r in range(3)}        # the cost: 100 slots; round 2 off by 60
    assert ab.skewed(_rows(speed, pre, slot=skew), "fast") == [2] and ab.skewed(rows, "fast") == []
    layout = {f"gate_up.q{i}_k.1024x2048": {"cache": 1000 + i, "ram": 4096} for i in range(6)}     # > 240 characters
    (log := tmp_path / "r0_base.log").write_text(f"holon: …\nlayout {json.dumps(layout)}\nRESULT {{}}\n")
    assert ab._layout(log) == 6015 and ab._layout(tmp_path / "none.log") is None
    short = rows[0] | {"results": {k: m for k, m in rows[0]["results"].items() if k not in {"1024/3", "1024/7"}}}
    with pytest.raises(SystemExit, match=r"base's \(round, context, spans\) \[\(0, 1024, 6\)\]: fewer than 8"):
        ab.verdict([short, *rows[1:]], "fast")                              # round 0's base: 6 spans at 1K


def _context_line(served: int, ctx: int, full: int = 2) -> str:
    """A worker log's `context:` line (and its clamp line below `ctx`), as the engine prints them."""
    clamp = f"holon: max_model_len {ctx} clamped to {served}, what the state pools hold\n" if served < ctx else ""
    return clamp + (f"holon: context: the state pools hold {served} tokens: {full} of max_seqs 2 sequences at "
                    f"max_model_len {served} at once\n")


@pytest.mark.parametrize("log, why", [
    (_context_line(4096, 4096), None),                                                   # as base's: speed decides
    (_context_line(3000, 4096), "round 0: it serves max_model_len 3000, base 4096"),     # clamped: its arm failed
    (_context_line(4096, 4096).replace("hold 4096", "hold 4000"),                        # pools short, no clamp
     "round 0: its state pools hold 4000 tokens, under the lock's context 4096"),
    (_context_line(4096, 4096, full=1), "round 0: it holds 1 full-length requests at once, base 2"),   # concurrency
    ("holon: …\n", "round 0: its served context was not logged")])
def test_the_context_guard(tmp_path, monkeypatch, log, why):
    """The `t1` class's context guard: a candidate whose engine served a shorter context than base's or fewer
    full-length requests at once, or whose pools hold less than the lock's context, read from each worker's log, is
    held whatever its speed; its arm's failure for that is the guard's, any other failure (or the same one unguarded)
    stops the session."""
    monkeypatch.setattr(ab, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(ab, "own_context", lambda gpu: False)
    (tmp_path / "x.log").write_text(log)
    short = ab._short(ab._context(tmp_path / "x.log"), 4096)                   # its arm failed for the context

    def run(cmd):
        assert cmd[cmd.index("--spans") + 1:cmd.index("--ctx")] == ["0", "54"]           # check 1's spans
        (logs := ab.LOGS / cmd[cmd.index("--name") + 1]).mkdir(parents=True, exist_ok=True)
        rows = _rows({"base": 100.0, "t1-k2": 110.0}, {"base": 1000.0, "t1-k2": 1000.0}, 1)
        (logs / "r0_base.log").write_text(_context_line(4096, 4096))
        (logs / "r0_t1-k2.log").write_text(log)
        rows[1].update({"error": "clamped"} if short else {})
        open(cmd[cmd.index("--out") + 1], "w").write(json.dumps({"rows": rows}))
    arms = [{"name": "base"}, {"name": "t1-k2"}]
    rows = ab.session("tune-k-t1", arms, "m", 0, "qwen4", 4096, tmp_path / "ab", 1, run, guarded=["t1-k2"],
                      spans=(0, 54))
    assert ab.held(rows, "t1-k2", 4096) == why
    assert rows[0]["context"] == {"kv_tokens": 4096, "full": 2, "max_model_len": 4096}
    # Under a derived host budget the session's record writes the served context's figures `<n>` (a clamp is the
    # RAM's); the guard still reads them.
    auto = ab.session("tune-k-t1", arms, "m", 0, "qwen4", 4096, tmp_path / "auto", 1, run, guarded=["t1-k2"],
                      spans=(0, 54), auto_host=1 << 30)
    assert ab.held(auto, "t1-k2", 4096) == why
    written = (tmp_path / "auto" / "tune-k-t1.record.json").read_text()
    assert '"kv_tokens": "<n>"' in written and "3000" not in written and "4000" not in written
    if short:
        with pytest.raises(SystemExit, match=r"arms failed: \['round 0 t1-k2: clamped'\]"):
            ab.session("tune-k-t1", arms, "m", 0, "qwen4", 4096, tmp_path / "ab", 1, run, spans=(0, 54))


def _lock(config: EngineConfig, model_id: str, cls: str = "rtx-a5000/cu130-torch2.11") -> Lock:
    """A lock whose engine table is `config`'s planned settings (as `plans.plan_of` records them)."""
    engine = {f.name: str(v).removeprefix("torch.") if isinstance(v := getattr(config, f.name), torch.dtype) else v
              for f in dataclasses.fields(EngineConfig) if f.name not in plans.NOT_PLANNED and f.name != "source"}
    return Lock(Plan(model_id, cls, "sha256:r", "c1", "none", {"holon": UnitPin("0.0.1", "core")}, {}, engine))


def test_the_draft_ab_candidates_and_rerun(qwen4, tmp_path, monkeypatch, capsys):
    """`tune`'s draft A/B on a fixed-k offload lock: k first (the lock's 2 against the default 2 and 3), then the
    `t1` class's k over it (the adopted 3 against the default 1, 2 and 3, every arm at temperature 1), then the shipped
    file at vocab_min 1 and at its 99.9% cut over the adopted k; every arm the tune's config over the lock (a
    setting given on the command line kept, one not given left to `--auto`), the candidates its options; a slot-skewed
    odd round run again in its own order; the reference lock in its own interpreter and tree and on its own build
    (another build's from the hub cache at its history's revision, identity-checked), else `base`; a table
    `spec.k` skips the k stage; a failed arm, a rerun's too, named; never from a process holding a context, on a card
    of another class (a record's too) or on a corpus of another tokenizer."""
    path, _, source = qwen4
    monkeypatch.setattr(mtp, "VOCABS", tmp_path / "shipped")
    mtp.VOCABS.mkdir()
    name = source.identity().rpartition("@")[0]
    counts = [1000] * 10 + [1] * 5                                            # the 99.9% cut keeps the 10
    data = json.dumps({"model": name, "tokenizer": vocab.tokenizer_digest(source.tokenizer()), "vocab": 1024,
                       "ids": list(range(15)), "counts": counts}, sort_keys=True, separators=(",", ":")).encode()
    sha = hashlib.sha256(data).hexdigest()[:16]
    (mtp.VOCABS / f"{sha}.json").write_bytes(data)
    config = EngineConfig(model=str(path), max_draft_tokens=2, max_model_len=4096,
                          slots={"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k"},
                          plugin_options={"spec.k": "2", "moe.store": "std.moe.offload@1"})
    lock = _lock(config, source.identity())
    written = locks.append(tmp_path / "plans", lock)
    ref = locks.append(tmp_path / "ref", Lock(dataclasses.replace(lock.plan, engine={"max_model_len": 33792})))
    config = dataclasses.replace(config, host_memory=1 << 30, memory_fraction=0.5)    # given; not given
    sessions, runs, greedy = [], [], {"ratio": 1.0, "ids": False}

    def run(cmd):                                     # a session: its arms' rows as offload_ctx would record them
        arms = json.loads(open(cmd[cmd.index("--arms") + 1]).read())
        n = int(cmd[cmd.index("--rounds") + 1])
        runs.append((cmd[cmd.index("--name") + 1], n, [x["name"] for x in arms]))
        assert cmd[cmd.index("--spans") + 1:cmd.index("--ctx")] == [str(i) for i in range(8)]
        speed = {x["name"]: 110.0 if x["name"] in ("k3", "t1-k2", f"vocab-{sha}-1000") else 100.0 for x in arms}
        if "greedy" in cmd[cmd.index("--name") + 1]:                 # k-t1's winner at T = 0: base's text, its speed
            speed = {"base": 100.0, "t1-k2": 100.0 * greedy["ratio"]}
        skew = {(1, "k3"): 800} if len(runs) == 1 else {}                   # k's first session: round 1 skewed
        sessions.append(arms) if n == ab.ROUNDS else None
        rows = _rows(speed, dict.fromkeys(speed, 1000.0), n, skew)
        if greedy["ids"] and "greedy" in cmd[cmd.index("--name") + 1]:
            rows[1]["results"]["4096/3"]["ids"] = [0]                  # round 0's winner parts from base's text
        if "k-t1" in (tag := cmd[cmd.index("--name") + 1]):         # t1-k1's engine clamps its context: it fails
            (logs := ab.LOGS / tag).mkdir(parents=True, exist_ok=True)
            for r in rows:
                held = r["arm"] == "t1-k1"
                (logs / f"r{r['round']}_{r['arm']}.log").write_text(_context_line(3000 if held else 4096, 4096))
                r.update({"error": "max_model_len 4096 clamped to 3000"} if held else {})
        open(cmd[cmd.index("--out") + 1], "w").write(json.dumps({"gpu": "rtx-a5000", "rows": rows}))
    target = source.tokenizer().get_vocab()                               # offload_ctx's tokenizers and GPU class
    bench = argparse.Namespace(TOKENIZERS={"fn": 0, "glm": 0, "qwen4": 0}, LONG={"qwen4-long": "qwen4"},  # fn: uncached
                               tokenizer=lambda n: argparse.Namespace(get_vocab={"qwen4": lambda: target,
                                                                                 "glm": lambda: {"x": 0}}[n]),
                               run=argparse.Namespace(gpu_class=lambda i: "rtx-a5000" if i == 0 else "rtx-5090"))
    monkeypatch.setattr(ab, "_bench", lambda: bench)
    monkeypatch.setattr(cli.platform, "fingerprint", lambda device: argparse.Namespace(gpu="rtx-a5000"))
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, check: run(cmd))
    monkeypatch.setattr(ab, "own_context", lambda gpu: False)
    monkeypatch.setattr(ab, "LOGS", tmp_path / "logs")                 # no worker logs: the scripted rows' slots
    monkeypatch.setattr(cli, "_tree", lambda python: f"tree of {python}")
    a = argparse.Namespace(spec_k=[], spec_k_t1=[], draft_vocab=None, prefill_ref=ref,
                           prefill_ref_python="frozen/python", plans=tmp_path / "plans", from_lock=None,
                           given={"host_memory": 1 << 30},
                           ab_out=tmp_path / "ab", ab_gpu=0, ab_corpus="qwen4", ab_rounds=ab.ROUNDS)
    for bad, refused in (({"ab_gpu": 1}, "GPU 1 .physical. is a rtx-5090, not this tune's rtx-a5000: pass --ab-gpu"),
                         ({"ab_corpus": "glm"}, "--ab-corpus glm: .* pass --ab-corpus qwen4 or qwen4-long"),
                         ({"ab_corpus": "fn"}, "--ab-corpus fn: its tokenizer .* could not be loaded")):
        with pytest.raises(SystemExit, match=refused):
            _draft_ab(argparse.Namespace(**vars(a) | bad), lock, config)
    record, adopted = _draft_ab(a, lock, config)
    assert adopted == {"options": {"spec.k": "3;t1=2", "mtp.vocab": sha, "mtp.vocab_min": "1000"},
                       "max_draft_tokens": 3}
    assert record["k"]["adopted"] == "k3" and record["vocab"]["declined"] == [f"vocab-{sha}-1"]
    assert record["k-t1"]["adopted"] == "t1-k2" and record["k-t1"]["declined"] == ["t1-k1"]
    assert record["k-t1"]["held"] == {"t1-k1": "round 0: it serves max_model_len 3000, base 4096"}
    assert "t1-k1" not in record["k-t1"]["verdicts"]                         # declined whatever its speed
    assert record["prefill_ref"] == {"lock": str(ref), "tree": "tree of frozen/python", "model": source.identity()}
    tag = f"rtx-a5000-{os.getpid()}"
    assert runs == [(f"tune-k-{tag}", 3, ["base", "ref", "k3"]), (f"tune-k-{tag}-r1-0", 1, ["k3", "ref", "base"]),
                    (f"tune-k-t1-{tag}", 3, ["base", "ref", "t1-k1", "t1-k2"]),
                    (f"tune-k-t1-greedy-{tag}", 3, ["base", "t1-k2"]),
                    (f"tune-vocab-{tag}", 3, ["base", "ref", f"vocab-{sha}-1", f"vocab-{sha}-1000"])]
    k, t, g, v = sessions
    assert not any("temperature" in x for x in k + g + v) and {x["temperature"] for x in t} == {1.0}
    assert {x.get("seqs") for x in t + g} == {config.max_seqs} and not any("seqs" in x for x in k + v)
    assert g[1]["flags"] == t[3]["flags"] and record["k-t1"]["greedy"]["verdict"]["gain"] == 1.0
    # The winner's greedy decode under the floor: the lock keeps its spec.k, the record says why; its greedy text
    # parting from base's stops the tune.
    greedy["ratio"] = 0.99
    record, adopted = _draft_ab(a, lock, config)
    assert adopted["options"]["spec.k"] == "3" and record["k-t1"]["adopted"] is None
    assert record["k-t1"]["greedy"]["held"] == "round 0: greedy geomean 0.9900, under the floor 0.9932 by 0.0032"
    assert record["k-t1"]["declined"] == ["t1-k1", "t1-k2"]
    greedy["ids"] = True
    with pytest.raises(SystemExit, match=r"t1-k2's greedy text is not base's at \(round, request\) \[\(0, '4096/3"):
        _draft_ab(a, lock, config)
    greedy.update(ratio=1.0, ids=False)
    assert t[0]["flags"] == k[2]["flags"]                     # over the k adopted: the k a `t1` table keeps
    assert t[3]["flags"] == f"--auto --max-draft-tokens 3 --plugin-options 'spec.k=3;t1=2' --host-memory {1 << 30}"
    assert k[0] == {"name": "base", "engine": "holon", "lock": str(written), "ctx": 4096,
                    "flags": f"--auto --host-memory {1 << 30}"}
    assert k[1] == {"name": "ref", "engine": "holon", "lock": str(ref), "flags": f"--auto --host-memory {1 << 30}",
                    "ctx": 33792, "python": "frozen/python"}
    assert k[2]["flags"] == f"--auto --max-draft-tokens 3 --plugin-options spec.k=3 --host-memory {1 << 30}"
    assert v[0]["flags"] == t[3]["flags"]
    assert v[3]["flags"] == (f"--auto --max-draft-tokens 3 --plugin-options 'spec.k=3;t1=2' mtp.vocab={sha} "
                             f"mtp.vocab_min=1000 --host-memory {1 << 30}")
    # No reference lock: `base` is the floor's; `--spec-k none`: the vocabulary stage alone.
    runs.clear()
    none = {"spec_k": ["none"], "spec_k_t1": ["none"]}
    record, _ = _draft_ab(argparse.Namespace(**vars(a) | none | {"prefill_ref": None}), lock, config)
    assert [r[2] for r in runs] == [["base", f"vocab-{sha}-1", f"vocab-{sha}-1000"]]
    assert record["prefill_ref"] == {"lock": "base", "tree": "tree of None"} and "k" not in record
    # A derived host budget (no --host-memory): every arm gets the same one; the session's files write it as "auto",
    # and every number in a row's kept log lines `<n>` (the RAM tier's fit line names the budget left).
    def logged(cmd):
        run(cmd)
        out = cmd[cmd.index("--out") + 1]
        data = json.loads(open(out).read())
        open(out, "w").write(json.dumps(data | {"rows": [r | {"log": [
            "holon: std.moe.offload: moe.ram=fit: 0.6523 of the experts in RAM (23.40 GiB of 25.10 GiB left)"]}
            for r in data["rows"]]}))
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, check: logged(cmd))
    auto = argparse.Namespace(**vars(a) | {"given": {}, "spec_k": ["none"], "ab_out": tmp_path / "auto"})
    record, _ = _draft_ab(auto, lock, config)
    assert record["k-t1"]["held"] == {"t1-k1": "round <n>: it serves max_model_len <n>, base <n>"}  # (a clamp: RAM's)
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, check: run(cmd))
    assert {x["flags"].split("--host-memory ")[1] for x in sessions[-1]} == {str(1 << 30)}
    files = "".join(f.read_text() for f in (tmp_path / "auto").glob("*.json"))
    assert str(1 << 30) not in files and "--host-memory auto" in files and "25.10" not in files
    assert "3000" not in files                                           # (t1-k1's clamped context)
    assert "moe.ram=fit: <n> of the experts in RAM (<n> GiB of <n> GiB left)" in files
    # A reference lock of another build: its arm loads that build, from the hub cache at its history's revision.
    hub = tmp_path / "hub" / "models--org--tiny"
    (hub / "blobs").mkdir(parents=True)
    for rev, blob in (("new", "a" * 64), ("old", "b" * 64)):                # (a hub file's build: its blob's name)
        (hub / "blobs" / blob).symlink_to(path)
        (hub / "snapshots" / rev).mkdir(parents=True)
        (hub / "snapshots" / rev / path.name).symlink_to(hub / "blobs" / blob)
    old = locks.append(tmp_path / "old", Lock(dataclasses.replace(lock.plan, model_id=f"{name}@{'b' * 16}")))
    tuned = dataclasses.replace(config, model=str(hub / "snapshots" / "new" / path.name))
    other = argparse.Namespace(**vars(a) | none | {"prefill_ref": old})
    for revision, refused in ((None, "records no hub revision .*: give a reference lock of the tuned build"),
                              ("gone", f"`hf download org/tiny {path.name} --revision gone` fetches it"),
                              ("new", f"at revision new .* is org/tiny/{path.stem}@{'a' * 16}")):
        if revision:
            (old.parents[2] / "source.toml").write_text(f'revision = "{revision}"\n')
        with pytest.raises(SystemExit, match=refused):
            _draft_ab(other, lock, tuned)
    (old.parents[2] / "source.toml").write_text('revision = "old"\n')
    monkeypatch.chdir(old.parent)                                         # (a bare lock name: its plans tree found)
    record, _ = _draft_ab(argparse.Namespace(**vars(other) | {"prefill_ref": pathlib.Path(old.name)}), lock, tuned)
    assert sessions[-1][1]["model"] == str(hub / "snapshots" / "old" / path.name)
    assert record["prefill_ref"]["model"] == f"org/tiny/{path.stem}@{'b' * 16}"
    # A per-rows spec.k, in either class: no k stage by default, refused when asked for.
    for spec in ("1:3,64:2", "3;t1=1:2,3:1"):
        table = dataclasses.replace(config, plugin_options=config.plugin_options | {"spec.k": spec})
        for flag, t1 in (("spec_k", False), ("spec_k_t1", True)):
            assert cli._spec_ks(argparse.Namespace(**{flag: []}), table, t1) == []
            assert "per-rows table" in capsys.readouterr().out
            with pytest.raises(SystemExit, match="per-rows table"):
                cli._spec_ks(argparse.Namespace(**{flag: ["3"]}), table, t1)
    # A lock's `t1` table: the k stage keeps it, the k-t1 stage replaces it (its k as the lock's k: none).
    assert [cli._own_ks(x) for x in ("2", "2;t1=1")] == [(2, None), (2, 1)]
    assert [cli._k_option(3, x) for x in (None, 3, 1)] == ["3", "3", "3;t1=1"]
    # A failed arm, in a rerun too, is named; under a derived budget every number in its error, any of which could
    # rebuild the budget, is `<n>`; a process holding a context on the card runs none.
    def failing(cmd, error="out of memory"):
        run(cmd)
        out = cmd[cmd.index("--out") + 1]
        rows = json.loads(open(out).read())["rows"]
        if "-r1-" in cmd[cmd.index("--name") + 1]:
            rows[0] = {"round": 0, "arm": rows[0]["arm"], "error": error}
        open(out, "w").write(json.dumps({"rows": rows}))
    for error, auto_host, said in (
            ("CUDA out of memory: 2.00 GiB", None, "CUDA out of memory: 2.00 GiB"),     # (a budget given: as it is)
            (f"OutOfUnits: host memory 1.000 GiB too small: x (0.500 GiB), 0.250 GiB left. Short by 0.3 GiB at least: "
             f"free that much RAM, or --host-memory {(1 << 30) + 7} or more", 1 << 30,
             "OutOfUnits: host memory <n> GiB too small: x (<n> GiB), <n> GiB left. Short by <n> GiB at least: free "
             "that much RAM, or --host-memory <n> or more"),
            ("holon: host memory: H = 281168 tokens: budget left 3.21 GiB, used since the budget read 0.00 GiB, tier "
             "reserve 1.00 GiB", 1 << 30, "holon: host memory: H = <n> tokens: budget left <n> GiB, used since the "
                                          "budget read <n> GiB, tier reserve <n> GiB")):   # (unitless: H)
        runs.clear()
        with pytest.raises(SystemExit, match=r"tune-k-r1-0: arms failed: \[.round 0 k3: " + re.escape(said)):
            ab.session("tune-k", k, str(path), 0, "qwen4", 4096, tmp_path / "failed", run=lambda cmd, e=error: failing(
                cmd, e), auto_host=auto_host)
        assert said in (tmp_path / "failed" / "tune-k-r1-0.record.json").read_text()
    assert ab.flags(plans.lock_overrides(lock), dataclasses.replace(config, host_memory=0),
                    {"host_memory"}) == "--auto --host-memory 0"     # (a given 0 too: no arm derives beside it)
    with pytest.raises(SystemExit, match="tune-k: the session ran on a rtx-a5000, not this tune's rtx-5090"):
        ab.session("tune-k", k, str(path), 0, "qwen4", 4096, tmp_path / "ab", run=run, cls="rtx-5090")
    monkeypatch.setattr(ab, "own_context", lambda gpu: True)
    with pytest.raises(SystemExit, match="holds a CUDA context"):
        ab.session("tune-k", k, str(path), 0, "qwen4", 4096, tmp_path / "ab", run=failing)


def test_tune_runs_the_draft_ab_before_any_engine(qwen4, tmp_path, monkeypatch, capsys):
    """`tune` runs the draft A/B before it builds an engine, then measures (and tunes) on the drafting adopted;
    `--draft-options` gives that outcome instead (only the A/B's options; KEY= deletes the lock's); `--draft-ab-only`
    stops after it."""
    path, _, source = qwen4
    config = EngineConfig(model=str(path), device="cpu", max_draft_tokens=2,
                          slots={"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k"},
                          plugin_options={"spec.k": "2"})
    lock = locks.append(tmp_path / "plans", _lock(config, source.identity(),
                                                  platform.fingerprint(torch.device("cpu")).cls))
    calls = []

    class Built(Exception):
        pass

    def engine(cfg):
        calls.append(("engine", cfg.plugin_options, cfg.max_draft_tokens))
        raise Built
    monkeypatch.setattr(cli, "Engine", engine)
    monkeypatch.setattr(cli, "_draft_ab", lambda a, start, cfg: calls.append(("ab", cfg.plugin_options)) or (
        {"k": "k3"}, {"options": {"spec.k": "3"}, "max_draft_tokens": 3}))
    tune = ["tune", str(path), "--plans", str(tmp_path / "plans"), "--from", str(lock), "--device", "cpu"]
    with pytest.raises(Built):
        main(tune)
    assert calls == [("ab", {"spec.k": "2"}), ("engine", {"spec.k": "3"}, 3)]
    calls.clear()
    with pytest.raises(Built):
        main([*tune, "--draft-options", "spec.k=4"])
    assert calls == [("engine", {"spec.k": "4"}, 4)]
    calls.clear()
    with pytest.raises(Built):
        main([*tune, "--draft-options", "spec.k=2;t1=4"])              # the most either class drafts
    assert calls == [("engine", {"spec.k": "2;t1=4"}, 4)]
    calls.clear()
    with pytest.raises(Built):
        main([*tune, "--draft-options", "spec.k="])                          # KEY= deletes the lock's
    assert calls == [("engine", {}, 2)]
    with pytest.raises(SystemExit, match="only the draft A/B's options"):
        main([*tune, "--draft-options", "spec.cost=2"])
    calls.clear()
    assert main([*tune, "--draft-ab-only"]) == 0
    assert calls == [("ab", {"spec.k": "2"})] and "--draft-options spec.k=3" in capsys.readouterr().out


HUB = pathlib.Path.home() / ".cache/huggingface/hub"
QWEN4 = sorted(HUB.glob("models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_XL/*-00001-of-00002.gguf"))


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.skipif(not QWEN4 or not torch.cuda.is_available(), reason="needs a GPU and the cached Qwen4-35B-A3B")
def test_the_draft_ab_runs_as_served_on_a_card(tmp_path):
    """D3's A/B as served, on this card's fixed-k Qwen4 lock: one round of its k stage (a k against the lock's), from
    a tune process holding no CUDA context, every arm a fresh process on the card; `base` is the lock with no flag over
    it (`--from`: the config the lock is written from), the candidate the lock with its k. Run alone in its pytest
    process (no other test's context on the card): `CUDA_VISIBLE_DEVICES=<i> python -m pytest -m "model and slow"
    tools/tests/test_draft_vocab.py -k as_served`."""
    root = pathlib.Path(__file__).resolve().parents[2]
    cls = platform.fingerprint(torch.device("cuda")).cls
    for model in QWEN4:                              # the cached build with a lock for this card
        model_id = plans.history_id(root / "plans", resolve_model(PluginSet(discover()), EngineConfig(
            model=str(model)))[0].identity())
        if (start := plans.newest(root / "plans", model_id, cls)) is not None:
            break
    else:
        pytest.skip(f"no Qwen4 lock for {cls}")
    if start.plan.engine["slots"].get("draft_policy") != "std.spec.fixed_k":
        pytest.skip(f"{cls}'s Qwen4 lock is not fixed-k")
    lock = plans.history(root / "plans", model_id, cls)[-1]
    k = 3 if start.plan.engine["plugin_options"].get("spec.k") != "3" else 2
    out = tmp_path / "ab"
    done = subprocess.run([sys.executable, "-m", "holon_tools", "tune", str(model), "--plans", str(root / "plans"),
                           "--from", str(lock), "--spec-k", str(k), "--spec-k-t1", "none", "--draft-vocab",
                           "none", "--draft-ab-only",
                           "--ab-rounds", "1", "--ab-out", str(out), "--json",
                           str(tmp_path / "record.json")], cwd=root, env=os.environ | {"HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0
    record = json.loads((tmp_path / "record.json").read_text())["drafts"]
    assert f"k{k}" in record["k"]["verdicts"] and record["prefill_ref"]["lock"] == "base"
    tag = min(p.name.removesuffix(".record.json") for p in out.glob("tune-k-*.record.json"))   # not a rerun's
    session = json.loads((out / f"{tag}.record.json").read_text())
    arms = {x["name"]: x for x in json.loads((out / f"{tag}.arms.json").read_text())}
    assert arms["base"]["flags"] == "--auto" and arms["base"]["lock"] == str(lock)
    candidate = arms[f"k{k}"]["flags"]
    assert candidate.startswith("--auto") and candidate.endswith(f"--plugin-options spec.k={k}")
    assert all("error" not in r and r["results"] for r in session["rows"])
    if start.plan.engine["plugin_options"].get("moe.store", "").partition("@")[0] == "std.moe.offload":
        assert all(r.get("slots") for r in session["rows"])
