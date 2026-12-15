"""`holon_tools draft-vocab`: a draft vocabulary for `drafters.mtp` (docs/dev/v1-draft-start.md D3) — the tokens the
target emits, counted from its own greedy generations, which the drafter's head drafts over (`mtp.vocab`).

The prompts: the judge's prompt sets by their ids (`SETS`), then D11's natural text (`CORPUS`: those sets' text in
that order, tokenized with the target's own tokenizer) cut into spans of `span` tokens, end to end, less the spans a
measurement keeps out of the count (`exclude`: `bench/offload_ctx.py`'s `requests.json` files, whose timed requests'
spans are left out, each file checked to be of this very token stream: its length and digest). Every fifth prompt
is held out (a 0.2 split): the file counts the others' emissions, and the record says how many of the held-out
emissions the counted set covers (at every count and at the 99.9% cut) and the Good–Turing missing mass (the counted
tokens seen once, over all counted).

The file (`<sha16>.json`, the sha256 of its bytes): the model it was counted on (`<repo>/<file>` without the build),
the tokenizer's digest (`tokenizer_digest`), the vocabulary size and the counted ids, ascending, with their counts.
Coverage and the run's provenance go to the record, not the file. `ship` imports a file into the drafter's
`vocab/`, where `mtp.vocab = "<sha16>"` finds it.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib

import numpy as np
from holon.api import SamplingParams
from holon.core.engine import Engine, EngineConfig
from holon_judge.recording import PromptSet

PROMPTS = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts"
SETS = ("v1-qwen3_5.jsonl", "v1-long.jsonl")
CORPUS = ("v1-long.jsonl", "v1-qwen3_5.jsonl", "v1.jsonl")
HOLDOUT = 5                                    # every fifth prompt held out
CUT = 0.999                                    # D3: the count keeping this share of the counted emissions


def tokenizer_digest(tokenizer) -> str:
    """The tokenizer's vocabulary (token -> id), hashed: two models sharing one have the same digest."""
    vocab = sorted(tokenizer.get_vocab().items(), key=lambda kv: (kv[1], kv[0]))
    return hashlib.sha256(json.dumps(vocab, ensure_ascii=False).encode()).hexdigest()[:16]


def prompts(tokenizer, vocab: int, sets: list[pathlib.Path], corpus: list[pathlib.Path], span: int,
            exclude: list[pathlib.Path] = ()) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """The prompt sets' ids, then the corpus's text as `span`-token spans, end to end, none touching the timed spans
    of an `exclude` file; and those spans, (start, tokens) on the stream, wrapping."""
    out = [p.ids for path in sets for p in PromptSet.load(path).prompts]
    text = "".join(json.loads(line)["text"] for path in corpus for line in path.read_text().splitlines() if line)
    spans = []
    if text:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for path in exclude:
            p = json.loads(path.read_text())
            if (p["corpus_tokens"], p["corpus_sha256"]) != (len(ids), digest):
                raise SystemExit(f"--exclude {path}: its corpus ({p['corpus_tokens']} tokens, sha256 "
                                 f"{p['corpus_sha256'][:16]}) is not this one ({len(ids)}, {digest[:16]}): the spans "
                                 "would not be the measured ones")
            spans += [(r["start"], r["context"]) for r in p["requests"]]
        kept = np.ones(len(ids), dtype=bool)
        for start, n in spans:
            kept[(start + np.arange(n)) % len(ids)] = False
        out += [ids[i:i + span] for i in range(0, len(ids) - span + 1, span) if kept[i:i + span].all()]
    elif exclude:
        raise SystemExit("--exclude: no corpus to exclude spans of (--corpus)")
    if bad := sorted({t for p in out for t in p if not 0 <= t < vocab})[:4]:
        raise SystemExit(f"prompt ids {bad} outside the model's {vocab}-token vocabulary: name prompt sets of its own")
    return out, spans


def cutoff(counts: list[int], share: float = CUT) -> int:
    """The least count such that the tokens counted at least that often hold `share` of the counted emissions."""
    total, held = sum(counts), 0
    for c in sorted(counts, reverse=True):
        held += c
        if held >= share * total:
            return c
    return 1


def count(config: EngineConfig, prompts: list[list[int]], max_tokens: int, chunk: int = 64) -> list[list[int]]:
    """Each prompt's greedy generation of `max_tokens` (`chunk` prompts in flight)."""
    engine = Engine(config)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    out: list[list[int]] = []
    try:
        for at in range(0, len(prompts), chunk):
            rids = [engine.add(p, params) for p in prompts[at:at + chunk]]
            got, pending = {r: [] for r in rids}, set(rids)
            while pending:
                for d in engine.step():
                    got[d.rid].extend(d.token_ids)
                    if d.finish_reason:
                        pending.discard(d.rid)
            out += [got[r] for r in rids]
            print(f"{len(out)}/{len(prompts)} prompts, {sum(map(len, out))} tokens", flush=True)
    finally:
        engine.close()
    return out


def build(model: str, tokenizer: str, vocab: int, outputs: list[list[int]]) -> tuple[bytes, dict]:
    """The file's bytes (counted on the prompts not held out) and the record of its coverage."""
    train = [t for i, o in enumerate(outputs) if i % HOLDOUT != HOLDOUT - 1 for t in o]
    held = [t for i, o in enumerate(outputs) if i % HOLDOUT == HOLDOUT - 1 for t in o]
    counts = collections.Counter(train)
    ids = sorted(counts)
    data = json.dumps({"model": model, "tokenizer": tokenizer, "vocab": vocab, "ids": ids,
                       "counts": [counts[i] for i in ids]}, sort_keys=True, separators=(",", ":")).encode()
    cut = cutoff(list(counts.values()))
    top = {i for i, c in counts.items() if c >= cut}
    record = {"sha16": hashlib.sha256(data).hexdigest()[:16], "model": model, "tokenizer": tokenizer, "vocab": vocab,
              "prompts": len(outputs), "counted": len(train), "held_out": len(held), "ids": len(ids),
              "good_turing_missing_mass": round(sum(c == 1 for c in counts.values()) / max(len(train), 1), 6),
              "coverage_held_out": round(sum(t in counts for t in held) / max(len(held), 1), 6),
              "cut_999": {"vocab_min": cut, "ids": len(top),
                          "coverage_held_out": round(sum(t in top for t in held) / max(len(held), 1), 6)}}
    return data, record


def read(path: pathlib.Path) -> dict:
    """A draft vocabulary file, checked against its name."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()[:16] != path.stem:
        raise SystemExit(f"{path}: not a draft vocabulary (its sha256 is not its name)")
    d = json.loads(data)
    if not {"model", "tokenizer", "vocab", "ids", "counts"} <= d.keys():
        raise SystemExit(f"{path}: not a draft vocabulary (model, tokenizer, vocab, ids, counts)")
    return d


def shipped() -> pathlib.Path:
    """The drafter's directory of draft vocabularies."""
    from holon_plugins.drafters.mtp.plugin import VOCABS

    return VOCABS


def ship(path: pathlib.Path) -> pathlib.Path:
    """Import the file at `path` into the drafter's `vocab/`, the same bytes."""
    read(path)
    out = shipped() / path.name
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(path.read_bytes())
    return out


def matching(model: str, tokenizer: str, vocab: int, name: str | None = None) -> list[tuple[str, dict]]:
    """The shipped files a tune A/Bs: those counted on `model` with this tokenizer and vocabulary size; with `name`
    (a sha16), that file if its tokenizer and size match, whatever model it was counted on (`--draft-vocab`)."""
    directory, out = shipped(), []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        d = read(path)
        if (d["tokenizer"], d["vocab"]) == (tokenizer, vocab) and (path.stem == name if name else d["model"] == model):
            out.append((path.stem, d))
    if name and not out:
        raise SystemExit(f"--draft-vocab {name}: no file of that name in {directory} with this model's tokenizer "
                         f"({tokenizer}) and {vocab} tokens")
    return out
