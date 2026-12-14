"""q8_0 KV at length (docs/dev/v1-long-context.md acceptance 2(b)): the same scored positions behind a growing
context, a candidate engine (the lock's, q8_0 KV, streamed) against the same engine with bf16 KV resident.

Four public documents: this repository's Python files at a pinned public commit (`COMMIT`, `bench/agent_bench.py`'s
long phase's; read with `git archive` from the checkout this file is in, which must have the commit), concatenated
in path order, each after a `# <path>` line; then the `DOCS` longest documents of `judge/prompts/v1-long.jsonl` that
are not recall items (their `text`). Each document's last `positions` tokens are scored, the same ids at every
length, behind exactly L tokens of leading context: the source's tokens before its span for the first; for the
others the document's own text before the span, preceded where that is shorter than L by a span of the source taken
from the source's start, one region per document, regions disjoint from each other and from the first document's
(so no two prompts share leading text and nothing wraps). A longer L extends the leading context at its front.

Both engines score every position (`engine.score`, prompt logprobs top-k, one call per length); the recordings keep
the scored rows only. Per length, pooled over documents and positions, paired per position: KL(reference ‖
candidate) mean, p50, p99 and top-1 agreement (`compare.metrics`). The verdict (2(b)): at every length past the
first, KL mean ≤ max(KL_FLOOR, KL_FACTOR × the first's) and top-1 ≥ the first's − TOP1_DROP.
"""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import subprocess
import tarfile

from .compare import metrics
from .recording import TENSORS, Prompt, PromptSet, Recording

COMMIT = "a748c69c9836bb57e66734e631b6e50ee61aa569"   # public main (Apache-2.0): bench/agent_bench.py's long phase
LENGTHS = (32768, 65536, 131072)
POSITIONS = 512
DOCS = 3                                              # v1-long documents beside the source
KL_FLOOR, KL_FACTOR, TOP1_DROP = 0.02, 1.5, 0.01
REFERENCE = {"plugin_options": {"kv.format": "", "qsa.kv": "device"}}   # bf16 KV (`key=` deletes), resident
ROOT = pathlib.Path(__file__).resolve().parents[2]


def source_text(commit: str = COMMIT) -> str:
    """The repository's `.py` files at `commit`, in path order, each after a `# <path>` line."""
    tar = subprocess.run(["git", "archive", "--format=tar", commit], cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        files = sorted((m for m in t.getmembers() if m.isfile() and m.name.endswith(".py")), key=lambda m: m.name)
        return "".join(f"# {m.name}\n{t.extractfile(m).read().decode()}\n" for m in files)


def documents(tokenizer, prompts: str | pathlib.Path, longest: int, positions: int) -> list[dict]:
    """Per document: its name, its `longest` tokens of leading context and its `positions` scored tokens."""
    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    src = encode(source_text())
    if len(src) < longest + positions:
        raise ValueError(f"the source has {len(src)} tokens, fewer than {longest + positions}")
    docs = [{"name": f"source@{COMMIT[:8]}", "lead": src[-positions - longest:-positions], "span": src[-positions:],
             "own": longest, "filler": None}]
    rows = [json.loads(line) for line in pathlib.Path(prompts).read_text().splitlines() if line.strip()]
    at = 0
    for r in sorted((r for r in rows if r["category"] != "recall"), key=lambda r: -r["n_tokens"])[:DOCS]:
        ids = encode(r["text"])
        own, span = ids[:-positions][-longest:], ids[-positions:]
        need = longest - len(own)
        if at + need > len(src) - positions - longest:          # would reach the first document's region
            raise ValueError(f"the source's {len(src)} tokens cannot fill every document's context disjointly")
        docs.append({"name": r["id"], "lead": src[at:at + need] + own, "span": span, "own": len(own),
                     "filler": [at, at + need] if need else None})
        at += need
    return docs


def prompt_set(docs: list[dict], lengths: list[int]) -> PromptSet:
    """One prompt per (length, document), lengths outermost; a prompt's category is its length."""
    prompts = [Prompt(f"{d['name']}@{n}", str(n), d["lead"][len(d["lead"]) - n:] + d["span"])
               for n in lengths for d in docs]
    digest = hashlib.sha256(json.dumps([[p.id, p.ids] for p in prompts]).encode()).hexdigest()
    return PromptSet("kv-length", digest, prompts)


def record(engine, prompts: PromptSet, positions: int, k: int) -> tuple[Recording, dict]:
    """The engine's recording of every prompt's last `positions` rows (one `score` call per length), and the meta of
    the last call with the calls' summed wall time."""
    from .engine import score

    rows, meta, wall = [], {}, 0.0
    for cat in dict.fromkeys(p.category for p in prompts.prompts):
        part = PromptSet(prompts.name, prompts.sha256, [p for p in prompts.prompts if p.category == cat])
        rec = score(engine, part, k)
        for hi in rec.offsets[1:].tolist():
            rows.append(tuple(getattr(rec, name)[hi - positions:hi] for name in TENSORS[:4]))
        meta, wall = rec.meta, wall + rec.meta["wall_s"]
        print(f"scored {cat}: {rec.meta['wall_s']} s", flush=True)
    keep = {k: v for k, v in meta.items() if k not in ("seq_ids", "categories", "wall_s", "n_positions")}
    return Recording.from_rows(rows, prompts.meta() | {"positions": positions}), keep | {"wall_s": round(wall, 2)}


def judge(reference: Recording, candidate: Recording, lengths: list[int]) -> dict:
    """Per length the paired metrics, its bounds (every length past the first) and the verdict."""
    _, by_length = metrics(reference, candidate)
    first = by_length[str(lengths[0])]
    out, passed = {}, True
    for n in lengths:
        m = by_length[str(n)]
        row = {k: getattr(m, k) for k in ("n", "kl_mean", "kl_p50", "kl_p99", "kl_max", "top1", "top1_confident",
                                          "missing")}
        if n != lengths[0]:
            row["kl_mean_max"] = max(KL_FLOOR, KL_FACTOR * first.kl_mean)
            row["top1_min"] = first.top1 - TOP1_DROP
            row["passed"] = m.kl_mean <= row["kl_mean_max"] and m.top1 >= row["top1_min"]
            passed &= row["passed"]
        out[str(n)] = row
    return {"by_length": out, "passed": passed}


def table(report: dict) -> str:
    lines = [f"{'context':>8s} {'n':>6s} {'KL mean':>9s} {'KL p50':>9s} {'KL p99':>9s} {'top-1':>8s} "
             f"{'≤ KL mean':>9s} {'≥ top-1':>8s}  verdict"]
    for n, r in report["by_length"].items():
        bound = (f"{r['kl_mean_max']:9.2e} {r['top1_min']:8.3%}  {'pass' if r['passed'] else 'FAIL'}"
                 if "passed" in r else f"{'':9s} {'':8s}  (base)")
        lines.append(f"{n:>8s} {r['n']:6d} {r['kl_mean']:9.2e} {r['kl_p50']:9.2e} {r['kl_p99']:9.2e} "
                     f"{r['top1']:8.3%} {bound}")
    lines.append(f"2(b): {'pass' if report['passed'] else 'FAIL'}")
    return "\n".join(lines)

