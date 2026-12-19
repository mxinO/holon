"""Gate 2(e) (docs/dev/v1-qwen4-35b.md acceptance 2(e), D10): Holon against llama.cpp's own logits on the same GGUF.

`llama-perplexity --kl-divergence-base` writes llama.cpp's log-probs over a text this tool lays out (`text`): every
text of two prompt sets (`--sets`; default `v1-qwen3_5` then `v1-long`, §11 row 46; Muse Glimmer's
`v1-muse_glimmer,v1-long-muse_glimmer`, docs/dev/v1-muse-glimmer.md D14), with each document's byte range beside it
(`<text>.json`). llama.cpp tokenizes it with special-token parsing off, so chat markup is plain text; `run` reads the
base's token ids and scores those same ids in Holon (nothing is retokenized), one prefill per chunk of n_ctx,
`prompt_logprobs=256`. A file with `tokenizer.ggml.add_bos_token` (Muse Glimmer's) has llama.cpp tokenize the text
with BOS first and evaluate each chunk with its first id replaced by BOS, storing the original ids
(perplexity.cpp:563-579, 1795-1811): Holon scores the chunks so (`chunk_ids`), chunk 0 checked to start with BOS.

Compared: the second half of each chunk, positions n_ctx/2 … n_ctx − 2 (the base's rows). The golden per position
(`golden`): the top 256 of the base's unclamped entries (a stored code 0 is an entry clamped at max − 16), padded with
log-prob -inf; its tail summed directly over the unclamped entries outside them; the clamped mass reported as a bound,
≤ n_clamped·e^{min_log_prob}; its first id the base's stored argmax, ties to the lower id (llama.cpp's top-1). The KL
is `holon_judge.compare`'s bucketed KL at k = 256: a lower bound of the full KL where no golden id is missing from
Holon's list, an estimate where one is imputed (`missing`). llama.cpp's NLL comes from its own printout, never the
base: per chunk NLL_k = k·av_k − (k − 1)·av_{k−1} from the running means `--ppl-output-type 1` prints (`chunk_nll`),
the reference PPL exp of the final mean. ΔPPL is paired in `compare.py`'s form: Holon's NLL minus llama.cpp's, its SE
across clusters (`clusters`): a chunk of the first set (several texts each) or a document of the second. The printout
resolves chunks only, so each chunk's scored half goes whole to the cluster owning most of it (a split chunk is
reported with its majority share): every cluster is a union of chunks and its paired ΔNLL exact. At `-c 4096
--chunks 16` that gives 13 clusters (Qwen's sets and Muse Glimmer's alike), checked. Bars: KL mean ≤ 0.08, top-1 ≥
88%, |ΔPPL| ≤ max(2%, 0.25% + 2.5 SE).

    python judge/llama_kld.py text --out <kld.txt> [--sets <first>,<second>]
    llama-perplexity -m <...-00001-of-00002.gguf> -f <kld.txt> -c 4096 --chunks 16 \\
        --kl-divergence-base <base.bin> --ppl-output-type 1 [GPU flags] > <ppl.log>
    python judge/llama_kld.py run --model <...-00001-of-00002.gguf> --text <kld.txt> --base <base.bin> \\
        --ppl-log <ppl.log> --holon-flags '<the deployment: all-resident, q8_0 KV>' --out <json> [--plant P]

`--plant` runs Holon under a judge plant (e.g. `gdn_z_heads_untiled`, `shexp_gate_off`: each must fail).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import datetime
import hashlib
import json
import math
import pathlib
import re
import subprocess

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SETS = ("v1-qwen3_5", "v1-long")    # the default; in order, the first clusters by chunk, the second by document
SEP = "\n"                          # after every document
K = 256
BLOCK = 128                         # base rows decoded at once (≈ 1 GB of working tensors at 248,320 entries a row)
BARS = {"kl_mean": 0.08, "top1": 0.88, "dppl": 0.02}   # and |ΔPPL| ≤ 0.25% + 2.5 SE where that is larger
MAGIC = b"_logits_"
CLUSTERS = {(4096, 16): 13}        # the clusters the design's layouts give (-c, --chunks): Qwen's sets and Muse's
# "%8d  %.4lf  %4lf  %4lf": i·n_ctx, the running PPL, mean NLL and its spread (perplexity.cpp:628-633)
LINE = re.compile(r"\s*\d+\s+\d+\.\d+\s+(-?\d+\.\d+)\s+\S+\s*")


def write_text(out: pathlib.Path, sets: tuple[str, ...] = SETS) -> dict:
    """The text llama-perplexity reads (`-f`) and its layout (`<out>.json`): each document's set, id and byte range,
    the `sets` in order."""
    docs, parts, at = [], [], 0
    for name in sets:
        for line in (ROOT / f"judge/prompts/{name}.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                data = (r["text"] + SEP).encode()
                docs.append({"set": name, "id": r["id"], "start": at, "end": at + len(data)})
                parts.append(data)
                at += len(data)
    text = b"".join(parts)
    out.write_bytes(text)
    layout = {"sha256": hashlib.sha256(text).hexdigest(), "docs": docs}
    pathlib.Path(f"{out}.json").write_text(json.dumps(layout, indent=1) + "\n")
    return layout


@dataclasses.dataclass(frozen=True)
class Base:
    """A `--kl-divergence-base` file (perplexity.cpp:455-470, 1686-1720): "_logits_", n_ctx, n_vocab and n_chunk
    (int32), the n_chunk·n_ctx token ids (int32), then per chunk its n_ctx − 1 − n_ctx/2 scored rows of
    nv = 2·⌈n_vocab/2⌉ + 4 uint16: the float32 scale and min_log_prob in the first 4, then a code per entry
    (perplexity.cpp:79-107). Read a chunk at a time: the file is ≈ 1 GB a chunk."""
    path: pathlib.Path
    n_ctx: int
    n_vocab: int
    n_chunk: int
    tokens: np.ndarray

    @property
    def first(self) -> int:
        return self.n_ctx // 2

    @property
    def rows(self) -> int:
        return self.n_ctx - 1 - self.first

    @property
    def nv(self) -> int:
        return 2 * ((self.n_vocab + 1) // 2) + 4

    @classmethod
    def open(cls, path: str | pathlib.Path) -> Base:
        path = pathlib.Path(path)
        with open(path, "rb") as f:
            if f.read(8) != MAGIC:
                raise ValueError(f"{path.name}: not a llama-perplexity log-prob file")
            n_ctx, n_vocab, n_chunk = np.fromfile(f, np.int32, 3).tolist()
            tokens = np.fromfile(f, np.int32, n_ctx * n_chunk)
        base = cls(path, n_ctx, n_vocab, n_chunk, tokens)
        if (size := base._offset(n_chunk)) != path.stat().st_size:
            raise ValueError(f"{path.name}: {path.stat().st_size} bytes, the header says {size}")
        return base

    def _offset(self, chunk: int) -> int:
        return len(MAGIC) + 12 + 4 * self.n_ctx * self.n_chunk + 2 * chunk * self.rows * self.nv

    def chunk(self, c: int) -> np.ndarray:
        """Chunk c's rows, [rows, nv] uint16."""
        return np.fromfile(self.path, np.uint16, self.rows * self.nv, offset=self._offset(c)).reshape(self.rows,
                                                                                                         self.nv)


def golden(rows: np.ndarray, n_vocab: int, targets: torch.Tensor, k: int = K) -> dict[str, torch.Tensor]:
    """The golden of base rows (a log-prob is scale·code + min_log_prob, in float32 as llama.cpp decodes it; code 0:
    clamped): the top k over the unclamped entries, larger code first and ties to the lower id, so the first is the
    base's argmax as llama.cpp takes it (perplexity.cpp:224-240), padded with id -1 and log-prob -inf; the tail, the
    unclamped entries outside them summed directly (1 − Σ cancels to noise at confident rows); per row the clamped
    entries' count and their mass's bound n_clamped·e^{min_log_prob}, and whether the target is clamped."""
    head = torch.from_numpy(np.ascontiguousarray(rows[:, :4]).view(np.float32))
    scale, low = head[:, :1], head[:, 1:2]
    codes = torch.from_numpy(rows[:, 4:4 + n_vocab].astype(np.int64))
    bits = n_vocab.bit_length()
    top = (codes << bits | (1 << bits) - 1 - torch.arange(n_vocab)).topk(k, -1).values
    top_code, top_ids = top >> bits, (1 << bits) - 1 - (top & (1 << bits) - 1)
    real = top_code > 0
    rest = (codes > 0).scatter_(1, top_ids, False)
    lp = scale * codes.float() + low
    n_clamped = (codes == 0).sum(-1)
    return {"ids": torch.where(real, top_ids, -1).int(),
            "lp": torch.where(real, scale * top_code.float() + low, -math.inf),
            "tail_lp": torch.where(rest, lp.double(), -math.inf).logsumexp(-1).float(),
            "clamped": n_clamped, "bound": n_clamped * low[:, 0].double().exp(),
            "target_clamped": codes.gather(1, targets[:, None].long())[:, 0] == 0}


def chunk_nll(log: str) -> list[float]:
    """llama.cpp's mean NLL per chunk, from its `--ppl-output-type 1` printout: running means av_k over k chunks of
    equal size, so NLL_k = k·av_k − (k − 1)·av_{k−1} (6 decimals: ≈ 1.6e-5 nats at 16 chunks)."""
    av = [float(m[1]) for m in map(LINE.fullmatch, log.splitlines()) if m]
    return [k * a - (k - 1) * b for k, (a, b) in enumerate(zip(av, [0.0, *av], strict=False), 1)]


def token_bytes(tokenizer, ids: list[int]) -> dict[int, bytes]:
    """Each id's bytes as llama.cpp detokenizes it: byte-level BPE pieces through GPT-2's byte map, added tokens as
    their text."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    byte = {c: b for b, c in bytes_to_unicode().items()}
    added = tokenizer.added_tokens_decoder
    return {i: added[i].content.encode() if i in added else bytes(byte[c] for c in tokenizer.convert_ids_to_tokens(i))
            for i in ids}


def chunk_ids(base: Base, bos: int | None) -> list[list[int]]:
    """The ids llama.cpp evaluated per chunk: the base's, each chunk's first replaced by `bos` (when the file adds
    BOS, else None), after checking chunk 0 starts with it (llama.cpp tokenized the text with BOS first)."""
    tokens = base.tokens.reshape(base.n_chunk, base.n_ctx).tolist()
    if bos is not None:
        if tokens[0][0] != bos:
            raise ValueError(f"the file adds BOS {bos}, the base's first id is {tokens[0][0]}: another tokenization")
        for ids in tokens:
            ids[0] = bos
    return tokens


def clusters(layout: dict, text: bytes, base: Base, pieces: dict[int, bytes],
             bos: int | None = None) -> tuple[torch.Tensor, list[str], list[dict]]:
    """Each scored position's cluster, the clusters' names and the split chunks. The base's ids, as bytes, must spell
    the start of the text file (the base is of this text; no ids are made here), `bos` as nothing (llama.cpp
    detokenizes a control token to no bytes); a token belongs to the document its first byte lies in, and a position
    to its target's: by chunk in the first set, by document in the second. A chunk's scored half goes whole to the
    cluster most of its positions belong to; a chunk whose positions belong to several is reported with that
    majority's share and the others' counts."""
    spelled = [b"" if t == bos else pieces[t] for t in base.tokens.tolist()]
    joined = b"".join(spelled)
    if not text.startswith(joined):
        at = next((i for i, (x, y) in enumerate(zip(text, joined, strict=False)) if x != y), len(text))
        raise ValueError(f"the base's ids do not spell the text file (from byte {at}): another text or vocabulary")
    starts = np.cumsum([0, *map(len, spelled[:-1])])
    doc = np.searchsorted([d["start"] for d in layout["docs"]], starts, "right") - 1
    index: dict[str, int] = {}
    out, split, first = [], [], layout["docs"][0]["set"]
    for c in range(base.n_chunk):
        docs = [layout["docs"][doc[t]] for t in range(c * base.n_ctx + base.first + 1, (c + 1) * base.n_ctx)]
        counts = collections.Counter(f"{d['set']} chunk {c + 1}" if d["set"] == first else f"{d['set']} {d['id']}"
                                     for d in docs)
        name, n = counts.most_common(1)[0]
        if n < base.rows:
            split.append({"chunk": c + 1, "cluster": name, "share": n / base.rows,
                          "others": {k: v for k, v in counts.items() if k != name}})
        out += [index.setdefault(name, len(index))] * base.rows
    return torch.tensor(out), list(index), split


def run(a) -> dict:
    from holon_judge import planted
    from holon_judge.compare import DPPL_DELTA, DPPL_Z, _summarize, position_rows
    from holon_judge.engine import from_flags, score
    from holon_judge.recording import Prompt, PromptSet, Recording

    base, text = Base.open(a.base), pathlib.Path(a.text).read_bytes()
    layout = json.loads(pathlib.Path(f"{a.text}.json").read_text())
    if hashlib.sha256(text).hexdigest() != layout["sha256"]:
        raise ValueError(f"{a.text}: not the text its layout was written with")
    nll = chunk_nll(pathlib.Path(a.ppl_log).read_text())
    if len(nll) != base.n_chunk:
        raise ValueError(f"{a.ppl_log}: {len(nll)} chunk lines, the base has {base.n_chunk} chunks")
    n_ctx = base.n_ctx
    with planted.PLANTS[a.plant]() if a.plant else contextlib.nullcontext():
        # one prefill per chunk: whole chunks a step, one sequence at a time
        engine = from_flags(a.model, a.holon_flags, {"max_model_len": n_ctx + 1},
                            {"max_step_tokens": n_ctx, "max_seqs": 1})
        try:
            tokenizer = engine.source.tokenizer()
            bos = tokenizer.bos_token_id if engine.source.config().get("add_bos_token", False) else None
            chunks = PromptSet(base.path.name, layout["sha256"], [
                Prompt(f"chunk-{c + 1}", "kld", ids) for c, ids in enumerate(chunk_ids(base, bos))])
            pieces = token_bytes(tokenizer, np.unique(base.tokens).tolist())
            cluster, names, split = clusters(layout, text, base, pieces, bos)
            if CLUSTERS.get((n_ctx, base.n_chunk), len(names)) != len(names):
                raise ValueError(f"{len(names)} clusters, the layout gives {CLUSTERS[(n_ctx, base.n_chunk)]}")
            holon = score(engine, chunks, K)
        finally:
            engine.close()
    parts, extra = [], {"nll": [], "clamped_target": [], "padded": [], "bound": []}
    for c in range(base.n_chunk):
        lo = int(holon.offsets[c]) + base.first           # Holon's rows of positions first … n_ctx − 2
        targets = torch.from_numpy(base.tokens[c * n_ctx + base.first + 1:(c + 1) * n_ctx])
        data = base.chunk(c)
        g = [golden(data[i:i + BLOCK], base.n_vocab, targets[i:i + BLOCK]) for i in range(0, base.rows, BLOCK)]
        g = {key: torch.cat([x[key] for x in g]) for key in g[0]}
        meta, offsets = {"prompts_sha256": layout["sha256"]}, torch.tensor([0, base.rows])
        # the golden's target log-prob: llama.cpp's printed chunk mean (the base's is clamped and quantized)
        gold = Recording(g["ids"], g["lp"], torch.full((base.rows,), -nll[c]), g["tail_lp"], offsets, meta)
        cand = Recording(*(t[lo:lo + base.rows] for t in (holon.topk_ids, holon.topk_lp, holon.target_lp,
                                                           holon.tail_lp)), offsets, meta)
        rows = position_rows(gold, cand)
        rows["seq"] = cluster[c * base.rows:(c + 1) * base.rows]
        parts.append(rows)
        extra["nll"].append(-cand.target_lp.double())
        extra["clamped_target"].append(g["target_clamped"])
        extra["padded"].append(rows["real"] < K)
        extra["bound"].append(g["bound"])
    rows = {key: torch.cat([r[key] for r in parts]) for key in parts[0]}
    extra = {key: torch.cat(v) for key, v in extra.items()}
    m = _summarize(rows)
    dppl_bar = max(BARS["dppl"], DPPL_DELTA + DPPL_Z * m.dppl_se)
    checks = [(m.kl_mean <= BARS["kl_mean"], f"KL mean {m.kl_mean:.4f} > {BARS['kl_mean']}"),
              (m.top1 >= BARS["top1"], f"top-1 {m.top1:.3%} < {BARS['top1']:.0%}"),
              (abs(m.dppl) <= dppl_bar, f"|ΔPPL| {abs(m.dppl):.3%} > {dppl_bar:.3%}")]
    chunk_of = torch.arange(base.n_chunk).repeat_interleave(base.rows)
    per = []
    for j, name in enumerate(names):
        sel = rows["seq"] == j
        h, d = extra["nll"][sel].mean().item(), rows["dnll"][sel].mean().item()
        per.append({"cluster": name, "chunks": sorted({int(c) + 1 for c in chunk_of[sel]}), "n": int(sel.sum()),
                    "kl_mean": rows["kl"][sel].mean().item(), "top1": rows["agree"][sel].double().mean().item(),
                    "nll_holon": h, "nll_llama": h - d, "dnll": d})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    failures = [msg for ok, msg in checks if not ok]
    return {"name": "llama_kld", "date": datetime.date.today().isoformat(), "commit": commit,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "model": pathlib.Path(a.model).name, "base": base.path.name, "flags": a.holon_flags,
            "kv": holon.meta.get("kv"), "plant": a.plant, "n_ctx": n_ctx, "chunks": base.n_chunk, "k": K,
            "positions": m.n, "bars": BARS | {"dppl_bar": dppl_bar},
            "kl_mean": m.kl_mean, "kl_p50": m.kl_p50, "kl_p99": m.kl_p99, "kl_max": m.kl_max, "top1": m.top1,
            "top1_confident": m.top1_confident, "dppl": m.dppl, "dppl_se": m.dppl_se,
            "ppl_llama": math.exp(sum(nll) / len(nll)), "ppl_holon": math.exp(extra["nll"].mean().item()),
            "missing": m.missing, "golden_padded": int(extra["padded"].sum()),
            "clamped_targets": int(extra["clamped_target"].sum()),
            "clamped_mass_bound": {"mean": extra["bound"].mean().item(), "max": extra["bound"].max().item()},
            "n_clusters": len(names), "split_chunks": split, "clusters": per, "failures": failures,
            "pass": not failures}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("text", help="write the text llama-perplexity reads, and its layout")
    t.add_argument("--out", required=True)
    t.add_argument("--sets", default=",".join(SETS), help="the two prompt sets in judge/prompts, in order")
    r = sub.add_parser("run", help="score the base's ids in Holon and compare")
    r.add_argument("--model", required=True)
    r.add_argument("--text", required=True, help="the text `text` wrote (its layout beside it)")
    r.add_argument("--base", required=True, help="llama-perplexity's --kl-divergence-base file")
    r.add_argument("--ppl-log", required=True, help="llama-perplexity's stdout (--ppl-output-type 1)")
    r.add_argument("--holon-flags", default="", help="engine flags (the deployment's)")
    r.add_argument("--plant", help="a judge plant (must fail)")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "text":
        layout = write_text(pathlib.Path(a.out), tuple(a.sets.split(",")))
        print(f"{len(layout['docs'])} documents, sha256 {layout['sha256']}")
        return
    out = run(a)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "clusters"}, indent=1))


if __name__ == "__main__":
    main()
