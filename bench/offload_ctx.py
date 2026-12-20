"""Batch-1 decode and prefill at fixed contexts, for the expert-offload comparisons (docs/dev/v1-offload.md acceptance
3,
D14; docs/dev/v1-flash-next.md D11): every arm loads in a fresh process, runs one untimed warm-up request, then for each
context C its requests of a C-token prompt generating 256 tokens, greedy, ignore_eos. Prefill tok/s = C / prompt
time; decode tok/s = (tokens - 1) / (last token - first token). Prompts are spans of natural text, the same ids for
every engine and round, so an expert cache sees real routing and no prefix cache can reuse one prompt for another:
- `--corpus v1` (X): the judge prompt set's token ids, concatenated and cut at fixed, distinct offsets (wrapping),
  one request per context;
- `--corpus fn` (FN, D11) / `glm` (GLM, docs/dev/v1-glm.md D11) / `qwen4` (docs/dev/v1-qwen4-35b.md §8): the text of
  v1-long, v1-qwen3_5 and v1, concatenated in that order and tokenized with Qwen3.8-Flash-Next's / GLM-5.3-Flash's /
  Qwen4-35B-A3B's tokenizer (N tokens); context C (index c in
  `--contexts`) has the candidate starts (k * (N // 6) + c * (N // 18)) mod N, k = 0..5, a start inside the warm-up
  span (the corpus's last 2,048 tokens) moved past it, and `--spans` picks the candidates timed (default the first 3);
  the warm-up is that span and its first 1,024 tokens again, so its reply copies on (a lookup drafter's wide verify
  steps past Qwen4's 2,051-token dense attention limit are captured as graphs before the timing, as narrow ones are);
- `--corpus qwen4-long` (docs/dev/v1-long-context.md acceptance 3: contexts to 256K, which wrap the 189,707-token
  `qwen4` corpus): English prose in the public domain, PG-19's test books (Project Gutenberg texts; the dataset,
  Apache-2.0, fetched by `PG19`'s pinned revision into the Hugging Face cache and checked by its sha256), in the
  file's order, each tokenized with Qwen4's tokenizer, concatenated and cut at 2^21 tokens; its spans are laid end
  to end from token 0 (each context's `--spans` candidates in turn; with `--shared-prefix`, each prefix with its
  prime's tokens and tails), so no span wraps or overlaps another (the plan stops if they do not fit before the
  warm-up span, which is the `qwen4` corpus's: the last 2,048 tokens and their first 1,024 again).
The orchestrator writes the warm-up and the timed requests' ids to `requests.json`; workers read only that file (a
plan from `--requests` may give a request its own token count, `output`: e.g. `edit_trace.py`'s, each reply's length).

Engines: `llama` = llama-server (`--server`; its own `timings`: prompt_ms, and predicted_ms over the tokens after the
first); `freetoken` = FreeToken's offline `LLM` in its own venv (`--python`), timed in process as each token reaches the
frontend; `strata` = Strata's engine (`--strata`) in its `--serve` mode with raw token ids on stdin, timed in this
client as each verify window's tokens reach stdout (`--eos-ids 999999`, an id outside the vocabulary, so a request ends
only at its length; as served: its prompt cache at the engine's serve default, so a cold request's 0 reused tokens is
checked, not forced; `--strata-native` a trunk view read in place of the model, e.g. Qwen4's `trunk40.gguf`, and
`--strata-ple` the PLE table's file when it is not the model's second shard); `maya` = Project Maya's engine
(`--maya`, GLM-5.3-Flash) in its `--serve` mode, the same raw-id protocol as Strata's (`--eos-ids 2147483647`, an id
no request produces; `DONE`'s `reused` must be 0); `holon` = Holon's `Engine`
in process (`--holon-python`), stamped as each token reaches the host, configured as served (the prefix cache as its
lock or `holon serve` sets it: on; no request may reuse another's tokens, checked, not forced; off only for a prefill
pass, `--prompt-repeats`, whose repeats would reuse themselves), at `--seqs` sequences (default 1; a lock's own
`max_seqs` keeps its verify envelope, hence its expert cache), its stamps recorded: `compare`
pairs two Holon arms over the tokens both emitted alike (greedy outputs of two drafters may part where a verify
width's last bits move an argmax). An arm's flags are the engine's
own command-line flags (FreeToken's parsed by its `parse_args`, so its CLI defaults apply; Holon's by `holon serve`'s,
with `--auto` the values `holon serve` derives where no flag gives them: the host budget, the GPU slack, a tier fitted
to the RAM, though no pin lock; without it the engine's own defaults), an arm's `env` its environment, its `python` the
interpreter its worker runs in (e.g. a Holon arm on another checkout's venv, for an A/B against `main`; a Holon row
records the commit of the `holon` it imported), its `model` the checkpoint it loads in place of `--model` (another
build of the model, e.g. the lock's own beside a newer one, in one session), and its `wrap`
a command prefix for the server (Holon's: the worker). Arms are interleaved: every round runs each arm once, in reverse
order on odd rounds, each after checking that the GPU is idle; peak VRAM is sampled with nvidia-smi. An arm's
`ctx` and `seqs` override `--ctx` and `--seqs` for it (one session may hold two locks at two contexts); a Holon arm's
`temperature` samples its every request (the warm-up's too) at that temperature, seeded by the crc32 of the request's
key, so arms whose verify widths give the same bits draw the same text (docs/dev/v1-per-temp-k.md §2); a Holon arm's
`lock` starts it from that lock's engine table (its drafters' heads from `holon serve`'s cache), its flags over it, as
judge's `bounded --lock` does (`--auto` still adds what `holon serve` derives). Every row records the context the engine
serves (`max_model_len`); below the one asked for (a `--auto` arm's start clamps it to what fits) the arm fails
unless it sets `allow_clamp`.

`--shared-prefix` (docs/dev/v1-long-context.md acceptance 3's decode; Holon and Strata only): per context C, one
untimed request primes the C-token prefix (C + 2 tokens, 16 generated: Strata pins a prefix only inside a longer
prompt, and Holon's `prompt_end` checkpoint of a recurrent state lands on the prefix's end), then `--tails` timed
requests, each the prefix and a distinct 1,024-token tail (the corpus after the prime's tokens, end to end), 256
tokens. Prefix caches
are on: Holon's prefix cache, Strata's `--prompt-cache 6` with `pin=C` on each request (the pinned checkpoint at C
is never evicted and no branch is parked). Every timed request must reuse its prefix, rounded down to the engine's
block (Holon's prefix index block; Strata's pin is exact), as its own count says (`reused`: Holon's first token's
`cached_tokens`, Strata's `DONE`), else the arm fails. Without it, no request may reuse a token.

    python bench/offload_ctx.py run --name <name> --gpu 0 --model <file.gguf> --arms arms.json --rounds 3 \\
        [--contexts 1024 4096 32768] [--ctx 33792] [--corpus v1|fn|glm|qwen4] [--spans 0 1 2] \\
        [--shared-prefix [--tails 8]] [--server <llama-server>] [--python <freetoken venv python>] \\
        [--strata <strata engine>] [--strata-native <trunk view>] [--strata-ple <PLE shard>] \\
        [--holon-python <python>] [--seqs <max_seqs>]
    python bench/offload_ctx.py compare --raw bench/.out/<name>/raw.jsonl --base <arm> --arm <arm>
    python bench/offload_ctx.py worker --engine llama --server <llama-server> --model <file.gguf> --flags '-cmoe' \\
        --requests <requests.json>

arms.json: [{"name": "cache47", "engine": "llama", "flags": "-cmoe --moe-cache-mib 7900"},
            {"name": "strata", "engine": "strata", "flags": "--pack <dir> --kv fp16", "env": {"STRATA_X": "0"}},
            {"name": "new", "engine": "holon", "lock": "<n.lock>", "flags": "--auto", "ctx": 131072, "seqs": 4}, ...]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gc
import hashlib
import http.client as client
import json
import os
import pathlib
import re
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import zlib

import run  # bench/run.py: record helpers (stdlib only)
import workloads

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS = ROOT / "judge" / "prompts" / "v1.jsonl"
WARMUP = (0, 512, 64)                                   # offset, prompt tokens, output tokens
OFFSETS = {1024: 4096, 4096: 8192, 32768: 20000}         # distinct starts: no prompt is a prefix of another
OUTPUT = 256
# D11's corpus (docs/dev/v1-flash-next.md): these prompt sets' text, in this order, in Qwen3.8-Flash-Next's tokenizer
FN_SETS = ("v1-long.jsonl", "v1-qwen3_5.jsonl", "v1.jsonl")
# (repo, revision, file); Qwen4's GGUF tokenizer (pre `qwen4`: no normalizer, ignore_merges) is the repo's
# tokenizer-compat/ one, not its primary (tiktoken) tokenizer
FN_TOKENIZER = ("Qwen/Qwen3.8-Flash-Next", "de4b8e4d43b917e7706784d8bb445c9af86a3540", "tokenizer.json")
TOKENIZERS = {"fn": FN_TOKENIZER,
              "glm": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", "tokenizer.json"),
              "qwen4": ("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920",
                        "tokenizer-compat/tokenizer.json")}
# PG-19's test books: (dataset, revision, file, sha256)
PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc")
LONG = {"qwen4-long": "qwen4"}                          # a long corpus: its tokenizer
LONG_TOKENS = 1 << 21
FN_WARMUP = 2048                                        # the warm-up span: the corpus's last 2,048 tokens
STRATA_NO_EOS = 999999                                  # an id outside the vocabulary: Strata's ignore-EOS
MAYA_NO_EOS = 2147483647                                # Maya accepts any id in [0, 2^31 - 1] (generate.cpp:524-543)
TAIL = 1024                                             # --shared-prefix: a timed request's tokens after its prefix
PRIME = (2, 16)                                         # its prime: tokens after the prefix, output tokens
# log lines kept in the record: what each engine resolved (placement, cache size, strategy, hit rates)
KEEP = re.compile(r"(?i)moe.cache|moe strateg|auto-selected|offloaded \d+/\d+ layers|fit|n_cpu_moe|model buffer size|"
                  r"kv.?cache size|slots|hit rate|load_mode|expert|glm stat|glm fast|cpu lane|ram tier|^layout")


def prompt(corpus: list[int], context: int) -> list[int]:
    start = OFFSETS.get(context, 0)
    return [corpus[(start + i) % len(corpus)] for i in range(context)]


def span(corpus: list[int], start: int, n: int) -> list[int]:
    return [corpus[(start + i) % len(corpus)] for i in range(n)]


def tokenizer(name: str):
    from tokenizers import Tokenizer
    repo, rev, file = TOKENIZERS[name]
    hub = pathlib.Path(os.environ.get("HF_HUB_CACHE") or pathlib.Path(os.environ.get("HF_HOME") or
                                                                       "~/.cache/huggingface").expanduser() / "hub")
    return Tokenizer.from_file(str(hub / f"models--{repo.replace('/', '--')}" / "snapshots" / rev / file))


def fn_corpus(name: str = "fn") -> list[int]:
    """D11's corpus: the prompt sets' text concatenated and tokenized with the model's tokenizer (special tokens kept
    as the template wrote them)."""
    text = "".join(json.loads(line)["text"] for name in FN_SETS
                   for line in (ROOT / "judge" / "prompts" / name).read_text().splitlines() if line)
    return tokenizer(name).encode(text, add_special_tokens=False).ids


def long_corpus(name: str) -> list[int]:
    """PG-19's test books in the file's order, each tokenized, concatenated, the first LONG_TOKENS."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, rev, file, digest = PG19
    path = hf_hub_download(repo, file, repo_type="dataset", revision=rev)
    if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{path}: not the pinned file (sha256 {digest})")
    tok, ids = tokenizer(LONG[name]), []
    for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
        ids += tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= LONG_TOKENS:
            return ids[:LONG_TOKENS]
    raise SystemExit(f"PG-19's test books hold {len(ids)} tokens, under {LONG_TOKENS}")


def packed(contexts: list[int], count: int, length, room: int) -> dict[int, list[int]]:
    """Each context's `count` starts, spans of `length(C)` tokens laid end to end from token 0, all before `room`."""
    out, at = {}, 0
    for c in contexts:
        out[c] = [at + k * length(c) for k in range(count)]
        at += count * length(c)
    if at > room:
        raise SystemExit(f"the spans take {at} tokens, the corpus holds {room} before its warm-up span")
    return out


def fn_starts(n: int, contexts: list[int], count: int = 6) -> dict[int, list[int]]:
    """Each context's `count` candidate starts (D11: six, each a sixth of the corpus apart; past six, the midpoints
    between them), none inside the warm-up span [n - FN_WARMUP, n)."""
    out = {}
    for c, context in enumerate(contexts):
        starts = [(k % 6 * (n // 6) + k // 6 * (n // 12) + c * (n // 18)) % n for k in range(count)]
        out[context] = [0 if o >= n - FN_WARMUP else o for o in starts]
    return out


def plan(a: argparse.Namespace) -> dict:
    """The warm-up request and the timed ones (key "C" or "C/k" for candidate k) with their ids, for requests.json."""
    if a.corpus == "v1":
        corpus = workloads.corpus(CORPUS)
        off, p, n = WARMUP
        warm = {"ids": span(corpus, off, p), "output": n}
        reqs = [{"key": str(c), "context": c, "start": OFFSETS.get(c, 0), "ids": prompt(corpus, c)}
                for c in a.contexts]
        starts = {c: [OFFSETS.get(c, 0)] for c in a.contexts}
    else:
        corpus = long_corpus(a.corpus) if a.corpus in LONG else fn_corpus(a.corpus)
        tail = corpus[-FN_WARMUP:]
        warm = {"ids": tail + tail[:1024], "output": 64}     # its first half again: the reply copies on
        if a.corpus in LONG:                 # spans end to end: none wraps or overlaps another
            starts = packed(a.contexts, 1 if a.shared_prefix else max(a.spans) + 1,
                            (lambda c: c + PRIME[0] + a.tails * TAIL) if a.shared_prefix else (lambda c: c),
                            len(corpus) - FN_WARMUP)
        else:
            starts = fn_starts(len(corpus), a.contexts, max(6, max(a.spans) + 1))
        reqs = [{"key": f"{c}/{k}", "context": c, "start": starts[c][k], "ids": span(corpus, starts[c][k], c)}
                for c in a.contexts for k in ([] if a.shared_prefix else a.spans)]
    if a.shared_prefix:                     # the context's first start: its prefix, primed, then the tails after it
        reqs = []
        for c in a.contexts:
            s = starts[c][0]
            head = {"context": c, "start": s, "prefix": c}
            reqs += [head | {"key": f"{c}/prime", "prime": True, "output": PRIME[1],
                             "ids": span(corpus, s, c + PRIME[0])}]
            reqs += [head | {"key": f"{c}/{k}", "ids": span(corpus, s, c) + span(corpus, s + c + PRIME[0] + k * TAIL,
                                                                                    TAIL)} for k in range(a.tails)]
    digest = hashlib.sha256(json.dumps(corpus).encode()).hexdigest()
    return {"corpus": a.corpus, "corpus_tokens": len(corpus), "corpus_sha256": digest, "warmup": warm,
            "requests": reqs}


def requests(a: argparse.Namespace, corpus: list[int] | None = None) -> tuple[dict, list[dict]]:
    """A worker's warm-up and timed requests: `--requests`' file, else (callers without one) the v1 offsets."""
    if getattr(a, "requests", None):
        p = json.loads(pathlib.Path(a.requests).read_text())
        return p["warmup"], p["requests"]
    off, p, n = WARMUP
    return ({"ids": span(corpus, off, p), "output": n},
            [{"key": str(c), "ids": prompt(corpus, c)} for c in a.contexts])


def timed(reqs: list[dict], request, block: int = 1) -> dict:
    """Each request's result (floats rounded), in order: a shared prefix's prime untimed, each timed request after it
    having reused its prefix down to the engine's `block` (else the arm stops here); without one, none reused."""
    out = {}
    for r in reqs:
        res = {k: round(v, 4) if isinstance(v, float) else v for k, v in request(r).items()}
        need = r.get("prefix", 0) // block * block
        if not r.get("prime") and (res["reused"] < need if "prefix" in r else res["reused"]):
            raise RuntimeError(f"request {r['key']}: {res['reused']} tokens reused, " + (
                f"under its prefix's {need}: the prefix cache missed" if "prefix" in r else "a cold request's"))
        if not r.get("prime"):
            out[r["key"]] = res
    return out


def fitted(ctx: int, a: argparse.Namespace) -> int:
    """The context the engine serves: below the one asked for, the arm stops unless it allows the clamp."""
    if ctx < a.ctx and not a.allow_clamp:
        raise SystemExit(f"max_model_len {a.ctx} clamped to {ctx} (an arm's allow_clamp accepts it)")
    return ctx


# ---- workers: one arm, one process; print one JSON line ----

def llama_worker(a: argparse.Namespace, corpus: list[int]) -> dict:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    cmd = [*shlex.split(a.wrap), a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(port), "-np", "1",
           "-c", str(a.ctx), *shlex.split(a.flags)]
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

    def post(path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = client.HTTPConnection("127.0.0.1", port, timeout=3600)
        conn.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    try:
        deadline = time.monotonic() + 1200
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"llama-server exited with {server.returncode}")
            try:
                if post("/health")[0] == 200:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("llama-server not ready")
            time.sleep(1)

        def request(ids: list[int], n: int) -> dict:
            status, r = post("/completion", {"prompt": ids, "n_predict": n, "temperature": 0.0, "top_k": 1,
                                             "ignore_eos": True, "cache_prompt": False, "stream": False})
            if status != 200:
                raise RuntimeError(f"/completion {status}: {r}")
            t = r["timings"]
            assert t["prompt_n"] == len(ids) and t["predicted_n"] == n, t
            return {"prefill_tps": len(ids) / t["prompt_ms"] * 1e3, "decode_tps": (n - 1) / t["predicted_ms"] * 1e3}

        warm, reqs = requests(a, corpus)
        request(warm["ids"], warm["output"])
        results = {r["key"]: {k: round(v, 3) for k, v in request(r["ids"], r.get("output", OUTPUT)).items()}
                   for r in reqs}
    finally:
        server.send_signal(2)                           # SIGINT: a clean exit logs the MoE cache's hit rates
        try:
            server.wait(900 if a.wrap else 120)            # nsys writes its report on exit
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        if a.log:
            log.close()
    return {"results": results}


def freetoken_worker(a: argparse.Namespace, corpus: list[int]) -> dict:
    import dataclasses

    import torch
    from freetoken.core import SamplingParams
    from freetoken.llm import LLM
    from freetoken.message import DetokenizeMsg
    from freetoken.scheduler import SchedulerConfig
    from freetoken.server.args import parse_args

    cfg, _ = parse_args(["--model-path", a.model, "--max-seq-len-override", str(a.ctx), *shlex.split(a.flags)])
    own = ("model_path", "tp_info", "dtype", "offline_mode", "_unique_suffix")
    kwargs = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(SchedulerConfig) if f.name not in own}

    class Timed(LLM):
        stamps: list[float] = []

        def offline_send_result(self, reply):
            now = time.perf_counter()
            self.stamps += [now for m in reply if isinstance(m, DetokenizeMsg)]
            super().offline_send_result(reply)

    llm = Timed(a.model, dtype=cfg.dtype, **kwargs)

    def request(ids: list[int], n: int) -> dict:
        llm.stamps = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate([ids], SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True))
        s = llm.stamps
        assert len(s) == n, (len(s), n)
        return {"prefill_tps": len(ids) / (s[0] - t0), "decode_tps": (n - 1) / (s[-1] - s[0])}

    warm, reqs = requests(a, corpus)
    request(warm["ids"], warm["output"])
    return {"results": {r["key"]: {k: round(v, 3) for k, v in request(r["ids"], r.get("output", OUTPUT)).items()}
                        for r in reqs}}


def strata_worker(a: argparse.Namespace, corpus: list[int] | None) -> dict:
    """Strata's engine in `--serve` mode: `GEN <n> <ids>` on stdin; `T <id>` per token (flushed per verify window),
    then `DONE <generated> <prompt> <prompt_ms> <decode_ms> <reason> <accepted> <offered> <reused> <hits> <lookups>
    <RAM blobs> <file blobs> <file MB> <prompt read> <offloaded> ...` on stdout (St generate.cpp:10635-10732,
    12936-12942). The PLE shard is `--strata-ple`, else the model's second; a trunk view (`--strata-native`) is also
    the dense weights' file (St QWEN4_35B.md:55-56: the PLE file is refused otherwise)."""
    native = a.strata_native or a.model
    ple = a.strata_ple or a.model.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    dense = ["--native-dense-gguf", native] if native != a.model else []
    warm, reqs = requests(a, corpus)
    # As served: the prompt cache at the serve default (6, St generate.cpp:632) on a cold plan; a shared-prefix plan
    # names 6, as pin=N needs 3 or more (St generate.cpp:22231)
    cache = ["--prompt-cache", "6"] if any("prefix" in r for r in reqs) else []
    cmd = [*shlex.split(a.wrap), a.server, "--serve", "--native", native, *dense, "--ple-gguf", ple, "--max-context",
           str(a.ctx), "--eos-ids", str(STRATA_NO_EOS), *cache, *shlex.split(a.flags)]
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    engine = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    info = {}
    try:
        for line in engine.stdout:
            if line.startswith("INFO "):
                info = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"strata exited with {engine.wait()} before READY")
        ctx = fitted(int(info.get("context", a.ctx)), a)

        def request(ids: list[int], n: int, pin: int = 0) -> dict:
            t0 = time.perf_counter()
            engine.stdin.write(f"GEN {n} {f'pin={pin} ' if pin else ''}{','.join(map(str, ids))}\n")
            engine.stdin.flush()
            stamps = []
            for line in engine.stdout:
                now = time.perf_counter()
                if line.startswith("T "):
                    stamps.append(now)
                elif line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                elif line.startswith("DONE "):
                    f = line.split()
                    break
            else:
                raise RuntimeError(f"strata exited with {engine.wait()} during a request")
            gen, acc, off = int(f[1]), int(f[6]), int(f[7])
            offloaded = int(f[15]) if len(f) > 15 else 0
            assert len(stamps) == gen == n and f[5] == "length", (len(stamps), f[:6])
            return {"prefill_tps": len(ids) / (stamps[0] - t0), "decode_tps": (n - 1) / (stamps[-1] - stamps[0]),
                    "reused": int(f[8]), "hit_rate": int(f[9]) / max(int(f[10]), 1),
                    # Strata's own rate leaves out the misses the GPU read over PCIe (`offloaded`, St #588); over
                    # every routed expert, as Holon counts: hits / (lookups + offloaded)
                    "hit_rate_all": int(f[9]) / max(int(f[10]) + offloaded, 1),
                    "pcie_share": offloaded / max(int(f[10]) + offloaded, 1),
                    "drafts_accepted": acc, "drafts_offered": off, "tokens_per_pass": gen / max(gen - acc, 1),
                    "engine_prompt_ms": float(f[3]), "engine_decode_ms": float(f[4])}

        request(warm["ids"], warm["output"])
        results = timed(reqs, lambda r: request(r["ids"], r.get("output", OUTPUT), r.get("prefix", 0)))
    finally:
        try:
            engine.stdin.write("QUIT\n")
            engine.stdin.flush()
            engine.wait(120)
        except (OSError, subprocess.TimeoutExpired):
            engine.kill()
            engine.wait()
        if a.log:
            log.close()
    keep = ("context", "expert_slots", "expert_cache_mib", "spec", "mtp_max", "pcie_frac", "spec_min_p", "engine")
    return {"results": results, "max_model_len": ctx, "info": {k: info[k] for k in keep if k in info}}


def maya_worker(a: argparse.Namespace, corpus: list[int] | None) -> dict:
    """Project Maya's engine (v1.1.27) in `--serve` mode: `READY <ctx> ...`, then `GEN <n> temperature=0 <ids>` on
    stdin; `T <id>` per token, then `DONE <produced> <prompt_n> <prompt_ms> <decode_ms> <finish> <draft_hits>
    <draft_steps> <reused> <hits> <lookups>` (My generate.cpp:2063, 2213-2222, 3893-3894, 7005-7041). Its pack is in
    the arm's flags (`--glm-pack <dir>`); `--kv-resident` equal to the context keeps a 32K configuration unstreamed
    (docs/dev/v1-glm.md D11). The engine's `glm stat:` stderr lines (decode hit rate, RAM fetches, disk reads, CPU lane,
    pool and RAM tier use) go to the server log, one after each request (the warm-up's first); each timed request's
    is kept in its row (`stat`: per decode token, as the engine counts them)."""
    cmd = [*shlex.split(a.wrap), a.server, "--serve", "--max-context", str(a.ctx), "--kv-resident", str(a.ctx),
           "--eos-ids", str(MAYA_NO_EOS), *shlex.split(a.flags)]
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    engine = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    try:
        for line in engine.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"maya exited with {engine.wait()} before READY")

        def request(ids: list[int], n: int) -> dict:
            t0 = time.perf_counter()
            engine.stdin.write(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n")
            engine.stdin.flush()
            stamps, out = [], []
            for line in engine.stdout:
                now = time.perf_counter()
                if line.startswith("T "):
                    stamps.append(now)
                    out.append(int(line.split()[1]))
                elif line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                elif line.startswith("DONE "):
                    f = line.split()
                    break
            else:
                raise RuntimeError(f"maya exited with {engine.wait()} during a request")
            assert len(stamps) == int(f[1]) == n and f[5] == "length", (len(stamps), f[:6])
            return {"prefill_tps": len(ids) / (stamps[0] - t0), "decode_tps": (n - 1) / (stamps[-1] - stamps[0]),
                    "reused": int(f[8]), "hit_rate": int(f[9]) / max(int(f[10]), 1),
                    "engine_prompt_ms": float(f[3]), "engine_decode_ms": float(f[4]), "ids": out}

        warm, reqs = requests(a, corpus)
        request(warm["ids"], warm["output"])
        results = {r["key"]: {k: round(v, 4) if isinstance(v, float) else v
                              for k, v in request(r["ids"], r.get("output", OUTPUT)).items()} for r in reqs}
        assert all(r["reused"] == 0 for r in results.values()), "a timed request reused tokens"
    finally:
        try:
            engine.stdin.write("QUIT\n")
            engine.stdin.flush()
            engine.wait(300)
        except (OSError, subprocess.TimeoutExpired):
            engine.kill()
            engine.wait()
        if a.log:
            log.close()
    if a.log:                                  # the requests' `glm stat:` lines, in order after the warm-up's
        stats = [_maya_stat(x) for x in pathlib.Path(a.log).read_text().splitlines() if x.startswith("glm stat:")]
        if len(stats) == 1 + len(results):
            for res, st in zip(results.values(), stats[1:], strict=True):
                res["stat"] = st
    return {"results": results}


def _maya_stat(line: str) -> dict:
    """A `glm stat:` line's per-token counters (My generate.cpp:2227-2238)."""
    num = r"([0-9.]+)"
    keys = (("decode_ms", rf"decode {num} ms/tok"), ("vram_hit_pct", rf"vram hit {num}%"),
            ("ram_fetches", rf"ram fetches {num}/tok"), ("disk_reads", rf"disk {num} reads/tok"),
            ("disk_waits", rf"in {num} waits/tok"), ("disk_ms", rf"waits/tok, {num} ms/tok"),
            ("promotions", rf"promotions {num}/tok"), ("cpu_lane", rf"cpu lane {num}/tok"),
            ("cpu_lane_ms", rf"cpu lane {num}/tok in {num} ms/tok"))
    out = {}
    for k, pat in keys:
        m = re.search(pat, line)
        if m:
            out[k] = float(m.groups()[-1])
    m = re.search(r"vram (\d+)/(\d+) ram (\d+)/(\d+)", line)
    if m:
        out["vram_used"], out["vram_slots"], out["ram_used"], out["ram_slots"] = map(int, m.groups())
    return out


def holon_worker(a: argparse.Namespace, corpus: list[int] | None) -> dict:
    """Holon's `Engine` in process (as milestone X's context spike did), a stamp as each token reaches the host; the
    prefix cache as served (the lock's, else serve's default: on; `timed` checks that no cold request reuses another's
    tokens), on with `--shared-prefix`'s requests, off for a prefill pass (`--prompt-repeats`: a repeat would reuse
    itself)."""
    import dataclasses

    import torch
    from holon.api import SamplingParams
    from holon.core.cli import engine_flags, engine_settings
    from holon.core.engine import Engine, EngineConfig

    # `--auto` in an arm's flags: the values `holon serve` derives (docs/dev/v1-auto-config.md P2) where no flag gives
    # them: the host budget, the GPU slack, a tier fitted to the RAM; otherwise the engine's own defaults.
    words = shlex.split(a.flags)
    flags = argparse.ArgumentParser()
    engine_flags(flags, given_only=True)
    given = engine_settings(flags.parse_args([w for w in words if w != "--auto"]))
    if a.lock:                               # the lock's table under the flags, its drafters' heads from serve's cache
        from holon.core import plans
        from holon.core.cli import layered, source_file

        lock = plans.read(a.lock)
        heads = {k: source_file(i, []) for k, i in lock.plan.sources.items()
                 if k not in given.get("plugin_options", {})} if given.get("max_draft_tokens") != 0 else {}
        given = layered(layered(plans.lock_overrides(lock), {"plugin_options": heads}), given)
    if "--auto" in words:
        from holon.core.cli import host_budget  # (a tree before auto-config has none)

        budget = host_budget(given)
        given = {"clamp_context": True, "memory_fraction": 0.0} | (
            {"host_memory": budget} if budget is not None else {}) | given
    warm, reqs = requests(a, corpus)
    cfg = EngineConfig(model=a.model, **{k: v for k, v in given.items() if v != "auto"})   # the context: --ctx
    prefix = any("prefix" in r for r in reqs) or cfg.prefix_cache and not a.prompt_repeats
    engine = Engine(dataclasses.replace(cfg, max_seqs=a.seqs, max_model_len=a.ctx, prefix_cache=prefix))
    ctx = fitted(engine.cfg.max_model_len, a)
    gc.collect()
    gc.freeze()             # as the served engine's process (`ipc.serve`): no full collection over startup's objects
    store, seen = engine.ctx.shared_objects.get("std.moe.offload"), {"hits": 0, "routed": 0}
    if store is not None:                    # the layout, for the record: VRAM cache slots and RAM units a class
        print("layout", json.dumps({n: {"cache": c.size - c.null - c.staging, "ram": c.held}
                                    for n, c in store.classes.items()}), flush=True)
    if store is not None:                   # an offload deployment: the decode rows' routed experts found resident
        prev = {"map": store.residency.host.copy()}

        def tap(step, record) -> None:
            counts = record["counts"]                        # decode and verify rows' routes, [groups, experts]
            seen["routed"] += int(counts.sum())
            seen["hits"] += int(counts[(prev["map"] >= 0).all(-1)].sum())
            prev["map"] = store.residency.host.copy()
        store.taps.append(tap)

    def passes() -> tuple[int, int, dict[int, int]]:
        """Verify rows so far, the tokens they gave (each row: its accepted drafts and one token of its own), and the
        rows by drafts accepted."""
        rows = [(int(k.rsplit("_", 1)[1]), n) for k, n in engine.stats().items() if k.startswith("spec_rows_")]
        by = collections.Counter()
        for acc, n in rows:
            by[acc] += n
        return sum(n for _, n in rows), sum((acc + 1) * n for acc, n in rows), by

    def offered() -> int:                    # drafts offered so far: k a row (`spec_rows_k<k>_accepting_<a>`)
        return sum(int(k.split("_")[2][1:]) * n for k, n in engine.stats().items() if k.startswith("spec_rows_k"))

    io = getattr(getattr(getattr(store, "io", None), "service", None), "native", None)    # exclusive tiers' I/O

    def read() -> int:                       # the SSD bytes the store's I/O worker read so far (0: no SSD tier)
        return io.io_stats()["bytes"] if io is not None else 0

    def moves() -> int:                      # D8x: the experts a short prompt parked in read-ahead rows, so far
        counts = getattr(store, "move_counts", None)
        return int(counts[0]) if counts is not None else 0

    def request(ids: list[int], n: int, key: str) -> dict:
        stamps, done, out, reused = [], False, [], None
        torch.cuda.synchronize()
        seen.update(hits=0, routed=0)
        rows0, tokens0, by0 = passes()
        offered0 = offered()
        b0 = b1 = b32 = read()
        moved = moves()
        least, retries = torch.cuda.mem_get_info()[0], torch.cuda.memory_stats()["num_alloc_retries"]
        t0 = time.perf_counter()
        rid = engine.add(ids, SamplingParams(temperature=a.temperature, max_tokens=n, ignore_eos=True,
                                             seed=zlib.crc32(key.encode()) if a.temperature else None))
        while not done:
            steps = engine.step()
            least = min(least, torch.cuda.mem_get_info()[0])    # the device's free memory after each step's launch
            for d in steps:
                if d.rid == rid:
                    if reused is None:
                        reused = d.cached_tokens     # the prefix hit: the first delta's
                    if not stamps:
                        b1 = read()          # the prompt's reads (the decode's from here)
                    stamps += [time.perf_counter()] * len(d.token_ids)
                    out += list(d.token_ids)
                    if len(stamps) >= 33 and b32 == b0:
                        b32 = read()         # decode tokens 1-32's reads: what the prompt displaced, re-read
                    done = d.finish_reason is not None
        assert len(stamps) == n, (len(stamps), n)
        rows, tokens, by = passes()
        res = {"prefill_tps": len(ids) / (stamps[0] - t0), "decode_tps": (n - 1) / (stamps[-1] - stamps[0]),
               "reused": reused or 0}
        if rows > rows0:
            res |= {"tokens_per_pass": (tokens - tokens0) / (rows - rows0), "verify_passes": rows - rows0,
                    "drafts_offered_per_pass": (offered() - offered0) / (rows - rows0)}
            for d in range(1, 1 + max(by, default=0)):   # draft d accepted, given d - 1 were (Strata's spec depth)
                tested = sum(n - by0[a] for a, n in by.items() if a >= d - 1)
                res[f"accept_d{d}"] = sum(n - by0[a] for a, n in by.items() if a >= d) / max(tested, 1)
        if seen["routed"]:
            res |= {"hit_rate_all": seen["hits"] / seen["routed"], "hits": seen["hits"], "routed": seen["routed"]}
        res |= {"least_free_mib": least >> 20,
                "alloc_retries": torch.cuda.memory_stats()["num_alloc_retries"] - retries}
        if io is not None:                   # SSD bytes: the prompt's, and a decode token's after it
            b2 = read()
            res |= {"ssd_prompt_bytes": b1 - b0, "ssd_decode_bytes_per_token": (b2 - b1) / max(n - 1, 1),
                    "ssd_bytes_per_token_1_32": (b32 - b1) / 32, "parked_in_rows": moves() - moved}
        return res | {"ids": out, "stamps": [round(1e3 * (t - stamps[0]), 2) for t in stamps]}

    request(warm["ids"], warm["output"], "warmup")
    index = engine.state.index
    results = timed(reqs, lambda r: request(r["ids"], r.get("output", OUTPUT), r["key"]), index.block if index else 1)
    for _ in range(a.prompt_repeats):        # the prefill pass: each prompt alone, one token, in order, repeated
        for r in (r for r in reqs if not r.get("prime")):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.generate([r["ids"]], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
            results[r["key"]].setdefault("prompt_ms", []).append(round(1e3 * (time.perf_counter() - t0), 2))
    widths = list(engine.executor.widths)                 # the verify row widths its graphs were captured at
    engine.close()
    return {"results": results, "max_model_len": ctx, "holon": imported_tree(), "widths": widths}


def imported_tree() -> str:
    """The commit of the source checkout the worker's `holon` came from (an arm may run another tree's venv), with
    "-dirty" when its tracked files are edited. Git is trusted only when the checkout's own toplevel is that tree: an
    installed package, or a tree copied without its `.git`, would otherwise report an enclosing checkout's commit;
    those record holon's version and the directory's name."""
    holon = sys.modules["holon"]
    tree = pathlib.Path(holon.__file__).resolve().parents[2]                       # <tree>/core/holon/__init__.py
    try:
        if pathlib.Path(run.git("rev-parse", "--show-toplevel", cwd=tree)).resolve() == tree:
            return run.git("describe", "--always", "--dirty", "--abbrev=40", "--exclude", "*", cwd=tree)
    except (OSError, subprocess.CalledProcessError):
        pass
    return f"holonlm {holon.__version__} ({tree.name}, not a checkout)"


WORKERS = {"llama": llama_worker, "freetoken": freetoken_worker, "strata": strata_worker, "maya": maya_worker,
           "holon": holon_worker}


def worker(a: argparse.Namespace) -> None:
    corpus = None if a.requests else workloads.corpus(CORPUS)
    if a.engine not in ("holon", "strata") and any("prefix" in r for r in requests(a, corpus)[1]):
        raise SystemExit(f"--shared-prefix: Holon and Strata only, not {a.engine}")
    print("RESULT " + json.dumps(WORKERS[a.engine](a, corpus)), flush=True)


# ---- orchestrator ----

def gpu_busy(gpu: int) -> str | None:
    """Memory in use or a compute process (utilization is a trailing average: it stays up after a process exits)."""
    smi = ["nvidia-smi", "-i", str(gpu), "--format=csv,noheader,nounits"]
    used = int(subprocess.run([*smi, "--query-gpu=memory.used"], capture_output=True, text=True, check=True).stdout)
    apps = subprocess.run([*smi, "--query-compute-apps=pid"], capture_output=True, text=True, check=True).stdout.split()
    return None if used < 1024 and not apps else f"{used} MiB used, {len(apps)} compute processes"


def peak_vram(gpu: int, stop: threading.Event, peak: list[int]) -> None:
    while not stop.wait(0.5):
        q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip()
        if q.isdigit():
            peak[0] = max(peak[0], int(q))


def run_arm(arm: dict, a: argparse.Namespace, log: pathlib.Path) -> dict:
    for _ in range(60):                                  # wait up to 10 min for an idle GPU
        if not (busy := gpu_busy(a.gpu)):
            break
        print(f"  GPU busy ({busy}), waiting", flush=True)
        time.sleep(10)
    else:
        raise SystemExit(f"GPU {a.gpu} stayed busy: {busy}")
    py = arm.get("python") or {"freetoken": a.python, "holon": a.holon_python}.get(arm["engine"], sys.executable)
    cmd = [py, str(pathlib.Path(__file__)), "worker", "--engine", arm["engine"], "--model", arm.get("model", a.model),
           "--ctx", str(arm.get("ctx", a.ctx)), "--seqs", str(arm.get("seqs", a.seqs)), "--prompt-repeats",
           str(a.prompt_repeats),
           f"--flags={arm['flags']}",      # (the flags: one '-'-led value)
           "--requests", str(log.parent / "requests.json"), *(["--allow-clamp"] if arm.get("allow_clamp") else [])]
    if arm.get("lock"):
        if arm["engine"] != "holon":
            raise SystemExit(f"arm {arm['name']}: a lock is a Holon arm's")
        cmd += ["--lock", arm["lock"]]
    if arm.get("temperature") is not None:
        if arm["engine"] != "holon":
            raise SystemExit(f"arm {arm['name']}: a temperature is a Holon arm's")
        cmd += ["--temperature", str(arm["temperature"])]
    if arm["engine"] in ("llama", "strata", "maya"):
        cmd += ["--server", {"llama": a.server, "strata": a.strata, "maya": a.maya}[arm["engine"]],
                "--log", str(log.with_suffix(".server.log")), "--wrap", arm.get("wrap", "")]
        if arm["engine"] == "strata":
            cmd += [f"--strata-{k}={v}" for k, v in (("native", a.strata_native), ("ple", a.strata_ple)) if v]
    elif arm.get("wrap"):                    # an in-process engine: the worker itself under the wrap (e.g. hygiene)
        cmd = shlex.split(arm["wrap"]) + cmd
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", **arm.get("env", {}))
    stop, peak = threading.Event(), [0]
    sampler = threading.Thread(target=peak_vram, args=(a.gpu, stop, peak), daemon=True)
    sampler.start()
    t = time.monotonic()
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    stop.set()
    text = log.read_text(errors="replace")
    if arm["engine"] in ("llama", "strata", "maya"):
        text = log.with_suffix(".server.log").read_text(errors="replace") + text
    line = next((x for x in text.splitlines() if x.startswith("RESULT ")), None)
    if p.returncode or line is None:
        return {"error": run.reason(log)}
    out = json.loads(line[7:])
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)                         # terminal colours
    out["log"] = sorted({re.sub(r"\s+", " ", x.strip())[:240] for x in text.splitlines() if KEEP.search(x)
                         and not x.startswith("RESULT ")})
    return out | {"peak_vram_mib": peak[0], "wall_s": round(time.monotonic() - t, 1)}


def compare(rows: list[dict], base: str, arm: str, least: int = 128) -> dict:
    """Per round and request, `arm` against `base` (Holon arms: their ids and per-token stamps): decode tok/s over the
    tokens both emitted alike — to the first token where two greedy outputs part (a verify width's last bits can move
    an argmax), all of them if none —, each arm's window ending with the step that emitted the last of them (a step's
    tokens share a stamp: a cut inside one would time it whole and count part of its tokens), and prefill tok/s;
    ratios arm / base; with a prefill pass (`--prompt-repeats`), `prompt` is the ratio of its medians (base / arm). A
    request is judged where the two emitted `least` tokens alike, or all of its reply; the others are reported. Per
    round and kind (the key before its '/'): the ratio of the judged requests pooled (each arm's tokens over its time),
    the same with each request's ratio capped at 1 (`capped`: base time over the time at min(1, ratio), so no request's
    gain pays for another's loss) and the share of the kind's reply tokens judged; overall, the geometric mean of the
    kinds' pooled ratios."""
    def window(m: dict, d: int) -> tuple[int, float]:    # tokens after the first, and their seconds
        s, e = m["stamps"], d - 1
        while e + 1 < len(s) and s[e + 1] == s[e]:
            e += 1
        return e, s[e] / 1e3
    out = {}
    for rnd in sorted({r["round"] for r in rows}):
        got = {r["arm"]: r.get("results", {}) for r in rows if r["round"] == rnd}
        cells, kinds = {}, {}
        for key, b in got[base].items():
            x, n = got[arm][key], len(b["ids"])
            d = next((i for i, (u, v) in enumerate(zip(b["ids"], x["ids"], strict=True)) if u != v), n)
            cell = {"parted": d if d < n else None, "prefill": round(x["prefill_tps"] / b["prefill_tps"], 4)}
            if "prompt_ms" in b and "prompt_ms" in x:
                cell["prompt"] = round(statistics.median(b["prompt_ms"]) / statistics.median(x["prompt_ms"]), 4)
            kind = kinds.setdefault(key.split("/")[0], {"tokens": 0, "judged": 0, "b": [0, 0.0], "x": [0, 0.0],
                                                        "capped": [0.0, 0.0]})
            kind["tokens"] += n
            (eb, tb), (ex, tx) = (window(b, d), window(x, d)) if d > 1 else ((0, 0.0), (0, 0.0))
            if (d >= least or d == n) and min(tb, tx) > 0:          # (a reply of a step or two: not timed)
                cell["decode"] = round(ex / tx / (eb / tb), 4)
                kind["judged"] += d
                kind["capped"][0] += tb
                kind["capped"][1] += tb / min(1.0, ex / tx / (eb / tb))
                for who, e, t in (("b", eb, tb), ("x", ex, tx)):
                    kind[who][0] += e
                    kind[who][1] += t
            cells[key] = cell
        ratios = {k: {"decode": round(v["x"][0] / v["x"][1] / (v["b"][0] / v["b"][1]), 4) if v["judged"] else None,
                      "capped": round(v["capped"][0] / v["capped"][1], 4) if v["judged"] else None,
                      "judged": round(v["judged"] / v["tokens"], 3)} for k, v in kinds.items()}
        judged = [v["decode"] for v in ratios.values() if v["decode"] is not None]
        out[rnd] = {"decode": round(statistics.geometric_mean(judged), 4) if judged else None, "kinds": ratios,
                    "cells": cells}
    return out


def summary(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        for c, m in r.get("results", {}).items():
            flat = m | {f"stat.{k}": v for k, v in m.get("stat", {}).items()}     # (Maya's `glm stat:` counters)
            for k, v in flat.items():
                if isinstance(v, (int, float)):           # (the generated ids are kept in the rows, not summarized)
                    out.setdefault(r["arm"], {}).setdefault(c, {}).setdefault(k, []).append(v)
    return {arm: {c: {k: {"median": round(statistics.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2),
                          "n": len(v)} for k, v in ms.items()} for c, ms in cs.items()} for arm, cs in out.items()}


def orchestrate(a: argparse.Namespace) -> None:
    arms = json.loads(pathlib.Path(a.arms).read_text())
    outdir = ROOT / "bench" / ".out" / a.name
    outdir.mkdir(parents=True, exist_ok=True)
    raw = outdir / "raw.jsonl"
    reqs = outdir / "requests.json"
    if a.requests:
        reqs.write_text(pathlib.Path(a.requests).read_text())
    elif not (a.resume and reqs.exists()):
        reqs.write_text(json.dumps(plan(a)))
    p = json.loads(reqs.read_text())
    rows = [json.loads(x) for x in raw.read_text().splitlines()] if raw.exists() and a.resume else []
    done = {(r["round"], r["arm"]) for r in rows if "error" not in r}
    for rnd in range(a.rounds):
        for arm in (arms if rnd % 2 == 0 else arms[::-1]):
            if (rnd, arm["name"]) in done:
                continue
            print(f"round {rnd} {arm['name']}", flush=True)
            r = {"round": rnd, "arm": arm["name"], "ctx": arm.get("ctx", a.ctx)} | run_arm(
                arm, a, outdir / f"r{rnd}_{arm['name']}.log")
            brief = {c: {k: v for k, v in m.items() if k != "ids"} for c, m in r.get("results", {}).items()}
            print("  " + json.dumps({"results": brief} | {k: r[k] for k in ("error", "peak_vram_mib") if k in r}),
                  flush=True)
            rows.append(r)
            with open(raw, "a") as f:
                f.write(json.dumps(r) + "\n")
    gpu = run.gpu_class(a.gpu)
    record = {
        "name": a.name, "date": datetime.date.today().isoformat(), "gpu": gpu, "model": run.model_id(a.model),
        "command": "python bench/offload_ctx.py " + run.public_flags(shlex.join(sys.argv[1:]), a.model),
        "commit": run.git("rev-parse", "HEAD"), "method": __doc__.split("\n\n")[0].replace("\n", " "),
        "contexts": a.contexts, "ctx": a.ctx, "seqs": a.seqs, "output_tokens": OUTPUT,
        "corpus": {k: p[k] for k in ("corpus", "corpus_tokens", "corpus_sha256")},
        "warmup": {"tokens": len(p["warmup"]["ids"]), "output": p["warmup"]["output"]},
        "requests": [{k: r[k] for k in ("key", "context", "start", "prefix", "prime") if k in r}
                     for r in p["requests"]],
        "arms": [arm | {"flags": run.public_flags(arm["flags"], a.model)} | ({"model": run.model_id(arm["model"])}
                 if "model" in arm else {}) for arm in arms],
        "summary": summary(rows), "rows": rows}
    out = pathlib.Path(a.out or outdir / "record.json")
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["summary"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--engine", choices=tuple(WORKERS), required=True)
    w.add_argument("--server", help="llama-server, or Strata's or Maya's engine")
    w.add_argument("--requests", help="the orchestrator's requests.json (default: --contexts at the v1 offsets)")
    w.add_argument("--log")
    w.add_argument("--wrap", default="", help="a command prefix for the server (e.g. nsys profile ...)")
    o = sub.add_parser("run")
    o.add_argument("--name", required=True)
    o.add_argument("--gpu", type=int, default=0)
    o.add_argument("--arms", required=True)
    o.add_argument("--rounds", type=int, default=3)
    o.add_argument("--server", default=str(ROOT / "bench" / ".envs" / "llama.cpp-offload" / "bin" / "llama-server"))
    o.add_argument("--python", default=str(ROOT / "bench" / ".envs" / "freetoken-offload" / "bin" / "python"))
    o.add_argument("--strata", default=str(ROOT / "bench" / ".envs" / "strata" / "strata"))
    o.add_argument("--maya", default=str(ROOT / "local" / "build" / "maya-v1.1.27" / "maya"))
    o.add_argument("--holon-python", default=sys.executable)
    o.add_argument("--requests", help="a plan written by `plan` (fn's corpus needs tokenizers, which a bench venv "
                   "may lack)")
    c = sub.add_parser("compare", help="two Holon arms of a run, over the tokens both emitted alike")
    c.add_argument("--raw", required=True, help="a run's raw.jsonl")
    c.add_argument("--base", required=True)
    c.add_argument("--arm", required=True)
    pl = sub.add_parser("plan", help="write requests.json")
    pl.add_argument("--out", required=True)
    for p in (o, pl):
        p.add_argument("--corpus", choices=("v1", *TOKENIZERS, *LONG), default="v1")
        p.add_argument("--spans", type=int, nargs="+", default=[0, 1, 2],
                       help="fn: the candidate starts timed (0-11; past 5 the midpoints between the six D11 starts)")
        p.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 32768])
        p.add_argument("--shared-prefix", action="store_true", help="per context its prefix primed once, then "
                       "--tails timed requests of it and a distinct 1,024-token tail; prefix caches on")
        p.add_argument("--tails", type=int, default=8)
    o.add_argument("--out")
    o.add_argument("--resume", action="store_true", help="keep the rows of bench/.out/<name>/raw.jsonl")
    for p in (w, o):
        p.add_argument("--model", required=True)
        p.add_argument("--strata-native", help="Strata: a trunk view to read in place of the model (Qwen4's "
                       "trunk40.gguf), also passed as --native-dense-gguf")
        p.add_argument("--strata-ple", help="Strata: the PLE table's file (default: the model's second shard)")
        if p is w:
            p.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 32768])
        p.add_argument("--ctx", type=int, default=33792, help="context each engine allocates (KV) for every run")
        p.add_argument("--prompt-repeats", type=int, default=0, help="Holon: after the timed requests, each prompt "
                       "this many more times alone at one token (`prompt_ms`; `compare` takes their median); the "
                       "prefix cache off")
        p.add_argument("--seqs", type=int, default=1, help="Holon: the engine's max_seqs (a lock's own keeps its "
                       "verify envelope, hence its expert cache: docs/dev/v1-qwen4-lookup.md D5)")
        if p is w:
            p.add_argument("--flags", default="")
            p.add_argument("--lock", help="Holon: start from this lock's engine table, the flags over it")
            p.add_argument("--allow-clamp", action="store_true", help="serve less than --ctx where it does not fit")
            p.add_argument("--temperature", type=float, default=0.0, help="Holon: every request sampled at this "
                           "temperature, seeded by the crc32 of its key (an arm's `temperature`)")
    a = ap.parse_args()
    if a.cmd == "plan":
        pathlib.Path(a.out).write_text(json.dumps(plan(a)))
    elif a.cmd == "compare":
        rows = [json.loads(x) for x in pathlib.Path(a.raw).read_text().splitlines()]
        print(json.dumps(compare(rows, a.base, a.arm), indent=1))
    else:
        worker(a) if a.cmd == "worker" else orchestrate(a)


if __name__ == "__main__":
    main()
