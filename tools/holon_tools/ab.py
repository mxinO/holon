"""`tune`'s draft A/B (docs/dev/v1-draft-start.md D3): a fixed-k card's k and a draft vocabulary, each candidate
measured against the lock as served and adopted by D3's rules, fixed before any measurement.

The sessions are `bench/offload_ctx.py`'s, as every as-served A/B is: each arm loads in a fresh process per round
(one process building two engines can give the second fewer expert slots), from its lock, as `holon serve --auto`
derives its settings, drafting on (an MTP-off engine builds neither the head nor its graphs); rounds interleaved, their
arms in reverse order on odd rounds; natural-text spans (`--corpus`) at 1K, 4K and 32K, `SPANS` of each, MTP decode and
prefill, at the lock's context; 3 rounds. The arms: `base`, the config the tune writes its lock from (the lock its
settings came from, the settings it changes as flags: `flags`), the candidates (`base` with their options), and
optionally `ref`, another lock (at its own context, on its own build, in its own interpreter if given) whose prefill is
the floor's reference; without one the floor's reference is `base`. No process holding a CUDA context on the card may
live while an arm runs (`session` checks its own); the arms run on the card tuned (`card`: the tune's device, by its
UUID), on a corpus of the target's tokenizer (`check_corpus`), in sessions named by that class and the tune's process.

Rules:
- a round's value is the median over its spans of each context; a candidate is adopted only if its MTP decode gains
  over `base` in every round at every context and its MTP prefill is at least `FLOOR` of the reference's at every
  context (the median of the rounds' ratios): a no-regression floor. Equal-text arms (`geo`: the `t1` class's k,
  whose arms draw the same text, so a round only re-times the same spans) are adopted instead on paired values, a
  round's context the median over its spans of each span's ratio to `base`'s: a geomean over the contexts of at least
  `GEO_GAIN` in every round, no context below `GEO_FLOOR` in any (docs/dev/v1-per-temp-k.md §2), the prefill floor
  as before;
- of several adopted, the larger decode gain (the median over contexts of each context's median over rounds; `geo`:
  their geomean) wins, the larger set on a tie within `TIE`; a declined candidate is recorded;
- expert slots: a round whose candidate's slots differ from `base`'s by more than `SLACK` from the arms' own cost
  (their difference's median over the rounds: the subset's rows, k's graphs) is rerun, at most `RERUNS` times, in the
  round's own arm order (a resident card moves none: no layout, no rule);
- the context guard (`held`; the `t1` class's k, docs/dev/v1-per-temp-k.md): a candidate whose engine, as it
  started, served a shorter context than `base`'s, held fewer full-length requests at once, or whose state pools held
  less than the lock's context, is declined with that reason, whatever its speed (its arm may have failed for it:
  such a failure is the guard's); the `t1` class's winner then decodes base's greedy text no slower than the greedy
  floors (`greedy_held`: the paired rule, every round; a no-regression floor sized for this session's spans on the
  RTX 4090, docs/dev/v1-per-temp-k.md §9), else it is declined too.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable

import torch
from holon.core import plans
from holon.core.engine import EngineConfig

BENCH = pathlib.Path(__file__).resolve().parents[2] / "bench" / "offload_ctx.py"
LOGS = BENCH.parent / ".out"                     # offload_ctx's own directory of a session's worker logs
CONTEXTS = (1024, 4096, 32768)
SPANS = tuple(range(8))          # each context's spans timed: bar 3b's reading (docs/dev/v1-draft-start.md §11)
ROUNDS = 3
FLOOR = 0.97                     # a candidate's MTP prefill, at least this share of the reference lock's
TIE = 0.003
SLACK = 16                       # expert slots
RERUNS = 2
GEO_GAIN, GEO_FLOOR = 1.01, 0.97                 # the equal-text arms' rule (`verdict`'s `geo`)
GREEDY_FLOOR, GREEDY_CTX_FLOOR = 0.9932, 0.980   # the `t1` winner, greedy, every round: its geomean, each context
CONTEXT = re.compile(r"holon: context: the state pools hold (\d+) tokens: (\d+) of max_seqs \d+ sequences at "
                     r"max_model_len (\d+) at once")
# The figures `session` writes as `<n>` under a derived budget: every number, so no log line, today's or a future one's,
# keeps one the budget could be rebuilt from (e.g. the host fit's "H = 281168 tokens", or a figure `run.reason`'s cut at
# 300 characters ends in); versions, exit codes and counts go too, which the arm's log keeps.
FIGURES = re.compile(r"\d+(?:[.,]\d+)*")


def flags(served: dict, config: EngineConfig, given: Iterable[str] = ()) -> str:
    """An arm's flags over its lock (`served`: its settings, `plans.lock_overrides`): `--auto` (what `holon serve`
    derives where nothing gives it), then as `holon serve`'s flags each setting a plan records where `config`'s is
    not the lock's, and each other setting `given` on the command line."""
    out = ["--auto"]
    for f in dataclasses.fields(EngineConfig):
        name, value = f.name, getattr(config, f.name)
        if name in ("model", "kernels", "kernel_preferences", "clamp_context") or (name == "source" and value is None):
            continue                                       # (pins: the lock's preferences; the source: detected)
        was = served.get(name, f.default_factory() if f.default is dataclasses.MISSING else f.default)
        if name not in given if name in plans.NOT_PLANNED else value == was:     # (a given one even at its default)
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            out.append(flag if value else "--no-" + name.replace("_", "-"))
        elif isinstance(value, dict):
            out += [flag, *(f"{k}={v}" for k, v in value.items() if was.get(k) != v), *(f"{k}=" for k in was
                                                                                       if k not in value)]
        elif value is None:
            raise SystemExit(f"the draft A/B: {flag} unset has no flag (the lock's: {was})")
        else:
            out += [flag, str(value).removeprefix("torch.")]
    return shlex.join(out)


def slots(row: dict) -> int | None:
    """The expert cache slots the arm's engine got, None without an offload store (`session` reads them)."""
    return row.get("slots")


def _layout(log: pathlib.Path) -> int | None:
    """The expert cache slots in a worker's log (its `layout` line, whole: the record keeps 240 characters a line)."""
    found = [json.loads(x.partition(" ")[2]) for x in log.read_text(errors="replace").splitlines()
             if x.startswith("layout ")] if log.is_file() else []
    return sum(c["cache"] for c in found[0].values()) if found else None


def _context(log: pathlib.Path) -> dict | None:
    """The context a worker's engine served (its `context:` line, `clamp_context`'s, after any clamp): the tokens its
    state pools hold for one request, the requests they hold at full length at once and its max_model_len; None
    without one (an engine without paged pools)."""
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
    found = [m for x in lines if (m := CONTEXT.search(x))]
    return {"kv_tokens": int(found[-1][1]), "full": int(found[-1][2]), "max_model_len": int(found[-1][3])} \
        if found else None


def _short(context: dict | None, ctx: int) -> bool:
    """Whether an engine's served `context` is below `ctx`: its max_model_len, or what its state pools hold."""
    return context is not None and min(context["kv_tokens"], context["max_model_len"]) < ctx


def held(rows: list[dict], arm: str, ctx: int, base: str = "base") -> str | None:
    """Why the context guard declines `arm`, or None: in some round its engine served a shorter max_model_len than
    `base`'s or fewer full-length requests at once, or its state pools held fewer tokens than the lock's context
    `ctx`, each as its engine started (`_context`; a round whose `base` logged none compares nothing)."""
    for rnd in sorted({r["round"] for r in rows}):
        mine, theirs = ({r["arm"]: r.get("context") for r in rows if r["round"] == rnd}.get(n) for n in (arm, base))
        if theirs is None:
            continue
        if mine is None:
            return f"round {rnd}: its served context was not logged"
        if mine["max_model_len"] < theirs["max_model_len"]:
            return f"round {rnd}: it serves max_model_len {mine['max_model_len']}, base {theirs['max_model_len']}"
        if mine["kv_tokens"] < ctx:
            return f"round {rnd}: its state pools hold {mine['kv_tokens']} tokens, under the lock's context {ctx}"
        if mine["full"] < theirs["full"]:
            return f"round {rnd}: it holds {mine['full']} full-length requests at once, base {theirs['full']}"
    return None


def same_text(rows: list[dict], arm: str, base: str = "base") -> None:
    """Refuse equal-text arms whose texts differ (each request's ids, round by round; none recorded is no text): a
    defect, not a decline."""
    by = {(r["round"], r["arm"]): r["results"] for r in rows if "error" not in r}
    if bad := [(rnd, key) for (rnd, name), res in sorted(by.items()) if name == arm for key, m in res.items()
               if m.get("ids") is None or m["ids"] != by[rnd, base][key].get("ids")]:
        raise SystemExit(f"the draft A/B: {arm}'s greedy text is not {base}'s at (round, request) {bad[:6]}: "
                         "equal-text arms whose texts differ are a defect")


def greedy_held(rows: list[dict], arm: str, base: str = "base") -> str | None:
    """Why `arm`'s greedy decode is declined, or None: in some round its paired read (`_paired`) has a geomean over the
    contexts under GREEDY_FLOOR or a context under GREEDY_CTX_FLOOR; the floor missed and by how much."""
    for rnd, g in sorted(_paired(rows, arm, base).items()):
        geo, (ctx, low) = statistics.geometric_mean(g.values()), min(g.items(), key=lambda x: x[1])
        if geo < GREEDY_FLOOR:
            return f"round {rnd}: greedy geomean {geo:.4f}, under the floor {GREEDY_FLOOR} by {GREEDY_FLOOR - geo:.4f}"
        if low < GREEDY_CTX_FLOOR:
            return (f"round {rnd}: greedy at {ctx} {low:.4f}, under the floor {GREEDY_CTX_FLOOR} by "
                    f"{GREEDY_CTX_FLOOR - low:.4f}")
    return None


def _medians(rows: list[dict], arm: str, kind: str) -> dict[int, dict[int, float]]:
    """Round -> context -> the median over the context's spans of `kind` (prefill_tps, decode_tps); a context of fewer
    than SPANS' spans (a hand-made or resumed record) refused."""
    out: dict[int, dict[int, list[float]]] = {}
    for r in rows:
        if r["arm"] == arm and "error" not in r:
            for key, m in r["results"].items():
                out.setdefault(r["round"], {}).setdefault(int(key.split("/")[0]), []).append(m[kind])
    if short := [(rnd, c, len(v)) for rnd, by in out.items() for c, v in by.items() if len(v) < len(SPANS)]:
        raise SystemExit(f"the draft A/B: {arm}'s (round, context, spans) {short}: fewer than {len(SPANS)} spans "
                         "decide nothing")
    return {rnd: {c: statistics.median(v) for c, v in by.items()} for rnd, by in out.items()}


def _paired(rows: list[dict], arm: str, base: str) -> dict[int, dict[int, float]]:
    """Round -> context -> the median over the context's spans of `arm`'s decode rate over `base`'s on the same span
    and round (equal-text arms: the pairing is exact); a context of fewer than SPANS' spans refused."""
    by = {(r["round"], r["arm"]): r["results"] for r in rows if "error" not in r}
    out: dict[int, dict[int, list[float]]] = {}
    for (rnd, name), results in by.items():
        if name == arm and (rnd, base) in by:
            for key, m in results.items():
                if key in by[rnd, base]:
                    out.setdefault(rnd, {}).setdefault(int(key.split("/")[0]), []).append(
                        m["decode_tps"] / by[rnd, base][key]["decode_tps"])
    if short := [(rnd, c, len(v)) for rnd, x in out.items() for c, v in x.items() if len(v) < len(SPANS)]:
        raise SystemExit(f"the draft A/B: {arm}'s paired (round, context, spans) {short}: fewer than {len(SPANS)} "
                         "spans decide nothing")
    return {rnd: {c: statistics.median(v) for c, v in x.items()} for rnd, x in out.items()}


def skewed(rows: list[dict], arm: str, base: str = "base") -> list[int]:
    """The rounds whose `arm` got slots off `base`'s by more than SLACK from their difference's median."""
    diff = {r: slots(x) - slots(y) for r in {x["round"] for x in rows}
            for x in rows if x["arm"] == arm and x["round"] == r
            for y in rows if y["arm"] == base and y["round"] == r
            if slots(x) is not None and slots(y) is not None}
    if not diff:
        return []
    cost = statistics.median(diff.values())
    return sorted(r for r, d in diff.items() if abs(d - cost) > SLACK)


def verdict(rows: list[dict], arm: str, base: str = "base", ref: str = "base", geo: bool = False) -> dict:
    """D3's rule for candidate `arm` (`geo`: the equal-text arms' rule): its decode gains per round and context, its
    prefill against `ref`'s, adopted or not."""
    p, q = _medians(rows, arm, "prefill_tps"), _medians(rows, ref, "prefill_tps")
    if geo:
        gains = _paired(rows, arm, base)
    else:
        d, b = _medians(rows, arm, "decode_tps"), _medians(rows, base, "decode_tps")
        gains = {r: {c: d[r][c] / b[r][c] for c in b[r]} for r in b}
    contexts = sorted({c for g in gains.values() for c in g})
    prefill = {c: statistics.median(p[r][c] / q[r][c] for r in q) for c in contexts}
    per = [statistics.median(g[c] for g in gains.values()) for c in contexts]
    if geo:
        gain = statistics.geometric_mean(per)
        decode_ok = all(statistics.geometric_mean(g.values()) >= GEO_GAIN and min(g.values()) >= GEO_FLOOR
                        for g in gains.values())
    else:
        gain = statistics.median(per)
        decode_ok = all(x > 1 for g in gains.values() for x in g.values())
    prefill_ok = all(x >= FLOOR for x in prefill.values())
    return {"adopted": decode_ok and prefill_ok, "gain": round(gain, 4), "decode_gains_all": decode_ok,
            "prefill_floor": prefill_ok, "prefill": {c: round(x, 4) for c, x in prefill.items()},
            "decode": {r: {c: round(x, 4) for c, x in g.items()} for r, g in gains.items()}}


def choose(verdicts: dict[str, dict], size: Callable[[str], int]) -> str | None:
    """The adopted candidate with the larger decode gain; on a tie within TIE, the one of the larger set (`size`)."""
    adopted = [n for n, v in verdicts.items() if v["adopted"]]
    if not adopted:
        return None
    top = max(verdicts[n]["gain"] for n in adopted)
    return max((n for n in adopted if verdicts[n]["gain"] >= top - TIE), key=lambda n: (size(n), verdicts[n]["gain"]))


@functools.cache
def _bench():
    """`bench/offload_ctx.py` as a module (its corpus tokenizers, and `bench/run.py`'s GPU class through it)."""
    sys.path.append(str(BENCH.parent))                # (after everything: bench/ shadows nothing)
    spec = importlib.util.spec_from_file_location("offload_ctx", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def card(gpu: int | None, device: torch.device, cls: str) -> int:
    """The physical GPU (nvidia-smi's index: offload_ctx's --gpu) the arms run on: the tune's own `device`, found by
    its UUID (device properties: no CUDA context), whatever CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER name it by;
    else `gpu`, which must be a `cls` card (the tune's fingerprint GPU class)."""
    if gpu is None:
        uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
        smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True).stdout
        if (index := next((int(i) for u, _, i in (x.partition(", ") for x in smi.splitlines()) if u == uuid),
                          None)) is None:
            raise SystemExit(f"the tuned device's {uuid} is not among nvidia-smi's GPUs (a MIG instance?): pass "
                             "--ab-gpu <its physical index>")
        return index
    if (found := _bench().run.gpu_class(index := gpu)) != cls:
        raise SystemExit(f"the draft A/B's GPU {index} (physical) is a {found}, not this tune's {cls}: pass --ab-gpu "
                         "<the physical index of the card tuned>")
    return index


def check_corpus(corpus: str, target: dict[str, int]) -> None:
    """Refuse an A/B corpus whose token ids are not the target tokenizer's (`target`: its vocabulary, token -> id):
    every (token, id) of the corpus's tokenizer must be the target's."""
    bench = _bench()

    def fits(name: str) -> bool | None:
        """Whether `name`'s ids are the target's; None: its tokenizer could not be loaded."""
        if (name := bench.LONG.get(name, name)) not in bench.TOKENIZERS:
            return False
        try:
            return bench.tokenizer(name).get_vocab().items() <= target.items()
        except Exception:                                # (`tokenizers` raises a bare Exception)
            return None
    if (ok := fits(corpus)) is None:
        raise SystemExit(f"--ab-corpus {corpus}: its tokenizer (bench/offload_ctx.py TOKENIZERS) could not be loaded "
                         "from the Hugging Face cache")
    if not ok:
        found = [n for n in (*bench.TOKENIZERS, *bench.LONG) if fits(n)]
        raise SystemExit(f"--ab-corpus {corpus}: its token ids are not this model's tokenizer's; pass --ab-corpus "
                         + (" or ".join(found) if found else "<a bench/offload_ctx.py corpus of this tokenizer>"))


def own_context(gpu: int) -> bool:
    """Whether this process holds a CUDA context on physical GPU `gpu` (nvidia-smi's compute processes)."""
    smi = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True)
    return str(os.getpid()) in smi.stdout.split()


def session(name: str, arms: list[dict], model: str, gpu: int, corpus: str, ctx: int, out: pathlib.Path,
            rounds: int = ROUNDS, run: Callable[[list[str]], None] = lambda cmd: subprocess.run(cmd, check=True),
            cls: str | None = None, guarded: Iterable[str] = (), spans: Iterable[int] = SPANS,
            auto_host: int | None = None) -> list[dict]:
    """The arms' rows over `rounds` rounds (`spans` of each context), each with its expert cache slots (`slots`) and
    served context (`context`), both also written into the session's record, each skewed round run again (at most
    RERUNS times) in a session of one, its arms in the round's order (reversed on an odd one); a record of another GPU
    class than `cls` refused; a failed arm stops it, unless the arm is `guarded` and served less than `ctx` (`held`
    declines it). `auto_host`: the host budget the arms' `--host-memory` gives, derived from this host's RAM, which the
    session's files write as "auto" (every number in an arm's error and kept log lines, any of which could rebuild it,
    written `<n>`, and so are the served context's figures: its log keeps them)."""
    hidden = re.compile(rf"--host-memory {auto_host}\b")

    def public(x: dict) -> dict:                     # an arm or a row as the session's files write it
        if not auto_host:
            return x
        out = x | ({"flags": hidden.sub("--host-memory auto", x["flags"])} if "flags" in x else {})
        out |= {"context": dict.fromkeys(x["context"], "<n>")} if "context" in x else {}     # (a clamp is the RAM's)
        return out | ({"error": FIGURES.sub("<n>", x["error"])} if "error" in x else {}) | (
            {"log": [FIGURES.sub("<n>", line) for line in x["log"]]} if "log" in x else {})    # (its kept log lines)

    if own_context(gpu):
        raise SystemExit(f"{name}: this process holds a CUDA context on GPU {gpu}: the arms would not run as served")
    guarded, spans = set(guarded), tuple(spans)

    def session_rows(tag: str, order: list[dict], n: int) -> list[dict]:
        arms_file = out / f"{tag}.arms.json"
        arms_file.write_text(json.dumps(order))
        record = out / f"{tag}.record.json"
        try:
            run([sys.executable, str(BENCH), "run", "--name", tag, "--gpu", str(gpu), "--model", model, "--arms",
                 str(arms_file), "--rounds", str(n), "--contexts", *map(str, CONTEXTS), "--spans", *map(str, spans),
                 "--ctx", str(ctx), "--corpus", corpus, "--holon-python", sys.executable, "--out", str(record)])
        finally:                                        # (read by now; offload_ctx's own rows too)
            arms_file.write_text(json.dumps([public(x) for x in order]))
            if auto_host and (raw := LOGS / tag / "raw.jsonl").exists():
                raw.write_text("".join(json.dumps(public(json.loads(r))) + "\n" for r in raw.read_text().splitlines()))
        data = json.loads(record.read_text())
        data["arms"] = [public(x) for x in data.get("arms", [])]
        rows = data["rows"] = [public(r) for r in data["rows"]]
        for r in rows:
            log = LOGS / tag / f"r{r['round']}_{r['arm']}.log"
            if (n := _layout(log)) is not None:
                r["slots"] = n
            if (c := _context(log)) is not None:
                r["context"] = c
        record.write_text(json.dumps(data | {"rows": [public(r) for r in rows]}, indent=1) + "\n")
        if cls is not None and data.get("gpu") != cls:
            raise SystemExit(f"{tag}: the session ran on a {data.get('gpu')}, not this tune's {cls}")
        if errors := [f"round {r['round']} {r['arm']}: {r['error']}" for r in rows if "error" in r
                      and not (r["arm"] in guarded and _short(r.get("context"), ctx))]:
            raise SystemExit(f"{tag}: arms failed: {errors}")
        return rows

    out.mkdir(parents=True, exist_ok=True)
    rows = session_rows(name, arms, rounds)
    for attempt in range(RERUNS + 1):
        bad = sorted({r for a in arms if a["name"] not in ("base", "ref") for r in skewed(rows, a["name"])})
        if not bad:
            return rows
        if attempt == RERUNS:
            raise SystemExit(f"{name}: rounds {bad} stay slot-skewed after {RERUNS} reruns; not decided")
        for r in bad:
            again = session_rows(f"{name}-r{r}-{attempt}", arms[::-1] if r % 2 else arms, 1)
            rows = [x for x in rows if x["round"] != r] + [x | {"round": r} for x in again]
    return rows
