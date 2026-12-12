"""The serve check (docs/dev/v1-graph-mem.md acceptance 6): `holon serve`'s own configuration for a model — its lock,
the host budget and GPU slack it derives, any serve flags given — built in this process, then a workload instead of a
frontend: for each `--prompt` length C, `--requests` R prompts of C random ids added at once (default: `max_seqs`; C 0:
the context less 64; `--repeat B`: a block of B random ids tiled, text a lookup drafter finds), greedy (`--sampled`:
request i greedy, sampled or top-p 0.9 by i mod 3, seed i), `--decode` D tokens each; `--keep-width1`: plain decoding
captured as on `main` (D5's control arm); `--edge`: then a leg of the steps a policy's k does not decide
(docs/dev/v1-graph-mem.md D5) — replies of one and two tokens, a prompt to the context's end, a prompt whose last step
is one token (the step budget's plus one) and one adopted from the prefix cache but its last token
(`prefix_tokens_saved` recorded), stop tokens, JSON and strict-schema constraints greedy and sampled. Records the
start's graphs, their price and what capturing them grew device use by, the slack, and after each workload the graphs
captured and the graphed steps run eagerly since the start (`graph_misses`), the least free device memory NVML saw over
it (sampled every 2 ms) with its margin over the slack and the other processes' device memory at that moment (NVML's
per-process sums, and the device's use: what they miss, a display a user cannot read and the driver's reserve, is the
difference), what the pools left of the profile's free read (`leftover`), a digest of its output tokens, and the replays
of each graph key (a tree with `Graphs.replay`), with the expert cache's size where there is one.

    python bench/serve_memory.py <model> <out.json> [--prompt 1024 0] [--requests R] [--decode 32] [--sampled] \\
        [--repeat B] [--edge] [--plant NAME] [--keep-width1] [--lock-as-written] [-- <holon serve flags>]

Exits 1 when a check fails: a graph captured or a step run eagerly while serving, the least free memory below the slack,
or the capture's growth off its price by more than 2 MiB; under `--plant` (holon_judge.planted, e.g.
`k_zero_undeclared`) when no step ran eagerly, or a graph was captured, or the least free memory fell below the slack.
`--lock-as-written` serves the lock even if it pins other code (a branch before its propagation round). It builds `holon
serve`'s configuration through `cli._main` with `cli.engine_process` replaced, and `--lock-as-written` replaces
`plans.current_srcs` and `--keep-width1` `Engine._widths`: private names, which a change to the CLI must keep or update
here."""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import gc
import hashlib
import json
import os
import pathlib
import sys
import threading
import time

import torch

MiB = 2**20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--prompt", type=int, nargs="+", default=[0], help="prompt lengths (0: the context less 64)")
    ap.add_argument("--requests", type=int, default=0, help="requests at once (0: max_seqs)")
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--repeat", type=int, default=0, help="tile a block of this many ids (0: random prompts)")
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--keep-width1", action="store_true")
    ap.add_argument("--plant", default=None)
    ap.add_argument("--lock-as-written", action="store_true")
    a, flags = ap.parse_known_args()
    from holon.core import cli, plans, platform
    from holon.core.executor import Executor

    rec: dict = {"model": a.model, "flags": [f for f in flags if f != "--"]}
    price, slack, capture = getattr(platform, "held_memory", None), Executor.slack, Executor.capture_graphs
    if price is not None:                    # (a tree before v1-graph-mem prices graphs otherwise: not recorded)
        platform.held_memory = lambda device, fn: rec.setdefault("graph_price", price(device, fn))

    def slack_(self, ledger, free, peak):
        rec["slack"] = slack(self, ledger, free, peak)
        rec["profile_free"], rec["profile_peak"] = free, peak      # what the pools were sized from
        return rec["slack"]
    Executor.slack = slack_

    def capture_(self):
        free = _free()
        capture(self)
        rec["capture_growth"] = free - _free()
    Executor.capture_graphs = capture_
    if a.lock_as_written:
        plans.current_srcs = lambda installed: None
    if a.keep_width1:
        from holon.core.engine import Engine
        widths = Engine._widths
        Engine._widths = lambda self: tuple(sorted({1, *widths(self)}))

    @contextlib.asynccontextmanager
    async def engine_process(config, target=None, lock=None):
        from holon.core.engine import Engine
        rec["lock"] = lock
        with contextlib.ExitStack() as stack:
            if a.plant:
                from holon_judge.planted import PLANTS
                rec["fired"] = stack.enter_context(PLANTS[a.plant]())
            engine = Engine(config)
            gc.collect()
            gc.freeze()                      # as the served engine's process (`ipc.serve`)
            ok = run(engine, a, rec)
            rec["fired"] = dict(rec.get("fired") or {})
        pathlib.Path(a.out).write_text(json.dumps(rec, indent=1))
        engine.close()
        raise SystemExit(0 if ok else 1)
        yield                                 # (never reached: a context manager's shape)

    cli.engine_process = engine_process
    cli._main(["serve", a.model, "--no-supervised", *rec["flags"]])


def _free() -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info()[0]


def run(engine, a: argparse.Namespace, rec: dict) -> bool:
    from holon.api import SamplingParams

    exe, cfg = engine.executor, engine.cfg
    torch.cuda.synchronize()
    graphs = lambda: len(exe.graphs) if exe.graphs is not None else 0     # noqa: E731
    misses = lambda: getattr(exe, "graph_misses", 0)                       # noqa: E731
    start = graphs()
    rec |= {"max_model_len": cfg.max_model_len, "max_seqs": cfg.max_seqs, "pools": engine.ledger.device_bytes(),
            "graphs_at_start": start, "free_at_start": _free(),
            "memory_note": getattr(exe, "memory_note", "")}
    if "profile_free" in rec:                # what the pools left of the profile's free read beyond its peak and slack
        rec["leftover"] = rec["profile_free"] - rec["profile_peak"] - rec["slack"] - rec["pools"]
    store = engine.ctx.shared_objects.get("std.moe.offload")
    if store is not None:
        rec["cache_bytes"] = sum((c.size - c.null - c.staging) * c.unit_bytes for c in store.classes.values())
    least, stop = [rec["free_at_start"]], threading.Event()

    def poll() -> None:
        import pynvml
        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(exe.device).uuid}")
        def others() -> dict[str, int]:      # NVML's per-process sums (None, unreadable, as 0: a root display's),
            procs = [p for get in (pynvml.nvmlDeviceGetComputeRunningProcesses,     # and the device's use, which
                                   pynvml.nvmlDeviceGetGraphicsRunningProcesses) for p in get(gpu)]   # holds them all
            return {"listed": sum(p.usedGpuMemory or 0 for p in procs if p.pid != os.getpid()),
                    "own": sum(p.usedGpuMemory or 0 for p in procs if p.pid == os.getpid()),
                    "device_used": pynvml.nvmlDeviceGetMemoryInfo(gpu).used}
        rec["others"] = rec["others_at_least"] = others()
        while not stop.is_set():
            if (free := pynvml.nvmlDeviceGetMemoryInfo(gpu).free) < least[0]:
                least[0], rec["others_at_least"] = free, others()
            time.sleep(0.002)
    threading.Thread(target=poll, daemon=True).start()
    replays: collections.Counter = collections.Counter()
    if hasattr(exe.graphs, "replay"):
        replay = exe.graphs.replay
        exe.graphs.replay = lambda key: replays.update([repr(key)]) or replay(key)
    gen, rec["runs"] = torch.Generator().manual_seed(0), []
    ids = lambda n: torch.randint(100, 30000, (n,), generator=gen).tolist()     # noqa: E731
    prompt = lambda n: (ids(a.repeat) * -(-n // a.repeat))[:n] if a.repeat else ids(n)     # noqa: E731

    def leg(name, groups: list[list[tuple[list[int], SamplingParams]]]) -> None:
        t, out = time.perf_counter(), []
        for group in groups:                 # each group's requests at once, the groups one after another
            got = {engine.add(p, params): [] for p, params in group}
            while engine.has_work():
                for d in engine.step():
                    got[d.rid] += d.token_ids
            out += got.values()
        torch.cuda.synchronize()
        digest = hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16]
        rec["runs"].append({"prompt": name, "requests": len(out), "seconds": time.perf_counter() - t, "tokens": digest,
                            "captured": graphs() - start, "misses": misses(), "least_free": least[0],
                            "margin": least[0] - rec.get("slack", 0),
                            "prefix_tokens_saved": engine.stats()["prefix_tokens_saved"]})
        print(json.dumps(rec["runs"][-1]), flush=True)

    for c in a.prompt:
        n, kinds = c or cfg.max_model_len - 64, [i % 3 if a.sampled else 0 for i in range(a.requests or cfg.max_seqs)]
        leg(n, [[(prompt(n), SamplingParams(temperature=float(k > 0), top_p=0.9 if k == 2 else 1.0, seed=i,
                                         max_tokens=a.decode, ignore_eos=True)) for i, k in enumerate(kinds)]])
    if a.edge:
        greedy = SamplingParams(temperature=0.0, max_tokens=a.decode, ignore_eos=True)
        sampled = dataclasses.replace(greedy, temperature=1.0, top_p=0.9, seed=1)
        schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
                  "required": ["a", "b"], "additionalProperties": False}
        json_ = {"grammar.constraint@1": {"type": "json_object"}}
        strict = {"grammar.constraint@1": {"type": "json_schema", "schema": schema, "strict": True}}
        block = getattr(engine.state.index, "block", cfg.page_size)       # the prefix cache's unit of adoption
        budget, repeat = cfg.max_step_tokens + 1, ids(block * max(1, 288 // block) + 1)
        leg("edge", [
            [(ids(200), dataclasses.replace(greedy, max_tokens=1)),
             (ids(200), dataclasses.replace(sampled, max_tokens=2))],      # replies of one and two tokens
            [(ids(cfg.max_model_len - 3), greedy)],                         # to the context's end
            [(ids(budget), greedy)], [(ids(budget), sampled)],              # a last prompt step of one token
            [(repeat, greedy)], [(repeat, sampled)],                        # adopted whole: one token computed
            [(ids(200), dataclasses.replace(greedy, ignore_eos=False, stop_token_ids=tuple(range(100, 30000, 50)))),
             (ids(200), dataclasses.replace(sampled, ignore_eos=False, stop_token_ids=tuple(range(100, 30000, 50))))],
            *([[(ids(200), dataclasses.replace(p, ignore_eos=False, ext=e)) for p in (greedy, sampled)]
               for e in (json_, strict)] if engine.processor is not None else [])])
    stop.set()
    rec["replays"] = dict(replays)
    rec["unreplayed"] = [repr(k) for k in (exe.graphs._graphs if exe.graphs is not None else ())
                         if repr(k) not in replays]          # what the workload left uncovered
    slack = rec.setdefault("slack", 0)       # (none derived under --memory-fraction)
    exact = "graph_price" not in rec or abs(rec["capture_growth"] - rec["graph_price"]) <= 2 * MiB
    eager = misses() > 0 if a.plant else misses() == 0               # a plant's steps run eagerly, none captured
    rec["ok"] = all(r["captured"] == 0 for r in rec["runs"]) and eager and least[0] >= slack and exact
    print(f"serve check: {'pass' if rec['ok'] else 'FAIL'}: {graphs() - start} graphs captured and {misses()} steps "
          f"eager while serving; least free {least[0] / MiB:.0f} MiB against a slack of {slack / MiB:.0f} MiB; "
          f"capture grew {rec.get('capture_growth', 0) / MiB:.1f} MiB, priced "
          f"{rec.get('graph_price', float('nan')) / MiB:.1f}; {len(rec['unreplayed'])} of {graphs()} graphs never "
          f"replayed", file=sys.stderr, flush=True)
    return rec["ok"]


if __name__ == "__main__":
    main()
