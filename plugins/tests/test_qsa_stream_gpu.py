"""Streamed QSA's mirror on a GPU (docs/dev/v1-arena-tables.md 5(a)'s GPU stand-in; the harness of 5(b)): Qwen4-35B-A3B
on one 24 GB card with the RTX 3090 lock's options at a 16,384-token context, graphs and overlap on, a 64-token
`qsa.hold_window` and the block cache at its minimum. Each streamed engine runs `TRACE` in step with the record of a
`qsa.kv=device` engine (the same drafting), its outputs (no sampled logprobs, so decode steps replay graphs), drafts
and a digest of every running row's KV and raw index keys at its computed positions compared after every step,
bitwise (`test_qsa_stream._Recorder`, which also checks the block cache against the host after every step and counts
epoch misses whose bytes differ).

Homes (`HOMES`): the mirror in its own pool (`qsa.mirror=pool`), and in the offload store's expert arena with the
staging's lends (the store's §6 invariants every step). Arms: drafting on (MTP, k 2) and off (1-token decodes and
admissions graphed), each with §6's mirror check before every step reads (eager steps after the planner's refill
lands; graphed steps at their replay, which also must have no refill and no answered tenant need); and, own pool only,
drafting on with every hook off (bitwise only), where nothing synchronizes between the refill and the forward. Each
clean run counts, and requires > 0: mirror pages checked, graphed steps with a selecting row, pages refilled and
reused, publish swaps, a preemption, prefix tokens saved, tier-loaded blocks; on the arena also holds grown, parked,
resumed and returned, entries granted, returned and lent, S lent in the store's modes ring and stage (drafting on,
None too), and the host mirror of the map and stacks the device's at the end.

Plants (judge/holon_judge/planted.py) run once each in their arm: each must be caught (an invariant, D4's assertion
or the compare) at the step where it first fired harmfully, by its own counter (`test_qsa_stream._Steps`, which the
CPU's plants share).

The RTX 5080 2.lock's arm (`LOCK_5080`): its engine and plugin options — the activation loan (`moe.lend_peak` on,
`moe.loan_fixed_mib` 386), MTP k 3 with its draft vocabulary, max_seqs 2 at 131,072 — with `qsa.hold_window` 64 at a
memory fraction that sizes the pools near the RTX 5080's: the arena mirror against the own pool, bitwise, over a
long prompt's prompt logprobs, its resumed turns, a short request and a refilled turn, §6's checks every step.

Needs `QWEN4_GGUF=<Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf>` and a GPU of 24 GB."""
import collections
import contextlib
import dataclasses
import os
import pathlib
import tomllib
from unittest import mock

import pytest
import torch
from holon.api import SamplingParams
from holon.core import platform
from holon.core.engine import Engine, EngineConfig
from holon_std.mixers.qsa import stream, units
from holon_std.moe.offload import KEY
from holon_std.tiered import tenancy

from . import test_qsa_stream as cpu

GGUF = os.environ.get("QWEN4_GGUF")
pytestmark = pytest.mark.skipif(GGUF is None or not torch.cuda.is_available(), reason="needs QWEN4_GGUF and a GPU")
PREBUILT = ("ggml_cuda", "expert_io")  # CUDA extensions built if missing (conftest)

OPTIONS = {"expert_io.fetch_ctas": "4", "ggml_cuda.pass_rows": "4096", "hc.prefill": "bf16x3", "kv.format": "q8_0",
           "moe.cache": "aux.*=1.0", "moe.pipeline": "8", "moe.ring_copy": "dma", "moe.ring_lend": "tail",
           "moe.router_dtype": "bfloat16", "moe.split": "on", "moe.store": "std.moe.offload@1",
           "moe.stream_tokens": "512", "qsa.topk_tail": "on", "recurrent.checkpoints": "3",
           "recurrent.policy": "prompt_end,branch", "rows.place": "ple:host,token_embd:host", "spec.k": "2",
           "state_tier.host.bytes": "8GiB", "state_tier.host.pages": "0.5", "qsa.cache_tokens": "0",
           "qsa.hold_window": "64"}
HOMES = {"device": {"qsa.kv": "device"}, "pool": {"qsa.kv": "host", "qsa.mirror": "pool"}, "arena": {"qsa.kv": "host"}}
ARMS = {"draft": (True, True), "plain": (False, True), "hookless": (True, False)}      # (drafting, hooks)
RUNS = [("pool", arm) for arm in ARMS] + [("arena", "draft"), ("arena", "plain")]
PLANTS = {"mirror_write_host_only": ("pool", "draft"), "mirror_tag_ignores_generation": ("pool", "draft"),
          "refill_unjoined": ("pool", "hookless")} | {plant: ("arena", "draft") for plant in (
              "mirror_window_short", "partition_missing", "arena_hold_keeps_expert", "staging_over_r",
              "staging_down_pooled", "held_unfiltered")}
# (S's 5(c) toy tenant runs the other two: need_graphed — the mirror returns pages in eager steps only, short
# admissions and trims, and a decode row taking another conversation's parked partition refills, so no step it fires
# on is graphed —; staging_lend_unborrowed — the trace's one mode-None lend admits no miss)


def _config(home: str, drafting: bool) -> EngineConfig:
    slots = {"tier": "std.state_tier"} | ({"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k",
                                           "verifier": "std.spec.greedy"} if drafting else {})
    return EngineConfig(model=GGUF, dtype=torch.bfloat16, page_size=16, max_seqs=2, max_step_tokens=4096,
                        max_model_len=16384, chunk_with_decode=0, cuda_graphs=True, overlap=True, prefix_cache=True,
                        max_draft_tokens=2 if drafting else 0, host_memory=48 << 30, slots=slots,
                        plugin_options=OPTIONS | HOMES[home])


def _trace(rec: cpu._Recorder, on_step) -> None:
    """Growth over prompt chunks and decode; a resume of a conversation's prefix, then a 5-token prompt step on it
    (its first 6,656 tokens cached: an eager step staging past the slab, S lent in the store's mode None); two rows
    sharing a prefix, one preempted; two identical prompts at once (a publish swap); a short request, then a
    200-token and an 8-token turn on the long conversation; a short row beside a long one; the long conversation
    demoted to the state tier and reloaded into fresh units (refills). Random ids; `on_step()` after each step."""
    g = torch.Generator().manual_seed(11)
    ids = lambda n: torch.randint(1000, 100_000, (n,), generator=g).tolist()   # noqa: E731
    long, tail, other, same, short = ids(6_000), ids(700), ids(5_000), ids(3_000), ids(40)
    engine, preempted = rec.engine, [False]

    def drain():
        while engine.has_work():
            out = rec.step()
            if "pair2" in out and not preempted[0]:
                preempted[0] = True
                engine.sched._preempt(engine.sched.running[-1])
            on_step()
    for phase in ([("long", long, 64)], [("resume", long + tail, 24)], [("nudge", (long + tail)[:6656] + ids(5), 4)],
                  [("pair1", other, 16), ("pair2", other + ids(200), 16)], [("same1", same, 8), ("same2", same, 12)],
                  [("short", short, 8)], [("turn200", long + tail + ids(200), 8)],
                  [("turn8", long + tail + ids(208), 8)], [("beside", other + ids(300), 16), ("short2", short, 16)],
                  "demote", [("reload", long + tail + ids(300), 16)]):
        if phase == "demote":
            engine.state.index.evict("kv", engine.state.index.pools["kv"].capacity)
            continue
        for name, prompt, n in phase:
            rec.add(name, prompt, n)
        drain()


def _mirrors(engine: Engine) -> dict:
    return {g: p for g, p in engine.executor.planners.items() if isinstance(p, units.MirrorPlanner)}


def _hooks(engine: Engine, counts: collections.Counter) -> None:
    """§6's mirror check before each step reads: an eager step's after its planner's refill has landed (a device
    sync), a graphed step's at its replay (no refill and no answered `need` either); a hosted mirror's holds the
    store's. The step's context it keeps for the replay goes with the step (kept into the next, it would keep what a
    step lent the activation loan allocated past the loan)."""
    ex = engine.executor
    for planner in _mirrors(engine).values():
        prepare = planner.prepare_device

        def hooked(meta, ctx, planner=planner, prepare=prepare):
            prepare(meta, ctx)
            torch.cuda.synchronize()
            cpu._held_agree(planner.mirror)
            counts["eager_pages"] += cpu._mirror_ok(planner.mirror, ctx.batch.plan)
        planner.prepare_device = hooked
    context, replay, seen = ex._context, ex.graphs.replay, {"ctx": None, "step": None}

    def keep(*a, **kw):
        seen["ctx"] = ctx = context(*a, **kw)
        return ctx

    def replayed(key):
        ctx = seen["ctx"]
        plan = ctx.batch.plan
        if seen["step"] != plan.step:
            seen["step"] = plan.step
            torch.cuda.synchronize()
            selecting = 0
            for group, planner in _mirrors(engine).items():
                meta, m = ctx.metas[group], planner.mirror
                assert (meta.refill is None or not len(meta.refill)) and plan.step not in m.answered, plan.step
                cpu._held_agree(m)
                selecting += cpu._mirror_ok(m, plan)
            counts["graphed_steps"] += 1
            counts["graphed_selecting"] += selecting > 0
            counts["graphed_pages"] += selecting
        return replay(key)
    def stepped(step=engine.step):
        try:
            return step()
        finally:
            seen["ctx"] = None
    ex._context, ex.graphs.replay, engine.step = keep, replayed, stepped


def _run(home: str, arm: str, reference: list | None, plant: str | None = None) -> dict:
    """One engine through the trace (under `plant`): its log, counts and stats, and where it was caught
    (`test_qsa_stream._Steps`)."""
    from holon_judge import planted

    drafting, hooks = ARMS[arm]
    steps, counts, out = cpu._Steps(), collections.Counter(), {"caught": None}
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tenancy, "DEBUG", True))     # the store's §6 invariants every step
            stack.enter_context(steps.counting())
            if plant:
                stack.enter_context(planted.PLANTS[plant]())
            engine = Engine(_config(home, drafting))
            try:
                if home != "device":
                    cpu._tags_cleared(engine)
                resolve = {id(c): c.kernel.resolve for c in cpu._caches(engine)}
                steps.attach(engine)
                rec = cpu._Recorder(engine, gpu=True)
                if not hooks:                    # nothing may synchronize inside a step
                    for c in cpu._caches(engine):
                        c.kernel.resolve = resolve[id(c)]
                elif home != "device":
                    _hooks(engine, counts)
                _trace(rec, cpu._each_step(rec, reference) if reference is not None else lambda: None)
                if reference is not None:
                    cpu._same(reference, rec.log)
                stats = engine.stats()
                out |= {"log": rec.log, "stats": stats, "rec": {"stale": rec.stale, "mirrored": rec.mirrored,
                                                                "swaps": rec.swaps}}
                if home == "arena":
                    store = engine.ctx.shared_objects[KEY]
                    out |= {"tenancy": (store.tenancy.lending, dict(store.tenancy.counts)),
                            "stacks_mirrored": cpu._stacks_mirrored(store)}
            finally:
                engine.close()
    except (AssertionError, RuntimeError) as e:
        out["caught"] = (steps.caught(), f"{type(e).__name__}: {e}"[:300])
    finally:
        torch.cuda.empty_cache()
    counts.update({f"lends {m}": n for m, n in steps.lends.items()})
    return out | {"counts": counts, "steps": steps}


@pytest.fixture(scope="module")
def references() -> dict:
    """The `qsa.kv=device` engine's record of the trace, drafting on and off."""
    out = {}
    for drafting in (True, False):
        r = _run("device", "draft" if drafting else "plain", None)
        assert r["caught"] is None, r["caught"]
        out[drafting] = r["log"]
    return out


@pytest.mark.parametrize("home,arm", RUNS)
def test_streamed_mirror_is_bitwise_device_on_the_gpu(references, home, arm):
    drafting, hooks = ARMS[arm]
    r = _run(home, arm, references[drafting])
    assert r["caught"] is None, r["caught"]
    stats, c = r["stats"], r["counts"]
    mirror = collections.Counter()
    for k, v in stats.items():
        if k.startswith("std.mixers.qsa.mirror["):
            mirror[k.rsplit(".", 1)[1]] += v
    assert mirror["refilled"] > 0 and mirror["reused"] > 0, mirror
    assert r["rec"]["swaps"] > 0 and stats["preemptions"] > 0 and stats["prefix_tokens_saved"] > 0, (r["rec"], stats)
    assert stats["std.state_tier.loaded_blocks"] > 0 and r["rec"]["mirrored"] > 0, (stats, r["rec"])
    if hooks:
        assert c["eager_pages"] > 0 and c["graphed_selecting"] > 0, c
    if home == "arena":                    # holds grown, parked, resumed, returned; entries granted, returned, lent
        lending, held = r["tenancy"]
        assert all(mirror[k] for k in ("grows", "parks", "resumes", "returns")), mirror
        assert lending and all(held.values()) and r["stacks_mirrored"], r["tenancy"]
        assert c["lends ring"] and c["lends stage"] and (c["lends None"] or not drafting), c    # S lent in each mode
        # (drafting off, the nudge's step misses an expert, so the store stages: its lend is mode stage's)


@pytest.mark.parametrize("plant", list(PLANTS))
def test_plants_are_caught_at_their_first_harmful_step(references, plant):
    home, arm = PLANTS[plant]
    r = _run(home, arm, references[ARMS[arm][0]], plant)
    brief = (r["caught"], r["steps"].first, r["counts"])
    assert r["caught"] is not None, brief
    assert r["caught"][0] == r["steps"].harmful(plant, r["caught"][0]) is not None, brief


LOCK_5080 = (pathlib.Path(__file__).resolve().parents[2] / "plans/unsloth/Qwen4-35B-A3B-GGUF"
             / "Qwen4-35B-A3B-UD-Q4_K_XL@b0d5080f9d920c25/rtx-5080/cu130-torch2.11/2.lock")


def _lock_run(home: str) -> dict:
    """One engine on the RTX 5080 2.lock's options (`home`: arena or pool) through R1 a 16,384-token prompt's prompt
    logprobs (top 3), R2 and R3 its turns of 1,024 more (32 greedy each; R3 resumes R2's partition), R4 a 40-token
    short request (it returns the parked hold), R5 1,024 more (a refill; 64 greedy); §6's checks every step."""
    cfg = tomllib.loads(LOCK_5080.read_text())["engine"]
    opts = cfg.pop("plugin_options") | {"qsa.hold_window": "64"} | ({"qsa.mirror": "pool"} if home == "pool" else {})
    cfg = cfg | {"dtype": getattr(torch, cfg["dtype"]), "plugin_options": opts, "memory_fraction": 0.55,
                 "host_memory": 48 << 30}
    g = torch.Generator().manual_seed(7)
    ids = lambda n: torch.randint(1000, 100_000, (n,), generator=g).tolist()   # noqa: E731
    p1 = ids(16_384)
    p2 = p1 + ids(1024)
    p3 = p2 + ids(1024)
    short, p5 = ids(40), p3 + ids(1024)
    greedy = lambda n: SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)   # noqa: E731
    steps, counts, out = cpu._Steps(), collections.Counter(), {}
    with mock.patch.object(tenancy, "DEBUG", True), steps.counting(), \
            contextlib.closing(Engine(EngineConfig(model=GGUF, **cfg))) as engine:
        store = engine.ctx.shared_objects[KEY]
        steps.attach(engine)
        _hooks(engine, counts)
        stepped = engine.step

        def step():
            got = stepped()
            counts["loaned steps"] += store._step_loan > 0
            return got
        engine.step = step
        rid = engine.add(p1, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=3))
        while engine.has_work():
            for d in engine.step():
                if d.rid == rid and d.prompt_logprobs is not None:
                    out["r1"] = (d.prompt_logprobs.token, d.prompt_logprobs.top_ids, d.prompt_logprobs.top)
        for name, prompt, n in (("r2", p2, 32), ("r3", p3, 32), ("r4", short, 16), ("r5", p5, 64)):
            out[name] = engine.generate([prompt], greedy(n))[0]
        mirror = collections.Counter()
        for k, v in engine.stats().items():
            if k.startswith("std.mixers.qsa.mirror["):
                mirror[k.rsplit(".", 1)[1]] += v
        return {"out": out, "mirror": mirror, "counts": counts | {f"lends {m}": n for m, n in steps.lends.items()},
                "loan": store._loan is not None, "lending": store.tenancy.lending,
                "stacks_mirrored": cpu._stacks_mirrored(store)}


def test_the_rtx_5080_locks_loan_keeps_the_arena_mirror_the_own_pools():
    """The RTX 5080 2.lock's arm: the outputs of the arena mirror's engine are the own pool's, bit for bit; the
    activation loan is granted in both, S lent and §6's mirror checks run in eager and graphed steps; the arena's
    holds grow, park, resume and return, and the refill after the short request reads the host."""
    runs = {}
    for home in ("arena", "pool"):
        runs[home] = _lock_run(home)
        torch.cuda.empty_cache()
    arena, pool = runs["arena"], runs["pool"]
    assert arena["out"] == pool["out"]
    for r in runs.values():
        c = r["counts"]
        assert r["loan"] and c["loaned steps"] > 0 and sum(n for k, n in c.items() if k.startswith("lends ")), c
        assert c["eager_pages"] > 0 and c["graphed_selecting"] > 0, c
    assert arena["lending"] and arena["stacks_mirrored"], arena
    assert all(arena["mirror"][k] for k in ("grows", "parks", "resumes", "returns", "refilled")), arena["mirror"]


def _pair(home: str) -> dict:
    """A conversation C (12,000 tokens) served first, then A (16,000 new) and B (C's and 2,000 more) together, 64 greedy
    tokens each with their logprobs, at a 16,384-token context, the host KV at 32,768 (`paged_min_tokens`), 4,094-token
    steps: prompts of repeated 500-token segments, so the outputs copy, confidently. A's chunks and B's share steps
    whose blocks pass S (one request's): on the arena they run in passes, one with B's chunk starting mid-block (its
    open block cached by the step before). Each row's tokens and logprobs; the split steps, their rows' starts, and the
    Triton kernels they loaded."""
    g = torch.Generator().manual_seed(5)
    ids = lambda n: torch.randint(1000, 100_000, (n,), generator=g).tolist()   # noqa: E731
    sa, sc = ids(500), ids(500)
    cfg = dataclasses.replace(_config(home, True), max_model_len=16_384, paged_min_tokens=32_768, max_step_tokens=4_094)
    plan_of, starts, loaded, rows = stream._Cache.staging_plan, [], set(), {}

    def staged(self, batch, pages, ratio):
        out = plan_of(self, batch, pages, ratio)
        if out.rest:
            starts.append(batch.plan.start_upper.tolist())
        return out
    with mock.patch.object(stream._Cache, "staging_plan", staged), contextlib.closing(Engine(cfg)) as engine:
        splits = lambda: sum(n for k, n in engine.stats().items() if k.endswith(".split_steps"))  # noqa: E731
        engine.generate([sc * 24], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
        names = {engine.add(p, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True, logprobs=1)): n
                 for n, p in (("A", sa * 32), ("B", sc * 28))}
        while engine.has_work():
            before = splits()
            with platform.jit_kernels() as (_, new):
                deltas = engine.step()
            loaded |= new if splits() > before else set()
            for d in deltas:
                row = rows.setdefault(names[d.rid], ([], []))
                row[0].extend(d.token_ids)
                row[1].extend(d.logprobs.token)
        out = {"rows": rows, "splits": splits(), "starts": starts, "loaded": loaded}
    torch.cuda.empty_cache()
    return out


PAIR_TOLERANCE = 4.4e-3   # a generated token's |Δ logprob|: twice main's floor at the passes' shapes (2.2e-3)


def test_a_step_past_s_runs_in_passes_within_the_batch_shape_noise():
    """Steps whose blocks pass S run in passes on the arena (`split_steps` > 0, one with a row starting mid-block,
    nothing compiled or loaded in them) and give the resident engine's tokens, their logprobs within `PAIR_TOLERANCE`:
    not bitwise, as a pass projects and attends fewer tokens than the step (the kernels' tiles and splits follow the
    token count); the tolerance is twice what main's own runs of the same rows at the passes' step sizes differ by
    (2.2e-3), since the pair spans two batch shapes (the passes' and the whole step's); the passes against one pass
    were 2.33e-3."""
    arena, device = _pair("arena"), _pair("device")
    assert arena["splits"] > 0 and device["splits"] == 0 and not arena["loaded"], arena
    assert any(s % 4 for step in arena["starts"] for s in step), arena["starts"]
    for r in ("A", "B"):
        (tokens, lp), (ref, ref_lp) = arena["rows"][r], device["rows"][r]
        assert tokens == ref and max(abs(x - y) for x, y in zip(lp, ref_lp, strict=True)) <= PAIR_TOLERANCE, r
