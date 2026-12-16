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
resumed and returned, entries granted, returned and lent, S lent in each of the store's modes (ring, stage, None),
and the host mirror of the map and stacks the device's at the end.

Plants (judge/holon_judge/planted.py) run once each in their arm: each must be caught (an invariant, D4's assertion
or the compare) at the step where it first fired harmfully, by its own counter.

Needs `QWEN4_GGUF=<Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf>` and a GPU of 24 GB."""
import collections
import contextlib
import os
import types
from unittest import mock

import pytest
import torch
from holon.core.engine import Engine, EngineConfig
from holon_std import tenants
from holon_std.mixers.qsa import units
from holon_std.moe.offload import KEY
from holon_std.tiered import tenancy
from holon_std.tiered.store import TieredStore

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
              "mirror_window_short", "partition_missing", "arena_hold_keeps_expert", "staging_lend_unborrowed",
              "staging_over_r", "staging_down_pooled", "held_unfiltered")}
# (need_graphed: the mirror returns pages in eager steps only — short admissions, trims —, and a decode row taking
# another conversation's parked partition refills, so no step it fires on is graphed; S's 5(c) toy tenant runs it)
LAYOUT = ("staging_over_r", "staging_down_pooled")          # fire at the layout: first harmful at the first S lend
NEXT_READ = ("mirror_write_host_only",)       # harmful at the write; its first reader, the next step, is the catch


def _config(home: str, drafting: bool) -> EngineConfig:
    slots = {"tier": "std.state_tier"} | ({"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k",
                                           "verifier": "std.spec.greedy"} if drafting else {})
    return EngineConfig(model=GGUF, dtype=torch.bfloat16, page_size=16, max_seqs=2, max_step_tokens=4096,
                        max_model_len=16384, chunk_with_decode=0, cuda_graphs=True, overlap=True, prefix_cache=True,
                        max_draft_tokens=2 if drafting else 0, host_memory=48 << 30, slots=slots,
                        plugin_options=OPTIONS | HOMES[home])


class _Diverged(AssertionError):
    pass


def _trace(rec: cpu._Recorder, on_step) -> None:
    """Growth over prompt chunks and decode; a resume of a conversation's prefix, then a 5-token prompt step on it
    (its first 6,656 tokens cached: an eager step staging past the slab, S lent with the store borrowing nothing,
    `staging_lend_unborrowed`'s); two rows sharing a prefix, one
    preempted; two identical prompts at once (a publish swap); a short request, then a 200-token and an 8-token turn
    on the long conversation; a short row beside a long one; the long conversation demoted to the state tier and
    reloaded into fresh units (refills). Random ids; `on_step(i)` after each step."""
    g = torch.Generator().manual_seed(11)
    ids = lambda n: torch.randint(1000, 100_000, (n,), generator=g).tolist()   # noqa: E731
    long, tail, other, same, short = ids(6_000), ids(700), ids(5_000), ids(3_000), ids(40)
    engine, step, preempted = rec.engine, [0], [False]

    def drain():
        while engine.has_work():
            out = rec.step()
            if "pair2" in out and not preempted[0]:
                preempted[0] = True
                engine.sched._preempt(engine.sched.running[-1])
            on_step(step[0])
            step[0] += 1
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


def _held_agree(m) -> None:
    """§6: a hosted mirror's partitions hold, by the store's count, the entries their pages need (`need`'s answers
    granted whole)."""
    host = m.tenant.home is not None and m.tenant.home[0] == "arena" and tenants.registry(m.ctx).host
    for b in host.tenancy.blocks if host else ():
        if b.tenant is m.tenant and b.part is not None:
            assert b.held == b.entries(m.parts[b.part].held * m.unit), (b.label, b.held, m.parts[b.part].held)


def _hooks(engine: Engine, counts: collections.Counter) -> None:
    """§6's mirror check before each step reads: an eager step's after its planner's refill has landed (a device
    sync), a graphed step's at its replay (no refill and no answered `need` either); a hosted mirror's holds the
    store's."""
    ex = engine.executor
    for planner in _mirrors(engine).values():
        prepare = planner.prepare_device

        def hooked(meta, ctx, planner=planner, prepare=prepare):
            prepare(meta, ctx)
            torch.cuda.synchronize()
            _held_agree(planner.mirror)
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
                _held_agree(m)
                selecting += cpu._mirror_ok(m, plan)
            counts["graphed_steps"] += 1
            counts["graphed_selecting"] += selecting > 0
            counts["graphed_pages"] += selecting
        return replay(key)
    ex._context, ex.graphs.replay = keep, replayed


def _run(home: str, arm: str, reference: list | None, plant: str | None = None) -> dict:
    """One engine through the trace (under `plant`): its log, counts and stats, and where it was caught."""
    from holon_judge import planted

    drafting, hooks = ARMS[arm]
    # steps are the engine's plan steps: the one launched (its `before_launch` on: a failure in the engine's step or
    # a hook is its), the one committing (its `after_commit`), the last committed (what the trace's compare reads)
    at, first = {"launched": -1, "committing": None, "committed": -1, "by": None}, {}

    class Fired(collections.Counter):            # the plant's counter: the step of its first harmful fire
        def __setitem__(self, key, value):
            if value:
                first.setdefault("any", at["launched"])
            if value and at["launched"] >= 0:
                first.setdefault("step", at["launched"])
            super().__setitem__(key, value)
    real, counts, out = planted.collections, collections.Counter(), {"caught": None}
    planted.collections = types.SimpleNamespace(**(vars(collections) | {"Counter": Fired}))
    pull, after_commit = tenancy.Tenancy.pull, TieredStore.after_commit

    def pulled(self, step):                      # S's lends by the store's mode for the step (None: graphed staging)
        at["launched"] = step.step
        lend = pull(self, step)
        counts[f"lends {self.store._mode}"] += lend is not None
        if lend is not None:
            first.setdefault("lend", step.step)
        return lend

    def committed(self, step, telemetry):
        at["committing"] = step.step
        after_commit(self, step, telemetry)
        at["committing"], at["committed"] = None, step.step
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tenancy, "DEBUG", True))     # the store's §6 invariants every step
            stack.enter_context(mock.patch.object(tenancy.Tenancy, "pull", pulled))
            stack.enter_context(mock.patch.object(TieredStore, "after_commit", committed))
            if plant:
                stack.enter_context(planted.PLANTS[plant]())
            engine = Engine(_config(home, drafting))
            try:
                if home != "device":
                    cpu._tags_cleared(engine)
                resolve = {id(c): c.kernel.resolve for c in cpu._caches(engine)}
                step = engine.step

                def stepping():
                    at["by"] = "step"
                    out = step()
                    at["by"] = None
                    return out
                engine.step = stepping
                rec = cpu._Recorder(engine, gpu=True)
                if not hooks:                    # nothing may synchronize inside a step
                    for c in cpu._caches(engine):
                        c.kernel.resolve = resolve[id(c)]
                elif home != "device":
                    _hooks(engine, counts)
                done = [0]

                def on_step(i):
                    if reference is not None:
                        new, done[0] = rec.log[done[0]:], len(rec.log)
                        ref = reference[done[0] - len(new):done[0]]
                        try:
                            cpu._same(ref, new)
                        except AssertionError as e:
                            raise _Diverged(f"trace step {i}: {e}") from None
                _trace(rec, on_step)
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
    except (AssertionError, RuntimeError) as e:          # the step it is: a hook's, a commit's, else what it read
        when = at["committing"] if at["committing"] is not None else at["launched"] if at["by"] else at["committed"]
        out["caught"] = (when, f"{type(e).__name__}: {e}"[:300])
    finally:
        planted.collections = real
        torch.cuda.empty_cache()
    return out | {"counts": counts, "first": first.get("step"), "first_any": first.get("any"),
                  "first_lend": first.get("lend")}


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
        assert c["lends ring"] and c["lends stage"], c     # S lent in the store's modes (None: the CPU's trace)


@pytest.mark.parametrize("plant", list(PLANTS))
def test_plants_are_caught_at_their_first_harmful_step(references, plant):
    home, arm = PLANTS[plant]
    r = _run(home, arm, references[ARMS[arm][0]], plant)
    brief = {k: r[k] for k in ("caught", "first", "first_any", "first_lend", "counts")}
    harmful = r["first_lend"] if plant in LAYOUT else r["first"]
    assert r["caught"] is not None and harmful is not None, brief
    assert r["caught"][0] == harmful + (plant in NEXT_READ), brief
