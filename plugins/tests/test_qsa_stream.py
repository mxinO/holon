"""Streamed QSA (docs/dev/v1-long-context.md acceptance 1(b); docs/dev/v1-arena-tables.md 5(a)): the tiny Qwen4 on the
CPU, built in-process (`qwen4exp_files.random_gguf`: nothing to skip on), one trace through module-scoped engines
(`ENGINES`: `qsa.kv=device`; `qsa.kv=host` with the pooled keys' mirror in its own pool, `qsa.mirror=pool`; and with
the offload store hosting the mirror's partitions and the staging's lends in its expert arena, a 32-token
`qsa.hold_window`, the store's §6 invariants every step) at overlap depth 1, drafting with the in-file MTP head: every
step's target logits, the head's sub-step logits, the drafted tokens and the outputs bitwise equal, pairwise. Before
each step reads them, each selecting row's mirror pages carry (host unit, generation) and hold the host's pooled keys
at its completed blocks (§6). Counted > 0 besides: pages refilled and reused; on the arena, holds grown, parked,
resumed and returned, entries granted (experts evicted), returned and lent, S lent; its host mirror the device's.

The trace (2 slots, 30-token steps: prompt chunks end mid-block; the block cache at its minimum, so it evicts): a prefix
hit by slot 1's first request after slot 0's prompt is published (no swap); two concurrent identical prompts (a publish
swaps a running row's columns); a slot reused, the step after its occupant ends, by a request hitting a third request's
prefix that differs at block 0 from the occupant's; a preemption; a park through `std.state_tier` of a request whose
last prompt chunk was published, and its reload; then two short requests together, alone (dense cached steps, D15, after
the layers' CLOCKs have diverged); a resume of the reloaded conversation after those short admissions, then an
8-token turn on it; a short row beside a long one. The engines hold 512 tokens in every paged pool, so they schedule
alike. The CPU
provider asserts the map invariant after every call; after every step each current slot of a real row holds its host
unit's bytes at the row's computed positions (what a staged step's DMA to the host skips, a partial unit's included,
breaks it). Before start's `reset_padding()` the profile's steps run on the materialized pools and must leave tags on
real rows; after it no real row's tag carries its live epoch. Counted > 0: evictions, epoch misses whose bytes differ
from the host's at a position the row reads, units the tier served, prefix tokens saved, publish swaps, the preemption,
slots checked against the host, staged steps of either write (DMA, SM stores), dense cached resolves; verify rows
accepting none of their drafts and rows accepting some. A streamed start mixing row kinds is refused, and `qsa.kv=auto`
then stays resident.
"""
import collections
import contextlib
import dataclasses
import gc
import hashlib
import itertools
import os
import pathlib
import tomllib
import types
from unittest import mock

import gguf
import numpy as np
import pytest
import torch
from holon.api import RowKind, SamplingParams
from holon.core import executor as executor_mod
from holon.core import state as state_mod
from holon.core.engine import Engine, EngineConfig
from holon.core.plugins import PluginError
from holon_std import tenants
from holon_std.mixers.qsa import mirror, stream, units
from holon_std.moe.offload import KEY
from holon_std.tiered import tenancy
from holon_testing import qwen4exp_files as q
from torch.multiprocessing.reductions import StorageWeakRef

from .moe_engine_common import _free_holders, _stacks_mirrored

TOKENS = 512                                    # every paged pool's (the host KV's cap: max_seqs × max_model_len)
ARENA = {"moe.store": "std.moe.offload@1", "moe.cache": "*=0.75", "moe.ring_tokens": "10", "moe.ring_lend": "tail",
         "qsa.hold_window": "32"}         # the offload store hosting the mirror and staging (holds evict experts)
ENGINES = {"device": ("device", {}, {}),        # the engines of the trace: `qsa.kv`, plugin options, settings
           "pool": ("host", {"qsa.mirror": "pool"}, {}),
           "arena": ("host", ARENA, {"paged_min_tokens": TOKENS})}    # (no device paged pool sizes its host state)


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> pathlib.Path:
    """The tiny Qwen4 built in-process (`qwen4exp_files.random_gguf`: the merged file's layout, random weights, a
    small vocabulary): the engine against itself needs no HF reference, so nothing here skips."""
    return q.random_gguf(tmp_path_factory.mktemp("qwen4") / "tiny-qwen4exp.gguf",
                         experts=gguf.GGMLQuantizationType.Q8_0)                 # (the offload store's input)


def _config(model: pathlib.Path, mode: str, state_memory: int, plugins: dict | None = None, **over) -> EngineConfig:
    spec = {"max_draft_tokens": 3, "slots": {"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k",
                                             "verifier": "std.spec.greedy", "tier": "std.state_tier"}}
    options = {"spec.k": "3", "qsa.kv": mode, "qsa.cache_tokens": "0", "state_tier.host.bytes": "8MiB",
               "recurrent.checkpoints": "6"} | (plugins or {})
    return EngineConfig(**(dict(model=str(model), device="cpu", dtype=torch.float32, page_size=16, max_seqs=2,
                                max_step_tokens=30, max_model_len=256, state_memory=state_memory,
                                host_memory=64 << 20, prefix_cache=True, plugin_options=options) | spec | over))


def _budget(engine: Engine) -> int:
    """The device bytes that give every paged state pool `TOKENS` tokens, the other pools as they are (the ledger gives
    paged pools equal tokens, null units included: one 16-token page more)."""
    return sum((TOKENS + 16) // p.tokens_per_unit * p.unit_bytes if p.tokens_per_unit else
               p.capacity * p.unit_bytes for p in engine.ledger.pools.values() if not p.host)


def _caches(engine: Engine) -> list:
    return [o for o in engine.shared if isinstance(o, stream._Cache)]


@contextlib.contextmanager
def _profiled(seen: dict):
    """Run the profile's steps on the materialized pools before start's `reset_padding()` (CPU engines skip it), and
    note the real rows' tags they left (`seen["tags"]`); then free and size the pools again, as a GPU's start does,
    noting how many of the streamed caches' old buffers outlived the free (`seen["kept"]`)."""
    init, reset, holder = executor_mod.Executor.__init__, state_mod.StateManager.reset_padding, {}

    def keep(self, *a, **kw):
        init(self, *a, **kw)
        holder["executor"] = self

    def profiled(self):
        ex = holder.pop("executor", None)
        if ex is not None:
            with torch.no_grad():
                plan = ex._profile_plan()                 # (a host's pull first, as a launch does: tenants' holds)
                plan = dataclasses.replace(plan, row_kind=np.full(len(plan.slots), RowKind.PREFILL, dtype=np.int8))
                for before in ex._before:
                    before(plan)
                ex._worst_step(plan)
            caches = {id(p.cache): p.cache for p in ex.planners.values() if isinstance(p, stream.StreamPlanner)}
            seen["tags"] = sum(int(((tags := c._state[1][:, 0]) >= 0).logical_and(tags < ex.cfg.max_seqs).sum())
                               for c in caches.values() if c._state is not None)
            if caches:                    # then as a GPU's start: freed, the free memory read, sized again
                ledger = next(iter(caches.values())).ctx.ledger
                old = [StorageWeakRef(p.buffer.untyped_storage()) for c in caches.values()
                       for p in (c.pool, c.staging.slab)]
                host = [StorageWeakRef(c.host.buffer.untyped_storage()) for c in caches.values()]
                ledger.free()
                gc.collect()
                seen["kept"] = sum(not r.expired() for r in old)      # what a view kept past the free read
                ledger.materialize(ex.cfg.state_memory)
                gc.collect()
                seen["kept"] += sum(not r.expired() for r in host)    # the host KV's, past its pinning again
        reset(self)

    executor_mod.Executor.__init__, state_mod.StateManager.reset_padding = keep, profiled
    try:
        yield
    finally:
        executor_mod.Executor.__init__, state_mod.StateManager.reset_padding = init, reset


def _dma(engine: Engine) -> dict[str, int]:
    return {k.removeprefix("std.mixers.qsa.dma."): n for k, n in engine.stats().items()
            if k.startswith("std.mixers.qsa.dma.")}


def _build(model: pathlib.Path, name: str, budget: int | None = None) -> tuple[Engine, int]:
    """Engine `name` (`ENGINES`), its paged state pools holding `TOKENS` tokens each (`budget`: their bytes, else
    probed), the profile run before start's `reset_padding()`; its tags then checked: some on real rows before, none
    current after."""
    mode, plugins, over = ENGINES[name]
    if budget is None:
        probe = Engine(_config(model, mode, 64 << 20, plugins, **over))
        budget = _budget(probe)
        probe.close()
    seen, held = {}, []
    with _profiled(seen), _free_holders(held), mock.patch.object(tenancy, "DEBUG", True):   # (§6's every step)
        engine = Engine(_config(model, mode, budget, plugins, **over))
    assert not held, held                       # no tensor kept a freed pool's buffer past the start's free
    for p in engine.ledger.pools.values():
        if p.tokens_per_unit and p.name.startswith("state."):
            assert (p.capacity - p.has_null) * p.tokens_per_unit == TOKENS, (p.name, p.capacity)
    if mode == "host":
        assert seen["tags"] > 0 and seen["kept"] == 0               # the profile left tags on real rows …
        _tags_cleared(engine)                                       # … none of them current after start
    return engine, budget


def _tags_cleared(engine: Engine) -> None:
    """After start: no block cache tag of a real row carries its live epoch, and no mirror keeps a tag or a hold (the
    profile's are dropped at the final materialize; a GPU's graph captures after it plan padding rows only)."""
    for cache in _caches(engine):
        tags = cache._state[1]
        real = (tags[:, 0] >= 0) & (tags[:, 0] < engine.cfg.max_seqs)
        live = torch.as_tensor(engine.state.epochs, device=tags.device)[tags[:, 0].clamp(min=0).long()]
        assert not (real & (tags[:, 2] == live)).any()
    for m in engine.shared:
        if isinstance(m, mirror.Mirror):
            assert (m.tags is None or (m.tags[:, 0] < 0).all()) and not any(p.held for p in m.parts), m.group


class _Recorder:
    """Every step's target logits, the head's sub-step logits, the drafts and the outputs of one engine; the
    streamed engine's epoch misses whose bytes differ from the host's where the row reads (`stale`); publish swaps.
    After every step of the streamed engine, each current slot of a real row holds its host unit's bytes at the
    row's computed positions (`_mirrored`); every step logs each running row's KV and raw index keys below its
    computed length as the engine holds them (`_held`: the host's when streamed), every QSA layer's and the head's,
    so a host write a staged step skipped (a partial unit's, a DMA run's) differs from the resident engine's."""

    def __init__(self, engine: Engine, gpu: bool = False) -> None:
        self.engine, self.log, self.rids, self.done, self.stale, self.at, self.swaps = engine, [], {}, set(), 0, {}, 0
        self.gpu = gpu                  # (a GPU harness's: no logits, whose graphed steps log none; `held` digested;
        #                                 the mirror check its own, after the refill's copies land)
        self.states, self.mirrored, self.dense, self.dma0 = {}, 0, 0, _dma(engine)   # (the profile's DMA counts)
        ex, swap = engine.executor, engine.state._swap

        def counted(*a):
            self.swaps += 1
            return swap(*a)
        engine.state._swap = counted
        modules = [*ex.model.modules(), *(ex.drafter.head.modules() if ex.drafter is not None else ())]
        if not gpu:
            head, lm_head = ex._head, ex.drafter.lm_head
            ex._head = lambda ctx, h: self._keep("logits", head(ctx, h))
            ex.drafter.lm_head = lambda x: self._keep("draft", lm_head(x))
        for m in modules:
            if isinstance(m, units.QSA) and m.streamed:
                m._streamed = self._noting(m, m._streamed)
        for cache in _caches(engine):
            cache.kernel.resolve = self._checking(cache.kernel.resolve)
            cache.state = self._keeping(cache, cache.state)
        self.qsa = [m for m in modules if isinstance(m, units.QSA)]
        self.pages = 0                                  # mirror pages checked against the host (§6's invariant)
        for planner in ex.planners.values() if not gpu else ():
            if isinstance(planner, units.MirrorPlanner):
                planner.prepare_device = self._mirror_checked(planner, planner.prepare_device)
        self.views = {id(m.attn._kv[0]): m.attn.kv_view for m in self.qsa if m.streamed}

    def _keep(self, kind: str, t: torch.Tensor) -> torch.Tensor:
        self.log.append((kind, t.detach().clone()))
        return t

    def _noting(self, mixer, run):
        def streamed(x, ctx, iq, pooled):
            self.at.update(mixer=mixer, positions=ctx.batch.dev.positions)
            return run(x, ctx, iq, pooled)
        return streamed

    def _mirror_checked(self, planner, prepare):
        def checked(meta, ctx):
            prepare(meta, ctx)
            _held_agree(planner.mirror)
            self.pages += _mirror_ok(planner.mirror, ctx.batch.plan)
        return checked

    def _keeping(self, cache, state):
        def kept(pages):
            self.states[cache] = out = state(pages)
            return out
        return kept

    def _mirrored(self) -> None:
        for cache, st in self.states.items():
            view, ratio = self.views[id(cache.host)], cache.host.tokens_per_unit
            computed = torch.as_tensor(self.engine.executor.seq_table.num_computed, device=st.tags.device).long()
            r, b, epoch = st.tags.long().unbind(1)                     # [layers, C] each
            row = r.clamp(min=0)
            upto = (computed[row] - ratio * b).clamp(max=ratio)
            live = (r >= 0) & (r < self.engine.cfg.max_seqs) & (epoch == st.epoch.long()[row]) & (upto > 0)
            for layer, slots in enumerate(live):
                slots = slots.nonzero().flatten()
                if not len(slots):
                    continue
                units = st.table.long()[row[layer, slots], b[layer, slots]]
                bad = _differ_upto(view(st.cache[layer][slots]), view(st.host[layer][units]), upto[layer, slots])
                assert not bad.any(), (cache.name, layer, slots[bad].tolist())
                self.mirrored += len(slots)

    def _held(self) -> torch.Tensor:
        computed, tables = self.engine.executor.seq_table.num_computed, self.engine.state.tables
        out = []
        for m in self.qsa:
            raw = (m._raw if m.streamed else m._idx[0], m._idx_layer()[0])
            for pool, t in ((m.attn._kv[0], m.attn.kv_layer()), raw):
                table = tables[pool.name.removeprefix("state.")]
                for slot in sorted(s.slot for s in self.engine.sched.running):
                    p = torch.arange(int(computed[slot]))
                    unit, off = torch.as_tensor(table.host[slot]).long()[p // table.page], p % table.page
                    for part in t if isinstance(t, tuple) else (t,):          # (q8_0: values and scales)
                        part = part[unit, :, :, off] if part.dim() == 5 else part[unit, off]
                        out.append(part.contiguous().view(torch.uint8).flatten())
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.uint8)

    def _checking(self, resolve):
        def checked(state, layer, blocks, seq, dense=None):
            self.stale += _stale(self.at["mixer"], state, layer, blocks, seq, self.at["positions"])
            self.dense += dense is not None
            return resolve(state, layer, blocks, seq, dense=dense)
        return checked

    def add(self, name: str, ids: list[int], max_tokens: int) -> None:
        self.rids[self.engine.add(ids, SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True,
                                                      logprobs=None if self.gpu else 1))] = name   # (graphs: none)

    def step(self) -> list[str]:
        out = []
        for d in self.engine.step():
            name = self.rids[d.rid]
            self.log.append(("out", (name, tuple(d.token_ids), tuple(d.logprobs.token) if d.logprobs else ())))
            if d.finish_reason is not None:
                self.done.add(name)
            out.append(name)
        table, held = self.engine.executor.seq_table, self._held().cpu()
        self.log.append(("drafts", torch.cat([table.draft_tokens.flatten(), table.n_draft]).cpu()))
        self.log.append(("held", hashlib.sha256(held.view(torch.uint8).numpy()).hexdigest() if self.gpu else held))
        self._mirrored()
        return out


def _differ_upto(a, b, upto: torch.Tensor) -> torch.Tensor:
    """Units' KV pairwise (a tensor [n, …, page, D], or q8_0's values and scales): whether each pair's bytes differ
    at their first `upto` [n] positions."""
    bad = torch.zeros(len(upto), dtype=torch.bool, device=upto.device)
    for x, y in zip(*((t,) if isinstance(t, torch.Tensor) else t for t in (a, b)), strict=True):
        ne = (x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).flatten(1, -3).any(-1).any(1)
        bad |= (ne & (torch.arange(ne.shape[1], device=ne.device) < upto[:, None])).any(1)
    return bad


def _stale(mixer, state, layer: int, blocks, seq, positions) -> int:
    """Entries of a resolve that are epoch misses and whose slot's bytes differ from the host unit's at a position ≤
    the query's."""
    r, b = seq.long()[:, None].expand_as(blocks), blocks.long()
    valid = (r >= 0) & (b >= 0)
    rows, cols = r.clamp(min=0), b.clamp(min=0)
    s = state.maps[layer][rows, cols].long()
    valid &= s >= 0
    tags = state.tags[layer].long()[:, s.clamp(min=0)]                 # [3, T, W]
    miss = valid & (tags[0] == r) & (tags[1] == b) & (tags[2] != state.epoch.long()[rows])
    t, w = miss.nonzero(as_tuple=True)
    if not len(t):
        return 0
    ratio = mixer.ratio
    upto = (positions.long()[t] - ratio * b[t, w] + 1).clamp(max=ratio)
    units = state.table.long()[rows[t, w], cols[t, w]]
    view = mixer.attn.kv_view
    return int(_differ_upto(view(state.cache[layer][s[t, w]]), view(state.host[layer][units]), upto).sum())


def _held_agree(m) -> None:
    """§6: a hosted mirror's partitions hold, by the store's count, the entries their pages need (`need`'s answers
    granted whole)."""
    host = m.tenant.home is not None and m.tenant.home[0] == "arena" and tenants.registry(m.ctx).host
    for b in host.tenancy.blocks if host else ():
        if b.tenant is m.tenant and b.part is not None:
            assert b.held == b.entries(m.parts[b.part].held * m.unit), (b.label, b.held, m.parts[b.part].held)


def _mirror_ok(m, plan) -> int:
    """docs/dev/v1-arena-tables.md §6, before a step reads them: each selecting row's mirror pages carry (host unit,
    generation) and hold the host units' bytes at the blocks the row completed before the step. Returns the pages
    compared."""
    table, gens, _ = m.live
    host = m.ctx.state(m.spec.name, m.spec.layers[0])[1]
    host = host.view(torch.uint8, (host.capacity, m.layers, m.blocks, -1))
    ratio, n = m.page // m.blocks, 0
    for slot, start, count in zip(plan.slots.tolist(), plan.start_upper.tolist(), plan.n_query.tolist(), strict=True):
        if slot >= m.slots or start + count <= m.limit:
            continue
        cols, done = -(-(start + count) // m.page), start // ratio
        pages, held = m.pages_of(slot, cols), table[slot, :cols].astype(np.int64)
        assert (m.tags[pages] == np.stack([held, gens[held]], axis=1)).all(), (m.group, slot, start)
        for c in range(-(-done // m.blocks)):
            k = min(done - c * m.blocks, m.blocks)
            mirrored = m.view[int(pages[c])].view(m.layers, m.blocks, -1)[:, :k].cpu()    # (a GPU harness's too)
            assert torch.equal(mirrored, host[int(held[c]), :, :k]), (m.group, slot, start, c)
            n += 1
    return n


def _trace(runs: list[_Recorder], on_step=lambda: None) -> None:
    """The trace, the first engine's outputs deciding when each event happens, the same for every engine; its
    prompts random ids below the specials, p0 and p1 with PLE's EOS (its window cuts there). `on_step()` after each
    step."""
    g = torch.Generator().manual_seed(7)
    p0, p1, p2, p3 = (torch.randint(0, q.ENDOFTEXT, (128,), generator=g).tolist() for _ in range(4))
    p0[40] = p1[71] = q.ENDOFTEXT

    def every(fn):
        for r in runs:
            fn(r)
    every(lambda r: r.add("A", p0[:70], 10))
    events, steps = set(), 0
    while any(r.engine.has_work() for r in runs) or "E" not in events:
        outs = [r.step() for r in runs]
        on_step()
        steps += 1
        assert all(o == outs[0] for o in outs) and steps < 400, (steps, outs)
        done, out = runs[0].done, outs[0]
        if "A" in out and "B" not in events:                        # A's prompt published: slot 1's first request
            events.add("B")
            every(lambda r: r.add("B", p0[:100], 8))
        if {"A", "B"} <= done and "C" not in events:                # two identical prompts at once: a publish swap
            events.add("C")
            every(lambda r: (r.add("C1", p1[:90], 6), r.add("C2", p1[:90], 16)))
        if "C1" in done and "Z" not in events:                      # C1's slot, the step after: A's prefix
            events.add("Z")
            every(lambda r: r.add("Z", p0[:64] + p2[:21], 8))
        if "Z" in out and "C2" not in done and "preempt" not in events:
            events.add("preempt")
            every(lambda r: r.engine.sched._preempt(r.engine.sched.running[-1]))
        if {"Z", "C2"} <= done and "W" not in events:               # its last prompt chunk published …
            events.add("W")                                         # (a short row beside it)
            every(lambda r: (r.add("W", p2[:128], 4), r.add("Q", p3[20:30], 6)))
        if "W" in done and "W2" not in events:                      # … parked, then reloaded
            events.add("W2")
            every(lambda r: r.engine.state.index.evict("kv", r.engine.state.index.pools["kv"].capacity))
            every(lambda r: r.add("W2", p2[:128] + p0[:9], 6))
        if "W2" in done and "D" not in events:                      # dense cached steps, the layers' CLOCKs apart
            events.add("D")                                         # (short admissions: parked holds returned)
            every(lambda r: (r.add("D1", p3[:5], 3), r.add("D2", p3[64:70], 4)))
        if {"D1", "D2"} <= done and "R" not in events:              # W2's conversation resumed after the return
            events.add("R")
            every(lambda r: r.add("R", p2[:128] + p0[:9] + p1[:40], 6))
        if "R" in done and "T8" not in events:                      # an 8-token turn on the long row
            events.add("T8")
            every(lambda r: r.add("T8", p2[:128] + p0[:9] + p1[:48], 4))
        if "T8" in done and "E" not in events:
            # a slot's next request: its prefix (2 blocks) loaded from the tier into fresh units, then one token, in a
            # graphed step's shape (where only a row whose epoch moved has the last request's columns rechecked)
            events.add("E")
            every(lambda r: r.engine.state.index.evict("kv", r.engine.state.index.pools["kv"].capacity))
            every(lambda r: r.add("E", p2[:128] + p3[100:101], 4))


def _same(a: list, b: list) -> None:
    assert len(a) == len(b), (len(a), len(b))
    for i, ((ka, x), (kb, y)) in enumerate(zip(a, b, strict=True)):
        assert ka == kb and (torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y), (i, ka)


@pytest.fixture(scope="module")
def traced(model):
    """The engines through the trace in step: their recorders and budgets, by name."""
    built = {name: _build(model, name) for name in ENGINES}
    runs = {name: _Recorder(engine) for name, (engine, _) in built.items()}
    steps = runs["arena"].steps = _Steps()                         # (S's lends by the store's mode)
    steps.attach(built["arena"][0])
    try:
        _trace(list(runs.values()))
        yield runs, {name: budget for name, (_, budget) in built.items()}
    finally:
        for engine, _ in built.values():
            engine.close()


def test_streamed_is_bitwise_resident_through_the_trace(traced):
    runs, _ = traced
    host = runs["pool"]
    for a, b in itertools.combinations(runs.values(), 2):
        _same(a.log, b.log)
    assert {k for k, _ in host.log} == {"logits", "draft", "out", "drafts", "held"}
    counts = {}
    for cache in _caches(host.engine):
        for k, v in cache.kernel.counts.items():
            counts[k] = counts.get(k, 0) + v
    tier = host.engine.tier.stats()
    assert counts["evictions"] > 0 and host.stale > 0 and tier["loaded_blocks"] > 0 and host.mirrored > 0, (
        counts, host.stale, tier, host.mirrored)
    assert host.dense > 0                                           # dense cached steps' resolves
    stats = host.engine.stats()
    accepting = {key[1] for key, n in host.engine.spec_counts.items() if isinstance(key, tuple) and n}
    assert stats["prefix_tokens_saved"] > 0 and host.swaps > 0 and stats["preemptions"] > 0, (stats, host.swaps)
    assert 0 in accepting and max(accepting) > 0, stats             # drafts rejected and accepted
    dma = {k: n - host.dma0.get(k, 0) for k, n in _dma(host.engine).items()}            # the trace's own steps
    for name in ENGINES.keys() - {"device"}:                     # §6's invariants held, and were exercised
        stats = runs[name].engine.stats()
        mirror = {k.rsplit(".", 1)[1]: n for k, n in stats.items() if k.startswith("std.mixers.qsa.mirror[idx].")}
        assert runs[name].pages > 0 and mirror["refilled"] > 0 and mirror["reused"] > 0, (name, mirror)
    arena = runs["arena"].engine
    store, stats = arena.ctx.shared_objects[KEY], arena.stats()
    mirror = {k.rsplit(".", 1)[1]: n for k, n in stats.items() if k.startswith("std.mixers.qsa.mirror[idx].")}
    lends = sum(n for k, n in stats.items() if k.startswith("std.mixers.qsa.staging[") and k.endswith(".lends"))
    assert all(mirror[k] for k in ("grows", "parks", "resumes", "returns")), mirror
    assert store.tenancy.lending and all(store.tenancy.counts.values()) and lends > 0, (store.tenancy.counts, lends)
    assert runs["arena"].steps.lends[None] > 0, runs["arena"].steps.lends     # S lent in the store's mode None
    assert _stacks_mirrored(store)                                  # the host mirror is the device's (idle now)
    assert all(dma[f"{g}.{k}_steps"] for g in ("kv", "idx_raw") for k in ("dma", "sm")) and dma["mtp.kv.dma_steps"], dma
    _shipped_locks_key_every_host_unit(arena)


def _shipped_locks_key_every_host_unit(engine) -> None:
    """No shipped QSA lock (the qwen4_exp plugin's: Qwen4, Qwen3.8-Flash-Next; each card's latest) can hit the stop
    `test_a_unit_keyed_arena_home_short_of_the_host_units_is_refused` pins: its host units — H at most `max_seqs ×
    max_model_len` rounded up to the core block (the prefix index's lcm of the paged pages and the specs' alignments,
    the tiny Qwen4's: the same plugin), plus the null unit — fit the unit-keyed own-tail R the store sizes for the
    mirror (`engine`: the trace's arena engine)."""
    page = next(p.mirror.page for p in engine.executor.planners.values() if isinstance(p, units.MirrorPlanner))
    block = engine.state.index.block
    plans = pathlib.Path(__file__).resolve().parents[2] / "plans"
    dirs = {p.parent for pattern in ("*/Qwen4-*/*/*/*/*.lock", "*/Qwen3.8-Flash-Next-*/*/*/*/*.lock")
            for p in plans.glob(pattern)}
    assert len(dirs) >= 6, dirs                             # (the four cards' Qwen4 locks, both Flash-Next locks)
    for d in dirs:
        lock = max(d.glob("*.lock"), key=lambda p: int(p.stem))
        cfg = tomllib.loads(lock.read_text())["engine"]
        assert cfg["page_size"] == engine.cfg.page_size, lock         # (the block's page: the tiny one's)
        tokens = cfg["max_seqs"] * cfg["max_model_len"]
        host = -(-tokens // block) * block // page + 1
        r = tenancy._unit_keyed(tenants.Tenant("qsa.mirror[idx]", None, 1, cfg["max_seqs"],
                                               -(-cfg["max_model_len"] // page), {}))    # (Mirror's registration)
        assert host <= r, (lock, host, r)


class _Diverged(AssertionError):
    pass


def _each_step(rec: _Recorder, reference: list):
    """An `on_step` comparing what the step added to `rec`'s log with the reference record's same entries."""
    done = [0]

    def on_step(*_):
        new, done[0] = rec.log[done[0]:], len(rec.log)
        try:
            _same(reference[done[0] - len(new):done[0]], new)
        except AssertionError as e:
            raise _Diverged(str(e)) from None
    return on_step


# A plant's first harmful step is its counter's first fire at a step, but: one caught at the build where it fired is
# harmful there; one whose counter names its first bad step (the store's plants; not the build's profile steps) harms
# there; NEXT_READ's write harms its first reader, the next step; LAYOUT's layout harms at S's first lend; LEGACY's
# (the pre-bundle plants, whose counters count every fire, harmful or not) must be caught at or after their first fire
NEXT_READ = ("mirror_write_host_only",)
LAYOUT = ("staging_over_r",)
LEGACY = ("dma_last_run_kv", "dma_last_run_raw", "dma_no_part", "dma_no_raw_gather", "mtp_no_mirror",
          "no_seed_refresh", "no_epoch")


class _Steps:
    """A plant judged at its first harmful step (docs/dev/v1-arena-tables.md §6): the engine's plan steps — the one
    launched (a failure inside the engine's step from its `before_launch` on is its), the one committing (a failure
    in its commit), the last committed (what a compare after the step reads) —, and by the plant's own counter
    (`planted.collections.Counter`, while `counting`) the step of its first fire (-1: the build), of the first
    bad step it names and of S's first lend; `lends`: S's lends by the store's mode for the step."""

    def __init__(self) -> None:
        self.at = {"launched": -1, "committing": None, "committed": -1, "in_step": False}
        self.first: dict[str, int] = {}
        self.lends: collections.Counter = collections.Counter()

    @contextlib.contextmanager
    def counting(self):
        from holon_judge import planted

        at, first, real = self.at, self.first, planted.collections

        class Fired(collections.Counter):
            def __setitem__(self, key, value):
                if value:
                    first.setdefault("any", at["launched"])
                    if at["launched"] >= 0:
                        first.setdefault("step", at["launched"])
                super().__setitem__(key, value)

            def setdefault(self, key, value=None):
                if key == "first bad step" and at["launched"] >= 0:
                    first.setdefault("bad", int(value))
                return super().setdefault(key, value)
        planted.collections = types.SimpleNamespace(**(vars(collections) | {"Counter": Fired}))
        try:
            yield self
        finally:
            planted.collections = real

    def attach(self, engine: Engine) -> None:
        at, step, commit = self.at, engine.step, engine._commit
        engine.executor._before.insert(0, lambda plan: (at.update(launched=int(plan.step)), ([], []))[1])
        if (store := engine.ctx.shared_objects.get(KEY)) is not None:
            pull = store.tenancy.pull

            def pulled(plan):
                lend = pull(plan)
                if lend is not None:
                    self.lends[store._mode] += 1
                    self.first.setdefault("lend", int(plan.step))
                return lend
            store.tenancy.pull = pulled

        def stepping():
            at["in_step"] = True
            out = step()
            at["in_step"] = False
            return out

        def committing(inflight):
            at["committing"] = int(inflight.plan.step)
            out = commit(inflight)
            at["committing"], at["committed"] = None, int(inflight.plan.step)
            return out
        engine.step, engine._commit = stepping, committing

    def caught(self) -> int:
        at = self.at
        return at["committing"] if at["committing"] is not None else at["launched"] if at["in_step"] else \
            at["committed"]

    def harmful(self, plant: str, caught: int) -> int | None:
        """The step `plant` first harms at (the rules above `_Steps`)."""
        first = self.first
        if caught == first.get("any") == -1:
            return -1
        if plant in LEGACY:
            return caught if caught >= first.get("any", caught + 1) else None
        if plant in LAYOUT:
            return first.get("lend")
        step = first.get("bad", first.get("step"))
        return None if step is None else step + (plant in NEXT_READ)


PLANTS = {plant: "pool" for plant in (
    "no_mirror", "mtp_no_mirror", "no_seed_refresh", "stale_map", "no_epoch", "no_materialize_bump",
    "select_bound_short",
    "dma_last_run_kv", "dma_last_run_raw", "dma_no_part", "dma_no_raw_gather", "qsa_meta_off_by_one",
    "qsa_dense_rows_skip", "mirror_tag_ignores_generation", "mirror_epoch_ignored", "mirror_write_host_only")} | {
    plant: "arena" for plant in ("mirror_window_short", "partition_missing", "arena_hold_keeps_expert",
                                 "staging_over_r", "staging_down_pooled", "held_unfiltered")}
# (need_graphed and staging_lend_unborrowed: S's toy-tenant tests, which bite them — here no step need answers is
# graphed, and the one mode-None lend admits no miss)


@pytest.mark.slow
@pytest.mark.parametrize("plant", list(PLANTS))
def test_plants_fail(model, traced, plant):
    """Acceptance 1(e) and docs/dev/v1-arena-tables.md 5(e): each plant (judge/holon_judge/planted.py) fails the
    trace, run by a streamed engine alone against the resident engine's record compared every step, at the step it
    first harms at (`_Steps`: by an invariant, the store's or D4's assertion, or that step's compare; slow: plants
    run at a step's close)."""
    from holon_judge.planted import PLANTS as ALL

    runs, budgets = traced
    steps = _Steps()
    with steps.counting(), ALL[plant](), pytest.raises((AssertionError, RuntimeError)) as failed:
        engine, _ = _build(model, PLANTS[plant], budgets[PLANTS[plant]])
        try:
            run = _Recorder(engine)
            steps.attach(engine)
            _trace([run], _each_step(run, runs["device"].log))
            assert PLANTS[plant] != "arena" or _stacks_mirrored(engine.ctx.shared_objects[KEY])     # (idle now)
        finally:
            engine.close()
    caught = steps.caught()
    assert caught == steps.harmful(plant, caught), (caught, steps.first, str(failed.value)[:300])


def test_a_streamed_start_mixing_row_kinds_is_refused(model):
    with pytest.raises(PluginError, match="mixes_row_kinds"):
        Engine(_config(model, "host", 64 << 20, chunk_with_decode=8, max_draft_tokens=0, slots={}))
    ctx = lambda **o: types.SimpleNamespace(options={"max_model_len": 131_072, "chunk_with_decode": 0,   # noqa: E731
                                                     "plugins": {"qsa.kv": "auto"}} | o, host_left=lambda: 1 << 30)
    assert stream.streamed(ctx()) and not stream.streamed(ctx(chunk_with_decode=8))
    assert not stream.streamed(ctx(max_model_len=65_536))
    none = ctx()
    none.host_left = lambda: None
    assert not stream.streamed(none)
    device = lambda **o: ctx(plugins={"qsa.kv": "device"}, **o)                  # noqa: E731
    assert stream.device_hint(device()) and not stream.device_hint(device(max_model_len=65_536))
    assert not stream.device_hint(ctx()) and not stream.device_hint(none)


def test_a_unit_keyed_arena_home_short_of_the_host_units_is_refused(model):
    """A layout that cannot lend (`moe.cache` *=0.5 here) keys the mirror by host unit in the store's own tail: a home
    with a page fewer than the host units raises at the mirror's first sync, naming `qsa.mirror=pool`."""
    homes, (mode, plugins, over) = tenancy.Tenancy._own_homes, ENGINES["arena"]

    def short(self, base, at):
        homes(self, base, at)
        for t in self.hosted:
            if t.parts:
                t.home = (*t.home[:2], t.home[2][:1], t.home[3])
    small = (mode, plugins | {"moe.cache": "*=0.5"}, over)
    with mock.patch.object(tenancy.Tenancy, "_own_homes", short), mock.patch.dict(ENGINES, arena=small), \
            pytest.raises(RuntimeError, match="qsa.mirror=pool"):
        _build(model, "arena")


def test_staging_holds_a_request_from_materialize(model):
    """Passes stage a row at once, so the staging region holds `max_model_len`'s blocks and the null unit (65 units)
    from materialize on: S's `lend_bytes`, a host layout short of which is refused inside the start, before ready; and
    the fallback pool's floor (the `pool` engine: no host)."""
    register, admit, seen = tenants.Registry.register, tenancy.Tenancy.admit, {}

    def noted(self, name, *a, lend_bytes=0, **kw):
        seen[name] = (lend_bytes, a[4])
        return register(self, name, *a, lend_bytes=lend_bytes, **kw)

    def half(self, ctx):                        # S's entries sized for half its bytes
        lenders = [t for t in self.registry.tenants if t.lend_bytes]
        for t in lenders:
            t.lend_bytes //= 2
        try:
            admit(self, ctx)
        finally:
            for t in lenders:
                t.lend_bytes *= 2
    with mock.patch.object(tenants.Registry, "register", noted):
        for home in ("arena", "pool"):
            mode, plugins, over = ENGINES[home]
            with contextlib.closing(Engine(_config(model, mode, 64 << 20, plugins, **over))) as engine:
                staging = _caches(engine)[0].staging
                assert staging.tenant.home[0] == home and staging.capacity - staging.slab.capacity >= 65, home
    staged = {name: (n // int(name[12:-1]), pool[name]) for name, (n, pool) in seen.items() if "staging[" in name}
    assert staged and all(n >= 65 and pool.get("min_units", 0) >= 65 for n, pool in staged.values()), staged
    mode, plugins, over = ENGINES["arena"]
    with mock.patch.object(tenancy.Tenancy, "admit", half), pytest.raises(RuntimeError, match="pages of .* B for"):
        Engine(_config(model, mode, 64 << 20, plugins, **over))


def test_the_mirror_table_follows_its_partitions_rows():
    """D4: the mirror table maps each row to its partition's held pages and nothing else — a partition parked, or
    taken by another row at the same hold (the trace's parks and takes all change a hold too), or its hold resized;
    a hold grows past a row's columns by the hold window, but never past `max_model_len`'s columns (a partition is
    whole arena entries, so it may have more pages), and a verify row padded into the overflow column (the null
    unit) holds no page for it — nor would a real unit there: a row's columns stop at `max_model_len`'s."""
    m = object.__new__(mirror.Mirror)
    m.slots, m.group, m.map, m.table, m.built, m.rows = 2, "idx", None, None, None, {}
    m.counts, m.tags, m.answered = collections.Counter(), np.full((12, 2), -1), set()
    m.live = (np.array([[0, 1, 2, 9]] * 3, dtype=np.int32), None, np.zeros(3, dtype=np.int32))   # (3 columns and an
    m.ctx = types.SimpleNamespace(static=lambda name, shape, dtype: torch.empty(shape, dtype=dtype))  # overflow's null)
    m.home, m.limit, m.page, m.unit, m.cols, m.window, m.null = ("arena",), 0, 16, 1, 3, 2, 9
    m.parts = [mirror._Part(np.arange(6) + 6 * i, held=2) for i in range(2)]
    m.parts[0].row = 0
    assert m.mirror_table(None)[:2].tolist() == [[0, 1, -1, -1], [-1] * 4]
    m._park(0)
    assert m.mirror_table(None)[:2].tolist() == [[-1] * 4] * 2
    m.parts[1].row = 0
    assert m.mirror_table(None)[:2].tolist() == [[6, 7, -1, -1], [-1] * 4]
    m._resize(1, 3)
    assert m.mirror_table(None)[:2].tolist() == [[6, 7, 8, -1], [-1] * 4]
    m._resize(1, 2)
    plan = types.SimpleNamespace(slots=np.array([0]), start_upper=np.array([40]), n_query=np.array([1]), n_decode=1,
                                 n_logits=np.array([1]), row_kind=None, step=1)         # its third column
    assert m.need(plan) == {"hold": {0: 0, 1: 3}}
    assert m.mirror_table(plan)[:2].tolist() == [[6, 7, 8, -1], [-1] * 4]
    verify = types.SimpleNamespace(**vars(plan) | dict(start_upper=np.array([47]), n_query=np.array([4]), step=2))
    assert m.need(verify) is None and len(m.pages_of(0, m._cols(0, 51))) == 3
    m.live[0][1] = [0, 1, 2, 5]                 # (a real unit past them: the clamp, not the null trim, stops it)
    assert m._cols(1, 51) == 3


def _splits(engine: Engine) -> int:
    return sum(n for k, n in engine.stats().items() if k.startswith("std.mixers.qsa.staging[") and
               k.endswith(".split_steps"))


@pytest.mark.parametrize("prompt, tight, rows, prefix", [(250, False, 2, 0), (250, False, 2, 200),
                                                         pytest.param(160, True, 1, 0, marks=pytest.mark.slow),
                                                         pytest.param(60, True, 1, 0, marks=pytest.mark.slow)])
def test_a_partition_never_holds_past_its_rows_columns(model, prompt, tight, rows, prefix):
    """A request whose prompt and output reach `max_model_len` exactly, drafting to the end (a verify row padded into
    the overflow column) — its hold growing over prompt chunks (250: to the end in prefill; 160: then decode) or over
    decode steps (60: from its fourth column on), across the arena entries a partition is made of (25 pages here, in
    runs of an entry's; `tight`: cut to `max_model_len`'s 16, the least the store gives) — never holds more pages than
    `max_model_len`'s columns, and serves to the end. Two such requests at once (the host KV holds both) read more
    blocks in a step than S holds (one request's): those steps run in passes; sharing a cached `prefix`, their blocks
    pass S only summed, not as one set: one pass."""
    mode, plugins, over = ENGINES["arena"]
    engine = Engine(_config(model, mode, 64 << 20, plugins, **over))
    sync, table, plan_of = mirror.Mirror.sync, mirror.Mirror.mirror_table, stream._Cache.staging_plan
    held, over_s = [], []

    def cut(self):
        if (ok := sync(self)) and tight:
            for p in self.parts:
                p.pages = p.pages[:self.cols]
        return ok

    def checked(self, plan):                    # each step's holds against max_model_len's columns
        held.append((max((p.held for p in self.parts if p.row is not None), default=0), self.cols))
        return table(self, plan)

    def staged(self, batch, pages, ratio):      # a step's blocks, summed over its rows, past S's room; its unions
        p = batch.plan
        reads = -(-(p.start_upper.astype(np.int64) + p.n_query) // ratio)
        with mock.patch.object(stream.np, "union1d", wraps=np.union1d) as union:
            out = plan_of(self, batch, pages, ratio)
        over_s.append((int(reads.sum()) > self.staging.room(p.step), union.call_count))
        return out
    try:
        with mock.patch.object(mirror.Mirror, "sync", cut), mock.patch.object(mirror.Mirror, "mirror_table", checked), \
                mock.patch.object(stream._Cache, "staging_plan", staged):
            c = torch.randint(1, 1000, (prefix,), generator=torch.Generator().manual_seed(1)).tolist()
            if prefix:                          # (cached first: both rows read its host units)
                engine.generate([c], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
            ids = [c + torch.randint(1, 1000, (prompt - prefix,), generator=torch.Generator().manual_seed(prompt + i))
                   .tolist() for i in range(rows)]
            out = engine.generate(ids, SamplingParams(temperature=0.0, max_tokens=256 - prompt, ignore_eos=True))
            splits = _splits(engine)
    finally:
        engine.close()
    assert [len(o) for o in out] == [256 - prompt] * rows and (splits > 0) == (rows > 1 and not prefix), (out, splits)
    assert any(o for o, _ in over_s) == (rows > 1) and not any(n for o, n in over_s if not o), over_s
    assert all(n <= cols for n, cols in held) and max(n for n, _ in held) == 16, held


FUZZ_SEEDS = int(os.environ.get("HOLON_QSA_FUZZ_SEEDS", "12"))   # the slow suite's; more to search further


def _fuzz_case(seed: int) -> dict:
    """A random deployment and request stream, its corner forced by `seed % 4`: (0) the arena, partitions cut to
    `max_model_len`'s pages, two or more slots (both partitions live), but one at `seed % 8 == 0` (the second long
    request takes the first's parked partition: `taken`); (1) the arena, the host KV H at 2–4 × `max_model_len`
    (`paged_min_tokens`), two or more slots, long prompts past 200 (steps in passes: S holds one request's blocks);
    (2) the own pool, the context clamped below `max_model_len` (H < it, the pools' tokens H); (3) any. Every stream:
    two long requests at once to exactly the length limit (drafting to it); once both are done, a resume of the last
    (its parked partition taken by its prefix: `resumes`); a short one (parked holds returned); then resumes of any
    earlier request, more long ones and short ones, arriving apart."""
    r = np.random.default_rng(seed)
    corner = seed % 4 if seed % 4 < 3 else int(r.integers(3))
    case = dict(seed=seed, home="pool" if corner == 2 else "arena", tight=corner == 0 or bool(r.integers(2)) and
                corner == 3, slots=1 if seed % 8 == 0 else int(r.integers(1 if corner > 1 else 2, 5)),
                window=str(r.choice([16, 32, 8192])), floor=int(r.integers(2, 5)) * 256 if corner == 1 else None,
                clamp=int(r.choice([128, 192, 208])) if corner == 2 else None)
    case["stream"] = [(int(r.integers(0, 3)), int(r.integers(200 if corner == 1 else 100, 255)), "long")
                      for _ in range(2)]
    case["stream"] += [(0, 0, "resume last"), (int(r.integers(2, 6)), int(r.integers(4, 16)), "short")]
    kinds = r.choice(["resume", "long", "short"], p=[0.45, 0.4, 0.15], size=int(r.integers(3, 7))).tolist()
    case["stream"] += [(int(r.integers(0, 16)), int(r.integers(30, 240)), kind) for kind in kinds]
    return case


def _fuzz_run(model: pathlib.Path, case: dict) -> list:
    """Serve `case` (`_fuzz_case`): each request at its step, to exactly the length limit (a resume: the first tokens
    of an earlier request's, then new ones); returns each request's prompt and output lengths and the limit, and the
    corners seen: the most partitions live at once, a hold of every column, resumes, stale takes, the length limit
    and H."""
    mode, plugins, over = ENGINES[case["home"]]
    plugins = plugins | {"qsa.hold_window": case["window"]}
    over = dict(over, max_seqs=case["slots"], paged_min_tokens=case["floor"])
    budget = 64 << 20
    if case["clamp"]:
        probe = Engine(_config(model, mode, budget, plugins, **over))
        budget = sum((case["clamp"] // p.tokens_per_unit + p.has_null) * p.unit_bytes if p.tokens_per_unit else
                     p.capacity * p.unit_bytes for p in probe.ledger.pools.values() if not p.host)   # (no spare)
        probe.close()
    engine = Engine(_config(model, mode, budget, plugins, **over | {"clamp_context": bool(case["clamp"])}))
    sync = mirror.Mirror.sync

    def cut(self):
        if (ok := sync(self)) and case["tight"]:
            for p in self.parts:
                p.pages = p.pages[:self.cols]
        if ok:
            seen["live"] = max(seen["live"], sum(p.row is not None for p in self.parts))
            seen["full"] |= any(p.held == self.cols for p in self.parts)
            seen["resumes"] = max(seen["resumes"], self.counts["resumes"])
            seen["taken"] = max(seen["taken"], self.counts.get("taken", 0))   # (.get: a base mirror has none)
        return ok
    limit, rng = engine.cfg.max_model_len, np.random.default_rng(case["seed"])
    seen = dict(live=0, full=False, resumes=0, taken=0, limit=limit, H=engine.ledger.host_fit.get("tokens", 0))
    dense = next(o.limit for o in engine.shared if isinstance(o, mirror.Mirror))
    pending, seqs, out, done, step = list(case["stream"]), [], {}, set(), 0
    try:
        with mock.patch.object(mirror.Mirror, "sync", cut):
            while pending or len(done) < len(out):
                while pending and (not out or pending[0][0] <= step) and (
                        pending[0][2] != "resume last" or len(done) == len(out)):      # (after all are done)
                    _, n, kind = pending.pop(0)
                    if kind == "short":
                        ids, total = rng.integers(1, 1000, max(1, dense - n % 16)).tolist(), dense
                    elif kind.startswith("resume") and seqs:
                        old = seqs[-1 if kind == "resume last" else int(rng.integers(len(seqs)))]
                        ids, total = old[:min(len(old) - 1, limit - 2)] + rng.integers(1, 1000, 2).tolist(), limit
                    else:
                        ids, total = rng.integers(1, 1000, min(n, limit - 1)).tolist(), limit
                    ids = ids[:total - 1]
                    rid = engine.add(ids, SamplingParams(temperature=0.0, max_tokens=total - len(ids),
                                                         ignore_eos=True))
                    out[rid] = (ids, [], total)
                    step = 0
                for d in engine.step():
                    out[d.rid][1].extend(d.token_ids)
                    if d.finish_reason is not None:
                        done.add(d.rid)
                        if len(ids := out[d.rid][0] + out[d.rid][1]) > dense:
                            seqs.append(ids)
                step += 1
        seen["splits"] = _splits(engine)
    finally:
        engine.close()
    return [(len(ids), len(o), total) for ids, o, total in out.values()], seen


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(FUZZ_SEEDS))
def test_streamed_qsa_serves_random_streams_to_their_end(model, seed):
    """Random deployments (`_fuzz_case`: 1–4 slots, the host KV from below to 4 × `max_model_len`, hold windows small
    and default, the arena — its partitions cut to the least — and the own pool, a clamped context) and request
    streams (`_fuzz_run`): no step raises, and every request runs to the length limit (a short one: the dense one).
    A failure names the case: `_fuzz_case(seed)` rebuilds it."""
    case = _fuzz_case(seed)
    try:
        served, seen = _fuzz_run(model, case)
    except Exception as e:
        raise AssertionError(f"case {case}: {type(e).__name__}: {e}") from e
    assert served and all(n + o == total for n, o, total in served), (case, served)
    print(f"fuzz case {seed}: {seen}")
    if case["home"] == "arena":                         # (the forced corners reached)
        assert seen["full"] and seen["resumes"] and seen["live"] >= min(case["slots"], 2), (case, seen)
        assert seen["taken"] or seed % 8, (case, seen)
    assert seen["splits"] or seed % 4 != 1, (case, seen)          # (H > the limit: steps in passes)
    assert seen["limit"] < 256 or not case["clamp"], (case, seen)
    assert case["floor"] is None or seen["H"] > 256, (case, seen)


def test_a_named_rope_table_left_unfilled_is_refused(model):
    """D7: the pooled keys rotate by the table the index rope's kernel names, which that kernel fills; one it left
    unfilled (a rope@1 provider breaking the contract) is refused at the build."""
    from holon_std.ops.units import Rope

    with mock.patch.object(Rope, "fusion_facts", lambda self: {"cos_sin": "test.unfilled_cos_sin"}), \
            pytest.raises(ValueError, match="is not filled"):
        _build(model, "device")
