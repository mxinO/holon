"""The tiered store as `std.tenants@1`'s host (docs/dev/v1-arena-tables.md D2, D3, D6) and the ring's last call (D12),
on the CPU providers: a toy tenant (`_Toy`) holds partitions of the expert arena's R and borrows S's first entries,
and the outputs stay the resident store's bit for bit. The GPU's (5(c)) is `test_moe_engine_loan.py`'s."""
import contextlib
from unittest import mock

import numpy as np
import pytest
import torch
from holon_std.moe.offload import KEY
from holon_std.tiered import tenancy
from holon_std.tiered.ring import ROUNDS, Lent
from holon_std.tiered.store import TieredStore, lend_room
from holon_std.tiered.tenancy import Tenancy, _spare_owners
from holon_testing.gguf_files import write
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from .moe_engine_common import (
    TENANT_PLANTS,
    Q,
    _engine,
    _free_holders,
    _gguf_and_dense,
    _planted_tenancy,
    _served,
    _stacks_mirrored,
    _tenant_layout,
    _toy_tenant,
)

TAIL = {"moe.store": "std.moe.offload@1", "moe.cache": "*=0.75", "moe.ring_tokens": 10, "moe.ring_lend": "tail"}


@pytest.fixture(scope="module")
def paired_moe(tmp_path_factory):
    """64 experts, top-4, four layers: gate/up Q8_0 (the tail's class) paired with down Q4_0 (layers 0-1) and Q8_0
    (2-3), as Qwen4's gate/up Q4_K with down Q5_K and Q6_K; its prompts and the resident store's outputs."""
    torch.manual_seed(3)
    cfg = Qwen3MoeConfig(vocab_size=512, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         num_experts=64, num_experts_per_tok=4, norm_topk_prob=True, tie_word_embeddings=False,
                         eos_token_id=None)
    path = tmp_path_factory.mktemp("paired_moe")
    model = Qwen3MoeForCausalLM(cfg)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.mul_(8)
            layer.mlp.experts.gate_up_proj.mul_(20)
            layer.mlp.experts.down_proj.mul_(5)
    model.save_pretrained(path / "hf")
    write(path / "hf", path / "moe.gguf", Q.Q8_0, types={"0.ffn_down_exps": Q.Q4_0, "1.ffn_down_exps": Q.Q4_0})
    prompts = [torch.randint(0, 512, (n,)).tolist() for n in (3, 17, 8, 25)]
    return path / "moe.gguf", prompts, _served(_engine(path / "moe.gguf", state_memory=1 << 24), prompts)


@pytest.mark.parametrize("policy", ["placement.lfu@1", pytest.param("placement.promote@1", marks=pytest.mark.slow)])
def test_a_tenant_holds_and_borrows_arena_entries_and_the_outputs_stay_bitwise(paired_moe, policy):
    """D2, D3, D6: a toy tenant's two partitions grow, shrink and return, its S is lent in ring, staging and decode
    steps (mode None: call 0 only), under F11 and under F10 (a grant releases its range's spares, `lend_range`); every
    page it held and every S unit a step borrowed keeps its bytes (no expert, ring or staging slot written over them),
    and the experts keep theirs: the outputs are the resident store's. §6's invariants hold every step (each entry held,
    stacked or mapped whole — one of them —, held = the holds, each step's held count its pool's, no held slot or lent S
    slot pooled), and the host mirror (map and stacks) is the device's."""
    from holon_judge.placement import route_dump

    file, prompts, want = paired_moe
    with _toy_tenant(part=12_000, lend=9_000, also=(8_000, 0, 1536)) as toys, _planted_tenancy(None):
        engine = _engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4,
                         plugin_options=TAIL | {"moe.placement": policy})
        store, toy = engine.ctx.shared_objects[KEY], toys[-1]
        assert store.lending and store.tenancy.lending and all(t.tenant.home[0] == "arena" for t in toys)
        assert not len(toys[0].tenant.home[3]) and len(toy.tenant.home[3])         # S: the lender's alone
        _tenant_layout(store)
        assert store.arena.pref_units * store.granule >= store.tenancy.nbytes + sum(       # every expert cached
            c.bytes(c.cap) for c in store.classes.values())                                 # beside R and S held
        fresh = [[(t + 11) % 512 for t in p] for p in prompts]
        with route_dump(engine) as trace:
            assert _served(engine, prompts) == want
            assert _served(engine, fresh) == _served(_engine(file, state_memory=1 << 24), fresh)
    assert (trace.mirrored or policy == "placement.promote@1") and _stacks_mirrored(store)
    # only a spare's owner may be mapped on the host alone: under F11 such an item is a mismatch (a lost record)
    owned = [np.flatnonzero(_spare_owners({"spare": store.state["spare"].cpu()} if "spare" in store.state else {},
                                          g, store.residency.host[g], store.residency.device[g].cpu().numpy()))
             for g in range(len(store.residency.host))]
    assert any(map(len, owned)) == (policy == "placement.promote@1")
    host, device = store.residency.host, store.residency.device.cpu().numpy()
    g, i = next((g, int(i)) for g in range(len(host)) for i in np.flatnonzero((device[g] < 0).all(-1))
                if i not in owned[g])
    host[g, i] = 0
    assert not _stacks_mirrored(store)
    host[g, i] = -1
    assert all(toy.steps[k] for k in ("grow", "return", "lend prompt", "lend decode")), toy.steps
    assert toys[0].steps["grow"] and toys[0].steps["return"], toys[0].steps
    assert store.borrowed["ring"] and store.borrowed["stage"], store.borrowed
    assert all(store.tenancy.counts.values()), store.tenancy.counts


@pytest.mark.parametrize("policy, memory, tokens, lends", [   # (the stage case's floor: also lend_room's unit test)
    ("lfu", 1_555_000, 256, True), pytest.param("lfu", 1 << 24, 10, True, marks=pytest.mark.slow),
    pytest.param("promote", 1_180_000, 10, True, marks=pytest.mark.slow),
    pytest.param("lfu", 1_550_000, 256, False, marks=pytest.mark.slow)])
def test_a_step_lending_s_stages_a_pass_whatever_the_policy_ranks_coldest(paired_moe, policy, memory, tokens, lends):
    """D6's term: in a step lending S, S's range is a hole in each class's lendable slots and its residents (S's
    unlent entries') stay mapped; a round's `lend` is shown them absent, so every pick is lendable and a stage step's
    one ask fills a pass's staging. A budget-bound seed (no empty slot), a lone 9-token turn (a stage step, S lent)
    and S's residents ranked coldest (an order the policy's heat can reach under overlap), §6 checked every step:
    without the term they are picked and counted but not pooled — the pool short of the count, its staging past it —,
    and §6 names the pick. The ask is fillable where the layout lends (`lend_room`: the cache, R and S never in it,
    less the spares or the tail): 256-token steps (a 151-slot tail) at the tail's class's room a slot short of a
    pass's staging stage (their own tail), and at it lend, their tail steps lending S."""
    from holon_judge import planted

    file, prompts, want = paired_moe
    turn = torch.randint(0, 512, (9,), generator=torch.Generator().manual_seed(5)).tolist()
    resident = _engine(file, state_memory=1 << 24, max_step_tokens=tokens)
    alone = _served(resident, [turn])
    want = want if tokens == 10 else _served(resident, prompts)              # (10: the fixture's engine)
    opts = {k: v for k, v in TAIL.items() if k != "moe.cache"} | {"moe.placement": f"placement.{policy}@1"}
    with _toy_tenant(part=12_000, lend=9_000), planted.coldest_hidden() as order, \
            mock.patch.object(tenancy, "DEBUG", True):
        engine = _engine(file, state_memory=memory, host_memory=1 << 26, max_step_tokens=tokens, plugin_options=opts)
        store = engine.ctx.shared_objects[KEY]
        assert store.lending == store.tenancy.lending == lends and (store._own_tail is None) == lends
        assert not store.n_empty.any()
        assert _served(engine, [turn]) == alone and _served(engine, prompts) == want
    assert not lends or store.borrowed["stage"] and order["steps"] and (tokens < 256 or order["tail steps"]), \
        (store.borrowed, order)


def test_a_class_lends_its_cache_less_its_spares_or_its_tail_whichever_is_more():
    """D5's floor (`lend_room`): a step without a tail keeps the policy's spares, a tail step lends past them but not
    its tail, so the fewest a class's steps lend is its cache less the larger of the two (R and S, never in the cache,
    a hole in what a step lending S lends)."""
    assert lend_room({"t": 100, "d": 100}, {"t": 40, "d": 40}, {"t": 30}) == {"t": 60, "d": 60}
    assert lend_room({"t": 100, "d": 100}, {"t": 3, "d": 3}, {"t": 36}) == {"t": 64, "d": 97}


def _lending(file, prompts, tenant: tuple[int, int] | None, **kw) -> dict:
    """An engine's seed (each class's slots, the experts cached, the empty entries) and every borrowing step's asks
    per call, `ring_ok` and the experts it lent (each one's call), serving `prompts`; `tenant`: a toy of (part, lend)
    bytes hosted that needs nothing."""
    begin, steps = Lent.begin, []

    def recorded(self):
        begin(self)
        steps.append((self.mode, self.store.lend_needs.tolist(), int(self.store.ring_ok),
                      self.store.lent_call.tolist()))
    with _toy_tenant(*tenant) if tenant else contextlib.nullcontext() as toys, \
            mock.patch.object(Lent, "begin", recorded):
        engine = _engine(file, host_memory=1 << 26, **kw)
        store = engine.ctx.shared_objects[KEY]
        for toy in toys or []:
            toy.tenant.need = lambda plan: None
        seed = {"sizes": [c.size for c in store.classes.values()], "seeded": int((store.residency.host >= 0).all(
            -1).sum()), "empty": store.n_empty.tolist(), "lending": store.lending}
        steps.clear()
        _served(engine, prompts)
    assert not tenant or store.tenancy.lending
    return seed | {"steps": steps, "borrowed": dict(store.borrowed)}


@pytest.mark.parametrize("model", [pytest.param("paired", marks=pytest.mark.slow), "staging=prefill"])
def test_an_idle_tenant_leaves_the_seed_and_every_step_lending_as_without_tenants(paired_moe, tiny_moe_deep, tmp_path,
                                                                                   model):
    """A hosted tenant that needs nothing (no hold, no S) costs an arena bounded by its budget nothing: its entries'
    bytes prepaid, the seed caches as many experts in as many slots, every entry holding one (none empty) — also where
    a pass's staging is the graphed steps' (8 experts: R and S are not kept in an own tail too) —; and the tail holds
    the experts it holds without tenants (the entries the next coldest), so every borrowing step asks the same per
    call, rings or stages the same, borrows as often (`end` uncut where no S is lent)."""
    if model == "paired":
        file, prompts, _ = paired_moe
        toy, kw = (12_000, 9_000), dict(state_memory=1 << 24, chunk_with_decode=4,
                                        plugin_options={k: v for k, v in TAIL.items() if k != "moe.cache"})
    else:
        checkpoint, prompts = tiny_moe_deep
        file, _ = _gguf_and_dense(checkpoint, tmp_path, Q.Q8_0)
        toy, kw = (2_000, 1_500), dict(max_seqs=4, state_memory=450_000, plugin_options={
            "moe.store": "std.moe.offload@1", "moe.ring_tokens": 10, "moe.ring_lend": "tail"})
    alone, idle = _lending(file, prompts, None, **kw), _lending(file, prompts, toy, **kw)
    assert alone["lending"] and not any(alone["empty"]) and any(mode for mode, *_ in alone["steps"])
    assert idle == alone


def test_a_host_that_cannot_take_tenants_serves_them_from_their_own_pools(paired_moe):
    """D2's preconditions: each refusal (no tail, a host policy, exclusive tiers, a CPU share, a second tenant lending
    S, a route transform, R and S past a layer's experts) leaves every tenant its fallback pools, naming why; a tenant
    registered after the store sized its arena raises."""
    file, prompts, _ = paired_moe
    from holon_plugins.placement.lfu.plugin import Resolve
    from holon_std import tenants

    refused = {"no tail": {"moe.ring_lend": "coldest"}, "lends no range": {},
               "exclusive": {"moe.ram": "*=0.25", "moe.tiers": "std.tiered.pinned@1,std.tiered.gguf_direct@1"},
               "CPU computes": {"moe.cpu_plan": "1,1"}, "each lend S": {}}
    for why, opts in refused.items():
        lender = 4_000 if why == "each lend S" else 0
        with _toy_tenant(part=12_000, lend=9_000, also=(8_000, lender, 1536)) as toys, \
                mock.patch.object(Resolve, "lend_range", None) if why == "lends no range" else contextlib.nullcontext():
            _engine(file, state_memory=1 << 24, host_memory=1 << 26, plugin_options=TAIL | opts)
        assert all(t.tenant.home[0] == "pool" and why in t.tenant.facts["refused"] for t in toys), why
    with _toy_tenant(part=12_000, lend=9_000) as toys:
        engine = _engine(file, state_memory=1 << 24, host_memory=1 << 26, plugin_options=TAIL)
    store = engine.ctx.shared_objects[KEY]
    with mock.patch.dict(store.ctx.options["plugins"], {"moe.route_transform": "drop_last"}):
        assert "route transform" in store.tenancy._refused()
    tenants.registry(engine.ctx).register("late", lambda plan: None, 2048, 1, 4096, {})
    with pytest.raises(RuntimeError, match=r"tenants \['late'\] registered after"):
        _served(engine, prompts)
    with _toy_tenant(part=1 << 22, lend=9_000) as toys:
        _engine(file, state_memory=1 << 24, host_memory=1 << 26, plugin_options=TAIL)
    assert "pass its 64 experts" in toys[-1].tenant.facts["refused"]


@pytest.mark.parametrize("model", ["paired", "staging=prefill"])
def test_a_layout_that_cannot_lend_keeps_its_tenants_in_its_own_tail(paired_moe, tiny_moe_deep, tmp_path, model):
    """A layout that cannot lend (its cache too small) keeps R unit-keyed and all of S in its own tail, below the
    passes' buffers — also where a pass's staging is the graphed steps' (the seed tried first with the entries
    prepaid, then re-sized with R and S in the tail, none prepaid). R keyed as QSA keys its host pool (a partition a
    sequence, a page per `page_size` tokens), `max_seqs × max_model_len` not a multiple of the page: a page for each
    unit that pool holds (rounded up to the prefix block, here the page) and its null unit. Its home names the arena,
    never its bytes: nothing keeps the old arena past a materialize's free (`std.tenants@1`; the start's sizing reads
    the free memory there)."""
    page, mml = 8, 41
    if model == "paired":
        file, _, _ = paired_moe
        unit, lend, kw = 2048, 9_000, dict(max_seqs=2, state_memory=1 << 22, paged_min_tokens=3200,
                                           plugin_options={k: v for k, v in TAIL.items() if k != "moe.cache"})
    else:
        checkpoint, _ = tiny_moe_deep
        file, _ = _gguf_and_dense(checkpoint, tmp_path, Q.Q8_0)
        unit, lend, kw = 64, 1_500, dict(max_seqs=4, state_memory=415_000, plugin_options={
            "moe.store": "std.moe.offload@1", "moe.ring_tokens": 10, "moe.ring_lend": "tail"})
    seqs = kw["max_seqs"]
    with _toy_tenant(-(-mml // page) * unit, lend, unit=unit, parts=seqs) as toys:
        engine = _engine(file, host_memory=1 << 26, page_size=page, max_model_len=mml, **kw)
    with _free_holders([]) as held:
        engine.ledger.materialize(kw["state_memory"])
    assert not held, held
    store, home = engine.ctx.shared_objects[KEY], toys[-1].tenant.home
    assert not store.lending and not store.tenancy.lending and store._own_tail is not None
    assert (store.staging == store.prefill) == (model == "staging=prefill")
    block = engine.ledger.block
    assert block == page and seqs * mml % page                      # (the case the slack is for)
    at, keep = store._own_tail
    s_unit = toys[-1].s_unit
    assert isinstance(home[2], np.ndarray) and len(home[3]) * s_unit >= lend
    assert len(home[2]) == seqs * -(-mml // page) + 2 >= -(-seqs * mml // block) * block // page + 1
    assert at <= home[2][0] * unit and (home[3][-1] + 1) * s_unit <= at + store.tenancy.own
    view = store.tail_view()
    base = store.arena.view(torch.uint8, (store.arena.capacity * store.granule,))
    assert view.data_ptr() - base.data_ptr() == at + store.tenancy.own


@contextlib.contextmanager
def _rounds_short(stage_only: bool):
    """Rounds 1…ROUNDS − 1 of a ring step lend nothing; the last lends what it asks (or, `stage_only`, at most a pass's
    staging: a class that cannot lend more), each ring step's held count before it, its asks and its held count after
    it (§6's hook: what its pool holds) recorded."""
    lend, held, check, steps = TieredStore.lend, Lent._held, Tenancy.check_lent, []

    def lent_held(self, classes):
        out = held(self, classes)
        if self.mode == "ring":
            steps.append({"held": out.clone(), "want": self._want(self.store.residency.device, classes)})
        return out

    def short_lend(self, need, call=1, residency=None):
        if self.lent is None or self.lent.mode != "ring":
            return lend(self, need, call, residency)
        if call < ROUNDS:
            return lend(self, torch.zeros_like(need), call, residency)
        steps[-1]["ask"] = need.clone()
        stage = torch.where(self.lending_classes, self.prefill, 0)
        return lend(self, torch.minimum(need, (stage - steps[-1]["held"]).clamp_min(0)) if stage_only else need,
                    call, residency)

    def after(self, lent, now):
        check(self, lent, now)
        if lent.mode == "ring":
            steps[-1]["after"] = now.clone()
    with mock.patch.object(TieredStore, "lend", short_lend), mock.patch.object(Lent, "_held", lent_held), \
            mock.patch.object(Tenancy, "check_lent", after), mock.patch.object(tenancy, "DEBUG", True):
        yield steps


@pytest.mark.parametrize("stage_only", [pytest.param(False, id="lends"),
                                        pytest.param(True, id="stays-short", marks=pytest.mark.slow)])
def test_a_ring_steps_last_call_asks_a_short_class_a_pass_staging_at_most(paired_moe, stage_only):
    """D12: a ring step's class still short at the last call asks max(its want, a pass's staging) less what it holds —
    never only its shortfall, nor the worst case (twice its layers' experts) —, in Qwen4's regime (want < a pass's
    staging < 2E: it asks the staging) and past it; one that can lend no more than a pass's staging stays short and
    stages (`ring_ok` not 1) holding a pass's staging, never short of it (no SHORT): the outputs are the resident
    store's."""
    file, prompts, want = paired_moe
    with _rounds_short(stage_only) as steps:
        engine = _engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4, plugin_options=TAIL)
        store = engine.ctx.shared_objects[KEY]
        assert _served(engine, prompts) == want
    stage = torch.where(store.lending_classes, store.prefill, 0)
    short = [s for s in steps if "ask" in s and (s["held"] < s["want"]).any()]
    assert any(((s["held"] < s["want"]) & (s["want"] < stage)).any() for s in short), steps     # Qwen4's regime
    assert any(((s["held"] < s["want"]) & (s["want"] > stage)).any() for s in short), steps
    assert (2 * store.items > stage).all()                                                      # (2E past it)
    for s in short:
        expect = torch.where(s["held"] < s["want"], torch.maximum(s["want"], stage), s["want"]) - s["held"]
        assert torch.equal(s["ask"], expect.clamp_min(0)), s
        if stage_only:
            assert (s["after"] >= torch.minimum(stage, s["held"] + s["ask"])).all(), s
    assert store.borrowed["ring"] + store.borrowed["stage"] > 0
    if stage_only:
        assert store.borrowed.get("partial", 0) or store.borrowed["stage"], store.borrowed


@pytest.mark.parametrize("plant", [p for p in TENANT_PLANTS if p != "need_graphed"])
def test_a_planted_tenancy_fault_is_caught(paired_moe, plant):
    """§6's plants on the CPU (the GPU's, `need_graphed` too: `test_moe_engine_loan.py`), each caught at its first bad
    step (the one it first did harm at, or the next launch's check: `_planted_tenancy`): a grant that leaves an expert
    mapped by its errors bit, S over R by the structural check as the store is seeded, the rest by the invariants
    (`DEBUG`)."""
    file, prompts, _ = paired_moe
    with _toy_tenant(part=12_000, lend=9_000), _planted_tenancy(plant):
        _served(_engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4, plugin_options=TAIL),
                prompts)
