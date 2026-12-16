"""The tiered store as `std.tenants@1`'s host (docs/dev/v1-arena-tables.md D2, D3, D6) and the ring's last call (D12),
on the CPU providers: a toy tenant (`_Toy`) holds partitions of the expert arena's R and borrows S's first entries,
and the outputs stay the resident store's bit for bit. The GPU's (5(c)) is `test_moe_engine_loan.py`'s."""
import contextlib
from unittest import mock

import numpy as np
import pytest
import torch
from holon_std.moe.offload import KEY
from holon_std.tiered.ring import ROUNDS, Lent
from holon_std.tiered.store import TieredStore
from holon_testing.gguf_files import write
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from .moe_engine_common import (
    TENANT_PLANTS,
    Q,
    _engine,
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


def test_a_tenant_holds_and_borrows_arena_entries_and_the_outputs_stay_bitwise(paired_moe):
    """D2, D3, D6: a toy tenant's two partitions grow, shrink and return, its S is lent in ring, staging and decode
    steps (mode None: call 0 only); every page it held and every S unit a step borrowed keeps its bytes (no expert,
    ring or staging slot written over them), and the experts keep theirs: the outputs are the resident store's. §6's
    invariants hold every step (each entry held, stacked or mapped whole — one of them —, held = the holds, each
    step's held count its pool's, no held slot or lent S slot pooled), and the host mirror (map and stacks) is the
    device's."""
    from holon_judge.placement import route_dump

    file, prompts, want = paired_moe
    with _toy_tenant(part=12_000, lend=9_000, also=(8_000, 0, 1536)) as toys, _planted_tenancy(None):
        engine = _engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4, plugin_options=TAIL)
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
    assert trace.mirrored and _stacks_mirrored(store)
    assert all(toy.steps[k] for k in ("grow", "return", "lend prompt", "lend decode")), toy.steps
    assert toys[0].steps["grow"] and toys[0].steps["return"], toys[0].steps
    assert store.borrowed["ring"] and store.borrowed["stage"], store.borrowed
    assert all(store.tenancy.counts.values()), store.tenancy.counts


def test_a_host_that_cannot_take_tenants_serves_them_from_their_own_pools(paired_moe):
    """D2's preconditions: each refusal (no tail, a host policy, exclusive tiers, a CPU share, a route transform, R and
    S past a layer's experts) leaves every tenant its fallback pools, naming why; a second tenant lending S raises, and
    so does one registered after the store sized its arena; a layout that cannot lend (its cache too small) keeps R
    unit-keyed and all of S in its own tail, below the passes' buffers."""
    file, prompts, _ = paired_moe
    from holon_plugins.placement.lfu.plugin import Resolve
    from holon_std import tenants

    refused = {"no tail": {"moe.ring_lend": "coldest"}, "lends no range": {},
               "exclusive": {"moe.ram": "*=0.25", "moe.tiers": "std.tiered.pinned@1,std.tiered.gguf_direct@1"},
               "CPU computes": {"moe.cpu_plan": "1,1"}}
    for why, opts in refused.items():
        with _toy_tenant(part=12_000, lend=9_000, also=(8_000, 0, 1536)) as toys, \
                mock.patch.object(Resolve, "lend_range", None) if why == "lends no range" else contextlib.nullcontext():
            _engine(file, state_memory=1 << 24, host_memory=1 << 26, plugin_options=TAIL | opts)
        assert all(t.tenant.home[0] == "pool" and why in t.tenant.facts["refused"] for t in toys), why
    with _toy_tenant(part=12_000, lend=9_000, also=(8_000, 4_000, 1536)), \
            pytest.raises(RuntimeError, match="each lend S"):
        _engine(file, state_memory=1 << 24, host_memory=1 << 26, plugin_options=TAIL)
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
    with _toy_tenant(part=12_000, lend=9_000) as toys:
        engine = _engine(file, state_memory=1 << 22, paged_min_tokens=3200, host_memory=1 << 26,
                         plugin_options={k: v for k, v in TAIL.items() if k != "moe.cache"})
    store, home = engine.ctx.shared_objects[KEY], toys[-1].tenant.home
    assert not store.lending and not store.tenancy.lending and store._own_tail is not None
    at, keep = store._own_tail
    unit, s_unit = toys[-1].unit, toys[-1].s_unit
    assert isinstance(home[2], np.ndarray) and len(home[2]) * unit >= 2 * 12_000 and len(home[3]) * s_unit >= 9_000
    assert at <= home[2][0] * unit and (home[3][-1] + 1) * s_unit <= at + store.tenancy.own
    view = store.tail_view()
    base = store.arena.view(torch.uint8, (store.arena.capacity * store.granule,))
    assert view.data_ptr() - base.data_ptr() == at + store.tenancy.own


@contextlib.contextmanager
def _rounds_short(stage_only: bool):
    """Rounds 1…ROUNDS − 1 of a ring step lend nothing; the last lends what it asks (or, `stage_only`, at most a pass's
    staging: a class that cannot lend more), each ring step's held count before it and its asks recorded."""
    lend, held, steps = TieredStore.lend, Lent._held, []

    def lent_held(self, classes):
        out = held(self, classes)
        if self.mode == "ring":
            steps.append({"held": out.clone(), "want": self._want(self.store.residency.device, classes)})
        return out

    def short_lend(self, need, call=1):
        if self.lent is None or self.lent.mode != "ring":
            return lend(self, need, call)
        if call < ROUNDS:
            return lend(self, torch.zeros_like(need), call)
        steps[-1]["ask"] = need.clone()
        stage = torch.where(self.lending_classes, self.prefill, 0)
        return lend(self, torch.minimum(need, (stage - steps[-1]["held"]).clamp_min(0)) if stage_only else need,
                    call)
    with mock.patch.object(TieredStore, "lend", short_lend), mock.patch.object(Lent, "_held", lent_held):
        yield steps


@pytest.mark.parametrize("stage_only", [False, True], ids=["lends", "stays-short"])
def test_a_ring_steps_last_call_asks_a_short_class_a_pass_staging_at_most(paired_moe, stage_only):
    """D12: a ring step's class still short at the last call asks max(its want, a pass's staging) less what it holds —
    never the worst case (twice its layers' experts); one that can lend no more than a pass's staging stays short and
    stages (`ring_ok` not 1), never short of staging (no SHORT): the outputs are the resident store's."""
    file, prompts, want = paired_moe
    with _rounds_short(stage_only) as steps:
        engine = _engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4,
                         plugin_options=TAIL | {"moe.cache": "*=0.5"})
        store = engine.ctx.shared_objects[KEY]
        assert _served(engine, prompts) == want
    stage = torch.where(store.lending_classes, store.prefill, 0)
    short = [s for s in steps if "ask" in s and (s["held"] < s["want"]).any()]
    assert short, steps
    for s in short:
        expect = torch.where(s["held"] < s["want"], torch.maximum(s["want"], stage), s["want"]) - s["held"]
        assert torch.equal(s["ask"], expect.clamp_min(0)), s
    assert store.borrowed["ring"] + store.borrowed["stage"] > 0
    if stage_only:
        assert store.borrowed.get("partial", 0) or store.borrowed["stage"], store.borrowed


@pytest.mark.parametrize("plant", [p for p in TENANT_PLANTS if p != "need_graphed"])
def test_a_planted_tenancy_fault_is_caught(paired_moe, plant):
    """§6's plants on the CPU (the GPU's, `need_graphed` too: `test_moe_engine_loan.py`), each caught at its first bad
    step: a grant that leaves an expert mapped by its errors bit, S over R by the tenant's bytes, the rest by the
    invariants (`DEBUG`)."""
    file, prompts, _ = paired_moe
    with _toy_tenant(part=12_000, lend=9_000), _planted_tenancy(plant):
        _served(_engine(file, state_memory=1 << 24, host_memory=1 << 26, chunk_with_decode=4, plugin_options=TAIL),
                prompts)
