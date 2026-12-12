"""std.state_tier's host level (docs/dev/v1-kv-tiers.md §5) on a bare tier over CPU pools: leaf-first page eviction, the
admission options, payload stores that always succeed, nothing being loaded evicted before `loaded`, the H2D lane and
the clock, the payload share, the host units' fences and per-key records, a load ordered after the store that wrote
its host units (on deferred copy streams), a reused host unit waiting for its readers (on recording streams), and a
host-placed page-4 spec beside a page-16 one (also on the GPU's copy kernel).
Tier invariance on a hybrid model through this host level is the judge's (`judge/tests/test_judge_tiers.py`,
`holon_judge tiers`)."""
import types

import numpy as np
import pytest
import torch
from holon.api import BlockRecord, Payload
from holon.core import platform
from holon.core.build import BuildContext
from holon.core.memory import Ledger
from holon.core.plugins import PluginSet, discover
from holon_judge.deferred import Deferred
from holon_std.state_tier.tier import HostTier

PREBUILT = ("state_copy",)  # the GPU case's copy kernel, built if missing (conftest)


class _Done:
    def wait(self) -> None:
        pass

    synchronize = wait


def _bare(admit: str = "publish", pages: int = 6, payloads: int = 3, stall: int = 0, wide: bool = False,
          stream=None, max_seqs: int = 1, host_memory: int = 1 << 20, left: int | None = None, idx: bool = False,
          device: str = "cpu"):
    """A host level over one 2-segment page pool and one payload pool (`wide`: and one of twice its unit), room for
    `pages` blocks and `payloads` units of the first payload pool's size; its copy streams from `stream` (`idx`: and a
    host-placed page-4 spec of twice kv's bytes a token, within the same page bytes). On "cuda" its copies run the
    installed `state_copy@1` kernel, else the oracle."""
    ledger = Ledger(torch.device(device), host_memory=host_memory)
    kernels = BuildContext(PluginSet(discover()), torch.device(device)) if device != "cpu" else None
    kv = ledger.request("state.kv", unit_bytes=64, segments=2, min_units=16, tokens_per_unit=16)
    ckpt = ledger.plugin_pool("ckpt", unit_bytes=32, min_units=4, pref_units=4)
    pools = {"kv": kv, "plugin.ckpt": ckpt} | ({"plugin.ckpt2": ledger.plugin_pool(
        "ckpt2", unit_bytes=64, min_units=2, pref_units=2)} if wide else {}) | ({"idx": ledger.request(
            "state.idx", unit_bytes=32, segments=2, min_units=32, tokens_per_unit=4, null_unit=True, host=True,
            mapped=True)} if idx else {})
    ledger.materialize(None)
    for p in pools.values():
        p.buffer.copy_(torch.arange(p.buffer.numel(), dtype=torch.uint8))
    total, seen = pages * 64 + payloads * 32, []                 # the copy op's facts the tier asked for
    tier = HostTier(types.SimpleNamespace(options={"plugins": {
        "state_tier.host.bytes": str(total), "state_tier.host.pages": str(pages * 64 / total),
        "state_tier.host.admit": admit, "state_tier.step_cost": "1,0,0", "state_tier.stall_bytes": str(stall)}},
        candidates=lambda op, facts: seen.append(facts) or (kernels.candidates(op, facts) if kernels else []),
        select_kernel=getattr(kernels, "select_kernel", None), fingerprint=getattr(kernels, "fingerprint", None),
        seen=seen))
    tier.attach(types.SimpleNamespace(
        pools=pools, block=16, max_seqs=max_seqs, max_model_len=64,
        stream=stream or (lambda: platform.Stream(torch.device(device))),
        host_pool=lambda name, *, unit_bytes, segments, units, mapped=False: ledger.plugin_pool(
            name, unit_bytes=unit_bytes, segments=segments, min_units=units, pref_units=units, device="host",
            mapped=mapped, late=True), host_left=lambda: left))
    return tier, kv, ckpt


def _chain(tier, keys, evicting=False):
    accepted = set()
    for i, key in enumerate(keys):
        accepted |= tier.store([BlockRecord(key, keys[i - 1] if i else None, (key,), {"kv": (i % 16,)}, {})], [],
                               evicting)[0]
    return accepted


def test_the_host_level_evicts_leaves_first_and_never_what_it_is_loading():
    tier, kv, _ = _bare(pages=4)
    _chain(tier, [1, 2, 3])                                   # a chain 1 -> 2 -> 3
    _chain(tier, [10, 11])                                    # and 10 -> 11: 5 blocks, room for 4
    assert tier.dropped() == [(3, None)]                      # 3 is the least recent leaf; 1 and 2 are interior
    load = tier.load([10], {"kv": [5]}, [], [])
    _chain(tier, [20, 21])                                    # 10 is being loaded: the leaves 2, then 1, go
    assert tier.dropped() == [(2, None), (1, None)] and (10, None) in tier.copies
    assert torch.equal(kv.units()[:, 5], kv.units()[:, 0])   # 10's pages: what unit 0 held when it was stored
    tier.loaded(load, _Done())
    _chain(tier, [30])                                        # loaded: 10 may go once a leaf, after its child 11
    assert tier.dropped() == [(11, None)]
    assert load.due == tier.t == pytest.approx(64 / 43e9)     # charged on the H2D lane; `loaded` brought the clock


def test_a_parent_stored_after_its_child_is_not_a_leaf():
    tier, _, _ = _bare("evict", pages=4)                     # write-back stores a chain's leaves first
    tier.store([BlockRecord(2, 1, (2,), {"kv": (1,)}, {})], [], True)
    tier.store([BlockRecord(1, None, (1,), {"kv": (0,)}, {})], [], True)
    tier.hit([1, 2], [])                                      # 1 is the least recent copy, but not a leaf
    _chain(tier, [5, 6, 7], evicting=True)
    assert tier.dropped() == [(2, None)]


@pytest.mark.parametrize("admit, stored", [("publish", {1, 2}), ("hit:2", {2}), ("evict", set())])
def test_page_admission_options_and_mandatory_payloads(admit, stored):
    tier, _, ckpt = _bare(admit)
    tier.hit([2], [])
    tier.hit([2], [])
    got = {k for k, s in _chain(tier, [1, 2]) if s is None}
    assert got == stored
    assert _chain(tier, [7], evicting=True) == ({(7, None)} if admit != "hit:2" else set())
    for key in range(4):                                       # 3 payload units: the fourth evicts the oldest
        tier.store([BlockRecord(key, None, (key,), {}, {"c": Payload((key % 2,), "plugin.ckpt", key == 3)})], [],
                   False)
    assert ((0, "c") not in tier.copies and (0, "c") in tier.dropped() and tier.tentative == {(3, "c")})
    tier.settled([(3, "c")])
    assert not tier.tentative


def test_attach_refuses_a_payload_level_below_the_payloads_in_flight():
    _bare(pages=3)                                            # host only: no floor for pages (nothing reads back)
    with pytest.raises(RuntimeError, match="too small for the loads in flight"):
        _bare(payloads=1)                                     # a payload per request slot, and one more
    # the device staging pool (4 units) below max_seqs + 1: refused with the shortfall in bytes, never silently
    # running without payload stores (a pool the ledger shrank to 0 units dropped every hybrid hit)
    with pytest.raises(RuntimeError, match=r"staging pools are below .* plugin.ckpt has 4, 32 bytes short"):
        _bare(max_seqs=4, payloads=5)
    # host memory is a deployment's: the refusal names the flag and the bytes the host level takes, and stays the
    # core's out-of-memory refusal (a lock started without --host-memory fails at once, not retried)
    from holon.core.memory import OutOfUnits

    tier, _, _ = _bare()
    need = sum(p.capacity * p.unit_bytes for p in tier.host.values())
    with pytest.raises(OutOfUnits, match=rf"launch with --host-memory {need}\b"):     # kind "memory": no retries
        _bare(host_memory=need - 1)
    # `holon serve` fits the level to the host memory left (docs/dev/v1-auto-config.md D1): smaller, split by its
    # shares; never below its floor (a payload unit per request slot and one more, at its 0.2 share: 2 × 32 / 0.2
    # bytes), which the paged state pinned before it left (`host_floor`), within the budget or refused as "memory"
    assert {k: p.capacity for k, p in _bare(left=360)[0].host.items()} == {"kv": 4, "plugin.ckpt": 2}
    tier = _bare(left=200)[0]
    assert {k: p.capacity for k, p in tier.host.items()} == {"kv": 4, "plugin.ckpt": 2}
    floor = tier.host_floor(types.SimpleNamespace(pools=tier.dev, block=16, max_seqs=1, max_model_len=64))
    assert floor == 321                                       # (320 × 0.2 < 64 in floats)
    with pytest.raises(OutOfUnits, match=r"launch with --host-memory 320\b"):
        _bare(left=200, host_memory=319)


def test_page_loads_take_the_lane_and_payload_loads_do_not():
    tier, _, _ = _bare(stall=64, payloads=4)          # 4 payload units: the share is exact
    _chain(tier, [1, 2])
    tier.store([BlockRecord(1, None, (1,), {}, {"c": Payload((0, 1, 2), "plugin.ckpt")})], [], False)
    r = 43e9
    assert tier.load([1], {"kv": [5]}, [], []).due == 0 and tier.lane == pytest.approx(64 / r)   # small: due now,
    assert tier.load([], {}, [(1, "c")], []).due == 0 and tier.lane == pytest.approx(64 / r)     # on the lane
    assert tier.load([1, 2], {"kv": [6, 7]}, [], []).due == pytest.approx(192 / r)             # queued behind it
    for _ in range(2):                          # the first launch runs while that load is not due (the clock at 0)
        tier.before_launch(types.SimpleNamespace(n_query=np.ones(1, np.int32), slots=[0]))
    assert tier.stats()["gated_loads"] == tier.stats()["gated_steps"] == 1


def test_the_payload_share_gives_each_payload_pool_as_many_units():
    tier, _, _ = _bare(payloads=6, wide=True)
    assert tier.host["plugin.ckpt"].capacity == tier.host["plugin.ckpt2"].capacity == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.l0, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU")])])
def test_a_host_placed_page_4_spec_holds_the_tokens_of_a_page_16_one_and_copies_host_to_host(device):
    """docs/dev/v1-long-context.md D10: the page share is split by bytes a token, so a page-4 spec in host memory
    holds as many tokens as the page-16 one (an equal-units split gave it a quarter), with a load's reserve of 4 units
    a block; its copies run between the pools' device views by DMA (on the GPU, the installed kernel, which takes
    device tensors only), and a park and a reload round-trip its bytes."""
    tier, kv, _ = _bare(idx=True, device=device)
    idx = tier.dev["idx"]
    assert {k: tier.host[k].capacity * p.tokens_per_unit for k, p in tier.dev.items() if k in tier.pages} == {
        "kv": 32, "idx": 32}
    assert tier.reserve["idx"] == 4 * tier.reserve["kv"] == 64 // 4
    assert [f for f in tier.ctx.seen if f["chunk"] == 16] == [{"direction": d, "chunk": 16, "copy": "dma"}
                                                              for d in ("h2d", "d2h")]
    assert all("copy" not in f for f in tier.ctx.seen if f["chunk"] != 16)       # device pools: as today
    tier.store([BlockRecord(1, None, (1,), {"kv": (0,), "idx": (0, 1, 2, 3)}, {})], [], True)   # parked
    before = idx.units()[:, [9, 4, 7, 8]].clone()
    tier.load([1], {"kv": [5], "idx": [9, 4, 7, 8]}, [], []).synchronize()                    # reloaded
    assert torch.equal(idx.units()[:, [9, 4, 7, 8]], idx.units()[:, :4]) and not torch.equal(before, idx.units()[:, :4])
    assert torch.equal(kv.units()[:, 5], kv.units()[:, 0])


def test_host_units_keep_one_fence_per_source_and_keys_leave_no_records():
    tier, _, _ = _bare("hit:1")
    tier.hit([1, 2, 3], [])
    _chain(tier, [1, 2])
    tier.store([BlockRecord(2, 1, (2,), {}, {"c": Payload((0,), "plugin.ckpt")})], [], False)
    for _ in range(5):
        tier.loaded(tier.load([1, 2], {"kv": [5, 6]}, [(2, "c")], []), _Done())
        tier.loaded(load := tier.load([2], {"kv": [7]}, [], []), load)      # no step waited for it
    assert max(len(f) for f in tier.fences.values()) == 3 and not tier.loading and not tier.reading
    tier.drop([1, 2, 3])
    assert not (tier.copies or tier.specs or tier.kids or tier.parent or tier.hits)
    tier.hit([4], [])
    _chain(tier, [4, 5])
    tier.clear()                                                        # flush_prefix
    assert not (tier.copies or tier.specs or tier.kids or tier.parent or tier.hits)


def test_a_load_follows_the_store_of_its_host_units():
    """On deferred copy streams (work runs only when waited for): a load issued right after the store that wrote its
    host units, with nothing to wait for (`after` empty), still reads the stored bytes."""
    deferred = Deferred(0, most=2)
    tier, kv, _ = _bare(stream=deferred.stream)
    _chain(tier, [1])
    tier.load([1], {"kv": [5]}, [], []).synchronize()
    assert torch.equal(kv.units()[:, 5], kv.units()[:, 0])


class _Recorded:
    """Copy streams that run their work at once and record each fence they return with its `after`."""

    def __init__(self) -> None:
        self.after: dict[int, list] = {}

    def stream(self):
        return self

    def run(self, fn, after=()):
        fn()
        fence = _Done()
        self.after[id(fence)] = list(after)
        return fence


def test_a_reused_host_unit_waits_for_its_readers():
    """A page copy's host unit, reused by a store once the copy is dropped, waits for the step that read it, and for
    the newest load copy no step waited for, even when an older load reading it is abandoned after that one."""
    streams = _Recorded()
    tier, _, _ = _bare(pages=4, stream=streams.stream)                 # the floor: a freed unit is reused at once
    _chain(tier, [1, 2, 3, 4])
    step = _Done()
    tier.loaded(tier.load([1], {"kv": [5]}, [], []), step)
    tier.drop([1])
    _, fence = tier.store([BlockRecord(9, None, (9,), {"kv": (0,)}, {})], [], False)
    assert step in streams.after[id(fence)]
    first, second = (tier.load([2], {"kv": [6]}, [], []) for _ in range(2))
    tier.loaded(first, first)                                          # no step waited for them
    tier.loaded(second, second)
    tier.loaded(first, None)                                           # then the first is abandoned
    tier.drop([2])
    _, fence = tier.store([BlockRecord(10, None, (10,), {"kv": (0,)}, {})], [], False)
    assert second.copy in streams.after[id(fence)]


def test_a_payload_load_keeps_the_store_as_its_units_fence():
    tier, _, _ = _bare()
    _, stored = tier.store([BlockRecord(1, None, (1,), {}, {"c": Payload((0,), "plugin.ckpt")})], [], False)
    load = tier.load([], {}, [(1, "c")], [])
    tier.loaded(load, load)
    tier.loaded(load, None)
    (unit,) = load.reads
    assert load.copy is None and tier.fences[unit] == {"store": stored}
