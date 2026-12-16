"""L0 for the offload store's in-graph contracts (docs/dev/v1-offload.md §5, D3, D4): `moe_resolve@1`, the placement
plugins' variants `moe_resolve.lfu@1` (F11) and `moe_resolve.lru@1` (F4) with their `lend`, and `expert_fetch@1` —
from kernels.expert_io (CUDA) and the CPU providers (testing.ref_kernels; each placement plugin's own) against their
oracles, exactly.

Resolve at E = 128, k = 8, two roles, 1 to 2049 tokens (the LFU variant also at Qwen4-35B-A3B's decode shape, E 256):
decode, prefill and padding rows mixed, dropped routes (negative ids), experts resident in one role and missing in the
other, the null slots shared by every padding row and dropped route of a rank; past its staging slots (the miss count
raised, overflowing misses on the last staging slot); corrupt map entries (null slots read, the RANGE bit set). The
variants besides: whole experts resident or missing, states full of ties, calls without decode rows (nothing changes), a
full delta log (OVERFLOW); every output, the map, the state and the log compared. Up to 64 tokens a split table gives
the CPU its share (F5b): its experts neither fetched nor admitted, their entries on null slots, the job table and the
CPU entries compared too. Fetch: units gathered from a mapped host pool's device view (zero-copy) and from device memory
into the slots the list names, only the first n of the list, nothing else written. `moe_patch_rows@1`: the CPU's inputs
published and its rows patched in, nothing else."""
import importlib

import numpy as np
import pytest
import torch
from holon.core import platform
from holon.core.build import BuildContext
from holon.core.plugins import PluginSet, discover
from holon_std.moe import reference
from holon_std.moe.kernels import (
    DECODE,
    EXPERT_FETCH,
    EXPERT_PREFETCH,
    MOE_PATCH_ROWS,
    MOE_RESOLVE,
    MOE_TIERS,
    PADDING,
    PREFILL,
    RANGE,
)

E, K, ROLES = 128, 8, 2
pytestmark = pytest.mark.l0
PREBUILT = ("expert_io",)  # CUDA extensions built if missing (conftest)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))]
VARIANTS = {"lfu": ("score",), "lru": ("last", "clock")}


@pytest.fixture(scope="module")
def plugins():
    return PluginSet(discover())


def kernel(plugins, device: str, op: str, provider: str, **facts):
    ctx = BuildContext(plugins, torch.device(device))
    spec = ctx.select_kernel(op, site="test", **facts)
    assert spec.provider == provider
    return spec.impl(ctx, **facts)


def routing(tokens: int, seed: int, whole: bool = False, ring: bool = False) -> dict[str, torch.Tensor]:
    """Unique ids per row (some dropped), row kinds of every sort, a map with about half the pieces resident (in
    distinct slots past the null and staging slots, per role; `whole`: both roles of an expert alike, but for a few)
    and host units a permutation. `ring`: a third of the missing pieces streamed into ring slots, misses staged into a
    lent list of slots, and the layer's empty slots, some of them still free; else none, and the staging slots."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(tokens)]).int()
    ids[torch.rand(tokens, K, generator=g) < 0.05] = -1                      # dropped routes
    kinds = torch.tensor([DECODE, PREFILL, PADDING], dtype=torch.uint8)[torch.randint(0, 3, (tokens,), generator=g)]
    residency = torch.full((E, ROLES), -1, dtype=torch.int32)
    resident = torch.rand(E, generator=g) < 0.5
    for r in range(ROLES):
        here = resident ^ (torch.rand(E, generator=g) < 0.04) if whole else torch.rand(E, generator=g) < 0.5
        residency[here, r] = (K + 200 + torch.randperm(1000, generator=g)[:int(here.sum())]).int()
    streamed = (residency < 0) & (torch.rand(E, ROLES, generator=g) < 0.33) & ring
    case = {"ids": ids, "kinds": kinds, "residency": residency,
            "host": torch.stack([torch.randperm(E, generator=g) for _ in range(ROLES)], 1).int(),
            "limits": torch.full((ROLES,), K + 2000, dtype=torch.int32),
            "counts": torch.randint(0, 50, (E,), generator=g).int(),
            "ring": torch.where(streamed, K + 1300 + torch.randperm(E * ROLES, generator=g).view(E, ROLES), -1).int(),
            "empty": (K + 1600 + torch.randperm(40, generator=g)[:8]).expand(ROLES, 8).int().clone(),
            "n_empty": torch.tensor([3 if ring else 0], dtype=torch.int32)}
    return case


def _stage(case: dict, staging: int, ring: bool) -> torch.Tensor:
    """The slots staged misses go to: lent slots (a shuffled run past the ring's) or the staging slots."""
    if not ring:
        return (K + torch.arange(staging)).expand(ROLES, staging).int().contiguous()
    g = torch.Generator().manual_seed(staging)
    return (K + 1700 + torch.stack([torch.randperm(E, generator=g) for _ in range(ROLES)])).int()


def _share(tokens: int, device: str, share: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """A split table (the CPU takes half the misses, rounded up) and a job table, for calls of up to 64 tokens; a
    zero table and a one-row job table past them (or without a `share`)."""
    if tokens > 64 or not share:
        return torch.zeros(E + 1, dtype=torch.int32, device=device), torch.full((1, 4), -9, dtype=torch.int32,
                                                                                device=device)
    plan = ((torch.arange(E + 1) + 1) // 2).int().to(device)
    return plan, torch.full((1 + min(E, 64 * K), 4 + 64), -9, dtype=torch.int32, device=device)


def _jobs(table: torch.Tensor, rows: list[list[int]]) -> None:
    """The job table holds `rows` (the oracle's), its count first."""
    assert int(table[0, 0]) == len(rows)
    for i, row in enumerate(rows):
        assert table[1 + i, :len(row)].cpu().tolist() == row


def _log(capacity: int, n: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.full((capacity, 3), -9, dtype=torch.int32, device=device),
            torch.full((1,), n, dtype=torch.int32, device=device))


SOURCES = ("staging", "ring")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sources", SOURCES)
@pytest.mark.parametrize("tokens, staging", [(1, 8), (5, 40), (64, E), (513, E), (2049, E), (64, 16)])
def test_resolve_matches_the_oracle(plugins, device, sources, tokens, staging):
    """At 64 tokens two resident entries are corrupt (in the staging slots; past the arena): their entries read
    null slots and the RANGE bit is set. With a ring, its pieces are read in place (no fetch), and the misses go to the
    lent list."""
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    resolve = kernel(plugins, device, MOE_RESOLVE, provider, experts=E, top_k=K, roles=ROLES, staging=staging)
    ring = sources == "ring"
    case = routing(tokens, seed=tokens + staging, ring=ring)
    stage = _stage(case, staging, ring)
    corrupt = tokens == 64
    if corrupt:                                    # two routed experts' slots: inside staging, past the arena
        live = case["ids"][case["kinds"] != PADDING]
        e1, e2 = live[live >= 0][:2].tolist()
        case["residency"][e1, 0], case["residency"][e2, 1] = K + 1, K + 2000
    plan, jobs = _share(tokens, device)
    slots, fetch, n_fetch, increments, seen, bits, cpu, rows = reference.moe_resolve(
        case["ids"], case["kinds"], case["residency"], case["host"], case["limits"], staging, case["ring"], stage,
        plan.cpu())
    dev = {name: t.clone().to(device) for name, t in (case | {"stage": stage}).items()}
    misses = torch.full((1,), 3, dtype=torch.int32, device=device)
    errors = torch.zeros(1, dtype=torch.int32, device=device)
    delta, n_delta = _log(4, 2, device)
    routed = torch.zeros(E, dtype=torch.int32, device=device)
    routed[0] = 1                                                            # the step's earlier calls' needs stay
    got = resolve(dev["ids"], dev["kinds"], dev["residency"], dev["host"], dev["limits"], dev["counts"], routed,
                  dev["ring"], dev["stage"], dev["empty"], dev["n_empty"], misses, errors, delta, n_delta, 5, plan,
                  jobs)
    assert int(errors[0]) == bits == (RANGE if corrupt else 0)
    assert torch.equal(got[0].cpu(), slots) and torch.equal(got[2].cpu(), n_fetch) and torch.equal(got[3].cpu(), cpu)
    _jobs(jobs, rows)
    assert bool(rows) == (tokens == 64) or tokens < 64                     # 64 tokens miss some; past them, none
    for r in range(ROLES):
        n = min(int(n_fetch[r]), stage.shape[1])
        assert torch.equal(got[1][r, :, :n].cpu(), fetch[r, :, :n])
    assert torch.equal(dev["counts"].cpu(), case["counts"] + increments)
    assert torch.equal(routed.cpu(), seen | (torch.arange(E) == 0).int())
    assert int(misses[0]) == max(3, int(n_fetch.max()))
    assert torch.equal(dev["residency"].cpu(), case["residency"]) and int(n_delta[0]) == 2 and (delta == -9).all()
    # the contract's own terms, on the oracle: null slot j for padding rows and dropped routes, staging past them
    null = (case["kinds"][:, None] == PADDING) | (case["ids"] < 0) | (cpu >= 0)     # the CPU's entries too
    assert (slots[:, null] == torch.arange(K).expand(tokens, K)[null]).all()
    if not corrupt:
        lo, live = K + 1700 if ring else K, slots[:, ~null]
        assert (((live >= lo) & (live < lo + stage.shape[1])) | (live >= K + 200)).all()
    assert (n_fetch > stage.shape[1]).any() == (staging == 16 and not ring)       # the overflow case overflows
    if ring and tokens > 1:
        assert (n_fetch < torch.tensor([len({e for e in case["ids"][~null].tolist() if case["residency"][e, r] < 0})
                                        for r in range(ROLES)])).all()          # the ring's pieces are not fetched


def _state(policy: str, seed: int) -> dict[str, torch.Tensor]:
    """Scores on a coarse grid (ties everywhere, and equal after a decay), or stamps with ties and a clock."""
    g = torch.Generator().manual_seed(seed)
    if policy == "lfu":
        return {"score": (torch.randint(0, 6, (E,), generator=g) * 0.5).float()}
    return {"last": torch.randint(0, 6, (E,), generator=g).int(), "clock": torch.tensor([7], dtype=torch.int32)}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", sorted(VARIANTS))
@pytest.mark.parametrize("sources", SOURCES)
@pytest.mark.parametrize("tokens, kinds", [(1, "decode"), (6, "decode"), (12, "mixed"), (300, "mixed"),
                                           (64, "prefill"), (6, "overflow")])
def test_resolve_variants_match_their_oracles(plugins, device, policy, sources, tokens, kinds):
    """A variant's every output and write: slots, fetch list (admitted misses into their victims' or the layer's empty
    slots), counts, misses, the map, the empty slots left, the state, the delta log after the records already in it —
    and the overflow case, whose log holds one record more than it has room for (the records past it dropped,
    OVERFLOW raised). 300 tokens route to every expert: no victim (with a ring, only empty slots), a prefill chunk
    counts nothing. With a ring, a candidate streamed into it is still admitted (and fetched into its new slot)."""
    op = f"moe_resolve.{policy}@1"
    provider = f"placement.{policy}" if device == "cpu" else "kernels.expert_io"
    resolve = kernel(plugins, device, op, provider, experts=E, top_k=K, roles=ROLES, staging=E)
    oracle = getattr(importlib.import_module(f"holon_plugins.placement.{policy}.reference"), f"moe_resolve_{policy}")
    ring = sources == "ring"
    case, state = routing(tokens, seed=tokens + len(kinds), whole=True, ring=ring), _state(policy, tokens)
    stage = _stage(case, E, ring)
    if kinds == "decode":
        case["kinds"][:] = DECODE
    elif kinds in ("prefill", "overflow"):
        case["kinds"][:] = DECODE if kinds == "overflow" else PREFILL
    share = kinds == "mixed"                                # the CPU's share: one case of each variant
    plan, jobs = _share(tokens, device, share)
    want = oracle(case["ids"], case["kinds"], case["residency"], case["host"], case["limits"], E, *state.values(), 3,
                  case["ring"], stage, case["empty"], int(case["n_empty"][0]), plan.cpu())
    capacity = 2 + (len(want["records"]) - 1 if kinds == "overflow" else E)
    delta, n_delta = _log(capacity, 2, device)
    dev = {name: t.clone().to(device) for name, t in (case | state | {"stage": stage}).items()}
    misses, errors = torch.zeros(1, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.int32, device=device)
    routed = torch.zeros(E, dtype=torch.int32, device=device)
    routed[:3] = 3                                     # an earlier call's marks (scope included) stay
    slots, fetch, n_fetch, cpu = resolve(dev["ids"], dev["kinds"], dev["residency"], dev["host"], dev["limits"],
                                         dev["counts"], routed, dev["ring"], dev["stage"], dev["empty"],
                                         dev["n_empty"], misses, errors, delta, n_delta, 3, plan, jobs,
                                         **{n: dev[n] for n in state})
    assert torch.equal(slots.cpu(), want["slots"]) and torch.equal(n_fetch.cpu(), want["n_fetch"])
    assert torch.equal(cpu.cpu(), want["cpu"])
    _jobs(jobs, want["jobs"])
    assert not {a for _, a, _ in want["records"]} & {row[0] for row in want["jobs"]}   # the CPU's are never admitted
    for r in range(ROLES):
        assert torch.equal(fetch[r, :, :int(n_fetch[r])].cpu(), want["fetch"][r, :, :int(n_fetch[r])])
    assert torch.equal(dev["counts"].cpu(), case["counts"] + want["counts"]) and int(misses[0]) == n_fetch.max()
    earlier = torch.zeros(E, dtype=torch.int32)
    earlier[:3] = 3
    assert torch.equal(routed.cpu(), want["routed"] | earlier) and int(dev["n_empty"][0]) == want["n_empty"]
    assert torch.equal(dev["residency"].cpu(), want["residency"])
    for name in state:
        assert torch.equal(dev[name].cpu(), want[name].to(dev[name].dtype)), name
    records = torch.tensor(want["records"], dtype=torch.int32).view(-1, 3)
    assert int(n_delta[0]) == 2 + len(records) and torch.equal(delta[2:2 + len(records)].cpu(), records[:capacity - 2])
    assert int(errors[0]) == (2 if kinds == "overflow" else 0)          # OVERFLOW
    # the contract's own terms, on the oracle
    counted = kinds != "prefill"
    assert bool(len(records)) == ((tokens < 300 or ring) and counted) and bool(want["counts"].sum() > 0) == counted
    assert bool(want["jobs"]) == (share and tokens <= 64)
    assert not (ring and counted) or any(b < -1 for _, _, b in want["records"])       # empty slots taken first
    admitted = {a for _, a, _ in want["records"]}
    for _, a, b in want["records"]:          # whole experts: a took b's slot in every role, b now in the RAM tier
        source = case["empty"][:, -2 - b] if b < 0 else case["residency"][b]
        assert torch.equal(want["residency"][a], source) and (b < 0 or (want["residency"][b] == -1).all())
        assert b < 0 or not ((case["ids"] == b) & (case["kinds"][:, None] != PADDING)).any()   # b routed by no row
        for r in range(ROLES):
            row = (want["fetch"][r, 0, :int(want["n_fetch"][r])] == case["host"][a, r]).nonzero()
            assert want["fetch"][r, 1, row].item() == source[r]                  # gathered straight into its slot
    assert len(admitted) == len(records)
    if getattr(resolve, "splits", False):     # `split`: the same call, the fetched entries' slots apart
        dev = {name: t.clone().to(device) for name, t in (case | state | {"stage": stage}).items()}
        words = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(2)]
        delta, n_delta = _log(capacity, 2, device)
        hits, _, _, _, miss = resolve(dev["ids"], dev["kinds"], dev["residency"], dev["host"], dev["limits"],
                                      dev["counts"], torch.zeros(E, dtype=torch.int32, device=device), dev["ring"],
                                      dev["stage"], dev["empty"], dev["n_empty"], *words, delta, n_delta, 3, plan,
                                      jobs, split=True, **{n: dev[n] for n in state})
        null = torch.arange(K, dtype=torch.int32).expand(ROLES, tokens, K)
        hits, miss = hits.cpu(), miss.cpu()
        assert ((hits == null) | (miss == null)).all()
        assert torch.equal(torch.where(miss != null, miss, hits), want["slots"])
        for r in range(ROLES):                # the misses' slots are the fetch's destinations, the hits' never
            dst = set(want["fetch"][r, 1, :int(want["n_fetch"][r])].tolist())
            assert set(miss[r][miss[r] != null[r]].tolist()) <= dst
            assert not set(hits[r].flatten().tolist()) & (dst - {-1})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("tokens", [1, 4])
def test_lfu_at_qwen4_decode_shape(plugins, tokens):
    """Qwen4-35B-A3B's decode and verify calls (E 256, top-8, staging 32): about half the experts resident, the cache
    full, eight steps of one layer — every output, the map, the scores and the log the oracle's, step after step."""
    from holon_plugins.placement.lfu.reference import moe_resolve_lfu
    e, staging = 256, 32
    resolve = kernel(plugins, "cuda", "moe_resolve.lfu@1", "kernels.expert_io", experts=e, top_k=K, roles=ROLES,
                     staging=staging)
    g = torch.Generator().manual_seed(tokens)
    here = torch.rand(e, generator=g) < 0.52
    residency = torch.full((e, ROLES), -1, dtype=torch.int32)
    for r in range(ROLES):
        residency[here, r] = (K + staging + torch.randperm(int(here.sum()), generator=g)).int()
    host = torch.stack([torch.randperm(e, generator=g) for _ in range(ROLES)], 1).int()
    limits = torch.full((ROLES,), K + staging + int(here.sum()), dtype=torch.int32)
    ring, empty = torch.full((e, ROLES), -1, dtype=torch.int32), torch.zeros(ROLES, e, dtype=torch.int32)
    stage = (K + torch.arange(staging)).expand(ROLES, staging).int().contiguous()
    score, plan = (torch.randint(0, 6, (e,), generator=g) * 0.5).float(), torch.zeros(e + 1, dtype=torch.int32)
    dev = {n: t.cuda() for n, t in dict(residency=residency, host=host, limits=limits, ring=ring, empty=empty,
                                        stage=stage, score=score, plan=plan).items()}
    counts, routed, words = (torch.zeros(e, dtype=torch.int32, device="cuda") for _ in range(3))
    delta, n_delta = _log(8 * tokens * K, 0, "cuda")
    jobs, admitted = torch.zeros(1, 4, dtype=torch.int32, device="cuda"), 0
    for _ in range(8):
        ids = torch.stack([torch.randperm(e, generator=g)[:K] for _ in range(tokens)]).int()
        kinds = torch.full((tokens,), DECODE, dtype=torch.uint8)
        want = moe_resolve_lfu(ids, kinds, residency, host, limits, staging, score, 3, ring, stage, empty, 0, plan)
        slots, fetch, n_fetch, _ = resolve(ids.cuda(), kinds.cuda(), dev["residency"], dev["host"], dev["limits"],
                                           counts, routed, dev["ring"], dev["stage"], dev["empty"], words[:1],
                                           words[1:2], words[2:3], delta, n_delta, 3, dev["plan"], jobs,
                                           score=dev["score"])
        assert torch.equal(slots.cpu(), want["slots"]) and torch.equal(n_fetch.cpu(), want["n_fetch"])
        for r in range(ROLES):
            n = int(n_fetch[r])
            assert torch.equal(fetch[r, :, :n].cpu(), want["fetch"][r, :, :n])
        residency, score = want["residency"], want["score"].float()
        assert torch.equal(dev["residency"].cpu(), residency) and torch.equal(dev["score"].cpu(), score)
        records = torch.tensor(want["records"], dtype=torch.int32).view(-1, 3)
        assert torch.equal(delta[admitted:admitted + len(records)].cpu(), records)
        admitted += len(records)
    assert int(n_delta[0]) == admitted > 0 and int(words[2]) == 0          # misses admitted, no error bit


def _lfu_call(plugins, device: str, ids, kinds, resident: dict[int, int], score: dict[int, float]) -> dict:
    """One `moe_resolve.lfu@1` call at top-2 through the device's provider: the experts `resident` maps to their first
    slot (both roles), the rest missing; the map, scores and delta records after it."""
    provider = "placement.lfu" if device == "cpu" else "kernels.expert_io"
    resolve = kernel(plugins, device, "moe_resolve.lfu@1", provider, experts=E, top_k=2, roles=ROLES, staging=1)
    residency = torch.full((E, ROLES), -1, dtype=torch.int32)
    for e, slot in resident.items():
        residency[e] = torch.tensor([slot, slot + 1])
    scores = torch.zeros(E)
    for e, v in score.items():
        scores[e] = v
    dev = {n: t.to(device) for n, t in {"ids": torch.tensor(ids, dtype=torch.int32), "residency": residency,
                                        "kinds": torch.tensor(kinds, dtype=torch.uint8), "score": scores}.items()}
    words = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(3)]
    zeros = {n: torch.zeros(E, *shape, dtype=torch.int32, device=device) for n, shape in
             (("host", (ROLES,)), ("counts", ()), ("routed", ()), ("delta", (3,)))}
    ring = torch.full((E, ROLES), -1, dtype=torch.int32, device=device)
    stage = torch.full((ROLES, 1), 2, dtype=torch.int32, device=device)
    empty = torch.zeros(ROLES, 1, dtype=torch.int32, device=device)
    resolve(dev["ids"], dev["kinds"], dev["residency"], zeros["host"], torch.full((ROLES,), 40, dtype=torch.int32,
            device=device), zeros["counts"], zeros["routed"], ring, stage, empty, words[0].clone(), words[0],
            words[1], zeros["delta"], words[2], 0, torch.zeros(E + 1, dtype=torch.int32, device=device),
            torch.zeros(1, 4, dtype=torch.int32, device=device), score=dev["score"])
    delta = zeros["delta"]
    return {"residency": dev["residency"].cpu(), "score": dev["score"].cpu().numpy(),
            "records": [tuple(r) for r in delta[:int(words[2][0])].cpu().tolist()]}


@pytest.mark.parametrize("device", DEVICES)
def test_lfu_decays_then_counts_in_f32(plugins, device):
    """D4's order, through both providers: × 0.915, then + 1.0 per decode entry, each rounded in f32 (an expert at 1.5
    with 7 decode entries ends at 8.372499, where one add of 7 would give 8.3725); a prefill row's entry neither decays
    nor counts; equal scores pair by expert id; a candidate is admitted only when strictly hotter than its victim (a
    candidate at 0.5 with one entry reaches 1.4575, exactly what a victim at 1.5928961 decays to: not admitted)."""
    f = np.float32
    out = _lfu_call(plugins, device, [[1, 2], [1, 3], [7, 2]], [DECODE, DECODE, PREFILL], {4: 11, 5: 13, 6: 15},
                    {1: 1.0, 2: 0.0, 4: 0.5, 5: 1.915, 6: 0.5})
    assert out["score"][1] == f(f(f(1.0) * f(0.915)) + f(1.0)) + f(1.0) and out["score"][7] == 0
    # candidates 1 (2.915), 2, 3 (1.0, a tie: 2 first) against victims 4, 6 (0.4575, a tie: 4 first), 5 (1.752…)
    assert out["records"] == [(0, 1, 4), (0, 2, 6)]                 # 3 (1.0) is not hotter than 5: the pairing stops
    assert out["residency"][1].tolist() == [11, 12] and out["residency"][2].tolist() == [15, 16]
    assert out["residency"][4].tolist() == out["residency"][6].tolist() == [-1, -1]
    out = _lfu_call(plugins, device, [[9, 1]] * 7, [DECODE] * 7, {}, {9: 1.5})
    assert out["score"][9] == f(8.372499) != f(f(f(1.5) * f(0.915)) + f(7))
    out = _lfu_call(plugins, device, [[2, 3]], [DECODE], {4: 11}, {2: 0.5, 4: 1.5928961})
    assert out["score"][2] == out["score"][4] == f(1.4575) and out["records"] == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("policy", sorted(VARIANTS))
@pytest.mark.parametrize("need", [(0, 0, 0), (1, 0, 0), (0, 7, 3), (5, 2, 9), (10_000,) * 3])
def test_lend_matches_the_oracle(plugins, policy, need):
    """`lend` picks whole experts only, coldest first (ties by expert id, then layer), for each class c the first
    need[c] holding a slot of c: 6 layers over 3 classes (the second role's class differs by layer), states with ties,
    and some experts resident in one role only (never lent). On the device without a host sync."""
    resolve = kernel(plugins, "cuda", f"moe_resolve.{policy}@1", "kernels.expert_io", experts=E, top_k=K, roles=ROLES,
                     staging=E)
    oracle = importlib.import_module(f"holon_plugins.placement.{policy}.reference").lend
    g = torch.Generator().manual_seed(sum(need))
    residency = torch.where(torch.rand(6, E, 1, generator=g) < 0.4, 50, -1).int().expand(6, E, ROLES).clone()
    residency[torch.rand(6, E, ROLES, generator=g) < 0.03] = -1
    classes = torch.tensor([[0, 1], [0, 1], [0, 2], [0, 1], [0, 2], [0, 2]])
    state = {n_: torch.stack([_state(policy, 6 * sum(need) + layer)[n_] for layer in range(6)])
             for n_ in VARIANTS[policy]}
    want = oracle(np.array(need), residency, classes, *state.values())
    args = torch.tensor(need).cuda(), residency.cuda(), classes.cuda()
    dev = {k: v.cuda() for k, v in state.items()}
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = resolve.lend(*args, **dev)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(got.cpu(), want)
    whole = (residency >= 0).all(-1)
    assert not (want & ~whole).any()
    holds = torch.zeros(6, 3, dtype=torch.bool)
    holds[torch.arange(6)[:, None], classes] = True
    for c in range(3):                          # each class's need met, or every holder lent
        holders = whole & holds[:, c, None]
        assert int((want & holders).sum()) >= min(need[c], int(holders.sum()))


@pytest.mark.parametrize("device", DEVICES)
def test_lfus_lend_range_is_its_lend_tail_at_the_limits(plugins, device):
    """`lend_range(cls, lo, hi)` (docs/dev/v1-arena-tables.md D3, `moe_resolve.*@1`'s minor) picks the experts holding
    a slot of class `cls` in [lo, hi), in any role: F11 keeps no spares, so at hi = limits it is
    `lend_tail(cls, limits − lo)`; each provider as the oracle, on the device without a host sync."""
    from holon_plugins.placement.lfu.reference import lend_range

    resolve = kernel(plugins, device, "moe_resolve.lfu@1", "placement.lfu" if device == "cpu" else "kernels.expert_io",
                     experts=E, top_k=K, roles=ROLES, staging=E)
    g = torch.Generator().manual_seed(5)
    residency = (K + torch.stack([torch.randperm(300, generator=g)[:E] for _ in range(6 * ROLES)])).int()
    residency = torch.where(torch.rand(6 * ROLES, E, generator=g) < 0.3, -1, residency)
    residency = residency.view(6, ROLES, E).transpose(1, 2).contiguous()
    classes = torch.tensor([[0, 1], [0, 1], [0, 2], [0, 1], [1, 2], [0, 2]])
    limits = torch.full((6, ROLES), K + 300, dtype=torch.int32)
    dev = [t.to(device) for t in (residency, classes, limits)]
    ranges, score, got = ((1, K + 280, K + 300), (1, K + 100, K + 140), (2, K, K + 300), (0, K + 50, K + 50)), \
        torch.zeros(6, E, device=device), []
    if device == "cuda":
        torch.cuda.set_sync_debug_mode("error")
    try:
        for cls, lo, hi in ranges:
            got.append((resolve.lend_range(cls, lo, hi, *dev, score=score),
                        resolve.lend_tail(cls, hi - lo, *dev, score=score)))
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode("default")
    for (cls, lo, hi), (ranged, tail) in zip(ranges, got, strict=True):
        assert torch.equal(ranged.cpu(), lend_range(cls, lo, hi, residency, classes, limits)), (cls, lo, hi)
        assert hi < K + 300 or (torch.equal(ranged, tail) and ranged.any())
    mine = (classes[:, None, :] == 1) & (residency >= K + 100) & (residency < K + 140)
    assert torch.equal(lend_range(1, K + 100, K + 140, residency, classes, limits), mine.any(-1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mapped", [True, False])
def test_fetch_gathers_the_listed_units(plugins, device, mapped):
    if mapped and device == "cpu":
        pytest.skip("a mapped host pool is the CUDA case")
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    unit, staging, n = 4096 + 48, 6, 4
    fetch_ = kernel(plugins, device, EXPERT_FETCH, provider, unit_bytes=unit, staging=staging)
    g = torch.Generator().manual_seed(0)
    data = torch.randint(0, 256, (10, unit), dtype=torch.uint8, generator=g)
    if mapped:
        host = platform.host_memory(data.numel(), torch.device(device), mapped=True)
        host.view(10, unit).copy_(data)
        src = platform.device_alias(host, torch.device(device)).view(10, unit)
    else:
        src = data.to(device)
    dst = torch.randint(0, 256, (K + staging + 30, unit), dtype=torch.uint8, generator=g).to(device)
    units = torch.tensor([[7, 2, 9, 2, 0, 5], [K + 1, K + 29, K, K + 3, K + 4, K + 5]], dtype=torch.int32)
    want = reference.expert_fetch(units, n, data, dst.cpu())
    fetch_(units.to(device), torch.tensor([n], dtype=torch.int32, device=device), src, dst)
    assert torch.equal(dst.cpu(), want)
    assert torch.equal(want[K + 29], data[2]) and not torch.equal(want[K + 4], data[0])
    wide = torch.randint(0, 256, (K + staging + 30, unit + 4096), dtype=torch.uint8, generator=g)   # (D8x: strided
    want = reference.expert_fetch(units, n, data, wide[:, :unit])              # rows, landing rows' first bytes)
    rows = wide.to(device)
    fetch_(units.to(device), torch.tensor([n], dtype=torch.int32, device=device), src, rows[:, :unit])
    assert torch.equal(rows[:, :unit].cpu(), want) and torch.equal(want[K + 29], data[2])
    assert torch.equal(rows[:, unit:].cpu(), wide[:, unit:])
    if hasattr(fetch_, "gather_roles"):         # both roles in one launch: each its own list, units and slots
        dst2 = torch.randint(0, 256, (K + staging + 30, unit + 16), dtype=torch.uint8, generator=g)
        data2 = torch.randint(0, 256, (10, unit + 16), dtype=torch.uint8, generator=g)
        units2 = torch.tensor([[3, 8, 1, 4, 6, 9], [K + 2, K, K + 7, K + 9, K + 1, K + 6]], dtype=torch.int32)
        want2 = reference.expert_fetch(units2, 6, data2, dst2.clone())
        first = reference.expert_fetch(units, 2, data, dst.cpu())
        d2 = dst2.to(device)
        fetch_.gather_roles(torch.stack([units, units2]).to(device), torch.tensor([2, 6], dtype=torch.int32,
                            device=device), [src, data2.to(device)], [dst, d2])
        assert torch.equal(dst.cpu(), first) and torch.equal(d2.cpu(), want2)
        if getattr(fetch_, "parts", False):    # a pipelined pass's fetch, part by part: the same slots in the end
            d2 = torch.zeros_like(dst2).to(device)
            for i in range(4):
                fetch_.gather_roles(units2[None].to(device), torch.tensor([6], dtype=torch.int32, device=device),
                                    [data2.to(device)], [d2], part=i, parts=4)
                if i == 1:                     # parts of ⌈6 / 4⌉ = 2 entries: the first two parts, four of them
                    assert torch.equal(d2[units2[1, :4].long()].cpu(), data2[units2[0, :4].long()])
                    assert not d2[units2[1, 4:].long()].any()
            assert torch.equal(d2[units2[1].long()].cpu(), data2[units2[0].long()])
            d2.zero_()                         # an SSD round's fixed size: entries [r·4, (r + 1)·4)
            fetch_.gather_roles(units2[None].to(device), torch.tensor([6], dtype=torch.int32, device=device),
                                [data2.to(device)], [d2], part=1, size=4)
            assert torch.equal(d2[units2[1, 4:].long()].cpu(), data2[units2[0, 4:].long()])
            assert not d2[units2[1, :4].long()].any()
            with pytest.raises(ValueError, match="not both"):
                fetch_.gather_roles(units2[None].to(device), torch.tensor([6], dtype=torch.int32, device=device),
                                    [data2.to(device)], [d2], part=0, parts=2, size=4)


@pytest.mark.parametrize("device", DEVICES)
def test_fetch_reads_landing_rows_by_their_runs(plugins, device):
    """docs/dev/v1-glm.md D8f: from landing rows (each piece's extents at their offsets in an aligned superset, `runs`),
    a slot gets the extents back to back, as the oracle does — 16-byte-aligned runs and unaligned ones — through the
    instance's call and, both roles at once, `gather_roles`; landing rows wider than the slots."""
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    unit, row = 4096 + 48, 2 * 4096 + 8192
    fetch_ = kernel(plugins, device, EXPERT_FETCH, provider, unit_bytes=unit, staging=4)
    g = torch.Generator().manual_seed(1)
    rows = torch.randint(0, 256, (5, row), dtype=torch.uint8, generator=g)
    runs = torch.tensor([[[32, 2048], [8192 + 32, unit - 2048]], [[16, 4096], [4096 + 4096, 48]],
                         [[7, 1000], [9000, unit - 1000]], [[0, unit], [0, 0]], [[100, 3], [200, unit - 3]]],
                        dtype=torch.int64)
    dst = torch.randint(0, 256, (K + 8, unit), dtype=torch.uint8, generator=g)
    units = torch.tensor([[2, 0, 4, 1], [K + 1, K + 3, K, K + 7]], dtype=torch.int32)
    want = reference.expert_fetch(units, 4, rows, dst.clone(), runs)
    assert torch.equal(want[K + 3, :2048], rows[0, 32:32 + 2048])
    d = dst.to(device)
    fetch_(units.to(device), torch.tensor([4], dtype=torch.int32, device=device), rows.to(device), d, runs.to(device))
    assert torch.equal(d.cpu(), want)
    if hasattr(fetch_, "gather_roles"):
        d, d2 = dst.to(device), dst.to(device)
        units2 = torch.tensor([[3, 1, 0, 2], [K + 2, K + 4, K + 5, K + 6]], dtype=torch.int32)
        fetch_.gather_roles(torch.stack([units, units2]).to(device), torch.tensor([4, 3], dtype=torch.int32,
                            device=device), [rows.to(device)] * 2, [d, d2], runs=[runs.to(device)] * 2)
        assert torch.equal(d.cpu(), want)
        assert torch.equal(d2.cpu(), reference.expert_fetch(units2, 3, rows, dst.clone(), runs))


def test_prefetch_is_selected_for_its_copy_mode():
    """`expert_prefetch@1`'s `copy` fact reaches selection: a provider declaring one mode only (here a toy above the
    CPU provider's priority, `sm` only) serves that mode and is never selected for the other."""
    from holon.api import Constraint, KernelSpec

    plugins = PluginSet(discover())
    ctx = BuildContext(plugins, torch.device("cpu"))
    ctx.candidates(EXPERT_PREFETCH, {"unit_bytes": 16, "copy": "sm"})          # loads the installed providers
    plugins.regs.kernels.add("expert_prefetch", KernelSpec(
        op="expert_prefetch", provider="tests.sm_only", impl=object, requires=Constraint(devices=frozenset({"cpu"})),
        priority=100, supports=lambda f: f["copy"] == "sm"))
    picked = {copy: ctx.select_kernel(EXPERT_PREFETCH, site=copy, unit_bytes=16, copy=copy).provider
              for copy in ("sm", "dma")}
    assert picked == {"sm": "tests.sm_only", "dma": "testing.ref_kernels"}
    assert ctx.kernels["dma/expert_prefetch@1"]["facts"]["copy"] == "dma"             # the lock records the mode


@pytest.mark.parametrize("device", DEVICES)
def test_prefetch_copies_the_listed_units_before_its_wait(plugins, device):
    """`expert_prefetch@1` (D8's ring): `expert_fetch@1`'s copy from a mapped host pool (the store's allocation), its
    table and count on the device (SM copies) or on the host (copy engines), landed once the current stream has waited
    for the key; nothing else written."""
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    unit = 4096 + 48
    prefetch, engines = (kernel(plugins, device, EXPERT_PREFETCH, provider, unit_bytes=unit, copy=copy)
                         for copy in ("sm", "dma"))
    g = torch.Generator().manual_seed(1)
    data = torch.randint(0, 256, (10, unit), dtype=torch.uint8, generator=g)
    host = platform.host_memory(data.numel(), torch.device(device), mapped=True)
    host.view(10, unit).copy_(data)
    src = platform.device_alias(host, torch.device(device)).view(10, unit)
    dst = torch.randint(0, 256, (30, unit), dtype=torch.uint8, generator=g).to(device)
    fetch = torch.tensor([[7, 8, 9, 2, 0], [3, 4, 5, 20, 11]], dtype=torch.int32)
    want = reference.expert_fetch(fetch, 4, data, dst.cpu())
    dma = dst.clone()
    prefetch.start(5, fetch.to(device), torch.tensor([4], dtype=torch.int32, device=device), src, dst)
    engines.start(6, fetch, torch.tensor([4], dtype=torch.int32), host.view(10, unit), dma)    # the host's list
    prefetch.wait(5)
    engines.wait(6)
    assert torch.equal(dst.cpu(), want) and torch.equal(want[4], data[8]) and not torch.equal(want[11], data[0])
    assert torch.equal(dma.cpu(), want)


@pytest.mark.parametrize("device", DEVICES)
def test_patch_rows_publish_and_patch_the_cpus_entries(plugins, device):
    """`moe_patch_rows@1` (F5b): `publish` copies the rows of tokens with a CPU entry (as f32) into the CPU's input
    rows, others untouched; the call replaces exactly the CPU's entries of y with their rows."""
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    patch = kernel(plugins, device, MOE_PATCH_ROWS, provider, hidden=64, top_k=K, dtype="bfloat16")
    g = torch.Generator().manual_seed(2)
    x = torch.randn(5, 64, generator=g).bfloat16()
    cpu = torch.full((5, K), -1, dtype=torch.int32)
    cpu[1, 3], cpu[3, 0], cpu[3, 7] = 1 * K + 3, 3 * K, 3 * K + 7
    out, rows, y = torch.full((8, 64), 5.0), torch.randn(8 * K, 64, generator=g), torch.randn(5, K, 64, generator=g)
    want_out, want_y = reference.moe_publish_rows(x, cpu, out), reference.moe_patch_rows(y, rows, cpu)
    dev = [t.to(device) for t in (x, cpu, out, rows, y)]
    patch.publish(dev[0], dev[1], dev[2])
    patch(dev[4], dev[3], dev[1])
    assert torch.equal(dev[2].cpu(), want_out) and torch.equal(dev[4].cpu(), want_y)
    assert torch.equal(want_out[[1, 3]], x[[1, 3]].float()) and (want_out[[0, 2, 4, 5]] == 5).all()
    assert torch.equal(want_y[3, 7], rows[3 * K + 7]) and torch.equal(want_y[3, 1:7], y[3, 1:7])


def _tiered(seed: int, groups: int = 3, experts: int = 32, free: int = 3) -> dict[str, torch.Tensor]:
    """Exclusive tiers: a map of every layer (whole experts: a quarter in VRAM, some in RAM, the rest on the SSD),
    the RAM units of three classes (layer 2's down role in a class of its own) with `free` units left, heat with
    ties."""
    g = torch.Generator().manual_seed(seed)
    classes = torch.tensor([[0, 1], [0, 1], [0, 2]], dtype=torch.int32)[:groups]
    capacity = torch.zeros(3, dtype=torch.int32)
    residency = torch.full((groups, experts, ROLES), -2, dtype=torch.int32)
    host = torch.full((groups, experts, ROLES), -1, dtype=torch.int32)
    slot = K + E                                             # cache slots past the staging slots
    owner = torch.full((3, 64), -1, dtype=torch.int32)
    for gg in range(groups):
        for e in torch.randperm(experts, generator=g).tolist():
            roll = float(torch.rand(1, generator=g))
            if roll < 0.25:
                residency[gg, e] = slot
                slot += 1
            elif roll < 0.6:
                for r in range(ROLES):
                    c = int(classes[gg, r])
                    u = int(capacity[c])
                    owner[c, u], host[gg, e, r] = gg * experts + e, u
                    capacity[c] += 1
                residency[gg, e] = -1
    capacity += free
    piece = torch.arange(groups * experts * ROLES, dtype=torch.int32).view(groups, experts, ROLES) // ROLES
    heat = (torch.randint(0, 6, (groups, experts), generator=g) * 0.5).float()
    return {"residency": residency, "host": host, "classes": classes, "owner": owner, "capacity": capacity,
            "piece": piece, "heat": heat}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("free", [0, 2])
def test_tiers_place_a_policys_spares_by_its_int_heat(plugins, device, free):
    """docs/dev/v1-glm.md D8a: a policy with spares (F10) under exclusive tiers — a spare refilled, its owner still
    mapped (`(g, SPARE, b)`): b placed as a victim is (free units, else over RAM's coldest by the int32 heat, else the
    SSD), its slots demoted; an owner back in its spare (`(g, OWN, b)`): its RAM units free; a promotion into a spare
    whose owner left VRAM before: as into empty slots (no staging, no placement) — the oracle's, exactly."""
    experts, layer = 32, 2
    t = _tiered(5, free=free)
    heat = (t["heat"] * 2).int()                                # an int32 heat (placement.promote's `last`)
    res = t["residency"][layer]
    vram = (res >= 0).all(-1).nonzero().flatten().tolist()
    ram = ((res == -1).all(-1) & (t["host"][layer] >= 0).all(-1)).nonzero().flatten().tolist()
    v, back, gone = vram[0], ram[0], ram[1]                     # a refill victim; an owner back; a spare's owner
    res[back] = K + E + 100                                     # (back in its spare's slots)
    a = (res == -2).all(-1).nonzero().flatten()[0].item()       # promoted into gone's spare, from the SSD
    res[a] = K + E + 101
    ids = torch.tensor([[a, v]], dtype=torch.int32)
    kinds = torch.tensor([DECODE], dtype=torch.uint8)
    fetch = torch.full((ROLES, 2, E), -1, dtype=torch.int32)
    fetch[:, 0, 0], fetch[:, 1, 0] = -2 - a, K + E + 101
    n_fetch = torch.ones(ROLES, dtype=torch.int32)
    stage = (K + torch.arange(E)).expand(ROLES, E).int().contiguous()
    records = [(layer, -5, back), (layer, a, gone), (layer, -4, v)]
    want = reference.moe_tiers(ids, kinds, layer, fetch, n_fetch, stage, records, t["residency"], t["host"],
                               t["piece"], t["classes"], t["owner"], t["capacity"], heat, 4)
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    tiers = kernel(plugins, device, MOE_TIERS, provider, experts=experts, top_k=K, roles=ROLES)
    delta = torch.tensor(records, dtype=torch.int32)
    dev = {n: x.clone().to(device) for n, x in (t | {"fetch": fetch, "n_fetch": n_fetch, "stage": stage, "ids": ids,
                                                     "kinds": kinds, "delta": delta, "heat": heat}).items()}
    out = {"io": torch.zeros(ROLES, 1 + E, 3, dtype=torch.int32), "moves": torch.zeros(ROLES, 4, E, dtype=torch.int32),
           "n_moves": torch.zeros(ROLES, 2, dtype=torch.int32), "ssd": torch.full((ROLES, 2, E), -1, dtype=torch.int32),
           "n_ssd": torch.zeros(ROLES, dtype=torch.int32), "n_ram": torch.zeros(ROLES, dtype=torch.int32),
           "hit": torch.full((ROLES, 2, E), -1, dtype=torch.int32), "n_hit": torch.zeros(ROLES, dtype=torch.int32)}
    out = {n: x.to(device) for n, x in out.items()}
    tiers(dev["ids"], dev["kinds"], layer, dev["fetch"], dev["n_fetch"], dev["stage"], dev["delta"],
          torch.zeros(1, dtype=torch.int32, device=device), torch.tensor([3], dtype=torch.int32, device=device),
          dev["residency"], dev["host"], dev["piece"], dev["classes"], dev["owner"], dev["capacity"], dev["heat"],
          out["io"], out["moves"], out["n_moves"], out["ssd"], out["n_ssd"], out["n_ram"], 4, None, out["hit"],
          out["n_hit"])
    for name in ("residency", "host", "owner"):
        assert torch.equal(dev[name].cpu(), want[name]), name
    assert torch.equal(out["n_moves"].cpu(), want["n_moves"]) and torch.equal(out["ssd"][:, :, :1].cpu(),
                                                                              want["ssd"][:, :, :1])
    assert (want["host"][layer, back] == -1).all() and not (want["owner"] == layer * experts + back).any()
    assert int(want["n_moves"][0, 1]) == 0 and want["ssd"][0, 1, 0] == K + E + 101    # a: straight into its slots
    assert (want["residency"][layer, v] < 0).all() and int(want["n_moves"][0, 0]) == int(
        (want["residency"][layer, v] == -1).all())                                     # v placed, demoted if in RAM


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ["lfu", ""])
@pytest.mark.parametrize("tokens, free, ahead", [(1, 0, False), (6, 3, False), (12, 0, True), (40, 20, False),
                                                 (40, 20, True), (6, 0, False)])
def test_tiers_match_the_oracle(plugins, device, policy, tokens, free, ahead):
    """`moe_tiers@2` after a resolve (F11's, or @1's) with exclusive tiers: admissions staged and moved into their
    victims' slots, victims demoted into the admitted's RAM units, free units or RAM's coldest expert's (displaced to
    the SSD) or sent to the SSD; decode SSD misses kept the same way; every SSD read listed with its unit; the map, RAM
    units, owners, fetch list, reads, demotions and moves the oracle's, exactly. Without heat (@1) nothing is
    displaced. SSD reads land in landing rows (docs/dev/v1-glm.md D8f): the j-th by id in row j % rows (rows 3: rounds),
    its io row (piece, row, keep unit), its own fetch list; the RAM entries stay in the fetch list, in order. A miss
    the layer read ahead (`ahead`: every other SSD-only expert) is listed with its row, not read, never kept — with
    decode rows and free RAM units beside it (docs/dev/v1-glm.md D8f; step 1's review A S1-m2, C S1-m3). With heat,
    units stamped by the previous call (a third of them) are never displaced, the call's demotions stamp theirs and the
    clock advances (docs/dev/v1-glm.md §13 step 7: moves beside the next calls). The layer's RAM experts all equally
    cold (6 tokens, no free unit: more placements than free units, each displacement a tie by index)."""
    from holon_plugins.placement.lfu.reference import moe_resolve_lfu

    experts, layer = 32, 2
    t = _tiered(tokens + 7 * free, free=free)
    g = torch.Generator().manual_seed(tokens)
    ids = torch.stack([torch.randperm(experts, generator=g)[:K] for _ in range(tokens)]).int()
    kinds = torch.full((tokens,), DECODE, dtype=torch.uint8)
    kinds[torch.rand(tokens, generator=g) < 0.2] = PREFILL
    stage = (K + torch.arange(E)).expand(ROLES, E).int().contiguous()
    limits = torch.full((ROLES,), K + E + 200, dtype=torch.int32)
    residency = t["residency"][layer].clone()
    if policy:
        out = moe_resolve_lfu(ids, kinds, residency, t["host"][layer], limits, E, t["heat"][layer], layer, stage=stage)
        fetch, n_fetch, records, after = out["fetch"], out["n_fetch"], out["records"], out["residency"]
        t["heat"][layer] = out["score"]
    else:
        fetch, n_fetch = reference.moe_resolve(ids, kinds, residency, t["host"][layer], limits, E, stage=stage)[1:3]
        records, after = [], residency
    t["residency"][layer] = after
    if tokens == 6 and not free and policy:             # RAM's experts of the layer all equally cold: ties by index
        ram = (after == -1).all(-1) & (t["host"][layer] >= 0).all(-1)
        t["heat"][layer][ram] = t["heat"][layer].min() - 1
    heat = t["heat"] if policy else None
    rows = 3
    sets = torch.full((experts,), -1, dtype=torch.int32)
    if ahead:                                           # every other SSD-only expert of the layer, rows 3 on
        only = (t["residency"][layer] == -2).all(-1).nonzero().flatten()[::2]
        sets[only] = rows + torch.arange(len(only), dtype=torch.int32)
    stamps = None
    if policy:                                          # a third of the units demoted into by the previous call
        stamp = torch.where(torch.rand(t["owner"].shape, generator=g) < 1 / 3, 5, -1).int()
        stamps = (stamp, torch.tensor([5], dtype=torch.int32))
    want = reference.moe_tiers(ids, kinds, layer, fetch, n_fetch, stage, records, t["residency"], t["host"],
                               t["piece"], t["classes"], t["owner"], t["capacity"], heat, rows,
                               sets if ahead else None, *(stamps or ()))
    provider = "testing.ref_kernels" if device == "cpu" else "kernels.expert_io"
    tiers = kernel(plugins, device, MOE_TIERS, provider, experts=experts, top_k=K, roles=ROLES)
    delta = torch.tensor([(layer, a, b) for _, a, b in records] or [[0, 0, 0]], dtype=torch.int32).view(-1, 3)
    dev = {n: v.clone().to(device) for n, v in (t | {"fetch": fetch, "n_fetch": n_fetch, "stage": stage, "ids": ids,
                                                       "kinds": kinds, "delta": delta}).items()}
    io = torch.zeros(ROLES, 1 + E, 3, dtype=torch.int32, device=device)
    moves = torch.zeros(ROLES, 4, E, dtype=torch.int32, device=device)
    n_moves = torch.zeros(ROLES, 2, dtype=torch.int32, device=device)
    ssd = torch.full((ROLES, 2, E), -1, dtype=torch.int32, device=device)
    n_ssd, n_ram, n_hit = (torch.zeros(ROLES, dtype=torch.int32, device=device) for _ in range(3))
    hit = torch.full((ROLES, 2, E), -1, dtype=torch.int32, device=device)
    dev_stamps = [x.clone().to(device) for x in stamps or ()]
    tiers(dev["ids"], dev["kinds"], layer, dev["fetch"], dev["n_fetch"], dev["stage"], dev["delta"],
          torch.zeros(1, dtype=torch.int32, device=device), torch.tensor([len(records)], dtype=torch.int32,
                                                                         device=device),
          dev["residency"], dev["host"], dev["piece"], dev["classes"], dev["owner"], dev["capacity"],
          dev["heat"] if policy else None, io, moves, n_moves, ssd, n_ssd, n_ram, rows,
          sets.to(device) if ahead else None, hit, n_hit, *dev_stamps)
    if stamps:
        assert torch.equal(dev_stamps[0].cpu(), want["stamp"]) and int(dev_stamps[1]) == int(want["clock"][0]) == 6
    for name in ("residency", "host", "owner"):
        assert torch.equal(dev[name].cpu(), want[name]), name
    assert torch.equal(n_moves.cpu(), want["n_moves"]) and torch.equal(n_ram.cpu(), want["n_ram"])
    assert torch.equal(n_ssd.cpu(), want["n_ssd"]) and torch.equal(n_hit.cpu(), want["n_hit"])
    assert not ahead or int(want["n_hit"][0]) > 0
    for r in range(ROLES):
        assert torch.equal(dev["fetch"][r, :, :int(n_ram[r])].cpu(), want["fetch"][r, :, :int(n_ram[r])])
        assert torch.equal(ssd[r, :, :int(n_ssd[r])].cpu(), want["ssd"][r, :, :int(n_ssd[r])])
        assert torch.equal(hit[r, :, :int(n_hit[r])].cpu(), want["hit"][r, :, :int(n_hit[r])])
    if tokens == 6 and not free and policy:             # (a tie was taken: one of the equally cold displaced)
        assert int(((t["residency"] == -1).all(-1) & (want["residency"] == -2).all(-1)).sum()) > 0
    for r in range(ROLES):
        assert io[r, 0, 0] == len(want["io"][r]) and io[r, 1:1 + len(want["io"][r])].cpu().tolist() == \
            [list(x) for x in want["io"][r]]
        for part, n in ((slice(0, 2), want["n_moves"][r, 0]), (slice(2, 4), want["n_moves"][r, 1])):
            assert torch.equal(moves[r, part, :n].cpu(), want["moves"][r, part, :n])
    # the contract's own terms, on the oracle: exclusive (a RAM unit has one owner, a piece one place), SSD reads land
    res, host, own = want["residency"], want["host"], want["owner"]
    for c in range(3):
        held = own[c, :int(t["capacity"][c])]
        assert len(set(held[held >= 0].tolist())) == int((held >= 0).sum())
    assert ((res == -1) == (host >= 0)).all() and ((res >= 0) | (res == -1) | (res == -2)).all()
    reads = sum(len(x) for x in want["io"]) + int(want["n_hit"].sum())
    assert reads == sum(int((fetch[r, 0, :int(n_fetch[r])] <= -2).sum()) for r in range(ROLES))
    assert all(int(want["n_ram"][r] + want["n_ssd"][r] + want["n_hit"][r]) == int(n_fetch[r]) for r in range(ROLES))
    assert all(row == j % rows for x in want["io"] for j, (_, row, _) in enumerate(x))
    if policy and tokens == 1:                                    # (the cases' coverage, checked once)
        assert records and (want["n_moves"][:, 0] > 0).all()         # victims demoted
    if tokens == 40 and free:
        assert (want["residency"] == -2).sum() < (t["residency"] == -2).sum()   # SSD reads kept in free units
    if ahead:                                                   # a read-ahead hit: no read, never kept in RAM
        early = (sets >= 0).nonzero().flatten()
        assert not (want["residency"][layer, early] == -1).any()
        assert all(not {piece for piece, _, _ in want["io"][r]} & {int(t["piece"][layer, e, r]) for e in early}
                   for r in range(ROLES))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_loan_over_several_ranges_fills_them_in_order(plugins):
    """`activation_loan@1`'s `use_ranges` (docs/dev/v1-glm.md D8w): the caching allocator's segments cut from the ranges
    in the given order (the smallest first: a segment the first range holds goes there; one only a later range holds
    goes there), none outside them while they hold it, a returned segment coalesced within its range, a range set
    refused while segments are out or where two ranges overlap; past every range, the device's own memory, counted."""
    loan = kernel(plugins, "cuda", "activation_loan@1", "kernels.expert_io")
    whole = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    # 8 MiB, then 48 MiB, a gap between; neither starting where `whole` does (torch's allocator keys its blocks by
    # address: a segment there would alias `whole`'s block, freed with the pool)
    small, large = whole[2 << 20:10 << 20], whole[16 << 20:]

    def inside(t: torch.Tensor, r: torch.Tensor) -> bool:
        return r.data_ptr() <= t.data_ptr() and t.data_ptr() + t.nbytes <= r.data_ptr() + r.numel()
    with loan.use_ranges([small, large]):
        a = torch.empty(512 << 10, dtype=torch.uint8, device="cuda")        # (a 2 MiB segment): the small range
        b = torch.empty(30 << 20, dtype=torch.uint8, device="cuda")         # only the large range holds it
    placed = inside(a, small), inside(b, large), loan.lib.loan_overflow()   # (no tensor in an assert: pytest keeps
    with pytest.raises(RuntimeError, match="still out"):                    # its operands past the pool's release)
        loan.lib.loan_set_ranges([small.data_ptr()], [small.numel()])
    del a, b
    loan.release()
    assert placed == (True, True, 0)
    with pytest.raises(RuntimeError, match="overlap"):
        loan.lib.loan_set_ranges([whole.data_ptr(), small.data_ptr()], [whole.numel(), small.numel()])
    with loan.use_ranges([small, large]):
        c = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")         # the large range, whole again
        d = torch.empty(20 << 20, dtype=torch.uint8, device="cuda")         # no range holds it: the device's
    placed = inside(c, large), inside(d, small) or inside(d, large), loan.lib.loan_overflow() >= 20 << 20
    del c, d
    loan.release()
    assert placed == (True, False, True)
