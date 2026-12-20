"""L0-dist: the default sampler draws from exactly the oracle's distribution, reproducibly per (seed, position)."""
import dataclasses

import numpy as np
import pytest
import torch
from holon.api import SamplingParams
from holon.core.plugins import PluginSet, discover

V = 40
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@dataclasses.dataclass
class _Plan:
    slots: np.ndarray
    n_logits: np.ndarray
    start_upper: np.ndarray
    n_query: np.ndarray


@dataclasses.dataclass
class _Ctx:
    batch: object


@dataclasses.dataclass
class _Dev:
    slots: torch.Tensor
    positions: torch.Tensor
    logits_index: torch.Tensor
    logits_rows: torch.Tensor


def _ctx(slots, positions, logits=1):
    """One sampled row per entry: the token drawn at `positions[i]` for slot `slots[i]`; the plan's logits rows per
    entry `logits` (1: a decode step's chunks; more: a verify step's, of `ELEMENTS`)."""
    n = len(slots)
    plan = _Plan(np.asarray(slots, np.int32), np.full(n, logits, np.int32), np.asarray(positions, np.int64) - 1,
                 np.ones(n, np.int32))
    dev = _Dev(torch.as_tensor(plan.slots), torch.as_tensor(plan.start_upper), torch.arange(n), torch.arange(n))
    return _Ctx(dataclasses.make_dataclass("B", ["plan", "dev"])(plan, dev))


@pytest.fixture(scope="module")
def std():
    plugins = PluginSet(discover())
    plugin = plugins.load("std.sampling")
    import importlib
    return plugin, importlib.import_module("holon_std.sampling.reference")


PARAMS = [SamplingParams(temperature=0.7), SamplingParams(top_k=5), SamplingParams(top_p=0.8),
          SamplingParams(temperature=1.3, min_p=0.1), SamplingParams(temperature=0.9, top_k=12, top_p=0.9, min_p=0.02)]
# Distinct fp32 logits (the next float up) whose probabilities round equal: top-k keeps the larger, as the oracle does.
EDGES = [(SamplingParams(top_k=1), [-1.0] * 3 + [0.25] + [-1.0] * 3 + [float(np.nextafter(np.float32(0.25), 1))]),
         (SamplingParams(top_k=3), [2.0, 1.5, 0.1, float(np.nextafter(np.float32(0.1), 1)), -3.0, -3.0])]


@pytest.mark.parametrize("params, logits", [(p, None) for p in PARAMS] + EDGES,
                         ids=[f"T{p.temperature}k{p.top_k}p{p.top_p}m{p.min_p}" + ("-tie" if x else "")
                              for p, x in [(p, None) for p in PARAMS] + EDGES])
def test_draws_follow_the_oracle(std, params, logits):
    plugin, ref = std
    logits = torch.randn(V, generator=torch.Generator().manual_seed(0)) * 2 if logits is None else torch.tensor(logits)
    v = len(logits)
    sampler = plugin.sampler(1, torch.device("cpu"))
    sampler.admit(0, dataclasses.replace(params, seed=1234))
    n = 100_000
    tokens = sampler.sample(logits.expand(n, v).contiguous(), _ctx([0] * n, np.arange(n))).tokens
    freq = torch.bincount(tokens, minlength=v).double() / n
    p = ref.probs(logits, params)
    assert (freq[p == 0] == 0).all()                       # filtered tokens are never drawn
    assert 0.5 * (freq - p).abs().sum() < 0.02             # total variation (expected ≈ 0.01 at this n)
    law = sampler.distribution(logits[None], _ctx([0], [1]))[0]          # the law a verifier reads: the oracle's
    assert torch.equal(law > 0, p > 0) and (law.double() - p).abs().max() < 1e-6


def test_draws_depend_only_on_seed_and_position(std):
    plugin, _ = std
    logits = torch.randn(6, V, generator=torch.Generator().manual_seed(1))
    a = plugin.sampler(4, torch.device("cpu"))
    for slot in range(4):
        a.admit(slot, SamplingParams(temperature=1.0, seed=100 + slot))
    together = a.sample(logits, _ctx([0, 1, 2, 3, 0, 1], [5, 5, 5, 5, 9, 9])).tokens
    b = plugin.sampler(8, torch.device("cpu"))                       # other slots, other batch composition
    b.admit(7, SamplingParams(temperature=1.0, seed=101))
    alone = b.sample(logits[[1, 5]], _ctx([7, 7], [5, 9])).tokens
    assert together[[1, 5]].tolist() == alone.tolist()
    # The laws of some of a step's rows (`rows`: a drafter's own scores per row) are those rows' laws in the whole step.
    c = plugin.sampler(4, torch.device("cpu"))
    for slot, params in enumerate(PARAMS[:4]):
        c.admit(slot, dataclasses.replace(params, seed=slot))
    ctx, picked = _ctx([0, 1, 2, 3, 0, 1], [5, 5, 5, 5, 9, 9]), torch.tensor([1, 2, 5])
    assert torch.equal(c.distribution(logits[picked], ctx, rows=picked), c.distribution(logits, ctx)[picked])


def test_greedy_and_logprobs(std):
    plugin, ref = std
    logits = torch.randn(3, V, generator=torch.Generator().manual_seed(2))
    s = plugin.sampler(3, torch.device("cpu"))
    s.admit(0, SamplingParams(temperature=0.0, seed=1, logprobs=3))
    s.admit(1, SamplingParams(temperature=1.0, seed=2))
    s.admit(2, SamplingParams(temperature=0.0, seed=3, logprobs=0))
    out = s.sample(logits, _ctx([0, 1, 2], [1, 1, 1]))
    assert out.tokens[[0, 2]].tolist() == logits[[0, 2]].argmax(-1).tolist()
    lp = logits.log_softmax(-1)
    torch.testing.assert_close(out.logprobs, lp.gather(-1, out.tokens[:, None])[:, 0])
    assert out.top_ids[0].tolist() == lp[0].topk(3).indices.tolist()
    # A temperature too small to scale by is greedy, beside sampled rows too (1e-38: logits / T overflowed to NaN
    # rows), and so is NaN, in the oracle as well.
    x, ctx = logits * 4, _ctx([0, 1, 2], [1, 1, 1])
    greedy = x.argmax(-1)
    for t in (1e-38, float("nan")):
        s.admit(2, SamplingParams(temperature=t, top_k=5, seed=3))
        law = s.distribution(x, ctx)
        assert s.sample(x, ctx).tokens[[0, 2]].tolist() == greedy[[0, 2]].tolist() and not law.isnan().any()
        assert torch.equal(law[[0, 2]], torch.nn.functional.one_hot(greedy[[0, 2]], V).float())
        assert torch.equal(ref.probs(x[2], SamplingParams(temperature=t)), law[2].double())
    # One too hot for fp32 is the hottest that fits, a masked (constrained) row too: -inf / inf was NaN, 1e300 an error.
    x[2, ::2] = float("-inf")
    for t in (float("inf"), 1e300):
        s.admit(2, SamplingParams(temperature=t, top_k=5, seed=3))
        law = s.distribution(x, ctx)
        assert not law.isnan().any() and (law[2, ::2] == 0).all() and s.sample(x, ctx).tokens[2] % 2 == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.l0, GPU])])
def test_inverse_cdf_matches_the_oracle_cdf_at_full_vocabulary(device):
    # Deterministic: for a grid of uniforms, the drawn token is the one whose float64 CDF interval contains u (on
    # CUDA through the sampler's own scan, over many tiles).
    from holon_std.sampling import sampler
    v = 151_936
    q = (torch.randn(1, v, generator=torch.Generator().manual_seed(3)) * 3).softmax(-1)
    cdf = q[0].double().cumsum(0)
    pick, qd = sampler.Sampler(1, torch.device(device))._draw, q.to(device)
    for u in torch.linspace(1e-4, 1 - 1e-4, 257):
        t = int(pick(qd, u.reshape(1).float().to(device))[0])
        lo, hi = (cdf[t - 1] if t else 0.0), cdf[t]
        assert lo - 1e-6 <= u.item() * cdf[-1] < hi + 1e-6


def test_rows_are_drawn_a_chunk_at_a_time_bitwise(std, monkeypatch):
    """Sampled rows go a chunk at a time (a vocabulary-wide sort per chunk, not per step): the draws and the laws are
    the whole batch's, bit for bit, for every mix of greedy, plain and filtered rows."""
    from holon_std.sampling import sampler as module
    plugin, _ = std
    monkeypatch.setattr(module, "ELEMENTS", module.ALIGN * V)                   # chunks of 4 rows
    n = 3 * module._chunk(V) + 5
    logits = torch.randn(n, V, generator=torch.Generator().manual_seed(4)) * 2
    s = plugin.sampler(len(PARAMS) + 1, torch.device("cpu"))
    for slot, params in enumerate(PARAMS + [SamplingParams(temperature=0.0)]):
        s.admit(slot, dataclasses.replace(params, seed=slot))
    ctx = _ctx([i % (len(PARAMS) + 1) for i in range(n)], np.arange(n) + 3)
    chunked = s.sample(logits, ctx).tokens, s.distribution(logits, ctx)
    monkeypatch.setattr(module, "ELEMENTS", 2 * n * V)
    whole = s.sample(logits, ctx).tokens, s.distribution(logits, ctx)
    assert torch.equal(chunked[0], whole[0]) and torch.equal(chunked[1], whole[1])


@GPU
def test_a_wide_filtered_step_peaks_at_a_chunk(std):
    """A 4-row verify of 64 sequences over a 248K vocabulary, every row filtered and sampled: the sampler's memory
    past its logits is a chunk's temporaries (≈ 0.1 GB), not the batch's sort (≈ 1.8 GB, which ran out of memory on
    a full RTX A5000 at 64 sequences and `--memory-fraction 0.97`)."""
    plugin, _ = std
    n, vocab = 256, 248_320
    s = plugin.sampler(64, torch.device("cuda"))
    for slot in range(64):
        s.admit(slot, SamplingParams(temperature=1.0, top_p=0.9, seed=slot, logprobs=20))
    ctx = _ctx([i // 4 for i in range(n)], np.arange(n) + 1, logits=4)
    ctx.batch.dev = _Dev(*(t.cuda() for t in dataclasses.astuple(ctx.batch.dev)))
    logits = torch.randn(n, vocab, device="cuda")
    s.sample(logits, ctx)                            # (warm: the allocator's blocks)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    s.sample(logits, ctx)
    torch.cuda.synchronize()
    past = torch.cuda.max_memory_allocated() - base
    assert past < 2.5 * n * vocab * 4, past         # the log-softmax for logprobs, a chunk's sort: < 0.64 GB


@pytest.mark.l0
@GPU
@pytest.mark.parametrize("vocab", [248_320, 202_048, 1_000])
def test_a_row_scans_and_draws_alone_as_in_a_chunk(std, vocab):
    """A row's CDF on CUDA is the same bits alone (twice), in chunks of 2, 4 and a chunk's rows, and within 1e-6 of
    float64 everywhere; the fused draw picks what `draw` picks on it; its draws alone are its draws as a step's last,
    one-row chunk (a chunk's rows + 1). Torch scanned a lone row with CUB's look-back, whose fp32 order follows the
    CTAs' timing: a one-row step's draws were not reproducible (docs/dev/v1-sampling-scan.md §1). Also the guard
    of the scan's tiling across Triton versions."""
    from holon_std.sampling import kernel
    from holon_std.sampling import sampler as module
    plugin, _ = std
    n = module._chunk(vocab, decode=True)
    logits = torch.randn(n + 1, vocab, device="cuda", generator=torch.Generator("cuda").manual_seed(5)) * 3
    q = logits.softmax(-1)
    for rows in (2, 4, n):
        together = kernel.cumsum(q[:rows])
        for i in (0, rows - 1):
            alone = kernel.cumsum(q[i:i + 1])
            assert torch.equal(alone, kernel.cumsum(q[i:i + 1])) and torch.equal(alone, together[i:i + 1]), (rows, i)
    assert (kernel.cumsum(q).double() - q.double().cumsum(-1)).abs().max() < 1e-6
    for _ in range(20):                                   # the fused draw is the reference rule on the same scan
        u = torch.rand(n + 1, device="cuda", generator=torch.Generator("cuda").manual_seed(_))
        assert torch.equal(kernel.draw(q, u), module.draw(q, u, kernel.cumsum))
    edge = torch.zeros(3, vocab, device="cuda")              # no mass; a NaN; one massed token drawn at u = 1
    edge[1, vocab // 3], edge[1, vocab // 2], edge[2, vocab // 4] = float("nan"), 1.0, 1.0
    u = torch.tensor([0.5, 0.5, 1.0], device="cuda")
    assert kernel.draw(edge, u).tolist() == module.draw(edge, u, kernel.cumsum).tolist() == [vocab - 1, vocab // 2,
                                                                                            vocab // 4]
    s = plugin.sampler(n + 1, torch.device("cuda"))
    for slot in range(n + 1):
        s.admit(slot, SamplingParams(temperature=1.0, seed=7))

    def sample(rows: list[int], position: int) -> list[int]:
        ctx = _ctx(rows, [position] * len(rows))
        ctx.batch.dev = _Dev(*(t.cuda() for t in dataclasses.astuple(ctx.batch.dev)))
        return s.sample(logits[rows], ctx).tokens.tolist()
    # row 0 alone and in a full chunk; row n alone and as the step's last, one-row chunk; before the fix ≈ 3 % of
    # the lone rows' draws differed (one ulp of the CDF)
    for p in range(1, 301):
        step = sample(list(range(n + 1)), p)
        assert sample([0], p) == step[:1] and sample([n], p) == step[n:], p


@pytest.mark.parametrize("device, vocab", [pytest.param("cuda", 248_320, marks=[pytest.mark.l0, GPU]),
                                           pytest.param("cuda", 202_048, marks=[pytest.mark.l0, GPU]),
                                           ("cpu", 202_048)])
def test_a_sampled_row_is_the_same_alone_and_in_a_chunk(std, device, vocab):
    """A row's law and draw are the same bits alone and in any step around it. A filtered row's law (top-k, top-p,
    min-p: renormalized after the drop) takes the row scan's total, where torch's `sum` rounded by the call's row
    count (an ulp apart between a 4-, 8- and 16-row call at 202,048 columns). A plain row (rows 4 and 10: T 1, no
    filter) keeps vocabulary order beside filtered rows, as alone; the step's sorted order drew another token from
    the same uniform. A greedy row (row 5) is its argmax beside any of them."""
    from holon_std.sampling import sampler as module
    plugin, _ = std
    n = 2 * module._chunk(vocab) + 3
    logits = torch.randn(n, vocab, device=device, generator=torch.Generator(device).manual_seed(8)) * 3
    params = [SamplingParams(temperature=1.0, top_p=0.95, top_k=64), SamplingParams(temperature=0.7, top_p=0.9),
              SamplingParams(temperature=1.3, min_p=0.05), SamplingParams(temperature=1.0, top_k=1_000),
              SamplingParams(temperature=1.0), SamplingParams(temperature=0.0)]
    s = plugin.sampler(len(params), torch.device(device))
    for slot, p in enumerate(params):
        s.admit(slot, dataclasses.replace(p, seed=slot))

    def step(rows: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = _ctx([r % len(params) for r in rows], [9] * len(rows), logits=2)       # (a verify's chunks)
        ctx.batch.dev = _Dev(*(t.to(device) for t in dataclasses.astuple(ctx.batch.dev)))
        return s.distribution(logits[rows], ctx), s.sample(logits[rows], ctx).tokens
    law, tokens = step(list(range(n)))
    for rows in ([0], [4], [5], [n - 1], list(range(6)), list(range(n - 8, n))):
        alone = step(rows)
        assert torch.equal(alone[0], law[rows]) and torch.equal(alone[1], tokens[rows]), rows


@GPU
def test_a_verify_tails_sampler_peaks_at_a_few_rows(std):
    """A verify of 4 sequences at width 8 over a 202K vocabulary, every row filtered: the law (the verifier's p) and,
    beside it, the plain draw's own softmax take two logits-sized buffers, plus a 4-row chunk's sort and its
    temporaries. Chunks of 16 rows, and a vocabulary-wide one-hot kept for the greedy rows, held ≈ 0.2 GB in each
    graphed verify tail's pool: 0.2 GiB of a 24 GB card's KV with a drafter (docs/dev/v1-muse-glimmer.md)."""
    plugin, _ = std
    n, vocab = 32, 202_048
    s = plugin.sampler(4, torch.device("cuda"))
    for slot in range(4):
        s.admit(slot, SamplingParams(temperature=1.0, top_p=0.95, top_k=64, seed=slot))
    ctx = _ctx([i // 8 for i in range(n)], np.arange(n) + 1, logits=8)
    ctx.batch.dev = _Dev(*(t.cuda() for t in dataclasses.astuple(ctx.batch.dev)))
    logits = torch.randn(n, vocab, device="cuda")

    def verify_like() -> None:
        p = s.distribution(logits, ctx)
        s.sample(logits, ctx)
        del p
    verify_like()                                    # (warm: the allocator's blocks, the kernels)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    verify_like()
    torch.cuda.synchronize()
    past = torch.cuda.max_memory_allocated() - base
    # p, `sample`'s own softmax and a chunk's sort: < 129 MB (16-row chunks: ≈ 0.25 GB)
    assert past < 5 * n * vocab * 4, past


@pytest.mark.l0
@GPU
def test_a_token_without_mass_is_never_drawn():
    """The scan's fp32 sums can step up by an ulp at a zero (a tree scan adds lanes in other orders, a tile's prefix
    is a sum of tile sums), where `searchsorted` drew that token: the draw takes the first index with mass instead.
    Each such step is aimed at with a uniform that puts the target just below it."""
    from holon_std.sampling import kernel, sampler
    v = 248_320
    g = torch.Generator("cuda").manual_seed(6)
    q = torch.rand(1, v, device="cuda", generator=g) * (torch.rand(1, v, device="cuda", generator=g) < 0.1)
    q /= q.sum()
    c = kernel.cumsum(q)[0]
    before = torch.cat([c.new_zeros(1), c.cummax(0).values[:-1]])
    steps = torch.nonzero((q[0] == 0) & (c > before))[:, 0][:32]
    assert len(steps), "no step at a zero: the test would be vacuous"
    total = c[-1]
    u = (before[steps] / total).float()
    for _ in range(4):                                     # nudge each u until u · total lands on the step's floor
        low = u * total < before[steps]
        u = torch.where(low, torch.nextafter(u, torch.ones_like(u)), u)
        high = u * total >= c[steps]
        u = torch.where(high, torch.nextafter(u, torch.zeros_like(u)), u)
    aimed = (u * total >= before[steps]) & (u * total < c[steps])
    assert aimed.any()
    rows = q.expand(len(steps), v).contiguous()
    drawn = kernel.draw(rows, u)
    assert torch.equal(drawn, sampler.draw(rows, u, kernel.cumsum)) and (q[0, drawn] > 0).all()
    old = torch.searchsorted(c[None].expand(len(steps), v).contiguous(), (u * total)[:, None], right=True)[:, 0]
    assert (q[0, old[aimed]] == 0).any()                   # the old rule's draw (what this test catches)
