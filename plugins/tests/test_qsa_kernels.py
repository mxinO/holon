"""L0 for `kernels.qsa_triton` (docs/dev/v1-flash-next.md acceptance 3) against std.mixers.qsa's oracles, on
Qwen3.8-Flash-Next's shapes (indexer 4 × 128, rotary 64 at θ 1e7; attention 24 q / 2 kv heads of 256; ratio 4,
budget 2,048) and Qwen4-35B-A3B's (the same indexer; 16 q / 2 kv heads, from the q8_0 cache), through the build
context.

- `qsa_index@1` (one launch): prefill in two chunks per sequence, the second starting inside a block (its pooled keys
  read raw keys of the first chunk and of its own), and padding tokens; k in bf16 and in f32 (pooled from k as raw
  stores it); `qsa_index@3` with `raw_table` the table (bitwise `@1`'s) and with a table of its own (streamed QSA's raw
  keys, docs/dev/v1-long-context.md D2), and with a mirror (docs/dev/v1-arena-tables.md D4): every pooled key also on
  its row's mirror page, bitwise, where the mirror table names one. `raw` bitwise; `pooled` within
  `l0.check(f32, Dk)`; slots no token writes stay untouched. The kernels read `raw` and `pooled` as the unit lays them
  out: views of one segment per unit (raw keys, then pooled; units strided), as `std.mixers.qsa@1`'s `_idx_layer`.
- `qsa_select@2`, exactly equal to the oracle where its float32 scores have no near-ties: pooled keys drawn from six
  vectors, one of them zero, so every boundary is a large tie that D2's lower-block rule decides, a tie at ReLU's 0.0
  among them (asserted). Rows of at most budget / ratio blocks read no table entry (docs/dev/v1-arena-tables.md D5):
  the same blocks with their slots' table rows −1 or far past the pool. Rows: 32K-token queries (8,192 blocks, and
  8,195 and 8,448: past one top-k program's 8,192, split in two; the table's 33,792 tokens), queries just above, at
  and below the budget, open blocks, padding. With continuous keys, a valid top-k of the oracle's scores within
  float32 rounding. Shape invariance (B-1): a query's scores and selection are the same bits alone and in a 128-row
  call; sub-batching and a table narrowed to the rows (a view, as QSA hands an eager step) change no bit.
- D8 (docs/dev/v1-long-context.md, acceptance 1(c)): `qsa_select@1`'s scores and selections bit-equal to the kernel
  as of a748c69c (`fixtures/qsa_select_a748c69c.py`, frozen) on every case above and in a 65,536-block table: rows of
  8,193–16,384 and 65,000 blocks at T = 1, 3, 12, 19 and 4,096, the score programs' tiles of 4 mixing sequences,
  padding rows, lengths and the call's end (T = 19); ties at the k-th score spanning the split programs' boundaries
  (a positive tie; with head weights, ReLU-zero ties); a table narrowed within the budget, which skips the scores. A
  table one column too narrow (rev 8): counted on device, raised by the provider's check, nothing written or read past a
  row, the table or the workspace (guard columns), the rows past it chosen as if at the table's last position.
- `qsa_attend@1` for prefill, decode and verify rows (sparse past 2,051 tokens, dense below, padding) in bf16 and fp16,
  and from the q8_0 and fp8 caches (fp8 from sm_89), within the attention budget of test_attention_kernels against the
  oracle reading the same stored cache, with and without the output gate (a strided view, as gqa's gated q layout
  gives it; NaN in padding rows' gates still gives 0); batches whose shapes split the selected tokens 32, 8, 4 ways
  and not at all. A plant must fail: the open block reading one token more.

Skips without a GPU.
"""
import numpy as np
import pytest
import torch
from holon.core.build import BuildContext
from holon.core.plugins import PluginSet, discover
from holon_judge import l0
from holon_plugins.kernels.qsa_triton import kernel as qsa_kernel
from holon_std.mixers.gqa import reference as gqa
from holon_std.mixers.qsa import kernels as qsa_kernels
from holon_std.mixers.qsa import reference as ref

from .fixtures import qsa_select_a748c69c as frozen
from .test_attention_kv_quant import empty_cache, fp8_device, usage

pytestmark = [pytest.mark.l0, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

PAGE, SLOTS, RATIO, BUDGET = 16, 8, 4, 2048          # Qwen3.8-Flash-Next's indexer: 4-token blocks, 2,048 tokens
HI, DK, ROT, THETA = 4, 128, 64, 1e7
HQ, HKV, D = 24, 2, 256
WIDTH = qsa_kernels.width(BUDGET, RATIO)


def _kernel(op: str, **facts):
    ctx = BuildContext(PluginSet(discover()), torch.device("cuda"),
                       options={"kernels": {op.split("@")[0]: "kernels.qsa_triton"}})
    return ctx.select_kernel(op, site="test", **facts).impl(ctx, **facts)


def _table(max_len: int, seed: int) -> torch.Tensor:
    """[SLOTS, pages] distinct unit ids, shuffled, with a few units no slot uses."""
    pages = -(-max_len // PAGE)
    units = np.random.default_rng(seed).permutation(SLOTS * pages + 5)[: SLOTS * pages]
    return torch.from_numpy(units.astype(np.int32)).view(SLOTS, pages)


def _segments(units: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`raw` [units, PAGE, DK] bf16 and `pooled` [units, PAGE / RATIO, DK] f32 on the GPU, as the unit views its pool:
    one byte segment per unit, raw keys then pooled keys, so units are strided in both (`QSA._idx_layer`)."""
    raw_bytes = PAGE * DK * 2
    seg = torch.empty(units, raw_bytes + PAGE // RATIO * DK * 4, dtype=torch.uint8, device="cuda")
    return (seg[:, :raw_bytes].view(torch.bfloat16).view(-1, PAGE, DK),
            seg[:, raw_bytes:].view(torch.float32).view(-1, PAGE // RATIO, DK))


def _addresses(rows: list[tuple[int, int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """rows: (slot, first position, tokens); slot −1 gives that many padding tokens."""
    seq = [s for s, _, n in rows for _ in range(n)]
    pos = [p + i if s >= 0 else 0 for s, p, n in rows for i in range(n)]
    return torch.tensor(seq, dtype=torch.int32), torch.tensor(pos, dtype=torch.int64)


@pytest.mark.parametrize("tables", ["@1", "@2", "@2 own", "@3"])   # @2: raw_table = table (bitwise @1's), or its own;
@pytest.mark.parametrize("k_dtype", [torch.bfloat16, torch.float32])   # @3: its own and a mirror; f32 k: pooled as
def test_index(k_dtype, tables):                                       # stored (bf16)
    lengths, cut = {3: 37, 0: 130, 6: 5}, {3: 13, 0: 66, 6: 2}        # second chunks start inside a block
    table = _table(max(lengths.values()), 0)
    raw_table = table if tables in ("@1", "@2") else _table(max(lengths.values()), 1)
    units = int(max(table.max(), raw_table.max())) + 1
    g = torch.Generator().manual_seed(0)
    keys = {s: torch.randn(n, DK, generator=g).to(k_dtype) for s, n in lengths.items()}
    weight = torch.randn(DK, generator=g) * 0.1
    cos_sin = ref.cos_sin(max(lengths.values()), ROT, THETA)
    raw = torch.full((units, PAGE, DK), 7.0, dtype=torch.bfloat16)
    pooled = torch.full((units, PAGE // RATIO, DK), float("nan"))
    ours, first = _segments(units), _segments(units)
    for views in (ours, first):
        for view, init in zip(views, (raw, pooled), strict=True):
            view.copy_(init)
    facts = dict(head_dim=DK, ratio=RATIO, page=PAGE, rotary_dim=ROT, max_positions=len(cos_sin), eps=1e-6,
                 dtype="bfloat16")
    kernel, plain = _kernel(qsa_kernels.INDEX3, **facts), _kernel(qsa_kernels.INDEX, **facts)
    extra, mirrored = () if tables == "@1" else (raw_table.cuda(),), ()
    if tables == "@3":         # slots 0 and 3 mirrored on pages of their own (some columns −1), slot 6 past the
        mirror_table = torch.full_like(table, -1)                   # mirror table's rows, its pages too
        mirror_table[[0, 3, 6]] = _table(max(lengths.values()), 2)[:3]
        mirror_table[3, 1] = -1
        mirror = _segments(int(mirror_table.max()) + 1)[1]
        mirror.fill_(float("nan"))
        extra, mirrored = (*extra, mirror, mirror_table[:6].cuda()), (torch.full(mirror.shape, float("nan")),
                                                                      mirror_table[:6])
        mirror_table[6:] = -1                              # (rows past the mirror table's: slot 6 writes none)
    for chunk in (lambda s: (0, cut[s]), lambda s: (cut[s], lengths[s])):
        rows = [(-1, 0, 2)] + [(s, *(lambda a, b: (a, b - a))(*chunk(s))) for s in lengths] + [(-1, 0, 1)]
        seq, pos = _addresses(rows)
        k = torch.cat([torch.zeros(n, DK, dtype=k_dtype) if s < 0 else keys[s][p:p + n] for s, p, n in rows])
        ref.qsa_index(k, raw, pooled, table, seq, pos, weight, cos_sin, RATIO, 1e-6, raw_table, *mirrored)
        args = (table.cuda(), seq.cuda(), pos.cuda(), weight.cuda(), cos_sin.cuda())
        kernel(k.cuda(), *ours, *args, *extra)
        plain(k.cuda(), *first, *args)
    assert torch.equal(ours[0].cpu(), raw)
    if tables == "@2":
        bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}                # (NaN: never written)
        assert all(torch.equal(a.view(bits[a.dtype]), b.view(bits[b.dtype])) for a, b in zip(ours, first, strict=True))
    assert (~pooled.isnan()).sum() == sum(n // RATIO for n in lengths.values()) * DK
    report = l0.check(ours[1], pooled, torch.float32, DK)                 # NaN (never written) must match in place
    assert report.passed, report
    if tables == "@3":                    # each mirror page bitwise its unit's pooled keys; unmapped pages untouched
        on = mirror_table >= 0
        mine = ours[1].cpu()[table[on].long()].view(torch.int32)
        assert torch.equal(mirror.cpu()[mirror_table[on].long()].view(torch.int32), mine)
        assert torch.equal(mirrored[0][mirror_table[on].long()].view(torch.int32),
                           pooled[table[on].long()].view(torch.int32))               # (the oracle's own)
        assert int(on.sum()) < len(mirror) and mirror.cpu()[~torch.isin(torch.arange(len(mirror)),
                                                                        mirror_table[on])].isnan().all()


SELECT_ROWS = [(2, 32 * 1024 - 1, 3), (3, 32 * 1024 + 12, 1), (5, 2048, 1), (1, 2047, 2), (4, 2043, 1), (7, 100, 2),
               (-1, 0, 2), (6, 0, 1), (0, 2052, 4), (5, 33791, 1), (1, 2400, 1)]
SELECT_LEN = 33792        # the table's tokens (8,448 blocks): an engine's at --max-model-len 33792 (Qwen4's, FN's)
# 8,192 blocks in one top-k program, 8,195 and 8,448 split in two (today's kernel: re-read per round, or a tail tile);
# at 600 blocks the k-th score is ReLU's 0.0, tied many times


def _pooled(table: torch.Tensor, palette: int | None, seed: int) -> torch.Tensor:
    """Pooled keys for every unit; with a palette, from that many distinct vectors, the first a zero vector (score
    0.0) drawn for 85% of the blocks."""
    g = torch.Generator().manual_seed(seed)
    shape = (int(table.max()) + 1, PAGE // RATIO, DK)
    if palette is None:
        return torch.randn(shape, generator=g)
    vectors = torch.cat((torch.zeros(1, DK), torch.randn(palette - 1, DK, generator=g)))
    weights = torch.tensor([0.85] + [0.15 / (palette - 1)] * (palette - 1))
    return vectors[torch.multinomial(weights, shape[0] * shape[1], replacement=True, generator=g).view(shape[:2])]


def _oracle_scores(q, pooled, table, seq: int, n: int) -> torch.Tensor:
    """The oracle's scores of a query's n blocks, in float64."""
    first = torch.arange(n) * RATIO
    keys = pooled[table[seq, first // PAGE].long(), (first % PAGE) // RATIO].double()
    return (keys @ q.double().T).relu().sum(-1) / DK ** 0.5


def _select(palette: int | None, seed: int = 0):
    table = _table(SELECT_LEN, seed)
    pooled = _pooled(table, palette, seed)
    seq, pos = _addresses(SELECT_ROWS)
    q = torch.randn(len(seq), HI, DK, generator=torch.Generator().manual_seed(seed + 1)).bfloat16()
    kernel = _kernel(qsa_kernels.SELECT, heads=HI, head_dim=DK, ratio=RATIO, budget=BUDGET, page=PAGE)
    args = [x.cuda() for x in (q, pooled, table, seq, pos)]
    args[1] = _segments(len(pooled))[1]
    args[1].copy_(pooled)
    return kernel(*args).cpu(), ref.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET), (q, pooled, table), args


def test_select_ties():
    ours, oracle, (q, pooled, table), args = _select(palette=6)
    assert torch.equal(ours, oracle)
    small = qsa_kernel.qsa_select(*args, RATIO, BUDGET, sub_batch=3)
    assert torch.equal(small.cpu(), ours)
    short = args[4] < BUDGET                              # a table narrowed within the budget: nothing scored
    shorts = [args[0][short], args[1], args[2][:, :BUDGET // PAGE], args[3][short], args[4][short]]
    assert torch.equal(qsa_kernel.qsa_select(*shorts, RATIO, BUDGET, 512).cpu(), ours[short.cpu()])
    for tail in (False, True):                                                     # a748c69c's, qsa.topk_tail off, on
        assert torch.equal(frozen.qsa_select(*args, RATIO, BUDGET, 512, tail=tail).cpu(), ours)
    poisoned = table.clone()                             # @2: rows of at most 512 blocks read no table entry and no
    poisoned[[6, 7]], poisoned[4] = -1, 1 << 30          # key (slots 4, 6, 7 hold only such rows)
    assert torch.equal(ref.qsa_select(q, pooled, poisoned, *_addresses(SELECT_ROWS), RATIO, BUDGET), oracle)
    assert torch.equal(qsa_kernel.qsa_select(*args[:2], poisoned.cuda(), *args[3:], RATIO, BUDGET, 512).cpu(), ours)
    seq, pos = _addresses(SELECT_ROWS)                   # a boundary tie at 0.0 occurs, many keys deep
    k, t = BUDGET // RATIO, len(seq) - 1
    scores = _oracle_scores(q[t], pooled, table, int(seq[t]), (int(pos[t]) + 1) // RATIO).sort(descending=True).values
    assert scores[k - 1] == 0.0 == scores[k] and (scores[:k] > 0).sum() < k - 10


def test_select_shape_invariant():
    """A query's scores (and selection) are the same bits alone and in a 128-row call of mixed sequences."""
    g = torch.Generator().manual_seed(7)
    table = _table(32 * 1024 + 8, 7).cuda()
    pooled = _pooled(table, None, 7).cuda()
    seq = torch.randint(SLOTS, (128,), generator=g).int().cuda()
    pos = torch.randint(100, 32 * 1024, (128,), generator=g).cuda()
    q = torch.randn(128, HI, DK, generator=g).bfloat16().cuda()
    width = table.shape[1] * PAGE // RATIO
    together = torch.full((128, width), float("nan"), device="cuda")
    qsa_kernel.scores(q, pooled, table, seq, pos, RATIO, together)
    _assert_frozen_scores(q, pooled, table, seq, pos, together)
    blocks = qsa_kernel.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET, 512)
    assert torch.equal(blocks, frozen.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET, 512))
    for t in range(0, 128, 9):
        alone = torch.full((1, width), float("nan"), device="cuda")
        qsa_kernel.scores(q[t:t + 1], pooled, table, seq[t:t + 1], pos[t:t + 1], RATIO, alone)
        n = (int(pos[t]) + 1) // RATIO
        assert torch.equal(alone[0, :n], together[t, :n])
        assert torch.equal(qsa_kernel.qsa_select(q[t:t + 1], pooled, table, seq[t:t + 1], pos[t:t + 1], RATIO,
                                                 BUDGET, 512)[0], blocks[t])


def test_select_continuous():
    ours, oracle, (q, pooled, table), args = _select(palette=None, seed=1)
    assert torch.equal(frozen.qsa_select(*args, RATIO, BUDGET, 512).cpu(), ours)
    seq, pos = _addresses(SELECT_ROWS)
    top = BUDGET // RATIO
    for t in range(len(seq)):
        n = (int(pos[t]) + 1) // RATIO if seq[t] >= 0 else 0
        k = min(n, top)
        chosen = ours[t, :k].long()
        assert torch.equal(ours[t, k:k + 1], oracle[t, k:k + 1]) and (ours[t, k + 1:] == -1).all()
        assert (chosen.diff() > 0).all() and (chosen < n).all()
        if n > top:                                      # the oracle's scores of every block, in float64
            scores = _oracle_scores(q[t], pooled, table, int(seq[t]), n)
            mask = torch.zeros(n, dtype=torch.bool)
            mask[chosen] = True
            assert scores[mask].min() >= scores[~mask].max() - 1e-5 * scores.abs().max()
            assert len(set(chosen.tolist()) ^ set(oracle[t, :k].tolist())) <= 4    # near-ties only


def _assert_frozen_scores(q, pooled, table, seq, pos, ours: torch.Tensor) -> None:
    """`ours` (NaN where unwritten) holds a748c69c's score bits."""
    theirs = torch.full_like(ours, float("nan"))
    frozen.scores(q, pooled, table, seq, pos, RATIO, theirs)
    assert torch.equal(ours.view(torch.int32), theirs.view(torch.int32))


D8_BLOCKS = 65536         # a 65,536-block table: 262,144 tokens
# per T, (slot, first position, tokens): rows of 8,193–16,384 and 65,000 blocks (the top-k split in 2–8 parts); past
# 16 queries the score programs take 4: of one sequence, with padding ([4, 4, 4, −1], [2, 2, 2, −1]) or past the
# call's end ([1, 1, 1, ·], T = 19), or mixing sequences and lengths ([7, 7, 3, 3], [5, 6, 6, 0])
D8_ROWS = {1: [(0, 65000 * RATIO + 1, 1)],
           3: [(1, 8193 * RATIO - 1, 2), (-1, 0, 1)],
           12: [(3, 12000 * RATIO - 2, 4), (4, 16384 * RATIO - 3, 3), (-1, 0, 1), (5, 2100, 1), (6, 2044, 3)],
           19: [(2, 8200 * RATIO, 15), (-1, 0, 1), (1, 9000 * RATIO, 3)],
           4096: [(7, 9000 * RATIO, 4086), (3, 12000 * RATIO - 2, 2), (4, 16384 * RATIO - 3, 3), (-1, 0, 1),
                  (5, 2100, 1), (6, 2044, 2), (0, D8_BLOCKS * RATIO - 1, 1)]}


@pytest.fixture(scope="module")
def d8_table():
    """A 65,536-block table of SLOTS rows and continuous pooled keys (256 MiB), on the GPU."""
    table = _table(D8_BLOCKS * RATIO, 8).cuda()
    pooled = torch.randn(int(table.max()) + 1, PAGE // RATIO, DK, generator=torch.Generator("cuda").manual_seed(8),
                         device="cuda")
    yield table, pooled
    del table, pooled
    torch.cuda.empty_cache()


@pytest.mark.parametrize("t", sorted(D8_ROWS))
def test_select_bits_d8(d8_table, t):
    """D8: scores (every block of every row) and selections bit-equal to a748c69c's, with the full table (a graph's)
    and narrowed to the step's rows, through the provider."""
    table, pooled = d8_table
    seq, pos = (x.cuda() for x in _addresses(D8_ROWS[t]))
    assert len(seq) == t
    q = torch.randn(t, HI, DK, generator=torch.Generator("cuda").manual_seed(t), device="cuda").bfloat16()
    ours = torch.full((t, D8_BLOCKS), float("nan"), device="cuda")
    qsa_kernel.scores(q.float() if t > qsa_kernel.FEW_QUERIES else q, pooled, table, seq, pos, RATIO, ours)
    _assert_frozen_scores(q, pooled, table, seq, pos, ours)
    del ours
    theirs = frozen.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET, 512)
    kernel = _kernel(qsa_kernels.SELECT, heads=HI, head_dim=DK, ratio=RATIO, budget=BUDGET, page=PAGE)
    assert torch.equal(kernel(q, pooled, table, seq, pos), theirs)
    narrow = table[:, :-(-(int(pos.max()) + 1) // PAGE)]          # the width QSA hands an eager step (a view)
    assert torch.equal(kernel(q, pooled, narrow, seq, pos), theirs)


@pytest.mark.parametrize("t", [3, 19])
def test_select_past_table(d8_table, t):
    """D8 rev 8: a table one column too narrow for a sequence's last rows (39,999 blocks, 3 past the table's; T = 3: the
    call's last row, one query a program; T = 19: two past and two within in one shared score program, then a shorter
    sequence's) is counted in the provider's `error` on device, and nothing leaves a row, the table or the
    workspace: the scores (relu and head weights) into a workspace with guard columns that stay NaN, every row's bits
    a748c69c's at its position clamped to the table's last (past rows: no open block), the selections the same."""
    table, pooled = d8_table
    narrow = table[:, :10000 - 1]                        # the long rows need column 9,999
    limit = narrow.shape[1] * PAGE
    rows = ([(1, 9000 * RATIO, 2), (2, limit + 14, 1)] if t == 3 else                      # an open block, 3 past
            [(2, limit - 2, 2), (2, limit + 12, 2), (1, 9000 * RATIO, 15)])
    seq, pos = (x.cuda() for x in _addresses(rows))
    clamped = pos.clamp(max=limit - 1)
    q = torch.randn(t, HI, DK, generator=torch.Generator("cuda").manual_seed(t), device="cuda").bfloat16()
    for w in (None, -torch.rand(t, HI, generator=torch.Generator("cuda").manual_seed(t), device="cuda")):
        guarded = torch.full((t, limit // RATIO + 64), float("nan"), device="cuda")
        qsa_kernel.scores(q.float() if w is None and t > qsa_kernel.FEW_QUERIES else q, pooled, narrow, seq, pos,
                          RATIO, guarded[:, :limit // RATIO], w)
        assert guarded[:, limit // RATIO:].isnan().all()
        theirs = torch.full_like(guarded, float("nan"))
        frozen.scores(q, pooled, table, seq, clamped, RATIO, theirs[:, :limit // RATIO], w)
        assert torch.equal(guarded.view(torch.int32), theirs.view(torch.int32))
        error = torch.zeros(1, dtype=torch.int32, device="cuda")
        ours = qsa_kernel.qsa_select(q, pooled, narrow, seq, pos, RATIO, BUDGET, 512, w, error)
        assert int(error) == int((pos >= limit).sum()) == (1 if t == 3 else 2)
        assert torch.equal(ours, frozen.qsa_select(q, pooled, table, seq, clamped, RATIO, BUDGET, 512, w))
    kernel = _kernel(qsa_kernels.SELECT, heads=HI, head_dim=DK, ratio=RATIO, budget=BUDGET, page=PAGE)
    kernel.error.zero_()
    kernel(q, pooled, narrow, seq, pos)
    assert int(kernel.error) == int((pos >= limit).sum())
    kernel.error.zero_()
    fits = table[:, :10000]                              # the width that holds them: no error, a748c69c's bits
    assert torch.equal(kernel(q, pooled, fits, seq, pos), frozen.qsa_select(q, pooled, table, seq, pos, RATIO,
                                                                             BUDGET, 512))
    assert int(kernel.error) == 0


def test_select_warm(d8_table):
    """A provider's first call (the start's) compiles every `_topk` and `_score` variant a narrower cut of its table
    takes (`_score`'s exactly those its bind compiled from its facts): later steps at longer reaches (more segments,
    other workspace strides) and any row count (a long step's sub-batch remainders; a short step's, its scores at the
    queries' own dtype) add no compiled kernel."""
    table, pooled = d8_table
    kernels = (qsa_kernel._topk, qsa_kernel._score)
    for f in kernels:                    # earlier tests' variants out of memory: each counted here is this test's own
        for c in f.device_caches.values():          # (kernel cache, key cache, target, backend, binder)
            c[0].clear()
    kernel = _kernel(qsa_kernels.SELECT, heads=HI, head_dim=DK, ratio=RATIO, budget=BUDGET, page=PAGE)
    compiled = lambda: [sum(map(len, (c[0] for c in f.device_caches.values()))) for f in kernels]   # noqa: E731
    kernel.compiles.join()
    assert compiled() == [0, 5]                                         # `_score`'s five, from the bind's facts

    def step(end: int, t: int) -> None:
        seq, pos = (x.cuda() for x in _addresses([(1, end - t, t)]))
        q = torch.randn(t, HI, DK, generator=torch.Generator("cuda").manual_seed(t), device="cuda").bfloat16()
        kernel(q, pooled, table[:, :-(-end // PAGE)], seq, pos)
    step(4096, 4096)                                                    # a profile step's reach
    warmed = compiled()
    assert warmed[1] == 5                                               # (none the bind missed)
    for end, t in ((40000, 513), (140004, 257), (262143, 129), (262143, 130), (262143, 150), (199996, 144)):
        step(end, t)                     # 2 to 8 segments, strides %16 or not, sub-batch remainders 1, 21, 1, 2, 22
    assert compiled() == warmed
    step(262143, 3)                                                     # short steps: bfloat16 scores
    step(262143, 1)
    seq, pos = (x.cuda() for x in _addresses([(1, 4000, 100)]))         # a width not a multiple of 16 (a drafter's)
    kernel(torch.randn(100, HI, DK, device="cuda").bfloat16(), pooled, table[:, :-1].contiguous(), seq, pos)
    assert compiled() == warmed


@pytest.mark.parametrize("weighted", [False, True], ids=["relu", "weights"])
def test_select_bits_d8_ties(weighted):
    """D8: the k-th score tied across the top-k's split parts (every 8,192 blocks): keys v · c_b, v and q positive.
    Unsigned: c = 2 every 160th block, 1 every 100th, else 0, so a 65,000-block row takes ≈ 106 of the v blocks, from
    two parts; with head weights −1 (every score ≤ 0): c = 1 but 0 every 80th block and −1 every 80th from the 40th
    (all dots clipped by ReLU, as the zero keys'), so the ReLU-zero ties fill the 512 from three parts."""
    lengths = (8193, 16384, 65000)                       # blocks; one slot each
    g = torch.Generator("cuda").manual_seed(9)
    table = _table(D8_BLOCKS * RATIO, 9)[: len(lengths)].cuda()
    b = torch.arange(D8_BLOCKS, device="cuda")
    if weighted:
        c = torch.where(b % 80 == 7, 0.0, torch.where(b % 80 == 47, -1.0, 1.0))
    else:
        c = torch.where(b % 160 == 3, 2.0, torch.where(b % 100 == 7, 1.0, 0.0))
    pooled = torch.zeros(int(table.max()) + 1, PAGE // RATIO, DK, device="cuda")
    v = torch.rand(DK, generator=g, device="cuda") + 0.1
    for slot in range(len(lengths)):
        pooled[table[slot, b * RATIO // PAGE].long(), b % (PAGE // RATIO)] = c[:, None] * v
    seq, pos = (x.cuda() for x in _addresses([(s, n * RATIO - 1, 1) for s, n in enumerate(lengths)]))
    q = (torch.rand(len(seq), HI, DK, generator=g, device="cuda") + 0.1).bfloat16()
    w = -torch.ones(len(seq), HI, device="cuda") if weighted else None
    theirs = frozen.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET, 512, w)
    assert torch.equal(qsa_kernel.qsa_select(q, pooled, table, seq, pos, RATIO, BUDGET, 512, w), theirs)
    tie = c <= 0 if weighted else c == 1                  # the blocks scoring the k-th score
    chosen = theirs[-1, :BUDGET // RATIO].long()          # the 65,000-block row's
    tied, parts, tile = chosen[tie[chosen]], 3 if weighted else 2, qsa_kernel.TOPK_TILE
    assert len(tied) < int(tie[:lengths[-1]].sum()) and tied.min() < tile
    assert (parts - 1) * tile <= tied.max() < parts * tile


# batches by the splits of the selected tokens their shape gives (32 for decode, ... 1 for prefill)
ATTEND_BATCHES = {32: [(1, 5000, 1), (-1, 0, 1), (6, 9, 1)],
                  8: [(5, 4093, 3), (0, 2051, 1), (2, 2047, 6), (-1, 0, 1)],
                  4: [(3, 0, 37), (1, 5000, 1), (5, 4093, 3), (-1, 0, 1), (0, 2051, 1), (2, 2047, 6), (6, 9, 1)],
                  1: [(3, 0, 130), (1, 4800, 3)]}


@pytest.mark.parametrize("layout,dtype,hq", [("kv.hnd", torch.bfloat16, HQ), ("kv.hnd", torch.float16, HQ),
                                             ("kv.hnd.q8_0", torch.bfloat16, HQ), ("kv.hnd.fp8", torch.bfloat16, HQ),
                                             ("kv.hnd.q8_0", torch.bfloat16, 16)])        # Qwen4-35B-A3B's
def test_attend(layout, dtype, hq):
    if layout == "kv.hnd.fp8" and not fp8_device():
        pytest.skip("fp8 KV kernels are selected from sm_89 on")
    table = _table(5008, 2)
    units = int(table.max()) + 1
    g = torch.Generator().manual_seed(2)
    values = torch.randn(units, 2, HKV, PAGE, D, generator=g) * torch.tensor([0.5, 2.0])[None, None, :, None, None]
    kv = empty_cache(units, HKV, D, layout, dtype)
    if layout == "kv.hnd.q8_0":
        q8 = gqa.quantize_q8_0(values)
        kv[0].copy_(q8[0])
        kv[1].copy_(q8[1])
    else:
        kv.copy_(gqa.to_fp8(values) if layout == "kv.hnd.fp8" else values.to(dtype))
    stored = tuple(x.cpu() for x in kv) if isinstance(kv, tuple) else kv.cpu()
    kernel = _kernel(qsa_kernels.ATTEND, heads=hq, kv_heads=HKV, head_dim=D, ratio=RATIO, width=WIDTH, page=PAGE,
                     layout=layout, q_dtype=str(dtype).split(".")[1],
                     kv_dtype={"kv.hnd.q8_0": "q8_0", "kv.hnd.fp8": "float8_e4m3fn"}.get(layout, str(dtype)[6:]))
    for splits, rows in ATTEND_BATCHES.items():
        seq, pos = _addresses(rows)
        blocks = torch.full((len(seq), WIDTH), -1, dtype=torch.int32)
        for t in range(len(seq)):                        # dense below the budget, a random subset above it
            n = (int(pos[t]) + 1) // RATIO
            if seq[t] < 0:
                continue
            chosen = torch.arange(n) if n <= WIDTH - 1 else torch.randperm(n, generator=g)[: WIDTH - 1].sort().values
            blocks[t, :len(chosen)] = chosen.int()
            if (int(pos[t]) + 1) % RATIO:
                blocks[t, len(chosen)] = n
        qg = torch.randn(len(seq), hq, 2 * D, generator=g).to(dtype)        # gqa's gated layout: q, then gate
        qg[seq < 0, :, D:] = float("nan")                # stale padding: its output must still be 0
        q, gate = qg[..., :D].contiguous(), qg[..., D:]
        for gated in (False, True):
            ours = kernel(q.cuda(), kv, blocks.cuda(), table.cuda(), seq.cuda(), pos.cuda(),
                          qg.cuda()[..., D:] if gated else None).cpu()
            oracle = ref.qsa_attend(q, stored, blocks, table, seq, pos, gate if gated else None, RATIO)
            assert (ours[seq < 0] == 0).all()
            worst = usage(ours, oracle)
            print(f"\n{layout} {dtype} {hq} heads, {splits} splits{', gated' if gated else ''}: attention budget "
                  f"{worst:.3f}, max error {(ours.float() - oracle.float()).abs().max().item():.3g}")
            assert worst <= 1.0
        if splits == 32:                                 # a plant: the open block reading one token more (p + 1)
            mutated = ref.qsa_attend(q, stored, blocks, table, seq, pos + 1, gate, RATIO)
            assert usage(ours, mutated) > 1.0
