"""`kernels.qsa_triton`'s selection as of a748c69c, frozen: the bits `qsa_select@1` must keep
(docs/dev/v1-long-context.md D8, acceptance 1(c)); the L0 tests compare the provider against it. Not to be edited."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

TOPK_CHUNK = 8192
SCORE_BLOCKS, SCORE_CHUNK = 64, 8
WEIGHTED_BLOCKS = 64

@triton.jit
def _relu_dots(rowp, q, h0, ok, H: tl.constexpr, D: tl.constexpr, DC: tl.constexpr):
    """Σ relu(⟨k_b, q_h⟩) over heads h0 … h0 + 3 (< H) for the tile's blocks (rows at `rowp`): each key chunk loaded
    once for the four, DC dims at a time so the products sum within a thread."""
    c = tl.arange(0, DC)
    a0 = tl.zeros(ok.shape, tl.float32)
    a1 = tl.zeros(ok.shape, tl.float32)
    a2 = tl.zeros(ok.shape, tl.float32)
    a3 = tl.zeros(ok.shape, tl.float32)
    for d0 in tl.static_range(0, D, DC):
        k = tl.load(rowp[:, None] + d0 + c[None, :], mask=ok[:, None], other=0.0)
        a0 += tl.sum(k * tl.load(q + h0 * D + d0 + c).to(tl.float32)[None, :], 1)
        a1 += tl.sum(k * tl.load(q + (h0 + 1) * D + d0 + c, mask=h0 + 1 < H, other=0.0).to(tl.float32)[None, :], 1)
        a2 += tl.sum(k * tl.load(q + (h0 + 2) * D + d0 + c, mask=h0 + 2 < H, other=0.0).to(tl.float32)[None, :], 1)
        a3 += tl.sum(k * tl.load(q + (h0 + 3) * D + d0 + c, mask=h0 + 3 < H, other=0.0).to(tl.float32)[None, :], 1)
    return tl.maximum(a0, 0.0) + tl.maximum(a1, 0.0) + tl.maximum(a2, 0.0) + tl.maximum(a3, 0.0)


@triton.jit
def _score(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, stride_q, stride_table, stride_ws, pooled_unit,
           scale, H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, RATIO: tl.constexpr, BB: tl.constexpr,
           DC: tl.constexpr):
    """Scores of BB of a query's complete blocks: Σ_h relu(⟨q_h, k_b⟩) / √D, float32 products and sums."""
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    s = tl.load(seq_ptr + t)
    n = (tl.load(pos_ptr + t) + 1) // RATIO
    ok = (b < n) & (s >= 0)
    if tl.program_id(1) * BB < n:
        tok = b.to(tl.int64) * RATIO
        unit = tl.load(table_ptr + tl.maximum(s, 0).to(tl.int64) * stride_table + tok // PAGE, mask=ok,
                       other=0).to(tl.int64)
        rowp = pooled_ptr + unit * pooled_unit + ((tok % PAGE) // RATIO) * D
        score = tl.zeros((BB,), tl.float32)
        for h0 in tl.static_range(0, H, 4):
            score += _relu_dots(rowp, q_ptr + t * stride_q, h0, ok, H, D, DC)
        tl.store(ws_ptr + t * stride_ws + b, score * scale, mask=ok)


@triton.jit
def _score_weighted(q_ptr, w_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, stride_q, stride_w, stride_table,
                    stride_ws, pooled_unit, scale, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr,
                    PAGE: tl.constexpr, RATIO: tl.constexpr, BB: tl.constexpr):
    """Scores of BB of a query's complete blocks with signed head weights (GLM's DSA): Σ_h w_h · relu(⟨q_h, k_b⟩) / √D.
    The products on tensor cores, the query's heads as the rows (q bfloat16): each float32 key is split into three
    bfloat16 parts (hi + mid + lo carry its 24 bits), so every product is exact and summed in float32; the same
    program for every shape (shape invariance)."""
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    s = tl.load(seq_ptr + t)
    n = (tl.load(pos_ptr + t) + 1) // RATIO
    ok = (b < n) & (s >= 0)
    if tl.program_id(1) * BB < n:
        h = tl.arange(0, HP)
        d = tl.arange(0, D)
        tok = b.to(tl.int64) * RATIO
        unit = tl.load(table_ptr + tl.maximum(s, 0).to(tl.int64) * stride_table + tok // PAGE, mask=ok,
                       other=0).to(tl.int64)
        keys = tl.load(pooled_ptr + unit[None, :] * pooled_unit + ((tok % PAGE) // RATIO)[None, :] * D + d[:, None],
                       mask=ok[None, :], other=0.0)                                                   # [D, BB] f32
        k_hi = keys.to(tl.bfloat16)
        rest = keys - k_hi.to(tl.float32)
        k_mid = rest.to(tl.bfloat16)
        k_lo = (rest - k_mid.to(tl.float32)).to(tl.bfloat16)
        q = tl.load(q_ptr + t * stride_q + h[:, None] * D + d[None, :], mask=h[:, None] < H, other=0.0)  # [HP, D]
        dots = tl.dot(q, k_hi) + tl.dot(q, k_mid) + tl.dot(q, k_lo)                                    # [HP, BB]
        w = tl.load(w_ptr + t * stride_w + h, mask=h < H, other=0.0)
        score = tl.sum(tl.maximum(dots, 0.0) * w[:, None], 0)
        tl.store(ws_ptr + t * stride_ws + b, score * scale, mask=ok)


@triton.jit
def _keys(base, i, n, SIGNED: tl.constexpr):
    """Scores as int32 keys in their float order: non-negative floats order as their bits; past n, −1 (below every
    key). SIGNED (head weights): a negative float's bits with the magnitude bits flipped, −0.0 as +0.0 (a tie, as the
    floats compare), past n the int32 minimum. (Unsigned scores keep the plain keys: the signed form's selects were
    ≈ 2.3× slower in FN's decode at 32K, GLM step 6.)"""
    if SIGNED:
        bits = tl.load(base + i, mask=i < n, other=0.0).to(tl.int32, bitcast=True)
        key = tl.where(bits == -2147483648, 0, tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits))
        return tl.where(i < n, key, -2147483648)
    return tl.load(base + i, mask=i < n, other=-1.0).to(tl.int32, bitcast=True)


@triton.jit
def _emit(out, key, i, kth, need, above, equal):
    """Write a tile's chosen blocks at their ranks: every key above the k-th, and the keys equal to it while fewer
    than `need` came before. One scan carries both counts (above in the low 16 bits, equal in the high); `above` and
    `equal` are the counts before the tile. Returns them after it."""
    greater = (key > kth).to(tl.int32)
    eq = (key == kth).to(tl.int32)
    packed = greater | (eq << 16)
    before = tl.cumsum(packed, 0) - packed
    eq_before = equal + (before >> 16)
    pick = (greater == 1) | ((eq == 1) & (eq_before < need))
    tl.store(out + above + (before & 0xFFFF) + tl.minimum(eq_before, need), i, mask=pick)
    total = tl.sum(packed, 0)
    return above + (total & 0xFFFF), equal + (total >> 16)


@triton.jit
def _at_least(key, tail, n, v, CHUNK: tl.constexpr, TAIL: tl.constexpr, STRICT: tl.constexpr = False):
    """Keys ≥ v (> v with STRICT) in the row's registers: its first CHUNK keys, and with TAIL its next TAIL when the
    row has them."""
    if STRICT:
        count = tl.sum((key > v).to(tl.int32), 0)
    else:
        count = tl.sum((key >= v).to(tl.int32), 0)
    if TAIL:
        if n > CHUNK:
            if STRICT:
                count += tl.sum((tail > v).to(tl.int32), 0)
            else:
                count += tl.sum((tail >= v).to(tl.int32), 0)
    return count


@triton.jit
def _select(base, out, n, k, SIGNED: tl.constexpr, CHUNK: tl.constexpr, TAIL: tl.constexpr):
    """`_topk`'s selection over a row held in registers: its first CHUNK keys, with TAIL its next TAIL as a second
    tile. The k-th largest key a bit a round from the top (its sign first), with an early exit once exactly k keys
    are at or above it; then the chosen blocks written in index order."""
    i = tl.arange(0, CHUNK)
    key = _keys(base, i, n, SIGNED)
    j, tail = i, key
    if TAIL:
        j = CHUNK + tl.arange(0, TAIL)
        tail = _keys(base, j, n, SIGNED)
    kth = n * 0
    if SIGNED:
        kth = tl.where(_at_least(key, tail, n, 0, CHUNK, TAIL) >= k, 0, -2147483648)
    settled = n * 0
    for b in tl.static_range(31):
        if settled == 0:                        # until exactly k keys are at or above kth
            count = _at_least(key, tail, n, kth + (1 << (30 - b)), CHUNK, TAIL)
            if count >= k:
                kth += 1 << (30 - b)
                settled = (count == k).to(tl.int32)
    need = k                                    # settled: every key at or above kth, exactly k of them
    if settled == 0:
        need = k - _at_least(key, tail, n, kth, CHUNK, TAIL, True)
    above, equal = _emit(out, key, i, kth, need, 0, 0)
    if TAIL:
        if n > CHUNK:
            _emit(out, tail, j, kth, need, above, equal)


@triton.jit
def _topk(ws_ptr, seq_ptr, pos_ptr, out_ptr, stride_ws, stride_out, RATIO: tl.constexpr, TOP: tl.constexpr,
          CHUNK: tl.constexpr, PAD: tl.constexpr, SIGNED: tl.constexpr, TAIL: tl.constexpr = 0):
    """A query's top min(TOP, n) blocks, ties to the lower block, ascending, then its open block. The k-th largest
    key is found exactly, a bit a round from the top (the largest v with count(key ≥ v) ≥ k; its sign first: from 0
    when k keys are non-negative, else from the int32 minimum), over keys held in registers when the row fits CHUNK
    (≤ 65,535) — with TAIL (`qsa.topk_tail`), CHUNK + TAIL, its last keys a second tile —, else re-read per round;
    then one pass writes the chosen blocks in index order. A row in registers takes the smallest of CHUNK / 8, / 4,
    / 2 and CHUNK that holds it (the work a round is the tile's width: 1,024 blocks at 4K tokens, not 8,192); the
    same selection whichever."""
    row = tl.program_id(0).to(tl.int64)
    out = out_ptr + row * stride_out
    pad = tl.arange(0, PAD)
    if tl.load(seq_ptr + row) < 0:                  # a padding token: all −1
        tl.store(out + pad, -1, mask=pad <= TOP)
        return
    p = tl.load(pos_ptr + row)
    n = ((p + 1) // RATIO).to(tl.int32)
    k = tl.minimum(n, TOP)
    tl.store(out + pad, -1, mask=(pad >= k + ((p + 1) % RATIO != 0)) & (pad <= TOP))   # past what is written below
    base = ws_ptr + row * stride_ws
    i = tl.arange(0, CHUNK)
    if n <= TOP:
        for c0 in range(0, n, CHUNK):
            tl.store(out + c0 + i, c0 + i, mask=c0 + i < n)
    elif n <= CHUNK + TAIL:                     # in registers, in the smallest tile that holds the row
        if n <= CHUNK // 8:
            _select(base, out, n, k, SIGNED, CHUNK // 8, 0)
        elif n <= CHUNK // 4:
            _select(base, out, n, k, SIGNED, CHUNK // 4, 0)
        elif n <= CHUNK // 2:
            _select(base, out, n, k, SIGNED, CHUNK // 2, 0)
        else:
            _select(base, out, n, k, SIGNED, CHUNK, TAIL)
    else:
        kth = n * 0
        if SIGNED:
            count = n * 0
            for c0 in range(0, n, CHUNK):
                count += tl.sum((_keys(base, c0 + i, n, SIGNED) >= 0).to(tl.int32), 0)
            kth = tl.where(count >= k, 0, -2147483648)
        for b in tl.static_range(31):
            count = n * 0
            for c0 in range(0, n, CHUNK):
                count += tl.sum((_keys(base, c0 + i, n, SIGNED) >= kth + (1 << (30 - b))).to(tl.int32), 0)
            kth += (count >= k).to(tl.int32) << (30 - b)
        greater = n * 0
        for c0 in range(0, n, CHUNK):
            greater += tl.sum((_keys(base, c0 + i, n, SIGNED) > kth).to(tl.int32), 0)
        above = n * 0
        equal = n * 0
        for c0 in range(0, n, CHUNK):
            above, equal = _emit(out, _keys(base, c0 + i, n, SIGNED), c0 + i, kth, k - greater, above, equal)
    if (p + 1) % RATIO:
        tl.store(out + k, n)


def scores(q, pooled, table, seq, positions, ratio: int, ws: torch.Tensor, w: torch.Tensor | None = None) -> None:
    """Every query's block scores into `ws` [T, blocks] (`w` [T, H] f32: the rows' head weights): one program per
    (query, tile of blocks), the same tile, chunk and warps for every shape, so a query's bits never depend on the
    call's other rows or its row count."""
    t, heads, d = q.shape
    page = pooled.shape[1] * ratio
    if w is None:
        _score[(t, triton.cdiv(ws.shape[1], SCORE_BLOCKS))](
            q, pooled, table, seq, positions, ws, q.stride(0), table.stride(0), ws.stride(0), pooled.stride(0),
            1.0 / math.sqrt(d), heads,
            d, page, ratio, SCORE_BLOCKS, SCORE_CHUNK, num_warps=1)
        return
    if w.dtype != torch.float32 or w.stride(1) != 1 or q.dtype != torch.bfloat16:
        raise ValueError("qsa_select: head weights are float32 with contiguous heads, q bfloat16")
    _score_weighted[(t, triton.cdiv(ws.shape[1], WEIGHTED_BLOCKS))](
        q, w, pooled, table, seq, positions, ws, q.stride(0), w.stride(0), table.stride(0), ws.stride(0),
        pooled.stride(0), 1.0 / math.sqrt(d), heads, max(16, triton.next_power_of_2(heads)), d, page, ratio,
        WEIGHTED_BLOCKS, num_warps=4)


def qsa_select(q, pooled, table, seq, positions, ratio: int, budget: int, sub_batch: int,
               w: torch.Tensor | None = None, tail: bool = False) -> torch.Tensor:
    """`tail` (`qsa.topk_tail`): a row past TOPK_CHUNK blocks keeps the rest, up to TOPK_CHUNK more, in registers
    as a second tile sized to the table's capacity, instead of re-reading the row from memory every round (the select
    2.9x faster at 32,832 tokens on the RTX 5080). The same selection either way."""
    t, heads, d = q.shape
    top = budget // ratio
    out = torch.empty(t, top + 1, dtype=torch.int32, device=q.device)
    blocks = table.shape[1] * pooled.shape[1]                  # the most complete blocks a query can see
    extra = blocks - TOPK_CHUNK
    tail_tile = triton.next_power_of_2(extra) if tail and 0 < extra <= TOPK_CHUNK else 0
    q = q.contiguous()
    for a in range(0, t, sub_batch):
        rows = min(sub_batch, t - a)
        ws = torch.empty(rows, blocks, dtype=torch.float32, device=q.device)
        scores(q[a:a + rows], pooled, table, seq[a:], positions[a:], ratio, ws, None if w is None else w[a:a + rows])
        _topk[(rows,)](ws, seq[a:], positions[a:], out[a:], ws.stride(0), out.stride(0), ratio, top, TOPK_CHUNK,
                       triton.next_power_of_2(top + 1), w is not None, tail_tile, num_warps=8)
    return out
