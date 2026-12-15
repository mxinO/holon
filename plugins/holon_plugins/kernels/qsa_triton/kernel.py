"""Triton kernels for QSA (`qsa_index@3`, `qsa_select@2`, `qsa_attend@1`; std.mixers.qsa): one launch for the index,
two for the selection (with up to two small ones: q's float32 copy, the split rows' tickets), one for the attention
(two when its shape splits the tokens), the output gate included.

`_attend` and `_merge` adapted from FreeToken 21d9578 (python/freetoken/kernel/triton/qsa/attend.py, itself adapted
from vLLM's qwen4_exp QSA kernel), Apache-2.0. They follow that kernel's structure: one program per (query, kv head,
split of the selected tokens), the query heads of the group stacked as a tile, the tokens gathered through the page
table tile by tile with an online softmax, the splits (by shape only: many for decode, none for prefill) merged by
their log-sum-exp in a second launch. (Merging in the last split to finish saves that launch but cost 24 µs of one
program's serial reads at decode on sm_86: measured, rejected.) The selection is in blocks and the KV cache in gqa's HND
layouts, q8_0 (decoded to fp16, as triton_attn does) and fp8 dequantized as they are loaded; the output gate is applied
where the output is stored.

The index and the selection are ours. `_index` stores a token's raw key and pools the block it completes. `_score`: one
program per (4 queries, tile of 64 blocks; a short step's: a query, 32 or 16), each key chunk loaded once for four
indexer heads (and for the four queries when they share a sequence) and its products summed within a thread (IEEE
float32 products, no TF32); a (query, block)'s score is the same instruction sequence in any tile, so the same bits for
every shape (shape invariance). `_score_weighted` (GLM's DSA: signed head weights): one query a program, the products on
tensor cores, exact (each f32 key split into three bfloat16 parts against the bfloat16 query). `_topk`: the k-th largest
score found exactly from its float bits (signed), a bit a round with an early exit, over keys held in registers; then
one scan writes the chosen blocks in index order, which gives D2's lower-block ties exactly. A row past 8,192 blocks is
split over programs, each choosing its segment's top k, the last to finish choosing the row's among theirs (one launch,
no wait; docs/dev/v1-long-context.md D8: a bit a round in registers measured cheaper than Triton's 256-bin histograms,
0.23 against 5.5 µs a pass over 8,192 keys on sm_86). The grid, the workspace and the split are sized by the table's
width (a caller narrows it to its rows); a row past it is flagged, never read or written past it.
"""
from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl

from holon_plugins import _warm

TOPK_TILE = 8192                   # a top-k program's blocks: a row of up to 8,192 (32K tokens) or a longer row's part
SCORE_BLOCKS, SCORE_CHUNK = 64, 8  # one warp per program, 8 dims a chunk (a query's steps: fixed for every shape)
SCORE_QUERIES = 4                  # the queries of a score program
FEW_QUERIES = 16                   # a step of at most 16 queries (decode, verify) scores a query a program, in tiles
FEW_BLOCKS, ONE_BLOCKS = 32, 16    # of 32 blocks, of 16 for one query (the grid's 65,535 y limit: ≤ 1M-block tables)
WEIGHTED_BLOCKS = 64               # the weighted scores' tile (GLM), fixed for every shape
EMIT_TILE = tl.constexpr(2048)     # the top-k scan's sub-tile
WORKSPACE = 32 << 20               # a sub-batch's score workspace, at most (bytes)


@triton.jit
def _index(k_ptr, raw_ptr, pooled_ptr, table_ptr, raw_table_ptr, mirror_ptr, mirror_table_ptr, seq_ptr, pos_ptr, w_ptr,
           cs_ptr, eps, stride_k, stride_table, stride_raw_table, stride_mirror_table, mirror_rows, raw_unit,
           pooled_unit, mirror_unit, PAGE: tl.constexpr, RAW_PAGE: tl.constexpr, D: tl.constexpr, RATIO: tl.constexpr,
           ROT: tl.constexpr, MIRROR: tl.constexpr):
    """One token: store its raw key; when it completes a block, pool the block: mean (f32, rounded to raw's dtype),
    norm, rope. The block's keys are what the cache holds after this call: a position this call stores is read from
    k in raw's dtype (the value it stores; its row is t − (p − position): each sequence's tokens are consecutive rows
    in position order, the contract's precondition), any other from `raw`. The raw keys through `raw_table` at
    `RAW_PAGE`, the pooled through `table` at `PAGE` (`qsa_index@2`; `@1`: the same table and page); with MIRROR, the
    pooled key stored again through `mirror_table` where it names a page for the row (`qsa_index@3`)."""
    t = tl.program_id(0).to(tl.int64)
    s = tl.load(seq_ptr + t)
    p = tl.load(pos_ptr + t)
    d = tl.arange(0, D)
    if s >= 0:
        unit = tl.load(raw_table_ptr + s.to(tl.int64) * stride_raw_table + p // RAW_PAGE).to(tl.int64)
        tl.store(raw_ptr + unit * raw_unit + (p % RAW_PAGE) * D + d, tl.load(k_ptr + t * stride_k + d))
        if p % RATIO == RATIO - 1:
            start = p - RATIO + 1                   # page % RATIO == 0: the block is in one page
            unit = tl.load(raw_table_ptr + s.to(tl.int64) * stride_raw_table + start // RAW_PAGE).to(tl.int64)
            base = raw_ptr + unit * raw_unit + (start % RAW_PAGE) * D
            half: tl.constexpr = ROT // 2
            partner = tl.where(d < half, d + half, tl.where(d < ROT, d - half, d))
            x = tl.zeros((D,), tl.float32)
            y = tl.zeros((D,), tl.float32)
            for i in tl.static_range(RATIO):
                j = tl.maximum(t - (RATIO - 1 - i), 0)
                mine = (t >= RATIO - 1 - i) & (tl.load(seq_ptr + j) == s) & (tl.load(pos_ptr + j) == start + i)
                kx = tl.load(k_ptr + j * stride_k + d, mask=(d < D) & mine, other=0.0).to(raw_ptr.dtype.element_ty)
                ky = tl.load(k_ptr + j * stride_k + partner, mask=(d < D) & mine,
                             other=0.0).to(raw_ptr.dtype.element_ty)            # as stored: in raw's dtype
                rx = tl.load(base + i * D + d, mask=(d < D) & ~mine, other=0.0)
                ry = tl.load(base + i * D + partner, mask=(d < D) & ~mine, other=0.0)
                x += tl.where(mine, kx, rx).to(tl.float32)
                y += tl.where(mine, ky, ry).to(tl.float32)
            x = (x / RATIO).to(raw_ptr.dtype.element_ty).to(tl.float32)
            y = (y / RATIO).to(raw_ptr.dtype.element_ty).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x) / D + eps)
            x = x * rstd * (1.0 + tl.load(w_ptr + d).to(tl.float32))
            y = y * rstd * (1.0 + tl.load(w_ptr + partner).to(tl.float32))
            c = tl.where(d < half, d, d - half)
            cos = tl.load(cs_ptr + start * ROT + c, mask=d < ROT, other=1.0)
            sin = tl.load(cs_ptr + start * ROT + half + c, mask=d < ROT, other=0.0)
            out = tl.where(d < half, x * cos - y * sin, tl.where(d < ROT, x * cos + y * sin, x))
            unit = tl.load(table_ptr + s.to(tl.int64) * stride_table + start // PAGE).to(tl.int64)
            tl.store(pooled_ptr + unit * pooled_unit + ((start % PAGE) // RATIO) * D + d, out)
            if MIRROR and s < mirror_rows:
                page = tl.load(mirror_table_ptr + s.to(tl.int64) * stride_mirror_table + start // PAGE).to(tl.int64)
                if page >= 0:
                    tl.store(mirror_ptr + page * mirror_unit + ((start % PAGE) // RATIO) * D + d, out)


@triton.jit
def _dots(a0, a1, a2, a3, k, q, h0, d0, c, H: tl.constexpr, D: tl.constexpr):
    """A key chunk's products into one query's sums over heads h0 … h0 + 3 (< H), summed within a thread."""
    a0 += tl.sum(k * tl.load(q + h0 * D + d0 + c).to(tl.float32)[None, :], 1)
    a1 += tl.sum(k * tl.load(q + (h0 + 1) * D + d0 + c, mask=h0 + 1 < H, other=0.0).to(tl.float32)[None, :], 1)
    a2 += tl.sum(k * tl.load(q + (h0 + 2) * D + d0 + c, mask=h0 + 2 < H, other=0.0).to(tl.float32)[None, :], 1)
    a3 += tl.sum(k * tl.load(q + (h0 + 3) * D + d0 + c, mask=h0 + 3 < H, other=0.0).to(tl.float32)[None, :], 1)
    return a0, a1, a2, a3


@triton.jit
def _relu_sum(a0, a1, a2, a3):
    return tl.maximum(a0, 0.0) + tl.maximum(a1, 0.0) + tl.maximum(a2, 0.0) + tl.maximum(a3, 0.0)


@triton.jit
def _relu_dots(rowp, q, h0, ok, H: tl.constexpr, D: tl.constexpr, DC: tl.constexpr):
    """Σ relu(⟨k_b, q_h⟩) over heads h0 … h0 + 3 (< H) for the tile's blocks (rows at `rowp`): each key chunk loaded
    once for the four, DC dims at a time so the products sum within a thread."""
    c = tl.arange(0, DC)
    z = tl.zeros(ok.shape, tl.float32)
    a0, a1, a2, a3 = z, z, z, z
    for d0 in tl.static_range(0, D, DC):
        k = tl.load(rowp[:, None] + d0 + c[None, :], mask=ok[:, None], other=0.0)
        a0, a1, a2, a3 = _dots(a0, a1, a2, a3, k, q, h0, d0, c, H, D)
    return _relu_sum(a0, a1, a2, a3)


@triton.jit
def _relu_dots4(rowp, q0, q1, q2, q3, h0, ok, H: tl.constexpr, D: tl.constexpr, DC: tl.constexpr):
    """`_relu_dots` for the four queries at q0 … q3: each key chunk loaded once for the four, then each query's steps
    exactly as `_relu_dots` takes them."""
    c = tl.arange(0, DC)
    z = tl.zeros(ok.shape, tl.float32)
    a0, a1, a2, a3 = z, z, z, z
    b0, b1, b2, b3 = z, z, z, z
    e0, e1, e2, e3 = z, z, z, z
    f0, f1, f2, f3 = z, z, z, z
    for d0 in tl.static_range(0, D, DC):
        k = tl.load(rowp[:, None] + d0 + c[None, :], mask=ok[:, None], other=0.0)
        a0, a1, a2, a3 = _dots(a0, a1, a2, a3, k, q0, h0, d0, c, H, D)
        b0, b1, b2, b3 = _dots(b0, b1, b2, b3, k, q1, h0, d0, c, H, D)
        e0, e1, e2, e3 = _dots(e0, e1, e2, e3, k, q2, h0, d0, c, H, D)
        f0, f1, f2, f3 = _dots(f0, f1, f2, f3, k, q3, h0, d0, c, H, D)
    return _relu_sum(a0, a1, a2, a3), _relu_sum(b0, b1, b2, b3), _relu_sum(e0, e1, e2, e3), _relu_sum(f0, f1, f2, f3)


@triton.jit
def _blocks_of(pos_ptr, t, limit, top, RATIO: tl.constexpr):
    """Row t's complete blocks to score, of its positions within `limit` (the table's: a row past it is an error,
    flagged by `_topk`; its scores and choices stay within its row and the table): none when they are at most `top`
    (it selects them all, reading no key and no table entry: `qsa_select@2`)."""
    n = (tl.minimum(tl.load(pos_ptr + t), limit - 1) + 1) // RATIO
    return tl.where(n > top, n, 0)


@triton.jit
def _key_rows(pooled_ptr, table_ptr, s, b, ok, stride_table, pooled_unit, D: tl.constexpr, PAGE: tl.constexpr,
              RATIO: tl.constexpr):
    """Where sequence s's pooled keys of blocks b are."""
    tok = b.to(tl.int64) * RATIO
    unit = tl.load(table_ptr + tl.maximum(s, 0).to(tl.int64) * stride_table + tok // PAGE, mask=ok,
                   other=0).to(tl.int64)
    return pooled_ptr + unit * pooled_unit + ((tok % PAGE) // RATIO) * D


@triton.jit
def _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t, b0, limit, top, stride_q, stride_table,
               stride_ws, pooled_unit, scale, H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
               RATIO: tl.constexpr, BB: tl.constexpr, DC: tl.constexpr):
    """Query t's scores of blocks b0 … b0 + BB − 1."""
    b = b0 + tl.arange(0, BB)
    s = tl.load(seq_ptr + t)
    n = _blocks_of(pos_ptr, t, limit, top, RATIO)
    ok = (b < n) & (s >= 0)
    if b0 < n:
        rowp = _key_rows(pooled_ptr, table_ptr, s, b, ok, stride_table, pooled_unit, D, PAGE, RATIO)
        score = tl.zeros((BB,), tl.float32)
        for h0 in tl.static_range(0, H, 4):
            score += _relu_dots(rowp, q_ptr + t * stride_q, h0, ok, H, D, DC)
        tl.store(ws_ptr + t * stride_ws + b, score * scale, mask=ok)


@triton.jit
def _blocks_seen(seq_ptr, pos_ptr, t, rows, s, limit, top, RATIO: tl.constexpr):
    """Row t's complete blocks to score if it is a query of sequence s, else 0 (padding, past the call's rows; at
    most `top` blocks: `_blocks_of`)."""
    mine = (t < rows) & (tl.load(seq_ptr + t, mask=t < rows, other=-1) == s)
    n = (tl.minimum(tl.load(pos_ptr + t, mask=mine, other=0), limit - 1) + 1) // RATIO
    return tl.where(mine & (n > top), n, 0)


@triton.jit(do_not_specialize=("rows", "limit", "top", "stride_table"))   # (the ints a table width sets, and top)
def _score(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, rows, limit, top, stride_q, stride_table, stride_ws,
           pooled_unit, scale, H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, RATIO: tl.constexpr,
           BB: tl.constexpr, DC: tl.constexpr, QUERIES: tl.constexpr):
    """Scores of BB complete blocks for queries t0 … t0 + QUERIES − 1 (1 or 4): Σ_h relu(⟨q_h, k_b⟩) / √D, float32
    products and sums. When four hold at least two rows of the call and every one is of t0's sequence, padding or past
    the call's rows, the sequence's queries share each key chunk's load; any other four are scored one by one. A
    (query, block)'s score takes the same steps either way: the same bits."""
    t0 = tl.program_id(0).to(tl.int64) * QUERIES
    b0 = tl.program_id(1) * BB
    if QUERIES == 1:
        _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t0, b0, limit, top, stride_q, stride_table,
                   stride_ws, pooled_unit, scale, H, D, PAGE, RATIO, BB, DC)
        return
    s = tl.load(seq_ptr + t0)
    same = (s >= 0) & (t0 + 1 < rows)
    for j in tl.static_range(1, 4):
        sj = tl.load(seq_ptr + t0 + j, mask=t0 + j < rows, other=-1)
        same &= (sj == s) | (sj < 0)
    if same:
        n0 = _blocks_seen(seq_ptr, pos_ptr, t0, rows, s, limit, top, RATIO)
        n1 = _blocks_seen(seq_ptr, pos_ptr, t0 + 1, rows, s, limit, top, RATIO)
        n2 = _blocks_seen(seq_ptr, pos_ptr, t0 + 2, rows, s, limit, top, RATIO)
        n3 = _blocks_seen(seq_ptr, pos_ptr, t0 + 3, rows, s, limit, top, RATIO)
        n = tl.maximum(tl.maximum(n0, n1), tl.maximum(n2, n3))
        if b0 < n:
            b = b0 + tl.arange(0, BB)
            rowp = _key_rows(pooled_ptr, table_ptr, s, b, b < n, stride_table, pooled_unit, D, PAGE, RATIO)
            sc0 = tl.zeros((BB,), tl.float32)
            sc1, sc2, sc3 = sc0, sc0, sc0
            last = rows - 1                             # rows past the call's read its last q (scores unstored)
            q0, q1 = q_ptr + t0 * stride_q, q_ptr + tl.minimum(t0 + 1, last) * stride_q
            q2, q3 = q_ptr + tl.minimum(t0 + 2, last) * stride_q, q_ptr + tl.minimum(t0 + 3, last) * stride_q
            for h0 in tl.static_range(0, H, 4):
                r0, r1, r2, r3 = _relu_dots4(rowp, q0, q1, q2, q3, h0, b < n, H, D, DC)
                sc0 += r0
                sc1 += r1
                sc2 += r2
                sc3 += r3
            ws = ws_ptr + t0 * stride_ws + b
            tl.store(ws, sc0 * scale, mask=b < n0)
            tl.store(ws + stride_ws, sc1 * scale, mask=b < n1)
            tl.store(ws + 2 * stride_ws, sc2 * scale, mask=b < n2)
            tl.store(ws + 3 * stride_ws, sc3 * scale, mask=b < n3)
    else:       # a runtime loop: unrolled, its four copies doubled the variant's compile and slowed the shared path
        for i in range(4):          # (sm_86: 61 against 27 s; 74 against 50 ms at 4,096 rows; the same bits)
            if t0 + i < rows:
                _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t0 + i, b0, limit, top, stride_q,
                           stride_table, stride_ws, pooled_unit, scale, H, D, PAGE, RATIO, BB, DC)


@triton.jit(do_not_specialize=("top",))
def _score_weighted(q_ptr, w_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, limit, top, stride_q, stride_w,
                    stride_table, stride_ws, pooled_unit, scale, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr,
                    PAGE: tl.constexpr, RATIO: tl.constexpr, BB: tl.constexpr):
    """Scores of BB of a query's complete blocks with signed head weights (GLM's DSA): Σ_h w_h · relu(⟨q_h, k_b⟩) / √D.
    The products on tensor cores, the query's heads as the rows (q bfloat16): each float32 key is split into three
    bfloat16 parts (hi + mid + lo carry its 24 bits), so every product is exact and summed in float32; the same
    program for every shape (shape invariance)."""
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    s = tl.load(seq_ptr + t)
    n = _blocks_of(pos_ptr, t, limit, top, RATIO)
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
def _keys(base, blk, ok, SIGNED: tl.constexpr):
    """The scores of blocks `blk` as int32 keys in their float order: non-negative floats order as their bits; where
    not ok, −1 (below every key). SIGNED (head weights): a negative float's bits with the magnitude bits flipped, −0.0
    as +0.0 (a tie, as the floats compare), where not ok the int32 minimum. (Unsigned scores keep the plain keys: the
    signed form's selects were ≈ 2.3× slower in FN's decode at 32K, GLM step 6.)"""
    if SIGNED:
        bits = tl.load(base + blk, mask=ok, other=0.0).to(tl.int32, bitcast=True)
        key = tl.where(bits == -2147483648, 0, tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits))
        return tl.where(ok, key, -2147483648)
    return tl.load(base + blk, mask=ok, other=-1.0).to(tl.int32, bitcast=True)


@triton.jit
def _blocks(ids, j, ok, GATHER: tl.constexpr):
    """Candidates j's blocks: GATHER, listed at `ids` (written by other programs); else the candidates themselves."""
    if GATHER:
        return tl.load(ids + j, mask=ok, other=0, cache_modifier=".cg")
    return j


@triton.jit
def _emit(out, key, blk, ok, kth, need, above, equal):
    """Write a tile's chosen blocks at their ranks: every key above the k-th, and the keys equal to it while fewer
    than `need` came before. One scan carries both counts (above in the low 16 bits, equal in the high); `above` and
    `equal` are the counts before the tile. Returns them after it."""
    greater = ((key > kth) & ok).to(tl.int32)
    eq = ((key == kth) & ok).to(tl.int32)
    packed = greater | (eq << 16)
    before = tl.cumsum(packed, 0) - packed
    eq_before = equal + (before >> 16)
    pick = (greater == 1) | ((eq == 1) & (eq_before < need))
    tl.store(out + above + (before & 0xFFFF) + tl.minimum(eq_before, need), blk, mask=pick)
    total = tl.sum(packed, 0)
    return above + (total & 0xFFFF), equal + (total >> 16)


@triton.jit
def _select(base, ids, lo, hi, k, out, TILE: tl.constexpr, GATHER: tl.constexpr, SIGNED: tl.constexpr):
    """The top k of candidates lo … hi − 1 (at most TILE), key descending then candidate order, their blocks written
    in candidate order at `out`. The k-th largest key a bit a round from the top over the keys held in registers (the
    largest v with count(key ≥ v) ≥ k; its sign first: from 0 when k keys are non-negative, else from the int32
    minimum), with an early exit once exactly k keys are at or above it; then the candidates re-read (cached) a
    sub-tile at a time, so the scan's registers are a sub-tile's, writing every key above it and the first of those
    equal to it."""
    j = lo + tl.arange(0, TILE)
    key = _keys(base, _blocks(ids, j, j < hi, GATHER), j < hi, SIGNED)
    kth = k * 0
    if SIGNED:
        kth = tl.where(tl.sum((key >= 0).to(tl.int32), 0) >= k, 0, -2147483648)
    settled = k * 0
    for b in tl.static_range(31):
        if settled == 0:                        # until exactly k keys are at or above kth
            count = tl.sum((key >= kth + (1 << (30 - b))).to(tl.int32), 0)
            if count >= k:
                kth += 1 << (30 - b)
                settled = (count == k).to(tl.int32)
    need = k                                    # settled: every key at or above kth, exactly k of them
    if settled == 0:
        need = k - tl.sum((key > kth).to(tl.int32), 0)
    SUB: tl.constexpr = TILE if TILE < EMIT_TILE else EMIT_TILE
    above = k * 0
    equal = k * 0
    for c0 in range(lo, hi, SUB):
        i = c0 + tl.arange(0, SUB)
        blk = _blocks(ids, i, i < hi, GATHER)
        above, equal = _emit(out, _keys(base, blk, i < hi, SIGNED), blk, i < hi, kth, need, above, equal)


@triton.jit(do_not_specialize=("limit", "stride_cand"))
def _topk(ws_ptr, seq_ptr, pos_ptr, out_ptr, cand_ptr, done_ptr, err_ptr, limit, stride_ws, stride_out, stride_cand,
          RATIO: tl.constexpr, TOP: tl.constexpr, PAD: tl.constexpr, SIGNED: tl.constexpr, TILE: tl.constexpr,
          CAND: tl.constexpr):
    """A query's top min(TOP, n) blocks, ties to the lower block, ascending, then its open block. A row of up to TILE
    blocks is segment 0's program's, in the smallest of TILE / 8, / 4, / 2 and TILE that holds it (the work a round is
    the tile's width); a longer row is split into segments of TILE blocks, a program each (the grid's second axis):
    each writes its segment's top k to `cand_ptr` (a superset of the row's choices there: a block the row chooses has
    fewer than k blocks before it in the segment's order too), and the last to finish chooses the row's among them
    (at most CAND, in block order). A row past `limit` (the table's positions) adds 1 at `err_ptr` and chooses as
    if at limit − 1."""
    row = tl.program_id(0).to(tl.int64)
    seg = tl.program_id(1)
    out = out_ptr + row * stride_out
    pad = tl.arange(0, PAD)
    if tl.load(seq_ptr + row) < 0:                  # a padding token: all −1
        if seg == 0:
            tl.store(out + pad, -1, mask=pad <= TOP)
        return
    p = tl.load(pos_ptr + row)
    if (p >= limit) & (seg == 0):
        tl.atomic_add(err_ptr, 1)
    p = tl.minimum(p, limit - 1)
    n = ((p + 1) // RATIO).to(tl.int32)
    k = tl.minimum(n, TOP)
    base = ws_ptr + row * stride_ws
    if seg == 0:
        tl.store(out + pad, -1, mask=(pad >= k + ((p + 1) % RATIO != 0)) & (pad <= TOP))  # past what is written below
        if (p + 1) % RATIO:
            tl.store(out + k, n)
        if n <= TOP:
            i = tl.arange(0, TILE)
            for c0 in range(0, n, TILE):
                tl.store(out + c0 + i, c0 + i, mask=c0 + i < n)
        elif n <= TILE // 8:
            _select(base, base, 0, n, k, out, TILE // 8, False, SIGNED)
        elif n <= TILE // 4:
            _select(base, base, 0, n, k, out, TILE // 4, False, SIGNED)
        elif n <= TILE // 2:
            _select(base, base, 0, n, k, out, TILE // 2, False, SIGNED)
        elif n <= TILE:
            _select(base, base, 0, n, k, out, TILE, False, SIGNED)
    if (n > TOP) & (n > TILE):
        segs = tl.cdiv(n, TILE)
        if seg < segs:
            per: tl.constexpr = TOP if TOP < TILE else TILE     # a full segment's candidates
            cand = cand_ptr + row * stride_cand
            lo = seg * TILE
            hi = tl.minimum(lo + TILE, n)
            _select(base, base, lo, hi, tl.minimum(k, hi - lo), cand + seg * per, TILE, False, SIGNED)
            tl.debug_barrier()                          # every thread's candidates stored before the release
            if tl.atomic_add(done_ptr + row, 1, sem="acq_rel") == segs - 1:
                count = (segs - 1) * per + tl.minimum(k, n - (segs - 1) * TILE)
                if count <= CAND // 2:
                    _select(base, cand, 0, count, k, out, CAND // 2, True, SIGNED)
                else:
                    _select(base, cand, 0, count, k, out, CAND, True, SIGNED)


@triton.jit
def _attend(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, blocks_ptr, table_ptr, seq_ptr, pos_ptr, gate_ptr, out_ptr, part_ptr,
            lse_ptr, stride_q, stride_q_head, stride_gate, stride_gate_head, stride_blocks, stride_table, stride_out,
            stride_out_head, unit_stride,
            kv_head_stride, scale_unit_stride, scale_kv_head_stride, scale_log2, rows,
            HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
            RATIO: tl.constexpr, WIDTH: tl.constexpr, BN: tl.constexpr, SPLITS: tl.constexpr, Q8: tl.constexpr,
            GATED: tl.constexpr):
    """One query, one kv head, one split of the selected tokens: its G query heads, an online softmax. One split
    writes the output (times σ(gate) with GATED); more write each split's normalized partial and log2-sum-exp for
    `_merge`."""
    t = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    h = tl.arange(0, GP)
    d = tl.arange(0, D)
    s = tl.load(seq_ptr + t)
    heads = kvh * G + h
    if (s < 0) & (SPLITS == 1):
        out = out_ptr + t * stride_out + heads[:, None] * stride_out_head + d[None, :]
        tl.store(out, tl.zeros((GP, D), out_ptr.dtype.element_ty), mask=(h < G)[:, None])
        return
    p = tl.load(pos_ptr + t)
    q = tl.load(q_ptr + t * stride_q + heads[:, None] * stride_q_head + d[None, :], mask=(h < G)[:, None],
                other=0.0)
    # As triton_attn: q8_0 decodes to fp16 (values × scale, rounded once), whose 11-bit significand holds int8 × scale
    # far closer than bf16's 8; q joins it there, pre-scaled by the score scale, so |K|, |V| must stay below 65504.
    if Q8:
        q = (q.to(tl.float32) * scale_log2).to(tl.float16)
        scale_log2 = 1.0
    m = tl.full((GP,), -1.0e30, tl.float32)
    den = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    j = tl.arange(0, BN)
    per: tl.constexpr = triton.cdiv(triton.cdiv(WIDTH * RATIO, BN), SPLITS) * BN
    for tile in range(split * per, tl.minimum(split * per + per, WIDTH * RATIO), BN):
        # the selection is a prefix of the row (then −1): a tile starting at −1 has nothing
        if (s >= 0) & (tl.load(blocks_ptr + t * stride_blocks + tile // RATIO) >= 0):
            blk = tl.load(blocks_ptr + t * stride_blocks + (tile + j) // RATIO, mask=tile + j < WIDTH * RATIO,
                          other=-1)
            tok = blk.to(tl.int64) * RATIO + (tile + j) % RATIO
            ok = (blk >= 0) & (tok <= p)
            unit = tl.load(table_ptr + s.to(tl.int64) * stride_table + tok // PAGE, mask=ok, other=0).to(tl.int64)
            row = unit * unit_stride + kvh * kv_head_stride + (tok % PAGE) * D
            k = tl.load(k_ptr + row[None, :] + d[:, None], mask=ok[None, :], other=0.0)
            v = tl.load(v_ptr + row[:, None] + d[None, :], mask=ok[:, None], other=0.0)
            if Q8:
                # a token's D / 32 scales loaded once and broadcast over their 32 values (gathering one per value
                # made a 4,096-token step 2.4x slower on the RTX 5080, 3.6x on the A5000); int8 × fp16 is exact
                # before its one rounding to fp16, so an fp16 product gives the f32 product's rounded bits
                srow = unit * scale_unit_stride + kvh * scale_kv_head_stride + (tok % PAGE) * (D // 32)
                grp = tl.arange(0, D // 32)
                ks = tl.load(ks_ptr + srow[None, :] + grp[:, None], mask=ok[None, :], other=0.0)
                vs = tl.load(vs_ptr + srow[:, None] + grp[None, :], mask=ok[:, None], other=0.0)
                k = k.to(tl.float16) * tl.reshape(tl.broadcast_to(ks[:, None, :], (D // 32, 32, BN)), (D, BN))
                v = v.to(tl.float16) * tl.reshape(tl.broadcast_to(vs[:, :, None], (BN, D // 32, 32)), (BN, D))
            scores = tl.dot(q, k.to(q.dtype)) * scale_log2
            scores = tl.where(ok[None, :], scores, -1.0e30)
            m_new = tl.maximum(m, tl.max(scores, 1))
            alpha = tl.math.exp2(m - m_new)
            prob = tl.where(ok[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
            acc = tl.dot(prob.to(q.dtype), v.to(q.dtype), acc * alpha[:, None])
            den = den * alpha + tl.sum(prob, 1)
            m = m_new
    o = acc / tl.where(den > 0, den, 1.0)[:, None]
    if SPLITS == 1:
        if GATED:
            o *= tl.sigmoid(tl.load(gate_ptr + t * stride_gate + heads[:, None] * stride_gate_head + d[None, :],
                                    mask=(h < G)[:, None], other=0.0).to(tl.float32))
        out = out_ptr + t * stride_out + heads[:, None] * stride_out_head + d[None, :]
        tl.store(out, o.to(out_ptr.dtype.element_ty), mask=(h < G)[:, None])
    else:
        at = (split * rows + t) * HKV * G + heads                     # partials [SPLITS, T, Hq]
        tl.store(part_ptr + at[:, None] * D + d[None, :], o, mask=(h < G)[:, None])
        tl.store(lse_ptr + at, tl.where(den > 0, m + tl.math.log2(den), float("-inf")), mask=h < G)


@triton.jit
def _merge(part_ptr, lse_ptr, gate_ptr, out_ptr, stride_gate, stride_gate_head, stride_out, stride_out_head, rows,
           HQ: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, GATED: tl.constexpr):
    """The splits of one query head, weighted by their sums (a padding token's, all empty: 0), times σ(gate) with
    GATED."""
    t = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    at = (sp * rows + t) * HQ + head
    lse = tl.load(lse_ptr + at)
    top = tl.max(lse, 0)
    w = tl.where(lse > float("-inf"), tl.math.exp2(lse - tl.where(top > float("-inf"), top, 0.0)), 0.0)
    o = tl.sum(tl.load(part_ptr + at[:, None] * D + d[None, :]) * w[:, None], 0)
    total = tl.sum(w, 0)
    o = o / tl.where(total > 0, total, 1.0)
    if GATED:                                   # a padding row stays 0 whatever its gate holds (NaN included)
        g = tl.load(gate_ptr + t * stride_gate + head * stride_gate_head + d).to(tl.float32)
        o = tl.where(total > 0, o * tl.sigmoid(g), 0.0)
    tl.store(out_ptr + t * stride_out + head * stride_out_head + d, o.to(out_ptr.dtype.element_ty))


def _dense_rows(*views) -> None:
    """Units may be strided (`stride(0)`), but each unit's rows must be dense: [.., rows, Dk] with Dk contiguous."""
    for v in views:
        if v.stride(2) != 1 or v.stride(1) != v.shape[2]:
            raise ValueError(f"qsa: a unit's rows must be dense, not strides {v.stride()} for {tuple(v.shape)}")


def qsa_index(k, raw, pooled, table, seq, positions, weight, cos_sin, ratio: int, eps: float,
              raw_table: torch.Tensor | None = None, mirror: torch.Tensor | None = None,
              mirror_table: torch.Tensor | None = None) -> None:
    """`qsa_index@3` (`@2`: no mirror; `@1`: `raw_table` None too, the raw keys through `table`)."""
    _dense_rows(raw, pooled, *(() if mirror is None else (mirror,)))
    t, d = k.shape
    raw_table = table if raw_table is None else raw_table
    on = mirror is not None
    mirror, mirror_table = (mirror, mirror_table) if on else (pooled, table)       # (unread without MIRROR)
    if t:
        _index[(t,)](k, raw, pooled, table, raw_table, mirror, mirror_table, seq, positions, weight, cos_sin, eps,
                     k.stride(0), table.stride(0), raw_table.stride(0), mirror_table.stride(0), len(mirror_table),
                     raw.stride(0),
                     pooled.stride(0), mirror.stride(0), pooled.shape[1] * ratio, raw.shape[1], d, ratio,
                     cos_sin.shape[1], on)


def _score_shape(t: int) -> tuple[int, int]:
    """`_score`'s (queries, blocks) a program for a call of t queries."""
    return (1, ONE_BLOCKS if t == 1 else FEW_BLOCKS) if t <= FEW_QUERIES else (SCORE_QUERIES, SCORE_BLOCKS)


def scores(q, pooled, table, seq, positions, ratio: int, ws: torch.Tensor, w: torch.Tensor | None = None,
           top: int = 0) -> None:
    """Every query's block scores into `ws` [T, blocks] (`w` [T, H] f32: the rows' head weights; blocks: the table's,
    a row's scores those of its blocks within the table), but a query's with at most `top` complete blocks (left
    unwritten: it selects them all, reading no key and no table entry, `qsa_select@2`): programs of (4 queries, or one
    with `w` or in a step of at most FEW_QUERIES; tile of blocks) whose (query, block) steps are the same in any
    program, tile width and call (one warp, its lanes splitting a key chunk the same way), so a query's bits never
    depend on the call's other rows or its row count."""
    t, heads, d = q.shape
    page = pooled.shape[1] * ratio
    limit = table.shape[1] * page                       # the positions the table holds
    if w is None:
        # a short step (decode, verify) has few queries to share loads and runs one a program, in narrower tiles (more
        # programs; for one query narrower still: RTX A5000, 16 against 32 blocks 86 against 95 µs at 256K, but 35
        # against 29 µs for three queries at 32K in a 256K table, whose programs past the rows cost); a row's lanes
        # take the same steps in any of these programs
        queries, tile = _score_shape(t)
        # keep `warm_select` in step with this launch's arguments: test_select_warm guards it
        _score[(triton.cdiv(t, queries), triton.cdiv(ws.shape[1], tile))](
            q, pooled, table, seq, positions, ws, t, limit, top, q.stride(0), table.stride(0), ws.stride(0),
            pooled.stride(0), 1.0 / math.sqrt(d), heads, d, page, ratio, tile, SCORE_CHUNK, queries, num_warps=1)
        return
    if w.dtype != torch.float32 or w.stride(1) != 1 or q.dtype != torch.bfloat16:
        raise ValueError("qsa_select: head weights are float32 with contiguous heads, q bfloat16")
    _score_weighted[(t, triton.cdiv(ws.shape[1], WEIGHTED_BLOCKS))](
        q, w, pooled, table, seq, positions, ws, limit, top, q.stride(0), w.stride(0), table.stride(0), ws.stride(0),
        pooled.stride(0), 1.0 / math.sqrt(d), heads, max(16, triton.next_power_of_2(heads)), d, page, ratio,
        WEIGHTED_BLOCKS, num_warps=4)


def qsa_select(q, pooled, table, seq, positions, ratio: int, budget: int, sub_batch: int,
               w: torch.Tensor | None = None, error: torch.Tensor | None = None) -> torch.Tensor:
    """The table's width bounds the rows (a caller narrows it to theirs): the score grid, the workspace and the
    top-k's segments are sized by it, and when no row can pass the budget nothing is scored (every row selects all its
    blocks); a row that cannot is never scored either (`qsa_select@2`: its table entries unread). A row past the
    table is the caller's error: the kernels add 1 to `error` (int32 [1] on q's device, for the caller to check; None:
    unchecked) and choose its blocks as if it ended at the table's last position (no open block), every read and write
    within its row, the table and the workspace. Sub-batches of at most `sub_batch` rows
    keep the workspace within WORKSPACE (a query's bits do not depend on its sub-batch)."""
    _dense_rows(pooled)
    t = q.shape[0]
    top = budget // ratio
    out = torch.empty(t, top + 1, dtype=torch.int32, device=q.device)
    limit = table.shape[1] * pooled.shape[1] * ratio           # the positions the table holds
    blocks = limit // ratio                                    # the most complete blocks a query can see
    error = torch.empty(1, dtype=torch.int32, device=q.device) if error is None else error     # None: unread
    if blocks <= top:
        blocks = 0                                             # every row selects all its blocks: nothing to score
    width = _ws_width(blocks)                                 # the workspace's row stride
    step = max(1, min(sub_batch, WORKSPACE // (4 * width)))
    step -= step % SCORE_QUERIES if step > SCORE_QUERIES else 0
    segs = max(1, triton.cdiv(blocks, TOPK_TILE))
    cands = min(top, TOPK_TILE) * segs                         # a long row's segments' choices, at most
    # a long step's unweighted scores read q as float32 (exact), converted once here rather than by every program
    q = (q.float() if w is None and blocks and t > FEW_QUERIES else q).contiguous()
    for a in range(0, t, step):
        rows = min(step, t - a)
        ws = torch.empty(rows, width, dtype=torch.float32, device=q.device)[:, :blocks]
        cand, done = out, out
        if segs > 1:
            cand = torch.empty(rows, cands, dtype=torch.int32, device=q.device)
            done = torch.zeros(rows, dtype=torch.int32, device=q.device)
        if blocks:
            scores(q[a:a + rows], pooled, table, seq[a:], positions[a:], ratio, ws,
                   None if w is None else w[a:a + rows], top)
        # keep `warm_select` in step with this launch's arguments: test_select_warm guards it
        _topk[(rows, segs)](ws, seq[a:], positions[a:], out[a:], cand, done, error, limit, ws.stride(0), out.stride(0),
                            cand.stride(0), ratio, top, triton.next_power_of_2(top + 1), w is not None, TOPK_TILE,
                            _merge_tile(top, segs), num_warps=16 if t <= FEW_QUERIES else 8)
    return out


def _ws_width(blocks: int) -> int:
    """The workspace's row stride for `blocks` columns: a multiple of 16, at least 16, so `_topk` and `_score` take one
    Triton key (the stride %16) at every width, `warm_select`'s."""
    return max(16, -(-blocks // 16) * 16)


def _merge_tile(top: int, segs: int) -> int:
    """`_topk`'s merge tile (CAND) for rows of `segs` segments: their choices, at most, to a power of two."""
    return max(2, triton.next_power_of_2(min(top, TOPK_TILE) * segs))


def warm_select(q, pooled, table, seq, positions, ratio: int, budget: int, w: torch.Tensor | None = None) -> None:
    """Compile (or load) now, launching nothing, every `qsa_select` variant a narrower cut of `table` may take, in
    parallel (`holon_plugins._warm`). A step's width follows its rows' reach, so a reach longer than the start's steps
    took would otherwise compile while serving: `_topk`'s merge tile (CAND) for every segment count up to the full
    width's (a cut is a view: its row stride), at either warp count (a step of at most FEW_QUERIES rows, or more);
    `_score`'s variants (`score_variants`). The ints a width sets are unspecialized or, the workspace's stride, padded
    to one key."""
    top, blocks = budget // ratio, max(table.stride(0), table.shape[1]) * pooled.shape[1]
    ws, f32, t32 = _ws_width(blocks), torch.float32, torch.int32
    variants = [functools.partial(_topk.warmup, f32, seq.dtype, positions.dtype, t32, t32, t32, t32, blocks * ratio,
                                  ws, top + 1, top + 1, ratio, top, triton.next_power_of_2(top + 1), w is not None,
                                  TOPK_TILE, merge, num_warps=warps, grid=(1,))
                for merge in sorted({_merge_tile(top, s) for s in range(1, max(1, triton.cdiv(blocks, TOPK_TILE)) + 1)})
                for warps in (8, 16)]
    if blocks > top and w is None:                    # else nothing scored here, or by `_score_weighted` (no shapes)
        _, heads, d = q.shape
        variants += score_variants(q.dtype, pooled.dtype, table.dtype, seq.dtype, positions.dtype, heads, d,
                                   pooled.shape[1] * ratio, ratio, heads * d, table.stride(0), pooled.stride(0))
    _warm.warm(variants)


def score_variants(q_dtype, pooled_dtype, table_dtype, seq_dtype, pos_dtype, heads: int, d: int, page: int,
                   ratio: int, stride_q: int, stride_table: int, stride_pooled: int) -> list:
    """`_score`'s launch-free warm-ups for every shape at float32 queries, which a long step's last sub-batch takes at
    any row count, and a short step's two at q's own dtype. Its constexprs are build facts, and its ints take one Triton
    key at any table width (unspecialized) wherever the strides of q and the pooled keys are multiples of 16 (the
    workspace's is: `_ws_width`), so the provider compiles these at bind (`plugin.Select`)."""
    f32, blocks = torch.float32, stride_table * (page // ratio)
    out = []
    for dtype, rows in ((f32, 1), (f32, FEW_QUERIES), (f32, FEW_QUERIES + 1), (q_dtype, 1), (q_dtype, 2)):
        queries, tile = _score_shape(rows)
        out.append(functools.partial(_score.warmup, dtype, pooled_dtype, table_dtype, seq_dtype, pos_dtype, f32, rows,
                                     blocks * ratio, 1, stride_q, stride_table, _ws_width(blocks), stride_pooled, 1.0,
                                     heads, d, page, ratio, tile, SCORE_CHUNK, queries, num_warps=1, grid=(1,)))
    return out


def qsa_attend(q, kv, blocks, table, seq, positions, gate, ratio: int) -> torch.Tensor:
    t, hq, d = q.shape
    out = torch.empty_like(q)
    if t == 0:
        return out
    q8 = isinstance(kv, tuple)
    values, scales = kv if q8 else (kv, None)
    units, _, hkv, page, _ = values.shape
    g = hq // hkv
    k, v = values[:, 0], values[:, 1]
    ks, vs = (scales[:, 0], scales[:, 1]) if q8 else (k, v)
    gated = gate is not None
    if gated and gate.stride(2) != 1:
        raise ValueError("qsa_attend: the gate's last dim must be contiguous")
    gate = gate if gated else q
    programs = t * hkv          # split the tokens across programs while there are few (decode, verify): by shape only
    tokens, splits = ((32, 32) if programs <= 8 else (32, 8) if programs <= 32 else (64, 4) if programs <= 256
                      else (64, 1))
    part = torch.empty(splits, t, hq, d, dtype=torch.float32, device=q.device) if splits > 1 else out
    lse = torch.empty(splits, t, hq, dtype=torch.float32, device=q.device) if splits > 1 else out
    _attend[(t, hkv, splits)](
        q, k, v, ks, vs, blocks, table, seq, positions, gate, out, part, lse, q.stride(0), q.stride(1),
        gate.stride(0), gate.stride(1), blocks.stride(0), table.stride(0), out.stride(0), out.stride(1),
        values.stride(0), values.stride(2), scales.stride(0) if q8 else 0, scales.stride(2) if q8 else 0,
        1.4426950408889634 / math.sqrt(d), t, hkv, g, max(16, triton.next_power_of_2(g)), d, page, ratio,
        blocks.shape[1], tokens, splits, q8, gated, num_warps=4)
    if splits > 1:
        _merge[(t, hq)](part, lse, gate, out, gate.stride(0), gate.stride(1), out.stride(0), out.stride(1), t, hq, d,
                        splits, gated)
    return out
