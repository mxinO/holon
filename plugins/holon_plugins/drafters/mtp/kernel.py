"""The MTP drafter's per-step glue on CUDA (`MTPDrafter.run`), each a launch or two where the torch ops it replaces
were a dozen, bitwise theirs (tested): the same copies, casts and products, and the first maximum.

- `pair`: each step token's predecessor hidden — inside its row the previous token's, cast to the head's dtype; a
  row's first token the slot's carried hidden times (it is that position's predecessor and the row does not start the
  sequence), cast. A token's row is the one holding it (a zero-token row pairs nothing).
- `commit`: per row, the slot's carried hidden and position ← the row's last committed token's (a verify row: its
  first plus its accepted drafts; else its last).
- `argmax`: per row of logits the index of the first maximum (NaN above any number, as `torch.argmax`), into
  `out` and `drafts[rows, column]`, in two launches (blocks, then rows); over a draft vocabulary's head, the index
  mapped through its ids (`ids[best]`).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BT, BW, BR = 4, 1024, 64           # pair / commit: tokens and columns per program, rows searched per step
BV = 8192                          # argmax: logits per block program


@triton.jit
def _pair(hn, prev, carry, carry_at, positions, qs, slots, T, W, R, BT: tl.constexpr, BW: tl.constexpr,
          BR: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    w = tl.program_id(1) * BW + tl.arange(0, BW)
    t_ok, w_ok = t < T, w < W
    row = tl.zeros([BT], dtype=tl.int32)
    for r0 in range(0, R, BR):                             # rows ending at or before t precede it
        r = r0 + tl.arange(0, BR)
        ends = tl.load(qs + 1 + r, mask=r < R, other=2147483647)
        row += tl.sum((ends[None, :] <= t[:, None]).to(tl.int32), 1)
    live = t_ok & (row < R)
    row = tl.where(live, row, 0)
    first = live & (tl.load(qs + row, mask=live, other=-1) == t)
    slot = tl.load(slots + row, mask=first, other=0).to(tl.int64)
    start = tl.load(positions + t, mask=first, other=0)
    keep = first & (tl.load(carry_at + slot, mask=first, other=-1) == start - 1) & (start > 0)
    tok = t[:, None].to(tl.int64)
    inner = (t_ok & ~first & (t > 0))[:, None] & w_ok[None, :]
    v = tl.load(hn + (tok - 1) * W + w[None, :], mask=inner, other=0.0)
    c = tl.load(carry + slot[:, None] * W + w[None, :], mask=first[:, None] & w_ok[None, :], other=0.0)
    c = c * keep.to(c.dtype)[:, None]
    y = tl.where(first[:, None], c.to(prev.dtype.element_ty), v.to(prev.dtype.element_ty))
    tl.store(prev + tok * W + w[None, :], y, mask=((t_ok & (t > 0)) | first)[:, None] & w_ok[None, :])


@triton.jit
def _commit(hn, carry, carry_at, positions, qs, slots, accept, W, BW: tl.constexpr, VERIFY: tl.constexpr):
    r = tl.program_id(0)
    w = tl.program_id(1) * BW + tl.arange(0, BW)
    slot = tl.load(slots + r).to(tl.int64)
    if VERIFY:
        last = tl.load(qs + r) + tl.load(accept + slot)
    else:
        last = tl.load(qs + r + 1) - 1
    last = last.to(tl.int64)
    tl.store(carry + slot * W + w, tl.load(hn + last * W + w, mask=w < W), mask=w < W)
    if tl.program_id(1) == 0:
        tl.store(carry_at + slot, tl.load(positions + last))


@triton.jit
def _first_max(x, at, ok):
    """(the maximum, the least `at` holding it) of x where ok; a NaN above any number."""
    nan = (x != x) & ok
    big = 2147483647
    m = tl.max(tl.where(ok & ~nan, x, float("-inf")), 0)
    first = tl.min(tl.where(ok & ~nan & (x == m), at, big), 0)
    has_nan = tl.max(nan.to(tl.int32), 0) > 0
    return tl.where(has_nan, float("nan"), m), tl.where(has_nan, tl.min(tl.where(nan, at, big), 0), first)


@triton.jit
def _block_max(logits, vals, idx, V, NB, BV: tl.constexpr):
    r, b = tl.program_id(0), tl.program_id(1)
    i = b * BV + tl.arange(0, BV)
    x = tl.load(logits + r.to(tl.int64) * V + i, mask=i < V, other=float("-inf")).to(tl.float32)
    m, at = _first_max(x, i, i < V)
    tl.store(vals + r * NB + b, m)
    tl.store(idx + r * NB + b, at)


@triton.jit
def _row_max(vals, idx, out, drafts, rows, column, stride_d, ids, NB, NBP: tl.constexpr, MAP: tl.constexpr):
    r = tl.program_id(0)
    b = tl.arange(0, NBP)
    ok = b < NB
    x = tl.load(vals + r * NB + b, mask=ok, other=float("-inf"))
    at = tl.load(idx + r * NB + b, mask=ok, other=2147483647)
    _, best = _first_max(x, at, ok)                        # blocks in index order: the first block's first maximum
    best = best.to(tl.int64)
    if MAP:                                                # a draft vocabulary's head: its row's token
        best = tl.load(ids + best)
    tl.store(out + r, best)
    tl.store(drafts + tl.load(rows + r).to(tl.int64) * stride_d + column, best.to(drafts.dtype.element_ty))


def pair(hn: torch.Tensor, prev: torch.Tensor, carry: torch.Tensor, carry_at: torch.Tensor, positions: torch.Tensor,
         query_start: torch.Tensor, slots: torch.Tensor) -> None:
    """prev [T, W] ← each token's predecessor (hn [T, W], carry [slots', W] contiguous; rows by query_start)."""
    t, w = hn.shape
    if not (hn.is_contiguous() and prev.is_contiguous() and carry.is_contiguous() and carry.shape[1] == w):
        raise ValueError("drafters.mtp pair: hn, prev and carry need contiguous rows of one width")
    if t and len(slots):
        _pair[(triton.cdiv(t, BT), triton.cdiv(w, BW))](hn, prev, carry, carry_at, positions, query_start, slots, t,
                                                        w, len(slots), BT, BW, BR, num_warps=4)


def commit(hn: torch.Tensor, carry: torch.Tensor, carry_at: torch.Tensor, positions: torch.Tensor,
           query_start: torch.Tensor, slots: torch.Tensor, accept: torch.Tensor | None) -> None:
    """carry[slots], carry_at[slots] ← each row's last committed token's hidden and position (`accept`: a verify
    step's accepted drafts per slot; None: each row's last token)."""
    w = hn.shape[1]
    if not (hn.is_contiguous() and carry.is_contiguous() and carry.shape[1] == w):
        raise ValueError("drafters.mtp commit: hn and carry need contiguous rows of one width")
    if len(slots):
        _commit[(len(slots), triton.cdiv(w, BW))](hn, carry, carry_at, positions, query_start, slots,
                                                   slots if accept is None else accept, w, BW, accept is not None,
                                                   num_warps=4)


def argmax(logits: torch.Tensor, drafts: torch.Tensor, rows: torch.Tensor, column: int,
           ids: torch.Tensor | None = None) -> torch.Tensor:
    """`logits.argmax(-1)` [R] (int64) for logits [R, V] (contiguous), or `ids[logits.argmax(-1)]` with `ids` [V]
    (int64), also stored at drafts[rows, column]."""
    r, v = logits.shape
    if not logits.is_contiguous():
        raise ValueError("drafters.mtp argmax: logits need contiguous rows")
    out = torch.empty(r, dtype=torch.int64, device=logits.device)
    if r:
        nb = triton.cdiv(v, BV)
        vals = torch.empty(r, nb, dtype=torch.float32, device=logits.device)
        idx = torch.empty(r, nb, dtype=torch.int32, device=logits.device)
        _block_max[(r, nb)](logits, vals, idx, v, nb, BV, num_warps=8)
        _row_max[(r,)](vals, idx, out, drafts, rows, column, drafts.stride(0), out if ids is None else ids, nb,
                       triton.next_power_of_2(nb), ids is not None, num_warps=1)
    return out
