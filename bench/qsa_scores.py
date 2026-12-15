"""D9 (ii)'s speed gate (docs/dev/v1-draft-start.md): `kernels.qsa_triton`'s unweighted block scores (`scores()`
alone, not the top-k) against the kernel as of main at 35d23ccf, frozen below, in one process: a 65,536-block table
(262,144 tokens; QSA's indexer, 4 heads of 128, 4-token blocks), the last 512 and 4,096 positions of one sequence as
float32 queries (a long step's), and a decode-like batch, 32 rows from 32 sequences (`32/32`: rows from that many
sequences in turn, so every group of four rows mixes sequences: the branch D9 (ii) changed). The two kernels are
interleaved (their order alternating), each timed alone by CUDA events, the median of --runs; the head's outputs
checked bit-equal to the frozen kernel's once per cell. The gate: the head's speed at least 0.99 of the frozen
kernel's in every cell (on sm_86 and sm_120). Not a cell: 512 rows alternating between 2 sequences (every group mixed,
no serving step's shape: a step keeps a sequence's rows together) measures 0.95 on sm_86 and sm_120.

    python bench/qsa_scores.py [--rows 512,4096,32/32] [--runs 25] [--json out.json]
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import statistics

import torch
import triton
import triton.language as tl
from holon_plugins.kernels.qsa_triton import kernel as head

PAGE, RATIO, HI, DK, BLOCKS = 16, 4, 4, 128, 65536

# -- the score kernel as of 35d23ccf (plugins/holon_plugins/kernels/qsa_triton/kernel.py), frozen: not to be edited --
SCORE_BLOCKS, SCORE_CHUNK, SCORE_QUERIES, FEW_QUERIES, FEW_BLOCKS, ONE_BLOCKS = 64, 8, 4, 16, 32, 16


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
def _blocks_of(pos_ptr, t, limit, RATIO: tl.constexpr):
    """Row t's complete blocks, of its positions within `limit` (the table's: a row past it is an error, flagged by
    `_topk`; its scores and choices stay within its row and the table)."""
    return (tl.minimum(tl.load(pos_ptr + t), limit - 1) + 1) // RATIO


@triton.jit
def _key_rows(pooled_ptr, table_ptr, s, b, ok, stride_table, pooled_unit, D: tl.constexpr, PAGE: tl.constexpr,
              RATIO: tl.constexpr):
    """Where sequence s's pooled keys of blocks b are."""
    tok = b.to(tl.int64) * RATIO
    unit = tl.load(table_ptr + tl.maximum(s, 0).to(tl.int64) * stride_table + tok // PAGE, mask=ok,
                   other=0).to(tl.int64)
    return pooled_ptr + unit * pooled_unit + ((tok % PAGE) // RATIO) * D


@triton.jit
def _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t, b0, limit, stride_q, stride_table,
               stride_ws, pooled_unit, scale, H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
               RATIO: tl.constexpr, BB: tl.constexpr, DC: tl.constexpr):
    """Query t's scores of blocks b0 … b0 + BB − 1."""
    b = b0 + tl.arange(0, BB)
    s = tl.load(seq_ptr + t)
    n = _blocks_of(pos_ptr, t, limit, RATIO)
    ok = (b < n) & (s >= 0)
    if b0 < n:
        rowp = _key_rows(pooled_ptr, table_ptr, s, b, ok, stride_table, pooled_unit, D, PAGE, RATIO)
        score = tl.zeros((BB,), tl.float32)
        for h0 in tl.static_range(0, H, 4):
            score += _relu_dots(rowp, q_ptr + t * stride_q, h0, ok, H, D, DC)
        tl.store(ws_ptr + t * stride_ws + b, score * scale, mask=ok)


@triton.jit
def _blocks_seen(seq_ptr, pos_ptr, t, rows, s, limit, RATIO: tl.constexpr):
    """Row t's complete blocks if it is a query of sequence s, else 0 (padding, past the call's rows)."""
    mine = (t < rows) & (tl.load(seq_ptr + t, mask=t < rows, other=-1) == s)
    return tl.where(mine, (tl.minimum(tl.load(pos_ptr + t, mask=mine, other=0), limit - 1) + 1) // RATIO, 0)


@triton.jit(do_not_specialize=("rows", "limit"))
def _score(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, rows, limit, stride_q, stride_table, stride_ws,
           pooled_unit, scale, H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, RATIO: tl.constexpr,
           BB: tl.constexpr, DC: tl.constexpr, QUERIES: tl.constexpr):
    """Scores of BB complete blocks for queries t0 … t0 + QUERIES − 1 (1 or 4): Σ_h relu(⟨q_h, k_b⟩) / √D, float32
    products and sums. When four hold at least two rows of the call and every one is of t0's sequence, padding or past
    the call's rows, the sequence's queries share each key chunk's load; any other four are scored one by one. A
    (query, block)'s score takes the same steps either way: the same bits."""
    t0 = tl.program_id(0).to(tl.int64) * QUERIES
    b0 = tl.program_id(1) * BB
    if QUERIES == 1:
        _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t0, b0, limit, stride_q, stride_table,
                   stride_ws, pooled_unit, scale, H, D, PAGE, RATIO, BB, DC)
        return
    s = tl.load(seq_ptr + t0)
    same = (s >= 0) & (t0 + 1 < rows)
    for j in tl.static_range(1, 4):
        sj = tl.load(seq_ptr + t0 + j, mask=t0 + j < rows, other=-1)
        same &= (sj == s) | (sj < 0)
    if same:
        n0 = _blocks_seen(seq_ptr, pos_ptr, t0, rows, s, limit, RATIO)
        n1 = _blocks_seen(seq_ptr, pos_ptr, t0 + 1, rows, s, limit, RATIO)
        n2 = _blocks_seen(seq_ptr, pos_ptr, t0 + 2, rows, s, limit, RATIO)
        n3 = _blocks_seen(seq_ptr, pos_ptr, t0 + 3, rows, s, limit, RATIO)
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
    else:
        for j in tl.static_range(4):
            if t0 + j < rows:
                _score_one(q_ptr, pooled_ptr, table_ptr, seq_ptr, pos_ptr, ws_ptr, t0 + j, b0, limit, stride_q,
                           stride_table, stride_ws, pooled_unit, scale, H, D, PAGE, RATIO, BB, DC)


def main_scores(q, pooled, table, seq, positions, ratio: int, ws: torch.Tensor) -> None:
    t, heads, d = q.shape
    page = pooled.shape[1] * ratio
    queries, tile = (1, ONE_BLOCKS if t == 1 else FEW_BLOCKS) if t <= FEW_QUERIES else (SCORE_QUERIES, SCORE_BLOCKS)
    _score[(triton.cdiv(t, queries), triton.cdiv(ws.shape[1], tile))](
        q, pooled, table, seq, positions, ws, t, table.shape[1] * page, q.stride(0), table.stride(0), ws.stride(0),
        pooled.stride(0), 1.0 / math.sqrt(d), heads, d, page, ratio, tile, SCORE_CHUNK, queries, num_warps=1)
# -- end of the frozen kernel --


def timed(fn) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="512,4096,32/32", help="query rows, each [/sequences] (comma-separated)")
    ap.add_argument("--runs", type=int, default=25, help="timed runs of each kernel per row count (>= 20)")
    ap.add_argument("--json", default=None, help="write the cells here")
    args = ap.parse_args()
    g = torch.Generator("cuda").manual_seed(0)
    pages = BLOCKS * RATIO // PAGE
    row = torch.randperm(pages + 7, generator=g, device="cuda")[:pages].int()
    pooled = torch.randn(pages + 7, PAGE // RATIO, DK, generator=g, device="cuda")
    cells = []
    for spec in args.rows.split(","):
        t, n = (int(x) for x in (spec + "/1").split("/")[:2])
        table = row.view(1, pages).repeat(n, 1)                     # (each sequence at the same table and reach)
        q = torch.randn(t, HI, DK, generator=g, device="cuda").bfloat16().float()   # a long step's float32 copy
        seq = (torch.arange(t, device="cuda") % n).int()
        pos = torch.arange(BLOCKS * RATIO - t, BLOCKS * RATIO, device="cuda")
        ws = {k: torch.full((t, BLOCKS), float("nan"), device="cuda") for k in ("head", "main")}
        inputs = q, pooled, table, seq, pos, RATIO
        run = {"head": functools.partial(head.scores, *inputs, ws["head"]),
               "main": functools.partial(main_scores, *inputs, ws["main"])}
        for fn in run.values():                                                         # compile, warm
            fn()
        bits = torch.equal(ws["head"].view(torch.int32), ws["main"].view(torch.int32))
        ms = {k: [] for k in run}
        for i in range(args.runs):
            for k in (("head", "main") if i % 2 else ("main", "head")):
                ms[k].append(timed(run[k]))
        med = {k: statistics.median(v) for k, v in ms.items()}
        cell = {"rows": t, "seqs": n, "blocks": BLOCKS, "head_ms": med["head"], "main_ms": med["main"],
                "speed": med["main"] / med["head"], "bits_equal": bits, "runs": ms}
        cells.append(cell)
        print(f"T {t} ({n} seqs): head {med['head']:.3f} ms, main {med['main']:.3f} ms, speed {cell['speed']:.4f}, "
              f"bits {'equal' if bits else 'DIFFER'}", flush=True)
    sm = "{}{}".format(*torch.cuda.get_device_capability())
    record = {"gpu": torch.cuda.get_device_name(), "sm": sm, "cells": cells,
              "pass": all(c["speed"] >= 0.99 and c["bits_equal"] for c in cells)}
    print("gate", "pass" if record["pass"] else "FAIL")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()
