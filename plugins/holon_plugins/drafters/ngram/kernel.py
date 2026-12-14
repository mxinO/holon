"""The lookup's search on CUDA (`NGramDrafter._lookup`), one launch where the torch ops were a [R, L, n_max] gather and
compare: per row, the position b whose preceding tokens agree longest with the row's last ones (each counted to
n_max, only b below the row's length), as agreement · L + b, the largest of the row (the latest among equals); the
torch path's value exactly (tested). Rows are read in place in the history by slot, each only to its length.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024                       # positions per program


@triton.jit
def _longest(hist, slots, length, best, stride, span, M: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    n = tl.load(length + r)
    b = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(1) * BLOCK >= n:
        return
    row = hist + tl.load(slots + r).to(tl.int64) * stride
    alive = b < n
    agree = tl.zeros([BLOCK], dtype=tl.int64)
    for j in tl.static_range(M):
        end = n - 1 - j
        t = tl.load(row + tl.maximum(end, 0))
        x = tl.load(row + tl.maximum(b - 1 - j, 0), mask=alive, other=0)
        alive = alive & (b - 1 - j >= 0) & (end >= 0) & (x == t)
        agree += alive.to(tl.int64)
    score = tl.where(b < n, agree * span + b, -1)
    tl.atomic_max(best + r, tl.max(score, 0))


def longest(hist: torch.Tensor, slots: torch.Tensor, length: torch.Tensor, m_max: int) -> torch.Tensor:
    """Per row `hist[slots[r]]` of the history [S, L] (int64, contiguous rows) with `length[r]` tokens: agreement · L
    + b of the best b ([R])."""
    r, span = slots.numel(), hist.shape[1]
    best = torch.full((r,), -1, dtype=torch.int64, device=hist.device)
    _longest[(r, triton.cdiv(span, BLOCK))](hist, slots, length, best, hist.stride(0), span, M=m_max, BLOCK=BLOCK)
    return best
