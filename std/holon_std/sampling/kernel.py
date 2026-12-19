"""The sampler's row scan on CUDA (docs/dev/v1-sampling-scan.md D1): `cumsum(q)` [R, V] fp32 in two launches — each
tile's sum, then each tile's prefix (the row's earlier tile sums, one fixed-order sum) plus its own cumulative sum. The
tiling and the warps are constants and R only sets the grid, so a row's sums are the same bits alone, in any chunk and
run to run; torch scans a lone row with CUB's look-back, whose fp32 order follows the CTAs' timing, and two rows or
more with a kernel of one CTA a row (≈ 0.4 ms at 248K columns)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BT = 2048                          # columns a tile
WARPS = 4                          # each launch's warps (they shape the reduction trees: fixed)


@triton.jit
def _tile_sums(q, sums, V, NT, BT: tl.constexpr):
    r, j = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i = j * BT + tl.arange(0, BT)
    tl.store(sums + r * NT + j, tl.sum(tl.load(q + r * V + i, mask=i < V, other=0.0), 0))


@triton.jit
def _scan(q, sums, c, V, NT, BT: tl.constexpr, NTP: tl.constexpr):
    r, j = tl.program_id(0).to(tl.int64), tl.program_id(1)
    k = tl.arange(0, NTP)
    s = tl.load(sums + r * NT + k, mask=k < NT, other=0.0)
    before = tl.sum(tl.where(k < j, s, 0.0), 0)            # (a where, not a product: a later NaN stays there)
    i = j * BT + tl.arange(0, BT)
    x = tl.load(q + r * V + i, mask=i < V, other=0.0)
    tl.store(c + r * V + i, tl.cumsum(x, 0) + before, mask=i < V)


@triton.jit
def _search(q, c, u, first, last, V, NT, BT: tl.constexpr):
    """Per tile: its first index with mass whose c exceeds u · c[V − 1] (else V), and its last index with mass (else
    −1)."""
    r, j = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i = j * BT + tl.arange(0, BT)
    mass = tl.load(q + r * V + i, mask=i < V, other=0.0) > 0
    hit = (tl.load(c + r * V + i, mask=i < V, other=0.0) > tl.load(u + r) * tl.load(c + r * V + V - 1)) & mass
    tl.store(first + r * NT + j, tl.min(tl.where(hit, i, V), 0))
    tl.store(last + r * NT + j, tl.max(tl.where(mass, i, -1), 0))


@triton.jit
def _pick(first, last, out, V, NT, NTP: tl.constexpr):
    r, k = tl.program_id(0).to(tl.int64), tl.arange(0, NTP)
    f = tl.min(tl.load(first + r * NT + k, mask=k < NT, other=V), 0)
    m = tl.max(tl.load(last + r * NT + k, mask=k < NT, other=-1), 0)
    tl.store(out + r, tl.where(f < V, f, tl.where(m >= 0, m, V - 1)))


def cumsum(q: torch.Tensor) -> torch.Tensor:
    """`q.cumsum(-1)` for q [R, V] fp32 contiguous and 16-byte aligned (Triton specializes the loads on alignment, so
    a misaligned view could compile another variant and other bits), each row's bits independent of R."""
    if q.dim() != 2 or q.dtype != torch.float32 or not q.is_contiguous() or q.data_ptr() % 16:
        raise ValueError(f"std.sampling cumsum: q must be [R, V] float32, contiguous and 16-byte aligned, not "
                         f"{tuple(q.shape)} {q.dtype}, data_ptr % 16 = {q.data_ptr() % 16}")
    r, v = q.shape
    c = torch.empty_like(q)
    if r and v:
        nt = triton.cdiv(v, BT)
        sums = torch.empty(r, nt, dtype=torch.float32, device=q.device)
        _tile_sums[(r, nt)](q, sums, v, nt, BT, num_warps=WARPS)
        _scan[(r, nt)](q, sums, c, v, nt, BT, triton.next_power_of_2(nt), num_warps=WARPS)
    return c


def draw(q: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """`sampler.draw(q, u, cumsum)` (the same tokens) in four launches: the scan, then each tile's first hit and last
    index with mass, then each row's pick, where torch's compares, flip and reductions over [R, V] took a dozen."""
    if u.dtype != torch.float32 or not u.is_contiguous() or u.shape != q.shape[:1] or u.data_ptr() % 16:
        raise ValueError(f"std.sampling draw: u must be [R] float32, contiguous and 16-byte aligned (as q), not "
                         f"{tuple(u.shape)} {u.dtype}, data_ptr % 16 = {u.data_ptr() % 16}")
    c = cumsum(q)
    r, v = q.shape
    out = torch.empty(r, dtype=torch.int64, device=q.device)
    if r and v:
        nt = triton.cdiv(v, BT)
        first, last = (torch.empty(r, nt, dtype=torch.int32, device=q.device) for _ in range(2))   # (aligned)
        _search[(r, nt)](q, c, u, first, last, v, nt, BT, num_warps=WARPS)
        _pick[(r,)](first, last, out, v, nt, triton.next_power_of_2(nt), num_warps=WARPS)
    return out
