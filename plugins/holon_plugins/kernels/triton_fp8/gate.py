"""`sigmoid_gate@1` (op contract: std.ffn): `y[t] · σ(x[t] · w)` into `y`, one program per row: the dot's f32 sums in
a fixed order (`BH`-wide steps, then the block's tree), rounded once to y's dtype; σ in f32 with IEEE division and
libdevice's `expf` (as torch's sigmoid), rounded; the product in f32, rounded. A gated shared expert's gate at a decode
row was a cuBLAS split-K GEMM, its reduce, a sigmoid and a product: four launches, ≈ 10 µs on an RTX 5080."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BH = 2048                       # the dot's step and the product's: one step at hidden ≤ 2048


@triton.jit
def _gate(y, x, w, H: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BH], dtype=tl.float32)
    for h0 in range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        xv = tl.load(x + t * H + h, mask=h < H, other=0).to(tl.float32)
        wv = tl.load(w + h, mask=h < H, other=0).to(tl.float32)
        acc += xv * wv
    logit = tl.sum(acc, axis=0).to(y.dtype.element_ty).to(tl.float32)
    g = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-logit)).to(y.dtype.element_ty).to(tl.float32)
    for h0 in range(0, H, BH):
        h = h0 + tl.arange(0, BH)
        v = tl.load(y + t * H + h, mask=h < H, other=0).to(tl.float32)
        tl.store(y + t * H + h, (v * g).to(y.dtype.element_ty), mask=h < H)


def sigmoid_gate(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    t, h = y.shape
    if x.shape != (t, h) or w.shape != (h,) or not (y.is_contiguous() and x.is_contiguous() and w.is_contiguous()):
        raise ValueError(f"sigmoid_gate: y {tuple(y.shape)}, x {tuple(x.shape)}, w {tuple(w.shape)}: [T, H], [T, H], "
                         "[H], contiguous")
    if t:
        _gate[(t,)](y, x, w, h, min(BH, triton.next_power_of_2(h)), num_warps=4)
    return y
