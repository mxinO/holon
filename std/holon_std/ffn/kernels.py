"""Op contract std.ffn owns. Its oracle is in `reference.py`; kernels come from kernel plugins.

- `silu_mul@1`: instance `(gate_up [T, 2*inter]) -> silu(gate) * up [T, inter]`, gate first; with the fact
  `glu_limit` L > 0, `silu(min(gate, L)) · clamp(up, −L, L)` (docs/dev/v1-glm.md D6; given only when set). Facts: inter,
  dtype[, glu_limit].
- `sigmoid_gate@1`: instance `(y [T, hidden], x [T, hidden], w [hidden]) -> y`: `y[t] · σ(x[t] · w)` written into
  `y` (a gated shared expert's per-token gate, `std.ffn.gated_swiglu@1` under the option `ffn.shared_gate=fused`):
  the dot from f32 sums rounded once to `dtype`, σ in f32 of that rounded to `dtype`, the product in f32 rounded to
  `dtype` — the roundings of the composition `y * sigmoid(linear(x, w))`, the dot's order the kernel's (bounded).
  `y`, `x` and `w` of `dtype` and contiguous. Facts: hidden, dtype.
"""
from __future__ import annotations

SILU_MUL, SIGMOID_GATE = "silu_mul@1", "sigmoid_gate@1"
