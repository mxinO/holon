"""Op contracts std.ops owns. Their oracles are in `reference.py`; kernels come from kernel plugins.

- `rmsnorm@1`: instance `(x [..., dim], weight) -> y`, a new tensor: `x` is not modified (the model's head reads the
  trunk's output itself, which a drafter and prompt logprobs read again after it). Facts: dim, eps, offset, dtype.
- `add_rmsnorm@1`: instance `(x, residual, weight) -> (normed, residual + x)`; may update `x` and `residual` in
  place (callers pass tensors they no longer need). Facts as rmsnorm.
- `rope@1`: instance `(q [T, Hq, D], k [T, Hk, D], positions [T]) -> (q, k)`, neox (half-split) rotation of the first
  `rotary_dim` dims; may rotate in place; Hk may be 0 (only q rotated). Facts: head_dim, rotary_dim, theta,
  max_positions, dtype. An instance may name the table it rotates with, `cos_sin`: a shared static buffer
  (`BuildCtx.static(..., shared=True)`: one an engine, the draft head's too; every asker of the named table, the
  instance that fills it and fused kernels that read it alike, asks for it shared)
  [max_positions, rotary_dim] float32 holding, per position p, cos(p · θ_i) for i < rotary_dim / 2, then sin(p · θ_i),
  θ_i = theta^(−2i / rotary_dim) (the reference's angles); fused kernels read it (the unit's `fusion_facts`,
  docs/dev/m07-perf.md D3).
- `qlinear@2`: instance `(x [T, in], parts) -> y [T, out]` with `y = x @ W.T`, `W` the dequantized weight of the
  layout and `parts` its tensors by role, as `QTensor.parts` (`{"blocks": [out, row_bytes] uint8}` for ggml layouts);
  any `T` ≥ 0; `x` of `act_dtype`, `y` of `out_dtype`. Facts: layout (`"<scheme elem>/<layout name>"` as adopted,
  e.g. `"ggml.q4_k/gguf.native"`), in, out, act_dtype, out_dtype, act_quant (`ACT_QUANT`: the lowest activation
  precision the kernel may use, the deployment's `quant.act` plugin option, default `a8`; docs/dev/m06-lowp.md D3).
  An instance may define `prepare(q: QTensor) -> QTensor`, called once by the unit after binding: the weight in the
  layout the instance reads, losslessly, its first part the primary one, without modifying `q` (a tied head reads the
  embedding's parts); the unit keeps only what it returns. Without it the instance reads the parts as adopted.
  A spec may name the activation mode each of its paths computes in, `config["act"]` (path -> mode); with the
  deployment option `chunk_with_decode` > 0 and no drafter (mixed steps: one call's rows take one path) the unit
  refuses, at bind, a spec whose modes differ (docs/dev/m07-perf.md §3.1).
  An instance may define `prepare_input(x) -> handle` (docs/dev/m07-perf.md D6): `x` made ready for several calls on it
  (e.g. its activations quantized once), as a provider-opaque handle whose attribute `x` is `x`. Every call of an
  instance that defines it accepts such a handle in place of `x`, and reads what it prepared only when the handle
  is its own provider's, made for this call's path, layout, activation mode and shape, and not overwritten since (a
  host-side generation: any later `prepare_input` into the same buffer bumps it); otherwise it starts from `x`. The
  caller drops the handle after its consumers. An instance without it is called with `x`.
  A spec whose `config["fused"]` lists `qlinear_glu@1` has such a kernel from its provider for the same facts (plus
  `glu`): a merged gate/up binds it (docs/dev/m07-perf.md D6).
- `qlinear_glu@1`: instance `(x [T, in], parts) -> y [T, out / 2] | None` with `y = silu(x @ Wg.T) · (x @ Wu.T)`
  (`glu` "swiglu"), `W` = [Wg; Wu] the merged gate/up weight (`out` rows: gate's, then up's), from f32 sums rounded
  once to `out_dtype`; None for a call it does not fuse (the caller composes `qlinear@2` and its activation). It
  reads the parts the site's `qlinear@2` kernel prepared. Facts: `qlinear@2`'s and glu. Bounded: the composition
  rounds both halves to `out_dtype` first (docs/dev/m07-perf.md D6).
- `qembedding@1`: instance `(ids [T] int64, blocks [vocab, row_bytes] uint8) -> [T, hidden]`: rows of the
  dequantized table, of `dtype`. Facts: layout, vocab, hidden, dtype.
- `linear_rows@1`: instance `(x [T, in], weight [out, in]) -> y [T, out]` with `y = x @ weight.T` for a dense weight
  and a few rows (2 ≤ T ≤ `ROWS_MAX`: a verify pass's), `x`, `weight` and `y` of `dtype`, from float32 sums rounded
  once, in a fixed order (deterministic). Facts: in, out, dtype (a provider may serve only some, e.g. narrow
  outputs). Where an instance is bound, a dense `linear` unit
  without bias calls it for such rows (cuBLAS runs a 4-row GEMM of a GDN layer's a/b projection in ≈ 15 µs, its
  one-row GEMV in ≈ 3; FN §23.8).
Kernel instances are stateless across steps and safe to call inside CUDA graphs.
"""
from __future__ import annotations

RMSNORM, ADD_RMSNORM, ROPE = "rmsnorm@1", "add_rmsnorm@1", "rope@1"
QLINEAR, QLINEAR_GLU, QEMBEDDING = "qlinear@2", "qlinear_glu@1", "qembedding@1"
LINEAR_ROWS, ROWS_MAX = "linear_rows@1", 16
ACT_QUANT = ("a4", "a8")            # `act_quant` of quantized weights (`a16` is not offered for them)
