from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch
from holon.api import Paged, Ref, StateSpec
from torch import nn

from . import kernels

LINEAR = "std.ops.linear@1"


@dataclasses.dataclass(eq=False)
class AttnMeta:
    """One step's attention metadata for every layer of the group: the kernel this step uses and its plan, and
    (from `prepare_device` on) where this step's keys and values go: page unit and offset per token."""

    kernel: Any
    handle: Any
    pages: Any
    write_unit: torch.Tensor | None = None
    write_off: torch.Tensor | None = None

    @property
    def graph_key(self) -> Any:
        """Hashable if this step's attention may be replayed from a captured graph, else None."""
        key = getattr(self.kernel, "graph_key", None)
        return None if key is None else key(self.handle)


class Planner:
    """Owns this group's kernel instances; a step is all prefill chunks, all decode rows, all verify rows of one
    width, or (`BatchPlan.n_decode` > 0) decode rows then prefill chunks: a mixed step (docs/dev/m07-perf.md §3.1). Its
    decode rows go through the prefill kernel when that kernel's spec has the `serves_decode_rows` prop (it serves
    them as well as the decode kernel, e.g. by splitting their KV), else through the decode kernel and the chunks
    through the prefill kernel, as two calls."""

    mixes_row_kinds = True

    def __init__(self, prefill: Any, decode: Any, verify: Any, needs_host_lens: bool, prefill_mixes: bool) -> None:
        self.prefill, self.decode, self.verify = prefill, decode, verify
        # Decode steps plan from host lengths (e.g. FlashInfer), so a request whose length is only known on the
        # device (an uncommitted verify row) must sit them out; the core reads this (design §7.3).
        self.needs_host_lens = needs_host_lens
        self.prefill_mixes = prefill_mixes

    def plan_bounds(self, batch, pages) -> AttnMeta:
        n_query, n_logits, n = batch.plan.n_query, batch.plan.n_logits, batch.plan.n_decode
        if n and not self.prefill_mixes:
            decode, chunks = (_rows(batch, pages, a, b) for a, b in ((0, n), (n, len(n_query))))
            kernel = _Split(n, self.decode, self.prefill)
            return AttnMeta(kernel, (self.decode.plan(*decode), self.prefill.plan(*chunks)), pages)
        if n:
            kernel = self.prefill
        elif (n_query == 1).all():
            kernel = self.decode
        elif (n_logits == n_query).all() and (n_query == n_query[0]).all():
            kernel = self.verify
        else:
            kernel = self.prefill
        return AttnMeta(kernel, kernel.plan(batch, pages), pages)

    def prepare_device(self, meta: AttnMeta, ctx) -> None:
        pages = meta.pages                                       # once per step, not per layer
        meta.write_unit, meta.write_off = pages.write_index // pages.page, pages.write_index % pages.page
        prepare = getattr(meta.kernel, "prepare", None)          # in-graph part of a kernel's plan (optional)
        if prepare is not None:
            prepare(meta.handle)


@dataclasses.dataclass(frozen=True)
class _Split:
    """A mixed step's attention as two calls: its `n` decode rows (one token each, first) by the decode kernel, the
    prefill chunks after them by the prefill kernel. Eager only (no `graph_key`)."""

    n: int
    decode: Any
    prefill: Any

    def prepare(self, handle) -> None:
        for kernel, h in zip((self.decode, self.prefill), handle, strict=True):
            if (prepare := getattr(kernel, "prepare", None)) is not None:
                prepare(h)

    def run(self, q: torch.Tensor, kv, handle) -> torch.Tensor:
        return torch.cat([self.decode.run(q[:self.n], kv, handle[0]), self.prefill.run(q[self.n:], kv, handle[1])])


def _rows(batch, pages, lo: int, hi: int) -> tuple[Any, Any]:
    """Rows lo … hi-1 of a step as a batch and pages of their own (a mixed step's slices; host plan, device views):
    what attention kernels plan and run from. Host tokens, the shape key, publishes and the logits indices stay the
    step's — no attention kernel reads them."""
    plan, dev = batch.plan, batch.dev
    qs = np.concatenate([[0], np.cumsum(plan.n_query)])
    t0, t1 = int(qs[lo]), int(qs[hi])
    sub = dataclasses.replace(plan, slots=plan.slots[lo:hi], n_query=plan.n_query[lo:hi],
                              n_logits=plan.n_logits[lo:hi], start_upper=plan.start_upper[lo:hi],
                              token_src=plan.token_src[lo:hi], n_decode=0)
    sub_dev = dataclasses.replace(dev, input_ids=dev.input_ids[t0:t1], positions=dev.positions[t0:t1],
                                  query_start=dev.query_start[lo:hi + 1] - t0, slots=dev.slots[lo:hi])
    return (type(batch)(sub, sub_dev),
            dataclasses.replace(pages, lens=pages.lens[lo:hi], write_index=pages.write_index[t0:t1]))


class GQA(nn.Module):
    """Grouped-query attention with optional per-head q/k norm. Rope and norms are injected units.

    `output_gate="sigmoid"`: `q_proj` also emits a gate, interleaved per head (each head's `head_dim` queries, then its
    `head_dim` gate values), and the attention output is multiplied by `sigmoid(gate)` before `o_proj`; with
    `gate_proj=True` the gate is a projection of its own, `gate_proj` (hidden → heads · head_dim), and `q_proj` emits
    queries only (docs/dev/v1-muse-glimmer.md D3). `rope=None`: no rotation (NoPE).

    `qk_rows="interleaved"`: the checkpoint holds each q and k head's rows in llama.cpp's converted order (its HF → GGUF
    rope permutation); `finalize_weights` restores HF's order (the q/k norm weights' too) through the linear units'
    `permute_rows` (D4), so the neox rotation applies — a unit that cannot gather its rows fails the build.

    With engine state bound, keys and values live in a paged pool shared by all layers of this mixer, one pool
    segment per layer — [layers, units, 2 (k/v), kv_heads, page, head_dim] (HND, the layout every selected
    attention kernel must read) — so each layer's slice is contiguous for kernels. In a model-only build (no
    state) it attends over each whole sequence with the `attention.causal@1` kernel.

    `causal=False` (a row's new tokens see each other both ways) and `window` W > 0 (sliding-window attention) reach
    every attention kernel it selects as facts (kernels.py). `write_kv` writes a step's keys and values without
    attending (a drafter's context). `state` names its `StateSpec` (default `"kv"`): two GQA Refs of one model, e.g.
    sliding and full layers, are two owners and each declares its own (D2).

    With engine state, the q/k norms, the rotation and the KV write run as one `attention.qk_rope_kv@1` kernel on every
    step (docs/dev/m07-perf.md D3) when the norm and rope units answer `fusion_facts()` and the KV writer's spec offers
    it
    (`config["fused"]`); otherwise, and in a model-only build, as the units' composition.

    **The surface a composing unit may use** (e.g. `std.mixers.qsa@1`, which holds a GQA built by Ref and attends with
    kernels of its own; stable within a major): `heads`, `kv_heads`, `head_dim`; `o_proj` (the output projection
    unit); the `state` knob (a composing unit that reads the KV by its spec's name refuses another); `kv_layer()`
    (this layer's pages, engine builds); `kv_view(units)` (units of this layer's page bytes [U, bytes] uint8, e.g.
    another pool's, in its layout); `project(x, ctx)` → (q [T, heads, D] normed and rotated, the
    output gate [T, heads, D] or None, k, v [T, kv_heads, D]); `project_and_write(x, ctx, kv, mirror=None, *,
    unit=None)` → (q, gate), the keys and values written at the step's positions (into pages `unit` [T], default the
    step's write units, at the step's offsets); `write_kv(x, ctx, mirror=None, *, kv=None, unit=None)`. With
    `mirror=True` (a Ref parameter: docs/dev/v1-long-context.md D5) the writes are `kv_write@2` /
    `attention.qk_rope_kv@2` and take `mirror=(kv2, unit2)`. Everything else is private.
    """

    @staticmethod
    def kv_layout(ctx) -> str:
        """The KV layout of the deployment's `kv.format` plugin option (default: the model dtype)."""
        fmt = ctx.options.get("plugins", {}).get("kv.format")
        if fmt not in kernels.FORMATS:
            raise ValueError(f"kv.format {fmt!r}: one of {sorted(f for f in kernels.FORMATS if f)}")
        return kernels.FORMATS[fmt]

    @classmethod
    def state_specs(cls, params: dict, layers: tuple[int, ...], ctx) -> list[StateSpec]:
        page, layout = ctx.options.get("page_size", 16), cls.kv_layout(ctx)
        per_layer = kernels.page_bytes(layout, page, params["kv_heads"], params["head_dim"], ctx.dtype.itemsize)
        return [StateSpec(params.get("state", "kv"), "paged@1", Paged(per_layer * len(layers), page), layers, layout,
                          segments=len(layers))]

    @staticmethod
    def masks(params: dict) -> dict:
        """The `causal` / `window` knobs as attention facts, given only when not default (kernels.py): every attention
        op this mixer selects gets them, so a provider that cannot mask so is never chosen — the build fails instead of
        attending unwindowed."""
        return {k: params[k] for k, default in (("causal", True), ("window", 0)) if params.get(k, default) != default}

    @classmethod
    def planner(cls, params: dict, specs: list[StateSpec], ctx) -> Planner:
        dtype, layout = str(ctx.dtype).removeprefix("torch."), specs[0].layout
        facts = {"heads": params["heads"], "kv_heads": params["kv_heads"], "head_dim": params["head_dim"],
                 "page": specs[0].shape.tokens_per_unit, "q_dtype": dtype, "kv_dtype": kernels.kv_dtype(layout, dtype),
                 "layout": layout, "max_seqs": ctx.options["max_seqs"]} | cls.masks(params)
        if ctx.options.get("planner.device_table"):  # tables written on the device in the step: a composing unit
            facts["device_table"] = True             # plans these kernels itself, with Pages whose host_table is None
        if ctx.options.get("planner.device_lens"):   # lengths only on the device (drafter sub-steps): verify kernel
            verify = ctx.select_kernel(kernels.VERIFY, site=specs[0].group, **facts).impl(ctx, **facts)
            return Planner(verify, verify, verify, needs_host_lens=False, prefill_mixes=False)
        ops = (kernels.PREFILL, kernels.DECODE, kernels.VERIFY)
        chosen = [ctx.select_kernel(op, site=specs[0].group, **facts) for op in ops]
        return Planner(*(spec.impl(ctx, **facts) for spec in chosen),
                       needs_host_lens="needs_host_lens" in chosen[1].props,
                       prefill_mixes="serves_decode_rows" in chosen[0].props)

    def __init__(self, ctx, *, layer: int, hidden: int, heads: int, kv_heads: int, head_dim: int, rope: Ref | None,
                 qk_norm: Ref | None = None, output_gate: str = "none", gate_proj: bool = False, causal: bool = True,
                 window: int = 0, mirror: bool = False, qk_rows: str = "hf", state: str = "kv") -> None:
        super().__init__()
        if output_gate not in ("none", "sigmoid"):
            raise ValueError(f"output_gate {output_gate!r}: expected 'none' or 'sigmoid'")
        if gate_proj and output_gate == "none":
            raise ValueError("gate_proj=True needs output_gate='sigmoid'")
        if qk_rows not in ("hf", "interleaved"):
            raise ValueError(f"qk_rows {qk_rows!r}: expected 'hf' or 'interleaved'")
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.gated = output_gate == "sigmoid" and not gate_proj        # the gate interleaved in q's rows
        self.q_width = heads * head_dim * (2 if self.gated else 1)
        self.q_proj = ctx.unit(Ref(LINEAR, in_features=hidden, out_features=self.q_width))
        self.k_proj = ctx.unit(Ref(LINEAR, in_features=hidden, out_features=kv_heads * head_dim))
        self.v_proj = ctx.unit(Ref(LINEAR, in_features=hidden, out_features=kv_heads * head_dim))
        self.gate_proj = ctx.unit(Ref(LINEAR, in_features=hidden, out_features=heads * head_dim)) if gate_proj else None
        self.o_proj = ctx.unit(Ref(LINEAR, in_features=heads * head_dim, out_features=hidden))
        self.q_norm = ctx.unit(qk_norm, dim=head_dim) if qk_norm else None
        self.k_norm = ctx.unit(qk_norm, dim=head_dim) if qk_norm else None
        self.rope = None if rope is None else ctx.unit(rope, head_dim=head_dim)
        self._qkv: nn.Module | None = None          # q, k and v (and the gate) in one matmul …
        self._qk: nn.Module | None = None           # … or q and k (a quantized v of another type stays apart)
        self._split: list[int] = []                 # the widths of `_qkv`'s output
        self._site, self._state, self._qk_rows = f"std.mixers.gqa[layer={layer}]", state, qk_rows
        bound = ctx.state(state, layer)
        self._kv = None if bound is None else (bound[1], bound[0].layers.index(layer), len(bound[0].layers),
                                                bound[0].shape.tokens_per_unit, ctx.dtype, bound[0].layout)
        self._causal = self._write = self._fused = None
        if bound is not None:
            facts = {"layout": bound[0].layout, "kv_heads": kv_heads, "head_dim": head_dim,
                     "page": bound[0].shape.tokens_per_unit, "dtype": str(ctx.dtype).removeprefix("torch.")}
            write = kernels.KV_WRITE2 if mirror else kernels.KV_WRITE
            spec = ctx.select_kernel(write, site=self._site, **facts)
            self._write = spec.impl(ctx, **facts)
            self._fused = self._fusion(ctx, spec, facts, kernels.QK_ROPE_KV2 if mirror else kernels.QK_ROPE_KV)
        if bound is None:
            facts = {"heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
                     "dtype": str(ctx.dtype).removeprefix("torch.")} | self.masks({"causal": causal, "window": window})
            self._causal = ctx.select_kernel(kernels.CAUSAL, site=self._site, **facts).impl(ctx, **facts)

    def _fusion(self, ctx, write, facts: dict, op: str):
        """The `attention.qk_rope_kv@1` instance (D3), or None: the norm units must answer `fusion_facts()` alike, the
        rope unit too (NoPE has none), and the KV writer's spec `write` must offer the fused kernel."""
        if self.q_norm is None or self.rope is None or kernels.QK_ROPE_KV not in write.config.get("fused", ()):
            return None
        norm, k_norm, rope = (getattr(u, "fusion_facts", lambda: None)() for u in (self.q_norm, self.k_norm, self.rope))
        if norm is None or norm != k_norm or rope is None:
            return None
        facts = facts | {"heads": self.heads, "gated": self.gated} | norm | rope
        return ctx.select_kernel(op, site=self._site, **facts).impl(ctx, **facts)

    def kv_layer(self):
        """This layer's pages as its layout's kernels read them (kernels.py): a tensor, or q8_0's (values, scales); on
        the device (a mapped host pool's alias, a device pool's buffer)."""
        pool, index, n_layers = self._kv[:3]
        units = pool.device_view(torch.uint8, (n_layers, pool.capacity, pool.unit_bytes // n_layers))[index]
        return self.kv_view(units)

    def kv_view(self, units: torch.Tensor):
        """Units of this layer's page bytes, [U, bytes] uint8 (rows contiguous), in its layout: [U, 2, Hkv, page, D] of
        the model dtype or fp8, or q8_0's (values, scales)."""
        _, _, _, page, dtype, layout = self._kv
        shape = (len(units), 2, self.kv_heads, page, self.head_dim)
        if layout == "kv.hnd.q8_0":
            n = 2 * self.kv_heads * page * self.head_dim
            return (units[:, :n].view(torch.int8).view(shape),
                    units[:, n:].view(torch.float16).view(*shape[:-1], self.head_dim // kernels.Q8_BLOCK))
        return units.view(torch.float8_e4m3fn if layout == "kv.hnd.fp8" else dtype).view(shape)

    def finalize_weights(self, ctx) -> None:
        if self._qk_rows == "interleaved":
            self._restore_qk_rows()
        if (merge := getattr(type(self.q_proj), "merge", None)) is not None:
            self._merge(merge)
        for unit in (self.q_proj, self.k_proj) if self._qk_rows == "interleaved" else ():
            if unit.weight is not None and hasattr(unit, "place"):      # gathered, merged by none: placed now
                unit.place()

    def _merge(self, merge) -> None:
        """One matmul for q, k, v where the linears allow (`merge`)."""
        kv = self.kv_heads * self.head_dim
        if self.gate_proj is not None:      # the gate too where its per-tensor parts are q/k/v's, else apart (D3)
            groups = ((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), (self.q_proj, self.k_proj, self.v_proj))
            self._qkv, n = next(((m, len(g)) for g in groups if (m := merge(*g)) is not None), (None, 0))
            self._split = [self.q_width, kv, kv, self.heads * self.head_dim][:n]
        else:
            self._qkv, self._split = merge(self.q_proj, self.k_proj, self.v_proj), [self.q_width, kv, kv]
        self._qk = None if self._qkv is not None else merge(self.q_proj, self.k_proj)

    def _restore_qk_rows(self) -> None:
        """`qk_rows="interleaved"` (D4): llama.cpp's converter gathers each q and k head's rows i · D/2 + j (rope half
        i, pair j) to row 2j + i; the inverse gather restores HF's order before any merge or kernel `prepare` — of q's
        queries (an interleaved gate's rows stay), k, and the q/k norm weights. A linear that cannot gather (no
        `permute_rows`, or a layout it refuses) or a q/k norm without a `weight` fails the build: a skipped gather would
        rotate wrongly, silently."""
        d = self.head_dim
        inverse = torch.arange(d).view(d // 2, 2).t().reshape(-1)
        q = torch.arange(self.q_width).view(self.heads, -1)
        q[:, :d] = q[:, :d][:, inverse]
        k = torch.arange(self.kv_heads * d).view(self.kv_heads, d)[:, inverse]
        for name, index in (("q_proj", q), ("k_proj", k)):
            permute = getattr(getattr(self, name), "permute_rows", None)
            if permute is None or not permute(index.reshape(-1)):
                raise ValueError(f"{self._site}: qk_rows='interleaved' cannot reorder {name}'s rows (its linear unit "
                                 "has no `permute_rows`, or refuses its weight's layout)")
        for name in ("q_norm", "k_norm") if self.q_norm is not None else ():
            weight = getattr(getattr(self, name), "weight", None)
            if not isinstance(weight, torch.Tensor):
                raise ValueError(f"{self._site}: qk_rows='interleaved' cannot reorder {name}'s weight (its unit has "
                                 "no `weight` tensor)")
            weight.copy_(weight[inverse.to(weight.device)])

    def _projections(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """q [T, heads, D] (gated: [T, heads, 2D], each head's queries, then its gate values), k and v [T, kv_heads, D]
        of `x`, before the norms and the rotation, and `gate_proj`'s output [T, heads, D] (else None): views of the
        projections' output."""
        t, prepare = x.shape[0], lambda unit: getattr(unit, "prepare_input", lambda x: x)(x)
        if self._qkv is not None:
            apart = self.gate_proj is not None and len(self._split) == 3
            h = prepare(self._qkv) if apart else x                      # (the gate apart shares the input)
            q, k, v, *g = self._qkv(h).split(self._split, dim=-1)
        elif self._qk is not None:
            h = prepare(self._qk)                                       # one input, two projections (D6)
            q, k = self._qk(h).split([self.q_width, self.kv_heads * self.head_dim], dim=-1)
            v, g = self.v_proj(h), []
        else:
            h = prepare(self.q_proj)
            q, k, v, g = self.q_proj(h), self.k_proj(h), self.v_proj(h), []
        gate = g[0] if g else None if self.gate_proj is None else self.gate_proj(h)
        return (q.reshape(t, self.heads, self.q_width // self.heads), k.reshape(t, self.kv_heads, self.head_dim),
                v.reshape(t, self.kv_heads, self.head_dim), None if gate is None else gate.reshape(t, self.heads, -1))

    def _gate(self, q: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor | None:
        return q[..., self.head_dim:] if self.gated else gate

    def project(self, x: torch.Tensor, ctx) -> tuple[torch.Tensor, ...]:
        """q, the output gate (or None), k and v of `x`, normed and rotated at the step's positions."""
        q, k, v, g = self._projections(x)
        q, gate = q[..., :self.head_dim], self._gate(q, g)
        if self.gated:
            q = q.contiguous()                                   # the norm and rope kernels take dense rows
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, k, ctx.batch.dev.positions)
        return q, gate, k, v

    def project_and_write(self, x: torch.Tensor, ctx, kv, mirror=None, *,
                          unit: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """q normed and rotated and the output gate (or None) of `x`; its keys and values written at the step's
        positions — by the fused kernel (D3), else by the composition and `kv_write@1` — into `kv`'s pages `unit`
        (default the step's write units; e.g. a staging region's, docs/dev/v1-long-context.md D6) and (`mirror`:
        (kv2, unit2), a `mirror=True` build) into `kv2` too."""
        meta, extra = ctx.meta(self._state), () if mirror is None else (mirror,)
        unit = meta.write_unit if unit is None else unit
        if self._fused is None:
            q, gate, k, v = self.project(x, ctx)
            self._write(k, v, kv, unit, meta.write_off, *extra)
            return q, gate
        q, k, v, g = self._projections(x)
        return self._fused(q, k, v, ctx.batch.dev.positions, self.q_norm.weight, self.k_norm.weight, kv,
                           unit, meta.write_off, *extra), self._gate(q, g)

    def write_kv(self, x: torch.Tensor, ctx, mirror=None, *, kv=None, unit: torch.Tensor | None = None) -> None:
        """Write the keys and values of `x` at the step's positions without attending: a drafter's context from
        another model's features (engine builds); into this layer's pages, or `kv`'s pages `unit`."""
        self.project_and_write(x, ctx, self.kv_layer() if kv is None else kv, mirror, unit=unit)

    def forward(self, x: torch.Tensor, ctx) -> torch.Tensor:
        t = x.shape[0]
        if self._kv is None:
            q, gate, k, v = self.project(x, ctx)
            o = self._causal(q, k, v, ctx.batch.dev.query_start)
        else:
            meta, kv = ctx.meta(self._state), self.kv_layer()
            q, gate = self.project_and_write(x, ctx, kv)
            o = meta.kernel.run(q, kv, meta.handle)
        o = o.reshape(t, self.heads, self.head_dim)
        if gate is not None:
            o = o * torch.sigmoid(gate)
        return self.o_proj(o.reshape(t, self.heads * self.head_dim))
