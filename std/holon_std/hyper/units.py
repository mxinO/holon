"""The gated-residual hyper-connection units (docs/dev/v1-flash-next.md D3, D4; op contracts in `kernels.py`).

The trunk's residual R is [T, n·H] float32 (`ModelSpec.residual`): `expand` repeats the inner embedding n times,
every block (`gr_block`) takes and returns it complete, and the model's `norm` is the output mixer (`gr_mix`), which
reads it to [T, H] for `lm_head`.

A block runs `pre` (at the layers `pre_at`: a unit updating R in place, e.g. a model's PLE), then the attention half —
mix, mixer — and the FFN half, whose mix applies the attention half's combine as it reads R (`hc_gr_mix@1`'s pending
combine: one launch less), then the FFN and its own combine, applied before the block returns. So R is complete at
every block boundary: what taps, the drafter and the next block see (`std.hyper`'s contract). The block forwards
`pre`'s state hooks (`BuildCtx.unit_class`): its state is declared by the block (C2, C3)."""
from __future__ import annotations

from typing import Any

import torch
from holon.api import Ref
from torch import nn

from . import kernels

Q8_0 = {"weight_dtype": "q8_0"}         # the mix fact of a mixer holding a Q8_0 weight (`kernels.py`)


class _HC(nn.Module):
    """One gated-residual mixer's weights and kernel instances: `norm` (float32, zero-centred), `down`, `up`, and with
    `inject` the per-stream combine weights; with `fused_down_inject` (docs/dev/v1-qwen4-35b.md D2) `down` and `inject`
    as the checkpoint stores them, one `down_inject` [rank + n, n·H] (down's rows, then inject's), sliced in `mix`.
    A quantized `down`, `up`, `inject` or `down_inject` is held as ggml Q8_0 where a mix kernel reads it so (the fact
    `weight_dtype = "q8_0"`, bound after load), else dequantized at load (`adopt_weights`)."""

    def __init__(self, ctx: Any, *, n: int, hidden: int, rank: int, eps: float, inject: bool, site: str,
                 fused_down_inject: bool = False) -> None:
        super().__init__()
        width, dtype = n * hidden, str(ctx.dtype).removeprefix("torch.")
        weight = lambda *shape: nn.Parameter(torch.empty(*shape, dtype=ctx.dtype), requires_grad=False)  # noqa: E731
        self.rank = rank
        self.norm = nn.Parameter(torch.empty(width, dtype=torch.float32), requires_grad=False)
        self.down = None if fused_down_inject else weight(rank, width)
        self.up = weight(width, rank)
        self.inject = weight(n, width) if inject and not fused_down_inject else None
        if fused_down_inject:
            self.down_inject = weight(rank + n, width)
        facts = {"streams": n, "hidden": hidden, "rank": rank, "eps": eps, "dtype": dtype, "inject": inject}
        self._mix = ctx.select_kernel(kernels.MIX, site=site, **facts).impl(ctx, **facts)
        self._site, self._facts, self._q8 = site, facts, {}         # name -> a Q8_0 weight's scales
        if inject:
            facts = {"streams": n, "hidden": hidden, "dtype": dtype}
            self._combine = ctx.select_kernel(kernels.COMBINE, site=site, **facts).impl(ctx, **facts)

    def _weight(self, name: str) -> Any:
        """A weight as the mix kernel takes it: the tensor, or a Q8_0 one's pair (int8 values, float16 scales)."""
        w = getattr(self, name)
        return (w, self._q8[name]) if name in self._q8 else w

    def parts(self) -> tuple[Any, Any]:
        """(down, inject): as stored, or views of the loaded `down_inject` (made here: the load replaces it)."""
        if self.down is not None:
            return self._weight("down"), None if self.inject is None else self._weight("inject")
        w, r = self._weight("down_inject"), self.rank
        if isinstance(w, tuple):
            values, scales = w
            return (values[:r], scales[:r]), (values[r:], scales[r:])
        return w[:r], w[r:]

    def mix(self, r: torch.Tensor, y_prev: torch.Tensor | None = None, w_prev: torch.Tensor | None = None):
        down, inject = self.parts()
        return self._mix(r, self.norm, down, self._weight("up"), inject, y_prev, w_prev)

    def adopt_weights(self, ctx: Any, name: str, q: Any, index: int | None = None) -> bool:
        """A ggml-quantized weight; its logical shape must be the parameter's. Q8_0 is held as stored where a mix
        kernel reads it (docs/dev/v1-qwen4-35b.md L1): its blocks' int8 values [rows, K] and float16 scales
        [rows, K / 32], the file's bytes unpacked; any other type (e.g. Q6_K, Q5_K or Q4_K), or Q8_0 without such a
        kernel, is dequantized at load into the model dtype by the vendored gguf-py (the GGUF oracle; a recorded
        rounding, D3), as `std.mixers.dsa_mla@1` does."""
        param = getattr(self, name, None) if name in ("down", "up", "inject", "down_inject") else None
        if param is None or index is not None or not q.layout.scheme.elem.startswith("ggml."):
            return False
        from holon_std.vendor.gguf import constants, quants

        if tuple(q.logical_shape) != tuple(param.shape):
            raise ValueError(f"std.hyper: a quantized {name} of shape {tuple(q.logical_shape)}, not the "
                             f"{tuple(param.shape)} it fills")
        elem, (rows, k) = q.layout.scheme.elem.removeprefix("ggml."), param.shape
        # A pin must serve it too: core's `_choose` pin rule (build.py), repeated here until the ABI offers a
        # pin-aware candidates query (a follow-up).
        pinned = ctx.options.get("kernels", {}).get(kernels.MIX.split("@")[0])
        served = elem == "q8_0" and any(pinned in (None, spec.provider)
                                        for spec in ctx.candidates(kernels.MIX, self._facts | Q8_0))
        if served:
            blocks = q.parts["blocks"].view(torch.uint8).reshape(rows, k // 32, 34)        # (d f16, 32 × q int8)
            self._q8[name] = blocks[..., :2].contiguous().view(torch.float16).reshape(rows, k // 32).to(ctx.device)
            values = blocks[..., 2:].contiguous().view(torch.int8).reshape(rows, k).to(ctx.device)
            setattr(self, name, nn.Parameter(values, requires_grad=False))
            return True
        qtype = constants.GGMLQuantizationType[elem.upper()]
        x = quants.dequantize(q.parts["blocks"].cpu().numpy(), qtype).reshape(param.shape)
        dense = torch.from_numpy(x.copy()).to(device=ctx.device, dtype=param.dtype)
        setattr(self, name, nn.Parameter(dense, requires_grad=False))
        return True

    def bind_kernels(self, ctx: Any) -> None:
        """With a Q8_0 weight held, the mix kernel that reads it (its site's binding becomes this one: a block's two
        mixers share a site, both Q8_0 in the files that have any)."""
        if self._q8:
            facts = self._facts | Q8_0
            self._mix = ctx.select_kernel(kernels.MIX, site=self._site, **facts).impl(ctx, **facts)

    def combine(self, r: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
        self._combine(r, y, w)


class Expand(nn.Module):
    """The embed: `inner`'s [T, H] repeated into n float32 streams, [T, n·H]."""

    def __init__(self, ctx: Any, *, vocab: int, hidden: int, inner: Ref, n: int) -> None:
        super().__init__()
        self.inner, self.n = ctx.unit(inner, vocab=vocab, hidden=hidden), n

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.inner(ids)
        r = torch.empty(e.shape[0], self.n * e.shape[1], dtype=torch.float32, device=e.device)
        r.view(e.shape[0], self.n, e.shape[1]).copy_(e[:, None])          # cast and repeat in one copy
        return r


class GRMix(nn.Module):
    """The output mixer, as the model's `norm`: R [T, n·H] → x [T, H] in the model's dtype."""

    def __init__(self, ctx: Any, *, dim: int, n: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hc = _HC(ctx, n=n, hidden=dim, rank=rank, eps=eps, inject=False, site="std.hyper.gr_mix")

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.hc.mix(r)[0]


class GRBlock(nn.Module):
    """One layer: `pre` (at `pre_at`), then the attention and FFN halves, each a gated-residual mix and combine around
    its unit; `fused_down_inject`: both halves' `down` and `inject` stored as one tensor (`_HC`). Ignores the `norm`
    site parameter (the core passes the model's norm: here the output mixer)."""

    @classmethod
    def state_specs(cls, params: dict, layers: tuple[int, ...], ctx: Any) -> list:
        pre, at = params.get("pre"), tuple(i for i in layers if i in params.get("pre_at", ()))
        hooks = ctx.unit_class(pre) if pre is not None and at else None
        return hooks.state_specs(dict(pre.params), at, ctx) if hasattr(hooks, "state_specs") else []

    @classmethod
    def planner(cls, params: dict, specs: list, ctx: Any) -> Any:
        pre = params["pre"]
        hooks = ctx.unit_class(pre)
        if not hasattr(hooks, "planner"):
            raise ValueError(f"std.hyper.gr_block: its pre unit {pre.target} declares state but no planner")
        return hooks.planner(dict(pre.params), specs, ctx)

    def __init__(self, ctx: Any, *, layer: int, hidden: int, mixer: Ref, ffn: Ref, norm: Ref, n: int, rank: int,
                 eps: float = 1e-6, pre: Ref | None = None, pre_at: tuple[int, ...] = (),
                 fused_down_inject: bool = False) -> None:
        super().__init__()
        site = f"std.hyper.gr_block[layer={layer}]"
        hc = {"n": n, "hidden": hidden, "rank": rank, "eps": eps, "inject": True, "site": site,
              "fused_down_inject": fused_down_inject}
        self.pre = ctx.unit(pre, layer=layer, hidden=hidden) if pre is not None and layer in pre_at else None
        self.attn_hc = _HC(ctx, **hc)
        self.mixer = ctx.unit(mixer, layer=layer, hidden=hidden)
        self.ffn_hc = _HC(ctx, **hc)
        self.ffn = ctx.unit(ffn, layer=layer, hidden=hidden)

    def write_kv(self, r: torch.Tensor, ctx: Any) -> None:
        """The attention half's mix and its mixer's `write_kv` only (no attention, FFN or combine): the state a later
        step reads of these tokens, where nothing reads this block's output (a draft head's last layer over the
        step's tokens). R is left as it was."""
        if self.pre is not None:
            r = self.pre(r, ctx)
        self.mixer.write_kv(self.attn_hc.mix(r)[0], ctx)

    def forward(self, r: torch.Tensor, ctx: Any) -> torch.Tensor:
        if self.pre is not None:
            r = self.pre(r, ctx)
        x, w = self.attn_hc.mix(r)
        y = self.mixer(x, ctx)
        x, w_ffn = self.ffn_hc.mix(r, y, w)                  # the attention half's combine, as it reads R
        self.ffn_hc.combine(r, self.ffn(x), w_ffn)           # R complete when the block returns
        return r


class _MHC(nn.Module):
    """One mHC mixer's weights (float32: `fn`, `base`, `scale`, as the release stores them) and kernel instances."""

    def __init__(self, ctx: Any, *, n: int, hidden: int, eps: float, hc_eps: float, iters: int, site: str) -> None:
        super().__init__()
        width, dtype = (2 + n) * n, str(ctx.dtype).removeprefix("torch.")
        self.fn = nn.Parameter(torch.empty(width, n * hidden, dtype=torch.float32), requires_grad=False)
        self.base = nn.Parameter(torch.empty(width, dtype=torch.float32), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        facts = {"streams": n, "hidden": hidden, "eps": eps, "hc_eps": hc_eps, "iters": iters, "dtype": dtype}
        self._mix = ctx.select_kernel(kernels.MHC_MIX, site=site, **facts).impl(ctx, **facts)
        facts = {"streams": n, "hidden": hidden, "dtype": dtype}
        self._writeback = ctx.select_kernel(kernels.MHC_WRITEBACK, site=site, **facts).impl(ctx, **facts)

    def mix(self, r: torch.Tensor, pending: tuple | None = None):
        return self._mix(r, self.fn, self.base, self.scale, *(pending or (None, None, None)))

    def writeback(self, r: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> None:
        self._writeback(r, y, post, comb)


class MHCBlock(nn.Module):
    """One GLM-5.3-Flash layer (docs/dev/v1-glm.md D3): the attention half — mHC mix, RMSNorm (`norms`), mixer — and the
    FFN half, whose mix applies the attention half's write-back as it reads R (`hc_mhc_mix@1`'s pending write-back),
    then RMSNorm, the FFN and its own write-back, applied before the block returns: R is complete at every block
    boundary. Declares no state (the core binds the mixer's). Ignores the `norm` site parameter (the core passes the
    model's norm: here `std.hyper.mean@1`); `norms` is the halves' own RMSNorm."""

    def __init__(self, ctx, *, layer: int, hidden: int, mixer: Ref, ffn: Ref, norm: Ref, norms: Ref, n: int,
                 eps: float = 1e-5, hc_eps: float = 1e-6, iters: int = 20) -> None:
        super().__init__()
        site = f"std.hyper.mhc_block[layer={layer}]"
        hc = {"n": n, "hidden": hidden, "eps": eps, "hc_eps": hc_eps, "iters": iters, "site": site}
        self.attn_hc = _MHC(ctx, **hc)
        self.input_norm = ctx.unit(norms, dim=hidden)
        self.mixer = ctx.unit(mixer, layer=layer, hidden=hidden)
        self.ffn_hc = _MHC(ctx, **hc)
        self.post_norm = ctx.unit(norms, dim=hidden)
        self.ffn = ctx.unit(ffn, layer=layer, hidden=hidden)

    def write_kv(self, r: torch.Tensor, ctx: Any) -> None:
        """The attention half's mix, norm and its mixer's `write_kv` only: the state a later step reads of these
        tokens. R is left as it was."""
        self.mixer.write_kv(self.input_norm(self.attn_hc.mix(r)[0]), ctx)

    def forward(self, r: torch.Tensor, ctx: Any) -> torch.Tensor:
        x, post, comb = self.attn_hc.mix(r)
        y = self.mixer(self.input_norm(x), ctx)
        x, post, comb = self.ffn_hc.mix(r, (y, post, comb))     # the attention half's write-back, as it reads R
        self.ffn_hc.writeback(r, self.ffn(self.post_norm(x)), post, comb)    # R complete when the block returns
        return r


class Mean(nn.Module):
    """The collapse, as the model's `norm` (docs/dev/v1-glm.md D3): R [T, n·H] → the streams' plain mean in float32,
    rounded once to the model dtype, then `inner` (the model's RMSNorm)."""

    def __init__(self, ctx: Any, *, dim: int, inner: Ref, n: int) -> None:
        super().__init__()
        self.inner, self.n, self.dtype = ctx.unit(inner, dim=dim), n, ctx.dtype

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.inner(r.view(len(r), self.n, -1).mean(1).to(self.dtype))
