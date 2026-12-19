"""Muse Glimmer's two model-specific pieces (docs/dev/v1-muse-glimmer.md D5), each around a std unit it builds by Ref
and each answering `raw(x)`, that unit's output before the model's transform (DFlash2 drafts with the raw table and
head, D12).

- `muse_glimmer.embed@1` (M1): the `inner` table's rows, then a weightless RMSNorm (`eps`), no √d scale.
- `muse_glimmer.lm_head@1` (M9): the `inner` head's float32 logits z, then `softcap · tanh(scale · z / softcap)`, in
  place (TF's order: the multiplier, then the cap)."""
from __future__ import annotations

import torch
from holon.api import Ref
from torch import nn

RMSNORM = "rmsnorm@1"


class Embed(nn.Module):
    def __init__(self, ctx, *, vocab: int, hidden: int, inner: Ref, eps: float) -> None:
        super().__init__()
        self.inner = ctx.unit(inner, vocab=vocab, hidden=hidden)
        # A weightless norm: std's rmsnorm op at offset 1 over a zero weight (x̂ · (1 + 0)), a static buffer zeroed
        # here: no parameter for the checkpoint to fill.
        facts = {"dim": hidden, "eps": eps, "offset": 1.0, "dtype": str(ctx.dtype).removeprefix("torch.")}
        self._norm = ctx.select_kernel(RMSNORM, site=f"muse_glimmer.embed[dim={hidden}]", **facts).impl(ctx, **facts)
        self._zero = ctx.static(f"muse_glimmer.embed.zero.{hidden}", (hidden,), ctx.dtype).zero_()

    def raw(self, ids: torch.Tensor) -> torch.Tensor:
        return self.inner(ids)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self._norm(self.inner(ids), self._zero)


class LMHead(nn.Module):
    def __init__(self, ctx, *, vocab: int, hidden: int, inner: Ref, scale: float, softcap: float,
                 embed: nn.Module | None = None) -> None:
        super().__init__()
        self.inner = ctx.unit(inner, vocab=vocab, hidden=hidden, embed=embed)
        self.scale, self.softcap = scale, softcap

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x).mul_(self.scale).div_(self.softcap).tanh_().mul_(self.softcap)
