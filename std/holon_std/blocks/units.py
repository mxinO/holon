from __future__ import annotations

import torch
from holon.api import Ref
from torch import nn


class PreNorm(nn.Module):
    """Pre-norm residual block; the mixer, ffn and norm are injected units.

    The ffn unit interface: `ffn(x) -> y`, and an optional member `add_residual(x, residual) -> residual + ffn(x)`,
    bitwise that composition, which the block calls where the unit defines it (its add fused into its last kernel:
    std.moe's)."""

    def __init__(self, ctx, *, layer: int, hidden: int, mixer: Ref, ffn: Ref, norm: Ref) -> None:
        super().__init__()
        self.input_norm = ctx.unit(norm, dim=hidden)
        self.mixer = ctx.unit(mixer, layer=layer, hidden=hidden)
        self.post_norm = ctx.unit(norm, dim=hidden)
        self.ffn = ctx.unit(ffn, layer=layer, hidden=hidden)
        self._ffn_add = getattr(self.ffn, "add_residual", None)

    def forward(self, h: torch.Tensor, ctx) -> torch.Tensor:
        x, h = self.post_norm.add(self.mixer(self.input_norm(h), ctx), h)   # fused residual add + norm
        return h + self.ffn(x) if self._ffn_add is None else self._ffn_add(x, h)


class Sandwich(nn.Module):
    """Sandwich-norm residual block (Gemma's, Muse Glimmer's; docs/dev/v1-muse-glimmer.md D5): the mixer's and the
    ffn's outputs are normed before each joins the residual — `x += post_mixer(mixer(input(x)))`, `x +=
    post_ffn(ffn(pre_ffn(x)))`, the first add fused with the pre-ffn norm as prenorm's is. `norms` builds the input and
    pre-ffn norms, `post_norms` the two post norms (a Ref of their own, so their own eps: Muse Glimmer's 1e-8); the
    model's `norm` (its final norm, which the core hands every block) is not used."""

    def __init__(self, ctx, *, layer: int, hidden: int, mixer: Ref, ffn: Ref, norm: Ref, norms: Ref,
                 post_norms: Ref) -> None:
        super().__init__()
        self.input_norm = ctx.unit(norms, dim=hidden)
        self.mixer = ctx.unit(mixer, layer=layer, hidden=hidden)
        self.post_mixer_norm = ctx.unit(post_norms, dim=hidden)
        self.pre_ffn_norm = ctx.unit(norms, dim=hidden)
        self.ffn = ctx.unit(ffn, layer=layer, hidden=hidden)
        self.post_ffn_norm = ctx.unit(post_norms, dim=hidden)

    def forward(self, h: torch.Tensor, ctx) -> torch.Tensor:
        x, h = self.pre_ffn_norm.add(self.post_mixer_norm(self.mixer(self.input_norm(h), ctx)), h)
        return h + self.post_ffn_norm(self.ffn(x))
