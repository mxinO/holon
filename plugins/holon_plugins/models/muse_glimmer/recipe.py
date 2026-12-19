"""Muse Glimmer 1.5 (llama.cpp's `muse-glimmer` GGUF): a pure recipe (imports only holon.api), GGUF only
(docs/dev/v1-muse-glimmer.md §0, D1–D5).

Layers repeat [sliding, sliding, sliding, full] (the file's `attention.sliding_window_pattern`): the sliding ones attend
over a window with RoPE (θ 5e5), the full ones over everything without rotation (NoPE); two gqa Refs, two owners of
paged KV with their own state (D2). Each projects q, k, v and a separate output gate from the same input (`gate_proj`,
D3), norms q and k per head (a weightless RMSNorm, q's then × 3.87: the converter synthesizes the norm weights, 3.87
and 1, so the file's weights are the norm's), and restores HF's q / k rows from the converter's interleaved order
(`qk_rows`, D4). The block is a sandwich (`std.blocks.sandwich@1`, D5): its four norms centred, `(1 + w)`, the post
norms at eps 1e-8 (llama.cpp hard-codes it: no GGUF key). The embedding is normed without a weight and the logits are
scaled, then soft-capped (`unit.muse_glimmer.embed@1`, `unit.muse_glimmer.lm_head@1`, M1, M9); the final norm's
weight is plain.

llama.cpp's converter (27c7a76, conversion/muse_glimmer.py) writes the centred norms as `w + 1` (f32), undone by
`muse_glimmer.minus_one` and applied at `offset=1` (D1: exact for every published file); the final norm as stored.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from holon.api import LayerDecl, ModelSpec, Ref, WeightMap, WeightRule

POST_NORM_EPS = 1e-8          # the post-attention and post-FFN norms' (M2)
_CENTRED = (("attn_norm", "input_norm"), ("post_attention_norm", "post_mixer_norm"), ("ffn_norm", "pre_ffn_norm"),
            ("post_ffw_norm", "post_ffn_norm"))                         # `ffn_norm` is the pre-FFN norm
_ATTN = (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("gate", "gate_proj"), ("output", "o_proj"),
         ("q_norm", "q_norm"), ("k_norm", "k_norm"))
RULES = (
    WeightRule("token_embd.weight", "embed.inner.weight"),
    WeightRule("output.weight", "lm_head.inner.weight"),
    WeightRule("output_norm.weight", "norm.weight"),
    *(WeightRule(f"blk.{{i}}.{g}.weight", f"layers.{{i}}.{h}.weight", "muse_glimmer.minus_one") for g, h in _CENTRED),
    *(WeightRule(f"blk.{{i}}.attn_{g}.weight", f"layers.{{i}}.mixer.{h}.weight") for g, h in _ATTN),
    *(WeightRule(f"blk.{{i}}.ffn_{g}.weight", f"layers.{{i}}.ffn.{g}_proj.weight") for g in ("gate", "up", "down")),
)


def facts(c: Mapping[str, Any]) -> dict[str, Any]:
    """What the recipe reads from a `muse-glimmer` GGUF's keys (`c["gguf"]`) beyond the shared ones."""
    g, n = c["gguf"], c["num_hidden_layers"]
    return {"sliding": [bool(s) for s in g["attention.sliding_window_pattern"][:n]],
            "window": g["attention.sliding_window"], "theta": g.get("rope.freq_base_swa", c["rope_theta"]),
            "scale": g["logit_scale"], "softcap": g["final_logit_softcapping"]}


def recipe(c: Mapping[str, Any], source: str) -> ModelSpec:
    if source != "gguf":
        raise ValueError(f"muse_glimmer: GGUF files only (D1), not {source!r}")
    f, eps, hidden = facts(c), c["rms_norm_eps"], c["hidden_size"]
    centred = Ref("std.ops.rmsnorm@1", eps=eps, offset=1.0)                  # x̂·(1 + w)
    attn = {"heads": c["num_attention_heads"], "kv_heads": c["num_key_value_heads"], "head_dim": c["head_dim"],
            "qk_norm": Ref("std.ops.rmsnorm@1", eps=eps), "output_gate": "sigmoid", "gate_proj": True,
            "qk_rows": "interleaved"}
    sliding = Ref("std.mixers.gqa@1", **attn, window=f["window"], rope=Ref("std.ops.rope@1", theta=f["theta"]))
    full = Ref("std.mixers.gqa@1", **attn, rope=None, state="kv_full")
    mlp = Ref("std.ffn.swiglu@1", inter=c["intermediate_size"])
    layers = tuple(LayerDecl(sliding, mlp, "sliding_attention") if s else LayerDecl(full, mlp, "full_attention")
                   for s in f["sliding"])
    return ModelSpec(
        hidden=hidden, vocab=c["vocab_size"], layers=layers,
        block=Ref("std.blocks.sandwich@1", norms=centred, post_norms=centred.with_(eps=POST_NORM_EPS)),
        embed=Ref("muse_glimmer.embed@1", inner=Ref("std.tiered.rows@1", name="token_embd"), eps=eps),
        norm=Ref("std.ops.rmsnorm@1", eps=eps),
        lm_head=Ref("muse_glimmer.lm_head@1", inner=Ref("std.ops.lm_head@1", tied=False), scale=f["scale"],
                    softcap=f["softcap"]),
        weights=WeightMap("gguf", rules=RULES))
