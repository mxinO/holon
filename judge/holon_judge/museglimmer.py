"""Muse Glimmer 1.5 (`muse_glimmer`) in the golden recorder (docs/dev/v1-muse-glimmer.md D14, acceptance 2(e)): what
transformers' own model needs beyond its forward, through `archs`' hooks, and its GGUF's names (`archs.GGUF_ARCHS`).

- **A causal LM over the text model**: transformers 5.19.0 ships only the multimodal
  `MuseGlimmerForConditionalGeneration`; `MuseGlimmerForCausalLM` is its text model and head (`register` makes it the
  text config's `AutoModelForCausalLM`).
- **The head in float32, with M9** (D14's documented deviation from HF): its weight held in float32 whatever the
  recording's dtype (`kept_f32`), its input cast up, and the logits multiplied by `output_multiplier`, then soft-capped,
  as `MuseGlimmerForConditionalGeneration.forward` does (TF `:1155-1162`). M9 is a forward hook on the head, so the
  streamed driver, which calls `lm_head` itself, applies it, and so does a floor's emulation of the linear; bf16
  logits of |z| ≈ 100 would round by ≈ 0.1 nats.
- **The GGUF** (`muse-glimmer`, llama.cpp 27c7a76 conversion/muse_glimmer.py): `ffn_norm` is the *pre*-FFN norm and
  `attn_gate` the output gate (`GGUF_NAMES`); `gguf_tensor` undoes `w + 1` on the four centred norms and drops the
  synthesized q / k norms (q's scale is the config's `qk_scale_factor`, which `prepare` checks, k's 1); `gguf_rows`
  restores HF's rotate-half rows of `attn_q` / `attn_k` from the converter's interleaved order, per head (the weights
  and a floor's offsets alike)."""
from __future__ import annotations

import functools
import pathlib
import re

import torch

HEAD = ("head: float32 weight and logits, then × output_multiplier and the soft cap (M9) as "
        "MuseGlimmerForConditionalGeneration.forward applies them")
# The centred norms (stored as w + 1) by GGUF part -> HF module, and the output gate
_CENTRED = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
            "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}
GGUF_NAMES = {f"{g}.weight": f"{h}.weight" for g, h in _CENTRED.items()} | {
    "attn_gate.weight": "self_attn.gate_proj.weight"}
GGUF_FUSED: dict = {}
_FLOATS = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}     # a norm's stored precision


@functools.cache
def register() -> type:
    """`MuseGlimmerForCausalLM`, registered as `muse_glimmer_text`'s `AutoModelForCausalLM` (once)."""
    import transformers
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

    class MuseGlimmerForCausalLM(hf.MuseGlimmerPreTrainedModel):
        """The text model and its head, M9 applied in float32 (what `MuseGlimmerForConditionalGeneration` runs on
        text)."""

        config_class = hf.MuseGlimmerTextConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = hf.MuseGlimmerTextModel(config)
            self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.lm_head.register_forward_pre_hook(lambda m, args: (args[0].float(),))
            self.lm_head.register_forward_hook(functools.partial(_m9, config.output_multiplier,
                                                                 config.final_logit_softcapping))
            self.post_init()

        def forward(self, input_ids: torch.Tensor | None = None, **kwargs) -> CausalLMOutputWithPast:
            out = self.model(input_ids, **kwargs)
            return CausalLMOutputWithPast(logits=self.lm_head(out.last_hidden_state),
                                          past_key_values=out.past_key_values)

    transformers.AutoModelForCausalLM.register(hf.MuseGlimmerTextConfig, MuseGlimmerForCausalLM, exist_ok=True)
    return MuseGlimmerForCausalLM


def _m9(scale: float, cap: float, module: torch.nn.Module, args: tuple, z: torch.Tensor) -> torch.Tensor:
    """M9 on the head's output, in float32: × the multiplier, then the soft cap (TF's order)."""
    return torch.tanh(z.float() * scale / cap) * cap


def prepare(model: torch.nn.Module, path: pathlib.Path | None, device: str, dtype: torch.dtype) -> dict:
    """Nothing to change (the head is the causal LM's own); returns the golden metadata: the head's deviation. With
    the GGUF `path`: its synthesized q norms (which `gguf_tensor` drops) checked to be the config's `qk_scale_factor`,
    which TF applies, at the precision the file stores them in (else the engine runs another model than the one
    judged)."""
    if path is not None:
        import gguf
        import numpy as np

        from . import gguf as judge_gguf

        scale = model.config.qk_scale_factor
        for t in judge_gguf._tensors(path):
            if re.fullmatch(r"blk\.\d+\.attn_q_norm\.weight", t.name):
                want = float(torch.tensor(scale, dtype=_FLOATS[t.tensor_type.name]))
                if (gguf.quants.dequantize(np.asarray(t.data), t.tensor_type) != want).any():
                    raise ValueError(f"{t.name}: not the config's qk_scale_factor {scale} ({want} in "
                                     f"{t.tensor_type.name})")
    return {"deviations": [HEAD]}


def kept_f32(model: torch.nn.Module) -> set[str]:
    return {"lm_head.weight"}


def gguf_tensor(name: str, x: torch.Tensor, pending: dict) -> list[tuple[str, torch.Tensor]] | None:
    """Undo the conversion's value changes (None: the tensor maps by name): a centred norm stored as w + 1; the
    synthesized q / k norms dropped (checked synthesized: constant, k's 1)."""
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", name)
    if m is None:
        return None
    if m[2] in ("attn_q_norm", "attn_k_norm"):
        if (x != x[0]).any() or (m[2] == "attn_k_norm" and x[0] != 1):
            raise ValueError(f"{name}: not the converter's synthesized norm (a constant, k's 1)")
        return []
    if m[2] in _CENTRED:
        return [(f"model.layers.{m[1]}.{_CENTRED[m[2]]}.weight", x - 1)]
    return None


def gguf_rows(name: str, x: torch.Tensor, fields) -> torch.Tensor:
    """`x` (a tensor of `name`'s rows, or anything laid out like them, e.g. its q8_1 offsets) in HF's order:
    `attn_q` / `attn_k` back from the interleaved rope layout to rotate-half, per head of `key_length` rows (the
    converter's `_unpermute_for_rope` inverted); anything else as it is."""
    if not re.fullmatch(r"blk\.\d+\.attn_[qk]\.weight", name):
        return x
    d = int(fields["muse-glimmer.attention.key_length"].parts[-1][0])
    return x.reshape(x.shape[0] // d, d // 2, 2, *x.shape[1:]).transpose(1, 2).reshape(x.shape)
