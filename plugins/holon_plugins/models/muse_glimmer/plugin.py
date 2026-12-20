"""models.muse_glimmer: Muse Glimmer 1.5 (docs/dev/v1-muse-glimmer.md): its recipe over llama.cpp's `muse-glimmer` GGUF
(`recipe.py`), its two model-owned units (`units.py`: the normed embedding and the scaled, soft-capped head, each with
`raw`) and the frontend bundle (`bundle.py`: the GGUF's tokenizer and chat template, BOS from the file)."""
from __future__ import annotations

from .recipe import recipe
from .units import Embed, LMHead


class Plugin:
    recipe = staticmethod(recipe)

    @staticmethod
    def trained_context(cfg, source) -> int | None:
        return cfg.get("max_position_embeddings")

    def register(self, regs) -> None:
        regs.units.add("muse_glimmer.embed", Embed)
        regs.units.add("muse_glimmer.lm_head", LMHead)
        # The centred norms' GGUF form, w + 1 (f32), undone in f32 (D1; as models.qwen3_5's)
        regs.transforms.add("muse_glimmer.minus_one", lambda t: t.float() - 1)

    def bundle(self, source):
        from .bundle import Bundle

        return Bundle(source)
