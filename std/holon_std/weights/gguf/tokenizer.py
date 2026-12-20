"""The tokenizer of a GGUF file, built from the file alone as llama.cpp does — not with transformers' GGUF converter,
which drops the USER_DEFINED tokens and the eos.

Byte-level BPE from `tokenizer.ggml.tokens` + `merges`; CONTROL tokens are special added tokens, USER_DEFINED ones
atomic added tokens, UNUSED ones (padding entries) unreachable. The pre-tokenizer comes from `tokenizer.ggml.pre`:
llama.cpp keeps one table of them, and so do we. Each entry is the original tokenizer's normalizer (or none), split
regex and BPE `ignore_merges` — including NFC for `qwen2`, which llama.cpp skips, so decomposed input encodes as the
model was trained.
"""
from __future__ import annotations

from typing import Any

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

CONTROL, USER_DEFINED = 3, 4                     # llama.cpp token types

_PRE = {   # tokenizer.ggml.pre -> (normalizer, split regex, ignore_merges), copied from the model's own tokenizer.json
          # (qwen2: Qwen2/Qwen3; qwen35: Qwen3.5/3.8, marks joining letters; qwen4: Qwen4, qwen35's split without
          # NFC, a word already in the vocabulary taken whole; glm4: GLM-5.3-Flash, numbers in threes, words whole;
          # inkling2: Muse Glimmer, GPT-4o's split, words whole; Apache-2.0 / MIT / the model's own tokenizer.json)
    "qwen2": (normalizers.NFC(), r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
                                 r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", False),
    "qwen35": (normalizers.NFC(), r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                                  r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", False),
    "qwen4": (None, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", True),
    "glm4": (None, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
                   r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", True),
    "inkling2": (None, r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                       r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
                       r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
                       r"|\s*[\r\n]+|\s+(?!\S)|\s+", True),
}


def build(tokens: list[str], merges: list[str], types: list[int], pre: str, chat_template: str | None,
          eos: str | None, bos: str | None = None) -> Any:
    """A transformers fast tokenizer (so frontends keep `apply_chat_template`) over the GGUF table. `bos` names the
    token (a template's `bos_token`); whether a prompt starts with it is the file's `add_bos_token`, which the source's
    `config()` carries for the model's bundle — never this tokenizer's default `encode`."""
    from transformers import PreTrainedTokenizerFast  # only frontends and tests build tokenizers

    if pre not in _PRE:
        raise ValueError(f"GGUF pre-tokenizer {pre!r} is not supported (known: {sorted(_PRE)})")
    normalizer, regex, ignore_merges = _PRE[pre]
    tok = Tokenizer(models.BPE({t: i for i, t in enumerate(tokens)}, [tuple(m.split(" ", 1)) for m in merges],
                               ignore_merges=ignore_merges))
    if normalizer is not None:
        tok.normalizer = normalizer
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False)
                            for t, k in zip(tokens, types, strict=True) if k == CONTROL])
    tok.add_tokens([AddedToken(t, special=False, normalized=False)
                    for t, k in zip(tokens, types, strict=True) if k == USER_DEFINED])
    return PreTrainedTokenizerFast(tokenizer_object=tok, chat_template=chat_template, eos_token=eos, bos_token=bos)
