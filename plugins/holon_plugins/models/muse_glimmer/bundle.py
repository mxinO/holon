"""Muse Glimmer's frontend bundle (docs/dev/v1-muse-glimmer.md D6): the GGUF's tokenizer and chat template, and the
formats its turns are written in: `muse@1` (messages addressed to a recipient: reasoning, text, calls) and `atem@1`
(the calls).

BOS comes from the file: `encode` (a raw prompt) prepends it when the source's `config()` says `add_bos_token`; the
template writes `{{- bos_token -}}` itself, so `render_chat` encodes its text through the underlying tokenizer, with
no prepend (one BOS). Decode keeps the specials that structure a turn (`STRUCTURE`, each required) for `muse@1` to
parse and skips the others; the stop token is cut before decode. Tool-call arguments sent as JSON text are parsed to
mappings first: the template raises on text.

`_parsed` is carried over from `models.qwen3_5`'s bundle (`derived_from`)."""
from __future__ import annotations

import json
from typing import Any

STRUCTURE = ("<|start|>", "<|message|>", "<|eom|>")      # the specials decode keeps


class Tokenizer:
    def __init__(self, source: Any) -> None:
        self._tok = source.tokenizer()
        self._bos: list[int] = []
        if source.config().get("add_bos_token", False):
            if self._tok.bos_token_id is None:
                raise ValueError(f"{source.name}: add_bos_token is set but the file names no BOS token")
            self._bos = [self._tok.bos_token_id]
        keep = self._tok.convert_tokens_to_ids(list(STRUCTURE))
        if missing := [t for t, i in zip(STRUCTURE, keep, strict=True) if i is None or i == self._tok.unk_token_id]:
            raise ValueError(f"{source.name}: the tokenizer has no {', '.join(missing)}, which structure a turn")
        self._skip = {i for i, t in self._tok.added_tokens_decoder.items() if t.special and i not in keep}

    def encode(self, text: str) -> list[int]:
        return self._bos + self._tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode([i for i in ids if i not in self._skip])


class Bundle:
    reasoning_format = "muse@1"
    tool_format = "atem@1"

    def __init__(self, source: Any) -> None:
        self.model_name = source.name
        self.tokenizer = Tokenizer(source)

    def render_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                    add_generation_prompt: bool = True, **template_kwargs: Any) -> list[int]:
        tok = self.tokenizer._tok
        text = tok.apply_chat_template(_parsed(messages), tools=tools, tokenize=False,
                                       add_generation_prompt=add_generation_prompt, **template_kwargs)
        return tok.encode(text, add_special_tokens=False)            # the template wrote BOS


def _parsed(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool-call arguments sent as JSON text (OpenAI's wire form) as objects: the template iterates their items."""
    def parsed(call: dict[str, Any]) -> dict[str, Any]:
        fn = call.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
            return call
        try:
            args = json.loads(fn["arguments"] or "{}")
        except ValueError:
            return call
        return {**call, "function": {**fn, "arguments": args}} if isinstance(args, dict) else call
    return [{**m, "tool_calls": [parsed(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]
