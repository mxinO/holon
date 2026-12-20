"""The chat pipeline every dialect's router shares (D7): a `Conversation` (the router's normalized request) is rendered
with the bundle's chat template, constrained as its tool choice or response format asks (in the bundle's formats,
`formats.py`), generated, and parsed into typed events per choice; `Blocks` groups an answer's events into the
reasoning, text and tool-call blocks the dialects return."""
from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from holon.api import (
    EngineClient,
    FrontendBundle,
    ParseEvent,
    Reasoning,
    SamplingParams,
    Text,
    ToolArgsDelta,
    ToolCallEnd,
    ToolCallStart,
)

from . import formats
from .stream import Piece, generate
from .warm import Warm
from .web import BadRequest

KEY = "grammar.constraint@1"        # the constraint resource (D6), served by the selected logits processor
_TAIL = 16                          # prompt tokens whose text tells whether the template opened the reasoning
# Reasoning-effort levels OpenAI's and Anthropic's clients send, lowest first (`Efforts`).
SCALE = ("minimal", "low", "medium", "high", "xhigh", "max")


@dataclasses.dataclass
class Conversation:
    """A chat request in the form every router builds: OpenAI chat messages (assistant tool calls with JSON-string
    arguments, results as role "tool", reasoning as `reasoning_content`) and OpenAI function tools."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    tool_choice: str | dict[str, str] = "auto"         # "auto" | "none" | "required" | {"name": …}
    parallel_tool_calls: bool = True
    response_format: dict[str, Any] | None = None       # a json_schema or json_object constraint
    template_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    reasoning_effort: str | None = None                  # the dialect's effort field (`Efforts`)


class Efforts:
    """The reasoning-effort levels the bundle's chat template takes (its `reasoning_effort` variable), read off the
    template once, when a request first needs them: the levels of `SCALE` it renders, if it refuses an unknown one;
    every level, if some level changes the prompt but nothing is refused; none, if no level changes it (the template
    has no effort setting). `switch`, read once too: whether the template turns thinking off (`enable_thinking=False`
    changes the prompt); where it does not, `Chat` asks for the lowest level instead (D7)."""

    def __init__(self, bundle: FrontendBundle) -> None:
        self.bundle = bundle

    @functools.cached_property
    def levels(self) -> tuple[str, ...] | None:
        rendered = {level: self._render(reasoning_effort=level) for level in SCALE}
        if self._render(reasoning_effort="holon-unknown-level") is None:
            return tuple(level for level, ids in rendered.items() if ids is not None) or None
        return SCALE if any(ids != self._render() for ids in rendered.values()) else None

    @functools.cached_property
    def switch(self) -> bool:
        return self._render(enable_thinking=False) != self._render()

    def _render(self, **kw: Any) -> list[int] | None:
        try:
            return self.bundle.render_chat([{"role": "user", "content": "Hi"}], **kw)
        except Exception:  # noqa: BLE001 — a template refusing the value
            return None

    def resolve(self, value: str) -> str | None:
        """The template's level for a requested effort (OpenAI's "none" turns thinking off instead, in `Chat`): the
        level itself if the template takes it, else the nearest level it takes on `SCALE` (the higher of two as near;
        so `minimal` is the lowest one). None for a template without levels: the effort is accepted and has no
        effect, as before. A value off the scale is refused."""
        levels = self.levels
        if value not in SCALE:
            takes = f"; this model's template takes {', '.join(levels)}, the others map to the nearest" if levels \
                else ""
            raise BadRequest(f"reasoning_effort {value!r}: none or one of {', '.join(SCALE)}{takes}")
        if levels is None:
            return None
        if value in levels:
            return value
        at = SCALE.index(value)
        return min(levels, key=lambda level: (abs(SCALE.index(level) - at), -SCALE.index(level)))


class Chat:
    """A conversation rendered for the bundle: its prompt, the constraint (if any) and a parser per choice.

    Tools are parsed in the bundle's `tool_format` unless `tool_choice` is "none" (then the template does not see
    them either). The output is constrained (D8) for a named or required tool choice, `parallel_tool_calls: false`
    or a strict tool — the call envelope, and each call's arguments by its schema (strict for a strict tool) — or for
    a response format; the two together are refused."""

    def __init__(self, bundle: FrontendBundle, conv: Conversation, efforts: Efforts | None = None) -> None:
        tools = [] if conv.tool_choice == "none" else conv.tools
        names = [t["function"]["name"] for t in tools]
        named = conv.tool_choice.get("name") if isinstance(conv.tool_choice, dict) else None
        if conv.tool_choice not in ("auto", "none") and not tools:
            raise BadRequest(f"tool_choice {conv.tool_choice!r} needs tools")
        if named is not None and named not in names:
            raise BadRequest(f"tool_choice names {named!r}, which is not among the tools")
        kwargs, efforts = conv.template_kwargs, efforts or Efforts(bundle)
        if conv.reasoning_effort == "none":           # OpenAI's no reasoning: thinking off, as Anthropic's disabled
            kwargs = {"enable_thinking": False} | kwargs
        elif conv.reasoning_effort is not None and "reasoning_effort" not in kwargs:     # the raw knob wins
            level = efforts.resolve(conv.reasoning_effort)
            kwargs = kwargs | ({"reasoning_effort": level} if level else {})
        if kwargs.get("enable_thinking") is False and "reasoning_effort" not in kwargs and not efforts.switch \
                and efforts.levels:                   # thinking off where only levels say how much: the lowest
            kwargs = kwargs | {"reasoning_effort": efforts.levels[0]}
        self.messages = system_first(conv.messages)
        self.render = functools.partial(bundle.render_chat, tools=tools or None, **kwargs)
        try:
            self.ids = self.render(self.messages)
        except Exception as e:  # noqa: BLE001 — a template that rejects the conversation is a client error
            raise BadRequest(f"chat template: {e}") from e
        self.tail = bundle.tokenizer.decode(self.ids[-_TAIL:])
        self.reasoning = formats.REASONING.get(bundle.reasoning_format or "")
        self.joiner = self.reasoning.joiner if self.reasoning else ""     # chat completions' join of a kind's runs
        self.tool_format = bundle.tool_format if tools and bundle.tool_format in formats.TOOLS else None
        self.tools = tools if self.tool_format else []
        self.ends = (formats.TOOLS[self.tool_format].opener,) if self.tool_format else ()   # it ends reasoning

        calls = None
        strict = any(t["function"].get("strict") for t in tools)
        if tools and (named or conv.tool_choice == "required" or not conv.parallel_tool_calls or strict):
            if self.tool_format is None:
                raise BadRequest(f"tool_choice / parallel_tool_calls / strict need a known tool format; this model's "
                                 f"is {bundle.tool_format!r}")
            call = formats.TOOLS[self.tool_format].call
            calls = call(tools[names.index(named)]) if named else {
                "type": "triggered_tags", "triggers": list(self.ends), "tags": [call(t) for t in tools],
                "at_least_one": conv.tool_choice == "required", "stop_after_first": not conv.parallel_tool_calls}
        if calls and conv.response_format:
            raise BadRequest("response_format cannot be combined with a constrained tool choice")
        body = calls or conv.response_format
        if body and self.reasoning is not None:
            body = self.reasoning.constraint(self.tail, body, self.ends, calls is not None)
        self.constraint = body

    def prefix(self) -> list[int]:
        """What a new conversation's first turn (system messages, then one user message) shares with its siblings
        (`warm.py`): its prompt's tokens up to where the same request with another user message renders differently
        — the system prompt and tools, as the template writes them, and the user turn's opening. Empty for a later
        turn."""
        *head, last = self.messages or [{}]
        if last.get("role") != "user" or any(m.get("role") != "system" for m in head):
            return []
        content = last.get("content")
        other = "B" if isinstance(content, str) and content.startswith("A") else "A"   # differs from its first token
        try:
            ids = self.render([*head, {**last, "content": other}])
        except Exception:  # noqa: BLE001 — a template refusing the stand-in: nothing is warmed
            return []
        return self.ids[:len(os.path.commonprefix([self.ids, ids]))]

    @property
    def ext(self) -> dict[str, Any]:
        return {KEY: self.constraint} if self.constraint else {}

    def parser(self) -> Parse:
        reasoning = self.reasoning(self.tail, self.ends) if self.reasoning else None
        return Parse(reasoning, formats.TOOLS[self.tool_format](self.tools) if self.tool_format else None)


def system_first(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI's `developer` messages as `system` ones (the chat templates know only `system`): a leading run of
    system and developer messages that holds a developer one becomes one system message, its texts joined by
    newlines; a later developer message stays where it is, as a later system message does."""
    lead = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), len(messages))
    joined = any(m.get("role") == "developer" for m in messages[:lead]) and lead > 1
    head = [{"role": "system", "content": "\n".join(m.get("content") or "" for m in messages[:lead])}] if joined \
        else messages[:lead]
    return [{**m, "role": "system"} if m.get("role") == "developer" else m for m in head + messages[lead:]]


class Parse:
    """One choice's parser: reasoning first, then tool calls in what is not reasoning, unless the reasoning format
    knows it is no call (`formats.Said`, returned as `Text`) — an event the tool format does not see first ends what
    it holds (a call the tool text left open is closed before it); each run of text or reasoning is stripped at both
    ends (the formats put newlines around their markers) — holding back only trailing whitespace, so the events still
    do not depend on how the text is cut."""

    def __init__(self, reasoning: Any, tools: Any) -> None:
        self.reasoning, self.tools = reasoning, tools
        self.kind: type | None = None         # the current run's event type
        self.started, self.space = False, ""  # whether the run has text yet; its held-back trailing whitespace

    @property
    def reasoning_open(self) -> bool:
        """Whether text fed next is reasoning (so far as it is known: the model may still open it)."""
        return self.reasoning is not None and self.reasoning.channel() == "reasoning"

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        events = self.reasoning.feed(text, final) if self.reasoning else [Text(text)]
        if self.tools:
            events = [x for e in events for x in (self.tools.feed(e.text) if type(e) is Text else   # not Said:
                                                  [*self.tools.feed("", True), e])]   # what the tool text left, first
            events += self.tools.feed("", True) if final else []
        out: list[ParseEvent] = []
        for e in events:
            if not isinstance(e, Text | Reasoning):
                self.kind = None
                out.append(e)
                continue
            kind = Reasoning if isinstance(e, Reasoning) else Text
            if kind is not self.kind:
                self.kind, self.started, self.space = kind, False, ""
            text = self.space + e.text if self.started else e.text.lstrip()
            body = text.rstrip()
            self.space = text[len(body):]
            if body:
                out.append(kind(body))
                self.started = True
        return out


async def pieces(client: EngineClient, bundle: FrontendBundle, chat: Chat, params: SamplingParams, rid: str,
                 stop: list[str], warm: Warm | None = None) -> AsyncIterator[Piece]:
    """A chat's pieces (`stream.generate`), each with the parse events of its text and its reasoning tokens: all of
    its tokens when the reasoning was open as it began or as it ended — the reasoning's tokens and its markers count;
    an engine step of several drafted tokens that opens or closes the reasoning counts whole, as does the tool-call
    opener that ends it, and stop strings' hold-back moves the boundary by their length at most. With `warm`, a new
    conversation's shared prefix is cached first (`warm.py`)."""
    parsers = [chat.parser() for _ in range(params.n)]
    warmed = await warm.ready(chat) if warm is not None else None
    async with aclosing(generate(client, bundle.tokenizer, chat.ids, params, rid, stop)) as gen:
        async for p in gen:
            if warmed is not None and p.index == 0 and p.cached_tokens is not None:
                warm.report(warmed, p.cached_tokens)
            if p.finish_reason != "error":
                parser = parsers[p.index]
                began = parser.reasoning_open
                p.events = parser.feed(p.text, final=p.finish_reason is not None)
                p.reasoning_tokens = len(p.token_ids) if began or parser.reasoning_open else 0
            yield p


@dataclasses.dataclass
class Block:
    kind: str                           # "reasoning" | "text" | "tool"
    name: str = ""                      # a tool call's function
    id: str = ""                        # a tool call's id
    parts: list[str] = dataclasses.field(default_factory=list)   # its text in pieces (not one string grown: quadratic)

    @property
    def text(self) -> str:
        """The reasoning, the text, or a tool call's arguments (JSON)."""
        return "".join(self.parts)


class Blocks:
    """An answer's events as blocks — reasoning, text and tool calls in their order — each opened, extended and
    closed: the shape of Anthropic's content blocks and of the Responses API's output items. `push` returns the
    steps taken: ("start" | "delta" | "stop", block index, delta text)."""

    def __init__(self, call_id: Any) -> None:
        self.call_id = call_id              # () -> a new tool call id, in the dialect's form
        self.blocks: list[Block] = []
        self.open = False

    @property
    def calls(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "tool"]

    def push(self, events: list[ParseEvent]) -> list[tuple[str, int, str]]:
        steps: list[tuple[str, int, str]] = []
        for e in events:
            if isinstance(e, ToolCallStart):
                steps += self.close()
                steps += self._start(Block("tool", name=e.name, id=self.call_id()))
            elif isinstance(e, ToolArgsDelta):
                steps += self._delta(e.text)
            elif isinstance(e, ToolCallEnd):
                steps += self.close()
            else:
                kind = "reasoning" if isinstance(e, Reasoning) else "text"
                if not (self.open and self.blocks[-1].kind == kind):
                    steps += self.close() + self._start(Block(kind))
                steps += self._delta(e.text)
        return steps

    def close(self) -> list[tuple[str, int, str]]:
        was, self.open = self.open, False
        return [("stop", len(self.blocks) - 1, "")] if was else []

    def _start(self, block: Block) -> list[tuple[str, int, str]]:
        self.blocks.append(block)
        self.open = True
        return [("start", len(self.blocks) - 1, "")]

    def _delta(self, text: str) -> list[tuple[str, int, str]]:
        self.blocks[-1].parts.append(text)
        return [("delta", len(self.blocks) - 1, text)]
