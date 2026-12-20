"""The reasoning and tool-call formats bundles name (`FrontendBundle.reasoning_format` / `tool_format`,
docs/dev/m05-grammar.md §3.8, D6, D7), each implemented once: its streaming parser and the constraint of its output.

Parsers turn text into typed events. Each is a state machine over a buffer that holds back only what may still turn
out to be a marker (or a call not yet closed), so the events do not depend on how the text is cut: a streamed answer
parses as the whole text does (`final` marks the end of the text).

Constraints are `grammar.constraint@1` plain dicts (D6), the grammar plugin's resource: never xgrammar objects.
"""
from __future__ import annotations

import json
from typing import Any

from holon.api import ParseEvent, Reasoning, Text, ToolArgsDelta, ToolCallEnd, ToolCallStart

THINK, END_THINK = "<think>", "</think>"
CALL, END_CALL = "<tool_call>", "</tool_call>"
FUNCTION, END_FUNCTION, PARAMETER, END_PARAMETER = "<function=", "</function>", "<parameter=", "</parameter>"


def _split(buf: str, markers: tuple[str, ...], final: bool) -> tuple[str, str | None, str]:
    """(text before the first marker in `buf`, that marker, what follows it); with no marker, the text that cannot
    be the start of one — all of it if `final` — and the held-back rest."""
    hits = [(i, m) for m in markers if (i := buf.find(m)) >= 0]
    if hits:
        i, m = min(hits)
        return buf[:i], m, buf[i + len(m):]
    keep = 0 if final else max((k for m in markers for k in range(1, len(m)) if buf.endswith(m[:k])), default=0)
    return buf[:len(buf) - keep], None, buf[len(buf) - keep:]


def _tag(begin: str, content: dict[str, Any], end: str) -> dict[str, Any]:
    return {"type": "tag", "begin": begin, "content": content, "end": end}


class Said(Text):
    """Text a reasoning format knows is no call (muse@1's messages to the user): `Parse` does not hand it to the tool
    format, and returns it as `Text`."""
    __slots__ = ()


# -- reasoning ---------------------------------------------------------------------------------------------------------

class Think:
    """think@1 (Qwen3, 3.5, 3.8): reasoning between <think> and </think>. The prompt has opened it (Qwen3.5 / 3.8,
    thinking on), closed it (thinking off), or leaves it to the model, which may open it first (Qwen3). `ends` (the
    tool format's call marker) also end it and stay in the text: Qwen3.5+ starts a call without closing its
    reasoning (R §4.2)."""

    joiner = ""                     # chat completions join a kind's separate runs as they came

    def __init__(self, prompt_tail: str, ends: tuple[str, ...] = ()) -> None:
        tail = prompt_tail.rstrip()
        self.state = "reasoning" if tail.endswith(THINK) else "text" if tail.endswith(END_THINK) else "start"
        self.ends = ends
        self.buf = ""

    def channel(self) -> str:
        return self.state

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        self.buf += text
        out: list[ParseEvent] = []
        if self.state == "start":
            head = self.buf.lstrip()
            if head.startswith(THINK):
                self.buf, self.state = head[len(THINK):], "reasoning"
            elif THINK.startswith(head) and not final:
                return out                                   # it may still open
            else:
                self.state = "text"
        if self.state == "reasoning":
            before, marker, rest = _split(self.buf, (END_THINK, *self.ends), final)
            if before:
                out.append(Reasoning(before))
            if marker is None:
                self.buf = rest
                return out
            self.buf, self.state = rest if marker == END_THINK else marker + rest, "text"
        if self.buf:
            out.append(Text(self.buf))
            self.buf = ""
        return out

    @staticmethod
    def constraint(prompt_tail: str, body: dict[str, Any], ends: tuple[str, ...], calls: bool) -> dict[str, Any]:
        """`body` after the reasoning the prompt leaves open (or lets the model open): reasoning is free text that
        holds neither </think> nor `ends`; it ends with </think> and whitespace — or, when `body` starts with a call,
        with that call (the parser's rule)."""
        state = Think(prompt_tail).state
        if state == "text":
            return body
        begin = "" if state == "reasoning" else THINK
        free = {"type": "any_text", "excludes": [END_THINK, *ends]}
        alternatives = [{"type": "sequence", "elements": [_tag(begin, free, END_THINK),
                                                          {"type": "regex", "pattern": r"\s*"}, body]}]
        if calls:
            opened = [{"type": "regex", "pattern": THINK}] if begin else []
            alternatives.append({"type": "sequence", "elements": [*opened, free, body]})
        if state == "start":
            alternatives.append(body)
        return {"type": "or", "elements": alternatives}


START, MESSAGE, EOM = "<|start|>", "<|message|>", "<|eom|>"
NEXT = f"{EOM}{START}assistant"                          # a message's end and the next one's start, within a turn
HEADS = ("assistant to=", " to=")                        # a header after <|start|>; the first (the prompt has the rest)


class Muse:
    """muse@1 (Muse Glimmer 1.5, docs/dev/v1-muse-glimmer.md D6): a turn of messages, each `[<|start|>assistant]
    to=RECIPIENT<|message|>BODY` ended by <|eom|> (the last by <|eot|>, the stop token, cut before decode). `self` is
    reasoning; `user` (the answer) and `commentary` (a message to the user before or between calls) are text (`Said`:
    never a call, whatever it quotes); any other recipient is a tool: its body is text for the tool format (atem@1).
    Consecutive messages of one channel are joined by a blank line, as are (`joiner`, in chat completions, which have
    one field per channel) its messages that another channel's separate; headers and <|eom|> are dropped. The bundle
    keeps these specials in the decoded text, and only their exact spelling is structure: the template writes `<|` as
    `< |` in every client string. The prompt ends in a header (`<|start|>assistant`). A header holds no newline: text
    with one before <|message|> is no header but the answer's text, as is text the end cuts that cannot begin one; a
    header the end cuts is dropped."""

    joiner = "\n\n"

    def __init__(self, prompt_tail: str, ends: tuple[str, ...] = ()) -> None:     # calls are messages: no `ends`
        self.state = "header" if prompt_tail.endswith(f"{START}assistant") else "body"
        self.recipient, self.last, self.buf = "user", "", ""

    def channel(self) -> str:
        return "start" if self.state == "header" else "reasoning" if self.recipient == "self" else "text"

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        self.buf += text
        out: list[ParseEvent] = []
        while True:
            if self.state == "header":
                i, nl = self.buf.find(MESSAGE), self.buf.find("\n")
                head = self.buf[:i if i >= 0 else len(self.buf)].removeprefix(START)
                if i >= 0 and not 0 <= nl < i:              # a header
                    named = next((head[len(h):].strip() for h in HEADS if head.startswith(h)), "")
                    self.recipient, rest = named or "user", self.buf[i + len(MESSAGE):]
                elif nl < 0 and not final:
                    return out                               # it may still be one
                elif nl < 0 and any(h.startswith(head) or head.startswith(h) for h in HEADS):
                    self.buf = ""                            # a header the end cut
                    return out
                else:                                        # none: the answer's text
                    self.recipient, rest = "user", self.buf
                kind = {"self": "reasoning", "user": "text", "commentary": "text"}.get(self.recipient, "tool")
                if kind == self.last != "tool":
                    out.append(self._event("\n\n"))
                self.buf, self.state, self.last = rest, "body", kind
            before, marker, self.buf = _split(self.buf, (EOM, START), final)
            if before:
                out.append(self._event(before))
            if marker is None:
                return out
            self.state = "header"                            # after <|eom|>, the header starts with <|start|>

    def _event(self, text: str) -> ParseEvent:
        return {"self": Reasoning, "user": Said, "commentary": Said}.get(self.recipient, Text)(text)    # a tool's: Text

    @staticmethod
    def constraint(prompt_tail: str, body: dict[str, Any], ends: tuple[str, ...], calls: bool) -> dict[str, Any]:
        """`body` after the messages the template writes before it — reasoning, then commentary, each optional —
        and in a message of its own: calls carry their header (atem@1); anything else is the answer (to `user`), as
        is the alternative to optional calls (auto with a strict tool or no parallel calls)."""
        if Muse(prompt_tail).state != "header":
            return body
        free = {"type": "any_text", "excludes": [EOM, START]}
        answer = lambda content: _tag(f" to=user{MESSAGE}", content, "")                  # noqa: E731
        if not calls:
            body = answer(body)
        elif body["type"] == "triggered_tags" and not body["at_least_one"]:
            body = {"type": "or", "elements": [answer(free), body | {"at_least_one": True}]}
        before = [_tag(f" to={r}{MESSAGE}", free, NEXT) for r in ("self", "commentary")]
        return {"type": "or", "elements": [{"type": "sequence", "elements": [*pre, body]} if pre else body
                                           for pre in (before, before[:1], before[1:], [])]}


# -- tool calls --------------------------------------------------------------------------------------------------------

def _parameters(tool: dict[str, Any]) -> dict[str, Any]:
    return tool["function"].get("parameters") or {"type": "object"}


def _arguments(tool: dict[str, Any], style: str) -> dict[str, Any]:
    return {"type": "json_schema", "schema": _parameters(tool), "strict": bool(tool["function"].get("strict"))} | (
        {"style": style} if style != "json" else {})


class _Until:
    """Text held until one of `markers` appears, kept as pieces and searched only where a marker may newly start: a
    string grown piece by piece is copied on every piece, which made a long call cost quadratic time."""

    def __init__(self, markers: tuple[str, ...]) -> None:
        self.markers, self.reach = markers, max(map(len, markers)) - 1
        self.parts: list[str] = []
        self.tail = ""                                       # the last `reach` characters held

    def push(self, text: str) -> tuple[str, str, str] | None:
        """(the held text before the first marker, the marker, the text after it) once one has appeared."""
        window = self.tail + text
        hits = [(i, m) for m in self.markers if (i := window.find(m)) >= 0]
        if not hits:
            self.hold(text)
            return None
        i, marker = min(hits)
        held = "".join(self.parts) + text
        i += len(held) - len(window)
        self.parts, self.tail = [], ""
        return held[:i], marker, held[i + len(marker):]

    def hold(self, text: str) -> None:
        """Hold `text` without searching it (it was)."""
        self.parts.append(text)
        self.tail = (self.tail + text)[-self.reach:] if self.reach else ""

    def text(self) -> str:
        return "".join(self.parts)


_JSON = json.JSONDecoder()


class Hermes:
    """hermes@1 (Qwen3): `<tool_call>\\n{"name": …, "arguments": {…}}\\n</tool_call>`. A call is parsed when it closes
    (or the text ends): its body is read as one JSON value — a </tool_call> inside one of its strings does not close
    it — followed by whitespace; a body that is not such a call stays text. Its arguments are then known JSON."""

    opener = CALL

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self.buf, self.calls = "", 0
        self.body: _Until | None = None                     # inside a call: its body, until </tool_call>

    def channel(self) -> str:
        return "text" if self.body is None else "tool"

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        out: list[ParseEvent] = []
        while True:
            if self.body is None:
                before, marker, rest = _split(self.buf + text, (CALL,), final)
                if before:
                    out.append(Text(before))
                if marker is None:
                    self.buf = rest
                    return out
                self.buf, self.body, text = "", _Until((END_CALL,)), rest
            hit = self.body.push(text)
            if hit is None and not final:
                return out
            body, end, text = hit or (self.body.text(), "", "")
            call, cut = _hermes(body)
            if cut and end:                                  # the </tool_call> was inside a string: read on
                self.body.hold(body + end)
                continue
            self.body = None
            if call:
                out += [ToolCallStart(self.calls, call[0]), ToolArgsDelta(self.calls, call[1]), ToolCallEnd(self.calls)]
                self.calls += 1
            else:
                out.append(Text(CALL + body + end))

    @staticmethod
    def call(tool: dict[str, Any]) -> dict[str, Any]:
        """The constraint of one call to `tool`, as the template writes it (`Q3T:60-68`)."""
        name = json.dumps(tool["function"]["name"], ensure_ascii=False)
        return _tag(f'{CALL}\n{{"name": {name}, "arguments": ', _arguments(tool, "json"), f"}}\n{END_CALL}")


def _hermes(body: str) -> tuple[tuple[str, str] | None, bool]:
    """A hermes call's body as (name, arguments as JSON) or None, and whether it ends inside a JSON string."""
    try:
        call, end = _JSON.raw_decode(body, len(body) - len(body.lstrip()))
        args = call.get("arguments", {})
        args = json.loads(args) if isinstance(args, str) else args
    except json.JSONDecodeError as e:
        return None, e.msg.startswith("Unterminated string")
    except (ValueError, AttributeError):
        return None, False
    if body[end:].strip() or not isinstance(call.get("name"), str) or not isinstance(args, dict):
        return None, False
    return (call["name"], json.dumps(args, ensure_ascii=False)), False


class QwenXML:
    """qwen_xml@2 (Qwen3.6+, 3.8): `<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n…
    </function>\\n</tool_call>`. The arguments stream as JSON a parameter at a time (`{` at the function, each
    `"key": value` when its parameter closes, `}` at the end), each value typed by the tool's schema. The template
    writes strings raw and other values as JSON (`tojson`); a value that does not read as one of its schema's types
    stays a string."""

    opener = CALL
    python = False                                           # values may be Python's True / False / None

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self.properties = {t["function"]["name"]: _parameters(t).get("properties") for t in tools}
        self.state, self.buf, self.calls = "text", "", 0
        self.function, self.key, self.n_args = "", "", 0
        self.held = _Until((PARAMETER,))                     # the text of a call's parameters, until a marker

    def channel(self) -> str:
        return "text" if self.state == "text" else "tool"

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        out: list[ParseEvent] = []
        while True:
            if self.state == "text":
                before, marker, rest = _split(self.buf + text, (CALL,), final)
                if before:
                    out.append(Text(before))
                if marker is None:
                    self.buf = rest
                    return out
                self.state, self.buf, text = "call", "", rest
            elif self.state == "call":                       # after <tool_call>: <function=NAME>
                self.buf, text = self.buf + text, ""
                head = self.buf.lstrip()
                if head.startswith(FUNCTION) and (gt := head.find(">")) >= 0:
                    self.function, self.n_args, self.buf, text = head[len(FUNCTION):gt], 0, "", head[gt + 1:]
                    out += [ToolCallStart(self.calls, self.function), ToolArgsDelta(self.calls, "{")]
                    self._expect("args")
                elif (FUNCTION.startswith(head) or head.startswith(FUNCTION)) and not final:
                    return out
                else:                                        # not a call after all
                    out.append(Text(CALL))
                    self.state = "text"
            elif self.state == "close":                      # after </function>: </tool_call>
                self.buf, text = self.buf + text, ""
                head = self.buf.lstrip()
                if head.startswith(END_CALL):
                    self.buf = head[len(END_CALL):]
                elif END_CALL.startswith(head) and not final:
                    return out
                self.state = "text"
            else:                                            # args, a parameter's key or its value
                hit = self.held.push(text)
                if hit is None:
                    if not final:
                        return out
                    hit, self.state = ("", END_CALL, ""), "args"   # the text ended in the call: a cut parameter is lost
                before, marker, text = hit
                if self.state == "key":
                    self.key = before
                    self._expect("value")
                elif self.state == "value":
                    sep, pair = ", " if self.n_args else "", [json.dumps(v, ensure_ascii=False) for v in (
                        self.key, self._value(self.key, before))]
                    out.append(ToolArgsDelta(self.calls, f"{sep}{pair[0]}: {pair[1]}"))
                    self.n_args += 1
                    self._expect("args")
                elif marker == PARAMETER:
                    self._expect("key")
                else:                                        # </function>, or </tool_call> without it
                    out += [ToolArgsDelta(self.calls, "}"), ToolCallEnd(self.calls)]
                    self.calls += 1
                    self.state = "close" if marker == END_FUNCTION else "text"

    def _expect(self, state: str) -> None:
        self.state = state
        self.held = _Until({"args": (PARAMETER, END_FUNCTION, END_CALL), "key": (">",),
                            "value": (END_PARAMETER,)}[state])

    def _value(self, key: str, text: str) -> Any:
        text = text.removeprefix("\n").removesuffix("\n")   # the template's newlines around a value
        properties = self.properties.get(self.function)
        types = _types(properties.get(key) if isinstance(properties, dict) else None)
        if types == {"string"}:
            return text
        try:
            value = _PYTHON[text] if self.python and text in _PYTHON else json.loads(text)
        except ValueError:
            return text
        return value if not types or _kinds(value) & types else text

    @staticmethod
    def call(tool: dict[str, Any]) -> dict[str, Any]:
        """The constraint of one call to `tool`, as the template writes it (`Q35T:112-127`); xgrammar's `qwen_xml`
        style writes values as JSON (strings raw), which both versions read."""
        begin = f"{CALL}\n{FUNCTION}{tool['function']['name']}>\n"
        return _tag(begin, _arguments(tool, "qwen_xml"), f"\n{END_FUNCTION}\n{END_CALL}")


_PYTHON = {"True": True, "False": False, "None": None}


class QwenXMLString(QwenXML):
    """qwen_xml@1 (Qwen3.5): values as its template writes them, Jinja's `| string` — Python's True / False / None;
    mappings and sequences as JSON (`Q35T:120-124`)."""

    python = True


def _types(schema: Any) -> set[str]:
    """The JSON types a value of `schema` may have, as far as `type`, `enum`, `const` and `anyOf` / `oneOf` tell
    (none: any)."""
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    types = {t} if isinstance(t, str) else set(t) if isinstance(t, list) else set()
    lists = lambda *keys: [v for k in keys if isinstance(schema.get(k), list) for v in schema[k]]  # noqa: E731
    for value in lists("enum") + ([schema["const"]] if "const" in schema else []):
        types |= _kinds(value)
    for branch in lists("anyOf", "oneOf"):
        types |= _types(branch)
    return types


def _kinds(value: Any) -> set[str]:
    if isinstance(value, bool):
        return {"boolean"}
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return {"integer", "number"}
    return {{float: "number", str: "string", list: "array", dict: "object", type(None): "null"}[type(value)]}


ARG_KEY, END_ARG_KEY, ARG_VALUE, END_ARG_VALUE = "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"


class GlmXML(QwenXML):
    """glm_xml@1 (GLM-5.3-Flash, docs/dev/v1-glm.md D13): `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE
    </arg_value>…</tool_call>`, no newlines. The arguments stream as JSON a pair at a time, as qwen_xml@2's: the
    template writes strings raw and other values as JSON (`tojson`); a value that does not read as one of its
    schema's types stays a string. Without a schema type, a raw string that parses as JSON (`123`, `true`) reads as
    typed: the format writes strings unquoted, so it cannot tell them apart."""

    MARKERS = {"name": (ARG_KEY, END_CALL), "args": (ARG_KEY, END_CALL), "key": (END_ARG_KEY,),
               "open": (ARG_VALUE,), "value": (END_ARG_VALUE,)}

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        out: list[ParseEvent] = []
        while True:
            if self.state == "text":
                before, marker, rest = _split(self.buf + text, (CALL,), final)
                if before:
                    out.append(Text(before))
                if marker is None:
                    self.buf = rest
                    return out
                self.buf, text, self.n_args = "", rest, 0
                self._expect("name")
            hit = self.held.push(text)
            if hit is None:
                if not final:
                    return out
                if self.state != "name":                     # the text ended in the call: what it has, closed
                    out += [ToolArgsDelta(self.calls, "}"), ToolCallEnd(self.calls)]
                    self.calls += 1
                else:
                    out.append(Text(CALL + self.held.text()))
                self.state = "text"
                return out
            before, marker, text = hit
            if self.state == "name":
                self.function = before.strip()
                out += [ToolCallStart(self.calls, self.function), ToolArgsDelta(self.calls, "{")]
            elif self.state == "key":
                self.key = before
            elif self.state == "value":
                sep, pair = ", " if self.n_args else "", [json.dumps(v, ensure_ascii=False) for v in (
                    self.key, self._value(self.key, before))]
                out.append(ToolArgsDelta(self.calls, f"{sep}{pair[0]}: {pair[1]}"))
                self.n_args += 1
            if marker == END_CALL:
                out += [ToolArgsDelta(self.calls, "}"), ToolCallEnd(self.calls)]
                self.calls, self.state = self.calls + 1, "text"
                continue
            self._expect({ARG_KEY: "key", END_ARG_KEY: "open", ARG_VALUE: "value", END_ARG_VALUE: "args"}[marker])

    def _expect(self, state: str) -> None:
        self.state = state
        self.held = _Until(self.MARKERS[state])

    def _value(self, key: str, text: str) -> Any:
        properties = self.properties.get(self.function)
        types = _types(properties.get(key) if isinstance(properties, dict) else None)
        if types == {"string"}:
            return text
        try:
            value = json.loads(text)
        except ValueError:
            return text
        return value if not types or _kinds(value) & types else text

    @staticmethod
    def call(tool: dict[str, Any]) -> dict[str, Any]:
        """The constraint of one call to `tool`: its name, then its arguments' pairs as free text that cannot close
        the call early (the GLM pair format has no schema-driven grammar in xgrammar's styles yet)."""
        return _tag(f"{CALL}{tool['function']['name']}", {"type": "any_text", "excludes": [END_CALL]}, END_CALL)


CALLS, END_CALLS, INVOKE, END_INVOKE = "<atem:function_calls>", "</atem:function_calls>", '<atem:invoke name="', \
    "</atem:invoke>"
ATEM_PARAMETER, END_ATEM_PARAMETER = '<atem:parameter name="', "</atem:parameter>"
_HEADER = (("<|", "< |"), ("<image>", "< image>"), ("<video>", "< video>"), ("\r", " "), ("\n", " "))   # esc_header
_ATTR = (("&", "&amp;"), ('"', "&quot;"), ("'", "&#39;"), ("<", "&lt;"), (">", "&gt;"))   # esc_attr, after it
_UNATTR = tuple((b, a) for a, b in reversed(_ATTR))


def _replaced(text: str, pairs: Any) -> str:
    for a, b in pairs:
        text = text.replace(a, b)
    return text


class Atem(GlmXML):
    """atem@1 (Muse Glimmer 1.5, D6): a call message's body (muse@1 drops its header `to=NAME<|message|>`),
    `<atem:function_calls>\\n<atem:invoke name="NAME">\\n<atem:parameter name="KEY">VALUE</atem:parameter>\\n…
    </atem:invoke>\\n</atem:function_calls>`; parallel calls are consecutive messages. Names and keys are written
    escaped as XML attributes (`esc_attr`), values as glm_xml@1's: strings raw, others as JSON
    (`response_template`'s `allow_non_json`: a value that does not read as one of its schema's types stays a
    string). The constraint holds the recipient header, so it names the tool; the arguments are free text that
    cannot close the call early (no xgrammar style writes this format)."""

    opener = " to="                                          # every call's header (a triggered tag starts with it)
    raw: str | None = None
    MARKERS = {"calls": (INVOKE, END_CALLS), "name": ('">',), "args": (ATEM_PARAMETER, END_INVOKE, END_CALLS),
               "key": ('">',), "value": (END_ATEM_PARAMETER,)}

    def feed(self, text: str, final: bool = False) -> list[ParseEvent]:
        out: list[ParseEvent] = []
        while True:
            if self.state == "text":
                before, marker, rest = _split(self.buf + text, (CALLS,), final)
                if before:
                    out.append(Text(before))
                if marker is None:
                    self.buf = rest
                    return out
                self.buf, text, self.raw = "", rest, CALLS   # `raw`: the block's text until its first call starts
                self._expect("calls")
            hit = self.held.push(text)
            if hit is None:
                if not final:
                    return out
                if self.state in ("args", "key", "value"):   # the text ended in a call: what it has, closed
                    out += [ToolArgsDelta(self.calls, "}"), ToolCallEnd(self.calls)]
                    self.calls += 1
                elif self.raw is not None:                   # a block with no call is text
                    out.append(Text(self.raw + self.held.text()))
                self.state = "text"
                return out
            before, marker, text = hit
            if self.state == "calls":
                if marker == INVOKE:
                    self.raw = None if self.raw is None else self.raw + before + marker
                    self._expect("name")
                else:                                        # the block's end
                    out += [Text(self.raw + before + marker)] if self.raw is not None else []
                    self.state = "text"
            elif self.state == "name":
                self.function, self.n_args, self.raw = _replaced(before, _UNATTR), 0, None
                out += [ToolCallStart(self.calls, self.function), ToolArgsDelta(self.calls, "{")]
                self._expect("args")
            elif self.state == "key":
                self.key = _replaced(before, _UNATTR)
                self._expect("value")
            elif self.state == "value":
                sep, pair = ", " if self.n_args else "", [json.dumps(v, ensure_ascii=False) for v in (
                    self.key, self._value(self.key, before))]
                out.append(ToolArgsDelta(self.calls, f"{sep}{pair[0]}: {pair[1]}"))
                self.n_args += 1
                self._expect("args")
            elif marker == ATEM_PARAMETER:
                self._expect("key")
            else:                                            # </atem:invoke>, or the block's end without it
                out += [ToolArgsDelta(self.calls, "}"), ToolCallEnd(self.calls)]
                self.calls += 1
                if marker == END_INVOKE:
                    self._expect("calls")
                else:
                    self.state = "text"

    @staticmethod
    def call(tool: dict[str, Any]) -> dict[str, Any]:
        """The constraint of one call message to `tool`, its header included, as the template writes it."""
        header = _replaced(tool["function"]["name"], _HEADER)
        begin = f'{Atem.opener}{header}{MESSAGE}{CALLS}\n{INVOKE}{_replaced(header, _ATTR)}">\n'
        return _tag(begin, {"type": "any_text", "excludes": [END_INVOKE]}, f"{END_INVOKE}\n{END_CALLS}")


REASONING = {"think@1": Think, "muse@1": Muse}
TOOLS = {"hermes@1": Hermes, "qwen_xml@1": QwenXMLString, "qwen_xml@2": QwenXML, "glm_xml@1": GlmXML,
         "atem@1": Atem}
