"""The HTTP frontend (docs/dev/m05-grammar.md D7): its three dialects over a scripted fake engine and a byte-level toy
tokenizer (CPU only, no model); the format parsers and constraint builders model-free (constraints checked and
compiled by grammar.xgrammar); the Qwen bundles' formats with the real templates; Muse Glimmer's turns in every
dialect and round trips over its real tokenizer and template; round trips on a tiny Qwen3 (CPU) and on Qwen3-0.6B
(GPU)."""
import asyncio
import dataclasses
import json
import pathlib
import random
import re
import types

import holon_plugins.frontends.http as http_frontend
import pytest
from fastapi.testclient import TestClient
from holon.api import Logprobs, Manifest, Reasoning, SamplingParams, Text, TokenDelta, ToolArgsDelta, ToolCallStart
from holon_plugins.frontends.http.app import build_app
from holon_plugins.frontends.http.detok import Detokenizer
from holon_plugins.frontends.http.formats import TOOLS, Muse, Think
from holon_plugins.frontends.http.pipeline import KEY, Chat, Conversation, Parse
from holon_plugins.frontends.http.web import BadRequest

EOS, STOP = 256, 257                       # ids past the 256 byte tokens
SPECIAL = {EOS: "<|eos|>", STOP: "<|stop|>", 258: "<|start|>", 259: "<|message|>", 260: "<|eom|>"}   # + Muse's
OUTPUTS = ["Hello, wörld! 你好 🙂", "Second answer"]   # sequence i of a request generates OUTPUTS[i], then EOS


class ByteTokenizer:
    """One token per UTF-8 byte, so every multi-byte character is split across tokens; a `SPECIAL` one token."""

    eos_token_ids = frozenset({EOS})
    ids = {s: i for i, s in SPECIAL.items()}

    def encode(self, text: str) -> list[int]:
        parts = re.split("(" + "|".join(map(re.escape, self.ids)) + ")", text)
        return [t for part in parts for t in ([self.ids[part]] if part in self.ids else part.encode())]

    def decode(self, ids: list[int]) -> str:
        out, run = [], bytearray()
        for i in ids:
            if i in SPECIAL:
                out += [run.decode(errors="replace"), SPECIAL[i]]
                run.clear()
            else:
                run.append(i)
        return "".join(out) + run.decode(errors="replace")


class Bundle:
    """A template of `<role>content` turns; `tail` ends the prompt (e.g. an opened `<think>`)."""

    model_name = "toy"
    tokenizer = ByteTokenizer()

    def __init__(self, tool_format=None, reasoning_format=None, tail=""):
        self.tool_format, self.reasoning_format, self.tail = tool_format, reasoning_format, tail
        self.rendered = []

    def render_chat(self, messages, tools=None, add_generation_prompt=True, **kw):
        self.rendered.append((messages, tools, kw))
        text = "".join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)
        return self.tokenizer.encode(text + "<assistant>" + self.tail)



class FakeEngine:
    """Streams `outputs` (OUTPUTS) one token per delta, round-robin over the `n` sequences, like the engine:
    max_tokens and stop ids finish a sequence, the EOS/stop token is part of the last delta, prompt logprobs come
    with sequence 0's first delta. Prompts longer than `max_prompt` are rejected; `endless` never finishes; with
    `fail_after`, the request fails (kind "engine") after that many steps; with `pause`, it is quiet that many seconds
    after its first step."""

    def __init__(self, max_prompt=64, endless=False, outputs=OUTPUTS, fail_after=None, pause=0.0, cached=None):
        self.max_prompt, self.endless, self.outputs, self.fail_after = max_prompt, endless, outputs, fail_after
        self.pause, self.cached = pause, cached        # `cached`: the prefix hit each sequence's first delta reports
        self.requests, self.aborted = [], []

    async def generate(self, token_ids, params: SamplingParams, rid=None, resume_output=0):
        self.requests.append((token_ids, params, rid))
        if len(token_ids) > self.max_prompt:
            yield TokenDelta(rid, [], finish_reason="error", error=f"prompt of {len(token_ids)} tokens is too long",
                             kind="client")
            return
        if token_ids in (list(b"busy"), list(b"fail")):        # the server is busy; the engine failed
            kind = "busy" if token_ids == list(b"busy") else None
            yield TokenDelta(rid, [], finish_reason="error", error="no", kind=kind)
            return
        if self.endless:
            while True:
                await asyncio.sleep(0.001)
                yield TokenDelta(rid, [ord("a")])
        seqs = [self._script(self.outputs[i % len(self.outputs)], params) for i in range(params.n)]
        for step in range(max(map(len, seqs))):
            if step == self.fail_after:
                yield TokenDelta(rid, [], finish_reason="error", error="matcher refused", kind="engine")
                return
            if step == 1:
                await asyncio.sleep(self.pause)
            for i, seq in enumerate(seqs):
                if step < len(seq):
                    token, reason = seq[step]
                    yield TokenDelta(rid, [token], index=i, logprobs=self._lp([token], params.logprobs),
                                     prompt_logprobs=self._lp(token_ids[1:], params.prompt_logprobs)
                                     if i == 0 and step == 0 else None, finish_reason=reason,
                                     cached_tokens=self.cached + i if step == 0 and self.cached is not None else None)
            await asyncio.sleep(0)

    @staticmethod
    def _script(text, p):                 # `text`, or token ids
        out = []
        for t in [*(text.encode() if isinstance(text, str) else text), EOS]:
            reason = "stop" if t == EOS or t in p.stop_token_ids else None
            if not reason and p.max_tokens is not None and len(out) + 1 >= p.max_tokens:
                reason = "length"
            out.append((t, reason))
            if reason:
                return out

    @staticmethod
    def _lp(ids, k):
        if k is None:
            return None
        return Logprobs([-0.5] * len(ids), [[t, 0][:k] for t in ids], [[-0.5, float("-inf")][:k] for _ in ids])

    async def abort(self, rid):
        await asyncio.sleep(0.01)          # a real client awaits IPC: the abort must survive cancellation
        self.aborted.append(rid)

    async def stats(self):
        return {"waiting": 0, "running": 1}


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def bundle():
    return Bundle()


@pytest.fixture
def http(engine, bundle):
    return TestClient(build_app(engine, bundle))


def _events(resp):
    lines = [line for line in resp.text.split("\n\n") if line]
    assert all(line.startswith("data: ") for line in lines) and lines[-1] == "data: [DONE]"
    return [json.loads(line[6:]) for line in lines[:-1]]


# -- detokenization ---------------------------------------------------------------------------------------------------

def test_detok_releases_only_complete_characters():
    tok = ByteTokenizer()
    text = "naïve 你好 🙂!"
    d = Detokenizer(tok, tok.encode("prompt"))
    pieces = [d.push([t]) for t in tok.encode(text)]
    assert "".join(pieces) == text and not any("�" in p for p in pieces)
    assert pieces[tok.encode(text).index(0xF0)] == ""               # first byte of the 4-byte emoji: held back
    d = Detokenizer(tok)
    assert d.push(tok.encode("ok")) == "ok" and d.push([0xE4]) == ""
    assert d.push([], final=True) == "�"                       # an incomplete tail is released at the end


def test_detok_matches_full_decode_with_real_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-0.6B tokenizer not cached")
    text = "Ünïcödé — 日本語のテキスト, emoji 👩‍💻🙂, and code: `x = {'a': 1}`\n"
    ids = tok.encode(text)
    d = Detokenizer(tok, tok.encode("Say:"))
    pieces = [d.push([t]) for t in ids]
    assert "".join(pieces) + d.push([], final=True) == tok.decode(ids)
    assert not any("�" in p for p in pieces)


# -- completions ------------------------------------------------------------------------------------------------------

def test_completion(http, engine):
    r = http.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 100})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion" and body["model"] == "toy"
    (choice,) = body["choices"]
    assert choice["text"] == OUTPUTS[0] and choice["finish_reason"] == "stop" and choice["logprobs"] is None
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": len(OUTPUTS[0].encode()) + 1,
                             "total_tokens": 2 + len(OUTPUTS[0].encode()) + 1, "prompt_tokens_details": {
                                 "cached_tokens": 0}}
    assert engine.requests[0][0] == [ord("H"), ord("i")] and engine.aborted == []


def test_completion_token_prompts_batch_and_length(http, engine):
    r = http.post("/v1/completions", json={"prompt": [[1, 2], [3]], "max_tokens": 5, "n": 2})
    choices = r.json()["choices"]
    assert [c["index"] for c in choices] == [0, 1, 2, 3]
    assert [c["text"] for c in choices] == [OUTPUTS[0][:5], OUTPUTS[1][:5]] * 2
    assert all(c["finish_reason"] == "length" for c in choices)
    assert [req[0] for req in engine.requests] == [[1, 2], [3]]
    assert r.json()["usage"]["prompt_tokens"] == 3 and r.json()["usage"]["completion_tokens"] == 20


@pytest.mark.parametrize("stream", [False, True])
def test_return_token_ids_covers_every_generated_token(http, engine, stream):
    """Clients counting tokens (the bench's HTTP backend) get every token id, in a chunk per engine delta — even
    a delta whose bytes complete no character yet."""
    r = http.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 100, "stream": stream,
                                           "return_token_ids": True})
    choices = [c for e in _events(r) for c in e["choices"]] if stream else r.json()["choices"]
    ids = [t for c in choices for t in c["token_ids"]]
    assert bytes(ids[:-1]).decode() == OUTPUTS[0] and "".join(c["text"] for c in choices) == OUTPUTS[0]
    assert "token_ids" not in http.post("/v1/completions", json={"prompt": "Hi"}).json()["choices"][0]


@pytest.mark.parametrize("stream", [False, True])
def test_stop_string_across_tokens(http, engine, stream):
    # "wö" spans three byte tokens; the stop is found mid-character and the engine request is aborted.
    r = http.post("/v1/completions", json={"prompt": "Hi", "stop": ["xyz", "wö"], "stream": stream, "max_tokens": 100})
    if stream:
        chunks = [e["choices"][0] for e in _events(r)]
        text, reason = "".join(c["text"] for c in chunks), chunks[-1]["finish_reason"]
    else:
        text, reason = r.json()["choices"][0]["text"], r.json()["choices"][0]["finish_reason"]
    assert (text, reason) == ("Hello, ", "stop")
    assert engine.aborted == [engine.requests[0][2]]


def test_stop_string_in_one_choice_keeps_the_other(http, engine):
    r = http.post("/v1/completions", json={"prompt": "Hi", "n": 2, "stop": "ond", "max_tokens": 100})
    assert [c["text"] for c in r.json()["choices"]] == [OUTPUTS[0], "Sec"]
    assert engine.aborted == []                        # the engine had finished both by the time we stopped reading


def test_null_means_default(http, engine):
    r = http.post("/v1/completions", json={"prompt": "Hi", "temperature": None, "n": None, "stream": None,
                                           "stop_token_ids": None, "max_tokens": None, "stop": None})
    assert r.status_code == 200
    p = engine.requests[0][1]
    assert (p.temperature, p.n, p.stop_token_ids, p.max_tokens) == (1.0, 1, (), None)


def test_stop_token_ids_and_params(http, engine):
    r = http.post("/v1/completions", json={
        "prompt": "Hi", "stop_token_ids": [ord(",")], "temperature": 0, "top_p": 0.9, "top_k": -1, "min_p": 0.1,
        "seed": 7, "ignore_eos": True, "max_tokens": 50})
    assert r.json()["choices"][0]["text"] == "Hello" and r.json()["choices"][0]["finish_reason"] == "stop"
    p = engine.requests[0][1]
    assert (p.temperature, p.top_p, p.top_k, p.min_p, p.seed, p.ignore_eos, p.max_tokens, p.stop_token_ids) == (
        0, 0.9, 0, 0.1, 7, True, 50, (ord(","),))
    assert p.logprobs is None and p.prompt_logprobs is None


def test_completion_echo_logprobs(http, engine):
    r = http.post("/v1/completions", json={"prompt": "Hey", "echo": True, "logprobs": 1, "max_tokens": 2})
    (choice,) = r.json()["choices"]
    assert choice["text"] == "Hey" + OUTPUTS[0][:2]
    lp = choice["logprobs"]
    assert lp["tokens"] == list("Hey" + OUTPUTS[0][:2])
    assert lp["token_logprobs"] == [None, -0.5, -0.5, -0.5, -0.5]
    assert lp["top_logprobs"][0] is None and lp["top_logprobs"][1] == {"e": -0.5}
    assert lp["text_offset"] == [0, 1, 2, 3, 4]
    assert engine.requests[0][1].prompt_logprobs == 1 and engine.requests[0][1].logprobs == 1


def test_completion_stream_logprobs_offsets(http):
    r = http.post("/v1/completions", json={"prompt": "Hi", "logprobs": 2, "max_tokens": 3, "stream": True})
    lps = [e["choices"][0]["logprobs"] for e in _events(r)]
    assert [o for lp in lps for o in lp["text_offset"]] == [0, 1, 2]
    assert all(len(top) == 2 for lp in lps for top in lp["top_logprobs"])


# -- chat -------------------------------------------------------------------------------------------------------------

def test_chat(http, bundle):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    r = http.post("/v1/chat/completions", json={
        "model": "toy", "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], "tools": tools,
        "chat_template_kwargs": {"enable_thinking": False}})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": OUTPUTS[0]}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert bundle.rendered[-1] == ([{"role": "user", "content": "Hi"}], tools, {"enable_thinking": False})   # after
    # the template's effort probes (`Efforts`: thinking off, read once)
    assert body["usage"]["prompt_tokens"] == len("<user>Hi<assistant>")


def test_developer_messages_are_system_messages(http, bundle):
    """OpenAI's `developer` role (sent by pi for reasoning models) reaches the template as `system`: a leading run
    holding one joins one system prompt, a later one stays a later system message; Responses' instructions join it
    too; leading system messages alone are left as they are."""
    messages = [{"role": "system", "content": "A"}, {"role": "developer", "content": "B"},
                {"role": "user", "content": "Hi"}, {"role": "developer", "content": "C"}]
    assert http.post("/v1/chat/completions", json={"messages": messages}).status_code == 200
    assert bundle.rendered[-1][0] == [{"role": "system", "content": "A\nB"}, {"role": "user", "content": "Hi"},
                                      {"role": "system", "content": "C"}]
    assert http.post("/v1/responses", json={"instructions": "A", "input": [
        {"role": "developer", "content": "B"}, {"role": "user", "content": "Hi"}]}).status_code == 200
    assert bundle.rendered[-1][0] == [{"role": "system", "content": "A\nB"}, {"role": "user", "content": "Hi"}]
    two = [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, {"role": "user", "content": "Hi"}]
    assert http.post("/v1/chat/completions", json={"messages": two}).status_code == 200
    assert bundle.rendered[-1][0] == two


class EffortBundle(Bundle):
    """A template with effort levels and no off switch, as Muse Glimmer's: it refuses any other level and writes the
    one it gets."""

    def render_chat(self, messages, tools=None, add_generation_prompt=True, **kw):
        if kw.get("reasoning_effort", "xhigh") not in ("low", "medium", "xhigh"):
            raise ValueError(f"Unexpected reasoning effort {kw['reasoning_effort']}")
        ids = super().render_chat(messages, tools, add_generation_prompt, **kw)
        return [*ids, *self.tokenizer.encode(kw.get("reasoning_effort", ""))]


class SwitchBundle(EffortBundle):
    """Levels and an off switch, as Qwen3.8's."""

    def render_chat(self, messages, tools=None, add_generation_prompt=True, **kw):
        ids = super().render_chat(messages, tools, add_generation_prompt, **kw)
        return ids + self.tokenizer.encode("/no_think" if kw.get("enable_thinking") is False else "")


@pytest.mark.parametrize("bundle_type", [EffortBundle, SwitchBundle, Bundle])
def test_reasoning_effort_reaches_the_template(bundle_type):
    """Each dialect's effort field sets the template's level: a level the template takes as it is, another one of
    the clients' scale as the nearest it takes (`minimal` the lowest), anything else a 400 naming the levels; none
    keeps the template's default, and `chat_template_kwargs` wins. A template without levels ignores the scale. No
    reasoning — OpenAI's `none`, Anthropic's `disabled`, `enable_thinking: false` — turns thinking off, and where the
    template has levels but no off switch asks for the lowest level too, unless an effort is given (D7)."""
    bundle = bundle_type()
    http = TestClient(build_app(FakeEngine(max_prompt=4096), bundle))
    user = [{"role": "user", "content": "Hi"}]

    def chat(**fields):
        r = http.post("/v1/chat/completions", json={"messages": user} | fields)
        return r.status_code, bundle.rendered[-1][2] if r.status_code == 200 else r.json()["error"]["message"]

    def messages(**fields):
        assert http.post("/v1/messages", json={"max_tokens": 8, "messages": user} | fields).status_code == 200
        return bundle.rendered[-1][2]

    levels = bundle_type is not Bundle
    assert chat() == (200, {})
    for asked, level in (("medium", "medium"), ("minimal", "low"), ("high", "xhigh"), ("max", "xhigh")):
        assert chat(reasoning_effort=asked) == (200, {"reasoning_effort": level} if levels else {})
    assert chat(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "low"}) == (
        200, {"reasoning_effort": "low"})
    off = {"enable_thinking": False} | ({"reasoning_effort": "low"} if bundle_type is EffortBundle else {})
    assert chat(reasoning_effort="none") == chat(chat_template_kwargs={"enable_thinking": False}) == (200, off)
    assert messages(thinking={"type": "disabled"}) == off
    assert chat(reasoning_effort="none", chat_template_kwargs={"reasoning_effort": "medium"}) == (
        200, {"enable_thinking": False, "reasoning_effort": "medium"})                # an effort given wins
    assert messages(thinking={"type": "disabled"}, output_config={"effort": "high"}) == {
        "enable_thinking": False} | ({"reasoning_effort": "xhigh"} if levels else {})
    status, message = chat(reasoning_effort="banana")
    assert status == 400 and "minimal, low, medium, high, xhigh, max" in message
    assert ("takes low, medium, xhigh" in message) == levels
    assert messages(output_config={"effort": "high"}) == ({"reasoning_effort": "xhigh"} if levels else {})
    r = http.post("/v1/responses", json={"input": "Hi", "reasoning": {"effort": "low"}})
    assert r.status_code == 200 and bundle.rendered[-1][2] == ({"reasoning_effort": "low"} if levels else {})


@pytest.mark.parametrize("opened", [True, False])
@pytest.mark.parametrize("stream", [False, True])
def test_usage_reports_the_prompt_tokens_the_cache_served_and_the_reasoning_tokens(stream, opened):
    """The engine's prefix hit (each sequence's first delta) in every dialect's usage, streamed or not: OpenAI's
    `prompt_tokens_details.cached_tokens` (the first sequence's; a batch's prompts summed), Responses'
    `input_tokens_details.cached_tokens`, Anthropic's `cache_read_input_tokens` with `input_tokens` the rest. The tokens
    generated while reasoning (its closing marker included) in OpenAI's `completion_tokens_details.reasoning_tokens`
    (every sequence's; text completions parse nothing and report none) and Responses'
    `output_tokens_details.reasoning_tokens`. The reasoning opened by the prompt, or by the model (whose `<think>`
    bytes but the last leave the parser undecided, so uncounted: a real tokenizer's marker is one token)."""
    tail, thought, answer = ("<think>\n", "", "\n\nHello") if opened else ("", "<think>", "\n\nHello")
    thought += "Let me see.</think>"
    n_thought = len(thought) - (0 if opened else len("<think"))
    http = TestClient(build_app(FakeEngine(max_prompt=4096, cached=4, outputs=[thought + answer]),
                                Bundle(reasoning_format="think@1", tail=tail)))
    user, opts = [{"role": "user", "content": "Hi"}], {"stream": stream} | (
        {"stream_options": {"include_usage": True}} if stream else {})

    def body(r):
        assert r.status_code == 200
        return _events(r)[-1] if stream else r.json()
    usage = body(http.post("/v1/chat/completions", json={"messages": user, "n": 2} | opts))["usage"]
    assert usage["prompt_tokens_details"] == {"cached_tokens": 4}
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 2 * n_thought}
    assert usage["completion_tokens"] == 2 * (len(thought + answer) + 1)
    if not stream:                                                 # a batch: one count per prompt
        usage = http.post("/v1/completions", json={"prompt": ["Hi", "Ho"], "max_tokens": 5}).json()["usage"]
        assert usage["prompt_tokens_details"] == {"cached_tokens": 8}
        assert "completion_tokens_details" not in usage
    r = http.post("/v1/responses", json={"input": "Hi", "stream": stream})
    usage = (_sse(r)[-1][1]["response"] if stream else r.json())["usage"]
    assert usage["input_tokens_details"] == {"cached_tokens": 4}
    assert usage["output_tokens_details"] == {"reasoning_tokens": n_thought}
    n_prompt = len("<user>Hi<assistant>" + tail)
    r = http.post("/v1/messages", json={"messages": user, "max_tokens": 8, "stream": stream})
    usage = _sse(r)[0][1]["message"]["usage"] if stream else r.json()["usage"]
    assert (usage["input_tokens"], usage["cache_read_input_tokens"]) == (n_prompt - 4, 4)


class SlowWarm(FakeEngine):
    """A warm (one token) still runs when the first turns that share its prefix arrive."""

    async def generate(self, token_ids, params, rid=None, resume_output=0):
        if params.max_tokens == 1:
            await asyncio.sleep(0.05)
        async for d in super().generate(token_ids, params, rid, resume_output):
            yield d


def test_new_conversations_started_together_warm_their_shared_prefix_once():
    """First turns sharing a long system prompt, sent at once through every dialect (K6): the prefix — the prompt up
    to where another user message would render differently — goes to the engine alone first (one greedy token) and
    once, the requests after it, each sent unchanged. A later first turn the cache still serves at least that hit
    goes straight on; one served less warms again, and a late report of the dropped warm changes nothing; a later
    turn or a short prefix never warms; warms the next request does not hit at all, three in a row, turn warming
    off."""
    import types

    import httpx
    from holon_plugins.frontends.http.warm import Warm

    system = "You are a careful agent. " * 4
    head = list(f"<system>{system}<user>".encode())
    engine = SlowWarm(max_prompt=4096, cached=len(head))
    app = build_app(engine, Bundle(), warm_prefix=64)

    async def send(*bodies):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            return await asyncio.gather(*(client.post(path, json=body) for path, body in bodies))

    def chat(task, system=system, turns=()):
        return "/v1/chat/completions", {"messages": [{"role": "system", "content": system}, *turns,
                                                     {"role": "user", "content": task}]}

    def warms():
        return [ids for ids, params, _ in engine.requests if params.max_tokens == 1]

    tasks = [chat("Task 1"), chat("Task 2"), ("/v1/messages", {"system": system, "max_tokens": 64, "messages": [
        {"role": "user", "content": "Task 3"}]}), ("/v1/responses", {"instructions": system, "input": "A task"})]
    answers = asyncio.run(send(*tasks))
    assert [r.status_code for r in answers] == [200] * 4
    assert answers[0].json()["choices"][0]["message"]["content"] == OUTPUTS[0]
    assert answers[2].json()["content"] == [{"type": "text", "text": OUTPUTS[0]}]
    (warm, warm_params, _), *firsts = engine.requests
    assert warm == head and (warm_params.temperature, warm_params.max_tokens) == (0.0, 1)
    assert sorted(bytes(ids).decode() for ids, _, _ in firsts) == [
        f"<system>{system}<user>{task}<assistant>" for task in ("A task", "Task 1", "Task 2", "Task 3")]
    asyncio.run(send(chat("Task 5"), chat("Next", turns=[{"role": "user", "content": "Hi"},
                                                         {"role": "assistant", "content": "Hello"}]),
                     chat("Task 6", system="Short.")))
    assert len(warms()) == 1                     # served, a later turn, a short prefix
    engine.cached -= 16
    asyncio.run(send(chat("Task 7")))            # served less: the cache dropped it
    asyncio.run(send(chat("Task 8")))
    assert warms() == [head, head]
    engine.cached = 0
    for i in range(OFF := 4):
        asyncio.run(send(chat("Task", system=system + f"Other {i}.")))
    assert len(warms()) == 2 + OFF - 1
    assert TestClient(app).get("/metrics").json()["prefix_warms"] == 2 + OFF - 1

    warm = Warm(engine, 4, {})                   # a late report of a dropped warm
    prompt = types.SimpleNamespace(ids=list(range(10)), prefix=lambda: list(range(8)))
    old = asyncio.run(warm.ready(prompt))
    warm.report(old, 8)
    warm.report(old, 0)
    new = asyncio.run(warm.ready(prompt))
    warm.report(old, 0)
    assert new is not old and warm.warmed[new.key] is new and warm.missed == 0


def test_chat_stream_n2_usage(http):
    r = http.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "n": 2, "stream": True,
        "stream_options": {"include_usage": True}})
    events = _events(r)
    assert all(e["object"] == "chat.completion.chunk" for e in events)
    usage = events.pop()
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == sum(len(o.encode()) + 1 for o in OUTPUTS)
    for i, out in enumerate(OUTPUTS):
        chunks = [e["choices"][0] for e in events if e["choices"][0]["index"] == i]
        assert chunks[0]["delta"]["role"] == "assistant"
        assert "".join(c["delta"].get("content", "") for c in chunks) == out
        assert [c["finish_reason"] for c in chunks][-1] == "stop" and chunks[-1]["delta"] == {}
        assert not any("�" in c["delta"].get("content", "") for c in chunks)


def test_chat_logprobs(http, engine):
    r = http.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "logprobs": True, "top_logprobs": 2,
        "max_completion_tokens": 4, "max_tokens": 99})
    content = r.json()["choices"][0]["logprobs"]["content"]
    assert [c["token"] for c in content] == list(OUTPUTS[0][:4])
    assert all(c["logprob"] == -0.5 and len(c["top_logprobs"]) == 2 for c in content)
    assert content[0]["bytes"] == [ord("H")] and content[0]["top_logprobs"][0]["token"] == "H"
    assert content[0]["top_logprobs"][1]["logprob"] == -9999           # a masked token: JSON has no -inf
    assert engine.requests[0][1].max_tokens == 4 and engine.requests[0][1].logprobs == 2


# -- errors -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
def test_rejected_request_status_follows_the_error_kind(http, stream):
    r = http.post("/v1/completions", json={"prompt": "x" * 100, "stream": stream})
    assert r.status_code == 400 and "too long" in r.json()["error"]["message"]
    r = http.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 100}],
                                                "stream": stream})
    assert r.status_code == 400 and "too long" in r.json()["error"]["message"]
    assert http.post("/v1/completions", json={"prompt": "busy", "stream": stream}).status_code == 503
    assert http.post("/v1/completions", json={"prompt": "fail", "stream": stream}).status_code == 500


@pytest.mark.parametrize("body", [
    {"prompt": "Hi", "logit_bias": {"1": 5}},
    {"prompt": "Hi", "n": 0},
    {"prompt": "Hi", "temperature": -1},
    {"prompt": []},
    {"prompt": [[1], [2]], "stream": True},
])
def test_invalid_request_is_400(http, engine, body):
    r = http.post("/v1/completions", json=body)
    assert r.status_code == 400 and r.json()["error"]["message"]
    assert engine.requests == []


# -- other endpoints --------------------------------------------------------------------------------------------------

def test_models_health_metrics(http, engine, bundle, monkeypatch):
    """The served id: the checkpoint name's last segment, or `http.model_name`; the startup hint names it."""
    from holon_plugins.frontends.http.plugin import hint

    assert [m["id"] for m in http.get("/v1/models").json()["data"]] == ["toy"]
    assert http.get("/health").status_code == 200
    assert http.get("/metrics").json() == {"waiting": 0, "running": 1, "billing_headers_dropped": 0,
                                           "prefix_warms": 0}
    monkeypatch.setattr(bundle, "model_name", "org/repo/Qwen3-8B-Q4_K_M")
    for model_id, want in ((None, "Qwen3-8B-Q4_K_M"), ("mine", "mine")):
        client = TestClient(build_app(engine, bundle, model_id=model_id))
        assert [m["id"] for m in client.get("/v1/models").json()["data"]] == [want]
    assert client.post("/v1/messages", json={"model": "anything", "max_tokens": 2, "messages": [
        {"role": "user", "content": "Hi"}]}).json()["model"] == "mine"
    assert hint("0.0.0.0", 8001, "a b") == (
        "holon: serving a b at http://127.0.0.1:8001 (OpenAI: /v1; Anthropic: /v1/messages)\nholon: Claude Code:\n"
        "  ANTHROPIC_BASE_URL=http://127.0.0.1:8001 ANTHROPIC_AUTH_TOKEN=holon ANTHROPIC_MODEL='a b' "
        "ANTHROPIC_DEFAULT_HAIKU_MODEL='a b' CLAUDE_CODE_SUBAGENT_MODEL='a b' claude")
    assert all("ANTHROPIC_BASE_URL=http://[::1]:8001 " in hint(host, 8001, "m") for host in ("::1", "::"))


# -- client disconnect ------------------------------------------------------------------------------------------------

def _asgi_call(app, path, payload, disconnect=None):
    """Drive the app directly (Starlette's TestClient buffers whole responses and never disconnects). The client
    disconnects after the first body chunk ("after_body"), shortly after sending ("soon"), or never (None).
    Returns the response status."""
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": b"", "headers": [(b"content-type", b"application/json")],
             "server": ("test", 80), "client": ("test", 1)}
    messages = [{"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False}]
    got_body, status = asyncio.Event(), []

    async def receive():
        if messages:
            return messages.pop()
        if disconnect == "soon":
            await asyncio.sleep(0.05)
        else:
            await got_body.wait()
            if disconnect is None:
                await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])
        if message["type"] == "http.response.body" and message.get("body"):
            got_body.set()

    asyncio.run(asyncio.wait_for(app(scope, receive, send), 5))
    return status[0]


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_aborts(bundle, stream):
    engine = FakeEngine(endless=True)
    _asgi_call(build_app(engine, bundle), "/v1/completions", {"prompt": "Hi", "stream": stream, "max_tokens": None},
               disconnect="after_body" if stream else "soon")
    assert len(engine.requests) == 1 and engine.aborted == [engine.requests[0][2]]


def test_rejected_prompt_in_batch_aborts_the_others(bundle):
    engine = FakeEngine(endless=True)
    status = _asgi_call(build_app(engine, bundle), "/v1/completions", {"prompt": ["x" * 100, "Hi"], "max_tokens": None})
    assert status == 400 and engine.aborted == [engine.requests[1][2]]


def test_plugin_manifest():
    m = Manifest.load(pathlib.Path(http_frontend.__file__).parent / "plugin.toml")
    assert m.slot == "frontend"
    assert [str(r) for r in m.provides] == ["frontend.openai@1", "frontend.anthropic@1", "frontend.openai_responses@1"]


# -- parsers (formats.py): R §4.2's fixtures; a streamed parse equals the whole text's ---------------------------------

WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
TYPED = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
    "s": {"type": "string"}, "n": {"type": "integer"}, "b": {"type": "boolean"}, "t": {"type": "boolean"},
    "u": {}, "z": {"type": ["string", "null"]}, "l": {"type": "array"}, "m": {"type": "string"},
    "o": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}}
HERMES_CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
XML_CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n" \
           "</parameter>\n</function>\n</tool_call>"
XML_TYPED = "<tool_call>\n<function=f>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in [
    ("s", "007"), ("n", "3"), ("b", "True"), ("t", "true"), ("u", "True"), ("z", "None"), ("l", "[1, 2]"),
    ("m", "line 1\nline 2"), ("o", "5")]) + "</function>\n</tool_call>"
TYPED_ARGS = {"s": "007", "n": 3, "t": True, "l": [1, 2], "m": "line 1\nline 2", "o": "5"}   # o: Optional[str]
MARKED = {"city": "Paris", "note": "a </tool_call> and a <tool_call> in a string"}
START, OPEN, CLOSED = "<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n", "<think>\n\n</think>\n\n"
GLM_OPEN = "<|assistant|><think>"                    # GLM-5.3-Flash's template (docs/dev/v1-glm.md D13)
GLM_CALL = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key>" \
           "<arg_value>3</arg_value></tool_call>"
GLM_TYPED = "<tool_call>f" + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in [
    ("s", "007"), ("n", "3"), ("b", "true"), ("t", "true"), ("u", "true"), ("z", "null"), ("l", "[1, 2]"),
    ("m", "line 1\nline 2"), ("o", "5")]) + "</tool_call>"
MUSE = "<|start|>assistant"                           # Muse Glimmer's generation prompt (v1-muse-glimmer.md D6)


def _turn(*messages):
    """A Muse turn as the model writes it after its generation prompt: messages (recipient, body)."""
    return "<|eom|><|start|>assistant".join(f" to={to}<|message|>{body}" for to, body in messages)


def _atem(name, **args):
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n' + "".join(
        f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in args.items()) + \
        "</atem:invoke>\n</atem:function_calls>"


TO_PARIS, TO_ROME = (("get_weather", _atem("get_weather", city=c, days=d)) for c, d in (("Paris", 3), ("Rome", 2)))
MUSE_CALLS = _turn(("self", "Need the weather."), ("commentary", "Checking."), TO_PARIS, TO_ROME)
MUSE_CALLED = [("reasoning", "Need the weather."), ("text", "Checking."),
               *(("call", "get_weather", {"city": c, "days": d}) for c, d in (("Paris", 3), ("Rome", 2)))]

PARSES = {   # format, prompt tail, tools, output -> the answer: (kind, text) and ("call", name, arguments)
    "hermes, the model opens its reasoning": (
        "hermes@1", START, [WEATHER], f"<think>\nLet me check.\n</think>\n\n{HERMES_CALL}",
        [("reasoning", "Let me check."), ("call", "get_weather", {"city": "Paris"})]),
    "hermes, text and two calls": (
        "hermes@1", START, [WEATHER], f"Sure.\n{HERMES_CALL}\n{HERMES_CALL.replace('Paris', 'Rome')}",
        [("text", "Sure."), ("call", "get_weather", {"city": "Paris"}), ("call", "get_weather", {"city": "Rome"})]),
    "hermes, markers inside an argument string": (
        "hermes@1", CLOSED, [WEATHER], f'<tool_call>\n{{"name": "get_weather", "arguments": {json.dumps(MARKED)}}}'
                                       f"\n</tool_call>", [("call", "get_weather", MARKED)]),
    "hermes, arguments written as a JSON string": (
        "hermes@1", CLOSED, [WEATHER], '<tool_call>\n{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}'
                                       "\n</tool_call>", [("call", "get_weather", {"city": "Paris"})]),
    "hermes, a body that is no call stays text": (
        "hermes@1", CLOSED, [WEATHER], "<tool_call>\n{oops}\n</tool_call> done",
        [("text", "<tool_call>\n{oops}\n</tool_call> done")]),
    "hermes, cut inside a call": (
        "hermes@1", CLOSED, [WEATHER], '<tool_call>\n{"name": "get_weather", "arguments": {"ci',
        [("text", '<tool_call>\n{"name": "get_weather", "arguments": {"ci')]),
    "xml, a call ends the reasoning without </think>": (
        "qwen_xml@2", OPEN, [WEATHER], f"I should call it.\n{XML_CALL}",
        [("reasoning", "I should call it."), ("call", "get_weather", {"city": "Paris", "days": 3})]),
    "xml, closed reasoning then text and a call": (
        "qwen_xml@2", OPEN, [WEATHER], f"Hm.\n</think>\n\nCalling.\n\n{XML_CALL}\n",
        [("reasoning", "Hm."), ("text", "Calling."), ("call", "get_weather", {"city": "Paris", "days": 3})]),
    "xml@1, values as Qwen3.5 writes them (| string)": (
        "qwen_xml@1", CLOSED, [TYPED], XML_TYPED, [("call", "f", {**TYPED_ARGS, "b": True, "u": True, "z": None})]),
    "xml@2, values as Qwen3.8 writes them (tojson)": (
        "qwen_xml@2", CLOSED, [TYPED], XML_TYPED,
        [("call", "f", {**TYPED_ARGS, "b": "True", "u": "True", "z": "None"})]),
    "xml, cut inside a parameter": (
        "qwen_xml@2", CLOSED, [WEATHER], "<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n"
                                        "<parameter=city>\nPar", [("call", "get_weather", {"days": 2})]),
    "xml, a marker that starts no call stays text": (
        "qwen_xml@2", CLOSED, [WEATHER], "Use <tool_call> tags, and <think> too.",
        [("text", "Use <tool_call> tags, and <think> too.")]),
    "glm, reasoning then text and a call": (
        "glm_xml@1", GLM_OPEN, [WEATHER], f"Let me check.</think>Calling.{GLM_CALL}",
        [("reasoning", "Let me check."), ("text", "Calling."), ("call", "get_weather", {"city": "Paris", "days": 3})]),
    "glm, values as its template writes them (tojson, strings raw)": (
        "glm_xml@1", CLOSED, [TYPED], GLM_TYPED, [("call", "f", {**TYPED_ARGS, "b": True, "u": True, "z": None})]),
    "glm, cut inside a value": (
        "glm_xml@1", CLOSED, [WEATHER], "<tool_call>get_weather<arg_key>days</arg_key><arg_value>2</arg_value>"
                                       "<arg_key>city</arg_key><arg_value>Par", [("call", "get_weather", {"days": 2})]),
    "muse, reasoning, commentary and two call messages": ("atem@1", MUSE, [WEATHER], MUSE_CALLS, MUSE_CALLED),
    "muse, consecutive messages of a channel joined by a blank line": (
        "atem@1", MUSE, [WEATHER], _turn(("self", "Hm."), ("self", "Yes."), ("commentary", "A"), ("user", "B")),
        [("reasoning", "Hm.\n\nYes."), ("text", "A\n\nB")]),
    "atem, values as its template writes them (tojson, strings raw)": (
        "atem@1", MUSE, [TYPED], _turn(("f", _atem("f", s="007", n=3, b="true", t="true", u="true", z="null",
                                                   l="[1, 2]", m="line 1\nline 2", o=5))),
        [("call", "f", {**TYPED_ARGS, "b": True, "u": True, "z": None})]),
    "muse, escaped spellings: a client's < |eom|>, attribute names": (
        "atem@1", MUSE, [WEATHER], _turn(("commentary", "Say < |eom|>."), ("a&b", _atem("a&amp;b", **{"k&quot;": 1}))),
        [("text", "Say < |eom|>."), ("call", "a&b", {'k"': 1})]),
    "muse, cut inside a call's value": (
        "atem@1", MUSE, [WEATHER], _turn(("get_weather", _atem("get_weather", days=2)[:-37] +
                                          '<atem:parameter name="city">Par')), [("call", "get_weather", {"days": 2})]),
    "muse, a call its message's end cuts is closed before the next message": (
        "atem@1", MUSE, [WEATHER], _turn(("get_weather", _atem("get_weather", days=2)[:-37] +
                                          '<atem:parameter name="city">Par'), ("commentary", "Oops.")),
        [("call", "get_weather", {"days": 2}), ("text", "Oops.")]),
    "muse, a header cut by the end is dropped": (
        "atem@1", MUSE, [WEATHER], _turn(("self", "Hm.")) + "<|eom|><|start|>assistant to=us", [("reasoning", "Hm.")]),
    "muse, text to the user is never a call, whatever it quotes": (
        "atem@1", MUSE, [WEATHER], _turn(("commentary", "Write <atem:function_calls> now."), TO_PARIS,
                                         ("user", f"Use {_atem('x', k=1)} to call.")),
        [("text", "Write <atem:function_calls> now."), MUSE_CALLED[2], ("text", f"Use {_atem('x', k=1)} to call.")]),
    "muse, text with no header is the answer": (
        "atem@1", MUSE, [WEATHER], "Hello: no header here.", [("text", "Hello: no header here.")]),
}


def _coalesced(events):
    out = []
    for e in events:
        if out and type(e) is type(out[-1]) and isinstance(e, Text | Reasoning | ToolArgsDelta):
            out[-1] = dataclasses.replace(out[-1], text=out[-1].text + e.text)
        else:
            out.append(e)
    return out


def _answer(events):
    """(kind, text) runs and ("call", name, arguments) of coalesced events."""
    out = []
    for e in events:
        if isinstance(e, ToolCallStart):
            out.append(("call", e.name))
        elif isinstance(e, ToolArgsDelta):
            out[-1] += (json.loads(e.text),)
        elif isinstance(e, Text | Reasoning):
            out.append((type(e).__name__.lower(), e.text))
    return out


def _parse(fmt, tail, tools, text, cuts):
    parser = Parse(Muse(tail) if fmt == "atem@1" else Think(tail, ("<tool_call>",)), TOOLS[fmt](tools))
    pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
    return _coalesced([e for i, piece in enumerate(pieces) for e in parser.feed(piece, i == len(pieces) - 1)])


@pytest.mark.parametrize("case", PARSES)
def test_streamed_parse_equals_whole_parse(case):
    fmt, tail, tools, text, expected = PARSES[case]
    whole = _parse(fmt, tail, tools, text, [])
    assert _answer(whole) == expected
    rng = random.Random(0)
    for cuts in [list(range(1, len(text))), *(sorted(rng.sample(range(1, len(text)), k)) for k in (2, 5, 17))]:
        assert _parse(fmt, tail, tools, text, cuts) == whole


# -- constraints (D6, D8): every builder's output passes grammar.xgrammar's check and compiles; what it admits parses --

STRICT = {"type": "function", "function": {"name": "get_weather", "strict": True, "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city", "days"], "additionalProperties": False}}}
PARIS = {"type": "object", "properties": {"city": {"enum": ["Paris"]}}, "required": ["city"],
         "additionalProperties": False}
XML_STRICT = XML_CALL                                   # city and days, as STRICT asks
XML_BAD = XML_CALL.replace("\n3\n", "\nthree\n")        # days not an integer
HERMES_BAD = HERMES_CALL.replace('"Paris"', "3")        # city not a string

CONSTRAINED = {  # format, prompt tail, conversation fields -> (admitted outputs and their calls, refused outputs)
    "hermes required, the model may open its reasoning": (
        "hermes@1", START, {"tools": [WEATHER], "tool_choice": "required"},
        [(f"<think>\nhm\n</think>\n\n{HERMES_CALL}", 1), (f"{HERMES_CALL}\n{HERMES_CALL}", 2)],
        ["Paris is sunny.", HERMES_BAD, "<think>\nhm\n</think>\n\nsunny"]),
    "hermes named, thinking off": (
        "hermes@1", CLOSED, {"tools": [WEATHER], "tool_choice": {"name": "get_weather"}},
        [(HERMES_CALL, 1)], [f"{HERMES_CALL}\n{HERMES_CALL}", f"x{HERMES_CALL}", f"<think>\n</think>{HERMES_CALL}"]),
    "xml required, one call, reasoning open": (
        "qwen_xml@2", OPEN, {"tools": [WEATHER], "tool_choice": "required", "parallel_tool_calls": False},
        [(f"I should call it.\n{XML_CALL}", 1), (f"hm\n</think>\n\n{XML_CALL}", 1)],
        [f"hm\n</think>\n\n{XML_CALL}\n{XML_CALL}", "hm\n</think>\n\nsunny", "hm\n" + XML_CALL.replace("get", "set")]),
    "xml@1 auto with a strict tool": (
        "qwen_xml@1", OPEN, {"tools": [STRICT]},
        [("hm\n</think>\n\nIt is sunny.", 0), (f"hm\n</think>\n\nLet me look.\n{XML_STRICT}", 1)],
        [f"hm\n</think>\n\n{XML_BAD}"]),
    "auto, one call at most": (
        "hermes@1", CLOSED, {"tools": [WEATHER], "parallel_tool_calls": False},
        [("It is sunny.", 0), (HERMES_CALL, 1)], [f"{HERMES_CALL}\n{HERMES_CALL}"]),
    "json_schema after open reasoning": (
        "hermes@1", OPEN, {"response_format": {"type": "json_schema", "schema": PARIS, "strict": True}},
        [('hm\n</think>\n\n{"city": "Paris"}', 0)], ['{"city": "Paris"}', 'hm\n</think>\n\n{"city": "Rome"}']),
    "json_object, thinking off": (
        "qwen_xml@2", CLOSED, {"response_format": {"type": "json_object"}}, [('{"a": [1, {"b": null}]}', 0)],
        ["[1]", '"a"', "hm</think>{}"]),
    "atem named: the header names the tool": (
        "atem@1", MUSE, {"tools": [WEATHER], "tool_choice": {"name": "get_weather"}},
        [(_turn(TO_PARIS), 1), (_turn(("self", "hm"), ("commentary", "Checking."), TO_PARIS), 1)],
        [_turn(("search", TO_PARIS[1])), _turn(("user", "sunny")), _turn(TO_PARIS, TO_ROME)]),
    "atem required, parallel call messages": (
        "atem@1", MUSE, {"tools": [WEATHER], "tool_choice": "required"},
        [(_turn(("self", "hm"), TO_PARIS, TO_ROME), 2)],
        [_turn(("self", "hm"), ("user", "sunny")), _turn(("commentary", "hm"))]),
    "atem auto with a strict tool, one call at most: an answer or a call": (
        "atem@1", MUSE, {"tools": [STRICT], "parallel_tool_calls": False},
        [(_turn(("self", "hm"), ("user", "It is sunny.")), 0), (_turn(TO_PARIS), 1)],
        [_turn(("user", "sunny"), TO_PARIS), _turn(TO_PARIS, TO_ROME)]),
    "muse json_schema: the answer's message": (
        "atem@1", MUSE, {"response_format": {"type": "json_schema", "schema": PARIS, "strict": True}},
        [(_turn(("self", "hm"), ("user", '{"city": "Paris"}')), 0)],
        ['{"city": "Paris"}', _turn(("user", '{"city": 1}'))]),
}


@pytest.mark.parametrize("case", CONSTRAINED)
def test_constraints_compile_and_admit_what_parses(case):
    check = pytest.importorskip("holon_plugins.grammar.xgrammar.constraint")
    from xgrammar.testing import _is_grammar_accept_string as admits

    fmt, tail, fields, admitted, refused = CONSTRAINED[case]
    chat = Chat(Bundle(fmt, "muse@1" if fmt == "atem@1" else "think@1", tail),
                Conversation([{"role": "user", "content": "Weather?"}], **fields))
    check.check(chat.constraint)
    grammar = check.grammar(chat.constraint)
    for text, calls in admitted:
        assert admits(grammar, text), text
        events = chat.parser().feed(text, final=True)
        assert sum(isinstance(e, ToolCallStart) for e in events) == calls, text
    for text in refused:
        assert not admits(grammar, text), text


@pytest.mark.parametrize("fields, error", [
    ({"tools": [WEATHER]}, None),                                                      # auto: free (D8)
    ({"tools": [STRICT], "tool_choice": "none"}, None),                                # none: no tools at all
    ({"tools": [WEATHER], "tool_choice": "required", "response_format": {"type": "json_object"}}, "combined"),
    ({"tool_choice": "required"}, "needs tools"),
    ({"tools": [WEATHER], "tool_choice": {"name": "nope"}}, "not among the tools"),
])
def test_unconstrained_and_refused_choices(fields, error):
    conv = Conversation([{"role": "user", "content": "Weather?"}], **fields)
    if error:
        with pytest.raises(BadRequest, match=error):
            Chat(Bundle("hermes@1", "think@1"), conv)
        return
    chat = Chat(Bundle("hermes@1", "think@1"), conv)
    assert chat.constraint is None and chat.ext == {}
    assert (chat.tools == []) == (fields.get("tool_choice") == "none")


# -- the dialects: tool calls, constraints, failures after the first token ------------------------------------------

REASONED_CALL = f"Checking.\n{XML_CALL}"                 # an answer of a model whose prompt opened its reasoning


def _app(outputs, fail_after=None, tool_format="qwen_xml@2", tail="<think>\n", pause=0.0, reasoning="think@1"):
    engine = FakeEngine(max_prompt=4096, outputs=outputs, fail_after=fail_after, pause=pause)
    bundle = Bundle(tool_format, reasoning, tail)
    return TestClient(build_app(engine, bundle)), engine, bundle


def _sse(resp):
    """(event, data) of a stream of named server-sent events."""
    out = []
    for chunk in filter(None, resp.text.split("\n\n")):
        event, data = chunk.split("\n", 1)
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def _without_ids(value):
    if isinstance(value, dict):
        return {k: _without_ids(v) for k, v in value.items() if k not in ("id", "call_id")}
    return [_without_ids(v) for v in value] if isinstance(value, list) else value


def _chat_message(chunks):
    """The message a chat stream's choice chunks add up to."""
    message = {"role": "assistant", "content": None}
    for d in (c["delta"] for c in chunks):
        for key in ("content", "reasoning_content"):
            if d.get(key):
                message[key] = (message.get(key) or "") + d[key]
        for t in d.get("tool_calls", []):
            if "id" in t:
                message.setdefault("tool_calls", []).append(
                    {"id": t["id"], "type": t["type"], "function": dict(t["function"])})
            else:
                message["tool_calls"][t["index"]]["function"]["arguments"] += t["function"]["arguments"]
    return message


def _anthropic_content(events):
    """The content blocks an Anthropic stream's events add up to."""
    blocks: dict[int, dict] = {}
    for event, data in events:
        if event == "content_block_start":
            blocks[data["index"]] = dict(data["content_block"]) | {"json": ""}
        elif event == "content_block_delta":
            b, delta = blocks[data["index"]], data["delta"]
            key = {"thinking_delta": "thinking", "text_delta": "text", "input_json_delta": "json",
                   "signature_delta": "signature"}[delta["type"]]
            b[key] += delta["partial_json" if key == "json" else key]
        elif event == "content_block_stop":
            b = blocks[data["index"]]
            b |= {"input": json.loads(b["json"])} if b["type"] == "tool_use" else {}
            del b["json"]
    return [blocks[i] for i in sorted(blocks)]


def test_chat_tool_calls_streamed_as_whole():
    http, engine, _ = _app([REASONED_CALL])
    body = {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [WEATHER]}
    answer = http.post("/v1/chat/completions", json=body).json()
    choice = answer["choices"][0]
    (call,) = choice["message"]["tool_calls"]
    reasoned = len("Checking.\n<tool_call>")              # the opener that ends the reasoning counts with it
    assert call["id"].startswith("call_") and choice["finish_reason"] == "tool_calls"
    assert choice["message"] == {"role": "assistant", "content": None, "reasoning_content": "Checking.",
                                 "tool_calls": [call]}
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris", "days": 3}
    assert engine.requests[0][1].ext == {}                                  # auto: unconstrained (D8)

    assert answer["usage"]["completion_tokens_details"] == {"reasoning_tokens": reasoned}
    events = _events(http.post("/v1/chat/completions", json=body | {
        "stream": True, "stream_options": {"include_usage": True}}))
    assert events.pop()["usage"]["completion_tokens_details"] == {"reasoning_tokens": reasoned}
    chunks = [e["choices"][0] for e in events]
    assert _without_ids(_chat_message(chunks)) == _without_ids(choice["message"])
    assert chunks[-1]["finish_reason"] == "tool_calls"


CHAT_RUNS = {  # reasoning and tool format, prompt tail, output -> chat's (reasoning_content, content), its calls
    "think, reasoning then text": ("think@1", "qwen_xml@2", OPEN, "Hm.\n</think>\n\nSunny.", ("Hm.", "Sunny."), 0),
    "think, reasoning then text and a call": (
        "think@1", "qwen_xml@2", OPEN, f"Hm.\n</think>\n\nCalling.\n\n{XML_CALL}\n", ("Hm.", "Calling."), 1),
    "hermes, text, a call, text: glued as ever": (
        "think@1", "hermes@1", CLOSED, f"Let me check.\n{HERMES_CALL}\nDone.", (None, "Let me check.Done."), 1),
    "xml, text, a call, text: glued as ever": (
        "think@1", "qwen_xml@2", CLOSED, f"Let me check.\n{XML_CALL}\nDone.", (None, "Let me check.Done."), 1),
    "glm, reasoning, text, a call, text: glued as ever": (
        "think@1", "glm_xml@1", GLM_OPEN, f"Hm.</think>Let me check.{GLM_CALL}Done.", ("Hm.", "Let me check.Done."), 1),
    "muse, a channel's messages another's separate: a blank line (joiner)": (
        "muse@1", "atem@1", MUSE, _turn(("self", "Plan A."), ("commentary", "Checking."), ("self", "Plan B."),
                                        TO_PARIS, ("commentary", "Sent."), TO_ROME),
        ("Plan A.\n\nPlan B.", "Checking.\n\nSent."), 2),
}


@pytest.mark.parametrize("case", CHAT_RUNS)
def test_chat_joins_a_kinds_runs_by_the_formats_joiner(case):
    """Chat completions have one field per kind: a kind's runs that another kind's separate are joined by the
    reasoning format's `joiner` (muse@1's blank line; nothing for think@1, so the shipped formats' answers stay as
    they were), streamed or not."""
    reasoning, tool_format, tail, output, fields, calls = CHAT_RUNS[case]
    http, _, _ = _app([output], tool_format=tool_format, tail=tail, reasoning=reasoning)
    body = {"messages": [{"role": "user", "content": "Weather?"}], "tools": [WEATHER]}
    message = http.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]
    assert (message.get("reasoning_content"), message["content"]) == fields
    assert len(message.get("tool_calls", [])) == calls
    streamed = _chat_message([e["choices"][0] for e in _events(http.post("/v1/chat/completions", json=body | {
        "stream": True})) if e["choices"]])
    assert _without_ids(streamed) == _without_ids(message)


@pytest.mark.parametrize("fields, constraint", [
    ({"tool_choice": "required"}, {"type": "triggered_tags", "at_least_one": True, "stop_after_first": False}),
    ({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, {"type": "tag"}),
    ({"parallel_tool_calls": False}, {"type": "triggered_tags", "at_least_one": False, "stop_after_first": True}),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": PARIS, "strict": True}}},
     {"type": "json_schema", "schema": PARIS, "strict": True}),
    ({"tool_choice": "any"}, 400),
    ({"response_format": {"type": "xml"}}, 400),
])
def test_chat_constraints_reach_the_engine(fields, constraint):
    http, engine, _ = _app(["{}"], tool_format="hermes@1", tail=CLOSED)
    r = http.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Weather?"}],
                                                "tools": [WEATHER]} | fields)
    if constraint == 400:
        assert r.status_code == 400 and engine.requests == []
        return
    sent = engine.requests[0][1].ext[KEY]
    assert {k: sent[k] for k in constraint} == constraint


DIALECTS = {   # route, body -> the request's
    "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "tools": [WEATHER]}),
    "messages": ("/v1/messages", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 50}),
    "responses": ("/v1/responses", {"input": "Hi"}),
}


@pytest.mark.parametrize("dialect", DIALECTS)
def test_temperature_past_fp32_is_400(http, engine, dialect):
    """A temperature fp32 cannot hold overflowed when admitted and failed the step for every request: refused here."""
    route, body = DIALECTS[dialect]
    assert http.post(route, json=body | {"temperature": 1e300}).status_code == 400
    assert engine.requests == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", DIALECTS)
def test_failure_after_the_first_token_is_no_client_error(dialect, stream):
    """D7: an engine failure after admission (a refused commit, kind "engine") is a 5xx or a finish reason, never a
    400 — after the first token, OpenAI chat finishes the choice with "error"; the event-stream dialects send their
    error event."""
    http, _, _ = _app([REASONED_CALL], fail_after=3)
    route, body = DIALECTS[dialect]
    r = http.post(route, json=body | {"stream": stream})
    if not stream:
        assert (r.status_code, dialect == "chat" and r.json()["choices"][0]["finish_reason"]) == (
            (200, "error") if dialect == "chat" else (500, False))
    elif dialect == "chat":
        assert r.status_code == 200 and _events(r)[-1]["choices"][0]["finish_reason"] == "error"
    else:
        assert r.status_code == 200 and _sse(r)[-1][0] == ("error" if dialect == "messages" else "response.failed")


@pytest.mark.parametrize("dialect", DIALECTS)
def test_quiet_streams_send_keepalives(monkeypatch, dialect):
    """A stream quiet for KEEPALIVE seconds (a long call is held back until it closes) sends a keepalive — Anthropic's
    `ping` event, an SSE comment otherwise — and goes on to its normal end."""
    from holon_plugins.frontends.http import web

    monkeypatch.setattr(web, "KEEPALIVE", 0.02)
    http, _, _ = _app([REASONED_CALL], pause=0.2)
    route, body = DIALECTS[dialect]
    text = http.post(route, json=body | {"stream": True}).text
    keepalive, end = {"chat": (": keepalive", "data: [DONE]"), "messages": ("event: ping", "event: message_stop"),
                      "responses": (": keepalive", "event: response.completed")}[dialect]
    assert text.index(keepalive) < text.index(end)


ANTHROPIC = {
    "model": "toy", "max_tokens": 50,
    "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=1; cch=00000"},
               {"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}],
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "Use tools."}]},     # Claude Code's inline system
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Look it up.", "signature": "s"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"},
                                     {"type": "text", "text": "<system-reminder>be brief</system-reminder>"},
                                     {"type": "text", "text": "And Rome?"}]},
        {"role": "system", "content": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]}],
    "tools": [{"name": "get_weather", "description": "Weather", "input_schema": WEATHER["function"]["parameters"]}],
    "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
    "thinking": {"type": "disabled"},
}


def test_anthropic_request_as_a_conversation():
    http, engine, bundle = _app([XML_CALL], tail=CLOSED)
    assert http.post("/v1/messages", json=ANTHROPIC).status_code == 200
    messages, tools, kwargs = bundle.rendered[-1]                         # after `Efforts`' probes (thinking off)
    assert messages == [
        {"role": "system", "content": "You are terse.\nUse tools."},      # the billing header dropped
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [
            {"id": "toolu_1", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny"},
        {"role": "user", "content": "<system-reminder>be brief</system-reminder>\nAnd Rome?"},
        {"role": "user", "content": "Be brief."}]                          # a later system message: a user turn
    assert tools == [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                                       "parameters": WEATHER["function"]["parameters"]}}]
    assert kwargs == {"enable_thinking": False}
    sent = engine.requests[0][1].ext[KEY]                                    # any + no parallel: exactly one call
    assert (sent["type"], sent["at_least_one"], sent["stop_after_first"]) == ("triggered_tags", True, True)
    assert http.get("/metrics").json()["billing_headers_dropped"] == 1
    count = http.post("/v1/messages/count_tokens", json={k: v for k, v in ANTHROPIC.items() if k != "max_tokens"})
    assert count.json() == {"input_tokens": len(engine.requests[0][0])}
    r = http.post("/v1/messages", json={"messages": []})
    assert r.status_code == 400 and r.json()["type"] == "error" and r.json()["error"]["type"] == "invalid_request_error"


def test_anthropic_answer_streamed_as_whole():
    http, _, _ = _app([REASONED_CALL])
    body = {"max_tokens": 200, "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": ANTHROPIC["tools"]}
    message = http.post("/v1/messages", json=body).json()
    assert message["content"][1]["id"].startswith("toolu_") and message["stop_reason"] == "tool_use"
    assert _without_ids(message["content"]) == [
        {"type": "thinking", "thinking": "Checking.", "signature": ""},
        {"type": "tool_use", "name": "get_weather", "input": {"city": "Paris", "days": 3}}]
    events = _sse(http.post("/v1/messages", json=body | {"stream": True}))
    assert [e for e, _ in events[:1] + events[-2:]] == ["message_start", "message_delta", "message_stop"]
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert _without_ids(_anthropic_content(events)) == _without_ids(message["content"])


# -- OpenAI Responses --------------------------------------------------------------------------------------------------

def test_responses_input_items_and_answer_streamed_as_whole():
    http, engine, bundle = _app([REASONED_CALL])
    body = {"instructions": "Be terse.", "tools": [{"type": "function", **WEATHER["function"]}], "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Look it up."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
        {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "Sunny"}]}
    answer = http.post("/v1/responses", json=body).json()
    assert bundle.rendered[0][0] == [
        {"role": "system", "content": "Be terse."}, {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "Checking.", "reasoning_content": "Look it up.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}]
    assert bundle.rendered[0][1] == [WEATHER] and engine.requests[0][1].ext == {}
    assert answer["status"] == "completed" and answer["usage"]["output_tokens"] == len(REASONED_CALL) + 1
    assert _without_ids(answer["output"]) == [
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Checking."}]},
        {"type": "function_call", "name": "get_weather", "arguments": '{"city": "Paris", "days": 3}',
         "status": "completed"}]
    events = _sse(http.post("/v1/responses", json=body | {"stream": True}))
    assert [d["sequence_number"] for _, d in events] == list(range(len(events)))
    assert [e for e, _ in events[:2]] == ["response.created", "response.in_progress"]
    assert events[-1][0] == "response.completed" and _without_ids(events[-1][1]["response"]["output"]) == \
        _without_ids(answer["output"])
    deltas = "".join(d["delta"] for e, d in events if e == "response.function_call_arguments.delta")
    assert [d["item"] for e, d in events if e == "response.output_item.done"] == events[-1][1]["response"]["output"]
    assert deltas == answer["output"][1]["arguments"]
    assert http.post("/v1/responses", json={"input": "Hi", "store": True}).status_code == 400


# -- Muse Glimmer (docs/dev/v1-muse-glimmer.md D6, D7; acceptance 7 at unit level) ------------------------------------

MUSE_FIELDS = {   # dialect -> its tools and output limit
    "chat": {"tools": [WEATHER], "max_tokens": 1000},
    "messages": {"tools": [{"name": "get_weather", "input_schema": WEATHER["function"]["parameters"]}],
                 "max_tokens": 1000},
    "responses": {"tools": [{"type": "function", **WEATHER["function"]}], "max_output_tokens": 1000}}
MUSE_ANSWER = _turn(("self", "Both known."), ("user", "Paris 18C, Rome 24C."))


def _turn_of(dialect, answer):
    """A non-streamed answer's parts in order: ("reasoning" | "text", text) and ("call", name, arguments)."""
    if dialect == "chat":
        m = answer["choices"][0]["message"]
        return [(k, m[f]) for k, f in (("reasoning", "reasoning_content"), ("text", "content")) if m.get(f)] + [
            ("call", c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls", [])]
    if dialect == "messages":
        return [("call", b["name"], b["input"]) if b["type"] == "tool_use" else ("reasoning", b["thinking"])
                if b["type"] == "thinking" else ("text", b["text"]) for b in answer["content"]]
    return [("call", i["name"], json.loads(i["arguments"])) if i["type"] == "function_call" else
            ("reasoning" if i["type"] == "reasoning" else "text", i["content"][0]["text"]) for i in answer["output"]]


def _streamed(dialect, r):
    """A streamed answer in its non-streamed form."""
    if dialect == "chat":
        return {"choices": [{"message": _chat_message([e["choices"][0] for e in _events(r) if e["choices"]])}]}
    events = _sse(r)
    return {"content": _anthropic_content(events)} if dialect == "messages" else events[-1][1]["response"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", DIALECTS)
def test_muse_turns_in_every_dialect(dialect, stream):
    """muse@1 and atem@1: the reasoning message is `reasoning_content`, a thinking block or a reasoning item; the
    commentary the text; the two call messages two calls — streamed as whole."""
    http, _, _ = _app([MUSE_CALLS], tool_format="atem@1", tail=MUSE, reasoning="muse@1")
    route, body = DIALECTS[dialect]
    r = http.post(route, json=body | MUSE_FIELDS[dialect] | {"stream": stream})
    assert r.status_code == 200 and _turn_of(dialect, _streamed(dialect, r) if stream else r.json()) == MUSE_CALLED


@pytest.fixture(scope="module")
def muse():
    """Muse Glimmer's bundle over its released tokenizer and template (the HF cache, 2(b)'s revision)."""
    from holon_plugins.models.muse_glimmer.bundle import Bundle as MuseBundle
    from holon_testing.museglimmer_files import TOKENIZER, tokenizer_dir
    from transformers import AutoTokenizer

    if not (tokenizer_dir() / "tokenizer.json").is_file():
        pytest.skip(f"needs {TOKENIZER[0]}'s tokenizer files at revision {TOKENIZER[1]} in the HF cache")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir())
    return MuseBundle(types.SimpleNamespace(name="muse", tokenizer=lambda: tok, config=lambda: {"add_bos_token": True}))


def test_a_muse_bundle_without_a_structure_token_fails_to_load():
    """A tokenizer lacking a special muse@1 reads turns by (HF's lookup gives the unknown token) is refused at load:
    decode would drop it and every turn would read as headerless answer text."""
    from holon_plugins.models.muse_glimmer.bundle import Bundle as MuseBundle

    tok = types.SimpleNamespace(unk_token_id=0, added_tokens_decoder={},
                                convert_tokens_to_ids=lambda ts: [0 if t == "<|eom|>" else 1 for t in ts])
    with pytest.raises(ValueError, match=r"has no <\|eom\|>"):
        MuseBundle(types.SimpleNamespace(name="muse", tokenizer=lambda: tok, config=dict))


def _next_request(dialect, body, answer, results):
    """`body` continued by its `answer`, then the calls' `results` (by id) or, with none, a user message."""
    if dialect == "chat":
        message = answer["choices"][0]["message"]
        more = [{"role": "tool", "tool_call_id": c["id"], "content": out}
                for c, out in zip(message.get("tool_calls", []), results, strict=True)]
        return body | {"messages": [*body["messages"], message, *(more or [{"role": "user", "content": "Thanks."}])]}
    if dialect == "messages":
        uses = [b["id"] for b in answer["content"] if b["type"] == "tool_use"]
        user = [{"type": "tool_result", "tool_use_id": i, "content": out} for i, out in zip(uses, results, strict=True)]
        return body | {"messages": [*body["messages"], {"role": "assistant", "content": answer["content"]},
                                    {"role": "user", "content": user or "Thanks."}]}
    more = [{"type": "function_call_output", "call_id": i["call_id"], "output": out} for i, out in zip(
        [i for i in answer["output"] if i["type"] == "function_call"], results, strict=True)]
    return body | {"input": [*body["input"], *answer["output"], *(more or [{"role": "user", "content": "Thanks."}])]}


@pytest.mark.parametrize("dialect", DIALECTS)
def test_muse_conversation_round_trips(muse, dialect):
    """Over Muse Glimmer's tokenizer and template, the model's turns — reasoning, commentary and two calls; then
    reasoning and the answer — parse through the bundle's decode (which keeps the structure), and sent back as the
    client's messages (calls and their results by id) re-render to the model's own tokens: each next prompt starts
    with the last one, the turn's tokens and <|eot|>."""
    tok, engine = muse.tokenizer._tok, FakeEngine(max_prompt=1 << 20)
    http, route = TestClient(build_app(engine, muse)), DIALECTS[dialect][0]
    question = [{"role": "user", "content": "Weather in Paris and Rome?"}]
    body = MUSE_FIELDS[dialect] | {"input" if dialect == "responses" else "messages": question}
    turns, prompts = [tok.encode(t, add_special_tokens=False) for t in (MUSE_CALLS, MUSE_ANSWER, "")], []
    for ids, results, parts in zip(turns, (["18C", "24C"], [], None), (MUSE_CALLED, [
            ("reasoning", "Both known."), ("text", "Paris 18C, Rome 24C.")], None), strict=True):
        engine.outputs = [ids]
        answer = http.post(route, json=body).json()
        prompts.append(engine.requests[-1][0])
        if parts is not None:
            assert _turn_of(dialect, answer) == parts
            body = _next_request(dialect, body, answer, results)
    eot = tok.convert_tokens_to_ids("<|eot|>")
    for prompt, ids, again in zip(prompts[:-1], turns[:-1], prompts[1:], strict=True):
        assert again[:len(prompt) + len(ids) + 1] == prompt + ids + [eot]


def test_muse_efforts_and_the_named_call_on_its_template(muse):
    """D7 on Muse Glimmer's template: its levels; no reasoning (which it cannot switch off) is the lowest, 8; an
    effort given wins. R2: a named call's constraint, recipient header included, on the real vocabulary (xgrammar,
    token by token): `<|message|>` is one special token the grammar takes as its literal, and a header naming
    another tool is refused."""
    import xgrammar as xgr
    from holon_plugins.frontends.http.pipeline import Efforts
    from holon_plugins.grammar.xgrammar.constraint import grammar

    efforts, user = Efforts(muse), [{"role": "user", "content": "Weather?"}]
    assert (efforts.levels, efforts.switch) == (("low", "medium", "high", "xhigh"), False)

    def strength(**kw):
        text = muse.tokenizer.decode(Chat(muse, Conversation(user, **kw), efforts).ids)
        return re.search(r"Reasoning strength: (\d+)\.", text)[1]
    assert [strength(), strength(reasoning_effort="none"), strength(template_kwargs={"enable_thinking": False}),
            strength(reasoning_effort="none", template_kwargs={"reasoning_effort": "high"}),
            strength(reasoning_effort="minimal"), strength(reasoning_effort="max")] == \
        ["512", "8", "8", "256", "8", "512"]

    tok = muse.tokenizer._tok
    chat = Chat(muse, Conversation(user, [WEATHER], {"name": "get_weather"}))
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=len(tok), stop_token_ids=[
        tok.convert_tokens_to_ids("<|eot|>")])
    for text, takes in ((_turn(("self", "hm"), TO_PARIS) + "<|eot|>", True), (_turn(("search", TO_PARIS[1])), False)):
        matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_grammar(grammar(chat.constraint)))
        ids = tok.encode(text, add_special_tokens=False)
        assert tok.convert_tokens_to_ids("<|message|>") in ids
        assert all(matcher.accept_token(i) for i in ids) == takes, text

def _snapshot(name):
    return max(pathlib.Path.home().glob(f".cache/huggingface/hub/models--Qwen--{name}/snapshots/*"), default=None)


@pytest.mark.parametrize("name, module, fmt", [("Qwen3-0.6B", "qwen3", "hermes@1"),
                                               ("Qwen3.5-9B", "qwen3_5", "qwen_xml@1"),
                                               ("Qwen3.8-27B", "qwen3_5", "qwen_xml@2")])
def test_bundle_formats_follow_the_template(name, module, fmt):
    """A bundle names the format its template writes (R §4.1); a call sent with JSON-text arguments (OpenAI's wire
    form, which the XML templates refuse) renders, and the frontend's parser reads the rendered call back. A first
    turn's shared prefix (K6) holds the system prompt and the tools and stops where the user's text starts."""
    import importlib
    import types

    from transformers import AutoTokenizer

    if (snap := _snapshot(name)) is None:
        pytest.skip(f"needs {name}'s tokenizer in the local Hugging Face cache")
    tok = AutoTokenizer.from_pretrained(snap)
    source = types.SimpleNamespace(name=name, tokenizer=lambda: tok, eos_token_ids=frozenset())
    bundle = importlib.import_module(f"holon_plugins.models.{module}.bundle").Bundle(source)
    assert (bundle.tool_format, bundle.reasoning_format) == (fmt, "think@1")
    args = {"city": "Paris", "days": 3}
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps(args)}}
    ids = bundle.render_chat([{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "",
                                                                        "tool_calls": [call]}], tools=[WEATHER],
                             add_generation_prompt=False)
    text = bundle.tokenizer.decode(ids)
    rendered = text[text.rindex("<tool_call>"):].rstrip()               # the template lists the format first
    assert _answer(_coalesced(TOOLS[fmt]([WEATHER]).feed(rendered, final=True))) == [("call", "get_weather", args)]
    chat = Chat(bundle, Conversation([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
                                     [WEATHER]))
    prefix = bundle.tokenizer.decode(chat.prefix())
    assert "Be brief." in prefix and "get_weather" in prefix and prefix + "Hi" in bundle.tokenizer.decode(chat.ids)


PI_TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file", "strict": False,
                                               "parameters": {"type": "object", "properties": {
                                                   "path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "bash", "description": "Run a command", "strict": False,
                                              "parameters": {"type": "object", "properties": {
                                                  "command": {"type": "string"}}, "required": ["command"]}}}]


@pytest.mark.parametrize("repo, file, module, levels", [
    ("Qwen/Qwen3-8B", None, "qwen3", None),
    ("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", "qwen3", None),
    ("Qwen/Qwen3-30B-A3B", None, "qwen3_moe", None),
    ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", "qwen3_moe", None),
    ("Qwen/Qwen3.5-9B", None, "qwen3_5", None),
    ("Qwen/Qwen3.8-27B", None, "qwen3_5", ("low", "medium", "xhigh")),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf", "qwen3_5", ("low", "medium", "high", "xhigh"))])
def test_pi_requests_keep_their_system_prompt_on_every_shipped_template(repo, file, module, levels):
    """pi's request shape for a reasoning model (a `developer` system prompt, text-part user content, a replayed
    assistant turn with `reasoning_content` and tool calls, `reasoning_effort`) renders on every shipped template with
    its system prompt kept and no 400 (the HF Qwen3.8 / 3.5 templates refuse `developer`, the Qwen3 ones drop it);
    the Qwen3.8 templates' effort levels are read off them and change the prompt."""
    import importlib
    import types

    from transformers import AutoTokenizer

    snap = max(pathlib.Path.home().glob(f".cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/*"),
               default=None)
    if snap is None or (file and not (snap / file).exists()):
        pytest.skip(f"needs {repo} {file or ''} in the local Hugging Face cache")
    if file:
        from holon_std.weights.gguf.source import GGUFSource
        source = GGUFSource(snap / file)
    else:
        tok = AutoTokenizer.from_pretrained(snap)
        source = types.SimpleNamespace(name=repo, tokenizer=lambda: tok, eos_token_ids=frozenset())
    bundle = importlib.import_module(f"holon_plugins.models.{module}.bundle").Bundle(source)
    engine = FakeEngine(max_prompt=1 << 20)
    http = TestClient(build_app(engine, bundle))
    call = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
    messages = [{"role": "developer", "content": "You are pi. SYSTEM-PROMPT-MARKER"},
                {"role": "user", "content": [{"type": "text", "text": "Fix the tests."}]},
                {"role": "assistant", "content": None, "reasoning_content": "Read it first.", "tool_calls": [call]},
                {"role": "tool", "content": "print(1)", "tool_call_id": "call_1"}]

    def prompt(**fields):
        r = http.post("/v1/chat/completions", json={
            "messages": messages, "tools": PI_TOOLS, "stream": True, "stream_options": {"include_usage": True},
            "store": False, "max_completion_tokens": 64} | fields)
        assert r.status_code == 200, r.text
        return bundle.tokenizer.decode(engine.requests[-1][0])

    assert prompt(reasoning_effort="medium").count("SYSTEM-PROMPT-MARKER") == 1
    from holon_plugins.frontends.http.pipeline import Efforts
    assert Efforts(bundle).levels == levels
    if levels:
        assert prompt(reasoning_effort="low") != prompt(reasoning_effort="xhigh") == prompt()
        assert prompt(reasoning_effort="minimal") == prompt(reasoning_effort="low")


# -- round trips: a tiny Qwen3 on the CPU, Qwen3-0.6B on the GPU, served through the app ----------------------------

class LocalClient:
    """An EngineClient stepping an in-process engine (one request at a time)."""

    def __init__(self, engine):
        self.engine = engine

    async def generate(self, token_ids, params, rid=None, resume_output=0):
        try:
            self.engine.add(token_ids, params, rid=rid)
        except ValueError as e:
            yield TokenDelta(rid, [], finish_reason="error", error=str(e), kind=getattr(e, "kind", "client"))
            return
        running = params.n
        while running:
            if wait := self.engine.idle_for():
                await asyncio.sleep(wait)
            for d in self.engine.step():
                running -= d.finish_reason is not None
                yield d

    async def abort(self, rid):
        self.engine.abort(rid)

    async def stats(self):
        return self.engine.stats()


def _served(engine):
    from holon_plugins.models.qwen3.bundle import Bundle as Qwen3

    return TestClient(build_app(LocalClient(engine), Qwen3(engine.source)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny random Qwen3 over Qwen3's vocabulary, tokenizer and template, serving grammar.xgrammar. Whitespace-only
    tokens get zero logits, so its greedy JSON does not run to `max_tokens` in whitespace (D5: no cap)."""
    import torch
    from holon.core.engine import Engine, EngineConfig
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("needs Qwen3-0.6B's tokenizer in the local Hugging Face cache")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, tie_word_embeddings=False, eos_token_id=tok.convert_tokens_to_ids(
            "<|im_end|>")))
    with torch.no_grad():
        model.lm_head.weight[[i for i in range(len(tok)) if not tok.decode([i]).strip()]] = 0
    path = tmp_path_factory.mktemp("tiny_qwen3_chat")
    model.save_pretrained(path)
    tok.save_pretrained(path)
    engine = Engine(EngineConfig(model=str(path), device="cpu", dtype=torch.float32, page_size=16, max_seqs=2,
                                 max_step_tokens=512, max_model_len=1024, state_memory=16 << 20,
                                 slots={"logits_processor": "grammar.xgrammar"}, plugin_options={"grammar.workers": 1}))
    yield _served(engine)
    engine.close()


CITY = {"type": "function", "function": {"name": "get_weather", "strict": True, "parameters": {
    "type": "object", "properties": {"city": {"enum": ["Paris", "Rome"]}}, "required": ["city"],
    "additionalProperties": False}}}


def _round_trip(http, dialect):
    """A forced call, then the conversation with its result: (the call's arguments, whether it was a call, the second
    answer's prompt tokens beyond the first's, the second answer's status, its prompt tokens the prefix cache
    served)."""
    question = "What is the weather in Paris?"
    if dialect == "chat":
        body = {"messages": [{"role": "user", "content": question}], "tools": [CITY], "temperature": 0,
                "max_tokens": 100, "chat_template_kwargs": {"enable_thinking": False}}
        first = http.post("/v1/chat/completions", json=body | {"tool_choice": {
            "type": "function", "function": {"name": "get_weather"}}}).json()
        (call,), finish = first["choices"][0]["message"]["tool_calls"], first["choices"][0]["finish_reason"]
        args, n_prompt = json.loads(call["function"]["arguments"]), first["usage"]["prompt_tokens"]
        body["messages"] += [first["choices"][0]["message"], {"role": "tool", "tool_call_id": call["id"],
                                                               "content": "Sunny"}]
        r = http.post("/v1/chat/completions", json=body | {"max_tokens": 4})
        second = r.json()["usage"]
        return (args, finish == "tool_calls", second["prompt_tokens"] - n_prompt, r.status_code,
                second["prompt_tokens_details"]["cached_tokens"])
    if dialect == "messages":
        tool = {"name": "get_weather", "input_schema": CITY["function"]["parameters"], "strict": True}
        body = {"messages": [{"role": "user", "content": question}], "tools": [tool], "temperature": 0,
                "max_tokens": 100, "thinking": {"type": "disabled"}}
        events = _sse(http.post("/v1/messages", json=body | {"tool_choice": {"type": "tool", "name": "get_weather"},
                                                             "stream": True}))
        start = next(d["content_block"] for e, d in events if e == "content_block_start")
        args = json.loads("".join(d["delta"]["partial_json"] for e, d in events if e == "content_block_delta"))
        used = events[0][1]["message"]["usage"]
        n_prompt = used["input_tokens"] + used["cache_read_input_tokens"]           # Anthropic's split
        body["messages"] += [{"role": "assistant", "content": [start | {"input": args}]}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": start["id"], "content": "Sunny"}]}]
        r = http.post("/v1/messages", json=body | {"max_tokens": 4})
        second, stop = r.json()["usage"], events[-2][1]["delta"]["stop_reason"]
        return (args, stop == "tool_use", second["input_tokens"] + second["cache_read_input_tokens"] - n_prompt,
                r.status_code,
                second["cache_read_input_tokens"])
    body = {"input": question, "tools": [{"type": "function", **CITY["function"]}], "temperature": 0,
            "max_output_tokens": 100}
    first = http.post("/v1/responses", json=body | {"tool_choice": {"type": "function", "name": "get_weather"}}).json()
    (call,) = first["output"]
    body["input"] = [{"role": "user", "content": question}, call,
                     {"type": "function_call_output", "call_id": call["call_id"], "output": "Sunny"}]
    r = http.post("/v1/responses", json=body | {"max_output_tokens": 4})
    second = r.json()["usage"]
    n_more = second["input_tokens"] - first["usage"]["input_tokens"]
    return (json.loads(call["arguments"]), call["type"] == "function_call", n_more, r.status_code,
            second["input_tokens_details"]["cached_tokens"])


@pytest.mark.parametrize("dialect", DIALECTS)
def test_round_trip_on_a_tiny_model(tiny, dialect):
    args, called, n_more, status, cached = _round_trip(tiny, dialect)
    assert args["city"] in ("Paris", "Rome") and called and n_more > 0 and status == 200
    assert cached > 0                                    # the second turn reused the first's prompt, and says so


@pytest.mark.slow
@pytest.mark.model
def test_round_trip_on_qwen3_0_6b():
    """A real model through the app (GPU, graphs captured, grammar.xgrammar selected): a required call to a tool,
    the answer from its result (streamed), reasoning the model opens itself (Anthropic, streamed), and a strict
    JSON schema (Responses)."""
    import torch
    from holon.core.engine import Engine, EngineConfig

    if (snap := _snapshot("Qwen3-0.6B")) is None or not torch.cuda.is_available():
        pytest.skip("needs Qwen3-0.6B + GPU")
    engine = Engine(EngineConfig(model=str(snap), dtype=torch.bfloat16, max_seqs=4, max_model_len=2048,
                                 slots={"logits_processor": "grammar.xgrammar"}))
    try:
        http = _served(engine)
        tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city",
                                                 "parameters": {"type": "object", "properties": {
                                                     "city": {"type": "string"}}, "required": ["city"]}}}
        body = {"messages": [{"role": "user", "content": "What is the weather like in Paris today?"}],
                "tools": [tool], "temperature": 0, "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False}}
        first = http.post("/v1/chat/completions", json=body | {"tool_choice": "required",
                                                               "parallel_tool_calls": False}).json()["choices"][0]
        (call,) = first["message"]["tool_calls"]
        assert first["finish_reason"] == "tool_calls" and json.loads(call["function"]["arguments"]) == {"city": "Paris"}
        body["messages"] += [first["message"], {"role": "tool", "tool_call_id": call["id"],
                                                "content": "22 degrees Celsius and sunny"}]
        chunks = [e["choices"][0] for e in _events(http.post("/v1/chat/completions", json=body | {"stream": True}))]
        answer = "".join(c["delta"].get("content") or "" for c in chunks)
        assert chunks[-1]["finish_reason"] == "stop" and "22" in answer, answer

        question = {"role": "user", "content": "Is 7 prime? Answer yes or no."}
        events = _sse(http.post("/v1/messages", json={"max_tokens": 1000, "temperature": 0, "stream": True,
                                                      "messages": [question]}))
        kinds = [d["content_block"]["type"] for e, d in events if e == "content_block_start"]
        text = "".join(d["delta"].get("text", "") for e, d in events if e == "content_block_delta")
        assert kinds == ["thinking", "text"] and "yes" in text.lower(), (kinds, text)
        assert events[-2][1]["delta"]["stop_reason"] == "end_turn"

        schema = {"type": "object", "properties": {"capital": {"type": "string"}, "population_millions": {
            "type": "integer"}}, "required": ["capital", "population_millions"], "additionalProperties": False}
        out = http.post("/v1/responses", json={
            "input": "France's capital, as JSON.", "temperature": 0, "max_output_tokens": 300,
            "text": {"format": {"type": "json_schema", "name": "c", "schema": schema, "strict": True}}}).json()
        message = next(item for item in out["output"] if item["type"] == "message")
        assert out["status"] == "completed" and json.loads(message["content"][0]["text"])["capital"] == "Paris"
    finally:
        engine.close()
