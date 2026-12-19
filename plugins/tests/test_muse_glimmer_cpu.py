"""Muse Glimmer's model plugin on the CPU against transformers (docs/dev/v1-muse-glimmer.md acceptance 2(a), 2(b)).

2(a): the tiny model (`holon_testing.museglimmer_files`: 4 layers [sliding × 3, full], window 8, multiplier 0.5,
softcap 2, the real vocabulary) from its GGUF as llama.cpp's converter writes it, run by the engine in float32 with
the testing CPU providers. HF's logits are its head input x in each mode through the GGUF's f32 head and M9, in
float32 — checked against the logits HF itself returned: the fixture's top values, and every row's logsumexp and sum
over the full vocabulary. Each prompt (BOS and 39 ids) runs as its 65 fixture ids one-shot and in chunks of 13, and as
its 40-token prompt then 24 one-token greedy decode steps: every logit within 1e-4 of HF's, the top-1 identical, the
greedy tokens HF's. Holon's logits are the engine's head
over each step's trunk output (the rows in position order). A prefix hit gives bitwise the recompute's tokens and
logprobs. §4's plants (`holon_judge.planted.MUSE_PLANTS`) each fail 2(a), one-shot. D12: DFlash2 drafts on this model
with its raw table and head (the published forward's blocks); the plant `dflash_wrapped_head` changes them.

2(b): the tiny GGUF's tokenizer (`inkling2`) encodes every judge prompt's text and an edge corpus to the model's
tokenizer.json ids; the bundle's raw-completion ids are HF's `tokenizer(text)` (BOS prepended, D6); its chat renders
are HF's `apply_chat_template` ids, one BOS, for conversations covering a system message, tools, reasoning effort,
assistant reasoning / commentary / answer, parallel tool calls (arguments sent as JSON text) and tool results named
by id.

Needs the tiny GGUF: `MUSE_TINY_GGUF=<…/tiny-museglimmer/tiny-museglimmer-f32.gguf>` (built by `python -m
holon_testing.museglimmer_files --out <dir> --llama <llama.cpp 27c7a76>` in the golden venv; its sha256 is pinned),
else skipped with a warning; 2(b) also the model's tokenizer files in the HF cache (`meta-models/Muse-Glimmer-1.5-30B`
at the fixtures' revision), else skipped.
"""
import contextlib
import hashlib
import json
import os
import pathlib
import types
import warnings

import pytest
import torch
from holon.api import SamplingParams
from holon.core.engine import Engine, EngineConfig
from holon_judge.planted import MUSE_BUILD_PLANTS, MUSE_PLANTS, PLANTS
from holon_testing import museglimmer_files as m

GGUF = os.environ.get("MUSE_TINY_GGUF")
SKIP = ("Muse Glimmer's tiny-model proof (acceptance 2(a), 2(b)) did not run: set MUSE_TINY_GGUF to the tiny GGUF "
        "that `python -m holon_testing.museglimmer_files --out <dir> --llama <llama.cpp 27c7a76>` builds in the golden "
        "venv (docs/dev/release.md §22)")
if GGUF is None:
    warnings.warn(SKIP, stacklevel=1)       # loud: a skipped proof is not a passed one
pytestmark = pytest.mark.skipif(GGUF is None, reason=SKIP)
HF = m.tokenizer_dir()
BAR = 1e-4


@pytest.fixture(scope="module")
def tiny():
    """The file (its pin checked), the fixtures, and HF's logits per prompt and mode (`ref`, f32: ≈ 1e-7 from HF's),
    checked against the logits HF returned: its top ones, and per row the logsumexp and the sum over the full
    vocabulary, which cover every head row (a head misread the engine shares cannot hide in rows outside a top)."""
    path = pathlib.Path(GGUF)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.GGUF_SHA256
    fixtures, _ = m.load_fixtures()
    from holon_std.weights.gguf.source import GGUFSource

    source = GGUFSource(path)
    head, g = dict(source.tensors())["output.weight"].float(), source.config()["gguf"]
    cap, scale = g["final_logit_softcapping"], g["logit_scale"]
    ref = {}
    for p in range(m.PROMPTS):
        for mode in m.MODES:
            logits = cap * torch.tanh(fixtures[f"p{p}.x.{mode}"] @ head.T * scale / cap)      # M9
            top, full, (lse, total) = logits.topk(m.TOP), logits.double(), fixtures[f"p{p}.vocab.{mode}"].double().T
            assert torch.equal(top.indices, fixtures[f"p{p}.top.{mode}.ids"].long())
            assert (top.values - fixtures[f"p{p}.top.{mode}.values"]).abs().max() <= 1e-6
            assert (full.logsumexp(-1) - lse).abs().max() <= 1e-5                          # measured ≤ 5e-7
            assert ((full.sum(-1) - total).abs() / full.norm(dim=-1)).max() <= 1e-5        # measured ≤ 3e-7
            ref[p, mode] = logits
    return types.SimpleNamespace(path=path, fixtures=fixtures, ref=ref)


def _engine(path, chunk: int, prefix: bool = False) -> Engine:
    return Engine(EngineConfig(str(path), device="cpu", dtype=torch.float32, page_size=16, max_seqs=1,
                               max_step_tokens=chunk, max_model_len=256, state_memory=64 << 20, prefix_cache=prefix))


@pytest.fixture(scope="module")
def oneshot(tiny):
    engine = _engine(tiny.path, 128)
    yield engine
    engine.close()


def _logits(engine: Engine, ids: list[int], n: int) -> tuple[torch.Tensor, list[int]]:
    """Greedy `n` tokens after `ids`: the engine's head over every step's trunk output (each token's logits, in
    position order: the prompt's, then each decode step's), and the tokens."""
    model, trunk = engine.executor.model, []
    hook = model.layers[-1].register_forward_hook(lambda module, args, out: trunk.append(out.clone()) and None)
    rid, tokens = engine.add(ids, SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)), []
    try:
        while engine.has_work():
            tokens += [t for d in engine.step() if d.rid == rid for t in d.token_ids]
    finally:
        hook.remove()
    with torch.inference_mode():
        return model.head(torch.cat(trunk)).double(), tokens


def _check(tiny, engine: Engine, mode: str, prompts=range(m.PROMPTS)) -> dict:
    """The engine against HF in `mode`: the largest |Δ logit|, the top-1 flips, the greedy tokens that differ."""
    stats = {"delta": 0.0, "top1": 0, "tokens": 0}
    for p in prompts:
        ids, want = tiny.fixtures[f"p{p}.ids"].tolist(), tiny.ref[p, mode]
        if mode == "decode":                    # the prefill's last row, then one row per decode step
            logits, tokens = _logits(engine, ids[:m.PROMPT], m.DECODE + 1)
            logits = logits[m.PROMPT - 1:]
            stats["tokens"] += sum(a != b for a, b in zip(tokens, ids[m.PROMPT:], strict=True))
        else:
            logits, _ = _logits(engine, ids, 1)
        stats["delta"] = max(stats["delta"], float((logits - want).abs().max()))
        stats["top1"] += int((logits.argmax(-1) != want.argmax(-1)).sum())
    return stats


@pytest.mark.parametrize("mode", m.MODES)
def test_the_engine_matches_hf(tiny, oneshot, mode):
    engine = _engine(tiny.path, m.CHUNK) if mode == "chunked" else oneshot
    stats = _check(tiny, engine, mode)
    print(f"2(a) {mode}: {stats}")
    assert stats["delta"] <= BAR and stats["top1"] == stats["tokens"] == 0, stats


@pytest.mark.parametrize("plant", sorted(MUSE_PLANTS))
def test_plants_fail(tiny, oneshot, plant):
    """§4: each fails 2(a) one-shot (the clean run: ≈ 1.4e-5). The build-time plants on an engine of their own, the
    others on the shared one."""
    with MUSE_PLANTS[plant]():
        engine = _engine(tiny.path, 128) if plant in MUSE_BUILD_PLANTS else oneshot
        try:
            stats = _check(tiny, engine, "oneshot", prompts=(0,))
        finally:
            if engine is not oneshot:
                engine.close()
    print(f"plant {plant}: {stats}")
    assert stats["delta"] > BAR or stats["top1"], (plant, stats)


def test_a_prefix_hit_is_bitwise_a_recompute(tiny):
    """A request continuing a cached one resumes at its last full page (32) with the recompute's greedy tokens and
    logprobs, bitwise: both run 16-row prompt steps, so every step's matmuls see the same rows on both sides."""
    ids = tiny.fixtures["p0.ids"].tolist()
    params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True, logprobs=1)
    plain = _decode(_engine(tiny.path, 16), ids[:52], params)
    engine = _engine(tiny.path, 16, prefix=True)
    _decode(engine, ids[:40], SamplingParams(temperature=0.0, max_tokens=1))
    hit = _decode(engine, ids[:52], params)
    assert engine.stats()["prefix_tokens_saved"] == 32
    assert hit == plain


def _decode(engine: Engine, ids: list[int], params: SamplingParams) -> list:
    rid, out = engine.add(ids, params), []
    while engine.has_work():
        out += [(d.token_ids, d.logprobs.token if d.logprobs else None) for d in engine.step() if d.rid == rid]
    return out


@pytest.mark.parametrize("plant", [None, "dflash_wrapped_head"])
def test_dflash_drafts_with_the_raw_table_and_head(tiny, tmp_path, plant):
    """D12: DFlash2 (a tiny random draft of the model's width, masked by the released draft's id) embeds its block
    with the raw table and scores its candidates with the raw head: each greedy block, drafted after a prefill of a
    prompt cut, is the published forward's (`reference.py`) on the GGUF's `token_embd` and `output` rows over the
    streams the target's taps saw. The plant (the soft-capped head) changes the drafts."""
    from holon_plugins.drafters.dflash.reference import Reference
    from holon_std.weights.gguf.source import GGUFSource
    from holon_testing import dflash_files
    from safetensors.torch import load_file

    draft = dflash_files.save(tmp_path, 64, m.VOCAB, (0, 2), mask=201818)
    with PLANTS[plant]() if plant else contextlib.nullcontext():
        engine = Engine(EngineConfig(str(tiny.path), device="cpu", dtype=torch.float32, page_size=16, max_seqs=1,
                                     max_step_tokens=128, max_model_len=256, state_memory=64 << 20,
                                     prefix_cache=False, max_draft_tokens=7,
                                     plugin_options={"spec.k": "7", "dflash.path": str(draft)},
                                     slots={"drafter": "drafters.dflash", "draft_policy": "std.spec.fixed_k",
                                            "verifier": "std.spec.rejection"}))
    drafter, model = engine.executor.drafter, engine.executor.model
    taps, blocks, walk = {}, [], drafter.walk
    for n, layer in enumerate(drafter.cfg["taps"]):
        model.taps.setdefault(layer, []).append(lambda h, ctx, n=n: taps.__setitem__(n, h.clone()))
    drafter.walk = lambda *a: blocks.append(out := walk(*a)) or out
    t = dict(GGUFSource(tiny.path).tensors())
    ref = Reference(load_file(draft / "model.safetensors"), drafter.cfg, t["token_embd.weight"].float(),
                    t["output.weight"].float())
    same = []
    for p in range(m.PROMPTS):
        for cut in range(12, m.PROMPT + 1, 4):
            ids = tiny.fixtures[f"p{p}.ids"].tolist()[:cut]
            anchor = engine.generate([ids], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))[0][0]
            hidden = ref.block(torch.cat([taps[n] for n in range(len(taps))], -1), anchor)
            same.append(torch.equal(blocks[-1][0][0], ref.greedy(hidden, anchor, drafter.top_k)))
    engine.close()
    print(f"D12 {plant}: {sum(same)} of {len(same)} blocks the reference's")
    assert all(same) if plant is None else not all(same), same


# -- 2(b): the tokenizer, BOS and the chat render ----------------------------------------------------------------------
CORPUS = [
    "Hello, world! It's a test; we'll see what's what.",
    "I'M SHOUTING, YOU'RE NOT, THEY'VE GONE, SHE'D GO. DON'T. don'T. They'Re",
    "CamelCase words: HelloWorld XMLHttpRequest iPhone McDonald'S ÆsirÖl",
    "The year 2026 has 365 days, 8,760 hours and 31536000 seconds; π ≈ 3.14159265358979.",
    "paths a/b/c and /usr/local/bin//x, urls https://example.com/a/b?q=1&r=two#frag, a.b@c.org",
    "  leading spaces, trailing spaces   \n\nand blank lines\r\n\tand tabs\t\t",
    "def f(x):\n    return x ** 2 + 1  # comment\n\nprint(f(12345678))",
    "中文测试：今天天气很好。数字１２３和123。日本語のテキスト。한국어 문장입니다.",
    "Русский текст: Ёлка, ёж. النص العربي. हिन्दी पाठ। ไทย: กรุงเทพ. Ελληνικά.",
    "emoji 😀🎉👩‍💻🇫🇷 and symbols ©®™ ∑∫√∞ ≠ ≤ ≥; combining é vs é; ﬁ; ＡＢＣ",
    "<|begin_of_text|><|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>4<|eot|>",
    "< |eot|> and < |start|> (the template's escapes), <image> < image>, <|patch|><|video|>",
    "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"k\">v</atem:parameter>\n</atem:invoke>",
    "<tool_output name=\"search\">\n3 results\n</tool_output><|end_of_text|><|reserved_special_token_100|>",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 1234567890123456789 0.000001 -42 1e-9",
    "",
    " ",
    "\n",
]


@pytest.fixture(scope="module")
def bundle(tiny):
    from holon_plugins.models.muse_glimmer.bundle import Bundle
    from holon_std.weights.gguf.source import GGUFSource

    return Bundle(GGUFSource(tiny.path))


@pytest.fixture(scope="module")
def hf_tok():
    if not (HF / "tokenizer.json").is_file() or not (HF / "chat_template.jinja").is_file():
        pytest.skip(f"needs {m.TOKENIZER[0]}'s tokenizer files at revision {m.TOKENIZER[1]} in the HF cache")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(HF)


def test_the_files_tokenizer_is_the_models(bundle, hf_tok):
    """Every judge prompt's text and the edge corpus encode to tokenizer.json's ids (no specials added); every added
    token is one id."""
    from tokenizers import Tokenizer

    tok, hf = bundle.tokenizer._tok, Tokenizer.from_file(str(HF / "tokenizer.json"))
    prompts = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts"
    texts = dict.fromkeys(CORPUS + [json.loads(line)["text"] for p in sorted(prompts.glob("*.jsonl"))
                                    for line in p.read_text().splitlines() if line and json.loads(line).get("text")])
    assert len(texts) > len(CORPUS) + 20
    for text in texts:
        assert tok.encode(text, add_special_tokens=False) == hf.encode(text, add_special_tokens=False).ids, text[:80]
    for i, added in hf_tok.added_tokens_decoder.items():
        assert tok.encode(added.content, add_special_tokens=False) == [i], added.content


def test_a_raw_completion_starts_with_bos(bundle, hf_tok):
    """D6: the bundle's `encode` (a raw prompt) is HF's `tokenizer(text)`: BOS from the file, then the text."""
    for text in CORPUS[:12]:
        assert bundle.tokenizer.encode(text) == hf_tok(text).input_ids, text
    assert bundle.tokenizer.encode("")[0] == m.BOS


TOOLS = [{"type": "function", "function": {
             "name": "get_weather", "description": "Weather in a city.",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                             "unit": {"type": "string", "enum": ["c", "f"]}},
                            "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": "Search the news.",
                                           "parameters": {"type": "object", "properties": {
                                               "query": {"type": "string"}, "limit": {"type": "integer"}}}}}]


def _call(rid: str, name: str, arguments: str) -> dict:
    return {"id": rid, "type": "function", "function": {"name": name, "arguments": arguments}}


AGENT = [
    {"role": "system", "content": "You are a careful agent. Reasoning effort is set by the caller."},
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"role": "assistant", "reasoning_content": "Two cities: two calls.", "content": "Checking both cities.",
     "tool_calls": [_call("call_1", "get_weather", '{"city": "Paris", "unit": "c"}'),
                    _call("call_2", "get_weather",
                          '{"city": "Rome", "unit": null, "days": [1, 2], "extra": {"wind": true, "rain": false}}')]},
    {"role": "tool", "tool_call_id": "call_1", "content": "18C, sunny"},
    {"role": "tool", "tool_call_id": "call_2", "content": "24C <|eot|> clear"},
    {"role": "assistant", "reasoning_content": "Both known.", "content": "Paris 18C, Rome 24C."},
    {"role": "user", "content": "Thanks! Now search \"muse\" news."},
    {"role": "assistant", "content": "", "tool_calls": [
        _call("call_3", "search", '{"query": "muse \\"glimmer\\"\\nnews", "limit": 3}')]},
    {"role": "tool", "name": "search", "content": "3 results"},
    {"role": "assistant", "content": "Reading them now.", "recipient": "commentary"},
    {"role": "assistant", "reasoning_content": "Summarise the three.", "content": "Here they are."},
    {"role": "user", "content": "And tomorrow?"},
]
DATE = {"current_date": "2026-12-19"}
CHATS = {
    "plain, effort low": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
                           {"role": "assistant", "content": "4"}, {"role": "user", "content": "And 3+3?"}],
                          {"reasoning_effort": "low"}),
    "no system, default effort": ([{"role": "user", "content": "hi"}], {}),
    "agent, tools, effort high": (AGENT, {"tools": TOOLS, "reasoning_effort": "high"}),
    "agent, effort medium, no generation prompt": (AGENT[:-1], {"tools": TOOLS, "reasoning_effort": "medium",
                                                                "add_generation_prompt": False}),
    "reasoning only, effort xhigh": ([{"role": "user", "content": "Think."},
                                      {"role": "assistant", "reasoning_content": "Hmm."},
                                      {"role": "user", "content": "Go on."}], {"reasoning_effort": "xhigh"}),
}


def _dict_arguments(messages: list[dict]) -> list[dict]:
    """The messages as HF's template takes them: tool-call arguments as mappings."""
    return [{**msg, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(
        c["function"]["arguments"])}} for c in msg["tool_calls"]]} if msg.get("tool_calls") else msg
            for msg in messages]


@pytest.mark.parametrize("chat", CHATS)
def test_the_chat_render_is_hfs(bundle, hf_tok, chat):
    """D6: the rendered prompt's ids are `apply_chat_template`'s, one BOS first (the template writes it; the bundle
    adds none); the bundle parses arguments sent as JSON text."""
    messages, kw = CHATS[chat]
    kw = DATE | kw
    tools, gen = kw.pop("tools", None), kw.pop("add_generation_prompt", True)
    ours = bundle.render_chat(messages, tools, add_generation_prompt=gen, **kw)
    want = hf_tok.apply_chat_template(_dict_arguments(messages), tools=tools, add_generation_prompt=gen,
                                      tokenize=True, **kw)
    want = want if isinstance(want, list) else want["input_ids"]
    assert ours == want
    assert ours[0] == m.BOS and ours.count(m.BOS) == 1
