"""The GPU prompt-lookup drafter (`drafters.ngram`): the lookup itself on synthetic histories, and lossless
speculation with it (and `std.spec.fixed_k`'s fallback) on a tiny Qwen3, on CPU."""
import contextlib
import dataclasses
import pathlib
import types

import pytest
import torch
from holon.api import SamplingParams
from holon.core.engine import Engine, EngineConfig
from holon_plugins.drafters.ngram.plugin import NGramDrafter

from .test_engine import GREEDY, tiny_case, tiny_checkpoint  # noqa: F401 — fixtures


def _drafter(k=3, n_max=3, n_min=2, length=32, device="cpu"):
    ctx = types.SimpleNamespace(options={"max_draft_tokens": k, "max_model_len": length, "max_seqs": 3},
                                static=lambda name, shape, dtype: torch.zeros(shape, dtype=dtype, device=device),
                                device=torch.device(device))
    return NGramDrafter(ctx, n_max, n_min)


def _lookup(d, hist, length, slots=None):
    """`d`'s lookup over the history rows `hist` [R, L] (at `slots`, default 0 … R − 1)."""
    slots = torch.arange(len(hist)) if slots is None else slots
    d.history[slots.to(d.history.device)] = hist.to(d.history.device)
    return d._lookup(slots.to(d.history.device), length.to(d.history.device))


def test_lookup_takes_the_latest_longest_match():
    d = _drafter()
    hist = torch.full((4, 32), -1)
    rows = [[5, 6, 7, 8, 9, 5, 6, 7, 1, 2, 5, 6, 7],      # last 3 (5 6 7) last seen at 5: drafts 1 2 5
            [1, 2, 3, 4, 9, 9, 3, 4],                      # no 3-gram (9 3 4); 2-gram (3 4) at 2: drafts 9 9 3
            [1, 2, 3, 4, 5],                               # nothing repeats
            [7, 8, 9, 7, 8]]                               # (7 8) at 0, followed by 9 7 8: drafts 9 7 8
    for r, toks in enumerate(rows):
        hist[r, : len(toks)] = torch.tensor(toks)
    length = torch.tensor([len(t) for t in rows])
    drafts, n, match = _lookup(d, hist, length)
    assert n.tolist() == [3, 3, 0, 3] and match.tolist() == [3, 2, 0, 2]     # (5 6 7); (3 4); -; (7 8)
    assert drafts[0].tolist() == [1, 2, 5] and drafts[1].tolist() == [9, 9, 3] and drafts[3].tolist() == [9, 7, 8]


def test_lookup_stops_at_the_current_length():
    d = _drafter(k=4, n_max=6)
    hist = torch.full((2, 32), -1)
    hist[0, :6] = torch.tensor([3, 4, 5, 6, 3, 4])                 # (3 4) at 0, then 5 6 3 4: only 4 known tokens
    hist[0, 6:9] = torch.tensor([7, 7, 7])                         # stale tokens past the length: never drafted
    hist[1, :14] = torch.tensor([2, 3, 4, 5, 9, 7, 3, 4, 5, 8, 2, 3, 4, 5])   # (2 3 4 5) at 0 beats a later (3 4 5)
    drafts, n, match = _lookup(d, hist, torch.tensor([6, 14]))
    assert n.tolist() == [4, 4] and drafts[0].tolist() == [5, 6, 3, 4] and drafts[1].tolist() == [9, 7, 3, 4]
    assert match.tolist() == [2, 4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_search_kernel_is_the_torch_ops():
    """The lookup's CUDA search (kernel.py), reading the history rows in place by slot, gives the torch path's drafts,
    counts and agreements: a copy longer than n_max, rows of 0, 1 and 2 tokens, a length inside the copy, a block
    boundary; slots out of order, the copy in one row only."""
    g = torch.Generator().manual_seed(0)
    hist = torch.randint(0, 20, (4, 3000), generator=g)
    hist[2, 2100:2300] = hist[2, 900:1100]
    slots, lengths = torch.tensor([2, 0, 3, 1]), torch.tensor([2200, 0, 1, 2])
    for n_max in (3, 16):
        torch_ops, cuda = _drafter(k=7, n_max=n_max, length=3000), _drafter(k=7, n_max=n_max, length=3000,
                                                                              device="cuda")
        assert cuda.kernel is not None
        for ln in (lengths, torch.full((4,), 1024), torch.full((4,), 2049)):
            want, got = _lookup(torch_ops, hist[slots], ln), _lookup(cuda, hist[slots], ln, slots)
            assert all(torch.equal(w, x.cpu()) for w, x in zip(want, got, strict=True))
        assert _lookup(torch_ops, hist[slots], lengths)[2][0] == n_max          # (the copy agrees past n_max)


def test_ngram_speculation_is_plain_greedy(tiny_checkpoint, tiny_case):  # noqa: F811
    prompts, expected = tiny_case
    prompts = [p + p[:6] for p in prompts]                         # repeats to find
    cfg = dict(model=str(tiny_checkpoint), device="cpu", dtype=torch.float32, page_size=4, max_seqs=3,
               max_step_tokens=10, max_model_len=64, state_memory=1 << 20)
    plain = Engine(EngineConfig(**cfg)).generate(prompts, GREEDY)
    for overlap in (False, True):
        engine = Engine(EngineConfig(**cfg, overlap=overlap, max_draft_tokens=3,
                                     slots={"drafter": "drafters.ngram", "draft_policy": "std.spec.fixed_k",
                      "verifier": "std.spec.greedy"},
                                     plugin_options={"spec.k": "3", "spec.fallback": 2}))
        seen, observe = [], engine.policy.observe

        def record(seq, k, n_draft, n_accept, seen=seen, observe=observe):
            seen.append((n_draft, n_accept))
            observe(seq, k, n_draft, n_accept)

        engine.policy.observe = record
        assert engine.generate(prompts, GREEDY) == plain
        assert any(n for n, _ in seen) and all(a <= 3 for _, a in seen)       # lookups hit (the prompts repeat)


SNAP = max(pathlib.Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*"), default=None)


@pytest.mark.model
def test_ngram_speculation_captures_graphs(qwen3_0_6b_engine):
    # The drafter runs inside the captured decode and verify graphs: nothing in it may sync with the host. Greedy
    # output stays plain greedy's up to bf16 batch-shape rounding (an agreement bound).
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SNAP)
    text = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n"
    prompts = [tok(text)["input_ids"], tok("1, 2, 3, 4, 5, 6, 7, 8,")["input_ids"]]
    params = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    cfg = dict(model=str(SNAP), dtype=torch.bfloat16, max_seqs=4, max_model_len=256)
    plain = qwen3_0_6b_engine.generate(prompts, params)
    engine = Engine(EngineConfig(**cfg, max_draft_tokens=3, plugin_options={"spec.k": "3", "spec.fallback": 2},
                                 slots={"drafter": "drafters.ngram", "draft_policy": "std.spec.fixed_k",
                                        "verifier": "std.spec.greedy"}))
    assert engine.executor.graphs is not None and len(engine.executor.graphs) > 0
    spec = engine.generate(prompts, params)
    agree = [next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))
             for a, b in zip(plain, spec, strict=True)]
    assert sum(agree) >= 0.75 * len(agree) * params.max_tokens, agree
    stats = engine.stats()                       # every verify step replayed a graph
    assert stats["spec_verify_steps"] > 0 and stats["spec_verify_steps_graphed"] == stats["spec_verify_steps"]


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.skipif(SNAP is None or not torch.cuda.is_available(), reason="needs Qwen3-0.6B + GPU")
def test_verify_graphs_equal_eager_on_the_same_padded_plans():
    # M0.4 §1.4: a graphed engine and one that runs the very same padded plans eagerly (its graph runner calls the
    # padded plan instead of replaying it) emit the same tokens and accept the same drafts, greedy and sampled — five
    # requests padded to the 8-row bucket, verify steps with the drafter and rewind inside. M0.5 §3.6: three of them
    # are constrained by the toy logits processor (even tokens only), two of those finish early so that free
    # requests take rows constrained ones held, and the plant `mask-rows-not-reset` must make the graphs differ.
    from holon_judge.planted import PLANTS
    from transformers import AutoTokenizer

    class Eager:                                 # no graph: every graphed step runs its padded plan eagerly
        def __len__(self):
            return 0

        def __contains__(self, key):
            return False

    tok = AutoTokenizer.from_pretrained(SNAP)
    texts = ["1, 2, 3, 4, 5, 6, 7, 8,", "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n", "a b c a b c a b",
             "The capital of France is Paris. The capital of France is", "for i in range(10):\n    print(i)\n"]
    prompts = [tok(t)["input_ids"] for t in texts]
    runs = [SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True),
            SamplingParams(temperature=0.8, top_p=0.9, seed=3, max_tokens=40, ignore_eos=True)]
    cfg = EngineConfig(model=str(SNAP), dtype=torch.bfloat16, max_seqs=8, max_model_len=256, max_draft_tokens=3,
                       plugin_options={"spec.k": "3", "spec.fallback": 2},
                       slots={"drafter": "drafters.ngram", "draft_policy": "std.spec.fixed_k",
                              "verifier": "std.spec.greedy", "logits_processor": "testing.toy_mask"})

    def generate(engine, params):
        rids = [engine.add(p, dataclasses.replace(params, max_tokens=12 if i in (1, 2) else params.max_tokens,
                                                  ext={"toy.even_after@1": {"marker": p[-1]}} if i < 3 else {}))
                for i, p in enumerate(prompts)]
        out = {r: [] for r in rids}
        while engine.has_work():
            for d in engine.step():
                out[d.rid] += d.token_ids
                assert d.finish_reason != "error", d
        return [out[r] for r in rids]

    outs = []
    for graphed, plant in ((True, None), (False, None), (True, "mask-rows-not-reset")):
        with PLANTS[plant]() if plant else contextlib.nullcontext():
            engine = Engine(cfg)
            if not graphed:
                engine.executor.graphs = Eager()
            outs.append(([generate(engine, params) for params in runs],
                         {k: v for k, v in engine.stats().items() if k.startswith("spec_") and "graphed" not in k}))
        stats = engine.stats()                   # the eager runner's graphed steps all miss (D3: `_decode`)
        assert stats["spec_verify_steps"] > 0 and stats["spec_verify_steps_graphed"] == (
            stats["spec_verify_steps"] if graphed else 0)
        assert stats["graph_misses"] == 0 if graphed else stats["graph_misses"] >= stats["spec_verify_steps"]
        assert all(t % 2 == 0 for run in outs[-1][0] for out in run[:3] for t in out)
        engine.close()                           # its memory is free before the next engine sizes its pools
    assert outs[0] == outs[1] != outs[2]
