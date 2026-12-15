"""The MTP drafter (docs/dev/m04-spec.md D2, D3) on a tiny Qwen3.5 with an MTP block, on CPU; and its CUDA glue.

- Lossless: speculative greedy decoding with `drafters.mtp` emits what plain greedy decoding does (depth 0 and 1,
  prefix hits); so does `drafters.hybrid` over it, with prompt lookup taking rows over and wide verify steps
  (`std.spec.cost_k` at a cheap wide width, one running request; the agreement gate off, which a random head would
  never pass, and the long agreement a wide row needs cut to its loops' few tokens).
- L0-drafter: the drafter's draft logits after a prefill — the first from the new token and the target's final-norm
  hidden of the position before it, the next ones chained on the head's own output — equal those of transformers' own
  Qwen3.5 decoder layer loaded with the MTP block's weights (llama.cpp's pairing: the head's row at position p takes
  token p and the target's hidden of p − 1, zeros for the first), to fp32 rounding.
- The drafter's CUDA glue kernels (pairing, carry, each draft's argmax and store) bitwise the torch ops they replace
  (with a GPU; compute-sanitizer memcheck: `-k glue`).
- A draft vocabulary (docs/dev/v1-draft-start.md D3, bar 6) on the tiny Qwen4 with a Q8_0 output head: each draft is
  `ids[argmax(full_logits[:, ids])]`, the outputs plain greedy's, and the identity subset bitwise the full head's run;
  the files it refuses; on a GPU, the N-row head's logits the full head's at its rows, bitwise, by one kernel.
"""
import hashlib
import itertools
import json

import gguf
import pytest
import torch
from holon.api import SamplingParams
from holon.core.engine import Engine, EngineConfig
from holon_judge.snapshot import Request, record
from holon_plugins.drafters.hybrid import plugin as hybrid
from holon_plugins.drafters.mtp import plugin as mtp
from holon_testing import qwen4exp_files
from holon_testing.qwen3_5_files import can_convert, convert, save, tiny_hf
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

GREEDY = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    model = tiny_hf(4, seed=1)
    path = save(model, tmp_path_factory.mktemp("tiny_qwen3_5_mtp"), mtp=True)
    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, 320, (n,), generator=g).tolist() for n in (5, 70, 131, 30)]
    plain = _engine(path, max_draft_tokens=0).generate(prompts, GREEDY)
    return model, path, prompts, plain


def _engine(path, **kw) -> Engine:
    cfg = dict(model=str(path), device="cpu", dtype=torch.float32, page_size=4, max_seqs=3, max_step_tokens=256,
               max_model_len=256, state_memory=8 << 20, max_draft_tokens=3, plugin_options={"spec.k": "3"},
               slots={"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k",
                      "verifier": "std.spec.greedy"}) | kw
    return Engine(EngineConfig(**cfg))


HYBRID = dict(max_seqs=1, max_draft_tokens=6, slots={"drafter": "drafters.hybrid", "draft_policy": "std.spec.cost_k",
                                                    "verifier": "std.spec.greedy"},
              plugin_options={"spec.k": "2", "hybrid.agree": "off", "spec.cost": "0.5", "recurrent.checkpoints": "4"})


@pytest.mark.parametrize("drafter", ["mtp", "hybrid"])
@pytest.mark.parametrize("overlap", [False, True], ids=["depth0", "depth1"])
def test_mtp_speculation_is_plain_greedy(tiny, overlap, drafter, monkeypatch):
    _, path, prompts, plain = tiny
    monkeypatch.setattr(hybrid, "WIDE", 3)
    engine = _engine(path, overlap=overlap, **(HYBRID if drafter == "hybrid" else {}))
    assert "mtp.kv" in engine.executor.planners
    assert engine.generate(prompts, GREEDY) == plain
    assert engine.generate(prompts, GREEDY) == plain and engine.state.tokens_saved > 0
    stats = engine.stats()                       # every verify row counted once, by k and the drafts it accepted
    if drafter == "hybrid":                      # rows the lookup took over, verified at the wide width too
        assert stats["std.spec.cost_k.lookup_rows"] > 0 and stats["std.spec.cost_k.wide_rows"] > 0
    else:
        rows = sum(n for key, n in stats.items() if key.startswith("spec_rows_k3_accepting_"))
        assert 0 < rows and stats["spec_drafted"] == 3 * rows      # MTP drafts every row at the maximum k
    steps, overlapped = stats["spec_verify_steps"], stats["spec_verify_steps_overlapped"]
    assert 0 < overlapped <= steps if overlap else overlapped == 0      # a step after a forced commit is at depth 0


def _reference(model, weights, tokens: list[int], hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers' MTP forward over rows (tokens[p], hidden[p − 1]) at positions 0 … n−1: logits and head outputs."""
    cfg = model.config
    full = next(i for i, t in enumerate(cfg.layer_types) if t == "full_attention")
    norm = lambda name: hf.Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).requires_grad_(False)   # noqa: E731
    enorm, hnorm, mnorm = norm("e"), norm("h"), norm("m")
    enorm.weight.copy_(weights["mtp.pre_fc_norm_embedding.weight"])
    hnorm.weight.copy_(weights["mtp.pre_fc_norm_hidden.weight"])
    mnorm.weight.copy_(weights["mtp.norm.weight"])
    layer = hf.Qwen3_5DecoderLayer(cfg, layer_idx=full).eval()
    layer.load_state_dict({k.removeprefix("mtp.layers.0."): v for k, v in weights.items()
                           if k.startswith("mtp.layers.0.")})
    n = len(tokens)
    prev = torch.cat([torch.zeros(1, cfg.hidden_size), hidden[: n - 1]])
    x = torch.nn.functional.linear(torch.cat([enorm(model.model.embed_tokens(torch.tensor(tokens))), hnorm(prev)], -1),
                                   weights["mtp.fc.weight"])[None]
    positions = torch.arange(n)[None]
    pe = model.model.rotary_emb(x, positions[None].expand(3, 1, n))
    mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
    out = mnorm(layer(x, position_embeddings=pe, attention_mask=mask, position_ids=positions))[0]
    return model.lm_head(out), out


@torch.no_grad()
def test_mtp_draft_logits_match_transformers(tiny):
    model, path, prompts, _ = tiny
    engine = _engine(path, overlap=False)
    drafter, k = engine.executor.drafter, 3
    seen, head = [], drafter.lm_head
    drafter.lm_head = lambda x: seen.append(head(x)) or seen[-1]
    prompt = prompts[1]
    engine.add(prompt, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
    engine.step()                                                # the prefill, then the drafter's k drafts
    assert len(seen) == k

    weights = load_file(str(path / "model.safetensors"))
    hidden = model.model(torch.tensor([prompt])).last_hidden_state[0]           # final-norm, the lm_head input
    tokens = prompt + [int(model.lm_head(hidden[-1]).argmax())]                  # + the token the target sampled
    for i in range(k):                  # chained rows pair each draft with the head's output of the row before it
        logits, out = _reference(model, weights, tokens, hidden)
        torch.testing.assert_close(seen[i][0], logits[-1], rtol=1e-4, atol=1e-4)
        tokens, hidden = tokens + [int(logits[-1].argmax())], torch.cat([hidden, out[-1:]])


@pytest.mark.skipif(not can_convert(), reason="needs llama.cpp's converter and the Qwen3.8 tokenizer")
@torch.no_grad()
def test_mtp_from_gguf_drafts_as_from_hf(tmp_path):
    # The same tiny checkpoint, converted by llama.cpp (the MTP block as `blk.4.nextn.*` and `blk.4.*`, norms w + 1):
    # its draft logits equal the HF checkpoint's, and speculation stays lossless.
    model = tiny_hf(4, seed=1, vocab=248320)
    path = save(model, tmp_path, mtp=True)
    gguf = convert(path)
    prompt = torch.randint(0, 248320, (40,), generator=torch.Generator().manual_seed(5)).tolist()
    seen = {}
    for name, source, kind in (("hf", path, "hf_safetensors"), ("gguf", gguf, "gguf")):
        engine = _engine(source, overlap=False, source=kind)
        drafter, logits = engine.executor.drafter, []
        head = drafter.lm_head
        drafter.lm_head = lambda x, head=head, logits=logits: logits.append(head(x)) or logits[-1]
        engine.add(prompt, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True))
        engine.step()
        seen[name] = torch.cat(logits)
        plain = _engine(source, max_draft_tokens=0, source=kind).generate([prompt], GREEDY)
        assert _engine(source, source=kind).generate([prompt], GREEDY) == plain
    torch.testing.assert_close(seen["gguf"], seen["hf"], rtol=1e-4, atol=1e-4)


def test_a_missing_mtp_pack_is_named(tiny, tmp_path):
    """A target whose files hold no MTP head (Qwen3.8-Flash-Next's GGUF: its lock names a pack of its own) and no
    `mtp.path`: the start fails with the resolver's error (no retry would serve), saying how to name a head file and
    how to serve without one; `mtp.path` naming no file says so, and naming a file the head does not load from (here
    one of another form) fails with the same error type, naming the file (docs/dev/v1-qwen4-35b.md D5)."""
    import gguf
    import numpy as np
    from holon.core.plugins import PluginError

    _, path, _, _ = tiny
    (tmp_path / "config.json").write_bytes((path / "config.json").read_bytes())
    weights = load_file(path / "model.safetensors")
    save_file({k: v for k, v in weights.items() if not k.startswith("mtp.")}, tmp_path / "model.safetensors",
              metadata={"format": "pt"})
    with pytest.raises(PluginError, match=r"no pack of its own is named \(mtp.path\).*--max-draft-tokens 0"):
        _engine(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"no MTP pack .*absent.gguf \(mtp.path\).*--max-draft-tokens 0"):
        _engine(path, plugin_options={"spec.k": "3", "mtp.path": str(tmp_path / "absent.gguf")})
    other = gguf.GGUFWriter(tmp_path / "other.gguf", "qwen35")
    other.add_tensor("blk.0.other.weight", np.zeros(4, np.float32))
    other.write_header_to_file()
    other.write_kv_data_to_file()
    other.write_tensors_to_file()
    other.close()
    with pytest.raises(PluginError, match=r"did not load from .*other.gguf \(.*\); a head file must match the "
                                          r"model's own form; pass --plugin-options mtp.path=<file>"):
        _engine(path, plugin_options={"spec.k": "3", "mtp.path": str(tmp_path / "other.gguf")})


def _vocab(directory, ids: list[int], counts: list[int] | None = None, vocab: int = qwen4exp_files.VOCAB) -> str:
    """A draft vocabulary file in `directory`, as `holon_tools draft-vocab` writes one; its sha16."""
    data = json.dumps({"model": "tiny/qwen4", "tokenizer": "0" * 16, "vocab": vocab, "ids": ids,
                       "counts": counts or [1] * len(ids)}, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    (directory / f"{digest}.json").write_bytes(data)
    return digest


@pytest.fixture(scope="module")
def qwen4(tmp_path_factory):
    """The tiny Qwen4 (`random_gguf`: close to a bigram, so drafts are accepted) with its output head in Q8_0, as the
    real file's is quantized, and the drafter's vocabularies in a directory of the test's."""
    directory = tmp_path_factory.mktemp("qwen4_vocab")
    path = qwen4exp_files.random_gguf(directory / "tiny-qwen4exp.gguf", head=gguf.GGMLQuantizationType.Q8_0)
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, qwen4exp_files.ENDOFTEXT, (n,), generator=g).tolist() for n in (20, 45)]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mtp, "VOCABS", directory)
        yield path, directory, prompts


def _qwen4(path, max_draft_tokens: int = 3, **options) -> Engine:
    return Engine(EngineConfig(model=str(path), device="cpu", dtype=torch.float32, page_size=16, max_seqs=2,
                               max_step_tokens=64, max_model_len=256, state_memory=16 << 20,
                               max_draft_tokens=max_draft_tokens, plugin_options={"spec.k": "3"} | options,
                               slots={"drafter": "drafters.mtp", "draft_policy": "std.spec.fixed_k",
                                      "verifier": "std.spec.greedy"}))


def _drafting(engine: Engine, prompts) -> tuple:
    """The run's snapshot, its verify rows by drafts accepted, and the drafter's log: each run's marker, the tokens
    each sub-step embeds (after the first, the row's previous draft) and each head call's input and logits."""
    d, log = engine.executor.drafter, []
    run, embed, head = d.run, d.embed, d.lm_head
    d.run = lambda ctx, h: log.append(("run",)) or run(ctx, h)
    d.embed = lambda t: log.append(("embed", t.clone())) or embed(t)
    d.lm_head = lambda x: log.append(("head", x.clone(), y := head(x))) or y
    snap = record(engine, [Request(p, GREEDY) for p in prompts])
    rows = {k: n for k, n in engine.stats().items() if k.startswith("spec_rows_")}
    return snap, rows, log


def test_a_draft_vocabulary_drafts_its_rows_argmax_and_stays_greedy(qwen4):
    """Bar 6 (CPU): over even ids, which exclude the full head's argmax on some draft rows, each draft is
    `ids[argmax(full_logits[:, ids])]` (the next sub-step embeds it), the subset head's logits are the full head's at
    its rows, and the outputs are plain greedy's with drafts still accepted; the identity subset is the full head's run
    bitwise: drafts, logits, acceptance counts and the snapshot trace."""
    path, directory, prompts = qwen4
    full = _drafting(_qwen4(path), prompts)
    same = _drafting(_qwen4(path, **{"mtp.vocab": _vocab(directory, list(range(qwen4exp_files.VOCAB)))}), prompts)
    assert same[0] == full[0] and same[1] == full[1]
    assert all(a[0] == b[0] and all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
               for a, b in zip(same[2], full[2], strict=True))
    ids = torch.arange(0, qwen4exp_files.VOCAB, 2)
    engine = _qwen4(path, **{"mtp.vocab": _vocab(directory, ids.tolist())})
    assert engine.executor.model.lm_head._q is not None and engine.executor.drafter.lm_head._q is not None  # by part
    snap, rows, log = _drafting(engine, prompts)
    plain = _qwen4(path, max_draft_tokens=0).generate(prompts, GREEDY)
    assert snap.streams == [[out] for out in plain]
    assert sum(n for k, n in rows.items() if not k.endswith("_0")) > 0          # drafts still accepted
    checked = outside = 0
    whole = engine.executor.model.lm_head
    for a, b in itertools.pairwise(log):
        if a[0] == "head" and b[0] == "embed":                                  # a draft the next sub-step embeds
            logits = whole(a[1])
            torch.testing.assert_close(a[2], logits[:, ids], rtol=0, atol=1e-5)
            assert torch.equal(b[1], ids[logits[:, ids].argmax(-1)])
            checked += len(b[1])
            outside += int((logits.argmax(-1) % 2).sum())                      # the full argmax not in the subset
    assert checked > 0 and outside > 0


def test_a_draft_vocabulary_the_drafter_refuses(qwen4, tmp_path):
    """A digest with no file, a file not hashing to its name, another vocabulary size, ids out of range or not
    ascending, and a `mtp.vocab_min` keeping none: refused at build, saying how to make the file; unset, the full
    head."""
    _, directory, _ = qwen4
    v = qwen4exp_files.VOCAB
    assert mtp.subset({}, v) is None
    good = _vocab(directory, [1, 5, 9], [3, 1, 2])
    assert mtp.subset({"mtp.vocab": good}, v) == [1, 5, 9]
    assert mtp.subset({"mtp.vocab": good, "mtp.vocab_min": "2"}, v) == [1, 9]
    edited = _vocab(directory, [1, 2])
    (directory / f"{edited}.json").write_text((directory / f"{edited}.json").read_text().replace("[1,2]", "[1,3]"))
    for options, says in (({"mtp.vocab": "0123456789abcdef"}, "no draft vocabulary 0123456789abcdef"),
                          ({"mtp.vocab": edited}, "does not hash to its name"),
                          ({"mtp.vocab": _vocab(directory, [1], vocab=v + 1)}, f"over {v + 1} tokens; this target "
                                                                                 f"has {v}"),
                          ({"mtp.vocab": _vocab(directory, [1, v])}, "ascending, unique and below"),
                          ({"mtp.vocab": _vocab(directory, [5, 1])}, "ascending, unique and below"),
                          ({"mtp.vocab": good, "mtp.vocab_min": "4"}, "0 ids")):
        with pytest.raises(ValueError, match=says) as e:
            mtp.subset(options, v)
        assert "then ship it with `python -m holon_tools draft-vocab <sha16>.json --ship`" in str(e.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["residual", "norm"])
def test_glue_kernels_are_the_torch_ops(dtype):
    """The drafter's CUDA glue (kernel.py) bitwise the torch ops it replaces: the pairing (rows inside the step, a row
    without tokens, a carried hidden kept, one dropped as not the position before, a sequence's start), the carry
    after a verify step and after a prompt step, and each draft's argmax with its store (ties, a NaN, -inf, bf16 and
    f32 logits, a vocabulary not a multiple of the block), mapped through a draft vocabulary's ids or not."""
    from holon_plugins.drafters.mtp import kernel
    g = torch.Generator(device="cuda").manual_seed(0)
    w, units = 3000, 6
    qs = torch.tensor([0, 4, 4, 8, 9, 13], dtype=torch.int32, device="cuda")      # row 1 has no tokens
    slots = torch.tensor([5, 1, 0, 3, 2], device="cuda")
    t = int(qs[-1])
    hn = torch.randn(t, w, device="cuda", generator=g).to(dtype)
    positions = torch.tensor([7, 8, 9, 10, 20, 21, 22, 23, 0, 5, 6, 7, 8], device="cuda")
    carry0 = torch.randn(units, w, device="cuda", generator=g).to(dtype)
    carry_at0 = torch.tensor([19, 3, 3, 0, -1, 6], device="cuda")    # rows 0, 2 kept; 3 starts; 4 not the one before
    first = qs[:-1]
    prev = torch.full((t, w), float("nan"), device="cuda").bfloat16()
    want = prev.clone()
    want[1:] = hn[:-1]
    start = positions[first]
    carried = carry0[slots] * ((carry_at0[slots] == start - 1) & (start > 0))[:, None]
    want[first[[0, 2, 3, 4]]] = carried[[0, 2, 3, 4]].to(want.dtype)              # (the empty row's first is row 2's)
    kernel.pair(hn, prev, carry0.clone(), carry_at0.clone(), positions, qs, slots)
    assert torch.equal(prev[1:].view(torch.int16), want[1:].view(torch.int16))
    assert torch.equal(prev[0].view(torch.int16), want[0].view(torch.int16))
    accept = torch.tensor([1, 0, 3, 0, 0, 2], device="cuda")
    vslots, vqs = slots[[0, 2, 4]], torch.tensor([0, 4, 8, 12], dtype=torch.int32, device="cuda")
    for verify in (True, False):
        s, q = (vslots, vqs) if verify else (slots[[0, 2, 3, 4]], qs[[0, 1, 3, 4, 5]])
        c, ca, c_want, ca_want = carry0.clone(), carry_at0.clone(), carry0.clone(), carry_at0.clone()
        last = q[:-1] + accept[s] if verify else q[1:] - 1
        c_want[s], ca_want[s] = hn[last], positions[last]
        kernel.commit(hn, c, ca, positions, q, s, accept if verify else None)
        assert torch.equal(c, c_want) and torch.equal(ca, ca_want)
    v = 248_320 + 7
    for ldtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(4, v, device="cuda", generator=g).to(ldtype)
        logits[1, [10, 9000, v - 1]] = 100.0                      # a tie across blocks: the first
        logits[2] = float("-inf")
        logits[3, [5, v - 3]] = float("nan")                      # NaN above any number: the first NaN
        logits[3, 7] = float("inf")
        rows = torch.tensor([6, 0, 3, 2], device="cuda")
        ids = torch.randperm(4 * v, device="cuda", generator=g)[:v].sort().values      # a draft vocabulary's ids
        for mapped in (None, ids):
            drafts = torch.zeros(8, 3, dtype=torch.int64, device="cuda")
            want = logits.argmax(-1) if mapped is None else mapped[logits.argmax(-1)]
            want_d = drafts.clone()
            want_d[rows, 1] = want
            got = kernel.argmax(logits, drafts, rows, 1, mapped)
            assert torch.equal(got, want) and torch.equal(drafts, want_d)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_subset_head_is_the_full_heads_rows():
    """Bar 6 (GPU): the drafter's N-row head (`subset_head`: the checkpoint's Q6_K rows gathered, adopted, bound
    through `select_kernel`) at the real head's shapes (K 2,048, V 248,320, N 100,000) gives the full head's logits at
    its rows bitwise, at every row count up to the MMVQ path's 8, by the same kernel implementation and row
    crossover."""
    import types

    from holon.api import Layout, QTensor, Ref, Scheme, WeightMap, WeightRule
    from holon.core.build import BuildContext
    from holon.core.plugins import PluginSet, discover

    k, v, n = 2048, 248_320, 100_000
    g = torch.Generator(device="cuda").manual_seed(1)
    blocks = torch.randint(0, 256, (v, k // 256, 210), dtype=torch.uint8, device="cuda", generator=g)
    scale = (torch.rand(v, k // 256, device="cuda", generator=g) * 1e-2 + 1e-3).half()
    blocks[..., 208:] = scale.view(torch.uint8).view(v, k // 256, 2)                  # each block's fp16 d, finite
    weight = QTensor(Layout(Scheme("ggml.q6_k"), "gguf.native"), (v, k), {"blocks": blocks.reshape(v, -1).cpu()})
    ctx = BuildContext(PluginSet(discover()), torch.device("cuda"), torch.bfloat16, {})
    ref = Ref("std.ops.lm_head@1", tied=False)
    with torch.device("meta"):
        full = ctx.unit(ref, vocab=v, hidden=k, embed=None)
    assert full.adopt_weights(ctx, "weight", QTensor(weight.layout, (v, k), dict(weight.parts)))
    full.bind_kernels(ctx)
    ids = torch.randperm(v, device="cuda", generator=g)[:n].sort().values
    spec = types.SimpleNamespace(lm_head=ref, vocab=v, hidden=k,
                                 weights=WeightMap("gguf", (WeightRule("output.weight", "lm_head.weight"),)))
    sub = mtp.subset_head(ctx, types.SimpleNamespace(spec=spec, tensors=lambda: [("output.weight", weight)]),
                          ids.tolist())
    sites = {facts["out"]: (b["provider"], b["config"]) for b in ctx.kernels.values() if (facts := b["facts"])}
    assert sites[n] == sites[v] and sites[v][0] == "kernels.ggml_cuda"
    assert sub._q._kernel.mmvq_rows == full._q._kernel.mmvq_rows            # one path per row count (no crossover)
    for rows in range(1, 9):
        x = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
        want = full(x)[:, ids]
        got = sub(x)
        assert got.dtype == torch.float32 and torch.equal(got.view(torch.int32), want.view(torch.int32)), rows
