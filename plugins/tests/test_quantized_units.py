"""Quantized weights in std units (docs/dev/m06-lowp.md D3–D6), on the CPU with a toy layout (fixtures/toy_quant): a
unit hands its kernel every part by role (`qlinear@2`, `linear_experts@2`), binds after merges with the `act_quant`
fact, keeps only what the kernel's `prepare` returns, merges parts by shape, and stacks experts slice by slice; a
merged gate/up binds the fused activation, and one input prepares once for several linears (docs/dev/m07-perf.md D6).
A linear gathers its rows where each part is per row (ggml blocks too), and gqa uses it to restore llama.cpp's
interleaved q/k rows, beside its separate gate projection (docs/dev/v1-muse-glimmer.md D3, D4); on CUDA, gathered and
merged parts reach the device once (nothing placed is freed)."""
import dataclasses
import pathlib
import types

import pytest
import torch
from holon.api import Layout, Manifest, QTensor, Ref, Scheme, WeightMap, WeightRule
from holon.core.build import BuildContext, load_weights
from holon.core.plugins import Installed, PluginError, PluginSet, discover
from holon_std.moe import reference as moe

from .fixtures.toy_quant.plugin import CALLS, PREPARED, ROWS, G, Handle

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "toy_quant"
E, H, INTER = 4, 8, 4


def _ctx(**plugin_options) -> BuildContext:
    found = discover()
    manifest = Manifest.load(FIXTURE / "plugin.toml")
    found[manifest.name] = Installed(manifest, "tests.fixtures.toy_quant", FIXTURE)
    return BuildContext(PluginSet(found), torch.device("cpu"), torch.float32, options={"plugins": plugin_options})


def _toy(out: int, inp: int, seed: int, scale2: float = 0.5, rows_per_scale: int = G, shape2=()) -> QTensor:
    g = torch.Generator().manual_seed(seed)
    return QTensor(ROWS, (out, inp), {"q": torch.randint(-128, 128, (out, inp), dtype=torch.int8, generator=g),
                                      "scale": torch.rand(out // rows_per_scale, generator=g),
                                      "scale2": torch.full(shape2, scale2)})


def _x(rows: int, seed: int) -> torch.Tensor:
    return torch.randn(rows, H, generator=torch.Generator().manual_seed(seed))


def _weight(q: QTensor) -> torch.Tensor:
    p = q.parts
    return p["q"].float() * p["scale"].repeat_interleave(len(p["q"]) // len(p["scale"]))[:, None] * p["scale2"]


def _unit(ctx, ref: str, q: QTensor, **site):
    with torch.device("meta"):
        unit = ctx.unit(Ref(ref, **site))
    assert unit.adopt_weights(ctx, "weight", q)
    return unit


def _linear(ctx, q: QTensor):
    return _unit(ctx, "std.ops.linear@1", q, out_features=q.logical_shape[0], in_features=q.logical_shape[1])


def test_a_linear_reads_the_parts_its_kernel_prepared():
    ctx, q = _ctx(), _toy(4, H, seed=0)
    unit = _linear(ctx, q)
    assert unit.parts.keys() == {"q", "scale", "scale2"} and unit.parts["q"] is unit.weight
    PREPARED.clear()
    unit.bind_kernels(ctx)
    assert len(PREPARED) == 1 and PREPARED[0][0].layout == ROWS
    assert unit.parts.keys() == {"q", "scale"} and unit.parts["q"] is unit.weight      # the prepared primary part
    assert unit.weight.data_ptr() != q.parts["q"].data_ptr()                             # the source is let go
    x = _x(3, seed=0)
    torch.testing.assert_close(unit(x), x @ _weight(q).T)
    (key, site), = ((k, s) for k, s in ctx.kernels.items() if k.endswith("/qlinear@2"))
    assert site["provider"] == "tests.toy_quant" and site["facts"]["act_quant"] == "a8", key


def test_quant_act_sets_the_fact_and_a16_is_refused():
    ctx = _ctx(**{"quant.act": "a4"})
    _linear(ctx, _toy(4, H, seed=0)).bind_kernels(ctx)
    assert [s["facts"]["act_quant"] for s in ctx.kernels.values()] == ["a4"]
    with pytest.raises(ValueError, match=r"quant.act 'a16': one of \['a4', 'a8'\]"):
        _linear(_ctx(**{"quant.act": "a16"}), _toy(4, H, seed=0))


@pytest.mark.parametrize("act", ["a8", "a4"])
def test_mixed_steps_refuse_kernels_with_two_activation_modes(act):
    """docs/dev/m07-perf.md §3.1: with `chunk_with_decode` > 0 a quantized linear and an expert stack refuse, at bind, a
    kernel whose paths compute in different activation modes (the toy's a4 spec: chunks at 4 bits) — generically,
    from its spec's `config["act"]`; one mode on both paths (a8) binds, and every kernel binds without mixed steps
    (the option at 0: the engine passes 0 with a drafter, whose steps alternate). The units read that option alone,
    not `max_draft_tokens` (§17)."""
    for chunk, drafts in ((0, 3), (256, 3), (256, 0)):
        ctx = _ctx(**{"quant.act": act})
        ctx.options |= {"chunk_with_decode": chunk, "max_draft_tokens": drafts}
        stacks = _stacks(ctx, lambda seed: _toy(128, 128, seed))
        for unit in (_linear(ctx, _toy(4, H, seed=0)), type(stacks.gate).merge(stacks.gate, stacks.up)):
            if chunk and act == "a4":
                with pytest.raises(ValueError, match=r"needs one activation mode on every path; tests.toy_quant"):
                    unit.bind_kernels(ctx)
            else:
                unit.bind_kernels(ctx)


def test_a_tied_head_prepares_its_own_copy_of_the_embedding_parts():
    ctx, q = _ctx(), _toy(16, H, seed=1)
    embed = _unit(ctx, "std.ops.embedding@1", q, vocab=16, hidden=H)
    with torch.device("meta"):
        head = ctx.unit(Ref("std.ops.lm_head@1", tied=True), vocab=16, hidden=H, embed=embed)
    source = {r: t.clone() for r, t in embed.parts.items()}
    head.finalize_weights(ctx)
    embed.bind_kernels(ctx)
    head.bind_kernels(ctx)
    assert embed.parts.keys() == source.keys() and all(torch.equal(embed.parts[r], t) for r, t in source.items())
    assert head.parts.keys() == {"q", "scale"} and head.weight is None
    h = _x(2, seed=1)
    torch.testing.assert_close(head(h), h @ _weight(q).T)


@pytest.mark.parametrize("second, shape2, merges", [
    (dict(scale2=0.5), (), True),                   # rows concatenate (scale: one per G rows), scale2 equal
    (dict(scale2=0.25), (), False),                 # scale2 differs: the units stay apart
    (dict(rows_per_scale=1), (), False),            # its scale rows are not out / G: neither rows nor equal
    # equal outs, where a [1] scale2 would also read as one row per unit: it is per tensor, kept once
    (dict(scale2=0.5, out=4), (1,), True),
    (dict(scale2=0.25, out=4), (1,), False)])
def test_linears_merge_parts_by_shape(second, shape2, merges):
    ctx = _ctx()
    second = dict(second)
    out = second.pop("out", 2)
    qs = [_toy(4, H, seed=2, shape2=shape2), _toy(out, H, seed=3, shape2=shape2, **second),
          _toy(out, H, seed=4, shape2=shape2)]
    units = [_linear(ctx, q) for q in qs]
    merged = type(units[0]).merge(*units)
    if not merges:
        assert merged is None and all(u.weight is not None for u in units)
        return
    rows = 4 + 2 * out
    assert {r: tuple(t.shape) for r, t in merged.parts.items()} == {"q": (rows, H), "scale": (rows // G,),
                                                                    "scale2": shape2}
    assert all(u.weight is None and u.parts is None for u in units)
    merged.bind_kernels(ctx)
    x = _x(3, seed=2)
    torch.testing.assert_close(merged(x), torch.cat([x @ _weight(q).T for q in qs], dim=-1))


def _swiglu(ctx, up_scale2: float):
    """A toy SwiGLU, its weights adopted and bound (gate and up merge when their scale2 agree), and its dense
    weights."""
    with torch.device("meta"):
        ffn = ctx.unit(Ref("std.ffn.swiglu@1", inter=INTER), hidden=H)
    qs = {"gate": _toy(INTER, H, seed=6), "up": _toy(INTER, H, seed=7, scale2=up_scale2),
          "down": _toy(H, INTER, seed=8)}
    for n, q in qs.items():
        assert getattr(ffn, f"{n}_proj").adopt_weights(ctx, "weight", q)
    ffn.finalize_weights(ctx)
    for m in ffn.modules():
        if hasattr(m, "bind_kernels"):
            m.bind_kernels(ctx)
    return ffn, {n: _weight(q) for n, q in qs.items()}


def test_a_merged_gate_up_fuses_its_activation_and_linears_share_a_prepared_input():
    """D6: SwiGLU's merged gate/up binds `qlinear_glu@1` (a lock site) because its `qlinear@2` spec lists it in
    `config["fused"]`; at one row the output is the fused kernel's, at two the composition (the toy fuses one row, as
    ggml).
    Unmerged (another scale2 apiece), gate and up share one `prepare_input`, which a dense linear takes too."""
    for scale2, merged in ((0.5, True), (0.25, False)):
        ctx = _ctx()
        ffn, weights = _swiglu(ctx, scale2)
        assert (ffn._gate_up is not None) == merged
        assert any(k.endswith("/qlinear_glu@1") for k in ctx.kernels) == merged
        for rows in (1, 2):
            CALLS.clear()
            x = _x(rows, seed=rows)
            g, u = x @ weights["gate"].T, x @ weights["up"].T
            want = (torch.nn.functional.silu(g) * u) @ weights["down"].T
            torch.testing.assert_close(ffn(x), want, rtol=1e-5, atol=1e-3)
            fused = ["qlinear_glu", "qlinear"] if merged and rows == 1 else []
            shared = [] if merged else ["prepare_input", "qlinear(handle)", "qlinear(handle)", "qlinear"]
            assert CALLS == (fused or (["qlinear", "qlinear"] if merged else shared)), (merged, rows, CALLS)
    dense = torch.nn.Linear(H, 2, bias=False)
    with torch.device("meta"):
        linear = ctx.unit(Ref("std.ops.linear@1", in_features=H, out_features=2))
    torch.utils.swap_tensors(linear.weight, torch.nn.Parameter(dense.weight.detach().clone(), requires_grad=False))
    x = _x(3, seed=9)
    assert linear.prepare_input(x) is x and torch.equal(linear(Handle(x)), dense(x))   # a dense linear: x itself


@pytest.mark.parametrize("ours", [False, True], ids=["another-only", "another-chosen"])
def test_a_glu_kernel_of_another_provider_binds_no_site(monkeypatch, ours):
    """A merged gate/up's `qlinear_glu@1` must be its `qlinear@2` kernel's provider's, which reads the parts that
    provider prepared (`BuildCtx.candidates`, docs/dev/m07-perf.md §17): when only another provider serves it, no site
    is
    recorded and SwiGLU composes; when the deployment would choose another provider's over it, the build refuses."""
    ctx = _ctx()
    kernels, get = ctx.plugins.regs.kernels, ctx.plugins.regs.kernels.get

    def candidates(op: str) -> list:
        if op != "qlinear_glu":
            return get(op)
        other = [dataclasses.replace(s, provider="tests.other", priority=20) for s in get(op)]
        return other + (get(op) if ours else [])
    monkeypatch.setattr(kernels, "get", candidates)
    if ours:
        with pytest.raises(ValueError, match="would run tests.other's kernel on tests.toy_quant's prepared parts"):
            _swiglu(ctx, 0.5)
        return
    ffn, weights = _swiglu(ctx, 0.5)
    assert ffn._gate_up is not None and not any(k.endswith("/qlinear_glu@1") for k in ctx.kernels)
    CALLS.clear()
    x = _x(1, seed=1)
    want = (torch.nn.functional.silu(x @ weights["gate"].T) * (x @ weights["up"].T)) @ weights["down"].T
    torch.testing.assert_close(ffn(x), want, rtol=1e-5, atol=1e-3)
    assert CALLS == ["qlinear", "qlinear"]


@pytest.mark.parametrize("ref, site", [("std.ops.linear@1", dict(out_features=4, in_features=H)),
                                       ("std.ops.embedding@1", dict(vocab=4, hidden=H)),
                                       ("std.ops.lm_head@1", dict(vocab=4, hidden=H))])
def test_a_unit_without_stacks_refuses_a_slice(ref, site):
    ctx = _ctx()
    model = torch.nn.Module()
    with torch.device("meta"):
        model.unit = ctx.unit(Ref(ref, **({"tied": False} if "lm_head" in ref else {})), **site)
    model.spec = types.SimpleNamespace(weights=WeightMap("hf_safetensors", rules=(
        WeightRule("u.{e}", "unit.weight", stack="e"),)))
    with pytest.raises(PluginError, match="cannot read layout"):
        load_weights(model, ctx, [("u.0", _toy(4, H, seed=0))])


@pytest.mark.parametrize("shape2", [(), (1,)])
def test_a_quantized_moe_stacks_its_experts_slice_by_slice(shape2):
    ctx = _ctx()
    with torch.device("meta"):
        unit = ctx.unit(Ref("std.moe@1", experts=E, top_k=2, inter=INTER, renormalize=True), hidden=H, layer=0)
    router = torch.nn.Parameter(torch.randn(E, H, generator=torch.Generator().manual_seed(5)), requires_grad=False)
    torch.utils.swap_tensors(unit.router, router)
    shapes = {"gate": (INTER, H), "up": (INTER, H), "down": (H, INTER)}
    slices = {(p, e): _toy(*shapes[p], seed=10 * e + i, scale2=0.25 * (1 + e + i), shape2=shape2) for e in range(E)
              for i, p in enumerate(shapes)}
    for e in (3, 1, 0, 2):
        for p in shapes:
            assert getattr(unit, p).adopt_weights(ctx, "weight", slices[p, e], index=e)
    other = QTensor(Layout(Scheme("toy.int8"), "cols"), shapes["gate"], slices["gate", 0].parts)
    assert not unit.gate.adopt_weights(ctx, "weight", other, index=0)                  # another layout
    assert not unit.gate.adopt_weights(ctx, "weight", _toy(*shapes["gate"], seed=0, rows_per_scale=1), index=0)  # shape
    assert {r: tuple(t.shape) for r, t in unit.gate.parts.items()} == {"q": (E, INTER, H), "scale": (E, 2),
                                                                       "scale2": (E, *shape2)}
    unit.finalize_weights(ctx)
    scale2 = [torch.stack([slices[p, e].parts["scale2"].reshape(()) for e in range(E)]) for p in ("gate", "up")]
    assert torch.equal(unit._gate_up.parts["scale2"], torch.stack(scale2))           # [2, E]: gate's row, up's
    PREPARED.clear()
    for m in unit.modules():
        if hasattr(m, "bind_kernels"):
            m.bind_kernels(ctx)
    assert [tuple(source["scale2"].shape) for _, source in PREPARED] == [(E, *shape2), (2, E)]     # down, gate/up
    assert unit._gate_up.parts.keys() == {"q", "scale"} and unit.down.parts.keys() == {"q", "scale"}
    facts = [s["facts"] for k, s in ctx.kernels.items() if k.endswith("/linear_experts@2")]
    assert [f["act_quant"] for f in facts] == ["a8", "a8"] and {f["glu"] for f in facts} == {"swiglu", "none"}
    stack = {p: torch.stack([_weight(slices[p, e]) for e in range(E)]) for p in shapes}
    x = _x(5, seed=3)
    weights, ids = moe.moe_topk(x @ unit.router.T, 2, True)
    h = moe.linear_experts(x[:, None], torch.cat([stack["gate"], stack["up"]], dim=1), ids, "swiglu")
    want = moe.moe_combine(moe.linear_experts(h, stack["down"], ids), weights, x.dtype)
    torch.testing.assert_close(unit(x), want, rtol=1e-5, atol=1e-2)       # |y| up to ~1e5 (SwiGLU of int8 rows)


@pytest.mark.parametrize("weight", ["Q8_0", "Q4_K", "dense", "toy", "block-scaled"])
def test_a_linear_permutes_its_rows(weight):
    """`Linear.permute_rows` (docs/dev/v1-muse-glimmer.md D4): ggml rows gathered as blocks give gguf-py's
    dequantization of the gathered weight bitwise (Q8_0 quantized by gguf-py; Q4_K, which gguf-py cannot quantize, as
    valid random blocks); a dense weight is gathered; a per-tensor `scale2` is kept, and a scale per G rows or per
    128 × 128 block refuses, leaving the unit as it was."""
    from holon_std.vendor.gguf import constants, quants

    from .test_hyper_units import _blocks

    ctx, index = _ctx(), torch.tensor([2, 0, 3, 1])
    if weight in ("Q8_0", "Q4_K"):
        cols = 512 if weight == "Q4_K" else 256                 # Q4_K: two super-blocks a row, as Q8_0 has 8 blocks
        blocks = torch.from_numpy(_blocks(weight, 4, cols, seed=3))
        unit = _linear(ctx, QTensor(Layout(Scheme(f"ggml.{weight.lower()}"), "gguf.native"), (4, cols),
                                    {"blocks": blocks}))
        assert unit.permute_rows(index) and unit.parts["blocks"] is unit.weight
        qt = constants.GGMLQuantizationType[weight]
        assert torch.equal(torch.from_numpy(quants.dequantize(unit.weight.numpy(), qt)),
                           torch.from_numpy(quants.dequantize(blocks.numpy(), qt))[index])
    elif weight == "dense":
        with torch.device("meta"):
            unit = ctx.unit(Ref("std.ops.linear@1", in_features=H, out_features=4))
        dense = _x(4, seed=4)
        torch.utils.swap_tensors(unit.weight, torch.nn.Parameter(dense.clone(), requires_grad=False))
        assert unit.permute_rows(index) and torch.equal(unit.weight, dense[index])
    else:
        q = _toy(4, H, seed=5) if weight == "toy" else _block_scaled(128, 128, seed=5)
        unit, source = _linear(ctx, q), {r: t.clone() for r, t in q.parts.items()}
        assert not unit.permute_rows(index if weight == "toy" else torch.arange(128).flip(0))
        assert all(torch.equal(unit.parts[r], t) for r, t in source.items())
        if weight == "toy":
            unit.parts["scale"] = source["scale"].repeat_interleave(G)          # a scale per row: gathered
            assert unit.permute_rows(index) and torch.equal(unit.weight, source["q"][index])
            assert torch.equal(unit.parts["scale"], source["scale"].repeat_interleave(G)[index])
            assert torch.equal(unit.parts["scale2"], source["scale2"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("k_type", ["Q4_K", "Q8_0"], ids=["merged", "merge-refused"])
def test_gathered_and_merged_parts_reach_the_device_once(k_type):
    """A load's q/k row gathers (D4) and q/k/v/gate merge (m06-lowp D5) run before the parts reach the device: adopted
    parts stay where the source gave them, a merge writes them into its own device tensor, and nothing placed is
    freed — a freed part is a hole the allocator keeps reserved past `empty_cache` (1.4 GiB of a 30B's q/k/v/gate).
    Gathers no merge takes (k of another type) are placed at the end of their layer's `finalize_weights`, so the
    pinned host memory the gathers use is one layer's, not every layer's until bind. Three model-only gqa layers,
    built on the CPU (which has their attention kernel), with a CUDA build's linears."""
    from .test_hyper_units import _blocks

    cuda, cpu = BuildContext(PluginSet(discover()), torch.device("cuda"), torch.bfloat16), _ctx()
    heads, kv_heads, d, hidden = 8, 2, 128, 2048
    rows = {"q": heads * d, "k": kv_heads * d, "v": kv_heads * d, "gate": heads * d}
    types = {"q": "Q4_K", "k": k_type, "v": "Q4_K", "gate": "Q4_K"}
    pinned = []
    for layer in range(3):
        unit = cpu.unit(Ref("std.mixers.gqa@1", heads=heads, kv_heads=kv_heads, head_dim=d, output_gate="sigmoid",
                            gate_proj=True, qk_rows="interleaved", rope=None), layer=layer, hidden=hidden)
        hf = {n: torch.from_numpy(_blocks(types[n], r, hidden, seed=10 * layer + i))
              for i, (n, r) in enumerate(rows.items())}
        torch.cuda.synchronize()
        freed, allocated = torch.cuda.memory_stats()["allocated_bytes.all.freed"], torch.cuda.memory_allocated()
        for n, b in hf.items():
            file = _llama_cpp_rows(b, {"q": heads, "k": kv_heads}[n]) if n in ("q", "k") else b
            setattr(unit, f"{n}_proj", _linear(cuda, QTensor(Layout(Scheme(f"ggml.{types[n].lower()}"), "gguf.native"),
                                                             (len(b), hidden), {"blocks": file})))
        unit.finalize_weights(cpu)
        torch.cuda.synchronize()
        pinned.append(torch.cuda.host_memory_stats()["allocated_bytes.current"])
        if k_type == "Q4_K":            # one q/k/v/gate weight on the device
            assert torch.equal(unit._qkv.weight.cpu(), torch.cat(list(hf.values())))
        else:                           # q and k gathered, each on the device; v and gate wait for bind
            assert unit._qkv is None and unit._qk is None and not unit.v_proj.weight.is_cuda
            assert all(torch.equal(getattr(unit, f"{n}_proj").weight.cpu(), hf[n]) for n in ("q", "k"))
        assert torch.cuda.memory_stats()["allocated_bytes.all.freed"] == freed
        assert torch.cuda.memory_allocated() - allocated == sum(
            b.nbytes for n, b in hf.items() if k_type == "Q4_K" or n in ("q", "k"))
    assert pinned[2] == pinned[0]                   # the gathers' pinned buffers reused layer to layer


HEADS, KV_HEADS, D, HIDDEN = 4, 2, 16, 64
PROJ = {"q": HEADS * D, "k": KV_HEADS * D, "v": KV_HEADS * D, "gate": HEADS * D, "o": HIDDEN}


def _llama_cpp_rows(w: torch.Tensor, heads: int) -> torch.Tensor:
    """llama.cpp's converter's per-head rope permutation of q or k rows (convert_hf_to_gguf.py `permute`)."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


@pytest.mark.parametrize("weights, rope", [("dense", True), ("Q8_0", True), ("Q8_0", False), ("toy", False),
                                           ("toy-gate-apart", False)])
@torch.no_grad()
def test_gqa_with_a_gate_projection_and_interleaved_qk_rows(weights, rope):
    """std.mixers.gqa (docs/dev/v1-muse-glimmer.md D3, D4), model-only: `gate_proj=True` (rows of their own, merged
    with q/k/v where the per-tensor parts agree, else q/k/v merged and the gate apart on one prepared input), with
    rotation or NoPE, equals the std oracles composed on HF's rows; with `qk_rows="interleaved"` the file holds q, k and
    the q/k norm weights in llama.cpp's order and the unit restores HF's (dense and Q8_0) — reading them as HF's rows
    rotates wrongly. A layout `permute_rows` refuses (the toy's scale per 2 rows), or a q/k norm with no weight, fails
    the build naming the unit."""
    from holon.core.build import StepContext
    from holon_std.mixers.gqa import reference as gqa
    from holon_std.ops import reference as ops
    from holon_std.vendor.gguf import constants, quants

    g = torch.Generator().manual_seed(7)
    hf = {n: torch.randn(out, HIDDEN if n != "o" else HEADS * D, generator=g) / 8 for n, out in PROJ.items()}
    norms = {n: 1 + torch.randn(D, generator=g) / 4 for n in ("q_norm", "k_norm")}
    file, dense = {}, dict(hf)
    for n, w in hf.items():
        if weights == "Q8_0":
            blocks = torch.from_numpy(quants.quantize(w.numpy(), constants.GGMLQuantizationType.Q8_0))
            dense[n] = torch.from_numpy(quants.dequantize(blocks.numpy(), constants.GGMLQuantizationType.Q8_0))
            file[n] = QTensor(Layout(Scheme("ggml.q8_0"), "gguf.native"), tuple(w.shape), {"blocks": blocks})
        elif weights.startswith("toy"):
            scale2 = 0.25 if n == "gate" and weights == "toy-gate-apart" else 0.5
            file[n] = _toy(*w.shape, seed=len(file), scale2=scale2)
            dense[n] = _weight(file[n])
        else:
            file[n] = w

    interleaved = not weights.startswith("toy")                  # the file's q/k rows: llama.cpp's order

    def built(qk_rows: str, weightless_norm: bool = False):
        ctx = _ctx()
        unit = ctx.unit(Ref("std.mixers.gqa@1", heads=HEADS, kv_heads=KV_HEADS, head_dim=D, output_gate="sigmoid",
                            gate_proj=True, qk_norm=Ref("std.ops.rmsnorm@1", eps=1e-6), qk_rows=qk_rows,
                            rope=Ref("std.ops.rope@1", theta=1e4) if rope else None), layer=0, hidden=HIDDEN)
        for n, t in file.items():
            heads = {"q": HEADS, "k": KV_HEADS}.get(n) if interleaved else None
            linear = getattr(unit, f"{n}_proj")
            if isinstance(t, QTensor):
                parts = {r: _llama_cpp_rows(p, heads) for r, p in t.parts.items()} if heads else t.parts
                assert linear.adopt_weights(ctx, "weight", QTensor(t.layout, t.logical_shape, parts))
            else:
                linear.weight.copy_(_llama_cpp_rows(t, heads) if heads else t)
        for n, w in norms.items():
            getattr(unit, n).weight.copy_(_llama_cpp_rows(w[:, None], 1)[:, 0] if interleaved else w)
        if weightless_norm:
            del unit.k_norm.weight
        unit.finalize_weights(ctx)
        for m in unit.modules():
            if hasattr(m, "bind_kernels"):
                m.bind_kernels(ctx)
        return unit

    lens = [5, 9]
    step = StepContext.whole_sequences([list(range(n)) for n in lens], "cpu")
    x = torch.randn(sum(lens), HIDDEN, generator=g)
    q, k, v = ((x @ dense[n].T).view(len(x), -1, D) for n in "qkv")
    q, k = ops.rmsnorm(q, norms["q_norm"], 1e-6), ops.rmsnorm(k, norms["k_norm"], 1e-6)
    if rope:
        q, k = (ops.rope_neox(t, step.batch.dev.positions, 1e4) for t in (q, k))
    o = gqa.causal_attention(q, k, v, step.batch.dev.query_start) * torch.sigmoid(x @ dense["gate"].T).view(q.shape)
    want = o.reshape(len(x), -1) @ dense["o"].T
    if weights.startswith("toy"):
        with pytest.raises(ValueError, match=r"std.mixers.gqa\[layer=0\]: qk_rows='interleaved' cannot reorder q_proj"):
            built("interleaved")
        CALLS.clear()
        unit = built("hf")
        unit(x, step)
        apart = weights == "toy-gate-apart"
        assert len(unit._split) == (3 if apart else 4) and (unit.gate_proj.weight is None) != apart
        assert CALLS[:3] == (["prepare_input", "qlinear(handle)", "qlinear(handle)"] if apart else ["qlinear"] * 2)
    else:
        unit = built("interleaved")
        assert len(unit._split) == 4 and not unit.gated
        if weights == "dense":
            with pytest.raises(ValueError, match=r"gqa\[layer=0\]: qk_rows='interleaved' cannot reorder k_norm's"):
                built("interleaved", weightless_norm=True)
        if rope:                                                  # NoPE: the same order for q and k is no change
            assert not torch.allclose(built("hf")(x, step), want, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(unit(x, step), want, rtol=1e-4, atol=1e-4)


def _block_scaled(out: int, inp: int, seed: int, **extra: torch.Tensor) -> QTensor:
    """FP8-shaped: int8 rows and a scale per 128 × 128 block, [out/128, in/128] (a 128 × 128 unit's is [1, 1])."""
    g = torch.Generator().manual_seed(seed)
    return QTensor(ROWS, (out, inp), {"q": torch.randint(-128, 128, (out, inp), dtype=torch.int8, generator=g),
                                      "scale": torch.rand(out // 128, inp // 128, generator=g), **extra})


def test_a_block_scale_of_one_block_merges_as_rows():
    """[1, 1] is one row of blocks, not a per-tensor value: two 128-row units merge to a [2, 1] scale (a kept [1, 1]
    would leave the second block row's scale out of range)."""
    ctx = _ctx()
    q = _block_scaled(128, 128, seed=1)
    units = [_linear(ctx, QTensor(ROWS, (128, 128), dict(q.parts))) for _ in range(2)]        # equal scales too
    merged = type(units[0]).merge(*units)
    assert tuple(merged.parts["scale"].shape) == (2, 1) and tuple(merged.parts["q"].shape) == (256, 128)


def _stacks(ctx, slice_of):
    """A std.moe unit (E experts, inter = hidden = 128) whose gate and up stacks adopt `slice_of(seed)` per expert."""
    with torch.device("meta"):
        unit = ctx.unit(Ref("std.moe@1", experts=E, top_k=2, inter=128, renormalize=True), hidden=128, layer=0)
    for e in range(E):
        for i, p in enumerate(("gate", "up")):
            assert getattr(unit, p).adopt_weights(ctx, "weight", slice_of(10 * e + i), index=e)
    return unit


def test_expert_block_scales_of_one_block_merge_per_expert():
    """[E, 1, 1] is one block row per expert: gate/up concatenate it per expert, [E, 2, 1], not [2, E]; a part with
    an empty dimension does not merge."""
    unit = _stacks(_ctx(), lambda seed: _block_scaled(128, 128, seed))
    merged = type(unit.gate).merge(unit.gate, unit.up)
    assert tuple(merged.parts["scale"].shape) == (E, 2, 1) and tuple(merged.parts["q"].shape) == (E, 256, 128)
    unit = _stacks(_ctx(), lambda seed: _block_scaled(128, 128, seed, empty=torch.zeros(0)))
    assert type(unit.gate).merge(unit.gate, unit.up) is None
