"""std.hyper's units on the CPU (docs/dev/v1-flash-next.md D3, §5): `gr_block@1` returns R complete — the attention
half's combine applied by the FFN half's mix, its own combine before it returns (the trunk contract: what taps, the
drafter and the next block see) — equal to the ops' oracles composed by hand around the same mixer and FFN; `expand@1`
repeats the inner embedding into n float32 streams; `gr_mix@1` (the model's norm) is the output mixer. With
`fused_down_inject` (docs/dev/v1-qwen4-35b.md D2, D3, L1) a block's mixers adopt llama.cpp's merged, quantized
`down_inject` — Q8_0 held as stored (its values and scales, the mix bound with `weight_dtype = "q8_0"`), other types
dequantized into the model dtype — refuse a quantized tensor of another shape, and mix with it split at `rank`. And
std.blocks' sandwich block (docs/dev/v1-muse-glimmer.md D5), against the ops' oracles composed alike."""
import numpy as np
import pytest
import torch
from holon.api import Layout, QTensor, Ref, Scheme
from holon.core.build import BuildContext, StepContext
from holon.core.plugins import PluginSet, discover
from holon_std.hyper import reference as hc
from holon_testing.ref_kernels.kernels import q8_0_dense

N, H, RANK, T, EPS = 4, 64, 16, 11, 1e-6


def _ctx() -> BuildContext:
    return BuildContext(PluginSet(discover()), torch.device("cpu"), torch.float32)


def _fill(module: torch.nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for p in module.parameters():
        p.data = torch.randn(p.shape, generator=g, dtype=p.dtype) * (0.1 if p.dim() == 1 else p.shape[-1] ** -0.5)


@torch.no_grad()
def test_gr_block_returns_r_complete():
    ctx = _ctx()
    mixer, ffn = Ref("toy.running_sum@1"), Ref("std.ffn.swiglu@1", inter=32)
    block = ctx.unit(Ref("std.hyper.gr_block@1", n=N, rank=RANK), layer=0, hidden=H, mixer=mixer, ffn=ffn,
                     norm=Ref("std.ops.rmsnorm@1", eps=EPS))
    _fill(block, 0)
    ids = torch.randint(0, 128, (T,), generator=torch.Generator().manual_seed(1))
    step = StepContext.whole_sequences([ids.tolist()], "cpu")
    r = torch.randn(T, N * H, generator=torch.Generator().manual_seed(2))
    want = r.clone()
    out = block(r.clone(), step)
    a, f = block.attn_hc, block.ffn_hc
    x, w = hc.hc_gr_mix(want, a.norm, a.down, a.up, a.inject, None, None, N, EPS, torch.float32)
    y = block.mixer(x, step)
    x, w_ffn = hc.hc_gr_mix(want, f.norm, f.down, f.up, f.inject, y, w, N, EPS, torch.float32)
    hc.hc_gr_combine(want, block.ffn(x), w_ffn)
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_a_sandwich_block_norms_each_half_before_its_residual_add():
    from holon_std.ops import reference as ops

    ctx = _ctx()
    norms, post = Ref("std.ops.rmsnorm@1", eps=1e-5, offset=1.0), Ref("std.ops.rmsnorm@1", eps=1e-8, offset=1.0)
    block = ctx.unit(Ref("std.blocks.sandwich@1", norms=norms, post_norms=post), layer=0, hidden=H,
                     mixer=Ref("toy.running_sum@1"), ffn=Ref("std.ffn.swiglu@1", inter=32),
                     norm=Ref("std.ops.rmsnorm@1", eps=EPS))            # the model's final norm: not the block's
    _fill(block, 12)
    ids = torch.randint(0, 128, (T,), generator=torch.Generator().manual_seed(13))
    step = StepContext.whole_sequences([ids.tolist()], "cpu")
    h = torch.randn(T, H, generator=torch.Generator().manual_seed(14))
    a = ops.rmsnorm(block.mixer(ops.rmsnorm(h, block.input_norm.weight, 1e-5, 1.0), step),
                    block.post_mixer_norm.weight, 1e-8, 1.0)
    y = block.ffn(ops.rmsnorm(h + a, block.pre_ffn_norm.weight, 1e-5, 1.0))
    want = h + a + ops.rmsnorm(y, block.post_ffn_norm.weight, 1e-8, 1.0)
    torch.testing.assert_close(block(h.clone(), step), want, rtol=1e-5, atol=1e-5)


def _blocks(qtype: str, rows: int, cols: int, seed: int) -> np.ndarray:
    """`rows` x `cols` values as ggml `qtype` blocks [rows, bytes]: gguf-py's own quantization where it has one (Q8_0),
    else random block bytes with small positive f16 scales (every other bit pattern dequantizes to finite values)."""
    from holon_std.vendor.gguf import constants, quants

    qt, g = constants.GGMLQuantizationType[qtype], np.random.default_rng(seed)
    if qtype == "Q8_0":
        return quants.quantize(g.standard_normal((rows, cols), dtype=np.float32), qt)
    block, size = constants.GGML_QUANT_SIZES[qt]
    raw = g.integers(0, 256, (rows, cols // block, size), dtype=np.uint8)
    at = size - 2 if qtype == "Q6_K" else 0                       # d (Q6_K: last), else d and dmin first
    width = 2 if qtype == "Q6_K" else 4
    raw[..., at:at + width] = g.uniform(1e-3, 1e-2, (rows, cols // block, width // 2)).astype(np.float16).view(np.uint8)
    return raw.reshape(rows, -1)


@pytest.mark.parametrize("qtype", ["Q8_0", "Q6_K", "Q5_K", "Q4_K"])
@torch.no_grad()
def test_merged_down_inject_adopted_from_ggml_blocks(qtype):
    from holon_std.vendor.gguf import constants, quants

    ctx = BuildContext(PluginSet(discover()), torch.device("cpu"), torch.bfloat16)
    block = ctx.unit(Ref("std.hyper.gr_block@1", n=N, rank=RANK, fused_down_inject=True), layer=0, hidden=H,
                     mixer=Ref("toy.running_sum@1"), ffn=Ref("std.ffn.swiglu@1", inter=32),
                     norm=Ref("std.ops.rmsnorm@1", eps=EPS))
    mix = block.attn_hc
    assert mix.down is None and mix.inject is None and mix.down_inject.shape == (RANK + N, N * H)
    _fill(mix, 9)
    blocks = _blocks(qtype, RANK + N, N * H, seed=10)
    q = lambda shape, b: QTensor(Layout(Scheme(f"ggml.{qtype.lower()}"), "gguf.native"), shape,     # noqa: E731
                                 {"blocks": torch.from_numpy(b)})
    assert mix.adopt_weights(ctx, "down_inject", q((RANK + N, N * H), blocks))
    want = torch.from_numpy(quants.dequantize(blocks, constants.GGMLQuantizationType[qtype]).reshape(RANK + N, N * H))
    if qtype == "Q8_0":                  # as stored: the mix reads int8 values and float16 scales (exactly `want`)
        mix.bind_kernels(ctx)
        assert ctx.kernels["std.hyper.gr_block[layer=0]/hc_gr_mix@1"]["facts"]["weight_dtype"] == "q8_0"
        assert mix.down_inject.dtype == torch.int8 and torch.equal(q8_0_dense(mix._weight("down_inject")), want)
    else:
        want = want.to(torch.bfloat16)
        assert mix.down_inject.dtype == torch.bfloat16 and torch.equal(mix.down_inject, want)
    with pytest.raises(ValueError, match=r"a quantized up of shape \(16, 256\), not the \(256, 16\)"):
        mix.adopt_weights(ctx, "up", q((RANK, N * H), blocks[:RANK]))      # a transposed up: its numel alone agrees
    r = torch.randn(T, N * H, generator=torch.Generator().manual_seed(11))
    x, w = mix.mix(r)
    x_ref, w_ref = hc.hc_gr_mix(r, mix.norm, want[:RANK].clone(), mix.up, want[RANK:].clone(), None, None, N, EPS,
                                torch.bfloat16)
    assert torch.equal(x, x_ref) and torch.equal(w, w_ref)


@torch.no_grad()
def test_expand_and_the_output_mixer():
    ctx = _ctx()
    expand = ctx.unit(Ref("std.hyper.expand@1", inner=Ref("std.ops.embedding@1"), n=N), vocab=128, hidden=H)
    mix = ctx.unit(Ref("std.hyper.gr_mix@1", n=N, rank=RANK), dim=H)
    _fill(expand, 3)
    _fill(mix, 4)
    ids = torch.arange(T)
    r = expand(ids)
    assert r.dtype == torch.float32 and torch.equal(r, expand.inner.weight[ids].repeat(1, N))
    x, w = hc.hc_gr_mix(r, mix.hc.norm, mix.hc.down, mix.hc.up, None, None, None, N, EPS, torch.float32)
    assert w is None and torch.equal(mix(r), x)


@torch.no_grad()
def test_qsa_sparse_path_selecting_every_block_is_the_dense_attention():
    """`std.mixers.qsa@1` in a model-only build: with a budget above every sequence, the sparse path (pages made for
    the call, index, select, attend with the output gate) selects every block, so it equals gqa's dense attention.
    It reads gqa's KV by the name "kv" and builds gqa with no gate projection or q / k row order: another `state`,
    `gate_proj` or `qk_rows` is refused (docs/dev/v1-muse-glimmer.md D2)."""
    ctx = _ctx()
    norm = Ref("std.ops.rmsnorm@1", eps=EPS, offset=1.0)
    qsa = ctx.unit(Ref("std.mixers.qsa@1", heads=4, kv_heads=2, head_dim=64, qk_norm=norm, output_gate="sigmoid",
                       rope=Ref("std.ops.rope@1", theta=1e7, rotary_dim=16), index_heads=2, index_head_dim=32,
                       ratio=4, budget=2048), layer=0, hidden=H)
    _fill(qsa, 5)
    ids = [list(range(1, 41)), list(range(50, 73))]
    step = StepContext.whole_sequences(ids, "cpu")
    x = torch.randn(sum(map(len, ids)), H, generator=torch.Generator().manual_seed(6))
    dense = qsa(x, step)
    qsa.limit = 0                                             # every step sparse
    torch.testing.assert_close(qsa(x, step), dense, rtol=1e-5, atol=1e-5)
    for key, value in (("state", "kv_full"), ("gate_proj", True), ("qk_rows", "interleaved")):
        with pytest.raises(ValueError, match=rf"std.mixers.qsa: its attention's {key} is .*, not {value!r}"):
            type(qsa).state_specs({key: value}, (0,), ctx)


@torch.no_grad()
def test_ffn_sum_of_routed_parts_and_a_gated_shared_expert():
    ctx = _ctx()
    parts = (Ref("std.ffn.swiglu@1", inter=32), Ref("std.ffn.gated_swiglu@1", inter=16))
    ffn = ctx.unit(Ref("std.ffn.sum@1", parts=parts), hidden=H, layer=0)
    _fill(ffn, 7)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(8))
    shared = ffn.parts[1]
    want = ffn.parts[0](x) + shared.down_proj(torch.nn.functional.silu(shared.gate_proj(x)) * shared.up_proj(x)) \
        * torch.sigmoid(shared.gate(x))
    torch.testing.assert_close(ffn(x), want, rtol=1e-5, atol=1e-5)
