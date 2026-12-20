"""L0 for kernels.triton_fp8 (docs/dev/m06-lowp.md D12, §4.6, §4.8): FP8 block-scaled `qlinear` against its modes'
emulations, on random e4m3 bytes (every finite code, subnormals and ±448 included) with distinct random block scales.

- The bit decode: all 254 finite e4m3 codes read back through the decode kernel (one row and two) equal torch's
  `float8_e4m3fn` values (any class).
- `act_quant` (sm ≥ 89): bitwise the W8A8 floor's emulation (`holon_judge.modes.fp8_act`: torch's e4m3 of
  `x / a_s`, IEEE division, ±448) and its scales; rows of zeros, outliers, values that round to e4m3 subnormals and
  every midpoint between e4m3 values (ties to even) included.
- `qlinear` through the plugin's instance, rows T ∈ {0, 1, 7, 8, 9, 16, 17, 64, 512, 513, 2049} (the 16 / 17 mode
  switch) on a small shape and the 8B's projections (their pinned configurations): `l0.check` against W8A16 (the
  bf16 activations, T ≤ 16) or W8A8 (activations as `fp8_act`, T > 16) in f64, and the call counted on that path
  and mode. Below sm_89 only the decode path runs (FP8 there is v1).
- CUDA graphs replay bitwise like eager calls on both paths, and calls are run-to-run identical.
- `linear_rows@1` (bf16, 2 to 16 rows; a GDN a/b projection's shape and the narrowest served): `l0.check` against
  its f64 product, run-to-run identical, and a graph replay bitwise like the eager call.
- `sigmoid_gate@1` (Qwen4-35B-A3B's shared gate, hidden 2048; and a hidden past one step, masked): bitwise the
  oracle's composition (std.ffn) where the dot is exact in any order, else within the L0 budget of the f64 gate; a
  row's bits do not depend on the call's other rows; graphs. `std.ffn.gated_swiglu@1` binds it under
  `ffn.shared_gate=fused` only (a lock site of its own), and then is its composition at the kernel's gate.
"""
import pytest
import torch
from holon.api import Layout, QTensor, Ref, Scheme
from holon.core.build import BuildContext
from holon.core.plugins import PluginSet, discover
from holon_judge import l0, modes
from holon_plugins.kernels.triton_fp8 import gate, kernel
from holon_plugins.kernels.triton_fp8.plugin import LinearRows, QLinear, SigmoidGate
from holon_std.ffn import reference as ffn
from holon_std.weights.hf import reference as hf

pytestmark = [pytest.mark.l0, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

ROWS = (0, 1, 7, 8, 9, 16, 17, 64, 512, 513, 2049)
SHAPES = ((384, 256),) + ((6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288))   # Qwen3-8B's, merged
FP8_DOT = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
FINITE = torch.tensor([c for c in range(256) if c & 0x7F != 0x7F], dtype=torch.uint8, device="cpu")


@pytest.fixture(scope="module")
def ctx() -> BuildContext:
    return BuildContext(PluginSet(discover()), torch.device("cuda"))


def weight(out: int, k: int, seed: int) -> dict[str, torch.Tensor]:
    """Random finite e4m3 bytes and distinct block scales spread over 2^-12 … 2^-4."""
    g = torch.Generator().manual_seed(seed)
    w = FINITE[torch.randint(0, len(FINITE), (out, k), generator=g)]
    s = torch.rand(out // 128, k // 128, generator=g) * torch.exp2(torch.randint(-12, -4, (out // 128, k // 128),
                                                                                    generator=g).float())
    return {"weight": w.cuda(), "scale": s.cuda()}


def activations(t: int, k: int, seed: int) -> torch.Tensor:
    """bf16 rows: normal ones and, from 8 rows, an all-zero row, a row of tiny values, one with a large outlier."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(t, k, generator=g)
    if t >= 8:
        x[-1] = 0.0
        x[-2] *= 1e-6
        x[-3, k // 3] = 3000.0
    return x.bfloat16().cuda()


def emulated(x: torch.Tensor, parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """f64 `x @ W.T` in the mode of the path T rows take: W8A16 up to 16 rows, else W8A8."""
    w = hf.dequantize("fp8_e4m3", parts).double()
    if len(x) <= kernel.DECODE_ROWS:
        return x.double() @ w.T
    q, a_s = modes.fp8_act(x)
    return (q.double().unflatten(-1, (-1, kernel.BLOCK)) * a_s.double()[..., None]).flatten(-2) @ w.T


@pytest.mark.parametrize("rows", [1, 2])
def test_e4m3_decode_is_exact(rows):
    """Weight row r holds code r everywhere (scale 1), so a one-hot activation reads every code's value back."""
    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    parts = {"weight": codes[:, None].expand(256, 128).contiguous(), "scale": torch.ones(2, 1, device="cuda")}
    x = torch.eye(rows, 128, dtype=torch.bfloat16, device="cuda")
    y = kernel.decode(x, parts["weight"], parts["scale"], torch.float32, kernel.Decode())
    finite = FINITE.cuda().long()
    assert torch.equal(y[:, finite], codes.view(torch.float8_e4m3fn).float()[finite].expand(rows, -1))


@pytest.mark.skipif(not FP8_DOT, reason="e4m3 conversion needs sm >= 89")
def test_act_quant_is_torchs():
    x = activations(67, 1024, 0)
    x[5] = torch.linspace(-1e-3, 1e-3, 1024).bfloat16()          # 448 · tiny / amax: e4m3 subnormals
    values = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    ties = torch.cat([(values[:-1] + values[1:]) / 2, values]).bfloat16()       # with amax 448, a_s = 1: x itself
    x[6, :len(ties)], x[6, len(ties):] = ties.cuda(), 448.0
    x[7] = -x[6]
    q, a_s = kernel.act_quant(x)
    q_ref, a_s_ref = modes.fp8_act(x)
    assert torch.equal(a_s, a_s_ref)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.parametrize("out,k", SHAPES)
def test_qlinear(ctx, out, k):
    parts = weight(out, k, out + k)
    lin = QLinear(ctx, layout="fp8_e4m3/hf", **{"in": k, "out": out}, act_dtype="bfloat16", out_dtype="bfloat16",
                  act_quant="a8")
    assert lin.prepare(q := QTensor(Layout(Scheme("fp8_e4m3"), "hf"), (out, k), parts)) is q
    with pytest.raises(ValueError, match="128 × 128"):
        lin.prepare(QTensor(q.layout, (out, k), parts | {"scale": parts["scale"].repeat_interleave(2, 1)}))
    for t in ROWS if (out, k) == SHAPES[0] else (1, 16, 17, 513):
        if t > kernel.DECODE_ROWS and not FP8_DOT:
            continue
        x = activations(t, k, t)
        before = lin.calls.copy()
        y = lin(x, parts)
        assert y.shape == (t, out) and y.dtype == torch.bfloat16
        if not t:
            continue
        path = "decode/bf16" if t <= kernel.DECODE_ROWS else "prefill/fp8"
        assert lin.calls - before == {path: 1}
        report = l0.check(y, emulated(x, parts), torch.bfloat16, k)
        assert report.passed, (t, report)


def test_graphs_and_run_to_run(ctx):
    out, k = 384, 1024
    parts = weight(out, k, 1)
    lin = QLinear(ctx, layout="fp8_e4m3/hf", **{"in": k, "out": out}, act_dtype="bfloat16", out_dtype="float32",
                  act_quant="a8")
    for t in (1, 9, 64) if FP8_DOT else (1, 9):
        x = activations(t, k, 7)
        eager = lin(x, parts)
        assert torch.equal(lin(x, parts), eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = lin(x, parts)
        x.copy_(activations(t, k, 8))
        g.replay()
        assert torch.equal(captured, lin(x, parts))


@pytest.mark.parametrize("out", [96, 16, 17, 255])               # (odd widths: the column mask)
def test_linear_rows(out):
    """Within the L0 budget and within one bf16 ulp of the float64 product, rounded; a row's bits do not depend on
    the call's other rows; a weight read with its row stride (rows of a wider merged weight) as a dense one; graphs."""
    k, rows = 2560, LinearRows(None, **{"in": 2560, "out": out, "dtype": "bfloat16"})
    w = (torch.randn(out, k, generator=torch.Generator().manual_seed(out)) / k ** 0.5).bfloat16().cuda()
    wide = torch.cat([w, torch.full((out, 7), float("nan"), dtype=w.dtype, device="cuda")], 1)[:, :k]  # strided rows
    for t in (2, 4, 9, 16):
        x = torch.randn(t, k, generator=torch.Generator().manual_seed(t)).bfloat16().cuda()
        y = rows(x, w)
        assert y.dtype == torch.bfloat16 and torch.equal(y, rows(x, w)) and torch.equal(y, rows(x, wide))
        exact = x.double() @ w.double().T
        report = l0.check(y, exact, torch.bfloat16, k)
        assert report.passed, f"linear_rows {t}x{k} @ {out}: {report}"
        ulp = torch.ldexp(torch.ones_like(exact), torch.frexp(exact.bfloat16().double())[1] - 8)   # bf16's spacing
        assert ((y.double() - exact).abs() <= ulp).all(), f"linear_rows {t}x{k} @ {out}: past one ulp"
        assert torch.equal(rows(x[1:2].expand(2, k).contiguous(), w)[0], y[1]), "a row's bits depend on the call"
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = rows(x, w)
    g.replay()
    assert torch.equal(captured, rows(x, w))
    with pytest.raises(ValueError, match="dense rows"):
        rows(x, w.t().contiguous().t())


@pytest.mark.parametrize("h", [2048, 2560 + 2048])
def test_sigmoid_gate(h):
    fused = SigmoidGate(None, hidden=h, dtype="bfloat16")
    g = torch.Generator().manual_seed(h)
    for t in (1, 4, 1024):
        y, x = (torch.randn(t, h, generator=g).bfloat16().cuda() for _ in range(2))
        # small integers: every partial sum exact in f32, so the dot's order cannot matter (the roundings are tested)
        xi, wi = torch.randint(-8, 9, (t, h), generator=g), torch.randint(-8, 9, (h,), generator=g)
        xi, wi = xi.bfloat16().cuda(), (wi / 2 ** 12).bfloat16().cuda()
        assert torch.equal(fused(y.clone(), xi, wi), ffn.sigmoid_gate(y, xi, wi))
        w = (torch.randn(h, generator=g) / h ** 0.5).bfloat16().cuda()
        out = fused(y.clone(), x, w)
        exact = y.double() * torch.sigmoid(x.double() @ w.double())[:, None]
        assert l0.check(out, exact, torch.bfloat16, h).passed
        assert torch.equal(fused(y[-1:].clone(), x[-1:], w)[0], out[-1]), "a row's bits depend on the call"
    graph, buf = torch.cuda.CUDAGraph(), y.clone()
    with torch.cuda.graph(graph):
        fused(buf, x, w)
    buf.copy_(y)
    graph.replay()
    assert torch.equal(buf, out)


@torch.no_grad()
@pytest.mark.parametrize("option", ["linear", "fused"])
def test_gated_swiglu_binds_the_gate_under_its_option(option):
    ctx = BuildContext(PluginSet(discover()), torch.device("cuda"), torch.bfloat16,
                       {"plugins": {"ffn.shared_gate": option}})
    unit = ctx.unit(Ref("std.ffn.gated_swiglu@1", inter=512), hidden=2048, layer=0)
    g = torch.Generator().manual_seed(0)
    for p in unit.parameters():
        p.data = (torch.randn(p.shape, generator=g) * p.shape[-1] ** -0.5).to("cuda", torch.bfloat16)
    unit.finalize_weights(ctx)
    for m in unit.modules():
        if hasattr(m, "bind_kernels"):
            m.bind_kernels(ctx)
    assert ("std.ffn.gated_swiglu[hidden=2048]/sigmoid_gate@1" in ctx.kernels) is (option == "fused")
    x = torch.randn(4, 2048, generator=g).bfloat16().cuda()
    y, w = unit.down_proj(unit._act(unit._gate_up(x))), unit.gate.weight
    want = gate.sigmoid_gate(y, x, w[0]) if option == "fused" else y * torch.sigmoid(torch.nn.functional.linear(x, w))
    assert torch.equal(unit(x), want)
