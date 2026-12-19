"""std.ops units: small modules that own their weights and call the kernel the core selected for them."""
from __future__ import annotations

import torch
from holon.api import QTensor
from torch import nn

from . import kernels


def _kernel(ctx, op: str, site: str, **facts):
    """This op's kernel for these facts, chosen by the core among the installed kernel plugins."""
    return ctx.select_kernel(op, site=site, **facts).impl(ctx, **facts)


class RMSNorm(nn.Module):
    def __init__(self, ctx, *, dim: int, eps: float, offset: float = 0.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dtype=ctx.dtype), requires_grad=False)
        facts = self._facts = {"dim": dim, "eps": eps, "offset": offset, "dtype": str(ctx.dtype).removeprefix("torch.")}
        site = f"std.ops.rmsnorm[dim={dim}]"
        self._norm = _kernel(ctx, kernels.RMSNORM, site, **facts)
        self._add_norm = _kernel(ctx, kernels.ADD_RMSNORM, site, **facts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x, self.weight)

    def add(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(norm(residual + x), residual + x), fused where the kernel allows; `x` and `residual` may be reused."""
        return self._add_norm(x, residual, self.weight)

    def fusion_facts(self) -> dict:
        """What a fused kernel computing this norm reads besides `weight` (docs/dev/m07-perf.md D3): the op whose oracle
        defines it, eps and offset. Optional capability of `unit.std.ops.rmsnorm@1` providers."""
        return {"norm": kernels.RMSNORM, "eps": self._facts["eps"], "offset": self._facts["offset"]}


class Rope(nn.Module):
    """Rotates queries and keys together (neox layout)."""

    def __init__(self, ctx, *, theta: float, style: str = "neox", rotary_dim: int | None = None,
                 head_dim: int | None = None) -> None:
        super().__init__()
        if style != "neox":
            raise ValueError(f"unsupported rope style {style!r}")
        if head_dim is None:
            raise ValueError("rope needs the head_dim of the site that uses it")
        self._facts = {"rotary_dim": rotary_dim or head_dim, "theta": theta,
                       "max_positions": ctx.options.get("max_model_len", 8192)}
        self._rope = _kernel(ctx, kernels.ROPE, f"std.ops.rope[head_dim={head_dim}]", head_dim=head_dim,
                             **self._facts, dtype=str(ctx.dtype).removeprefix("torch."))

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._rope(q, k, positions)

    def fusion_facts(self) -> dict | None:
        """What a fused kernel rotating as this unit does reads (docs/dev/m07-perf.md D3): the op whose oracle defines
        it,
        its facts and the kernel's cos/sin table (`cos_sin`, rope@1's instance contract); None when the kernel names
        no table. Optional capability of `unit.std.ops.rope@1` providers (a variant that cannot answer leaves the
        composition)."""
        table = getattr(self._rope, "cos_sin", None)
        return None if table is None else {"rope": kernels.ROPE, **self._facts, "cos_sin": table}


class _Quantized:
    """A unit's quantized weight (adopted at load, design §5.5): its layout and the op that reads it. The kernel is
    bound by `bind`, after merges, so a unit merged away binds none and leaves no site in the lock."""

    def __init__(self, ctx, layout, op: str, **facts) -> None:
        self.ctx, self.layout, self.op = ctx, layout, op
        self.facts = {"layout": f"{layout.scheme.elem}/{layout.name}", **facts}
        self._kernel = self._glu = None

    def bind(self, parts: dict[str, torch.Tensor], shape: tuple[int, ...], param: nn.Parameter | None,
             glu: str | None = None) -> dict[str, torch.Tensor]:
        """Select the kernel — and, for a merged gate/up (`glu`), a `qlinear_glu@1` kernel where the kernel's spec
        offers one (its `config["fused"]`) — and return the parts it reads: `parts`, or what a `qlinear@2` kernel's
        `prepare` makes of them (docs/dev/m06-lowp.md D4), the primary part swapped into `param` so the source parts are
        released (a tied head has no `param`). `qembedding@1` has no `prepare`: a table is read as adopted."""
        self._kernel, spec = self._select(self.op, self.facts)
        if glu is not None and kernels.QLINEAR_GLU in spec.config.get("fused", ()):
            # only from the same provider: it reads the parts that provider's `prepare` made
            self._glu = self._select(kernels.QLINEAR_GLU, self.facts | {"glu": glu}, provider=spec.provider)[0]
        if self.op != kernels.QLINEAR or not hasattr(self._kernel, "prepare"):
            return parts
        q = QTensor(self.layout, shape, parts)
        if (prepared := self._kernel.prepare(q)) is q:
            return parts
        self.layout = prepared.layout                    # what the parts now are (the site's facts keep the adopted)
        return dict(prepared.parts) if param is None else _hold(param, prepared.parts, self.ctx.device)

    def _select(self, op: str, facts: dict, provider: str | None = None):
        """The instance of `op`'s kernel for `facts` (a lock site named by them), and its spec. With `provider`, only
        that provider's kernel will do: none (None, no site recorded) when it has no candidate here, and an error when
        the deployment's choice is another provider's (a pin, or a provider of higher priority), which would read
        parts it did not prepare."""
        site = f"std.ops.{op.split('@')[0]}[" + ",".join(f"{k}={v}" for k, v in facts.items()) + "]"
        if provider is not None and all(s.provider != provider for s in self.ctx.candidates(op, facts)):
            return None, None
        spec = self.ctx.select_kernel(op, site=site, **facts)
        if provider is not None and spec.provider != provider:
            raise ValueError(f"{site}: {op} would run {spec.provider}'s kernel on {provider}'s prepared parts; "
                             f"pin `kernels {op.split('@')[0]}={provider}`")
        _one_act_mode(self.ctx, spec, site)
        return spec.impl(self.ctx, **facts), spec

    def __call__(self, x, weight) -> torch.Tensor:
        """`x`, or a `prepare_input` handle (passed on to a kernel that prepares inputs, else its `x`)."""
        return self._kernel(x if hasattr(self._kernel, "prepare_input") else _tensor(x), weight)

    def prepare_input(self, x: torch.Tensor):
        prepare = getattr(self._kernel, "prepare_input", None)
        return x if prepare is None else prepare(x)

    def glu(self, x: torch.Tensor, parts) -> torch.Tensor | None:
        return None if self._glu is None else self._glu(x, parts)


def _tensor(x) -> torch.Tensor:
    """A linear's input: `x`, or the `x` a `prepare_input` handle carries (std.ops.kernels, `qlinear@2`)."""
    return x if isinstance(x, torch.Tensor) else x.x


def _hold(param: nn.Parameter, parts: dict[str, torch.Tensor], device: torch.device | None) -> dict[str, torch.Tensor]:
    """`parts` by role on `device` (None: where they are), the first (the primary part) held by `param`: what the
    parameter held (meta, or a part `prepare` replaced) is swapped out, the Parameter object kept."""
    place = (lambda t: t) if device is None else (lambda t: t.to(device))
    (role, primary), *rest = parts.items()
    torch.utils.swap_tensors(param, nn.Parameter(place(primary), requires_grad=False))
    return {role: param} | {r: place(t) for r, t in rest}


def _act_quant(ctx) -> str:
    """The deployment's `quant.act` plugin option for quantized weights (default `a8`, docs/dev/m06-lowp.md D3)."""
    act = ctx.options.get("plugins", {}).get("quant.act", "a8")
    if act not in kernels.ACT_QUANT:
        raise ValueError(f"quant.act {act!r}: one of {list(kernels.ACT_QUANT)} for quantized weights")
    return act


def _one_act_mode(ctx, spec, site: str) -> None:
    """Mixed steps (`chunk_with_decode` > 0, docs/dev/m07-perf.md §3.1) run decode rows and a prefill chunk in one call,
    on
    the path the call's row count picks: a kernel whose paths compute in different activation modes (its spec's
    `config["act"]`, path -> mode) would then run a decode row at a precision its unmixed step does not use. The
    option is the engine's effective value: 0 with a drafter, whose steps alternate and never mix."""
    modes = spec.config.get("act", {})
    if ctx.options.get("chunk_with_decode", 0) > 0 and len(set(modes.values())) > 1:
        raise ValueError(f"{site}: chunk_with_decode > 0 needs one activation mode on every path; {spec.provider}'s "
                         f"kernel computes {modes}")


def _dtype(t: torch.dtype) -> str:
    return str(t).removeprefix("torch.")


def _by_rows(parts: list[torch.Tensor], outs: list[int]) -> bool:
    """Every unit's part has `out / g` rows of its unit's `out`, for one `g`; a part of rank ≤ 1 and one element ([]
    or [1]) in every unit is a per-tensor value instead (a per-row part is 2-D: an FP8 block scale [1, 1] is a row)."""
    if all(p.dim() <= 1 and p.numel() == 1 for p in parts):
        return False
    gs = {out // p.shape[0] if p.dim() and p.shape[0] and out % p.shape[0] == 0 else 0
          for p, out in zip(parts, outs, strict=True)}
    return len(gs) == 1 and 0 not in gs


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.reshape(-1).view(torch.uint8),
                                                                     b.reshape(-1).view(torch.uint8))


def _rows_on(parts: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """`torch.cat(parts)`, written into one new tensor on `device` (as `cat`, refusing other trailing shapes or dtypes,
    which `copy_` would broadcast or convert)."""
    if len({(p.shape[1:], p.dtype) for p in parts}) > 1:
        raise ValueError(f"rows of other shapes or dtypes do not concatenate: {[(*p.shape, p.dtype) for p in parts]}")
    out, at = torch.empty((sum(len(p) for p in parts), *parts[0].shape[1:]), dtype=parts[0].dtype, device=device), 0
    for p in parts:
        out[at:at + len(p)].copy_(p)
        at += len(p)
    return out


def _gathered(p: torch.Tensor, index: torch.Tensor, pin: bool) -> torch.Tensor:
    """`p[index]`; a host part's in pinned memory with `pin` (a CUDA device): torch's host cache hands a gather's
    buffer, once placed and let go, to the next one of its size, where a freed plain host tensor this large stays in
    the C heap (15 MB a layer: a 30B's q gathers grew the process's anonymous memory by 0.8 GB)."""
    out = torch.empty((len(index), *p.shape[1:]), dtype=p.dtype, device=p.device,
                      pin_memory=pin and p.device.type == "cpu")
    return torch.index_select(p, 0, index, out=out)


def _merged_parts(units: tuple[Linear, ...]) -> dict[str, torch.Tensor] | None:
    """The units' quantized parts as one weight's (docs/dev/m06-lowp.md D5): a part with `out / g` rows in every unit is
    concatenated by rows into a new tensor on the device; any other (a per-tensor scale, [] or [1]) must be bit-equal
    in every unit, else None (decided before anything is placed)."""
    if len({tuple(u.parts) for u in units}) > 1:
        return None
    merged = {}
    for role, first in units[0].parts.items():
        parts = [u.parts[role] for u in units]
        if _by_rows(parts, [u.out_features for u in units]):
            merged[role] = parts
        elif all(_same_bits(p, first) for p in parts):
            merged[role] = first
        else:
            return None
    device = units[0]._ctx.device
    return {r: _rows_on(p, device) if isinstance(p, list) else p for r, p in merged.items()}


class Linear(nn.Module):
    """`x @ weight.T (+ bias)`. Dense, or a quantized weight adopted at load: its parts by role, the first (the primary
    part) held by `weight`, read by the `qlinear@2` kernel bound after merges. Adopted parts stay where the source
    gave them (a file's mapped bytes) until a merge writes them into its own device tensor or the kernel is bound:
    each reaches the device once, so row gathers and merges free nothing placed — a freed part is a hole the
    allocator keeps reserved past `empty_cache`, memory the state pools never see."""

    def __init__(self, ctx, *, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features, self.out_features, self._ctx = in_features, out_features, ctx
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=ctx.dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(out_features, dtype=ctx.dtype), requires_grad=False) if bias else None
        self._q: _Quantized | None = None
        self.parts: dict[str, torch.Tensor] | None = None            # a quantized weight's, by role
        self._glu: str | None = None                                  # a merged gate/up's activation (use_glu)
        self._rows = None                                             # a dense weight's `linear_rows@1`, if any

    def _quantized(self, layout) -> _Quantized:
        dtype = _dtype(self._ctx.dtype)
        return _Quantized(self._ctx, layout, kernels.QLINEAR, **{"in": self.in_features, "out": self.out_features},
                          act_dtype=dtype, out_dtype=dtype, act_quant=_act_quant(self._ctx))

    def adopt_weights(self, ctx, name: str, q, index: int | None = None) -> bool:
        if name != "weight" or index is not None or tuple(q.logical_shape) != (self.out_features, self.in_features):
            return False
        self._q, self.parts = self._quantized(q.layout), _hold(self.weight, q.parts, None)    # placed at bind
        return True

    def bind_kernels(self, ctx) -> None:
        if self._q is not None and self.weight is not None:          # not merged away: placed now, if not yet
            self.parts = self._q.bind(_hold(self.weight, self.parts, ctx.device), (self.out_features,
                                      self.in_features), self.weight, self._glu)
        elif self._q is None and self.weight is not None and self.bias is None:     # a few rows' kernel, if any
            facts = {"in": self.in_features, "out": self.out_features, "dtype": _dtype(self.weight.dtype)}
            if ctx.candidates(kernels.LINEAR_ROWS, facts):
                self._rows = _kernel(ctx, kernels.LINEAR_ROWS, f"std.ops.linear[{self.out_features}x"
                                     f"{self.in_features}]", **facts)

    def forward(self, x) -> torch.Tensor:
        """`x`, or a `prepare_input` handle of it (from this or any other linear)."""
        if self._q is None:
            x = _tensor(x)
            if self._rows is not None and x.dim() == 2 and 2 <= len(x) <= kernels.ROWS_MAX:
                return self._rows(x, self.weight)
            return nn.functional.linear(x, self.weight, self.bias)
        y = self._q(x, self.parts)
        return y if self.bias is None else y + self.bias

    def prepare_input(self, x: torch.Tensor):
        """`x` made ready for several linears of it — e.g. its activations quantized once (docs/dev/m07-perf.md D6): the
        bound kernel's `prepare_input` handle, else `x`. Every linear takes either; the caller drops the handle after
        them, and a linear whose kernel prepared differently (another path, layout or shape), or whose handle a later
        `prepare_input` overwrote, starts from `x`. Optional capability of `unit.std.ops.linear@1` providers, used
        duck-typed by composites with several projections of one input."""
        return x if self._q is None else self._q.prepare_input(x)

    def use_glu(self, glu: str) -> None:
        """This unit is a merged gate/up (gate's rows, then up's) whose halves combine as `glu` ("swiglu"): bind a
        `qlinear_glu@1` kernel beside the `qlinear@2` one where its spec offers one (docs/dev/m07-perf.md D6). Called
        by the composite in `finalize_weights`, so the kernel is selected in `bind_kernels` (a lock site). Optional
        capability, with `glu`."""
        self._glu = glu

    def glu(self, x: torch.Tensor) -> torch.Tensor | None:
        """`silu(gate) · up` of this merged gate/up from one fused kernel (`use_glu`), or None where none is bound or
        it does not fuse this call: the caller composes the matmul and the activation."""
        return None if self._q is None else self._q.glu(x, self.parts)

    @staticmethod
    def merge(*units: Linear) -> Linear | None:
        """One unit for several projections of the same input — one GEMM, or one quantized matmul, instead of
        several — whose output rows are the units' outputs in order; it owns the weight and the units give theirs up
        (they are not called afterwards). None if they cannot share one: biases, different dtypes, layouts or input
        sizes, or quantized parts that merge neither by rows nor as equal values (`_merged_parts`; ggml rows are
        independent block runs, so weights of one type concatenate by rows).

        Optional capability of every `unit.std.ops.linear@1` provider, used duck-typed by composites (attention q/k/v,
        gate/up) in `finalize_weights`."""
        first = units[0]
        kinds = {(u.weight.dtype, u._q and u._q.facts["layout"], u.in_features) for u in units}
        if any(u.bias is not None for u in units) or len(kinds) > 1:
            return None
        parts = {"weight": torch.cat([u.weight.data for u in units])} if first._q is None else _merged_parts(units)
        if parts is None:
            return None
        with torch.device("meta"):
            merged = Linear(first._ctx, in_features=first.in_features, out_features=sum(u.out_features for u in units))
        held = _hold(merged.weight, parts, first._ctx.device)
        if first._q is not None:
            merged._q, merged.parts = merged._quantized(first._q.layout), held
        for u in units:
            u.weight = u.parts = None
        return merged

    def place(self) -> None:
        """Its quantized parts on the device now rather than at bind: a composite's, for a row gather no merge took
        (`permute_rows` gathers into pinned host memory, which then holds one layer's gathers at a time, not every
        layer's until bind). Optional capability of `unit.std.ops.linear@1` providers."""
        if self._q is not None and self.weight is not None:
            self.parts = _hold(self.weight, self.parts, self._ctx.device)

    def permute_rows(self, index: torch.Tensor) -> bool:
        """Output row r becomes today's row `index[r]` (weight and bias) — ggml rows are independent block runs, as
        for `merge`. Of a quantized weight's parts, those with `out` rows are gathered and a per-tensor value ([] or
        [1]) is kept; False, nothing changed, for any other part (a block scale over several rows: FP8's [out/128,
        …]). Before `merge` and every kernel's `prepare` (a composite's `finalize_weights`, e.g. std.mixers.gqa's
        `qk_rows`); a caller that does not then merge the unit calls `place()`, else the gathered parts stay pinned on
        the host until bind. Optional capability of `unit.std.ops.linear@1` providers."""
        parts = {"weight": self.weight} if self._q is None else self.parts
        per_row = {r: p.dim() > 0 and p.shape[0] == self.out_features for r, p in parts.items()}
        if not all(per_row[r] or (p.dim() <= 1 and p.numel() == 1) for r, p in parts.items()):
            return False
        index = index.to(self.weight.device)
        if self._q is None:
            self.weight.copy_(self.weight[index])
        else:              # new tensors: an adopted part may be the file's read-only bytes
            pin = self._ctx.device.type == "cuda"
            self.parts = _hold(self.weight, {r: _gathered(p, index, pin) if per_row[r] else p
                                             for r, p in parts.items()}, None)
        if self.bias is not None:
            self.bias.copy_(self.bias[index])
        return True


class Embedding(nn.Module):
    """The token table: dense, or a quantized one adopted at load (its parts as `Linear`'s), read by `qembedding@1`
    from `weight`, its primary part; a tied head reads all its parts."""

    def __init__(self, ctx, *, vocab: int, hidden: int) -> None:
        super().__init__()
        self.vocab, self.hidden, self.dtype = vocab, hidden, ctx.dtype
        self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=ctx.dtype), requires_grad=False)
        self._q: _Quantized | None = None
        self.parts: dict[str, torch.Tensor] | None = None

    def adopt_weights(self, ctx, name: str, q, index: int | None = None) -> bool:
        if name != "weight" or index is not None or tuple(q.logical_shape) != (self.vocab, self.hidden):
            return False
        self._q = _Quantized(ctx, q.layout, kernels.QEMBEDDING, vocab=self.vocab, hidden=self.hidden,
                             dtype=_dtype(self.dtype))
        self.parts = _hold(self.weight, q.parts, ctx.device)
        return True

    def bind_kernels(self, ctx) -> None:
        if self._q is not None:
            self.parts = self._q.bind(self.parts, (self.vocab, self.hidden), self.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(ids, self.weight) if self._q is None else self._q(ids, self.weight)


class LMHead(nn.Module):
    """Output projection; `tied=True` reuses the embedding table (passed in as `embed`). Logits are float32."""

    def __init__(self, ctx, *, vocab: int, hidden: int, tied: bool, embed: Embedding | None = None) -> None:
        super().__init__()
        self.vocab, self.hidden, self.dtype = vocab, hidden, ctx.dtype
        if tied:
            if embed is None:
                raise ValueError("tied lm_head needs the embedding unit")
            # Held in a list, not as a submodule: the shared parameter must keep a single owner.
            self._embed = [embed]
            self.weight = None
        else:
            self._embed = []
            self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=ctx.dtype), requires_grad=False)
        self._q: _Quantized | None = None
        self.parts: dict[str, torch.Tensor] | None = None

    def _quantized(self, ctx, layout) -> _Quantized:
        return _Quantized(ctx, layout, kernels.QLINEAR, **{"in": self.hidden, "out": self.vocab},
                          act_dtype=_dtype(self.dtype), out_dtype="float32", act_quant=_act_quant(ctx))

    def adopt_weights(self, ctx, name: str, q, index: int | None = None) -> bool:
        if self._embed or name != "weight" or index is not None or tuple(q.logical_shape) != (self.vocab, self.hidden):
            return False
        self._q, self.parts = self._quantized(ctx, q.layout), _hold(self.weight, q.parts, ctx.device)
        return True

    def finalize_weights(self, ctx) -> None:
        if self._embed and self._embed[0]._q is not None:          # tied to a quantized table: read its parts
            self._q = self._quantized(ctx, self._embed[0]._q.layout)

    def bind_kernels(self, ctx) -> None:
        if self._q is not None:                                    # after the embedding's (model order)
            # tied: the embedding's parts as adopted (qembedding@1 has no `prepare`); this head prepares its own copy
            parts = self._embed[0].parts if self._embed else self.parts
            self.parts = self._q.bind(parts, (self.vocab, self.hidden), self.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self._q is not None:
            return self._q(h, self.parts)
        return nn.functional.linear(h, self._embed[0].weight if self._embed else self.weight).float()
