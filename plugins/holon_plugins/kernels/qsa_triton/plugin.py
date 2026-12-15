"""QSA's kernels in Triton (op contracts: std.mixers.qsa; docs/dev/v1-flash-next.md D6, D10): the index write and its
block pooling, the block selection (float32 IEEE scores, an exact top-k with lower-block ties; GLM's signed head
weights, docs/dev/v1-glm.md D5) and the sparse attention over gqa's KV layouts, q8_0 and fp8 read in the kernel; GLM's
DSA index (gate-and-APE pooling) and absorbed latent attention (`mla.py`); the streamed KV's block cache
(`qsa_cache@1`, `cache.py`)."""
from __future__ import annotations

import torch
from holon.api import Constraint, KernelSpec

from holon_plugins import _warm, host

from . import mla
from .cache import QsaCache
from .kernel import qsa_attend, qsa_index, qsa_select, score_variants, warm_select

INDEX, SELECT, ATTEND = "qsa_index", "qsa_select", "qsa_attend"
DSA_INDEX, MLA_ATTEND = "dsa_index", "mla_attend"
CACHE = "qsa_cache"                 # the streamed KV's block cache (docs/dev/v1-long-context.md D5; cache.py)
SUB_BATCH = 512
TOPK_TAIL = "qsa.topk_tail"   # accepted for the locks that set it; no effect since D8's top-k (plugin.toml)
LAYOUTS = ("kv.hnd", "kv.hnd.fp8", "kv.hnd.q8_0")


class Index:
    def __init__(self, ctx, *, head_dim: int, ratio: int, page: int, rotary_dim: int, max_positions: int,
                 eps: float, dtype: str) -> None:
        self.ratio, self.eps = ratio, eps

    def __call__(self, k, raw, pooled, table, seq, positions, weight, cos_sin, raw_table=None, mirror=None,
                 mirror_table=None):                                     # @3 (@2: no mirror; @1: no raw_table)
        qsa_index(k, raw, pooled, table, seq, positions, weight, cos_sin, self.ratio, self.eps, raw_table, mirror,
                  mirror_table)


class Select:
    def __init__(self, ctx, *, heads: int, head_dim: int, ratio: int, budget: int, page: int,
                 head_weights: bool = False) -> None:
        self.ratio, self.budget = ratio, budget
        self.warmed = 0                     # the widest table warmed for (`kernel.warm_select`)
        self.error = ctx.static("qsa_triton.select.error", (1,), torch.int32)   # rows past their table, counted on
        #                                                         device; one a model (one copy a step each)
        tail = str(ctx.options.get("plugins", {}).get(TOPK_TAIL, "off"))
        if tail not in ("off", "on"):
            raise ValueError(f"kernels.qsa_triton: {TOPK_TAIL} {tail!r}: off or on")
        # `_score`'s variants are fixed by these facts (and the dtypes and strides QSA's unit hands it: q in the
        # model's dtype, f32 pooled keys, strides multiples of 16), so they compile from now, while the weights load,
        # once for every site of this shape; the first call's warm joins them (a variant missed compiles there)
        scored = not head_weights and ctx.options.get("max_model_len", 8192) > budget
        self.compiles = ctx.shared(
            f"qsa_triton.select.compiles[{heads},{head_dim},{ratio},{page}]",
            lambda root: _warm.Background(root.device, score_variants(
                root.dtype, torch.float32, torch.int32, torch.int32, torch.int64, heads, head_dim, page, ratio,
                heads * head_dim, 16, 16))) if scored and ctx.device.type == "cuda" else None

    def __call__(self, q, pooled, table, seq, positions, w=None):
        """The table's width sizes the work (`kernel.qsa_select`): a caller narrows it to its rows' blocks. A row past
        it is counted in `error` on device (graph-safe, no sync; the unit reads it at commit, D8 rev 8). The first call
        at a table's width (the start's, in its kernel warm-up window: the profile's worst step or a warm-up step, never
        a capture; design §7.4) compiles every variant a narrower cut may take (`kernel.warm_select`)."""
        if table.stride(0) > self.warmed:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("kernels.qsa_triton: select's first call at this table width is inside graph "
                                   "capture; its kernel warm runs eagerly, in the start's warm-up")
            if self.compiles is not None:
                self.compiles.join()
            warm_select(q, pooled, table, seq, positions, self.ratio, self.budget, w)
            self.warmed = table.stride(0)
        return qsa_select(q, pooled, table, seq, positions, self.ratio, self.budget, SUB_BATCH, w, self.error)


class Attend:
    def __init__(self, ctx, *, heads: int, kv_heads: int, head_dim: int, ratio: int, width: int, page: int,
                 layout: str, q_dtype: str, kv_dtype: str) -> None:
        self.ratio = ratio

    def __call__(self, q, kv, blocks, table, seq, positions, gate=None):
        return qsa_attend(q, kv, blocks, table, seq, positions, gate, self.ratio)


class DsaIndex:
    def __init__(self, ctx, *, head_dim: int, ratio: int, page: int, dtype: str) -> None:
        self.ratio = ratio

    def __call__(self, k, gate, raw, gates, pooled, ape, table, seq, positions):
        mla.dsa_index(k, gate, raw, gates, pooled, ape, table, seq, positions, self.ratio)


class MlaAttend:
    def __init__(self, ctx, *, heads: int, latent: int, ratio: int, width: int, page: int, scale: float, q_dtype: str,
                 kv_dtype: str) -> None:
        self.ratio, self.scale = ratio, scale

    def __call__(self, q, kv, blocks, table, seq, positions):
        return mla.mla_attend(q, kv, blocks, table, seq, positions, self.ratio, self.scale)


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


class Plugin:
    def register(self, regs) -> None:
        host.require_c_toolchain()            # Triton's launchers need a C compiler (docs/dev/v1-pip.md D-H)
        checks = {INDEX: lambda f: _pow2(f["head_dim"]) and f["page"] % f["ratio"] == 0
                  and f["rotary_dim"] % 2 == 0 and f["rotary_dim"] <= f["head_dim"],
                  SELECT: lambda f: _pow2(f["head_dim"]) and f["head_dim"] >= 16 and f["heads"] <= 32,
                  ATTEND: lambda f: _pow2(f["head_dim"]) and f["head_dim"] % 32 == 0 and f["layout"] in LAYOUTS
                  and f["q_dtype"] in ("bfloat16", "float16"),
                  DSA_INDEX: lambda f: _pow2(f["head_dim"]) and f["page"] % f["ratio"] == 0,
                  MLA_ATTEND: lambda f: 16 <= f["latent"] <= 1024 and _pow2(f["latent"]) and f["page"] % f["ratio"] == 0
                  and f["kv_dtype"] == "bfloat16" and f["q_dtype"] in ("float32", "bfloat16")}
        fp8 = lambda f: f["layout"] == "kv.hnd.fp8"                              # noqa: E731
        anywhere, fp8_sms = Constraint(sm_min=80), Constraint(sm_min=89, sm_max=129)   # Triton's e4m3 from sm_89
        for op, impl, sms, check in ((INDEX, Index, anywhere, checks[INDEX]),
                                     (SELECT, Select, anywhere, checks[SELECT]),
                                     (DSA_INDEX, DsaIndex, anywhere, checks[DSA_INDEX]),
                                     (MLA_ATTEND, MlaAttend, anywhere, checks[MLA_ATTEND]),
                                     (ATTEND, Attend, anywhere, lambda f: checks[ATTEND](f) and not fp8(f)),
                                     (ATTEND, Attend, fp8_sms, lambda f: checks[ATTEND](f) and fp8(f)),
                                     (CACHE, QsaCache, anywhere,
                                      lambda f: f["unit_bytes"] % 16 == 0 and f["capacity"] > f["reserve"])):
            regs.kernels.add(op, KernelSpec(op=op, provider="kernels.qsa_triton", impl=impl, requires=sms,
                                            supports=check, props=frozenset({"graph_safe", "deterministic"})))
