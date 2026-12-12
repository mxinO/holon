"""Streamed QSA (docs/dev/v1-long-context.md D1–D7, D11, D14): the authoritative KV and raw index keys of every QSA
layer in mapped host RAM, a block cache and a staging region in VRAM.

**Mode** (plugin option `qsa.kv`, D4): `device` (resident, today's), `host` (streamed), `auto` (default): streamed when
`max_model_len` > 65,536, the engine has a host budget and does not mix row kinds. `qsa.cache_tokens` (default 32,768)
sizes the cache: C = max(G + ⌈max_step_tokens / ratio⌉ + 2, cache_tokens / ratio) units a layer, G = max_verify_tokens
× width.

**State** (`state_specs`): the attention's `kv` spec at page `ratio` (a unit is a selection block) placed in host
memory; `idx` with the pooled keys only (VRAM, every step scores every block); `idx_raw` (host, its own page group),
the raw keys `qsa_index@2` pools from. The `kv` group's planner (`StreamPlanner`) owns, per page group (the target's,
the MTP head's: `_Cache`), `qsa_cache@1`'s state (maps, tags, stamps, CLOCK hands: statics), the block cache (a
segmented plugin pool of C units) and the staging region (a per-token plugin pool of one layer's units, shared by the
groups: they run in turn).

**Paths** (D6): a step whose `idx` planner gives a graph key (decode rows, or verify rows of one width) takes the
**cache path**: `prepare` (once a step, every layer; in the graph) maps each token's block and gives the writes'
mirror units; each layer writes host and mirror, selects (or, dense, takes every block), `resolve`s the blocks into
the cache and attends through the layer's map (dense: gqa's decode or verify op over a copy of the map's first
columns, the `device_table` fact). Every other step takes the **staging path** (eager): built on the host from the
`kv` host table, a staging table (each row's blocks → staging units, deduplicated by host unit) and a gather list;
per layer `stage` gathers the rows' earlier blocks, the writes mirror into staging, the attention reads staging
(dense: gqa's prefill op over the staging table), then `seed` refreshes and caches what was staged. A write without
attention (`write_kv`: a drafter's head) mirrors into the cache on both paths: on a staged step it runs its group's
`prepare` first, once. A drafter sub-step's planner gathers its mirror units from the maps the step's `prepare`
pre-claimed (`ahead`: the drafter's lookahead).
"""
from __future__ import annotations

import dataclasses
import sys
from typing import Any

import numpy as np
import torch
from holon.api import Paged, Pages, StateSpec

from . import kernels
from .reference import all_blocks

MODES = ("device", "host", "auto")
AUTO_ABOVE = 65_536                   # `auto` streams longer contexts (Strata's threshold on 16 and 24 GB cards)
CACHE_TOKENS = 32_768                 # `qsa.cache_tokens`' default (Strata's `--kv-resident`)


def streamed(ctx) -> bool:
    """Whether this deployment streams QSA's KV (`qsa.kv`, D4)."""
    mode = str(ctx.options.get("plugins", {}).get("qsa.kv", "auto"))
    if mode not in MODES:
        raise ValueError(f"qsa.kv {mode!r}: one of {', '.join(MODES)}")
    if mode == "auto":
        return (ctx.options.get("max_model_len", 0) > AUTO_ABOVE and ctx.host_left() is not None
                and not ctx.options.get("chunk_with_decode"))
    return mode == "host"


def sizes(options: dict, ratio: int, width: int) -> tuple[int, int]:
    """(C, G): the block cache's units a layer and the most distinct blocks one `resolve` names (D5)."""
    reserve = options["max_verify_tokens"] * width
    tokens = int(options.get("plugins", {}).get("qsa.cache_tokens", CACHE_TOKENS))
    return max(reserve + -(-options["max_step_tokens"] // ratio) + 2, tokens // ratio), reserve


def state_specs(kv: StateSpec, layers: tuple[int, ...], ratio: int, index_head_dim: int, page: int,
                dtype: torch.dtype) -> list[StateSpec]:
    """The streamed specs: gqa's `kv` at page `ratio` in host memory (page bytes are linear in the page), the pooled
    keys `idx` (VRAM) and the raw keys `idx_raw` (host), each in its own page group."""
    n, shape = len(layers), kv.shape
    if shape.unit_bytes * ratio % shape.tokens_per_unit:
        raise ValueError(f"std.mixers.qsa: {kv.layout} pages are not linear in the page")
    return [dataclasses.replace(kv, shape=Paged(shape.unit_bytes * ratio // shape.tokens_per_unit, ratio), host=True),
            StateSpec("idx", "paged@1", Paged(page // ratio * index_head_dim * 4 * n, page), layers,
                      "qsa.idx.pooled", segments=n),
            StateSpec("idx_raw", "paged@1", Paged(page * index_head_dim * dtype.itemsize * n, page), layers,
                      "qsa.idx_raw", segments=n, host=True)]


def step_kind(plan, limit: int) -> tuple[bool, tuple | None]:
    """(dense: every row ends within `limit`, the key of a uniform step — decode rows, or verify rows of one width —
    or None): QSA's index planner's rule (D6: the cache path iff a key)."""
    lens = plan.n_query.tolist()
    dense = bool(((plan.start_upper + plan.n_query) <= limit).all())
    uniform = bool(lens) and not plan.n_decode and len(set(lens)) == 1 and (
        lens[0] == 1 or bool((plan.n_logits == plan.n_query).all()))
    return dense, ((len(lens), lens[0], dense) if uniform else None)


@dataclasses.dataclass(eq=False)
class RawMeta:
    pages: Any
    graph_key: Any = ("qsa.idx_raw",)


class RawPlanner:
    """The `idx_raw` group's: its pages (`qsa_index@2`'s `raw_table`), with a key so steps stay graphed."""

    mixes_row_kinds = False

    def plan_bounds(self, batch, pages) -> RawMeta:
        return RawMeta(pages)

    def prepare_device(self, meta: RawMeta, ctx) -> None:
        pass


@dataclasses.dataclass(eq=False)
class Staged:
    """A staged step's device lists (D6): the staging region's units [S, unit] and table [R, MB]; `stage`'s gather
    list; each token's mirror unit; `seed`'s rows."""

    buffer: torch.Tensor
    table: torch.Tensor
    seq: torch.Tensor
    blocks: torch.Tensor
    dst: torch.Tensor
    unit2: torch.Tensor
    rows: torch.Tensor
    written: torch.Tensor
    staged: torch.Tensor
    prompt: torch.Tensor


@dataclasses.dataclass(eq=False)
class StreamMeta:
    """One step's metadata for the streamed `kv` group (every layer): the path, gqa's dense op and its plan, the
    cache's state and (from `prepare_device`) each token's row, host write unit and offset and mirror units."""

    pages: Any
    cache: _Cache
    state: kernels.CacheState
    cached: bool
    dense: bool
    graph_key: Any
    tokens: int
    kernel: Any = None
    handle: Any = None
    staged: Staged | None = None
    seq: torch.Tensor | None = None
    write_unit: torch.Tensor | None = None
    write_off: torch.Tensor | None = None
    units: torch.Tensor | None = None      # [L, T] each token's mirror unit (cache path, or a staged step's head)
    blocks: torch.Tensor | None = None     # a dense cached step's blocks (`all_blocks`: once a step, every layer's)
    ahead: int = 0
    prepared: bool = False


class _Options:
    """A build context with options added (gqa's planner factory under `planner.device_table`, D7)."""

    def __init__(self, ctx, options: dict) -> None:
        self._ctx, self.options = ctx, ctx.options | options

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)


class StreamPlanner:
    """The streamed `kv` group's planner (D5–D7): the step's path, gqa's dense ops planned over the residency map or
    the staging table, the cache's `prepare` (cache path) and the staging lists (staging path). A drafter sub-step's
    (`planner.device_lens`) gathers its mirror units from what the step's `prepare` mapped."""

    mixes_row_kinds = False

    def __init__(self, params: dict, specs: list[StateSpec], ctx, attn) -> None:
        kv = specs[0]
        self.group, self.ratio = kv.group, params["ratio"]
        self.limit, self.width = kernels.dense_limit(params["budget"], self.ratio), kernels.width(params["budget"],
                                                                                                    self.ratio)
        self.attention = ctx.unit_class(attn).planner(dict(attn.params), specs, _Options(
            ctx, {"planner.device_table": True}))
        self.sub = bool(ctx.options.get("planner.device_lens"))
        capacity, reserve = sizes(ctx.options, self.ratio, self.width)
        tokens = max(ctx.options["max_step_tokens"], ctx.options["max_verify_tokens"])
        self.cache = ctx.shared(f"std.mixers.qsa.stream[{self.group}]", lambda c: _Cache(
            c, kv, capacity, reserve, self.ratio, tokens))

    def plan_bounds(self, batch, pages) -> StreamMeta:
        plan = batch.plan
        dense, key = step_kind(plan, self.limit)
        meta = StreamMeta(pages, self.cache, self.cache.state(pages), key is not None, dense, None,
                          int(plan.n_query.sum()))
        if key is not None:
            meta.graph_key = ("qsa.kv", *key)
            if dense:
                kernel = self.attention.decode if bool((plan.n_query == 1).all()) else self.attention.verify
                self._plan(meta, kernel, batch, self.cache.att())
        else:
            meta.staged = self.cache.staging_plan(batch, pages, self.ratio)
            if dense:
                self._plan(meta, self.attention.prefill, batch, meta.staged.table)
        return meta

    def _plan(self, meta: StreamMeta, kernel, batch, table: torch.Tensor) -> None:
        """gqa's op planned over a table written on the device (`host_table` None, D7)."""
        p = meta.pages
        meta.kernel, meta.handle = kernel, kernel.plan(batch, Pages(p.page, table, None, p.lens, p.write_index,
                                                                    p.epoch))
        key = getattr(kernel, "graph_key", None)
        if meta.graph_key is not None and key is not None:
            meta.graph_key = (*meta.graph_key, key(meta.handle))

    def prepare_device(self, meta: StreamMeta, ctx) -> None:
        dev, pages = ctx.batch.dev, meta.pages
        rows = torch.repeat_interleave(torch.arange(len(dev.slots), device=dev.slots.device), dev.query_start.diff(),
                                       output_size=meta.tokens)
        meta.seq = dev.slots[rows].to(torch.int32)
        meta.write_unit, meta.write_off = pages.write_index // pages.page, pages.write_index % pages.page
        subs = ctx.substeps.subs if getattr(ctx, "substeps", None) is not None else ()
        meta.ahead = ctx.substeps.ahead if any(self.group in s.metas for s in subs) else 0
        if meta.cached:
            if meta.dense:
                meta.blocks = all_blocks(dev.positions, self.ratio, self.width)
            if self.sub:
                meta.units = mapped(meta.state, meta.seq, dev.positions, self.ratio)
            else:
                self.cache.prepare(meta, dev.positions)
        if meta.kernel is not None and (prepare := getattr(meta.kernel, "prepare", None)) is not None:
            prepare(meta.handle)


def mapped(state: kernels.CacheState, seq: torch.Tensor, positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """[L, T] each token's block's slot where its map entry is current, else −1 (a drafter sub-step's mirror units:
    the step's `prepare` mapped its blocks ahead)."""
    row, block = seq.long(), positions // ratio
    slot = state.maps[:, row, block]                                                    # [L, T]
    s = slot.clamp(min=0).long()
    tag = lambda i: state.tags[:, i].gather(1, s)                                      # noqa: E731
    ok = (slot >= 0) & (row >= 0) & (tag(0) == row) & (tag(1) == block) & (tag(2) == state.epoch[row])
    return torch.where(ok, slot, -1)


class _Cache:
    """One page group's block cache (a shared object: the group's planner and its sub-steps' use it): the
    `qsa_cache@1` instance, its pools and its state."""

    def __init__(self, ctx, kv: StateSpec, capacity: int, reserve: int, ratio: int, tokens: int) -> None:
        layers, unit = len(kv.layers), kv.shape.unit_bytes // len(kv.layers)
        self.ctx, self.name, self.layers, self.unit, self.c = ctx, kv.group, layers, unit, capacity
        self.first = kv.layers[0]
        self.host = ctx.state(kv.name, kv.layers[0])[1]
        facts = {"layers": layers, "capacity": capacity, "unit_bytes": unit, "ratio": ratio, "reserve": reserve}
        self.kernel = ctx.select_kernel(kernels.CACHE, site=f"std.mixers.qsa[{kv.group}]", **facts).impl(ctx, **facts)
        self.pool = ctx.pool(f"qsa.cache[{kv.group}]", unit_bytes=unit * layers, segments=layers, min_units=capacity,
                             pref_units=capacity)
        self.staging = ctx.shared(f"std.mixers.qsa.staging[{unit}]", lambda c: c.pool(
            f"qsa.staging[{unit}]", unit_bytes=unit, tokens_per_unit=ratio))
        self.units = ctx.static(f"std.mixers.qsa.units[{kv.group}]", (layers, tokens), torch.int32)
        self._state: tuple | None = None          # maps, tags, stamps, clock, the dense table, the staging table

    def after_materialize(self, ctx) -> None:
        raw = self.ctx.state(self.name.removesuffix("kv") + "idx_raw", self.first)
        mib = lambda p: p.capacity * p.unit_bytes / 2**20                       # noqa: E731
        print(f"holon: std.mixers.qsa streamed {self.name!r}: block cache C {self.c} units a layer "
              f"({mib(self.pool):.1f} MiB), staging {self.staging.capacity} units ({mib(self.staging):.1f} MiB), "
              f"host KV {mib(self.host):.1f} MiB" + (f", raw index keys {mib(raw[1]):.1f} MiB" if raw else ""),
              file=sys.stderr, flush=True)

    def state(self, pages) -> kernels.CacheState:
        """`qsa_cache@1`'s state over the step's table and epochs (its tensors made at the first step: the table's
        shape is the core's)."""
        if self._state is None:
            rows, cols = pages.table.shape
            s = lambda n, shape: self.ctx.static(f"std.mixers.qsa.{n}[{self.name}]", shape, torch.int32)  # noqa: E731
            maps, tags = s("maps", (self.layers, rows, cols)), s("tags", (self.layers, 3, self.c))
            maps.fill_(-1)
            tags[:, 0] = -1
            self._state = (maps, tags, s("stamps", (self.layers, 2, self.c)), s("clock", (self.layers, 2)),
                           s("att", (rows, cols)), s("stable", (rows, cols)))
        maps, tags, stamps, clock = self._state[:4]
        return kernels.CacheState(maps, tags, stamps, clock,
                                  self.pool.device_view(torch.uint8, (self.layers, self.c, self.unit)),
                                  self.host.device_view(torch.uint8, (self.layers, self.host.capacity, self.unit)),
                                  pages.table, pages.epoch)

    def att(self) -> torch.Tensor:
        """The dense ops' table (D7): a layer's map copied in before its attention (`dense_table`); its shape the
        map's, so a dense op plans as over the resident table."""
        return self._state[4]

    def dense_table(self, state: kernels.CacheState, layer: int, width: int) -> None:
        """Layer `layer`'s map into the dense ops' table: the first `width` columns, all a dense row reads."""
        self._state[4][:, :width].copy_(state.maps[layer, :, :width])

    def prepare(self, meta: StreamMeta, positions: torch.Tensor) -> None:
        meta.units = self.units[:, :meta.tokens]
        self.kernel.prepare(meta.state, meta.seq, positions, meta.units, meta.ahead)
        meta.prepared = True

    def staging_plan(self, batch, pages, ratio: int) -> Staged:
        """The staging path's lists (D6), built on the host from the `kv` host table: every block each row reads, one
        staging unit per host unit; the gather list (one entry a host unit among the rows' blocks holding a position
        before the step's); each token's staging unit; `seed`'s rows."""
        plan, table = batch.plan, self._state[5]
        start, n = plan.start_upper.astype(np.int64), plan.n_query.astype(np.int64)
        slots = plan.slots.astype(np.int64)
        reads, early = -(-(start + n) // ratio), -(-start // ratio)
        first = np.concatenate([[0], np.cumsum(reads)])
        row = np.repeat(np.arange(len(slots)), reads)
        block = np.arange(int(first[-1])) - first[row]
        units, dst = np.unique(pages.host_table[slots[row], block], return_inverse=True)
        if len(units) > self.staging.capacity:
            raise RuntimeError(f"std.mixers.qsa: a staged step reads {len(units)} blocks, the staging region holds "
                               f"{self.staging.capacity}")
        listed = np.flatnonzero(block < early[row])
        _, once = np.unique(dst[listed], return_index=True)
        gather = listed[once]
        tokens = np.repeat(np.arange(len(slots)), n)
        position = start[tokens] + np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        unit2 = dst[first[tokens] + position // ratio]
        cols = table.shape[1]
        parts = [slots[row] * cols + block, dst, slots[row[gather]], block[gather], dst[gather], unit2, slots,
                 start // ratio, reads, (plan.n_logits < plan.n_query)]
        lens = [len(p) for p in parts]
        flat = torch.as_tensor(np.concatenate(parts).astype(np.int32)).to(table.device, non_blocking=True)
        index, value, seq, blocks, dst_, unit2_, rows, written, staged, prompt = flat.split(lens)
        table.view(-1).index_copy_(0, index.long(), value)
        return Staged(self.staging.device_view(torch.uint8, (self.staging.capacity, self.unit)), table, seq, blocks,
                      dst_, unit2_, rows, written, staged, prompt != 0)
