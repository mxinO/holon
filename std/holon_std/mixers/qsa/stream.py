"""Streamed QSA (docs/dev/v1-long-context.md D1–D7, D11, D14): the authoritative KV and raw index keys of every QSA
layer in mapped host RAM, a block cache and a staging region in VRAM.

**Mode** (plugin option `qsa.kv`, D4): `device` (resident, today's), `host` (streamed), `auto` (default): streamed when
`max_model_len` > 65,536, the engine has a host budget and does not mix row kinds. `qsa.cache_tokens` (default 32,768)
sizes the cache: C = max(G + ⌈max_step_tokens / ratio⌉ + 2, cache_tokens / ratio) units a layer, G = max_verify_tokens
× width. `device` where `auto` would stream logs the opt-in once at build (`device_hint`).

**State** (`state_specs`): the attention's `kv` spec at page `ratio` (a unit is a selection block) placed in host
memory; `idx` with the pooled keys only (host, unit-major, docs/dev/v1-arena-tables.md D1: `qsa_select` reads their
device mirror, `mirror.py`); `idx_raw` (host, its own page group), the raw keys `qsa_index@3` pools from. The `kv`
group's planner (`StreamPlanner`) owns, per page group (the target's, the MTP head's: `_Cache`), `qsa_cache@1`'s state
(maps, tags, stamps, CLOCK hands: statics), the block cache (a segmented plugin pool of C units) and the staging
region (`Staging`, shared by the groups: they run in turn; a fixed slab, and beyond it a range the tenant registry
lends a step, or a per-token pool where no host takes it: D6).

**Paths** (D6): a step whose `idx` planner gives a graph key (decode rows, or verify rows of one width) takes the
**cache path**: `prepare` (once a step, every layer; in the graph) maps each token's block and gives the writes'
mirror units; each layer writes host and mirror, selects (or, dense, takes every block), `resolve`s the blocks into
the cache and attends through the layer's map (dense: gqa's decode or verify op over a copy of the map's first
columns, the `device_table` fact). Every other step takes the **staging path** (eager): built on the host from the
`kv` host table, a staging table (each row's blocks → staging units, deduplicated by host unit) and a gather list;
per layer `stage` gathers the rows' earlier blocks, the writes mirror into staging, the attention reads staging
(dense: gqa's prefill op over the staging table), then `seed` refreshes and caches what was staged. A step whose
rows' blocks together pass what staging gives it (S holds one request's: rows past `max_model_len` together, where the
host KV holds more) runs in passes: its rows grouped in plan order so each group's blocks fit, each group staged,
written, attended and seeded in turn (`split_steps`). A staged step
that writes at least `DMA_TOKENS` tokens a run of its written units (host-contiguous and staging-contiguous) writes
its KV into staging alone and copies those units to the host by DMA, whole units, on the compute stream; its raw
index keys likewise go through a device scratch (`RawPlanner`), and its pooled keys (`staged_writes`): SM stores into
mapped host memory are slow (7–10× a copy-engine copy). A write without attention (`write_kv`: a drafter's head)
mirrors into the cache on both paths: on a staged step it runs its group's `prepare` first, once (with DMA it stages
the blocks it writes into first). A drafter sub-step's planner gathers its mirror units from the maps the step's
`prepare` pre-claimed (`ahead`: the drafter's lookahead).
"""
from __future__ import annotations

import collections
import dataclasses
import sys
from typing import Any

import numpy as np
import torch
from holon.api import Paged, Pages, StateSpec

from holon_std import tenants

from . import kernels

MODES = ("device", "host", "auto")
AUTO_ABOVE = 65_536                   # `auto` streams longer contexts (Strata's threshold on 16 and 24 GB cards)
CACHE_TOKENS = 32_768                 # `qsa.cache_tokens`' default (Strata's `--kv-resident`)
DMA_TOKENS = 16                       # a staged step copies its written units to the host by DMA when it writes at
#                                       least this many tokens a run of them (fewer: SM stores of a few tokens cost
#                                       less than a copy's launch, ≈ 5 µs)


def streamed(ctx) -> bool:
    """Whether this deployment streams QSA's KV (`qsa.kv`, D4)."""
    mode = _mode(ctx)
    return _auto(ctx) if mode == "auto" else mode == "host"


def device_hint(ctx) -> bool:
    """`qsa.kv=device` where `auto` would stream (a long context, a host budget, no mixed row kinds): the start says
    so (`device_hint_line`)."""
    return _mode(ctx) == "device" and _auto(ctx)


def device_hint_line(ctx) -> object:
    """The shared object `device_hint` registers: built once, it logs the opt-in (core's context line gives what the
    pools hold)."""
    print("holon: std.mixers.qsa: KV in VRAM (qsa.kv=device) where auto would stream it; --plugin-options qsa.kv=host "
          "streams it from host RAM (the context line says what the pools hold)", file=sys.stderr, flush=True)
    return object()


def _mode(ctx) -> str:
    mode = str(ctx.options.get("plugins", {}).get("qsa.kv", "auto"))
    if mode not in MODES:
        raise ValueError(f"qsa.kv {mode!r}: one of {', '.join(MODES)}")
    return mode


def _auto(ctx) -> bool:
    return (ctx.options.get("max_model_len", 0) > AUTO_ABOVE and ctx.host_left() is not None
            and not ctx.options.get("chunk_with_decode"))


def sizes(options: dict, ratio: int, width: int) -> tuple[int, int]:
    """(C, G): the block cache's units a layer and the most distinct blocks one `resolve` names (D5)."""
    reserve = options["max_verify_tokens"] * width
    tokens = int(options.get("plugins", {}).get("qsa.cache_tokens", CACHE_TOKENS))
    return max(reserve + -(-options["max_step_tokens"] // ratio) + 2, tokens // ratio), reserve


def state_specs(kv: StateSpec, layers: tuple[int, ...], ratio: int, index_head_dim: int, page: int,
                dtype: torch.dtype) -> list[StateSpec]:
    """The streamed specs, each in host memory and its own page group: gqa's `kv` at page `ratio` (page bytes are
    linear in the page), the pooled keys `idx` (unit-major, a unit every layer's: one host run of units is one
    contiguous copy, docs/dev/v1-arena-tables.md D1) and the raw keys `idx_raw`."""
    n, shape = len(layers), kv.shape
    if shape.unit_bytes * ratio % shape.tokens_per_unit:
        raise ValueError(f"std.mixers.qsa: {kv.layout} pages are not linear in the page")
    return [dataclasses.replace(kv, shape=Paged(shape.unit_bytes * ratio // shape.tokens_per_unit, ratio), host=True),
            StateSpec("idx", "paged@1", Paged(page // ratio * index_head_dim * 4 * n, page), layers,
                      "qsa.idx.pooled", host=True),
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


def upload(parts: list[np.ndarray], device) -> list[torch.Tensor]:
    """The lists as int32 views of one copy to the device, each starting 16-byte aligned: Triton specialises a pointer
    on its alignment, so lists at a step's own offsets would compile kernel variants while serving."""
    at = np.concatenate([[0], np.cumsum([-(-len(p) // 4) * 4 for p in parts])])
    flat = np.zeros(int(at[-1]), dtype=np.int32)
    for a, p in zip(at, parts, strict=False):
        flat[a:a + len(p)] = p
    out = torch.as_tensor(flat).to(device, non_blocking=True)
    return [out[a:a + len(p)] for a, p in zip(at, parts, strict=False)]


def runs(host: np.ndarray, local: np.ndarray) -> np.ndarray:
    """[n, 3] (host unit, local unit, units): the maximal runs of `host` (ascending, distinct) whose `local` units
    ascend with them by one."""
    if not len(host):
        return np.zeros((0, 3), dtype=np.int64)
    cut = np.flatnonzero((np.diff(host) != 1) | (np.diff(local) != 1)) + 1
    first, end = np.concatenate([[0], cut]), np.concatenate([cut, [len(host)]])
    return np.stack([host[first], local[first], end - first], axis=1)


class DmaStats:
    """The staged steps' DMA decision (`runs`) and its counts, per page group: `<group>.dma_steps` and
    `<group>.sm_steps`, and the runs of written units each counted (`dma_runs`, `sm_runs`). One shared object, its
    counters in the engine's stats (`Reports`)."""

    def __init__(self) -> None:
        self.counts: collections.Counter[str] = collections.Counter()

    def runs(self, group: str, host: np.ndarray, local: np.ndarray, tokens: int,
             fits: bool = True) -> np.ndarray | None:
        """The DMA decision, counted: the runs (`runs`) of the written units `host` ↔ `local` to copy, or None (SM
        stores) when the step writes fewer than `DMA_TOKENS` tokens a run or its units do not fit the copy's source
        (`fits`)."""
        copies = runs(host, local)
        kind = "dma" if fits and tokens >= DMA_TOKENS * len(copies) else "sm"
        self.counts[f"{group}.{kind}_steps"] += 1
        self.counts[f"{group}.{kind}_runs"] += len(copies)
        return copies if kind == "dma" else None

    def stats(self) -> dict[str, int]:
        return dict(self.counts)


def dma_stats(ctx) -> DmaStats:
    return ctx.shared("std.mixers.qsa.dma", lambda c: DmaStats())


def copy_runs(dst: torch.Tensor, src: torch.Tensor, runs: np.ndarray) -> None:
    """`dst[h : h + n] = src[s : s + n]` for each run (h, s, n): one copy-engine DMA each (`cudaMemcpyAsync` on the
    current stream, so ordered before every later reader of `dst` on it and after the step's fences)."""
    for h, s, n in runs.tolist():
        dst[h:h + n].copy_(src[s:s + n])


@dataclasses.dataclass(eq=False)
class RawStaged:
    """A staged step's raw keys (written into a device scratch, then copied to the host by DMA): the scratch [S,
    unit] and its table [R, MB] (each written page's scratch unit); the rows' first pages written from mid-page,
    gathered from the host first (`src` host units → `dst` scratch units, `gathered` of them); the copies' runs."""

    scratch: torch.Tensor
    table: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    gathered: int
    runs: np.ndarray


def staged_writes(plan, pages, page: int, scratch: torch.Tensor, table: torch.Tensor, decide) -> RawStaged | None:
    """A staged step's writes of a host-placed page group through a device scratch (`RawStaged`): the written pages,
    one scratch unit a host unit, in host order, in `table`; the rows' first pages written from mid-page, gathered
    first; the copies `decide(units, local, tokens, fits)` gives (None: mapped stores instead)."""
    cols = table.shape[1]
    start, n = plan.start_upper.astype(np.int64), plan.n_query.astype(np.int64)
    slots = plan.slots.astype(np.int64)
    first = start // page
    count = np.where(n > 0, -(-(start + n) // page) - first, 0)
    offset = np.concatenate([[0], np.cumsum(count)])
    row = np.repeat(np.arange(len(slots)), count)
    col = first[row] + np.arange(int(offset[-1])) - offset[row]
    units, dst = np.unique(pages.host_table[slots[row], col], return_inverse=True)
    copies = decide(units, np.arange(len(units)), int(n.sum()), len(units) <= len(scratch))
    if copies is None:
        return None
    mid = offset[:-1][(count > 0) & (start % page != 0)]          # each such row's first page
    parts = [slots[row] * cols + col, dst, units[dst[mid]], dst[mid]]
    index, value, src, gather = upload(parts, table.device)
    table.view(-1).index_copy_(0, index.long(), value)
    return RawStaged(scratch, table, src.long(), gather.long(), len(mid), copies)


@dataclasses.dataclass(eq=False)
class RawMeta:
    pages: Any
    graph_key: Any = ("qsa.idx_raw",)
    staged: RawStaged | None = None


class RawPlanner:
    """The `idx_raw` group's: its pages (`qsa_index@3`'s `raw_table`), with a key so steps stay graphed. A staged
    step (no key, D6) that writes enough tokens a run (`DMA_TOKENS`) writes into a device scratch instead
    (`RawStaged`)."""

    mixes_row_kinds = False

    def __init__(self, spec: StateSpec, ctx, limit: int) -> None:
        self.ctx, self.name, self.limit = ctx, spec.group, limit
        self.page, unit = spec.shape.tokens_per_unit, spec.shape.unit_bytes // len(spec.layers)
        tokens = max(ctx.options["max_step_tokens"], ctx.options["max_verify_tokens"])
        self.scratch = ctx.static(f"std.mixers.qsa.raw_scratch[{unit}]", (-(-tokens // self.page)
                                                                            + 2 * ctx.options["max_seqs"], unit),
                                  torch.uint8, shared=True)
        self.table: torch.Tensor | None = None
        self.dma = dma_stats(ctx)

    def plan_bounds(self, batch, pages) -> RawMeta:
        meta = RawMeta(pages)
        if step_kind(batch.plan, self.limit)[1] is None:
            meta.staged = self._staged(batch.plan, pages)
        return meta

    def _staged(self, plan, pages) -> RawStaged | None:
        """The written pages, one scratch unit a host unit, in host order; None below `DMA_TOKENS` a run."""
        if self.table is None:
            self.table = self.ctx.static(f"std.mixers.qsa.raw_table[{self.name}]", tuple(pages.table.shape),
                                         torch.int32)
        return staged_writes(plan, pages, self.page, self.scratch, self.table,
                             lambda *a: self.dma.runs(self.name, *a))

    def prepare_device(self, meta: RawMeta, ctx) -> None:
        pass


@dataclasses.dataclass(eq=False)
class Staged:
    """A staged step's device lists (D6): the staging region's units [S, unit] and table [R, MB]; `stage`'s gather
    list; each token's staging unit; `seed`'s rows. With `runs` (`DMA_TOKENS`), the step's KV is written into staging
    alone and its written units copied to the host by DMA (`copy_runs`); `part` is the gather list's entries the step
    writes into (its rows' blocks begun before it), which a write without attention gathers first."""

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
    runs: np.ndarray | None = None
    part: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    tokens: slice | None = None             # a pass's tokens; `rest`: the step's later passes (`staging_plan`);
    rest: tuple = ()                        # `lists`: its tokens' seq, positions, write units and offsets, aligned
    lists: tuple | None = None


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
            c, kv, capacity, reserve, self.ratio, tokens, self.width, self.limit))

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
            assert not (dense and meta.staged.rest), plan.step       # (S holds `max_seqs` dense rows: `Staging`)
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
        """The step's metadata in one `step_meta` launch (D15): each token's row, host write unit and offset; a dense
        cached step's blocks; a drafter sub-step's mirror units (what the step's `prepare` mapped ahead). Then the
        main step's `prepare` (cache path)."""
        dev = ctx.batch.dev
        subs = ctx.substeps.subs if getattr(ctx, "substeps", None) is not None else ()
        meta.ahead = ctx.substeps.ahead if any(self.group in s.metas for s in subs) else 0
        self.cache.step_meta(meta, dev, blocks=meta.cached and meta.dense, units=meta.cached and self.sub)
        if meta.cached and not self.sub:
            self.cache.prepare(meta, dev.positions)
        if meta.kernel is not None and (prepare := getattr(meta.kernel, "prepare", None)) is not None:
            prepare(meta.handle)


def home_pages(home: tuple, unit: int) -> torch.Tensor:
    """A tenant's home (`std.tenants@1`: its own pools, or the arena's pool) as [pages, unit] uint8 pages, viewed now:
    a lookup, never kept between steps (a view kept would keep a released pool's memory)."""
    if home[0] == "pool":
        pool = next(iter(home[1].values()))
        return pool.device_view(torch.uint8, (pool.capacity, unit))
    pool = home[1]
    base = pool.device_view(torch.uint8, (pool.capacity * pool.unit_bytes,))
    return base[:len(base) // unit * unit].view(-1, unit)


class Staging:
    """The staging region (docs/dev/v1-arena-tables.md D6), shared by the page groups (they stage in turn): a fixed slab
    for the staging of (`max_step_tokens` + the dense limit) tokens' blocks, which a staged step that needs no more
    uses; a step needing more stages in the tenant registry's range S (`std.tenants@1`), the first units of it the step
    borrows (`need`: an upper bound from the plan, each row's blocks), or, where no host takes the tenant, in the
    fallback pool. Either holds `least` units at materialize (the host's layout checks S's `lend_bytes`; the pool's
    floor), so a step past them runs in passes (`staging_plan`)."""

    def __init__(self, ctx, unit: int, ratio: int, limit: int) -> None:
        o = ctx.options
        self.unit, self.ratio, self.limit = unit, ratio, limit
        # S: a row's blocks (a padded verify row's reach the null unit), or `max_seqs` dense rows' (never in passes)
        self.least = max(-(-o["max_model_len"] // ratio) + 1, o["max_seqs"] * -(-limit // ratio))
        slab = -(-(o["max_step_tokens"] + limit) // ratio) + o["max_seqs"]
        self.slab = ctx.pool(f"qsa.staging_slab[{unit}]", unit_bytes=unit, min_units=slab, pref_units=slab)
        name = f"qsa.staging[{unit}]"
        self.tenant = tenants.registry(ctx).register(
            name, self.need, unit, 0, 0, {name: dict(unit_bytes=unit, min_units=self.least)}, lend_unit=unit,
            lend_bytes=self.least * unit)
        self.lent: tuple[int, int] = (-1, 0)          # (step, S's units it borrows)
        self.lends = self.split_steps = 0
        self.split_at = -1                            # the last step counted in `split_steps` (each group plans it)

    def need(self, plan) -> dict | None:
        """A staged step's S units, at most (each row's blocks, before deduplication), where the slab cannot hold them
        and the layout lends."""
        home = self.tenant.home
        if home is None or not self.tenant.facts.get("lending") or step_kind(plan, self.limit)[1]:
            return None
        bound = int((-(-(plan.start_upper.astype(np.int64) + plan.n_query) // self.ratio)).sum())
        if bound <= self.slab.capacity:
            return None
        self.lent, self.lends = (plan.step, min(bound, len(home[3]))), self.lends + 1
        return {"lend": self.lent[1] * self.unit}

    @property
    def capacity(self) -> int:
        home = self.tenant.home
        return self.slab.capacity + (0 if home is None else next(iter(home[1].values())).capacity
                                     if home[0] == "pool" else len(home[3]))

    def room(self, step: int) -> int:
        """The most units step `step` stages at once: the slab, or what the region gives it. A region short of a
        row's (`least`) is refused here too, a second guard behind the materialize's, on the first staged step."""
        home, region = self.tenant.home, self.capacity - self.slab.capacity
        if home is None:
            return self.slab.capacity
        if max(region, self.slab.capacity) < self.least:
            raise RuntimeError(f"std.mixers.qsa: the staging region holds {region} units of {self.unit} B, short of "
                               f"a request's {self.least}")
        have = (region if home[0] == "pool" or not self.tenant.facts.get("lending") else
                self.lent[1] if self.lent[0] == step else 0)
        return max(have, self.slab.capacity)

    def region(self, step: int, n: int) -> tuple[torch.Tensor, np.ndarray | None]:
        """Where a step stages `n` units (at most `room`): (the buffer [units, unit] uint8, the staging unit of each of
        its n local units, or None: the first n)."""
        assert n <= self.room(step), (n, self.room(step))           # (`staging_plan` groups rows to fit)
        if n <= self.slab.capacity:
            return self.slab.device_view(torch.uint8, (self.slab.capacity, self.unit)), None
        home = self.tenant.home
        return home_pages(home, self.unit), None if home[0] == "pool" else np.asarray(home[3][:n])

    def stats(self) -> dict[str, int]:
        return {"lends": self.lends, "split_steps": self.split_steps}


class _Cache:
    """One page group's block cache (a shared object: the group's planner and its sub-steps' use it): the
    `qsa_cache@1` instance, its pools and its state."""

    def __init__(self, ctx, kv: StateSpec, capacity: int, reserve: int, ratio: int, tokens: int, width: int,
                 limit: int) -> None:
        layers, unit = len(kv.layers), kv.shape.unit_bytes // len(kv.layers)
        self.ctx, self.name, self.layers, self.unit, self.c = ctx, kv.group, layers, unit, capacity
        self.first = kv.layers[0]
        self.host = ctx.state(kv.name, kv.layers[0])[1]
        facts = {"layers": layers, "capacity": capacity, "unit_bytes": unit, "ratio": ratio, "reserve": reserve}
        self.kernel = ctx.select_kernel(kernels.CACHE, site=f"std.mixers.qsa[{kv.group}]", **facts).impl(ctx, **facts)
        self.pool = ctx.pool(f"qsa.cache[{kv.group}]", unit_bytes=unit * layers, segments=layers, min_units=capacity,
                             pref_units=capacity)
        self.staging = ctx.shared(f"std.mixers.qsa.staging[{unit}]", lambda c: Staging(
            c, unit, ratio, limit))

        def static(n: str, shape: tuple, dtype=torch.int32) -> torch.Tensor:
            return ctx.static(f"std.mixers.qsa.{n}[{kv.group}]", shape, dtype)
        self.units = static("units", (layers, tokens))
        # `step_meta`'s outputs: one set a group, its main-step and sub-step planners' alike. Safe: a group's
        # metadata is dead before the next (sub)step's `step_meta` writes it (MTP: the head's `write_kv`, then each
        # sub-step's forward, in turn). `blocks` only on a dense cached step: at most a verify step's tokens.
        self.meta = kernels.StepMeta(static("seq", (tokens,)), static("write_unit", (tokens,), torch.int64),
                                     static("write_off", (tokens,), torch.int64),
                                     static("blocks", (ctx.options["max_verify_tokens"], width)), self.units)
        self.dma = dma_stats(ctx)
        self._state: tuple | None = None          # maps, tags, stamps, clock, the dense table, the staging table

    def after_materialize(self, ctx) -> None:
        raw = self.ctx.state(self.name.removesuffix("kv") + "idx_raw", self.first)
        mib = lambda p: p.capacity * p.unit_bytes / 2**20                       # noqa: E731
        print(f"holon: std.mixers.qsa streamed {self.name!r}: block cache C {self.c} units a layer "
              f"({mib(self.pool):.1f} MiB), staging slab {self.staging.slab.capacity} units "
              f"({mib(self.staging.slab):.1f} MiB), "
              f"host KV {mib(self.host):.1f} MiB" + (f", raw index keys {mib(raw[1]):.1f} MiB" if raw else ""),
              file=sys.stderr, flush=True)

    def state(self, pages) -> kernels.CacheState:
        """`qsa_cache@1`'s state over the step's table and epochs (its tensors made at the first step: the table's
        shape is the core's; the pools' views theirs, made once a buffer, so none keeps a freed one)."""
        if self._state is None:
            rows, cols = pages.table.shape
            s = lambda n, shape: self.ctx.static(f"std.mixers.qsa.{n}[{self.name}]", shape, torch.int32)  # noqa: E731
            maps, tags = s("maps", (self.layers, rows, cols)), s("tags", (self.layers, 3, self.c))
            maps.fill_(-1)
            tags[:, 0] = -1
            self._state = (maps, tags, s("stamps", (self.layers, 2, self.c)), s("clock", (self.layers, 2)),
                           s("att", (rows, cols)), s("stable", (rows, cols)))
        cache = self.pool.device_view(torch.uint8, (self.layers, self.c, self.unit))
        host = self.host.device_view(torch.uint8, (self.layers, self.host.capacity, self.unit))
        return kernels.CacheState(*self._state[:4], cache, host, pages.table, pages.epoch)

    def att(self) -> torch.Tensor:
        """The dense ops' table (D7): a layer's map's step rows written in by its `resolve` (`dense`); its shape the
        map's, so a dense op plans as over the resident table."""
        return self._state[4]

    def step_meta(self, meta: StreamMeta, dev, blocks: bool, units: bool) -> None:
        """`qsa_cache@1.step_meta` into the statics, sliced to the step's tokens."""
        n, m = meta.tokens, self.meta
        assert not blocks or n <= len(m.blocks), (n, len(m.blocks))       # (the kernel writes it unbounded)
        out = kernels.StepMeta(m.seq[:n], m.write_unit[:n], m.write_off[:n], m.blocks[:n] if blocks else None,
                               m.units[:, :n] if units else None)
        self.kernel.step_meta(meta.state, dev.slots, dev.query_start, dev.positions, meta.pages.write_index,
                              meta.pages.page, out)
        meta.seq, meta.write_unit, meta.write_off, meta.blocks = out.seq, out.write_unit, out.write_off, out.blocks
        if units:
            meta.units = out.units

    def prepare(self, meta: StreamMeta, positions: torch.Tensor) -> None:
        meta.units = self.units[:, :meta.tokens]
        self.kernel.prepare(meta.state, meta.seq, positions, meta.units, meta.ahead)
        meta.prepared = True

    def staging_plan(self, batch, pages, ratio: int) -> Staged:
        """The staging path's lists (D6), a pass's (`_staged`) for the step's rows, or each group's where their blocks
        together pass what staging gives the step: rows grouped in plan order, each group's blocks fitting (a row's
        always do: the region holds `Staging.least`), the passes' DMA off (their writes mirror into staging)."""
        plan, room, cuts, held = batch.plan, self.staging.room(batch.plan.step), [0], np.zeros(0, dtype=np.int64)
        reads = (-(-(plan.start_upper.astype(np.int64) + plan.n_query) // ratio)).tolist()
        if sum(reads) > room:                       # (a union is no larger than its parts: else no group to cut)
            for i, (slot, n) in enumerate(zip(plan.slots.tolist(), reads, strict=True)):
                if len(held := np.union1d(held, pages.host_table[slot, :n])) > room and i:
                    cuts, held = [*cuts, i], np.unique(pages.host_table[slot, :n])
        cuts += [len(reads)]
        if len(cuts) > 2 and self.staging.split_at != plan.step:
            self.staging.split_steps, self.staging.split_at = self.staging.split_steps + 1, plan.step
        token = np.concatenate([[0], np.cumsum(plan.n_query)]).tolist()
        passes = [self._staged(plan, pages, ratio, slice(a, b), slice(token[a], token[b]), len(cuts) > 2)
                  for a, b in zip(cuts, cuts[1:], strict=False)]
        passes[0].rest = tuple(passes[1:])
        return passes[0]

    def _staged(self, plan, pages, ratio: int, r: slice, span: slice, split: bool) -> Staged:
        """Rows `r`'s lists: every block each row reads, one staging unit per host unit; the gather list (one entry a
        host unit among the rows' blocks holding a position before the step's); each token's staging unit; `seed`'s
        rows."""
        table = self._state[5]
        start, n = plan.start_upper[r].astype(np.int64), plan.n_query[r].astype(np.int64)
        slots = plan.slots[r].astype(np.int64)
        reads, early = -(-(start + n) // ratio), -(-start // ratio)
        first = np.concatenate([[0], np.cumsum(reads)])
        row = np.repeat(np.arange(len(slots)), reads)
        block = np.arange(int(first[-1])) - first[row]
        units, local = np.unique(pages.host_table[slots[row], block], return_inverse=True)
        buffer, ids = self.staging.region(plan.step, len(units))
        dst = local if ids is None else ids[local]   # each block's staging unit (the region's, where it maps them)
        listed = np.flatnonzero(block < early[row])
        _, once = np.unique(local[listed], return_index=True)
        gather = listed[once]
        tokens = np.repeat(np.arange(len(slots)), n)
        position = start[tokens] + np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        at = first[tokens] + position // ratio
        wrote = np.unique(local[at])                 # the units written (ascending, so their host units too)
        copies = None if split else self.dma.runs(self.name, units[wrote], wrote if ids is None else ids[wrote],
                                                  len(at))
        part = gather[block[gather] >= (start // ratio)[row[gather]]]
        cols = table.shape[1]
        parts = [slots[row] * cols + block, dst, slots[row[gather]], block[gather], dst[gather], dst[at], slots,
                 start // ratio, reads, (plan.n_logits[r] < plan.n_query[r]), slots[row[part]], block[part], dst[part]]
        index, value, seq, blocks, dst_, unit2_, rows, written, staged, prompt, *part_ = upload(parts, table.device)
        table.view(-1).index_copy_(0, index.long(), value)
        return Staged(buffer, table, seq, blocks, dst_, unit2_, rows, written, staged, prompt != 0, copies,
                      tuple(part_), span)
