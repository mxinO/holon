"""Streamed QSA's pooled-key mirror (docs/dev/v1-arena-tables.md D1, D4): with `qsa.kv` streaming the pooled keys
live in host memory (`idx`, unit-major) and a device mirror of the selecting rows' pages is what `qsa_select` reads;
`qsa_index@3` writes a step's pooled keys into both.

**Home** (`std.tenants@1`, read at the first launch after each materialize). Each streamed `idx` page group is a
tenant of its own (its pages are its host units' size):
- **partitions** (an arena that lends): `max_seqs` partitions, each a list of at least `max_model_len`'s pages
  (the hosting store's layout checks it at start; the first sync asserts it again); a row whose end passes the dense
  limit takes one and holds its first pages, grown per chunk and every `qsa.hold_window` tokens in decode, never past
  `max_model_len`'s pages;
- **unit-keyed**: mirror page = map[host unit] (the own pool, `qsa.mirror=pool` or a refusing / absent host:
  the identity; a layout that cannot lend: the arena's list, `max_seqs × max_model_len` tokens' pages and two more,
  checked at the first sync to give every host unit, the null one too, a page), held for the layout's life.

**Columns** (`_cols`, the one rule `need`, the checks and the trims use): a row's real columns up to its end, never
one whose host unit is the null unit — the overflow column a verify row padded past the length limit reaches, or one
past a limit the engine's clamp lowered after build. The kernels never read those (positions clamp to the limit).

**Tags.** Every mirror page carries (host unit, that unit's generation when its bytes were placed). At every eager step
each selecting row's pages are compared with its host units and their live generations (`Pages.generations`); in a
graphed step each row's new columns, and every column of a row whose host epoch moved (`Pages.host_epoch`). A
mismatched page the row has written before is
refilled from the host (one copy a run of host units, on a copy stream that waits on the compute stream; the group's
first `qsa_index` waits for it), and a step with a refill gives no graph key; a page only this step begins writing
is tagged as it is written. Equal generations mean only the unit's owner wrote it since, and the owner's writes go
through `qsa_index@3`, which writes the mirror too.

**Parking** (partitions). A row whose epoch moved (released, or its columns re-pointed) parks its partition: tags kept,
its hold trimmed to the pages it wrote at the next eager step. A row takes a parked partition whose first page's tag
matches its own (the most matching first), else a free one, else the least recently used parked one (`taken`: its
stale hold returned first). A short
request's admission (a prefill row that samples, ending within the dense limit) returns every parked hold.

**The obligation** (`std.tenants@1`): `need` records the steps it answered, and the group's planner gives them, and
every step with a refill, no graph key.
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np
import torch
from holon.api import RowKind, StateSpec

from holon_std import tenants

from . import stream

MODES = ("auto", "pool")
NONE = np.zeros((0, 2), dtype=np.int64)     # no pages to refill
WINDOW = 8192                       # `qsa.hold_window`'s default: a decoding row's hold grows every this many tokens


def mode(ctx) -> str:
    """`qsa.mirror`: auto (the tenant registry decides the mirror's home) or pool (its own unit-keyed pool)."""
    value = str(ctx.options.get("plugins", {}).get("qsa.mirror", "auto"))
    if value not in MODES:
        raise ValueError(f"qsa.mirror {value!r}: one of {', '.join(MODES)}")
    return value


@dataclasses.dataclass(eq=False)
class _Part:
    """A partition: its pages in hold order, the pages held, its row (None: free or parked), the row's epoch when it
    took it, the pages that row wrote, when it was last used."""

    pages: np.ndarray
    held: int = 0
    row: int | None = None
    epoch: int = 0
    wrote: int = 0
    used: int = 0


@dataclasses.dataclass(eq=False)
class _Row:
    """A selecting row's check state: its host epoch and columns at its last check."""

    epoch: int
    cols: int = 0


class Mirror:
    """One streamed `idx` page group's mirror (a shared object: its main and sub-step planners use it)."""

    def __init__(self, ctx, spec: StateSpec, limit: int, ratio: int, head_dim: int) -> None:
        o = ctx.options
        self.ctx, self.group, self.limit, self.dk = ctx, spec.group, limit, head_dim
        self.spec = spec                                # (its host pool: `ctx.state`, bound by the first step)
        self.page, self.unit, self.layers = spec.shape.tokens_per_unit, spec.shape.unit_bytes, len(spec.layers)
        self.blocks = self.page // ratio                # pooled keys a page
        self.slots, self.cols = o["max_seqs"], -(-o["max_model_len"] // spec.shape.tokens_per_unit)
        self.window = -(-int(o.get("plugins", {}).get("qsa.hold_window", WINDOW)) // self.page)
        name = f"qsa.mirror[{spec.group}]"
        pool = {name: dict(unit_bytes=self.unit, tokens_per_unit=self.page)}
        if mode(ctx) == "pool":                 # the own pool, unit-keyed, whatever a host would decide
            self.tenant = tenants.Tenant(name, self.need, self.unit, 0, 0, pool)
            self.tenant.fallback(ctx)
        else:
            self.tenant = tenants.registry(ctx).register(name, self.need, self.unit, self.slots,
                                                         self.cols * self.unit, pool)
        self.answered: set[int] = set()        # the steps `need` answered (no graph key)
        self.stream = torch.Stream(device=ctx.device) if ctx.device.type != "cpu" else None
        self.counts = dict(grows=0, parks=0, resumes=0, taken=0, returns=0, reused=0, refilled=0)
        self.after_materialize(ctx)

    # -- the home and the core's live arrays
    def after_materialize(self, ctx) -> None:
        """Tags and parked partitions cleared (a materialize replaces the buffers); the home read again."""
        self.home = self.map = self.table = None
        self.built = None                       # the partitions' (row, held) the mirror table was last built from
        self.parts: list[_Part] = []
        self.rows: dict[int, _Row] = {}
        self.tags: np.ndarray | None = None
        self.live = None                        # (host table, generations, epochs): the core's live read-only arrays

    def sync(self) -> bool:
        """Read the home once after a materialize (D2: at the first launch); False before the pools exist."""
        if self.home is not None:
            return True
        if (home := self.tenant.home) is None:
            return False
        pages = len(stream.home_pages(home, self.unit))
        if home[0] == "pool":
            self.map = np.arange(pages, dtype=np.int64)
        else:
            part_pages = home[2]
            if not self.tenant.facts.get("lending"):    # unit-keyed: a page for every host unit, null unit too
                self.map = part_pages
                units = self.ctx.state(self.spec.name, self.spec.layers[0])[1].capacity
                if units > len(part_pages):
                    raise RuntimeError(f"std.mixers.qsa: {self.tenant.name}'s home holds {len(part_pages)} pages, "
                                       f"keyed by {units} host units (unit {len(part_pages)} has none): set "
                                       "qsa.mirror=pool")
            else:
                if (short := min(map(len, part_pages), default=self.cols)) < self.cols:      # (the store's contract)
                    raise RuntimeError(f"std.mixers.qsa: a mirror partition of {self.tenant.name} holds {short} "
                                       f"pages, short of max_model_len's {self.cols}")
                self.parts = [_Part(np.asarray(p, dtype=np.int64)) for p in part_pages]
        self.null = self.ctx.state(self.spec.name, self.spec.layers[0])[1].null
        self.tags = np.full((pages, 2), -1, dtype=np.int64)
        self.home = home
        return True

    def capture(self, pages) -> None:
        """The core's live arrays from a step's Pages (read-only views it updates in place): the host table, the
        units' generations, the rows' host epochs; the epochs of partitions taken before the first capture."""
        self.live = (pages.host_table, pages.generations, pages.host_epoch)
        for p in self.parts:
            if p.row is not None and p.epoch < 0:
                p.epoch = int(pages.host_epoch[p.row])

    @property
    def view(self) -> torch.Tensor:
        """The home's pages [pages, unit] uint8, viewed at each use (no view kept: `stream.home_pages`)."""
        return stream.home_pages(self.home, self.unit)

    def layer(self, index: int) -> torch.Tensor:
        """Layer `index`'s pooled keys on the mirror's pages: [pages, page / ratio, Dk] f32, pages strided."""
        view = self.view
        return view.view(torch.float32).view(len(view), self.layers, self.blocks, self.dk)[:, index]

    # -- the tenant's `need` (partitions only; a host calls it before each launch with the unpadded plan)
    def need(self, plan) -> dict | None:
        if not self.sync() or not self.parts:
            return None
        table, gens, epochs = self.live or (None, None, None)       # (none before the first launch's planning)
        holds: dict[int, int] = {}
        for i, p in enumerate(self.parts):
            if p.row is not None and epochs is not None and int(epochs[p.row]) != p.epoch:
                self._park(i)
        eager = stream.step_kind(plan, self.limit)[1] is None
        if eager and _short_admission(plan, self.limit):
            for i, p in enumerate(self.parts):
                if p.row is None and p.held:
                    holds[i] = self._resize(i, 0)
                    self.counts["returns"] += 1
        end = (plan.start_upper + plan.n_query).astype(np.int64)
        for slot, e, start in zip(plan.slots.tolist(), end.tolist(), plan.start_upper.tolist(), strict=True):
            if slot >= self.slots or e <= self.limit:
                continue
            i = next((j for j, p in enumerate(self.parts) if p.row == slot), None)
            if i is None:
                i = self._take(slot, int(start), table, gens, holds)
                self.parts[i].row, self.parts[i].epoch = slot, -1 if epochs is None else int(epochs[slot])
            p, cols = self.parts[i], self._cols(slot, e)
            p.used, p.wrote = plan.step, max(p.wrote, cols)
            if cols > p.held:                           # (the window never past max_model_len's columns)
                holds[i] = self._resize(i, min(cols + self.window, self.cols))
                self.counts["grows"] += 1
        if eager:                               # parked holds trimmed to what their row wrote
            for i, p in enumerate(self.parts):
                if p.row is None and p.held > p.wrote and i not in holds:
                    holds[i] = self._resize(i, p.wrote)
        if not holds:
            return None
        self.answered = {s for s in self.answered if s > plan.step - 4} | {plan.step}
        return {"hold": {i: n * self.unit for i, n in holds.items()}}

    def _park(self, i: int) -> None:
        self.rows.pop(self.parts[i].row, None)
        self.parts[i].row = None
        self.counts["parks"] += 1

    def _resize(self, i: int, pages: int) -> int:
        """Partition i holds its first `pages` pages from this step; the pages it gives back lose their tags."""
        p = self.parts[i]
        self.tags[p.pages[pages:p.held]] = -1
        p.held, p.wrote = pages, min(p.wrote, pages)
        return pages

    def _take(self, slot: int, start: int, table, gens, holds: dict) -> int:
        """The partition a row passing the dense limit takes (D4): a parked one whose first page matches the row's
        (the most matching pages first), else a free one, else the least recently used parked one."""
        free = [i for i, p in enumerate(self.parts) if p.row is None]
        if not free:
            raise RuntimeError(f"std.mixers.qsa: row {slot} selects with every one of the {len(self.parts)} mirror "
                               f"partitions of {self.group!r} taken (a planner bug: one a row)")
        written = 0 if table is None else self._cols(slot, start)
        units = np.zeros(0, dtype=np.int64) if table is None else table[slot, :written].astype(np.int64)
        now = gens[units].astype(np.int64) if written else units

        def matching(i: int) -> int:
            p = self.parts[i]
            n = min(written, p.held)
            same = (self.tags[p.pages[:n], 0] == units[:n]) & (self.tags[p.pages[:n], 1] == now[:n])
            return int(same.sum()) if n and same[0] else 0
        best = max(free, key=lambda i: (matching(i), self.parts[i].held == 0, -self.parts[i].used))
        if matching(best):
            self.counts["resumes"] += 1
        elif self.parts[best].held:             # another conversation's parked pages: all stale
            holds[best] = self._resize(best, 0)
            self.counts["taken"] += 1
        return best

    # -- the planner's half (`MirrorPlanner.plan_bounds`)
    def check(self, plan, eager: bool) -> np.ndarray:
        """The selecting rows' pages checked against their tags (D4): every row's at an eager step; else only a row's
        whose epoch moved, and its new pages (tagged as written), all of them again once a refill makes the step eager.
        Returns the pages to refill: (host unit, mirror page) pairs."""
        table, gens, epochs = self.live
        rows = [(s, st, st + n) for s, st, n in zip(plan.slots.tolist(), plan.start_upper.tolist(),
                                                     plan.n_query.tolist(), strict=True)
                if s < self.slots and st + n > self.limit]
        found = [self._check(slot, start, end, table, gens, int(epochs[slot]), eager) for slot, start, end in rows]
        if not eager and any(len(f) for f in found):        # a refill: every row checked fully
            found += [self._check(slot, start, end, table, gens, int(epochs[slot]), True) for slot, start, end in rows]
        if not any(len(f) for f in found):
            return NONE
        pairs = np.unique(np.concatenate(found), axis=0)
        self.counts["refilled"] += len(pairs)
        return pairs

    def _check(self, slot: int, start: int, end: int, table, gens, epoch: int, full: bool) -> np.ndarray:
        """Row `slot`'s pages up to `end` against their tags: the pages to refill as (host unit, mirror page)."""
        cols = self._cols(slot, end)
        pages = self.pages_of(slot, cols)
        row = self.rows.get(slot)
        moved = row is None or row.epoch != epoch
        if not (full or moved) and cols <= row.cols:      # a graphed step's unmoved row without new columns
            return NONE
        first = 0 if (full or moved) else row.cols
        col = np.arange(first, cols)
        units = table[slot, first:cols].astype(np.int64)
        mp = pages[first:cols]
        tag = np.stack([units, gens[units].astype(np.int64)], axis=1)
        bad = (self.tags[mp] != tag).any(axis=1)
        fresh = col * self.page >= start                # (pages the step begins: written before they are read)
        self.tags[mp[bad]] = tag[bad]
        self.counts["reused"] += int((~bad & ~fresh).sum()) if moved else 0
        self.rows[slot] = _Row(epoch, cols)
        stale = bad & ~fresh
        return np.stack([units[stale], mp[stale]], axis=1)

    def _cols(self, slot: int, end: int) -> int:
        """Row `slot`'s mirror columns up to position `end`: at most `max_model_len`'s, and none from its first null
        unit on (the module's Columns)."""
        cols = min(-(-end // self.page), self.cols)
        if self.live is None or not cols or self.live[0][slot, cols - 1] != self.null:    # (nulls are a suffix)
            return cols
        return int(np.flatnonzero(self.live[0][slot, :cols] == self.null)[0])

    def pages_of(self, slot: int, cols: int) -> np.ndarray:
        """Row `slot`'s mirror pages of its first `cols` columns (D4's assertions: a selecting row has its pages)."""
        if self.map is not None:
            units = self.live[0][slot, :cols]
            if units.size and int(units.max()) >= len(self.map):
                raise RuntimeError(f"std.mixers.qsa: row {slot}'s host unit {int(units.max())} has no page in the "
                                   f"unit-keyed mirror of {self.group!r} ({len(self.map)} pages)")
            return self.map[units]
        part = next((p for p in self.parts if p.row == slot), None)
        if part is None:
            raise RuntimeError(f"std.mixers.qsa: row {slot} selects without a mirror partition of {self.group!r} "
                               f"({cols} pages of {self.unit} B)")
        if cols > part.held:
            raise RuntimeError(f"std.mixers.qsa: row {slot}'s mirror partition of {self.group!r} holds {part.held} "
                               f"pages ({part.held * self.unit} B), its row reaches {cols}")
        return part.pages[:cols]

    def mirror_table(self, plan) -> torch.Tensor:
        """The mirror table the step's kernels read (partitions: each row's held pages, −1 elsewhere; unit-keyed
        homes over the host table)."""
        if self.table is None:                  # (as wide as the host table: its overflow columns never map)
            shape = (self.slots + 1, self.live[0].shape[1])
            self.table = self.ctx.static(f"std.mixers.qsa.mirror_table[{self.group}]", shape, torch.int32)
            self.table.fill_(-1)
            self.shadow = np.full(shape, -1, dtype=np.int32)
        built = None if self.map is not None else tuple((p.row, p.held) for p in self.parts)
        if built is not None and built == self.built:         # partitions unchanged since the last table
            return self.table
        self.built, want = built, np.full_like(self.shadow, -1)
        if self.map is not None:
            for slot in set(plan.slots.tolist()) - {self.slots}:
                units = self.live[0][slot].astype(np.int64)
                want[slot] = np.where(units < len(self.map), self.map[np.minimum(units, len(self.map) - 1)], -1)
        else:
            for p in self.parts:
                if p.row is not None and p.held > self.cols:     # (`need` never grows a hold past them)
                    raise RuntimeError(f"std.mixers.qsa: row {p.row}'s mirror partition of {self.group!r} holds "
                                       f"{p.held} pages, past max_model_len's {self.cols}")
                if p.row is not None:
                    want[p.row, :p.held] = p.pages[:p.held]
        if (diff := np.flatnonzero(want != self.shadow)).size:
            index, value = stream.upload([diff, want.reshape(-1)[diff]], self.table.device)
            self.table.view(-1).index_copy_(0, index.long(), value)
            self.shadow.reshape(-1)[diff] = want.reshape(-1)[diff]
        return self.table

    def refill(self, pairs: np.ndarray) -> object:
        """The refill's copies (one a run of host units), issued on the copy stream after the compute stream's work so
        far; returns what the group's first `qsa_index` waits for (None on the CPU: copied now)."""
        runs = stream.runs(pairs[:, 0], pairs[:, 1])[:, [1, 0, 2]]        # (mirror page, host unit, units)
        host = self.ctx.state(self.spec.name, self.spec.layers[0])[1]
        src = host.view(torch.uint8, (host.capacity, self.unit))
        view = self.view
        if self.stream is None:
            stream.copy_runs(view, src, runs)
            return None
        main = torch.accelerator.current_stream(view.device)
        self.stream.wait_stream(main)
        with self.stream:
            for page, unit, n in runs.tolist():
                view[page:page + n].copy_(src[unit:unit + n], non_blocking=True)
        event = torch.Event(device=view.device)
        event.record(self.stream)
        return event

    def stats(self) -> dict[str, int]:
        return dict(self.counts)


def _short_admission(plan, limit: int) -> bool:
    """A short request's admission, from the plan alone (D4): a prompt row that samples and ends within the dense
    limit (its one and only prompt step; a long prompt's first chunk does not sample)."""
    if plan.row_kind is None:
        return False
    short = (plan.row_kind == RowKind.PREFILL) & (plan.n_logits > 0) & (plan.start_upper + plan.n_query <= limit)
    return bool(short.any())


def log(mirror: Mirror) -> None:
    home = mirror.home
    kind = "own pool" if home[0] == "pool" else ("arena, unit-keyed" if mirror.map is not None else
                                                 f"arena, {len(mirror.parts)} partitions")
    print(f"holon: std.mixers.qsa mirror {mirror.group!r}: {kind}, {len(mirror.view)} pages of {mirror.unit} B",
          file=sys.stderr, flush=True)
