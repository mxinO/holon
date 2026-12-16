"""The tiered store's side of `std.tenants@1` (docs/dev/v1-arena-tables.md D2, D3, D6): tenants' tables in the expert
arena.

- **Admission** (`admit`, the store's `before_materialize`). The store hosts tenants only where holds never change
  outputs: a device-owned placement policy whose resolve lends a range (`lend_range`), inclusive tiers, the tail lent
  (`moe.ring_lend = tail`), no CPU share (`moe.cpu_plan`), no route transform, one tenant lending S at most.
  Elsewhere it requests every tenant's fallback pools (`Tenant.fallback`: all of them or none). Several tenants hold
  R.
- **Entries.** R and S are made of entries: one slot in each role of a tail-class group (a target group whose first role
  is the tail's class), so an entry holds one expert whole and moves whole (lends, returns, admissions into an empty
  column or a victim's slots, F10's spares). Each partition of an R tenant (a tenant's partitions back to back, tenant
  after tenant), and S, is a block of entries, the entries in round-robin group order; a block's slots of one class are
  a contiguous run, in entry order, the blocks' runs back to back at the top of the class's cache, R's before S's — per
  class [cache | R | S], the tail's class [cache | R | S | tail]. A block's pages (units) are the whole pages of its
  runs, listed in the order a prefix of its entries completes them (pages of the tenant's own unit, counted from the
  arena's base): a hold of n pages takes the entries those pages need.
- **Seed.** The entries' bytes are prepaid in the seed's budget (`_Budget`: each tail-class group's first items cost
  none); the tail keeps the items it holds without tenants (a step lending no S lends as without them), and a
  group's next coldest seeded items fill its entries, the first entries a hold takes left empty on its stack (bottom
  first).
- **A layout that cannot lend** (the startup profile's minimum, a small card) keeps R (unit-keyed) and S in the store's
  own tail, below the passes' buffers, held for its life (`_own_bytes` counts them).
- **Pull** (`pull`, the store's `before_launch`): each tenant's `need(plan)`; a hold's growth and shrinkage as entry
  ranges, applied at the step's first resolve (`apply`: eager steps only — a range a step does not apply raises at its
  commit, the pending-range assertion); a lend of S's first entries, lent by the step's `Lent` in call 0.
- **Apply** (`apply`, in `start_step` after the edits, before `begin`): returns push their entries on their groups'
  stacks (UNHOLD records), then grants evict the experts holding their range of the tail's class (`lend_range`, HOLD)
  and take its empty entries off the stacks (TAKE), every record by slot value; a grant leaving a slot of its range
  mapped sets the errors bit GRANT, raised at the commit naming the tenant, the partition and the bytes.
"""
from __future__ import annotations

import collections
import dataclasses

import numpy as np
import torch

from holon_std import tenants

from .residency import HOLD, TAKE, UNHOLD

GRANT = 16                                    # the store's error bit: a grant left a slot of its range mapped
DEBUG = False                                 # §6's invariants every step (tests; read as a store is made)


@dataclasses.dataclass(eq=False)
class _Block:
    """A partition of an R tenant (`part`), or S (`part` None): entries `first`… `first + n`, its pages of `unit` bytes
    in completion order and the entries each needs (`pages`, `needs`), the end of its first m entries' slots in the
    tail's class (`cut[m]`), the entries it holds."""

    tenant: tenants.Tenant
    part: int | None
    unit: int
    n: int
    first: int = 0
    pages: np.ndarray | None = None
    needs: np.ndarray | None = None
    cut: np.ndarray | None = None
    held: int = 0
    runs: list[tuple[int, int]] = dataclasses.field(default_factory=list)     # its classes' runs, [start, end) bytes

    @property
    def label(self) -> str:
        return f"tenant {self.tenant.name!r} " + ("S" if self.part is None else f"partition {self.part}")

    def entries(self, nbytes: int) -> int:
        """The entries whose pages cover `nbytes` (a prefix of the block)."""
        pages = -(-int(nbytes) // self.unit)
        if pages > len(self.pages):
            raise RuntimeError(f"std.tenants@1: {self.label} asked {nbytes} B, its {len(self.pages)} pages hold "
                               f"{len(self.pages) * self.unit} B")
        return int(self.needs[pages - 1]) if pages > 0 else 0


def _spare_owners(telemetry, g: int, host: np.ndarray, device: np.ndarray) -> np.ndarray:
    """Group g's items a policy's spare owns (F10, `moe_resolve.promote@1`'s `spare`: owner + 1, then its slots), as
    the step left them: unmapped on the device, still mapped on the host there; none under a policy without spares."""
    owned = np.zeros(len(host), dtype=bool)
    if (spare := telemetry.get("spare")) is not None:
        owners = spare[g, :, 0].numpy()
        owned[owners[owners > 0] - 1] = True
    return owned & (device < 0).all(-1) & (host >= 0).all(-1)


def _unit_keyed(t: tenants.Tenant) -> int:
    """Tenant t's unit-keyed R pages (a layout that cannot lend): its partitions' bytes in pages and two more — a
    page of slack and a pool's null unit (`std.tenants@1`: a host pool keyed by them rounds its tokens up)."""
    n = -(-t.parts * t.part_bytes // t.unit_bytes)
    return n + 2 if n else 0


class Tenancy:
    def __init__(self, store, ctx) -> None:
        self.store = store
        self.registry = tenants.registry(ctx)
        self.registry.claim(store)
        self.hosted: list[tenants.Tenant] = []
        self.blocks: list[_Block] = []
        self.groups: list[int] = []            # the tail-class groups (map order)
        self.lending = False                   # the layout holds the entries (else R and S in the own tail)
        self.own = 0                           # R's and S's bytes in a layout's own tail, where it cannot lend
        self.pending: dict[int, tuple[list, list, tuple | None]] = {}    # step -> (returns, grants, lend)
        self.granted: dict[int, list] = {}     # step -> its grants, until its commit
        self.debug = DEBUG                     # §6's invariants every step: each step's holds, until its commit
        self.holds: dict[int, list[int]] = {}
        self.counts = dict.fromkeys(("grants", "returns", "lends"), 0)    # entries granted, returned, lent
        self.admitted = 0                      # the tenants registered by the last `admit`

    # -- before_materialize --------------------------------------------------------------------------------------------
    def admit(self, ctx) -> None:
        """Which tenants the store hosts (the others' fallback pools requested), each block's entries, the own tail's
        bytes."""
        s = self.store
        self.hosted, self.blocks, self.own, self.lending = [], [], 0, False
        self.admitted = len(self.registry.tenants)
        if not self.registry.tenants:
            return
        why = self._refused()
        lender = next((t for t in self.registry.tenants if t.lend_bytes), None)
        if why is None:
            self.groups = [g for g in range(s.borrowing_groups) if s.class_table[g, 0] == s.tail[0]]
            classes = list(s.classes.values())
            self._widths = [sum(classes[k].unit_bytes for k in s.class_table[g]) for g in self.groups]
            self._classes = len({int(k) for g in self.groups for k in s.class_table[g]})
            # each tenant's partitions, then S (one lender's): entries round-robin over the groups, block after block
            for owner, part, unit, nbytes in [(t, p, t.unit_bytes, t.part_bytes) for t in self.registry.tenants
                                              for p in range(t.parts)] + \
                    [(lender, None, lender.lend_unit, lender.lend_bytes)] * (lender is not None):
                first = sum(b.n for b in self.blocks)
                self.blocks.append(_Block(owner, part, unit, self._entries(nbytes, unit, first), first))
            if max(self.prepaid().values(), default=0) > s.items:
                why = f"a layer's entries pass its {s.items} experts (R and S too large for this model)"
        for t in self.registry.tenants:
            if why:                             # (all of them or none)
                t.fallback(ctx)
                t.facts = {"refused": why}
                print(f"holon: {s.name}: tenant {t.name} served from its own pools ({why})")
            else:
                t.home = None
                self.hosted.append(t)
        if why is not None:
            self.blocks = []
        for t in self.hosted:                  # unit-keyed R and all of S, a page of slack each for its alignment
            self.own += (_unit_keyed(t) + 1) * t.unit_bytes * bool(_unit_keyed(t))
            self.own += (-(-t.lend_bytes // t.lend_unit) + 1) * t.lend_unit if t.lend_bytes else 0
        self.own = -(-self.own // s._align) * s._align

    def _refused(self) -> str | None:
        """Why the store cannot host tenants (D2's preconditions), or None."""
        s, opts = self.store, self.store.ctx.options.get("plugins", {})
        cpu = any(int(x) for x in str(opts.get("moe.cpu_plan", "")).replace(",", " ").split())
        lenders = [t.name for t in self.registry.tenants if t.lend_bytes]
        for ok, why in ((len(lenders) < 2, f"tenants {lenders} each lend S: a store lends it to one"),
                        (s.policy.device_owned and callable(getattr(s.resolvers[0].resolve, "lend_range", None)),
                         f"the placement policy {s.policy_ref} lends no range on the device (lend_range)"),
                        (not s.exclusive, "RAM holds a share of the experts (exclusive tiers)"),
                        (s.tail is not None, "no tail is lent (moe.ring_lend = tail, moe.ring_tokens)"),
                        (not cpu, "the CPU computes a share (moe.cpu_plan)"),
                        (not opts.get("moe.route_transform"), "a route transform drops routes")):
            if not ok:
                return why
        return None

    def _entries(self, nbytes: int, unit: int, first: int) -> int:
        """A block's entries from entry `first` on (entry e: group e mod G's): the fewest whose bytes, less two pages a
        class run (its ends' partial pages), hold `nbytes`."""
        if nbytes <= 0:
            return 0
        need, w = nbytes + 2 * self._classes * unit, self._widths
        n, have = need // sum(w) * len(w), need // sum(w) * sum(w)
        while have < need:
            have, n = have + w[(first + n) % len(w)], n + 1
        return n

    def prepaid(self) -> dict[int, int]:
        """Per tail-class group: its entries (their bytes prepaid in the seed's budget)."""
        entries, out = sum(b.n for b in self.blocks), dict.fromkeys(self.groups, 0)
        for k, g in enumerate(self.groups):
            out[g] = entries // len(self.groups) + (k < entries % len(self.groups))
        return out

    @property
    def nbytes(self) -> int:
        """The entries' bytes (a layout that lends)."""
        return sum(n * w for n, w in zip(self.prepaid().values(), self._widths, strict=True)) if self.blocks else 0

    # -- after_materialize ---------------------------------------------------------------------------------------------
    def layout(self, seed: list[tuple[int, int]], free: dict[str, list[int]]) -> dict[tuple[int, int], int]:
        """The entries' slots at the top of each class's cache (below the tail); `free` left each class's other cache
        slots (popped lowest first, in `seed`'s order). Returns the seeded items the entries hold: (group, item) ->
        entry."""
        s = self.store
        classes, names = list(s.classes.values()), list(s.classes)
        tail, n_tail = s.tail
        at, tops = {}, {}
        for k, c in enumerate(classes):
            high = n_tail if k == tail else 0
            top = tops[k] = c.size - high
            at[k] = top - self.class_slots(k)
            free[c.name] = list(range(c.size - 1, top - 1, -1)) + list(range(at[k] - 1, c.null + c.staging - 1, -1))
        entries, roles = sum(b.n for b in self.blocks), s.roles
        slots, group = np.zeros((entries, roles), dtype=np.int64), np.zeros(entries, dtype=np.int64)
        s_ends, s_tops = [c.size for c in classes], [c.size for c in classes]
        for b in self.blocks:
            runs: dict[int, tuple[int, list[int]]] = {}
            if b.part is None:              # S: the last block, up to its classes' tops
                for k in at:
                    if any(k in s.class_table[g] for g in self.groups):
                        s_ends[k], s_tops[k] = at[k], tops[k]
            for j in range(b.n):
                g = self.groups[(b.first + j) % len(self.groups)]
                group[b.first + j] = g
                for r in range(roles):
                    k = int(s.class_table[g, r])
                    slots[b.first + j, r] = at[k]
                    runs.setdefault(k, (at[k], []))[1].append(j)
                    at[k] += 1
            self._pages(b, runs, classes)
            b.held = 0
        self.slots, self.group = slots, group
        self.entry_slots = torch.from_numpy(slots.astype(np.int32)).to(s.ctx.device)
        self.entry_group = torch.from_numpy(group).to(s.ctx.device)
        s.s_ends, s.s_tops = (torch.tensor(x, device=s.ctx.device) for x in (s_ends, s_tops))
        # The tail keeps the items it holds without tenants (the last `n_tail` seeded of its class: a step lending no
        # S lends as without them); each group's entries, in the order holds take them (a block's first entries
        # first), hold its next coldest seeded items in their last ones; the rest stay empty, on its stack (the first
        # taken at the bottom)
        order = sorted(range(entries), key=lambda e: (e - self._block(e).first, e))
        seeded: dict[int, list[int]] = {g: [] for g in self.groups}
        for g, i in seed:
            if g in seeded:
                seeded[g].append(i)
        kept, n = set(), n_tail
        for g, i in reversed(seed):             # (the tail's slots, popped last)
            if n <= 0:
                break
            if m := int((s.class_table[g] == tail).sum()):
                kept.add((g, i))
                n -= m
        placed, self._empties = {}, {}
        for g in self.groups:
            mine = [e for e in order if group[e] == g]
            cold = sorted(seeded[g][::-1], key=lambda i: (g, i) in kept)[:len(mine)]        # (stable: coldest first)
            k = len(mine) - len(cold)
            self._empties[g] = mine[:k]
            placed |= {(g, i): e for i, e in zip(cold, mine[k:], strict=True)}
        self._log_layout(classes, names)
        return placed

    def class_slots(self, k: int) -> int:
        """Class k's entry slots."""
        prepaid = self.prepaid()
        return sum(n * int((self.store.class_table[g] == k).sum()) for g, n in prepaid.items())

    def _block(self, e: int) -> _Block:
        return next(b for b in self.blocks if b.first <= e < b.first + b.n)

    def _pages(self, b: _Block, runs: dict[int, tuple[int, list[int]]], classes: list) -> None:
        """Block b's pages: the whole pages of each class's run, by the entries they need, then class, then page."""
        pages, needs, t, b.runs = [], [], self.store.tail[0], []
        for k, (lo, ents) in sorted(runs.items()):
            c, ents = classes[k], np.asarray(ents)
            start, end = c.at + lo * c.unit_bytes, c.at + (lo + len(ents)) * c.unit_bytes
            b.runs.append((start, end))
            p = np.arange(-(-start // b.unit), end // b.unit)
            pages.append(p)
            needs.append(ents[((p + 1) * b.unit - 1 - start) // c.unit_bytes] + 1)
            if k == t:
                b.cut = lo + np.searchsorted(ents, np.arange(b.n + 1))
        pages, needs = np.concatenate(pages), np.concatenate(needs)
        order = np.lexsort((pages, needs))
        b.pages, b.needs = pages[order], needs[order]
        want = b.tenant.part_bytes if b.part is not None else b.tenant.lend_bytes
        if len(b.pages) * b.unit < want:
            raise RuntimeError(f"{self.store.name}: {b.label}: {len(b.pages)} pages of {b.unit} B for {want} B")

    def _log_layout(self, classes: list, names: list[str]) -> None:
        """Each class's runs: its arena, each tenant's R and S, in MiB."""
        s, runs = self.store, collections.defaultdict(collections.Counter)      # class -> run -> bytes
        for b in self.blocks:
            for e in range(b.first, b.first + b.n):
                for k in s.class_table[self.group[e]]:
                    runs[int(k)]["S" if b.part is None else f"R {b.tenant.name}"] += classes[int(k)].unit_bytes
        print(f"holon: {s.name}: tenants {', '.join(t.name for t in self.hosted)} in the arena: " + "; ".join(
            f"{names[k]} {classes[k].size * classes[k].unit_bytes / 2**20:.1f} MiB, " +
            ", ".join(f"{run} {n / 2**20:.1f} MiB" for run, n in runs[k].items()) for k in sorted(runs)))

    def seeded(self, own: int) -> None:
        """After the seed (the map and stacks zeroed): the empty entries on their stacks, each tenant's home (`own`:
        the own tail's first byte, where the layout cannot lend)."""
        s = self.store
        self.pending.clear()
        self.granted.clear()
        base = s.arena.view(torch.uint8, (s.arena.capacity * s.granule,))
        if not self.lending:
            self._own_homes(base, own)
            return
        for g, mine in self._empties.items():
            if mine:
                s.empty[g, :, :len(mine)] = self.entry_slots[mine].t()
                s.n_empty[g] = len(mine)
                s.residency.empty[g] = [self.slots[e].astype(np.int32) for e in mine]
        names = list(s.classes)
        for t in self.hosted:
            parts = [b.pages for b in self.blocks if b.tenant is t and b.part is not None]
            lent = next((b.pages for b in self.blocks if b.tenant is t and b.part is None), np.zeros(0, np.int64))
            t.home = ("arena", base, parts, lent)
            t.facts = {"tail": names[s.tail[0]], "lending": True, "pages": [len(p) for p in parts],
                       "s_units": len(lent)}
        self._disjoint()

    def _disjoint(self) -> None:
        """R's and S's ranges (§6): every block's pages within its own runs, no two blocks' runs overlapping."""
        s = self.store
        spans = sorted((lo, hi, i) for i, b in enumerate(self.blocks) for lo, hi in b.runs)
        for (_, hi, i), (lo, _, j) in zip(spans, spans[1:], strict=False):
            if lo < hi:
                raise RuntimeError(f"{s.name}: {self.blocks[i].label} and {self.blocks[j].label} overlap at byte {lo}")
        for b in self.blocks:
            lo, hi = np.array(sorted(b.runs)).T
            at = b.pages * b.unit
            run = np.searchsorted(lo, at, side="right") - 1
            if (run < 0).any() or (at + b.unit > hi[run]).any():
                raise RuntimeError(f"{s.name}: {b.label}'s pages leave its runs")

    def _own_homes(self, base: torch.Tensor, at: int) -> None:
        """A layout that cannot lend: R unit-keyed and S whole from the own tail's first byte `at`, held for its
        life."""
        for t in self.hosted:
            pages = np.zeros(0, dtype=np.int64)
            if n := _unit_keyed(t):
                pages = np.arange(-(-at // t.unit_bytes), -(-at // t.unit_bytes) + n, dtype=np.int64)
                at += (n + 1) * t.unit_bytes
            units = np.zeros(0, dtype=np.int64)
            if t.lend_bytes:
                n = -(-t.lend_bytes // t.lend_unit)
                units = np.arange(-(-at // t.lend_unit), -(-at // t.lend_unit) + n, dtype=np.int64)
                at += (n + 1) * t.lend_unit
            t.home = ("arena", base, pages, units)
            t.facts = {"lending": False, "pages": len(pages), "s_units": len(units)}

    # -- before_launch -------------------------------------------------------------------------------------------------
    def pull(self, step) -> tuple[int, int, int] | None:
        """Each tenant's need for the step: its holds' growth and shrinkage pending for the step's first resolve; the
        range of the tail's class S's lent entries hold, for the step's `Lent` (None: no lend)."""
        if len(self.registry.tenants) != self.admitted:
            late = [t.name for t in self.registry.tenants[self.admitted:]]
            raise RuntimeError(f"{self.store.name}: tenants {late} registered after the store sized its arena "
                               "(register at build time)")
        if not self.lending:
            return None
        returns, grants, lend = [], [], None
        for t in self.hosted:
            answer = t.need(step) or {}
            for part, nbytes in (answer.get("hold") or {}).items():
                b = next((b for b in self.blocks if b.tenant is t and b.part == part), None)
                if b is None:
                    raise RuntimeError(f"std.tenants@1: tenant {t.name!r} holds partition {part!r}, which it has not")
                m = b.entries(nbytes)
                if m != b.held:
                    (returns if m < b.held else grants).append((b, min(m, b.held), max(m, b.held)))
                b.held = m
            if nbytes := answer.get("lend"):
                b = next(b for b in self.blocks if b.tenant is t and b.part is None)
                if m := b.entries(nbytes):
                    lend = (self.store.tail[0], int(b.cut[0]), int(b.cut[m]))
                    self.counts["lends"] += m
        if returns or grants or lend:
            self.pending[step.step] = (returns, grants, lend)
        if self.debug:
            self.holds[step.step] = [b.held for b in self.blocks]
        return lend

    # -- start_step ----------------------------------------------------------------------------------------------------
    def apply(self, step: int) -> None:
        """The step's returns, then its grants (eager steps: the graphs' captures, at a materialize's start, find
        none pending — `seeded` clears them —, and a replay runs no Python: its pending ranges raise at its commit)."""
        if step not in self.pending:
            return
        returns, grants, _ = self.pending.pop(step)
        for b, lo, hi in returns:
            self._return(b.first + lo, b.first + hi)
            self.counts["returns"] += hi - lo
        for b, lo, hi in grants:
            self._grant(int(b.cut[lo]), int(b.cut[hi]))
            self.counts["grants"] += hi - lo
        if grants:
            self.granted[step] = grants

    def _return(self, first: int, end: int) -> None:
        """Entries first… end back on their groups' stacks, in order."""
        s = self.store
        e = torch.arange(first, end, device=s.empty.device)
        g, slots = self.entry_group[e], self.entry_slots[e]
        mine = g[None] == torch.arange(len(s.n_empty), device=e.device)[:, None]            # [G, n]
        at = (s.n_empty[:, None] + mine.cumsum(1) - 1).gather(0, g[None])[0]
        s.empty[g, :, at] = slots
        s.n_empty += mine.sum(1).int()
        s.record(mine, UNHOLD, slots[:, 0].expand(len(mine), -1))

    def _grant(self, lo: int, hi: int) -> None:
        """The tail's class's slots [lo, hi), entries of R: their experts evicted whole, their empty entries taken off
        the stacks; GRANT where a slot of the range is still mapped."""
        s = self.store
        res, classes, t = s.residency.device, s._class_index, s.tail[0]
        picked = s.resolvers[0].resolve.lend_range(t, lo, hi, res, classes, s.limits, **s.state)
        groups, items = picked.shape
        s.record(picked, HOLD, torch.arange(items, device=res.device).expand(groups, items))
        res.masked_fill_(picked[..., None], -1)
        first, live = s.empty[:, 0], torch.arange(items, device=res.device) < s.n_empty[:, None]
        take = live & (first >= lo) & (first < hi) & (classes[:, :1] == t)
        s.record(take, TAKE, first)
        keep = live & ~take
        at = torch.where(keep, keep.cumsum(1) - 1, items)[:, None, :].expand_as(s.empty)
        stacks = torch.cat([s.empty, s.empty[..., :1]], 2)
        s.empty.copy_(stacks.scatter_(2, at, s.empty)[..., :items])
        s.n_empty.copy_(keep.sum(1))
        mapped = ((res >= lo) & (res < hi) & (classes == t)[:, None, :]).any()
        s.errors.bitwise_or_(mapped.int() * GRANT)

    # -- after_commit --------------------------------------------------------------------------------------------------
    def commit(self, step: int, errors: int) -> None:
        """D3's assertions at the step's commit: its pending ranges applied, its grants clean."""
        grants = self.granted.pop(step, [])
        if step in self.pending:
            returns, grows, lend = self.pending.pop(step)
            raise RuntimeError(f"{self.store.name}: step {step} launched with pending tenant ranges it never applied "
                               f"(a graphed step: a tenant whose need answered gave it a graph key) — returns "
                               f"{[(b.label, lo, hi) for b, lo, hi in returns]}, grants "
                               f"{[(b.label, lo, hi) for b, lo, hi in grows]}, S lent {lend}")
        if errors & GRANT:
            raise RuntimeError(f"{self.store.name}: step {step}: a grant left an expert mapped in its range: " +
                               ", ".join(f"{b.label}, entries {lo}…{hi} ({self._bytes(b, lo, hi)} B)"
                                         for b, lo, hi in grants))

    def _bytes(self, b: _Block, lo: int, hi: int) -> int:
        classes = list(self.store.classes.values())
        return int(sum(classes[int(k)].unit_bytes for e in range(b.first + lo, b.first + hi)
                       for k in self.store.class_table[self.group[e]]))

    # -- §6's invariants (`debug`) -------------------------------------------------------------------------------------
    def check(self, step: int, telemetry) -> None:
        """After a commit: the host mirror is the step's device map and stacks; every entry is held, on its group's
        stack or mapped whole by one of its group's experts — one of them —; the held ones are the blocks' holds; no
        expert maps a slot of an entry it does not hold whole."""
        holds = self.holds.pop(step, None)
        if not self.lending or holds is None:
            return
        s = self.store
        mirror, held_by = s.residency, {}
        empty, n_empty = telemetry["empty"].numpy(), telemetry["n_empty"].numpy()
        for g in range(len(n_empty)):
            host, device = mirror.host[g], telemetry["map"][g].numpy()
            spare = _spare_owners(telemetry, g, host, device)
            if not (np.array_equal(host[~spare], device[~spare]) and len(mirror.empty[g]) == n_empty[g]
                    and all((x == empty[g, :, j]).all() for j, x in enumerate(mirror.empty[g]))):
                raise RuntimeError(f"{s.name}: step {step}: group {g}'s host mirror is not its device map and stack "
                                   f"({len(mirror.empty[g])} entries stacked, the device's {n_empty[g]})")
        for b, n in zip(self.blocks, holds, strict=True):          # (every tenant's partitions)
            for e in range(b.first, b.first + n):
                key = (int(self.group[e]), tuple(self.slots[e]))
                if key in held_by:
                    raise RuntimeError(f"{s.name}: entry {e} in {held_by[key].label} and {b.label}")
                held_by[key] = b
        for g in self.groups:
            mine = {tuple(self.slots[e]) for e in np.flatnonzero(self.group == g)}
            stacked = [tuple(x) for x in mirror.empty[g]]
            held = [tuple(x) for x in mirror.held[g].values()]
            mapped = [tuple(x) for x in mirror.host[g] if (x >= 0).all()]
            for entry in mine:
                states = stacked.count(entry) + held.count(entry) + mapped.count(entry)
                if states != 1:
                    raise RuntimeError(f"{s.name}: group {g}'s entry {entry}: {stacked.count(entry)} on its stack, "
                                       f"{held.count(entry)} held, {mapped.count(entry)} mapped (one of them)")
            want = {x for (h, x) in held_by if h == g}
            if set(held) != want or len(held) != len(want):
                raise RuntimeError(f"{s.name}: group {g} holds {sorted(held)}, its partitions' holds {sorted(want)}")
        entry_slots = {(int(k), int(x)) for e in range(len(self.slots)) for k, x in
                       zip(s.class_table[self.group[e]], self.slots[e], strict=True)}
        whole = {(g, tuple(self.slots[e])) for e in range(len(self.slots)) for g in [int(self.group[e])]}
        for g in range(len(mirror.host)):
            for x in mirror.host[g]:
                inside = [(int(k), int(v)) in entry_slots for k, v in zip(s.class_table[g], x, strict=True)]
                if any(inside) and (g, tuple(x)) not in whole:
                    raise RuntimeError(f"{s.name}: group {g}'s expert maps {tuple(x)}, part of an entry")

    def check_lent(self, lent, held: torch.Tensor) -> None:
        """In a borrowing step's `begin`, after its pool: no round's pick (k ≥ 1) has a slot the step may not lend
        (S's range, past `end`: D6's term); each class's held count is the slots its pool holds, and no held entry's
        slot (nor, lending S, an S slot) is among them."""
        s = self.store
        n = s.borrowing_groups
        slots = s.lent_slots[:n]
        bad = ((s.lent_call[:n] >= 1)[..., None] & ~lent.lendable(slots, s._class_index[:n][:, None, :])).cpu().numpy()
        if len(where := np.argwhere(bad)):
            g, e, r = where[0]
            raise RuntimeError(f"{s.name}: step {s._step}: a round lent layer {g}'s expert {e} from slot "
                               f"{int(slots[g, e, r])}, one its class does not lend (S's, or past its end)")
        pool = s.pool[:, :-1].cpu().numpy()
        if not np.array_equal(held.cpu().numpy(), (pool >= 0).sum(1)):
            raise RuntimeError(f"{s.name}: a step counts {held.tolist()} lent slots a class, its pool holds "
                               f"{(pool >= 0).sum(1).tolist()}")
        if not self.lending:
            return
        bad: set[tuple[int, int]] = set()
        for b in self.blocks:
            for e in range(b.first, b.first + (b.n if b.part is None and lent.lends else b.held)):
                bad |= {(int(k), int(x)) for k, x in zip(s.class_table[self.group[e]], self.slots[e], strict=True)}
        for k in range(len(pool)):
            if any((k, int(x)) in bad for x in pool[k][pool[k] >= 0]):
                raise RuntimeError(f"{s.name}: class {list(s.classes)[k]}'s pool holds a held or lent tenant slot")
