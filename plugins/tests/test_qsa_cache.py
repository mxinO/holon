"""`qsa_cache@1` (docs/dev/v1-long-context.md D5, D6; acceptance 1(c)): the CPU provider (std.mixers.qsa's oracle,
asserting the map invariant after every call) and `kernels.qsa_triton`'s cache (`cache.py`) against it.

`Sim` drives instances in lockstep as streamed QSA would: requests come and go in rows (an epoch bump with new host
units, some sharing another row's prefix), cache-path steps (`prepare` over every layer with `ahead` pre-claims, the KV
writes to the host mirrored into prepare's units, a dense or sparse selection with graph padding rows on the padding
slot, `resolve`, an accept length), staged steps (`stage` of each row's earlier blocks, the chunk's writes mirrored into
staging, `seed`, some rows not prompts), column swaps and promotes into place (epoch bumps over changed bytes). After
every call it checks the contract on the oracle's state: the map invariant; every current slot holds its host unit's
bytes at the row's positions; `resolve`'s entries current with their bytes and its dense table's rows the map's;
`prepare`'s units for every token whose block was current or opens; `step_meta`'s outputs (each step's and staged
step's, a zero-length row and a −1 tail in each; its units `prepare`'s); `seed`'s window current; `stage`'s staging
bytes. A second instance (Triton) is compared to
it bitwise after every call: maps, tags, stamps, clocks, cache bytes, mirror units, staging.

Cases (1(c)): random sequences at D5's minimum C (so victims are reused under full-cache pressure); reverse-seeded,
bumped, then a dense resolve (every entry an epoch miss, re-read in place); a stage stamping more than G slots, then a
seed; `prepare` at a block boundary (no copy, then an all-hit resolve); the hand's next victim a slot the call hands out
or keeps, for `prepare`, `resolve` and `seed`; a row at the last position with lookahead. Planted faults must fail: a
resolve that skips the epoch check (a stale read), an epoch miss taking a new victim (two tagged slots for one (row,
block)), a claim that can evict a slot stamped by the same call. GPU: the Triton cache at the test's shapes and at
Qwen4's (4,352-byte units, width 513, C past three 1,024-slot windows, the sorted and the scanned miss orders, folded
and launched copies, multi-CTA `resolve` and `step_meta` calls), and `prepare`, `step_meta` and `resolve` replayed from
one CUDA graph.
"""
from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest
import torch
from holon.core.build import BuildContext
from holon.core.plugins import PluginSet, discover
from holon_std.mixers.qsa import kernels as qk
from holon_std.mixers.qsa import reference as ref
from holon_testing.ref_kernels import kernels as cpu

RATIO = 4
STATE = ("maps", "tags", "stamps", "clock", "cache")     # what a call changes
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@dataclasses.dataclass(frozen=True)
class Dims:
    layers: int
    rows: int              # table rows, the padding slot (the last) included
    columns: int           # MB: blocks a row
    width: int             # a selection's width (budget / ratio + 1)
    unit_bytes: int
    max_step: int          # a staged step's most tokens
    max_rows: int          # a cache-path step's most rows
    verify: int            # its most tokens a row
    prefix: int = 16       # tokens a shared prefix block

    @property
    def reserve(self) -> int:                      # G: the most distinct blocks a resolve names
        return self.max_rows * self.verify * self.width

    @property
    def capacity(self) -> int:                     # D5's minimum C
        return self.reserve + self.max_step // RATIO + 2


SMALL = Dims(layers=2, rows=7, columns=64, width=9, unit_bytes=64, max_step=40, max_rows=6, verify=3)
WIDE = Dims(layers=1, rows=4, columns=64, width=9, unit_bytes=64, max_step=400, max_rows=1, verify=1)   # C − G ≫ G
QWEN4 = Dims(layers=2, rows=5, columns=1024, width=513, unit_bytes=4352, max_step=1024, max_rows=2, verify=3, prefix=64)


@functools.cache
def _plugins():
    return PluginSet(discover())


def provider(dims: Dims):
    """The CPU provider through the registry."""
    facts = dict(layers=dims.layers, capacity=dims.capacity, unit_bytes=dims.unit_bytes, ratio=RATIO,
                 reserve=dims.reserve)
    ctx = BuildContext(_plugins(), torch.device("cpu"), options={"kernels": {"qsa_cache": "testing.ref_kernels"}})
    return ctx.select_kernel(qk.CACHE, site="test", **facts).impl(ctx, **facts), torch.device("cpu")


def triton_cache(dims: Dims):
    from holon_plugins.kernels.qsa_triton.cache import QsaCache
    ctx = BuildContext(_plugins(), torch.device("cuda"))
    return QsaCache(ctx, layers=dims.layers, capacity=dims.capacity, unit_bytes=dims.unit_bytes, ratio=RATIO,
                    reserve=dims.reserve), torch.device("cuda")


class Sim:
    """Instances driven in lockstep (module docstring); the last is the checked one (an oracle on the CPU)."""

    def __init__(self, dims: Dims, impls, seed: int = 0) -> None:
        d = self.d = dims
        self.rng = np.random.default_rng(seed)
        self.tok = d.unit_bytes // RATIO                            # a token's bytes in the test's units
        self.pad = d.rows - 1
        self.n_units = d.rows * d.columns * 3 + 1
        self.null = self.n_units - 1
        self.host = torch.randint(0, 256, (d.layers, self.n_units, d.unit_bytes), dtype=torch.uint8,
                                  generator=torch.Generator().manual_seed(seed))
        self.table = torch.full((d.rows, d.columns), self.null, dtype=torch.int32)
        self.epoch = torch.zeros(d.rows, dtype=torch.int32)
        self.stable = torch.arange(d.rows * d.columns, dtype=torch.int32).view(d.rows, d.columns)
        self.lens = dict.fromkeys(range(self.pad), 0)
        self.active = set()                              # rows holding a request
        self.impls = []
        for inst, dev in impls:
            cache = torch.zeros(d.layers, d.capacity, d.unit_bytes, dtype=torch.uint8, device=dev)
            st = qk.cache_state(cache, self.host.to(dev), self.table.to(dev), self.epoch.to(dev))
            self.impls.append((inst, st, torch.zeros(d.rows * d.columns, d.unit_bytes, dtype=torch.uint8, device=dev)))

    @property
    def st(self):                                    # the checked state
        return self.impls[-1][1]

    # -- the sim's own state, mirrored into every instance's
    def _sync(self) -> None:
        for _, st, _ in self.impls:
            st.table.copy_(self.table)
            st.epoch.copy_(self.epoch)

    def _host(self, layer, unit, lo, hi, data) -> None:
        self.host[layer, unit, lo:hi] = data
        for _, st, _ in self.impls:
            st.host[layer, unit, lo:hi] = data.to(st.host.device)

    def _fresh_units(self, n: int) -> np.ndarray:
        used = set(self.table.flatten().tolist())
        free = np.array([u for u in range(self.null) if u not in used])
        return self.rng.choice(free, n, replace=False)

    def new_request(self, r: int, prefix: bool | None = None, tokens: int | None = None) -> None:
        """Slot r's next request (its epoch bumped): new host units of fresh bytes, or a prefix of another row's
        (`tokens` of it, else a random number of prefix blocks; `prefix` None: at random)."""
        d = self.d
        self.epoch[r] += 1
        donors = [x for x in range(self.pad) if x != r and self.lens[x] >= (tokens or d.prefix)]
        k = 0
        if donors and (prefix or prefix is None and self.rng.random() < 0.5):
            x = int(self.rng.choice(donors))
            k = tokens or d.prefix * int(self.rng.integers(1, self.lens[x] // d.prefix + 1))
            self.table[r, :k // RATIO] = self.table[x, :k // RATIO]
        units = self._fresh_units(d.columns - k // RATIO)
        self.table[r, k // RATIO:] = torch.from_numpy(units.astype(np.int32))
        for lay in range(d.layers):
            for u in units[: 4]:          # (bytes past a row's length are never compared: a few fresh are enough)
                self._host(lay, int(u), 0, d.unit_bytes, self._bytes(d.unit_bytes))
        self.lens[r] = k
        self.active.add(r)
        self._sync()

    def swap(self, r: int) -> None:
        """A publish swap: some of row r's complete columns re-pointed to other units holding the same bytes."""
        cols = self.rng.choice(self.lens[r] // RATIO, min(3, self.lens[r] // RATIO), replace=False)
        for c, u in zip(cols, self._fresh_units(len(cols)), strict=True):
            for lay in range(self.d.layers):
                self._host(lay, int(u), 0, self.d.unit_bytes, self.host[lay, int(self.table[r, c])].clone())
            self.table[r, c] = int(u)
        self.epoch[r] += 1
        self._sync()

    def promote(self, r: int) -> None:
        """A promote into place: bytes loaded over the row's own units (other bytes here), its epoch bumped."""
        counts = np.bincount(self.table.flatten().numpy(), minlength=self.n_units)
        for c in range(-(-self.lens[r] // RATIO)):
            u = int(self.table[r, c])
            if counts[u] == 1:
                for lay in range(self.d.layers):
                    self._host(lay, u, 0, self.d.unit_bytes, self._bytes(self.d.unit_bytes))
        self.epoch[r] += 1
        self._sync()

    def _bytes(self, n: int) -> torch.Tensor:
        return torch.from_numpy(self.rng.integers(0, 256, n, dtype=np.uint8))

    # -- calls, in lockstep
    def call(self, method: str, *args, layer: int | None = None, outs=()) -> None:
        """`method` on every instance (args moved to its device; `outs`: indices of per-instance output args, given as
        the CPU initial value), then the instances compared bitwise."""
        results = []
        for inst, st, staging in self.impls:
            dev = st.maps.device
            moved = [staging if a is STAGING else a.to(dev).clone() if isinstance(a, torch.Tensor) else a
                     for a in args]
            head = (st,) if layer is None else (st, layer)
            getattr(inst, method)(*head, *moved)
            results.append([moved[i] for i in outs])
        ref.check_map_invariant(self.impls[0][1])
        for (_, st, staging), res in zip(self.impls[:-1], results[:-1], strict=True):
            for name, a, b in zip(STATE, st[:5], self.st[:5], strict=True):
                assert torch.equal(a.cpu(), b), f"{method}: {name} differ"
            assert torch.equal(staging.cpu(), self.impls[-1][2]), f"{method}: staging differs"
            for a, b in zip(res, results[-1], strict=True):
                assert torch.equal(a.cpu(), b), f"{method}: outputs differ"
        return results[-1]

    def mirror(self, layer, units, seq, pos, data) -> None:
        """The forward's KV writes: each token's bytes into its host unit, and into its mirror on every instance: the
        cache slot `units` gives (the instances' units are equal: compared in `call`), or with `units` None staging
        through `stable`."""
        for t, (r, p) in enumerate(zip(seq.tolist(), pos.tolist(), strict=True)):
            lo = p % RATIO * self.tok
            self._host(layer, int(self.table[r, p // RATIO]), lo, lo + self.tok, data[t])
            for _, st, staging in self.impls:
                if units is None:
                    staging[int(self.stable[r, p // RATIO]), lo:lo + self.tok] = data[t].to(staging.device)
                elif int(units[layer, t]) >= 0:
                    st.cache[layer, int(units[layer, t]), lo:lo + self.tok] = data[t].to(st.cache.device)

    # -- the contract's checks, on the checked state
    def current(self, layer: int, r: int, b: int) -> bool:
        return ref.QsaCache._find(_np(self.st), layer, r, b)[1] == ref.CURRENT

    def coherent(self, layer: int, lens) -> None:
        """Every current slot of a real row holds its host unit's bytes at the row's positions below `lens`."""
        st = self.st
        for s in range(self.d.capacity):
            r, b, e = st.tags[layer, :, s].tolist()
            if 0 <= r < self.pad and e == int(self.epoch[r]) and int(st.maps[layer, r, b]) == s:
                n = min(RATIO, lens[r] - RATIO * b) * self.tok
                if n > 0:
                    assert torch.equal(st.cache[layer, s, :n], self.host[layer, int(self.table[r, b]), :n]), \
                        f"slot {s} ({r}, {b}) stale"

    def step_meta(self, slots: list[int], n_query: list[int], pos: torch.Tensor, blocks: bool, units: bool) -> list:
        """`step_meta` on every instance over rows `slots` of `n_query` tokens at `pos` (a zero-length row put in at
        random, two tokens past the last row: the −1 tail), compared bitwise; the oracle's checked against the
        contract, its state-free outputs also computed without a state. The oracle's outputs, the tail cut."""
        d, tail, page = self.d, 2, 16
        at = int(self.rng.integers(len(slots) + 1))
        slots, n_query = [*slots[:at], self.pad, *slots[at:]], [*n_query[:at], 0, *n_query[at:]]
        pos = torch.cat([pos, torch.arange(tail)])
        n = len(pos)
        args = (torch.tensor(slots), torch.tensor([0, *np.cumsum(n_query)]), pos,
                torch.from_numpy(self.rng.integers(-40, 4000, n)), page)

        def run(inst, st, dev):
            out = qk.StepMeta(torch.full((n,), -9, dtype=torch.int32, device=dev),
                              *(torch.full((n,), -9, device=dev) for _ in range(2)),
                              torch.full((n, d.width), -9, dtype=torch.int32, device=dev) if blocks else None,
                              torch.full((d.layers, n), -9, dtype=torch.int32, device=dev) if units else None)
            inst.step_meta(st, *(a.to(dev) if isinstance(a, torch.Tensor) else a for a in args), out)
            return [None if x is None else x.cpu() for x in out]
        outs = [run(inst, st, st.maps.device) for inst, st, _ in self.impls]
        for out in outs[:-1]:
            for name, a, b in zip(qk.StepMeta._fields, out, outs[-1], strict=True):
                assert a is None and b is None or torch.equal(a, b), f"step_meta: {name} differ"
        seq, unit, off, blk, got = outs[-1]
        rows = [r for r, k in zip(slots, n_query, strict=True) for _ in range(k)] + [-1] * tail
        assert seq.tolist() == rows
        assert unit.tolist() == [w // page for w in args[3].tolist()]
        assert off.tolist() == [w % page for w in args[3].tolist()]
        if blocks:
            for t, p in enumerate(pos.tolist()):
                k = (p + 1) // RATIO
                want = [*range(k), *([k] if (p + 1) % RATIO else [])]
                assert blk[t].tolist() == want + [-1] * (d.width - len(want)), f"step_meta: blocks of {t}"
        if units:
            for lay in range(d.layers):
                want = [int(self.st.maps[lay, r, p // RATIO]) if r >= 0 and self.current(lay, r, p // RATIO) else -1
                        for r, p in zip(rows, pos.tolist(), strict=True)]
                assert got[lay].tolist() == want, "step_meta: units"
        free = run(self.impls[-1][0], None, torch.device("cpu"))[:4] if not units else outs[-1][:4]   # no state
        assert all(a is None and b is None or torch.equal(a, b) for a, b in zip(free, outs[-1][:4], strict=True))
        k = n - tail
        return [seq[:k], unit[:k], off[:k], None if blk is None else blk[:k], None if got is None else got[:, :k]]

    def step(self, rows: list[int], t: int, ahead: int = 0, padding: int = 0, hook=None) -> None:
        """A cache-path step: rows of t tokens each from their lengths (and `padding` rows on the padding slot);
        `hook(layer)` runs before each layer's resolve. `step_meta` before `prepare` (its blocks on a dense step) and
        after it (the units, `prepare`'s); each resolve writes a dense table."""
        d = self.d
        seq = torch.tensor([r for r in rows for _ in range(t)] + [self.pad] * (t * padding), dtype=torch.int32)
        pos = torch.tensor([self.lens[r] + i for r in rows for i in range(t)] + list(range(t)) * padding)
        limit = {r: self.lens[r] + t for r in rows}
        dense = max(limit.values()) <= (d.width - 1) * RATIO + RATIO - 1
        meta = self.step_meta([*rows, *[self.pad] * padding], [t] * (len(rows) + padding), pos, dense, False)
        kept = [[r != self.pad and (p % RATIO == 0 or self.current(lay, r, p // RATIO))
                 for r, p in zip(seq.tolist(), pos.tolist(), strict=True)] for lay in range(d.layers)]
        units = self.call("prepare", seq, pos, torch.full((d.layers, len(seq)), -1, dtype=torch.int32), ahead,
                          outs=(2,))[0]
        got = [u for lay in range(d.layers) for u, k in zip(units[lay].tolist(), kept[lay], strict=True) if k]
        assert min(got, default=0) >= 0, "prepare: a token whose block was current or opens got no unit"
        assert torch.equal(self.step_meta([*rows, *[self.pad] * padding], [t] * (len(rows) + padding), pos, False,
                                          True)[4], units), "step_meta: units not prepare's"
        for lay in range(d.layers):
            self.mirror(lay, units, seq, pos, [self._bytes(self.tok) for _ in seq])
            sel = meta[3] if dense else self._select(seq, pos)
            if hook:
                hook(lay)
            table = torch.randint(-3, d.capacity, (d.rows, d.columns), dtype=torch.int32,
                                  generator=torch.Generator().manual_seed(lay))
            out = self.call("resolve", sel, seq, table, layer=lay, outs=(2,))[0]
            named = sorted({r for r in seq.tolist() if r >= 0})
            assert torch.equal(out[named, :d.width], self.st.maps[lay, named, :d.width]), "resolve: dense rows"
            table[named, :d.width] = out[named, :d.width]
            assert torch.equal(out, table), "resolve: the dense table's other entries"
            for r, row in zip(seq.tolist(), sel.tolist(), strict=True):
                for b in (b for b in row if b >= 0):
                    assert self.current(lay, r, b), f"resolve: ({r}, {b}) not current"
                    if r != self.pad:
                        n = min(RATIO, limit[r] - RATIO * b) * self.tok
                        s, u = int(self.st.maps[lay, r, b]), int(self.table[r, b])
                        assert torch.equal(self.st.cache[lay, s, :n], self.host[lay, u, :n]), f"resolve: ({r}, {b})"
            self.coherent(lay, self.lens)
        for r in rows:
            self.lens[r] += int(self.rng.integers(1, t + 1))

    def _select(self, seq, pos) -> torch.Tensor:
        out = torch.full((len(seq), self.d.width), -1, dtype=torch.int32)
        for i, p in enumerate(pos.tolist()):
            n = (p + 1) // RATIO
            chosen = np.sort(self.rng.choice(n, min(n, self.d.width - 1), replace=False))
            out[i, :len(chosen)] = torch.from_numpy(chosen.astype(np.int32))
            if (p + 1) % RATIO:
                out[i, len(chosen)] = n
        return out

    def staged(self, chunks: dict[int, int], prompt: dict[int, bool] | None = None, hook=None) -> None:
        """A staged step: row r writes chunks[r] tokens; per layer stage, the writes (mirrored into staging), seed
        (`hook(layer)` before it)."""
        d = self.d
        rows = list(chunks)
        prompt = prompt or {r: True for r in rows}
        old, new = dict(self.lens), {r: self.lens[r] + n for r, n in chunks.items()}
        gather = [(r, b) for r in rows for b in range(-(-old[r] // RATIO))]
        seq = torch.tensor([r for r in rows for _ in range(chunks[r])], dtype=torch.int32)
        pos = torch.tensor([old[r] + i for r in rows for i in range(chunks[r])])
        self.step_meta(rows, [chunks[r] for r in rows], pos, False, False)
        args = (torch.tensor([r for r in rows], dtype=torch.int32),
                torch.tensor([old[r] // RATIO for r in rows], dtype=torch.int32),
                torch.tensor([-(-new[r] // RATIO) for r in rows], dtype=torch.int32),
                torch.tensor([prompt[r] for r in rows]))
        for lay in range(d.layers):
            g = torch.tensor(gather, dtype=torch.int32).view(-1, 2)
            self.call("stage", STAGING, g[:, 0].contiguous(), g[:, 1].contiguous(),
                      self.stable[g[:, 0].long(), g[:, 1].long()], layer=lay)
            staging = self.impls[-1][2]
            for r, b in gather:
                n = min(RATIO, old[r] - RATIO * b) * self.tok
                assert torch.equal(staging[int(self.stable[r, b]), :n], self.host[lay, int(self.table[r, b]), :n])
            self.mirror(lay, None, seq, pos, [self._bytes(self.tok) for _ in seq])
            keep = self._kept(lay, rows, old, new, prompt)
            if hook:
                hook(lay)
            self.call("seed", STAGING, self.stable, *args, layer=lay)
            assert all(self.current(lay, r, b) for r, b in keep), "seed: a refreshed or window block not current"
            self.coherent(lay, {**self.lens, **new})
        self.lens.update(new)

    def _kept(self, layer, rows, old, new, prompt):
        """What `seed` leaves current, from the state before the call (the contract's rule): the refreshed blocks and
        the window."""
        fresh = {(r, b) for r in rows for b in range(old[r] // RATIO, -(-new[r] // RATIO)) if self.current(layer, r, b)}
        walk = [(r, b) for r in rows if prompt[r] for b in range(-(-new[r] // RATIO) - 1, -1, -1)
                if (r, b) not in fresh]
        return [*fresh, *walk[:max(0, self.d.capacity - self.d.reserve - len(fresh))]]

    def random(self, steps: int) -> None:
        d, rng = self.d, self.rng
        for _ in range(steps):
            x = rng.random()
            live = [r for r in self.active if self.lens[r]]
            room = [r for r in self.active if self.lens[r] + d.verify + 8 < d.columns * RATIO]
            if x < 0.1 or not room:
                self.new_request(int(rng.integers(self.pad)))
            elif x < 0.35 and room:
                rows = rng.choice(room, min(len(room), int(rng.integers(1, 4))), replace=False).tolist()
                share = d.max_step // len(rows)
                chunks = {r: int(rng.integers(1, min(share, d.columns * RATIO - self.lens[r] - d.verify - 8) + 1))
                          for r in rows}
                self.staged(chunks, {r: bool(rng.random() < 0.85) for r in rows})
            elif x < 0.9 and (rows := [r for r in live if r in room]):
                padding = int(rng.choice([0, 0, 1, 2]))          # graph padding rows: one slot, the same positions
                rows = rng.choice(rows, min(len(rows), d.max_rows - padding), replace=False).tolist()
                self.step(rows, int(rng.integers(1, d.verify + 1)), ahead=int(rng.choice([0, 0, 3, 5])),
                          padding=padding)
            elif x < 0.95 and live:
                r = int(rng.choice(live))
                if self.lens[r] >= RATIO:
                    self.swap(r)
            elif live:
                self.promote(int(rng.choice(live)))


STAGING = object()                                    # `call`'s stand-in for each instance's staging


def _np(st):
    return type(st)(*(t.cpu().numpy() for t in st))


# -- the cases (1(c)), each a script over a Sim
def case_reverse_seeded(sim: Sim) -> None:
    """A prompt seeded newest first, its row bumped (other bytes), then a dense resolve: every entry an epoch miss,
    re-read into its own slot."""
    sim.new_request(0, prefix=False)
    sim.staged({0: 30})
    sim.promote(0)
    sim.step([0], 1)


def case_stage_then_seed(sim: Sim) -> None:
    """The cache filled by prompts, then a stage stamping more than G slots (all reference bits set) and a seed that
    must still find victims: the second sweep."""
    for r in range(sim.pad):
        sim.new_request(r, prefix=False)
        sim.staged({r: 200})
    sim.staged({0: 40, 1: 40})


def case_boundary(sim: Sim) -> None:
    """`prepare` at a block boundary: the block claimed with no copy, then an all-hit resolve."""
    sim.new_request(0, prefix=False)
    sim.staged({0: 7})
    sim.step([0], 1)                                    # at 7: every block current after it (a dense resolve)
    oracle = sim.impls[-1][0]
    before = dict(oracle.counts)
    sim.step([0], 1)                                    # at 8: block 2 opens
    assert oracle.counts["copies"] == before["copies"]
    assert oracle.counts["victims"] == before["victims"] + sim.d.layers


def case_hand(sim: Sim) -> None:
    """Each call's victim search starting at a slot the call keeps, every reference bit set (so a search blind to
    stamps takes it on its second sweep): `prepare` (row 0's open block kept, row 1 opening one), `resolve` (row 0's
    blocks kept, row 1's — a prefix of row 0's, under its own row — claimed) and `seed` (row 0's window)."""
    sim.new_request(0, prefix=False)
    sim.staged({0: 30})
    sim.step([0], 1)                                    # row 0 at 31, blocks 0..7 current
    sim.new_request(1, prefix=True)                     # row 1 at 16 shares row 0's first four blocks

    def aim(r, b):
        def hook(layer):
            for _, st, _ in sim.impls:
                st.clock[layer, 1] = int(st.maps[layer, r, b])
                st.stamps[layer, 1] = 1
        return hook

    for lay in range(sim.d.layers):
        aim(0, 7)(lay)
    sim.step([0, 1], 1, hook=aim(0, 3))
    sim.staged({0: 3}, hook=aim(0, 7))


def case_last_position(sim: Sim) -> None:
    """A row at the last position (max_model_len − 1) with lookahead, beside a graph padding row: `prepare`'s ahead
    clamped to the map's columns, `step_meta`'s units at the last block."""
    sim.new_request(0, prefix=False)
    sim.staged({0: sim.d.columns * RATIO - 1})
    sim.step([0], 1, ahead=5, padding=1)


CASES = [case_reverse_seeded, case_stage_then_seed, case_boundary, case_hand, case_last_position]
CASE_DIMS = {case_stage_then_seed: WIDE}


@pytest.mark.parametrize("seed", range(3))
def test_cpu_random(seed):
    sim = Sim(SMALL, [provider(SMALL)], seed)
    sim.random(150)
    counts = sim.impls[-1][0].counts
    assert counts["evictions"] > 0 and counts["rereads"] > 0      # the sequences reach both


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_cpu_cases(case):
    dims = CASE_DIMS.get(case, SMALL)
    case(Sim(dims, [provider(dims)], 0))


# -- planted faults: each must fail
class NoEpoch(cpu.QsaCache):
    """A hit by (row, block) alone: the epoch check skipped."""

    @staticmethod
    def _find(st, layer, r, b):
        s, kind = ref.QsaCache._find(st, layer, r, b)
        return s, ref.CURRENT if kind is not None else None


class EpochNewVictim(cpu.QsaCache):
    """An epoch miss claims a new victim (its old slot keeps its tag)."""

    @staticmethod
    def _find(st, layer, r, b):
        s, kind = ref.QsaCache._find(st, layer, r, b)
        return s, None if kind == ref.OWN else kind


class EvictStamped(cpu.QsaCache):
    """The victim search ignores this call's stamps."""

    def _victim(self, st, layer, now):
        h = int(st.clock[layer, 1])
        while st.stamps[layer, 1, h]:
            st.stamps[layer, 1, h] = 0
            h = (h + 1) % self.c
        st.clock[layer, 1] = (h + 1) % self.c
        return h


@pytest.mark.parametrize("plant,case", [(NoEpoch, None), (NoEpoch, case_reverse_seeded),
                                        (EpochNewVictim, case_reverse_seeded), (EvictStamped, case_hand)],
                         ids=lambda x: getattr(x, "__name__", "random"))
def test_plants_fail(plant, case):
    facts = dict(layers=SMALL.layers, capacity=SMALL.capacity, unit_bytes=SMALL.unit_bytes, ratio=RATIO,
                 reserve=SMALL.reserve)
    sim = Sim(SMALL, [(plant(**facts), torch.device("cpu"))], 0)
    with pytest.raises(AssertionError):
        case(sim) if case else sim.random(150)


# -- the Triton cache against the oracle
@GPU
@pytest.mark.l0
@pytest.mark.parametrize("seed", range(2))
def test_triton_random(seed):
    sim = Sim(SMALL, [triton_cache(SMALL), provider(SMALL)], seed)
    sim.random(120)
    assert int(sim.impls[0][0].errors) == 0


@GPU
@pytest.mark.l0
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_triton_cases(case):
    dims = CASE_DIMS.get(case, SMALL)
    case(Sim(dims, [triton_cache(dims), provider(dims)], 0))


@GPU
@pytest.mark.l0
def test_triton_qwen4_shapes():
    """Qwen4's unit (4,352 B) and width (513), C = 3,336 (four windows, not a power of 2): three rows of 4,000 tokens
    fill the cache; a fourth sharing a prefix selects hundreds of uncached blocks (over 1,024 listed: every entry
    scanned in order; the copy launch; second sweeps over every window); epoch misses with pre-claims beside 65-256
    listed; 257-1,024 listed; then few (sorted, folded: a 1,024 + 64-word copy) beside graph padding rows."""
    sim = Sim(QWEN4, [triton_cache(QWEN4), provider(QWEN4)], 0)
    for r in (0, 1, 3):
        sim.new_request(r, prefix=False)
        for _ in range(4):
            sim.staged({r: 1000})
    sim.step([0, 1], 3)
    sim.new_request(2, prefix=True, tokens=3200)
    sim.staged({2: 600})
    sim.step([0, 2], 3)
    sim.promote(0)
    sim.step([0, 2], 2, ahead=3)
    sim.step([1, 3], 2)
    sim.new_request(1, prefix=True, tokens=16)
    sim.step([1], 1, padding=1)
    sim.step([1, 3], 1, padding=1)
    assert int(sim.impls[0][0].errors) == 0


@GPU
@pytest.mark.l0
def test_triton_graph_replay():
    """`prepare`, `step_meta` (its units) and both layers' `resolve` (a dense table each) captured once, replayed over
    decode steps whose inputs change in place: bitwise the oracle after every replay."""
    dims = SMALL
    sim = Sim(dims, [triton_cache(dims), provider(dims)], 1)
    for r in (0, 1):
        sim.new_request(r, prefix=False)
        sim.staged({r: 40})
        sim.staged({r: 40})
    (inst, st, _), (oracle, ost, _) = sim.impls
    seq = torch.tensor([0, 1, dims.rows - 1], dtype=torch.int32, device="cuda")
    pos = torch.zeros(3, dtype=torch.int64, device="cuda")
    blocks = torch.full((3, dims.width), -1, dtype=torch.int32, device="cuda")
    units = torch.full((dims.layers, 3), -1, dtype=torch.int32, device="cuda")
    tables = torch.zeros(dims.layers, dims.rows, dims.columns, dtype=torch.int32, device="cuda")
    args = (seq.long(), torch.arange(4, device="cuda"), pos, pos, RATIO)
    meta = qk.StepMeta(*(torch.zeros(3, dtype=d, device="cuda") for d in (torch.int32, torch.int64, torch.int64)),
                       units=torch.zeros(dims.layers, 3, dtype=torch.int32, device="cuda"))

    def run():
        inst.prepare(st, seq, pos, units, 3)
        inst.step_meta(st, *args, meta)
        for lay in range(dims.layers):
            inst.resolve(st, lay, blocks, seq, tables[lay])

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                   # a warm-up (compiles), its state then given to the oracle too
        run()
    torch.cuda.current_stream().wait_stream(side)
    for a, b in zip(st, ost, strict=True):
        b.copy_(a.cpu())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(12):
        p = torch.tensor([sim.lens[0], sim.lens[1], 0])
        sel = sim._select(seq.cpu(), p)
        pos.copy_(p)
        blocks.copy_(sel)
        graph.replay()
        out = torch.full((dims.layers, 3), -1, dtype=torch.int32)
        oracle.prepare(ost, seq.cpu(), p, out, 3)
        assert torch.equal(units.cpu(), out) and torch.equal(meta.units.cpu(), out)
        for lay in range(dims.layers):
            oracle.resolve(ost, lay, sel, seq.cpu())
            rows = seq.cpu().long()
            assert torch.equal(tables[lay, rows, :dims.width].cpu(), ost.maps[lay, rows, :dims.width])
        for name, a, b in zip(STATE, st[:5], ost[:5], strict=True):
            assert torch.equal(a.cpu(), b), name
        sim.lens[0] += 1
        sim.lens[1] += 1
    assert int(inst.errors) == 0
