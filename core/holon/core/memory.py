"""Memory ledger and pools (design §6.1).

Pools are requested while the model is built and allocated by `materialize` once weights are loaded and the
activation peak has been profiled. Fixed pools (`pref_units`, e.g. per-request slots) get their preferred size, or
their minimum when memory is short. Plugin fill pools (`fill`) grow by priority towards their preferred size, past a
floor of paged state. Paged pools (`tokens_per_unit`, e.g. paged KV) share the remainder so that every paged pool
holds the same number of tokens. Host pools are allocated once, as they are requested, within their own budget;
host-placed paged state (`StateSpec.host`) is pinned again at every materialize, after them and before a tier's.

A pool's buffer is `[segments, capacity, unit_bytes / segments]`: a unit is one chunk in each segment (e.g. one
KV page in every layer, laid out layer-major). The core can therefore copy units generically without knowing what
they hold.
"""
from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable

import numpy as np
import torch

from holon.api import OutOfUnits

from . import platform


class Pool:
    def __init__(self, name: str, *, unit_bytes: int, segments: int, min_units: int, pref_units: int | None,
                 tokens_per_unit: int | None, priority: int, device: torch.device, null_unit: bool = False,
                 fill: bool = False, host: bool = False, mapped: bool = False) -> None:
        if unit_bytes % segments:
            raise ValueError(f"pool {name!r}: unit_bytes {unit_bytes} not divisible by {segments} segments")
        if (pref_units is None) == (tokens_per_unit is None):
            raise ValueError(f"pool {name!r}: give exactly one of pref_units (fixed, fill) or tokens_per_unit (paged)")
        self.name, self.unit_bytes, self.segments, self.device = name, unit_bytes, segments, device
        self.min_units, self.pref_units, self.tokens_per_unit = min_units, pref_units, tokens_per_unit
        self.priority, self.has_null, self.fill, self.host, self.mapped = priority, null_unit, fill, host, mapped
        self.buffer, self._gen0 = None, 0
        self._set(0)

    def _set(self, capacity: int) -> None:
        self._views: dict[tuple, torch.Tensor] = {}       # `device_view`'s, gone with the buffer they view
        self.capacity = capacity
        nbytes = capacity * self.unit_bytes
        self.buffer = (None if not nbytes else platform.host_memory(nbytes, self.device, self.mapped) if self.host
                       else torch.empty(nbytes, dtype=torch.uint8, device=self.device))
        self._alias = platform.device_alias(self.buffer, self.device) if self.mapped and nbytes else None
        self.capacity_dev = torch.tensor(capacity, dtype=torch.int32, device=self.device)
        # The null unit (the last one, never handed out) is where padding rows of a captured graph write.
        self.null = capacity - 1 if self.has_null and capacity else None
        self.__dict__.pop("_free", None)          # the units' bookkeeping, again on first use
        self.__dict__.pop("_refs", None)
        gen = self.__dict__.pop("gen", None)      # generations stay monotonic across a materialize
        self._gen0 = (self._gen0 if gen is None else int(gen.max(initial=self._gen0))) + 1
        if self.null is not None:   # zeroed, so what padding rows read is finite
            self.buffer.view(self.segments, capacity, self.unit_bytes // self.segments)[:, self.null] = 0

    # Built on first use: a pool viewed whole (e.g. a host table of 320M rows) never pays ≈ 40 B a unit for them.
    @functools.cached_property
    def _free(self) -> list[int]:
        return list(range(self.capacity - (self.null is not None) - 1, -1, -1))   # pop() hands out low ids first

    @functools.cached_property
    def _refs(self) -> np.ndarray:
        return np.zeros(self.capacity, dtype=np.int32)

    @functools.cached_property
    def gen(self) -> np.ndarray:
        """Per unit, its generation: bumped where the unit gets a new owner (`alloc`) or the core loads bytes into a
        unit its owner keeps (a promote into place), never lowered; so equal generations mean only the unit's owner
        wrote it since (`Pages.generations`)."""
        return np.full(self.capacity, self._gen0, dtype=np.int32)

    @property
    def base(self) -> int:
        if self.buffer is None:
            raise RuntimeError(f"pool {self.name!r} is not materialized")
        return self.buffer.data_ptr()

    @property
    def num_free(self) -> int:
        return len(self._free)

    def view(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """The whole buffer as `dtype` with `shape`, which starts with (segments, capacity) for segmented pools."""
        return self.buffer.view(dtype).view(shape)

    def device_view(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """`view` on the device: a mapped host pool's alias of its buffer, a device pool's buffer. Made once a buffer
        and (dtype, shape), so a per-step caller pays a lookup; a new or released buffer drops them, so no view
        outlives it. Callers share the tensor: none changes its metadata in place (`set_`, `resize_`, `as_strided_`,
        `.data =`)."""
        if (view := self._views.get((dtype, shape))) is None:
            if self.host and not self.mapped:
                raise ValueError(f"pool {self.name!r} is a host pool the device cannot address (mapped=False)")
            view = self._views[dtype, shape] = (self._alias if self.host else self.buffer).view(dtype).view(shape)
        return view

    def alloc(self, n: int) -> np.ndarray:
        if n > len(self._free):
            raise OutOfUnits(f"pool {self.name!r}: need {n} units, {len(self._free)} free")
        if n == 1:                                # the common case: one page more
            unit = self._free.pop()
            self._refs[unit] = 1
            self.gen[unit] += 1
            return np.array((unit,), dtype=np.int32)
        units = np.array(self._free[len(self._free) - n:][::-1], dtype=np.int32)    # as n pops would
        del self._free[len(self._free) - n:]
        self._refs[units] = 1
        self.gen[units] += 1
        return units

    def refcount(self, units: np.ndarray) -> np.ndarray:
        return self._refs[units]

    def held_once(self, units: tuple[int, ...]) -> bool:
        """Whether each of `units` has exactly one reference."""
        return self._refs[units[0]] == 1 if len(units) == 1 else bool((self._refs[list(units)] == 1).all())

    def incref(self, units: np.ndarray | tuple[int, ...]) -> None:
        if len(units) == 1:                       # a block of one page: skip the slow ufunc.at
            self._refs[units[0]] += 1
        else:
            np.add.at(self._refs, np.asarray(units, dtype=np.int64), 1)

    def decref(self, units: np.ndarray | tuple[int, ...]) -> None:
        if len(units) == 1:                       # a block of one page: skip the slow ufunc.at and unique
            unit = int(units[0])
            if self._refs[unit] <= 0:
                raise RuntimeError(f"pool {self.name!r}: unit released twice")
            self._refs[unit] -= 1
            if not self._refs[unit]:
                self._free.append(unit)
            return
        units = np.asarray(units, dtype=np.int64)
        np.subtract.at(self._refs, units, 1)
        if (self._refs[units] < 0).any():
            raise RuntimeError(f"pool {self.name!r}: unit released twice")
        self._free.extend(int(u) for u in np.unique(units) if self._refs[u] == 0)

    def units(self) -> torch.Tensor:
        """The buffer as `[segments, capacity, bytes per segment]`: unit u is `[:, u]`."""
        return self.buffer.view(self.segments, self.capacity, self.unit_bytes // self.segments)

    def copy(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Copy units `src` → `dst` (device index tensors) in every segment, in stream order."""
        units = self.units()
        units[:, dst] = units[:, src]


def copy_units(src: Pool, src_units, dst: Pool, dst_units) -> None:
    """Copy units between pools of the same unit shape, one unit at a time in stream order, with no temporary (a
    unit of recurrent state can be hundreds of MiB, beyond the profiled peak)."""
    if (src.unit_bytes, src.segments) != (dst.unit_bytes, dst.segments):
        raise ValueError(f"copy {src.name!r} → {dst.name!r}: unit shapes differ")
    s, d = src.units(), dst.units()
    pairs = zip(np.asarray(src_units).tolist(), np.asarray(dst_units).tolist(), strict=True)
    if src.host == dst.host:
        for a, b in pairs:
            d[:, b].copy_(s[:, a], non_blocking=True)
        return
    # Between host and device, segment by segment (torch copies a strided tensor across them through a synchronous
    # temporary, which would read the source when enqueued, or block the host until the copy is done), each run of
    # units consecutive in both pools at once.
    runs: list[list[int]] = []
    for a, b in pairs:
        if runs and runs[-1][0] + runs[-1][2] == a and runs[-1][1] + runs[-1][2] == b:
            runs[-1][2] += 1
        else:
            runs.append([a, b, 1])
    for a, b, n in runs:
        for i in range(src.segments):
            d[i, b: b + n].copy_(s[i, a: a + n], non_blocking=True)


def run_mem_ops(ops, pools: dict[str, Pool], phase: str) -> None:
    """Run the step's MemOps of `phase` (design §7.3), in order, on the current stream (a copy between host pools would
    run at once instead: refused)."""
    for op in ops:
        if op.phase == phase:
            if pools[op.src_pool].host and pools[op.dst_pool].host:
                raise ValueError(f"copy {op.src_pool!r} → {op.dst_pool!r}: two host pools")
            copy_units(pools[op.src_pool], op.src_units, pools[op.dst_pool], op.dst_units)


class Copies:
    """The MemOps with `after` or `lands_by`: run on the core's copy stream as soon as step `after`'s device work is
    done (at once without it), and waited for on the device by the launch of step `lands_by`, which therefore stalls
    for a late copy instead of reading what was there before."""

    def __init__(self, device: torch.device, pools: dict[str, Pool]) -> None:
        self.stream, self.pools = platform.Stream(device), pools
        self.held: list = []                              # ops after a step not launched yet
        self.landing: dict[int, list[platform.Event]] = {}  # step -> the copies its launch waits for
        self.last: platform.Event | None = None           # the end of the last launched step

    def add(self, ops: list, step: int) -> None:
        """The asynchronous ops handed in while step `step` is being launched (before its device work)."""
        for op in ops:
            src, dst = self.pools[op.src_pool], self.pools[op.dst_pool]
            if (src.unit_bytes, src.segments) != (dst.unit_bytes, dst.segments) or src.host and dst.host:
                raise ValueError(f"copy {src.name!r} → {dst.name!r}: unit shapes differ, or two host pools (a host "
                                 "copy would run at once, out of the copy stream's order)")
            if op.lands_by is not None and op.lands_by < max(step, -1 if op.after is None else op.after + 1):
                raise ValueError(f"MemOp {op.src_pool} → {op.dst_pool}: lands_by {op.lands_by} must be after step "
                                 f"{op.after} and not before the step being launched ({step})")
            if op.after is not None and op.after >= step:
                self.held.append(op)
            else:
                self._run([op], self.last if op.after is not None else None)

    def launching(self, step: int) -> None:
        """Make the launch of `step` wait for the copies that land by it."""
        for event in self.landing.pop(step, ()):
            event.wait()

    def launched(self, step: int, done: platform.Event) -> None:
        """Step `step`'s device work is enqueued up to `done`: start the copies after it."""
        self.last = done
        ready = [op for op in self.held if op.after <= step]
        if ready:
            self.held = [op for op in self.held if op.after > step]
            self._run(ready, done)

    def _run(self, ops: list, after: platform.Event | None) -> None:
        done = self.stream.run(lambda: [copy_units(self.pools[op.src_pool], op.src_units, self.pools[op.dst_pool],
                                                   op.dst_units) for op in ops], [after] if after else [])
        for op in ops:
            if op.lands_by is not None:
                self.landing.setdefault(op.lands_by, []).append(done)


@dataclasses.dataclass
class Ledger:
    device: torch.device
    pools: dict[str, Pool] = dataclasses.field(default_factory=dict)
    host_memory: int = 0                  # bytes host pools may take
    paged_min_tokens: int = 0             # tokens every paged pool keeps before fill pools grow
    after_materialize: list[Callable[[], None]] = dataclasses.field(default_factory=list)
    materialized: bool = False            # host pools can no longer be requested
    rows: tuple[int, ...] = ()            # one request's tokens (or the profiled step's rows): a paged pool's minimum
    max_tokens: int = 0                   # max_seqs × max_model_len: the most host-placed paged state holds
    block: int = 1                        # host-placed paged state holds a multiple of this many tokens (the prefix's)
    host_reserve: int = 0                 # bytes host-placed paged state leaves for host pools pinned after it
    host_fit: dict[str, int] = dataclasses.field(default_factory=dict)   # the terms sizing it (the final pin's)

    def paged_units(self, tokens_per_unit: int, block: int = 1) -> int:
        """The least units a paged pool holds: `rows`, each in whole units (and `block`s). Where host-placed paged
        state exists, a device paged pool's `min_units` is that in whole blocks from the first materialize on."""
        step = math.lcm(tokens_per_unit, block)
        return sum(-(-r // step) * step for r in self.rows) // tokens_per_unit

    def plugin_pool(self, name: str, *, unit_bytes: int, segments: int = 1, min_units: int = 0, pref_units: int = 0,
                    device: str = "device", mapped: bool = False, fill: bool = False, priority: int = 0,
                    tokens_per_unit: int | None = None, late: bool = False) -> Pool:
        """A plugin's pool (`BuildCtx.pool`), namespaced so it cannot collide with the core's. `late`: a host pool
        after the device's pools (a state tier's, `TierCtx.host_pool`)."""
        name, pref_units = f"plugin.{name}", max(pref_units, min_units)
        if device not in ("device", "host") or (mapped and device != "host") or (fill and device == "host") or (
                priority and not fill) or tokens_per_unit and (device != "device" or fill or pref_units):
            raise ValueError(f"pool {name!r}: a device pool (fill, with a priority, or not; or per token, sized by the "
                             f"core) or a host pool (mapped or not), not device={device!r}, mapped={mapped}, "
                             f"fill={fill}, priority={priority}, tokens_per_unit={tokens_per_unit}, "
                             f"min_units={min_units}, pref_units={pref_units}")
        if tokens_per_unit:                       # sized as paged state is, from one request's tokens up
            return self.request(name, unit_bytes=unit_bytes, segments=segments, tokens_per_unit=tokens_per_unit,
                                min_units=self.paged_units(tokens_per_unit))
        if device == "device":
            return self.request(name, unit_bytes=unit_bytes, segments=segments, min_units=min_units,
                                pref_units=pref_units, priority=priority, fill=fill)
        if self.materialized and not late:
            raise ValueError(f"host pool {name!r} requested after the pools were materialized (request host pools in "
                             "`before_materialize` at the latest)")
        pool = self.request(name, unit_bytes=unit_bytes, segments=segments, min_units=min_units, pref_units=pref_units,
                            host=True, mapped=mapped)
        left = self.host_memory - self.host_bytes()
        units = max(min_units, min(pref_units, left // unit_bytes))    # as many as the budget allows
        try:
            if units * unit_bytes > left:
                raise self._short(f"{name} needs {min_units} units", min_units * unit_bytes, left)
            self._pin(pool, units)        # allocated once, now, for the engine's lifetime
        except BaseException:
            del self.pools[name]
            raise
        return pool

    def _short(self, what: str, need: int, left: int) -> OutOfUnits:
        """The host budget's per-pool report: `what` needs `need` bytes, `left` are left."""
        short = need - left
        return OutOfUnits(f"host memory {self.host_memory / 2**30:.3f} GiB too small: {what} ({need / 2**30:.3f} GiB), "
                          f"{left / 2**30:.3f} GiB left" + "".join(
                              f"; {p.name} holds {p.capacity} units ({p.capacity * p.unit_bytes / 2**30:.3f} GiB)"
                              for p in self.pools.values() if p.host and p.capacity)
                          + f". Short by {short / 2**30:.1f} GiB at least: free that much RAM, or --host-memory "
                          f"{self.host_memory + short} or more starts anyway (pinning past what is free may swap)")

    @staticmethod
    def _pin(pool: Pool, units: int) -> None:
        try:
            pool._set(units)
        except (OSError, RuntimeError) as e:                    # the OS refused the map or the pin: memory (A m4)
            raise OutOfUnits(f"host memory: pinning {pool.name} ({units * pool.unit_bytes >> 20} MiB) failed: {e}"
                             ) from e

    def host_left(self) -> int | None:
        """`BuildCtx.host_left`: the host budget less the host pools, and the RAM available now less the headroom;
        None without a budget."""
        return min(room) if (room := self._host_room()) else None

    def _host_room(self) -> tuple[int, int] | None:
        """(the host budget less the host pools, the RAM available now less the headroom); None without a budget."""
        if not self.host_memory:
            return None
        available, total, _ = platform.host_ram()
        return self.host_memory - self.host_bytes(), available - platform.host_headroom(total)

    def request(self, name: str, *, unit_bytes: int, min_units: int, pref_units: int | None = None,
                tokens_per_unit: int | None = None, segments: int = 1, priority: int = 0, resize: str = "fixed",
                device: torch.device | None = None, null_unit: bool = False, fill: bool = False, host: bool = False,
                mapped: bool = False) -> Pool:
        """`null_unit`: reserve one unit that is never allocated (counted in `min_units`)."""
        if name in self.pools:
            raise ValueError(f"pool {name!r} requested twice")
        if resize != "fixed":
            raise NotImplementedError(f"resize mode {resize!r} (v1)")
        pool = Pool(name, unit_bytes=unit_bytes, segments=segments, min_units=min_units + null_unit,
                    pref_units=pref_units, tokens_per_unit=tokens_per_unit, priority=priority,
                    device=device or self.device, null_unit=null_unit, fill=fill, host=host, mapped=mapped)
        self.pools[name] = pool
        return pool

    def pool(self, name: str) -> Pool:
        return self.pools[name]

    def host_bytes(self) -> int:
        """What the host pools hold (within `host_memory`)."""
        return sum(p.capacity * p.unit_bytes for p in self.pools.values() if p.host)

    def device_bytes(self) -> int:
        """What the device pools hold: the `state_memory` that sizes them again (host pools have their own budget)."""
        return sum(p.capacity * p.unit_bytes for p in self.pools.values() if not p.host)

    def _hosted_block(self) -> int:
        """`block` where host-placed paged state exists (it holds whole blocks), else 1."""
        return self.block if any(p.host and p.tokens_per_unit for p in self.pools.values()) else 1

    def materialize(self, budget_bytes: int | None) -> None:
        """(Re)allocate every device pool within `budget_bytes`, or at minimum sizes if None; frees previous buffers.
        Then the `after_materialize` callbacks run."""
        self.free()
        self.materialized = True
        pools = [p for p in self.pools.values() if not p.host]
        for p in pools if self._hosted_block() > 1 else ():   # (in blocks: as host-placed paged state, keyed by them)
            if p.tokens_per_unit:
                p.min_units = max(p.min_units, self.paged_units(p.tokens_per_unit, self.block) + p.has_null)
        if budget_bytes is None:
            sizes = {p.name: p.min_units for p in pools}
        else:
            sizes = self.sizes(pools, budget_bytes)
        short = [f"{p.name} ({sizes[p.name]} < {p.min_units} units)" for p in pools if sizes[p.name] < p.min_units]
        if short:
            raise OutOfUnits(f"memory budget {budget_bytes / 2**30:.3f} GiB too small: {', '.join(short)}")
        for p in pools:
            p._set(sizes[p.name])
        self._pin_paged(budget_bytes is None)
        for fn in self.after_materialize:
            fn()

    def _pin_paged(self, profile: bool) -> None:
        """Host-placed paged pools (`StateSpec.host`), freed and pinned again: at their minimum for the profile, else
        H tokens each — the least of the device's paged pools' tokens (rounded down to `block`: no more host units than
        a device pool keyed by them has; their minimum is in blocks, so it holds a request), else the paged floor,
        `max_tokens` (both rounded up), and what `host_left()` less `host_reserve` holds at their bytes a token
        (down) — plus the null unit. `host_fit` keeps the terms (docs/dev/v1-long-context.md acceptance 6(b))."""
        if not (pools := [p for p in self.pools.values() if p.host and p.tokens_per_unit]):
            return
        for p in pools:
            p._set(0)                             # their own bytes are not what is left
        room = self._host_room()
        units, left = {p.name: p.min_units for p in pools}, min(room) - self.host_reserve if room else None
        if not profile:
            device = [(p.capacity - p.has_null) * p.tokens_per_unit for p in self.pools.values()
                      if p.tokens_per_unit and not p.host]
            floor, b = min(self.paged_min_tokens, self.max_tokens), self.block
            tokens = min(min(device) // b * b if device else -(-floor // b) * b, -(-self.max_tokens // b) * b)
            if left is not None:
                lcm = math.lcm(*(p.tokens_per_unit for p in pools))
                held = max(0, left - sum(p.unit_bytes for p in pools))                   # (the null units)
                held = held * lcm // sum(p.unit_bytes * (lcm // p.tokens_per_unit) for p in pools)
                tokens = min(tokens, held // self.block * self.block)                    # down: what the host holds
            units = {p.name: tokens // p.tokens_per_unit + p.has_null for p in pools}
        need = sum(p.min_units * p.unit_bytes for p in pools)
        if any(units[p.name] < p.min_units for p in pools) or left is not None and need > left:
            what = ", ".join(f"{p.name} needs {p.min_units} units" for p in pools) + (
                f" ({self.host_reserve / 2**30:.3f} GiB kept for the host pools pinned after them)"
                if self.host_reserve else "")
            raise self._short(what, need, left) if left is not None else OutOfUnits(
                f"{what}: what the device's paged pools hold")
        for p in pools:
            self._pin(p, units[p.name])
        if room:              # the budget's bytes left, of them used since the budget read (not free now), the reserve
            self.host_fit = {"budget_left": room[0], "ram_short": max(0, room[0] - room[1]),
                             "reserve": self.host_reserve,
                             "tokens": min((units[p.name] - p.has_null) * p.tokens_per_unit for p in pools)}

    def sizes(self, pools: list[Pool], budget: int) -> dict[str, int]:
        fixed = [p for p in pools if p.pref_units is not None and not p.fill]
        fills = sorted((p for p in pools if p.fill), key=lambda p: -p.priority)     # stable: in request order
        paged = [p for p in pools if p.tokens_per_unit is not None]
        # Fixed pools at their preference only if every other pool still gets its minimum.
        pref_bytes = sum(p.pref_units * p.unit_bytes for p in fixed) + sum(p.min_units * p.unit_bytes
                                                                           for p in fills + paged)
        sizes = {p.name: p.pref_units if pref_bytes <= budget else p.min_units for p in fixed}
        sizes |= {p.name: p.min_units for p in fills}
        left = budget - sum(sizes[p.name] * p.unit_bytes for p in fixed + fills)
        # Fill pools grow by priority up to `pref_units` once paged state has its floor (in whole units of every paged
        # pool: tokens a multiple of their lcm); paged state takes the rest.
        lcm = math.lcm(*(p.tokens_per_unit for p in paged), self._hosted_block())
        floor = -(-self.paged_min_tokens // lcm) * lcm
        spare = left - sum(max(p.min_units, floor // p.tokens_per_unit + p.has_null) * p.unit_bytes for p in paged)
        for p in fills:
            grow = max(0, min(p.pref_units - p.min_units, spare // p.unit_bytes))
            sizes[p.name] += grow
            spare -= grow * p.unit_bytes
            left -= grow * p.unit_bytes
        if paged:  # equal usable tokens in every paged pool, a whole number of units each, null units on top
            left -= sum(p.unit_bytes for p in paged if p.has_null)
            tokens = left * lcm // sum(p.unit_bytes * (lcm // p.tokens_per_unit) for p in paged)
            sizes |= {p.name: tokens // p.tokens_per_unit + p.has_null for p in paged}
        return sizes

    def free(self, host: bool = False) -> None:
        """Release the device pools' buffers; with `host`, the host pools' too (the engine is closing; host memory goes
        with the last tensor viewing it, device views included)."""
        for p in self.pools.values():
            if host or not p.host:
                p._set(0)
