"""`std.tenants@1`: the tenant registry, a shared object (`BuildCtx.shared`) under its own key, through which a unit
keeping device tables of its own (a tenant) asks a host of spare device bytes (the tiered store's expert arena) for
room, and is told where its tables live (docs/dev/v1-arena-tables.md D2).

A library of the std distribution, outside every unit directory, so no unit's `src` hashes it; the rule for code
outside a unit: it must not shape outputs, or the units that use it pin it. This module only keeps the registrations
and, with no host, requests each tenant's own pools; where a tenant's bytes live never changes its outputs (the
protocol's contract, below). Tenants and hosts import it, never each other: whoever asks first (`registry`) makes it.

The protocol, version 1:

- **Register** at build time: `register(name, need, unit_bytes, parts, part_bytes, pool, lend_unit=0, lend_bytes=0)`
  gives a `Tenant`. It asks for `parts` partitions of `part_bytes` each, held between steps in `unit_bytes` pages
  (range R), and for a range lent one step at a time of at most `lend_bytes`, in `lend_unit` units (range S; 0: none).
  `pool` is its fallback: `{name: BuildCtx.pool keywords}`, the pools that serve where no host takes it. A tenant
  registered after its host sized its room is an error.
- **Need** (pull): a host calls `need(plan)` before each step's launch, with the unpadded plan. It returns None (or
  nothing) where the tenant wants nothing new, else `{"hold": {part: nbytes}, "lend": nbytes}`: each named
  partition's held bytes from this step on (more grows the hold, less returns it, 0 all of it; an unnamed partition
  keeps its hold), and the bytes of S the step borrows (just this step; 0 or absent: none). Grants and returns take
  effect at the step's start (its first resolve): a returned page is not the tenant's within the step. A host calls
  `need` before every step where its layout lends (there the planner may read what `need` assigns), and never where
  the home is held for the layout's life (unit-keyed, below): there a tenant keeps no state in `need` that its
  planner relies on.
- **The obligation.** A host applies grants, returns and lends in eager steps only, and a step's `before_launch`
  cannot veto graphing: so a tenant owns a planner, and its planner gives no graph key to a step for which its `need`
  answered (or for which it plans a refill of its own), carried by `plan.step` (`need` sees the unpadded plan, the
  planner the padded one). A host raises where a step it pended for is graphed.
- **Home**, read lazily at the tenant's first launch after each materialize (a host's `after_materialize` may run
  after the tenant's). It names pools, never their bytes: a tenant views them at each launch (`device_view`: a lookup)
  and keeps no view between steps, as the start sizes the pools from the memory free once the warm-up's minimum pools
  are freed, and a view kept then pins their memory, counted as used.
  - `("arena", pool, part_pages, s_units)`: `pool`, the host's `Pool`, its bytes
    `base = pool.device_view(torch.uint8, (pool.capacity * pool.unit_bytes,))`; page p is
    `base[p * unit_bytes:(p + 1) * unit_bytes]`, S's unit u `base[u * lend_unit:(u + 1) * lend_unit]`. `part_pages`:
    a list of `parts` int64 arrays, each partition's pages in the order a hold takes them (a hold of n bytes covers a
    prefix); or, where the layout cannot lend (the host's minimum, a small final layout), one int64 array: unit-keyed,
    the page of the tenant's own unit u is `part_pages[u]`, held for the layout's life — `parts × part_bytes` in pages
    and two more (a page of slack and a pool's null unit); a tenant keying more units (its host pool rounded up past
    that) checks it at its first launch. `s_units`: S's units in the order a lend takes them (a lend of n bytes covers
    a prefix); where the layout cannot lend, all of them, held.
  - `("pool", pools)`: the fallback pools, `{name: Pool}`.
- **Facts** (`tenant.facts`), set with the home. Tenants rely on two keys: `lending` (bool: the home partitions
  and lends; False: unit-keyed, held for the layout's life) and `refused` (str: why the host refused, its home then
  `("pool", pools)`). The rest is the host's account, informational (its classes' bytes of R and S, the
  preconditions it checked).
- **Contract:** holds never change outputs. A host takes tenants only where that holds, else requests their
  fallback pools (`Tenant.fallback`) in its own `before_materialize`; a registry no host claimed requests them in
  its own. A host's refusal is all or nothing (every tenant its pools, `facts["refused"]` saying why), and it lends S
  to one tenant at most (a second lender: refused).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

KEY = "std.tenants@1"


@dataclasses.dataclass(eq=False)
class Tenant:
    name: str
    need: Callable[[Any], Mapping[str, Any] | None]
    unit_bytes: int
    parts: int
    part_bytes: int
    pool: Mapping[str, Mapping[str, Any]]
    lend_unit: int = 0
    lend_bytes: int = 0
    home: tuple | None = None                   # set by the host (at each materialize) or by `fallback`
    facts: dict[str, Any] = dataclasses.field(default_factory=dict)

    def fallback(self, ctx) -> None:
        """Serve from the tenant's own pools (requested now: in a `before_materialize`)."""
        self.home = ("pool", {name: ctx.pool(name, **kw) for name, kw in self.pool.items()})


class Registry:
    def __init__(self) -> None:
        self.tenants: list[Tenant] = []
        self.host: object = None                # the one host that claimed the registry (it decides the homes)

    def register(self, name: str, need: Callable[[Any], Mapping[str, Any] | None], unit_bytes: int, parts: int,
                 part_bytes: int, pool: Mapping[str, Mapping[str, Any]], lend_unit: int = 0,
                 lend_bytes: int = 0) -> Tenant:
        if any(t.name == name for t in self.tenants):
            raise ValueError(f"{KEY}: tenant {name!r} registered twice")
        if unit_bytes <= 0 or min(parts, part_bytes, lend_bytes) < 0 or (lend_bytes and lend_unit <= 0):
            raise ValueError(f"{KEY}: tenant {name!r}: {parts} partitions of {part_bytes} B in {unit_bytes} B pages, "
                             f"lending {lend_bytes} B in {lend_unit} B units")
        self.tenants.append(Tenant(name, need, unit_bytes, parts, part_bytes, pool, lend_unit, lend_bytes))
        return self.tenants[-1]

    def claim(self, host: object) -> None:
        """A host (built with the engine) decides every tenant's home from now on."""
        if self.host is not None and self.host is not host:
            raise ValueError(f"{KEY}: claimed by two hosts")
        self.host = host

    def before_materialize(self, ctx) -> None:
        if self.host is None:
            for t in self.tenants:
                t.fallback(ctx)


def registry(ctx) -> Registry:
    """The engine's registry: made by whoever asks first."""
    return ctx.shared(KEY, lambda root: Registry())
