"""Oracles of placement.promote (F10, docs/dev/v1-offload.md D1, §13: Project Maya's promote-on-fetch): the contract
`moe_resolve.promote@1`, call by call, and its `lend`; and `replay`, the L1 policy-parity oracle over a whole trace, the
M6 replay's `promote_on_fetch` (bench/placement_replay.py) in the device's terms.

`moe_resolve.promote@1` is `moe_resolve@1` (std.moe.kernels) plus the layer's state: `last [E] int32` (the step each
expert was last routed), `clock [1] int32` (the layer's step) and `spare [S, 1 + R] int32` (the layer's spare slots:
per entry its owner + 1 — the expert whose slots they were, unmapped since — then its slot in every role; a row of
zeros is absent); all zero at a seed, so the spares start absent and the first decode call's boundary sets them up.
A call with a routed (not dropped) entry of a `DECODE` row, in this order:

1. Stamp: the clock advances by one; every expert a `DECODE` entry routes takes it as `last`.
2. Promote: candidates are experts routed by a `DECODE` row and missing in every role of the map (a ring piece counts
   as missing), in the order of their first `DECODE` entry (token, then rank); the first min(candidates, the layer's
   empty slots + its spares) are promoted. With the optional fact `budget` (docs/dev/v1-glm.md D8t; absent: the rule
   above) the promoted are, in this order and then the first min(that, empty slots + spares) of them: the
   candidates owning a spare (taking it back costs no copy: never counted), those not in the read host tier — SSD
   misses under exclusive tiers, every role's `host` unit −1 — by first entry, and of the rest (RAM misses) the empty
   slots the SSD misses leave (a fill displaces no resident: exempt) plus at most `budget`, by their `last` before this
   call's stamp, most recent first, ties by expert id. A promoted owner of a
   spare takes its own spare back (no record: the host still maps it there); the others, in order, take the layer's
   empty slots from the top (record `(group, a, −2 − j)`), then the spares no promoted expert owns, in entry order
   (record `(group, a, o)`, o the spare's owner: a took o's slots). A spare taken is absent.
3. Resolve: `moe_resolve@1` over the map after the promotions — a promoted expert is resident, so its entries read
   its new slot; the CPU's share (F5b) is taken from the misses left —; then each promoted expert but an owner is
   fetched straight into its slots, its fetch entries after the call's staged misses (staged misses by expert id, then
   the promoted in promotion order; `n_fetch` and `misses` count both). An owner's bytes are still in its spare: no
   slot of a spare is written while it is one (it is in no ring, stage or empty list), so taking it back costs no copy.
4. Refill (the step boundary): each absent spare, in entry order, takes the layer's least recently routed resident
   (every role in cache slots, by `last` then expert id; the call's own routes and promotions included, as in M6's
   replay) while more than one resident is left, and none while the layer holds every expert (M6: a layer keeps
   min(S, its slots − 1) spares, a complete one none): it is unmapped (no record) and its slots become the spare,
   owned by it. A layer whose residents were lent away refills later, as promotions fill its returned empty slots.

A call without a `DECODE` entry does what @1 does and nothing else. The host mirror maps a spare's owner at its spare's
slots until a record moves them (the delta log has no record for a slot the device keeps in its own region); `lend`
never picks an owner (it is not resident).

Under exclusive tiers (its device state `exclusive` = 1, the store's; docs/dev/v1-glm.md D8a) a piece lives in one tier,
so the call logs what `moe_tiers@2` must place: an owner taking its spare back `(group, OWN = −5, a)` (its RAM units
free), and each refilled spare's owner, left mapped, `(group, SPARE = −4, v)` (placed as a victim is, its slots demoted
into its units before the spare is next taken); `heat` is `last`, compared exactly. `lend_tail` releases the spares with
a slot in the tail's range, then picks the experts holding the range, as placement.lfu's. `lend_range(cls, lo, hi)`
(docs/dev/v1-arena-tables.md D3) releases only the spares with a slot of class `cls` in [lo, hi), then picks the
experts holding a slot of `cls` there: `lend_tail` is `lend_range` over the class's last n slots plus the release of
the lending layers' other spares.

`lend(need, residency, classes, last, clock, spare)` picks whole resident experts least recently routed first,
ties by expert id, then layer: for each class c the first `need[c]` of them holding a slot of c (an expert's role
slots go together)."""
from __future__ import annotations

import numpy as np
import torch

PADDING, DECODE = 0, 1           # row kinds (`moe_resolve@1`)
RANGE, OVERFLOW = 1, 2           # error bits (`moe_resolve@1` and its variants)
SPARES = 3                       # spare slots per layer (Maya G1-G3, §13)
SPARE, OWN = -4, -5              # exclusive tiers' records (std.moe.reference.moe_tiers): a spare made; one taken back


def moe_resolve_promote(ids: torch.Tensor, kinds: torch.Tensor, residency: torch.Tensor, host: torch.Tensor,
                        limits: torch.Tensor, staging: int, last: torch.Tensor, clock: torch.Tensor,
                        spare: torch.Tensor, group: int, ring: torch.Tensor | None = None,
                        stage: torch.Tensor | None = None, empty: torch.Tensor | None = None, n_empty: int = 0,
                        plan: torch.Tensor | None = None, exclusive: bool = False, budget: int | None = None) -> dict:
    """One call: `slots [R, T, k]`, `fetch [R, 2, F]` (−1 past n_fetch), `n_fetch [R]`, `counts [E]` (this call's
    increments), `routed [E]` (the experts it saw routed), `errors` (bits), and the state after it: `residency`,
    `last`, `clock`, `spare`, `n_empty`, the delta `records`. `ring` defaults to none, `stage` to the staging
    slots k + i, `empty` to none; and the CPU's share (`plan`, default none; `cpu_share`), its `cpu [T, k]` and job
    rows `jobs`."""
    t, k = ids.shape
    experts, roles = residency.shape
    ids, kinds = ids.long().cpu(), kinds.long().cpu()
    after, host = residency.long().cpu().clone(), host.long().cpu()
    ring = torch.full((experts, roles), -1) if ring is None else ring.long().cpu()
    stage = (k + torch.arange(staging)).expand(roles, staging) if stage is None else stage.long().cpu()
    empty = torch.zeros(roles, 0, dtype=torch.long) if empty is None else empty.long().cpu()
    last, clock = last.cpu().clone(), clock.cpu().clone()
    spare = spare.cpu().clone()
    live = (kinds[:, None] != PADDING) & (ids >= 0)
    decode = live & (kinds[:, None] == DECODE)
    routed = ids.clamp_min(0)
    counts = torch.bincount(routed[decode], minlength=experts)
    needed = set(routed[live].tolist())
    seen = torch.zeros(experts, dtype=torch.int32)
    seen[sorted(needed)] = 1

    def cache(e: int) -> bool:
        return all(k + staging <= int(after[e, r]) < int(limits[r]) for r in range(roles))

    records, fetched = [], []

    def slots_held() -> int:  # the layer's slots: mapped, empty, spare
        mapped = sum(int((after[:, r] >= k + staging).sum()) for r in range(roles))
        return mapped + n_empty * roles + int((spare[:, 0] > 0).sum()) * roles
    before = slots_held()
    present = [s for s in range(len(spare)) if int(spare[s, 0]) > 0]   # (ownership: a spare's slots are its own)
    mapped = {(r, int(after[e, r])) for e in range(experts) for r in range(roles) if after[e, r] >= 0}
    free = {(r, int(empty[r, j])) for r in range(roles) for j in range(n_empty)}
    for s in present:
        held = {(r, int(spare[s, 1 + r])) for r in range(roles)}
        assert not held & free and not held & mapped, f"spare {s}'s slots also empty or mapped"
    if decode.any():
        seen[sorted(needed)] |= 2                                       # the victims' scope
        before_stamp = last.clone()
        clock += 1                                                      # 1. stamp
        last[counts > 0] = clock
        first = {}
        for a, j in decode.nonzero().tolist():                          # entries in order: token, then rank
            first.setdefault(int(routed[a, j]), a * k + j)
        present = [s for s in range(len(spare)) if int(spare[s, 0]) > 0]   # 2. promote
        cands = sorted((e for e in first if (after[e] < 0).all()), key=first.get)
        owner = {int(spare[s, 0]) - 1: s for s in present}
        if budget is not None:                                          # D8t: owners, SSD misses, `budget` RAM ones
            rest = [e for e in cands if e not in owner]
            ram = [e for e in rest if (host[e] >= 0).all()]
            ssd = [e for e in rest if e not in ram]
            fill = max(0, n_empty - len(ssd))                           # empty slots after the SSD misses: filling
            cands = [e for e in cands if e in owner] + ssd + \
                sorted(ram, key=lambda e: (-int(before_stamp[e]), e))[:fill + budget]   # one displaces nothing
        promoted = cands[:n_empty + len(present)]
        used = {owner[a] for a in promoted if a in owner}
        for a in promoted:
            if a in owner:
                after[a] = spare[owner[a], 1:]
                if exclusive:                                           # its RAM units to free (moe_tiers@2)
                    records.append((group, OWN, a))
        free = [s for s in present if s not in used]
        for a in (a for a in promoted if a not in owner):
            if n_empty:
                n_empty -= 1
                after[a] = empty[:, n_empty]
                records.append((group, a, -2 - n_empty))
            else:
                s = free.pop(0)
                used.add(s)
                after[a] = spare[s, 1:]
                records.append((group, a, int(spare[s, 0]) - 1))
        for s in used:
            spare[s] = 0
        fetched = [a for a in promoted if a not in owner]
    taken, cpu, jobs = cpu_share(ids, kinds, after, ring, host, plan)   # 3. @1 over the map after promotion
    seen[sorted(taken)] |= 4                                            # the CPU's
    slots = torch.arange(k).expand(roles, t, k).clone()                 # null slot j by default
    width = stage.shape[1]
    fetch = torch.full((roles, 2, width), -1, dtype=torch.int64)
    n_fetch = torch.zeros(roles, dtype=torch.int64)
    errors = 0
    for r in range(roles):
        missing = sorted({e for e in routed[live].tolist() if after[e, r] < 0 and ring[e, r] < 0} - taken)
        staged = {e: i for i, e in enumerate(missing)}
        listed = [(e, int(stage[r, min(i, width - 1)])) for i, e in enumerate(missing)]   # past F: @1's last slot
        listed += [(a, int(after[a, r])) for a in fetched]
        n_fetch[r] = len(listed)
        for i, (e, slot) in enumerate(listed[:width]):
            fetch[r, :, i] = torch.tensor([host[e, r] if host[e, r] >= 0 else -2 - e, slot])  # (−2 − e: on no
        for a, j in live.nonzero().tolist():                                                    # read tier)
            e = int(routed[a, j])
            if e in taken:
                continue                                                # the CPU's: null slot j
            if e in staged:
                slots[r, a, j] = stage[r, min(staged[e], width - 1)]
                continue
            at = int(after[e, r]) if after[e, r] >= 0 else int(ring[e, r])
            if k + staging <= at < int(limits[r]):
                slots[r, a, j] = at
            else:                                                       # corrupt: null slot j, flagged
                errors |= RANGE
    if decode.any():                                                    # 4. refill at the boundary
        absent = [s for s in range(len(spare)) if int(spare[s, 0]) == 0]
        victims = sorted((e for e in range(experts) if cache(e)), key=lambda e: (int(last[e]), e))
        victims = victims[:0 if len(victims) == experts else len(victims) - 1]
        for s, v in zip(absent, victims, strict=False):
            spare[s] = torch.tensor([v + 1, *after[v].tolist()])
            if exclusive:                                               # still mapped, logged: moe_tiers@2
                records.append((group, SPARE, v))                       # demotes it (D8a)
            else:
                after[v] = -1
    if not exclusive:                    # every slot conserved (exclusive: a refilled owner stays mapped until placed)
        assert slots_held() == before, "a call lost or made a slot"
    return {"slots": slots.int(), "fetch": fetch.int(), "n_fetch": n_fetch.int(), "counts": counts.int(),
            "routed": seen, "errors": errors, "residency": after.int(), "last": last, "clock": clock,
            "spare": spare, "n_empty": n_empty, "records": records, "cpu": cpu, "jobs": jobs}


def cpu_share(ids: torch.Tensor, kinds: torch.Tensor, residency: torch.Tensor, ring: torch.Tensor,
              host: torch.Tensor, plan: torch.Tensor | None) -> tuple[set[int], torch.Tensor, list[list[int]]]:
    """`moe_resolve@1`'s CPU share (F5b, std.moe.kernels), here over the map after the promotions: of the call's n
    candidates — routed, missing in every role, in the read host tier (−1) — the last min(plan[n], n) by (best routing
    rank, expert id); `cpu [T, k]` (t·k + j for their entries, else −1); the job rows by expert id."""
    t, k = ids.shape
    live = (kinds[:, None] != PADDING) & (ids >= 0)
    best: dict[int, int] = {}
    for a, j in live.nonzero().tolist():
        best[int(ids[a, j])] = min(best.get(int(ids[a, j]), k), j)
    held = ((residency == -1) & (ring < 0)).all(-1)
    cands = sorted((best[e], e) for e in best if held[e])
    c = 0 if plan is None or not cands else min(int(plan[len(cands)]), len(cands))
    taken = {e for _, e in cands[len(cands) - c:]}
    cpu, jobs = torch.full((t, k), -1, dtype=torch.int32), []
    for e in sorted(taken):
        entries = [a * k + j for a, j in live.nonzero().tolist() if int(ids[a, j]) == e]
        cpu.view(-1)[entries] = torch.tensor(entries, dtype=torch.int32)
        jobs.append([e, int(host[e, 0]), int(host[e, 1]), len(entries), *entries])
    return taken, cpu, jobs


def release_tail(cls: int, n: int, residency: torch.Tensor, classes: torch.Tensor, limits: torch.Tensor,
                 spare: torch.Tensor) -> torch.Tensor:
    """`lend_tail` (std.moe.kernels, docs/dev/v1-glm.md D8a): every spare of a layer with a role of class `cls` released
    — absent, its owner mapped back to its slots, so the caller lends it with the range's holders and returns its slots
    to the layer at the step's end (step 1's review S1-M1: no slot leaks; a spare outside the range would hold slots
    the step's staging cannot borrow, and the next decode boundary refills it) —; then `picked [G, E] bool`: the
    experts holding a slot of class `cls` among its last n, as placement.lfu's, and the released spares' owners."""
    slots = spare[..., 1:]                                              # [G, S, R]
    freed = (classes == cls).any(1)[:, None] & (spare[..., 0] > 0)
    released = torch.zeros(residency.shape[:2], dtype=torch.bool)
    for g, s in freed.nonzero().tolist():
        residency[g, int(spare[g, s, 0]) - 1] = slots[g, s]
        released[g, int(spare[g, s, 0]) - 1] = True
        spare[g, s] = 0
    return ((classes[:, None, :] == cls) & (residency >= (limits - n)[:, None, :])).any(-1) | released


def release_range(cls: int, lo: int, hi: int, residency: torch.Tensor, classes: torch.Tensor, limits: torch.Tensor,
                  spare: torch.Tensor) -> torch.Tensor:
    """`lend_range` (docs/dev/v1-arena-tables.md D3): every spare with a slot of class `cls` in [lo, hi) released, its
    owner mapped back to its slots; then `picked [G, E] bool`: the experts holding a slot of class `cls` in [lo, hi),
    the released owners among them."""
    for g, s in ((spare[..., 0] > 0) & ((classes[:, None, :] == cls) & (spare[..., 1:] >= lo)
                                       & (spare[..., 1:] < hi)).any(-1)).nonzero().tolist():
        residency[g, int(spare[g, s, 0]) - 1] = spare[g, s, 1:]
        spare[g, s] = 0
    return ((classes[:, None, :] == cls) & (residency >= lo) & (residency < hi)).any(-1)


def lend(need, residency: torch.Tensor, classes: torch.Tensor, last: torch.Tensor, clock: torch.Tensor,
         spare: torch.Tensor) -> torch.Tensor:
    """`picked [G, E] bool` (see the module's text)."""
    groups, experts, _ = residency.shape
    whole = (residency >= 0).all(-1)
    order = sorted((int(last[g, e]), e, g) for g in range(groups) for e in range(experts) if whole[g, e])
    need = np.asarray(need)
    picked, taken = torch.zeros(groups, experts, dtype=torch.bool), np.zeros(len(need), np.int64)
    for _, e, g in order:
        for c in sorted({int(c) for c in classes[g]}):
            if taken[c] < need[c]:
                picked[g, e] = True
            taken[c] += 1
    return picked


def replay(seed: np.ndarray, steps: list[dict], classes: np.ndarray | None = None, spares: int = SPARES,
           budget: int | None = None) -> list[dict]:
    """The L1 parity oracle: F10's residency [G, E] (whole experts) and empty slots per layer [G] after each step of a
    trace, from the seeded residency. A step holds, per layer, the experts its `DECODE` entries route in the order of
    their first entry (`order`: G lists, empty for a layer without decode rows), and `lends` (None: the step borrowed
    no slots) as placement.lfu's `replay` takes them: a borrowing step takes every empty slot at its start, then makes
    its `lend(need)` calls (`classes` [G, R]); all those slots return empty to their layers at its end.
    The M6 replay's `promote_on_fetch` — misses in route order take the spares, the boundary evicts the least recently
    routed, one per spare taken, keeping a resident, none in a complete layer — with the device's terms: the spares set
    up at a layer's first decode step's boundary (M6 set them up at the seed from the profile's coldest), empty slots
    (taken before other spares), and spares returning to their owners; with `budget` (the contract's fact, an
    inclusive layout's misses all in RAM): the spares' owners, then the layer's empty slots' worth of others plus at
    most `budget` (only a displacement counts), by their stamp before the step's, most recent first, ties by expert
    id."""
    res = seed.astype(bool).copy()
    groups, experts = res.shape
    last = np.zeros(res.shape, dtype=np.int32)
    clock = np.zeros(groups, dtype=np.int32)
    owners = [[-1] * spares for _ in range(groups)]       # per layer: each spare's owner (−1: absent)
    empty = np.zeros(groups, dtype=np.int64)
    out = []
    for step in steps:
        lent = np.zeros(groups, dtype=np.int64)
        if step.get("lends") is not None:                              # the empty slots, borrowed first
            lent, empty = empty, np.zeros_like(empty)
        for need in () if step.get("lends") is None else step["lends"]:
            whole = torch.from_numpy(np.where(res, 0, -1)[..., None].repeat(classes.shape[1], -1))
            picked = lend(need, whole, torch.from_numpy(classes), torch.from_numpy(last), None, None).numpy()
            res &= ~picked
            lent += picked.sum(1)
        for g, order in enumerate(step["order"]):
            if not len(order):
                continue
            before = last[g].copy()
            clock[g] += 1
            last[g, list(order)] = clock[g]
            present = [s for s, o in enumerate(owners[g]) if o >= 0]
            cands = [e for e in order if not res[g, e]]
            if budget is not None:
                rest = [e for e in cands if e not in owners[g]]
                cands = [e for e in cands if e in owners[g]] + \
                    sorted(rest, key=lambda e: (-before[e], e))[:int(empty[g]) + budget]   # empty slots: exempt
            promoted = cands[:empty[g] + len(present)]
            used = {owners[g].index(a) for a in promoted if a in owners[g]}
            free = [s for s in present if s not in used]
            for a in promoted:
                if a not in owners[g]:
                    if empty[g]:
                        empty[g] -= 1
                    else:
                        used.add(free.pop(0))
            res[g, promoted] = True
            for s in used:
                owners[g][s] = -1
            absent = [s for s, o in enumerate(owners[g]) if o < 0]
            victims = sorted(np.flatnonzero(res[g]), key=lambda e: (last[g, e], e))
            victims = victims[:0 if len(victims) == experts else len(victims) - 1]
            for s, v in zip(absent, victims, strict=False):
                owners[g][s] = int(v)
                res[g, v] = False
        empty += lent
        out.append({"resident": res.copy(), "empty": empty.copy()})
    return out
