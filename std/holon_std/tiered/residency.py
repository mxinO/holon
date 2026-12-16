"""The residency map: [groups, items, roles] -> the arena slot of each piece, or −1 − tier when it is not in VRAM
(the tier holding it). One device buffer the resolvers read, its host mirror, and host edits applied at a fixed
launch (docs/dev/v1-offload.md D4: decided at commit c, applied at launch c + 2 — or later, a two-phase edit's second
half —, each with a precondition: the value the host expects the entry to hold; one that fails is not applied and
raises the device error word the commit checks, so a host edit never lands where a device resolver changed the map).

An edit reaches the device as its own (index, expected, value) triples, written before the launch into an edit list
the step's forward scatters into the map (`apply`): entries it does not name keep what the device holds, so regions a
device resolver owns are never overwritten by the host's older view. The host mirror is the device's map as of the
last commit: host edits launched at or before it, then the device's own changes that step logged (`commit`) — the
same on the overlapped and the synchronous paths."""
from __future__ import annotations

import numpy as np
import torch

LAG = 2                       # launches between the commit deciding an edit and the launch applying it
OWNER = 1                     # the edit error word's bit: a precondition failed
RETURN = -3                   # a delta record's `a` marking where a step's lent slots came back
SPARE, OWN = -4, -5           # exclusive tiers' records for `moe_tiers@2` (std.moe.kernels): the map adopts the step's
HOLD, TAKE, UNHOLD = -6, -7, -8   # a tenant's holds (docs/dev/v1-arena-tables.md D3), by slot value: an item's slots
#                                   held, an empty entry held (its first role's slot), a held entry back on its stack


class ResidencyMap:
    def __init__(self, ctx, name: str, shape: tuple[int, int, int]) -> None:
        size = int(np.prod(shape))
        self.host = np.full(shape, -1, dtype=np.int32)
        self._flat = ctx.static(f"{name}.residency", (size + 1,), torch.int32)   # the last entry takes no-ops
        self.device = self._flat[:size].view(shape)
        self._list = ctx.static(f"{name}.residency_edits", (3, size), torch.int64)  # (index, expected, value)
        self._edits: dict[int, dict[int, tuple[int, int]]] = {}    # launch -> flat index -> (expected, value)
        self._launched: dict[int, np.ndarray] = {}                # launch -> its triples, until a commit mirrors them
        self.empty: list[list[np.ndarray]] = [[] for _ in range(shape[0])]   # per group: its empty slots (a stack)
        self.held: list[dict[int, np.ndarray]] = [{} for _ in range(shape[0])]   # per group: held entries' slots, by
        #                                                                          their first role's

    def seed(self) -> None:
        """The host mirror to the device now (after a materialize, before any step), dropping pending edits."""
        self._edits.clear()
        self._launched.clear()
        self.empty = [[] for _ in self.empty]
        self.held = [{} for _ in self.held]
        self.device.copy_(torch.from_numpy(self.host))
        self._flat[-1] = 0
        self._clear()

    def edit(self, commit: int, entries: list[tuple[int, int, int, int, int]], later: int = 0) -> None:
        """Entries (group, item, role, expected, value) decided at the commit of step `commit`, applied at launch
        commit + LAG + `later`; an entry edited twice there keeps its first precondition and its last value."""
        due = self._edits.setdefault(commit + LAG + later, {})
        for g, i, r, expected, value in entries:
            index = int(np.ravel_multi_index((g, i, r), self.host.shape))
            due[index] = (due.get(index, (expected,))[0], value)

    def writes(self, launch: int) -> list[tuple[torch.Tensor, np.ndarray]]:
        """The device write (`before_launch`) of the edit list due at `launch`, if any."""
        due = self._edits.pop(launch, None)
        if not due:
            return []
        triples = np.array([list(due), *zip(*due.values(), strict=True)], dtype=np.int64)
        self._launched[launch] = triples
        return [(self._list[:, :len(due)], triples)]

    def apply(self, errors: torch.Tensor) -> None:
        """In the step's forward, before any resolver reads the map: scatter the launch's edits whose precondition
        holds, raise `errors` (OWNER) for the others, then empty the list (graph-safe: fixed shapes, unused entries
        aim at the no-op entry)."""
        index, expected, value = self._list
        now = self._flat[index]
        ok = now == expected.int()
        errors.bitwise_or_((~ok).any().int() * OWNER)
        self._flat.scatter_(0, index, torch.where(ok, value.int(), now))
        self._clear()

    def commit(self, step: int, records: np.ndarray, returned: bool = False, device: np.ndarray | None = None,
               empty: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """The host mirror after step `step`: the host edits launched by it, then the step's delta log `records`
        ((group, a, b): a took b's slots, b unmapped; (group, a, −2 − j): a took the group's empty slots j, popped;
        (group, −1, b): b unmapped, lent; (group, RETURN, 0): the lent slots returned there; a tenant's holds by slot
        value — (group, HOLD, b): b unmapped, its slots held; (group, TAKE, s): the empty entry whose first role's
        slot is s held, off the stack; (group, UNHOLD, s): that held entry on top of the stack), then — a step that
        `returned` its lent slots without a marker — every lent item's slots on top of its group's empty stack, in the
        order of their records; given the step's `device` map (as it stood after the step), the mirror is that; given
        its `empty` stacks ([groups, roles, items] slots, [groups] counts: exclusive tiers, whose whole-expert tail
        swaps lent slots between layers, docs/dev/v1-glm.md D8w), the mirror's stacks are those."""
        flat = self.host.reshape(-1)
        for launch in sorted(x for x in self._launched if x <= step):
            index, _, value = self._launched.pop(launch)
            flat[index] = value
        back: list[list[np.ndarray]] = [[] for _ in self.empty]
        for g, a, b in records.tolist():
            if a in (SPARE, OWN):                # (exclusive tiers: the step's map says where b went)
                continue
            if a == RETURN:                      # the lent slots came back here (`Lent`'s marker), before what follows
                self.empty[g] += back[g]
                back[g] = []
                continue
            if a in (HOLD, TAKE, UNHOLD):
                self._hold(g, a, b)
                continue
            if b <= -2:
                self.host[g, a] = self.empty[g][-2 - b]
                del self.empty[g][-2 - b:]
                continue
            if a >= 0:
                self.host[g, a] = self.host[g, b]
            elif returned:
                back[g].append(self.host[g, b].copy())
            self.host[g, b] = -1
        for g, slots in enumerate(back):
            self.empty[g] += slots
        if device is not None:                   # the step's map itself (exclusive tiers: the tier codes the device
            self.host[...] = device              # placed unlogged — demotions, keeps, parked lends — exact too)
        if empty is not None:
            slots, counts = empty
            self.empty = [[slots[g, :, j].copy() for j in range(int(counts[g]))] for g in range(len(self.empty))]

    def _hold(self, g: int, a: int, b: int) -> None:
        held, stack = self.held[g], self.empty[g]
        if a == HOLD:
            held[int(self.host[g, b, 0])] = self.host[g, b].copy()
            self.host[g, b] = -1
        elif a == TAKE:
            j = next(j for j, slots in enumerate(stack) if slots[0] == b)
            held[b] = stack.pop(j)
        else:
            stack.append(held.pop(b))

    def _clear(self) -> None:
        self._list[0].fill_(len(self._flat) - 1)
        self._list[1:].zero_()
