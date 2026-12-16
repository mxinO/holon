"""std.tiered.store@1: the engine's one tiered store of offloaded pieces (docs/dev/v1-offload.md D5) — slot classes with
VRAM arenas and host tiers, the residency map, the placement policy and its device state, the per-step row kinds,
counts and delta log.

A client (the MoE offload store, `std.moe.offload@1`) adds every piece while its model is finalized — (group, item,
role), its class and the checkpoint extents its bytes come from — and asks for each group's `DeviceResolver` when it
binds kernels. Then, through the engine's hooks:

- `before_materialize`: one VRAM pool for every class's arena — a fill pool growing to every piece, or the size
  `cache` pins — and per class a mapped host pool of the tier, filled from the extents; both pools' unit is the
  classes' common divisor, so a between-step copy of a piece is a MemOp of whole units; with `ring_lend = "tail"`
  the tail (docs/dev/v1-moe-prefill.md D11): its class and its slots, from the bytes the clients' passes take
  (`tail_bytes`);
- `after_materialize` (after every materialize): the policy seeds whole items within the pool's bytes (and each
  class's pinned slots: beside fill classes, a pinned class's hottest items first, so it gets them); then each
  class's arena `[S, unit]` is laid out in the pool — `top_k` null slots (zero weights, one per routing rank),
  `staging` slots, then the cache slots its seeded pieces fill —, the map reset to the tier and the seed copied in,
  the policy's device state zeroed;
- `before_launch`: the step's row kinds per token (decode and verify rows by the plan's `row_kind`, which the
  scheduler fills on every step it launches — a plan without it is refused; prefill rows the others, so a step's
  decode rows lie in its first expert pass; graph padding past them), written as far as this step's or the last
  one's tokens reach; the map edits due, which the step's first resolve applies, zeroing the step's counts, error
  words and delta log too (in the forward: in a graph, on the stream); the copies of two-phase swaps due;
- `after_commit`: the error words, the staging invariant (a layer's distinct misses fit its staging slots: F5a has no
  fallback; `misses` is the running maximum since the last materialize), the host mirror brought to the step (host
  edits launched by it, then the device's delta log), the route taps, then the policy's swaps from the step's counts.

A host policy's swap is two-phase (D4): decided at commit c, the outgoing item is unmapped at launch c + 2 (its
routes become misses), its slots are overwritten with the incoming item's bytes by a MemOp on the core's copy stream
after step c + 2's device work, and launch c + 2 + `LAND` waits for that copy before the incoming item is mapped
there. Every host edit carries the value it expects (a failed precondition stops the engine at that step's commit).
"""
from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import functools
import json
import math
import os
import pathlib
import sys
from collections.abc import Callable

import numpy as np
import torch
from holon.api import Extent, MemOp, OutOfUnits, Ref, RowKind

from . import files, fit
from . import move as moves
from .residency import LAG, ResidencyMap
from .resolver import ACTIVATION_LOAN, CPU_TASK, EXPERT_PREFETCH, TIERS, DeviceResolver
from .ring import ROUND_SLOTS, ROUNDS, Lent
from .tenancy import GRANT, Tenancy

PADDING, DECODE, PREFILL = 0, 1, 2           # row kinds (std.moe.kernels, `moe_resolve@1`)
ALIGN = 4096                                 # each class's arena starts at a multiple of it (and of the pool's unit)
RAM_HEAT = 0.999                             # RAM's heat decay a token under exclusive tiers (`moe.ram_heat`, GLM)
ROUNDS_BELOW = 8192                          # D8s: steps of fewer prompt tokens stage in rounds (a 32K step's
#                                              rounds serialize its gathers, ≈ 3% of its wall time, for ≈ 0 bytes)
ON_DEMAND = 32                               # landing rows a round of on-demand SSD reads at least (v1-glm.md D8f)
DEPTH = 2                                    # layers read ahead (D8f): layer g + DEPTH's set at layer g's end
READ_AHEAD_TOKENS = 2048                     # a prompt step reads ahead from this many prompt tokens (D8f)
LAND = 2                                     # d: launches between a swap's unmap and its map (D4)
LOG = 2                                      # the delta log's records per group, per item
FLOOR = 4                                    # F2: each group's hottest items before the global ranking
PROFILES = pathlib.Path(__file__).parent / "profiles"   # shipped routing profiles (docs/dev/v1-auto-config.md D4)
POLICY = "placement.lfu@1"                   # F11, the default where the RAM tier holds every expert (D10, §13)
LOAN_MARGIN, LOAN_SLACK = 1.6, 20 << 20      # a lent activation peak's room for the caching allocator's segments:
# a MemPool in use keeps its freed segments (torch releases a private pool's cache only when no one uses it), so a
# step's segments are 1.6-1.75x its allocated peak (FN §23.4; 2.35-2.74x before 168562e, §21.12). Against the profile's
# peak (since GLM step 6 what the allocator maps where that is more, ≈ 8-10% above the allocated peak at a full step)
# a lent step needed at most 1.50x its share (FN's 5080 lock, 2K-4K steps; GLM's 5090 deployment 1.07-1.12x at 24K-32K,
# `docs/dev/spikes/glm5/frag.py --loan-margin 1.0`); lent in proportion to the step's prompt tokens, its fixed costs (a
# prompt logprob step's head chunk, the mixers' sub-batch temporaries) in `moe.loan_fixed_mib`. A step past its loan
# takes the rest from the device (the loan's overflow)


@dataclasses.dataclass(eq=False)
class SlotClass:
    """Pieces of one role, ggml type and shape, from every group: an arena in the store's pool, a host pool."""

    name: str
    unit_bytes: int
    null: int                                   # null slots [0, null), then staging slots
    staging: int
    pieces: list[tuple[int, int, int, list[Extent]]] = dataclasses.field(default_factory=list)  # group, item, role
    cache: int | float | None = None            # pinned cache slots, or a fraction of its pieces (None: fill)
    host: object = None                         # its host tier's pool (`Tier.units`), from `before_materialize`
    held: int = 0                               # its RAM units (every piece but under an exclusive tier)
    pool: object = None                         # the store's arena pool, and where in it its arena lies (bytes,
    at: int = 0                                 # slots), from `after_materialize`: views of a pool's buffer are
    size: int = 0                               # made per use, so none outlives a materialize

    @property
    def max_slots(self) -> int:
        """Its arena's size when every piece is cached (`linear_experts_arena@1`'s `slots`)."""
        return self.null + self.staging + len(self.pieces)

    @property
    def cap(self) -> int:
        """The most cache slots it may have."""
        n = len(self.pieces)
        return n if self.cache is None else self.cache if isinstance(self.cache, int) else round(self.cache * n)

    def bytes(self, cached: int) -> int:
        return (self.null + self.staging + cached) * self.unit_bytes

    def slots(self) -> torch.Tensor:
        """The arena as [S, unit] bytes (valid until the next materialize)."""
        whole = self.pool.view(torch.uint8, (self.pool.capacity * self.pool.unit_bytes,))
        return whole[self.at:self.at + self.size * self.unit_bytes].view(self.size, self.unit_bytes)

    def units(self) -> torch.Tensor:
        """The host tier's pool as the device reads it, [units, unit] bytes (RAM units, then staging units)."""
        return self.host.device_view(torch.uint8, (self.host.capacity * self.host.unit_bytes // self.unit_bytes,
                                                   self.unit_bytes))

    def host_view(self) -> torch.Tensor:
        """The same pool as the host sees it."""
        return self.host.view(torch.uint8, (self.host.capacity * self.host.unit_bytes // self.unit_bytes,
                                            self.unit_bytes))

    def copy(self, unit: int, slot: int, after: int, lands_by: int) -> MemOp:
        """A MemOp copying host unit `unit` into arena slot `slot`, as whole units of the two pools."""
        per, base = self.unit_bytes // self.pool.unit_bytes, self.at // self.pool.unit_bytes
        run = np.arange(per)
        return MemOp(self.host.name, unit * per + run, self.pool.name, base + slot * per + run, after=after,
                     lands_by=lands_by)


class TieredStore:
    def __init__(self, ctx, *, name: str, items: int, roles: int, top_k: int, staging: int, prefill: int = 0,
                 ring_tokens: int = 0, ring_copy: str = "sm", ring_lend: str = "coldest", stream_tokens: int = 0,
                 lend_peak: str = "off", pipeline: int = 1, policy: Ref | str = "",
                 tiers: tuple[str, ...] = ("std.tiered.pinned@1",), cache: str = "", profile: str = "",
                 ram: str = "", read_ahead: int = 0, loan_fixed: int = 0, ram_heat: float | None = None,
                 loan_margin: float | None = None, loan_taper: tuple[int, int] | None = None,
                 loan_largest: float = 0.0, beside: str = "on", ram_min: float = 0.0) -> None:
        self.ctx, self.name, self.items, self.roles, self.top_k = ctx, name, items, roles, top_k
        # `loan_fixed` (`moe.loan_fixed_mib`): a lent step's loan is its share of the worst step's by its prompt tokens
        # plus these bytes (at least LOAN_SLACK) — a step's fixed costs (the mixers' sub-batch temporaries, the
        # prompt-logprob head's full-vocabulary chunks) do not shrink with its tokens, and a loan's overflow takes the
        # device's own memory, which the reserve does not hold (GLM step 5: 5K-8K-token steps with prompt logprobs ran
        # out of memory at the deployment's fraction)
        self._loan_fixed = max(loan_fixed, LOAN_SLACK)
        # `loan_margin` (`moe.loan_margin`): the lent peak's room for the allocator's segments (LOAN_MARGIN by default;
        # GLM's 32K steps need 1.07-1.12x). `loan_taper` (`moe.loan_taper`, (full, zero) prompt tokens): the fixed
        # bytes whole up to `full` tokens, falling linearly to LOAN_SLACK at `zero` (a large step's fixed costs fit its
        # share: GLM's 32K steps overflowed nothing with no fixed bytes, its 2K ones 768 MiB). `loan_largest`
        # (`moe.loan_largest`): under a whole-expert tail one loan range holds this share of a step's peak (its largest
        # allocation must fit a range: its share measured on the model, docs/dev/v1-glm.md §13 step 7; 0: no such need)
        loan_margin = LOAN_MARGIN if loan_margin is None else loan_margin
        if loan_margin < 1.0 or not 0.0 <= loan_largest <= 1.0:
            raise ValueError(f"{name}: moe.loan_margin {loan_margin} (at least 1) or moe.loan_largest {loan_largest} "
                             "(a share of the peak)")
        if loan_taper is not None and not 0 < loan_taper[0] < loan_taper[1]:
            raise ValueError(f"{name}: moe.loan_taper {loan_taper}: full,zero prompt tokens, full < zero")
        self._loan_margin, self._loan_taper, self._loan_largest = loan_margin, loan_taper, loan_largest
        self.loan_overflows, self.loan_overflow_most = 0, 0        # lent steps that overflowed; the most bytes
        self._read_ahead = read_ahead            # `moe.read_ahead` (D8f): landing rows a read-ahead set (0: default)
        # `ram_heat` (`moe.ram_heat`, docs/dev/v1-glm.md §7.4's lever 1, step 6): under exclusive tiers, RAM's victims —
        # for parking, keeps and demotions — by a long-memory heat of its own, decaying by this factor a decode token
        # (each routed expert of a token +1; seeded from the profile), not the policy's ≈ 12-token one: the decode after
        # a lending prompt then reads fewer long-term-warm experts back from the SSD (0: the policy's heat; None:
        # RAM_HEAT under exclusive tiers, as measured and kept there, else 0 — decided at the tables)
        if ram_heat is not None and not 0.0 <= ram_heat < 1.0:
            raise ValueError(f"{name}: ram_heat {ram_heat}: a decay factor a token in [0, 1)")
        self._ram_decay, self.ram_heat = ram_heat, None
        # `beside` (std.moe.offload's BESIDE, docs/dev/v1-glm.md D8g): under exclusive tiers an eager staging step's
        # gathers by copy engines beside the compute — "stage" (steps of ROUNDS_BELOW prompt tokens or more), "rounds"
        # (the smaller ones), "on" both, "off" neither; where the device's `expert_prefetch@1` copies from the host's
        # lists with runs (`copies`, per class: the parts' instance and the SSD rounds')
        if beside not in ("on", "stage", "rounds", "off"):
            raise ValueError(f"{name}: beside {beside!r}: on, stage, rounds or off")
        self._beside_modes = {"on": ("stage", "rounds"), "off": ()}.get(beside, (beside,))
        self.copies: dict[str, tuple] = {}
        self.reads: list[_Reads] = []            # exclusive tiers' SSD reads (`_bind_io`)
        self.halves = 1                          # the on-demand landing halves (two under D8g: ping-pong)
        self._beside = False                     # this step's gathers go beside the compute (D8g)
        self._readback: dict[str, torch.Tensor] | None = None
        self._unread = False                     # a call's lists read back, not yet taken by the host
        self._keys = 0                           # D8g's copy keys, one per start
        self._runs_host: dict[str, np.ndarray] = {}
        self._ahead, self.read_ahead_tokens = False, READ_AHEAD_TOKENS     # this step reads ahead; from how many
        self._ahead_signalled: set[int] = set()          # the layers whose read-ahead was signalled, not yet waited
        self.pending_demotions = None                   # a call's demotions not yet enqueued (D8t): (group, its
        #                                                 classes' gathers, their keywords): the next call enqueues them
        self._started, self._parked = False, None      # this step's device work begun (`start_step`); its parking
        # D8x (docs/dev/v1-glm.md): a short prompt step (below READ_AHEAD_TOKENS, no decode row, lending) parks its lent
        # experts in the idle read-ahead rows (`_rows`; the rows it took so far, on the device), its end due
        # (`_move_end`); the move into RAM that follows (`_move`, until every chunk is mapped; `_moved` the last one,
        # for its counts), its thread (`_mover`), its chunk and lag (`move_chunk`, `move_lag`), and the host's counts
        self._rows, self._rows_used, self._move_end = False, None, False
        self._move: moves.Move | None = None
        self._moved: moves.Move | None = None
        self._mover: moves.Mover | None = None
        self.move_chunk, self.move_first, self.move_lag = moves.CHUNK, moves.FIRST, moves.LAG
        self.move_stats = dict.fromkeys(("moves", "entries", "joins", "join_ns", "routed_before"), 0)
        # `staging`: slots for the graphed steps' misses; `prefill`: a prefill pass's (lent in its step when more, so
        # a pinned cache must be able to lend that many: else the staging slots hold them, as before D8);
        # `ring_tokens`: the prompt tokens of a step from which it streams through the ring (D8; 0: never)
        # `ring_copy`: the ring's copies on the device's SMs from its own tables ("sm"), or by copy engines from the
        # tables read back once per streaming step ("dma")
        self.staging, self.prefill, self.ring_tokens = staging, max(prefill, staging), ring_tokens
        # `stream_tokens`: a step of large passes (at least `ring_tokens` prompt tokens) streams every missing piece
        # from this many prompt tokens; below, it stages only its passes' routed misses into its lent slots (its tail
        # lent too)
        self.stream_tokens = stream_tokens
        # `pipeline` (FN step 7): a staging step's large passes fetch their misses in this many parts on a side stream,
        # each layer's resident entries computed first, then each part's as it lands (1: one fetch, then one pass).
        # Where every client pipelines its passes (`pipelining`), such a step lends its staging as a ring of parts
        # (`Lent`: twice a part of a layer's most absent pieces, each part's fetch after the part two before it ran)
        # and every pass of it pipelines (`pipelines`).
        self.pipeline, self._parts = pipeline, 1
        self._rounds = False                    # D8s: this staging step's misses go in rounds (`Lent`)
        self._lend_room: dict[str, int] = {}    # D8s: the slots each lending class lends (`after_materialize`)
        self.pipelining: list[Callable[[], bool]] = []       # per client: whether its passes always pipeline
        self._pipelining = False
        if ring_copy not in ("sm", "dma"):
            raise ValueError(f"{name}: ring_copy {ring_copy!r}: sm or dma")
        # `ring_lend`: what a streaming step lends — the policy's coldest whole experts ("coldest", D4), or first the
        # experts holding the last slots of the largest class arena, a contiguous range its clients' passes take their
        # buffers from (`tail`), then the coldest ("tail", docs/dev/v1-moe-prefill.md D11)
        if ring_lend not in ("coldest", "tail"):
            raise ValueError(f"{name}: ring_lend {ring_lend!r}: coldest or tail")
        self.ring_copy, self.ring_lend = ring_copy, ring_lend
        self.tail_bytes: list[Callable[..., int]] = []       # the bytes the clients' passes take from a tail
        #                                                      (their largest pass's; given a step's tokens, its)
        self._step_tail: tuple[int, int] | None = None       # a ring step's tail: the tail's last n it lends
        # `lend_peak` (FN step 7): a tail step's activations from the tail's last bytes (`lend_activations`, the core's
        # ActivationLender), so the engine reserves only the worst step that streams nothing
        # (`require`: as `on`, and the store raises where it would lend nothing: docs/dev/v1-glm.md D9)
        if lend_peak not in ("off", "on", "require"):
            raise ValueError(f"{name}: moe.lend_peak is off, on or require, not {lend_peak!r}")
        self.lend_peak, self._require_loan, self._asked = lend_peak != "off", lend_peak == "require", False
        self._loan, self._loan_bytes, self._loaned = None, 0, False
        self._loan_per_token, self._step_loan = 0.0, 0       # the loan's bytes per prompt token; this step's
        self._peak_per_token = 0.0                           # the profile's peak per prompt token (no margin)
        self.tail: tuple[int, int] | None = None             # (class index, its last n slots): set at materialize
        # D8w (docs/dev/v1-glm.md), exclusive tiers: the whole-expert tail's other classes, {class index: its last m
        # slots}, beside the tail's class; a tail step's own share of them; its loan's bytes in the tail's class
        self.tail_down: dict[int, int] = {}
        self._step_down: dict[int, int] = {}
        self._step_gu_loan = 0
        self._own_tail: tuple[int, int] | None = None        # a staging layout's own tail: (byte offset, bytes)
        self._fetch_streams: dict[bool, torch.Stream] = {}
        self._auxiliary: set[int] = set()                   # an auxiliary model's groups (`mark_auxiliary`)
        # `ram`: the RAM tier's units per class, or `fit` (docs/dev/v1-glm-ram.md D1, `fit.py`): one share of every
        # class sized from the host budget at the first `before_materialize`, the tier made again with its units
        self._fit, self._tier_refs, self._keeps = ram.strip() == "fit", tiers, staging
        self._ram_min = ram_min                  # GiB: `fit`'s exclusive tiers refuse a host below it (the model's)
        if "fit" in ram and not self._fit:
            raise ValueError(f"{name}: moe.ram {ram!r}: fit is the whole value (one share of every class)")
        self.tiers = [ctx.unit(Ref(t), ram="" if self._fit else ram) for t in tiers]
        if not 1 <= len(self.tiers) <= 2 or not self.tiers[0].device_readable or \
                any(t.device_readable for t in self.tiers[1:]) or (self._fit and len(self.tiers) < 2):
            raise NotImplementedError(f"{name}: a device-readable host tier, then at most one file tier (with moe.ram "
                                      f"fit, one), not {list(tiers)}")
        self.exclusive = False                  # RAM holds fewer pieces than the store (D10): decided at the bind
        #                                         (`fit`: at the first `before_materialize`)
        self.share: float | None = None         # `fit`'s share f (1.0: every piece, inclusive), once solved
        self.io = None                          # exclusive tiers' I/O worker (`cpu_task@1`), bound in the build
        ref = policy if isinstance(policy, Ref) else Ref(policy or POLICY)    # POLICY: the one tier holds every expert
        self.policy, self.policy_ref = ctx.unit(ref, items=items, roles=roles), ref.target       # (pinned, inclusive)
        self._cache, self._profile = _parse_cache(cache), profile
        self.classes: dict[str, SlotClass] = {}
        self.groups: dict[int, dict[int, SlotClass]] = {}       # group -> role -> its class
        self.residency: ResidencyMap | None = None              # the device tables, made at `before_materialize`
        self.resolvers: list[DeviceResolver] = []
        self._watched: list[torch.Tensor] = []                  # kernels' error words watched before the tables
        o = ctx.options
        verify = o.get("max_verify_tokens", o.get("max_seqs", 1) * (1 + o.get("max_draft_tokens", 0)))
        tokens = max(o.get("max_step_tokens", 1), verify)
        self._kinds, self._written = np.zeros(tokens, dtype=np.uint8), 0     # host side; the prefix not PADDING
        self.kinds = ctx.static(f"{name}.kinds", (tokens,), torch.uint8)
        self._decode = ctx.static(f"{name}.decode_kinds", (tokens,), torch.uint8)    # DECODE throughout (sub-steps)
        self._decode_set = False
        self.step, self.step_tokens = -1, 0     # the step being launched and its tokens (`before_launch`)
        self.misses = ctx.static(f"{name}.misses", (1,), torch.int32)   # the step's most (`moe_resolve@1`)
        self.errors = ctx.static(f"{name}.errors", (1,), torch.int32)   # `moe_resolve@1`'s, zeroed each step
        self.edit_errors = ctx.static(f"{name}.edit_errors", (1,), torch.int32)   # host edits' preconditions
        self.peak_misses = 0                    # the most distinct misses a layer had (`misses`, at commits)
        # Route taps: (step, record) at each commit; the record holds the step's routing `counts` [G, E] of decode
        # and verify rows, the experts any of its rows `routed` [G, E] (bool) and its victims' `scope` (what the call
        # holding its decode rows routed, under a variant), the delta log's `records` [n, 3] and,
        # when it borrowed slots (its empty ones, then lent), its `lends` (per call, its need per class: row 0 the
        # tail's, n at its class (D11; zero without one), then each `lend(need)` round's; else None).
        self.taps: list[Callable[[object, dict], None]] = []
        self._copies: dict[int, list[MemOp]] = {}               # launch -> the swaps' copies handed in then
        self._mode: str | None = None                           # the step being launched borrows: ring or stage
        self._borrowing: dict[int, str] = {}                    # step -> how it borrowed (its forward), until commit
        self.lending = False                                    # the layout lends (`after_materialize`)
        self.lent: Lent | None = None                           # its lent slots, from its first resolve to its end
        self.borrowed = {"ring": 0, "stage": 0}                 # steps that borrowed slots, by use (since a seed)
        # `std.tenants@1`'s host (docs/dev/v1-arena-tables.md): tenants' tables in the arena (`tenancy.py`); the step's
        # lend of S (the tail's class, its slots [lo, hi): `Lent`'s call 0), each class's S range [s_ends, s_tops) (not
        # lent to a step lending S's ring and staging; empty where S is not)
        self.tenancy = Tenancy(self, ctx)
        self._lends: tuple[int, int, int] | None = None
        self._step = -1                                 # the step launching (`before_launch`; none yet)
        self.s_ends: torch.Tensor | None = None
        self.s_tops: torch.Tensor | None = None

    # -- while the model is finalized and bound ------------------------------------------------------------------------
    def add(self, group: int, item: int, role: int, cls: str, unit_bytes: int, extents: list[Extent]) -> SlotClass:
        """One piece: role `role` of item `item` of group `group`, in class `cls` (`unit_bytes` each), its bytes the
        concatenation of `extents`."""
        if self.residency is not None:
            raise RuntimeError(f"{self.name}: pieces added after the device tables were made (at materialize)")
        c = self.classes.setdefault(cls, SlotClass(cls, unit_bytes, self.top_k, self.staging,
                                                   cache=_cache_of(self._cache, cls)))
        if c.unit_bytes != unit_bytes or sum(e.nbytes for e in extents) != unit_bytes:
            raise ValueError(f"{self.name}: class {cls} has {c.unit_bytes}-byte units, not {unit_bytes} "
                             f"({sum(e.nbytes for e in extents)} in the extents)")
        if self.groups.setdefault(group, {}).setdefault(role, c) is not c:
            raise ValueError(f"{self.name}: group {group}'s role {role} in two classes")
        c.pieces.append((group, item, role, extents))
        return c

    def resolver(self, group: int) -> DeviceResolver:
        """Group `group`'s resolver. Its device tables come at `before_materialize` (`_tables`), when every group has
        added its pieces: an auxiliary model's (an MTP layer's experts, FN D12a) are added after the target's kernels
        are bound."""
        self.resolvers.append(DeviceResolver(self.ctx, self, group, [self.groups[group][r] for r in range(self.roles)]))
        if self.ring_lend == "tail" and not hasattr(self.resolvers[0].resolve, "lend_tail"):
            raise ValueError(f"{self.name}: ring_lend tail (moe.ring_lend): {self.policy_ref}'s resolve "
                             f"({self.policy.resolve_variant or 'moe_resolve@1'}) does not lend a tail (`lend_tail`)")
        if self._fit:                            # B-R10: exclusive tiers' kernels and I/O worker bound in the build
            self._exclusive_kernels()            # whatever f turns out to be (idle at f ≥ 1); the tables after it
            self._bind_io(self.resolvers[-1])
        elif self.residency is not None or any(self.tiers[0].holds(c.name, len(c.pieces)) < len(c.pieces)
                                               for c in self.classes.values()):
            self._tables()                       # exclusive tiers bind their I/O worker in the build: no later group
        return self.resolvers[-1]

    def _tables(self) -> None:
        """The device tables of every group added, then each resolver attached to its group's."""
        if self.residency is None:
            aux = {c.name for g in self._auxiliary for c in self.groups[g].values()} - \
                {c.name for g in self.groups if g not in self._auxiliary for c in self.groups[g].values()}
            pinned = [c.cap for c in self.classes.values() if c.cache is not None and c.name not in aux]
            for c in self.classes.values():     # (under `fit` every piece until f is solved: `_fit_tier`)
                c.held = self.tiers[0].holds(c.name, len(c.pieces))
            self.exclusive = self.exclusive or any(c.held < len(c.pieces) for c in self.classes.values())
            if self.exclusive and self._auxiliary:   # (a set share's; `before_materialize` refuses `fit`'s)
                raise OutOfUnits(f"{self.name}: RAM holds a share of the experts only (exclusive tiers), which take no "
                                 "auxiliary model's experts (a drafter's head: docs/dev/v1-glm-ram.md m8; its calls "
                                 "run in the step's tail graph, after the target's moves would have to join: "
                                 "docs/dev/v1-graph-mem.md D4): serve without speculation (--max-draft-tokens 0) "
                                 "or with RAM holding every expert")
            if self._ram_decay is None:
                self._ram_decay = RAM_HEAT if self.exclusive else 0.0
            ranked = self.policy.device_owned and getattr(self.policy, "heat", None) is not None
            if self.exclusive and (len(self.tiers) < 2 or not (ranked or getattr(self.policy, "frozen", False))):
                raise NotImplementedError(f"{self.name}: RAM holds fewer pieces than the store: a slower tier must "
                                          f"hold the rest, and the policy ({self.policy_ref}) own the cache on the "
                                          "device naming the heat it ranks by, or never edit it (host edits would "
                                          "copy from RAM units the graph moves)")
            if not self.policy.device_owned or any(cap < self.prefill for cap in pinned):
                # A host policy lends two-phase (not built), a small pinned cache cannot lend a pass's staging: the
                # staging slots hold a prefill pass's misses, and no step streams.
                self.ring_tokens = 0
                self.staging = self.prefill
                for c in self.classes.values():
                    c.staging = self.prefill
            # Exclusive tiers lend a prompt step its staging (docs/dev/v1-glm.md D8b+e): a lent expert leaves VRAM,
            # parked in RAM (its slots copied into its units first) or for the SSD (the file always holds it: `_park`).
            # Its large steps stage (`before_launch`): the ring copies RAM units only, and an SSD-only piece has none.
            self._order = {g: n for n, g in enumerate(sorted(self.groups))}
            shape = (len(self._order), self.items, self.roles)
            self.residency = ResidencyMap(self.ctx, self.name, shape)
            self.host_units = self.ctx.static(f"{self.name}.host", shape, torch.int32)
            self.counts = self.ctx.static(f"{self.name}.counts", shape[:2], torch.int32)
            self.limits = self.ctx.static(f"{self.name}.limits", (len(self._order), self.roles), torch.int32)
            self.state = {n: self.ctx.static(f"{self.name}.state.{n}", (len(self._order), *s), getattr(torch, dtype))
                          for n, (s, dtype) in self.policy.device_state().items()}
            self.routed = self.ctx.static(f"{self.name}.routed", shape[:2], torch.int32)
            # a call without a CPU share (`moe_resolve@1`'s `plan`, `jobs`): it takes nothing, its table unread
            self.no_plan = self.ctx.static(f"{self.name}.no_plan", (self.items + 1,), torch.int32)
            self.no_jobs = self.ctx.static(f"{self.name}.no_jobs", (1, 4), torch.int32)
            # The delta log, a region per group: a step's records of a group are its admissions (at most its misses,
            # E − R for R resident), its lent items (at most R) and the lent slots' returns (at most as many): 2E bound
            # them, and one more for the returned slots' marker (`Lent`; + a sink row for `lend`'s scatter).
            log = self.ctx.static(f"{self.name}.delta", (shape[0], LOG * self.items + 2, 3), torch.int32)
            self.delta, self.n_delta = log[:, :-1], self.ctx.static(f"{self.name}.n_delta", shape[:1], torch.int32)
            self._log = log
            self.telemetry = {"counts": self.counts, "routed": self.routed, "misses": self.misses,
                              "errors": self.errors, "edit_errors": self.edit_errors, "delta": self.delta,
                              "n_delta": self.n_delta}
            if self.exclusive:                   # the step's map: the host mirror's tier codes (`moe_tiers@2` and
                self.telemetry["map"] = self.residency.device          # a parked lend place pieces unlogged)
            self.zeroed = [self.counts, self.routed, self.misses, self.errors, self.edit_errors, self.n_delta]
            self.ring = self.ctx.static(f"{self.name}.ring", shape, torch.int32)      # this step's ring slots
            self.empty = self.ctx.static(f"{self.name}.empty", (shape[0], self.roles, self.items), torch.int32)
            self.n_empty = self.ctx.static(f"{self.name}.n_empty", shape[:1], torch.int32)
            if self.exclusive:                   # the step's empty stacks too: a whole-expert tail's compaction
                self.telemetry |= {"empty": self.empty, "n_empty": self.n_empty}     # swaps slots between layers
            if self.tenancy.debug:               # (§6's invariants: the mirror is the step's map and stacks; a
                self.telemetry |= {"map": self.residency.device, "empty": self.empty, "n_empty": self.n_empty} | (
                    {"spare": self.state["spare"]} if "spare" in self.state else {})    # policy's spares, F10's)
            # A borrowing step's tables (`Lent`, on the device): the empty slots it found, the lent experts' slots and
            # `lend` call, each call's need per class, each class's pool of lent slots, the ring's copies, the stage
            # lists, and whether the ring held (else the step staged) with the stage width its misses had.
            n_classes = len(self.classes)
            self.n_before = self.ctx.static(f"{self.name}.n_before", shape[:1], torch.int32)
            self.lent_slots = self.ctx.static(f"{self.name}.lent_slots", shape, torch.int32)
            self.lent_call = self.ctx.static(f"{self.name}.lent_call", shape[:2], torch.int32)
            self.lend_needs = self.ctx.static(f"{self.name}.lend_needs", (1 + ROUNDS, n_classes), torch.int64)
            self.pool = self.ctx.static(f"{self.name}.pool", (n_classes, 2 * self.roles * math.prod(shape[:2]) + 1),
                                        torch.int32)
            self.ring_fetch = self.ctx.static(f"{self.name}.ring_fetch", (shape[0], self.roles, 2, self.items),
                                              torch.int32)
            self.ring_n = self.ctx.static(f"{self.name}.ring_n", (shape[0], self.roles), torch.int32)
            self.stage_tab = self.ctx.static(f"{self.name}.stage_tab", (shape[0], self.roles, self.prefill),
                                             torch.int32)
            self.ring_ok = self.ctx.static(f"{self.name}.ring_ok", (1,), torch.int32)
            pinned = self.ctx.device.type == "cuda"         # "dma": the copy list read back into pinned memory
            self.ring_host = (torch.empty(self.ring_fetch.shape, dtype=torch.int32, pin_memory=pinned),
                              torch.empty(self.ring_n.shape, dtype=torch.int32, pin_memory=pinned))
            self.stage_width = self.ctx.static(f"{self.name}.stage_width", (1,), torch.int32)
            self.telemetry |= {"lends": self.lend_needs, "ring_ok": self.ring_ok, "stage_width": self.stage_width}
            # The staging slots' list: a graphed step's, or (a layout too small to lend) a prefill pass's.
            self.stages = {n: self.ctx.static(f"{self.name}.stage.{n}", (self.roles, n), torch.int32)
                           for n in {self.staging, self.prefill}}
            self.layer_classes = [[self.groups[g][r] for r in range(self.roles)] for g in self.layers]
            if self.exclusive:
                self._exclusive_tables(shape)
            elif self._ram_decay and not self._fit:          # (`fit` at f ≥ 1: RAM's heat unused, as the tiers)
                raise ValueError(f"{self.name}: moe.ram_heat ranks an exclusive RAM tier: set moe.tiers to one")
            self.prefetch = {}
            for c in self.classes.values():
                facts = {"unit_bytes": c.unit_bytes}
                self.prefetch[c.name] = self.ctx.select_kernel(
                    EXPERT_PREFETCH, site=f"std.tiered[{self.name}].{c.name}", **(facts | {"copy": self.ring_copy})
                ).impl(self.ctx, **facts, copy=self.ring_copy)
            for errors in self._watched:
                self.watch(errors)
        for r in self.resolvers:
            if r.group is not None:
                continue
            g = self._order[r.group_id]
            r.attach(g, {n: t[g] for n, t in self.state.items()})
            if self.exclusive:
                self._bind_io(r)
                self.ahead_slots[g] = r.ahead_slot

    def _bind_io(self, r: DeviceResolver) -> None:
        """Group r's SSD reads, copy tasks on the I/O worker, bound in the build (the worker starts after it; the tasks
        are made at the seed): on demand (urgent), D8g's second landing half's (its own request table, A G2-M1), and
        its read-ahead set's."""
        if not r.io_slots:
            reads = [_Reads(self, r, half=h) for h in range(self.halves)] + [_Reads(self, r, ahead=True)]
            self.reads += reads
            r.io_slots = tuple(self.io.bind(x, urgent=True) for x in reads[:-1])
            r.io_slot, r.ahead_slot = r.io_slots[0], self.io.bind(reads[-1])

    def _exclusive_kernels(self) -> None:
        """The exclusive tiers' kernels: `moe_tiers@2`, the I/O worker (cpu_task@1, `io`: an engine's shared object,
        made in the build) and D8g's copy engines (`copies`), once."""
        if self.io is not None:
            return
        classes = list(self.classes.values())
        facts = {"experts": self.items, "top_k": self.top_k, "roles": self.roles}
        self.tier_op = self.ctx.select_kernel(TIERS, site=f"std.tiered[{self.name}]", **facts).impl(self.ctx, **facts)
        self.io = self.ctx.select_kernel(CPU_TASK, site=f"std.tiered[{self.name}].io", pool="io").impl(self.ctx,
                                                                                                       pool="io")
        # D8g: per class two copy-engine instances (the hits' and RAM's parts, the SSD rounds': each its own stream),
        # where the device's `expert_prefetch@1` copies from the host's lists with landing rows' runs
        dma = [{"unit_bytes": c.unit_bytes, "copy": "dma"} for c in classes]
        if self._beside_modes and all(self.ctx.candidates(EXPERT_PREFETCH, f) for f in dma):
            site = f"std.tiered[{self.name}]"
            pick = [[self.ctx.select_kernel(EXPERT_PREFETCH, site=f"{site}.{c.name}.{use}", **f).impl(self.ctx, **f)
                     for use in ("parts", "rounds")] for c, f in zip(classes, dma, strict=True)]
            if all(getattr(i, "runs", False) for p in pick for i in p):
                self.copies = {c.name: tuple(p) for c, p in zip(classes, pick, strict=True)}
                self.halves = 2

    def _exclusive_tables(self, shape: tuple[int, int, int]) -> None:
        """The exclusive tiers' device tables (`moe_tiers@2`'s; RAM's units' at `before_materialize`, once `fit` has
        solved its share), after their kernels."""
        self._exclusive_kernels()
        classes = list(self.classes.values())
        static = functools.partial(self.ctx.static, dtype=torch.int32)
        self.piece = static(f"{self.name}.piece", shape)
        self.classes32 = static(f"{self.name}.classes32", (shape[0], self.roles))
        self.capacity = static(f"{self.name}.capacity", (len(classes),))
        self.call_start = static(f"{self.name}.call_start", (1,))
        # A call's moves (its demotions, then its admitted staged pieces): two tables, a call's by its group's parity.
        # Under a policy with spares (F10: `exclusive_flag`) an admitted piece never lands in a slot its call demotes,
        # so its moves run on a stream of their own (step 7: ≈ 10.8 ms a decode token of the 5090's on the main
        # stream): its admissions first — the next call writes the staging slots they read only after them
        # (`admitted`) —, then its demotions (SM copies: the lists are the device's); the next call but one rewrites
        # its table only after them (`moved`); the step's last call joins the stream back.
        self.moves = [static(f"{self.name}.moves.{i}", (self.roles, 4, self.prefill)) for i in range(2)]
        self.n_moves = [static(f"{self.name}.n_moves.{i}", (self.roles, 2)) for i in range(2)]
        self.moves_async = getattr(self.policy, "exclusive_flag", None) is not None
        # (device-generic events: the waits are on `torch.accelerator`'s streams, whose `wait_event` ignores a
        # CUDA-typed event: scripts/ci/check_events.py)
        self.admitted, self.moved = (torch.Event(device=self.ctx.device),
                                     [torch.Event(device=self.ctx.device), torch.Event(device=self.ctx.device)])
        self.recorded: set = set()              # the fences recorded in this step (the last step's moves joined it:
        #                                         a wait on an earlier one is moot, and a graph cannot capture it)
        # SSD reads' landing (docs/dev/v1-glm.md D8f): A_od rows a class (at least a graphed step's misses), a call's
        # j-th SSD miss in row j % A_od in its round ⌊j / A_od⌋; the request rows `moe_tiers@2` writes, a round's copied
        # into the I/O worker's view before its signal
        self.landing_rows = min(max(ON_DEMAND, self.staging), self.prefill)
        # read-ahead sets (prompt steps of READ_AHEAD_TOKENS and no decode rows): DEPTH sets of A_ra rows after the
        # on-demand ones, set g % DEPTH layer g's: the first A_ra of its SSD-only set, lowest ids first
        self.ahead_rows = min(self._read_ahead or self.staging, self.items)
        self.ahead_map = static(f"{self.name}.ahead", (shape[0], self.items))      # a layer's read-ahead row, or −1
        # D8x: the rows a short prompt step's parking took so far; the move's counts (experts parked in rows, paired
        # with a victim, mapped, reconciled: routed into another tier before their chunk was mapped)
        self._rows_used = static(f"{self.name}.rows_used", (1,))
        self.move_counts = self.ctx.static(f"{self.name}.move_counts", (3,), torch.int64)
        # the move's table (+ a sink row: phase 1 runs in a lent step, so nothing it keeps may come from the loan), and
        # phase 3's operands by entry and role, made at phase 1: the map's and `host_units`' flat index, `owner`'s
        # (int64); the expert and its unit (int32)
        room = DEPTH * self.ahead_rows
        self._move_table = static(f"{self.name}.move_table", (room + 1, 2 + self.roles))
        self._move_at = self.ctx.static(f"{self.name}.move_at", (2, room + 1, self.roles), torch.int64)
        self._move_add = static(f"{self.name}.move_add", (2, room + 1, self.roles))
        self._move_host = None                   # its pinned host copy and count (at the first move)
        self.ahead_slots: dict[int, int] = {}    # each layer's read-ahead slot on the I/O worker
        self.landing: dict[str, tuple] = {}
        self.runs: dict[str, object] = {}
        self.ssd = static(f"{self.name}.ssd", (self.roles, 2, self.prefill))
        self.n_ssd = static(f"{self.name}.n_ssd", (self.roles,))
        self.n_ram = static(f"{self.name}.n_ram", (self.roles,))
        self.io_rows = static(f"{self.name}.io_rows", (self.roles, 1 + self.prefill, 3))
        self.hit = static(f"{self.name}.hit", (self.roles, 2, self.prefill))       # misses read ahead (row, slot)
        self.n_hit = static(f"{self.name}.n_hit", (self.roles,))
        self.heat = self.state.get(getattr(self.policy, "heat", None) or "")
        if self._ram_decay:                      # RAM's own long-memory heat (`moe.ram_heat`), what RAM ranks by
            self.ram_heat = self.ctx.static(f"{self.name}.ram_heat", shape[:2], torch.float32)
            self._ram_decay_t = self.ctx.static(f"{self.name}.ram_decay", (1,), torch.float32)
            self.heat = self.ram_heat
        self.parked = 0                          # lent experts parked in RAM, so far (from each commit's map)

    @property
    def layers(self) -> list[int]:
        """The group (layer) ids, in map order: row g of the map, the counts and the records is layer `layers[g]`."""
        return sorted(self.groups)

    def watch(self, errors: torch.Tensor) -> None:
        """A kernel's error word (`linear_experts_arena@1`'s `errors`): zeroed each step, a commit that finds it set
        stops the engine."""
        if self.residency is None:              # before the tables: kept until `_tables`
            self._watched.append(errors)
        elif not any(errors is t for t in self.zeroed):
            self.telemetry[f"kernel_errors.{len(self.zeroed) - 6}"] = errors
            self.zeroed.append(errors)

    # -- engine hooks -------------------------------------------------------------------------------------------------
    def before_materialize(self, ctx) -> None:
        """The tiers take their storage (the RAM tier its pool, filled when it holds every piece; under exclusive tiers
        after the store's own I/O pools), the arena pool is requested, and under exclusive tiers the I/O tables. `fit`
        decides here whether the tiers are exclusive (docs/dev/v1-glm-ram.md D1, B-R10)."""
        if self._fit:                            # f ≥ 1 (every piece fits beside the reserve): the lock's store
            total = sum(len(c.pieces) * c.unit_bytes for c in self.classes.values())
            self.exclusive = not fit.whole(fit.budget(self.ctx, self.name), total)
            if self.exclusive:
                fit.minimum(self.ctx, self.name, self._ram_min, total)
            if self.exclusive and self._auxiliary:
                raise OutOfUnits(f"{self.name}: moe.ram=fit: the host holds a share of the experts only (exclusive "
                                 "tiers), which take no auxiliary model's experts (a drafter's head: "
                                 "docs/dev/v1-glm-ram.md m8): `holon serve` serves without speculation next "
                                 "(--max-draft-tokens 0), its decode slower by the drafter's gain (the model's spill "
                                 "note gives it)")
        self._tables()
        classes = list(self.classes.values())
        self.granule = functools.reduce(math.gcd, (c.unit_bytes for c in classes))     # both pools' unit
        self._align = math.lcm(self.granule, ALIGN)
        for c in classes:
            if not 0 <= c.cap <= len(c.pieces):
                raise ValueError(f"{self.name}: class {c.name}: {c.cap} cache slots of {len(c.pieces)} pieces")
            for t in self.tiers[1:]:
                t.prepare(ctx, c.name, c.unit_bytes, [x for *_, x in c.pieces])
        if self.exclusive:                       # (SSD reads land in landing rows of their own)
            self._io_pools(ctx, classes)
        if self._fit:
            self._fit_tier(classes)
        for c in classes:
            self.tiers[0].prepare(ctx, c.name, c.unit_bytes, [x for *_, x in c.pieces], staging=0,
                                  granule=self.granule)
            c.host = self.tiers[0].units(c.name)
        host = np.full(self.residency.host.shape, -1, dtype=np.int32)
        if not self.exclusive:                   # inclusive: piece i in unit i, for good
            for c in classes:
                for piece, (g, i, r, _) in enumerate(c.pieces):
                    _, host[self._order[g], i, r] = self.tiers[0].read(c.name, piece)
        # One fill pool, pinned or not, so both profile the same minimum and grow above the paged floor alike (a fill's
        # counts then pin exactly): its minimum caches nothing and cannot lend, so that layout stages a prefill pass
        # (after_materialize); a pinned arena short of its pinned size is refused at the first launch (before_launch).
        # A layout that stages also keeps the tail's bytes for the large passes' buffers (`own_tail`), so the startup
        # profile's worst step — on this minimum — takes them from the pool, not from the activations it measures.
        self.class_table = np.array([[classes.index(self.groups[g][r]) for r in range(self.roles)]
                                     for g in self._order])
        self._class_index = torch.from_numpy(self.class_table).to(self.ctx.device)
        self.tail = self._tail(lambda c: c.cap)
        self.tail_down = self._down(self.tail[1], lambda c: c.cap) if self.tail else {}
        self.tenancy.admit(ctx)                 # (R and S at their maximum: in the own tail of the minimum layout)
        least = sum((c.null + self.prefill) * c.unit_bytes for c in classes) + self._align * len(classes) + \
            self._own_bytes()
        most = sum(c.bytes(c.cap) for c in classes) + self._align * len(classes)
        self.arena = ctx.pool(f"{self.name}.arena", unit_bytes=self.granule, min_units=-(-least // self.granule),
                              pref_units=-(-(most + self.tenancy.nbytes) // self.granule), fill=True)   # (R and S held)
        self._pinned = -(-most // self.granule) if all(c.cache is not None for c in classes) else None
        self._host = host
        self.host_units.copy_(torch.from_numpy(host))
        if self.exclusive:
            piece = np.zeros(self.residency.host.shape, dtype=np.int32)
            for c in classes:
                for n, (g, i, r, _) in enumerate(c.pieces):
                    piece[self._order[g], i, r] = n
            self._pieces = dict.fromkeys(self.classes, piece)
            self.piece.copy_(torch.from_numpy(piece))
            self.classes32.copy_(torch.from_numpy(self.class_table.astype(np.int32)))
            # each class's RAM units (`owner`: their pieces), as many as it holds (`fit`'s share solved by now); the
            # demotions run beside the next call too: it never gives a unit the previous call demoted into to a
            # displacement (a keep the I/O worker writes from the host would race that copy): `moe_tiers@2`'s stamps
            static = functools.partial(self.ctx.static, dtype=torch.int32)
            self.owner = static(f"{self.name}.owner", (len(classes), max(c.held for c in classes)))
            self.tier_stamps = {"stamp": static(f"{self.name}.stamp", tuple(self.owner.shape)),
                                "clock": static(f"{self.name}.clock", (1,))} if self.moves_async else {}
            self.capacity.copy_(torch.tensor([c.held for c in classes], dtype=torch.int32))
            # a lent expert's parking (`_park`): the groups of each class signature, each class's fetch (slot → unit)
            self._signatures = [torch.from_numpy((self.class_table == row).all(1)).to(ctx.device)
                                for row in np.unique(self.class_table, axis=0)]
            self._class_fetch = {name: f for r in self.resolvers for name, f in r.fetches().items()}
            self._ram = {c.name: np.full(c.held, -1) for c in classes}      # what each RAM unit holds (host's view)

    def _io_pools(self, ctx, classes: list[SlotClass]) -> None:
        """Exclusive tiers' own host pools (before the RAM tier's: `fit` sizes it from what they leave): a round's
        request rows and the read-ahead sets', each class's descriptors and their runs, the landing rows a role."""
        rows = 3 * (1 + self.landing_rows)                         # a round's request rows, the worker's view
        self.io_pool = ctx.pool(f"{self.name}.io", unit_bytes=4 * rows, min_units=self.halves * self.roles,
                                pref_units=self.halves * self.roles, device="host", mapped=True)   # (a half's)
        rows = 3 * (1 + self.ahead_rows)                           # each read-ahead set's request rows
        self.ahead_pool = ctx.pool(f"{self.name}.io_ahead", unit_bytes=4 * rows, min_units=DEPTH * self.roles,
                                   pref_units=DEPTH * self.roles, device="host", mapped=True)
        self.descriptors, shape, n_rows = {}, {}, self.landing_rows * self.halves + DEPTH * self.ahead_rows
        self.piece_runs = {}                     # D8g: each piece's runs in a landing row (the I/O worker's rule)
        self.canon_runs, self._canon_dev = {}, {}        # D8x: a parked row's (its piece as a slot holds it)
        for c in classes:
            rows = []
            for n in range(len(c.pieces)):
                kind, extents = self.tiers[1].read(c.name, n)
                if kind != "pread":                      # the copy task's one kind (a page-cache tier: O_DIRECT off)
                    raise ValueError(f"{self.name}: {type(self.tiers[1]).__name__} read "
                                     f"{c.name}'s piece {n} as {kind!r}: a file tier's descriptors are 'pread' "
                                     "extents (fd, O_DIRECT, offset, nbytes)")
                rows.append([tuple(x) for x in extents])
            width = max(map(len, rows))
            self.descriptors[c.name] = torch.tensor([x + [(0, 0, 0, 0)] * (width - len(x)) for x in rows],
                                                    dtype=torch.int64)
            self.piece_runs[c.name] = _runs(self.descriptors[c.name].numpy())
            self.canon_runs[c.name] = _canonical(self.descriptors[c.name].numpy())
            self._canon_dev[c.name] = torch.from_numpy(self.canon_runs[c.name]).to(ctx.device)
            shape[c.name] = (c.pieces[0][2], max(sum(_superset(x) for x in piece) for piece in rows))
            self.runs[c.name] = ctx.pool(f"{self.name}.runs.{c.name}", unit_bytes=16 * width,
                                         min_units=n_rows, pref_units=n_rows, device="host", mapped=True)
        # landing rows (docs/dev/v1-glm.md D8f): every SSD read lands there, each extent's aligned superset in place
        # (the class's runs, above); one pool a role — a layer's role is of one class, so its classes share it
        # (step 1's review C S1-m2) —, its rows as wide as its classes' widest piece's supersets: every class
        # reads row j at the same bytes (a narrower class's pieces in its first bytes)
        for role in sorted({r for r, _ in shape.values()}):
            row = max(w for r, w in shape.values() if r == role)
            pool = ctx.pool(f"{self.name}.landing.{role}", unit_bytes=row, min_units=n_rows, pref_units=n_rows,
                            device="host", mapped=True)
            for name, (r, _) in shape.items():
                if r == role:
                    self.landing[name] = (pool, row)
        self._io_bytes = {p.name: p.capacity * p.unit_bytes for p in {id(p): p for p in (
            self.io_pool, self.ahead_pool, *self.runs.values(), *(q for q, _ in self.landing.values()))}.values()}

    def _fit_tier(self, classes: list[SlotClass]) -> None:
        """`fit`'s share, solved once (docs/dev/v1-glm-ram.md D1, D2): under exclusive tiers from the host memory the
        store's own pools leave, the RAM tier made again with its units and checked just before its pool; f = 1 where
        every piece fits (inclusive: the I/O worker bound in the build stays idle)."""
        if not self.exclusive:
            self.share = 1.0
            for reads in self.reads:
                reads.idle()
            print(f"holon: {self.name}: moe.ram=fit: every expert in RAM")
            return
        left = fit.budget(self.ctx, self.name)
        self.share, held = fit.share(self.name, left, {c.name: (len(c.pieces), c.unit_bytes) for c in classes},
                                   self._keeps, self._io_bytes)
        self.tiers[0] = self.ctx.unit(Ref(self._tier_refs[0]), ram=",".join(f"{k}={n}" for k, n in held.items()))
        pinned = sum(held[c.name] * c.unit_bytes for c in classes)
        fit.recheck(self.ctx, self.name, left, pinned + fit.RESERVE)
        for c in classes:
            c.held = self.tiers[0].holds(c.name, len(c.pieces))
        print(f"holon: {self.name}: moe.ram=fit: {self.share:.4f} of the experts in RAM ({pinned / 2**30:.2f} GiB of "
              f"{left / 2**30:.2f} GiB left), the rest read from the checkpoint's file")

    def decode_kinds(self, tokens: int) -> torch.Tensor:
        """Row kinds of `tokens` decode rows (an auxiliary model's sub-step, FN D12a)."""
        return self._decode[:tokens]

    def after_materialize(self, ctx) -> None:
        """Seed the new pool: the policy's items within its bytes, each class's arena laid out for its share, the map
        at the tier but for the seed, copied in; the policy's state, counts and words zeroed."""
        self._decode_set = False                # the decode kinds are written again at the next launch
        if self.exclusive:                      # D8x: a move in progress joined and dropped (A's D8x2-m1); its thread
            self._move_drop()                   # made once; the row map naming no row (a static comes back zeroed: row
            self._move_end, self._moved = False, None       # 0 for every expert of a group no step's sets cover, an
            self.ahead_map.fill_(-1)                         # auxiliary model's)
            if self._mover is None:
                self._mover = moves.Mover(self.name, self._move_copy,
                                          moves.mover_cores(getattr(getattr(self.io, "service", None), "cores", ())))
        classes = list(self.classes.values())
        size = self.arena.capacity * self.granule
        groups = list(self._order)
        # A layout lends a prefill pass's staging (D5) when every class can; else its staging slots hold that much.
        # A class the seed leaves short of a pass's staging (one few groups share, or an auxiliary model's) is seeded
        # that many of its hottest items first (`floors`), if its cap allows: a few cache slots more for it, where
        # staging slots of a pass's size in every class would hold more and cache nothing.
        # A staging layout keeps its own tail at the pool's end (`own_tail`): the large passes' buffers.
        can_lend = self.policy.device_owned
        # Beside fill classes, a pinned class (`cache`: an MTP head's experts, kept whole) is floored at its pins: a
        # profile that never counted its group would otherwise seed it last, F2's few of it only.
        pinned = {c.name: c.cap for c in classes if c.cache is not None} if self._pinned is None else {}
        floors = dict(pinned)
        # the classes a borrowing step lends from: the target's (an auxiliary model's layers never borrow)
        lenders = {c.name for g in list(self._order)[:self.borrowing_groups] for c in self.groups[g].values()}
        held = self._held_out()                 # the policy's reserved slots (F10's spares): a step below the ring's
        #                                         tokens lends past them (a tail step releases its layers' spares)
        for staging in sorted({self.staging, self.prefill}):
            for c in classes:
                c.staging = staging
            # a layout that lends prepays the hosted tenants' entries (`tenancy.py`: R and S at its classes' top), and
            # every count below is of the other cache slots (R and S held, all of them); not in the own tail too
            prepaid = self.tenancy.prepaid() if staging == self.staging else {}
            entries = self.tenancy.nbytes if prepaid else 0
            keep = self._own_bytes(loan=False) - self.tenancy.own * bool(prepaid) if staging == self.prefill else 0
            while True:
                budget = _Budget(self, size - keep - entries - sum(c.bytes(0) for c in classes) -
                                 self._align * len(classes), floors, prepaid)
                seed = self.policy.seed(self._profile_counts, budget)
                cached = budget.ordinary
                short = {c.name: self.prefill + held[c.name] for c in classes if cached[c.name] - held[c.name]
                         < self.prefill and c.name not in floors and c.cap - held[c.name] >= self.prefill
                         and c.name in lenders}
                if not (can_lend and staging < self.prefill and short):
                    break
                floors |= short
            # each class with a tail (the tail's class and D8w's down classes) must still stage a pass outside it: a
            # small pool (the startup profile's minimum, a card whose budget caches less) stages instead
            tails = {classes[c].name: m for c, m in ({self.tail[0]: self.tail[1]} | self.tail_down).items()} \
                if self.tail else {}
            room = lend_room({c: n for c, n in cached.items() if c in lenders or c in tails}, held, tails)
            self.lending = can_lend and all(n >= self.prefill for n in room.values())
            # D8s: each lending class's cache slots a step can lend (a rounds step lends a fixed set of them)
            self._lend_room = {c: n - held[c] for c, n in cached.items() if c in lenders}
            if can_lend and staging == self.staging:            # (a start's log: each class's terms)
                print(f"holon: {self.name}: a step lends a class at fewest (a pass's staging {self.prefill}): " +
                      ", ".join(f"{c} {room[c]} (cache {cached[c]}, spares {held[c]}, tail {tails.get(c, 0)})"
                                for c in room) + f": {'lends' if self.lending else 'stages'}", file=sys.stderr)
            if self.lending or staging == self.prefill:
                break
            floors = dict(pinned)
        if keep and not self.lending and (self._loan is not None or prepaid):    # a staging layout: the step-peak
            keep = self._own_bytes(loan=self._loan is not None)     # loan reserved in its own tail, the cache that
            #                                                         much smaller (R and S there, none prepaid)
            budget = _Budget(self, size - keep - sum(c.bytes(0) for c in classes) - self._align * len(classes), floors)
            seed = self.policy.seed(self._profile_counts, budget)
        self._own_tail = (size - keep, keep) if keep and not self.lending else None
        self.tenancy.lending = self.lending and bool(budget.prepaid_entries)
        # Exclusive tiers: the graphed steps' stage list at a pass's width, its first `staging` entries their staging
        # slots (the rest repeat the last: a graphed step misses no more), so every call's fetch list, `moe_tiers@2`'s
        # moves and request rows are one width (F = `prefill`)
        self.stage = self.stages[self.prefill if self.exclusive else classes[0].staging]
        self._stage_slots = classes[0].staging
        self.arena.view(torch.uint8, (size,)).zero_()         # the null slots; no slot left holding garbage
        free, arenas, at = {}, {}, 0
        for k, c in enumerate(classes):
            entry_slots = self.tenancy.class_slots(k) if self.tenancy.lending else 0
            c.pool, c.at, c.size = self.arena, at, c.null + c.staging + budget.ordinary[c.name] + entry_slots
            at = -(-(at + c.size * c.unit_bytes) // self._align) * self._align
            free[c.name] = list(range(c.size - 1, c.null + c.staging - 1, -1))      # popped lowest first
            arenas[c.name] = c.slots(), c.host_view()
        if self._own_tail is not None and at > self._own_tail[0]:  # the minimum layout under the loan's tail: refused
            raise RuntimeError(f"{self.name}: the arena ({size / 2**30:.2f} GiB) cannot hold its classes' staging "
                               f"({at / 2**30:.2f} GiB) below its own tail ({self._own_tail[1] / 2**30:.2f} GiB, the "
                               "large passes' buffers, the step-peak loan (moe.lend_peak) and the tenants' tables): "
                               "give the store more memory (--memory-fraction), a smaller max_step_tokens, or "
                               "moe.lend_peak = off")
        placed = self.tenancy.layout(seed, free) if self.tenancy.lending else {}        # (item -> its entry)
        # each class's arena end: the first slot a streaming step does not lend to its ring and staging (a tail step
        # takes its own tail off it, `Lent`)
        self.lend_ends = torch.tensor([c.size for c in classes], device=self.ctx.device)
        if not self.tenancy.lending:
            self.s_ends = self.s_tops = self.lend_ends
        self.lending_classes = torch.tensor([c.name in lenders for c in classes], device=self.ctx.device)
        # −1 − tier: every piece in the RAM tier (inclusive), or on the SSD until placed (exclusive)
        self.residency.host[...] = -2 if self.exclusive else -1
        if sorted(seed) != sorted(budget.granted):
            raise RuntimeError(f"{self.name}: the placement policy seeded other items than it took from the budget")
        pending: dict[str, list[tuple[int, int, int]]] = {c.name: [] for c in classes}   # (piece, slot, item)
        for g, i in seed:
            e = placed.get((g, i))
            for r, c in self.groups[groups[g]].items():
                slot = self.residency.host[g, i, r] = free[c.name].pop() if e is None else self.tenancy.slots[e, r]
                arena, units = arenas[c.name]
                if self.exclusive:
                    pending[c.name].append((self._piece_index(c, g, i, r), slot, g * self.items + i))
                else:
                    arena[slot].copy_(units[self._host[g, i, r]], non_blocking=True)
        if self.exclusive:
            self._seed_exclusive(seed, pending, arenas)
        self.residency.seed()
        self._copies.clear()
        self.ring.fill_(-1)
        self.stage.copy_(self.top_k + torch.arange(self.stage.shape[1]).clamp(max=self.stage_slots - 1)
                         .expand(self.roles, -1))
        self._mode, self.lent, self._parts, self._rounds, self._beside = None, None, 1, False, False
        self._unread = False
        self.limits.copy_(torch.tensor([[c.size for _, c in sorted(self.groups[g].items())] for g in groups]))
        for t in (self.kinds, self.n_empty, *self.zeroed, *self.state.values()):
            t.zero_()
        if self.tenancy.hosted:                 # the empty entries on their stacks, the tenants' homes
            self.tenancy.seeded(size - keep)
        if self.ram_heat is not None:            # the profile's counts, scaled as tokens' (≈ half a token a piece)
            prof = torch.tensor(self._profile_counts, dtype=torch.float64)         # (a copy: the counts are read-only)
            self.ram_heat.copy_(prof / max(float(prof.sum()), 1.0) * prof.numel() * 0.5)
            self._ram_decay_t.fill_(self._ram_decay)
        flag = getattr(self.policy, "exclusive_flag", None)  # a policy's own flag: its resolve logs what exclusive
        if self.exclusive and flag:                          # tiers must place (F10's refills: docs/dev/v1-glm.md D8a)
            self.state[flag].fill_(1)
        self._written, self.peak_misses = 0, 0
        self._sized = False                     # the arena's size is checked at the first launch after a materialize
        self.borrowed = dict.fromkeys(self.borrowed, 0)

    def io_device(self, half: int = 0) -> torch.Tensor:
        """A round's SSD request rows, as the I/O worker reads them (mapped): landing half `half`'s table."""
        return self.io_pool.device_view(torch.int32, (self.halves, self.roles, 1 + self.landing_rows, 3))[half]

    def round_rows(self, r: int, half: int = 0) -> None:
        """Round r's request rows (its count, then rows r·A … (r + 1)·A − 1 of `moe_tiers@2`'s) into the worker's
        view of landing half `half` (its rows A·half on: D8g's ping-pong), on the current stream."""
        a, view = self.landing_rows, self.io_device(half)
        rows = self.io_rows[:, 1 + r * a:1 + (r + 1) * a]
        view[:, 1:1 + rows.shape[1]].copy_(rows)
        if half:
            view[:, 1:1 + rows.shape[1], 1].add_(half * a)
        view[:, 0, 0].copy_((self.io_rows[:, 0, 0] - r * a).clamp(0, a))

    def landing_view(self, name: str, device: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Class `name`'s landing rows [rows, row] and their runs [rows, X, 2], as the device (or host) sees them."""
        pool, row = self.landing[name]                                   # (its role's pool)
        n, width = self.landing_rows * self.halves + DEPTH * self.ahead_rows, self.descriptors[name].shape[1]
        view = (lambda p, *a: p.device_view(*a)) if device else (lambda p, *a: p.view(*a))
        return view(pool, torch.uint8, (n, row)), view(self.runs[name], torch.int64, (n, width, 2))

    def ahead_view(self, device: bool = True) -> torch.Tensor:
        """The read-ahead sets' request rows [DEPTH, roles, 1 + A_ra, 3] (mapped)."""
        shape = (DEPTH, self.roles, 1 + self.ahead_rows, 3)
        return self.ahead_pool.device_view(torch.int32, shape) if device else self.ahead_pool.view(torch.int32, shape)

    def read_ahead(self, g: int) -> None:
        """Layer g's read-ahead (docs/dev/v1-glm.md D8f, D8u), on the current stream: A_ra of its SSD-only set, hottest
        first by the store's heat (`moe.ram_heat`, else the policy's; without one, all equal: the lowest ids), ties by
        id, into its set's rows in id order (its map `ahead_map[g]`), requested, signalled."""
        a, base = self.ahead_rows, self.ahead_base(g)
        only = (self.residency.device[g] == -2).all(-1)                            # [E]
        heat = self.heat[g].double() if self.heat is not None else torch.zeros(only.shape, device=only.device)
        order = torch.sort(torch.where(only, -heat, math.inf), stable=True).indices  # hottest first, ties by id
        hot = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=order.device))
        take = only & (hot < a)
        rank = take.int().cumsum(0) - 1
        self.ahead_map[g].copy_(torch.where(take, base + rank, -1))
        view = self.ahead_view()[g % DEPTH]                                        # [roles, 1 + A_ra, 3]
        at = torch.where(take, 1 + rank, a + 1).long()                             # (+ a sink row past the view)
        for r in range(self.roles):
            rows = torch.zeros(a + 2, 3, dtype=torch.int32, device=view.device)
            rows.index_copy_(0, at, torch.stack([self.piece[g, :, r], base + rank.int(),
                                                 torch.full_like(rank, -1).int()], 1))
            rows[0, 0] = take.sum()
            view[r].copy_(rows[:a + 1])
        self.io.signal(self.ahead_slots[g])
        self._ahead_signalled.add(g)

    def wait_ahead(self, g: int) -> None:
        """The current stream waits for layer g's read-ahead (signalled two layers back, or at the step's start)."""
        self.io.wait(self.ahead_slots[g])
        self._ahead_signalled.discard(g)

    def ahead_base(self, g: int) -> int:
        """Layer g's read-ahead set's first landing row (past the on-demand halves)."""
        return self.landing_rows * self.halves + (g % DEPTH) * self.ahead_rows

    def control_stream(self) -> torch.Stream:
        """D8g's control stream (one per store): the SSD rounds' waits, copies and next signals beside the compute."""
        if "control" not in self._fetch_streams:
            self._fetch_streams["control"] = torch.Stream(device=self.ctx.device)
        return self._fetch_streams["control"]

    def read_back(self, fetch: torch.Tensor) -> torch.Event:
        """D8g: a call's lists the host's copies need (the RAM list, the read-ahead hits, the SSD list and its
        request rows, their counts) into pinned host memory on the current stream, and the event after them
        (`tiered`); the host takes them after waiting it (`_Beside`), before the next call's copy is enqueued."""
        names = {"fetch": fetch, "n_ram": self.n_ram, "hit": self.hit, "n_hit": self.n_hit, "ssd": self.ssd,
                 "n_ssd": self.n_ssd, "io_rows": self.io_rows}
        if self._unread:                        # (one buffer: the last call's lists taken first)
            raise RuntimeError(f"{self.name}: a call's lists read back over the last call's, which the host never took "
                               "(D8g: each call's parts are known before the next call's tier op)")
        if self._readback is None:
            self._readback = {k: torch.empty(v.shape, dtype=v.dtype, pin_memory=True) for k, v in names.items()}
        self._unread = True
        for k, v in names.items():
            self._readback[k].copy_(v, non_blocking=True)
        tiered = torch.Event(device=self.ctx.device)
        tiered.record()
        return tiered

    def ahead_pieces(self, g: int, role: int, rows: np.ndarray) -> np.ndarray:
        """D8g: the pieces read ahead, or parked (D8x), into landing rows `rows` for role `role` (the read-ahead sets'
        request rows, on the host: row j is set (j − first) // A_ra's entry (j − first) % A_ra; layer g's set is its
        own)."""
        at = rows - self.ahead_base(0)
        return self.ahead_view(device=False)[:, role].numpy()[at // self.ahead_rows, 1 + at % self.ahead_rows, 0]

    def landing_runs(self, name: str, rows: np.ndarray, pieces: np.ndarray, parked: bool = False) -> torch.Tensor:
        """D8g: class `name`'s runs [rows, X, 2] on the host with landing rows `rows` holding `pieces` (their runs
        known from the descriptors: `_runs`; `parked` rows', D8x, their pieces as a slot holds them: `_canonical`);
        the other rows as an earlier copy left them."""
        if name not in self._runs_host:
            n = self.landing_rows * self.halves + DEPTH * self.ahead_rows
            self._runs_host[name] = np.zeros((n, *self.piece_runs[name].shape[1:]), dtype=np.int64)
        self._runs_host[name][rows] = (self.canon_runs if parked else self.piece_runs)[name][pieces]
        return torch.from_numpy(self._runs_host[name])

    def read_lists(self, tiered: torch.Event) -> dict[str, np.ndarray]:
        """D8g: the lists `read_back` copied, once `tiered` has passed (the host waits it), as the host's own."""
        tiered.synchronize()
        self._unread = False
        return {k: v.numpy().copy() for k, v in self._readback.items()}

    def copy_key(self) -> int:
        """A new key for an `expert_prefetch@1` start (D8g)."""
        self._keys += 1
        return self._keys

    def _piece_index(self, c: SlotClass, g: int, i: int, r: int) -> int:
        """The class's index of group g's (in map order) item i's role r."""
        return int(self._pieces[c.name][g, i, r])

    def _seed_exclusive(self, seed: list[tuple[int, int]], pending: dict[str, list[tuple[int, int, int]]],
                        arenas: dict) -> None:
        """Exclusive tiers' seed (D10): the VRAM items' pieces into their slots, then RAM: F2's order past the VRAM
        items, as far as every role's class has units; every other piece on the SSD. A seed after the first (the
        final pools after the startup profile's) reads only what the RAM tier does not hold: a VRAM piece RAM holds is
        copied out of its unit, and a RAM piece stays in its unit; the rest is read from the checkpoint (VRAM's through
        the landing rows)."""
        groups, classes = list(self._order), list(self.classes.values())
        now = self.owner.cpu().numpy()                       # what the RAM tier holds (its units' items)
        holds = [{int(now[k, u]): u for u in range(c.held) if self._ram[c.name][u] >= 0 and now[k, u] >= 0}
                 for k, c in enumerate(classes)]
        for k, c in enumerate(classes):                     # VRAM, a batch of landing rows at a time
            arena, units = arenas[c.name]
            for _, slot, item in pending[c.name]:
                if item in holds[k]:
                    arena[slot].copy_(units[holds[k][item]])
            batch = [(n, slot) for n, slot, item in pending[c.name] if item not in holds[k]]
            rows, _ = self.landing_view(c.name, device=False)
            land = rows.numpy()
            for at in range(0, len(batch), self.landing_rows):
                part = batch[at:at + self.landing_rows]
                files.read([(e, land[j, o:o + e.nbytes]) for j, (n, _) in enumerate(part)
                            for e, o in _offsets(c.pieces[n][3])])
                for j, (_, slot) in enumerate(part):
                    arena[slot].copy_(rows[j, :c.unit_bytes])
        vram, used, ram = set(seed), dict.fromkeys(self.classes, 0), []
        for g, i in _Budget.f2(self._profile_counts):
            role = self.groups[groups[g]]
            if (g, i) in vram or any(used[c.name] >= c.held for c in role.values()):
                continue
            for c in role.values():
                used[c.name] += 1
            ram.append((g, i))
        # each piece RAM keeps stays in its unit; the others go to the units that hold nothing RAM keeps
        wanted = [{g * self.items + i for g, i in ram if any(x is c for x in self.groups[groups[g]].values())}
                  for c in classes]
        keep = [{item: u for item, u in holds[k].items() if item in wanted[k]} for k in range(len(classes))]
        free = [sorted(set(range(c.held)) - set(keep[k].values()), reverse=True) for k, c in enumerate(classes)]
        host, owner = np.full(self.residency.host.shape, -1, dtype=np.int32), np.full(tuple(self.owner.shape), -1,
                                                                                        dtype=np.int32)
        for g, i in ram:
            item = g * self.items + i
            for r, c in self.groups[groups[g]].items():
                k = classes.index(c)
                u = keep[k][item] if item in keep[k] else free[k].pop()
                host[g, i, r], owner[k, u] = u, item
                self.residency.host[g, i, r] = -1
        jobs = []
        for k, c in enumerate(classes):
            units = arenas[c.name][1].numpy()
            for u in range(c.held):
                want, had = owner[k, u], now[k, u] if self._ram[c.name][u] >= 0 else -1
                if want >= 0 and want != had:
                    g, i = divmod(int(want), self.items)
                    r = next(r for r, x in self.groups[groups[g]].items() if x is c)
                    extents = c.pieces[self._piece_index(c, g, i, r)][3]
                    jobs += [(e, units[u, o:o + e.nbytes]) for e, o in _offsets(extents)]
                self._ram[c.name][u] = want
        files.read(jobs)
        self._host = host
        self.host_units.copy_(torch.from_numpy(host))
        self.owner.copy_(torch.from_numpy(owner))
        if self.tier_stamps:                    # no unit pending: stamps two calls back
            self.tier_stamps["clock"].zero_()
            self.tier_stamps["stamp"].fill_(-1)
        for reads in self.reads:
            reads.bind()

    def before_launch(self, step) -> tuple[list[tuple[torch.Tensor, np.ndarray]], list[MemOp]]:
        if self._parked is not None and self._move_end:     # (D8x: a parked set's rows filled before its move reads
            self.wait_parked()                              # them, the step that parked it having failed)
        self._parked = None                     # no step's parking event outlives it (A's D8l-m2: a failed step's)
        if self.pending_demotions is not None:  # a step that ended before its map's last layer (an auxiliary group
            self.flush_demotions()              # skipped): its demotions and their join before this step's work
            torch.accelerator.current_stream(self.ctx.device).wait_stream(self.moves_stream())   # (D8t, A's m2)
        if self._move_end:                      # D8x: such a step's move begins here, after that join
            self._move_start()
        if not self._sized:                     # launches follow the final materialize (the startup profile's minimum
            self._check_pinned()                # pools never launch): the arena's size is final here
            self._sized = True
            self._pipelining = bool(self.pipelining) and all(f() for f in self.pipelining) and \
                all(r.fetches_parts for r in self.resolvers)
            if self._require_loan and not self._asked:     # no startup profile (an explicit state budget)
                self._no_loan("the startup profile did not run (an explicit state budget, --state-memory): no step's "
                              "activations were measured to lend")
            if self._loan is not None and not (self.lending and self.tail and self.prefill >= self.items):
                if self._own_tail is None:
                    raise RuntimeError(f"{self.name}: the engine reserved activations for a lent tail "
                                       "(moe.lend_peak), but this layout neither lends nor keeps a tail")
                self._no_loan("this layout stages (its cache cannot lend a prompt step's staging): the loan would "
                              "stay reserved in the pool's own tail")
                print(f"holon: {self.name}: this layout stages (its cache cannot lend a prompt step's staging): the "
                      "step-peak loan (moe.lend_peak) stays reserved, in the pool's own tail")
        self._step, kinds, at = step.step, self._kinds, 0
        self._started = False
        kinds[:self._written] = PADDING
        if step.row_kind is None:                                    # launched plans are the scheduler's
            raise ValueError(f"{self.name}: step {step.step} launched without row kinds (`BatchPlan.row_kind`)")
        decode = np.isin(step.row_kind, (RowKind.DECODE, RowKind.VERIFY)).tolist()
        for q, d in zip(step.n_query.tolist(), decode, strict=True):
            kinds[at:at + q] = DECODE if d else PREFILL
            at += q
        prompt = int(sum(q for q, d in zip(step.n_query.tolist(), decode, strict=True) if not d))
        # a prompt step of READ_AHEAD_TOKENS with no decode or verify row reads its SSD-only sets ahead (D8f: a decode
        # row's keep would land a read-ahead piece's RAM unit unread)
        self._ahead = self.exclusive and prompt >= self.read_ahead_tokens and not any(decode)
        if not (self.lending and self.policy.device_owned):
            self._mode = None
        elif prompt and self.ring_tokens and prompt >= self.ring_tokens:
            self._mode = "ring" if prompt >= self.stream_tokens and not self.exclusive else "stage"
        elif prompt and min(self.top_k * at, self.prefill) > self.stage_slots:
            self._mode = "stage"                                 # a pass's misses may pass the staging slots
        else:
            self._mode = None
        # the tenants' needs (pull): their holds' changes applied at the step's first resolve, a lend of S in its `Lent`
        self._lends = self.tenancy.pull(step)
        # D8x: a lending prompt step below READ_AHEAD_TOKENS with no decode or verify row parks its lent experts in the
        # idle read-ahead rows; it, and a read-ahead step, first finish the last such step's move (A's D8x2-M2)
        self._rows = self.exclusive and self._mode is not None and bool(prompt) and not self._ahead and not any(decode)
        self._move_due(step.step, every=self._rows or self._ahead)
        # a staging step of large passes whose clients all pipeline: its staging a ring of parts (`Lent`)
        self._parts = self.pipeline if self._mode == "stage" and self.pipeline > 1 and self._pipelining and \
            self.large_passes(at) and not self.exclusive else 1
        self._rounds = self._mode == "stage" and self._parts == 1 and at < ROUNDS_BELOW and self.rounds_able
        # D8g: a staging step's gathers beside the compute (its passes all pipeline: every one of them computes part
        # by part) — in rounds below ROUNDS_BELOW, else each miss in its own staging slot; exclusive tiers only (`fit`
        # at f ≥ 1 has its copy engines bound, and runs as the lock: A-M1)
        self._beside = self.exclusive and bool(self.copies) and self._mode == "stage" and self._parts == 1 and \
            self._pipelining and ("rounds" if self._rounds else "stage") in self._beside_modes and \
            (self._rounds or at >= ROUNDS_BELOW)
        self._step_tail, self._step_down, self._step_gu_loan = None, {}, 0
        if self._loaned:
            self._loan_overflowed()
            self._loan.release()
            if held := self._loan.held():
                raise RuntimeError(f"{self.name}: {held} bytes the last tail step allocated in its activation loan "
                                   "outlive it (a buffer kept across steps, made in a lending step: the tail's experts "
                                   "overwrite it)")
        self._loaned = False
        self._step_loan = 0
        if self._mode is not None and self.large_passes(at) and self.tail:   # what its own passes take, not the most
            cls, n = self.tail
            if self._loan is not None:          # the activations of a step of `at` prompt tokens, at most the worst's
                self._step_loan = min(self._loan_bytes, self._step_loan_bytes(at))
            buffers = max((f(at) for f in self.tail_bytes), default=0)
            n_step = min(n, self._split(buffers, self._step_loan, cls, lambda c: c.cap, self._largest(at)))
            self._step_tail = (cls, n_step)
            self._step_down = {c: min(m, self.tail_down.get(c, 0)) for c, m in self._down(n_step).items()}
            # (a whole-expert tail lends its gate/up slots past the buffers whole: a range the largest allocation fits)
            unit = list(self.classes.values())[cls].unit_bytes
            self._step_gu_loan = n_step * unit - buffers if self._step_down and self._step_loan else self._step_loan
        elif self._loan is not None and self._own_tail is not None and self.large_passes(at):   # a staging layout's
            self._step_loan = min(self._loan_bytes, self._step_loan_bytes(at))           # loan: its own tail's end
        reach, self._written = max(at, self._written), at          # the last step's rows become padding
        self.step, self.step_tokens = step.step, at
        writes = [(self.kinds[:reach], kinds[:reach])] * bool(reach) + self.residency.writes(step.step)
        if not self._decode_set:                # once after each materialize (statics come back zeroed)
            writes.append((self._decode, np.full(len(self._decode), DECODE, dtype=np.uint8)))
            self._decode_set = True
        return writes, self._copies.pop(step.step, [])

    def after_commit(self, step, telemetry) -> None:
        self.tenancy.commit(step.step, int(telemetry["errors"][0]))
        if errors := {name: int(t[0]) for name, t in telemetry.items() if "errors" in name and int(t[0])}:
            raise RuntimeError(f"{self.name}: step {step.step}'s kernels flagged errors {errors} (errors: 1 = a "
                               "corrupt residency entry, 2 = the delta log overflowed, 4 = a step's lent slots fell "
                               f"short of a pass's staging, 8 = the CPU's share past its job table, {GRANT} = a "
                               "tenant's grant left an expert mapped; edit_errors: a "
                               "host edit's precondition failed; kernel_errors: the kernel's bits, the CPU worker's "
                               "1 = a task failed, 2 = a wait timed out)")
        mode = self._borrowing.pop(step.step, None)
        misses = int(telemetry["misses"][0])
        width = int(telemetry["stage_width"][0]) if mode else self.stage_slots
        self.peak_misses = max(self.peak_misses, misses)
        if misses > width:
            raise RuntimeError(f"{self.name}: a layer had {misses} distinct misses, {width} slots to stage them")
        delta, n = telemetry["delta"].numpy(), telemetry["n_delta"].numpy()
        routed = telemetry["routed"].numpy()
        record = {"counts": telemetry["counts"].numpy(), "routed": (routed & 1).astype(bool),
                  "scope": (routed & 2).astype(bool),           # what the call with decode rows routed (variants)
                  "cpu": (routed & 4).astype(bool),             # the experts the CPU took (F5b: never admitted)
                  "records": np.concatenate([delta[g, :n[g]] for g in range(len(n))]),
                  "lends": telemetry["lends"].numpy().copy() if mode else None}   # None: borrowed nothing
        if mode in ("ring", "stage"):
            self.borrowed["ring" if mode == "ring" and int(telemetry["ring_ok"][0]) else "stage"] += 1
            self.borrowed["partial"] = self.borrowed.get("partial", 0) + (int(telemetry["ring_ok"][0]) == 2)
        self.residency.commit(step.step, record["records"], returned=mode is not None,
                              device=telemetry["map"].numpy() if self.exclusive else None,
                              empty=(telemetry["empty"].numpy(), telemetry["n_empty"].numpy())
                              if self.exclusive else None)
        if self.tenancy.debug:
            self.tenancy.check(step.step, telemetry)
        if self.exclusive and mode:              # the step's lent experts that ended in RAM: parked
            lent = record["records"][record["records"][:, 1] == -1]
            self.parked += int((self.residency.host[lent[:, 0], lent[:, 2]] == -1).all(-1).sum())
        if (m := self._moved) is not None:      # D8x: the move's error raised here; its experts routed before their
            if m.error is not None:             # chunk was mapped (SSD reads its rows would have saved)
                raise RuntimeError(f"{self.name}: the D8x move thread failed: {m.error!r}") from m.error
            if m.entries is not None and step.step > m.step:
                late = [i for i in range(m.chunks) if i >= len(m.mapped_at) or m.mapped_at[i] > step.step]
                edges = m.edges
                items = np.concatenate([m.entries[edges[i]:edges[i + 1], 0] for i in late]) if late else []
                self.move_stats["routed_before"] += int(record["routed"].reshape(-1)[items].sum())
                if not late:
                    self._moved = None
        for tap in self.taps:
            tap(step, record)
        if swaps := self.policy.after_commit(telemetry["counts"].numpy(), self.residency.host):
            self._swap(step.step, swaps)

    def shutdown(self) -> None:
        """The I/O worker first (its reads use the file tier's descriptors), then the tiers — unless the worker left
        its coordinator behind (still in a read past its time bound): then the descriptors stay open."""
        if self._loan is not None:
            self._loan.release()
        if self._mover is not None:             # D8x: the move thread first (it copies into the RAM tier's units)
            self._mover.stop()
            self._mover = None
        service = getattr(self.io, "service", None) if self.exclusive else None    # (a native worker's)
        if service is not None:
            service.shutdown()
            if service.left:
                return
        for t in self.tiers:
            getattr(t, "shutdown", lambda: None)()

    # -- a step's forward ---------------------------------------------------------------------------------------------
    def large_passes(self, tokens: int) -> bool:
        """A step of `tokens` takes large expert passes (D8; its stacks' kernels' `pass_rows`,
        docs/dev/v1-moe-prefill.md
        D1): when its prompt could stream through the ring — by its size and the store's terms, never the layout's, so
        that the startup profile's worst step (on minimum pools, where a fill cache holds nothing to lend) runs such
        passes too. A pass's misses fit a prefill pass's staging (`prefill` = every item), lent or not."""
        return (self.policy.device_owned and bool(self.ring_tokens) and tokens >= self.ring_tokens
                and self.prefill >= self.items)

    def begin(self) -> None:
        """At the step's first resolve (after its words are zeroed and its edits applied): its lent slots, if any — a
        short prompt step's (D8x) parked in the read-ahead rows, every layer's row map reset first (A's D8x2-M2) —;
        then a read-ahead step's first DEPTH layers' sets (docs/dev/v1-glm.md D8f)."""
        if self._rows:
            self.ahead_map.fill_(-1)
            self._rows_used.zero_()
            self._move_end = True
        if self._mode is not None or self._lends is not None:      # a graphed step never gets here: it never borrows
            self._borrowing[self._step] = self._mode or "lend"      # (lending S only: `Lent`'s call 0 alone)
            self.lend_needs.zero_()
            self.lent = Lent(self, self._mode, self._step_tail, self._parts, self._lends)
            self.lent.begin()
        for g in range(min(DEPTH, self.borrowing_groups) if self._ahead else 0):
            self.read_ahead(g)

    def lend_activations(self, peak: int) -> int:
        """The core's ActivationLender, at the startup profile: a tail store (`lend_peak`) lends its tail steps — from
        `ring_tokens` prompt tokens — their activations, `peak` bytes and the allocator's segments (`LOAN_MARGIN`)
        past their passes' buffers at the tail's end, in proportion to the step's prompt tokens (`peak` is the worst
        step's, of `max_step_tokens`), plus the fixed bytes (`moe.loan_fixed_mib`, at least `LOAN_SLACK`), the worst
        step's included (FN's 5080 lock: its 4K-token steps with prompt logprobs need ≈ 1.85x their share, the head's
        chunk past it), where its device has `activation_loan@1`; 0 where it lends none."""
        self._asked = True
        missing = [why for why, ok in (("moe.lend_peak is off", self.lend_peak),
                                       ("moe.ring_lend is not tail", self.ring_lend == "tail"),
                                       ("moe.ring_tokens is 0", self.ring_tokens),
                                       ("the placement policy is a host policy", self.policy.device_owned),
                                       ("the device has no activation_loan@1",
                                        self.ctx.candidates(ACTIVATION_LOAN, {}))) if not ok]
        if missing:
            return self._no_loan(", ".join(missing))
        tokens = _profiled_tokens(self.ctx.options)
        loan = -(-(int(peak * self._loan_margin) + self._fixed(tokens)) // self._align) * self._align
        self._loan_bytes = loan
        self._peak_per_token = peak / tokens           # (before the tail: its range for the largest allocation)
        try:
            tail = self._tail(lambda c: c.cap)         # the tail grows by the loan (for the final materialize)
        except ValueError:                             # its class cannot hold it beside a pass's staging
            self._loan_bytes, self._peak_per_token = 0, 0.0      # (no loan: no range for its largest allocation)
            self._no_loan("the tail's class cannot hold the step-peak loan beside a prefill pass's staging")
            print(f"holon: {self.name}: the tail's class cannot hold the step-peak loan (moe.lend_peak) beside a "
                  "prefill pass's staging: the activations stay reserved")
            return 0
        self._loan = self.ctx.select_kernel(ACTIVATION_LOAN, site=f"std.tiered[{self.name}]").impl(self.ctx)
        self._own_tail = None           # the smaller profile next: its passes' buffers are its own, as they will be
        self._loan_per_token = peak * self._loan_margin / tokens
        self.tail = tail
        self.tail_down = self._down(tail[1], lambda c: c.cap)
        return self.ring_tokens

    def _loan_overflowed(self) -> None:
        """The last lent step's overflow (`activation_loan@1`'s `overflow`, where its provider counts it): counted in
        `loan_overflows` (steps) and `loan_overflow_most` (bytes), said once — the loan's fixed bytes are too few for
        a step's fixed costs (`moe.loan_fixed_mib`), and the overflow takes the device's own memory, which the reserve
        does not hold."""
        over = getattr(self._loan, "overflow", lambda: 0)()
        if over <= 0:
            return
        self.loan_overflows += 1
        self.loan_overflow_most = max(self.loan_overflow_most, over)
        if self.loan_overflows == 1:
            print(f"holon: {self.name}: a {self.step_tokens}-token step's activations overflowed its loan by "
                  f"{over / 2**20:.0f} MiB into the device's own memory: raise moe.loan_fixed_mib (now "
                  f"{self._loan_fixed >> 20} MiB) before a smaller --memory-fraction margin runs out of it")

    def _no_loan(self, why: str) -> int:
        """Where the store lends no step its activations: 0, or (`moe.lend_peak = require`) a refusal naming why."""
        if self._require_loan:
            raise RuntimeError(f"{self.name}: moe.lend_peak = require, but no step's activations would be lent: {why}")
        return 0

    def activations(self, step):
        """The core's ActivationLender, at an eager step's launch: a tail step's forward allocates from the tail's
        last bytes, its loan's (lent with the tail at its first resolve: nothing reads the tail's experts before, they
        are never read after); None for any other step."""
        if self._loan is None or not self._step_loan:
            return None
        if self.exclusive:                       # its lent experts parked before the forward writes the loan
            self.start_step(early=True)
            if self._step_tail is not None and self.residency.device.is_cuda:   # D8l: the loan's experts too
                if self._parked is None:         # (an event never recorded is no wait: refused, C's D8l-m2)
                    raise RuntimeError(f"{self.name}: a tail step's parking copies were not issued before its "
                                       "activation loan is handed out")
                self.wait_parked()               # one event after every parking copy (A's D8l-m1)
        if self._step_down:                     # D8w: one range a class with a tail, the smallest first
            classes = list(self.classes.values())
            ranges = [classes[c].slots()[classes[c].size - m:].view(-1) for c, m in self._step_down.items() if m]
            if self._step_gu_loan:
                cls, first = self._loan_slots()
                ranges.append(classes[cls].slots()[first:].view(-1)[-self._step_gu_loan:])
            ranges = sorted((r[-r.data_ptr() % 512:] for r in ranges), key=len)
            self._loaned = True
            return self._loan.use_ranges(ranges)
        if (tail := self._loan_slots()) is not None:
            cls, first = tail
            loan = list(self.classes.values())[cls].slots()[first:].view(-1)[-self._step_loan:]
        else:                                   # a staging layout's own tail, its last bytes
            at, n = self._own_tail
            loan = self.arena.view(torch.uint8, (self.arena.capacity * self.granule,))[at:at + n][-self._step_loan:]
        self._loaned = True
        return self._loan.use(loan[-loan.data_ptr() % 512:])             # (torch's blocks are 512-byte aligned)

    @property
    def hits(self) -> bool:
        """This step's tier ops take the row map (`ahead_map`): a read-ahead step's sets (D8f), a short prompt step's
        parked experts (D8x)."""
        return self._ahead or self._rows

    @property
    def hit_most(self) -> int:
        """The most hits a layer call of this step can have: a read-ahead set's rows, or a layer's experts parked in
        the rows (D8x)."""
        return self.ahead_rows if self._ahead else min(self.items, DEPTH * self.ahead_rows)

    @property
    def stage_slots(self) -> int:
        """The staging slots of a step that borrows none: its stage list's (exclusive tiers pad theirs to a pass's
        width with its last slot: `after_materialize`)."""
        return self._stage_slots if self.exclusive else self.stage.shape[1]

    @property
    def parts(self) -> int:
        """This step's staging ring of parts (`Lent`): its parts, or 1."""
        return self._parts

    def pipelines(self, tokens: int) -> int:
        """The fetch parts of a pass of `tokens` in this step: `pipeline` in a staging step's large passes — in every
        pass of a step whose staging is a ring of parts (its slots hold two parts of a layer's misses at a time) —,
        else 1."""
        if self._parts > 1:
            return self._parts
        if self._rounds or self._beside:        # D8s, D8g: every pass part by part (its resolver counts the parts)
            return 2
        return self.pipeline if self._mode == "stage" and self.large_passes(tokens) and not self.exclusive else 1

    def fetch_stream(self, split: bool = False) -> torch.Stream:
        """The stream a call's fetch runs on beside the main stream (`DeviceResolver`), one per store and kind: a
        split call's (`split`) at high priority — the hits' pass beside it has its blocks on every SM (launched early,
        PDL), so a fetch of the default priority found no SM until they drained, ≈ 40 µs of each layer of a 5080's
        verify pass (FN §23.8) —; a pipelined pass's parts at the default priority."""
        if split not in self._fetch_streams:
            self._fetch_streams[split] = torch.Stream(device=self.ctx.device, priority=-1 if split else 0)
        return self._fetch_streams[split]

    def moves_stream(self) -> torch.Stream:
        """The stream a call's moves run on under a policy with spares (`moves_async`), one per store."""
        if "moves" not in self._fetch_streams:
            self._fetch_streams["moves"] = torch.Stream(device=self.ctx.device)
        return self._fetch_streams["moves"]

    def tail_view(self) -> torch.Tensor | None:
        """The step's lent tail (D11) as bytes — its class's last n slots, contiguous —, from the step's first resolve
        to its end; a staging layout's own tail (the pool's last bytes) in any step; else None."""
        if self.lent is None or self.lent.tail is None:
            if self._own_tail is None:
                return None
            at, n = self._own_tail              # fixed bytes of the pool, used within a step: graphs may hold them
            at += 0 if self.tenancy.lending else self.tenancy.own                 # (the tenants' R and S below them)
            n -= 0 if self.tenancy.lending else self.tenancy.own
            return self.arena.view(torch.uint8, (self.arena.capacity * self.granule,))[at:at + n - self._step_loan]
        cls, n = self.lent.tail
        c = list(self.classes.values())[cls]
        view = c.slots()[c.size - n:].view(-1)
        return view[:len(view) - self._step_gu_loan]        # (the activation loan's bytes past the passes')

    def sources(self, g: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer g's ring and stage tables for the step (at its first pass)."""
        return self.lent.sources(g) if self.lent is not None else (self.ring[g], self.stage)

    def flush_demotions(self) -> None:
        """The deferred call's demotions (D8t) on the moves stream after the work enqueued so far on the current one,
        its table's `moved` recorded after them (the call two on waits it before its tier op rewrites the table)."""
        if self.pending_demotions is None:
            return
        g, moving, beside = self.pending_demotions
        self.pending_demotions = None
        moves, n_moves, stream = self.moves[g % 2], self.n_moves[g % 2], self.moves_stream()
        stream.wait_stream(torch.accelerator.current_stream(self.ctx.device))
        with stream:
            for r, (c, gather) in enumerate(moving):
                gather(moves[r, 0:2], n_moves[r, 0:1], c.slots(), c.units(), **beside[r])
            self.moved[g % 2].record()
        self.recorded.add(g % 2)

    def layer_done(self, g: int) -> None:
        if self.exclusive and self.moves_async and g == len(self._order) - 1:      # the step's moves joined back
            self.flush_demotions()               # (the step's last call's, at the join: D8t A's M1)
            torch.accelerator.current_stream(self.ctx.device).wait_stream(self.moves_stream())
        if self._move_end and g == len(self._order) - 1:     # D8x: a short prompt step's parked experts' move, after
            self._move_start()                               # every demotion of the step landed
        if self._ahead and g + DEPTH < self.borrowing_groups:     # the layer two on: its set, now its readers ran
            self.read_ahead(g + DEPTH)
        if self.lent is not None:
            self.lent.done(g)
            if g == self.borrowing_groups - 1:
                self.lent = None

    def mark_auxiliary(self, group: int) -> None:
        """`group` is an auxiliary model's (FN D12a): after the target's in the map, never borrowing (`Lent.done`)."""
        self._auxiliary.add(group)

    @property
    def borrowing_groups(self) -> int:
        """The groups a borrowing step lends to, first in the map: the target's."""
        return len(self.groups) - len(self._auxiliary)

    # -- the policy's means -------------------------------------------------------------------------------------------
    def lend(self, need: torch.Tensor, call: int = 1, residency: torch.Tensor | None = None) -> torch.Tensor:
        """Device lending under a device-owned policy (D4; a prefill step's `Lent` calls it at the step's first
        resolve, which zeroes the log and the error words, eagerly, no host sync): the whole experts its resolve
        contract's `lend` picks for `need` (slots per class) are unmapped and logged `(group, −1, item)`, their slots
        kept with the call's number (1…ROUNDS; 0 is the tail's) for their return to their layers, empty, at the step's
        end; their scores stay (`residency`: the map it picks from, the residents it must not pick absent; the real map
        is unmapped). Returns the picks [groups, items]."""
        res = self.residency.device if residency is None else residency
        picked = self.resolvers[0].resolve.lend(need, res, self._class_index, **self.state)
        return self._unmap(picked, call)

    def lend_tail(self, cls: int, n: int, lends: tuple[int, int, int] | None = None) -> torch.Tensor:
        """A tail step's call 0 (docs/dev/v1-moe-prefill.md D11): the whole experts holding any of class `cls`'s last
        `n` slots, as the resolve contract's `lend_tail` picks them (with the policy's released spares'), and — a step
        lending a tenant S's first entries, `lends` (class, lo, hi) — those holding a slot of that range (`lend_range`,
        one pick mask: docs/dev/v1-arena-tables.md D6), unmapped and logged as `lend`'s. Returns the picks [groups,
        items]."""
        resolve, res = self.resolvers[0].resolve, self.residency.device
        picked = resolve.lend_tail(cls, n, res, self._class_index, self.limits, **self.state) if n else \
            torch.zeros(res.shape[:2], dtype=torch.bool, device=res.device)
        if lends is not None:
            picked = picked | resolve.lend_range(*lends, res, self._class_index, self.limits, **self.state)
        if not self._step_down:
            return self._unmap(picked, 0)
        picked, moves = self._compaction(picked)
        picked = self._unmap(picked, 0)
        self._relocate(moves)
        return picked

    def _compaction(self, picked: torch.Tensor) -> tuple[torch.Tensor, list]:
        """D8w (docs/dev/v1-glm.md): a whole-expert tail's other classes freed for the loan. Per class with a tail of m
        slots: its residents there (not lent) are paired, k-th to k-th, with the slots the tail's lent experts free
        outside it; a resident left without one is lent too (whole). Returns the lent experts and, per class, the
        relocations' table — on the device, no host sync."""
        res, classes = self.residency.device, list(self.classes.values())
        groups, items, roles = res.shape
        cls = self._class_index.long()[:, None, :].expand(groups, items, roles).reshape(-1)
        size = groups * items * roles
        moves = []
        for c, m in self._step_down.items():
            if not m:
                continue
            first = classes[c].size - m
            slots = res.reshape(-1)
            mine = cls == c
            tail = mine & (slots >= first) & ~picked[..., None].expand(groups, items, roles).reshape(-1)
            freed = mine & (slots >= 0) & (slots < first) & picked[..., None].expand(groups, items, roles).reshape(-1)
            rank_t, rank_f = tail.cumsum(0) - 1, freed.cumsum(0) - 1
            free_slots = torch.full((size + 1,), -1, dtype=slots.dtype, device=slots.device)
            free_slots.scatter_(0, torch.where(freed, rank_f, size), slots)
            to = torch.where(tail, free_slots[rank_t.clamp(0, size)], -1)
            stuck = tail & (to < 0)
            picked = picked | stuck.view(groups, items, roles).any(-1)
            moves.append((c, tail & (to >= 0), to, freed, rank_f))
        return picked, moves

    def _relocate(self, moves: list) -> None:
        """The compaction's relocations after the lent experts left (`_unmap`: their pieces parked from their slots on
        the copy stream): each paired resident's piece copied out of its tail slot into the freed slot after those
        copies, its map entry moved; each freed slot's lent expert keeps the tail slot instead (its layer gets that one
        back at the step's end); the main stream waits for the copies before the forward writes the loan."""
        res, lent = self.residency.device, self.lent_slots
        self._compaction_fence("moves")          # the last step's admissions and demotions land first
        flat_res, flat_lent = res.view(-1), lent.view(-1)
        size = flat_res.numel()
        lists = []
        for c, moving, to, freed, rank_f in moves:
            src = flat_res.clone()
            rank_m = moving.cumsum(0) - 1
            n = moving.sum().int().view(1)
            fetch = torch.zeros(2, size + 1, dtype=torch.int32, device=res.device)
            at = torch.where(moving, rank_m, size)
            fetch[0].scatter_(0, at, src.int())
            fetch[1].scatter_(0, at, to.int())
            # the k-th freed slot's lent expert keeps the k-th moved piece's tail slot (k below the moved count)
            tail_by_rank = fetch[0]
            swap = freed & (rank_f < n)
            flat_lent.copy_(torch.where(swap, tail_by_rank[rank_f.clamp(0, size)], flat_lent))
            flat_res.copy_(torch.where(moving, to, flat_res))
            lists.append((c, fetch[:, :size].contiguous(), n))
        side = self.fetch_stream() if res.is_cuda else None
        if side is not None:
            side.wait_stream(torch.accelerator.current_stream(res.device))
        names = list(self.classes)
        with side if side is not None else contextlib.nullcontext():
            for c, fetch, n in lists:
                sc = self.classes[names[c]]
                self._class_fetch[names[c]](fetch, n, sc.slots(), sc.slots())
        if side is not None:
            for _, fetch, n in lists:
                fetch.record_stream(side)
                n.record_stream(side)
            self._compaction_fence("copies", side)

    def _compaction_fence(self, which: str, side=None) -> None:
        """The compaction's two fences (D8w, C): the main stream waits for the last step's moves ("moves") before the
        compaction reads its slots, and for its copies ("copies", on `side`) before the forward writes the loan."""
        main = torch.accelerator.current_stream(self.residency.device.device)
        if which == "moves" and self.moves_async:
            main.wait_stream(self.moves_stream())
        elif which == "copies" and side is not None:
            main.wait_stream(side)

    def _unmap(self, picked: torch.Tensor, call: int) -> torch.Tensor:
        """`picked` [groups, items] unmapped in every role and logged `(group, −1, item)`, their slots kept with the
        call's number."""
        self.lent_slots.copy_(torch.where(picked[..., None], self.residency.device, self.lent_slots))
        self.lent_call.masked_fill_(picked, call)
        if self.exclusive:                       # out of VRAM into RAM or onto the SSD (docs/dev/v1-glm.md D8b)
            self._park(picked)
        else:
            self.residency.device.masked_fill_(picked[..., None], -1)
        self.record(picked, -1, torch.arange(picked.shape[1], device=picked.device).expand_as(picked))
        return picked

    def record(self, mask: torch.Tensor, a: int, b: torch.Tensor) -> None:
        """Delta records (group, a, b) of each group's `mask` [groups, N] (b [groups, N]), in order, after the group's
        records so far (OVERFLOW where its log is full)."""
        groups, n = mask.shape
        sink = self.delta.shape[1]
        at = (self.n_delta[:, None] + mask.cumsum(1) - 1).long()
        at = torch.where(mask & (at < sink), at, sink)
        g = torch.arange(groups, device=mask.device)[:, None].expand(groups, n)
        self._log.view(-1, 3).index_copy_(0, (g * (sink + 1) + at).reshape(-1),
                                          torch.stack([g, torch.full_like(g, a), b.long()], -1).reshape(-1, 3).int())
        count = mask.sum(1).int()
        self.errors.bitwise_or_(((self.n_delta + count) > sink).any().int() * 2)         # OVERFLOW
        self.n_delta += count

    def _park(self, picked: torch.Tensor) -> None:
        """Exclusive tiers (docs/dev/v1-glm.md D8b, D8l; Maya's `LEND_PARK_LRU`): the lent experts `picked` [groups,
        items], still mapped to their slots, leave VRAM hottest first (ties by group, then id): into free RAM units of
        their classes, else — a short prompt step (D8x) — into the read-ahead rows while they have room (mapped
        SSD-only, their rows in `ahead_map`: the step's hits, moved into RAM after it), else into the units of RAM's
        coldest expert of the same classes when strictly hotter (that one goes to the SSD), else onto the SSD (the file
        holds every piece). A parked piece's slot is copied into its unit (or row)
        now, before the step's staging overwrites it — and, for an expert holding a slot of the step's activation loan,
        before the forward writes the loan (`activations` waits for the copies: D8l). On the device, no host sync (the
        step's first resolve, or a tail step's early start: no synchronizing call — though under a long kernel on the
        copy stream the main stream's kernels were seen held behind it and the host's launches blocking, A's D8l-m1,
        open)."""
        res, host, owner, classes = self.residency.device, self.host_units, self.owner, self.classes32.long()
        groups, items, roles = res.shape
        n, (c_n, u_n) = groups * items, owner.shape
        dev = res.device
        heat = (self.heat.double() if self.heat is not None else torch.zeros(groups, items, device=dev)).reshape(-1)
        cls = classes[:, None, :].expand(groups, items, roles).reshape(n, roles)            # each piece's class
        slots, units = res.reshape(n, roles), host.reshape(n, roles)
        picked = picked.reshape(-1)
        # a lent expert already in RAM (a policy's released spare's owner, mapped back to its spare's slots by its
        # `lend_tail`) stays there; one holding a slot of this step's activation loan is parked as the others (D8l:
        # the forward waits for the copies — once it went to the SSD, step 1's review S1-B1)
        already = picked & (units >= 0).all(1)
        lent = picked & ~already
        # 1. free units: the k-th lent expert (hottest first) needing class c takes c's k-th free unit, if each of its
        # classes has one (a unit a skipped expert would have taken stays free)
        order = torch.argsort(torch.where(lent, -heat, math.inf), stable=True)
        free = (owner == -1) & (torch.arange(u_n, device=dev) < self.capacity[:, None])
        free_units = torch.argsort((~free).int(), dim=1, stable=True)                    # each class's free first
        placed, ranks = lent.clone(), []
        for r in range(roles):
            hot = torch.zeros(n, c_n, dtype=torch.int64, device=dev).scatter_(1, cls[order, r:r + 1], 1)
            rank = (hot * lent[order, None]).cumsum(0).gather(1, cls[order, r:r + 1])[:, 0] - 1
            ranks.append(torch.empty_like(rank).scatter_(0, order, rank))
            placed &= ranks[r] < free.sum(1)[cls[:, r]]
        to = torch.stack([free_units[cls[:, r], ranks[r].clamp(0, u_n - 1)] for r in range(roles)], 1).int()
        to = torch.where(placed[:, None], to, -1)
        rest = lent & ~placed
        if self._rows:                           # D8x: the rest, hottest first, into the rows while they have room
            rank = torch.argsort(torch.where(rest, -heat, math.inf), stable=True)
            row = torch.empty_like(rank).scatter_(0, rank, torch.arange(n, device=dev)) + self._rows_used
            rowed = rest & (row < DEPTH * self.ahead_rows)
            rest &= ~rowed
            self._rows_used += rowed.sum().int()
            self.move_counts[0] += rowed.sum()
        # 2. the rest, hottest first, over RAM's coldest of the same classes while strictly hotter
        ram = (slots == -1).all(1) & (units >= 0).all(1) & ~picked
        over, dropped = self._over_coldest(rest, ram, heat, units)
        to = torch.where(over >= 0, over, to)
        at = torch.arange(n, device=dev)
        placed = to[:, 0] >= 0
        # 3. the maps: parked into their units (−1), the rest and the dropped onto the SSD (−2), the already parked
        # as they were
        sink = c_n * u_n
        flat_owner = torch.cat([owner.reshape(-1), owner.new_zeros(1)])
        for r in range(roles):
            flat_owner.scatter_(0, torch.where(placed, cls[:, r] * u_n + to[:, r].long(), sink), at.int())
        owner.view(-1).copy_(flat_owner[:sink])
        if self._rows:
            self._park_rows(cls, slots, rowed, self.ahead_base(0) + row)
        self._copy_parked(cls, slots, to, placed)
        lent = lent | (picked & ~already)
        res.copy_(torch.where(lent[:, None], torch.where(placed[:, None], -1, -2),
                              torch.where(already[:, None], -1, torch.where(dropped[:, None], -2, slots)))
                  .view(groups, items, roles).int())
        host.copy_(torch.where(lent[:, None], to, torch.where(dropped[:, None], -1, units)).view(groups, items, roles))

    def _over_coldest(self, rest: torch.Tensor, ram: torch.Tensor, heat: torch.Tensor,
                      units: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per class signature, the k-th hottest of `rest` [n] against RAM's k-th coldest (`ram` [n]; heat, then group,
        then id) while strictly hotter: each one's units [n, R] (−1: none) and the coldest displaced [n] (`_park`'s
        step 2, D8x's victims)."""
        n, dev = rest.shape[0], rest.device
        to = torch.full((n + 1, units.shape[1]), -1, dtype=units.dtype, device=dev)    # (+ a sink entry each)
        dropped = torch.zeros(n + 1, dtype=torch.bool, device=dev)
        at = torch.arange(n, device=dev)
        for sig in self._signatures:                                     # [groups] bool: one class per role
            member = sig.repeat_interleave(self.items)
            a = torch.argsort(torch.where(rest & member, -heat, math.inf), stable=True)
            b = torch.argsort(torch.where(ram & member, heat, math.inf), stable=True)
            pair = (at < (rest & member).sum()) & (at < (ram & member).sum()) & (heat[a] > heat[b])
            to.index_copy_(0, torch.where(pair, a, n), torch.where(pair[:, None], units[b], to[n:]))
            dropped.scatter_(0, torch.where(pair, b, n), True)
        return to[:n], dropped[:n]

    def _park_rows(self, cls: torch.Tensor, slots: torch.Tensor, rowed: torch.Tensor, row: torch.Tensor) -> None:
        """D8x: the experts `rowed` [n] parked in landing rows `row` [n] (a short prompt step's): the row map, the rows'
        pieces in the read-ahead sets' request rows (D8g's copies read them) and their runs on the device (a parked row
        holds its piece as a slot does: `_canonical`), then each piece's slot copied into its row (an `expert_fetch@1`
        launch a class, slot → row, the rows strided) on the copy stream — the parking event after `_copy_parked`'s
        follows them."""
        n, roles = slots.shape
        base, room = self.ahead_base(0), DEPTH * self.ahead_rows
        rel = torch.where(rowed, row - base, room)                         # (room: a sink entry)
        self.ahead_map.view(-1).copy_(torch.where(rowed, row, self.ahead_map.view(-1)))
        piece = self.piece.view(n, roles)
        view = self.ahead_view()
        for r in range(roles):
            col = torch.cat([view[:, r, 1:, 0].reshape(-1), view.new_zeros(1)])
            col.index_copy_(0, rel, piece[:, r])
            view[:, r, 1:, 0].copy_(col[:room].view(DEPTH, self.ahead_rows))
        lists = []
        for k, name in enumerate(self.classes):
            rows, runs = self.landing_view(name)
            region = torch.cat([runs[base:], runs.new_zeros(1, *runs.shape[1:])])
            for r in range(roles):
                mine = rowed & (cls[:, r] == k)
                region.index_copy_(0, torch.where(mine, rel, room),
                                   self._canon_dev[name][torch.where(mine, piece[:, r], 0).long()])
            runs[base:].copy_(region[:room])
            mine = (cls == k) & rowed[:, None]                               # [n, roles]
            lists.append((name, *self._slot_list(mine, slots, row[:, None].expand(n, roles)),
                          rows[:, :self.classes[name].unit_bytes]))
        self._fetch_lists(lists)

    @staticmethod
    def _slot_list(mine: torch.Tensor, slots: torch.Tensor, to: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The (slot, destination) list [2, n·R] of the pieces `mine` [n, R] (`to` their destinations); its count."""
        n, roles = slots.shape
        pos = torch.where(mine, mine.reshape(-1).cumsum(0).view(n, roles) - 1, n * roles).reshape(-1)
        ends = [torch.zeros(n * roles + 1, dtype=torch.int32, device=slots.device).scatter_(0, pos, x.reshape(-1))
                for x in (slots.int(), to.int())]                        # (+ a sink entry each)
        return torch.stack([e[:-1] for e in ends]), mine.sum().int().view(1)

    def _fetch_lists(self, lists: list) -> torch.Stream | None:
        """Each (class, list, count, destination): the class's slots into the destination, one fetch launch a class, on
        the store's copy stream after the work enqueued so far (the lists kept until they ran); the stream (None: a CPU
        device, copied at once)."""
        slots = self.residency.device
        side = self.fetch_stream() if slots.is_cuda else None
        if side is not None:
            side.wait_stream(torch.accelerator.current_stream(slots.device))
        with side if side is not None else contextlib.nullcontext():
            for name, fetch, count, dst in lists:
                self._class_fetch[name](fetch, count, self.classes[name].slots(), dst)
        if side is not None:
            for _, fetch, count, _ in lists:
                fetch.record_stream(side)
                count.record_stream(side)
        return side

    def _loan_slots(self) -> tuple[int, int] | None:
        """This step's activation loan in its tail: (the tail's class, the first slot the loan's bytes touch — the
        class's last `_step_loan` bytes; `activations` aligns the start up, never below); None without one."""
        if not self._step_loan or self._step_tail is None:
            return None
        cls, _ = self._step_tail
        c = list(self.classes.values())[cls]
        return cls, (c.size * c.unit_bytes - self._step_gu_loan) // c.unit_bytes

    def _copy_parked(self, cls: torch.Tensor, slots: torch.Tensor, to: torch.Tensor, placed: torch.Tensor) -> None:
        """Each parked piece's slot into its RAM unit, one fetch launch a class (`expert_fetch@1`, slot → unit), on the
        store's copy stream after the work enqueued so far: the step's first resolve waits for them (`wait_parked`)
        before its staging can overwrite a lent slot."""
        lists = [(name, *self._slot_list((cls == k) & placed[:, None], slots, to), c.units())
                 for k, (name, c) in enumerate(self.classes.items())]
        side = self._fetch_lists(lists)
        if side is not None:
            self._parked = torch.Event(device=slots.device)
            self._parked.record(side)

    def wait_parked(self) -> None:
        """The current stream waits for the step's parking copies (before a lent slot is reused)."""
        if self._parked is not None:
            torch.accelerator.current_stream(self.ctx.device).wait_event(self._parked)
            self._parked = None

    # -- D8x: a short prompt's parked experts move into RAM ------------------------------------------------------------
    def _move_start(self) -> None:
        """Phase 1, at a short prompt step's end (after the step's moves joined: every demotion landed), on the current
        stream, eagerly: its experts still parked in the rows, hottest first by (heat, group, id), each paired with
        RAM's coldest of its classes, strictly colder (`_over_coldest`, the parking's order); each victim leaves RAM
        (SSD-only, its `host_units` −1), its units reserved for its parked expert in `owner` only — the parked expert's
        `host_units` stay −1 until its chunk is mapped, so nothing reads or names a unit the thread fills (A's
        D8x2-M1). The pairs, hottest first, are the move's table, copied to the host; the thread copies the rows once
        the event after them has passed."""
        self._move_end = False
        if self._move is not None:
            raise RuntimeError(f"{self.name}: a short prompt's move began over the last one's (D8x2-M2)")
        res, host = self.residency.device, self.host_units
        groups, items, roles = res.shape
        n, dev = groups * items, res.device
        slots, units = res.reshape(n, roles), host.reshape(n, roles)
        heat = (self.heat.double() if self.heat is not None else torch.zeros(groups, items, device=dev)).reshape(-1)
        rows = self.ahead_map.view(-1)
        parked = (rows >= 0) & (slots == -2).all(1)
        to, victim = self._over_coldest(parked, (slots == -1).all(1) & (units >= 0).all(1), heat, units)
        moving = to[:, 0] >= 0
        self._reserve(moving, to)
        self._displace(victim)
        at = torch.arange(n, device=dev)
        room = DEPTH * self.ahead_rows
        order = torch.argsort(torch.where(moving, -heat, math.inf), stable=True)
        rank = torch.empty_like(order).scatter_(0, order, at)
        table = self._move_table.fill_(-1)
        put = torch.where(moving, rank, room)
        table.index_copy_(0, put, torch.cat([at[:, None], rows[:, None], to], 1).int())
        cls = self.classes32.long()[:, None, :].expand(groups, items, roles).reshape(n, roles)
        self._move_at.index_copy_(1, put, torch.stack([at[:, None] * roles + torch.arange(roles, device=dev),
                                                       cls * self.owner.shape[1] + to.long()]))
        item = at.int()[:, None].expand(n, roles)
        self._move_add.index_copy_(1, put, torch.stack([item, to]))
        self.move_counts[1] += moving.sum()
        if self._move_host is None:
            pinned = dev.type == "cuda"
            self._move_host = (torch.empty((room, 2 + roles), dtype=torch.int32, pin_memory=pinned),
                               torch.empty(1, dtype=torch.int32, pin_memory=pinned))
        tab, count = self._move_host
        tab.copy_(table[:room], non_blocking=True)
        count.copy_(moving.sum().int().view(1), non_blocking=True)
        event = None
        if dev.type == "cuda":
            event = torch.Event(device=dev)
            event.record()
        self._move = self._moved = moves.Move(self._step, (self.move_first, self.move_chunk), table[:room], tab,
                                                 count, event)
        self.move_stats["moves"] += 1
        self._mover.submit(self._move)

    def _reserve(self, moving: torch.Tensor, to: torch.Tensor) -> None:
        """Phase 1: the units `to` [n, R] reserved for the experts `moving` [n] in `owner` only (A's D8x2-M1)."""
        owner, (c_n, u_n), roles = self.owner, self.owner.shape, self.roles
        cls = self.classes32.long()[:, None, :].expand(-1, self.items, roles).reshape(-1, roles)
        at = torch.arange(len(moving), device=moving.device)
        flat = torch.cat([owner.reshape(-1), owner.new_zeros(1)])
        for r in range(roles):
            flat.scatter_(0, torch.where(moving, cls[:, r] * u_n + to[:, r].long(), c_n * u_n), at.int())
        owner.view(-1).copy_(flat[:-1])

    def _displace(self, victim: torch.Tensor) -> None:
        """Phase 1: the victims [n] leave RAM — SSD-only, their `host_units` −1 (the file holds every piece)."""
        res, host = self.residency.device.view(-1, self.roles), self.host_units.view(-1, self.roles)
        res.copy_(torch.where(victim[:, None], -2, res))
        host.copy_(torch.where(victim[:, None], -1, host))

    def _move_due(self, launch: int, every: bool = False) -> None:
        """Phase 3, at launch `launch` (`before_launch`, before the step's graph or forward; on the current stream,
        eagerly): the move's chunks due — chunk i at launch (its step + `move_lag` + i), or (`every`: a step that
        parks into the rows or reads ahead into them, A's D8x2-M2) every one left — mapped, after the thread copied
        them (joined if late: counted)."""
        m = self._move
        if m is None:
            return
        due = None if every else launch - m.step - self.move_lag + 1
        if due is not None and due <= m.mapped:
            return
        self._move_wait(m, due)
        upto = m.chunks if due is None else min(due, m.chunks)
        if upto > m.mapped:
            self._move_map(m, m.edges[m.mapped], m.edges[upto])
            m.mapped_at += [launch] * (upto - m.mapped)
            m.mapped = upto
        if m.mapped == m.chunks:
            self._move = None

    def _move_wait(self, m: moves.Move, chunks: int | None) -> None:
        """The host waits until the thread copied `m`'s first `chunks` chunks (None: all): the acquire before their
        map (A's D8x-m2); a wait counted."""
        waited = self._mover.wait(m, chunks)
        self.move_stats["joins"] += bool(waited)
        self.move_stats["join_ns"] += waited

    def _move_map(self, m: moves.Move, lo: int, hi: int) -> None:
        """Entries [lo, hi) of `m` mapped: each parked expert to its reserved units if it is still SSD-only and holds
        them; else (routed meanwhile: admitted to VRAM or kept in RAM) its units freed (A's D8x-M2)."""
        at, held = self._move_at[0, lo:hi], self._move_at[1, lo:hi]                    # [m, R]: phase 1's operands
        item, unit = self._move_add[:, lo:hi]
        res, host, owner = self.residency.device.view(-1), self.host_units.view(-1), self.owner.view(-1)
        now, holds = res[at], owner[held]
        own = holds == item
        ok = self._still_parked(now, own)                # (a piece's role: an expert's tier and reservation are whole)
        res.index_put_((at,), torch.where(ok, -1, now))
        host.index_put_((at,), torch.where(ok, unit, host[at]))
        owner.index_put_((held,), torch.where(own & ~ok, -1, holds))
        self.move_counts[2] += ok[:, 0].sum()
        self.move_stats["entries"] += hi - lo

    @staticmethod
    def _still_parked(now: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Phase 3's reconcile: a moving expert's piece is mapped only if still SSD-only (`now` [m, R], its map) and
        holding its reserved unit (`own` [m, R])."""
        return (now == -2) & own

    def _move_drop(self) -> None:
        """The move's chunks not yet mapped dropped (a re-layout, A's D8x2-m1): the thread joined first, so no unit
        is freed while it writes it; each reservation freed, its expert left SSD-only."""
        m = self._move
        if m is None:
            return
        self._move = None
        self._mover.wait(m)
        table = m.table[m.edges[m.mapped]:len(m.entries)]
        item, owner = table[:, 0].long(), self.owner.view(-1)
        held = self.classes32.long()[item // self.items] * self.owner.shape[1] + table[:, 2:].long()
        owner[held] = torch.where(owner[held] == item[:, None].int(), -1, owner[held])

    def _move_copy(self, m: moves.Move, entries: np.ndarray) -> None:
        """The thread's copies of one chunk's entries (item, row, units by role): each role's row into its unit."""
        for item, row, *units in entries.tolist():
            for r, c in enumerate(self.layer_classes[item // self.items]):
                rows, _ = self.landing_view(c.name, device=False)
                np.copyto(c.host_view()[units[r]].numpy(), rows[row, :c.unit_bytes].numpy())

    def reservations(self) -> list[tuple[int, int, int]]:
        """D8x: the move's live reservations, (class index, unit, item): RAM units `owner` names for a parked expert
        whose chunk is not yet mapped (its `host_units` −1: A's D8x2-M1)."""
        m = self._move
        if m is None:
            return []
        self._mover.entries(m)
        left = m.entries[m.edges[m.mapped]:]
        return [(int(self.class_table[item // self.items, r]), u, item)
                for item, _, *units in left.tolist() for r, u in enumerate(units)]

    def start_step(self, early: bool = False) -> None:
        """The step's first device work (its first resolve; or, `early`, a tail step's under exclusive tiers before its
        activation loan is handed out, so its lent experts are parked from intact slots, the copies under the layers
        before the first MoE one — its first resolve then skips it): its counts and error words from zero, its edits
        applied, its slots borrowed. (No flag survives into a graph's capture: an early start is eager only.)"""
        if self._started and not early:
            self._started = False
            return
        self._started = early
        if self.pending_demotions is not None:  # every call's demotions enqueued by its step's join (D8t)
            raise RuntimeError(f"{self.name}: a call's demotions outlived its step (none may enter the next one, or "
                               "a graph's capture)")
        if self._ahead_signalled:               # every read-ahead waited in its step (D8u, A's m2)
            raise RuntimeError(f"{self.name}: layers {sorted(self._ahead_signalled)}'s read-ahead was signalled and "
                               "never waited (its request rows would be rewritten under a read in flight)")
        if self.exclusive:
            self.recorded.clear()
        if self.ram_heat is not None:            # the last step's decode tokens into RAM's heat, before its counts go
            tokens = self.counts[0].sum() / self.top_k
            self.ram_heat.mul_(torch.pow(self._ram_decay_t, tokens)).add_(self.counts)
        for t in self.zeroed:
            t.zero_()
        self.residency.apply(self.edit_errors)
        self.tenancy.apply(self._step)          # the tenants' returns and grants (eager steps), before any lending
        self.begin()

    def _swap(self, commit: int, swaps: list[tuple[int, int, bool]]) -> None:
        """A host policy's swaps, two-phase: the outgoing items unmapped at launch commit + 2, the incoming copied into
        their slots after it and mapped at commit + 2 + LAND (every edit expecting what the host's view holds)."""
        if self.policy.device_owned:
            raise RuntimeError(f"{self.name}: the policy edits its device-owned cache")
        moves: dict[int, tuple[list[int], list[int]]] = {}
        for g, i, resident in swaps:
            moves.setdefault(g, ([], []))[not resident].append(i)
        view, groups, unmap, map_ = self.residency.host, list(self._order), [], []
        copies = self._copies.setdefault(commit + LAG, [])
        for g, (ins, outs) in moves.items():
            if len(ins) != len(outs):
                raise ValueError(f"{self.name}: group {g}: {len(ins)} items in, {len(outs)} out (a swap keeps slots)")
            for a, b in zip(ins, outs, strict=True):
                for r, c in self.groups[groups[g]].items():
                    slot = int(view[g, b, r])
                    unmap.append((g, b, r, slot, -1))
                    map_.append((g, a, r, int(view[g, a, r]), slot))
                    copies.append(c.copy(int(self._host[g, a, r]), slot, commit + LAG, commit + LAG + LAND))
        self.residency.edit(commit, unmap)
        self.residency.edit(commit, map_, later=LAND)

    # -- helpers ------------------------------------------------------------------------------------------------------
    def _own_bytes(self, loan: bool = True) -> int:
        """The bytes a staging layout keeps for the large passes' buffers — and, `loan`, the step-peak loan's
        (`moe.lend_peak`: reserved there where the cache cannot lend it, its activations at the end) —, aligned; below
        them, at its start, the hosted tenants' R and S (`tenancy.own`)."""
        if not self.tail:
            return 0
        cls, n = self.tail
        nbytes = n * list(self.classes.values())[cls].unit_bytes if loan else \
            max((f() for f in self.tail_bytes), default=0)      # (not the tail's slots less the loan: their rounding)
        if loan and self.tail_down:             # (a whole-expert tail's n holds part of it: the whole need here)
            nbytes = max(nbytes, max((f() for f in self.tail_bytes), default=0) + self._loan_bytes)
        return -(-nbytes // self._align) * self._align + self.tenancy.own     # (tenants' R and S at its start)

    def _step_loan_bytes(self, at: int) -> int:
        """The loan of a step of `at` prompt tokens: its share of the worst step's plus the fixed bytes, aligned (at
        most the worst's: the caller's `min`)."""
        return -(-(int(self._loan_per_token * at) + self._fixed(at)) // self._align) * self._align

    def _fixed(self, at: int) -> int:
        """The loan's fixed bytes for a step of `at` prompt tokens: `moe.loan_fixed_mib`, tapered (`loan_taper`)."""
        if self._loan_taper is None or at <= self._loan_taper[0]:
            return self._loan_fixed
        full, zero = self._loan_taper
        return max(int(self._loan_fixed * max(0.0, (zero - at) / (zero - full))), LOAN_SLACK)

    def _largest(self, at: int) -> int:
        """The bytes one loan range of a step of `at` prompt tokens holds whole (`loan_largest`)."""
        return int(self._loan_largest * self._peak_per_token * at)

    def _tail(self, slots: Callable[[SlotClass], int]) -> tuple[int, int] | None:
        """The tail under `ring_lend = "tail"` (D11), where steps stream: the largest class arena — the first role's
        class most groups have, ties to the lower class index — and its last n slots, enough for the clients'
        `tail_bytes`; refused where that class's other cache slots (`slots(c)` cache slots, less the tail's) cannot
        lend a prefill pass's staging (D5): a tail step then always stages, never short."""
        if self.ring_lend != "tail" or not self.ring_tokens:        # (`resolver` stops streaming where none lends)
            return None
        classes = list(self.classes.values())
        first = [classes.index(self.groups[g][0]) for g in self._order]
        cls = max(sorted(set(first)), key=first.count)
        c = classes[cls]
        n = self._split(max((f() for f in self.tail_bytes), default=0), self._loan_bytes, cls, slots,
                        self._largest(_profiled_tokens(self.ctx.options)))
        if slots(c) - n < self.prefill:
            raise ValueError(f"{self.name}: ring_lend tail (moe.ring_lend): class {c.name} lends {slots(c)} cache "
                             f"slots, {n} of them its tail ({n * c.unit_bytes} bytes): the rest cannot stage a "
                             f"prefill pass's {self.prefill} misses")
        return cls, n

    @property
    def rounds_q(self) -> int:
        """D8s: a round's RAM (and read-ahead) slots a class."""
        return min(ROUND_SLOTS, max(1, self.prefill // 4))

    @property
    def rounds_able(self) -> bool:
        """D8s (docs/dev/v1-glm.md): a staging step under exclusive tiers may stage its misses in rounds through a fixed
        set of slots — every pass pipelines (its clients compute part by part) and the policy admits no prompt row's
        misses (no staged piece must outlive its round)."""
        if not (self.exclusive and self._pipelining and getattr(self.policy, "prompt_admissions", True) is False):
            return False
        names = list(self.classes)                # past the tail's slots (gate/up's n, the down classes' m)
        tail = {names[self.tail[0]]: self.tail[1]} if self.tail else {}
        tail |= {names[c]: m for c, m in self.tail_down.items()}
        return bool(self._lend_room) and all(n - tail.get(c, 0) >= 2 * (self.rounds_q + self.landing_rows)
                                             for c, n in self._lend_room.items())   # (whole experts: a margin)

    @property
    def whole_tail(self) -> bool:
        """D8w (docs/dev/v1-glm.md): under exclusive tiers a tail lends its experts whole — the tail's class's last n
        slots and each other role's class's last m — so no lent expert's piece is displaced unused."""
        return self.exclusive and self.roles > 1

    def _shares(self) -> dict[int, float]:
        """Per class of the tail's other roles: the share of the target's groups whose piece of that role it holds."""
        classes, groups = list(self.classes.values()), list(self._order)[:self.borrowing_groups]
        count: dict[int, int] = {}
        for g in groups:
            for r in range(1, self.roles):
                c = classes.index(self.groups[g][r])
                count[c] = count.get(c, 0) + 1
        return {c: k / len(groups) for c, k in count.items()}

    def _down(self, n: int, slots: Callable[[SlotClass], int] = lambda c: c.cap) -> dict[int, int]:
        """A whole-expert tail of n experts in the tail's class: each other class's last m slots, m its share of n
        (the experts' pieces of its roles), at most what leaves the class a prefill pass's staging outside it (as the
        tail's class)."""
        if not self.whole_tail:
            return {}
        classes = list(self.classes.values())
        return {c: max(0, min(int(n * share), slots(classes[c]) - self.prefill)) for c, share in self._shares().items()}

    def _split(self, buffers: int, loan: int, cls: int, slots: Callable[[SlotClass], int], big: int = 0) -> int:
        """The tail's n slots in class `cls` for the passes' `buffers` and the `loan`'s bytes: with a whole-expert
        tail, the buffers in class `cls`'s slots (the passes' views are one range: `tail_view`) and the loan in
        theirs past them (all of them: `_gu_loan`) and its other classes' last m (`_down`), one of those ranges at
        least `big` bytes (the step's largest allocation: `loan_largest`)."""
        classes = list(self.classes.values())
        unit = classes[cls].unit_bytes
        n = -(-(buffers + loan) // unit)
        if not self.whole_tail:
            return n
        per = unit + sum(share * classes[c].unit_bytes for c, share in self._shares().items())
        n = max(-(-buffers // unit), -(-(buffers + loan) // int(per)))
        while n < slots(classes[cls]):
            down = [m * classes[c].unit_bytes for c, m in self._down(n, slots).items()]
            if n * unit + sum(down) >= buffers + loan and max([n * unit - buffers, *down]) >= big:
                break
            n += 1
        return n

    def _held_out(self) -> dict[str, int]:
        """Per class, the cache slots the placement policy reserves outside what a step can lend (`reserved` a group in
        each of its roles' classes: F10's spares)."""
        reserved = int(getattr(self.policy, "reserved", 0))
        held = dict.fromkeys(self.classes, 0)
        for g in self._order:
            for c in self.groups[g].values():
                held[c.name] += reserved
        return held

    def _check_pinned(self) -> None:
        """D4: placement never follows free memory. A pinned arena that did not get its pinned size (it grows above
        the paged floor like a fill) refuses to serve."""
        if self._pinned is not None and self.arena.capacity < self._pinned:
            raise RuntimeError(
                f"{self.name}: the pinned cache ({', '.join(f'{c.name}={c.cap}' for c in self.classes.values())}) "
                f"does not fit above the paged floor: the arena got {self.arena.capacity * self.granule / 2**30:.3f} "
                f"of {self._pinned * self.granule / 2**30:.3f} GiB")

    @property
    def profile_dir(self) -> pathlib.Path:
        """The directory a profile's name is relative to: the experts' file's, as the weight source reads it (a hub
        cache's snapshot links resolve into its blob directory), so `holon_tools profile` writes where this reads."""
        return pathlib.Path(next(iter(self.classes.values())).pieces[0][3][0].path).parent

    @property
    def checkpoint(self) -> list[list]:
        """The files the pieces are read from, `[name, bytes]` each (as resolved: a hub cache's blob is named by its
        content hash), which a profile records: profiles of different files may share a directory (a hub cache's
        blobs)."""
        paths = {e.path for c in self.classes.values() for *_, extents in c.pieces for e in extents}
        return sorted([os.path.basename(p), os.path.getsize(p)] for p in paths)

    @functools.cached_property
    def _profile_counts(self) -> np.ndarray:
        """The routing counts that seed the cache, by group (docs/dev/v1-auto-config.md D4): from `profile`'s JSON
        file `{"checkpoint": …, "layers": {"<group>": [count per item]}}` beside the checkpoint (its name relative to
        the checkpoint's directory, so plans record no host path), else from a profile shipped in PROFILES, else none
        (a cold cache; `none`: cold, asked for). A profile counts only if the largest file it was counted on, the
        target's, is this checkpoint's: an auxiliary model's (an MTP head's) file and group may be absent on either
        side, and groups it does not name count zero. It only seeds the cache, so one that does not fit is warned
        about, never fatal."""
        counts = np.zeros(self.residency.host.shape[:2])
        counts.setflags(write=False)                    # (cached: every materialize seeds from it, none writes it)
        if self._profile == "none":                     # `moe.placement.profile=none`: a cold cache, asked for
            return counts
        name = pathlib.PurePath(self._profile)
        named = [self.profile_dir / name] if self._profile and not name.is_absolute() and ".." not in name.parts else []
        if self._profile and not named:
            print(f"holon: {self.name}: routing profile {self._profile} not used (a name relative to the checkpoint's "
                  "directory)", file=sys.stderr)
        for path in named + sorted(PROFILES.glob("*.json")):
            try:
                data = json.loads(path.read_text())
                files = data.get("checkpoint") or []
                if not files or not any(_same(max(files, key=lambda f: f[1]), c) for c in self.checkpoint):
                    raise ValueError(f"counted on {files}, not on this checkpoint {self.checkpoint}")
                rows = {self._order[int(g)]: np.asarray(row, dtype=np.float64) for g, row in data["layers"].items()
                        if int(g) in self._order}
                if any(r.shape != (self.items,) or (r < 0).any() for r in rows.values()):
                    raise ValueError(f"not {self.items} counts per group")
            except (OSError, ValueError, KeyError, TypeError) as e:
                if path in named:
                    print(f"holon: {self.name}: routing profile {self._profile} not used ({e})", file=sys.stderr)
                continue
            counts = np.zeros(self.residency.host.shape[:2])
            for g, row in rows.items():
                counts[g] = row
            counts.setflags(write=False)
            print(f"holon: {self.name}: routing profile {'shipped ' * (path not in named)}{path.name}", file=sys.stderr)
            return counts
        print(f"holon: {self.name}: no routing profile for this checkpoint: the cache starts cold", file=sys.stderr)
        return counts


def lend_room(cached: dict[str, int], held: dict[str, int], tails: dict[str, int]) -> dict[str, int]:
    """Per lending class, the cache slots its borrowing steps can lend at fewest (D5): `cached` (its cache slots, the
    tenants' R and S never among them) less the policy's spares (`held`) a step without a tail keeps, or less the tail
    a tail step takes (`tails`; it lends past the spares). A layout lends where each holds a pass's staging."""
    return {c: n - max(held[c], tails.get(c, 0)) for c, n in cached.items()}


def _profiled_tokens(options: dict) -> int:
    """The prompt tokens of the startup profile's worst step, whose `peak` a loan shares out by tokens:
    `max_step_tokens` in rows of at most `max_model_len`, at most `max_seqs` of them (the core's `profile_rows`) —
    fewer than `max_step_tokens` at a short context (`holon_tools profile --max-model-len 4096` on a 32K-step
    deployment: shared over 32K tokens, a 1,293-token step's share was an eighth of its need)."""
    step = max(options.get("max_step_tokens", 1), 1)
    return max(min(step, options.get("max_seqs", 1) * options.get("max_model_len", step)), 1)


def _same(a: list, b: list) -> bool:
    """Whether a profile's `[file name, bytes]` is a checkpoint's: the same size, and the same name where both are a
    hub cache's content hashes (a local copy under another name matches by size: a profile only seeds the cache)."""
    hashes = all(len(x[0]) == 64 and all(c in "0123456789abcdef" for c in x[0]) for x in (a, b))
    return a[1] == b[1] and (a[0] == b[0] or not hashes)


class _Budget:
    """What a policy seeds within: the arena pool's bytes past every class's null and staging slots, each class's
    pinned slots; an item takes a slot in each of its roles' classes. `floors` (class -> items): the store's layout
    wants that many of the class's items first (`warm_start`). `prepaid` (group -> entries): the tenants' entries
    (`tenancy.py`), their bytes outside `nbytes`: a group's first items cost none, as many as its entries (the layout
    puts its coldest there); `entries` counts their slots per class, `ordinary` the others."""

    def __init__(self, store: TieredStore, nbytes: int, floors: dict[str, int] | None = None,
                 prepaid: dict[int, int] | None = None) -> None:
        self.left, self.taken, self.granted = nbytes, dict.fromkeys(store.classes, 0), []
        self.classes = [list(store.groups[g].values()) for g in store._order]      # per group (in map order)
        self.floors = floors or {}
        self.prepaid, self.entries = dict(prepaid or {}), dict.fromkeys(store.classes, 0)
        self.prepaid_entries = sum(self.prepaid.values())

    def take(self, group: int, item: int) -> bool:
        classes = self.classes[group]
        paid = self.prepaid.get(group, 0) > 0
        cost = 0 if paid else sum(c.unit_bytes for c in classes)
        if cost > self.left or any(self.taken[c.name] + classes.count(c) > c.cap for c in classes):
            return False
        self.left -= cost
        self.granted.append((group, item))
        for c in classes:
            self.taken[c.name] += 1
            self.entries[c.name] += paid
        self.prepaid[group] = self.prepaid.get(group, 0) - paid
        return True

    @property
    def ordinary(self) -> dict[str, int]:
        """Per class, its items outside the entries."""
        return {c: n - self.entries[c] for c, n in self.taken.items()}

    def warm_start(self, profile: np.ndarray) -> list[tuple[int, int]]:
        """F2's order (`f2`), each floored class's first `floors[c]` items of it moved to the front."""
        order = self.f2(profile)
        if not self.floors:
            return order
        front = {}
        for name, n in self.floors.items():
            mine = [(g, i) for g, i in order if any(c.name == name for c in self.classes[g])]
            front |= dict.fromkeys(mine[:n])
        return list(front) + [x for x in order if x not in front]

    @staticmethod
    def f2(profile: np.ndarray) -> list[tuple[int, int]]:
        groups, items = profile.shape
        ranked = np.lexsort((np.broadcast_to(np.arange(items), profile.shape), -profile), axis=-1)   # per group
        floor = [(g, int(ranked[g, n])) for n in range(min(FLOOR, items)) for g in range(groups)]
        group, item = np.divmod(np.arange(profile.size), items)
        rest = np.lexsort((group, item, -profile.ravel()))
        taken = set(floor)
        return floor + [(int(group[x]), int(item[x])) for x in rest if (int(group[x]), int(item[x])) not in taken]


def _superset(desc: tuple) -> int:
    """A descriptor (fd, O_DIRECT, offset, nbytes)'s bytes in a landing row: its 4 KiB-aligned superset (O_DIRECT),
    else its own, rounded to 4 KiB."""
    _, direct, offset, nbytes = desc
    lo, hi = (offset // ALIGN * ALIGN, -(-(offset + nbytes) // ALIGN) * ALIGN) if direct else (0, nbytes)
    return -(-(hi - lo) // ALIGN) * ALIGN if nbytes else 0


def _runs(desc: np.ndarray) -> np.ndarray:
    """Each piece's runs in a landing row [P, X, 2] from its descriptors [P, X, 4] (fd, O_DIRECT, offset, nbytes): the
    I/O worker's rule (kernels.cpu_task's `plan_copy`) — each extent's aligned superset at the row's next aligned
    offset, (offset in the row, nbytes) of its bytes; (0, 0) past them."""
    runs, at = np.zeros((*desc.shape[:2], 2), dtype=np.int64), np.zeros(desc.shape[0], dtype=np.int64)
    for x in range(desc.shape[1]):
        direct, offset, nbytes = desc[:, x, 1] != 0, desc[:, x, 2], desc[:, x, 3]
        lo = np.where(direct, offset // ALIGN * ALIGN, offset)
        hi = np.where(direct, -(-(offset + nbytes) // ALIGN) * ALIGN, offset + nbytes)
        some = nbytes > 0
        runs[:, x, 0] = np.where(some, at + offset - lo, 0)
        runs[:, x, 1] = np.where(some, nbytes, 0)
        at += np.where(some, -(-(hi - lo) // ALIGN) * ALIGN, 0)
    return runs


def _canonical(desc: np.ndarray) -> np.ndarray:
    """Each piece's runs [P, X, 2] in a row that holds it as a slot does (D8x's parked rows, written by a slot's copy):
    its extents back to back from the row's start, (offset, nbytes); (0, 0) past them."""
    nbytes = desc[:, :, 3].astype(np.int64)
    return np.stack([np.where(nbytes > 0, np.cumsum(nbytes, 1) - nbytes, 0), nbytes], -1)


def _offsets(extents: list[Extent]) -> list[tuple[Extent, int]]:
    """Each extent with its offset in the piece (the pieces are their extents, concatenated)."""
    out, at = [], 0
    for e in extents:
        out.append((e, at))
        at += e.nbytes
    return out


class _Reads:
    """A layer's SSD reads (exclusive tiers): `cpu_task@1`'s copy task over its roles' descriptors, RAM tier pools and
    request rows, bound once the pools exist (the I/O worker reads `native` when it starts, after this); its layer the
    group of `resolver` (its row of the tables, once attached)."""

    def __init__(self, store: TieredStore, resolver: DeviceResolver, ahead: bool = False, half: int = 0) -> None:
        self.store, self.resolver, self.ahead, self.half, self.task = store, resolver, ahead, half, None

    def bind(self) -> None:
        if self.task is None:                   # landing rows, their runs, kept pieces into the RAM units
            s, g = self.store, self.resolver.group
            io = s.ahead_view(device=False)[g % DEPTH] if self.ahead else \
                s.io_pool.view(torch.int32, (s.halves, s.roles, 1 + s.landing_rows, 3))[self.half]
            self.task = s.io.copy([(s.descriptors[c.name], *s.landing_view(c.name, device=False)[:1], io[r],
                                    s.landing_view(c.name, device=False)[1], c.host_view())
                                   for r, c in enumerate(s.layer_classes[g])])

    def idle(self) -> None:
        """A task never signalled (`fit` at f ≥ 1: the worker bound in the build, its store inclusive)."""
        self.task = self.store.io.copy([])

    @property
    def native(self):
        return self.task.native

    def __call__(self) -> None:
        self.task()


def _parse_cache(text: str) -> dict[str, int | float]:
    """`cache`: `<class>=<slots>` items, comma-separated, a slot count or (with a point) a fraction of the class's
    pieces; a class a name or a pattern (`aux.*`: an MTP head's classes; `*` the classes nothing else names, see
    `_cache_of`). Empty: every class fills free VRAM up to all its pieces."""
    out = {}
    for item in filter(None, (s.strip() for s in text.split(","))):
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"cache item {item!r}: expected <class>=<slots or fraction>")
        out[name.strip()] = float(value) if "." in value else int(value)
    return out


def _cache_of(cache: dict[str, int | float], cls: str) -> int | float | None:
    """Class `cls`'s pinned cache: its own item, else the first pattern (fnmatch) naming it, `*` last; None: fill."""
    if cls in cache:
        return cache[cls]
    return next((v for k, v in sorted(cache.items(), key=lambda kv: kv[0] == "*") if fnmatch.fnmatchcase(cls, k)),
                None)
