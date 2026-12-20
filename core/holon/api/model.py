"""Model plugin contract: recipes, ModelSpec, weight maps, units, BuildCtx (design §5.1).

A model is primarily a pure function `recipe(cfg, source) -> ModelSpec` that composes units by `Ref`. It imports only
`holon.api`; its identity is `canonical_hash(spec)`.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .terms import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    import torch

    from .batch import StepCtx
    from .frontend import FrontendBundle
    from .memory import Pool
    from .ops import KernelSpec
    from .platform import Fingerprint
    from .quant import QTensor
    from .state import StateSpec


@dataclasses.dataclass(frozen=True, slots=True)
class LayerDecl:
    mixer: Ref
    ffn: Ref
    kind: str = ""  # free label for selectors and telemetry, e.g. "full_attention", "linear_attention"


@dataclasses.dataclass(frozen=True, slots=True)
class WeightRule:
    """Map checkpoint tensor names onto unit parameters, optionally through a registered value transform.

    `pattern` and `target` use `{i}` for the layer index and `{name}` for any other captured span. With `stack`
    naming a capture (e.g. "e"), its integer indexes dim 0 of the target: one tensor per index fills a stack.
    """

    pattern: str
    target: str
    transform: str | None = None
    stack: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class WeightMap:
    source: str                        # weight-source kind, e.g. "hf_safetensors"
    rules: tuple[WeightRule, ...]
    root: str = ""                     # prefix stripped from checkpoint names
    skip: tuple[str, ...] = ()         # prefixes ignored (e.g. a tied output head, a vision tower)
    only: tuple[str, ...] = ()         # when set, the only prefixes read (a model sharing a checkpoint with another)


@dataclasses.dataclass(frozen=True, slots=True)
class Residual:
    """The trunk's residual stream when it is not `[T, hidden]` in the engine's dtype (e.g. hyper-connection streams):
    what `embed` returns, every block takes and returns, taps and `Drafter.run` see, and the final `norm` reads (it
    returns `[T, hidden]` for `lm_head`)."""

    width: int
    dtype: str                          # a torch dtype's name, e.g. "float32"


@dataclasses.dataclass(frozen=True, slots=True)
class ModelSpec:
    """`block`'s class may declare state over all layers, with the same `state_specs(params, layers, ctx)` and
    `planner(params, specs, ctx)` hooks as a mixer's (e.g. a composite block forwarding a wrapped unit's, found with
    `BuildCtx.unit_class`); there, a group of `Slot` state without a planner is refused."""

    hidden: int
    vocab: int
    layers: tuple[LayerDecl, ...]
    block: Ref                          # residual wiring unit, e.g. Ref("std.blocks.prenorm@1")
    embed: Ref
    norm: Ref
    lm_head: Ref
    weights: WeightMap
    residual: Residual | None = None    # None: [T, hidden] in the engine's dtype


@dataclasses.dataclass(frozen=True, slots=True)
class AuxSpec:
    """A model built beside the target for a plugin (e.g. a draft head): `unit` builds it, given `layers` (numbered
    from 0 within it; their mixers' state is bound under the aux model's namespace — only theirs: unlike the target's
    `ModelSpec.block`, an aux unit declares none); `weights` loads it."""

    unit: Ref
    layers: tuple[LayerDecl, ...]
    weights: WeightMap


class BuildCtx(Protocol):
    """Everything a unit may use while building. Units get other units only through `unit` (invariant 2)."""

    device: torch.device
    dtype: torch.dtype
    fingerprint: Fingerprint
    options: Mapping[str, Any]   # deployment options units may read (e.g. "page_size"); unknown keys → defaults

    def unit(self, ref: Ref, **site: Any) -> Unit: ...

    def unit_class(self, ref: Ref) -> Any:
        """The registered class (factory) serving `ref`, without building it: a composite unit forwards the
        `state_specs` / `planner` of a unit it wraps by Ref, without importing it."""

    def select_kernel(self, op: str, *, site: str, **facts: Any) -> KernelSpec:
        """The kernel for versioned `op` (e.g. "attention.paged_decode@1") given canonical `facts` (shapes,
        dtypes and layouts as plain values): chosen among available kernel plugins by device, `supports(facts)`
        and priority, or pinned by the deployment; recorded for the lock under `site` (design §5.4). The caller
        creates its own instances with `spec.impl(ctx, **facts)` — instances hold plans, so they are not shared."""

    def candidates(self, op: str, facts: dict[str, Any]) -> list[KernelSpec]:
        """Every kernel for versioned `op` that runs here and supports `facts`, before any choice: nothing is recorded
        (a unit that needs one provider's kernel asks first, then selects — or binds no site)."""

    def state(self, spec_name: str, layer: int) -> tuple[StateSpec, Pool] | None:
        """The spec and pool holding state `spec_name` for `layer` (e.g. its KV pages); None in a model-only build,
        where units run without state (attention over each whole sequence)."""

    def static(self, name: str, shape: tuple[int, ...], dtype: torch.dtype, *, shared: bool = False) -> torch.Tensor:
        """A static device buffer, stable across graph replays (design §7.4). Allocate it while building, never while
        running (a step may be a graph capture); a per-token buffer holds a step's most tokens, max(max_step_tokens,
        max_verify_tokens) (options; max_verify_tokens: a verify step's most, at most max_seqs · (1 +
        max_draft_tokens), `hooks.DeclaresVerifyTokens`). `shared` (ABI 1.12): one buffer for the engine, whichever
        model's namespace asks (otherwise each auxiliary model gets its own), for a table such that: its name, shape
        and dtype determine its bytes (its parameters in its name, e.g. a rotary table's); every asker fills exactly
        those bytes or only reads them after a filler has run; nothing writes it after the build."""

    def workspace(self, name: str, nbytes: int) -> torch.Tensor:
        """Kernel scratch memory, accounted by the ledger (design §5.6 rule 1)."""

    def pool(self, name: str, *, unit_bytes: int, segments: int = 1, min_units: int = 0,
             pref_units: int = 0, device: Literal["device", "host"] = "device", mapped: bool = False,
             fill: bool = False, priority: int = 0, tokens_per_unit: int | None = None) -> Pool:
        """A plugin's own pool of units, sized by the ledger with the fixed pools (design §6.1): `pref_units` when
        the budget allows, else `min_units`.

        `tokens_per_unit` (ABI 1.12): a device pool sized per token as the paged state is — the paged floor, then the
        paged pools' equal tokens, within the context's clamp —, at least one request's tokens (the core sets
        `min_units`; give `unit_bytes` only).

        `fill`: sized after a floor of paged state (`EngineConfig.paged_min_tokens`) instead, higher `priority` first,
        up to `pref_units`; paged state takes the rest. `device="host"`: page-locked host memory of exactly its bytes,
        allocated at once and kept for the engine's lifetime, within `EngineConfig.host_memory` (as many units between
        `min_units` and `pref_units` as it allows); request it at the latest in `before_materialize`
        (`hooks.RequestsPools`; a state tier allocates its own at `attach`, `TierCtx.host_pool`).
        `mapped`: device kernels may also read and write it in place (`Pool.device_view`). MemOps copy units between
        host and device pools (`MemOp.after`, `lands_by`)."""

    def host_left(self) -> int | None:
        """The host memory pools may still take (ABI 1.7): the least of the host budget (`EngineConfig.host_memory`)
        less every host pool requested so far and, read now, the RAM available less `holon serve`'s headroom
        (docs/dev/v1-auto-config.md D1); None without a host budget. A unit sizing a host pool to what is left asks it
        before the request. Unlike `TierCtx.host_left` (a state tier's, after the final materialize), it is not gated
        on `clamp_context` and reads the live RAM too: sizing a pool to the host is placement, which a lock-writing
        run may do, where a tier taking less than its option asks would change what the lock serves."""

    def host_total(self) -> int:
        """The host's RAM (ABI 1.8): `MemTotal`, or the lowest cgroup limit above this process where lower — what a
        model's minimum host RAM is compared with."""

    def allocated(self) -> int | None:
        """Bytes the device allocator has handed out (ABI 1.15); None off a GPU or when the platform can't tell. Two
        reads bracket what a build between them holds (e.g. a drafter's weights and buffers, for its start log)."""

    def shared(self, key: str, factory: Callable[[BuildCtx], Any]) -> Any:
        """One object per engine for `key` (by convention the provider's resource name, e.g. "cpu_task.worker"): the
        first call builds it with `factory(ctx)`, where `ctx` is the engine's own context even when an auxiliary
        model's units ask (so its pools are not namespaced); every later call returns it. The core calls the hooks it
        defines: `RequestsPools`, `ResetsState`, `EditsBeforeLaunch`, `ObservesCommits`, `ShutsDown`, `Reports`
        (`holon.api.hooks`). One a drafter's units reach runs in the step's tail graph too (the tail rule,
        `holon.api.decoding`)."""

    def aux_model(self, namespace: str, spec: AuxSpec, tensors: Iterable[tuple[str, torch.Tensor | QTensor]],
                  options: Mapping[str, Any] | None = None) -> torch.nn.Module:
        """Build, state-bind and load an auxiliary model (engine builds only). Its units see a child context in which
        state names and planner groups are `<namespace>.<name>` and `options` add to the deployment's (e.g.
        `planner.device_lens` for a model that only ever runs as sub-steps); at step time `StepCtx.view(namespace)`
        gives them the same mapping."""

    def weight_source(self, path: str) -> WeightSource:
        """The checkpoint at `path` (a drafter's own), read by the weight-source plugin whose manifest recognises it."""

    def tap(self, layer: int, consume: Callable[[torch.Tensor, StepCtx], None]) -> None:
        """Have the target's trunk call `consume(h, ctx)` every step with its residual stream after layer `layer` (h
        [T, H], or `ModelSpec.residual`'s [T, width]; every token of the step: the next layer's input, before its norm),
        inside the step's graph when it is captured (engine builds: a drafter registers its taps while it is built).
        `h` is valid during the call only (the next layer may reuse it): the consumer keeps what it needs in its own
        static buffers — a copy, or an fp32 accumulation — allocated with `static` at build time, sized for a step's
        most tokens."""


class Unit(Protocol):
    """A built component (op, norm, block, mixer, ffn …), typically a `torch.nn.Module`. Optional hooks
    (`holon.api.hooks`): FinalizesWeights, BindsKernels, AdoptsWeights."""

    def forward(self, *args: Any) -> Any: ...


class WeightSource(Protocol):
    """A checkpoint: its tensors plus the metadata to build and serve it. Its plugin's manifest declares `detect`
    patterns (`[support]`) so the core can tell which source reads a path without importing anything."""

    kind: str
    name: str                          # the display name, cheap (no hashing): the `<name>` of `identity()`
    arch: str                          # resolved to the model plugin providing `arch.<arch>`
    eos_token_ids: frozenset[int]      # the stop set

    def config(self) -> Mapping[str, Any]:
        """HF-style configuration (the keys recipes read)."""

    def tensors(self) -> Iterator[tuple[str, torch.Tensor | QTensor]]:
        """Checkpoint tensors by checkpoint name; quantized ones as `QTensor`s (adopted by their unit, design §5.5)."""

    def tokenizer(self) -> Any:
        """The checkpoint's tokenizer with its chat template (a transformers fast tokenizer)."""

    def identity(self) -> str:
        """The checkpoint's identity for plans and lock histories (design §4.3): `<name>@<build>`, the build a
        hash of the files that define the weights. Path segments joined by "/" (e.g. a hub id) are allowed."""


@dataclasses.dataclass(frozen=True)
class Resolved:
    """A weight-source plugin's claim of a model reference that is not a local path (`hooks.ResolvesRefs`)."""

    what: str                          # what will be fetched, for the log (e.g. "<repository>/<file>")
    nbytes: int | None                 # its total size, from the listing; None: unknown
    fetch: Callable[[], str]           # fetches it (into the plugin's cache) and returns the local path


class ModelPlugin(Protocol):
    """Declares the architectures it builds as `arch.<name>@1` resources in its manifest."""

    def recipe(self, cfg: Mapping[str, Any], source: str) -> ModelSpec: ...

    def bundle(self, source: WeightSource) -> FrontendBundle:
        """Tokenizer, chat template and parsers for the checkpoint `source` reads (`holon serve` may call it on a
        worker thread while the engine starts)."""

    # Optional hooks (`holon.api.hooks`): DeclaresDraftHead, TrainedContext, Spills, HintsSources, Lockless.
