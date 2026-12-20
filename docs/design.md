# Holon — Design

Status: draft for review · Date: 2026-10-06

---

## 0. Summary

Holon is a microkernel LLM inference engine. A small core (~5k LOC Python, hard cap 6k) fixes only the
timing structure of a step, memory accounting, the plugin resolver and a handful of typed contracts. **Models,
layer types, quantization formats, kernels, cache/offload policies, speculative decoding, sampling, grammars,
schedulers, frontends and parallelism are all plugins.** Every supported (model, GPU class) ships with
best-known, human-tuned defaults. Optionally, a trusted judge and a supervisor let a capable agent — including one
*served by the engine itself* — propose, verify, benchmark, promote and roll back improvements.

### Goals

1. **Isolation with reuse** — adding or changing one model never changes another model's output, while code is
   shared in small units. Enforced by per-model lockfiles that change only through that model's judged transition
   (§4.6) and per-model lock histories (§4.4).
2. **Extensibility** — features land as plugins. A new instance of an existing plugin kind (model, kernel, weight
   format, drafter, sampler, logits processor, frontend …) needs no core change; a new kind of capability (as
   speculation in M0.4, grammar in M0.5, offload in v1) first adds a small, reviewed, additive core seam — an ABI
   minor version, so existing plugins keep working — then lands as plugins (owner, 2026-10-15).
3. **Best-known defaults** — every supported (model, GPU class) ships tuned by us; the engine performs at its best
   with no agent involved.
4. **Optional self-improvement** — when a capable agent and the user choose to, the agent can tune and replace
   plugins under a judge it cannot edit, with automatic rollback (§10). Nothing else depends on this layer.
5. **Small and legible** — every plugin is small enough for a coding agent to hold in context. Adding a model is
   a new package that touches no shared code (isolation); a cost comparison against a mini-sglang fork was piloted and
   retired as a gate (`docs/dev/release.md` §4.0).
6. **Competitive single-GPU performance** — within 10% of mini-sglang on decode and on mixed agent traffic, on the
   same GPU, for M0.

### Non-goals (v0)

Multi-node serving, non-NVIDIA platforms, training, a model zoo. These must remain *possible* without core
rewrites (§8) but are not built in v0.

The optional self-improvement layer (§10) is not part of v0; v0 builds the test/benchmark harness it will reuse.
Its first version evaluates candidates on a spare GPU only (accepted 2026-10-06: on single-GPU hosts it is limited
to host-side policies and live tunables).

### Decisions taken (2026-10-06)

| # | Decision |
|---|---|
| D1 | Single consumer GPU first. Datacenter features (TP/EP/PP, PD, DP-attention) must be addable as plugins; their core seams are planned additive ABI minors (§8), not built in v0. |
| D2 | Model ladder: Qwen3 dense → Qwen3-MoE → Qwen3.5 GDN hybrid ([plan §2](plan.md)). |
| D3 | Borrow existing kernels first (FlashInfer, flash-linear-attention, Triton MoE, …) **only if they fit the plugin contract** (§5.6); otherwise write our own. |
| D4 | Python control plane; native/Triton kernels; CUDA graphs on the hot path. The plugin API stays Python; hot core structures and the frontend may later be replaced by Rust modules behind unchanged interfaces, only when profiling triggers it (§12). |
| D5 | Self-improvement is an **optional capability** for capable agents and explicit user intent (e.g. a strong agent served by Holon). The engine itself ships best-known, human-tuned defaults and never depends on it. When used, auto-promotion is limited to policy/kernel/tunable scope under the judge; core, judge, ABI and `approx` numerics need a human (§10.5). |
| D6 | References (mini-sglang, nano-vllm, vLLM Model Runner V2, SGLang, FreeToken, Strata) are studied, not copied: control-plane code is our own plugin-native implementation. Only kernels may be borrowed, under §5.6. |
| D7 | Hardware: development on RTX A5000s (sm_86). Consumer performance evidence on consumer desktop machines — RTX 5080 16 GB and RTX 5090 32 GB (sm_120), RTX 4090 (sm_89). Optional Blackwell workstation (RTX PRO 6000 96 GB, sm_120) for sm_120 kernel work and large-memory tasks. Datacenter path (H100, GB200) later. Shared test machines are used through one persistent container per machine: builds, tests and benchmarks run inside it repeatedly rather than as many short batch jobs. |
| D8 | Expert caching/offload arrives in v1. Built in M0: the device SeqTable, MemOps (publish / adopt), BLOCKED requests and `drain`; spiked only: the stream-memop CPU handshake (S6). Its core needs return as additive ABI minors, each a reviewed core change (invariant 9; owner, 2026-10-15). **As built** (`docs/dev/v1-offload.md`): the offload program is four milestones — X expert offload, K KV and checkpoint tiers, FN Qwen3.8-Flash-Next, GLM GLM-5.3-Flash —; X added the seams S0–S5 (ABI 1.2) and the scheduler's row kinds (1.3) and no slot; K added the slots `tier` and `eviction_policy` with its seams KS1–KS5 (ABI 1.4, `docs/dev/v1-kv-tiers.md` §4: residency in the prefix index, promotion and load gating, stores and staging payloads, the tier's attach and identity, the victim policy) and no hit cost, load future or per-layer event (K D9, D7, D12); FN added C1–C3 (ABI 1.5, `docs/dev/v1-flash-next.md` §4: the residual's shape, block-declared state, `unit_class`) and the step-peak loan's `ActivationLender` (§21.6); Pool resize (VMM) is X's second wave. |
| D9 | Quantization priority follows the deployment target. Consumer/edge GPUs: llama.cpp GGUF sub-4-bit formats (k-quants, i-quants, e.g. `unsloth/Qwen3.8-27B-GGUF`) — v0. HF-ecosystem GPTQ/AWQ INT4 and FP8 — v1. NVFP4/MXFP4, which mainly serve large-memory datacenter GPUs — v2. |

---

## 1. Invariants (lint/CI-enforced)

1. The core contains no model name, layer-type name, quant-format name, or feature-specific field.
   (CI: denylist grep over `holon/core` — `mamba|gdn|mla|dsa|nvfp4|eagle|qwen|deepseek|lora|…`.)
2. Plugins import only `holon.api`, their own package, and third-party libraries declared in their manifest
   `[dependencies]` (e.g. `triton`, `flashinfer`). Other units (incl. std) are referenced with `Ref` and injected,
   never imported (§4.6). Model packages never
   import other model packages. (CI: import-linter contracts + manifest dependency check.)
3. Plugins never import `holon.core._*` or `holon_judge`. (CI: import-linter.)
4. No module-level mutable state in `holon.*`; all state hangs off an explicit `Engine`/`ctx`. (lint)
5. No environment-variable configuration. One typed deployment file feeds the resolver. (lint: no `os.environ` in core/std)
6. No `torch.cuda.*` outside `holon.core.platform` and kernel plugins. (lint)
7. Plugin load failure, unresolved requirement, or duplicate provider for a `single` slot is a startup error —
   never a logged warning.
8. Core LOC ≤ 6000 (CI). Growing past it requires a design note.
9. After v0, every milestone PR has an empty diff under `core/` unless it is an explicitly reviewed core ABI change.
10. No `model_type`/architecture branches in std or any shared unit; model-specific code lives in the model's own
    package (`fast/`, §5.7). (lint)
11. One version of each unit per Plan, one Plan per process. Lockfiles and snapshots are written only by
    `holon propagate` (incl. `--new-model`), `holon tune` and the supervisor (§4.4, §4.6); CI's `isolation-check` re-runs propagate on a trusted GPU
    runner and rejects any lock or snapshot it cannot reproduce byte for byte.

---

## 2. Architecture overview

### 2.1 Processes

```
 ┌──────────────┐  token ids / deltas   ┌──────────────────────────────┐
 │  Frontend    │◄────────── IPC ──────►│  Engine (one per GPU group)  │
 │  (HTTP APIs, │                       │  StepLoop + plugins + Ledger │
 │  tokenizer,  │                       └──────────────┬───────────────┘
 │  templates)  │                                      │ Events (telemetry)
 └──────▲───────┘                                      ▼
        │ OpenAI/Anthropic             ┌──────────────────────────────┐
        │                              │  Supervisor (trusted)        │
   clients / agents ─── improve API ──►│  Lock history · Evidence     │
   (incl. an agent served by           │  lifecycle · rollback · MCP  │
    this very engine)                  └──────────────┬───────────────┘
                                                      │ spawns
                                       ┌──────────────▼───────────────┐
                                       │ Sandbox engine ◄── Judge     │
                                       │  (candidate plans, L0–L4)    │
                                       └──────────────────────────────┘
```

- **Frontend** — HTTP APIs, tokenization/detokenization, chat templates, stop strings. Talks to the engine in
  token ids. Plugins: API dialects; the tokenizer/template/parser bundle comes from the model plugin.
- **Engine** — runs one resolved `Plan`. Single process per GPU group in v0 (rank 0 only, through the SPMD path).
- **Supervisor** — small trusted process: engine lifecycle (start, drain, restart on a lock), health checks,
  crash attribution (§7.7) and rollback. With the optional self-improvement layer (§10) it also owns promotions,
  evidence and the improve API. Never imports agent code.
- **Sandbox engine** (optional layer) — a separate engine process with a candidate Plan in a restricted sandbox
  (§10.6). It may run agent-written code.
- **Judge** — the test/benchmark harness (goldens, snapshots, op oracles, perf). It drives engines **only as a
  client** (HTTP/IPC), never in-process with candidate code. Used in v0 for our own development and CI. Verdict-relevant measurements are taken on the judge side (§10.3).

### 2.2 Packages (one uv workspace)

| Package | Trust | Content |
|---|---|---|
| `holon` (`core/`) | core | `holon.api` (protocols, dataclasses — the plugin ABI) + `holon.core` (runtime). ≤ 6k LOC. |
| `holonlm-std-*` (`std/`) | reviewed | Shared units: `std.ops` (linear, norm, rope, act), `std.blocks` (residual wiring), `std.mixers.gqa`, `std.ffn`, `std.state.paged_kv`, `std.tiered` (TieredStore library), `std.sampling`. One live version each; recipes reference them via `Ref("name@major")`; locks pin `src` + `sem`; changes reach models only through propagation (§4.6). |
| `plugins/*` | reviewed or agent | First-party plugins: models, kernels, dialects, policies, frontends. Each is its own dist package with entry points. |
| `holonlm-judge` (`judge/`) | trusted, read-only to agents | Oracles harness, tolerance budgets, goldens, traces, perf timer. |
| `holonlm-tools` (`tools/`) | trusted | Lock-history commands: `holon impact`, `propagate`, `tune` (§4.4, §4.6); drives engines and the judge. |
| `holon-supervisor` (`supervisor/`) | trusted | Lifecycle, crash attribution, rollback; with the optional layer (§10): promotions, evidence, improve API (MCP + HTTP). |
| `workspace/` | agent (optional layer) | Git worktree where agent variants are written (gitignored). A promoted variant is committed by the supervisor to its own branch together with the new lock (§4.4). |

---

## 3. Core vocabulary

Sixteen nouns. Each is a type in `holon.api` (the plugin ABI) with its runtime in `holon.core`, except Event
(planned) and Platform (the core's device layer).

| # | Noun | One-line definition | § |
|---|---|---|---|
| 1 | Manifest | Declarative plugin description, readable without import | 4.1 |
| 2 | Plan | Resolved, serializable deployment: plugins, bindings, engine settings, fingerprint | 4.3 |
| 3 | Registry | Git-backed lock history per (model, fingerprint class) + evidence; holds tuned defaults | 4.4 |
| 4 | ModelSpec | A model's declaration (emitted by a pure recipe): layers, taps, draft heads, encoders | 5.1 |
| 5 | Op | Typed signature + reference implementation | 5.3 |
| 6 | Kernel | One implementation of an Op with constraints and properties | 5.4 |
| 7 | Layout / QTensor | Number semantics + byte arrangement; typed weight object | 5.5 |
| 8 | StateSpec / StateKind | Per-layer state allocation shape + open-registry meaning | 6.2 |
| 9 | Ledger / Pool | Byte budget over named pools with stable addresses | 6.1 |
| 10 | PrefixIndex | Content-addressed reuse of state across requests | 6.3 |
| 11 | Seq / SeqTable | One request's lifecycle (host) + device-authoritative per-slot state | 7.1 |
| 12 | Batch | One step: host plan (SoA) + static device mirror | 7.2 |
| 13 | Rewindable | Device-side commit/rollback contract for per-sequence state | 7.5 |
| 14 | StepLoop | Fixed timing regions, overlap depth, graphs, control plane | 7.3 |
| 15 | Event | Core-measured telemetry record (planned; not in ABI 1.0) | 7.9 |
| 16 | Platform | Thin device abstraction (streams, events, pinned mem, graphs): the core's `holon.core.platform`, not a plugin slot | 8 |

Hot-structure interfaces — PrefixIndex, slot/page allocator, batch builder — operate on numpy struct-of-arrays
behind narrow interfaces, so a native (Rust via PyO3) implementation can replace them without changing callers
or plugins if profiling demands it (§12). These interfaces call plugin code (e.g. `StateKind.hit_length`) per
request, never per token, so a native implementation pays the Python callback cost only per request.

---

## 4. Plugin system

### 4.1 Manifest

`plugin.toml` at the package root; registered via entry point group `holon.plugins` (name = the plugin's name, value =
the plugin's package, whose directory holds `plugin.toml`).

```toml
[plugin]
name      = "spec.adaptive_k"
version   = "0.3.1"
derived_from = "std.spec.fixed_k@a1b2c3d" # optional; copied code / explicit old-version copies (lineage only)
entry     = "adaptive:Plugin"             # "module:attr" in the plugin's package; imported only if selected
slot      = "draft_policy"
license   = "Apache-2.0"                  # SPDX; borrowed code is declared in [provenance]
core_abi  = ">=1.0,<2.0"                  # required; checked before anything else in the manifest

[resources]
provides = ["draft_policy.adaptive_k@1"]  # typed `ns.name@major`; a matching major is compatible
# requires = [...]         # kernels: the op contracts they implement, e.g. ["op.qlinear@2"]

[properties]
numerics = "policy"        # policy | exact | bounded | approx   (§10.3); also after / before (ordered_multi slots)

[dependencies]             # third-party imports allowed for this plugin (invariant 2)
python = []

# [reference]              # numeric units only (omitted for policy plugins like this one):
# module = "reference.py"  # the oracle module; sem = hash(reference.py)

[support]
platforms = ["cuda"]       # device names only; SM limits live in KernelSpec.requires

# [build]                  # plugins with native code (kernels): `python -m <package>.<module> --sm N` builds it
# module = "prebuild"      # ahead of time for SM N (`holon prebuild`; the CLI is part of the ABI)

# [provenance]             # borrowed code (AGENTS.md "Third-party code"): source, commit, license, files

[options]                  # the EngineConfig.plugin_options keys it reads: help, default (display text), choices
"spec.k_max" = { help = "the largest k it picks", default = "3", choices = ["2", "3", "4"] }
# A manifest using an option key added in a later ABI raises its `core_abi` floor to that ABI.
```

Resource names are **typed** `ns.name@major`: the resolver matches them as strings without importing plugins (a
matching major is compatible), and a plugin may register only the names its manifest provides. The contracts the
first-party distributions provide are listed per distribution (`std/contracts.txt`, `plugins/contracts.txt`, §4.5).

### 4.2 Slots and cardinality

| Cardinality | Meaning | Slots |
|---|---|---|
| `single` | exactly one per Plan | model, sampler, verifier, draft_policy; tier, eviction_policy (opt-in, selected via `EngineConfig.slots`) |
| `per_site` | bound per site (layer, op instance, state spec) | unit (mixers, ffn/MoE, norms, blocks, ops — anything a recipe names by `Ref`), kernel, state_kind, weight_source |
| `ordered_multi` | ordered list, `after`/`before` in the manifest | logits_processor (v0: at most one, selected via `EngineConfig.slots`) |
| `multi` | any number, keyed by name | frontend, drafter (v0: one per deployment) |

These are ABI 1.0's slots (`holon.api.SLOTS`): each has plugins and the core loads them. Slots planned for later
features join when their first plugin does, each a minor ABI addition: `launcher` (§8), `checkpoint_policy` and
`codec` (§9), `plan_transform` (§8), `encoder` (VLM), `exporter` (§7.9), `schedule_policy` (scheduling and its mixing
budget are the core's in v0, §7.1). Where later sections name them, they describe those plans. Milestone K added
`tier` and `eviction_policy` (ABI 1.4, §6.3, §6.4): `tier` (the prefix index's levels below the device) takes over the
planned `connector` for prefix-index offload; a v2 PD transfer may implement its protocol or bring a slot of its own.
**Not re-added (v1 offload):** `placement_policy` and `mover` — the core never calls them, so placement policies,
expert tiers and route transforms are protocols of `std.tiered` (or contracts their plugins own) bound by open plugin
options holding a `Ref` (`moe.placement`, `moe.tiers`, `moe.route_transform`), and movers are S2's MemOps (§6.5).

A `Ref("a.b.c@1")` is served by the installed plugin whose name is the longest prefix of the unit name (e.g.
`std.ops` serves `std.ops.rmsnorm`), and whose version major equals the Ref's major. Everything the resolver needs
(resources, numerics, ordering, the build module, options) lives in the manifest; runtime classes never repeat it.

Per-slot ABI versions return when a slot needs one (§4.5).

### 4.3 Resolution → Plan

1. Discover manifests (entry points + `plugins/` + `workspace/` if the supervisor enables it).
2. Layer the deployment: `EngineConfig`'s defaults < the model's lock for this class (§4.4) < the flags given
   (`holon serve`, release design D2). A typed deployment file is future (release design §14.2).
3. The model plugin's `ModelSpec` enumerates **sites** (each mixer, op, state spec, draft head).
4. For each site: filter candidates by resources, platform/fingerprint constraints, `supports(shape)`, layout
   reachability (§5.5); then pick by deployment pin → the model's lock for this fingerprint class → default priority.
5. Graph buckets are the core's (§7.4); plugin-declared shape axes and graph policies are planned (§4.5).
6. Emit the **Plan**: model_id, fingerprint class, recipe hash, commit, uv.lock hash, per-unit `src`/`sem` (one
   version each) and per-site bindings with pinned configs; `plan_id = canonical_hash(plan)`. The
   **Lock** file stores the Plan plus its verification results (`snapshot`, `uncovered` sites), which may be
   re-recorded without changing `plan_id` (§4.6). Whether a lock was borrowed from the nearest class (`unverified`)
   is decided when the engine starts, not stored.
7. Import only the selected entries; each plugin registers its kernels/kinds into explicit registries
   passed to `Plugin.register(regs)` (no module-level registries, invariant 4); construct; bind callables. The hot
   path never does a registry lookup.

Engine-side plugins declare every plugin option they read (`[options]`, §4.1); a plan records the deployment's options,
except a key declared only by frontend plugins, which the engine never loads (release design §14.2).

The Plan is the unit of deployment, A/B, promotion and rollback. It is serializable so every rank of a future
SPMD deployment can load the identical Plan (§8).

**Model isolation via lockfiles.** Each served model has a lock history per fingerprint class
(`plans/<model_id>/<class>/<n>.lock`, §4.4). The engine starts from the newest lock — never from a fresh
resolve. A fresh
resolve that differs from the lockfile (e.g. because a new, higher-priority kernel was installed for another model)
is reported as a diff and only adopted through `holon propagate` (§4.6). Adding a plugin
for model B can therefore never change model A's binding silently.

### 4.4 Registry = lock history (git-backed)

There is no separate database. The **Registry** is the git history of lockfiles plus evidence records:

- **One linear history per (model, fingerprint class):** `plans/<model_id>/<class>/<n>.lock`. The newest lock is
  what the engine runs. A lock pins the code of its commit (`(commit, lock)`, §4.6): in the source tree, rolling back
  to an earlier lock means serving its commit. In an install, every older lock pins other code, so `holon serve`
  serves the newest lock that pins the installed code (else an outdated one, unverified, below), and its supervisor
  falls back to serving without a lock (defaults, or the model plugin's `lockless` answer), not to an earlier lock,
  when a start fails (release design D2). With the optional layer (§10), a host's history is
  main's locks plus host-local promotion commits on top; when the host pulls a new main, the supervisor re-runs
  propagation from its own newest lock (so promotions are carried forward or dropped by the same checked
  transition), or a promotion is upstreamed to main by PR.
- **Tuned defaults live in the lock.** Kernel choices and engine settings are tuned by us per fingerprint class
  (benchmarking tools such as `holon tune`, in the spirit of FreeToken's `ft bench bw`), so every class ships
  at the best configuration we know — no agent is involved. Class and shape tables inside a kernel plugin (M0.7:
  `kernels.triton_attn`'s launch configs per class, `kernels.ggml_cuda`'s crossover per class and shape and its fused
  gate/up types) are tuned defaults pinned by the plugin's `src` (and chosen by the lock's class), not lock fields:
  retuning one moves every lock that uses the plugin (one propagation).
- **Fingerprint class** = GPU SKU (a slug of the product name, e.g. `rtx-5090`, which fixes SM and VRAM) +
  toolchain majors (CUDA, torch; the torch pin implies Triton), e.g. `rtx-5090/cu130-torch2.11`. GPU UUID, driver
  build and measured bandwidths are recorded in evidence only. **Lock classes during development:** `rtx-5080`
  (sm_120) and `rtx-4090` (sm_89), re-propagated on every shared change. **Release classes:** `rtx-5090`,
  `rtx-3090`, tuned once per release. `rtx-a5000` (the local development host, uncommon among users) has no locks.
  **Kernel correctness** (L0, memcheck) runs on every kernel change on sm_86 (the A5000), sm_89 and sm_120a; a card of a covered SM with no lock
  borrows the nearest one (below). Evidence is produced on these cards (plan §1).
- **Missing or outdated lock for a class** (an outdated lock pins unit `src`s that the deployed commit does not
  contain) → the nearest class's current lock (same SM preferred, then a class whose VRAM fits, the nearest VRAM) is
  used, flagged `unverified`, with an alert. With no current lock of any class, an outdated one is **served
  unverified** (this class's first): the log names the units that differ and the engine settings this core no longer
  has, which are dropped, and a failed start of it rolls back after one try (a current lock of another card outranks
  this card's outdated one: its plan was judged on the code that runs, and what differs with the card is refitted at
  start). A lock pinning a unit that is not installed is never served. A checkpoint larger than the card's VRAM with
  no lock serves as its model plugin answers (`lockless`, e.g. its experts offloaded; also kept below such a model's
  lock as its fallback; `docs/dev/v1-draft-start.md` D5, D6). The engine **never refuses to serve** for lack of a
  lock; `holon tune` on the host produces a verified lock for its class.
- Evidence records (command, fingerprint, plan_id, raw numbers) point at lock hashes and are written after the
  lock commit.

**Implemented (M0).** The core reads locks (`holon.core.plans`: `read`/`loads`, `history`/`newest`,
`nearest_class(plans, model_id, fingerprint, current_srcs)` → `(lock, unverified)` — own class, then same GPU, same
SM, a class whose VRAM (`Lock.vram_gib`) fits and the nearest VRAM, same toolchain; with `current_srcs`, a lock
pinning the installed code before one pinning other code (`outdated`, served unverified), and a lock pinning a unit
that is not installed skipped — and `lock_overrides(lock)` → EngineConfig overrides: the engine settings this core
has and a kernel preference per op, as per-site pins are not expressible yet). `plan_of(engine)` (`holon.core.plans`, shared
by `holon serve` and the tools, which write locks with `holon_tools.locks`) reads the Plan off a built engine —
`model_id` from the weight source (`<hub id or directory name>@<16 hex of config + weight file hashes>`), the class from
`platform.fingerprint`, `recipe = canonical_hash(spec)`, `commit`, `uv_lock`, a `[units]` pin for the core (unit
`holon`) and every plugin whose code runs (the units built, the kernels bound, model, weight source, sampler, state
kinds …; not kernel providers loaded only as candidates), one `[sites]` binding per kernel site (`<site>/<op>` →
provider, facts, props, launch config) and `[engine]`, the EngineConfig settings that shape outputs (memory budgets
are per host and not recorded). `src` is sha256 over a unit directory's sorted relative paths and the contents of its
runtime files (no hidden files, caches, build products, tests, docs or examples; Python by its syntax tree without
docstrings, so comments never outdate a lock; scheme `src2`, written as its prefix), so a checkout and an installed
copy agree; `sem` is sha256 of the manifest's reference module. Lock files are canonical TOML (`[deploy]`, `[engine]`,
`[snapshot]`, then `[units]`/`[sites]` one
sorted line per entry, so a changed binding is one changed line) carrying a `digest` of the whole content and the
`plan_id`, both re-checked on read, so a hand edit fails to load; `sm` is recorded for the same-SM preference. A
lock whose plan has uncovered sites and no run-identical trace records no snapshot. Snapshots are stored by content
next to the history (`<class>/snapshots/<hash>.json`). The snapshot trace is the judge's
(`holon_judge.snapshot.trace`: long context, a prefix hit, the decode batch shrinking through every graph bucket up
to 64, seeded n > 1, logprobs, prompt logprobs; each run records the step widths and prefix tokens saved). The
commands are `python -m holon_tools impact | propagate | tune` (`tools/README.md`). A changed plan whose trace is
byte-identical advances without a human and without L2 (owner, 2026-10-21: changed-line coverage is not recorded and
the identical trace is accepted alone); a moved trace goes through L2 against the recorded goldens and one
approval. Since the release (design D2 in `docs/dev/release.md`), `holon serve` starts from
the lock it finds by the weight file's build hash, with flags over it, its kernel pins as soft preferences, and
reports the served plan's difference from the lock. Not yet: changed-line coverage, L2-regression-vs-current-lock for
approvals, and the `isolation-check` CI job.

### 4.5 Versioning

- **The plugin ABI was frozen at 1.0 at the release** (release design §7), is 1.1 since v0.1.1 (an additive
  `TokenDelta` field), 1.2 with v1 offload's core seams S0–S5 (`docs/dev/v1-offload.md` §4: shared objects and their
  lifecycle, step hooks, host pools and async MemOps, fill pools, weight extents, CPU facts), 1.3 with the
  scheduler's row kinds (`BatchPlan.row_kind`, `RowKind`, graph padding included) and 1.4 with milestone K's seams
  KS1–KS5 (`docs/dev/v1-kv-tiers.md` §4: the slots `tier` and `eviction_policy`; `BlockRecord`, `Fence`, `Stream`,
  `Load`, `TierCtx`, `StateTier`, `EntryView`, `EvictionPolicy`; `Payload.tentative`, `SeqView.branch_at`,
  `Seq.branch_at`, `SeqView.matched`, `Seq.matched`, `Pool.segments`, `Option.planned` and the optional
  `KeepsTentatives`), and 1.5 with milestone FN's seams (`docs/dev/v1-flash-next.md` §4, §21.6: `ModelSpec.residual` and
  `Residual` for a trunk whose residual stream is not `[T, hidden]`; state declared by `ModelSpec.block` over all
  layers; `BuildCtx.unit_class`; the optional `ActivationLender`, a shared object lending a step's activations).
  `holon.api.ABI` is the version;
  every manifest declares the range it works with (`core_abi = ">=1.0,<2.0"`), checked before anything else when the
  manifest is read. `core/abi.txt` lists the frozen surface (`holon.api`'s names and signatures, dataclass fields in
  order, Protocol members marked required or optional, `SLOTS`, `EngineConfig`, the `BuildCtx.options` keys, the
  manifest schema, the string vocabularies, the IPC frames); `scripts/ci/check_abi.py` renders it from the code and
  holds every change to the rule against the base branch: an addition (a name, an optional Protocol or member, a field
  with a default, a manifest key, a slot; keyword-only parameters with defaults added to a member plugins only call,
  of a Protocol the core implements or of a dataclass, and so a field default showing the fields its class gained) is
  a minor bump; a removal or change, a required member added to a Protocol plugins implement, or a field without a
  default is a major bump — a reviewed core ABI change (invariant 9) with a codemod for the first-party plugins. Each
  distribution's provided contracts (`op.*`, `unit.*`, …) are its own ABI, listed in `std/contracts.txt` and
  `plugins/contracts.txt`: a new one is free, a removed or changed one needs a new major. Per-slot versions
  (`slot_abi`) return, additively, when a slot first needs one. A member's meaning can change while its signature
  stays, which the check does not see; such a change keeps the version only if older plugins still serve the same
  output:
  `DeclaresKs.ks()` names 0 where the policy may answer it since `docs/dev/v1-graph-mem.md` D5 (0 was implied), and a
  policy written before that runs its zero-draft steps eagerly, counted in `graph_misses` — slower, not different.
- **Cut before the freeze** (release step 6, `docs/dev/release.md` §15): the names nothing used — the slots of §4.2's
  planned list, `SchedulePolicy`, `PlanTransform`, the `Platform` Protocol, `Event`, the `Ledger` Protocol, `Scale`, `ShapeKey`,
  manifest `[tunables]` (and `Tunable`, `Binding.tunables`), `variant_of`, `implements`, `graph_policy` and
  `shape_axes`, and unused fields and members (listed there). `Rewindable.rewind`'s `path` (tree verification)
  returns as a new optional hook, not as a parameter: adding a parameter changes a plugin-implemented signature,
  which is major. Where §5–§10 sketch them, they describe plans, each
  a minor addition when its first user lands; `core/abi.txt` is authoritative.
- Units follow the one-version rule with additive-only interface minors, never-changing defaults and
  "breaker pays" majors; changes reach each model only through propagation (§4.6) — models do not individually
  adopt std versions.
- A plugin built for 1.x runs on every later 1.y core: minors only add. Every change reaches the committed locks
  through propagation (the core's `src` is in every lock).

### 4.6 Reuse and propagation

**Principle.** Code is shared only in small leaf **units**; models are **data** (recipes, §5.1) that reference
units; and **a model's lockfile changes only through a checked transition of that model**. Hash pins give
reproducibility and exact rollback; isolation comes from the transition rule. (Rationale and evidence:
internal design reviews; simplified after an adversarial review.)

**Units.** A unit is one small package: a component (mixer, op, router, norm, block, policy …), its kernels, and a
separate `reference.py` holding its oracle.

| Field | Meaning |
|---|---|
| `src` | hash of the unit's runtime files, Python by its syntax tree without docstrings (scheme `src2`, §4.4) |
| `sem` | hash of `reference.py` (by its syntax tree) + parameter schema — the unit's *semantic identity* |
| `iface@major` | interface version; minors are additive only |

- Unit code imports only `holon.api`, its own package and declared third-party libraries; other units are
  **injected** through constructor ports (recipes reference them with `Ref`), never imported or inherited (no
  `extends`, mixins or monkeypatching).
- **Defaults never change.** New behaviour is a new knob whose default reproduces the old behaviour, or a new unit.
  Bug fixes are the one sanctioned exception, and they go through approval below.
- Interface majors: "breaker pays" — the change ships a codemod and updates all first-party dependants.
- The oracle for `sem` h is the `reference.py` blob at a reviewed commit (git); the judge never takes an oracle
  from the candidate under test.

**One version per Plan.** A Plan contains exactly one version of each unit; one Plan runs per process.

**Lockfile = deployment record.** In addition to §4.3, every lock carries:

```toml
plan_id = "sha256:…"   recipe = "sha256:…"      # canonical hash of the emitted ModelSpec term
[deploy]   commit = "9e1c…"   uv_lock = "sha256:…"
[units]    "std.mixers.gqa" = { version = "1.3.0", src = "<git tree>", sem = "sha256:77b2…" }
[snapshot] trace = "sha256:…"   uncovered = ["kernel:moe:…"]   # §7.10
```

`(commit, lock)` fully defines a deployment; promoted variant code is part of the commit.

**Propagation.** `holon impact <unit>` lists the locks whose closures contain it; a PR that changes shared code lists
them. `holon propagate` runs at a release or a milestone's close, one round over everything merged since (owner,
2026-10-21; `docs/dev/release.md` §22); CI's `isolation-check` (not built) would re-run it on a trusted GPU runner and
reject any lock or snapshot it cannot reproduce byte for byte. Each affected (model, fingerprint class) gets one of
three outcomes:

| Outcome | Condition | Effect | Human |
|---|---|---|---|
| **Auto-advance** | model's closure unaffected, or only code pins changed (`commit`, `uv_lock`, units) **and** the snapshot trace is byte-identical **and** no `uncovered` site touched (changed-line coverage, once planned here, is not recorded: the owner accepted the identical trace alone, 2026-10-21) | lock appended at the propagation round | 0 |
| **Approve** | otherwise, L2 vs the HF reference passes (skipped when the trace is byte-identical and only settings, bindings, sources or the recipe changed); "no L2 metric regresses beyond δ vs the current snapshot" is not checked yet | lock appended, snapshot re-recorded | 1 approval per lock |
| **Fail** | L2 fails | the PR fixes it, or the model keeps the previous unit version through an explicit copy in its own package (visible in the diff, `derived_from` set) | — |

Toolchain bumps (torch, Triton, FlashInfer, CUDA majors) produce a new fingerprint class and run the same sweep.
New models get their first lock from `holon propagate --new-model` (L2 vs reference + snapshot, approved).
The development lock classes (`rtx-5080`, `rtx-4090`, §4.4) are refreshed by `isolation-check` runners on
consumer desktop machines — a scheduled (renewable) allocation per class that starts the pinned container image
and runs the queued checks inside it (D7 working method); the image digest is recorded in evidence as part of the toolchain —
on shared-change PRs where capacity allows, and nightly at least; a release commit requires
every development and release class refreshed. Until refreshed, an outdated lock is served unverified (§4.4).

**Deferred machinery, each added only when its trigger fires:**

| Trigger | Add |
|---|---|
| Full propagation sweep > 30 min wall time, or > 1 approval/day | async merge queue + nightly batch (scheduling change only) |
| > 2 models stuck on explicit old-version copies of one unit, or any older than 30 days | holdback tracking with expiry, exception-rate metric per unit |
| Multi-model-per-process serving (v2) | content-addressed unit store with side-by-side loading |
| First model needing sandwich norm / embedding scale / similar glue | fired (Muse Glimmer, docs/dev/v1-muse-glimmer.md D5): built as a block of its own, `std.blocks.sandwich@1` (a new contract, no hook set); the model's embedding norm and logit softcap are its plugin units |

**Agent variants** (optional layer, §10) are leaves: bound in one model's lock only, never a dependency, expire after
7 days unless promoted. A submission is a Plan delta of `bind`/`set` on existing site keys; `bind` may add an entry
to a `multi`/`ordered_multi` slot already present (auto-promotable only for drafter, exporter, connector,
checkpoint_policy; output-affecting slots are proposals). In v0 agents never edit std units.

---

## 5. Models, ops, kernels, quantization

### 5.1 Model plugin contract

```python
class ModelPlugin(Protocol):
    archs: ClassVar[tuple[str, ...]]                 # HF architectures handled
    def parse_config(self, hf_cfg: dict) -> Any      # opaque to core
    def spec(self, cfg, par: ParallelInfo) -> ModelSpec   # = recipe(cfg) + sharding from ParamSpec/ParallelInfo
    def build(self, cfg, ctx: BuildCtx) -> Module    # uses ctx.mixer(...), ctx.op(...)
    def weights(self, src: WeightSource) -> Iterator[ParamLoad]   # name mapping lives here
    def bundle(self, source) -> FrontendBundle       # tokenizer, chat template, parsers of this checkpoint

@dataclass
class ModelSpec:
    hidden: int; vocab: int
    layers: list[LayerDecl]          # LayerDecl(idx, mixer=Ref("gqa","1"), ffn=Ref("moe","1"), hparams)
    taps: list[str]                  # "embed", "layer.{i}.out", "pre_norm_last", "attn.{i}.q_prerope", ...
    shared: list[str]                # "embed", "lm_head" (for draft heads)
    draft_heads: list[DraftHeadDecl] # MTP layers, their own LayerDecls, taps consumed
    encoders: list[EncoderDecl]      # VLM towers (v1)
    position_fn: str | None          # e.g. "mrope"; default arange (v1, with VLMs; not in ABI 1.0)
    params: list[ParamSpec]          # shapes + sharding semantics (col/row/expert/replicated, fused groups);
                                     # a fused group (qkv, gate/up) is legal only if all members share one
                                     # source Layout — mixed-type GGUF files ("UD" builds) fall back to separate
                                     # GEMMs per site, and bindings may differ per layer
    block: Ref                       # residual wiring unit, e.g. Ref("std.blocks.prenorm@1"); it may declare
                                     # state over all layers, as a mixer does (ABI 1.5)
    residual: Residual | None        # the trunk's stream when not [T, hidden] in the model dtype (ABI 1.5)
    norm: Ref; lm_head: Ref          # final norm, output head
    weights: WeightMap               # checkpoint layout, e.g. hf_weights("qwen3_5", root="model.language_model")
```

- **Recipes.** A model is primarily a pure function `recipe(cfg) -> ModelSpec` in `recipe.py` that imports only
  `holon.api` (no torch). It composes units with `Ref("std.mixers.gqa@1", heads=…, …)`; `ModelSpec` gains
  `block` (e.g. `std.blocks.prenorm@1`) and `weights` (e.g. `hf_weights("qwen3_5", root="model.language_model")`),
  and `build`/`weights` default to them. The recipe's identity is the canonical hash of the **emitted term**, so
  refactoring `recipe.py` without changing the term changes nothing. Checkpoint layout lives only in `weights`.
- **Weight sources and model identity.** The signature is `recipe(cfg, source) -> ModelSpec`, where `source` is
  the detected weight source (`hf_safetensors`, `gguf`); the recipe selects the matching weight map
  (`hf_weights(...)` / `gguf_weights(...)`), so the bf16 term is unchanged when a GGUF map is added. `model_id`
  includes the checkpoint build (repo + file hash): every GGUF quant has its own lock history. A weight map carries
  **value transforms** as well as names — e.g. Qwen3.5/3.8 GGUF stores zero-centred norms as `w+1` (except
  `ssm_norm`), `ssm_a` as `-exp(A_log)`, conv1d squeezed to 2D, and GDN value heads in *tiled* rather than grouped
  order. The GDN mixer therefore has a `v_head_order = grouped | tiled` knob (q/k use `repeat` instead of
  `repeat_interleave` when tiled, and `out_proj`'s input activations are permuted rather than its packed weights),
  and norm offset / `A_log` handling follow the source. A second weight source can feed `draft_heads` (e.g. a
  separate MTP GGUF file).
- **Stacked parameters (M0.2 D7).** `WeightRule(pattern, target, stack="e")`: checkpoint tensors that differ only in
  the digits captured by `{e}` (HF's per-expert tensors) fill slice `e` of one `[E, …]` parameter, in place on the
  first slice. Out-of-range or twice-filled slices, a quantized tensor under a stack, a shape mismatch, a parameter
  filled both whole and by slices and missing slices are load errors. GGUF stores expert stacks whole and needs no
  rule; the unit sees the same `[E, …]` stack from either source.
- **GGUF is self-contained (M0.1 D3), as in llama.cpp.** The file alone gives the configuration (`<arch>.*`
  keys mapped to the HF keys recipes read), the tokenizer (BPE over `tokenizer.ggml.tokens/merges`; the
  pre-tokenizer chosen by `tokenizer.ggml.pre` from llama.cpp's table, e.g. `qwen2` with NFC; CONTROL tokens
  special, USER_DEFINED atomic), the chat template and the stop set (eos/eot plus llama.cpp's end-of-turn texts).
  No HF base model is needed; tests check tokenization, templates (agent transcripts with tools and reasoning) and
  the stop set against the HF checkpoint the file was made from. Fields a future architecture's GGUF lacks (e.g.
  `mrope_section`) come from a per-architecture table in its weight map, not from an HF download.
  `mmproj-*.gguf` is ignored when `text_only`; v1 VLM support loads it as the encoder's weight source.
- **Attention masks (M0.4 D4).** `std.mixers.gqa` takes `causal=False` (a row's new tokens see each other both ways:
  a block drafted at once) and `window=W` (sliding-window attention: a query at p sees no key at or before p − W,
  llama.cpp's convention); both reach every attention kernel it selects as facts, so a provider that cannot mask so
  is never chosen. `GQA.write_kv(x, ctx)` writes a step's keys and values without attending (a drafter's context
  from another model's features).
- **Derivation = copy with lineage.** A new model copies an existing recipe and records `derived_from`; there is
  no model-to-model link or inheritance (e.g. Qwen3.5 differs from Qwen3 in ~10 recipe lines: GDN mixer for
  linear layers, `output_gate=True`, `rotary_dim=64`, `rmsnorm offset=1.0`, MTP draft head). `git diff` against
  the `derived_from` source shows how copied recipes diverge.
- **Escape hatch.** A model may ship its own `build` (full Python or native forward) that still composes units
  through `BuildCtx` (§5.7 level 5).
- `forward(ids, ctx)` receives an explicit `StepCtx` (no global forward context). Mixers get their bound state
  handle and metadata at build time / via `ctx.meta[group]`.
- **Taps** are named export points the core can attach consumers to (EAGLE-3 hidden states, KVMem-style Q/K
  capture, MTP inputs). A feature needing a new tap requires a model plugin change — never a core change.
- **Weight finalization.** Every built module (model glue, mixer, composite) may implement
  `finalize_weights(params, ctx)`, run once after loading and kernels' `prepare`, before graph capture. It covers
  transformations spanning several tensors or semantics a per-tensor `prepare` cannot see: MLA W_UK/W_UV absorption,
  zero-centred RMSNorm (`x·(1+w)` — kept as an offset-gamma kernel parameter, not folded into bf16), GDN
  `-exp(A_log)` precompute, KV-cache scales. Results live in the module's Pool-backed storage. After every
  module has finalized (merges included), the core calls `bind_kernels(ctx)` on each module that has it: units
  whose kernel depends on the loaded weights (a quantized layout, M0.1) select it there, so a unit merged away
  binds none.
- **Nested models.** `BuildCtx` and the weight pipeline are available to drafters, so a draft-*model* drafter
  instantiates a nested `ModelPlugin` whose StateSpecs and ledger requests are namespaced (`draft.*`).

### 5.2 Mixer contract

A mixer is an Op that owns per-request state.

```python
class Mixer(Protocol):
    kind: ClassVar[str]; version: ClassVar[str]
    @classmethod
    def state_specs(cls, cfg, layers, par) -> list[StateSpec]   # from config only, before weights load
    @classmethod
    def graph_policy(cls) -> GraphPolicy
    class Planner:                                   # one per (mixer kind, state group), shared across layers
        needs_host_lens: ClassVar[bool] = False      # True if a kernel needs exact host-side lengths (§7.3)
        def plan_bounds(self, batch: Batch) -> Meta  # host: shapes and upper bounds only
        def prepare_device(self, meta: Meta, seq_table: SeqTable, arena: Arena)
                                                     # graph-capturable: exact lengths/positions from SeqTable
    def finalize_weights(self, params, ctx) -> None  # optional, after load (§5.1)
    def forward(self, x, state: StateHandle, meta: Meta) -> Tensor   # prefill / decode / verify (num_draft>0)
    # oracle: slow pure-torch implementation in the unit's reference.py (sem hash, §4.6) — not a method the
    # candidate could edit; the judge loads the `reference.py` blob named by `sem` at a reviewed commit (§4.6)
```

The state semantics (rollback, prefix hits) live in the mixer's `StateKind` (§6.2), usually shipped in the same
package, so the core can reason about state without instantiating layers.

M0.3's `std.mixers.gdn` is the first mixer with `Slot` state: a row's state is its pool's unit at the row's SeqTable
slot, padding rows use the pool's null unit (the padding slot's) and start from zero state; the planner computes
has-initial-state on the device from positions (a row at position 0 starts from zero, so a reused slot's stale state
is never read), builds the chunk kernel's indices from the host plan (else it syncs), and keys decode graphs by rows.

### 5.3 Ops and composites

```python
@op("linear", sig=Sig(x=Act, w=QTensor, bias=Opt[Tensor]) >> Act)
def linear_ref(x, w, bias=None): return x @ w.layout.scheme.dequant_ref(w).T + (bias or 0)

@composite("add_rmsnorm_quant", decomposition=lambda x, r, g, eps, out_layout: quant(rmsnorm(x + r, g, eps), out_layout))
```

- `@op` and `@composite` are **metadata-only markers** (they attach attributes to the
  function); nothing is registered at import. `Plugin.register(regs)` collects marked objects from its own modules
  into the engine's registries (invariant 4).
- Every Op has a reference implementation (pure torch, fp32 accumulate) in its unit's `reference.py`. The
  reference is the oracle and defines the unit's `sem` hash.
- **Fusion in v0 = explicit composites** called by models/mixers. A composite's decomposition is its reference.
  No torch.compile in the core. (Inductor may be used as a kernel provider for a single op.)
- **Fused kernels over several units (M0.7, `docs/dev/m07-perf.md` D3, D6).** A unit whose injected units compose an
  op it can run as one kernel asks them for their facts (an optional `fusion_facts()`: GQA's q/k norms and rope, which
  also names the rope kernel's cos/sin table) and asks the base op's spec whether its provider serves the fused op:
  the base spec lists it in `config["fused"]` (kernel props are a closed core vocabulary, so the promise lives in the
  spec's config; `kv_write@1` → `attention.qk_rope_kv@1`, `qlinear@2` → `qlinear_glu@1`). A fused op over several
  units has no `reference.py` of its own when its reference is the composition: `attention.qk_rope_kv@1`'s oracle is
  `holon_judge.fused`, built by the judge from the composed units' references (unit isolation; as level 3 of §5.7,
  the composite's own decomposition never judges it). A fused op the unit asks for by provider (`qlinear_glu@1`
  reads the parts its `qlinear@2` provider's `prepare` made) is chosen among `BuildCtx.candidates` of that provider
  before anything is recorded, so a lock never pins a binding that cannot run. Shared inputs are explicit:
  `Linear.prepare_input(x)` returns a provider-opaque handle (ggml: the q8_1 activations, keyed and stamped with a
  host-side generation) that the caller passes to every consumer of `x` and drops after them; a consumer whose key
  or generation does not match computes from the carried `x`, so no stale buffer is ever read and graph capture
  records the right path.
- **MoE (M0.2, `std.moe`):** `unit.std.moe@1` composes three ops, each with a reference: `moe_topk@1` (f32
  softmax, top-k, renormalised), `linear_experts@2` (a stack of E experts applied per (token, slot), format-general
  through a `layout` fact, its parts by role and per expert `[E, …]` since M0.6; a merged gate/up stack applies
  SwiGLU) and `moe_combine@1` (the weighted sum in f32, in
  slot order). The router is f32 and the expert path f32 between the stacks (M0.2 D3).

### 5.4 Kernels

```python
@dataclass(frozen=True)
class KernelSpec:
    op: str; provider: str; version: str            # version = source hash
    impl: Callable
    requires: Constraint                            # devices and SM range
    supports: Callable[[ShapeCtx], bool] | None     # layouts are facts it checks (e.g. `layout = "kv.hnd"`)
    props: frozenset[str]                           # graph_safe, deterministic, needs_host_lens,
                                                    # serves_decode_rows (`KERNEL_PROPS`)
    priority: int = 0                               # agent variants register < 0 until promoted
    config: dict | None = None                      # pinned launch config (tiles, warps, splits) — no autotune

class Plugin(Protocol):
    def register(self, regs: Registries) -> None    # regs.kernels.add(spec), regs.ops.add(...), ...
```

Registries are explicit objects owned by the engine instance (open registry, no per-format tables, no module-
level state).

Selection happens once, at plan time (§4.3). No startup autotune sweeps: tuned configs live in the model's lock for
its fingerprint class (§4.4, produced by `holon tune`); without a lock for the class, the nearest class's
configs are used (`unverified`).

**Selection contract (implemented in E2).** An op is owned by the unit that defines it: it is declared as a versioned
resource (`op.attention.paged_decode@1`), its `reference.py` implementation is registered in `regs.ops` as the L0
oracle, and its instance API is documented next to it (kernel plugins cannot import std, so the contract is
duck-typed). Kernel plugins provide `kernel.<op>@<major>`. `BuildCtx.select_kernel(op, site=…, **facts)` takes
canonical facts (shapes, `q_dtype`/`kv_dtype`, layout, …): it imports only the providers whose manifest
dependencies are installed and whose platforms match the device (no import attempts), filters by
`requires.allows(device, sm)` and `supports(facts)`, takes the highest priority (a tie is an error), honours a
deployment pin (`kernels = {op: provider}`, later the lock), and records provider, facts and props per site for the
lock. It returns the `KernelSpec`; the caller — a mixer's planner — creates and owns its instances with
`spec.impl(ctx, **facts)`, because instances hold per-step plans (FlashInfer wrappers) and depth 1 needs two of
them. Layouts are facts the unit passes in (GQA: `kv.hnd`), so every kernel of one state group agrees by
construction; rows of length 0 (graph padding) must be harmless. The same mechanism serves the small per-token ops: std.ops owns
`rmsnorm@1`, `add_rmsnorm@1` (residual add fused into the norm) and `rope@1`, std.ffn owns `silu_mul@1`; units pick
their kernel once at build.

**References never serve (M0.1 D1).** A `reference.py` is the op's oracle only: it is never registered as a kernel and
production code never calls it. Selection sees production kernel plugins only; no match is a startup error naming
the op, facts and device (invariant 7) — there is no silent slow path. Tests get the references as CPU kernels from
the test-only `holonlm-testing` distribution (`testing.ref_kernels`, installed in the development environment, never
with Holon; an import contract keeps production code from importing it), which also serves `attention.causal@1`, the
whole-sequence attention of a model built without state. Projections that
read the same input (q/k/v, gate/up) are merged into one GEMM in `finalize_weights` when the linear units allow it
(`Linear.merge` rebinds each unit's weight as a view of the merged buffer, so recipes and weight maps stay as they
are).

### 5.5 Quantization and weight loading

Pipeline: `WeightSource (its format dialects) → QTensor(Layout(source)) → unit adopt_weights → kernel prepare →
QTensor(Layout(kernel)) → Pool`.

```python
@dataclass(frozen=True)
class Scheme:  elem: str               # the element format and its scales, e.g. "ggml.q4_k"; read by the plugins

@dataclass(frozen=True)
class Layout:  scheme: Scheme; name: str    # how the bytes are arranged, e.g. "gguf.native"

@dataclass
class QTensor: layout: Layout; logical_shape: tuple[int, ...]; parts: dict[str, Tensor]
```

- A checkpoint's quantization format is read by its **weight source**: `std.weights.hf` holds one dialect module per
  format (`weights/hf/quant/{fp8,compressed_tensors,modelopt,quark}.py`, M0.6 D2) and yields one normalized `QTensor`
  per quantized module; GGUF blocks are their own layout. The core has no dialect or converter registry (removed in
  M0.6, D11); dialects move to their own plugins, with a core seam, only when a second weight source needs them.
- Repacking is owned by the **kernel**: a quantized op's optional `prepare(q) → QTensor` (M0.6 D4) returns the layout
  it reads, losslessly and without mutating its input; the unit swaps to it and drops the source parts.
- When two consumers need one weight in two layouts (GPU kernel + CPU expert compute), the resolver asks the
  ledger whether to store both; otherwise picks a layout readable by both.
- Post-repack artifacts may be cached on disk keyed by `(source hash, layout, kernel version, sm)` (v1).
- KV cache formats are Layouts too, so attention kernels and state kinds negotiate page size/dtype via layouts.
- A weight-source plugin may also resolve a model reference that is not a local path (optional hook `resolve(ref)` →
  `Resolved(what, nbytes, fetch)`, e.g. a hub id fetched into the hub's cache; release design §14.3): `holon serve`
  asks every weight source, exactly one must claim, and the core names no hub.
- **`holon serve`'s model names are part of the CLI contract** (frozen with the ABI): a path (anything starting with
  `/`, `.` or `~`, or naming an existing file or directory); `<org>/<repo>` (a repository: this card's verified file
  where a lock names one, else what its weight source claims — a safetensors checkpoint, or the repository's only
  GGUF file); `<org>/<repo>:<TAG>` (the GGUF file whose stem ends in `-TAG` or `.TAG`, the shortest of several);
  `<org>/<repo>/<file>` (`.gguf` optional: the file of that stem in any directory of the repository; the form `holon
  models` prints and locks' model ids use, before the `@<hash>`). Weight sources own the grammar beyond `<org>/<repo>`
  (release design §14.3); a change to it is a CLI change.

**As built (M0.1).** Weight sources are detected from manifest `[support] detect` patterns (`config.json`,
`*.gguf`), so no plugin is imported to decide. The model is built on the meta device; `load_weights` swaps each dense
parameter in place and hands each `QTensor` to the unit owning the parameter (`adopt_weights(ctx, name, qtensor)`),
which stores it in its own form or refuses (a load error naming unit and layout); the core never looks inside a layout.
GGUF tensors keep their stored blocks (`Layout(Scheme("ggml.<type>"), "gguf.native")`): llama.cpp's kernels read
them directly, so GGUF needs no repack. Units bind the kernel of the layout they adopted in
`bind_kernels`, after merges: same-type q/k/v and gate/up concatenate by rows (ggml rows are independent block
runs) and run as one quantized matmul; a v of another type stays apart. A tied quantized head reads the
embedding's blocks.

### 5.6 Borrowed-kernel adoption rule (D3)

A third-party kernel is wrapped as a kernel plugin only if **all** hold; otherwise we write our own (Triton first):

1. **Functional**: callable as a pure function over tensors we allocate; no hidden global registries, no
   allocator of its own outside the Ledger (workspaces are declared and allocated from a Pool).
2. **Graph-safe** for its declared `graph_policy` (no host syncs on the captured path; host-side "plan" steps run in
   `Planner.plan_bounds`, e.g. FlashInfer `plan()`; device-side metadata in `prepare_device`).
3. **Layout-declarable**: its weight/KV/activation layouts can be expressed as `Layout`s.
4. **Packaging**: installable without pulling in an engine (no `vllm`/`sglang` wheel dependency); version
   conflicts with other selected kernels are detectable from manifests. Prefer vendoring Triton sources.
5. **License** compatible (Apache-2.0/MIT/BSD) with provenance recorded.
6. **Verifiable**: passes L0 against our reference within judge budgets on our target shapes.
7. **Pinned configuration**: no run-time autotuning. `@triton.autotune` is stripped or reduced to the config
   pinned in `KernelSpec.config` (from the model's lock, else a deterministic default). JIT caches (FlashInfer, Triton)
   are pre-built at install time and their directories are declared, so the sandbox can mount them read-only.

Adopted kernels, decided by the M0 spikes (evidence and raw numbers in `docs/dev/spikes/s*/README.md`):

- **Attention** (spike S1, FlashInfer 0.6.12; sm_86 and sm_120):
  - prefill: FlashInfer FA2 paged prefill;
  - non-speculative decode: FlashInfer tensor-core decode, host `plan()` in `plan_bounds` (exact at depth 1 —
    non-spec host lengths are exact). At overlap depth ≥ 1, two wrappers per head geometry are alternated
    because a wrapper reuses one pinned staging buffer;
  - speculative decode at depth 1 and quantized KV: **our own Triton paged attention** reading lengths from the
    SeqTable (median 0.95–0.98× FlashInfer's time over 216 decode/verify configurations; bf16 and q8_0 KV; fp8 and
    prefill rows still to add); XQA is a borrowed alternative on sm_120;
  - not adopted: FlashInfer CUDA-core decode (rejects GQA group 6, up to 3.4× slower at batch 1); FlashInfer's
    graph wrapper with `disable_split_kv=True` (reads unwritten indices in 0.6.12);
  - JIT modules are pre-built per class (≈ 30 s with `prebuild.py`; `ninja` on PATH).
- **GGUF** (spike S2): **port llama.cpp's current ggml-cuda quantized kernels** (`mmvq`, `mmq` incl. i-quants,
  `mul_mat_id` for MoE; MIT) behind a ≈ 200-line shim that supplies the ggml helpers and allocates from our
  workspaces (≈ 5 developer-days; same code as the baseline, so parity is direct). The SGLang-carried set was
  measured and not adopted: it decodes IQ3_S with an obsolete grid (4.3% of weights wrong) and is far behind
  llama.cpp for multi-row decode (0.2–0.8×) and batched/MoE prefill (0.05–0.45×). Types needed for the unsloth UD
  builds: Q8_0, Q3_K–Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS.
  **Built in M0.1** (`kernels.ggml_cuda`): llama.cpp `51ce9c11` vendored with a mechanical `vendor.patch` (bf16
  activations in, bf16 or f32 out, no environment reads), 18 types, `mmvq` up to llama.cpp's row threshold and `mmq`
  in 512-row chunks above it, the q8_1 workspace declared to the ledger, no weight padding (`in` % 256 = 0; checked
  under compute-sanitizer). On the RTX 5080 Qwen3-8B Q4_K_M prefills at 1.04× and decodes at 0.98× llama.cpp
  (UD-IQ3_XXS: 1.06×, 0.97×).
  **M0.7:** the mmvq/mmq crossover comes from a table per class and shape (`CROSSOVER`: (class, type, in, out, mmq's
  activation mode) → mmvq's most rows, entries only where repeated graph-timed sweeps found mmq faster), with
  llama.cpp's own rule as the fallback at the class's compute capability (`mmvq_rows`, which the judge's floors ask
  too); mmq writes bf16 itself (stream-k partials kept in f32 until one rounding), with NVFP4's per-tensor `scale2`
  multiplied in its epilogue before that rounding, as mmvq's epilogue does above one column.
  **Extended in M0.2** with llama.cpp's MoE kernels: `mul_mat_id` (mmvq with ids, its fused SwiGLU on the merged
  gate/up stack; mmq with ids, then our f32 SwiGLU), `topk-moe.cu` and `moe-weighted-reduction.cu`, patched to the
  contracts' layouts (ids at row stride k; the combine stores bf16). Qwen3-30B-A3B prefills at 1.02–1.11× and
  decodes at 0.97–1.02× llama.cpp (RTX 5080 UD-IQ3_XXS; Q4_K_M on 4090 and A5000). Dense bf16 expert stacks (an HF
  checkpoint) run on our own `kernels.triton_experts` grouped GEMM.
  Reference dequantization: llama.cpp's gguf-py.
- **GDN** (spike S3): vendored subset of vLLM's flash-linear-attention copy (commit `6dd813e0`, 14 files,
  ≈ 2.75k code lines, Apache-2.0 over MIT), rebuilt by `vendor.sh` + `vendor.patch`: `vllm.*` imports and env
  switches removed, identity-keyed `tensor_cache` removed (stale with reused static buffers), autotune replaced by
  one pinned config per kernel, and a `v_head_tiled` switch added (GGUF order without repacking, bit-identical).
  Contract details: slot 0 is reserved as null; verify uses `[N, k+1]` slot indices; prefill takes no slot
  indices (the mixer gathers initial and scatters final states); outputs and prefill scratch move to our buffers;
  conv1d and gated RMSNorm kernels still to add. Eager prefill pays ≈ 0.5 ms launch overhead per GDN layer, so
  GDN prefill steps are graph-captured per length bucket. pip `fla-core` is not used (NaN on sm_86).
- (v1, HF-ecosystem formats) Triton fused-MoE (vendored from vLLM/SGLang, Apache-2.0) with a W4A16 path; Triton
  W8A16/W4A16 GEMM written by us — on sm_86 Triton rejects `fp8e4nv`, so FP8 weights are loaded as `uint8` and
  decoded to bf16 with exact bit operations in the K-loop; Marlin only if it builds standalone.

Consumer cards (RTX 4090 / 5080 / 5090 desktops; "Consumer cards" in the spike READMEs) confirm these choices;
the RTX PRO 6000 (128 MB L2, 188 SMs) is not a consumer proxy:
- attention: our Triton paged attention stays at parity with FlashInfer on every class (median time ratio
  0.99–1.01×) with configs pinned per class; fp8 verify on sm_120 uses XQA; q8_0 KV still needs a tuning pass on
  sm_120 (1.1–1.7× FlashInfer fp8 time; at the memory roofline on the 4090);
- GGUF: dequantize + cuBLAS cannot stand in for quantized prefill on GeForce cards, whose int8 tensor throughput
  is ≈ 4× their bf16 (0.44–0.73× llama.cpp prefill), so llama.cpp's int8 `mmq` is needed from M0.1 on, not later;
  the ported kernels are correct and graph-safe for all 10 types on sm_89 and sm_120.

### 5.7 Model-specific specialization

A model can be optimized as deeply as a single-model engine (e.g. Strata) without affecting any other model,
because everything model-specific lives in the model's own package and is bound only in its lockfile.

```
plugins/models/<model>/
  recipe.py      # generic composition of std units — portable, correct, and the ORACLE for everything in fast/
  fast/          # model-owned specializations, bound only in this model's lock
    kernels/     # shape-specialized kernels (this model's dims as constexpr); supports() matches only its shapes
    composites/  # fused multi-op / multi-layer paths; decomposition = the generic recipe path they replace
    data/        # routing/expert profiles, table layouts, tuned defaults
  bundle/        # tokenizer, chat template, parsers
```

| Level | Example | Mechanism | Judged |
|---|---|---|---|
| 1 Tunables | PCIe/CPU miss split, swap interval, draft k | the model's lock, per fingerprint class | by owning plugin's class |
| 2 Shape-specialized kernels | GEMV/MoE kernels with constexpr dims | kernel under `fast/kernels`, `implements` the generic op's `sem` **at that site** | bounded (L0 vs the `sem`-named `reference.py` at a reviewed commit); agent may auto-promote |
| 3 Fused composites | whole decoder layer or verify window in one kernel | composite under `fast/composites` that declares **which sites it replaces**; the judge builds the reference itself from the recipe term (the `sem`-pinned references of those sites) — the composite's own decomposition is never used for judging | L0/L1.5/L2 vs the judge-built path; **human proposal in v0** |
| 4 Model-specific policies and data | expert placement profile, PLE row layout, MTP-vs-lookup cost model | policy plugins + `fast/data` | policy rules (§10.3); agent may auto-promote |
| 5 Hand-written forward | full model-owned `build`/`weights`, possibly native | escape hatch; still uses core scheduler, ledger, prefix index, frontends, judge | L2 vs HF + L1.5; **human** |

Rules: model-specific code never appears as `model_type`/architecture branches in shared units (invariant 10); a
specialization that proves generic graduates into std as a new knob or unit through propagation (§4.6). Class and
shape tables inside a shared kernel plugin (§4.4: launch configs per class, the GGUF crossover per class and shape)
are tuned defaults pinned by that plugin's `src`, keyed by facts, never by model: retuning one moves every lock that
uses the plugin.
Level-1, -2 and -4 specializations are kernel/policy/tunable-scope changes, so the self-improving agent may tune and
replace them within §10.5. Level 3 and level 5, any `model` slot binding, and any `build`/`weights` override are
model changes (human), regardless of what the closure diff of recipe and `sem` hashes shows (§10.3).

Limits: the step-loop timing (§7.3) is fixed — a persistent kernel that owns scheduling across steps needs a core
change; fast paths are judged bounded unless they keep the reference reduction order.

---

## 6. Memory and state

### 6.1 Ledger and pools

```python
class Ledger:                     # the core's (holon.core.memory); plugins request pools through BuildCtx.pool
    def request(self, name: str, unit_bytes: int, min_units: int, pref_units: int, priority: int,
                resize: Literal["fixed", "recapture", "vmm"], device: DeviceId) -> Pool
    def rebalance(self, targets: dict[str, int]) -> Ticket        # applied between steps (v1)

class Pool:                       # plugins see name, unit_bytes, segments, capacity, num_free, host, view(),
                                  # device_view(), alloc() (holon.api)
    # planned VMM members (each a minor ABI addition when it lands):
    base: int                     # stable device address for the pool's lifetime
    capacity_dev: Tensor          # device scalar; in-graph resolvers will read it
    def alloc(self, n) -> Tensor; def free(self, ids) -> None; def refcount(...)
    def on_shrink(self, cb) -> None
```

- Startup: the model's `state_specs`, weights, kernel workspaces, draft heads and plugin pools declare needs;
  the ledger profiles free memory and grants.
- Budget split (v0, deterministic): (1) weights + workspaces + graph memory; (2) `Slot` pools sized exactly
  `(max_seqs + 1) × (1 + draft_slots)` from the deployment file (the extra slot is the padding slot, whose unit is
  the pool's null unit); (3) plugin pools (`BuildCtx.pool`, M0.3) at their declared `pref_units`, or
  `min_units` if short (e.g. checkpoint pool: a byte budget from the deployment file, with its own eviction);
  (4) all remaining memory to `Paged` pools, divided in proportion to bytes-per-token of each spec; specs in one
  page group (`page_group`) get one shared unit count. Startup fails
  with a per-pool report if any `min_units` cannot be met.
- **Fill pools and pinned sizes (v1 offload, S3).** A plugin pool may declare `fill=True` with a priority: before
  step (4), `EngineConfig.paged_min_tokens` (default one `max_model_len` sequence) goes to paged state, then fill
  pools by priority up to their `pref_units`, then paged state takes the rest — so an expert cache takes what is left
  above a paged floor. A lock pins a fill pool's size through its owning plugin's own option (min = pref), so
  placement never follows free memory; a pinned pool that does not get its size is refused by its plugin at the first
  launch (the startup profile never launches). Host pools (`device="host"`, `mapped`, S2) are allocated once, exactly
  (no power-of-two rounding), before the first materialize and outside the device profile, against
  `EngineConfig.host_memory` — or, for a state tier (§6.4), at its `attach` after the final one (`TierCtx.host_pool`),
  from what the others left.
- **Host-placed paged state and pools per token (ABI 1.12, `docs/dev/v1-long-context.md` D3).** A paged spec with
  `StateSpec.host` gets a mapped host pool (`Pool.host`; kernels reach it through `Pool.device_view`), bound like any
  paged spec (its own table, prefix sharing, publish, evict, tier) but freed and pinned again at every materialize:
  at its minimum for the profile, then at H tokens — the least of the device's paged pools' tokens (`max_seqs ×
  max_model_len` without one), `max_seqs × max_model_len`, and what `host_left()` holds at the host-placed specs'
  bytes a token, their own bytes excluded —, rounded down to the prefix block, plus its null unit. It is pinned after
  every build-time host pool and before a tier's, leaving a fitted tier's floor (the optional `host_floor`, asked
  under `clamp_context`); the tier then takes `host_left()` (`TierCtx.host_left`: the same RAM-side bound, at least
  that floor), so live context comes before tier capacity. The ledger keeps the terms (`Ledger.host_fit`: the budget left, what the RAM
  free above the headroom lacks of it — what the start took since the budget read —, the reserve, H), logged at the
  start. A host short of one request is clamped like the device's paged pools (`clamp_context`), or refused with the
  per-pool report. Device paged pools are not capped by it. A plugin
  pool with `tokens_per_unit` (`BuildCtx.pool`) is a device pool sized as paged state is — the paged floor, then
  the paged pools' equal tokens, within the clamp —, its minimum one request's tokens (set by the core); no spec, no
  table, no null unit.
- v0 implements `fixed`; a pool's buffer is stable for its lifetime. The VMM contract (stable base address, device
  capacity scalar, declared resize mode, shrink callbacks) is planned with `vmm` (cuMem-backed live resize,
  Strata-style) in v1, each member a minor ABI addition; plugins using today's `Pool` members need no change.
- One ledger per device; pools carrying their device is planned with multi-device memory (a minor ABI addition).

### 6.2 StateSpec and StateKind

Allocation shape is closed and tiny; meaning is an open registry.

```python
@dataclass(frozen=True)
class StateSpec:
    name: str                       # unique within the model, e.g. "attn.kv", "gdn.state", "dsa.idx"
    kind: str                       # StateKind registry key
    shape: Paged | Slot             # Paged(unit_bytes, tokens_per_unit) | Slot(unit_bytes)
    layers: tuple[int, ...]
    layout: str                     # dtype/arrangement, negotiated with kernels (format settled by spike S1)
    alignment: int = 1              # prefix-hit granularity only when intrinsic (e.g. compressed-KV ratio);
                                    # GDN uses 64, the chunk size: its kernels accept an initial state at any
                                    # offset, but resume is bitwise equal to recomputing only at chunk boundaries
    page_group: str | None = None   # specs sharing page ids, one page table and one unit count, allocated and
                                    # evicted jointly (DSA indexer ↔ MLA KV; drafter KV ↔ target KV)
    in_step: int = 0                # the grid on which the spec's forward fills a payload inside a step (M0.3)
    host: bool = False              # Paged only: its units live in a mapped host pool (§6.1; ABI 1.12)
# Slot(unit_bytes, draft_slots=0): draft_slots = extra slots for verify intermediates

class StateKind(Rewindable, Protocol):   # e.g. paged_kv, ssm_checkpoint (plugins); bound by the core to ONE spec
                                         # and its pool: factory(spec, pool, ctx) -> StateKind
    def units_needed(self, seq: SeqView, new_tokens: int) -> int
    def hit_length(self, idx: PrefixView, upto: int) -> HitLen               # (length; no cost: K D9)
    def publish(self, seq: SeqView, upto: int) -> tuple[Payload, list[MemOp]] | None
    def adopt(self, seq: SeqView, payload: Payload) -> list[MemOp]
    # planned, not in ABI 1.0: reclaimable(seq) (ring buffers), fork(src, dsts) (n > 1 siblings share by prefix hits)
    # optional (M0.3), for state reused through payloads: cut(seq, start, n) -> n' (a prefill row may end where
    # the kind publishes), next_publish(seq) -> position | None, payload_pool (the pool the index may evict from)
    # Page tables and slot indices are filled into DeviceBatch by the core (it owns allocation); mixer planners
    # read them. publish/adopt return MemOps (§6.3). Callbacks are per request; the core vectorises them.
```

**Page tables and row epochs (ABI 1.12).** A page group's `Pages` carry its persistent table (one row per slot),
the table's host mirror and `epoch`: one persistent `[max_seqs + 1]` int32 tensor shared by every group (drafter
sub-steps' too). The core loads bytes only into free units or into the loading row's own units, never under another
running row, and bumps a row's epoch wherever what its columns address may change — its slot's next request, a
publish that re-points its columns to a cached block's, a promote into place (§6.3), every materialize — so a kernel
caching what a row addresses, tagged with the row's epoch, never reads a stale copy. A bump is staged with the next
step's inputs and copied into the persistent tensor, as table entries are: each step uploads only the entries written
since the last upload (appends, re-points, the padding row and overflow columns), as flat indices and values
scattered by one `index_copy_` per table.

**Unit generations (ABI 1.14).** Each paged pool keeps an int32 generation per unit, bumped where the unit gets a new
owner (`Pool.alloc`: reuse after a release, a promote's or a tier load's fresh units) and where the core loads bytes
into a unit its owner keeps (a promote into place), and never lowered (monotonic across a materialize). `Pages`
carry the group pool's live array (`generations`) and the host epochs (`host_epoch`), both read-only: a planner
keeping derived data of a unit's bytes rechecks the rows whose epoch moved, and refreshes exactly the units whose
generation moved — ids alone repeat after eviction and reuse, and a promote keeps ids while changing bytes.
Host-placed paged state holds the device paged pools' tokens rounded down to the prefix block (a plugin pool keyed by
its units, one page a unit, never has fewer pages than it has real units), or the paged floor (`paged_min_tokens`;
§6.1) where no device paged pool bounds it. Where it exists, a device paged pool's least (its rows: one request, or
the profiled step's under `clamp_context`) and the sizing's paged floor are in whole blocks, so H always holds those
rows; `clamp_context` then serves what the pools hold.

Ring buffers = `Slot` sized to the window, or `Paged` + a planned `reclaimable`. A new mixer with a novel state shape
reduces to `Paged(tokens_per_unit=…)` or `Slot` + its own `StateKind`; global shared state uses a plugin-owned
Pool.

v0 decision: **one pool per StateSpec**. Shared padded pools are an opt-in v1 experiment (adopt if padding waste
< 5% on Qwen3.5 and DSV-class configs).

### 6.3 PrefixIndex

- Core-owned; one per engine. Key: `(namespace, block_hash_chain)`; value: `{spec_name: Payload}`. Where a copy
  lives is the core's private state (K KS1): an entry is resident while it holds device units, or only the tier (slot
  `tier`) holds its pages; with a tier, payloads live in it from registration.
- `namespace = hash(model_id, weight_version, adapter_id, mm_salt, statekind_versions)` — prevents silent
  corruption across weight updates, adapters, multimodal inputs and StateKind upgrades.
- Hit length is a fixed point over all specs (no `isinstance`); `hit_length` returns a `HitLen`, its length; the
  deepest hit wins whichever level holds it (loading beats recomputing per token on these machines; tune refuses an
  SSD level slower than recompute, K D9):

```python
L = upto
while True:
    L2 = align_down(min(k.hit_length(s, idx, L).length for s, k in specs), lcm_alignment)
    if L2 == L: break
    L = L2
```

- Drafter state (e.g. MTP draft-layer KV) takes part in the fixed point like any other spec, so a prefix hit
  restores the draft layer too.
- What to publish (checkpoint policies) is the state kind's; which device entry to evict is the slot
  `eviction_policy` (`victim` over the eligible entries, least recently used first; without one, the first). v0: hash
  chain over full KV pages
  (nano-vllm style). **Eviction is joint per chain**: evicting a recurrent checkpoint also releases the KV pages that
  only it made reachable, so KV and checkpoint LRUs cannot strand each other.
- **Publish and adopt are device MemOps** (§7.3), not host reads of live state: `publish` emits "copy slot →
  checkpoint" ordered after the sample of the step that ends at the boundary, and the checkpoint is registered in
  the index at that step's commit only if committed tokens cover it; `adopt` emits "copy checkpoint → active slot"
  before the forward that uses it; source checkpoints stay pinned until the copy completes. Verify rows, and requests
  with an uncommitted one, publish nothing: their end is known only on the device (M0.4 §3.7).
- Because the index is page-granular, recurrent checkpoints are taken at page boundaries. For agent traffic the
  default policy checkpoints at the **end of each prompt** (chat templates may re-render earlier turns, e.g. strip
  reasoning, so anchors on sampled tool-call tokens are unreliable); the chunk is cut at `floor(end / page) · page`.
- **Tiers (milestone K, `docs/dev/v1-kv-tiers.md` D3–D8).** The index sees only the device boundary; the tier owns
  everything below. Eligible for eviction: resident, no resident child (`kids`), units held only by the index; a
  victim the tier holds is demoted (a pure free), any other is offered as an eviction store and dropped with its
  non-resident subtree if refused; the tier reports its own drops (`dropped()`). Admission promotes a hit's
  non-resident tail into free units and units that pure evictions free — never a preemption; a short tail is trimmed
  and the fixed point re-run —, and the tier loads it (§6.4); a request publishing a block only the tier holds is
  promoted into place (its own units take the cached bytes; its row's epoch is bumped, §6.2). Pages are stored at
  insert (write-through; the tier may refuse), payloads at registration (mandatory; the staging unit is freed then,
  so a kind's pool only stages, and a request keeps its last `keep_tentative` tentative payloads). Every decision is logical; a unit freed while a copy
  still reads or writes it is reused only after the next launch waits for that copy. `SeqView.branch_at` tells a
  checkpoint policy where a request leaves a cached chain, and `SeqView.matched` where its matched prefix ends before a
  kind trims the hit to a payload (both the first admission's, kept when a preempted request is admitted again).
- **v0 (implemented in E4)**: paged state only (the index is off when any spec is not paged; checkpoints arrive in
  M0.3). Blocks are `lcm(tokens_per_unit, alignment)` tokens; keys chain from a namespace derived from the model's
  canonical hash; entries verify their tokens, so a hash collision is a miss. Pages are shared by refcount — the
  index holds one reference per published unit, an adopting request one more — so publish and adopt need no MemOps.
  Admission adopts the longest cached prefix, always leaving one token to compute; every completed block,
  generated tokens included, is published after the step that computed it (so the next turn of a conversation
  hits). Eviction drops least-recently-used leaves whose units only the index holds, and runs before any
  preemption; `could_fit` counts such units as available, which keeps the scheduler's liveness argument. `n > 1`
  siblings wait until the first sequence's prompt is published and then adopt it (each recomputes at most one
  partial block); `fork` with a partial-page copy replaces this when MemOps land.
- **M0.3**: `Slot` state joins through payloads. A kind that publishes asks the scheduler to `cut` prefill rows at
  its policy's positions (`std.state.recurrent`: the prompt's last aligned block, or every n tokens); when a row's
  step ends at `next_publish`, `publish` returns a payload unit of the kind's plugin pool and a copy MemOp run after
  the sample; the core registers the payload on the block's entry at the step's commit only if committed tokens
  cover it. Admission takes the fixed point above; the adopting request pins the payload until its copy MemOp is enqueued
  (before the forward of its first step). MemOps run eagerly around the step, never inside a graph, unit by unit
  with no temporary. A full payload pool evicts its own least-recently-used payloads, interior entries included,
  never paged units; an evicted payload only shortens the hits that would have resumed there (the kind's
  `hit_length` falls back to an earlier payload). `fork` is not built.

### 6.4 Async loading

- When a prefix hit lives below the device, the tier (slot `tier`, milestone K) loads it into units the index owns,
  not a per-request choice. The request is admitted but gated until the tier's virtual clock reaches the load's due
  time — a function of the steps scheduled, never of when a copy lands —, and when nothing else can run the
  earliest-due one runs at once; its first step's launch waits for the copy on the device.
- Loads are **never cancelled** and hold no pins: an aborted or preempted request releases its references, an
  evicted loading entry's units are reused only after the next launch waits on the load, and a load whose every entry
  went before any step read it is abandoned (`loaded(load, None)`: a copy not yet enqueued is skipped). `BLOCKED`
  stays the logits processor's.
- Layer-wise loading and per-layer ready events stay planned, with PD in v2 (K D12). v1's expert offload needed
  neither either: its prefill stream waits on events inside a kernel plugin (`expert_prefetch@1`).

### 6.5 TieredStore (std library, not core)

`std.tiered` (built for expert offload, `docs/dev/v1-offload.md` §5, §14): a `TieredStore` over host tiers, a
`ResidencyMap` (one device map, a host mirror kept from the device's per-step delta log, host edits applied at a
fixed launch with a precondition), and the `PlacementPolicy` and `Tier` protocols — plugins bound by open options
holding a `Ref`, not slots (§4.2); copies between steps are S2 MemOps, not `Mover`s. Two resolver styles:

- `HostPlannedResolver` — misses known before the step (KVMem-style window selection); runs in
  `Planner.plan_bounds`; emits transfers (MemOps) + per-layer events. Planned (prefix-index tiers went to the slot
  `tier` instead, §6.4).
- `DeviceResolver` — misses known only inside the step (experts, sparse-KV); fixed-shape, in-graph lookup
  `ids → slot`, misses gathered over PCIe into staging slots. A device-owned policy (decayed-count admission, the
  default; LRU; promote-on-fetch) owns its resolve contract and changes the map in the graph, logging each change; a
  host policy (static, profile-seeded swaps) returns edits applied two-phase on the step stream (unmap at launch
  c + 2, copy, map after it lands) — no double buffer and no `quiesce` (§7.3).

What to do with a miss is the consumer's decision: the offload store fetches every miss over PCIe by default (F5a),
or a share of them is computed on the CPU in RAM through `cpu_task@1` (§7.4) where it gains ≥ 5% (F5b, `bounded`).
Under F5a every placement and policy is `exact` (§7.10) with an arena provider whose results are slot-, arena- and
grouping-invariant — an expert's rows computed alike in any slot, arena size or launch grouping: `kernels.ggml_cuda`,
by its forced-tiling and compact-slot vendor patches and its L0. Making that bitwise invariance a term of
`linear_experts_arena@1` itself, so every provider's L0 checks it, is a std-minor follow-up (plan §10).

---

## 7. Execution

### 7.1 Seq

```python
class Seq:
    rid: str; slot: int                          # persistent device row
    tokens: list[int]                            # committed only
    num_computed: int
    status: WAITING | RUNNING | BLOCKED(future) | PREEMPTED | FINISHED(reason)
    params: SamplingParams                       # .ext[ns] for plugin params
```

**SeqTable (core, device-authoritative).** Per-slot device tensors — `num_computed`, `last_token`, `n_accept`,
`draft_tokens` — are the source of truth and are updated only inside the sample graph (by `Rewindable.commit`).
The host `Seq.num_computed` is an optimistic mirror: an upper bound that lags by at most `inflight_depth` steps and
becomes exact at commit (the pattern of vLLM Model Runner V2's `states.py`, implemented natively here). This is what
lets overlap and speculative decoding coexist: the host never needs `n_accept` of step N−1 to launch step N.

Scheduling mechanism is phase-free (vLLM v1 idea): each Seq wants `len(tokens) + drafts − num_computed` tokens and
a token budget covers prefill chunks, decode and verify uniformly. By default the FCFS scheduler never mixes prefill
and decode rows in one step, so decode steps always run in a FULL graph (mini-sglang's choice). Mixing is a core
budget, not a policy plugin (M0.7, `docs/dev/m07-perf.md` §3.1): with `EngineConfig.chunk_with_decode` C > 0 and no
drafter, a step whose running requests decode also carries prefill chunks — its decode rows first
(`BatchPlan.n_decode`), then chunks of up to C tokens (`max_step_tokens` ≥ max_seqs + C is checked at build) — so a long prompt no longer stalls the
decoders for its whole prefill. Mixed steps run eagerly; every planner must declare `mixes_row_kinds` (it plans the
two row kinds of such a step, each as its unmixed step would), else the engine refuses to start; a prefill kernel whose
spec has the prop `serves_decode_rows` runs a mixed step's decode rows too (GQA: one call instead of two). With a
drafter, rows never mix: a prefill step capped at C alternates with a decode/verify step. Units read
`BuildCtx.options["chunk_with_decode"]`, the engine's effective value: C without a drafter, 0 with one (as
`max_draft_tokens` is 0 without one). PIECEWISE graphs for mixed steps are v1.

### 7.2 Batch

```python
@dataclass
class BatchPlan:                     # host, struct-of-arrays, mutable by scheduler + transforms
    step: int
    slots, n_query, n_logits: np.ndarray
    start_upper: np.ndarray          # upper bound on first query position; exact value lives in SeqTable
    token_src: np.ndarray            # HOST | DEVICE_LAST  (overlap-safe placeholders)
    host_tokens: np.ndarray
    mem_ops: list[MemOp]
    # a `ShapeKey` (padded bucket + plugin-declared axes, e.g. (("spec.q", 4),)) is planned, not in ABI 1.0:
    # the core keys its graphs itself (§7.4)

class Batch:                         # plan + static device mirror built by the core
    plan: BatchPlan
    dev: DeviceBatch                 # positions, token_req, query_start, page_table[spec], slot_index[spec]
```

### 7.3 StepLoop

Fixed timing; plugins attach to named hooks inside the regions.

```python
def step(self):                                                         # Engine.step, depth 1 (as implemented)
    prev = self.inflight                                                # launched, not committed
    unblock()                                       # requests whose logits processor became ready may be scheduled
    if prev has a constrained row: commit(prev)     # its next mask needs that row's tokens (A′, M0.5 D2)
    plan = self.scheduler.schedule()                # CPU; skips constrained Seqs with a row in flight, and BLOCKED
    launch(plan)    # GPU (two graphs for decode/verify, §7.4): the forward — prepare → model → logits —, then the
                    # tail — mask (logits processor, rows filled on the host at launch) → Sampler|Verifier → store →
                    # rewind (device) → drafter
    commit(prev)                                    # CPU, while the step runs
    self.inflight = plan

def commit(step):                                                       # CPU after D2H event of the step
    processor.commit (may fail the request); finish/stop/stream; observe drafts; deferred frees; control requests
```

The split's two graphs are built (§7.4, v1 graph memory), launched back to back; the host input between them
(`launch_forward` → commit N−1 → host input → `launch_sample`) is not built: a constrained Seq (one whose logits a processor masks from its committed tokens) runs at depth 0
inside depth-1 steps instead, and the split is built only if M0.5 D2's measurement asks for it (its seam is
sketched there).

A step whose rows all stop mid-prompt (chunked prefill) samples nothing: it runs the trunk, which writes their state
(and prompt logprobs, when asked), and no head.

`inflight_depth` = the maximum number of uncommitted steps when the scheduler runs:

| depth | Behaviour | Use |
|---|---|---|
| 0 | commit before schedule (fully synchronous) | debugging, judge invariant tests, CPU drafters/plugins needing the last token on host |
| 1 | schedule step N while step N−1's sample is still on the GPU; N−1 is committed during step N's forward | default; constrained Seqs are gated to depth 0 (below) |
| 2 | two uncommitted steps (deeper pipelining; PP uses N) | v1 perf option |

**MemOps and quiesce.** The plan carries an ordered list of device memory operations (copy, swap, load, checkpoint
publish/adopt, fork) with pins on their sources; the core executes them in-stream at defined points (before the
forward, after the sample). `StepLoop.quiesce(callback)` drains all in-flight steps (commits them), runs the
callback, then resumes — used for VMM resize, `update_weights`, `flush_prefix`, residency-map swaps and binding
swaps, so nothing ever mutates state under an in-flight graph. Resolver maps updated between steps (expert
residency) are double-buffered.

**Host lengths.** For non-speculative Seqs the host mirror is exact (it advances by one per step), so host-side
planning such as FlashInfer `plan()` (run in `plan_bounds`) works at depth 1. The host mirror is inexact only for
Seqs with an uncommitted speculative step (`n_accept` unknown). Planners whose kernels need exact host lengths
declare `needs_host_lens`, and **only those inexact Seqs** are gated to depth 0 for them. Spec-decode paths
therefore use an attention kernel that reads lengths on the device (from the SeqTable) — a device-length path of
FlashInfer or our own Triton paged attention; spike S1 names the kernel per fingerprint class.

**Overlap invariant (implemented in E5).** All engine device work runs on one stream and the launch path never
waits for the device: per-step inputs (batch fields, page lengths and write indices, block-table rows) are staged
in two alternating pinned buffers and copied asynchronously into static device buffers; sampled tokens come back
the same way, with an event per step. The host mirror `Seq.pending` counts tokens sampled but not committed: decode
rows read their input from the device SeqTable (`last_token`), a request preempted while its decode is in flight
waits for that commit, and requests reaching a length limit are not scheduled again. Everything a commit releases
— finished requests' slots, pages and sampler rows, `_swap`ped prefix pages, preempted requests' pages — is reused
only by launches enqueued later on the same stream, so an in-flight step never sees it change. An extra row for a
request that stopped at the previous commit is discarded. Sampled-token logprobs come back like the tokens (pinned
host copies read at commit), so those steps run at depth 1, eagerly; steps that report prompt logprobs, which are
extracted on the host, commit at once.

**Host-token gate (M0.5 D2).** A logits processor builds a row's mask on the host from the Seq's committed tokens
(and, for a verify row, the drafts copied back with the step's results), so a constrained Seq is never scheduled
while it has a row in flight or while it is `BLOCKED` (its processor not ready). The engine commits the in-flight
step first whenever it holds a constrained row, so constrained Seqs decode every step and that step's other rows lose
their overlap (D2's A′, chosen by measurement; the variant that left the Seq out of the step was removed). A
manifest-declared per-plugin depth (`max_depth`) was removed unread: the gate comes from the processor's
`open`. Device-side `rewind` runs inside the step's tail graph (the tail rule: `holon.api.decoding`), right after the Sampler/Verifier, so the next step's
device inputs (`DEVICE_LAST`) are already consistent.

### 7.4 CUDA graphs

- Graph units: `launch_forward` and `launch_sample`.
- Capture set = bucketed `n_tokens`/`n_seqs`, capped by a memory budget (plugin-declared shape axes are a
  planned addition).
- v0 implements FULL (decode/verify) and EAGER (prefill); PIECEWISE is v1. A per-plugin graph policy (`full`,
  `piecewise`, `eager`, `host`: the resolver taking the weakest) is planned with PIECEWISE; in v0 a planner whose
  kernel offers no `graph_key` keeps its steps eager (below).
- **v0 (implemented in E6)**: decode-only steps without logprobs are padded to a batch-size bucket (1, 2, 4, 8, 16,
  24, 32, 48, 64, … up to `max_seqs`) and replayed from graphs. A planner whose kernel offers no `graph_key` keeps the
  step eager. Inputs are staged into the static buffers and results copied out around the replay. Padding rows use a
  dedicated slot whose block-table row points at each paged pool's reserved, zeroed null unit, so they read and write
  nothing real. The CUDA allocator uses expandable segments so a long mix of large prefill activations and the graph
  pool does not fragment the budget.
- **As built (v1 graph memory, `docs/dev/v1-graph-mem.md`):** each step replays a forward graph keyed by (bucket,
  row width, each planner's `graph_key`) — inputs, trunk, logits — and a tail graph keyed by that forward's key, the
  sampler's `variant` (its host-side branches: greedy, sampled, filtered) and the drafter sub-steps' keys — masks,
  sampling, verify, rewind, the drafter, the SeqTable write. A tail may read host state its forward left, never
  consume it (`holon.api.decoding`). The start captures every key a step can take: per bucket and width (1 + each k
  the draft policy declares in `ks()`, width 1 only where a step can take k 0), the keys a step's reach gives over
  the context, found by bisection (a planner's key may depend on reach only through its farthest row, and never
  returns to an earlier value: `GraphKeyed`). Serving never captures: a step whose keys the start did not capture runs
  eagerly, counted in `stats()["graph_misses"]`. The memory profile captures the same set and prices what dropping it
  gives back (`platform.held_memory`: the pool and the device memory outside it; what the driver keeps for the next
  captures stays in the free read), on the start's capture stream, warm-ups included, so a library's per-stream
  workspace is made outside the graph pools.
- **As built (v1 first-use JIT, `docs/dev/v1-first-use-jit.md`):** nothing compiles while serving. Before the
  captures, the start runs the eager steps serving can take (`Executor.warm_up`, on a GPU, on the padding slot): each
  token count of Triton's classes and the power-of-two ranges, in one, two and sixteen rows, as a prompt's end does
  (sampled, drafting, masked, publishing in-step; mixed or not), in each reach regime the planners' graph keys show;
  every row count of one-token rows; the head on prompt logprobs' chunks; eager decode and verify steps at every row
  count. It runs in the memory profile, on the minimum pools, so its steps need no activation loan. A start whose
  warm-up compiled nothing leaves a marker in the JIT cache (`holon-warm3`), keyed by the plan, whether the pools'
  budget is given, its code's files, the GPU, torch and the compiler; it keeps the size of the modules the warm-up
  loaded and the steps that first launched or loaded a JIT kernel (by Triton's launch and load hooks,
  `platform.jit_kernels`), the first step among them. A start that finds it replays exactly those steps (`holon:
  kernels warm (cached)`), so every module the full warm-up loaded loads before serving. A plugin may warm variants
  it enumerates itself, on a first eager call inside that window (QSA's `warm_select` on the long-context branch),
  compiling them in parallel (`holon_plugins._warm`), or from its build facts while the weights load (QSA's
  `_score`).
- **CPU work inside a FULL graph** (CPU expert compute, Strata/FreeToken style) uses a one-word handshake per
  layer with a persistent native CPU worker (spike S6): the graph signals REQ, the worker computes on pinned
  memory and answers DONE, the graph waits. **As built (v1 offload):** the handshake is a kernel plugin,
  `kernels.cpu_task` (`cpu_task@1`: signal / wait graph ops and the worker service, fail-open: a failed task or a
  timed-out wait raises an error word the commit checks), not `holon.core.platform`; the core keeps the lifecycle
  only (shared objects shut down after `drain`, S0; the loop pinned by `EngineConfig.loop_core`). It offers two
  implementations chosen per fingerprint class by measurement — a one-thread spin kernel (1.9–2.8 µs per
  handshake on the A5000 server and RTX 4090/5080/5090 desktops; the default) and stream memory operations
  (`cuStreamWriteValue`/`WaitValue`, 6–10 µs under load; for display GPUs with a kernel watchdog, laptops and
  power-sensitive hosts — a resident spinner draws 12–32 W). `cudaLaunchHostFunc` is not used (21–39 µs). The
  CPU worker pool takes one physical core fewer than the host has and the Python loop is pinned to the free core:
  sharing a core with a spinning worker slows the loop 1.4–2.3× on the desktops. Expert inputs
  and outputs are read and written in pinned memory directly (no memcpy nodes, which cost ≈ 14 µs per layer). GPU
  work between signal and wait overlaps the CPU. Contract: stop the worker only after draining in-flight replays
  (or abort, drain, stop); residency-map edits are applied **on the replay stream at a fixed launch** (§6.5) — no
  `quiesce` needed; `quiesce` is for changes not ordered on the stream (host or
  worker state, side-stream VRAM refills, worker restarts). No Python or GIL on this path.
- All dynamic inputs go through static buffers requested at startup with `ctx.static(name, max_shape)`.

### 7.5 Rewindable

```python
class Rewindable(Protocol):
    def rewind(self, ctx: StepCtx, path: Tensor | None = None) -> None   # device, graph-capturable
```

After the verifier has written `SeqTable.n_accept` for a step's verify rows, the core calls `rewind(ctx)` on every
module of the target and every loaded slot object (sampler, verifier, drafter, policy) that defines it, before the
drafter runs. Paged state needs none — it rewinds by length. Recurrent state rolls back by **masked replay** (M0.4
D6): a verify row keeps the state it started from (its final state goes to a sink unit, its inputs to a replay
buffer), and `rewind` reruns the recurrence from it with the update masked to identity past the accepted tokens. Per-
token state copies (`checkpoint_slots`) were dropped: (k + 1) × 147 MiB per sequence for Qwen3.8-27B. An auxiliary
model a drafter runs (§7.6) is rolled back by that drafter, after its own pass. `path` stays `None` until tree
verification (v2).

### 7.6 Sampling and decoding

- **Logits processor** (M0.5, `docs/dev/m05-grammar.md` §3): at most one, opt-in (`--slots logits_processor=…`, recorded
  in the lock's `[engine]`), built with `build(ctx, vocab: VocabView)` (padded vocabulary size, stop set, the weight
  source's tokenizer). It follows the requests it constrains on the host — `open(rid, params, prompt) -> bool` at
  `Engine.add` (a request whose `SamplingParams.ext` names a resource no active plugin provides is rejected),
  `ready(rid)` polled while the request is `BLOCKED` (compiling off the engine thread), `commit(seq, out)` with the
  tokens each step appends (before finishing or streaming; once after `ready` for a resumed request), `close(rid)` —
  writes the masks of a step's constrained rows at launch (`fill(rows: list[MaskRow], buf)`, never raising; a verify
  row's `MaskRow.drafts` are the drafts it checks, copied to the host with the step's results), and applies them on
  the device between the head and the Sampler/Verifier on every path (`apply(logits, mask, rows)`, in the graph).
  The core stages only the constrained rows (a compact `[rows, mask_width]` int32 block and their logits rows, padded
  with an out-of-range index to the graph's row count) through the Uploader and never reads mask bits; the format and
  kernel are the plugin's. Logprobs are of the masked distribution (frontends clamp −∞ to −9999). Its `open`,
  `ready` or `commit` raising `RequestError(kind, message)` ends the request (§7.7).
- The default sampler is a builtin plugin (`std.sampling`, implemented in E3): per-slot parameter tensors set on
  admission; temperature → top-k → top-p over the renormalized remainder → min-p; one counter-based uniform per row,
  a hash of (seed, position), picks the token by inverse CDF, so samples depend on neither batching nor preemption
  and the step needs no generator state (resolution ≈ 1e-7 absolute probability: 24-bit uniform, fp32 CDF). On CUDA
  the CDF and the draw are its own Triton row scan and search (the one Triton in std): torch scans a lone row with a
  timing-dependent fp32 order and two rows or more with a kernel of one CTA a row; a kernel-slot binding would need
  the sampler slot to take a build context (docs/dev/v1-sampling-scan.md). The
  engine gives every sequence a concrete seed (`n > 1` siblings derive
  theirs from the request's), and computes prompt logprobs from the trunk's hidden states in row chunks. Sampler, processors and verifiers declare whether they accept
  vocab-sharded logits or need gathered logits (TP seam, §8).
- **Speculative decoding** (M0.4, `docs/dev/m04-spec.md`) = three roles, all plugins:
  - `DraftPolicy` (`draft_policy` slot): k **per step**, `k(seqs)` from a finite declared set (`ks()`: the widths
    captured as verify graphs); `observe(seq, k, n_draft, n_accept)` after each commit (Strata-style cost models
    later). The slot's plugin object is the policy, or its optional `build(ctx)` returns one configured from the
    deployment's options (`std.spec.fixed_k`: `spec.k`, `spec.fallback`).
  - `Drafter` (`drafter` slot; MTP, DFlash, GPU n-gram; EAGLE-3 and draft models later): built against a
    `TargetView` (the target's shared `embed`/`norm`/`lm_head`, its checkpoint, its model plugin's `draft_head`);
    `admit(slot, history)` at admission; `run(ctx, h)` after **every** step's sample stage with the trunk's output, in
    the step's tail graph (the tail rule: `holon.api.decoding`): it writes its own state for the step's tokens, then `SeqTable.draft_tokens` and `n_draft` for
    the rows that sampled. It may build **auxiliary models** (`BuildCtx.aux_model`: units in a child context whose
    state names, pools, tables and planners live under a namespace, with options of its own — `planner.device_lens`
    for a model that only runs as sub-steps; `StepCtx.view(namespace)` at step time), open its own checkpoint
    (`BuildCtx.weight_source(path)`: the source plugin that recognises it; the plan records its identity under the
    option naming it, not the host path) and run
    **sub-steps** (`StepCtx.substep(q, offset)`: its own rows at positions past the step's, planned at launch with
    per-sub-step buffers and device-length planners). `lookahead(k)` positions past each row are reserved for it. It
    may **tap** the target (`BuildCtx.tap(layer, consume)`: the trunk hands `consume` the residual stream after that
    layer, every step, inside its graph), and a drafter that samples its drafts publishes the laws it drew them from
    (`q_support` = Kq: `SeqTable.draft_q_ids` / `draft_q` [S, k_max, Kq]).
  - `Verifier` (`verifier` slot; exact-match, rejection): replaces the Sampler on verify steps, drawing through it
    (`ctx.sampler`: `distribution`, counter-based `uniform` streams, `logprobs`), and never accepts past a row's
    `n_draft`; `std.spec.rejection` accepts d with min(1, p(d)/q(d)) against the drafter's law q (one-hot at d for
    deterministic drafts) and redraws from max(p − q, 0).
  Several plugins may be installed for each slot: `EngineConfig.slots` (`--slots drafter=… verifier=…`) picks one,
  and locks record the choice in `[engine]`. `Engine.stats()` counts real drafts and verify rows by drafts accepted.
  Every running row of a speculating step is a verify row of the step's width 1 + k (rows with fewer real drafts pad
  with token 0); block tables carry overflow columns at the null unit for positions past `max_model_len`.
- **The SeqTable seam (implemented, M0 acceptance §3.4-5).** With a drafter, every step's positions, lengths and
  page write indices are derived on the device from the SeqTable's `num_computed` (`Executor._prepare`, inside the
  graph for decode); the host writes the starts it knows exactly (prefill chunks, padding rows, requests without an
  uncommitted verify row) through a per-row mask, so a verify row's outcome never has to reach the host before the
  next step is planned. Without one every start is the host's, so they are staged from the host with the step's
  other inputs and the device moves only what it alone holds: the last tokens into the inputs and the SeqTable
  writes (v1 step 3d). Verify rows read their drafts from `SeqTable.draft_tokens`; the verifier returns the tokens and
  `n_accept`; the sample stage writes `last_token`, `num_computed = start + 1 + n_accept` and `n_accept`; rewind and
  the drafter follow. Commit appends the accepted tokens (stopping at a stop token or length) and makes the host
  length exact again. Requests with an uncommitted verify row skip steps whose decode kernel plans from host lengths
  (`Planner.needs_host_lens`).

### 7.7 Control plane and errors

- `abort(rid)` (frontend → loop; frees at next commit — safe under overlap), `pause/drain`, `resume`,
  `flush_prefix` (v0). `update_weights(name → tensor)` (in-place through the kernels' `prepare` into existing QTensor storage;
  bumps `weight_version`) is specified now because it fixes the namespace design, but implemented in v1 (RL weight
  sync, LoRA merges).
- Per-request error isolation (M0.5): `RequestError(kind, message)` from the logits processor (`open`, `ready`,
  `commit`) ends every sequence of its request (`finish_reason` "error", `TokenDelta.kind`: "client" — the request
  is wrong, "busy" — the server cannot take it now, "engine" — it failed while generating); a plain `ValueError`
  from `Engine.add` is kind "client". Frontends map "client" to 400, "busy" to 503, anything else to a 5xx (or
  `finish_reason` "error" once streaming). Other exceptions in a step still end the engine.
- Step-level exception or device fault → engine exits non-zero; the supervisor restarts it **on the same lock**.
  **Crash attribution first:** in-flight requests are resubmitted from committed tokens, rate-limited; a request
  implicated in two crashes is quarantined (`FINISHED(error)`). Only repeated crashes without a poison request lead
  to rollback to the previous lock. Restart time (weights, graph capture, JIT caches) is measured and has an SLO
  set in M0.
- Sampling API coverage in v0 includes `n > 1` (siblings share the prompt by prefix adoption, §6.3; `StateKind.fork` is planned and returns as a minor
  ABI addition), output logprobs/top-k logprobs and **prompt
  logprobs** (the judge's teacher-forced re-scoring also uses them).

**Implemented (M0).** The v0 supervisor is `holon.core.supervisor` (the core owns the engine lifecycle; the
`supervisor/` package keeps the optional layer of §10). It is the frontends' `EngineClient` (`holon serve
--supervised`, the default). Health: the IPC client notices a dead process (the engine also sends `failed` when a step
raises), and a periodic `stats` ping with a timeout catches a hung one. After a crash the engine restarts on the same
config and every in-flight request is resubmitted from its committed tokens — each unfinished sequence as prompt +
tokens streamed, marked as output (`EngineRequest.resume_output`: they count towards `max_tokens`, and a logits
processor replays them), its own seed (`sequence_seed`); since sampling is a pure function of (seed, position), the
stream continues without duplicate or missing tokens. An "error" delta on one of a request's engine requests aborts
the others. Attribution: each crash strikes the requests in flight; a request with `poison_crashes` (2) strikes that
is the only such request in a crash, with other requests completed since its first strike, is quarantined, and the
crashes it was in no longer count against the config. Several repeat suspects go on probation (rerun one at a time
beside other requests) so a later crash isolates the culprit. Resubmission is bounded per request rather than by
restarts per minute (a restart takes seconds, so such a rate would rarely trigger): a request that has lived through
`max_crashes` (5) crashes, in flight or waiting, fails with an error. Every crash no quarantine explains is charged to
the config: `rollback_crashes` (4) charges, or as many failed starts in a row, roll back to the previous entry of the
config history. On the oldest entry the engine keeps restarting; the supervisor gives up (and `serve` exits) only when
the engine cannot start. Strikes and charges are forgotten after `stable_s` (60 s) of engine uptime without a crash —
uptime, not wall time, so slow restarts or hang timeouts do not make repeated crashes look unrelated. The history is a
plain list of `EngineConfig`s, oldest first — the seam where the lock registry (§4.4) plugs in. Limits of v0
attribution: a poison request alone on an idle server cannot be told from a broken config (it fails by `max_crashes`,
and its crashes count toward rollback); two poison requests submitted together can be probed before any survivor
exists and charge enough crashes to roll back (rollback is permanent until restart); a crash caused by a fresh request
while a suspect is on probation is blamed on the suspect; one long probe holds the other suspects back until it
finishes, and several poison requests probed first can push innocent suspects past `max_crashes`; a config that
crashes only after `stable_s` of uptime is treated as flaky and never rolls back.
Measured (`bench/restart.py`, Qwen3-0.6B, rtx-a5000, overlap + CUDA graphs, 5 kills): restart (process launch →
ready) 6.6–7.1 s (median 6.75 s), of which ~1.3 s imports and ~5.5 s engine init (weights, pool sizing, 27 graph captures); the
stall a client sees is 7.6–8.1 s (≤ 1 s detection, teardown, restart); the continued greedy stream equals the
uninterrupted one. **SLO (M0):** restart ≤ 10 s and client-visible stall ≤ 12 s for Qwen3-0.6B on every maintained
class, re-measured with each class's tuned lock; larger models add their weight-load time, measured and recorded
the same way before an SLO is set for them.

### 7.8 Frontend

Separate process. One frontend package serves the API dialects (M0.5 D7: OpenAI chat/completions, OpenAI Responses,
Anthropic Messages as routers of one app over one pipeline: normalize → render → generate → reasoning/tool parse →
typed events), using the model plugin's `FrontendBundle`: tokenizer, chat template, and the formats its template
writes reasoning and tool calls in (`reasoning_format`, `tool_format`, versioned names such as "hermes@1"); the
frontend implements each named format once — its streaming parser (typed events: `Text`, `Reasoning`,
`ToolCallStart`, `ToolArgsDelta`, `ToolCallEnd`) and its constraint builder (a plain-dict resource in
`SamplingParams.ext` that the logits processor's plugin declares and translates). The frontend plugin gets the
deployment's plugin options and reads its own namespace (e.g. `http.drop_billing_header`; `http.model_name`, the served
id, by default the checkpoint name's last segment); once it listens it prints how to reach it, Claude Code's environment
included (release design §14.6). Stop strings are matched in
the frontend and trigger `abort`; stop tokens are checked at the engine's commit.

The frontend↔engine protocol is a **language-neutral schema** (token ids, sampling params, deltas, logprobs;
msgspec structs from which a protobuf/IDL file is generated and checked in CI), so the frontend can later be replaced by a native (e.g. Rust)
implementation without touching the engine — as vLLM (`vllm/rust`) and SGLang (`rust/`) are doing. Frontend
plugins (API dialects, parsers) would then move to compiled or declarative form; until that trigger (§12), the
frontend stays Python.

### 7.9 Telemetry

Planned (not in ABI 1.0): `Event` records emitted per step to a ring buffer (shared memory to the supervisor) and
optionally to exporters (Prometheus/OTel plugins, an `exporter` slot):

```
{plan_id, step, ts, phase_us{schedule,transform,forward,fill,sample,commit},
 batch{n_seqs,n_tokens,shape_key}, ledger{pool: used/cap}, prefix{hits,misses,tokens_saved},
 spec{proposed,accepted}, plugin_counters{ns: {...}}}
```

Slot objects (sampler, verifier, drafter, draft policy, logits processor) may count what they do: an optional
`stats()` whose counters `Engine.stats()` reports as `<plugin name>.<key>` beside the core's (M0.5); a shared object
(`BuildCtx.shared`) with the same `stats()`, as `<its key>.<key>`.

In v0, `/metrics` reports the engine's, the slot objects' and the shared objects' counters. Phase timings, when measured by the core
with CUDA events, serve **diagnosis and agent guidance**. Verdicts and canaries
never rely on them, because candidate code may share the engine process: the judge measures performance
client-side and checks outputs by teacher-forced re-scoring out of process (§10.3, §10.4).

### 7.10 Determinism and snapshots

Two acceptance modes are used in v0 (plan and judge):

| Mode | How | Meaning |
|---|---|---|
| **run-identical** | production Plan replaying the model's **snapshot trace**: a fixed multi-Seq, teacher-forced trace with fixed arrival order and batch composition that covers every captured graph bucket, chunked prefill, depth 1, a prefix hit, `n > 1`, prompt logprobs and — where the deployment enables them — spec decoding and grammar; sampling seeded per (Seq, position); adaptive policies frozen unless their consumer is placement-invariant (v1's expert offload under F5a: adaptive placement runs in the snapshot, §6.5); changed-line coverage recorded | byte-identical output run to run. Used for model isolation ("goldens unchanged") and for auto-advance in propagation (§4.6) |
| **bounded** | production Plan | within judge L2 budgets |

- run-identical needs kernels that are deterministic **run to run** (no split-K or atomic accumulation in pinned
  configs; verified by the spikes and judge L1), not batch-invariant ones. Sites whose production kernel is not
  deterministic are recorded as `uncovered` in the lock; a change touching them can never auto-advance.
- Comparisons that change batch shape, chunking or path — prefix cache on/off, depth 0 vs 1, spec vs non-spec,
  graph replay vs eager (padding changes tile selection; FlashInfer splits KV differently in graph mode) — are
  **bounded**. Spec decoding additionally checks greedy self-consistency: every accepted token equals the argmax of
  the target logits computed in that verify step.
- The bounded check for prefix cache on/off and depth 1 vs 0 (`python -m holon_judge bounded`, v0): every
  configuration runs a multi-turn trace (sessions sharing a system prompt, each turn resending the history) twice —
  greedy without logprobs on its production path (graphs, depth 1), and with logprobs — and a reference engine
  (prefix cache off, depth 0, eager) re-scores the generated tokens teacher-forced. The first run is judged by
  argmax agreement (overall and at confident positions), the second by the paired KL(reference ‖ configuration) at
  the same positions, as in L2. The floor is the baseline configuration (prefix off, depth 0) measured the same way
  — two bf16 paths disagree at near-ties whatever the change, so the L2 floor does not transfer — and the margins
  are L2's (`TOP1_DELTA`, `KL_FACTOR`) or 2.5 standard errors of a difference between two runs like the floor
  (sessions as clusters), whichever is larger. Planted bugs (`holon_judge.planted`: a prefix hit claiming one token
  too many, a wrong adopted block, a stale device token at depth 1, also at ~1% of steps) must fail exactly the
  configurations using their path; that is tested on CPU and calibrated on Qwen3-8B. Graph replay with logprobs is
  not covered (logprob steps run eagerly): graph replay vs eager is its own comparison.
- **Deferred:** a batch-invariant "deterministic Plan" (det-identical comparisons across batch shapes, vLLM
  `batch_invariant`-style kernels). It is added only if a concrete validation need appears.

---

## 8. Platform and datacenter extensibility (D1)

v0 runs one GPU, but the core keeps these seams so datacenter features are plugins:

| Feature | Seam in core (v0) | Plugin (later) |
|---|---|---|
| Tensor parallel | Built in v0: the Plan is serializable. Planned (each returns as a minor ABI addition): `ParamSpec` sharding semantics; collectives as registered Ops (`allreduce`, `allgather`); an SPMD engine path (v0 runs one process, one rank); a `launcher` slot (single) that starts ranks; sampler / processors declaring sharded-vs-gathered logits | `tp.nccl` collective kernels; TP-aware linear layouts; `launcher.torchrun`/`launcher.ray` |
| Expert parallel | MoE is a coarse Op owning routing/dispatch | `moe.ep_dispatch` (DeepEP-style) |
| Pipeline parallel | Planned: `inflight_depth = N` (v0 has depth 0 or 1, `overlap`) | `pp.stage_split` |
| DP-attention | a `plan_transform` slot (planned) with a collective hook in the schedule region | `dp_attention.pad` |
| PD disaggregation | `BLOCKED`; async store import/export and per-layer events (planned: minor ABI additions) | connector (planned slot) + a schedule-policy role |
| Multi-device memory | Ledger per device; a Pool carrying its device (planned: a minor ABI addition) | — |
| Other platforms | `holon.core.platform` (~15 functions); lint bans `torch.cuda` elsewhere | a `platform` slot (planned): `platform.rocm`, `platform.cpu` |

The dev machine has 8× RTX A5000; v1 includes a **TP=2 milestone** to prove the seam. Its core side — the `launcher`
slot, collectives as registered ops, sharded-vs-gathered logits — is planned and returns as minor ABI additions; the
milestone measures how small the core diff is.

---

## 9. Feature → plugin map

| Feature | Plugins | Core seams used |
|---|---|---|
| KV and checkpoint offload (RAM/SSD) | milestone K (`docs/dev/v1-kv-tiers.md`): `std.state_tier` (slot `tier`) with SSD `Level`s; `evict.root_pin` (slot `eviction_policy`); checkpoint policies of `std.state.recurrent` | KS1–KS5 (ABI 1.4): residency in the PrefixIndex, promotion and load gating, stores and staging payloads, the tier's attach and identity, the victim policy; S1 step hooks, S2 host pools |
| KVMem-style bounded window | `windowed_retrieval` StateKind, HostPlannedResolver, re-RoPE prepare kernel | StateKind emits positions; namespace |
| Expert cache / offload (v1, milestone X) | `std.moe.offload@1` over `std.tiered` (DeviceResolver, pinned RAM and `O_DIRECT` SSD tiers); placement policies (`placement.*`), tiers (`tiers.*`), route transforms (`transforms.*`, `approx`); `kernels.expert_io` (resolve, gather, prefetch), `kernels.cpu_task` and `kernels.ggml_cpu` (CPU miss compute) | S0 shared objects, S1 step hooks, S2 host pools and async MemOps, S3 fill pools, S4 weight extents, S5 CPU facts (ABI 1.2), row kinds (1.3); planned: VMM resize (X's second wave) |
| Hyper-connection streams, sparse (QSA) attention, PLE (v1, milestone FN) | `models.qwen4_exp`; `std.hyper`, `std.mixers.qsa`, `std.spec.mtp_head`, `drafters.mtp`; `kernels.hc_triton`, `kernels.qsa_triton`, `kernels.ple_triton`; the offload store's step-peak loan | C1–C3 (ABI 1.5): `ModelSpec.residual`, block-declared state, `unit_class`; `ActivationLender` |
| Quant formats | weight-source dialect, scheme, layout, kernels (`prepare`) | kernel registry, per-slice `adopt_weights` |
| Linear attention (GDN, KDA, Mamba2) | mixer + `Slot` state (`draft_slots`), page-boundary checkpoints (in v0 the recurrent state kind's options; checkpoint policy and codec slots planned) | fixed-point prefix hits, device Rewindable |
| DeepSeek sparse attention / V4 compressed KV | `dsa_mla` mixer: MLA `Paged` + indexer `Paged(page_group)` + compressed `Paged(tokens_per_unit)` | `page_group`, `tokens_per_unit`, `alignment` |
| Speculative decoding | drafter, draft policy, verifier | taps, shared modules, Rewindable, verify graphs, sub-steps, aux models |
| Structured output / tool calls | xgrammar logits processor (host matcher rolled back after each draft probe), frontend parsers and constraint builders by the bundle's formats | logits-processor lifecycle, host-token gate, drafts on the host, `RequestError`, `resume_output`, masks staged through the Uploader on every sampling path |
| LoRA (v1) | adapter op context, a shape axis (planned) | namespace, ops read `Batch.dev` |
| VLM (v1) | encoder plugin (a planned slot), content-hash encoder cache | `position_fn` (planned), `SamplingParams.ext` annotations |

Detailed walk-throughs (DeepSeek-V4-class on 16 GB, Qwen3.8-Flash-Next hybrid, new mixer type X) were worked
through during the design reviews.

---

## 10. Optional self-improvement layer (D5)

**Status:** not part of v0, and nothing else depends on it. The engine ships best-known, human-tuned defaults
(§4.4). v0 builds the judge harness (L0–L2, L4) for our own development and CI; this layer reuses it and is added
after the core feature milestones (plan §10), for capable agents and explicit user intent.

### 10.1 Actors

- **Agent** — a capable agent the user chooses to involve: an external coding agent, or a strong model served by
  Holon itself. Untrusted. Writes code only inside `workspace/`.
- **Supervisor** — trusted; serves the improve API, records promotions as lock commits, restarts and rolls back.
- **Sandbox engine** — runs candidate Plans (possibly with agent code) in a restricted sandbox (§10.6).
- **Judge** — trusted, out of process, drives engines only as a client.

### 10.2 Improve API (MCP + HTTP, served by the supervisor, localhost-only, token-authenticated)

| Tool | Purpose |
|---|---|
| `telemetry.query(window, fields)` | Event aggregates for the live Plan (diagnostic) |
| `plan.describe()` / `site.explain(site)` | Which plugin/kernel is bound where, and why |
| `plugins.list(slot)` / `plugin.source(name)` | Read manifests and sources |
| `traces.list()` | List **dev** traces (holdout is never listed or readable) |
| `tunables.get(site)` / `tune.submit(site, space?)` | Tunable search inside the declared space |
| `variant.fork(plugin, new_name)` | Create a variant in `workspace/` (copy-on-fork; sets `variant_of`, `implements`) |
| `variant.test(name, tiers)` | Cheap correctness iteration in the sandbox; no promotion |
| `variant.submit(name)` / `job.status` / `job.cancel` / `evidence.get` | Full judging and its results |
| `registry.status()` / `registry.rollback(model)` | Inspect promotions; roll back to the previous lock (never force-promote) |
| `proposal.open(title, diff, rationale)` | Human-review proposal for out-of-scope changes (§10.5) |

First version: `telemetry.query`, `plan.describe`, `variant.fork`, `variant.test`, `variant.submit`, `job.status`,
`registry.rollback`. The token is issued to the agent harness, not to ordinary API clients. Rollback never depends
on the agent: the supervisor reverts on its own (§10.4).

### 10.3 Judge tiers and numerics classes

| Tier | Check | Pass rule |
|---|---|---|
| L0 op oracle | vs the unit's `reference.py` / `dequant_ref` on the Plan's real shapes + fuzzed edges | budget = f(dtype, reduction length), held in the judge |
| L0-dist | samplers, verifiers, logits processors: fixed logits, ~10⁶ draws vs the reference sampler | TV distance / χ² bound |
| L1 contract | slot conformance, ledger leaks/accounting, graph-capture safety, declared props verified (run-to-run determinism, depth tolerance) | pass/fail |
| L1.5 state invariants | chunked vs one-shot prefill; prefix-hit resume vs recompute; verify+commit(k) vs k decode steps; graph replay vs eager | bounded (§7.10); spec greedy self-consistency exact |
| L2 model golden | teacher-forced top-20 logprobs vs an HF fp32 CPU recording (pinned thread count) on the frozen prompt set v1 (chat, code, long-context recall, agent/tool transcripts; spike S5) | floor = HF in the model's activation dtype vs fp32. Pass: KL p99 ≤ 2× floor (the discriminating metric), KL p50 ≤ 2× floor, top-1 agreement ≥ floor − 0.25 points, \|ΔPPL\| ≤ \|floor\| + 0.25%. δ is re-checked on the first real-engine run. Bugs below bf16 noise are L0's job. Quantized models: golden from dequantized weights; floor calibrated per quant type |
| Snapshot | the model's snapshot trace (§7.10) | run-identical (isolation, auto-advance) |
| L4 perf | judge-side client measurements (TTFT, TPOT, throughput, peak memory) on a trace portfolio incl. mixed agent traffic, production Plan, interleaved ABAB, N ≥ 5, bootstrap CI; outputs checked by teacher-forced re-scoring against the reference Plan | per trace: CI lower bound of perf ratio ≥ 1 − ε; target gain CI excludes 0; re-scored KL/top-1 within L2 budgets; greedy tokens equal the candidate's own argmax |
| L4-confirm | one fresh run on **holdout** traces after a dev-trace pass | same rule |

- Numerics classes: `policy` — run-identical vs its parent on the snapshot trace only if it leaves batch composition
  and execution paths unchanged (e.g. eviction or placement on traces without memory pressure, with a
  placement-invariant consumer); scheduler, draft and cache-admission policies change batch composition or paths
  and are judged bounded + L4 re-scoring; `exact` (claims run-identical vs its reference path), `bounded`,
  `approx` (human gate). **The judge chooses tests and budgets**; plugin-shipped tests are additional only.
- **Oracle provenance:** oracles are the `reference.py` blobs at reviewed commits named by `sem` (§4.6), never the
  candidate's. **Closure-diff classification** of a submission, site by site: recipe hash changed, or a site's
  `implements` `sem` differs from the parent binding's `sem` at that same site, or any `model` slot binding,
  `build`/`weights` override, or multi-site composite → model change (human); toolchain change → human; otherwise
  §10.5. Every other model's lock must be byte-unchanged.
- Holdout traces exclude anything generated by the agent.

### 10.4 Episode lifecycle

1. The agent reads telemetry and sources; tunes declared tunables first.
2. If tuning plateaus: `variant.fork` → edit in `workspace/` → `variant.test` → `variant.submit`.
3. Evaluation runs in the sandbox engine on a **spare GPU of the same fingerprint class** (first version). On
   single-GPU hosts only host-side policies and live tunables are in scope. In-process A/B and drain-window
   evaluation are deferred.
4. Pass → the supervisor commits the variant and a new lock to its branch (§4.4) and restarts the live engine on it
   → **canary**: golden smoke test, crash-loop detection, and **sampled live re-scoring** — the judge re-scores a
   sample of live outputs with teacher forcing, out of process. This is the check that does not depend on the
   variant being unaware it is judged. (A bucketed TTFT/TPOT canary is added later.)
5. Canary failure or crash loop (after poison-request attribution, §7.7) → restart on the previous lock, variant
   quarantined for this fingerprint class. No agent action needed.
6. One promotion at a time per model.

### 10.5 Scope of autonomy

| Change | Agent may auto-promote? |
|---|---|
| Tunable values within declared ranges | yes |
| New variant of a `policy` plugin (scheduler, cache, placement, draft policy) | yes — run-identical vs parent where batch composition and paths are unchanged, else bounded + L4 re-scoring (§10.3) |
| New kernel variant for an existing Op at a site whose `sem` it implements (incl. model-specific `fast/` kernels, §5.7 level 2) | yes — bounded |
| New plugin added to an existing engine-side slot | only drafter / exporter / connector / checkpoint_policy, if `numerics ≠ approx`, slot ABI unchanged, no new dependency |
| New plugin added to an output-affecting slot (logits_processor, plan_transform, …) | proposal (human) |
| Multi-site composites (§5.7 level 3), model-owned `build`/`weights` (level 5), `model` slot bindings | proposal (human) |
| Model plugin changes that alter goldens; new tap points | proposal (human) |
| Core, judge, std units, `approx` numerics, new third-party dependencies | proposal (human) |
| Frontend-side plugins (API dialects, tokenizer/template bundles, parsers) | proposal (human) |

Limits: per-variant diff-size budget, promotions per model per day capped.

### 10.6 Trust enforcement

Static rules (import contracts, no core-internal imports) are hygiene, not security, and hiding the determinism
setting from plugins is not a control either — a variant can infer it is being judged. The controls are process
and OS boundaries plus judge-owned oracles and sampled live re-scoring (§10.4).

First version:

| Boundary | Can write | Can read | Network |
|---|---|---|---|
| Agent harness | `workspace/` only | repo (read-only), dev traces, evidence summaries | the frontend's and improve API's localhost ports |
| Sandbox container (sandbox engine) | per-run scratch (tmpfs, discarded) | repo + `workspace/` variant (read-only), weights, pre-built JIT caches | none (own network namespace; IPC to the judge only) |
| Live engine (runs promoted agent code) | per-run scratch only | repo + promoted commit (read-only), weights, pre-built JIT caches; **not** holdout, locks or evidence | serving IPC to the frontend only |
| Trusted host processes (supervisor, judge, frontend) | locks/branch, evidence | everything | localhost |

- Yama `ptrace_scope ≥ 2`; the holdout store is readable only by the judge.
- Later: a per-instance network namespace for each engine process, and a separate identity per promoted variant
  if several run concurrently.

---

## 11. Repository layout

```
holon/           (repository root)
  core/            holon/{api,core}/          # ≤ 6k LOC
  std/             ops/ blocks/ ffn/(swiglu, moe_topk) mixers_gqa/ state_paged_kv/ tiered/ sampling/
  plugins/         models/<m>/{recipe.py, fast/, bundle/}  for qwen3, qwen3_moe, qwen3_5, qwen3_8
                   mixers/{gdn}/  state/{ssm_checkpoint}/
                   kernels/{flashinfer,fla_gdn,ggml_cuda}/  weight_sources/{safetensors,gguf}/
                   frontends/{http}/  policies/  drafters/  verifiers/  grammar/
  plans/           <model_id>/<class>/<n>.lock     # lock history per (model, fingerprint class) (§4.4)
  judge/           holon_judge/  goldens/  snapshots/  traces/dev/   # holdout stored outside the repo (judge only)
                   accuracy scripts (consistency, cover, exact, tasks/)
  tools/           holon_tools/                    # impact, propagate, tune (lock history tooling)
  supervisor/      holon_supervisor/
  bench/           trace replay, baselines (separate pinned venvs), perf scripts
  workspace/       (gitignored) agent variants — optional layer
  local/           (gitignored) experiments, one-off spikes, scratch records
  docs/            dev/ (development records), dev/evidence/ (records the docs cite), dev/spikes/ (spikes they cite)
```

---

## 12. Risks

| Risk | Mitigation / deciding experiment |
|---|---|
| Python per-step overhead at large batch | overlap (depth 1) hides CPU work shorter than the GPU step; M0 measures CPU time per step at B=256 vs nano-vllm; if worse, move per-token input prep to GPU kernels (vLLM Model Runner V2 style) |
| Control-plane CPU still a bottleneck after GPU-side input prep (CPU step > ~50% of GPU step at target batch) | replace the profiled hot structure (PrefixIndex, allocator, per-request scheduling) with a Rust/PyO3 module behind its existing interface (§3); plugin API stays Python |
| Frontend bottleneck (tokenization/streaming under many connections) or multi-instance routing needed | native (Rust) frontend/router over the language-neutral IPC schema (§7.8), following vLLM/SGLang |
| Shared-change sweep cost / approval churn | auto-advance on byte-identical snapshot traces (§4.6); async propagation when the sweep exceeds 30 min or approvals exceed 1/day |
| Models stuck on explicit old-version copies | visible in diffs; holdback tracking added at the §4.6 trigger |
| Overlap + speculative decoding need exact lengths on the host | device-authoritative SeqTable + `prepare_device` + `needs_host_lens` gating (§7.1, §7.3) — built in M0 |
| CPU work inside graphs too slow (host functions) | stream-memop handshake with a persistent native worker (§7.4); spike S6 in M0 |
| Abstractions too generic → slow | composites + direct bound callables; FULL graphs on decode; perf gate vs mini-sglang |
| Wrong core abstraction discovered late | each v0 milestone is chosen to stress one seam (plan §2); seam-breaking discoveries are fixed while v0 is pre-1.0 |
| Borrowed kernels violate contract | adoption rule §5.6; write our own Triton fallback |
| Agent reward hacking / self-harm (optional layer) | §10.5 scope, §10.6 sandbox, judge-owned oracles, client-side measurement, holdout confirm, sampled live re-scoring, supervisor-owned rollback |
| Dev GPUs (A5000, sm_86, 16-channel server host) misrepresent consumer GPUs | perf/tunable evidence only from real consumer desktops: RTX 5080/5090 (sm_120), 4090 (sm_89); A5000 for development and functional tests |
| GGUF kernel performance lags llama.cpp | borrowed ggml kernels measured against llama.cpp on the same card and quant from M0.1; types that lag get our own Triton kernels (kill/pivot criterion, plan §9) |
| sm_86 lacks FP8/FP4 tensor cores | not a v0 issue (GGUF kernels run on all classes); v1 FP8 uses W8A16 on sm_86 and native FP8 on sm_89/sm_120 |
| Determinism claims unachievable with borrowed kernels | §7.10: only run-to-run determinism is required (no batch invariance); non-deterministic sites recorded as `uncovered` |
| Poison requests trigger restart loops and wrong rollbacks | crash attribution before rollback, request quarantine, restart SLO (§7.7) |
| Kernel breakage on sm_86 / torch 2.11 / Triton 3.6 | M0 spikes: standalone GGUF kernel build (S2), vendored vLLM GDN ops, FlashInfer JIT pre-build |
| Golden recording does not fit one GPU | record on CPU fp32 or across GPUs; quantized models via `dequant_ref` into the dense HF class |
