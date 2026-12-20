# Holon — Implementation plan

Status: rev 3 (after an adversarial review) · Date: 2026-10-06 ·
Companion to [design.md](design.md)

---

## 1. Environment and hardware

| Role | Hardware | Use |
|---|---|---|
| Development | RTX A5000 24 GB GPUs (**sm_86**); CUDA 13.0, Python 3.12, torch 2.11.0+cu130, Triton 3.6, uv | coding, functional tests, golden recording (CPU fp32 fits in RAM) |
| Consumer evidence | consumer desktop machines (1 GPU each): **RTX 5080 16 GB** and **RTX 5090 32 GB** (sm_120), **RTX 4090 24 GB** (sm_89), RTX 3090 (sm_86) | all performance numbers, tuned defaults per fingerprint class, consumer memory-fit checks |
| Blackwell dev (optional) | workstation with RTX PRO 6000 Blackwell Max-Q 96 GB (sm_120) | sm_120 kernel development and debugging (S1–S3 on Blackwell), large-memory work (GPU golden recording, large models), NVFP4 later; not a consumer-performance proxy |
| Datacenter (later) | H100/H200, GB200/GB300 | v2 datacenter path (TP/EP/PD, NVFP4) |

**Working method:** on a shared test machine, start one persistent container and run builds, tests and benchmarks
inside it repeatedly rather than as many short batch jobs. The A5000 host (16 memory channels, server CPUs) is not a
faithful consumer proxy — CPU-side and PCIe-bound tunables are only measured on consumer desktops.

**Quantization priority (D9):** for consumer and edge GPUs the formats that matter are llama.cpp's GGUF sub-4-bit
types (k-quants Q2_K–Q6_K, i-quants IQ1–IQ4, e.g. `unsloth/Qwen3.8-27B-GGUF`); they are v0. HF-ecosystem formats
(GPTQ/AWQ INT4) follow in v1. FP8, NVFP4 and MXFP4 checkpoints (dense and MoE) have their own milestone, M0.6,
developed on Blackwell (RTX PRO 6000, sm_120: native FP8 and FP4 tensor cores) with FP8 also on sm_89.

Runtime dependencies (v0; declared per distribution, pinned in `uv.lock`, release design D1): the core: `torch`
(2.11, CUDA 13), `numpy`, `msgspec`, `pyzmq`; std: `gguf` (the GGUF reader), `safetensors`, `huggingface-hub` (hub
references), **`transformers`** (tokenizers and chat templates, the GGUF tokenizer included; a released version,
5.6.2); plugins: `flashinfer-python` (JIT modules prebuilt by `holon prebuild`), `triton`, `xgrammar`,
`fastapi` / `uvicorn`, `transformers`. Vendored, as our own plugins: GDN ops from vLLM's
`third_party/flash_linear_attention` (subset, Apache-2.0 / MIT, `vllm.*` imports stripped; **not** pip `fla-core`)
and llama.cpp's ggml CUDA kernels (dequant, mmvq, mmq, MoE; MIT, built as our own Torch extension). Judge and tests
only (the `dev` group): `accelerate`, `pandas` / `pyarrow`, `compressed-tensors`, `scipy`, `jsonschema`, `pytest`;
golden recording runs transformers in an environment **without** fla. Baselines in separate pinned environments
under `bench/` (`bench/README.md`): llama.cpp (`llama-bench`, `llama-server`), SGLang and FreeToken for the release
suite; mini-sglang and nano-vllm (bf16 paths) from M0.

**Implementation policy (D6):** references are studied, not copied. Each work item names what it learns from;
the code is our own plugin-native implementation. Only kernels may be borrowed, under design §5.6.

## 2. Milestone ladder (v0)

| Milestone | Model | Seam proven | Key plugins added |
|---|---|---|---|
| M0 | Qwen3-8B bf16 | core end to end: overlap, graphs, prefix cache, device SeqTable, MemOps/quiesce, locks, snapshots, judge L0–L2 | qwen3, gqa, paged_kv, flashinfer attn, std ops, sampler, FCFS, openai frontend |
| M0.1 | Qwen3-8B GGUF (Q8_0, Q4_K_M, IQ4_XS, IQ3_XXS) | quant pipeline: GGUF weight source, ggml dialect, borrowed ggml kernels chosen per class; first 16 GB consumer data point (RTX 5080) | gguf weight source, ggml dialect, ggml_cuda kernels |
| M0.2 | Qwen3-30B-A3B GGUF (UD-IQ3_XXS 12.0 GiB, Q4_K_M; UD-Q3_K_XL optional) + bf16 HF (correctness, RTX PRO 6000) | model isolation; format-general MoE unit and ops; a 30B MoE on a 16 GB card | qwen3_moe recipe, std.moe, GGUF MoE kernels, stacked loading, a Triton grouped GEMM |
| M0.3 | Qwen3.8-27B: GGUF (UD-IQ3_S 11.2 GiB on 16 GB, UD-Q4_K_M) + bf16 HF (correctness, RTX PRO 6000) | heterogeneous state, publish/adopt MemOps, checkpoint prefix reuse, quantized KV cache (q8_0 ours, fp8 FlashInfer) | qwen3_5 recipe, gdn mixer + kernels, recurrent state kind, checkpoint policies, quantized-KV layouts |
| M0.4 | Qwen3.5 / Qwen3.8 (built-in MTP, DFlash2 draft) + Qwen3-8B | spec decoding at depth 1 on the device SeqTable; taps, auxiliary layers, Rewindable incl. GDN replay; verify graphs | mtp, dflash and gpu n-gram drafters, greedy + rejection verifiers, fixed-k policy (`docs/dev/m04-spec.md`) |
| M0.5 | Qwen3-8B, Qwen3.8-27B | logits-processor lifecycle, host-token depth gate, drafts to the host, per-request errors, resume (`docs/dev/m05-grammar.md` §3; the forward/sample split only if measured necessary) | xgrammar processor, parsers, one HTTP frontend with OpenAI, Anthropic and Responses routers |
| M0.6 | Qwen3-8B / Qwen3-30B-A3B in FP8 (block-scaled), NVFP4 and MXFP4 | low-precision HF checkpoints, dense and MoE: weight-source dialects over `QTensor` parts, `qlinear` / `linear_experts` providers, judge tiers per format; RTX PRO 6000 (sm_120), FP8 also on sm_89 | fp8 / nvfp4 / mxfp4 dialects and kernels |
| M0.7 | Qwen3-8B, Qwen3.8-27B GGUF | fused glue (q/k-norm + RoPE + KV store, bf16 KV store, mmq bf16 output, GDN rewind glue, gate/up + SwiGLU), the mmvq/mmq crossover per class, mixed prefill/decode steps without speculation, and a megakernel experiment gated on speed of light (design §5.7; `docs/dev/m07-perf.md`) | fused kernels in std and the ggml plugin; an engine budget for mixed steps |
| Release | every v0 model | packaging, quickstart, rtx-5090 / rtx-3090 locks, an agent demo; the benchmark suite (decode, prefill, agent trace vs llama.cpp, FreeToken and SGLang where each runs) on the release classes | — |

Order (user, 2026-10-13): M0.4 → M0.5 (whole: its grammar seam builds on verify); M0.6 runs in parallel, in its own
worktree; then M0.7 and the release, which needs the benchmark suite first.

**M0.6 status (2026-10-14): Gate A met** (`docs/dev/m06-lowp.md` §8; panel-clean at its close). FP4 (NVFP4, MXFP4) HF and
GGUF checkpoints load through `qlinear@2` / `linear_experts@2` at W4A8 by default. Tier A, Tier B and the plants pass
as recorded. Bars run 0.99–1.05× of llama-bench on the same bytes. Four new locks (rtx-5080 8B NVFP4; rtx-4090 8B and 30B NVFP4,
MXFP4_MOE GGUF), with every existing snapshot byte-identical. W4A4 (`quant.act = a4`) stays opt-in: its pre-registered default rule is
not met (KL p99 42–145× the W4A8 floor's, for ≈ 2.1× prefill speed), and acceptance 7 is met with a recorded deviation.
Gate B (FP8 on `kernels.triton_fp8`) is off the v0 critical path (release design §9); M0.7 starts on Gate A. **Gate B met** (2026-10-15): its FP8 locks
(acceptance 15) came with M0.7's closing propagation (§8a.1).

Expert caching/offload, KV offload, VMM and the optional self-improvement layer follow in v1 (§10); the M0 seams they
build on and the additive core seams they still need are listed in design D8.

**Acceptance vocabulary** (design §7.10): **run-identical** = byte-identical run to run on the model's snapshot
trace (fixed multi-Seq composition covering all graph buckets, chunked prefill, depth 1); **bounded** = within judge
L2 budgets. Every criterion names its mode.

**Memory fit** is computed: weights + KV bytes/token × tokens + recurrent state × Seqs + ~1.5 GiB overhead.

| Model | Weights | KV / token | A5000 / 4090 (24 GB) | RTX 5090 (32 GB) | RTX 5080 (16 GB) |
|---|---|---|---|---|---|
| Qwen3-8B bf16 | 15.26 GiB | 144 KiB | 32K tokens ≈ 21.3 GiB ✓ | ✓ (more KV) | ✗ |
| Qwen3-8B GGUF Q4_K_M | 4.7 GiB | 144 KiB | ✓ | ✓ | 64K ≈ 15.2 GiB ✓ |
| Qwen3-30B-A3B GGUF UD-IQ3_XXS | 12.0 GiB | 96 KiB | ✓ (Q4_K_M 17.3 GiB) | ✓ | 16K ≈ 15.0 GiB ✓ (more with q8_0 KV) |
| Qwen3.5-4B bf16 text + MTP | ≈ 8.5 GiB | full-attn layers only | ✓ | ✓ | ✓ (not measured: Qwen3.5 is not an M0.3 target) |
| Qwen3.5-9B bf16 text + MTP | 17.13 GiB | full-attn layers only | ≈ 21–22 GiB ✓ | ✓ | ✗ (GGUF builds ✓) |
| Qwen3.8-27B GGUF UD-IQ3_S / UD-Q4_K_M | 11.2 / 15.3 GiB | 64 KiB (16 full-attn layers; ≈ 34 KiB q8_0) + GDN state ≈ 147 MiB/Seq (+ 147 MiB per prefix checkpoint) | ✓ (UD-Q4_K_M) | ✓ | UD-IQ3_S, 2 Seqs, 2 checkpoints: ≈ 23K tokens bf16 KV / ≈ 43K q8_0 (estimate, `docs/dev/m03-qwen38.md` §4.8) |

Global acceptance for every milestone ≥ M0.1:
- Every earlier model's lock is byte-unchanged, or advanced by `holon propagate` (auto-advance on a
  run-identical snapshot, or one approval) — design §4.6.
- New plugins pass judge L0–L2 (+ L0-dist for samplers/verifiers/processors, + L1.5 where state is involved).
- Memory fit met; perf numbers recorded on the relevant consumer classes; CI lints green.

**Size budget** (first-party, excluding tests and vendored kernels; ±30%):

| Part | Estimate |
|---|---|
| Core runtime + plugin API | 3.5–5k (cap 6k) |
| std units (ops, gqa, paged KV, sampling, blocks, ffn, moe) incl. `reference.py` | 2–2.5k |
| Model recipes + Qwen bundles (templates, reasoning/tool parsers) | ~0.9k |
| Own kernels + kernel adapters, GGUF reader + ggml dialect, i-quant batched kernels, quantized-KV attention (ggml CUDA kernels vendored, not counted) | 2.5–3.5k |
| GDN mixer/state/policies, spec decoding, grammar | ~2.1k |
| Frontends (OpenAI chat/completions, Responses, Anthropic) | ~1.5k |
| Judge harness (L0, L0-dist, L1, L2 recorder/comparator, snapshot traces, oracle provenance) | ~2–2.5k |
| Propagation + tune tooling, bench (trace replay, ABAB, remote runners), CI lints | ~1.5–2k |
| Supervisor (v0 part: lifecycle, crash attribution) | 0.5–0.8k |
| **v0 total** | **≈ 16–20k** (tests typically +0.5–1×; vendored kernels separate) |

---

## 3. M0 — core end to end (Qwen3-8B bf16)

### 3.1 Spikes (first, time-boxed, results recorded as evidence)

| Spike | Question | Exit |
|---|---|---|
| S1 Attention | FlashInfer paged prefill/decode on sm_86/sm_89/sm_120 + cu130 + torch 2.11, head_dim 128/256; JIT pre-build; graph capture; run-to-run byte identity; an attention path that reads lengths **on the device** from the SeqTable (for spec Seqs at depth 1) | names, per fingerprint class, the non-spec kernel (FlashInfer with host `plan()` in `plan_bounds`), the spec-at-depth-1 kernel (FlashInfer device-length path or our own Triton paged attention), and which KV layouts each kernel supports (bf16, fp8; q8_0/q4_0 need our own kernel) |
| S2 GGUF kernels | build the ggml-derived CUDA kernels (dequant, mmvq, mmq, MoE) standalone as our own Torch extension, wrappers on Ledger buffers, on sm_86/sm_89/sm_120; correctness vs gguf-py for every type; speed vs llama.cpp on the same card measured **separately for decode (1 and many Seqs) and prefill, dense and MoE, per type** (IQ3_XXS, IQ3_S, IQ4_XS, Q3_K, Q4_K, Q8_0); graph capture | per type and path: adopt, port llama.cpp's newer i-quant `mmq` / MoE `mmq`, or write our own Triton kernel — with the effort sized for M0.1/M0.2 |
| S3 GDN | vendored chunk + recurrent kernels on sm_86/sm_120 vs HF torch reference; no `vllm` imports | within budget, no NaN at T=1..8192, run-to-run identical |
| S4 Determinism | every production kernel candidate is run-to-run deterministic with pinned configs (no split-K/atomics); which sites must be `uncovered` | list of deterministic kernels + uncovered sites |
| S5 Golden | HF fp32 recording on CPU (or `device_map` over GPUs) for 8B; noise floor HF bf16 vs fp32 on frozen prompts | τ and KL/ΔPPL budgets calibrated |
| S6 CPU handshake | stream-memop flags (`cuStreamWriteValue`/`WaitValue`) + persistent native CPU worker inside a FULL graph; `quiesce()` + double-buffered resolver map under depth 1 (learning from FreeToken's `cpu_executor`) | per-step overhead measured on a desktop host; seam confirmed before the ABI freezes |

**Spike outcomes (2026-10-07; details in `docs/dev/spikes/s*/README.md`, design §5.6, §7.4, §10.3):**

| Spike | Outcome |
|---|---|
| S1 | FlashInfer 0.6.12: FA2 paged prefill + tensor-core decode (host `plan()`, two wrappers alternated per geometry at depth ≥ 1); own Triton paged attention for spec-at-depth-1 and q8_0 KV (≈ parity with FlashInfer); CUDA-core decode and the no-split graph wrapper rejected; all paths run-to-run deterministic |
| S2 | Port llama.cpp's current ggml-cuda quantized kernels via a ≈ 200-line shim (≈ 5 days, M0.1–M0.2); SGLang set rejected (IQ3_S grid bug; 0.05–0.8× llama.cpp off single-row decode); 10 ggml types needed; llama-bench baselines recorded |
| S3 | Vendored GDN subset (vLLM `6dd813e0`, ≈ 2.75k code lines) passes on sm_86/sm_120: error ≈ HF bf16, no NaN to 8K, resume at 64-multiples and verify bitwise exact; `v_head_tiled` switch for GGUF; GDN prefill needs graph capture (≈ 0.5 ms/layer eager launch overhead) |
| S4 | Folded into S1–S3: every adopted kernel is run-to-run deterministic with pinned configs; none is batch-invariant (as designed) |
| S5 | Top-20 fp32 CPU golden (Qwen3-8B: 4–8 min, 49 GB RAM, 5.4 MB); prompt set v1 (24 prompts, 4 categories); budgets per design §10.3 with KL p99 as the discriminating metric; injected RoPE bug caught, legit variants pass |
| S6 | Handshake seam sound: spin-kernel wait 2.8 µs / memop 9.7 µs / host func 31.7 µs per handshake; zero-copy pinned I/O; overlap works; 1.5 M handshakes without deadlock; stream-ordered map swaps need no quiesce |

Consumer evidence (RTX 4090 / 5080 / 5090 desktops, 2026-10-06; "Consumer cards" in the spike READMEs):
S1 decisions hold (Triton ≈ FlashInfer, median 0.99–1.01× time; configs pinned per class; q8_0 KV tuning still
open on sm_120). S2: all 10 types pass on sm_89/sm_120; dequant + cuBLAS reaches only 0.44–0.73× llama.cpp prefill
on GeForce (int8 ≈ 4× bf16 throughput), so the int8 `mmq` port comes first in M0.1; llama-bench baselines recorded
per class. S6: spin-kernel wait by default (1.9–2.8 µs), memop fallback for watchdog/laptop GPUs; CPU workers =
physical cores − 1 with the Python loop pinned to the free core.

### 3.2 Work items

**A. Repo bootstrap** — uv workspace (`core/`, `std/*`, `plugins/*`, `judge/`, `supervisor/`, `bench/`, `plans/`);
CI scripts (§3.5); `AGENTS.md` (no claims without measurement; failing-then-passing test per bug fix; never edit
`judge/` or locks by hand); a pinned container image for builds/tests and scripts to run it on a shared
test machine (one persistent container, repeated runs inside — D7).

**B. `holon.api`** — dataclasses/Protocols only: Manifest schema, resources, slots + cardinality, Plan + lock
format (`recipe`, `[units]` src/sem, `[deploy]`, `[snapshot]`), recipe terms (`Ref`, `ModelSpec` with
`block`/`weights`) + canonical hash, `Plugin.register(regs)`, ParamSpec, `finalize_weights`, Op/composite markers,
KernelSpec/Constraint, Scheme/Layout/QTensor/Dialect/converter, StateSpec/StateKind (incl. `fork`, `HitLen`,
MemOp-returning publish/adopt), page groups, Ledger/Pool, PrefixView + eviction contract, Seq/SeqTable/
SamplingParams, BatchPlan (bounds) / ShapeKey / DeviceBatch, Planner (`plan_bounds`, `prepare_device`,
`needs_host_lens`), MemOp, Rewindable, LogitsProcessor, Drafter/DraftPolicy/Verifier/PlanTransform,
FrontendBundle, Event, Platform (incl. stream memops), launcher slot.

**C. `holon.core` runtime** (our own implementation; learns from mini-sglang's overlap loop and graph runner,
vLLM Model Runner V2's device-side state, nano-vllm's minimal loop)
1. `plugins/`: manifest loading, discovery, resource matching, resolver → Plan (recipe hash, per-unit src/sem, one
   version per unit), lock history read/write/diff, fingerprint classes + nearest-class `unverified` fallback, lazy
   import, Protocol checks, hard errors.
2. `platform/cuda.py`: streams, events, pinned alloc, graph capture/replay, stream memops, fingerprint class,
   single-rank launcher.
3. `memory/`: Ledger (fixed mode; startup profiling; budget split incl. page groups), Pool, slot allocator.
4. `prefix/`: page-granular hash-chain PrefixIndex, namespace, fixed-point hit loop with `HitLen`, joint chain
   eviction (builtin LRU).
5. `sched/`: Seq lifecycle, token-budget mechanism, FCFS builtin that never mixes prefill and decode,
   preemption by recompute, per-Seq depth gating (`needs_host_lens`, depth tolerance).
6. `exec/`: device **SeqTable**; Batch builder (SoA bounds → static buffers via `prepare_device`); StepLoop with
   depth 0/1; ordered MemOps with pins; `quiesce()`; device Rewindable commit inside the sample graph; deferred
   frees; ShapeKey bucketing; graph manager (FULL decode/verify, EAGER prefill).
7. `control.py`: abort, pause/drain/resume, flush_prefix (all through `quiesce`).
8. `telemetry.py`: Event ring buffer, CUDA-event phase timers (diagnostic).
9. `ipc.py`: frontend ↔ engine (zmq + msgspec structs as the language-neutral schema), token-id protocol.

**D. std units** (each numeric unit ships `reference.py`)
- `std.ops`: linear (bf16), rmsnorm, add_rmsnorm composite, rope (neox), silu_mul, embedding, lm_head.
  (Knobs `rmsnorm.offset` and `rope.rotary_dim` exist; M0.3 uses them for Qwen3.5/3.8.)
- `std.blocks.prenorm` + `hf_weights`; `std.ffn.swiglu`; `std.mixers.gqa` (Planner with `plan_bounds` /
  `prepare_device`; `output_gate` knob added in M0.3); `std.state.paged_kv` (truncate, fork); `std.sampling`
  (greedy/temperature/top-k/top-p/min-p, n>1, logprobs incl. prompt logprobs; seeded per (Seq, position)).

**E. plugins** — `models/qwen3` (`recipe.py` ≤ 80 LOC + `bundle/`); `kernels/flashinfer` (prefill + non-spec decode)
and `kernels/triton_attn` (spec-at-depth-1, quantized KV) per S1; `frontends/openai`.

**F. judge harness** (separate process, client of the engine) — L0 + `budget(dtype, K)`; L0-dist for the sampler;
L1 contracts (incl. run-to-run determinism of bound kernels); L2 recorder (CPU fp32 / multi-GPU; quantized models
via `dequant_ref` into the dense HF class) + comparator with calibrated budgets; snapshot-trace recorder/comparator;
oracle provenance (`reference.py` at reviewed commits).

**G. bench** — trace replay (ShareGPT-like + **mixed agent multi-turn tool traces**), TTFT/TPOT/throughput,
interleaved ABAB, client-side timing; runs inside the persistent container on consumer desktops; baselines
in pinned environments; container image digest recorded in evidence.

**H. propagation tooling** (outside core, ~400 LOC; changed-line coverage captured during snapshot traces) — `holon impact`, `holon propagate` (3 outcomes,
design §4.6), `propagate --new-model`, `holon tune` (benchmarks tunables/kernel configs per fingerprint class
into the lock); CI `isolation-check` re-runs propagate on a trusted GPU runner (A5000) and on consumer-desktop
runners for the maintained consumer classes: a scheduled, renewable allocation per class running the
pinned container (on shared-change PRs where capacity allows, nightly at least).

**I. supervisor (v0 part)** (~0.5–0.8k) — engine lifecycle on the newest lock, health checks, restart on the same
lock, crash attribution with poison-request quarantine, rate-limited resubmission from committed tokens, rollback to
the previous lock after repeated non-attributed crashes, restart-time measurement.

### 3.3 Order

A → B → spikes S1–S6 (parallel) → C1–C3 → D + E eager, depth 0, no prefix → F (L0/L2) green → C4 prefix →
C6 depth 1 + SeqTable + MemOps/quiesce → graphs → frontend + IPC → G bench (A5000 + consumer desktops) → perf work →
H (propagate, tune) → I (supervisor) → tuned default locks for each class.

### 3.4 Acceptance

1. L2 bounded vs HF fp32 golden within calibrated budgets.
2. Decode throughput within 10% of mini-sglang at batch 1/8/64 **and** TTFT/TPOT within 10% on the mixed agent
   trace — on A5000 and RTX 5090 (same model, same GPU).
3. Engine CPU time per step at B=256 ≤ nano-vllm's; if not met, move per-token input prep to GPU kernels before M0.1.
4. Snapshot trace run-identical across 3 runs; prefix cache on vs off and depth 1 vs 0 bounded; tokens_saved > 0
   on the multi-turn trace.
5. SeqTable seam: a test drafter proposing fixed tokens runs at depth 1 with correct positions/lengths (bounded vs
   depth 0) — before any real drafter exists.
6. Robustness: restart time measured and an SLO set; a poison-request test is quarantined without rollback;
   `n > 1` and prompt logprobs served.
7. Memory fit per §2; tuned default locks for `rtx-a5000`, `rtx-4090`, `rtx-5090` (and `rtx-5080` from M0.1).
8. Core LOC ≤ 6000; lints green.

### 3.5 CI checks (from M0)

`lint-core-denylist`, `import-contracts`, `manifest-deps`, `core-loc-cap`, `no-env-config`,
`no-torch-cuda-outside-platform`, `no-arch-branches`, `reference-provenance`, `isolation-check` (propagate),
`core-diff` (informational in v0, enforcing from v1), `unit`, `judge-L0`, `judge-L2-goldens` (GPU runner),
`snapshot` (GPU runner).

### 3.6 Status (2026-10-08): acceptance met

Measured on Qwen3-8B bf16 unless noted, with the final M0 core (ee12f42) unless noted; records in `docs/dev/evidence/` and
`judge/results/`, locks in `plans/`.

| # | Result |
|---|---|
| 1 | L2 passes for Qwen3-0.6B and Qwen3-8B (`judge/results/l2-ee12f42-*`), and for Qwen3-8B on rtx-a5000, rtx-4090 and rtx-5090 when their locks were written |
| 2 | Decode tok/s Holon / mini-sglang — A5000: B1 40.6 / 41.5, B8 310.5 / 315.0, B64 2033.8 / 2041.5; RTX 5090: B1 98.6 / 97.7, B8 708.3 / 727.3, B64 4776.6 / 4124.2. Agent trace TTFT / TPOT p50 — A5000: 111.9 / 28.4 ms vs 107.6 / 27.5 ms; RTX 5090: 35.4 / 11.2 ms vs 37.0 / 10.9 ms. All within 10%. (On sm_120 mini-sglang runs with a one-line patch that auto-selects FlashInfer attention, as it does on sm_8x.) |
| 3 | CPU per step at B256 (A5000, blocking sync, Qwen3-0.6B): Holon 2.45 ms median / 2.60 ms mean vs nano-vllm 2.94 / 2.84 (both rounds below on both). The mean first came out at 4.0 ms: page-boundary steps with a full pool evicted by copying the whole prefix index per request; fixed in c322ed2 |
| 4 | Snapshot trace (every graph bucket to 64, a 2048-token prefix hit, n = 2, logprobs, prompt logprobs) run-identical across 3 fresh engines (at 52f0f1a; the final locks re-ran it byte-identically). Prefix cache on/off and depth 1 vs 0 bounded (`holon_judge bounded`, design §7.10, at a302e9e): all configurations within margin of the baseline; planted bugs in prefix adoption and the depth-1 token feed fail exactly the configurations using their path. Prefix cache saves 155K tokens on the 48-session multi-turn trace |
| 5 | SeqTable seam: a fixed-token test drafter runs at depth 1 with correct positions and lengths (`plugins/tests/test_spec.py`) |
| 6 | Restart (A5000, 5 kills mid-stream, every stream completes; exact continuation is tested in fp32): median 11.5 s, max 11.6 s for Qwen3-8B (6.7 s for 0.6B), at 0f50514. **SLO: restart ≤ 15 s for models up to 8B on a 24 GB card.** A poison request is quarantined without rollback, also alone on a quiet server; `n > 1` and prompt logprobs are served |
| 7 | Memory fit per §2 (Qwen3-8B on a 24 GB A5000: 42K KV tokens at the default budget, mini-sglang 37K). Tuned default locks for rtx-a5000, rtx-4090, rtx-5090, written at ee12f42 and re-propagated after the engine split (c488f64, snapshot traces byte-identical) (`holon_tools tune`, then propagated: Triton paged decode/verify, FlashInfer prefill and fused per-token ops on all three) |
| 8 | Core 3035 / 6000 code lines (counted with the tokenizer since 2026-10-08: the earlier line-based check skipped code after docstrings that close mid-line, reporting about 2000); lints, import contracts and the static checks green |

Carried into M0.1 and later:
- CI jobs: `manifest-deps`, `no-arch-branches`, `reference-provenance` and the GPU-runner jobs (`isolation-check`,
  `judge-L2-goldens`, `snapshot`) exist as commands (`holon_tools propagate`, `holon_judge l2 | snapshot`), not yet as
  CI jobs on scheduled runners.
- Propagation: changed-line coverage (auto-advance stays opt-in until then); approval's "no L2 regression vs the
  current lock" (needs L2 metrics in the lock); the engine/supervisor starting from the newest lock.
- Graph replay with logprobs (logprob steps run eagerly at depth 1) and the graph-vs-eager bounded comparison.
- rtx-5080 lock (M0.1, per §3.4 item 7).
- Watch: one rtx-4090 lock run failed with a CUDA "unknown error" in FlashInfer `silu_and_mul` during memory
  profiling (the largest prefill); the same step ran cleanly on another rtx-4090 node and in two earlier runs, so it
  was taken as a node fault. A recurrence would point at the kernel (an out-of-bounds access) instead.
- The two agent-trace records at ee12f42 carry `-dirty`: an earlier run in the same worktree had rewritten a tracked
  evidence file (no code changed); `bench/run.py` now ignores `docs/dev/evidence/` when judging dirtiness.
- Prefix eviction in O(1): an ordered set of evictable leaves (eviction now scans from the LRU end, which stays
  cheap while unused leaves sit there; long contexts with many pinned blocks would make the scan long).

---

## 4. M0.1 — quant pipeline with GGUF (Qwen3-8B GGUF)

Work:
- `weight_sources/gguf`: memory-mapped GGUF reader; model config from GGUF metadata (cross-checked against the HF
  config, which is authoritative for fields GGUF lacks); `recipe(cfg, source)` selects `gguf_weights` (names +
  value transforms) so the bf16 recipe term is unchanged; `model_id` includes the checkpoint build, so each quant
  has its own lock history. Tokenizer from the HF base bundle with a token-table hash check; a GGUF-embedded chat
  template takes precedence (differences logged).
- `dialects/ggml`: ggml tensor types → `Scheme`s for k-quants (Q2_K…Q6_K), i-quants (IQ1_S…IQ4_XS, IQ4_NL) and
  Q4_0/Q4_1/Q5_x/Q8_0, with `dequant_ref` following llama.cpp's gguf-py reference; layouts `gguf.native` (block
  structs as stored, no repack).
- `kernels/ggml_cuda`: llama.cpp's current ggml-cuda quantized kernels (`mmvq`, `mmq` incl. i-quants) ported behind
  a ≈ 200-line shim that allocates from our workspaces (per S2, ≈ 5 developer-days across M0.1–M0.2), as our own
  Torch extension; parity tests against llama.cpp on the same shapes. The int8 `mmq` prefill path is ported first:
  on GeForce cards a dequantize + cuBLAS fallback is too slow even as a stopgap (S2 consumer results).

Acceptance: `git diff plugins/models/qwen3` limited to adding `gguf_weights` to the recipe; L0 for every
supported type vs `dequant_ref`; L2 bounded vs a golden recorded from `dequant_ref` weights in the dense HF class
(CPU fp32), with quantization error vs the bf16 model reported separately; Qwen3-8B bf16 locks unchanged;
**first 16 GB consumer data point**: Qwen3-8B Q4_K_M and IQ3_XXS on RTX 5080 with ≥ 64K KV tokens; decode
tok/s vs llama.cpp (`llama-server`) on the same card and quant recorded.

### 4.1 Status (2026-10-08): acceptance met

Design and evidence: `docs/dev/m01-gguf.md` (rev 3.1); records in `docs/dev/evidence/` and `judge/results/`, locks in `plans/`.
Qwen3-8B, unsloth `Qwen3-8B-GGUF` Q4_K_M and UD-IQ3_XXS. Built differently from the work list above, by decision
in the design: the GGUF file is self-contained (no HF base model or config), there is no `dialects/ggml` (the
kernels read the stored blocks, `gguf.native`; gguf-py dequantizes for the judge and L0), and references never
serve (test-only `holonlm-testing`).

| # | Result |
|---|---|
| 1 | `models/qwen3` adds only the GGUF weight map, `arch.gguf.qwen3` and a bundle built from the weight source; the bf16 recipe hash is unchanged (the bf16 locks re-propagated with no `recipe` change). GGUF is self-contained: configuration, tokenizer, chat template and stop set come from the file and match the HF checkpoint (tokenization, agent transcripts with tools and reasoning, stop set) |
| 2 | L0 for the 18 supported types (q8_1-emulated references per kernel path, mmq schedules asserted by the kernels that launch, mmvq rows 1–9, bit-exact `convert`/`get_rows`, compute-sanitizer clean with no weight padding): sm_86 and sm_89 118 passed (the PDL test needs sm_90+), sm_120a 119 passed |
| 3 | Per-tensor gate: all 399 tensors of both files ≤ 0.5 NMSE (worst 0.0065 Q4_K_M, 0.104 UD-IQ3_XXS). Tier A (dense dequantized weights, A5000): both pass (KL p99 4.62e-3 / 4.73e-3 vs floors 5.47e-3 / 5.35e-3); rope θ 9e5, transposed `attn_output`, gate/up swap and Q/K permutation all fail. Tier B (production kernels; floors = HF bf16 with q8_1 emulated per path, recorded on the A5000): prefill (mmq) and decode (mmvq: 8 tokens a step on sm_86, 5 on sm_120) pass for both files on the A5000 and the RTX 5080; one tensor read as the wrong type and a stale q8_1 workspace (every 97th call) fail; a rare stale workspace (every 9973rd call) fails the decode run and passes prefill, where it fired once — the mmq floor is 3× looser than mmvq's (llama.cpp's mmq pairs the Q4_K min-term with unquantized sums), so prefill sensitivity comes from Tier A and L0. Quantization error vs the bf16 checkpoint (reported): Q4_K_M KL p50 1.3e-3, top-1 95.7%, ΔPPL +1.6%; UD-IQ3_XXS 1.1e-2, 88.8%, +9.5% |
| 4 | bf16 Qwen3-8B locks on rtx-a5000, rtx-4090, rtx-5090: snapshot traces byte-identical, L2 passing, changes limited to `[units]` source pins; approved |
| 5 | GGUF snapshot trace (Q4_K_M) run-identical over 3 fresh engines on rtx-a5000 and rtx-5080 |
| 6 | RTX 5080: both files serve 64K-token contexts — UD-IQ3_XXS with 75K KV tokens at `max_seqs` 64, Q4_K_M with 65.5K at `max_seqs` 48 (64 leaves 64.1K: the graph pool is 0.50 GiB, not the estimated 0.25). In-process bars vs llama-bench at the same commit: pp512 1.04× / 1.06×, tg128 0.977× / 0.972× (llama-bench's warm-up repetition excluded, as in ours) (Q4_K_M 8291 / 155.0 t/s, UD-IQ3_XXS 8595 / 206.0); host CPU 0.36 ms per decode step. Serving vs `llama-server` (Holon over its own HTTP frontend; same settings): batch-1 TPOT equal (6.52 ms Q4_K_M), TTFT lower on every trace, decode throughput 1.27× at batch 8 and 2.3× at batch 48–64; agent trace TTFT / TPOT p50 57 / 7.4 ms vs 228 / 9.0 ms (Q4_K_M) |
| 7 | GGUF locks for rtx-a5000 and rtx-5080 (`unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M@120307ba529eb243`, `…/Qwen3-8B-UD-IQ3_XXS@495e28b50d2373d0`); the 5080 locks plan its deployment settings (`max_step_tokens` 2048, `max_seqs` 48 / 64; `memory_fraction` 0.98 shapes no output, so it is a deployment flag outside the plan); all four tuned to Triton paged decode |

Found on the way:
- Any prompt longer than `max_step_tokens` failed on the GPU: a step of mid-prompt chunks ran the head on zero rows,
  which FlashInfer's rmsnorm rejects; the CPU reference kernels accepted it, so no M0 test saw it (fixed: no head
  without sampled rows, with a regression test).
- `llama-server` streams no chunk for a token whose text ends in an incomplete UTF-8 character; the bench counts its
  tokens by `tokens_predicted`.

Carried forward:
- The design's KV estimate for the 5080 missed the CUDA-graph pool; quantized KV (M0.3) is the remedy if a larger
  `max_seqs` is needed at 64K.
- A Tier B prefill run cannot see rare kernel faults (its floor is loose by construction); L0 and Tier A cover them.

## 5. M0.2 — model isolation + MoE (Qwen3-30B-A3B GGUF)

Work: `models/qwen3_moe` — `recipe.py` copied from qwen3 with `derived_from` (diff ≤ ~15 lines: MoE ffn via
`Ref("std.ffn.moe_topk@1", …)`, `mlp_only_layers`, expert weight map); `std.ffn.moe_topk` coarse Op (router, top-k,
experts, combine; reference); GGUF MoE through the ported llama.cpp `mul_mat_id` path (batched for all types,
incl. i-quants); pinned configs, provenance.

Acceptance: qwen3 locks unchanged or advanced only by propagate; MoE L0 vs reference; L2 bounded vs a golden from
`dequant_ref` weights (CPU fp32, ≈ 122 GB in RAM); **30B MoE on a 16 GB card**: UD-IQ3_XXS / UD-Q3_K_XL on RTX 5080
with ≥ 16K KV tokens, Q4_K_M on 4090/A5000 (the 5080 covers sm_120); decode tok/s vs llama.cpp on the same card and quant recorded;
core diff: the stacking weight rule only (`docs/dev/m02-moe.md` D7).

MoE is format-general: M0.2 also serves the bf16 HF checkpoint as a correctness path on an RTX PRO 6000 node
(stacked loading of HF's per-expert tensors, a Triton grouped GEMM, L2; no performance bar). FP8, NVFP4 and MXFP4
are M0.6. Design: `docs/dev/m02-moe.md` (D1, D7, D8).

### 5.1 Status (2026-10-09): acceptance met

Design and evidence: `docs/dev/m02-moe.md` (rev 5 and its implementation review); records in `docs/dev/evidence/` and
`judge/results/`, locks in `plans/`. Qwen3-30B-A3B, unsloth `Qwen3-30B-A3B-GGUF` UD-IQ3_XXS and Q4_K_M; the bf16
HF checkpoint on an RTX PRO 6000. Built differently from the work list above, by decision in the design: the MoE is
its own package (`std.moe`: `moe_topk@1`, `linear_experts@1` with a layout fact, `moe_combine@1`), the expert path
runs in f32 between the stacks with an f32 router (D3), and dense bf16 stacks run on our Triton grouped GEMM.

| # | Result |
|---|---|
| 1 | `models/qwen3_moe` copied from qwen3 (`derived_from`): ~25 changed recipe lines (the `std.moe` `Ref` and its facts, five expert weight rules). Core diff: the stacking weight rule only (`WeightRule.stack`, 42 lines in `build.py`/`model.py`). Qwen3-8B locks re-propagated — bf16 on rtx-a5000 and rtx-4090, GGUF on rtx-5080 and rtx-a5000: snapshot traces byte-identical, L2 passing, only the core's, `kernels.flashinfer`'s and (GGUF) `kernels.ggml_cuda`'s source pins changed; approved (the rtx-a5000 locks were then removed: lock classes are rtx-4090 and rtx-5080, design §4.4) |
| 2 | L0 for the MoE ops (`linear_experts` per type, path and `glu`; `moe_topk`; `moe_combine`; our SwiGLU; the padding plant) with the dense kernels' and `kernels.triton_experts`' (`docs/dev/evidence/l0_m02_2026-10-09.json`): at the final code sm_86 and sm_120a (RTX 5080) 221 passed each, memcheck 0 errors on both; sm_89 219 passed (4d2cfa2, before the last tests were added); the RTX PRO 6000 (sm_120a, 188 SMs) 216 passed at d8c26c2. The router precision test passes at the fp32 budget, and a bf16 router and TF32 fail it |
| 3 | Gate: every tensor of both files ≤ 0.5 NMSE per expert (worst 0.092 UD-IQ3_XXS, 0.0094 Q4_K_M), routers exact. Tier A (fp32 CPU, production GGUF source): KL p99 1.8e-5 / 2.2e-5 under the 1e-4 sanity ceiling; its 7 plants fail (renormalisation off in one layer at 3.94× the floor's KL p99 against a predicted 1.5–3×: the layer's expert output shrinks by its top-8 mass; δ unchanged). Tier B on the A5000 at the final engine code (c07efdc; floors: the D3-mirroring bf16 block with q8_1 per path) passes prefill and decode for both files, every expert call on the floor's path; also on the RTX 5080 (UD-IQ3_XXS, 4d2cfa2). Wrong type, stale q8_1 (dcf8902) and the up-first merge (8157e92) fail; the rare stale plant passes the decode run (1.07×, as reported). Quantization error vs the bf16 checkpoint: Q4_K_M KL p50 1.0e-3, top-1 95.9%, ΔPPL +1.0%; UD-IQ3_XXS 2.8e-3, 93.2%, +3.0% |
| 4 | Snapshot trace run-identical over 3 fresh engines (UD-IQ3_XXS on rtx-5080, Q4_K_M on rtx-a5000). Graphs vs eager (`bounded --graphs-vs-eager`) passes at decode batches 3, 5, 12 and 20 for both files; the padding plant fails exactly where the padded bucket's expert path is mmq (batches 12 and 20, and batch 5 for UD-IQ3_XXS on sm_86) and passes on mmvq, as predicted |
| 5 | RTX 5080, UD-IQ3_XXS, 16K contexts at `max_seqs` 32: 18.6K KV tokens at `memory_fraction` 0.9, the class's deployment setting (a 16K prompt served); 20.8K at 0.98 (22.1K at `max_seqs` 16), where prompt-logprob steps run out of memory (below). The bars and the serving runs used 0.98 (no prompt logprobs). In-process vs llama-bench (median of repetitions 2–5): pp512 / tg128 1.11× / 0.97× (8199 / 240.2 t/s; bar 5970 / 199) on the 5080 (4d2cfa2); Q4_K_M 1.02× / 1.01× on the 4090 (63941b4) and 1.10× / 1.02× on the A5000 (UD-IQ3_XXS 1.04× / 1.00×; dcf8902). Serving vs `llama-server` on the 5080: TPOT 4.21 vs 4.26 ms at batch 1 and 10.1 vs 11.6 ms at batch 8, lower TTFT; agent trace TTFT / TPOT p50 62 / 4.9 ms vs 209 / 6.0 ms (`llama-server` has no KV admission control: at Holon's KV size it runs 3 slots, its queue holding the rest) |
| 6 | GGUF locks: UD-IQ3_XXS on rtx-5080 (`max_seqs` 32, `max_step_tokens` 2048, `max_model_len` 16384), Q4_K_M on rtx-4090; tuned to Triton paged decode, L2 passing (an rtx-a5000 Q4_K_M lock was also written and then removed with the lock-class decision) |
| 7 | The bf16 HF checkpoint on an RTX PRO 6000 (sm_120, 96 GB; c21762a): it loads through the stacking rule, and the structural test finds every expert equal to the checkpoint's (two swapped experts: 6 mismatches; `docs/dev/evidence/structure_qwen3-30b-a3b_rtx-pro-6000_2026-10-09.json`). L2 against its fp32 golden passes (KL p99 3.32e-2 vs the D3 bf16 floor's 3.42e-2, itself below the pure-HF floor's 4.37e-2, as predicted); the stack off by one, gate/up swapped and renormalisation ignored fail. The M0.1 chat set reads correct (facts, code, Chinese, a tool call). `kernels.triton_experts` L0 passes on sm_86 and sm_120a (row 2) |

Found on the way:
- `kernels.flashinfer`'s fixed 128 MiB workspace overflowed for Qwen3-30B-A3B (4 KV heads) on the 128-SM RTX 4090:
  FlashInfer splits the KV into up to 2 CTAs per SM per KV head. Sized per device and geometry now, with a test.
- A Tier B MoE floor emulates one kernel path; the verdict now checks that every expert call took it.

Carried forward:
- At `memory_fraction` 0.98 the 30B on the 16 GB card keeps ~50 MB beyond the measured worst step, below allocator
  slack for prompt-logprob steps (L2 ran out of memory). The 5080's deployment setting is therefore 0.9 (the lock was
  tuned there; it plans the same kernels), and the lock does not record it: a deployer passes it. Remedy: an
  absolute headroom floor in the KV budget.
- The 30B GGUF goldens and floors predate the `experts` meta field; their expert path was pinned to eager anyway
  (`gguf.hf_model`).
- Lock classes (2026-10-09 decision, design §4.4): rtx-4090 and rtx-5080 during development; rtx-5090 and rtx-3090
  at release (their cards borrow the nearest lock, unverified, until then; the outdated rtx-5090 Qwen3-8B lock stays
  as history); rtx-a5000 has no locks (an sm_86 L0 host, uncommon among users). The rtx-4090 has no Qwen3-8B GGUF locks yet (M0.1 wrote them for rtx-a5000 and rtx-5080).
- UD-Q3_K_XL (optional) not recorded.

## 6. M0.3 — Qwen3.8-27B: heterogeneous state, prefix reuse, quantized KV (merged with the former M0.3b)

Merged 2026-10-09 by user decision: Qwen3.8-27B (the current, more used family) is the target; Qwen3.5 shares its
architecture (`Qwen3_5ForConditionalGeneration`); a tiny random-weight model of it is the fast test fixture. Design and plan:
`docs/dev/m03-qwen38.md`.

Work: `models/qwen3_5` (Qwen3.5 and Qwen3.8, HF and GGUF, text-only); `std.mixers.gdn` with `causal_conv1d`,
`gated_delta_rule`, `gated_rmsnorm` ops; `kernels.fla` (vendored per S3) and our conv1d / gated-norm kernels;
`std.state.recurrent` (Slot state with 64-aligned checkpoint payloads) and checkpoint policies; the core's designed state
seams (SeqTable-slot addressing, prefill cuts, MemOps, payloads in plugin pools, the fixed-point prefix hit); quantized KV as KV layouts (q8_0 through our
Triton kernels, fp8 through FlashInfer); the std knob `gqa.output_gate` (partial rotary and the norm offset reuse existing knobs).

Acceptance (design §1): L2 for the 27B on every path (bf16 HF on an RTX PRO 6000; GGUF UD-IQ3_S / UD-Q4_K_M Tier A
and B); bounded checks (chunked vs one-shot prefill, prefix resume vs recompute, graphs vs eager, depth 1 vs 0); prefix tokens
saved on agent traces with depth-1-safe checkpoint publishing; q8_0 / fp8 KV judged against floors that emulate them;
RTX 5080 UD-IQ3_S serving a 32K context (q8_0 KV), RTX 4090 UD-Q4_K_M, bars vs llama.cpp ≥ 0.8×; locks for rtx-5080 and
rtx-4090; Qwen3 / Qwen3-MoE snapshots byte-identical, propagated with one approval; core diff limited to the
designed state seams, all general.

### 6.1 Status (2026-10-12): acceptance met

Design and evidence: `docs/dev/m03-qwen38.md` (rev 3 and its implementation review, re-reviewed clean) and
`docs/dev/m03-in-step-snapshot.md` (in-step checkpoints, reviewed); records in `docs/dev/evidence/` and `judge/results/`, locks in
`plans/`. Qwen3.8-27B, unsloth `Qwen3.8-27B-GGUF` UD-IQ3_S and UD-Q4_K_M; the bf16 HF checkpoint on an RTX PRO 6000.
Results are at the commit in their names; the final verdicts at the paired ΔPPL guard (65a82cb) and later.

| # | Result |
|---|---|
| 1 | `models/qwen3_5` from qwen3 (`derived_from`), HF and GGUF maps; the tiny model matches transformers (HF and llama.cpp-converted GGUF) on the CPU. Gates: 851 tensors per file, none over 0.5 (worst 0.296 UD-IQ3_S, 0.026 UD-Q4_K_M; norms, `A_log`, conv exact). L2 passes on every path: bf16 HF on the RTX PRO 6000 (top-1 98.45% vs floor 98.36%; its floor with f32 RoPE frequencies); GGUF Tier A (PRO 6000) and Tier B prefill and decode (A5000) for both files. The fp32 goldens run in fp32 (transformers 5.6 ignores `dtype` for a multimodal checkpoint's text model: the judge casts). Quantization error vs bf16: UD-IQ3_S top-1 88.2%, KL p50 1.25e-2; UD-Q4_K_M 94.6%, 2.3e-3. Plants: all seven L2 plants fail on Tier B, the four HF-path ones on the PRO 6000 |
| 2 | Bounded on the 27B (A5000): chunked 100 vs one-shot, prefix resume vs recompute, depth 1 vs 0, graphs vs eager at batch 5 pass; a payload filed one block early, the conv carry dropped between prefill chunks and padding on a real slot fail. Snapshot trace run-identical over 3 fresh engines at each lock's deployment |
| 3 | Prefix reuse on the RTX 5080 agent trace: recurrent checkpoints taken **in-step** (the turn's prefill in one step: fla stores its f32 state at the checkpoint's chunk; exact on resume, L0 bitwise) — TTFT p50 8.42 s vs 8.92 s with the former cut at max_seqs 2; at the deployment, max_seqs 4 with four checkpoints, TTFT p50 / p99 0.93 / 7.1 s vs 5.3 / 13.8 s with the cache off, throughput 69.5 tok/s. Registration needs committed tokens (core tests) |
| 4 | q8_0 KV (our Triton write, decode, verify, prefill) and fp8 KV (FlashInfer prefill at bf16's speed, our Triton decode and verify) pass L2 against floors emulating them (q8_0: A5000, both files; fp8: the 4090); the KV error vs bf16 KV floors: KL p50 2.9e-4, top-1 97.8%. KV units 1.88× smaller with q8_0 |
| 5 | RTX 5080 UD-IQ3_S, q8_0 KV: 76.8K KV tokens at max_seqs 2, 58K at max_seqs 4 (the deployment), a 32.5K prompt served. Bars vs llama-bench at the same KV format: pp512 1.15–1.20×, tg128 1.03–1.05×, tg at 8K 1.03–1.07× (5080 and 4090). Serving vs `llama-server` on the 5080: TTFT 106 vs 297 ms for one request; agent TTFT p50 9.3 vs 10.7 s. Holon vs FreeToken (Qwen3-8B bf16, A5000): decode 0.98–0.99×, prefill 0.93–0.98×, agent TTFT within 2% |
| 6 | Locks (approved): Qwen3.8-27B UD-IQ3_S on rtx-5080 and UD-Q4_K_M on rtx-4090, both at max_seqs 4 with four checkpoints (q8_0 KV on the 5080) |
| 7 | Qwen3 / Qwen3-MoE: all five development-class locks propagated with one approval (rtx-4090: Qwen3-8B bf16, 30B Q4_K_M; rtx-5080: 30B UD-IQ3_XXS, 8B Q4_K_M, 8B UD-IQ3_XXS) — snapshot traces byte-identical, L2 passing |
| 8 | L0 for the GDN and quantized-KV kernels: sm_86, sm_89 (4090) and sm_120a (5080) 193 passed each, fp8 included from sm_89; memcheck 0 errors on all; the in-step snapshot's L0 on sm_86. The GDN bound is pinned to the judge's transformers |
| 9 | Core diff: the §4.3 seams plus the in-step publish seam (`StateSpec.in_step`, `BatchPlan.publishes`, `StepCtx.pool`), all general and proven by the toy state kind |

Decisions taken at the close (2026-10-12): the in-step checkpoints are part of M0.3; L2's ΔPPL guard is paired with
the floor (|ΔPPL vs floor| ≤ 0.25% + 2.5 SE, sequences as clusters, the SE capped at √2 × the floor's own so an error
confined to a few sequences cannot widen its budget — the unpaired margin had no noise term and failed runs whose
top-1 and KL matched the floor; the guard stays coarse, ≈ 2.5% on v1-qwen3_5); the 5080 deploys at max_seqs 4 with
four checkpoints.

Found on the way: the fp32-golden dtype and RoPE-buffer issues above; a misplaced conv plant (fixed to drop only the
prefill-chunk carry); NVIDIA's CuTe DSL parsing `-d` from any process's argv (bench `--depths`); prefill cut with
nothing to publish (fixed in the review); the scheduler never mixes prefill and decode in a step.

Next (optimization, after M0.3): fuse the prefill glue (a KV-store kernel, fused add+norm and q/k norm: 167 extra
kernels per Qwen3-8B step vs FreeToken), then a model-specific megakernel experiment (design §5.7) and prefill graphs
for slow hosts; a small-batch quantized matmul (9–64 rows) to beat llama.cpp's mmq on short steps; mixed
prefill/decode scheduling (prefill steps stall every decoder).

## 7. M0.4 — speculative decoding

Work: `drafters/mtp` (consumes ModelSpec `draft_heads`), `drafters/ngram_gpu`, `drafters/lookup_cpu` (depth
tolerance 0 — exercises per-Seq gating), `verifiers/greedy_exact`, `verifiers/rejection`, `draft_policy/fixed_k`,
`draft_policy/cost_model` (Strata-style choose/observe), `transforms/spec_rows` (pads mixed k to the step's
`spec.q`; caps verify windows at checkpoint boundaries); GDN `verify_mode="replay"` (default) and
`"checkpoint_slots"` (opt-in, `draft_slots ≤ 2`); drafter KV as a Rewindable in the target's page group.

Acceptance:
- MTP is exercised on Qwen3.5 and on Qwen3.8-27B GGUF, loading the separate MTP GGUF (`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`,
  1.28 GiB; gguf-py's QWEN35 list has no NEXTN tensors) as a second weight source into `draft_heads`. On RTX 5080
  only with UD-IQ3_S (MTP takes ~half of the remaining ≈ 2.6 GiB); UD-IQ4_XS + MTP on 4090/5090.
- MTP and n-gram Seqs actually run at **depth 1** on the device SeqTable, using the spec-at-depth-1 attention
  kernel named by S1 (measured: fraction of spec steps at depth 1).
- Spec vs non-spec greedy **bounded** on Qwen3-8B (n-gram) and Qwen3.5 (MTP); greedy self-consistency exact
  (every accepted token equals the verify step's target argmax); L1.5 "verify + commit(k) vs k decode steps"
  bounded for `replay` and `checkpoint_slots`; L0-dist for `rejection`.
- Acceptance length and speedup recorded on agent traces (A5000 + consumer desktops); graphs captured for the `spec.q` set.
- Core diff target zero.

### 7.1 Status (2026-10-13): acceptance met (Gate A: MTP, n-gram; Gate B: DFlash2)

Design and evidence: `docs/dev/m04-spec.md` (rev 3, reviewed clean; §10 is Gate A's status with every result, decision
and deviation); records `docs/dev/evidence/bench_m04nat-*` (natural text), `fit_m04-*`, `judge/results/` (bounded, L0-drafter,
snapshot); locks in `plans/`. The scope moved from this section's first draft: MTP from the target checkpoint itself
(no separate MTP GGUF), DFlash2 added, `checkpoint_slots` dropped for GDN replay, the CPU lookup drafter and the
cost-model policy deferred.

| # | Result |
|---|---|
| 1 | Drafters `drafters.mtp` (Qwen3.5 / Qwen3.8 HF and GGUF heads) and `drafters.ngram` (device prompt lookup); verifiers `std.spec.greedy` (exact-match against the sampler's own draw, greedy or sampled) and `std.spec.rejection` (L0-dist); policy `std.spec.fixed_k`; core seams with toy proofs (core 3643 / 6000 lines) |
| 2 | Lossless: bounded spec vs plain passes for Qwen3-8B + n-gram, Qwen3.5-9B + MTP, the 27B GGUF + MTP; GDN rollback by masked replay, bitwise at the unit; L0-drafter passes on Qwen3.5-9B |
| 3 | 27B + MTP, natural text, single stream: 1.49× on the RTX 5080 (10.63 ms, llama.cpp MTP 10.53), 1.85× on the RTX 4090 (11.52 ms, llama.cpp 12.63); agent trace TPOT p50 1.71× / 1.75× (19.1 / 16.7 ms vs llama.cpp MTP 28.1 / 34.6); acceptance equal to llama.cpp's drafts; 2.6–2.8 tokens per verify step |
| 4 | Verify steps 100% graphed, 99.6–100% at depth 1; n-gram on Qwen3-8B: agent 1.10×, single stream 0.97× (below break-even) |
| 5 | All eight locks propagated, snapshots byte-identical (speculation off changes nothing) — at Gate A and again at Gate B |
| 6 | Gate B (`docs/dev/m04-spec.md` §11–§13): taps, attention `causal` / `window` facts, sparse draft laws (`std.spec.rejection` exact for sampled drafts), `drafters.dflash` (HF and GGUF checkpoints); L0-drafter passes for DFlash2 (bf16 and Q4_K_M) and the GGUF MTP head with teacher-forced chain steps; bounded spec vs plain on the 27B passes, snapshot run-identical |
| 7 | 27B + DFlash2 on the RTX 4090 (q8_0 KV): single stream 2.01× (10.59 ms; llama-server with DFlash 12.75), agent TPOT p50 2.14× (14.06 ms); acceptance equal to llama.cpp's on the same drafter file; 2.93 tokens per verify step single stream (predicted 3.5–5: the drafter's on this target); 54K KV tokens; llama-server with DFlash does not fit the agent trace on 24 GB |

Decisions: speculation is benchmarked on natural text (`--corpus`; uniform-id prompts inflate acceptance); MTP's
k table stays `1:3,3:2`; lock approvals delegated for passing verdicts. Found on the way: the sampler's uniform
could round to 1.0 (fixed); a stale MTP carry at position 0 (fixed by the L0-drafter judge); `repeat_interleave`
without an output size broke capture; the startup profile missed the drafter's work on verify steps; the snapshot
judge and `propagate` gave later engines smaller pools; a draft checkpoint was named by host path in plans (now by
identity). The drafter judge's top-1 margin became max(0.25 points, 2.5 paired SE) after the first verdicts (a fixed
0.25-point bar fails a correct drafter 8–40% of the time at 300–2000 rows; reviewer simulation). Next: M0.7's
speculation items (a verify step costs ≈ 1.5–1.8 decode steps: multi-column mmvq, the draft heads, rewind's index
ops).

## 8. M0.5 — structured output and tool calls

Work: `grammar/xgrammar` LogitsProcessor (`host_input` bitmask; Rewindable matcher advancing through drafts and
rolling back), parsers with `channel()` in the qwen3/qwen3_5 bundles, `frontends/anthropic` (messages,
count_tokens), `frontends/openai_responses`.

Acceptance: 100% schema conformance on the JSON-schema suite (truncated responses reported separately); tool-call
round trips via OpenAI and Anthropic APIs (Claude-Code-style client on `/v1/messages`); grammar + spec vs grammar
without spec bounded; core diff target zero.

Amended (2026-10-13, `docs/dev/m05-grammar.md` D1, D7–D9): "core diff target zero" became "only the general seams of
the design's §3, each with a toy proof" — grammar needs a request lifecycle, a depth rule, drafts on the host and
per-request errors; the three API dialects are routers of one frontend package (`holon serve` runs one frontend);
conformance is defined for strict requests against a published reject list (xgrammar silently ignores some JSON
Schema keywords); `tool_choice: "auto"` stays unconstrained unless a tool is strict.

### 8.1 Status (2026-10-14): acceptance met, one recorded shortfall

Design and evidence: `docs/dev/m05-grammar.md` (rev 5, reviewed clean; §11 is the build record with every result,
deviation and the panel round after step 5); records `docs/dev/evidence/conformance_*`, `gate_cost_*`, `gate_sizing_*`,
`round_trips_*`, `constrained_bounded_*`, `claude_code_session_*`.

| # | Result |
|---|---|
| 1 | Conformance on JSONSchemaBench (strict, against the published reject list): Qwen3-8B, the full filtered split (1625 accepted): greedy 1582 of 1582 valid, sampled 1587 / 1584 of 1587 / 1584, 0 request-time errors; Qwen3.8-27B + MTP, 500 sampled (301 accepted): 293 of 293 valid. Declared coverage 60.6% / 59.1% of the split (152k / 248k vocabularies). The model-free oracle finds no accepted schema that admits an invalid instance (its hole list grew with the reject list: lookarounds, backreferences, mid-pattern anchors) |
| 2 | **Shortfall, accepted by the owner:** the 27B's truncated share is +2.33 points over unconstrained (2.66% vs 0.33%, n = 301, SE ≈ 1.0) against the 2-point gate; 6 of its 8 truncations are grammar-admitted runaways (whitespace, digits, a repeated string). The 8B is within the gate (−1.73 points). Runaway guards deferred |
| 3 | Tool calls: OpenAI chat, Anthropic Messages and OpenAI Responses round trips on both models (9 of 9 calls schema-valid, streamed = whole); a Claude Code session against the 27B on an RTX 5080 completed a multi-tool task |
| 4 | Grammar with speculation: exact on CPU tiny models with an oracle drafter; the constrained bounded check on the 27B + MTP passes (first divergences ≤ 0.124 nats under the calibrated 0.229); refused drafts 1.1–1.7% |
| 5 | A′ (no constrained row scheduled with one in flight); one graph set with a processor selected (27B + MTP: KV −0.12%); nothing changes with none selected; the forward/sample split deferred (1.061× / 1.026×, under its 1.10× rule) |
| 6 | Core: the logits-processor seams of the design's §3, a request lifecycle with per-request errors, and slot objects' `stats()`, each with a toy proof (core 3868 / 6000 lines) |

Decisions: conformance is defined for strict requests against a reject list; no whitespace cap (S2-1: a cap of 16
costs 17–30× the compiled size and 3–10× the mask fill); the truncation gate kept as written and its 27B shortfall
accepted (owner, 2026-10-14). Found on the way: GGUF kernels are not batch-invariant (the judge's reference scores one
sequence at a time); xgrammar silently ignores lookarounds and mid-pattern anchors (refused under strict); Claude Code
sends `system` messages inside `messages`. Next: M0.7 (mixed prefill/decode steps answer the 34–36 s stream stalls
measured here).

## 8a. M0.7 — performance

Work (`docs/dev/m07-perf.md`): fused glue (bf16 KV store; q/k-norm + RoPE + KV store, `attention.qk_rope_kv@1`; mmq writing
bf16; NVFP4's `scale2` in mmvq's epilogue; gate/up + SwiGLU; one q8_1 quantization per shared input; the GDN rewind's
glue in one launch), the mmvq/mmq crossover per class and shape, mixed prefill/decode steps without speculation
(`chunk_with_decode`), and a megakernel experiment gated on speed of light.

### 8a.1 Status (2026-10-15): acceptance met

Design and evidence: `docs/dev/m07-perf.md` (rev 3.3, reviewed clean; §11–§16 as built per step, §17 the close: the close
panel's findings, the propagation, acceptance and deviations); records `docs/dev/evidence/m07-step*_*`, `bench_m07-step4-*`,
`m07-close_aa_*`, `propagate_m07-close_*`.

| # | Result |
|---|---|
| 1 | Fusions kept where they pay, on every class: bf16 `kv_write` (8B B1 −2.4 to −6.4%), D3 `qk_rope_kv` (8B B4 −2.9 to −5.2%), mmq bf16 (prefill −3.5 to −7.2%), NVFP4 `scale2` in mmvq (B4 −3.4 to −7.2%), gate/up + SwiGLU (8B B1 −0.65 to −1.6%; Q4_K and NVFP4 only), shared q8_1 (27B −0.5 to −0.9%), GDN rewind glue (verify −2.1 to −5.0%); GDN gating dropped (< 1%) |
| 2 | Crossover per (class, type, in, out, mode): 25 RTX 5080 and 11 RTX 5090 entries; decode B8 +4.5% / +3.4%, DFlash verify −4.5% / −3.5%; small-step L2 passing; none on the 4090 |
| 3 | Mixed steps at cap 512 on the plain 27B locks (RTX 5080, 4090; 5090 too): agent max-gap p99 7.5–13× better, paired TTFT 1.02–1.10, long-prompt TTFT p99 +14–16%, throughput within 0.3% (long prompt −2.1% on the 5080); cap 256 fails the TTFT bars everywhere |
| 4 | Megakernel gate: **stop** — f 8.6% (RTX 5080) and 15.6% (RTX 5090) after the fusions, 1.050× / 1.094× at c = 0.55, under 1.15× |
| 5 | One propagation at the close: 11 development-class locks and 2 new (M0.6 Gate B's 8B FP8 on the 5080 and 4090), every lock with the grammar processor, the plain 27B locks with `chunk_with_decode` 512; L2 passing and snapshots run-identical ×3 on all 13; 13 approvals (delegated) |
| 6 | Core: ABI 0.2 (`BatchPlan.n_decode`, `EngineConfig.chunk_with_decode`, the planner hook `MixesRowKinds`, the kernel prop `serves_decode_rows`, `BuildCtx.candidates`; `SchedulePolicy.mix_phases` removed), each with a toy proof; 4369 / 6000 lines; full GPU suite 1210 passed in 17 min 59 s (1155 in 18 min 55 s at the start) |

Decisions: D2 keyed per shape, not per type (step 0 panel); D7's cap 512 by measurement (the simulator under-costs
mixed steps); D8 stops; D9 (small-batch quantized matmul) stays outside M0.7 (1.24 on the 5080, under 1.25); the FP4
repack holes measured, not fixed; `chunk_with_decode` in `BuildCtx.options` is the engine's effective value (0 under a
drafter). Found on the way: D11's first build slowed 8-row NVFP4 steps by 8.5% (a per-element `scale2` load); mmvq's
fused gate is slower than the composition for most i-quants; the decode-row RoPE plant passed every relative judge
(`bounded`'s floor moves with it) — a decode-row check at the attention unit, eager and captured, now covers it; three
of four RTX 5090 desktops failed in a step (thermal throttling, Xid 79). Plan §9: 13 approvals in one day at the close
(the "> 1 / day" trigger fires, recorded: async propagation is v1's); sweeps 10 and 18 min per class. Next: the release
(ABI 1.0 at its step 6, the release-class locks and the MTP decision at step 7). Follow-up, not covered by D7's
measurement: the a8 8B / 30B GGUF locks (the 8B Q4_K_M on the RTX 5080 is where M0.5 measured the 36 s stall) stay at
`chunk_with_decode = 0` because only the 27B was measured; release step 7 measures cap 512 on them against §1.3's bars
or records why not. Measured at release step 7 (`docs/dev/release.md` §16.5): the long prompt's stall falls 23–37× at 512, but the
agent trace's gap bar (≥ 2×) fails on every such lock, whose agent gaps are already short, so they keep 0.

## 8b. Release

Work (`docs/dev/release.md`): packaging and `holon serve` from the lock, ABI 1.0, the public root, the release-class locks,
the benchmark suite, the agent demo, the clean install. Publishing (step 11) waits for the owner's go.

### 8b.1 Status (2026-10-16): ready for the owner's go, after the lead's final panel review

Design and evidence: `docs/dev/release.md` (rev 3.2, reviewed clean; §13–§19 as built per step); records
`docs/dev/evidence/release7_*`, `bench_release*`, `bars_release*`, `release8_clock_*`, `agent_demo_*`, `release10_*`.

| # | Acceptance (release §1) | Result |
|---|---|---|
| 1 | Legibility | retired as a gate by the owner (§4.0); no claim |
| 2 | ABI 1.0 | declared, enforced at load, listed in `core/abi.txt` and checked by `check_abi.py` (§15) |
| 3 | Locks | every cell written and approved in the release environment (§16, §19.1–§19.2); `holon serve` reports a plan equal to the lock on each class, no clamp (§19.3) |
| 4 | Packaging | a clean install by the README on each class served a chat completion and an Anthropic message; after the prebuild fix a first start compiles only Triton kernels (and FlashInfer's CuTe DSL norms in memory); the Dockerfile builds (§19.3–§19.4) |
| 5 | Benchmarks | all four classes; every GGUF cell ≥ 0.8× llama.cpp at the vendored pin; every cell published, losses included (§17) |
| 6 | Agent demo | 3 of 3 on the RTX 5080 and 3 of 3 on the RTX 4090 (§18) |
| 7 | History | superseded by the owner (2026-10-16): `main` keeps the full history; the squashed line is archived (release §20). The history's private strings were scrubbed in place (§20); v0.1.0 released privately (§21) |

**Carried CI items** (plan §3.5, §3.6; release §9 step 10):

| item | disposition |
|---|---|
| `no-arch-branches` (design invariant 10) | **deferred to v1.** The core is covered by `check_core_denylist.py`; std and other shared units by review and the import contracts (no plugin imports another). A scan of std at the release found no `model_type` or architecture branch; the GGUF tokenizer keeps a table of pre-tokenizers keyed by the file's `tokenizer.ggml.pre`, as llama.cpp does — data, not a branch. A lint over std (the denylist's names, with an allow-list for that table and docstrings) is v1's |
| `reference-provenance` | **closed for v0.** Each unit's oracle (`reference.py`) is inside its unit directory, so every lock's `src` pin (and `sem` where declared) covers it; `check_locks.py` re-reads every lock, and `--release` fails when a newest lock does not pin this tree's sources, a changed oracle included. Loading the oracle from a reviewed commit by `sem` (design §4.6) matters once an untrusted candidate can edit code: it comes with v1's self-improvement layer |
| `isolation-check` (propagate on trusted GPU runners) | **deferred to v1** (it needs scheduled GPU runners per class). In v0 it is a manual step: every lock change was propagated on the class's desktop with snapshots ×3 (§16, §19), and `check_locks.py --release` holds every newest lock to this tree. Step 10 found what such a runner must handle: one class's trace can differ between two desktops of the same GPU (the RTX 3090's 27B, §19.1) |
| the IPC IDL (design §7.8) | **deferred to its trigger** (a native frontend, design §12). The IPC records (`EngineRequest`, `TokenDelta`, `Abort`) are frozen in ABI 1.0's listing, so `check_abi.py` already fails on any change to them; the generated IDL file adds nothing until a second implementation reads it |
| CPU-only GitHub Actions run | **prepared:** `.github/workflows/ci.yml` runs `run_all.sh` and the CPU tests (707 passed, 579 skipped locally without a GPU); it runs once the repository is published (step 11), not before |

Decisions: the 27B locks' context raised to 49,152 (lead, after §18's ≈ 31K side requests); the FlashInfer prebuild
fixed and every lock re-propagated (§19.2); MTP off and `chunk_with_decode` 0 on the 8B / 30B locks stay as decided at
step 7 (README, Known limitations). Found on the way: the prebuild left every FlashInfer module to compile again at first
use; an RTX 3090 desktop records another 27B trace than the one the lock was written on; the hub listing failed once
with an HTTP error while four desktops listed it within minutes. Next: step 11 on the owner's go (§8 of `docs/dev/release.md`).

## 9. Kill / pivot criteria

| When | Measure | Pivot if |
|---|---|---|
| S6 spike | CPU handshake inside a FULL graph on a desktop host | seam does not hold → redesign the graph/CPU seam before the core ABI freezes |
| M0 | decode + mixed-trace TTFT/TPOT vs mini-sglang; CPU/step vs nano-vllm; core LOC | < 0.9× after two weeks of perf work, or core > 6k → move per-token input prep to GPU kernels and cut core scope before continuing |
| M0.2 | core changes needed for MoE; approvals per week from propagation | > 1 core ABI change, or > 3 approvals/week → abstraction or machinery is wrong; simplify |
| ~~Before the release freezes the ABI~~ — **retired by the owner (2026-10-14)** | legibility benchmark (agent cost to add a model vs a mini-sglang fork). An exploratory 1 + 1 pilot passed on both sides at ≈ 1.4–1.8× Holon's cost (one run each, within noise); Holon's advantage is isolation (no shared code touched), not agent cost per model (`docs/dev/release.md` §4.0; record `docs/dev/evidence/legibility_pilot_2026-10-14.json`) | — |
| Any | propagation sweep time; approvals/day | > 30 min or > 1/day → async propagation (design §4.6 trigger) |
| M0.1 / M0.2 / M0.3 | GGUF decode **and prefill** tok/s vs llama.cpp on the same card and quant (RTX 5080), dense and MoE | < 0.8× on either after a perf pass → fix the GGUF kernel path (ported i-quant `mmq` or own Triton kernels for the slow types) before adding features |
| v1 offload | MoE larger than VRAM, same file and card: decode tok/s vs Strata on Qwen3.8-Flash-Next (RTX 5080 / 5090), vs Project Maya on GLM-5.3-Flash (RTX 5090), vs FreeToken and llama.cpp on the development vehicle Qwen3-30B-A3B (RTX 5080) (`docs/dev/v1-offload.md` §1) | < 0.8× → rework the offload path before adding features |

---

## 10. v1 and v2 (outline; detailed plans written when v0 lands)

**v1 — consumer-GPU story**
- **A full pip package** (owner, 2026-10-14: v0 ships on GitHub only, as a tagged source release; pip comes in v1 or
  v2). It needs prebuilt wheels with Holon's CUDA extensions compiled for the pinned torch / CUDA stack and every
  supported SM, a CI build and test matrix on each card class, and `pip install holonlm` serving without a local CUDA
  toolkit.
- **Expert caching/offload** (`docs/dev/v1-offload.md`, four milestones): **X** expert offload — Strata's and Maya's
  strategy set as plugins (profile-seeded VRAM cache with decayed-count swaps, LRU, static, promote-on-fetch; misses
  fetched over PCIe by default so every placement is exact, CPU compute with ggml CPU kernels as a bounded opt-in
  where it gains ≥ 5%; prefill streaming of non-resident experts; an SSD expert tier) on additive core seams,
  closing on Qwen3-30B-A3B on the RTX 5080 vs FreeToken and llama.cpp; **K** KV and checkpoint tiers (pinned RAM /
  SSD under the prefix index, exact, deterministic resume); **FN** Qwen3.8-Flash-Next (QSA + indexer, PLE n-gram
  table, hyper-connections; `docs/dev/v1-flash-next.md`; after the MoE prefill track, which it depends on; Qwen3.6-35B-A3B
  is optional later evidence for its shared-expert units, off its critical path) compared with Strata; **GLM** GLM-5.3-Flash (MLA + DSA
  indexer, KDA, mHC) compared with Project Maya (owner, 2026-10-17). Qwen3.5-122B-A10B is dropped.

  **X status (2026-10-18): closed, acceptance met with the recorded shortfall** (FreeToken prefill at 4K / 32K).
  Design and evidence: `docs/dev/v1-offload.md` (rev 4.5, panel-clean; §13 step 0's measurements and decisions, §14 the
  build record per step, "Step 8, part 2" the close); records `docs/dev/evidence/x0_*` … `x7_heldout_*`,
  `x8_close_rtx-5080_2026-10-18.json`.

  | # | Result |
  |---|---|
  | 1 | Plugins: F11 `lfu` (the default), F1 `static`, F2–F3 `profile_decay`, F4 `lru`, F5a, F5b (`plan[n]`), F7 (the prefill ring), F9 (SSD tier); held out after the std API tag, plugin-only: F10 promote-on-fetch, A1 tail skip (`approx`), a page-cache tier |
  | 2 | Exact by default: every placement and policy byte-identical to all-resident (A5000; cross-placement identity ×3 on the RTX 5080); F5b `bounded` (L2 passing against the path-aware floor, run-identical ×3) on the A5000 and the RTX 5080 |
  | 3 | Gate, Qwen3-30B-A3B Q4_K_M on the RTX 5080. Natural fit (52.7%): decode vs FreeToken 1.06 / 1.04 / 1.02× at 1K / 4K / 32K, vs llama.cpp's pinned cache 1.19 / 1.23 / 1.10×, its static splits ≥ 1.79×. Capped fit (25%, F5b +11.7% by tune): FreeToken 1.20 / 1.04 / 1.06×, the pinned cache 1.37 / 1.30 / 1.14×; F1 ≥ 0.97× llama.cpp's static split at both fits. **Shortfall, accepted by the owner:** prefill vs FreeToken 0.92–0.93× at 4K and 0.87–0.88× at 32K (≥ 2.1× every llama.cpp arm) |
  | 4 | Program bars (Strata, Project Maya): FN's and GLM's |
  | 5 | Memory: exact pinned host pools; pinned splits refused with a report (host pools at startup, a VRAM arena at its first launch) |
  | 6 | Core: ABI 1.2 (S0–S5) and 1.3 (row kinds), each toy-proven; 4,603 / 6,000 lines (+355) |
  | 7 | Locks: 22 of 22 propagated once and approved (16 dense bitwise; 6 MoE moved by the bounded router, L2 passing); the RTX 5080's natural-fit offload lock. The capped F5b lock's verdicts pass, but it is not written (escalated: no tool writes an F5b lock, and S5's lookup would make it the AVX-512 RTX 5080's default) |

  Decisions: `lfu` the default (M6's replay, confirmed on the 5080); F5a by default, F5b only where tune and the
  rows gain ≥ 5% (the capped fit; −6% at the natural fit); `ring_copy` `dma`; the profile a warm start only; the
  FreeToken prefill shortfall accepted (owner, 2026-10-18). Found on the way: placement invariance needed two vendor
  patches (forced tiling, a compact id helper); prompt-time admission and two-phase lending for host policies stayed
  deferred; F10 showed the std API cannot log a spare (the std minor below); the AVX-512 `ggml_cpu` module never
  loaded after prebuild (fixed at the close); Holon's offload decode sat 1.3–3% below step 4's at the closing code —
  bisected on an A5000 to step 6's CPU share phase in `moe_resolve@1`, run under F5a too, and fixed (`b45e86f`; on
  the 5080 decode is back at step 4's numbers, and the offload lock is propagated, `8615e26`). Next: K, FN (its MTP-on rows need the aux-model item below), GLM; the follow-ups below.

  **K status (2026-10-20): closed, acceptance met** (3a's SSD cells beside decoders by the owner's option 2).
  Design and record: `docs/dev/v1-kv-tiers.md` (rev 8.5, panel-clean; §13 the build record per step, the panels'
  reviews, "Owner decisions", "Close (2026-10-20)"); records `docs/dev/evidence/k0_*` … `k6_close_propagation_2026-10-20.json`.

  | # | Result |
  |---|---|
  | 1 | Plugins: `std.state_tier` (pinned host level, the SSD level, a virtual clock for loads), `branch` / `answer` checkpoint policies, `evict.root_pin`; held out after the tag, plugin-only: `state_tiers.zlib` (a `Level`), `policies.last_turn` (its finding: `SeqView.matched`, added in ABI 1.4) |
  | 2 | Exact: tier invariance and run-identity through host and SSD (A5000; the 27B pair on the RTX 5090), the restart check, the null test, the policies bounded (KL p99 split by wave), timing plants on GPU |
  | 3 | Gate, Qwen3.8-27B on the RTX 5080 / 5090: 3a resume from RAM / SSD within the link-rate bars (SSD beside decoders on the host's tuned rates, post-hoc: the default rates' clock is conservative), 3b gaps 1.000× / 1.022×, `agent_park` TTFT 0.047× VRAM-only and throughput 2.26×, 0.122× `llama-server --cache-ram` (sized to serve the trace), 3e first-turn TTFT 0.017× with `branch`, 3f restart 450 ms (5-resume median), 3h tier overhead 0.96× roomy; 3g reported (26.1% against ≤ 10%) |
  | 4 | Memory: exact host pools; attach refuses floors, a staging pool below `max_seqs` + 1, and names `--host-memory`; a set `recurrent.checkpoints` is required |
  | 5 | Core: KS1–KS5 and `SeqView.matched` in ABI 1.4; +337 code lines over `d659b2b` (was `b5b1e7f`; the owner's cap); the post-tag follow-ups `a77a1a2` (`branch_at` kept; was `39abbcb`) and `5739f8c` (`SeqView.matched`; was `e1ae0f7`) |
  | 6 | Locks: 23 of 23 propagated once and approved, 22 traces byte-identical; the 27B agent locks take the tier (`rtx-5080/13` at `max_model_len` 40,960, `rtx-5090/7` at 49,152), launched with `--host-memory`. The RTX 5080's was re-propagated at the close review: at 49,152 (`12`) its staging margin was ≈ 90 MB, too thin to ship |

  Decisions: `answer:1` on by default (K-M1); the owner's cap +337 and 3a's option 2; `llama-server` sized to serve
  `agent_park` for 3d (the matched-KV reference fails). Found on the way: a staging pool could fall to 0 units
  silently (now refused with a tier, required when set, warned when the default); `branch_at` changed across
  preemption (kept); the clock's write lane outlasts the drive's real writes at the default write rate (3a's miss);
  two desktops lost their GPU mid-run. Old → new SHA maps of `main`'s rewrite are kept with the development archive. Next: FN, GLM.

  **FN status (2026-10-24): closed, every gated row at or above its bar.** Design and record:
  `docs/dev/v1-flash-next.md` (§17–§21 the build and speed record, §22 the close, §23 the last speed round); records
  `docs/dev/evidence/fn*`, the close in `docs/dev/evidence/fn_close_final_2026-10-24.json`. The branch was replayed onto `main` to drop a
  private name from one merge message: the old → new SHA map is kept with the development archive.

  | # | Result |
  |---|---|
  | 1 | Qwen3.8-Flash-Next end to end on 16 GB (RTX 5080, IQ2_XS) and 32 GB (RTX 5090, IQ3_S): QSA + indexer, hyper-connections, the PLE table in host RAM or on SSD (`std.tiered.rows@1`), GDN's out gate, the MTP head (its experts through the offload store) |
  | 2 | Accuracy by the owner's method (§18): the tiny model against HF; GPU self-consistency (gate c, MTP bars tightened, two plants); 72 hard items vs Strata (5080 70 = 70, 5090 72 vs 70; degenerate items judged by pooled rates, owner 2026-10-24); the PLE / QSA cover |
  | 3 | Exact: the offload store byte-identical to all-resident (RTX PRO 6000); run-identical ×3 and cross-placement identical on both bar cards; the PLE tier RAM vs SSD identical |
  | 4 | Bars vs Strata (D11, 8 prompts × 2 rounds; 1K / 4K / 32K): decode 1.09 / 1.09 / 1.07 (5080), 1.17 / 1.14 / 1.11 (5090); MTP decode 1.09 / 1.14 / 1.12, 1.07 / 1.00 / 1.00; prefill 1.09 / 1.22 / 1.02, 1.00 / 1.23 / 0.99 |
  | 5 | Core: ABI 1.5; +49 code lines over FN's base against the design's 47 (`ActivationLender` a fourth seam): for the owner's sign-off |
  | 6 | Locks: FN's `rtx-5080` and `rtx-5090` (`max_seqs` 1; L2 against step 5's golden and both kernel paths' floors, `compare` taking one floor per path); every other history propagated (L2 passing, then advanced byte-identical at the final tree) |

  Decisions: the bars are tok/s ≥ Strata, MTP included (owner, 2026-10-24); not shipped: the CPU split and budgeted
  admission (they lose on the bar cards), the hole fill, the layer-ahead prefetch; one step size per card (the
  5090's 5K at 0.985); `max_seqs` 1 in FN's locks (more sequences cost the expert cache, §23). Found on the way: the
  split fetch waiting behind the hits' kernel (a high-priority stream, +5% MTP); THP host pools (+13% PCIe copy rate);
  a GDN sub-chunking change that overran the activation reserve with two prompts in a step (an illegal address on
  the 5090; fixed, and `plugins/tests/test_reserve.py` now checks every step against the reserve). Next: GLM.

  **GLM status (2026-10-31): closed; mode (i) meets every bar, mode (ii) (a 64 GB host) misses decode at 4K and 32K
  (a recorded shortfall).** Design and record:
  `docs/dev/v1-glm.md` (§13 the build and speed record per step, D8a–D8x the exclusive tiers' build); records
  `docs/dev/evidence/glm_*`, the close in `docs/dev/evidence/glm_close_2026-10-31.json`. Merged with auto-config
  (`docs/dev/v1-auto-config.md`) on the release branch, one propagation round for both.

  | # | Result |
  |---|---|
  | 1 | GLM-5.3-Flash (`models.glm5_next`, text only, Maya's GGUF: MLA + the DSA indexer, KDA, mHC, the SwiGLU clamp) on 32 GB (RTX 5090) and 16 GB (RTX 5080, mode (i)); its MTP head unused (D7) |
  | 2 | Accuracy by the owner's method: the tiny model against HF on the CPU and its Q8_0 copy on the GPU; GPU self-consistency (c), the cover (f) and 72 hard items (d: Holon 69, Maya 69, the RTX 5090); the locks pass L2 in its reference form (D15a: the RTX PRO 6000's bf16 references). On the shipped tree: (c) passes on both cards (KL mean 0.056–0.060, p50 0.0043–0.0048), (f) passes on both; (d) last run at step 7 after the DSA attend's 3-dot chunked form, a decode numerics change (69 / 72 each); since then the decode path changed only by copies and placement |
  | 3 | Exact within a card (acceptance 2 as restated, owner Q13): run-identical ×3 and byte-identical across fits, policies, lending, the ring and RAM short; the offload store against all-resident on the RTX PRO 6000; across cards a KL reference only. On the shipped tree: both locks run-identical ×3, and on the RTX 5090 mode (ii) as the spill gives it byte-identical to the lock (2,157 steps) |
  | 4 | Bars vs Project Maya v1.1.27 (D11, RTX 5090, 1K / 4K / 32K, 5 rounds): mode (i) decode 1.178 / 1.106 / 1.052, prefill 1.077 / 1.017 / 1.074; mode (ii) at a 64 GB host (64 GiB enforced for both engines) decode 1.040 (0.985) / **0.982 / 0.923** (0.897), prefill 1.096 / 1.025 / 1.248 (medians of the rounds; means in parentheses). Against Maya's checkpoints-off arm (its faster 32K prefill, earlier sessions: not the same session) 32K prefill ≈ 0.99 / ≈ 0.94. **Shortfall:** mode (ii)'s decode after a long prompt — its first 32 tokens read from the SSD the experts the prompt displaced from RAM, where Maya's one-pass borrow leaves part of it empty and displaces fewer |
  | 5 | Memory: the RTX 5090 at 33,792 tokens with 32K steps in both modes (mode (ii) under an enforced 64 GiB step); the RTX 5080 at 33,792 in mode (i), 8K steps without a loan |
  | 6 | Core: GLM's +1 code line and 2 changed (`platform.peak_memory`, owner 2026-10-26); ABI 1.5 kept; 5,230 / 6,000 with auto-config and its OOM fix (+11: pool state built on first use, a startup SIGKILL classed as a memory failure; `docs/dev/v1-auto-config.md`) |
  | 7 | Locks: `rtx-5090` and `rtx-5080` (`tune --new-model`; the grammar processor); mode (ii) is the GLM spill on the RTX 5090 lock (`plugins/holon_plugins/models/glm5_next/deploy.py`), not a lock; every other lock propagated once at the close, byte-identical, and the RTX 5090 lock approved once for its loan options |
  | 8 | Tests: **shortfall, accepted (coordinator, 2026-10-31):** the default run 301 s against `main`'s 283 s (+6.5%, 4 workers, the same host back to back), after the MoE engine tests were split by topic, their plants made `slow` and merged onto shared models; the rest is GLM's clean controls of the exclusive-tier store (the MoE engine files 162 s of worker time against 66 s) and the new KDA / DSA kernel tests (+22 s). The full suite (`-m ""`) runs every plant: 2,061 passed |

  Decisions: mode (ii) ships as the spill `holon serve` takes after a start refused for host memory, not a lock
  (measured on one RTX 5090 at a 64 GB host); the loan options provisional (the measured loan rule below); MTP and K4
  deferred. Found on the way: a side stream's block released with no event (the illegal address, step 6); a generic
  `torch.Stream`'s `wait_event` ignoring a CUDA event (the fence audit); torch 2.11's `MemPool.snapshot()` corrupting
  the host heap; the exclusive tiers' I/O worker's error word unwatched (fixed at the close); GLM's signed top-k slowing
  FN's (a constexpr). Next: the follow-ups below (the measured loan rule, the spill sized from the host budget,
  `cpu_task@1` fail-stop, D8x's views).

  **Auto-config status (2026-10-31): delivered with GLM's close.** `holon serve <model>` takes no hand-set
  numbers. It derives the host budget, the GPU slack and the lock's files (routing profile, MTP pack) at start, and
  after a refusal for host memory it falls back to a spill entry. Design and record: `docs/dev/v1-auto-config.md`
  (rev 3, the panels' findings in §11, the §9 record). Merged with GLM on the release branch, one propagation round
  for both.

  | # | Result |
  |---|---|
  | 1 | Bare starts (§9.1): every model with a lock serves on its lock, with no flags, on the RTX 5080 (9 models) and the RTX 5090 (7). The cards read as headless. A missing MTP pack serves without speculation, with one warning |
  | 2 | Speed (§9.2, §23.7's rule): the automatic arms against the hand-set ones pass 13 of 13 judged rows on the RTX 5090 and 23 of 25 on the RTX 5080. The two misses are shipped profile against `--auto` at 4K / 32K decode (0.9995 / 0.9994 ± 0.0002), from byte-identical profiles. Experts cached: 26.52% against 26.23% hand-set (RTX 5080), 48.40% against 48.07% (RTX 5090). A cold start (no profile) runs at 0.994× / 0.979× of decode. Serving without the MTP pack costs 24–37% of decode at 1K–32K |
  | 3 | RAM (§9.3, capped steps, cgroup v2): the 27B tier shrinks to fit 18 GiB (16.0 → 11.1 GiB on both cards) and serves; under the cap, `agent_park` loses 12% of throughput and its TTFT p99 goes from 1.29 to 7.03 s (RTX 5080). The 30B offload lock starts in 32 GiB with 6 GiB used elsewhere (budget 19.1 GiB). Every run kept the lag probe within its bar. |
  | 4 | The OOM fix (§9.4, the release head): Qwen3.8-Flash-Next was OOM-killed four times under a 64 GiB or a 41 GiB cap. The cause: a 27 GiB shared-memory bounce buffer for the PLE table, plus ≈ 12 GiB of a pool's per-unit bookkeeping outside the budget. Both are fixed. A start killed by SIGKILL now counts as a memory failure. On the RTX 5080, with no OOM kill: 64 GiB on network storage refuses once and names the shortfall; 64 GiB and 41 GiB on a local SSD spill and serve. The same holds on the RTX 5090, where 96 GiB with 10 GiB used elsewhere serves on the lock. The spill costs 60 / 71 / 71% of prefill and 2% of decode on the RTX 5080, and 66 / 80 / 81% and 2–3% on the RTX 5090 (1K / 4K / 32K). The spill note's older RTX 5090 figures (−16 / −26%) are stale |
  | 5 | Core: ABI 1.6 (`Spills`, `HintsSources`, `TierCtx.host_left`, `OutOfUnits` in the API); +211 code lines, 5,230 / 6,000 |
  | 6 | Locks: none of its own. The release branch's round advanced all 27 locks |

  Owner decisions (2026-10-31):
  - **No swap:** not a criterion. Large-memory PCs usually run without swap, so Holon never relies on it: what does not
    fit in RAM goes to disk directly (the SSD tier, read from the checkpoint). The capped runs hold the budget with no
    OOM kill.
  - **Core +211 lines** (5,230 / 6,000): accepted.
  - **The 1 GiB reserve** on a shared or display card (256 MiB on a headless one): accepted.
  - **The doomed-build memo:** not added. The measured doomed build is 58.9 s on the RTX 5080 and 50.9 s on the
    RTX 5090, under the 60 s threshold.

  Follow-ups:
  - the deploy slot or auto-tune library (D6's seam);
  - a spill that sizes `moe.ram` from the host budget — **delivered** (`docs/dev/v1-glm-ram.md`);
  - the four ac-oom minors — **delivered** (`docs/dev/v1-fail-stop.md`):
    1. a refused start prints the engine's traceback before its one-line reason;
    2. Ctrl-C ends `holon serve` with a KeyboardInterrupt traceback;
    3. `files.read`'s bounce windows are shared anonymous maps (shmem), where private ones would read as anon;
    4. SIGKILL at startup is taken as the OOM killer without checking the cgroup's `oom_kill` count (a user's
       `kill -9` would also count as a memory failure).

  **Fail-stop status (2026-11-01): delivered.** Three plan §10 follow-ups as one small milestone
  (`docs/dev/v1-fail-stop.md`): `cpu_task@1` fail-stop by construction (its own error word, raised at the commit), a
  start-refused engine releases what it built (the exclusive store's move thread no longer leaks it), the four ac-oom
  minors and the executor's always-zero memory-note term. Core +36 (5,230 → 5,266). Cleared by A; released with
  RAM-adapt, one lock round for both.

  **RAM-adapt status (2026-11-01): delivered.** GLM serves on any host from its working floor up
  (`docs/dev/v1-glm-ram.md`): `moe.ram=fit` sizes the RAM tier from auto-config's host budget in std (one expert
  fraction for every class, solved once at build, refused below the floor, warned below the knee), the spill hook gets
  the card, spills merge first-setter-wins, std's generic spill is a real one for every offload lock, a RAM-short
  drafting lock serves without speculation. On one RTX 5090 (capped, zero OOM kills): speed rises with RAM from 48 to
  80 GiB, flat to the lock from ≈ 88 GiB; at 64 GiB at or above the close's mode (ii); the knee 72 GiB. Byte-identical
  under `exact.py` on GLM (RTX 5090 and 5080), Qwen3-30B-A3B and Flash-Next. Core +12 (5,266 → 5,278), ABI 1.7.
  Cleared by A, B and C. Open: the RTX 5080's tuned set (D7).
  **Qwen4-35B-A3B status (2026-12-07): closed; every bar met but decode on the 24 GB cards against Strata's
  CPU-assisted default and the RTX 5090's MTP decode at 1K / 4K (a recorded gap).** Design and record:
  `docs/dev/v1-qwen4-35b.md` (§12 the build and speed record). The 24 GB cards' gap is mostly kernel time and, with
  MTP, verify width and draft count, with expert misses a minority: they cost 0.15–0.25 ms of a 10–11 ms pass on the
  RTX 3090, and the RTX 4090's GPU waits 0.18–0.29 ms a pass on expert I/O; Strata's CPU pool mostly recovers its own
  PCIe path's cost (bundle C,
  `docs/dev/v1-decode-path.md` §2.2; bundle C closed with its bars not met, §11).

  | # | Result |
  |---|---|
  | 1 | Qwen4-35B-A3B (`models.qwen4_exp`, generalized from Qwen3.8-Flash-Next: unsloth's UD-Q4_K_XL as published, the in-file MTP head, text only) on 16 GB (RTX 5080, offload), 24 GB (RTX 4090 and RTX 3090, offload) and 32 GB (RTX 5090, resident) |
  | 2 | Accuracy by the owner's method: the tiny models against HF on the CPU; GPU self-consistency (c) and Holon against llama.cpp's logits (e) on the final numerics, both pass (defaults and the RTX 5090 lock's options); the locks pass L2 in its reference form (D15a, the RTX PRO 6000's bf16 references) |
  | 3 | D11 against Strata `209be8e61` (S-rec gated): RTX 5080 12 / 12 cells pass; RTX 5090 10 / 12, MTP decode at 1K / 4K 0.958 / 0.924 a recorded gap (a verify pass 5–6% longer, all kernel time); RTX 4090 prefill passes, decode below S-rec at off 4K / 32K and MTP 1K / 32K (mostly kernel time; with MTP, verify width and draft count), against S-gpu every cell passes (1.001–1.131); RTX 3090 prefill passes, decode below S-rec (mostly kernel time; with MTP, verify width and draft count) and against S-gpu 1.005 / 0.946 / 0.957 off, 1.020 / 1.017 / 1.084 MTP |
  | 4 | Core: C1 (`gc.freeze()` in the engine process, `ipc.serve`) and C2 (the step prologue's launches 113 → 63 per MTP pass, bitwise), both approved by the owner; 5,342 / 6,000; one new contract (`op.sigmoid_gate@1`) |
  | 5 | Locks: `rtx-5080`, `rtx-5090`, `rtx-3090` (`tune --new-model --reference`, the grammar processor, MTP), `rtx-4090` (tuned from the RTX 3090's lock, L2 in the reference form); every other lock of those classes propagated byte-identical at the final code; the RTX 3090's Qwen4 trace differs between two desktops (as the 27B's), the lock carries the rounds' desktop's |
  | 6 | Open: the RTX 3090 cross-desktop trace (not the build, not the drafter; `docs/dev/v1-qwen4-35b.md` §11), the follow-ups listed there |
  **Qwen4-35B-A3B agent locks status (2026-12-11): locks written; the D7 and D9 core diffs await the owner.** Design
  and record: `docs/dev/v1-qwen4-agents.md` (§9).

  | # | Result |
  |---|---|
  | 1 | Retention bug traced and fixed in core (D1, `89770232`): VRAM payloads were evicted in their entries' match order, not by their own use; +8 lines, a toy-kind test that fails on the old order; 5,381 / 6,000 |
  | 2 | Locks for the RTX 5080, 4090, 3090 (offload) and 5090 (resident): `max_seqs` 2 / 2 / 2 / 4, MTP k = 2 (measured against 3 on every card), the host state tier (8 GiB, half pages; 4 GiB on the RTX 5090), `prompt_end,branch` checkpoints, step sizes kept; each tuned with `--clock`, run-identical ×3, L2 in the reference form on both sets; `bounded --policies` passes at the new tables; the 27 other locks D1 outdated advanced byte-identical, `check_locks.py --release` passes |
  | 3 | Agent bench at the locks (3 rounds): Holon / Strata's fastest arm 0.852–0.860 (RTX 5080), 0.846–0.854 (4090), 0.867–0.885 (3090), 0.826–0.827 (5090); 44–49% less wall than the one-sequence locks on the RTX 5080, 4090 and 5090 |
  | 4 | D11 at the locks: no cell below its record on the RTX 5080, 4090 and 5090 (the RTX 5090's MTP decode at 1K / 4K now 0.987 / 0.971); the RTX 3090's rule misses on four prefill cells against a throttled record, while the old and new locks measure 0.998–1.003 of each other on the same day: accepted by the owner, the rule and record kept |
  | 5 | Host RAM: 43.5–43.8 GiB on the offload cards (from ≈ 36), 19.0 on the RTX 5090 (from 15.0); the RTX 3090 lock starts under a 51 GiB budget (a 64 GB host's) with its full tier |
  | 6 | The owner's rulings: D7 deferred (a reply's end waits one prefill step at `max_seqs` 1 or when constrained; a README limitation); D9 applied (`a4e9de13`: the spill entry serves without the tier, so a RAM-short host starts with no flag) and every lock propagated again. Open: `tune --clock` sampling the lock's own step; v1-long's single-sequence ΔPPL in L2 |
  **Qwen4-35B-A3B prompt lookup status (2026-12-11): built; the RTX 5090's lock drafts with it, the RTX 5080, 4090 and
  3090 fail acceptance 3's decode (escalated; MTP locks, the hybrid opt-in).** Design and record:
  `docs/dev/v1-qwen4-lookup.md` (§11).

  | # | Result |
  |---|---|
  | 1 | `drafters.hybrid` (MTP, with the device lookup taking a row over where it agrees with MTP's first draft, wide past k on 9+ tokens of agreement), `std.spec.cost_k` (wide at one running request where a copy pays, at the lock's measured `spec.cost`), `tune --spec-cost`; one core seam (`DeclaresVerifyTokens`, a verify step's most tokens; ABI 1.11); `bench/edit_trace.py`, `offload_ctx.py compare` |
  | 2 | Edit trace, hybrid / MTP (two sets): RTX 5080 1.23 / 1.28, 4090 1.32 / 1.36, 3090 1.20 / 1.26, 5090 1.34 / 1.37 (width 13: 1.40 / 1.45); rewrites 1.69–1.95 |
  | 3 | Ordinary text (1K / 4K / 32K, capped pool): RTX 5090 0.984–0.997, pass; RTX 3090 32K 0.960–0.962, 4090 1K 0.976–0.977, 5080 4K / 32K 0.972–0.974, lowest cells 0.93–0.94 (likely the narrow take-overs; S11 inconclusive): fail |
  | 4 | Agent bench: RTX 5090 pass (wall 0.4–2.4% less); the RTX 4090's TTFT borderline, the 5080's below 0.95 in two rounds of three; expert cache lost 93–167 MiB on the offload cards (bar 256) |
  | 5 | Locks: all 31 heads propagated byte-identical ×3 at the core seam; the RTX 5090's hybrid lock (width 7, `spec.cost` 1.22); width 13 passes too and D7 picks it, escalated (thinner acceptance 3 margins: lowest cell 0.953) |
  | 6 | Open: a rule without narrow take-overs (S11: it keeps the held-out set's edit gain, loses set a's; the prose loss unconfirmed); the prefill-only pass's 1K bias on the offload cards; the graph estimate's double count (its own milestone) |

  **Graph memory status (2026-12-12): built; acceptance met, two bars by coordinator ruling.** Design and record:
  `docs/dev/v1-graph-mem.md` (§1, §11).

  | # | Result |
  |---|---|
  | 1 | The start's CUDA graphs priced exactly (D1: the price equals the capture's growth, on one capture stream: 88 MiB on the Qwen4 MTP locks, where `main` counted part of the memory twice), keyed by reach and all captured at the start (D2), never captured while serving (D3: a miss runs eagerly, counted in `graph_misses`), split into a forward graph per shape and tail graphs per sampler variant (D4), width-1 graphs only where the draft policy can answer 0 (D5: `ks()` declares it, `Executor.fit_k`); toy-kind proofs, core 5,453 / 6,000 |
  | 2 | Qwen4 expert cache: RTX 3090 +155 MiB, 4090 +149, 5080 +79–91 (under the +100 estimate: accepted by the coordinator, `main`'s double count is smaller there); the RTX 5090's pools +79–98; every head's pools ≥ `main`'s (+9 to +288 MiB, 31 of 31) |
  | 3 | 31 heads advanced byte-identical ×3 on the four classes; serve-check digests equal `main`'s within the snapshot's reach; decode 0.998–1.004 (Qwen4, 1K / 4K / 32K), the RTX 3090's Qwen3-8B at 48 sequences 0.999 by decode steps (holon_tg's whole-call timer spread ±4% a round on that card; the extra launch measured at no resolved cost); 1K prefill 1.003–1.030 on the offload cards (the RTX 3090 needed 6 rounds: 0.978 after 3) |
  | 4 | Serve check on every card: no capture and no eager step while serving, growth = price; the RTX 5090's hybrid serves 11–17 MiB under its slack (an 8K-token two-row eager prompt step: 20 MiB of default-stream fragmentation under the branch's layout, which `main`'s double count covered; accepted, option (a)); the plant `k_zero_undeclared` fires; D1 alone fails |
  | 5 | `bench/holon_tg.py`: both calls of a repetition take the same prompts (its old timer leaked a depth's prefill into the decode figure) |
  | 6 | Open: the activation profile on the served layout or a measured fragmentation allowance (the RTX 5090); the single-row `cumsum` (sampled requests reproducible up to one id); grammar-constrained requests reproducible up to their admission step (xgrammar's compile timing, unchecked) |

  **Muse Glimmer 1.5 status (2026-12-20): closed, text-only v1; the drafter in the RTX 5090's lock (the follow-up);
  NVFP4 / Q8_0 and the benchmarks deferred.** Design and record: `docs/dev/v1-muse-glimmer.md` (§1 acceptance as delivered, §4 the
  judge's verdicts, §8 the speed record, §9 the follow-ups).

  | # | Result |
  |---|---|
  | 1 | Muse Glimmer 1.5 30B (`models.muse_glimmer`, derived from `models.qwen3_5`, GGUF only, text only): unsloth's UD-Q4_K_XL as published; sliding and full attention layers, the sandwich block (`std.blocks.sandwich@1`), the `muse@1` / `atem@1` chat protocol for OpenAI and Anthropic clients |
  | 2 | Accuracy by the owner's method: the tiny model against HF on the CPU, GPU self-consistency, Holon against llama.cpp's logits and against transformers bf16 on the same weights, the 72 hard items; all pass (§4). The benchmarks (2(g)) deferred |
  | 3 | Speed against llama.cpp on the same file: every decode and prefill cell passes on the RTX 4090, 3090 and 5090 (§1.5, §8) |
  | 4 | Locks: `rtx-5090`, `rtx-4090`, `rtx-3090` (UD-Q4_K_XL, L2 in its reference form); the other locks advance in the coordinator's shared propagation round. The follow-up: D12's rule passed on the RTX 5090 (2.26×, CI [1.92, 2.62]), whose `2.lock` drafts with DFlash2 at 262,144 (`3e5cc279`); the 24 GB cards stay plain (the drafter by flag, at the cost of context) |
  | 5 | Core 5,884 → 5,901 / 6,000: D12's hub sources (+9), `BuildCtx.allocated()` (+6, ABI 1.15) and the shared round's `Engine.add` checks (+2) |
  | 6 | Open: 262,144 on an ECC-off RTX 4090 (none available), a corpus in Muse's tokenizer for tune's draft-length A/B, D9's NVFP4 GGUF (refused at load) and Q8_0, 2(g) (§9) |
- **Required staging units and a short card** (panel, K's close): when the staging units are in a pool's minimum
  (a state tier's, `max_seqs` + 1), a shortfall should come out of the context instead of refusing the start. Checked
  at the close review: a served start already does (`clamp_context`: `rtx-5080/12.lock` at a 2.79 GiB state budget
  serves 41,920 tokens, staging 5 kept); the engines that do not clamp refuse (`OutOfUnits`, the KV pool below the
  lock's length): propagate's L2 and the judge's snapshot, which verify a lock at its own length, as at the close's
  propagation. Generic, a later core round. Until then the RTX 5080's 27B tier lock is at 40,960 tokens for margin.
- **F5b locks** (`docs/dev/v1-offload.md` §14, step 8 part 2): `propagate`'s L2 scores a lock's own settings, which F5b's
  path-aware floor refuses (one token per step), so no tool writes a lock with a CPU split; and S5's lookup ranks a
  tier-carrying lock first, so a benchmark deployment (the capped fit) would become a host's default. Both are the
  lead's decision before an F5b lock lands. Until then `scripts/ci/check_locks.py` refuses any lock whose class carries
  a CPU tier (`<gpu>+x86-…`): one committed by hand would silently become the default of every host of that tier.
- **A decode-run L2 in propagation** (panel, X's close): `propagate` scores prompts in chunks, so its L2 cannot see
  kernels that run only in decode (the router's `moe_router@1` kept `moe_topk@1` in the chunks; step 8 part 2). Locks
  whose decode-only kernels changed need an L2 over a decode run — Tier B at the mmvq step size, or one token per
  step — before they are approved.
- **Tune's F5b benchmark is biased** (panel, X's close): one prompt set, arms run one after another and a median of 3
  measured +5.4% at the natural fit where the interleaved rows measured −6%. Interleave the arms over several natural
  prompts (as milestone X's step-6 decode A/B did, docs/dev/v1-offload.md) before FN or GLM rely on tune's split.
- **A warm-up launch before `holon serve` reports ready** (panel, X's close): a pinned arena that does not fit is
  refused at its first launch (D4), which can be the first request's. Launch once before ready, with a test that an
  oversized pinned arena fails before the server reports ready.
- **F10 with RAM short — delivered at GLM** (`docs/dev/v1-glm.md` D8a; step 1): the spares logged (`SPARE`, `OWN`),
  the host mirror exact, F10 serving exclusive tiers (mode (ii)'s policy).
- **Auxiliary-model (MTP) experts through the offload store** (a std minor, in the FN milestone): the store refuses
  an aux model's experts today (`std/holon_std/moe/offload.py:61`: an MTP layer's sub-steps need their own row
  kinds); FN's MTP-on rows (Flash-Next IQ2_XS on the RTX 5080, `docs/dev/v1-offload.md` §7) need them. FN's step 6 also
  gives the arena store `fused` (the MTP pack's fused gate / up stacks, `std.moe@1(fused_gate_up=True)`: one piece
  per expert, gate's rows then up's); the resident store has it since FN step 3.
- **KV streaming for sparse-attention mixers (K4; owner: FN, its first follow-up after its close)**: Strata streams a
  QSA layer's KV through pinned RAM from 64K contexts (`--kv-resident`, R §3.1 C4); FN's bars stop at 32K, where
  Strata keeps KV in VRAM. Built on `std.mixers.qsa` and X's `DeviceResolver`, reading K's host copies if K's D15
  measures that cheaper; GLM's DSA adopts it.
- **Lending and the prefill ring under exclusive tiers — delivered at GLM** (`docs/dev/v1-glm.md` D8b, D8l, D8w): a
  lent expert parked in RAM or sent to the SSD, the whole-expert tail and the activation loan under exclusive tiers.
- **Bitwise placement invariance as a term of `linear_experts_arena@1`** (a std minor): the offload store's
  exactness rests on the provider's results being slot-, arena- and grouping-invariant, which only
  `kernels.ggml_cuda`'s L0 checks today (`docs/design.md` §6.5); written into the contract, every arena provider's
  L0 would check it.
- Smaller deferrals of milestone X are listed where they were decided (`docs/dev/v1-offload.md` §14): two-phase lending
  for host-edit policies, prompt-time admission, F8, ARC, the AVX-512 tier's L0 on an AVX-512 host, PDL in the
  router, the remaining per-step kernels.
- VMM ledger + live rebalance KV ↔ experts through `quiesce` (run-identical after shrink/regrow).
- PIECEWISE graphs for mixed prefill/decode steps (mixing itself is M0.7's core budget `chunk_with_decode`, design
  §7.1; mixing verify rows is its follow-up, `docs/dev/m07-perf.md` §9); depth 2; radix PrefixIndex if profiles warrant.
- HF-ecosystem quantization: GPTQ/AWQ INT4 (W4A16), and FP8 on sm_86 (W8A16 via uint8 bit-decode; native FP8,
  NVFP4 and MXFP4 are M0.6); TP=2 on 2× A5000 (zero core diff); `update_weights`; LoRA; Qwen3.5 VLM.
- **Optional self-improvement layer** (design §10): supervisor, improve API (first-version tool set), sandbox
  container, spare-GPU evaluation, L4 + L4-confirm, canary with sampled live re-scoring. Acceptance: (1) a scripted
  or external agent promotes a tunable and a policy variant with evidence whose gain CI excludes 0; (2) a served-agent
  demo makes a judged submission end to end; (3) injected variants — wrong output, edited `reference.py`, `sem`
  mismatch at a site, `build`/`weights` override, multi-site composite — are rejected or routed to proposals; (4)
  sandbox escape tests (forbidden write/read/network) fail.
- Reuse machinery and native modules only at their triggers (design §4.6, §12).
- **A recurrent-state checkpoint at the end of each answer** (GDN hybrids, `std.state.recurrent`): today the
  `prompt_end` policy checkpoints only where a prompt ends, so an agent's next turn reuses the previous prompt but
  prefills the previous answer again, even when it is sent back verbatim. In the pi test on an RTX 5090 that answer
  was 44% of the uncached input tokens and ≈ 2% of wall time (`docs/dev/agent-test-pi-rtx5090.md` §2); the gain grows
  where templates or agents keep the reasoning in later prompts and answers are long. It needs the answer's tokens
  as the template re-renders them (a checkpoint at the last aligned position the next prompt shares) and a payload
  unit per finished request.
- **MoE prefill speed — closed (2026-10-20)** (owner, 2026-10-18; `docs/dev/v1-offload.md` §13; the design and its record
  are `docs/dev/v1-moe-prefill.md`). Offload's gate had trailed FreeToken's prefill at 4K / 32K (0.92× / 0.88×); the cause
  was mmq's launch shape, not int8 against tensor cores. Built (steps 0–5): exact larger calls per class (`pass_rows`),
  a compact grouped launch, SwiGLU fused into the gate/up store, the router per pass and larger dense calls
  (bounded), FN's needs (IQ1_M's mmq loader, Q2_0, passed buffers, tail lending, T6's 640-wide rows); D3 failed its
  keep rule and was reverted. No core diff, ABI 1.3.
  - **Final rows:** the 5080 natural-fit offload lock (re-pinned at the close) 1.850 / 1.136 / 1.005× FreeToken gated
    at 1K / 4K / 32K; the 5090 resident 1.029 / 1.008 / 1.016×; llama.cpp ≥ 1.45× resident, ≥ 2.51× offload. 18 of 18
    locks propagated, L2 passing.
  - **Owner decisions (2026-10-20):** O1 no D6 on offload locks; O3 the 4090 Q4_K_M lock at `ggml_cuda.pass_rows` 2,048;
    O5 the 5080 offload decode deviations are D3′'s and D5's routing (the code at main's numerics 1.000×), measured as
    the six-prompt geomean with the single prompt beside; acceptance 7's suite time +6% accepted.
  - **Follow-ups:**
    - the 4090 Q4_K_M lock's KV pages: at 2,048 its pool is 32 tokens (2 pages, ≈ 3 MB) short of a 23rd sequence per
      B32 / B64 wave at depth 1,024 (−3.6% / −4.4% batched decode); give ≥ 3 MB back in kernels.ggml_cuda at the next
      round that moves its source (no lock-level setting can);
    - with it, A's close review's host assert on `tail` launches (T6's clamp precondition);
    - FN-7a (FN's step 7): IQ2_S's mmq with ids on sm_89 at T = 16–32, 1.25–1.37× main's time per call;
    - sm_89's batched-decode J rule per type (one threshold, 64, today: forcing 16 helps MXFP4 / IQ3 / IQ2_XXS from 32
      tokens and costs Q4_K 5–9% at 17–48);
    - a prompt-variance term for routing-sensitive decode rows (acceptance tolerances today have only a rounds term;
      one prompt swings ±5% by routing);
    - deferred levers: D4's fused q8_1 store, attention at 4K steps, D6 on resident locks;
    - bench method: per-call A/Bs of sub-50 µs kernels swing ±1–8% between processes; read them over many
      interleaved rounds, or by SASS when the question is "unchanged".
- **The measured loan rule (GLM step 5's review and step 7's borrow, B):** an optional `ActivationLender.lend_profile(peaks)` member (an additive ABI minor, a few core lines: the core hands the lender the startup profile's measured peaks by step size, the non-lending step's it keeps as the reserve among them, and each step's largest allocation) would let the store size every step's loan from measurements — its token-independent part, its share, its largest range — and delete `moe.loan_fixed_mib`, `moe.loan_taper`, `moe.loan_largest` and most of `moe.loan_margin` (the caching allocator's room for segments stays a factor). Until then those options are provisional (their help says so; `tune` does not search them), their defaults the loan they replaced. GLM-5.3-Flash's two RTX 5090 locks set them (`moe.loan_fixed_mib` 1024, `moe.loan_margin` 1.12, `moe.loan_taper` 8192,32768, `moe.loan_largest` 0.55): `lend_profile` takes those locks' loans as its test oracle, and they move when it lands.
- **Providers declare the facts they know (GLM step 3's review, B):** kernel selection passes every fact to a provider's `supports`, so a provider that ignores a new additive fact is selected for a site that sets it; each GLM fact needed a refusal guard in six providers. A registry rule — a provider declares the facts it knows, selection refuses one it does not — makes additive facts safe by construction (a core change).
- **Contract signature hashes (GLM step 1's review, B):** `check_abi.py --write` stores a short hash of each contract's signature beside its name in `contracts.txt`, so a non-additive change at the same major fails CI (today it compares names; `moe_tiers@2` was bumped by hand).
- **Q2_0 for PyPI installs (release item, FN step 2's review):** the workspace takes gguf-py from llama.cpp's tree
  (`27c7a76`, which has Q2_0, type 42), but a user's install resolves std's `gguf>=0.17` from PyPI, whose 0.19.0 stops
  at Q1_0, so reading Qwen3.8-Flash-Next's files fails there. Before a release that serves FN: either std carries its
  own size entry for the type ids gguf-py lacks, or the floor rises once a PyPI gguf with Q2_0 exists.
- **MTP's stream hnorm vs llama.cpp's graph (FN step 3, deferred):** FN pins the pooled hnorm (D9) and checks it
  against SGLang's form on the tiny pack; llama.cpp's per-stream form needs a C++ harness over `graph_mtp` at
  `27c7a76` on the tiny GGUF. The head's `stream` parameter lands with that check, if a deployment wants LC's form.
- **One version file:** a root `VERSION` read by every distribution at build time (hatchling's version source),
  `holon.__version__` from the installed metadata, and the plan's runtime-closure hash reading `VERSION` for the
  workspace's own packages (`uv.lock` records them as dynamic). It changes the core, so it lands with the next relock
  (with the item below); until then `scripts/bump_version.py` sets every version at once.
- **Locks pin only the code that can change outputs** (kernels, model math, scheduling, sampling), not version
  strings, comments or response-reporting fields. Today a unit's `src` hashes every source file of its directory, the
  core's included, so v0.1.1 (a `TokenDelta` field for usage reporting, a comment, the version string) outdated all 22
  locks and needed a propagation round on four card classes for byte-identical traces. `src_hash` and the `holon`
  unit pin are frozen in ABI 1.0 and in every committed lock, so narrowing them (e.g. hashing the modules a model's
  step imports, without docstrings and comments, and leaving the frontend-facing records out) is a deliberate v1
  change with its own lock migration. **First step built (owner, 2026-10-21; `docs/dev/release.md` §22):** `src` scheme 2
  leaves out tests, docs, examples and `*.md`, and hashes Python by its syntax tree without docstrings (identical
  under Python 3.12, 3.13 and 3.14); the scheme is written as the pin's prefix, so a scheme-1 lock reads as outdated.
  It outdates every lock once (with the snapshot trace now scoring its long prefix-hit request, re-recording every
  snapshot) and merges just before FN's close, whose single propagation covers it. Still open: the
  version string and response-reporting fields inside the pinned modules.
- **The test and propagation process** (owner, 2026-10-21; `docs/dev/release.md` §22): locks are propagated at a release
  or a milestone's close only; a code change whose 2-run trace is byte-identical advances without L2 or an approval
  (another change with an identical trace skips L2 only), a moved trace runs L2 against the recorded goldens
  (`--snapshot-runs 3` for race-prone features); bounded checks at a release only, the exact tier audits kept; one plant per new check, on the CPU or a tiny model where possible; L0 on all three SMs for
  a Triton, FP8 or FP4 change, on sm_86 and sm_120 for a ggml-only one; memcheck for a new kernel shape and at a
  release; ABBA 3 rounds (6 only within 3% of a bar), release bars 3 rounds; the perf smoke (`bench/perf_smoke.py`)
  per change and the real-client smoke (`bench/client_smoke.py`) at each merge; `pytest` leaves out
  `slow` and `model` tests, the pre-merge full run (`-m ""`) shards over idle GPUs.
- **`cpu_task@1` fail-stop by construction — delivered** (`docs/dev/v1-fail-stop.md`; GLM, A's m1 on ea7ddd01): the provider fails open (a wait past its time
  bound, or a failed task, answers at once, every later wait too), and each consumer had to watch its error word; the
  exclusive tiers' I/O worker never did, so its timeouts left wrong bytes silently until GLM's ea7ddd01. The provider
  should carry its own error word as telemetry with a commit-time raise, so no consumer can forget it (a contract
  change: its consumers' watches then go).
- **The PLE rows' descriptor outlives a left-behind read** (fail-stop's review, A; pre-existing):
  `std.tiered.rows`' `_File.shutdown` closes the SSD table's descriptor even when the I/O worker left its
  coordinator in a read past its time bound, where the store keeps its descriptors open (`service.left`), so the
  number could be reused under a read still in flight. Check `service.left` the same way.
- **D8x's move thread: views once a move** (GLM, `docs/dev/v1-glm.md` D8x): the thread builds its landing-row and
  RAM-unit views per piece under the GIL (≈ 450 a 1K prompt), likely the rest of the launches' p99 (+1.01 ms at
  GLM's close, at the bound); build them once a move, so it holds the GIL only to index and copy.
- **GLM's minimum host RAM — delivered** (`docs/dev/v1-glm-ram.md` §12; the owner: "we need a min mem refuse"): GLM's
  spill sets `moe.ram_min` 60 GiB on every card; std refuses exclusive tiers on a host whose RAM (`MemTotal`, or a
  lower cgroup limit: `BuildCtx.host_total`, ABI 1.8) is below it, once at build, naming the minimum, the host's RAM
  and what the lock pins. A 64 GB machine (`MemTotal` ≈ 62–63 GiB) serves; 56 GiB and less are refused.
  Minor, for the next change to std's `fit` (B mr2): name the override (`--plugin-options moe.ram_min=0`) in the
  refusal's message.
- **GLM's 64 GiB 32K decode gap against Maya — investigated, not worth the complexity** (`docs/dev/v1-glm-ram.md` §11):
  after RAM-adapt the only cell under Maya is 32K decode at 64 GiB (≈ 0.93); at 72 GiB Holon is ahead. An nsys pass
  puts the exclusive tiers' in-graph bookkeeping at 2.6 ms of a ≈ 54 ms token (single-CTA promote, settle and tiers a
  layer), ≈ 0.3–1 ms of it fusable; no lever (the bookkeeping, keeping RAM through the prompt, Maya's borrow) predicts
  ≥ 3%. Recorded as structural: more RAM closes it.
- **GLM's spill sized from the host budget** (GLM's close, the coordinator) — **delivered** by `docs/dev/v1-glm-ram.md`
  §9 (`moe.ram=fit`, the spill's card, `MODE2` by card); GLM's knee measured (72 GiB, §10); open there: the RTX 5080's entry (D7).
  As it was: `glm5_next`'s spill returned mode (ii) as measured, `moe.ram` `*=0.6238` (RAM's share of the experts for
  a 64 GB host) whatever the host has. It should take
  the host budget auto-config derives (a seam the spill hook does not get today) and size `moe.ram` from it, so a
  48 GB or 80 GB host gets the share that fits it rather than the 64 GB host's. With it: pass the lock's class too
  and key `MODE2` by class (today `moe.lend_peak = require` stands for the RTX 5090's lock, the only GLM lock that
  lends: a future lock tuned with `require` on another card would get a set measured at 32 GB), and a refusal after
  the spill keeps the measured options with a smaller share (today it falls back to std's generic hint).
- **A start-refused exclusive-tier engine leaks its store — delivered** (`docs/dev/v1-fail-stop.md`; GLM's close, found by the test split): the D8x move
  thread starts in `TieredStore.after_materialize` and stops only at close, and an engine refused at its start is never
  closed, so the thread keeps the store (≈ 190 MiB of VRAM, the pinned pools) alive in that process. `holon serve`
  starts engines in child processes, so it never leaks there; in-process users (the judge, the benches) do. Start the
  thread on the first move, or close the store on a failed start.
- **RTX 3090 27B trace differs by desktop** (`c203f34`, release §19.1): the 27B lock's snapshot trace on the RTX 3090
  differs between two desktops of the same class, cause not identified; diagnose before the next 3090 propagation.

**v2 — breadth**
- DeepSeek-class: DSA indexer (page groups; GLM-5.3-Flash brings it into v1, `docs/dev/v1-offload.md` D2), V4
  compressed KV (`tokens_per_unit`) — correctness on reduced-layer configs locally, performance on datacenter GPUs.
- PD disaggregation, EP, DP-attention, PP on datacenter GPUs (H100/GB200); draft-model drafter (nested ModelPlugin).
- Tree verification, KVMem-style retrieval window, batch-invariant deterministic Plan (if needed), L3 quality judge,
  ROCm/CPU platforms, multi-model serving.

---

## 11. Working agreements

- One branch per milestone: `m0-core`, `m0.1-fp8`, …
- One reviewer subagent per milestone for complex/risky code; fix-and-re-review until clean.
- Every perf claim comes with an evidence record (command, fingerprint class, plan_id, raw numbers); consumer
  claims only from consumer desktops.
- Every bug fix comes with a test that fails before and passes after.
- A PR that changes shared code lists the locks it outdates (`holon_tools impact <base>..HEAD`); locks are propagated
  at a release or a milestone's close (`docs/dev/release.md` §22).
