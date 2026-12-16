# v1 — Long context: Qwen4-35B-A3B at its native 262,144 tokens with the KV streamed from host RAM

Status: **closed** (2026-12-13; the record, §11). Design rev 8 (2026-12-12): rev 7 panel-clean after the challenge
panel's seventh round; rev 8 adds D8's work bound (panels B and C, §10) (A correctness against the code, B architecture
and generality, C numerics, performance, memory and testability; §10) and spikes S1b, S4, S5, S5b, S5c and the Strata
S-long smoke. §1–§9 are the design and its predictions, fixed before any bar is measured; §10 the review log; §11 the
record. Kernel paths: `qsa_triton` is `plugins/holon_plugins/kernels/qsa_triton/kernel.py`; spike evidence is
`docs/dev/evidence/lc_{s1,s2,s3}_rtx-a5000_2026-12-11.json`, `lc_s45_rtx-a5000_2026-12-11.json`,
`lc_s1b_rtx-{5090,4090,3090}_2026-12-11.json`, `lc_strata_long_rtx-5090_2026-12-11.json`.

**Scope.** Every Qwen4-35B-A3B lock serves 33,792 tokens, and so does every Qwen3.8-Flash-Next lock: the KV of the
QSA layers lives in VRAM beside the expert cache, so a longer context is clamped to what fits and takes its room
from the experts (README, Limits: "Context"). Real coding agents send 30–100K+ token prompts. Strata serves the same
model at its native 262,144 tokens (and up to 1M) by keeping the authoritative KV in pinned host RAM and a cache of
the blocks the attention reads in VRAM. This milestone builds that for Holon — plan §10's "KV streaming for
sparse-attention mixers (K4)" — as small general core seams (a paged state spec placed in host memory, a per-row
epoch on page tables, a plugin pool sized per token, appending table uploads; all proven on the toy kind), with the
rest in `std.mixers.qsa`, `std.mixers.gqa`'s contract, `std.state_tier` and the QSA kernels, and ships four locks
(RTX 5080, 4090, 3090, 5090), each serving with no flag the longest context its card holds without slowing short
contexts (D12), and every card serving up to 262,144 tokens on request (`--max-model-len`). Ideas are taken from
Strata's source (cited; `St` = Strata `209be8e61`, MIT); no code is copied.

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

Contexts named 32K / 64K / 128K / 256K are prompts of 32,768 / 65,536 / 131,072 / 253,952 tokens (256K leaves 8,192
under 262,144 for the reply and the drafts). "The new lock" is the card's lock this milestone writes; "the current
lock" is the card's lock at `main` a748c69c (RTX 5080 `8.lock`, 4090 `6.lock`, 3090 `8.lock`, 5090 `9.lock`).
"Streamed at 262K" is the new lock's engine flags with `--max-model-len 262144` (`qsa.kv=auto` streams it).
Statistics follow D11 (`v1-qwen4-35b.md` §8): ABBA rounds in one session, clocks screened, a round's value the median
over its spans.

1. **Exact.**
   (a) CPU, core (`core/tests/test_payloads.py`, the toy kind): a host-placed paged spec gets a mapped host pool sized
   by D3's rule (bounded by the device's paged tokens, by `max_seqs × max_model_len`, and by the host budget with the
   clamp), pinned after build-time host pools and before the tier's; a toy unit reading it through `device_view`
   returns what a device-placed twin returns; a plugin pool with `tokens_per_unit` gets the paged pools' tokens; a
   row's epoch (D3) changes — on the device, with no table write — at every materialize, on the slot's next request,
   on a publish that swaps a running row's columns, and on a promote into place (the row's own units, bytes loaded
   over them), and on nothing else; a bump followed by a large step and then a small step reaches the device (the
   two uploaders); after the clamp and a re-pin a row's overflow columns read the null unit on the device.
   (b) CPU, tiny Qwen4 (`qwen4exp_files.random_gguf` in `testing/holon_testing/qwen4exp_files.py`, built in the
   test, so it never skips: `pytest -m "" plugins/tests/test_qsa_stream.py`; one module-scoped pair of engines, one trace):
   `qsa.kv=host` against `qsa.kv=device` (D7) — **every step's drafted tokens, logits (bitwise) and outputs equal** —
   — the MTP head's sub-step logits included — at overlap depth 1, through prefix hits, two concurrent identical
   prompts (the publish swap), MTP drafting, a preemption, a park and a reload through `std.state_tier` of a request
   whose last prompt chunk was published, **slot 1's first request admitted after slot 0's prompt is published and
   hitting it** (no swap), and **a reused slot whose next request hits a third request's prefix that differs at block
   0 from the slot's previous occupant** (admitted into the slot the step after its occupant ends, the third prefix
   already published, before other claims), with `qsa.cache_tokens` pinned at its minimum (C = G + `max_step_tokens` / 4 + 2) so the cache evicts.
   Before start's `reset_padding()` the test runs the profile's steps on the materialized pools (a test hook over
   `executor._worst_step(executor._profile_plan())`; CPU engines skip the profile) and asserts they left tags on real
   rows; right after start it asserts no tag of a real row (< `max_seqs`) carries its live epoch; after every step
   the CPU provider's map invariant (D5) holds. Counters asserted > 0: evictions, epoch misses that differ from the
   host at a position below the row's length, and units the tier served. A streamed start with `chunk_with_decode` > 0
   and no drafter is refused, and `qsa.kv=auto` then falls back to device. The tiny engines run a `max_step_tokens`
   ≢ 0 mod 4, so prompt chunks end mid-block.
   (c) GPU, L0: `qsa_cache@1`'s four methods against the oracle on sm_86, sm_89, sm_120, `compute-sanitizer`
   memcheck clean, with the cases: reverse-seeded, bumped, then a dense resolve (every map entry valid); a stage call
   then a seed call with more than G slots stamped; `prepare` at a block boundary (no copy, then all-hit); the hand's next victim a slot the same call hands out or
   keeps (`prepare`, `resolve`, `seed`);
   `qsa_select@1` after D8 **bit-equal to today's kernel** on every existing L0 case and on new ones: rows of 8,193–
   16,384 and 65,000 blocks inside a 65,536-block table, ReLU-zero ties spanning the split programs' boundaries, T = 1,
   3, 12 and 4,096, and query tiles of 4 that mix sequences, padding rows and lengths with T not a multiple of 4;
   `qsa_index@2` equal to `@1` when `raw_table = table`; `kernels.triton_attn`'s decode, verify and prefill at page
   4 against page 16 and through a residency map (bitwise; S5b: equal at 1K–4K for decode, verify and prefill);
   gqa's write ops with a mirror against two writes without.
   (d) GPU, Qwen4 on an RTX A5000 at 65,536 tokens, the 3090 lock's table, both q8_0: streamed against resident —
   **byte-identical** tokens and logits over a 64K prompt and 512 greedy tokens with MTP, and over the agent bench's
   alternate phase replayed in process (prefix hits, two sequences), with `qsa.cache_tokens` pinned at its minimum and a forced
   tier park and load; the evidence records the cache's evictions, cross-row victims and epoch misses (each > 0).
   `holon_judge bounded --chunked 4096` passes at the new lock's table with a 64K prompt. `holon_judge snapshot
   --runs 3` run-identical at every new lock (through `tune`).
   (e) Plants (`judge/holon_judge/planted.py`), each run against (b)'s tiny test, where it must fail; the bounded
   baseline clean: `no_mirror` (the forward's writes skip the mirror: a resident block goes stale), `mtp_no_mirror`
   (`write_kv` skips it: (b) fails through the drafts), `no_seed_refresh` (`seed` skips the refresh of cached blocks
   a staged step wrote), `stale_map` (the claim leaves the victim's old map entry:
   a mirror write lands in another row's slot: the provider's invariant assertion fails at the first such claim),
   `no_epoch` (the tag ignores the epoch),
   `no_materialize_bump` (the profile's tags survive into serving).
   Predicted: pass (the bytes attended are copies of the same bytes; `qsa_attend` runs one tile order at page 4 and
   16, S5; every call keeps the step's T, D6).
2. **Long-context accuracy.**
   (a) **RULER through NEL** (ModelOpt's public evaluation skill at `c168be8`, NEL 0.2.6, harness `ruler`, tasks
   `ruler-{32k,64k,128k,256k}-chat`, 13 subtasks; one tracked config `judge/nel/ruler-long.yaml` for both engines,
   `deployment: none`, thinking off, the harness's greedy settings, `limit_samples` 25 / 25 / 30 / 20 per subtask,
   `parallelism` 1, `request_timeout` 3,600 s; `NEMO_EVALUATOR_TELEMETRY_LEVEL=0` exported and `telemetry.level: 0`
   in the config file; per sample its prompt length and finish reason recorded; a refused or truncated sample is an
   error that stops the run, not a 0): Holon streamed at 262K against Strata S-long (D13) on the RTX 5090. The paired
   difference of scores (Holon − Strata) pooled over the 1,300 samples: **pass if its mean ≥ −1.0 point and its 95%
   bootstrap CI's lower bound ≥ −3.0 and no length's mean difference is below −5.0; any length below −5.0 is an
   escalation even when the pooled gate passes; fail if the pooled CI's upper bound < −1.0; else escalate.**
   Predicted: pooled mean within ±1, every length within ±3 (both engines read 8-bit KV through the same selection
   rule over fp32 index keys). Power (`local/tmp/long-context/panel-c/ruler_rev1.py`): no true difference passes
   0.86–0.93; a uniform −3 passes ≤ 1.6%.
   (b) **q8_0 KV at length** (the only quantized KV this milestone ships; bf16 stays an option): on the RTX PRO 6000,
   teacher-forced logits over **the same 512 positions of each of 4 public documents** (this repository's source at
   a pinned commit, then `judge/prompts/v1-long.jsonl` documents), the leading context grown to 32K, 64K and 128K, in
   one run: the new lock's engine (q8_0, streamed) against the same engine with bf16 KV resident; per position paired.
   **Pass if at 64K and at 128K the KL mean ≤ max(0.02, 1.5 × KL(32K)) and top-1 agreement ≥ top-1(32K) − 0.01;**
   KL p50 and p99 reported. Predicted: KL(L) within 1.2× of KL(32K), top-1 within 0.005.
   (c) The hard set's recall items at long lengths (`judge/tasks/build.py --recall-lengths 65536,131072,250000`, 4
   items each), Holon against Strata on the RTX 5090: reported.
3. **Speed against Strata at long context** (`bench/offload_ctx.py`, D11's protocol at `--ctx 262144`; Holon
   streamed at 262K, Strata S-long (D13); two modes: drafting off, and each engine drafting as shipped — Holon's
   lock, Strata setup's `--mtp <rt> --spec 3 --spec-min-p 0.5`). **Prefill and TTFT:** cold distinct prompts, 3 a
   context (2 at 256K), both engines as served (Holon from its lock, no option stripped; Strata at its serve default,
   `--prompt-cache 6`), the timed spans capped a run so that neither evicts (as served: coordinator, 2026-12-12, §11;
   was: prefix caches off). **Decode:** ≥ 8 spans a context (3 with drafting off), each the context's shared
   prefix plus a distinct 1,024-token tail, prefix caches on in both engines (the shared prefix's prompt run once,
   untimed), 256 greedy tokens ignoring EOS. The 32K cells are measured **in the same session with the same arms**,
   giving each cell's r32. For every card, context ∈ {64K, 128K, 256K}, mode and metric (decode tok/s, prefill tok/s),
   the bar is **min(0.95, r32 − 0.05)**: **pass if the worst round's median ≥ bar − 0.02; fail if the best round's
   median < bar;** else 3 more rounds and the median of 6 decides; still between: escalate. TTFT reported.
   Predicted (§6): prefill pass everywhere (5090 at 256K: 1.12–1.14); decode r256 / r32 0.95–1.00 — **the RTX 3090's
   and the 5090's decode-off cells at 256K are borderline** (Strata keeps 0.93 of its 32K decode at 254K on the
   5090), the rest pass.
4. **No regression at short context** (`v1-qwen4-35b.md` §8 cells 1K / 4K / 32K, spans 0–5, ≥ 8 spans on the MTP
   rows, 3 ABBA rounds, same session; the new lock against the current lock; both arms as `holon serve` configures
   them from their lock, prefix cache and tier on, no bench-only option, the timed spans capped a run so that neither
   arm evicts (one cap, from the smaller pool: the current lock's), evictions recorded a request, an eviction's cost
   acceptance 5's (as served: coordinator, 2026-12-12, §11; was: the harness's configuration, prefix cache off, tier
   and recurrent checkpoints stripped)): per context, **decode off** tok/s,
   **drafting as shipped: ms per verify pass** (tokens per pass reported), **prefill** tok/s. **Pass if, in the
   median round, every context's decode ratio ≥ 0.98, per-pass ratio (current / new) ≥ 0.98 and prefill ratio ≥ 0.97
   on the card; fail if some context is below in every round;** else 3 more rounds. (Bars confirmed by the
   coordinator, 2026-12-11, option A.) **Baseline** (coordinator, 2026-12-12, set before S6b's verdicts): "the
   current lock" is each card's lock at a748c69c, the main users run; the candidate is this branch's lock after its
   rebase onto `mxinO/graph-mem`, so the expert cache graph-mem returns (≈ +265 MiB on the offload cards, A5000
   estimate) pays for the streamed rungs; not a graph-mem-only lock. **The context each lock serves is the first rung
   of D12's ladder that passes;** the goal is ≥ 131,072 on every card: a card that cannot reach it with graph-mem's
   memory and the VRAM levers (a smaller block cache, rotary tables sized to the context, staging lent from the
   arena) is escalated with its numbers before its lock defaults to 33,792. Predicted (§6, §7; panel C's per-layer budgets with x = 6–8 µs): the RTX 3090 at (131,072, host); the
   RTX 4090 and 5080 borderline at (131,072, host), else (33,792, device); the RTX 5090 borderline at (262,144, host),
   else (262,144, device). Step 0's S5c and S6 replace these with measured costs before the ladder runs (S6's
   side-process arms cannot see below ≈ 1 GiB of arena lost: S6b holds 0.15 / 0.23 / 0.34 / 0.41 / 0.60 GiB in
   process, the rungs gross and net of graph-mem's return).
   **Reported, not gated** (a cost the user chooses, for the README): the same cells streamed at 262K on every card.
5. **Agent work.** (a) The agents milestone's trace (`bench/agent_bench.py`, its protocol, 3 ABBA rounds), new lock
   against current lock: per phase the decode ratio and the TTFT-sum ratio (current / new): **pass if, in the median
   round, every phase's decode ratio ≥ 0.98 and TTFT ratio ≥ 0.95; fail if one phase is below in every round; else 3
   more rounds.** Predicted: pass. (b) **The long trace** (D13b): on every card, streamed at 262K, it completes with
   no clamp, no OOM, swap 0, prefix hits covering ≥ 95% of the re-read tokens; preemptions counted (R4). On the RTX
   5090 against Strata S-long serving the same requests through its OpenAI server: **pass if Holon's TTFT sum ≤ 1.10×
   Strata's and its decode ≥ 0.90×; fail if TTFT > 1.25× or decode < 0.80×; else escalate.** Predicted: TTFT
   0.85–1.05×, decode 0.95–1.10×. If the RTX 5090's lock lands on the (262,144, device) rung, its 4 slots share
   262,144 tokens, and (b) runs that lock as is.
6. **Memory and host RAM.** (a) `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag, and with `--max-model-len
   262144`, on each card's desktop serves the context with swap 0; peak VRAM, the pinned bytes per pool, the
   process's anonymous memory at the budget read (a), what the start took since (R, the engine's `host memory` line)
   and H logged and recorded; (a) runs under a cgroup as large as the RAM, so R is read by the formula (b) reads it
   with. (b) RAM-short starts with no flag beyond `--max-model-len 262144`, under a cgroup `MemoryMax` derived from
   (a)'s log: **clamp row** MemoryMax = a + R_a + host_headroom(MemoryMax) (6 GiB, 5% of it being less) + the
   build-time pins + the tier's payload floor + 1.81 GiB, so H_pred = 131,456 (1.81 GiB at 14,784 B, block-floored):
   pass if |H − H_pred| ≤ 14,336 tokens (0.21 GB, R's spread across starts, §11) and the logged terms give H (budget − pins − R − the floor, at 14,784 B, block-floored: a logging
   check); R_b − R_a, and the cgroup's dirty and writeback pages at the budget read and the final pin, recorded;
   **spill row** 48.5 GiB: the PLE rows (10.7 GiB) do not fit, spill to the SSD, and the full context is served (36.6
   GiB pinned; the tier max(its floor, 3.4–4.4 GiB − R), the context full while 3.4–4.4 GiB − R ≥ the floor). Each
   answers a request, swap 0. (Restated 2026-12-12 with the RAM-short fixes, before any 6(b) run, §11; restated
   2026-12-13 after the 48.5 GiB run: pins at this head are 31.43 GiB, so the spill needs a lower cap; same intent.)
   (c) The host RAM the live KV pins, measured as the difference of `memory.current − active_file −
   inactive_file` (the formula `platform.host_ram` uses) between a start with `qsa.kv=host` and with `qsa.kv=device`
   at the same small context, equals §7's table within 5%, for `max_seqs` 2 and 4.
7. **Core.** The seams of §5 proven on the toy kind; the denylist clean; core ≤ 6,000 code lines (5,403 at a748c69c,
   ≈ +30 from `mxinO/graph-mem`; predicted +70 here); ABI 1.12 (minor); `docs/design.md` §6.1–6.3 updated.
8. **Locks and propagation.** For each card, a new lock through `holon_tools tune` at its rung (snapshot ×3
   run-identical; L2 in the reference form, `v1-qwen4-35b.md` D15a; `qsa.kv` explicit), approval delegated for passing
   verdicts. Every other committed lock propagates byte-identical ×3 on all four classes (a spec without `host` binds
   as before; D8 leaves selections bit-equal; the epoch and appending uploads change no bytes a kernel reads);
   `check_locks.py --release` passes. Predicted: byte-identical everywhere but the four new Qwen4 locks.
9. **Code, tests, docs.** Full suite on a GPU (`pytest -m ""`, sharded) and `scripts/ci/run_all.sh` green; the
   default run's time within +3% of `main`'s on the same host; every new test fails without its fix; the panel's
   code review clean. The README states each lock's context, what `--max-model-len 262144` costs per card (4's
   reported cells), the host RAM it pins, and — beside the existing note on agent clients' windows (README, "Claude
   Code") — how to set an agent client's context window or compaction threshold to the served context.

## 2. What Holon has today (cited)

- **QSA** (`std/holon_std/mixers/qsa/units.py:79-208`): gqa's paged `"kv"` spec (HND; q8_0 in the locks: 1,088 B a
  token a layer, `std/holon_std/mixers/gqa/kernels.py:67-72`) and its own `"idx"` spec in its own page group (per
  page, raw index keys [page, 128] bf16 then pooled keys [page / 4, 128] f32: 384 B a token a layer,
  `units.py:86-89`, `std/holon_std/mixers/qsa/kernels.py:9-14`). A step whose rows all end within 2,051 tokens
  attends densely through gqa (`units.py:62, 174`); any other runs `qsa_select@1` (the top 512 blocks of 4 tokens
  plus the open block: width 513) and `qsa_attend@1` through the page table. Qwen4: 10 QSA layers plus the MTP
  head's one (an aux model, specs `mtp.kv`, `mtp.idx`).
- **Dense attention for q8_0** is `kernels.triton_attn` (FlashInfer cannot read q8_0, S5): its decode and verify plan
  from the table's shape only and read its contents on the device (`plugins/holon_plugins/kernels/triton_attn/
  plugin.py:67-76, 85-88`), its prefill likewise (`plugin.py:120-125`). FlashInfer (bf16 KV) plans from the host
  table (`gqa/kernels.py:5-12`).
- **Bytes a token** (q8_0, 11 layers): KV 11,968; raw index keys 2,816; pooled keys 1,408 — 16,192, 0.51 GiB at
  33,792 (`v1-qwen4-35b.md:390-393`).
- **Pools** (`core/holon/core/memory.py:309-331`): fixed pools, then fill pools (the expert arena,
  `std/holon_std/tiered/store.py:585-586`) above a paged floor (`paged_min_tokens`, default `max_model_len`), then
  paged pools at equal tokens, uncapped (`memory.py:335-338`). A plugin pool is fixed or fill (`memory.py:226-238`);
  a plugin host pool is pinned at its request from `EngineConfig.host_memory` (`memory.py:239-263`); the state
  tier's late. `Pool.device_view` aliases a mapped host pool for kernels (`core/holon/core/platform/__init__.py:215-
  234, 275-285`); `Pool.view` is its CPU side (`memory.py:75-83`).
- **Binding order** (`core/holon/core/engine.py:180-184, 274-276`): state is bound before the model is built (whose
  pinned experts and PLE rows request host pools), the tier attaches last. The startup profile runs prompt, verify
  and drafter steps on real slots (`executor.py:285-288, 326-340`); `state.reset_padding()` runs after each
  materialize (`engine.py:272`, `executor.py:244`).
- **Clamp** (`engine.py:293-303`): `holon serve` sets `clamp_context`; after materialize the context is clamped to the
  least any paged pool holds, logged. In-process engines have `host_memory` 0 (`engine.py:89`), so
  `BuildCtx.host_left()` is None (`core/holon/core/build.py:125-128`).
- **Page tables** (`core/holon/core/state.py:31-58, 166-173`): one spec a group; dirty rows uploaded whole (S4: at
  page 4 and 262,144 a dirty row costs 16 µs of device copy, 4 rows 59 µs). A running row's computed columns are
  re-pointed by `_swap` when another request published the block first (`state.py:453-454, 468-477`); a promote into
  place loads the tier's bytes into the row's own units and writes no column (`state.py:451-452`, `_swap` returns
  early, `state.py:470-471`). The core loads only into free units or the loading row's own units (`prefix.py:165-173`,
  `state.py:270-273`).
- **The tier** copies through `state_copy@1` (`std/holon_std/state_tier/kernels.py:5-13`; provider
  `kernels.state_copy`: loads an SM gather of 16-B loads, stores one `cudaMemcpyBatchAsync` with consecutive rows
  merged and stream-ordered, `plugins/holon_plugins/kernels/state_copy/csrc/state_copy.cu:18-19, 96-139`), against
  `pool.view` (`std/holon_std/state_tier/tier.py:701-703`); it gives every page spec the same number of units and
  takes `per_block` from one page size (`tier.py:176-181`).
- **Graphs:** decode and verify steps FULL, prompt steps EAGER (design §7.4). `mxinO/graph-mem` (merging first)
  captures every bucket at start with rows at the context's start and at its end and never captures while serving
  (an uncaptured key runs eagerly). A step is graphed when its rows are uniform and every planner gives a key
  (`core/holon/core/executor.py:386-391, 408-414`); QSA's index planner gives one exactly for decode rows or verify
  rows of one width (`units.py:63-65`), so a 1-token PREFILL row replays a decode graph.
- **The current locks' 32K ratios** (Holon / Strata S-rec, `docs/dev/evidence/qwen4_agents_rtx-*_2026-12-11.json`):
  decode off 0.893 / 0.933 / 1.040 / 1.052, prefill off 1.101 / 1.210 / 1.147 / 1.145 (RTX 3090 / 4090 / 5080 /
  5090); acceptance 3 re-measures its own r32.

## 3. Prior art: how Strata streams (from its source)

- **Placement.** A streamed QSA layer keeps its authoritative K/V in pinned, device-mapped host memory (`St
  engine/src/core/layer.cpp:588-635`), laid out as a resident pool with the identity table would be (`St
  engine/include/strata/kernels/kv_stream.hpp:3-6`). VRAM holds a pool of 4-token blocks (one indexer block, both
  heads, K and V: 4,224 B int8) and the page table becomes a **residency map**, block → slot or −1 (`kv_stream.hpp:4-6`).
  It is a CLOCK cache, not a recency window; the open block stays warm because every selection includes it (`St
  engine/include/strata/kernels/qsa.hpp:262-265`).
- **Decode.** After the selection, `kv_stream_resolve` (one 1,024-thread CTA) marks hits, claims each miss once and
  picks a CLOCK victim the call does not use; a copy kernel (96 CTAs × 128 threads, 16 B a thread) reads the misses
  zero-copy into their slots, in the captured graph, before the attention (`kv_stream.hpp:9-15`; `St
  engine/src/kernels/cuda/kv_stream.cu:96-147, 221-232`). Writers write the host copy and the slot when resident
  (`kv_stream.hpp:16-17`).
- **Prompts.** Per streamed layer and chunk the whole prefix is copied by DMA into a one-layer staging pool
  (`kv_stream.cu:351-359`; `St engine/src/prefill/prefill.cpp:5501-5560`), carved from borrowed expert-cache slots
  (`prefill.cpp:1776-1803`); new blocks reach the host by DMA because kernel stores into mapped memory "ran at ≈ 0.24
  GB/s" (`St engine/include/strata/core/kv_host_dma.hpp:3-13`). S1b: that rate appears only for 1-byte stores spaced
  ≥ 64 B apart; contiguous and per-token stores run at 22–46 GB/s on the RTX 3090, 4090 and 5090, and Strata's own
  kernel-store path against its DMA path at 65,536 tokens: 4,857 against 4,796 ms of prompt.
- **Index keys** stay in VRAM, fp32, one pooled key a block, never streamed (`qsa.hpp:79-86`; `layer.cpp:812-819`).
- **Settings.** `--kv-resident N` cells a layer in VRAM, floor 4,096 (`layer.cpp:782-795`); setup streams Qwen4 from
  64K on 16 and 24 GB cards and from 128K on 32 GB, 32,768 cells resident (`St
  terminal/strata_control/gpu_fit.py:426-460`), because streaming at 32K cost 17% of the prefill (`St
  terminal/strata_control/qwen4_family.py:907-910`). KV int8, an fp16 scale per 64 values (`qwen4_family.py:718`). No
  context sizing against RAM: a failed pin aborts (`layer.cpp:938-947`).
- **Measured** (the S-long smoke, RTX 5090, decode off): 253.4 / 247.8 / 238.3 tok/s at 64K / 128K / 254K (0.93 of
  its 32K extrapolation at 254K), 92–96% of block reads hitting VRAM, 220–405 MiB a 256-token span from RAM;
  prefill 13,592 / 12,686 / 11,225 tok/s (0.81 of S-rec's 32K at 254K).

**Taken:** host-authoritative KV, fp32 pooled keys in VRAM, a residency map read by the unchanged attention kernels,
resolve-then-copy in the captured graph, whole-prefix staging for prompts, 32,768 cached tokens a layer, the 64K
threshold. **Different:** a block is a host unit (D2), so every copy is a whole-row copy and the cache is
layout-agnostic; dual writes through the residency map plus tags with a per-row epoch for what the core re-points; the dense path kept for short rows through the cache; a capacity guaranteed for a step's worst case;
the raw index keys in host RAM too; the context sized against the host budget; the seam in the core's state model.

**Not taken from plan §10:** "built on X's `DeviceResolver`, reading K's host copies". `DeviceResolver` resolves
global expert ids with roles, row kinds, CPU shares and exclusive tiers (`std/holon_std/tiered/resolver.py:22-135`);
KV is per sequence, positional and rewritten in place, so its resolve is its own op. K's host copies (the tier)
hold parked conversations, not live KV; D10 keeps them separate. Plan §10 is updated at the close.

## 4. Decisions

**D1 — Placement.** In streamed mode a QSA layer's `"kv"` and its raw index keys live in pinned, mapped host RAM,
authoritative; its pooled index keys stay in VRAM (every step scores every block); VRAM holds (i) a per-layer **block
cache** that cache-path steps read (D5) and (ii) a **staging pool** other steps read (D6). *Why:* a query reads 513 of
up to 65,536 blocks, a cache of 32K tokens a layer misses 8–10% of the selected blocks at 60–120K (S2; Strata 4–8%),
and prompts read a whole prefix once a chunk. *Rejected:* a recency window with direct reads of older blocks (S2:
10–18% of selections fall in the last 2K tokens); one unit space split between device and host pages (every attention
kernel and the prefix index would learn two pools); a cuMem VA range mapping host memory beside device memory.

**D2 — Units of 4 tokens, raw keys on the host.** In streamed mode the QSA unit declares its own host `"kv"` spec with
`tokens_per_unit = ratio` (4): a unit is a selection block, 4,352 B in q8_0, any gqa layout (`page_bytes` takes any
page, `gqa/units.py:146-148`; S4: `kv_write@1`, `qk_rope_kv@1` and `qsa_attend@1` serve page 4, bit-equal to page
16). So every copy — a cache miss, staging, the tier — is a whole-unit byte copy that ignores the layout; the
residency map has a page table's shape, so gqa's dense kernels and `qsa_attend` read the cache and staging through it;
GLM's DSA can reuse the resolve. The prefix block stays lcm(4, 16, 64) = 64. The raw index keys — read only while
their block is open (`qsa_index@1` pools from them, `qsa/kernels.py:20-28`), 2,816 of the 4,224 index bytes a
token, 0.69 GiB at 262,144 — are a host spec `"idx_raw"` (page 16) in its own group, and the index op takes its
table: `qsa_index@2` = `@1` plus `raw_table` (`@1` is `@2` with `raw_table = table`; resident mode keeps `@1`). *Why
not a shared page group:* the core refuses one (`state.py:166-173`). *Costs:* the `kv` table is 4× wider (65,536
columns at 262,144), uploaded by appends (D3).

**D3 — The core seams.**
- **`StateSpec.host: bool = False`** (Paged specs only; a host Slot spec is refused at bind): its units are a mapped
  host pool, which kernels reach through `Pool.device_view`. The core binds it like any paged spec (its own table,
  prefix sharing by refcount, publish, evict, tier) and sizes it **at every materialize, with the device pools**
  (freed and pinned again: the profile's rows, then H — two pins a start, ≈ 1–2 s for 4 GiB, a few s for 14 GiB):
  H = min(the device paged pools' tokens — or `max_seqs × max_model_len` when no device paged pool exists —,
  `max_seqs × max_model_len`, what `host_left()` holds at the host-placed specs' bytes a token, their own pools'
  current bytes excluded), rounded down to the prefix block; the host pool holds H / tokens_per_unit units plus its null
  unit (`_clamp` subtracts `has_null`, `engine.py:296-297`). Host-placed pools are thus pinned after every
  build-time host pool and before the tier's: D9's order falls out of the existing sequence. A host that cannot hold
  one request is clamped by the existing clamp (`engine.py:296-297`), logged; without `clamp_context` the ledger
  refuses with its per-pool report. Device paged pools are not capped.
- **`holon.api.Pool.host`** (the core's `Pool` has it, `memory.py:38`): a plugin can tell a host-placed pool (D10).
- **`Pages.epoch`**: one persistent [max_seqs + 1] int32 device tensor owned by the state manager, with a host
  mirror, shared by every group's `Pages` (the sub-steps' `Pages` too, `executor.py:626-627`); after a bump the
  host mirror is staged with `up.put` and copied into the persistent tensor by `up.after(copy_)` — the pattern of
  `BlockTable.sync` (`state.py:51-58`) — so neither of the executor's two uploaders' arenas (`executor.py:183-187,
  545`) holds it and no stale arena bytes reach it. One helper `bump(slot)`, called by `release`, by `_swap` when it
  re-points columns, and at the promote into place (`state.py:451-452`); `reset_padding()` bumps every row (the
  profile's steps ran on real slots). Its docstring states the invariant a cache relies on: the core loads bytes only
  into free units or the loading row's own units, never under another running row. A kernel caching what a row
  addresses tags entries with the epoch (D5). Nothing existing reads it.
- **`BuildCtx.pool(..., tokens_per_unit=N)`**: a device pool the ledger treats as paged (`memory.py:312`): it gets
  the paged floor and the paged pools' equal tokens (`memory.py:320, 327-330`) and enters the clamp (intended); its
  `min_units` is set by the core by `_bind`'s rule (the profile's rows with the clamp, else `max_model_len`,
  `assembly.py:177-180`); no spec, no table, no null unit. The plugin gives `unit_bytes` and `tokens_per_unit` only.
- **Scatter uploads:** `BlockTable.sync` uploads the entries changed since the last upload — appends, re-points,
  `reset_padding()`'s overflow columns and padding row (`state.py:526-533`) alike — as flat indices `row ×
  max_pages + col` and values, applied by one `index_copy_` into the persistent table per table and step. S4: the
  262,144-token table's whole-row uploads cost 16–59 µs of device copy a step at page 4.
*Generality:* nothing names attention, QSA, KV or experts. **Toy proof:** acceptance 1(a). *Size:* ≈ +70 core lines
(`state.py`, `memory.py`, `assembly.py`, `build.py`, `executor.py`, `api`), ABI 1.12.

**D4 — Mode and format.** Plugin option `qsa.kv`: `device` (today), `host` (streamed), `auto` (default): host when
`max_model_len` > 65,536, the engine has a host budget (`BuildCtx.host_left()` not None) and does not mix row kinds
(`chunk_with_decode` 0, as under any drafter, `engine.py:159-163`), else device; an explicit `host` with mixing is
refused at start (D5). Locks set it
explicitly. `qsa.cache_tokens` (default 32,768, Strata's `--kv-resident`; C never falls below D5's minimum) is not
documented for users. KV format: **q8_0** as every Qwen4 lock already serves; bf16 and fp8 remain options (streamed
bf16 needs a dense provider that reads the table on the device, D7). Accuracy: acceptance 2(a) and 2(b).

**D5 — The block cache.** Per streamed QSA layer (the MTP layer included) a device pool of C units (4,352 B in q8_0),
a residency map `map[row, block] → slot` ([max_seqs + 1, the table's columns] int32: a page-4 table), and per slot a
tag (row, block, epoch), initialized to row −1. **A map entry is a hit only if its slot's tag equals (row, block, the
row's epoch now)**, so a stale entry — a victim reassigned, a row whose slot took another request, a swapped or
loaded column, the profile's — is a miss, never a wrong read, and nothing clears map rows.
**C = max(G + `max_step_tokens` / 4 + 2, `qsa.cache_tokens` / 4)**, G = (the most query tokens a cache-path step
has: `max_verify_tokens`, or `max_seqs` without drafting) × 513, so a step's distinct blocks always fit and a whole
chunk's seed does too: 8,192 units on the offload locks (G = 3,078), 8,206 on the RTX 5090 (G = 6,156, 8,192-token
steps). A 32K row is wholly resident, so the 32K cells miss nothing once warm.
**The map's invariant:** `map[row, block]` is −1 or a slot whose tag holds (row, block) at some epoch, and each (row,
block) has at most one tagged slot. Kept by: an epoch miss re-reads into the slot its map entry already names (no new
victim); a claim clears the victim's previous entry `map[r', b']` only if it still names the victim, before setting
the new entry. The CPU provider asserts it after every call.
New op **`qsa_cache@1`** (std contract, oracle, CPU provider; Triton provider in `kernels.qsa_triton`): an instance
with four methods of exact signatures over state tensors QSA owns, **stacked per page group**: maps and tags [L, …],
the caches one segmented plugin pool with a segment a layer (the core's pool layout, `core/holon/core/memory.py:9-11`),
stamps with a reference bit, the CLOCK hand and the call counter; `prepare` addresses every layer at once,
`resolve`, `seed` and `stage` take a layer index. Owner: QSA's `kv`-group planner (`prepare_device`, once a step);
the head's namespaced planner owns the head's. **Every call takes a fresh counter value and, in its first phase,
stamps every slot it will use or keep** — `prepare`'s mirror units, `resolve`'s hits and epoch-miss own slots,
`seed`'s refreshed slots, `stage`'s hits — so no claim in the same call can take them; a stamp also sets the slot's
reference bit. **Victims** (second-chance CLOCK): the hand skips slots stamped by this call and clears set reference
bits as it passes; a slot with neither is the victim — found within two sweeps whenever an unstamped slot exists
(the caps below guarantee one); a claim re-reads the victim's tag and the entry's map at claim time.
- **`prepare`** (one launch before the forward, on every step, for each layer whose writes this step go to the cache:
  the target's streamed layers on cache-path steps, the MTP head's layer on every step for the step's tokens that
  `write_kv` writes, its pre-claims covering positions [p, p + T + k) so the sub-steps' blocks are mapped (a block
  claimed but never written holds only positions past the row's length; each sub-step's `unit2` is a gather of the
  mapped slots in its existing `prepare_device`); a no-op on the staging path, where `unit2` is
  the planner's staging units): each token the call covers gets its **mirror unit** — its block's slot if mapped with
  a current tag; else, when the token is its block's first position or every earlier position of the block is written
  in this step, a slot claimed now (tag current, map set, no copy: the block's other positions are past the row's
  length and are filled by their own writes); else −1. So a decoding row crossing a block boundary stays all-hit
  (panel C: otherwise +4.6 µs a layer every 4th token);
- **`resolve`** (inside the forward after the selection): **check** — a fixed grid, one thread an entry, entries past
  the call's count masked: for each (row, selected block) (the top-k's output, or every block of the row in a dense
  step) a **hit** needs the tag to equal (row, block, the row's epoch); it writes the slot into the attention's table
  and stamps it (idempotent writes); an epoch miss stamps its own slot; anything else is flagged. After a CTA barrier
  each CTA releases its count on a device counter; the last to arrive acquires, claims the flagged entries in (row,
  column) order, each (row, block) once — an epoch miss keeps its slot, re-tagged and re-read whole; others take
  victims — writes map and tags, and resets the arrival counter; **copy** — a second launch, a fixed grid looping
  over the device miss count; when a call has ≤ 8 misses the last CTA copies them itself and the copy launch exits at
  once (S5c: ≈ 1 µs). The victim scan is CTA-parallel (a ballot and prefix over 1,024-slot windows: at most 16
  windows over two sweeps), so even every reference bit set costs microseconds, not a serial walk;
- **`seed`** (every staged step, after the attention): every block any row wrote this step that is mapped with a
  current tag is refreshed from staging (device to device, no claim); the prompt rows' staged blocks — new and
  prefix-hit alike — newest first, are claimed and copied **up to C − G − this call's stamps for the whole step**,
  split in row order (so a short row after a prefix hit starts its decode all-hit);
- **`stage`** (D6): for a listed (row, block) → staging unit, copy from the cached slot if it hits (device to device,
  stamped) else from the host unit; no claims.
Measured (A5000): S5's one-CTA resolve 8.2 µs all-hit at T = 1, 17–26 µs at T = 6–12; S5b's parallel check 4.7–5.5
µs for both launches all-hit, flat in T, 9.3–12.4 µs with one miss a row; S5c: dropping the copy launch when it
cannot be needed saves ≈ 1 µs, folding the copy into the last CTA saves nothing (a serial host read after the claim).
**Mirror writes keep the cache current:** gqa's write ops take an optional **mirror** in their own addressing,
`(kv2, unit2 [T])` — token t is also written into `kv2` at `(unit2[t], off[t])`, `unit2[t] < 0` skipped; precondition:
`kv2`'s units have `kv`'s layout and page (both 4 tokens here). Writers and their mirrors: the forward on the cache path
→ the cache (`prepare`'s units); the forward on the staging path → the staging region (the planner's staging units
for the chunk, so the chunk is never read back from the host; the cache's copies of those blocks are refreshed by
`seed`); `QSA.write_kv` (the MTP head's KV before its sub-steps, `plugins/holon_plugins/drafters/mtp/plugin.py:107-110`)
→ the head's cache on both paths, by the step's `prepare`. With `mtp.front=off` (the head's whole forward runs in
prompt steps; no lock sets it) the head's layer is streamed exactly like a target layer: stage, mirror into staging,
seed on staged steps. S5c: the mirror costs ≤ 0.3 µs and keeps 34,000+ cached blocks byte-equal to the
host over 64 verify steps with random acceptance (6 stale without it). Every column the core re-points or loads over
is covered by the epoch. *Within a staged step* no target layer reads its cache before `seed` refreshes it; the MTP
head's cache is mirrored before its sub-steps read it. **Streamed QSA's planners do not mix row kinds**
(`mixes_row_kinds` False): `chunk_with_decode` > 0 without a drafter (the default is 0, and drafting turns mixing off,
`engine.py:159`) is refused at start with the existing message (`engine.py:180-183`), so a staged step holds no
decode rows.

**D6 — The paths: cache or staging.** A step takes the **cache path** exactly when QSA's index planner gives a graph
key (`units.py:63-65`: decode rows or verify rows of one width; a 1-token PREFILL row included), graphed or eager; the
forward follows the planner's meta, never the row kinds. Every other step takes the **staging path** (eager). **Writes
go straight to the host pools on both paths** (gqa's write kernels and `qsa_index@2` through `device_view`; S1b:
per-token stores into mapped memory at 22–46 GB/s on the desktops; the A5000's 4 GB/s costs dev runs only),
mirrored (D5). Staging, per streamed layer: the planner (QSA's, built on the host from `pages.host_table`) gives the
**staging table** (each row's blocks → staging units, deduplicated by host unit) and the gather list; the chunk's
writes land in staging by the mirror; before them, `qsa_cache@1.stage` gathers the rows' earlier blocks (the partly
filled first one included, whose chunk positions the mirror then writes over) into the staging region — cached units device to device, the rest from the host (16-B loads, S1: 26.6
GB/s); a ≤ 32K prompt reads nothing over PCIe after its first chunk (C − G − hits ≥ a chunk's blocks); select and attend read staging through the staging table.
The **staging region** is a plugin pool with `tokens_per_unit` 4 and one layer's unit (D3): the ledger gives it the
paged pools' tokens, ≥ H, so one step's deduplicated prefixes always fit — no row groups, every attend call keeps the
step's T — inside the VRAM budget (272 MiB at H = 262,144). Kernel reads of a host pool after a kernel's stores into
it in the same stream are ordered by the kernel boundary. Prefetching the next layer's staging is lever L2 (§9).

**D7 — The dense path, through the cache.** A cache-path step whose rows all end within the dense limit (2,051 tokens)
resolves every block of each row (D5) and runs gqa's dense decode or verify op with the residency map as its table at
page 4 and the cache pool as its KV; a staged dense step runs gqa's prefill op over the staging table. gqa's attention
ops get a fact **`device_table`** (given only when true, so other sites' facts stay as recorded): the table's contents
are written on the device in the step; a provider may read them only in `prepare` and `run`, and the `Pages` it is
planned with carry `host_table = None` (a provider that plans from host contents fails at plan time, not silently).
Providers: `kernels.triton_attn` supports it (its plans read the table's shape only, §2); `kernels.flashinfer`
refuses it (`flashinfer/plugin.py:96-98` gains the check; it plans from the host table); the CPU reference
(`testing/holon_testing/ref_kernels/kernels.py:50-60`, reads the table at run time) supports it. Streamed bf16 KV
therefore binds triton_attn. QSA gets the kernels from gqa's own `planner` factory with a ctx option
`planner.device_table` (the pattern of `planner.device_lens`, `gqa/units.py:163-165`), so gqa's fact logic is not
duplicated, and plans them with the residency map or the staging table, never calling gqa's `plan_bounds`; gqa's
only other change is `view` → `device_view` in `kv_layer` (`gqa/units.py:222, 226`; the same buffer for a device
pool). Bits: a short row's outputs equal today's lock's if triton_attn is page-independent (1(c)); streamed
equals resident by construction. S5's short-context cost: the dense kernel at 1K, T = 2 / 6: 11.4 / 14.5 µs against
`qsa_attend` over every block 14.9 / 30.3 µs — so the dense path stays.

**D8 — Selection speed, bit-equal.** S3 (RTX A5000): `qsa_select@1` at T = 1 costs 26 / 99 / 179 / 399 µs at 32K /
64K / 128K / 256K, most of it the one-CTA top-k (329 of 399 µs at 256K); a 4,096-token prompt chunk at 256K depth
114 ms a layer (64 the scores, 50 the top-k). Three costs follow the table, not the row: the register tail
(`qsa.topk_tail`) applies only to tables of ≤ 16,384 blocks; the score grid and the workspace are sized by the table
(`kernel.py:404, 426, 432`; S4: a 4,096-token chunk's select 957 → 3,232 µs a layer from a 33,792- to a 262,144-token
table, 512-row workspaces 17 → 135 MB). Changes, every one leaving each query's scores and selected blocks bit-equal
(L0 1(c) against today's kernel):
- the score grid, the register path and the tail chosen by the step's longest row (prompt steps are eager; decode
  graphs by their key); the workspace's sub-batch sized to ≤ 32 MiB (a query's scores do not depend on its
  sub-batch, `kernel.py:398-400`);
- scoring skipped when every row has ≤ 512 complete blocks (it selects them all);
- **tiled scores**: each program loads a key tile once for 4 queries and runs, per (query, block), the instruction
  sequence `_relu_dots` runs today (`kernel.py:80-97`);
- **radix top-k**: the k-th value found by 8-bit digit passes over the score bits (prompt rows within the row's
  program; decode rows of more than 8,192 blocks split over programs with a shared histogram, then one compaction in
  block order), ties to the lower block as today;
- the resolve's check (D5) reads the top-k's output in place.
- **Rev 8, the work bound:** a key-less (eager) step hands `qsa_select@1` a view of the idx table cut to the columns
  its rows reach (`max(start_upper + n_query)` tokens, rounded up to 16 columns, 64 blocks), so a short prompt in a
  131K–262K table is not sized by the whole table; graph-keyed steps (never captured otherwise, `executor.py:388-390`)
  keep the full table. No contract change: `@1` states that the table covers every row's positions and its width may
  size the work, never the bits (a `longest` keyword would have needed `@2`, panel B). The Triton provider clamps
  every row to the table's last position (no read or write past the row, the table or the workspace) and counts a
  row past it in an optional `error` counter, which QSA watches through the commit's telemetry (`ObservesCommits`: no
  sync of its own; a per-call check cost 2–8% of a 1K prompt step): a nonzero count stops the engine at that step's
  commit. The CPU reference asserts the precondition. The plant `select_bound_short` (the rows' columns less one)
  fails 1(b); L0 `test_select_past_table` (memcheck clean).
Targets: 256K decode select 399 → ≤ 100 µs (scores ≈ 70 µs at the A5000's bandwidth, top-k ≤ 30); a 256K prompt
chunk 114 → ≤ 45 ms a layer. Tensor-core scores change bits (lever L1). `kernels.qsa_triton` is shared with
Flash-Next: its 32K decode check (with and without MTP) runs at step 3's close.

**D9 — The host budget, in order.** (1) Build-time pins: experts and PLE rows (the spill to the SSD when they do not
fit, `plugins/holon_plugins/models/qwen4_exp/deploy.py:47-53`); (2) live KV, after the tier's payload floor
(`host_floor`, kept as a trade: §7 note (2)): H tokens × 14,784 B (KV 11,968 + raw keys 2,816) — 3.61 GiB for 262,144
tokens; (3) the state tier: min(its option, what is left). *Why live KV before the tier:* the tier keeps parked
conversations, live KV serves the context; a short host loses parked prefixes first, then clamps. *Not done:* binding
host pools to memory local to the GPU (host pools placed by first touch can land in memory far from the GPU: S5d
measured 2.7× slower copies from it, and binding them near the GPU before first touch (`mbind(MPOL_BIND)`) removes it) —
a platform follow-up (§11).

**D10 — Prefix reuse and the state tier.** The core's mechanics are unchanged: a host-placed unit is shared by
refcount, published, evicted with its chain and parked like any unit. `std.state_tier` changes: (i) where a pool is
host-placed it copies through `device_view` on both sides with `copy="dma"` (a host-to-host batch); (ii) its page
share is split **by bytes a token** (unit bytes / tokens per unit), so every page spec holds the same tokens, and
`per_block` is taken per pool (`block / tokens_per_unit`) — today's equal-units split (`tier.py:176-181`) would hold
151K tokens of `kv` at page 4 against 605K of `idx` on the 3090 lock's 8 GiB. Write-through at insert costs ≈ 60.6 MB
of host-to-host DMA a 4,096-token chunk, and a parked conversation holds a second host copy of its KV; holding
host-placed units by reference is deferred (K's D15). No Qwen4 lock configures an SSD level, whose floor
(`tier.py:186-187`: `max_seqs × max_model_len` a page spec) would not fit 262,144.

**D11 — MTP and the hybrid drafter.** The MTP head's QSA layer streams like the target's (specs `mtp.*`):
`write_kv` writes the step's positions to the host pool on both paths, mirrored into the head's cache, before the
sub-steps, whose one-row resolves then hit or copy those blocks from the host (stream-ordered); 1(b) compares every step's drafts and 1(e)'s
`mtp_no_mirror` plant bites through them. `drafters.hybrid`'s n-gram lookup copies whole history rows ([max_seqs
+ 1, max_model_len] int64, `plugins/holon_plugins/drafters/ngram/plugin.py:39, 89`; S4: 26 → 52 µs for 4 rows at
262,144), though its kernel already stops at each row's length (`ngram/kernel.py:18-21`): the kernel takes the
history and the sampled slots and reads rows in place (`hist + slot × stride`), the draft tokens too
(`plugin.py:107`); the gather stays on the CPU path only. Fixed shape, graph-safe, no host bound.

**D12 — The context each lock serves.** The ladder, in order: **(262,144, host), (262,144, device), (196,608, host),
(131,072, host), (33,792, device)** — the last is today's lock. Each card's lock takes the first rung at which it fits
(the start does not clamp it on the card's desktop) and acceptance 4 passes; (262,144, device) fits only where
the device paged pools hold 262,144 tokens of resident KV beside an unchanged expert arena (the RTX 5090: 3.95 GiB of
its ≈ 5 GB spare). `holon serve` with no flag serves the lock's context, clamped by host RAM (D3, D9);
`--max-model-len` up to 262,144 streams on every card (`qsa.kv=auto`), its short-context cost in the README (4).
Without a lock the `auto` context is unchanged (min(trained, 32,768)).

**D13 — Benchmarks.** (a) **Strata S-long:** the S-rec arm (`v1-qwen4-35b.md` §8) with setup's long-context flags,
`--max-context 262144 --kv int8 --kv-resident 32768` (`gpu_fit.py:426-460`), drafting off or setup's MTP. Its expert
cache fits every expert on the RTX 5090 at 262,144. (b) **The long agent trace:** a `long` phase in
`bench/agent_bench.py`: one main agent working through this repository's own source at a pinned public commit
(Apache-2.0; `bench/edit_trace.py`'s approach), 4–8K tokens a turn to ≥ 180K, two side requests every 10 turns, one
subagent of ≈ 30K; the same requests to each engine. (c) RULER through NEL (2a), its data public (the harness's
bundled essays, SQuAD and HotpotQA; the tokenizer from the HF cache; NLTK's `punkt` staged offline).

**D14 — Graphs.** Every cache-path kernel (`qsa_index@2`, select, both resolve launches, the dense or sparse
attention) is fixed-shape and graph-safe (static buffers; the call counter, miss count, epochs and
maps on the device; fixed grids), so decode, verify and MTP sub-step forwards are captured at start with
`mxinO/graph-mem` like any key, the dense and sparse variants under the planner's `dense` key component. A 1-token
PREFILL row that replays a decode graph is correct without staging: its slot's new request bumped the epoch, its write
was mirrored. Capture's warm-up and padding rows address the null unit and the padding slot's map row, which no
request reads; resolve skips −1 blocks; `reset_padding()`'s bump retires every tag the profile left (capture runs after
it, `engine.py:272, 279`, and tags only the padding row's map row, which no request reads).

**D15 — The streamed path's per-step tiny ops fused** (coordinator, 2026-12-12; std and `kernels.qsa_triton` only:
no core, no new graphs, ≈ 80 KiB of statics at 4,096 step tokens). *Why:* at 1K on the RTX A5000 (the RTX 3090's
lock, streamed (131,072, host) against dense (33,792, device), `3d32a103`) a streamed step ran 0.978 of the dense one
with decoding off and 0.962 a pass with MTP, and the gap tracked the graph's node count (+52 and +177 kernels a step,
≈ 3–4 µs a node), not kernel time: `_Cache.dense_table`'s `copy_` a layer and sub-step, the drafter sub-steps'
`mapped()` and `all_blocks` ops and `prepare_device`'s row, seq and write-split metadata. `qsa_cache@1` is
unreleased, so it changes in place, every implementer and caller in one commit: (1) `resolve(..., dense=None)`: with
the dense ops' table, after its claims, the step's rows of the layer's map (first W columns) are written into it,
all-hit calls included (Triton: `_check`'s last CTA, after a barrier, with volatile loads, outside its miss branch);
`dense_table` is gone and only the step's rows are written, the only ones the dense op reads. (2) `step_meta`, one
launch a group a (sub)step: each token's row (−1 past the last), host write unit and offset (floor division, int64),
by two flags a dense cached step's blocks (`all_blocks`) and a drafter sub-step's mirror units (`mapped()`'s), into
statics a group's main-step and sub-step planners share (a group's metadata is dead before the next (sub)step's
`step_meta`); its outputs but `units` are state-free. `prepare` stays its own launch. (3) The cache's device views
are built after each materialize, not a step. *Kept, as decisions:* `_copy` stays its own launch: fresh claims take
their victims in the last CTA's CLOCK scan, globally ordered, so a check CTA does not know its slots, and one CTA's
tail cannot carry a deep step's hundreds of misses (`_check` already copies ≤ 8 units in its tail); removing the
launch needs a conditional node or a graph variant (the named next lever, ≈ +0.003 a pass). The dense op does not
read `maps[layer]` as its table: gqa's dense op is planned once a step over one table (its handle binds the pointer),
so a table a layer would be a plan a layer; hence the fold into `resolve`. Integer metadata only, the same values by
construction: every output bit-identical. Plants `qsa_meta_off_by_one` (a sub-step token's mirror unit taken from its
block + 1, at std's call site) and `qsa_dense_rows_skip` (the providers' `resolve` of a group's second layer leaves the
dense table) fail 1(b), which gains a dense phase after the trace's sparse traffic (the layers' CLOCKs diverged).

## 5. Seams

| Where | Today | Change |
|---|---|---|
| `holon.api` | — | `StateSpec.host`, `Pool.host`, `Pages.epoch`, `BuildCtx.pool(tokens_per_unit=)` (ABI 1.12) |
| `core/holon/core/assembly.py` `_bind` | paged pools on the device | a host spec's pool is a mapped host pool; a host Slot spec refused |
| `core/holon/core/memory.py` | host pools pinned at request; plugin pools fixed or fill | host-placed paged pools sized to H and pinned at each materialize; per-token plugin pools sized with the paged ones |
| `core/holon/core/state.py` | whole dirty rows uploaded | the epoch, a persistent tensor (`bump`: release, `_swap`, promote into place, `reset_padding`); scatter uploads of changed entries |
| `core/holon/core/executor.py` | sub-step `Pages` field by field | the epoch passed through |
| `std.mixers.gqa` | `kv_layer` reads `pool.view`; dense ops' facts; `kv_write@1`, `qk_rope_kv@1` | `device_view`; the `device_table` fact in the attention contracts; `kv_write@2`, `qk_rope_kv@2` with an optional mirror (`@1` is `@2` without; resident sites keep `@1`) |
| `std.mixers.qsa` | `kv`, `idx` on the device | `qsa.kv`, `qsa.cache_tokens`; host `kv` (page 4) and `idx_raw`; the paths (D5–D7), `write_kv`'s mirror; planners for staging and `idx_raw` (with a key) |
| std contracts | `qsa_index@1`, `qsa_select@1`, `qsa_attend@1` | `qsa_index@2`, `qsa_cache@1` (`prepare`, `resolve`, `seed`, `stage`; oracle, CPU provider) |
| `std.state_tier` | `pool.view`; equal units per page spec; `state_copy@1` | `device_view` and `state_copy@1`'s `copy="dma"` for host pools; shares by bytes a token, `per_block` per pool |
| `kernels.qsa_triton`, `kernels.triton_attn`, `kernels.flashinfer`, CPU reference | one-CTA top-k; grid, tail, workspace by table | D8; `qsa_index@2`, `qsa_cache@1`; `device_table` supported by triton_attn and the reference, refused by flashinfer |
| `drafters.ngram` | whole history rows copied | the kernel reads rows in place by slot |
| `models.qwen4_exp` | — | none (the mixer's options) |

## 6. Numerics, judge and predictions

- **What changes bits:** nothing in resident mode (D8 bit-equal; the epoch, appends and per-token pools change no
  bytes a kernel reads). Streamed equals resident byte for byte (1b, 1d); a short row equals today's lock if
  triton_attn is page-independent (1c).
- **Judge for the new locks:** L2 in the reference form (`v1-qwen4-35b.md` D15a) on `v1-qwen3_5` and `v1-long`, 2(b)
  for the format at length, 2(a).
- **Short-context cost x** (acceptance 4; per layer, decode, beyond today's path). **S5c** (A5000, the whole layer
  in one graph, all-hit, 5 repeats, median), as shipped (two launches): x = 5.9 / 10.5 µs at 1K dense, T = 2 / 6,
  and 5.4 / 5.4 µs at 4K sparse (one launch: 4.6 / 8.9 / 4.3 / 4.1). Components:
  the resolve 4.3–5.6 µs; the host K/V stores 0.7–4.8 µs over today's device write (erratic on this host's 4 GB/s
  mapped stores; the desktops store at 22–46 GB/s, S1b); `qsa_index@2` +0–2 µs (the earlier raw keys read from the
  host when a block completes); the mirror ≤ 0.3 µs; the dense op through the map at page 4 equal to page 16. Block
  boundaries are all-hit by `prepare`'s pre-claim. **S5c2** (A5000, the mean over an 8-step block cycle, 2.3–2.4
  tokens a verify pass): without `prepare` boundaries add 2.7–7.9 µs a step at verify; `prepare` as one launch for 10
  layers (2.7–3.8 µs a launch, so it must be shared, as D5 has it) gives x = 7.1 / 7.7 / 9.2 µs at 1K dense, T = 2 /
  6 / 12, and 6.2 / 5.7 / 9.2 µs at 4K sparse, with 0 misses a cycle. Predicted on the desktops (pools in near
  memory, faster stores): x ≈ 6–7 µs at T = 2–6, ≈ 9 µs at T = 12. **Budgets**
  (panel C, `local/tmp/long-context/panel-c/rev2_short.py`; 10 QSA layers with drafting off; the expert cache given
  up at ≈ 169 µs a GiB on the RTX 3090), per layer at 0.98:

  | card | 131,072 | 196,608 | 262,144 |
  |---|---|---|---|
  | RTX 3090 | 10.1 µs | 7.1 µs | 3.9 µs |
  | RTX 4090 | 8.5 µs | 5.4 µs | 2.2 µs |
  | RTX 5080 | ≈ 8.5 µs | ≈ 5.5 µs | ≈ 2.3 µs |
  | RTX 5090 | — | — | 7.4 µs |

  Hence acceptance 4's predicted rungs. The per-pass cell (drafting) has its own budget, 0.29 ms a pass on the RTX
  3090 at 131,072, against 13 sites (10 layers, the head's `write_kv` and its sub-steps) plus the head's `prepare` and the arena's extra verify
  fetches (up to 0.37 ms if exposed, panel C). Step 0 measures both terms before the ladder: **S5c on the RTX 4090
  and 5090** (the tightest card and the 7.4 µs one; the host-store term is the desktops'), over a block cycle — ≥ 8
  consecutive positions crossing 2 block boundaries at T = 1 a row, and verify passes at T = 6 (offload) and 12 (RTX
  5090) with accept lengths drawn from each lock's measured tokens a pass, the head's sites included; and **S6**
  (today's locks with VRAM held by a side process — arms A, 0.23, 0.41, 0.60 GiB —; one slope regressed on the
  arena each arm logs, arm A the origin, with its CI; a 0 GiB side-process arm only on a rerun; RTX 3090 and 5080, the RTX 4090 by the 3090's µs a GiB a token on the same gen4
  link). The 4K and 32K cells add the sparse path's misses: zero once warm for one row ≤ 32K.
- **Decode at long context** (acceptance 3): Strata keeps 0.93 of its 32K decode at 254K on the RTX 5090 (§3). Holon
  at 256K adds, a token over 10 layers (plus the MTP layer's sites with drafting): selects with D8 ≈ +0.4–0.8 ms over
  32K's (A5000-class; ×0.4 on the RTX 5090) and misses of 1.1–1.6 MB a token (S2 at a 32K cache; Strata 1.58 MB),
  ≈ 23–33 units a layer at T = 1. Misses are latency-bound: S5b measured 50 misses at T = 1 at 47 µs a call, the copy
  bimodal (≈ 11 or ≈ 38 µs). **S5d** found the cause: host pools placed by first touch can land in memory far from
  the GPU; binding them near the GPU removes the bimodal copy: ≈ 30 misses copy in 10.2 µs (p90 11.1) every time,
  against 27.5 from far memory. A call is the check (≈ 10.2 µs)
  plus the copy (≈ 10.2 µs, 13.8 with launch latency), two launches: ≈ 20–24 µs, +15–19 µs a layer over 32K's all-hit
  resolve, +0.15–0.19 ms a token over 10 layers (S1b's desktop timings are from near memory). The RTX 3090 then keeps
  0.88–0.93 of 32K, the RTX 5090 0.88–0.95 → r256 / r32 ≈ 0.95–1.00 against a bar of r32 − 0.05 (0.944 relative on
  the 3090): **borderline on the 3090 and 5090 at 256K decode off**. Lever: D8's decode top-k target. A5000 spike timings bind their pools near the GPU.
- **Prefill at 256K:** C's model (panel C, round 1) with D8 predicts 1.12–1.14 on the RTX 5090 (the smoke confirms
  Strata's 0.81 slope); staging adds N² / (2 × chunk) × 11 × 1,088 B of gathers over a 256K prompt, less the cached
  32K: ≈ 97 GB at 4,096-token chunks (3090 / 4090 / 5080: ≈ 3.7 s at 26.6 GB/s, ≈ 5%), ≈ 47 GB at the RTX 5090's
  8,192 (≈ 1.0 s at 45 GB/s), included.
- **Short-context prompt costs** (the 32K prefill cell): regathering every chunk's prefix from the host cost a 32K prompt
  1.76 GB over PCIe (2.9–4.0% of the RTX 4090's 32K prefill, panel C). Now: each chunk is mirrored into staging and
  seeded into the cache, so a ≤ 32K prompt reads nothing over PCIe after its first chunk; what remains is the host
  stores, 32,768 × 14,784 B = 0.48 GB (≈ 19 ms, 0.6% of the RTX 4090's 32K prefill), the seeds (8 × 49 MB = 0.39 GB
  device to device) and staging from the cache (≈ 3.5 GB device to device), ≈ 0.7–1.0% in all on the RTX 4090
  (`local/tmp/long-context/panel-c/rev3_prefill.py`, less its 392 MB read-back). Plus the expert arena's prefill cost
  (≈ −2% a 0.44–0.49 GB, `v1-qwen4-35b.md:827-829`: ≈ −1% at 131,072). Predicted 32K prefill ratio on the RTX 4090
  at 131,072: ≈ 0.975–0.985 against 0.97 (S6 measures the arena term).

## 7. Memory fit

**VRAM at (262,144, host)**, offload cards (H = 262,144, `max_seqs` 2): pooled keys 1,408 B × H = 0.344 GiB; block
caches 11 × 8,192 × 4,352 B = 0.365 GiB; the staging region 272 MiB (0.266 GiB); maps and tags 0.01 GiB; the select
workspace ≤ 32 MiB; the rotary tables (gqa's and the indexer's, [max_model_len, 64] f32) 2 × 64 MiB. **≈ 1.14 GiB**
against today's 0.51 GiB of state + 17 MiB workspace + 2 × 8.25 MiB tables = 0.54 GiB: **+0.60 GiB (0.64 GB) of
expert cache given up** — 2.9 share points of 21.95 GB on the 24 GB cards (each ≈ 0.22 GB, `v1-qwen4-35b.md` §5),
5.6% of the RTX 5080's 11.5 GB arena. At (196,608, host): 0.95 GiB, +0.41; at (131,072, host): 0.77 GiB, +0.23.

**The RTX 5090** (`max_seqs` 4, `max_verify_tokens` 12 by `std.spec.cost_k`,
`std/holon_std/spec/cost_k/plugin.py:75-77`; no fill pool, so its paged pools take what is left, H = `max_seqs ×
max_model_len` = 1,048,576): caches 0.365 GiB (G = 6,156 < 8,192) and tables 0.13 GiB fixed; the per-token pools
(10 layers' pooled keys, `mtp.idx`, staging: ≈ 2,496 B a token) take the whole ≈ 4.5 GB left at equal tokens, ≈ 1.8M
— pooled keys ≈ 2.3 GB and staging ≈ 2 GB, of which ≈ 0.8M tokens lie beyond H unused (VRAM nothing else wants);
the experts all resident. At
(262,144, device): 3.95 GiB of KV, its 4 slots sharing 262,144 tokens.

**Host RAM** (live KV; the rest as today: ≈ 43.7 GiB pinned on the offload cards by the design (31.43 GiB measured at
the final head, the RTX A5000 with the RTX 3090's lock), 19.0 on the RTX 5090, each with its tier: 8 GiB on the offload
locks and on the RTX 5090 (4 GiB there before 2026-12-12, §11); headroom max(6 GiB, 5%)):

| start | H | live KV pinned | pinned before the tier | the card's desktop |
|---|---|---|---|---|
| RTX 3090 / 4090 / 5080 at 262,144, `max_seqs` 2 | 262,144 | 3.61 GiB | ≈ 47.3 GiB | the tier's 8 GiB fits |
| RTX 5090 at 262,144, `max_seqs` 4 (the `qsa.kv=host` opt-in) | 1,048,576 | 14.4 GiB | ≈ 33.4 GiB | the tier fits (8 GiB; 4 as designed) |
| an offload card, the clamp row of 6(b) (measured: the RTX A5000 with the RTX 3090's lock, 42.25 GiB) | 131,200 | 1.81 GiB | 33.24 GiB | the tier at its payload floor (0.18 GiB) |
| an offload card, 48.5 GiB (measured, as run) | 262,144 (the PLE pinned: it fits at 31.43 GiB of pins) | 3.61 GiB | 35.04 GiB | the tier 4.6 GiB |

## 8. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | Done: S1, S1b (all four desktops), S2, S3, S4, S5, S5b, S5c (A5000), the Strata smoke. Left: S5c on the RTX 4090 and 5090 over a block cycle; S5d (the miss copy's slow mode); S6 (running) | evidence; §6 and 4's predicted rungs restated before step 5 | 1.5 |
| 1 | The core seams (D3) after `mxinO/graph-mem` lands and this branch rebases; the toy proof | 1(a), 7; core tests | 1.5 |
| 2 | std: options, host `kv` and `idx_raw`, `qsa_index@2`, `qsa_cache@1` (contracts, oracles, CPU providers), the paths, the planners, gqa's `device_view` and `device_table`, the tier; Triton providers; the n-gram bound | 1(b), 1(c) on sm_86, 1(e) | 4 |
| 3 | D8 | 1(c); S3 rerun; FN's 32K decode check | 2 |
| 4 | Qwen4 on the A5000: 1(d); 2(b) on the RTX PRO 6000; L0 on sm_89, sm_120, memcheck | **stop: exact** | 2 |
| 5 | Cluster: D12's ladder with 4 and 6 per card; 4's reported 262K cells; 3; the long trace and 5; RULER 2(a) on the RTX 5090 | **stop: the speed table** | 5 |
| 6 | Locks (`tune`), propagation ×3 on four classes, full suite, `run_all.sh`, `check_locks.py --release`, the panel's code review, plan §10, README (9) | 8, 9 | 3 |

## 9. Risks and deferred items

- **R1 — short-context speed on the 16 and 24 GB cards** (acceptance 4): the ladder decides. Levers, in order, each
  fixed before the rung it would serve is measured: the staging region lent from the expert arena between prompt
  steps (Strata's borrow: −0.27 GiB at 262,144), `qsa.cache_tokens` 16,384 on offload locks (−0.18 GiB; the 32K
  cells then miss).
- **R2 — 256K prefill and decode** rest on D8; L1 (exact tensor-core scores, a bits change) and L2 (prefetching the
  next layer's staging, +1 region) behind it.
- **R3 — PCIe contention on offload cards:** S1b: a gather during a 256 MiB copy drops to 16–21 GB/s on the 24 GB
  cards; decode misses (1.1–1.6 MB a token) are small beside the expert stream.
- **R4 — the second sequence:** H = 262,144 is shared by two slots on the offload cards (the paged floor is one
  `max_model_len` and is not recorded in plans, `core/holon/core/plans.py:44-45`); a 200K main agent leaves 62K to a
  subagent, beyond which the scheduler preempts. 5(b) counts it.
- **R5 — the prompt stall:** with `chunk_with_decode` 0 a 200K prompt stalls other streams for its whole prefill.
- **R6 — `_swap` drops a row's cache** (its epoch bump): only for concurrent requests decoding identical tokens,
  ≈ 24.6 MB refetched each publish; per-span invalidation if it shows.
- **Deferred:** the tier holding host-placed units by reference (K's D15); binding host pools to memory local to the
  GPU; GLM's DSA on the seam; contexts beyond 262,144; Flash-Next's locks (same mixer, `qsa.kv=auto` serves it on request).

## 10. Review log

**Rev 0 → rev 1** (panel round 1; every finding taken unless noted).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A blocker | The map reset "at a PREFILL row" is skipped when a 1-token PREFILL row replays a decode graph, and never runs for `mtp.*` | Tags with a per-row epoch (D3, D5); D14 |
| 2 | A blocker | The side-stream write-back races the tier's write-through and a freed unit's next writer | In-stream before `done` (rev 1); no write-back at all (rev 2, D6) |
| 3 | A major | `_swap` and promote into place re-point a running row's columns, unseen by the cache | The epoch bump (D3) |
| 4 | A major | MTP `write_kv` rewrites positions without invalidation | Every writer invalidates what it wrote (superseded by row 50: mirror writes) |
| 5 | A major, B major | gqa, QSA and the tier read `Pool.view` (a host pool's CPU tensor); the tier cannot tell a host pool | `Pool.host`; `device_view`; the tier's DMA for host pools |
| 6 | A major | Staging and `idx_raw` have no planner home; a keyless planner turns graphs off | QSA's planners (§5) |
| 7 | A major | Row groups change `qsa_attend`'s splits | A staging region ≥ H (D6) |
| 8 | A minor | The chunk region one unit short a row | Moot in rev 2 (no chunk regions) |
| 9 | A, B minor | D3's "one pin", H's own bytes, `host_memory` 0 in process, no device paged pool | D3 restated; `auto` needs a host budget (D4) |
| 10 | A minor | Stamps need a device counter; victims' unmap; overflow columns; strided HND blocks | D5; page-4 units (D2) |
| 11 | A, B minor, C major | Kernel stores into mapped memory on the prompt path | S1b shows them fast on the desktops: kept, on both paths (D6) |
| 12 | B major | `kv_stage@1` duplicates `state_copy@1` | Dropped |
| 13 | B major | A block cut from a 16-token page is 8 strided pieces | Host `kv` units of 4 tokens (D2) |
| 14 | B minor | Capping device paged pools at H is needless | Dropped |
| 15 | B minor | The departure from plan §10's `DeviceResolver` unrecorded | §3 |
| 16 | B minor | `qsa.kv=auto` without a budget; C unspecified; the graph key's mode redundant | D4, D5, D14 |
| 17 | B, C | Test economy and coverage of acceptance 1 | Acceptance 1 |
| 18 | C blocker | 256K prefill predicted to fail | D8's tiled scores and radix top-k |
| 19 | C major | Acceptance 3 anchored to another session; MTP spans too few | Same-session r32, min(0.95, r32 − 0.05), ≥ 8 spans over a shared prefix |
| 20 | C major | Acceptance 4 ignored the streamed path's fixed costs | D8; S5; the ladder (D12) |
| 21 | C major | RULER, MTP-decode noise, KL bars that do not bite | Pooled RULER gate; ms a verify pass; 2(b) against 32K |
| 22 | C major | 1(d) may never evict; plants that cannot bite | C pinned at G with counters; plants on the tiny test |
| 23 | C major | 6(b)'s cgroup sizes miss the clamp window; 6(c) tautological | Rev 1 sizes; superseded in rev 2 |
| 24 | C minor | §7 arithmetic, the RTX 5090 missing | §7 |
| 25 | C minor | 13 selects a pass; the reset burst | §6; the seed |
| 26 | B minor | R4 self-inflicted by the paged floor | Kept as a risk |

**Rev 1 → rev 2** (panel round 2; S1b, S4, S5, the Strata smoke; the coordinator's option A for acceptance 4).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 27 | A blocker | The startup profile's steps leave tags (slot, block, 0) on real slots; slot 0's first request hits garbage | `reset_padding()` bumps every row; tags start at row −1; plant `no_materialize_bump` (D3, D5, 1e) |
| 28 | A major | A staged mixed step's decode rows are never invalidated | Invalidation on both paths (superseded by row 50: mirror writes) |
| 29 | A major | MTP's prompt-step write-back lands after its sub-steps read the host | Writes go straight to the host (S1b); no write-back (D6, D11) |
| 30 | A major | The tier's equal-units split wastes 43% at mixed page sizes; `per_block` from one page | Split by bytes a token; `per_block` per pool (D10) |
| 31 | A major | The staging region "of H tokens" has no allocation point inside the budget | A per-token plugin pool sized with the paged pools (D3, D6) |
| 32 | A, B minor | The epoch must pass to sub-step `Pages`; a promote into place writes no column, so its bump is never uploaded | The epoch its own upload field, one `bump` helper at every site (D3); 1(a) covers promote and materialize |
| 33 | A minor | `qsa.cache_blocks` below G breaks the guarantee | `qsa.cache_tokens` refused below G × 4 (D4) |
| 34 | A minor | A `_swap` bump drops the row's cache (perf) | R6 |
| 35 | B minor | D6 and D14 disagree on a 1-token PREFILL row's path | The path follows the planner's key (D6) |
| 36 | B minor | Do not wrap gqa's planner; gqa needs only `device_view` | QSA plans gqa's kernels with its own tables (D7) |
| 37 | B minor | +45 core lines low | +70 with the per-token pool and appends (D3) |
| 38 | C major | Acceptance 4's predicted rungs contradict §6's resolve cost | S5's x measured; the parallel resolve (D5); the dense path kept through the cache (D7); predictions by rung (§6, 4); bars kept (coordinator, option A); 262K's cost reported per card |
| 39 | C major | §6's decode prediction ignores the Strata smoke | §6 rebuilt: borderline on the 3090 and 5090 at 256K decode off; C = 32K tokens (D5) |
| 40 | C major | No test sees `write_kv`'s invalidation | 1(b) compares drafts and logits; plant `mtp_write_stale` (superseded by row 50: `mtp_no_mirror`) |
| 41 | C major | The 51 GiB cgroup most likely does not clamp; the 48 GiB row's pins | MemoryMax derived from 6(a)'s log, H checked against the rule; 36.6 GiB |
| 42 | C minor | 6(c) counts the GGUF's page cache | `memory.current` − file pages |
| 43 | C minor | 2(b) mixes text with length | The same positions, growing context, paired |
| 44 | C minor | `no_epoch` and `late_writeback` bite only in narrow scenarios | Prompts differing in their first 4 tokens, stale-hit-with-different-bytes counter; `late_writeback` gone with the write-back |
| 45 | C minor | RULER's precedence unstated | A length below −5 escalates over a pooled pass (2a) |
| 46 | C minor | L0 misses the tiled-score tiles where bugs live | 1(c) |
| 47 | C minor | §6 details | §6 |
| 48 | Coordinator | Explicit `--max-model-len 262144` on every card; README on agent clients' windows | D12; acceptance 4 (reported), 5(b), 6, 9 |

**Rev 2 → rev 3** (panel round 3).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 49 | A blocker | An epoch "field" lives in one of the executor's two uploader arenas; a small step reads the other, stale | A persistent device tensor updated by `up.after(copy_)` (D3); 1(a) bump → large step → small step |
| 50 | A major | Invalidation inside the parallel check races it | No invalidation: mirror writes through the residency map (S5b: the re-read floor costs 9.3–12.4 µs a layer against 4.7–5.5 all-hit), with the map invariant kept by the claim (D5) |
| 51 | A major | The seed can claim more than C in one call | Capped at C − G for the whole step (D5) |
| 52 | A major | Appending uploads miss `reset_padding()`'s overflow columns (left at unit 0) | Scatter uploads of every changed entry (D3); 1(a) checks the overflow columns |
| 53 | A minor | FlashInfer accepts `device_table` | It refuses; providers listed (D7, §5) |
| 54 | A, B minor | The per-token pool's minimum; the host pool's null unit and the clamp | The core sets `min_units` by `_bind`'s rule; H units plus the null unit (D3) |
| 55 | A minor | §7's RTX 5090 staging and pooled-key figures | §7 |
| 56 | A minor | The last-CTA claim's fences, counter reset, masked fixed grid, dedup | D5 |
| 57 | B major | The n-gram host bound breaks the drafter's graph | The kernel reads history rows in place by slot (D11) |
| 58 | B minor | Per-row range uploads cost a launch per row per table | One scatter per table (D3) |
| 59 | B minor | `device_table` sites should see no host table; QSA would duplicate gqa's kernel selection | `host_table = None`; gqa's `planner` factory with `planner.device_table` (D7) |
| 60 | C major | The 32K prefill cell is unbudgeted; regathering prefixes costs the RTX 4090 2.9–4.0% | Seed at every chunk and stage from the cache (D5, D6); §6 |
| 61 | C major | x = 4–5 µs does not follow; the budget used 11 layers and an inconsistent slope | Mirror writes (all-hit decode); §6 with panel C's budgets; S5c measures the whole layer; predictions restated (4) |
| 62 | C major | The arena's cost is modelled, not measured; the per-pass cell unbudgeted | S6 at step 0; §6 |
| 63 | C major | `no_materialize_bump` and `no_epoch` cannot bite without prefix hits | 1(b)'s trace with two prefix-hit cases; an assertion after start |
| 64 | C minor | The n-gram host bound vs the graph | As row 57 |
| 65 | C minor | `mtp_write_stale` bites only when a draft flips | 1(b) compares the head's sub-step logits bitwise |
| 66 | C minor | 256K prefill gathers per card | §6 |

**Rev 3 → rev 4** (panel round 4; S5c on the A5000; S1b on the RTX 5080).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 67 | A blocker | The claim's unchecked clear of the victim's old map entry wipes live entries; the dense op reads −1 | An epoch miss reuses its own slot; the clear is conditional and precedes the set; the invariant asserted by the CPU provider; an L0 case (D5, 1c) |
| 68 | A major | The call counter's scope across stage and seed is unspecified; the seed can find no victim | Every call takes a fresh counter value; the seed's cap is C − G − its hits; an L0 case (D5, 1c) |
| 69 | A major | The after-start assertion and `no_materialize_bump` are vacuous on CPU (no profile) | 1(b) runs the profile's steps by a test hook and asserts their tags exist |
| 70 | A minor | D14: capture runs after `reset_padding()` | Corrected; the assertion covers real rows only |
| 71 | A minor | `stale_map` bites only on a rare eviction | The provider's invariant assertion makes it bite at its first claim |
| 72 | A minor | The seed cap is below a chunk's blocks on the RTX 5090 | C ≥ G + `max_step_tokens` / 4 + 2 (D5) |
| 73 | B minor | The mirror as a second page table adds rows and positions to the write contracts | `mirror = (kv2, unit2 [T])` in the ops' own addressing; `prepare` computes `unit2` (D5) |
| 74 | B minor | A mode argument makes a union signature | `qsa_cache@1` with `prepare`, `resolve`, `seed`, `stage` (D5) |
| 75 | B minor | Stale text: `state_copy@1` in §5; rows 4, 28, 40 | Moved to the tier's row; rows marked superseded |
| 76 | C major | Block boundaries are not all-hit; S5c would time the all-hit replay only | `prepare` pre-claims a new block with no copy; S5c over a block cycle on the RTX 4090 and 5090 (§6, step 0) |
| 77 | C major | 256K misses are latency-bound and the copy bimodal | §6 restated (borderline or failing); S5d finds and fixes the slow mode |
| 78 | C minor | The 32K prefill still read 392 MB back; seed bytes | Staged writes mirror into staging; §6 restated (0.975–0.985 on the RTX 4090) |
| 79 | C minor | How the plants bite; the epoch-miss counter counts harmless cases; scenario (ii)'s order | Real-row assertion; invariant assertion; counter below the row's length; (ii) ordered (1b) |
| 80 | C minor | S6's side-process context, the RTX 4090, the noise at 131K | A side process in every arm, the logged arena, one fitted slope, the 4090 by transfer (§6) |
| 81 | C minor | "Only refreshed"; D11's plant name | "Re-tagged and re-read whole"; `mtp_no_mirror` |

**Rev 4 → rev 5** (panel round 5).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 82 | A blocker, C major | A mixed staged step leaves decode rows' cached open blocks stale with a current tag | Streamed planners refuse mixing (`mixes_row_kinds` False; refused at start); `seed` refreshes every block written in the step (D5); 1(b) asserts the refusal |
| 83 | A major | A call's claims can evict slots the same call hands out or keeps | Every method stamps what it uses or keeps first; claims re-read at claim time; an L0 case (D5, 1c) |
| 84 | A major, B minor | No `prepare` covers the head's `write_kv` positions | The step's `prepare` covers the head's layer for the step's tokens; `mtp.front=off` streams the head like a target layer (D5) |
| 85 | A minor | A fresh counter every call makes CLOCK a FIFO | Second-chance CLOCK with a reference bit (D5) |
| 86 | A minor | Does `prepare` run on staged steps? | A no-op there (D5) |
| 87 | B minor | Who owns the one-launch `prepare`; the state's layout | QSA's `kv`-group planner; state stacked per group, the caches a segmented pool; methods take a layer index (D5) |
| 88 | C minor | §6's x used a variant D5 did not specify | Dense keys: one launch, the last CTA copies; sparse keys: two (D5, §6) |
| 89 | C minor | Stale text: S6's arms; D6's "why gather the chunk" | §6, D6 |
| 90 | C minor | C on the RTX 5090 is 8,206; "pinned at G"; D4's refusal moot | D5, 1(b), 1(d), D4 |

**Rev 5 → rev 6** (panel round 6: minors only).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 91 | B minor | `qsa.kv=auto` could pick a mode that refuses to start (mixing deployments) | `auto` needs `chunk_with_decode` 0 (D4); 1(b) checks the fallback |
| 92 | C minor | `seed`'s refresh has no plant; the trace may never need it | Plant `no_seed_refresh`; tiny `max_step_tokens` ≢ 0 mod 4 (1b, 1e) |
| 93 | A, C minor | The dense keys' one-CTA copy of every miss is far slower than stated | One rule: two launches, the last CTA copies ≤ 8 misses (D5); x as shipped (§6) |
| 94 | C minor | Prefix-hit blocks are staged but never cached | `seed` caches every staged block under the cap (D5) |
| 95 | A minor | The second-chance scan is serial in the last CTA | CTA-parallel over 1,024-slot windows; worst case timed in S5c (D5) |
| 96 | C nit | The head's `prepare` launches uncounted | One head `prepare` a pass pre-claims [p, p + T + k); counted in §6 and S5c |
| 97 | S5c2, S5d | `prepare` pays only as one shared launch; the bimodal copy is first-touch placement far from the GPU | §6 restated from both; D9's deferred binding of host pools near the GPU records the measured cost |

**Rev 6 → rev 7** (panel round 7: A, B and C report nothing remaining but these).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 98 | C minor | §6's 256K call cost left out the copy launch | ≈ 20–24 µs a call; §6 and acceptance 3 restated (verdict unchanged) |
| 99 | C minor | Acceptance 3's stale S5d clause | Removed |
| 100 | A minor | Machine topology and RAM size in tracked text | Reworded: first-touch placement; "the card's desktop" |

**Rev 7 → rev 8** (panels B and C on D8's work bound, 2026-12-12; coordinator: a change to a published `@1` goes to
the panel before commit).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 101 | B major | A `longest` keyword on `qsa_select@1` changes a plugin-implemented signature (`docs/design.md` §4.5; `kv_write@2`, `qsa_index@2` precedents) and breaks `qsa_select_shift`'s 5-argument wrapper | No keyword: the idx table narrowed to the step's columns (a view); `@1`'s precondition stated |
| 102 | B minor | Why the bound is safe to drop on graph-keyed steps | Comment on `IndexMeta.cols`: key-less steps are never captured |
| 103 | B nit | Keyword-only in the text, positional in the provider | Moot (no keyword) |
| 104 | C major | A table narrower than a row's blocks corrupts silently on the GPU (stores masked by n, not the width; reads past the row) and no GPU test sees it (both 1(d) arms share the planner) | Rows clamped to the table; an `error` counter watched at commit (no extra sync); the reference asserts; L0 case one column short; plant `select_bound_short` |
| 105 | C minor | The reference's assertion covered padding tokens | Moot (no keyword; the reference indexes the narrowed table) |
| 106 | C minor | Workspace rows misaligned at odd widths | Width rounded up to 64 blocks |
| 107 | B minor | `BuildCtx.static(shared=)`'s rule unstated; QSA's table name lacks its length | The API docstring states the three conditions; QSA's name carries `max_model_len` |
| 108 | B minor | An unshared `rope@1` filler leaves the fused kernel's root table zero | `rope@1`: every asker asks for it shared; `qk_rope_kv` refuses an unfilled table at build |
| 109 | B minor | `error`: not a static; a copy a site a step; over-specified; an untracked `check()` | A static, one a model (target and head: two copies a step; each watched once; not `shared`, as it is written after the build); the selection of a row past the table unspecified; `check()` removed |

**D15** (panels A, B and C on the fusion's design, rev 0 → rev 4, 2026-12-12: A 2 majors and 2 minors, B 1 major and 3
minors, C 1 major and 2 minors), then on the build (`b1b49180`).

| # | Reviewer, item | Finding | Resolution |
|---|---|---|---|
| 110 | A major, 1 | 1(b) runs on the CPU provider, so plants inside `kernels.qsa_triton` cannot fail it; and 1(b) had no dense cached step at all | Plants that 1(b) runs: `qsa_meta_off_by_one` at std's call site (`_Cache.step_meta`), `qsa_dense_rows_skip` patching the providers' `resolve` (any provider) for the kv group's second layer; 1(b) gains a dense phase, its dense resolves asserted > 0; qsa_triton by L0 against the oracle; a GPU dense-path bitwise check (Qwen4, a 1K prompt with MTP, streamed against resident) |
| 111 | A minor (rev 3) | `qsa_dense_rows_skip` cannot bite while the layers' maps agree | 1(b)'s dense phase runs after the trace's sparse traffic (after W2), the layers' CLOCKs diverged |
| 112 | A minor, 3 | The dense rows' copy inside `_check`'s miss branch would skip all-hit calls, the common decode case | Outside `if total > 0`, after a barrier following the claims and withdrawn bids, volatile loads |
| 113 | A minor, 4 | Equivalence with today's metadata unstated | `write_unit` / `write_off` int64; every output sliced to the step's tokens; the statics' sharing safe and recorded in the code; the sub-step's clamped positions and unclamped write index, as today |
| 114 | B major, 1 | Device views kept from the profile's buffers go stale at the final materialize | Built in `_Cache.after_materialize`, after each materialize; `state()` reads them |
| 115 | B minor, 2; A major, 2 | A `step_kind` memo across three planners and namespaced plan objects; keyed by `id(plan)`, it reads a freed plan's entry | Dropped (≈ 8 µs a step) |
| 116 | B minors, 3, 4 | `blocks` sized by step tokens (8.4 MB); a second units static | `blocks` sized by `max_verify_tokens` (a dense cached step only); `units` the existing `_Cache.units` |
| 117 | C major, 1; C minor, 2 | `_check` / `_copy`, the largest per-node item, kept; the dense fold saves less than a launch, with no per-layer table | Decisions in D15: `_copy` kept (its victims' order; a conditional node or graph variant, the next lever), no per-layer table (one plan a step) |
| 118 | C minor, 3 | The conformance cases miss the sub-step clamp, padding and zero-length rows | L0 and the oracle's cases: a row at the last position with lookahead, padding rows on the padding slot, a zero-length row and a −1 tail every `step_meta` |
| 119 | A minor, 1 (build) | `step_meta`'s `blocks` write has no bound against its static | `_Cache.step_meta` asserts the step's tokens fit it |
| 120 | A minor, 2 (build) | With `units` off, `_step_meta`'s map extents were the step's T, specialised: an eager step of a new T class compiles while serving | The extents passed as 1 without `units`, and unspecialised |
| 121 | A nit (build) | `qsa_dense_rows_skip` is not at std's call site | Row 110 and D15 say it patches the providers' `resolve` |
| 122 | C major, 1 (build) | `_check`'s dense tail walked tokens × columns a block at a time in the last CTA, reloading `seq` an entry (≈ 4 µs a verify call) | A token at a time, one W-wide row at each row's first token |
| 123 | C minor, 2 (build) | `_step_meta`'s `blocks` loop ran every lane's token for any T | Bounded by the CTA's tokens |
| 124 | C minor, 3 and addition (build; both predate D15 in part) | Compiles while serving unproven; staged steps' lists at per-step offsets (Triton specialises pointers on 16 B) and their counts specialised, so `_seed` and `_stage` (and `_check`, `_prepare`) could compile variants on eager steps | Each staged list padded to 4 int32 in its upload (`stream.upload`); the counts unspecialised; `_prepare`'s lanes a token a runtime shift and its tile 16 or 1,024 lanes (decode graphs keep 16 lanes; verify graphs take 1,024: `_prepare` 3.62 against 3.44 µs, MTP at 1K; a staged step's prepare with the drafter's lookahead compiled a variant at the first prompt: found by the proof); the JIT caches of `_check`, `_copy`, `_prepare`, `_step_meta`, `_seed` and `_stage` (4, 2, 2, 6, 2, 2 on the A5000) equal after start and at the end of the dense check and of a 33,001-token staged prefill with 256 decoded, from an empty Triton cache, `graph_misses` 0 |

**Build and step 5** (2026-12-12).

| # | Reviewer, item | Finding | Resolution |
|---|---|---|---|
| 125 | The RTX 5080's acceptance-4 cell (the lead's bisect) | Row 114's resolution, device views built in `_Cache.after_materialize`, kept the profile's block-cache buffers past the start's free read: 0.379 GiB of state pools at C 8,192 (`b1b49180`) | `Pool.device_view` made once a buffer and dropped with it; `state()` asks the pool a step (`a5a8fea8`); the Pool protocol states a view's lifetime (`2d73002e`, panel B); core and tiny-Qwen4 tests fail on stored views (panels A, B clean) |
| 126 | Coordinator ruling | Acceptance 4 and 3's prefill / TTFT rows ran in the harness's configuration (prefix cache off, the tier and recurrent checkpoints stripped), not as served; the RTX 5080's streamed arena there 126 slots over `37b7b481`'s | Every claimed row as served, a no-eviction cap a run (§1, §11); the earlier rows kept as evidence; `bench/offload_ctx.py` keeps the lock's prefix cache (`040ff457`) |
| 127 | Lead (step 6) | The ladder runs on the current locks' kernel pins, carried; acceptance 8 writes the new locks through `holon_tools tune`, which may move a pin | The ladder selects the rung; the claimed acceptance-4 rows run at the final head on the tuned locks; a final-head cell failing where the ladder passed goes to the lead with the pin diff. The tuned costs carried (§11) |

## 11. Record

- **Stage 1, the 35B on the RTX A5000** (both modes start; host 131,072 equals device 131,072 byte for byte): the
  arena at (33,792, device) 18.512 GiB, (131,072, device) 16.948, (131,072, host) 18.194, (262,144, host) 17.747, so
  the streamed rungs' net cost against today's lock is **0.318 GiB at 131,072 and 0.765 at 262,144** (§7 predicted
  0.23 / 0.60). The ledger's QSA state matches §7; the rest is statics scaling with `max_model_len` (the MTP head
  built a second copy of each rotary table) and +0.05 GiB of peak. Host pinned 41.21 / 43.02 GiB against 39.41.
- **Shared statics** (ABI 1.12, core): `BuildCtx.static(..., shared=True)` gives every namespace one buffer for a
  table its name and parameters determine; the rotary tables (`rope@1`'s named table, QSA's `cos_sin`) are shared,
  so the draft head no longer duplicates them (≈ 64 MiB at 131,072, 128 at 262,144). Proven on the toy kind
  (`core/tests/test_plugins.py`). QSA's and gqa's tables differ in bits (≤ 1.2e-7) and stay separate.
- **S6b** (today's locks, VRAM held in process; `docs/dev/evidence/lc_s6b_rtx-{4090,5080,3090}_2026-12-12.json`): the
  arena lost equals the hold. Only the RTX 4090's 1K prefill misses at small holds (0.964 at 0.14 GiB, ≈ 0.95 at
  0.22, 0.92 at 0.33); the RTX 5080 meets every cell to 0.34 GiB, the RTX 3090 to 0.60. Net of graph-mem's return
  and stage 1's cost (before shared statics): RTX 3090 +0.17 / +0.39 / +0.61 GiB at 131K / 196K / 262K, RTX 4090
  +0.17 at 131K, RTX 5080 +0.23 / +0.46. **Restated acceptance 4 rungs:** RTX 3090 (196,608 or 262,144, host); RTX
  5080 (131,072, host); RTX 4090 (131,072, host) only with a lever (shared statics, then `qsa.cache_tokens` 24,576
  (−0.091 GiB) or its floor (−0.18), then staging lent from the arena (a design addendum and the panel first));
  RTX 5090 unchanged.
- **Odd lengths:** the host-placed pools are sized for the context rounded up to the prefix block, and the device's
  paged floor beside a fill pool is kept in whole units of every paged pool (the floor rounded up to their units'
  lcm; mixed pages had left the page-16 pools one unit short), so a `max_model_len` that is not a multiple of 64 is
  served as asked (65,409 had clamped to 65,408; `core/tests/test_payloads.py`, `core/tests/test_sched.py`).
- **Stage 2, the 35B on the RTX A5000 from a clean checkout of `bedf9553`:** 131,072 and 262,144 served unclamped,
  the resident pools unchanged; the streamed rungs' net arena cost against (33,792, device) **0.279 GiB at 131,072
  and 0.648 at 262,144** (shared statics returned 0.059 / 0.136; the resident arena gained 0.020). 1(d) exact at
  65,536 with C at its floor: a 64,896-token prompt and 512 tokens, 720 digests equal; the agent bench's alternate
  phase (38 requests), 8,259 equal; a forced park reloading 548 blocks; evictions and epoch misses by the hundred
  thousand, 0 errors; `select_bound_short` stops the engine. What still scales with the context besides the state
  is the target's two rotary tables and ≈ 23 MiB (no further lever).
- **The RTX 4090's lever** (coordinator, 2026-12-12), from the card's own ledger (`holon serve` starts of 6.lock,
  a748c69c against `56204ff7`, `docs/dev/evidence/lc_ledger_rtx-{4090,5080}_2026-12-12.json`): the streamed rung at
  131,072 holds 0.248 GiB of arena at the default `qsa.cache_tokens` and 0.176 at 24,576 (C = 6,144), so **0.103 /
  0.031 GiB** net of graph-mem's 148.9 MiB, against the ≈ 0.10–0.12 its 1K prefill cell holds (S6b): the lock takes
  24,576; the ladder measures the 32K cells' cost; if they fail there and the floor passes every cell, the floor; if
  no C passes every cell, escalated before any 33,792 default. Nothing pins the arena: the shared tables free one 20
  MiB allocator segment on both cards (they shared it); on the RTX 4090 (no activation loan) the worst step's
  transient blocks then map a new segment (peak 544 → 564 MiB), so its resident lock is unchanged; on the RTX 5080
  (`moe.lend_peak`, the smaller step reserved) the arena takes all 20 MiB.
- **`holon_judge bounded --lock`** starts from a lock's engine table and kernel pins (the engine args over it), and
  its prefix-off configurations drop a state tier, so a lock's deployment is judged as served.
- **RULER's stop rule** (2(a), lead and coordinator, 2026-12-12, before any real run): a reply that reaches the
  harness's own answer cap (`finish_reason` "length") is part of the benchmark, scored as the harness scores it, the
  same for both engines; the run stops on a refused sample (a status other than 200, or no usage), a finish other
  than "stop" or "length", or a prompt the engine counts under 0.99 × the harness's own count of that prompt (its
  data file's `length` less the answer cap, matched by the text's hash; a prompt not in the data also stops). A
  share of the nominal length cannot tell a cut prompt from a QA prompt ending with its last whole document (0.887 of
  32,768 in the smoke run). The runner is `judge/nel/run_ruler.py`; the container runs as the user and mounts only a
  dedicated directory of its inputs and outputs, other users' traverse bit on its path held for the run alone.
- **A load-sensitive plant test, now deterministic:** `test_moe_engine_gathers.py`'s `readahead_slot_reused`
  [stage, copies, 1] once went unseen under load and always with the test temp directory on a network file system.
  The plant now waits the read-ahead before the hits' copies (`docs/dev/v1-arena-tables.md` D11 F4), so it is caught
  on any file system, a network TMPDIR included.
- **D8** (`docs/dev/evidence/lc_d8_rtx-a5000_2026-12-12.json`): bit-equal; 256K decode at T = 1 395–435 → 84–90 µs
  a layer (≤ 100 met); a 256K 4,096-token chunk 112 → 56 ms a layer, **missing ≤ 45** (the bit-exact scores alone
  ≈ 43 ms, instruction-bound): acceptance 3's 256K prefill prediction on the RTX 5090 (1.12–1.14) assumed ≤ 45 and
  is to be read with that; L1 stays the lever. The select workspace stays 32 MiB (a 16 MiB cap cost 6% at 256K).
- **RAM-short starts** (coordinator, 2026-12-12; serve_memory records, `docs/dev/evidence/lc_ram_short_2026-12-12.json`):
  under a 41 GB cgroup H was 57,472 against a fit of 234,368, and the tier pinned 2.6 GB beside the clamped context.
  (1) The gap is the start's own memory since the budget read — ≈ 2.4–2.6 GB by the final pin, ≈ 3.0 after the
  start —, persistent: `malloc_trim` frees 0.02–0.19 GB of it; it is the heap (1.3 GB), two grammar workers (0.4 GB
  each) and the runtime. The live bound (budget − pins against RAM free − headroom) charged it already; the budget
  model now names it: the ledger keeps and the engine logs the budget left, R (what the RAM free above the headroom
  lacks of it), the tier's reserve and H, and 6(b) predicts H from them (`h_fit` in `bench/serve_memory.py`).
  (2) The tier sized itself from the budget alone: `TierCtx.host_left` is now `Ledger.host_left` (the same RAM-side
  bound), at least the reserve host-placed paged state left it: the tier's payload floor (the optional
  `FloorsTierHost.host_floor`, ABI 1.12; std's tier: max_seqs + 1 units of each payload pool, given first when fitted
  near it; a level's read-back floor is not reserved, `attach` refuses it at the clamped context). Without host-placed
  state nothing is reserved and the tier is refused below its floor, as before. Skipping the tier when H would clamp
  (the panel's preferred form) was set aside on a reason that was wrong: that Qwen4's `recurrent.policy` keeps
  tentative payloads, which need a tier (kv-tiers D8). The shipped Qwen4 locks name `prompt_end,branch`, which keep
  none (only `answer:<k>` does). The tier is kept at its payload floor as a trade, not a requirement (coordinator,
  2026-12-12): ≈ 13.1K tokens of H at 41 GB (0.18 GiB on the RTX 3090's lock; H 44,224 against 30,976 with the
  share-sized floor) for prefix checkpoint payloads that survive device eviction (D7), which agent work re-reads.
  Follow-up: if a RAM-short user case appears, measure the agent trace with and without the tier before revisiting.
  Proven on the toy tier (`core/tests/test_tiers.py`), the ledger (`test_payloads.py`) and std's tier. Ample-RAM
  starts: H and the arena unchanged; the tier unchanged while budget − pins − R ≥ its option (≈ 63.7 GiB available at
  the read on the offload cards at 262K, ≈ 45.8 on the RTX 5090), shown per row by the same H line and no "state tier
  host level" line. R at the final pin so far (RTX A5000, the RTX 3090's lock, 262,144 host): 2,619,863,040 and
  2,619,293,696 B in the two 41 GB starts (`fix41`, `fix41b`), and 2.4–2.6 GB of unpinned growth in the three earlier
  starts and two probes (`clamp41`, `clamp44`, `host131k`, `probe96`, `probe96b`): 6(b)'s band, 0.21 GB, is that range.
- **The RTX 5090's rung** (coordinator, 2026-12-12): at `1922d055` (262,144, host) missed acceptance 4 (1K decode
  0.937; per pass 0.936 at 1K, 0.976 at 32K) and (262,144, device), the ladder's next rung, passed every cell (decode
  off 1.001 / 1.018 / 1.014, per pass 0.999 / 1.008 / 1.008, prefill ≥ 0.999; tokens per pass equal). Profiled on the
  card (10.lock, 4 × 32K drafting as shipped, 4 rows a step in both arms): 12.29 against 11.61 ms a step (+5.9%), of
  which QSA's cache path 0.55 ms (`_copy` 0.33, `_check` 0.17, `_index` +0.04, `_prepare` 0.01): 4 × 32K active
  tokens against C = 32,768 a layer miss every step, and a miss is read from mapped host memory by SM loads. Both
  rungs rerun at the combined head, host then device, the first passing locked; no host-side lever for the RTX 5090
  in this milestone. **Follow-up lever:** DMA for the miss reads (as the prefill writes now are). A device lock ships
  its capacity in the start log (`holon: context: the state pools hold N tokens: k of max_seqs … at max_model_len
  … at once`) and the README states it against host's, `--plugin-options qsa.kv=host` the one flag for more long
  sequences at once; acceptance 3 and RULER are claimed on the placement the lock ships, streamed 262K reported.
- **Staged writes by DMA** (coordinator, 2026-12-12): a staged step's KV (`qk_rope_kv` into staging alone, its `@1`
  form; no contract change) and raw index keys (`qsa_index@2` into a device scratch of the written pages, a row's
  first page begun before the step gathered from the host) go to the host as whole units, one `cudaMemcpyAsync` a
  run of host-contiguous units on the compute stream (`stream.copy_runs`), when the step writes ≥ `DMA_TOKENS` (16)
  tokens a run; fewer (a fragmented host pool, many short rows) keep the SM stores. `write_kv` stages only the blocks
  it writes into. RTX A5000, 1K prefill (one session, ABBA): resident 237.4 / 242.6 ms, streamed 240.6 / 237.9
  (**≈ 1.00**; the SM stores 251.5); a layer's `_qk_rope_kv` 594 → 34 µs + a 51 µs copy, `_index` 249 → 5 µs + 15.
  Decode unchanged (8.96 / 8.96 and 9.08 / 8.96 ms, the parent commit against this). 1(b) and 1(d) bit-equal (1(d):
  the digests of c4da3679, long 720 and agent 8,259 rows, 0 errors). 1(b) now checks after every step that each
  current slot of a real row equals its host unit at the computed positions: a partial unit's copy skipped (a chunk
  ending mid-unit, then a short SM chunk) passed the bitwise trace and fails this; and logs every running row's KV and
  raw index keys below its computed length as each engine holds them (the host's, streamed), every QSA layer's and
  the head's, compared bitwise. Plants `dma_last_run_kv` and `dma_last_run_raw` (that copy drops its last run),
  `dma_no_part` (a write without attention stages none of the blocks begun before it) and `dma_no_raw_gather` (a raw
  first page begun before the step is not gathered) each fail it; the counters
  (`std.mixers.qsa.dma.<group>.{dma,sm}_{steps,runs}`, in `Engine.stats()`; 1(b) asserts on its own steps') show
  both kinds for `kv` and `idx_raw` and the head's DMA path (`mtp.kv`). **The fallback, measured** (RTX A5000, the
  RTX 3090's lock at 262,144 host, `9da862ba`): the long trace's 84 staged steps all DMA (`kv` 97 runs, 1.15 a
  step; `idx_raw` 92), and so two 8K decodes then a 32K prefill (8 steps, 8 runs; 9 with the shorter row released
  while the other decodes): a finished row's blocks stay cached, so no single-unit holes. They come with eviction:
  two rows of 1K + 8K decoded, then an unrelated 255,000-token prompt evicting 177 blocks, put its last 4 of 63
  staged steps on SM stores for `kv` and `mtp.kv` (389, 764, 382, 154 runs: decode allocates a 4-token unit at a
  time, the rows interleaved), `idx_raw` all DMA (a 16-token page alone meets the bar).
- **Staged writes under eviction** (coordinator, 2026-12-12; outcome (B)): the fallback's regime, tested (RTX A5000,
  the RTX 3090's lock at 262,144 host, `fcd5b315` from a clean archive, no other GPU job). Run 1: two rows of 1,024 +
  8,192 decoded, then an unrelated 255,000-token prompt evicting 177 blocks: `kv` 4 of its 63 staged steps on SM
  stores (1,689 runs), `idx_raw` all 63 DMA (528 runs; a 16-token page alone meets the bar), the head's groups as
  these. Run 2, back to back (16 `kv` units free at its start): two more such rows, their decode evicting 288 of run
  1's blocks and their prompts' step on SM stores (461 runs), then a second 255,000-token prompt evicting at every
  step (3,984 blocks): `kv` 4 of 63 on SM stores (2,360 runs), `idx_raw` all DMA (689). Those steps' runs, 389–765
  (`idx_raw` 104–212), exceed C's bound for a block-aligned pool (⌈chunk / 64⌉ + rows + 2, 67 at 4K) 2–11×;
  every other step copies one run a group (22 copies, the most 2,332). Their cost against the same chunk on DMA at
  the nearest depth (the run's 4K DMA steps fitted against depth, residual σ 4–6 ms): run 1 +20, +27, +23 ms and
  +108 for its last 1,048-token chunk (against run 2's DMA chunk of that size and depth), ≤ 178 ms of a 78.7 s TTFT
  (0.23%); run 2 +17, +13, +10 and +29 for its first chunk (against run 1's), the decodes' step untimed (≤ 27, the
  largest 4K excess), ≤ 96 ms of 79.35 s (0.12%): under the 1% fixed before measuring, so left. Why (A, C): decode
  takes one 4-token KV unit at a time, the rows' interleaved, so an evicted block frees single units and a chunk
  landing on them writes about a run a unit. Considered and declined (A′, a state kind's opt-in to take a row's
  units in whole prefix blocks after eviction): (i) the padding is opportunistic and the free list LIFO, so
  fragments recirculate after any exact fallback; (ii) without ledger slack (max_seqs × (R − 1) units a host pool)
  1(b)'s schedule diverges from the resident twin's. **A constraint on any padding design (A's blocker):** unit ids
  written into a table's columns at or past `real_pages` (the clamp's) stay there after the row's release frees the
  units. Once those units are reallocated, the slot's next occupant's end-of-context verify and lookahead writes land
  in another row's KV. Latent today, by three invariants: (1)
  `Engine._clamp` lowers the scheduler's `max_model_len` and the tables' `real_pages` (`StateManager.limit`) in one
  step; (2) admission and finishing use the clamped limit (`Engine.add` refuses a prompt leaving no room under it,
  `Scheduler._at_limit` and the commit stop a row at it); (3) no reservation asks more than ⌈min(computed + n, limit)
  / page⌉ units (`Scheduler._prefill`'s last chunk and `_decode` cap n at the limit, the paged kind's `units_needed`
  asks ⌈tokens / page⌉ less what the row holds, `StateManager._take` writes them from the row's held count on).
  **Follow-up:** a core chunked allocator for host-placed paged pools (R-aligned chunks, the `real_pages` cap
  through the view, ledger slack).
- **The deep prefill tails' read side** (coordinator, 2026-12-12): not folded into this milestone. The rule fixed
  before measuring folded it in if the long trace's tails of ≥ 100K, device over host TTFT, fell below 0.95 in the
  median round: rounds 0.923, 0.953, 0.952 (ABBA, RTX A5000, the RTX 3090's lock at 262,144 host and device,
  `9da862ba`; whole trace 0.962, 0.966, 0.972; below 100K 0.997, 0.977, 0.989), median 0.952. Round 0's two
  outliers (turns 14 and 25 at 0.84 and 0.70) did not recur. Profiled per request over the trace's long phase in
  order (its prefix-cache state; each request 2 staged prefill steps, all DMA): at 186K, 198 ms of host over device,
  of which `_stage` 175 (11 layers × 2 steps; attention, scoring and `_index` equal), the written units' copies 12.
  `_stage` gathers every block a row read before the step, a layer a step, by SM loads from mapped host memory:
  0.0457 ms per 1K tokens of depth, ≈ 23.8 GB/s at 1,088 B a token (the link's rate), zero at ≈ 3K tokens, so the
  block cache serves almost none of it. A copy engine moves those bytes no faster. **Follow-up: fewer gathered
  bytes**, the selected blocks' union rather than every earlier block, or more of it served by the cache; not DMA.
  The RTX 5090's decode miss reads stay their own follow-up (above).
- **A recorded level gap: MTP decode at 32K against Strata** (acceptance 3's preview on the RTX 5090 at `1922d055`,
  streamed host; coordinator, 2026-12-12). Holon 329 tok/s against Strata's 379, medians over the tails (0.868); r32,
  acceptance 3's median over rounds of each round's median per-tail ratio, 0.892 (the bar min(0.95, r32 − 0.05) set at
  `faf2ca90`, 0.842, passes every longer context, as would 0.818 from 0.868). Both arms drafted as shipped: Holon its 10.lock
  (`drafters.hybrid`, MTP and lookup, `max_draft_tokens` 6, `std.spec.cost_k`; `--auto`), Strata setup's `--mtp
  --spec 3 --spec-min-p 0.5` with its defaults (the suffix drafter on, `generate.cpp:1180`; the draft-vocabulary
  subset). Medians over the 8 tails, not composed: tokens per pass 2.07 against 1.88 (Strata offers 1.12 drafts a
  pass, 73% accepted); a pass 6.28 against 4.96 ms; drafting off both decode at 258 tok/s (3.87 ms a token). So the gap is
  step cost, not acceptance: a Holon pass costs 2.41 ms over a plain step, Strata's 1.09. The matched arms of
  `v1-qwen4-35b.md` (same sidecar, k = 3 forced, full vocabulary on both) were within 2.5% per pass (32K 6.98 against
  6.81 ms) and its S-setup row recorded the same order of gap (0.862 / 0.790 / 0.810), so it is the drafting
  configuration's: Strata's min-p cut offers about one draft a pass and drafts over a vocabulary subset, where
  Holon's lock verifies its policy's k. Streaming adds ≈ 2.4% a pass at 32K (acceptance 4). **Ours; follow-up:**
  `v1-qwen4-35b.md`'s L11 (the draft head's vocabulary subset, unbuilt) and a cost-aware early stop in the draft
  policy (Strata's min-p), measured as per-pass ms at equal tokens per pass.
- **The prefix cache off on a lock naming a tier** (coordinator, 2026-12-12; a runner's hand edit found it): `holon
  serve <Qwen4> --no-prefix-cache` was refused (a tier acts on the prefix cache). The tier and `eviction_policy`
  slots are now dropped with one line (`holon: prefix cache off: slots tier dropped …`), a kind keeping tentative
  payloads needs a tier only with the prefix cache on (nothing publishes without it), and the recurrent kind asks no
  checkpoint units then (`BuildCtx.options["prefix_cache"]`): nothing would adopt them. Lock sizes unchanged (the
  prefix cache defaults on). Proven on the toy tier (`core/tests/test_tiers.py`) and the tiny Qwen4 with `answer:1`
  (`plugins/tests/test_qwen4_exp_cpu.py`); a real Qwen4 start at the final head in the close evidence. The
  supervisor's spill entry drops the tier with the prefix cache on: harmless for the shipped locks (no `keep`), a
  start refusal for a future offload lock naming `answer:<k>` unless it keeps the tier.
- **Claimed rows as served** (coordinator, 2026-12-12, fixed before any as-served data; §1's acceptance 3 and 4):
  every claimed row is measured with both arms as `holon serve` configures them. Acceptance 4: both arms from their
  lock (prefix cache and tier on, no bench-only option; `bench/offload_ctx.py` at `040ff457` keeps the lock's prefix
  cache, a cold request reusing a token still failing the arm), the timed spans capped a run so that neither arm
  evicts (one cap, from the smaller pool: `a748c69c`'s), evictions recorded a request; an eviction's cost is
  acceptance 5's. Acceptance 3's prefill and TTFT rows: from "distinct prompts, prefix caches off" to both engines as
  served (Holon from its lock, no option stripped; Strata at its serve default, `--prompt-cache 6`), cold distinct
  prompts, the same no-eviction cap. Why: one as-served rule for every claimed row. The only data under the old
  protocol is the RTX 5090's device preview at `37b7b481` (prefill 1.13–1.15, passed), kept as evidence. The rows run
  so far in the harness's configuration (the prefix cache off, the tier and recurrent checkpoints stripped) stand as
  evidence for D15 and the views fix below, not as claimed rows; the offset it carries, on the RTX 5080 at (131,072,
  host), default C (runner A's pool dump, start only): the recurrent checkpoint pools hold 2 units (123.4 MiB, the SSM
  state's 120) at `37b7b481` in the harness's configuration, none at `a5a8fea8` there (`3d32a103`: no checkpoint units
  with the prefix cache off), 3 units (the SSM state's 180 MiB) as served at both; they trade one for one against the
  expert arena, so the harness's configuration ran 11,170 expert slots at `37b7b481` and 11,296 at `a5a8fea8` (+123.4
  MiB, +126) against 11,106 as served at both, every other pool, the profile's free read, peak and slack equal: the
  `a5a8fea8` cells ran 190 slots over as served.
- **The VRAM views leak** (found by the RTX 5080's acceptance-4 cell in the harness's configuration: 1K prefill 0.9565
  at `d19654aa`, its streamed arena 0.231 GiB under `37b7b481`'s; bisected on the RTX A5000, start only, the RTX
  3090's lock at (131,072, host), MTP on): D15 kept the streamed cache's device views of its pools from
  `after_materialize` (§10 row 114), so the profile's block cache (340 + 34 MiB at C 8,192) outlived the start's free
  read: the state pools 0.379 GiB short, 18,338 expert slots against 18,728 at `37b7b481` (`b1b49180`; free at the
  start +390 MB, the memory freed after the read). Fixed at `a5a8fea8` in core: `Pool.device_view` is made once a
  buffer and (dtype, shape) and dropped with it (every new or released buffer: the profile's free, a re-materialize, a
  host-placed paged pool pinned again, close); the cache asks the pool at each step (+0.34 µs a `state()` call against
  stored views): 18,740 slots, bit-equal; the RTX 5080's cell then passes (1K prefill 0.9926). The Pool protocol
  states the rule (`2d73002e`): a view is valid until the pool's next materialize, its tensor shared. Guarded in core
  (`core/tests/test_seams.py`: a free leaves no device view holding the old storage) and on the tiny Qwen4
  (`plugins/tests/test_qsa_stream.py`: the profile's block-cache, staging and host KV storages gone after a free and a
  re-materialize); both fail on the stored views (`docs/dev/evidence/lc_vram_views_a5000_2026-12-12.json`).
- **The allocator check at configure** (`8e576930`, `e80eb3b0`; coordinator, API ease of use): the expandable-segments
  setting is checked once, by a probe larger than any free block of the process's earlier segments (pending frees
  completed first), not on every pool after the final materialize: a Python-API caller's CUDA memory from before the
  engine no longer refuses the start where a small pool took its hole. A platform where the setting does not take is
  still refused; a probe the card cannot hold names the caller's earlier memory and the remedies. Proven in
  `core/tests/test_seams.py`.
- **Follow-up: the tuned costs at the new contexts.** The new locks carry `state_tier.step_cost` (every Qwen4 lock)
  and the RTX 5090's `spec.cost` (1.22) as measured at 33,792 (lead, 2026-12-12): re-measuring them at the locks'
  contexts (`holon_tools tune --clock`, `--spec-cost`) is out of this milestone's scope.
- **RULER, 2(a), on the RTX 5090: pass** (`docs/dev/evidence/lc_ruler_rtx-5090_2026-12-12.json`; Holon at `1922d055`,
  the 10.lock at (262,144, host), the placement at the time; Strata's S-long; 1,300 samples an engine over 32K, 64K,
  128K and 256K, inputs checked equal per sample): Holon − Strata +0.18 points pooled, 95% CI [−0.54, +0.89]; per
  length +0.68 / −0.60 / +1.32 / −1.19; 0 errors; answer-cap finishes alike (49–67 a length against 51–67). The first
  run's 256K task was stopped by the harness on purpose (the card freed for scheduled runs; no engine error, OOM or
  hang) and ran again as its own run at the same checkout, build, lock and config; no partial score is mixed in. The
  carry to the shipped (262,144, device) lock holds on one condition (lead): a long-context output digest at the final
  head on the RTX 5090, MTP on, at 131,072 or more, equal device against host; otherwise RULER reruns on device.
- **No JIT while serving.** The streamed path's six kernels (`_check` 4, `_copy` 2, `_prepare` 2, `_step_meta` 6,
  `_seed` 2, `_stage` 2 compiled variants from an empty Triton cache) gain none over a 1K + MTP 256 run and a
  33,001-token prefill + 256 decode, `graph_misses` 0: sm_86 on the RTX A5000 (`3b4e4adf`, and the 1K run at `a5a8fea8`)
  and the RTX 3090 (`d19654aa`); sm_120 on the RTX 5090 (`d19654aa`, the 10.lock at 262,144, host; device compiles none
  of them; host and device the same tokens and logits). **Scope** (coordinator, 2026-12-12): that proves the qsa_triton
  kernels; the rest of a first request's compiles (hc_triton's `_mix_gemv` and `_down_gemv`, xgrammar's `_apply`, with
  MTP on) and QSA select's reach-dependent variants are the first-use JIT fix's (`docs/dev/v1-first-use-jit.md`, merged
  at `6e6f50c4`; select's warm at `35e9a72b`). Its proof at `95e28308` (RTX A5000, the RTX 3090's lock, host KV, each of
  262,144 and 131,072 with MTP on and off, every prompt length to the context's end, a fresh Triton cache): nothing
  compiled after the start, a cached start's skipped kernels loaded from disk with no new cache entry, and a cached
  start with `--state-memory` at the auto start's pools served two cold 131,000-token prompts in 34,573 and 34,693 ms.
  At the final head (`fb03def4`), the same probe from an empty Triton cache over eight workload legs (a 4,200-prompt
  sweep among them) compiled nothing while serving on sm_89 (the RTX 4090's 8.lock;
  `docs/dev/evidence/lc_final_fb03_2026-12-13.json`) and sm_120 (the RTX 5090's 12.lock;
  `docs/dev/evidence/lc_xarch_rtx-5090_2026-12-13.json`); a warm start the same, and a cached start loaded 23 (sm_89)
  and 16 (sm_120) kernels from the disk cache with no new cache entry. QSA select's kernels on sm_120 spill nothing
  (local memory 0).
- **The RTX 5090's slow first span** (acceptance 3's preview). On the RTX A5000 (`135942e7`, the RTX 3090's
  9.lock, an empty Triton cache) a fresh process's first 32K prefill with MTP on took 8,284.7 ms against 7,422.7 /
  7,431.2 ms for the next two (+862 ms, +11.6%), all in the final chunk's step and the next, with the three kernels
  above compiled there alone; MTP off, 7,276.6 / 7,288.3 / 7,305.8 ms, nothing compiled. That explains the RTX 5090
  preview's MTP row (only C_device's span 0 slow, 13.7–13.8K tok/s). Its off row, slow at span 0 in every arm and round
  (13.4–14.0K against 16.0–16.4K tok/s, with a warm Triton disk cache, the ABBA order flipped), is a second
  first-prefill cost the RTX A5000 does not show: open, unchecked on sm_120. The deep cells run an untimed warm-up
  before each timed prompt, the same in both arms, so they are not affected. After the fix, on the RTX A5000 at
  `95e28308` (`holon serve`, the same lock, a warm cache, MTP off): 32K 7,375.3 then 7,413.5 ms; MTP on (drafting as
  the lock sets it): 7,478.1 then 7,541.5 ms; no request added a JIT cache entry.
- **Follow-up: parallel start compiles** (coordinator, 2026-12-12; higher on the list since the first-use JIT fix). A
  first-ever start (an empty Triton cache) compiles every kernel one after another: with every eager step shape compiled
  at start, a first start on an empty cache takes 6–7.5 min on the RTX A5000 (Qwen4-35B-A3B on the RTX 3090's lock: 443
  s at 262,144 with MTP on, 363–404 s otherwise), a cached start ≈ 87 s; the RTX 5090's start at `135942e7` took 244 s
  cold against 45 s warm. At `fb03def4` (12.lock, (262,144, device), MTP on;
  `docs/dev/evidence/lc_start_rtx-5090_2026-12-13.json`), an empty-cache start took 211–363 s over three tries against
  `a748c69c`'s lock's 143–161 s (the later two pairs 358 and 363 s against 161 and 152 s; state_memory, which compiles
  at start, 170–190 s against 68–71 s); a warm start 66–80 s against 54–62 s; a marker start 48–55 s against 40–52 s (a
  third warm start on `a748c69c`, which has no marker). QSA select's warm alone compiles 13 variants (8 `_topk`, 5
  `_score`) in ≈ 105 s at 262,144 (MTP off) on the RTX A5000; a thread pool (Triton's `AsyncCompileMode`, a private
  module in 3.6, so not used) cut an earlier, smaller set from ≈ 37–41 s to ≈ 10 s. The follow-up compiles every kernel
  at start in parallel.
- **Follow-up: `_score`'s 4-query float32 variant compiles in ≈ 62 s alone** (coordinator, 2026-12-13; pre-existing,
  on `main` too). One kernel taking about a minute suggests heavy unrolling or a constexpr blow-up; look at it beside
  the parallel start compiles.
- **Follow-up: QSA select's workspace outside the ledger** (coordinator, 2026-12-13; pre-existing). `qsa_select`
  allocates its score workspace in the call (up to `WORKSPACE`, 32 MiB; rows padded to 16 floats so one kernel key
  serves every width), and no ledger term reserves it: the start's profile step (a 4,096-token prefill) allocates
  ≈ 2 MiB of it, so a long-reach prefill can take ≈ 30 MiB above the profiled peak. It fits the slack. The follow-up
  sizes the in-call allocation into the profiled peak, or reserves it.
- **Follow-up: binding host pools to memory local to the GPU** (D9; coordinator, 2026-12-13). Host pools placed by
  first touch can land in memory far from the GPU: S5d measured 2.7× slower copies from it and a bimodal miss copy
  (≈ 11 or ≈ 38 µs); binding them near the GPU before first touch removes it. Not a README item: the README stays
  about what users configure.
- **Follow-up: QSA's staging region lent from the expert arena** (coordinator, 2026-12-12; a candidate for its own
  milestone). Staging holds a staged step's deduplicated blocks, 1,088 B a token (one layer's 4,352-B block a 4
  tokens): 272 / 204 / 136 MiB at 262,144 / 196,608 / 131,072, one sequence on the offload locks. It must cover the
  whole prefix: each query token selects its own top-k blocks, so a chunk's union is data-dependent up to every block,
  and one attend call over the step's T keeps `qsa_attend`'s splits (finding 7, D6). **Rejected:** (a) a window of W
  blocks attended in passes with an LSE merge (the merge reorders the softmax sums: not bits-neutral; ≈ +80 launches a
  4K chunk at 262K with W = 32K; an accuracy gate); (b) staging only the selected blocks' union (worst case the whole
  prefix, so a bounded region still needs (a)); (c) attention reading uncached blocks from mapped host memory (every
  query re-reads its blocks over PCIe, where staging reads each once). **Candidate (d):** the region borrowed per
  staged step from the arena's tail (§9 R1, Strata's borrow; the RTX 5080 lock already lends its tail), sized to the
  step's own blocks (≈ 1 MiB a 1K prompt, 34 MiB at 32K, 272 MiB a 262K row); cache-path steps borrow nothing.
  Bits-neutral for the attention (same table, units and splits; the base address moves), to be confirmed by a
  `prompt_logprobs` identity with and without the loan. Work: the store lending on every staged step, staging as a
  borrower with today's pool where nothing lends (the RTX 5090, `qsa.kv=device`), a core seam like `ActivationLender`.
  It buys ≈ 272 slots back at 262,144 on the RTX 5080 for the graphed and short steps, but the default
  `qsa.cache_tokens` stays ≈ 278 slots short of `a748c69c`'s lock after the loan, and the C values that would then
  clear the 1K prefill miss the 32K per-pass cells on block-cache misses, which a loan does not touch: alone it narrows
  the 16 GB cards' gap to 262,144 rather than closing it. Its price: a prompt beside a conversation decoding at 262K
  borrows that row's 272 MiB on every mixed step (≈ 2.7% fewer slots there), plus ≤ 272 MiB re-streamed (≈ 11 ms) when
  a loan ends. Why it is the lever (the RTX 5080 at `040ff457`, its 9.lock as served, MTP off, 16 distinct 1K
  prompts): 1K TTFT 241.0 ms at (131,072, host) with 11,106 slots, 251.0 ms (+4.2%) at (262,144, host) with 10,706;
  under nsys the gap is GPU-busy time, the expert stream's +198 MB a request against +4.1 ms busy: the loss is slots,
  and no step cost scales with the context.
- **Follow-up: sizing the context from measured memory** (coordinator, 2026-12-13). On a copy-bound card a 1K
  prefill's TTFT follows (experts − slots) × slot bytes / link bandwidth once copies exceed the kernels' time, so every
  byte the long context takes from the expert arena costs short-prompt TTFT linearly. A start-only rule cannot place a
  card: the engine logs neither the prefill's kernel time nor the link bandwidth, and the copy time depends on routing
  and residency. Options: (b) lock-relative margins, the tune recording per measured rung the arena bytes, the arena
  margin before the 1K bar fails and C's accuracy floor, the start stepping down a rung when its arena falls short by
  more than the margin; (c) (b) with a start-measured bandwidth rescaling the slope. The hole in (b): a borrowed lock's
  margin comes from the lending card's slope (an RTX 4090 on the RTX 3090's lock gets a near-zero slope and never steps
  down while copy-bound). Today a card with less free memory than the tune card keeps the lock's context (the fit
  clamp prevents a crash) and its short-prompt TTFT can exceed the 3% bar; `--max-model-len` overrides.
- **Follow-up: defaults without a lock** (coordinator, 2026-12-13; queued separately). Without a current lock, `holon
  serve` falls back to defaults that keep every expert in VRAM, so a MoE larger than VRAM runs out of memory at start
  (Qwen4-35B-A3B on a 24 GB card) rather than serving clamped to what fits. The follow-up: without a lock, offload the
  experts and step down `max_seqs` and the context when the weights do not fit.
- **Follow-up: kernel modules under a fixed memory fraction** (panel A, coordinator, 2026-12-13). Since the start's
  warm-up loads every kernel module before the free read, an engine with a fixed `memory_fraction` (the in-process
  `EngineConfig` default, 0.9) pays for the modules in that read and again in a share sized when they loaded lazily: a
  little less state memory, never an OOM. `holon serve`'s slack (fraction 0) counts them once (`f192ce12`:
  `docs/dev/v1-auto-config.md` D2); no lock sets a fraction. An engine given its `state_memory` (the tools' pinned-pool
  engine) did run out of memory (corrected 2026-12-13): since `4428649d` its uncached warm-up ran after the budget was
  materialized, beside full pools, and the RTX 5090's propagation round failed so on Qwen3.8-Flash-Next IQ3_S at 0.985.
  Fixed: `Executor.state_memory` warms an explicit budget's start on the minimum pools first
  (`core/tests/test_block_seams.py::test_an_explicit_budget_warms_up_on_the_minimum_pools`). On the RTX A5000
  (Qwen4-35B-A3B on the RTX 3090's lock at 0.985, uncached) the start's most reserved memory fell from 24.570 to 24.258
  GB (−312 MB) and its pools equal the measured start's; that card had not run out before. Accepted: the RTX 5090's
  propagation of Flash-Next IQ3_S at 0.985 passes at `fb03def4` (its 21.lock), with no OOM in the warm-up, as do the RTX
  5090's other six locks in that round (`docs/dev/evidence/lc_prop_rtx-5090_2026-12-13.json`: every lock advanced, the
  snapshot trace byte-identical over 3 runs).
- **Follow-up: the graphs test depends on earlier engines.** `test_streams_and_block_state_from_cuda_graphs` fails its
  pricing assert after any earlier CUDA engine in its process (already at `11915247`); the explicit-budget test runs
  last in `core/tests/test_block_seams.py` as a workaround. The follow-up makes the graphs test independent of them.
- **QSA select's warm: known limits and pins.** It stays beside the core's warm-up because QSA's top-k merge tile and
  score sub-batches follow the eager prefill steps' reach-narrowed table width, which no graph key carries (carrying
  it would only add graphs, and the minimum pools cannot hold those reaches). It runs on Select's first call at a
  table width, which must be outside graph capture and before serving (the profile's worst step, or the core warm-up's
  cached step); Select raises if that call is inside a capture (`95e28308`). `_topk.warmup` and `_score.warmup` use
  Triton's warmup API (launch-free), pinned to the Triton version the locks name: a Triton bump reruns
  `test_select_warm`. Known, out of scope for Qwen4: the weighted path (`w`, `_score_weighted`) warms only `_topk`; a
  cut at or under the budget's blocks takes `_topk` with an empty workspace (its own key), which any short request
  compiles at start.
- **Follow-up: resolvers name the model** (panel B, coordinator, 2026-12-13). `holon serve` pins a reference to the
  hub revision its newest lock recorded (`source.toml`, written by the tools); to find the locks of `<repo>:<TAG>` or
  `<repo>/<file>` the core splits the reference at `:` and `/` and matches a name ending in the tag or file name: the
  hub sources' grammar, in the core. The follow-up: an optional `Resolved.name` (a minor ABI step) through which a
  resolver reports the canonical model name, which the core then matches exactly.
- **Offline-tuned locks record no revision** (coordinator, 2026-12-13). `holon_tools tune` and `propagate` write
  `source.toml` (the revision and its commit date) only online; offline they log that the revision was not recorded
  and that the next online run records it. A model whose locks record none serves the hub's latest files. Release
  tunes run online.
- **A tag matches by suffix** (lc-rev review, 2026-12-13). Pinning takes `<repo>:Q4_K_M` to the locked names ending
  in `Q4_K_M`, `…-UD-Q4_K_M` included, and prefers the shortest, as the resolver picks; the commit date decides among
  that name's builds. Where the resolver still picks another file (one with no lock), that is not a mismatch: the
  start logs which file the tag picked and that it has no lock, and serves on defaults; the lock's own file as another
  build fails the start, naming both.
- **A pinned HF checkpoint read from the cache** (lc-rev review, 2026-12-13). A locked HF start reads the pinned
  commit's cached snapshot without listing the hub when it holds `config.json`, the index's shards and a tokenizer
  file. A file the source's patterns match that an older fetch skipped (a chat template, say) is fetched only by a
  start that lists the hub: `holon serve <repo>@main`, or one whose cached snapshot lacks those files.
- **The RTX 5090's rung and its capacity** (coordinator, 2026-12-12): the lock is (262,144, device). Acceptance 4 at
  `37b7b481` failed (262,144, host) and passed (262,144, device) in every cell and round; at the final head (`fb03def4`;
  `docs/dev/evidence/lc_acc4final_rtx-5090_2026-12-13.json`), its 12.lock against `a748c69c`'s 9.lock (3 rounds,
  medians; the ratio adjusted for the state tier's page drops, raw in brackets where it differs), device passes every
  cell: off decode 1.000 / 1.019 / 1.011 (1.014) and prefill 1.000 / 1.008 / 1.012 (1.015) at 1K / 4K / 32K; MTP per
  pass 0.999 / 1.007 (1.008) / 1.008 (1.011), MTP prefill 0.999 / 1.009 / 1.012 (1.015), tokens per pass equal. The host
  opt-in, reported and not gated: off decode 0.985 / 1.008 / 0.997 (1.000) and prefill 0.979 / 0.988 / 1.000 (1.003);
  MTP per pass 0.980 / 0.995 / 0.986 (0.989), MTP prefill 0.970 / 0.985 / 0.912 (0.915). The MTP 32K prefill shortfall
  is host + MTP's known long-prompt cost: five of eight spans run at ≈ 12.6–13.1K tok/s against ≈ 15.4–15.7K on device,
  not explained by the DMA step counts or the tier's stores. Device holds **316,288 tokens: one 262K conversation at a
  time** (the start log at `fb03def4`, with no flag and with `--max-model-len 262144`: "the state pools hold 316,288
  tokens: 1 of max_seqs 4 sequences at max_model_len 262144 at once"). Host holds **1,048,576 tokens: four** (H =
  1,048,576; 10,880 MiB of host KV, 2,560 MiB of raw index keys). Host is an opt-in, `--plugin-options qsa.kv=host`.
  **Acceptance 6(a) at `fb03def4`: meets its bars** (`docs/dev/evidence/lc_6a_rtx-5090_2026-12-13.json`): the lock
  serves the context with swap 0 with no flag, with `--max-model-len 262144` and in the host opt-in; peak VRAM 31,370
  MiB (the process, at the 262,080-token request); host pins 11.0 GiB at build and the 7.98 GiB tier (the host opt-in
  adds 14.44 GiB of KV pools); the process's anonymous memory at the budget read 0.60 GiB; R, logged on the host row,
  2.68 GiB. Least free memory, a measurement: 754 / 754 / 740 MiB against slacks of 760 / 760 / 758 MiB (no flag /
  `--max-model-len 262144` / host; the known issue below). A real serve: a 3K prompt's TTFT 0.62 s, two cold 32K
  prompts' 2.42 and 2.08 s (the slow first span, above). When `qsa.kv=device` keeps the KV in VRAM where `auto` would
  stream it, the start log has two lines: core's context line (what the pools hold) and std's, which names the opt-in
  once at build. The agent-trace gate chose device (device ≥ host in TTFT and decode in every phase, with equal prefix
  hits); it stays the decision's record, its absolute MTP timings taken on the moved MTP head (below), and the
  device-against-host figures this document and the README cite are the final head's (the host opt-in row above and
  acceptance 3's final set below). **Acceptance 5(b)'s gated part, the RTX 5090 against Strata, at `fb03def4`: pass**
  (`docs/dev/evidence/lc_5b_rtx-5090_2026-12-13.json`): `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag (the
  12.lock, (262,144, device)) against S-long through its OpenAI server on the long trace (`f10797ba`), ABBA, 3 rounds.
  Holon's TTFT sum is 0.867× Strata's (20.82–20.93 s a round against 24.03–24.19 s; the bar ≤ 1.10×) and its decode
  0.963× (406 against 422 tok/s; the bar ≥ 0.90×); no clamp, no OOM, swap 0, no request errors; prefix hit 0.9996; the
  largest prompt 186,213 tokens; peak VRAM 31,572 MiB. The `37b7b481` preview's higher decode (428.8 tok/s) loaded the
  other revision's MTP head (`3260a77d`'s first shard), so it is not comparable. 5(b)'s completion on the RTX 3090, RTX
  4090 and RTX 5080 at `fb03def4`: pass (`docs/dev/evidence/lc_5b_others_2026-12-13.json`; one run a card, no Strata
  arm, no timing gate). Every start passed the pin check (revision `85a51187`, the card's own lock). The RTX 3090 served
  its 11.lock with no flag, the RTX 4090 its 8.lock and the RTX 5080 its 12.lock under `--max-model-len 262144`; each
  start log states "the state pools hold 262144 tokens". On all three: the trace `f10797ba`, 37 requests, 0 errors, no
  clamp, no OOM, swap 0, prefix hit 0.9996 of the re-read tokens, 0 preemptions, the largest prompt 186,213 tokens. Peak
  VRAM, TTFT p50 and decode: RTX 3090 23,892 MiB, 1.62 s, 190 tok/s; RTX 4090 22,376 MiB, 0.99 s, 204 tok/s; RTX 5080
  15,484 MiB, 1.22 s, 200 tok/s. **Caveat (B):** the gate's traces never filled device's pools (largest prompts 28,458
  and 186,213 tokens, hits equal on both arms). So the gate does not measure the regime host is built for, several long
  conversations kept at once, where device must evict prefixes that host keeps. The lock's state tier is the offload
  locks' shape, 8 GiB with half for KV pages (coordinator, 2026-12-12; 4 GiB / 0.25 before).
- **Known issue: least free memory on the RTX 5090.** At (262,144, device) and in the host opt-in, serving long prefills
  takes the GPU's least free memory 4.6–18.6 MiB below the slack (main measured 11–17 MiB, `docs/dev/v1-graph-mem.md`; a
  forced-lock control on the other revision's file, 25.4 MiB). This is graph-mem's pre-existing undercount of the
  activation profile: the start profiles on the minimum pools from an emptied cache, not on the served layout. Ruled
  there as option (a) on 2026-12-12; not new on this branch; no OOM in any run. On 5(b)'s long trace (1 s sampling) the
  RTX 3090 sits at the slack within the start log's 0.01 GiB print rounding (−2 MiB; the rounding ±5.1 MiB); the RTX
  4090's −5.5 MiB is past that rounding (its slack printed as 0.23 GiB: −0.4 to −10.6 MiB, and 1 s sampling can miss a
  lower point), so it may share the issue; the RTX 5080 holds 183 MiB above it. The follow-up stays graph-mem's: profile
  the worst step on the served layout, or add a fragmentation allowance to the slack. The instrumented run
  (`docs/dev/evidence/lc_lowfree_rtx-5090_2026-12-13.json`) confirmed: the low comes at the last full 8,192-token eager
  prefill chunk, inside the caching allocator's reserved segments; memory outside torch flat; least free identical
  across 5 back-to-back 131,072-token requests (no leak).
- **The RTX 5080's rung** (coordinator, 2026-12-12 and 2026-12-13;
  `docs/dev/evidence/lc_ladder_rtx-5080_2026-12-12.json`): the lock is (131,072, host) at the default `qsa.cache_tokens`
  (its 12.lock; L2 in the reference form passes, top-1 91.292% on v1-qwen3_5 and 86.422% on v1-long; against
  `a748c69c`'s 8.lock at 33,792 at `fb03def4` (3 rounds, medians): off decode 0.989 / 1.001 / 1.001 and prefill 0.974 /
  0.994 / 1.004 at 1K / 4K / 32K; MTP per pass 0.988 / 0.993 / 0.988, tokens per pass equal; main expert slots 11,106
  against 11,256 (MTP off) and 10,270 against 10,440 (on)). (196,608, host) at the default `qsa.cache_tokens` passed
  every gated cell as served against `a748c69c`'s lock at `2d73002e` (6 rounds, the harness's near-bar repetition, a
  median within 0.003 of a bar running 6: off 1K decode 0.9840, off 1K prefill 0.9728, MTP per pass 1K 0.9823 and 32K
  0.9808; two cells' rounds on two cards, paired per round, neither card one-sided; main expert slots 10,086 (MTP) /
  10,918 (off) against 10,440 / 11,256), and failed at `fb03def4`: off 1K prefill **0.96696 over 3 rounds** against
  0.97, every round under the bar (0.9585 / 0.9688 / 0.9670): a fail by §1's rule. (262,144, host) failed at every C as
  served: default (prefill 0.9583, MTP per pass 1K 0.9770), 24,576 (MTP 32K per pass 0.9693), the floor (32K per pass
  0.9684, prefill 0.9582); slots 9,908 / 9,988 / 10,082 (MTP). `--max-model-len 196608` and `262144` are supported and
  stated as the trade (196,608 at `fb03def4`: off 1K prefill 0.967, off 1K decode 0.985; the 253,952-token deep cell
  under an explicit `--max-model-len 262144`, measured at `2d73002e` against `37b7b481` (median paired ratios): off
  prefill 1.0004, off decode 1.0017, MTP decode 1.0060). The VRAM lever that would narrow the gap, the staging region
  lent from the arena, is the follow-up above; alone it probably does not bring the 16 GB cards to 262,144.
- **The RTX 3090's lock at the final head** (`docs/dev/evidence/lc_ladder_rtx-3090_2026-12-12.json`): (262,144, host) at
  the default `qsa.cache_tokens`, its 11.lock against `a748c69c`'s 8.lock at 33,792 at `fb03def4` (3 rounds, medians):
  off decode 0.993 / 0.998 / 0.998 and prefill 0.986 / 0.995 / 1.005 at 1K / 4K / 32K; MTP per pass 0.992 / 0.999 /
  0.989, tokens per pass equal; main expert slots 18,802 against 19,332 (MTP off) and 17,826 against 18,282 (on).
- **The RTX 4090's rung: a knife edge at 196,608** (coordinator, 2026-12-13;
  `docs/dev/evidence/lc_ladder_rtx-4090_2026-12-12.json`): the lock is (131,072, host) with `qsa.cache_tokens` 24,576. A
  1K prefill on this card is bound by copying the experts VRAM does not hold, so its TTFT follows the expert slots the
  context takes, linearly (≈ 1.06 MiB of copies a lost slot; no knee). (196,608, host) at C's floor sits on acceptance
  4's 1K prefill bar: 0.97048 over 6 rounds at `2d73002e` (harness `040ff457`; pass), 0.9667 at `95e28308` (20 MiB of
  slots lost to the warm-up's double count, fixed at `f192ce12`), and **0.96929 over 6 rounds at `fb03def4`** with
  17,536 expert slots against `a748c69c`'s lock's 17,618: after 6 rounds §1 defines no outcome, so the harness
  escalated; ruled a fail (coordinator, 2026-12-13), so the rule's next rung, 131,072 at the highest C passing every
  cell. Its 8.lock at `fb03def4` against `a748c69c`'s 6.lock at 33,792 (3 rounds, medians): off decode 0.990 / 1.001 /
  0.997 and prefill 0.975 / 0.984 / 1.000 at 1K / 4K / 32K; MTP per pass 0.992 / 1.001 / 0.990, tokens per pass equal;
  main expert slots 17,572 against 17,618 (MTP off) and 16,554 against 16,564 (on). Its deep cells were measured at
  `95e28308`, not rerun at `fb03def4`: 122,880 tokens under 131,072, both arms at `qsa.cache_tokens` 24,576, against
  `37b7b481` (median paired ratios): off prefill 0.9996, off decode 0.9983, MTP decode 1.0058. The test RTX 4090 had
  18.94 GiB free at start; other RTX 4090s may have more. A card with less free memory keeps the lock's context (the fit
  clamp prevents a crash) and its short-prompt TTFT can exceed the 3% bar (the follow-up "sizing the context from
  measured memory"); `--max-model-len 196608` or `262144` serves longer contexts as a trade.
- **A cached repository's `main` moved mid-run** (coordinator, 2026-12-13). On 2026-12-12 `unsloth/Qwen4-35B-A3B-GGUF`'s
  `main` moved from `85a51187` to `3260a77d`, whose first shard differs only in `blk.40`, the MTP (nextn) layer; the
  trunk's layers and the second shard are the same bytes. Runs that named the repository, or its latest snapshot, after
  the move loaded the new MTP head; runs that named the `85a51187` files did not. Every lock and every run feeding one
  used `85a51187` (checked per run by the first shard each start loaded, in three audits covering every tune, approval,
  propagation round, L2 and claimed acceptance run on the four cards and the RTX A5000: all on `85a51187`); the locks
  record it (`source.toml`), and `holon serve` now fetches the revision its newest lock recorded, with `main` moved and
  both revisions cached (`fb03def4`, the RTX A5000 on the RTX 3090's lock: the pin line names `85a51187` and the start
  loads its files). RULER's Holon arms (2(a)) ran on the new MTP head: on the RTX A5000 a 131,072-token output digest at
  `fb03def4` is the same with either head (`e0ef03d28be91bf7`; greedy verification keeps the target's tokens, so the
  head changes speed, not output), and on the RTX 5090 at `fb03def4` the 131,072- and 253,952-token digests are
  identical over the device lock, the host placement RULER ran, and either revision's file under the same lock
  (`2800408e817aa44a` / `1a3e0c1c2b8416e9`; `docs/dev/evidence/lc_ruler_digest_rtx-5090_2026-12-13.json`), so the pass
  carries. The placement gate's absolute MTP timings and the RTX 5090's step profile used the new head: they stay as the
  record of the decision, and the figures cited for the shipped locks are the final head's. The 5(b) preview at
  `37b7b481` loaded it too, rerun at the final head. The fit measurements are unaffected (the two revisions' sizes are
  equal).
- **Follow-up: a bare repository id on a card that borrows its lock.** On a card without its own lock (borrowing a
  class's, as the RTX A5000 borrows the RTX 3090's), `holon serve unsloth/Qwen4-35B-A3B-GGUF` logs the revision pin and
  is then refused: "several GGUF files …; name one as <repo>:<TAG>". A bare id maps only to this card's own lock
  (`repo_ref`, release design §14.3, as on `main`); `<repo>:UD-Q4_K_XL` serves. The follow-up names the borrowed lock's
  file in that hint.
- **Follow-up: the host mode's fixed memory in the ledger** (coordinator, 2026-12-13; 6(c)): the host memory a
  `qsa.kv=host` start takes beyond its pools is in no ledger entry (6(c) at 32,768 tokens: ≈ 193 MB on the RTX A5000,
  179 MB of it anonymous, at `max_seqs` 2; ≈ 103 MB of kernel slab and ≈ 26 MB of anonymous memory on the RTX 5090 at
  4); repeat the starts to tell a fixed cost from R's start-to-start spread, then account for what is fixed in the
  ledger and §7, so the prediction holds at small contexts too, without QSA logic in core (panel B): the plugin's own
  fixed host bytes (the anonymous memory) are declared by `std` through the ledger's existing requests, and the kernel
  slab, likely the pinned mappings' own cost, is a platform term per pinned byte if it is confirmed generic.
- **Follow-up: `--max-seqs` above a lock's on the offload locks** (coordinator, 2026-12-13; pre-existing, on `main` too,
  since `167137b4`): a lock pins `recurrent.checkpoints` at its own `max_seqs` + 1 (3 on the RTX 3090's), and the state
  tier requires `max_seqs` + 1 units of each staging pool, so `--max-seqs 4` on such a lock is refused at start on every
  history entry ("state_tier: the payload staging pools are below their demand (max_seqs + 1 = 5 units each): … raise
  recurrent.checkpoints or give the state pools that much more memory"; reproduced on `5816cd45` and `a493d297`, on the
  RTX A5000 and the tiny model). The message names the option but not the value or the flag that caused it; the fix
  stays in `std`, never core rewriting a plugin option (panel B): the tune step stops pinning the derived count (an
  unset `recurrent.checkpoints` already defaults from the served `max_seqs`), or the state tier's refusal names
  `--plugin-options recurrent.checkpoints=N` (N = `max_seqs` + 1). Queued with the lockless defaults work.
- **Follow-up: the test suite's teardown** (2026-12-13, found by the trim; on `main` too): the autouse
  `_free_gpu_memory` fixture runs `gc.collect` after every plugins test that leaves memory reserved (persistent
  allocations keep it above 0, so CPU-only tests pay it too): the common tests' teardowns take ≈ 406 s of `main`'s run
  and 424 s of this branch's (medians of the four timing rounds, `docs/dev/evidence/lc_suite_attrib_2026-12-13.json`), ≈
  29% of `main`'s. Queued by the coordinator as its own change right after this merge; not folded in here, where it
  would change only the branch's arm of the suite-time bar. **Done** (2026-12-14, the root `conftest.py`, tests only:
  core's code and every lock unchanged): the source parse cached on each file's bytes for the session, and what imports
  and collection made frozen out of the collector. The default suite on one RTX A5000, two rounds an arm, serial:
  1,244 / 1,165 s against `main` (`5e75e17c`) 1,749 / 1,466 s and the commit before long context (`a493d297`) 1,582 /
  1,541 s, all passing (the fix's arm ran 9 tests more: they need the git-ignored llama.cpp checkout, which only its
  tree had).
- **Follow-up: the engine's IPC socket path** (pre-existing, on `main` too). A long TMPDIR overruns the Unix socket path
  limit (≈ 107 bytes) at `core/holon/core/ipc.py`: fall back to a short directory or fail with a clear error. Until
  then, a shorter TMPDIR avoids it.
- **Acceptance 7 (core) is met** (`43ec7c62`): the seams of §5 proven on the toy kind (host-placed specs and pools,
  `device_view` and per-token pools in `core/tests/test_seams.py` and `test_payloads.py`, the epoch in
  `test_payloads.py`, shared statics in `test_plugins.py`, the tier's host floor in `test_tiers.py`); the denylist clean
  and the 8 import contracts kept; ABI 1.12, every change additive (`core/abi.txt`); `docs/design.md` §6.1–6.3 updated.
  Core is 5,745 code lines of 6,000: +292 over `main`'s 5,453 (`a493d297`) against +70 predicted. This milestone's seams
  took +123 (+121 before the first-use JIT merge, +2 in the GPU slack fix `f192ce12`), 1.8× the prediction; the fixes
  merged here took the rest: the first-use JIT fix +136 (`6e6f50c4`), the hub revision pins +29 (`a56bbee8`), the
  warm-up fix +4 (`fb03def4`).
- **Acceptance 1(c): pass on sm_86, sm_89 and sm_120 at the final code** (coordinator, 2026-12-13: rerun at the final
  code on sm_89 and sm_120 after panels A and C found those archs measured only before D15): the same selection on a
  clean checkout, an empty Triton cache, one run a card. The RTX 4090 (sm_89;
  `docs/dev/evidence/lc_l0_rtx-4090_2026-12-13.json`) and the RTX 5080 (sm_120, the first free sm_120 card;
  `docs/dev/evidence/lc_l0_rtx-5080_2026-12-13.json`), both at `f4ff8cdb` (the head's code): L0 175 passed, 0 failed, 0
  skipped (`qsa_cache` 9, `qsa_kernels` 24, `state_copy` 24, `state_tier` 1, `attention_kv_quant` 117), and
  `compute-sanitizer` memcheck clean (ERROR SUMMARY 0, `--error-exitcode 99`) over `qsa_cache@1` (9 cases) and
  `qsa_select@1` (13). The RTX A5000 (sm_86; `docs/dev/evidence/lc_l0_rtx-a5000_2026-12-13.json`; `5816cd45`, the same
  kernels): L0 132 passed, 0 failed, 43 skipped (fp8 KV kernels are selected from sm_89 on); memcheck clean over the
  same 9 and 13 cases. History: the first sm_89 and sm_120 runs (`docs/dev/evidence/lc_l0_rtx-4090_2026-12-12.json`,
  `lc_l0_rtx-5080_2026-12-12.json`; 173 passed, memcheck clean over 8 and 12 cases) were at `bedf9553`, the pre-rebase
  twin of `6b6f0611`, before D15's `_step_meta` (`b1b49180`), `228cd95f`, `3b4e4adf`, `d19654aa` and select's warm
  (`35e9a72b`, `95e28308`).
- **Acceptance 2(b): pass** (`docs/dev/evidence/lc_kvlength_rtx-pro-6000_2026-12-12.json`; `a694807e`, on an RTX PRO
  6000 with the RTX 5090's 10.lock): q8_0 KV streamed (`qsa.kv=host`) against bf16 KV resident, 512 positions, k 20: KL
  mean 0.0869 at 64K and 0.0687 at 128K against the bar 0.0992 (from 32K's 0.0661), top-1 93.85% and 93.60% against
  91.63% (32K 92.63%). It carries across `qsa.cache_tokens` and to the final head (the coordinator's condition): a
  131,072-token output with MTP on, every C evicting, has one digest, `e0ef03d28be91bf7`, at the default C, 24,576 and
  the floor (4,104) at `9bdf70a6`, `37b7b481` and `fb03def4`, the same as at `1922d055` and with the moved `main`'s MTP
  head (`docs/dev/evidence/lc_crossc_digest_rtx-a5000_2026-12-13.json`; the RTX A5000, the RTX 3090's 9.lock).
- **Acceptance 2(c), reported** (`docs/dev/evidence/lc_recall_long_rtx-5090_2026-12-12.json`; `a694807e`, the RTX 5090's
  10.lock with `qsa.kv=host` at 262,144, against Strata S-long): the hard set's recall items at 65,536, 131,072 and
  250,000 tokens (4 each): Holon 12 of 12, Strata 12 of 12, none degenerate. It carries to the final head by the digest
  check above and the RTX 5090's RULER digests.
- **Acceptance 5(a)** (coordinator, 2026-12-13: run on every card; the agents milestone's trace, `bench/agent_bench.py`,
  3 ABBA rounds, `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag at `5816cd45` against `a748c69c` serving its own
  lock; decode new / current and the TTFT sum current / new, per phase). **The RTX 5090: pass**
  (`docs/dev/evidence/lc_5a_rtx-5090_2026-12-13.json`; its 12.lock against 9.lock): every phase clears both bars in
  every round; alternate decode 1.017–1.019 and TTFT 1.006–1.012, concurrent 1.014–1.042 and 0.979–1.045, side 1.018 and
  1.008–1.020 (alternate decode 393.6 tok/s against 386.5). **The RTX 3090: pass**
  (`docs/dev/evidence/lc_5a_rtx-3090_2026-12-13.json`; its 11.lock against 8.lock), the median round: alternate decode
  1.0010 and TTFT 0.9955, concurrent 0.9846 and 1.0153, side 1.0025 and 0.9832; concurrent decode is the narrowest
  (0.9862 / 0.9846 / 0.9677, the third round under the bar), the phase where four streams decode at once, with 2.5%
  fewer expert slots in VRAM under the 262,144-token lock. **The RTX 4090: pass**
  (`docs/dev/evidence/lc_5a_rtx-4090_2026-12-13.json`; its 8.lock against 6.lock), the median round: alternate decode
  1.0013 and TTFT 0.9958, concurrent 0.9899 and 0.9590, side 1.0031 and 0.9601; the two TTFT medians clear the bar by ≈
  0.01, with one round under it in each (concurrent 0.931, where `a748c69c`'s arm spreads 64.5–71.2 s against the new
  arm's 68.4–69.3 s; side 0.949, the new arm 4–5% slower in two rounds, ≈ 25–30 ms a short prompt); expert slots −0.06%.
  The margins on the 24 GB cards are thin (coordinator, 2026-12-13: passes under §1's median-round rule, no near-bar
  rule added after the results). **The RTX 5080: pass, the narrowest**
  (`docs/dev/evidence/lc_5a_rtx-5080_2026-12-13.json`; its 12.lock against 8.lock), inconclusive after 3 rounds
  (concurrent TTFT 0.9351), so 3 more, read over 6 by the rule the coordinator fixed before rounds 3–5 (pass if every
  phase's median of 6, the mean of the 3rd and 4th, clears both bars; fail if one phase is under in every round; else
  escalate): alternate decode 0.9941 and TTFT 0.9905, concurrent 0.98245 and 0.95925, side 0.9949 and 0.96865.
  Concurrent decode is under its bar in 3 of 6 rounds (0.9742, 0.9742, 0.9785) and concurrent TTFT in 3 (0.8767, 0.9351,
  0.9341); the new arm's concurrent phase fell in two states (≈ 73.0 s at 145.4 tok/s in three rounds, ≈ 76.8 s at 143.6
  in two, one at 81.85 s; observed, not investigated); side TTFT a steady 3% longer; expert slots 1.6% fewer. Across the
  four cards 5(a) passes; on the RTX 3090, 4090 and 5080 the margins are thin in the concurrent phase, where four
  streams decode at once.
- **Acceptance 6(c): fail at `max_seqs` 2 and 4, as written** (`docs/dev/evidence/lc_6c_rtx-a5000_2026-12-13.json`;
  `5816cd45`, the RTX A5000 with the RTX 3090's 11.lock, `--max-model-len 32768`, one run): the host RAM `qsa.kv=host`
  pins beyond `qsa.kv=device` (`memory.current − active_file − inactive_file`, each start idle after ready) is 0.631 GiB
  against §7's 0.451 GiB (H 32,768 × 14,784 B and the null units): 1.398 of the prediction against the 5% bar. The
  engine's ledger is exact (its host pools differ by the live KV and 47,872 B of tier rounding; the tier's and the
  checkpoints' pools equal); the excess is ≈ 193 MB outside the ledger, 179 MB of it anonymous (the rest slab, shared
  memory and page tables), the size of R's spread across starts; one run, so whether it is a fixed cost of the host mode
  is not measured. The coordinator ruled it recorded, not blocking (2026-12-13): 6(b)'s clamp row lands within 256
  tokens because R absorbs it at start, so it is a gap in §7's prediction, not in budgeting. At `max_seqs` 4
  (`docs/dev/evidence/lc_6c_rtx-5090_2026-12-13.json`; `5816cd45`, the RTX 5090's 12.lock, whose `max_seqs` is 4,
  `--max-model-len 32768`, one run; measured there because a `--max-seqs` override above an offload lock's is refused, a
  follow-up below): 1.935 GiB against §7's 1.805 GiB (H 131,072), 1.072 of the prediction; the ledger again exact
  (47,872 B of tier rounding), the excess ≈ 103 MB of kernel slab and ≈ 26 MB of anonymous memory outside it: on the two
  cards the excess differs in size and kind.
- **Acceptance 1(e) at the final head: pass** (`docs/dev/evidence/lc_plants_cpu_2026-12-13.json`; `5816cd45`, the code
  as `fb03def4` but `judge/`; CPU, the tiny Qwen4): the baseline (1(b), streamed against resident, bitwise through the
  trace) clean, and each of the 13 plants fires and fails the trace: §1's six (`no_mirror`, `mtp_no_mirror`,
  `no_seed_refresh`, `stale_map`, `no_epoch`, `no_materialize_bump`) and seven more (`select_bound_short`; the staged
  DMA's `dma_last_run_kv`, `dma_last_run_raw`, `dma_no_part`, `dma_no_raw_gather`; D15's `qsa_meta_off_by_one`,
  `qsa_dense_rows_skip`).
- **The final head and the suites** (coordinator, 2026-12-13): the final head's code (`25eedc38`, the locks committed on
  it at `0aef8fd9`: acceptance 8's tunes, `docs/dev/evidence/lc_step6_locks_2026-12-13.json`, propagated in the final
  round at `fb03def4`, `docs/dev/evidence/lc_final_fb03_2026-12-13.json` and, for the RTX 5090,
  `lc_prop_rtx-5090_2026-12-13.json`) differs from `fb03def4` only in `judge/holon_judge/planted.py` (and, since
  `f4ff8cdb`, the test-only memcheck helper below): the QSA cache plants patch std's oracle, which the CPU provider
  subclasses, so production code no longer imports the test-only plugins (the import contract `scripts/ci/run_all.sh`
  checks, broken since `ee99f4d4`; the plants fire as before and still fail the trace). The GPU evidence labelled
  `fb03def4` therefore carries. `run_all.sh` is green there. **Acceptance 9's suite-time bar: not met** (coordinator,
  2026-12-13): the default run on the RTX A5000, four ABAB rounds against `main` (`a493d297`), every arm after the
  cool-down (load1 under 2 and no other heavy process, logged), the rule fixed before any run
  (`docs/dev/evidence/lc_suite_timing2_2026-12-13.json`; `f4ff8cdb`): median(B) / median(A) = 1,560.24 / 1,402.07 s =
  **1.1128** against 1.03; per round 1.126 / 1.053 / 1.322 / 1.099 (one common test failed once on `main`'s first arm, a
  0.5 s CPU-task wait timing out; it counts as run). Where the time goes
  (`docs/dev/evidence/lc_suite_attrib_2026-12-13.json`, from the arms' per-test durations, no new runs): the tests both
  trees run, 1,807 ids, took 1,442.7 s against 1,335.3 s (medians per id, 1.080), and the branch's own tests 74.1 s
  against `main`'s removed ones' 9.2 s (+64.9 s, ≈ 4.6% of `main`'s median). Of the common tests' setup and call
  increase (+80.5 s without stalls), 65 s is the MoE engine GPU tests (`test_moe_engine_gpu.py`, `_loan.py`,
  `_promote.py`: 49 ids, nearly each 1–2 s slower); teardown adds 2–27 s a round. The arms' spread (B 1,516–1,742 s
  against A 1,317–1,440 s) is mostly single test calls ≈ 19–35 s slower than the same call elsewhere, in both trees (A 2
  / 2 / 0 / 0, B 1 / 1 / 4 / 0 a round; the branch's third arm +122.7 s), in the MoE engine and ggml MoE tests; without
  them the ratio of medians is 1.125. Hypotheses, not measured: each GPU engine start on the branch runs the first-use
  JIT warm-up (`6e6f50c4`), a fixed cost per engine build; the stalls' cause is not in the logs. Measured after the
  merge (2026-12-14): the warm-up is ≈ 0.15 s a build (4.9 s over 33); the per-build cost is the warm-up's kernel-cache
  marker, whose plan pins every unit's code by parsing each source file (`plans.src_hash`, ≈ 1 s a GPU engine build,
  4.05 s of one loan test's profile and absent on `main`). The suite's fix is the follow-up below. The first timing (four
  rounds, `docs/dev/evidence/lc_suite_timing_2026-12-13.json`, 1.0278) did not stand: its rule was fixed after rounds
  1–2 were seen and only its round 4 ran both arms after the cool-down (panel C's close review; the coordinator,
  2026-12-13). Before the rerun a tests-only trim was ruled; it kept no merge (none of the branch's parametrized tests
  rebuilds an engine or model per case; folding ids into loops was ruled out for hiding later failures) and is the
  Flash-Next memcheck helper's fix (`b424c486`, merged at `f4ff8cdb`): the helper had called `test_index` with one
  argument since `9974ee5c` and failed before any kernel; it now runs the three tables, `qsa_index@2`'s raw table under
  memcheck for the first time (the RTX A5000, ERROR SUMMARY 0). The conftest teardown follow-up below would cut up to ≈
  406 s from `main`'s run.
- **Acceptance 3 at the final head: pass** (`docs/dev/evidence/lc_acc3final_rtx-5090_2026-12-13.json`; `fb03def4`, the RTX
  5090's 12.lock at (262,144, device), 4 sequences, against Strata S-long, ABBA, 3 rounds; 253,952 tokens stands for
  256K). Holon / Strata, round medians at 64K / 128K / 256K: prefill drafting off 1.172 / 1.184 / 1.166, with MTP 1.142
  / 1.149 / 1.132; decode drafting off 1.033 / 1.022 / 1.017, with MTP 1.073 / 1.103 / 1.023; the same session's 32K
  ratios (r32) 1.216 / 1.169 / 1.025 / 0.949, so the MTP decode bar is 0.899 and the others 0.95: every cell passes. The
  host opt-in (`qsa.kv=host`, reported): prefill 1.149 / 1.120 / 1.094 and 1.057 / 1.039 / 1.038, decode 0.997 / 0.988 /
  0.977 and 1.014 / 1.035 / 0.946 (r32 1.203 / 1.158 / 1.002 / 0.914). The device-against-host comparisons this record
  and the README cite come from this set and acceptance 4's final-head rows; the earlier previews above (`1922d055`,
  `135942e7`) stay as records at their own commits.
- **Acceptance 6(b) on the RTX A5000 with the RTX 3090's lock** (`docs/dev/evidence/lc_6b_rtx-a5000_2026-12-13.json`;
  `0aef8fd9`, the code as `fb03def4` but `judge/`; `--max-model-len 262144`, a host-memory limit, no swap; every start
  pinned `85a51187`). The measuring start, under a limit of about 3× its need that the engine reads as its budget
  source: a 0.36 GiB, R 2.47 GiB, build-time pins 31.43 GiB, the tier's payload floor 0.18 GiB, H 262,144. **The clamp
  row passes:** at 42.25 GiB (a + R + 6 GiB + the pins + the floor + 1.81 GiB) H is 131,200 against 131,456 (the band
  14,336), the logged terms give it (budget − pins − R − the floor at 14,784 B, block-floored), R_b − R_a +0.002 GiB,
  dirty and writeback pages 4 KiB and 0 at the budget read, 0 and 0 at the final pin; the tier at its floor; it answers
  a request, swap 0. **48.5 GiB, as run:** the full context, the PLE pinned (it fits beside 31.43 GiB of pins at this
  head), the tier 4.6 GiB, swap 0; the row was restated (§1). **The restated spill row fails on the RTX A5000** (the
  budget at the middle of the window where the PLE would spill and the context stay full, a 36.88 GiB limit; no drafter,
  H clamped, the PLE not on SSD): on a checkpoint on storage the model plugin classifies as network, no PLE spill is
  offered (the model plugin offers it unless the file is on a rotating or network disk; storage it cannot classify is
  offered, and said). The engine refused the lock's start by its own host-budget check, then served through std's
  generic spill without the drafter (0.70 of the experts in RAM, the rest read from the checkpoint; the PLE pinned; no
  tier), H clamped to 186,688, the reply's tokens equal to the other rows', swap 0, no OOM. A first attempt read the
  measuring start's budget from the host's memory rather than the limit (the coordinator's "uncapped" taken as a run
  instruction): its clamp row missed the band (H 177,280); it is recorded as a deviation and was rerun. The engine's R
  differs by source (3.27 GiB read from the host's memory against 2.64 GiB from the limit at this start), so H_pred
  holds only when both starts read the same source. **The spill row passes on an RTX 3090** with its own 11.lock and the
  checkpoint staged on local SSD (`docs/dev/evidence/lc_6b_rtx-3090_2026-12-13.json`; `fb03def4`, the code as `0aef8fd9`
  but `judge/`). Its measuring start, under an ample limit the engine reads as its budget source: a 0.37 GiB, R 2.41
  GiB, build-time pins 31.43 GiB (the PLE 10.73 GiB), the floor 0.18 GiB, H 262,144. The limit, 36.83 GiB, is a + 6 GiB
  + the middle of the window from (the pins − the PLE) + R + the floor + the full context's KV (26.91 GiB) to the pins +
  R + the floor (34.03 GiB, exclusive): 30.467 GiB, the engine's logged budget. The engine refused the lock's start by
  its own host-budget check, naming the PLE, and rolled back to the PLE spill with the drafter (`rows.place` ple:ssd;
  std's `moe.ram=fit` holding every expert in RAM; MTP speculation on; no state tier): H 262,144, not clamped, the
  logged terms giving it (budget 30.47 GiB; 9.74 GiB left after 20.70 GiB of pins and the spill's 0.03 GiB of I/O pools;
  less R 3.04 GiB, 6.70 GiB against the full context's 3.61), the reply's tokens equal to the measuring start's and the
  RTX A5000's, peak 31.22 GiB, swap 0, no OOM. One clause of §1's row is not met (a deviation): it predicted the tier at
  max(its floor, 3.4–4.4 GiB − R) beside 36.6 GiB of pins; the spill entry the engine rolls back to has no state tier,
  and its pins are 20.70 GiB.
