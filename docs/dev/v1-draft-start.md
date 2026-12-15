# v1 — Drafts and starts: the upstream MTP head, a draft vocabulary, serving without a current lock, faster first starts

Status: **design rev 0** (2026-12-15), before the challenge panel (A correctness against the code, B architecture and
generality, C numerics, performance and testability; §10). §1–§9 are the design and its predictions, fixed before any
bar is measured; §10 the review log; §11 the record. Spike records are local until a section cites them, then go to
`docs/dev/evidence/` under the names used here.

**Scope.** Bundle A of the plan to beat the leading consumer-GPU engine (Strata, the yardstick) with Holon's own
methods. A spike round (§2) kept four ideas and killed two; this milestone takes the ones that share one propagation
round, because every source change below outdates every committed lock and re-pinning costs a GPU round on four cards:

- **K1**: relock Qwen4-35B-A3B on upstream's newer revision, whose MTP head drafts better (no source change).
- **K3**: the MTP drafter's head over a token subset the tune builds from the target's own emissions, recorded in the
  lock (drafter and tools only). The confidence cut is dropped (D4).
- **K5**: `holon serve` serves sensibly without a current lock: a lock pinning other code is served unverified, a
  model larger than VRAM with no lock offloads its experts, and an out-of-memory at load reaches the memory spill.
- **Three queued fixes**: the IPC socket path under a long `TMPDIR`; `--max-seqs` above an offload lock's own value;
  parallel kernel compiles at a first start.
- **Long context on the 16 and 24 GB cards now**, as a measured opt-in: `--max-model-len 262144` on the RTX 4090 and
  5080, its cost stated in the README (measured, not gated; no source change).

Out of scope (bundle B, the next milestone): QSA's tables inside the expert arena (K2), the 4090's 1K bimodality, the
streamed path's 1.5–1.8% prefill cost at 4K/32K (a known term). Killed: K4 (quantize once at the norm), K7 (locks
pinned to executed code), with their records in §2.

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

"The new lock" is a card's Qwen4 lock this milestone writes on build `Qwen4-35B-A3B-UD-Q4_K_XL@b0d5080f9d920c25`
(revision `3260a77d`); "today's lock" is the card's newest lock on `@1de1def5050b865f` at `main` 4459d329 (RTX 3090
`11.lock`, 4090 `8.lock`, 5080 `12.lock`, 5090 `12.lock`). Statistics follow D11 of `v1-qwen4-35b.md` §8 as the
long-context record ran them: `bench/offload_ctx.py`, ABBA rounds in one session, clocks screened, `--corpus qwen4`
natural text, a round's value the median over its spans, the verdict on the median of 3 rounds (a median within 0.003
of a bar runs 6, read as the long-context milestone did). Each arm runs as served from its lock (`--auto`).

| # | Bar | Predicted |
|---|---|---|
| 1 | **K1, MTP decode:** the new lock against today's lock, decode tok/s with drafting as each lock ships it, ≥ 1.03 at 1K, 4K and 32K on all four cards | pass: +5–15% (spike, fixed k: RTX 5090 +5.6–17.6% tokens a pass, RTX 5080 +4.8–15.6%, ms a pass ±0.5%; k = 3 on the new head wins on both) |
| 2 | **K1, the trunk unchanged:** the new lock's L2 (reference form, today's `[judged]` recordings and budgets) bit-equal to today's lock's L2 at an otherwise identical plan (first tuned with today's engine table and pins, before the tune's own choices) | pass, bit-equal. **Any difference stops the round and goes to the coordinator.** Greedy output digests on long prompts carry across as the long-context record's did |
| 3 | **K1, the MTP-dependent claims re-measured on the new head:** acceptance 3's MTP decode row (RTX 5090 against Strata S-long, 64K/128K/256K, the bar min(0.95, r32 − 0.05)), acceptance 4's MTP per-pass and MTP prefill cells (new lock against today's 33,792 lock, as there), and 5(a) on the RTX 5090 | pass where they passed (the head changes speed, not outputs) |
| 4 | **K3, per pass:** on a card whose tune adopts the subset, ms per pass at 32K ≥ 4.8% below the same lock with the full head (the spike's projection on the RTX 5090; other cards' projections from their own profile, fixed at step 0 before the A/B) | 4.5–5.5% on the RTX 5090 (0.29 ms of 6.02; the argmax over fewer logits adds a little); a near miss is escalated, not rerun until it passes |
| 5 | **K3, acceptance:** tokens per pass with the subset ≥ 0.99 × the full head's at 1K, 4K, 32K, every adopting card | pass: ≥ 0.995 (a subset of every token the target emitted on ≈ 1M tokens; Strata's own subset costs it 1.7% at 32K with a set built otherwise) |
| 6 | **K3, exact:** CPU — the tiny model's output with a subset equals plain greedy, every draft is in the subset, an identity subset is bitwise the no-subset run (drafts, acceptance counts, snapshot trace); GPU — the N-row head's logits equal the full head's at the subset's rows, bitwise | pass |
| 7 | **K5, lockless:** `holon serve <Qwen4-35B-A3B UD-Q4_K_XL>` with no lock (`--no-lock`, and a plans tree without the model) on a 24 GB card (RTX A5000) with no flag starts, serves a chat request, logs why it offloads, and runs no failed full load first | pass: offload chosen up front (D6), context clamped to what fits (spike: 32,768), ≈ 2.6 min cold start |
| 8 | **K5, stale lock:** a lock whose units are all installed but pin other code is served unverified (start log names the units), its engine settings this core lacks dropped with a line; a lock pinning a unit not installed is not served | pass (CPU tests; one A5000 start on a deliberately stale Qwen4 lock) |
| 9 | **K5, OOM at load:** a CUDA out-of-memory during a start is kind "memory": no retries of the same entry, the supervisor's memory-only spill entry is tried next | pass (CPU test with a toy plugin raising `torch.OutOfMemoryError`; the A5000 start of a lock whose resident experts cannot fit) |
| 10 | **Start time:** on the RTX 5090, a first start of its new lock from an empty Triton cache, the model files already in the page cache (pre-read and recorded), ≤ 150 s to ready. Reported, not gated: the same start with a cold page cache; a warm start | 125–150 s with P0 (D9); P1 only if P0 misses (then 90–135 s) |
| 11 | **Fixes:** `holon serve` with a `TMPDIR` of 100+ bytes starts and serves; `--max-seqs 4` on the RTX 3090's new lock (its own 2) starts and serves | pass |
| 12 | **Opt-in long context (reported, not gated):** on the RTX 4090 and 5080, `--max-model-len 262144` against the new lock as served: prefill and decode at 1K, 4K, 32K (off and MTP), and one 253,952-token request served; or that 262,144 does not start on the card | near the long-context ladder's numbers (RTX 5080 at 262,144: off 1K prefill ≈ 0.958, MTP per pass 1K ≈ 0.977; RTX 4090 measured only to 196,608, 1K prefill 0.969 there, so ≈ 0.95 predicted at 262,144); both start |
| 13 | **Generality and size:** core gains only general mechanisms (no model, format or feature named; `check_core_denylist`), each proven on a toy plugin; core ends ≤ 5,940 lines (≥ 60 under the cap for bundle B); ABI changes additive (minor step to 1.13); `run_all.sh`, `check_locks.py --release` green; the default suite's time not above `main`'s by more than 3% (`docs/dev/release.md` §22's rule, four ABAB rounds after a cool-down) | pass; core +40–95 nominal, ≈ +80–190 at the last milestone's 2× (§7) — the 2× case breaks the margin only if P1 and K5 both run large |

Owner-held bars: none changed here. Bar 10's restatement (page cache pre-read) and bar 3's re-measurement were set by
the coordinator on 2026-12-15 before any measurement.

## 2. What the spikes found (cited, local records `local/evidence/edge_*.json`)

- **K1** (RTX 5090 and 5080, forced-lock A/B, today's lock for both arms, OLD = shard 1 of `85a51187`, NEW = of
  `3260a77d`, `std.spec.fixed_k`, MTP drafter only, 3 ABBA rounds): tokens a pass +7.0% (k = 2) and +11.6% (k = 3) on
  the RTX 5090, +4.8–7.9% and +12.8–15.6% on the RTX 5080; ms a pass and prefill within ±0.5%; greedy outputs equal in
  every cell. At k = 3 on the RTX 5080, 32K decode 192 → 222 tok/s.
- **K3** (RTX 5090, 32K shared prefix, today's 12.lock as shipped): a pass 6.016 ms against a plain step of 3.788;
  the draft head's lm_head over all 248,320 tokens is 0.508 ms of it (2 sub-steps, Q6_K GEMV), the draft trunk 0.247,
  glue 0.138. Strata as shipped 4.976 ms a pass (1.851 tokens), with its full head 5.226 (1.883), with `--spec-min-p
  0` 5.586 (2.226) and 402.3 tok/s against 366.4 as shipped: its confidence cut costs it 9% per token at 32K. Holon
  343.95 tok/s. Projected: the subset (106,299 tokens) saves 0.291 ms = 4.8% a pass.
- **K5** (RTX A5000): `--no-lock` with no flag fails four full loads (CUDA OOM at 10.73 GiB, kind "error", retried)
  and exits; with `--plugin-options moe.store=std.moe.offload@1` alone it serves (context clamped to 32,768, ≈ 2.6
  min cold). A sketched core patch serving outdated locks unverified passes 65 tests (2 fail on `main` by design).
- **K2** (kept for bundle B): at 33,792 tokens the host-KV lock's 1K prefill is 1.054 of the device lock's on the RTX
  4090 (more expert slots); slot-equalized 0.935 median / 0.961 pooled (bimodal spans), RTX 5080 1.004; 4K/32K prefill
  1.5–1.8% slower under host KV on both cards.
- **K4 killed:** the norm-produced quantizes are 111 of 241 a decode step (164.6 µs); ideal ceiling 1.90% of decode,
  a fused kernel 0.73–1.01%; the one-layer patch measured −0.36% (noise), bit-identical.
- **K7 killed:** over the last five propagation rounds a coverage-pinned scheme saves 31 of 138 whole-lock re-pins
  (22.5%, all from one round that changed only `cli.py`), 11.7% of unit pins once GPU paths are counted.

## 3. Prior art

Strata (studied, not copied; `local/refs/Strata` at `209be8e61`): the draft vocabulary (`draft_vocab.bin`, a gathered
copy of the output rows, `engine/src/core/mtp.cpp` ~775–983, `STRATA_MTP_FULL_HEAD=1` its diagnostic off switch) and
the min-p cut (`engine/src/kernels/cuda/sampler.cu` ~942–980). Holon's subset differs in where it comes from (the
tune counts the target's own greedy emissions on Holon's corpus, per model, pinned by digest in the lock) and in what
it guarantees (lossless: outside tokens are never drafted, never emitted otherwise). Holon does not take the cut (D4).

## 4. Decisions

**D1 — K1 is a new build, tuned fresh.** A new shard 1 is a new model id: the build hashes the shards' digests
(`std/holon_std/weights/gguf/source.py:110-116,151-153`), so `3260a77d` is `@b0d5080f9d920c25`, a new lock history
per card (`plans/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL@b0d5080f9d920c25/`). Each card runs `holon_tools
tune <shard 1> --new-model` online (so `source.toml` records the revision) with the judge references as they are
(`[judged]` names recordings by their own digests; L2 scores the target's prompt logprobs, which blk.40 does not touch).
To make bar 2's comparison exact, the first tune on each card passes today's lock's engine table and kernel pins as
flags; a tools-only `--from <lock>` (≈ 10 lines in `tools/holon_tools/__main__.py`'s `_start`) carries them, so the
comparison does not depend on hand-copied flags. Then the tune's own choices (k per card, D3's subset) follow as the
approved lock. The placement profile applies unchanged (matched by name and size, both shards 24,719,106,144 B); it is
not re-shipped (that would move `std.tiered`).

**D2 — Superseded builds are marked in the lock tooling (zero core lines).** `holon_tools tune --new-model
--supersedes <old model id>` writes `superseded_by = "<new model id>"` into the old build's `source.toml` (written by
the tools, never by hand). `scripts/ci/check_locks.py --release` skips a history whose `superseded_by` names a build
that exists and whose newest lock per class is current; it fails if the successor is missing or outdated. The old
histories stay (not deleted, not propagated). `holon serve unsloth/Qwen4-35B-A3B-GGUF` pins the newest revision a lock
records (`cli.py:323-350`: the later date wins) and so the new build; a user pinning `@85a51187` is served its old lock
unverified (D5) — the README says so.

**D3 — The draft vocabulary (K3) lives in the drafter and the tools.** In `drafters.mtp` (`plugins/holon_plugins/
drafters/mtp/plugin.py:63,125-133`), an option `mtp.vocab = "<sha16>"` names a shipped file `drafters/mtp/vocab/<sha16>.json`
(a bitmap over the vocabulary, base64; the counted prompts' digest, token count and held-out coverage). At build the
drafter gathers the target head's rows for those ids — the weight map's literal rule for `lm_head.weight` through
`target.spec.weights` and `target.tensors()` (public API), every part whose first dimension is V, one-element parts
kept, a tied head refused — into a `std.ops.lm_head@1` of N rows built under `meta` and adopted (`std/holon_std/ops/
units.py:325-343`; the same float32 logits as the full head, the same `qlinear@2` GEMV), and an int64 `ids` static
buffer sorted ascending. The draft argmax (`kernel.py:218-268`) maps `ids[best]` (first maximum within the subset = the
full head's tie-break restricted to it). Unset: the full head, as today and for every model without a tune; a digest
with no file, another V or out-of-range ids: a build error naming how to make it. The digest is in the plan's options
and the file in the drafter's `src`, so a lock pins it twice. No std, kernel or core change.
`holon_tools draft-vocab <model> [--ship]` counts the target's greedy emissions (speculation may stay on: same output
law) over `judge/prompts/v1-qwen3_5.jsonl`, `v1-long.jsonl` and the D11 natural-text corpus to ≥ 1M emitted tokens,
takes every token emitted at least once (a row costs ≈ 2 ns a pass; a token of emission frequency f costs ≈ f / 2.4
of tokens if left out, so every observed token pays), and reports held-out coverage (a 0.2 split of prompts) and the
Good–Turing missing mass. One file serves both revisions (identical trunks). `tune --draft-vocab <sha16>` A/Bs MTP
decode per card with and without and adopts the subset above the bar 4 gain; the RTX 5080 may decline (≈ 0.18 GB of
gathered rows at a Strata-sized set costs ≈ 0.8 points of expert hit rate there, roughly its saving).

**D4 — No confidence cut.** With verify graphs captured per width (`engine.py:399-404`) and the verifier masking rows
past `n_draft` (`std/holon_std/spec/greedy/verifier.py:125-126`), a device-side cut can only mask drafts: the pass
costs the same and accepted tokens are lost. Skipping a sub-step's compute inside a graph needs conditional graph nodes
(none in torch 2.11's eager capture; a core platform change) or early-exit flags in ≈ 20 kernels of 6 providers.
Even a real skip pays only if drafts below the threshold are accepted < ≈ 12% of the time; Strata's own cut costs it
9% a token at 32K and the new head makes low-confidence drafts right more often. The coordinator's condition (a
per-token gain on two cards at the tune) cannot be met by a masked cut, so it is dropped and recorded; Holon's lever
for the draft length stays k per card in the lock (L8).

**D5 — A lock pinning other code is served unverified (K5 a; core).** `plans.nearest_class` ranks a lock pinning the
installed code first, then one pinning other code, which is returned unverified even on its own class; a lock pinning
a unit that is not installed is skipped. `plans.lock_overrides` drops engine settings `EngineConfig` no longer has;
`cli.find_lock` logs the units that differ and the settings dropped; `holon models` shows the row as unverified.
Everything else is the borrowed path's (`serve_history`, spill entries, kernel pins as preferences, rollback to
defaults on a refused start). Hazards and their handling: a removed or renamed plugin option is warned about by
`checked_options` and ignored (a renamed meaning is lost: unverified, as for a borrowed lock); a value outside an
option's choices is dropped by `checked_options`; an option a plugin now rejects fails that start and the supervisor
rolls back; a slot naming a removed plugin is kind "plugin" and rolls back; budgets sized for old code that no longer
fit fail for memory and reach the spill (D7). design §4.4 changes from "an outdated lock is treated as missing" to
"served unverified".

**D6 — No lock, a model larger than VRAM: the model plugin offloads (K5 b; core asks, the model answers).** Today
`holon serve` already drops the defaults entry for a lock whose checkpoint exceeds VRAM (`cli.py` `keep`). With no
lock and the checkpoint's bytes above the card's VRAM, the core asks the model plugin's `Spills.spill` with the
defaults' options and an empty `card` (ABI 1.13 states this second case; no new method), and serves the defaults with
its options instead of the defaults alone — the first entry, not a memory-only one, so no failed full load precedes
it. The MoE model plugins (`qwen4_exp`, `qwen3_5`, `qwen3_moe`, `glm5_next`) answer it with `moe.store =
std.moe.offload@1` when no `moe.store` is set (one shared helper in `plugins/holon_plugins/host.py`, which shapes no
output: offload is byte-identical); a dense model answers nothing and serves as today. The host RAM side is std.moe's
existing spill (`moe.ram=fit`), tried after a memory failure. `max_seqs` and the context already step down to what
fits (`clamp_context`, `SERVE_MAX_SEQS`).

**D7 — An out-of-memory is kind "memory" (K5 c; core).** `torch.OutOfMemoryError` (the top-level alias: no
`torch.cuda` in `ipc.py`) joins `ipc.FAILED_KINDS` as "memory", so a start failing for VRAM is not retried four
times and the supervisor's memory-only entries (the spill, then without the drafter) are tried next.

**D8 — The two fixes.** (a) IPC (`core/holon/core/ipc.py:83-86`): when `<mkdtemp>/requests` exceeds the Unix socket
limit (107 bytes), the directory is removed and made under `/tmp` instead (`mkdtemp`, mode 0700, cleaned by `stop()`
as now); `Client(...)` is constructed inside `EngineProcess.start`'s `try`, so a failure cleans up. Abstract sockets
are rejected (no file permissions). (b) `--max-seqs` (`std/holon_std/state/recurrent/kind.py:89-93`): with a state
tier bound and the prefix cache on, the kind asks at least `max_seqs + 1` checkpoint units, required (the tier's
floor, `state_tier/tier.py:186-210`), and logs when it raises a pinned count; an explicit 0 stays and the tier refuses
it as now. The pinned count then no longer refuses a higher `--max-seqs`; the new Qwen4 locks may leave it unset.

**D9 — Parallel start compiles, plugins first (P0).** Step 0 instruments one RTX 5090 empty-cache start (model files
pre-read) with Triton's post-compile hook, per kernel and variant, to fix the split before building. P0, plugins only:
(i) `qsa_triton`'s select warm (`kernel.py:594-615`, 8 `_topk` + 5 `_score` variants) through Triton's launch-free
`warmup` in a thread pool (device set per thread, the device caches touched serially first, Triton's atomic cache
writes); (ii) `_score`'s 4-query float32 variant (≈ 62 s alone: `_relu_dots4` fully unrolls 16 chunks × 4 queries × 4
heads, `kernel.py:92-136,219-228`) with its chunk loops as runtime loops (`tl.range`), keeping the per-(query, block)
summation order: L0 bit-equal before and after, D8's 256K `_score` time not slower; (iii) `hc_triton`'s `_mix_rows`
variants (t = 2..16, ≈ 85 of 139 s on the RTX 3090's lock, `v1-first-use-jit.md:155-158`) enumerated and warmed the same
way. P1 (an additive warm-up hook: plugins return compile thunks, core runs them in a pool, naming no compiler; ≈
15–20 core lines) only if P0 misses bar 10. P2 (recorded specializations replayed) is out of scope.

**D10 — The opt-in long context on 16–24 GB cards is a measured statement, not a lock.** Bar 12's numbers go in the
README under "long context on 16–24 GB cards: one flag, at this cost" — the flag, the cost at 1K/4K/32K, and that one
262K conversation is served. No source change, no extra lock.

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Outdated lock served unverified | `plans.nearest_class`, `plans.lock_overrides`, `cli.find_lock`, `cli.models_table` | none (behaviour; design §4.4 text) | `core/tests/test_plans.py`, `tools/tests/test_locks.py` (the spike's two tests) |
| Spills asked with no lock | `cli.fit_lock` / `serve` | 1.13 minor: `Spills.spill`'s docstring names the lockless case | toy model plugin answering it in `core/tests` |
| OOM kind | `ipc.FAILED_KINDS` | none | toy plugin raising `torch.OutOfMemoryError` at build |
| IPC path | `ipc.Endpoints.local`, `EngineProcess.start` | none | `plugins/tests/test_ipc.py` extended (long `TMPDIR`) |
| P1 compile thunks (conditional) | executor warm-up | 1.13 minor | toy kernel plugin |

## 6. Numerics, judge and predictions

- K1: the trunk's bits are unchanged, so L2 is bit-equal at an identical plan (bar 2); the snapshot trace moves (the
  acceptance pattern changes the step schedule), which a first lock records anyway. Greedy verification keeps the
  target's tokens: on the GPU, outputs agree with today's lock up to the rounding of a position computed in another
  pass or column (the same class of difference as mtp against hybrid, `m04-spec.md:34-39`), which bar 3's digests and
  L2 bound.
- K3: exact in law (every emitted token is the sampler's at its column; a draft only sets `n_accept`,
  `greedy/verifier.py:118-127`); the subset's logits equal the full head's at its rows (same GEMV, row-independent:
  checked bitwise on the GPU, bar 6). Turning it on moves the trace: an approval with L2 in reference form.
- K5, the fixes and P0 change no outputs: every other lock is predicted to advance on an identical trace with no human
  (`propagate`'s "advance"); `_score`'s loop change is bit-equal by L0 before it lands.
- The round: 27 histories advance (every model's, all four classes), the four `@1de1def5` Qwen4 histories are
  superseded (D2), and four new Qwen4 histories are tuned (L2 + approval). Prediction: 27 advance unattended.

## 7. Core lines

Today 5,745 of 6,000. Nominal: D5 10–20, D6 10–25, D7 1–3, D8 (a) 4–6, P1 0 (15–20 if taken): 25–54 without P1,
40–74 with it (the research's 40–95 counted wider ranges). The last milestone ran 1.8× its seam estimate (4.2× all
told); at 2×, 50–148. The end state must leave ≥ 60 lines (≤ 5,940): met unless P1 and D5/D6 all run at the top of
2×; if the count passes 5,900 at any step, the lead escalates before adding P1.

## 8. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | One RTX 5090 empty-cache start instrumented (D9); the subset per-pass projections for the RTX 3090, 4090, 5080 from one profile each (bar 4's per-card numbers, written here before any A/B) | evidence; §1 bar 4 filled | 1 |
| 1 | Core: D5, D6 (+ the model plugins' answer), D7, D8 (a); toy proofs; ABI 1.13; design §4.4 | bars 7–9, 11 (CPU and A5000), 13 (core) | 1.5 |
| 2 | std D8 (b); drafter D3 and `draft-vocab` / `tune --draft-vocab`; D1's `--from`, D2's `--supersedes` and `check_locks` | bars 5–6 on CPU, 11 | 2 |
| 3 | D9 P0; L0 on sm_86/89/120 for `qsa_triton` and `hc_triton`; bar 10 on the RTX 5090 (P1 only if missed) | bar 10 | 1.5 |
| 4 | The vocabulary file (≈ 1M tokens, one card); the panel's code review | coverage record | 1 |
| 5 | Propagation round at the final head: 27 histories; the four new Qwen4 tunes (`--from`, then the tune's choices, `--approve`) | bar 2 (stop on any difference), `check_locks --release` | 2 |
| 6 | Acceptance: bars 1, 3, 4, 5, 12 on the four cards; suite time; README | the speed table | 3 |

## 9. Risks and deferred items

- **R1 — bar 2 fails** (L2 not bit-equal): more than blk.40 changed or the plan differs; the round stops (coordinator).
- **R2 — K1 on the 24 GB cards:** the spike ran on the RTX 5090 and 5080 only; the 3090 and 4090 are predicted alike.
- **R3 — K3 on the RTX 5080:** memory against speed; the tune decides and may decline (a recorded outcome, not a fail).
- **R4 — the vocabulary's coverage:** a token never seen in ≈ 1M emissions is never drafted; held-out coverage and
  the missing mass are recorded, and bar 5 bounds the cost.
- **R5 — stale locks after this milestone:** between propagations every dev commit makes locks stale and they now
  serve unverified rather than on defaults; development tests that assumed defaults move to a not-installed unit.
- **R6 — start time** rests on the page cache protocol and P0's coverage; the cold page cache (≈ 100+ s of reads on
  network storage) is reported, not gated.
- **Deferred:** K2 and the 4090 bimodality (bundle B); an index-gather GEMV for the subset (only if the 5080 needs it);
  a re-quantized smaller subset head; P2.

## 10. Review log

(empty: rev 0)

## 11. Record

(empty)
