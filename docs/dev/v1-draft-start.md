# v1 — Drafts and starts: the upstream MTP head, a draft vocabulary, serving without a current lock, faster first starts

Status: **design rev 4, clean** (2026-12-15), after the challenge panel's fifth round (A correctness against the code, B
architecture and generality, C numerics, performance and testability; §10). §1–§9 are the design and its
predictions, fixed before any bar is measured; §10 the review log; §11 the record. Step 0's numbers are in
§2, bar 4's projection and bar 10's prediction (2026-12-15). Spike records are local until a
section cites them, then go to `docs/dev/evidence/` under the names used here.

**Scope.** Bundle A of the plan to beat the leading consumer-GPU engine (Strata, the yardstick) with Holon's own
methods. A spike round (§2) kept four ideas and killed two; this milestone takes the ones that share one propagation
round, because every source change below outdates every committed lock and re-pinning costs a GPU round on four cards:

- **K1**: relock Qwen4-35B-A3B on upstream's newer revision, whose MTP head drafts better (no source change).
- **K3**: the MTP drafter's head over a token subset the tools build from the target's own emissions, recorded in
  the lock (drafter and tools only). The confidence cut is dropped (D4, an approved deviation).
- **K5**: `holon serve` serves sensibly without a current lock: a lock pinning other code is served unverified, a
  model larger than VRAM with no lock offloads its experts (hub ids included), and an out-of-memory at load reaches
  the memory spill.
- **Three queued fixes**: the IPC socket path under a long `TMPDIR`; `--max-seqs` above an offload lock's own value;
  parallel kernel compiles at a first start. With the last, a fourth (coordinator, 2026-12-15): no kernel module loads
  in a request after a cached start (D9 (iv)).
- **Long context on the 16 and 24 GB cards now**, as a measured opt-in: `--max-model-len 262144` on the RTX 4090 and
  5080, its cost stated in the README (measured, not gated; no source change).

Out of scope (bundle B, the next milestone): QSA's tables inside the expert arena (K2), with the RTX 4090's 1K
bimodality and the streamed path's 1.5–1.8% prefill cost at 4K/32K as recorded terms. Killed: K4 (quantize once at the
norm), K7 (locks pinned to executed code), with their records in §2.

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

"The new lock" is a card's newest Qwen4 lock this milestone writes on build `Qwen4-35B-A3B-UD-Q4_K_XL@b0d5080f9d920c25`
(revision `3260a77d`); "today's lock" is the card's newest lock on `@1de1def5050b865f` at `main` 4459d329 (RTX 3090
`11.lock`, 4090 `8.lock`, 5080 `12.lock`, 5090 `12.lock`). Each arm runs as served from its lock (`--auto`), in its own
frozen worktree, importing its own tree.

**Statistics (fixed now).** `bench/offload_ctx.py`, ABBA rounds in one session, clocks screened before and after,
`--corpus qwen4` natural text, a round's value the median over its spans, the verdict on the median of 3 rounds; a
median within 0.003 of a bar runs 3 more rounds and the median of 6 decides; within 0.003 after 6 is escalated, not
rerun. D11's "worst round ≥ bar − 0.02" pass rule does not apply. Tokens per pass, which is deterministic per span, is
read as the paired ratio pooled over ≥ 8 spans.

| # | Bar | Predicted |
|---|---|---|
| 1 | **MTP decode, the new lock against today's**, drafting as each lock ships it (the new lock's k and subset included; the attribution rows of bar 1b split it), decode tok/s ≥ 1.03 at 1K, 4K and 32K on all four cards | pass at 32K everywhere; narrow at 1K and 4K on the 16 and 24 GB cards. Per card from the spike: RTX 5080 at k = 2 +4.0 / +3.9 / +8.2%; RTX 5090 as shipped (hybrid, `cost_k`, ≈ 2 drafts a pass) ≈ +5–11% from its tokens-per-pass gain, plus the subset's ≈ 4% where adopted; RTX 3090/4090 not spiked, predicted as the RTX 5080 |
| 1b | **Attribution (reported):** at the new lock's config, the old against the new shard 1 (K1 alone) and the subset on against off (K3 alone), decode at 1K/4K/32K | K1 alone as the spike; K3 alone per bar 4 |
| 2 | **K1, the trunk unchanged:** the new build's first lock is written by `propagate --new-model --from <today's lock>` (D1: today's engine table and pins, no re-bench); its `[engine]` and `[sites]` equal today's lock's (model id aside), checked before L2 is read; then both builds are scored at the final head with that one config by `propagate --from <today's lock> --score-only <dir>` (D1: writes no lock), and the two saved candidate recordings compared bitwise | pass, bit-equal. **Any difference stops the round and goes to the coordinator** (attribution: the old build at the final head on one card). Greedy MTP digests on long prompts may differ by rounding (the `m04-spec.md` class) when L2 is bit-equal |
| 3a | **The MTP-dependent claims re-measured on the new head, decode:** acceptance 3's MTP decode row (RTX 5090 against Strata S-long, 64K/128K/256K, bar min(0.95, r32 − 0.05)); acceptance 4's per-pass cell replaced by MTP decode tok/s ≥ 0.98 of today's lock in each cell (a no-regression floor, separate from bar 1's ≥ 1.03 gain; a k change moves ms a pass by construction); 5(a) on the RTX 5090 | pass (bar 1 predicts gains) |
| 3b | **Prefill:** acceptance 4's MTP prefill cells against the card's 33,792 lock (`a748c69c`'s) ≥ 0.97, as before | pass, except where the card's arena shrinks: on the RTX 4090 the 1K prefill cell sat at 0.975 and 0.17 GiB of hold costs it ≈ 3% (K2 spike), so D3 adopts a subset or k = 3 only where the candidate itself passes bar 3b's prefill cells (measured as served, before adopting) |
| 4 | **K3, the subset's saving per draft, on the RTX 5090** (resident: no expert slots move, so the saving is the GEMV's alone): on the named plan (acceptance 3's 32K shared-prefix plan at the lock's context), fixed k at the lock's k, the subset against the full head at one config: (Δms a pass) ÷ (drafts offered a pass, equal in both arms by construction) ≥ 0.8 × (the full head's lm_head ms a sub-step, from step 0's profile) × (1 − N/V). **The RTX 5090 must adopt the subset (D3's rule), or K3 fails.** Reported on every other adopting card, net of its arena | pass: the lm_head GEMV scales with its rows (the projection 0.254 ms a sub-step × (1 − N/V)): **N = 85,457** (step 4c's file `62dfc2f64e37f005`, written before the tunes' A/Bs; §11), so 0.167 ms a draft against the bar's 0.133 (a Strata-sized N of 106,299 gave 0.145 against 0.116). Elsewhere (step 0's sub-step times, gross of the arena, at the shipped lock's k = 2): RTX 4090 0.506 ms a sub-step, so 0.332 ms a draft, ≈ 6.7% of its 32K pass; RTX 5080 0.464, 0.304, ≈ 6.1%; the subset head adds ≈ 62 MB (34.4% of the full head's 179 MB) to their arenas; RTX 3090 at the tune |
| 5 | **K3, acceptance out of sample**, on every adopting card at its adopted cutoff: tokens per pass with the subset ≥ 0.99 × the full head's, paired over ≥ 8 spans, on (a) D11 natural-text spans excluded from the count, (b) a held-out domain (code: the hard set's coding items and a code corpus span), (c) on the RTX 5090, a copy-heavy cell (`bench/edit_trace.py`'s edit trace, where the hybrid's lookup drafts) — outputs equal per span | (a) ≥ 0.995; (b) ≥ 0.99, the margin least certain (Strata's subset costs it 1.7% at 32K); (c) ≥ 0.99 unless edits begin with tokens outside the set (then D3's hybrid note applies) |
| 6 | **K3, exact:** CPU — drafter level, each draft equals `ids[argmax(full_logits[:, ids])]` with a subset that excludes the full argmax on some rows (asserted > 0), on the tiny Qwen4 GGUF with its `output.weight` written as Q8_0 (the fixture's tensors are f32 today; the vendored gguf-py quantizes Q8_0, and the gather is type-generic), the bigram rows kept so drafts are accepted; the engine's output equals plain greedy; an identity subset is bitwise the no-subset run (drafts, acceptance counts, snapshot trace). GPU — through `select_kernel` at real shapes (K 2,048, V 248,320, N ≈ 1e5, rows 1..max_seqs), the N-row head's logits equal the full head's at the subset's rows bitwise and the same implementation serves N and V | pass |
| 7 | **K5, lockless:** Qwen4-35B-A3B UD-Q4_K_XL with no lock on a 24 GB card (RTX A5000), no flag, **both** as `holon serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` with a plans tree without the model and as a local path: it fetches (hub id), starts with no failed full load first, logs why it offloads, serves a chat request. (b) The local path under a host-memory limit below the expert bytes: the budget is read from the limit, the answer's entry is refused at start with kind "memory" (expected: the host budget refuses its pins), and the memory-only spill entry (`moe.ram=fit`) serves; an OOM kill fails 7(b). (c) A toy dense hub model larger than VRAM is refused right after resolution with today's message (CPU test). Reported: its 1K decode against the RTX 3090's lock on the same card | pass; context clamped to what fits (spike: 32,768), ≈ 2.6 min cold |
| 8 | **K5, stale lock:** a lock whose units are all installed but pin other code is served unverified (the log names the units), its engine settings this core lacks dropped with a line, a failed start of it rolled back after one try; a lock pinning a unit not installed is not served; a lock of a model larger than VRAM (stale or current) keeps the lockless answer as its fallback, which serves when the lock's entry fails with "error" or "plugin" | pass (CPU tests; one A5000 start on a deliberately stale Qwen4 lock whose option value is inside its choices but refused at build: one load, then the fallback) |
| 9 | **K5, OOM at load:** a `torch.OutOfMemoryError` during a start is kind "memory": no retries of that entry, the memory-only entries are tried next | pass (toy plugin raising it at build; the A5000 start of 7(b)) |
| 10 | **Start time:** on the RTX 5090, the new lock started through the bare repo id after `holon prebuild`, with an empty Triton cache, no warm-up kernel-cache marker, both shards pre-read (page-cache residency ≥ 0.99 recorded), median of 3 starts each on a fresh cache directory: launch → the "engine ready" line ≤ 150 s. **And no load while serving:** on the RTX 5090 with its new lock and on the RTX 3090 with its new lock, after a full start and after a cached one (the third start of the plan on one Triton cache: the first compiles, the second's full warm-up writes the marker), the first requests load no Triton module: prompts of 1K, 1K again, 3K, 8K and 33K tokens, a shared-prefix pair (the second's prefill starting at the cached prefix's block-aligned end), two concurrent requests (one prefilling beside the other's decode), and on the RTX 5090 prompts of 128K and 253,952 tokens; each with a decode, MTP on. Counted by Triton's `kernel_load_end_hook` around an in-process engine (as `edge_firstuse` ran: a `holon serve` engine is a spawned child), one fresh process per start, each engine built with `holon serve`'s `--auto`-derived config so the marker key is serve's, beside the loaded-memory probe's bytes. Reported, not gated: P0's saving paired against `main` (one session, alternating `main` and the head: empty cache with the shards pre-read, and cached; coordinator, 2026-12-15); a cold page cache; a warm start's time (with D9 (iv)'s cost); the RTX 3090's first start; the start's peak host RSS | first start (from step 0, §2; today's lock, the same kernels): 303 s today, of which 189 s is the empty cache's (134 s of Triton compiles, ≈ 25 s of launcher builds at first launches, ≈ 26 s outside every compile phase); P0 removes at most the select warm's 84 s: ≈ 225–230 s if (ii) passes or (iii) hides the 46 s `_score` variant (fixed at bind), ≈ 265 s if neither: **a miss of ≈ 75 s**, then D9's ruled branches. P1 over every plugin's variants would leave ≈ 155–180 s (this session's 114 s cached-kernel floor, the launcher builds, the 26 s), so it is predicted to miss too. Ruled (coordinator, 2026-12-15): P0 and (iv) built, P1 not; bar 10 recorded as missed with this breakdown. No load while serving: pass with D9 (iv) |
| 11 | **Fixes:** `holon serve` with a `TMPDIR` of 100+ bytes starts and serves; `--max-seqs 4` on the RTX 3090's new lock (its own 2) starts and serves | pass |
| 12 | **Opt-in long context (reported, not gated):** on the RTX 4090 and 5080, measured after the k and subset decisions, `--max-model-len 262144` against the new lock as served: prefill and decode at 1K, 4K, 32K (off and MTP), one 253,952-token request served, the card's free VRAM at start recorded; or that it does not start | near the long-context ladder's: RTX 5080 at 262,144 off 1K prefill ≈ 0.958; RTX 4090 measured only to 196,608 (0.969), ≈ 0.95 predicted at 262,144; both start |
| 13 | **Generality and size:** core gains only general mechanisms (no model, format or feature named; `check_core_denylist`), each proven on a toy plugin; core ends ≤ 5,940 lines; ABI changes additive (1.13); `run_all.sh`, `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against `main` after a cool-down, the ratio of the sums of per-test-id medians over the ids both run ≤ 1.01, a call over 3× its id's own median across all arms excluded as a stall (rule fixed now); the branch's new tests ≤ 15 s of the default run (`--durations`): every test id absent on `main` counts against it, renamed or moved ones included (the `test_plans` outdated case, `test_mtp`'s subset engines), and removed ids do not offset it (estimate: three tiny-Qwen4 CPU engine builds ≈ 6–9 s, the rest under 1 s each) | pass; core per §7 |

Owner-held bars: none changed. Bar 10's restatement (pre-read page cache), its no-load check and bar 3's
re-measurement were set by the coordinator on 2026-12-15, before any measurement. Bars 3 (its per-pass cell → MTP
decode), 4, 5 and 13's statistic were restated in rev 1–2 on the panel's findings, also before any measurement; bar 3's
metric change alters a coordinator-set bar and was acknowledged by the coordinator on 2026-12-15.

## 2. What the spikes found (local records `local/evidence/edge_*.json`)

- **K1** (RTX 5090 and 5080, forced-lock A/B, today's lock for both arms, OLD = shard 1 of `85a51187`, NEW = of
  `3260a77d`, `std.spec.fixed_k`, the MTP drafter only, ctx 33,792, 3 ABBA rounds): tokens a pass +7.0% (k = 2) and
  +11.6% (k = 3) on the RTX 5090, +4.8–7.9% and +12.8–15.6% on the RTX 5080; decode on the RTX 5080 +4.0 / +3.9 / +8.2%
  (k = 2) at 1K/4K/32K; ms a pass and prefill within ±0.5%; greedy outputs equal in every cell. NEW k = 3 against NEW
  k = 2 in decode: RTX 5090 +1.8 / −1.4 / −0.4%, RTX 5080 −1.3 / +0.5 / +0.3%; k = 3 costs the RTX 5080 130 expert
  slots and 1.4% of 1K prefill.
- **K3** (RTX 5090, 32K shared prefix, today's 12.lock as shipped): a pass 6.016 ms against a plain step of 3.788;
  the draft head's lm_head over all 248,320 tokens is 0.508 ms of it (2 sub-steps, Q6_K GEMV), the draft trunk 0.247,
  glue 0.138. Strata as shipped 4.976 ms a pass (1.851 tokens), with its full head 5.226 (1.883), with `--spec-min-p
  0` 5.586 (2.226) and 402.3 tok/s against 366.4 as shipped: its confidence cut costs it 9% per token at 32K. Holon
  343.95 tok/s. Projected: a subset of Strata's size (106,299 tokens) saves 0.291 ms = 4.8% a pass. The spike's 8.7%
  for subset + cut assumed the cut skips a sub-step's compute; with fixed verify widths it can only mask (D4), so it
  does not stand.
- **K5** (RTX A5000): `--no-lock` with no flag fails four full loads (CUDA OOM at 10.73 GiB, kind "error", retried)
  and exits; with `--plugin-options moe.store=std.moe.offload@1` alone a local path serves (context clamped to 32,768,
  ≈ 2.6 min cold). A sketched core patch serving outdated locks unverified passes 65 tests (2 fail on `main` by design).
- **K2** (kept for bundle B): at 33,792 tokens the host-KV lock's 1K prefill is 1.054 of the device lock's on the RTX
  4090 (more expert slots); slot-equalized 0.935 median / 0.961 pooled, the slow spans appearing only at 17,672–17,674
  slots; under nsys at equal slots the streamed path adds ≈ 1% at 1K (host launches and copies); a first-span stall of
  28–46 ms is a first-use load of `triton_attn`'s `_paged_prefill` module. RTX 5080 slot-equalized 1.004. 4K/32K
  prefill 1.5–1.8% slower under host KV on both cards.
- **Step 0** (`docs/dev/evidence/edge_s0_2026-12-15.json`). *The RTX 5090's first start* (today's lock, one start each
  in one session, launch to "engine ready"): an empty Triton cache with the shards pre-read 303 s; the same cache again
  (full warm-up, nothing compiled) 114 s; the marker start 90 s; an empty cache with the shards evicted 462 s. This
  session's cached starts are ≈ 35 s slower than 2026-12-13's (66–80 and 48–55 s), so bar 10's starts run in one
  session. The 189 s an empty cache adds: Triton compiles 134 s (155, timed by Triton's compile hooks) — the select warm
  84 s (`_score` 50 s, its float32 4-query variant 46.4 s alone; `_topk`'s ten 2.9–4.1 s each), every other kernel 55 s
  over 140 variants, none over 1.3 s (`hc_triton` 22 s, `triton_attn` 9, `qsa_triton`'s `_attend`/`_merge` 7,
  `gdn_triton` 6, fla 5, the rest 6); ≈ 25 s of Triton's launcher builds (61 compiled stubs, built at a kernel's first
  launch, outside the compile hook; from the cache's file times); ≈ 26 s outside every compile phase (between the load
  and the Executor +12.8 s, before the model build +5 s, the load +6 s). The cached start's 114 s: ≈ 28–38 s before the
  engine's process starts (two starts timed), 75 s in `Engine.__init__` (load 13 s, the profile step 18 s, the warm-up
  19 s). No `_mix_rows` compile on this path (`hc.verify = tc`). *The subset elsewhere* (32K natural spans as
  `offload_ctx` runs them, the shipped locks, k = 2): the draft head's lm_head 0.506 ms a sub-step on the RTX 4090 (pass
  10.03 ms) and 0.464 on the RTX 5080 (9.94 ms); a Strata-sized subset saves 0.579 ms (5.8%) and 0.531 ms (5.3%) a pass,
  gross of its 179 MB (Q6_K rows), which is 1.0% and 1.6% of their expert caches. The RTX 3090's was not run (its subset
  is decided at the tune).
- **K4 killed:** the norm-produced quantizes are 111 of 241 a decode step (164.6 µs); ideal ceiling 1.90% of decode,
  a fused kernel 0.73–1.01%; the one-layer patch measured −0.36% (noise), bit-identical.
- **K7 killed:** over the last five propagation rounds a coverage-pinned scheme saves 31 of 138 whole-lock re-pins
  (22.5%, all from one round that changed only `cli.py`), 11.7% of unit pins once GPU paths are counted.

## 3. Prior art

Strata (studied, not copied; `local/refs/Strata` at `209be8e61`): the draft vocabulary (`draft_vocab.bin`, a gathered
copy of the output rows, `engine/src/core/mtp.cpp` ~775–983, `STRATA_MTP_FULL_HEAD=1` its diagnostic off switch) and
the min-p cut (`engine/src/kernels/cuda/sampler.cu` ~942–980). Holon's subset differs in where it comes from (the
tools count the target's own greedy emissions on Holon's corpus, per model, pinned by digest in the lock), in its
size per card (a cutoff chosen per card where VRAM is scarce) and in what it guarantees (lossless: a token outside the
set is never drafted, and every emitted token is the target's). Holon does not take the cut (D4).

## 4. Decisions

**D1 — K1 is a new build; its first lock is today's config, then the tune's choices.** A new shard 1 is a new model
id: the build hashes the shards' digests (`std/holon_std/weights/gguf/source.py:110-116,151-153`), so `3260a77d` is
`@b0d5080f9d920c25`, a new lock history per card. Lock 1 of each new history: `holon_tools propagate <shard 1>
--new-model --from <today's lock>` online (so `source.toml` records the revision and its date) — `--from` layers the
lock's `lock_overrides` (engine settings) into the engine config and its sites as hard pins, with no re-bench, in both
`_propagate` and `_tune`'s config path (`tools/holon_tools/__main__.py`) — with today's judge references (`[judged]`
names recordings by their own digests; L2 scores the target's prompt logprobs, which blk.40 does not touch). Under
`--from`, the lock's planned settings are the config: the tools parse engine flags with their defaults (`__main__.py`
:263), so they re-parse argv `given_only` and refuse a flag for a planned field beside `--from`; the not-planned flags
the procedure passes (`--memory-fraction`, `--host-memory`) stay. `propagate --from <lock> --score-only <dir>` builds
that config on any checkpoint, runs L2 in reference form and saves the candidate recordings to `<dir>`, writing no
lock (today's paths write on "advance", `_l2_reference` keeps no recording, and `holon_judge`'s `score_model` builds
its own config); bar 2 compares the two builds' files. ≈ 35–50 tools lines for `--from` and `--score-only`. Bar 2 is
read on lock 1. Lock 2: the card's choices — k (fixed-k cards) and the subset (D3) by the tools'
natural-text A/B (D3), the RTX 5090's `spec.cost` re-measured by `tune --spec-cost` as before — written by `tune
--approve` (L2 again, reference form). The placement profile applies unchanged (matched by name and size, both
shards 24,719,106,144 B) and is not re-shipped (that would move `std.tiered`).

**D2 — Superseded builds are marked in the lock tooling (zero core lines).** `holon_tools propagate --new-model
--supersedes <old model id>` writes `superseded_by = "<new model id>"` into the old build's `source.toml` (written by
the tools, never by hand). `scripts/ci/check_locks.py` (every mode) re-reads a superseded history's locks with their
digests but checks nothing else of it; `--release` requires the successor to exist with a current newest lock for
every class the superseded build has, and fails otherwise. The old histories stay (not deleted, not propagated).
`holon serve unsloth/Qwen4-35B-A3B-GGUF` pins the newest revision a usable lock records (`cli.py:323-350`: a current
lock over an unverified one, then the later date), so the new build; a user pinning `@85a51187` is served its old lock
unverified (D5). `holon models` lists the old build as a second, unverified row of the same name; the README says it is
the superseded revision (marking it in the table would cost core lines).

**D3 — The draft vocabulary (K3) lives in the drafter and the tools.**
- *The file.* `plugins/holon_plugins/drafters/mtp/vocab/<sha16>.json`: the model it was counted on (`<repo>/<file>`
  without the build), the tokenizer's digest, V, and the counted ids sorted ascending with their emission counts
  (`<sha16>` is the digest of that content); coverage and the counting
  run's provenance go to an evidence record, not the file. Per-model data in a shared unit moves every lock history
  pinning `drafters.mtp` when a file is added (Flash-Next's two included; with the option unset they advance on an
  identical trace), as the shipped placement profiles move `std.tiered`'s.
- *The option.* `mtp.vocab = "<sha16>"` and `mtp.vocab_min = "<count>"` (default 1: every counted token): the subset is
  the file's ids counted at least that often. Unset: the full head, as today and for every model without a file. A
  digest with no file, a tokenizer digest not the target's, another V or ids out of range: a build error naming how to
  make the file. The digest is in the plan's options and the file in the drafter's `src`, so a lock pins it twice.
- *The head.* In `drafters.mtp` (`plugins/holon_plugins/drafters/mtp/plugin.py:63,125-133`), the drafter gathers the
  target head's rows for the subset — the weight map's literal rule for `lm_head.weight` through `target.spec.weights`
  and `target.tensors()` (public API), every part whose first dimension is V, one-element parts kept, the extents
  dropped (`api/quant.py:47`), a tied head refused — into a `std.ops.lm_head@1` of N rows built under `meta` and adopted
  (`std/holon_std/ops/units.py:325-343`; float32 logits and the same `qlinear@2` GEMV as the full head), and an int64
  `ids` static buffer. The draft argmax (`drafters/mtp/kernel.py:63-96,121-134`) maps `ids[best]`; with ids ascending,
  the first maximum within the subset is the full head's tie-break restricted to it. The unset path stays
  value-identical. No std, kernel or core change.
- *The tools.* `holon_tools draft-vocab <model> [--ship]` counts the target's greedy emissions (speculation may stay
  on: same output law) on `judge/prompts/v1-qwen3_5.jsonl`, `v1-long.jsonl` and the D11 natural-text corpus less the
  spans bar 5 measures, to ≥ 1M emitted tokens, and records held-out coverage (a 0.2 split of prompts) and the
  Good–Turing missing mass. `holon_tools tune` A/Bs automatically the shipped files counted on the same model whose
  tokenizer digest matches the target (Flash-Next and the 27B share Qwen4's 248,320-token vocabulary, so a digest alone
  would offer them Qwen4's set; `--draft-vocab none|<sha16>` overrides, naming any matching file) and, on fixed-k
  cards, k ∈ {2, 3} (`--spec-k`). Each arm is measured as served (drafting on: an MTP-off engine builds neither the head
  nor its graphs, and holds ≈ 840 more expert slots), in a fresh process per arm and round as `offload_ctx` runs them
  (one process building two engines can give the second fewer slots), its expert slots recorded; a round whose arms'
  slots differ by more than the arms' own cost (the subset's rows, k's graphs) ± 16 slots is rerun. The workload: MTP
  decode on D11 natural-text spans at 1K/4K/32K and 1K/4K/32K prefill, at the lock's context, 3 interleaved rounds.
- *Adoption rules (fixed now).* A candidate (k = 3; a subset at a cutoff) is adopted only if, as served, its MTP
  decode gains in every round at every context and it passes bar 3b's prefill cells itself (MTP prefill ≥ 0.97 of the
  card's 33,792 lock at 1K/4K/32K, by bar 3b's statistic) — the margin is the card's own headroom, not a relative
  tolerance (the RTX 4090's 1K cell sits at 0.975). The subset is tried at `vocab_min` 1 and, on an offload card, at
  the count keeping 99.9% of counted emissions (its arena: ≈ 0.18 GB at a Strata-sized set on the RTX 3090, 4090 and
  5080); when both pass, the larger decode gain (median over contexts) wins, the larger set on a tie within 0.003. A
  declined candidate is recorded.
- *The hybrid.* `drafters.hybrid` takes a lookup row only when its first token equals the MTP's first draft
  (`drafters/hybrid/plugin.py:126-129`); with a subset, a copy starting with a token outside it is no longer taken. Bar
  5(c) measures it; if it fails, the gate treats an MTP draft that could not be that token (outside the subset) as
  agreeing — a hybrid change decided then, recorded, with its own test.

**D4 — No confidence cut (an approved deviation, coordinator 2026-12-15).** The ruling assumed a cut could skip
compute. With verify graphs captured per width (`engine.py:398-404`) and the verifier masking rows past `n_draft`
(`std/holon_std/spec/greedy/verifier.py:19-20`), a device-side cut can only mask drafts: the pass costs the same and
accepted tokens are lost, so no tune can show a per-token gain. Skipping a sub-step inside a graph needs conditional
graph nodes (none in torch 2.11's eager capture; a core platform change moving every lock) or early-exit flags in ≈ 20
kernels of 6 providers: out of scope. Recorded as evidence only, no build: during the `draft-vocab` or tune runs on two
cards, the acceptance rate of drafts by the draft head's top probability (buckets), against the ≈ 12% break-even a real
skip at k = 2 would need. Holon's lever for the draft length stays k per card (D3).

**D5 — A lock pinning other code is served unverified (K5 a; core).** `plans.nearest_class` ranks a lock pinning the
installed code first, then one pinning other code, returned unverified even on its own class; a lock pinning a unit
that is not installed is skipped. A current lock of another card outranks this card's stale one: its plan was judged on
the code that runs, and what differs with the card (the VRAM) is refitted at start (`clamp_context`, the slack), while
a stale lock's options may no longer mean what they meant. `plans.lock_overrides` drops engine settings `EngineConfig`
no longer has; `cli.find_lock` logs the units that differ and the settings dropped; `holon models` shows the row as
unverified. A stale lock's history entries get one start each: a failed start of kind "error" rolls back at once
rather than after `rollback_crashes` (4) full loads. The marks are per entry: `serve_history` returns each entry with
its marks (memory-only, with its own note; one start), `_main` passes them to the supervisor, and the positional
`spilled = history[int(keep):-1]` and the one shared note list (`cli.py:533-539`) go. The trade-off, stated: a
transient failure of a stale entry (the GPU busy at start) also rolls it back for the process's lifetime.
`checked_options` drops a lock entry whose option value is outside its choices (the whole entry, before any start);
with D6's answer kept below a big model's lock, that leaves a fallback. Design §4.4 ("Missing or
outdated lock" and "Implemented (M0)") and §4.6 ("Until refreshed, an outdated lock is treated as missing") change to
"served unverified", and `models_table`'s text with them.

**D6 — Serving a model larger than VRAM without a lock (K5 b; core asks, the model plugin answers).**
- *The hook.* A new optional model-plugin member, `lockless(cfg, source, options, *, vram) -> (options, note) | None`
  (ABI 1.13, additive; `cfg` and `source` as `recipe(cfg, source)` and `trained_context(cfg, source)` take them, so a
  plugin serving dense and MoE checkpoints answers per checkpoint): asked by `holon serve` when the checkpoint's bytes
  exceed `vram`, the card's total VRAM in bytes as the fingerprint reads it, with the defaults' options and flags; it
  returns `(options, note)`: the model serves on this card with these options added (why, in `note`); `({}, note)`: it
  serves as given (the user's options already make it fit); None: it cannot serve here. The docstring spells out that
  `{}` means "as given" (unlike `Spills`, where an empty dict is no spill). `Spills` is unchanged in signature and
  contract ("less pinned host memory"); its docstring gains one line: with no lock, `card` is this card's class rather
  than the lock's. The MoE model plugins `qwen4_exp`, `qwen3_moe` and `glm5_next` (not `qwen3_5`: dense only) each
  answer, when `cfg` has experts and the source is one the store serves, `moe.store = std.moe.offload@1` if no
  `moe.store` is given and `{}` if it already names the offload store (None otherwise) (a GGUF source:
  `std.moe.offload@1` refuses other expert formats, `moe/offload.py:329-331,350-352`), in their own `deploy.py`
  (pinned by their `src`); `docs/adding-a-model.md` names the hook. Otherwise the answer is None.
- *The history* (oldest first; the supervisor starts the last and walks back). The answer's entry is defaults + the
  answer, marked one start (a store refusing it costs one load, not four); below it a memory-only entry of the same
  with the spill (`Spills`, asked as for a lock — the model plugin, then the plugins declaring the answer's options,
  std.moe's `moe.ram=fit` for an offload store — with this card's class as `card`, which `glm5_next`'s `spill` keys
  on) and no state tier. No lock: [answer + spill (memory-only), answer (one start)]. A lock of a model larger than
  VRAM, current or stale, where today `keep` drops the defaults entry: [answer + spill (memory-only), answer (one
  start), the lock's spill entries (memory-only), the lock (one start if stale)] — so current big-model locks gain a
  fallback too (a behaviour change, stated and tested). `fit_lock`'s spill loop is shared by both (it takes the
  options and card it asks with).
- *Hub ids.* `local_model` refuses a hub checkpoint larger than VRAM before fetching unless a lock or `--host-memory`
  vouches for it (`cli.py:366-372`). It now refuses before fetching only past VRAM plus the host RAM available
  (`platform.host_ram`, read silently once before `local_model`; the logged, pinned `host_budget` reading stays where
  it is, under `pin_lock`); below that it fetches. After `resolve_model`, a hub checkpoint larger than VRAM is refused
  at once with today's message when there is no lock and no `lockless` answer (no doomed full load) — exactly on None,
  with today's exemptions kept (a local path, `--host-memory`, `--no-size-check` are never size-refused) and no rule
  about user options: the K5 spike's `--no-lock --plugin-options moe.store=std.moe.offload@1` serves (its plugin
  answers `{}`; tested on a hub id and a local path), and a dense hub model past VRAM with any options is refused
  (None). Two stated limits: a dense model between VRAM and VRAM + RAM is downloaded before that refusal (the plugin
  is known only after the fetch); an MoE checkpoint past VRAM + RAM, which `moe.ram=fit`'s file tier could serve,
  needs `--no-size-check`, as today.
- `max_seqs` and the context already step down to what fits (`clamp_context`, `SERVE_MAX_SEQS` 8; the spike clamped to
  32,768 with one full-length sequence's pools: concurrency served by preemption, reported by bar 7).

**D7 — An out-of-memory is kind "memory" (K5 c; core).** `platform` exports the out-of-memory type
(`torch.OutOfMemoryError`; `ipc.py` imports no torch today) and `ipc.FAILED_KINDS` maps it to "memory": a start failing
for VRAM is not retried four times and the memory-only entries are tried next. `_kind` follows explicit causes as now;
a CUDA failure surfacing as a plain `RuntimeError` (a cuBLAS allocation, a graph capture) stays "error" (a stated
limit). The allocator probe's OOM (`platform/__init__.py:88-92`) becomes "memory" too: harmless (it refuses that start
either way).

**D8 — The two fixes.** (a) IPC (`core/holon/core/ipc.py:83-86`): when `<mkdtemp>/requests` exceeds the Unix socket
limit (107 bytes, so a `TMPDIR` over 83), the directory is removed and made under `/tmp` instead (`mkdtemp`, mode 0700,
cleaned by `stop()` as now); in `EngineProcess.start`, `launch()` and `Client(...)` move inside the `try`, whose
failure path kills the child and removes the directory. Abstract sockets are rejected (no file permissions). (b)
`--max-seqs` (`std/holon_std/state/recurrent/kind.py:89-93`): with a state tier bound and the prefix cache on, the kind
asks at least `max_seqs + 1` checkpoint units, required (the tier's floor, `state_tier/tier.py:186-210`), and logs
when it raises a pinned count; an explicit 0 stays and the tier refuses it as now. No committed lock's pools change
(every tier-bound newest lock pins ≥ `max_seqs + 1`); the new Qwen4 locks may leave the count unset.

**D9 — Parallel start compiles, plugins first (P0).** Step 0 instruments one RTX 5090 empty-cache start (files
pre-read) with Triton's post-compile hook, per kernel and variant, and the predicted range of bar 10 is rewritten from
it before building. P0, plugins only, through one helper `plugins/holon_plugins/kernels/_warm.py` (Triton 3.6's public
`triton.AsyncCompileMode` over a capped thread pool around launch-free `.warmup` calls, if step 0 confirms it scales;
else a plain pool with the device set per thread and the device caches touched serially first; peak host RSS
recorded). Under the mode `.warmup` returns a `FutureKernel` (`jit.py:833-848`, no subscript), so the helper collects
the futures and, after the mode exits, loads each serially (`.result()[grid]`, as `warm_select`'s `[(1, 1, 1)]` does
today), keeping module loads before the budget's free read. The helper compiles only and shapes no output, so no unit
pins it; AGENTS.md lists it with the shared code outside every `src` (`std/holon_std/vendor/`, `host.py`).
- (i) `qsa_triton`'s select warm (`kernel.py:594-615`, 10 `_topk` + 5 `_score` variants) through the helper.
- (ii) `_score`'s 4-query float32 variant (46.4 s alone on the RTX 5090 at step 0: `_relu_dots4` fully unrolls 16 chunks
  × 4 queries × 4 heads, `kernel.py:92-136,219-228`) with its chunk loops as runtime loops — fully (`tl.range`) or, if
  that is slower, with `loop_unroll_factor=4` (same order, so the same bits, a quarter of the body) — kept only if
  `test_select_bits_d8` and `test_select_bits_d8_ties` (int32 views against the frozen `a748c69c` kernel, the float32
  4-query path included) pass on sm_86, sm_89 and sm_120, `test_select_warm`'s variant count is unchanged, and the
  score's speed is ≥ 0.99 of `main`'s kernel in all four cells (T 512 and 4,096 on each of sm_120 and sm_86) (a new
  `bench/qsa_scores.py`: `scores()` alone, not `_topk`, against a frozen copy of `main`'s kernel (its source commit,
  `main` at the branch's start, in a provenance line, as the `a748c69c` fixture has) in one process, at 65,536 blocks
  with 512 and 4,096 query rows, interleaved, median of ≥ 20 runs; `bench/fn_kernels.py` has one provider and a 32K
  capture; the frozen kernel is the bits' reference, not the speed's). The long-context record calls this score
  instruction-bound, so the gate may well fail; then the unrolled loops stay.
- (iii) Overlap, plugins only: the select provider (and `hc_triton`, if (v) applies) submits its warm compiles to the
  helper's pool when the kernel is built at bind (only variants its build facts fix: most depend on the table's and
  pools' shapes and strides; the early ones must equal what the first-call warm takes, `test_select_warm`'s variant
  count the check. Step 0: `_score`'s five qualify — their constexprs are the provider's build facts and their ints take
  one Triton key at any table width that is a multiple of 16 (`stride_ws` padded by `_ws_width`, `limit` 16 × the width,
  `stride_table` the width); `_topk`'s merge tiles follow the width) — the thread owned by the instance, joined (and its
  modules loaded) at its first-call warm — so compiles run during weight load and the memory profile (step 0: 40.6 s
  from the load's start to `state_memory` in the pre-read start). This takes the 46 s compile off the critical path if
  (ii) fails.
- (iv) No load while serving (bar 10's check; core, the same round). *Why the RTX 4090's first 1K span loaded
  `_paged_prefill`:* not a shape the warm-up misses — the marker path. A start finding its marker runs only the first
  warm shape (one row of one token) in each reach regime and leaves the other shapes' modules to load "when serving
  first takes them" (`executor.py:426-436`, `v1-first-use-jit.md:77-92,160-165`, accepted then at ≈ 15 ms a load). The
  bench's starts were cached ("kernels warm (cached)" in all three logs), its warm-up request (3,072 tokens) is past
  QSA's dense limit (2,051) and so takes the sparse path, and a 1K prompt is the first dense prefill row. Measured on
  the RTX A5000 with the RTX 3090's lock (Triton's load hook;
  `local/evidence/edge_firstuse_rtx-a5000_2026-12-15.json`): a full warm-up loads 77 modules and no request after it
  loads any (1K, 1K, 3K, 1K, 8K, 33K); a cached start loads 12 in its warm-up, then `_paged_prefill` in the first 1K
  request (+16 ms to it against the full start's same request; the RTX 4090's K2 spans showed 28–46 ms) and 12 more
  (hc's `_down_x3`, `_up_mix_x3`, `_mm3`, gdn's `_conv`/`_act`, fla's chunk kernel, qsa's `_attend`/`_prep`,
  `_mix_out`) in the first 33K one (+103 ms). *The fix:* a full warm-up records which of its steps first launched a
  Triton kernel — a step is recorded when it launches a kernel (its loaded function) that no earlier step of this
  warm-up launched; launches, not loads, because Triton keeps loaded kernels on the `JITFunction` across engines
  (`jit.py:707,771,827-843`), so a second engine of one plan in one process (the tune's arms, in-process benches,
  tests) would load almost nothing and write a partial list — each by content (shape index, rows, start, the
  publishes, `n_decode`, its sampler variant), not loop position (the publish set's order follows string-hash
  randomization and the variant follows the shape index), in both phases (the eager steps and the head chunks and
  decode/verify steps after them, which a cached start skips today and whose modules would otherwise load in graph
  capture, after the free read); `state_memory` given or measured joins the marker's key, since a measured start's
  `_peak` loads modules a given one never runs — (the launches seen through `platform`, which already reads Triton's
  cache for the marker: Triton's `launch_enter_hook`, whose metadata names the kernel and its function), the marker
  keeps that list (its name moves to `holon-warm3`), and a cached start runs exactly those steps, in their regimes,
  instead of the first shape alone. Every kernel the full warm-up launches is then loaded before the budget's free
  read, whatever the process loaded before (the held-back bytes go to ≈ 0), and a step's kernels are a function of the
  plan the marker is keyed by. Cost: the steps with loads took 4.2 s of the full warm-up's 32.9 s on that lock (27
  steps), so a cached start grows from 0.3 s of warm-up to ≈ 4–6 s: ≈ +5% of the A5000's 95 s cached start, ≈ 8–12% of
  the RTX 5090's 45–55 s. Measured at step 3 on the RTX 5090 and the RTX 3090 from the start's phase lines; over 12 s
  on either, the lead escalates. The launch set is the Executor's: `platform` adds Triton's hook (a process-global
  chain) only around a full warm-up and removes it in `finally`, so engines in one process never stack hooks and
  serving launches pay nothing; the marker path runs on CUDA only, so the CPU proof unit-tests record and replay with
  an injected launch source the toy kernel feeds at a later shape (and two engines of one plan in one process write
  equal lists). The marker's `loaded` bytes (`engine.py:315`) have the same process-history dependence (a process
  already holding the kernels would write an underestimate, and the slack would then reserve up to ≈ 128 MiB more on
  every later cached start, costing expert slots): the marker is written only when every recorded first launch also
  loaded in this warm-up, asserted in the two-engines test. Launches are recorded by the kernel's function handle, not
  its name (one name has many variants), and the Triton binding itself is proved by bar 10's GPU check. With every
  module loaded in the warm-up, `Executor.warm`'s hold-back of the modules a cached start has not loaded yet (`max(0,
  loaded - took)`, `executor.py:406-414`) is ≈ 0 by construction and is deleted, a superseded path spent once, here
  (`loaded`, which the slack uses, stays). ≈ 15–25 core lines added (content keys, both phases, the key's
  `state_memory`, the launch context), ≈ 4–6 deleted. The marker's new name means one full warm-up (≈ 33 s on the RTX
  3090's lock) on each user's first start after upgrading; the README's start-time note says so. torch's own lazily
  loaded CUDA modules are outside the count (the first-use milestone's `CUDA_MODULE_LOADING=EAGER` finding stands).
- (v) `hc_triton`'s `_mix_rows` variants (t = 2..16; ≈ 85 of 139 s on an RTX A5000 with the RTX 3090's lock,
  `v1-first-use-jit.md:155-158`) enumerated and warmed through the helper. Step 0: not on the RTX 5090's path (its lock
  runs `hc.verify = tc`; hc's 62 variants there total 22 s, none over 0.8 s), so (v) serves the RTX 3090's lock.

Bar 10's branches, fixed now: P0 = (i)–(iii) and (v); (iv) is taken regardless. If P0 misses 150 s, P1 (an additive
warm-up hook: plugins return compile thunks, core runs them in a pool, naming no compiler; ≈ 15–20 core lines) is
built only if §7's count with it stays ≤ 5,940. If P0 misses and P1 does not fit (coordinator, 2026-12-15): P1 goes in
with an offsetting core deletion only if that deletion is a genuine simplification a reviewer would accept on its own
merits (dead code, duplicated logic, a superseded path; no line-golfing, joined statements or core logic moved into a
plugin to save lines); otherwise bar 10 is recorded as missed with the measured start and P0's breakdown, and P1 waits
for the core-budget discussion with bundle B. D9 (iv)'s ≈ 4–6 s on warm starts is accepted (coordinator, 2026-12-15).
P2 (recorded specializations replayed) is out of scope. **Ruled after step 0** (coordinator, 2026-12-15; §2, bar
10's prediction): P0 and (iv) are built and P1 is not (predicted to miss as well); bar 10 was to be recorded as missed
with step 0's breakdown and P0's saving reported paired against `main` in one session (that miss was the prediction;
§11 records bar 10 met under its protocol, narrowly). No core line goes to start time beyond D9 (iv); the start's floor
(before the engine's process starts, Triton's launcher builds, the 26 s outside the compile phases) goes to bundle B's
core-budget talk.

**D10 — The opt-in long context on 16–24 GB cards is a measured statement, not a lock.** Bar 12's numbers go in the
README under "long context on 16–24 GB cards: one flag, at this cost" — the flag, the cost at 1K/4K/32K, the free VRAM
of the measured card (the cost follows the expert slots), and that one 262K conversation is served. No source change,
no extra lock.

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Outdated lock served unverified, one start each | `plans.nearest_class`, `plans.lock_overrides`, `cli.find_lock`, `cli.models_table`, the supervisor's per-entry marks | none (behaviour; design §4.4/§4.6 text) | `core/tests/test_plans.py`, `tools/tests/test_locks.py`, a supervisor toy test |
| Lockless answer and its history | `cli.serve`, `cli.fit_lock`, `cli.serve_history`, `cli.local_model` | 1.13 minor: optional `lockless` member | a toy model plugin answering it, in `core/tests` |
| OOM kind | `platform`, `ipc.FAILED_KINDS` | none | toy plugin raising `torch.OutOfMemoryError` at build |
| IPC path | `ipc.Endpoints.local`, `EngineProcess.start` | none | `plugins/tests/test_ipc.py` extended (long `TMPDIR`) |
| Steps that load, replayed on a cached start | `platform` (a load count), `Executor.warm_up`, `Engine._jit_marker` | none (the marker's format, `holon-warm3`) | a toy kernel plugin that "loads" only at a later shape (CPU, through the count) |
| P1 compile thunks (conditional) | executor warm-up | 1.13 minor | toy kernel plugin |

## 6. Numerics, judge and predictions

- K1: the trunk's bits are unchanged, so L2 is bit-equal at one config (bar 2). The snapshot trace moves (the
  acceptance pattern changes the step schedule), which a first lock records anyway. Greedy verification keeps the
  target's tokens; on the GPU outputs agree with today's lock up to the rounding of a position computed in another
  pass or column (the class of mtp against hybrid, `m04-spec.md:34-39`).
- K3: exact in law (every emitted token is the sampler's at its column; a draft only sets `n_accept`); the subset's
  logits equal the full head's at its rows (same GEMV, row-independent: bar 6 on the GPU). Turning it on moves the
  trace: an approval with L2 in reference form (lock 2).
- K5, the fixes, P0 and D9 (iv) (warm steps on the padding slot) change no outputs: every other lock is predicted to
  advance on an identical trace with no human; `_score`'s loop change lands only bit-equal (D9).
- The round: 27 histories advance (all four classes), the four `@1de1def5` Qwen4 histories are superseded (D2), four
  new Qwen4 histories get lock 1 (bar 2) and lock 2 (the choices). Prediction: 27 advance unattended.

## 7. Core lines

Today 5,745 of 6,000; the end state must leave ≥ 60 (≤ 5,940). Nominal: D5 18–28 (the per-entry marks replacing the
positional ones, one start), D6 30–50 (the hook's call, the answer's entries, the shared spill loop with its card,
`local_model`'s two refusals), D7 2–4, D8 (a) 6–10, D9 (iv) 10–20 net of its deletion: 66–112 without P1, 81–132 with
it. At the last milestone's 2× seam ratio: 132–224, ending at 5,877–5,969 without P1 (the upper end outside the
margin) and up to 6,009 with it. At its 4.2× all-told ratio the end would pass 6,000 even without P1: the real risk.
Rule: if the count passes 5,900 at any step, the lead escalates before adding more, first with genuine simplifications
(dead code, duplicated logic, a superseded path — the coordinator's test), then with the cuts in this order, fixed
now: (1) P1; (2) D6's fallback below a current lock (the answer below a stale lock and with no lock stay); (3) D5's
one-start mark (a stale entry then rolls back after `rollback_crashes`); (4) D8 (a)'s `/tmp` fallback (then a refusal
naming `TMPDIR`). D9 (iv) and bar 10's check are the coordinator's requirement and are not on the list.

## 8. Tests (each catches something no existing test does) and steps

| Test | Catches |
|---|---|
| `core/tests/test_plans.py`: the "outdated" case moves to a unit not installed; the stale-unverified test | a stale lock ignored for defaults, or served without its log line / dropped settings |
| `tools/tests/test_locks.py`: the spike's replacement (current first, stale unverified, not-installed skipped) | the ranking |
| supervisor toy: a stale entry's failed start rolls back after one try | four full loads before the fallback |
| `core/tests`: a toy model plugin's `lockless` answer and a dense toy's None (refused after resolution with today's message); the history's entries and per-entry marks, no lock and below a big lock (current and stale); a stale big lock failing with "plugin" whose answer then serves; an answer refused at build costing one load; the hub-id refusal before fetching only past VRAM + RAM; the K5 spike's command (`--no-lock`, `moe.store` given) serving with no refusal on a local path and on a hub id (its plugin answers `{}`) | D5/D6's wiring and marks |
| `core/tests`: a toy plugin raising `torch.OutOfMemoryError` at build is kind "memory" | D7 |
| `plugins/tests/test_ipc.py`: a 100+-byte `TMPDIR`, paths ≤ 107 bytes, the directory 0700, one zmq pair; a failed `Client` leaves no child or directory | D8 (a) |
| `std` recurrent kind: a tier bound, `max_seqs` 4, a pinned count 3 → 5 units and the log line | D8 (b) |
| `plugins/tests/test_mtp.py`: bar 6's drafter-level and identity checks, one module-scoped subset engine on the tiny Qwen4 GGUF; load errors; the GPU glue test extended to the mapped argmax and the N-row head | D3 |
| `plugins/tests/test_qsa_kernels.py` `test_select_bits_d8(_ties)`, `test_select_warm`: unchanged, run with the pool | D9 (i)(ii) |
| new: after the hc warm, T = 2..16 steps compile nothing | a missed `_mix_rows` variant (a first-request stall) |
| `core/tests`: record and replay with an injected count (the marker path is CUDA-only): a toy loading at a later shape and in a decode/verify step — a full warm-up records both by content, a cached start replays them with their own variants, a step after either loads nothing; `state_memory` given and measured key different markers | D9 (iv): a module left to load while serving |
| `scripts/ci` `check_locks`: a superseded history passes, a missing or outdated successor fails | D2 |
| `tools/tests`: `--from` (a planned-field flag beside it refused), `--score-only` (recordings saved, no lock written), `--supersedes` and the `draft-vocab` round trip (the model recorded, a same-tokenizer other model's file not auto-tried) on one tiny fixture | D1, D2, D3's tools |

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | One RTX 5090 empty-cache start instrumented (D9: per-kernel compile times, which variants each kernel's build facts fix for (iii)'s overlap, the time before `state_memory`); the subset's per-card per-pass profile on the RTX 3090, 4090, 5080 (with the arena cost in slots) | bar 10's ranges rewritten; §2 | 1 |
| 1 | Core: D5, D6 (+ the model plugins' answers), D7, D8 (a); toy proofs; ABI 1.13; design §4.4/§4.6; adding-a-model | bars 7–9, 11 (CPU and A5000), 13 (core) | 2 |
| 2 | std D8 (b); drafter D3; `draft-vocab`, `tune --draft-vocab/--spec-k`, D1's `--from`, D2's `--supersedes` and `check_locks` | bars 6, 11 | 2 |
| 3 | D9 P0 and (iv); L0 on sm_86/89/120; bar 10 on the RTX 5090 with its no-load check, and the RTX 3090 lock's (P1 only if missed and §7 allows) | bar 10 | 1.5 |
| 4 | The vocabulary file (≥ 1M tokens, one card; D4's p_top buckets on two cards); N written into bar 4; the panel's code review | coverage record | 1 |
| 5 | Propagation round at the final head: 27 histories; the four new Qwen4 histories, lock 1 (`--from`; bar 2, stop on any difference) then lock 2 (the choices, `--approve`) | bar 2, `check_locks --release` | 2 |
| 6 | Acceptance: bars 1, 1b, 3, 4, 5, 7(b), 10, 12 on their cards; suite time; README | the speed table | 3 |

## 9. Risks and deferred items

- **R1 — bar 2 fails** (L2 not bit-equal): more than blk.40 changed or the config differs; the round stops
  (coordinator).
- **R2 — bar 1 at 1K on the 16 and 24 GB cards:** +4% predicted against 1.03; the k and subset rules protect prefill,
  not this margin. A miss is reported with bar 1b's attribution, not tuned around after the fact.
- **R3 — K3 on the offload cards:** the arena against the saving; the tune may decline on all three (a recorded
  outcome). The RTX 5090 must adopt (bar 4).
- **R4 — out-of-sample coverage:** a token never seen in ≈ 1M emissions is never drafted; bar 5(b) bounds the cost on
  code.
- **R5 — stale locks after this milestone:** between propagations every dev commit makes locks stale and they now
  serve unverified rather than on defaults; tests that assumed defaults move to a not-installed unit.
- **R6 — start time:** P0 may miss if D9 (ii)'s gate fails and (iii)'s overlap does not hide the 62 s compile; P1
  depends on §7's margin (the escalation fixed in D9). D9 (iv) adds ≈ 4–6 s to every cached start, the price of no
  load while serving. The cold page cache is reported only.
- **Deferred:** K2 and its two recorded terms (bundle B), with **the RTX 4090's 1K prefill/decode bimodality** folded
  into its nsys work, starting from §11's per-span table of 2.lock (where the subset alone took 1K prefill to 0.899);
  **K3-k3 (bundle B):** a draft vocabulary that meets bar 5 (a) on fresh out-of-sample spans at any k (§11: the k = 3
  cards miss on 5 (a)'s spans, and the RTX 5090 at k = 2 misses on the two out-of-sample spans measured), chosen on
  spans disjoint from those it is judged on: a larger file (the K = 100K class), or a per-k file the tune chooses.
  With it, for the tools: D3's rule gains a tokens-per-pass floor (subset ÷ full head ≥ 0.995 per context; the A/B
  rows carry it), which today's larger-gain rule lacks (it chose `caad4a71`); `draft-vocab --rank-below K` writes step
  4c's rank prior and its `prior` field (built by an untracked script this time), and `vocab.cutoff` leaves the
  prior's count-1 ids out of its emission share; **D3's guard on ≥ 8 spans (bundle B, tools):** the A/B's prefill
  floor read 3 spans and passed the RTX 4090's subset that 8 spans overturned (§11); the first-use module load of
  `_paged_prefill` in a fresh process's first request (K2 spike: 28–46 ms, a load, not a compile; for the first-use
  work); an index-gather GEMV for the subset (0 extra bytes; if the offload cards decline); a re-quantized smaller
  subset head; P2.

## 10. Review log

**Rev 0 → rev 1** (panel round 1; full reports `local/tmp/edge/panel{A,B,C}_rev0.md`; every finding taken unless noted).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A major, B major | Bar 7 cannot pass with a hub id: `local_model` refuses past VRAM before D6 runs | D6 "Hub ids"; bar 7 runs both a hub id and a local path |
| 2 | A major, B major | No RAM-side spill in the lockless path (`fit_lock` returns early, no spill entries) | D6 "The history": the answer's spill as a memory-only entry; bar 7(b) |
| 3 | A major, B major | Reusing `Spills` for the lockless answer inverts its contract and leaks offload into every resident MoE lock's spill | D6: a separate optional `lockless(…, *, vram)` member; `Spills` unchanged |
| 4 | A major | A stale lock of a big model has no fallback (`keep` drops defaults; `checked_options` drops whole entries) | D5/D6: the lockless answer kept as the fallback; wording fixed |
| 5 | A major | A stale lock's rejected option costs four full loads before rollback | D5: one start per stale entry |
| 6 | A major, C minor | `tune` re-benches pins, so `--from` in `_start` cannot keep today's config | D1: lock 1 by `propagate --new-model --from` (settings and hard pins, no re-bench); bar 2 asserts equal `[engine]`/`[sites]` |
| 7 | A major | Bar 2's comparand undefined; across commits it mixes this milestone's changes | Bar 2: both builds scored at the final head with one config, recordings compared bitwise |
| 8 | A major, C major | The RTX 5090's predictions rest on fixed_k; bar 1 folds K3 and k; the hybrid's gate with a subset | Bar 1 per card, 1b attribution; bar 5(c) copy cell; D3 "The hybrid" |
| 9 | A major, C major | `tune --draft-vocab` and k unspecified (random-id decode; no k search) | D3 "The tools" and "Adoption rules" |
| 10 | C major | Acceptance 4's per-pass cell fails under any k change; the 4090's 1K prefill cell with the subset | Bar 3: decode replaces per pass; prefill in D3's adoption rules |
| 11 | C major | Bar 4 equals its projection, wrong N and k, adoption on another metric, vacuous if no card adopts | Bar 4 normalized per draft at fixed k on the named plan; the RTX 5090 must adopt |
| 12 | C major | Bar 5 measured on its own counting text | Bar 5: excluded spans, a held-out domain, a copy cell, pooled paired |
| 13 | C major | The subset costs arena on three offload cards | D3: counts in the file, a per-card cutoff, prefill and off-decode in adoption |
| 14 | C major | Bar 10's prediction trimmed to the bar; protocol and variance unfixed | Bar 10's protocol (median of 3, residency, marker, bare id); 150–170 s with P0 predicted, rewritten at step 0 |
| 15 | C major | `_score`'s change has no speed gate | D9 (ii): the D8 micro-bench ≥ 0.99, the existing bitwise tests named |
| 16 | C major | Bar 13's 3% suite bar is below its noise; no test plan | Bar 13's statistic and new-test budget; §8's test table |
| 17 | B major (drift) | D4 drops the cut by argument | Coordinator: approved deviation; D4's reason; §2's 8.7% reconciled; p_top buckets as evidence |
| 18 | B minor | D6's shared helper in `host.py` breaks that module's scope | Each model plugin answers in its own `deploy.py` |
| 19 | B minor | D3 over-built (coverage in the file; V cannot tell models apart); manual flag | D3: ids + counts + tokenizer digest; the tune picks the matching file, the flag overrides |
| 20 | B minor | D9's pool duplicated in two kernel plugins | One `kernels/_warm.py` helper |
| 21 | B minor | §7's arithmetic wrong; D6 under-counted | §7 redone; 4.2× named as the risk |
| 22 | B minor | §4.4 amendment incomplete (§4.4 "Implemented", §4.6) | D5 names both and why a current borrowed lock outranks a stale own one |
| 23 | B minor, A minor | D2 under-specified: successor coverage, two `holon models` rows, non-release `check_locks` on frozen histories, `pinned()` needs a dated `source.toml` | D2 |
| 24 | A minor | Wrong citations (`drafters/mtp/kernel.py`, `greedy/verifier.py`) | Fixed |
| 25 | A minor | Gathered QTensor extents; vocab files move every MTP lock's `src`; the identity check is CPU-only | D3; bar 6 |
| 26 | A minor | D7's cause chain, ipc's torch import, the probe's OOM | D7 |
| 27 | A minor | D8 (a) must also kill the child and remove the directory | D8 (a) |
| 28 | A minor, C major | The 85 s `_mix_rows` figure is the A5000's; the 5090 runs `hc.verify = tc`; AsyncCompileMode is public | D9 (iii) gated on step 0; the helper uses `triton.AsyncCompileMode` if it scales |
| 29 | C minor | K3's tests could pass vacuously | Bar 6 and §8 |
| 30 | C minor | Lockless start has no speed number | Bar 7: 1K decode reported |
| 31 | C minor | The near-bar rule after 6 rounds undefined; D11's worst-round rule | §1 statistics |
| 32 | C minor | Bar 12 needs the card's free VRAM and the final k/subset | Bar 12; D10 |

Clean in round 1: the "27 advance unattended" prediction (B, C); D8 (b) changes no committed pool (A, C); D9's
threading premise (A: 8 Triton 3.6 compiles in 8 threads 5.9× faster than serial on the CPU).

**Rev 1 → rev 2** (panel round 2; full reports `local/tmp/edge/panel{A,B,C}_rev1.md`; every finding taken unless
noted), and the coordinator's first-use item.

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A major | Positional memory-only marks (`cli.py:533`) would mark the answer entry and drop the fallback | D5: per-entry marks from `serve_history`; §8 toy test (stale big lock fails "plugin", the answer serves) |
| 2 | A major | `std.moe.offload@1` refuses non-GGUF expert formats: the answer fails four times, then gives up | D6: answer only for a source the store serves; the answer entry one start; §8 test |
| 3 | A major, B minor | The relaxed hub refusal fetches dense models that can only fail, and refuses MoE the file tier could serve | D6 "Hub ids": refusal before fetching past VRAM + RAM, refusal right after resolution with no answer; both limits stated |
| 4 | A major | Bar 2 has no write-nothing path | D1: `propagate --from … --score-only`; bar 2 |
| 5 | B major | `qwen3_5` is dense; the hook cannot see the checkpoint; `vram` undefined | D6: `lockless(cfg, source, options, *, vram)`, `qwen3_5` out, `vram` = total VRAM |
| 6 | B major, C major | Bar 10 and §7 collide; the `_score` gate likely fails (instruction-bound) and the 62 s compile then stays serial | D9: `loop_unroll_factor=4` variant, (iii) overlap at bind (plugins only), branches fixed; the coordinator's ruling (2026-12-15) in D9 |
| 7 | C major | D3's rules measured drafting off cannot see the subset's or k's cost; 0.99 relative cannot protect a 0.975 cell | D3: measured as served; adoption requires bar 3's prefill cells on the candidate |
| 8 | C major | One process building two engines biases the A/B | D3: a fresh process per arm and round, slots recorded, a slot-skewed round rerun |
| 9 | C major | Bar 4 compares net against gross on offload cards | Bar 4 gated on the RTX 5090, reported elsewhere |
| 10 | B minor | §7: no cut order | §7: cuts fixed in order |
| 11 | B minor, A minor | Auto-pick by tokenizer digest reaches Flash-Next and the 27B | D3: the file records its model; only same-model files auto-tried |
| 12 | B minor | `_warm.py` outside every `src` | D9: shapes no output; AGENTS.md lists it |
| 13 | B minor | Bar 3's metric change alters a coordinator-set bar | §1: acknowledged by the coordinator (2026-12-15): a no-regression floor against today's lock |
| 14 | B minor | D6's entry order with a lock; current locks gain a fallback | D6 "The history": written out, the change stated and tested |
| 15 | A minor | `AsyncCompileMode`'s `warmup` returns a `FutureKernel` | D9: futures loaded serially after the mode exits |
| 16 | A minor | `host_budget` would log twice and read outside the pin lock | D6: `platform.host_ram` read silently once |
| 17 | A minor | Bar 8's out-of-choices value never starts | Bar 8: a value inside the choices refused at build |
| 18 | A minor | One start also rolls back a transient error | D5: the trade-off stated |
| 19 | A minor | `--from` against default-filled flags | D1: `given_only` re-parse, a planned-field flag refused |
| 20 | A minor | No `card` for the lockless spill loop; bar 7(b)'s hub budget | D6: this card's class; 7(b) on the local path |
| 21 | C minor | The micro-bench baseline should be `main`'s kernel | D9 (ii) |
| 22 | C minor | The tiny Qwen4 GGUF is all f32 | Bar 6: `output.weight` as Q8_0 |
| 23 | C minor | Bar 1 at 4K as narrow as 1K | Bar 1's prediction |
| 24 | C minor | Bar 5's cards and cutoff; no tie-break | Bar 5; D3's tie-break |
| 25 | C minor | Bar 13's id accounting | Bar 13 |
| 26 | C minor | Bar 7(b)'s expected path | Bar 7(b) |
| 27 | Coordinator | A kernel module loads in the first 1K request after start (K2 spike: 28–46 ms on the RTX 4090) | D9 (iv); bar 10's no-load check |

Clean in round 2: generality and the ABI addition (B); D2 (A, B); D5's design-text amendments (B); D8 (b) (A); the
statistics, bar 2's config, bars 5, 7, 12, 13's statistic and the test table (C); the 27-advance prediction (B, C).

**Rev 2 → rev 3** (panel round 3; reports `local/tmp/edge/panel{A,B,C}_rev2.md`; all taken).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A major | The refusal after resolution would refuse user-configured deployments (the K5 spike's own command) | D6: today's exemptions kept, user plugin options exempt; §8 test |
| 2 | C major | Bar 10's no-load check misses prefix hits, concurrency and the RTX 5090's long regimes; card and cached-start setup unnamed | Bar 10 |
| 3 | A minor | Steps recorded by loop position (hash-ordered publishes, index-keyed variants) | D9 (iv): by content, replayed with their own variant |
| 4 | A minor | The record misses the decode/verify phase and `_peak`'s loads | D9 (iv): both phases; `state_memory` given/measured in the marker key |
| 5 | A minor | A bench-process hook cannot see a spawned engine | Bar 10: in-process engine |
| 6 | A minor, B minor | Process-global hook; CPU proof cannot reach the CUDA-only marker path | D9 (iv): added and removed around the warm-up; injected count |
| 7 | A minor | (iii): bind-time variants cannot cover shape-dependent ones | D9 (iii) |
| 8 | B minor | Deletions before cuts; the hold-back return superseded by (iv) | §7; D9 (iv) counts it net, spent once |
| 9 | B minor | `Spills`' `card` docstring | D6 |
| 10 | B minor | The marker rename costs one full warm-up after upgrading | D9 (iv); README |
| 11 | C minor | (iv)'s gains and cost misquoted; the RTX 5090's share | D9 (iv): +16 ms / +103 ms; 8–12% on the RTX 5090; escalate over 12 s |
| 12 | C minor | The speed gate's harness | D9 (ii): `bench/qsa_scores.py` |
| 13 | C minor | "(ii) fails, (iii) on" still misses | Bar 10's prediction |
| 14 | C minor | Bar 3 mixes baselines | Bars 3a/3b |

Clean in round 3: B (major-free; 088dde82 clean); the rollback walk with per-entry marks (A, against
`supervisor.py:339-371`); (iv) moves no outputs or pools (C).

**Rev 3 → rev 4** (panel round 4; reports `local/tmp/edge/panel{A,B,C}_rev3.md`; all taken).

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A major | D9 (iv)'s list depends on process history (Triton keeps loaded kernels across engines), so a second engine of a plan writes a partial marker | D9 (iv): record first launches, not loads; two engines of one plan write equal lists (test) |
| 2 | B minor, A minor | The user-options exemption is crude (a dense hub model with any option downloads, then fails) | D6: `lockless`'s contract — `({}, note)` serves as given, `(options, note)` serves with these, None cannot serve; the refusal is exactly on None |
| 3 | B minor | D9 (iv)'s line estimate did not grow with its scope | D9 (iv) and §7: 15–25 added, 10–20 net |
| 4 | A minor | The exemption test used an already-exempt local path | §8: a hub id with `moe.store` given |
| 5 | A minor | Bar 10's in-process starts: one fresh process per start, serve's `--auto` config | Bar 10 |
| 6 | C minor | The "(ii) fails, (iii) on" prediction assumes the 62 s variant is fixed at bind | Bar 10's prediction conditioned (160–170 s or 190–200 s) |
| 7 | C minor | `qsa_scores.py`'s provenance and its four cells | D9 (ii) |

Clean in round 4: B and C (no majors; C ready to build once its two lines were written); A's rev-2 resolutions.

**Rev 4** (panel round 5; reports `local/tmp/edge/panel{A,B,C}_rev4.md`): A and B clean; C clean with one minor,
taken: the marker's `loaded` bytes depend on process history as the list did, so the marker is written only when every
recorded first launch also loaded in that warm-up (D9 (iv); asserted in the two-engines test). The design is clean.

## 11. Record

**Build deviations accepted by the coordinator (2026-12-15).**
- D3's build errors: the drafter does not compare the vocabulary file's tokenizer digest with the target's at build
  (the target's view exposes no tokenizer, and adding one costs core lines). The tools check it where the file is
  counted (`draft-vocab`) and chosen (`tune`, `--draft-vocab` included); the drafter keeps its V and id-range checks.
  A mismatched file can only slow drafting: verification stays greedy, so every emitted token is still the target's.
- D6, amended: with a lock found for a model larger than VRAM, the model plugin's `lockless` answer, when it exists,
  replaces the defaults entry as the lock's last fallback (the defaults cannot fit such a model), whether or not
  `--host-memory` is given; with no answer, today's rule for the defaults entry stands.
- D8 (a): `launch()` stays before the `try` in `EngineProcess.start` and cleans up after itself when the process start
  raises (a failed start still leaves no child and no directory).
- D6's refusal after resolution names the model without its `@build`; the log says "serving without a lock" where it
  said "serving defaults", and `holon models` reads "outdated (pins a unit not installed)".
- `plans.outdated` is computed in both `find_lock` and `_main` (`find_lock`'s return type is patched by
  `bench/serve_lock.py`).
- Bar 7's 1K decode is a timed streamed request (a 1,192-token prompt, 256 tokens, 3 runs), not `offload_ctx`; bar 11's
  ready time is re-recorded at the final head at acceptance.
- P-b (the frontend bundle built in a thread while the engine starts): a failing tokenizer or chat template surfaces
  after the engine's start (≈ 100 s for Qwen4 on an RTX A5000) rather than before it; and the engine reads the host's
  available memory while the parent builds the bundle, so `moe.ram=fit`-sized spill entries depend on that timing (no
  committed lock uses one).
- Bar 8's GPU start failed with kind "plugin" (an `fp8` KV format refused at build on sm_86), which rolled back at once
  before this milestone too; the one-start mark itself is shown by the CPU supervisor test.
- `draft-vocab <file> --ship` imports a file already counted (as `profile --ship` does), rather than counting and
  shipping in one command.
- `tune`'s draft stage decides k first (fixed-k cards), then A/Bs the vocabulary at the adopted k; the pair is not
  measured jointly.
- D3's slot-skew rule is read as: a round whose arm-minus-base expert-slot difference lies more than 16 slots from the
  rounds' median difference is rerun (up to twice); the decode gain is the median over contexts of each round's ratio
  of decode medians.
- D4's p_top buckets are recorded by an untracked eager script for step 4, not by a shipped tool or the tune's arms.
- The draft A/B runs before `tune` builds any engine, its arms at the lock's previous `spec.cost`, `step_cost`, F5b
  and kernel preferences; these are re-measured after adoption, the only order that is not circular. No confirming
  round follows: `spec.cost` only picks the narrow width (k = 2) over the wide one for a single request copying
  through the lookup, rare on the A/B's natural-text spans; both arms share it. Re-measured with the subset it moves
  ≈ +0.9 % (1.22 → ≈ 1.231 on the RTX 5090); the bias that leaves is well under 0.1 % of decode against a ≈ 4 %
  predicted gain, and towards understating the subset. The RTX 5090's A/B therefore runs at the pre-adoption
  `spec.cost`; bar 4 runs at a fixed k, so `spec.cost` does not enter it, and bars 1 and 5 (c) run the shipped,
  re-measured lock.
- The A/B's prefill floor defaults to the lock being tuned (a general no-regression floor); step 5 passes
  `--prefill-ref` with the card's 33,792-token lock on all four cards, run in a748c69c's tree
  (`--prefill-ref-python`), so the floor is D3's. At step 5 `offload_ctx` ran one `--model` for every arm (95aecc23
  later gave each arm its own), so the reference arm served the new build's shard under that lock in a748c69c's tree,
  not the old build: the floor is a748c69c's code at its lock's settings, which is the regression D3 guards. Follow-up
  for the tools: `tune --prefill-ref` could pass the reference lock's own build as its arm's `model`.
- Step 4's count (D3; records `local/evidence/edge_draft_vocab_*.json`, local): 1,335,296 emissions on 163 prompts
  plus 327,680 held out on 40, on the RTX 5090, the new build, as the lock serves (CUDA graphs, the hybrid drafter).
  Deviations: the new build has no lock and `draft-vocab` takes no `--class`, so it ran `--no-lock` with the RTX
  5090's `12.lock` engine table and kernel preferences as flags, plus `--host-memory` (the record's `lock` is null);
  `--span 512`, not 1024, because bar 5's exclusion left ≈ 760K tokens at 1024; the RTX 5090's p_top run drafts with
  `drafters.mtp` at fixed k = 2 (the hybrid's lookup rows have no head to wrap), the setting D4's break-even is stated
  for. The excluded spans are `offload_ctx plan --corpus qwen4` at its defaults (1K/4K/32K, spans 0–2), so bar 5 (a)
  and the tune's A/B run at those defaults.
- Step 4's result: N = 18,437 at `vocab_min` 1. The 99.9 % count is the same set (the 4,181 singletons hold 0.31 % of
  emissions; `vocab_min` 2 keeps 99.69 %), so the offload cards' tune tries one subset. Held-out coverage 0.948 against
  a Good–Turing missing mass of 0.0031: the held-out prompts are whole documents and differ from the counted ones, so
  up to 5.2 % of held-out target tokens are outside the set (a draft reject each). Bar 5 (a)/(b) is the test; if it
  fails, a larger and more diverse count is tried before the subset is dropped (coordinator, 2026-12-15). D4's p_top
  (RTX 5090 208K tokens, RTX A5000 104K, MTP k = 2, eager): 63–66 % of reached drafts have p_top ≥ 0.9 and are accepted
  96–98 %; no depth-1 bucket is under the ≈ 12 % break-even, and at depth 2 only 0.0–0.1 (8.6 %, 9.8 %; 0.2–0.3 % of
  drafts), so a real skip would gain almost nothing.
- The design does not name bar 5 (b)'s code corpus span. It is drawn from two pools held out of every count: the
  code files at a748c69c with sha256(path) % 5 == 0 (150 files), and one whole public repo (LMCache). The repo's
  cross-repo coverage is the code number that is judged (coordinator, 2026-12-15).
- Steps 4b and 4c (coordinator, 2026-12-15), because step 4's file failed bar 5 (a). On the RTX 5090's A/B spans, its
  tokens per pass against the full head's were 0.958 / 0.922 / 0.976 at 1K / 4K / 32K. Its output also differed from
  the full head's on 2 of 27 span-rounds (span 1024/1 at token 229 and span 4096/2 at token 129, the same in every
  round), so it is removed. Step 4's count was narrow: 163 prompts of ≈ 90K corpus tokens, with 8,192-token greedy
  outputs that loop ('0' alone is 5.3 % of its emissions, ' =' 2.7 %).
  - Step 4b's recount (file `caad4a7105a70a3e`; record `local/evidence/edge_draft_vocab_count2_rtx-5090.json`, local):
    3,433 prompts at 1,024 tokens, 2.81M emissions counted and 0.70M held out, on the RTX 5090 and the new build, with
    flags as step 4's. The sources are public and permissive, no source is over 20 % of emissions (the largest
    14.6 %), and the shares are 33.6 % natural text, 42.2 % code and 24.2 % tool calls:
    - natural text: D11 less bar 5 (a)'s spans; PG-19 test books (`bench/offload_ctx.py`'s pinned file, after
      `qwen4-long`'s first 2^21 tokens) as raw spans and chat tasks;
    - code: this repo at a748c69c, llama.cpp, vLLM, SGLang, FreeToken and ollama, as raw spans and chat code tasks
      (vendored and third-party paths skipped);
    - tool calls: `bench/edit_trace.py`'s request kinds over counted files, and an agent's next turn after shell,
      search or file results.

    The result: N = 51,671, held-out coverage 0.986 (natural text 0.977, code 0.990, tool calls 0.992). Code across
    repos is 0.981, on the whole repo held out (LMCache 32cbdcb, never counted). On the reserved file pool it is 0.993.
    Tokens per pass on bar 5 (a)'s spans were 0.991 / 0.988 / 0.991, a miss.
  - Step 4c's rank-union prior (file `62dfc2f64e37f005`, shipped): BPE ids run roughly in merge order, so the low ids
    are the tokenizer's frequent tokens.
    - Construction: the file is `caad4a71`'s ids and counts, plus every id below K that it did not count, at count 1
      (the tokenizer's 33 special ids are all ≥ 248,044, so none falls below K). The file records this as
      `"prior": {"rank_below": 72000, "ids_added": 33786, "base": "caad4a7105a70a3e", "note": ...}`, so its count-1 ids
      are the prior's, not observations. The drafter and the tools read only `vocab`, `ids` and `counts`. JSON is as
      `draft-vocab` writes it (sorted keys, no spaces), and the name is the sha256 of the bytes.
    - K was chosen on the count's held-out set (the counted prompts with index % 5 == 4), never on bar 5's spans: the
      smallest multiple of 1,000 with coverage ≥ 0.995, K = 72,000 (N = 85,457, held-out 0.99506), and K = 100,000 for
      safety (N = 106,255, 0.99760). Of `caad4a71`'s misses on bar 5 (a)'s full-head emissions, 71 % fall below
      72,000.
    - Result: the RTX 5090's one `tune --draft-ab-only` session (from the new build's 1.lock, 3 rounds, `offload_ctx`
      defaults) A/Bed all four files against the full head:

      | file | N | tokens per pass 1K / 4K / 32K | decode | equal outputs |
      |---|---|---|---|---|
      | `27e46ded` | 18,437 | 0.958 / 0.922 / 0.976 | 1.041 | 21 / 27 |
      | `caad4a71` | 51,671 | 0.991 / 0.988 / 0.991 | 1.063 | 27 / 27 |
      | `62dfc2f6` | 85,457 | 0.997 / 0.997 / 0.997 | 1.059 | 27 / 27 |
      | `f70196fa` | 106,255 | 1.000 / 1.000 / 0.997 | 1.051 | 27 / 27 |

      The prefill floor held in every arm (`62dfc2f6`: 1.003 / 1.003 / 1.001). Step 4c's rule (the smallest file
      with ≥ 0.995 at all three that gains decode) ships `62dfc2f6`, the only file in `vocab/`, so every card's tune
      A/Bs it alone.
    - Accepted deviation: that rule is the coordinator's, not D3's. D3's (`ab.choose`, the larger decode gain) adopted
      `caad4a71` in the same session, which misses bar 5 (a); D3's rule has no tokens-per-pass term, so a `vocab/`
      holding several files could pick one under the bar (§9, K3-k3).
    - The file was chosen on bar 5 (a)'s own spans: the A/B ran at `offload_ctx`'s defaults (spans 0–2), the spans
      step 4 excluded from the count. K was chosen out of sample; the file was not. So 5 (a) on the k = 2 cards is
      in-sample to the file choice, and `f70196fa`'s 1.000 / 1.000 / 0.997 is on the same spans (bar 5 (a) below).
  - Verification is greedy over the target's logits, so drafts change only how many tokens a verify pass carries. The
    differing outputs above are that width's numerics moving an argmax at a near-tie. Acceptance confirmed this at
    the logits; see the divergence entry below.
- **Divergence checks** (coordinator, 2026-12-15; RTX 5090, 3.lock, at acceptance):
  - **Speculation off against on.** On the `offload_ctx` spans 0–5 at 1K / 4K / 32K, plain greedy decoding's reply
    differs from **both** the full head's speculating reply and the subset's, on all 18 spans. The first difference
    comes at tokens 1–80 (median 6.5). The full head and the subset agree on 17 of 18.
  - So greedy output already depends on the verify width without the subset. This predates the milestone, and it is
    m04-spec's contract: speculation is bounded, not bitwise.
  - **Top-2 logit gaps.** The verify hook runs eagerly here, and its ids equal the served ones. At each first
    difference, the gap between the top two logits under each arm's verify width is:

    | divergence | position | gap, one arm / the other |
    |---|---|---|
    | full head against `27e46ded` | span 1024/1, token 229 | 0.041 / 0.040 (the pick flips) |
    | full head against `27e46ded` | span 4096/2, token 129 | 0.143 / 0.036 |
    | full head against `62dfc2f6` | span 4096/3, token 139 | 0.023 / 0.18 |
    | speculation off against on | three spans | 0.054, 0.075, 0.618 |

    Each vocabulary difference is a near-tie: one of its two arms' gaps is ≤ 0.04, the other ≤ 0.18. The
    speculation-off gaps were measured under the speculating arm's verify width only, and 0.618 is not a
    near-tie. The arms' logits differ because verify passes of other widths wrote the earlier KV.
- **Bar 5's "outputs equal per span" clause** (coordinator, 2026-12-15): kept as written. The differences below were
  not gap-measured; the evidence above shows speculation on and off differ without the subset.
  - 5 (a): met, 27 of 27 span-rounds on every card's tune A/B.
  - 5 (b) on the RTX 5090: **missed on 8 of 214 spans** (3.7 %), over all three held-out pools. Tokens per pass
    passes at 0.9969; on the RTX 4090/5080's 58-span set, it is 0.9971 with outputs equal on 58 of 58.
  - 5 (c) on the RTX 5090: **missed on 1 of 24 requests**. Tokens per pass passes at 0.9989.
  - On the 8 spans of 5 (b): both arms are deterministic, and plain greedy equals the subset on 1, follows the full
    head further on 2, and parts from both on 5.
- Follow-up for future bars: per-span output equality across verify widths is not a test of drafting correctness; it
  measures numerics. A drafting change is judged by tokens per pass and the bounded judge (m04-spec's contract).
- Bar 5 (a) is recorded as **missed on the RTX 4090 (2.lock) and the RTX 5080, each at its adopted k = 3**
  (coordinator, 2026-12-15). On bar 5 (a)'s 3-span set, both k = 3 cards miss and both k = 2 cards pass (RTX 5090
  0.9968, RTX 3090 0.9991); that set also chose the file (step 4c), so the passes are in-sample to that choice.

  | card (k) | tokens per pass 1K / 4K / 32K | decode with the subset | equal outputs | expert slots |
  |---|---|---|---|---|
  | RTX 4090 (3) | 0.9942 / 1.0035 / **0.9862** (1K also under) | 1.088 (≥ 1.06 at 32K) | 27 / 27 | 130 fewer |
  | RTX 5080 (3) | 0.9967 / 1.0000 / **0.9910** | 1.079 (1.054 at 32K) | 27 / 27 | 146 fewer |

  Acceptance's wider spans (bar 1b's K3 rows, the subset against the full head, as served):

  | card (k) | spans | tokens per pass 1K / 4K / 32K |
  |---|---|---|
  | RTX 5090 (2) | 0–5 | 0.9942 / **0.9921** / 0.9985 (1K also under 0.995) |
  | RTX 3090 (2) | 0–7 | 1.0000 / 1.0000 / 1.0000 |
  | RTX 5080 (3) | 0–7 | 0.9954 / 1.0000 / **0.9926** |
  | RTX 4090 (3), 2.lock | 0–7 | **0.9862** / 0.9943 / **0.9774** |

  On the RTX 5090 the shortfall is two spans, 1024/3 at 0.970 and 4096/3 at 0.967, the only spans measured that lie
  wholly out of the count's sample (inside the excluded span 32768/2); 4096/3 is also its one span with unequal
  outputs. Spans 3–5 are otherwise 58–93 % counted text, and spans 0–2 alone in that session give 0.9971 / 0.9971 /
  0.9970. So out of sample the RTX 5090 at k = 2 falls short too, on two spans, and a k = 3 / k = 2 pattern is not
  shown. Our reading, not measured: at k = 3 the third draft rides on two earlier drafts, so an out-of-set token ends
  a longer chain and costs more of each pass.

  The RTX 5080's adoption stands: decode gains in every round and context net of the subset head's arena, outputs are
  equal, and prefill holds against the reference lock (bar 3b at acceptance below). The RTX 4090's subset was
  withdrawn at acceptance (the next entry). The bar is kept as written: changing it per (card, k) after the result
  would move it, and re-tuning the vocabulary at k = 2 would give up k = 3's measured decode gain. The fix is bundle
  B's (§9, "K3-k3"). A larger file, `f70196fa` (N = 106,255), gave 1.000 / 1.000 / 0.997 on the RTX 5090 at k = 2, on
  the selection spans.
- **The RTX 4090's subset, overturned at acceptance** (coordinator, 2026-12-15). The tune adopted it on the A/B's
  3-span prefill guard (spans 0–2: 1.074 of the reference lock), where only span 2 was slow. On acceptance's 8 spans,
  2.lock's 1K MTP prefill was 0.877 of the reference lock's (bar 3b, under 0.97 in every round; 4K 0.979, 32K 0.983),
  and the subset caused it: with the subset off (k = 3 alone) 1K prefill is 0.976 of the reference, and the subset's
  own cost is 0.899 at 1K (1.000 / 0.998 at 4K / 32K), with outputs, routed experts and expert hits identical. The RTX
  5080's subset costs no prefill (0.999 / 1.001 / 1.001). The RTX 4090 therefore ships lock 3: 2.lock's engine
  settings at k = 3 without the subset, written with those settings as flags (`tune --from` and `--draft-options`
  cannot unset a planned option; follow-up for the tools), its step cost re-measured, L2 passing as locks 1 and 2,
  and `propagate --verify` identical over 3 runs. Lock 3 is the card's newest, so bar 5 no longer applies to it, and
  2.lock is history.
  - 2.lock's 1K MTP prefill per span (tok/s, acceptance's round 2; L under 4,250, H above; the starting evidence of
    bundle B's bimodality item, §9):

    | arm | expert slots | slow spans | spans 0–7 |
    |---|---|---|---|
    | today's lock (8.lock) | 17,066 | 2 / 8 | 4511H 4694H 3733L 4126L 4591H 4649H 4645H 4625H |
    | the reference (6.lock, 33,792) | 17,076 | 3 / 8 | 4548H 4763H 3772L 4190L 4655H 4711H 4713H 4231L |
    | 2.lock, subset off (k = 3 alone) | 16,932 | 2 / 8 | 4615H 3651L 4419H 4468H 4469H 4494H 3969L 4465H |
    | 2.lock on the old shard (K1 alone) | 16,792 | 4 / 8 | 4527H 3936L 4311H 4374H 3939L 4241L 4424H 3596L |
    | 2.lock | 16,792 | 6 / 8 | 4526H 3922L 3943L 4191L 4028L 4420H 3910L 4006L |

    The levels cluster at about 3.6–3.7K, 3.9–4.0K, 4.1–4.25K, 4.3–4.5K and 4.6–4.8K tok/s, not two modes. Fewer
    slots loosely means more slow spans but does not decide them: 2.lock and its old-shard arm have equal slots and
    differ in which spans are slow, and on span 2 2.lock is slow (3,943) where k = 3 alone is not (4,419) at equal
    routed experts, hit rate (0.997 / 0.998) and least free memory. The drop is deterministic per (config, span), and
    only the RTX 4090 shows it.
- The tune records a new lock's snapshot at its predecessor's stored state-pool bytes (same class), so traces stay
  comparable across a history. It does not re-measure them, or check headroom, when an adoption grows an arena: the
  MTP arena grew 312 → 328 slots on the RTX 4090, and the subset head took arena space on every adopting card.
  - Measured headroom, served start and under `--verify` at the stored pools: RTX 5090 1.92 / 1.39 GiB (1.93 served
    at acceptance), RTX 4090 (2.lock) 0.78 / 1.37 GiB and (3.lock) 0.78 / 1.52 GiB, RTX 5080 0.55 / 0.85 GiB; RTX 3090
    0.78 GiB served (pools 19.33 against the stored 19.461 GiB; under `--verify` not measured). On the RTX 4090, 5080
    and 3090 the engine child was the only CUDA process of a served start: the serving parent holds no CUDA context.
  - A served start sizes its own pools (free − peak − slack) and never reads the stored bytes, so the users' risk is
    the engine's own sizing.
  - Follow-up for the tools: re-measure the pools, or assert headroom, when an adoption changes an arena.
- The A/B reads expert slots from `offload_ctx`'s per-run worker logs, because its record cuts lines at 240
  characters; follow-up for bench: record each arm's slots in its rows, and let the tools read the row.
- D2's `check_locks` test lives in `tools/tests/test_propagate.py`.
- The RTX 5090's 2.lock pins `mtp.vocab` `27e46ded`, removed by 46067af7, so `--from` or an explicit path to that lock
  fails at the drafter's build. Serving reads only a history's newest lock (3.lock), and `check_locks --release`
  checks only those.
- The tiny Qwen4 has no GPU path (no gated-delta kernel at its head size), so bar 6's GPU half is the glue and N-row
  head tests at real shapes; end-to-end subset drafting on a GPU is run with the real model (step 4 and acceptance), as
  are the real-model `draft-vocab` count on two cards and the tune's A/B end to end.
- **Acceptance (step 6, 2026-12-15).** Local records: `local/evidence/edge_accept_{rtx-5090,rtx-4090_rtx-5080,
  rtx-3090_rtx-a5000}.md` and `edge_accept_suite.json`.
  - Setup: the head at f8222385 (bench and a tools test then moved to 95aecc23, no unit or lock), against today's locks
    at 4459d329 and the 33,792-token reference locks at a748c69c, each arm in its own tree and venv, as served from its
    lock (`--auto`). Locks: RTX 5090 3.lock (k = 2 with the hybrid, the subset), RTX 5080 2.lock (k = 3, the subset),
    RTX 3090 2.lock (k = 2, the subset), RTX 4090 2.lock (k = 3, the subset; superseded, above) and 3.lock (k = 3).
    Statistics as §1: ABBA, 3 rounds, `--corpus qwen4`, spans 0–5 on the RTX 5090 and 0–7 elsewhere, clocks screened
    before and after; no median fell within 0.003 of a bar. The reference arm ran the old build under its own lock,
    except on the RTX 5090 (the new shard, as the tune's floor). The harness was the head's `bench/offload_ctx.py` with
    a per-arm `model`, drafts offered per pass and the imported file recorded (local diffs; their function is a subset
    of 95aecc23's), and the tree's at 95aecc23 for bar 5 (b) on the RTX 3090 and 5090 and for the RTX 4090's 3.lock.
  - Bars 1, 1b, 3a and 3b, medians of 3 rounds at 1K / 4K / 32K:

    | card | 1: decode, new / today's lock (≥ 1.03) | 1b: K1 alone | 1b: K3 alone | 3b: prefill, new / reference (≥ 0.97) |
    |---|---|---|---|---|
    | RTX 5090 | 1.123 / 1.045 / 1.104 | 1.062 / 0.997 / 1.048 | 1.066 / 1.063 / 1.054 | 1.005 / 1.008 / 1.014 |
    | RTX 5080 | 1.106 / 1.128 / 1.136 | 1.116 / 1.141 / 1.125 | 1.075 / 1.072 / 1.061 | 0.979 / 0.987 / 0.995 |
    | RTX 3090 | 1.056 / 1.082 / 1.134 | 0.998 / 1.025 / 1.078 | 1.064 / 1.065 / 1.057 | 0.974 / 0.987 / 1.000 |
    | RTX 4090, 2.lock | 1.120 / 1.231 / 1.240 | 1.085 / 1.196 / 1.206 | 1.082 / 1.083 / 1.079 | **0.877** / 0.979 / 0.983 |
    | RTX 4090, 3.lock | 1.035 / 1.138 / 1.148 | 1.092 / 1.204 / 1.212 | (no subset) | 0.981 / 0.979 / 0.985 |

    Every ratio is §1's statistic: an arm's round value is the median over its spans, a ratio is the two arms' round
    values, and the verdict is the median of the 3 rounds' ratios. The RTX 5090's figures were first given as the median
    of per-span ratios (1.087 / 1.098 / 1.099 for bar 1, 1.006 / 1.010 / 1.014 for bar 3b) and are restated here from
    the same rows; no verdict changes. D11's per-span reading puts the RTX 5080's 1K prefill at 0.969, 0.001 under its
    bar (rounds 0.965 / 0.969 / 0.975, two of three under): a miss under that reading, which is not this milestone's
    statistic. K1 alone is the new shard against the old at the new lock's config; K3 alone the subset on against off.
    Against the predicted "as the spike", K1 alone is not faster at the RTX 5090's 4K (0.997) or the RTX 3090's 1K
    (0.998) (bar 1b is reported, not gated). Bar 3a's acceptance 4 cells are bar 1's ratios (≥ 0.98): met everywhere.
    The RTX 3090's 1K prefill is 0.0039 above its bar. The RTX 4090's 3.lock, measured in its own session (the same arms
    less K3), meets bars 1, 3a and 3b: 1K decode 0.005 above its bar (rounds 1.034 / 1.035 / 1.035), 1K prefill 0.981
    with one round at 0.968; its 1K prefill levels match 2.lock's subset-off arm span for span (the same config), 2 of 8
    spans slow in rounds 1–2. Absolute MTP decode at 1K / 4K / 32K, the median of the 3 rounds, tok/s: RTX 5090 402 /
    420 / 406, RTX 4090 (3.lock) 217 / 261 / 236, RTX 5080 240 / 239 / 235, RTX 3090 204 / 233 / 231.
  - Bar 3a, acceptance 3's MTP decode row (RTX 5090 against Strata S-long, 32K-primed shared prefix, 8 tails; its own
    protocol's statistic, the median of per-tail ratios): r32 1.005, so the bar is 0.95; 64K 1.137, 128K 1.152, 253,952
    tokens 1.099. Met.
  - Bar 2: met on all four cards in step 5 (both builds' recordings tensor-equal at one config; each lock 1's
    `[engine]` and `[sites]` equal today's lock's).
  - Bar 4: 0.165 ms a draft against 0.133 (predicted 0.167), on the named plan at fixed k = 2, `drafters.mtp` alone so
    that 2.000 drafts are offered a pass in both arms; tokens per pass equal, outputs equal on 8 of 8. Met.
  - Bar 5 (b), tokens per pass, subset ÷ full head (≥ 0.99): RTX 5090 0.9969 over 214 spans (LMCache 0.9952, the
    reserved files 0.9992, the hard set's code items 0.9975), 0.9971 over the RTX 4090/5080's 58; RTX 5080 0.9960
    over 58 (0.9935 / 1.0000 / 0.9939); RTX 3090 0.9983 over its own 62 (0.9964 / 0.9996 / 0.9985), outputs 62 of
    62. Met; the outputs clause is above. Bar 5 (c) (RTX 5090): 0.9989. Met.
  - Bars 7–9 (RTX A5000) and 11 (RTX 3090): met as predicted. 7: the hub id and the local path start lockless with no
    failed load first, context 32,768, offloading logged; 7 (b) under a host-memory limit below the expert bytes is
    refused once with kind "memory" and the spill entry serves, no OOM kill; lockless 1K decode 100.1 tok/s, 0.564
    of the RTX 3090's lock on the same card. 8: one load of the stale lock, then its lockless fallback serves. 9: a
    real CUDA OOM at load is one load and exits in 74 s. 11: a 134-byte `TMPDIR` and `--max-seqs 4` each start and
    serve.
  - Bar 12 (reported), the RTX 5080 at `--max-model-len 262144` against its lock as served (131,072): prefill 0.975 /
    1.000 / 1.001 and decode 0.994 / 0.994 / 0.990 off; prefill 0.961 / 0.999 / 1.001 and decode 0.989 / 0.981 / 0.983
    with MTP. It starts with no clamp and 557 MiB free, and serves a 253,952-token request: 40.3 s to the first token,
    decode 170.5 tok/s. The RTX 4090 (3.lock; spans 0–5, clocks steady after): prefill **0.877** / 0.993 / 1.001 and
    decode 0.997 / 0.993 / 0.993 off; prefill **0.904** / 0.995 / 1.003 and decode 0.992 / 0.992 / 0.986 with MTP, both
    1K cells under the ≈ 0.95 predicted. The 1K drop shows in the card's per-span 1K prefill levels (above): 262,144
    leaves about 370 fewer expert slots, and with MTP 5 of the 6 spans run slow against 1 of 6 at 131,072. It starts
    with no clamp (the pools hold 262,144 tokens) and 770 MiB free, and serves a 253,952-token request: 30.9 s to the
    first token, decode 170.3 tok/s, 242 MiB free after it.
  - Bar 10, start time (RTX 5090, the bare repo id, 3.lock, after `holon prebuild`, an empty Triton cache, the shards
    pre-read to residency 1.000; coordinator, 2026-12-15): **met under its pre-defined protocol, narrowly and not
    robustly**: the median of the 3 planned starts (181.4 / 148.5 / 142.6 s) is 148.5 s against ≤ 150 s, where the
    earlier "missed" was a prediction (≈ 225–265 s); but a fourth start took 162.6 s, which would put a 4-start median
    at 155.5 s, over the bar, and the three starts without a rebuild range from 142.6 to 162.6 s. The fourth start was
    not planned: it was added once the first was found to have paid ≈ 28 s of FlashInfer rebuilding two JIT modules
    (below), as a start clean of that rebuild after the head's own prebuild. A start (148.5 s): launch to the engine's
    interpreter 11.7 s, to the end of loading the weights 23.7 s, the profile step 49.2 s, warm-up 39.7 s; 155 Triton
    compiles of 148 s summed over threads, 106 s of them QSA's. A warm start (full warm-up, the marker written) 59.8 s;
    a cached one 46.3 s, of which D9 (iv)'s replayed warm-up is 2.4 s against the full 17.4 s. Peak host RSS 24.9 GiB. A
    cold page cache (reported, not gated) was not measured: step 6's runs on the RTX 5090 did not include it.
  - Bar 10, P0 against `main` (reported; both trees serving the old build's 12.lock, which the head serves unverified,
    the accepted deviation; the start-path code is what differs): an empty cache, pre-read, 235.5 s on `main` against
    150.0 s on the head (means of two), **85 s sooner**, 72 s of it in the profile step (P0's select warm, predicted
    ≤ 84 s) and ≈ 11 s before the engine's interpreter runs; cached, medians 57.3 against 49.0 s.
  - The "≈ 40 s cached-profile gap" of step 3's A/B: FlashInfer's JIT cache is one per user and its build files name
    the venv that built them, so the first start after switching venvs rebuilds `rope` (≈ 20 s) and `silu_and_mul`
    (≈ 3 s) inside the profile step, in either tree. Step 3's A/B and this pairing alternate venvs; the figures above
    use starts that did not switch. One install does not pay it (`holon prebuild` builds both modules).
  - Bar 10, no load while serving: on the RTX 5090 (3.lock; 1K twice, 3K, 8K, 33K, a shared-prefix pair, two
    concurrent requests, 128K and 253,952 tokens) and the RTX 3090 (2.lock; the same without the two longest), **no
    request loads a module** after a full start or a cached one. The cached start's replayed warm-up is 4.1 s against
    the full 28.4 s on the RTX 3090. The RTX 3090's first start (in process, an empty cache) is ready at 298 s.
  - As served on the RTX 5090: `holon serve unsloth/Qwen4-35B-A3B-GGUF` starts from 3.lock in 64 s (cached) and
    serves; pools 5.21 GiB (stored 5.357), 1.93 GiB free after the start.
  - As served on the RTX 4090: `holon serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` starts from 3.lock in 101 s (cached)
    and answers "Paris"; pools 17.84 GiB (stored 17.14), 0.78 GiB free after the start, 1.52 GiB at least under
    `--verify` (identical again), the engine child the only CUDA process.
  - Bar 13: the suite ratio 0.9982 over 2,045 shared ids (4 ABAB rounds, at 7c9b94cc); the branch's 44 new tests take
    13.27 s. Later commits add one test id (under a second) and extend two existing tests. Core 5,861 lines, ABI 1.13
    (additive); `run_all.sh` and `check_locks --release` green. Met.
