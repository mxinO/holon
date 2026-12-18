# v1 — Decode path: Qwen4-35B-A3B's short-prompt verify pass made cheaper, bitwise, on the 24 GB cards

Status: **closed, bars not met (rev 7, 2026-12-18).** No part of D1 ships. The closing head is main plus two
correctness fixes in kernels.ggml_cuda found during the build: the experts' prepared q8_1 input in a buffer of
their own, and the experts' native FP4 f32 copy in a buffer of their own. Each has a test that fails on main. Decode
speed is main's, so bar 1 is not met. The best set the build left, the small sparse grid alone, is worth ≈ 0.9% of a
verify pass. That cannot reach bar 1's floors (1.02 on the RTX 4090, 1.04 on the RTX 3090 with MTP); closing on it is a
value judgement against bar 1, not a rule fitted to the data. D5 closes negative. Bar 7 puts option 4's two
variants on opposite sides of 5% (the soft stop ×1.045, its interval straddling; the exact stop ×1.074), so both go
to the owner with their core lines. §10 "As built — S2" says why D1 missed, §11 holds the record, and §9 lists the
next steps with measured sizes. §1–§9 below are the design as approved, kept as the
record, with as-built notes where a part was dropped.

Rev 3d was panel-clean and approved (2026-12-18): all three reviewers reported nothing remaining after round 5; the
coordinator approved the design, confirmed bars 1's and 2's floors and bar 7's reading, and accepted the deferrals.
The challenge panel's three reviewers cover correctness against the code (A), architecture and generality (B), and
numerics, performance, memory and testability (C).
- Rev 1 went to the panel.
- Rev 2 merged round 1 (15 majors, 21 minors; §10). D2 shrinks to the rewind beside the drafter: the batched
  prologue breaks the core's line cap and needs an API change (B-M4), and the head's fused glue crosses injected units
  (B-M5). D3 (2) becomes hoisted loads (C-m1). With them, §6.2's RTX 4090 prediction falls below Strata at 1K with
  MTP; the lever left for it is option 4 (D4).
- Rev 3 merges round 2 (1 major, 13 minors; §10): `policy` writes `miss_slots` (A2-M1); the shared-module guard moves
  into the drafter's declaration (core 5,899, B2-m1); floors re-placed from C's odds; bar 7's prediction is the pinned
  variant's.
- Rev 3b merges round 3 (B nothing remaining; A 0 majors / 1 minor; C 1 major / 2 minors; §10): every output of the
  resolve's two members is allocated on main before the fork, and `cpu` is written by `slots` (C3-M1, A3-m1); a
  capture-time lifetime check and a fused-use counter (C3-m1, m2).
- Rev 3c merges the round-4 delta check (B and C nothing remaining; A 1 major): gate_up, the writer, stamps the q8_1
  handle (A4-M1); the members' contract states the zero plan and who allocates; side-read inputs join the lifetime list.
- Rev 4 (as built, 2026-12-18, S4): D3 (1), the fold, is infeasible bitwise and dropped (§4 D3, §10 "As built");
  bar 1's RTX 3090 MTP floor moves to 1.04 (coordinator); the fold goes to the width-invariance follow-up (§9).
- Rev 5 (as built, 2026-12-18, S3): D2, the rewind beside the drafter, is bitwise but saves 0.010–0.029 ms a pass,
  under its 0.03 ms line; the coordinator dropped it (§4 D2, §10 "As built — S3"). Its branch is kept, unmerged, for
  option 4's tail or the width-invariance follow-up (§9). §6.2 is re-issued without it; **the floors are frozen**.
- Rev 6 (as built, 2026-12-18, S4): D3 (2), the hoisted loads, is bitwise but does not reach the critical path (kernel
  time −0.028 ms a pass, the verify graph's median span unchanged); the coordinator closed D3 (§4 D3, §10 "As built —
  S4 (2)"). **Bundle C is now D1 (S1 + S2) plus step 0 / D5.** §6.2 is re-issued with D1 alone; floors stay frozen.
  S1 ships only if its overlap adds ≥ 0.02 ms a pass on the critical path on top of S2 (§4 D1 (a)).
- Rev 3d takes round 5's nits (all three: nothing remaining): gate_up returns one value, the handle or `h`, as
  `route_prepare` does; the mixed-limit plant is sm_86's and NaN-poisons its buffer; "0 fallbacks" means widths where
  both instances are mmvq.
- Rev 7 (as built, 2026-12-18, S2 and the close): S2's stop rule fired. D1 as built saved 0.16–0.20 ms a pass on the
  A5000 (read with the store far from the GPU; ≈ 0.20 near, still under the 0.24 ms line). The coordinator removed (c),
  and S1's fork went with it. Then the expert store's host memory placement turned out to split the A5000's readings
  in two (§9 item 1). Measured again with the store near the GPU, the final set was chosen from one matrix by a rule
  fixed beforehand (§4 D1). Every set holding the split or the fork failed on the RTX 5080's Flash-Next, which left the
  sparse grid alone. The coordinator closed the bundle on correctness fixes only (§10 "As built — S2", "The close").

§1–§9 hold the design and its predictions, fixed before any bar is measured. §10 is the review log and §11 the record.
Spike records stay local until a section cites them; they then go to `docs/dev/spikes/` (scripts, with a README) and
`docs/dev/evidence/` (records) under the names used here.

**Scope** (coordinator, 2026-12-18). Bundle C of the plan to beat the leading consumer-GPU engine (Strata, the
yardstick, studied and not copied) with Holon's own methods: short-prompt (1K–32K) batch-1 decode of Qwen4-35B-A3B
UD-Q4_K_XL on the 24 GB offload cards (RTX 4090, RTX 3090), with the RTX 5080 and RTX 5090 checked for regressions.
- **Built:** D1 (the MoE critical path), D2 (the rewind beside the drafter) and D3 (hyper-connection verify kernels).
  All three were found bitwise and dropped as built (§10): D2 and D3 because they did not reach the critical path, D1's
  parts by its stop rule and the final matrix. Every branch and patch is kept for later work (§9). **Shipped** (rev 7):
  the two kernels.ggml_cuda correctness fixes (status line).
- **In parallel:** D4, the step 0 of a device-chosen verify width (the draft head's calibration; a CUDA-graph SWITCH
  spike). That width policy is designed only if step 0 shows ≥ 5% on the RTX 4090 (bar 7's reading, for the
  coordinator to confirm); its core lines then go to the owner. Fallback: D5, a fixed k by context length.
- **Docs:** D6 corrects the "structural" explanation of the 24 GB cards' decode gap in `docs/plan.md`, the README and
  (the rewind's order docs went with D2).
- **Not here:** a larger or per-k draft vocabulary (the next bundle, K3-k3); width-invariant verify kernels (an owner
  follow-up, §9); the sub-step prologue batched and the MTP head's glue fused (deferred, §9); any expert computed on the
  CPU (§2.2).

## 1. Goal and acceptance (bars, statistics and predicted verdicts fixed here, before measuring)

**The trees and locks compared.**
- **main:** `9b1daeee` and each card's newest Qwen4-35B-A3B lock at build `@b0d5080f9d920c25`:
  - RTX 3090 `4.lock`: `spec.k` 2, the 85,457-row draft vocabulary (`mtp.vocab`), `moe.split` on, 262,144;
  - RTX 4090 `5.lock`: `spec.k` 3, the full-vocabulary draft head, `moe.split` on, 262,144;
  - RTX 5080 `5.lock`: `spec.k` 3, the draft vocabulary, `moe.split` on, `aux.*=0.75`, `moe.lend_peak` on, 262,144;
  - RTX 5090 `6.lock`: resident, `drafters.hybrid` with `std.spec.cost_k` (`max_draft_tokens` 6), `hc.verify` tc.
- **new:** the bundle's head and the same locks propagated to it. Every bar runs on the propagated locks (bar 4 (a):
  byte-identical traces, so no option changes). A D5-retuned lock, if any, is measured separately (D5).
- **Strata as served:** `209be8e61`, the card's build, at bundle A's served settings (131,072, `--kv-resident` 32,768),
  `--spec 3 --spec-min-p 0.5`, its suffix drafter and its 106,299-row draft vocabulary, CPU misses on (phase 0's Sd).
  Drafting off: `--spec 2 --suffix-draft 0`, no `--mtp` (phase 0's S0).

Each arm runs as served (`--auto`), in its own frozen worktree and venv, importing its own tree.

**Statistics.**
- **Protocol.** `bench/offload_ctx.py` (Strata through its worker, as in bundle B's bar 10), ABBA rounds in one
  session, clocks screened before and after. `--corpus qwen4`, contexts 1,024 / 4,096 / 32,768, spans 0–7, 256
  generated tokens.
- **Values.** An arm's round value is the median over its spans of tokens per second (decode) or TTFT (prefill). A ratio
  is the two arms' round values. The verdict is the median of 3 rounds' ratios.
- **Noisy cells** (bundle B's rule, carried over): a cell whose measured round sd exceeds 1% runs 9 rounds, the median
  of 9 deciding. That covers the RTX 5080's 4K and 32K prefill (bundle B: 1.69 / 1.67% max). The RTX 4090's 1K prefill
  keeps bundle B's paired statistic (spans 0–11: a prefill of spans 12–15 repeats spans 1–4's, the median over spans of
  each span's paired ratio, its slow-span escalation) unless its measured sd at main is ≤ 1%.
- **Cells against Strata with MTP** (bar 2). Strata's MTP arm varies from run to run (its suffix drafter and adaptive
  state: phase 0's span 32768/0 drew 2.75 then 2.23 tokens a pass; the README's RTX 4090 ranges are 3–5.5% wide). These
  cells use spans 0–15 and 6 rounds (spans 12–15 of `--corpus qwen4` are spans 1–4's prompts shifted by one token, S5's
  finding, but their generated text diverges at once: 2–38 of 255 tokens match, so their decode is not duplicated), and
  the verdict is pooled: the ratio of the two arms' medians over all spans ×
  rounds. Off cells use the default statistic.
- **Near the floor.** A median within 0.003 of a floor runs 3 more rounds, and the median of 6 decides (9 → 12 for
  noisy cells; a pooled cell 6 → 9 rounds). Within 0.003 after that, the cell is escalated, not rerun. An escalated cell
  enters a geometric mean at its measured value.
- **Screens and cards** (bundle A's rule, unchanged): a screen passes if steady (p10 ≥ 0.9 × p50) and the slowdown share
  is < 0.1 (the power-cap share is not part of it); a failed screen voids the timed runs since the last good one; bundle
  A's rule 2 exception holds as bundle B read it. The RTX 3090 runs at its power cap: its ratios hold for that regime,
  and a concurrency gain (D1 (a)) may be partly lost to lower clocks there.
- **Equal outputs, checked in every session:** each bar-1 cell compares the generated tokens span by span, new against
  main (`offload_ctx`'s compare). Any difference fails bar 4 (a).
- **Measured noise** (bundle B's sessions, Holon against Holon, round sd of decode ratios): 0.03–0.45%. Holon against
  Strata: ≈ 0.5% off, ≈ 2–4% with MTP (phase 0, the README).

| # | Bar | Predicted |
|---|---|---|
| 1 | **Faster than main, as served.** new / main decode at 1K / 4K / 32K, MTP as shipped and drafting off (`--max-draft-tokens 0`). RTX 4090: each MTP and each off cell ≥ **1.02**. RTX 3090: each MTP cell ≥ **1.04** (coordinator, 2026-12-18 05:55Z: D3 (1) infeasible, §10), each off cell ≥ **1.05**. RTX 5080 and 5090: each cell ≥ **0.99** (no regression), gains reported. A cell below its predicted low end is reported with the S1–S4 attribution (each step's A/B). Odds (C): P(false fail) 0.000 at the low ends | §6.2. Rev 6 (D1 alone): RTX 4090 MTP **1.043** (1.028–1.059), off **1.07** (1.045–1.10); RTX 3090 MTP **1.065** (1.049–1.080), off **1.09** (1.07–1.11); RTX 5080 MTP 1.02–1.06, off 1.03–1.08; RTX 5090 MTP 1.016 (1.01–1.02), off 1.01–1.03. 32K a point below 1K on every card |
| 2 | **Against Strata as served** (gated), RTX 4090 and 3090: Holon new / Strata, decode at 1K / 4K / 32K, MTP as shipped against Sd (the pooled statistic) and drafting off against S0. main runs as a third arm in the same sessions (today's ratio, measured). Floors, **for the coordinator to confirm before measuring:** RTX 4090 each cell ≥ **0.88**, the geometric mean of its six cells ≥ **0.96**; RTX 3090 each cell ≥ **0.95**, its geometric mean ≥ **0.99**. Odds (C, `panel/C/odds2.py`, pooled sd ≈ 1.4%): P(false fail) 0.000 at the mid predictions; at the low ends 0.013 (RTX 4090 cells), 0.02 (its geomean), 0.000 (RTX 3090). The odds assume the pooled sd ≈ 1.4% that C's span model gives; if bar 2's first session measures ≥ 2%, the RTX 4090 cells' odds rise to ≈ 0.065 and the floors go back to the coordinator before the verdict. Tokens per pass, drafts per pass and hit rate reported per cell | §6.2. Rev 6: RTX 4090 MTP **0.923** / 0.943 / 0.961 (low ends 0.91 / 0.929 / 0.956), off 1.065 / 1.03 / 1.00; geomean **≈ 0.986** (0.968–1.01). **The RTX 4090 stays below Strata at 1K and 4K with MTP** unless option 4 lands (D4). RTX 3090 MTP 1.029 / 1.044 / 1.050, off 0.99 / 0.985 / 0.975 (Strata's CPU pool lifts its off decode ≈ 9%, §2.2); geomean **≈ 1.012** (0.997–1.03) |
| 2b | **The RTX 5090's per-pass gap** (reported): MTP decode at 1K / 4K, main and new against S-rec in one session; ms per verify pass = decode time over verify passes (the lock's widths vary: their histogram reported), tokens per pass | main's gap re-measured (the README's 5–6% predates `6.lock`); new closes 2–7% of the pass |
| 3 | **No regression elsewhere** (each ≥ **0.99**, new / main; statistics as above, the noisy-cell rule included): prefill TTFT at 1K / 4K / 32K, MTP as shipped, on all four cards; one 253,952-token request's TTFT and decode (MTP as shipped) on the RTX 4090 and 3090 (`--corpus qwen4-long`, span 0, 3 ABBA rounds); the shared-kernel checks of §8 | Prefill 1.000 (0.995–1.005): prompt steps keep their outputs and their paths' costs (§6.1). 253,952: TTFT 1.00, decode 1.02–1.05. Flash-Next ≥ 1.00 (D1 reaches its split offload verify); GLM and Qwen3-30B-A3B 1.00 (D1 (c), (d) only) |
| 4 | **Exact** (coordinator's ruling 1). (a) D1 keeps outputs bitwise equal to main's speculative decode at the same width: every propagated lock's snapshot trace is byte-identical (`holon_tools propagate`, 3 runs), so the locks advance and nothing is re-tuned; the pools and the store's lends/stages line are compared new against main per card so that any difference can be explained; bar 1's sessions show equal tokens span by span. (b) Speculation on against off stays within m04-spec's bounded contract (`holon_judge bounded`, Qwen4 on an A5000), with no new divergence class. (c) An L2 hand check (`holon_judge l2`) on the RTX 4090's and 3090's propagated locks. (d) Dev checks (§8): the existing offload-against-resident GPU test, extended, bitwise over a trace that it asserts contains misses, admissions and holds at T = 1 and T ≥ 2; §6.3's plants each fail their check | pass |
| 5 | **L0 and memcheck** for every changed kernel, on sm_86, sm_89 and sm_120, plus `compute-sanitizer` memcheck on the new shapes: the resolve's split members (`slots` and `miss_slots` both) against the single call and the oracle (lfu, lru), over call sequences with admissions, holds and lent ranges; NaN-poisoned scratch; the sparse mmvq path and the q8_1 epilogue against today's kernels for **every expert type the propagated locks use** (Qwen4's K-quants, Flash-Next's IQ2_XS / IQ3_S, GLM's IQ2_XXS, Qwen3-30B-A3B's Q4_K_M / MXFP4) at T = 1..16, the mmvq limit and limit + 1 included; the router's outputs and its q8_1 bytes (if D1 (d) lands) | pass |
| 6 | **Memory:** VRAM after start and graph capture, and the expert arena's slots, new against main on all four cards. Arena slots within **32 MiB**; the graph pool's growth reported | §7: ≤ 6 MiB of new static buffers; the graph pool ≈ unchanged (rev 5: D2's ≤ 12 MiB went with it) |
| 7 | **Step 0 (D4)** reported, with its decision. Measured: the draft head's calibration (κ, reliability tables per position at k = 4), c(w) on the RTX 4090 at the new head, the SWITCH spike's overhead and graph memory, and D5's gain by a direct A/B (k = 2 against k = 3 on the RTX 4090). Modelled with them: the gain of the pinned variant (D4) over the baseline max(new at the lock's k, D5), θ/φ fitted on tune's prompts and scored on the corpus spans. **The proposed reading** (for the coordinator): ≥ 5% on the geometric mean over 1K / 4K / 32K. An interval of κ that straddles 5% is escalated with the numbers | The pinned variant (soft stop) at κ = 2: ×1.009 / 1.022 / 1.037, geomean **×1.022 over the baseline** (κ = 1: ×1.055; κ = 4: ×0.998; `panel/C/gate_rev2.py`): **D5 predicted** unless κ ≲ 1.3. The exact stop (IF nodes, not pinned) at κ = 2: ×1.058. Where the two variants fall on opposite sides of 5%, both go to the coordinator with their core lines |
| 8 | **Docs:** `docs/plan.md`'s Qwen4 status (≈ line 746) and the README's 24 GB caveats say what this bundle found and built (§2.2) | pass |
| 9 | **Generality and size:** core gains only general mechanisms (`check_core_denylist`), each proven on a toy; core ends ≤ **5,900** lines; contracts additive (optional members and flags only; no new op version, no binding change); `core/abi.txt` regenerated; `run_all.sh` and `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against main after a cool-down; the ratio of the sums of per-test-id medians over the ids both arms run ≤ 1.01 (a call over 3× its id's median across all arms excluded as a stall); new test ids add ≤ 15 s to the default run | pass; core 5,884 (D2 dropped) |

**Owner-held bars:** none. The coordinator confirms bar 2's floors and bar 7's reading before measuring.

## 2. What we know (records)

### 2.1 Phase 0: where a verify pass goes (RTX 3090 measured; RTX 4090 from bar-10 runs, capture queued)

RTX 3090, `4.lock` (k = 2), 2 ABBA rounds, 6 spans a context, ratios only (the card ran power-capped):

| arm | 1K ms/pass | tok/pass | 32K ms/pass | tok/pass |
|---|---|---|---|---|
| Holon, drafting off | 7.18 | 1 | 7.55 | 1 |
| Holon, k = 1 | 8.78 | 1.69 | 9.40 | 1.81 |
| Holon, k = 2 (as served) | 10.23 | 2.07 | 10.97 | 2.37 |
| Strata off, CPU on / off | 6.52 / 7.10 | 1 | 6.82 / 7.34 | 1 |
| Strata as served (1.27 / 1.48 drafts a pass) | 8.77 | 1.87 | 9.84 | 2.15 |
| Strata as served, CPU off | 10.09 | 2.07 | 10.08 | 2.05 |

- Holon / Strata as served: 0.966 at 1K, 0.995 at 32K (the two rounds: 0.958 / 0.970 and 0.925 / 1.003).
- Holon pays 1.55–1.7 ms per verified row; Strata 2.0–2.2.
- At Strata's draft count Holon would take ≈ 9.17 ms at 1K: width and draft count are 1.06 ms of the gap, a residual
  0.40 ms.
- RTX 4090 (`5.lock`, k = 3, bar-10 runs): 11.11 ms a pass at 2.44 tokens against Strata's 7.87–8.16 at 2.00 (1.28
  drafts); drafting off 6.17 against S-rec's 6.14 ms a token (`784e3734`). About 25 of the 26–29 ms per 100 ms gap is
  width and draft count; the rest kernel time and misses.
- RTX 4090 phase-0 capture (`5.lock`, main, 2 rounds, spans 0–5; observations, not a new baseline: bar 2's main arm
  measures today's ratio): Holon / Strata as served 0.932 at 1K, 0.927 at 32K (Holon 2.545 / 2.783 tokens a pass);
  drafting off 0.989 / 0.944. Hit rate 0.993 / 0.990; the gather 27.9 µs a layer (RTX 3090: 11.6); the GPU waits on
  expert_io 177–291 µs a pass (RTX 3090: 114–153). Latency-bound kernels run at ×0.73–0.82 of the RTX 3090's
  (`k_resolve` 7.36 µs, router 6.45, quantize 1.22): D1's RTX 4090 saving at the top of §6.2's scaling, ≈ −0.50 ms
  (R1 not fired). At main, k = 3 beats k = 2 at 1K (+1.8%) and 32K (+5–8%).
- RTX 4090 c(w) at main (S5 part 2; `5.lock`'s drafter, overlap on; ms a pass at k drafts, a verify of k + 1 rows):

  | context | k = 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | 1K | 6.25 | 8.09 | 9.54 | 10.71 | 12.28 |
  | 4K | 6.38 | 8.20 | 9.52 | 10.72 | 12.12 |
  | 32K | 6.84 | 8.79 | 10.18 | 11.54 | 13.16 |

  Each draft beyond the first costs 1.2–1.6 ms a pass (the first, with its sub-step and the row, 1.8–1.95): K3-k3 and
  any width-gating proposal start from this table. D5's direct A/B at main (3 ABBA rounds, spans 0–7), k = 2 against
  k = 3: 0.992 / 0.942 / 0.967 at 1K / 4K / 32K (geomean 0.967); the A/B at the new head decides D5 (§4 D5's rule).

**The fixed MoE critical path** (nsys, RTX 3090, one steady pass; every MoE layer, every width): router 8.2 µs,
`k_resolve` 8.7 µs (one 512-thread CTA), an empty miss pass 8.2 µs (the vendored `mul_mat_vec_q_moe` dispatches its
whole grid and each block exits on a null slot), and its `y.add_` 1.5 µs: ≈ 26.6 µs × 40 = **1.06 ms a pass**. The
shared expert is already off the path (its own stream, `std/holon_std/ffn/units.py:100-123`).

**Per added verify row** (RTX 3090, T 2 → 3): the routed hits pass +0.6 ms (the new row's experts), HC +0.21, the
head +0.09, GDN +0.05, attention and dense +0.06, and one draft sub-step +0.48 (head 0.18, the MTP layer ≈ 0.19 with
its own MoE fixed path, ≈ 27 small glue kernels ≈ 0.075).

**The rewind and the drafter run in series** (`core/holon/core/executor.py:705-714`): the rewinders (GDN's replay,
63 MB of state read and written, ≈ 0.16 ms; the model's conv and id windows) then the drafter's front and sub-steps,
in one tail graph.

### 2.2 Misses are not the gap (the correction D6 makes)

- RTX 3090: hit rate 0.997 at 1K, 0.994 at 32K; the misses stall the GPU 0.15–0.25 ms of a 10.2–11.0 ms pass.
  Drafting off, ≤ 0.07 ms. Holon off decodes at parity with Strata's GPU-only arm (7.18 against 7.10 ms a token).
- RTX 4090 (estimated from bar-10 runs): the lock caches 81.7% of the trunk's experts (the RTX 3090's 89.5%; the full
  draft head and ≈ 1.5 GiB less free VRAM); the misses cost ≈ 0.4–0.7 ms a pass. The RTX 4090's capture (§2.1, taken
  later) measured the GPU waiting on expert I/O 0.18–0.29 ms a pass, under that estimate (rev 7).
- Strata's CPU pool mostly recovers its own PCIe path's cost: as served against its GPU-only arm, +2.5% (1K) and +7.2%
  (32K). Even with it, Strata's GPU waits 0.85 ms a pass on CPU experts (1K).
- A perfect miss path would lift Holon / Strata from 0.88 to ≈ 0.92 at 1K on the RTX 4090. An exact CPU expert path
  would take 3–5 weeks and is no faster per miss than the zero-copy fetch: dropped.

### 2.3 Speculation (phase 1, angle c)

- Holon's width is fixed per lock (k); `std.spec.cost_k` chooses narrow or wide one step late on the host (overlap
  depth 1: when the host picks step N's width it has not seen N's drafts).
- An oracle width is worth +13% (RTX 3090, 1K) to +29% (RTX 4090, 1K). A gate on the drafter's own calibrated
  confidence, decided on the device, is modelled at +5–9% (κ 2); host-side history at 0–5%.
- Adopting Strata's rule (each draft's p ≥ 0.5, at most 2) on Holon's costs: −0.6% to +3%. It suits Strata's 2.0–2.2
  ms rows; Holon's are cheaper, so its optimum drafts deeper.
- Holon records no draft probability (`plugins/holon_plugins/drafters/mtp/kernel.py:124-139` keeps the argmax only):
  κ is unmeasured. D4 measures it.

### 2.4 Speculative decode is bounded, not identical

Speculation on against off differs on 18 of 18 spans today (`docs/dev/v1-draft-start.md` ≈ 690–725): verify kernels at
T ≥ 2 take other reduction paths than T = 1 (routed experts, HC's `_mix_gemv` against `_down_sum` + `_mix_rows`, the
dense bf16 projection, the MTP projection, GDN's verify variant). m04-spec's contract is bounded. This bundle keeps it:
every output is bitwise main's at the same width (bar 4).

## 3. Prior art: Strata (studied, not copied; `local/refs/Strata` at 209be8e61, MIT)

- **Verify:** one graph per window size T, with per-layer doorbell and flag round trips to the host for its CPU
  experts; CPU misses take Q8_K activations, not q8_1, so they are not bitwise with its GPU path.
- **Width:** a per-draft rule on a synchronous host, p ≥ 0.5 and at most 2 drafts
  (St:engine/include/strata/spec/window_rule.hpp:57-63, St:engine/src/core/mtp.cpp:1997-2014).
- **Drafting** runs after the commit, in series (St:engine/src/program/generate.cpp:23793, 23868-23870).
- **Kernels:** grouped experts (EXP_MODE 8), multi-column MMVQ (B6). Neither beats Holon at equal T on the RTX 3090's
  trace (grouped 55.3 against 55.0 µs a layer at T ≈ 3; dense MMVQ already reads weights once for ≤ 8 columns).

What Holon does instead (Holon-native, each bitwise): take its fixed MoE costs off the critical path rather than
batch them (D1); hide the rewind behind the drafter, which Strata's serial host loop cannot (D2, dropped as built: §10);
cut HC's verify launches and re-reads (D3, dropped as built: §10); and, if step 0 supports it, choose the width on the
device from the card's own measured row cost and the drafter's calibrated confidence (D4), not from a fixed per-draft
threshold.

## 4. Decisions

### D1 — The MoE critical path (std.moe, std.tiered, kernels.expert_io, kernels.ggml_cuda; 0 core lines) — dropped as built

**Dropped** (coordinator, 2026-12-18; §10 "As built — S2" and "The close"). How each part went:
- (c), the q8_1 epilogue: removed at S2's stop rule. It cost 0.18–0.24 ms a pass (far from the GPU, with the fork on);
  near the GPU, with the fork off, it still cost 0.02–0.04 ms.
- (d), the router trim: measured at 0.73–0.93 µs a layer, under its 1 µs line, and not built.
- (b), the resolve split: failed the final matrix's rule 1 on the RTX 5080's Flash-Next (0.983 drafting off).
- S1's fork: failed the same rule on Flash-Next drafting off, without (b) too (0.9988 and 0.9995).
- (a)'s small sparse grid: passed rule 1 but saved ≈ 0.09–0.10 ms a pass alone (toggled build, §9 item 6's caveat).
  That is ≈ 0.9% of the verify graph's span, ≈ 0.7% of the wall-clock pass, and cannot carry bar 1.

The built code is kept on `mxinO/decode-path` (S1 merged; the design's rev 1–6 history), `mxinO/decode-s2` (the full
D1, toggles local only) and `mxinO/decode-keep` (the sparse grid and the split, the fork and (c) removed,
panel-reviewed) (§9). The design below is kept as the record. Its S1-era wording describes `mxinO/decode-path`: the
experts' own q8_1 buffer (F0) reaches main with this close (§10 "The close"); the lane-1 workspaces do not.

Applies to an offload store's **split calls with non-exclusive tiers** (`moe.split` on: passes of at most
`SPLIT_ROWS` = 16 tokens, `std/holon_std/moe/units.py:12`), the trunk's layers and the MTP layer's alike. Today, per
layer (`units.py:400-460`, `std/holon_std/tiered/resolver.py:100-130`):

```
main: router → k_resolve → hits pass (gate_up → q8_1 → down) → wait(side) → miss pass → y.add_
side (high priority):    ↘ gather (zero-copy fetch of the misses) ↗
```

After D1:

```
main: router → slots → hits pass (gate_up+q8_1 → down) ──────────────────────→ wait(side) → y.add_
side (high priority): ↘ policy → gather → miss pass (lane 1, sparse) → ────────↗
```

Exclusive tiers (`resolver.py:116-118, 160-173`: `landed` is `finish`, which gathers the SSD rounds on the main stream)
keep today's order: their miss pass would read SSD misses before they land (A-M2). The resolver's other modes
(`beside`, `rounds`, pipelined parts) are unchanged.

**(a) The miss pass on the side stream.**
- **A lane per call** (B-M1, A-M1). The ggml_cuda experts kernel keeps a decode-size call's id maps and q8_1
  activations in one engine-wide workspace per `in` (`plugins/holon_plugins/kernels/ggml_cuda/plugin.py:539-551`,
  `ctx.workspace`, not namespaced: `core/holon/core/build.py:118-119, 202-203`), and the contract lets an instance keep
  such workspaces because "its calls run in order on the stream" (`std/holon_std/moe/kernels.py:55-56`). Two passes at
  once would race on them (and on mmq's `ws` and gate/up scratch for 9–16 rows). The contract gains an optional term,
  as `sparse` was added: an instance with `lanes = True` also takes `lane=1`, a call that may run beside the instance's
  lane-0 calls on another stream; it uses workspaces of its own for every buffer the call writes (id maps, q8_1, mmq
  scratch, fp4's float rows). kernels.ggml_cuda keys them `…,lane=1`. A `lane=1` call takes no caller `scratch` (the
  instance refuses one; today std.moe hands the miss call the hits pass's, `units.py:441`) and its outputs (`out=`, the
  gate_up intermediate too) are passed in, taken on the main stream. std.moe forks the miss pass only for an instance
  with `lanes`; otherwise today's order.
- **The fork.** The resolver's split path gains a member that enqueues work after its gather on the fetch stream
  (`resolver.py:121-129`). No `record_stream` beyond the gather's own: inside a capture it defers a block's free to the
  capture's end (≈ 5–6 MiB a graph over 43 calls, A2-m1), and the miss pass's inputs and outputs stay referenced in
  `_forward` until after `y.add_` (`units.py:426-441`), so main-stream order protects them. The miss pass's output
  ([T, k, 2,048] float32, ≤ 1 MiB at T = 16) and its gate_up intermediate ([T, k, 512], ≤ 256 KiB) are allocated on
  the main stream before the fork and only written on the side; the main stream joins for `y.add_`, unchanged and last.
  Critical path per layer: max(hits, gather + miss) + add, instead of max(hits, gather) + miss + add.
- **Bitwise:** the same kernels on the same inputs into a buffer of the same dtype, its own workspaces; the add
  unchanged.
- **The sparse mmvq path** (kernels.ggml_cuda, `vendor.patch`, in a file the patch creates). The contract's existing
  `sparse=True` ("its cost its live entries' where the instance can", `kernels.py:167-170`) today reaches mmq only
  (`plugin.py:629`). It gains the mmvq paths: a small grid (about one block per SM, each looping over (row block, live
  entry)), so an empty miss call costs ≈ 1.5 µs and a busy one leaves the SMs to the hits pass. Each output keeps the
  dense kernel's tree exactly: at T ≥ 2 `mul_mat_vec_q_moe`'s per-row warp loop and `warp_reduce_sum`; at T = 1
  `mul_mat_vec_q`'s `nwarps`, `rows_per_cuda_block`, `small_k`, `halve_iters` choices and its `tmp_shared` tree
  (`mmvq.cu:803-833, 1254-1283`). Null and −1 entries still write their zeros (`mmvq.cu:967-972, 655`): `y.add_` adds
  the whole buffer. Used only where the hits pass is mmvq (type, T and SM below the mmvq limit; the miss call at mmq
  widths keeps today's kernel, still on the side stream). std.moe's `_parts` passes `sparse` only for the fetched
  parts (i ≥ 0), not the bulk resident part −1 (`units.py:393-398`), so pipelined steps (GLM, Flash-Next, Qwen4's ring
  steps) do not take the small grid for their bulk (B2-m5; bitwise either way).
- The add is not folded into the miss kernel (folding needs the hits pass's output first, which puts the miss pass back
  on the path).
- **Priorities** (C-m2): the fetch stream is already high priority (`std/holon_std/tiered/store.py:1323-1330`). With
  the full-grid miss pass on it, S1's first A/B may show ≈ 0 until the sparse path lands; S1 and S2 are judged together.
- **S1 earns its place or goes** (coordinator, 2026-12-18): at S2's close the saving is split between S1's overlap and
  S2's parts on **nsys critical-path spans** (the verify graph's span, enough passes to resolve 0.02 ms; not kernel-sum
  time, not the dev A/B alone), with an arm of S2 with the fork off (`lanes` 0). If S1's overlap adds < 0.02 ms a pass
  on top of S2, or the spans cannot resolve it, S1 is dropped: lanes, the fork and its plants.
- **D1's final set, chosen from one matrix** (coordinator, 2026-12-18; fixed before its numbers; it replaces the
  sparse kernel's own keep rule written earlier that day). S2's stop rule fired (D1 as built: −0.16..−0.20 ms a pass
  on the A5000), and (c) is removed. S1's fork was removed on readings taken with the expert store's host
  memory far from the GPU; with it placed near the GPU the fork, q8 epilogue off, saves 0.06–0.07 ms a pass, so the
  set is chosen afresh. **The matrix:** the A5000 with the store's host memory placed near the GPU, k = 2 and k = 0
  (k = 3 reported, not gated), nsys spans and the wall clock, both arm orders (one order alone misleads: a process's
  position moves a pass by up to ±0.05 ms). Arms: **K** sparse + split; **Q** fork + sparse + split; **DFS** dense +
  fork + split, no sparse kernel (does the fork make the sparse kernel unnecessary?); each with the empty miss pass's
  device early exit, only where it is cheap to toggle; main twice (**M**, **MM**). **The rule:**
  1. Every part of a set reads ≥ 0 beyond noise in the RTX 5080's regimes (Flash-Next, hit rate 0.866, and Qwen4 on
     `5.lock`), with capture-time counts showing it ran. A set holding a part that fails is out.
  2. Of the sets left, the fastest at k = 2; unless another is within 0.03 ms a pass of it and has ≥ 30% fewer
     non-test lines (kernel source counted once, without the `vendor.patch` mirror): then the simpler one.
  3. The chosen set reads ≥ 0 beyond noise against main at k = 0.

  A returning fork comes back with the experts' own q8_1 buffer (now on main, §10 "The close"), its lane workspaces,
  the recorder check and its lane plants, through one panel review of the difference.

**(b) The resolve split** (kernels.expert_io, std.tiered; the contract text in std.moe's `kernels.py`).
- The Qwen4 locks bind `std.tiered[moe]/moe_resolve.lfu@1`, owned by placement.lfu with its oracle and CPU provider
  (`plugins/contracts.txt:9`); decay, ranking and admission are the variant's (`std/holon_std/moe/kernels.py:115-123`).
  A new op version would change the lock's site key and need an approval per lock (A-M3, B-M2). So the split is an
  **optional capability of the existing contracts**, as `splits` is (`kernels.py:111`): an instance with
  `split_policy = True` has members `slots(...)` and `policy(...)` whose calls, run in that order, equal the single
  call. They are defined for calls without the CPU's share (a zero `plan`: the split path never carries one,
  `offload.py:272-276`, `resolver.py:90, 105`); `slots` returns every output of the call, allocated on the current
  stream, and `policy` takes them and allocates nothing. The concurrency term (B2-m6): `policy` may run on another
  stream after `slots`; it writes none of `slots`' outputs; it admits into no slot a live entry of the call reads
  (today's property, `expert_io.cu:266`). Bindings do not change; std.tiered falls back to the single call where the
  members are absent or `split_policy` is false; the oracles, CPU providers and the other variants' plugins do not
  change (L0 compares the split against the single call and the oracle).
- kernels.expert_io implements them for the CTA that runs lfu and lru (`expert_io/plugin.py:25`): **`slots`**, on the
  main stream, writes `slots` only: each routed entry's arena slot or null, from the residency table as it stands (one
  warp of lookups, ≈ 2.5 µs); **`policy`**, on the fetch stream after `slots` (the fetch stream waits on the main
  stream after `slots`), runs `k_resolve`'s counts, decay, ranks, admissions, staging and fetch list
  (`expert_io.cu:83-416`) and writes **`miss_slots`**, never `slots`. A fetched entry's miss slot is the policy's
  decision: an admitted expert's new slot (`:340-344, 398-406`) or its rank among the misses still staged after
  admissions (`:335-337, 362-386`); from the table before the call it is unknowable (A2-M1: 4,282 mismatches in 5,000
  simulated admitting calls, `panel/A/sim_miss.py`). Only the miss pass reads `miss_slots`, after `policy` in the fetch
  stream's order; the hits pass never does.
- **Outputs and lifetimes** (C3-M1, A3-m1). Today the wrapper allocates `slots`, `fetch`, `n_fetch`, `cpu` and the
  split's `miss_slots` inside the call (`kernels/expert_io/plugin.py:52-57`). Under the split the wrapper allocates
  every output of both members on the main stream before the fork and passes them in; `policy` allocates nothing.
  `slots` also writes `cpu` (all −1, as the single call does under a zero plan, `expert_io.cu:153-157, 394-395`; the
  split path drops it, `offload.py:272-276`), so
  `policy` writes `miss_slots`, `fetch`, `n_fetch` and the policy state only. What keeps each side-stream-written
  tensor alive to the join: `fetch` and `n_fetch` by the gather's `record_stream` (`resolver.py:126-128`, as today);
  `miss_slots` (as `misses`), the miss pass's output and its gate_up intermediate by `_forward`'s references until after
  `y.add_` (`units.py:426-441`); the policy state and workspaces are static. The side stream also **reads**
  main-allocated inputs: `ids` (the route transform's output, `offload.py:174-175`) and the miss pass's activations,
  held by `_forward`'s locals until the join (`units.py:423-441`). A capture-time check in the GPU test (C3-m1) asserts
  that no main-stream allocation between a fork and its join overlaps a buffer the side stream writes or reads; a plant
  (the miss output's reference dropped before the join, then a main-stream allocation of its size made by the plant
  itself, a device sleep on the side) must make it fire. L0's split-against-single comparison runs with a zero plan.
- **Why it is bitwise and race-free** (A checked `slots`: 0 mismatches in 20,000 simulated calls,
  `panel/A/sim_slots.py`):
  - `slots` reads the table before `policy` writes it, so an expert this call admits is a miss for this call's hits
    pass, as today (admitted entries go to `miss_slots`, `expert_io.cu:398-411`).
  - `policy`'s victims are never routed by a live entry of the call (`expert_io.cu:266`), so the hits pass never reads
    a slot being refilled.
  - The next layer's `slots` runs after this layer's `y.add_`, which waits on the fetch stream, so every resolve sees
    the previous one's table, as today: residency evolution and fetch lists are identical.
- **Judge plants** (`judge/holon_judge/planted.py`, e.g. `lfu-victim-needed`, ≈ 4038) deliberately evict a needed
  expert; under the split that would become a race. expert_io's `split_policy` is a property, `self.plant == 0`
  (`kernels/expert_io/plugin.py:44`, patched on the class by the judge, `planted.py:2071`), read by std.tiered on
  every call, not cached at the resolver's build (`resolver.py:34`); so a planted instance takes the single call and
  std.tiered stays unaware of plants (B2-m3).
- Non-split modes keep `k_resolve`'s single launch (no extra launch for GLM's or Qwen3-30B-A3B's decode).
- **As built (S2):** the members of (b) are also limited to calls with no ring piece (an all −1 ring): a lending step's
  admitted ring piece is a fetched entry to the single call but a ring slot to a pre-call table. std.tiered takes the
  single call whenever the store lends; the fallbacks are counted, and L0 has a lending case.

**(c) q8_1 in gate_up's epilogue** (kernels.ggml_cuda; hits and miss passes, T = 1 and T ≥ 2 mmvq paths). The separate
`quantize_q8_1` launch (2.4 µs on the path) goes: per (token, slot, 32-row group) a ticket; the last of the group's
blocks quantizes the 32 float values with the vendored `holon_quantize_q8_1_block` (`topk-moe.cu:552-566`, already
quantize.cu's arithmetic) into a buffer the down instance prepares, and resets the ticket (the router's `done`
pattern with its `__threadfence`, `__syncthreads` and `atomicAdd`, `topk-moe.cu:653-672`). Only live warps take a
ticket; null and −1 entries write nothing there (their down rows are zero by the null path). **The handle** (B2-m4,
A2-m3): the existing `Prepared` mechanism, generation-checked (`plugin.py:552-569`), not a bare flag. Down's
`prepare_buffer(rows, lane)` gains rows_per_token = top_k (today it refuses it, `:555-556`) and a buffer of its own
keyed [in, rows = the mmvq widths × top_k, lane] (not the experts' `q8_1[in=512,experts]` (S1's F0; was `q8_1[in=512]`)
of `:433`, sized for 8 rows at `:136, 550`), whose only writer is gate_up's `q8_out`, its generation keyed by that
buffer and its key covering T·top_k rows (today `prepared()` keys by the shared `self.q8_1` and one row a token,
`:561`). **The writer stamps** (A4-M1): std.moe passes down's buffer to gate_up as `q8_out=`; gate_up returns one value,
as `route_prepare` does (`kernels.py:19-22, 34`): the handle, stamped (its generation advanced) only when its own call
took the mmvq path and ran the epilogue, else `h`; std.moe hands it to down unchanged (down takes a handle in place of
x, `kernels.py:71`). Each instance picks mmvq or mmq by its own type (on sm_86 the limit is 5 for Q3_K, 6 for IQ3_S, 7
for IQ2_S / IQ3_XXS / Q2_K / MXFP4, 8 for the rest, `mmvq.cu:180-190, 288-297`; 8 for every type on Ada and Blackwell),
so a pair can split at a T between their limits: then gate_up stamps nothing and down quantizes `h` itself, bitwise. The
one new keyword is `q8_out=` on an instance with `fused_q8 = True`. The instance counts host-side decisions (graph
captures and eager calls, not replays) of fused uses and fallbacks; the GPU test asserts 0 fallbacks at widths where
both instances are mmvq (T up to the smaller of their limits; T = 1 and T ≥ 2, both lanes) and > 0 at an mmq width
(C3-m2), and an L0 plant on sm_86 (the only SM where limits differ by type) pairs a gate_up and down with different mmvq
limits at a T between them, down's buffer NaN-poisoned first: it must count a fallback and stay bitwise.

**(d) The router trim** (measured first; kept only if it saves ≥ 1 µs a layer bitwise): `holon_moe_router`
(`topk-moe.cu:584-672`) runs 256 one-expert blocks, a fence, then top-k in one warp a row. Two experts a block and a
wider top-k tail, each logit's dot-product chain and xor tree unchanged; its L0 compares the weights, ids and q8_1 bytes
(since S1's F0 the experts' prepared input is `q8_1[in=2048,experts]`, written only by the router on main; the shared
expert's `prepare_input` writes its own `q8_1[in=2048]` on ffn's stream, so no writer touches a lane-1 input between
the fork and the join; coordinator's ruling, 2026-12-18).

**Cards:** the RTX 3090, 4090 and 5080 get (a)–(d); the RTX 5090 (resident, no resolve or miss pass) (c) and (d).
Flash-Next's split offload locks get (a)–(d); GLM's and Qwen3-30B-A3B's (no split) (c) and (d).

### D2 — The rewind beside the drafter (core executor and hooks; std.mixers.gdn, models.qwen4_exp, drafters.mtp, drafters.ngram, drafters.hybrid) — dropped as built

**Dropped** (coordinator, 2026-12-18, S3's close; §10 "As built — S3"). Built as designed on `mxinO/decode-s3`
(`1aea9932`, `35c75586`): core 5,898, the snapshot byte-identical, both plants failing. It saves 0.010–0.017 ms a pass
at 1K and 0.029 ms at 32K (nsys, A5000, k = 2), under the 0.03 ms line below: GDN's `_replay` fills the GPU for ≈ 0.2
ms, so the drafter's second kernel waits a median 185 µs for it to drain. The branch is kept, unmerged (§9). The design
below is kept as the record.

- Today `_tail` runs the verifier, `_store`, every rewinder, then the drafter (`executor.py:705-714`); the startup
  profile's `_worst_step` does the same (`executor.py:402-405`).
- **Disjointness is a property of the pair** (B-M3), so both sides declare, as attributes read with
  `getattr(…, False)` (the `NeedsHostLens` convention, `core/holon/api/hooks.py:60-64`):
  - a drafter's **`drafts_beside_rewind = True`**: its run reads only the step's device inputs, `h`, the SeqTable, its
    own buffers and namespace, and the target modules it took through `TargetView.shared` (`api/decoding.py:187`),
    none of which rewinds (the drafter checks the modules it holds with the core's predicate over every submodule,
    `callable(getattr(m, "rewind", None))` over `.modules()`, `api/state.py:150-155`; drafters.mtp: `embed` (its
    `inner` for a residual head), `norm`, `lm_head`, `drafters/mtp/plugin.py:142-150`), and it has no `rewind` of its
    own;
  - a rewinding module's **`rewinds_beside_drafter = True`** (on `Rewindable`): its rewind reads only its own state
    and buffers, the step's ctx and metadata, and `SeqTable.n_accept` (never a draft field, which the drafter writes
    meanwhile: B2-m2); it writes only its own state; it uses no shared workspace (`BuildCtx.workspace`); and every
    tensor its enqueued work reads outlives the step's tail (held by the module or the step's ctx).
- **The core forks** only when the drafter declares, the drafter is not among the slot objects that rewind, and every
  rewinding module of the target declares. Then, after `_store`: the target's module rewinders on the executor's own
  side stream (a persistent stream, warmed, not `std.ffn`'s), the drafter on the main stream, a join before the tail
  ends. Slot objects' rewinders (sampler, verifier, policy) stay in series before the drafter. Otherwise: today's order.
  One helper serves `_tail` and `_worst_step`, so the profile measures the same streams (B-m3). On the CPU,
  `platform.Stream.run` runs at once (`core/holon/core/platform/__init__.py:386-402`): the path is today's.
- **Why the rewinders go to the side, not the drafter:** they allocate little (GDN's replay writes state in place; PLE's
  rewind ≈ 0.4 MiB a row), so the capture gains no side-stream pool segment for the drafter's activations (§7).
- **Declarations, checked against the code** (A):
  - drafters.mtp reads `h`, `dev.input_ids`, `dev.positions`, `dev.query_start`, `dev.slots`, the SeqTable's
    `n_accept` and `last_token` (written by `_store`, before the fork), its own `carry`, the `mtp` namespace, the shared
    `embed` (unwrapped), `norm` and `lm_head`; the MTP block has no PLE. drafters.ngram's history is its own static;
    drafters.hybrid declares when both parts do. No drafter defines `rewind`.
  - GDN's rewind writes its conv and ssm state (`std/holon_std/mixers/gdn/units.py:354-379`); qwen4_exp's PLE writes its
    history and conv pools (`plugins/holon_plugins/models/qwen4_exp/units.py:221-234`) and, to declare, keeps `_wide`
    alive until its next forward instead of dropping it at the rewind (`units.py:225-226`: its main-stream block could
    otherwise be reused by the drafter's allocations before the side stream reads it).
  - dflash and other drafters do not declare: today's order.
- **Overlap** (C-m2): both streams run at the default priority; GDN's replay fills the SMs for ≈ 0.16 ms, so the
  drafter's first kernels may queue behind it. S3 measures it. If the overlap is under 0.03 ms on the RTX 3090, the
  reverse arrangement (the drafter on a high-priority side stream) needs a priority in `platform.Stream` and the roles
  swapped: core lines past the cap, so it is escalated with S3's numbers, not built. Range −0.03..−0.15 ms a pass.
- **Proof:** the toy n-gram drafter (`testing/holon_testing/toy_streams`) and the toy `RunningSum` rewinder declare, and
  the existing CUDA graph test (`core/tests/test_block_seams.py:357`) runs them eager against graphs; a toy plant makes
  the rewinder sleep on the device and then write a tensor the drafter reads, and the test must fail (B-m2). Qwen4's
  pair runs in bar 4 (d)'s GPU test.
- **Core lines** (B's count with `check_core_loc.py`'s rule, `panel/B/sim3.py`): hooks + 3, one `_rewind` helper for
  `_tail` and `_worst_step` + 9, the engine's checks + 3: **5,899**, a margin of 1. Over 5,900 is escalated.

### D3 — Hyper-connection verify kernels (kernels.hc_triton; 0 core lines) — dropped as built

**Closed** (coordinator, 2026-12-18, S4's close; §10 "As built — S4 (2)"). (1) was infeasible bitwise. (2), built at
groups of 2 rows, is bitwise (SASS and L0 over the 16 specializations the locks compile) but does not reach the
critical path: `_down_gemv`'s kernel time falls ≈ 0.028 ms a pass while the verify graph's median span does not move
(11.101 → 11.112 ms, nsys, A5000); the A/B cannot resolve 0.02 ms. The patch and evidence are kept (§9). The design
below is kept as the record.

At T ≥ 2, `hc_gr_mix` runs three launches (`plugins/holon_plugins/kernels/hc_triton/kernel.py:545-575`):
`_down_gemv` (33 output tiles × 16 programs for Qwen4, one warp each, rows looped), `_down_sum` (5 programs, 3.15 µs of
latency on the RTX 3090) and `_mix_rows` or, under `hc.verify` tc, `_mix_tc`.

- **(1) `_down_sum` folded — dropped (as built, S4).** The design folded `_down_sum` into `_down_gemv` by an ordered
  last-arriver per output tile, each program storing its own `sq` copy. Built, it is bitwise on Qwen4's shapes but not
  on Flash-Next's (sm_86, T = 16: `a` and the inject output 1–128 ulp off in about half the rows, the partials, `sq`
  copies and rstd bitwise). The cause is not the fold: Triton lowers `sq / H + eps` to `div.full.f32` then `add.f32`
  without `.rn`, so ptxas chooses per compiled copy whether to contract the division's multiply with the add into an
  FFMA, and today's `_down_sum` already makes both choices in one kernel (`MUFU.RCP; FFMA …, eps` in one copy, `FMUL`
  then `FADD eps` in another). Any fold recomputes rstd in another code layout, so it matches today only where ptxas
  happens to choose alike. It would fail bar 4 (a); carried to the width-invariance follow-up (§9). The patch and the
  SASS are kept (`local/tmp/bundle-c/build/s4/`).
- **(2) Hoisted loads.** Rows in parallel lanes is likely not feasible bitwise for `_down_gemv` (one warp, a w tile of
  ≈ 128 registers a thread; [8, TP, 512] would spill or change layout, C-m1), and `_mix_rows` with a Q8_0 up is already
  unrolled (`kernel.py:104, 117-128`). Instead, each `_down_gemv` program loads the x chunks of a group of 4–8 rows,
  constexpr-unrolled (one load per row, as `_mix_rows`' UNROLL, `kernel.py:117-121`; never a [TP, CH] tile with a
  `tl.where` / `tl.sum` row select, which turns −0.0 into +0.0, A2-m4), before an unchanged per-row `tl.sum` loop: the
  same trees by construction, the loads overlapped. Its saving is uncertain (0 to −0.15 ms);
  it ships only if the A/B shows ≥ 0.02 ms.
- Untouched: T = 1 (`_mix_gemv`, two launches, the consumer summing the partials itself, `kernel.py:554`). Unifying
  T = 1 with T ≥ 2 would change T = 1's outputs: the width-invariance follow-up (§9). The warm-up list
  (`kernel.py:569-573`) gains the new variants.
- A tree change is never shipped in this bundle (it would move outputs: bar 4 (a)).
- **(2) is gated** (coordinator, 2026-12-18): a SASS comparison of `_down_gemv` v1 against v2 for every
  specialization the locks compile, then L0 bitwise over all of them on the three SMs (a proof for this toolchain's
  binaries); the first differing bit stops it.
- Flash-Next uses this kernel (52 lock files): its shapes enter L0 and its verify enters bar 3's checks. GLM's locks
  name kernels.hc_triton but mix through `hc_mhc_mix`, which D3 does not touch.

### D4 — Option 4's step 0 (local spikes; no committed code unless option 4 goes ahead)

- **Calibration (κ).** A local patch of drafters.mtp writes each draft's top-1 probability beside its argmax (an online
  sum-exp next to `_block_max` / `_row_max`'s maximum: the argmax and its tie-break unchanged). A bench tap records
  (position j, p, accepted) per draft over `--corpus qwen4` spans 0–11 (unique; 12–15 duplicate 1–4) at 1K / 4K / 32K,
  **at k = 4** so positions 3–4 are measured, with the RTX 4090 lock's drafter configuration (full head) and the RTX
  3090's (subset), on an A5000 or RTX 3090 (calibration belongs to the head and the text, not the card). θ/φ are fitted
  on tune's prompts and scored on the corpus spans (held out).
- **SWITCH spike.** A standalone script captures F_w + T_w graphs for w = 1..5 with torch (`keep_graph=True`) and
  composes them under a CUDA 12.8+ conditional SWITCH node set by a device kernel (through `cuda.bindings`); it measures
  the launch overhead against the plain graph, the instantiate time and the graph memory. A5000 first; the RTX 4090 in
  S6's allocation. Graph memory is priced at the arena's exchange rate (1 GiB of expert cache ≈ 0.10–0.17 ms a pass on
  the RTX 4090, phase 1; ≈ 0.035 ms per MB is the slope of a pass's missed traffic, not of arena size).
- **c(w)** on the RTX 4090 at the new head: ms a pass at k = 0..4 (`tune --spec-cost`'s timing).
- **Reuse:** the κ tables (per head configuration, position and p bucket) and c(w) per card and context are recorded
  as JSON under `docs/dev/evidence/` with their scripts in `docs/dev/spikes/`, in a form the next bundle (K3-k3) reads.
- **D5 measured directly:** k = 2 against k = 3 on the RTX 4090 at 1K / 4K / 32K, bar 1's statistic.
- **The pinned variant** (the one whose core lines would go to the owner): K' = 4, the SWITCH over widths 1..5, the
  device gate on the cumulative calibrated acceptance with tune's θ/φ, and the soft stop (kernels skip on a device flag:
  no IF nodes; fewer core lines). The exact stop with IF nodes is modelled and reported beside it. At κ ≈ 2 the choice
  decides the verdict (soft ×1.022, exact ×1.058 over the baseline, C's model): if the two fall on opposite sides of
  5%, both go to the coordinator with their core lines.
- **Decision** (bar 7): the pinned variant's gain over max(new at k = 3, D5). **The estimator** (coordinator,
  2026-12-18): a held-out replay of the measured drafts (it keeps the correlation of drafts within a pass) is primary;
  p1c's model is reported beside it. ≥ 5% on the geometric mean over 1K / 4K / 32K (the proposed reading): option 4 goes
  to a design addendum, its core lines (35–60) to the owner through the coordinator. Under: D5.

### D5 — Fallback: fixed k by context length (std.spec.fixed_k and tools.tune; 0 core lines) — closed negative

**Closed negative** (coordinator, 2026-12-18). The bundle ships no speed change, so main's direct A/B is final: on the
RTX 4090, k = 2 against `5.lock`'s k = 3 reads 0.992 / 0.942 / 0.967 at 1K / 4K / 32K (geomean 0.967, §2.1). k = 3
leads everywhere, and no `spec.k_len` key ships. The design below is kept as the record.

Only if D4 falls through. Not plugin-only (B-m6): `spec.k` already uses `<rows>:<k>` (`std/holon_std/spec/fixed_k/
plugin.py:4-6`), so a separate key `spec.k_len` (e.g. `"0:2,32768:3"`, mirroring the rows table), a rule for a step
whose rows' lengths differ (the shortest row's k: fewer drafts never cost a verify row), `ks()` covering every k, and
tune's k stage taught the table (`tools/holon_tools/__main__.py:367-382, 484`). Built if bar 7's direct A/B gives ≥ 1.5%
on the RTX 4090 or 3090. Outputs move where k changes (bounded, as any k change): those locks are re-tuned, not
propagated, and measured separately; bar 4 (a) does not apply to them. Its detail goes to the addendum that D4's
decision triggers. **If S5's direct A/B shows no gain on the RTX 4090** (coordinator, 2026-12-18; the phase-0 capture
already has k = 3 ahead at main, §2.1): bar 7's baseline is new at the lock's k = 3, and D5 closes as a negative result:
no `spec.k_len` key ships.

### D6 — The docs correction

**Done** (rev 7). `docs/plan.md`'s Qwen4 status and the README's RTX 3090 and 4090 caveats now say the gap is mostly
kernel time and, with MTP, verify width and draft count, with misses a minority: 0.15–0.25 ms a pass measured on the
RTX 3090; on the RTX 4090 the GPU waits 0.18–0.29 ms a pass on expert I/O in its capture (≈ 0.4–0.7 estimated before
it). The README's tables are unchanged, because no speed change ships.

- `docs/plan.md`'s Qwen4 status (≈ line 746, "structural: Holon computes no expert on the CPU") and the README's
  caveats (the RTX 3090 and 4090 bullets) are replaced by §2.2's account: the gap is verify width, draft count and
  kernel time; Holon's misses cost 0.15–0.25 ms of a 10–11 ms pass on the RTX 3090 and ≈ 0.4–0.7 ms on the RTX 4090
  (the pre-capture estimate; rev 7 publishes the capture's 0.18–0.29 ms wait, above);
  Strata's CPU pool mostly recovers its own PCIe path's cost. The README's tables take bar 1's and 2's results.
- The rewind's order (D2's docs): dropped with D2.

### D7 — Steps run in parallel worktrees, merged in order

D1 (S1, S2), D2 (S3, dropped) and D3 (S4, dropped) touch disjoint units. Each step's branch merges into
`mxinO/decode-path` only with its checks green (bar 4 (d), bar 5); the propagation round runs once, at S6 (bar 4 (a)).

## 5. Seams

| seam | today → change |
|---|---|
| core (`api/hooks.py`, `core/executor.py`, `core/engine.py`) | unchanged (rev 5: D2's declarations, `_rewind` helper and fork conditions are on `mxinO/decode-s3`, not merged) |
| `std/holon_std/moe/kernels.py` (`linear_experts_arena@1`, `moe_resolve` and its variants) | → optional `lanes` (`lane=1`, no caller scratch), `fused_q8` (`q8_out=`, through `Prepared`) and `split_policy` (`slots`, `policy`, the concurrency term) terms; `sparse=True` described for mmvq. No new version, no binding change |
| std.tiered `resolver.py` | → a split call's work enqueued after its gather on the fetch stream, and the two-part resolve where the instance's `split_policy` is true |
| std.moe `units.py` `_forward`, `_parts` | miss pass on main after the join → on the fetch stream (non-exclusive split calls, instances with `lanes`), outputs taken on main; the add stays on main; `sparse` for fetched parts only |
| kernels.ggml_cuda `vendor.patch` | → the sparse mmvq paths and gate_up's q8_1 epilogue (in files the patch creates); lane-keyed workspaces and down's own prepared buffer per lane (rows_per_token = top_k) in `plugin.py`; the fused-use counter; (the router trim) |
| kernels.expert_io | → `slots` / `policy` members, every output allocated by the wrapper on main; `slots` writes `slots` and `cpu`, `policy` writes `miss_slots`, `fetch`, `n_fetch` and its state, never `slots`; `split_policy` false under a plant |
| kernels.hc_triton | unchanged (rev 6: D3 dropped) |

No core line names a model, mixer or format.

**Rev 7:** none of the changes above ships. The closing head changes kernels.ggml_cuda's `plugin.py` alone (two
workspace names, §7) and its tests; core, contracts, bindings and `vendor.patch` are main's.

## 6. Numerics, judge and predictions

### 6.1 What can move outputs, and why nothing does

- D1: the same kernels' arithmetic on the same inputs in their own workspaces (a); the same per-row trees, the same
  zeros, the same quantize arithmetic (a, c); the same policy arithmetic in the same table order (b). Residency
  evolution is identical, and outputs are residency-independent anyway (the owner's rule, bundle B's tests).
- D2: dropped (S3).
- D3: dropped (S4).
- Prompt steps: a prompt step of ≤ 16 tokens takes HC's GEMV path and a pass's last partial chunk may take mmvq
  (A-n2); both stay bitwise, and the costs of prompt steps over 16 rows (all of 1K–32K prefill's but the tail) are
  untouched. Prefill is predicted 1.000.

### 6.2 Predicted savings per pass (ms)

The RTX 3090 figures come from its trace (power-capped: ratios only). The others are scaled: latency-bound × 0.6–0.8
(× 0.8 from the RTX 5090's probe; × 0.6 the clock ratio of an RTX 4090 at 2,670 MHz to the capped RTX 3090 at ≈ 1,550,
C-m3), bandwidth-bound × 0.93.

| | RTX 3090 MTP (T = 3) | RTX 3090 off | RTX 4090 MTP (T = 4) | RTX 4090 off | RTX 5090 MTP |
|---|---|---|---|---|---|
| D1 | −0.48..−0.76 | −0.45..−0.70 | −0.30..−0.62 | −0.27..−0.56 | −0.06..−0.14 ((c), (d)) |
| D2 (dropped, S3) | 0 | 0 | 0 | 0 | 0 |
| D3 (dropped, S4) | 0 | 0 | 0 | 0 | 0 |
| total, mid (range) | −0.62 (−0.48..−0.76) | −0.58 (−0.45..−0.70) | −0.46 (−0.30..−0.62) | −0.42 (−0.27..−0.56) | −0.10 (−0.06..−0.14) |
| pass, main → new | 10.23 → 9.61 | 7.18 → 6.60 | 11.11 → 10.65 | 6.17 → 5.75 | ≈ 6.4 → 6.30 |
| new / main | 1.065 (1.049–1.080) | 1.09 (1.07–1.11) | 1.043 (1.028–1.059) | 1.07 (1.045–1.10) | 1.016 (1.01–1.02) |

- Rev 5 (D2 dropped at S3) and rev 6 (D3 dropped at S4), coordinator: their savings taken out of every MTP column; the
  totals are D1's alone. Off columns unchanged. The low ends do not move in rev 6 (D3's low end was 0).
- No double counting: D1's MTP-layer part is the MoE path of each draft sub-step.
- Tokens per pass are unchanged (bitwise drafts and acceptance).
- **Against Strata** (bar 2): today's ratio × new / main. RTX 4090 MTP: 1K 0.885 (bar 10: 0.87–0.90), 4K ≈ 0.904
  (interpolated in log context, unmeasured), 32K 0.93 → **0.923 / 0.943 / 0.961** (rev 6; 32K a point below 1K's gain).
  Off (`784e3734`'s figures against S-rec, re-measured by bar 2's main arm): 0.995 / ≈ 0.96 / ≈ 0.935 → 1.065 / 1.03 /
  1.00. RTX 3090: MTP 0.966 / ≈ 0.98 / 0.995 → 1.029 / 1.044 / 1.050 (rev 6); off 0.908 / ≈ 0.905 / 0.903 → 0.99 / 0.985
  / 0.975.
- **The RTX 4090's 1K MTP cell stays below Strata** (0.91–0.94). Beyond D1, the levers left are the width (D4:
  ×1.02 soft stop, ×1.06 exact stop over the baseline at κ = 2) and the draft head's bytes (K3-k3, next bundle).
- The RTX 5080 (k = 3, the subset head, offload, `aux.*=0.75`): between the RTX 4090 and 3090 per pass; its misses
  (hit 0.95–0.98) make D1 (a) worth more: MTP 1.03–1.08 (rev 6), off 1.03–1.08.
- The RTX 5090: `6.lock`'s pass is re-measured in bar 2b's session (the README's 6.62 ms predates it).

### 6.3 Plants (each must fail its check, deterministically)

Rev 7: none of these plants ships; they stay on `mxinO/decode-s2` and `mxinO/decode-keep` with D1.

| plant | check | target |
|---|---|---|
| the miss pass on lane 0 (the hits pass's workspaces), a device sleep between its quantize and its dot | bar 4 (d) GPU test | D1 (a)'s lanes |
| the miss pass's add enqueued before the join, with a device sleep at the head of the miss pass | bar 4 (d) GPU test | D1 (a)'s join |
| `policy` enqueued before `slots` in stream order, a device sleep before the gather | bar 4 (d) GPU test and L0 | D1 (b)'s order |
| `policy` writing `slots` (today's last loop kept) with a device sleep before the hits pass reads; `slots` writing `miss_slots` from the pre-call table | L0 | D1 (b)'s outputs |
| a q8_1 ticket that skips its reset (≥ 2 calls or replays) | L0 | D1 (c) |
| a stale `Prepared` handle accepted by down; std.moe stamping a handle gate_up did not write (a pair with different mmvq limits at a T between them) | L0 | D1 (c)'s handle |
| a reduction-tree change in each new kernel (a split-K order swapped) | L0 | D1 (a) |

Deterministic checks beside them, in the GPU test (not in std.moe): the miss pass's workspaces, scratch and outputs do
not alias the hits pass's (pointer ranges compared once at capture); no main-stream allocation between a fork and its
join overlaps a buffer the side stream writes or reads (D1 (b)'s lifetime check, with its plant); fused uses against
fallbacks (D1 (c)).

### 6.4 Judge

- Bar 4 (a): `holon_tools propagate` over every lock naming a changed unit (the core changes: every model's newest
  lock, 35 lock directories over the four classes), byte-identical traces, 3 runs (`holon_judge snapshot --runs 3`).
- Bar 4 (b): `holon_judge bounded` on Qwen4 (A5000), spec on against off.
- Bar 4 (c): `holon_judge l2` on the RTX 4090's and 3090's propagated locks, `v1-qwen3_5.jsonl`, the floor of the
  lock's path and KV format.

## 7. Memory fit (per card; measured at bar 6)

**Rev 7, what ships:** two workspaces of `LinearExperts` that main shared with QLinear (§10 "The close"). Both are
bitwise, and the snapshot traces are main's.
- **The experts' prepared q8_1**, `ggml_cuda.q8_1[in=…,experts]`: 8 rows × in / 32 × 36 B, 18 KiB at in = 2,048,
  one per experts' `in` and engine. It sits beside QLinear's buffer of the same `in`, which is still allocated.
- **The experts' native FP4 f32 copy**, `ggml_cuda.f32[in=H,rows=512,experts]` (gate/up only): H × 512 × 4 B, one key
  per engine. That is 4.0 MiB for Qwen4 and Qwen3-30B-A3B, 5.0 MiB for Flash-Next and 8.0 MiB for GLM. At every lock's
  step budget it adds 0 B: QLinear's copy is ≥ 2,048 rows, so the names were already distinct and are only renamed. An
  extra buffer appears only where an fp4 engine's step budget is under 1,024 rows (worst, GLM: 8 MiB). Native FP4 runs
  only on sm_120 with `act_quant` a4, and no shipped lock uses it.

The rest of this section is the design's budget, kept as the record.

- **Static buffers:** lane 1's workspaces per `in` (id maps, q8_1 for ≤ 16 rows × top_k, gate/up's f32 output where
  `glu_store` is off; measured at S1, per engine and per distinct workspace key, since workspaces dedupe by name:
  Qwen4 0.62 MiB, Qwen3-30B-A3B 0.72, Flash-Next 1.02, GLM 1.34; held on every arena instance, split or not), down's own
  prepared q8_1 buffers per lane, the q8_1 tickets and HC's tile tickets and per-tile `sq` copies (KiB). ≤ 6 MiB on
  every card, inside the activation budget the start measures.
- **Per pass, on main:** the miss pass's output (≤ 1 MiB at T = 16) and gate_up intermediate (≤ 256 KiB), freed after
  `y.add_` in main's order (no `record_stream`, so no deferred frees inside a capture).
- **Graph pool:** D1's side-stream work allocates nothing on the side stream for Qwen4's experts (its output taken on
  main before the fork; its workspaces static), so the pool is predicted unchanged. (S1 found one exception: NVFP4's
  `_scale_slots` at mmq widths on lane 1 allocates temporaries on the side stream; no Qwen4 lock takes it.) Rev 5: D2's
  rewinders on a side stream, budgeted here at ≤ 12 MiB, were dropped with it.
- **The arena** is sized at start from free VRAM after the static buffers: ≤ 18 MiB less is ≤ 9 expert slots of
  ≈ 8,900 on the RTX 4090 (< 0.05% of hits). The snapshot's schedule depends on pools sized from measured memory
  (`judge/holon_judge/snapshot.py:102-126`), not on the arena; outputs are residency-independent; so traces stay
  byte-identical (bar 4 (a) compares the pools to explain any difference).
- **The RTX 5080** (16 GB, `moe.lend_peak` with its fixed 386 MiB loan): the same ≤ 18 MiB.

## 8. Core lines, tests and steps

**Core:** 5,884 today; D1 adds 0; D2 (+ 14 as built) and D3 dropped: **5,884**. Over 5,900 is escalated. Rev 7:
the closing head leaves core at 5,884.

**Tests** (lean: extend before adding; per-D cases and plants under the `slow` marker; the default run gains one
module-scoped pair):
- **D1:** extend `plugins/tests/test_moe_engine_gpu.py`'s `test_the_offload_store_on_the_gpu_is_bitwise_the_resident_
  store` (fixture `gpu_moe`, a random Qwen3-MoE, `moe_engine_common.py:163-183`; its `"*=0.25 split"` case: graphs,
  misses, the resident store as reference) with the lanes, the split resolve and the sparse path on, `max_seqs` 4 in
  flight, drafting with `drafters.ngram` at k = 3 (T up to 16: across the mmvq / mmq limit) and off; it asserts that the
  trace contains misses, admissions and holds at T = 1 and T ≥ 2, so no plant passes vacuously. The resident reference
  also gets D1 (c) and (d): those are proven by L0 against today's kernels (bar 5). Plants as §6.3. The default run
  keeps this test's all-new pair; the plants are `slow`.
- **D2** (dropped with its tests, which stay on `mxinO/decode-s3`): the toy pair in `core/tests/test_block_seams.py`'s
  CUDA graph test (eager against graphs, the plant; default run); the Qwen4 pair (GDN and PLE with drafters.mtp) in a
  new GPU test on the tiny Qwen4 with its MTP head (the `qwen4` fixture of `plugins/tests/test_mtp.py`,
  `testing/holon_testing/qwen4exp_files.py`), the declaration monkeypatched off as reference, the PLE lifetime plant;
  `slow`.
- **D3** (dropped; its L0 cases stay in `build/s4`'s patch): L0 only (the tiny Qwen4's hidden width 64 never takes HC's
  GEMV path, `kernel.py:545`): v2 against a copy of v1 kept in the test, at real shapes.
- **L0:** cases added to `plugins/tests/test_expert_io.py`, `test_ggml_cuda_moe.py` (and `memcheck_ggml_cuda_moe.py`)
  parametrized.

**Shared-kernel checks** (the skill's rule; bar 3; each ≥ 0.99 against main, 3 ABBA rounds, spans 0–7):
- **Flash-Next** (split offload, k = 3; RTX 5080 lock): decode at 1K and 32K, MTP as shipped and off — at S2's
  close (S3's and S4's skipped: D2 and D3 dropped).
- **GLM** (`max_seqs` 1, drafting off; its RTX 5080 lock): decode at 1K and 32K, and one pipelined decode cell
  (D8g's ring steps, B2-m5) — at S2's close (D1 (c), (d), the `sparse` change).
- **Qwen3-30B-A3B** (offload, no split; RTX 5080 lock): decode at 1K and 32K — at S2's close.

| step | work | checks | days |
|---|---|---|---|
| S1 | D1 (a): lanes, the fork, the move (std.moe, std.tiered, kernels.ggml_cuda's lane workspaces) | the GPU test + D1 (a)'s plants; a decode A/B (expect ≈ 0 until S2's sparse path) | 2 |
| S2 | D1 (b) the split resolve, (a) the sparse mmvq paths, (c) the q8_1 epilogue, (d) the router measured | L0 + memcheck on three SMs; the GPU test + plants; A/B; the shared-kernel checks | 5–6 |
| S3 | D2: hooks, the fork and guards, the declarations, PLE's lifetime — **dropped** (bitwise, plants fail, 0.010–0.029 ms) | the toy test + plant; the GPU test + plant; A/B | 2–3 |
| S4 | D3 (2) ((1) dropped as built) — **dropped** (bitwise; kernel −0.028 ms, verify span unchanged) | L0 on three SMs, memcheck; A/B | 4–5 |
| S5 | D4 step 0 (from S1, in parallel): calibration runs, the SWITCH spike, D5's A/B and the RTX 4090's c(w) after S4 | bar 7's decision, to the coordinator | 2–3 |
| S6 | propagation round; bars 1–3, 6 on the four cards; bounded and L2; D6's docs; §11; the panel's final review | every bar | 4–5 |

S2, S3 and S4 run in parallel worktrees after S1 (D7). Total ≈ 19–24 agent-days, ≈ 10–12 calendar days.

## 9. Risks and deferred items

**Risks.**
- **R1, the RTX 4090 capture** (queued) may move the split. The design's RTX 4090 figures are scaled from the RTX 3090
  trace. If the capture moves a D's predicted saving by more than a third, the coordinator hears before the build.
- **R2, HC trees:** closed with D3 (rev 6): nothing in kernels.hc_triton changes.
- **R3, concurrency overlaps less than modelled** (closed with D1, rev 7): the miss pass shares SMs and bandwidth with
  the hits pass (S3 measured the same effect for D2: GDN's replay fills the GPU and the drafter waits for it). The low
  ends of §6.2 assume a third of the overlap lost; S1–S3's A/Bs measure it first.
- **R4, the resolve split's ordering** (closed with D1, rev 7): D1 (b)'s three conditions, each a plant or an L0 case.
- **R5, RTX 4090 availability** (a long queue): L0 on sm_89 and S5's c(w) ride on S6's allocation if no earlier slot;
  the RTX 4090's bars need one session of ≈ 4 h (bar 2's MTP cells at 6 rounds).
- **R6, graph memory** (§7; closed with D1, rev 7): measured at bar 6; growth over 32 MiB is a finding, and D1's
  side-stream arrangement is reconsidered before propagation.
- **R7, the core cap:** 5,884 with D2 dropped; option 4's lines (35–60 designed; ≈ 60–100 or 85–140 as measured, §9
  item 2) go to the owner (D4); anything
  past 5,900 is escalated, not squeezed.
- **R8, low ends against the frozen floors** (rev 5): no predicted low end sits under its floor. The narrowest are bar
  1's RTX 4090 MTP (1.028 against 1.02) and RTX 3090 MTP (1.049 against 1.04), and bar 2's RTX 4090 geomean (0.968
  against 0.96). A miss is reported as a miss.

**Next steps** (rev 7, the close; sizes measured on this bundle's runs; the coordinator takes the owner's items):
1. **Host memory placement relative to the GPU** (D9; raised priority). The registered expert store is placed by
   first touch (`core/holon/core/platform/__init__.py:296`, the fault-in before registration). On a host with more than
   one memory node, a process's store can land far from the GPU, and nothing reports it. Measured on an A5000, the same
   GPU with the store near against far (per process, fixed for the process's life: registered pages do not migrate):
   - the fetched layer's gather takes 82 µs near against ≈ 316 µs far (per-kernel median);
   - k = 2 decode loses 0.45 / 0.46 ms a pass far (3.4 / 3.3%) at 1K / 32K, and k = 0 loses 0.14 / 0.21 ms
     (indicative);
   - where a process lands depends on where it runs: on one GPU ≈ 90% of unbound processes landed far; on another,
     of two default probes one landed near and one between (≈ 180–225 µs).

   The bar cards are unimodal and near (per process, the statistic of bar 1):

   | card | processes | spread of medians, median / max | fetched-layer gather |
   |---|---|---|---|
   | RTX 3090 | 72 | 0.36% / 1.07% | 77–85 µs |
   | RTX 4090 | 92 | 0.05% / 0.94% | 81–92 µs |
   | RTX 5080 | 72 (Qwen4) | 0.10% / 1.10% | not logged |

   **The fix:** core `platform.host_memory` binds the mapping itself, before the fault-in, with a preferred-node policy
   (`mbind`, not a process-wide policy, so core keeps no process state). The node comes from the device's PCI sysfs
   entry, and the call is a no-op on −1 or a single node. That covers every host pool (experts, KV,
   QSA keys, PLE rows), so it also closes v1-long-context's deferred binding (S5d: 2.7× slower copies far).
   ≈ 20–25 core lines and a ≈ 15-line test that skips on one node. That exceeds the 5,900 escalation line, so the lines
   go to the owner with option 4's (item 2 gives the totals against the 6,000 invariant). Until then, bar sessions log
   each process's fetched-layer gather median.
2. **Option 4, the device-chosen width** (D4; the owner's decision). Step 0 measured:
   - κ 1.81 [1.53, 2.08] for the RTX 4090's full head and 1.82 for the RTX 3090's subset head.
   - The SWITCH composes Qwen4's real graphs bitwise. On the RTX 4090 test setup, a torch child graph with a
     device-to-device copy inside a SWITCH body crashes `cuGraphInstantiate` (it passes on the A5000; driver-dependent,
     suspected). Flattening passes on both: each width's graph nodes are copied straight into the SWITCH body, with
     no child graph. On the RTX 4090 the flattened graph is bitwise in tokens and drafts with overlap on and off, its
     overhead +0.008 or +0.033 ms a pass (mean over widths 1–5, two allocations). It holds 62 MiB, against 72–78 MiB for
     the standalone graphs it replaces, and builds and instantiates in ≈ 0.1 s a process.
   - Bar 7 (final; main's c(w) and D5, so the baseline is main at k = 3; geomean over 1K / 4K / 32K, the held-out
     replay of measured drafts primary, p1c's model at κ 1.81 beside it):

     | variant | replay, 1K / 4K / 32K | replay geomean [95%] | model |
     |---|---|---|---|
     | soft stop (pinned) | ×1.040 / 1.054 / 1.040 | **×1.045** [1.033–1.054] | ×1.032 |
     | exact stop (IF nodes) | ×1.077 / 1.078 / 1.068 | **×1.074** [1.062–1.084] | ×1.056 |

     The SWITCH is priced at 0.039–0.044 ms a pass: its overhead in the bar allocation (+0.033; +0.008 in an earlier
     one, which gives ×1.047 / ×1.077) and its graph at the arena's rate. Each 0.01 ms a pass is ≈ 0.1%. The overhead
     differed between the two allocations, and the soft stop's distance to 5% depends on it: the owner's question
     should take it as a range, not a point. The exact stop's IF nodes are priced at 0 (unmeasured). The soft stop's
     point is under 5% with its interval straddling it; the exact stop is over 5% by both estimators: the two variants
     go to the owner with their core lines (bar 7's rule).
   - Core lines, flattening included: the pinned soft stop ≈ 60–100, the exact stop ≈ 85–140. Against core's hard
     invariant of 6,000 lines (`scripts/ci/check_core_loc.py`), from today's 5,884:

     | change | core after |
     |---|---|
     | D9 alone | ≈ 5,904–5,909 |
     | soft stop alone | ≈ 5,944–5,984 |
     | soft stop + D9 | ≈ 5,964–6,009 |
     | exact stop alone | ≈ 5,969–6,024 |
     | exact stop + D9 | ≈ 5,989–6,049 |

     Every combination exceeds the 5,900 escalation line; the exact stop may, and either with D9 may, cross 6,000 (exact
     + D9 likely does), so the
     owner's question includes raising the cap or trimming elsewhere.
   - Part (A) of the proposal, the empty miss pass skipped with its add through a graph conditional node (≈ 10 µs a
     non-fetched layer), is **not bitwise**: `y + (+0.0)` turns a −0.0 hits element into +0.0, so skipping it can
     move outputs.
3. **K3-k3, the draft head requantized** (next bundle, first item; below).
4. **The miss pass, smaller** (from S2):
   - The small sparse grid alone (`mxinO/decode-keep`'s sparse part) saves ≈ 0.09–0.10 ms a pass at k = 2 on the
     A5000 near the GPU (toggled build, item 6's caveat), ≈ 0.9% of the verify graph's span. It reads ≥ 0 on every RTX
     5080 regime, with ≈ 540 lines (≈ 460 of kernel source, ≈ 80 of plumbing). It is worth shipping as part of a larger
     change, not alone.
   - (B), the small grid folded into the dense kernels (a grid-stride loop over (row block, live entry) for a miss
     pass), could do the same in fewer lines. Unsized.
   - (i-a), the empty miss pass's early exit on the device, is estimated at −0.05..−0.075 ms with the split and was not
     measured: it needs its own build.
5. **The resolve split and S1's fork** (kept on `mxinO/decode-keep` and `mxinO/decode-s2`): each reads ≥ 0 on the
   A5000 and at k = 3 on the RTX 5080. Each loses drafting off on the RTX 5080's Flash-Next, where 13% of routes miss:
   (b) 0.983, the fork 0.9988–0.9995. The coordinator ruled out a hit-rate switch; their way back is per lock (item
   6).
6. **C2, per-lock tuned MoE-path options** (a candidate next bundle; the coordinator, 2026-12-18). Rule 1 rightly
   keeps the split, the fork and the sparse grid out of bundle C as unconditional changes. The measured gains depend
   on the regime, and choosing per regime is what locks are for. The proposal makes each part a lock option that
   defaults to off; `tools.tune` A/Bs them per card and model and pins one on only if it reads ≥ 1 in every served
   context cell of the lock, at the arena that lock's budget yields. A change of `max_model_len` or of the arena's
   budget is a re-tune trigger, because the hit rate moves with both. Expected: Flash-Next's locks keep them off,
   Qwen4's turn them on. There is no hit-rate heuristic anywhere.
   - **Evidence**, every reading paired against main:

     | regime | reading | source |
     |---|---|---|
     | Qwen4, RTX 5080 `5.lock` | K 1.0265 / 1.0198, Q 1.0248 / 1.0261 (off / k = 3) | one round: indicative |
     | Qwen4, A5000 near, k = 2 | K +1.3–2.0% as wall clock (+3.6% at k = 0); Q −259 / −242 µs a pass; QP −199 / −217 µs a pass (1.8 / 1.9%) | nsys, both orders, the host shared |
     | Flash-Next, RTX 5080 | loses drafting off: (b) 0.983, the fork 0.9988–0.9995 | — |

     The RTX 3090 and 4090 at served contexts are unmeasured. **Caveat:** most of these readings come from toggled
     builds (`0f3c3c53`'s local switches). The real `mxinO/decode-keep` tree (R) reads −144 / −144 µs a pass (both
     orders) against toggled K's −191 / −161 (one order: R − K +46 / +21 µs). The toggled build with every part off
     reads +22 / +24 µs against main (arm A, both orders), so it is not main-equivalent. Real and toggled readings
     differ by up to ≈ 0.05 ms a pass, direction unresolved (R's process also ran shared kernels ≈ 0.6% slower);
     C2's evidence must be re-taken from real trees.
   - **Cost:** keep S2's code (≈ 540 lines, ≈ 460 of them kernel source, and the hooks, from `mxinO/decode-keep` and
     `0f3c3c53`); the tune stage; a re-tune and lock round on every card. Core lines expected 0.
   - **Risk:** the RTX 4090 and 3090 may land near the A5000's +1.3–2%.

**Deferred** (recorded, not built):
- **Width-invariant verify kernels** (owner follow-up; ruling 1): bitwise identity of speculative to plain greedy
  decode. Routed experts at T = 1 on the one-warp tree, HC on one path for every T, one in-house bf16 GEMV, the MTP
  projection on mmvq. 10–20 days, 0 to −3% decode, every Qwen4 lock re-pinned. **It carries D3 (1)** (coordinator,
  2026-12-18): once outputs may move, HC's verify computes rstd once for every T with explicit round-to-nearest
  arithmetic (`div.rn` / `add.rn`, no contraction left to ptxas) and folds `_down_sum` into `_down_gemv` (S4's patch
  and the SASS of today's `_down_sum` showing both contraction choices in one kernel, `local/tmp/bundle-c/build/s4/`);
  ≈ −0.25 ms a pass on the RTX 3090.
- **Toolchain and traces** (a separate finding, S4): Triton emits `div.full.f32` + `add.f32` without `.rn`, so ptxas
  picks the FFMA contraction per compiled copy, and a Triton or ptxas upgrade can change HC's (and any such kernel's)
  traces with no source change. What the locks pin: `uv_lock`, the hash of the runtime closure's `uv.lock`
  (`core/holon/core/plans.py:40, 137, 178`), which fixes Triton's exact version and so its bundled ptxas, and
  `plans.diff` reports a change (`plans.py:223`); the class `cu130-torch2.11` names the CUDA major and torch minor. Not
  pinned: a `TRITON_PTXAS_PATH` in the user's environment, which makes Triton use another ptxas; and the `nvcc` that
  builds kernels.ggml_cuda's extension (found on `PATH` or `CUDA_HOME`, `kernels/ggml_cuda/extension.py:90`), whose
  version the lock records only as the class's CUDA major. Follow-up (not this bundle): record both in the lock (or
  refuse an override), so a toolchain change is a lock diff.
- **The rewind beside the drafter (D2)** (coordinator, 2026-12-18): built bitwise on `mxinO/decode-s3` (`1aea9932`,
  `35c75586`), kept unmerged. Finding: GDN's `_replay` fills the GPU for ≈ 0.2 ms, so the drafter's second kernel waits
  a median 185 µs for it; plain stream overlap cannot recover it (0.010–0.029 ms a pass); stream priorities or a
  different tail structure can. Revisit inside option 4's SWITCH tail if option 4 goes ahead, or in the
  width-invariance follow-up.
- **HC verify's hoisted loads (D3 (2))** (coordinator, 2026-12-18): built at groups of 2 rows, bitwise (SASS of v1 and
  v2 over the 16 specializations the locks compile: no contractible multiply-add pair and no division in either, float
  op counts equal to the PTX's; L0 and memcheck clean), but off the critical path: `_down_gemv`'s kernel time −0.028 ms
  a pass, the verify graph's median span 11.101 → 11.112 ms. Register pressure bounds the group: 2 rows 222–255
  registers, 0 spills; 4 rows 245–255, 8 of 16 specializations spill (up to 24); 8 rows 255 in all, 36–122 spills (T =
  16: 55.7 against v1's 29.6 µs). The patch and the SASS are kept (`local/tmp/bundle-c/build/s4/`). Worth revisiting
  only where HC's verify is on the critical path, e.g. with the width-invariance follow-up's one-path HC.
- **The sub-step prologue batched** (phase 1's option 2 (b)): needs the drafter's sub-step offsets declared up front
  (`api/batch.py:178`; MTP passes i, dflash 0) and re-stacked buffers to save launches; with step glue as kernels
  (phase 1's O4, core + 30–60), past the core's cap: for the owner.
- **The MTP head's glue fused** (option 2 (c)): its norms and out are injected units (`std/holon_std/spec/mtp_head/
  units.py:64-77, 103-114`); fusing them is a level-3 composite that needs an owner proposal (`docs/design.md` ≈ 794).
  Worth ≈ 0.03–0.06 ms a sub-step.
- **The draft head requantized** (bounded; + 286 MB of arena on the RTX 4090): the named first item of the next bundle
  (K3-k3), the lever aimed at the RTX 4090's MTP cells at 1K and 4K; it reuses S5's κ tables and c(w) (D4). On the
  RTX 4090 misses cost more than on the RTX 3090 (hit rate 0.990–0.993, a gather of 27.9 µs a layer, the GPU waiting
  on expert_io 177–291 µs a pass; §2.1): K3-k3 predicts both the head's bandwidth saving and the stall reduction from
  the higher hit rate the freed ≈ 286 MB buys (coordinator, 2026-12-18).
- Producers writing q8_1 (phase 1's O2, −0.10..−0.15 ms), GDN's lazy commit (O6, subsumed by D2, deferred with it).
- **`holon_tools propagate` has no `--auto`** (ease of use; S5's and the cluster runner's dry runs, 2026-12-18): its
  snapshot runs need a hand-set `--host-memory`, against the rule that auto defaults just work and manual flags are
  overrides. A small follow-up, not this bundle: take `--auto`'s budget by default.
- Miss-policy work: its ceiling is ≤ 0.2 ms (RTX 3090) and ≤ 0.5–0.7 (RTX 4090), mostly VRAM.

## 10. Review log

**Round 1** (rev 1; A 4 majors / 4 minors, B 5 / 6, C 6 / 11):

| finding | change in rev 2 |
|---|---|
| A-M1, B-M1: the hits and miss passes share ggml_cuda's engine-wide workspaces | D1 (a): the `lanes` term (`lane=1`, own workspaces for every buffer a call writes); plant with a device sleep |
| A-M2: exclusive tiers' SSD misses land on the main stream after the fork | D1: non-exclusive split calls only |
| A-M3, B-M2: `moe_resolve@2` never reaches the locks (they bind `moe_resolve.lfu@1`) and a new version needs approvals | D1 (b): an optional `split_policy` capability of the existing contracts; no binding change |
| A-M4, C-m1: D3's last arriver cannot see `sq` | D3 (1): per-tile `sq` copies, the ticket's ordering stated |
| B-M3, A-m4: a drafter-only declaration cannot be sound; PLE's `_wide` lifetime | D2: both sides declare; the core's guards; PLE keeps `_wide`; slot objects stay in series |
| B-M4, A-m3, C-m10: D2 (b) needs declared offsets and passes the cap | D2 (b) deferred (§9) |
| B-M5: D2 (c) fuses injected units | deferred to the owner as a composite (§9) |
| C-M1: Holon/Strata noise under-estimated; 4K base mis-set | bar 2: pooled statistic, spans 0–15, 6 rounds; main as a third arm; 4K base 0.904; floors re-placed for the coordinator |
| C-M2: prefill cells lost bundle B's noisy-cell rule | §1: carried over, with the RTX 4090's paired 1K statistic |
| C-M3: the clock rule voided power-capped sessions | §1: bundle A's rule word for word |
| C-M4: the tiny model cannot run D3; batch 2; split unstated; vacuous plants | §8: D3 by L0 at real shapes; two sequences, split on, the trace asserted to contain misses, admissions and holds |
| C-M5: mmvq/mmq switch; expert types | D1 (a), (c): mmvq widths only; bar 5: every lock's expert type at T = 1..16 with the limit ± 1 |
| C-M6: bar 7's verdict, baseline and reading | D4: pinned variant, baseline max(k = 3, D5), held-out fit, k = 4 tap, D5 by A/B, graph memory as misses; bar 7: geomean reading proposed, straddle escalated |
| A-m1: zeros for null entries; T = 1's tree spans warps | D1 (a) sparse path |
| A-m2: `policy` must not write `slots`; single-launch wording; plant bits; citation | D1 (b) |
| A-n1..n4 | bar 4 (a) diagnostics; §6.1; D3 wording; D1 (d)'s L0 on q8_1 bytes |
| B-m1: attribute convention; abi.txt; three descriptions of the order | §5, D6 |
| B-m2: the toy proof is CPU-only | D2: the CUDA graph test with the toy pair and a plant |
| B-m3: `_worst_step` order | D2: one helper |
| B-m4, C-m9: tests and suite time | §8: extend the existing tests; `slow` marker for per-D cases and plants |
| B-m5: D1's seams missing | §5 |
| B-m6: D5 is not plugin-only | D5 |
| B nits: v1 copy in the test, warm-up, spikes folder, a file the patch creates | D3, D1 (a), header |
| C-m2: stream priorities | D1 (a), D2 |
| C-m3: 4090 scaling | §6.2: × 0.6–0.8; bar 2's main arm measures today's ratios |
| C-m4: equal outputs in every cell | §1 statistics |
| C-m5: plants as races | §6.3: forced orders and device sleeps; an alias check |
| C-m6: memory spec | §7 |
| C-m7: shared-kernel checks | §8 per model, card, contexts and floors |
| C-m8: bar 2b's stale baseline | bar 2b: main and new against S-rec in one session; per-pass defined |
| C-m11, nits | §1 |

**Round 2** (rev 2; A 1 major / 4 minors, B 0 / 6, C 0 / 3; every round-1 finding resolved):

| finding | change in rev 3 |
|---|---|
| A2-M1: `slots` cannot know a fetched entry's miss slot | D1 (b): `policy` writes `miss_slots`, `slots` writes `slots` only; L0 compares both; plant |
| A2-m1: `record_stream` defers frees inside a capture | D1 (a): none beyond the gather's; main-stream order protects the tensors; §7 |
| A2-m2: the miss call could still get the hits pass's scratch | D1 (a): a `lane=1` call takes no caller scratch; the alias check covers scratch |
| A2-m3, B2-m4: down's prepared buffer too small and shared; a bare `prepared=True` | D1 (c): the `Prepared` handle, a buffer of down's own per lane with rows_per_token = top_k; one keyword `q8_out=` |
| A2-m4, C nit: hoisting must not select rows through a tile | D3 (2): constexpr-unrolled groups of 4–8 rows; −0.0 inputs; plant |
| A nit: who stores `rstd` | D3 (1) |
| B2-m1: the guards pass the cap | D2: the shared-module check is the drafter's; core 5,899; the reverse arrangement escalates; R7 |
| B2-m2: nothing bounded a rewinder's reads | D2: the rewinder's clause bounds reads; "outlives the step's tail" |
| B2-m3: plants leaking into std | D1 (b): `split_policy` false under a plant, in expert_io |
| B2-m5: `sparse` on the bulk part | D1 (a): fetched parts only; GLM's pipelined cell in §8 |
| B2-m6: no concurrency term | D1 (b) |
| B nits: intermediate on main; unchanged units listed; D5's separator; fixtures | D1 (a), D1 header, §5, D5, §8 |
| C2: GLM has no RTX 4090 lock | §8: the RTX 5080 lock |
| C2: bar 7 quoted the exact stop's numbers | bar 7, D4: the pinned soft stop's ×1.022 at κ = 2 (D5 predicted); both variants to the coordinator where they straddle 5% |
| C2: the D1 test's drafter and fixture | §8: `drafters.ngram` on `gpu_moe`; D2's Qwen4 pair a new `slow` test |
| C2 odds: RTX 4090 bar 1 at 1.03 (P(fail) 0.13), bar 2 geomean 0.97 (0.68), RTX 3090 geomean 1.00 (0.08) | floors 1.02, 0.96, 0.99 (P(fail) ≤ 0.02 at the low ends), for the coordinator |
| C2 nits: output sizes, 4090 32K 0.985, pooled near-floor rounds, plant mechanics, side allocation asserted | §7, §6.2, §1, §6.3 |

**Round 3** (rev 3; B nothing remaining; A 0 / 1; C 1 / 2; C confirmed bars 1's and 2's odds):

| finding | change in rev 3b |
|---|---|
| C3-M1, A3-m1: `cpu` (and the members' outputs) allocated or freed on the wrong stream | D1 (b): every output allocated on main before the fork; `slots` writes `cpu`; the lifetime list |
| C3-m1: nothing tests the lifetime rule | D1 (b), §6.3: the capture-time overlap check and its plant |
| C3-m2: a silent fallback hides a lost saving | D1 (c): the fused-use counter, asserted in the GPU test |
| C: odds depend on the pooled sd | bar 2: re-check if the first session measures ≥ 2% |
| B3 nits: the handle's key and writer, who wraps, the alias check's home, §5 | D1 (c), §6.3, §5 |
| A3 nits: `split_policy` read per call; the drafter's predicate | D1 (b), D2 |
| C3 nits: bar 7's cell separator, bar 2's full stop | §1 |

**Round 4** (rev 3b, delta check; B and C nothing remaining; A 1 / 0):

| finding | change in rev 3c |
|---|---|
| A4-M1: std.moe stamps a handle gate_up never wrote (pairs whose mmvq limits differ, sm_86) | D1 (c): gate_up stamps its handle only after its mmvq epilogue; std.moe passes it or `h`; L0 plant |
| A4 nits: side-read inputs (`ids`); the zero plan; the citation | D1 (b): read inputs in the list and the check; the zero plan in the contract and L0 |
| B4 nits: the members' contract (zero plan, who allocates); the counter counts host decisions | D1 (b), D1 (c) |
| C4 nit: the lifetime plant makes its own allocation | D1 (b) |

**Round 5** (rev 3c, delta check): A, B and C **nothing remaining**. Nits taken in rev 3d: B's single return value; C's
sm_86-only, NaN-poisoned plant; A's and C's "0 fallbacks" at widths where both instances are mmvq.

**As built — S4, 2026-12-18 05:55Z (coordinator's rulings):** D3 (1) is infeasible bitwise (§4 D3: ptxas contracts
`sq / H + eps` per compiled copy, so any fold's rstd matches today only by chance; Flash-Next's shapes differ on sm_86).
It is dropped and carried to the width-invariance follow-up (§9), with a separate toolchain finding (§9). D3 (2)
continues under a SASS comparison and exhaustive L0. Bar 1's RTX 3090 MTP floor moves from 1.05 to **1.04**, effective
before any bar session: a scope change, not data (the predicted low end fell to 1.052; every other floor already sat
below its low end). No other floor moves. The new predictions:

| | RTX 4090 MTP | RTX 3090 MTP | RTX 5090 MTP | off cells |
|---|---|---|---|---|
| D3's saving (ms a pass) | −0.10..−0.35 → 0..−0.10 | −0.15..−0.40 → 0..−0.15 | −0.06..−0.20 → 0..−0.08 | unchanged (T = 1) |
| bar 1, new / main | 1.07 → **1.056** (1.030–1.083), floor 1.02 | 1.11 → **1.083** (1.052–1.116), floor 1.05 → 1.04 | 1.05 → 1.03 (1.02–1.06), floor 0.99 | unchanged |
| bar 2, against Strata 1K / 4K / 32K | 0.935 / 0.955 / 0.97; geomean ≈ 0.99 (low 0.969), floor 0.96 | 1.046 / 1.061 / 1.071; geomean ≈ 1.02 (low 0.9985), floor 0.99 | — | unchanged |

**S1's code review** (same panel; round 1: A 0 majors / 1 minor, B 0 / 3, C 0 / 4; round 2: all three nothing
remaining; merged into `mxinO/decode-path`, 2026-12-18). Changes from the design as built: `lanes` an int (the most
tokens a lane-1 call takes) instead of a contract constant; a lane-1 call's inputs are "kept alive and unwritten until
the join, a prepared handle's buffer included", and a lanes instance takes and writes `out=`; the experts' prepared
q8_1 in a buffer of their own (F0, coordinator: no write during a concurrent read, not even of identical bytes); the
split return a NamedTuple; the GPU test asserts the fork's streams, no side-stream allocation, and no write on any other
stream to a side-stream input in the window (F8 fired on every call with F0 reverted). Test time: the split id costs
+1.9 s in the default run (in-suite, 2 engines instead of 3; ≈ 0.17% of the suite), accepted by C within bar 9; S2
extends this id without adding engines. The locks naming kernels.ggml_cuda, std.moe and std.tiered now differ from the
branch (`check_locks --release`), as expected until S6's propagation round.

**As built — S4 (2), 2026-12-18 ≈ 07:40Z (coordinator's ruling):** D3 (2) is bitwise but does not ship: the dev A/B
cannot resolve 0.02 ms (a control arm with main's arithmetic read 2–3% faster than main: session noise ≈ 15× the
bar), and nsys shows the kernel saving (≈ 0.028 ms a pass) not reaching the verify graph's span. Its cost (a 2-row
variant across 16 specializations and their L0 on three SMs) is not worth it. D3 is closed; the patch and evidence go
to §9. §6.2 is re-issued with D1 alone; the low ends do not move (D3's was 0), so R8 stands and no floor moves. **Bundle
C is D1 (S1 + S2) plus step 0 / D5.** The same noise governs S1's keep-or-drop: judged at S2's close on nsys
critical-path spans with enough passes to resolve 0.02 ms (§4 D1 (a)).

| | RTX 4090 MTP | RTX 3090 MTP | RTX 5090 MTP | off cells |
|---|---|---|---|---|
| D3's saving (ms a pass) | 0..−0.10 → 0 | 0..−0.15 → 0 | 0..−0.08 → 0 | 0 (unchanged) |
| bar 1, new / main | 1.048 → **1.043** (1.028–1.059), floor 1.02 | 1.072 → **1.065** (1.049–1.080), floor 1.04 | 1.02 → 1.016 (1.01–1.02), floor 0.99 | unchanged |
| bar 2, against Strata 1K / 4K / 32K | 0.923 / 0.943 / 0.961; geomean ≈ 0.986 (low 0.968), floor 0.96 | 1.029 / 1.044 / 1.050; geomean ≈ 1.012 (low 0.997), floor 0.99 | — | unchanged |

**As built — S3, 2026-12-18 06:40Z (coordinator's ruling):** D2 is bitwise (snapshot byte-identical, 567 steps) and its
plants fail, but it saves 0.010–0.017 ms a pass at 1K and 0.029 ms at 32K in nsys (A5000, k = 2), under its 0.03 ms
line: GDN's replay fills the GPU, so the drafter's second kernel waits ≈ 185 µs. The reverse arrangement needs core
lines past the cap. D2 is dropped and its branch kept (§9); its docs (D6's rewind-order part) go with it; S3's
Flash-Next check is skipped. §6.2 is re-issued without D2's −0.03..−0.15 ms, before any bar session. **The floors are
frozen**: a predicted low end under a floor becomes a named risk (none does, R8), and a miss is reported as a miss. Dev
A/Bs on the A5000 carry ≈ 2% round-to-round noise, so step closes attribute by nsys per-pass splits; the bar sessions
on the consumer cards stay the gate. C's odds are not re-run: the low ends move by ≤ 0.003 on bar 2 and stay above bar
1's floors.

| | RTX 4090 MTP | RTX 3090 MTP | RTX 5090 MTP | off cells |
|---|---|---|---|---|
| D2's saving (ms a pass) | −0.03..−0.13 → 0 | −0.03..−0.15 → 0 | −0.03..−0.12 → 0 | 0 (unchanged) |
| bar 1, new / main | 1.056 → **1.048** (1.028–1.069), floor 1.02 | 1.083 → **1.072** (1.049–1.098), floor 1.04 | 1.03 → 1.02 (1.01–1.04), floor 0.99 | unchanged |
| bar 2, against Strata 1K / 4K / 32K | 0.927 / 0.947 / 0.965; geomean ≈ 0.99 (low 0.968), floor 0.96 | 1.036 / 1.051 / 1.057; geomean ≈ 1.015 (low 0.997), floor 0.99 | — | unchanged |

**As built — S2 and the stop rule, 2026-12-18 ≈ 12:45Z (coordinator's rulings).** D1 was built in full on
`mxinO/decode-s2` (`0f3c3c53`): bitwise, with L0 and memcheck clean and the plants failing. On the A5000 (k = 2,
1K / 32K) it saved 0.16 / 0.20 ms a pass. That is under the stop rule's 0.24 ms line, so the rule fired. These
readings ran with the store far from the GPU (below); near it, D1 as built composes to ≈ −0.20 / −0.21 ms (K's
−184 / −159, the fork's −63 / −69, (c)'s +44 / +22), still under the line, so the verdict stands. nsys per part, far
(paired verify spans, toggles local only, each part toggled on the full build, (c) on):

| part | µs a pass, 1K / 32K | against its claim |
|---|---|---|
| (a) the small sparse grid | −140 / −133 | met |
| (b) the resolve split | −81 / −45 | a third |
| S1's fork | +42 / +112 | fails its rule |
| (c) the q8_1 epilogue | +176 / +241 | costs |
| (d) the router trim | 0.73–0.93 µs a layer, measured | under its 1 µs line: not built |

Ruling (ii): keep the sparse grid and the split, and remove the fork and (c) completely (`mxinO/decode-keep`,
`c06847e6`, core 5,884). **The lesson** (from the far readings; the fork's part is overturned near the GPU, below):
phase 1's model priced per-layer fixed costs on the average layer and ignored contention on fetched layers. There the
zero-copy gather shares SMs and bandwidth with the hits pass: far, gate/up's 48 µs became 109 µs beside it, and the
fork's overlapped miss pass slowed the hits pass by about as much as it hid. Near the GPU the fork saves 63–114 µs a
pass, mostly on the layers that fetch nothing (the final matrix). What stands: predictions model fetched and
non-fetched layers apart, with a measured contention term, and are read in the regime they will serve.

**The far / near finding, 2026-12-18 ≈ 14:00Z.** On the A5000 the fetched layer's gather was bimodal per process,
and its cause is host memory placement relative to the GPU (§9 item 1). dt1–dt3 had run far. dt4 repeated the arms
with the store near the GPU, both orders (µs a pass, k = 2, 1K / 32K; negative saves):

| reading | far (dt3) | near (dt4) | |
|---|---|---|---|
| the sparse grid (KP − M) | −90 / −86 | −86 / −89 | confirmed |
| the split on it (K − KP) | −93 / −70 | −95 / −70 | confirmed; break-even fetched share 0.17 / 0.15 |
| (ii) against main (K − M) | −180 / −155 | −184 / −159 | confirmed |
| the fork | +42 / +112 (dt1: off the full build, (c) on) | −63 / −69 (Q − K, (c) off) | **overturned**: the fork saves; its far reading with (c) off was never taken |
| (c) | +176 / +241 (dt1: off the full build, the fork on) | +44 / +22 (F − K, the fork off) | costs in both; the sizes differ in configuration as well as placement |

Process position moves a pass by up to ±50 µs, so every pair runs both orders. As wall clock (near, 3 rounds), K / M
read 1.020 / 1.013 at k = 2 and 1.036 / 1.036 at k = 0 (1K / 32K). Nothing from the far runs carries forward
unconfirmed.

**The final matrix** (coordinator, ≈ 15:27Z; rule fixed before the numbers, §4 D1). Arms M, MM (main twice),
K (sparse + split), KP (sparse), Q (fork + sparse + split), QP (fork + sparse), DFS (fork + split, dense), DP
(fork, dense) and A (no part on, the branch's untoggled code). Q, QP, DFS and DP restore the fork with the experts'
own q8_1 buffer. The early exit (i-a) was not cheap to toggle (its own build) and was skipped by the rule.

Rule 1 on the RTX 5080 (Flash-Next, 0.866 hit rate, ctx 4K; with / without; noise ≈ 0.03%; capture counts confirm
each part ran). As applied, a part fails where it reads below 1 by more than the noise, so the sparse grid passes at
k = 3 at 1.0000 without paying, and the fork fails at 0.9995 (≈ 1.7× the noise) as at 0.9988 (≈ 4×):

| part | pair | drafting off | k = 3 |
|---|---|---|---|
| (b) the split | K / KP | **0.9828** | **0.9930** |
| the fork, with (b) | Q / K | 0.9951 | 1.0015 |
| the fork, without (b) | QP / KP, DP / A | **0.9988**, **0.9995** | 1.0034, 1.0020 |
| the sparse grid | KP / A, QP / DP | 1.0082–1.0086, 1.0074 | 1.0000–1.0001, 1.0014 |
| (c) the epilogue | N / Q | 0.9907 | 0.9461 |

Qwen4's `5.lock` on the same card (hit rate 0.96; one round, so indicative only) shows the regime contrast. Every part
but (c) pays there, except the fork beside (b) drafting off: (b) K / KP 1.0099 / 1.0144, the fork Q / K 0.9983 / 1.0062
and QP / KP 1.0031 / 1.0060, the sparse grid KP / A 1.0191 / 1.0054, (c) 0.9870 / 0.9907. The sets against main read K
1.0265 / 1.0198 and Q 1.0248 / 1.0261. The split and the fork pay where misses are few and lose where 13% of routes
miss.

GLM's RTX 5080 lock takes neither the split nor the sparse grid: its parts go through the ring path, and the sparse
grid needs the exclusive staged path. So GLM "does not exercise" them, and the D1-as-built run against main there
(0.982) was the fork and (c) alone. Every set holding (b) or the fork fails rule 1, which leaves KP. On the A5000
near the GPU at k = 2 (nsys, paired verify spans, both arm orders averaged; µs a pass against main, 1K / 32K; a pass
is ≈ 10.9 / 11.6 ms):

| arm | 1K | 32K | |
|---|---|---|---|
| QP (fork + sparse) | −199 | −217 | 1.8 / 1.9%; out by rule 1 |
| Q (fork + sparse + split) | −259 | −242 | 2.4 / 2.1%; out by rule 1 |
| K (sparse + split), one order | −191 | −161 | out by rule 1 |
| D (fork + split, dense) | −165 | −146 | out by rule 1 |
| R (`mxinO/decode-keep`'s real tree: sparse + split) | −144 | −144 | 1.3 / 1.2% |
| KP (sparse) | −98 | −102 | 0.9 / 0.9% |
| DP (fork, dense) | −14 | −7 | |
| A (the toggled build, every part off) | +22 | +24 | not main-equivalent |
| MM (main again) | −14 | −3 | the session's noise |

QP's saving comes from the 94 / 92% of layers that fetch nothing (1K / 32K): main runs an all-null miss pass after the
hits on each, and QP runs it, sparse, beside them (−5 to −6 µs a layer). With the dense kernel there (DP) it contends
and nets ≈ 0. R reads 46 / 21 µs slower than toggled K in the one order both ran, with the same kernels and counts; R's
process ran every shared kernel ≈ 0.6% slower, a per-process effect. Every arm overlapped other dev work on the host,
and the second order's K run was lost (below), so these are for the record and for C2 (§9), not a verdict. KP alone
brings ≈ 0.9% of the verify span. The rule fixed before the matrix (≈ 15:27Z) selects KP: it passes rule 1 and is the
fastest set left. Declining it is the coordinator's value judgement against bar 1 (provisional at 16:24Z), not that
rule's result. The line for bringing a part back (≥ 1.5% at k = 2 on the A5000 and ≥ 0 on every RTX 5080 regime)
was set with that judgement (16:24Z), KP's size already known from dt4, and extended to the then-unmeasured QP and DP
at 16:28Z. Near
the GPU, D1 without (c) (Q) cleared the stop line and fell to rule 1.

**One raw file lost (an incident, 14:16:46Z).** dt4's first arm overwrote dt3a's main-arm `.nsys-rep` through a
copied output path. The sqlite export that every dt3a table came from is intact, so dt3a stands. The run script now
refuses an existing or foreign output path. **A second, at 18:04:45Z:** the matrix's order-b K run (k = 2) was lost
when its nsys failed to start (`sem_open`), 41 s after another nsys session began on the same host. K stands on order
a and dt4's both-order reading. Since then each host runs one nsys session at a time, under a local lock file.

**Code review of `mxinO/decode-keep`** (same panel, `c06847e6`; A 0 majors / 1 minor / 5 nits, B 1 minor / 2 nits,
C 1 major / 2 minors / 3 nits). C-M1 was the sparse kernel's gate (already covered). Fixed in `df52322a`: B-m1 (the
experts' FP4 f32 copy shared with QLinear's by name), the name-disjointness test n2, C-m2 (−11.8 s of test time), and
the nits. A-m1, stale design text, is this rev. One gap was recorded, not fixed: C-m1's `record_stream` plant is not
caught, and it guards (b), which does not ship. B-m1 and n2, and the q8_1 overlap the S1 review had found on main
(F0), go to main as the closing head's fixes.

**Code review of the closing head** (same panel, `9b1daeee..c7175d3b`): A, B and C report nothing remaining. They
checked that no buffer the experts bind on the main stream is bound by a dense linear on `ffn.fork`'s side stream, in
either activation mode, and that the `Prepared` generations stay sound per buffer. Every new test fails on main. The
optional nits are left for a later round, because any change to `plugin.py` re-outdates the locks just propagated:
- the down instances' unread q8_1 key (A-n1, C-n2);
- the prepared stamp taken from the handle's buffer (B);
- `plugin.py:17`'s "every instance" should read "every dense instance" (C-n1);
- a test label (A-n2);
- whether the recorder L0 adds anything beside n2 (A-n3).

**The close, 2026-12-18 17:29Z (coordinator's final ruling).** Bundle C closes on the fixes-only path, bars not met.
`mxinO/decode-fixes` (`c7175d3b`, from main) carries:
- the experts' prepared q8_1 in a buffer of their own. Under `std.ffn.sum`'s fork, a shared expert's dense
  `prepare_input` rewrote the buffer the experts' gate/up read on the main stream: the same bytes, but a write during
  a concurrent read. A unit L0 records each prepared buffer's writes and reads by stream, and it fails on main;
- the experts' native FP4 f32 copy in a buffer of their own (B-m1), with the name-disjointness check that fails on
  main;
- +121 −17 lines in `plugin.py` and the tests; core, contracts and `vendor.patch` untouched.

The snapshots are main's (k = 2 `414099bf`, k = 0 `037a3b75`). A variant, `mxinO/decode-fixes-alt` (`3efba7eb`),
moves the dense linears' buffer instead. The choice, in the order it happened:
1. The final ruling's gate (17:29Z): ship X if no cell reads under 0.999 against main on the RTX 5080's Flash-Next
   and Qwen4.
2. X read 0.9989 on Flash-Next drafting off (rounds 0.9985 / 0.9992) and 0.9995 at k = 3, failing the gate by one
   round's spread. In both Flash-Next sessions, round 0's fix arm also missed 0.02% more routes with identical tokens.
3. The coordinator ruled X out (17:45Z) and Y to ship if it read ≥ 0.999 in both modes on Flash-Next and Qwen4.
4. The coordinator then set ≥ 0.998 in every cell with no added work (17:55Z), after X's Flash-Next cell and before
   Y's and Qwen4's readings, and X on a tie (18:36Z) after Y read the same on Flash-Next.
5. nsys on the A5000 (18:14Z) showed X adds nothing: kernels per pass (1,621 at k = 2, 1,474 at k = 0), quantize
   launches (241) and their time equal main's, and the paired verify span reads 6–9 µs faster than main's.
6. Readings (2 rounds, equal tokens; drafting off / k = 3): Flash-Next 0.9989 / 0.9995 for X and Y; Qwen4
   0.9992 / 0.9996 (X) and 0.9991 / 0.9994 (Y); Y / X in one session 0.9998–0.9999.

So the shipping line is a judgement made after X's first reading, recorded as one. It rests on X adding no work and
on Y, the same fix on the other side, reading the same. The ≈ 0.1% on the RTX 5080 is attributed, not measured, to
layout (the extra 18 KiB workspace moves later offsets by a few KiB). It is the price of closing a real
write-during-read race.

The A5000 A/B was fixed before it ran: no cell under 0.998. Conditions: the store near the GPU, every process's
gather fast, 3 rounds in both orders, tokens equal, no other GPU work (another agent's CPU-only analysis overlapped
its first ≈ 8 minutes). X / M read 1.0013 / 1.0004 at k = 2 and 0.9989 / 0.9999 at k = 0 (1K / 32K); k = 0
at 1K read ≈ −0.1% in all three rounds, the RTX 5080's size. Y / M read 0.9999 / 0.9993 at k = 2 and 0.9936 / 0.9962 at
k = 0, every k = 0 round under 0.998, with the same kernels as main. That host-side gap is unresolved, but it would
have failed Y, so on the A5000 the two were not tied. The first A/B overlapped other dev runs and is void as a
verdict.

The value judgement against bar 1 is stated as such: the sparse grid's ≈ 0.9% of the verify span cannot meet floors
of 1.02 and 1.04, so shipping it alone was weighed against its ≈ 540 lines and declined. That was a judgement, not a
rule fitted to the data.

## 11. Record

**The closing head** (`mxinO/decode-close`): main `9b1daeee` plus `mxinO/decode-fixes`' two commits (`8292a993`,
`c7175d3b`), these docs and the propagated locks. Core 5,884, ABI
unchanged.

| # | Bar | Result |
|---|---|---|
| 1 | Faster than main | **Not met.** No speed change ships: the closing head against main reads 0.9989–1.0013 (A5000, k = 2 and k = 0) and 0.9989–0.9996 (RTX 5080, Flash-Next and Qwen4). The sparse grid's ≈ 0.7–0.9% could not meet the floors; declining to ship it alone is a value judgement against bar 1 (§10 "The close") |
| 2, 2b | Against Strata; the RTX 5090's per-pass gap | Not run: the head decodes at main's speed, so main's README figures stand |
| 3 | No regression elsewhere | Qwen3-30B-A3B Q4_K_M on the RTX 5080 (main's newest lock, `--auto`, corpus v1, tokens equal, screens steady): decode 1.0001 (1K, 9 rounds) / 0.9999 (32K, 3), prefill 1.0031 / 1.0003, **pass**. The 1K prefill cell was noisy (its first 3 rounds' sd ≈ 1.2%), so it ran 9 rounds by §1's rule: 0.98–1.03, median 1.0031, mean 1.0029. Flash-Next and Qwen4 on the RTX 5080: 0.9989–0.9996 (§10 "The close"): **pass** (floor 0.99); the ≈ 0.1% residual is attributed, not measured, to layout |
| 4 | Exact | (a) every current lock naming kernels.ggml_cuda advanced at `c7175d3b` with a byte-identical trace (below); (b), (c) not re-run: every trace is byte-identical to main's; (d) the fixes' checks fail on main and pass at the head |
| 5 | L0 and memcheck | ggml_cuda's L0 at `c7175d3b`, slow cases included: sm_86 361 pass / 10 skipped (the affected set), memcheck 0; sm_89 354 / 11, memcheck 0 (both ggml_cuda scripts); sm_120 350 / 3 (the same skips as at `0f3c3c53`: sm_86-only limits, no SwiGLU in mmq's store) |
| 6 | Memory | §7: 18 KiB a q8_1 key; the FP4 copy 0 B at the locks' budgets; the snapshots' pools and device bytes equal main's |
| 7 | Step 0 (D4) | Reported (§9 item 2): over main at k = 3, the soft stop ×1.045 [1.033–1.054], the exact stop ×1.074 [1.062–1.084]; opposite sides of 5%, both to the owner with their core lines (≈ 60–100, ≈ 85–140) |
| 8 | Docs | `docs/plan.md`'s Qwen4 status and row 3, the README's RTX 3090 and 4090 caveats (D6) |
| 9 | Generality and size | core 5,884, no core change; `run_all.sh` rc 0; `check_locks.py --release` passes (newest locks pin this tree; the superseded build's successors current); the new test ids add ≈ 0.45 s; the shared `q4k_layer` fixture (a one-time build of 3.5–4.6 s) replaces main's three E = 128 layer builds, ≈ 7–9 s saved, so the default run is shorter by construction and the suite-time A/B was not run |

**Propagation (S6, at `c7175d3b`).** `holon_tools propagate` from each lock, on its own trace set, 3 snapshot runs,
the auto host budget. Every verdict was "advance": engine and sites equal, the trace byte-identical; no `--approve`.

| card | advanced |
|---|---|
| RTX 3090 | Qwen3-30B-A3B Q4_K_M 27 → 28, Qwen3-8B Q4_K_M 26 → 27, Qwen3.8-27B 28 → 29, Qwen4 4 → 5 |
| RTX 4090 | Qwen4 5 → 6, Qwen3-8B Q4_K_M 24 → 25, Qwen3-8B NVFP4 27 → 28, Qwen3-30B-A3B Q4_K_M 32 → 33, MXFP4_MOE 27 → 28, NVFP4 28 → 29, Qwen3.8-27B 30 → 31 |
| RTX 5080 | Flash-Next IQ2_XS 26 → 27, Qwen3-8B NVFP4 29 → 30, GLM 21 → 22, Qwen3-30B-A3B Q4_K_M 26 → 27, UD-IQ3_XXS 33 → 34, Qwen3-8B Q4_K_M 34 → 35, UD-IQ3_XXS 34 → 35, Qwen3.8-27B 33 → 34, Qwen4 5 → 6 |
| RTX 5090 | Flash-Next IQ3_S 26 → 27, Qwen3-30B-A3B Q4_K_M 27 → 28, Qwen3-8B Q4_K_M 26 → 27, Qwen3.8-27B 27 → 28, Qwen4 6 → 7, GLM 21 → 22 |

- The superseded Qwen4 build `@1de1def5` (four locks, one a card) is refused by `propagate`, and no lock is written:
  its locks pin `qsa_index`, `qsa_select` and `state_copy` versions the tree no longer builds, since bundle B. A
  superseded build is exempt from `check_locks`; its successor `@b0d5080f` advanced on every card. Never forced.
- `--verify` ×3 at `c7175d3b` matches the stored trace on the RTX 3090 (Qwen4 4.lock: three runs of `4e38ebd5…`) and
  the RTX 4090 (Qwen4 6.lock). The tool's own line prints "DIFFERS" for the RTX 3090 run, and that is expected:
  `kernels.ggml_cuda`'s source pin moved (the fix itself), one of the fields allowed to move, and nothing else did.
- Flash-Next propagates by the flags path (bundle B's known `--from` crash with packs). One RTX 5090 run was lost to a
  GPU fault; the rerun passed.

**Why the bars were not met**, in one place:
- D2 and D3 were bitwise but did not reach the critical path (§10).
- D1's model priced fixed costs on the average layer and missed the gather's contention on fetched layers. As built it
  saved under its stop line, far from the GPU and, composed, near it.
- Of D1's parts, only the sparse grid survives every regime. It is worth ≈ 0.9% of the verify span, and the coordinator
  judged that not enough to carry bar 1 or to ship alone.
- The width (option 4) and the draft head's bytes (K3-k3) remain the levers for the RTX 4090's MTP cells (§9).

**Branches kept with their evidence:**
- `mxinO/decode-path` (the design's history; S1 merged);
- `mxinO/decode-s1`, `mxinO/decode-s2` (D1 in full, `0f3c3c53`), `mxinO/decode-s3` (D2), `mxinO/decode-s4` (D3);
- `mxinO/decode-keep` (`df52322a`, (ii) reviewed);
- `mxinO/decode-fixes`, `mxinO/decode-fixes-alt`.
