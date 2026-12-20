# v1 — Per-temperature fixed k: the draft count of requests at temperature 1

Status: **measured; round 2 passes (check 1 run 2); joins the propagation round** (2026-12-20). Round 1: B1 and B3
pass; B2 fails as pre-registered on its layout half (§8), which round 2 replaces with check 1 and the tune's guards
(§9). The design (rev 2) is unchanged below: §4's bars, method and validity rules and §5's predictions were
fixed before any measurement; every round-1 tap ran from the design's commit (b6121f49), check 1 from 670a835c.

**Why.** Bundle D measured Qwen4-35B-A3B (UD-Q4_K_XL, MTP drafter) on the RTX 4090's lock with direct taps over full
spans, priced with that card's c(w) and sampler cost:
- At temperature 1, k = 2 for every context beats the shipped k = 3 by ×1.041 [1.024, 1.055]. With k chosen per
  context (2 / 2 / 1) the gain is ×1.044.
- Greedy is best at k = 3.

`std.spec.fixed_k` serves one draft count a card. This note gives requests at temperature 1 and above their own count.
It changes std, the tools and the bench only: no core line, no lock (the shared propagation round tunes the locks).

## 1. Mechanism (`std.spec.fixed_k`)

**D1. What the policy sees, and the class.**
- `DraftPolicy.k(seqs)` gets the running `holon.api.Seq`s, each with its `SamplingParams`. So the temperature is read
  through the ABI as it stands.
- The class **`t1`** is `temperature ≥ 1.0`, filtered or not (top-k, top-p, min-p).
- A request with T ≥ 1 and top-k 1 samples one token, as greedy does, but is classed `t1`. It is rare, and it gets a
  k only slightly off its best.

**D2. The option.** `spec.k` keeps its grammar and adds one optional part:

```
spec.k = <table> [ ";t1=" <table> ]        <table> = <k> | <rows>:<k>,<rows>:<k>,…
```

- `"3"` and `"1:3,3:2"` keep their exact meaning: one table, every request.
- `"3;t1=2"`: k = 3, but a step whose running requests are all at T ≥ 1 takes 2.
- `"1:3,3:2;t1=1:2,3:1"`: each class keeps its per-rows table.
- A class named twice, or another class name, is an error at build. Each table keeps its own rules.
- The CLI splits `key=value` at the first `=`: `--plugin-options 'spec.k=3;t1=2'`. A lock's TOML string holds the
  value as is.
- The class is named by its bound, so a class for lower temperatures (§6) can sit beside it without redefining it.

**D3. A step's class, and mixed batches.**
- One k per step: every verify row has one width (the ABI's contract).
- The `t1` table applies only when every running request is at T ≥ 1. A step with any other request (greedy, or a
  lower temperature) takes the first table.
- So a request below T = 1 never changes: it takes today's k in every batch, the same text and the same speed.
- And a `t1` request never does worse than today: in a mixed step it gets today's k.
- Mixed steps are rare where this matters: the 24 GB offload locks run at `max_seqs` 2.

**D4. `ks()`, `max_draft_tokens` and the fallback.**
- `ks()` is the union of both tables' k, plus 0 with a fallback, so the engine captures each width either class can
  answer (`Engine._widths`). An extra width costs its graph pool out of the expert cache: B2 measures it.
- `max_draft_tokens` must hold the larger k.
- `spec.fallback` (per request, regardless of class) still turns the step's k to 0 when every running request is
  dry, after the class's k is chosen.

**D5. Why the class is T ≥ 1.** Bundle D's fixed-k reads at k = 2 over k = 3:

| setting | read | ×, k = 2 over k = 3 |
|---|---|---|
| T = 1 | direct | 1.041 |
| T = 1, top-p 0.9 | replay | 1.019 (direct about ×1.03–1.04: the replay understates narrow k by 2–4%) |
| T = 0.7, top-p 0.9 | replay | 0.988 (direct ≥ about ×1.01: the bias grows with acceptance) |

- At T ≥ 1, filtering does not change the choice.
- Below T = 1 the gain shrinks toward greedy's (k = 3 best), and there is no data between 0 and 0.7.
- So requests below T = 1 keep today's k: their ratio is 1.000 by definition. Covering them is a measured follow-up
  (§6), not a default.

**Pre-registered remedy R2.** If B3 (T = 1 with top-p) fails, the class becomes T ≥ 1 *and unfiltered*:
- "Filtered" is `top_k > 0 or top_p < 1 or min_p > 0`, the predicate `std.sampling` uses (`Sampler.admit`). Top-k 1
  counts as filtered.
- It is one predicate line plus its tests, and needs no re-measurement: the excluded requests run at today's k.

**Considered, not taken.**
- **Every sampled request (T > 0).** It would serve k = 2 to near-greedy temperatures with no data.
- **A context-length key** (k by prompt length; `prompt_len` is static per request, so overlap cannot move it). It is
  std-only, graph-safe and small, but it fits span content, not context length:
  - k = 3's tokens a pass are 1.92 / **2.28** / 1.72 at 1K / 4K / 32K: the 4K spans are simply more predictable text;
  - the k3 / k2 cost ratio is flat (1.123 / 1.126 / 1.134);
  - in-sample the gain over one k is +0.2–0.3% (×1.044 per context against ×1.041; a 2 / 3 / 1 table ×1.042).
  A per-context k would be chosen on 8 spans of particular text a bin.

## 2. The tune (`holon_tools tune`'s draft A/B)

**Before.** The k stage A/Bs a fixed-k card's k with greedy requests (`bench/offload_ctx.py`'s Holon worker decodes
at T = 0), and it refuses a per-rows `spec.k`.

**Parsing.**
- `_spec_ks` and `_given_drafts` read `spec.k` with the plugin's own parser (`holon_std.spec.fixed_k`'s `parse`).
- A per-rows table in either class means "no k stage", as before.
- `_given_drafts` takes `max_draft_tokens` as the larger k.

**Stage `k`: every request, D3's rule unchanged.** Its candidates replace the first table only, and keep a lock's
`t1` table.

**Stage `k-t1`, new, after `k` and before `vocab`.**
- **Arms.** Every request decodes at temperature 1 (the class's least, and the API's default), seeded by
  crc32(request key). The arms therefore draw the same text where their widths agree; on the RTX 4090's lock, widths
  2–4 (k = 1..3) give the same bits.
- **Base and candidates.** `base` is the lock with stage `k`'s adoption. The candidates are `--spec-k-t1` (default 1,
  2, 3), minus the k the class gets in `base`. A candidate is `"<k>;t1=<n>"`, where k is stage `k`'s.
- **Rule** (`ab.verdict(geo=True)`; stage `k-t1` only, D3 unchanged for every other stage):
  - a round's read at a context is paired: the median over spans of each span's ratio to `base`'s same span;
  - adopt iff the geomean over contexts of those reads is ≥ 1.01 in every round;
  - no context's read is below 0.97 in any round;
  - D3's prefill floor and slot-skew reruns stay; adopted candidates are ranked by that geomean.
- **Why not D3's rule here.**
  - The arms emit identical text, so a round only re-times the same 8 spans. "Every round at every context" is then
    one span-sampling draw per context, not a replication.
  - At 4K, bundle D's ×1.007 gives P ≈ 0.62, and so P(adopt) ≈ 0.6 on the card the work is for.
  - Under the paired geomean rule P(adopt) ≈ 0.87, and the false-adopt rate at a true 0.98 everywhere is ≈ 0.03.
  - These were corrected at round 2 (from 0.94 and 0.01): a ratio of span medians behaves like a single span's
    ratio, and the paired per-span median removes that.
- `--spec-k-t1 none` skips the stage.

**Bench.**
- An arm may carry `"temperature"`. The Holon worker then samples every request at that temperature, the warm-up
  included, seeded by crc32(key).
- Other engines refuse the key.
- Greedy arms are unchanged.

## 3. Tests (lean; CPU)

- `plugins/tests/test_fixed_k.py`: the class, parametrized (T 1.0 and 1.5 against 0.99 and 0.7, greedy, mixed,
  per-rows tables in both classes, each also filtered at the same T); bad grammar refused; `ks()`'s union and the
  fallback inside the class. The old tests stand unchanged (backward compatibility).
- `tools/tests/test_draft_vocab.py`: the rules test adds the equal-text rule beside D3's on scripted rows (a 4K dip
  it adopts, a flat +0.5% it does not); the candidates test runs stage `k-t1` between `k` and `vocab` (arms at
  temperature 1 in its stage only, option strings over the k adopted, a per-rows class refused or skipped, `none`);
  `--draft-options 'spec.k=2;t1=4'` sets `max_draft_tokens` 4.
- `tools/tests/test_offload_compare.py`: an arm's temperature reaches the Holon worker; a non-Holon arm refuses it.

## 4. Measurement (pre-registered)

Everything runs on this branch's built commit, the new sampler included. The RTX 4090's lock is `6.lock` (k = 3, full
draft head, `moe.split` on). The corpus is spans 0–11 at 1K, 4K and 32K, 256 tokens each, `ignore_eos`, as bundle D.

**(a) Taps: RTX A5000, with the RTX 4090's lock.**
- The harness is bundle D's: the engine in process, overlap off, one request at a time.
- The flags are `--auto --no-overlap --max-draft-tokens 3 --plugin-options spec.k=<k>` (a 1 GiB host state tier), as
  bundle D.
- **Accounting.** A pass is a recorded verify step with drafts, giving 1 + the drafts the emitted text matches. The
  prefill token is outside the count. With identical text across k, the ratio reduces to (passes₃ · c₃) / (passes_k
  · c_k).
- The taps:

| tap | T / top-p | seeds (crc32 of key + salt) | spec.k | paths a context |
|---|---|---|---|---|
| T1-A (selection) | 1 / 1 | "" | 1, 2, 3 | 12 |
| T1-B (held out) | 1 / 1 | "b", "c" | k*, 3 | 24 |
| P1 | 1 / 0.9 | "", "b" | k*, 3 | 24 |
| E (end to end) | 1 / 1 | "" | `3;t1=k*` | 12 |
| G2 (mixed) | 0 and 1 / 1, concurrently | "" | `3` and `3;t1=k*` | 12 (1K only) |

- **G2.** `--seqs 2`. Each 1K span runs as two requests together: a greedy one of 1,024 tokens and a T = 1 one of 256
  tokens, so every step of the T = 1 request is mixed (at most 4 tokens a step).
- **T = 0.7 / top-p 0.9 is not tapped.** It runs at today's k by D3, so its ratio is 1.000 by definition.

**(b) RTX 4090, one short allocation.**
- **Sampler cost (cw_t2).** One process, the policy held at k = 1..3, 1K spans 0–7, (k, setting) order reversed on odd
  spans, prefix cache off, overlap on, the settings T0, T1 and T1 top-p 0.9.
  - δ_s(k) = the median over spans of the paired (s − T0) ms a pass.
  - It also records each run's text crc32 and tokens a pass.
- **Layouts (B2).** The served engine (`--auto`, the lock's own context and `max_seqs`), built twice in fresh
  processes with `spec.k=3` and `spec.k=3;t1=k*`: their expert-cache slots and captured widths.
- **Clock screens** before and after, the house rule (p10 ≥ 0.9 × p50, slowdown share < 0.1).

**Pricing and statistic.**
- **Cost.** c(ctx, k) = c₀(ctx, k) + δ_s(k), where c₀ is the RTX 4090's greedy c(w) bundle D priced with.
- **c₀ cross-check, decided before k* is chosen.**
  - For k = 1 and 2, d_k = (c(1K, k) / c(1K, 3)) / (c₀(1K, k) / c₀(1K, 3)) − 1, with c from cw_t2's T0 1K medians.
  - If |d_1| or |d_2| > 0.005, every read is priced with c₀'s k / 3 ratios scaled by (1 + d_k) at every context, and
    both reads are reported (the scaled one decides). Otherwise c₀ prices.
  - d_k's own bootstrap 95% is reported beside it. On bundle D's RTX 4090 cw_t it is about ±0.5%: the trigger sits
    at the noise level, so a rescale is as likely to be noise as a shift, and the report says which reads it moves.
- **Rate.** Rate(ctx, k) = Σ tokens / (Σ passes · c(ctx, k)) over the context's paths.
- **Statistic.** The point geomean over 1K, 4K and 32K of rate(k) / rate(3).
- **Intervals.** A span-clustered bootstrap within each context (a span is drawn with all its seeds' paths): B 2000,
  seed 13, 2.5 / 97.5 percentiles. sd_geo is that bootstrap's sd of the geomean; a by-path bootstrap's sd is
  reported beside it, not used.

**Bars.** A failed bar stops the work and is reported. Thresholds are never moved.
- **B1, T = 1.**
  - k* = argmax over k ∈ {1, 2, 3} of T1-A's point geomean; a tie goes to the larger k.
  - Passes iff k* ≠ 3 and T1-B's point geomean, k* over 3 priced with δ_T1, is **≥ 1.030**.
  - Selection and bar use disjoint draws.
- **B2, below-T = 1 requests unchanged.**
  - G2's two engines give identical tokens and identical recorded passes (position and drafts), for both requests,
    on 12 of 12 spans.
  - And the RTX 4090's two served layouts differ by ≤ 16 expert-cache slots (D3's slack).
- **B3, T = 1 with top-p 0.9: no regression.** On P1, k* over 3 priced with δ_T1p0.9, it passes iff:
  - the point geomean is ≥ max(0.99, min(0.999, 1 − 2 · sd_geo));
  - and every context's point is ≥ 0.970.

  **Resolution, on the record:** this catches a −2% regression with P ≈ 0.97, but a −1% one only half the time.
  "No regression" here means not worse than about 1%, not "within 1%". If B3 fails, stop, report, and apply R2
  (§1 D5). With the span-clustered sd_geo (0.6–0.8% on bundle D's taps), the floor is 0.99 and the false-fail rate
  at a true 1.000 is ≈ 0.08 (0.05–0.11), not the ≈ 0.035 that independent paths gave.

**Validity.** A failure voids the read; it is reported and not re-run unless the cause is outside the measurement.
- **V1.** In each tap set (T1-A; T1-B per seed; P1 per seed), the k arms' texts are identical on every span, with the
  same seeds.
  - A V1 failure at T > 0 is a `std.sampling` row-invariance defect: it goes to that branch, and this work stops.
- **V2.** Every tap holds all its keys at 256 tokens (G2: 1,024 and 256) and no draft-less steps. Its meta (flags,
  temperature, top-p, seed rule) matches the table, and it imports this branch's tree, clean at the recorded commit.
- **V3.** E equals T1-A's k* run on 12 of 12 spans at every context (tokens and passes): the policy really serves k*
  to the class.
- **V4.** Both RTX 4090 clock screens are steady. A failed screen voids (b), which is re-run once; a second failure
  stops.

**Reported, not barred:**
- T1-A, T1-B and their pool, per context;
- the reads at δ = 0 and at the RTX A5000's new δ;
- (b)'s text identity across k on the RTX 4090;
- (b)'s in-process 1K tokens a pass (spans 0–7, so not the taps' paths); its T0 ms ratios are the c₀ cross-check's
  input;
- the slot counts.

## 5. Predictions (re-derived for the new sampler)

Bundle D's direct T = 1 taps, re-priced with the old RTX 4090 δ, the new RTX A5000 δ (0.14 / 0.17 / 0.20 ms at
k = 1 / 2 / 3) and δ = 0:
- k = 2 over k = 3 is ×1.040–1.042 [1.023, 1.057] under all three;
- k = 2 is the best single k in 85–97% of resamples.

**The new sampler does not move T = 1's k back up.**
- The pricing can hurt a narrower k only if δ₃ / δ_k < c₃ / c_k ≈ 1.12, and even a flat δ of 0.4 ms costs k = 2
  only ≈ 0.4%.
- The observed δ₃ / δ₂ is 1.12 (old RTX 4090) and 1.18 (new RTX A5000).
- The gain is acceptance: k = 2's tokens a pass are 0.93 / 0.89 / 0.94 of k = 3's, against 0.89 / 0.89 / 0.88 of
  its cost.

| bar | prediction |
|---|---|
| B1 | k* = 2; T1-B ×1.04 ± 0.012; P(pass) ≈ 0.85 (0.82 with one held-out seed) |
| B2 | pass: every G2 step is mixed, so it takes the first table; one more width's pool, within 16 slots |
| B3 | ×1.03 (replay ×1.019 plus its bias); P(pass) ≈ 1.00 |
| tune `k-t1` on the RTX 4090 | adopts `3;t1=2` with P ≈ 0.87 |

## 6. Out of scope, and follow-ups

**Out of scope.**
- Re-tuning or re-recording locks: that is the shared propagation round, which runs stage `k-t1`. `plans/` is
  untouched.
- k = 4: width 5 takes another text path on this lock.
- `std.spec.cost_k`: it prices each step itself.

**Follow-up.** Coverage below T = 1: direct taps at several temperatures (for example 0.3, 0.6, 0.8, with and without
top-p), then a class for them only where the data clears a bar of its own.

## 7. Review log

- **Round 1 (reviewer C): 2 major, 5 minor, 3 nits.** M1 (B3 at a floor of exactly 1.000 false-fails half the time):
  2 seeds, the house no-regression floor, contexts ≥ 0.970, the resolution stated. M2 (D3 at 4K adopts with
  P ≈ 0.6): the equal-text rule for stage `k-t1`, no context key. m1 the c₀ cross-check; m2 G2 and the RTX 4090's own
  layouts; m3 V1's consequence; m4 B1's odds 0.82, a second held-out seed added; m5 the accounting, V2's draft-less
  check; n1 cw_t2's docstring; n2 "≥ about ×1.01"; n3 top-k 1 at T ≥ 1.
- **Coordinator's rulings:** the class is T ≥ 1 from the start (R1), R2 pre-registered; B3 gates T = 1 with top-p
  only; the context key rejected; the equal-text rule for stage `k-t1` only.
- **Round 2 (reviewer C): 0 major, 4 minor, 2 nits.** m1 stage `k-t1`'s read is paired (the median over spans of each
  span's ratio to `base`), so P(adopt) ≈ 0.87 and false-adopt ≈ 0.03 (§2); m2 adopted candidates ranked by the
  geomean; m3 the bootstrap is span-clustered, B3's false-fail odds re-derived (§4); m4 the c₀ rescale trigger is
  fixed before k* is chosen, for k = 1 and 2; n1 G2 asserts both requests run on every hot step; n2 d_k's noise is
  reported beside the 0.5% trigger.

## 8. Results and verdict

Measured from b6121f49 on the A5000 (taps, text-only checks) and the RTX 4090 (its c(w) and sampler cost
δ, its layouts; clocks steady before, between and after). Every validity check passed: V1 text identical across k in
every set (T1-A 36/36, T1-B, T1-C and P1 72/72 each), V2 no draft-less step, V3 and V4.
- **c₀ check, before k\*.** d₁ = +0.0015, d₂ = −0.0055 [−0.022, 0.005]: |d₂| > 0.005, so the read is rescaled
  as pre-registered (the trigger sits inside its own noise). The unscaled read picks the same k.
- **k\* = 2** on T1-A: k = 1 ×1.037 [0.993, 1.075], k = 2 ×1.056 [1.040, 1.070].
- **B1: pass.** T1-B (two held-out seeds, 72 paths), k = 2 over 3: ×1.054 [1.038, 1.067] ≥ 1.030; 1K ×1.071, 4K
  ×1.040, 32K ×1.052; each seed alone ×1.054 and ×1.055.
- **B3: pass.** P1 (top-p 0.9, 2 seeds, 72 paths): ×1.032 [1.016, 1.046] against a floor of 0.99; every context
  ≥ 0.970 (1K ×1.055, 4K ×1.008, 32K ×1.035).
- **B2: fails as pre-registered.**
  - The text half passes: G2's mixed taps are identical on 12 of 12 spans.
  - The layout half fails. `spec.k=3` captures width 4 and serves 17,268 expert-cache slots; `spec.k=3;t1=2`
    captures widths 3 and 4 and serves 17,156. The 112-slot gap (0.65% of the cache, about 110 MiB) is paid by
    every request, those below T = 1 included. The bar was ≤ 16.
- **Verdict:** B2 fails, so the item does not ship from this round (coordinator); this commit is its record.

**What the 112 slots are.** Between the two starts only the free read moves (18.75 → 18.64 GiB); the priced peak is
0.64 GiB in both. That is the width-3 graphs' exec memory, which the driver keeps from the profile's captures and
reuses for the start's (docs/dev/v1-graph-mem.md D1, S3: about 12 KiB a node). The graph pool is shared (its cost is
a max, inside the peak), step buffers live in the executor or the pool, and the activation peak is the widest row's
in both starts. An extra width therefore costs one exec per graph it adds. Where it lands: the start prices its
graphs into the peak and the ledger sizes pools from what is left. Fill pools (the expert cache) grow only past
paged state's floor, and paged state takes the rest. So an offload card loses expert slots, as here; on a dense
model, or a MoE whose experts all fit, the same memory comes out of paged KV, and under `clamp_context` out of the
context served where KV binds.

**Where the T = 1 gain comes from** (a diagnostic: an nsys phase split on the A5000, T = 1, 1K, two spans; tracing
inflates absolute times). Of the pass-time gap between k = 3 and k = 2, the narrower verify (width 3 against 4) is
57%, the drafter step 40%, the rest 3%. Running k = 2's drafts in the width-4 graph keeps the drafter step's saving
only, and predicts ×0.98–0.99 against k = 3 on the T1-A and T1-B taps: below k = 3, since k = 2 accepts fewer
tokens a pass. So the gain needs its own width.

**Lesson.** §4's layout bar borrowed D3's slot slack (16), and §5 predicted "one more width's pool, within 16 slots",
without sizing a width's graphs. A pre-registered layout bar must be sized from a measured cost (one capture's held
and exec memory on the card), not borrowed from a slack constant.

## 9. Round 2: the memory-for-speed trade (coordinator's choice (b))

**The trade, at a glance.**
- **Cost:** adopting `spec.k=3;t1=2` takes about 110 MiB of device memory on the RTX 4090's Qwen4 lock (the width-3
  graphs' exec memory; each other lock pays its own, which tune's guards check). On the RTX 4090's offload lock that
  is 112 expert-cache slots (0.65% of the cache: 17,268 against 17,156, B2); on a dense lock it is paged KV.
- **Gain:** +5.4% decode at T = 1 (B1, ×1.054) and +3.2% at T = 1 with top-p 0.9 (B3, ×1.032).
- **Greedy decode:** check 1 held the cost to a 0.5% tolerance (τ) on the RTX 4090 and measured about 0 there: a
  geomean of 1.00053 (check 1 run 2).
- **Enforced per lock by tune's guards:** no drop in the served context or in the requests held at full length, and a
  greedy floor of 0.9932 (geomean) / 0.980 (each context) in every round. Per lock this catches a greedy cost of 1% or
  more (power 1.000) but not one near 0.5% (it passes a true 0.5% about 95% of the time); the 0.5% is checked on the
  RTX 4090 only.

**What stands.** B1 and B3 stand as measured (§8); nothing is re-read. B2's text half passed. **B2's layout half is
replaced** by check 1 (a greedy cost tolerance, τ) and the tune's guards.

**Check 1: the greedy cost on the RTX 4090** (pre-registered, frozen before it runs; reviewer C's design B and floors:
`local/tmp/bundle-d/panel/C/ptk_r2_round2.md`, `c_r2_design3.py`).
- Arms: the lock's `--auto` against `spec.k=3;t1=2`, at T = 0, the lock as served (its context and `max_seqs`). At
  T = 0 the `t1` table is unused, so both decode the same greedy text at the same width.
- Session: one D3 session (a fresh process per arm and round, 3 rounds in alternating order, slot-skew reruns) on
  `qwen4-long`, spans 0-54 at each of 1K / 4K / 32K (end to end: 55 is the most the corpus lays out without overlap).
- Statistic: per span, the paired log ratio of decode tok/s, averaged over the rounds; per context, the 10% trimmed
  mean over its spans; the geomean over the contexts; one pooled decision. A span's cost is fixed across rounds (its
  misses repeat exactly), so only more spans, not more rounds, narrow it.
- Bar (τ = 0.5%): pass iff the geomean ≥ 0.995 and every context ≥ 0.990 (1 − 2τ). Odds at C's three scatter levels
  (1×, 2×, the data's): a false fail of 0.000 at a true 0.21% or 0.27%; power 1.000 at 1.0%; 0.53-0.55 at τ itself,
  as a tolerance bar sits there by construction.
- Prediction (reported, not gating): **0.16-0.27%, central 0.21%**. 56 fewer experts (0.67% of the cache) raise
  misses by 6.5% (relative, from the lock's routing profile), 0.39-0.62 more a pass, at **47 us a miss**: the ladder's
  marginal cost of a miss (docs/dev/evidence/lc_ladder_rtx-4090_2026-12-12.json, spans' paired ms against their
  misses). A first figure, 0.13%, priced a miss at the average 26-30 us (docs/dev/v1-decode-path.md §2.1: the expert
  I/O wait over the misses), which counts the fetches that overlap compute; an added miss is mostly exposed. The
  profile's absolute change (1.14 misses a pass) at 47 us is about 0.5%: the ceiling τ sits there.
- Reported beside the verdict: the in-run misses a pass added per context and the in-run cost of a miss, against
  0.39-0.62 and 47 us. Void: text not identical, a gap outside 112 ± 16 in some round or an arm's slots drifting by
  more than 16 across rounds (amendment 1, below), captured widths other than base's plus 3, or the context guard
  failing.
- Pass: the layout half is replaced and the branch joins the shared propagation round. Fail: the item stops before
  merge and returns to the coordinator.

**Check 1's runs.** Both measured from 670a835c (95d1bad8's code) on one RTX 4090, the clock screened before and after.
- **Run 1: void, excluded from the verdict.** V3 then required each arm's slots to be identical across rounds. base
  gave 17,268 slots on the session's cold first process and 17,272 on rounds 1 and 2; t1 gave 17,160 in all three.
  The gaps (108 / 112 / 112) stayed inside the band, so D3's skew rerun did not fire. Reviewer C had anticipated the
  case. Every other validity condition held. Its statistic is not read as a verdict.
- **Amendment 1** (validity only, pre-registered before run 2): V3 reads "the gap stays within 112 ± 16 in every
  round, and each arm's slots drift by at most 16 across rounds". The statistic, the floors and the rest are
  unchanged.
- **Run 2: pass.** Pooled geomean 1.00053 (floor 0.995); per context, the 10% trimmed means 1K 1.00045, 4K 1.00053,
  32K 1.00060 (floor 0.990): t1 is about 0.05% faster, not slower. Valid throughout: text identical in all 165 spans
  every round; slots base 17,272 and t1 17,160 in every round (gap 112); widths base 4, t1 3 and 4; both arms served
  262,144 with one request at full length; all six processes from 670a835c, clean; the clock steady before and
  after. Session 46 min. **B2's layout half is replaced by check 1 and the tune's guards.**
- **What the predictions got wrong.** Both missed, the same way.
  - The first, **0.13% [0.09-0.18%]**, priced a miss at the average exposure, 26-30 us (the expert-I/O wait over all
    misses).
  - C's revision, **0.16-0.27% (central 0.21%)**, priced it at the marginal 47 us, but still on the ladder's 6-9.5
    misses a pass, and so 0.39-0.62 more.
  - Run 2 measured base at 1.33 / 1.42 / 1.79 misses a pass (1K / 4K / 32K) and t1 at 0.08 / 0.10 / 0.12 more. The
    relative change, +6.1 / +7.1 / +6.5%, matched the routing profile's +6.5%. The cost was **about −0.05%** (geomean
    1.00053). At 0.08–0.12 extra misses × 47 us, the expected cost is about 0.04% (0.035–0.049% by context). Instead
    t1 measured about 0.05% faster, in every round of both runs (16 of 18 round-context cells): a reproducible offset
    of about 0.09% that neither the miss count nor the per-process scatter (≈0.03%) explains. It is unexplained, and
    far inside τ. The in-run slope (34 us a miss, r 0.57) is poorly fixed on so small a change.
  - **Why both missed:** each carried a miss level across corpus and context, taking 6-9.5 from the ladder's `qwen4`
    corpus at a 33K context and 16,646 slots, where `qwen4-long` at the lock's 262K misses 1.3-1.8. That overstated the
    added misses, and the cost, about 5×. A cost predicted from a miss count should take the level from the workload
    measured. (Void run 1 read the same: 0.08 / 0.09 / 0.11 more, geomean 1.0006.)

**The tune's guards** (`ab.held`, `ab.greedy_held`; stage `k-t1`). An extra width's exec memory comes out of the
expert cache on an offload card and out of paged KV elsewhere, where under `clamp_context` it can shorten the context
served or the requests held at once. Stage `k-t1` runs every arm, base included, at the lock's `max_seqs` (not
`offload_ctx`'s default of one sequence), so the A/B sees the batch the lock serves.
- Context and concurrency. Each arm's served context is read from its worker log. A candidate is declined if its
  engine served a shorter `max_model_len` than base's, if its state pools held less than the lock's context, or if it
  held fewer full-length requests at once than base.
- Greedy. The `t1` winner then meets base in a greedy session: the same arms at `max_seqs`, T = 0, D3's 8 spans and
  paired median, every round. It must hold `GREEDY_FLOOR` 0.9932 on each round's geomean and `GREEDY_CTX_FLOOR` 0.980
  on each context, or it is declined, the floor missed and by how much recorded. The two arms decode the same greedy
  text, so a mismatch is a defect and stops the tune. Derivation (C, same files): at the RTX 4090's measured scatter,
  the floors false-decline 0.05 at a true 0.5% cost and catch 1.0% with power 1.000. This floor catches gross costs
  only; the precise measurement is check 1 on the RTX 4090.
- The floors were derived on the RTX 4090 and are assumed to hold on other cards. The in-tune floor's 0.05 false
  decline holds only up to the RTX 4090's measured scatter: a noisier card false-declines more often.

The tune record says why a candidate was declined, and the lock keeps its `spec.k`. One rule for offload and dense
locks.

**Then** the branch joins the shared propagation round: tune decides per lock, and nothing is adopted outside tune.
