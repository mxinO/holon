# v1 — Arena tables: QSA's context tables inside the expert arena, 262K by default on every card

Status: **design rev 1** (2026-12-15). Rev 0 went through the challenge panel's first round: A checked correctness
against the code, B the architecture and generality, C the numerics, performance, memory and testability. Rev 1
merges the three reviews and simplifies where they agreed (§10 maps each finding to its change). §1–§9 hold the
design and its predictions, fixed before any bar is measured; §10 is the review log and §11 the record. Spike records
stay local until a section cites them; then they go to `docs/dev/evidence/` under the names used here.

**Scope** (coordinator, 2026-12-15). This is bundle B of the plan to beat the leading consumer-GPU engine (Strata,
the yardstick) with Holon's own methods. It delivers plan §10's "VMM ledger + live rebalance KV ↔ experts" without
VMM.

- **K2.** QSA's pooled keys, its rotary rows and the staging a staged step borrows move out of fixed pools and into
  the expert arena. They take experts only while a long request needs them, and they sit at fixed bases so CUDA
  graphs stay valid. Outputs stay bit-exact.
  - **Goal:** 262,144 tokens by default on all four cards (RTX 5090, 3090, 4090, 5080), with no slowdown on short
    prompts.
  - **Today:** the RTX 4090 and 5080 default to 131,072, and 262,144 is opt-in at a cost (`v1-draft-start.md` §11
    bar 12: the RTX 4090's 3.lock reads 0.877 at 1K prefill with MTP off and 0.904 with MTP).
- **First, the RTX 4090's 1K prefill/decode bimodality**, resolved with an nsys capture of a slow span against a fast
  one (§2, step 0).
- **Small follow-ups** (tools, judge and tests only; no lock outdated):
  - D3's subset guard reads at least 8 spans.
  - `tune` re-measures the pools when an adoption changes the drafting, and records the headroom.
  - `tune` can unset a planned option.
  - The read-ahead plant becomes deterministic, so a network `TMPDIR` cannot hide it.
  - `tune --prefill-ref` runs the reference lock on its own build (D11).

Out of scope: K3-k3, the larger or per-k draft vocabulary. It is the next bundle (§9).

**Rev 1 in one paragraph.**
- **Pooled keys** are always host-authoritative when the KV streams. A device mirror holds them in fixed per-row
  partitions: inside the arena where a store can host it, otherwise in a pool of its own. Only rows that select
  (`qsa_select@2` reads no pooled keys for short rows) take a hold, so a short request never takes one.
- **Holds** are whole expert entries. The store grants and returns them at the start of a step (graphed or eager),
  and a hold is returned at the first launch after its row is released.
- **Refills** follow the row epochs that the core exposes. A row that finds no free partition reads its pooled keys
  from the host for its steps, bit-exact.
- **Staging** keeps a small fixed slab and borrows above it from a region beside the tail.
- **QSA's rotary table** is the shared `rope.cos_sin`.

The core gains the paged-floor bound (D9 a) and host epochs for planners (D9 b).

## 1. Goal and acceptance (bars, statistics and predicted verdicts fixed here, before measuring)

**The locks compared.**
- "The new lock" is a card's newest Qwen4-35B-A3B lock written by this milestone (build `@b0d5080f9d920c25`).
- "Today's lock" is the card's newest lock at `main` 6b5bdc78:

| card | today's lock |
|---|---|
| RTX 3090 | `2.lock` (262,144, host) |
| RTX 4090 | `3.lock` (131,072, host, `qsa.cache_tokens` 24,576) |
| RTX 5080 | `2.lock` (131,072, host, `moe.lend_peak` on, `moe.loan_fixed_mib` 386) |
| RTX 5090 | `3.lock` (262,144, device) |

- "The opt-in" is today's lock run at `--max-model-len 262144`.
- Each arm runs as served from its lock (`--auto`), in its own frozen worktree and venv, importing its own tree and
  using its own build's model.

**Statistics (fixed now).** Every speed cell uses this protocol:
- `bench/offload_ctx.py`, ABBA rounds in one session, with clocks screened before and after.
- **Corpus and spans:** `--corpus qwen4`, spans 0–7. The exception is the RTX 4090's two 1K prefill cells, which use
  spans 0–15 (below).
- **Round value:** the median over an arm's spans.
- **Ratio:** the two arms' round values.
- **Verdict:** the median of 3 rounds' ratios. If that median is within 0.003 of the floor, run 3 more rounds and
  let the median of 6 decide. If it is still within 0.003 after 6, escalate it; do not rerun.

The noise these thresholds must survive, taken from bundle A's acceptance sessions (the round-to-round sd of a
fixed A/B pair's round ratios, median over pairs; `local/tmp/bundle-b/lead/round_sd.py`):

| card | 1K prefill | 4K / 32K prefill | decode |
|---|---|---|---|
| RTX 4090 | 1.2–1.5 % (the lottery below) | 0.1 % | 0.05–0.2 % |
| RTX 5080 | 0.3–0.5 % | 0.1–0.15 % (one pair 1.7 %) | 0.03–0.3 % (one pair 0.8 %) |
| RTX 3090 | 0.3 % | 0.1–0.25 % | 0.15–0.2 % |

The gated cells:

- **Bar 2's cells**, except the RTX 4090's 1K prefill:
  - Floor 0.985 for each cell.
  - The geometric mean of a card's twelve cells must be ≥ 0.99. This is the "no slowdown" statement; a single cell
    at 0.985 is noise.
- **The RTX 4090's 1K prefill cells, off and MTP** (§2: per-span levels are deterministic per configuration, so
  more rounds cannot average them):
  - Spans 0–15.
  - The statistic is the median over spans of each span's paired ratio (new / today, both arms in the same round);
    the verdict is the median of 3 rounds of it. Floor 0.99.
  - A span is **slow** when it runs below 0.93 × its arm's own 75th-percentile span.
  - A miss where the new arm has more slow spans than today's is escalated with the per-span table. It is not ruled
    a fail.
  - §1's own statistic, the per-span table and both arms' slow-span counts are reported beside the verdict.
  - Step 0's finding may replace this rule before measuring (§2, bar 7).

The odds (`local/tmp/bundle-b/lead/stat_sim.py`):
- **Setup:** every gated cell below (bars 2, 3, 3b and 4: 60 cells) sits at the low end of its prediction, with the
  sds above × 1.5.
- **Family result:** P(at least one ruled false fail) = 0.008; P(at least one escalation) = 0.037.
- **Per cell, at a true ratio of 1.000:**
  - At sd 0.8 %, floor 0.985 fails 0.0004 of the time and 0.99 fails 0.008.
  - At sd 1.1 %, floor 0.985 fails 0.0075 and 0.99 fails 0.040.
- **The RTX 4090's 1K cells:**

| true gain g | p(slow) today / new | P(fail) | P(escalate) |
|---|---|---|---|
| 1.05 | 0.25 / 0.25 | 0.000 | 0.004 |
| 1.05 | 0.25 / 0.40 | 0.002 | 0.064 |
| 1.05 | 0.15 / 0.60 (bar 12's pattern) | 0.071 | 0.53 |
| 1.00 | 0.25 / 0.25 | 0.023 | 0.12 |

| # | Bar | Predicted |
|---|---|---|
| 1 | **262K by default:** `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag, on each card's desktop: serves 262,144 tokens unclamped (the context line); answers a chat request; serves one 253,952-token request. Free VRAM after the start and after the long request is recorded | pass on all four cards |
| 2 | **No slowdown on short prompts:** the new lock against today's lock, as served, at 1K / 4K / 32K, prefill and decode, MTP off and as shipped (the lock's k and subset), on the RTX 4090, 5080 and 3090, by the statistics above. Decode with MTP is guarded by equal tokens per pass (outputs equal). On the RTX 5090 (no expert arena) the lock relocks for D7's rotary table: at 1K / 4K / 32K it must be ≥ 0.985 against today's lock | The rest arena gains ≈ 0.28 GiB on the RTX 4090 and 5080 and ≈ 0.67 GiB on the RTX 3090 (§7). Predictions come from S6b's slopes reversed (`v1-long-context.md` §11; copy-bound 1K prefill is linear in slots). **RTX 4090:** 1K prefill +5–8 % (±6 % per-span lottery), 4K +0–0.3 %, 32K +0–0.2 %. **RTX 5080:** 1K prefill +1.2–3.0 %, 4K and 32K 1.000–1.002. **RTX 3090:** 1K prefill +0.5 % off, +2 % MTP, 4K and 32K ≈ 1.000. **Decode** 1.000–1.005 everywhere: a 1K row takes no hold; a 4K or 32K row holds 16 or 55 MiB, i.e. 27 or 90 MiB of experts with partners, less than the gain. **RTX 5090** 1.000 |
| 2b | **Against the 33,792-token reference locks** (`a748c69c`'s, bar 3b's floor in bundle A): prefill at 1K / 4K / 32K with MTP, reported | Today's 3b values plus bar 2's gains: RTX 4090 ≈ 1.04 / 0.98 / 0.985; RTX 5080 ≈ 1.00 / 0.99 / 0.995; RTX 3090 ≈ 0.99 / 0.99 / 1.00 |
| 3 | **Long requests:** on the RTX 4090 and 5080, the new lock against the opt-in. `--corpus qwen4-long`; one 131,072-token and one 253,952-token prompt (span 0 of each); 256 generated tokens; MTP off and on; 3 ABBA rounds in a session of its own. TTFT ratio ≥ 0.97 and decode ≥ 0.98. Recorded per request: held bytes, grows, staging lent and refills | TTFT 0.98–1.00: the mirror's 352 MiB is held as ≈ 570–600 MiB of experts (whole entries, ≈ 1.6–1.7×); staging is lent only in staged steps (≤ 265 MiB); the opt-in fixes 764 MiB. Decode 1.00–1.01 (the arena ≈ 110 MiB larger than the opt-in's) |
| 3b | **Follow-ups at depth (the refill):** `offload_ctx --shared-prefix` on the RTX 4090 and 5080. A primed prefix, then 1,024-token tails, 4 tails a round, 3 rounds. At 131,072 the new lock runs against today's lock; at 253,952 against the opt-in. TTFT ratio ≥ 0.93. The refill's bytes, runs and ms are recorded | 0.95–0.98: a refill of ≤ 358 MB per tail (≈ 14 ms on PCIe 4, ≈ 7 ms on PCIe 5) in a ≈ 300 ms TTFT, issued on a copy stream and partly hidden behind layers 0–2 (the H2D link is shared with expert copies). This is the design's known cost (§9: reuse across turns) |
| 3c | **A short prompt right after a long request** (reported): a 1K prompt after a 253,952-token request, the new lock against today's lock | ≈ bar 2's 1K: the hold is returned at the 1K request's first launch (D3) |
| 4 | **Agent work:** the long phase of `bench/agent_bench.py` (one conversation to ≥ 180K, side requests, a subagent) on the RTX 4090 and 5080, the new lock against the opt-in, 3 ABBA rounds. TTFT-sum ratio ≥ 0.95 and decode ≥ 0.98. Grows, returns and refills counted per phase | TTFT-sum 0.97–1.00: a refill of ≤ 250 MB a turn is 0.6–0.8 % of a 4–8K turn, and a regrow re-streams ≤ 600 MiB of experts once a turn. Decode 1.00–1.01 |
| 5 | **Exact.** (a) CPU, one module (§8). (b) GPU on the RTX A5000 (Qwen4, the RTX 5080's lock options). (c) A GPU std test with a toy tenant. (d) L0 for every changed kernel on sm_86, sm_89 and sm_120, plus `compute-sanitizer` memcheck. (e) Plants. All detailed below the table | pass |
| 6 | **Memory accounting:** the start logs the tail class's bytes and R's share of them (§7). Recorded: held bytes and per-class slots at rest, after a 253,952-token request's start and after its return. The rest arena of the new lock against today's lock's matches §7 within 32 MiB on all three offload cards | pass |
| 7 | **The bimodality** (step 0): the cause of the RTX 4090's per-span 1K levels, named with an nsys capture of a slow and a fast span of one arm at one slot count; the fix's home and cost stated. If the fix is in this bundle, the 1K statistic above is replaced by §1's own statistic before measuring | §2, pending |
| 8 | **Follow-ups (D11):** each with a test that fails without it | pass |
| 9 | **Generality and size:** core gains only general mechanisms (`check_core_denylist`), each proven on a toy plugin; core ends ≤ 5,940 lines (§8); ABI changes additive; `run_all.sh` and `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against `main` after a cool-down. The ratio of the sums of per-test-id medians, over the ids both arms run, must be ≤ 1.01; a call over 3× its id's median across all arms is excluded as a stall. New tests add ≤ 15 s to the default run | pass |
| 10 | **Against Strata (reported, not gated):** on the RTX 4090, Holon's new lock as served against Strata as served, at its default (131,072, `--kv-resident` 32,768) and at `--max-context 262144`. 1K and 32K TTFT and decode; the 253,952-token request's TTFT and decode where Strata starts | Holon ahead at 1K prefill (Strata keeps ≈ 0.71 GiB of full-context tables at 262K, §3) |

**Bar 5 in detail.**
- **(a) CPU, one module (§8).** Three engines run one trace and are compared pairwise, bitwise (logits every step,
  drafts, outputs):
  - device KV (`qsa.kv=device`);
  - host KV with its own-pool mirror at one partition;
  - host KV with the arena mirror (the offload store on the CPU providers, a small arena, `qsa.hold_window` small).

  The trace covers:
  - growth at admission and in decode;
  - a return, then a prefix hit on the returned conversation (refill);
  - a publish swap and a promote from the state tier (epoch refills);
  - a preemption and MTP drafting;
  - two concurrent long rows sharing a prefix (the fallback on the own-pool engine);
  - a short row beside a long row in a sparse step;
  - a 200-token turn on a long row (a staging-only lend);
  - holds that unmap mapped experts.

  Every step checks the invariants of §6. Every step that grew or returned a hold also asserts what the graph key
  would have been with graphs on. Counters asserted > 0: grows, returns, refilled pages, experts unmapped by holds,
  staged steps lending staging, fallback steps.
- **(b) GPU on the RTX A5000.** Qwen4 with the RTX 5080's lock options (`moe.lend_peak` on, `moe.loan_fixed_mib` 386)
  at a memory fraction where holds unmap mapped experts while admissions are in flight. The arena mirror runs
  against the own-pool mirror, graphs and overlap on, bitwise. The trace:
  - `prompt_logprobs` of a 65,536-token prompt;
  - a second request hitting its prefix (a GPU refill);
  - a 512-token greedy decode at `qsa.hold_window` 64 (many growths between graphed steps).

  The same counters and invariants as (a) apply.
- **(c) GPU std test.** A toy tenant on the `test_moe_engine_loan.py` fixtures (loan on). It writes a pattern into
  its held range and its lent staging, and checks both after every step against an unchanged resident output.
- **(d) L0.** `qsa_index@3`, `qsa_select@2` and the store's `lend_range`, on sm_86, sm_89 and sm_120, plus
  `compute-sanitizer` memcheck.
- **(e) Plants.** The plants of §6 each fail (a) at their first bad step.

Owner-held bars: none. Bar 2's floors (0.985 a cell, 0.99 for the card's geometric mean) and bar 3b's 0.93 are the
design's; the coordinator confirms or sets them.

## 2. What we know (records)

- **The cost of 262K on the 16 and 24 GB cards is expert slots, not step time.** A 1K prefill on the RTX 4090 is
  bound by copying the experts VRAM does not hold: TTFT follows the slots linearly, at ≈ 1.06 MiB of copies per lost
  slot (`v1-long-context.md` §11, "a knife edge at 196,608"). On the RTX 5080, 262,144 against 131,072 cost 400 slots
  and 4.2 % of 1K TTFT, all of it GPU-busy expert copies under nsys.
- **S6b** (`docs/dev/evidence/lc_s6b_rtx-{4090,5080,3090}_2026-12-12.json`). These are arena bytes taken away, read
  at 1K prefill:

  | hold (GiB) | 4090 off | 4090 MTP | 5080 off | 5080 MTP | 3090 off | 3090 MTP |
  |---|---|---|---|---|---|---|
  | 0.15 | 0.966 | 0.965 | 0.992 | 1.004 | 0.998 | 0.999 |
  | 0.23 | 0.889 | 0.948 | 0.990 | 1.004 | 0.997 | 0.998 |
  | 0.34 | 0.918 | 0.920 | 0.981 | 0.991 | 0.997 | 0.997 |
  | 0.60 | 0.838 | 0.865 | 0.959 | 0.974 | 0.995 | 0.978 |

  At 4K the same holds cost the RTX 4090 0.2–0.4 % and the other cards nothing. The RTX 4090's off row is not
  monotone (0.889 at 0.23 GiB, 0.918 at 0.34): this is the per-span lottery below.
- **What scales with the context** (rk2's spec, from the code's formulas; the measured stage-2 delta of 0.369 GiB
  agrees). Going from 131,072 to 262,144 adds:
  - pooled keys: +176 MiB (10 target layers and the MTP head's one, 1,408 B a token);
  - staging: +136 MiB (1,088 B a token);
  - the two rotary tables: +32 MiB each (QSA's `cos_sin` and the shared `rope.cos_sin`, [P, 64] f32 each);
  - maps and their statics: ≈ +6 MiB;
  - other context-scaled bytes: ≈ +12–16 MiB (long-context stage 2's ≈ 23 MiB, less the maps).

  The block caches (C units a layer) do not scale.
- **K2 spike** (bundle A, `local/evidence/edge_k2k1_2026-12-15.json`, RTX 4090 and 5080, at 33,792 tokens):
  - The host-KV lock's 1K prefill ran 1.054 of the device lock's on the RTX 4090, because it has more slots.
  - At equal slots it was 0.935 by the median and 0.961 pooled, and lumpy; on the RTX 5080 it was 1.004.
  - Under nsys at equal slots, the streamed path adds ≈ 1 % at 1K (host launches and copies).
  - At 4K and 32K, host KV is 1.5–1.8 % slower on both cards (a known term, not this bundle's).
- **The RTX 4090's bimodality** (`v1-draft-start.md` §11's per-span tables):
  - 1K MTP prefill levels cluster at ≈ 3.6, 3.9–4.0, 4.1–4.25, 4.3–4.5 and 4.6–4.8K tok/s per span.
  - The level is deterministic per (configuration, span). Slots, routed experts, hit rate and least free memory do
    not decide it.
  - Only the RTX 4090 shows it. At `--max-model-len 262144`, 5 of 6 spans run slow, against 1 of 6 at 131,072.
  - Between two configurations the lottery's amplitude is ≈ ±6 % at equal slots (2.lock against its old-shard arm
    0.939; K2's equal-slot pair 0.935 / 0.961; the subset alone 0.899 at identical routed experts and hits).
  - **Step 0 (running):**
    - per-span counters: allocator retries and segments, the store's loan overflows, copies, steps;
    - then nsys at the slow configuration's slot count.

    While every steady RTX 4090 is held or throttled, the runner emulates the RTX 4090's layout at equal slots on
    another card for the counters. Its finding replaces this paragraph before the panel's next round.

## 3. Prior art: Strata (studied, not copied; `local/refs/Strata` at 209be8e61, MIT; rstrata's spec)

- **`--kv-grow`** (its GGUF engine, `engine/src/program/generate.cpp` ~11926–12150 and `engine/src/core/vmm.cpp`):
  - Each resident QSA layer's K/V arrays get a VMM range reserved for the full context. 2 MiB chunks are mapped as
    requests reach them, taken from expert-cache slots just below the prompt path's loan.
  - Growth is synchronous on a quiesced device, in 8,192-cell steps (mid-decode too). It is trimmed at the next
    request, with a 16K-cell hysteresis.
  - Evicted experts are computed **on the CPU**, to a 3e-3 tolerance (`kernels/cpu/expert_parity.cpp`), so outputs
    move with residency. Slots are refilled from the static profile, not with the experts they held.
  - It is off by default, and off under KV streaming among ten conditions: at long context, Strata as served never
    runs it.
- **Its fixed tables:** pooled index keys (320 MiB at 262K), the rotary table (64 MiB) and score buffers stay at full
  context in VRAM in every mode, ≈ 0.71 GiB at 262K with 32,768 resident KV cells. Its default context is 131,072 on
  every card; KV streams from 64K up on cards ≤ 24.5 GB.
- **Holon's way here:**
  - Every context table borrows, not only the K/V (which Holon already streams): the pooled keys and the staging
    borrow from the arena, and the rotary table is one shared table.
  - Fixed offsets in the existing arena; no driver remaps.
  - Evicted experts stay on the GPU path (a hold turns hits into misses served from host RAM by the same kernels), so
    outputs are bitwise independent of holds.
  - Holds are returned as soon as their row ends.
  - Short prompts never borrow, and keep the whole cache.

## 4. Decisions

**D1 — One streamed path: pooled keys host-authoritative, with a device mirror whose home is chosen late.**
- **Host side.** When `qsa.kv` streams, QSA's `idx` spec is host-placed (`StateSpec.host`, as `kv` and `idx_raw`
  are; `std/holon_std/mixers/qsa/stream.py:92-104`).
  - Its layout is unit-major (`segments=1`): one host run of units is one contiguous copy.
  - The core's units, page table, prefix cache and state tier keep pooled keys exactly as they keep the KV.
- **The mirror.** A device mirror of the selecting rows' pooled pages (D4) is what `qsa_select` reads. Its home is
  decided in QSA's shared object's `before_materialize`, which runs after every model is built
  (`core/holon/core/engine.py:229-235`):
  - **R**, the arena region (D2), where the tenant registry exists and accepts the mirror;
  - else **its own device pool** of the same layout (the RTX 5090's `qsa.kv=host` opt-in, any store that cannot host
    tenants).
- **One manual override:** `qsa.mirror=pool` forces the own pool.
- **What retires.** Today's streamed path, with a device `idx` pool, retires. `qsa_index@2` keeps only its resident
  use.
- **Why this is still exact.** Bit equality with today's results is proven transitively. 5(a) shows device = own pool
  = arena, and the long-context 1(d) identity (streamed against `qsa.kv=device`) stands.
- **Host RAM cost:** +1,408 B a token of H (+0.34 GiB at 262,144, one sequence).

**D2 — The tenant registry: a std protocol under its own key; R below the tail; whole entries.**
- **The protocol.** `std.tenants@1` is a documented, versioned shared-object protocol. Its key in `BuildCtx.shared`
  is created by whoever asks first, so QSA imports nothing from `std.tiered`. It offers:
  - `register(name, parts, part_bytes, align) -> Tenant`;
  - `tenant.view(part)`, valid from the store's own `after_materialize`, after its layout (A-N2);
  - `tenant.hold(part, nbytes)` and `tenant.release(part)`;
  - `tenant.lend(nbytes)`, the per-step staging lend (D6);
  - `facts`.

  The contract states: **holds never change outputs**.
- **Preconditions.** The store accepts tenants only where that contract holds:
  - a device-owned placement policy with `lend_range`;
  - inclusive tiers;
  - `moe.ring_lend = tail`;
  - no CPU share (`moe.cpu_plan`);
  - no route transform.

  Elsewhere it refuses at registration, naming the reason, and the tenant takes its own pool (D1). A std test covers
  the refusal.
- **Placement.** At every materialize, the store orders the top of the tail's class (the largest class arena, the
  first role's, `std/holon_std/tiered/store.py:1865-1884`) as **[cache | R | staging maximum | pass buffers | loan]**.
  - R is the tenants' partitions back to back.
  - R and the staging maximum enter the arena's minimum (`least`), its `pref_units` and the floors, so the ledger's
    `OutOfUnits` covers the impossible case and nothing can fail at run time (B5, A-N1).
  - The materialize check (`store.py:732-739`) covers R, the staging maximum and the tail in every class. Held
    entries' partner slots count against their own classes. With all of it held, a prefill pass must still stage
    outside.
  - The tail class's bytes and R's share are logged at start (bar 6).
- **Layouts that do not lend.** Where the final layout does not lend (a staging layout, or the startup profile on its
  minimum pools, `executor.py:292-330`), R and a profile-sized staging sit inside the reserved own tail
  (`_own_bytes`, `store.py:1837-1849`). There they are held for the layout's life: a fixed region, logged. The worst
  step is profiled with them held.
- **Whole entries.** An expert's empty-stack entry carries one slot in each role (`empty [G, R, E]`). A hold takes
  whole entries:
  - the experts holding a slot of the range, evicted in every role;
  - the empty entries whose slot of the tail's class lies in the range, taken off their stack.

  Both kinds go onto a held list of (group, slots in every role), and each returns whole to its own group's stack.
  The partner slots sit idle while held, so a hold costs ≈ 1.6–1.7× its bytes in experts. Gate/up Q4_K is 1,179,648 B
  a slot; its down partner is Q5_K at 720,896 B or Q6_K at 860,160 B. §7 and bar 3 price this; §9 names the lever.

**D3 — Grants and returns: at a step's start, by the store, before any layer.**
- **When.** The store applies holds in its step-start hook, before `begin()`, for every step, graphed or eager. The
  hook is a launch on the compute stream before the forward or its graph replay. The forward reads residency only
  through device tables, so graphs stay valid and need no new key (A9: planners' keys are today's).
- **Grow.** A new contract method,
  `lend_range(cls, lo, hi, residency, classes, limits, **state) -> picked [G, E] bool` (`moe_resolve.*@1`, minor),
  picks the experts holding any slot of class `cls` in [lo, hi). It is `lend_tail`'s predicate generalised:
  `lend_tail(cls, n) ≡ lend_range(cls, limits − n, limits)`, and the store calls it for the tail too (B-N1).
  - Implemented by `kernels.expert_io`, `kernels.promote` and lfu's reference.
  - The store evicts and unmaps the picked experts, and takes the range's empty entries off the stacks.
  - The delta log records these under **record kinds of their own** (held, returned-from-hold), which
    `ResidencyMap.commit` mirrors. It is budgeted for the extra marker (`store.py:374-378`). `Lent`'s snapshots
    (`ring.py:72-73, 247`) see the compacted stacks (A7).
- **Keep.** Held entries are on no stack, and outside the ring's and staging's lending. No admission, lend or
  prefetch can land in them: victims are mapped experts, and fresh slots come from `empty`.
- **Return.** A released hold returns at the **first launch whose step-start hook observes the release**, that is,
  after the commit of the release's step. This is safe by single-stream order:
  - Every step that could read the range was launched earlier and precedes the return on the compute stream.
  - The store's side-stream copies join within their own step (`resolver.py:117-125`, `ring.py:200-217`).
  - No copy into R runs off-stream (panel A's clean list).
- **Write after grant.** The grant precedes every layer, so a tenant's first write in a step always follows it,
  wherever a model puts its first QSA layer (B7).
- **Bits.** Experts are an inclusive cache over host RAM, and an entry's bits do not depend on its slot
  (`linear_experts_arena@1`). A hold therefore changes only which experts hit: bit-exact by construction, under
  D2's preconditions.

**D4 — The mirror: per-row partitions, refilled on epochs, with a host fallback.**
- **Partitions.** The mirror has k partitions, each one row's pooled pages for `max_model_len` tokens. Each is
  unit-major: a page holds its unit's keys for the group's QSA layers, 1,408 B a token over both groups at
  262,144 = 352 MiB a partition.
  - In R: k = `max_seqs` (2 on every lock), fewer (at least 1) where D2's check would fail. Unheld R costs nothing at
    rest; it only raises the floor.
  - In its own pool: k = ⌈H / `max_model_len`⌉. That is today's device `idx` bytes when H is one sequence.
- **Mirror table.** A row that selects takes the lowest free partition at its first sparse step and keeps it until
  release. Its row of the mirror table (a QSA static, [`max_seqs` + 1, max_pages] int32, per group) is written
  then: `part × max_pages + p`.
- **Holds.** A row's hold is a prefix of its partition: min(its planned end + W, `max_model_len`) tokens' pages.
  - The planned end is the prompt's length at the first step, so a prompt grows once.
  - A decoding row grows once every W tokens.
  - W is `qsa.hold_window`: default 8,192, small in tests.
  - Rows that never select take no partition and no hold (D5).
- **Writes.** `qsa_index@3` is `@2` plus optional last arguments `(mirror, mirror_table)`. It stores a completed
  block's pooled key through `table` and, for a row with a partition, into the mirror.
  - Graphed decode and verify steps store into the host units through their mapped addresses (≈ 5.6 KB a verify
    pass).
  - A staged step stores into a device scratch beside the raw keys' scratch. The scratch is DMA'd to the host units
    with the raw keys' runs (`RawPlanner`, `stream.py:188-236`), because SM stores into mapped memory are 7–10×
    slower (m1).
- **Refills.** A row's mirror pages are copied from the host:
  - when the row takes a partition (its prefix hit's pages);
  - after its row's epoch changes (D9 b: a release, a publish swap, a promote into place, `reset_padding`).

  The copy is one DMA per host run (unit-major on both sides, the runs counted). It is issued on a copy stream at
  the step's start, and an event joins it before the step's first `qsa_index`. A step with a refill is eager (its
  planner gives no key); padding plans never refill (A9). On Qwen4, layers 0–2 (GDN and MoE) run before the first
  QSA layer, so part of the refill hides; bar 3b measures what does not.
- **Fallback (when no partition is free).** A row that selects but finds no free partition (own pool at one
  partition, or k < `max_seqs`) reads its pooled keys from the host. Its steps pass `qsa_select` the host pool's
  mapped address with the host table, for every row of the step. The kernel and the bytes are the same, so this is
  bit-exact: slower, never an error, eager, counted. The row takes a partition at its first step after one is free
  (a refill).
- **Bits.** The mirror holds the bytes the kernel stored, and select reads the same values at another address. 5(a)
  and 5(b) check this every step (§6's invariants).

**D5 — `qsa_select@2`: a row with n ≤ budget / ratio reads no pooled keys.** A step is dense only when every row
ends within the dense limit (`stream.py:107-115`). In a mixed step, `@1` scores every complete block of every row,
reading the pooled keys through the row's table. That is a −1 entry for a row without a mirror, which reads arena
bytes (A5, B4).
- `@2` states that such a row's selection is all of its blocks and that its table entries are unread.
- The change is made in `kernels.qsa_triton` and the oracle, with an L0 case for a −1 row.
- Short rows then never need a mirror, and a short request never takes a hold. Mixed steps also do less work.

**D6 — Staging: a fixed slab, and lending above it.**
- **The slab.** A fixed pool covers the staging of (`max_step_tokens` + the dense limit) tokens' blocks: ≈ 6.4 MiB
  at 1,088 B a token. A staged step that needs no more uses the slab and lends nothing, so short and dense prompts
  borrow nothing (B9).
- **Above the slab.** A step needing more borrows the staging maximum region (D2's order, just below the pass
  buffers) through `tenant.lend(n)`:
  - with the tail, in one `lend_range` from the staging region's base to the class's end, where the step lends a
    tail;
  - else in a **staging-only lend** at the step's start (a 200-token turn on a 200K row), returned at the step's
    `_give_back` like a tail.
- **Graphed steps** stage nothing.
- **Groups.** One region serves both groups in turn, sized by the larger of the target's and the MTP head's n. The
  head's catch-up `write_kv` reads it after `_give_back`. That is safe because the head's experts are in aux classes
  of their own (`offload.py:312-316`; A-N3).
- **Bits.** The attention reads the same table, units and splits at another base: bit-exact.

**D7 — QSA's rotary rows: the shared `rope.cos_sin`.**
- QSA passes `qsa_index` the table its `index_rope` unit already reads:
  `ctx.static(self.index_rope.fusion_facts()["cos_sin"], …, shared=True)`. This is the `rope.cos_sin[{theta},
  {rotary_dim},{max_positions}]` static of `rope@1`, which `qsa_index`'s contract already names (`qsa/kernels.py:27`).
- QSA keeps its own CPU-built table only where the rope kernel names none.
- Savings on every card: −32 MiB at 131,072 and −64 MiB at 262,144, with no tenant or hold for it.
- **Bits move.** The GPU-built and CPU-built tables differ: the lead's check on the RTX A5000 at 262,144 × 64, θ 1e7,
  found 3,130,242 elements differing over 262,143 rows, max abs 1.19e-7 (`inv_freq` differs too). Selection can move,
  so every history with QSA relocks (D10).

**D8 — Return at once; no idle timer.**
- A row's hold returns at the first launch after its release (D3).
- A resumed conversation regrows its hold and refills its pages. Bar 4 counts this, and bar 3b prices the refill.
- An idle timer is the lever if bar 4 misses. It would belong to the registry, not to QSA (B8).

**D9 — Core: two general seams.**
- **(a) Host-placed state keeps one sequence's tokens where no device paged pool bounds it** (≈ 2–4 lines).
  - Today `Ledger._pin_paged` sizes host-placed paged state at H = min(the device paged pools' tokens,
    `max_seqs × max_model_len`, what the host holds) (`core/holon/core/memory.py:351-384`).
  - D1 and D6 remove the device bounds (the device `idx` and the staging pool). Without a new bound the offload cards
    would pin twice the host KV: +4.0 GiB at 262,144 with `max_seqs` 2.
  - The rule becomes: the device paged pools' tokens, **or the paged floor (`paged_min_tokens`) where there is
    none**. It is general (no kind is named).
  - `paged_min_tokens` is not planned (`plans.py:45-46`), so H follows the user's setting, not the lock: the user's
    knob for host prefix capacity.
  - Proven on the toy kind (`core/tests/test_payloads.py`).
- **(b) Host epochs on the planner's view** (≈ 3–5 lines; an additive ABI field).
  - Plugins see `Pages.epoch` only as a device tensor (`core/holon/api/state.py:72-73`). Its host copy lives in the
    core's `StateManager` and is bumped at `release`, `_swap`, promote-into-place and `reset_padding`
    (`core/holon/core/state.py:456-457, 483, 523, 527-536`).
  - A planner that keeps derived device data of host-placed state must know which rows changed. Unit ids alone
    cannot tell: ids repeat after eviction and reuse, and a promote keeps ids while changing bytes.
  - The planner's view gains the host epochs (read-only).
  - Proven on a toy planner that caches per-row data and refreshes on an epoch change.

**D10 — The locks.**
- **The RTX 4090 and 5080** tune at `--max-model-len 262144` (`qsa.kv=auto` streams; D12 of long-context: the first
  rung that passes bar 2). They keep today's lock's drafting (k, subset) and `qsa.cache_tokens`.
- **The RTX 3090** relocks at 262,144.
- **Relocked for D7's rotary bits, and named:**
  - the RTX 5090's Qwen4 history;
  - Flash-Next IQ2_XS on the RTX 5080;
  - Flash-Next IQ3_S on the RTX 5090.

  GLM's DSA does not read QSA's table.
- **Every other history** advances on an identical trace (a store with no tenant lays out as today).
- One propagation round runs at the final head on all four cards.

**D11 — Follow-ups** (rfollow's spec, `local/tmp/bundle-b/research/rfollow.md`, with the coordinator's notes):
- **F1.** `ab.SPANS = range(8)` is passed as `--spans` (`tools/holon_tools/ab.py`); the verdict refuses a context
  with fewer spans. The tune's A/B spans must be disjoint from any spans judged later; this is recorded for K3-k3
  (§9).
- **F2.** `tune` carries the stored pools only when the class and the drafting (`max_draft_tokens`, `spec.k`,
  `mtp.vocab`, `mtp.vocab_min`) equal the start lock's; otherwise it measures them. Every snapshot records
  `headroom_gib` (free − the trace's peak) in its meta, not hashed. A check under 0.5 GiB is logged; it refuses only
  where the pools are pinned above what the engine sizes for itself.
- **F3.** `--draft-options KEY=` deletes the lock's key (core `cli.layered`'s rule, `cli.py:104-109`).
- **F4.** The plant `readahead_slot_reused` forces the bad order (request and wait for the read-ahead before the
  hits' copies), so it is caught on any file system. One GPU run with `TMPDIR` on a network file system.
- **F5.** `tune --prefill-ref`'s arm loads the reference lock's own build: the hub cache at its `source.toml`
  revision, identity-checked and recorded. No new flag.

**Rejected alternatives** (B10).
- **(A) A core elastic pool inside the fill pool, with a limit** (rk2 §4). It would save `qsa_index@3`, the mirror's
  upkeep, the per-turn refill (bar 3b), the +0.34 GiB of host RAM and D9 (a), since the device `idx` would stay a
  paged pool and bound H. Its costs:
  - ≈ 45–60 core lines of the 79 left;
  - a fill-to-capacity prefix cache, so giving back means evicting prefix entries and the conversation's KV with
    them, where the mirror's give-back keeps the conversation on the host and costs a refill.

  B wins on core generality and give-back cost.
- **(B) VMM remaps** are outside this bundle's scope ("without VMM").
- **(C) A mirror keyed by host unit** (refcounted pages, shared prefixes stored once, R = H). It needs an allocator
  with compaction for give-back, and per-unit generations to be reused across turns. Per-row partitions need
  neither; they cost floor bytes, not resident bytes. It is kept as §9's lever.

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Host-placed state bounded by the paged floor where no device paged pool is (D9 a) | `core/holon/core/memory.py` `_pin_paged` | none (behaviour) | `core/tests/test_payloads.py`, the toy kind |
| Host epochs on the planner's view (D9 b) | core planner view | additive field | a toy planner's refresh test |
| The tenant registry `std.tenants@1` (D2) | std protocol; `std.tiered` store implements it | std protocol (new) | std tests: grant, return, refusal; 5(c) |
| `lend_range` (D3) | `moe_resolve.*@1` | std contract minor (a new method; `lend_tail` ≡ a range) | L0 against `lend_tail` at hi = limits |
| Pooled keys host-placed, the mirror (D1, D4) | `std.mixers.qsa`, `qsa_index@3` | std contract (new major) | 5(a), 5(b), L0 |
| `qsa_select@2` (D5) | `std.mixers.qsa`, `kernels.qsa_triton` | std contract (new major) | L0 with a −1 row |
| Staging slab and lending (D6) | `std.mixers.qsa`, the registry's `lend` | none | 5(a), the counters |
| The shared rotary table (D7) | `std.mixers.qsa` units | none | 5(a); the relocks |
| Follow-ups (D11) | tools, judge | none | their tests |

## 6. Numerics, judge and predictions

- **What changes bits:** only D7 (the rotary table), on every QSA history. Nothing else does:
  - holds turn hits into misses served by the same kernels from host RAM;
  - the mirror holds the bytes the kernel stored;
  - staging moves its base;
  - the fallback reads the same bytes through another address.
- **Per-step invariants** (a debug hook the tests enable; it runs at every step of 5(a) and 5(b)):
  - every mirrored page below its row's end equals its host unit's bytes;
  - no residency entry maps into a held slot;
  - no held slot is on an empty stack, and every held entry returns to its own group;
  - every step that granted or returned would have run its graph unchanged.
- **Plants** (`judge/holon_judge/planted.py`); each fails 5(a) at its first bad step:
  - `arena_hold_keeps_expert`: a grown hold leaves one occupant mapped;
  - `mirror_no_refill`: an epoch change does not refill;
  - `mirror_write_host_only`: write-through skips the mirror;
  - `staging_over_r`: staging's region overlaps R by one unit;
  - `mirror_window_short`: a selecting row's hold is one page short.
- **Locks.**
  - The RTX 4090 and 5080 locks are new at 262,144: tune; L2 in the reference form on `v1-qwen3_5` and `v1-long`;
    snapshot ×3; approval delegated for a passing verdict.
  - The RTX 3090, RTX 5090 and the two Flash-Next histories relock the same way (D7).
  - Every other history advances byte-identical (prediction: unattended).

## 7. Memory fit (per card, computed; measured at bar 6)

**At rest** (no row selecting), the context tables against today's lock's:

| card | today's lock: pooled + staging + rotary (QSA's, shared) + maps | new lock at 262,144, at rest | arena gained |
|---|---|---|---|
| RTX 4090 (131,072) | 176 + 136 + 32 + 32 + 6 = 382 MiB | shared rotary 64 + maps 12 + staging slab 6.4 + other context-scaled ≈ 14 = ≈ 96 MiB | ≈ +285 MiB (0.28 GiB, ≈ 270 slots) |
| RTX 5080 (131,072) | 382 MiB | ≈ 96 MiB | ≈ +285 MiB |
| RTX 3090 (262,144) | 352 + 272 + 64 + 64 + 12 = 764 MiB | ≈ 82 MiB | ≈ +681 MiB (0.67 GiB) |
| RTX 5090 (262,144, device) | QSA rotary 64 | 0 | +64 MiB (outside the arena: the resident store) |

**During one 253,952-token request:**
- The mirror holds 352 MiB (its window is capped at 262,144). That is ≈ 570–600 MiB of experts with idle partners
  (D2).
- Staging up to 265 MiB is lent in staged steps only.
- The opt-in fixes 764 MiB, so decode runs ≈ 110 MiB larger than the opt-in and prefill about equal.

**Floor and class shares.**
- R's maximum at 262,144 is k × 352 = 704 MiB; with the staging maximum (265 MiB), 969 MiB. Both are floor bytes in
  the tail's class, gate/up Q4_K: 5.9–6.8 GiB on the RTX 4090, 3.7 GiB on the RTX 5080 and 6.4 GiB on the RTX 3090.
  That leaves ≥ 2.2 GiB on the RTX 5080 for its pass buffers, its 386 MiB plus peak loan, and a prefill pass outside.
- Both partitions are held only when two selecting rows are live. With H at one sequence, that means a shared prefix
  or two shorter rows. The worst case then holds ≈ 1.15 GiB of experts.

**Host** (m9).
- Against today's 131K locks, the pinned host grows by ≈ 2.2 GiB: host KV 1,360 → 2,720 MiB, raw keys 320 → 640,
  the MTP group ≈ 168 → 336, pooled keys +352.
- Against the opt-in, +352 MiB.
- Both fit long-context §7's host table at 8 GiB of state tier. Bar 1 records the host clamp line.

## 8. Core lines, tests and steps

**Core lines.**
- Today 5,861 of 6,000; the end must leave ≥ 60 (≤ 5,940).
- Nominal: D9 (a) 2–4 + D9 (b) 3–5 = 5–9. At bundle A's 2× seam ratio that is ≤ 18, ending ≤ 5,879.
- Rule: if the count passes 5,900, the lead escalates before adding more. The reserve is rcore's measured list
  (`local/tmp/bundle-b/research/rcore.md`): 21 lines of dead code (`Pool.capacity_dev`, `Pool.base`, `resize`,
  `Registry.items` / `__contains__`, `_Declared.items`, `_completes_block`, `plans.find`), 28 test-only and 17
  duplicated, 66 in all.

| Test | Catches |
|---|---|
| `core/tests/test_payloads.py`: host-placed paged state with no device paged pool pins the paged floor; a toy planner refreshes on a host epoch change | D9 |
| std tests (CPU providers): a hold takes whole entries, unmaps occupants, returns each entry to its group at the first launch after release; `lend_range` against `lend_tail` at hi = limits; the materialize check with R, staging maximum and partners; refusal under each precondition | D2, D3 |
| 5(c): `plugins/tests/test_moe_engine_loan.py`, a toy tenant on the loan fixtures (GPU) | D2, D3, D6 beside the loan and copies |
| `plugins/tests/test_qsa_stream.py`: 5(a), **one module, three engines over one trace** (device, own pool, arena), pairwise; the invariants every step; plants on the arena engine, caught at their first step | D1, D4–D7 |
| `plugins/tests/test_qsa_kernels.py`: `qsa_index@3` mirror write and `qsa_select@2` short rows against the oracle | kernels |
| tools/judge tests per D11 (each extends an existing test; rfollow's table) | F1–F5 |

The test module's time is a constraint (bar 9). Today's pair costs 10.6–12.4 s. The three engines share a module
scope, and plants reuse the arena engine. New tests are budgeted at ≤ 15 s of the default run.

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | The bimodality: per-span counters, nsys slow vs fast (running); §2 and bar 7 rewritten | bar 7 | 0.5 |
| 1 | Core D9 (a), (b) with toys; `std.tenants@1`; the store: R, whole-entry holds, step-start grants and returns, delta records, `lend_range` (contract, oracle, CPU provider, expert_io, promote) | core and std tests, 5(c) | 2.5 |
| 2 | QSA: host `idx` unit-major, the mirror (partitions, table, refill, fallback), `qsa_index@3`, `qsa_select@2`, the staging slab and lending, the shared rotary table, `qsa.mirror`, `qsa.hold_window`; 5(a) | 5(a), plants | 3 |
| 3 | Triton providers; L0 on sm_86 / 89 / 120 and memcheck; the Flash-Next 32K decode check (shared `qsa_triton`) | 5(d) | 1.5 |
| 4 | Qwen4 on the RTX A5000: 5(b), bar 6's ledger, the 253,952-token request; the panel's code review | stop: exact | 1.5 |
| 5 | D11's follow-ups (a separate builder, in parallel with 1–4) | bar 8 | 1 |
| 6 | Propagation round at the final head: new locks on the RTX 4090 / 5080 (262,144); relocks of the RTX 3090, the RTX 5090's Qwen4 and both Flash-Next histories; every other history | `check_locks --release` | 2 |
| 7 | Acceptance: bars 1–4, 6, 10 on their cards; suite time; README | the speed table | 3 |

## 9. Risks and deferred items

- **R1 — the refill on follow-ups at depth:** bar 3b's predicted 0.95–0.98 is the design's known cost. The lever is
  the deferred reuse across turns, below.
- **R2 — partner slots:** whole-entry holds cost ≈ 1.6–1.7× their bytes in experts. Lending a held entry's partner
  slots to a step's ring and staging, or holding per-class ranges (A1's first fix), would bring this to ≈ 1×.
  Measured at bar 3. Taken up only if bar 3 or 4 misses.
- **R3 — the bimodality** may sit in code K2 touches (the loan, the allocator margin). Step 0 decides, and the RTX
  4090's 1K statistic stands until then.
- **R4 — the rest-arena prediction** rests on S6b's linear slot model. On the RTX 4090, the ±6 % lottery can mask
  it at 1K; the paired statistic and the escalation rule handle that.
- **Deferred:**
  - **K3-k3** (the next bundle): a vocabulary meeting bar 5 (a) out of sample at any k. F1 interacts with it: the
    tune's A/B now reads spans 0–7, so K3-k3's count must exclude 0–7, and its 5 (a) judge spans must lie outside
    them (`qwen4-long`'s disjoint spans, or a third tier of candidates).
  - **Mirror reuse across turns**, keyed by host unit with per-unit generations (a core seam). This removes bar 3b's
    refill.
  - An idle-return timer (D8).
  - The block caches made elastic (C at rest).
  - Binding host pools near the GPU.
  - VMM.

## 10. Review log

**Rev 0 → rev 1** (panels A, B and C, round 1; the coordinator's rulings 2026-12-15). Rev 0 had 17 major, 25
minor and 13 nits. Where the panels agreed, rev 1 changes shape rather than patching:
- one streamed path;
- per-row partitions;
- the shared rotary table;
- `qsa_select@2`;
- grants at the step's start;
- immediate return.

| Finding | Panel | Change |
|---|---|---|
| A1 a hold strands partner slots (1.61×); returns have no group | A major | D2: whole entries on a held list, each returned to its group; priced in §7 and bar 3; R2 |
| A2 the refill trigger needs host epochs | A major | D9 (b): host epochs on the planner's view (core, counted in §8) |
| A3 / B2 / C-M5 per-row pages overflow R on shared prefixes; no defined behaviour | A, B, C major | D4: fixed per-row partitions (cannot overflow); the coordinator's fallback (host reads, bit-exact, never an error) where no partition is free; tested in 5(a) |
| A4 / C-M7 / B9 staging collides with R; small staged steps lend nothing; the profile has no tail | A, C major; B minor | D2's order [cache \| R \| staging max \| buffers \| loan]; D6's slab and staging-only lend; R in the own tail on non-lending layouts |
| A5 / B4 short rows in sparse steps read −1 pages | A, B major | D5: `qsa_select@2` |
| A6 / C-M6 no GPU exactness for holds, loan, copies or growth beside graphs | A, C major | bar 5 (b) on the RTX 5080's options with a prefix hit and a small window; 5(c)'s toy tenant; §6's invariants |
| B1 / A10 `auto` cannot decide at spec time | B major; A minor | D1: one streamed path, the home chosen at `before_materialize`; `qsa.mirror=pool` the only override |
| B3 / A13 the rotary tenant | B major; A minor | D7: the shared `rope.cos_sin`; bits move; relocks named (D10) |
| C-M1 bar 2's predictions overstated | C major | §1 from S6b's reversed slopes; 0.28 / 0.67 GiB |
| C-M2 / C-M3 the 0.99 floor against the RTX 4090's lottery and the RTX 5080's noise | C major | §1: measured sds; floor 0.985 a cell with a 0.99 card geomean; 16 spans, paired ratios and the escalation rule; the simulated odds |
| C-M4 the per-turn refill unmeasured | C major | bar 3b; the refill on a copy stream; R1 |
| A7 hold evictions through `_unmap` | A minor | D3: record kinds of their own, applied before `begin()` |
| A8 / B8 / C-m2 / C-m3 return timing; the idle timer | A, B, C minor | D3 / D8: return at the first launch after release; no timer; bar 3c |
| A9 capture keys | A minor | D3: grants outside the forward; keys today's; refill steps eager; padding plans never refill |
| A11 per-tenant ranges, compaction | A minor | per-row partitions: each hold is its own prefix; no compaction |
| A12 / C-m11 refill cost and order | A, C minor | host `idx` unit-major; one DMA a run; before the first `qsa_index` |
| B5 a clamp has no channel | B minor | D2: R and the staging maximum in `least`, `pref_units` and the floors |
| B6 preconditions | B minor | D2: preconditions; refusal tested |
| B7 the protocol's home, ordering, write before grant | B minor | D2 `std.tenants@1`; D3 grants before any layer |
| B10 alternative A described by its weak point | B minor | D11's rejected alternatives |
| C-m1 SM stores into mapped memory | C minor | D4: staged writes via scratch and DMA |
| C-m4 the warm-up's hold over bar 2's spans | C minor | D3 / D8: returned at the first launch after the warm-up |
| C-m5 bar 3's protocol | C minor | bar 3 fixed (corpus, spans, tokens, arms, session) |
| C-m6 plants by chance | C minor | §6's invariants; three plants added |
| C-m7 test economy | C minor | one module, three engines, §8 |
| C-m8 W a knob | C minor | `qsa.hold_window` |
| C-m9 host against today's lock | C minor | §7 host |
| C-m10 other context-scaled bytes; bar 2b's prediction | C minor | §7 counts them; 2b predicted per cell |
| C-m12 holds from one class | C minor | §7 class shares; bar 6 logs per-class slots |
| A-N1 `pref_units` | A nit | D2 |
| A-N2 views after the store's layout | A nit | D2 |
| A-N3 one staging region for both groups | A nit | D6 |
| A-N4 / B-N2 return timing in launch numbers | A, B nit | D3 |
| B-N1 `lend_tail` as a range | B nit | D3 |
| B-N3 no tail: fall back | B nit | D2's preconditions |
| B-N4 no `--prefill-ref-model` | B nit | F5 |
| B-N5 the RTX 5090 relocks; `qsa_index@2`'s streamed use retires | B nit | D1, D10 |
| C-n1 "slow" defined | C nit | §1 |
| C-n2 slots for the gain | C nit | §7 |
| C-n3 S6b's off row is the lottery's evidence | C nit | §2 |
| C-n4 MTP decode guard | C nit | bar 2 |

## 11. Record

(Empty until measured.)
