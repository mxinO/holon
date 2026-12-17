# v1 — Arena tables: QSA's context tables inside the expert arena, 262K by default on every card

Status: **design rev 5b** (2026-12-15). The challenge panel has done six rounds and two delta checks; all three panels are clean. Its three reviewers cover
correctness against the code (A), architecture and generality (B), and numerics, performance, memory and
testability (C).

- Rev 1 merged the first round.
- Rev 2 merged the second round and the coordinator's rulings on rev 1. Those rulings confirmed the floors, confirmed
  the RTX 4090's 1K rule, named the relocks, and brought cross-turn mirror reuse into scope if its core lines fit.
  They do fit (§4 D9, §7, §8).
- Rev 2a added the coordinator's conditions on rev 2: the no-fallback guarantee at materialize, with run-time
  assertions, and D12 recorded as a win.
- Rev 3 merges the third round.
- Rev 4 merged the fourth (no majors) and adopted panel B's simplification: staging in the store's per-step
  whole-expert tail.
- Rev 5 reverts that simplification. Round 5 found four majors in it (that tail code anchors at each class's top and
  was built for exclusive tiers). Under the coordinator's guardrail it is cut, not patched: staging keeps rev 3's
  fixed range S, which round 4 found free of majors, with round 4's fixes.
- Rev 5b as built (step 1, 2026-12-16): D6 restated for S's range as a hole in the lendable slots and the rounds'
  term (the fix for step 1's intermittent SHORT); D2's non-lending R and its block note; D11's F2 and F5; §7 and
  bars 3 and 3b for S's size; §9 for the bimodality's evidence. §4 ends with the deviations as built.
- As built (steps 2–4, 2026-12-16): D4's graphed check (Q 7), D9 (a)'s block rounding with no refusal (Q 19), and
  homes viewed per use (Q 22), in §4's list.

§10 maps every finding to its change. §1–§9 hold the design and its predictions, fixed before any bar is measured.
§10 is the review log and §11 the record. Spike records stay local until a section cites them; they then go to
`docs/dev/evidence/` under the names used here.

**Scope** (coordinator, 2026-12-15). This is bundle B of the plan to beat the leading consumer-GPU engine (Strata,
the yardstick) with Holon's own methods. It delivers plan §10's "VMM ledger + live rebalance KV ↔ experts", without
VMM.

- **K2.** QSA's pooled keys, its rotary rows and the staging a staged step borrows move into the expert arena. They
  take experts only while a long request needs them, and sit at fixed bases so CUDA graphs stay valid. Outputs stay
  bit-exact.
  - **Goal: 262,144 tokens by default on all four cards** (RTX 5090, 3090, 4090, 5080), with no slowdown on short
    prompts and none on follow-up turns at depth.
  - Today the RTX 4090 and 5080 default to 131,072. 262,144 is opt-in at a cost: `v1-draft-start.md` §11 bar 12 has
    the RTX 4090's 3.lock at 0.877 for 1K prefill with MTP off and 0.904 with MTP.
- **First, the RTX 4090's 1K prefill/decode bimodality**, resolved with an nsys capture of a slow span against a fast
  one (§2, step 0).
- **Small follow-ups** (tools, judge and tests only; no lock outdated):
  - D3's subset guard on ≥ 8 spans;
  - `tune` re-measures the pools when an adoption changes the drafting, and records the headroom;
  - `tune` unsets a planned option;
  - the read-ahead plant made deterministic (robust to a network `TMPDIR`);
  - `tune --prefill-ref` runs the reference lock on its own build (D11).

Out of scope: K3-k3, the larger or per-k draft vocabulary (the next bundle, §9).

**Rev 5 in brief.**
- **Pooled keys.** When the KV streams, the host holds the authoritative pooled keys. A device mirror holds per-row
  partitions in the arena, or a unit-keyed pool of its own where no store can host it.
- **Tags.** Every mirror page is tagged with its host unit and that unit's generation, which the core now exposes.
  A row refills only the pages whose tags differ.
- **Parking.** A finished row's partition is parked, not returned, so the conversation's next turn resumes it with no
  refill.
- **Holds** take whole expert entries from ranges paired across the expert classes. Partitions are made of entries,
  so every held byte is usable (1×).
- **The store** pulls what each tenant needs from the step's plan before launch, and applies grants and returns in
  eager steps only. Graphed steps are untouched.
- **Tags apply in every home**, the unit-keyed own pool included.
- **Short rows** never read pooled keys (`qsa_select@2`), so a short request never holds anything.
- **Staging** keeps a small fixed slab. Steps that need more borrow just enough of S's first entries, as borrowing
  steps, with S's range withheld from those steps' lending only.
- **QSA's rotary table** is the shared `rope.cos_sin`.
- **Core** gains the paged-floor bound, per-unit generations and read-only host epochs: 8–12 lines.

## 1. Goal and acceptance (bars, statistics and predicted verdicts fixed here, before measuring)

**The locks compared.**
- **The new lock:** a card's newest Qwen4-35B-A3B lock that this milestone writes (build `@b0d5080f9d920c25`).
- **Today's lock:** the card's newest lock at `main` 6b5bdc78.
  - RTX 3090: `2.lock` (262,144, host).
  - RTX 4090: `3.lock` (131,072, host, `qsa.cache_tokens` 24,576).
  - RTX 5080: `2.lock` (131,072, host, `moe.lend_peak` on, `moe.loan_fixed_mib` 386).
  - RTX 5090: `3.lock` (262,144, device).
- **The opt-in:** today's lock at `--max-model-len 262144`.

Each arm runs as served from its lock (`--auto`), in its own frozen worktree and venv, importing its own tree and
using its own build's model.

**Statistics** (fixed now; the floors and the RTX 4090's 1K rule are confirmed by the coordinator).
- **Protocol.** `bench/offload_ctx.py`, ABBA rounds in one session, clocks screened before and after. `--corpus
  qwen4`, spans 0–7 (the RTX 4090's 1K prefill cells: 0–15).
- **Values.** An arm's round value is the median over its spans. A ratio is the two arms' round values. The verdict
  is the median of 3 rounds' ratios.
- **Near the floor.** A median within 0.003 of a floor runs 3 more rounds, and the median of 6 decides. Within 0.003
  after 6, the cell is escalated, not rerun.
- **More rounds by default** for cells whose measured round sd exceeds 1 % (the RTX 5080's 4K and 32K prefill): 9
  rounds, the median of 9 deciding. Bar 3b: 6 rounds.
- **Measured noise.** The round-to-round sd of a fixed A/B pair's round ratios, from bundle A's acceptance sessions
  (`local/tmp/bundle-b/lead/round_sd.py`), as the median / max over pairs:

  | card | 1K prefill | 4K prefill | 32K prefill | decode 1K / 4K / 32K |
  |---|---|---|---|---|
  | RTX 4090 | 1.2–1.5 % (the lottery, §2) | 0.13 / 0.26 % | 0.03–0.1 / 0.18 % | 0.07–0.1 / 0.25, 0.03–0.05 / 0.06, 0.04–0.2 / 0.36 % |
  | RTX 5080 | 0.3–0.5 / 0.81 % | 0.1–0.13 / 1.69 % | 0.1–0.15 / 1.67 % | 0.03–0.13 / 0.40, 0.04–0.3 / 0.76, 0.04–0.11 / 0.21 % |
  | RTX 3090 | 0.30 / 0.62 % | 0.24 / 0.51 % | 0.12 / 0.27 % | 0.21 / 0.45, 0.17 / 0.33, 0.15 / 0.22 % |

- **Bar 2's cells**, the RTX 4090's 1K prefill excepted.
  - Floor **0.985** a cell.
  - The **geometric mean of a card's twelve cells** must be ≥ 0.99. A cell enters at its verdict's value (the RTX
    4090's 1K cells at the paired statistic below). An escalated cell enters at its measured value. The near-floor
    rule does not apply to the mean.
- **The RTX 4090's 1K prefill cells** (§2: per-span levels are deterministic per configuration). Unless step 0's
  fix lands in this bundle (bar 7), they use spans 0–15 and the statistic below.
  - **Statistic:** the median over spans of each span's paired ratio (new / today, both arms in the same round); the
    verdict is the median of 3 rounds of it. Floor 0.99.
  - **Slow span:** one below 0.93 × its arm's own 75th-percentile span.
  - **Escalation:** a miss where the new arm has more slow spans than today's is escalated with the per-span table,
    not ruled a fail.
  - **Reported alongside:** §1's own statistic, the per-span table and both arms' slow-span counts.
- **MTP decode at 4K and 32K** is gated on ms per verify pass, with tokens per pass reported beside it. D7 moves the
  pooled keys' low bits, and with them selection near ties (C-m3). Equal outputs are required at 1K only, where rows
  stay dense.
- **The odds** (`local/tmp/bundle-b/lead/stat_sim2.py`): every gated cell (bars 2, 3, 3b and 4, plus the three
  geometric means: 63 in all) sits at the low end of its prediction.
  - **At each cell's measured max sd:** P(at least one ruled false fail) = **0.029**; P(at least one escalation) =
    0.34.
  - **At the median sd × 1.5:** 0.001 and 0.04 (`stat_sim.py`).
  - **The RTX 4090's 1K cells:**

    | gain g | p(slow) today / new | P(fail) | P(escalate) |
    |---|---|---|---|
    | 1.05 | 0.25 / 0.25 | 0.000 | 0.004 |
    | 1.05 | 0.25 / 0.40 | 0.002 | 0.064 |
    | 1.05 | 0.15 / 0.60 (bar 12's pattern) | 0.071 | 0.53 |
    | 1.00 | 0.25 / 0.25 | 0.023 | 0.12 |

| # | Bar | Predicted |
|---|---|---|
| 1 | **262K by default:** `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag serves 262,144 tokens unclamped on each card's desktop (the context line), answers a chat request, and serves one 253,952-token request. Free VRAM after the start and after the long request recorded | pass on all four cards |
| 2 | **No slowdown on short prompts:** the new lock against today's lock, as served, at 1K / 4K / 32K. Prefill and decode, MTP off and as shipped (the lock's k and subset), on the RTX 4090, 5080 and 3090, by the statistics above. On the RTX 5090 (no expert arena; relocked for D7): ≥ 0.985 at 1K / 4K / 32K against today's lock | Gains from S6b's slopes reversed (`v1-long-context.md` §11), for a rest arena larger by ≈ 0.28 GiB (RTX 4090, 5080) and ≈ 0.67 GiB (RTX 3090), §7. **1K prefill:** RTX 4090 **+5–8.5 %** on the gated median, mostly from slots: the slow spans D12 lifts do not enter a median of 8 with 2 slow (C-M1). D12's win is recorded on the mean over spans (+2.6–4.1 %) and the 1K TTFT sum (+3.2–4.7 %), reported beside (C-m1, round 4); RTX 5080 +1.2–3 % off, +0.5–1 % MTP; RTX 3090 +0.5 % off, +2 % MTP. **4K and 32K prefill:** +0–0.3 % (RTX 4090); 1.000–1.002 elsewhere. **Decode:** 1.000–1.005: graphed steps run no grant work (D3), and a 4K or 32K row holds 16 or 55 MiB at 1×. **RTX 5090:** 1.000 |
| 2b | **Against the 33,792-token reference locks** (`a748c69c`'s; bundle A's bar 3b floor): prefill at 1K / 4K / 32K with MTP, reported | Today's 3b values plus bar 2's gains: RTX 4090 ≈ 1.04 / 0.98 / 0.985; RTX 5080 ≈ 0.99 / 0.99 / 0.995; RTX 3090 ≈ 0.99 / 0.99 / 1.00 |
| 3 | **Long requests:** on the RTX 4090 and 5080, the new lock against the opt-in. `--corpus qwen4-long`; one 131,072-token and one 253,952-token prompt (span 0 each); 256 generated tokens; MTP off and on; 3 ABBA rounds in a session of its own. TTFT ratio ≥ 0.97 and decode ≥ 0.98. Per request: held bytes, grows, staging lent, refilled pages | TTFT 0.99–1.01: the mirror holds 352 MiB at 1×, staging lends ≤ 266 MiB at 1× in staged steps (whole entries, wholly in S: Q's deviation 2), and the opt-in fixes 764 MiB; the late chunks run ≥ 50 MiB above it. Decode 1.00–1.02 (the arena ≈ 316 MiB larger than the opt-in's) |
| 3b | **Follow-up turns at depth:** `offload_ctx --shared-prefix --corpus qwen4-long` on the RTX 4090 and 5080. A primed C-token prefix, then 1,024-token tails generating 256: C = 129,792 against today's lock, and C = 253,952 against the opt-in. 8 tails a round, 6 rounds. TTFT ratio **≥ 0.985**. Recorded: refilled pages (0 expected after the first tail), held bytes, and the first tail after a short request (a returned hold: regrow + refill), reported beside | **0.995–1.01:** each tail resumes the parked partition (D4: no refill, no regrow). At 129,792: new rest 96 + mirror 187 + staging ≤ 138 MiB (wholly in S: Q's deviation 2) = 421 MiB against today's fixed 382, ≥ −39 MiB at worst. At 253,952: 714 against 764 MiB. The first tail after a short request: ≈ 0.95–0.97 |
| 3c | **A short prompt right after a long request** (reported): a 1K prompt after a 129,792-token request, the new lock against today's lock | 1.00–1.02: the parked hold returns at the 1K request's first launch (D4), leaving ≈ 187 MiB of empty slots that its misses fill. The new rest arena is still ≈ 100 MiB above today's lock |
| 4 | **Agent work:** the long phase of `bench/agent_bench.py` (one conversation to ≥ 180K, side requests, a subagent) on the RTX 4090 and 5080, the new lock against the opt-in, 3 ABBA rounds. TTFT-sum ratio ≥ 0.95 and decode ≥ 0.98. Counted per phase: grows, parks, resumes, returns and refilled pages | TTFT-sum 0.99–1.02: main turns resume their parked partition. Only a turn after a short side request refills (≤ 250 MB, 0.6–0.8 % of a 4–8K turn). Decode 1.00–1.02 |
| 5 | **Exact.** (a) CPU, one module (§8), three engines over one trace, compared pairwise and bitwise (logits every step, drafts, outputs): device KV (`qsa.kv=device`); host KV with the own-pool mirror (`qsa.mirror=pool`); host KV with the arena mirror (the offload store on the CPU providers, a small arena, a small `qsa.hold_window`). The trace is listed below the table, with §6's invariants every step and the counters > 0. (b) GPU, RTX A5000: Qwen4 with the RTX 5080's lock options (`moe.lend_peak` on, `moe.loan_fixed_mib` 386) at a memory fraction where holds unmap mapped experts with admissions in flight. Arena mirror against own pool, graphs and overlap on, bitwise: `prompt_logprobs` of a 65,536-token prompt, a second request resuming its prefix (a parked partition), a third after a short request (a GPU refill), a 512-token greedy decode at `qsa.hold_window` 64. The same invariants and counters. (c) A GPU std test: a toy tenant on the `test_moe_engine_loan.py` fixtures (loan on) writes a pattern into its held and lent ranges and checks both after every step against an unchanged resident output. (d) L0 for `qsa_index@3`, `qsa_select@2` and the store's `lend_range` and grant kernels, on sm_86, sm_89 and sm_120, plus `compute-sanitizer` memcheck. (e) The plants of §6 each fail (a) at their first bad step | pass |
| 6 | **Memory accounting:** the start logs each class's bytes and R's and S's ranges in it (§7). Held bytes and per-class slots recorded at rest, after a 253,952-token request's start, parked, and after its return. The rest arena of the new lock against today's lock's matches §7 within 32 MiB on all three offload cards. On the RTX 5080 the start log shows the activation loan granted (`moe.lend_peak` on drops it silently otherwise; C-m3) | pass |
| 7 | **The bimodality** (step 0): the cause of the RTX 4090's per-span 1K levels named with an nsys capture of a slow and a fast span of one arm; the fix's home and cost stated. If the fix lands (D12): the RTX 4090's 1K cells revert to §1's own statistic on spans 0–7 before measuring. Gated as a **counter check** on bar 2's RTX 4090 1K sessions, every span and round of the new lock: no ring call lends more than the class's shortfall, except a still-short class's last call, which lends at most a pass's staging (C-m2; C-m1, round 4). `ring_ok` partial counts and the experts streamed per role are recorded per span. A slow span that remains (below 0.93 × the arm's 75th-percentile span) is escalated with its capture, not ruled | §2: the ring's last lending call (an nsys capture on the RTX 4090's layout, reproduced to the slot on an RTX 3090, confirms it; the RTX 4090 capture runs when a steady card frees). D12 keeps 14–35 % of the over-lend (a still-short class's last call still lends up to a pass's staging): the slow spans rise to ≈ 0.93–0.98 of the fast level, a win on the mean and the TTFT sum |
| 8 | **Follow-ups (D11):** each with a test that fails without it | pass |
| 9 | **Generality and size:** core gains only general mechanisms (`check_core_denylist`), each proven on a toy plugin. Core ends ≤ 5,940 lines (§8); ABI changes additive; `run_all.sh` and `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against `main` after a cool-down. The ratio of the sums of per-test-id medians over the ids both arms run must be ≤ 1.01; a call over 3× its id's median across all arms is excluded as a stall. New test ids add ≤ 15 s to the default run | pass |
| 10 | **Against Strata (reported, not gated):** on the RTX 4090, Holon's new lock as served against Strata as served, at its default (131,072, `--kv-resident` 32,768) and at `--max-context 262144`. 1K and 32K TTFT and decode; the 253,952-token request's TTFT and decode where Strata starts; bar 3b's tails at 129,792 | Holon ahead at 1K prefill and on tails at depth (Strata keeps ≈ 0.71 GiB of full-context tables at 262K and trims its K/V growth at the next request, §3) |

**Bar 5 (a)'s trace** covers:
- growth at a prompt's chunks and in decode;
- a park, then a resume by the same conversation (pages reused, none refilled);
- a park returned by a short request, then a resume (refill);
- a parked partition taken by another conversation (all its pages stale);
- a publish swap, a promote into place and a unit reused after eviction (stale tags by generation);
- a conversation demoted to the state tier and resumed (a tier promote into host units), on all three engines;
- a startup-profile row that parks, then a real request after the final materialize (tags cleared);
- a preemption and MTP drafting;
- two concurrent long rows sharing a prefix;
- a short row beside a long row in a sparse step;
- a 200-token turn and an 8-token turn on a long row (staging lends in modes `stage` and None);
- holds that unmap mapped experts.

Every step checks §6's invariants. Counters asserted > 0: grows, parks, resumes, returns, pages reused, pages
refilled, experts unmapped by holds, staging lends.

**Owner-held bars:** none. The coordinator confirmed bar 2's floors (0.985 a cell, 0.99 for the card's geometric
mean) and the RTX 4090's 1K rule. Bar 3b's 0.985 follows from the ruling on cross-turn reuse.

## 2. What we know (records)

- **The cost of 262K on the 16 and 24 GB cards is expert slots, not step time.** A 1K prefill on the RTX 4090 is
  bound by copying the experts VRAM does not hold: TTFT follows the slots linearly, at ≈ 1.06 MiB of copies a lost
  slot (`v1-long-context.md` §11, "a knife edge at 196,608"). On the RTX 5080, 262,144 against 131,072 cost 400 slots
  and 4.2 % of 1K TTFT, all of it GPU-busy expert copies under nsys.
- **S6b** (`docs/dev/evidence/lc_s6b_rtx-{4090,5080,3090}_2026-12-12.json`): arena bytes taken away, 1K prefill.

  | hold (GiB) | 4090 off | 4090 MTP | 5080 off | 5080 MTP | 3090 off | 3090 MTP |
  |---|---|---|---|---|---|---|
  | 0.15 | 0.966 | 0.965 | 0.992 | 1.004 | 0.998 | 0.999 |
  | 0.23 | 0.889 | 0.948 | 0.990 | 1.004 | 0.997 | 0.998 |
  | 0.34 | 0.918 | 0.920 | 0.981 | 0.991 | 0.997 | 0.997 |
  | 0.60 | 0.838 | 0.865 | 0.959 | 0.974 | 0.995 | 0.978 |

  At 4K the same holds cost the RTX 4090 0.2–0.4 % and the other cards nothing. The RTX 4090's off row is not
  monotone (0.889 at 0.23, 0.918 at 0.34): the per-span lottery below.
- **What scales with the context** (rk2's spec, from the code's formulas; the measured stage-2 delta of 0.369 GiB
  agrees). Going from 131,072 to 262,144 adds:
  - pooled keys +176 MiB (10 target layers and the MTP head's one, 1,408 B a token);
  - staging +136 MiB (1,088 B a token);
  - the two rotary tables +32 MiB each (QSA's `cos_sin` and the shared `rope.cos_sin`, [P, 64] f32 each);
  - maps and their statics ≈ +6 MiB;
  - other context-scaled bytes ≈ +12–16 MiB (long-context stage 2's ≈ 23 MiB, less the maps).

  The block caches (C units a layer) do not scale.
- **K2 spike** (bundle A, `local/evidence/edge_k2k1_2026-12-15.json`, RTX 4090 and 5080, at 33,792 tokens):
  - The host-KV lock's 1K prefill ran 1.054 of the device lock's on the RTX 4090 (more slots).
  - Slot-equalized: 0.935 median / 0.961 pooled on the RTX 4090, and lumpy; 1.004 on the RTX 5080.
  - Under nsys at equal slots, the streamed path adds ≈ 1 % at 1K (host launches and copies).
  - At 4K and 32K, host KV runs 1.5–1.8 % slower on both cards (a known term, not this bundle's).
- **The RTX 4090's bimodality** (`v1-draft-start.md` §11's per-span tables).
  - **The pattern.** 1K MTP prefill levels cluster at ≈ 3.6, 3.9–4.0, 4.1–4.25, 4.3–4.5 and 4.6–4.8K tok/s a span,
    deterministic per (configuration, span). The level is not decided by slots, routed experts, hit rate or least free
    memory.
  - **The amplitude** between configurations is ≈ ±6 % at equal slots: 2.lock against its old-shard arm 0.939; K2's
    equal-slot pair 0.935 / 0.961; the subset alone 0.899 at identical routed experts and hits.
  - **Step 0, preliminary** (runner's counters; the RTX 4090's 3.lock run on another 24 GB gen4 card at the RTX
    4090's free memory, every steady RTX 4090 being held):
    - No allocator retries, no new segments, no loan overflow, every class streamed: the allocator (H1) and the loan
      (H2) are out.
    - What varies by span is the ring's lending (`Lent.begin`, `std/holon_std/tiered/ring.py`). It lends whole
      experts in up to 4 rounds, each sized to twice a layer's most non-resident pieces. Its **last call asks the
      worst case (`buffers × experts` = 512 slots) for any class still short, even by 1 slot.**
    - Spans 3 and 4 fell 2 and 8 slots short after call 3. They lent 394 and 352 experts and streamed 27–40 % more
      H2D. The next span then started with those slots empty.
    - On the copy-bound RTX 4090, +0.8–1.2 GB of H2D is +30–50 ms of a ≈ 230 ms TTFT: the recorded 4.6K → 3.6–4.0K
      levels. The levels are discrete because the worst-case call is per class.
    - An nsys capture of the same arm, on the RTX 4090's layout reproduced to the slot on an RTX 3090 (every steady
      RTX 4090 was held or throttled), confirms it: the slow spans copy 500–800 MiB more experts host → device at the
      same rate (22.7–22.8 GiB/s), with equal kernel time, equal GPU idle and no allocator calls. The prefill is
      copy-bound, so the extra bytes are the extra 20–26 ms. The RTX 4090 capture runs when a steady card frees.
    - The fix's home is `std.tiered`'s ring (this bundle's code): a short class's last call lends max(want, a
      pass's staging), not the worst case (D12). It is bit-exact, because a lent expert's bits do not depend on its
      slot.

## 3. Prior art: Strata (studied, not copied; `local/refs/Strata` at 209be8e61, MIT; rstrata's spec)

- **`--kv-grow`** (its GGUF engine, `engine/src/program/generate.cpp` ~11926–12150, `engine/src/core/vmm.cpp`):
  - Each resident QSA layer's K/V arrays get a VMM range reserved for the full context. 2 MiB chunks are mapped as
    requests reach them, taken from expert-cache slots just below the prompt path's loan.
  - Growth is synchronous on a quiesced device, in 8,192-cell steps (mid-decode too). It is trimmed at the next
    request with a 16K-cell hysteresis.
  - Evicted experts are computed **on the CPU**, to a 3e-3 tolerance (`kernels/cpu/expert_parity.cpp`), so outputs
    move with residency. Slots are refilled from the static profile, not with the experts they held.
  - It is off by default, and off under KV streaming among ten conditions: at long context, Strata as served never
    runs it.
- **Its fixed tables.** Pooled index keys (320 MiB at 262K), the rotary table (64 MiB) and score buffers stay at full
  context in VRAM in every mode: ≈ 0.71 GiB at 262K with 32,768 resident KV cells. Its default context is 131,072 on
  every card; KV streams from 64K up on cards ≤ 24.5 GB.
- **Holon's way here:**
  - Every context table borrows, not only the K/V (which Holon already streams).
  - Fixed offsets in the existing arena, with no driver remaps.
  - Whole expert entries paired across classes, so a hold costs its bytes and no more.
  - Evicted experts stay on the GPU path (a hold turns hits into misses served from host RAM by the same kernels),
    so outputs are bitwise independent of holds.
  - A conversation's partition is parked between its turns and resumed without a copy.
  - Short prompts never borrow.

## 4. Decisions

**D1 — One streamed path: pooled keys host-authoritative, with a device mirror.**
- **The host copy.** When `qsa.kv` streams, QSA's `idx` spec is host-placed (`StateSpec.host`, as `kv` and `idx_raw`
  are; `std/holon_std/mixers/qsa/stream.py:92-104`). It is unit-major (`segments=1`), so one host run of units is one
  contiguous copy. The core's units, page table, prefix cache and state tier keep pooled keys as they keep the KV.
- **The mirror.** A device mirror of the selecting rows' pooled pages is what `qsa_select` reads (D4). Its home is
  either:
  - **R**, the arena region (D2), where the tenant registry accepts it; or
  - **its own pool**, unit-keyed: mirror page = host unit id, so its table is the host table. It holds H tokens
    (today's device `idx` bytes) and serves any number of rows; it has no partitions and no holds.
- **Who decides.** QSA registers a fallback pool spec with the registry (B-P2). Whoever decides requests the pool
  when the mirror cannot live in R, in its own `before_materialize`: the store when it refuses, or a store-less
  registry. QSA reads its home lazily at its first launch (D2).
- **Override.** `qsa.mirror=pool` (a registration flag) forces the own pool.
- **Retired.** Today's streamed path, with a device `idx` pool, retires; `qsa_index@2` keeps only its resident use.
- **Bits.** Equality with today is proven transitively: 5(a) shows device = own pool = arena, and long-context's
  1(d) identity (streamed against `qsa.kv=device`) stands.
- **Host RAM:** +1,408 B a token of H (+0.34 GiB at 262,144, one sequence).

**D2 — The tenant registry: a pull protocol; R and S in ranges paired across classes; partitions made of entries.**
- **The protocol.** `std.tenants@1` is a documented, versioned shared-object protocol under its own key in
  `BuildCtx.shared`, created by whoever asks first, so QSA imports nothing from `std.tiered`.
  - `register(name, need, unit_bytes, parts, part_bytes, pool) -> Tenant`.
  - `need(plan: BatchPlan) -> {"hold": {part: nbytes}, "lend": nbytes}` is called by the host before launch. A
    tenant whose `need` returns anything for a step gives that step no graph key (D3).
  - **An obligation of the protocol** (B-m2, round 5): a tenant must own a planner, because only planners give graph
    keys (`executor.py:176-180, 589-594`) and `before_launch` cannot veto graphing. Its planner gives no key to a step
    for which its `need` answered, carried by `plan.step` (`need` sees the unpadded plan, the planner the padded one;
    B-n1, round 5). The store's pending-range assertion (D3) catches a tenant that breaks it. The toy tenant's std
    test covers it. A planner-less tenant would need an optional `graphable(plan)` on shared objects (§9).
  - `pool` is the fallback pool spec (D1).
  - `tenant.home` is read lazily at the tenant's first launch (B-N2: QSA's `after_materialize` may run before the
    store's). Its value is either `("arena", pool, part_pages, s_units)` (the arena's `Pool`, viewed at each launch)
    or `("pool", pools)`. Neither holds a view of the pool's bytes, nor does a tenant keep one between steps: the
    start sizes the pools once the warm-up's minimum pools are freed, and a view kept then pinned the minimum arena
    (2.9 GiB on an emulated RTX 5080), which the start counted as used.
  - `facts` = {tail class, R's and S's bytes per class, the preconditions met}.
  - Contract: **holds never change outputs.**
- **Preconditions.** The store accepts tenants only where that contract holds:
  - a device-owned placement policy with `lend_range`;
  - inclusive tiers (decided in the store's own `before_materialize`, `moe.fit` included; `store.py:313-337, 568`);
  - `moe.ring_lend = tail`;
  - no CPU share (`moe.cpu_plan`);
  - no route transform;
  - room for R at k = `max_seqs` partitions (D4).

  Elsewhere it refuses and requests the tenant's fallback pool. A std test covers each refusal.
- **Paired ranges.** At every materialize, the top of the tail's class (gate/up, the largest class arena;
  `store.py:1865-1884`) reads **[cache | R_gu | S_gu | pass buffers | loan]**, and each down class d paired with it
  reads **[cache | R_d | S_d]**.
  - For Qwen4 UD-Q4_K_XL, the tail class is gate/up Q4_K (layers 0–23), paired with down Q5_K (layers 0–15) and down
    Q6_K (layers 16–23) (A20).
  - **Seed.** The store fixes each tail-class group's count of R entries and of S entries in proportion to its share
    of the tail class's groups (24 groups here, not `_shares`'s 40: A-n1). It then pairs, group by group, gate/up
    slots of R_gu (S_gu) with slots of that group's down class's R_d (S_d). The empty entries and the seeded experts
    there are built from those pairs. This is new seed code: today each class's `free` is popped independently
    (`store.py:759, 777`).
  - **Pairing is invariant under the preconditions.** Panel A verified every path that moves slots:
    - lfu admits into a victim's slots or an empty column in every role;
    - promote's spares are whole entries;
    - `_give_back` writes one column per expert (`ring.py:233-252`);
    - `_pool` returns per expert;
    - `_compaction`, `_relocate`, `residency.edit` and `_swap` run only under exclusive tiers or host policies,
      which are excluded.

    §6's invariant checks it every step.
  - **Alignment.** Each range starts at the first slot boundary at or above its nominal start whose offset from the
    arena's base is a multiple of its tenant's unit: 22,528 B (a mirror page) for R, 4,352 B (a staging unit) for S.
    The slots skipped stay ordinary cache (A-n2): for R fewer than 11 gate/up, none Q5_K and fewer than 11 Q6_K; for
    S fewer than 17 in each class (A-n1, round 4).
- **Partitions are made of entries** (A-M2).
  - R holds k partitions. Partition p is a contiguous run of R's entries in each group's share: its gate/up slots
    are a contiguous run of R_gu, and their partners are contiguous runs of R_d5 and R_d6. Its entry order
    interleaves the groups round-robin, so a small hold takes a few experts from every layer, not one layer's
    (A-n3, round 4).
  - Its **page list** enumerates the whole mirror pages in those runs in entry order, so that the pages of a prefix
    of the partition's entries are a prefix of its page list. A page straddling two entries counts only when both are
    held. A partition's runs begin and end on entry boundaries, so no page and no entry belongs to two partitions.
  - Inside a hold, a page straddling two held entries counts, so the straddling loss falls only at the hold's
    frontier and at the partition's ends: < 1 page a range each (A-n2, round 4).
  - S is one run of entries in the same entry order, its staging units listed the same way.
- **Holds and lends at 1×.** A hold of row r covers **the first entries of its partition whose pages cover the row's
  pages after the step + W**. A lend of n staging units covers the first entries of S whose units cover n. Each takes:
  - the experts holding those entries, evicted in every role;
  - for a hold, the empty entries among them, taken off their stacks. A lend leaves its empty entries on the stacks,
    which `begin()` hides for the step (D6; A-m3, round 4).

  Each entry returns whole to its own group's stack. Every held or lent byte except the straddling loss is a tenant
  byte. §6's invariant checks "held bytes = the partitions' holds; no entry in two partitions".
- **Floors.** R at its maximum and S at its maximum enter the arena's minimum (`least`), its `pref_units` and the
  floors, so the ledger's `OutOfUnits` covers the impossible case. The materialize check (`store.py:732-739`) then
  confirms, for every class, that a prefill pass still stages outside R, S and the tail with all of them held. The
  worst case per down class is its ranges (A20, by construction).
- **Layouts that do not lend** (a final layout too small to lend, and the startup profile on its minimum pools,
  `executor.py:292-330`).
  - R holds the unit-keyed mirror for H tokens (D4's tags apply), and S the staging for H. Both sit in the reserved
    own tail, below the pass buffers.
  - `_own_bytes` (`store.py:1837-1849`) grows by both. `tail_view` returns only the buffers' part, and the refusal
    message (`store.py:762-766`) counts them (A-m5).
  - They are held for the layout's life: today's bytes, and every long row stages (B-P3, A17).
  - **As built** (S's deviation 19, Q's 13). A tenant cannot see H when it registers (the ledger fixes it at
    materialize), so a unit-keyed R there is `parts × part_bytes` in pages plus two: a page of slack and the host
    pool's null unit. H rounds up to the core block, which on Qwen4 is **64 tokens** (the lcm of GDN's chunk and the
    PLE spec's alignment), not the 16-token page. The shipped locks stay safe: max_seqs × max_model_len is a multiple
    of 64 on all four cards, so the rounding adds no unit. Elsewhere it can leave up to two pages short, and QSA's
    first sync stops, naming `qsa.mirror=pool` (a test checks every shipped lock keys every host unit).
  - **Its price** (Q's 13, panel C): +352 MiB (R at max_seqs × what H needs), only for layouts that host tenants but
    cannot lend. It is transient at start (the startup profile's minimum), and no shipped lock's final layout is one.
- **Logged at start:** each class's bytes and R's and S's ranges in it, and each class's lend room (cache, spares,
  tail) and whether the layout lends (`store.lend_room`, D6) (bar 6).

**D3 — Grants, returns and lends: decided on the host before launch, applied in eager steps' first resolve.**
- **Deciding (host).** The store's `before_launch(plan)` calls every tenant's `need(plan)` (pull; B-P1), nets
  returns against grants (returns first, A-N5), and writes the step's pending ranges as `before_launch` writes
  (`core/holon/api/hooks.py:226-232`). Hook order does not matter.
- **Eager steps only** (B-Q2), by one rule (A-m1, round 4). The store's `before_launch` runs before the executor
  decides whether a step is graphed (`executor.py:606-619`), so the store cannot choose. Instead **a tenant gives no
  graph key to any step for which its `need(plan)` returned anything** (a hold's growth, a new partition, a return,
  a trim or a lend) **or for which it plans a refill** (D4), D2's obligation. QSA carries its answer to its planner
  by `plan.step`; a `None` key
  runs the eager branch (`executor.py:589-590, 637-645`), and padding plans never key (A9).
  - This covers the case an enumeration missed: with drafting off, a short request alone whose prompt is cached up
    to its last token has a 1-token row that would otherwise be graphed (`stream.py:109-111`).
  - **Assertion:** pending ranges that a `start_step` does not apply raise, naming the step and the ranges.

  Graphed steps are untouched and cost nothing; graph keys stay today's for every step with nothing to apply.
- **Applying (device).** In an eager step's `start_step`, after the zeroing of `n_delta`, `errors` and `edit_errors`
  and after `residency.apply`, and before `begin()` (`store.py:1809-1812`; A14), the host launches the step's kernels:
  - **returns** push returned entries onto their groups' stacks;
  - **grants** run `lend_range` over the granted entries' gate/up range, then evict, unmap and take the range's empty
    entries off their stacks;
  - **records:** held and returned-from-hold delta records, by slot value (not stack position), which
    `ResidencyMap.commit` mirrors. The delta log grows to 2E + 2 rows a group (A-N6).
- **A failed grant** (a range not R's, an entry not an R entry) sets an errors bit of its own (bit 16, not `RANGE`;
  A-n4). The host raises at the step's commit with the row, the partition and the bytes, built from the grants it
  wrote for that step. Observers run before any token is emitted, and a raise discards the steps launched after it
  (`engine.py:709-716`), so a failed grant's outputs are never returned (C-n1).
- **The contract method.** `lend_range(cls, lo, hi, residency, classes, limits, **state) -> picked [G, E] bool`
  (`moe_resolve.*@1`, minor) picks the experts holding a slot of class `cls` in [lo, hi). It releases only the
  policy's spares with a slot in [lo, hi). For lfu and expert_io, `lend_tail(cls, n) ≡ lend_range(cls, limits − n,
  limits)`. For `kernels.promote`, `lend_tail` = `lend_range` plus the release of the class's other spares (A-m3); its L0
  compares the two on that basis.
  Implemented by `kernels.expert_io`, `kernels.promote` and lfu's reference.
- **Write after grant.** The grant for step L is decided before L launches and is unconditional. No expert is read
  before L's first resolve, which applies it. So a tenant's write into R in L, before or after that resolve, lands in
  slots whose experts the resolve evicts and that are never read again (rev 0's argument).
- **Return order.** A return applied at L's first resolve follows, on the compute stream, every step that read the
  range. Refills join the compute stream before their step's first `qsa_index` (D4), so a later return follows them.
- **Keep.** A held entry is on no stack and maps no expert (the grant evicted it in every role), so no admission,
  lend, ring piece or prefetch can reach it: an admission pops a stack, a lend picks a resident, and `_pool` takes
  lent experts' slots and the hidden stacks' entries. Held entries need no hole in the lendable slots. S, which a
  staging step lends and writes, does (D6).
- **Bits.** Experts are an inclusive cache over host RAM, and an entry's bits do not depend on its slot
  (`linear_experts_arena@1`). A hold changes only which experts hit: bit-exact under D2's preconditions.

**D4 — The mirror: partitions, one (unit, generation) tag rule for every home, parking.**
- **Homes.**
  - In R: k = `max_seqs` partitions (2 on every lock), each offering a row's pages for `max_model_len` tokens: 1,408 B
    a token over both groups' QSA layers, 352 MiB at 262,144.
  - Where R cannot hold k partitions, the store refuses (D2) and the own pool serves, unit-keyed: mirror page = host
    unit, so the mirror table is the host table.
  - A non-lending layout's R is unit-keyed the same way (D2).
- **"A hold cannot fail to grow": guaranteed by construction at materialize** (the coordinator's condition,
  2026-12-15).
  - Every materialize either places R at k = `max_seqs` full partitions inside the arena's minimum, or refuses so the
    unit-keyed own pool serves for H tokens.
  - A row takes at most one partition, and a parked one can always be taken, so a selecting row always has its
    pages.
  - At run time these are **assertions with a message naming the row, the partition and the bytes**, never a silent
    read:
    - a selecting row without a partition;
    - a mirror-table entry outside its partition's page list (the planner, before launch);
    - a failed grant (D3's bit, at commit).
- **One tag rule for every home** (A-M3, B-Q1).
  - **The tags.** Each mirror page carries a tag (host unit, that unit's generation when its bytes were placed), in
    host arrays [mirror pages] × 2 that the planner sets when it plans a write or a refill (A-n3). In the unit-keyed
    homes, page = unit.
  - **The check.** QSA's planner compares, for each selecting row, the tags of its mirror pages with (the row's host
    units, their generations), against the live generations read right after the step's upload (B-N3). It checks
    every selecting row at every eager step, and **at every step, graphed included, each row's new columns, and every
    column of a row whose host epoch moved since its last check** (A-m2, round 4; Q 7). The core bumps a row's epoch on
    a publish `_swap`, a promote into place and a release (`state.py:451-453, 470-483, 527-536`), so a swap during
    graphed decode is seen at the next step. The host epochs (`StateManager.epochs`, today only uploaded) are exposed
    read-only on `Pages` (`host_epoch`, D9 b; B-m1, round 5). A check is a vector compare of ≤ 16,384 pages, tens
    of µs.
  - **The refill.** Mismatched pages are refilled. A step with a refill gives no key and runs eager (D3's rule).
  - **What it catches:** a publish swap (ids change), a promote into place, a tier promote into host units
    (`tier.py:267`, A-M3), a unit reused after eviction (generations change), a partition taken by another
    conversation, and a row's pages written while it was short (never mirrored).
  - **Invariant.** Equal generations mean only the unit's owner wrote it since: the core bumps on every write it makes
    into a unit, and the owner's own writes go through `qsa_index@3`, which writes the mirror too.
  - **Materialize.** QSA's `after_materialize` clears every tag and every parked partition, and generations stay
    monotonic across `Pool._set` (A-m4).
- **Taking a partition** (R only). A row takes one at the first step at which its end passes the dense limit (A-N7).
  It picks:
  - a parked partition whose tags match its first page, the most matching pages first;
  - else a free one;
  - else the least recently used parked one.

  Its row of the mirror table (a QSA static, [`max_seqs` + 1, max_pages] int32 a group) is written then, from the
  partition's page list in the ids of D2's base.
- **Holds.** Per D2: the first entries covering min(the row's end after the step + W, `max_model_len`) tokens' pages.
  The plan carries no prompt length, so a prompt grows chunk by chunk (A18), and a decoding row grows once every W
  tokens. W is `qsa.hold_window`: default 8,192, a test lever, not a documented user option (B-N3). Rows that never
  select take no partition and no hold (D5). A row's columns stop at its first null unit: the overflow column a
  verify row padded past `max_model_len` reaches, and the columns past a length the engine's clamp lowered, are never
  mirrored (the kernels never read them). Every partition has at least `max_model_len`'s pages: the store's layout
  checks each tenant's partition bytes at start (`std/holon_std/tiered/tenancy.py`), and the mirror asserts it again.
- **Parking** (R only). A released row's partition is **parked**: its hold is trimmed to the row's pages (at the next
  eager step), and its tags are kept. A parked partition is returned:
  - when another row takes it (down to that row's need);
  - at the **admission** of a short request, which returns every parked hold (B-Q3). The predicate reads the plan
    alone (B-N1, round 4): a prefill row that samples (`n_logits > 0`) with `start_upper + n_query` ≤ the dense
    limit, i.e. a short prompt's one and only prompt step. A long prompt's first chunk does not sample, so it never
    counts (A-n5, round 4).

  A short request still decoding returns nothing, so overlapping traffic keeps the conversation's partition. The
  admission rule keeps a new short prompt at the full cache. Its cost to an agent is one refill on the main
  conversation's next turn (≤ 14 ms at 253,952) plus the recopy of experts evicted on regrow (≈ 7–14 ms; C-n2).
  Keeping the hold instead would cost every later short request its partition's experts (S6b: −10 % at 1K on the
  RTX 4090 for a 180K conversation).
- **Writes.** `qsa_index@3` is `@2` plus optional last arguments `(mirror, mirror_table)`. It stores a completed
  block's pooled key through `table` and, for a row with mirror pages (a partition, or a unit-keyed home's selecting
  row), into the mirror. The planner updates those pages' tags.
  - Graphed decode and verify steps store into the host units through their mapped addresses (≈ 5.6 KB a verify
    pass).
  - A staged step stores into a device scratch beside the raw keys', DMA'd to the host units with the raw keys'
    runs. As `RawStaged` does, it first gathers each row's mid-page first unit from the host, so a chunk starting
    mid-page never overwrites earlier pooled keys (A21), and it follows `RawPlanner`'s choice of mapped stores where
    that returns None (`stream.py:188-236`).
- **Refills.** One DMA a host run (unit-major on both sides). It is issued in the eager step's device preparation, on
  a copy stream that **waits on the compute stream at issue** (A19). That orders it after step L − 1's reads, the
  core's load fences (`state.py:280-290`) and, by D3's write-after-grant argument, the step's grant (no event is
  needed: A-m2). An event joins it before the step's first `qsa_index`. On Qwen4, layers 0–2 run before the first QSA
  layer, so part of a refill hides.
- **Bits.** The mirror holds the bytes the kernel stored or the host held, and select reads the same values at
  another address. §6's invariants check every page every step in 5(a) (all three engines) and 5(b).

**D5 — `qsa_select@2`: a row with n ≤ budget / ratio reads no pooled keys.**
- A step is dense only when every row ends within the dense limit (`stream.py:107-115`). `@1` scores every row's
  complete blocks in a mixed step, so a −1 table entry reads arena bytes (A5, B4).
- `@2` states that such a row's selection is all of its blocks and its table entries are unread.
- The change is in `kernels.qsa_triton` and the oracle, with an L0 case for a −1 row.
- Short rows never need a mirror, and a short request never holds anything. Mixed steps do less work.

**D6 — Staging: a fixed slab, and lends of S's first entries above it.**
- **The slab.** A fixed pool covers the staging of (`max_step_tokens` + the dense limit) tokens' blocks: ≈ 6.4 MiB at
  1,088 B a token. A staged step that needs no more uses it and lends nothing (B9).
- **Above the slab** (A-M5). A step needing n units more lends **S's first entries covering n**, in S's entry order
  (D2), rounded up to whole entries. It does not lend all of S or anything above it.
  - **Where the step lends a tail** (large passes), the step's own tail [size − n_step, size) is lent as today. The
    `Lent` then carries two ranges, S's prefix and the tail. The pass buffers are carved from the tail, never from S
    (A16).
  - **Where it lends no tail** (mode `stage`: a 200-token turn on a long row), the step is still a **borrowing step**:
    `Lent` with S's prefix as its only range. Its `begin()` lends the pass's staging rounds as today, outside R and S.
  - **Mode None** (≤ 8 prompt tokens; A-m1) gets a new `Lent` path: call 0 only (no rounds) and no ok/SHORT check;
    `stage_tab` = the graphed staging; `_borrowing[step]` set, so the commit's `returned` mirrors `_give_back`
    (`store.py:1102, 1159`).
  - **Call 0** (A-m1, round 6). S's lend runs inside `begin()`, after the `lent_call` reset (`ring.py:74`), as call
    0: S's prefix and the step's tail, where it lends one, form one pick mask and one `_unmap`, so the delta records
    follow `_give_back`'s (call, id) order. A lend before the reset would be wiped and leak.
  - **Held, counted where lendable** (A-M1, round 6; as built). `begin()` counts each class's held slots with `_held`
    (the empty slots it may lend) in every `Lent` with a tail or S. A ring step lending neither keeps today's count
    of `n_before`, which there is the same (S's deviation 18).
  - **Only in a step that lends S, S's range is a hole in the lendable slots** (as built: option 4 and fix (A), S's
    deviation 20; it replaces rev 5b's cut of `end` at S's base). `Lent.lendable`: a slot is lendable below its
    class's `end` (today's: the class size, less the step's tail) and outside [S's base, S's top) (`s_ends`,
    `s_tops`). The tail class lends [0, S base) ∪ [S top, size − n_step); a down class's S sits at its top, so its
    hole ends the class. `_lent`, `_pool` and the rounds all read it, so no S slot reaches the ring or expert
    staging, and the cache between S and the step's tail lends as today. (Rev 5b's cut hid that cache too, and the
    floor it then needed would have refused the RTX 5080's lock, whose tail holds the step-peak loan: panel C.)
    Every other step keeps today's lending: held R entries are protected by D3's "Keep", and unheld R entries are
    ordinary cache.
  - **The rounds pick only lendable residents** (D6's term, the fix for step 1's SHORT). In a step lending S, a
    round's `lend` (calls 1…ROUNDS) sees every resident holding an unlendable slot as absent (`Lent._hidden`,
    computed once a step: S's unlent entries' residents, the only ones under D2's pairing; after call 0 nothing is
    mapped past `end`). They stay mapped and keep hitting. Every pick is lendable in every role, so each counts once
    per role, and a stage step's one ask (a ring step's last, D12) fills a pass's staging. Call 0 (`lend_range`,
    `lend_tail`) is unchanged, and no contract changes: `store.lend` picks from that view and unmaps on the real
    map. (Before it, the policy's `lend` picked S's residents; they were evicted but not counted, and a stage step
    whose one ask fell short raised SHORT, an engine stop.)
  - **The floor** (`store.lend_room`). A layout lends where each lending class's cache less max(the policy's spares,
    its tail) holds a pass's staging. A step without a tail keeps the spares; a tail step lends past them (it
    releases its lending layers' spares) but not its tail; the cache never holds R or S. These are today's two
    checks, factored and tested; the start logs each class's terms (bar 6).
  - **Stacks** (A-m3, round 4). A lend of S's entries lends the experts holding them (`lend_range` and `_unmap`;
    A-n1, round 6), and leaves
    S's empty entries on their stacks: `begin()` hides every stack for the step (`n_before = n_empty; n_empty = 0`,
    `ring.py:72-73`), and `_give_back` restores them with the lent experts' slots. Every borrowing step, mode None's
    included, goes through `begin()` and `_give_back`. Only holds take entries off stacks (D2).
  - §6 checks "held = what `_pool` holds" and "no round's pick has an unlendable slot". Plants: `held_unfiltered`
    (`_held` counting past `end` and in S's range), `lend_hidden` (the term dropped) and `staging_down_pooled` (the
    down classes' holes emptied).
  - At the step's end, `_give_back` returns S's lent experts' slots whole to their groups.
  - The store's whole-expert tail (D8w) stays an exclusive-tier mechanism; staging does not use it (rev 5).
- **Graphed steps** stage nothing.
- **Both groups** use S in turn, sized by the larger n. The MTP head's catch-up `write_kv` reads it after
  `_give_back`, which is safe because the head's experts are in aux classes of their own (`offload.py:312-316`;
  A-N3).
- **Bits.** The attention reads the same table, units and splits at another base: bit-exact.

**D7 — QSA's rotary rows: the shared `rope.cos_sin`.**
- QSA passes `qsa_index` the table its `index_rope` unit already reads (`ctx.static(self.index_rope.fusion_facts()
  ["cos_sin"], …, shared=True)`). That is `rope@1`'s `rope.cos_sin[{theta},{rotary_dim},{max_positions}]` static,
  which `qsa_index`'s contract already names (`qsa/kernels.py:27`). QSA keeps its own CPU-built table only where the
  rope kernel names none.
- **Saves:** −32 MiB at 131,072 and −64 MiB at 262,144 on every card.
- **Bits move.** The GPU-built and CPU-built tables differ: the lead's check on the RTX A5000 at 262,144 × 64, θ 1e7
  found 3,130,242 elements differing over 262,143 rows, max abs 1.19e-7, and `inv_freq` differs too. Every history
  with QSA relocks (D10).

**D8 — Returns: at a short request's admission or a reassignment; no timer** (D4's parking). An idle server keeps its
parked holds until the next request; if that request is short, its admission returns them. No timer and no user knob.

**D9 — Core: two general seams.**
- **(a) Host-placed state keeps one sequence's tokens where no device paged pool bounds it** (≈ 2–4 lines).
  - Today `Ledger._pin_paged` sizes host-placed paged state at H = min(the device paged pools' tokens,
    `max_seqs × max_model_len`, what the host holds) (`core/holon/core/memory.py:351-384`).
  - D1 and D6 remove the device bounds (the device `idx` and the staging pool). The offload cards would then pin twice
    the host KV: +4.0 GiB at 262,144 with `max_seqs` 2.
  - The rule becomes: the device paged pools' tokens, **or the paged floor (`paged_min_tokens`) where there is
    none**. It names no kind. As built (Q 19): the device term rounds down to the prefix block (a pool keyed by the
    host units never has fewer pages than real units), and a device paged pool's least and the paged floor round up
    to it, so H never falls below a request (under `clamp_context`, which sizes the least for the profiled step, the
    start clamps to what the pools hold); no start is refused for it.
  - `paged_min_tokens` is not planned (`plans.py:45-46`), so H follows the user's setting, which is the user's knob
    for host prefix capacity.
  - Toy proof: `core/tests/test_payloads.py`.
- **(b) Per-unit generations on paged pools, and the host epochs read-only** (≈ 6–8 lines; additive ABI fields).
  - Each paged pool (one per paged spec) keeps an int32 generation for each unit. It is bumped where the core hands a
    unit to a new owner (`Pool.alloc`: a release and reuse, a promote's or tier load's fresh units) and where it loads
    bytes into a unit a request already owns (promote into place, `state.py:451-453`). It stays monotonic across
    `Pool._set` (a materialize). Panel A checked that these cover every core write into a host unit (tier loads are
    fenced by `launching`, `_swap` changes ids).
  - The live array is exposed read-only on `Pages` beside the host table. Planners read it right after the step's
    upload (B-N3).
  - The host row epochs (`StateManager.epochs`, `state.py:166, 534`; today only uploaded to `Pages.epoch`) are
    exposed read-only on `Pages` too (`Pages.host_epoch`, paired with `host_table`), ≈ 2 lines. They tell a
    planner cheaply which rows to recheck in a graphed step (D4); the generations tell it which units changed
    (B-m1, round 5).
  - **Invariant:** equal generations mean only the unit's owner wrote it since.
  - Why the core: a plugin keeping derived device data of host-placed state must know whether a unit's bytes may have
    changed. Ids alone cannot tell: ids repeat after eviction and reuse, and a promote keeps ids while changing bytes.
    Row epochs say only that *a row* changed, not whether a parked copy is still the conversation's: they pick the
    rows to check, and generations decide the pages.
  - Toy proof: a toy planner caching per-unit data refreshes exactly the units whose generation moved, the
    reuse-after-eviction (ABA) case included.
- **The coordinator's question** (2026-12-15): cross-turn reuse costed. D9 (a) 2–4 + D9 (b) 6–8 = 8–12 nominal,
  ≤ 24 at bundle A's 2× seam ratio, ending ≤ 5,885 of 5,940. **In scope**; bar 3b's floor is 0.985. Without reuse,
  (b) would still be ≈ 3–5 lines of epochs, so reuse costs ≈ 1 nominal line more (§7, §8).

**D10 — The locks.**
- The RTX 4090 and 5080 tune at `--max-model-len 262144` (`qsa.kv=auto` streams; D12 of long-context: the first rung
  that passes bar 2), with today's lock's drafting (k, subset) and `qsa.cache_tokens`.
- **Relocked with their L2 check, not advanced** (D7's bits; the coordinator accepted them as named):
  - the RTX 3090's Qwen4 (262,144);
  - the RTX 5090's Qwen4;
  - Flash-Next IQ2_XS on the RTX 5080;
  - Flash-Next IQ3_S on the RTX 5090.

  GLM's DSA does not read QSA's table.
- Every other history advances on an identical trace (a store with no tenant lays out as today).
- One propagation round runs at the final head on all four cards.

**D11 — Follow-ups** (rfollow's spec, `local/tmp/bundle-b/research/rfollow.md`, with the coordinator's notes):
- **F1.** `ab.SPANS = range(8)` is passed as `--spans` (`tools/holon_tools/ab.py`); the verdict refuses a context
  with fewer spans. The tune's A/B spans must be disjoint from any judged later, which is recorded for K3-k3 (§9).
- **F2.** `tune` carries the stored pools only when the class and the drafting (`max_draft_tokens`, `spec.k`,
  `mtp.vocab`, `mtp.vocab_min`) equal the start lock's; otherwise it measures them. Every snapshot on a CUDA device
  records `headroom_gib` (free − the trace's peak) in its meta, not hashed, and logs it under 0.5 GiB. Nothing
  refuses (as built): after the first rule the carried pools are the engine's own sizing for the same class and
  drafting, so the extra engine build that refused pools above it was removed.
- **F3.** `--draft-options KEY=` deletes the lock's key (core `cli.layered`'s rule, `cli.py:104-109`).
- **F4.** The plant `readahead_slot_reused` forces the bad order (request and wait the read-ahead before the hits'
  copies), so it is caught on any file system. One GPU run with `TMPDIR` on a network file system.
- **F5.** `tune --prefill-ref`'s arm loads the reference lock's own build: the hub cache at its `source.toml`
  revision, identity-checked and recorded. No new flag. A refusal names the way out: `hf download <repo> <file>
  --revision <rev>` fetches it; for a checkpoint in a subdirectory of the snapshot (a split GGUF's shards),
  `hf download <repo> --include '<dir>/*' --revision <rev>`, so every shard comes.

**D12 — The bimodality's fix** (bar 7; confirmed by step 0's nsys capture before it is built).
- **What changes.** `Lent.begin`'s last call stops asking `buffers × experts` for a class that is still short. In ring
  mode, a short class's last call targets **max(want, stage)**, with stage = a pass's staging (`prefill`, 256 for
  Qwen4). The over-lend is then bounded by `prefill − held`, not `2E − held`. A class still short after it stages
  (`ring_ok` = 2) and never raises SHORT (`ring.py:112-114`) (A-M4).
- **What stays.** Parts and single modes keep today's clamp to `prefill`, which is today's guarantee that a short
  class can still stage.
- **Where.** The change is in `std.tiered`'s ring. It is bit-exact (a lent expert's bits do not depend on its slot)
  and lands within the propagation round.
- **The std test** covers a class still short after the last call: it lends at most a pass's staging, stages, and
  raises no SHORT.
- **A recorded RTX 4090 win** (the coordinator, 2026-12-15), measured where it shows (C-M1), priced with the clamp
  (C-m1, round 4).
  - Today's slow spans (≈ 3.6–4.0K tok/s against the fast ≈ 4.4–4.8K) come from the over-lend. With 2 of 8 spans
    slow, the median over spans comes from fast spans only, so lifting them moves bar 2's gated median by +0.01 to
    +0.34 %.
  - **The clamp keeps 14–35 % of the over-lend** (27–35 % on step 0's counter run, 14–28 % on the capture's run;
    C-n1, round 5). Step 0's per-call table has every class's `want` at 100–220,
    below the stage of 256, so a still-short class's last call lends up to 256. On the recorded slow spans it lends
    138 and 96 experts instead of 394 and 352: ≈ +8–17 ms of a 230 ms TTFT instead of +30–50 ms. The slow spans
    rise to ≈ 0.93–0.98 of the fast level.
  - The win shows on the **mean over spans (+2.6–4.1 %) and the 1K TTFT sum (+3.2–4.7 %)**. Both are reported beside
    the gated cell, with the MTP-off arm's slow-span count (unrecorded today) and the experts streamed per role per
    span, so the remaining over-lend is visible.
  - Recovering the rest (the shortfall plus a margin, then a device-computed staging call only for a class still
    short) is deferred: ≈ 1–2 points on the mean for ≈ 0.3 % a call on every 1K span and one more mechanism in the
    ring's staging interplay (the coordinator's guardrail, 2026-12-15; §9).
  - The other cards share the code: ≥ 1.000 there, with a small gain where a class runs short.

**Rejected alternatives.**
- **(A) A core elastic pool inside the fill pool, with a limit** (rk2 §4). It would save `qsa_index@3`, the mirror's
  upkeep, the +0.34 GiB host and D9 (a). It costs ≈ 45–60 core lines of the 79 left, plus a fill-to-capacity prefix
  cache whose give-back evicts conversations' KV. B wins on core generality and give-back cost.
- **(B) VMM remaps:** outside this bundle's scope ("without VMM").
- **(C) A mirror keyed by host unit inside R** (refcounted pages, shared prefixes once, R = H). It needs an allocator
  with compaction for give-back. Partitions cost floor bytes, not resident bytes, and parking gives the reuse. The own
  pool is unit-keyed, because there it is free.
- **(D) Rev 1's host fallback** (a row without a partition reads the host through mapped memory). It became
  unreachable once R refuses below k = `max_seqs` and the own pool is unit-keyed, so it is deleted (accepted by the
  coordinator on D4's condition). The coordinator's "a hold that cannot grow" case cannot arise: R's maximum is in the
  floor at materialize (D2, D4). A broken invariant at run time is an assertion with a clear message, never a
  silent wrong read; every test exercises the assertion's path through a plant (§6).

**As built (steps 1–4).** The builders' deviations, in full: the store's side `local/tmp/bundle-b/bstore/deviations.md`
(S 1–20), QSA's `local/tmp/bundle-b/bqsa/deviations.md` (Q 1–25). Those that change the design:
- **S 1.** `register` also takes S's unit and bytes (`lend_unit`, `lend_bytes`); `pool` is a mapping of fallback
  pools; a non-lending layout's home is one unit-keyed page array.
- **S 2.** `std.tenants@1` is a std library module (`std/holon_std/tenants.py`), outside every unit; a host claims
  the registry at build.
- **S 3, Q 1.** Several tenants a store: QSA registers a mirror tenant per streamed `idx` page group and a staging
  tenant. R is per tenant (k partitions each, back to back), S from at most one lender; a second lender is refused.
- **S 4, S 5.** Entries round-robin over the tail class's groups across blocks; holds are keyed by (tenant, part).
- **S 6.** The entries hold each group's next coldest seeded items (their bytes prepaid in the seed's budget), so an
  idle tenant leaves the seed and every step's lending as without tenants (tested).
- **S 7–10.** The pull's state is host ints; the pending-range assertion fires at the step's commit; GRANT (error
  bit 16) names the tenant, not the row; `need` is not called in a layout that cannot lend.
- **S 12.** §6's hook is `tenancy.DEBUG`; only a policy's spare owners may be unmapped on the device and mapped on
  the host.
- **S 13.** A pinned arena's size counts the experts only; `pref_units` adds R and S.
- **S 15.** `Pages.epochs` is `Pages.host_epoch`.
- **S 18.** A ring step lending no S keeps today's cheap counts.
- **S 19, Q 13.** A non-lending layout's unit-keyed R is pages plus two, with a stop at QSA's first sync where the
  core block leaves it short (D2: 64-token blocks on Qwen4, safe on the shipped locks).
- **S 20.** D6's S range is a hole in the lendable slots, and the rounds pick only lendable residents; the floor is
  `store.lend_room` (D6).
- **Q 2.** A step past the slab stages wholly in S, so S is 272 MiB at 262,144 tokens (§7; bars 3, 3b).
- **Q 3.** Unit-keyed homes write through for every row, the mirror table being the host table.
- **Q 4.** A staged DMA step's pooled keys go through a scratch, as the raw keys do.
- **Q 5, Q 6.** `qsa.mirror=pool` bypasses the registry; options `qsa.mirror` and `qsa.hold_window` declared.
- **Q 7.** The refill rule: a mismatched page is refilled unless the step writes it first; a graphed step checks
  each row's new columns, and every column of a row whose epoch moved (an unmoved row without new columns returns at
  once; a refill found rechecks every row, and the step loses its graph key).
- **Q 8.** `kernel.qsa_index@2` is dropped from the providers.
- **Q 14.** Unit-keyed homes keep no planner state in `need`; in lending layouts `need` runs every step.
- **Q 19, Q 23.** Core `_pin_paged` rounds only real device paged pools' minimum down to the block. Step 4 (panel B): where
  host-placed paged state exists, a device paged pool's least and the sizing's paged floor are in whole blocks, so
  the round-down never falls below the rows, and the step-2 `OutOfUnits` is gone (under `clamp_context`, which
  sizes the least for the profiled step, the start clamps to what the pools hold).
- **Q 20, Q 21.** An unfilled named rope table is refused; mirror and staging read the tenant's `lending` fact.
- **Q 22.** A home names its pool, and QSA views it per use (`stream.home_pages`; `Mirror.view` a property), so no
  view pins the startup profile's minimum arena through the start's free. The core shrink tried for that (d69b3a11)
  is reverted: on the emulated RTX 5080 the start sizes as main without it (state 12.29 GiB at 131,072 and 12.27 at
  262,144, against main's 12.27 / 12.17; the arena lends at both). Every CPU QSA build scans for holders of a freed
  pool (own pool and lending arena homes), and the toy tenant's own-tail engines do over a re-materialize (Q 24).
- **Q 24.** The own-tail home's holder pin is the toy tenant's CPU test (a re-materialize under the scan), not a
  QSA build; the GPU's start-sizing parity test is `slow`.
- **Q 26.** The staging region holds a row's blocks and the null unit, or `max_seqs` dense rows' (`Staging.least`)
  from materialize on: S's `lend_bytes`, which the host's layout checks (`_pages`; `_own_homes` carves it), and the
  fallback pool's floor; `room()` refuses less again on a served staged step, a second guard. A staged step whose
  rows' blocks together pass what staging gives it (the host KV holding more than `max_model_len`'s tokens) runs in
  passes: its rows grouped in plan order to fit, each group staged, written, attended, seeded and projected out in
  turn, without DMA, its per-token lists copied aligned (`split_steps` in the stats, once a step). A dense step never
  splits (its kernel plans once over the staging table).

The rest (S 11, 14, 16, 17; Q 9–12, 15–18, 25) are tests, plants and helpers, and Q 25 bar 9's new-id time.

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Host-placed state bounded by the paged floor where no device paged pool is (D9 a) | `core/holon/core/memory.py` `_pin_paged` | none (behaviour) | `core/tests/test_payloads.py`, the toy kind |
| Per-unit generations and host epochs (D9 b) | core `Pool` / `StateManager`, `Pages` | additive fields | a toy planner's refresh test (ABA included; rechecks only rows whose epoch moved) |
| The tenant registry `std.tenants@1` (D2) | std protocol; `std.tiered` store implements it | std protocol (new) | std tests: pull, grant, return, park, refusal, no key when `need` answers; 5(c) |
| `lend_range` and the grant kernels (D3) | `moe_resolve.*@1`, the store's `start_step` | std contract minor | L0 against `lend_tail` at hi = limits (lfu, expert_io); against `lend_tail` less the other spares (promote) |
| Pooled keys host-placed, the mirror (D1, D4) | `std.mixers.qsa`, `qsa_index@3` | std contract (new major) | 5(a), 5(b), L0 |
| `qsa_select@2` (D5) | `std.mixers.qsa`, `kernels.qsa_triton` | std contract (new major) | L0 with a −1 row |
| Staging slab and borrowing (D6) | `std.mixers.qsa`, the store's `Lent` | none | 5(a), the counters |
| The shared rotary table (D7) | `std.mixers.qsa` units | none | 5(a); the relocks |
| The ring's last call (D12) | `std.tiered` ring | none | a std test on a still-short class; bar 7 |
| Follow-ups (D11) | tools, judge | none | their tests |

## 6. Numerics, judge and predictions

- **What changes bits:** D7 (the rotary table), on every QSA history. Nothing else does:
  - holds turn hits into misses served by the same kernels;
  - the mirror holds the bytes stored or loaded;
  - staging moves base;
  - D12 changes which experts are lent.
- **Per-step invariants** (a debug hook the tests enable; every step of 5(a) and 5(b)):
  - every page of a selecting row equals its host unit's bytes, and its tag equals (unit, generation);
  - every R and S entry has all its slots in R or S, and no residency entry maps into a held or lent slot;
  - held bytes = the partitions' holds, no entry in two partitions, no held slot in any step's `pool` or `ring`, and
    no S slot in an S-lending step's;
  - no held entry is on an empty stack, and every return goes to its own group;
  - every borrowing step's `_give_back` leaves each group's stack as `begin()` found it, plus the lent experts' slots;
  - every `Lent`'s held count per class equals the slots `_pool` holds for it, and no round's pick (calls 1…ROUNDS)
    has a slot its step does not lend (D6's term);
  - no step with pending ranges or a refill has a graph key;
  - the grant kernels' records leave the host mirror equal to the device map and stacks;
  - no partition-less selecting row and no failed grant: D4's assertions never fire.
- **Plants** (`judge/holon_judge/planted.py`; each fails 5(a) at its first bad step):
  - `arena_hold_keeps_expert`: a grown hold leaves one occupant mapped;
  - `mirror_tag_ignores_generation`: tags compare ids only (the ABA case);
  - `mirror_write_host_only`: write-through skips the mirror;
  - `staging_lend_unborrowed`: a mode-None staging lend without `begin()`'s stack hiding;
  - `staging_over_r`: S overlaps R by one unit;
  - `staging_down_pooled`: an S-lending step leaves a down class's S range lendable;
  - `mirror_window_short`: a selecting row's hold one page short;
  - `partition_missing`: a selecting row left without a partition, which must raise D4's assertion (not read);
  - `held_unfiltered`: an S-lending step counts held past `end` and in S's range (S's call-0 lent entries, the
    step's tail), more than its pool holds;
  - `lend_hidden`: an S-lending step's rounds see S's residents (D6's term dropped), under `coldest_hidden` (S's
    residents ranked coldest, an order the policy's heat can reach), so a round picks one;
  - `need_graphed`: a step whose `need` returned a return keeps its graph key (the store's pending-range assertion
    must fire).
- **Locks.**
  - The RTX 4090 and 5080 are new at 262,144: tune; L2 in the reference form on `v1-qwen3_5` and `v1-long`; snapshot
    ×3; approval delegated for a passing verdict.
  - The RTX 3090, the RTX 5090's Qwen4 and both Flash-Next histories relock the same way.
  - Every other history advances byte-identical (prediction: unattended).

## 7. Memory fit (per card, computed; measured at bar 6)

**At rest** (no row selecting, nothing parked), the context tables against today's lock's:

| card | today's lock: pooled + staging + rotary (QSA's, shared) + maps | new lock at 262,144, at rest | arena gained |
|---|---|---|---|
| RTX 4090 (131,072) | 176 + 136 + 32 + 32 + 6 = 382 MiB | shared rotary 64 + maps 12 + staging slab 6.4 + other context-scaled ≈ 14 = ≈ 96 MiB | ≈ +286 MiB (0.28 GiB, ≈ 270 slots) |
| RTX 5080 (131,072) | 382 MiB | ≈ 96 MiB | ≈ +286 MiB |
| RTX 3090 (262,144) | 352 + 272 + 64 + 64 + 12 = 764 MiB | ≈ 82 MiB | ≈ +682 MiB (0.67 GiB) |
| RTX 5090 (262,144, device) | QSA rotary 64 | 0 | +64 MiB (outside any arena) |

**During one 253,952-token request:**
- The mirror holds 352 MiB (1×).
- Staging lends ≤ 266 MiB in staged steps (1×, rounded to whole entries; a step past the slab stages wholly in S,
  Q's deviation 2).
- Against the opt-in's fixed 764 MiB, the arena runs 316 − s MiB larger, s being the step's staging: ≥ +50 MiB in
  the deepest chunk, +316 in decode.
- Parked between turns, the partition keeps the conversation's pages only.

**The floor.**
- R's maximum is k × 352 = 704 MiB and S's 272 MiB (Q's deviation 2: 65,536 units of 4,352 B at 262,144 tokens,
  the slab's staging included): 976 MiB, split by the paired ranges across the tail class and its down classes in
  proportion to their slot bytes.
  - Gate/up Q4_K is 1,179,648 B a slot; its down partners are 720,896 B (Q5_K) and 860,160 B (Q6_K).
  - By the tail class's groups (16 of 24 paired with Q5_K, 8 with Q6_K: A-n1), 0.606 of the bytes sit in the tail
    class (≈ 591 MiB) and the rest in the down classes (≈ 385 MiB).
  - The straddling loss (< 1 page a range at a hold's frontier and a partition's ends) stays within bar 6's 32 MiB.
- On the RTX 5080 the tail class's 3.7 GiB leaves 3.7 − 0.58 = 3.12 GiB. The activation loan takes 386 MiB +
  1.6 × the 4K step's peak (`LOAN_MARGIN`, `store.py:69, 1182`; peak ≈ 0.62–0.74 GiB) ≈ 1.35–1.55 GiB. That leaves
  **≈ 1.6–1.8 GiB** (C-m3) for the pass buffers and a prefill pass's staging outside: 256 slots ≈ 0.28 GiB, so it
  fits. Bar 6 logs each figure from the start log and asserts the loan is granted.
- Both partitions are held only while two selecting rows are live, or parked.

**Host** (m9). Against today's 131K locks the pinned host grows by ≈ 2.2 GiB:
- host KV 1,360 → 2,720 MiB;
- raw keys 320 → 640 MiB;
- the MTP group ≈ 168 → 336 MiB;
- pooled keys +352 MiB.

Against the opt-in it grows +352 MiB. The generations cost 4 B a unit. Long-context §7's host table covers it at
8 GiB of state tier. Bar 1 records the host clamp line.

**Cross-turn reuse: the decision** (coordinator, 2026-12-15).
- Core cost: D9 (b)'s generations, ≈ 4–6 lines nominal, against ≈ 3–5 for rev 1's epochs.
- The end state is ≤ 5,885 of 5,940, so reuse is in scope.
- Memory cost: none at rest. A parked partition holds the conversation's pages until a short request or another row
  takes it.

## 8. Core lines, tests and steps

**Core lines.**
- Today 5,861 of 6,000; the end must leave ≥ 60 (≤ 5,940).
- Nominal: D9 (a) 2–4 + D9 (b) 6–8 (generations 4–6, host epochs read-only ≈ 2) = 8–12. At bundle A's 2× seam ratio
  ≤ 24, ending ≤ 5,885.
- Rule: if the count passes 5,900, the lead escalates before adding more. The reserve is rcore's measured list
  (`local/tmp/bundle-b/research/rcore.md`): 21 lines dead (`Pool.capacity_dev`, `Pool.base`, `resize`,
  `Registry.items` / `__contains__`, `_Declared.items`, `_completes_block`, `plans.find`), 28 test-only and 17
  duplicated (66 in all).

| Test | Catches |
|---|---|
| `core/tests/test_payloads.py`: host-placed paged state with no device paged pool pins the paged floor; a toy planner refreshes exactly the units whose generation moved (ABA included) | D9 |
| std tests (CPU providers): the pull protocol; paired ranges at seed and their invariance through admissions, evictions, lends and returns; grants and returns in `start_step` with their delta records mirrored; `lend_range` against `lend_tail` (lfu at hi = limits; promote less its other spares); a staging lend in modes tail, `stage` and None, with the stacks restored; the no-key rule and the pending-range assertion; the materialize check; each refusal | D2, D3, D6 |
| 5(c): `plugins/tests/test_moe_engine_loan.py`, a toy tenant on the loan fixtures (GPU) | D2, D3, D6 beside the loan and copies |
| `plugins/tests/test_qsa_stream.py`: 5(a), one module, three engines over one trace, compared pairwise; the invariants every step; plants on the arena engine | D1, D4–D7 |
| `plugins/tests/test_qsa_kernels.py`: `qsa_index@3` mirror write and `qsa_select@2` short rows against the oracle | kernels |
| a std test: a still-short class's last call lends max(want, stage), stages, no SHORT | D12 |
| tools/judge tests per D11 (each extends an existing test; rfollow's table) | F1–F5 |

**Suite time** (C-m6). The existing id `test_streamed_is_bitwise_resident_through_the_trace` keeps its name and grows
by ≈ 8 s (the third engine and the longer trace): ≈ 0.65 % of bar 9's 1 %. New test ids stay ≤ 15 s.

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | The bimodality: counters (done, preliminary), nsys slow vs fast on an RTX 4090 (queued); §2 and bar 7 final | bar 7 | 0.5 |
| 1 | Core D9 (a), (b) with toys; `std.tenants@1`; the store: paired R and S ranges, pull, grant and return kernels in `start_step`, delta records, `lend_range` (contract, oracle, CPU provider, expert_io, promote), staging lends as borrowing steps; D12 | core and std tests, 5(c) | 3 |
| 2 | QSA: host `idx` unit-major, the mirror (partitions, tags, parking, refill), the unit-keyed own pool, `qsa_index@3`, `qsa_select@2`, the slab, the shared rotary table, `qsa.mirror`; 5(a) | 5(a), plants | 3 |
| 3 | Triton providers; L0 on sm_86 / 89 / 120 and memcheck; the Flash-Next 32K decode check (shared `qsa_triton`) | 5(d) | 1.5 |
| 4 | Qwen4 on the RTX A5000: 5(b), bar 6's ledger, the 253,952-token request; the panel's code review | stop: exact | 1.5 |
| 5 | D11's follow-ups (a separate builder, in parallel with 1–4) | bar 8 | 1 |
| 6 | Propagation round at the final head: new locks on the RTX 4090 / 5080 (262,144); relocks with L2 of the RTX 3090, the RTX 5090's Qwen4 and both Flash-Next histories; every other history | `check_locks --release` | 2 |
| 7 | Acceptance: bars 1–4, 6, 10 on their cards; suite time; README | the speed table | 3 |

## 9. Risks and deferred items

- **R1 — pairing invariance.** D2 relies on entries moving whole under inclusive tiers. Any path that splits an
  entry, such as a policy's spares (`kernels.promote`'s spares release), must keep R's and S's pairs. §6's invariant
  catches a split, and panel A checks the paths against the code.
- **R2 — parking against side requests.** A short side request returns the parked partition, and the main turn after
  it refills. Bar 4 counts it. The lever, if bar 4 misses, is keeping parked holds through short requests, at their
  cost.
- **R3 — the bimodality fix** may move the RTX 4090's levels both ways. The 1K statistic reverts to §1's only once
  step 0's capture confirms the cause.
  - **The evidence so far is emulated** (every steady RTX 4090 was held or throttled): the RTX 4090's lock on an RTX
    3090 at the RTX 4090's layout, reproduced to the slot by holding the difference in VRAM. Its 1K prefill is then
    copy-bound as on the RTX 4090.
  - **The cause, confirmed there.** Every span whose ring step reached the last call's worst-case ask (290–590
    experts lent) is slow, and every other span is fast, over 6 arm-rounds and under nsys. The slow spans copy
    500–800 MiB more experts host → device at the same rate (22.7–22.8 GiB/s), with equal kernel time, equal GPU idle
    and no allocator, loan or staging event: the allocator, the loan, the link, the pinned pages and the clocks are
    out.
  - **A spike** (the last call asking the shortfall with a margin, not the worst case) lent 6–18 experts there
    instead, removed every slow span with the outputs token-identical, and moved pooled 1K prefill ×1.030–1.035 (as
    served) and ×1.030–1.032 (262K); the slowest/fastest span spread fell from 1.10–1.17 to 1.06. 4K and 32K were
    neutral (0.998–1.002), decode unchanged. D12, as built, asks max(want, a pass's staging) instead, so a short class
    can always stage; its expected win is D12's.
  - **Pending: the RTX 4090 nsys capture**, which runs when a steady card frees. Until it is read, the 1K statistic
    stays as §1 fixes it.
- **R4 — the rest-arena prediction** rests on S6b's linear slot model.
- **Deferred:**
  - **K3-k3** (the next bundle): a vocabulary meeting bar 5 (a) out of sample at any k. F1 interacts with it: the
    tune's A/B now reads spans 0–7, so K3-k3's count must exclude 0–7, and its 5 (a) judge spans must lie outside
    them (`qwen4-long`'s disjoint spans, or a third tier of candidates).
  - Staging in the whole-expert tail under inclusive tiers (panel B's S1; rev 4, reverted in rev 5). It would need
    R below the largest tail in every class, a host commit of the step's map and stacks, ranges divided between the
    buffers, the loan and the staging, and an early start under a loan (round 5's A-M1 to A-M4).
  - Refetching a returned hold's experts in idle time.
  - D12's remaining over-lend (the shortfall plus a margin, then a staging call only for a still-short class).
  - The block caches made elastic.
  - Binding host pools near the GPU.
  - An optional `graphable(plan)` on shared objects, read where the executor decides graphing (`executor.py:613`;
    2–3 additive core lines), for a tenant without a planner (B-m2, round 5).
  - VMM.

## 10. Review log

**Rev 0 → rev 1** (round 1: 17 major, 25 minor, 13 nits). Rev 1 replaced patches with a simpler shape:
- one streamed path;
- per-row partitions;
- the shared rotary table;
- `qsa_select@2`;
- grants at the step's start;
- immediate return.

| Finding | Panel | Change |
|---|---|---|
| A1 partners stranded, no return group | A major | whole entries returned to their group (rev 2: paired ranges, 1×) |
| A2 host epochs | A major | rev 1: D9 (b) epochs; rev 2: generations |
| A3 / B2 / C-M5 overflow on shared prefixes | A, B, C major | per-row partitions |
| A4 / C-M7 / B9 staging geometry | A, C major; B minor | the order of the class's top; D6's slab; rev 2: borrowing steps |
| A5 / B4 −1 reads | A, B major | D5 `qsa_select@2` |
| A6 / C-M6 GPU exactness | A, C major | 5(b) on the RTX 5080's options; 5(c); invariants |
| B1 / A10 `auto` undecidable | B major; A minor | D1 one path; rev 2: the registry decides |
| B3 / A13 rotary tenant | B major; A minor | D7 shared table; relocks |
| C-M1 predictions | C major | S6b reversed |
| C-M2 / C-M3 floors against noise | C major | measured sds, 0.985, geomean, the RTX 4090's rule |
| C-M4 refill unmeasured | C major | bar 3b; rev 2: parking removes the refill |
| A7–A12, B5–B10, C-m1–m12, nits | minor, nit | as rev 1's table (D2–D8, §1, §6–§8) |

**Rev 1 → rev 2** (round 2: A 2 major, 7 minor, 3 nits; B 1 major, 3 minor, 4 nits; C 1 major, 7 minor, 3 nits; the
coordinator's rulings on rev 1).

| Finding | Panel | Change |
|---|---|---|
| A14 no pre-forward hook; `start_step` zeroes the records | A major | D3: decided in `before_launch`, applied in `start_step` after the zeroing by data-driven kernels in every graph; records by slot value |
| B-P1 push protocol, no phase | B major | D2/D3: pull, `need(plan)` read by the store; `tenant.granted` |
| A15 staging-only lend collides (modes `stage`, None) | A major | D6: a borrowing step with a tail at S's base in every mode |
| C-N1 bar 3b: arm cannot run, partners and staging unpriced | C major | 1× paired ranges (D2); parking with tags (D4; the coordinator's ruling: reuse in scope, floor 0.985); C = 129,792, `qwen4-long`, 8 tails, 6 rounds; prediction restated |
| Coordinator: cost cross-turn reuse | ruling | D9 (b) generations; §7, §8: ≤ 20 lines at 2×, end ≤ 5,881: in scope |
| Coordinator: relocks with L2 | ruling | D10 |
| A16 buffers over S | A minor | D6: buffers at `[size − n_step, …)` |
| A17 / B-P3 non-lending layouts | A, B minor | D2: R and S sized for H (today's bytes), every long row stages |
| A18 no prompt length on the plan | A minor | D4: holds grow per chunk, stated |
| A19 the refill's wait | A minor | D4: the copy stream waits on the compute stream at issue; D3's return argument restated |
| A20 partners per down class | A minor | D2: paired ranges sized by shares: the bound by construction |
| A21 mid-page first unit | A minor | D4: gathered as `RawStaged` does |
| A22 / B-P4 own pool k = 1 regresses | A, B minor | D1/D4: own pool unit-keyed (today's bytes, any rows); the fallback deleted (rejected D) |
| B-P2 refusal under `fit` | B minor | D1/D2: fallback pool spec requested by the decider; home read at `after_materialize` |
| C-m1 staging partners | C minor | 1× (D2, D6); §7 restated |
| C-m2 bar 3c | C minor | 129,792 request; prediction restated |
| C-m3 MTP decode guard | C minor | §1: ms per verify pass at 4K/32K; equal outputs at 1K |
| C-m4 geomean undefined | C minor | §1 |
| C-m5 odds on the median sd | C minor | §1: max sds, 9 rounds for cells over 1 %; `stat_sim2.py` 0.029 |
| C-m6 suite-time id | C minor | §8 |
| C-m7 fallback unpriced | C minor | the fallback deleted; its count asserted 0 |
| A-N5 returns before grants | A nit | D3 |
| A-N6 delta-log bound | A nit | D3: 2E + 2 |
| A-N7 when a row takes a partition | A nit | D4 |
| B-N1 `before_launch` device work | B nit | D3: `before_launch` only writes; the kernels run in `start_step` |
| B-N2 epoch snapshot | B nit | D4 / D9 (b): the snapshot uploaded with the step |
| B-N3 `hold_window` a test lever | B nit | D4 |
| B-N4 `facts` unspecified | B nit | D2 |
| C nits (factor, RTX 5080 MTP 1K, the 2.2 GiB arithmetic) | C nit | 1×; bar 2; §7 |
| Step 0, preliminary | runner | §2, bar 7, D12 |

**Rev 2a → rev 3** (round 3: A 5 major, 5 minor, 4 nits; B 1 major, 2 minor, 3 nits; C 1 major, 2 minor, 2 nits).
Panel A verified pairing invariance, D9 (b)'s coverage of core writes and the assertion paths. Panel C verified the
floor split, bar 3b's and 3c's arithmetic and the 9-round family.

| Finding | Panel | Change |
|---|---|---|
| A-M1 down classes' `end` not cut: ring pieces over staged KV | A major | D6: every class's lendable `end` below R and S in every borrowing step; §6 invariant; plant `staging_down_pooled` |
| A-M2 address-ordered ids break 1×; partitions share entries | A major | D2: partitions made of entries, page lists in entry order, boundaries on entries; §6 invariant |
| A-M3 / B-Q1 unit-keyed homes have no coherence rule | A, B major | D4: one (unit, generation) tag rule for every home; 5(a) adds a demote → promote resume; invariants on all three engines |
| A-M4 D12 shortfall-only loses the staging guarantee (SHORT) | A major | D12: a short class targets max(want, stage); parts and single keep the clamp; bar 7 records partial counts |
| A-M5 the staging lend takes all of S and the tail region | A major | D6: S's first entries covering n, plus the step's own tail where it lends one |
| C-M1 D12 does not move the gated median | C major | bar 2: RTX 4090 1K +5–8.5 %; D12's win on the mean and the TTFT sum, reported |
| B-Q2 grant kernels in every graph | B minor | D3: grants, returns and lends in eager steps only; graphs untouched; bar 2 decode 1.000–1.005 |
| B-Q3 return too wide | B minor | D4: return at a short request's admission, or a reassignment |
| A-m1 mode-None `Lent` | A minor | D6: a specified no-round path |
| A-m2 `tenant.granted` ordering | A minor | removed; D3's argument and the compute wait order the refill |
| A-m3 `lend_range` vs promote's spares | A minor | D3 |
| A-m4 tags across a materialize | A minor | D4: cleared at `after_materialize`; generations monotonic |
| A-m5 own-tail overlap | A minor | D2: `_own_bytes` grows; `tail_view` returns the buffers only |
| C-m2 bar 7 unscoped | C minor | bar 7: a counter check on every span and round; remaining slow spans escalated |
| C-m3 the RTX 5080's loan margin | C minor | §7 ≈ 1.6–1.8 GiB; bar 6 asserts the loan granted |
| A-n1 shares over 40 groups | A nit | D2: per tail-class group counts at seed |
| A-n2 the lcm alignment | A nit | D2: per-tenant alignment; skipped slots stay cache |
| A-n3 tags set by the planner | A nit | D4 |
| A-n4 errors bit | A nit | D3: bit 16 |
| B-N1 page map | B nit | D2 |
| B-N2 home timing | B nit | D2: read at the first launch |
| B-N3 generations' home, live array, invariant | B nit | D9 (b), D4 |
| C-n1 failed grant outputs | C nit | D3 |
| C-n2 recopy after a return | C nit | D4 (ranges unchanged) |

**Rev 3 → rev 4** (round 4: A 0 major, 3 minor, 5 nits; B 0 major, 1 minor, 3 nits; C 0 major, 1 minor). Panel A
confirmed every round-3 major against `ring.py`; panel C confirmed the restated numbers.

| Finding | Panel | Change |
|---|---|---|
| B-S1 S needs no fixed ranges: extend the step's whole-expert tail | B minor | rev 4 adopted it; rev 5 reverts it (below) |
| A-m1 a graphed admission (1-token row, drafting off) | A minor | D3: no key whenever `need` answers or a refill is planned; pending-range assertion; plant `need_graphed` |
| A-m2 swaps and promotes in graphed decode go unchecked | A minor | D4: every step checks the selecting rows whose `Pages.epoch` moved |
| A-m3 lends take empty entries off stacks; mode None's stacks | A minor | D2, D6: lends leave stacks hidden by `begin()`; only holds take entries off; mode None through `begin()` / `_give_back` |
| C-m1 the clamp keeps 27–35 % of the over-lend | C minor | D12 and bars 2, 7 repriced: mean +2.6–3.6 %, TTFT sum +3.2–4.2 %; experts streamed per role reported; recovery deferred (§9) |
| A-n1 skipped-slot bounds | A nit | D2 |
| A-n2 straddling loss | A nit | D2, §7 |
| A-n3 entry order | A nit | D2: round-robin over groups |
| A-n4 stale text | A nit | §5, §8 |
| A-n5 / B-N1 the admission predicate | A, B nit | D4: from the plan alone |
| B-N2 the check's wording | B nit | D4 (superseded by A-m2's rule) |
| B-N3 D1's home line | B nit | D1 |

**Rev 4 → rev 5** (round 5: A 4 major, 2 minor, 1 nit; B 1 major, 2 minor, 1 nit; C 0 major, 2 minor, 2 nits; every
major, and A's and C's minors, in rev 4's whole-tail staging). The guardrail
(coordinator, 2026-12-15): majors in a mechanism the previous round added are answered by asking whether it is worth
its complexity. The whole tail saved S's fixed range and its seed, which share R's code. Making it correct under
inclusive tiers needs four changes to exclusive-tier code. It is cut, and S returns as in rev 3 with round 4's
fixes. No item the coordinator ruled into scope is cut.

| Finding | Panel | Change |
|---|---|---|
| A-M1 `_relocate` under inclusive tiers leaves no delta record | A major | moot: no whole tail under inclusive tiers (D6); §9 |
| A-M2 every D8w site counts from the class top, inside R_d | A major | moot; §9 |
| A-M3 the loan, the buffers and the staging share the tail's ranges | A major | moot; §9 |
| A-M4 no early start under inclusive tiers: the loan corrupts relocated experts | A major | moot; §9 |
| A-m1 the startup tail without the whole tail | A minor | moot |
| A-m2 `_shares` strands Q6_K residents | A minor | moot |
| A-n1 §7/§8 staging text | A nit | §7, §8 restored to S |
| C-m1 the whole tail by `_shares` lends 1.27× | C minor | moot: S is paired by the tail class's groups (1×) |
| C-m2 the whole tail reaches uncovered code | C minor | moot; §9 |
| C-n1 the clamp keeps 14–28 % on the capture's layout | C nit | D12, bars 2, 7: slow spans 0.93–0.98, mean +2.6–4.1 %, TTFT sum +3.2–4.7 % |
| C-n2 whole-slot rounding | C nit | bars 3, 3b, §7: ≤ 260 and ≤ 132 MiB |
| B-M1 the staging tail lands in R_d | B major | moot; §9 |
| B-m1 the epoch trigger needs host epochs | B minor | D9 (b): host epochs read-only on `Pages` (≈ 2 lines; end ≤ 5,885); D4 |
| B-m2 the no-key rule's home | B minor | D2: an obligation of `std.tenants@1`, toy-tested; §9: `graphable(plan)` for later |
| B-n1 padded and unpadded plans | B nit | D2, D3: carried by `plan.step` |

**Rev 5 → rev 5a** (round 6: A 1 major, 1 minor, 1 nit; B 0 major, 0 minor, 1 nit; C 0 major, 0 minor, 1 nit). Panel
A's major was in rev 3's text, not in a mechanism round 5 added; its fix is one count, not a new mechanism.

| Finding | Panel | Change |
|---|---|---|
| A-M1 a tail-less `Lent` counts held from the unfiltered `n_before`: after a return, a stage-mode step lends nothing and collapses its staging | A major | D6: `_held` in every `Lent`; §6 invariant; plant `held_unfiltered` |
| A-m1 S's lend must be call 0 inside `begin()` | A minor | D6: one pick mask and one `_unmap` with the tail; mode None runs call 0 only |
| A-n1 "as `_lent` lends" | A nit | D6 |
| B-n1 the end subtracted twice | B nit | D6: min(R_gu's base, size − n) in `Lent.__init__` |
| C-n1 sums after the new staging bounds | C nit | bars 3, 3b, §7 |

**Rev 5a → rev 5b** (panel A's delta review: 1 major). Each lend round still counted every pick, including residents
above a cut `end`. Rather than cut `end` in every borrowing step and count around it, rev 5b cuts it only where it
is needed: in a step that lends S. Held R entries need no cut (on no stack, mapping no expert). Every other step,
short prompts included, lends as today.

| Finding | Panel | Change |
|---|---|---|
| A-M1 (delta) each round counts picks above `end` | A major | D6: `end` cut at S's base only in S-lending steps; each round counts its picks below `end`; D3 "Keep" restated; §6; plant `held_unfiltered` extended |

**Rev 5b → as built** (step 1; panels A and C on the builds). Rev 5b's cut left S's residents mapped above `end`,
where the policy's `lend` picked them uncounted: an intermittent SHORT (an engine stop) on the GPU harness. The
rounds now see them absent. The cut itself then hid the tail class's cache above S, so it became a hole: S's range
only. The floor is today's two checks, factored.

| Finding | Panel | Change |
|---|---|---|
| Q's GPU harness: an intermittent SHORT in a stage step lending S | builder | D6: the rounds pick only lendable residents (`Lent._hidden`); §6 and the plant `lend_hidden` |
| C-M1 the cut's floor refuses the RTX 5080's lock (its tail holds the loan) | C major | D6: S's range a hole in the lendable slots (`Lent.lendable`), not a cut |
| A-m1 the restated floor not exact | A minor | D6: the floor is `store.lend_room` = cache − max(spares, tail), unit-tested |

## 11. Record

**Heads and locks** (every arm as served, `--auto`, from its lock, in its own frozen tree and venv, importing its own
tree; model build 3260a77d = `@b0d5080f9d920c25` for every Qwen4 arm).
- **Today's lock (T)** at `main` 6b5bdc78: RTX 5090 3.lock, RTX 5080 2.lock, RTX 3090 2.lock, RTX 4090 3.lock. **The
  opt-in (O)** is T at `--max-model-len 262144` (on the RTX 3090, T itself). **The reference (R)** is a748c69c's
  33,792-token 8.lock (`@1de1def5`; RTX 4090: 6.lock), the new shard under it, as bundle A.
- **Product heads.** The acceptance head fc3c60ae (the build as designed). The fix stack's round two, product
  0eb023e6 (FIX_HEAD 54ce5335; acceptance heads 12b48119 for the RTX 3090, d50e7eb4 for the RTX 5080). Round three,
  product 61e76f43 (FIX_HEAD d08919f8; acceptance heads c2bff865 for the RTX 3090, 8e648091 for the RTX 5080). The
  close commit 988a7f03 adds tests and docs only to 61e76f43's product (below).
- **The new lock (H) per arm:**

  | card | lock as measured | bars on that head | newest lock at the final head |
  |---|---|---|---|
  | RTX 5090 | 4.lock (262,144, device), fc3c60ae | 1, 2 | 6.lock (rounds two and three: advances, trace identical) |
  | RTX 5080 | 3.lock (262,144, host, `moe.lend_peak` on), fc3c60ae | 2, 2b, 3, 3b at 129,792, 3c, 4, 6; the Flash-Next serving check | 5.lock |
  | RTX 5080 | 4.lock, d50e7eb4 (product 0eb023e6) | 1 with the exact-262,144 requests; 3b at 253,952 (0.971) | |
  | RTX 5080 | 5.lock, 8e648091 (product 61e76f43) | 3b at 253,952 (0.9994) | |
  | RTX 3090 | 3.lock (262,144, host), 12b48119 (product 0eb023e6) | 1 with the exact-262,144 request, 2, 2b, 6 | 4.lock |
  | RTX 3090 | 4.lock, c2bff865 (product 61e76f43) | 3b at 253,952 (0.9960) | |
  | RTX 4090 | 5.lock (262,144, host), f095929c (product 61e76f43) | 1 with the exact-262,144 request, 2, 2b, 3, 3b at 129,792 and 253,952, 3c, 4, 6, 7, 10 | 5.lock |
  | RTX A5000 | (no lock: the suite) fc3c60ae against `main` | 9 | 988a7f03 against `main` (9) |

- **What carried over from the earlier heads, and why.** Round three's change (61e76f43) wraps `staging_plan`'s
  row-grouping loop in `if sum(reads) > room:`. A union of rows' blocks is never larger than their sum, so where the
  sum fits the loop could never cut: the step's cuts, its lists, its DMA and every launch are those of 0eb023e6, and
  only host work is skipped (panel A, round 5: the guard never changes cuts; a test-only commit, 54924f2f, asserts no
  union is taken where the sum fits, and fails with the guard removed). So bars 1, 2 and 6 at 12b48119 and d50e7eb4,
  and the engine memcheck on 0eb023e6, stand for 61e76f43 (coordinator, 2026-12-17). The cells measured at fc3c60ae
  below the crash's boundary (the RTX 5080's bars 2, 2b, 3, 3b at 129,792, 3c, 4 and 6; the RTX 5090's 1 and 2) stand
  by the coordinator's ruling on the crash below (2026-12-16); fc3c60ae predates the grouping that round three guarded.
  The RTX 5090 serves `qsa.kv=device` (no mirror, no staging).

**Bar 1, 262K by default** (the protocol, by the coordinator's ruling of 2026-12-16, adds a request reaching exactly
`max_model_len`, 262,144 tokens in all, on the three streaming cards):
- **RTX 5090 (fc3c60ae, 4.lock): met.** 262,144 unclamped ("1 of max_seqs 4 sequences"), no host clamp, `qsa.kv=device`;
  "Paris"; the 253,952-token request TTFT 18.87 s, decode 311.98 tok/s. Free VRAM 1,948 MiB after the start, 802 MiB
  after the long request. No exact-262,144 request (the ruling names the streaming cards).
- **RTX 5080: met.** At fc3c60ae (3.lock): 262,144 unclamped (1 of 2 sequences); "Paris"; 253,952 tokens TTFT 40.1 s,
  decode 209.22 tok/s; free 565 / 557 MiB. At d50e7eb4 (4.lock): 253,952 tokens TTFT 39.27 s, decode 210.97 tok/s;
  free 553 MiB after the start, 549 at least; the loan 1,327,497,216 B granted. **Exact 262,144, twice** (261,888 +
  256 generated): reusing the long request's prefix, TTFT 1.81 s, decode 170.11 tok/s; then a 1,024-token request
  returned the hold, and a cold 262,144 on another span (round one's crash sequence: return, then regrow) took 41.10 s
  to the first token, decode 167.77 tok/s. Each held every entry of its partition (idx 173 / 173, mtp.idx 18 / 18);
  `split_steps` 0 and supervisor crashes / restarts 0 throughout; `/v1/models` 200 after each.
- **RTX 3090 (12b48119, 3.lock): met.** Ready after 199 s; 262,144 unclamped (1 of 2), no host clamp; "Paris"; 253,952
  tokens TTFT 60.2 s, decode 167.65 tok/s; free 798 MiB after the start, 290 MiB after the long request. **Exact
  262,144** (261,888 + 256): status 200, 63.6 s, a short request after it 200; free 782 / 292 MiB; mirror grows 22,
  parks 1, returns 1, `taken` 0; `split_steps` 0.
- **RTX 4090 (f095929c, 5.lock): met**, bar 1 and the exact-262,144 request (coordinator, 2026-12-17): ready after
  142 s, 262,144 unclamped (1 of 2), "Paris". The readings and the served-memory criterion (least free ≥ the lock's
  0.23 GiB slack, ≈ 235 MiB, no OOM, no restart; least 256 MiB) are under round three's propagation below.

**Bar 2, no slowdown on short prompts** (§1's statistics; no cell came within 0.003 of a floor on any card):

| card, head, H vs T | prefill off 1K / 4K / 32K | decode off | prefill MTP | decode MTP (1K tok/s; 4K, 32K ms/pass) | geomean |
|---|---|---|---|---|---|
| RTX 5090, fc3c60ae, 4 vs 3 | 0.9961 / 1.0032 / 0.9998 | 1.0006 / 1.0001 / 1.0002 | 1.0011 / 1.0044 / 1.0019 | 0.9996 / 0.9993 / 0.9988 | 1.0004 (reported) |
| RTX 5080, fc3c60ae, 3 vs 2 (9 rounds) | 1.0434 / 1.0000 / 1.0015 | 1.0028 / 1.0027 / 0.9972 | 1.0171 / 1.0018 / 1.0048 | 1.0090 / 1.0099 / 0.9927 | 1.0068 |
| RTX 3090, 12b48119, 3 vs 2 | 0.9974 / 1.0030 / 1.0002 | 0.9980 / 0.9990 / 1.0037 | 1.0077 / 1.0044 / 1.0049 | 1.0071 / 1.0106 / 1.0078 | 1.0037 |
| RTX 4090, f095929c, 5 vs 3 | 1.0785 / 0.9977 / 1.0049 | 1.0030 / 1.0027 / 0.9989 | 1.0399 / 0.9953 / 1.0101 | 1.0017 / 0.9998 / 1.0195 | 1.0124 |

- **Met on the RTX 5090, 5080 and 3090**: every cell ≥ 0.985 (lowest 0.9927), every geometric mean ≥ 0.99. On the RTX
  5080 the 4K and 32K prefill cells are medians of 9, the rest medians of rounds 1–3 (all 9 for 1K prefill off: 1.0414).
- Against the predictions: the RTX 5080's 1K prefill gains +4.3 % off and +1.7 % with MTP (predicted +1.2–3 % and
  +0.5–1 %); its 32K decode off is 0.9972 (predicted 1.000–1.005). The RTX 3090's 1K prefill is 0.9974 off and 1.0077
  with MTP (predicted +0.5 % and +2 %); its decode off at 1K and 4K is under 1.000. The RTX 5090's cells span
  0.9961–1.0044 (predicted 1.000).
- Reported beside: equal outputs at 1K on every card (RTX 5090 24 / 24 both ways, RTX 5080 72 / 72). At 4K and 32K
  outputs part (D7, as §1 expects): tokens per pass H / T RTX 5090 1.0378 / 0.9830 at 4K / 32K, so its 32K MTP decode
  in tok/s is 0.9836 while ms per pass is 0.9988; RTX 5080 0.957 / 0.972. The mirror adds host work to each graphed
  step: ≈ 20 µs with no selecting row (1K, 4K) and ≈ 25–50 µs with selecting rows (≈ 35 µs at 32K, ≈ 50 µs for two
  262K rows; measured on the CPU, panel C); overlap hides it, and fully serialized it is ≤ 0.4 % of a ≈ 9–11 ms decode
  pass (≤ 0.2 % at 1K and 4K).
- The RTX 3090's session ended on a screen flagged under bundle A's rule 2 (below) and stands. Its new mirror counter
  `taken` (a parked partition taken by another conversation) moved by 42 at 4K and 32K with 2 sequences: LRU
  takeovers, informational.
- **RTX 4090: met** (3 ABBA rounds, clocks steady; the first post-D12 measurement on the card). The 1K prefill gate is
  §1's own statistic on spans 0–7, since D12 is in the head (coordinator, 2026-12-17): 1.0785 off (rounds 1.0779
  1.0793 1.0785) and 1.0399 with MTP (1.0834 1.0393 1.0399). Beside it: the paired statistic on spans 0–15, 1.0803 /
  1.0616; §1's statistic on 0–15, 1.0861 / 1.0580; the mean over spans +8.1–10.5 % / +9.5–10.6 % and the 1K TTFT sum
  +8.2–10.7 % / +9.9–11.0 % (predicted +5–8.5 % on the gated median, +2.6–4.1 % on the mean, +3.2–4.7 % on the TTFT
  sum). Slow spans (below 0.93 × the arm's p75): 0 in both new arms; today's 19 with MTP and 6 off. Equal outputs at
  1K 48 / 48 in both pairs; today's 1K prefill spread with MTP 4.23 % (under the 5 % node rule), the other base cells
  ≤ 1.14 %. 4K prefill 0.9977 off and 0.9953 with MTP (predicted +0–0.3 %). Tokens per pass H / T 1.0387 at 4K and
  0.9814 at 32K.

**Bar 2b, against the 33,792-token reference** (reported; prefill with MTP, H / R, median of 3):
- RTX 5080 (fc3c60ae): 1.0000 / 0.9900 / 0.9997 (predicted ≈ 0.99 / 0.99 / 0.995); decode H / R 1.058 / 1.059 / 1.069;
  1K outputs 24 / 24.
- RTX 3090 (12b48119, on a second RTX 3090 desktop): 0.9880 / 0.9945 / 1.0068 (predicted ≈ 0.99 / 0.99 / 1.00).
- RTX 4090 (f095929c, against a748c69c's 6.lock): 1.0798 / 0.9780 / 0.9945 (predicted ≈ 1.04 / 0.98 / 0.985);
  decode H / R 0.9990 / 1.0530 / 0.9787 (tokens per pass H / R 1.13 / 1.18 / 1.11); 1K outputs 24 / 24; R's 1K prefill
  spread 4.44 %.

**Bar 3, long requests, H against O** (RTX 5080, fc3c60ae, 3 ABBA rounds, a session of its own; span 0 each):

| cell | 131,072 | 253,952 |
|---|---|---|
| TTFT, MTP | 1.0003 | 0.9983 |
| TTFT, off | 0.9980 | 0.9944 |
| decode off, tok/s | 0.9960 | 0.9877 |
| decode MTP, tok/s | **0.9523** | 1.1551 |
| decode MTP, ms per verify pass | 1.0369 | **0.9588** |

- **TTFT and MTP-off decode: met** (≥ 0.97, ≥ 0.98; predicted 0.99–1.01 and 1.00–1.02). Absolute: 131K 7,465 tok/s in
  both arms (17.6 s), 254K 6,477 / 6,488 tok/s (39.2 s).
- **MTP-on decode: not met as written**, under either reading (coordinator, 2026-12-16): by tok/s 131K misses, by ms
  per verify pass (bar 2's rule for MTP decode) 254K misses. Each cell is one span, and H and O verify different text
  (outputs part at token 2 at 131K and token 8 at 254K, in every round): tokens per pass H / O 2.26 / 2.46 at 131K
  (where ms per pass is 1.0369, in H's favour) and 2.71 / 2.25 at 254K.
- **The cause of the 254K per-pass miss is the parked partition.** The 254K request runs while the 131K request's
  partition is still parked (two conversations, no short request between), so H holds 530.9 MiB at its peak against
  347.4 MiB for a lone 254K request (bar 6), and H's decode hit rate is 0.973 against O's 0.980 (MTP off 0.977 against
  0.980; at 131K 0.972 in both). Filed as a K2 follow-up: return parked holds before evicting experts, or weigh them.
- Per request (H, identical every round): held peak / end 199.7 / 190.7 MiB (131K, MTP), 530.9 / 525.2 (254K, MTP),
  179.8 / 170.7 and 480.9 / 477.0 (off); grows 11 and 21 a group; staging lends 31 and 61; refilled 0; least free
  548–566 MiB on every arm.
- **RTX 4090** (f095929c, 5.lock; 3 ABBA rounds, clocks steady): TTFT MTP 1.0034 / 0.9987 and off 1.0001 / 0.9976
  (131K / 254K), MTP-off decode 0.9973 / 0.9843: met. MTP-on decode by tok/s 0.8305 / 0.8946: **not met as written**;
  by ms per verify pass 1.0108 / 0.9805, within the bar. The tok/s gap is tokens per pass (H / O 1.992 / 2.425 at
  131K, 2.143 / 2.349 at 254K): H and O verify different text (outputs part at token 2 and token 30, every round,
  D7), each cell one span; decode hit rates H / O 0.9933 / 0.9928 and 0.9958 / 0.9971. Per request (H, identical
  every round): held peak / end 199.7 / 190.7 and 530.9 / 525.2 MiB (MTP), 179.8 / 170.7 and 480.9 / 477.0 (off);
  grows 11 and 21 a group; staging lends 31 and 61; refilled 0. Recorded as not met as written, both readings
  (coordinator, 2026-12-17); not the parked-partition cause (equal hit rates); no tuning in this bundle.
- **Tokens per pass on the long single-span cells, H / O:** lower in H in 5 of 7 (corrected at final review; the
  coordinator's ruling text read 4 of 5, mislabelling one cell) — bar 3's RTX 5080 131K 2.26 / 2.46, RTX 4090 131K 1.99
  / 2.43 and RTX 4090 254K 2.14 / 2.35; 3b at 253,952 on the RTX 5080 2.09 / 2.73 and the RTX 4090 2.23 / 2.41 — and
  higher in two: bar 3's RTX 5080 254K (2.71 / 2.25) and the RTX 3090's 3b (2.06 / 1.99 in the defect's session; H / O
  1.036 at c2bff865); bar 2's multi-span cells are mixed (H / O 1.039 at 4K, 0.981 at 32K). **The cause is unproven.**
  Likely divergent text after D7 (the outputs part at token 2 and token 30), but not shown: a systematic lowering of
  draft acceptance at long context by D7 is not ruled out (a follow-up below).

**Bar 3b, follow-up turns at depth** (6 ABBA rounds, 8 tails a round; round value the median over the tails):
- **RTX 5080, C = 129,792 against T (fc3c60ae): met, 1.0021** (rounds 1.0006 1.0058 1.0009 1.0032 1.0001 1.0061;
  predicted 0.995–1.01). Refilled pages 0 on every tail of every round; each tail parks and resumes (8,112 pages reused
  a group); held 190.7 MiB parked. The first tail after a short request (the hold returned, then regrown with 8,112
  pages refilled): 0.979 (predicted ≈ 0.95–0.97).
- **RTX 5080, C = 253,952 against O.** At fc3c60ae the new head's engine crashed on the first tail (below), so no
  fc3c60ae baseline exists. At d50e7eb4 (product 0eb023e6): six rounds, no crash, `split_steps` 0 on all 60 H requests,
  **0.9709, under 0.985** (rounds 0.9685 0.9715 0.9660 0.9704 0.9719 0.9713; tails H 456–458 ms against O 443 ms), the
  defect below. At 8e648091 (product 61e76f43, 5.lock): **met, 0.9994** (rounds 1.0004 0.9985 0.9990 0.9972 0.9998
  0.9998; predicted 0.995–1.01); tails H 442.3–442.9 ms against O 441.6–442.6; spreads H 0.13 %, O 0.22 %; clocks pass
  before and after; `split_steps` 0 on 60 of 60 H requests; refilled 0 on every tail; 356.2 MiB held parked on all 48
  tails. The first tail after a short request, per round, 0.9502 0.9569 0.9494 0.9462 0.9639 0.9396 (median 0.950;
  predicted ≈ 0.95–0.97; rounds 3, 4 and 6 under it), H +20–25 ms for the regrow and the 15,872-page refill. Decode is
  not gated: H / O 0.798 in tok/s, tokens per pass 2.09 against 2.73, outputs equal on 0 of 48 tails (parted at tokens
  4–52, D7), ms per verify pass 1.036 in H's favour; expert hit rate on the tails H 0.986, O 0.979.
- **RTX 3090, C = 253,952 against O.** At 12b48119 on the first RTX 3090 desktop: 0.9669 (rounds 0.9666 0.9673 0.9641
  0.9690 0.9659 0.9685; tails H ≈ 556.5 ms against O ≈ 538.5, +18 ms a tail), the same defect on a second card; the
  session's after-screen failed, so it is **void as timed evidence** and stands as the defect's evidence only. At
  c2bff865 (4.lock, product 61e76f43), on the second RTX 3090 desktop: **met, 0.9960** (rounds 0.9982 0.9958 0.9962
  0.9990 0.9930 0.9943); tails H 525.7–529.1 ms against O 524.6–526.5; `split_steps` 0; refilled 0 on every tail;
  356.2 MiB held parked. The session's end screen was flagged under rule 2 (steady, p10 / p50 0.945, slowdown 0.23 all
  thermal-class, no power brake; spreads 0.28 % decode and 0.38 % prefill, balanced), so the session stands. The first
  tail after a short request, per round, 0.9668 0.9677 0.9672 0.9713 0.9680 0.9696 (reported). Decode, not gated:
  H / O 1.015.
- **RTX 4090, C = 253,952 against O** (f095929c, 5.lock; product 61e76f43): **met, 1.0087** (rounds 1.0101 1.0084
  1.0082 1.0089 1.0041 1.0094); spreads H 0.43 %, O 0.68 %; clocks steady; `split_steps` 0; tails H 442.9–444.8 ms
  against O 445.5–448.5, refilled 0 on every tail, 356.2 MiB held parked. The first tail after a short request, per
  round, 0.9524 0.9523 0.9510 0.9516 0.9546 0.9516 (reported; the 15,872-page refill). Decode, not gated: H / O 0.907
  in tok/s, 0.986 by ms per verify pass, tokens per pass 2.23 against 2.41.
- **RTX 4090, C = 129,792 against T:** **met, 1.0306** (rounds 1.0303 1.0301 1.0329 1.0329 1.0305 1.0307); spreads H
  0.22 %, T 0.28 %; clocks steady; tails H 318.8–319.5 ms against T 328.5–329.5, refilled 0, 190.7 MiB held parked.
  The first tail after a short request, per round, 0.9610 0.9636 0.9661 0.9675 0.9588 0.9629 (reported). Decode, not
  gated: H / T 1.019 in tok/s.

**Bar 3c, a 1K prompt after a 129,792-token request** (reported; RTX 5080, fc3c60ae): TTFT 1.0143, decode 1.0039,
outputs 12 / 12 (predicted 1.00–1.02). The parked hold returns at the 1K prompt's first launch; the next long request
regrows (grows 11 a group, held 183–191 MiB, refilled 0 cold). RTX 4090 (f095929c, against T): TTFT 1.0206, decode
0.9998, outputs 12 / 12; the long request before it 0.9991 in TTFT.

**Bar 4, agent work, H against O** (RTX 5080, fc3c60ae, 3 ABBA rounds; the long trace to 186,213 tokens, 111 requests a
run, 0 errors): **met**, TTFT-sum 0.9985 (≥ 0.95; predicted 0.99–1.02), decode 1.0008 (≥ 0.98). Long-phase counters
(H, identical in all 3 rounds, warm-up excluded): grows 21, parks 34, resumes 31, returns 3, pages reused 155,578,
refilled 15,214, staging lends 69. **RTX 4090 (f095929c, 5.lock against O): met**, TTFT-sum 1.0128 (rounds 1.0123
1.0128 1.0129), decode 1.0197 (1.0206 1.0197 1.0193); 111 requests a run, 0 errors in either arm; the same long-phase
counters as the RTX 5080's, plus one `taken`.

**Bar 5, exact: met.**
- (a) The CPU module: three engines over the trace, pairwise bitwise, §6's invariants every step, the counters > 0
  (28 passed at step 2's close; 30 with the fix stack's sweep at 39e29144).
- (b) RTX A5000 at 5d53b46e, the RTX 5080's lock options (`moe.lend_peak` on, loan 386 MiB, MTP k = 3 with its subset,
  `qsa.hold_window` 64, graphs and overlap on, memory fraction 0.55): the arena mirror equals the own pool bitwise on
  the 65,536-token prompt's 65,535 prompt logprobs (token, top-3 ids and values) and the greedy streams (64, 64, 16 and
  the 512-token decode). Arena counters: grows 52, parks 6, resumes 4, returns 2, pages reused 16,512, refilled 8,448
  (after the short request), experts unmapped by holds 81. One hold step came 1–2 steps after admitting steps and
  unmapped 51 experts inside their landing window; a hold in the same step as an admission did not occur at fraction
  0.55.
- (c) The GPU std test (a toy tenant on the loan fixtures): in the GPU tenant suite, 70 passed at 39e29144.
- (d) L0 for `qsa_index@3`, `qsa_select@2`, `lend_range` and the grants: sm_86 (RTX A5000) 42 passed; sm_120 (RTX
  5080, at 0ec74aa2, the step-3 smoke) QSA kernels 26, lend 12, tenants 20 passed; sm_89 (RTX 4090, 80f0eac1)
  26, 12, tenants 20 and loan 50 passed. memcheck on sm_120 and sm_89: 0 kernel errors; each run's one error is the
  same CUDA API return (`cuMemCreate` INVALID_VALUE from torch's expandable segments), a no-test baseline 0. These
  carry over: no kernel file changed after the sm_120 and sm_89 runs (no `@triton.jit` or `tl.` line and no kernel
  file in the diff, verified to the final head; the later non-test changes are host-side only). The staged passes'
  new group shapes ran under the engine memcheck below (sm_86, 0 kernel errors).
- (e) Every plant fails (a) at its first harmful step; the GPU harness passed 14 / 14 at step 2 (5 clean arms bitwise,
  9 plants at their first harmful step), 15 / 15 at 39e29144 (with the RTX 5080's options arm), 16 / 16 at 0eb023e6
  and at 61e76f43. Mutations 29 / 29 caught (28 by the default run).

**Bar 6, memory accounting** (served as a user starts it, a ledger print hook on; H with the 253,952-token request,
T at rest):
- **RTX 5080 (fc3c60ae, 3.lock against 2.lock): the rest arena met** — 11,104.0 against 10,816.4 MiB, **+287.6 MiB**
  against §7's +286 (1.6 off), 290 slots (+51 / +92 / +94 / +53 by class). Tenants in the arena: R 709.1 MiB (idx 642.0,
  mtp.idx 67.1) and S 273.1 MiB, 982.2 against §7's 976; the tail class's share 595.1 MiB (≈ 591 predicted), the down
  classes' 387.1 (≈ 385). Idx partitions 173 entries each (16,433 / 16,432 pages of 20,480 B), mtp.idx 18 each, S 147
  entries. Held: 0 at rest → 18.1 MiB at the long request's first chunk → 347.4 MiB from the end of its prompt (idx
  170 / 173, mtp.idx 17 / 18; slots 0 / 64 / 187 / 123) → 347.4 parked → 0 after the short request's first step; S
  holds 0 between steps. The mirror's 347.4 MiB against §7's 352.
- **The loan clause on the RTX 5080: not met as written, met in substance** (coordinator, 2026-12-16; no code change).
  The start log prints no positive line for the activation loan: the store prints only its refusal ("the tail's class
  cannot hold the step-peak loan …"), absent in both logs. The ledger shows 1,327,497,216 B granted, the layout line
  says "lends", and the GPU line's peak is 0.42 GiB. Against §7: the loan is 1.236 GiB, under the 1.35–1.55 predicted
  (today's 2.lock gets 1.264 GiB); the room left after R + S and the loan, ≈ 1,666 MiB, is inside §7's 1.6–1.8 GiB.
  The fix stack's one extra S unit tipped no entry on any card (S 147 entries; R and S to 0.1 MiB at every relock).
- **RTX 3090 (12b48119, 3.lock against 2.lock, both at 262,144): met as written.** On the first desktop H − T = **+701.6
  MiB** against §7's +682 (+19.6). On a second RTX 3090 desktop: H − T **+697.6 MiB** (+15.6, met). T here is `main` at
  262,144, so H − T is K2's own part, with no baseline term; `main` at 131,072 less `main` at 262,144 read 436.0 MiB
  against the 382 §7 assumes (+54.0; an RTX A5000 +40.9 at step 4), which enters only against a 131,072-token T (the RTX
  4090 below). Cross-checks between the desktops: main at 262,144 18,423.7 against 18,435.7 MiB (+12.0), H 19,125.4
  against 19,133.4 (+8.0). Tenants as the RTX 5080's (R 709.1, S 273.1); held 0 → 18.1 → 347.4 → 0; no activation loan
  on this lock (lending on, `loan_bytes` 0), so no loan clause. Step 4 had read the pair on an RTX A5000 emulating the
  card at +717.6 (+35.6); per the coordinator's ruling of 2026-12-16 the cell is measured on the card with this
  breakdown, and §7 is not restated.
- **RTX 4090 (f095929c, 5.lock against 3.lock): not met as written** (coordinator, 2026-12-17): the rest arena is
  17,628.9 against 17,305.3 MiB, **+323.6 MiB** (+326 slots) against §7's ≈ +286, so +37.6 against the 32 MiB
  tolerance. By class, H − T: gate_up.q5_k +60 slots (+82.5 MiB), down.q6_k +102 (+83.7), gate_up.q4_k +103 (+115.9),
  down.q5_k +61 (+41.9); aux 0. The same-node breakdown (attribution only: the bar is on H − T, so the verdict
  stands): main at 262,144, one untimed start on the same desktop, 16,951.3 MiB; §7's baseline error, main at 131,072
  less main at 262,144, **354.0 MiB against the 382 §7 assumes (−28.0)**: main's arena shrinks 28.0 MiB less than §7
  assumed; so K2's own part, H − main at 262,144, is **677.6 MiB**, +9.6 against 764 − 96 = 668, within 32 (by class
  +128 / +207 / +214 / +135 slots, +176.0 / +169.8 / +240.8 / +92.8 MiB). The miss comes from §7's baseline, not
  K2: 37.6 = 9.6 − (−28.0).
  Tenants as the other cards' (R 709.1, S 273.1 MiB); the tail class lends (room 4,172 against 256; panel C predicted
  2,300–2,900); held 18.1 MiB at the long request's first chunk → 347.4 at its end → 347.4 parked → 0 after the
  return; no activation loan on this lock. Free VRAM: H least 260 MiB, T 794 after the start.

**Bar 7, the bimodality.**
- **The cause, named and confirmed on the card.** Step 0's emulation (§9 R3) was confirmed on a steady RTX 4090 on
  `main` 6b5bdc78 (before D12), arms 3.lock as served and 3.lock at 262,144, 1K spans 0–7, under nsys: the slow spans
  are exactly those whose ring step reached the worst-case last lend call (2 of 8 as served, spans 1 and 7, 342–344
  experts; 4 of 8 at 262,144, one span with two classes at the worst case). A slow span copies +600 to +850 MiB more
  experts host → device at the same 24.1–24.2 GiB/s, with the same kernel time (96.6–99.0 ms union) and no more GPU
  idle; the prefill is copy-bound (200–278 ms of H2D against ≈ 98 ms of kernels), so slow / fast is 0.876–0.880 as
  served (emulated 0.91–0.97). Decode shows no bimodality.
- **The fix's home and cost:** D12 in the ring (std.tiered), built. No separate cost of D12 was measured; the spike
  evidence is step 0's emulation on an RTX 3090 laid out as the RTX 4090 to the slot, where a last call asking the
  shortfall plus a margin lifted every slow span, pooled 1K prefill ×1.030–1.035, identical tokens, 4K and 32K
  neutral. That capture ran `main`'s tree and says nothing of D12; the first post-D12 RTX 4090 measurement is bar 2's
  1K session.
- **The counter check: met** on every span and round of bar 2's 1K sessions (f095929c; 48 ring steps an arm): the
  new lock's arms show 0 violations, 0 partial or failed ring steps and 0 slow spans, so the escalation list is empty.
  Today's arms (before D12), run beside, show 22 violations with MTP and 5 off (e.g. "call 4 class 0 asks 348 > 256"),
  and they are exactly its slow spans (19 and 6), which stream 2,855–2,918 pieces a role against ≈ 1,830 elsewhere;
  the new lock streams 2,282–2,524 on spans 0–7. D12's effect, seen on a real RTX 4090.

**Bar 8, the follow-ups (D11): met.** Each has a test that fails on `main`'s tools: F1 (the ≥ 8-span refusal; `--spans`
in the A/B's command), F2 (pools carried only on the same class and drafting; `headroom_gib` recorded), F3 (`KEY=`
deletes a planned option), F5 (the reference arm on its own build, identity-checked). F4's plant, with the test
temporary directory on a network file system on an RTX A5000: caught on the head, unseen on `main`.

**Bar 9, generality and size.**
- Core 5,884 lines (≤ 5,940), `check_core_denylist` ok, ABI 1.14 (additive), `run_all.sh` rc 0 at fc3c60ae.
- **Suite time at fc3c60ae: missed on both parts** (coordinator, 2026-12-16). Bundle A's protocol (the default run, one
  process, a GPU visible, 4 ABAB rounds after a cool-down, junit per-id times, stalls over 3× an id's median excluded):
  the ratio of sums over 2,085 shared ids **1.0195** (1,141.01 against 1,119.14 s; rounds 1.0108 1.0218 0.9962 1.0517,
  round 4 the outlier), against ≤ 1.01; **new ids 20.27 s** (30 ids) against ≤ 15 s. Where it sits:
  `test_streamed_is_bitwise_resident_through_the_trace` 7.27 → 18.39 s (+11.11; §8 predicted ≈ +8: its third engine, the
  arena home, over a longer trace), and the down-tails loan test +4.32 s (its GLM-shaped fixture's setup; the test
  alone, head against `main`, 23.4 against 22.6 s: noise); without those two the excess is ≈ 0.57 %. An earlier dev
  figure, 18.1 s for the new ids at 80f0eac1, was taken with `-n 4` and `--durations` sums, not the protocol.
- **One bounded attempt** (coordinator, ≈ 1 h, tests only): the reference experts kernel dequantizes a slot list in one
  call (bit-identical on 11 types; bb1a851b), which cut the trace test 21.6 → 18.7 s and the two files' per-id sum
  45.7 → 33.7 s. The only lever left on the trace test, moving the own-pool engine to a slow-marked trace, would take
  the own-pool home's bitwise check out of the default run: ruled out (coverage). Mutations 29 / 29 after it.
- **At the final head 988a7f03: the ratio passes, the new ids miss.** The same procedure on the same card (one process,
  4 ABAB rounds against `main` 6b5bdc78, every run rc 0): the ratio over 2,085 shared ids **1.0006** (1,130.29 against
  1,129.63 s; rounds 0.9889 0.9853 1.0147 0.9907), within ≤ 1.01; **new ids 32.00 s** (34 ids) against ≤ 15 s. The trace
  test is still the one shared id over +1 s (7.85 → 18.22 s); the others net −9.7 s (the down-tails loan test −2.11 s
  here), so fc3c60ae's ratio miss was that test plus noise. Of the new ids, fc3c60ae's 30 take 19.91 s; the 12.09 s
  added since are the crash fix's regression sweep (39e29144: `test_a_partition_never_holds_past_its_rows_columns`, 3
  cases, 4.43 + 3.61 + 2.74 s) and the staging region's materialize test (0eb023e6, 1.30 s), both asked for by the
  coordinator's rulings. Recorded as missed with the number (coordinator, 2026-12-17). **After the trim (same procedure,
  those ids re-timed): new ids ≈ 27.2 s**, still missed: the sweep's tight 160-token point joined the 60-token one under
  the slow marker (a marker-only change), and the ids left re-timed at 3.82 + 2.70 s (sweep) and 0.74 s (materialize),
  median of 4 runs of the file, over fc3c60ae's 30 at 19.91 s. `run_all.sh` rc 0, `check_core_denylist` ok, core 5,884
  lines. The sharded full suite at 988a7f03: 2,348 passed, 164 skipped, 0 failed (`-m ""`, four workers a GPU each); the
  QSA GPU harness and the tenants, loan, expert-I/O, tiered and kernel files: 286 passed, 2 skipped (one sm_89-only, one
  the CPU arm of a CUDA-only case), 0 failed. `check_locks.py --release` at the final head: ok (every newest lock pins
  this tree's unit sources; superseded builds' successors current).

**Bar 10, against Strata** (reported; RTX 4090, f095929c's 5.lock against Strata's RTX 4090 build as served, 2 rounds
a cell, H / Strata at its default 131,072 (Sd) and at 262,144 (S262)):
- **Holon ahead at prefill:** 1K 1.43–1.45 / 1.49–1.50, 32K 1.44–1.45 / 1.48; the 253,952-token request's TTFT 1.20
  against S262 (30.8 against 36.9 s; Sd does not start it); the first tail after a short request 1.36–1.39 (Strata trims
  its K/V growth at the next request), and the short request itself 3.0.
- **Level on steady tails at 129,792:** 1.004 / 1.034 (Sd cannot take the tails).
- **Strata ahead in short-context decode:** H / Strata 0.87–0.90 (Sd) and 0.84–0.94 (S262) at 1K, 0.93 and 0.89–0.98 at
  32K: Strata's ms per pass is 0.71–0.75 of Holon's while Holon's MTP accepts more (tokens per pass 2.44 against 2.00 at
  1K). At 253,952, decode 1.02–1.08.

Approved as built (coordinator, 2026-12-17):
`offload_ctx`'s Strata worker with bundle A's served settings (131,072 with `--kv-resident` 32,768, and 262,144), 2
rounds a cell; Strata's HTTP server was not used, because `offload_ctx` cannot time it and it runs the same binary with
the same arguments, so the numbers stay comparable with bundle A's.

**The mirror crash at fc3c60ae.**
- **Found by bar 3b** on the RTX 5080: the first tail on a primed 253,952-token prefix (a 254,976-token prompt with 256
  to generate, inside 262,144) raised in `qsa/mirror.py:300 mirror_table`, `want[p.row, :p.held] = p.pages[:p.held]`:
  "could not broadcast input array from shape (16433,) into shape (16385,)". An idx partition is 173 whole entries,
  16,433 pages; the mirror table's row is 262,144 / 16 + 1 = 16,385 wide, its last column the null unit. `Mirror.need`
  grew a hold to `min(cols + window, len(pages))`, the window 512 pages: at 254,976 the last chunk ends at column
  15,936, so the hold became min(16,448, 16,433), past the row. Every 253,952 + 256 request (bars 1, 3 and 6) held
  170 of 173 entries and never reached it.
- **Served** (`holon serve`, no flag, fc3c60ae, the same sequence): the prime (TTFT 39.3 s, holds 170 / 173 and
  17 / 18) and the first tail (prefix reused, 0.56 s) served; a short request returned the hold; the next tail killed
  the engine at its first launch while regrowing. **The supervisor restarted it silently**: `restart_s` 86.7 s, the
  request resubmitted cold, HTTP 200 with **TTFT 126.6 s**; `/metrics` counted crashes 1, restarts 1, resubmitted 1; the
  reason (captured by a print hook) "engine failed: ValueError: could not broadcast input array from shape (16432,)
  into shape (16385,)" (partition 1); **no log line** names the death. An earlier read of the same repro (≈ 45 s, TTFT
  96.1 s) came from untimestamped log order and is superseded. The served repro is for the record, not a gate.
- **The fix stack** (std.mixers.qsa only; core unchanged at 5,884; reviewed by panel A to clean):
  - **39e29144**: `need` caps a hold's growth at the row's columns; `mirror_table` asserts a row never holds past them.
  - **d3252c58**: panel A's M1 — a verify row padded past `max_model_len` asked for the overflow column, so a partition
    with exactly `self.cols` pages (all the store guarantees) stopped the engine in `pages_of`. One column rule,
    `Mirror._cols(slot, end)`, clamps to `end`, to `self.cols` and to the row's first null unit, read from the live
    host table; `need`, `_take`, `_check`, `pages_of` and the parked trim use it, so `held ≤ self.cols` by
    construction and the overflow column is never held or mirrored. In the same commit (found by the fuzz test before
    it): an own-pool home under `clamp_context` stopped on a host unit with no page; a start assertion that every
    partition has ≥ `self.cols` pages; an audit of every QSA and tenant site caching `max_model_len` (one live source).
    Bits are unchanged: the kernels never read the excluded columns.
    Each of `_cols`'s two guards fails a test when removed (checked at the close by
    mutants): without the null trim, the fuzz test fails on 28 of 200 seeds, five of them within the slow suite's
    default 12, all own-pool homes under a clamped context ("host unit … has no page"); without the clamp, nothing
    served fails, since a row reaches the column past `max_model_len`'s only as the null unit, which the trim cuts
    the same way, so the mirror toy test now gives that column a real unit and asserts the row still stops at
    `max_model_len`'s columns (fast suite, 0.5 s). The GPU harness reaches neither guard.
  - **c7571944**: a seeded fuzz test (slow; the tiny CPU Qwen4, MTP k = 3, 1–4 slots, hold windows 16 / 32 / 8,192,
    two long requests to exactly the limit, short requests, resumes) whose `seed % 4` forces the corners: tight
    partitions, H > `max_model_len`, an own pool clamped to H < `max_model_len`. It finds the crash, M1, the own-pool
    stop and M2 on their bases within the first three seeds. **b29448b3** asserts those corners rather than reaching
    them by chance, and adds the mirror's `taken` counter.
  - **2d405180** and **0eb023e6**: M2, the staged passes (below).
  - **61e76f43**: the 3b defect's guard (below).
  - Tests only: 85c2014e (one sweep point slow), 54924f2f (no union where the sum fits). The sweep
    `test_a_partition_never_holds_past_its_rows_columns` (requests reaching exactly the limit in prefill, then decode,
    and in decode) fails on fc3c60ae; the fuzz test's 200 seeds pass on 0eb023e6 and on 61e76f43.
  - Lock impact: 12 locks through std.mixers.qsa (Flash-Next ×2, GLM ×2, Qwen4 ×4 on each build revision, the
    `@1de1def5` four superseded), hence the second and third propagation rounds.
- **The stop condition** (coordinator, 2026-12-16, binding): the round ending at d3252c58 was the last patch to
  partition hold logic. Had the fuzz test, panel A or any acceptance run found another engine stop in partition hold,
  growth or park after it, growth would have been cut — a partition holding `self.cols` pages from the moment it is
  taken until parked or returned, no window — at the arena's cost, with bars 2–4 re-measured. **It was never
  triggered**: panel A found no stop in hold, growth or park in rounds 1–5 (`mirror.py` untouched after b29448b3), the
  fuzz test's 200 seeds passed on both later heads, and no acceptance run crashed (supervisor crashes 0; the
  exact-262,144 requests served on the RTX 5080, 3090 and 4090).

**M2, the staging overflow: a bundle-B regression.**
- Two long rows staged in one step read more host blocks than S holds: "a staged step reads 80 blocks, the staging
  region holds 68" (the tiny arena engine, prompts 250 and 250), an engine stop. S was sized for one row (⌈mml / ratio⌉
  units, deviation 2 in §4's list), where `main`'s staging was a per-token pool of H tokens, every row's. **Step 2's
  code review graded it a pre-existing nit; that grade was wrong** (panel A, correcting itself; coordinator,
  2026-12-16), and the build notes that called it pre-existing are corrected here.
- **Exposure.** It bites only where H > `max_model_len`. Every shipped streaming lock has H = `max_model_len` (131,072
  or 262,144, multiples of the block, 2 sequences, `qsa.mirror` auto), so none reaches it. But a refusal at start keyed
  on `paged_min_tokens` (option (iv)) would miss three reachable paths: a `--max-model-len` that is not a multiple of
  the prefix block (H rounds up, by < block); `qsa.mirror=pool` on a lending host (H = max_seqs × mml); and a resident
  paged layer beside streamed QSA (auto sizing). So (iv)'s gate failed.
- **The options weighed:**
  - (i), the host read past S (≈ 20 lines, no arena, bitwise): **withdrawn**. It is a run-time fallback where capacity
    is not guaranteed at materialize — the shape rev 2a ruled out when it deleted rev 1's host fallback (C-m7: unpriced)
    in favour of capacity by construction with assertions — and, priced, a 4,096-token chunk's sparse attend would read
    ≈ 9.1 GB of mapped host memory per QSA layer: ≈ 0.1–3.7 s a step over Qwen4's QSA layers against tens of ms
    staged, with a display-watchdog risk. Its one GPU try never read the host (S's entry slack held both rows).
  - (ii), `main`'s semantics: with a core line passing `paged_min_tokens` to the build it outdates all 35 locks and
    still stops on the three paths; without it (S for every row) it costs +272 MiB of arena floor on the 262,144-token
    locks and +136 MiB on the 131,072-token ones. Kept as a follow-up if needed.
  - (vi), S sized at materialize for the actual H: a late `lend_bytes` in `std.tenants@1` (an ABI change) and std.tiered
    moving S's sizing from `admit` to `layout`, ≈ 20–30 lines, 13 locks; the own-tail layout, sized before the pin,
    keeps the stop.
  - **(v), staged passes, built** (2d405180, 0eb023e6; +82 / −27 in std.mixers.qsa, core unchanged, the same 12 locks).
    `Staging.least = max(⌈mml / ratio⌉ + 1, max_seqs × ⌈limit / ratio⌉)` units: a row's blocks plus the null unit of a
    padded verify row, or `max_seqs` dense rows. Where a step's rows' union passes the room, `staging_plan` groups them
    in plan order so each group's union fits, and each group runs stage (its pre-step blocks) → project and write →
    attend → seed before the next stages (panel A's order (b): a host-only write staged back would have read a stale
    cached open block, silently). A dense step never splits (asserted). Staged steps are eager, so graphs are untouched;
    S's lend and the activation loan are unchanged; at most `max_seqs` passes. The fallback pool is a fixed device pool
    of `least` units. Counter `std.mixers.qsa.staging[<unit>].split_steps` in the engine's stats and `/metrics`: **0 on
    every request of every acceptance run on the fix heads** (the RTX 5080's bar 1, exact-262,144 and 3b requests; the
    RTX 3090's bars 1, 2, 2b and 3b and its exact-262,144 request; every RTX 4090 run at f095929c).
    Eager cost of an overflow step (RTX A5000, a copy pair, against the same step in one pass): +16 / +17 / +19 ms
    (+1.6–1.9 % of ≈ 1.0 s) and +100–119 launches; other steps unchanged.
- **The S premise, checked at materialize** (coordinator's condition): one row always fits the region. In the arena,
  the host's layout checks it at every materialize (with lending, `Tenancy._pages` raises when S's pages × unit fall
  short of `lend_bytes = least × unit`; without, `_own_homes` carves exactly ⌈lend_bytes / unit⌉); the pool home by its
  spec's floor, `min_units = least`. A test sizes S for half at admit and is refused inside `Engine(...)`, before ready.
  The first form, a refusal in `room()` at the first staged step, failed panel A's check that a start runs a staged
  step on the final layout before ready (none does), hence the check at materialize.
- **Tests:** the sweep's (250, 250) pair, the fuzz test without its expected failure (200 seeds pass; all 50 corner-1
  seeds split), and a GPU harness test forcing two passes: `split_steps` > 0, a split step with a row starting
  mid-block, no Triton module loaded during split steps, every token equal to the resident device engine's, logprobs
  within `PAIR_TOLERANCE`. They fail without (v).

**The passes' tolerance.** A pass projects and attends fewer tokens than the whole step, and the kernels' tiles and
`qsa_attend`'s split follow the token count, so passes are not bitwise equal to one pass (the arena with passes equals
the own pool with passes bitwise; one pass equals the resident device home bitwise). RTX A5000, Qwen4 with MTP k = 2,
two copy-prompt rows (repeated 500-token segments), 64 greedy tokens each, max |Δ logprob| per generated token:

| pair | max \|Δ logprob\| | where |
|---|---|---|
| `main`'s batch-shape floor at the pass shapes (10 arms, 45 pairs) | 2.2e-3 (2.20e-3 row A, 2.22e-3 row B) | 1.3e-3 at whole-step sizes, an earlier figure from other shapes |
| passes against one pass (the same tree) | 2.33e-3 | row B, token 19 |
| passes against `main` | 3.69e-3 | row B, token 19 |
| one pass against `main` | 1.35e-3 | row B, token 19 |

- All 64 tokens of both rows agree in every pair. B's token 19 has a logprob of ≈ −0.001 to −0.005 in every arm.
- **The one-pass offset against `main` is entirely D7:** with D7 reverted (QSA building its own rotary table, as
  `main`), the one-pass run is bitwise equal to `main` (64 / 64, max |Δ| 0); so the passes' 3.69e-3 is D7's 1.35e-3 at
  that token plus the passes' own 2.33e-3.
- **Ruling** (coordinator, 2026-12-17): the condition is met on the passes' own effect (2.33e-3 against the floor's
  2.2e-3); `PAIR_TOLERANCE` is 4.4e-3, 2 × the floor, with the comment citing the floor and the observed 2.33e-3 (the
  close commit; it had been 5e-3).

**The engine memcheck of the staged passes.**
- **The leak is external:** compute-sanitizer's host backtraces keep each Triton launch's frame alive. Every engine run
  under `compute-sanitizer --tool memcheck` ran out of GPU memory, on the RTX A5000 and the RTX 5090 alike, even with no
  kernel checked: warm-up activations were never freed. Without the sanitizer the same start reaches ready with 4.5 GiB
  live; under it, 19.8 GiB. A minimal repro, 200 plain Triton launches on fresh 8 MiB tensors each dropped after its
  launch, leaves 3,200 MiB allocated under memcheck and 0 without; plain torch ops add nothing; the error summary is 0.
  The referrer chain of a launched tensor runs from the argument tuple to Triton's launch frames and ends there, with no
  gc-tracked root and nothing of Holon's. The default host backtrace captures the Python frame at each launch and keeps
  it.
- **The flag:** `--show-backtrace device` keeps device backtraces and drops host ones; with it the repro leaves 0 MiB.
  **The control:** an unmasked out-of-bounds Triton store is still caught with the flag ("Invalid __global__ write of
  size 16 bytes", with the kernel and its source line). The close commit adds the flag to the memcheck tests'
  docstrings and to release.md's memcheck row.
- **The gate: met.** 0eb023e6 (its product diff to 54ce5335 over core, std and plugins is empty), Qwen4-35B-A3B with
  MTP k = 2 on one RTX A5000; a cached copy prompt, then two rows together, 64 greedy tokens each; the arena home,
  `max_model_len` 8,192, 1,022-token steps; `--show-backtrace device`, every kernel checked; 963 s, exit 0. **0 kernel
  errors**; the error summary's **42** are all CUDA API return codes (41 × `cuGetProcAddress` INVALID_VALUE from a
  library's symbol lookup, 1 × `cuMemCreate` NOT_PERMITTED from torch's expandable segment, which falls back).
  **`split_steps` 7**: 14 split plans of 2 passes in both page groups (`kv`, `mtp.kv`), 6 of them with a row starting
  mid-block; group sizes (320, 640), (960, 2) and (960, 62). **The five per-group paths**, asserted on every one of the
  140 group calls: each group's own lists and region ids; the aligned (contiguous, 16-byte) copies of its seq,
  positions, write unit and offset lists; the per-group rope-and-write on its own token count and lists; stage, attend
  and seed with the group's arguments; `o_proj` per group into the step's output. The same run without the sanitizer
  gives the same result. Earlier, the QSA kernel and cache tests under full memcheck: 46 passed, 1 skipped, 0 kernel
  errors.

**The 3b defect, found at acceptance.**
- The fix stack's grouping (2d405180, 0eb023e6) computed `np.union1d` of each row's `host_table` blocks in
  `staging_plan` for every row, the first included, twice a step, on the host before the step's kernels, with the GPU
  idle — even when everything fit. A one-row tail at 253,952 sorted and deduplicated ≈ 64K blocks (≈ 254K tokens,
  4 a block) twice.
- **Bar 3b found it**: the RTX 5080 read 0.9709 (above) and the first RTX 3090 desktop ≈ 0.966 (0.9669; void as timed
  evidence after a failed after-screen). No fc3c60ae baseline exists at 253,952: that cell crashed.
- **Profiled on the RTX 5080 (diagnosis only;** per-step timers and nsys perturb timing, and none of these numbers
  replaces a timed result): the tails' gap was +12.9 ms on the timers (454.2 against 441.3 ms) against the timed
  session's ≈ 14. The split per cause, tails 1–7:

  | cause | ms on TTFT |
  |---|---|
  | `staging_plan`'s row grouping (GPU idle; nsys +13.6 ms in exactly those gaps) | **+13.8** |
  | the mirror's per-step planner (`check` 0.77, `need` / take 0.29, `_cols` 0.01) | +1.1 |
  | tenancy and the staging lend | +0.4 |
  | the extra kv DMA run (overlapped) | ≈ 0 |
  | S's floor taking expert cache (at-rest slots equal to fc3c60ae's) | 0 |
  | expert misses and GPU work (H streams 20–170 MiB fewer expert bytes; kernels −4 ms) | −2.5 |
  | unexplained | ≈ 0 on the timers (nsys: ≈ +2.5 ms of other small GPU gaps) |

  An isolating arm at C = 129,792, fc3c60ae (3.lock) against the fix product (4.lock): **+4.7 ms a tail, all of it
  `staging_plan`, +5.5 ms**; the mirror planner is the same code at both heads. So the grouping cost grows with the
  context: **+5.5 ms a tail at 129,792, +13.8 ms at 253,952**. What bundle B adds inherently at 253,952 (the mirror
  planner and tenancy, ≈ +1.5 ms) is more than offset by the GPU side. Not round one's mechanism (bar 3's parked
  partition): H's at-rest cache equals fc3c60ae's, H streams fewer expert bytes than O, and the gap is host time with
  the GPU idle.
- **The fix, 61e76f43** (coordinator: fix in the bundle): the grouping loop runs only `if sum(reads) > room:` (a union
  is no larger than its parts, so otherwise it could never cut); the sweep gains a shared-prefix case in which the
  summed reads pass the room while the union fits. Panel A round 5: clean, the guard never changes cuts. 200 fuzz seeds
  pass (67 split, as on 0eb023e6); the GPU harness 16 / 16. Round three re-propagated the 8 current locks and re-timed
  3b at 253,952: the RTX 5080's 0.9994 above; the RTX 3090's 0.9960.

**D7 and the outputs against `main`** (coordinator, 2026-12-16; judged before propagation). QSA's rotary table moved to
the shared `rope.cos_sin` (D7), ≤ 1 ulp (1.19e-7) from QSA's own. Outputs then split from `main`'s at near-ties:
- L2 as the locks name it passes on the new tree, short sets bitwise equal to `main`'s (Qwen4 reference form, streamed
  and device KV; Flash-Next IQ2_XS golden form).
- At 32K QSA selects 512 / 512 rows exactly as a float32 / float64 oracle on both trees (a wrong-position rotation
  scores 0.4 %).
- New and `main` stay bitwise to a random row (3.4K–16K), then drift by a rare top-k boundary flip cascading through
  later KV; the drift (Flash-Next 32K top-1 97.2 %, KL p99 0.23) is smaller than `main` against itself with a
  2,048-token prefill step (95.2 %, 0.43).
- With D7 reverted the new tree equals `main` on all three Flash-Next spans (256 / 256); the split margins are 0.03–0.13
  nats on spans 0 and 1; span 2's moved from 0.45 to −0.26 nats, a swing no larger than `main`'s own 2,048-token-step
  control's (+0.75).
- D7 is kept. Bar 5's bitwise comparisons are new against new; the passes' tolerance above isolates D7's share.

**Propagation, round one** (80f0eac1, then e263b53f after the tools fix below; hand L2s on the newest lock where the
trace came out identical — **the snapshot trace stops near QSA's dense limit, ≈ 2,065 tokens against 2,051, so it never
exercises D7's rope or the QSA path, and an identical trace says nothing of either**):
- **RTX 5090 (80f0eac1):** advances 8B bf16 30 → 31, 8B Q4_K_M 25 → 26, 30B-A3B 26 → 27, 27B (tier) 26 → 27. **GLM 18 →
  19**: the brief expected an advance; the site rename `qsa_select@1 → @2` (step 2's contract bump; 22 keys on 11
  paths, the same provider) made it an approve, granted on a byte-identical trace (×3): predicted, but approved.
  **Flash-Next IQ3_S 23 → 24** by the flags path, approve (26 site keys, 13 paths), trace identical. **Qwen4 3 → 4**:
  `propagate --from 3.lock --approve` refused, "engine and sites differ" — a fixed message whenever any `engine:` or
  `site:` key moves; the parsed list was 22 entries, 0 `engine:`, all `site:` `qsa_select@1 → @2` on 11 paths, so the
  engine resolved equal to 3.lock field by field — then the flags path wrote 4.lock, approve, trace identical (×3).
  Timed-field guard: only the renames. Hand L2s: Flash-Next IQ3_S 24.lock golden form top-1 96.905 % (≥ 96.508), KL
  p99 0.425, ΔPPL −1.749 % / −1.617 %; Qwen4 4.lock reference form v1-qwen3_5 top-1 91.454 % (= bundle A), v1-long
  86.397 % (≥ 77.471; bundle A 86.337), ΔPPL +1.424 % (≤ +2.911): D7 moved v1-long within its budget. `--verify`
  identical.
- **RTX 5080 (80f0eac1):** advances 8B Q4_K_M 33 → 34, 8B UD-IQ3_XXS 33 → 34, 8B NVFP4 28 → 29, 8B FP8 25 → 26, 30B
  UD-IQ3_XXS 32 → 33, 30B Q4_K_M (offload) 25 → 26, 27B UD-IQ3_S (tier) 32 → 33. GLM 18 → 19 approve (11 DSA site
  keys, identical trace; its final layout lends, room 314 against 288). Flash-Next IQ2_XS 23 → 24 by the flags path,
  approve (13 site pairs), identical trace; hand L2 golden form PASS (top-1 97.366 %, ΔPPL −0.913 % / +0.090 %, as its
  first lock), then the scorer's loan-overflow refusal (pre-existing, below). **Qwen4 3.lock at 262,144**: `tune
  --from` refuses `--max-model-len` (a planned setting), so `tune` ran from 2.lock's `[engine]` as flags plus
  `--max-model-len 262144`, drafting pinned (k = 3, subset `62dfc2f6`, `vocab_min` 1; no draft A/B); approve, trace
  byte-identical to 2.lock's; every layout lends (the tail class's room 1,054–1,059 against 256; panel C predicted
  1,030–1,050); hand L2 reference form PASS (v1-qwen3_5 91.292 %, −0.586 %; v1-long 86.386 %, −0.222 %); `--verify`
  identical.
- **RTX 4090:** 8 advances on a card throttled for timing (traces are clock-independent): 8B bf16 34 → 35, 8B Q4_K_M
  23 → 24, 8B NVFP4 26 → 27, 8B FP8 23 → 24, 30B Q4_K_M 31 → 32, 30B NVFP4 27 → 28, 30B MXFP4_MOE 26 → 27, 27B 29 → 30.
  **Qwen4 4.lock at 262,144** (e263b53f, on a steady card): `tune` from 3.lock's flags plus `--max-model-len 262144`,
  drafting pinned (k = 3, no subset), `qsa.cache_tokens` 24,576 carried; approve, trace identical to 3.lock's,
  `step_cost` newly measured; engine pools 17.73 GiB (the fixed tools measured, not carried), snapshot headroom 0.482 /
  0.443 GiB (under 0.5, recorded only); lends at 262,144 (tail class room 4,111–4,175, the binding class down.q5_k
  3,033); hand L2 reference form PASS (v1-qwen3_5 91.643 %, −0.298 %; v1-long 86.584 %, +1.512 %); `--verify` identical;
  `holon models` lock 4 at 262,144. Round two's fix head was withdrawn before the card landed, so it propagates once, on
  round three's.
- **RTX 3090:** the first allocation was a throttled workstation host; there the 27B's trace moved and `main`'s own tree
  failed `--verify` of 27.lock too, so the move was the node's. The coordinator dropped that host and discarded its lock
  copies, although byte-identical. On an RTX 3090 desktop (e263b53f): 8B bf16 24 → 25, 8B Q4_K_M 25 → 26, 30B 26 → 27,
  27B 27 → 28, all byte-identical; timed-field diff 0. Qwen4's gate refused with a wider site list than the others':
  11 QSA paths with `qsa_index@2 → @3` as well as `qsa_select@1 → @2` (44 site entries), and 4 `state_copy@1` sites
  (`std.state_tier.idx` and `mtp.idx`, d2h and h2d) whose config changed (e9f93240's unit-major idx: idx chunk
  2,048 → 20,480 and copy → dma; mtp.idx copy → dma), the same implementations — accepted by the coordinator; relocked
  in round two.

**The tools fix in round one** (e263b53f, tools only): `tune` had carried the stored snapshot's `pool_bytes` across a
`max_model_len` change (the RTX 5080's 262,144-token tune printed 2.lock's 131,072-token 11.73 GiB in its headroom
line; sizing was unaffected under `moe.lend_peak`, the engines measured 11.40–11.56 GiB). New snapshot files record
`pools_at` (max_model_len, max_seqs, max_step_tokens, page size) outside the trace hash, carry only where it matches,
and the loan path stores and prints the engine's measured pools; a legacy file measures at another `max_model_len` than
its lock's. Two tests fail on the old code.

**Propagation, round two** (FIX_HEAD 54ce5335, product 0eb023e6; the 12 locks pinning std.mixers.qsa; checks per lock:
the change list, the trace, R and S per class against the lock's previous run within 0.1 MiB, the timed-field diff):
- **RTX 5080:** Qwen4 3 → 4 (`--from`), Flash-Next IQ2_XS 24 → 25 (`--from` crashed, the tools defect below; then the
  flags path), GLM 19 → 20 (`--from`): advances (commit and `unit:std.mixers.qsa` only), traces byte-identical, R and S
  as round one (S 41.0 / 165.4 / 66.7 MiB by class; the extra S unit tipped no entry), lockdiff 0; hand L2s equal to
  round one's. The headroom lines now print the measured pools (Qwen4 0.126–0.128 GiB free at the trace's peak,
  recorded only).
- **RTX 5090** (after the engine memcheck attempt, which ran out of memory under the sanitizer): Qwen4 4 → 5,
  Flash-Next IQ3_S 24 → 25 (`--from` crashed the same way; flags path), GLM 19 → 20: advances, identical, hand L2s equal
  to round one's (no overflow refusal on this card).
- **RTX 3090 (54ce5335, first desktop): Qwen4 2 → 3** by the flags path from 2.lock with `--approve`, after an on-node
  dry run at e263b53f as baseline: trace byte-identical (the same snapshot file as 2.lock's); the accepted 48-key site
  list; R, S and the expert caches equal to the baseline in all 3 starts; peak free 0.426 / 0.402 / 0.363 GiB (the
  coordinator's stop: < 0.3 GiB or caches differing between starts); timed fields: only the renames and the
  `state_copy` config; hand L2 reference form PASS (v1-qwen3_5 91.619 %, −0.032 %; v1-long 86.475 %, −0.069 %);
  `--verify` identical.
- **RTX 4090:** not run (the fix head was superseded before the card landed).

**Propagation, round three** (FIX_HEAD d08919f8, product 61e76f43; every list commit plus `unit:std.mixers.qsa`, every
trace byte-identical, lockdiff 0, nothing approved by hand):
- **RTX 5080:** Qwen4 4 → 5, Flash-Next IQ2_XS 25 → 26 (flags path after the known `--from` crash), GLM 20 → 21; R and
  S identical to rounds one and two; hand L2s equal to round two's. A node whose engine starts stalled on the host was
  excluded from timed evidence. Qwen4 5.lock, written there before the stalls, stands (coordinator's ruling): a lock's
  content is proved by its trace identity, not by the node's timing; the stalls were in later starts on the host, not
  a GPU result; and the lock's hand L2 and the timed 3b (0.9994) ran on the node of the earlier rounds.
- **RTX 5090:** Qwen4 5 → 6, Flash-Next IQ3_S 25 → 26 (flags path), GLM 20 → 21; hand L2s equal to round two's.
- **RTX 3090 (c2bff865's lock, written at d08919f8 on a second desktop): Qwen4 3 → 4**: advance, trace identical, R, S
  and caches equal over 3 starts, peak free 0.433 / 0.410 / 0.371 GiB, lockdiff 0, hand L2 equal to 3.lock's, `--verify`
  identical. A pre-write `--verify` gate printed a false "DIFFERS": it ran without `--prompts`, so it traced the default
  prompts; fixed and recorded.
- **RTX 4090: Qwen4 4 → 5** at d08919f8 on a steady desktop: advance, snapshot trace byte-identical, only the commit and
  `std.mixers.qsa`'s source pin changed (no timed field); R / S equal to 4.lock's run within 0.1 MiB; expert caches
  equal over the three starts and to 4.lock's; hand L2 pass on both prompt sets; clocks steady before and after. Its
  3-run `--verify` in the acceptance job: identical, the caches equal over the three starts. The propagation and the
  verify reused 4.lock's pools, so they printed no peak-free figure; the memory stop is carried by 4.lock's tune (0.482
  and 0.443 GiB free at the trace's peak) and by bar 1's served free-memory readings below (coordinator's ruling). The
  acceptance's gate script asked for a peak-free line such a run never prints and stopped falsely; the relaunch stands.
  Bar 1's served free memory, as measured: 786 MiB after the start (4.lock's served run: 790), 260 at the 253,952-token
  request's end and 256 after its client; `restarts` 0 and `split_steps` 0 at rest, parked and returned; the request
  served (TTFT 30.9 s, 167.3 tok/s). The RTX 3090 read 798 and 290 MiB at the same points. The served criterion is the
  lock's slack: the least free over a run at or above 0.23 GiB (≈ 235 MiB, from the start line 17.85 = 18.75 − 0.66 −
  0.23 GiB), with no OOM and no restart. A 300 MiB stop first applied here carried the tune-time peak-free floor over to
  a served reading that also holds the parked mirror partition and the allocator's cache; it was miscalibrated (the
  coordinator's, corrected by the coordinator before the relaunch), stopped the chain once at bar 1, and the chain
  resumed from the exact-262,144 request. The exact-262,144 request (261,888 prompt + 256 output tokens, `max_model_len`
  exactly): completed (TTFT 32.3 s, 148.1 tok/s), the short request after it answered and the engine survived; 790 MiB
  free after the start, 258 after the request, the least 258 (≥ 235); `restarts` 0, `split_steps` 0.

**Screens and cards** (bundle A's rule, unchanged): a screen passes if steady (p10 ≥ 0.9 × p50) and the slowdown share
< 0.1 (the power-cap share is not part of it); a failed screen voids the timed runs since the last good one. The one
exception (rule 2): an end-of-session screen that is steady, every slowdown sample thermal, no power brake, and every
arm's per-round spread ≤ 0.6 % decode and ≤ 1.2 % prefill (bundle A's definition and limits) is flagged, not voided —
read strictly, as only bundle A's thermal-only case inherits it.
- The first RTX 3090 desktop ran at the card's power limit, **350 W vs 400 W** in bundle A on the same desktop (p50
  1,545–1,560 MHz at the cap, against bundle A's 1,875). Ratios of interleaved arms are not biased by it; absolute
  speeds are lower. Its screen after round one's advances failed (SW thermal, steady 0.89): the advances are bit-exact
  and stand. Bar 2's end screen was flagged under rule 2 (steady 0.96; slowdown 0.18, all SW thermal; spreads 0.59 %
  decode and 0.91 % prefill) and the session stands. 3b at 253,952's end screen failed (steady 0.88, slowdown 0.29, SW
  thermal): void, the node released, and the timed work requeued under the coordinator's pre-authorisation on a second
  RTX 3090 desktop at 400 W, whose screens passed.
- RTX 4090: two cards available at first were thermally throttled and served only clock-independent work (round one's
  advances, sm_89 L0 and memcheck); a third desktop lost its GPU from the bus within its first screen, and nothing was
  recorded there.

**Pre-existing findings** (none bundle B's):
- **Flash-Next IQ2_XS's activation loan overflows (RTX 5080).** After its hand L2, the scorer's `_no_overflow` raised:
  23 check steps overflowed the loan by up to 394 MiB (the Flash-Next locks set `moe.lend_peak` on without
  `moe.loan_fixed_mib`, so the fixed part is 20 MiB). **`main`'s control, the same scorer on 23.lock: identical**, 23
  steps up to 394 MiB. 23.lock had advanced without L2; the class's last L2, on 1.lock, predates `_no_overflow`.
  **Serving** (fc3c60ae, `holon serve`, no flag, 30 requests, two clients at once): no stop, no OOM; 14 overflows of at
  most 306 MiB, **all in prompt-logprobs (scored) requests' prompt steps**, none in generating requests of the same
  prompts; free VRAM 259 MiB at the peak. 24.lock and its successors stand (identical trace, site- or unit-only
  changes, L2 statistics passing); a relock whose trace moves would be refused by the same check and write nothing.
- **The supervisor restarts a crashed engine silently.** The served repro above: `restart_s` 86.7 s, the cold resubmit's
  TTFT 126.6 s, the crash counted in `/metrics`, **no log line**: the supervisor's crash and recovery paths print
  nothing, the engine's traceback is not forwarded, and the reason is kept only in memory for a quarantined request's
  error text. The first follow-up after this bundle.
- **GLM's −0.34 GiB snapshot headroom on the RTX 5090 is an accounting artifact.** GLM's locks lend (`moe.lend_peak`
  require, `moe.loan_fixed_mib` 1,024); the tool measures the pools (22.53–22.58 GiB, not the stored 22.64). It reads
  free memory after the engine is built and the trace's peak as the growth of torch's maximum allocated / reserved,
  which counts the activation loan's pool segments — cut from the lent expert range allocated before the free reading.
  So the loan is counted in the peak but not in free. No OOM, the traces are identical, `_no_overflow` passed, and the
  loan (≥ 1 GiB) covers 0.34. Round one had read it as the carried-pools printing defect; after e263b53f fixed that,
  the number stayed. Follow-up for the tools: subtract the loan's bytes from the peak, or print them apart.
- **The tools' residual: a reused snapshot file carries its writer's pools.** Snapshot files are keyed by the trace
  hash, so a lock whose trace is unchanged reuses its predecessor's file, and a file written before `pools_at` keeps the
  writer's `pool_bytes`: the RTX 5080's Qwen4 3.lock (and 4, 5) records 2.lock's 11.73 GiB from 131,072 against 11.40–
  11.61 GiB measured; the RTX 4090's 4.lock records 3.lock's 17.14 GiB against 17.73–17.86. The locks are unaffected
  (identical traces; lending engines size their own pools); files written from e263b53f on record `pools_at` (the
  coordinator's rule 2).
- **`propagate --from` crashes on locks whose drafter needs a pack** (Flash-Next on both cards, rounds two and three):
  exit 1 with no verdict, a `drafters.mtp` PluginError at the first engine's build. A lock records the MTP pack only as
  an identity under `[sources]`, `--from` rebuilds the config from the planned settings alone, and `--plugin-options`
  (the error's remedy) is a planned flag that `--from` refuses beside it. A tools defect; the flags path ran those
  relocks.
- **The 23 GiB held under compute-sanitizer is external** (above): its host backtraces keep Triton launch frames;
  neither the memory fraction nor Holon's sizing.
- (Found and fixed in the build, for the record: at the step-3 smoke start on an RTX 5080, a tenant's home held a view
  of the minimum-layout arena through `Ledger.free`, so the pools sized 2.87 GiB smaller and 262,144 did not lend; homes
  are now viewed per use, with a GPU parity test of pools with and without a tenant.)

**Follow-ups:**
- **Log every engine death** with its reason and traceback at error level, count it in `/metrics` (the counters exist),
  and a test that kills the child engine and asserts the line — the first follow-up after this bundle, ahead of K3.
- **MTP acceptance at long context:** H against O over ≥ 8 spans, plus a D7-reverted H arm on one card, to separate
  the text from a systematic D7 effect on drafting (bar 3's tokens per pass); if systematic, a fix item.
- **K2: return parked holds before evicting experts**, or weigh them against the experts (bar 3's MTP decode).
- **Flash-Next's relock is blocked by `_no_overflow`**: a moved-trace relock of IQ2_XS on the RTX 5080 writes nothing
  until its loan covers the scored steps (`moe.loan_fixed_mib`) or the check is scoped.
- **Restore (ii)-style sizing (S for every row) if needed**, e.g. if the passes' cost or a new path makes it worth its
  arena floor (+136–272 MiB).
- **The tools' headroom line** with the activation loan subtracted from the peak, or printed apart.
- **`propagate --from` with packs**: carry the lock's `[sources]` options, or refuse with a line, not a traceback.
