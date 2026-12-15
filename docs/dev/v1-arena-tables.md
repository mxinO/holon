# v1 — Arena tables: QSA's context tables inside the expert arena, 262K by default on every card

Status: **design rev 2** (2026-12-15). The challenge panel has done two rounds. Its three reviewers cover
correctness against the code (A), architecture and generality (B), and numerics, performance, memory and
testability (C).

- Rev 1 merged the first round.
- Rev 2 merges the second round and the coordinator's rulings on rev 1. Those rulings confirmed the floors, confirmed
  the RTX 4090's 1K rule, named the relocks, and brought cross-turn mirror reuse into scope if its core lines fit.
  They do fit (§4 D9, §7, §8).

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

**Rev 2 in brief.**
- **Pooled keys.** When the KV streams, the host holds the authoritative pooled keys. A device mirror holds per-row
  partitions in the arena, or a unit-keyed pool of its own where no store can host it.
- **Tags.** Every mirror page is tagged with its host unit and that unit's generation, which the core now exposes.
  A row refills only the pages whose tags differ.
- **Parking.** A finished row's partition is parked, not returned, so the conversation's next turn resumes it with no
  refill.
- **Holds** take whole expert entries from ranges paired across the expert classes, so every held byte is usable
  (1×).
- **The store** pulls what each tenant needs from the step's plan before launch. It applies grants and returns with
  fixed-shape kernels inside the step, captured in every graph.
- **Short rows** never read pooled keys (`qsa_select@2`), so a short request never holds anything.
- **Staging** keeps a small fixed slab. Steps that need more borrow above it as borrowing steps.
- **QSA's rotary table** is the shared `rope.cos_sin`.
- **Core** gains the paged-floor bound and per-unit generations: 6–10 lines.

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
| 2 | **No slowdown on short prompts:** the new lock against today's lock, as served, at 1K / 4K / 32K. Prefill and decode, MTP off and as shipped (the lock's k and subset), on the RTX 4090, 5080 and 3090, by the statistics above. On the RTX 5090 (no expert arena; relocked for D7): ≥ 0.985 at 1K / 4K / 32K against today's lock | Gains from S6b's slopes reversed (`v1-long-context.md` §11), for a rest arena larger by ≈ 0.28 GiB (RTX 4090, 5080) and ≈ 0.67 GiB (RTX 3090), §7. **1K prefill:** RTX 4090 **+7–12 %**: +5–8 % from slots plus D12's fix of the over-lend, which lifts today's slow spans (2 of 8 in today's 3.lock at 3.6–4.0K) to the fast level, ≈ +2–4 % on the median (a recorded win, if step 0's capture confirms it; ± the lottery's 6 % otherwise); RTX 5080 +1.2–3 % off, +0.5–1 % MTP; RTX 3090 +0.5 % off, +2 % MTP. **4K and 32K prefill:** +0–0.3 % (RTX 4090); 1.000–1.002 elsewhere. **Decode:** 0.999–1.004, where the grant kernels in every graph cost ≈ 10–20 µs a step and a 4K or 32K row holds 16 or 55 MiB at 1×. **RTX 5090:** 1.000 |
| 2b | **Against the 33,792-token reference locks** (`a748c69c`'s; bundle A's bar 3b floor): prefill at 1K / 4K / 32K with MTP, reported | Today's 3b values plus bar 2's gains: RTX 4090 ≈ 1.04 / 0.98 / 0.985; RTX 5080 ≈ 0.99 / 0.99 / 0.995; RTX 3090 ≈ 0.99 / 0.99 / 1.00 |
| 3 | **Long requests:** on the RTX 4090 and 5080, the new lock against the opt-in. `--corpus qwen4-long`; one 131,072-token and one 253,952-token prompt (span 0 each); 256 generated tokens; MTP off and on; 3 ABBA rounds in a session of its own. TTFT ratio ≥ 0.97 and decode ≥ 0.98. Per request: held bytes, grows, staging lent, refilled pages | TTFT 0.99–1.01: the mirror holds 352 MiB at 1×, staging lends ≤ 259 MiB at 1× in staged steps, and the opt-in fixes 764 MiB; the late chunks run ≥ 57 MiB above it. Decode 1.00–1.02 (the arena ≈ 316 MiB larger than the opt-in's) |
| 3b | **Follow-up turns at depth:** `offload_ctx --shared-prefix --corpus qwen4-long` on the RTX 4090 and 5080. A primed C-token prefix, then 1,024-token tails generating 256: C = 129,792 against today's lock, and C = 253,952 against the opt-in. 8 tails a round, 6 rounds. TTFT ratio **≥ 0.985**. Recorded: refilled pages (0 expected after the first tail), held bytes, and the first tail after a short request (a returned hold: regrow + refill), reported beside | **0.995–1.01:** each tail resumes the parked partition (D4: no refill, no regrow). At 129,792: new rest 96 + mirror 187 + staging ≤ 130 MiB = 413 MiB against today's fixed 382, ≥ −31 MiB at worst. At 253,952: 707 against 764 MiB. The first tail after a short request: ≈ 0.95–0.97 |
| 3c | **A short prompt right after a long request** (reported): a 1K prompt after a 129,792-token request, the new lock against today's lock | 1.00–1.02: the parked hold returns at the 1K request's first launch (D4), leaving ≈ 187 MiB of empty slots that its misses fill. The new rest arena is still ≈ 100 MiB above today's lock |
| 4 | **Agent work:** the long phase of `bench/agent_bench.py` (one conversation to ≥ 180K, side requests, a subagent) on the RTX 4090 and 5080, the new lock against the opt-in, 3 ABBA rounds. TTFT-sum ratio ≥ 0.95 and decode ≥ 0.98. Counted per phase: grows, parks, resumes, returns and refilled pages | TTFT-sum 0.99–1.02: main turns resume their parked partition. Only a turn after a short side request refills (≤ 250 MB, 0.6–0.8 % of a 4–8K turn). Decode 1.00–1.02 |
| 5 | **Exact.** (a) CPU, one module (§8), three engines over one trace, compared pairwise and bitwise (logits every step, drafts, outputs): device KV (`qsa.kv=device`); host KV with the own-pool mirror (`qsa.mirror=pool`); host KV with the arena mirror (the offload store on the CPU providers, a small arena, a small `qsa.hold_window`). The trace is listed below the table, with §6's invariants every step and the counters > 0. (b) GPU, RTX A5000: Qwen4 with the RTX 5080's lock options (`moe.lend_peak` on, `moe.loan_fixed_mib` 386) at a memory fraction where holds unmap mapped experts with admissions in flight. Arena mirror against own pool, graphs and overlap on, bitwise: `prompt_logprobs` of a 65,536-token prompt, a second request resuming its prefix (a parked partition), a third after a short request (a GPU refill), a 512-token greedy decode at `qsa.hold_window` 64. The same invariants and counters. (c) A GPU std test: a toy tenant on the `test_moe_engine_loan.py` fixtures (loan on) writes a pattern into its held and lent ranges and checks both after every step against an unchanged resident output. (d) L0 for `qsa_index@3`, `qsa_select@2` and the store's `lend_range` and grant kernels, on sm_86, sm_89 and sm_120, plus `compute-sanitizer` memcheck. (e) The plants of §6 each fail (a) at their first bad step | pass |
| 6 | **Memory accounting:** the start logs each class's bytes and R's and S's ranges in it (§7). Held bytes and per-class slots recorded at rest, after a 253,952-token request's start, parked, and after its return. The rest arena of the new lock against today's lock's matches §7 within 32 MiB on all three offload cards | pass |
| 7 | **The bimodality** (step 0): the cause of the RTX 4090's per-span 1K levels named with an nsys capture of a slow and a fast span of one arm; the fix's home and cost stated. If the fix lands in this bundle (D12), the RTX 4090's 1K cells revert to §1's own statistic on spans 0–7 before measuring, and the per-span table shows no slow span in the new lock | §2: the ring's last lending call (preliminary); D12 a win, folded into bar 2 |
| 8 | **Follow-ups (D11):** each with a test that fails without it | pass |
| 9 | **Generality and size:** core gains only general mechanisms (`check_core_denylist`), each proven on a toy plugin. Core ends ≤ 5,940 lines (§8); ABI changes additive; `run_all.sh` and `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against `main` after a cool-down. The ratio of the sums of per-test-id medians over the ids both arms run must be ≤ 1.01; a call over 3× its id's median across all arms is excluded as a stall. New test ids add ≤ 15 s to the default run | pass |
| 10 | **Against Strata (reported, not gated):** on the RTX 4090, Holon's new lock as served against Strata as served, at its default (131,072, `--kv-resident` 32,768) and at `--max-context 262144`. 1K and 32K TTFT and decode; the 253,952-token request's TTFT and decode where Strata starts; bar 3b's tails at 129,792 | Holon ahead at 1K prefill and on tails at depth (Strata keeps ≈ 0.71 GiB of full-context tables at 262K and trims its K/V growth at the next request, §3) |

**Bar 5 (a)'s trace** covers:
- growth at a prompt's chunks and in decode;
- a park, then a resume by the same conversation (pages reused, none refilled);
- a park returned by a short request, then a resume (refill);
- a parked partition taken by another conversation (all its pages stale);
- a publish swap, a promote into place and a unit reused after eviction (stale tags by generation);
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
    - The nsys capture on an RTX 4090 is pending (job queued).
    - The fix's home is `std.tiered`'s ring (this bundle's code): the last call lends the shortfall, not the worst
      case. It is bit-exact, because a lent expert's bits do not depend on its slot.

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
  registry. QSA reads its home at `after_materialize`.
- **Override.** `qsa.mirror=pool` (a registration flag) forces the own pool.
- **Retired.** Today's streamed path, with a device `idx` pool, retires; `qsa_index@2` keeps only its resident use.
- **Bits.** Equality with today is proven transitively: 5(a) shows device = own pool = arena, and long-context's
  1(d) identity (streamed against `qsa.kv=device`) stands.
- **Host RAM:** +1,408 B a token of H (+0.34 GiB at 262,144, one sequence).

**D2 — The tenant registry: a pull protocol; R and S in ranges paired across classes; whole entries at 1×.**
- **The protocol.** `std.tenants@1` is a documented, versioned shared-object protocol under its own key in
  `BuildCtx.shared`, created by whoever asks first, so QSA imports nothing from `std.tiered`.
  - `register(name, need, unit_bytes, max_bytes, pool) -> Tenant`:
    - `need(plan: BatchPlan) -> {"hold": {part: nbytes}, "lend": nbytes}` is called by the host before launch;
    - `pool` is the fallback pool spec (D1).
  - `tenant.home` (after `after_materialize`) is either `("arena", base, ids)` or `("pool", pool)`.
  - `tenant.granted` is the event every tenant copy into R waits on.
  - `facts` = {tail class, R's and S's bytes per class, the preconditions met}.
  - Contract: **holds never change outputs.**
- **Preconditions.** The store accepts tenants only where that contract holds:
  - a device-owned placement policy with `lend_range`;
  - inclusive tiers (decided by the store's own `before_materialize`, `moe.fit` included: `store.py:313-337, 568`);
  - `moe.ring_lend = tail`;
  - no CPU share (`moe.cpu_plan`);
  - no route transform;
  - room for R at k = `max_seqs` partitions (D4).

  Elsewhere it refuses and requests the tenant's fallback pool. A std test covers each refusal.
- **Placement: paired ranges.** At every materialize, the top of the tail's class (gate/up, the largest class arena:
  `store.py:1865-1884`) reads **[cache | R_gu | S_gu | pass buffers | loan]**. Each down class d paired with it reads
  **[cache | R_d | S_d]**.
  - For Qwen4 UD-Q4_K_XL, the tail class is gate/up Q4_K (layers 0–23). It pairs with down Q5_K (layers 0–15) and
    down Q6_K (16–23) (A20).
  - R_d's and S_d's sizes follow the groups' shares, as D8w's whole tail sizes its down ranges (`_shares`, `_down`,
    `store.py:1903-1925`).
  - At seed, every gate/up slot of R_gu and S_gu is paired with a slot of its group's down range: the empty entries
    and the seeded experts there are built from those pairs.
  - **Pairing is invariant under the preconditions.** Entries move whole: an admission pops a column of every role,
    and an eviction and `_give_back` push an expert's slots together (`ring.py:233-252`). An R or S entry therefore
    always has all its slots in R or S. §6's invariant checks this every step.
  - Each range starts on a multiple of 382,976 B: the lcm of a mirror page (22,528 B) and a staging unit (4,352 B).
    A tenant then addresses all its ranges from one base (the lowest range's start), with ids that skip the gaps.
- **Whole entries at 1×.** A hold or a lend takes R's or S's entries in their fixed order: the experts holding them
  (evicted in every role) and the empty ones (taken off their stacks). Each returns whole to its own group's stack.
  Every held byte is a tenant byte, which resolves A1 and C-N1 without idle partners.
- **Floors.** R at its maximum and S at its maximum enter the arena's minimum (`least`), its `pref_units` and the
  floors, so the ledger's `OutOfUnits` covers the impossible case. The materialize check (`store.py:732-739`) then
  asks, for every class, whether a prefill pass still stages outside once R, S and the tail are all held. The worst
  case per down class is its range: A20's bound by construction.
- **Layouts that do not lend** (a final layout too small to lend, and the startup profile on its minimum pools,
  `executor.py:292-330`). R holds the unit-keyed mirror for H tokens, and S the staging for H, inside the reserved
  own tail (`_own_bytes`, `store.py:1837-1849`). Both are held for the layout's life: today's bytes, and every long
  row stages (B-P3, A17).
- **Logged at start:** each class's bytes and R's and S's ranges in it (bar 6).

**D3 — Grants and returns: decided on the host before launch, applied in the step's first resolve, captured in
every graph.**
- **Deciding (host).** The store's `before_launch(plan)` calls every tenant's `need(plan)` (pull; B-P1). It nets
  returns against grants (returns first, A-N5) and writes the step's pending ranges into small statics, as
  `before_launch` writes (`core/holon/api/hooks.py:226-232`). No hook order matters: the store reads the tenants
  itself.
- **Applying (device).** Inside `start_step`, after the zeroing of `n_delta`, `errors` and `edit_errors` and after
  `residency.apply`, and before `begin()` (`store.py:1809-1812`; A14), a fixed-shape kernel set:
  - **returns** pushes the returned entries onto their groups' stacks;
  - **grants** runs `lend_range` over the pending ranges, then evicts, unmaps and takes the range's empty entries off
    their stacks;
  - it records **held** and **returned-from-hold** delta records by slot value (not stack position), which
    `ResidencyMap.commit` mirrors. The delta log grows to 2E + 2 rows a group (A-N6);
  - it then records `tenant.granted`.

  The set is data-driven: with nothing pending it does nothing, so it is captured in every graph and graph keys stay
  today's. Its cost is ≈ 10–20 µs a step, priced in bar 2's decode.
- **The contract method.** `lend_range(cls, lo, hi, residency, classes, limits, **state) -> picked [G, E] bool`
  (`moe_resolve.*@1`, minor) is `lend_tail`'s predicate generalised: `lend_tail(cls, n) ≡ lend_range(cls, limits −
  n, limits)`, and the store calls it for the tail too. Implemented by `kernels.expert_io`, `kernels.promote` and
  lfu's reference.
- **Write after grant.** The grant for step L is decided before L launches and is unconditional. No expert is read
  before L's first resolve, which applies it. So a tenant's write into R in L, before or after that resolve, lands in
  slots whose experts the resolve evicts and that are never read again (rev 0's argument, stated instead of "before
  any layer").
- **Return order.** A return applied at L's first resolve follows, on the compute stream, every step that read the
  range. The refill's side-stream copies join the compute stream before their step's first `qsa_index` (D4), so a
  later return follows them too (A19).
- **Keep.** Held entries are on no stack and outside the ring's and staging's lending. No admission, lend or prefetch
  lands in them.
- **Bits.** Experts are an inclusive cache over host RAM, and an entry's bits do not depend on its slot
  (`linear_experts_arena@1`). A hold therefore changes only which experts hit: bit-exact under D2's preconditions.

**D4 — The mirror: per-row partitions, (unit, generation) tags, parking.**
- **Partitions.** In R there are k = `max_seqs` partitions (2 on every lock). Each holds one row's pooled pages for
  `max_model_len` tokens: 1,408 B a token over both groups' QSA layers, 352 MiB at 262,144. Where R cannot hold k
  partitions, the store refuses (D2) and the own pool serves. A selecting row therefore always has a mirror, and
  rev 1's host fallback is unreachable and deleted (rejected alternative D).
- **"A hold cannot fail to grow": guaranteed by construction at materialize** (the coordinator's condition,
  2026-12-15).
  - At every materialize, the store either places R at k = `max_seqs` full partitions inside the arena's minimum
    (`least`, the floors and D2's check), or it refuses and the own pool, unit-keyed for H tokens, serves.
  - No layout exists in which a selecting row can lack its pages. A partition's hold never exceeds its partition,
    and a partition is always free for a selecting row: there are k = `max_seqs` partitions, and a row holds at most
    one.
  - At run time, three cases are **assertions with a message naming the row, the partition and the bytes**, never a
    silent read:
    - a grant the store cannot apply (its range is not R's, or an entry in it is not an R entry);
    - a selecting row without a partition;
    - a mirror-table entry outside its partition.
  - The grant kernels report a failed grant through the store's `errors` word (`RANGE`), and the host raises on it
    at the step's commit, as for the store's other error bits. The planner asserts before launch.
- **Tags.** Each mirror page carries (host unit, that unit's generation when its bytes were stored) in host arrays
  [mirror pages] × 2. The generations are the core's (D9 b). At every step, for each row whose end passes the dense
  limit, QSA's planner compares its pages against its partition's tags: a vector compare of ≤ 16,384 pages, tens of
  µs. Pages whose tag differs from (the row's host unit, that unit's generation) are refilled. The compare catches:
  - a publish swap (the ids change);
  - a promote into place and a unit reused after eviction (the generation changes);
  - a partition taken by another conversation.

  It runs on the snapshot of the tables uploaded with the step (B-N2).
- **Taking a partition.** A row takes one at the first step at which its end passes the dense limit (A-N7). It picks:
  - a parked partition whose tags match its first page, the most matching pages first;
  - else a free partition;
  - else the least recently used parked one.

  Its row of the mirror table (a QSA static, [`max_seqs` + 1, max_pages] int32 a group) is written then, as
  `part × max_pages + p` in the ids of D2's base. In the own pool, the mirror table is the host table.
- **Holds.** A row's hold is a prefix of its partition's entries: min(the row's end after the step + W,
  `max_model_len`) tokens' pages. The plan carries no prompt length (A18), so a prompt grows its hold chunk by chunk
  in its prefill steps, and a decoding row grows once every W tokens. W is `qsa.hold_window`: default 8,192, a test
  lever, not a documented user option (B-N3). Rows that never select take no partition and no hold (D5).
- **Parking.** When a row is released, its partition is **parked**: the hold is trimmed to the row's pages and the
  tags are kept. A parked partition is returned:
  - when another row takes it (down to that row's need);
  - at the launch of any step with a request that takes no partition (a short request), when every parked hold
    returns.

  The second rule keeps short prompts at the full cache. Its cost to an agent is one refill on the main
  conversation's next turn (≤ 14 ms at 253,952). Keeping the hold instead would cost every later short request its
  partition's experts (S6b: −10 % at 1K on the RTX 4090 for a 180K conversation).
- **Writes.** `qsa_index@3` is `@2` plus optional last arguments `(mirror, mirror_table)`. It stores a completed
  block's pooled key through `table` and, for a row with a partition, into the mirror, then updates that page's tag.
  - Graphed decode and verify steps store into the host units through their mapped addresses (≈ 5.6 KB a verify
    pass).
  - A staged step stores into a device scratch beside the raw keys', DMA'd to the host units with the raw keys' runs.
    As `RawStaged` does, it first gathers each row's mid-page first unit from the host, so a chunk starting mid-page
    never overwrites earlier pooled keys (A21). It also follows `RawPlanner`'s choice of mapped stores where that
    returns None (`stream.py:188-236`).
- **Refills.** A refill is one DMA per host run (unit-major on both sides). It is issued in the eager step's device
  preparation, on a copy stream that **waits on the compute stream at issue** (A19). That orders it after step L − 1's
  reads and after the core's load fences (`state.py:280-290`), and after `tenant.granted`. An event joins it before
  the step's first `qsa_index`. A step with a refill is eager (its planner gives no key); padding plans never refill
  (A9). On Qwen4, layers 0–2 run before the first QSA layer, so part of a refill hides.
- **Bits.** The mirror holds the bytes the kernel stored or the host held, and select reads the same values at
  another address. §6's invariants check every page every step in 5(a) and 5(b).

**D5 — `qsa_select@2`: a row with n ≤ budget / ratio reads no pooled keys.**
- A step is dense only when every row ends within the dense limit (`stream.py:107-115`). `@1` scores every row's
  complete blocks in a mixed step, so a −1 table entry reads arena bytes (A5, B4).
- `@2` states that such a row's selection is all of its blocks and its table entries are unread.
- The change is in `kernels.qsa_triton` and the oracle, with an L0 case for a −1 row.
- Short rows then never need a mirror, and a short request never holds anything. Mixed steps do less work.

**D6 — Staging: a fixed slab, and borrowing steps above it.**
- **The slab.** A fixed pool covers the staging of (`max_step_tokens` + the dense limit) tokens' blocks: ≈ 6.4 MiB at
  1,088 B a token. A staged step needing no more uses it and lends nothing (B9).
- **Borrowing above the slab.** A step needing more borrows S's entries in order through the registry's `lend`:
  - It is **a borrowing step with a tail starting at S's base**, `Lent(tail=(cls, size − S_base))`, in every mode: a
    tail step, mode `stage` (a 200-token turn on a long row), and mode None (≤ 8 prompt tokens: a `Lent` with no
    rounds) (A15).
  - The class's lendable `end` therefore excludes S, the stacks are hidden for the step, and `_give_back` returns S's
    entries at the step's end, with the host mirror's `returned`.
  - S's down ranges are lent with it, so every lent byte is staging (1×).
  - The pass buffers are carved at `[size − n_step, …)` and never from S (A16).
- **Graphed steps** stage nothing.
- **Both groups** use one S in turn, sized by the larger n. The MTP head's catch-up `write_kv` reads it after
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

**D8 — Returns: at a short request or a reassignment; no timer** (D4's parking). An idle server keeps its parked
holds until the next request, whose first launch returns them if it is short. No timer and no user knob.

**D9 — Core: two general seams.**
- **(a) Host-placed state keeps one sequence's tokens where no device paged pool bounds it** (≈ 2–4 lines).
  - Today `Ledger._pin_paged` sizes host-placed paged state at H = min(the device paged pools' tokens,
    `max_seqs × max_model_len`, what the host holds) (`core/holon/core/memory.py:351-384`).
  - D1 and D6 remove the device bounds (the device `idx` and the staging pool). The offload cards would then pin twice
    the host KV: +4.0 GiB at 262,144 with `max_seqs` 2.
  - The rule becomes: the device paged pools' tokens, **or the paged floor (`paged_min_tokens`) where there is
    none**. It names no kind.
  - `paged_min_tokens` is not planned (`plans.py:45-46`), so H follows the user's setting, which is the user's knob
    for host prefix capacity.
  - Toy proof: `core/tests/test_payloads.py`.
- **(b) Per-unit generations on paged pools** (≈ 4–6 lines; an additive ABI field; replaces rev 1's host epochs).
  - A paged pool keeps an int32 generation for each unit. It is bumped where the core hands a unit to a new owner
    (`Pool.alloc`: a release + reuse, a promote's fresh units) and where it loads bytes into a unit a request already
    owns (promote into place, `state.py:438-462`).
  - The generations are exposed read-only on `Pages` beside the host table, as the snapshot uploaded with the step
    (`state.py:555-568`).
  - Why the core: a plugin keeping derived device data of host-placed state must know whether a unit's bytes may have
    changed. Ids alone cannot tell: ids repeat after eviction and reuse, and a promote keeps ids while changing bytes.
    Row epochs say only that *a row* changed, not whether a parked copy is still the conversation's. Generations
    subsume them for this use.
  - Toy proof: a toy planner caching per-unit data refreshes exactly the units whose generation moved, the
    reuse-after-eviction (ABA) case included.
- **The coordinator's question** (2026-12-15): cross-turn reuse costed. D9 (a) 2–4 + D9 (b) 4–6 = 6–10 nominal,
  ≤ 20 at bundle A's 2× seam ratio, ending ≤ 5,881 of 5,940. **In scope**; bar 3b's floor is 0.985. Without reuse,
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
  `mtp.vocab`, `mtp.vocab_min`) equal the start lock's; otherwise it measures them. Every snapshot records
  `headroom_gib` (free − the trace's peak) in its meta, not hashed. A check under 0.5 GiB is logged, and refuses only
  where the pools are pinned above what the engine sizes for itself.
- **F3.** `--draft-options KEY=` deletes the lock's key (core `cli.layered`'s rule, `cli.py:104-109`).
- **F4.** The plant `readahead_slot_reused` forces the bad order (request and wait the read-ahead before the hits'
  copies), so it is caught on any file system. One GPU run with `TMPDIR` on a network file system.
- **F5.** `tune --prefill-ref`'s arm loads the reference lock's own build: the hub cache at its `source.toml`
  revision, identity-checked and recorded. No new flag.

**D12 — The bimodality's fix** (bar 7; confirmed by step 0's nsys capture before it is built). `Lent.begin`'s last
call lends the classes' remaining shortfall, not `buffers × experts`. The change is in `std.tiered`, bit-exact, and
within the propagation round.
- **A recorded RTX 4090 win** (the coordinator, 2026-12-15). Today's slow spans (≈ 3.6–4.0K tok/s against the fast
  ≈ 4.4–4.8K) come from the over-lend. With it gone, every span runs at its fast level. Bar 2 predicts this on top of
  the slot gain.
- The other cards share the code. On the RTX 5080 and 3090 the predicted effect is ≥ 1.000, with a small gain where
  a class runs short, recorded per span.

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

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Host-placed state bounded by the paged floor where no device paged pool is (D9 a) | `core/holon/core/memory.py` `_pin_paged` | none (behaviour) | `core/tests/test_payloads.py`, the toy kind |
| Per-unit generations (D9 b) | core `Pool` / `StateManager`, `Pages` | additive field | a toy planner's refresh test (ABA included) |
| The tenant registry `std.tenants@1` (D2) | std protocol; `std.tiered` store implements it | std protocol (new) | std tests: pull, grant, return, park, refusal; 5(c) |
| `lend_range` and the grant kernels (D3) | `moe_resolve.*@1`, the store's `start_step` | std contract minor | L0 against `lend_tail` at hi = limits |
| Pooled keys host-placed, the mirror (D1, D4) | `std.mixers.qsa`, `qsa_index@3` | std contract (new major) | 5(a), 5(b), L0 |
| `qsa_select@2` (D5) | `std.mixers.qsa`, `kernels.qsa_triton` | std contract (new major) | L0 with a −1 row |
| Staging slab and borrowing (D6) | `std.mixers.qsa`, the store's `Lent` | none | 5(a), the counters |
| The shared rotary table (D7) | `std.mixers.qsa` units | none | 5(a); the relocks |
| The ring's last call (D12) | `std.tiered` ring | none | a std test on the shortfall; bar 7 |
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
  - no held entry is on an empty stack, and every return goes to its own group;
  - the grant kernels' records leave the host mirror equal to the device map and stacks;
  - no partition-less selecting row and no failed grant: D4's assertions never fire.
- **Plants** (`judge/holon_judge/planted.py`; each fails 5(a) at its first bad step):
  - `arena_hold_keeps_expert`: a grown hold leaves one occupant mapped;
  - `mirror_tag_ignores_generation`: tags compare ids only (the ABA case);
  - `mirror_write_host_only`: write-through skips the mirror;
  - `staging_lend_unborrowed`: a mode-None staging lend without `Lent`;
  - `staging_over_r`: S overlaps R by one unit;
  - `mirror_window_short`: a selecting row's hold one page short;
  - `partition_missing`: a selecting row left without a partition, which must raise D4's assertion (not read).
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
- Staging lends ≤ 259 MiB in staged steps (1×).
- Against the opt-in's fixed 764 MiB, the arena runs 316 − s MiB larger, s being the step's staging: ≥ +57 MiB in
  the deepest chunk, +316 in decode.
- Parked between turns, the partition keeps the conversation's pages only.

**The floor.**
- R's maximum is k × 352 = 704 MiB and S's 265 MiB: 969 MiB, split by the paired ranges across the tail class and
  its down classes in proportion to their slot bytes.
  - Gate/up Q4_K is 1,179,648 B a slot; its down partners are 720,896 B (Q5_K) and 860,160 B (Q6_K).
  - So ≈ 0.6 of the bytes sit in the tail class (≈ 580 MiB) and ≈ 0.4 in the down classes (≈ 390 MiB).
- On the RTX 5080 the tail class's 3.7 GiB leaves 3.7 − 0.57 = 3.13 GiB, and the loan's 386 MiB plus its peak leaves
  ≈ 2.4 GiB, for the pass buffers and a prefill pass's staging outside. Bar 6 logs each figure.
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
- The end state is ≤ 5,881 of 5,940, so reuse is in scope.
- Memory cost: none at rest. A parked partition holds the conversation's pages until a short request or another row
  takes it.

## 8. Core lines, tests and steps

**Core lines.**
- Today 5,861 of 6,000; the end must leave ≥ 60 (≤ 5,940).
- Nominal: D9 (a) 2–4 + D9 (b) 4–6 = 6–10. At bundle A's 2× seam ratio ≤ 20, ending ≤ 5,881.
- Rule: if the count passes 5,900, the lead escalates before adding more. The reserve is rcore's measured list
  (`local/tmp/bundle-b/research/rcore.md`): 21 lines dead (`Pool.capacity_dev`, `Pool.base`, `resize`,
  `Registry.items` / `__contains__`, `_Declared.items`, `_completes_block`, `plans.find`), 28 test-only and 17
  duplicated (66 in all).

| Test | Catches |
|---|---|
| `core/tests/test_payloads.py`: host-placed paged state with no device paged pool pins the paged floor; a toy planner refreshes exactly the units whose generation moved (ABA included) | D9 |
| std tests (CPU providers): the pull protocol; paired ranges at seed and their invariance through admissions, evictions, lends and returns; grants and returns in `start_step` with their delta records mirrored; `lend_range` against `lend_tail` at hi = limits; a staging lend in modes tail, `stage` and None; the materialize check; each refusal | D2, D3, D6 |
| 5(c): `plugins/tests/test_moe_engine_loan.py`, a toy tenant on the loan fixtures (GPU) | D2, D3, D6 beside the loan and copies |
| `plugins/tests/test_qsa_stream.py`: 5(a), one module, three engines over one trace, compared pairwise; the invariants every step; plants on the arena engine | D1, D4–D7 |
| `plugins/tests/test_qsa_kernels.py`: `qsa_index@3` mirror write and `qsa_select@2` short rows against the oracle | kernels |
| a std test: `Lent.begin`'s last call lends the shortfall | D12 |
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
- **R4 — the rest-arena prediction** rests on S6b's linear slot model.
- **Deferred:**
  - **K3-k3** (the next bundle): a vocabulary meeting bar 5 (a) out of sample at any k. F1 interacts with it: the
    tune's A/B now reads spans 0–7, so K3-k3's count must exclude 0–7, and its 5 (a) judge spans must lie outside
    them (`qwen4-long`'s disjoint spans, or a third tier of candidates).
  - Refetching a returned hold's experts in idle time.
  - The block caches made elastic.
  - Binding host pools near the GPU.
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

## 11. Record

(Empty until measured.)
