# v1 — Arena tables: QSA's context tables inside the expert arena, 262K by default on every card

Status: **design rev 0** (2026-12-15), before the challenge panel's first round (A correctness against the code, B
architecture and generality, C numerics, performance, memory and testability; §10). §1–§9 are the design and its
predictions, fixed before any bar is measured; §10 the review log; §11 the record. Spike records are local until a
section cites them, then go to `docs/dev/evidence/` under the names used here.

**Scope** (coordinator, 2026-12-15). Bundle B of the plan to beat the leading consumer-GPU engine (Strata, the
yardstick) with Holon's own methods; plan §10's "VMM ledger + live rebalance KV ↔ experts" without VMM:

- **K2**: QSA's pooled keys, its rotary rows and the staging a staged step borrows live in the expert arena's buffer,
  just below the loan tail, taken from experts only while a long request needs them, at fixed bases so CUDA graphs
  stay valid; outputs bit-exact. **Goal: 262,144 tokens by default on all four cards** (RTX 5090, 3090, 4090, 5080)
  with no slowdown on short prompts. Today the RTX 4090 and 5080 default to 131,072, and 262,144 is opt-in at a cost
  (`v1-draft-start.md` §11 bar 12: the RTX 4090's 3.lock 1K prefill 0.877 off, 0.904 MTP).
- **First, the RTX 4090's 1K prefill/decode bimodality**, resolved with an nsys capture of slow against fast spans
  (§2, step 0).
- **Small follow-ups** (tools, judge and tests only; no lock outdated): D3's subset guard on ≥ 8 spans; `tune`
  re-measures the pools when an adoption changes the drafting and records the headroom; `tune` unsets a planned
  option; the read-ahead plant made deterministic (robust to a network `TMPDIR`); `tune --prefill-ref` runs the
  reference lock on its own build (D10).

Out of scope: K3-k3, the larger or per-k draft vocabulary (the next bundle, §9).

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

"The new lock" is a card's newest Qwen4-35B-A3B lock this milestone writes (build `@b0d5080f9d920c25`); "today's
lock" is the card's newest at `main` 6b5bdc78: RTX 3090 `2.lock` (262,144, host), 4090 `3.lock` (131,072, host,
`qsa.cache_tokens` 24,576), 5080 `2.lock` (131,072, host), 5090 `3.lock` (262,144, device). Each arm runs as served
from its lock (`--auto`), in its own frozen worktree and venv, importing its own tree, with its own build's model.

**Statistics (fixed now; bundle A's).** `bench/offload_ctx.py`, ABBA rounds in one session, clocks screened before
and after, `--corpus qwen4`, **spans 0–7** at each context; an arm's round value is the median over its spans, a
ratio is the two arms' round values, the verdict the median of 3 rounds' ratios; a median within 0.003 of a bar runs
3 more rounds and the median of 6 decides; within 0.003 after 6 is escalated, not rerun. Per-span levels are
recorded beside every 1K cell on the RTX 4090 (§2's bimodality).

| # | Bar | Predicted |
|---|---|---|
| 1 | **262K by default:** `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag serves 262,144 tokens unclamped on each card's desktop (the context line), answers a chat request, and serves one 253,952-token request; free VRAM after the start and after the long request recorded | pass on all four cards |
| 2 | **No slowdown on short prompts:** the new lock against today's lock, as served, at 1K / 4K / 32K: prefill and decode, MTP off and as shipped (the lock's k and subset), **each ≥ 0.99** (a no-slowdown floor; the statistic's spread is ≈ 0.5 %), on the RTX 4090, 5080 and 3090. On the RTX 5090, where K2 does not apply (no expert arena: D1), the lock advances on an identical trace | **gains at 1K prefill**: the rest arena is larger than today's lock by ≈ 0.36 GiB (RTX 4090, 5080; §7) and ≈ 0.72 GiB (RTX 3090): 1K prefill +5–8 % (RTX 4090: ≈ 1.06 MiB of expert copies a lost slot, `v1-long-context.md` §11), +3–4 % (RTX 5080, 400 slots = 4.2 % of 1K TTFT there), +5–10 % (RTX 3090); 4K +1–3 %; 32K +0–2 %; decode 1.00–1.01 everywhere |
| 2b | **Against the 33,792-token reference locks** (`a748c69c`'s, bar 3b's floor of bundle A), prefill at 1K / 4K / 32K with MTP: reported | ≥ 0.98 on the offload cards (the streamed path's known 1.5–1.8 % at 4K/32K against device KV, net of the larger arena) |
| 3 | **Long requests:** on the RTX 4090 and 5080, the new lock against today's lock at `--max-model-len 262144` (bar 12's opt-in arm): a 131,072-token and a 253,952-token prompt (one span each, 3 rounds), TTFT ratio ≥ 0.97 and decode ≥ 0.98 (off and MTP) | 0.98–1.00 TTFT (staging lent per staged step: ≈ 136 MiB of experts re-streamed a 4K chunk at the mean depth, ≈ 1 % of a chunk's time); decode 1.00–1.02 (the opt-in's 272 MiB staging pool is lent only in staged steps) |
| 4 | **Agent work:** the long phase of `bench/agent_bench.py` (D13b of long-context: one conversation to ≥ 180K, side requests, a subagent) on the RTX 4090 and 5080, the new lock against today's lock at `--max-model-len 262144`, 3 ABBA rounds: TTFT-sum ratio ≥ 0.95 and decode ≥ 0.98 (long-context acceptance 5(a)'s thresholds); holds granted and given back counted | pass; TTFT 0.97–1.02 (the hold kept across turns by D6's idle rule) |
| 5 | **Exact.** (a) CPU, the tiny Qwen4 (`qwen4exp_files.random_gguf`) with the offload store on the CPU providers and `qsa.kv=host`: `qsa.tables=arena` against `qsa.tables=fixed` (today's path) — every step's logits bitwise, drafts and outputs equal — through a trace with hold growth at admission and in decode (an eager growth step), a give-back then a prefix hit on the given-back conversation (mirror refill from host), a publish swap (epoch: refill), a promote from the state tier, a preemption, MTP drafting, two concurrent long rows, and an arena so small that holds unmap mapped experts; counters asserted > 0 (grows, give-backs, refilled pages, experts unmapped by holds, staged steps lent staging). (b) GPU, RTX A5000, Qwen4 with the RTX 3090's new lock: `prompt_logprobs` of a 65,536- and a 131,072-token prompt and a 512-token greedy decode, arena against fixed, bitwise. (c) L0 for every changed kernel (`qsa_index@3`, the store's `lend_range`) on sm_86, sm_89, sm_120 and `compute-sanitizer` memcheck. (d) Plants (§6) fail 5(a) | pass |
| 6 | **Memory accounting:** the start logs the arena's rest size and R (the tenants' region, §4 D1), and the held bytes after a 253,952-token request and after its give-back; the rest arena of the new lock against today's lock's arena, in slots, on all three offload cards, matches §7 within 32 MiB | pass |
| 7 | **The bimodality** (step 0): the cause of the RTX 4090's per-span 1K levels named with an nsys capture of a slow and a fast span of one arm at one slot count, the fix's home and cost stated; if the fix is in this bundle's code, bar 2's 1K cells on the RTX 4090 show at most 1 slow span of 8 in the new lock | §2, pending the capture |
| 8 | **Follow-ups (D10):** each with a test that fails without it: the A/B's session passes `--spans 0..7`; a drafting change measures the pools and every snapshot records its headroom (a check below 0.5 GiB is logged, not refused); `--draft-options KEY=` deletes the lock's key; the read-ahead plant is caught deterministically (one GPU run with `TMPDIR` on a network file system); the reference arm loads the reference lock's own build | pass |
| 9 | **Generality and size:** core gains only general mechanisms (`check_core_denylist`), each proven on a toy plugin; core ends ≤ 5,940 lines (§8); ABI changes additive; `run_all.sh` and `check_locks.py --release` green. **Suite time:** the default run, 4 ABAB rounds against `main` after a cool-down, the ratio of the sums of per-test-id medians over the ids both run ≤ 1.01 (a call over 3× its id's median across all arms excluded as a stall); new tests ≤ 15 s of the default run | pass |
| 10 | **Against Strata (reported, not gated):** on the RTX 4090, Holon's new lock as served against Strata as served at its default (131,072, `--kv-resident` 32,768) and at `--max-context 262144`: 1K and 32K TTFT and decode, the 253,952-token request's TTFT and decode where Strata starts | Holon ahead at 1K prefill (Strata keeps ≈ 0.71 GiB of full-context tables at 262K, §3) |

Owner-held bars: none. Bar 2's floor (≥ 0.99, tighter than long-context acceptance 4's 0.98 / 0.97) states "no
slowdown"; it is the design's, for the coordinator to confirm or set.

## 2. What we know (records)

- **The cost of 262K on the 16 and 24 GB cards is expert slots, not step time.** A 1K prefill on the RTX 4090 is
  bound by copying the experts VRAM does not hold: TTFT follows the slots linearly, ≈ 1.06 MiB of copies a lost slot
  (`v1-long-context.md` §11, "a knife edge at 196,608"); on the RTX 5080 262,144 against 131,072 cost 400 slots and
  4.2 % of 1K TTFT, all GPU-busy expert copies under nsys (§11, "staging lent from the arena"). S6b: the RTX 4090's
  1K prefill 0.964 at a 0.14 GiB hold, ≈ 0.95 at 0.22, 0.92 at 0.33.
- **What scales with the context** (rk2's spec, computed from the code's formulas; the measured stage-2 delta 0.369
  GiB agrees): 131,072 → 262,144 adds pooled keys +176 MiB (10 target layers + the MTP head's one, 1,408 B a token),
  the staging region +136 MiB (1,088 B a token), the two rotary tables +64 MiB (QSA's `cos_sin` and gqa's `rope@1`
  table, [P, 64] f32 each), the maps and their statics ≈ +7 MiB. The block caches (C units a layer) do not scale.
  Staging alone lent leaves ≈ +111 MiB over today's 131K lock at 262K: not enough on the RTX 4090.
- **K2 spike** (bundle A, `local/evidence/edge_k2k1_2026-12-15.json`, RTX 4090 and 5080, at 33,792 tokens): the host-KV
  lock's 1K prefill 1.054 of the device lock's on the RTX 4090 (more slots); slot-equalized 0.935 median / 0.961
  pooled and lumpy, 1.004 on the RTX 5080; under nsys at equal slots the streamed path adds ≈ 1 % at 1K (host launches
  and copies); 4K/32K 1.5–1.8 % slower under host KV on both cards (a known term, not this bundle's).
- **The RTX 4090's bimodality** (`v1-draft-start.md` §11's per-span tables): 1K MTP prefill levels cluster at ≈ 3.6,
  3.9–4.0, 4.1–4.25, 4.3–4.5 and 4.6–4.8K tok/s per span, deterministic per (config, span), not decided by slots,
  routed experts, hit rate or least free memory; only the RTX 4090 shows it; at `--max-model-len 262144` 5 of 6 spans
  run slow against 1 of 6 at 131,072. The spike never captured a slow mid-sequence span under nsys (the profiler's
  ≈ 32 MB moved the slots). **Step 0 (running):** per-span counters (allocator retries and segments, the store's loan
  overflows, copies, steps) then nsys at the slow configuration's slot count. Its finding replaces this paragraph in
  rev 1 before the panel's second round.

## 3. Prior art: Strata (studied, not copied; `local/refs/Strata` at 209be8e61, MIT; rstrata's spec)

- `--kv-grow` (its GGUF engine, `engine/src/program/generate.cpp` ~11926–12150, `engine/src/core/vmm.cpp`): each
  resident QSA layer's K/V arrays get a VMM range reserved for the full context; 2 MiB chunks are mapped as requests
  reach them, taken from expert-cache slots just below the prompt path's loan; growth is synchronous on a quiesced
  device in 8,192-cell steps (mid-decode too), trimmed at the next request with a 16K-cell hysteresis. Evicted experts
  are computed **on the CPU** (to a 3e-3 tolerance, `kernels/cpu/expert_parity.cpp`), so outputs move with
  residency; slots are refilled from the static profile, not with the experts they held. Off by default, and off
  under KV streaming among ten conditions: at long context Strata as served never runs it.
- **Its fixed tables:** pooled index keys (320 MiB at 262K), the rotary table (64 MiB) and score buffers stay at full
  context in VRAM in every mode: ≈ 0.71 GiB at 262K with 32,768 resident KV cells. Its default context is 131,072 on
  every card; KV streams from 64K up on cards ≤ 24.5 GB.
- **Holon's way here:** every context table borrows, not only the K/V (which Holon already streams); fixed offsets in
  the existing arena, no driver remaps; evicted experts stay on the GPU path (a hold turns hits into misses served
  from host RAM by the same kernels), so outputs are bitwise independent of holds; give-back on an idle rule, not at
  the next request; short prompts keep the whole cache.

## 4. Decisions

**D1 — The arena's tenants: a fixed region R just below the tail, lent by the store as data, not as a core pool.**
`std.tiered`'s store (one core fill pool, `plugin.moe.arena`, classes laid out back to back;
`std/holon_std/tiered/store.py:586-592, 754-759`) gains tenants. A tenant registers, through an engine-shared object
the store publishes in `before_materialize` (`BuildCtx.shared`, `core/holon/core/build.py:132-137`), its maximum bytes
and its alignment; at every materialize the store places R = the tenants' maxima, back to back, **inside the tail's
class arena, just below its tail** (the pass buffers and the activation loan, `store.py:1865-1884`), and hands each
tenant a fixed view (`R.view(...)`) through an `after_materialize` hook. R's slots are ordinary cache slots while not
held; held slots carry no expert. The arena's minimum grows by R (so a 262K request is always servable), its sizing is
unchanged otherwise, so the arena takes back every byte the fixed pools of these tables held. Graphs are captured
after the final materialize (`executor.py:512-519`): they bake R's addresses, never whether a byte is held. Where no
tiered store exists (the RTX 5090's resident store, a CPU resident engine) or `qsa.tables=fixed`, tenants fall back to
today's pools and statics (D8). Core: none.

**D2 — Holds: persistent byte prefixes of R, granted at an eager step's first resolve, returned two steps after
their last use.** `hold(tenant, nbytes)` and `release(tenant, nbytes)` on the store's shared object, called from a
tenant's `before_launch` (`EditsBeforeLaunch`, `core/holon/api/hooks.py`). The store turns the held prefixes into a
slot range of the tail's class and:
- **grows** at the step's first resolve with a new contract method `lend_range(cls, lo, hi, …)` (the `lend_tail`
  predicate "slot ≥ limits − n" generalised to [lo, hi); `std/holon_std/moe/kernels.py:129-139`; providers
  `kernels.expert_io`, `promote`, lfu's reference): the experts holding a slot in the range are evicted whole and
  unmapped, the range's free slots taken off the empty stacks; the tail's ordering rule then covers the tenant's
  writes ("nothing reads the tail's experts before its first resolve, they are never read after",
  `store.py:1222-1226`), including copies landing in the range, which the store fences as it fences a lent tail;
- **only in eager steps**: a tenant whose graphed step would need more makes that step eager (its planner returns no
  key, `executor.py:618-620`), so graphed steps never grow a hold;
- **keeps** held slots off every empty stack and out of the ring's and staging's lending (no admission, lend or
  prefetch can land in them: victims are mapped experts, fresh slots come from `empty`);
- **returns** released slots to their layers' empty stacks at the first resolve of the second step after the release
  is committed (a step launched before the commit may still read them under overlap);
- **checks** at materialize that, with R wholly held, every class still stages a prefill pass outside its tail
  (`store.py:732-739, 1878-1883`), so a `SHORT` cannot stop the engine at run time; where it cannot, the context is
  clamped at start with a log line naming R.
Experts are an inclusive cache over host RAM on the offload locks (`store.py:573-576`) and an entry's bits do not
depend on its slot (`linear_experts_arena@1`), so a hold changes only which experts hit: bit-exact by construction.
Which experts leave is the range's occupants; the policy re-admits hot ones elsewhere on demand (the same as a lent
tail's), so no D2D swap is needed (Strata's reshuffle, §3).

**D3 — Pooled keys host-authoritative, with a device mirror of the long rows' pages in R.** QSA's streamed `idx` spec
(`std/holon_std/mixers/qsa/stream.py:92-104`) becomes host-placed (`StateSpec.host`, as `kv` and `idx_raw` are): the
core's units, page table, prefix cache and tier keep pooled keys exactly as they keep the KV. A tenant, the **mirror**,
holds a row's pooled pages in R while the row is longer than the dense limit (2,051 tokens; shorter rows never select):
- **pages** of the mirror are allocated lowest-free first from R's mirror part (`[pages, 16 / ratio × 128 × 4 B ×
  layers]`, unit-major so a prefix of pages is one byte range), a row's pages listed in a mirror table
  `[max_seqs + 1, max_pages]` (a QSA static; −1 for a page not mirrored), one per group (the target and the MTP head);
- **writes go through:** `qsa_index@3` = `@2` plus optional last arguments `(mirror, mirror_table)`: a completed
  block's pooled key is stored to the host unit (mapped, as today's `idx_raw` writes are) and, where the row's mirror
  page exists, to the mirror. Prefill's staged writes take the same path (≈ 5.6 MB a 4K chunk over 11 layers);
- **reads:** `qsa_select@1` reads `(mirror, mirror_table)`, unchanged as a contract (it addresses pooled keys through a
  table of unit ids and the units' stride, `qsa/kernels.py:12-31`);
- **refills** from host — the row's pages copied in runs (`stream.runs`) on the compute stream, in an eager step,
  before the step's first select: at the row's first step (its prefix hit's pages), after any epoch change of its row
  (a release, a publish swap, a promote into place, `reset_padding`: `core/holon/core/state.py:527-536`), and when a
  row first passes the dense limit;
- **grows** by a window of W = 8,192 tokens' pages beyond the row's planned end (prompt plus the step's tokens), so a
  decoding row grows once every W tokens (one eager step, D2);
- **bits:** the mirror holds the bytes the kernel stored, as the device pool did; select reads the same values at
  another address: bit-exact (5(a)).
Host RAM: +1,408 B a token of H (+0.34 GiB at 262,144, one sequence). Rejected: (A) a core "elastic pool inside a fill
pool" with a `limit` (rk2 §4, ≈ 45–60 core lines nominal): its give-back means evicting prefix-cache entries (the
conversation's KV with them), where the mirror's give-back keeps the conversation on the host and costs a refill
(≈ 352 MiB at 262K, ≈ 15 ms); (B) VMM remaps (Strata's), which add a driver dependency and a synchronous quiesce.

**D4 — Staging lent per staged step from the tail.** The staging region (a per-token plugin pool today,
`stream.py:369-370`; a staged step uses units [0, n), n its rows' distinct blocks, `stream.py:435-459`) is borrowed by
each staged (eager) step from the tail's lent range, below the pass buffers and the activation loan, sized to the
step's own n (≈ 1 MiB a 1K prompt, 34 MiB at 32K, 272 MiB for a 262K row), exactly as the activation loan is lent
(`store.py:1166-1247`); graphed steps stage nothing. The candidate (d) of `v1-long-context.md` §11, built: the
attention reads the same table, units and splits at another base (bit-exact; 5(a)). Where nothing lends (the RTX
5090's `qsa.kv=host` opt-in), today's pool stays.

**D5 — QSA's rotary rows in R.** QSA's `cos_sin` static (`[P, 64]` f32, `std/holon_std/mixers/qsa/units.py:160-166`,
shared by the target and the MTP head) becomes a tenant: the whole table at a fixed offset of R (contiguous by
position, so `qsa_index`'s addressing is unchanged), its rows [0, n) held, n the longest live row's end plus W; rows
are filled on growth from a pinned host master copy built on the CPU as today (bits identical). gqa's `rope@1` /
`qk_rope_kv@2` table stays a provider static (moving it changes every rope provider's contract: deferred, §9; 32 MiB
more at 262K than at 131K).

**D6 — Give-back on an idle rule.** A tenant's target is what its live rows need (D3, D5) rounded up to W; held bytes
above the target are released once they have stayed above it for `qsa.hold_idle` seconds (default 10 s, set from the
agent trace's turn gap at step 6 and recorded; 0 gives back at once). A conversation resumed within it finds its
hold: its mirror pages are refilled (D3), but no expert churns. A row's release never waits for the timer to drop its
mirror table rows (the epoch invalidates them at once).

**D7 — Host-placed state keeps one sequence's tokens where no device paged pool bounds it** (core, ≈ 2–4 lines).
`Ledger._pin_paged` sizes host-placed paged state at H = min(the device paged pools' tokens, `max_seqs ×
max_model_len`, what the host holds) (`core/holon/core/memory.py:351-384`). Today the staging pool and the device
`idx` bound it at the paged floor (`max_model_len`, one sequence). With both gone (D3, D4) nothing would bound it, and
the offload cards would pin twice the host KV (+4.0 GiB at 262,144, `max_seqs` 2). The rule becomes: the device paged
pools' tokens, **or the paged floor (`paged_min_tokens`) where there is none**. General (no kind named), proven on the
toy kind (`core/tests/test_payloads.py`: a host-placed paged spec with no device paged pool pins the floor).

**D8 — `qsa.tables`: `auto` (arena where a store lends and the KV streams), `arena`, `fixed`** (today's pools, the
identity tests' arm and a manual override). Locks record `auto`'s choice only if a tune pins it.

**D9 — The locks.** On the RTX 4090 and 5080 the tune runs at `--max-model-len 262144` (`qsa.kv=auto` streams; D12 of
long-context: the first rung that passes bar 2), with today's lock's drafting (k, subset) and `qsa.cache_tokens`; the
RTX 3090 relocks at 262,144 (its arena changes); the RTX 5090 advances (K2 inactive under `qsa.kv=device`). One
propagation round on all four cards; every other history advances on an identical trace (the store with no tenant
lays out as today).

**D10 — Follow-ups** (rfollow's spec, `local/tmp/bundle-b/research/rfollow.md`; coordinator notes 2026-12-15):
- **F1** `ab.SPANS = range(8)` passed as `--spans` (tools/holon_tools/ab.py); the verdict refuses a context with fewer
  spans. The tune's A/B spans must be disjoint from any spans judged later: recorded for K3-k3 (§9).
- **F2** `tune` carries the stored pools only when the class and the drafting (`max_draft_tokens`, `spec.k`,
  `mtp.vocab`, `mtp.vocab_min`) equal the start lock's, else measures them; every snapshot records `headroom_gib`
  (free − the trace's peak) in its meta (not hashed) and logs a check under 0.5 GiB, refusing only where the pools are
  pinned above what the engine sizes for itself.
- **F3** `--draft-options KEY=` deletes the lock's key (core `cli.layered`'s rule, `cli.py:104-109`).
- **F4** the plant `readahead_slot_reused` forces the bad order (request and wait the read-ahead before the hits'
  copies): caught on any file system; one GPU run with `TMPDIR` on a network file system.
- **F5** `tune --prefill-ref`'s arm loads the reference lock's own build (the hub cache at its `source.toml`
  revision, identity-checked; `--prefill-ref-model` overrides); recorded.

## 5. Seams

| Seam | Where | ABI | Proof |
|---|---|---|---|
| Host-placed state bounded by the paged floor where no device paged pool is | `core/holon/core/memory.py` `_pin_paged` | none (behaviour) | `core/tests/test_payloads.py`, the toy kind |
| Arena tenants and holds | `std.tiered` store (shared object, R, hold/release, checks), `moe_resolve.*@1`'s `lend_range` | std contract minor (a new optional method) | std tests on the CPU providers; L0 of `lend_range` |
| Pooled keys host-placed, the mirror | `std.mixers.qsa` (stream specs, mirror tenant, refill), `qsa_index@3` | std contract (new major) | 5(a), L0 |
| Staging lent per step | `std.mixers.qsa`, the store's per-step lending | none | 5(a), the counters |
| QSA's rotary rows | `std.mixers.qsa` units | none | 5(a) |
| Follow-ups | tools, judge | none | their tests |

## 6. Numerics, judge and predictions

- **What changes bits:** nothing. Holds turn hits into misses served by the same kernels from host RAM; the mirror
  and the rotary rows hold the bytes the device pool and the static held; staging moves base. 5(a) and 5(b) check it.
- **Plants** (`judge/holon_judge/planted.py`): `arena_hold_keeps_expert` (a grown hold leaves one occupant mapped: its
  slot is then written by the mirror and read as weights) and `mirror_no_refill` (an epoch change does not refill the
  row's mirror pages) fail 5(a); `staging_lent_short` (the lent range one block short) fails at the provider's bound.
- **Locks:** the RTX 4090/5080 locks are new at 262,144 (tune; L2 in the reference form on `v1-qwen3_5` and `v1-long`,
  snapshot ×3, approval delegated for a passing verdict); the RTX 3090's trace moves (arena size), approved the same
  way; the RTX 5090's and every other history's advance byte-identical (prediction: 27+ advance unattended).

## 7. Memory fit (per card, computed; measured at bar 6)

At rest (no row past the dense limit), against today's lock's context tables:

| card | today's lock: pooled + staging + rotary (QSA's, gqa's) + maps | new lock at 262,144, at rest | arena gained |
|---|---|---|---|
| RTX 4090 (131,072) | 176 + 136 + 32 + 32 + 6 = 382 MiB | rotary gqa 64 + maps 12 + mirror 0 + QSA rotary rows held ≈ 0 = ≈ 76 MiB; host +352 MiB pinned | ≈ +306 MiB (≈ 290 slots) |
| RTX 5080 (131,072) | 382 MiB | ≈ 76 MiB | ≈ +306 MiB |
| RTX 3090 (262,144) | 352 + 272 + 64 + 64 + 12 = 764 MiB | ≈ 76 MiB | ≈ +688 MiB |
| RTX 5090 (262,144, device) | — | unchanged | 0 |

During one 253,952-token request: mirror ≈ 352 MiB + QSA rotary rows ≈ 64 MiB held, staging ≤ 272 MiB lent in
staged steps only: ≈ the opt-in's fixed tables in prefill, 272 MiB more slots in decode. R's maximum at 262,144:
mirror for H tokens (352 MiB) + QSA rotary (64 MiB) ≈ 416 MiB, inside the tail class of every offload card's arena
(≥ 11 GB). Host: +352 MiB pinned at H = 262,144 (D7), within long-context §7's host table's headroom.

## 8. Core lines, tests and steps

**Core lines.** Today 5,861 of 6,000; the end must leave ≥ 60 (≤ 5,940). Nominal: D7 2–4; nothing else touches core.
At bundle A's 2× seam ratio: ≤ 8, ending ≤ 5,869. Rule: if the count passes 5,900, the lead escalates before adding
more, first with genuine simplifications (rcore's list, `local/tmp/bundle-b/research/rcore.md`: dead `Pool.base`,
`capacity_dev`, `Pool.copy`, `resize`, test-only helpers).

| Test | Catches |
|---|---|
| `core/tests/test_payloads.py`: host-placed paged state with no device paged pool pins the paged floor | D7 (twice the host KV) |
| std tests (CPU providers): a hold grows at a first resolve, unmaps the range's occupants, its slots never re-enter an empty stack or a lend until two steps after release; `lend_range` against `lend_tail` at hi = limits; the materialize check refuses an R that starves staging | D2 |
| `plugins/tests/test_qsa_stream.py`: 5(a)'s trace, one module-scoped pair of engines (arena, fixed), plants | D1–D6 |
| `plugins/tests/test_qsa_kernels.py`: `qsa_index@3` mirror write against the oracle; `lend_range` in the expert_io L0 | kernels |
| tools/judge tests per D10 (each extends an existing test; rfollow's table) | F1–F5 |

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | The bimodality: per-span counters, nsys slow vs fast (running); §2 rewritten | bar 7 | 0.5 |
| 1 | Core D7 + toy; `std.tiered` tenants, holds, `lend_range` (contract, oracle, CPU provider, expert_io) | core and std tests | 2 |
| 2 | QSA: host `idx`, the mirror, `qsa_index@3`, staging lent, rotary rows; `qsa.tables`; 5(a) | 5(a), plants | 3 |
| 3 | Triton providers; L0 on sm_86/89/120, memcheck; FN 32K decode check (shared `qsa_triton`) | 5(c) | 1.5 |
| 4 | Qwen4 on the RTX A5000: 5(b), bar 6's ledger, the 253,952 request; panel code review | stop: exact | 1.5 |
| 5 | D10's follow-ups (a separate builder, parallel to 1–4) | bar 8 | 1 |
| 6 | Propagation round at the final head: new locks on the RTX 4090/5080 (262,144), the RTX 3090 relock, every other history; `qsa.hold_idle` set from the agent trace | `check_locks --release` | 2 |
| 7 | Acceptance: bars 1–4, 6, 10 on their cards; suite time; README | the speed table | 3 |

## 9. Risks and deferred items

- **R1 — first-resolve ordering for holds:** a tenant writing into R before the step's first resolve (a QSA layer ahead
  of any MoE layer) relies on the loan's rule that nothing reads a lent range's experts before its first resolve;
  panel A to check against the store's fences (copies landing in the range).
- **R2 — hold churn on agent traces:** D6's timer is the lever; bar 4 measures it.
- **R3 — the refill on epoch changes:** a publish swap of a long row refills its mirror (≤ 352 MiB); only concurrent
  identical long prompts swap.
- **R4 — the bimodality** may be in code K2 touches (the loan, the allocator margin); step 0 decides.
- **R5 — rest-arena prediction:** bar 2's gains rest on the linear slot model; the bimodality's per-span levels can
  mask them at 1K on the RTX 4090.
- **Deferred:** K3-k3 (the next bundle): a vocabulary meeting bar 5 (a) out of sample at any k, with F1's interaction —
  the tune's A/B now reads spans 0–7, so K3-k3's count must exclude 0–7 and its 5 (a) judge spans lie outside them
  (`qwen4-long`'s disjoint spans, or a third tier of candidates); gqa's rotary table in R (D5); the block caches
  elastic (C at rest); a mirror reused across turns keyed by host unit (no refill on a resumed conversation); binding
  host pools near the GPU; VMM.

## 10. Review log

(Rev 0: none yet.)

## 11. Record

(Empty until measured.)
