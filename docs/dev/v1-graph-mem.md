# v1 — Graph memory: an exact price for the start's CUDA graphs, graphs keyed by reach, the forward / tail split

Status: **built and measured on the four cards** (2026-12-12; record §11). Two bars were ruled by the coordinator
after measuring (§1): the RTX 5080's cache gain (+79–91 MiB against +100, accepted) and the RTX 5090's margin (11–17
MiB under its slack, option (a)). Acceptance 4's dense row was re-measured, by a fixed timer and then by decode
steps (§1). D1 (`5f1ee037`), the reach keys and D3 (`73c66a56`), D2's bisection with D4 (`b0c267b5`) and D5
(`bee98cc4`) are built; rev 3 answered the panel's rev 2 review, dropped the two plugin changes rev 2 made for D4 and
added D5, width-1 graphs only where a step can take them (owner, 2026-12-11); rev 4 answers the rev 3 review (§10) and
records S1e's root cause, a pre-existing one (§3, §9); rev 5 answers the rev 4 review and fixes D1's price under a
once-per-stream workspace (S1g). The spikes (§3) ran on an RTX A5000, a development card no bar is judged on.

**Scope.** The executor's startup profile prices the CUDA graphs the start captures (`Executor.state_memory`). The
lookup milestone found it counts memory twice (`docs/dev/v1-qwen4-lookup.md` §9), and that the surplus is what holds
the graphs QSA's planner keys by how far a row reaches, which were captured on first use while serving, outside any
price. This milestone makes the price exact (D1), captures every graph a step can replay at the start and never
captures while serving (D2, D3), and, because covering those graphs soundly costs more than the double count frees,
splits each graph into a forward graph per shape and small tail graphs per sampler variant (D4), so the Qwen4 offload
cards' expert cache grows instead of shrinking, and captures plain-decoding graphs only where a step can take them
(D5). Not in scope: long-context KV streaming (another branch, rebased onto
this one), a cap on graph buckets, PIECEWISE graphs.

## 1. Goal and acceptance (bars fixed before measuring; owner, 2026-12-11)

Each bar is judged at the class's lock on the card of its class (the RTX 3090 on the desktop of the earlier rounds),
branch against `main` (`a748c69c`) on the same card and day.

1. **Memory returned.** Expert cache (`cache_bytes`: the target and head classes' cache slots × their bytes) on the
   Qwen4-35B-A3B MTP locks of the RTX 3090, 4090 and 5080: **≥ +100 MiB** against `main`. Predicted ≈ +270 MiB with D5
   (§6; S1d measured +184 MiB on the A5000 without it); the gain is reported, the bar stays +100 (owner). The RTX 5090
   lock (resident experts): its state pools ≥ `main`'s, predicted ≈ +150–270 MiB (its hybrid's 7 shapes: 21 graphs on
   `main`, 14 forwards and their tails here).
2. **Dense locks not worse.** Every lock's state-pool bytes (the ledger's, recorded by the propagation round) ≥ the
   lower of two `main` starts on the card − 2 MiB (the driver's reporting granule; two starts bound the free read's
   own spread, a display's included). Predicted ≥ `main`'s everywhere: ≈ +90 MiB at the RTX 3090's Qwen3-8B lock (48
   sequences: the double count S3 found there, ≈ 20, and two of every three variants' forwards' execs; panel C m2),
   its pools recorded from the A/B.
3. **Exact.** Every head's snapshot trace byte-identical over 3 runs on the RTX 5080, 4090, 5090 and 3090 (D4 runs the
   same kernels in the same order); `scripts/ci/check_locks.py --release` passes. Snapshot traces stay within QSA's
   2,051-token limit, so the far graphs' outputs are checked by the serve check instead: its output digests (greedy,
   sampled and top-p requests) equal `main`'s on each card for the legs within the snapshot's reach (the crossing and
   4K legs, sampled and greedy-only; `main` captured the same kernels lazily); the full-context leg is run-to-run
   identical on the branch, its comparison with `main` reported, and with the control arm `--keep-width1` (plain
   decoding captured as on `main`) too (owner, 2026-12-12, after S1e: that leg's sampled digest follows the device's
   history through a single-row `cumsum`, §9, so D5 moves it on `main`'s own code).
4. **Decode within noise.** Decode TPOT branch / `main` ≥ 0.99 (≤ 1% slower: one more graph launch a step), median of
   3 ABBA rounds, pooled per card and context as the lookup milestone did (cells reported): Qwen4 at 1K / 4K / 32K
   on the four cards (`bench/offload_ctx.py`, the lock's `max_seqs`), and the RTX 3090's Qwen3-8B lock at its 48
   sequences, depth 0 and 1K (`bench/holon_tg.py --batch 48`, run three times per arm in ABBA order by the step's
   script, the median of the three per-round ratios judged; `holon_tg` itself has no rounds or tolerance; panel C
   n1). Predicted 0.995–1.005.
5. **1K prefill on the offload cards not worse.** Qwen4 1K prefill branch / `main` ≥ 0.99 on the RTX 3090, 4090 and
   5080, judged on the run timer (`prefill_tps`, median of 3 ABBA rounds), the prefill-only pass reported beside it
   (the lookup milestone found it offset 18–40 ms per arm, §9 there). Predicted ≈ 1.05 (S9 there: ≈ 20 ms on a 1K
   prompt per 245 MiB of cache, so +190 MiB ≈ −16 ms of 226–302 ms). Under 1.0, a held arm (the branch with `main`'s
   pools) separates code from memory.
6. **No capture while serving, and the margin is real.** The serve check (§5) on each card: `graphs` unchanged from the
   start's and `graph_misses` 0; the least free device memory over the run ≥ the start's slack; the capture's growth
   equal to its price to 2 MiB (D1 on that card's driver); and at least one replay of a far key, of every sampler
   variant and of every verify width the lock declares. Workloads: (a) `max_seqs` requests at the lock's full context,
   (a′) 2,000-token prompts decoding across QSA's 2,051-token limit, both with greedy, sampled and top-p requests
   (`--sampled`), and (a′) again greedy only at 2 requests (a mixed batch replays its most general variant, so only that
   run replays bucket 2's greedy tails, the crossing key's included; panel C M2); (b) one agent-bench round
   (`/metrics`'s counters after each phase, its VRAM peak against the card's total less the slack); (c) the MTP lock and
   the hybrid's flags, the hybrid on repeated text so its lookup drafts reach the wide widths (`--repeat 64 --requests
   1`: the hybrid drafts wide with one request running); (d) once on the RTX 5080's Qwen3.8-Flash-Next and GLM-5.3-Flash
   locks (both key QSA / DSA by reach; their pools' change predicted in §6); (e) D5's edge leg (`--edge`) on each Qwen4
   lock: replies of one and two tokens, a prompt to the context's end, prompts whose last step is one token (the step
   budget's plus one, and one adopted whole from the prefix cache), stop tokens, JSON and strict-schema constraints,
   greedy and sampled, on random prompts (drafts rejected); and the plant `k_zero_undeclared` (a policy answering a 0
   its `ks()` does not declare) must show `graph_misses` > 0 with nothing captured and least free ≥ the slack. **It must
   fail on D1 alone**, on least free below the slack as well as on the count: shown on the A5000 with the RTX 3090 lock
   (2 graphs captured, least free 241 MiB against 256), and once on the RTX 3090. The margin (least free − slack) is
   reported per leg beside the other processes' device memory, compute and graphics, at the least-free moment (a
   desktop's display: panel C m2).
7. **Core.** The toy kind proves D2–D4's contract (`core/tests/test_block_seams.py`); core ≤ 6,000 lines; no model,
   mixer or format name in core; `run_all.sh` and the full suite (GPU-sharded) green; the panel's code review clean.
8. **Reported, no bar:** start time (the profile captures every graph; the lock with the most, the RTX 5090's hybrid,
   and the GPU suite's `--durations`), the graphs' memory per lock.

**Stop rule (owner).** If D4 breaks byte-identity, or the measured cache gain comes in under +100 MiB, stop and
report before going further.

**Ruling on acceptance 1 at the RTX 5080 (coordinator, 2026-12-12, after measuring; the coordinator relays it to the
owner, under the owner's stop rule).**
- **Measured:** the RTX 5080's Qwen4 lock gains +79 MiB of expert cache (and +91 in a second start; starts vary by
  ±12 MiB). That is under the +100 MiB bar. The RTX 3090 gains +155 MiB and the RTX 4090 +149 MiB.
- **Ruling:** accepted. The +100 MiB figure was an estimate of the gain, not a guard against regression. The branch
  removes the double count completely on every card: the price equals the capture's growth, 88 MiB on all three.
- **Why the 5080 gains less:** `main`'s double count is smaller there.
  - `main`'s profile peak is 494 MiB against the branch's 412. On the 24 GB cards it is 810 / 806 MiB against 632.
  - `main`'s capture grows 122 MiB against 174 MiB on the 24 GB cards.
  - The 5080 lock lends 386 MiB of the expert cache to activations (`moe.lend_peak`, `moe.loan_fixed_mib`), which
    leaves less of a non-graph peak to count twice.
- **Everything else on the 5080 passes:** no capture or miss while serving, least free ≥ the slack, and digests equal
  to `main`'s.
- **The RTX 5090** (its bar: pools ≥ `main`'s) gains +79 to +98 MiB of pools over its serve-check starts, above its
  bar but under the +150–270 MiB predicted. `main`'s profile peak there is 1,461 MiB against the branch's 1,354:
  §6 overestimated `main`'s double count on the hybrid lock.

**Ruling on acceptance 6 at the RTX 5090 (coordinator, 2026-12-12): option (a), after a time-boxed search for a
local fix.**
- **Measured:** the hybrid lock's least free memory falls 11–17 MiB below its 772 MiB slack in the 4K, full-context
  and edge legs. Nine branch starts measured −0.4 to −17 MiB. Nothing is captured and no step runs eagerly while
  serving. The reserve holds with at least 755 MiB free, so there is no OOM risk.
- **Where the extra memory goes** (`local/tmp/graph-mem/diag/step_mem.py`; it records the allocator's segments at
  the serving base and at each new reserved high):
  - The peak is an eager prompt step of 8,192 tokens over two rows. No graph runs in it, and no candidate from the
    escalation is involved: no wide verify widths, no lookup buffers, and no sampler workspace sized by rows ×
    vocabulary.
  - Both trees allocate the same peak in that step: 1,033.9 MiB.
  - The caching allocator maps different amounts for it:
    - the default stream's segments grow by 1,146 MiB on the branch and by 1,126 MiB on `main`;
    - a side stream grows by 62 MiB in both.
  - In total that is 1,206–1,208 MiB on the branch and 1,186–1,188 MiB on `main`. The profile measured 1,186 MiB,
    so `main` serves within it.
  - So the 20 MiB is fragmentation in the default stream's segments under the branch's start layout. It is not an
    unprofiled allocation.
  - The start then varies the margin by up to ±16 MiB.
- **Status:** a pre-existing undercount of the activation profile. `platform.peak_memory` counts the allocator's
  mapping from an emptied cache on the profile's minimum pools, not on the layout serving starts from. The mechanism
  is old; the 20 MiB is the branch's layout, and another lock may measure more or less. `main`'s double count used to
  cover it. It is no local fix with a test.
- **Follow-up:** profile the worst step on the served layout (after the pools and the graphs), or add a measured
  fragmentation allowance to the slack (here at least 20 MiB, plus the start's spread).
- **Records:** `local/tmp/graph-mem/cards/out/rtx-5090/inv/` and `inv2/`.

**Acceptance 4's dense row: the timer changed, the row re-measured (coordinator, 2026-12-12).**
- **The old measurement:** the RTX 3090's Qwen3-8B lock at 48 sequences, 6 ABBA rounds of `bench/holon_tg.py` (5
  repetitions each), branch / `main` of the repetitions' mean. Depth 0: 1.030, 0.974, 1.012, 0.932, 1.040, 1.023,
  median 1.017. Depth 1K: 0.986, 0.974, 0.972, 1.068, 1.000, 0.992, **median 0.989**, under the 0.99 bar.
- **The suspected cause:** `holon_tg` timed decode as B·n / (generate(n + 1) − generate(1)) and drew new prompts for
  each call, so at 1K the two calls' 48 × 1K-token prefills differed. Repetitions 1–2 read 1,993–2,062 tok/s on both
  trees in every round; repetitions 3–5 read 2,050–2,644, in no stable order between the arms (their median ratio
  0.978, against 0.997 for repetitions 1–2).
- **Ruling:** judging on repetitions 1–2 only would change the bar after seeing the results. Instead the instrument is
  fixed (`6bffad32`: both calls of a repetition take the same prompts; the bench runs with the prefix cache off, so
  the prefill is the same work and cancels) and the row re-measured with every repetition, 6 ABBA rounds, the bar
  unchanged.
- **Re-measured** (`tg3`, same card, same day): depth 0 1.024, 0.994, 0.979, 1.012, 0.956, 0.986, **median 0.990
  (0.9897), under the bar**; depth 1K 1.001, 1.052, 0.997, 0.974, 0.998, 1.024, median 1.000, pass. **The suspected
  cause was wrong:** under the fixed timer repetitions 3–5 still spread on both arms, at depth 0 too (2,148–3,353 tok/s
  against 3,121–3,388 for repetitions 1–2), where a one-token prompt has next to no prefill. Repetition 1 reads equal
  under both timers (0.999 / 0.999 before, 1.000 / 1.001 after). The run-start clocks fell to 1,620–1,830 MHz in two
  runs (1,920 otherwise) and the board power from 279 to 214 W over the session, at 75–76 °C: the card's state over a
  long run is the likely source (unchecked). The same code read 1.017 and 0.990 at depth 0 under the two timers.
- **Ruling (coordinator, 2026-12-12): time decode steps.** A third instrument, time-boxed at 2 hours on the same card
  (`local/tmp/graph-mem/diag/tg_steps.py`, not in `bench/`). It ran holon_tg's engine, 48 one-token prompts decoding
  128 tokens, and timed every step that returns a token for every row. Before each repetition the card cooled to 46 °C,
  its idle reading that session (29–155 s); NVML sampled the SM clock, power and temperature every 20 ms. 6 ABBA
  rounds of 5 repetitions, the bar unchanged at ≥ 0.99.
- **Step-timed result: pass.** Branch / `main` decode per round 0.999, 0.998, 1.001, 0.9995, 1.002, 0.999: **median
  0.999** (0.9994; the median step time's ratio 1.000). The repetitions read 3,376–3,412 tok/s on both arms (step
  medians 14.11–14.36 ms). Over the decode the SM clock averaged 1,400–1,811 MHz per repetition (1,686 MHz on the
  branch, 1,685 on `main`), the power 191–232 W, and the temperature peaked at 62 °C. holon_tg's 2,148–3,388 tok/s
  spread does not appear in step times taken from a cooled card.
- **The extra launch's cost, measured directly:** in one branch process at the lock's bucket (48 rows, greedy), the
  forward and tail graphs replayed back to back against one graph captured over the same step (`Executor._decode`).
  20 alternating blocks of 200 replays per run, CUDA events. The pair took 13,678–13,687 µs a step, the fused graph
  13,676–13,683; pair − fused per run median −2.8 µs (−6.5 to +0.1). No device-time cost is resolved, against a
  14 ms step.

## 2. What the code does today (`main`)

- `state_memory` (`core/holon/core/executor.py:237–266`) materializes minimum pools, profiles the worst step's
  activations, then captures each variant's graphs at its largest bucket only and adds `platform.reserved_growth`
  (`core/holon/core/platform/__init__.py:185–196`): the allocator's growth, plus `copies` (all graphs / profiled
  graphs) times the device memory that went outside the allocator. It then drops those graphs and reads free memory.
- `capture_graphs` (`executor.py:353–364`) captures every bucket × width × sampler variant at the padding slot,
  start 0. `Graphs.run` (`platform:349–374`) captures any key on its second use, so a key first seen while serving is
  captured then.
- QSA's indexer keys its graphs by `dense` = every row within `dense_limit` (`std/holon_std/mixers/qsa/units.py:62`);
  at start 0 every capture is dense, so the sparse graphs are captured while serving (the S1 run below: 2 graphs at
  the first 4K step).

## 3. Spikes (RTX A5000, the RTX 3090's Qwen4 lock; records in `local/tmp/graph-mem/`, not evidence)

- **S1, main's parts.** Profile: 6 graphs (bucket 2 × widths 1, 3 × 3 variants), allocator +106 MiB, outside +128
  MiB, `copies` 2 → estimate 362 MiB. Dropping them gives back 86 MiB of the allocator's (20 MiB stay: workspace
  blocks) and **none** of the 128 outside. The start's capture of 12 graphs then grows device use by 220 MiB (pool 92,
  outside 128). Serving 2 × 33,728-token prompts captures 2 more graphs (sparse, greedy, width 3); least free 379 MiB,
  slack 256.
- **S3, the cause** (plain torch graphs of elementwise kernels): the driver keeps a destroyed graph's exec memory and
  gives it to the next captures. So the free read after the profile already shows the profile's execs and pinned
  workspace (128 + 20 MiB), and the estimate counts them again: the double count is one profile set, 142 MiB here
  (362 estimated, 220 grown), not code loaded once per bucket; ≈ 20 MiB at the RTX 3090's Qwen3-8B lock (48
  sequences: 330 estimated, 310 grown). The lookup record's "362 → 86 MiB with the code loaded first" measured the
  driver reusing those execs: priced at 86, the start would overrun its price by 134 MiB. (S3's per-node figure was
  not kept; fitted to this lock, `main`'s 6 kept graphs and S1c's 24 give ≈ 21 MiB a graph, ≈ 12 KiB a node.)
- **S1c, D1 and near / far keys.** The profile prices all 24 graphs (12 near, 12 far) at 92 MiB, and the capture grows
  by 92 MiB; nothing captured or eager while serving; least free over 2 × 33,728 tokens 271 MiB against the 256 MiB
  slack. Net of the 142 MiB double count removed, the execs of 12 more graphs cost the expert cache **112 MiB**
  against `main` (pools 19,868.7 → 19,756.7 MiB): sound, and worse for the Qwen4 offload cards, so it does not ship
  alone (owner).
- **S5b, where the nodes are.** A Qwen4 step is 1,616–1,927 device launches; its forward (inputs, trunk, logits)
  1,584–1,604 of them for every sampler variant; the tail (sampling or verify, rewind, the MTP drafter) 32–323. (Its
  exec-memory readings are void: captured after the full graphs were dropped, the forwards reused their execs.)
- **S1d, the D4 prototype** (rev 2's D2–D4; `main` the same day, same workload: 2 × 2,000, 4,096 and 33,728-token
  prompts, 60 tokens each). The start captures 38 graphs: 8 forwards and 30 tails (the near forwards' tails for the
  MTP sub-steps near and far, §4 D2). Price 92 MiB; serve check pass: nothing captured or eager, least free 287 MiB
  against 256, the crossing leg included. Expert cache **19,734.3 MB against `main`'s 19,541.3: +184 MiB**; `main`
  captured 1 graph in the crossing leg and 2 by the 4K one (least free 379 MiB: its surplus). D1 alone (`5f1ee037`):
  +141 MiB, but 2 graphs captured while serving and least free 241 MiB, under the slack.
- **S1e, D5** (`bee98cc4`; the same workload, `--sampled --decode 48`, 3 requests a leg). The start captures 22
  graphs (4 forwards, 18 tails), price 88 MiB, capture grown 88.0; expert cache **+265 MiB** against `main`. The edge
  leg (13 requests): nothing captured or eager, least free 261 MiB against 256; the plant `k_zero_undeclared`: 19
  steps eager, nothing captured, least free 265 MiB. Qwen4's snapshot byte-identical to `main`'s (`55a85b16…`).
  **Leg 3's digest moved** (33,728-token prompts; `main` and D4 `ec52cce3…`, D5 `d2ccceba…`, each deterministic over
  repeats): not D5's code — D5 with D4's pools to the byte (81 MiB held before the start) and the same start
  residency still gives D5's, and D5 capturing width 1 again gives D4's; the step plans and the store's residency are
  identical step by step until request 7's first token, sampled at temperature 1 in its eager last prompt step (one
  token id apart). So an eager long prompt step's bits depend on what the start captured before it (graphs never
  replayed): a history dependence on `main`, a pre-existing finding (owner: acceptance 3's digest clause narrowed to
  the legs within the snapshot's reach; one time-boxed root-cause attempt, §9).
  **Root cause** (the time-boxed attempt): the logits of that step are equal to the bit in both arms (a hash of the
  target's `lm_head` output, then of the sampler's inputs: logits, slot, seed, position, temperature 1, no filter);
  the token is not. The sampler's draw (`std/holon_std/sampling/sampler.py:57–61`) takes `q.cumsum(-1)` over one row
  of the vocabulary (248,320), and torch 2.11's CUDA `cumsum` over one long row is not deterministic: 20 distinct
  results in 20 runs on the A5000 (151,936: 12 of 20), against 1 for two or eight rows of the same length, for one row
  of 65,536, and under `torch.use_deterministic_algorithms(True)` (`local/tmp/graph-mem/diag/cumsum_det.py`). A
  scan's last bits then move the inverse-CDF draw across a boundary (ids 201,110 / 201,109). Not an uninitialized
  read and no alignment-keyed kernel choice: a single-row device-wide scan whose partial sums combine in an order
  that depends on timing, which the engine's repeats reproduce per arm. Batch-1 sampled steps anywhere (graphed or
  eager, `main` included) carry it; greedy ones do not (snapshots unaffected). Follow-up, §9.

## 4. Decisions

- **S1g, the hybrid's flags on this lock** (panel C rev 4 minor 3: the wide widths before the RTX 5090;
  `--max-draft-tokens 6`, `cost_k`, `drafters.hybrid`, `spec.cost` 1.22, `--repeat 64 --requests 1`): widths 3 and 7
  replayed, nothing captured or eager, but the capture grew 108 MiB against a price of 88: one 20 MiB segment of the
  profile's graph pool stayed reserved after its graphs were dropped, holding one live block of 8,519,680 bytes
  allocated by a PLE verify step's `key_proj` (`nn.functional.linear`) in the first forward capture and referenced by no
  Python object: cuBLAS's workspace (8 MiB + 128 KiB, its default) for the capture stream. Fixed in D1 (one capture
  stream, warmed up on); `core/tests/test_block_seams.py::test_graphs_leave_no_segment_in_their_pool` fails without it
  (a 20 MiB segment left in the pool). Records `local/tmp/graph-mem/ab/sm_c_hybrid.json`, `sm_cs_hybrid.json`, diagnosis
  `local/tmp/graph-mem/diag/hy_*.py`.
- **S1f, rev 4's arms** (`42fc7d96`; the same lock). Greedy only, 2 requests: the 2,000 and 4,096-token legs'
  digests equal `main`'s (`20677d8d…`, `7d1111b6…`; `main` captured 2 graphs in the 4K leg, the branch none), the
  crossing key replayed. `--keep-width1` (38 graphs, price 92 = growth): the 33K sampled leg's digest is `main`'s
  (`ec52cce3…`), as S1e found. The edge leg's adopted prompt: 257 tokens, 256 adopted, one computed; margin 7 MiB
  over the slack (least free 263 MiB; 27 MiB under `--keep-width1`'s sampled legs).
- **D1 — price what the graphs hold beyond the free read** (`5f1ee037`). The profile captures every graph the start will
  (`_profile_graphs` → `_capture`) and `platform.held_memory` prices what dropping them gives back: the pool blocks the
  allocator frees, and the outside memory the device gets back. What stays — exec memory the driver keeps, workspace
  blocks, code — is in the free read that follows, so it is not counted again, and the start's capture then reuses it.
  Exact if a driver frees execs (given back, priced) or keeps and reuses them (S3); a driver that kept but never reused
  them would under-price by the exec set, so the serve check compares the capture's growth with the price on every card
  (acceptance 6). `held_memory` collects garbage before its second read (a cycle holding a capture-time tensor would
  hold a segment). **Every capture runs on one stream per device, its warm-up too** (`platform.Graphs`; rev 5, S1g): a
  library's once-per-stream object made inside a capture — cuBLAS's workspace, 8.1 MiB, at the first matmul on the
  capture stream — lands in that graph pool and holds its segment for good, so dropping the profile's graphs gave back
  20 MiB less than they held, and the start, whose pool cannot reuse it, grew by 108 MiB against a price of 88 (seen
  under the hybrid's flags; the MTP lock's start priced exactly, for a reason not pinned).
  Warmed up on the capture's stream, it is made outside any pool, in the free read. On `main` the same leak sat under
  its double count. Cost: the profile captures every graph instead of the largest bucket's (S1c: 24 graphs, profile 3.6
  s and capture 3.2 s against `main`'s 1.0 and 1.9 s, in a start of minutes). Rejected: loading the code first and
  measuring again (S3: under-prices by the reused execs); keeping the largest-bucket profile with `copies − 1` (assumes
  every bucket's execs and pool tail match; S1 measured a 6–10 MiB pool tail from bucket 1).
- **D2 — capture every key a step's reach gives, found by bisection.** A planner may key a graph by how far a step's
  rows reach (QSA's dense or sparse), and a drafter's sub-steps reach further than the step's rows (`_substep`: by
  width + q + lookahead), so near QSA's limit a step's own key is dense and its sub-steps' sparse (rev 1's near / far
  pair missed it: with MTP k 2, starts 2,045–2,048, at least one eager step per request decoding across 2,051;
  panel A, B). `_reach` plans each bucket × width from the context's start (0) and its end (`max_model_len − width`)
  and bisects every interval whose ends' keys differ, so it finds each key whose parts change at most once as the
  reach grows (≈ 2 × log₂ L plans per change, each with the planners' host staging, no device work: 3 keys in 24
  plans at the band above; panel A nit 5). The contract
  (`GraphKeyed`): a key depends on reach only through the step's farthest row, and as that grows no key part returns
  to an earlier value. A planner outside it costs speed, not memory (D3). Planned far, the rows still run from 0 on
  the padding slot (`_context(..., run_from=0)`): only the planners see the far starts (`start_upper` is an upper
  bound already, `api/batch.py:131`), so the padding contract is unchanged — run far, the n-gram lookup's padding
  history (−1s) drafted −1 into the embedding. A key None at start 0 leaves the engine eager, as on `main`; None
  further out leaves only those steps eager, uncounted (panel A m2). Rejected: reserving the far graphs' measured need
  and capturing on first use (the same memory, plus a capture stall mid-serve); planners declaring their reach
  regimes (an ABI addition, and core would still apply the sub-step offsets); QSA choosing dense per row on the device
  as DSA does, so it has no reach key (its dense path runs through gqa: every QSA lock's numerics would change, and a
  future reach-keyed planner would still need D2).
- **D3 — never capture while serving.** `Graphs` splits into `capture` and `replay`; a graphed step whose keys the start
  did not capture runs `_decode` eagerly (within the profiled reserve: the worst step includes an eager step of every
  slot's decode or verify rows), counted in `stats()["graph_misses"]`, the first one logged. A forward hit with a tail
  miss runs `_decode` whole too: the step's planners' device metadata is prepared inside the forward graph, for the
  context it was captured with. Only the three `_VARIANTS` sampler params are captured (`Sampler.variant`'s docstring
  says so): a sampler whose variants differ runs those steps eagerly (on `main` it captured them on second use).
- **D4 — one forward graph per shape, tail graphs per sampler variant.** A graphed step replays two graphs:
  - **forward** `(rows, width, *planner keys)`: `_prepare`, the trunk, the head's fp32 logits;
  - **tail** `(forward key, sampler variant, *sub-step keys)`: the logits processor's masks, verify or sample, `_store`,
    the rewinders, the drafter's run; it returns the tokens and accepts, as today.

  The masks are applied at the tail's head, so the forward is design §7.4's `launch_forward` and §7.3's host input
  (masks) lands between the two. A step replays its forward then its tail, nothing between them; the eager path and a
  miss run `_decode` = `_tail(ctx, *_forward(ctx))`, the same code in the same order.

  *What crosses from forward to tail.* Device memory only, through three rules (panel A B1, M2, M4; B M2):
  1. **Liveness.** The start captures each forward and right after it its tails, with the forward's step context; the
     forward's outputs (`h`, the logits: no hand-off buffers, no copies) and everything it left referenced (a
     planner's `prepare_device` tensors, a module's saved state) stay referenced until its last tail is captured, so
     no tail allocates over them; once they are dropped, later captures reuse their pool blocks, and at replay
     nothing runs between a forward and its tail (the private pool's sharing rule, as `main`'s graphs already share
     temporaries). `Graphs.capture(keep=False)` returns the forward's outputs without holding them.
  2. **Values.** Capturing launches nothing, so every capture replays its graph once (main's `run` did too: it also
     uploads the graph at the start, inside the price, panel A m1), and the forward is replayed before each tail's
     warm-up, which reads what it wrote.
  3. **Context.** A forward's other tail keys (its sub-steps planned far, D2) are captured with the forward's context
     and only `substeps` replaced: sub-steps are prepared inside the tail (`_prepare_substep`), while the forward's
     planner metadata must be the forward capture's. (`_graph_plan` plans the whole step again for each such start
     and keeps its sub-steps only: plans with the planners' host staging, a few per forward at the start; panel A
     nit 3.)

  *What must not cross: host state* (the tail rule, stated once in `holon.api.decoding` and referred to from
  `Rewindable.rewind`, `Drafter.run` and `BuildCtx.shared`). A forward is traced once and its tails several times,
  each after the previous tail's warm-up, so what a tail runs may read host state the forward left but never consume
  or advance it. Rev 2 changed two plugins for it; writing their tests showed neither path reaches a graph, so rev 3
  reverts both (panel B minor 2 is moot):
  - PLE's rewind clears `_wide`, a verify step's conv output when its tokens exceed the static buffer
    (`qwen4_exp/units.py:206`); the buffer holds `max_verify_tokens` + a row (`units.py:163`), every graphed verify
    step's tokens, so a graphed rewind always reads the static buffer and `_wide` is None there.
  - The tiered store defers a call's demotions and joins its moves at the step's last group (D8t), an auxiliary
    group's under a drafter whose head has experts; but that path needs exclusive tiers (`moves_async`), and
    exclusive tiers take no auxiliary model's experts: `moe.ram=fit` refuses them (`std/holon_std/tiered/store.py`,
    `before_materialize`), and a set share now does too where it turns exclusive (`_tables`; panel A rev 3: a
    share naming only an auxiliary class, `moe.ram=aux.<class>=0.5`, passed both guards and would have joined in the
    tail graph, failing the capture at the start; `holon serve` falls back to no speculation on the error, as for
    `fit`; `plugins/tests/test_aux_models.py`), so the step's last store call is the target's, inside the forward.

  Why: S5b — the forward is 83–98% of a step's nodes and does not depend on the variant. Qwen4 at `max_seqs` 2: 8
  forwards of ≈ 1,600 nodes and 30 tails of 32–323, ≈ 19,000 nodes, against ≈ 46,000 for the same keys as full graphs
  and 12 full graphs (≈ 21,000) on `main`; S1d measured the result. Rejected: tails keyed without the forward's key (a
  tail bakes in its own forward's capture-time addresses); static hand-off buffers (redundant under rule 1, a copy a
  step and up to 29 MB at Qwen3-8B × 48 taken from the pools; panel A M4, B M2, C M4); holding each forward's outputs
  for good (Σ rows × vocab per forward: 82 MB at Qwen3-8B's 8 buckets); a device-side branch over sampler variants (a
  vocabulary sort in every greedy step); a core hook at the forward's end for shared objects (an ABI addition where
  the one plugin that needs it can join on its own, knowing its target's groups).
- **D5 — width-1 graphs only where a step can take them** (owner, 2026-12-11: its own commit on D4). A draft policy
  declares the k it may answer (`DeclaresKs.ks()`), 0 included when it may answer 0; the engine captures plain decoding
  (width 1) for a drafting engine only then, or when some bucket holds no declared width past 1 (`Engine._draft_k`
  falls back to 0 there, `engine.py:336–345`; a prompt's last step may have fewer rows than its k was asked for, so
  then every bucket gets width 1). The declaration is the policy's, from its own options: `std.spec.fixed_k` declares
  0 with `spec.fallback` (its table already holds k 0 where a row says so; it answers 0 only there and on its
  fallback, `fixed_k/plugin.py:37–43`); `std.spec.cost_k` never answers 0 (`cost_k/plugin.py:63–69`); a policy that
  declares nothing may answer anything from 0 up, as before. No lock sets anything by hand. A k answered but not
  declared runs eagerly, counted (D3; the plant `k_zero_undeclared`).

  *The steps a policy's k does not decide* (owner: each path cited; none forces a zero-draft step):
  - a reply's last token, and the context's end: `Scheduler._ready` leaves a row at `max_tokens` or the context out
    of decode steps (`sched.py:163–166`, `_at_limit` 184–187); a decode step gives every row 1 + k tokens
    (`sched.py:179`), the context's end capping only what it reserves (`sched.py:176`) and, on the device, how many
    drafts stand (`executor.py:735`): the width is the step's k;
  - constrained requests (JSON schemas, strict tools, `tool_choice` required: `grammar.constraint@1`): a request
    waits out of decode steps while its constraint compiles (`sched.py:165`); its masks apply in the tail at the
    step's width; `cost_k` drops to its narrow k (declared) for one (`cost_k/plugin.py:64`);
  - stop sequences: on the host, after the step (`engine.py:720–722`);
  - the first step after a prompt: its last prompt step asks the policy for k (`sched.py:152–159`) and runs eagerly
    with its prompt — except a last step of one token per row, which is as uniform as a decode step: it drafts k
    after it, so it is not the width-1 graph (k 0) it would replay; it now runs eagerly as its prompt does
    (`executor.py:456–458`; before, it replayed the width-1 graph with k 0 baked in for a drafter without sub-steps,
    and missed, or on `main` captured, for one with them). The next step's k is the policy's;
  - a rewind after rejected drafts: the next step's k is the policy's (`fixed_k`'s fallback counts steps without a
    real draft, `fixed_k/plugin.py:49–51`).

  Why: Qwen4's MTP locks (`fixed_k`, no fallback) never take width 1, yet `main` and D4 capture its forward and tails
  for every bucket and reach key (S1d: 4 of 8 forwards and 12 of 30 tails, ≈ 80 MiB of execs). Rejected: a per-lock
  setting (the policy knows); dropping width 1 for every drafting engine (a fallback policy answers 0 by design).

## 5. Core seams (today → change), under the generality rule

- `platform.reserved_growth(device, fn, copies)` → `platform.held_memory(device, fn)`: `fn` returns what holds the
  memory; nothing model-specific. `bench/ledger.py` follows it.
- `Graphs.run` (capture on second use) → `capture(key, fn, keep=True)` (warm up, capture, replay once; returns the
  outputs, held for `replay` only if `keep`), `replay`, `in`.
- `capture_graphs` / `_capture`: per bucket × width, `_reach` (bisection) → `_forward_and_tails` (D4's three rules);
  `_graph_key` returns the (forward, tail) keys; `_decode` = `_tail(_forward)`.
- `Executor._context(..., run_from=None)`: the start a capture stages, apart from the plan's.
- `stats()["graph_misses"]`; docstrings state the contracts: `GraphKeyed` (reach), `Sampler.variant` (the captured
  params), `Rewinder` and `Drafter.run` (run in the tail: read what the forward left, never consume it); the API's
  "the step's graph" wording (`decoding.py`, `model.py`, `batch.py`) and design §7.4 updated. ABI unchanged (no
  signature).
- D5: `Engine._widths` returns 1 + each declared k, 0 included (every k from 0 without `ks()`; (1,) without a
  policy); `Executor.fit_k(rows, k)` is the one rule for the k a step verifies (k where its rows fit
  `verify_tokens`, else the widest declared k that does, 0 the floor), used by `Engine._draft_k`, and the executor
  adds width 1 once where some bucket's floor is 0 (panel B minor 1); `launch` graphs a step only if its k is its
  width − 1; the first miss's log names its rows, width, keys and whether its k was declared; `DeclaresKs`'s
  docstring; `fixed_k.ks()` adds 0 with a fallback, `cost_k.ks()` states it never answers 0. **A contract change
  without a signature change** (panel B minor 2): before, `ks()` implied 0; now a policy declares it. A policy
  written to ABI 1.11 that answers an undeclared 0 runs those steps eagerly, counted (`graph_misses`): speed only,
  no output change, so no ABI bump; design §4.5 records it (step 4).
- **Toy proof** (`test_streams_and_block_state_from_cuda_graphs`, one run): the toy sum planner keys its graphs by
  whether a step reaches past 64 and past 128 tokens — three regimes bisection must find (near / far only misses the
  middle one: shown) — and by a band of 205–208 tokens outside the contract, which no plan finds: those steps run
  eagerly, counted, and nothing is captured while serving; each forward has its three tails; the sum's rewind reads
  the forward's `prepare_device` tensor (`first`); the greedy output equals a model-only build's and a seeded
  top-p request's the eager engine's. The profile's price equals the capture's growth to 2 MiB. On `main`: 2 graphs
  captured while serving; price 54 MiB against 26 MiB grown. D5: the run's policy never answers 0 (`spec.fallback`
  0), so no bucket has a width-1 graph, and a prompt whose last step is one token (65 = 64 + 1) misses nothing (one
  miss with `launch`'s k check dropped: shown).
- **Real drafters:** rev 2's two GPU tests are dropped. The tiny Qwen4 one needs a fixture only the golden venv writes
  (`FN_TINY_GGUF`), and has no CUDA kernel to run on: the GDN kernel takes no 32-wide key head (the tiny model's) on the
  GPU (`no kernel for gated_delta_rule@1 … head_k_dim 32`), so it cannot be kept skipped for the gates either (panel C
  m3: recorded, not met). The toy's three regimes plus the serve check's crossing leg (a′) on every Qwen4 lock cover the
  band; the store one has no reachable path to test (D4). The GPU spec tests (MTP, hybrid, DFlash, n-gram, GDN rewind)
  run every tail.
- **The serve check** (acceptance 6): `bench/serve_memory.py` runs `holon serve`'s own configuration for a model (its
  lock, the derived host budget and slack) in process under a workload (R requests of C-token prompts, D tokens each;
  `--sampled`: greedy, sampled and top-p by request) and records the start's graphs, their price and the capture's
  growth, `graphs` and `graph_misses` after each leg, NVML's least free memory (2 ms) against the slack, a digest of
  each leg's output tokens, the replays per graph key and the keys never replayed, the expert cache's size, the
  profile's `memory_note` and other processes' device memory at the start (panel C m3, m4). `--edge` adds D5's leg,
  `--plant` runs under a plant and inverts the miss check; `--repeat B` tiles a B-id block (the hybrid's wide widths);
  `--keep-width1` captures plain decoding as `main` does (the 33K leg's control arm). The edge leg's adopted prompt is
  a whole number of the prefix cache's blocks plus one token, so one token is computed (`prefix_tokens_saved`
  recorded; 16n + 1 adopted only 256 of 288 under Qwen4's blocks); the margin and the other processes' memory,
  graphics included, are recorded at the least-free moment (panel C rev 3 m1, m2, m4). It builds serve's configuration
  through `cli._main` with `cli.engine_process` replaced (private names, named in its docstring).

## 6. Memory fit (16 GB card) and predictions

The RTX 5080's Qwen4 lock (`max_seqs` 2, MTP k 2) captures the same set as the RTX 3090's: 8 forwards and 30 tails.
`main` holds 128 MiB of kept execs + 20 MiB of workspace + its 362 MiB price (510 MiB) where the branch holds its 92 MiB
price + the graphs' execs + the same workspace: S1d measured the cache +184 MiB (≈ +1.0% of the RTX 3090's 18.2 GiB
cache, ≈ +2% of the RTX 5080's). D5 leaves 4 forwards and 18 tails (width 3 only): ≈ 80 MiB more, so ≈ +270 MiB (owner's
prediction); the edge leg measures it. No new static buffer. Host RAM unchanged. The RTX 5080's FN (`max_seqs` 1) and
GLM locks: `main`'s profile already captured every near graph there, so D1–D2 alone are memory-neutral and D4 returns ⅔
of the forwards' execs (predicted + 40–80 MiB each).

## 7. Numerics and judge

No numerics change: D1–D3 change memory and which keys are captured; D4 runs the same kernels in the same order (no
copy); D5 changes which keys are captured, and runs a drafting prompt's one-token last step eagerly (the same kernels
unpadded at one row; with more rows the trace could differ in that step's bits from `main`'s graph, which the
propagation round would show). Predicted: every trace byte-identical (acceptance 3) and every serve-check digest
within the snapshot's reach equal to `main`'s; the full-context leg's sampled digest may differ, as it does between
`main`'s own starts with other graphs captured (S1e: the single-row `cumsum`), and equals `main`'s under
`--keep-width1`. The serve check is the bite for D2–D3: on D1 alone it records the reach-keyed graphs captured while
serving and the least free memory under the slack (S1d); for D5, the plant `k_zero_undeclared` (predicted: misses >
0, nothing captured, least free ≥ the slack).

## 8. Steps

| step | work | checks | days |
|---|---|---|---|
| 0 | spikes S1–S5b; D1, near / far keys; design rev 1, 2; the D4 prototype measured (S1d) | panel rev N clean | 0.5 |
| 1 | D2 bisection, D3, D4 committed; plugin contracts; tests; `bench/serve_memory.py` | affected tests CPU + GPU; byte-identical snapshot on the A5000 (Qwen4, Qwen3-8B) against `main`; serve-check digests equal `main`'s (stop rule) | 0.5 |
| 1b | D5 (its own commit); the serve check's edge leg and plant | the toy test; the edge leg and plant on the A5000 | 0.3 |
| 2 | per card: acceptance 1, 4, 5, 6 (ABBA, 3 rounds; the D1-only arm once on the RTX 3090, `--sampled`; Qwen3-8B's decode by `bench/holon_tg.py --batch 48` directly, panel C m1) | records in `local/evidence/` | 1 |
| 3 | propagation of every head ×3 on the four classes; `check_locks --release` | acceptance 2, 3 | 1 |
| 4 | docs (design §7.4, plan), full suite, `run_all.sh`, panel code review; rebase | | 0.5 |

## 9. Risks and deferred

- **A plugin leaves host state the tail consumes**, or forks a stream in the forward and joins it in the tail: the
  contract (D4) and the two fixes; a fork shows at the start (the capture fails), a consumed value as a trace or
  digest difference. The GPU spec tests (MTP, hybrid, DFlash, n-gram, GDN rewind) run every tail.
- **A driver that keeps execs and does not reuse them:** the serve check's growth-against-price, on every card.
- **A key outside D2's contract** (a part that returns to an earlier value) runs eagerly (D3), counted, not unpriced.
- **Follow-up: the single-row `cumsum`** (S1e's root cause, pre-existing). The sampler's draw and top-p cut
  (`std/holon_std/sampling/sampler.py:53, 57–61`) and the rejection verifier (`std/holon_std/spec/rejection/
  verifier.py:23`) scan one row of the vocabulary per sequence, so a batch-1 sampled step's token can differ run to
  run (one id; seeded requests are reproducible only up to it). Candidate fixes measured on the A5000: scanning the
  row as two (`q.expand(2, -1).cumsum(-1)[:1]`) is deterministic but 0.41 ms against 0.01; a two-level scan (the row
  padded to 1,024-wide blocks, a multi-row `cumsum`, then the blocks' offsets) is deterministic, within 1.7e-7, at
  0.08 ms eager — each a numerics change to every sampled trace and a per-step cost, so its own milestone (owner:
  alignment- or order-dependent cause → recorded, left as a follow-up). Until then a GPU test must not compare a
  single sampled row's tokens over a vocabulary past 65K across runs (panel A rev 4 nit 2; the toy's vocabulary and
  multi-row tests are deterministic).
- **Follow-up: a second source of run-to-run differences, in grammar-constrained requests** (found on the cards,
  2026-12-12, pre-existing). The serve check was run twice per tree on the RTX 3090, 4090 and 5090, and on the
  A5000 with the RTX 3090 lock. It recorded a digest per request, mapped here onto the edge leg's order
  (`bench/serve_memory.py`). A third arm ran the branch twice with the single-row scan made deterministic: one row
  scanned as two.
  - **Every differing request has a fixed seed** (seed 1 at temperature 1 and top-p 0.9, or seed *i* in the main
    legs), or is greedy and batched with one.
  - **The scan explains the full-context leg.** Its sampled request differs between the branch's two runs on the
    RTX 5090. Under the deterministic scan it is identical in both runs, on the RTX 5090 and on the 4090.
  - **Every other difference is in a grammar-constrained pair**, across 24 runs on four cards, under the
    deterministic scan too. On the RTX 3090 and 4090 it is the JSON-object pair, both its greedy and its sampled
    request. On the RTX 5090 it is the JSON-object pair in one of `main`'s runs and the strict-schema pair in one
    deterministic run. On the A5000 it is both pairs in one of `main`'s runs. No unconstrained request moved. A
    greedy request moving means its logits moved, so this source is upstream of the sampler.
  - **`main` has both sources:** `main` against `main` on the RTX 5090 and the A5000, and the same two digests on
    both trees on the RTX 3090 and 4090.
  - **Likely cause (unchecked): grammar compile timing.** xgrammar compiles and vets a grammar on background threads
    (`plugins/holon_plugins/grammar/xgrammar/plugin.py`), and the engine holds a constrained request until its
    processor is ready (`core/holon/core/engine.py`'s `_blocked`). So the step that admits each request of a pair
    depends on wall-clock time, the batches' shapes change with it, and a near-tie argmax can flip.
  - **Next step:** record each request's admission step across runs, or wait for the processor to be ready before
    adding the pair.
  - **Until then:** two processes reproduce a seeded request's tokens up to the scan's last bits, and a constrained
    request's up to its admission timing.
  - Records: `local/tmp/graph-mem/cards/out/<class>/inv/` and `local/tmp/graph-mem/diag/edge86/`.
- **Accepted gap: no CI test of a real drafter's crossing key or of rule 3** (panel C rev 3 m3, rev 4 minor 4): the
  toy drafter has no sub-steps and the tiny Qwen4 has no CUDA kernel (§5). A change to `_reach`, `_graph_key` or
  `_forward_and_tails` is guarded by `test_block_seams.py` (the toy's three regimes) and the serve check's crossing
  leg on a Qwen4 lock only: run it.
- **Deferred:** PIECEWISE graphs; capturing only the variants a deployment uses (all three are reachable by any
  request); a graph-memory budget; a public `cli.serve_config()` for the tools that rebuild serve's configuration.

## 10. Review log

**Rev 1 → rev 2** (panel A correctness, B architecture, C memory / performance / tests). Every finding taken unless
said:
- A B1 (tail warm-ups read uncomputed forward outputs; with `main` never hit): rule 2, every capture replays and
  each tail's warm-up follows a forward replay.
- A M1, B M1 (the near-dense / sub-step-sparse key; every MTP request crossing the limit eager): D2's bisection, the
  contract restated, serve-check leg (a′), the tiny-Qwen4 test.
- A M2 (a tail captured against a context its forward was not): rule 3.
- A M3 (host state crossing: the tiered store's deferred demotions, PLE's `_wide`): the host-state contract and both
  plugin fixes; the store's GPU test. Chose the store's own join over A's shared-object hook (no ABI change).
- A M4, B M2, C M4 (static hand-off redundant; its copy and buffers): removed (rule 1).
- A m1 (no replay after capture: lazy upload outside the price): rule 2. A m2 (a far None disabled all graphs): D2.
  A m3 (exec reuse assumed): growth-against-price per card. Nits: `gc.collect` in `held_memory`; D3 states a tail
  miss runs `_decode` whole; S1c's 112 MiB stated net; over-pricing under `clamp_context` noted as safe (no change).
- B minor 1 (cut at the masks; §7.3 / §7.4 wording): masks at the tail's head; docs in step 4. B minor 2 (captured
  variants narrowed silently): `Sampler.variant` docstring, the first miss logged. B minor 3, C minor (the toy test's
  key layout under D4; no eager path exercised; a D4 hazard unexercised; greedy only): the toy test as in §5. B minor
  4 (serve check: crossing leg, private names): done. B minor 5 (QSA per-row dense): recorded as rejected. B nits:
  tail keys include the forward's for address reasons (D4); `hit` computed once; `staged` → `run_from`.
- C M1 (D4's memory unmeasured; S3's per-node figure unsupported): the prototype measured (S1d); S3's figure
  replaced by the lock fit. C M2 (acceptance 6 could pass vacuously): growth-against-price, replays of far keys,
  variants and widths, sampled requests, the hybrid on repeated text, D1 alone failing on memory. C M3 (prefill
  timer, prediction): acceptance 5 on `prefill_tps`, predicted ≈ 1.05, a held arm on a miss. C M4 (dense leg cannot
  run as written): `holon_tg --batch 48` at depth 0 and 1K. C M5 (far graphs' outputs unchecked): serve-check digests
  against `main` (acceptance 3). C M6 (FN and GLM locks): leg (d). C minors: §6 arithmetic corrected; acceptance 2's
  tolerance now 2 MiB below the lower of two `main` starts on ledger bytes; NVML is device-wide (the RTX 3090
  desktop's display moves it; the serve check's other bars do not depend on it); start time reported; acceptance 4
  pooled per card and context. C nit (RTX 5090 tail sizes): recorded in step 2.

**Rev 2 → rev 3.** No blocker or major from A or B; C's M2 and M3 taken:
- A minor (code the rev-2 items): done (`b0c267b5`). A nit 2 (a range of one start probed nothing): the bisection
  plans both ends of every interval. A nit 3 (rule 3 re-plans the whole step): stated (rule 3). A nit 4: comment.
  A nit 5 (wording "host-only"; regime count): D2.
- B minor 1 (the tail rule stated once): `holon.api.decoding`. B minor 2 (`_wide`'s lifetime): moot, the change is
  reverted (D4). B minor 3 (toy precision): done. B tightening (a) eager through `_tail`, (b) `_graph_steps` folded:
  done. B nit (`recorded.clear()` named and tested): moot, reverted (D4).
- C M1 (the toy test): done (§5). C M2 (serve-check coverage): keys never replayed recorded and printed, the edge
  leg; replays of a far key, of every variant and of every declared width stay acceptance 6's to check per card from
  the record, not an exit code (a random workload need not cover a bucket). C M3 (width 1 captured for policies that
  never answer 0): D5, by owner decision. C m1: `holon_tg --batch 48` directly. C m2: acceptance 2's prediction ≈
  +90 MiB. C m3: the D1-alone arm with `--sampled`, other processes' NVML use recorded. C m4: `memory_note` recorded.

**Rev 3 → rev 4.** No blocker; C's two majors taken:
- A minor (a share naming only an auxiliary class gets exclusive tiers past both guards; the join lands in the tail
  graph): `_tables` refuses it with `fit`'s error, test in `test_aux_models.py` (fails without: shown); D4's claim
  cites it. A lead (initcheck for S1e): superseded by the root cause found (S1e, §9).
- B minor 1 (the fallback-to-0 rule in two places): `Executor.fit_k`, used by `_draft_k`; width 1 added once in the
  constructor. B minor 2 (`ks()`'s meaning changed): §5 and design §4.5; the first miss's log names its keys. B nits:
  `verify_widths` → `widths`; the log; the `gc.collect` nit left to A / C (no finding there).
- C M1 (the graphs-vs-eager shims of `test_ngram.py` / `test_dflash.py` lacked `__contains__`, so they raised under
  D4; `fusion_ab` compared eager with eager): the shims miss every key, the tests assert misses ≥ the verify steps
  (the n-gram one failed on `b0c267b5`: shown; the plant still changes the outputs); `fusion_ab` captures after the
  swap. C M2 (greedy tails at bucket 2 never replayed under `--sampled`; no repeated text): acceptance 6 (a′) runs
  greedy-only too, its digests against `main`'s; `--repeat`. C m1, m2, m4: the serve check (§5). C m3: recorded
  (§5, not met). C n1: acceptance 4 states who runs the rounds.

**Rev 4 → rev 5.** A and B: nothing remaining. A nit 1 (a short target class with a drafter's experts meets `add`'s
RuntimeError, not the refusal): pre-existing, no lock reaches it; left. A nit 2: §9. C (no blocker or major):
- C minor 1 (the 18 MiB start-free gap, a 5–7 MiB edge margin): the serve check records the profile's free read and
  peak; the pools take all of it (`leftover` 0 on both arms, S1g), and free at the start is the profile's peak (its
  activations and the graphs' price) plus the slack, less the 3 MiB the start allocates. The gap between arms is the
  profiled peak's; the margin over the slack is the profiled activation peak less the workload's, so near 0 by design
  (the edge leg's prompt to the context's end is the profile's worst step): the slack is the reserve.
- C minor 2 (NVML's per-process sum misses a display a user cannot read): the record keeps that sum, this process's,
  and the device's use (which holds the driver's reserve too: ≈ 540 MiB on the headless A5000).
- C minor 3 (wide widths unshown before the RTX 5090): the A5000 dry run (S1g) — widths 3 and 7 replayed, and it
  found D1's price 20 MiB short: fixed (D1, one capture stream), with a test that fails without it.
- C minor 4: the accepted gap named (§9). C nit (`fusion_ab` silently eager): it asserts graphs after the capture.

**Rev 5 → the code.** A, B and C: nothing remaining on the design. The close review of the code and the record
(`0139d4a5`): B's wording in `docs/design.md` (the step loop names the forward and tail graphs; the split's host input
is not built; rewind and the drafter's `run` name the tail rule) and C's correction of §9's request indices, checked
against the edge leg's order. Nothing remaining after it.

## 11. Record

Every run on the card of its class, at the class's lock, branch against `main` (`a748c69c`) on the same card and day.
Records: `docs/dev/evidence/graph_mem_2026-12-12.json` (every serve check, the pools starts, the context runs' rounds,
the agent bench's counters, `holon_tg`'s repetitions, the digests) and `local/tmp/graph-mem/cards/`.

| # | bar | RTX 3090 | RTX 4090 | RTX 5080 | RTX 5090 | verdict |
|---|---|---|---|---|---|---|
| 1 | Qwen4 cache ≥ +100 MiB (the RTX 5090: pools ≥ `main`'s) | +155 | +149 | +79 / +91 | pools +79 to +98 | pass; the RTX 5080 accepted (§1) |
| 2 | every head's pools ≥ `main`'s lower start − 2 MiB | +82 to +288 (5 heads) | +74 to +270 (9) | +9 to +170 (10) | +36 to +209 (7) | pass, 31 of 31 |
| 3 | traces byte-identical ×3; digests within reach = `main`'s | 5 heads | 9 | 10 | 7 | pass; `check_locks.py --release` passes |
| 4 | Qwen4 decode ≥ 0.99, 1K / 4K / 32K | 1.001 / 1.001 / 1.004 | 1.002 / 1.000 / 1.001 | 1.002 / 1.001 / 1.002 | 1.001 / 0.998 / 1.002 | pass |
| 4 | Qwen3-8B b48 decode ≥ 0.99, depth 0 / 1K | 0.999 (steps) / 1.000 | | | | pass (§1: the timer's two changes) |
| 5 | Qwen4 1K prefill ≥ 0.99 (run timer; the pass beside it) | 1.003 (0.995–1.009) | 1.030 (1.033–1.036) | 1.026 (1.006–1.014) | not judged: 0.938 | pass |
| 6 | no capture or miss while serving; least free ≥ slack; growth = price | 0 / 0; +10 to +38; 88 = 88 | 0 / 0; +28 to +38; 88 = 88 | 0 / 0; +239 to +319; 88 = 88 | 0 / 0; −17 to +891; 168 = 168 | pass; the RTX 5090 under (a) (§1) |

- **1.** The cache in MiB from the serve check's starts (pools on the RTX 5090, resident). The predictions (≈ +270, and
  +150–270 on the RTX 5090) overestimated `main`'s double count (§1's rulings). The price equals the capture's growth
  on every card: 88 MiB on the Qwen4 MTP locks, 92 with `--keep-width1`, 168 on the RTX 5090's hybrid, and on the RTX
  5080 68 (FN) and 48 (GLM).
- **2.** Measured from start-only runs (the branch once, `main` twice, the same day), not from the propagation round's
  ledger: propagation pins the stored pool bytes (drift). The RTX 3090's Qwen3-8B lock: +128 MiB (predicted ≈ +90).
- **3.** 31 of 31 heads advanced byte-identical over three runs. The serve check's digests equal `main`'s on every card
  for the 2,000-token and 4K legs, greedy-only and `--sampled`; the full-context leg is identical in the branch's two
  runs, against `main` and against `--keep-width1` on all four cards. The edge leg differed between two runs of one tree
  on the RTX 3090 and 4090: the grammar-constrained pairs, a pre-existing source (§9).
- **4.** Qwen4: `bench/offload_ctx.py`, medians of 6 ABBA rounds (the RTX 5090: 3); every round of every card and
  context ≥ 0.99 (the lowest 0.991, the RTX 4090's 4K). The Qwen3-8B row: §1's timer note.
- **5.** The run timer's median of 6 rounds; in brackets the prefill-only pass's range over rounds 4–6. **After 3
  rounds the RTX 3090 read 0.978** (rounds 0.893, 0.978, 1.001), within 3% of the bar, so the offload cards ran 6 (the
  milestone rule: 6 rounds within 3% of a bar); rounds 4–6 read 1.026, 1.006, 1.006 and the pass 0.995–1.009. The RTX
  4090 and 5080 passed at 3 (1.026, 1.025). The RTX 5090 is not in this bar (resident; its rounds 0.938, 0.822, 0.977
  follow a noisy first cell, reported only).
- **6.** Margins (least free − slack, MiB) over the legs (a), (a′) and (e). Per card: nothing captured, no step eager,
  and replays of a far key, of each verify width (3; the RTX 5090: 3 and 7, the wide width under `--repeat 64`) and of
  each sampler variant. On the RTX 5090 the plain sampled variant (temperature, no top-p) needed its own run: the
  `--sampled` legs' four requests always batch a top-p one, which replays the most general variant. At two requests
  (`--sampled --requests 2`, a later allocation, branch and `main`) it replayed at both reaches, near and far (17–57
  times per key), nothing was captured, the digests equal `main`'s on all three legs, and the margin read −8 and −10
  MiB at 4K and full context (the ruling above). The plant `k_zero_undeclared` fires 12 misses with nothing captured
  on the RTX 3090, 4090 and 5080. D1 alone fails on the RTX 3090 (8 graphs captured while serving, least free 44 MiB
  under the slack at full context). (d) on the RTX 5080: FN +68 MiB of pools, nothing captured (`main` captures 1);
  GLM +50 MiB, nothing captured (`main` captures 1). (b) the agent bench, one round per card: the counters unchanged
  after each phase (22 graphs; 44 on the RTX 5090), no miss, and the VRAM peak under the card's total less the slack
  (RTX 3090 23,888 MiB, 4090 22,330, 5080 15,376, 5090 31,424).
- **8.** Start to ready under `holon serve` (the agent bench, branch, warm caches): RTX 3090 132 s, 4090 134 s, 5080
  116 s, 5090 58 s. The GPU suite's `--durations` was not recorded (drift).

**Drifts from the design.**
- Acceptance 2 by start-only runs, not the propagation round's ledger (above).
- The context runs (acceptance 4, 5) ran 6 rounds on the offload cards (3 in the design; above), rounds 4–6 with the
  prefill-only pass; and without the `branch` checkpoint policy and the state tier (`recurrent.policy=prompt_end`),
  which `offload_ctx.py`'s engine does not build (the same flags on both arms).
- GLM on the RTX 5080 served from its staged file path (the repo reference fails the size check there).
- `bench/holon_tg.py`'s timer changed mid-milestone (`6bffad32`), and acceptance 4's depth-0 dense row was judged by
  decode steps on a cooled card, not by `holon_tg` (§1, coordinator).
- The RTX 5090 is not in acceptance 5 (its bar names the offload cards); its plain sampled variant was replayed in a
  separate two-request run (acceptance 6, coordinator).
