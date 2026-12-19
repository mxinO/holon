# v1 — Device-chosen verify width: the draft head's gate picks each step's width and draft steps on the GPU

Status: **closed 2026-12-19 at the step-0 gate (R4); not built. Owner decision: option 1** (2026-12-19T19:39Z).
Core and locks are main's; no code from this bundle ships. This file is the design record: what was designed (§1–§3),
what was measured (§4), why it stopped and what it taught (§5), and what follows (§6).

**The gate and the read.** Step 0's gate, pre-registered for the re-read (2026-12-19T03:43:53Z, accepted
03:44:46Z): the one-path stitched gate at K' = 3, as a **point geomean** over 1K / 4K / 32K, must be **≥ ×1.05** over
the best direct same-path fixed k. The greedy re-read (RTX 4090 lock and costs, A5000 taps, corpus spans 0–11, G at
the corrected price, pooled calibration table, paired span bootstrap B 2000):

| | 1K | 4K | 32K | geomean over the best fixed k | over main (k = 3) |
|---|---|---|---|---|---|
| greedy, K' = 3 | ×1.0070 | ×1.0141 | ×1.0344 | **×1.0184 [1.0029–1.0307]** | ×1.0242 [1.0097–1.0372] |
| temperature 1, K' = 3, A5000 sampler delta | ×1.0443 | ×1.0511 | ×1.0523 | **×1.0492 [1.0278–1.0581]** | ×1.1006 [1.0793–1.1181] |
| temperature 1, K' = 3, RTX 4090 sampler delta (raw; the fitted line gives ×1.050 / ×1.107) | | | | ×1.052 [1.028–1.061] | ×1.102 [1.080–1.119] |

- **Greedy fails the gate.** Its read is also **prefix-only and upper-leaning**: coverage 0.64 of tokens (the rule asks
  ≥ 0.70) and 1.32% unresolved passes (≤ 1%). Greedy text is one path per width class, so only three same-path runs
  (k = 1, 2, 3) give pass starts, and more seeds add none. The uncovered tail is easier text where the deepest k
  already wins, so the whole-span gain is more likely ≈ ×1.00–1.02. Such a read may fail a gate but cannot pass one.
- **Temperature 1 is valid** (coverage 0.84, unresolved 0.49%) and clears its own step-0b gate (×1.03), but not
  ×1.05 over the best fixed k. About ×1.04 of its ×1.10 over main is what a per-temperature fixed k alone gets (§6).
- With bundle C's calibration table instead of the pooled one, greedy reads ×1.0224: the verdict is the same.

## 1. Goal and mechanism (as designed)

**Goal.** Batch-1 decode of Qwen4-35B-A3B with MTP on the 24 GB offload cards (RTX 4090 lock first; the RTX 3090 if it
adopted), against main as served (`std.spec.fixed_k`, k = 3). Each one-row verify step verifies 1 + n tokens and runs m
draft sub-steps, both chosen **on the GPU** by the draft head's calibrated confidence, with the **exact stop**: a
sub-step not needed does not run. No model, layer, format or feature names in core; every seam proven by a toy.

**Today.** A one-row step at k drafts replays two graphs the host chose: the forward F_w and the tail T_w (verify,
rewind and k draft sub-steps, w = 1 + k).

**With a gating drafter** (`mtp.gate` set in the lock):
1. **The host plans the widest width.** One running request drafts at K' = `max_draft_tokens`, so the host plans
   W = 1 + K' and stages today's inputs at W. Every core-staged input is valid as a prefix for a narrower width except
   `query_start[1]` and `n_query[0]`, which each body sets to its own width with two int fills.
2. **One conditional graph G** replaces bucket 1's plain graphs:

   ```
   root SWITCH (pick[0]) over runs (key spans)
   └─ per run: SWITCH over widths, on pick[2] if nonzero (forced, = K') else n_draft[slot], add −1, clamped
      └─ body w (w = 2..W): two fills, F_w's nodes, then SWITCH over sampler variants (pick[1])
         └─ T_w's nodes at draft_k K': sub-step 0 always; sub-step j ≥ 1 inside IF_j, run iff IF_{j−1} ran and go[j−1]
   ```

   The host copies the 24-byte `pick` (run, variant, forced width) and launches G: two launches a step, as today.
3. **The gate** is fused into the drafter's argmax epilogue (bundle C's p patch: the top-1 probability from the
   block sums). Per sub-step j it maps p through the lock's calibration table (8 p buckets a position) into a
   cumulative acceptance estimate P̂_j; it writes `n_draft[slot] = j + 1` while P̂_j ≥ θ_j and `go[j]` while the next
   sub-step is worth its cost (φ_j). Argmax is unchanged, so drafts stay bitwise. n ≥ 1 always: there is no width-1
   body (G's widths are 2..W).
4. **The host learns n** through today's `n_draft` copy at commit; its accounting (`num_computed -= m − 1 − accepted`
   with m = W) holds for any w ≤ W.

**Keying.** A body captured under another key regime than the step's gives wrong outputs. G's start axis splits into
spans where every width's forward and tail keys stay constant. A span longer than the widths is a run whose bodies are
every width's graphs at its own keys; every other span (a transition) runs through a run with equal W keys, forced to
W; a span no run serves runs eagerly. `launch` names a span by the step's keys at W and its start.

**Lifetime.** G's launch object holds strong references to every source graph (and so its pool blocks), every
copied tensor and switch index, and `go`. At most one G exists (the memory profile builds and drops its own first).

## 2. Seams, configuration and fit (as designed)

**Core seams** (all general, each proven by a toy plugin):

| seam | where | what |
|---|---|---|
| `GraphComposer` (required protocol, implemented by plugins) and `Switch(values, at, add, bodies, force)` | `api/decoding.py` | `mark(substep)` binds sub-step marks to the capturing graph; `run(graph)` launches a raw graph; `compose(root, go)` builds one conditional graph from a tree of switches over raw graphs, copies and int fills, and returns its launch. No `torch.cuda` in core |
| `GatesWidth` (optional hook on a drafter): `go`, `composer()` | `api/hooks.py` | present only when the gate is configured; its contract: the gated sub-steps are the drafter's last work, `n_draft` ≥ 1 is final when a sub-step stops |
| `RunsPrefix.runs_prefix` (optional) | `api/hooks.py` | declared by every object the core hands a one-row step's plan to, and by the draft policy: what it stages or learns at W stays right when the device runs a prefix. The engine refuses to start otherwise, naming the objects (std.spec.cost_k is refused) |
| capture, compose, launch | `executor.py` | sub-step marks, the widths and runs, `_compose`, the span lookup in `launch` |
| `Graphs.capture(raw=)` | `platform/__init__.py` | a graph kept only to compose, never instantiated by torch |

The composer is a new kernel plugin, kernels.cond_graphs (`kernel.graph_compose@1`, contract in std.graph_compose;
`cuda.bindings` and NVRTC setter kernels; a host-side reference provider for tests). Bodies are flattened (no child
graphs; see §4). Regions come from the core's own sub-step calls and are checked convex.

**Core lines** (counted by `check_core_loc` on a throwaway prototype that passed `run_all.sh` and 272 core CPU tests;
never merged):

| file | main | prototype | Δ |
|---|---|---|---|
| `api/__init__.py` | 99 | 101 | +2 |
| `api/decoding.py` | 65 | 76 | +11 |
| `api/hooks.py` | 98 | 103 | +5 |
| `core/engine.py` | 659 | 669 | +10 |
| `core/executor.py` | 684 | 737 | +53 |
| `core/platform/__init__.py` | 297 | 301 | +4 |
| **total** | **5,884** | **5,969** | **+85** |

ABI 1.15 would have been additive (one required protocol, one dataclass, two optional hooks, docstring text).

**Configuration.** `mtp.gate = "theta=…;phi=…;cal=…"`, one set per lock. Unset, the lock runs main's path
byte-identically and builds no G. Tune's gate stage would fit c(n, m) on G itself (5 reachable cells at K' = 3), one
isotonic calibration table, and R* by fixed point (θ_j = R*·v_j, φ_j = R*·(v_{j+1} + D)); it would check greedy text
identity across its fixed-k taps on the serving card and record the verdict in `mtp.gate_src`.

**Rulings that shaped it** (coordinator, 2026-12-19, before the re-read's numbers; Q11 rested on step 0b's data, K' = 3
on R2's early taps):

- **One pooled calibration table** for every row kind (03:36:51). Under `std.spec.greedy` at temperature > 0 a draft is
  accepted iff it equals the column's own draw, another law than greedy's; but the greedy table on sampled rows gave
  ×1.091 against ×1.099 for a table of their own, and the temperature-1 table at temperature 0.7, top-p 0.9 ×1.081.
  So one table fitted on pooled greedy and sampled taps serves every row kind: no row kind in the ABI, core −2.
- **Adoption all-or-nothing** (03:53:48): a lock adopts the gate only if both its greedy and its temperature-1
  held-out point geomeans clear ×1.03; otherwise it stays main. A fixed-k fallback form was dropped as dominated by
  not adopting.
- **K' = 3** (03:54:10): G's widths 2–4 stay inside main's numeric class (§5); K' = 4 only behind a kernel variant.
- The 2-request cell was a memory-for-speed trade (≥ 0.996): G is pure cost at ≥ 2 running requests.

**Memory and start at K' = 3** (estimated from the spike, not measured on the design): G ≈ 26–28k nodes, ≈ 150–210 MiB
of exec memory; net ≈ +100–160 MiB after freeing main's bucket-1 plain graphs; start ≈ +3–4 s.

## 3. Bars (as set; none was measured)

The bars were fixed before measuring; they are kept here only as the record of what a build would have had to meet:
- bar 1: RTX 4090 MTP, greedy, each of 1K / 4K / 32K ≥ 1.03 over main, geomean ≥ 1.035; temperature-1 cells against
  floors derived before measuring (≥ 1.05 a cell and 1.07 geomean as the start, lowered only by the false-fail odds);
  drafting off and the 2-request cell as no-regression and trade cells;
- bar 2: against Strata as served, 1K ≥ 0.91 and 4K ≥ 0.93 (guards against worse than today only);
- bar 3: the RTX 3090 adopts iff its own read is ≥ 1.03 with a bootstrap low end ≥ 1.015;
- bars 4–10: no regression elsewhere; exact (propagation byte-identical, record-and-replay against main, plants);
  L0 and memcheck; net graph memory ≤ +256 MiB; start ≤ +8 s; core ≤ 5,975; nsys budget.

At the re-read's figures (corrected G) bar 1's greedy cells were predicted to fail: points 1.023 / 1.013 / 1.033 over
main, geomean 1.023 against 1.035, and every low end under 1.03. Bar 2 had P(pass) ≈ 0.4 at 1K and ≈ 0.15–0.24 at
4K.

## 4. Measured facts

**Step 0, the spike** (RTX 4090 and A5000, the real Qwen4 lock; composed graphs built from main's captured graphs):
- **Bitwise.** Flat SWITCH, IF chain and nested IF all give main's tokens, and after every pass main's `n_draft` and
  drafts 0..n−1, overlap on and off, at 1K / 4K / 32K, with k cycling over every width, on both cards.
- **Regions:** 81 nodes a sub-step on Qwen4, all convex; outside them nothing on the GPU scales with K'.
- **IF cost** (RTX 4090, GPU ms a pass, chain against the flat SWITCH): 0.018–0.023 mean over sub-step counts
  0–4, ≈ 0.009–0.014 fixed + 0.004–0.005 per sub-step run; against today's two plain launches +0.001..+0.012.
  Setters ≈ 2.1 µs each.
- **Graph memory** (five widths, one regime and variant, ≈ 10.5k nodes): RTX 4090 flat 62 / chain 78 / nested
  76 MiB against 72 MiB for the 10 standalone graphs; A5000 66 / 76 / 78 against 112 MiB. The chain costs
  5.9–7.4 KiB a node.
- **Build** (RTX 4090): 63–82 ms to build and 46–52 ms to instantiate and upload, first in the process, at ≈ 10.5k
  nodes.
- **Stability:** RTX 4090 31,500 light launches and 1,260 instantiations, 0 mismatches; 40 real compositions
  bitwise, 0 crashes; real-model soaks on the A5000 with every pass checked: 10,225 greedy composed passes,
  10,451 composed passes over all sampler variants, and 242 destroy/rebuild cycles, bitwise on every reproducing
  request. A torch child graph holding a memcpy inside a conditional body crashes `cuGraphInstantiate` on the RTX
  4090, so bodies are flattened.
- **Main's own non-reproducibility.** The first multi-exec run's 219 mismatches were main's plain path at 1K,
  temperature 1 (composed passes produced only values main also produced): std.sampling's single-row cumulative sum,
  handed to main.
- **Sanitizers (tiny Qwen4).** memcheck clean with overlap on (93 composed passes) and off (81, widths 1–5); initcheck
  0 reports in the composed rounds. Both need `--force-synchronization-limit 32`: without it the tool runs out of its
  own device memory once composed graphs run under overlap and leaves tens of thousands of launches untracked; the
  limit bounds the launches in flight it must track (0 untracked). initcheck's pre-composition reports are benign
  masked reads in main (§6). **The real model's memcheck was not run.** It was required before close (the coordinator's
  ruling; bar 6) and was never reached, because the bundle closed at the step-0 gate. It does not fit a 24 GB card
  under the tool; the queued run on a 96 GB RTX PRO 6000 was cancelled at close.

**Step 0b, sampled rows** (RTX 4090 head at temperature 1, spans 0–11):
- κ (the calibration's sharpness) is 1.48 at temperature 1 against 1.81 greedy.
- The best fixed k at temperature 1 is below main's k = 3 (on the re-read's direct taps k = 2 at 1K and 4K, k = 1 at
  32K): main over-drafts sampled rows, which is where the gate's room comes from.
- The first reads were truncation replays (×1.099 over the best fixed k); the one-path reads above replace them (§5).

**The re-read** (R1–R6, pre-registered): direct greedy taps at k = 0..4 plus main's own configuration.
- **R2, text identity:** widths 2, 3 and 4 identical on 36 of 36 spans; main's `max_draft_tokens` 3 run equals width 4
  on 36 of 36 (the baseline is main's); widths 1 and 5 each part from widths 2–4 on 36 of 36 (median first parted
  token 13 and 10); the prefill token agrees everywhere. Bundle C's k = 4 tap equals today's width 5.
- **Plan diff:** across the k runs the configuration differs only in `spec.k` / `max_draft_tokens` and the auto host
  budget (≈ 1 MB of jitter); expert-cache slots, the QSA cache, state pools and the activation peak vary, yet greedy
  text follows the width class only: across `--auto` placements (expert cache, QSA cache) it did not move, 36 of 36
  spans on the A5000. Logits were not compared across placements.
- **R3/R4:** the table at the top. **R5:** every greedy cell's low end is under 1.03 (4K 0.988); temperature 1 clears
  every floor. **R6:** a truncation replay from the k = 3 run reads k = 1 and k = 2 low by 2.0–2.6% greedy and
  2.4–4.0% at temperature 1, pooled, outside the ±1% band.

## 5. Lessons

**Truncated replays are not baselines** (review C4-M1). A fixed-k rate replayed by cutting a deeper run at k restarts
its next pass inside text the deeper run accepted, where a fresh draft is accepted far more often (P(a ≥ 1) 0.68–0.77
after a full pass, 0.36–0.41 after a cut one). On one path the replay reads k = 1 and k = 2 low by 2–4%, so every gain
over a truncated baseline is overstated: bar 7 of v1-decode-path, step 0b's first read, bundle C's D1 estimate. It is
a likely partial cause of bundle C's D1 shortfall, made worse there because bar 7 replayed widths 2–4 from width-5
text, another numeric path. The rule since: baselines are direct fixed-k taps or a stitched one-path replay. Method
notes:
- the ±1% same-path bias criterion (R6) applies to truncation replays only; a stitched read never restarts inside
  accepted text;
- a stitched read carries an exactness self-check: the gate scripted to n = m = k must reproduce direct k on the same
  prefix (1.000);
- a read under 70% coverage is "prefix-only, upper-leaning": it may fail a gate, never pass one.

**The verify width is a numeric class, not a free parameter.** The RTX 4090 Qwen4 lock's widths 2–4 are one bitwise
class, shown at these levels:
- kernel level, every verify-path op (dense qlinears including the f32 head, `mul_mat_id`, the router, norms, bf16
  linears): all pairs on all shared rows on sm_86 (A5000); on sm_89 (RTX 4090) the first listing's explicit 2v4 and
  3v4 counts, all 0;
- in one process, A5000 only, at a fixed placement: 560 same-start passes, attention, the delta rule and the QSA
  indexer included;
- text: R2's 36 of 36 spans on the A5000; on the RTX 4090, width 3 equals width 4 on 8 of 8 at 1K (width 2's text
  was not checked there). The per-card real-model width check rev 6 required was never run.

Two splits:
- **width 5** parts first at layer 0's q8_0 attention projection: the vendored mmvq's `calc_nwarps` gives 4 warps for
  1–4 columns and 2 for 5–8, which changes each row's reduction order (mmq from 9 rows);
- **width 1** parts in the bf16 cuBLAS linears and the q6_k expert down projection, so main's width-1 text (k = 0,
  drafter on) is not its width-2–4 text.

Greedy text therefore depends on the verify width, and any device- or host-chosen width must stay in one class or
carry a row-invariant kernel. Across `--auto` placements greedy text did not move (A5000, 36 of 36); logits were not
compared.

**Greedy needs depth; a stop-early gate needs room.** At greedy the best fixed k at 4K and 32K is already K' = 3
(at 4K width 5 would beat it, on another path). A gate that can only stop early, capped at main's k, has little to
gain there. The room is where the best fixed k is below K' (temperature 1), or beyond main's class (K' = 4).

**Profiler budget.** Under nsys's node-level graph trace, a process faults (illegal address) once the nodes of its
conditional execs times their launches reach ≈ 3.65 M, whatever the exec count; plain graphs of the same size never do,
and the graph-level trace is clean. G (≈ 27k nodes) would fault after ≈ 130 launches. Profile composed graphs with the
graph-level trace plus CUDA events.

**Test the provider the lock resolves.** A first kernel table split the f32 router at widths {1}, {2, 3}, {4..}: that
was cuBLAS, the fallback above 16 rows. The lock's router (ggml_cuda's `moe_router@1`, fixed-order fma) is bitwise for
every M from 1 to 16.

**Pre-registration paid.** The estimator rule, the re-read (R1–R6) and the gate were fixed before the data. They
caught the replay bias and then the gate failure before any build: the cost was design and measurement, not code.

## 6. Follow-ups

- **Per-temperature fixed k** (std only, no graph; the owner's next item): at temperature 1 a single k = 2 reads ×1.041
  [1.024–1.055] over main's k = 3 on full spans at the RTX 4090's raw sampler deltas (1.042 on the fitted line), to be
  re-measured on the new sampler.
- **Batch invariance** (a candidate main item): the dense qlinear's class is set by the call's total rows (mmvq
  {1–4} / {5–8}, mmq from 9), so with 2+ requests one request's output depends on another's presence; width 1 with a
  co-runner also leaves the {1} class. Bundle D was unaffected (G runs only at one request).
- **K' = 4 with a 4-warp mmvq variant** (an unmeasured local prototype: 69 plugin lines, a ggml_cuda option, never
  merged): an upper bound only. The truncation model, which overstates K' = 3's one-path read by ≈ 1%, gives
  ×1.056–1.061 for K' = 4, so ≈ ×1.045–1.05; at temperature 1 K' = 4 over K' = 3 models at 1.016–1.020.
- **initcheck tidy-ups in main** (benign, masked before use): fla's `index_select` of GDN state rows without an
  initial state, and the PLE kernels' masked load of a fresh slot's history.
- **The sampler lever.** On the RTX 4090 temperature 1 adds ≈ 345 µs of sampler kernels a pass, 253 µs of it the
  full-vocabulary cumulative-sum scan; a Gumbel-max (exponential race) draw replaces the scan.

**Recorded alternative: option 2, sampled rows only.** The gate would act on non-greedy sampler variants only:
G's variant switch already splits tails by variant, so the greedy tail captures the inactive kernel (main's) and
runs every sub-step at W, and the row kind returns as an optional sampler protocol (core +2, 5,971). About 120–160
lines of this design would change. Its value is ≈ ×1.05 over a per-temperature fixed k at temperature 1. Open owner
questions it raised:
1. greedy rows still pay G's ≈ 0.2–0.4% a pass: a trade floor for the greedy cells;
2. bar 2 against Strata is greedy: reported only, or redefined at temperature 1;
3. the RTX 3090 (k = 2) stays byte-identical on greedy only with K' = its k;
4. filtered rows (top-p, top-k, min-p): gated or main's;
5. which gate governs: ×1.05 over the best fixed k (temperature 1 reads ×1.049) or step 0b's ×1.03.
