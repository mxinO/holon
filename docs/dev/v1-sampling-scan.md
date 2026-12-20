# v1 — Sampling scan: a sampled step's draws, reproducible and cheaper

Status: **built and reviewed; locks wait for the shared propagation round.**

A sampled request at temperature 1 took different paths when it ran back to back in one process. Sampled verify passes
also cost 5–12% more than greedy ones. Both come from the same thing: how `std.sampling` takes a row's cumulative sum.

## 1. The bug

**Seen.** Qwen4-35B-A3B (UD-Q4_K_XL, MTP drafting, the RTX 4090 lock's table with `spec.k` cycling through 0) on an
RTX A5000, a 1K prompt, temperature 1, seed 7, 256 tokens, run back to back in one process. Unpatched main gave 5
paths in 12 runs; greedy and top-p 0.9 gave one each. `--no-overlap` gave one path in 30. `qsa.kv=device` gave 4 in
12, and `--no-cuda-graphs` gave 4 in 12.

**Bisected.** Forward hooks (eager, overlap on; the bug survives them) checksummed every module output of the target
and of the MTP head, and every verifier and SeqTable write, run against run. Every record before the split is
bitwise equal: logits, hidden states, the drafter's internals, the verify tokens. The first difference is the target's
input token on the step after a draft k of 0. That step is one row wide (k 0: no verify), so it takes the plain sample
path with one logits row. Its logits are bitwise equal across runs; the sampled ids are 224008 and 224007.

**Cause.** `draw` takes `c = q.cumsum(-1)`. Torch's `scan_dim` gives a tensor whose `numel` equals the scanned size —
one row — to `cub::inclusive_scan`. That is a decoupled look-back scan: each CTA adds either its predecessor's
inclusive prefix or the aggregates of several predecessors, whichever is published when it looks. So its fp32
association follows the CTAs' timing. Of 400 one-row cumsums of a 248,320-wide softmax, 400 were bitwise distinct
(up to 2.4e-7). One-row draws and the same row drawn beside another differed at 32 of 1,000 positions. Two or more rows
take torch's per-row kernel, which is deterministic. Any one-row chunk took CUB, including the last chunk of a step
whose sampled rows were 1 modulo the then 16-row chunk (17 decode rows; a verify of 11 sequences at width 3). Greedy
never scans.
Top-p 0.9 draws among a few large probabilities, where an ulp rarely crosses a boundary. Overlap changes only the
GPU's timing. In the repro (one sequence, verify widths of 2 to 5 rows) only a k 0 pass sampled a lone row, so every
divergence followed one.

**Options weighed** (the coordinator chose 3):

| | change | cost per one-row draw (graphed) | why not / why |
|---|---|---|---|
| 1 | scan a lone row beside a zero row (the per-row kernel) | +0.34 ms (T 1), +0.71 ms (top-p) | too slow: torch's per-row kernel is one 512-thread CTA walking the row, ≈ 0.4 ms at 1–16 rows |
| 2 | torch's deterministic CUB scan for a lone row, under a scoped `use_deterministic_algorithms` | −2 µs | flips a process-global flag; a lone row still differs from its chunk by an ulp |
| 3 | our own row scan, one tiling for every row count | −1 µs (1 row), −0.33 ms (2 rows), −0.34 ms (16 rows) | chosen: deterministic, batch-invariant, and it removes most of the sampled-pass overhead (§2) |

## 2. Where a sampled pass's time goes

Bundle D measured sampled verify passes against greedy ones on the A5000, near-bound and paired, as extra ms per pass at
k 0…4. At T 1: +0.13 / +0.49 / +0.40 / +0.50 / +0.54. At T 0.7 with top-p 0.9: +0.22 / +1.05 / +1.04 / +1.22 / +1.43.

The sampler's ops at V = 248,320 on the A5000, per chunk of R rows (µs, CUDA events; the scans graphed):

| R | softmax | cumsum (torch) | sort | topk 1,024 | max |
|---|---|---|---|---|---|
| 1 | 78 | 7 (CUB) | 86 | 97 | 11 |
| 2 | 78 | 401 | 180 | 101 | 11 |
| 5 | 89 | 449 | 382 | 117 | 14 |
| 16 | 113 | 409 | 1,058 | 233 | 33 |

At T 1 a pass of k ≥ 1 pays one ≈ 0.4 ms per-row scan, which is bundle D's +0.4–0.5 ms. With top-p it pays two scans
(the mask and the draw) and the sort, which is +1.0–1.4 ms. After the scan is fixed, the sort is most of what top-p
still costs: about 60% at 2–5 rows.

## 3. Design

**D1. The row scan.** `cumsum(q)` [R, V] fp32 in two Triton launches:
1. `_tile_sums`, grid (R, ⌈V / BT⌉): each tile's sum, `tl.sum` over BT = 2,048 columns.
2. `_scan`, same grid: the tile's prefix is the masked `tl.sum` of the row's earlier tile sums, over a vector padded to
   the next power of two of the tile count. The tile's values are `tl.cumsum` plus that prefix.

The tiling (BT), the warps of each launch (module constants) and the Triton version fix the reduction trees, and
the arguments are V and the tile count only (R sets the grid; rows at int64 offsets; contiguous input or an error).
So a row's bits are the same alone, in any chunk and run to run. The prefix masks with `tl.where`, so a NaN in a
later tile does not reach earlier ones. Both cumsums use it: the draw's and the top-p mask's. A prototype at 248,320
and 202,048 is bitwise equal alone and in chunks of 2, 4 and 16, and identical over 50 repeats. Its error against
float64 is ≤ 1.4e-7, the same as torch's. Graphed it takes 5.6 / 7.4 / 22 / 73 µs at 1 / 2 / 5 / 16 rows, against
6.7 / 401 / 449 / 409 µs for torch. It stays an exact inverse-CDF sampler. Only the CDF's fp32 association and the
search rule below change; the uniform and the filters do not.

**The draw's search.** A tree scan is not monotone in fp32 where q is zero. Inside `tl.cumsum`, lanes add in
different orders. At a tile boundary the next prefix comes from `tl.sum`, not from the last value. So a zero-mass
token's c can sit an ulp above its predecessor's, and a draw can land on it: grammar-masked rows, a top-k 50 row's
tail. Torch's per-row tree scan had the same flaw. `searchsorted` also assumes a monotone input. The draw is
therefore the first index with mass whose c exceeds the target, `((c > u·c[-1]) & (q > 0))`'s first true. If there
is none (the target an ulp above every massed c), it is the last index with mass. A row without mass, or a NaN row,
draws V − 1. That holds on any c, and a token without mass is never drawn. On a monotone c that is flat at zeros (the
CPU's sequential scan), it equals `searchsorted(right=True)`, except where that drew a massless last token.

**The fused draw.** In torch the rule took a dozen launches over [R, V] (compares, a flip, reductions): ≈ 75 µs of a
k 3 pass in nsys, against 11 µs for the scan. On CUDA `draw(q, u)` is the scan and two more launches. `_search`, per
tile, stores its first index with mass whose c exceeds u · c[V − 1] (else V) and its last index with mass (else −1).
`_pick`, per row, takes the least first, else the greatest last, else V − 1. The target is the same single fp32
multiply and the predicate the same, and integer minima and maxima are exact in any order, so it draws the torch
rule's tokens on the same scan (tested, the fallbacks too). Graphed, at 1 / 4 / 16 rows: 9.0 / 22.0 / 121 µs, against
47.8 / 91.8 / 287 µs for the torch rule. The top-p mask keeps `cumsum`.

**D2 (follow-up, a note of its own): the filtered path without a full sort.** §2 settles that the sort is most of
top-p's remaining cost. The candidates are:
- (a) `topk(K)` when every filtered row has `top_k` > 0, with K bucketed (one graph tail per K). It does not serve
  top-p-only rows, the server's default.
- (b) A mass select: radix passes over q's float bits with per-tile mass histograms. The top-p cutoff uses exclusive
  mass, as `c − q > p` does; the draw targets u times the kept mass. Its law equals the reference's (tied tokens
  carry equal mass, and the reference's `argsort` is unstable too). Tokens differ only at ties.
  It would be ≈ 150 lines of Triton in std, which reopens §3's placement question (a sampler build context, an ABI
  minor).
- D2 is also where a verify tail's sort temporaries go (§6: they set the tail's graph pool), and where two §6 follow-ups
  fold in: a row-parallel softmax of our own, and the verifier drawing from the p it already holds (keeping a filtered
  row's sorted-order draw). The gather of a filtered row's probabilities in logit order (§6) has no cheap torch
  replacement; its sort's own values are enough, as a filtered row needs its mass only up to scale (`exp((sorted −
  sorted[:, :1]) / T)`, read in order), which fused into std's Triton would beat the gather with the laws moving by
  ulps. The bigger lever is the p reuse: `sample` taking `distribution`'s kept mass and order would halve a verify
  tail's sorts and gathers.
- Considered and rejected: Gumbel-max (an exponential race, `argmax(log q − log E)`). It needs no scan and no sort,
  but it draws V uniforms a row where design §7 draws one counter-based uniform a row, a change of the sampling
  contract for little gain once the scan is ≈ 10 µs. The RTX 4090's breakdown at k 3, 4 rows, puts top-p's radix sort
  at ≈ 106 µs of a +0.78 ms pass, against 507 µs for its two scans; D2 is that 106 µs.

**Where it lives.** `std/holon_std/sampling/kernel.py`, owned by `std.sampling`. `Sampler.__init__` picks the scan
and the draw by device: the kernels on CUDA, torch's sequential `cumsum` and the torch rule on the CPU, so there is
no per-call device check, and the CPU never imports Triton. The manifest declares `triton` as the kernel plugins'
do; std takes it from torch's own Linux requirement (the torch pin implies Triton), with no pin of its own. This is the
first Triton in std; design §7's sampler bullet records why. This follows `drafters.mtp`'s
glue kernels (`plugins/holon_plugins/drafters/mtp/kernel.py`). A kernel-slot binding would need the sampler slot to
take a build context (`Plugin.sampler(max_seqs, device)` takes none): a core and ABI change for one kernel. Core
stays untouched. Its compile keys are V, a model constant, and dflash's candidate width K (dflash's
`distribution` over [R, K] rows). Its q and u are always fresh tensors or chunk slices of them (whole multiples of
`ALIGN`, 4 rows: §6), so they are 16-byte aligned (an error otherwise: alignment is a Triton specialization key), and
the row count sets only the grid. The start's warm steps and graph tails run the sampled and filtered
variants, so it compiles there, dflash's filtered tail too (`docs/dev/v1-first-use-jit.md`). The rejection
verifier's residual cumsum (over [R·w, V], unchunked, ≈ 0.4 ms) and dflash's own are out of scope, because units do
not import each other. They could draw through the sampler later: that is the remaining sampled-verify gap under
`std.spec.rejection`. A torch-only tiled scan (q padded to [R·NT, BT], `cumsum`, then a prefix) would need no Triton,
but its bits would again depend on which kernel torch picks for a row count, the fragility of the interim fix.

## 4. Tests (lean)

- **Alone equals in a chunk (GPU).** At 248,320 (a partial last tile), 202,048 and 1,000 (one tile) columns:
  - a row's CDF bits alone, called twice, equal the same row's in chunks of 2, 4 and a chunk's rows;
  - every position is within 1e-6 of `q.double().cumsum` (the prototype's worst: 1.4e-7);
  - the fused draw equals the torch rule on the same scan, for 20 uniform vectors and for an all-zero row, a NaN
    row and a one-token row drawn at u = 1 (every fallback);
  - at 300 positions, row 0's draws alone equal its draws in a full chunk, and the last row's draws equal its
    draws as a step's one-row last chunk (a chunk's rows + 1).

  This fails before the fix and guards the tiling across Triton upgrades. Graph capture adds nothing that test can
  catch (no atomics, no timing), so there is no graph test.
- **No mass, no draw (GPU).** A multi-tile q that is 90% zeros. The test finds the zeros where the scan's c steps
  up (it asserts there are some), aims a uniform at each step's floor, and checks that the fused draw has mass,
  equals the torch rule, and that `searchsorted` drew a massless token there. The CPU's scan is flat at zeros.
- **Unbiased.** `test_draws_follow_the_oracle` (CPU, total variation against the float64 reference) as today.
  `test_inverse_cdf_matches_the_oracle_cdf_at_full_vocabulary` also runs on the GPU: a grid of uniforms against the
  float64 CDF, multi-tile.
- **Evidence, not a test** (§5): ≥ 30 back-to-back 1K/t1 runs with overlap on, one path. Then the 12-run matrix
  (overlap on/off × graphs on/off).

## 5. Cost and locks

**Measured** on the A5000, near-bound, as bundle D measured it (`cw_t.py`: the 1K spans 0–3, the policy held at k,
sampled minus greedy ms per pass in the same process, paired per span; main ×4 and the change ×2, alternated). The
median extra ms per pass at k 0…4:

| | k 0 | k 1 | k 2 | k 3 | k 4 |
|---|---|---|---|---|---|
| T 1, main | 0.15 | 0.52 | 0.52 | 0.60 | 0.54 |
| T 1, the change | 0.14 | 0.14 | 0.17 | 0.20 | 0.20 |
| T 0.7 top-p 0.9, main | 0.25 | 1.05 | 1.17 | 1.27 | 1.44 |
| T 0.7 top-p 0.9, the change | 0.24 | 0.35 | 0.46 | 0.56 | 0.67 |

Greedy passes are unchanged (within 0.02 ms). Before the fused draw the change measured 0.19 / 0.19 / 0.21 / 0.23 /
0.27 at T 1. Per kernel, at k 3 (4 rows, nsys node trace, 10 passes, µs a pass over greedy):

| | total | scans | search | softmax | sort | elementwise and index |
|---|---|---|---|---|---|---|
| T 1, main | 498 | 465 | 7 | 89 | — | ≈ 80 |
| T 1, the change | 121 | 11 | 10 | 89 | — | ≈ 80 |
| top-p, main | 1,154 | 895 | 7 | 83 | ≈ 290 | ≈ 170 |
| top-p, the change | 512 | 22 | 10 | 84 | ≈ 290 | ≈ 165 |

(the totals net the trunk's own pass-to-pass noise). What T 1 still pays is the softmax; what top-p pays is mostly the
sort (≈ 106 µs on the RTX 4090), D2's target.

**Reproducibility** (Qwen4-35B-A3B, the 1K/T 1 repro of §1, `--cycle`): with overlap on, ×30, one path each for T 1,
greedy and top-p 0.9 (main: 3 paths in 6 at T 1); the fused draw ×10, the same texts. The matrix ×12 at T 1, overlap
on/off × graphs on/off: one path in each cell. Graphs on and off give the same text. Overlap on and off give
different ones, from token 1 or 2, on main too and greedy included: the repro's k cycle reads the sequence's length,
which overlap's host sees a step late, so the two schedules verify different widths.

**Where the text moves, and why** (a replay: the change's engine running main's scan and search on its own q at
every sampled row, eager; eager and graphed give the same text here). Against main's paths the change's T 1 text
first differs at token 19 or 41, and its top-p text at token 225:
- token 19 is §1's lone row: main itself draws 224008 or 224007 there, run to run; the change draws 224007;
- token 41 is a draw on bitwise-equal q whose target lies 1 ulp from a boundary where the two association orders'
  c differ by 4 ulps, at a token of probability 1.1e-7. All 30 such flips in the run are alike: targets within 11
  ulps, c within 26 ulps, tokens of probability ≤ 6e-6;
- token 225 is a top-p cutoff: at rank 7,814 main's c − q equals 0.9 exactly (kept), the change's is 2 ulps above
  (dropped), and the renormalized target lands on another tail token.

**Locks.** Every lock's snapshot trace has T > 0 draws: request 3 (T 0.8, top-p 0.9, n 2) and every eighth short one
(T 0.8, top-k 50). `propagate --verify` (it writes nothing) as a proxy for the RTX 3090 class on the A5000, at the
lock's stored pools: main does not reproduce Qwen3-8B 25.lock's trace (13 of 64 requests, all sampled, from step 3;
every greedy request equal), so the A5000 is not that class's proxy. On the A5000 itself main's and the change's
Qwen3-8B traces are bitwise equal, and the replay finds no flip in any of its sampled rows. The Qwen4 locks do not
build there from flags alone (`propagate` takes engine settings from flags, so their q8_0 KV and table do not
apply). The `std.sampling` pin outdates all 35 newest locks; the coordinator's shared round relocks them on their
classes, with L2 verdicts where a trace moves.

## 6. Chunks by element budget (follow-up, mxinO/sampler-chunks)

**Why.** A drafter's graphed verify tail keeps its peak in the graph pool for good. Muse Glimmer UD-Q4_K_XL + DFlash2
on the RTX A5000 (4 sequences at width 8, 32 rows of 202,048): the filtered tail's pool peaked at 268 MiB, of which
the 16-row chunk's sort (keys, int64 indices, CUB's temporaries) was ≈ 200 MiB and `distribution`'s vocabulary-wide
one-hot for greedy rows another 25 MiB beside its output. The drafter cost the target's KV 0.37 GiB more than its
weights and its own KV; this was the largest part.

**What.** `sampler.py`:
- a chunk is `ELEMENTS` (1,000,000) logits in whole multiples of `ALIGN` (4) rows: 4 rows at 152K–248K columns,
  every row at once for a drafter's narrow [R·E·K, K] laws; 4-row multiples keep `kernel.draw`'s u slices aligned;
- `distribution` builds the greedy one-hot per chunk, into its output;
- a filtered row is renormalized by its row scan's last sum (`kernel.cumsum` on CUDA), not torch's `sum`, whose
  association depends on the call's row count: at 202,048 columns a 4-, 8- and 16-row call give the same row sums
  1.2e-7 apart. The law of a filtered row is now the same bits alone and in any chunk, as its draw already was;
- each row takes its own path (a device mask of the rows with top-k, top-p or min-p): in a step with a filtered row, a
  plain row (T > 0, no filter) keeps its vocabulary-order softmax and draw, as in a step without one. Before, the
  step-wide flag sent it down the sorted path, where the same uniform lands on another token: the token differed in 392
  of 464 such rows (A5000, the cases below), and the plain row of request A depended on whether a filtered request B
  shared its steps (both draws exact, so losslessness held). In a filtered step a plain row now sorts by its index
  instead of its logits: its order is the identity, its softmax and draw are a plain step's, bit for bit, and no other
  pass runs; no new graph variant. The cost is two passes over each chunk (the sort's keys, and the plain rows' logits
  back in place of the sorted ones). (The next item gathers the probabilities in that order.) Graph-replayed `sample` of
  64 filtered rows of 151,936 on the A5000: 4.79 ms with 16-row chunks (bb22638d), 5.57 ms with 4-row chunks, 6.64 ms
  with a second softmax and draw for the plain rows (622ab3ba; +2.7% TPOT on Qwen3-8B decode at batch 64, +2.0% at 32,
  +0.2% at 8), 6.02 ms with the index sort, 5.24 ms with it in place and the decode chunk below;
- a decode-only step (every sequence one logits row) chunks up to 4 × `ELEMENTS` logits, capped at `DECODE` (16) rows
  where `ELEMENTS` alone gives fewer (28 rows at 32K): 16 rows at 152K–248K columns, the previous decode chunking.
  Torch's softmax runs one CTA per row, so a 4-row chunk costs nearly what a 16-row one does: at 64 decode rows the
  4-row chunks cost ≈ 3% TPOT on Qwen3-8B (filtered `sample` 6.02 → 5.11 ms against 4.79 ms with 16-row chunks, 5.24 ms
  with the keys in place; plain 1.19 → 0.85 ms against 0.83 ms). Verify steps keep the 4-row chunk, so the verify tails'
  pool does not move (Muse Glimmer + DFlash2 at `max_seqs` 4: the same start peak and graph pool with and without the
  decode chunk); nor do decode tails of at most 4 rows (one chunk either way). The start's memory profile samples a
  filtered decode step of every slot, so the bigger chunk is in the KV budget (Qwen3-8B at `max_seqs` 64: the profile's
  decode step and its serving both took 16-row chunks, and 64 filtered sequences decoded together within it, graphed and
  eager). The row's bits do not depend on its chunk. The condition: graphs share one pool, so an engine that drafts at
  `max_seqs` above 4 and captures decode graphs can make its decode chunk the pool's peak, not its verify tail (at 8
  rows comparable to it, at 16 above it); every drafter lock runs at 4 today;
- one softmax a step: `distribution` and `sample` take the step's softmax in vocabulary order in one call (torch's
  softmax runs one CTA per row, so the 4-row chunks' softmax was most of their cost), and chunk only the filter: the
  sort (`_filter`: a filtered row sorted by its raw logits, its probabilities gathered in that order; top-k, then top-p
  as `c − q > top_p · c[−1]` over the top-k mass not yet renormalized, then min-p; any other row sorts by its index and
  keeps its softmax), the scans and the draw. The sort is of the logits, not the probabilities: distinct logits whose
  probabilities round equal would tie, and the tie broke by token id, so top-k kept the lower id where the reference
  keeps the larger logit (bf16 logits over 152K at T ≳ 1e5, or fp32 logits a probability ulp apart; both cases are in
  `test_draws_follow_the_oracle`). For T > 0 the raw order is the scaled one's, and where the division merges two values
  it is the reference's. Against sorting the probabilities (the 192 cases below): every token and law the same bits;
  graph-replayed filtered `sample` of 64 × 151,936 4.73 → 4.84 ms and the filtered verify tail 7.12 → 7.35 ms (the
  gather of q in logit order); the same graph pool (Muse Glimmer + DFlash2: 152 MiB). Graph-replayed on the A5000,
  bb22638d / d8188600 / 647dd4dc (the probabilities sorted): a verify tail of 4 × 8 rows of 202,048 (`distribution`
  kept, then `sample`) filtered 6.69 / 8.60 / 7.12 ms, plain 1.12 / 1.75 / 1.10 ms; decode `sample` of 64 rows of
  151,936 filtered 4.78 / 5.24 / 4.73 ms, plain 0.83 / 0.85 / 0.76 ms. Bits of 647dd4dc against d8188600 (the 192
  cases): greedy and plain rows the same tokens and laws, beside filtered rows too; filtered rows the same tokens (1,200
  of 1,200), their laws within 5 ulps, no token gaining or losing mass. Outside those cases, thresholds set at an fp32
  knife-edge (top-p at a cumulative sum, min-p at a ratio, ±1 ulp) can flip one token's membership: 446 of 2,000 such
  constructed rows, none in random ones; neither matches the double reference there, and 647dd4dc is closer (top-p 216
  of 1,200 rows off it, against 316; min-p 195 of 400, against 214). The trade: `sample` holds its own [R, V] softmax
  beside the verifier's p, so a verify tail's pool grows by about a logits buffer: Muse Glimmer + DFlash2 112 → 152 MiB
  (budget 5.314 → 5.280 GiB, about 1K tokens), Qwen3.8-27B + DFlash2 128 → 168 MiB (2.756 → 2.723 GiB), the RTX 4090's
  projected margin +0.19 → ≈ +0.155 GiB; chosen for the default path's speed (T 1 verify, filtered decode at bb22638d's
  speed). TPOT against bb22638d (ABBA, 3 rounds unless noted, a fresh process per arm; filtered rows on this branch's
  final tree, plain and greedy rows on 647dd4dc, whose paths the later commits leave alone): Muse Glimmer + DFlash2 at 4
  × 8, filtered +1.5% (6 rounds: median 1.0149, rounds 1.0142–1.0172 but for a first at 0.9953, as in the 3-round run;
  647dd4dc +1.2%, d8188600 +3.2%), plain +0.1%, greedy −0.1%; Qwen3-8B decode, filtered −0.05% at batch 8 and +0.1% at
  64, plain +0.04% and −0.4%. At batch 4 and 8 the A5000 runs at its power cap: the clock screen (p10 ≥ 0.9 · p50) fails
  narrowly in some cells (≈ 0.88), with both arms' clocks within 15 MHz. The filtered verify's +1.5% is the trade taken;
  two follow-ups remove it: a fused Triton filter over the sort's own values in place of the gather (D2's entry, §3),
  and the p reuse below. Follow-up (D2): the verifier calls `distribution` and `sample` apart, so `sample` cannot reuse
  p; drawing the plain token from p would bring the pool back near 112 MiB, but it needs a Sampler protocol method (the
  core API: e.g. the law and the step's draws from one call), as a std-only draw from p in vocabulary order would leave
  the sorted-order draw a filtered row takes without a drafter (an unfiltered row already draws p's vocabulary order,
  bit for bit);
- a temperature below `GREEDY_BELOW` (1e-5, in `reference.py`; the oracle agrees) is greedy, as 0 is. `admit` stores the
  row's temperature as 0, so its token, law and graph variant are a T 0 row's, bit for bit, beside sampled rows too, and
  no step decides it. Before, a temperature of 1e-38 (the HTTP schemas accept it) overflowed the scaled logits to
  infinities: the row's softmax was NaN and its token garbage. The floor: below it `logits / T` could overflow (|logit|
  above 3e38 · T); at it any logit below 3e33 scales finite, and a token 17 · T (1.7e-4) under the top logit holds under
  2^-24 of the top's mass, the draw's resolution, and all the tokens further down hold under it together beyond (17 + ln
  V) · T (≈ 30 · T at a 250K vocabulary), so only logits that near (or tied: greedy takes the first) could tell sampling
  from the argmax. A temperature above `HOTTEST` (the largest finite fp32) is taken as it: an infinite one (the schemas
  took `Infinity` and 1e400) made a masked logit's −inf / T NaN, so a constrained row's law was NaN and its draw could
  land on a masked token, and 1e300 did not fit the fp32 parameter row (`admit` raised inside the step, which stopped
  the engine). A NaN temperature is not at or above the floor, so it is greedy too, in `reference.probs` as well
  (`Engine.add` rejects it first). `test_greedy_and_logprobs` (fails before: T 1e-38 beside a sampled row; T inf and
  1e300 on a masked row).

So greedy, plain and filtered rows are each the same bits (token and law) alone, in any chunk, beside rows of any
other kind and run to run.

**Bits.** Against the previous commit (A5000, 128 cases: 1–40 rows, 16 to 248,320 columns, mixes of greedy, plain
and filtered rows, bf16-rounded logits): every `sample` token is the same (draws do not renormalize; the sort, the
softmax and the scan are row-count invariant), and so are the laws of greedy rows and of steps with no filtered row.
In a step with a filtered row every sampled row took the filtered path, and its law's total moves from torch's `sum`
to the scan's: 1,224 of 1,664 such rows bitwise, the rest within 3.8e-7 relative (an ulp or two), as the old code
already varied between an 8-row and a 16-row chunk. Filtered laws are now bitwise alone, in any chunk and run to run.
Engines (Muse Glimmer and Qwen3.8-27B with DFlash2, 4 prompts at once at greedy, T 1, T 1 top-p 0.95 top-k 64 and
T 0.7 min-p 0.05): the same tokens, spec counters and drafts; the drafter's published laws move by those ulps.

The per-row path, against the commit before it (A5000, 192 cases: 1–40 rows at 16 to 248,320 columns, including
plain-only and greedy-and-plain steps): greedy rows (316), plain rows in steps without a filtered row (660) and
filtered rows (1,200) keep their tokens and laws bit for bit; the 464 plain rows beside a filtered row now equal
themselves alone, token and law.

**Tests.** `test_a_sampled_row_is_the_same_alone_and_in_a_chunk`: greedy, plain and filtered rows, on CUDA and the
CPU (fails before: the 16-row `sum`; then a plain row beside filtered rows against alone).
`test_a_verify_tails_sampler_peaks_at_a_few_rows` (32 × 202,048 filtered, law and draw): 247 MB before, 75 MB after,
76 MB with the per-row path's index sort, 102 MB with one softmax a step (`sample`'s own beside p); the
bound 129 MB.

