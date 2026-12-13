# v1 — First-use JIT: nothing compiles while serving

Status: **built; reviewed; locks to propagate (the core unit moved).**

Holon compiles its kernels and captures its graphs at the start, so a request never waits on a compiler. Three
measurements on Qwen4-35B-A3B (the RTX 3090 lock on an RTX A5000) broke that rule:

- **B, alignment.** Triton specializes an int argument on `== 1` and on divisibility by 16. The start's profile and
  captures step only multiples of 16, so a first prompt whose last chunk is not one compiles new variants: hc
  `_down_x3`, `_up_mix_x3`, `_act`, `_prep`, `_mix_out`, `_mm3`; gdn `_conv`; fla
  `chunk_gated_delta_rule_fwd_kernel_h`; qsa `_score` and `_attend`; triton_attn `_paged_prefill` (its dense path:
  the start's profile runs only the sparse one). A first 1,000-token prompt took 7.9 s to its first token (MTP on;
  0.28 s once compiled), a first 3,000-token one 60 s (55 s of them qsa `_score` and `_attend`).
- **C, one row.** A prefill ending a prompt samples one row: the model head's hc `_mix_gemv` and `_down_gemv` run at
  `T == 1` on its Q8_0 weights (the start held `T == 1` only for bf16 ones, the MTP head's), and xgrammar `_apply` at
  `n_rows == 1` (the start ran it at the verify width only). The head, not the MTP head, as first thought. The format
  differs by lock (the RTX 5090's head is i8/fp16), so the warm-up runs the loaded model's own head: no format is
  named. (`CUDA_MODULE_LOADING=EAGER` is no fix: on the RTX 5090 it added 21–23 s to the start, clamped the context
  and slowed MTP prefill ≈ 10%.)
- **Late compiles** (minute 91 of a 256K RULER run): a one-token prefill step after a prefix hit, hc `_mm3`, `_prep`,
  `_act`, `_mix_out` at `T == 1` — class B and C at the edge.

The fla kernel's "varlen" key in the first reports is its SNAPSHOT variant: an in-step checkpoint publish at a
prompt's end (`recurrent.policy` `prompt_end`), which no start step made. Not here: the long-context branch's qsa
`_topk` CAND and `_score` keys that depend on reach (that branch turns `_score`'s specialization on `rows` and
`limit` off, bit-equal); under the contract below, a reach dependence a kernel keeps must show in its planner's
graph key when that branch merges.

## Design

`Executor.warm_up` runs the eager steps serving can take, on the padding slot (a sink for its own state:
`holon.api.Slot`). It runs in `state_memory`, after the profile, on the minimum pools: there a step of any size has
its activations without a shared object's loan (`moe.lend_peak`: after the final materialize the pools hold all but
the lent steps' reserve, and a 4,096-token warm step ran out of memory). With an explicit `--state-memory` (no
profile, no loan) it runs after the materialize. Then graph capture, as before. It runs on a GPU only (CPU kernels
never compile at first use; the unit tests' CPU engines skip it, and the toy test calls it itself). It is generic: no
model, kernel, weight format or size in core — the steps run the loaded model, so each lock's formats are the ones
warmed.

- **Counts** (`warm_counts(limit)`): every count to 16; in each power-of-two range (p, 2p] its first count p + 1
  (odd, and one past every power of two to p, so loops in power-of-two passes end in a one-row pass) and its last,
  2p; 18, 20, 24 (2, 4, 8 modulo 16, for kernels that take a multiple of the count); and `limit` and its last
  multiple of 16. Triton's classes are `== 1`, `% 16 == 0` and other; launchers choose tiles by size at powers of
  two, and a kernel given `t` as a constexpr (≤ 16) gets each.
- **Steps** (`warm_shapes`): each count in one row, in two and in sixteen rows (a row count of each class), the extra
  rows a token each and a row longer than `max_model_len` split as the profile's; and every row count to `max_seqs` of
  a token each. Each step is planned as one that ends prompts: every row sampled, drafting after itself at the widest
  k, masked where a logits processor is selected; with an in-step publish where its last row crosses a Slot spec's
  `in_step` grid (and once without), as a prompt-end checkpoint does; with mixed steps, once unmixed and, where its
  rows before the last are one token each and its last is a chunk a mixed step takes (`chunk_with_decode`), once with
  those rows decoding.
- **Reach regimes** (`_regimes`): a planner may switch kernels as a row reaches further (qsa: dense below its limit,
  sparse above). The bisection that finds graph keys over reach (`_bisect`, shared with `_reach`) finds where any
  planner's or sub-step planner's key changes, at each width; each step runs once per regime it fits, from a
  page-aligned start there and run from 0, as graph padding does.
- **The rest:** the head alone on each count up to `PROMPT_LOGPROB_CHUNK` (prompt logprobs), and eager decode and
  verify steps of every width at every row count to `max_seqs` (logprobs make them eager, at their exact row count;
  triton_attn's decode splits, a constexpr, change at row counts that are not powers of two).

The contract this relies on, for kernel plugins: a JIT kernel's specialization may depend on a step's token count
(Triton's classes, thresholds at powers of two, its exact value to 16) jointly with its row count's Triton class
(`== 1`, `% 16`, other), and with whether the step is mixed; on the row count's own thresholds independently of the
token count; on its decode rows' count in any way, independently of the other counts; on a row's reach only where
the planner's decode or verify graph key changes with it (`GraphKeyed`: a prefill path switches with reach only where
that key does); and not on a pool's size (the warm-up runs on the minimum pools: no capacity-derived int argument,
and views stay 16-byte aligned at any size).

A plugin may warm kernel variants it can enumerate itself where no planner key can carry them. Such a warm runs
outside graph capture, bounded by the configured limits, and inside the start's warm-up window: from the start's
kernel line (printed before the memory profile) to the end of `warm_up`, so on a step's first eager call there (the
profile's worst step, or a warm step). The first case is QSA on the long-context branch (`warm_select`): its eager
prefill and mixed steps narrow the index table's width with reach (`cols = ceil(reach / (16 · page)) · 16`), and
`_topk`'s CAND and `_score`'s sub-batch remainder follow that width; no graph key carries reach there, and the
minimum pools cannot hold a 131K–262K-reach step, so Select warms those variants on tiny inputs sized from the table's
full width, on its first eager call.

**The marker.** A warm start would repeat the warm-up's steps only to load what the JIT cache already holds. So a start
whose window added no entry to the JIT cache (Triton's directory, `platform.jit_cache`) leaves a marker file there,
`holon-warm2-<key>` (the `2`: v1-long-context's slack fix counts the figure it keeps without the tensors the warm-up
leaves allocated, so no marker from before it is read); a start that finds its marker prints `holon: kernels warm (cached)` and runs only the first warm
step, once in each reach regime (so a plugin's first-call warm on any regime's path still runs before serving). The key
hashes this engine's plan (`plans.plan_of`: the kernel bound at each site with its facts, the settings that shape steps
— `max_seqs`, `max_step_tokens`, `max_model_len`, `chunk_with_decode`, `max_draft_tokens`, the plugin options …), the
code that runs by each file's size and time (the plan's code hash leaves out comments and line positions, which a Triton
kernel's key keeps), the GPU's fingerprint (name, compute capability, SM count, CUDA and torch), torch's version and
Triton's own cache key (its build's hash, the environment variables that invalidate it). Clearing the cache clears the
marker; a first start compiles (no marker), the second loads and writes it, later ones skip. A cached start's skipped
steps load their kernels' modules when serving first takes them, outside the budget its profile measured; so the marker
keeps what a full warm-up's loads took (`Executor.warm`), and a cached start holds back the part of it that it has not
loaded yet. (16 MiB on the RTX 3090 lock. The figure is read device-wide, as the profile's free reads are, so another
process allocating during a full warm-up would skew it, and the marker keeps the skewed figure until the cache is
cleared.) A stale marker could only cost compiles while serving, never correctness. The kernels on these paths that use
`triton.autotune` (vendored fla) take one pinned config (`kernels/fla/vendor/utils.py`), so a skipped start benchmarks
nothing (0 Autotuner benchmark runs, measured below).

Why not `do_not_specialize`: it would take `== 1` and the alignment specializations from the decode graphs' kernels
too (slower code, and maybe different bits), needs one edit per kernel and plugin, and misses specializations that
are not ints (fla's SNAPSHOT constexpr, launcher tile choices). Warming keeps every kernel's code and bits as they
were.

## Proof

Qwen4-35B-A3B UD-Q4_K_XL, the RTX 3090 lock on an RTX A5000 (`holon serve`'s own configuration, in-process), each
run a fresh process on an empty Triton cache. Every Triton JITFunction's and Autotuner's entries are counted before
and after each leg; every compile after the start is logged with its key and frames. Legs: `first1000` (prompts of
1,000 to 1,015 tokens, one at a time); `long32k` (32,768, 32,001 and 32,777 tokens); `conc` (prompts beside each
other, 1 to 13 at once, of 1 to 4,097 tokens, greedy and sampled); `lp` (logprobs, prompt logprobs, stop tokens,
JSON constraints); `prefix` (a prompt P of 1,024, 4,096 and 2,112 tokens, then P + 1, + 17, + 100: a prefix hit
leaving one token is a one-token prefill); `cold64` (8,192·k + 64 tokens); `rows` (every row count to `max_seqs` at
once, logprobs on every other); `sweep` (every prompt length 1 … N, two tokens each: every last chunk modulo 16);
`aligned` (a process's first prompt 1,024 tokens, then 2,048 JSON-constrained, then 4,024).

| Configuration | Legs | Compiles after start: main | branch |
|---|---|---|---|
| MTP on (lock) | first1000, long32k, conc | 16, 3, 27 | 0, 0, 0 |
| MTP on (lock), a second process | lp, prefix, cold64 | 27, 9, 2 | 0, 0, 0 |
| MTP on (lock) | sweep 1 … 4,200 | — | 0 |
| MTP on (lock), a third process | aligned | — | 0 |
| MTP on, `moe.lend_peak` on (the RTX 5080's loan) | first1000 … cold64 | — | 0 |
| MTP off | first1000, long32k, conc, lp, prefix, cold64, rows, sweep 1 … 600 | — | 0 |
| MTP off, mixed steps (`--chunk-with-decode 512`), 24 sequences | first1000, conc, lp, prefix, cold64, rows, sweep 1 … 300 | — | 0 |

Main's counts are new entries in the order the legs ran (the second process's on a warm disk cache: loads of the
kernels an empty cache compiles); after `lp`, `prefix` still took fla `fused_sigmoid_gating` and hc `_down_gemv` (the
one-token prefill), and `cold64` qsa `_attend` and `_merge`. The branch's start holds 152 kernels (main's 80).

**Bits.** Output digests are identical on main and the branch for every leg both ran to the end (bits: 13 prompts
greedy and sampled, one and two at once; first1000; long32k; conc; lp; prefix; cold64): the warm-up changes no kernel.

**Speed** (solo on the card, warm cache, 5 repetitions after one; mean ± sd): prefill of 4,096 tokens 4,463 ± 38
tok/s on main, 4,464 ± 16 on the branch; of 16,384 tokens 4,370 ± 32 and 4,357 ± 20; decode tg128 at depth 512, one
sequence 189 ± 42 and 194 ± 35, two sequences 247 ± 48 and 249 ± 46. Decode graphs keep their `== 1` and alignment
specializations.

**Memory.** The profile's free read and the state pools are unchanged (19.66 GiB, free 20.53 GiB, peak 0.62 GiB, in the
proof's runs; the marker's runs below, 19.65 GiB both for a full start and a cached one). Triton modules now load before
the free read, so their memory counts inside the budget (before, they loaded while serving, outside it).

## Cost

| Start (RTX 3090 lock) | main | branch |
|---|---|---|
| MTP on, empty Triton cache | 173 s, then ≈ 50 compiles in the first requests | 259 s (warm-up 132 s) |
| MTP on, warm Triton cache | 84.6 s | 112.4 s (warm-up 34.0 s) |
| MTP on, warm Triton cache with its marker | — | 80.2–83.3 s (warm-up 0.28 s) |
| MTP off, mixed steps, 24 sequences, empty cache | — | 313 s (warm-up 132 s) |
| MTP off, mixed steps, 24 sequences, warm cache | 65.9 s | 124.6 s (warm-up 55.4 s) |

On main the empty cache's compiles land on the first requests instead (7.9 s to a first 1,000-token prompt's first
token, 60 s to a 3,000-token one's).

The warm-up's 69 step shapes take ≈ 180 steps on this lock: ≈ 0.1 s per small eager step (its fixed cost: 40 layers,
the drafter's sub-steps, sampling), ≈ 0.75 s per 4,096-token step. Shapes of at most 16 tokens take 6.7 s, 17 to 128
tokens 4.9 s, 129 to 1,024 tokens 8.0 s, more 12.0 s. The families at every row count grow with `max_seqs` and the
widths: at 24 sequences with mixed steps, 101 shapes in 55 s (a first cut, with mixed steps' decode rows of each
class beside every count, took 89 s; the contract does not need it). On an empty cache, hc `_mix_rows` dominates: its
`t` is a constexpr from 2 to 16, 33 variants and 85 s of the start's 139 s of compiles (profile, warm-up and capture
together; `_topk` 7 s, `_attend` 6 s next).

A cached start (the marker) runs one warm step per reach regime and loads the rest of its kernels from the cache when
serving first takes them: 41 loads over the probe's legs, none compiled (no new cache entry), 0 Autotuner benchmarks;
the same digests. A first 1,000-token prompt then waits 122–136 ms longer for its first token (409–416 ms against
279–294 ms for the second; a full start's first, 297 ms) for 12 loads; main on a warm cache waits as long (435 ms
against 283 ms, 15 loads): no regression against main; module loads, about 15 ms each (the cache's disk sets that). A
first 32K prompt waits no longer. Its state pools match a full start's (19.65 GiB each, the cached start's peak 16 MiB
higher for the modules it holds back).

`warm_up` runs before the context clamp, so after one it may warm reach regimes serving no longer reaches: time only.

Follow-ups, not here: in hc_triton, fewer `_mix_rows` variants (85 s of an empty cache's 139 s; a plugin change, its
bits to check). Not taken: padding eager logprob decode and verify steps to the graph bucket, as graphed ones are (it
would drop the eager decode family, but change logprob steps' bits against main).
