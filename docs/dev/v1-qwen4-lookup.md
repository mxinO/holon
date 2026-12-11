# v1 — MTP with prompt lookup: Qwen4-35B-A3B's locks for agent and coding work

Status: **design rev 2** (2026-12-11), to the challenge panel (A correctness against the code, B generality and
simplicity, C performance, numerics and testability). The owner approved the milestone on 2026-12-11 ("we need also
support this, let's do it"). §1–§9 are the design and its predictions, fixed before the bars are measured (rev 2's
from spikes S1–S9 on an RTX A5000, §6); §10 the review log.

**Scope.** Qwen4-35B-A3B's locks draft with the checkpoint's MTP head at k = 2 (`docs/dev/v1-qwen4-agents.md` D6).
When a reply copies text from its own context — a file rewritten with a few changes, an agent's `edit_file` call
quoting the lines it replaces, quoted tool output — the target accepts nearly every MTP draft (spike S1: 2.67–2.87
tokens a pass of the 3 possible), so the narrow window caps the speed, not the drafter. This milestone adds a drafter
that keeps MTP by default and lets a lookup into the request's own context take a row over, and draft past MTP's k
where the reply is copying a long run; a draft policy that widens the verify step only where a copy is under way and
the measured cost pays; the one core seam that keeps a wide step from growing every verify buffer by the product of
rows and width (a verify step's most tokens, declared by the policy); an edit-heavy benchmark from public material;
and the four locks (RTX 5080, 4090, 3090, 5090) with it on by default where it wins. Nothing model-specific: the
drafter composes any deterministic base drafter with the device lookup.

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

`offload_ctx.py` runs every Holon arm here at the lock's own `max_seqs` (`--seqs`, D8) and pairs two arms with
`compare`: decode tok/s over the tokens both emitted alike (greedy outputs of two drafters part where a verify width's
last bits move an argmax: S5 3 of 12 edit requests, S9 4 of 9 prose cells; a request parted before 64 tokens is
reported, not judged).

1. **Exact.** (a) CPU, tiny Qwen3.5 with an MTP head: greedy speculation with `drafters.hybrid` emits what plain
   greedy decoding does, at depth 0 and 1, with prefix hits, lookup take-overs and wide verify steps both counted (> 0)
   (`plugins/tests/test_mtp.py`); the core seam's clamp and sizes on a toy declaration, with plain decoding's output
   (`core/tests/test_plans.py`); the lookup's CUDA search equal to its torch ops (`plugins/tests/test_ngram.py`, GPU).
   (b) GPU, Qwen4 at each new lock's engine: `holon_judge bounded` (spec against plain, greedy) passes on an RTX A5000
   at the RTX 3090 lock's table, and `holon_judge snapshot --runs 3` is run-identical at every new lock (through
   `tune`). (c) Sampled rows keep the target's law: the hybrid's drafts are deterministic functions of the committed
   tokens, which `std.spec.rejection` (one-hot q, m04 D5) and `std.spec.greedy` (the sampler's own counter-keyed draw)
   already verify exactly; no new verifier path. Predicted: pass.
2. **Edit workload** (`bench/edit_trace.py`'s 12 requests, D8, each its reference reply's length, batch 1, greedy;
   3 ABBA rounds; the hybrid lock against the MTP lock): per round, the geometric mean over the 12 requests of the
   paired decode ratio (hybrid / MTP), and per kind (rewrite, edit, short, quote) over its 3. **Pass if every round's
   12-request ratio ≥ 1.10 and every round's kind ratios ≥ 0.98, on every card; fail if every round's 12-request
   ratio is < 1.10, or some kind's ratio is < 0.98 in every round, on any card; else 3 more rounds and the median
   round of 6 decides both.** Predicted: 1.18–1.28 on the 24 GB and 32 GB cards (S9 on the A5000: 1.28 / 1.21; kinds
   rewrite 1.6, edit 1.2, short 1.08, quote 1.02–1.05); 1.10–1.20 on the RTX 5080 (its wide step costs more, §9).
3. **No regression elsewhere, batch 1** (the D11 cells of `v1-qwen4-35b.md` §8: `offload_ctx --corpus qwen4`, 1K /
   4K / 32K, spans 0–2, 3 ABBA rounds, same session). Decode: a cell regresses if every round's paired ratio is
   below 0.98. Prefill: per context, the median over its spans of the paired prefill ratio (a one-off stall of
   ≈ 70 ms lands in some 1K prompt of a run, either arm: S8, S9) regresses if it is below **0.92 at 1K, 0.97 at 4K,
   0.98 at 32K** in every round. **Pass: nothing regresses on any card.** The prefill bars are the design's price,
   not noise: the wide width's graphs take ≈ 1.4% of the expert cache on the RTX 3090 lock (§7), and a 1K prompt
   streams the experts the cache misses — the MTP lock held to the hybrid's pools takes the same +20 ms on a 1K prompt
   (S9 control); at 32K the prompt is compute-bound. Predicted: decode 0.98–1.02 where the outputs agree, ≥ 1.4 on a
   span that repeats itself (1024/2); prefill 0.92–0.95 at 1K (borderline: escalated with the evidence if it fails),
   0.99–1.00 at 4K and 32K.
4. **Agent bench not worse** (`bench/agent_bench.py`, the agents milestone's trace and protocol, 3 ABBA rounds,
   `holon serve` at the hybrid lock against the MTP lock): per phase (alternate, concurrent, side), the round's
   paired ratios of decode tok/s (hybrid / MTP) and of the TTFT sum (MTP / hybrid). Replies end at EOS, and a width
   change can move a greedy completion (`v1-qwen4-agents.md` D6), so wall time is reported, not judged. **Pass if, in
   the median round, every phase's decode ratio is ≥ 0.98 and TTFT ratio ≥ 0.95; fail if one phase's decode ratio
   is < 0.98 or TTFT ratio < 0.95 in every round; else 3 more rounds.** Predicted: decode 1.00–1.10 (its edit
   turns), TTFT 0.95–0.99 (turns' prompts are a few thousand new tokens past a prefix hit: acceptance 3's prefill
   cost, diluted).
5. **Strata on the same edit trace** (reported, not a gate): Strata `209be8e61` with its lookup on (the S-rec arm
   without `--suffix-draft 0`: its serve defaults, lookup windows up to 12 at batch 1) and off, on the same card and
   trace; each engine's gain (lookup on / off) beside the absolute rates (which mix in the two engines' offload
   designs). Predicted: Holon's gain ≥ Strata's on the rewrites, within ±10% elsewhere.
6. **Memory.** The hybrid lock's state pools (`holon: GPU memory: state pools …`) are at most 256 MiB below the MTP
   lock's on every card, the same engine flags otherwise; host RAM unchanged within 64 MiB. Predicted: 150–220 MiB
   (§7; S9 on the RTX 3090 lock: 184).
7. **Locks.** For each card where acceptance 2–4 and 6 pass, written through `holon_tools tune --spec-cost` with
   approval delegated: snapshot run-identical ×3, L2 in the reference form passing (`v1-qwen4-35b.md` D15a),
   `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag picks it, serves 33,792 tokens, xgrammar, swap 0.
8. **Propagation.** The core seam (D5) moves the core; `drafters.mtp`'s and `drafters.ngram`'s sources move (D1). Every
   committed lock whose pins move advances byte-identical (×3): today's heads drafting with `drafters.mtp` are
   Qwen4-35B-A3B's on the RTX 3090, 4090, 5080, 5090 and Qwen3.8-Flash-Next's on the RTX 5080, 5090
   (`scripts/ci/check_lock_impact.py`), and those the core's move reaches; the RTX 3090 on the desktop of the earlier
   rounds; `scripts/ci/check_locks.py --release` passes on the branch. Predicted: byte-identical everywhere (a policy
   without the new hook sizes everything as before, §5).
9. **Code.** One core seam (§5) proven on a toy declaration; full suite on a GPU and `scripts/ci/run_all.sh` green;
   the panel's code review clean.
10. **Docs.** The README's Qwen4 section, `bench/README.md` (`edit_trace.py`, `offload_ctx.py compare`), this record,
    `docs/plan.md`.

## 2. What Holon has today (cited)

- **Drafters** (`plugins/holon_plugins/drafters/`): `mtp` drafts `plan.draft_k` tokens greedily by one-row sub-steps
  after every step (`mtp/plugin.py`, `run`; `substeps(k) = [1] × k`, `lookahead(k) = k`); its absorb pass reads the
  step's rows from `query_start`, `positions` and `n_accept`, not from `draft_k`. `ngram` is device prompt lookup over
  a per-slot history row, at the engine's maximum k with `n_draft` 0 on a miss (`ngram/plugin.py`;
  `docs/dev/m04-spec.md` D7). One drafter per engine (the `drafter` slot).
- **Verify width is per step:** the policy's `k(seqs)` sets every row's width 1 + k (`core/holon/api/decoding.py`,
  `DraftPolicy.k`; `core/holon/core/sched.py`); a row's own `n_draft` may be smaller, its padding never accepted
  (`std/holon_std/spec/greedy/verifier.py`, `real`; `core/holon/core/executor.py`, `_derive`: drafts past `n_draft`
  are token 0); a row's drafts past the step's k are not read.
- **What the policy sees:** `seq.n_draft`, the drafts the drafter wrote for the row's next step, reaches the host one
  commit late; `observe(seq, k, n_draft, n_accept)` is called before `seq.n_draft` is replaced
  (`core/holon/core/engine.py`, the commit), so inside it `seq.n_draft` is the count this step verified. At depth 1 the
  k of step N is chosen knowing the drafts verified at N − 1, not N's.
- **Sizes:** every buffer that holds a verify step's tokens is sized by `max_seqs · (1 + max_draft_tokens)`: the
  executor's token and logits buffers and masks, the MoE offload store's graphed staging slots
  (`std/holon_std/moe/offload.py`, `_rows`: `top_k ×` that many experts in every class, out of the expert cache:
  `std/holon_std/tiered/store.py`), its kinds (`tiered/store.py`), the SSD rows (`tiered/rows.py`), GDN's replay
  inputs (`mixers/gdn/units.py`), Qwen4's PLE saved C (`models/qwen4_exp/units.py`), DFlash's features. One verify
  graph per declared width per bucket per sampler variant (`executor.py`, `_graph_variants`; `engine.py`,
  `_verify_widths` from the policy's `ks()`), captured at start at position 0; a graph whose planners key it by how
  far a row has reached (QSA's dense attention to 2,051 tokens, `mixers/qsa/units.py`, `IndexPlanner`) is captured
  on first use past it.
- **Composition without imports:** plugins are bound by Ref, never imported by each other (`pyproject.toml`
  import-linter contracts); `BuildCtx.unit(Ref, **site)` loads the providing plugin, builds its registered factory and
  records it in the lock (`core/holon/core/build.py`; `api/model.py`: "a composite unit forwards … a unit it wraps by
  Ref, without importing it"). DFlash registers a unit beside its drafter.

## 3. Prior art (each checked against its source)

- **Prompt Lookup Decoding** (A. Saxena, 2023, github.com/apoorvumang/prompt-lookup-decoding): match the last n-gram
  (3, then 2, 1) earlier in the text, draft the tokens after it (10 by default), verify as usual; ≈ 2.4× on
  summarization and context QA. Holon's `drafters.ngram` is this on the device.
- **LLMA** (N. Yang et al., "Inference with Reference: Lossless Acceleration of Large Language Models",
  arXiv:2304.04487): copy k tokens from a reference after a match of the last n tokens, verify in one pass; k 14–18
  best, gains flat past ≈ 15.
- **SuffixDecoding** (G. Oliaro et al., arXiv:2411.04975, NeurIPS 2025; the agentic and hybrid parts are its v2/v3):
  suffix trees over the prompt and previous outputs; the draft is capped at α × the match length; per step it uses
  its own draft when the draft's score clears a threshold, else falls back to EAGLE-3. Our cap (D2) and per-row
  take-over (D3) follow it.
- **REST** (Z. He et al., arXiv:2311.08252, NAACL 2024): retrieval from an external datastore by suffix match (not the
  request's own context) — the cross-request variant we defer (§9).
- **Lookahead decoding** (Y. Fu et al., arXiv:2402.02057, ICML 2024): Jacobi iterations fill an n-gram pool verified in
  parallel; prompt n-grams may join the pool — not used.
- **SAM Decoding** (Y. Hu et al., arXiv:2411.10666): suffix automata over a corpus and the request; per step its own
  draft or an auxiliary drafter (EAGLE-2) by match length — the closest published hybrid. No public work pairs a
  model's own MTP head with prompt lookup per step except Strata.
- **Strata** (`209be8e61`, MIT; ideas only, no code taken), read from its source; the points used:
  - per verify round, MTP drafts are always made; the lookup (a trigram hash, ≤ 4 recent positions each, the longest
    backward match up to 64, `engine/src/spec/suffix_drafter.cpp:232-254`) proposes up to 11 tokens;
  - **agreement gate:** the lookup is considered only when its first token equals the MTP's first draft
    (`engine/src/program/generate.cpp:23451-23452`);
  - **choice:** `DraftPolicy::choose` (`engine/src/spec/draft_policy.cpp:577-616`) compares the MTP window's measured
    tokens per ms against `E(k) = 1 + q + … + q^k` over each allowed lookup width's cost; q per match-length bucket
    (< 6, < 12, < 24, ≥ 24) from decayed counts (0.97) of accepted drafts and short rows with priors {0.75, 0.88,
    0.93, 0.96} worth 4 observations (`:486-493`, `:680-684`); margin 0.03;
  - **costs** are host wall times per width, learned online (EMA 0.1) with probes; a fixed table
    (`--draft-costs`) exists "for repeatable output" (`draft_policy.hpp:21-26`) and is the default only on Metal;
  - **windows:** `--lookup-max-t` 12 by default only for one conversation on one GPU (`engine/include/strata/core/
    lookup_default.hpp:1-28`); plain `--batch` slots get no lookup at all, and the opt-in pipelined-slot lookup
    measured no gain (`terminal/data/settings-register.json`, its note);
  - **chain** (`--lookup-chain`, opt-in, off by default): a lookup continued past the pending MTP drafts;
  - **failed alternatives:** taking the lookup whenever it proposes more than the MTP lost 2–8% on ordinary text
    (`draft_policy.hpp:3-7`); a match-length gate for windows past 8 was reverted (git 394af4cd0 → e20842779);
  - its "+11–18% on file rewrites and edit turns" (`docs/DETAILS.md:1297`) rests on runs whose prompts are not public.

## 4. Decisions

**D1 — the drafter composes two others' units; no drafter seam in the core.** `drafters.hybrid` builds its base
(`hybrid.base`, default `drafters.mtp@1`) and the lookup (`drafters.ngram@1`) with `ctx.unit(Ref, target=…)`:
`drafters.mtp` and `drafters.ngram` each register their existing `build` as a unit (`unit.drafters.mtp@1`,
`unit.drafters.ngram@1`; one line each); ngram's `run` splits into `_record` (the history writes), `_lookup` and the
table writes, and gains `propose` (the lookup without the writes, with the match length) and a site parameter
`n_max` (`ngram.max`'s default). The hybrid forwards `admit` to both and `substeps` / `lookahead` to the base at the
capped k; it refuses a base with draft laws (`q_support`) and composed drafters with hooks it does not forward
(`rewind`, `stats`); where `max_draft_tokens` ≤ k there is no room past the base's drafts and it returns the base
itself. Why no core seam ("several drafters per slot"): the composition is one plugin's policy, `ctx.unit` is the ABI's
way to wrap a unit by Ref, and it pins the composed plugins in the lock (`BuildContext.used`).

**D2 — the lookup: the longest agreement, on the device, in one kernel.** Rev 1 kept ngram's rule (the latest
occurrence of the last 3-gram, else 2-gram) and capped the draft at the match length. The replay of S3's outputs
(§6) found the latest trigram is often the wrong source in code (a trigram such as `"\n        self"` recurs; the latest
occurrence is in the reply's own earlier lines): 81% of rewrite positions had a usable proposal (n > 2, its first two
tokens right) against 98% with the longest agreement. So the lookup's rule becomes: the earlier position whose
preceding tokens agree longest with the row's end, counted to `ngram.max` (16 for the hybrid, `MATCH`; 3 by default
for `drafters.ngram`, whose behaviour is then unchanged: the latest occurrence of the longest of the last 3 / 2
tokens), at least `ngram.min`, the latest of equals. The drafts are the k tokens after it, capped at that agreement
(SuffixDecoding's α = 1: a fresh 3-token agreement proposes 3, a copy in progress the full window). One Triton launch
on CUDA (`drafters/ngram/kernel.py`: per row and block of positions, the agreement over n_max, an atomic max of
agreement · L + position), 0.027 ms a step at 33,792 tokens against 0.12 ms for rev 1's torch lookup and 0.7 ms for
the same rule in torch ops (an RTX A5000); the torch ops stay the CPU path and the test's reference.

**D3 — per row, on the device: the lookup takes a row over where the base's first draft agrees, and drafts past k on a
long agreement.** After both run, a row takes the lookup's drafts iff the lookup proposes n > k (`spec.k`, the policy's
narrow k: one key, read by both) and its first token is the base's first draft (Strata's gate; `hybrid.agree=off` drops
it — for tests whose random head never agrees); else the row keeps the base's drafts, at most k (a base that drafts past
the k it was given is clamped). A taken-over row drafts all n where the agreement is at least **`WIDE` = 9** tokens,
else k of the lookup's (a narrow take-over). So **`n_draft` > k exactly when the lookup took the row over on a long
agreement**, by construction. The base drafts at most k even on a wide step (its view of `plan.draft_k` is capped).
**Rev 2, `WIDE`:** S5's code let every take-over draft past k; on the D11 prose cells (S6) it lost 5–16% on four of six,
while never going wide gained 0–10% (the lookup's second token beat MTP's there). A replay of greedy outputs by
agreement (`local/`; the S6 / S5 references) shows why: in prose the drafts after an agreement of 3–8 tokens are
accepted for 1.2–3.0 tokens on average, after 9–15 for 3.7–5.0; in the edit kinds 4.2–5.2 from 6 on. S7 screened `WIDE`
9 and 12 against none: on the trace 0.98 / 0.95 of none's gain, on prose both recovered the 4K cells (0.98–0.99 against
0.85–0.95); 9 kept more of the short edits. **Rev 1 → 2, the gate:** panel C (M2) proposed gating on all k drafts, so
that a narrow step verifies the base's own drafts; S4 and the replay measured it: on the rewrites 38% of wide steps then
found the row handed back to MTP (MTP's second draft disagreed though the copy went on), and the replay's 12-request
geomean fell from 1.32 to 1.09 (§6), while on prose the two gates measured alike (1.00 / 1.00). The first-token gate
stays. A narrow step on a taken-over row verifies the lookup's second draft instead of MTP's; acceptance 3 measures what
that costs. No chain (Strata's `--lookup-chain`): deferred (§9).

**D4 — the policy: `std.spec.cost_k`, expected tokens per cost, one request at a time, a copy under way.** A step
verifies the narrow width (1 + `spec.k`) or, with one running request that no logits processor constrains, the wide one
(1 + `max_draft_tokens`); wide when the request is copying — its last verified row was a take-over past k that accepted
every draft it verified, and its latest drafts (`n_draft`, n) are past k too — and they promise more tokens per cost
than narrow by 3% (Strata's margin). **Rev 2, the copy rule:** at depth 1 the policy picks step N's width from the
drafts N − 1 verifies, before N − 1's outcome is known, and a single take-over is often a phrase that recurs, not a
copy: in S8's prose half the wide steps verified MTP's 2 drafts (the copy had ended: `6:2` in the probe's trace) or
accepted 0–1; requiring the previous row to have copied all it verified cut those (S8 → S9, with D8's warm-ups: the 1K
and 32K prose cells 0.91–0.97 → 0.99–1.01) at one narrow step per copy on the trace. Expected tokens: narrow, 1 + q + …
+ q^k; wide, p · (1 + q + … + q^min(wide − 1, n)) + (1 − p) · the narrow rows' running mean (EMA 0.05, prior 1 + 0.6·k).
q is the per-token continuation rate of lookup rows in n's bucket (< 6, < 12, else; with `drafters.hybrid` at
`max_draft_tokens` 6 nearly every wide row is in the second), from decayed counts (0.97) of accepted drafts and of rows
that stopped short, priors {0.75, 0.88, 0.93} worth 4 (Strata's estimator); **p** (panel C M3) is the decayed share of
wide steps whose row still had the lookup's drafts when verified, prior 0.8 worth 4: at depth 1 the policy reads
`n_draft` one step late and a copy may have ended there, and p charges that waste to the wide width (at depth 0 it stays
at 1). Constrained rows stay narrow: each draft needs a grammar mask computed on the host, and the agent bench sends
none (panel B M4; deferred, §9). After a preemption a row has no drafts (`seq.n_draft` = 0, D5), so nothing is learned
from its re-prefill. Everything is learned from committed outcomes only, so the widths a run picks, and its trace,
repeat run to run given its requests in order (what the policy learns carries across requests: the benchmarks' warm-up
and order are fixed). **Why not `fixed_k`:** one policy per module; its table of k by rows is a different job, and
`cost_k` refuses a `spec.k` table with a clear error.

**D5 — the core seam: a verify step's most tokens, declared by the policy.** Panel C (B1) found rev 1's memory
estimate missed the MoE offload store's graphed staging slots: `top_k · max_seqs · (1 + max_draft_tokens)` experts in
each of the six classes (four target, two MTP), out of the expert cache — at `max_draft_tokens` 12 and `max_seqs` 2,
971 MiB more than the MTP lock's on the RTX 5080, 4090 and 3090. The wide step runs at one row, so the step's most
tokens are max(`max_seqs` · (1 + k), 1 + `max_draft_tokens`), not their product. **Today → change:** a draft policy may
declare `verify_tokens()` (`holon.api.hooks.DeclaresVerifyTokens`, ABI 1.11, additive): the most tokens of a verify
step it asks for. The engine builds the policy before the model (it reads only options), passes the units
`max_verify_tokens` (absent the hook: the product, as today), sizes the executor's token, logits and mask buffers by it,
captures a width's graphs only for the buckets whose rows it holds, prices each graph's execs per bucket that captures
it, profiles the verifier at the widest width it holds, and drops a step that would not fit to the widest declared k
that does (`_draft_k`; a policy that keeps its promise never meets it). std's sizers (`moe/offload.py`,
`tiered/store.py`, `tiered/rows.py`, `mixers/gdn/units.py`) and Qwen4's PLE and DFlash read `max_verify_tokens` with
the product as the fallback. `std.spec.cost_k` declares max(`max_seqs` · (1 + k), 1 + `max_draft_tokens`). And
`Scheduler._preempt` zeroes `seq.n_draft` (its drafts went with its state; panel A m2; no shipped policy reads it).
Why a seam and not a lock option: the envelope is the policy's own rule, so a deployment that selects the hybrid
without a lock is sized right (ease of use), and a deployment without the hook is sized exactly as today (every
existing lock's trace byte-identical). Proof: `core/tests/test_plans.py` declares 1 row of 1 + 3 on `fixed_k` and
checks the option, the graphs a bucket captures, the clamp at 2 rows and plain decoding's output.

**D6 — batching: wide steps at one running request only.** Rev 1 let the cost table decide at every row count. Two
measurements reverse it: the staging slots (D5) grow with rows × width, and ggml's quantized GEMVs leave their
small-batch kernel past 8 rows (`kernels/ggml_cuda/plugin.py`, `MMVQ_MAX`; S1's step time per extra token rises from
1.3 ms to 2.1 ms past width 7 at one row, and at two rows that cliff is at width 5). Strata keeps its lookup to one
conversation for the same reason. The agent bench's concurrent phase is where batched lookup would have shown; its
counters are reported.

**D7 — the window: 7 (k = 6) on the offload cards, the RTX 5090 screened at 7 and 13.** The replay at S1's costs
(§6) puts widths 7, 8 and 13 within 4% of each other on the trace (1.32, 1.32, 1.38); S5 measured 13 at 0.98–1.00 of
7's gain on the trace (its rewrites 1.95 against 1.61, its short edits and quotes 1.00–1.03 against 1.09–1.19) and
lower on prose; width 7 sits below the GEMV cliff (D6). The memory is the wide width's graphs, not its tokens: width 6
costs the RTX 3090 lock the same pools as 7 (S9: 19.24 GiB both). On the RTX 5090 (experts resident, `max_seqs` 4)
step 2 screens 7 and 13 on acceptance 2's and 3's cells and keeps the faster that passes both. The engine's
`max_draft_tokens` becomes 6 (or 12), `spec.k` 2.

**D8 — the benchmark: `bench/edit_trace.py`, public material only.** It writes an `offload_ctx` request plan (so every
engine there reads the same ids): this repository's own Python files (Apache-2.0) at a pinned commit (the full SHA;
`git show` needs a clone that has it), rendered by the model's own chat template through its Holon bundle (thinking
off). Four kinds, three requests each: **rewrite** (a file in a code block; rename one function it also calls, reply
with the whole file; 1.6–1.9K-token contexts), **edit** (an agent turn: three files read through a `read_file` tool,
line-numbered as agent tools return them, then an `edit_file` call whose `old` is a whole function and `new` its edited
text; ≈ 9.1K), **short** (the same agent, one file read, a one-line change answered by an `edit_file` call over the
line and its neighbours; 0.9–11K), **quote** (a function quoted from a tool's output, then explained; 2.4–3.3K).
**Rev 1 → 2** (panel C M5): rev 1 timed 256 ignore-EOS tokens, so two of its rewrites never reached a changed line and
its edits never reached `new`: an upper bound, not the workload. Now each request runs its whole reply: `write` caps
it, a reference run (the MTP lock) records the replies, and `trim` sets each request's length to its reply's (to the
first end-of-turn token), so every arm and engine decodes the same reply at the same length. Rev 1's 63 tok/s rewrite
was a cold first request of the round (S2 measured it at 177); the warm-up is fixed (a whole-file copy) and runs
first, so the policy's learned state is the same for every arm. **Rev 2, the harness** (`offload_ctx.py`): (1) the
warm-ups reach past QSA's dense limit with a copy — the trace's is a 2,325-token file (`core/holon/api/batch.py`)
copied back, the D11 corpus's its 2,048-token span with the first 1,024 again — so a wide step's graph past 2,051
tokens is captured before the timing, as the narrow one's already was (S7: a 4K cell paid ≈ 140 ms for it, 8%);
(2) `--seqs`: the Holon worker ran every engine at `max_seqs` 1, which shrinks the MTP lock's verify envelope from 6
tokens to 3 and not the hybrid's 7 (S5 measured there); a lock's own is now kept; (3) each token's stamp is recorded
and `compare` pairs two arms over the tokens both emitted alike.

**D9 — on by default where it wins.** If acceptance 2–4 and 6 pass on a card, its lock becomes the hybrid one (`slots:
drafter = drafters.hybrid, draft_policy = std.spec.cost_k`, `max_draft_tokens` 6 (D7), `spec.k` 2, `spec.cost`
measured by `holon_tools tune --spec-cost`); `holon serve` with no flag picks it. A card that fails keeps its MTP lock
(an escalation with the evidence, §9). Flags stay overrides (`--max-draft-tokens 2` returns the base drafter alone,
D1; `--slots drafter=drafters.mtp …`).

**D10 — the cost: measured by `tune --spec-cost`, fixed in the lock.** Strata learns costs from host wall times;
Holon's widths must repeat run to run (the snapshot trace, acceptance 1b), so the cost is a fixed number,
`spec.cost`: the wide verify step's time over the narrow one's with one running request. `holon_tools tune
--spec-cost` measures it on the lock's own engine (as `--clock` fits a tier's step cost; panel B M2): a prompt that
repeats random text, so the lookup drafts real tokens, decoded with the policy held at each declared k; the time a
verify step takes from the decode's wall time over its verify steps, the median of 3 after a warm-up; written into the
lock's plugin options. One number for every context (Strata's default too): S1's 1K and 4K ratios agree within 3%.
Without it the policy prices the wide step at 1 + 0.1 a token past the narrow width (S1's slope on the A5000), which
goes wide only on long copies (panel A m6: conservative). Like Strata's fixed table it cannot track a card that
throttles; the clock screen before every recorded round stays.

## 5. Seams

- **Core** (D5): `hooks.DeclaresVerifyTokens` (`verify_tokens() -> int`, optional, on a draft policy) and the units'
  option `max_verify_tokens`; ABI 1.10 → 1.11 (additive: `core/abi.txt`); `Engine` builds the policy before the model;
  `Executor` takes `verify_tokens`; `_draft_k`'s clamp; `reserved_growth` takes a fractional copy count;
  `Scheduler._preempt` zeroes `n_draft`. Unchanged for a policy without the hook: every size, graph and estimate
  equals today's (the copy count is the bucket count when every bucket captures every variant). The docstring of
  `DraftPolicy.observe` states the `seq.n_draft` ordering it relied on (panel B m6).
- **Plugins (contracts):** `unit.drafters.mtp@1` and `unit.drafters.ngram@1` (new resources, `plugins/contracts.txt`);
  `drafter.hybrid@1` (new); `draft_policy.cost_k@1` (new, std).
- **ngram's `propose`** (and its site parameter `n_max`) is the contract the hybrid relies on (documented in ngram's
  docstring).

## 6. Numerics, judge and predictions

- **Exactness:** the verifiers are untouched; every hybrid draft is a deterministic function of committed tokens
  (MTP's argmax, the lookup's copy, the gate between them). Greedy rows are greedy-exact by construction; tokens may
  still differ from plain decoding in the last bits of a verify row's logits on the GPU (as with MTP today), which
  `bounded` bounds. Sampled rows: `std.spec.greedy` emits the sampler's own counter-keyed draw whatever the drafts;
  `std.spec.rejection` treats deterministic drafts as one-hot q (m04 D5). The width a step takes depends only on
  committed outcomes, never on the draws it is verified against. Near the length limit `_derive` caps the device's
  `n_draft` below the host copy's, so `observe` may count a row that verified every draft it had as stopping short
  (rare, deterministic; panel A m3).
- **Snapshot traces move** at the new locks (another drafter and width set), and must be run-identical ×3.
  Predicted: run-identical (fixed cost, deterministic learning).
- **Spike S1** (an RTX A5000, the RTX 3090 lock under `offload_ctx`, batch 1): the verify step by width with
  `drafters.ngram` at a fixed k on prose (1K / 4K): 11.5 / 11.6 ms at width 3, 14.1 / 14.4 at 5, 17.3 / 17.6 at 7,
  22.0 / 21.3 at 9, 26.2 / 25.3 at 13; MTP's own drafting ≈ 3.4 ms of its 14.9 ms step. Wide-to-narrow step ratios:
  1.39 at width 7, ≈ 1.55 at 8, 1.98 at 13.
- **Spike S3 / S4** (rev 1's code with C's full-k gate, the reply-length trace, 2 rounds; the same lock): MTP 187–189
  tok/s geomean; hybrid at width 7 192 (rewrites +13%, edits 0, short −1%, quotes −2%), at width 8 188; on prose
  −2 to −9%. A hybrid that never goes wide lost 3.4% on the trace and 2.6% on prose: 2.4 points of it from the larger
  envelope's memory (an arm with MTP alone at `max_draft_tokens` 7 under `cost_k`: the expert cache 300 MiB smaller,
  its misses +45%, before D5's sizes and the graph count fix), the rest the rev-1 lookup (≈ 0.2 ms a step). The
  per-step probe of a rewrite: 236 wide steps, 90 of them found the row handed back to MTP (the full-k gate, D3).
- **Replay** (`local/`; S3's reference outputs; MTP's two drafts drawn right at each request's measured accept rates;
  the lookup rule, gate and `cost_k` itself at S1's costs, depth 1): width 7, longest agreement, first-token gate —
  rewrites 1.74, edits 1.30, short 1.18, quotes 1.14, geomean 1.32 (full-k gate 1.12; the latest trigram 1.06 with the
  full-k gate, which S3 measured at 1.03); width 13: 1.38; at depth 0: 1.44 (the lag's cost). On the two prose
  requests: 0.99–1.02 for every variant. The replay leaves out the per-step overhead and assumes MTP's misses are
  independent of the copy, so it bounds from above.
- **Spikes S5–S9** (the same card and lock; 2 ABBA rounds each; S5 at `max_seqs` 1, S6–S9 at the lock's 2; decode
  ratios hybrid / MTP; `local/tmp`, not evidence):

  | spike | code | trace (12-request geomean; rewrite / edit / short / quote) | D11 prose decode (1K, 4K, 32K × 3 spans) |
  |---|---|---|---|
  | S5 | rev 2 lookup (D2), first-token gate, `WIDE` none | 1.27 (1.61 / 1.24 / 1.19 / 1.09); width 13: 1.24–1.26 | 1K / 4K (other plan): 0.91 / 0.96; never wide 0.99 / 0.97 |
  | S6 | the same | — | 1K, 4K: 0.90–1.50, four of six below 0.95; never wide 0.98–1.10 |
  | S7 | `WIDE` 9 / 12 | 1.24–1.28 / 1.21–1.22 (none: 1.27–1.28) | 9 and 12: 4K/1, 4K/2 back to 0.98–0.99; 4K/0 0.92 (a graph captured on first use, D8) |
  | S8 | `WIDE` 9, a 64-token warm-up repeat (no copy) | 1.19 / 1.23 | 0.91–0.97 on 1K/0, 4K/0, 32K/0, 32K/2; 1.45 on 1K/2 |
  | S9 | + the copy rule (D4), the copying warm-ups (D8) | 1.28 / 1.21 (1.58–1.64 / 1.17–1.21 / 1.04–1.08 / 1.02–1.05) | 0.99–1.01 where the outputs agree (5 cells); 1.57–1.60 on 1K/2; parted cells 0.85–1.23 |

  S9's prefill: 4K and 32K 0.99–1.00; 1K 0.92–0.93 on two spans and 0.76–0.87 on the others (a ≈ 70 ms stall of
  unknown cause lands in one 1K prompt window of a run, either arm: MTP's 1K/2 in S8, MTP at the wide envelope in a
  probe; it is why acceptance 3 judges the median over spans). In process, three prompts each, the 1K prompt took
  300 ms with the MTP lock, 320 with the hybrid and 320 with the MTP lock held to the hybrid's pools: the price of
  §7's memory, not the drafter.
- **Predictions:** acceptance 2–4 as stated there; per card, the 24 GB cards like the A5000 (the same lock family and
  ratios within 10%: `v1-qwen4-agents.md` §6), the RTX 5080 below (§9), the RTX 5090 above on the rewrites if width 13
  wins its screen.
- **Plants:** none new; the existing `bounded` plants cover the verifier.

## 7. Memory fit

Measured on the RTX 3090 lock (S9, an RTX A5000, `max_seqs` 2): state pools 19.42 → 19.24 GiB, 184 MiB, ≈ 1.4% of
the expert cache's slots (17,922 → 17,678 in the four target classes). Where it goes, by the executor's own reads: the
graph estimate +76 MiB (three verify graphs at width 7 in bucket 1, each bucket's execs priced at their largest's), the
free memory read after it −68 MiB outside the allocator (the code those captures load, kept: the estimate also counts
it once per bucket, so ≈ 50–70 MiB of it stays unused at run time — the hybrid's least free VRAM over a run is 46–72
MiB above the MTP lock's), +40 MiB of allocator segments a cuBLAS workspace held at the read (where it lands is
chance), +7 MiB of buffers (the lookup's history and constants, GDN's replay rows, PLE's saved C). Not the staging
slots: width 6 (no envelope growth at `max_seqs` 2) costs the same pools as 7; MTP alone at the wide envelope costs
164 MiB. Predicted 150–220 MiB on every card (acceptance 6), taken from the expert cache by the ledger; host RAM
unchanged. Its price is acceptance 3's 1K prefill bar. The estimate's double count is older than this milestone
(§9).

## 8. Steps

| step | work | checks | days |
|---|---|---|---|
| 0 | design; spikes S1–S9 (A5000); the replays | panel rev 1 … clean | 1 |
| 1 | the core seam; ngram's lookup (kernel) and `propose`; units for mtp/ngram; `drafters.hybrid`; `std.spec.cost_k`; `tune --spec-cost`; `bench/edit_trace.py`; `offload_ctx.py` `--seqs`, stamps, `compare`, warm-up; tests | affected tests on CPU and GPU; `bounded` spec vs plain on the A5000 | 1 |
| 2 | per card: `tune --spec-cost`; the RTX 5090's width screen (D7) on acceptance 2's and 3's cells | records in `local/evidence/` | 0.5 |
| 3 | acceptance 2, 3, 5 rounds per card; acceptance 4 per card; acceptance 6 | ABBA, clock screens | 1.5 |
| 4 | locks (`tune --approve` per passing card), propagation of every moved lock ×3, `check_locks --release` | | 1 |
| 5 | docs; full suite (GPU-sharded), `run_all.sh`; panel code review; close | | 0.5 |

## 9. Risks and deferred items

- **The 16 GB card's misses.** A 7-token verify touches more distinct experts than a 3-token one; on the RTX 5080 the
  misses fetch over PCIe, so its cost ratio may be well above the 24 GB cards'. `tune --spec-cost` measures it; if
  acceptance 2 fails there, the RTX 5080 keeps MTP (escalated).
- **The lag** (D4): at depth 1 a copy's first wide step comes one step late and its last may be wasted (p prices it);
  the replay puts the lag at 8% of the gain.
- **One cost for all contexts** (D10): attention's share grows with context, so a 32K step's ratio is lower than a
  4K step's; the policy under-uses the window there, never over-uses it.
- **Greedy outputs part** between the two locks where a verify width's last bits move an argmax: the paired ratios
  stop there (`compare`); a card whose cells mostly part early gets more rounds, not a looser bar.
- **The graph estimate's double count (found here, older than this milestone; deferred):** capturing a lock's graphs
  loads kernels' code for good, and the estimate counts that code once per bucket and again in the free memory read
  after it: on the RTX 3090 lock ≈ 270 MiB of pools (the MTP lock's estimate falls from 362 to 86 MiB when the code is
  loaded before measuring). It is not free to take back: graphs a planner keys by how far a row has reached (QSA's
  sparse attention past 2,051 tokens) are captured on first use, outside the estimate, and today that surplus is what
  holds them. Counting them at start is a core change for every lock: its own milestone.
- **Deferred:** an exact graph estimate (above); Strata's chain (lookup after the MTP drafts); wide steps for
  constrained rows (the masks' host cost, unmeasured); a lookup across requests (REST / SuffixDecoding's global tree);
  costs bucketed by context; batched wide steps; the staging slots of a class pinned whole (MTP at `aux.*=1.0` needs
  none: a saving for every offload lock, not only this one's).

## 10. Review log

**Rev 1 → panel** (A correctness, B generality and simplicity, C performance and numerics). A: no blocker; M1 the
invariant "n_draft > k exactly when taken over" rested on two unenforced conditions (`hybrid.k` vs `spec.k`, a base
past its k) → one key, the clamp (D3); m2 stale `n_draft` after preemption → zeroed (D5); m3 near-limit `tested`
→ recorded (§6); m4 the drafter contract's exemption → in the hybrid's docstring; m5 hooks not forwarded → refused
(D1); m6 the default cost conservative → recorded (D10); m7 the benchmark's SHA, substring count and learned state →
full SHA, the AST, fixed order (D8); m8 option choices and table errors → `choices`, clear errors. B: M1 the two k's
→ one (D3); M2 the cost by hand → `tune --spec-cost` (D10); M3 the override crash → the base alone at
`max_draft_tokens` ≤ k (D1), the policy narrow-only; M4 constrained rows → narrow, deferred (D4); minors: `core_abi`
≥ 1.5, `ctx.unit`, the `replace` reliance documented, `observe`'s docstring, D4's reason, the 6 heads (acceptance 8),
constants for the lookup and α, learned state recorded, the test folded into `test_fixed_k.py`. C: B1 the staging
slots → the core seam and wide at one row (D5, D6); M1 the cost is not linear past width 8 → width 7 (D7), predictions
from measured ratios; M2 the full-k gate → measured, not taken (D3); M3 the lag → p (D4); M4 the lookup's cost → one
kernel (D2); M5 the benchmark → whole replies, a short-edit kind, a per-kind floor, Strata's relative gain
(acceptance 2, 5; D8); M6 the agent bench's wall → per-phase decode and TTFT (acceptance 4); minors: m1 recorded (§9),
m2 one key, m3 moot at one row, m4 the narrow EMA and margin asserted in the test, m5 constrained rows narrow.

**Rev 2 (the author, from spikes S5–S9, §6), beyond the rev-1 findings above:** D2's lookup rule (the longest
agreement, a kernel) and D3's first-token gate kept against C's full-k gate on measurement; D3's `WIDE` (S6's prose
losses, S7's screen); D4's copy rule (S8's wasted wide steps); D7 settled on measured pools (the graphs, not the
staging); D8's harness (`--seqs`, copying warm-ups, stamps and `compare`); acceptance 2 and 3 judged over the tokens
both arms emit alike, acceptance 3's prefill per context (median of spans) with bars at 0.92 / 0.97 / 0.98 for 1K /
4K / 32K and acceptance 4's TTFT at 0.95, both the measured price of the wide width's memory (§6, §7) — rev 1 had 0.98
everywhere: a bar changed after the spikes, escalated to the owner with this revision; acceptance 6 at 256 MiB on
every card (rev 1: 160 on the RTX 5080, predicted from the staging slots alone). Found and deferred: the graph
estimate's double count (§9).

**Rev 2 → panel:** ⟨pending⟩.
