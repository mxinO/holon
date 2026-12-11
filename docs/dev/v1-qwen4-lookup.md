# v1 — MTP with prompt lookup: Qwen4-35B-A3B's locks for agent and coding work

Status: **design rev 1** (2026-12-11), before the challenge panel. The owner approved the milestone on 2026-12-11 ("we
need also support this, let's do it"). §1–§8 are the design and its predictions, fixed before the bars are measured;
§9 records the rounds; §10 the review log.

**Scope.** Qwen4-35B-A3B's locks draft with the checkpoint's MTP head at k = 2 (`docs/dev/v1-qwen4-agents.md` D6).
When a reply copies text from its own context — a file rewritten with a few changes, an agent's `edit_file` call
quoting the lines it replaces, quoted tool output — the target accepts nearly every MTP draft (spike S1: 2.67–2.87
tokens a pass of the 3 possible), so the narrow window caps the speed, not the drafter. This milestone adds a
drafter that keeps MTP by default and lets a lookup into the request's own context take a row over, with a window
wider than MTP's k, on the steps where the reply is copying; a draft policy that widens the verify step only where
the measured cost pays; an edit-heavy benchmark from public material; and the four locks (RTX 5080, 4090, 3090,
5090) with it on by default if it wins. Nothing model-specific: the drafter composes any deterministic base drafter
with any proposing lookup.

## 1. Goal and acceptance (bars and predicted verdicts fixed here, before measuring)

1. **Exact.** (a) CPU, tiny Qwen3.5 with an MTP head: greedy speculation with `drafters.hybrid` emits what plain
   greedy decoding does, at depth 0 and 1, `max_seqs` 3, with lookup take-overs and wide verify steps both counted
   (> 0) — `plugins/tests/test_mtp.py`. (b) GPU, Qwen4 at each new lock's engine: `holon_judge bounded` (spec against
   plain, greedy) passes on an RTX A5000 at the RTX 3090 table, and `holon_judge snapshot --runs 3` is run-identical
   at every new lock (through `tune`). (c) Sampled rows keep the target's law: the hybrid's drafts are deterministic
   functions of the committed tokens, which `std.spec.rejection` (one-hot q, m04 D5) and `std.spec.greedy` (the
   sampler's own counter-based draw) already verify exactly; no new verifier path. Predicted: pass.
2. **Edit workload** (`bench/edit_trace.py`'s 9 requests through `bench/offload_ctx.py`, batch 1, greedy, 256 tokens
   each, 3 ABBA rounds; the hybrid lock against the MTP-only lock, both through `offload_ctx`'s Holon worker): per
   round, the geometric mean over the 9 requests of decode tok/s (hybrid / MTP). **Pass if the worst round's ratio ≥
   1.10 on every card; fail if the best round's is < 1.10 on any card; else 3 more rounds, the median of 6 decides.**
   Predicted (S1's cost curve and the offline replay, §6): RTX 3090 and 4090 1.25–1.45, RTX 5090 1.30–1.50, RTX
   5080 1.10–1.30 (its expert cache misses grow with the window).
3. **No regression elsewhere, batch 1** (the D11 cells of `v1-qwen4-35b.md` §8: `offload_ctx --corpus qwen4`, 1K /
   4K / 32K, spans 0–2, 3 ABBA rounds, same session): a cell regresses if every round's paired ratio (hybrid / MTP)
   of its decode tok/s is below 0.98, or of its prefill below 0.98. **Pass: no cell regresses on any card.**
   Predicted: pass, decode 0.99–1.00 (the lookup's per-step cost ≈ 0.1 ms of 11–15 ms; prose rarely passes the
   agreement gate past k, and the policy keeps such rows narrow).
4. **Agent bench not worse** (`bench/agent_bench.py`, the agents milestone's trace and protocol, 3 ABBA rounds,
   `holon serve` at the hybrid lock against the MTP lock): per round the paired wall ratio. **Pass if the median
   round's ratio ≤ 1.01 on every card, fail if the best round's > 1.02, else 3 more rounds.** Predicted: 0.99–1.00 (its
   natural-text tool results are not repeated verbatim; the gain is small, from the system prompt's tool JSON).
5. **Strata on the same edit trace** (reported, not a gate): Strata `209be8e61` with its lookup on (the S-rec arm
   without `--suffix-draft 0`: its serve defaults, lookup windows up to 12 at batch 1), on the same card and trace.
   Predicted: Holon's hybrid ≥ Strata on the RTX 5090; within ±10% on the others (Strata's MoE runs CPU experts on the
   offload cards; S1 measures Holon's).
6. **Memory.** The wider verify width's graphs and buffers cost ≤ 160 MiB of VRAM on the RTX 5080 (measured as the
   expert cache slots lost at the lock against the MTP lock, × the slot size, and peak VRAM); host RAM unchanged
   within 64 MiB. Predicted: 60–140 MiB.
7. **Locks.** For each card, written through `holon_tools tune` with approval delegated: snapshot run-identical ×3,
   L2 in the reference form passing (`v1-qwen4-35b.md` D15a), `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag
   picks it, serves 33,792 tokens, xgrammar, swap 0. The cost table (`spec.cost`) measured on the card (§4 D5).
8. **Propagation.** Every other committed lock whose pins move (the `drafters.mtp` and `drafters.ngram` sources: D1)
   advances byte-identical (×3), the RTX 3090 on the desktop of the earlier rounds; `scripts/ci/check_locks.py
   --release` passes on the branch. Predicted: byte-identical everywhere (no numerics change outside the new units).
9. **Code.** No core change (§5); full suite on a GPU and `scripts/ci/run_all.sh` green; the panel's code review clean.
10. **Docs.** The README's Qwen4 section (the edit row), `bench/README.md` (the new tools), this record, `docs/plan.md`.

## 2. What Holon has today (cited)

- **Drafters** (`plugins/holon_plugins/drafters/`): `mtp` drafts `plan.draft_k` tokens greedily by one-row sub-steps
  after every step (`mtp/plugin.py`, `run`; `substeps(k) = [1] × k`, `lookahead(k) = k`); `ngram` is device prompt
  lookup over a per-slot history row, at the engine's maximum k with `n_draft` 0 on a miss (`ngram/plugin.py`;
  `docs/dev/m04-spec.md` D7). One drafter per engine (the `drafter` slot, `core/holon/core/engine.py:190`).
- **Verify width is per step:** the policy's `k(seqs)` sets every row's width 1 + k (`core/holon/api/decoding.py:200`,
  `core/holon/core/sched.py:_decode`); a row's own `n_draft` may be smaller, its padding never accepted
  (`std/holon_std/spec/greedy/verifier.py`, `real`; `core/holon/core/executor.py:_derive`, drafts past `n_draft` are
  token 0); a row's drafts past the step's k are not read. So variable per-row draft lengths already batch.
- **What the policy sees:** `seq.n_draft`, the drafts the drafter wrote for the row's next step, reaches the host one
  commit late; `observe(seq, k, n_draft, n_accept)` is called before `seq.n_draft` is replaced, so inside it
  `seq.n_draft` is the count this step verified (`core/holon/core/engine.py:640-644`). At depth 1 the k of step N is
  chosen knowing the drafts of step N − 1, not N's.
- **Graphs:** one decode graph per bucket and one verify graph per declared width per bucket per sampler variant
  (`executor.py:_graph_variants`, `engine.py:_verify_widths` from the policy's `ks()`). Buffers sized by
  `max_seqs · (1 + max_draft_tokens)`: the MoE offload store's kinds (`std/holon_std/tiered/store.py:273`), the
  rows (`std/holon_std/tiered/rows.py:153`), GDN's replay inputs (`std/holon_std/mixers/gdn/units.py:218`), Qwen4's
  PLE saved C (`plugins/holon_plugins/models/qwen4_exp/units.py:161`), the triton verify kernel's fitted widths
  (`plugins/holon_plugins/kernels/triton_attn/plugin.py:108`).
- **Composition without imports:** plugins are bound by Ref, never imported by each other (`pyproject.toml`
  import-linter contracts); `BuildCtx.unit_class(Ref)` loads the providing plugin and returns its registered factory,
  and records it in the lock (`core/holon/core/build.py:59`, `api/model.py:105`: "a composite unit forwards … a unit
  it wraps by Ref, without importing it"). DFlash already registers a unit beside its drafter
  (`drafters/dflash/plugin.toml`).

## 3. Prior art (each checked against its source)

- **Prompt Lookup Decoding** (A. Saxena, 2023, github.com/apoorvumang/prompt-lookup-decoding): match the last n-gram
  (3, then 2, 1) earlier in the text, draft the tokens after it (10 by default), verify as usual; ≈ 2.4× on
  summarization and context QA. Holon's `drafters.ngram` is this on the device.
- **LLMA** (N. Yang et al., "Inference with Reference: Lossless Acceleration of Large Language Models",
  arXiv:2304.04487): copy k tokens from a reference after a match of the last n tokens, verify in one pass; k 14–18
  best, gains flat past ≈ 15 — the case for a window much wider than a draft head's.
- **SuffixDecoding** (G. Oliaro et al., arXiv:2411.04975, NeurIPS 2025; the agentic and hybrid parts are its v2/v3):
  suffix trees over the prompt and previous outputs; the draft is capped at α × the match length; per step it uses
  its own draft when the draft's score clears a threshold, else falls back to EAGLE-3. Our cap (D2) and per-row
  take-over (D3) follow it.
- **REST** (Z. He et al., arXiv:2311.08252, NAACL 2024): retrieval from an external datastore by suffix match (not the
  request's own context) — the cross-request variant we defer (§8).
- **Lookahead decoding** (Y. Fu et al., arXiv:2402.02057, ICML 2024): Jacobi iterations fill an n-gram pool verified in
  parallel; prompt n-grams may join the pool — not used.
- **SAM Decoding** (Y. Hu et al., arXiv:2411.10666): suffix automata over a corpus and the request; per step its own
  draft or an auxiliary drafter (EAGLE-2) by match length — the closest published hybrid. No public work pairs a
  model's own MTP head with prompt lookup per step except Strata.
- **Strata** (`209be8e61`, MIT; ideas only, no code taken), read from its source; the points used:
  - per verify round, MTP drafts are always made; the lookup (a trigram hash, ≤ 4 recent positions each, the longest
    backward match, `engine/src/spec/suffix_drafter.cpp:232-254`) proposes up to 11 tokens;
  - **agreement gate:** the lookup is considered only when its first token equals the MTP's first draft
    (`engine/src/program/generate.cpp:23451-23452`);
  - **choice:** `DraftPolicy::choose` (`engine/src/spec/draft_policy.cpp:577-616`) compares the MTP window's measured
    tokens per ms against `E(k) = 1 + q + … + q^k` over each allowed lookup width's cost; q per match-length bucket
    (< 6, < 12, < 24, ≥ 24) from decayed counts (0.97) of accepted drafts and short rows with priors {0.75, 0.88,
    0.93, 0.96} worth 4 observations (`:486-493`, `:680-684`); margin 0.03;
  - **costs** are host wall times per width, learned online (EMA 0.1) with probes; a fixed table
    (`--draft-costs`) exists "for repeatable output" (`draft_policy.hpp:21-26`) and is the default only on Metal;
  - **windows:** `--lookup-max-t` 12 by default only for one conversation on one GPU (`engine/include/strata/core/
    lookup_default.hpp:1-28`); batch windows stay at 8 rows; plain `--batch` slots get no lookup at all, and the
    opt-in pipelined-slot lookup measured no gain (`terminal/data/settings-register.json`, its note);
  - **chain** (`--lookup-chain`, opt-in, off by default): a lookup continued past the pending MTP drafts
    (`engine/include/strata/spec/draft_source.hpp:1-10`);
  - **failed alternatives:** taking the lookup whenever it proposes more than the MTP lost 2–8% on ordinary text
    (`draft_policy.hpp:3-7`); a match-length gate for windows past 8 was reverted (git 394af4cd0 → e20842779);
  - its "+11–18% on file rewrites and edit turns" (`docs/DETAILS.md:1297`) rests on runs whose prompts are not public.

## 4. Decisions

**D1 — the drafter composes two others' units; no core seam.** `drafters.hybrid` builds its base (`hybrid.base`,
default `drafters.mtp@1`) and its lookup (`hybrid.lookup`, default `drafters.ngram@1`) through `ctx.unit_class(Ref)`:
`drafters.mtp` and `drafters.ngram` each register their existing build function as a unit
(`unit.drafters.mtp@1`, `unit.drafters.ngram@1`; a factory `(ctx, target) → Drafter`), nothing else in them moves but
ngram's split of `run` into `propose` (the lookup without the SeqTable writes, returning each hit's match length too)
and the write. The hybrid forwards `admit` to both, `substeps` / `lookahead` to the base at the capped k, and refuses
a base with draft laws (`q_support`) or a lookup without `propose`. Why not a core seam ("several drafters per
slot"): the composition is one plugin's policy; `unit_class` is the ABI's existing way to wrap a unit by Ref, and it
pins the composed plugins in the lock (`BuildContext.used`). Cost: `drafters.mtp`'s and `drafters.ngram`'s sources
move, so every lock with either propagates (acceptance 8).

**D2 — the lookup: Holon's own device lookup, with the match length and an α cap.** The base of `drafters.ngram`
(the latest earlier occurrence of the longest of the last 3 / 2 tokens, the k = `max_draft_tokens` tokens after it,
fixed-shape over the slot's history row, inside the step's graph) gains the match length: how far back the copy
agrees, counted to at most k (one gather of k tokens on each side). The hybrid caps a row's lookup draft at α × the
match length (`hybrid.alpha`, default 1; SuffixDecoding's rule): a copy that has agreed for longer is trusted
further, so a spurious trigram in prose proposes 3–4 tokens, a copy in progress the full window. Not Strata's
trigram hash with four ways (a host structure; ours must run in the graph) nor its longest-of-four choice (the latest
occurrence is the right one for the copy workloads here, where a file appears once or its latest read is current);
recorded as a risk (§7).

**D3 — per row, on the device: the lookup takes a row over past the base's k where the base agrees.** After both
run: a row takes the lookup's drafts iff (i) the lookup proposes n > `hybrid.k` (= the policy's narrow k, 2), (ii) the
base drafted this step (its `n_draft` > 0) and (iii) the lookup's first token is the base's first draft (Strata's
agreement gate; `hybrid.agree=off` drops it — for tests whose random head never agrees). Else the row keeps the
base's drafts. So **`n_draft` > k exactly when the lookup took the row over**: the policy reads the take-over and the
proposal's length from the one channel the core already reports, with no new telemetry. The base drafts at most
`hybrid.k` even on a wide step (its view of `plan.draft_k` is capped): MTP's sub-steps cost ≈ 1 ms each, and its
drafts past 2 are rarely accepted (`v1-qwen4-agents.md` D6). No chain (Strata's `--lookup-chain`) — opt-in and off
in Strata, and it needs the MTP's draft probabilities; deferred (§8).

**D4 — the policy: `std.spec.cost_k`, expected tokens per cost, per step.** k(seqs) picks among the narrow width
(1 + `spec.k`) and the wide widths `spec.cost` declares the one maximizing Σ_rows E_row(w) / cost(w, rows), a wide
width only if it beats the narrow one by `spec.margin` (0.03, Strata's). E of a narrow row (`n_draft` ≤ k): the EMA
(0.05) of what narrow rows emitted, prior 1 + 0.6·k. E of a lookup row (`n_draft` = n > k): 1 + q + … + q^min(w−1,
n), q the continuation rate of n's bucket (< 6, < 12, else — our n is the capped match, so the buckets are Strata's
match buckets, merged above 12), from decayed counts (0.97) of accepted drafts and of rows that stopped short, priors
{0.75, 0.88, 0.93} worth 4 observations (Strata's estimator). Learning uses committed outcomes only: `observe` pairs
each verified row's `seq.n_draft` with its `n_accept`. **The lag:** step N's width is chosen from the drafts of N − 1
(§2); a copy runs for many steps, so the width follows it one step late at its start and costs one wide step at its
end (in the replay, §6). **Why not the existing `fixed_k`:** it has no notion of a row's source or a width's cost;
changing it would move every speculating lock for a policy only the hybrid needs.

**D5 — costs: a measured table in the lock, not live timing.** Strata learns costs from host wall times; Holon's
widths must repeat run to run (the snapshot trace, acceptance 1b, and the judge's determinism), so the costs are a
fixed table: `spec.cost = "<rows>:<width>=<ratio>[/<width>=<ratio>],…"`, each wide width's step time relative to the
narrow step's at the same number of decode rows ("from this many rows on", as `spec.k`'s table), measured per card
by `bench/verify_cost.py` (new: the lock's engine in process, B ≤ `max_seqs` concurrent natural-text requests at a 4K
context, the width forced, the mean wall per step over a steady stretch, 3 runs, the median) and written into the
lock's plugin options. One table for every context length (Strata's default too); recorded as a risk. Without
`spec.cost` the policy prices the widest width by a linear shape of the step's tokens (1 + 0.35 a token, Strata's
`kShape` slope), so a deployment without a lock still drafts sensibly. Like Strata's fixed table this cannot track a
card that throttles; the clock screen before every recorded round stays.

**D6 — batching: no batch-1 rule; the cost table decides.** Strata keeps wide windows to one conversation because its
batch kernels have 8-row tables and its slot lookup measured no gain. Holon's verify step already carries per-row
draft lengths at one width (§2), so a wide step at 2 or 4 rows is correct; whether it pays is the cost table's call:
at B rows the wide step costs every row, and the narrow rows' E stays theirs, so the policy widens only when the
lookup rows' extra tokens outweigh the whole batch's extra cost. Measured per card at rows 1 … `max_seqs`
(acceptance 4 is where batched lookup would show; its counters — `std.spec.cost_k.wide_rows`, `lookup_rows` — are
reported).

**D7 — the window: one wide width per card, 13 (k = 12) unless S1/S2 say otherwise.** Graph memory and capture time
grow with every declared width (3 sampler variants × the buckets); Strata's default 12-token window (13 rows) was its
measured best of 12 and 16, and LLMA's gains flatten past ≈ 15. The engine's `max_draft_tokens` becomes 12 on the
hybrid locks, `spec.k` and `hybrid.k` 2. Step 2 screens 7 and 13 (and 7 + 13 together) on the RTX 5080 and 5090 on
acceptance 2's and 3's cells and keeps the fastest that passes both; the 24 GB cards take the RTX 4090's choice.

**D8 — the benchmark: `bench/edit_trace.py`, public material only.** It writes an `offload_ctx` request plan (so every
engine there reads the same ids): this repository's own Python files (Apache-2.0) read at a pinned commit, rendered
by the model's own chat template through its Holon bundle (thinking off): 3 file rewrites (rename a function
everywhere, reply with the whole file; 1.5–1.9K-token contexts), 3 agent edit turns (three files read through a
`read_file` tool, line-numbered, then an `edit_file` call whose `old` is a whole function; ≈ 9.1K-token contexts), 3
quotes of a function from a tool's output, then an explanation (2.4–3.3K). Each reply's target text is ≥ 256 tokens,
so the fixed-length, ignore-EOS run times copying, not the text after it. Prose and code are acceptance 3's cells
(their corpus includes code); the agent trace is acceptance 4's.

**D9 — on by default if it wins.** If acceptance 2–4 and 6 pass on a card, its lock becomes the hybrid one (`slots:
drafter = drafters.hybrid, draft_policy = std.spec.cost_k`, `max_draft_tokens` 12, `spec.k` 2, `hybrid.k` 2,
`spec.cost` measured); `holon serve` with no flag picks it. A card that fails keeps its MTP lock (an escalation with
the evidence, §9). Flags stay overrides (`--max-draft-tokens 2 --slots drafter=drafters.mtp …`).

## 5. Seams

- **Core:** none. Today → change: nothing in `core/`; no ABI change (`core/abi.txt` unchanged).
- **Plugins (contracts):** `unit.drafters.mtp@1` and `unit.drafters.ngram@1` (new resources, `plugins/contracts.txt`:
  new contracts are free under the version rule); `drafter.hybrid@1` (new); `draft_policy.cost_k@1` (new, std).
- **ngram's `propose`** is the contract the hybrid relies on (documented in its docstring); a lookup unit without it
  is refused at build.

## 6. Numerics, judge and predictions

- **Exactness:** the verifiers are untouched; every hybrid draft is a deterministic function of committed tokens
  (MTP's argmax, the lookup's copy, the gate between them). Greedy rows are greedy-exact by construction; tokens may
  still differ from plain decoding in the last bits of a verify row's logits on the GPU (as with MTP today), which
  `bounded` bounds. Sampled rows: `std.spec.greedy` emits the sampler's own counter-keyed draw whatever the drafts;
  `std.spec.rejection` treats deterministic drafts as one-hot q (m04 D5). The width a step takes depends only on
  committed outcomes, never on the draws it is verified against.
- **Snapshot traces move** at the new locks (another drafter and width set: the verify rows' shapes change), and must
  be run-identical ×3. Predicted: run-identical (fixed costs, deterministic learning).
- **Spike S1** (an RTX A5000, the RTX 3090 lock under `offload_ctx`, batch 1, one round; `local/` while working):
  MTP k = 2 on the edit trace 2.67–2.87 tokens a pass, 14.9 ms a step (174–196 tok/s; one rewrite at 63 tok/s, to be
  explained in S2); the verify step by width with `drafters.ngram` at a fixed k on prose: 11.5 ms at width 3, 14.1 at
  width 5 (≈ 1.3 ms a token); widths 7, 9, 13: [S1 pending]. MTP's own drafting is ≈ 3.4 ms of its 14.9 ms step.
- **Offline replay** (`local/`, the MTP run's own greedy outputs: at each step the lookup over the prompt and the
  output so far, the take-over rule of D2/D3 with the gate approximated by the next token, which MTP's first draft
  matches 99–100% of the time on this trace): at k = 12 and a wide-to-narrow cost ratio 1.9, tokens a pass 10.7–11.1
  on the rewrites, 4.4–5.7 on edits and quotes, before the policy's own choices; speedup ≈ 2.0 on rewrites, 1.0–1.2 on
  edits and quotes; at ratio 2.5, 1.6–1.7 and 0.85–1.0. The policy's job is to keep the edit and quote steps narrow
  where the copy is short. Acceptance 2's predictions come from this replay at S1's measured ratio.
- **Plants:** none new; the existing `bounded` plants cover the verifier.

## 7. Memory fit (16 GB card)

The hybrid lock adds, against the MTP lock: verify graphs at width 13 (3 sampler variants × the buckets 1, 2), the
per-token buffers at `max_seqs · 13` tokens instead of `· 3` (GDN replay inputs, PLE saved C ≈ n·H float32 a token,
the offload store's staging rows), the ngram history (3 × 33,792 int64 = 0.8 MiB). Predicted 60–140 MiB, taken from
the expert cache by the ledger (acceptance 6 measures the slots lost). Host RAM: unchanged.

## 8. Steps

| step | work | checks | days |
|---|---|---|---|
| 0 | this design; spike S1 (A5000: costs by width, edit trace at MTP); the offline replay | panel rev 1 … clean | 0.5 |
| 1 | ngram `propose` + match length; units for mtp/ngram; `drafters.hybrid`; `std.spec.cost_k`; `bench/edit_trace.py`, `bench/verify_cost.py`; tests (§1.1a, policy, take-over) | affected tests on CPU; A5000 smoke at the 3090 table; `bounded` spec vs plain | 1 |
| 2 | cost tables per card (`verify_cost.py`, rows 1 … `max_seqs`); D7's screen on the RTX 5080 and 5090 (widths 7 / 13) on acceptance 2's and 3's cells | records in `local/evidence/` | 1 |
| 3 | acceptance 2, 3, 5 rounds per card; acceptance 4 per card; acceptance 6 | ABBA, clock screens | 1.5 |
| 4 | locks (`tune --approve` per card), propagation of every moved lock ×3, `check_locks --release` | | 1 |
| 5 | docs; full suite (GPU-sharded), `run_all.sh`; panel code review; close | | 0.5 |

## 9. Risks and deferred items

- **The 16 GB card's misses.** A 13-token verify touches ≈ 3.7× the distinct experts of a 3-token one; on the RTX 5080
  the misses fetch over PCIe, so its ratio may be well above the 24 GB cards' (S1 at the RTX 3090 table had a 99.9%
  hit rate). The cost table measures it; if acceptance 2 fails there, the RTX 5080 keeps MTP (escalated).
- **Latest occurrence, not longest** (D2): a context holding two versions of a file (before and after an edit) copies
  from the newer; a reply quoting the older one loses the match until the n-gram disambiguates. Measured on the trace;
  a longest-of-several match is a follow-up.
- **One cost table for all contexts** (D5): attention's share grows with context, so a 32K step's ratio is lower
  than a 4K step's (wide steps are relatively cheaper); the table under-uses the window there, never over-uses it.
- **The lag** (D4): a short copy (< 3 steps) gains nothing; a policy that predicts the drafts of step N needs N − 1's
  drafter output on the host before N is scheduled, which depth 1 does not allow.
- **Deferred:** Strata's chain (lookup after the MTP drafts); a lookup across requests (REST / SuffixDecoding's
  global tree); costs bucketed by context; MTP's own draft-confidence window (Strata's `STRATA_SPEC_COST`).

## 10. Review log

(rev 1: to the panel.)
