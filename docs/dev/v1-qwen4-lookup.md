# v1 — MTP with prompt lookup: Qwen4-35B-A3B's locks for agent and coding work

Status: **built and measured** (2026-12-11): design rev 5, passed by the challenge panel (A correctness against the
code, B generality and simplicity, C performance, numerics and testability), and its code review. The owner approved
the milestone on 2026-12-11 ("we need also support this, let's do it") and ruled on the relaxed bars (§10). **The RTX
5090's lock drafts with the hybrid; the RTX 3090, 4090 and 5080 fail acceptance 3's decode and keep MTP, the hybrid
opt-in there** (§11). §1–§9 are the design and its predictions, fixed before the bars are measured on the four cards
(rev 3's from spikes S1–S10 on an RTX A5000, §6, a development card none of the bars is judged on); §10 the review
log; §11 the record.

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
`compare` (D8): decode tok/s over the tokens both emitted alike (greedy outputs of two drafters part where a verify
width's last bits move an argmax: S5 3 of 12 edit requests, S9 4 of 9 prose cells), each arm's window ending with the
step that emitted the last of them; a request is judged where the two emitted at least 128 tokens alike (≥ 0.5 s on
every card here) or the whole reply, else reported with where it parted; a kind's ratio pools its judged requests
(each arm's tokens over its time) and reports the share of its reply tokens judged. **A kind judged on less than half
its reply tokens in a round, or a context with fewer than half its cells judged, is an escalation with the evidence**,
not a pass (S10: kinds 0.70–1.00 judged, contexts 4–6 of 6 cells).

1. **Exact.** (a) CPU, tiny Qwen3.5 with an MTP head: greedy speculation with `drafters.hybrid` emits what plain
   greedy decoding does, at depth 0 and 1, with prefix hits, lookup take-overs and wide verify steps both counted (> 0)
   (`plugins/tests/test_mtp.py`); the core seam's clamp and sizes on a toy declaration, with plain decoding's output
   (`core/tests/test_plans.py`); the lookup's CUDA search equal to its torch ops (`plugins/tests/test_ngram.py`, GPU).
   (b) GPU, Qwen4 at each new lock's engine: `holon_judge bounded` (spec against plain, greedy) passes on an RTX A5000
   at the RTX 3090 lock's table, and `holon_judge snapshot --runs 3` is run-identical at every new lock (through
   `tune`). (c) Sampled rows keep the target's law: the hybrid's drafts are deterministic functions of the committed
   tokens, which `std.spec.rejection` (one-hot q, m04 D5) and `std.spec.greedy` (the sampler's own counter-keyed draw)
   already verify exactly; no new verifier path. Predicted: pass.
2. **Edit workload** (`bench/edit_trace.py`, D8: set a, the 12 requests the design was tuned on, and set b, 12 more
   over other files, held out from every spike's choices until S10 measured them once; each request its reference
   reply's length, batch 1, greedy; 3 ABBA rounds; the hybrid lock against the MTP lock): per round and set, the
   paired decode ratio (hybrid / MTP) of each kind (rewrite, edit, short, quote; pooled over its 3) and their
   geometric mean. **Pass if, for both sets, every round's mean ≥ 1.10 and every round's kind ratios ≥ 0.98, on every
   card; fail if every round's mean is < 1.10, or some kind's ratio is < 0.98 in every round, for a set on any card;
   else 3 more rounds and the median round of 6 decides both.** Predicted from the card's tuned `spec.cost` (step 2,
   before its rounds) by the replay's curve (§6: an upper bound, measured at 0.90–0.96 of it on the A5000): pass where
   `spec.cost` ≤ 1.6, 3 more rounds likely at 1.6–1.75, fail above — the 24 GB and 32 GB cards near the A5000's
   (1.39: S10 1.20–1.21 on set a, 1.24–1.25 on set b; kinds 1.04–1.67), the RTX 5080 likely 3 more rounds or a fail
   (its wide step fetches more experts over PCIe; §9).
3. **No regression elsewhere, batch 1** (the D11 cells of `v1-qwen4-35b.md` §8: `offload_ctx --corpus qwen4`, 1K / 4K /
   32K, spans 0–5 (3–5 held out, as set b), 3 ABBA rounds, same session; three arms: the MTP lock, the hybrid lock, and
   **the MTP lock held to the hybrid's expert cache** (`--state-memory` at the hybrid's pools less its added staging,
   §7; its `layout` line checked to match the hybrid's cache slots within 4 a class before it is judged), so the
   drafter's cost and the memory's price fail on their own). **Decode** (hybrid / MTP), per context: the judged cells
   pooled with each cell's ratio capped at 1 (`compare`'s `capped`: the MTP lock's time over the time at min(1, ratio),
   so a copying cell's gain pays for no other cell's loss; panel C rev 4 M1) regress below 0.98 in the median round, and
   any judged cell regresses below 0.95 in every round (a cell's greedy path repeats, so rounds resample only timing, ≈
   2.5% a run: a per-cell 0.98 bar would fail on chance across four cards and ≈ 15 cells each, while the floor still
   catches the losses S10's ablations measured, 0.944–0.967; panel C rev 3 M2). **Prefill** from a prefill-only pass
   after the decode runs (`--prompt-repeats 3`: each prompt alone at one token, in the same order in every arm, three
   times; the median per prompt), per context the median over its six spans (the decode runs' prompt times carry a
   60–120 ms stall in some 1K cells, the same cells in most runs of an arm but not all — the MTP lock stalled in one of
   its two S10 rounds and not the other — so they are reported, as each arm's stalled cells per run, and not judged; §6,
   §9): **(i) the drafter's cost**, hybrid / MTP held, regresses below 0.98 in every round; **(ii) the memory's price**,
   hybrid / MTP, regresses below **0.92 at 1K, 0.97 at 4K, 0.98 at 32K** in every round (rev 2's relaxed bars, ruled by
   the owner on 2026-12-11: §10). **Pass: nothing regresses on any card.** (ii) is the price of §7's memory: a 1K
   prompt streams the experts the cache misses, so its time grows with the cache lost (the MTP lock held to the hybrid's
   pools took the hybrid's +20 ms on a 1K prompt: S9 control); a 32K prompt is compute-bound. Predicted (S10 on the
   A5000): decode capped 0.99–1.00 per context (S10: 0.993–1.000; a 3% loss on every cell that gains nothing would give
   0.964–0.971), reported beside the uncapped pool, 1.01–1.08 (1K/2, the span that repeats itself, at 1.5–1.7), and the
   gaining cells; every judged cell ≥ 0.98 there; on another card a cell or two within a round's noise of 0.98 is likely
   (S10: 32768/5 at 0.982, 0.987), which the floor leaves be; the cells that part, where S10's did — 4096/0 at 197
   tokens (0.997, 1.014), 4096/3 at 218 (0.982, 1.001), 32768/1 at 163 (1.09, 1.14), and before 128 tokens (reported)
   4096/2, 4096/4, 32768/2, 32768/3 —, other cells on another card (its own numerics); prefill (i) 0.98–1.01 everywhere,
   (ii) 0.93–0.95 at 1K (S10's stall-free 1K cells: 0.945), 0.99–1.00 at 4K and 32K.
4. **Agent bench not worse** (`bench/agent_bench.py`, the agents milestone's trace and protocol, 3 ABBA rounds,
   `holon serve` at the hybrid lock against the MTP lock): per phase (alternate, concurrent, side), the round's
   paired ratios of decode tok/s (hybrid / MTP) and of the TTFT sum (MTP / hybrid). Replies end at EOS, and a width
   change can move a greedy completion (`v1-qwen4-agents.md` D6), so wall time is reported, not judged. **Pass if, in
   the median round, every phase's decode ratio is ≥ 0.98 and TTFT ratio ≥ 0.95; fail if one phase's decode ratio
   is < 0.98 or TTFT ratio < 0.95 in every round; else 3 more rounds.** Predicted: decode 0.99–1.02 (the trace's
   replies are natural text and tool calls built from it, not copies of their context: wide steps rare); TTFT
   0.95–0.99 (turns' prompts are a few thousand new tokens past a prefix hit: acceptance 3's prefill price, diluted;
   on the bar's edge, so 3 more rounds are likely).
5. **Strata on the same edit trace** (reported, not a gate): Strata `209be8e61` with its lookup on (the S-rec arm
   without `--suffix-draft 0`: its serve defaults, lookup windows up to 12 at batch 1) and off, on the same card and
   trace; each engine's gain (lookup on / off) beside the absolute rates (which mix in the two engines' offload
   designs). Predicted: Holon's gain ≥ Strata's on the rewrites, within ±10% elsewhere.
6. **Memory.** The expert cache the hybrid lock gives up against the MTP lock — over the offload store's classes,
   the cache slots lost times a slot's bytes (its `layout` line), the same engine flags otherwise; the staging slots'
   share of it (inside the pools, §7) and the pools' difference reported beside it — is at most 256 MiB on every card;
   host RAM unchanged within 64 MiB. The pools repeat start to start (S9, S10: every start of an arm the same to
   10 MiB); where they do not, the median of 3 starts. Predicted: 150–230 MiB (S10 on the RTX 3090 lock: 200, of it
   58 the staging; the pools 140 MiB smaller, §7).
7. **Locks.** For each card where acceptance 2–4 and 6 pass, written through `holon_tools tune --spec-cost` with
   approval delegated: snapshot run-identical ×3, L2 in the reference form passing (`v1-qwen4-35b.md` D15a),
   `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag picks it, serves 33,792 tokens, xgrammar, swap 0.
8. **Propagation.** The core seam (D5) moves the core, and with it every committed lock: `check_lock_impact.py` counts
   **31 heads** (through `holon`, `drafters.mtp`, `std.moe`, `std.tiered`, `std.mixers.gdn`, `models.qwen4_exp`) on the
   RTX 5080 (10), 4090 (9), 5090 (7) and 3090 (5), from 11 model repositories (16 checkpoints): Qwen4-35B-A3B,
   Qwen3.8-Flash-Next (two quantizations), Qwen3.8-27B (two), Qwen3-30B-A3B (GGUF ×2, NVFP4, MXFP4), Qwen3-8B (bf16,
   FP8, NVFP4, GGUF ×2), GLM-5.3-Flash. Each advances byte-identical (×3) but the four Qwen4 locks this milestone writes
   (acceptance 7); the RTX 3090 on the desktop of the earlier rounds; `scripts/ci/check_locks.py --release` passes on
   the branch. Predicted: byte-identical everywhere (a policy without the new hook sizes, captures and profiles
   everything as before, §5).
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
table writes, and gains `propose` (the lookup without the writes, with the match length) and a site parameter `n_max`,
which wins over the deployment's `ngram.max` (a lock or flag carrying `ngram.max` 3 would otherwise keep every agreement
below `WIDE`, silently; `WIDE` ≤ `MATCH` is asserted). The hybrid forwards `admit` to both and `substeps` / `lookahead`
to the base at the capped k; it refuses a base with draft laws (`q_support`) and composed drafters with hooks it does
not forward (`rewind`, `stats`); where `max_draft_tokens` ≤ k there is no room past the base's drafts and it returns the
base itself. Why no core seam ("several drafters per slot"): the composition is one plugin's policy, `ctx.unit` is the
ABI's way to wrap a unit by Ref, and it pins the composed plugins in the lock (`BuildContext.used`).

**D2 — the lookup: the longest agreement, on the device, in one kernel.** Rev 1 kept ngram's rule (the latest
occurrence of the last 3-gram, else 2-gram) and capped the draft at the match length. The replay of S3's outputs
(§6) found the latest trigram is often the wrong source in code (a trigram such as `"\n        self"` recurs; the latest
occurrence is in the reply's own earlier lines): 81% of rewrite positions had a usable proposal (n > 2, its first two
tokens right) against 98% with the longest agreement. So the lookup's rule becomes: the earlier position whose
preceding tokens agree longest with the row's end, counted to `ngram.max` (16 for the hybrid, `MATCH`; 3 by default
for `drafters.ngram`, whose behaviour is then unchanged: the latest occurrence of the longest of the last 3 / 2
tokens; panel A checked the two rules equal on 4,000 random cases), at least `ngram.min`, the latest of equals. The
drafts are the k tokens after it, capped at that agreement (SuffixDecoding's α = 1: a fresh 3-token agreement proposes
3, a copy in progress the full window). One Triton launch on CUDA (`drafters/ngram/kernel.py`: per row and block of
positions, the agreement over n_max, an atomic max of agreement · L + position), 0.027 ms a step at 33,792 tokens
against 0.12 ms for rev 1's torch lookup and 0.7 ms for the same rule in torch ops (an RTX A5000); the torch ops stay
the CPU path and the test's reference, and only that path allocates their constants (≈ 4.8 MiB at 33,792 tokens).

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
0.85–0.95); 9 kept more of the short edits. **Rev 3** (panel C M5: S7's screen came before the copy rule, and 9 against
12 was within S9's round-to-round spread): S10 screened `WIDE` 6 against 9 with the copy rule, on both trace sets and
six prose spans, 2 rounds: on the traces 6 was within the rounds' spread of 9 (set a 1.21–1.22 against 1.20–1.21, set b
1.26–1.31 against 1.24–1.25), and on prose it lost the held-out 32768/5 in both rounds (0.947, 0.944 against 9's 0.982,
0.987): one cell, a few points, so 9 stays as the rule rev 2 had, not as shown better. `WIDE` and `MATCH` stay
constants, not options (measured, and no deployment has a reason to set them). **Rev 1 → 2, the gate:** panel C (M2)
proposed gating on all k drafts, so that a narrow step verifies the base's own drafts; S4 and the replay measured it: on
the rewrites 38% of wide steps then found the row handed back to MTP (MTP's second draft disagreed though the copy went
on), and the replay's 12-request geomean fell from 1.32 to 1.09 (§6), while on prose the two gates measured alike (1.00
/ 1.00). The first-token gate stays. A narrow step on a taken-over row verifies the lookup's second draft instead of
MTP's; acceptance 3 measures what that costs. No chain (Strata's `--lookup-chain`): deferred (§9).

**D4 — the policy: `std.spec.cost_k`, expected tokens per cost, one request at a time, a copy under way.** A step
verifies the narrow width (1 + `spec.k`) or, with one running request that no logits processor constrains, the wide one
(1 + `max_draft_tokens`); wide when the request is copying — its last verified row was a take-over past k that accepted
every draft it verified, and its latest drafts (`n_draft`, n) are past k too — and they promise more tokens per cost
than narrow by 3% (Strata's margin). **Rev 2, the copy rule:** at depth 1 the policy picks step N's width from the
drafts N − 1 verifies, before N − 1's outcome is known, and a single take-over is often a phrase that recurs, not a
copy: in S8's prose half the wide steps verified MTP's 2 drafts (the copy had ended: `6:2` in the probe's trace) or
accepted 0–1; requiring the previous row to have copied all it verified cut those (S8 → S9) at one narrow step per copy
on the trace. S8 → S9 also added D8's copying warm-ups, so S10 measured the rule alone, with the warm-ups (panel C M5):
without it the traces gained 1–3 points more (set a 1.23–1.25, set b 1.22–1.32 against 1.20–1.25) and prose lost the
held-out 32768/5 in both rounds (0.963, 0.961): one cell, so the rule stays as rev 2 had it. Another row's commit leaves
the flag be (only the flagged row's own outcome clears it: panel A m4). Expected tokens: narrow, 1 + q + … + q^k; wide,
p · (1 + q + … + q^min(wide − 1, n)) + (1 − p) · the narrow rows' running mean (EMA 0.05, prior 1 + 0.6·k). q is the
per-token continuation rate of lookup rows, from decayed counts (0.97) of accepted drafts and of rows that stopped
short, prior 0.88 worth 4 (Strata's estimator; rev 2 kept Strata's buckets by n, but with `max_draft_tokens` 6 a wide
row drafts 6 except near its source's end, so one bucket held nearly every row: panel B m7); **p** (panel C M3) is the
decayed share of wide steps whose row still had the lookup's drafts when verified, prior 0.8 worth 4: at depth 1 the
policy reads `n_draft` one step late and a copy may have ended there, and p charges that waste to the wide width (at
depth 0 it stays at 1). S10 measured p's worth on top of the copy rule (panel B m7): without it the traces measured
alike (set a 1.23–1.27, set b 1.23, against 1.20–1.25) and prose lost 32768/5 in both rounds (0.955, 0.967) and two
cells in one. p stays. Constrained rows stay narrow: each draft needs a grammar mask computed on the host, and the agent
bench sends none (panel B M4; deferred, §9). After a preemption a row has no drafts (`seq.n_draft` = 0, D5: the
scheduler zeroes it, and a verify row still in flight at depth 1 commits 0 for it, panel A m2), so nothing is learned
from its re-prefill. Everything is learned from committed outcomes only, so the widths a run picks, and its trace,
repeat run to run given its requests in order (what the policy learns carries across requests: the benchmarks' warm-up
and order are fixed).
**Why not `fixed_k`:** one policy per module; its table of k by rows is a different job, and `cost_k` refuses a `spec.k`
table with a clear error.

**D5 — the core seam: a verify step's most tokens, declared by the policy.** Panel C (B1) found rev 1's memory estimate
missed the MoE offload store's graphed staging slots: `top_k · max_seqs · (1 + max_draft_tokens)` experts in each of the
six classes (four target, two MTP), out of the expert cache — at `max_draft_tokens` 12 and `max_seqs` 2, 971 MiB more
than the MTP lock's on the RTX 5080, 4090 and 3090. The wide step runs at one row, so the step's most tokens are
max(`max_seqs` · (1 + k), 1 + `max_draft_tokens`), not their product. **Today → change:** a draft policy may declare
`verify_tokens()` (`holon.api.hooks.DeclaresVerifyTokens`, ABI 1.11, additive): the most tokens of a verify step it asks
for. The engine builds the policy before the model (it reads only options), passes the units `max_verify_tokens` (absent
the hook: the product, as today), sizes the executor's token, logits and mask buffers by it, captures a width's graphs
only for the buckets whose rows it holds, prices each graph's execs per bucket that captures it, profiles two verify
steps — every slot at the widest width it holds there, and the widest width at the most slots that hold it (rev 2
profiled only the first: panels A m3, B m3) —, and drops a step that would not fit to the widest declared k that does
(`_draft_k`; a policy that keeps its promise never meets it; `stats()` counts the times it narrows a k, `spec_clamps`,
panel B m2). The option is listed with the core's other options in `core/abi.txt` (`check_abi.py` now reads keys
assigned by subscript: panel B M1). std's sizers (`moe/offload.py`, `tiered/store.py`, `tiered/rows.py`,
`mixers/gdn/units.py`) and Qwen4's PLE and DFlash read `max_verify_tokens` with the product as the fallback.
`std.spec.cost_k` declares max(`max_seqs` · (1 + k), 1 + `max_draft_tokens`). And `Scheduler._preempt` zeroes
`seq.n_draft`, and a verify row still in flight then commits 0 drafts for it (its drafts went with its state; panel A
m2; of the shipped policies only `fixed_k`'s fallback counts `observe`'s `n_draft`, and no committed lock sets it). Why
a seam and not a lock option: the envelope is the policy's own rule, so a deployment that selects the hybrid without a
lock is sized right (ease of use), and a deployment without the hook is sized exactly as today (every existing lock's
trace byte-identical). Its price is the propagation of every lock the core's move reaches, 31 heads on four classes
(acceptance 8; a lock option would still move `std`'s sizers, which reach the offload locks); step 4 budgets it. Its
limit (panel B m4): one number for every row count, so a policy whose wide rows ran at several rows would capture graphs
it never asks for (at `max_seqs` 8, k 2 and width 7 the envelope 24 lets buckets 1–3 capture width 7); no lock here
meets it, and per-bucket widths (`ks(rows)`) would be the next step. Proof: `core/tests/test_plans.py` declares 1 row of
1 + 3 on `fixed_k` and checks the option, the graphs a bucket captures, the clamp at 2 rows and plain decoding's output.

**D6 — batching: wide steps at one running request only.** Rev 1 let the cost table decide at every row count. Two
measurements reverse it: the staging slots (D5) grow with rows × width, and ggml's quantized GEMVs leave their
small-batch kernel past 8 rows (`kernels/ggml_cuda/plugin.py`, `MMVQ_MAX`; S1's step time per extra token rises from
1.3 ms to 2.1 ms past width 7 at one row, and at two rows that cliff is at width 5). Strata keeps its lookup to one
conversation for the same reason. The agent bench's concurrent phase is where batched lookup would have shown; its
counters are reported.

**D7 — the window: 7 (k = 6) on the offload cards, the RTX 5090 screened at 7 and 13.** The replay at S1's costs (§6)
puts widths 7, 8 and 13 within 4% of each other on the trace (1.32, 1.32, 1.38); S5 measured 13 at 0.98–1.00 of 7's gain
on the trace (its rewrites 1.95 against 1.61, its short edits and quotes 1.00–1.03 against 1.09–1.19) and lower on
prose; width 7 sits below the GEMV cliff (D6). **Rev 3, width 6** (panel C M3: rev 2 compared pools, which hide the
staging slots): width 6 keeps the RTX 3090 lock's envelope at the MTP lock's 6 tokens, so it gives up 137 MiB of expert
cache against width 7's 200 (S10, §7); on the traces it measured within the rounds' spread of 7 (set a 1.23–1.24 against
1.20–1.21, set b 1.22–1.25 against 1.24–1.25) and on prose it lost the held-out 4096/3 in both rounds (0.963, 0.966
against 7's 0.982, 1.001): one cell, so 7 stays as rev 2 had it. On the RTX 5090 (experts resident, `max_seqs` 4) step 2
screens 7 and 13 on acceptance 2's and 3's cells and keeps the faster that passes both. The engine's `max_draft_tokens`
becomes 6 (or 12), `spec.k` 2.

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
and `compare` pairs two arms over the tokens both emitted alike. **Rev 3** (panels A M1, C M1): a step's tokens share
one stamp, so rev 2's window, cut at the token where the outputs part, timed that step whole but counted only part
of its tokens — against the burstier arm, up to 9% at 64 tokens; each arm's window now ends with the step that
emitted the last common token, a request is judged from 128 common tokens (or its whole reply), a kind's ratio pools
its requests' tokens and times (one stall no longer moves a 3-request geomean by 6%), and every kind reports the
share of its tokens judged (an edit judged only on its copied `old` would overstate the gain: §1). And a second file
set, `--set b` (panel C M5): the same kinds over 12 other files of like sizes, held out from every choice of S1–S9;
S10 ran it once, and acceptance 2 judges both sets.

**D9 — on by default where it wins.** If acceptance 2–4 and 6 pass on a card, its lock becomes the hybrid one (`slots:
drafter = drafters.hybrid, draft_policy = std.spec.cost_k`, `max_draft_tokens` 6 (D7), `spec.k` 2, `spec.cost`
measured by `holon_tools tune --spec-cost`); `holon serve` with no flag picks it. A card that fails keeps its MTP lock
(an escalation with the evidence, §9). Flags stay overrides (`--max-draft-tokens 2` returns the base drafter alone,
D1; `--slots drafter=drafters.mtp …`).

**D10 — the cost: measured by `tune --spec-cost`, fixed in the lock.** Strata learns costs from host wall times; Holon's
widths must repeat run to run (the snapshot trace, acceptance 1b), so the cost is a fixed number, `spec.cost`: the wide
verify step's time over the narrow one's with one running request. `holon_tools tune --spec-cost` measures it on the
lock's own engine (as `--clock` fits a tier's step cost; panel B M2): a prompt that repeats a text, so the lookup drafts
real tokens, decoded with the policy held at each declared k; the time a verify step takes from the decode's wall time
over its verify steps, the median of 3 after a warm-up; written into the lock's plugin options. **Rev 3** (panels A m6,
B m9, C): the text is the first 256 tokens of one of `tune`'s own prompts (`--prompts`: `judge/prompts/v1-qwen3_5.jsonl`
for Qwen4, whose tokenizer it is in — the default `v1.jsonl` is Qwen3's; panel B rev 3 m1), not random ids, which route
a MoE's experts unlike text and so misprice an offload card's wide step, whose cost follows its misses; and the RTX
5080's step 2 checks the tuned ratio against the wide and narrow steps timed on the edit trace itself. **Code gate**
(panel C M1): the step time was the difference of two runs over two prompts, so it carried their prefills' difference
(an offload card's prefill follows its text's misses: ± 5–8% of the ratio); it is now timed from the step that emits the
first token to the last (no prefill in the window), over a 512-token text and 256 tokens (30+ wide steps), the median of
7 texts a width (3 measured a wide step's spread across texts at 15% on the RTX 4090), each run recorded; every card's
ratio is checked against its own steps on the edit trace (panel C m2), not the RTX 5080's alone. One number for every
context (Strata's default too): S1's 1K and 4K ratios agree within 3%. Without it the policy prices the wide step at 1 +
0.1 a token past the narrow width (S1's slope on the A5000), which goes wide only on long copies (panel A m6:
conservative). Like Strata's fixed table it cannot track a card that throttles; the clock screen before every recorded
round stays.

## 5. Seams

- **Core** (D5): `hooks.DeclaresVerifyTokens` (`verify_tokens() -> int`, optional, on a draft policy) and the units'
  option `max_verify_tokens`; ABI 1.10 → 1.11 (additive: `core/abi.txt`); `Engine` builds the policy before the model;
  `Executor` takes `verify_tokens` and profiles its two verify shapes; `_draft_k`'s clamp, counted (`spec_clamps`);
  `reserved_growth` takes a fractional copy count; `Scheduler._preempt` zeroes `n_draft`, and `Engine._commit` commits
  0 drafts for a row no longer running. Unchanged for a policy without the hook: every size, graph, estimate and
  profile equals today's (the copy count is the bucket count when every bucket captures every variant; the two
  profile shapes are one). The docstring of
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
  independent of the copy, so it bounds from above. **Rev 3, the curve** (panel C m2: rev 3's rules — `WIDE`, the
  copy rule, one q —, a narrow step 1 and a wide one `spec.cost`, set a, kinds pooled): at 1.30, 1.39, 1.50, 1.60,
  1.70, 1.80, 2.00 the mean is 1.38, 1.34, 1.28, 1.24, 1.19, 1.15, 1.06 (past ≈ 1.9 the policy stays narrow, and the
  narrow take-overs alone remain); S9 and S10 measured 0.90–0.96 of it at 1.39, so a card's acceptance-2 prediction is
  0.90–0.96 × the curve at its tuned `spec.cost`: ≥ 1.10 throughout up to ≈ 1.6, across 1.10 at 1.6–1.75.
- **Spikes S5–S10** (the same card and lock; 2 ABBA rounds each; S5 at `max_seqs` 1, S6–S10 at the lock's 2; decode
  ratios hybrid / MTP; S5–S9 by full-reply ratios, S10 by rev 3's `compare`; `local/tmp`, not evidence):

  | spike | code | trace (12-request geomean; rewrite / edit / short / quote) | D11 prose decode (1K, 4K, 32K × 3 spans) |
  |---|---|---|---|
  | S5 | rev 2 lookup (D2), first-token gate, `WIDE` none | 1.27 (1.61 / 1.24 / 1.19 / 1.09); width 13: 1.24–1.26 | 1K / 4K (other plan): 0.91 / 0.96; never wide 0.99 / 0.97 |
  | S6 | the same | — | 1K, 4K: 0.90–1.50, four of six below 0.95; never wide 0.98–1.10 |
  | S7 | `WIDE` 9 / 12 | 1.24–1.28 / 1.21–1.22 (none: 1.27–1.28) | 9 and 12: 4K/1, 4K/2 back to 0.98–0.99; 4K/0 0.92 (a graph captured on first use, D8) |
  | S8 | `WIDE` 9, a 64-token warm-up repeat (no copy) | 1.19 / 1.23 | 0.91–0.97 on 1K/0, 4K/0, 32K/0, 32K/2; 1.45 on 1K/2 |
  | S9 | + the copy rule (D4), the copying warm-ups (D8) | 1.28 / 1.21 (1.58–1.64 / 1.17–1.21 / 1.04–1.08 / 1.02–1.05) | 0.99–1.01 where the outputs agree (5 cells); 1.57–1.60 on 1K/2; parted cells 0.85–1.23 |
  | S10 | rev 3 (one q, the profile, the flag's order), with five arms against MTP: rev 3; width 6; `WIDE` 6; no copy rule; no p | set a 1.21 / 1.20 (1.63 / 1.16 / 1.06–1.07 / 1.04–1.05), set b 1.24 / 1.25 (1.65–1.67 / 1.19–1.22 / 1.09–1.11 / 1.09–1.10); the four others 1.21–1.32, within the rounds' spread of it | 1K–32K × spans 0–5: rev 3 0.98–1.14 on the 14 judged cells, 1.62–1.68 on 1K/2, 4 cells parted before 128 tokens; each other arm lost one held-out cell in both rounds (D3, D4, D7) |

  S9's prefill: 4K and 32K 0.99–1.00; 1K 0.92–0.93 on two spans and 0.76–0.87 on the others. In process, three
  prompts each, the 1K prompt took 300 ms with the MTP lock, 320 with the hybrid and 320 with the MTP lock held to the
  hybrid's pools: the price of §7's memory, not the drafter. S10's 1K prefill, the median of six spans: 0.94, 0.93;
  4K and 32K 1.00. **The 1K stall (S10b,** panel C m1**):** a 1K prompt's prefill takes 60–120 ms more in a few cells of
  a run — for the hybrid 1024/4 and 1024/5 in all four runs (in process and under `offload_ctx`), for width 6 1024/2
  and 1024/3, for the MTP lock none in three runs and 1024/2, 3, 5 in one (its S10 round 1, run last) — in the
  prefill step itself, with no graph captured and no cache move (`move_stats` unchanged). So it is not a first use (a
  1K prompt in the warm-up would not move it), and not the arm's own decodes alone (the MTP lock's two rounds
  differed): something outside the arm's history (host or RAM-tier state) takes part. Its cause is not found;
  acceptance 3 measures prefill in a separate pass and reports the stalls per arm (§9).
- **Predictions:** acceptance 2–4 as stated there; per card, the 24 GB cards like the A5000 (the same lock family and
  ratios within 10%: `v1-qwen4-agents.md` §6), the RTX 5080 below (§9), the RTX 5090 above on the rewrites if width 13
  wins its screen.
- **Plants:** none new; the existing `bounded` plants cover the verifier.

## 7. Memory fit

What the hybrid costs is expert cache: the offload store's slots are what is left of the state pools after its graphed
staging slots, which sit inside them (`tiered/store.py`). Measured on the RTX 3090 lock (an RTX A5000, `max_seqs` 2):

| | MTP lock | rev 2 (S9) | rev 3, width 7 (S10) | rev 3, width 6 (S10) |
|---|---|---|---|---|
| state pools | 19.42 GiB | 19.24 (−184 MiB) | 19.28 (−140) | 19.28 (−140) |
| staging slots per class (top_k 8 × a verify step's most tokens) | 48 | 56 (+58 MiB over the six classes) | 56 (+58) | 48 |
| expert cache, target classes | 17,918–17,922 slots | 17,678 | 17,718 | 17,782 |
| **expert cache lost** (slots × their bytes, all classes) | — | **245 MiB** | **200 MiB** (1.1% of it) | **137 MiB** |

Rev 2's account read the pools only, so it put the staging at nothing ("width 6 costs the same pools as 7": the same
pools, 63 MiB more cache; panel C M3). The pools' 140 MiB, by the executor's reads (S9's decomposition; at rev 3 the
free memory read is 40 MiB higher: the cuBLAS workspace segments S9 found pinned at the read are gone — rev 3 also
profiles the 1 × 7 step, D5; which change freed them is not traced): the graph estimate +76 MiB (three verify
graphs at width 7 in bucket 1, each bucket's execs priced at their largest's), the free memory read after it −68 MiB
outside the allocator (the code those captures load, kept: the estimate also counts it once per bucket, so part of it
stays unused at run time — the hybrid's least free VRAM over a run is 28–52 MiB above the MTP lock's, S10), +7 MiB of
buffers (the lookup's history, GDN's replay rows, PLE's saved C). So of the 200 MiB, ≈ 150 is need (graphs and their
code, buffers, staging) and ≈ 30–50 the estimate's double count (§9). Predicted 150–230 MiB on every card (acceptance
6), taken from the expert cache by the ledger; host RAM unchanged. Its price is acceptance 3's 1K prefill: a 1K
prompt streams the experts the cache misses, so its time grows with the cache lost (S9: +20 ms for 245 MiB; S10:
+15 ms for 200).

## 8. Steps

| step | work | checks | days |
|---|---|---|---|
| 0 | design; spikes S1–S10 (A5000); the replays | panel rev 1 … clean | 1 |
| 1 | the core seam; ngram's lookup (kernel) and `propose`; units for mtp/ngram; `drafters.hybrid`; `std.spec.cost_k`; `tune --spec-cost`; `bench/edit_trace.py`; `offload_ctx.py` `--seqs`, stamps, `compare`, warm-up; tests | affected tests on CPU and GPU; `bounded` spec vs plain on the A5000 | 1 |
| 2 | per card: `tune --spec-cost --prompts judge/prompts/v1-qwen3_5.jsonl` and the acceptance-2 prediction it implies (§6's curve); the RTX 5090's width screen (D7) on acceptance 2's and 3's cells; the RTX 5080's checks (D10: the ratio against the trace's own steps; acceptance 3's three arms on 1K, 4K and the short and quote kinds; the cache slots by width; misses per narrow and wide step) | records in `local/evidence/` | 0.5 |
| 3 | acceptance 2 (both sets), 3 (three arms, six spans), 5 rounds per card; acceptance 4 per card; acceptance 6 | ABBA, clock screens | 2 |
| 4 | locks (`tune --approve` per passing card); propagation of the 31 heads ×3 on the four classes (acceptance 8); `check_locks --release` | | 1.5 |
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
  loaded before measuring); of the hybrid's own price (§7) ≈ 50–70 MiB. It is not free to take back: graphs a planner
  keys by how far a row has reached (QSA's sparse attention past 2,051 tokens) are captured on first use, outside the
  estimate, and today that surplus is what holds them. A fix gives every lock's serving pools ≈ 270 MiB more, while
  its snapshot runs on the pools it recorded (`propagate`: the trace would advance unchanged), so no check this
  milestone runs would test the margin the first-use graphs then lack: its own milestone, with those graphs counted
  at start. No scoped fix for the hybrid alone keeps the other locks' sizes as they are (panel C M4): the double count
  is in how every bucket's execs are priced, not in the added width.
- **The 1K stall** (§6): 60–120 ms on some 1K prompts with either drafter, cause not found (not a graph capture, not
  a cache move). Users meet it as TTFT, which acceptance 4 judges; acceptance 3 reports it per arm. Root-causing it
  needs the store's per-step miss and fetch counters on a stalled and a clean prefill: pre-existing offload behaviour,
  deferred with the evidence.
- **Deferred:** an exact graph estimate (above); the 1K stall's cause (above); Strata's chain (lookup after the MTP
  drafts); wide steps for constrained rows (the masks' host cost, unmeasured); a lookup across requests (REST /
  SuffixDecoding's global tree); costs bucketed by context; batched wide steps; the staging slots of a class pinned
  whole (MTP at `aux.*=1.0` needs none: a saving for every offload lock, not only this one's).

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

**Rev 2 → panel.** A (correctness; re-ran D2's rule against a reference on 4,000 cases and the tiny model's exactness
over 11 configurations, all equal): M1 `compare`'s window cut inside a step and blind to how much of a reply it
judged → step-end windows, judged shares, a kind with too little judged an escalation (§1, D8); m2 a verify row in
flight past a preemption committed its stale `n_draft` → 0 for a row no longer running (`engine._commit`; A's probe:
14 preemptions, 0 stale counts after it); m3 the profile missed the 1 × 7 step → both shapes (D5); m4 the copy flag
cleared by another row's commit → only by its own (D4; `test_fixed_k.py`); m5 leftover products (`tune --cpu-split`'s
miss bound → `verify_tokens`; ngram's torch-path constants → that path only); m6 random ids in `--spec-cost` →
the tune's prompts (D10), `ngram.max` below `WIDE` → the site parameter wins, `WIDE` ≤ `MATCH` asserted (D1). B
(generality): M1 `max_verify_tokens` unlisted in `core/abi.txt` → `check_abi.py` reads subscript keys, listed; M2 the
seam's price unstated → the 31 heads named (acceptance 8), weighed (D5), budgeted (step 4), §9's reason corrected;
m1 `BuildsPolicy`'s docstring says the policy is built before the model; m2 the clamp silent → counted
(`spec_clamps`, `test_plans.py`); m3 = A m3; m4 the scalar envelope's limit → recorded (D5); m5 = A m6; m6 = A
m5; m7 cost_k's buckets → one q (D4), p measured by ablation (S10); m8 constants, not options (D3); m9 the instance
override documented in `spec_cost`'s docstring, the prompts as A m6; m10 the warm-up change noted in
`bench/README.md`. C (performance and numerics): M1 = A M1, the minimum raised to 128 tokens and kinds pooled; M2 the
parted prose cells unpredicted → measured per cell with step-end windows (S10) and predicted from them (acceptance 3);
M3 the memory measured as pools, blind to the staging slots inside them → acceptance 6 measures the expert cache lost,
staging reported (§7: S9's 184 MiB of pools were 245 MiB of cache, 58 of them staging; rev 2's "width 6 costs the
same" compared pools); M4 the price includes accounting, not need → the bar split into the drafter's cost against the
MTP lock held to the hybrid's cache and the memory's price (acceptance 3), the accounting share and the deferred fix
put to the owner with numbers (§9: no scoped fix keeps the other locks' sizes); M5 confounded, in-sample evidence →
S10 ablates the copy rule and p alone, re-screens `WIDE` 6 / 9 and width 6, on held-out cells (trace set b, spans
3–5); m1 the stall → S10b timed its steps: not a first use but the cache's state, the same cells every run (§6), so
the median over six spans; m2 predictions on their bars → stated as likely 3 more rounds, and
acceptance 2's from the card's tuned cost by §6's curve; m3 acceptance 4's decode prediction → ≈ 1.00. The RTX 5080's
five measurements are step 2's (§8). Rejected: none.

**Rev 3 (the author, from S10).** S10 ran rev 3's code and one arm per rule taken out, on both trace sets and six prose
spans (§6). Every variant passed the traces alike (1.20–1.32, within the rounds' spread), so the traces cannot rank the
rules; each variant but rev 3 lost one held-out prose cell in both rounds (D3, D4, D7) — one cell each, thin, but the
only evidence that separates them: each lost cell is 2–3 points below rev 3's, at ≈ 2.5% round noise, so it keeps the
rules rev 2 already had (`WIDE` 9, the copy rule, p, width 7) rather than showing them better. The held-out set b
measured as set a did (1.24–1.25 against 1.20–1.21): no sign the rules fit set a. Memory re-measured as the expert cache
(§7): 200 MiB at rev 3 (245 at rev 2), so acceptance 6 predicts 150–230. The 1K stall is not a first use (S10b, §6), so
acceptance 3 takes the median over six spans, and a context with fewer than half its cells judged (cells part early
and deterministically: 4 of 18 at S10) is an escalation rather than a silent pass. Acceptance 3's three arms split the
drafter's cost from the memory's price; the relaxed bars (ii) stay escalated to the owner, now with the accounting
share and the deferred fix's numbers (§7, §9): the 200 MiB hold ≈ 30–50 MiB of double count, and the 1K price at need
alone would be ≈ 0.95 instead of 0.93–0.94.

**Rev 3 → panel.** A: nothing remaining; nits taken — the clamp counter counts calls, so it is `spec_clamps` (the
times `_draft_k` narrows a k); `compare` times no reply of a step or two; the drafted counter after a preemption left
as is (stats only). B: m1 `--spec-cost`'s default prompts are Qwen3's ids → D10 and step 2 name
`v1-qwen3_5.jsonl`; m2 the commit change and `fixed_k`'s fallback → §5 and D5. C: M1 the 1K prefill ratio was the
stall's, which the MTP lock itself showed in one round of two → a prefill-only pass (`offload_ctx --prompt-repeats`),
the stalls reported per arm, the cause probed (no capture, no cache move) and deferred (§9); M2 the per-cell decode
bar would fail on timing chance → pooled per context at 0.98 with a per-cell floor of 0.95 (acceptance 3), the
keep-decisions worded as keeping rev 2's rules; m1 the held arm's cache slots checked from its `layout`; m2 `compare`
tested (`tools/tests/test_offload_compare.py`: a cut inside a step, a request parted under `least`, a short reply
judged whole, kinds pooled).

**Rev 4 → panel.** A: nothing remaining. B: nothing remaining. C: M1 the decode pool lets a copying cell's gain
(1K/2 at 1.6, 4096/5 and 32768/1 at 1.07–1.14) pay for a broad loss — on S10's data a 3% loss on every other cell
still passed (pooled 0.99–1.07) and the floor never fired → each cell's ratio capped at 1 before pooling (acceptance
3; `compare`'s `capped`, tested): S10 0.993–1.000, the 3% counterfactual 0.964–0.971; the uncapped pool and the
gaining cells reported beside it.

**Rev 5 → panel.** A: nothing remaining; nit taken — `compare` kept a kind's totals under the arms' names beside its
fixed keys, so an arm named `judged` would collide → fixed keys. B: nothing remaining. C: nothing remaining.

**Code gate** (the panel on the build, `b88c6ad4..9c0d9025`). A: nothing remaining (the affected tests, the stress
harness byte-identical). B: nothing remaining (`run_all.sh` green, core 5,399 of 6,000 lines). C: M1 `tune
--spec-cost` timed a step as the difference of two runs over two prompts, so it carried their prefills' difference
(± 5–8% of the ratio on an offload card) → decode steps alone, the median of 7 texts a width, every run recorded
(D10; `9a051a34`); m2 every card's ratio checked against its own trace steps (§11) → taken; the option to pair both
widths on one text → not taken (an order and cache bias for ± 3%). Re-review: nothing remaining.

**Owner ruling (2026-12-11)** on rev 2's relaxed bars, escalated with the A5000's numbers (S9: 1K prefill 0.92–0.93
on two spans; S10: 1K 0.93–0.94 as the median of six spans, ≈ 0.95 at need alone without the double count, 4K and 32K
1.00; the cache lost 200 MiB against rev 1's predicted 160 on the RTX 5080; TTFT predicted 0.95–0.99): "(a), yes. The
hybrid becomes the default lock wherever it passes these bars": acceptance 3 (ii) at 0.92 / 0.97 / 0.98 for 1K / 4K /
32K, each the median over spans in the prefill-only pass; (i) held at 0.98 at every context, not relaxed; acceptance 4's
TTFT ≥ 0.95 per phase; acceptance 6 ≤ 256 MiB on every card; the decode bars unchanged. The stall stays reported per
arm. A card within noise of a bar, or below one, goes back to the owner as a borderline or failing verdict, not
waived; on a card that fails, its lock stays MTP and the hybrid is opt-in there. The graph estimate's double count
(§9) is its own milestone after this one.

**Final review** (the panel on `9c0d9025..f46dd1a2`: the locks, the record, the README). A: nothing remaining (each
card's cost recomputed from the recorded steps; the RTX 5090 lock's diff against 8.lock the intended one; the README's
opt-in flags layer on the MTP locks as written). B: m1 the held arm's ratio unnamed → named (hybrid / held); m3
`spec.cost` optional on the opt-in line → said, with its default; m2 alternating the widths text by text in `tune
--spec-cost` → not taken here (the median of 7 already absorbs the drift; a tune change after the locks would move their
recorded cost), noted for the tune's next change. C: M1 width 13 passes acceptance 4 too, and width 7 has the one RTX
5090 decode ratio under 0.98 → the verdict says D7 picks 13 and gives 13's thinner acceptance 3 margins as the reason
the lock waits at 7 for the owner (§11); M2 S11's set b, held out, keeps the gain without narrow take-overs → reported,
the cause paragraph rewritten (neither confirmed nor ruled out); m1 the prefill pass's 1K offset is on one arm per card,
named; m2 a fixed ≈ 1% step cost beside the narrow take-overs → recorded; m3–m8 wording, brackets, ranges and the
README's numbers → fixed.

## 11. Record

Every run on the card of its class (the RTX 3090 on the desktop of the earlier rounds), at the class's lock propagated
at this branch (acceptance 8); clock screens before, between and after the rounds steady (slowdown < 0.05). Records:
`docs/dev/evidence/qwen4_lookup_2026-12-11.json` (every round's ratios, kinds, cells, stamps' summaries, the spec-cost
runs, memory, agent rounds) and `local/evidence/`.

**Step 2, `spec.cost`** (`tune --spec-cost` after the code gate, the median of 7 texts; in brackets the ratio of the
edit trace's own wide and narrow steps, set a, the hybrid lock): RTX 3090 1.40 (1.44), RTX 4090 1.19 (1.25), RTX 5080
1.31 (1.36), RTX 5090 1.22 (1.26) at width 7 and 1.69 (1.80) at 13. The tuned cost sits 2.8–5.9% under the trace's ratio
on every card, so the policy goes wide a little more than it would at the trace's cost; acceptance 2 measures the
result. The RTX 5080's ratio is not the outlier §9 feared (1.31, between the 24 GB cards').

**Acceptance 2, edit trace** (3 ABBA rounds; the hybrid lock / the MTP lock; kinds rewrite / edit / short / quote,
pooled; in brackets the share of a kind's reply tokens judged where it is under 1):

| card | set a mean | set a kinds | set b mean | set b kinds | verdict |
|---|---|---|---|---|---|
| RTX 3090 | 1.203–1.204 | 1.69 / 1.03 (0.36) / 1.10 (0.96) / 1.09 (0.75) | 1.261–1.263 | 1.69 / 1.19 (0.15) / 1.14 / 1.11 (0.79) | pass; edit judged < 0.5: escalated |
| RTX 4090 | 1.317 | 1.94 / 1.19 (0.69) / 1.13 (0.29) / 1.15 (0.75) | 1.363–1.365 | 1.94 / 1.32 (0.96) / 1.16–1.17 / 1.17 (0.81) | pass; short (a) judged < 0.5: escalated |
| RTX 5080 | 1.226–1.231 | 1.78–1.79 / 1.06 (0.55) / 1.10 / 1.09 (0.55) | 1.280–1.282 | 1.81 / 1.23–1.24 (0.91) / 1.09–1.10 / 1.10 (0.79) | pass |
| RTX 5090, width 7 | 1.336–1.337 | 1.94–1.95 / 1.24 (0.59) / 1.17–1.18 (0.96) / 1.13 (0.63) | 1.367–1.369 | 1.94 / 1.32–1.33 (0.79) / 1.18–1.19 / 1.15–1.16 (0.78) | pass |
| RTX 5090, width 13 | 1.397–1.400 | 2.48–2.49 / 1.25 (0.59) / 1.12 (0.89) / 1.10 (0.75) | 1.453–1.454 | 2.48–2.49 / 1.37 (0.77) / 1.16–1.17 / 1.13 (0.76) | pass |

The edits judged least part where the reply's greedy path moves (an `edit_file` call's `new` text parts at 38–757
tokens); the whole-reply gains (acceptance 5's) agree in sign but are larger, 1.18–1.33 on set a's edits against the
judged windows' 1.03–1.24.

**Acceptance 3, prose, batch 1** (3 ABBA rounds, spans 0–5; decode the capped pool, range over rounds, with the uncapped
pool, the cells judged and the lowest cell; prefill (ii) hybrid / MTP from the prefill-only pass, the median of six
spans):

| card | 1K decode | 4K decode | 32K decode | lowest cell (every round) | prefill (ii) 1K / 4K / 32K | verdict |
|---|---|---|---|---|---|---|
| RTX 3090 | 0.987–0.988 (1.01; 5/6) | 0.993–0.994 (1.00; 3/6) | **0.960–0.962** (0.96; 3/6) | **32768/5 0.937–0.939** | 1.09 / 1.00 / 1.00 | **fail** (32K pool, the floor) |
| RTX 4090 | **0.976–0.977** (0.98; 5/6) | 0.983–0.985 (1.02; 4/6) | 0.986 (0.99; 3/6) | **1024/1 0.928–0.930** | 1.13 / 1.00 / 1.00 | **fail** (1K pool, the floor) |
| RTX 5080 | 0.990–0.992 (1.01; 5/6) | **0.973–0.974** (0.99; 4/6) | **0.972–0.973** (0.98; 3/6) | **32768/5 0.937–0.938** | 0.97–0.99 / 1.00 / 1.00 | **fail** (4K, 32K pools, the floor) |
| RTX 5090, width 7 | 0.996–0.997 (1.00; 5/6) | 0.992–0.995 (1.08; 6/6) | 0.984–0.986 (1.00; 4/6) | 32768/5 0.968–0.971 | 0.975–1.012 / 1.00 / 1.01–1.03 | pass |
| RTX 5090, width 13 | 0.992–0.996 (0.99; 5/6) | 0.983–0.986 (1.08; 6/6) | 0.983–0.985 (0.99; 4/6) | 4096/2 0.953–0.964 | 0.989–1.027 / 1.00 / 1.01–1.02 | pass |

Every context has at least half its cells judged (3 of 6 at the least: the RTX 3090's 4K and 32K, the 4090's and 5080's
32K). Hybrid / the MTP lock held to the hybrid's cache (the RTX 5090 is resident: no cache to hold) measures about as
hybrid / MTP does — RTX 3090 32K 0.965, 4090 1K 0.977–0.978, 5080 4K 0.959–0.960 and 32K 0.963 — so **the loss is the
drafter's, not the memory's** (on the RTX 5080 the held arm runs 1–1.5 points faster than its own MTP lock, in decode
and at 4K and 32K prefill too, so its hybrid / held reads lower than hybrid / MTP; the verdict fails either way).
Prefill (i), hybrid / held, by the pass: RTX 3090 1.11 / 1.00 / 1.00, 4090 1.01 / 1.00 / 1.00, 5080 **0.87–0.89** / 0.99
/ 0.99; at 1K by the run timer (below): 0.995–0.999, 0.980–0.996, **0.922–0.943** — the RTX 5080 fails (i) at 1K by both
timers, and rests on a held arm faster than its own MTP lock (≈ 1.05 at 1K by the run timer, with a smaller cache: not
explained).

*The cause* (probed on the losing cells): there the hybrid never goes wide (no third draft accepted); what changes is
its **narrow take-overs** — an agreement of 3–8 tokens replaces MTP's second draft with the lookup's, accepted less
often there (0.54–0.57 against MTP's 0.63–0.68: RTX 3090 32768/5, 4090 1024/1, 5080 32768/5). Beside it, a fixed cost of
≈ 1% a step: on cells where both arms emit the same tokens with the same acceptance the hybrid decodes at 0.986–0.996 on
every card (the lookup kernel, 0.027 ms on the A5000, is ≈ 0.25–0.5% of a step; the rest is not traced), so a hybrid
without narrow take-overs would recover to ≈ 0.99, not 1.00. Spike S11 (the RTX A5000, rev 5 against a hybrid that takes
a row over only at `WIDE` agreement, 2 rounds) neither confirms nor rules out the narrow take-over as the prose loss: on
the edit trace's set a the variant gives back most of the small-edit gain (mean 1.22–1.25 → 1.17; edit 1.18–1.20 → 1.08,
short 1.08–1.11 → 1.02–1.03), but on the held-out set b it keeps it (mean 1.22–1.25 → 1.22–1.23; edit 1.17–1.21 →
1.20–1.22, short 1.07–1.11 → 1.05–1.07, quote 1.07–1.10 → 1.06–1.07); on prose rev 5's cells spread 8–10% between the
A5000's rounds (1024/5 1.053 and 0.955, 4096/5 1.122 and 1.035; its pool 1.064, 1.010 against the variant's 1.020,
1.017), so no cell separates the two. A rule without narrow take-overs may cost less of the edit gain than set a
suggests; measuring it on the four cards is deferred (the owner's choice).

*The prefill pass's 1K bias.* In the prefill-only pass one arm per offload card reads a 1K prompt 18–40 ms apart from
the others, constant over rounds and spans (± 1–3 ms), and the arm differs by card: on the RTX 3090 the hybrid is fast
(207–209 ms against the MTP lock's 226–227 and held 231–232), on the 4090 the MTP lock is slow (285.6 against the
hybrid's 253.5 and held 256, though held runs MTP's drafter), on the 5080 the held arm is fast (272–274 against 302–305
and 307–312). The decode runs' own first-token prefills (`prefill_tps`, an independent timer) do not show it, but for a
smaller held-arm offset on the RTX 5080 (≈ 1.05): there 1K hybrid / MTP, the median of six spans, is RTX 3090
0.992–0.997, 4090 0.946–0.966, 5080 0.971–1.003; 4K and 32K agree everywhere (≈ 1.00). The cause is not found. On the
RTX 5090 the two timers agree (pass 0.975–1.012, runs 0.975–1.022 at width 7), so its verdict does not depend on it; on
the other three the decode verdict fails regardless. **Stalls per arm:** none flagged on any card (no run's first-token
prefill 40 ms or more over the pass's median for its prompt).

**Acceptance 4, agent bench** (3 ABBA rounds, `holon serve` at the hybrid lock's flags against the MTP lock; per phase
decode hybrid / MTP and TTFT sum MTP / hybrid, rounds 0 / 1 / 2; wall MTP / hybrid):

| card | alternate | concurrent | side | wall | verdict |
|---|---|---|---|---|---|
| RTX 3090 | 1.02 / TTFT 0.995–1.00 | 0.988–1.009 / 0.99–1.025 | 1.00 / 1.00 | 1.006–1.016 | pass |
| RTX 4090 | 1.02 / 0.973–0.975 | 0.987 / 0.988 / 0.999, TTFT 0.977 / 0.914 / **0.954** | 0.986–0.987 / 0.965–0.976 | 0.986–0.996 | TTFT median 0.954: within noise of 0.95, borderline |
| RTX 5080 | 1.02 / 0.98–1.01 | 0.985–1.005, TTFT 0.965 / 0.903 / **0.921** | 0.985–0.986 / 0.98–1.01 | 0.997–1.011 | TTFT median below 0.95, not in every round: 3 more rounds owed |
| RTX 5090, width 7 | 1.035–1.041 / 1.00 | 0.961 / 0.997 / 1.003, TTFT 0.98 / 1.065 / 0.979 | 0.996–0.999 / 0.991–1.012 | 1.004–1.025 | pass |
| RTX 5090, width 13 | 1.04 / 1.00–1.01 | **0.983** / 0.982 / 0.996, TTFT 0.991 / 0.934 / 0.984 | 0.987–0.992 / 0.984–1.001 | 1.001–1.024 | decode median 0.983: within noise of 0.98, borderline |

The RTX 5090's round 0 MTP start ran out of VRAM once (a 10.7 GiB allocation while the previous arm's server was still
releasing) and was re-run after the other arms, so round 0's pair is not interleaved in time.

**Acceptance 5, Strata** (`209be8e61`, lookup on / off, the same card and trace; the gains as medians of 3 rounds,
Holon's the hybrid lock / the MTP lock): on the rewrites Holon's gain is 0.99–1.07 of Strata's at width 7 (the RTX
5080's set a 1.79 against 1.80) and 1.33–1.37 at the RTX 5090's width 13; on edits, short edits and quotes it is
0.86–0.97 of Strata's at width 7 (0.85–0.95 at 13; short edits lowest: 0.86–0.89 on the 4090, 5080 and 5090). Both gate
on the lookup's first token agreeing with MTP's; Strata then prices every lookup width by its match length's q (§3), so
it can draft past MTP's k on agreements shorter than Holon's `WIDE` 9 (D3), where Holon's narrow take-over drafts k —
the likely reason, not measured apart. In absolute rates (which mix in the two engines' offload designs) Holon's hybrid
is ahead on the rewrites (1.01–1.10) and behind on short edits on every card (0.79–0.95). Predicted "within ± 10%
elsewhere": short edits are outside it on three cards, quotes on the RTX 5080's and 5090's set a (0.890, 0.895).

**Acceptance 6, memory** (each start's `layout`; an arm's starts within 3 slots a class of each other): expert cache
lost RTX 3090 160 MiB (of it staging 58; pools 19.47 → 19.37 GiB), 4090 167 (54; 17.86 → 17.75), 5080 93 (62; 11.71 →
11.68–11.69), 5090 none (experts resident; pools 5.15 → 5.12 GiB at width 7, 5.09 at 13). Host RAM: the RAM store holds
every expert in both arms (the same slots); the hybrid adds no host-side buffer (its lookup history is on the device);
process RSS not recorded. The held arms' layouts matched the hybrid's within 2 slots a class. Pass on every card.

**Acceptance 1b.** `holon_judge bounded --spec-vs-plain` on an RTX A5000 at the RTX 3090 lock's table with the hybrid
(16 sessions): pass on every row (the baseline, speculation with the prefix cache at depth 1, at depth 0).

**Acceptance 7–8, locks.** The propagation round advanced all 31 heads byte-identical over 3 snapshot runs (RTX 3090 5
of 5, 4090 9 of 9, 5080 10 of 10, 5090 7 of 7; Qwen3.8-Flash-Next from its hub snapshot). The RTX 5090's hybrid lock
(`rtx-5090/…/9.lock`, width 7, `spec.cost` 1.22) is written by `holon_tools propagate --approve` over the propagated MTP
lock (8.lock) with the hybrid's slots, `max_draft_tokens` 6 and step 2's tuned cost (the cost `tune --spec-cost`
measured on that engine, not re-measured inside the lock run): the snapshot trace run-identical ×3 (moved against
8.lock, another drafter); L2 in the reference form passing (v1-qwen3_5: top-1 91.5%, KL p99 1.84, ΔPPL +0.36%; v1-long:
86.3%, 2.60, +1.94%). `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag starts from it, serves a 32,625-token prompt
unclamped (the lock's 33,792), answers a JSON-schema request through xgrammar with valid JSON, and adds no swap. The RTX
3090, 4090 and 5080 keep their MTP locks (ruling above); the hybrid is opt-in there (README).

**Verdicts.** RTX 5090: pass at width 7, its lock the hybrid one. Width 13 also passes acceptance 2, 3, 4 and 6 and is
faster on the trace (set a 1.40 against 1.34), so D7's rule (the faster that passes acceptance 2 and 3) picks it. The
lock is written at 7 pending the owner's choice, on 13's thinner acceptance 3 margins: 4K capped 0.983–0.986 against
0.992–0.995, its lowest cell 4096/2 at 0.953–0.964 (0.3 points over the 0.95 floor) against 0.968–0.971; side-phase
decode 0.987–0.992 against 0.996–0.999. Width 7's own acceptance 4 has the one RTX 5090 decode ratio under 0.98
(concurrent, round 0: 0.961; median 0.997). RTX 3090, 4090, 5080: **fail** on acceptance 3's decode (above; the RTX 5080
also on prefill (i) at 1K), escalated with the evidence; MTP locks, the hybrid opt-in. Also escalated: the judged shares
under 0.5 (acceptance 2: the RTX 3090's edits, the 4090's short edits in set a), the 4090's acceptance 4 TTFT (median
0.954, within noise of 0.95) and the 5080's (3 more rounds owed, not run: the card fails acceptance 3), and the prefill
pass's 1K bias.

**Predictions against results.** Acceptance 2: predicted pass on the 24 and 32 GB cards and a likely fail or 3 more
rounds on the RTX 5080 → pass on all four (the 5080's tuned cost 1.31, not above 1.6). Acceptance 3 decode: predicted
capped 0.99–1.00 → 0.96–0.99 on the offload cards (the per-cell losses S10 put at 0.98 and above reach 0.93 on another
card's numerics), 0.98–1.00 on the RTX 5090: the miss that decides three cards. Prefill (ii): predicted 0.93–0.95 at 1K
→ 0.95–1.02 by the run timer (the pass reads 0.97–1.13, above). Acceptance 4: predicted decode 0.99–1.02 and TTFT
0.95–0.99 → decode 0.96–1.04, TTFT 0.90–1.07 (the concurrent phase spreads most). Acceptance 6: predicted 150–230 MiB →
93–167. Acceptance 8: byte-identical, as predicted.

**Drifts.** The locks are written through `propagate --approve` at step 2's tuned cost rather than by `tune --spec-cost
--approve` (the same measurement; one fewer GPU hour a card). Step 3's RTX 3090 and 4090 rounds restarted after the code
gate changed `tune --spec-cost` (the old method's costs: 1.39 and 1.15; the rounds use the new ones). The RTX 5090's
lock is at width 7 where D7's rule picks 13 (above), pending the owner.
