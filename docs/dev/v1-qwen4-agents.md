# v1 — Qwen4-35B-A3B's locks for an agent with subagents

Status: **design rev 5** (2026-12-10), clean with the panel (A correctness against the code, B generality and
simplicity, C performance, numerics and testability); the D7 and D9 core diffs go to the owner. §1–§8 are the design and its predictions, fixed before the lock rounds
measure them; §9 records the rounds; §10 the review log.

**Scope.** The agent bench (`docs/dev/v1-agent-bench.md`) found Qwen4-35B-A3B's shipped locks (`max_seqs` 1, one
recurrent checkpoint, no host tier) 51–66% slower than Strata on an agent that runs several subagents, all of it from
re-reading prompts, and recommended the Qwen3.8-27B agent locks' settings (`std.state_tier`, checkpoints =
`max_seqs` + 1) at `max_seqs` 2 on the 16 and 24 GB cards and 4 on the RTX 5090. This milestone: (1) traces the no-tier
checkpoint loss the bench left open, (2) writes those locks for the RTX 5080, 4090, 3090 and 5090 with each card's
retention, MTP draft length and prefill step chosen by measurement, (3) profiles the decode slowdown with requests
waiting, and (4) documents the result. No version bump: the locks ship after 0.3.0.

## 1. The retention finding (step 1, done before this design)

**Symptom** (`v1-agent-bench.md` §4 follow-ups, `c8`): without a tier, 8 recurrent checkpoint units in VRAM with
`prompt_end,branch` resumed no conversation past its first turn in phase a (4 conversations taking turns): from main's
third request to the 32nd, every request hit only the 6,016-token system prompt, on the RTX 5090 and 5080 alike, while
the tier arm with the same policies resumed each at its previous prompt's end. Once main finished (3 conversations
left), the last six requests resumed normally.

**Cause: the VRAM payload pool evicted by its entries' recency, not the payloads'.** Without a tier, a publish into a
full checkpoint pool drops payloads with `PrefixIndex.evict_payloads`, which walked the resident entries in their LRU
order (`core/holon/core/prefix.py`, `evict_payloads`; the order `match` and `insert` keep for paged eviction). A
request's match moves every entry of its chain to the recent end, its own older checkpoints included, though only the
deepest is adopted. So after conversation A's turn, A's superseded checkpoints were "recent" while B's newest — B
being the conversation due next — was the least recent payload, and A's publish dropped it. B then hit only the shared
prefix and published twice (a `branch` checkpoint where its match ended, and its prompt end), which dropped C's newest
in turn: a stable loop in which every publish removes the next conversation's resume point. The tier never showed it:
its host level orders payloads by their own use (`std/holon_std/state_tier/tier.py`, `hit` and `_add`).

**Reproduced on the CPU.** A tiny Qwen3.5 hybrid, 4 conversations round-robin over a 256-token shared prefix: with 7
units the 4th conversation never resumed at the old order; ordered by use every conversation resumed every turn at 7
and 8 units. A replay of the bench's phase-a shape (the trace's request order and prompt growth, scaled by 1/4, 8
units, `max_seqs` 1; phase a is one sequential lane, so `max_seqs` does not change its publish order) gives the GPU's
failure at the old order — 15 of 34 returning requests resumed — and 34 of 34 with the fix; at 6 units, 9 of 34 (a
cliff, below).

**Fix (core, D1):** `PrefixIndex` stamps an entry when a payload of it is published (`attach`) or adopted
(`StateManager._adopt`), and `evict_payloads` drops the least recently stamped first. The test
(`core/tests/test_payloads.py::test_payload_eviction_follows_the_payloads_use_not_their_entries_matches`, the toy kind,
two cases) fails on the old order (B's newest evicted, its next turn hits 0) and, without the adoption stamp, on the
second case; it passes with the fix.

**What it costs to hold N conversations in VRAM.** Ordered by use, a conversation's newest checkpoint and the one it
resumed from both count as recent until the next publish, so round-robin over N conversations needs about 2N − 1
units, with a cliff below (the sweep above: 7 units resume all of 4, 6 units 9 of 34). A shared system prompt's
checkpoint is adopted by every conversation's first turn only, so under a long session it ages out like any other;
a conversation then still resumes at its own newest. The tier keeps the same order on the host, where units are
cheap. Kept simple (LRU by use, as the tier); a structural rule ("superseded by a deeper payload on the same chain")
needs a tree walk per publish and misreads the generated tails a trace of others' replies leaves under prompt ends.

## 2. Goal and acceptance

1. **Retention:** the fix above in core with its failing-before test; on the RTX 5090, the trace's VRAM-only arms
   (`h1c8`, `h4c8`: 8 units, `prompt_end,branch`, no tier) re-measured: every returning phase-a request resumes at its
   previous prompt's end (34 of 34 at `h1c8` and `h4c8`: phase a is one lane); phase b reported (5 conversations:
   `h4c8` misses some subagent turns, `h4c12` holds them, and main's final phase-b read misses at the measured sizes —
   8 and 12 units, below ≈ 34 — D2).
2. **Locks** for the RTX 5080, 4090, 3090 and 5090, written through `tune` / `propagate` (approval delegated as
   before), each with: its retention (§4 D2, D5), `max_seqs` 2 / 2 / 2 / 4, `recurrent.policy = prompt_end,branch`,
   the measured MTP k and prefill step; the tier's `step_cost` fitted by `tune --clock` where a tier is locked;
   run-identical over 3 runs; L2 in the reference form (D15a) passing both prompt sets; `holon_judge bounded
   --policies` passing at each new engine table (§5); `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no flag picks it,
   serves 33,792 tokens, MTP and xgrammar, swap 0.
3. **Agent bench at the final locks** (3 rounds, ABBA against `srec1` and Strata's fastest arm on the card): per round,
   the paired ratio wall(Holon lock) / wall(Strata's fastest); pass if the worst round's ratio ≤ 0.95, fail if the
   best round's > 0.95, else 3 more rounds and the median of 6 decides. On the RTX 5080, 4090 and 5090; the RTX 3090
   reported against the RTX 4090's Strata build on its desktop (one Strata arm, `srec1`). Each engine's completion
   totals and the ratio adjusted for them (Holon's wall less, per phase, Δcompletion / its aggregate decode rate:
   Σcompletion / Σ decode wall) are reported beside the raw ratio.
4. **Batch-1 speed** (the D11 protocol, `v1-qwen4-35b.md` §8, at each final lock against S-rec): no cell more than
   noise below the closing record (`v1-qwen4-35b.md` §12 and the README's Qwen4 rows): a cell regresses if its
   round-median range lies wholly below the earlier one's by more than 2%; on the RTX 3090, whose record is pooled
   medians, by the pooled median against the record's, the same 2%.
5. **Host RAM:** each lock's pinned total measured on its card (the README's Host RAM rows); the RTX 3090 lock starts
   in a 64 GB budget (a cgroup cap of the host's RAM to 64 GB on its desktop) with its tier at the lock's size and
   leaves ≥ 6 GiB available; **if the owner accepts D9, a RAM-short host keeps the spill path**: the RTX 5080's lock
   started in a budget below its pinned total serves through the spill entry (else the README names the flag).
6. **The decode slowdown with requests waiting** profiled to a cause; fixed outside core where it is there, else the
   core diff and its reasons sent to the owner before anything is applied (§4 D7).
7. **Propagation:** every other committed lock whose code pins move (D1 moves the `holon` pin of all of them) advances
   byte-identical, or through L2 if its trace moves; `scripts/ci/check_locks.py --release` passes on the branch.
8. **Docs:** the README's Qwen4 section, Host RAM rows, KV tiers section and limitations; this record; the agent
   bench's own-replies paragraph corrected (§4 D4).

## 3. What Holon has today (cited)

- Qwen4's state: paged `kv` / `idx` (QSA) and the MTP head's `mtp.kv` / `mtp.idx`, ≈ 16.2 KB per token over the
  four; four recurrent kinds published together at one position, `conv_state`, `ssm_state` (GDN, alignment 64, in-step
  grid 64, `std/holon_std/mixers/gdn/units.py`), `ple.history`, `ple.conv`
  (`plugins/holon_plugins/models/qwen4_exp/units.py`, alignment 64). One checkpoint = 64.68 MB over the four.
- The tier: `std.state_tier` (`std/holon_std/state_tier/tier.py`): `host.bytes` (default 8 GiB), `host.pages` (the
  pages' share, default 0.25; the payloads take the rest), write-through page stores, payloads stored at registration,
  LRU by use for both; `holon serve` fits the level to the RAM left (`host_left`) after the experts are pinned, down to
  the floor the loads in flight need; `attach` refuses staging below `max_seqs` + 1.
- Recurrent policies (`std/holon_std/state/recurrent/kind.py`): `prompt_end`, `branch`, `answer:<k>` (a tentative
  checkpoint where a *decode* row reaches an aligned position; needs a tier).
- **Under MTP every decode row is a verify row** (`n_logits` > 1), and `StateManager.step_ops` publishes no in-step
  checkpoint on one (`core/holon/core/state.py`, `step_ops`: `if n_logits > 1 or seq.inexact: continue`): `answer:1`
  publishes nothing on a drafting Qwen4 engine.
- The spill (`holon serve`'s memory-only fallback, `core/holon/core/cli.py`, `serve_history`): the lock + the spill
  hooks' plugin options; on an offload lock `std.moe`'s spill sets `moe.ram=fit`, whose `budget`
  (`std/holon_std/tiered/fit.py`) refuses beside a `tier` slot.
- The locks today (`plans/unsloth/Qwen4-35B-A3B-GGUF/…`): `max_seqs` 1, 33,792 tokens, MTP k = 3, prefix cache on with
  the default policy and units; `max_step_tokens` 4,096 on the RTX 5080, 4090 and 3090, 8,192 on the RTX 5090;
  `chunk_with_decode` 0.

## 4. Decisions

**D1 — payload eviction by use (core).** §1. Today → change: `evict_payloads` walked `self.entries` (LRU of matches);
it now sorts the entries holding payloads by `Entry.used`, stamped by `PrefixIndex.use` at `attach` and at
`_adopt`. +8 code lines, no ABI change (no hook or dataclass of `holon.api` changes), nothing model-specific; with a
tier the stamp is set and unused (the tier orders its own copies). A core change: reported to the owner with this
record (it is the bug fix step 1 asked for, at the layer the bug lives in).

**D2 — retention: the tier on every card.** On the offload cards the VRAM KV pool holds about one 33K context
(the bench: 527 cached blocks), so the tier's pages carry most of the re-read the bench saved (`h2` → `h2t`), and
VRAM-only checkpoints would take ≈ 65 MB a unit from the expert cache. On the RTX 5090 the VRAM pool holds every page
of the trace (≈ 319K tokens), so the tier's job there is checkpoints; VRAM-only checkpoints would need 2N − 1 units
for N conversations with a cliff below (§1), so a fixed unit count fails at the first agent with more subagents than
it was sized for (12 units: 6 conversations; at 7–10 every turn hits only the shared prompt — the `c8` symptom). The
tier degrades by recency instead, for ≈ 4 GiB of host RAM, and keeps one retention design across the Qwen4 locks. The
VRAM-only arms (`h1c8`, `h4c8`, `h4c12`) are measured for acceptance 1 and reported, not candidates. (Phase b also
shows a structural difference: main waits while its subagents publish ≈ 33 checkpoints, so main's own checkpoint ages
out of any VRAM pool that holds the subagents, and main's final read re-reads its ≈ 9.5K context; the tier keeps it.)

**D3 — `max_seqs` 2 on the RTX 5080, 4090 and 3090; 4 on the RTX 5090** (the bench's screening: with the tier, `h2t`
beat `h4t` by 8–9% on the 16 and 24 GB cards, and on the RTX 5090 `h4t` ≈ `h2t`, 92 against 94 s). The RTX 3090 is
confirmed by one screening round on its desktop (`h2t` against `h4t`).

**D4 — checkpoint policy `prompt_end,branch`; units `max_seqs` + 1 with the tier.** `answer:1` is dropped: it publishes
nothing on a drafting engine (§3), so it would be an inert setting in a lock. The bench's own-replies gain (`h1` 79 s,
`h1t` 51 s) came from the tier keeping every conversation's prompt-end checkpoint: an agent's next turn resends its
previous prompt, the reply and the new message, so resuming at the prompt end re-reads only the reply and the new
turn. `v1-agent-bench.md` attributes it to `answer:1`; corrected there. A checkpoint at a verify row's accepted end is
the lever for replies longer than a turn's new tokens: deferred (core, `step_ops`).

**D5 — the tier's size: `state_tier.host.bytes = 8GiB` (the default) with `state_tier.host.pages = 0.5` on the
offload cards; `4GiB` at the default share (0.25) on the RTX 5090** (a host with less RAM free gets what is left,
down to the floor). Two constraints set the split. (i) A checkpoint is resumable only while its chain's pages are
held: when the tier drops a page block, the entry and its subtree go, payloads included (`core/holon/core/prefix.py`,
`poll`), and `match` stops at the first missing block — so payload room beyond what the pages cover is dead on the
offload cards, whose pages live on the host. (ii) The tier keeps the most recent payloads, so what a checkpoint must
survive is counted in publishes, not conversations: the canonical agent pattern is main waiting while its subagents
take turns, each turn one 65 MB checkpoint and only 24–40 MB of new pages (the bench's trace stored 6.7 GB of
checkpoints against 3.3 GB of pages), and main's checkpoint must outlive every sub turn of its wait (phase b: 34
publishes). At 0.5, 4 GiB of pages hold ≈ 265K tokens (7.8 contexts of 33,792) and 4 GiB of payloads 66 checkpoints
(two waits of 32 sub turns); at 0.75 the payloads (33) fall one short of phase b and main re-reads its ≈ 9.5K
context; at 0.25 the pages (132K tokens, 4 contexts) bound how many conversations can resume at all. Screened on the
trace by re-read and one deciding request (deterministic), not wall: `h2t16`, `h2t8` (0.25), `h2t8p50`, `h2t8p75`;
predicted: main's final phase-b read resumes at its dispatch prompt's end at 0.25, 0.5 and 16 GiB and hits 0 (or the
system prompt only) at 0.75; the trace's re-read equal otherwise (its 12,780 page units fit 0.5's 16,604). The RTX
5090's pages stay in VRAM, so its tier holds payloads: 4 GiB × 0.75 = 49 checkpoints, more than a phase's 45, at the default
admission (`publish`). Its 1 GiB of write-through pages (the most recent ≈ 66K tokens, which VRAM holds too) is
near-inert at this size; `host.admit = evict` would save its stores (≈ 0.2% of the link) but leave a full VRAM pool
no pure frees for a promotion (`core/holon/core/prefix.py`, `evict(pure=True)`; `v1-kv-tiers.md` D5, D7) — not taken:
one admission mode across the Qwen4 locks. Why not 16 GiB
as the 27B locks: the RTX 3090's 64 GB host has ≈ 21 GiB available beside today's lock; 8 GiB leaves ≈ 13. Deferred: the
plugin deriving the split, so the next model needs no lock constant; its rule must count a wait's publishes (the
fan-out's sub turns) as well as the pages' coverage — open (it would move the 27B tier locks).

**D6 — MTP k per card, measured (2 against 3).** Two Holon arms of the same lock but k, both with the lock's own MTP
head (not the D11 sidecar rows, which force k = 3), on single-request decode (`bench/offload_ctx.py`, 1K / 4K / 32K,
≥ 8 spans, the completion length fixed, 3 ABBA rounds) plus the agent trace (the screening round). Rule, per context:
k = 2 wins a context if its worst round's median ≥ 0.99 × k = 3's and its pooled median > 1.02 × k = 3's; k = 2 is
taken if it wins at least one context and loses none (worst round < 0.99), and on the trace its per-phase decode
tok/s is not more than 2% below k = 3's (decode rate, not wall: k changes the completions by up to 3%); otherwise k
stays 3. **Predicted:** k = 2 on the RTX 5090 (the bench's phase-a +5%), k = 3 on
the RTX 5080 and 3090 (an offload pass's cost is mostly its expert misses, which a shorter draft does not cut
proportionally), a toss-up on the RTX 4090 (keep 3 unless it wins).

**D7 — the decode slowdown with requests waiting: a length-limited reply's end waits for the next prefill.**
Measured (step 2, an RTX A5000, the RTX 3090's lock's flags under `--no-lock`, `max_seqs` 1, three long requests
waiting): a reply that ends at its `max_tokens` reaches the client with its last chunk 0.73–0.74 s after the one
before (0.017 s with nothing waiting); a reply that ends at EOS shows no such gap; every other gap is unchanged (median
0.016 s). Cause (`Engine.step`, `core/holon/core/engine.py`; verify rows overlap like decode rows, the bench's
`spec_verify_steps_overlapped` ≈ 99.6%): a request at its length limit counting the tokens in flight is not scheduled
again (`core/holon/core/sched.py`, `_ready`); when it holds the only free slot, nothing is scheduled before the
in-flight step commits, so `step` commits it — finishing the reply —, schedules again, admits a waiting prompt and
launches its prefill before returning the commit's tokens. An eager prefill step's launch returns only near the
step's end (the gap is one prefill step at the card's rate: the bench's raw rows give +392 ms on the RTX 5090, +215 on
the 4090, +337 on the 5080), so the reply ends one prefill step late. An EOS finish is committed in a call that
launched a verify step; the prefill launches on the next call (also replayed on the CPU by the panel). The same holds
on the constrained path (a step with a grammar row commits before scheduling), for EOS and length alike.
**Who pays:** a deployment at `max_seqs` 1 with a queue — today's Qwen4, Flash-Next and GLM locks — for every reply
that ends at its `max_tokens` (the agent bench's, by design: the `h1` arms' phase-b replies carry +188 to +245 ms
each) and every constrained reply, EOS included (a JSON `response_format` reply on the A5000: last gap 0.68 s with
requests waiting, 0.016–0.028 s alone, §9); requests are constrained under a named or `required` `tool_choice`, a
`response_format`, any `strict` tool, or `parallel_tool_calls: false`
(`plugins/holon_plugins/frontends/http/pipeline.py`). At `max_seqs` ≥ 2 — the new locks — the other slot's rows are
schedulable before the commit, so a length finish ships in time (the bench's `h2t` / `h4t` arms: no per-reply delay,
−69 to −226 ms); systematically, only a constrained finish whose freed slot admits a prefill still waits;
incidentally, a reply whose last step is in flight when another request's prefill chunk launches waits one chunk,
like any mid-reply row (`w512`'s case; fix (a) does not reach it). The GPU's throughput is
unchanged.

  - **Fix (a), core, 4 lines** (`core/holon/core/engine.py`, `step`, `local/…/d7a.diff`): after each of the two
    commits that run before scheduling, return at once if a request finished (`if any(d.finish_reason for d in
    deltas): return deltas`); the next call schedules and launches. The device idles one host loop pass (≈ 1 ms) on
    those paths only; overlap is unchanged elsewhere (an unconditional return would cost a pass on every
    constrained step). Measured like for like on the A5000: the length finish's last gap 0.73 → 0.005–0.017 s, the
    reply's span 5.86 → 5.19 s, outputs unchanged. A test (toy engine: the call that returns a finished request's
    delta launches no step for the waiting one) comes with it if applied.
  - **Its cost:** the snapshot records one entry per `step()` call, empty ones included, to pin the schedule
    (`judge/holon_judge/snapshot.py`), so every lock whose trace queues a request behind a full slot set where a
    length finish frees it (every `max_seqs` 1 lock, drafting or not — the Qwen4, Flash-Next, GLM and Qwen3-30B-A3B
    RTX 5080 locks — and the new ones) gains an empty step and its trace moves (first reported as "deltas differ" at
    the first shifted step); they advance through L2 (reference form), not byte-identical. The judge alternative —
    compare non-empty steps only — keeps them identical but gives up the empty steps' pinning of the schedule.
  - **Not fixable outside core:** the delay is the order of `step`'s commit and launch; no plugin sees the commit's
    tokens before `step` returns.
  - **`chunk_with_decode` is a different lever:** at `max_seqs` ≥ 2 it bounds how long running rows wait behind a
    prefill in mid-reply (prefill capped at C alternating with their verify rows); it does not remove the end-of-reply
    gap. Screened as `w512` against 0 at the card's `max_seqs`; taken only if ≥ 3% faster on the screen and confirmed
    over 3 rounds (mixed steps move the trace: L2 at the lock).
  - **Sent to the owner as a diff, not applied; recommended: defer.** The new locks run at `max_seqs` ≥ 2, where only
    constrained finishes take the path; the fix's measured gain is at `max_seqs` 1 (§9's probe, like for like), and
    it moves every `max_seqs` 1 lock's trace. The screening's `n` / `d` arms (the worktree's code without and with the
    diff, `--no-lock` with the lock's flags) at the new locks' `max_seqs` are predicted null on wall and decode
    (within the screen's noise). The README states the cost for `max_seqs` 1 and constrained replies.

**D8 — the prefill step size: kept unless the trace says otherwise.** Screened at 2,048 against the lock's (4,096;
8,192 on the RTX 5090), one round each, 3 rounds only if within 3%. **Predicted:** the current step sizes stay (a
smaller step loses cold prefill throughput: the bench's `h1k` at 1,024 lost 5–17%, and the batch-1 prefill cells
would fail acceptance 4).

**D9 — the spill keeps working beside the tier (core diff, to the owner).** Found by the panel and shown on an RTX
A5000 (the RTX 3090's lock with the tier, a 20 GiB host budget): the lock's start fails for memory, both spill entries
fail with `ValueError: moe.ram=fit … the state tier would take too`, and the defaults run out of VRAM: the server does
not start where today's lock spills and serves. Fix: `serve_history`'s spill entry drops the state tier
(`{"plugin_options": spill, "slots": {"tier": ""}}`): on a host short of RAM for the experts, host RAM goes to them;
the engine then keeps `max_seqs` + 1 checkpoint units in VRAM (D1 orders them: 3 units hold 2 conversations, so a
4-conversation agent on such a host re-reads about as today's lock does; the README's row says so). One line; the
test extends `core/tests/test_auto_config.py`'s spill history case with a tier slot (fails on today's code, passes
with the line; diff and test ready, not applied). Limits, stated: it drops the tier from every spill entry, including
one with no conflict (Qwen4's PLE-only spill on the RTX 5090); a tier lock keeping tentative payloads (`answer:<k>`)
would fail its spill entry (`engine.py` refuses `keep_tentative` without a tier; the supervisor then falls back to
defaults) — a precondition stated in the test's docstring; no such lock has a spill.
Alternatives: `fit` sizing beside a tier (std; it would need the tier's claim before the tier attaches, which it does
after the experts are pinned, and would split scarce RAM in favour of a cache over the experts); a spill hook ABI
returning slots (a bigger seam for the same effect); a lock without the tier (loses D2); a documented `--slots tier=`
alone (the server fails before the user reads it). Checked on the A5000: the 20 GiB start of exactly D9's spill entry
(the lock's settings with the tier's options but no tier slot) — §9. **Sent to the owner with D7's diff**; if refused,
the offload locks keep the tier and the README states that a host short of RAM serves with `--slots tier=`.

**D10 — the 3090's desktop:** every 3090 run on the desktop of the earlier 3090 rounds (its traces differ by
desktop, `v1-qwen4-35b.md` §12).

## 5. Numerics and judge (predicted verdicts, fixed now)

| Check | Where | Predicted |
|---|---|---|
| D1 on the CPU suite and the GPU suite | `core/tests/test_payloads.py`, the hybrid engine tests | pass; the new test fails on the old order (shown) |
| Snapshot traces of every lock after D1 | each class's propagation round | byte-identical (the Qwen4 RTX 5090 and 5080 locks advanced so): the trace (64 requests) has one prefix hit, published by the request just before it; no lock's pool sees an eviction choice between that payload and a less recently used one |
| The new Qwen4 locks | `tune --clock` (tier locks) then `propagate --approve` per card | the trace moves (new engine settings): L2 in the reference form passes both sets within the earlier locks' margins (v1-qwen3_5 top-1 ≈ 91.4%, v1-long ≈ 86.4–86.6%); run-identical ×3 |
| `bounded --policies` | an RTX A5000 at the RTX 3090's and 4090's new tables (offload, k as locked, `max_seqs` 2) with `state_tier.host.bytes` shrunk to force evictions; the RTX 5090's resident table at `max_seqs` 4 on the RTX 5090 (it does not fit 24 GB resident) | pass, as the bench's run (top-1 within the prefix-off floor, KL p50/p99 within its bounds); the RTX 5080's table shares the 4090's numerics but its sm_120 kernels: run on the RTX 5080 if its k or step differs |
| k = 2 | same numerics as k = 3 under greedy verify | the snapshot trace moves (a verify width changes which positions are computed together); L2 passes |

## 6. Memory fit

- **VRAM.** The tier adds staging units (`max_seqs` + 1 = 3 checkpoints, 0.19 GB) and per-sequence state for the
  second sequence on the offload cards; the expert cache shrinks by what the state takes (the lock's tune logs it).
  The RTX 5090: 5 staging units (0.32 GB) and four sequences' state leave its KV pool ≈ 319K tokens.
- **Host RAM** (the drop from idle; the bench's at 16 GiB, predicted at 8 GiB: +8.0 GiB over today's lock):

| card | lock today | with the 16 GiB tier (bench) | predicted at the new lock |
|---|---|---|---|
| RTX 5080 | 35.9 | 52.1 | ≈ 44 |
| RTX 4090 | 35.7 | 51.8 | ≈ 44 |
| RTX 3090 (64 GB host) | ≈ 36 (21.4 GiB left) | not measured | ≈ 44 (≈ 13 GiB left) |
| RTX 5090 | 15.0 | 31.0 | ≈ 19 (4 GiB) |

## 7. Steps

| step | work | checks | GPU-h (est.) |
|---|---|---|---|
| 1 | the retention fix (D1) and its test; the CPU sims | `core/tests/test_payloads.py`; the hybrid engine tests | 0 (done) |
| 2 | D7's probe on an RTX A5000 (the RTX 3090's lock, borrowed), with and without the diff; D9's RAM-short start | the last gap; the start's history | local (done) |
| 3 | per card, the Qwen4 lock propagated at D1 (byte-identical), then the screening round: retention arms (RTX 5090: `h4t16`, `h4t8`, `h4t4`, report-only `h4c8`, `h4c12`, `h1c8`; offload cards: `h2t16`, `h2t8`, `h2t8p50`, `h2t8p75`; RTX 3090 also `h4t8p50`), `k2`, `s2` (2,048 step), `w512`, D7's `n` / `d` pair, decided by re-read and tier counters (retention) and decode rates (k, step) | acceptance 1; D2, D3, D5–D8 | 4 × 1 |
| 4 | per card, D6's D11 rounds (k = 2 against 3 with the lock's head) where the screen leaves k open; the trace's 3 rounds for the finalists | D6, D8 | 4 × 1.5 |
| 5 | the owner's ruling on D7 (a) and D9 | — | — |
| 6 | per card, the lock: `tune --clock` (step cost) for tier locks, `propagate --approve --reference …` (L2), `--snapshot-runs 3`; `holon serve` with no flag; host RAM; the RTX 3090 in a 64 GB cgroup; the RTX 5080 below its pinned total (spill) | acceptance 2, 5 | 4 × 0.75 |
| 7 | per card: D11 at the final lock against S-rec (3 rounds), the agent bench at the final lock (3 rounds against `srec1` and Strata's fastest) | acceptance 3, 4 | 4 × 1.5 |
| 8 | per class, the propagation round of every other lock (D1, and D7 if applied) | acceptance 7 | 4 × 0.75 |
| 9 | `bounded --policies` per new engine table | §5 | local (+1) |
| 10 | docs; the panel's code review; the full suite sharded, CPU suite, `run_all.sh`, `check_commit_messages.py`, `check_locks.py --release` | acceptance 8 | local |

Total ≈ 25–30 cluster GPU-hours (under the owner's 40).

## 8. Risks and deferred

- **The tier's clock on Qwen4.** The bench ran the tier's default `step_cost`; a tuned one changes when gated loads
  run, not what they load. If the tuned clock gates more on the offload cards, the trace's wall may move a few %:
  measured at step 7.
- **D7 and D9 sit in core.** If the owner declines D7 (a), the locks ship without it and the README states the cost
  (a reply's end one prefill step late while requests wait). If D9 is declined, the README names the flag.
- **The RTX 3090 desktop** may be busy; its lock waits for it (D10).
- **Deferred:** a checkpoint at a verify row's accepted end (D4); the single-stream decode gap's other two levers (a
  lookup drafter for agent text, the verify pass's kernel time); an adaptive draft length.

## 9. Record

**Step 2 (RTX A5000).** D7's probe (the RTX 3090 lock's flags under `--no-lock`, `max_seqs` 1; one reply alone, then
with three long requests sent 0.3 s after it; 2 trials each; last-chunk gap, span):

| reply ends at | alone | queued, today | queued, with (a) |
|---|---|---|---|
| `max_tokens` (800) | 0.017 s, 4.14–4.19 s | 0.728–0.743 s, 5.86–5.91 s | 0.005–0.017 s, 5.19–5.21 s |
| EOS | 0.017 s | 0.017 s | — |
| EOS, JSON `response_format` (constrained) | 0.016–0.028 s | 0.678–0.687 s | — |

D9: the RTX 3090 lock with the tier and a 20 GiB host budget: the lock's start fails for memory, both spill entries
fail with `fit`'s refusal, the defaults run out of VRAM — no server. The same start without the tier slot (the
tier's options kept, D9's spill entry): the lock fails for memory, the spill entry serves.

**Locks propagated at D1** (`holon_tools propagate`, 3 runs): the Qwen4 RTX 5090 and 5080 locks advance byte-identical
(5.lock each).

## 10. Review log

**Rev 1 → rev 2.**
- A (correctness): `answer:1` is inert under MTP (`step_ops` skips verify rows), so D2's reason was false → D2, D4
  rewritten, the bench's attribution corrected; D7's path is narrower than stated and its fix moves snapshot traces →
  D7 rewritten from the probe, with the trace cost; 2N − 1 cliff → §1, acceptance 1; the GPU shape reproduced on the
  CPU (cited in §1); the test now pins the adoption stamp (second case); D5's page count included pages VRAM holds →
  D5 recomputed per card; acceptance 1's scope (phase a) stated.
- B (generality): the spill refuses beside a tier, so tier-bearing offload locks lose the RAM-short path → shown on an
  A5000, D9, acceptance 5; `host.pages` 0.5 was unmeasured → D5's sizing argument and screen; D1 is core → reported;
  D7 (a)'s layer confirmed; VRAM-only rounds trimmed to the RTX 5090; `bounded` only at tables with differing
  numerics (§5).
- C (performance, numerics): same `answer:1` finding; a shared prompt's checkpoint ages out under LRU by use →
  stated in §1 (kept: a conversation resumes at its own newest); phase b at `max_seqs` 4 needs ≈ 10 units → `h4c12`;
  D11's MTP rows force k = 3 → D6 uses the lock's head and a per-context rule; acceptance 3 and 4's statistics
  defined; the RTX 5090's pages stay in VRAM → D2, D5; the RAM prediction is exact (+8.0 GiB); `bounded` shrinks the
  tier to force evictions.

**Rev 2 → rev 3.**
- A: D7's mechanism was misstated — verify rows overlap; the path is a request at its length limit holding the only
  slot, so EOS finishes do not take it → re-measured like for like with the finish reasons (length only; EOS no gap),
  D7 rewritten, its cost restated (every `max_seqs` 1 lock, not drafting ones; the judge alternative's loss named);
  the diff missed the constrained path → covered (4 lines); §1's replay was at `max_seqs` 1 and phase a is one lane →
  acceptance 1 predicts 34/34 at `h4c8`; D9's `answer:<k>` precondition stated; acceptance 5's spill clause made
  conditional on the owner's ruling.
- B: D2's VRAM-only 5090 rule could not see the cliff past the trace's 4 conversations → the tier on every card, the
  VRAM-only arms report-only; D9's limits stated, its spill entry started on the A5000 (§9); D5's structural reason
  (a payload needs its pages) added, the split's derivation deferred; `w512` scoped to `max_seqs` ≥ 2 and mid-reply.
- C: D5's 0.75 left phase b one checkpoint short (the tier keeps the most recent payloads; a wait's sub turns count)
  → 0.5, screened on re-read and the tier's counters; D2's re-read clause contradicted its prediction → resolved by
  the tier on every card; §6's pool numbers corrected; the k guard is decode rate within 2%; `w512` has a rule; D7's
  gain measured per reply with `n` checked against the lock arm; D9's 3-unit spill retention stated for the README;
  acceptance 3 reports completion-adjusted ratios.

**Rev 3 → rev 4.**
- A: "misses at any VRAM size" → at the measured sizes (below ≈ 34 units). Otherwise clean.
- B: constrained requests also come from `strict` tools and `parallel_tool_calls: false` → "who pays" lists them,
  measured (a constrained EOS reply on the A5000: 0.68 s); the deferred split rule must count a wait's publishes.
- C: at `max_seqs` ≥ 2 the path disappears for length finishes (the bench's `h2t` / `h4t` arms show no per-reply delay)
  → "who pays" is `max_seqs` 1 with a queue plus constrained replies, the `n` / `d` arms predicted null, the
  recommendation (defer) restated on that; D5 decided on re-read and main's final phase-b read, not on eviction
  counters (they count dead copies of earlier phases); the RTX 5090 tier with `host.admit = evict`; acceptance 3's
  adjustment subtracts Δcompletion / decode rate.

**Rev 4 → rev 5.** A, B: `host.admit = evict` on the RTX 5090 removes the pure frees a promotion needs past VRAM's
capacity → the default `publish` kept, the trade-off stated in D5 (which also settles C's point that no check takes
the evict path); D7's "who pays" at `max_seqs` ≥ 2 made exact (incidental waits behind a prefill chunk, `w512`'s
case). C: acceptance 3's adjustment uses each phase's aggregate decode rate; the 5090's pages described as near-inert.
Nothing remaining (A, B, C).
