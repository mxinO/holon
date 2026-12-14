# v1 — an agent with subagents on consumer cards: Holon and Strata

Status: **measured** (2026-12-10; no feature built). Evidence: `docs/dev/evidence/agent_bench_qwen4_rtx-{5080,4090,5090}_2026-12-10.json`
(arms' flags, clock screens, the screening round, the core rounds, per round and phase; on the RTX 5090 the own-replies
run and the queue probe) and `agent_bench_bounded_policies_qwen4_rtx-a5000_2026-12-10.json`.

**Question.** How do Holon and Strata serve one agent that runs several subagents (a main conversation, 2–4 subagent
conversations, short side requests) on one consumer card, with Qwen4-35B-A3B UD-Q4_K_XL? Where Holon loses, why
(prompts re-read after eviction, decode speed with more sequences, the smaller expert cache), and what would the
existing host-RAM tier (`std.state_tier`, `docs/dev/v1-kv-tiers.md`) or another `max_seqs` default gain on Qwen4's
locks?

**Engines.** Holon at this branch's base (`main`, the Qwen4 locks of `docs/dev/v1-qwen4-35b.md` §12: offload on the RTX
5080, 4090 and 3090, resident on the RTX 5090; `max_seqs` 1, 33,792 tokens, the in-file MTP head at k = 3, prefix
cache on with `recurrent.policy = prompt_end`). Strata `209be8e61` (MIT) through its own OpenAI server
(`terminal/serve/server.py`), its engine built per card class as in `docs/dev/v1-qwen4-35b.md` §12 (N0), the same
preparation (trunk view, pack, uniform profile, the BF16-route MTP runtime its setup uses).

## 1. Workload (`bench/agent_bench.py trace`, seed 0)

Natural text only: tool results, reports and the history's assistant replies are spans of the judge's prompt sets
(`judge/prompts/v1-long.jsonl`, `v1.jsonl`: wiki articles, news, chat answers, code), chat markup removed, cut to exact
token counts with Qwen4's tokenizer; a conversation never reads a paragraph twice (no verbatim repeats inside one
context). Three phases, each with its own ≈ 6,000-token system prompt (agent instructions, eleven tool definitions as
JSON, project notes) shared by the phase's conversations:

| Phase | Shape | Requests | Final contexts (tokens) |
|---|---|---|---|
| (a) `alternate` | main (8 turns) and 3 subagents (10 turns each) take turns one request at a time: main, sub 1, sub 2, sub 3, main, … | 38 | ≈ 20.8–21.8K each |
| (b) `concurrent` | main dispatches; 4 subagents run 8 turns each at once (closed loops, 0.1–0.5 s tool latency between turns); main reads the reports | 34 | subagents ≈ 18.3–19.6K, main ≈ 9.5K |
| (c) `side` | main (12 turns) alternates with a side request after each turn: a title (≤ 32 tokens) or a two-sentence summary (≤ 96 tokens) over a 600–1,500-token excerpt, with its own short system prompt (no shared prefix) | 24 | main ≈ 28.6K |

Each turn appends a tool result (900–2,500 tokens by phase) and asks for a long answer in the model's own words ("…
at least 500 words"); it generates at most `max_tokens` drawn in 100–500, so nearly every reply is cut at its length on
both engines. The history carries the trace's own assistant reply of that length, not the engine's: both engines read
identical prompts, and a prompt cache can reuse a conversation up to its previous prompt's end, never the generated
reply (a small `--own-replies` run, where the history carries the engine's own reply, checks what that changes).
Greedy, `seed` 1, thinking off (`chat_template_kwargs.enable_thinking = false`) on both. Every server process first
runs an untimed warm-up: an ≈ 8K-token prompt, a follow-up that can hit its prefix, then two requests at once; an error
there voids the arm's round.

Each output is checked for copying and loops (`report --trace`): the share of its word 8-grams found in its prompt, and
its distinct word 4-grams (a loop below 0.5), so a speed is never read off copied or degenerate text.

**The long trace** (added for `docs/dev/v1-long-context.md` D13b; opt-in, the trace above unchanged byte for byte):
`trace --long` writes a separate trace whose one phase, `long`, is a main agent reading this repository's Python files
at the public commit a748c69c (`--commit`; `git show` in a clone that has it) as line-numbered `read_file` results,
4–8K tokens a turn, until its prompt passes 180K tokens; two side requests (title, summary) after every 10th main turn;
once its prompt passes 150K, one subagent on the phase's system prompt reads other files to ≈ 30K and the main
conversation's next turn reads its report. Replies are capped at 128–256 tokens, so the phase is prefill- and
prefix-bound. Seed 0, Qwen4's tokenizer: 37 requests, main 28 turns to 186,213 prompt tokens (rendered), subagent 5
turns to 35,575, four side requests of 1.1–1.4K. `run` and `report` take it as they take the trace above. `report`
gives per phase the TTFT sum and decode by round and the **prefix hit**: Σ cached / Σ the previous prompt of each
request's conversation (what a prompt cache can serve), over every request after a conversation's first.

    python bench/agent_bench.py trace --long --tokenizer <tokenizer.json> --out long.json
    python bench/agent_bench.py run --trace long.json --arms arms.json --out <dir> --rounds 3 --gpu 0
    python bench/agent_bench.py report <dir> --trace long.json --json summary.json

## 2. Arms

| Arm | Engine | Settings |
|---|---|---|
| `h1` | Holon | `holon serve` at the card's lock (`max_seqs` 1) |
| `h2`, `h4` | Holon | the lock with `--max-seqs 2` / `4` (the expert cache shrinks to fit the sequences' state); refused starts recorded |
| `h1c` (scratch) | Holon | the lock + `recurrent.checkpoints=4`, `recurrent.policy=prompt_end,branch`: checkpoints at the shared system prompt's end, no host tier |
| `h1t`, `h2t`, `h4t` (scratch) | Holon | the lock (`--max-seqs` 1 / 2 / 4) + the 27B tier lock's host tier: `--slots tier=std.state_tier`, `state_tier.host.bytes=16GiB`, `recurrent.checkpoints` = `max_seqs` + 1, `recurrent.policy=prompt_end,branch,answer:1`, the tier's default `step_cost` (flags only; never committed) |
| `srec1` | Strata | S-rec: setup's recommended command (`--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --mtp <BF16 route> --spec 3 --spec-min-p 0.5`, `--max-context 33792`), one slot. This is `docs/dev/v1-qwen4-35b.md` §8's S-setup drafting (MTP with min-p, its draft vocabulary, the lookup drafter on), not the MTP-matched arm. Its server sizes conversation parking from the host's RAM by default |
| `sreca` | Strata | S-rec + parking sized for agents as its docs measured it (`--conversation-cache-slots 16 --conversation-cache-mib 16384 --prompt-cache 12`, DETAILS.md "History"); dropped if `srec1` never evicts |
| `srec2`, `srec4` | Strata | S-rec + `--parallel 2` / `4` (batch slots) |
| `srec2m`, `srec4m` | Strata | the same + `--batch-mtp` (one MTP proposal per slot) |
| `sgpu*` | Strata | each S-rec arm + `--pcie-frac 1`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_ADAPT_FETCH=0`: no CPU expert compute (Holon's rule), checked once per card with `STRATA_DECODE_TIMING=1` ("CPU experts 0") |

Deliberate departures from Strata's setup in its server config: `answer_room: false` (no effect with thinking off) and
`repeat_stop_tokens: 0` (both engines stop only at `max_tokens` or the end of the turn).

## 3. Protocol

- Cards: an RTX 5080, an RTX 4090 (else a 3090) and an RTX 5090; one desktop per card for every arm, clock-screened
  before and after (`bench/clock_check.py` at the lock).
- `bench/agent_bench.py run`: every arm a fresh server process per round, the whole trace (warm-up, a, b, c) per
  process; arms in comparison pairs (each Holon arm next to the Strata arms it is read against), in order on even
  rounds and reversed on odd ones (ABBA). One screening round of every arm, then 3 rounds of the core arms.
- Client timing, streamed: TTFT = first content chunk − send, per phase; decode tok/s per arm = Σ (completion − 1) /
  Σ (last − first content chunk) over replies of at least 64 tokens, by phase; wall per phase and total; re-read
  tokens = Σ (prompt − cached) from each engine's `usage.prompt_tokens_details.cached_tokens`, cross-checked against
  each engine's `/metrics`, fetched after every phase. Errors: failed requests and any finish other than `stop` or
  `length`.
- Sampled each second: VRAM (nvidia-smi), the server process tree's RSS and the host's MemAvailable; host RAM is
  reported as the drop in MemAvailable from the idle baseline (RSS misses pinned memory). Between arms the driver
  waits until the card and the host are back at their baseline. Startup time and refused starts are recorded.
- Comparisons per round (same desktop, adjacent processes), reported as the round medians' range and the pooled
  median; no pass bar (a measurement, not a gate).
- Core arms, chosen from the screening round on each card: `h1`, `h1c`, `h1t`, the faster tier arm with more sequences
  (`h2t` on the 16 and 24 GB cards, `h4t` on the RTX 5090), `h4`, `srec1`, `sgpu1`, `srec4` and `sgpu4` (Strata's
  fastest arm in phase b), plus `h1k` (the lock with `--max-step-tokens 1024`: other chunk boundaries, every request
  cold), the numerics floor for the output check below.
- Correctness of restored state. Greedy outputs drift with numerics alone, so each arm's outputs are compared with
  `h1`'s for the same request (`report --ref h1`: the common word prefix, and the share of identical outputs), split
  by whether the request hit the cache; a wrong restore diverges within a few words *beyond* the floor. Separately,
  `holon_judge bounded --policies` (16 sessions plus 8 late ones, `branch` and `answer:1` with the tier against a
  prefix-off baseline, teacher-forced agreement and KL) on Qwen4 at the RTX 3090 lock's engine table with `max_seqs` 4
  on an RTX A5000.

## 4. Results

Every desktop held its clocks (screens before and after each block of runs: SM p10/p50 2745/2752–2760 MHz on the RTX
5080, 2685/2685–2700 on the RTX 4090, 2797–2820/2812–2835 on the RTX 5090, no thermal or hardware slowdown; the RTX
5090 at its power cap in 9–13% of samples). No request failed, no arm refused to start, and every output finished at
`stop` or `length`. Copying and loops are alike on both engines: a mean of 3–11% of an output's word 8-grams appear in
its prompt, and 0–4 of an arm's 96 outputs per round loop.

Core rounds, 3 per card, ABBA. TTFT p50 / p90 in seconds per phase (a · b · c); wall = the whole trace (96 timed
requests), the median and the rounds' range; decode = tok/s per stream over replies of ≥ 64 tokens, phase a · phase b
(in phase b an arm with more sequences decodes several streams at once); re-read = prompt tokens computed per run (of
1,183K sent); VRAM peak and the host's RAM drop in GiB.

**RTX 5080 (16 GB; Holon offloads experts)**

| arm | TTFT p50/p90 s, a · b · c | wall s | decode, a · b | re-read | VRAM | RAM |
|---|---|---|---|---|---|---|
| `h1` | 1.77/2.60 · 9.72/12.96 · 0.58/2.98 | 294 (293–294) | 205 · 171 | 1,183K | 15.0 | 35.9 |
| `h1c` | 1.16/1.84 · 7.15/9.54 · 0.29/0.39 | 225 (223–226) | 202 · 174 | 587K | 15.0 | 35.8 |
| `h1t` | 0.32/0.36 · 4.95/5.85 · 0.29/0.39 | 172 (172–172) | 207 · 186 | 178K | 15.0 | 52.1 |
| `h2t` | 0.33/0.36 · 2.61/3.46 · 0.30/0.40 | **160** (160–161) | 204 · 134 | 182K | 15.0 | 52.1 |
| `h4` | 1.78/2.63 · 1.72/7.76 · 0.31/0.39 | 251 (251–253) | 197 · 54 | 883K | 15.0 | 36.1 |
| `srec1` | 0.53/0.86 · 5.82/6.84 · 0.44/0.52 | 177 (176–181) | 245 · 240 | 211K | 15.0 | 38.1 |
| `sgpu1` | 0.48/0.83 · 6.23/7.32 · 0.40/0.46 | 192 (191–192) | 205 · 206 | 211K | 15.0 | 37.9 |
| `srec4` | 0.51/0.88 · 0.43/1.47 · 0.43/0.49 | 185 (181–186) | 206 · 58 | 218K | 15.0 | 37.9 |
| `sgpu4` | 0.51/0.88 · 0.43/1.48 · 0.43/0.50 | 201 (198–202) | 188 · 51 | 218K | 15.0 | 38.0 |

**RTX 4090 (24 GB; Holon offloads experts)**

| arm | TTFT p50/p90 s, a · b · c | wall s | decode, a · b | re-read | VRAM | RAM |
|---|---|---|---|---|---|---|
| `h1` | 1.40/2.00 · 8.45/10.99 · 0.47/2.28 | 256 (255–256) | 210 · 185 | 1,183K | 21.8 | 35.7 |
| `h1c` | 0.87/1.43 · 6.06/8.47 · 0.26/0.34 | 204 (203–204) | 212 · 184 | 587K | 21.8 | 35.7 |
| `h1t` | 0.29/0.33 · 4.37/5.30 · 0.26/0.35 | 161 (161–161) | 212 · 197 | 178K | 21.8 | 51.8 |
| `h2t` | 0.31/0.34 · 2.23/3.16 · 0.27/0.35 | **150** (150–152) | 211 · 149 | 182K | 21.8 | 51.7 |
| `h4` | 1.41/2.02 · 1.45/5.89 · 0.29/0.35 | 218 (213–219) | 208 · 66 | 869K | 21.7 | 35.8 |
| `srec1` | 0.54/0.92 · 5.31/6.36 · 0.43/0.51 | 170 (168–171) | 259 · 270 | 211K | 21.6 | 37.6 |
| `sgpu1` | 0.55/0.84 · 5.74/6.56 · 0.43/0.52 | 176 (175–176) | 241 · 243 | 211K | 21.6 | 37.7 |
| `srec4` | 0.62/0.86 · 0.50/1.34 · 0.49/0.59 | 170 (167–171) | 242 · 70 | 218K | 21.7 | 37.6 |
| `sgpu4` | 0.62/0.86 · 0.51/1.38 · 0.49/0.60 | 176 (175–176) | 226 · 65 | 218K | 21.7 | 37.6 |

**RTX 5090 (32 GB; Holon's experts resident)**

| arm | TTFT p50/p90 s, a · b · c | wall s | decode, a · b | re-read | VRAM | RAM |
|---|---|---|---|---|---|---|
| `h1` | 0.92/1.35 · 5.00/6.55 · 0.31/1.64 | 165 (165–165) | 356 · 246 | 1,183K | 30.5 | 15.0 |
| `h1c` | 0.58/1.01 · 3.65/4.82 · 0.15/0.22 | 129 (129–131) | 357 · 269 | 587K | 30.6 | 14.9 |
| `h1t` | 0.16/0.20 · 2.65/3.27 · 0.14/0.22 | 104 (103–104) | 351 · 336 | 178K | 30.6 | 31.0 |
| `h4t` | 0.16/0.20 · 0.23/1.35 · 0.15/0.22 | **94** (94–94) | 350 · 174 | 191K | 30.6 | 31.2 |
| `h4` | 0.64/1.21 · 0.72/1.48 · 0.14/0.22 | 122 (121–122) | 363 · 116 | 664K | 30.6 | 15.0 |
| `srec1` | 0.36/0.54 · 3.32/3.81 · 0.27/0.32 | 109 (109–109) | 423 · 433 | 211K | 25.5 | 37.9 |
| `sgpu1` | 0.36/0.54 · 3.21/3.89 · 0.27/0.30 | 109 (109–109) | 422 · 432 | 211K | 25.5 | 37.9 |
| `srec4` | 0.35/0.54 · 0.28/0.78 · 0.27/0.31 | 108 (107–108) | 416 · 114 | 218K | 27.3 | 37.9 |
| `sgpu4` | 0.35/0.54 · 0.29/0.83 · 0.27/0.31 | 108 (107–108) | 415 · 115 | 218K | 27.3 | 37.9 |

Wall per phase (a / b / c, s, medians): RTX 5080 `h1` 136/101/57, `h2t` 82/45/33, `srec1` 80/62/36; RTX 4090 `h1`
119/88/49, `h2t` 78/39/33, `srec1` 78/58/34; RTX 5090 `h1` 77/56/33, `h4t` 50/22/21, `srec1` 51/36/22.

**Screening round** (one round, every arm; in the evidence). Holon without the tier gains little from more sequences:
`h2` / `h4` take 258 / 250 s on the RTX 5080, 225 / 214 on the RTX 4090 and 143 / 120 on the RTX 5090, still
re-reading 0.66–1.0M tokens. With the tier the better width is 2 on the 16 and 24 GB cards (`h4t` 174 and 166 s) and
4 on the RTX 5090 (`h2t` 94 s, `h4t` 92). Strata gains nothing from slots or parking on this trace: `--parallel 2` or 4,
`--batch-mtp` and the agent parking (`sreca`) land within −2% to +8% of `srec1` on every card, and dropping its
lookup drafter (`srec1n`) changes 0–2%.

**Own replies** (RTX 5090, phase a only, the history carrying each engine's own replies, 2 rounds): `h1` 79 s, `h1t`
51 s, `srec1` 52 s, re-reading 536K, 73K and 75K tokens: the tier keeps every conversation's prompt-end checkpoint, so a
turn resumes there and re-reads only the reply and the new message, as Strata's parking does. (Corrected by
`docs/dev/v1-qwen4-agents.md` §4 D4: an earlier version credited `answer:1`, which publishes nothing on a drafting
engine — every decode row is a verify row, and `StateManager.step_ops` publishes no in-step checkpoint on one.)

**Follow-ups** (after review; same RTX 5090 desktop as its core rounds, 3 rounds; another RTX 5080 desktop, 2
rounds with its own `h1t`/`h2t`; `c8` = 8 recurrent checkpoint units in VRAM with `prompt_end,branch`, no tier):

| card | arm | TTFT p50 s, a · b · c | wall s | re-read | RAM |
|---|---|---|---|---|---|
| RTX 5090 | `h1t` / `h1c8` | 0.16 / 0.44 · 2.58 / 3.40 · 0.15 / 0.14 | 103 / 121 | 178K / 472K | 31.0 / 14.9 |
| RTX 5090 | `h4t` / `h4c8` | 0.16 / 0.43 · 0.20 / 0.40 · 0.14 / 0.15 | 93 / 110 | 191K / 428K | 31.0 / 15.0 |
| RTX 5080 | `h1t` / `h1c8` | 0.32 / 1.17 · 4.90 / 7.22 · 0.29 / 0.29 | 173 / 224 | 178K / 578K | 52.2 / 35.8 |
| RTX 5080 | `h2t` / `h2c8` | 0.32 / 1.17 · 2.46 / 3.79 · 0.30 / 0.30 | 160 / 212 | 182K / 564K | 52.0 / 36.1 |

and `h1` at MTP k = 2 on the RTX 5090 (`--max-draft-tokens 2`, `spec.k=2`; phase a only, 2 rounds against `h1`):
375 against 356 tok/s, 2.24 against 2.38 tokens per pass.

**Correctness.**
- `bounded --policies` on Qwen4 passes: `branch` + tier and `answer:1` + tier are within the prefix-off baseline's
  floor (top-1 agreement 94.98% and 94.45% against 94.17%; KL p50 1.30e-3 and 1.75e-3 against 1.86e-3; p99 1.12
  and 0.97 against 1.13; 210K and 45K tokens served from the cache).
- Outputs against `h1` (`report --ref h1`) cannot tell a bad restore from a good one: on requests that hit the cache
  every Holon arm's output leaves `h1`'s at a median of 1 word (p10 0), but `h1k`, cold everywhere with other chunk
  boundaries, already leaves it at 0–2 words (identical in 6–13%): the outputs split at a near-tie in the opening
  heading. Correctness rests on `bounded` above (run at the RTX 3090 lock's engine table with `max_seqs` 4 on an RTX
  A5000, not on these cards); the hit outputs read coherently and on topic. Cold requests match `h1` exactly in
  `h1c`, `h1t` and `h2t` (92–100% of them).
- Completion tokens per run differ by up to 3% between arms (25.6–26.8K of at most 28.7K): on the RTX 4090 `h1t`
  generated 25.6K against `srec1`'s 26.3K, about half of its 5% lead there. The leads of `h2t` and `h4t` (10–13%)
  hold either way.

## 5. Analysis and recommendation

**Where Holon loses: only at its shipped lock, and only by re-reading.** `h1` takes 51–66% longer than `srec1`
(294 / 256 / 165 s against 177 / 170 / 109) because it computes all 1,183K prompt tokens of the trace; Strata computes
211K. At `max_seqs` 1 the lock keeps one recurrent checkpoint, at the end of the running request's prompt: the next
conversation's request overwrites it, so a conversation that comes back after another has run hits nothing, and with no
checkpoint at the shared system prompt's end (`branch`), no conversation reuses another's 6K-token system prompt either.
Phase a (one conversation at a time) shows it plainest: TTFT p50 1.77 s against Strata's 0.53 on the RTX 5080.

What the other two suspects contribute:
- **Prefill speed:** none. On the same cold first turns (≈ 7K tokens, phases a and c, 15 per arm), Holon prefills
  faster: 8.0K against 7.2K tok/s on the RTX 5080, 10.3K against 6.6K (S-rec; 7.4K S-gpu) on the RTX 4090, 15.0K
  against 11.3K on the RTX 5090. A restored conversation starts sooner too (`h1t`'s phase-a TTFT p50 0.16–0.32 s
  against Strata's 0.36–0.54).
- **Decode with more sequences and the smaller expert cache:** small. One stream decodes at 204 / 211 tok/s with
  `--max-seqs 2` and the tier on the RTX 5080 / 4090 against `h1`'s 205 / 210, and at 197 / 208 with 4 (−4% / −1%): the state of
  more sequences costs the offload cards almost nothing. The tier costs no decode speed (`h1t` 207 / 212 / 351).
- **Single-stream decode** is the remaining gap, separate from this trace's shape: Strata decodes one stream 14–19%
  faster on the RTX 4090 and 5090 (`sgpu1` 241 against 210; 422 against 356; on the RTX 5080 `sgpu1` matches Holon at
  205, and `srec1`'s +19% there comes from the CPU computing expert misses). On the RTX 5090 Holon's pass takes ≈ 6.7
  ms for ≈ 2.38 tokens (fixed k = 3), Strata's ≈ 5.1 ms for ≈ 2.15 (its setup drafting: MTP gated at min-p 0.5 from
  a reduced draft vocabulary, about 1.5 drafts offered per pass, plus the lookup drafter; the counts include both), a
  pass ≈ 24% cheaper. Three levers split it, each measured once: the draft length (`h1` at k = 2, phase a, 2 rounds:
  375 tok/s against 356, 2.24 tokens per pass in ≈ 6.0 ms; ≈ 5 points), the lookup drafter (Strata without it,
  `srec1n`: 403 against 423 in phase a, and −4% / −7% on the RTX 4090 / 5080; ≈ 5 points) and the per-pass kernel
  time D11 recorded with matched drafting (a verify pass 5–6% longer than Strata's, `docs/dev/v1-qwen4-35b.md`); the
  rest is min-p's per-token gating and the draft vocabulary. On the RTX 4090 the split is not measured. Holon still
  finishes first with the tier, because re-reading costs far more than decode.
- **A decode slowdown with requests waiting** (found here, on every card). In phase b, while three requests wait,
  `h1`'s per-stream decode falls to 171 / 185 / 246 tok/s from 205 / 210 / 356 in phase a (−17% / −12% / −31% on the
  RTX 5080 / 4090 / 5090). With 1,024-token steps (`h1k`) it falls only 3–7%, and `h1t`, as deep a queue but with most
  of each waiting prompt cached, 4–10%. Drafting is unchanged in phase b (k = 3, ≈ 2.4 tokens per pass, every step
  graphed, no mixed steps), so each pass takes longer, by an amount that follows the waiting requests' uncached length
  up to the step budget. A probe on the RTX 5090 (one request decoding 400 tokens, alone and with three long requests
  waiting, 2 trials) repeats it, 329–353 → 278 tok/s at 4,096-token steps and 362–374 → 344 at 1,024; the RTX 4090
  probe shows none. The probe's two cases are not like for like: they meet the prefix cache differently (where it was
  logged, on an RTX A5000, the "alone" request ran cold and the other hit, and there neither slowed), so their outputs
  differ. Unprofiled.

**What the tier and `max_seqs` would gain.** The 27B agent locks' tier on Qwen4's locks (`h1t`, flags only) cuts the
re-read to 178K tokens (below Strata's 211K: the system prompt is shared) and the trace's wall by 37–41% against the
lock (294 → 172, 256 → 161, 165 → 104 s), 3–5% under Strata's fastest arm (about half of that on the RTX 4090 is
`h1t` generating 3% fewer tokens). Adding sequences to the tier helps phase b: `h2t` 160 / 150 s on the RTX 5080 /
4090 and `h4t` 94 s on the RTX 5090, **−46% / −41% / −43% against today's locks and 10–13% faster than Strata's
fastest arm** on each card (177 / 170 / 108).

With today's code the tier is what resumes conversations on every card, for different parts of the state. On the RTX
5080 and 4090 it pages KV back from host RAM (≈ 4.7 GB per run) and restores the conversations' recurrent checkpoints
(≈ 65 MB each). On the RTX 5090 it pages no KV at all (the device pool holds every conversation): its loads are all
checkpoints. Without the tier, today's code keeps no conversation checkpoint past turn 0 even with 8 units (`c8`):
returning requests in phase a hit only the 6,016-token system prompt (25 of 34 on the RTX 5090, 30 of 34 on the RTX
5080, identical across rounds; the rest hit at most 17.9K), 472K / 578K re-read and 121 / 224 s for `h1c8` (`h1c`, 4 units: 587K).
That is far below what 8 units hold for 4 conversations (an LRU model of the core's payload eviction before each
publish resumes every return at 8 units), so the mechanism is untraced and may be a retention bug rather than a need for the tier. More sequences
without the tier save 13–26% (`h2`, `h4`) while still re-reading 0.66–1.0M tokens.

The price is host RAM: the tier's 16 GiB of pinned memory brings the host's drop to 52 GiB on the offload cards (from
36) and 31 GiB on the RTX 5090 (from 15); Strata's server holds ≈ 38 GiB on every card (its auto-sized parking budget
plus its pinned pools). This trace needs much less than 16 GiB: its loads touched ≈ 4.7 GB of KV pages and ≈ 65 MB per
checkpoint (≈ 5.5 GB over a run, not all resident at once; the peak resident set was not measured), and on the RTX
5090 only the checkpoints. The README's RAM row (the RTX 3090 lock on a 64 GB host with 21 GiB left) changes with any
tier: there it must be smaller (the plugin's default is 8 GiB, unmeasured here) or sized from the host's free RAM.

**Recommendation: give the Qwen4 locks the host tier, at `max_seqs` 2 on the 16 and 24 GB cards (the RTX 3090 by
the RTX 4090's numbers; not measured here) and 4 on the RTX 5090**, as the 27B agent locks have it (`slots.tier =
std.state_tier`, `prompt_end,branch,answer:1`, `recurrent.checkpoints` = `max_seqs` + 1; built with `prompt_end,branch`:
`answer:1` publishes nothing on a drafting engine, `docs/dev/v1-qwen4-agents.md` D4), with `host.bytes` per card:
on the RTX 5090 the checkpoints alone (a few GiB), on the offload cards also the paged KV (8 GiB is likely enough for
this shape; to be measured in the lock round), never more than the host's free RAM allows. Expected on an agent of this
shape: 41–46% less wall time than today's locks, 10–13% less than Strata's best arm, a conversation switch's TTFT at
0.16–0.33 s; batch-1 decode unchanged (measured above), cold prefill untouched (the tier only adds hits). Cost: no code;
a lock round per card as in `docs/dev/v1-kv-tiers.md`'s 27B step (tune `--clock` for the tier's step cost, snapshot and
run-identity, L2, `bounded --policies` per lock, the D11 batch-1 rows re-checked at the new width, the README's RAM
rows), propagated to the RTX 5080, 4090, 3090 and 5090: about 1–2 days and 10–15 GPU-hours.

Follow-ups, independent of it:
- Trace the no-tier checkpoint loss (`c8` above: payload release on prefix drops, eviction before a publish, `branch`
  payloads displacing `prompt_end` ones) before making the tier the only route on the RTX 5090: if it is a bug, the
  RTX 5090 lock might reach `h1t`/`h4t` with device checkpoints alone, without 16 GiB of pinned host RAM. The
  recommendation stands as today's measured best. (Traced in `docs/dev/v1-qwen4-agents.md` D1: VRAM payloads were
  evicted by their entries' matches, not their own use; fixed in core.)
- Profile the waiting-queue decode slowdown (−12% to −31% per stream in phase b at the locks' 4,096-token steps);
  likely a scheduler fix.
- The single-stream gap has three levers, each ≈ 5 points on the RTX 5090: a shorter or adaptive draft length (k = 2
  alone gave +5%; Strata gates drafts per token at min-p), a lookup drafter for agent text (Strata's gives 4–7%), and
  the verify pass's kernel time D11 recorded.

**Cost of this measurement:** 14.7 GPU-hours on the cluster (RTX 5080 4.9 + 0.9, RTX 4090 4.3, RTX 5090 3.4 + 1.2:
smoke checks, screening, core rounds, the own-replies run, the probes and the follow-ups) and ≈ 2.5 hours of a local
RTX A5000 (the bounded check, a probe).
