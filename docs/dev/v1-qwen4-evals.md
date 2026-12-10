# v1 — Qwen4-35B-A3B: answer quality on public benchmarks, Holon against Strata

Status: **done**: AIME 2026 on both engines, LiveCodeBench on Holon in full and on Strata in part (stopped by the
owner), results in §9.

**Scope.** Does Holon serving `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL (revision `85a51187…`, the file of
`docs/dev/v1-qwen4-35b.md`) answer as well as Strata `209be8e61` serving the same file, under the same prompts,
sampling and budgets? Two public reasoning benchmarks, thinking on at the highest effort, graded by the public NeMo
Evaluator Launcher's nemo-skills harness against both engines' OpenAI endpoints. The L2 judge (logits) and gate (d)
(72 greedy items, `judge/tasks/`) already bound the numerics; this measures what they cannot: long sampled reasoning,
tens of thousands of tokens per answer.

## 1. What runs

| | |
|---|---|
| Harness | NeMo Evaluator Launcher 0.2.6 (PyPI), local executor, `deployment: none` (the endpoint is already serving); the method of ModelOpt's public `modelopt-evaluation` skill (`NVIDIA/Model-Optimizer` @ `c168be8`) |
| Container | `nvcr.io/nvidia/eval-factory/nemo-skills:26.03`, repo digest `sha256:ac1b048e13fe7f2a59751b528fc23f5f471452197ad9ae40b715a77cda0a9612` |
| Config | `judge/nel/qwen4-thinking.yaml`, one file for both engines: only the endpoint URL, the output directory and the container's mounts and limits differ per run (`-o` at launch); `OPENBLAS_NUM_THREADS` was added before AIME's relaunch, after LiveCodeBench had started (§10): each benchmark ran one config on both engines |
| LiveCodeBench | `ns_livecodebench`, split `test_v6_2408_2505` (LCB v6, 2024-08 to 2025-05: 454 problems), grader `wasiahmad/livecodebench` @ `7b16053825437528ce2e00a58213f0ae4f6e5f92` (the binary-stdio fix, installed by the task's `pre_cmd` and its commit asserted); score `livecodebench_pass_at_1_avg-of-N_accuracy` |
| AIME 2026 | `ns_aime2026` (`MathArena/aime_2026`, 30 problems): nemo-skills' symbolic answer check, no LLM judge; score `pass@1[avg-of-N]` `symbolic_correct` |
| Comparison | `judge/nel/compare.py`: coverage, the gates of §7, the scores (checked against nemo-skills' `metrics.json`), the paired bootstrap of §5 |

**Data, pinned.** Fetched once from the Hugging Face hub at the revisions nemo-skills 26.03's prepare scripts read,
each file's sha256 checked against the hub's LFS record, then served offline (`HF_HUB_OFFLINE`, the eval container on a
network with no internet route):

| dataset | revision | commit | files |
|---|---|---|---|
| `MathArena/aime_2026` | `main` | `d61f486805306e6e6b5913504c07763a99e1b112` | `data/train-00000-of-00001.parquet` sha256 `ae728533…2c7768e` |
| `livecodebench/code_generation_lite` | `refs/pr/7` | `c52cd175916e995019dcd848d1054b419d2e70b5` | `release_v6/test-0000{0..8}-of-00009.parquet` (each sha256 in `docs/dev/evidence/qwen4-evals_rtx-pro-6000.json`) |

The grader's pinned commit comes from a local mirror of the public repository (`git` `insteadOf`), its build
dependencies from a local wheelhouse; the `pre_cmd` is the skill's line, unchanged, and its commit check passes.

## 2. The engines

Both on one RTX PRO 6000 Blackwell (96 GB) each, every expert resident, 73,728 tokens of context (≥ the longest
prompt + 65,536), at most 8 sequences at once:

| | Holon (`68d531db`) | Strata (`209be8e61`) |
|---|---|---|
| start | `holon serve <file> --plans <copy of plans/> --max-model-len 73728 --max-seqs 8 --plugin-options kv.format=q8_0`, from the RTX 5090's lock 3 (the card class has no lock; the RTX 5090's is the one with every expert resident; unverified on this card, §2.1); the copy holds only the RTX 5090's history so the lookup takes it | `q4_lite` built for sm_120 (`-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON`), its OpenAI server (`terminal/serve/server.py`, run config: `--expert-cache auto` (all 10,240 experts in VRAM), `--kv int8`, `--max-context 73728`), `--parallel 8` |
| weights | the GGUF as is (Holon's math is llama.cpp's: `docs/dev/v1-qwen4-35b.md` §4, §12) | Strata's own preparation of the same GGUF (`docs/dev/v1-qwen4-35b.md` N0): `qwen4_split_gguf.py`'s trunk and `iq_pack.py --compat-bf16`'s expert pack, which rounds the routers and the SSM gates to bf16 (not the file's exact math, that doc's D10), the PLE table from the file |
| drafting | MTP from the head in the file, k = 3, in the batch too; `std.spec.greedy` keeps a draft only where it equals the sampler's own draw (`verifier.py`: the emitted law is plain decoding's) | none in the 8-slot batch, where every eval request ran (Strata's batch slots draft only with the opt-in `--batch-mtp`, off by default: its log says "no per-slot draft K/V without --batch-mtp", every batched request "drafts accepted 0 of 0"); a lone request drafts with Strata setup's recommended runtime head (`--mtp <setup rt> --spec 3 --spec-min-p 0.5`), its sampled verify rejection sampling for a point-mass proposal (`engine/src/q4lite/q4_mtp.hpp:93`). Plain decoding: the sampled law itself, at about half Holon's decode rate here |
| KV | q8_0 (the lock's) | int8 (its default) |
| server-side interventions | none | `answer_room` **off** and `repeat_stop_tokens` 0 (below); reasoning-loop recovery and the thinking budget off (its defaults) |

**Matched, not defaults.** Strata's server closes thinking early by default when a request's `max_tokens` ≥ 1,024 and
names no thinking budget (`answer_room`: at 65,536 it would stop thinking at 49,152 to leave room to answer) and ends a
reply after 256 identical tokens in a row. Holon does neither. Both are off here, so both engines sample up to the
same 65,536 tokens with no server rewriting of the reply; recorded as a difference from Strata's defaults. Everything
else is each engine's shipped configuration for the file. **Differences that stay, disclosed:** the KV formats (both
8-bit), Strata's bf16-rounded routers and gates, drafting (Holon's exact-law MTP against Strata's plain batched decoding: neither changes the sampled law beyond rounding).

**Checked before the runs:** the same prompt tokens on both for every `chat_template_kwargs` variant (thinking on and
off, each effort: `xhigh` renders one token more than `high`, as the template says), the template's key
`enable_thinking` and its efforts `xhigh` / `high` / `low` / `off`; reasoning returned as `reasoning_content` by both;
Strata honors `max_completion_tokens`, `top_k`, `min_p`, `presence_penalty` and `seed` > 0; the request logs show
every field reaching the server.

### 2.1 Holon's served plan on this card

The RTX 5090's lock was judged on the RTX 5090 at 33,792 tokens and one sequence; here it runs at 73,728 and 8. Before
the full runs, on this card and this exact served plan: gate (d) (the 72 items, greedy, 8,192 tokens) through the
endpoint against llama.cpp's answers, and a 60K-token recall check (the four recall documents of
`judge/prompts/v1-long.jsonl` joined, each needle asked against all of them, greedy) on both engines. **Results:**
gate (d), sent 8 at a time (the 8-sequence batched path), 71 / 72 against llama.cpp's 71 / 72 (the bar passes, the
same item degenerate on both); the recall check 4 / 4 on Holon and on Strata, at 59,877–59,884 prompt tokens, the same
counts on both.

## 3. Settings (one config, both engines)

The model card's thinking mode: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0;
`chat_template_kwargs: {enable_thinking: true, reasoning_effort: xhigh}` (the highest effort); `max_new_tokens`
65,536 (the skill's fallback; the card names none for these tasks), sent as `max_completion_tokens`. NEL's adapter
adds top_k, min_p, presence_penalty and the template kwargs (`params_to_add`), parses the reasoning off before scoring
(`use_reasoning`), and logs the first requests and responses (read to confirm every field reached the server). Seeds:
nemo-skills sends repeat r's requests with `seed` = r; Strata ignores seed 0 (its "random"); neither run is claimed
bit-reproducible (batched decoding). Concurrency: nemo-skills runs the N repeats as N clients of
max(`parallelism` / N, 1) requests each, so N requests are in flight at most (8 server slots each engine; the rest
queue in the server); the client's own limits apply: 14,400 s a call, 3 retries (NEL's `request_timeout` and
`max_retries` are not used by its command template). The same on both engines.

## 4. Repeats and budget

The recipe's repeats, chosen by the owner after the estimate (§8): LiveCodeBench × 8, AIME × 64, `max_new_tokens`
65,536 on both engines.

## 5. Statistics

Per benchmark: each engine's score is the mean over problems of the problem's pass rate over its repeats (nemo-skills'
pass@1[avg-of-N], cross-checked against its `metrics.json`). The difference Holon − Strata: the per-problem difference
of rates d_i, a 95% percentile CI from 10,000 bootstrap resamples of the problems (fixed seed; each d_i already carries
its sampling noise). **Two flags, against margins fixed before the full runs** (after the one-repeat pilot; LiveCodeBench
± 3 points, AIME ± 5 points): `equivalent` when the CI lies inside ± the margin, `nonzero` when it excludes 0. A
`nonzero` is escalated whatever the margin says (a llama.cpp arm on the same file and harness, and where the answers
differ) before any conclusion. **Reachable:** with equal engines, d_i's variance is about the two-sample disagreement
rate q over N, so the CI's half-width ≈ 1.96 · √(q / N) / √(problems); the pilot's q (6 / 48 on LiveCodeBench, 4 / 30 on
AIME) gives ± 1.2 points at × 8 and ± 1.6 at × 64, and ± 1.7 / ± 2.6 at the upper end of q's own 95% range: inside both
margins. Beside the score: the same paired difference of the per-problem truncation rates (an engine that loops or ends
early shows there), and, as a diagnostic only, the score over the responses that were not length-capped.

## 6. Sandbox

LiveCodeBench's grader runs model-written code, only inside the eval container: a Docker bridge network created
`--internal` (no route out; its only peers are two port forwarders to the two endpoints), `--cpus 16 --memory 64g
--memory-swap 64g --pids-limit 8192 --cap-drop ALL --security-opt no-new-privileges`, the data mounted read-only (the
datasets cache is a per-run directory of links to it, writable for the library's lock files), never on the host. The
container runs as root (the pinned grader's `pre_cmd` installs into its environment). The grader's per-test limits are
the pinned commit's; its time-limit and runtime errors are counted per engine (§7), so a contention-made timeout shows.

NeMo Evaluator Launcher's usage telemetry was set to level 0 (off) for every run; the first canary submission, made
before it was set, sent the launcher's job event (executor, deployment type, model name, tasks, status) to NVIDIA's
telemetry endpoint. Nothing leaves from inside the eval container, which has no route out.

## 7. Validation (the skill's `run-validation.md`)

Before any score, per run (`judge/nel/compare.py`, and the logs read): the logs scanned (`Traceback`, `ERROR`,
timeouts, sandbox); **coverage**: every repeat's file for seeds 0 … N−1, finished, each with every problem once, the
same prompts on both engines; the **response gate** over all responses: finish_reason `length`, an empty final answer
(a length-capped reply has none: the two overlap), a think tag left in the answer; the **trial gate** over expected
trials: missing trials, request attempts and non-200 statuses from the evaluator's response statistics (unknown, never
0, where absent); responses without any reasoning reported apart (thinking off would be a configuration error); the
grader's error messages. Each gate < 2% to accept a run.

**Truncation, declared before the runs.** A length-capped reply is scored as the protocol scores it (no answer:
wrong) on both engines, never rerun or dropped. The pilot capped 3 / 30 and 4 / 48 (Holon), 2 / 30 and 5 / 48 (Strata)
at 65,536: the response gate's 2% is expected to fail on both engines at this budget. Per the policy that withholds a
success verdict: the rates go to the owner with their denominators, per engine and benchmark, and the comparison is
**provisional until the owner accepts** the gate failure (the owner kept 65,536 knowing the pilot's rates). Whether the
engines truncate alike is measured, not assumed: the paired truncation-rate difference (§5).

**Concurrency and timeouts.** AIME's 64 clients keep 64 requests in flight against 8 slots. At the pilot's ≈ 55 tokens a
second per stream at batch 8 (both engines), a request waits for about 7 others on its slot: ≈ 30 minutes at the
pilot's mean length, ≈ 2.7 hours if all 7 and its own ran the full 65,536, under the client's 14,400 s. The bound assumes first-come slots and the
short-context decode rate; a client timeout would still end as a 200 followed by a retry, so retries (request attempts
over expected trials) are the detector, checked to be 0, with no non-200 statuses. (Measured: Strata's batch ran at
32.7 tokens a second per stream, not 55 (§2, its slots do not draft), so the bound did not hold for it: 20 of its AIME
requests timed out and were retried, §9.)

**External baseline:** no published score for this quantization of Qwen4-35B-A3B on these splits at this budget is
known; both results are reported as **externally unverified** unless one is found.

## 8. Cost

The pilot (one repeat: AIME's 30, LiveCodeBench's first 48; each engine on its own card, 8 slots): mean output 14.4K /
12.2K tokens on AIME (Holon / Strata), 11.2K / 12.0K on LiveCodeBench; throughput over the whole run, tail included,
≈ 460 / ≈ 430 tokens a second. Estimated, RTX PRO 6000 GPU-hours for both engines, ≈ 10% for tails and grading:

| option | LiveCodeBench | AIME | GPU-hours | expected CI half-width (LCB / AIME) |
|---|---|---|---|---|
| **the recipe (run)** | × 8 | × 64 | ≈ 93 | ± 1.2 / ± 1.6 points |
| reduced | × 4 | × 16 | ≈ 38 | ± 1.6 / ± 3.3 |

Four servers, the engines interleaved over the cards (LiveCodeBench: Holon and Strata on two cards at once; AIME on two
others at once), so no card or time of day lines up with an engine. The owner's stop line: 110 GPU-hours measured,
raised to 145 four hours into the runs, when Strata's rate under load proved about half the pilot's (32.7 tokens a
second per stream at 8 busy slots, ≈ 260 a card, against Holon's ≈ 540–580: its batch slots decode without drafting,
§2; the pilot's rate came mostly from lone requests, which draft) and the projection reached ≈ 130; raised again to
160 at 65 GPU-hours measured, when LiveCodeBench's later problems ran longer than its first (≈ 19K tokens a reply
against the pilot's 11–12K) and the projection reached ≈ 147. A second Strata
server behind the same endpoint was not added: nemo-skills keeps at most 8 requests in flight on LiveCodeBench (one per
repeat client), so a second card would only halve each card's batch, adding GPU-hours for a modest gain in wall time,
and swapping the endpoint's forwarder mid-run would cut the requests in flight.

**Measured: 124.1 GPU-hours**, each card from its server's start to its stop (the pilot and the served-plan checks
included): Holon 37.1 (LiveCodeBench) + 12.0 (AIME, its failed first start included), Strata 28.8 (AIME) + 46.2
(LiveCodeBench, stopped at 2,985 of 3,632 replies), the start profile 0.2. Wall: AIME ended after 11 hours on Holon and
27 on Strata, LiveCodeBench after 36 hours on Holon; Strata's was stopped at 46 hours, ≈ 14 short of its end.

## 9. Results

Scores are nemo-skills' pass@1 averaged over the repeats (checked equal to its `metrics.json` where the run wrote
one), in points; the difference is Holon − Strata, its 95% CI from the paired bootstrap over problems (§5); a
length-capped reply is wrong (§7). Provisional per §7: the response gate fails on both engines at this budget, as
declared. Externally unverified. Every number: `docs/dev/evidence/qwen4-evals_rtx-pro-6000.json`.

| benchmark | Holon | Strata | Holon − Strata [95% CI] | margin | verdict |
|---|---|---|---|---|---|
| AIME 2026 (30 problems × 64) | 90.62 | 90.10 | +0.52 [−0.31, +1.56] | ± 5 | equivalent, not nonzero (the latter not robust to Strata's 20 retries, below) |
| LiveCodeBench v6 2408–2505 (454 × 8) | **71.67** | not run in full | | | Holon's own result |
| LiveCodeBench, the first 371 problems (by contest date), all Strata finished (× 8) | 72.71 | 71.90 | +0.81 [−0.77, +2.43] | ± 3 | equivalent, not nonzero (partial) |

**LiveCodeBench: Strata's run stopped.** At about half Holon's decode rate (§2), Strata's run would have taken
≈ 60 hours; the owner stopped it after 46 hours with 2,985 of its 3,632 replies finished, kept them all, and asked for
the comparison on the problems with every repeat done: **371 of 454** (5 more had some). nemo-skills generates each
repeat's problems in its prepared file's order (not shuffled; roughly by contest date), so the 371 are the file's
first 371, and the 83 left out are later contests (2025-01-11 to 2025-04-06; difficulty easy / medium / hard 93 / 112 /
166 in the subset against 110 / 141 / 203 in all). Holon scores 72.71 on the 371 and 67.02 on the other 83: the subset
is easier than the whole, so Strata's 71.90 is not a full-split score and is not compared with Holon's 71.67. Both
engines' replies on the 371 were graded again in one pass by the pinned grader in the eval image (no network, the
run's limits, nemo-skills' own local path and defaults); Holon's regrade equals its run's grades on all 2,968 replies.

**Gates (LiveCodeBench).** Holon, all 454: coverage complete; finish_reason `length` 572 / 3,632 (15.7%), one reply with
a second `</think>` left in its answer, 11 replies with no reasoning (the model answered without thinking; on the 371,
10 Holon and 9 Strata, problem 3485 in 7 and 4 of its repeats); every request 200, 0 retries; mean reply
19.6K tokens (median 4.8K). On the 371: `length` 439 / 2,968 (14.8%) Holon, 432 / 2,968 (14.6%) Strata, the paired
difference of truncation rates +0.24 [−0.64, +1.08]; over the replies neither capped (diagnostic, 337 problems):
+0.67 [−1.15, +2.47]. Strata's request statistics, last written 3 hours before the stop: 2,900 requests, all
200, the longest 2,042 s (one request per client, no queue: no timeout was possible). The grader's failed test cases
(wrong answer / compile or other / runtime / time limit) on the 371: 300 / 448 / 56 / 6 Holon, 333 / 436 / 63 / 2 Strata.

**Gates (AIME).** Coverage complete on both (every problem × 64 seeds, the same prompts). Response gate, failing on
both as declared (§7): finish_reason `length` 133 / 1,920 (6.9%) Holon, 137 / 1,920 (7.1%) Strata, nothing else (no
think tag in an answer, no empty answer that was not length-capped); the paired difference of the truncation rates
−0.21 [−0.68, +0.21] points. Over the replies neither engine capped (diagnostic, 29 problems with some on both sides):
+0.20 [−0.75, +1.30]. Reasoning returned in every reply. Trial gate: every request answered 200, no missing trial; Holon
1,920 attempts (0 retries); **Strata 1,940 attempts: 20 retries (1.0%, under the 2% bar)**: the client's 14,400 s
timeout, reached because Strata's queue ran at about half the decode rate §7's bound assumed (its longest request,
queue included, 7.4 hours). A timed-out request was retried and its first reply, which the server still finished, was
discarded: by the evaluator's response statistics 6 of those 20 were length-capped (143 capped replies served, 137
kept). Replacing replies that ran long with fresh draws can only flatter Strata: by ≈ 0.24 points counting the
truncations alone (6 capped among the 20 discarded against ≈ 1.4 expected from 20 fresh replies), by at most 1.04
points (20 / 1,920) if every retried trial turned from wrong to right, which would make the difference ≈ +1.56.
Equivalence holds even at that bound; the `nonzero` flag is not robust to it. Mean reply
12.4K tokens Holon, 12.8K Strata (median 3.9K / 4.2K).

## 10. Open items

- **`holon serve`'s start took ≈ 10 minutes here and failed its 600 s start timeout under load** (the second Holon
  server's first start did, twice). A profile of one start (py-spy, 20 Hz): 87% of it in `platform.host_memory`,
  page-locking the PLE table's ≈ 11 GiB host pool (`std.tiered.rows`, `rows.place ple:host`) at ≈ 37 s a GiB, against
  the 0.06–0.26 s a GiB measured on an RTX 5090 host: on a host where huge-page faults compact memory synchronously
  (transparent huge pages with `defrag = madvise`, memory fragmented), every fault of the `MADV_HUGEPAGE` the pool asks
  for stalls. The eval servers
  started through a launcher that raises only the supervisor's start timeout to 1,800 s (no other change). A fix
  belongs in core (ask for huge pages only where they fault cheaply, or bound the start by progress, not wall time).
  **Fixed** ([v1-serve-fixes.md](v1-serve-fixes.md), bug 1).
- `holon serve` on an RTX PRO 6000 (no lock for the class) borrows the first lock of the same SM alphabetically, the
  RTX 5080's (offloaded experts), not the RTX 5090's that fits with every expert resident; the eval servers name the
  RTX 5090's with `--plans`. **Fixed** ([v1-serve-fixes.md](v1-serve-fixes.md), bug 2).
- Stopping `holon serve` while its engine is still starting left the engine process running (it was stopped by hand).
  **Fixed** ([v1-serve-fixes.md](v1-serve-fixes.md), bug 3).
- Holon's chat usage does not report `completion_tokens_details.reasoning_tokens` (Strata does): nemo-skills'
  reasoning-token statistics are empty for Holon; scoring and the token counts are unaffected. **Fixed**
  ([v1-serve-fixes.md](v1-serve-fixes.md), bug 4).
- AIME's first full launch was stopped after 10 minutes: 64 repeat clients each starting a BLAS thread pool sized to
  the host passed the container's pid limit (some clients failed to start). `OPENBLAS_NUM_THREADS: 1` was added to the
  config and AIME relaunched from nothing on both engines; the LiveCodeBench runs (8 clients, no failure) had started
  before the line was added.
