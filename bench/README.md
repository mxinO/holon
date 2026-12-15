# bench — Holon vs reference engines (plan §3.2 G, acceptance §3.4 items 2–3)

Same GPU, same model, same requests; every engine in its own environment; client-side timing; interleaved rounds.

## Layout

| file | job |
|---|---|
| `workloads.py` | deterministic workload specs → `traces/*.jsonl` (lengths and turns only; token ids are drawn from a seeded stream at replay time) |
| `driver.py` | the `Backend` protocol and the trace replayer (arrivals, multi-turn dependencies, per-token client timestamps, per-step wall/CPU time) |
| `backends/{holon,minisgl,nanovllm}.py` | one adapter per engine: `add`, `step`, `has_work`, `info` |
| `backends/http.py`, `llamaserver.py`, `holon_http.py`, `sglang_http.py`, `freetoken_http.py` | engines behind a server (llama.cpp's `llama-server`; Holon over its OpenAI frontend; SGLang's `/generate`; FreeToken), streamed; their "steps" are client polls, so only request timings compare |
| `llama_bench.py` | Holon's in-process llama-bench (pp512, tg128 at depths), batch 1 |
| `bars.py` | the release gate's bars: `llama_bench.py` against `llama-bench` at the gate pin and upstream, ABBA rounds, at a lock's settings |
| `report.py` | Markdown tables (README, release record) rendered from `bars.py` and `run.py` records: the gate's bars; Holon served against each baseline as ratios; absolute numbers per board; speculation; A/A |
| `worker.py` | runs one backend over a list of traces inside that backend's venv; writes raw JSON |
| `run.py` | orchestrator: ABBA rounds of fresh worker processes, summaries, evidence record |
| `setup_baselines.sh` | pinned baseline checkouts, builds and venvs under `bench/.envs/` (gitignored) |
| `decode_kernels.py` | E2's per-kernel decode step micro-benchmark (separate from the harness) |
| `step_profile.py` | M0.7 step 0: a deployment's step time by kernel category per row kind (prefill, decode, verify; graphed and eager), verify steps by region, D1's timing ratios with the GPU clocks, the matmul calls and weight bytes per step |
| `qmm_sweep.py` | M0.7 step 0: the ggml matmul's time per call against rows (mmvq, mmq with and without the f32 → bf16 cast) for every qlinear shape and activation mode of the given locks, graph-timed on real weights; a read-only stream |
| `d8_gate.py` | M0.7 step 5: D8's megakernel gate (f and its projection) from paired `step_profile.py`, `qmm_sweep.py` and `glu_sweep.py` records, profile-free (the GEMVs priced per call, less their isolated q8_1 quantize) |
| `mtp_decision.py` | release design D3's MTP default rule from `run.py` records of a plain lock against MTP over it (`holon@mtp`): per-round TPOT, p95 gap and p95 TTFT ratios, the power estimate after 4 rounds, the verdict |
| `offload_ctx.py` | v1 offload's reference rows (docs/dev/v1-offload.md acceptance 3, D14; docs/dev/v1-flash-next.md D11): batch-1 decode and prefill at 1K / 4K / 32K on natural-text prompts (`--corpus fn`: D11's corpus and span offsets), llama-server, FreeToken, Strata (`--serve`, raw ids) and Holon arms interleaved over rounds, peak VRAM; Holon at a lock's `--seqs`, its token stamps kept, and `compare` pairing two Holon arms over the tokens both emitted alike, each window ending at a step's end, kinds pooled (and again with each request's ratio capped at 1), and a prefill-only pass (`--prompt-repeats`) it compares by medians (docs/dev/v1-qwen4-lookup.md D8); since that milestone the corpora's warm-up is the last span with its first 1,024 tokens again (earlier records' warm-ups had no repeat: their `warmup` token counts tell them apart) |
| `edit_trace.py` | an edit-heavy request plan for `offload_ctx.py --requests` (docs/dev/v1-qwen4-lookup.md D8): file rewrites, agent edit turns (whole-function and one-line) and quoted tool output over this repository's own files at a pinned commit, rendered by the model's chat template; every reply copies from its prompt, and each request's length is a reference run's reply (`trim`) |
| `tier_resume.py` | milestone K's resume rows on a 27B lock with the state tier (`docs/dev/v1-kv-tiers.md` acceptance 3): 3a (a parked conversation resumed from VRAM, RAM and SSD, idle or beside three decoders, units scattered), 3b and 3b-SSD (the decoders' gated-step gaps against plain steps), 3f (the two-engine restart); same-session interleaved arms, clocks sampled per row |
| `clock_check.py` | the clock screen of a desktop before its evidence is recorded: SM clock percentiles and slowdown share under sustained decode |
| `perf_smoke.py` | the per-change perf smoke (docs/dev/release.md §22): `holon_tg.py` batch-1 decode of this tree against main's checkout, ABBA rounds of fresh processes, each asserted to import its own tree, clock-screened |
| `client_smoke.py` | the real-client smoke at each merge (docs/dev/release.md §22): `holon serve` driven by the OpenAI and Anthropic SDKs in pi's and Claude Code's request shapes |
| `ledger.py` | a deployment's VRAM ledger per `max_seqs`: parameters per component, device pools, the startup profile's reserve, the arena; `--peak` traces the worst step (docs/dev/v1-flash-next.md §23.1) |
| `timeline.py` | where a verify pass's CPU share sits against the GPU's work on graphed steps, under nsys (`run`, then `summarize`; docs/dev/v1-flash-next.md §21) |
| `placement_replay.py` | M6's offline replay of expert placement policies over routing traces, CPU only (`--selfcheck`; docs/dev/v1-offload.md §8; the placement plugins' references) |
| `fn_oracle.py` | FN N4's streamed fp32 oracle run on the CPU; `--capture` saves the QSA indexer inputs `fn_kernels.py` reads (docs/dev/v1-flash-next.md N4) |
| `loan_need.py` | the fixed bytes an offload deployment's prompt step needs past its tokens' share of the activation loan, per prompt size and prompt-logprob count, from the store's own overflow counter (docs/dev/v1-glm.md step 7) |
| `qsa_scores.py` | D9 (ii)'s speed gate (docs/dev/v1-draft-start.md): `kernels.qsa_triton`'s unweighted block scores against a frozen copy of the kernel as of main at 35d23ccf, one process, interleaved, at 65,536 blocks and 512 / 4,096 float32 query rows; the outputs checked bit-equal |

`workloads.py`, `driver.py` and `worker.py` are stdlib-only so they run unchanged in every engine's environment. The
HTTP backends fit the same protocol: `add` posts a streaming request, `step` returns the tokens that arrived.

## Baselines

| engine | commit | environment |
|---|---|---|
| [mini-sglang](https://github.com/sgl-project/mini-sglang) | `9a91cfafe754` (2026-05-17) | own venv: torch 2.9.1+cu128 (it pins torch < 2.10, so the shared 2.11 stack cannot be reused), flashinfer 0.7.0.post1, sgl-kernel 0.3.21; attention auto-selects FlashInfer on sm_86 |
| [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | `bb823b3e0698` (2026-04-26) | own venv: torch 2.9.1+cu128, flash-attn 2.8.3 (prebuilt cu12/torch2.9 wheel) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), gate | `cbe28bb3cb07` | `llama-bench` and `llama-server` built for sm_86 / 89 / 120a with the CUDA 13 toolkit; the commit `kernels.ggml_cuda` vendors once M0.6 Gate A merges (release design D5) |
| llama.cpp, upstream | `f12aaa344c97` (2026-10-16) | the same build; the newest upstream, an ungated second column (re-pinned when the suite ran, release step 8) |
| [SGLang](https://github.com/sgl-project/sglang) | release 0.5.21 (2026-10-01) | own venv: torch 2.13.0+cu130 and its pinned kernels; HF checkpoints only |
| [FreeToken](https://github.com/FlashML-org/FreeToken) | `74a387777708` (2026-10-10) | own venv: torch 2.14.1+cu130, `[accel]` (FlashInfer, sglang-kernel); its extension built against that torch |
| llama.cpp and FreeToken, offload (`setup_baselines.sh offload`) | `f74e2fa6a31c` / `21d9578bde22` (2026-10-16) | `llama.cpp-offload` (with `--moe-cache-mib`) and `freetoken-offload`: v1 offload's references (docs/dev/v1-offload.md D14) |
| llama.cpp and [Strata](https://github.com/Niko1221/Strata), FN (`setup_baselines.sh fn`) | `27c7a769da16` (2026-10-17) / `296b59d2f73c` (2026-10-14), Strata's ggml at llama.cpp `3cf03257f219` | `llama.cpp-fn` (`qwen4exp`) and Strata's engine (`.envs/strata/strata`, sm_120, CPU code `-march=native`, so built on the bar cards' host class): FN's references (docs/dev/v1-flash-next.md D11) |

Both use their defaults otherwise (mini-sglang: overlap scheduling, CUDA graphs, radix cache; nano-vllm: CUDA
graphs, prefix cache, 256-token KV blocks). Every backend gets the same `--max-batch` (max running sequences) and
`--max-step-tokens` (prefill tokens per step); each sizes its KV cache from its own ~0.9 memory fraction. nano-vllm
rejects temperature 0, so it samples at 1e-5 (argmax in practice); the others are greedy.

## Workloads (`python bench/workloads.py`, seed 0)

- **decode_b{1,8,64,256}**: B requests at t=0, prompt 256, output 256 tokens. 256 + 256 (not 1024 + 256) because
  batch 64 of Qwen3-8B must fit the ~5 GiB of KV a 24 GB card has left after 16 GiB of weights (~37k tokens).
- **sharegpt**: 200 chat requests, ShareGPT-like log-normal lengths (prompt median ~200, output ~180), Poisson
  arrivals at 2 req/s. Synthesized: no ShareGPT dataset is cached locally and none is needed.
- **agent**: mixed agent multi-turn tool trace: 24 sessions starting as a Poisson process (0.2/s), sharing a 1536-
  token system prompt (instructions + tool schemas); 3–8 turns each; every later turn = whole history (including
  the tokens the engine generated) + a tool result (log-normal, median 256) and sometimes a user message, released
  after a tool latency (exponential, mean 0.5 s); short generations (24–192 tokens). 126 requests, contexts up to
  ~6.1k tokens, long shared prefixes.
- **claude_code**: the agent workload shaped like Claude Code's traffic (release design D3): a 16,384-token shared
  system prompt (instructions + tool schemas), 16 sessions run by two clients one after another (closed loop: a
  session starts when its client's previous one finished, `after`), 11–17 turns each; 225 requests, contexts up to
  25.8K tokens. Run with `--corpus` and the client's `--temperature 1.0`.
- **claude_code_2turns**: claude_code with each session cut to its first two turns (milestone K's 3e: the first request's TTFT with and without the `branch` checkpoint at the shared system prompt).
- **long_prompt**: three streams decoding from t=0 (prompt 256, output 1024), then a 30,000-token prompt (output 32)
  at t = 2 s: how long the streams stall behind its prefill (their max inter-token gap), and its TTFT behind them.
- **agent_park**: parked agent conversations, milestone K's gate trace (`docs/dev/v1-kv-tiers.md` §8): four closed-loop
  clients each serve three sessions round-robin (`client`), one request at a time, so a session's state is parked
  while its client's other sessions take a turn. The 12 sessions share a 4,096-token system prompt and open with a
  512-token task; then 10–14 turns each add a tool result (log-normal, median 384, σ 0.6, ≤ 2K) to an output of
  reasoning plus a tool call (median 300, σ 0.6, ≤ 2K), after a gap of 0.5–3 s. 159 requests; contexts end at
  12.2–19.6K tokens, ≈ 137K distinct tokens at the end.

With `--corpus`, prompts are spans of natural text: the system prompt from a seeded offset, and each session's turns
one walk through the text outside it from the session's own offset, so no context repeats a span of itself. Records
taken before release step 7 drew each turn at its own offset, so their corpus prompts differ from a replay today.

## Metrics and method

- **TTFT** = first token − release (arrival time, or the previous turn's last token + gap); **TPOT** = (last − first)
  / (tokens − 1); p50/p90/p99 pooled over rounds. **Throughput** = output tokens / (last token − first release).
- **Max inter-token gap** = a request's largest time between two deliveries after its first token (a verify step's
  tokens are one delivery); p50 / p99 / max over requests.
- **Paired TTFT** = the median, over (round, session, turn), of a backend's TTFT over the first backend's in the same
  round; per-round medians kept.
- **Arms**: `--backends holon holon@mixed --arm mixed='<flags>'` runs Holon twice per round, the arm with those
  engine flags over the lock's; a label without `--arm` is an A/A arm. A server takes arms too (`llamaserver@mtp`,
  `sglang_http@…`, `freetoken_http@…`): the arm's flags follow its own (`LLAMA_SERVER_ARGS`, …).
- **Repeated output** = the share of output tokens that end a 16-gram already in their request's prompt or output
  (counted after the replay; greedy loops inflate speculative acceptance).
- **decode tok/s** = tokens / wall time over decode steps at peak batch (steps returning no first token).
- **CPU ms/step** (plan §3.4 item 3) = `time.process_time()` delta around `Backend.step()` on those decode steps.
  Run with `--blocking-sync`: the worker puts the CUDA primary context in blocking-sync mode (driver API, before
  the engine starts) and makes torch events blocking (event waits ignore the context flag), so a thread waiting on
  the GPU sleeps instead of spinning and the number is host work only. Checked: a 1.26 s GPU wait costs ~1 ms CPU
  through `synchronize()`, `.tolist()` and `Event.synchronize()` alike. Without the flag, spin-waits make CPU time
  ≈ wall time, so CPU time is only reported for `--blocking-sync` runs.
- Timestamps are client-side: a token counts when `step()` returns it, so overlap engines are charged their one-
  step reporting delay. Warmup (every session's first turn at t=0, 16 output tokens, other prompt tokens so nothing
  is cached for the measured run) is excluded.
- **ABBA**: every round runs each backend once in a fresh process (model load, warmup, all traces), in reverse order on odd rounds; rounds ≥ 2.
- Evidence: `local/evidence/bench_<workload>_<gpu-class>_<date>.json` (`--evidence-dir`; gitignored) with the command,
  commit, GPU class, baseline commits and package versions, engine configs and KV capacities, per-request rows and
  summaries; a record a document cites moves to `docs/dev/evidence/`. Raw per-step timings and worker logs stay in
  `bench/.out/` (gitignored).

## Smokes per change and per merge (docs/dev/release.md §22)

```bash
git worktree add --detach local/worktrees/main-build main          # main's build, once (and `holon prebuild` if its kernels differ)
python bench/perf_smoke.py --base local/worktrees/main-build --gpu 0 \
    --model ~/.cache/huggingface/hub/models--unsloth--Qwen3-8B-GGUF/snapshots/<rev>/Qwen3-8B-Q4_K_M.gguf
python bench/client_smoke.py --gpu 0                                # unsloth/Qwen3-8B-GGUF:Q4_K_M by default
```

`perf_smoke.py` prints each round's candidate / base tokens/s and a verdict: "slower" (exit 1) or "faster" only when
all three rounds agree beyond 2%, "void" (exit 3) when a clock screen failed (rerun on an idle card). A planted 3%
slowdown (two extra copies of each quantized matmul's input) read "slower" in all three rounds (0.968 / 0.968 /
0.971). `client_smoke.py` prints one line
per client and exits 1 on any failed check or a traceback in the server's log (`bench/.out/client_smoke/serve.log`).
pi and Claude Code themselves run in `demo/pi_run.py` and `demo/run.py` (below) where they are installed.

## GGUF against llama.cpp (M0.1)

```bash
# in-process bars, compared with llama-bench -p 512 -n 128 -d 0,256 -ngl 99 -fa on -r 5 on the same file and card
python bench/llama_bench.py --model <file.gguf> -r 5 --blocking-sync --engine-args "--memory-fraction 0.98"
# serving: both behind HTTP, same settings; -c = Holon's measured KV tokens
LLAMA_SERVER=<llama-server> LLAMA_SERVER_CTX=65536 HOLON_SERVE_ARGS="--memory-fraction 0.98" \
python bench/run.py --name serve --gpu 0 --model <file.gguf> --backends holon_http llamaserver \
    --max-batch 48 --max-step-tokens 2048 --traces bench/traces/decode_b1.jsonl bench/traces/agent.jsonl
```

## Release benchmarks (release design §5)

Every comparison is matched to a Holon lock (`--lock`): Holon runs the lock's engine settings, every backend the lock's
`max_seqs` and step budget, the baselines its KV format and Holon's measured KV tokens (from the first in-process
`holon` run, so list it, or an arm of it, first). Flags per baseline: `llama-server -ngl 99 -fa on -kvu -np <max_seqs> -c <KV tokens> -b
<step budget> -ub 512 -ctk/-ctv <format>`; SGLang `--max-running-requests`, `--chunked-prefill-size`,
`--max-total-tokens`, `--kv-cache-dtype`, `--mem-fraction-static 0.9`; FreeToken as in `freetoken_http.py`. A baseline
without the lock's KV format (llama.cpp has no FP8 KV, SGLang no q8_0) refuses to run. `--temperature` samples instead
of greedy decoding (D3's Claude-Code-shaped trace).

```bash
bash bench/setup_baselines.sh llamacpp sglang freetoken      # once, where nvcc (CUDA 13) is on PATH
L=plans/<model id>/<class>/cu130-torch2.11/<n>.lock
python bench/bars.py --name qwen3-8b-q4_k_m --gpu 0 --model <file.gguf> --lock $L --rounds 3
python bench/run.py --name release-qwen3-8b-q4_k_m --gpu 0 --model <file.gguf> --lock $L \
    --backends holon llamaserver --corpus judge/prompts/v1.jsonl --traces bench/traces/decode_b1.jsonl
python bench/report.py docs/dev/evidence/bars_release-*_rtx-5090_*.json      # Markdown tables linking their records
```

## Agent demo (release design D7)

`demo/run.py` runs the pre-registered demo task: Claude Code (pinned by version, path and hash, headless) fixes the
package of `demo/project/` — a seeded bug and a missing function across three modules, a small task chosen to fit
the 32K context, not a claim of general agent capability — against a running `holon serve`, through
`capture_proxy.py`. Each run gets a fresh copy of the project (checked against its registered digest) and its own
venv; it is scored by the harness's interpreter on the agent's `shop/` and the harness's own tests, and is invalid if
that interpreter's pytest changed. What is recorded is fixed in its docstring: no file text but the synthetic `shop/`
diff; transcripts stay in `bench/.out/demo/`. Step 9 runs one uncounted smoke of M0.5's Claude Code session task
first.

```bash
holon serve unsloth/Qwen3.8-27B-GGUF                 # the card's 27B lock
python bench/demo/run.py --server http://127.0.0.1:8000 --gpu-class rtx-5080 --runs 3 \
    --out local/evidence/demo_rtx-5080_<date>.json
```

`demo/pi_run.py` is a report-only test with the pi coding agent instead (OpenAI chat completions, through
`capture_proxy.py --metrics`, which adds each request's prefix tokens saved): D7's task scored as D7, and a
`workloads` task on a copy of this directory's `workloads.py` and `driver.py` with a seeded suite and the harness's
own tests (`demo/workloads_task/`). `--report` adds the speed and endpoint summary to the record
(`docs/dev/agent-test-pi-rtx5090.md`).

```bash
python bench/demo/pi_run.py --server http://127.0.0.1:8000 --gpu-class rtx-5090 --pi <prefix>/node_modules/.bin/pi \
    --task demo --runs 3 --out local/evidence/agent_test_pi_rtx-5090_<date>.json
python bench/demo/pi_run.py --report local/evidence/agent_test_pi_rtx-5090_<date>.json
```

## Reproduce

```bash
bash bench/setup_baselines.sh                 # once: bench/.envs/{minisgl,nanovllm}
. .venv/bin/activate                          # Holon's env runs the orchestrator and the holon worker
M=<Qwen3-8B snapshot dir>; T=bench/traces
python bench/run.py --name decode --gpu 5 --model $M --backends holon minisgl \
    --traces $T/decode_b1.jsonl $T/decode_b8.jsonl $T/decode_b64.jsonl
python bench/run.py --name agent --gpu 5 --model $M --backends holon minisgl --traces $T/agent.jsonl
python bench/run.py --name cpu_step --gpu 5 --model <Qwen3-0.6B snapshot dir> --backends holon nanovllm \
    --max-batch 256 --blocking-sync --traces $T/decode_b256.jsonl
```

The holon worker imports Holon from this checkout (`run.py` puts `core/`, `std/`, `plugins/` first on its path).
Run one `run.py` per host at a time: both baselines bind local port 2333 for their process group, and the
rounds are meant to have the GPU to themselves (check `nvidia-smi` first).

## First results (RTX A5000, 2026-10-07)

Holon at commit 826e467 (E4): **eager, depth 0** — no CUDA graphs, no overlap — against mini-sglang's defaults, so
the gap is expected: these are baseline numbers for the harness, not a verdict on the design. 2 ABAB rounds each,
GPU idle before every run; pooled over rounds. Evidence: `docs/dev/evidence/bench_{decode,agent,cpu_step}_rtx-a5000_2026-10-07.json`.

**Decode throughput, Qwen3-8B bf16, prompt 256 + output 256** (acceptance §3.4-2: within 10% of mini-sglang)

| batch | Holon decode tok/s | mini-sglang decode tok/s | Holon / mini-sglang | Holon TPOT p50 | mini-sglang TPOT p50 |
|---|---|---|---|---|---|
| 1 | 19.5 | 41.6 | 0.47 | 51.4 ms | 24.1 ms |
| 8 | 161.3 | 315.7 | 0.51 | 49.6 ms | 25.3 ms |
| 64 | 1289.3 | 2047.0 | 0.63 | 53.1 ms | 34.0 ms |

mini-sglang's step at batch 1 (24 ms) is near the weight-read floor (16.4 GB at ~768 GB/s ≈ 21 ms); Holon's ~47–52
ms is host-bound (see CPU time below), flat from batch 1 to 64. Holon's two rounds differed by ~13% (47.8 vs 55.0 ms
TPOT at batch 1) — a host-bound engine feels host noise; mini-sglang's rounds agreed within 0.2%.

**Mixed agent trace, Qwen3-8B** (126 requests over 24 sessions; acceptance §3.4-2: TTFT/TPOT within 10%)

| engine | TTFT p50 / p90 / p99 ms | TPOT p50 / p90 / p99 ms | out tok/s |
|---|---|---|---|
| Holon | 130.5 / 271.7 / 458.1 | 49.4 / 54.9 / 57.4 | 64.8 |
| mini-sglang | 109.0 / 235.1 / 458.3 | 27.4 / 29.9 / 33.4 | 71.0 |

The trace is arrival-bound (output tok/s close for both); TTFT p50 is +20% and TPOT p50 +80% for Holon.

**Host CPU time per decode step at batch 256** (acceptance §3.4-3: ≤ nano-vllm's). Qwen3-0.6B, prompt 256 +
output 256, `--blocking-sync`: Qwen3-8B cannot hold 256 sequences on 24 GB (nano-vllm's 256-token KV blocks alone
would need 9.6 GB), and with CUDA graphs the baseline's host cost does not depend on model size.

| engine | CPU ms/step p50 (mean) | wall ms/step p50 | decode tok/s |
|---|---|---|---|
| Holon | 37.7 (39.7) | 39.4 | 6175 |
| nano-vllm | 2.8 (2.4) | 25.3 | 10059 |

Holon's step is CPU work end to end (eager launches plus host-side input preparation), ~13× nano-vllm's; this is the
gap E5/E6 (overlap, CUDA graphs) and §3.4-3's "move per-token input prep to GPU kernels" target.
