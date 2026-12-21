# Holon v0.3.0

The third feature release, and the first on PyPI: `pip install holonlm` brings Holon with its native modules prebuilt
for SM 86, 89 and 120, with no CUDA toolkit and no build step. Two new models serve: Qwen4-35B-A3B (offloaded on the
16 and 24 GB cards, resident on the RTX 5090, at its native 262,144 tokens) and Muse Glimmer 1.5 30B (dense, with the
DFlash2 drafter in the RTX 5090's lock). Qwen4-35B-A3B's locks are built for an agent that runs subagents. The sampler
was reworked: a sampled request now draws the same tokens alone, in any batch and run to run. Speculative locks can
keep a second draft length for requests at temperature 1 and above. Everything in [v0.2.0](RELEASE_NOTES_v0.2.0.md) is
kept: a plugin, flag or command of v0.2.0 still works (Upgrade notes).

The core grows from 5,281 lines (v0.2.0) to 5,901 of its 6,000-line cap (`scripts/ci/check_core_loc.py`). The plugin
ABI goes from 1.8 to 1.15, each step additive, so plugins declaring `core_abi = ">=1.0,<2.0"` load unchanged
(`core/abi.txt`).

## What's new since v0.2.0

- **pip packages** ([docs/dev/v1-pip.md](../dev/v1-pip.md)).
  - `pip install holonlm` installs the `holon` command, the locks and every pinned dependency. Three add-ons carry
    the prebuilt native modules, one per SM: `holonlm-cuda-sm86`, `holonlm-cuda-sm89` and `holonlm-cuda-sm120`.
    `holonlm` depends on all three (pip has no GPU markers), about 155 MB together (§2).
  - The core's distribution is renamed `holonlm-core`; `holonlm-std` and `holonlm-plugins` complete the set. All seven
    share one version. There are no sdists.
  - A host without a C compiler or Python headers, with another torch build, or with a GPU of another SM is refused
    at start with the fix to apply (README, "pip").
  - The `Dockerfile` now installs from the wheels: no toolkit and no prebuild in the image (≈ 7.0 GB, against
    ≈ 14.8 GB for v0.2.0's).
- **Qwen4-35B-A3B** (`models.qwen4_exp`, [docs/dev/v1-qwen4-35b.md](../dev/v1-qwen4-35b.md)). unsloth's UD-Q4_K_XL,
  text only, with the MTP head in the file (no separate pack).
  - Locks on all four cards. The RTX 5080, RTX 4090 and RTX 3090 offload the experts; the RTX 5090 keeps them
    resident. Every lock keeps the PLE table and the token embeddings in pinned host RAM.
  - **Agent locks** ([docs/dev/v1-qwen4-agents.md](../dev/v1-qwen4-agents.md)): two sequences (four on the RTX 5090)
    and an 8 GiB host state tier, so an agent's conversations resume at their last prompt's end instead of re-reading
    it. A new benchmark replays an agent with subagents (`bench/agent_bench.py`,
    [docs/dev/v1-agent-bench.md](../dev/v1-agent-bench.md)).
  - **MTP with prompt lookup** (`drafters.hybrid`, `std.spec.cost_k`,
    [docs/dev/v1-qwen4-lookup.md](../dev/v1-qwen4-lookup.md)). MTP drafts, and a lookup into the request's own context
    takes a row over where the reply copies it, up to six tokens a step. The RTX 5090's lock drafts with it; on the
    other cards it is an opt-in (Options). `bench/edit_trace.py` is a new edit-heavy trace over public code.
  - **Long context** ([docs/dev/v1-long-context.md](../dev/v1-long-context.md),
    [docs/dev/v1-arena-tables.md](../dev/v1-arena-tables.md)). Every lock serves 262,144 tokens. The RTX 5090 keeps
    the KV in VRAM (`qsa.kv=device`); the other cards stream it from host RAM (`qsa.kv=host`, 16,192 B a token). On the
    offload cards, QSA's context tables live in the expert cache's memory and take expert slots only while a long
    request needs them.
  - **Draft and start** ([docs/dev/v1-draft-start.md](../dev/v1-draft-start.md)). The locks moved to the hub file's
    newer upload, whose MTP head drafts better. The RTX 5090, 5080 and 3090 draft from an 85,457-token vocabulary
    subset (`mtp.vocab`).
  - **Shared-prefix warm.** When subagents start together, the server prefills their shared system and tools prefix
    once, before their first turns read it from the cache (`http.warm_prefix`, from 4,096 tokens).
  - **Graph memory** ([docs/dev/v1-graph-mem.md](../dev/v1-graph-mem.md)). The start prices its CUDA graphs at what
    they hold and captures every graph at start, none while serving. Forward and tail graphs are split.
  - **Benchmarks against Strata** through NeMo Evaluator Launcher, one config for both engines
    ([docs/dev/v1-qwen4-evals.md](../dev/v1-qwen4-evals.md)).
- **Muse Glimmer 1.5 30B** (`models.muse_glimmer`, GGUF, text only,
  [docs/dev/v1-muse-glimmer.md](../dev/v1-muse-glimmer.md)).
  - unsloth's UD-Q4_K_XL, locked on the RTX 5090, RTX 4090 and RTX 3090. It does not fit the RTX 5080 (14.6 GiB of
    weights).
  - New parts: sliding-window paged prefill for every KV layout, the sandwich-norm block, a separate attention
    gate, NoPE layers, and the `inkling2` pre-tokenizer with BOS from the file.
  - Its chat protocol is parsed for OpenAI and Anthropic clients: reasoning, commentary, `atem` tool calls and the
    reasoning effort.
  - **DFlash2 in the RTX 5090's lock** (the doc's D12). The drafter is fetched from the hub with the model: a bare
    `holon serve unsloth/Muse-Glimmer-1.5-30B-GGUF` starts with it on. The 24 GB cards keep plain locks; the drafter
    stays available there by flag, at the cost of context.
  - The load now gathers a quantized linear's parts on the host and moves them to the device once (std.ops). This
    removed 1.50 GiB of freed-but-unreturned device memory on Muse. Before it, Qwen3-8B held 0.34 GiB of such holes
    and Qwen3-30B-A3B 0.29 (§5).
- **The sampler** ([docs/dev/v1-sampling-scan.md](../dev/v1-sampling-scan.md)).
  - A sampled row's cumulative sum ran through a scan whose fp32 order followed the GPU's timing when a chunk held one
    row. A request at temperature 1 could then take different paths run to run (5 paths in 12 runs on Qwen4-35B-A3B).
    `std.sampling` now has its own Triton row scan and draw: a row's bits are the same alone, in any chunk and run to
    run.
  - The draw never picks a token without mass, which a non-monotone fp32 scan allowed.
  - Each row takes its own path. A plain sampled row beside a filtered one (top-k, top-p, min-p) now draws as it
    would alone.
  - Chunks are sized by element count, so a drafter's verify tail holds less graph memory.
  - Temperature bounds (merge `c630d95a`, and `std.sampling`). The HTTP schemas refuse a temperature above fp32's
    largest value: one such request used to fail the step for every request. A temperature below 1e-5 is greedy, as
    0 is; before, 1e-38 overflowed to a NaN law.
- **Per-temperature fixed k** (`std.spec.fixed_k`, [docs/dev/v1-per-temp-k.md](../dev/v1-per-temp-k.md)).
  - `spec.k` takes an optional second table for steps whose requests all sample at temperature 1 or above:
    `--plugin-options 'spec.k=3;t1=2'`. A step with any request below temperature 1 takes the first table, so
    greedy and low-temperature requests never change.
  - The tune's `k-t1` stage decides per lock. It declines a candidate that shortens the served context, holds fewer
    full-length requests, or slows greedy decode below a floor.
  - The extra verify width costs device memory: expert-cache slots on an offload lock, paged KV elsewhere.
- **bounded's speculation judgements** (`holon_judge bounded`, `judge/holon_judge/bounded.py`;
  [docs/dev/v1-muse-glimmer.md](../dev/v1-muse-glimmer.md) R9). Speculation against plain decoding is judged twice:
  (1) one sequence at a time against plain at one sequence, the strict check; (2) the batched arms against the worst
  plain batch class (one sequence, `max_seqs`, and every session at once). On Muse Glimmer a row's logits round
  differently with the batch mix, which moved the old single comparison past its bound with no defect found.
- **Serve fixes** ([docs/dev/v1-serve-fixes.md](../dev/v1-serve-fixes.md), v1-draft-start's K5).
  - Host pools are faulted in before page-locking. Where transparent huge pages defragment on fault, a Qwen4-35B-A3B
    offload start took 1,495–1,647 s to ready; it now takes 86–98 s.
  - A card without its own lock borrows the same SM's lock whose VRAM fits, nearest first. An RTX PRO 6000 now
    borrows the RTX 5090's lock, not the RTX 5080's offload lock. Every lock records its card's VRAM.
  - A lock pinning other code than is installed is served unverified, starting once, instead of being skipped.
  - A model larger than the card with no lock offloads its experts where the model supports it. An out-of-memory at
    load reaches the memory spill.
  - SIGTERM, or a killed launcher, during the engine's start now stops the engine.
  - Chat and Responses usage report reasoning tokens.
  - A cached start replays its warm-up, so no kernel module loads inside a request. Kernels compile in parallel at a
    first start.
- **Locks and process.**
  - The experts' q8_1 input and native FP4 copy each have their own buffer, fixing a write-during-read race found in
    the short-prompt decode work, bundle C ([docs/dev/v1-decode-path.md](../dev/v1-decode-path.md)).
  - `scripts/ci/check_locks.py --release` refuses an environment installed from another tree.
  - The default test suite runs in 0.75× the time it took before the suite speed fix.

## Supported GPUs and models

| GPU | memory | SM | lock class |
|---|---|---|---|
| RTX 5080 | 16 GB | 120 | `rtx-5080` |
| RTX 4090 | 24 GB | 89 | `rtx-4090` |
| RTX 5090 | 32 GB | 120 | `rtx-5090` |
| RTX 3090 | 24 GB | 86 | `rtx-3090` |

Architectures:
- Qwen3, Qwen3-MoE and the Qwen3.5 hybrid (which also serves Qwen3.8), from HF safetensors or GGUF;
- Qwen3.8-Flash-Next and Qwen4-35B-A3B (GGUF, text only, with their MTP heads);
- GLM-5.3-Flash (GGUF, text only, its MTP head unused);
- Muse Glimmer 1.5 (GGUF, text only).

The recommended file per card and its lock (`holon models` lists them for the card it runs on):

| model file | RTX 5080 | RTX 4090 | RTX 5090 | RTX 3090 |
|---|---|---|---|---|
| Qwen3-8B bf16 | does not fit | ✓ | ✓ | ✓ |
| Qwen3-8B Q4_K_M | ✓ | ✓ | ✓ | ✓ |
| Qwen3-8B UD-IQ3_XXS | ✓ | borrowed | borrowed | borrowed |
| Qwen3-8B NVFP4 | ✓ | ✓ | borrowed | borrowed |
| Qwen3-8B FP8 | ✓ | ✓ | borrowed | not served (SM 89+) |
| Qwen3-30B-A3B UD-IQ3_XXS | ✓ | borrowed | borrowed | borrowed |
| Qwen3-30B-A3B Q4_K_M | ✓ offload | ✓ | ✓ | ✓ |
| Qwen3-30B-A3B NVFP4 | does not fit | ✓ | borrowed | borrowed |
| Qwen3-30B-A3B-Instruct-2507 MXFP4_MOE | does not fit | ✓ | borrowed | borrowed |
| Qwen3.8-27B UD-IQ3_S | ✓ KV tier | borrowed | borrowed | borrowed |
| Qwen3.8-27B UD-Q4_K_M | does not fit | ✓ | ✓ KV tier | ✓ |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS | ✓ offload, MTP | borrowed | borrowed | borrowed |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_S | borrowed | borrowed | ✓ offload, MTP | borrowed |
| GLM-5.3-Flash Maya-S-v2 IQ2_XXS | ✓ offload | borrowed | ✓ offload | borrowed |
| **Qwen4-35B-A3B UD-Q4_K_XL** | ✓ offload, MTP, KV tier | ✓ offload, MTP, KV tier | ✓ MTP + lookup, KV tier | ✓ offload, MTP, KV tier |
| **Muse Glimmer 1.5 30B UD-Q4_K_XL** | does not fit | ✓ | ✓ DFlash2 | ✓ |

- **✓:** this card's lock, written and verified on this card.
- **borrowed:** another class's lock, applied unverified: the same SM's whose VRAM fits first, nearest VRAM first.
  Its settings apply as they are and its kernel pins become preferences.
- Other checkpoints of these architectures serve with defaults.
- The README's table gives each file's hub repository.

Context served by each lock (README, Known limitations):
- Qwen4-35B-A3B: 262,144 on every card.
- Muse Glimmer 1.5: 262,144 on the RTX 5090 and RTX 3090, 131,072 on the RTX 4090.
- Qwen3.8-27B: 49,152 (40,960 on the RTX 5080).
- Qwen3.8-Flash-Next, GLM-5.3-Flash and the RTX 5080's Qwen3-30B-A3B offload lock: 33,792.
- The other 8B and 30B locks: 8,192 or 16,384.
- Without a lock: min(the model's trained context, 32,768).

Host RAM the new locks pin (README, Host RAM):
- Qwen4-35B-A3B on the RTX 5080, 4090 and 3090: 39.4 GiB (experts, PLE table and token embeddings 31.4 GiB; the state
  tier 8 GiB), plus the streamed KV, ≈ 3.95 GiB at 262,144 tokens. 64 GB of RAM for full speed.
- Qwen4-35B-A3B on the RTX 5090: 19.0 GiB (PLE table and token embeddings 11.0 GiB; the state tier 8 GiB).
- With less RAM the tier takes what is left down to its floor, and the PLE table can be read from the model file.

## Results

Ratios are Holon's advantage: above 1, Holon is faster. Every number comes from the record cited beside it. The full
tables, losses included, are in the README's Performance section and the documents cited.

- **Muse Glimmer 1.5 against llama.cpp `e922afc6`**, same file and card, at the locks (`bench/llama_bench.py`, 3
  rounds; [docs/dev/v1-muse-glimmer.md](../dev/v1-muse-glimmer.md) §8). Bars: 1.0 for decode, 0.9 for prefill. Every
  cell passes.

  | card | pp512 | pp512 @ d8192 | tg128 | tg128 @ d8192 |
  |---|---|---|---|---|
  | RTX 5090 | 1.068 | 0.998 | 1.085 | 1.100 |
  | RTX 3090 | 0.968 | 1.043 | 1.053 | 1.118 |
  | RTX 4090 | 1.064 | 1.058 | 1.032 | 1.058 |

  - Decode at the locks: 94.8 tok/s on the RTX 5090, 50.5 on the RTX 3090, 50.8 on the RTX 4090.
  - Serving on the RTX 4090 against `llama-server` (greedy): TPOT p50 19.6 ms against 20.8 at batch 1 and 23.8
    against 27.6 at batch 8; on the agent trace TPOT p50 21.3 against 28.9 ms and TTFT p50 151 against 309 ms (§8).
  - On 72 hard task items (greedy), Holon answered 71 and llama.cpp 71 on the RTX 5090 (§1, 2(f)).
- **Muse Glimmer 1.5 with DFlash2 on the RTX 5090** ([docs/dev/v1-muse-glimmer.md](../dev/v1-muse-glimmer.md)
  D12). Against the plain lock at the server's default sampling, over 12 chat and code prompts, 3 ABBA rounds:
  single-stream TPOT 2.26× (95% CI [1.92, 2.62]; 10.65 → 5.09 ms), 3.11 tokens a verify. Chat 1.90×, code 2.61×. At
  the file's sampling (top_p 0.95, top_k 64): 2.35×. The rule, fixed before measuring, asked a CI lower bound of 1.20.
- **Qwen4-35B-A3B serving an agent with subagents**, against Strata `209be8e61` (96 requests, 1.18M prompt tokens, 3
  rounds; README, [docs/dev/v1-qwen4-agents.md](../dev/v1-qwen4-agents.md) §9). Wall time, medians:

  | card | Holon | Strata's fastest arm | per round, Holon / Strata |
  |---|---|---|---|
  | RTX 5080 | 149.6 s | 175.6 s | 0.852–0.860 |
  | RTX 4090 | 143.6 s | 169.5 s | 0.846–0.854 |
  | RTX 3090 | 174.9 s | 198.9 s | 0.867–0.885 |
  | RTX 5090 | 91.1 s | 110.1 s | 0.826–0.827 |

  Holon wins by recomputing less. The earlier one-sequence locks took 294 / 256 / 165 s on the RTX 5080 / 4090 / 5090
  ([docs/dev/v1-agent-bench.md](../dev/v1-agent-bench.md)).
- **Qwen4-35B-A3B against Strata**, batch 1, 1K / 4K / 32K, 3 rounds (README;
  [docs/dev/v1-qwen4-35b.md](../dev/v1-qwen4-35b.md) §12). Bars: 1.0 for decode, 0.9 for prefill.
  - RTX 5080: every cell met its bar (decode with MTP 1.038–1.179).
  - RTX 5090: prefill 1.056–1.445; decode drafting off 1.034–1.040; MTP decode 0.924–0.959 at 1K / 4K (Recorded
    shortfalls).
  - RTX 4090 and RTX 3090: prefill ahead in every cell; decode below Strata's CPU-assisted default in some cells
    (Recorded shortfalls).
  - At long context on the RTX 5090 (262,144-token lock, KV in VRAM), against Strata's long-context settings at 65,536
    / 131,072 / 253,952 tokens: prefill 1.17 / 1.18 / 1.17 drafting off; decode with MTP 1.137 / 1.152 / 1.099 at this
    version.
- **Qwen4-35B-A3B's drafting** against each card's previous Qwen4 lock (k = 2, the full vocabulary, the file's
  earlier upload; MTP decode, 1K / 4K / 32K; README,
  [docs/dev/v1-draft-start.md](../dev/v1-draft-start.md) §11): RTX 5090 1.123 / 1.045 / 1.104, RTX 4090 1.035 /
  1.138 / 1.148, RTX 5080 1.106 / 1.128 / 1.136, RTX 3090 1.056 / 1.082 / 1.134.
- **Replies that copy their context** (`bench/edit_trace.py`; [docs/dev/v1-qwen4-lookup.md](../dev/v1-qwen4-lookup.md)
  §11). The hybrid over MTP alone, trace mean: 1.34 / 1.37 on the RTX 5090 (rewrites 1.94–1.95), 1.20–1.36 on the
  other cards. On the RTX 5090 a rewrite decodes at 906 tok/s, against MTP's 466 and Strata's 845 with its lookup.
- **Qwen4-35B-A3B's answers against Strata** (thinking on, 65,536 tokens;
  [docs/dev/v1-qwen4-evals.md](../dev/v1-qwen4-evals.md) §9). AIME 2026 (30 × 64): 90.62 against 90.10, +0.52 [95% CI
  −0.31, +1.56], equivalent within ± 5 points. LiveCodeBench v6 (454 × 8): 71.67 for Holon; on the 371 problems Strata
  finished, 72.71 against 71.90, equivalent within ± 3 (partial). Provisional: the length cap stops 7–15% of replies
  on both engines.
- **Shared-prefix warm** (README, Claude Code; `docs/dev/evidence/edge_k6_rtx-a5000_2026-12-15.json`). On an RTX A5000
  at the RTX 3090's Qwen4-35B-A3B lock, four first turns sharing a 16K-token prefix get their first tokens in 6.9 s
  instead of 13.7 s. The agent bench's trace runs 0.7–3.2% faster.
- **The sampler** ([docs/dev/v1-sampling-scan.md](../dev/v1-sampling-scan.md) §5, on an RTX A5000). A sampled verify
  pass's extra cost over greedy at k 3: 0.60 → 0.20 ms at temperature 1, and 1.27 → 0.56 ms at temperature 0.7 with
  top-p 0.9. Greedy passes are unchanged. With overlap on, 30 back-to-back runs at temperature 1 gave one path (before:
  3 paths in 6).
- **Per-temperature fixed k** on the RTX 4090's Qwen4-35B-A3B lock, before adoption
  ([docs/dev/v1-per-temp-k.md](../dev/v1-per-temp-k.md) §8–§9): at temperature 1, k = 2 over the shipped k = 3 is
  ×1.054 [1.038, 1.067] on held-out seeds, and ×1.032 with top-p 0.9. Greedy decode measured 1.00053 of the lock's.
  - The tune's `k-t1` stage then adopted `spec.k` `"3;t1=2"` on three locks
    (`docs/dev/evidence/k_t1_tune_2026-12-20.json`):

    | lock | temperature-1 gain | expert cache paid |
    |---|---|---|
    | Qwen4-35B-A3B, RTX 4090 | ×1.0497 | 90 MiB |
    | Qwen4-35B-A3B, RTX 5080 | ×1.0352 | 38 MiB |
    | Qwen3.8-Flash-Next IQ2_XS, RTX 5080 | ×1.0411 | 11.6 MiB |

  - It adopted nothing on Qwen4-35B-A3B on the RTX 3090 or Qwen3.8-Flash-Next IQ3_S on the RTX 5090; those locks keep
    their `spec.k` (commit `e3d89dfe`).
- **Graph memory** ([docs/dev/v1-graph-mem.md](../dev/v1-graph-mem.md) §11). Qwen4-35B-A3B's expert cache grew by
  155 MiB on the RTX 3090, 149 on the RTX 4090 and 79–91 on the RTX 5080; the RTX 5090's pools by 79–98 MiB. Decode
  0.998–1.004 of before.
- **pip install** at this release ([docs/dev/v1-pip.md](../dev/v1-pip.md) D12;
  `docs/dev/evidence/pip_acceptance_2026-12-21.txt`). The wheels of `wheels.yml` run 50711648334, served from a pip
  install with no CUDA toolkit on the RTX 3090, RTX 5080 and RTX 5090:
  - every lock current; the 8B Q4_K_M lock and Muse Glimmer 1.5's (RTX 5090 and 3090) answer;
  - 22 of 24 snapshot traces byte-identical to the locks'. The other two, Qwen3.8-27B's and Qwen4-35B-A3B's on the
    RTX 3090, ran on another RTX 3090 desktop than the locks' (Known limitations: traces are run-identical on one
    machine); the source install there records the same two traces as the pip install;
  - decode median ratios, pip against source: 0.9999 (RTX 3090), 1.0001 and 0.9994 offloaded (RTX 5080), 1.0001
    (RTX 5090);
  - a first start compiles Triton's kernels only, as a source install's does: serving after 47–64 s cold, 17–26 s
    warm;
  - `pip install` 66–89 s, `uv pip install` 11–15 s; the first answer ≈ 2–2.5 minutes after a `pip install` starts.
  - On the RTX 4090 only the clock-independent part ran, on a thermally throttled card that was then lost: no toolkit,
    every lock current, both smoke answers, the installs; its traces, speed and first start were not measured at this
    release (Known limitations). The wheels' RTX 4090 modules pass the SASS gate against the locks' image.
- **Release checks** (`docs/dev/release.md` §22). Bars (`bench/bars.py`, 3 rounds), Holon against `llama-bench` at the
  gate pin `cbe28bb3`, ≥ 0.8 at pp512 and tg128, depth 0 and 8192: every cell passes on the RTX 3090 (3 cells, lowest
  0.988), RTX 5080 (4 cells, lowest 0.908) and RTX 5090 (3 cells, lowest 0.926); the upstream column is llama.cpp
  `f12aaa34` (`docs/dev/evidence/bars_release-030-*`). The RTX 4090's bars were not measured (no healthy card). The
  compute-sanitizer memcheck: 0 errors on all seven kernel harnesses on all four classes
  (`docs/dev/evidence/memcheck_release-0.3.0_2026-12-21.txt`).

## Recorded shortfalls

- **Qwen4-35B-A3B's MTP decode on the RTX 5090 at 1K and 4K** is below Strata's: 0.958–0.959 / 0.924–0.925 at the
  first lock, 0.979–1.006 / 0.971–0.985 at the agent lock. A verify pass takes 5–6% longer than Strata's, all of it
  kernel time (README, "Qwen4-35B-A3B against Strata").
- **Qwen4-35B-A3B's decode on the 24 GB cards** trails Strata's default, which computes some expert misses on the CPU.
  - RTX 3090: 0.86–0.93 in every decode cell (at an earlier code).
  - RTX 4090: under the bar at 4K and 32K drafting off and at 1K and 32K with MTP.
  - Against Strata with every expert on the GPU, as Holon runs, both cards are at 0.946–1.131.
- **Bundle C, the short-prompt decode path on the 24 GB cards, closed with its bars not met**
  ([docs/dev/v1-decode-path.md](../dev/v1-decode-path.md)). None of its decode changes ship; the best set it left was
  worth ≈ 0.9% of a verify pass. Only the q8_1 race fix ships.
- **Bundle D, a verify width chosen on the device, closed at its step-0 gate with nothing built**
  ([docs/dev/v1-device-width.md](../dev/v1-device-width.md)). Greedy read ×1.0184 against a ×1.05 gate. Temperature 1
  read ×1.0492, also under it; per-temperature fixed k took its place.
- **Long requests decode slower with MTP in some cells** than before the arena tables: one request at 0.95 on the RTX
  5080 at 131,072 tokens and 0.83 / 0.89 on the RTX 4090 at 131,072 / 253,952; follow-up turns at 253,952 at 0.80
  (RTX 5080) and 0.91 (RTX 4090). Fewer drafts are accepted a pass; the cause is unproven
  ([docs/dev/v1-arena-tables.md](../dev/v1-arena-tables.md) §11).
- **Prompt lookup on the RTX 5080, 4090 and 3090** gains 1.20–1.36× on copying replies but costs some ordinary text
  6–7%, so those locks keep MTP alone. Strata's lookup gains more on edits, short edits and quotes (Holon's gain is
  0.86–0.97 of Strata's there).
- **Muse Glimmer 1.5's batch-8 longest pause** on the RTX 4090: max gap p99 148 ms against `llama-server`'s 55 (T 0)
  and 103 (T 1). The cause is staggered admission, Holon-wide (the same on Qwen3.8-27B and Qwen3-8B;
  [docs/dev/v1-muse-glimmer.md](../dev/v1-muse-glimmer.md) §8).
- **The sampler's filtered verify** costs +1.5% TPOT on Muse Glimmer with DFlash2 at 4 × 8 (an RTX A5000 A/B), the
  trade taken for a smaller graph pool ([docs/dev/v1-sampling-scan.md](../dev/v1-sampling-scan.md) §6).
- **Per-temperature k's memory is paid by every request** on a lock that adopts it, greedy ones included.
- **Qwen4-35B-A3B on the RTX 3090:** four prefill cells of the agent lock measured more than 2% below the first
  lock's record, which ran at another clock regime; the two locks measured 0.998–1.003 of each other on the same day
  (accepted; [docs/dev/v1-qwen4-agents.md](../dev/v1-qwen4-agents.md) §9).
- **`qsa.kv=host` takes ≈ 0.14–0.2 GB of host memory outside the pools**, not yet known to be fixed
  ([docs/dev/v1-long-context.md](../dev/v1-long-context.md) §11, acceptance 6(c)).
- **Graph memory on the RTX 5080:** Qwen4-35B-A3B's cache grew by 79–91 MiB against a 100 MiB bar (accepted).
- **Qwen4-35B-A3B's benchmarks are provisional:** the length-cap gate fails on both engines, and Strata's
  LiveCodeBench run is partial.

## Known limitations and follow-ups

- **Model and memory.** One GPU per server. Offload covers a MoE model's experts (and Qwen3.8-Flash-Next's and
  Qwen4-35B-A3B's PLE tables and token embeddings); the rest of the model and its KV cache must fit the card.
- **Host RAM is pinned** for the server's lifetime. The budget is read from `MemAvailable` and a cgroup v2 limit: under
  cgroup v1, or with ZFS, pass `--host-memory`. A desktop's systemd-oomd may kill a server whose host runs short
  regardless.
- **Host memory placement relative to the GPU is not controlled.** Host pools land where the first touch puts them.
  On an RTX A5000 a placement far from the GPU cost 3.3–3.4% of k = 2 decode. The fix, placing each host pool near
  the GPU in `platform.host_memory`, needs ≈ 20–25 core lines and is not built
  ([docs/dev/v1-decode-path.md](../dev/v1-decode-path.md) §9).
- **Offload locks serve one sequence** (`max_seqs` 1), Qwen4-35B-A3B's two: concurrent requests wait their turn.
- **A reply's end can wait one prompt step** when a one-sequence lock's reply ends at `max_tokens`, or a constrained
  reply ends, while a request waits (0.68–0.74 s on an RTX A5000 at the RTX 3090's Qwen4-35B-A3B settings; deferred).
- **Speculation is bounded, not bitwise.** The verify width moves a logit's last bits, so a reply can part from plain
  greedy decoding's at a near-tie. On the RTX 5090's Qwen4-35B-A3B lock, turning speculation off changed the reply on
  all 18 spans measured. `holon_judge bounded` judges it within bounds.
- **Batch invariance is not built** (Holon-wide): a row's logits depend on which rows share its step.
- **Speculation is off** in every lock but Qwen3.8-Flash-Next's, Qwen4-35B-A3B's and Muse Glimmer 1.5's on the RTX
  5090. GLM-5.3-Flash's MTP head is unused.
- **Muse Glimmer 1.5.**
  - No RTX 5080 lock: no published quantization of ≈ 13 GB or less.
  - The RTX 4090 lock serves 131,072: it was tuned on an ECC-on card. 262,144 on an ECC-off card is a follow-up.
  - DFlash2 is in the RTX 5090's lock only. On 24 GB it would cut the context to 131,072 or less; `--max-draft-tokens
    7 --slots drafter=drafters.dflash draft_policy=std.spec.fixed_k verifier=std.spec.rejection --plugin-options
    spec.k=7 dflash.path=<the drafter's GGUF>` turns it on.
  - The drafter drafts at k 7 for every temperature: no `t1` table until the tune has a corpus in Muse's tokenizer.
  - Not served: the vision tower and video, the NVFP4 GGUF (refused at load), the HF safetensors checkpoints. Q8_0
    is not verified.
  - It has no reasoning-off switch: a request without reasoning gets the lowest effort.
  - AIME 2026 and RULER against llama.cpp were not run.
  - Its longest pauses with DFlash2 were not measured.
- **Request sampling defaults from the file are not read**, for every GGUF model. A client that sends only a
  temperature samples with no top-p or top-k. Supplying them is an ABI change.
- **Per-temperature k covers temperature 1 and above only.** A class for lower temperatures is a follow-up.
- **Qwen4-35B-A3B.** The vision tower (`mmproj-*.gguf`) is not served. A file from the hub's earlier upload is a
  superseded build: `holon serve unsloth/Qwen4-35B-A3B-GGUF` serves the newer one, and a pinned earlier revision is
  served its old lock unverified.
- **Bursts.** Holon's first step takes the first one or two requests of a burst and admits the rest a chunk a step.
  Coalescing a burst into the first step is a follow-up.
- **Context.** Without a lock a model serves min(its trained context, 32,768). Qwen3.8-Flash-Next's KV stays in VRAM
  at 33,792.
- **Structured output on Qwen3.8-Flash-Next is unverified:** its locks select no grammar processor.
- **A long prompt stalls the streams already decoding** on every 8B and 30B lock (`chunk_with_decode` 0).
  `--chunk-with-decode 512` mixes them.
- **Grammar runaways.** Under a grammar an output can run on until `max_tokens`. Set `max_tokens`.
- **GLM-5.3-Flash's mode (ii) is not a lock**, and at 64 GiB its decode stays under Project Maya's at 4K and 32K.
- **Traces are run-identical on one machine**, not across machines.
- **M0.6's low-precision files** run with borrowed, unverified locks on the RTX 5090 and RTX 3090.
- **The RTX 4090 at this release.** No healthy RTX 4090 was free for the release's checks: its pip install's traces,
  speed and first start, and its bars, were not measured (its smoke, install and memcheck passed). Its locks were last
  verified at the propagation round, on the same code.
- **pip.** Linux x86-64, CPython 3.12 and SM 86, 89 or 120 only; another GPU needs the source install. The three
  add-ons are downloaded on every install. An upgrade from a published release is not yet tested.
- **No authentication:** do not expose the server beyond a trusted network.
- **Stop the server before a `git pull`** on a source install: it is editable.

## Locks

There are 34 current lock histories, against v0.2.0's 27. Four more, Qwen4-35B-A3B's histories for the hub file's
earlier upload, are kept as superseded.

| card | locks |
|---|---|
| RTX 3090 | 6 |
| RTX 4090 | 10 |
| RTX 5080 | 10 |
| RTX 5090 | 8 |

- New: Qwen4-35B-A3B on all four cards and Muse Glimmer 1.5 on the RTX 5090, 4090 and 3090. Both models' locks are
  judged by L2 in its reference form (bf16 references recorded on an RTX PRO 6000).
- The last shared round (commit `e3d89dfe`, merge `3b8fe9ba`) carried the 31 outdated locks to this release's code
  (the sampler rework, per-temperature k, Muse Glimmer's core lines), each snapshot trace byte-identical over 3 runs,
  so no L2 ran. No runtime code changed after it. It adopted `spec.k` `"3;t1=2"` on three of them.
- Muse Glimmer 1.5's RTX 5090 `2.lock` adds DFlash2 to `1.lock`'s settings, at 262,144 tokens and `max_seqs` 4.
- At the release: `scripts/ci/check_locks.py --release` passes, and the pip install's traces are byte-identical on
  the classes it ran on but for the two of the RTX 3090 above (Results, pip install); the RTX 4090's were not run.
- The wheels were built at `39c7aa1b`; the tag adds documentation, evidence and a test harness fix, no packaged file.

## Upgrade notes

- **No v0.2.0 interface is removed.** Every `holon serve` flag and every plugin option of v0.2.0 remains. New options:
  `qsa.kv`, `qsa.cache_tokens`, `http.warm_prefix`, `mtp.vocab`, `spec.cost`, and the `t1` part of `spec.k`.
- **Sampled outputs change.** The sampler draws from a new scan, so a seeded request at temperature above 0 can give
  other tokens than v0.2.0 did, where a draw sits an ulp from a boundary. Greedy tokens are not affected.
- **Temperatures out of range are refused.** A request with a temperature above fp32's largest value gets a 400 from
  every API. `Engine.add` refuses an out-of-range temperature, top-p or min-p.
- **The first start after upgrading warms up in full once:** the warm-up cache's marker is new (README, First start).
- **Qwen4-35B-A3B's locks name the hub file's newer upload.** `holon serve unsloth/Qwen4-35B-A3B-GGUF` fetches it.
- **Borrowing changed.** A card without its own lock now takes the same SM's lock whose VRAM fits, nearest first.
  An outdated lock is served unverified instead of skipped.
- **Muse Glimmer 1.5's RTX 5090 lock fetches its drafter** from the hub on first start. Offline, or if the file was
  re-uploaded, it serves without the drafter and warns.
- **pip.** Use a venv without extra package indexes: `holonlm` pins torch 2.11.0 for CUDA 13.0 and every other
  package to the versions the locks were verified with. A `+cu128` or `+cpu` torch is refused with the command that
  replaces it.
- **The Docker image** installs the wheels. To build v0.2.0's source image, use the v0.2.0 tag's `Dockerfile`.

## Install

Linux x86-64, an NVIDIA driver for CUDA 13.0 (R580 or newer), CPython 3.12 with its headers and a C compiler. No CUDA
toolkit is needed. On Ubuntu 24.04:

```bash
sudo apt install python3.12-venv python3.12-dev build-essential
python3.12 -m venv ~/holon && . ~/holon/bin/activate
pip install holonlm
holon serve unsloth/Qwen3-8B-GGUF
```

With uv, whose Python brings its own headers:

```bash
uv tool install --python 3.12 holonlm
holon serve unsloth/Qwen3-8B-GGUF
```

The install downloads about 3.2 GB (torch and its CUDA 13 libraries) and takes about 6.1 GB on disk
(`docs/dev/evidence/pip_acceptance_2026-12-21.txt`).

From source (the CUDA 13 toolkit, gcc / g++, git and [uv](https://docs.astral.sh/uv/)):

```bash
git clone --branch v0.3.0 https://github.com/mxinO/holon.git holon && cd holon
uv sync --frozen
uv run holon prebuild
uv run holon serve unsloth/Qwen3.8-27B-GGUF
```

Docker, from PyPI: `docker build -t holon - < Dockerfile`. The README has the rest: the image's options,
Qwen3.8-Flash-Next's MTP pack, the clients, Claude Code and the options.
