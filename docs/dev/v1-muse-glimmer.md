# v1 — Muse Glimmer 1.5 (30B, dense) on Holon, compared with llama.cpp

Status: **closed (text-only v1), 2026-12-20; the drafter follow-up done the same day.** Delivered:
`models.muse_glimmer` serves UD-Q4_K_XL text-only with its chat protocol parsed for OpenAI and Anthropic clients,
locked on the RTX 5090, RTX 4090 and RTX 3090, every speed bar against llama.cpp met on each card (§1). The DFlash2
drafter passed D12's rule on the RTX 5090 (2.26× single-stream TPOT) and drafts in its lock (`3e5cc279`); the 24 GB
cards keep their plain locks, the drafter there costing context (D12). Deferred (§9): 262,144 on an ECC-off RTX 4090
(none available), D9's NVFP4 GGUF (refused at load) and Q8_0 (not verified), 2(g). Design rev 4, panel clean (§11);
the coordinator's rulings recorded in place, marked "coordinator".

**Scope.** Serve `unsloth/Muse-Glimmer-1.5-30B-GGUF` (revision `29b3d2c34632b7d5f2df1a915c00cba1657d00b2`) text-only
on single consumer cards: UD-Q4_K_XL locked on the RTX 4090, RTX 3090 and RTX 5090; NVFP4 and Q8_0 load and are
measured, not locked (D9, D16); the RTX 5080 once a quant of ≤ ≈ 13 GB is published (D11). Its chat protocol
(recipients, reasoning, `atem` tool calls, reasoning effort) is parsed by the server as Holon parses its other
models'. Decode and prefill are compared with llama.cpp on the same file and card. The DFlash2 drafter in the
repository is in scope (coordinator, after step 0's N1): served by `drafters.dflash`, measured, and in the RTX 4090
and RTX 5090 locks if Holon's own measurement passes D12's rule; the vision tower is not served (§9). As delivered
(the status line): NVFP4 and Q8_0 deferred (§9), and the drafter in the RTX 5090's lock only (D12).

**Builds on** Qwen3.8-27B's dense GGUF serving (`models.qwen3_5`, paged KV, the KV tier, locks), GLM's GGUF-only
recipe and its host-capable token table (`models.glm5_next`, `std.tiered.rows@1`), Qwen4's model-owned units
(`unit.qwen4_exp.ple@1`) and judge forms (llama.cpp's logits on the same file, `judge/llama_kld.py`; the reference
form, `docs/dev/v1-glm.md` D15a; the paired-bootstrap evals, `docs/dev/v1-qwen4-evals.md`), and M0.4's
`drafters.dflash`.

**References** (`file:line` below cite them; research notes, untracked: `local/tmp/muse-glimmer/spec-refs.md`,
`holon-gap-map.md`, the parsed GGUF headers, the panel's `review-{A,B,C}/`):

| Abbreviation | Reference | Version |
|---|---|---|
| **TF** | transformers `src/transformers/models/muse_glimmer/` (+ `masking_utils.py`, `generation/candidate_generator.py`) | main `71c2a8c1` (2026-12-18; last model change `6829bfa6a3`); 5.19.0 has the same math (refactors only) |
| **LC** | llama.cpp (`src/models/muse-glimmer.cpp`, `conversion/muse_glimmer.py`) | `27c7a76` (the local reference clone) |
| **LM** | llama.cpp master | `e922afc6` (2026-12-18) |
| **SG** | SGLang PR #59492 (the model's release PR, open; DFlash2) | `871b8b4` |
| **HF** | `meta-models/Muse-Glimmer-1.5-30B` (config, tokenizer, template, model card, GETTING_STARTED) | `4bc2b405` |
| **U** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `29b3d2c3` |
| **UG** | Unsloth's guide, unsloth.ai/docs/models/muse-glimmer | read 2026-12-19 |

## 0. The model

**Shape** (HF `config.json` `text_config`; the GGUF keys `muse-glimmer.*` carry the same values): hidden 6656,
52 layers, 32 query / 2 KV heads × 128, SwiGLU 19,968, vocabulary 202,048, untied embeddings, trained context
1,048,576. Layers repeat [sliding, sliding, sliding, full] × 13: 39 sliding layers (window 2048) and 13 full layers
(3, 7, …, 51). 27.85 B text parameters (25.16 B in the trunk, 2 × 1.345 B embedding and head).

**Math** (TF `modeling_muse_glimmer.py`, line for line with LC's and LM's graph; spec-refs §1–§2; reviewer A
re-verified each row):

| # | Piece | TF | GGUF form (LC converter) |
|---|---|---|---|
| M1 | embedding, then a **weightless** RMSNorm (eps 1e-5), no √d scale | `:411-422` | `token_embd` raw; the norm is in the graph (LC `:68-70`) |
| M2 | sandwich block: `x += post_attn(attn(in(x)))`, `x += post_ffn(ffn(pre_ffn(x)))`; the four norms centred `(1 + w)`, pre eps 1e-5, **post eps 1e-8** | `:349-393`, `:108-122` | `w + 1` stored (`norm_shift`, LC conv `:31-33`); post eps hard-coded 1e-8 (LC `:63`), no GGUF key |
| M3 | q, k, v, and a **separate** gate projection (6656 → 4096), all from the same normed input | `:280-296` | `attn_q/k/v`, `attn_gate` |
| M4 | q and k: one weightless RMSNorm per head (eps 1e-5), q then × 3.87; softmax scale 1/√128 | `:297, 316-317, 338` | `attn_q_norm` = 3.87 × 128 and `attn_k_norm` = 1 synthesized (LC conv `:64-76`) |
| M5 | RoPE θ 5e5 (rotate-half) on the sliding layers only; **NoPE** on the full layers (`layer_rope_theta` 0) | `:319-322, 498-499` | Q/K rows **un-permuted to the interleaved layout** on every layer (LC conv `:14-23, 58-62`): a per-head row gather of HF's rows |
| M6 | sliding mask: a query at p sees keys p − 2047 … p (2048 keys) | `masking_utils.py:91-100` | LC `p − p_k < n_swa` (`llama-hparams.h:506-518`): identical |
| M7 | per-element output gate `attn · sigmoid(gate)` before `o_proj` | `:344-345` | LC `:101-102, 132-137` |
| M8 | final RMSNorm with a **plain** weight (not centred) | `:443, 505` | stored as is (shift 0) |
| M9 | logits `20 · tanh(0.196116 · z / 20)` (multiplier, then softcap) | `:1155-1162` | `logit_scale`, `final_logit_softcapping` keys |

Every norm computes in fp32. Glimmer 1.5's text math equals 1.0's: LM's diff to LC in `muse-glimmer.cpp` is
refactors only (spec-refs §2.3).

**Files** (U; GB = 1e9; `general.architecture = muse-glimmer`):

| File | Bytes | Types |
|---|---|---|
| UD-Q4_K_XL | 15.69 | **every matrix Q4_K** incl. `token_embd` and `output` (a near-lossless re-encoding of Meta's INT4 QAT, group 256 replicated over Q4_K's sub-blocks; UG: 99.90% of codes match) |
| NVFP4 | 16.36 | matrices ggml type 40 (64-element blocks, UE4M3 per 16, E2M1) + a per-tensor f32 `<name>.scale` (≈ 7.5e-5: not a no-op); FFN `<name>.input_scale`; `token_embd` Q8_0 |
| Q8_0 | 29.61 | every matrix Q8_0 |
| `dflash-…-Q4_K_M` (+ BF16, NVFP4, Q8_0 in `dflash/`) | 1.88 | DFlash2 drafter, 2.8 B, 5 non-causal sliding layers, 8 KV heads; no embedding or head (it shares the target's) |
| BF16 (55.73), `mmproj-…` (1.66–2.06) | — | not fetched |

**Tokenizer:** GPT-2 BPE, 202,048 tokens, `tokenizer.ggml.pre = "inkling2"`: LM maps it to the GPT-4o split regex
with `ignore_merges` (LM `llama-vocab.cpp:3016-3021`); the regex is byte-identical to HF `tokenizer.json`'s, and HF
sets `ignore_merges: true`. `add_bos_token = True`, BOS 200000. LC (27c7a76) does not know `inkling2` and refuses
every U file: **the llama.cpp yardstick is LM** (D13).

**Chat protocol** (HF `chat_template.jinja`, `tokenizer_config.json` `response_template`): the prompt starts with
BOS; the generation prompt is `<|start|>assistant` and the model names the recipient:
` to=self<|message|>…<|eom|>` (reasoning), `<|start|>assistant to=commentary<|message|>…<|eom|>` (an interim
message to the user), ` to=user<|message|>…<|eot|>` (the answer), ` to=NAME<|message|><atem:function_calls>
<atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter>…</atem:invoke></atem:function_calls>` (a tool
call, one per message; parallel calls are consecutive messages joined by `<|eom|><|start|>assistant`). Generation
stops on `<|eot|>` (200008) and `<|end_of_text|>` (200001); `<|eom|>` (200007) continues the turn. Tool results are
`<|start|>tool NAME<|message|><tool_output name="NAME">…</tool_output><|eot|>`, the name resolved from
`tool_call_id` when absent. Reasoning effort `low|medium|high|xhigh` (default `xhigh`) renders as a "Reasoning
strength: 8|32|256|512." system line; any other value raises in the template; there is no reasoning-off. Tool-call
arguments must be mappings (the template raises on strings).

## 1. Goal and acceptance

**Goal.** `holon serve unsloth/Muse-Glimmer-1.5-30B-GGUF` serves the model text-only with auto defaults on the RTX
4090, RTX 3090 and RTX 5090, with reasoning and tool calls parsed for OpenAI and Anthropic clients, at least as fast
as llama.cpp on the same file and card.

1. **Model** (`models.muse_glimmer`, new, `derived_from` `models.qwen3_5`; GGUF only, D1): the U files load as
   published (UD-Q4_K_XL, Q8_0, NVFP4 (D9)); no conversion step. **Delivered** (close): UD-Q4_K_XL is the supported,
   locked file. The NVFP4 GGUF is refused at load by `std.weights.gguf`, whose message names the separate `.scale`
   tensors (D9 deferred, §9); Q8_0 is not verified (never fetched, §9).
2. **Accuracy**, by the owner's method (no fp32 runs, no full-model CPU run; bars and predictions in §4):
   - (a) **Tiny model vs transformers on the CPU:** a random tiny Muse Glimmer (TF 5.19.0, pinned, in a golden-only
     venv; committed fixtures, GLM's D2 precedent; `output_multiplier` 0.5, softcap 2, the head scaled to a logit std
     ≈ 2, window 8; every norm weight randomised, centred ones `0.3·randn` and the final norm `1 + 0.3·randn`, and
     asserted non-default, as `testing/holon_testing/glm5next_files.py:107-110` does: under TF's init every centred
     weight is 0 and a swapped norm mapping passes, reviewer C) converted by LC's own converter (interleaved Q/K,
     `w + 1` norms, synthesized q/k norms; the builder rewrites the converter's `tokenizer.ggml.pre = llama4` to the
     published `inkling2`): Holon's logits ≤ 1e-4
     of HF's, top-1 identical, one-shot, in 13-token chunks and in 24 one-token decode steps, all past the window; a
     prefix hit bitwise equal to recomputing. The plants of §4 fail it (one parametrized test over one module-scoped
     file).
   - (b) **Tokenizer and BOS:** Holon's GGUF tokenizer (`inkling2`) encodes every `judge/prompts` text and an edge
     corpus to HF `tokenizer.json`'s ids; a raw completion's ids equal HF's `tokenizer(text)` (BOS prepended, D6); the
     rendered chat prompt equals HF's `apply_chat_template` ids for a conversation set covering system, tools,
     reasoning, commentary, parallel calls and tool results named by id.
   - (c) **GPU self-consistency** (`judge/consistency.py`, `--parts decode,chunked`) on UD-Q4_K_XL at the locks' KV
     format, on prompts of 5K–20K tokens (the windows and full layers both in play); the plant `prefill_window_off`
     fails it.
   - (d) **Holon vs llama.cpp's logits on the same file** (`judge/llama_kld.py`, LM, Qwen4's 2(e) method and bars),
     `v1-muse_glimmer` then `v1-long-muse_glimmer`, with `llama_kld` substituting BOS for each chunk's first id as
     llama-perplexity does (D14). At `-c 4096` it scores positions 2,048–4,095: the window bites, attention past 4K
     does not (that is 2(c)'s and 2(e)'s).
   - (e) **Holon vs transformers bf16 on the GGUF's own dequantized weights** (D14; coordinator: approved), recorded
     streamed (`holon_judge golden --dtype bfloat16 --device cuda`) with an f32 head applying M9, on the dev host's
     A5000s or the RTX PRO 6000; whole prompts to 31K tokens: the long-range check, independent of the ggml kernels
     Holon and llama.cpp share. Reported beside it, not gated: the same recording with q8_1-emulated activations
     (`golden.py`'s `--q8-1`), which removes the ≈ 0.011 activation term. Measured, it does not isolate Holon's q8_1
     share: Holon is further from it than from bf16 (KL 0.0076 vs 0.0051 on v1, 0.0126 vs 0.0097 long; the emulated
     q8_1 perturbation and Holon's deviation from bf16 at cos ≈ 0.22 / 0.35), so it is no tighter reference.
   - (f) **Hard questions:** the 72 items (`judge/tasks/fn_tasks.jsonl`), Holon and LM (CUDA, same file), greedy,
     effort `high` on both, the template's date pinned (`judge/tasks/run.py`'s
     `--template-kwargs 'reasoning_effort=high current_date=2026-12-18'`, the date step 4's run rendered: the same
     rendered ids, which `score` checks), 16,384 new tokens at most: Holon within 5 items of llama.cpp; pooled
     degenerate rate no higher.
   - (g) **Benchmarks** (ModelOpt's public eval skill, NEL; one config for both engines, `docs/dev/v1-qwen4-evals.md`'s
     method): AIME 2026 × 16 at the model card's sampling (T 1.0, top_p 0.95, top_k 64) and effort `xhigh`,
     `max_tokens` 65,536 on both (the precedent's); the paired per-problem bootstrap CI of Holon − llama.cpp inside
     ± 5 points (`equivalent`), a `nonzero` escalated; the truncation and degenerate-rate gates as there.
     `llama-server -c` is slots × (prompt + `max_tokens`), since `-c` is shared across `-np` (4 slots: 270,336 in
     total; Holon `max_seqs` 4 at 67,584 a sequence). Cost (reviewer C): 480 replies an engine at ≈ 15–20K tokens, ≈ 7–10M tokens,
     ≈ 6–8 h an engine on an RTX 5090 at 4 slots (≈ 340 tokens a second), less on the RTX PRO 6000 at 8 slots. A
     one-repeat pilot measures the output length and rate first; the estimate is recorded before × 16. Estimated
     18.5–24.6 GPU-hours for 2(g) (both engines, AIME and RULER; reviewer C); stop line 30 GPU-hours, a projection
     past it escalated before going on. RULER at 32K and 128K
     (a Muse copy of `judge/nel/ruler-long.yaml` with `reasoning_effort: low` and a fixed reasoning allowance on
     `max_tokens` for both engines; a one-sample-per-subtask pilot whose length-finish rate must be < 2% first),
     the precedent's pooled paired CI inside ± 3 points per length. Both on the RTX 5090 or the RTX PRO 6000.
     **Deferred** (close, coordinator): not run; a follow-up (§9).
   - **At the close:** (a)–(f) stand as measured (§4). 2(f) is not re-run (coordinator): Holon 71/72 and llama.cpp
     71/72 on the RTX 5090 (at `9aa8e28e`, `local/evidence/muse_2f-tasks_rtx-5090_20261219.json`). Three changes
     since (with their follow-ups, none affecting greedy logits), each verified: the load-hole fix (`bb339074`, §5;
     Muse's logits bitwise before and after), the sampler's chunks (D12; greedy tokens identical), and D12's raw head
     (the drafter only; no lock drafts).
3. **Exact.** Every lock run-identical × 3 (snapshot). **Delivered:** all three (§8, the locks).
4. **Kernels.** L0 of every kernel at the new shapes and modes (windowed prefill at W 16 and 2048 across page bounds
   and from a prefix, every layout the windowed prefill serves; the gate's merged GEMM; Q4_K / Q8_0 / NVFP4 at 6656 /
   4096 / 256 / 19,968 / 202,048) on sm_86, sm_89 and sm_120; the plant `window_left_off_by_one` fails the W 16
   case; `compute-sanitizer` memcheck clean on the new shapes.
5. **Speed vs llama.cpp (LM, same file, same card; D13), UD-Q4_K_XL:** in-process decode (tg128) ≥ 1.0×
   `llama-bench` at depth 0 and 8192, prefill (pp512) ≥ 0.9× at depth 0 and 8192, 3 ABBA rounds, on the RTX 4090,
   RTX 3090 and RTX 5090. Below 0.8× is plan §9's kill line. NVFP4 and Q8_0 on the RTX 5090, and serving (`holon
   serve` vs `llama-server`, TPOT p50 batch 1 and 8, the agent trace): reported, not gated. **Measured** (step 5,
   §8): all 12 cells pass; decode 1.031–1.111×, prefill 1.008–1.058× except the RTX 5090's pp512 @ d8192, 0.934
   (0.966 over 6 rounds; power-cap clock drift, §8). Serving (RTX 4090): Holon's TPOT p50 is lower at batch 1 and 8
   and on the agent trace; its batch-8 max gap p99 trails, the price of staggered admission (§8). **Delivered:** step
   5's table stands, and every cell passes again at the locks (§8, the locks). NVFP4 and Q8_0 not measured (§9).
6. **Memory and context** (auto defaults, no hand-set memory flag; D8, D10): each UD-Q4_K_XL lock serves ≥ 131,072
   tokens on the 24 GB cards and ≥ 262,144 on the RTX 5090, `max_seqs` 4. A 24 GB lock takes 262,144 where its
   measured pool (the start log) holds 262,144 plus one step's tokens with the token table on the host (§5;
   coordinator's question), else 131,072; reported either way. `holon serve unsloth/Muse-Glimmer-1.5-30B-GGUF` with
   no lock serves at the auto defaults (min(trained, 32,768), clamped to the pools). **Measured** (step 5,
   `local/evidence/muse_fit-262144_rtx-3090_20261219.json`; a bare `holon serve` at 262,144, `max_seqs` 4, q8_0, the
   table on the host): the RTX 3090's pool is 7.41 GiB, **281,168 tokens against the 266,240 bar** (262,144 + one
   4,096-token step; +14,928, ≈ 0.39 GiB): 262,144 holds. The RTX 4090s available were ECC-on (23,028 MiB): 5.89 GiB,
   223,712 tokens, clamped at start (a bare serve); the ECC-off 4090 stays projected (R8). The GeForce reserve
   outside the allocator: RTX 3090 CUDA context 0.30 GiB at start, 0.35 at sizing; RTX 4090 (ECC on) 0.46 / 0.51.
   **Delivered** (pools in §8, the locks): RTX 5090 262,144 (table on the device); RTX 3090 262,144 (the token
   table on the host); RTX 4090: 131,072 (tuned on an ECC-on card; 262,144 on an ECC-off card is a follow-up), the
   rule's "else 131,072" on the measured (ECC-on) card, whose startup profile does not fit 262,144 in `tune`
   (coordinator).
7. **Chat protocol and tools** (D6, D7): reasoning to OpenAI's `reasoning_content` (chat), the Responses API's
   reasoning items and Anthropic's `thinking` blocks; the answer and commentary to `content` / text blocks; tool
   calls to `tool_calls` / `tool_use`, streaming and not; a conversation round-trips (parse, then re-render from the
   client's messages, Anthropic `tool_use` / `tool_result` by id included) to the model's own token sequence;
   `reasoning_effort` (OpenAI's levels, `none`, Anthropic's `thinking: disabled` and `output_config.effort`) maps onto
   the template's; named / required tool choice constrained by the grammar, recipient header included. At the
   close, an agent-style smoke (Claude Code through the Anthropic endpoint, and an OpenAI client) completes its fixed
   task (coordinator). **Delivered:** the unit-level conformance tests (step 3) and step 5's real-client smoke (§8);
   the agent-style smoke at the close passed (RTX A5000, `46aca704`, `holon serve
   unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL` at auto defaults): Claude Code did M0.5's session task in 6 turns,
   5 tool calls, 0 tool errors (2.1.353, not the pinned 2.1.300), and `bench/client_smoke.py` (OpenAI, pi and Claude
   Code shapes) passed, every request 200 (`local/evidence/muse_agent-smoke_rtx-a5000_20261220.json`).
8. **Locks** `rtx-4090`, `rtx-3090`, `rtx-5090`, UD-Q4_K_XL only (one locked file per repository per class: D16),
   first locks judged in L2's reference form (`--reference`, D14), each approved on a passing verdict; every existing
   lock propagated once (R1), advancing on identical traces with unchanged `[sites]` facts (§3);
   `scripts/ci/check_locks.py --release` passing. **Delivered:** `rtx-5090`, `rtx-3090` and `rtx-4090`, without the
   drafter (D12, §9), at 262,144 on the RTX 5090 and RTX 3090 and 131,072 on the RTX 4090 (tuned on an ECC-on
   card; 262,144 on an ECC-off card is a follow-up): `da5c7e54`, `ff71ab82`, `e9d570ee`, each approved in L2's
   reference form on both sets (§8, the locks). The other locks advance in the shared propagation round
   (coordinator); on this branch `check_locks.py --release` flags no Muse lock. The drafter follow-up (D12) added
   `rtx-5090`'s `2.lock` with the drafter (`3e5cc279`), 262,144 and `max_seqs` 4 kept, approved with `1.lock`'s
   figures; the RTX 4090 and RTX 3090 stay plain; `check_locks.py --release` passes.
9. **Core:** +9 lines (D12's hub sources, 5,893 / 6,000); nothing else (§3). **Delivered:** 5,884 → 5,901 / 6,000:
   D12's hub sources (+9, tested on the CPU), `BuildCtx.allocated()` (+6, ABI 1.15, coordinator 2026-12-20, D12) and
   the shared round's `Engine.add` checks (+2, `096bef09`).

**Non-goals** (§9): the vision tower and video; the DFlash2 drafter in a lock where D12's rule fails or where it
would cut the lock's context; bounded sliding-window KV (D8); request sampling defaults from the file (D15); the HF
safetensors checkpoints (BF16, ModelOpt NVFP4, Meta's INT4); multi-GPU.

## 2. Decisions

**D1 — A new package `models.muse_glimmer`, derived from `models.qwen3_5`, GGUF only.** Kept from qwen3_5: the
recipe's shape, gqa with `qk_norm`, `trained_context`, and the bundle's parsing of tool-call arguments to mappings
(`qwen3_5/bundle.py:40-52`), which Muse's template requires, and the `minus_one` transform with `offset=1` for the
centred norms: exact for every U file, where loading `w + 1` with `offset=0` would round the NVFP4 file's f32 `1 + w`
into the model dtype on all 208 block norms (UD-Q4_K_XL's are bf16-exact; reviewer A, measured). Dropped: GDN, the
MTP head, the HF map. From
`models.glm5_next`: the GGUF-only recipe (`glm5_next/recipe.py:93-94`) and the host-capable table
(`std.tiered.rows@1`, `:120`). The model-owned units follow `qwen4_exp`'s precedent (`unit.qwen4_exp.ple@1`,
`plugins/contracts.txt:31`). GGUF only because the target is the GGUF repository and the tiny check runs through
LC's converter (2(a)). Rejected: generalizing `qwen3_5` (its recipe hash is in 8+ histories).

**D2 — Sliding and full layers are two gqa Refs with their own state groups.** The sliding Ref (`window=2048`,
RoPE θ 5e5) and the full Ref (no window, no RoPE) are different owners; both declare the state `"kv"` today and the
build refuses the second (`core/holon/core/assembly.py:144-160`). gqa gains a `state` knob (the `StateSpec` name;
default `"kv"`, emitted only when not default), ≈ 6 lines; gqa's docstring lists it in the surface composing units may
use, and `std.mixers.qsa` (which reads `"kv"` by name, `qsa/units.py:199, 330, 340`) refuses a non-default `state`
in its inner Ref. Two paged groups size to one token count (`core/holon/core/memory.py:411-431`), the prefix index and
the KV tier are generic over them (reviewer A); the context clamp takes the smaller pool
(`core/holon/core/engine.py:367-383`).

**D3 — gqa knobs for this attention: a separate gate projection and NoPE** (std, gqa minor version; each emitted
only when not default):
- `gate_proj=True` (with today's `output_gate="sigmoid"`; refused with `output_gate="none"` beside the existing check,
  `gqa/units.py:182-183`): a `gate_proj` Linear (hidden → heads·D), its output `sigmoid`-multiplied into the attention
  output before `o_proj`. Merged with q/k/v by `Linear.merge` where the per-tensor parts are bit-equal
  (`std/holon_std/ops/units.py:163-186`); NVFP4's per-tensor `scale2` may differ between q, k, v and gate, so with
  `gate_proj=True` the unit merges by equal-part groups and falls back to q/k/v merged and the gate apart (sharing the
  input's q8_1). With `gate_proj` off, today's cascade (`qkv`, else `qk` + `v`, `gqa/units.py:242-246`) is kept byte
  for byte: the NVFP4 locks record its merged `out=6144` site (reviewer B). The fused kernel's `gated` fact stays
  False (q has D rows, not 2D). Today's interleaved gate is unchanged. ≈ 15 lines plus the reference oracle.
- `rope=None`: no rotation (≈ 4 lines; NoPE is general: Llama 4, SmolLM3). `_fusion` already returns None without a
  rope (`gqa/units.py:218-220`), so the 13 full layers run the composed q/k-norm and KV write: ≈ 2 extra launches
  each, 0.3–0.8% of decode (reviewer C). Lever if step 5's decode is within 1% of its bar: admit `rotary_dim` 0 in
  the fused `qk_rope_kv` (a guard and an L0 case).

**D4 — The interleaved Q/K rows are restored to HF's order at load: `gqa(qk_rows="interleaved")` over a
`Linear.permute_rows` capability** (reviewer B's M1; rev 1's rope `style` knob is dropped). LC's converter applies a
per-head row gather to q and k (M5). ggml rows are independent block runs, as `Linear.merge` already relies on
(`ops/units.py:155-162`), so a unit can gather its own quantized rows in `finalize_weights` (no weight-map transform:
those refuse `QTensor`s, `core/holon/core/build.py:342-343`). `Linear.permute_rows(index)` (≈ 10 lines) covers the
dense weight (`_q is None`: 2(a)'s f32 file) and the quantized one; of a quantized weight's parts, those with exactly
`out` rows are gathered, one-element per-tensor parts (`scale2`) are kept, and anything else (a block scale over
several rows, as FP8's `[out/128, …]`) refuses. gqa applies the inverse gather to q and k, and always to the q/k norm
weights, before its merge (≈ 6 lines). A refusal, or a `Linear` provider without `permute_rows`, is a build error
naming the unit, never a skip as `merge` may be: a skipped gather is a silent wrong rotation (reviewers A, B).
Simulated (reviewers A, B): HF's rows restored bitwise, scores equal to HF's at 0.0; gathering Q8_0 rows equals
quantizing the gathered rows bitwise; the gather precedes every kernel's `prepare` (`ops/units.py:200-205, 253-277`).
A CPU case in the existing ops test checks the quantized path before any GPU run: tiny Q8_0 and Q4_K tensors
(gguf-py quantize), `permute_rows`, then gguf-py's dequantization bitwise equal to the dequantized tensor gathered by
the same index. Today's neox RoPE, fused `qk_rope_kv` and FlashInfer RoPE then serve unchanged: no kernel, no op fact,
no prebuild change. Rejected: (A) a rope `style` fact (a provider
whose `supports()` ignores an unknown fact would rotate neox silently, score error 164 in the simulation, and it
touches three kernels); (B') a q/k dim gather at run time (a launch per layer).

**D5 — A sandwich block in std, the two model-specific pieces as plugin units exposing `raw`.**
`std.blocks.sandwich@1(norms, post_norms)`: `docs/design.md:443` names this case. Shape as prenorm's fused
residual add + norm (`ops/units.py:28-30`): `x, h = pre_ffn.add(post_attn(mixer(in_norm(h))), h); return h +
post_ffn(ffn(x))`; the post norms' eps (1e-8) a Ref parameter; ≈ 25 lines, a new contract (free, AGENTS.md
invariant 6). `docs/design.md:443`'s row is updated to record what was built. Plugin units (≈ 15 lines each):
`unit.muse_glimmer.embed@1(inner=Ref("std.tiered.rows@1", name="token_embd"), eps)` (M1) and
`unit.muse_glimmer.lm_head@1(inner=Ref("std.ops.lm_head@1"), scale, softcap)` (M9, on the f32 logits, in place). Each
answers an optional `raw(x)`: the inner unit's output before the model's transform. Why plugin units and not std
knobs: one model needs them, and the drafter needs the raw form anyway (D12); revisit at the second model. (Rev 1's
reason, "std.ops' src would move", was false: `std.ops` moves for `Linear.permute_rows`.)

**D6 — The chat protocol as two frontend formats, and BOS from the file.**
- `REASONING["muse@1"]` (`plugins/holon_plugins/frontends/http/formats.py`): a streaming message parser over
  `[<|start|>assistant] to=RECIPIENT<|message|>BODY(<|eom|>|end)`: `self` → reasoning; `user` and `commentary` →
  text, consecutive messages of one channel joined by a blank line (`Parse.feed` concatenates events of one kind,
  `pipeline.py:184-220`); any other recipient → its body to the tool parser; headers and `<|eom|>` dropped. It
  parses the decoded text of the structural specials, which the bundle keeps (below); their plain-text spelling is
  escaped by the template (`<|` → `< |`) in every client-supplied string, and the parser trusts only the exact
  spelling. Its state starts from the prompt tail (`pipeline.py:121`).
- `TOOLS["atem@1"]`: QwenXML-shaped (`formats.py:283-293`): opener `<atem:function_calls>`; `<atem:invoke
  name="N">`, `<atem:parameter name="K">V</atem:parameter>`, values typed by the tool's schema (strings raw, others
  JSON with a raw fallback, `response_template`'s `allow_non_json`), `esc_attr`'s entities unescaped in names.
- Grammar: the constraint includes the recipient header `to=NAME<|message|>`: an xgrammar literal accepts the special
  token (reviewer A on 0.2.3; step 3 re-checks the pinned 0.2.8), so named and required tool choice are enforced. If
  0.2.8 cannot, the fallback (constraining after `<|message|>`) cannot enforce them: a recorded limitation, escalated.
- The bundle decodes with the structural specials kept (`<|start|>`, `<|message|>`, `<|eom|>`); today's bundles skip
  every special (`qwen3_5/bundle.py:18-19`); the stop token is cut before decode (`stream.py:45`). A raw completion
  (`/v1/completions`) therefore returns the structural specials in its text: intended, it is the protocol a raw
  client parses.
- **Recorded limits** (the panel's step-3 review): (i) some turns cannot round-trip through OpenAI's message shape,
  so the next prompt differs from the model's own tokens from there on: commentary followed by an answer with no
  call, two separate `to=self` messages, text with no header (inherent to the shape; Anthropic's blocks keep them);
  (ii) a value the model writes escaped (`< |`) reaches the client as written, as the model card's own parser does;
  (iii) only the model, never a client, could spell a plain-text `<|start|>` that decodes as the special token's
  text. Chat completions join same-kind blocks that another kind separates with a blank line (reviewer A); text for
  a non-tool recipient is never tool-parsed (reviewer B).
- **BOS** (reviewers A, B): `std.weights.gguf` builds the tokenizer with `bos_token` from `tokenizer.ggml.bos_token_id`
  (today it sets only `eos_token`, `std/holon_std/weights/gguf/tokenizer.py:53`; setting `bos_token` alone does not
  change `encode`) and passes `add_bos_token` through the declared `config()` (`cfg["add_bos_token"]` when the key is
  present, as `mask_token_id` is, `std/holon_std/weights/gguf/source.py:83-84`; not an undeclared member of the core
  `WeightSource` Protocol, `core/holon/api/model.py:199-219`: reviewer B); the bundle reads
  `source.config().get("add_bos_token", False)`, a missing key meaning False (LM's BPE default,
  `llama-vocab.cpp:2469`, the key's override at `:3336-3341`). No recipe reads the key, so no spec moves. It is not handed to the `PreTrainedTokenizerFast` (which would make every default
  `encode(text)` add BOS, reviewer A) nor given a `TemplateProcessing` post-processor (reviewer B's alternative,
  declined for the same reason). The Muse bundle's tokenizer `encode` (raw prompts: `openai.py:51`) prepends BOS when
  the source says so; its `render_chat` encodes the template's text, which holds `{{- bos_token -}}`, through the
  underlying tokenizer directly (`_tok.encode`, not the bundle's `encode` as `qwen3_5`'s does), so without the
  prepend (2(b) catches a double BOS). The judge's `retokenize` reads an HF `tokenizer.json`, not a GGUF, so it takes
  its own `--bos` switch, shifts `gen_start` by one (with or without `--source-model`), and keeps its round-trip check on the ids without BOS.
- **Other models** (coordinator's check, `local/tmp/muse-glimmer/scripts/bos_keys.py`, `tmpl_keys.py`): every locked
  GGUF has `add_bos_token` False (Qwen3-30B-A3B MXFP4_MOE / Q4_K_M / UD-IQ3_XXS, Qwen3.8-Flash-Next IQ2_XS / IQ3_S,
  Qwen3-8B Q4_K_M / UD-IQ3_XXS, Qwen4-35B-A3B UD-Q4_K_XL) or absent (GLM-5.3-Flash-Maya IQ2_XXS, Qwen3.8-27B UD-IQ3_S /
  UD-Q4_K_M); Muse's is the only True. No locked template reads `bos_token`. The HF-safetensors locks use HF
  tokenizers and never reach `std.weights.gguf`. So every existing lock's prompts and renders are unchanged and the
  propagation stays trace-identical. Recorded once as an evidence record at the propagation round (headers only),
  not a permanent test (reviewer C).

**D7 — Reasoning effort, and no reasoning.** `Efforts` probes the template (`pipeline.py:51-95`): it refuses unknown
values, so the levels resolve to low/medium/high/xhigh and `minimal` maps to `low`. OpenAI's `none` becomes
`enable_thinking=False` (`pipeline.py:114-115`); Anthropic's `thinking: disabled` arrives as the same template kwarg
(`anthropic.py:129-132`), as can a client's `chat_template_kwargs`. This template ignores it: a client asking for no
reasoning would get `xhigh`. Fix, generic (reviewer B's m3), keyed on the kwarg from any source (reviewer A): `Efforts`
also probes once whether `enable_thinking=False` changes the render; in `Chat.__init__`, after the kwargs are
assembled, if `enable_thinking` is False, `"reasoning_effort" not in kwargs`, and the template has levels and no off
switch, the lowest level is set (tested for OpenAI's `none`, Anthropic's `disabled` and `chat_template_kwargs`). An explicit effort wins over `disabled`. ≈ 8 lines, frontend: in no lock. Checked on every
locked template (coordinator; `scripts/d7_check.py`, the probes rendered): the no-reasoning prompt is byte-identical
before and after for all of them. The Qwen-family templates switch on `enable_thinking`, so the fix does not apply;
GLM's ignores it and accepts every level, so no reasoning maps to `minimal`, which GLM renders as `Max`, as today.
(GLM renders every level but low and high as `Max`: pre-existing, out of scope.) Default (no field): the template's
`xhigh`, as the model card recommends; reasoning is returned visibly on every API, as for the other models.

**D8 — KV: full-length pages for every layer in v1; no bounded sliding-window KV.** Per token: 52 layers × 2 × 2 ×
128 × elem = 52 KiB bf16, 28,288 B q8_0 (`gqa/kernels.py:79-84`); Qwen3.8-27B's is 64 KiB bf16. Bounding the 39
sliding layers to their window would cut it to 13 layers' worth (≈ 7 KiB q8_0) but needs page release in the core
(`reclaimable`, planned, `docs/design.md:896`; ≈ 100+ lines, with 116 lines of headroom another bundle plans to use).
The windowed kernels never read pages before the window, so a later release is kernel-compatible. The locks' KV is
q8_0 (the context bars need it, §5); `tune` may keep bf16 on the RTX 5090 under L2. The KV tier holds evicted prefix
pages, not a live sequence's KV, so it does not raise one sequence's limit.

**D9 — NVFP4: load the GGUF form in `std.weights.gguf`; evidence, not a lock** (reviewer B's m6, M4). The source
refuses type 40 today (`std/holon_std/weights/gguf/source.py:52-55`) though `kernels.ggml_cuda` reads ggml NVFP4
blocks with a per-tensor `scale2` (`kernels/ggml_cuda/plugin.py:412-422`). The source pairs `<name>.weight` with
`<name>.scale` into the QTensor's `scale2` and drops `.input_scale`, as the ModelOpt loader drops `input_scale`
(`std/holon_std/weights/hf/quant/modelopt.py:1-19`): activations are quantized per row on the fly (q8_1, W4A8). A
`.scale` with no weight, or a type-40 tensor with no `.scale`, is refused. ≈ 25 lines, general for GGUF NVFP4.
m06's D1 refused GGUF NVFP4 because no file carried a per-tensor scale; this one does. Value for this model is
modest (0.67 GB larger than UD-Q4_K_XL, re-rounds the INT4 QAT grid, W4A8 here against LM's W4A4 FFN on sm_120), so:
L0 on sm_86 and sm_120, 2(c) and 2(d) on the RTX 5090, speed reported; no lock, no speed bar. If it fails, deferred
and recorded. **Deferred** (close, coordinator): not built; the source still refuses the file at load (§9).

**D10 — Placement: all weights resident; the token table on the host on the 24 GB cards.** The UD-Q4_K_XL table is
0.70 GiB; on the host a prompt token costs one 3,744 B row over PCIe (a 32K prompt ≈ 0.12 GB). The recipe's
`std.tiered.rows@1` makes the place an option (`rows.place=token_embd:host`), which is what lets a 24 GB lock reach
262,144 tokens, and 131,072 with the drafter (§5, measured: with the table on the device neither fits); the RTX 5090
keeps it on the device. `tune` checks decode and prefill within 1% of the device
placement; if not, the 24 GB locks keep the table on the device and 131,072. llama.cpp does the same by default (it
keeps `token_embd` in host memory: ≈ 721 MiB of VRAM on this file, step 0's `embd-gpu` arm), so the 24 GB comparison
is like for like. Cost: `std.tiered` (high-churn) enters
every Muse lock's closure (reviewer B's m2), accepted for the larger default. **Measured** (step 5, RTX 3090,
`local/evidence/muse_d10-placement_rtx-3090_20261219.json`; 3 ABBA rounds of `bench/llama_bench.py`, the planned
lock's settings): host / device 0.999 (pp512), 1.001 (pp512 @ d8192), 0.999 (tg128, tg128 @ d8192): inside 1%.

**D11 — The RTX 5080 when a quant of ≤ ≈ 13 GB exists** (coordinator: conditional, not a close blocker). UD-Q4_K_XL
needs ≈ 13.9 GiB of device weights with the table on the host, leaving no KV on 16 GB. Unsloth's 2- and 3-bit quants
are still uploading (UG: WIP). When one of ≤ ≈ 13 GB is published, the same plugin serves it (its ggml types are all
supported by `kernels.ggml_cuda`), with the 27B's 5080 route: q8_0 KV and a host KV tier. Its gates: 2(c), 2(d), and
`v1-qwen4-35b.md` D8's smaller-quant probe (KL mean ≤ 0.05, top-1 ≥ 92% against UD-Q4_K_XL, LM, RTX PRO 6000): a
smaller quant re-rounds the QAT grid (Meta: ≈ 3% perplexity), so the probe decides whether a 5080 lock ships.
Escalated when a file appears.

**D12 — DFlash2: settled inputs, measure, then the coordinator's rule.**
- **Inputs, settled from public code (N2, spec-refs §8):** the drafter embeds anchor and mask tokens with the
  target's **raw** table, no M1 norm (TF `candidate_generator.py:1626-1642`; LM reads raw `tok_embd`; mask id 201818
  is a reserved control token, row 201818 of that table), and scores candidates with the **raw** `lm_head`, no M9
  (TF `:1658-1660`; LM and SG apply a scale or softcap only from the draft's own config, which sets none). The
  DFlash2 score is unary + a low-rank predecessor/candidate term over each slot's top 16 (`drafters/dflash/
  reference.py:112-118`): the head's form changes greedy drafts too (rev 1 said otherwise: wrong).
- **Change:** `drafters.dflash` takes `getattr(m, "raw", m)` for the shared `embed` and `lm_head`
  (`plugin.py:132`; ≈ 2 lines and a docstring line). `drafters.dflash` is in no lock, so nothing propagates. A plant
  `dflash_wrapped_head` (the wrapper's output in place of `raw`) must change the L0-drafter's drafts.
- **Memory** (coordinator): 1.75 GiB of drafter weights plus its own paged KV, 5 layers × 8 heads × 128 × 2 = 20,480 B
  a token bf16 or 10,880 B q8_0. On 24 GB with the table on the host the pool drops from ≈ 7.5 GiB / 284K tokens to
  ≈ 5.7 GiB: 157K tokens (drafter KV q8_0) or 126K (bf16); with the table on the device 138K / 111K. With the
  drafter on, a 24 GB lock serves ≤ 131,072, never 262,144; on the RTX 5090 12.85 GiB at 28,288 + 10,880 B a token
  is ≈ 352K tokens (283K with bf16 drafter KV), still above 262,144 (reviewer C).
- **Gain** (prediction; tokens a verify = 1 + accepted drafts): the 27B + DFlash2 measured 2.93 tokens a verify and
  2.01× single-stream greedy on the RTX 4090 (`docs/plan.md` §7.1), i.e. a verify plus its draft ≈ 1.46 decode
  steps. UG's "24% acceptance", read as accepted / drafted at 15, is ≈ 4.6 tokens a verify (step 0's N1 measures the
  definition). Predicted here: greedy 3.0–4.5 tokens a verify, 1.8–2.6×; T = 1 (top_p 0.95, top_k 64, rejection
  sampling) 2.0–3.0 tokens, **1.3–1.9×** (rev 4; N1 then measured above it, below, and a verify costs ≈ 1.55 decode
  steps on both cards alike, so rev 4's "the RTX 5090 likelier to miss" is struck: reviewer C).
- **Step 0's N1, measured** (LM `e922afc6`, UD-Q4_K_XL + the Q4_K_M drafter, `judge/prompts/v1.jsonl`'s 12 chat and
  code items and 6 recall items, 512 tokens each, single stream, effort `xhigh`, clock-screened;
  `local/evidence/muse_dflash-*`): TPOT speed-up over plain decode, **chat + code** (the primary subset; recall is
  reported apart, inflated by copying from the prompt):

  | Card | T 1, top_p 0.95, top_k 64, `probabilistic` | T 1, greedy drafting | greedy |
  |---|---|---|---|
  | RTX 4090 | **2.13×** (3.31 tokens a verify) | 1.93× (2.99) | 2.35× (3.67) |
  | RTX 5090 | **2.19×** (3.38) | 2.02× (3.11) | 2.41× (3.72) |
  | recall, 4090 / 5090 (`probabilistic`) | 8.7× / 7.4× | 5.3× / 5.9× | 9.0× / 8.8× |

  Above the prediction (1.3–1.9× at T 1): llama.cpp's drafter is worth having. The drafter adds ≈ 2.3 GiB to
  llama.cpp's VRAM at `-c 16384` (weights 1.75 GiB, its KV, buffers).
- **Holon's measurement (step 6), controls** (reviewer C, coordinator): the same 18 prompts (and `--corpus` natural
  text), rendered by the template at the default effort, outputs ≥ 512 tokens, depth recorded; ABBA, clock screen,
  same seeds and prompts; tokens a verify and TPOT per subset, **chat + code primary**, recall apart. Two sampling
  settings, both measured: **the server's defaults** (T 1, no top_p / top_k: D15; what an unconfigured client gets,
  the rule's setting) and **the file's** (T 1.0, top_p 0.95, top_k 64, which clients often send). LM runs both too,
  `probabilistic`: the file's as in N1, and the server defaults as `--temp 1 --top-k 0 --top-p 1 --min-p 0`
  (llama-server's own defaults filter). Predicted at the server defaults (the unfiltered tail lowers acceptance):
  ≈ 3.0 tokens a verify, ≈ 1.9× (reviewer C).
- **Decision** (fixed now, reviewer C): a bootstrap 95% CI of the per-prompt TPOT ratios over the 12 chat + code
  prompts (18 × 512 tokens gives ≈ ± 14% on the mean). Pass if the lower bound is ≥ 1.20, fail if the upper bound is
  < 1.20; in between, a pre-declared second run of 32 prompts (`--corpus` natural text with the 12) × 3 seeds ×
  1,024 tokens (≈ ± 5%) decides by the same test. 512 tokens at `xhigh` measure mostly early reasoning text; the
  second run's 1,024 reach further.
- **Memory, per 24 GB card** (coordinator): the drafter's weights, its KV and its buffers, read from the start log
  with and without it, and the context each leaves. The drafter's KV takes the lock's `kv.format` (q8_0). Predicted
  ≈ 2.0 GiB and ≈ 150K tokens left (5.48 GiB / 39,168 B a token) with the token table on the host; with the table on
  the device ≈ 131.0K (no margin), with bf16 drafter KV ≈ 121K (below the bar), so a drafter lock on 24 GB needs both
  the host table and q8_0 drafter KV. A 24 GB lock with the drafter defaults to **131,072**: the 262,144 that acceptance 6 allows without it is not
  available with it, which is reported as a drop of the default if the measured pool would otherwise have taken
  262,144. The RTX 5090 keeps 262,144.
  **Measured cost** (step 6, RTX A5000, the same start with and without the drafter, `max_seqs` 4, host table): the
  pool drops 2.30 GiB, not 2.0 (reviewer C). That is 0.9 × the drafter's 2.15 GiB held (the slack is 10% of the
  smaller free memory) plus ≈ 0.37 GiB more activation peak, mostly in the graph pool: the verify tail sampler's
  16-row vocabulary-wide chunks (≈ 160 MiB of sort), its logits, `p` and residual copies, and the drafter's tail
  graphs (≈ 1,100 kernels each). Three fixes recover 0.147 GiB of it (coordinator 2026-12-19; measured on the
  RTX A5000, stacked): the verifier's residual written over `p` (`a970f1c3`; nothing alone on Muse), the sampler
  chunked by an element budget (on `mxinO/sampler-chunks`, with the sampling-determinism work), and the walk's laws
  batched over slots (+ 0.016, only on the chunked sampler, so it lands after it). The sampler's chunks alone gave
  + 0.167; the final sampler gives 0.034 of that back for speed (coordinator: one full-width softmax a step, so the
  default plain verify is no slower than before; graph pool 112 → 152 MiB). Filtered verify is the trade taken: + 1.5%
  TPOT at 4 × 8 (RTX A5000, ABBA, 6-round median 1.0149; coordinator: accepted at ≤ 1.02). Two follow-ups remove it
  (docs/dev/v1-sampling-scan.md §6, D2): a fused Triton filter over the sort's own values in place of the gather, and
  the plain draw reusing the verifier's `p` (a Sampler protocol method).
  Tokens, drafts and acceptance are unchanged; top-p/top-k laws move by a few ulps and are the same bits alone or in
  any chunk. The drafter then costs **2.16 GiB**, the figure §5 uses. The same fixes give Qwen3.8-27B with DFlash2
  + 0.174 GiB (29,664 tokens before).
  **Measured pools** (§5, on the load-hole fix, at 2.16 GiB): with the host table ≈ 140K tokens left on an RTX 4090
  (ECC off, projected; + 0.15 GiB over 131,072 and its step at `max_seqs` 4) and ≈ 145K on the RTX 3090 (+ 0.31);
  with the device table below 131,072 on both. **The RTX 4090 takes (a) if the rule below passes** (coordinator
  2026-12-19, at + 0.19 then + 0.15 after the sampler's speed trade): the RTX 3090 (the same 24 GB board) is the measured
  24 GB card, and a shortfall clamps the context at start, never fails. Projected, not measured: no ECC-off RTX 4090
  is available. So the
  trade-off on 24 GB is (a) the drafter, ≈ 2× decode, at 131,072 or (b) none, at
  262,144; both meet acceptance 6, and the rule below picks (a) when step 6 clears it (coordinator 2026-12-19; the
  owner informed). **Discoverable without this doc:** a drafter lock's start log says that `--max-draft-tokens 0`
  serves up to the context the pool holds without it (262,144 on these cards); built at step 6, in the drafter's
  plugin where it can be (any core line goes to the coordinator first). Its "weights and buffers" figure reads the
  device allocator through `BuildCtx.allocated()` (ABI 1.15, coordinator 2026-12-20: plugins may not touch
  `torch.cuda`, nor import the core's platform layer that may).
- **Rule** (coordinator: approved, the OK given in advance): the drafter enters the RTX 4090 and RTX 5090 locks if
  Holon's step-6 measurement improves single-stream TPOT ≥ 1.20× on chat + code at the server's defaults on both
  cards (the decision above) and acceptance 6 still holds with it. Otherwise it is reported with the measurement and stays out of that card's lock. The RTX 3090 gets it by
  the same rule if measured there.
- **Serving the locked drafter from the hub** (reviewer B's delta Major; **decided (a)**, coordinator 2026-12-19).
  `tune` records the drafter as a `[sources]` identity; for a hub file that is `<org>/<repo>/<stem>@<hash>`, which
  `holon serve` refused (`source_file` took `[A-Za-z0-9._+-]+@[0-9a-f]{16}` in `CACHE/sources/` only) and then
  turned speculation off: a bare `holon serve <repo>` would have served the locked RTX 4090 / 5090 without the
  drafter. Built (`602d037c`, then `8ce346c2` and `58698473` after reviewers B's and A's code review; **+9 core lines:
  5,884 → 5,893**): an identity with "/" goes to the weight source claiming its name (`ResolvesRefs`, the hook
  `holon serve <repo>` already uses), at the model's pinned revision first and else the latest (another repository's
  source, or one added after that revision), is fetched, and serves only if the fetched file's identity is the
  lock's; a missing, unfetchable (offline: the source's hint) or
  re-uploaded file keeps the warning and speculation off, never a crash. Core names no model, drafter or hub. Tested
  by one CPU test (hit, another build, offline). `tune` opens the drafter from its HF-cache path, so the lock records
  the "/" identity (a local copy would record `<stem>@<hash>`); step 7 checks each written `[sources]`. Acceptance: from an empty Holon cache, a bare `holon serve
  unsloth/Muse-Glimmer-1.5-30B-GGUF` on the RTX 4090 starts with the drafter on (step 6).
- **At the close** (coordinator): the rule was not measured for v1, so no lock drafts; the drafter stays usable by
  flag (`--slots drafter=drafters.dflash` with `dflash.path`). Its correctness evidence stands: the L0-drafter and its
  plant (§4), and bounded's spec vs plain with DFlash2 drafts passing both speculation judgements on the raw head
  (`519a0239`, RTX A5000; `local/evidence/muse_d12-bounded-classes_rtx-a5000_20261220.json`). The hub-source core
  lines (+9) land, tested on the CPU. The rule's measurement, a lock-only propagation and the empty-cache acceptance
  were §9's first follow-up (below).
- **The follow-up, measured** (RTX 5090 only, coordinator 2026-12-20: on the 24 GB cards the drafter cuts the
  context, below; `3b8fe9ba`; `local/evidence/muse_drafter-rule_rtx-5090_20261220.json`): Holon's DFlash2 at k 7
  (`std.spec.fixed_k`, `std.spec.rejection`) against the plain lock, at its settings, a fresh server per arm, 3 ABBA
  rounds, the 18 prompts at `max_tokens` 512 (chat + code ran to 512 in both arms), clock-screened. Chat + code at
  the server's defaults: the mean of the per-prompt TPOT ratios **2.26×**, bootstrap 95% CI [1.92, 2.62] (mean TPOT
  10.65 → 5.09 ms; 3.11 tokens a verify): **pass**, so no second run.
  Chat 1.90×, code 2.61×; recall 5.16× (reported apart: copying from the prompt). The file's sampling: 2.35× [1.99,
  2.72].
- **Adopted on the RTX 5090** (`rtx-5090/cu130-torch2.11/2.lock`, `3e5cc279`, tuned at `3b8fe9ba`;
  `local/evidence/muse_locks-drafter_rtx-5090_20261220.json`): `1.lock`'s settings plus the drafter at k 7 for every
  class (D12's bounded runs' k: tune's k A/B needs a corpus in Muse's tokenizer, §9), its `[sources]` the hub
  identity. 262,144 and `max_seqs` 4 kept: the state pools at start 13.49 → 11.38 GiB (312K tokens), the drafter
  5.32 GiB (weights and buffers 2.16, its KV 3.16). L2 approves with `1.lock`'s figures (it scores prefill logits,
  which the drafter does not touch); the snapshot is run-identical × 3. **Empty-cache serve** (the acceptance above,
  on the RTX 5090): a bare `holon serve unsloth/Muse-Glimmer-1.5-30B-GGUF` at `3e5cc279`, with empty Holon and HF
  caches, fetched the GGUF and the locked drafter, started from `2.lock` with the drafter on in 147 s (fetch
  included, kernels already built) and answered a smoke request.
- **The 24 GB cards keep their plain locks** (not measured; no decision depends on it, coordinator 2026-12-20): the
  drafter would cut the RTX 3090's 262,144 to ≤ 131,072 and the ECC-on RTX 4090's 131,072 to ≈ 103K (§5). There the
  drafter stays available by flag, at the cost of context: `--max-draft-tokens 7 --slots drafter=drafters.dflash
  draft_policy=std.spec.fixed_k verifier=std.spec.rejection --plugin-options spec.k=7 dflash.path=<the drafter's
  GGUF>`.

**D13 — The yardstick is llama.cpp master (LM `e922afc6`), not Holon's vendored pin (`cbe28bb3`).** Only LM loads
`inkling2` files and applies the NVFP4 gate/FFN scales (spec-refs §2.3). Built per class by
`bench/setup_baselines.sh muse` (`6dd2bff1`; CUDA, `-DGGML_CUDA_FA_QUANTS` with q8_0, `llama-bench`,
`llama-server`, `llama-perplexity`, `llama-tokenize`), `-fa on`, `-ngl 99`, the same KV format as Holon's lock.
Strata has no Muse Glimmer engine (remote `main` `eb6613fa`: only its vendored converter has the file): reported,
not compared.

**D14 — Judging: the reference form for locks, plus two independent full-scale checks** (coordinator: approved).
- Locks (acceptance 8): L2's reference form (`docs/dev/v1-glm.md` D15a): Holon's own bf16-activation recording of
  UD-Q4_K_XL on the RTX PRO 6000, `max_seqs` 1, per prompt set (`v1-muse_glimmer`, `v1-long-muse_glimmer`, both
  retokenized with BOS, D6), budgets calibrated from the PRO 6000 vs RTX 5090 pair and committed before any
  candidate; its `oracle` is acceptance 2(a)'s test.
- 2(d) against llama.cpp (an independent engine on the same quantized file). `judge/llama_kld.py` changes: the
  chunk's first id becomes BOS when the file has `add_bos_token` (llama-perplexity does this and stores the original
  ids, `perplexity.cpp:563-579, 1795-1811`; reviewer A), chunk 0 asserted to start with it; the BOS id spells as
  empty bytes in `clusters()`' spelling check (`llama_kld.py:153-160, 170-174`; llama.cpp detokenizes control tokens
  to nothing), else the check refuses the base before scoring (reviewer A); byte offsets are unaffected. The prompt
  sets become an argument (`:48` hard-codes Qwen's).
- 2(e) against transformers (an independent implementation of the math, bf16, on the same dequantized weights): a
  judge arch module (`judge/holon_judge/museglimmer.py`, registered in `archs.py`; ≈ 150 lines): a text causal LM
  over TF's classes, the GGUF → HF name map (Muse's `ffn_norm` is the *pre*-FFN norm; `attn_gate` →
  `self_attn.gate_proj`), the Q/K rows re-permuted, `w + 1` undone, the synthesized q/k norms dropped, and an **f32
  head applying M9** (the streamed driver calls `lm_head` directly, `golden.py:273-283`, which would skip the
  softcap, and bf16 logits of |z| ≈ 100 round by ≈ 0.1 nats: reviewer C), recorded as a documented deviation in the
  meta. Streamed it needs < 24 GB: it can run on the dev host's GPUs 0–1.
- The 2(e) recording's venv `local/envs/golden-muse-cuda` (77 MB): an overlay on the dev env. `uv venv` on the dev
  env's Python, `uv pip install --no-deps transformers==5.19.0 tokenizers==0.23.3`, and a `.pth` sorting after its
  own (`zz_dev_overlay.pth`: `import site; site.addsitedir('<dev env>/lib/python3.12/site-packages')`), so CUDA
  torch, Holon and the judge come from the dev env and transformers 5.19.0 from the overlay. The tiny fixtures stay
  in `local/envs/golden-muse` (CPU torch).
- Not taken: an L2 golden of the BF16 checkpoint (it measures Meta's QAT loss, not Holon; a 60 GB download on a full
  disk).

**D15 — Request sampling defaults stay the server's** (reviewer B's M5). The file carries `general.sampling.*` (T 1.0,
top_p 0.95, top_k 64), but the server does not read them and `FrontendBundle` has no sampling member
(`core/holon/api/frontend.py:96-108`): supplying them is an ABI change, out of a 0-core milestone. The server's
default T 1.0 is the card's; top_p and top_k apply when a client sends them (the evals and D12 send them).
Recorded as a follow-up (a general `holon.api` item for every GGUF carrying the keys). The lock carries `max_seqs` 4,
`chunk_with_decode` 512 (M0.7's measure on the 27B, re-measured in step 5: kept, §8), CUDA graphs, the grammar
processor.

**D16 — One locked file per repository per class** (reviewer B's M4). `holon serve <repo>` resolves a bare repository
to the one file with a lock for the card, and refuses several (`core/holon/core/cli.py:367-382`); on a card with no
lock, every locked file of the repository is a candidate. So only UD-Q4_K_XL is locked; `:NVFP4` and `:Q8_0` serve by
name at auto defaults. As delivered, `:NVFP4` is refused (D9 deferred) and `:Q8_0` is not verified (§9).

## 3. Core seams

One: D12's hub sources in `source_file` / `fit_lock` (+9 lines, `602d037c`, `8ce346c2`, `58698473`). Every other piece is std (D2, D3, D4's `Linear.permute_rows` and gqa knob, D5's block, D6's BOS, D9; `_PRE["inkling2"]
= (None, <regex>, True)` in `std/holon_std/weights/gguf/tokenizer.py`, no `llama4` alias), a kernel plugin (the
windowed prefill, below), the frontend plugin (D6, D7), the drafter plugin (D12), the model package (D1, D5's units)
and the judge (D14). Core: 5,884 → 5,893 / 6,000 lines (5,901 as built: acceptance 9).

**Windowed prefill: Triton, every KV layout.** FlashInfer refuses `window` and Triton's prefill has no masking today
(`kernels/flashinfer/plugin.py:107-112`, `kernels/triton_attn/plugin.py:224-241`). Step 1 adds a `WINDOW` constexpr to
`kernels.triton_attn`'s prefill whose KV loop **starts at the window's first block** (as the decode kernel does,
`triton_attn/kernel.py:99-100`), not a mask over every block (a mask-only window costs ≈ 13% of pp512 at depth 8192:
reviewer C). Triton's `kv.hnd` and `kv.hnd.fp8` prefill specs are offered today only with `device_table`
(`triton_attn/plugin.py:135-143, 238-251`), so without a lock (bf16 KV, `gqa/kernels.py:71`: `holon serve` with no
lock, `:NVFP4`, `:Q8_0`) the sliding layers would have no prefill and the build would fail (reviewers A, B). So they
are offered with `device_table` **or `window`** (`beyond_flashinfer` specs: `device_table or "window" in f`), and
the prefill's mask rule becomes "`window` yes, `causal=False` no" (≈ 3 lines). No existing site has either fact, so no
selection moves; FlashInfer, its prebuild and the pip overlays are untouched; the full layers keep FlashInfer. L0 runs
the windowed prefill at bf16, fp8 and q8_0, and step 5 records its pp512 at bf16 beside FlashInfer's causal prefill at
the same shape. `test_masks_select_only_kernels` (`plugins/tests/test_attention_kernels.py:141-156`), which asserts no
prefill implements `window`, is updated. FlashInfer's `window_left` stays a step-5 lever only if a bf16 sliding prefill
loses on the RTX 5090.

**Lock facts** (reviewer B's M3). A lock advances on an identical trace only if no `[sites]` fact changed
(`tools/holon_tools/propagate.py:4-9, 81, 113`). Every new fact (gqa's `state`, `gate_proj`, `qk_rows`; the prefill
`window`) is emitted only when not default; before the round, a propagation dry-run (no `--approve`) is checked for
unchanged `[sites]` on every existing lock.

## 4. Numerics and judge (thresholds and predicted verdicts, fixed now)

| Check | Threshold | Predicted |
|---|---|---|
| 2(a) tiny GGUF (LC converter, f32) vs TF fixtures: logits one-shot, 13-token chunks, 24 decode steps, past window 8 | max \|Δ\| ≤ 1e-4, top-1 identical | pass |
| 2(a) prefix hit vs recompute (CPU) | bitwise | pass |
| 2(a) plants (one parametrized test over one module-scoped file; `slow` if the set passes ≈ 8 s): `qk_rows_kept` (no un-permute), `nope_rotated`, `window_off`, `window_plus_one`, `gate_off`, `post_norm_skipped`, `post_norm_eps_1e-5`, `embed_norm_off`, `softcap_off`, `softcap_order_swapped`, `final_norm_centred`, `ffn_norms_swapped` | each fails 2(a) | fail (reviewer C's simulation in TF at the rev 2 config with randomised norms: 1.28–7.8 max \|Δ\|; `post_norm_eps_1e-5` 2.6; `ffn_norms_swapped` 3.17, 0.0 under TF's default init) |
| 2(b) tokenizer, completion and chat-render ids vs HF | identical | pass |
| D6 every locked GGUF's `add_bos_token` and template (headers; evidence record at the propagation round) | False or absent; no `bos_token` read | **measured**: as predicted (D6) |
| D7 every locked template's no-reasoning render, before vs after | byte-identical | **measured**: identical (D7) |
| 2(c) decode vs prefill; chunked vs one-shot (UD-Q4_K_XL, lock KV) | KL mean ≤ 0.13, p50 ≤ 0.007 (`consistency.py`'s bars) | pass: KL mean 0.005–0.03, p50 ≤ 0.002 (dense, no routing flips); **measured** (RTX A5000): pass, decode KL mean / p50 0.0083 / 0.0013, chunked 0.0098 / 0.0019 |
| 2(c) plant `prefill_window_off` (the windowed prefill unmasked, decode right) | fails 2(c) | fail (every prefill position past 2048 in 39 layers); **measured**: fail, decode KL mean / p50 0.90 / 0.28 |
| 2(d) vs LM `llama-perplexity` base, both sets, BOS-substituted | KL mean ≤ 0.08, top-1 ≥ 88%, \|ΔPPL\| ≤ max(2%, 0.25% + 2.5 SE) (Qwen4's 2(e)) | pass: KL mean 0.005–0.03, top-1 94–98%, \|ΔPPL\| ≤ 1% (same weights and q8_1 activations). A gross gate: 3–16× the prediction; moderate bugs are 2(a)'s; **measured** (RTX 4090): pass, KL mean 0.00646, top-1 97.64%, ΔPPL +0.251% (SE 0.252%) |
| 2(e) vs TF bf16, dequantized weights, f32 head, both sets | KL mean ≤ 0.05, top-1 ≥ 90% (top-1 binds first: KL 0.05 ↔ ≈ 90%) | pass: KL mean 0.012–0.03, top-1 92–95% (UG: q8_1 activations add ≈ 0.011 over weight-only); **measured** (RTX A5000): pass, v1 KL mean 0.0051, top-1 97.7%; long 0.0097, 96.5% |
| 2(e) the q8_1-emulated recording | reported | KL mean ≤ 0.015; **measured**: Holon vs it 0.0076 (v1) / 0.0126 (long); TF bf16 vs TF q8_1 0.0047 / 0.0096 (not Holon's q8_1 share: 2(e)) |
| 2(e) plant `window_off` on the long set (full scale, the windowed kernels) | fails 2(e) | fail; **measured**: fail, KL mean 0.78, top-1 65.5% |
| 2(f) 72 items vs LM | within 5; degenerate rate ≤ LM's | pass; **measured** (RTX 5090): pass, Holon 71/72, LM 71/72, degenerate 1 each (math-04 on both) |
| 2(g) AIME 2026 × 16, paired bootstrap | 95% CI of Holon − LM inside ± 5 points; truncation and degenerate gates | `equivalent`; **deferred** (§9) |
| 2(g) RULER 32K / 128K, pilot length-finish < 2% | pooled paired CI inside ± 3 points per length | pass; **deferred** (§9) |
| 3 snapshot × 3 per lock | identical | pass; **measured**: identical on all three (§8) |
| 4 L0, 3 SMs, memcheck; plant `window_left_off_by_one` at W 16 | the oracles' budgets; the plant fails | pass; fail; **measured** (sm_86, sm_89, sm_120): L0 and memcheck clean, the plant fails; 1 pre-existing failure, also on main 94dea6cd: a data-dependent rounding-boundary case (one q8_0 code off by one) in `plugins/tests/test_attention_kv_quant.py::test_qk_rope_kv_is_the_composition` (fp16, (32, 2, 128, 128, gated False)); Muse's serving shape (bf16, 32/2/128) passes on every SM; tracked as a separate follow-up |
| D9 NVFP4: 2(c), 2(d) on the RTX 5090 | 2(c)'s and 2(d)'s bars | pass, 2(d) KL 0.01–0.05 (LM runs the FFN W4A4 on sm_120, Holon W4A8); **deferred** (§9) |
| D12 drafter: L0-drafter, bounded spec vs plain; plant `dflash_wrapped_head` | the judge's existing bars; the plant changes drafts | pass; changes; **measured** (RTX A5000): L0-drafter pass (KL mean 0.0081 against 0.0174), the plant fails (KL 6.33); bounded spec vs plain **fails** its 2× bound, with DFlash2 and with n-gram drafts alike (KL p50 6.6e-4 against the baseline's 3.1e-4; top-1 98.52% against 98.85 − 0.33), beyond plain's own batch-class spread (× 1.47): rounding under a time-varying batch mix (R9), judged by bounded's two speculation judgements (coordinator, owner informed); no fixed-class bound changed |
| bf16(3.87) = 3.875 for the q-norm weight in the model dtype | recorded, not gated | +0.13% on every attention logit; KL ≈ 3e-7 a head (reviewer A) |

A failure is escalated with its numbers; a bar is never moved after a measurement.

## 5. Memory fit (estimated, then measured in step 4)

Device weights: UD-Q4_K_XL 14.61 GiB (13.91 with the table on the host); NVFP4 15.24 (13.91); Q8_0 27.58 (26.25).
The rest, estimated ≈ 2.6 GiB ± 0.5: outside the allocator ≈ 0.75 (FN measured 0.86 GiB on the RTX 5090; the 24 GB
cards' is measured in step 5), activations and logits at a 4K step ≈ 1.0, graphs and workspace ≈ 0.3, slack ≈ 0.5.
KV: 28,288 B a token q8_0 (53,248 bf16); the two groups' pools split by their per-token bytes (39 : 13) at one token
count.

| Card (MiB), file | Pool for KV, table on device / host | KV tokens q8_0 | bf16 | One 262,144 sequence (6.91 GiB q8_0) | Bar |
|---|---|---|---|---|---|
| RTX 4090, 3090 (24,564 / 24,576), UD-Q4_K_XL | ≈ 6.78 / 7.48 GiB | ≈ 257K / 284K | ≈ 137K / 151K | device: no (clamped to ≈ 257K); host: yes, 0.57 GiB (≈ 21K tokens) to spare, inside the estimate's error | 131,072; 262,144 if measured (acceptance 6) |
| the same + DFlash2 (D12) | ≈ 5.0 / 5.7 GiB | 138K / 157K (drafter KV q8_0) | — | no | ≤ 131,072 |
| RTX 5090 (32,607), UD-Q4_K_XL | ≈ 14.6 GiB (device) | ≈ 556K | ≈ 295K | yes | 262,144 |
| RTX 5090, NVFP4 | ≈ 14.0 / 15.3 GiB | ≈ 532K / 582K | — | yes | (no lock) |
| RTX 5090, Q8_0 | ≈ 1.7 / 3.0 GiB | ≈ 63K / 114K | — | no | (no lock; auto defaults) |
| RTX 5080 (16,303) | < 0 (host table) | — | — | — | none (D11) |

**The coordinator's question, 262,144 on 24 GB:** only at q8_0, with the token table on the host (D10), without the
drafter, and as one full-length sequence (the four `max_seqs` then share ≈ 284K). The 0.57 GiB margin is inside the
± 0.5 GiB of the "rest" estimate, so the lock takes it only on the measured pool (acceptance 6); the KV tier does not
help (D8). Bounded sliding-window KV (§9) would make it safe with room for several long sequences (13 layers at q8_0:
≈ 1.7 GiB at 262K). At full depth decode reads the 13 full layers' KV: 0.86 GiB a token at 131K (+6%), 1.73 GiB at
262K (+12%), beside 13.9 GiB of weights; the sliding layers read ≤ 2048 keys each.

**Measured** (step 4; `local/evidence/muse_memory-breakdown*_20261219.json`; q8_0 KV, `chunk_with_decode` 512, CUDA
graphs, today's slack rule, 262,144 requested and clamped). The estimate's "rest" was 1.2 GiB low: the start left
**1.50 GiB of load holes**, q/k/v/gate parts freed on the device by D4's row gather and the q/k/v/gate merge inside
the live weights segment, where `empty_cache` cannot return them (main has them too: Qwen3-8B 0.34 GiB, Qwen3-30B-A3B
0.29). Fixed in std.ops (`bb339074`: parts reach the device once, gathered on the host, merged into one device
tensor): ≈ 0.01 GiB of them left at the sizing read. (The 24 GB records' 0.12 GiB "at sizing" is the minimum pools'
and the warm-up's freed block, snapshotted before the sizing read empties the cache; the engine's read, and so the
pools below, already count it.) On the fix, the rest is CUDA context 0.31–0.46 GiB, activation peak 0.67, graphs 0.05 (`max_seqs`
2) / 0.07 (4), and the slack, 10% of the free memory (0.67–0.90; D2's reserve rule applies to fill pools only); the
weights take 0.29 GiB more than above. The drafter columns take D12's measured 2.30 GiB less the 0.147 its step-6
fixes recover (2.16 GiB; D12's estimate was 2.0) and 39,168 B a token (target
and drafter KV at q8_0); both rules include one 4,096-token step: 262,144 needs 7.01 GiB, 131,072 with the drafter
4.93 GiB.

| Card, `max_seqs` 2 | Pool, table on device / host | Tokens, no drafter | 262,144 | Tokens, with the drafter | ≥ 131,072 |
|---|---|---|---|---|---|
| RTX 3090 (24,576 MiB) | 6.80 / 7.43 GiB | 258K / 262,144 (+0.42 GiB) | host only | 127K / 145K (+0.34 GiB) | host only |
| RTX 4090, ECC off (projected: + 0.9 × 1.5 GiB) | 6.64 / 7.27 | 252K / 262,144 (+0.26) | host only | 123K / 140K (+0.18) | host only |
| RTX 4090, ECC on (23,028 MiB, measured) | 5.29 / 5.92 | 201K / 225K | no | 86K / 103K | no |

`max_seqs` 4, the locks', takes 0.03 GiB more (graphs): every margin 0.03 GiB less. The 24 GB posture: the token table on the host (D10); 262,144 without
the drafter, measured-only (R8); with it 131,072 (D12; + 0.15 GiB at `max_seqs` 4 on the RTX 4090, projected, + 0.31
on the RTX 3090). An ECC-on card has ≈ 1.5 GiB less: the RTX 4090 lock, tuned on one, takes 131,072
(acceptance 6); acceptance 6 reads the ECC-off cards (step 5: an RTX 3090 or an ECC-off 4090).

## 6. Step 0 — measure before freezing

| # | Measure | Decides |
|---|---|---|
| N0 | LM `e922afc6` built per class (sm_86, sm_89, sm_120); `llama-bench` UD-Q4_K_XL tg128 / pp512 at depth 0 and 8192, f16 and q8_0 KV, on the RTX 4090, 3090 and 5090 (clock-screened); llama.cpp's VRAM at load | **done** (`local/evidence/muse_llama-bench-*`): §1.5's denominators |
| N0′ | Holon's GGUF tokenizer vs LM's `llama-tokenize` (`--no-bos --no-escape`) on the same file, every unique `judge/prompts` text and 2(b)'s edge corpus | **done**: 50 texts, 151,726 tokens, 0 mismatches; BOS 200000 prepended by both by default (`local/evidence/muse_tokenizer-vs-llama-tokenize_20261219.json`). With 2(b) (Holon = HF `tokenizer.json`), the three agree |
| N1 | LM's DFlash2 on natural text: tokens a verify, TPOT with and without, at T = 1 (greedy drafting and `probabilistic`) and greedy; the drafter's VRAM; RTX 4090 (and 5090) | **done**: D12's table; DFlash in scope (coordinator) |
| N2 | the drafter's embedding and head | **done** (D12, spec-refs §8) |

## 7. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | N0, N1 (cluster desktops; one at a time) | evidence; denominators | 1.5 |
| 1 | Std and kernels: gqa `state`, `gate_proj`, `rope=None`, `qk_rows` + `Linear.permute_rows` (D2–D4); `std.blocks.sandwich@1` (D5); Triton windowed prefill with block skip, offered for every KV layout (§3); `inkling2` and BOS in `std.weights.gguf` (D6); reference oracles and CPU providers; unit tests parametrized into the existing gqa / ops / block / attention-mask tests, incl. D4's quantized `permute_rows` CPU case | L0 on sm_86 at the new shapes incl. the windowed prefill at W 16 (bf16, q8_0; fp8 needs sm_89+, in step 4) with its plant; affected tests | 3 |
| 2 | `models.muse_glimmer` (recipe, units with `raw`, bundle); `testing/holon_testing/museglimmer_files.py` + committed fixtures (golden-only venv, TF 5.19.0 pinned); `plugins/tests/test_muse_glimmer_cpu.py` with the parametrized plants | 2(a), 2(b); **stop 2: tiny model exact** | 2 |
| 3 | D6, D7: formats, bundle decode, efforts, the grammar header check on xgrammar 0.2.8; conformance tests from recorded real outputs (parse ∘ render round trip on OpenAI and Anthropic messages) | acceptance 7 (unit level) | 2 |
| 4 | First output on GPUs 0–1 (A5000, UD-Q4_K_XL fits); 2(c) with its plant; the judge module and 2(e) (streamed, GPUs 0–1); `llama_kld` BOS change and 2(d) on the RTX PRO 6000 or a 24 GB card; L0 on sm_89 and sm_120 (incl. the fp8 windowed prefill), memcheck; 2(f) | 2(c)–(f), 4; **stop 4: first correct output** | 3 |
| 5 | Speed (§1.5) on the 4090, 3090, 5090; closure loop per losing cell; the fit (§5), D10's placement and the 262,144 read (an RTX 3090 or an ECC-off 4090); `chunk_with_decode`; serving vs `llama-server` reported; a real-client smoke | acceptance 5, 6; **stop 5: the speed table** | 3 |
| 6 | D9 NVFP4 and Q8_0 on the RTX 5090 (Q8_0 fetched only now, free space checked); D12 in Holon (the `raw` change, L0-drafter with its plant, bounded, the measurement, the drafter's memory per 24 GB card, the start log's `--max-draft-tokens 0` line); escalation for the drafter | 2(c), 2(d) on each; D12's rule | 2 |
| 7 | 2(g) (AIME × 16, RULER) on the RTX 5090 / PRO 6000, both engines; the branch rebased onto the shared round's stack (the sampling-determinism work and the sampler's chunks, D12; coordinator 2026-12-19), so the locks are tuned on the tree that ships; locks (`tune --new-model --reference`) per class; the propagation dry-run's `[sites]` check, then the round (its order set by the coordinator, R1); full suite (GPU-sharded, and once with no GPU visible); `run_all.sh`; `check_locks.py --release`; the agent-style smoke; the panel's code review; plan §10, README, `docs/design.md:443` | acceptance 2(g), 3, 7, 8, 9; **stop 7: ready for the close** | 3 + the evals' wall time |

## 8. Comparison protocol

`bench/llama_bench.py` against `llama-bench` (LM), same GGUF, same card, the lock's KV format on both, `-fa on`,
depth 0 and 8192, tg128 and pp512, 3 ABBA rounds (6 within 3% of a bar), clock screen before and after. Serving:
`bench/run.py` (`holon_http_text` against `llama-server` matched to the lock's batch, KV and size), natural-text
corpus, greedy and T = 1. Every record names the GPU only.

**Predicted (decode, batch 1, UD-Q4_K_XL, 14.9 GB read a token):** RTX 4090 17–19.5 ms, RTX 3090 18.5–21 ms, RTX 5090
9.5–11.5 ms (reviewer C, from the 27B's ≈ 78% of peak bandwidth: 19.0 / 20.5 / 10.7 ms; the 4090 at the top of its
range); against LM 1.00–1.10× (the release gate's range on Qwen, 1.04–1.11×). Prefill pp512: 0.95–1.10× at depth 0,
0.90–1.05× at 8192. The lm_head GEMV (0.757 GB, 5% of a token) is in the 14.9 GB; the softcap in place is < 0.1%.

**Measured** (step 5; `local/evidence/muse_speed-vs-llama_rtx-{4090,3090,5090}_20261219.json`; LM `e922afc6`). Holon
at the planned lock's settings: q8_0 KV, `max_seqs` 4, `chunk_with_decode` 512, step 4,096, CUDA graphs, the token
table on the host on the 24 GB cards, on the device on the RTX 5090; LM at q8_0 KV, `-fa on -b 4096 -ub 512`.
`bench/bars.py`'s method run by hand (it needs a lock, and its gate pin's llama.cpp cannot load this file): fresh
processes, per round the median of repetitions 2–5, the median over 3 ABBA rounds; clock screen before and after,
each run steady by the screen's within-run rule (p10 / p50 ≥ 0.9), though the RTX 5090 changed across the bench (its
note below). Holon / LM tokens a second:

| Card | pp512 (≥ 0.9) | pp512 @ d8192 (≥ 0.9) | tg128 (≥ 1.0) | tg128 @ d8192 (≥ 1.0) | Decode ms a token, Holon / LM |
|---|---|---|---|---|---|
| RTX 4090 (ECC on) | 1.030 pass | 1.015 pass | 1.031 pass | 1.058 pass | 19.68 / 20.30 |
| RTX 3090 | 1.041 pass | 1.008 pass | 1.046 pass | 1.111 pass | 19.91 / 20.83 |
| RTX 5090 | 1.058 pass | 0.934 pass (6 rounds: 0.966) | 1.082 pass | 1.097 pass | 10.58 / 11.45 |

Against the prediction: decode 1.03–1.11× (predicted 1.00–1.10×), the RTX 3090 at depth 8192 just above; the RTX
4090's 19.68 ms just above its 17–19.5 ms range (likely a little high from ECC; the ratios are unaffected, both
engines on the same card), the others inside theirs; prefill inside its ranges. No cell was
within 3% of its bar, so none needed 6 rounds, and none needed the closure loop. The 24 GB cards' in-process runs
passed `--host-memory` 2 GiB by hand (the bench did not then derive `holon serve`'s host budget; it does now).

- **The RTX 5090's pp512 @ d8192 (0.934 over 3 rounds, 0.966 over 6) is power-cap clock drift from unequal arm
  lengths.** Over 3 rounds Holon's per-round medians fell from 4,262 to 3,880 tokens a second, while LM's ended where
  they began (4,178 → 4,000 → 4,185). The card drifted across the bench: the clock screen's SM p50 went 2,452 →
  2,130 MHz before and after, and its throughput 878 → 819 tokens a second (−6.7%). A 6-round re-check on a second
  card, the SM clock, power and temperature sampled every 250 ms per arm, gave 0.966 (per round 1.001 → 0.959), with
  LM's repetitions flat (≈ 4,420) at 2,557–2,820 MHz. Both engines run at the 600 W cap. The arms differ because
  `bench/llama_bench.py` fills a new 8K context, untimed, before every pp and tg @ d8192 repetition (≈ 12 fills,
  ≈ 23 s an arm), where `llama-bench` fills once per depth and restores the state; so a Holon arm keeps the card busy
  ≈ 38 s against LM's ≈ 18 s. On a hot card (85–90 °C) the SM clock sinks 2,557 → 2,325 MHz across Holon's arm and
  each later repetition lands lower. Cold (round 0, Holon at ≈ 2,610 MHz) the cell is 1.001; pp512 at depth 0 holds
  1.06 and decode 1.08–1.10 throughout. The per-arm figures mix the timed cells with the fills, so a real power-cap
  effect is not ruled out (Holon's arm at 591 W and 2,570 MHz, LM's at 572 W and 2,820 MHz). It passes the bar either
  way. The follow-up (§9): reuse one depth context through the prefix cache, then re-run the cell.
- **The RTX 4090 rows are from an ECC-on card** (23,028 MiB; every RTX 4090 available reported ECC enabled), as are
  its `chunk_with_decode` and serving runs below; its memory is §5's ECC-on row (acceptance 6).
- **`chunk_with_decode`** (RTX 4090, ECC on; M0.7 §15.4's method, 4 rounds, the agent and long_prompt traces,
  `local/evidence/muse_chunk-with-decode_rtx-4090_20261219.json`): **512 kept**, the only value passing every bar on
  both traces. 512: agent max gap p99 365 → 158 ms (2.32×), paired TTFT 1.010, TTFT p99 +11.5%, throughput +0.1%;
  long_prompt gap 8,365 → 180 ms (46×), paired TTFT 0.996, TTFT p99 +17.1%, throughput −0.8%. 256 fails long_prompt's
  TTFT p99 (+32.5% > +25%); 1024 fails the agent's gap bar (1.55× < 2×). The same pick as M0.7's on every class.

**The locks** (close; `local/evidence/muse_locks_rtx-{5090,3090,4090}_20261220.json`; tuned at `e28a3c29`, d09b879c
plus the references, runtime identical to this branch). Every lock approves in L2's reference form (D14; the RTX PRO
6000's bf16 references; budgets v1 top-1 ≥ 96.22%, ΔPPL ≤ +1.30%; long ≥ 93.88%, ≤ +0.54%), its snapshot
run-identical × 3 (the RTX 5090's `2.lock`, D12's follow-up, adds the drafter with the same figures; its KV pool
11.35 GiB, peak 30,790 MiB sampled):

| Card, lock | Context, table | v1 top-1 / ΔPPL | long top-1 / ΔPPL | KV pool | Peak VRAM, MiB |
|---|---|---|---|---|---|
| RTX 5090, `da5c7e54` | 262,144, device | 97.524% / +0.104% | 96.967% / −0.023% | 13.47 GiB | ≈ 30,679 of 32,607 (total less the snapshot's 1.883 GiB headroom; not sampled) |
| RTX 3090, `ff71ab82` | 262,144, host | 97.312% / +0.934% | 95.843% / −0.281% | 7.41 GiB (step 5's fit) | 23,234 of 24,576 |
| RTX 4090 (ECC on), `e9d570ee` | 131,072, host | 97.309% / +0.938% | 95.846% / −0.279% | 5.95 GiB | 21,836 of 23,028 |

Speed at the locks (`bench/llama_bench.py` at each lock's settings, 3 rounds; Holon tokens a second, then × step 5's
Holon (`681e181b`) and × LM `e922afc6`, the bar's ratio):

| Card | pp512 | pp512 @ d8192 | tg128 | tg128 @ d8192 |
|---|---|---|---|---|
| RTX 5090 | 4,994 / 1.010 / 1.068 | 4,170 / 1.069 / 0.998 | 94.81 / 1.004 / 1.085 | 94.13 / 1.003 / 1.100 |
| RTX 3090 | 1,592 / 0.930 / 0.968 | 1,582 / 1.034 / 1.043 | 50.53 / 1.006 / 1.053 | 50.25 / 1.006 / 1.118 |
| RTX 4090 (ECC on) | 4,139 / 1.033 / 1.064 | 3,731 / 1.042 / 1.058 | 50.81 / 1.000 / 1.032 | 50.53 / 1.000 / 1.058 |

Every cell passes its bar. The RTX 3090's pp512 at 0.930 of step 5 is a throttled run: all three rounds
(1,528–1,637) below step 5's slowest (1,709.6), the after-screen's slowdown share 0.39; the cell still passes at
0.968.

**Serving** (RTX 4090, ECC on; reported, not gated; `local/evidence/muse_serving_rtx-4090_20261219.json`): `holon
serve` vs `llama-server` with its KV matched to Holon's pool at 262,144 (223,712 tokens), `decode_b1` / `decode_b8`
over the Muse corpus, 2 rounds, through `holon_http` (token ids, as `llamaserver` sends; `holon_http_text` needed a
tokenizer.json beside the GGUF then, and reads the GGUF's own now).

| Batch, T | TPOT p50 ms, Holon / LM | Output tokens a second, Holon / LM | Paired TTFT, LM / Holon (> 1: Holon faster) | Max gap p99 ms, Holon / LM |
|---|---|---|---|---|
| 1, 0 | 19.6 / 20.8 | 50.5 / 47.2 | 1.58 | 20 / 24 |
| 1, 1 | 19.7 / 22.8 | 50.3 / 43.2 | 1.60 | 20 / 29 |
| 8, 0 | 23.8 / 27.6 | 313 / 267 | 1.46 | 148 / 55 |
| 8, 1 | 24.0 / 36.5 | 310 / 206 | 1.45 | 148 / 103 |

Holon trails on one serving number: batch 8's max gap p99, 148 ms against `llama-server`'s 55 (T 0) and 103 (T 1).
Not gated; recorded as an observation. Its cause (`local/evidence/muse_maxgap-diagnosis_rtx-4090_20261219.json`) is
`chunk_with_decode`'s staggered admission, by design: Holon starts the first requests at once and admits the rest one
512-token prefill chunk a step beside the running decodes, and each such mixed step is one ≈ 146 ms gap on Muse
(≈ 128 ms of prefill plus a decode step). `llama-server` prefills the whole burst first (every first token at
≈ 660 ms, 653.5–668.4), then decodes with 30–37 ms gaps. Not the sampler (Holon's gap is 148 ms at T 0 and T 1) and not graphs:
once all eight requests decode, Holon's worst gap is 22.6–23.3 ms against `llama-server`'s 30.5–34.5. On Muse the gap
halves with the chunk (256 fails long_prompt's TTFT p99 bar) and becomes one long stall without chunking: Holon's
first step catches only the first 1–2 arrivals (first tokens at 155–221 ms) and the next admits the rest (≈ 490 ms),
while `llama-server`'s eight first tokens land within ≈ 10 ms. Holon trails `llama-server` the same way on
Qwen3.8-27B and Qwen3-8B, so it is Holon-wide, not Muse's (`decode_b8` max gap p99 ms, the diagnosis runs, 2 rounds;
Muse's 147 here is the serving table's 148):

| Model | `chunk_with_decode` 512 | 256 | 0 | `llama-server` |
|---|---|---|---|---|
| Muse Glimmer 1.5, UD-Q4_K_XL | 147 | 80 | 353 | 55 |
| Qwen3.8-27B, UD-Q4_K_M | 156 | — | 131 | 95 |
| Qwen3-8B, Q4_K_M | 43 | — | 113 | 14 |

In return Holon's TTFT p50 is 433 against 627 ms (Muse), 510 against 1,840 (27B) and 131 against 330 (8B); it ends
the Muse burst at 6.25 s against 7.69 and serves 327 against 268 tokens a second (the diagnosis runs; the serving
table's show 313 / 267). The lever, if one is ever wanted, is to coalesce a burst's arrivals into the first step: a
few-ms admission window on an idle engine, or deferring the first decode while the queued prefill still fits the step
budget. `chunk_with_decode` 0 is not that lever: it admits the rest in one step after the first. Predicted on this
burst, not measured: a max gap of ≈ 23 ms, for a TTFT p50 of ≈ 490 ms instead of 433 (LM's 627) (§9).

**The agent trace** (acceptance 5's serving item; reported, not gated;
`local/evidence/muse_serving-agent_rtx-4090_20261219.json`): RTX 4090 (ECC on), matched as above (KV 223,712 tokens at
q8_0, `max_seqs` 4, `chunk_with_decode` 512, the table on the host), greedy, 4 ABBA rounds. Holon / `llama-server`:
TPOT p50 21.3 / 28.9 ms, TTFT p50 151 / 309 ms (paired, LM / Holon: 1.97), max gap p99 157 / 887 ms, throughput
72.6 / 70.5 tokens a second (set mostly by the trace's own pacing between turns, so not comparable with `decode_b8`'s,
while TPOT is 26% lower).

The real-client smoke (`bench/client_smoke.py`, the lock's settings): pi and
Claude Code pass; the OpenAI chat check failed on its 32-token cap (Muse has no reasoning-off, so D7 maps
`enable_thinking=False` to effort low, whose reasoning took the cap: content empty), and passed with the cap at 1,024,
which the smoke now uses.

## 9. Follow-ups (recommended, not built)

- **262,144 on an ECC-off RTX 4090** (acceptance 6): none was available at the drafter follow-up (2026-12-20); a
  plain lock-only tune at 262,144 when one is (the drafter would cut it to 131,072, D12).
- **A corpus in Muse's tokenizer, so `tune` can A/B the draft length:** `bench/offload_ctx.py` has none, so the RTX
  5090's `2.lock` drafts at D12's k 7 for every class, with no temperature-1 table (`docs/dev/v1-per-temp-k.md`'s
  `;t1=`). A bench change, then a lock-only re-tune of that lock.
- **D9's NVFP4 GGUF loading, and Q8_0:** 2(c) and 2(d) on the RTX 5090 for each, evidence only (no lock, D16).
- **2(g):** AIME 2026 × 16 and RULER at 32K and 128K, both engines, as §1 sets them (estimated 18.5–24.6
  GPU-hours).
- **Request sampling defaults from the file — affects every model's default quality** (D15; coordinator: to raise
  with the owner). GGUFs carry `general.sampling.*` (here T 1.0, top_p 0.95, top_k 64); Holon's server ignores them,
  so a client that sends only a temperature samples with no top_p / top_k, for every GGUF model, not just this one.
  Supplying them needs a `FrontendBundle` member (`core/holon/api/frontend.py:96-108`): a `holon.api` change, out of
  this 0-core milestone.
- **Bounded sliding-window KV** (D8): page release behind the window, a general core mechanism (`reclaimable`) with
  a toy proof; ≈ 4× more context per GiB for this model, 262,144 on 24 GB with room, and the drafter's KV bounded to
  its window too. Needs core lines the core does not have now.
- **Vision and video** (`mmproj`, ViT-G/14 50 layers, `use_ij_pos_encoding`, LM PR #35153): an encoder plugin, the
  `<|patch|>` / `<|video|>` placeholders and embedding injection in the frontend: its own milestone (a new input
  modality for Holon).
- **Meta's INT4 / ModelOpt NVFP4 safetensors**, an HF map; separate global/SWA KV types (LM PR #35154, open).
- **Equal arms in `bench/llama_bench.py`** (§8's RTX 5090 note): it fills a new 8K context before every pp and tg @
  d8192 repetition (≈ 12 fills, ≈ 23 s an arm), where `llama-bench` fills once per depth and restores the state, so a
  Holon arm runs about twice as long as LM's on a power-capped card. Fill one context per depth and let every later
  repetition at that depth take it from the prefix cache (the tool already checks the reuse), then re-run the RTX
  5090's pp512 @ d8192: back to ≈ 1.0 proves the clock attribution; ≈ 0.96 is Holon's prefill at the power cap, a
  real result. Matched clocks or cool-downs would hide that second effect. The cell passes the bar either way.
- **Coalescing a burst's arrivals into the first step — Holon-wide** (§8's serving note): Holon's first step takes
  only the first 1–2 arrivals of a burst and `chunk_with_decode` admits the rest a chunk a step beside their decodes,
  so each admission is one long gap for the requests already decoding (batch 8's max gap p99 147 ms on Muse, 156 on
  Qwen3.8-27B, 43 on Qwen3-8B, against `llama-server`'s 55, 95 and 14). A few-ms admission window on an idle engine,
  or deferring the first decode while the queued prefill still fits the step budget, would put the whole burst in
  the first step: predicted on Muse's burst, a max gap of ≈ 23 ms for a TTFT p50 of ≈ 490 ms instead of 433 (LM's
  627). `chunk_with_decode` 0 is not it (one step for the rest after the first: 353 ms). Not needed for any bar.
- **Batch invariance — Holon-wide, the owner's list** (R9): a row's logits depend on which rows share its step (the
  kernels' width class), which is what bounded's two speculation judgements work around. Not needed for any bar.

## 10. Risks

- **R1 — A propagation round for every lock.** `std.ops` (in all 35 newest histories), `std.mixers.gqa` (33),
  `kernels.triton_attn` (33), `std.weights.gguf` (26), `std.blocks` (24) move; recipe hashes do not. Every lock is
  re-traced; it advances when the trace is identical and its `[sites]` unchanged (§3). Not coupled to the
  device-width round: the coordinator sets the order; within about a day of each other, one shared round, run by
  whichever merges second.
- **R2 — xgrammar 0.2.8 and the special tokens** (D6): checked in step 3; the fallback is a recorded limitation.
- **R3 — The windowed prefill's speed:** block skipping is required (§3); FlashInfer's `window_left` is a step-5 lever
  only (prebuilt modules and rebuilt overlays) if a bf16 sliding prefill loses on the RTX 5090.
- **R4 — Disk:** the scratch filesystem is 98% full. Fetched: UD-Q4_K_XL, the drafter's Q4_K_M; later NVFP4, then
  Q8_0 at the RTX 5090 leg only, free space checked before each; no BF16.
- **R5 — The yardstick is not Holon's vendored pin** (D13): a gap may be llama.cpp's newer kernels; the closure loop
  reads LM's kernel choice first.
- **R6 — The upload is still changing** (U: "other quants are still uploading"): the revision is pinned; a re-upload
  of the locked file is a new build.
- **R7 — Another team edits the same kernels** (device width): rebase before the close; the kernel diff here is one
  prefill constexpr.
- **R8 — The 262,144 fit on 24 GB is thin** (§5, measured): at the locks' `max_seqs` 4, +0.23 GiB (RTX 4090, ECC
  off, projected) to +0.39 (RTX 3090) with the token table on the host, after the load-hole fix; none with the table on the device or on an ECC-on
  card. The bar is 131,072; 262,144 only on the measured pool (the start log). **Measured** (step 5, acceptance 6):
  the RTX 3090 holds 281,168 tokens at 262,144, +14,928 (≈ 0.39 GiB) over the 266,240 bar, as projected; the ECC-on
  RTX 4090 holds 223,712 (clamped); the ECC-off RTX 4090 stays projected.
- **R9 — Muse's numerics depend on the batch class** (known behaviour, step 6's diagnosis): batched prefill is not
  batch-invariant (first difference at layer 0's fused q/k/v projection, relative 2.5e-5; near-tie greedy flips), and a
  verify row differs from a decode row by rounding in the kernels' width class (first at layer 0's FFN or attention
  output, relative 1e-4 to 3e-3), growing smoothly with depth; the sliding layers add nothing over the full ones, and
  with plain run in the verify's class, row 0 is bitwise equal at widths 2, 4 and 8 on the short set. Muse's
  small baseline (KL p50 3.1e-4) amplifies it: plain at 48 sequences against plain at 8 moves KL p50 × 1.47 (Qwen3.8:
  × 0.72). The bounded spec arms sit beyond that (× 1.8–2.1, top-1 − 0.26 to − 0.34 points against plain's − 0.02),
  with DFlash2 and n-gram drafts alike. The discriminators (RTX A5000, short set) place it: at `max_seqs` 1 speculation
  passes against plain at 1 (KL p50 × 0.83, top-1 + 0.06 points), and at the failing mix with every draft rejected it
  passes too (× 1.56, plain's own class shift); no step mixes prefill with verify (a drafter turns that off); rejected
  drafts' KV writes are bitwise clean. So the gap is rounding under a time-varying batch mix: accepted drafts advance
  sequences at different rates, and each step's make-up and kernel class change. **Judged by** (coordinator, owner
  informed) two speculation judgements in `holon_judge bounded`, both under one reference and with no model constant:
  speculation at `max_seqs` 1 against plain at 1 under the existing 2× rule (the sensitive judge), and the batched arm
  against the worst plain class of 1, 8 and 48 sequences (cross-slot coverage); no bound changes for a fixed-class
  comparison. **Their power** on this model (n-gram drafts, k 7, `max_seqs` 8, 48 sessions; RTX A5000): (1), at one
  sequence, is the strict detector, failing `adoption-off-by-one` on every metric (top-1 0.65 and confident 0.66 pp
  short, KL p50 1.57× and p99 2.25× their limits); (2) detects batch-only corruption only at about 60 corrupted
  positions in about 26K verify rows (`neighbour-token`, one token id in 127), and there at threshold (KL p99 1.06×
  its limit, confident 0.001 pp short; two bit-identical runs), while at one in 509 (18 positions; an ad-hoc
  `neighbour_verify("token", 509)`, not a registered plant) it passes on every metric
  (local/evidence/muse_d12-bounded-power_rtx-a5000_20261220.json). On Qwen3.8 (DFlash2 drafts, same settings), (1)
  misses `adoption-off-by-one`: a hybrid's prefix hit is cut back to the last block with a recurrent snapshot, so at
  one sequence the plant gets only 8 opportunities in the whole run, and (1) passes; (2) catches it, KL p99 × 1.66
  its limit; `verify-writes-state` and `replay-off-by-one` fail both on every metric
  (local/evidence/muse_d12-bounded-classes_rtx-a5000_20261220.json). The merge condition is that every plant
  fails at least one judgement (owner). No limit was changed after these measurements
  (coordinator); a tighter one would be set before the data, on a new corpus or model. Batch invariance is on the owner's follow-up list.

## 11. Review log

**Round 1** (rev 1 `a740c4d3`; panel A correctness, B architecture, C numerics/performance/testability; findings in
`local/tmp/muse-glimmer/review-{A,B,C}/findings-rev1.md`): A 0 Blocker / 3 Major / 7 Minor / 6 Nit, B 0 / 7 / 7 / 5,
C 0 / 9 / 12 / 2. Applied in rev 2:

| Finding | Change |
|---|---|
| A-M1 (2(d) compares different tokens: llama-perplexity substitutes BOS; sets hard-coded) | D14: `llama_kld` substitutes BOS per chunk, sets an argument |
| A-M2, B-M6 (no BOS outside chat; BOS is a GGUF-source gap) | D6: BOS from the file in `std.weights.gguf`, the bundle's `encode`, `retokenize`; 2(b) completion case; other models' render unchanged (test) |
| A-M3, B-M2, C-M4 (the drafter needs raw embedding and head; greedy depends on (b)) | D5's units expose `raw`; D12 settled and corrected; plant `dflash_wrapped_head` |
| B-M1 (D4: un-permute at load is not core and is smaller; the style fact can fail silently) | D4 rewritten: `Linear.permute_rows` + gqa `qk_rows`; no rope kernel change |
| B-M3 (auto-advance needs unchanged `[sites]`) | §3 "Lock facts"; dry-run check before the round |
| B-M4 (two locked files break `holon serve <repo>`) | D16: one locked file; NVFP4 / Q8_0 unlocked, reported |
| B-M5 (D15 needs an ABI change) | D15: sampling defaults out of scope, a follow-up |
| B-M7 (D5's reason false; precedent is qwen4_exp) | D5 restated; D1 cites `unit.qwen4_exp.ple@1` |
| C-M1, A-m3, C-m1 (tiny config blind to the multiplier; post-norm eps plant belongs in 2(a)) | 2(a) config: multiplier 0.5, scaled head; plants `softcap_order_swapped`, `post_norm_eps_1e-5` in 2(a); 2(d)'s row dropped |
| C-M2 (window bugs: prefill-only; off-by-one only in L0) | 2(c) plant `prefill_window_off`; L0 windowed prefill at W 16 with `window_left_off_by_one`; "KV wrap" dropped |
| C-M3 (Triton window must skip blocks) | §3: KV loop starts at the window's first block |
| C-M5 (drafter KV omitted) | D12 memory, §5 row |
| C-M6 (2(e)'s head: softcap skipped, bf16 rounding) | D14: f32 head with M9 in the judge module; q8_1-emulated recording reported (C-m11) |
| C-M7 (AIME "within 2 SE" at × 4) | 2(g): × 16, paired bootstrap, ± 5 points (Qwen4's form) |
| C-M8 (RULER unequal efforts, vacuous pass) | 2(g): Muse yaml, effort `low` both, allowance, pilot < 2% length-finish, on the 5090 |
| C-M9, B (262,144 on 24 GB) | §5 table and answer; acceptance 6: 131,072 bar, 262,144 on the measured pool; D10 justified by it |
| A-m1 (style must be a fact) | moot under D4 rev 2 |
| A-m2, B-n5 (tiny pre-tokenizer `llama4`; venv) | the builder rewrites to `inkling2`; no alias; TF 5.19.0 pinned |
| A-m4, C-m7 (gate merge conditions, `gated`) | D3 |
| A-m5 (FlashInfer overlays) | §3, only if FlashInfer's path is taken |
| A-m6 (message joins; marker spelling) | D6 |
| A-m7 (grammar: header constrainable; fallback cannot enforce) | D6, R2 |
| B-m1 (Triton window first) | §3 |
| B-m2 (`std.tiered` in the closure) | D10: accepted for the 262,144 default, stated |
| B-m3 (`none` mapping belongs in `Efforts`) | D7 |
| B-m4, C-m6 (NoPE loses the fused path; rejection reason) | D3: cost stated, `rotary_dim` 0 as the lever |
| B-m5 (QSA and the `state` knob) | D2 |
| B-m6 (NVFP4 weak value) | D9: evidence, no lock, no speed bar |
| B-m7 (plants parametrized; drop the one that proves nothing) | §4 |
| C-m2 (KV read at 131K) | §5: 0.86 GiB, +6% |
| C-m3, C-m4 (2(d)'s range; top-1 binds) | 2(d) text; §4 |
| C-m5 (2(e)'s `gate_off` redundant) | `window_off` on the long set |
| C-m8, C-m9 (D12 prediction and controls) | D12 |
| C-m10 (2(a) decode steps) | 2(a): 24 decode steps |
| C-m12 (two page groups) | D2, §5 |
| Nits (A: line cites, 0.12 GB, bf16(3.87), `offset=0`; B: lineage, design.md:443, names; C: §8 numbers) | applied (`gate_proj=True` for the knob name; `muse@1` kept, as `glm_xml` / `qwen_xml`) |

**Round 2** (rev 2 `4f88411a`; findings in `review-{A,B,C}/findings-rev2.md`): A 0 Blocker / 0 Major / 6 Minor / 1
Nit, B 0 / 0 / 2 / 4, C 0 / 1 / 4 / 2. Every round-1 finding resolved. Applied in rev 3:

| Finding | Change |
|---|---|
| C2-M1 (2(a) blind to swapped norm mappings under TF's zero init) | 2(a): every norm weight randomised and asserted non-default; plant `ffn_norms_swapped` |
| A2-m1 (BOS substitution trips `clusters()`' spelling check) | D14: the BOS id spells as empty bytes |
| A2-m2 (`thinking: disabled` arrives as `enable_thinking=False`, not `none`) | D7: keyed on the kwarg from any source, in `Chat.__init__`; explicit effort wins |
| A2-m3, B r2-m1 (Triton's `kv.hnd` prefill is `device_table`-only: no bf16 sliding prefill) | §3: offered with `device_table` or `window`; the FlashInfer branch dropped (R3, step 1) |
| A2-m4 (BOS as a tokenizer setting changes every default `encode`; absent = False; `retokenize` reads `tokenizer.json`) | D6: through the source's `config()` (round 3, B r3-m1); `retokenize --bos` |
| A2-m5 (NVFP4's norms are f32 `1 + w`: `offset=0` rounds them) | D1: `minus_one` with `offset=1` kept |
| A2-m6, B r2-m2 (`permute_rows`: dense too; exact refusal rule; a skip is silent) | D4: the rule, a build error naming the unit, the quantized CPU case |
| B r2-n1 (keep today's merge cascade when the gate is off) | D3 |
| B r2-n2 (BOS by `TemplateProcessing`) | declined, D6 (A2-m4's reason) |
| B r2-n3 (always gather the q/k norm weights) | D4 |
| B r2-n4 (refuse `gate_proj` with `output_gate="none"`) | D3 |
| C2-m1 (the RTX 5090 figure with the drafter's KV) | D12: ≈ 352K (283K bf16) |
| C2-m2 (D12's likely end; the 5090 likelier to miss) | D12 |
| C2-m3 (2(g)'s cost, stop line, `max_tokens`, `-c`) | 2(g): 65,536, `-c` = slots × (prompt + `max_tokens`), the estimate, a pilot, 24 GPU-hours |
| C2-m4 (the BOS regression check needs every locked GGUF on the test host) | D6: header-only evidence record, measured now (§4) |
| C nits (§4's plant numbers; the plant test's durations) | §4 |
| A nit (drafter KV per token) | checked, no change |

Coordinator's checks (2026-12-19): every locked GGUF's `add_bos_token` and template (D6) and every locked template's
no-reasoning render (D7): no existing lock or render changes. The `general.sampling.*` follow-up is first in §9.

**Round 3** (rev 3 `5872a145`; `review-{A,B,C}/findings-rev3.md`): A 0 / 0 / 0 / 4 Nit (clean), B 0 / 0 / 1 / 0, C
0 / 0 / 1 / 2. Applied in rev 4:

| Finding | Change |
|---|---|
| B r3-m1 (`add_bos_token` as an undeclared `WeightSource` member) | D6: through `config()`, as `mask_token_id` |
| C r3-m1 (2(g)'s estimate 18.5–24.6 GPU-hours reaches the 24 GPU-hour stop line) | 2(g): the estimate beside a 30 GPU-hour line (set before any measurement) |
| C nits (fp8 L0 needs sm_89+; Holon's AIME context per sequence) | step 1 / step 4; 2(g): 67,584 a sequence |
| A nits (LM's line cite; D7's `"reasoning_effort" not in kwargs` and its three sources; Muse's `render_chat` bypasses the bundle's `encode`; `retokenize --bos` without `--source-model`) | D6, D7 |

**Round 4** (rev 4 `763ecf3b`; B and C confirm their round-3 items; `review-{B,C}/findings-rev4.md`): A, B and C
clean. The design is frozen; later changes come back to the panel.

**Step 4's code and evidence review** (`review-{A,B,C}/findings-step4a*.md`, `findings-holes.md`): one design change.

| Finding | Change |
|---|---|
| C-4a-M1 (the "rest" 1.2 GiB above §5's estimate: 262,144 out of reach on 24 GB, the drafter below 131,072) | §5 measured (RTX 4090, RTX 3090): 1.50 GiB of load holes, fixed in std.ops (`bb339074`); the 24 GB posture: host table, 262,144 without the drafter (R8), 131,072 with it (D12, coordinator: the rule applies; the start log names `--max-draft-tokens 0`) |

**Step 6's code review** (`review-{A,B,C}/findings-step6.md`): one design change.

| Finding | Change |
|---|---|
| C-6-M1 (the drafter's pool cost is 2.30 GiB, not 2.0: the RTX 4090's 131,072 with it at + 0.01 GiB) | D12's measured cost and its parts; three fixes to the verify tail's activation peak recover 0.147 GiB (2.16 GiB, after the sampler's speed trade); §5's drafter columns; the RTX 4090 takes (a), projected at + 0.15 GiB (coordinator 2026-12-19) |

**Close** (2026-12-20, coordinator): closed text-only on the three locks without the drafter; D9, Q8_0, 2(g) and the
drafter in the locks deferred (§9).
