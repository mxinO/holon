# v1 — Muse Glimmer 1.5 (30B, dense) on Holon, compared with llama.cpp

Status: **rev 1, design** (before the panel's first round; §11 logs the rounds).

**Scope.** Serve `unsloth/Muse-Glimmer-1.5-30B-GGUF` (revision `29b3d2c34632b7d5f2df1a915c00cba1657d00b2`) text-only
on single consumer cards: UD-Q4_K_XL on the RTX 4090, RTX 3090 and RTX 5090; NVFP4 and Q8_0 where they fit (§5);
the RTX 5080 once a quant of ≤ ≈ 13 GB is published (D11). Its chat protocol (recipients, reasoning, `atem` tool
calls, reasoning effort) is parsed by the server as Holon parses its other models'. Decode and prefill are compared
with llama.cpp on the same file and card. The DFlash2 drafter in the repository is assessed and measured (D12); the
vision tower is not served (§9).

**Builds on** Qwen3.8-27B's dense GGUF serving (`models.qwen3_5`, paged KV, the KV tier, locks with a 49,152-token
context), GLM's GGUF-only recipe with wrapper units and a host embedding table (`models.glm5_next`,
`std.tiered.rows@1`), Qwen4's judge forms (llama.cpp's logits on the same file, `judge/llama_kld.py`; the reference
form of `docs/dev/v1-glm.md` D15a), and M0.4's `drafters.dflash`.

**References** (`file:line` below cite them; research notes, untracked: `local/tmp/muse-glimmer/spec-refs.md`,
`holon-gap-map.md`, the parsed GGUF headers):

| Abbreviation | Reference | Version |
|---|---|---|
| **TF** | transformers `src/transformers/models/muse_glimmer/` (+ `masking_utils.py`) | main `71c2a8c1` (2026-12-18; last model change `6829bfa6a3`) |
| **LC** | llama.cpp (`src/models/muse-glimmer.cpp`, `conversion/muse_glimmer.py`) | `27c7a76` (the local reference clone) |
| **LM** | llama.cpp master | `e922afc6` (2026-12-18) |
| **HF** | `meta-models/Muse-Glimmer-1.5-30B` (config, tokenizer, template, model card, GETTING_STARTED) | `4bc2b405` |
| **U** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `29b3d2c3` |
| **UG** | Unsloth's guide, unsloth.ai/docs/models/muse-glimmer | read 2026-12-19 |

## 0. The model

**Shape** (HF `config.json` `text_config`; the GGUF keys `muse-glimmer.*` carry the same values): hidden 6656,
52 layers, 32 query / 2 KV heads × 128, SwiGLU 19,968, vocabulary 202,048, untied embeddings, trained context
1,048,576. Layers repeat [sliding, sliding, sliding, full] × 13: 39 sliding layers (window 2048) and 13 full layers
(3, 7, …, 51). 27.85 B text parameters (25.16 B in the trunk, 2 × 1.345 B embedding and head).

**Math** (TF `modeling_muse_glimmer.py`, line for line with LC's graph; spec-refs §1–§2):

| # | Piece | TF | GGUF form (LC converter) |
|---|---|---|---|
| M1 | embedding, then a **weightless** RMSNorm (eps 1e-5), no √d scale | `:411-422` | `token_embd` raw; the norm is in the graph (LC `:68-70`) |
| M2 | sandwich block: `x += post_attn(attn(in(x)))`, `x += post_ffn(ffn(pre_ffn(x)))`; the four norms centred `(1 + w)`, pre eps 1e-5, **post eps 1e-8** | `:349-393`, `:108-122` | `w + 1` stored (`norm_shift`, LC conv `:31-33`); post eps hard-coded 1e-8 (LC `:63`), no GGUF key |
| M3 | q, k, v, and a **separate** gate projection (6656 → 4096), all from the same normed input | `:280-296` | `attn_q/k/v`, `attn_gate` |
| M4 | q and k: one weightless RMSNorm per head (eps 1e-5), q then × 3.87; softmax scale 1/√128 | `:297, 316-317, 338` | `attn_q_norm` = 3.87 × 128 and `attn_k_norm` = 1 synthesized (LC conv `:64-76`) |
| M5 | RoPE θ 5e5 on the sliding layers only; **NoPE** on the full layers (`layer_rope_theta` 0) | `:319-322, 498-499` | Q/K rows **un-permuted to the interleaved layout** (LC conv `:14-23, 58-62`): LC rotates adjacent pairs (`LLAMA_ROPE_TYPE_NORM`, LC `llama-model.cpp:3506, 3531`) |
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
| BF16 | 55.73 | — |
| `dflash-…-Q4_K_M` (+ BF16, NVFP4, Q8_0 in `dflash/`) | 1.88 | DFlash2 drafter, 2.8 B, 5 layers; no embedding or head (it shares the target's) |
| `mmproj-…` | 1.66–2.06 | vision projector (not served) |

**Tokenizer:** GPT-2 BPE, 202,048 tokens, `tokenizer.ggml.pre = "inkling2"`: LM maps it to the GPT-4o split regex
with `ignore_merges` (LM `llama-vocab.cpp:3016-3021`); the regex is byte-identical to HF `tokenizer.json`'s, and HF
sets `ignore_merges: true`. LC (27c7a76) does not know `inkling2` and refuses every U file: **the llama.cpp
yardstick is LM** (D13).

**Chat protocol** (HF `chat_template.jinja`, `tokenizer_config.json` `response_template`): the prompt starts with
BOS (200000); the generation prompt is `<|start|>assistant` and the model names the recipient:
` to=self<|message|>…<|eom|>` (reasoning), `<|start|>assistant to=commentary<|message|>…<|eom|>` (an interim
message to the user), ` to=user<|message|>…<|eot|>` (the answer), ` to=NAME<|message|><atem:function_calls>
<atem:invoke name="NAME"><atem:parameter name="K">V</atem:parameter>…</atem:invoke></atem:function_calls>` (a tool
call, one per message; parallel calls are consecutive messages joined by `<|eom|><|start|>assistant`). Generation
stops on `<|eot|>` (200008) and `<|end_of_text|>` (200001); `<|eom|>` (200007) continues the turn. Reasoning effort
`low|medium|high|xhigh` (default `xhigh`) renders as a "Reasoning strength: 8|32|256|512." system line; any other
value raises in the template. Tool-call arguments must be mappings (the template raises on strings).

## 1. Goal and acceptance

**Goal.** `holon serve unsloth/Muse-Glimmer-1.5-30B-GGUF` serves the model text-only with auto defaults on the RTX
4090, RTX 3090 and RTX 5090, with reasoning and tool calls parsed, at least as fast as llama.cpp on the same file
and card.

1. **Model** (`models.muse_glimmer`, new, `derived_from` `models.qwen3_5`; GGUF only, D1): the U files load as
   published (UD-Q4_K_XL, Q8_0, NVFP4 (D9)); no conversion step.
2. **Accuracy**, by the owner's method (no fp32 runs, no full-model CPU run; bars and predictions in §4):
   - (a) **Tiny model vs transformers on the CPU:** a random tiny Muse Glimmer (TF at `71c2a8c1`, in a golden-only
     venv, committed fixtures, GLM's D2 precedent) converted by llama.cpp's own converter (interleaved Q/K, `w + 1`
     norms, synthesized q/k norms): Holon's logits ≤ 1e-4 of HF's, top-1 identical, one-shot and in 13-token
     chunks, at a length past the tiny window (window 8, so sliding and NoPE layers both bite); a prefix hit bitwise
     equal to recomputing. Plants (§4) fail it.
   - (b) **Tokenizer:** Holon's GGUF tokenizer (`inkling2`) encodes every `judge/prompts` text and an edge corpus to
     HF `tokenizer.json`'s ids; the rendered chat prompt equals HF's `apply_chat_template` ids (BOS included) for a
     conversation set covering system, tools, reasoning, commentary, parallel calls and tool results.
   - (c) **GPU self-consistency** (`judge/consistency.py`, `--parts decode,chunked`) on UD-Q4_K_XL at the locks' KV
     format, on prompts of 5K–20K tokens (the sliding windows and full layers both in play).
   - (d) **Holon vs llama.cpp's logits on the same file** (`judge/llama_kld.py`, LM, Qwen4's 2(e) method and bars),
     `v1-muse_glimmer` then `v1-long-muse_glimmer` (texts to 31K tokens: windowed regime).
   - (e) **Holon vs transformers bf16 on the same weights, full model, on the RTX PRO 6000** (D14): HF's model with
     the GGUF's dequantized weights, bf16 on the GPU, recorded once by `holon_judge golden --dtype bfloat16 --device
     cuda`; Holon scored against it with `holon_judge l2`'s comparator. The one full-scale check independent of the
     ggml kernels Holon and llama.cpp share.
   - (f) **Hard questions:** the 72 items (`judge/tasks/fn_tasks.jsonl`), Holon and LM (CUDA, same file), greedy,
     effort `high`, 16,384 new tokens at most: Holon within 5 items of llama.cpp; pooled degenerate rate no higher.
   - (g) **Benchmark** (ModelOpt's public eval skill, NEL; one config for both engines, the model card's sampling:
     T 1.0, top_p 0.95, top_k 64, effort `xhigh`): AIME 2026 × 4 samples on Holon and on `llama-server` (LM), the
     same card class; Holon's mean within 2 paired SE of llama.cpp's. A long-context check: RULER (`judge/nel/
     ruler-long.yaml`) at 32K and 128K, effort `low`, both engines; Holon within 3 points of llama.cpp per length.
3. **Exact.** Every lock run-identical × 3 (snapshot).
4. **Kernels.** L0 of every kernel at the new shapes and modes (windowed prefill W 2048 with and without the KV
   wrap, interleaved RoPE, NoPE, the gate GEMM merge, Q4_K / Q8_0 / NVFP4 at 6656 / 4096 / 256 / 19,968 / 202,048) on
   sm_86, sm_89 and sm_120; `compute-sanitizer` memcheck clean on the new shapes.
5. **Speed vs llama.cpp (LM, same file, same card; D13):** in-process decode (tg128) ≥ 1.0× `llama-bench` at depth 0
   and 8192, prefill (pp512) ≥ 0.9× at depth 0 and 8192, 3 ABBA rounds, on the RTX 4090, RTX 3090 and RTX 5090
   (UD-Q4_K_XL), and the RTX 5090 for NVFP4 and Q8_0. Below 0.8× is plan §9's kill line. Serving (`holon serve` vs
   `llama-server`, TPOT p50 batch 1 and 8, the agent trace) reported, not gated.
6. **Memory and context** (auto defaults, no hand-set memory flag): each UD-Q4_K_XL lock serves ≥ 131,072 tokens
   of context on 24 GB cards and ≥ 262,144 on the RTX 5090, `max_seqs` ≥ 4 (§5; D8). `holon serve
   unsloth/Muse-Glimmer-1.5-30B-GGUF` with no lock serves at the auto defaults (min(trained, 32,768), clamped to the
   pools; `docs/dev/v1-auto-config.md`).
7. **Chat protocol and tools** (D6): reasoning to `reasoning_content`, the answer and commentary to `content`, tool
   calls to `tool_calls` (streaming and not); `reasoning_effort` (OpenAI's levels and `none`, D7) maps onto the
   template's; named / required tool choice constrained by the grammar; a real-client agent smoke (an OpenAI client
   and Claude Code through the Anthropic endpoint) completes its fixed task.
8. **Locks** `rtx-4090`, `rtx-3090`, `rtx-5090` (UD-Q4_K_XL; `rtx-5090` also NVFP4 if D9 holds), first locks judged
   in L2's reference form (`--reference`, D14), each approved on a passing verdict; every existing lock propagated
   once at the close (the std and kernel `src` moves, R1), byte-identical traces auto-advancing;
   `scripts/ci/check_locks.py --release` passing.
9. **Core:** no change (§3).

**Non-goals** (§9): the vision tower and video; the DFlash2 drafter in the locks unless D12's measurement and the
coordinator's OK put it in; bounded sliding-window KV (D8); the HF safetensors checkpoints (BF16, ModelOpt NVFP4,
Meta's INT4); multi-GPU.

## 2. Decisions

**D1 — A new package `models.muse_glimmer`, derived from `models.qwen3_5`, GGUF only.** qwen3_5 is the closest:
zero-centred norms through its `minus_one` transform with rmsnorm `offset=1.0` (`qwen3_5/recipe.py:39-42, 88-91`,
`plugin.py`), gqa with `qk_norm`, `trained_context`, and a bundle that parses tool-call arguments to mappings
(`qwen3_5/bundle.py:40-52`), which Muse's template requires. Its GDN half, MTP head and HF map are dropped. From
`models.glm5_next`: the GGUF-only recipe (`glm5_next/recipe.py:93-94`) and wrapper units over `inner` Refs with the
host-capable token table (`std.tiered.rows@1`, `glm5_next/recipe.py:26, 120`). GGUF only because the target is the
GGUF repository and the tiny-model check runs through llama.cpp's converter (acceptance 2(a)); an HF map would be
code no gate needs. Rejected: generalizing `qwen3_5` (its recipe hash covers every Qwen3.5/3.8 lock: a Muse knob there
moves 8+ histories for nothing).

**D2 — Sliding and full layers are two gqa Refs with their own state groups.** The sliding Ref (`window=2048`,
RoPE θ 5e5) and the full Ref (no window, no RoPE) are different owners; both declare the state `"kv"` today and the
build refuses the second (`core/holon/core/assembly.py:144-160`). gqa gains a `state` knob (the `StateSpec` name;
default `"kv"`, emitted only when not default, so every existing recipe hash stays), std, ≈ 6 lines. Two page
groups, two planners; the window fact reaches only the sliding group's sites. Rejected: one Ref with a per-layer
window list (gqa's kernels take one window per site; a list is a deeper change).

**D3 — gqa knobs for this attention: a separate gate projection and NoPE** (std, gqa minor version):
- `output_gate="sigmoid_proj"`: a `gate_proj` Linear (hidden → heads·D), merged into the q/k/v GEMM by
  `Linear.merge` when the four share a type (`std/holon_std/ops/units.py:254-277`), its output `sigmoid`-multiplied
  into the attention output before `o_proj`. Today's `"sigmoid"` (the gate interleaved in a doubled `q_proj`,
  `gqa/units.py:111-112, 182-190`) is unchanged. ≈ 12 lines plus the reference oracle.
- `rope=None`: no rotation (≈ 4 lines); the fused `qk_rope_kv` path is not offered without RoPE (`_fusion` returns
  None), so NoPE layers run the composed q/k-norm and KV write. Rejected: an identity-rope plugin unit (a fake
  RoPE that the fusion would still try to fuse).

**D4 — RoPE in the interleaved layout as a std knob: `std.ops.rope@1(style="interleaved")`.** The GGUF stores Q/K
rows for adjacent-pair rotation (M5) and value transforms cannot touch quantized tensors (`core/holon/core/
build.py:342-343`), so the rotation itself changes: the oracle in `std/holon_std/ops/reference.py`, FlashInfer's
`apply_rope` with `is_neox=False` (`kernels/flashinfer/ops.py:51-52`) and a constexpr in the Triton fused
`qk_rope_kv` kernel (the pair index `(2i, 2i+1)` for `(i, i + D/2)`). General: every llama-family GGUF converted with
llama.cpp's Q/K permutation uses this layout. ≈ 30 lines std + kernel. Rejected: (i) a plugin unit gathering q and k
dims into neox order before std's RoPE (exact, since q·k is invariant under a shared permutation and the q/k norm
weights are uniform, but an extra gather per layer and no fused kernel); (ii) permuting quantized rows at load (a
core change to transforms on `QTensor`s). If the panel finds the fused kernel's constexpr costs more than the
composition, (i) is the fallback and the knob is not added.

**D5 — A sandwich block in std: `std.blocks.sandwich@1(norms, post_norms)`.** `docs/design.md:443` names this case
("First model needing sandwich norm … → `std.blocks`, minor version"). Shape as prenorm's fused residual add + norm
(`ops/units.py:28-30`): `x, h = pre_ffn.add(post_attn(mixer(in_norm(h))), h); return h + post_ffn(ffn(x))`, with
the post norms' eps (1e-8) a Ref parameter. ≈ 25 lines, a new contract (free under the ABI rule, AGENTS.md
invariant 6). The two model-specific pieces stay in the plugin as wrapper units (≈ 15 lines each):
`muse_glimmer.embed@1(inner=Ref("std.tiered.rows@1", name="token_embd"), eps)` (M1: a weightless RMSNorm after the
lookup) and `muse_glimmer.lm_head@1(inner=Ref("std.ops.lm_head@1"), scale, softcap)` (M9, on the f32 logits).
Rejected: softcap and logit-scale knobs on `std.ops.lm_head@1` (Gemma-general, but they move `std.ops`' src under
every lock for one model; revisit at the second model that needs them).

**D6 — The chat protocol as two frontend formats: `REASONING["muse@1"]` and `TOOLS["atem@1"]`**
(`plugins/holon_plugins/frontends/http/formats.py`; a bundle names one of each, `formats.py:411-412`).
- `muse@1` is a streaming message parser over `[<|start|>assistant] to=RECIPIENT<|message|>BODY(<|eom|>|end)`:
  `self` → reasoning; `user` and `commentary` → text; any other recipient → its body to the tool parser. Headers and
  `<|eom|>` are dropped. Its state starts from the prompt tail (`pipeline.py:121`).
- `atem@1` is QwenXML-shaped (`formats.py:283-293`): opener `<atem:function_calls>`; `<atem:invoke name="N">`,
  `<atem:parameter name="K">V</atem:parameter>`, values typed by the tool's schema (strings raw, others JSON with a
  raw fallback, as `response_template`'s `allow_non_json`), `esc_attr`'s entities unescaped in names; its `call()`
  builds the grammar constraint for one call's body.
- The bundle decodes with the structural special tokens kept (`<|start|>`, `<|message|>`, `<|eom|>`); today's
  bundles skip every special (`qwen3_5/bundle.py:18-19`); the stop token is cut before decode (`stream.py:45`).
- The bundle passes `bos_token="<|begin_of_text|>"` to the template (the GGUF tokenizer sets only `eos_token`,
  `std/holon_std/weights/gguf/tokenizer.py:227`; the template begins with `{{- bos_token -}}`).
- Grammar: a constrained call crosses special tokens (`<|eom|><|start|>assistant to=N<|message|>`). Step 3 checks
  that xgrammar (`plugins/pyproject.toml:17`) emits them; if not, the constraint starts after `<|message|>`, as
  `GlmXML.call` constrains from its free-text opener (`formats.py:404-408`), and the recipient header is checked
  after the fact. ≈ 180 lines in the frontend, ≈ 50 in the bundle.

**D7 — Reasoning effort.** `Efforts` probes the template (`pipeline.py:51-95`): it refuses unknown values, so the
levels resolve to low/medium/high/xhigh and OpenAI's `minimal` maps to `low`. OpenAI's `"none"` becomes
`enable_thinking=False` (`pipeline.py:114-115`), which this template ignores: a client asking for no reasoning would
get `xhigh`, the opposite. The bundle's `render_chat` turns `enable_thinking=False` into `reasoning_effort="low"`
(the template has no off) unless the request also names an effort. Default (no field): the template's `xhigh`, as
the model card recommends.

**D8 — KV: full-length pages for every layer in v1; no bounded sliding-window KV.** Per token: 52 layers × 2 × 2 ×
128 × elem = 52 KiB bf16, 27.6 KiB q8_0 (`gqa/kernels.py:79-84`); Qwen3.8-27B's is 64 KiB bf16. Bounding the 39
sliding layers to their window would cut it to 13 KiB (bf16) but needs page release in the core (`reclaimable`,
planned, `docs/design.md:896`; ≈ 100+ lines, with 116 lines of headroom another bundle plans to use). The windowed
kernels never read pages before the window, so a later release is kernel-compatible. The KV format per card is
`tune`'s choice under L2 (bf16 or q8_0); the context bars of acceptance 6 hold at q8_0 (§5). Logged as the main
follow-up (§9).

**D9 — NVFP4: load the GGUF form in `std.weights.gguf`, reversing `docs/dev/m06-lowp.md` D1 for this file.** The
source refuses type 40 today (`std/holon_std/weights/gguf/source.py:58-61`) though `kernels.ggml_cuda` already
reads ggml NVFP4 blocks with a per-tensor `scale2` (`kernels/ggml_cuda/plugin.py:408-422`). The source pairs
`<name>.weight` with `<name>.scale` into the QTensor's `scale2` and drops `.input_scale`, as the ModelOpt loader drops
`input_scale` (`std/holon_std/weights/hf/quant/modelopt.py:1-19`): activations are quantized per row on the fly
(q8_1, W4A8), never with a static scale. A `.scale` with no weight, or a type-40 tensor with no `.scale`, is refused.
≈ 25 lines. m06's D1 refused GGUF NVFP4 because no file carried a per-tensor scale; this one does. Gate: 2(c), 2(d)
on the NVFP4 file; L0 on sm_120 and sm_86. If it fails, NVFP4 is deferred and recorded, UD-Q4_K_XL unaffected.

**D10 — Placement and fit: all weights resident; `rows.place=token_embd:host` where it buys context.** The UD-Q4_K_XL
table is 0.70 GiB (Q4_K), the NVFP4 file's 1.33 GiB (Q8_0); on the host it costs one gather per prompt token over
PCIe (a 32K prompt ≈ 0.4 GB, ≈ 20 ms). `tune` measures both placements per class and keeps the host table only if
decode and prefill stay within 1% (the head, 0.70 GiB, stays on the device: it is read every token).

**D11 — The RTX 5080 when a quant of ≤ ≈ 13 GB exists.** UD-Q4_K_XL needs ≈ 13.9 GiB of device weights with the
table on the host, leaving < 0.5 GiB for KV and activations on 16 GB: not a useful fit. Unsloth's 2- and 3-bit
quants are still uploading (UG: WIP). When one of ≤ ≈ 13 GB is published, the same plugin serves it (its ggml types
are all supported by `kernels.ggml_cuda`), with the 27B's 5080 route: q8_0 KV and a host KV tier
(`std.state_tier`). Its gates: 2(c), 2(d), and D8 of `v1-qwen4-35b.md`'s smaller-quant probe (KL mean ≤ 0.05, top-1
≥ 92% against UD-Q4_K_XL, LM, RTX PRO 6000) — a smaller quant re-rounds the QAT grid (Meta: ≈ 3% perplexity), so
the probe decides whether a 5080 lock ships. Not blocking the milestone's close; escalated when a file appears.

**D12 — DFlash2: measure first, build into the locks only with the coordinator's OK.** The drafter file reads as is
in `drafters.dflash` (the names match `GGUF_WEIGHTS`, `drafters/dflash/plugin.py:41-59`; selector rank 256 /
top-k 16, conv kernel 2 / group 16, 5 non-causal sliding layers, taps at target layers 1, 13, 25, 37, 49 from
`target_layers` [2, 14, 26, 38, 50], `plugin.py:64-73, 86-91`). Two open points, settled by reading TF's
`muse_glimmer_assistant` before any run: (a) the noise/mask embedding — the plugin takes `target.shared("embed")`,
which would be Muse's *normed* wrapper (M1); TF's `get_input_embeddings()` is the normed module, LC's DFlash reads
the raw table; (b) the shared head — our wrapper softcaps the draft's scores (M9); LC's DFlash applies scale and
softcap only from the draft's own keys, which this file lacks. Greedy acceptance does not depend on (b) (a monotone
map keeps the argmax); sampled acceptance does.
- **Cost:** step 6, ≈ 1–2 days if the file loads with no plugin change: L0-drafter, bounded spec vs plain, the
  drafter's 1.88 GB beside 14.6 GiB of weights (≈ 1.75 GiB less KV: −63K q8_0 tokens on 24 GB), acceptance and
  speed at T = 1 and greedy, the same against llama.cpp's `--spec-type draft-dflash` (LM, same files).
- **Gain** (prediction): the 27B + DFlash2 gave 2.01× single-stream greedy on the RTX 4090 (`plan.md` §7.1);
  Unsloth reports 24% draft acceptance for this drafter (UG, definition not given). A dense 30B verify of 16 tokens
  costs ≈ 1.5–1.8 decode steps (M0.7's measure on the 27B) plus the drafter's ≈ 0.13: break-even near 1.7 tokens a
  verify; predicted 2.0–2.8 tokens a verify greedy and 1.6–2.3 at T = 1 (top_p 0.95, top_k 64), so 1.1–1.5× at T = 1.
- **Rule:** the drafter enters the locks only if, at T = 1 with the server's sampling defaults, single-stream TPOT
  improves ≥ 1.20× on the RTX 4090 and RTX 5090 with acceptance measured on natural text (`--corpus`), and the
  coordinator agrees. Otherwise it is a documented follow-up with the measurement.

**D13 — The yardstick is llama.cpp master (LM `e922afc6`), not Holon's vendored pin (`cbe28bb3`).** Only LM loads
`inkling2` files and applies the NVFP4 gate/FFN scales (spec-refs §2.3). Built per class (`bench/setup_baselines.sh`
pattern; CUDA, `-DGGML_CUDA_FA_QUANTS` with q8_0, `llama-bench`, `llama-server`, `llama-perplexity`,
`llama-tokenize`), `-fa on`, `-ngl 99`, the same KV format as Holon's lock. Strata has no Muse Glimmer engine
(remote `main` `eb6613fa`: only its vendored converter has the file): reported, not compared.

**D14 — Judging: the reference form for locks, plus two independent full-scale checks.**
- Locks (acceptance 8): L2's reference form (`docs/dev/v1-glm.md` D15a): Holon's own bf16-activation recording of
  UD-Q4_K_XL on the RTX PRO 6000, `max_seqs` 1, per prompt set (`v1-muse_glimmer`, `v1-long-muse_glimmer`), budgets
  calibrated from the PRO 6000 vs RTX 5090 pair and committed before any candidate; its `oracle` is acceptance 2(a)'s
  test.
- 2(d) against llama.cpp (an independent engine on the same quantized file), 2(e) against transformers (an
  independent implementation of the math, bf16, on the same dequantized weights). 2(e) needs a judge arch module
  (`judge/holon_judge/museglimmer.py`, registered in `archs.py`; ≈ 150 lines): a text causal LM over TF's classes,
  the GGUF → HF name map (Muse's `ffn_norm` is the *pre*-FFN norm; `attn_gate` → `self_attn.gate_proj`), the Q/K
  rows re-permuted, `w + 1` undone, the synthesized q/k norms dropped. Weights from the GGUF itself, so no 60 GB BF16
  download (the scratch disk is 98% full).
- **Not taken:** an L2 golden of the BF16 checkpoint. It measures Meta's QAT loss (the model card's 1.3–2.0%
  accuracy), not Holon's engine, and costs a 60 GB download. **Escalated** (§10, Q1): the coordinator's brief named
  "the BF16 HF reference"; this design reads it as 2(e) on the GGUF's own weights.

**D15 — Defaults the lock carries.** Sampling: the GGUF's `general.sampling.*` (T 1.0, top_p 0.95, top_k 64) are
the model card's; `holon serve` uses them as request defaults if the server reads them today, else the bundle
supplies them (step 3 checks). `max_seqs` 4 (as the 27B), `chunk_with_decode` 512 (M0.7's measure on the 27B,
re-measured in step 5), CUDA graphs, the grammar processor.

## 3. Core seams

None. Every piece is std (D2–D5, D9, the `inkling2` pre-tokenizer: `_PRE["inkling2"] = (None, <regex>, True)` in
`std/holon_std/weights/gguf/tokenizer.py`, plus `"llama4"` if llama.cpp's converter writes it for the tiny file,
spec-refs §2.4), kernel plugins (windowed prefill in `kernels.flashinfer`: `window_left = W − 1` and the
`use_sliding_window` modules prebuilt, ≈ 15 lines; a `WINDOW` constexpr in `kernels.triton_attn`'s prefill for
q8_0 KV, ≈ 25 lines; D4's RoPE), the frontend plugin (D6), the model package (D1, D5's wrappers, D7) and the judge
(D14). Core stays at 5,884 / 6,000 lines. Std's new knobs are emitted only when not default, so no existing recipe
hash moves; std's and the kernels' `src` do move, so every lock goes through one propagation round (R1).

## 4. Numerics and judge (thresholds and predicted verdicts, fixed now)

| Check | Threshold | Predicted |
|---|---|---|
| 2(a) tiny GGUF (LC converter, f32) vs TF fixtures: logits one-shot and 13-token chunks, 40 tokens past a window of 8 | max \|Δ\| ≤ 1e-4, top-1 identical | pass |
| 2(a) prefix hit vs recompute (CPU) | bitwise | pass |
| plant `rope_neox_on_interleaved` (style ignored) | 2(a) fails | fail (every sliding layer's q·k rotated wrongly) |
| plant `nope_rotated` (RoPE on the full layers) | 2(a) fails | fail |
| plant `window_off` (sliding layers see every key) | 2(a) fails | fail (positions ≥ 8 on the tiny model) |
| plant `gate_off` (no output gate) | 2(a) fails | fail |
| plant `post_norm_skipped` (sandwich's post norms off) | 2(a) fails | fail |
| plant `softcap_off` | 2(a) fails | fail (the tiny config sets `output_multiplier` 1 and softcap 2, so the tanh bends its logits) |
| 2(b) tokenizer ids and chat-render ids vs HF | identical | pass |
| 2(c) decode vs prefill; chunked vs one-shot (UD-Q4_K_XL, lock KV) | KL mean ≤ 0.13, p50 ≤ 0.007 (`consistency.py`'s bars) | pass: KL mean 0.005–0.03, p50 ≤ 0.002 (a dense model, no MoE routing flips) |
| 2(c) plant `window_off` on the GPU (decode and prefill alike) | — | not a 2(c) plant (both paths shift together); 2(d) catches it |
| 2(d) vs LM `llama-perplexity` base, both sets | KL mean ≤ 0.08, top-1 ≥ 88%, \|ΔPPL\| ≤ max(2%, 0.25% + 2.5 SE) (Qwen4's 2(e)) | pass: KL mean 0.005–0.03, top-1 94–98%, \|ΔPPL\| ≤ 1% (same weights, same q8_1 activation quantization; differences: bf16 vs f32 between kernels, KV format) |
| 2(d) plant `window_off` | fails `v1-long` | fail (every position past 2048 sees extra keys) |
| 2(d) plant `post_norm_eps_1e-5` (post norms at the pre eps) | reported | likely pass (a sub-noise change unless sublayer outputs are tiny): it proves nothing and is not used as a bite check |
| 2(e) vs TF bf16 on the dequantized weights, both sets, RTX PRO 6000 | KL mean ≤ 0.05, top-1 ≥ 90% | pass: KL mean 0.012–0.03 (UG: q8_1 activations add ≈ 0.011 mean KLD over weight-only; bf16 noise on top) |
| 2(e) plant `gate_off` | fails | fail |
| 2(f) 72 items vs LM | within 5; degenerate rate ≤ LM's | pass |
| 2(g) AIME 2026 × 4 | Holon mean within 2 paired SE of LM's | pass |
| 2(g) RULER 32K / 128K | within 3 points of LM per length | pass |
| 3 snapshot × 3 per lock | identical | pass |
| 4 L0, 3 SMs, memcheck | the oracles' budgets | pass |
| D9 NVFP4: 2(c), 2(d) on the NVFP4 file | 2(c)'s and 2(d)'s bars | pass, with 2(d) KL higher than Q4_K's (llama.cpp on sm_120 runs the FFN W4A4, Holon W4A8): 0.01–0.05 |
| D12 drafter: L0-drafter, bounded spec vs plain | the judge's existing bars | pass if (a) and (b) are read right |

A failure is escalated with its numbers; a bar is never moved after a measurement.

## 5. Memory fit (est.; `tune` measures)

Device weights: UD-Q4_K_XL 14.61 GiB (13.91 with the table on the host); NVFP4 15.24 (13.91); Q8_0 27.58 (26.25).
The rest, estimated ≈ 2.6 GiB: outside the allocator ≈ 0.75, activations and logits at a 4K step ≈ 1.0 (6656-wide
residual, the 19,968 FFN, 202,048 f32 logits per sampled row), graphs and workspace ≈ 0.3, slack ≈ 0.5.

| Card (MiB) | Left for KV, table on device / host | KV tokens, q8_0 (27.6 KiB) | bf16 (52 KiB) | Default context (the bar) |
|---|---|---|---|---|
| RTX 4090, 3090 (24,564 / 24,576), UD-Q4_K_XL | ≈ 6.8 / 7.5 GiB | ≈ 259K / 286K | ≈ 138K / 152K | 131,072 at q8_0 (3.45 GiB a full-length sequence; 4 sequences share the pool) |
| RTX 5090 (32,607), UD-Q4_K_XL | ≈ 14.6 / 15.3 GiB | ≈ 556K / 582K | ≈ 295K / 309K | 262,144 (q8_0, or bf16 if `tune` keeps it) |
| RTX 5090, NVFP4 | ≈ 14.0 / 15.3 GiB | ≈ 532K / 582K | — | 262,144 |
| RTX 5090, Q8_0 | ≈ 1.7 / 3.0 GiB | ≈ 63K / 114K | — | 65,536 (table on the host); a fit below 32K defers Q8_0 |
| RTX 5080 (16,303) | < 0 (host table) | — | — | none (D11) |

Long contexts read KV at decode: at 131K tokens the 13 full layers read 1.7 GiB (q8_0) a token beside 13.9 GiB of
weights (+12% per token); the sliding layers read ≤ 2048 keys each.

## 6. Step 0 — measure before freezing

| # | Measure | Decides |
|---|---|---|
| N0 | LM `e922afc6` built per class (sm_86, sm_89, sm_120) under `bench/.envs/`; `llama-bench` UD-Q4_K_XL tg128 / pp512 at depth 0 and 8192 on the RTX 4090, 3090 and 5090 (clock-screened); `llama-tokenize` on the judge prompts | §1.5's denominators; 2(b)'s second witness |
| N1 | LM's DFlash2 acceptance on natural text at T = 1 and greedy (`llama-server --spec-type draft-dflash`, `--spec-draft-n-max 15`), RTX 4090 | D12's prediction checked before any Holon work on it |
| N2 | TF `muse_glimmer_assistant`: the drafter's embedding (normed or raw) and its head (scaled and softcapped or raw) | D12 (a), (b) |

## 7. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | N0–N2 (one cluster desktop at a time; LM builds in the persistent container) | evidence; denominators | 1.5 |
| 1 | Std and kernels: gqa `state`, `output_gate="sigmoid_proj"`, `rope=None` (D2, D3); rope `style="interleaved"` (D4); `std.blocks.sandwich@1` (D5); windowed prefill in FlashInfer and Triton; `inkling2`; reference oracles and CPU providers; unit tests (parametrized into the existing gqa / rope / block tests) | L0 on sm_86 at the new shapes; affected tests | 3 |
| 2 | `models.muse_glimmer` (recipe, wrappers, bundle); `testing/holon_testing/museglimmer_files.py` + committed fixtures from a golden-only venv (TF `71c2a8c1` pinned); `plugins/tests/test_muse_glimmer_cpu.py`; the plants | 2(a), 2(b); **stop 2: tiny model exact** | 2 |
| 3 | D6, D7: formats, bundle decode, BOS, efforts, grammar check; conformance tests from recorded real outputs (parse ∘ render round trip) | acceptance 7 (unit level) | 2 |
| 4 | First output on GPUs 0–1 (A5000, UD-Q4_K_XL fits); 2(c); 2(d) and 2(e) on the RTX PRO 6000 (judge module D14); L0 on sm_89 and sm_120, memcheck; 2(f) | 2(c)–(f), 4; **stop 4: first correct output** | 3 |
| 5 | Speed (§1.5) on the 4090, 3090, 5090; closure loop per losing cell; the fit (§5), D10's placement; `chunk_with_decode`; serving vs `llama-server` reported; real-client smoke | acceptance 5, 6, 7; **stop 5: the speed table** | 3 |
| 6 | D9 NVFP4 and Q8_0 on the RTX 5090; D12's drafter measurement in Holon (if N1 is promising) | 2(c), 2(d) on each; D12's rule; escalation for the drafter | 2 |
| 7 | 2(g) (AIME, RULER) on cluster cards, both engines; locks (`tune --new-model --reference`) per class; propagation of every existing lock; full suite (GPU-sharded, and once with no GPU visible); `run_all.sh`; `check_locks.py --release`; the panel's code review; plan §10, README | acceptance 2(g), 3, 8, 9; **stop 7: ready for the close** | 3 |

## 8. Comparison protocol

`bench/llama_bench.py` against `llama-bench` (LM), same GGUF, same card, the lock's KV format on both, `-fa on`,
depth 0 and 8192, tg128 and pp512, 3 ABBA rounds (6 within 3% of a bar), clock screen before and after. Serving:
`bench/run.py` (`holon_http_text` against `llama-server` matched to the lock's batch, KV and size), natural-text
corpus, greedy and T = 1. Every record names the GPU only.

**Predicted (decode, batch 1, UD-Q4_K_XL, 14.9 GB read a token):** RTX 4090 17–19.5 ms, RTX 3090 18.5–21 ms, RTX 5090
9.5–11.5 ms; against LM 1.00–1.10× (the release gate's range on Qwen, 1.04–1.11×). Prefill pp512: 0.95–1.10× at
depth 0, 0.90–1.05× at 8192.

## 9. Follow-ups (recommended, not built)

- **Bounded sliding-window KV** (D8): page release behind the window, a general core mechanism (`reclaimable`) with
  a toy proof; ≈ 4× more context per GiB for this model. Needs core lines the core does not have now.
- **Vision and video** (`mmproj`, ViT-G/14 50 layers, `use_ij_pos_encoding`, LM PR #35153): an encoder plugin, the
  `<|patch|>` / `<|video|>` placeholders and embedding injection in the frontend: its own milestone (a new input
  modality for Holon).
- **DFlash2 in the locks** if D12's rule passes late or the coordinator defers it.
- **Meta's INT4 / ModelOpt NVFP4 safetensors**, an HF map; separate global/SWA KV types (LM PR #35154, open).

## 10. Risks and open questions

- **R1 — A propagation round for every lock.** std (`gqa`, `ops`, `blocks`, `weights.gguf`) and kernel plugin
  (`flashinfer`, `triton_attn`) `src` change; recipe hashes do not. Every lock is re-traced; byte-identical traces
  auto-advance. Mitigation: knobs default to today's code paths; one round at the close, coordinated with the
  device-width bundle's round (one cluster pass for both if they close together).
- **R2 — xgrammar and special tokens** (D6): fallback recorded in D6.
- **R3 — FlashInfer's sliding-window modules** must prebuild on three SMs (`kernels/flashinfer/prebuild.py:34`);
  fallback: Triton prefill with `WINDOW` for every KV format.
- **R4 — Disk:** the scratch filesystem is 98% full (≈ 288 GB free). Downloads: UD-Q4_K_XL (done), NVFP4, Q8_0, the
  drafter; no BF16.
- **R5 — The yardstick is not Holon's vendored pin** (D13): a gap may be llama.cpp's newer kernels; the closure loop
  reads LM's kernel choice first.
- **R6 — The upload is still changing** (U: "other quants are still uploading"): the revision is pinned; a re-upload
  of a file we lock is a new build.
- **R7 — Interleaved RoPE in the fused kernel** (D4): if it slows `qk_rope_kv`, D4's fallback.
- **R8 — Another team edits the same kernels** (device width): rebase before the close; the kernel diffs here are
  small and local.
- **Q1 (to the coordinator)** — D14: 2(e) on the GGUF's own weights in place of a BF16-checkpoint golden. Default
  if no answer: D14 as written.
- **Q2 (to the coordinator)** — D12: the drafter enters v1 only by its rule and your OK.
- **Q3 (to the coordinator)** — D11: the RTX 5080 waits for a ≤ 13 GB file; not a close blocker.

## 11. Review log

(empty: rev 1 goes to the panel after the coordinator's read.)
