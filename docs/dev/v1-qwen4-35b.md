# v1 — Qwen4-35B-A3B on Holon, compared with Strata

Status: **closed 2026-12-07** (rev 7 as approved, the panel's rounds 1–5 applied, §11; `docs/plan.md` §10, the
Qwen4-35B-A3B status; §12 the build and speed record).

**Scope.** Serve `unsloth/Qwen4-35B-A3B-GGUF` (revision `85a51187d937d87d799be9a10fa30732ee31432c`) text-only,
with its MTP head, on single consumer cards (RTX 5080 16 GB, RTX 4090 / 3090 24 GB, RTX 5090 32 GB); compare decode
and prefill with Strata at `209be8e61` (2026-12-05); where Holon is slower, find and close the gap (§9).

**Builds on** FN (`docs/dev/v1-flash-next.md`: `models.qwen4_exp`, QSA, hyper-connections, PLE, the MTP head, the
offload store with aux experts), GLM (quantized tensors dequantized at load, `DSAMLA.adopt_weights`), auto-config and
the pip release (`docs/dev/v1-pip.md`).

**References** (`file:line` below cite them):

| Abbreviation | Reference | Version |
|---|---|---|
| **LCm** | llama.cpp (`src/models/qwen4exp.cpp`, `conversion/`) | `db7654fe6d7538b54dd2fb055e362281edd88da4` (2026-12-05, the last qwen4exp commit; PR #33626 merged as `74e7f4465`) |
| **LCo** | llama.cpp, FN's | `27c7a76` |
| **HFx** / **HFmoe** | transformers 5.26.0 `models/qwen4_exp` / `models/qwen4_moe` | PyPI wheel |
| **St** | Strata | `209be8e61` (2026-12-05), MIT |

Research notes behind this doc (untracked, `local/tmp/qwen4/`): the parsed headers of every file named here, the
merged-tensor layouts checked numerically against the BF16 checkpoint `Qwen/Qwen4-35B-A3B` @ `849378c8`, Strata's
build, preparation and launch paths read from source, and the panel's CPU simulations (`review-{A,B,C}/`).

## 0. The model, as a delta to Qwen3.8-Flash-Next

**Same architecture.** `general.architecture` is `qwen4exp`, as FN's. HFmoe's `qwen4_moe` is a pure subclass of
HFx's `qwen4_exp` (`modular_qwen4_moe.py:19-27, 130-185`; an AST comparison of the 48 top-level classes and
functions finds no math difference). LCm's graph math for the trunk is unchanged since LCo; what changed is the file
format. So the work is a new shape and a few format changes, not a new model family.

**Shape** (every value read by `facts()` from the GGUF keys today, `recipe.py:62-83`):

| | Qwen4-35B-A3B | Flash-Next |
|---|---|---|
| layers | 40 = 10 × (3 GDN + 1 QSA) + MTP `blk.40` (`block_count` 41, `nextn_predict_layers` 1) | 48, no MTP in file |
| hidden, HC rank | 2048, 256 | 2560, 320 |
| QSA | 16 q / 2 kv × 256, rotary 64, θ 1e7; indexer 4 × 128, budget 2048, ratio 4 | 24 q / 2 kv |
| GDN | 16 k / **32** v heads × 128 | 16 / 48 |
| MoE | 256 experts top-8, I 512; shared expert I 512 | 512 top-10, I 640 |
| PLE | layer 1, 16 heads × **128**, 160,003,584 rows (Σ sizes 160,003,086 padded to **512**) | 16 × 160, 320,001,536 rows |
| vocab | 248,320 | same |

**Format deltas** (GGUF tensor names; layouts verified against the BF16 checkpoint, max error at Q8_0's 0.004 of
the max where the right order is used and ≈ 1.0 for any other order):

| # | Delta | Layout |
|---|---|---|
| F1 | GDN `attn_qkv_gate` [2048 → 12288] replaces `attn_qkv` + `attn_gate` | rows q, k, v (tiled), z (tiled), a block concatenation (LCm `conversion/qwen.py:524-550`; graph `qwen4exp.cpp:691-705`) |
| F2 | GDN `ssm_beta_alpha` [2048 → 64] replaces `ssm_beta` + `ssm_alpha` | rows **beta then alpha** (LCm `qwen4exp.cpp:1122-1134`): the reverse of FN's runtime `merge_ab` (a then b) |
| F3 | `hc_{attn,ffn}_down_inject` [8192 → 260] replaces `hc_*_down` + `hc_*_inject`, every layer and the MTP block | rows down 0–255, inject 256–259 (LCm `qwen4exp.cpp:381-389`); `output_hc_down` and `nextn.hc_head_down` stay unmerged [8192 → 256] |
| F4 | HC weights quantized. Trunk: `hc_*_down_inject`, `hc_*_up`, `output_hc_*` Q8_0 (`hc_*_up`, `output_hc_up` Q6_K in UD-IQ3_S / UD-IQ2_M). MTP block: `blk.40.hc_*`, `nextn.hc_head_*` and `nextn.eh_proj` **Q5_K** in UD-Q4_K_XL, **Q4_K** in UD-Q3_K_XL / UD-IQ3_S / UD-IQ2_M | FN's were BF16 |
| F5 | PLE table rows padded to 512 | FN's recipe pads to 128 (`recipe.py:86, 149`) |
| F6 | MTP in-file: `blk.40.*` (QSA + MoE + shared expert + HC, the trunk's names) and `blk.40.nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}`; embedding and lm_head are the trunk's | `eh_proj` [4096 → 2048] merged on the **input** columns: [fc_embedding ‖ fc_hidden] (block-aligned: 2048 % 256 = 0); every norm stored as w + 1 (Strata's pack stored w) |
| F7 | `tokenizer.ggml.pre` = `qwen4`: the `qwen35` split regex, **no** normalizer, BPE `ignore_merges` (LCm `llama-vocab.cpp`; HF `tokenizer-compat/tokenizer.json`) | tokens and merges identical to FN's |
| F8 | `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` are CONTROL tokens | FN's: USER_DEFINED |
| F9 | chat template: efforts {xhigh, high (default), low, off}; a system line "Reasoning effort is set to …"; generation prompt `<think>` with no newline; thinking off ends the prompt `<think></think>`; tool results in a `<|im_start|>tool` turn | FN's: {xhigh, medium, low} |

No GGUF key records F1–F3: LCm merges whether or not it exports MTP (`--no-mtp` writes merged tensors and no
`nextn_predict_layers`), and skips the merge for FP8, pre-quantized, Hadamard-folded and LoRA sources, which still
write `nextn_predict_layers` (LCm `conversion/qwen.py:379-384, 526-528`). LCo writes `nextn_predict_layers` 1 with
split tensors (FN's tiny file). So the layout is read from the tensor names (D1).

**MTP math** (LCm `qwen4exp.cpp:590-683`, after `0a069810e`): `R_s = eh_proj · [enorm(e) ; hnorm(R)_s]` per stream s
with hnorm **pooled** over all 8192 features (the head's form today, `mtp_head/units.py:66`); one sparse QSA layer
(`compress_ratios[40]` = 4) with MoE and the shared expert; logits from `nextn.hc_head_*` then the trunk's `output`.
The k draft steps reuse the one block, each feeding back its own residual: what `drafters.mtp` does with
`carries="residual"`. llama.cpp's PR merge itself still normalized per stream; `0a069810e` made it pooled ("target
output unchanged, draft acceptance improves"). Strata's default is pooled too (St `generate.cpp:1196-1198`).

**Files** (UD-Q4_K_XL; GB = 1e9):

| Part | Bytes | Types |
|---|---|---|
| shard 1 | 24.72 | routed experts 21.39 (Q4_K / Q5_K / Q6_K; 2.089 MB per expert per layer on average), MTP block 0.59 (Q5_K), the rest 2.72 (Q8_0, `output` Q6_K 0.42, `token_embd` IQ4_NL 0.29, F32 norms and routers, BF16 indexer and PLE projections) |
| shard 2 | 11.52 | the PLE table, IQ4_NL, identical for every quant from UD-IQ1_S to UD-Q4_K_XL |
| `MTP/mtp-…-Q8_0.gguf` | 2.01 | the same block in Q8_0 under the same names, plus its own Q8_0 `token_embd` and `output` |

Smaller quants for the 16 GB card (shard 1 / per expert per layer): UD-Q3_K_XL 19.36 GB / 1.576 MB, UD-IQ3_S
18.29 / 1.516, UD-IQ2_M 15.09 / 1.217. None fits 16 GB without offload. Every type in these files is in
`kernels.ggml_cuda`'s `TYPES` (`plugin.py:112-114`). All 82 F32 router tensors are bf16-exact (panel C's check), so
`moe.router_dtype=bfloat16` is exact here.

## 1. Goal and acceptance

**Goal.** `holon serve unsloth/Qwen4-35B-A3B-GGUF` serves the model text-only with its MTP head, from the published
files and nothing else, with auto defaults on each card class; at least as fast as Strata wherever we can make it so.

1. **Model** (`models.qwen4_exp`, generalized, not forked): the published files load as they are (no conversion
   step); the layout is chosen per tensor family from the file's tensor names (D1), so FN's split files keep loading
   unchanged; the in-file MTP head drafts by default; the unsloth Q8_0 sidecar loads through the same rules
   (`mtp.path`), so the matched arm can use it.
2. **Accuracy, by the owner's method** (no fp32, no full-model CPU run):
   - (a) The tiny model on the CPU, converted by LCm (merged tensors, the in-file MTP block), against FN's committed
     HF fixtures: logits ≤ 1e-4 with top-1 identical (one-shot and 13-token chunks), a prefix hit bitwise equal to
     recomputing, and the GGUF MTP head ≤ 1e-4 against a **new fixture key `mtp_hf`**: SGLang's pooled reference
     (`mtp_pooled`) over HF's own float `fc_embedding` / `fc_hidden` / norms, independent of the GGUF layout and of the
     +1. Only these layout-sensitive tests run on the LCm file; the rest of FN's tiny suite stays on the LCo file.
     The plants `gdn_ba_swapped`, `gdn_z_heads_untiled` and `mtp_eh_halves_swapped` fail them. Fixtures: `mtp_hf` is
     appended, every existing key checked bitwise unchanged; the LCm file gets its own env var and sha256 pin beside
     `FN_TINY_GGUF` / `GGUF_SHA256` (`test_qwen4_exp_cpu.py:39, 51-59`), and `gguf_files.convert` states its MTP choice
     explicitly (`gguf_files.py:41-48`) instead of relying on `slice_blocks` zeroing `nextn_predict_layers`.
   - (b) The tokenizer: Holon's GGUF tokenizer encodes every `judge/prompts` text and a fixed edge corpus (strings
     that `ignore_merges` and NFC change: `俱乐部`, `加拿大`, `新加坡`, decomposed accents, Hangul jamo) to the same ids
     as HF's `tokenizer-compat/tokenizer.json` @ `849378c8` (`plugins/tests/test_gguf_source.py`, `ac399a27`; it fails
     with NFC or without `ignore_merges`); and once against LCm's `llama-tokenize`, recorded as evidence.
   - (c) GPU self-consistency (`judge/consistency.py`) on UD-Q4_K_XL **at the locks' q8_0 KV** (D12): decode vs
     prefill and chunked vs one-shot, KL mean ≤ 0.13 and p50 ≤ 0.007; MTP vs plain KL mean ≤ 0.02 and p99 ≤ 0.3 over
     ≥ 100 agreeing positions on 8 chat prompts (FN's bars, unchanged); the plant `qsa_decode_select_shift` fails it.
     At q8_0 KV the paged prefill moves from FlashInfer to `triton_attn` (`triton_attn/plugin.py:182, 216-221`); the
     bars are not rebased: a failure is rerun at bf16 KV to separate the provider's share, and escalated.
   - (d) The 72 hard items (`judge/tasks/fn_tasks.jsonl`), Holon and llama.cpp (LCm, CUDA, the same file) greedy,
     thinking on (the template's default, `high`), 8,192 new tokens at most: Holon within 5 items of llama.cpp;
     degenerate answers judged on pooled rates, Holon's no higher than llama.cpp's (the owner's ruling of 2026-10-24,
     `v1-flash-next.md` §19); the answers and an 8-item sample dump saved. The `llama` engine requests
     `"return_tokens": true` and decodes with the bundle (D10); `llama-server -c` ≥ the longest prompt + 8,192 and
     `--parallel 1`; `/completion` has no stop-ids field (generation stops at the vocabulary's end-of-generation
     tokens), so the engine cuts at the bundle's stop ids itself.
   - (e) **Gated** (rev 2; bars rev 3): Holon against llama.cpp's own logits on the same file, on the RTX PRO 6000.
     `llama-perplexity --kl-divergence-base` (LCm, `-c 4096 --chunks 16`) writes the base over a text file the tool
     lays out as `v1-qwen3_5`'s texts (chat, code, Chinese, agent: 33,396 tokens, ≈ 8 chunks) then `v1-long`'s; a new
     `judge/llama_kld.py` reads the base's token ids and full-vocabulary log-probs (LCm `perplexity.cpp:144-172,
     1686-1720`) and scores those same ids in Holon. llama.cpp tokenizes the text with special-token parsing off, so
     chat markup is plain text; Holon must not retokenize. One prefill per chunk; the deployment all-resident, q8_0
     KV, 4K steps. Compared: the second half of each chunk (32,752 positions; QSA selects there, `dense_limit` is
     2,051). The gated KL is `holon_judge.compare.metrics`' bucketed KL at **k = 256** (rev 5): the golden's top 256
     from the base's full row, Holon's `prompt_logprobs=256` (≈ 1M values per chunk; Holon returns prompt logprobs
     only as top-k lists, `core/holon/core/executor.py:645-668`, so a full 248,320-wide row per position is not on
     offer). The golden's top 256 is taken over the base's **unclamped** entries only, padded with log-prob −inf
     (`compare.py:146-147` skips p = 0); its tail is Σ exp(stored) over the unclamped entries outside the top 256,
     summed directly (never 1 − Σ, which cancels to noise at confident positions); the clamped entries' mass is
     reported as a bound, ≤ n_clamped · e^{min_log_prob}. The KL is a lower bound of the full KL where no golden id is
     missing from Holon's list and an estimate where one is imputed (`compare.py:12-18`); at k = 20 it already holds
     95–100% of bf16-scale KL (`compare.py:13-19`), so the gate is lenient by ≤ ≈ 5% at its bar. The imputed
     (`missing`) ids and the clamped-mass bound are reported beside it. The comparator treats −inf golden slots as
     padding (step 1; today `kl_topk` counts them missing and imputes mass to them, `compare.py:138-145`). Top-1 is the base's stored argmax, ties to the first index, as
     llama.cpp's (`perplexity.cpp:191-250`). The base stores log-probs clamped at max − 16 nats as 0
     (`perplexity.cpp:79-107`): the tool counts and reports clamped targets. llama.cpp's NLL comes from its own
     printout, not the base: run with `--ppl-output-type 1`, which prints the running mean NLL to 6 decimals
     (`perplexity.cpp:628-633`); the per-chunk mean is NLL_k = k·av_k − (k − 1)·av_{k−1} (2,047 positions each, good
     to ≈ 1.6e-5 nats), and the reference PPL is exp of the final mean.
     Bars, consistent with llama.cpp's own KL / top-1 relation (`tools/perplexity/README.md:115, 125`: KL 0.031 ↔
     top-1 91.9%, 0.109 ↔ 85.6%): **KL mean ≤ 0.08, top-1 agreement ≥ 88%, |ΔPPL| ≤ max(2%, 0.25% + 2.5 SE)**, the SE
     the paired one, `compare.py`'s form (`:47-48, 61-67`): Holon's per-cluster mean NLL minus llama.cpp's, its SE
     across clusters, each whole chunk assigned to the cluster holding most of its scored positions (the tool's own
     offsets): one chunk of `v1-qwen3_5` (several texts each), one `v1-long` document (its 8 chunks score 5
     documents, 1–3 chunks each: 13 clusters in all; another count is an error before scoring); never llama-perplexity's printed ±, which is the unpaired spread of the NLL itself. Reported beside them, not gated: Holon at bf16 KV against the same base and against
     Holon at q8_0 KV (the path floor). The plants `gdn_z_heads_untiled` (gross) and `shexp_gate_off` (moderate, an
     existing plant; FN measured it at KL mean 0.173 / 0.190 against clean Holon, `v1-flash-next.md:3514`) fail it.
     So 2(e) sees bugs about `shexp_gate_off`'s size; smaller bugs that act on every path alike (FN §22.5's four at
     0.025–0.03) are 2(a)'s, on the tiny model. If a plant passes, the gate is blind: escalated, and the bar tightened
     before the clean result is read.
3. **Exact.** Every lock run-identical ×3 (snapshot); on the RTX PRO 6000, the offload store at a capped fit with
   MTP experts in the store is byte-identical to all-resident (FN acceptance 4's check); the PLE table RAM vs SSD
   byte-identical.
4. **Kernels.** L0 of every kernel at the new shapes (QSA 16 heads / G 8, GDN HV 32, HC 2048 × 256, PLE 128,
   ggml MoE E 256 top-8 I 512 in Q4_K / Q5_K / Q6_K; Q5_K's mmq pass proof on sm_86 / sm_89, `PASS_PROVEN`) on
   sm_86, sm_89 and sm_120, `compute-sanitizer` memcheck clean.
5. **Speed vs Strata** (D11 here, §8): decode ≥ 1.0× and prefill ≥ 0.9× of Strata's recommended arm (S-rec) at 1K,
   4K and 32K, drafting off and MTP matched, on the RTX 5080, RTX 4090 and RTX 5090 (the RTX 3090 reported if a
   desktop is free). Below 0.8× is plan §9's kill line (rework before features). Every cell below 1.0× gets §9's
   closure loop; each lever kept or reverted is reported with its numbers.
6. **Memory.** Every lock serves 33,792 tokens (D11's 32K row) at auto defaults: no hand-set memory flag, no swap,
   no CPU expert compute; on a host short of RAM, the PLE table from the SSD (FN's spill, `deploy.py`, its message
   in neutral words, D5).
7. **Locks** `rtx-5080`, `rtx-4090`, `rtx-5090` (and `rtx-3090` if a desktop is free), `tune --new-model`, each
   approved on a passing verdict, **one lock per class for this repo** (D13); every existing lock propagated once at
   the close with byte-identical traces and FN's recipe hashes unchanged (R6), and `scripts/ci/check_locks.py
   --release` passing.
8. **Core:** no change (§3). Std and plugins only.

**Non-goals.** The vision tower (`mmproj-*.gguf`, a follow-up: its own encoder and the `ple_embd_token` image
placeholder, LCm `qwen4exp.cpp:116-120`); the engram swap (`--ple`-style table from another file: works today by
naming the file, not a feature here); DFlash2 for Qwen4 (RadixArk's pack; Strata cannot run it either, St
`docs/QWEN4_35B.md` §13); Strata's suffix drafter in Holon; multi-GPU; concurrency beyond the locks' `max_seqs`.

## 2. Decisions

**D1 — Generalize `models.qwen4_exp`; the layout comes from the tensor names** (rev 2; rev 1's
`nextn_predict_layers` key was wrong both ways, §0). `std.weights.gguf`'s `config()` adds `cfg["gguf_tensors"] =
{name: shape}` (model-agnostic; it already derives `tie_word_embeddings` from the names, `source.py:80-82`; config
is never serialized, `engine.py:130, 150`). The recipe sets each knob from one tensor family, as LCm's
`create_merged` does, and refuses a file that mixes forms within a family:
- `fused_qkvz` ← `blk.{i}.attn_qkv_gate.weight`; `fused_ba` ← `blk.{i}.ssm_beta_alpha.weight` (GDN layers);
- `fused_down_inject` ← `blk.{i}.hc_attn_down_inject.weight` / `hc_ffn_down_inject` (every block, MTP included);
- the PLE table's rows ← the shape of `per_layer_token_embd.weight` (D4);
- the head's form ← the trunk's HC merge, `hc_attn_down_inject` (D5).

Knobs are emitted only when true (`.with_(fused_qkvz=True)`, the `fused_index_qk` pattern, `recipe.py:119-120`), so
FN's recipe term, and with it every FN lock's `recipe` hash (`sha256:db4888ba…`), stays byte-identical. The hash
covers the whole `WeightMap` too (rules in order, `skip`, `root`: `plans.py:137`, `terms.py:73-100`), so a design
constraint: **FN's rule tuple, its order, `skip` and `root` stay byte-identical**, and the merged-form rules are
added only when their knob is true (`rules(prefix)` must reproduce FN's tuple exactly). A `model`-marked CPU test
checks both FN histories' newest locks (IQ2_XS, IQ3_S) from the cached headers (R6). Rejected: a GGUF key (none records the merges); "declare both forms,
adopt whichever loads" (the loader requires every declared parameter filled and every tensor mapped,
`build.py:385, 391, 414-417`: a core change); a fork `models.qwen4` (700 duplicated lines for four layouts).

**D2 — The merged tensors are adopted whole by the units, which split their outputs** (F1–F3, F6). `WeightRule` maps
one tensor to one target (`core/holon/core/build.py:327-337`) and transforms refuse quantized tensors (`:343-344`), so
a split at load would be new core API (multi-target rules, a look inside a quantized layout, an ABI bump, all 27
histories); the units already run these projections merged (`gdn/units.py:228-252`, `gqa/units.py:229-232`,
`ops/units.py:254-279`), so adopting the merged form is the smaller seam. Knob names follow the code's convention:
`fused_*` = the checkpoint stores it fused (`qsa/units.py:107`, `moe/units.py:291`), `merge_*` = merged at runtime.
- `std.mixers.gdn@1(fused_qkvz=True, fused_ba=True)`: one `in_proj_qkvz` linear (`out` = channels + HV·DV), its
  output split [channels | HV·DV] into column views (`gdn_triton`'s conv and `gated_rmsnorm` take strides,
  `kernel.py:96, 144`; a and b keep today's `.contiguous()`); one `in_proj_ba`, split [b: HV | a: HV] — **b first**,
  the reverse of `merge_ab`'s. The split order lives in one helper used on every device, which the plants
  `gdn_ba_swapped` and `gdn_z_heads_untiled` patch. `merge_ab` with `fused_ba` raises (`finalize_weights` reads
  `in_proj_a`, which the fused build lacks); the recipe never emits both. The verify path's `saved_x.copy_(qkv)`
  takes the view; z is not saved (rewind does not need it).
- **CPU: the fused linears run as loaded**, no `Linear.split` (rev 2). Panels A and B measured CPU f32 `F.linear`
  row-invariance at widths 6–512 on the 64-token grid the prefix hit uses (1, 8, 48 threads; 50 seeds): bitwise;
  only 1-row against n-row calls differ, equally for split and fused. `in_proj_ba` has `in_proj_ab`'s shape, so
  `gdn/units.py:174-176`'s CPU caution is about one-row calls, not fusion. Acceptance 2(a)'s prefix-hit test judges;
  if it ever fails, GDN slices its dense weight (no `std.ops` change). **Step 1: it failed for `in_proj_ba`** on the
  tiny model (the 2·HV-row call's bits depend on the call's rows), so off CUDA `GDN._ba` runs its dense weight's two
  halves apart and concatenates; CUDA runs the fused linear. Both feed the same `_split`, so the row order (b, then a)
  and the plants are shared; only the CPU's bits differ from a fused call, and the CPU reference is HF's fixture.
- `std.hyper` `_HC(fused_down_inject=True)`, set only for `gr_block`'s two `_HC`s: one `down_inject` parameter
  [rank + n, n·H], sliced into `down` and `inject` inside `mix()` (views made in `__init__` would point at the meta
  tensor that `adopt_weights` replaces). The decode kernel takes separate `down_ptr` / `inj_ptr` (`hc_triton/
  kernel.py:47-52`), the prefill path concatenates them (`:345`, a copy per call: part of L1); no kernel change.
- `std.spec.mtp_hc_head@1(fused_fc=True)`: one `fc` Linear(2H → H) (the sibling `MTPHead`'s attribute name,
  `units.py:30`) over `cat(enorm(e) per stream, hnorm(R)_s)` as [T·n, 2H] (LCm `a105b192`'s form). The split form
  (`fc_embedding`, `fc_hidden`) stays for Strata's packs. The head runs over every token of a step (`write_kv`,
  `_input`): at a 4,096-token step the cat is 4096 × 4 × 4096 bf16 ≈ 134 MB transient (§5), and 8·T·H² MACs against
  5·T·H² split — negligible against the trunk. A column split at load (block-aligned) would need byte slicing of a
  QTensor in the unit; not worth it.

**D3 — Quantized HC weights are dequantized at load into the model dtype (bf16), a recorded rounding** (F4).
`_HC.adopt_weights` dequantizes with the vendored gguf-py (the GGUF oracle; Q8_0, Q6_K, Q5_K, Q4_K), as GLM's
`DSAMLA.adopt_weights` does (`qsa/units.py:306-320`), and requires `q.logical_shape` to equal the parameter's shape
exactly (DSAMLA checks only `numel`; a transposed `up` would pass that). `std/holon_std/hyper/plugin.toml` gets the
`[provenance]` stamp for the vendored gguf-py (`qsa/plugin.toml`'s precedent, AGENTS.md:54-56). About 12 lines
duplicate DSAMLA's: a shared home would break unit independence or move every history. A dequantized value rounds in
bf16 by ≤ 2⁻⁸ relative (rev 1 said 2⁻⁹). Panel C's simulation on the real `blk.0` HC tensors against the BF16
checkpoint: Q8_0's own relative error 7.1e-3, total after the bf16 cast 7.28e-3 (+2%); the gate w moves ≤ 2.6e-3
against Q8_0's 1.7e-2. **Corrected at step 4:** Strata reads this file's Q8_0 HC weights by default (its RTX 5080
log: "STRATA_HC_Q8=1: 0.34 GiB", St `native_dense.cpp:48-99`); rev 7 read `iq_pack.py --compat-bf16`'s rounding
(`:35-38, 66-90`) as its default for HC, which it is not here. VRAM: 0.68 GB bf16 against 0.36 GB Q8_0. Reading Q8_0 in the HC
kernels is lever L1 (§9).

**D4 — PLE rows from the tensor's shape** (F5): `table_rows = shape(per_layer_token_embd.weight)[0]` (D1); every
`qwen4exp` GGUF has the tensor, so there is no `PAD` fallback (step 1's code review: dead code, removed; both tiny
files' tables have 4,096 rows). No `std.tiered.rows` change (its "cannot read layout" message no longer
arises for GGUF).

**D5 — The MTP head is the file's own `blk.40` by default** (F6). The head's rules are derived from the trunk's
tables with a prefix (`rules(prefix=f"blk.{n}.")`, n from `facts`, target `layers.0.`), not a second copy, plus
`nextn.*` rules with `qwen4_exp.minus_one` on `enorm`, `hnorm` and `hc_head_norm`; `fused_index_qk` and
`fused_gate_up` off (GGUF splits both). Root `blk.{n}.`; `skip` covers `blk.0.`–`blk.{n−1}.`, `token_embd`, `output`
(and `output_hc_*`), `per_layer_token_embd`; the sidecar's own `token_embd` and `output` fall under the same skips,
so the head drafts through the trunk's `output` (Strata's head does too: `MtpDrafter::bind` takes the main table's
`output.weight`, St `engine/src/core/mtp.cpp:919`). The head's form follows **the target's** names (rev 3: the hook
sees only the target's config, `core/holon/core/engine.py:128-130`, `core/holon/api/hooks.py:230`, and the drafter
asks for the spec before it opens `mtp.path`, `drafters/mtp/plugin.py:36-43`; passing the head file would be a core
change, ABI included): **the GGUF-name rules if the trunk is merged** (`blk.{i}.hc_attn_down_inject` on the trunk's layers i < n, written only by
LCm-era converters: the published files, a `--no-mtp` conversion paired with the unsloth sidecar); **otherwise
today's pack rules** (FN's files and FN's LCo tiny file, which carries `blk.8.nextn.*` but a split trunk, so its
Strata-pack test keeps its `mtp.path`). Not keyed on `nextn` presence, which FN's tiny file would trip. Not served:
an FP8 / pre-quantized conversion (split trunk, in-file head) drafting from its in-file head, or any trunk paired
with a head file of a different form (three exist: GGUF names merged, the sidecar's; GGUF names split, an LCm
`--mtp-only` file from an FP8 source; Strata's pack). Each fails at load with the drafter's message: `drafters.mtp`
wraps the error when `mtp.path` is set too (today only the unset case is wrapped, `plugin.py:43-46`), worded for
every cause (`ctx.aux_model` also binds the head's state and builds the unit, `assembly.py:108-117`, so an
out-of-memory error must not blame the file): "drafters.mtp: the MTP head did not load from {path} ({e}); a head
file must match the model's own form; {HOW}", the exception's type kept. `plugins/tests/test_mtp.py:133` (which
matches the old HOW text) changes with it in step 1. The weights come from `mtp.path` if set, else the target's own
tensors (`drafters/mtp/plugin.py:42`, unchanged). No pack, no download, no `[sources]` entry: every quant carries its
head (ease of use). The messages stay model-neutral (rev 3): `drafters.mtp`'s `HOW` becomes "pass --plugin-options
mtp.path=<file> (`holon serve` names the file a lock needs), or --max-draft-tokens 0", and `deploy.spill`'s drops
FN's size and measured slowdowns (the plugin cannot read a GGUF header: no gguf dependency, `plugins/pyproject.toml`,
and `spill` gets only the first shard's path, `cli.py:223-224`).

**D6 — Tokenizer** (F7, F8): `_PRE["qwen4"] = (None, <qwen35 regex>, True)` (`ac399a27`). The bundle decodes
keeping the template's reasoning and tool tags: with the GGUF tokenizer, `decode(skip_special_tokens=True)` drops
`<think>` and the reasoning would stream as `content` (panel A). `qwen4_exp`'s bundle drops the CONTROL ids outside
the six tags of F8, then decodes with `skip_special_tokens=False`, in every decode path (detok, logprobs, prompt
echo). For FN the six are USER_DEFINED, so nothing changes there. xgrammar matches special added tokens as text, so
tool and JSON constraints keep working. Policy in the model plugin, none in std or core.

**D7 — Chat template** (F9): the GGUF's own template through the bundle, as FN's. The effort probe reads (low, high,
xhigh) off it (`frontends/http/pipeline.py:31, 48-95`); "off" is reached with `reasoning_effort: "none"`, which sets
`enable_thinking=False` (a client that also sends a template `reasoning_effort` gets the template's 400). A client
test renders each effort and a tool-call round trip; the tool format probe gives `qwen_xml@2` (panel A rendered it).

**D8 — Files and quants.** UD-Q4_K_XL (unsloth's recommendation) for every lock. The RTX 5080's lock takes a smaller
quant (candidates UD-Q3_K_XL, UD-IQ3_S) only under a rule fixed now, all three required:
(i) Holon's decode at 4K, drafting off and with MTP, ≥ 1.15× UD-Q4_K_XL's (ABBA 3 rounds, the CI's lower bound);
(ii) `llama-perplexity` KLD against UD-Q4_K_XL's base (2(e)'s base and protocol, both on the RTX PRO 6000: the KL
between two files does not depend on the card, and the 5080 would need `--n-cpu-moe`): KL mean ≤ 0.05 and top-1
≥ 92% (by llama.cpp's relation top-1 is the bar that decides); (iii) the 72-item score within 3 of UD-Q4_K_XL's.
(i) and the gated cells use §8's round rule. The Strata comparison always includes UD-Q4_K_XL on
every card (from an uncommitted tune output where the 5080's lock took the other file, D13), plus the chosen quant.

**D9 — Offload as FN's** (`lfu`, the profile from `route_dump` on held-out prompts, the PLE table in pinned RAM with
the SSD spill, MTP experts in the store, misses over PCIe, no CPU expert compute), with auto-config's derived slack
(`engine.py:77`, `v1-auto-config.md:174-183`). The RTX 5090 lock is all-resident if tune measures it (§5); the 24 GB
cards cache ≈ 90%; the 5080 ≈ 52% before L0.

**D10 — Accuracy reference is llama.cpp (LCm), not Strata.** Strata's pack is not the file's math by default
(`--compat-bf16` rounds the routers and SSM gates, St `iq_pack.py:66-90`) and its defaults compute misses on the CPU
(§8); llama.cpp reads the file as written and is the published reference implementation. Gate (d) adds a `llama`
engine to `judge/tasks/run.py` (`llama-server`'s `/completion` with prompt ids, `n_predict`, greedy, stop ids,
`"return_tokens": true`, the ids decoded with Holon's bundle: `content` drops CONTROL tokens such as `</think>`
without `--special`, LCm `server-context.cpp:4789-4791, 4874`). Gate (e) uses `llama-perplexity` (2(e)).

(D11 is the comparison protocol, §8.)

**D12 — q8_0 KV is the locks' starting point** (rev 2, was lever L2). Strata's recommended `--kv int8` is the 8-bit
class; the owner's fairness rule names it. `qsa_triton` reads `kv.hnd.q8_0` today (`plugin.py:17`). Gates (c), (d) and
(e) run on it; tune keeps bf16 KV only if it measures faster and the 5080's fit allows.

**D13 — Release rules.** One lock per card class for this repo (bare-name serving picks the one model with a
verified lock for the card, `cli.py:307-317`, `hub.py:63-65`); the README says what the bare name does on a card
without a lock (it names the files). Every lock selects `grammar.xgrammar` (`docs/dev/release.md:130-131`), with MTP
verify under the grammar: no lock combines a drafter with `grammar.xgrammar` today, so step 3 runs one smoke
(`drafters.mtp` + `grammar.xgrammar`, a tool-call JSON request: acceptance > 0, the output parses) before the lock
round. The offline hub lookup falls back to the only snapshot when `refs/main` is missing (a
revision-pinned download writes none, `std/holon_std/weights/gguf/hub.py:85-90`).

## 3. Core seams

Two, both approved by the owner during step 4. C1: the engine process (`ipc.serve`, what `holon serve` runs) calls
`gc.freeze()` once its engine is built, so a full collection over startup's objects never lands in a request (§12, the
GC pause; first put in `Engine.__init__` as `0de658f4`, which leaked a dropped engine's device memory in a process that
built a second one, moved by `f15dd94d`; the benches that build the engine in process, `bench/offload_ctx.py` and
`bench/holon_tg.py`, freeze after the build the same way; `gc.collect()` runs just before each freeze, so startup's
garbage cycles are freed rather than frozen for the process's life: panel A, ruled in at stop 5, `784e3734`). C2
(`755c43b8`): the step prologue in `executor._derive` / `_prepare_substep` with fewer launches, bitwise (§12). Both move
the `holon` pin in every lock, folded into the close's propagation round. Otherwise every change is in std
(`std.weights.gguf`, `std.mixers.gdn`, `std.hyper`, `std.spec.mtp_head`, `std.ffn`'s `op.sigmoid_gate@1`, a new
contract), in `models.qwen4_exp`, `drafters.mtp`, the kernel plugins (`kernels.ggml_cuda`'s Q5_K pass proof, acceptance
4; §12's levers), the judge and the benches. No change to `std.ops`, `std.blocks`, `std.sampling` or `abi.txt`, and no
existing contract changes but optional extensions (`causal_conv1d`'s `verify`, `gated_delta_rule`'s `layers`,
`gdn_rewind`'s `save`, `hc_gr_mix`'s `weight_dtype` fact); `std.tiered` gains only the shipped routing profile (data in
its unit directory, step 3: its `src` moves, so its five pinning histories, all GGUF ones already in R6's round, re-pin
with identical traces) (new defaulted keyword parameters do not alter the contracts listing). The seams D1–D6 use exist:
the source's `config()`, `adopt_weights` (design §5.5), `finalize_weights`, `ctx.unit`, the bundle.

| Seam | Today → change | Generality |
|---|---|---|
| `std.weights.gguf` | `config()` derives `tie_word_embeddings` from names → also `gguf_tensors` {name: shape}; `_PRE` gains `qwen4`; the offline hub fallback | format-generic |
| `std.mixers.gdn@1` | separate q/k/v, z, a, b linears; `merge_ab` merges a, b → `fused_qkvz`, `fused_ba` (the checkpoint's fused form) | a layout choice like `fused_index_qk`, `fused_gate_up` |
| `std.hyper` `_HC` | dense bf16 `down`, `inject`, `up` → `fused_down_inject`; `adopt_weights` for ggml blocks | the GLM precedent |
| `std.spec.mtp_hc_head@1` | `fc_embedding` + `fc_hidden` → `fused_fc` (`fc`) | — |
| `kernels.ggml_cuda` | `PASS_PROVEN` lacks Q5_K on sm_86 / sm_89 → one entry, proven by L0 | kernel plugin; no current lock has Q5_K experts |
| `models.qwen4_exp` | FN's names, PAD 128, Strata's pack → knobs from tensor names, rows from the shape, the in-file head, the bundle's kept tags, neutral messages | model plugin |

## 4. Numerics and judge (thresholds and predicted verdicts, fixed now)

| Check | Threshold | Predicted |
|---|---|---|
| 2(a) LCm tiny file (merged, in-file MTP): logits one-shot and at 13-token chunks vs FN's fixtures | max \|Δ\| ≤ 1e-4, top-1 identical | pass (same HF model, same math; only the layout differs) |
| 2(a) LCm tiny file: prefix hit vs recompute (CPU, fused linears) | bitwise | pass (the panel's row-invariance runs) |
| 2(a) GGUF MTP head (`fused_fc`, in-file) vs `mtp_hf` | ≤ 1e-4 | pass |
| 2(a) the LCo tiny file and Strata's pack: FN's tiny suite | unchanged | pass (the split path stays) |
| plant `gdn_ba_swapped` (the split helper takes a's rows first) | the LCm tiny logits test fails | fail |
| plant `mtp_eh_halves_swapped` (`fc`'s input as [h ‖ e]) | the `mtp_hf` test fails | fail |
| CPU: FN's recipe hash vs its newest lock's `recipe` | equal | pass (knobs emitted only when true) |
| 2(b) tokenizer ids vs HF tokenizer-compat, all `judge/prompts` + the edge corpus | identical | **passed** (`ac399a27`; fails with NFC or without `ignore_merges`) |
| `_HC.adopt_weights` unit test: Q8_0, Q6_K, Q5_K, Q4_K blocks vs gguf-py's dequantize; shape mismatch refused; the mix output on the merged tensor split at `rank` vs `hyper/reference.py:16-25` | bitwise after the cast; refused; the reference's budget | pass |
| D3's rounding (panel C, real `blk.0` HC) | recorded, not gated | 7.1e-3 → 7.28e-3 relative |
| 2(c) decode vs prefill; chunked vs one-shot (UD-Q4_K_XL, the RTX PRO 6000, q8_0 KV) | KL mean ≤ 0.13, p50 ≤ 0.007 | pass: FN measured 0.025 / 0.0018 (bf16 KV) |
| 2(c) MTP vs plain, 8 prompts | KL mean ≤ 0.02, p99 ≤ 0.3, ≥ 100 positions | pass (FN: 0.0017–0.0026) |
| 2(c) plant `qsa_decode_select_shift` | fails 2(c) | fail (FN: KL mean 0.183) |
| 2(d) 72 items vs llama.cpp | within 5; pooled degenerate rate ≤ llama.cpp's | pass |
| 2(e) Holon vs `llama-perplexity` base, 32,752 positions | KL mean ≤ 0.08, top-1 ≥ 88%, \|ΔPPL\| ≤ max(2%, 0.25% + 2.5 SE) | pass: KL mean 0.01–0.05, top-1 90–96%, \|ΔPPL\| ≤ 1% (bf16 activations against LCm's f32 / q8_1; FN's bf16 path-to-path noise 0.025) |
| 2(e) plant `gdn_z_heads_untiled` (z's heads in grouped, not tiled, order) | fails 2(e) and 2(a) | fail (every GDN output gated by the wrong head) |
| 2(e) plant `shexp_gate_off` (the shared expert ungated) | fails 2(e) | fail (FN: KL mean 0.173 / 0.190, `v1-flash-next.md:3514`; ≈ 2× the bar) |
| D8 (ii) smaller quant vs UD-Q4_K_XL, LCm, RTX PRO 6000 | KL mean ≤ 0.05, top-1 ≥ 92% | UD-Q3_K_XL near the bar; UD-IQ3_S likely fails |
| 3 snapshot ×3 per lock; offload vs all-resident; PLE RAM vs SSD | identical | pass (FN's mechanisms, new shapes) |
| 4 L0, 3 SMs, memcheck; Q5_K mmq pass proof on sm_86 / sm_89 | the oracles' budgets | pass |
| MTP acceptance, 3 drafts, chat and agent prompts (`bench/run.py --corpus`) | reported | ≥ 2.0 tokens per pass (Strata reports 40% draft acceptance at 4 drafts on V100 and 72% on a community 5090, St `docs/QWEN4_35B.md:192`) |

A 2(e) failure is first read against the reported bf16-KV row to separate D12's share; a changed bar is escalated,
never moved after the measurement.

## 5. Memory fit (est.; tune measures)

Auto-config's rule (`v1-auto-config.md:174-183`): the expert arena is what remains of the card after the context
outside the allocator, parameters, state pools, the activation reserve (the worst step's live peak, lent to the cache
under `moe.lend_peak`), the arena's null and staging slots and the derived slack. Terms, from FN's 5090 ledger
(`v1-flash-next.md` §23.1) scaled to this model:
- **Parameters** (not experts): the rest 2.72 GB, less `token_embd` 0.29 GB on the host (FN's `rows.place`), plus the
  HC weights' bf16 growth 0.32 GB (D3) = **2.75 GB**; the MTP block's dense part 0.06 GB.
- **State at 33,792 tokens:** per token, 10 QSA layers × (KV 2 × 2 × 256 × 2 B = 2,048 B bf16, 1,088 B q8_0; index
  384 B) plus the MTP layer's one: 26,752 B bf16 → **0.90 GB**, 16,192 B q8_0 → **0.55 GB**; GDN state 30 × (8192 ×
  3 × 2 B + 32 × 128 × 128 × 4 B) ≈ 63 MB per slot; PLE small.
- **Activation reserve:** FN's ≈ 200 KB per token at H 2560 scales to ≈ 160 KB at 2048: 0.65 GB at 4K steps, plus
  `fused_fc`'s 134 MB = **0.78 GB** (1.6 GB at 8K).
- **Outside the allocator** 0.92 GB on the 5090, ≈ 0.58 GB on the 5080 (`v1-flash-next.md:3985-3992`); **null and
  staging slots** ≈ 0.37 GB; **slack** ≈ 0.44 GB (FN's ledger).

| Card (MiB total) | Arena for experts, q8_0 KV | Share of 21.95 GB (trunk + MTP experts) | Deployment |
|---|---|---|---|
| RTX 5080 (16,303 = 17.1 GB) | 17.1 − 0.58 − 2.81 − 0.62 − 0.78 − 0.37 − 0.44 ≈ 11.5 GB; + 0.78 with `moe.lend_peak` | ≈ 52%; ≈ 56% lent | offload, 4K steps |
| RTX 4090 / 3090 (24,564 = 25.8 GB) | ≈ 19.9 GB | ≈ 90% | offload |
| RTX 5090 (32,607 = 34.2 GB) | ≈ 27.3 GB at 8K steps | 100% | all-resident, ≈ 5 GB spare |

**Against Strata's fit:** ≈ 5,800 of 10,240 expert slots (56.6%) on 16 GB at its default 131K context (St
`qwen4_fit.py:184-187`; more at 33,792), ≈ 8,056 (78.7%) on 24 GB with MTP. Each share point is ≈ 0.22 GB. The 5080's
gap is lever L0 (§9); the 24 GB row is not behind.

**Host RAM (pinned):** the PLE table 11.5 GB + the experts' host copy 21.95 GB ≈ 33.5 GB. The SSD spill (FN's
`deploy.spill`) covers a smaller host.

## 6. Step 0 — measure before freezing

| # | Measure | Decides |
|---|---|---|
| N0 | Strata `209be8e61` built per card class (`-DSTRATA_GEOMETRY=q4_lite`, the class's SM, ggml vendored, `QWEN4_CLASS`); its preparation (`qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`, the uniform profile, the MTP runtimes: the sidecar's byte-exact slice `mtp_qwen4_rt.py` and setup's BF16 route), each file's sha256 and command recorded; `bench/offload_ctx.py`'s Strata worker given an explicit PLE path and `--native-dense-gguf`, a `qwen4` corpus (D11's text, tokenized with HF's tokenizer-compat: identical to the GGUF's on it, 2(b)); `bench/setup_baselines.sh qwen4`; llama.cpp `db7654fe6` built (CUDA, `llama-server`, `llama-perplexity`, `llama-tokenize`) | §8 runnable |
| N1 | Strata's arms (§8) on the RTX 5080 and RTX 5090, 1K / 4K / 32K, drafting off and matched; `STRATA_DECODE_TIMING=1` once per arm (CPU experts 0 in S-gpu, its share in S-rec); each process's INFO `pcie_frac`; llama.cpp's reported row | the denominators |
| N2 | Holon's first numbers on the same cards once step 2 runs, with a per-component profile and the 5080 ledger beside Strata's log (§9) | the predicted rows; §9's ranking |
| N3 | D8's quant probe on the 5080 | the 5080 lock's file |

## 7. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | N0, N1 (cluster desktops; one heavy job at a time); the harness edits committed | evidence; denominators | 2 |
| 1 | D1–D6, D13's hub fallback in std and the plugin; the LCm tiny file (`qwen4exp_files.py` with `--llama <LCm>`, its sha256 pinned beside LCo's; the `mtp_hf` key written by the tool); the plants; unit tests; the recipe-hash test (`model`-marked, both FN histories, from the cached headers; runs in the pre-merge full run); `test_config_equals_the_hf_checkpoints` excludes `gguf_tensors`; `holon_judge.compare`: −inf golden slots are padding, not missing ids (`kl_topk`'s `found = match.any(-1) \| torch.isinf(g_lp)`, `_summarize`'s `missing` over real ids only; a masked golden's numbers get slightly more correct), with a CPU test | acceptance 2(a), 2(b) on the CPU; FN's CPU tests unchanged; affected tests only | 3 |
| 2 | First output on the RTX PRO 6000 (all-resident, PLE in RAM) and an A5000 (offload); L0 at the new shapes, 3 SMs, memcheck; `judge/llama_kld.py`; gates (c), (e) with its plants, then (d) vs llama.cpp | acceptance 2(c)–(e), 4; **stop 3: first correct output** | 3 |
| 3 | Deployments: profile (`route_dump`), the 5080 / 4090 / 5090 fits, MTP experts in the store, exactness (acceptance 3), N3; the MTP + xgrammar smoke (D13) | acceptance 3, 6 | 2 |
| 4 | D11 on the 5080, 4090 and 5090 (3090 if free); §9's closure loop per losing cell | acceptance 5; **stop 4: the speed table** | 4+ |
| 5 | Locks (`tune --new-model`, q8_0 KV, `grammar.xgrammar`) per class; propagation of every existing lock (R6); full suite (GPU-sharded, and once with no GPU visible); `run_all.sh`; `check_locks.py --release`; the panel's code review; plan §10, README | acceptance 7, 8; **stop 5: ready for the A/B/C review** | 3 |

## 8. D11 — the comparison protocol (FN's D11, updated for Strata 0.1.75)

**Harness:** `bench/offload_ctx.py` (FN's Strata backend: the raw-id `--serve` protocol, client timing; Holon in
process). Prefill tok/s = C / (first token − send); decode tok/s = (n − 1) / (last − first), n = 256, greedy,
ignore-EOS (`--eos-ids 999999`); raw-id spans of D11's corpus, so thinking does not arise; every request reuses 0
tokens (`--prompt-cache 0`, Holon's prefix cache off — the locks keep it on; symmetric, noted in the evidence).
Holon reads shard 1 and shard 2; Strata reads its trunk view of shard 1 (its preparation, below) and shard 2.

**Strata's arms** (St at `209be8e61`; Strata reads the merged tensors only through its trunk view, so its
preparation is part of its setup, not ours):
- **S-rec (gated):** setup's recommended command for the card (St `qwen4_family.py:923-942`): `--expert-cache auto
  --prefill 4096 --vram-reserve-mib 512 --kv int8`, its per-card engine defaults as they apply at start
  (`nv_defaults.cpp:234-246`: on the 24 GB and 32 GB cards `STRATA_VERIFY_DEVICE_HITS=1`, misses on its CPU pool; on
  the 5080 the PCIe / CPU share probe and `STRATA_ADAPT_FETCH=2`, not deterministic per process,
  `nv_defaults.cpp:142-147`), `--max-context 33792`.
  - Drafting off: `--spec 2 --suffix-draft 0` (no `--mtp`).
  - **MTP matched:** both engines draft from the **unsloth Q8_0 sidecar**, byte-identical on both sides (Strata's
    `mtp_qwen4_rt.py` dequantizes the sidecar's `eh_proj`, slices its columns and re-quantizes each half to Q8_0, St
    `terminal/tools/mtp_qwen4_rt.py:110-114`: panel C ran it, both halves byte-identical to the file's blocks; its
    `bf16()` writes of HC, router and shared-expert gate lose nothing, `:162-166`. The in-file Q5_K block goes through
    the other tool, `qwen4_mtp_rt.py`, which re-quantizes it to Q8_0, `:68-94`: not matched).
    Strata `--mtp <rt> --spec 4 --spec-min-p 0 --suffix-draft 0`, `STRATA_MTP_FULL_HEAD=1` (3 drafts: `--spec N` is
    an N-token window, St `generate.cpp:1386, 5323, 8256`; `DraftPolicy::choose` keeps the MTP window with the suffix
    drafter off, `draft_policy.cpp:577-581`; full vocabulary). Holon `mtp.path=<sidecar>`, `drafters.mtp` with
    `std.spec.fixed_k` at k = 3 forced whatever the lock says, the draft-vocabulary subset (L11) off. Both draft
    through the trunk's Q6_K `output` (D5). The sidecar's MTP experts are Q8_0 (0.86 GB against the in-file 0.55):
    Holon's arena for this arm is derived by auto-config at start, not the lock's `moe.cache` sizing; its aux share
    and the head's hit rate are recorded.
- **S-gpu (reported):** S-rec plus `--pcie-frac 1`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_ADAPT_FETCH=0`: no CPU
  expert compute (Holon's rule), checked by `STRATA_DECODE_TIMING`'s "CPU experts 0".
- **S-setup (reported):** setup's own full command where it differs: MTP `--spec 3` (**2 drafts**) with
  `--spec-min-p 0.5` from its BF16 route, the draft-vocabulary subset (`draft_vocab.bin`, its default), the suffix
  drafter, int8 KV; against Holon's lock with its in-file head (Holon's default).

Strata's recommended setup is the denominator because it is what its users run; its CPU pool is its design, which
Holon does not copy (the owner's rule), so S-gpu isolates that difference.

**Holon:** its lock for the card (`holon serve`'s values, `--auto`), MTP rows as above, the rest with no drafter.

**Statistics** (the owner's test economy, 2026-10-21, tightened by panel C): ABBA, 3 rounds (6 when the round rule
below is inconclusive), clocks screened before and after (`bench/clock_check.py`); 3 spans per context drafting off, **≥ 8
spans** on the MTP rows (acceptance depends on the text: FN's tokens per pass moved 2.43 → 2.54 between allocations);
each (round, span) pair one Holon / Strata ratio, a round's median its value (a round's spans share one Strata
process and its `pcie_frac`). With 3 rounds the rule is stated as what it is (panel C: a by-round bootstrap of 3
reduces to it): **pass if the worst round's median ≥ bar − 0.02, fail if the best round's median < bar**; otherwise 6
rounds, then a 95% bootstrap CI resampled by round (pass if its lower bound ≥ bar − 0.02, fail if its upper bound <
bar), otherwise escalate. Cells: 3 cards × 2 drafting modes × 3 contexts × 2 metrics = 36 gated against
S-rec; S-gpu, S-setup and llama.cpp reported (3 rounds, one arm each). Each cell also reports the expert hit rate
both ways (Strata's own rate leaves out PCIe misses, `offload_ctx.py:277-283`), its first-32-token hit rate, each
Strata process's `pcie_frac`, pooled acceptance and tokens per pass per arm, and peak VRAM.

**Predicted** (est.; N1 and N2 replace them). Bytes read per decode token ≈ 3.55 GB all-resident (experts 0.67,
shared experts 0.13, GDN and QSA projections 1.36, HC 0.68 bf16, `output` 0.42, routers 0.08, PLE projections 0.04,
GDN state read and write 0.13). From FN §20.4's per-component efficiencies (≈ 45–60% of peak bandwidth; misses a
serial term, `v1-flash-next.md:2178-2200`):
- **RTX 5090:** ≈ 230–280 tok/s plain; Strata's internal table has 248 plain and 344 with MTP (St
  `qwen4_fit.py:639-641`, quant unstated). Decode ≈ 1.0×, prefill ≥ 0.9× (FN's ratios 1.0–1.2).
- **RTX 5080:** compute 7.0–8.5 ms at the 5090's efficiency (3.55 GB); at 80% hits ≈ 64 misses × 2.1 MB ≈ 134 MB per
  token over PCIe (≈ 2.7 ms): **90–103 tok/s, 0.67–0.77×** of Strata's internal 134; at 90% hits 102–120
  (0.76–0.90×). **The
  5080's decode cells and every MTP-matched cell are predicted < 1.0 and enter §9 at step 0** (FN's MTP rows ended
  at 0.94–0.98 after its closure, `v1-flash-next.md:3290-3310`); R9.
- **24 GB cards:** the least predictable row: Strata serves every miss there from its CPU pool (R1).

## 9. Closing the gap where Holon is slower (the owner, 2026-12-06)

For every gated cell below 1.0× (and every cell below S-gpu):
1. **Profile the loss**: nsys per decode step, per verify pass and per prefill chunk with `overlap=False` (FN's
   method), split into kernels by component (GDN, QSA, HC, MoE hits, misses' copies — the verify pass's separately,
   45% of FN's 5080 verify time —, PLE gather, lm_head, the draft steps), syncs, host gaps and PCIe traffic; the 5080's
   VRAM ledger (`bench/ledger.py`) beside Strata's startup log; Strata's `STRATA_DECODE_TIMING=1` and phase timers for
   the same request (St `prefill.cpp` timers, its per-window CPU / VRAM / PCIe split). The profile goes in this doc
   (§12) with the evidence record.
2. **Rank the levers** by expected gain (the component's share × the reachable fraction) against complexity, each
   with the Strata mechanism it follows where one exists. The initial ranking, to be re-ranked by the profile:

   | Rank | # | Lever | Strata's mechanism | Where it should show | Scope (other sites' traces stay identical) |
   |---|---|---|---|---|---|
   | 1 | L0 | the 5080 ledger vs Strata's: `moe.lend_peak` (FN's 5080 lock ships it), the step size, `moe.router_dtype=bfloat16` (exact here, −0.04 GB), the CUDA stack limit (83 MiB on the 5080, `v1-flash-next.md:3990-4000`), the MTP experts' `aux.*` share; target ≥ Strata's 56.6% | its prompt path borrows cache slots (`pf_borrow`), 0.25 GB slack | 5080 decode hit rate (each point ≈ 0.22 GB) | deployment options only (this lock) |
   | 2 | L1 | HC weights read as Q8_0 in `hc_triton` (the file's bytes, exact; −0.32 GB per token and +0.32 GB of arena); needs a prefill path that keeps `hc.prefill=bf16x3`'s speed (dequantize per call, or Q8_0 in the bf16x3 kernel), and drops the prefill's per-call `cat` | `STRATA_HC_Q8` (`native_dense.cpp:48-99`) | decode on every card; the 5080's fit | a kernel fact `weight_dtype=q8_0` |
   | 3 | L3 | expert cache policy and profile: `lfu` vs a profile-pinned static share, the profile's source | `--expert-cache auto` over a uniform profile (St `qwen4_neutral_profile.py`); `STRATA_ADAPT_FETCH=2`'s admission of PCIe-fetched experts into the cache (+4–43% decode, hit rate 54.4 → 62.0%, St `nv_defaults.cpp:142-146`) against `lfu`'s admission (`tiered/resolver.py:3-6`) | 5080 and 24 GB decode hit rate | deployment options; an admission rule is a new option in `std.tiered`'s resolver (or `placement.lfu`), default off: if kept, `std.tiered` joins §3 and R6 (FN, GLM and Qwen3-30B's rtx-5080 history pin it, all in the round) |
   | 4 | L12 | the verify pass's misses: first measure the share FN's hits-first split and high-priority fetch stream (`v1-flash-next.md` §21.9, §23.8) leave; prefetch on the draft steps' routes is not the plan (blk.40's router does not predict the trunk's layers, and FN dropped layer-ahead prefetch as more bytes than it hides, `v1-flash-next.md:3316`). Expect little | — | 5080 MTP decode | the store's policy, by option |
   | 5 | L6 | the fused 256 × 8 router and one-row verify | `STRATA_Q4_OPT` (`native_router.cu:208-215`, `verify.cpp:47`) | decode launches | kernel facts E = 256, top_k = 8 (Qwen3-30B's HF history must not move) |
   | 6 | L8 | the MTP draft count per card (2 / 3 / 4) for the locks; the matched arm stays at 3 | `--spec 3` = 2 drafts, min-p 0.5 | MTP decode, S-setup | lock option `spec.k` |
   | 7 | L5 | prefill lending and step size per card (`max_step_tokens`, `moe.ring_lend`) | `pf_borrow`, `--prefill 4096` | 5080 prefill | deployment options |
   | 8 | L10 | the GDN prefill tile for HV 32 | `prefill/kernels.cu:1367` | prefill | kernel fact HV = 32 |
   | 9 | L11 | the draft head's vocabulary subset: the draft steps' lm_head over the frequent tokens (lossless under greedy verify) | `draft_vocab.bin`, its default (`STRATA_MTP_FULL_HEAD=1` turns it off, St `core/mtp.cpp:692-695`) | the lock's MTP decode and the S-setup row only: the matched arm runs the full vocabulary on both sides, so L11 stays off there and moves no gated cell (the Q6_K `output` 0.42 GB is read per draft step, ≈ 1.26 GB per 3-draft pass) | inside `drafters.mtp`: the drafter builds the subset head itself, `ctx.unit(Ref("std.ops.linear@1", in_features=H, out_features=k))` under `torch.device("meta")` (as `build.py:311-312`; no dense transient) then `adopt_weights` / `bind_kernels` (the loader's protocol; `ctx.aux_model` cannot build a bare linear, it passes `layers`, `assembly.py:116`), over `output.weight`'s block rows gathered from `target.tensors()` (extents dropped); off unless set. Not through `std.ops.lm_head@1` (that moves all 27 histories) |
   | 10 | L9 | lookup (n-gram) drafting beside MTP | the suffix drafter (`--suffix-draft`) | S-setup row only; Holon has `drafters.ngram` | lock option |
   | 11 | L4 | the PLE gather: a VRAM row cache (16 × 72 B per token; FN measured 0.2% of a step) | `--ple-io ram\|direct` (`ple_residency.hpp:25-38`) | prefill at 32K, if at all | deployment option |

   L2 (q8_0 KV) became D12, the starting point; L7 (Q5_K's mmq pass proof) became part of acceptance 4.
3. **One lever at a time**: a frozen worktree per arm, ABBA 3 rounds on the losing cells and a guard cell on
   another card, logged numbers; kept if it wins beyond noise (the CI excludes 0) and keeps the locks exact, otherwise
   reverted (as GLM's D8 series). Each lever is scoped as the table says, so other models' bindings and traces stay
   identical; one that cannot be scoped counts its approvals in R6 before it is tried. Kept levers propagate with the
   close's single round. Rules unchanged: no CPU expert compute, no model-specific policy in core, exact locks, simple
   code; a lever that changes a shared kernel runs FN's 32K decode check (skill §4a).

## 10. Risks

- **R1 — the 24 GB cards.** Strata serves every miss from its CPU pool there; Holon fetches over PCIe. At ≈ 90%
  cached both see few misses, but if S-rec wins on decode, S-gpu tells whether the CPU pool is the reason (a
  structural difference, reported) or something §9 can close.
- **R2 — layout detection** (resolved in rev 2: tensor names, D1). A file mixing forms within a family is refused.
- **R3 — CPU bits of fused linears** (resolved in rev 2: measured row-invariant on the 64-token grid; the prefix-hit
  test judges).
- **R4 — tokenizer** (resolved: the edge corpus discriminates `ignore_merges` and NFC; 2(b) passes).
- **R5 — Strata's in-file MTP path** loads and drafts (step 0's smoke), but its tool re-quantizes the block's dense
  tensors, so the matched arm uses the sidecar for both engines; the in-file head is compared only against S-setup.
- **R6 — propagation.** Scope (panel B): `std.weights.gguf` moves all 19 GGUF histories on 4 classes;
  `std.mixers.gdn` touches FN, GLM and Qwen3.8-27B; `std.hyper` (code and the provenance stamp) FN and GLM;
  `std.spec.mtp_head`, `drafters.mtp` and `models.qwen4_exp` FN; `kernels.ggml_cuda` (Q5_K's pass proof) the 19 GGUF
  histories already in the round, no trace (the newest 3090 / 4090 GGUF locks' experts are q4_k, q6_k and mxfp4
  only); no HF history, no `std.ops`. `propagate` advances
  a lock automatically only when code pins alone changed (`tools/holon_tools/propagate.py:4-10`), so FN's recipe term
  must stay byte-identical (D1's emit-when-true; the recipe-hash test) and no new kernel fact may appear at FN's or
  GLM's sites. Traces are expected byte-identical; a moved trace is stop 2.
- **R7 — disk.** ≈ 646 GB free on the shared volume. This milestone needs ≈ 36 GB (UD-Q4_K_XL), ≈ 2 GB (sidecar),
  ≈ 27 GB of Strata's prepared files, ≈ 20–31 GB per probed quant (N3), 16.3 GB for the one `llama-perplexity`
  base (2(e) and D8 share it; deleted after): ≈ 135 GB.
- **R8 — Strata moves fast.** Pinned at `209be8e61`, re-checked at the close.
- **R9 — the kill line on the 5080.** Predicted 0.67–0.90× decode before §9. If a cell stays below 0.8× after the
  ranked levers, it is plan §9's kill line: escalated with the profile, not papered over.

**Deferred:** vision (its own milestone: the `qwen3vl_merger` tower, image placeholders in PLE); K4-style KV
streaming (not needed at 32K: the KV is 0.55 GB at q8_0); a Holon port of Strata's suffix drafter; DFlash2 for Qwen4.

## 11. Review log

**Round 1 (rev 1, `71d7e910`; A correctness, B architecture, C numerics / performance / memory).** Every finding
accepted; the resolution in rev 2:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 1 | A blocker, B major, C minor | D1's `nextn_predict_layers` key misclassifies both ways: FN's LCo tiny file (key, split), LCm `--no-mtp` (merged, no key), FP8 / pre-quantized sources (key, split), `slice_blocks` (key 0, merged); no KV records the merges | D1 rewritten: `cfg["gguf_tensors"]` from `std.weights.gguf`, knobs per tensor family; table rows from the shape; head form from the head file's names (rev 3: from the trunk's merge, round 2 #36). "Declare both forms" rejected (core change, A and B) |
| 2 | A major | gate (d)'s llama engine loses `</think>` (CONTROL) in `content` | `return_tokens`, decoded with the bundle (D10, 2(d)) |
| 3 | A minor | D6 needs CONTROL ids dropped and `skip_special_tokens=False` in every decode path | D6 |
| 4 | A minor | the MTP block's HC and `eh_proj` are Q5_K / Q4_K | F4; the adopt test covers Q8_0, Q6_K, Q5_K, Q4_K |
| 5 | A minor | `std.hyper` imports the vendored gguf-py: provenance stamp | D3; R6 |
| 6 | A minor, B nit | `merge_ab` with the fused form raises AttributeError; ba order reversed | knobs `fused_qkvz` / `fused_ba`, guard, one split helper (D2) |
| 7 | A minor | `_HC` slices must be made in `mix()`; `merged` only for `gr_block` | D2 |
| 8 | A minor, B nit | D5's root / skip need derived rules; messages are FN's | D5: rules derived with a prefix; neutral `HOW` and spill text (rev 3, round 2 #38) |
| 9 | A, B major, C major | `Linear.split` unneeded (row-invariant on the grid) and it would blind the plant / pull `std.ops` (8 more histories) | dropped; fused on the CPU; split order in one helper the plants patch |
| 10 | A | PAD 512 holds | D4 reads the shape; PAD 512 the fallback (removed at step 1, row 84) |
| 11 | A nit, C | harness edits uncommitted; "same shard 1" wrong | §6, §8 |
| 12 | A nit | D7's effort wording | D7 |
| 13 | A nit | spill message; sidecar's Q8_0 `output` vs the trunk's | D5; §8 records it at N1 |
| 14 | B major | FN's recipe hash must stay byte-identical or its locks need approval | emit-when-true; recipe-hash test; R6 |
| 15 | B minor | D8 vs bare-name serving | D13: one lock per class |
| 16 | B minor | release rule: `grammar.xgrammar` | D13 |
| 17 | B minor | offline hub without `refs/main` | D13 |
| 18 | B minor | `fused_fc` cost runs over every token; attribute name | D2; §5 counts 134 MB |
| 19 | B minor, C major | 2(e) had no tool and no gate | 2(e) gated, `judge/llama_kld.py`, bars fixed, plant `gdn_z_heads_untiled` |
| 20 | B minor | levers can move other models' traces | §9's scope column |
| 21 | B minor | D3's shape check | `logical_shape` equality |
| 22 | C major | 2(b) blind on `judge/prompts` | the edge corpus (`ac399a27`) and `llama-tokenize` once |
| 23 | C major | the 5080 prediction inconsistent | §8 from FN §20.4; < 1.0 predicted; R9 |
| 24 | C major | §5's 45% vs Strata's 56.6%; no ledger lever | §5 restated; L0 ranked first |
| 25 | C major | the tiny MTP check had no usable reference and could not see a swap | `mtp_hf`; plant `mtp_eh_halves_swapped` |
| 26 | C major | no gate sees moderate bugs in the quantized paths | 2(e) gated; the adopt test checks the mix output |
| 27 | C major | the matched arm was not byte-matched; k not forced | the Q8_0 sidecar for both; k = 3 forced |
| 28 | C major | statistics too thin | bootstrap by round; ≥ 8 spans on MTP rows; `pcie_frac`, pooled acceptance |
| 29 | C minor | levers missing (draft vocab, verify misses) and mis-stated (L8, L4, L1, L2, L7) | §9 re-ranked; L2 → D12 |
| 30 | C minor | KV and slack figures | §5 |
| 31 | C minor | D3's bound 2⁻⁸ | D3, with the simulation |
| 32 | C minor | D8 underpowered | D8 (i)–(iii) |
| 33 | C minor | 2(d)'s degenerate clause outdated | pooled rates |
| 34 | C minor | the second tiny file doubles the suite | layout-sensitive tests only |
| 35 | C nit | bytes per token 3.55; `eh_proj` block-aligned; prefix cache off in the bench | §0, §8 |

**Round 2 (rev 2, `85fffe06`).** All round-1 rows confirmed fixed by their reviewers (C: 14 of 16 fully, #28 and #29
partly, completed below). New findings, every one accepted; the resolution in rev 3:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 36 | A major, B major | D5's "head file's names" is unreachable: `draft_head` sees only the target's config (`engine.py:128-130`, `hooks.py:230`), asked before `mtp.path` opens; keying on the target's `nextn` would break FN's LCo tiny file (in-file `nextn`, split trunk, Strata-pack test) | D5 keys on the trunk's merge (`hc_attn_down_inject`); no core change; unsupported pairings stated |
| 37 | A minor | the recipe hash covers the `WeightMap` (rule order, skip, root) | D1: FN's tuple, order, skip and root a design constraint |
| 38 | B minor | the model-aware messages cannot be built (no gguf in plugins; a generic drafter) | neutral `HOW`; spill text without sizes |
| 39 | B minor | `gguf_tensors` breaks `test_config_equals_the_hf_checkpoints` | excluded there; step 1 |
| 40 | B minor | L11's mechanism unstated (std.ops would move 27 histories) | drafter-local aux linear over gathered rows |
| 41 | B nit | `kernels.ggml_cuda` missing from §3 / R6; L7 duplicates acceptance 4 | §3 row, R6; L7 folded into acceptance 4 |
| 42 | B nit | the recipe-hash test needs FN's cached files | `model`-marked, both FN histories, pre-merge full run |
| 43 | A minor | regenerating fixtures rewrites every key; one env and pin for two files | `mtp_hf` appended, old keys checked; a second env var and pin; explicit MTP choice in `convert` |
| 44 | A minor | no lock has run a drafter under `grammar.xgrammar` | the step-3 smoke (D13) |
| 45 | C major | 2(e)'s bars contradict llama.cpp's KL / top-1 relation; ΔPPL without noise; only a gross plant | bars KL mean ≤ 0.08, top-1 ≥ 88%, \|ΔPPL\| ≤ max(2%, 0.25% + 2.5 SE by chunk); the path floor reported; `shexp_gate_off` must fail too |
| 46 | A nit, C minor | 8 chunks score only `v1-long`'s start; markup tokenized as text | 16 chunks, `v1-qwen3_5` first; Holon reads the base's ids |
| 47 | A nit, C nit | the base clamps at max − 16 | reference PPL from llama-perplexity's printed value; clamped targets counted |
| 48 | A nit | llama-server context and slots | `-c` ≥ prompt + 8,192, `--parallel 1`, stops cut by the engine |
| 49 | A nit | q8_0 KV moves prefill to `triton_attn` under (c)'s bars | noted; a failure rerun at bf16 KV, escalated |
| 50 | A nit | harness edits uncommitted | committed with step 0 |
| 51 | C minor | a 3-round by-round bootstrap is a min / max rule | the rule stated as such; 6 rounds then the bootstrap |
| 52 | C minor | L12's mechanism wrong (ADAPT_FETCH is admission) | credited under L3; L12 rewritten, expected small |
| 53 | C minor | L11 cannot move a gated cell | off in the matched arm; ranked for the lock and S-setup |
| 54 | C minor | D8 (ii) on the 5080 would need CPU experts in llama.cpp | both bases on the RTX PRO 6000; top-1 decides |
| 55 | C nit | two Strata tools confused | §8 cites `mtp_qwen4_rt.py:110-114` for the sidecar |
| 56 | C nit | the matched arm's fit is not the lock's | derived at start, aux share and head hit rate recorded |
| 57 | C nit | stale 5080 figures | 90–103 tok/s (0.67–0.77×); 0.58 GB outside the allocator, ≈ 52% / 56% |

**Round 3 (rev 3, `2a117ffb`).** All round-2 rows confirmed fixed (A: finding 36 resolved, the converter merges
file-wide and the real headers give n = 40 for the trunk, the sidecar and a `--no-mtp` trunk; C accepts the fixed
bars, the plant being the sensitivity check). New, all accepted, resolved in rev 4:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 58 | A minor | an other-form head file with `mtp.path` set raises the loader's bare error | `drafters.mtp` wraps that case too, model-neutral (D5) |
| 59 | A nit | three head-file forms, not two | D5's wording |
| 60 | A nit | the bars are full-vocabulary KL, the gate measured bucketed KL | the gated KL is full-vocabulary, computed in the tool; bucketed reported |
| 61 | B minor | `ctx.aux_model` cannot build a bare linear (it passes `layers`) | L11: the drafter builds and adopts the subset head itself |
| 62 | B nit | L3's admission rule would move `std.tiered` | stated as a `std.tiered` option, default off; §3 / R6 if kept |
| 63 | B nit | D5 should check the trunk's layers, not `blk.{n}` | D5's wording |
| 64 | C minor | ΔPPL's SE undefined; llama.cpp prints no paired SE | the paired SE, `compare.py`'s form; llama.cpp's per-chunk NLL from its running printout |
| 65 | C nit | `v1-long` documents span ≈ 2 chunks | clusters by document there |
| 66 | C nit | the plant's prediction had no number; what 2(e) can see | FN's 0.173 / 0.190 cited; escalate if a plant passes |
| 67 | C nit | two triggers for 6 rounds disagree | the 3% trigger dropped |

**Round 4 (rev 4, `d4b7aee4`; the harness `d2840760`).** All round-3 rows confirmed fixed. New, all accepted, resolved
in rev 5:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 68 | C minor | Holon cannot return full-vocabulary prompt logits (top-k lists only; 248,320 × 2,047 per chunk ≈ 30 GB of host objects) | row 60 reverted: the gated KL is bucketed at k = 256, a lower bound within ≈ 5%; `missing` and the base's tail mass reported |
| 69 | A nit | llama.cpp's KL / top-1 definition | top-1 from the base's stored argmax (ties first); the KL as row 68 |
| 70 | A nit | the per-chunk NLL bound | `--ppl-output-type 1`, the running mean NLL to 6 decimals (≈ 1.6e-5) |
| 71 | C nit | `v1-long`'s clusters | per position from the tool's offsets; 13 clusters (step 1: whole chunks, row 81) |
| 72 | A minor | the wrapper would blame a valid file for an out-of-memory error | worded for every cause, type kept; `test_mtp.py:133` in step 1 |
| 73 | B minor | the `qwen4` builds are 120-only and host-CPU-native in one directory; §6 vs §12 disagree | `setup_baselines.sh qwen4` per card class (`QWEN4_CLASS`); §6 and §12 reworded |
| 74 | B nit | L11's head built outside the meta device | under `torch.device("meta")` |

**Round 5 (rev 5, `c7b83f52`; the harness `15e1dd53`).** B and C: nothing remaining. A: rows 69, 70, 72 fixed, one
nit, resolved in rev 6:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 75 | A nit | the k = 256 golden's construction: padding with clamped ids inflates `missing`; a 1 − Σ tail cannot be exact | top 256 over unclamped entries, −inf padding; the tail summed directly; the clamped mass a bound; "lower bound where nothing is imputed" |
| 76 | A nit (rev 6, `c685cc40`) | `compare.kl_topk` treats −inf padding as missing ids and imputes to them (CPU check: bucketed 7.65e-7 against full 2.82e-7, `missing` 5) | step 1: −inf golden slots count as found; `missing` over real ids |

**Round 6 — step 1's code (`a9f1e3a8`, `595905b1`, the judge `5b7d99be`).** Nothing blocking; all accepted, fixed
in one commit:

| # | Reviewer, severity | Finding | Resolution |
|---|---|---|---|
| 77 | lead (implementer) | the fused `in_proj_ba` on the CPU is not row-invariant: the prefix-hit test fails | D2's fallback: the halves apart off CUDA (D2); A and the panel checked that CPU and GPU share `_split` and the plants |
| 78 | A minor | `vendor.sh --check` does not hold `std.hyper`'s new `[provenance]` | added to `STAMPED`; "four units" |
| 79 | A, B, C minor | `GDN._ba`'s CPU branch passes a `prepare_input` handle to `F.linear` | unwraps to its `x` |
| 80 | C minor | the tiny logits bar 1e-4 sits ≈ 100× over the clean floor (9.5e-7): a 1% error in every GDN output passes (9.25e-5) | 1e-5 (clean 9.54e-7 on both files, the merged plants 5.6–7.4e-4); the MTP head-x bars stay 1e-4 (clean 2.4–3.6e-7) |
| 81 | C nit | a cluster-count mismatch in `llama_kld` is a failed check after scoring | a `ValueError` before scoring; clusters are whole chunks (majority cluster), §1 2(e) |
| 82 | C nit | the MTP head's fused `_input` keeps the [T·n, 2H] copy alive through `.float()` | freed first |
| 83 | A nit | `hc_inject_unscaled` is inert on a merged file | `_HC.parts()` used by `mix` and the plant |
| 84 | B nit | a model name in `std.hyper`'s docstring; the dead `PAD` fallback; the GLM converter comment | removed; removed (D4); reworded |

## 12. Build and speed record

**Step 0, N0 (2026-12-06), done for the sm_120 cards.** Built in the CUDA 13.0 container on an RTX 5080 desktop:
llama.cpp `db7654fe6` (sm 86 / 89 / 120a; `llama-server`, `llama-bench`, `llama-perplexity`) and Strata `209be8e61`
(`q4_lite`, `120-real;120-virtual`, checked by `--geometry`). Both build for the build host's CPU, so
`bench/setup_baselines.sh qwen4` now builds per card class (`QWEN4_CLASS`, into `.envs/{llama.cpp,strata}-qwen4-<class>`,
Strata at that class's SM; each binary's hash in the evidence): the 4090 and 3090 builds come at step 4 on their own
hosts, and the 5080 / 5090 build is redone under its class directory before N1's timed arms. Strata's preparation (trunk view `trunk40.gguf`, its pack,
the uniform 40 × 256 profile, three MTP runtimes: in-file, sidecar, BF16 route) with every input hash matching
Strata's pins; the commands and every output's sha256 recorded with the step's evidence. The `qwen4` corpus tokenizes
to the same 189,707 ids as `fn`'s, so FN's request plans carry over. Smoke runs (one request each, not evidence) reach
READY on every Strata arm with 0 reused tokens; Strata's in-file head loads and drafts. Timed arms (N1) wait for
the design's close.

**Step 2 (2026-12-06), stop 3: first correct output** (RTX PRO 6000 at `ed2ae770` / `ca59aef4`; the evidence files
`qwen4_{firstout,gate-c,gate-d,gate-e,l0,offload-smoke,fn-verify}_*.json`):
- **First output:** five prompts (English and Chinese, thinking on and off, code) coherent; `</think>` kept and
  parsed (D6); the in-file MTP head at 2.404 tokens per pass. An RTX A5000 with the offload store: coherent, 2.354.
- **2(e):** KL mean 0.0301, p50 0.00214, p99 0.428; top-1 95.2%; ΔPPL +0.17% ± 0.67% (3.2684 vs 3.2628), 32,752
  positions; `missing` 0.094, the clamped-mass bound ≤ 0.028. Plants fail every bar: `gdn_z_heads_untiled` KL 7.51,
  `shexp_gate_off` 3.92.
- **2(d):** Holon 70 / 72, llama.cpp 71 / 72; degenerate 1 / 72 each (the same item).
- **2(c):** KL mean 0.115 (bar 0.13), **p50 0.0129 / 0.0131 against 0.007: fails**; bf16 KV the same; MTP pair KL
  0.0060, p99 0.107 (passes); the plant fails. Bitwise repeatable at one step size; every step pair alike, dense band
  included; per-layer differences grow smoothly (no site jumps). On 2(e)'s text Holon's step noise (p50
  0.0017–0.0018) is at or below llama.cpp's `-ub` noise (0.0017–0.0019); the overshoot is on the chat-formatted
  `v1-long` prompts. The coordinator's ruling: the p50 bar for this model becomes max(0.007, 1.25 × llama.cpp's own
  step-size p50 on the same prompts and positions), measured, read by panel C, then recorded; the KL mean bar and
  the plants unchanged, p99 reported (2(c) has no p99 bar); a miss of the new bar is a finding, not a bar to move
  again. **Measured and passing** (`qwen4_gate-c-calibration_rtx-pro-6000_2026-12-06.json`; panel C: sound): a
  libllama program scores consistency.py's four `v1-long` prompts as their exact ids (49,596 positions, one sequence
  each, q8_0 K / V and indexer cache, flash attention), n_ubatch 1 / 250 / 512 against one-shot, through
  `consistency.compare` (k = 20). llama.cpp's KL mean / p50 / p99: ub 1 0.1207 / 0.01307 / 2.244, ub 250 0.1141 /
  0.01245 / 2.065; the bars 0.01634 (decode) and 0.01556 (chunked). Holon (re-scored at `a783534f`, the tree's only
  change `064417af`'s sm_89 table, inert on sm_120; steps 1 and 250 reproduce the gate's numbers): 0.1154 / 0.01294 /
  2.019 and 0.1153 / 0.01314 / 2.066, each prompt within 0.94–1.08× of llama.cpp's p50; the plant
  `qsa_decode_select_shift` still fails (KL mean 0.207, p50 0.0278). The KL mean margin is thin (llama.cpp's own
  0.1207 against 0.13): every rerun reports llama.cpp's KL mean beside Holon's.
- **Acceptance 4:** L0 sm_120 393 passed, sm_86 374 passed, memcheck clean on both; Q5_K proven on sm_86
  (`018ac946`). sm_89 incomplete (the RTX 4090 lost its GPU twice): rerun before the close.
- **R6:** FN's RTX 5080 lock (`13.lock`) re-traces byte-identical; only the six changed units' `src` differ.
- **Follow-up (not this milestone):** `holon_tools propagate` / `tune` on an offload lock need `--host-memory`
  (in-process engines never read the live RAM, `v1-auto-config.md` P2, a reviewed choice); deriving it there as
  `holon serve` does reverses P2, so it is left for its own change. **Done** (2026-12-19): the lock tools derive it,
  `v1-auto-config.md` P2's amendment.

**Step 3 (2026-12-06): deployments** (`a783534f`, the profile and sm_89's Q5_K committed as `064417af`; the evidence
files `qwen4_step3-*.json`):
- **Profile:** `holon_tools profile` over `v1-qwen3_5`'s 24 prompts × 128 tokens with the MTP head counted, shipped as
  `std/holon_std/tiered/profiles/cf5253c7…-Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.profile.json` (sha256 `93c228e2…`);
  its `checkpoint` entry names the shard's file (matched by size, as FN's and GLM's shipped profiles), not the build
  host's cache blob.
- **Candidate locks** (scratch plans, `tune` with L2 reported "not run": no L2 input exists for this model yet; step
  5 makes a bf16 GPU reference, D15a, as GLM's): q8_0 KV; `rows.place=ple:host,token_embd:host`; the in-file MTP head
  (`drafters.mtp`, `fixed_k` k = 3, `greedy`); `grammar.xgrammar`; 33,792 tokens; FN's `hc.prefill=bf16x3`,
  `moe.router_dtype=bfloat16`, `ggml_cuda.pass_rows=4096`; offload classes FN's store options at 4K steps (5080
  `moe.lend_peak=on`, `moe.cache=aux.*=0.3`; 24 GB `aux.*=0.5`); the 5090 all-resident at 8K steps.
- **Fit:** RTX 5080 52.2% of the trunk's experts (lent), 15,300 / 16,303 MiB peak, 31.43 GiB pinned; RTX 3090 90.9%,
  23,768 / 24,576 MiB; RTX 5090 all-resident, 31,316 / 32,607 MiB, 11.0 GiB pinned. MTP tokens per pass 2.42 / 2.363 /
  2.317. The 4090's ledger did not run (its card lost its GPU).
- **Acceptance 6:** `holon serve unsloth/Qwen4-35B-A3B-GGUF`, no flags, with each candidate as the class's lock:
  READY and a 33,792-token request on the 5080, 3090 and 5090; no swap, no CPU expert sites.
- **Acceptance 3:** every candidate's snapshot ×3 identical (5080, 3090, 4090, 5090); on the RTX PRO 6000 the
  offload store capped at `moe.cache=*=0.15` with MTP experts in the store, and the PLE table from the SSD, each
  byte-identical to all-resident; the plants `aux_row_padding` and `rows_off_by_one` differ.
- **N3 (D8):** UD-Q3_K_XL / UD-Q4_K_XL decode at 4K on the 5080, drafting off: 1.051, 1.048, 1.049 by round, under
  1.15: **the 5080 keeps UD-Q4_K_XL** ((ii), (iii) not run).
- **D13's smoke:** `drafters.mtp` + `grammar.xgrammar` on the 5080, 3090 and 5090: the forced tool call and a strict
  `json_schema` parse, 26–43 drafts accepted.
- **acceptance 4, sm_89:** completed on an L40 (sm_89; every RTX 4090 was in maintenance): MoE and the row tests 189
  passed, memcheck clean; Q5_K proven on sm_89 (`064417af`).

**§9 lever: QSA attend and select (2026-12-06, `b22b7842`).** The 5080 profile's two QSA gaps, each to one cause:
- **Prefill attend** (≈ 1,429 ms a 32K prompt against Strata's 383): `qsa_attend` from the q8_0 cache gathered one
  fp16 scale per value, a [256, 64] and a [64, 256] scale tile per 64 tokens, while the int8 values themselves were
  cheap (the same kernel with the scale skipped: 5.8 ms a 4,096-token step at 32K on the 5080, 13.0 on the A5000).
  Now each token's 8 scales load once and broadcast over their 32 values, multiplied in fp16 (int8 × fp16 is exact
  before its one rounding, so the output keeps the old kernel's bits: 80 cases bitwise, subnormal scales, Qwen4's and
  FN's heads, every split). A 4,096-token step at Qwen4's shapes, old → new: RTX 5080 13.75 / 18.74 / 18.99 →
  5.70 / 7.76 / 8.02 ms at 4K / 16K / 32K; A5000 39.1 / 57.0 / 59.6 → 11.4 / 15.3 / 16.5. Decode and verify rows
  gain too (A5000 at 32K: one row 18.1 → 13.5 µs, four 49.3 → 33.8). Strata follows the same structure (a program per
  query and kv head, G padded to 16 rows) but keeps K / V as int8 in shared memory and applies the scales outside its
  MMAs (`qsa_prompt_attn.cu`, `prompt_attn_i8_kernel`): the rest of the gap (its 383 ms a 32K prompt is ≈ 4.8 ms a
  step and layer on average; Holon's now 5.7–8.0).
- **Decode select at 32K** (`_topk` 0.469 ms a step): `_topk` held a row in registers up to 8,192 blocks; every decode
  step after a 32K prompt has 8,193 or more, and each of its 31 rounds re-read the row from memory. The option
  `qsa.topk_tail=on` (default off, so FN's and GLM's locks keep their path) holds the row's next blocks, up to the
  table's capacity (8,448 at 33,792 tokens: a 256-block tile), in registers as a second tile. The same blocks, ties
  included (96 cases, unsigned and signed scores). Score + top-k, one row / four rows: RTX 5080 41.6 / 46.1 → 14.5 /
  19.0 µs at 32,832 tokens (12.6 / 17.7 → 13.0 / 18.0 at 32,768, under the limit); A5000 65.1 / 69.1 → 23.8 / 27.5.
  Strata's is an 8-bit radix select (four 256-bin histogram passes) over a cluster of 8 CTAs per query on sm_90+
  (`qsa_select.cu`, `block_topk_cluster_kernel`); in one Triton program, `tl.histogram`'s four passes were ≈ 1.4×
  slower than the bit search (A5000, rows within the register limit), so the bit search stays. Qwen4's locks take the option at their next tune; it moves no trace.
- **Scope:** `holon_tools impact kernels.qsa_triton`: FN IQ2_XS (5080), FN IQ3_S (5090), GLM (5080, 5090), by `src`
  only. Their bindings and traces do not move: FN reads `kv.hnd`, which the attend change does not touch, and no lock
  sets the option. FN IQ2_XS's RTX 5080 `13.lock` propagated to `b22b7842` on an RTX 5080 (a copy of `plans/`):
  `advance`, the snapshot trace byte-identical over 3 runs; only code pins differ.
- **Tests:** `test_qsa_kernels` on sm_86 9 passed (fp8 skipped), the q8_0 case at 16 heads within the attention
  budget (worst 0.610, max error 0.0312, the old kernel's numbers to the digit); memcheck 0 errors (sm_86);
  `test_qwen4_exp_cpu` with both tiny files 27 passed.

**Step 4 (2026-12-06), D11 at `064417af`** (the evidence files `qwen4_d11_{rtx-5080,rtx-5090,rtx-3090}_*.json`;
Holon / S-rec, decode and prefill at 1K / 4K / 32K, worst round's median where the verdict is clear):

| Card | Row | Decode | Prefill |
|---|---|---|---|
| RTX 5080 | off | 1.04 pass / 0.98 / 0.94 | 0.85 / 1.00 pass / 0.88 |
| RTX 5080 | MTP | 0.92 / CI [0.953, 0.996] / 0.96 | 0.91 pass / 0.99 pass / 0.87 |
| RTX 5090 | off | 0.98 / 0.97 / 0.90 | 1.48 pass / 1.08 pass / 0.88 |
| RTX 5090 | MTP | 0.85 / 0.80 / 0.84 | 1.45 pass / 1.07 pass / 0.87 |
| RTX 3090 (stand-in) | off | 0.86 / 0.83 / 0.79 | 0.84 / 1.01 pass / 0.78 |
| RTX 3090 (stand-in) | MTP | 0.83 / 0.74 / 0.74 | 0.92 pass / 1.00 pass / 0.78 |

The RTX 4090 was in maintenance on both clusters: its cells and lock wait for it (required before the close; the
coordinator's ruling), the 3090 stands in for development. On 24 GB S-rec computes misses on its CPU (0.07–0.67
experts per layer-window); Holon / S-gpu there: decode 0.97 / 0.91 / 0.87 (the coordinator: a 24 GB cell that ends
near parity with S-gpu but under S-rec is recorded as the no-CPU-experts rule's structural difference). Holon's
hit rates exceed Strata's on the 5080 (0.95–0.98 vs 0.93–0.95). The profiles re-ranked §9's levers: QSA's prefill
attend (≈ 1.0 s of a 32K prompt on the 5080) and decode top-k at 32K (new), L1, the shared expert's split-K and the
store's `k_resolve` (new), the verify pass's routed-expert multi-row gemv and GDN glue (new, the 5090's MTP gap),
the 24 GB verify misses (L12, 5.2 ms per pass) and the head's `aux.*` share (L0), prefill expert streaming (3.08 GB
per 4K chunk against Strata's 1.0 GB). L10 and L4 are dropped (Holon is ahead or the share is ≈ 0.1 ms).

**Lever QSA (kept, `8a7a377f`):** `qsa_attend` reads each token's q8_0 scales once (bitwise the old output: no
switch); `qsa.topk_tail` (option, off by default: FN's select shapes are Qwen4's) keeps rows past 8,192 blocks in
registers, the same selection, ties included. RTX 5080 A/B against `064417af`, 6 rounds off / 3 MTP
(`qwen4_lever-qsa_rtx-5080_2026-12-06.json`): 32K prefill +19.8% (off) / +19.5% (MTP), 32K decode +4.9% / +3.5%,
4K prefill +16.2%, 1K decode flat; greedy ids identical in every request; the lock advances byte-identical and runs
identical ×3 with the option on. Against S-rec: 32K prefill 1.05 / 1.04 pass, MTP 32K decode passes, 32K decode off
CI [0.980, 0.996] still fails. FN's 5080 lock advances byte-identical.

**Lever verify (kept, `cd999a59`, `49d038f3`):** the 5090's MTP gap is per-pass time, not acceptance (tokens per
pass 2.431 / 2.536 / 2.455 against S-rec's 2.286 / 2.560 / 2.427). `causal_conv1d` runs decode and verify steps in
64-channel blocks, and a verify step's GDN replay is one launch for every layer, its saves one per layer; bitwise.
RTX 5090 A/B against `df5afc56`, 3 rounds (`qwen4_lever-verify_rtx-5090/evidence.json`): MTP decode +6.3% / +6.0% /
+6.0% at 1K / 4K / 32K (per pass 7.61 / 7.86 / 7.97 → 7.17 / 7.41 / 7.52 ms), off decode +0.4%, prefill noise;
greedy ids identical in all 99 comparisons. Holon / S-rec MTP decode 0.855 / 0.808 / 0.889 → 0.909 / 0.857 / 0.942.
The 5090 lock advances with its snapshot trace byte-identical (`kernels.fla`, `kernels.gdn_triton`,
`std.mixers.gdn` by `src` only), as do FN IQ3_S (5090) and IQ2_XS (5080); FN's 32K decode guard +2.5% (MTP). The
remaining 4K verify pass, eager (7.58 ms) against Strata's stage map: GDN glue +0.29 ms (its gemvs at parity), HC
+0.19 (L1), the shared expert's gate and glue +0.15 (L13), the drafter's glue +0.13; Holon is ahead on QSA, the
routed experts and lm_head.

**24 GB levers on the RTX 3090 stand-in** (scratch locks from the 3090 lock, each propagated with its snapshot trace
byte-identical ×3; evidence `qwen4_lever-{qsa-kept,l0-aux-share,l5-prefill-stream,l12-verify-misses}_rtx-3090_*.json`):
- **QSA on sm_86** (kept code / `064417af`): 32K decode +6.6% off / +4.7% MTP, 32K prefill +43.5% / +42.7%, 1K
  decode noise.
- **L0, kept:** `moe.cache` `aux.*=1.0` (the whole head resident, from 0.5): MTP decode +4.1% / +5.0% / +3.7% at 1K /
  4K / 32K; the head's hit rate 0.88 → 1.0, the target's 0.998 / 0.994 / 0.995 → 0.997 / 0.995 / 0.993; MTP 1K
  prefill −1.9% (recovered below).
- **L5, kept:** `moe.stream_tokens=1024`: a 1K prompt streams every absent expert ahead of each layer instead of
  fetching its routed misses, 1K prefill ×1.85 off (≈ 2,650 → 4,850 tok/s) and ×1.31 MTP; 4K and 32K noise; MTP 1K
  decode −0.5%. `moe.pipeline=4` +16.7%, `pipeline=16` −20%, `max_step_tokens=8192` and `moe.lend_peak=on` lose:
  reverted. Step 4's "3.08 GB per chunk against Strata's 1.0 GB" was wrong: 1.0 GB is Strata's decode-time absent
  set; its prompt walk also streams the 1,223 slots it borrows (2.38 GiB), ≈ 3.4 GB per chunk by Holon's count.
- **L12, measured:** `moe.split=on` already fetches on the high-priority stream. In graphed passes (1K, from the
  fourth step) the fetches run beside the expert pass (trunk 1.46 ms, head 1.05 ms of a 15.5 ms pass); the head's
  Q8_0 experts were 55–65% of the fetched bytes, which L0 removes (pass −3.2%). Step 4's 5.2 ms per pass was eager
  and from the first 11 steps after the prompt, whose lent slots come back empty (3–4× the later miss rate).
- The 3090 scratch lock with all three served by `holon serve <model>` alone: READY in 168 s, peak 23,768 of
  24,576 MiB, no swap; the forced tool call and `json_schema` parse.

**Lever GDN glue 2 (kept, `d2cac49e` as cherry-picked):** a verify step's conv writes the rewind's saves and the
replay's mixed buffer itself (`causal_conv1d@1`'s optional `verify`; a conv without it keeps the old path), dropping
a save launch and a copy per layer; bitwise (a new test, and the graphed rewind test). RTX 5090 A/B against the
verify lever, 3 rounds (`qwen4_lever-gdn2_rtx-5090/evidence.json`): MTP decode +1.06% / +1.07% / +1.04% (per pass
7.157 / 7.405 / 7.514 → 7.081 / 7.327 / 7.442 ms), off decode and prefill noise, greedy ids identical in all 99
comparisons; Holon / S-rec MTP decode 0.920 / 0.867 / 0.953, off 0.979 / 0.975 / 0.977. Qwen4's 5090 lock and FN
IQ3_S (5090) and IQ2_XS (5080) advance byte-identical; FN's 32K guard: off noise, MTP +0.45%. Not built: the
gated norm fused with ggml_cuda's q8_1 quantize (a cross-provider `qlinear@2` contract for ≤ 0.3%), and core's step
prologue (`executor._derive`, ≈ 100 small index kernels, 0.14 ms eager per pass): a core change, for the owner.

**Lever L1 (kept, `6a836837`, `194ede46` as cherry-picked):** `std.hyper` holds a Q8_0 HC weight as stored where a
pinned mix serves the fact `weight_dtype = "q8_0"` (others dequantize at load as before, D3); `hc_triton`'s GEMVs
read q × d per 32-run (exact in float32), prefill under bf16x3 runs two fused kernels, and a fused `down_inject` is
read in place. The bf16 path's kernels are bitwise unchanged; Qwen4's numerics move (its HC was bf16-rounded), so
gates (c) and (e) rerun at the close. RTX 5080 A/B against `df5afc56`, 3 rounds (`qwen4_lever-l1_rtx-5080_*.json`):
11 of 12 cells win, off decode +4.4% / +4.1% / +4%, prefill +1% to +8.5%; MTP 4K decode 0.979, with tokens per
pass 2.525 → 2.388 on a different continuation (the arms' text diverges from an early token). A same-text check
settles it (`qwen4_l1-accept_rtx-5080`; the first 8,192 tokens of corpus request 32768/0, teacher-forced, the head
resident on both arms): the head's draft-1 acceptance 0.9018 kept / 0.9029 L1, CI of the difference [−0.0031,
0.0054], every position bucket's CI including 0; on the 8,056 positions where the targets agree 0.9106 / 0.9109. The
loss is the text's, not the head's. FN's 32K guard: no slowdown, ids identical. Against S-rec with L1 the off 4K
and 32K decode cells pass.

**Found on the way:** `mtp.front=off` (the head's forward over prompt rows) fails in the first prompt step under
offload with a partly resident head (the store's error 4, a step's lent slots short of a pass's staging; the same
under `--max-step-tokens 1024`, `moe.pipeline=1`, `moe.lend_peak=off`); it runs with the head resident. No lock
sets it; a follow-up.

**Lever drafter glue (kept, `31f26f96` as cherry-picked):** `drafters.mtp`'s per-step pairing, carry and each
draft's argmax-and-store run as four Triton launches on CUDA (`drafters/mtp/kernel.py`, called directly as
`grammar/xgrammar` does; the CPU keeps the torch ops), bitwise (a new test over ties, NaN / inf, zero-token rows).
RTX 5090 A/B against the GDN glue lever, 3 rounds (`qwen4_lever-draft_rtx-5090/evidence.json`): MTP decode +0.73% /
+0.69% / +0.64% (per pass 7.081 / 7.323 / 7.436 → 7.029 / 7.278 / 7.388 ms), off noise, greedy ids identical in all
99; Holon / S-rec MTP decode 0.927 / 0.873 / 0.961, off 0.978 / 0.974 / 0.976. Qwen4's 5090 lock and FN's two
advance byte-identical; FN's 32K guard MTP +0.33%. What is left of the drafter's glue is core's `_prepare_substep`
(≈ 25 µs per draft step) and `std.mixers.qsa`'s `IndexMeta.prepare_device` (≈ 6 µs per call, the shared QSA path;
deferred, ≈ 0.3%).

**GC pause (found by the MoE lever's Qwen3-30B guard):** Qwen3-30B-A3B's 1K prefill on the RTX 5080 measured 0.69×
under the MoE lever's tree; the GPU work was the same (nsys), the loss a 75 ms gen-2 collection over the ≈ 460k
objects the engine holds after startup landing inside the request. Where it lands follows the process's allocation
count (one extra import moved it out: 5,432 vs 5,406 tok/s); `gc.freeze()` after the engine is built removes it for
both arms (two rounds ≈ 1.00×). Freezing at startup is a core change, for the owner
(`qwen4_lever-moe-fix_rtx-5080/record.json`).

**C1 (approved, `0de658f4`):** the owner approved freezing the collector once the engine is built (core, every
lock's `holon` pin moves; the close's round re-pins them with identical traces). Its effect on Qwen4's RTX 5080 D11
cells and on Qwen3-30B's guard is measured as its own A/B line below.

**Step 4 follow-ups (not this milestone):**
- **C2, a fused step prologue** (deferred, then approved at stop 4): core's `executor._derive` (positions, verify
  drafts, per page group the table gather and write index: ≈ 100 small kernels per step, 0.14 ms eager) and
  `_prepare_substep` (≈ 24 per draft step, ≈ 75 µs per pass) are 2–3% of a 4K verify pass on the RTX 5090 (eager;
  graphs hide part). It came back when the 5090's MTP decode was the last failing cell (the stop-4 rulings below).
- `std.mixers.qsa`'s `IndexMeta.prepare_device` in one launch (bitwise, ≈ 20–25 µs per pass, every QSA model's path).
- The gated norm fused with ggml_cuda's q8_1 quantize (a cross-provider `qlinear@2` contract, ≤ 0.3%).
- `mtp.front=off` under offload with a partly resident head (the store's error 4).
- The prebuilt native modules: L14 (`ebd57a0b`) changes `kernels.expert_io`'s CUDA source, so the next pip release
  rebuilds them for sm_86 / 89 / 120 (v1-pip's publish-time list).
- The SwiGLU fused into the shared expert's down-input q8_1 quantize (a cross-provider fusion, ≈ 0.06 ms per 5090
  MTP pass; the owner: a follow-up).
- `qsa.topk_tail` on by default (exact, faster wherever measured, set by every Qwen4 lock; off, an unlocked card
  such as the RTX 4090 today runs the slower path): the next round that moves `kernels.qsa_triton`, whose
  `plugin.toml` holds the default (panel B, the close).
- `gdn_rewind@1`'s optional `save` is dead where `causal_conv1d@1`'s `verify` serves (every shipped deployment):
  remove it, and `kernels.fla`'s `save` / `_save` with it, in the next round that moves `std.mixers.gdn` and
  `kernels.fla` (panel B).
- `std.hyper` repeats core's kernel-pin rule to decide the Q8_0 storage: a pin-aware candidates query at the next ABI
  change (panel B).
- `test_triton_fp8::test_linear_rows` under compute-sanitizer memcheck (torch's caching allocator off): 16 errors,
  the same on main (`954c060f`) and this branch (L40, sm_89), all CUDA API errors of its graph capture, none a memory
  access: `cudaErrorStreamCaptureUnsupported` (900) on `cudaMalloc` and `cudaGetLastError` during capture, then
  `cudaErrorStreamCaptureInvalidated` (901) on `cudaStreamEndCapture` and `cudaGetLastError`, each ×4 (one per
  parametrization); without the caching allocator the capture allocates. Pre-existing: memcheck runs skip the graph
  tests, or warm their buffers before capture (the coordinator, the close).
- The RTX 5080 lock's `moe.loan_fixed_mib=386` is the worst overflow its tune measured plus the default 20 MiB:
  derive the loan from the check steps' peak, or give it headroom, before a moved trace's L2 runs it again (panel C).
- The RTX 3090's Qwen4 trace differs between two RTX 3090 desktops (run-identical on each, L2 passing on both; the
  first difference at the first step after a prefill): an open item, accepted as the Qwen3.8-27B's (the coordinator,
  2026-12-07); the lock carries the rounds' desktop's trace. Panel C's cheap checks, run at `1138502c`, rule out the
  build and the drafter: every sm_86 and x86 native module's sha256 and the building nvcc (13.0.48) are the same on
  both desktops; Qwen3-30B-A3B Q4_K_M's 3090 lock verifies byte-identical on the other desktop; a Qwen4 snapshot with
  drafting off (the 2.lock's flags, `--max-draft-tokens 0`) still differs between them (`ca012cd6` / `784e6176`).

**MoE lever (L14, L15 kept as `ebd57a0b`, `5f604ac8`; `moe.pipeline=2` later superseded by 512-token streaming; L13
held, then kept):** `expert_io`'s `k_resolve` lists its fetches a warp per role with its tables prefetched into L2,
`lend` scans along rows, and the pipelined resolve's sentinels are a `fill_` (no stream sync); bitwise. L13
(`ffn.shared_gate=fused`, a gated shared expert's gate as one `sigmoid_gate@1` kernel) changes the gate's summation
order. RTX 5080 A/B against `df5afc56` with all three and `pipeline=2` (`qwen4_lever-moe_rtx-5080/evidence.json`, 6
rounds): prefill wins everywhere, 1K +17.4% off / +10.1% MTP, the rest ≈ +1.2%; against S-rec every prefill cell
passes (kept failed off 1K). A bisect (off, 4K / 32K, 3 rounds): the code alone and `pipeline=2` alone keep every id
(18 / 18) and win decode +0.64% / +0.57%; the fused gate alone moves every id (0 / 18), so its decode compares
different continuations (+1.01% / −0.12%, fixed length) and its win is not shown on the 5080. It is held for an A/B by
per-pass time on the RTX 5090, where every expert is resident and a pass's time does not follow the text. Guards:
Qwen3-30B-A3B's 5080 lock re-traces byte-identical, its decode +2.0% / +1.1% with ids identical, and its 1K prefill
0.69× was the GC pause (C1); FN's 32K guard wins +0.18% off / +0.07% MTP with ids identical.

**L1 on the RTX 5090** (`qwen4_lever-l1_rtx-5090/evidence.json`, the tip `31f26f96` against it without L1, 3 rounds;
no id matches, so per pass is the comparison): off per pass −4.0% at every context (Holon / S-rec off decode 1.019 /
1.014 / 1.016, from 0.974–0.979: all pass); MTP per pass −0.6% / noise / −0.3% (the 4-row HC barely moves; its 4K
decode 0.920 is the text, tokens per pass 2.536 → 2.260 at a flat pass time); 1K prefill −6.6% off / −6.9% MTP (the
fused bf16x3 Q8_0 kernels at 1,024 rows: `_down_x3`'s 128 CTAs under one wave of 170 SMs), 4K / 32K prefill +0.7% /
+1.4%. The lock: `approve`, the 41 HC mix sites re-bound, the trace moved (Qwen4's own, not yet committed); FN IQ3_S
(5090) advances byte-identical. A follow-up on L1 (a row-count-aware prefill tile, `_mix_rows` for 4 rows on sm_120)
is in its A/B. The 4K verify pass against Strata's stages now: HC +0.15 ms, GDN + rewind +0.26, the shared expert
+0.15 (L13), the drafter +0.08; QSA −0.21 and the routed experts −0.13 ahead.

**Deployment options on the RTX 5080, and 512-token streaming** (scratch locks from step 4's 5080 lock on
`df5afc56`, each trace byte-identical ×3; `qwen4_lever-{l5-prefill-stream,l0-aux-share}_rtx-5080_*.json`,
`qwen4_lever-l5-stream512_rtx-3090_*.json`):
- **L5, kept `moe.stream_tokens=512`** (from 2048) on the RTX 5080: 1K prefill +11.5% off / +12.2% MTP, 768-token
  prompts +45.5% / +40.8%; 4K / 32K noise; 1K decode −0.4% to −0.6%. On the RTX 3090 against its 1024: 512- and
  768-token prompts ×2.03 / ×2.52 off, ×1.63 MTP at 768 (MTP's 512-token prompts stay staged); decode −0.1% to −0.65%.
- **L0, kept `aux.*=0.75`** (from 0.3) on the RTX 5080: MTP decode +2.3% / +2.7% / +1.9%; 1K prefill −2.0%; 1.0
  loses to 0.75 (0.996–0.997). The head's hit rate .718 / .658 / .667 → .977 / .977 / .969, the target's −0.3
  points (each 0.25 of head share ≈ 0.2 points of the target's on 16 GB).
- The 5080 scratch lock with both served by `holon serve <model>` alone: READY in 68 s, the 33,792-token request
  5.12 s, MTP 2.42 tokens per pass, the tool call and `json_schema` parse, peak 15,300 of 16,303 MiB, no swap.
- `moe.pipeline=2` (the MoE lever's 1K win on the staged path) and 512-token streaming both act on 1K prompts: the
  final locks are A/B'd as a whole in the closing D11.

**L13 (kept, `5a44feb9` as cherry-picked; `ffn.shared_gate=fused` for Qwen4's locks):** RTX 5090 A/B on the tip
`95fc31dd`, 3 rounds, per pass (`qwen4_lever-l13_rtx-5090/evidence.json`): off −1.9% at every context (on matching ids
decode +1.9% / +2.0%), MTP −0.3% / −0.3% / noise (+0.3% on matching ids); prefill noise. Eager, the shared expert
0.483 → 0.361 ms per 4K verify pass and the head's 0.057 → 0.028; graphed, the MTP pass gains 0.02–0.04 ms (the
shared expert is mostly off the 4-row pass's critical path). The lock with the option: `approve`, the trace
byte-identical, the two new `sigmoid_gate@1` sites; FN IQ3_S (5090) advances byte-identical. Off by default: the 20
committed locks `std.ffn` / `triton_fp8` reach re-pin in the close's round. Holon / S-rec off decode on the 5090 now
1.019 / 1.035 / 1.035; MTP 0.937 / 0.872 / 0.963. C1 changes nothing on the 5090 (ids 99 / 99, per pass within 0.1%).

**The RTX 5090's MTP pass, graphed** (`qwen4_probe-mtp-timeline_rtx-5090/evidence.json`, nsys over 21 passes at 4K on
`5e62b120`, node-level under `--trace=cuda-sw` (+1.7%), against Strata's node trace over 123 windows): period 7.18 /
6.48 ms, GPU busy 7.01 / 6.28, idle 0.165 / 0.177; Holon's host is ≈ 6.6 ms ahead of the GPU (one graph per pass, its
two event syncs only while the GPU runs). The gap is kernel time inside the graph. Graphed op time, Holon − Strata:
HC +0.42 ms (three kernels per 4-row mix, 18.0 µs, against two at ≈ 13.4 µs with the up projection on tensor cores;
the current HC tiles are the fastest of 31 settings), glue +0.29 (mostly core's prologues, C2), the q8_1 activation
quantize +0.20 (per linear against Strata's once per input), the shared gate and SwiGLU +0.12, the router +0.11;
QSA −0.18, the dense GEMVs −0.16, GDN −0.08. Next: an opt-in HC 4-row kernel with a tensor-core up pass (est. 3–5% of
a pass), the router's launch shape for 4 rows (bitwise), the router's q8_1 of x shared with the shared expert (if
the same provider's handle allows it).

**C1's A/B line** (`qwen4_probe-gc_rtx-5080/evidence.json`, RTX 5080, `ae6536aa` against `0de658f4`, 3 rounds, without
the collector probe, whose imports move where a collection lands): Qwen4's D11 cells freeze / no freeze 0.9999–1.0004
off, MTP 1K prefill 1.0021 and decode 1.0002, so the freeze closes none of the 1K prefill gap (Holon / S-rec 0.860 /
0.864 off, 0.939 / 0.937 MTP, on step 4's streaming setting); Qwen3-30B-A3B's 1K prefill under the MoE lever 0.709×
→ 1.011× of the freeze tip (moe with the freeze / without 1.420), its 1K decode 0.7% slower under the freeze. Locks
advance byte-identical (Qwen4's scratch chain, Qwen3-30B's 15 → 16).

**The RTX 5080 at the tip** (`qwen4_lever-pipeline_rtx-5080_*.json`; code `95fc31dd`'s, the lock with
`qsa.topk_tail=on`, `moe.stream_tokens=512`, `aux.*=0.75`; `approve`, Qwen4's trace moved by L1, run-identical ×3):
`moe.pipeline` 2 against 8 is noise in every cell now that 1K prompts stream (ids identical), so the lock keeps 8 and
the MoE lever's `pipeline=2` is not taken. Holon / S-rec, 3 rounds, pooled [CI]:

| Row | Decode 1K / 4K / 32K | Prefill 1K / 4K / 32K |
|---|---|---|
| off | 1.098 [1.061, 1.137] / 1.049 [1.024, 1.079] / 1.037 [1.011, 1.047] | 1.008 [0.931, 1.107] / 1.288 / 1.145 |
| MTP | 1.039 [0.979, 1.111] / 1.016 [0.977, 1.052] / 1.096 [1.076, 1.136] | 1.017 [0.991, 1.039] / 1.273 / 1.136 |

Step 4's failing cells (off 1K prefill 0.86, MTP 1K decode 0.955–0.974, MTP 4K decode) are at or above parity; their
CIs are wide (S-rec's off 1K decode 141.6 / 151.3 / 152.4 tok/s by round, its MTP tokens per pass 2.207 / 2.292 /
2.427), so the closing D11 runs them to 6 rounds.

**L1b (kept, `90098580`, `71c7914a` as cherry-picked; both bitwise against the tip on sm_120 and sm_86, 168 bf16 and
84 Q8_0 cases):** the Q8_0 prefill's tiles per arch (sm_120's `_down_x3` at 64 × 64: 1,024 rows 149.1 → 121.8 µs on
the RTX 5090, 238.3 → 219.4 on the 5080; sm_86 keeps its tile), and a Q8_0 up's verify rows unrolled in `_mix_rows`
(exactly T rows at 4 columns and one warp; 4 rows 7.85 → 6.44 µs on the 5090, 10.59 → 8.61 on the 5080, 13.06 → 8.99
on the A5000; the bf16 path keeps its loop). RTX 5090 A/B against `95fc31dd`, 3 rounds
(`qwen4_lever-l1b_rtx-5090/evidence.json`): MTP per pass −2.3% / −2.4% at 1K / 4K (ids identical 24 / 24), MTP
prefill +3.1% / +1.1%, off 4K prefill +1.1%, off 1K prefill noise (0.993, rounds +8.2% to −2.1%), off decode noise;
the 5080's prefill +0.6% (noise) / +0.3%. FN IQ3_S (5090) advances byte-identical; FN IQ2_XS (5080) re-traces
byte-identical.

**Lever HC verify on tensor cores (kept, `21be0ff5` as cherry-picked; `hc.verify=tc` for Qwen4's MTP locks):** under
the option (default `gemv`: every binding and trace as before) a 2–16 token mix's up projection runs on tensor cores
(`_mix_tc`, bf16x3 terms per depth run of 32); `a`, `w` and R stay bitwise the gemv path's, x is within the L0 check
at Qwen4's shapes (1 bf16 ulp), repeat calls bitwise. Folding `_down_sum` in measured slower. `hc_gr_mix` per call,
41 Q8_0 sets graphed, unrolled gemv against tc: RTX 5090 4 tokens 17.33 → 14.04 µs, 16 tokens 42.15 → 21.69, 2 tokens
12.24 → 12.73 (slower on every card, so opt-in per lock); RTX 5080 4 tokens 19.00 → 17.20. RTX 5090 MTP per pass
against L1b, 3 rounds (`qwen4_lever-hc4_rtx-5090/evidence.json`): 0.976 / 0.980 / 0.972 at 1K / 4K / 32K (0.949 /
0.955 / 0.948 against the tip before L1b), off noise; per pass against S-rec 1.049 / 1.062 / 1.027. RTX 5080 MTP per
pass 0.982 (noise) / 0.986 / 0.979. With the option Qwen4's trace moves (`approve`); FN IQ3_S (5090), IQ2_XS (5080)
and GLM (5080, 5090) advance byte-identical. Dropped: the router's launch shape for 4 rows (the original 4.78 µs on
the 5090 is the fastest of six bitwise variants). Not built: the router's q8_1 of x shared with the shared expert
(`std.ffn.Sum` runs on a side stream beside the router: a new cross-unit contract).

**The RTX 3090 stand-in at the tip** (`qwen4_d11-tip_rtx-3090_*.json`; code `95fc31dd`'s, the lock with
`qsa.topk_tail=on`, `moe.stream_tokens=512`, `aux.*=1.0`: `approve`, the trace moved by L1, run-identical ×3; every
3090 that day ran in thermal slowdown at 1,560–1,635 MHz, the table from the least throttled, a first card's verdicts
the same in every cell). §8 settles in 3 rounds; Holon / S-rec worst rounds and Holon / S-gpu pooled:

| Row | Decode 1K / 4K / 32K vs S-rec | vs S-gpu | Prefill 1K / 4K / 32K vs S-rec |
|---|---|---|---|
| off | 0.893 / 0.856 / 0.870, fail | 1.005 / 0.946 / 0.957 | 1.423 / 1.348 / 1.126, pass |
| MTP | 0.914 / 0.885 / 0.929, fail | 1.020 / 1.017 / 1.084 | 1.330 / 1.310 / 1.109, pass |

Off 1K and every MTP decode cell pass S-gpu: the structural no-CPU-experts difference (the coordinator's ruling;
S-rec serves its misses from its CPU pool). Off 4K and 32K decode fail S-gpu too, a real gap, profiled next. Holon's
tokens per pass 2.297 / 2.565 / 2.496 against S-rec's 2.306 / 2.510 / 2.415; hit rates 0.996–0.998; peak 23,836 of
24,576 MiB; swap counters 0. `holon serve <model>` alone: READY in 157 s, the 33,792-token request 8.08 s, MTP 2.436
tokens per pass, the tool call and `json_schema` parse.

**The RTX 5080's closing D11** (`qwen4_d11-final_rtx-5080/`, code `06b3f6d1`, lock 5080-A: `qsa.topk_tail=on`,
`moe.stream_tokens=512`, `aux.*=0.75`, `moe.pipeline=8`; `advance` from the tip lock, trace byte-identical). Every
cell passes §8 against S-rec at 3 rounds (round medians):

| Row | Decode 1K / 4K / 32K | Prefill 1K / 4K / 32K |
|---|---|---|
| off | 1.080–1.092 / 1.032–1.048 / 1.021–1.079 | 0.987–1.003 / 1.278–1.298 / 1.147–1.149 |
| MTP | 1.037–1.093 / 1.034–1.046 / 1.157–1.180 | 1.012–1.030 / 1.262–1.272 / 1.136–1.137 |

Against the other arms (pooled): S-gpu decode 1.21 / 1.12 / 1.14 off, 1.25 / 1.21 / 1.39 MTP; llama.cpp decode
2.16 / 2.14 / 2.34, prefill 4.9 / 9.7 / 9.2; S-setup (Strata's own draft settings, not gated) MTP decode 0.921 /
0.902 / 0.929. MTP per pass Holon / S-rec 0.924 / 0.940 / 0.905 (11.20 / 11.97 / 12.29 ms), tokens per pass 2.29 /
2.39 / 2.47 against 2.28 / 2.38 / 2.33. Hit rates 0.944–0.963 (S-rec 0.902–0.953). Peak 15,354 MiB (S-rec 15,276).
The host's swap counters moved by 7–104 pages per row (host-wide; 587 MiB of swap was in use before the runs).
`ffn.shared_gate=fused` with `hc.verify=tc` (5080-B) was 0.04–0.18% faster per off token and mixed per MTP pass
(+0.33% / −0.70% / +1.63%, no matching ids under offload), so the 5080 lock leaves both off.

**The RTX 5090's closing D11** (`qwen4_d11-final_rtx-5090/`, code `06b3f6d1`, step 4's lock with `qsa.topk_tail=on`,
`ffn.shared_gate=fused`, `hc.verify=tc`: `approve`, run-identical, the trace the HC lever's). §8 at 3 rounds, Holon /
S-rec round medians:

| Row | Decode 1K / 4K / 32K | Prefill 1K / 4K / 32K |
|---|---|---|
| off | 1.038–1.040 / 1.034–1.035 / 1.035–1.036, pass | 1.425–1.445 / 1.299–1.302 / 1.084–1.086, pass |
| MTP | 0.958–0.959 fail / 0.924–0.925 fail / 1.011–1.013 pass | 1.401–1.409 / 1.275–1.282 / 1.056–1.068, pass |

Step 4 had off decode 0.98 / 0.97 / 0.90, 32K prefill 0.88, MTP decode 0.85 / 0.80 / 0.84. The two failing cells are
per pass and acceptance together: per pass Holon / S-rec 1.050 / 1.063 / 1.028 (6.62 / 6.91 / 6.98 against 6.30 /
6.48 / 6.81 ms), tokens per pass 2.23 / 2.50 / 2.36 against 2.29 / 2.56 / 2.43 (the text: before L1 moved it Holon's
were 2.431 / 2.536 / 2.455 on the same requests). Other arms (pooled): S-gpu off decode 1.040 / 1.035 / 1.036;
llama.cpp decode 1.38 / 1.33 / 1.56, prefill 2.39 / 2.00 / 1.81; S-setup MTP decode 0.862 / 0.790 / 0.810. Peak
31,382 MiB (S-rec 26,760: Holon's pools take the memory fraction); swap 0.

**Owner's rulings at stop 4 (2026-12-07):** C2 approved (bitwise, under the core cap, its own A/B line; stop if it
grows into a contract change); 3a (the router's q8_1 of x shared with the shared expert, a minimal contract inside
std) after C2, only if the 5090's MTP 1K / 4K cells still fail; what C2 and 3a leave is a recorded gap with its
per-pass breakdown, as are 3090 cells after their profile and the shared-gate A/B, the S-rec / S-gpu split explicit;
Holon's own process is shown not to swap on the 5080's host.

**Swap on the RTX 5080's host** (`qwen4_swap-check_rtx-5080/evidence.json`; lock 5080-A at `06b3f6d1`, the 32K
cells off and MTP, every process of the bench sampled each second): VmSwap 0 kB in every Holon and Strata process
throughout; the container's `memory.swap.current` 0; the host's `pswpout` unchanged and `pswpin` +1 page (no sampled
process). Holon's engine peaked at 35,179 MiB RSS with 86.6 GiB of the host's memory still available. The D11 rows'
7–104 pages were the host's, not Holon's.

**Step 5, the locks' judge input (D15a as GLM's; `89d02573` as cherry-picked; `qwen4_d15a/evidence.json`):** the sets
`v1-qwen3_5` (24 prompts, 33,396 tokens) and `v1-long` (8, 122,915), both encoding identically under Qwen4's and
FN's tokenizers. References on the RTX PRO 6000, all-resident, `max_seqs` 1 at 32K steps, q8_0 KV, the code's
defaults (`v1-long` recorded twice: bitwise); oracle `plugins/tests/test_qwen4_exp_cpu.py`. Pair (ii), the PRO 6000
against the RTX 5090 both chunked at 512: top-1 91.82% / 86.42%, KL p50 3.76e-3 / 1.85e-2, p99 1.48 / 2.57, ΔPPL
+0.66% / −0.24%; pair (i) (one-shot against chunked) not bitwise, inside them. **Budgets** (committed before any
candidate): top-1 ≥ 87.68% / 77.47%, KL p50 ≤ 1.04e-2 / 4.32e-2, p99 ≤ 2.96 / 5.15, ΔPPL ≤ +2.12% / +2.91%;
false-fail 0.75% / 0.5%. **Bite** (the RTX 5090 at its lock's flags): `gdn_z_heads_untiled` fails (KL p50 412× /
84×), `shexp_gate_off` fails under the fused gate (316× / 60×), a stream-K fixup dropped fails (NaN; top-1 11.4% /
0.45%), the fixup reordered passes, one layer's experts swapped passes (report only). **The class candidates, dry
run:** 5090 91.44% / 86.49%, KL p50 3.77e-3 / 1.89e-2; 5080 91.51% / 86.49%, 3.63e-3 / 1.89e-2; 3090 91.44% / 86.38%,
3.68e-3 / 1.88e-2: all pass. The judge's engine gets no host budget (`--host-memory` given: placement only); on the
5080 one step a set overflowed its loan into device memory (306 / 244 MiB at 1,322 / 4,007 tokens, the prompt
logprobs' share; both completed): the 5080 lock's tune checks it.

**C2 (approved at stop 4, `755c43b8` as cherry-picked; core, `executor.py` only, pure torch):** each page size's
`positions // page` and `% page` once, a group's write index one `torch.add(..., alpha=page, out=)`; the token slots
and the drafts' slot and column staged from the host with the other index arrays; the where / clamp / copy chains
folded; a sub-step's lengths written once. Core prologue kernels per verify pass (1 + 3 sub-steps) 113 → 63; every
written buffer bitwise against the old functions run beside it (tiny Qwen4 + MTP, the length limit included); core
5,342 / 6,000 lines. A/B per pass, 3 rounds (`qwen4_lever-c2_rtx-5090/evidence.json`): RTX 5090 MTP 0.990 / 0.990 /
0.991 (≈ −0.07 ms), off noise; RTX 5080 MTP 0.994 / 0.995 / 0.995; FN IQ2_XS 32K MTP 0.997; ids identical everywhere.
Qwen4 5090, FN IQ3_S 5090 and Qwen3-30B 5080 advance byte-identical. Not done: one gather for the page groups sharing
a page size (separate tables: a state-layout change, ≈ 0.017 ms).

**Two fixes found by the branch's test sweep (`09463b6f`, `1fa0be1e`):** GDN2 (`49d038f3`) added GDNMeta's `sink`
between `rewind` and `n_decode`, and the planner built GDNMeta positionally, so a mixed step (chunk_with_decode > 0,
no drafter) ran whole on its decode rows' plan and every such engine failed its startup's worst-step probe
(test_reserve); the planner now passes them by keyword. Steps that do not mix computed the same before; the six GDN
locks checked (Qwen3.8-27B Q4_K_M 5090 and IQ3_S 5080, the mixed-step ones; FN IQ3_S 5090, FN IQ2_XS 5080, GLM 5090
and 5080) advance byte-identical. The drafter's register now calls `require_c_toolchain` (its glue imports Triton
since `31f26f96`; test_prebuilt's rule). The sweep, plugins and core tests on the branch against main by junit
outcome, found nothing else but one load flake (a 60 s cpu_task wait under four shards; 4 of 4 alone).

**3a, dropped (`aaa0cd69` on its own branch; `qwen4_lever-3a_rtx-5090/evidence.json`):** std.moe hands a deferred
residual the router's prepared q8_1 of x (kernels.ggml_cuda's route handle exposes `input`; std.ffn's SwiGLU parts
take it; no core or std.ops change). Bitwise: 64 greedy ids identical eager and graphed, every A/B pair's ids
identical; quantize_q8_1 launches per step −43 (MTP) / −40 (off). A/B per pass, 3 rounds, 3a / base: RTX 5090 MTP
1.008 / 1.008 / 1.007 (6.459 → 6.522 ms at 1K), off 1.020 / 1.028 / 1.022, prefill 4K 0.993; RTX 5080 MTP 0.997 /
0.996 / 0.996. The shared expert's gate/up now waits for the router's launch, where its own quantize had run hidden
beside it; the router's launch is what writes the q8_1, so no variant keeps both. A 5080-only option is not worth 27
locks for 0.4%.

**The 5090's MTP 1K / 4K cells: a recorded gap (ruling 4 at stop 4).** C2 took ≈ 1% of the pass and 3a lost; the cells
stand at their closing D11 (`06b3f6d1`): decode Holon / S-rec 0.958 / 0.924 (fail against S-rec, the gated arm; the
other arms as in the closing D11 above), per pass 1.050 / 1.063 of S-rec, tokens per pass 2.23 / 2.50 against 2.29 /
2.56. The pass's breakdown is the step-4 profile's (§12 above: HC, glue, q8_1, router); its graphed timeline is kernel
time, not idle (busy 7.01 against 6.28 ms, idle 0.165 against 0.177). Follow-ups: SwiGLU into q8_1, norm + q8_1, QSA's
IndexMeta.prepare_device.

**The RTX 3090's profile and options at the tip** (`qwen4_probe-decode_rtx-3090/evidence.json`, `qwen4_lever-shared-
gate-hc-verify_rtx-3090_2026-12-07.json`; the 3090 tip lock). GPU-bound: idle ≈ 0.1 ms per token at every context. 1K
→ 4K is QSA's dense → sparse switch (136 → 568 µs per token); 4K → 32K is flat. At 4K, against S-gpu, µs per token:
glue +327, router +197, q8_1 +186, shared gate +139, GDN +56, PLE +37; GEMVs with the routed experts −593, HC −60; at
32K QSA −40, so the 32K gap is outside QSA. Options, ABBA ×3, passes per second (both move the ids; each arm self-
consistent): `ffn.shared_gate=fused` off noise at every context, MTP 32K 0.985 (CI [0.978, 0.998], a loss);
`hc.verify=tc` MTP 32K ≈ 0.986, a loss. Neither goes in the 3090 or 4090 lock.

**QSA's top-k tile kept** (`166a891f` as cherry-picked; `kernels.qsa_triton` only): `_topk` selects a row in registers
in the smallest tile that holds it, every selection bitwise. sm_120 bench, 0 mismatches in 56 cases per card, µs: RTX
5080 4K 7.74 → 3.73 (ties 11.65 → 5.29), 16K 8.22 → 5.29, 32K +0.3 (already the full tile); RTX 5090 4K 7.42 → 3.57,
16K 7.91 → 5.05. RTX 3090 per token, ABBA ×3 against the tip (`qwen4_lever-topk-tile_rtx-3090_2026-12-07.json`): off
4K 1.024 (CI [1.008, 1.033]), MTP 4K 1.011 (CI [1.007, 1.028]), 1K and 32K noise, ids identical. FN IQ2_XS (5080), FN
IQ3_S (5090) and GLM (5080, 5090) advance byte-identical.

**The RTX 4090** (`qwen4_d11-tip_rtx-4090_2026-12-07.json`, incomplete): Strata built for sm_89 and Holon's sm_89
modules prebuilt; the 4090's 2.lock `approve` (the trace move L1 made), verify byte-identical. One round on the first
card before it fell off the bus, indicative only (no S-gpu, no verdict): off decode Holon / S-rec 0.977 / 0.929 /
0.918. The partition's other cards were thermally throttled before any work or known bad; the D11 waits for a cool
card (required before the close).

**C1 moved (`f15dd94d`, found by step 5's full suite at `df48f207`: 2 failed, 2,136 passed, 146 skipped, sharded over
8 RTX A5000s):** with the freeze in `Engine.__init__`, a process that built a second engine without closing the first
kept the first's cyclic garbage, its device tensors included, and `test_prefix_cache_on_vs_off_is_bounded_bf16` and
`test_first_lock_for_qwen3_0_6b` ran out of device memory (both pass with the freeze removed). The freeze now runs in
`ipc.serve` after the engine is built and reported ready, the process `holon serve` runs; `close` no longer unfreezes;
D11's Holon arm (`bench/offload_ctx.py`, the engine in process) and `bench/holon_tg.py` freeze after their build the
same way (`0fffd56d` and the close review's fix; the closing D11 at `06b3f6d1` froze in `Engine.__init__`). No
numerics change; the locks are written at this tip.

**Step 5's tree checks at `0fe23a1e` (code `f15dd94d`), RTX A5000 (sm_86):** the full suite `-m ""` sharded over 8
GPUs 2,138 passed, 146 skipped (the skips: other SMs' kernels and the fixtures of §22's other environments, run
separately); with no GPU visible 1,116 passed, 1,108 skipped; `run_all.sh` passes (lock impact warns: 27 locks, the
propagation round). `compute-sanitizer` memcheck, without torch's caching allocator, 0 errors: `test_qsa_kernels.py`
(the top-k tile), `tests.memcheck_triton_fp8` (the shared gate), `tests.memcheck_gdn_kernels`,
`test_hc_mhc_kernels.py` / `test_hc_ple_kernels.py`, `test_expert_io.py`, `test_mtp.py` and `test_gdn_kernels.py` /
`test_gdn_rewind.py` (graph-capture tests left out: capture needs the caching allocator).

**Gates (c) and (e) at the final numerics** (`qwen4_gates-final_rtx-pro-6000/evidence.json`; code `166a891f`, whose
numerics `f15dd94d` keeps; an RTX PRO 6000 Max-Q, on which llama.cpp reproduces steps 2–3 bitwise: its calibration
recordings, per-chunk PPL and `-ub` floors, so the calibrated bars carry over). Two configurations: the defaults
(`kv.format=q8_0`) and the RTX 5090 lock's numerics (plus `ffn.shared_gate=fused`, `hc.verify=tc`,
`qsa.topk_tail=on`). Gate (c), v1-long, Holon (llama.cpp): decode vs prefill KL mean 0.1156 (0.1207) / lock 0.1134,
p50 0.01267 (0.01307) / 0.01275 ≤ 0.01634, pass; chunked vs one-shot KL mean 0.1168 (0.1141) / 0.1183, p50 0.01317
(0.01245) / 0.01362 ≤ 0.01556, pass; the MTP pair KL mean 0.0062 / 0.0094, p99 0.096 / 0.183 (bars 0.02, 0.3), pass.
Gate (e), llama_kld: KL mean 0.0330 / 0.0322 (llama.cpp's own `-ub` floor 0.0296–0.0342), top-1 95.03% / 95.06%, ΔPPL
−1.50% ± 1.10% / −1.27% ± 0.98% (step 2: +0.17%; Holon's PPL 3.214 against llama.cpp's 3.263; the move is two high-KL
chunk clusters, v1-qwen3_5's chunk 7 +0.080 → −0.095 and summary-6k −0.062 → −0.147, the other 11 within ≈ 0.013),
pass. Plants rerun, all fail: `qsa_decode_select_shift` KL mean 0.204 > 0.13; `gdn_z_heads_untiled` 7.50 and
`shexp_gate_off` 3.92.

**§22's other environments at `0fe23a1e`** (`qwen4_proofs/`; every fixture rebuilt to its pinned sha256): FN's golden
`test_fn_oracles` 4 and `test_golden_qwen4exp` 5 passed; `test_qwen4_exp_cpu` with both tiny GGUFs 27 passed, none
skipped; GLM's `test_golden_glm5next` 5, `test_glm_oracles` 2, `test_glm5_next_cpu` 14, and on an RTX A5000
`test_glm5_next_gpu` 9, `test_reserve` 11, `test_glm_deployment_memory` 4 passed (the Q8_0 fixture, the 4-, 8- and
12-block Maya-S slices). `test_qwen4_exp_offload` (FN IQ2_XS, 64 sequences, MTP, an RTX A5000) failed at start: GDN2's
one-launch replay (`49d038f3`) put layers × rows × v-heads on the grid's y, which holds 65,535 programs, and that
deployment's 256-row verify step needs 110,592. **Fixed** (`805100b2` as cherry-picked; `kernels.fla` only): that axis
on the grid's x; bitwise against the old kernel at the 38 shapes it launched, the replay test parametrized past 65,535
(its 4 new cases fail on the old kernel), memcheck 0 errors, the offload test passes. GDN2's other grids, the conv
saves' and the drafter glue's cannot overflow (rows or channel blocks on y).

**The Qwen4 locks** (`tune --new-model --reference` at `0fe23a1e`, each `approve` as a first lock, run-identical over
3 runs, its [judged] table naming both references and budgets; `holon serve unsloth/Qwen4-35B-A3B-GGUF` with no other
flag serves 33,792 tokens, MTP and MTP + xgrammar, swap 0; `qwen4_locks_rtx-5080-rtx-5090/`, the 3090's in its
evidence):

| Class | Options beyond q8_0 KV, MTP k = 3, xgrammar | v1-qwen3_5 top-1 / ΔPPL | v1-long top-1 / ΔPPL | Peak VRAM |
|---|---|---|---|---|
| RTX 5080 (`62a58c39`) | offload; `qsa.topk_tail`, `moe.stream_tokens=512`, aux 0.75, pipeline 8, `moe.loan_fixed_mib=386` | 91.508% / +0.744% | 86.491% / +0.576% | 15,294 of 16,303 MiB |
| RTX 5090 (`62a58c39`) | resident; `qsa.topk_tail`, `ffn.shared_gate=fused`, `hc.verify=tc` | 91.436% / −0.219% | 86.486% / +0.741% | 31,320 of 32,607 MiB |
| RTX 3090 (`68c8eb86`) | offload; `qsa.topk_tail`, `moe.stream_tokens=512`, aux 1.0 | 91.436% / +0.525% | 86.382% / +0.667% | 23,784 of 24,576 MiB |

The RTX 5080's loan: its tune's own L2 check refused the first lock (23 check steps over their activation loan by up
to 366 MiB, the prompt-logprob steps D15a saw); `moe.loan_fixed_mib=386` is the default 20 MiB plus the worst measured
overflow, and the retry overflowed none. The 3090's ran on a 64 GB host (RSS ≤ 35.9 GiB, 21.4 GiB still available;
nothing in the lock forced by it). The RTX 4090's waits for a card.

**The RTX 3090's round at `70d6d467`** (`5e544596`, `252a9804` as cherry-picked; on the desktop every earlier 3090
round used): Qwen3-8B bf16 14 → 15, Qwen3-8B Q4_K_M 15 → 16, Qwen3-30B-A3B Q4_K_M 16 → 17 and Qwen3.8-27B UD-Q4_K_M 17
→ 18 advance byte-identical. Qwen4's 3090 1.lock, tuned on another RTX 3090 desktop (the rounds' was queued), does not
re-trace there: `propagate --verify` at its own code differs. On the rounds' desktop the trace is run-identical ×3
(`cb263e57…` against `20b546bb…`), the plan identical (only the commit and the `kernels.fla` pin change); the first
difference is the first step after a prefill (796 of 986 steps, the tokens of 15 of 64 requests); L2 passes both sets
(v1-qwen3_5 top-1 91.436%, KL p50 3.80e-3, p99 1.83, ΔPPL +0.836%; v1-long 86.535%, 1.86e-2, 2.61, −0.988%). Approved
as the class's 2.lock on that desktop, so later rounds re-trace it. The two desktops share the driver and VBIOS and
differ in CPU, RAM and PCIe generation; the cause is not found. It is the Qwen3.8-27B's open item (README, Known
limitations: traces are run-identical on one machine, not across machines).

**The RTX 5080's and RTX 5090's round at `70d6d467`** (`a561f5cf` as cherry-picked;
`qwen4_locks_rtx-5080-rtx-5090/evidence.json`): all 17 advance byte-identical over 3 runs, no L2. RTX 5080: Qwen3-8B
Q4_K_M 23 → 24, UD-IQ3_XXS 23 → 24, NVFP4 18 → 19, FP8 15 → 16; Qwen3-30B-A3B UD-IQ3_XXS 22 → 23, Q4_K_M offload 15 →
16; Qwen3.8-27B UD-IQ3_S tier 22 → 23; FN IQ2_XS 13 → 14; GLM 9 → 10; Qwen4 1 → 2. RTX 5090: Qwen3-8B bf16 20 → 21,
Q4_K_M 15 → 16; Qwen3-30B-A3B Q4_K_M 16 → 17; Qwen3.8-27B UD-Q4_K_M tier 16 → 17; FN IQ3_S 13 → 14; GLM 9 → 10; Qwen4
1 → 2. L0 on sm_120 (an RTX 5080, the CUDA 13.0.0 image): 927 passed, 6 skipped. `check_locks.py --release` now lists
only the RTX 4090's 8.

**The branch's history rewritten before merge (the coordinator, 2026-12-07):** a cluster name had reached this
document in one commit (the worktrees lacked the untracked `.private-patterns`, so `check_private` there checked the
generic patterns only). Every commit from that one on was re-made with the name removed and re-signed, the final tree
identical; this record names the new SHAs. The locks written in step 5 at the code before the rewrite pin its SHAs
(`f4fcba0c` for the 5080, 5090 and 3090 1.locks, `5b37b671` for their 2.locks and the round), whose trees equal the
new `0fe23a1e` and `70d6d467` but for that line. `check_private` now reads the main checkout's `.private-patterns`
from a worktree, and says so when it finds none (`155af2c3`).

**The RTX 5080's D11 at its shipped lock** (the coordinator's ruling at stop 5: `moe.loan_fixed_mib=386` can move
offload speed; `qwen4_d11-lock2_rtx-5080/evidence.json`, code `0fffd56d` with the harness's freeze, the 2.lock, the
closing D11's desktop, both arms ABBA ×3, S-rec not reused as the harness's hash changed). Every cell passes §8
against S-rec; Holon / S-rec round medians, the closing D11 in brackets: off decode 1.076–1.093 / 1.039–1.051 /
1.016–1.050 (1.080–1.092 / 1.032–1.048 / 1.021–1.079), prefill 0.954–0.961 / 1.190–1.294 / 1.071–1.145 (0.987–1.003 /
1.278–1.298 / 1.147–1.149); MTP decode 1.052–1.064 / 1.038–1.055 / 1.125–1.179, prefill 0.982–0.999 / 1.263–1.264 /
1.135–1.137. The fixed loan costs ≈ 3 points of 1K prefill (still over 0.9); decode is unchanged within noise. MTP per
pass 0.923–0.933 / 0.909–0.946 / 0.911–0.923 of S-rec (11.14 / 11.78 / 12.29 ms), tokens per pass 2.29 / 2.39 / 2.47
against 2.29 / 2.43 / 2.35. Peak 15,322 MiB; swap 0; clocks steady. The README's RTX 5080 column is this run.

**`gc.collect()` before the freeze (the coordinator at stop 5, `784e3734`; panel A confirmed the one-line delta,
`final-A-gc`):** freezing startup's garbage cycles would hold them, and any CUDA tensors in them, for the process's
life, so the collection runs first, in `ipc.serve` and both benches. Every lock's `holon` pin moves again. The RTX
5080's and RTX 5090's round at `784e3734` (`938cc617` as cherry-picked;
`qwen4_locks-gc_rtx-5080-rtx-5090/evidence.json`): all 17 advance byte-identical over 3 runs, no L2, `holon` the only
pin moved; each lock one past the `70d6d467` round's, Qwen4 2 → 3 on both classes.

**The RTX 4090 at `784e3734`** (`qwen4_locks24_rtx-4090_2026-12-07.json`,
`qwen4_d11-784e3734_rtx-4090_2026-12-07.table.json`; the card steady, 445.7–446.1 tok/s on every clock screen, no
slowdown, swap counters 0). The class's 8 locks advance byte-identical over 3 runs, no L2 (`a2babb64`): Qwen3-8B bf16 26
→ 27, Q4_K_M 15 → 16, NVFP4 18 → 19, FP8 15 → 16; Qwen3-30B-A3B Q4_K_M 23 → 24, NVFP4 19 → 20, MXFP4_MOE 18 → 19;
Qwen3.8-27B UD-Q4_K_M 21 → 22. Qwen4's 1.lock (`d382c593`): tuned from the RTX 3090's 2.lock (the class nearest;
`--new-model` refuses once the model has a lock), the plan the 3090's but for the class, the commit and the `holon` pin;
`approve`, run-identical ×3 (trace `52bd4323`), L2 in the reference form passes both sets (v1-qwen3_5 top-1 91.433%, KL
p50 3.69e-3, p99 1.72, ΔPPL +0.137%; v1-long 86.571%, 1.85e-2, 2.62, −0.653%). Its [deploy] commit is `a2babb64` (the
tune ran after the round's commit; the code is `784e3734`'s), kept in this branch's history. `holon serve` with no flag
picks the lock: READY in 68 s, the 33,792-token request 3.94 s, MTP 2.391 tokens per pass, the tool call and
`json_schema` parse; peak 22,238 of 23,028 MiB, RSS ≤ 35.94 GiB. L0 on sm_89: 930 passed, 14 skipped;
`test_prebuilt_modules_load_without_compiling` failed once (ninja's stored mtime 4 ns off on a network filesystem, so it
rebuilt) and passed on both reruns. D11, ABBA ×3, Holon's arm the 1.lock's deployment (the levers' 2.lock: engine,
recipe, all 265 sites and the trace identical), Holon / S-rec round medians: off decode 0.989–0.997 / 0.958–0.965 /
0.932–0.938, prefill 1.269–1.280 / 1.395–1.398 / 1.208–1.236; MTP decode 0.929–0.974 / 0.999–1.027 / 0.908–0.963,
prefill 1.027–1.051 / 1.484–1.553 / 1.372–1.387. Every prefill cell passes; decode fails at off 4K / 32K and MTP 1K /
32K, none under the kill line. Against S-gpu every cell passes (decode 1.076 / 1.028 / 1.001 off, 1.042 / 1.097 / 1.131
MTP, pooled): the 24 GB ruling's structural difference (S-rec computes some expert misses on its CPU). Tokens per pass
2.23 / 2.57 / 2.39 against S-rec's 2.37 / 2.44 / 2.43.

**The RTX 3090 at `d382c593`** (the round's desktop pinned to the one whose round approved Qwen4's 2.lock): the
class's 5 locks advance byte-identical over 3 runs, no L2 (`2edb4b0d`): Qwen3-8B bf16 15 → 16, Q4_K_M 16 → 17;
Qwen3-30B-A3B Q4_K_M 17 → 18; Qwen3.8-27B UD-Q4_K_M 18 → 19; Qwen4 2 → 3 (trace `cb263e57` kept). With it
`check_locks.py --release` passes: every class's locks pin this branch's final code.
