# v1 — Qwen4-35B-A3B on Holon, compared with Strata

Status: **rev 1 (2026-12-06), for the panel's first round.**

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
merged-tensor layouts checked numerically against the BF16 checkpoint `Qwen/Qwen4-35B-A3B` @ `849378c8`, and Strata's
build, preparation and launch paths read from source.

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
| F2 | GDN `ssm_beta_alpha` [2048 → 64] replaces `ssm_beta` + `ssm_alpha` | rows **beta then alpha** (LCm `qwen4exp.cpp:1122-1134`) |
| F3 | `hc_{attn,ffn}_down_inject` [8192 → 260] replaces `hc_*_down` + `hc_*_inject`, every layer and the MTP block | rows down 0–255, inject 256–259 (LCm `qwen4exp.cpp:381-389`) |
| F4 | HC weights quantized: `hc_*_down_inject`, `output_hc_down` Q8_0; `hc_*_up`, `output_hc_up` Q8_0 (Q6_K in UD-IQ3_S / UD-IQ2_M) | FN's were BF16 |
| F5 | PLE table rows padded to 512 | FN's recipe pads to 128 (`recipe.py:86, 149`) |
| F6 | MTP in-file: `blk.40.*` (QSA + MoE + shared expert + HC, the trunk's names) and `nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}`; embedding and lm_head are the trunk's | `eh_proj` [4096 → 2048] merged on the **input** columns: [fc_embedding ‖ fc_hidden]; every norm stored as w + 1 (Strata's pack stored w) |
| F7 | `tokenizer.ggml.pre` = `qwen4`: the `qwen35` split regex, **no** normalizer, BPE `ignore_merges` (LCm `llama-vocab.cpp`; HF `tokenizer-compat/tokenizer.json`) | tokens and merges identical to FN's |
| F8 | `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` are CONTROL tokens | FN's: USER_DEFINED |
| F9 | chat template: efforts {xhigh, high (default), low, off}; a system line "Reasoning effort is set to …"; generation prompt `<think>` with no newline | FN's: {xhigh, medium, low} |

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
| `MTP/mtp-…-Q8_0.gguf` | 2.01 | the same block in Q8_0, plus its own Q8_0 `token_embd` and `output` |

Smaller quants for the 16 GB card (shard 1 / per expert per layer): UD-Q3_K_XL 19.36 GB / 1.576 MB, UD-IQ3_S
18.29 / 1.516, UD-IQ2_M 15.09 / 1.217. None fits 16 GB without offload. Every type in these files is in
`kernels.ggml_cuda`'s `TYPES` (`plugin.py:112-114`).

## 1. Goal and acceptance

**Goal.** `holon serve unsloth/Qwen4-35B-A3B-GGUF` serves the model text-only with its MTP head, from the published
files and nothing else, with auto defaults on each card class; at least as fast as Strata wherever we can make it so.

1. **Model** (`models.qwen4_exp`, generalized, not forked): the published files load as they are (no conversion
   step); the in-file MTP head drafts by default; the unsloth Q8_0 sidecar loads through the same rules
   (`mtp.path`), so the matched arm can use it.
2. **Accuracy, by the owner's method** (no fp32, no full-model CPU run):
   - (a) The tiny model on the CPU, converted by LCm (merged tensors, the in-file MTP block), against FN's committed
     HF fixtures: logits ≤ 1e-4 with top-1 identical, QSA token sets identical, PLE rows bitwise, a prefix hit bitwise
     equal to recomputing, the GGUF MTP head ≤ 1e-4 against the SGLang pooled reference.
   - (b) The tokenizer: Holon's GGUF tokenizer encodes `judge/prompts` (every set) to the same ids as HF's
     `tokenizer-compat/tokenizer.json` @ `849378c8`.
   - (c) GPU self-consistency (`judge/consistency.py`) on UD-Q4_K_XL: decode vs prefill and chunked vs one-shot,
     KL mean ≤ 0.13 and p50 ≤ 0.007; MTP vs plain KL mean ≤ 0.02 and p99 ≤ 0.3 over ≥ 100 agreeing positions (FN's
     bars, unchanged); the plant `qsa_decode_select_shift` fails it.
   - (d) The 72 hard items (`judge/tasks/fn_tasks.jsonl`), Holon and llama.cpp (LCm, CUDA, the same file) greedy,
     thinking on (the template's default, `high`), 8,192 new tokens at most: Holon within 5 items of llama.cpp, and
     no Holon answer degenerate where llama.cpp's is not (FN's bar); the answers and an 8-item sample dump saved.
   - (e) Reported: perplexity of `v1-long` and `v1-qwen3_5` text against `llama-perplexity` on the same file and card
     (predicted |ΔPPL| ≤ 2%: the engines differ in activation quantization and HC precision, D3).
3. **Exact.** Every lock run-identical ×3 (snapshot); on the RTX PRO 6000, the offload store at a capped fit with
   MTP experts in the store is byte-identical to all-resident (FN acceptance 4's check); the PLE table RAM vs SSD
   byte-identical.
4. **Kernels.** L0 of every kernel at the new shapes (QSA 16 heads / G 8, GDN HV 32, HC 2048 × 256, PLE 128,
   ggml MoE E 256 top-8 I 512 in Q4_K / Q5_K / Q6_K) on sm_86, sm_89 and sm_120, `compute-sanitizer` memcheck clean.
5. **Speed vs Strata** (D11 here, §8): decode ≥ 1.0× and prefill ≥ 0.9× of Strata's recommended arm (S-rec) at 1K,
   4K and 32K, drafting off and MTP matched, on the RTX 5080, RTX 4090 and RTX 5090 (the RTX 3090 reported if a
   desktop is free). Below 0.8× is plan §9's kill line (rework before features). Every cell below 1.0× gets §9's
   closure loop; each lever kept or reverted is reported with its numbers.
6. **Memory.** Every lock serves 33,792 tokens (D11's 32K row) at auto defaults: no hand-set memory flag, no swap,
   no CPU expert compute; on a host short of RAM, the PLE table from the SSD (FN's spill, `deploy.py`).
7. **Locks** `rtx-5080`, `rtx-4090`, `rtx-5090` (and `rtx-3090` if a desktop is free), `tune --new-model`, each
   approved on a passing verdict; every existing lock propagated once at the close with byte-identical traces, and
   `scripts/ci/check_locks.py --release` passing.
8. **Core:** no change (§3). Std and plugins only.

**Non-goals.** The vision tower (`mmproj-*.gguf`, a follow-up: its own encoder and the `ple_embd_token` image
placeholder, LCm `qwen4exp.cpp:116-120`); the engram swap (`--ple`-style table from another file: works today by
naming the file, not a feature here); DFlash2 for Qwen4 (RadixArk's pack; Strata cannot run it either, St
`docs/QWEN4_35B.md` §13); Strata's suffix drafter in Holon; multi-GPU; concurrency beyond the locks' `max_seqs`.

## 2. Decisions

**D1 — Generalize `models.qwen4_exp`; no new model plugin.** One recipe serves both files: the format deltas are
chosen by which tensor names the file has. The recipe sees only GGUF keys, not tensor names, so the choice is made by
a key that differs: `nextn_predict_layers` is present only in files written by a converter with the merges (LCm
`2280f0fd1` onwards writes both). Rejected: a key-free probe (a recipe cannot see tensors) and a fork
`models.qwen4` (duplicates 700 lines for four layouts). **Open for the panel:** whether a converter can write
`nextn_predict_layers` 0 with merged tensors (FP8 or pre-quantized checkpoints skip the merge, LCm `qwen.py:526-528`);
if it can, the rule becomes "both forms declared, the unit adopts whichever is loaded" (D2's alternative).

**D2 — The merged tensors are adopted whole by the units, which split their outputs** (F1–F3, F6). `WeightRule` maps
one tensor to one target (`core/holon/core/build.py:327-337`) and transforms refuse quantized tensors (`:343-344`), so
a split at load would be new core API; the units already run these projections merged (`gdn/units.py:228-252`,
`gqa/units.py:229-232`, `ops/units.py:254-279`), so adopting the merged form is the smaller seam:
- `std.mixers.gdn@1(fused_in=True)`: one `in_proj_qkvz` linear (`out` = channels + HV·DV), split [channels | HV·DV];
  one `in_proj_ba` (b's rows then a's), split [HV | HV]. `merge_ab` stays for FN's split files. On the CPU the
  fused linears run as they are (a model-only or tiny build; their row-count invariance is what acceptance 2(a)'s
  prefix-hit check tests — **open for the panel:** `gdn/units.py:174-176` keeps `merge_ab` off on the CPU because a
  CPU BLAS's bits for the merged shape depend on the call's rows; if that holds for `in_proj_qkvz`, the CPU path
  splits the fused weight once at `finalize_weights` with a `Linear.split` (rows, the inverse of `merge`; ggml rows
  are independent block runs) and runs as today).
- `std.hyper` (`_HC`): a `down_inject` parameter [rank + n, n·H] when the recipe says so (`merged=True`), passed to
  `hc_gr_mix@1` as two contiguous row views (the kernel reads them as one `nout = rank + n` output already,
  `hc_triton/kernel.py:316-343`); and `adopt_weights` (D3).
- `std.spec.mtp_hc_head@1(fused_fc=True)`: one `eh_proj` Linear(2H → H) over `cat(enorm(e) per stream, hnorm(R)_s)`
  as [T·n, 2H] (LCm `a105b192`'s form). The split form (`fc_embedding`, `fc_hidden`) stays for Strata's packs.
  Column-slicing a quantized `eh_proj` would need per-row byte surgery in a layout; one matmul over T·n rows costs a
  draft step ≈ nothing (T ≤ 4).

**D3 — Quantized HC weights are dequantized at load into the model dtype (bf16), a recorded rounding** (F4).
`_HC.adopt_weights` dequantizes with the vendored gguf-py (the GGUF oracle), as GLM's `DSAMLA.adopt_weights` does
(`qsa/units.py:306-320`). A Q8_0 value (fp16 d × int8) is exact in f32 but rounds in bf16 (≤ 2⁻⁹ relative, below
Q8_0's own step); Strata makes the same rounding by default (`iq_pack.py --compat-bf16`, `STRATA_HC_Q8` off: St
`iq_pack.py:35-38, 66-90`, `native_dense.cpp:48-99`). VRAM: 0.68 GB bf16 against 0.36 GB Q8_0. Keeping f32 (exact)
would cost 1.36 GB on a 16 GB card. Reading Q8_0 in the HC kernels (exact, half the bytes) is lever L1 (§9).

**D4 — PLE rows pad to 512** (F5): `PAD = 512` gives Qwen4's 160,003,584 and FN's 320,001,536 alike (FN's Σ
320,001,446 rounds to the same row count at 128 and 512). The pad is in no GGUF key and a recipe sees no tensor
shapes; llama.cpp takes any row count ≥ max(offset + size) (LCm `qwen4exp.cpp:202-214`). **Open for the panel:**
`std.tiered.rows@1` accepting `rows ≥ vocab` instead (a std change that also covers `token_embd`'s users).

**D5 — The MTP head is the file's own `blk.40` by default** (F6): `draft_head` maps `blk.40.*` and `nextn.*` under
`root="blk.40."` with `skip` for the trunk, the trunk's rule names reused (`fused_index_qk` and `fused_gate_up` off:
GGUF splits both), `qwen4_exp.minus_one` on every norm. No pack, no download, no `[sources]` entry: every quant
carries its head (ease of use). The unsloth sidecar is the same rules on another file (`mtp.path`). Strata's pack
format stays supported for FN.

**D6 — Tokenizer** (F7, F8): `_PRE["qwen4"] = (None, <qwen35 regex>, True)`; acceptance 2(b) checks it against
HF's. The bundle decodes keeping the template's reasoning and tool tags: `qwen4_exp`'s bundle names the six tags of F8
and decodes with them kept (the reasoning and tool parsers are text-based, `frontends/http/formats.py:17-18, 39-75`);
other CONTROL tokens stay skipped. Policy in the model plugin, none in std or core.

**D7 — Chat template** (F9): the GGUF's own template through the bundle, as FN's. The effort probe reads {xhigh, high,
low, off} off it (`frontends/http/pipeline.py:48-95`); `reasoning_effort` "off" and `enable_thinking` false both reach
it. A client test renders each effort and a tool-call round trip (the tool format probe should give `qwen_xml@2`).

**D8 — Files and quants.** UD-Q4_K_XL (unsloth's recommendation) for every lock. The RTX 5080's lock may take a
smaller quant only by step 0's measurement, under a rule fixed now: a quant replaces UD-Q4_K_XL on the 5080 if
Holon's decode at 4K is ≥ 15% faster **and** its 72-item score is within 3 items of UD-Q4_K_XL's; candidates
UD-Q3_K_XL and UD-IQ3_S. The Strata comparison always includes UD-Q4_K_XL on every card, plus the 5080's chosen quant
if it differs.

**D9 — Offload as FN's** (`lfu`, the profile from `route_dump` on held-out prompts, F7 lending, the PLE table in
pinned RAM with the SSD spill, MTP experts in the store, misses over PCIe, no CPU expert compute). The RTX 5090 lock
is all-resident if tune measures it (21.4 + 0.6 GB of experts fit, §6); the 24 GB cards offload ≈ 15–20%; the 5080
≈ 50%.

**D10 — Accuracy reference is llama.cpp (LCm), not Strata.** Strata's pack is not the file's math by default
(`--compat-bf16` rounds the routers and SSM gates, St `iq_pack.py:66-90`) and its defaults compute misses on the CPU
(§8); llama.cpp reads the file as written and is the published reference implementation. Gate (d) adds a `llama`
engine to `judge/tasks/run.py` (`llama-server`'s `/completion` with prompt ids, `n_predict`, greedy, stop ids).

## 3. Core seams

None. Every change is in std (`std.mixers.gdn`, `std.hyper`, `std.spec.mtp_head`, `std.weights.gguf`'s tokenizer),
in `models.qwen4_exp`, in the judge and the benches. The seams D2–D6 use exist: `adopt_weights` (design §5.5),
`finalize_weights`, `Linear.merge`, `ctx.unit`, the bundle.

| Seam | Today → change | Generality |
|---|---|---|
| `std.mixers.gdn@1` | separate q/k/v, z, a, b linears; `merge_ab` merges a, b → adds `fused_in` (a parameter: the checkpoint's fused form) | no model name; a layout choice like `fused_index_qk` (`qsa/units.py:107`), `fused_gate_up` (`moe/units.py:291`) |
| `std.hyper` `_HC` | dense bf16 `down`, `inject`, `up` → `merged` parameter; `adopt_weights` for ggml blocks | the GLM precedent |
| `std.spec.mtp_hc_head@1` | `fc_embedding` + `fc_hidden` → `fused_fc` | — |
| `std.weights.gguf` tokenizer | `_PRE` lacks `qwen4` → one entry | llama.cpp's own pre-tokenizer table |
| `models.qwen4_exp` | FN's names, PAD 128, Strata's pack → both layouts by D1's key, PAD 512, the in-file head, the bundle's kept tags | model plugin |

## 4. Numerics and judge (thresholds and predicted verdicts, fixed now)

| Check | Threshold | Predicted |
|---|---|---|
| 2(a) tiny model, LCm-converted (merged, in-file MTP): logits chunked and one-shot vs FN's fixtures | max \|Δ\| ≤ 1e-4, top-1 identical | pass (same HF model, same math; only the file layout differs) |
| 2(a) QSA token sets; PLE rows; prefix hit vs recompute | identical; bitwise; bitwise | pass |
| 2(a) GGUF MTP head (`fused_fc`, in-file) vs SG pooled reference | ≤ 1e-4 | pass |
| 2(a) the existing LCo tiny file and Strata pack | unchanged | pass (the split path stays) |
| plant `gdn_ba_swapped` (the fused split takes a's rows first) | the LCm tiny test fails | fail |
| 2(b) tokenizer ids vs HF tokenizer-compat, all `judge/prompts` | identical | pass; a failure is most likely `ignore_merges` or the missing NFC |
| `_HC.adopt_weights` unit test: Q8_0 and Q6_K blocks vs gguf-py's dequantize | bitwise after the cast | pass |
| 2(c) decode vs prefill; chunked vs one-shot (UD-Q4_K_XL, the RTX PRO 6000, bf16) | KL mean ≤ 0.13, p50 ≤ 0.007 | pass: FN measured 0.024 / 0.0018 |
| 2(c) MTP vs plain | KL mean ≤ 0.02, p99 ≤ 0.3, ≥ 100 positions | pass |
| 2(c) plant `qsa_decode_select_shift` | fails 2(c) | fail |
| 2(d) 72 items vs llama.cpp | within 5; no Holon-only degenerate | pass |
| 2(e) ΔPPL vs `llama-perplexity` | reported | \|ΔPPL\| ≤ 2% |
| 3 snapshot ×3 per lock; offload vs all-resident; PLE RAM vs SSD | identical | pass (FN's mechanisms, new shapes) |
| 4 L0, 3 SMs, memcheck | the oracles' budgets | pass |
| MTP acceptance, 3 drafts, chat and agent prompts (`bench/run.py --corpus`) | reported | ≥ 2.0 tokens per pass (Strata reports 40% draft acceptance at 4 drafts on V100 and 72% on a community 5090, St `docs/QWEN4_35B.md:192`) |

## 5. Memory fit (est.; tune measures)

FN's rule: budget = 0.9 × (visible − context − weights) − step peak − staging; the expert cache is the budget less KV
and state.
- **Weights resident** (not experts): the rest 2.72 GB, less `token_embd` 0.29 GB on the host (FN's `rows.place`),
  plus the HC weights' bf16 growth 0.32 GB (D3) = **2.75 GB**; the MTP block's dense part 0.04 GB.
- **KV** (10 QSA layers, 2 × 256 per token per layer): 20,480 B per token bf16, 0.69 GB at 33,792; q8_0 ≈ 0.36 GB.
  Plus the MTP layer's (one more layer).
- **GDN state:** 30 layers × (conv 8192 × 3 × 2 B + 32 × 128 × 128 × 4 B) ≈ 63 MB per slot; PLE 3 × 9 × 8192 × 4 B
  per slot. Small.
- **Step peak:** FN's ≈ 200 KB per token at H 2560 scales to ≈ 160 KB at 2048 (est.): 0.65 GB at 4K steps.

| Card (visible, est.) | Budget for experts | Share of 21.95 GB (trunk + MTP) | Deployment |
|---|---|---|---|
| RTX 5080 (16.6 GB) | ≈ 0.9 × (16.6 − 0.9 − 2.8) − 0.7 KV − 0.65 − 0.2 ≈ 10.0 GB | ≈ 45% | offload, 4K steps |
| RTX 4090 / 3090 (25.2 GB) | ≈ 17.8 GB | ≈ 80% | offload |
| RTX 5090 (33.9 GB) | ≈ 25.4 GB | 100% | all-resident (≈ 3 GB spare: 8K steps) |

Strata's own fit puts ≈ 5,800 of 10,240 experts on a 5080 and ≈ 8,056 on a 24 GB card with MTP (St
`qwen4_fit.py:184-187`; a community 3090 run), the same proportions.

**Host RAM (pinned):** the PLE table 11.5 GB + the experts' host copy 21.95 GB ≈ 33.5 GB; the 3090 desktops have
64 GB, the others 128 GB. The SSD spill (FN's `deploy.spill`) covers a smaller host.

## 6. Step 0 — measure before freezing

| # | Measure | Decides |
|---|---|---|
| N0 | Strata `209be8e61` built (`-DSTRATA_GEOMETRY=q4_lite`, sm_120 / 89 / 86, ggml vendored); its preparation (`qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`, the uniform profile, the MTP runtimes: in-file `qwen4_mtp_rt.py --experts native` and setup's BF16 route), each file's sha256 and command recorded; `bench/offload_ctx.py`'s Strata worker given an explicit PLE path and `--native-dense-gguf`, a `qwen4` corpus (D11's text in the GGUF's tokenizer); llama.cpp `db7654fe6` built | §8 runnable |
| N1 | Strata's arms (§8) on the RTX 5080 and RTX 5090, 1K / 4K / 32K, drafting off and matched; `STRATA_DECODE_TIMING=1` once per arm (CPU experts 0 in S-gpu, its share in S-rec); llama.cpp's reported row | the denominators; whether the in-file head runs in Strata (else the matched arm uses the unsloth sidecar for both engines) |
| N2 | Holon's first numbers on the same cards once step 2 runs, with a per-component profile (§9) | the predicted rows; every cell predicted < 1.0 enters §9 at once |
| N3 | D8's quant probe on the 5080 (Holon decode and prefill, the 72 items) | the 5080 lock's file |

## 7. Steps

| Step | Work | Checks | Days |
|---|---|---|---|
| 0 | N0, N1 (cluster desktops; one heavy job at a time) | evidence; denominators | 2 |
| 1 | D2–D6 in std and the plugin; the LCm tiny file (`qwen4exp_files.py` with `--llama <LCm>`: merged, in-file MTP; its sha256 pinned beside LCo's); tokenizer check; unit tests | acceptance 2(a), 2(b) on the CPU; FN's CPU tests unchanged; affected tests only | 3 |
| 2 | First output on the RTX PRO 6000 (all-resident, PLE in RAM) and an A5000 (offload); L0 at the new shapes, 3 SMs, memcheck; gate (c), (e), then (d) vs llama.cpp | acceptance 2(c)–(e), 4; **stop 3: first correct output** | 3 |
| 3 | Deployments: profile (`route_dump`), the 5080 / 4090 / 5090 fits, MTP experts in the store, exactness (acceptance 3), N3 | acceptance 3, 6 | 2 |
| 4 | D11 on the 5080, 4090 and 5090 (3090 if free); §9's closure loop per losing cell | acceptance 5; **stop 4: the speed table** | 4+ |
| 5 | Locks (`tune --new-model`) per class; propagation of every existing lock (byte-identical expected: D1–D6 leave FN's and every other model's math untouched); full suite (GPU-sharded, and once with no GPU visible); `run_all.sh`; `check_locks.py --release`; the panel's code review; plan §10, README | acceptance 7, 8; **stop 5: ready for the A/B/C review** | 3 |

## 8. D11 — the comparison protocol (FN's D11, updated for Strata 0.1.75)

**Harness:** `bench/offload_ctx.py` (FN's Strata backend: the raw-id `--serve` protocol, client timing; Holon in
process). Prefill tok/s = C / (first token − send); decode tok/s = (n − 1) / (last − first), n = 256, greedy,
ignore-EOS (`--eos-ids 999999`); raw-id spans of D11's corpus tokenized with Qwen4's tokenizer, so thinking does not
arise; 3 spans per context; every request reuses 0 tokens (`--prompt-cache 0`, Holon's prefix cache off). Both
engines read the same shard 1 and shard 2.

**Strata's arms** (St at `209be8e61`; Strata reads the merged tensors only through its trunk view, so its
preparation is part of its setup, not ours):
- **S-rec (gated):** setup's recommended command for the card (St `qwen4_family.py:923-942`): `--expert-cache auto
  --prefill 4096 --vram-reserve-mib 512 --kv int8`, its per-card engine defaults as they apply at start
  (`nv_defaults.cpp:234-246`: on the 24 GB and 32 GB cards `STRATA_VERIFY_DEVICE_HITS=1`, misses on its CPU pool; on
  the 5080 the PCIe / CPU share probe and `STRATA_ADAPT_FETCH=2`), `--max-context 33792`.
  - Drafting off: `--spec 2 --suffix-draft 0` (no `--mtp`).
  - MTP matched: `--mtp <rt> --spec 4 --spec-min-p 0 --suffix-draft 0`, `STRATA_MTP_FULL_HEAD=1` (3 drafts, the
    full vocabulary, pooled hnorm), against Holon's lock (3 drafts). Both engines draft from the same head: the
    in-file `blk.40` (Strata's `qwen4_mtp_rt.py`), or, if N1 finds Strata cannot load it, the unsloth Q8_0 sidecar
    for both (Holon `mtp.path`).
- **S-gpu (reported):** S-rec plus `--pcie-frac 1`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_ADAPT_FETCH=0`: no CPU
  expert compute (Holon's rule), checked by `STRATA_DECODE_TIMING`'s "CPU experts 0".
- **S-setup (reported):** setup's own full command where it differs: MTP K = 3 with `--spec-min-p 0.5` from its BF16
  route, the suffix drafter, int8 KV; against Holon's lock with MTP.

Strata's recommended setup is the denominator because it is what its users run; its CPU pool is its design, which
Holon does not copy (the owner's rule), so S-gpu isolates that difference.

**Holon:** its lock for the card (`holon serve`'s values, `--auto`), MTP rows with the lock's drafter, the rest with
no drafter.

**Statistics** (the owner's test economy, 2026-10-21): ABBA, 3 rounds (6 if a cell is within 3% of its bar), clocks
screened before and after (`bench/clock_check.py`); each (round, span) pair one Holon / Strata ratio; the cell is the
median with a 95% bootstrap CI; pass if the CI's lower bound ≥ bar − 0.02, fail if its upper bound < bar, otherwise
escalate. Cells: 3 cards × 2 drafting modes × 3 contexts × 2 metrics = 36 gated against S-rec; S-gpu, S-setup and
llama.cpp reported (3 rounds, one arm each). Each cell also reports the expert hit rate both ways (Strata's own rate
leaves out PCIe misses, `offload_ctx.py:277-283`), its first-32-token hit rate, accepted tokens per pass, and peak VRAM.

**Predicted** (est.; N1 and N2 replace them): bytes read per decode token ≈ 3.4 GB all-resident (experts 0.67, shared
experts 0.13, GDN and QSA projections 1.36, HC 0.68 bf16, `output` 0.42, routers 0.08). RTX 5090: ≈ 230–280 tok/s
plain; Strata's internal table has 248 plain and 344 with MTP (St `qwen4_fit.py:639-641`, quant unstated). RTX 5080:
≈ 50% of the experts cached at ≈ 80% hits leaves ≈ 64 misses × 2.1 MB ≈ 134 MB per token over PCIe (≈ 2.7 ms) atop
≈ 3.7 ms of compute: ≈ 150 tok/s plain against Strata's internal 134. Prefill, from FN's ratios (1.0–1.2): ≥ 0.9×.
The 24 GB cards are the least predictable row: Strata serves every miss there from its CPU pool.

## 9. Closing the gap where Holon is slower (the owner, 2026-12-06)

For every gated cell below 1.0× (and every cell below S-gpu):
1. **Profile the loss**: nsys per decode step and per prefill chunk with `overlap=False` (FN's method), split into
   kernels by component (GDN, QSA, HC, MoE hits, misses' copies, PLE gather, lm_head), syncs, host gaps and PCIe
   traffic; beside Strata's `STRATA_DECODE_TIMING=1` and phase timers for the same request (St `prefill.cpp`
   timers, its per-window CPU / VRAM / PCIe split). The profile goes in this doc (§12) with the evidence record.
2. **Rank the levers** by expected gain (the component's share × the reachable fraction) against complexity, each
   with the Strata mechanism it follows where one exists. The initial list, to be re-ranked by the profile:

   | # | Lever | Strata's mechanism | Where it should show |
   |---|---|---|---|
   | L1 | HC weights read as Q8_0 in `hc_triton` (D3's bf16 copy → the file's bytes, exact) | `STRATA_HC_Q8` (`native_dense.cpp:48-99`) | decode, all cards: −0.32 GB per token (≈ 10% of the bytes) |
   | L2 | q8_0 KV in the lock (int8-class, 8-bit) | `--kv int8`, its default; faster 32K prefill (3,604 vs 2,841 tok/s, St `QWEN4_35B.md:89`) | 32K prefill; the 5080's cache (+0.33 GB) |
   | L3 | expert cache policy and profile: `lfu` vs a profile-pinned static share, the profile's source | `--expert-cache auto` over a uniform profile (St `qwen4_neutral_profile.py`) | 5080 and 24 GB decode hit rate |
   | L4 | the PLE gather: pinned-RAM rows (one row of 72 B per head and token) vs a VRAM row cache | `--ple-io ram|direct` (St `ple_residency.hpp:25-38`) | prefill at 4K / 32K |
   | L5 | prefill lending and step size per card (FN's `max_step_tokens`, `moe.ring_lend`) | its prefill borrow (`pf_borrow`) and `--prefill 4096` | 5080 prefill |
   | L6 | the fused 256 × 8 router and one-row verify | `STRATA_Q4_OPT` (`native_router.cu:208-215`, `verify.cpp:47`) | decode launches |
   | L7 | ggml mmq pass proofs for Q5_K / Q6_K on sm_86 / sm_89 (`PASS_PROVEN`, `ggml_cuda/plugin.py:101-105`) | — | 4090 / 3090 prefill |
   | L8 | the MTP draft count (3 vs 2 vs 4) per card | K = 3 (`qwen4_fit.py:639-644`) | MTP decode |
   | L9 | lookup (n-gram) drafting beside MTP | the suffix drafter (`--suffix-draft`) | S-setup row only; Holon has `drafters.ngram` |
   | L10 | the GDN prefill tile for HV 32 | `prefill/kernels.cu:1367` | prefill |

3. **One lever at a time**: a frozen worktree per arm, ABBA 3 rounds on the losing cells and a guard cell on
   another card, logged numbers; kept if it wins beyond noise (the CI excludes 0) and keeps the locks exact, otherwise
   reverted (as GLM's D8 series). Kept levers propagate with the close's single round. Rules unchanged: no CPU expert
   compute, no model-specific policy in core, exact locks, simple code; a lever that changes a shared kernel runs
   FN's 32K decode check (skill §4a).

## 10. Risks

- **R1 — the 24 GB cards.** Strata serves every miss from its CPU pool there; Holon fetches over PCIe. At ≈ 80%
  cached both see few misses, but if S-rec wins on decode, S-gpu tells whether the CPU pool is the reason (a
  structural difference, reported) or something §9 can close.
- **R2 — D1's key** may not separate every converter's output (§2 D1, open).
- **R3 — CPU bits of fused linears** in the tiny prefix-hit test (D2, open).
- **R4 — tokenizer.** `ignore_merges` and the missing NFC change ids on rare text; 2(b) runs on every prompt set.
- **R5 — Strata's in-file MTP path is unverified** (`qwen4_mtp_rt.py --experts native` with Q5_K experts); the
  sidecar is the fallback for both engines.
- **R6 — propagation.** D6's tokenizer entry is in `std.weights.gguf`, so every GGUF lock's `src` moves: a full
  round on four classes. Its traces should be byte-identical (no lock's tokenizer or math changes); a moved trace is
  stop 2.
- **R7 — disk.** ≈ 646 GB free on the shared volume (not 960). This milestone needs ≈ 36 GB (UD-Q4_K_XL), ≈ 2 GB
  (sidecar), ≈ 27 GB of Strata's prepared files, ≈ 20–31 GB per probed quant (N3): ≈ 115 GB.
- **R8 — Strata moves fast.** Pinned at `209be8e61`, re-checked at the close.

**Deferred:** vision (its own milestone: the `qwen3vl_merger` tower, image placeholders in PLE); K4-style KV
streaming (not needed at 32K: the KV is 0.7 GB); a Holon port of Strata's suffix drafter; DFlash2 for Qwen4.

## 11. Review log

(rev 1: none yet.)

## 12. Build and speed record

(empty until step 0.)
