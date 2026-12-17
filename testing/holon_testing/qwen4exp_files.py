"""The tiny Qwen3.8-Flash-Next (`qwen4_exp`) for CPU tests (docs/dev/v1-flash-next.md D2, §6.1): random weights in
transformers' `Qwen4ExpForCausalLM` (5.19.0; run in the golden venv, `local/envs/golden-qwen4`), saved as
`Qwen4ExpForConditionalGeneration` stores them (the n-gram table in `split_ngram_parts` shards, a random MTP block
under `mtp.`); its GGUF as llama.cpp's own converter writes it (an oracle for the conversion's conventions that does
not share the engine's or the judge's beliefs: norm + 1, `ssm_a`, the conv layouts, the HC reshapes); and its MTP
block as Strata's tools see it: `tools/mtp_fetch.py`'s layout (one raw bf16 file per tensor and `mtp-manifest.json`),
packed by `tools/mtp_pack.py`.

The GGUF (145 MB at the 248,320-token vocabulary) and the pack are not committed: this script rebuilds them, byte for
byte, and checks their sha256 against `GGUF_SHA256` / `MTP_PACK_SHA256` (D2's deviation: no host to fetch them from).
The same checkpoint converted by a later llama.cpp (db7654fe6: GDN's and the HC's projections merged, the MTP block in
the file as `blk.8.*`, docs/dev/v1-qwen4-35b.md acceptance 2(a)) is pinned too, `MERGED_GGUF_SHA256`; the pack
(`--strata`, with llama.cpp 27c7a76's gguf-py) goes with the first. What is committed are the small fixtures
(`FIXTURES`, written with `--fixtures`): for each test prompt, HF's ids (the prompt and its 24 greedy tokens), the
output mixer's x, the indexer's selected token sets per QSA layer and position, and PLE's row ids, all from HF's
one-shot forward under D2's tie rule, and the MTP head's output by the judge's pooled reference over the pack's
tensors (`mtp_x`) and over HF's own (`mtp_hf`); a rewrite keeps every key it had bitwise. Importing this module needs
no transformers with `qwen4_exp`; building does (the golden venv). `random_gguf` does not: it writes the merged file's
layout in-process, random weights at a 1,024-token vocabulary, for tests comparing the engine with itself (they need
no host file, so they never skip).

    python -m holon_testing.qwen4exp_files --out <dir> --llama <llama.cpp 27c7a76> --strata <Strata 296b59d> \
        [--fixtures]
    python -m holon_testing.qwen4exp_files --out <dir> --llama <llama.cpp db7654fe6>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

from . import gguf_files

TOKENIZER = ("Qwen/Qwen3.8-Flash-Next", "de4b8e4d43b917e7706784d8bb445c9af86a3540")
EOS = 248044
NAME = "tiny-qwen4exp"                               # the converter's general.name (it defaults to the directory's)
GGUF_SHA256 = "eb8a60380b850383c931eee5e156a7d468ff89393bc9ddfb77fe52d975183998"            # llama.cpp 27c7a76's
MERGED_GGUF_SHA256 = "c7b0163e4196d324f9fc1a92ac5f3e4113c3cf5dae9da189fad19f0d4afce4d5"     # llama.cpp db7654fe6's
MTP_PACK_SHA256 = "37ab79892e8d4140eaba19ad45560cf92c925f0c149340eb5e90caa0b1b1ff65"
FIXTURES = pathlib.Path(__file__).with_name("qwen4exp_fixtures.safetensors")
PROMPT, DECODE, EOS_AT = 100, 24, (40, 71)           # §6.1: 100-token prompts with an EOS, then 24 decode steps


def tiny_config():
    """§6.1: 8 layers (QSA at 3 and 7, PLE at layer 1), H = 64, four streams of rank 16, the real vocabulary; attention
    4 / 2 heads x 64; indexer 2 x 32, ratio 4, budget 16 (so selection is sparse past 16 + 3 tokens); GDN 2 / 6 heads x
    32; 8 experts top-2 with I = 64 and a shared expert of 64 (Q2_0's 64-value blocks); PLE 4 n-gram heads x 16 over
    1,000-row hash tables; one MTP layer."""
    from transformers import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        vocab_size=248320, hidden_size=64, num_hidden_layers=8, layer_types=None, full_attention_interval=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=6,
        linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, num_experts=8, num_experts_per_tok=2, hc_count=4, hc_lowrank=16,
        ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=2, ngram_size=3, ngram_vocab_size_base=1000,
        split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16,
        indexer_compress_ratio=4, output_gate_type="sigmoid", eos_token_id=EOS, bos_token_id=EOS,
        tie_word_embeddings=False, mtp_num_hidden_layers=1,
        attn_implementation="sdpa",                    # the indexer returns a bool mask (fixtures read it)
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True})


def tiny_hf(seed: int = 0) -> torch.nn.Module:
    """The random model; every norm, the PLE conv, `A_log` and `dt_bias` randomised too (HF zero-initialises the norms
    and the PLE conv, and zeros would hide a wrong convention)."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

    torch.manual_seed(seed)
    model = hf.Qwen4ExpForCausalLM(tiny_config()).eval()
    norms = (hf.Qwen4ExpTextRMSNorm, hf.Qwen4ExpTextRMSNormGated)
    picked = [m.weight for m in model.modules() if isinstance(m, norms)] + [
        p for name, p in model.named_parameters() if name.endswith(("A_log", "dt_bias", "ple.conv1d.weight"))]
    with torch.no_grad():
        for p in picked:
            p.copy_(torch.randn_like(p) * 0.5)
        for p in model.parameters():                     # bf16 values, as the real checkpoint holds: the converter's
            p.copy_(p.bfloat16().float())                # w + 1 and the judge's - 1 are then exact in f32
    assert all(p.abs().min() > 0 for p in picked)
    return model


def mtp_tensors(model: torch.nn.Module, seed: int = 3) -> dict[str, torch.Tensor]:
    """A random MTP block (bf16) under the real checkpoint's names: the projections from e and h, the pre-fc norms,
    one QSA + MoE layer shaped like the trunk's (layer 3's) and its output mixer."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)            # noqa: E731
    c = model.config
    h, n = c.hidden_size, c.hc_count * c.hidden_size
    out = {"mtp.fc_embedding.weight": rand(h, h), "mtp.fc_hidden.weight": rand(h, h),
           "mtp.pre_fc_norm_embedding.weight": rand(h), "mtp.pre_fc_norm_hidden.weight": rand(n)}
    qsa = next(i for i, t in enumerate(c.layer_types) if t == "indexed_attention")
    for k, v in model.model.layers[qsa].state_dict().items():
        out[f"mtp.layers.0.{k}"] = rand(*v.shape)
    for k, v in model.model.hyper_connection_mixer.state_dict().items():
        out[f"mtp.hyper_connection_mixer.{k}"] = rand(*v.shape)
    return out


def checkpoint(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The state dict as `Qwen4ExpForConditionalGeneration` stores it: bf16, the language model under
    `model.language_model.`, the n-gram table split row-wise into `split_ngram_parts` shards, the int64 hash buffers."""
    out = {}
    parts = model.config.split_ngram_parts
    for k, v in model.state_dict().items():
        k = k.replace("model.", "model.language_model.", 1)
        v = v.bfloat16() if v.is_floating_point() else v
        if k.endswith("ngram_embedding.weight"):
            for i, shard in enumerate(v.chunk(parts)):
                out[k.replace("ngram_embedding.weight", f"ngram_embedding.shard_{i}.weight")] = shard.contiguous()
        else:
            out[k] = v.contiguous()
    return out


def save(model: torch.nn.Module, path: pathlib.Path) -> pathlib.Path:
    """`model` (with its random MTP block) as an HF checkpoint directory."""
    path.mkdir(parents=True, exist_ok=True)
    save_file(checkpoint(model) | mtp_tensors(model), str(path / "model.safetensors"))
    text = model.config.to_dict() | {"model_type": "qwen4_exp_text"}
    (path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForConditionalGeneration"],
                                                  "model_type": "qwen4_exp", "tie_word_embeddings": False,
                                                  "language_model_only": True, "text_config": text}))
    return path


def tokenizer_dir() -> pathlib.Path:
    return gguf_files.tokenizer_dir(*TOKENIZER)


def convert(path: pathlib.Path, llama: pathlib.Path) -> pathlib.Path:
    """`path` (the checkpoint directory) converted by llama.cpp's `convert_hf_to_gguf.py` to f32, with the model's
    tokenizer (the converter needs the full 248,320-token vocabulary) and its MTP block (`blk.8.*`)."""
    gguf_files.copy_tokenizer(tokenizer_dir(), path, ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"))
    return gguf_files.convert(path, llama, NAME, mtp=True)


def mtp_pack(model: torch.nn.Module, path: pathlib.Path, strata: pathlib.Path, llama: pathlib.Path) -> pathlib.Path:
    """The MTP block in `tools/mtp_fetch.py`'s layout (St tools/mtp_fetch.py:1-12), then Strata's own
    `tools/mtp_pack.py --experts q2_0` (HF names, fused gate_up_proj, BF16 dense parts, F32 norms, MSE-scaled Q2_0)."""
    src = path / "mtp"
    (src / "tensors").mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, t in sorted(mtp_tensors(model).items()):
        raw = t.contiguous().view(torch.int16).numpy().tobytes()
        (src / "tensors" / f"{name}.bin").write_bytes(raw)
        manifest.append({"name": name, "dtype": "BF16", "shape": list(t.shape), "file": f"tensors/{name}.bin",
                         "sha256": hashlib.sha256(raw).hexdigest()})
    (src / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1))
    out = path / f"{NAME}-mtp-q2_0.gguf"
    subprocess.run([sys.executable, str(strata / "tools" / "mtp_pack.py"), "--src", str(src), "--experts", "q2_0",
                    "--out", str(out)], env=os.environ | {"STRATA_GGUF_PY": str(llama / "gguf-py")}, check=True)
    return out


def prompts() -> list[list[int]]:
    """The test prompts: random ids below the special tokens, each with an EOS (PLE's window cuts there)."""
    g = torch.Generator().manual_seed(11)
    out = []
    for at in EOS_AT:
        ids = torch.randint(0, 248000, (PROMPT,), generator=g).tolist()
        ids[at] = EOS
        out.append(ids)
    return out


@torch.inference_mode()
def fixtures(model: torch.nn.Module, pack: pathlib.Path | None = None
             ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """HF's reference per prompt `p<i>`: `ids` [T] (the prompt and its greedy tokens), `x` [T, H] (the output mixer's
    output, one-shot), `sets.<layer>` [T, budget + ratio - 1] (each position's selected tokens, ascending, -1 padded)
    and `ple_ids` [T, heads]; the boundary ties per prompt in the metadata. `mtp_hf` [T, H]: the MTP head's
    output-mixer x by the judge's pooled reference over HF's own float MTP tensors (`mtp_tensors`: no file's layout or
    quantization in it), row p from token p and the trunk's R of p − 1 (zeros for the first: llama.cpp's pairing, the
    drafter's); with the MTP `pack`, `mtp_x` [T, H], the same over the pack's tensors. Wraps `model`'s indexers with
    the judge's tie rule (`holon_judge.qwen4exp`), so pass a model of its own."""
    from holon_judge.qwen4exp import mtp_pooled, pack_state, wrap_indexers

    c = model.config
    width = c.indexer_budget + c.indexer_compress_ratio - 1
    hf_mtp = {k: v.float() for k, v in mtp_tensors(model).items()}
    seen: dict[str, torch.Tensor] = {}
    ties = [0]
    wrap_indexers(model, lambda tied: ties.__setitem__(0, ties[0] + tied))
    hooks = []
    for i, layer in enumerate(model.model.layers):
        if layer.layer_type == "indexed_attention":
            hooks.append(layer.self_attn.indexer.register_forward_hook(
                lambda m, a, out, i=i: seen.__setitem__(f"sets.{i}", out[0, 0])))
        if layer.ple is not None:
            hooks.append(layer.ple.ple_embedding.ngram_embedding.register_forward_hook(
                lambda m, a, out: seen.__setitem__("ple_ids", a[0][0])))
    hooks.append(model.model.hyper_connection_mixer.register_forward_pre_hook(       # the trunk's R, before the
        lambda m, a: seen.__setitem__("trunk", a[0][0].float())))                       # output mixer
    tensors, meta = {}, {}
    try:
        for p, ids in enumerate(prompts()):
            for _ in range(DECODE):                                           # greedy, recomputed from scratch
                ids = ids + [int(model(torch.tensor([ids])).logits[0, -1].argmax())]
            ties[0] = 0
            x = model.model(torch.tensor([ids])).last_hidden_state[0]
            tensors[f"p{p}.ids"], tensors[f"p{p}.x"] = torch.tensor(ids), x.float().contiguous()
            trunk = seen.pop("trunk")
            prev = torch.cat([torch.zeros(1, trunk.shape[1]), trunk[:-1]])
            embeds = model.model.embed_tokens(torch.tensor(ids))
            states = {"mtp_hf": hf_mtp} | ({"mtp_x": pack_state(pack)} if pack is not None else {})
            for key, state in states.items():
                tensors[f"p{p}.{key}"] = mtp_pooled(state, model.config, embeds, prev).contiguous()
            for name, mask in seen.items():
                if name == "ple_ids":
                    tensors[f"p{p}.ple_ids"] = mask.contiguous()
                    continue
                selected = mask if mask.dtype == torch.bool else mask == 0      # sdpa's bool mask, or eager's float
                sets = torch.full((len(ids), width), -1, dtype=torch.int32)
                for t in range(len(ids)):
                    sel = selected[t].nonzero().flatten()
                    sets[t, :len(sel)] = sel.int()
                tensors[f"p{p}.{name}"] = sets
            meta[f"p{p}.boundary_ties"] = str(ties[0])
    finally:
        for h in hooks:
            h.remove()
    return tensors, meta


def load_fixtures() -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    return gguf_files.load_fixtures(FIXTURES)


# `random_gguf`: the merged tiny file (`MERGED_GGUF_SHA256`) as the engine sees it, built in-process at a small
# vocabulary: no transformers, converter or hub cache, so the tests that compare the engine with itself run everywhere.
VOCAB = 1024
ENDOFTEXT, IM_END, IMAGE = VOCAB - 3, VOCAB - 2, VOCAB - 1      # (248044: PLE's EOS, BOS, pad; 248046: EOS; 248056)
_V = gguf.GGUFValueType


def _bpe() -> tuple[list[str], list[str]]:
    """A tiny byte-level BPE: GPT-2's 256-symbol byte alphabet (Qwen's first tokens, in its order), pairs of its first
    28 symbols merged, then the three specials (CONTROL): any text encodes, and `source.tokenizer()` builds."""
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    alphabet = [chr(b) for b in keep] + [chr(256 + n) for n in range(256 - len(keep))]
    pairs = [(a, b) for a in alphabet[:28] for b in alphabet[:28]][:ENDOFTEXT - 256]
    return alphabet + [a + b for a, b in pairs] + ["<|endoftext|>", "<|im_end|>", "<|image_pad|>"], [
        f"{a} {b}" for a, b in pairs]


_TOKENS, _MERGES = _bpe()
_KEYS = (                               # db7654fe6's keys of the tiny file, in its order (`.`: `qwen4exp.`)
    ("general.type", _V.STRING, "model"), ("general.name", _V.STRING, NAME),
    ("general.size_label", _V.STRING, "8x33M"), (".block_count", _V.UINT32, 9),
    (".context_length", _V.UINT32, 32768), (".embedding_length", _V.UINT32, 64),
    (".attention.head_count", _V.UINT32, 4), (".attention.head_count_kv", _V.UINT32, 2),
    (".rope.dimension_sections", _V.INT32, [3, 3, 2, 0]), (".rope.freq_base", _V.FLOAT32, 1e7),
    (".attention.layer_norm_rms_epsilon", _V.FLOAT32, 1e-6), (".expert_count", _V.UINT32, 8),
    (".expert_used_count", _V.UINT32, 2), (".attention.key_length", _V.UINT32, 64),
    (".attention.value_length", _V.UINT32, 64), ("general.file_type", _V.UINT32, 0),
    (".expert_feed_forward_length", _V.UINT32, 64), (".expert_shared_feed_forward_length", _V.UINT32, 64),
    (".nextn_predict_layers", _V.UINT32, 1), (".ssm.conv_kernel", _V.UINT32, 4), (".ssm.state_size", _V.UINT32, 32),
    (".ssm.group_count", _V.UINT32, 2), (".ssm.time_step_rank", _V.UINT32, 6), (".ssm.inner_size", _V.UINT32, 192),
    (".attention.recurrent_layers", _V.BOOL, [True, True, True, False, True, True, True, False, False]),
    (".full_attention_interval", _V.UINT32, 4), (".rope.dimension_count", _V.UINT32, 16),
    (".hyper_connection.count", _V.UINT32, 4), (".hyper_connection.low_rank", _V.UINT32, 16),
    (".attention.indexer.head_count", _V.UINT32, 2), (".attention.indexer.key_length", _V.UINT32, 32),
    (".attention.indexer.top_k", _V.UINT32, 16), (".attention.compress_ratios", _V.INT32, [0, 0, 0, 4, 0, 0, 0, 4, 4]),
    (".ple.layers", _V.INT32, [1]), (".ple.ngram_size", _V.UINT32, 3), (".ple.heads_per_ngram", _V.UINT32, 2),
    (".ple.conv_kernel", _V.UINT32, 4), (".ple.eos_token_id", _V.UINT32, ENDOFTEXT),
    (".ple.image_token_id", _V.UINT32, IMAGE), (".embedding_length_per_layer_input", _V.UINT32, 16),
    (".ple.layer_multipliers", _V.UINT64, [23703573157769, 20109073645365, 8052911324071]),
    (".ple.head_offsets", _V.UINT64, [0, 1009, 2022, 3041]),
    (".ple.head_vocab_sizes", _V.UINT64, [1009, 1013, 1019, 1021]), ("general.quantization_version", _V.UINT32, 2),
    ("tokenizer.ggml.model", _V.STRING, "gpt2"), ("tokenizer.ggml.pre", _V.STRING, "qwen35"),
    ("tokenizer.ggml.tokens", _V.STRING, _TOKENS),
    ("tokenizer.ggml.token_type", _V.INT32, [1] * ENDOFTEXT + [3] * (VOCAB - ENDOFTEXT)),
    ("tokenizer.ggml.merges", _V.STRING, _MERGES), ("tokenizer.ggml.eos_token_id", _V.UINT32, IM_END),
    ("tokenizer.ggml.padding_token_id", _V.UINT32, ENDOFTEXT), ("tokenizer.ggml.bos_token_id", _V.UINT32, ENDOFTEXT),
    ("tokenizer.ggml.add_bos_token", _V.BOOL, False), ("tokenizer.ggml.add_eos_token", _V.BOOL, False),
    ("tokenizer.chat_template", _V.STRING, "{% for m in messages %}{{ m['content'] }}{% endfor %}"),
    ("tokenizer.ggml.normalizer.nfc", _V.BOOL, True), ("tokenizer.ggml.clean_spaces", _V.BOOL, False))


def _layout() -> list[tuple[str, tuple[int, ...]]]:
    """The tiny file's tensors in db7654fe6's order with their GGUF dims (ne0 first; all f32): GDN's and the HC's
    projections merged, PLE at layer 1 (the table between its tensors), QSA at 3 and 7, the MTP block as `blk.8.*`."""
    h, wide = 64, 256                                                    # the hidden size; four streams of it
    hc = lambda half: [(f"hc_{half}_norm.weight", (wide,)), (f"hc_{half}_down_inject.weight", (wide, 20)),  # noqa: E731
                       (f"hc_{half}_up.weight", (16, wide))]
    gdn = [("ssm_a", (6,)), ("ssm_conv1d.weight", (4, 320)), ("ssm_dt.bias", (6,)),
           ("ssm_beta_alpha.weight", (h, 12)), ("attn_qkv_gate.weight", (h, 512)), ("ssm_norm.weight", (32,)),
           ("ssm_out.weight", (192, h))]
    ffn = [*((f"ffn_{g}_exps.weight", (h, h, 8)) for g in ("down", "gate", "up")), ("ffn_gate_inp.weight", (h, 8)),
           *((f"ffn_{g}_shexp.weight", (h, h)) for g in ("down", "gate", "up")), ("ffn_gate_inp_shexp.weight", (h, 1))]
    qsa = [("indexer.q_proj.weight", (h, 64)), ("indexer.k_proj.weight", (h, 32)), ("indexer.k_norm.weight", (32,)),
           ("indexer.q_norm.weight", (32,)), ("attn_k_norm.weight", (64,)), ("attn_k.weight", (h, 128)),
           ("attn_output.weight", (256, h)), ("attn_q_norm.weight", (64,)), ("attn_q.weight", (h, 512)),
           ("attn_v.weight", (h, 128))]
    ple = [("ple_conv1d.weight", (4, wide)), ("ple_key.weight", (h, wide)), *(
        (f"ple_norm_{g}.weight", (wide,)) for g in ("conv", "key", "query"))]
    out = [("output.weight", (h, VOCAB)), ("token_embd.weight", (h, VOCAB)), ("output_hc_norm.weight", (wide,)),
           ("output_hc_down.weight", (wide, 16)), ("output_hc_up.weight", (16, wide))]
    for i in range(8):
        full = i % 4 == 3
        out += [(f"blk.{i}.{n}", d) for n, d in hc("attn") + ([] if full else gdn) + ffn + hc("ffn") +
                (qsa if full else []) + (ple if i == 1 else [])]
        if i == 1:
            out += [("per_layer_token_embd.weight", (16, 4096)), ("blk.1.ple_value.weight", (h, h))]
    head = [("nextn.eh_proj.weight", (2 * h, h)), ("nextn.hc_head_norm.weight", (wide,)),
            ("nextn.hc_head_down.weight", (wide, 16)), ("nextn.hc_head_up.weight", (16, wide))]
    return out + [(f"blk.8.{n}", d) for n, d in head + hc("attn") + ffn + hc("ffn") + qsa + [
        ("nextn.enorm.weight", (h,)), ("nextn.hnorm.weight", (wide,))]]


def _random(rng, name: str, dims: tuple[int, ...]):
    """A tensor's values, distributed as the real tiny file's: N(0, 0.02) (the MTP block's 0.05), every
    zero-centred norm stored as 1 + N(0, 0.5) (0.05), GDN's gated norm, `dt_bias` and PLE's conv N(0, 0.5), and
    `ssm_a = −exp(N(0, 0.5))`."""
    x = rng.standard_normal(dims[::-1], dtype="float32")
    mtp = name.startswith("blk.8.")
    if name.endswith("ssm_a"):
        return -np.exp(0.5 * x)
    if any(k in name for k in ("ssm_norm", "ssm_dt", "ple_conv1d")):
        return 0.5 * x
    if "norm" in name:
        return 1 + (0.05 if mtp else 0.5) * x
    return (0.05 if mtp else 0.02) * x


def random_gguf(path: pathlib.Path, seed: int = 0, head: gguf.GGMLQuantizationType | None = None,
                experts: gguf.GGMLQuantizationType | None = None) -> pathlib.Path:
    """The merged tiny file's layout (`MERGED_GGUF_SHA256`: its keys, tensor names, shapes and f32) with random values
    (`seed`, `_random`) and a `VOCAB`-token byte-level BPE (`_bpe`; the specials at `ENDOFTEXT`, `IM_END`, `IMAGE`,
    PLE's EOS at `ENDOFTEXT`) at `path` (7.7 MB), for tests comparing the engine with itself (no HF reference).

    So that the MTP head's drafts are accepted some of the time, not never as with random weights, the model is close
    to a bigram both the trunk and the head read: the embedding at 10 times the real file's scale (it dominates the
    residual), `output.weight`'s row π(i) the embedding's row i (π a random permutation: the trunk mostly predicts
    π(token)), and the head's input projection the identity, times 2, on the embedding's half (it predicts π of the
    token it is given). The blocks' share of the residual makes the trunk stray from π now and then: rows accepting
    0, 1, 2 and 3 of 3 drafts all occur. `head`, `experts`: `output.weight` and the expert stacks quantized so (the
    offload store serves ggml block layouts only)."""
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(path, "qwen4exp")
    for key, kind, value in _KEYS:
        key = f"qwen4exp{key}" if key.startswith(".") else key
        if isinstance(value, list):
            w.add_key_value(key, value, _V.ARRAY, sub_type=kind)
        else:
            w.add_key_value(key, value, kind)
    tensors = {name: _random(rng, name, dims) for name, dims in _layout()}
    emb = tensors["token_embd.weight"]
    emb *= 10
    tensors["output.weight"][rng.permutation(VOCAB)] = emb
    tensors["blk.8.nextn.eh_proj.weight"][:, :64] = 2 * np.eye(64, dtype=np.float32)
    for name, x in tensors.items():
        kind = head if name == "output.weight" else experts if "_exps." in name else None
        if kind is not None:
            w.add_tensor(name, gguf.quants.quantize(x, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--llama", required=True, type=pathlib.Path,
                    help="a llama.cpp checkout at 27c7a76 (split tensors) or db7654fe6 (merged; the MTP block in it)")
    ap.add_argument("--strata", type=pathlib.Path, help="a Strata checkout at 296b59d: the MTP pack (with 27c7a76)")
    ap.add_argument("--fixtures", action="store_true", help=f"(re)write {FIXTURES.name} (needs --strata)")
    a = ap.parse_args()
    if a.fixtures and a.strata is None:
        ap.error("--fixtures needs --strata: the pack's reference (mtp_x)")
    import transformers

    model = tiny_hf()
    path = save(model, a.out / NAME)
    gguf = convert(path, a.llama)
    files = {gguf: (GGUF_SHA256, MERGED_GGUF_SHA256)}
    if a.strata is not None:
        files[mtp_pack(model, path, a.strata, a.llama)] = (MTP_PACK_SHA256,)
    digests = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f, digest in digests.items():
        print(f"{digest}  {f.name}  {'ok' if digest in files[f] else 'DIFFERS from the pins ' + str(files[f])}")
    if a.fixtures:
        tensors, meta = fixtures(model, next(f for f in files if "mtp" in f.name))
        meta |= {"transformers": transformers.__version__, "llama_cpp": "27c7a76", "gguf_sha256": GGUF_SHA256}
        if FIXTURES.is_file():                      # a rewrite adds keys, never changes one
            old, _ = load_fixtures()
            if changed := sorted(k for k, v in old.items() if k not in tensors or not torch.equal(v, tensors[k])):
                sys.exit(f"{FIXTURES.name}: keys {changed} would change; not written")
        save_file(tensors, str(FIXTURES), metadata=meta)
        print(f"wrote {FIXTURES.name}: {meta}")
    if any(d not in files[f] for f, d in digests.items()):
        sys.exit(1)


if __name__ == "__main__":
    main()
