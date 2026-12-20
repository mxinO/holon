"""The tiny Muse Glimmer (docs/dev/v1-muse-glimmer.md acceptance 2(a)): random weights in transformers 5.19.0's
`MuseGlimmerForConditionalGeneration` (run in the golden venv, `local/envs/golden-muse`: CPU torch, transformers
5.19.0, llama.cpp 27c7a76's gguf-py, `-e judge -e std -e testing --no-deps`), saved as the released checkpoint stores
its text model (its config and names; the vision tower at tiny sizes in the config, none of its tensors saved); its
GGUF as llama.cpp's own converter writes it (an oracle for the conversion's conventions that shares neither the
engine's nor the judge's beliefs: the interleaved q / k rows, `w + 1` norms, the synthesized q / k norms), the
converter's `tokenizer.ggml.pre` (`llama4`: 27c7a76 does not know the model's) rewritten to the published `inkling2`.

The model (§1 2(a)): 4 layers [sliding, sliding, sliding, full], H = 64, 4 query / 2 KV heads × 32, I = 128, window 8,
RoPE θ 5e5 on the sliding layers (NoPE on the full one), `output_multiplier` 0.5, softcap 2, the head scaled to a raw
logit std ≈ 2, f32, the real 202,048-token vocabulary. Random init hides conventions (TF zero-initialises the centred
norms, so a swapped norm mapping would pass): every centred norm weight is `0.3·randn`, the final norm's `1 +
0.3·randn`, each asserted non-default.

The GGUF (≈ 104 MB at this vocabulary) is not committed: this script rebuilds it byte for byte and checks its sha256
against `GGUF_SHA256`. What is committed is the small fixture (`FIXTURES`, written with `--fixtures`): per prompt `p<i>`
(BOS and 39 random ids, past the window from its 9th token) HF's greedy tokens (`ids`: the prompt, then `DECODE` + 1
tokens: the prefill's and one per one-token decode step) and HF's head input x (its final norm's output, which the
GGUF's f32 head maps to the logits through M9) in each mode — `x.oneshot` over all the ids in one forward,
`x.chunked` in chunks of `CHUNK` on a cache, `x.decode` the prefill's last row and each decode step's — with each
mode's HF logits' top `TOP` (`top.<mode>.ids` / `.values`) and, per row over the full vocabulary, their logsumexp and
sum (`vocab.<mode>`, in f64, stored f32), against which a test checks its x-to-logits path: the top on the rows that
reach it, the two reductions on every row of the head. HF's self-consistency across the modes, the top-1 margins and
the raw logit std are in its metadata. Importing this module needs no transformers with `muse_glimmer`; building does.

    python -m holon_testing.museglimmer_files --out <dir> --llama <llama.cpp 27c7a76> [--fixtures]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import torch
from safetensors.torch import save_file

from . import gguf_files

TOKENIZER = ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
NAME = "tiny-museglimmer"
GGUF_SHA256 = "b278bf7ec1e902c4023afbce52188f740ae940bfeea390293555cfe7aec919a6"       # 27c7a76, retagged
FIXTURES = pathlib.Path(__file__).with_name("museglimmer_fixtures.safetensors")
BOS, VOCAB = 200000, 202048
PROMPT, DECODE, CHUNK, PROMPTS, TOP = 40, 24, 13, 2, 8
MODES = ("oneshot", "chunked", "decode")
LAYERS, THETA = ["sliding_attention"] * 3 + ["full_attention"], 5e5
TEXT = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=len(LAYERS),
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, sliding_window=8, layer_types=LAYERS,
            layer_rope_theta=[0 if t == "full_attention" else THETA for t in LAYERS], output_multiplier=0.5,
            final_logit_softcapping=2.0, rope_parameters={"rope_theta": THETA, "rope_type": "default"})
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, pos_emb_height=2,
              pos_emb_width=2, layer_types=["full_attention"])
PROJECTOR = dict(out_hidden_size=128, projector_hidden_size=64)
LOGIT_STD = 2.0               # the raw head's (before M9): with multiplier 0.5 and cap 2, tanh's argument ≈ ±0.5σ


def tokenizer_dir() -> pathlib.Path:
    return gguf_files.tokenizer_dir(*TOKENIZER)


def checkpoint_config() -> dict:
    """The released `config.json` at the tiny sizes: the text model's, and a vision tower small enough to build (none
    of its tensors are saved; the converter's text model does not read it)."""
    cfg = json.loads((tokenizer_dir() / "config.json").read_text())
    cfg["text_config"].update(TEXT)
    cfg["vision_config"].update(VISION)
    cfg.update(PROJECTOR, dtype="float32")
    return cfg


def tiny_hf(seed: int = 0) -> torch.nn.Module:
    """The random model (f32, eager attention), its norms randomised and asserted non-default."""
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hf

    torch.manual_seed(seed)
    config = MuseGlimmerConfig.from_dict(checkpoint_config())
    config.text_config._attn_implementation = "eager"
    model = hf.MuseGlimmerForConditionalGeneration(config).float().eval()
    text, picked = model.model.language_model, []
    with torch.no_grad():
        for m in text.modules():
            if isinstance(m, hf.MuseGlimmerTextCenteredRMSNorm):
                m.weight.copy_(0.3 * torch.randn_like(m.weight))
                picked.append(m.weight)
        text.norm.weight.copy_(1 + 0.3 * torch.randn_like(text.norm.weight))
        picked.append(text.norm.weight)
        model.lm_head.weight.normal_(0, LOGIT_STD / TEXT["hidden_size"] ** 0.5)
    defaults = (torch.zeros(()), torch.ones(()))
    assert len(picked) == 4 * len(LAYERS) + 1
    assert all(not any(torch.equal(p, d.expand_as(p)) for d in defaults) for p in picked)
    return model


def checkpoint(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The text model's tensors under the released checkpoint's names (`model.language_model.*`, `lm_head.weight`)."""
    keep = ("model.language_model.", "lm_head.")
    return {k: v.contiguous() for k, v in model.state_dict().items() if k.startswith(keep)}


def save(model: torch.nn.Module, path: pathlib.Path) -> pathlib.Path:
    """`model` as a checkpoint directory: the config at the tiny sizes, the tensors, the tokenizer."""
    path.mkdir(parents=True, exist_ok=True)
    save_file(checkpoint(model), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(checkpoint_config(), indent=1))
    gguf_files.copy_tokenizer(tokenizer_dir(), path, ("tokenizer.json", "tokenizer_config.json",
                                                      "chat_template.jinja", "generation_config.json"))
    return path


def retag(src: pathlib.Path, out: pathlib.Path, pre: str = "inkling2") -> pathlib.Path:
    """`src` with `tokenizer.ggml.pre` set to `pre`: every other key and every tensor as stored, in order."""
    import gguf
    import numpy as np

    reader = gguf.GGUFReader(src)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(out, arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = pre if field.name == gguf.Keys.Tokenizer.PRE else field.contents()
        writer.add_key_value(field.name, value, kind, sub_type=sub)
    for t in reader.tensors:
        writer.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def build(out: pathlib.Path, llama: pathlib.Path) -> pathlib.Path:
    """The fixture's GGUF, `out/<NAME>/<NAME>-f32.gguf`: llama.cpp's conversion (f32), `inkling2`."""
    path = save(tiny_hf(), out / NAME)
    converted = gguf_files.convert(path, llama, NAME, mtp=True)      # (the default: no MTP block)
    final = path / f"{NAME}-f32.gguf"
    retag(converted.rename(path / f"{NAME}-llama4.gguf"), final)
    (path / f"{NAME}-llama4.gguf").unlink()
    return final


def prompts() -> list[list[int]]:
    """The test prompts: BOS, then random ids below the special tokens."""
    g = torch.Generator().manual_seed(11)
    return [[BOS] + torch.randint(0, BOS, (PROMPT - 1,), generator=g).tolist() for _ in range(PROMPTS)]


@torch.inference_mode()
def fixtures(model: torch.nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """HF's reference per prompt `p<i>` (the module docstring's keys), and in the metadata: per mode the largest
    |Δ logit| from the one-shot forward's (HF's self-consistency), the smallest top-1 margin, the raw logit std."""
    from transformers import DynamicCache

    seen: list[torch.Tensor] = []
    hook = model.lm_head.register_forward_hook(lambda m, args, out: seen.append(args[0][0].clone()))
    text_config = model.config.text_config

    def run(ids: list[int], steps: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """x and the logits of `ids` fed in pieces of `steps` on one cache."""
        seen.clear()
        cache, logits, at = DynamicCache(config=text_config), [], 0
        for n in steps:
            logits.append(model(input_ids=torch.tensor([ids[at:at + n]]), past_key_values=cache,
                                use_cache=True).logits[0])
            at += n
        return torch.cat(seen), torch.cat(logits)

    tensors, worst, margin, std = {}, dict.fromkeys(MODES, 0.0), float("inf"), []
    try:
        for p, prompt in enumerate(prompts()):
            seen.clear()
            cache, ids, xs, logits = DynamicCache(config=text_config), list(prompt), [], []
            step = prompt
            for _ in range(DECODE + 1):                      # the prefill, then DECODE one-token steps
                out = model(input_ids=torch.tensor([step]), past_key_values=cache, use_cache=True).logits[0, -1]
                xs.append(seen[-1][-1])
                logits.append(out)
                step = [int(out.argmax())]
                ids += step
            modes = {"decode": (torch.stack(xs), torch.stack(logits)),
                     "oneshot": run(ids, [len(ids)]),
                     "chunked": run(ids, [min(CHUNK, len(ids) - i) for i in range(0, len(ids), CHUNK)])}
            ref = modes["oneshot"][1]
            tensors[f"p{p}.ids"] = torch.tensor(ids)
            for mode, (x, lg) in modes.items():
                want = ref[PROMPT - 1:PROMPT + DECODE] if mode == "decode" else ref
                worst[mode] = max(worst[mode], float((lg - want).abs().max()))
                top = lg.topk(TOP, dim=-1)
                tensors[f"p{p}.x.{mode}"] = x.float().contiguous()
                tensors[f"p{p}.top.{mode}.ids"] = top.indices.int().contiguous()
                tensors[f"p{p}.top.{mode}.values"] = top.values.float().contiguous()
                full = lg.double()
                tensors[f"p{p}.vocab.{mode}"] = torch.stack([full.logsumexp(-1), full.sum(-1)], -1).float()
                margin = min(margin, float((top.values[:, 0] - top.values[:, 1]).min()))
            std.append(model.lm_head(modes["oneshot"][0]).std())
    finally:
        hook.remove()
    meta = {"hf_max_delta_vs_oneshot": json.dumps(worst), "top1_margin_min": f"{margin:.6g}",
            "raw_logit_std": f"{float(torch.stack(std).mean()):.4g}"}
    return tensors, meta


def load_fixtures() -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    return gguf_files.load_fixtures(FIXTURES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--llama", required=True, type=pathlib.Path, help="a llama.cpp checkout at 27c7a76")
    ap.add_argument("--fixtures", action="store_true", help=f"(re)write {FIXTURES.name}")
    a = ap.parse_args()
    import transformers

    f = build(a.out, a.llama)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    ok = digest == GGUF_SHA256
    print(f"{digest}  {f.name}  {'ok' if ok else 'DIFFERS from the pin ' + GGUF_SHA256}")
    if a.fixtures:
        tensors, meta = fixtures(tiny_hf())
        meta |= {"transformers": transformers.__version__, "llama_cpp": "27c7a76", "gguf_sha256": digest}
        save_file(tensors, str(FIXTURES), metadata=meta)
        print(f"wrote {FIXTURES.name}: {meta}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
