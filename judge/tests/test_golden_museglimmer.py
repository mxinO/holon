"""The judge on Muse Glimmer 1.5 (docs/dev/v1-muse-glimmer.md D14, acceptance 2(e)): the tiny model's GGUF
(`holon_testing.museglimmer_files`, llama.cpp's converter, its sha256 pinned) reads back as the checkpoint
(`gguf.hf_state`: q / k rows back to rotate-half, `w + 1` undone, the synthesized q / k norms dropped), and the
streamed golden of it is transformers' own logits — the committed fixtures' head input through the file's head and M9
— within 2(a)'s 1e-4, top-1 identical, with the float32 head recorded as its deviation; a file whose synthesized q
norm is not the config's `qk_scale_factor` is refused. On the real UD-Q4_K_XL file (skipped without it): a floor's
q8_1 offsets follow the weights' rows back to HF's order, and the output gate is the linear `self_attn.gate_proj` a
floor emulates.

The tiny-model tests need transformers with `muse_glimmer` (5.19.0) and `MUSE_TINY_GGUF` (as
plugins/tests/test_muse_glimmer_cpu.py: docs/dev/release.md §22)."""
import glob
import hashlib
import os
import pathlib
import types
import warnings

import pytest
import torch
import transformers

GGUF = os.environ.get("MUSE_TINY_GGUF")
SKIP = ("Muse Glimmer's judge module against HF on the tiny model (D14) did not run: it needs transformers with "
        "muse_glimmer (5.19.0) and MUSE_TINY_GGUF: docs/dev/release.md §22")
READY = hasattr(transformers, "MuseGlimmerTextConfig") and GGUF is not None
if not READY:
    warnings.warn(SKIP, stacklevel=1)       # loud: a skipped proof is not a passed one
tiny_only = pytest.mark.skipif(not READY, reason=SKIP)
FILE = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/"
                                    "*/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"))


@pytest.fixture(scope="module")
def tiny():
    from holon_testing import museglimmer_files as m

    path = pathlib.Path(GGUF)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.GGUF_SHA256
    return path


@tiny_only
def test_the_judge_reads_the_converted_file_as_the_checkpoint(tiny):
    from holon_judge import gguf
    from holon_testing import museglimmer_files as m

    ref = {k.replace("model.language_model.", "model."): v for k, v in m.checkpoint(m.tiny_hf()).items()}
    got = dict(gguf.hf_state(tiny))
    assert got.keys() == ref.keys()
    norms = {k for k in got if "layernorm" in k}                  # (w + 1) − 1 in f32: an ulp of 1
    assert all(torch.equal(got[k], ref[k]) for k in got.keys() - norms)
    assert all((got[k] - ref[k]).abs().max() <= 1.2e-7 for k in norms)


@tiny_only
def test_the_streamed_golden_is_hfs_logits(tiny):
    from holon_judge import golden, museglimmer
    from holon_judge.recording import Prompt, PromptSet
    from holon_std.weights.gguf.source import GGUFSource
    from holon_testing import museglimmer_files as m

    fixtures, _ = m.load_fixtures()
    head, g = dict(GGUFSource(tiny).tensors())["output.weight"].double(), GGUFSource(tiny).config()["gguf"]
    ids = [fixtures[f"p{p}.ids"].tolist() for p in range(m.PROMPTS)]
    rec = golden.record(str(tiny), PromptSet("tiny", "", [Prompt(f"p{i}", "raw", x) for i, x in enumerate(ids)]),
                        config=str(tiny.parent), k=20)
    cap = g["final_logit_softcapping"]
    logits = torch.cat([cap * torch.tanh(fixtures[f"p{p}.x.oneshot"].double()[:-1] @ head.T * g["logit_scale"] / cap)
                        for p in range(m.PROMPTS)])                                       # HF's, through M9
    ref = golden.topk_rows(logits, torch.cat([torch.tensor(x[1:]) for x in ids]), 20)
    assert torch.equal(rec.topk_ids[:, 0], ref[0][:, 0])
    assert (rec.topk_lp - ref[1]).abs().max() <= 1e-4 and (rec.target_lp - ref[2]).abs().max() <= 1e-4
    assert rec.meta["deviations"] == [museglimmer.HEAD]
    other = types.SimpleNamespace(config=types.SimpleNamespace(qk_scale_factor=3.875))      # bf16(3.87): another model
    with pytest.raises(ValueError, match="qk_scale_factor"):
        museglimmer.prepare(other, tiny, "cpu", torch.bfloat16)


@pytest.mark.model
@pytest.mark.skipif(not FILE, reason="needs the Muse Glimmer UD-Q4_K_XL file")
def test_the_floors_offsets_follow_the_restored_rows():
    import gguf
    import numpy as np
    from holon_judge import gguf as judge_gguf
    from holon_judge import museglimmer, q8_1

    assert judge_gguf.engine_shapes(FILE[0])["model.layers.0.self_attn.gate_proj"] == ("q4_k", 6656, 4096)
    reader = gguf.GGUFReader(FILE[0])
    t = next(t for t in reader.tensors if t.name == "blk.0.attn_k.weight")
    kind, blocks = t.tensor_type.name.lower(), np.asarray(t.data)
    g = q8_1.blocking(kind, q8_1.MMQ).sum_group
    assert g, f"{kind} has no stored-sum offsets on mmq: nothing to check"
    w = torch.from_numpy(gguf.quants.dequantize(blocks, t.tensor_type).astype(np.float64))
    offs = q8_1.offsets(blocks, kind, g)
    x = torch.randn(3, w.shape[1], generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    order = lambda a: museglimmer.gguf_rows(t.name, a, reader.fields)            # noqa: E731
    got = q8_1.matmul(x, order(w), None, kind, q8_1.MMQ, order(offs))
    torch.testing.assert_close(got, order(q8_1.matmul(x, w, None, kind, q8_1.MMQ, offs).T).T, rtol=1e-12, atol=1e-9)
    assert not torch.allclose(q8_1.matmul(x, order(w), None, kind, q8_1.MMQ, offs), got)    # plant: unpermuted
