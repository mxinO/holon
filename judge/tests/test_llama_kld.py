"""Gate 2(e)'s tool (`judge/llama_kld.py`) on a tiny base written in llama.cpp's format: the reader, the golden over the
unclamped entries, llama.cpp's per-chunk NLL from its printout, and the clusters."""
import importlib.util
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location("llama_kld", pathlib.Path(__file__).parents[1] / "llama_kld.py")
kld = sys.modules["llama_kld"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kld)
N_CTX, K = 8, 4


def _write_base(path: pathlib.Path, logits: torch.Tensor, tokens: np.ndarray) -> None:
    """llama.cpp's writer (perplexity.cpp:79-107, 455-470), `logits` [chunks, rows, vocab]."""
    n_chunk, _, v = logits.shape
    hi = logits.max(-1, keepdim=True).values
    lo = torch.maximum(logits.min(-1, keepdim=True).values, hi - 16)
    scale = (hi - lo) / 65535
    min_lp = lo - hi - (logits - hi).double().exp().sum(-1, keepdim=True).log().float()
    rows = np.zeros((*logits.shape[:2], 2 * ((v + 1) // 2) + 4), np.uint16)
    rows[..., :4] = torch.cat([scale, min_lp], -1).numpy().view(np.uint16)
    rows[..., 4:4 + v] = torch.where(logits > lo, ((logits - lo) / scale).round(), 0).numpy()
    with open(path, "wb") as f:
        f.write(b"_logits_")
        np.array([N_CTX, v, n_chunk], np.int32).tofile(f)
        tokens.astype(np.int32).tofile(f)
        rows.tofile(f)


@pytest.mark.parametrize("v", [7, 8])                     # an odd vocabulary: a padding slot after the codes
def test_base_golden_nll_and_clusters(tmp_path, v):
    gen = torch.Generator().manual_seed(v)
    logits = torch.randn(2, N_CTX - 1 - N_CTX // 2, v, generator=gen) * 4
    logits[0, 0, :] = torch.tensor([0.0, 30, -5, 29, -10, -20, -40, -1][:v])   # 2 unclamped: 2 real ids, 2 padding
    logits[0, 1, 2] = logits[0, 1, 5] = logits[0, 1].max() + 1                    # a tie: the lower id is the top-1
    tokens = torch.randint(0, v, (2 * N_CTX,), generator=gen).numpy()
    tokens[N_CTX // 2 + 1] = 6                                                    # row 0's target: clamped
    _write_base(tmp_path / "base.bin", logits, tokens)
    base = kld.Base.open(tmp_path / "base.bin")
    assert (base.n_ctx, base.n_vocab, base.n_chunk, base.rows) == (N_CTX, v, 2, 3)
    assert np.array_equal(base.tokens, tokens)

    for c in range(2):
        targets = torch.from_numpy(tokens[c * N_CTX + N_CTX // 2 + 1:(c + 1) * N_CTX])
        g = kld.golden(base.chunk(c), v, targets, K)
        x = logits[c]
        lp = x.double().log_softmax(-1)
        floor = torch.maximum(x.min(-1).values, x.max(-1).values - 16)[:, None]
        unclamped = x > floor
        real = g["ids"] >= 0
        assert torch.equal(g["ids"][:, 0], x.argmax(-1).int())                  # argmax: the first of a tie
        assert torch.equal(real.sum(-1), unclamped.sum(-1).clamp_max(K))
        assert (g["lp"][~real] == -math.inf).all()
        ids = g["ids"].clamp_min(0).long()
        assert torch.allclose(g["lp"][real].double(), lp.gather(1, ids)[real], atol=1e-3)
        rest = unclamped.scatter(1, ids, False)
        tail = torch.where(rest, lp, -math.inf).logsumexp(-1)
        assert torch.allclose(g["tail_lp"].double().exp(), tail.exp(), rtol=1e-3, atol=1e-12)
        assert torch.equal(g["clamped"], (~unclamped).sum(-1))
        min_lp = (floor[:, 0] - x.max(-1).values - (x - x.max(-1, keepdim=True).values).exp().sum(-1).log()).double()
        assert torch.allclose(g["bound"], (~unclamped).sum(-1) * min_lp.exp(), rtol=1e-5)
        assert torch.equal(g["target_clamped"], ~unclamped.gather(1, targets[:, None].long())[:, 0])
        if c == 0:
            assert real[0].tolist() == [True, True, False, False] and g["target_clamped"][0]

    nll = [2.5, 1.75, 3.125]
    log = "perplexity: 2.05 seconds per pass - ETA \n0.55 minutes\n" + "".join(
        f"{i * N_CTX:8d}  {math.exp(av):.4f}  {av:4f}  {0.0123:4f}\n"
        for i, av in enumerate(np.cumsum(nll) / np.arange(1, 4))) + "\nFinal estimate: PPL = 11.2 +/- 0.3\n"
    assert kld.chunk_nll(log) == pytest.approx(nll, abs=1e-5)

    # One byte a token; documents a, b of the first set and x, y of the second: chunk 1 scores tokens 5-7 (b),
    # chunk 2 tokens 13 (x) and 14-15 (y), so it goes whole to y and is reported split.
    text = bytes(97 + t for t in tokens) + b"zz"
    docs = [("v1-qwen3_5", "a", 0, 5), ("v1-qwen3_5", "b", 5, 9), ("v1-long", "x", 9, 14), ("v1-long", "y", 14, 18)]
    layout = {"docs": [{"set": s, "id": i, "start": lo, "end": hi} for s, i, lo, hi in docs]}
    pieces = {i: bytes([97 + i]) for i in range(v)}
    cluster, names, split = kld.clusters(layout, text, base, pieces)
    assert cluster.tolist() == [0, 0, 0, 1, 1, 1] and names == ["v1-qwen3_5 chunk 1", "v1-long y"]
    assert split == [{"chunk": 2, "cluster": "v1-long y", "share": 2 / 3, "others": {"v1-long x": 1}}]
    with pytest.raises(ValueError, match="do not spell"):
        kld.clusters(layout, b"?" + text, base, pieces)


def test_bos_replaces_each_chunks_first_id_and_spells_as_nothing(tmp_path):
    """D14 (docs/dev/v1-muse-glimmer.md): a file with `add_bos_token` has llama.cpp tokenize the text with BOS first
    and evaluate each chunk with its first id replaced by BOS (the base keeps the original ids); BOS, a control token,
    spells as no bytes, so the base still spells the text, which it would not as its added token's text."""
    bos, v = 7, 8
    tokens = np.array([bos, 1, 2, 3, 4, 5, 6, 0, 2, 3, 4, 5, 6, 1, 0, 2])          # chunk 0 starts with BOS
    _write_base(tmp_path / "base.bin", torch.zeros(2, N_CTX - 1 - N_CTX // 2, v), tokens)
    base = kld.Base.open(tmp_path / "base.bin")
    assert kld.chunk_ids(base, None) == tokens.reshape(2, N_CTX).tolist()
    assert kld.chunk_ids(base, bos) == [tokens[:8].tolist(), [bos, *tokens[9:].tolist()]]
    _write_base(tmp_path / "plain.bin", torch.zeros(2, N_CTX - 1 - N_CTX // 2, v), np.roll(tokens, -1))
    with pytest.raises(ValueError, match="first id"):
        kld.chunk_ids(kld.Base.open(tmp_path / "plain.bin"), bos)

    text = bytes(97 + t for t in tokens[1:]) + b"\n"
    layout = {"docs": [{"set": "muse", "id": "a", "start": 0, "end": 9}, {"set": "long", "id": "x", "start": 9,
                                                                         "end": 16}]}
    pieces = {i: bytes([97 + i]) for i in range(bos)} | {bos: b"<|begin_of_text|>"}
    _, names, _ = kld.clusters(layout, text, base, pieces, bos)
    assert names == ["muse chunk 1", "long x"]                     # the first set by chunk, the second by document
    with pytest.raises(ValueError, match="do not spell"):
        kld.clusters(layout, text, base, pieces)
