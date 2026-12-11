"""`drafters.hybrid` (docs/dev/v1-qwen4-lookup.md D1-D3): a row takes the lookup's drafts only past the base's k, where
the base's first draft agrees and as far as alpha times the match length; the base sees the step's k capped at its own.
(Lossless speculation with it on a tiny Qwen3.5 with an MTP head: test_mtp.py.)"""
import dataclasses
import types

import torch
from holon_plugins.drafters.hybrid.plugin import HybridDrafter


@dataclasses.dataclass
class _Plan:
    draft_k: int


@dataclasses.dataclass
class _Batch:
    plan: _Plan


@dataclasses.dataclass
class _Ctx:
    batch: _Batch
    seq_table: types.SimpleNamespace


class _Base:
    def run(self, ctx, h):
        self.k = ctx.batch.plan.draft_k
        ctx.seq_table.draft_tokens[:, :2] = torch.tensor([[7, 8], [7, 8], [7, 8], [7, 8]])
        ctx.seq_table.n_draft[:] = self.k


class _Lookup:
    def propose(self, ctx):
        drafts = torch.tensor([[7, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5], [7, 1, 0, 0, 0, 0], [7, 1, 2, 3, 4, 5]])
        return torch.arange(4), drafts, torch.tensor([5, 5, 2, 6]), torch.tensor([6, 6, 6, 2])


def _run(alpha):
    d = HybridDrafter(types.SimpleNamespace(options={"max_draft_tokens": 6}), base := _Base(), _Lookup(), 2, alpha)
    table = types.SimpleNamespace(draft_tokens=torch.zeros(4, 6, dtype=torch.int64),
                                  n_draft=torch.zeros(4, dtype=torch.int64))
    d.run(_Ctx(_Batch(_Plan(6)), table), None)
    return base.k, table.n_draft.tolist(), table.draft_tokens[:, :2].tolist()


def test_lookup_takes_rows_over_past_the_base_where_it_agrees():
    k, n, first = _run(alpha=1)
    assert k == 2                                         # a wide step: the base still drafts its own k
    assert n == [5, 2, 2, 2]                              # taken; disagrees; not past k; match 2 caps n at 2
    assert first == [[7, 1], [7, 8], [7, 8], [7, 8]]
    assert _run(alpha=3)[1] == [5, 2, 2, 6]               # 3 × match 2 lets row 3's 6 drafts through
