"""`drafters.hybrid` (docs/dev/v1-qwen4-lookup.md D1-D3): a row takes the lookup's drafts only past the base's k, where
the lookup's first token is the base's first draft and as far as the match length, all of them on a long match (k on a
shorter one); other rows keep at most the base's k; the base sees the step's k capped at its own. (Lossless
speculation with it on a tiny Qwen3.5 with an MTP head: test_mtp.py.)"""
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
        ctx.seq_table.draft_tokens[:, :2] = torch.tensor([[7, 8]] * 5)
        ctx.seq_table.n_draft[:] = 6                     # a base that drafts past the k it was given


class _Lookup:
    def propose(self, ctx):
        drafts = torch.tensor([[7, 8, 2, 3, 4, 5], [9, 8, 2, 3, 4, 5], [7, 8, 0, 0, 0, 0], [7, 8, 2, 3, 4, 5],
                               [7, 1, 2, 3, 4, 5]])
        return torch.arange(5), drafts, torch.tensor([5, 5, 2, 6, 5]), torch.tensor([9, 9, 9, 2, 8])


def test_lookup_takes_rows_over_past_the_base_where_it_agrees():
    d = HybridDrafter(base := _Base(), _Lookup(), 2)
    table = types.SimpleNamespace(draft_tokens=torch.zeros(5, 6, dtype=torch.int64),
                                  n_draft=torch.zeros(5, dtype=torch.int64))
    d.run(_Ctx(_Batch(_Plan(6)), table), None)
    assert base.k == 2                                   # a wide step: the base still drafts its own k
    # taken (match WIDE); its first draft differs; not past k; match 2 caps n at 2; taken (only the first draft must
    # agree), k of it (match WIDE - 1)
    assert table.n_draft.tolist() == [5, 2, 2, 2, 2]
    assert table.draft_tokens[:, :3].tolist() == [[7, 8, 2]] + [[7, 8, 0]] * 3 + [[7, 1, 2]]
