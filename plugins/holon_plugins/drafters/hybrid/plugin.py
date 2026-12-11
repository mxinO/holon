"""A base drafter (by default the target's MTP head) with prompt lookup taking a row over when the reply is copying its
own context (docs/dev/v1-qwen4-lookup.md D1-D3): file rewrites, an agent's edit turns, quoted tool output.

Both drafters are other plugins' units (`hybrid.base`, `hybrid.lookup`), built here and run on every step:
1. the base drafts at most `hybrid.k` tokens (its view of the step's `draft_k` capped there, so a wide verify step does
   not make an MTP head draft 12 sub-steps);
2. the lookup records the step's tokens and proposes, for each row that sampled, the tokens after the latest earlier
   match of its suffix, n of them, capped at `hybrid.alpha` times the match length (a copy that has agreed for longer
   is trusted further: SuffixDecoding's rule);
3. a row takes the lookup's tokens when they reach past the base's (n > `hybrid.k`) and their first token is the
   base's first draft (the base confirms the copy resumes here: Strata's agreement gate; `hybrid.agree=off` drops
   it); otherwise it keeps the base's.

So a row drafts n > `hybrid.k` exactly when the lookup took it over: the draft policy (`std.spec.cost_k`) reads that
from `n_draft` and prices a wider verify step for it. Every draft is a deterministic function of the committed tokens
(the base drafts greedily), so both verifiers stay exact: greedy-exact rows, and rejection's one-hot law at each draft.
"""
from __future__ import annotations

import dataclasses

import torch
from holon.api import Ref


class Plugin:
    def register(self, regs) -> None:
        pass

    def build(self, ctx, target):
        opts = ctx.options.get("plugins", {})
        base = ctx.unit_class(Ref(str(opts.get("hybrid.base", "drafters.mtp@1"))))(ctx, target)
        lookup = ctx.unit_class(Ref(str(opts.get("hybrid.lookup", "drafters.ngram@1"))))(ctx, target)
        return HybridDrafter(ctx, base, lookup, int(opts.get("hybrid.k", 2)), int(opts.get("hybrid.alpha", 1)),
                             str(opts.get("hybrid.agree", "on")) != "off")


class HybridDrafter:
    def __init__(self, ctx, base, lookup, k: int, alpha: int, agree: bool = True) -> None:
        if getattr(base, "q_support", 0) or not hasattr(lookup, "propose"):
            raise ValueError("drafters.hybrid: the base must draft deterministically (no q_support) and the lookup "
                             "must propose (`propose`)")
        if not 1 <= k < ctx.options["max_draft_tokens"] or alpha < 1:
            raise ValueError(f"drafters.hybrid: hybrid.k {k} must be in 1 .. max_draft_tokens - 1 "
                             f"({ctx.options['max_draft_tokens']}) and hybrid.alpha {alpha} >= 1")
        self.base, self.lookup, self.k, self.alpha, self.agree = base, lookup, k, alpha, agree

    def substeps(self, k: int) -> list[int]:
        return self.base.substeps(min(k, self.k)) if hasattr(self.base, "substeps") else []

    def lookahead(self, k: int) -> int:
        return self.base.lookahead(min(k, self.k)) if hasattr(self.base, "lookahead") else 0

    def admit(self, slot: int, tokens: list[int]) -> None:
        for d in (self.base, self.lookup):
            if hasattr(d, "admit"):
                d.admit(slot, tokens)

    def run(self, ctx, h: torch.Tensor) -> None:
        plan = ctx.batch.plan
        if plan.draft_k > self.k:                       # the base sees at most its own k
            ctx = dataclasses.replace(ctx, batch=dataclasses.replace(
                ctx.batch, plan=dataclasses.replace(plan, draft_k=self.k)))
        self.base.run(ctx, h)
        proposed = self.lookup.propose(ctx)
        if proposed is None:
            return
        rows, drafts, n, match = proposed
        table = ctx.seq_table
        n = torch.minimum(n, self.alpha * match)
        width = drafts.shape[1]
        mine = table.draft_tokens[rows, :width]
        take = (n > self.k) & (table.n_draft[rows] > 0)
        if self.agree:
            take &= drafts[:, 0] == mine[:, 0]
        table.draft_tokens[rows, :width] = torch.where(take[:, None], drafts, mine)
        table.n_draft[rows] = torch.where(take, n, table.n_draft[rows])
