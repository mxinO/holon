"""A base drafter (by default the target's MTP head) with prompt lookup taking a row over when the reply is copying its
own context (docs/dev/v1-qwen4-lookup.md D1-D3): file rewrites, an agent's edit turns, quoted tool output.

Both drafters are other plugins' units (`hybrid.base`; the lookup is `drafters.ngram@1`'s), built here and run on every
step:
1. the base drafts at most `spec.k` tokens (the draft policy's narrow k: its view of the step's `draft_k` is capped
   there, so a wide verify step does not make an MTP head draft more sub-steps);
2. the lookup records the step's tokens and proposes, for each row that sampled, the tokens after the earlier position
   whose preceding tokens agree longest with the row's end (up to `MATCH`), n of them, at most that agreement (a copy
   that has agreed for longer is trusted further: SuffixDecoding's rule);
3. a row takes the lookup's tokens when they reach past the base's (n > k) and their first token is the base's first
   draft (the base confirms the copy resumes here: Strata's agreement gate; `hybrid.agree=off` drops it, for tests);
   otherwise it keeps the base's, at most k;
4. a taken-over row drafts all n only where the agreement is at least `WIDE` tokens, else k of them: in prose a shorter
   agreement's drafts are accepted for fewer than 3 tokens on average, and a wide step there costs more than it emits.

So a row drafts n > k exactly when the lookup took it over on a long agreement: the draft policy (`std.spec.cost_k`,
the same `spec.k`) reads that from `n_draft` and prices a wider verify step for it. A taken-over row's n may pass the
step's `draft_k` although the base writes state per draft (the core's `Drafter.run` rule): the drafts past the base's k
are the lookup's, which writes no state, and the base's next pass rewrites its state at every verified position. Every
draft is a deterministic function of the committed tokens (the base drafts greedily), so both verifiers stay exact:
greedy-exact rows, and rejection's one-hot law at each draft.
"""
from __future__ import annotations

import dataclasses

import torch
from holon.api import Ref

LOOKUP = "drafters.ngram@1"
MATCH = 16                  # the lookup's agreement counted to (its `ngram.max`): a copy, not a common phrase, wins
WIDE = 9                    # the agreement a taken-over row drafts past k from (below it: k of the lookup's tokens)
assert WIDE <= MATCH        # (the lookup counts agreements to MATCH, whatever `ngram.max` says: its site parameter)


class Plugin:
    def register(self, regs) -> None:
        pass

    def build(self, ctx, target):
        opts = ctx.options.get("plugins", {})
        try:
            k = int(opts.get("spec.k", 2))
        except ValueError:
            raise ValueError(f"drafters.hybrid: spec.k {opts['spec.k']!r} is one k (the narrow step's: "
                             "std.spec.cost_k), not a table") from None
        base = ctx.unit(Ref(str(opts.get("hybrid.base", "drafters.mtp@1"))), target=target)
        if ctx.options["max_draft_tokens"] <= k:          # no room past the base's drafts: the base alone
            return base
        lookup = ctx.unit(Ref(LOOKUP), target=target, n_max=MATCH)
        return HybridDrafter(base, lookup, k, str(opts.get("hybrid.agree", "on")) == "on")


class HybridDrafter:
    def __init__(self, base, lookup, k: int, agree: bool = True) -> None:
        if getattr(base, "q_support", 0) or k < 1:
            raise ValueError(f"drafters.hybrid: the base must draft deterministically (no q_support), spec.k {k} >= 1")
        if hooks := [h for d in (base, lookup) for h in ("rewind", "stats") if hasattr(d, h)]:
            raise ValueError(f"drafters.hybrid: the drafters it composes have hooks it does not forward: {hooks}")
        self.base, self.lookup, self.k, self.agree = base, lookup, k, agree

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
        if plan.draft_k > self.k:                       # the base sees at most its own k (StepContext is a dataclass)
            ctx = dataclasses.replace(ctx, batch=dataclasses.replace(
                ctx.batch, plan=dataclasses.replace(plan, draft_k=self.k)))
        self.base.run(ctx, h)
        proposed = self.lookup.propose(ctx)
        if proposed is None:
            return
        rows, drafts, n, match = proposed
        table, k = ctx.seq_table, self.k
        n = torch.minimum(n, match)
        mine, base_n = table.draft_tokens[rows, : drafts.shape[1]], table.n_draft[rows]
        take = n > k
        if self.agree:
            take &= (drafts[:, 0] == mine[:, 0]) & (base_n > 0)
        table.draft_tokens[rows, : drafts.shape[1]] = torch.where(take[:, None], drafts, mine)
        table.n_draft[rows] = torch.where(take, torch.where(match >= WIDE, n, k), base_n.clamp(max=k))
