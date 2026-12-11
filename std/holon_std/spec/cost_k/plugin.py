"""Drafts per step by expected tokens per cost (docs/dev/v1-qwen4-lookup.md D4), for a drafter whose rows draft either
a narrow k (a base drafter's) or, where a lookup took them over, more (`drafters.hybrid`: n_draft > k exactly then).

Each step picks a verify width among the narrow one (1 + `spec.k`) and the wide ones `spec.cost` prices, maximizing
Σ_rows E_row(width) / cost(width, rows); a wide width must beat the narrow one by `spec.margin`. A row's E is the tokens
it is expected to emit (its accepted drafts and one of its own), from its latest `n_draft` (known one step late):
- a narrow row (n_draft ≤ k): the running mean of what narrow rows emitted (an EMA, prior 1 + 0.6·k);
- a lookup row (n_draft = n > k): 1 + q + … + q^min(width − 1, n), q the per-token continuation rate of lookup rows
  in n's bucket (< 6, < 12, else), from decayed counts of accepted drafts and of rows that stopped short, with a prior
  (Strata's rule, `engine/src/spec/draft_policy.cpp`: a geometric run's estimate).
Costs are relative to the narrow step at the same number of rows (`spec.cost`, measured per card for a lock; without
it, the widest width at a linear shape in the step's tokens). Everything is learned from committed outcomes only, so
the widths a run picks, and its trace, repeat run to run; and no width depends on the draws it is verified against.
"""
from __future__ import annotations

PRIOR_Q, PRIOR_N, DECAY = (0.75, 0.88, 0.93), 4.0, 0.97         # per bucket of n: < 6, < 12, else
EMA = 0.05


def _bucket(n: int) -> int:
    return 0 if n < 6 else 1 if n < 12 else 2


def _costs(spec: str, narrow: int, widest: int, seqs: int) -> list[tuple[int, dict[int, float]]]:
    """`spec.cost` as [(from rows, {width: ratio})] in rows order; the default prices the widest width by a linear
    shape of the step's tokens (1 + 0.35 a token past the first)."""
    if not spec:
        shape = lambda t: 1 + 0.35 * (t - 1)                                             # noqa: E731
        return [(rows, {widest: shape(widest * rows) / shape(narrow * rows)}) for rows in range(1, seqs + 1)]
    table = []
    for item in spec.split(","):
        rows, _, ws = item.partition(":")
        table.append((int(rows), {int(w): float(c) for w, c in (x.split("=") for x in ws.split("/"))}))
    table.sort()
    if table[0][0] != 1 or any(w <= narrow or c <= 0 for _, ws in table for w, c in ws.items()):
        raise ValueError(f"spec.cost {spec!r}: a table from 1 running request on, widths past 1 + spec.k, ratios > 0")
    return table


class Plugin:
    def register(self, regs) -> None:
        pass

    def build(self, ctx):
        opts = ctx.options.get("plugins", {})
        k = int(opts.get("spec.k", 2))
        widest = 1 + ctx.options["max_draft_tokens"]
        costs = _costs(str(opts.get("spec.cost", "")), 1 + k, widest, ctx.options["max_seqs"])
        return CostK(k, costs, float(opts.get("spec.margin", 0.03)), widest)


class CostK:
    def __init__(self, k: int, costs: list[tuple[int, dict[int, float]]], margin: float, widest: int) -> None:
        if k < 1 or any(w > widest for _, ws in costs for w in ws):
            raise ValueError(f"spec.k {k} >= 1 and spec.cost's widths at most 1 + max_draft_tokens ({widest})")
        self.narrow, self.costs, self.margin = k, costs, margin
        self.ok, self.bad = [0.0] * 3, [0.0] * 3     # per bucket: decayed accepted drafts, rows that stopped short
        self.narrow_tokens = 1 + 0.6 * k               # what a narrow row emits, running mean
        self.counts = {"wide_rows": 0, "lookup_rows": 0}

    def q(self, n: int) -> float:
        b = _bucket(n)
        return (self.ok[b] + PRIOR_N * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + PRIOR_N)

    def expected(self, n: int, width: int) -> float:
        if n <= self.narrow:
            return self.narrow_tokens
        q = self.q(n)
        return sum(q ** i for i in range(min(width - 1, n) + 1))

    def k(self, seqs) -> int:
        lookups = [s.n_draft for s in seqs if s.n_draft > self.narrow]
        if not lookups:
            return self.narrow
        rows = len(seqs)
        ratios = next(ws for at, ws in reversed(self.costs) if rows >= at)
        others = (len(seqs) - len(lookups)) * self.narrow_tokens
        best, k = (others + sum(self.expected(n, 1 + self.narrow) for n in lookups)) * (1 + self.margin), self.narrow
        for width, cost in sorted(ratios.items()):
            score = (others + sum(self.expected(n, width) for n in lookups)) / cost
            if score > best:
                best, k = score, width - 1
        return k

    def ks(self) -> set[int]:
        """The k values this policy may answer (the engine captures a graph per verify width)."""
        return {self.narrow} | {w - 1 for _, ws in self.costs for w in ws}

    def observe(self, seq, k: int, n_draft: int, n_accept: int) -> None:
        tested = min(k, seq.n_draft)          # the drafts this step verified (`seq.n_draft` is still theirs)
        if not tested:
            return
        self.counts["wide_rows"] += k > self.narrow
        if seq.n_draft <= self.narrow:
            self.narrow_tokens += EMA * (n_accept + 1 - self.narrow_tokens)
            return
        b = _bucket(seq.n_draft)
        self.ok[b] = DECAY * self.ok[b] + n_accept
        self.bad[b] = DECAY * self.bad[b] + (n_accept < tested)
        self.counts["lookup_rows"] += 1

    def stats(self) -> dict[str, int]:
        return dict(self.counts)
