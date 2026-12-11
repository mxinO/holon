"""Drafts per step by expected tokens per cost (docs/dev/v1-qwen4-lookup.md D4), for a drafter whose rows draft either
a narrow k (a base drafter's) or, where a lookup took them over on a long agreement, more (`drafters.hybrid`: n_draft
> k exactly then).

A step verifies the narrow width (1 + `spec.k`) or, with one running request that no logits processor constrains, the
wide one (1 + `max_draft_tokens`): wide when the request is copying — its last verified row drafted past k and
accepted every draft it verified, and its latest drafts (`n_draft`, n) are past k too — and they promise more tokens
per cost than narrow by 3%. (One such row is often a phrase that recurs, not a copy: at overlap depth 1 a wide step
after it finds the copy over about as often as not.) The tokens a width is expected to emit (accepted drafts and one
of the row's own):
- narrow: 1 + q + … + q^k, q the per-token continuation rate of lookup rows in n's bucket (< 6, < 12, else), from
  decayed counts of accepted drafts and of rows that stopped short, with a prior (Strata's rule,
  `engine/src/spec/draft_policy.cpp`: a geometric run's estimate);
- wide: p · (1 + q + … + q^min(wide − 1, n)) + (1 − p) · the narrow rows' running mean; p, the share of wide steps
  whose row still had the lookup's drafts when verified. The policy reads `n_draft` one step late at overlap depth 1
  (a copy may have ended there), and p charges that to the wide width; at depth 0 it stays 1.
`spec.cost` is the wide step's time over the narrow one's, with one running request (measured per card for a lock:
`holon_tools tune --spec-cost`; default 1 + 0.1 a token past the narrow width). Everything is learned from committed
outcomes only, so the widths a run picks, and its trace, repeat run to run (given its requests in order: what the
policy learns carries across them); and no width depends on the draws it is verified against. A verify step's tokens
are at most max_seqs narrow rows or one wide row (`verify_tokens`): the engine sizes what holds them by that.
"""
from __future__ import annotations

PRIOR_Q, PRIOR_N, DECAY = (0.75, 0.88, 0.93), 4.0, 0.97         # per bucket of n: < 6, < 12, else
PRIOR_P = 0.8                                                    # wide steps whose row still copied (weight PRIOR_N)
EMA, MARGIN = 0.05, 0.03


def _bucket(n: int) -> int:
    return 0 if n < 6 else 1 if n < 12 else 2


class Plugin:
    def register(self, regs) -> None:
        pass

    def build(self, ctx):
        opts = ctx.options.get("plugins", {})
        try:
            k = int(opts.get("spec.k", 2))
        except ValueError:
            raise ValueError(f"std.spec.cost_k: spec.k {opts['spec.k']!r} is one k (the narrow step's), not a table "
                             "(std.spec.fixed_k's)") from None
        drafts = ctx.options["max_draft_tokens"]
        k, wide = min(k, drafts), 1 + drafts if drafts > k else 0
        cost = float(opts.get("spec.cost") or (1 + 0.1 * (wide - 1 - k) if wide else 1))
        if k < 1 or cost <= 0:
            raise ValueError(f"std.spec.cost_k: spec.k {k} >= 1, spec.cost {cost} > 0")
        return CostK(k, wide, cost, ctx.options["max_seqs"])


class CostK:
    def __init__(self, k: int, wide: int, cost: float, max_seqs: int) -> None:
        self.narrow, self.wide, self.cost, self.max_seqs = k, wide, cost, max_seqs
        self.ok, self.bad = [0.0] * 3, [0.0] * 3     # per bucket: decayed accepted drafts, rows that stopped short
        self.hit = self.miss = 0.0                     # decayed wide steps whose row had / no longer had lookup drafts
        self.narrow_tokens = 1 + 0.6 * k               # what a narrow row emits, running mean
        self.copying = None                            # the sequence whose last verified row was a whole lookup copy
        self.counts = {"wide_rows": 0, "wide_misses": 0, "lookup_rows": 0}

    def q(self, n: int) -> float:
        b = _bucket(n)
        return (self.ok[b] + PRIOR_N * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + PRIOR_N)

    def run(self, n: int, width: int) -> float:
        q = self.q(n)
        return sum(q ** i for i in range(min(width - 1, n) + 1))

    def k(self, seqs) -> int:
        if (not self.wide or len(seqs) != 1 or seqs[0].constrained or (n := seqs[0].n_draft) <= self.narrow
                or self.copying is not seqs[0]):
            return self.narrow
        p = (self.hit + PRIOR_N * PRIOR_P) / (self.hit + self.miss + PRIOR_N)
        wide = p * self.run(n, self.wide) + (1 - p) * self.narrow_tokens
        return self.wide - 1 if wide / self.cost > self.run(n, 1 + self.narrow) * (1 + MARGIN) else self.narrow

    def ks(self) -> set[int]:
        """The k values this policy may answer (the engine captures a graph per verify width)."""
        return {self.narrow} | ({self.wide - 1} if self.wide else set())

    def verify_tokens(self) -> int:
        """A verify step's most tokens: every slot's narrow row, or one wide row."""
        return max(self.max_seqs * (1 + self.narrow), self.wide)

    def observe(self, seq, k: int, n_draft: int, n_accept: int) -> None:
        n = seq.n_draft                                # the drafts this step verified (the host copy is still theirs)
        self.copying = seq if n > self.narrow and n_accept >= min(k, n) else None
        if not min(k, n):
            return
        if k > self.narrow:
            self.hit, self.miss = DECAY * self.hit + (n > self.narrow), DECAY * self.miss + (n <= self.narrow)
            self.counts["wide_rows"] += 1
            self.counts["wide_misses"] += n <= self.narrow
        if n <= self.narrow:
            self.narrow_tokens += EMA * (n_accept + 1 - self.narrow_tokens)
            return
        b = _bucket(n)
        self.ok[b] = DECAY * self.ok[b] + n_accept
        self.bad[b] = DECAY * self.bad[b] + (n_accept < min(k, n))
        self.counts["lookup_rows"] += 1

    def stats(self) -> dict[str, int]:
        return dict(self.counts)
