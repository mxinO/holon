"""Sampling oracle: the exact distribution the default sampler draws from, per row, in float64.

Semantics: logits / temperature → top-k (keep the k largest) → top-p (keep the smallest prefix of the remaining,
renormalized distribution whose mass reaches p; the most likely token always stays) → min-p (drop tokens whose
probability is below min_p × the largest). Temperature 0 is greedy, and so is any below `GREEDY_BELOW`; one above
`HOTTEST` is taken as it.
"""
from __future__ import annotations

import torch
from holon.api import SamplingParams

# Temperatures below this are greedy (as 0; NaN too). Below it, logits / T could overflow fp32 (|logit| > 3e38 · T:
# T 1e-38 made whole rows NaN); at it, any logit below 3e33 scales finite, and a token 17 · T (1.7e-4) under the top
# logit already holds under 2^-24 of the top's mass, the draw's resolution; all the tokens further down hold under it
# together beyond (17 + ln V) · T (≈ 30 · T at a 250K vocabulary): only logits that near (or tied) could tell sampling
# from the argmax.
GREEDY_BELOW = 1e-5
# Temperatures above this, the largest finite fp32 (the sampler holds them in fp32), are taken as it: an infinite one
# made a masked logit's -inf / T NaN (a constrained row's law NaN, a masked token drawn), and 1e300 did not fit.
HOTTEST = float(torch.finfo(torch.float32).max)


def probs(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """Distribution over the vocabulary for one row of logits [V]."""
    x = logits.double()
    if not p.temperature >= GREEDY_BELOW:              # (NaN too, as `Sampler.admit`)
        return torch.nn.functional.one_hot(x.argmax(), x.numel()).double()
    x = x / min(p.temperature, HOTTEST)
    keep = torch.ones_like(x, dtype=torch.bool)
    order = x.argsort(descending=True)
    if p.top_k > 0:
        keep[order[p.top_k:]] = False
    q = torch.where(keep, x, float("-inf")).softmax(-1)
    if p.top_p < 1:
        sorted_q = q[order]
        drop = sorted_q.cumsum(-1) - sorted_q > p.top_p
        keep[order[drop]] = False
    if p.min_p > 0:
        keep &= q >= p.min_p * q.max()
    return torch.where(keep, x, float("-inf")).softmax(-1)
