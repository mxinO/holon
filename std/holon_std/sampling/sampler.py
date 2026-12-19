"""Default sampler: vectorized over rows, with per-slot parameters held in device tensors.

Random draws are counter-based: one uniform per row, a hash of (seed, position), picks the token by inverse CDF
over the row's (filtered) distribution. A request's samples therefore depend on neither batching nor preemption,
there is no generator state, and the step is capturable in a graph. Semantics: `reference.probs`. Each row takes its
own path: greedy rows the argmax; plain rows (no top-k, top-p or min-p) the softmax in vocabulary order, beside a
filtered row too; filtered rows the sorted distribution.

Resolution: the uniform has 24 bits and the CDF is an fp32 cumulative sum, so tokens are drawn with their oracle
probability up to about 1e-7 absolute (one fp32 step of the running sum); rarer tokens may be over- or under-drawn.

A step's sampled rows take one softmax in vocabulary order (torch's softmax runs one CTA per row, so the rows of one
call run side by side). Filtered rows are then filtered a chunk at a time, about `ELEMENTS` logits a chunk (4 rows of a
152K–248K vocabulary; 16 in a decode-only step, more where `ELEMENTS` alone gives more; a drafter's narrow rows all at
once): the sort by logit, the scans and the draw. A row's softmax, sort, cumulative sums and the total that renormalizes
it are per row (the total is the row scan's last sum: torch's `sum` rounds by the call's row count), so the draws and
the laws are the whole batch's, bit for bit, and the step's peak holds its softmax and a chunk's sort, not every row's
sort (a 4-row verify of 64 sequences over a 248K vocabulary sorts 256 rows: ≈ 0.75 GB of keys and indices; 16 rows a
chunk held ≈ 0.2 GB of a verify tail's graph pool on a 24 GB card).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from holon.api import SampleOut, SamplingParams

from .reference import GREEDY_BELOW, HOTTEST

_M32 = 0xFFFFFFFF
ELEMENTS = 1_000_000            # logits per chunk of sampled rows (each vocabulary-wide temporary ≈ 4 MB)
DECODE = 16                     # a decode-only step's cap on the rows of 4 × `ELEMENTS` logits (`_chunk`)
ALIGN = 4                       # rows: a chunk's slice of a per-row fp32 vector starts 16-byte aligned (`kernel.draw`)


def _chunk(width: int, decode: bool = False) -> int:
    """Sampled rows per chunk at a row width: `ELEMENTS` logits, in whole multiples of `ALIGN` rows. A decode-only
    step (one logits row per sequence) takes up to 4 × `ELEMENTS` logits, capped at `DECODE` rows where `ELEMENTS`
    alone gives fewer (28 rows at 32K): torch's softmax runs one CTA per row, and 4-row chunks cost a 64-row decode
    step ≈ 3%; a verify tail's graph keeps the small chunk."""
    # (graphs share one pool: an engine that drafts at max_seqs > 4 can make its decode chunk the pool's peak)
    rows = max(ALIGN, ELEMENTS // width // ALIGN * ALIGN)
    return max(rows, min(DECODE, 4 * ELEMENTS // width // ALIGN * ALIGN)) if decode else rows


def _mix32(x: torch.Tensor) -> torch.Tensor:
    """A 32-bit integer hash (lowbias32) on int64 tensors holding values below 2**32."""
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def uniform(seeds: torch.Tensor, positions: torch.Tensor, stream: int = 0) -> torch.Tensor:
    """One uniform in (0, 1) per row, a pure function of (seed, position, stream); stream 0 is the sampler's own
    draw, other streams are independent ones (e.g. a speculative verifier's acceptance coins)."""
    h = _mix32(seeds & _M32) ^ (seeds >> 32 & _M32) ^ _mix32(positions & _M32)
    if stream:
        h = h ^ _mix32(torch.full_like(positions, (0x9E3779B9 * stream) & _M32))
    h = _mix32(h)
    return (((h >> 8).float() + 0.5) * 2.0**-24).clamp_(max=1 - 2.0**-24)    # the top value rounds to 1.0 in fp32


Scan = Callable[[torch.Tensor], torch.Tensor]       # a row scan: q [R, V] -> its cumulative sums


def _cumsum(q: torch.Tensor) -> torch.Tensor:
    return q.cumsum(-1)


def _softmax(logits: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Logits rows [R, V] at temperatures `t` (greedy rows' at 1) as probabilities in vocabulary order, in one call:
    torch's softmax runs one CTA per row, so the step's rows run side by side (a 4-row call costs about what a 16-row
    one does), and a row's bits are its own."""
    return (logits / torch.where(t == 0, 1.0, t)[:, None]).softmax(-1)


def _filter(q: torch.Tensor, logits: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, min_p: torch.Tensor,
            filtered: torch.Tensor, cumsum: Scan = _cumsum) -> tuple[torch.Tensor, torch.Tensor]:
    """(kept mass, token order) of probability rows q [n, V] of `logits`: a filtered row sorted by logit (the
    reference's order: distinct logits whose probabilities round equal stay apart), with what top-k, then top-p (of
    the top-k mass) and min-p drop at 0, not renormalized; any other row sorts by its index (order the identity) and
    keeps q, bit for bit."""
    rank = torch.arange(q.shape[-1], device=q.device)[None, :]
    keys, order = torch.where(filtered[:, None], logits, -rank.float()).sort(-1, descending=True)
    kept = torch.gather(q, -1, order, out=keys)
    kept.masked_fill_((top_k[:, None] > 0) & (rank >= top_k[:, None]), 0.0)
    c = cumsum(kept)
    drop = ((top_p[:, None] < 1) & (c - kept > top_p[:, None] * c[:, -1:])) | (kept < min_p[:, None] * kept[:, :1])
    return kept.masked_fill_(drop, 0.0), order


def draw(q: torch.Tensor, u: torch.Tensor, cumsum: Scan = _cumsum) -> torch.Tensor:
    """Inverse CDF: the first index with mass whose cumulative mass exceeds u × total, else (the target an ulp above
    every one) the last index with mass. Defined on any fp32 sums: a tree scan's are not monotone where q is zero, and
    a token without mass is never drawn (docs/dev/v1-sampling-scan.md D1)."""
    c, mass = cumsum(q), q > 0
    hit = (c > (u * c[:, -1])[:, None]) & mass
    last = q.shape[-1] - 1 - mass.flip(-1).byte().argmax(-1)
    return torch.where(hit.any(-1), hit.byte().argmax(-1), last)                 # (argmax: the first maximum)


class Sampler:
    def __init__(self, max_seqs: int, device: torch.device) -> None:
        self.temperature = torch.zeros(max_seqs, dtype=torch.float32, device=device)
        self.top_k = torch.zeros(max_seqs, dtype=torch.int64, device=device)
        self.top_p = torch.ones(max_seqs, dtype=torch.float32, device=device)
        self.min_p = torch.zeros(max_seqs, dtype=torch.float32, device=device)
        self.seed = torch.zeros(max_seqs, dtype=torch.int64, device=device)
        self.filtered = torch.zeros(max_seqs, dtype=torch.bool, device=device)     # top-k, top-p or min-p set
        # Host mirrors decide which work a step needs (shapes and branches stay host-side).
        self._greedy = np.ones(max_seqs, dtype=bool)
        self._filtered = np.zeros(max_seqs, dtype=bool)
        self._logprobs = np.full(max_seqs, -1, dtype=np.int64)     # -1: no logprobs
        # a row's CDF and draw: torch's sequential scan on the CPU, ours on CUDA (each row's bits independent of the
        # rows beside it; the same draw rule)
        self._cumsum, self._draw = _cumsum, draw
        if torch.device(device).type == "cuda":
            from . import kernel
            self._cumsum, self._draw = kernel.cumsum, kernel.draw

    def admit(self, slot: int, params: SamplingParams) -> None:
        if params.seed is None:
            raise ValueError("the engine gives every request a concrete seed")
        t = min(params.temperature, HOTTEST) if params.temperature >= GREEDY_BELOW else 0.0    # (too cold: greedy)
        self.temperature[slot], self.top_k[slot] = t, params.top_k
        self.top_p[slot], self.min_p[slot] = params.top_p, params.min_p
        self.seed[slot] = params.seed
        self._greedy[slot] = t == 0
        self._filtered[slot] = self.filtered[slot] = params.top_k > 0 or params.top_p < 1 or params.min_p > 0
        self._logprobs[slot] = -1 if params.logprobs is None else params.logprobs

    def _filters(self, r: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.top_k[r], self.top_p[r], self.min_p[r], self.filtered[r]

    def variant(self, slots: np.ndarray) -> tuple:
        if self._greedy[slots].all():
            return ("greedy", int(self._logprobs[slots].max()))
        return ("sample", bool(self._filtered[slots].any()), int(self._logprobs[slots].max()))

    def distribution(self, logits: torch.Tensor, ctx, rows: torch.Tensor | None = None) -> torch.Tensor:
        """The probabilities `sample` draws each logits row from, in vocabulary order [R, V] (greedy rows: one-hot at
        the argmax); `rows`: which of the step's logits rows `logits` holds (default: all, in order)."""
        plan, dev = ctx.batch.plan, ctx.batch.dev
        slots = plan.slots[plan.n_logits > 0]
        rows = dev.slots[dev.logits_rows if rows is None else dev.logits_rows[rows]]
        if self._greedy[slots].all():
            return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        out = _softmax(logits, self.temperature[rows])
        filtered = self._filtered[slots].any()
        n = _chunk(logits.shape[-1], bool((plan.n_logits <= 1).all()))
        for a in range(0, len(logits), n):              # (a chunk of rows at a time: the same rows, bit for bit)
            r, o = rows[a:a + n], out[a:a + n]
            if filtered:                                # filters drop mass: renormalize what is left
                q, order = _filter(o, logits[a:a + n], *self._filters(r), self._cumsum)
                o.scatter_(-1, order, torch.where(self.filtered[r][:, None], q / self._cumsum(q)[:, -1:], q, out=q))
            greedy = torch.zeros_like(o).scatter_(-1, logits[a:a + n].argmax(-1, keepdim=True), 1.0)
            o.copy_(torch.where((self.temperature[r] == 0)[:, None], greedy, o))
        return out

    def uniform(self, ctx, stream: int = 0) -> torch.Tensor:
        """Per logits row, the uniform of stream `stream` at the position of the token it draws."""
        dev = ctx.batch.dev
        return uniform(self.seed[dev.slots[dev.logits_rows]], dev.positions[dev.logits_index].long() + 1, stream)

    def logprobs(self, logits: torch.Tensor, tokens: torch.Tensor, ctx) -> SampleOut:
        """`tokens` with the logprobs the step's requests asked for (none asked: tokens alone)."""
        plan = ctx.batch.plan
        k = int(self._logprobs[plan.slots[plan.n_logits > 0]].max())
        if k < 0:
            return SampleOut(tokens)
        logprobs = logits.log_softmax(-1)
        top = logprobs.topk(max(k, 1))
        return SampleOut(tokens, logprobs.gather(-1, tokens[:, None])[:, 0], top.indices, top.values)

    def sample(self, logits: torch.Tensor, ctx) -> SampleOut:
        plan, dev = ctx.batch.plan, ctx.batch.dev
        slots = plan.slots[plan.n_logits > 0]           # host mirror: which work this step needs
        rows = dev.slots[dev.logits_rows]                # device: parameter rows (graph-capturable)
        tokens = logits.argmax(-1)
        if not self._greedy[slots].all():
            filtered = self._filtered[slots].any()
            u = uniform(self.seed[rows], dev.positions[dev.logits_index].long() + 1)   # at the token being drawn
            q = _softmax(logits, self.temperature[rows])
            if not filtered:
                drawn = self._draw(q, u)                # (one call: a row's draw is its own)
            else:
                drawn = torch.empty_like(tokens)
                n = _chunk(logits.shape[-1], bool((plan.n_logits <= 1).all()))
                for a in range(0, len(logits), n):      # (a chunk of rows at a time: the same draws, bit for bit)
                    kept, order = _filter(q[a:a + n], logits[a:a + n], *self._filters(rows[a:a + n]), self._cumsum)
                    drawn[a:a + n] = order.gather(-1, self._draw(kept, u[a:a + n])[:, None])[:, 0]
            del q
            t = self.temperature[rows]
            tokens = torch.where(t == 0, tokens, drawn)
        k = int(self._logprobs[slots].max())
        if k < 0:
            return SampleOut(tokens)
        logprobs = logits.log_softmax(-1)
        top = logprobs.topk(max(k, 1))
        return SampleOut(tokens, logprobs.gather(-1, tokens[:, None])[:, 0], top.indices, top.values)


class Plugin:
    """The `sampler` slot's plugin: creates one sampler per engine."""

    def register(self, regs) -> None:
        pass

    def sampler(self, max_seqs: int, device: torch.device) -> Sampler:
        return Sampler(max_seqs, device)
