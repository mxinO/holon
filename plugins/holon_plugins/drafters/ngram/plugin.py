"""Prompt lookup on the device (docs/dev/m04-spec.md §1, D7): drafts the tokens that followed the most recent earlier
occurrence of a request's last n tokens in its own history, n the longest that occurs, up to `ngram.max` and at least
`ngram.min` (plugin options; defaults 3 and 2). Agent turns resend their history, so tool output and code often repeat.

Each slot's history is a device row: the whole request at admission (prefix hits included), then every step's input
tokens and the token it sampled. Rejected drafts written past a row's accepted end are overwritten before they are
read (lookups read below the current length only). The lookup is fixed-shape over the whole row, so it runs inside
the step's graph; it writes no model state, so it drafts at the engine's maximum k on every step (`n_draft` 0 on a
miss), which lets the policy fall back to plain decoding and back.

`propose` is the lookup without the SeqTable writes, with each hit's match length (that n): `drafters.hybrid` builds
this drafter as a unit (`unit.drafters.ngram@1`, `ngram.max` 16 by default there) and combines its proposals with
another drafter's.
"""
from __future__ import annotations

import torch

from holon_plugins import host


class Plugin:
    def register(self, regs) -> None:
        host.require_c_toolchain()            # Triton's launchers need a C compiler (docs/dev/v1-pip.md D-H)
        regs.units.add("drafters.ngram", self.build)     # (a drafter composing this one's: drafters.hybrid)

    def build(self, ctx, target, n_max: int | None = None):
        """`n_max`: a composing drafter's agreement counted to (a unit's site parameter: it wins over `ngram.max`)."""
        opts = ctx.options.get("plugins", {})
        return NGramDrafter(ctx, int(n_max or opts.get("ngram.max", 3)), int(opts.get("ngram.min", 2)))


class NGramDrafter:
    def __init__(self, ctx, n_max: int, n_min: int) -> None:
        if not 1 <= n_min <= n_max:
            raise ValueError(f"ngram sizes {n_min}..{n_max}: need 1 <= min <= max")
        self.n_min, self.n_max, self.k = n_min, n_max, ctx.options["max_draft_tokens"]
        self.length = ctx.options["max_model_len"]
        self.history = ctx.static("drafter.ngram.history", (ctx.options["max_seqs"] + 1, self.length), torch.int64)
        self.history.fill_(-1)
        self.kernel = None                          # the search's Triton kernel where CUDA runs it
        if torch.device(ctx.device).type == "cuda":
            from . import kernel
            self.kernel = kernel
            return
        # the torch ops' constants: each position b's n_max tokens before it (index, and whether inside the row)
        self.pos = ctx.static("drafter.ngram.pos", (self.length,), torch.int64)
        self.j = ctx.static("drafter.ngram.j", (n_max,), torch.int64)
        self.back = ctx.static("drafter.ngram.back", (self.length, n_max), torch.int64)
        self.inside = ctx.static("drafter.ngram.inside", (self.length, n_max), torch.bool)
        self.pos.copy_(torch.arange(self.length))
        self.j.copy_(torch.arange(n_max))
        self.inside.copy_(self.pos[:, None] - 1 - self.j >= 0)
        self.back.copy_((self.pos[:, None] - 1 - self.j).clamp(min=0))

    def admit(self, slot: int, tokens: list[int]) -> None:
        row = torch.tensor(tokens[: self.length], dtype=torch.int64, pin_memory=self.history.is_cuda)
        self.history[slot].fill_(-1)
        self.history[slot, : len(row)].copy_(row, non_blocking=True)

    def run(self, ctx, h: torch.Tensor) -> None:
        if (recorded := self._record(ctx)) is not None:
            sampled, length = recorded
            drafts, n_draft, _ = self._lookup(sampled, length)
            ctx.seq_table.draft_tokens[sampled, : self.k] = drafts
            ctx.seq_table.n_draft[sampled] = n_draft

    def propose(self, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """`run` without the SeqTable writes: the slots that sampled (None: none did), their drafts, how many exist,
        and the match length (how many of the row's last tokens agree with those before the drafts, to `ngram.max`)."""
        if (recorded := self._record(ctx)) is None:
            return None
        sampled, length = recorded
        return sampled, *self._lookup(sampled, length)

    def _record(self, ctx) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Write the step's tokens into the history; the slots that sampled (None: none did) and their lengths."""
        dev, table = ctx.batch.dev, ctx.seq_table
        rows = torch.repeat_interleave(torch.arange(len(dev.slots), device=dev.slots.device), dev.query_start.diff(),
                                       output_size=dev.input_ids.shape[0])        # a known size: no host sync
        self.history[dev.slots[rows], dev.positions] = dev.input_ids          # the step's inputs at their positions
        sampled = dev.slots[dev.logits_rows]
        if not len(sampled):
            return None
        if bool((ctx.batch.plan.n_logits > 1).any()):                         # verify rows: one entry each
            sampled = dev.slots
        end = table.num_computed[sampled].clamp(max=self.length - 1)          # the new last token's position
        self.history[sampled, end] = table.last_token[sampled]
        return sampled, end + 1

    def _lookup(self, slots: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per history row of `slots` [R] with `length` [R] tokens: the k tokens after the earlier position b whose
        preceding tokens agree longest with the row's last ones (at least `ngram.min`, counted to `ngram.max`; the
        latest of equals: the latest occurrence of the longest suffix n-gram), how many of them exist, and that
        agreement (0: no match). The kernel and the drafts read the rows in place (no whole-row copy: a row is up to
        `max_model_len` tokens); the torch path gathers them."""
        r, span = len(slots), self.length
        if self.kernel is not None:
            best = self.kernel.longest(self.history, slots, length, self.n_max)
        else:
            hist = self.history[slots]                                                      # [R, L]
            tail = hist.gather(1, (length[:, None] - 1 - self.j).clamp(min=0))             # the row's end, backwards
            before = hist.gather(1, self.back.view(1, -1).expand(r, -1)).view(r, span, -1)  # [R, L, M]: before each b
            same = (before == tail[:, None, :]) & self.inside & (self.j < length[:, None])[:, None, :]
            agree = same.to(torch.int64).cumprod(-1).sum(-1)
            best = torch.where(self.pos < length[:, None], agree * span + self.pos, -1).amax(1)   # longest, then latest
        begin, m = best % span, best // span
        found = m >= self.n_min
        cols = (begin[:, None] + torch.arange(self.k, device=begin.device)).clamp(max=span - 1)
        drafts = self.history[slots[:, None], cols]
        n_draft = torch.where(found, (length - begin).clamp(min=0, max=self.k), 0)
        return torch.where(found[:, None], drafts, 0), n_draft, torch.where(found, m, 0)
