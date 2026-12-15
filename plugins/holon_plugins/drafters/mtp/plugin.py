"""Drafts with the target checkpoint's multi-token-prediction head (docs/dev/m04-spec.md D2, D3): whatever head the
target's
model plugin declares as `draft_head("mtp")`, built as the auxiliary model "mtp" (its KV under `mtp.kv`).

Pairing (llama.cpp's): the head's row at position p takes the token at p and the target's final-norm hidden of p − 1,
so every head KV entry depends only on tokens ≤ p and prefix-cached pages share safely. A head whose `carries` is
"residual" (e.g. `std.spec.mtp_hc_head@1`, FN D9) takes the trunk's residual itself (`ModelSpec.residual`'s width and
dtype) instead of its final norm, returns its own, and maps it for the `lm_head` by its `out`; its token embedding is
the target embed's `inner` when it wraps one (`std.hyper.expand@1`'s, before the repeat into streams). The head's
weights are the target checkpoint's, or with the plugin option `mtp.path` a file of their own (e.g. Strata's MTP
pack). After each step `run`:

1. runs the head over every token of the step (its KV), each token paired with its predecessor's hidden — inside the
   step, the previous row; for a row's first token, the hidden carried from the slot's last step if it was the
   position before, else zeros (a prefix hit's first token: costs acceptance, not correctness);
2. carries, per slot, the hidden of the row's last committed token (a verify row: the last accepted one);
3. for the rows that sampled, drafts k tokens greedily by k one-row sub-steps: the first pairs the new last token with
   that hidden, each next one its own draft with the head's previous output.

On CUDA the pairing, the carry and each draft's argmax with its store run as our Triton kernels (kernel.py), bitwise
the torch ops they replace.

A draft vocabulary (docs/dev/v1-draft-start.md D3; `mtp.vocab = "<sha16>"`, the file `vocab/<sha16>.json` the tools
count from the target's own greedy emissions, and `mtp.vocab_min`): the drafts come from the file's ids counted at
least `mtp.vocab_min` times. The drafter gathers the target head's rows for them from the checkpoint (the weight map's
literal rule for `lm_head.weight`: every part whose first dimension is the vocabulary, one-element parts as they are)
into a head of N rows of the target's own `lm_head` unit (float32 logits, the same kernel as the full head), and maps
each draft's argmax back through the ids: ascending, so the first maximum is the full head's tie-break restricted to
the subset. Lossless as the full head is (a draft only sets how many tokens a pass accepts); a token outside the set is
never drafted. Unset: the full head.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import pathlib

import torch
from holon.api import QTensor

from holon_plugins import host

NAMESPACE = "mtp"
HOW = ("pass --plugin-options mtp.path=<file> (`holon serve` names the file a lock needs), or --max-draft-tokens 0")
VOCABS = pathlib.Path(__file__).with_name("vocab")            # the shipped draft vocabularies, `<sha16>.json`
MAKE = ("count one with `python -m holon_tools draft-vocab <model>`, then ship it with `python -m holon_tools "
        "draft-vocab <sha16>.json --ship`; or unset mtp.vocab (the full head)")


class Plugin:
    def register(self, regs) -> None:
        host.require_c_toolchain()            # Triton's launchers need a C compiler (docs/dev/v1-pip.md D-H)
        regs.units.add("drafters.mtp", self.build)       # (a drafter composing this one's: drafters.hybrid)

    def build(self, ctx, target):
        spec = target.draft_head(NAMESPACE)
        if spec is None:
            raise ValueError("drafters.mtp: the target's checkpoint declares no MTP draft head")
        ids = subset(ctx.options.get("plugins", {}), target.spec.vocab)          # refused before the head loads
        path = ctx.options.get("plugins", {}).get("mtp.path")
        if path and not os.path.isfile(path):
            raise FileNotFoundError(f"drafters.mtp: no MTP pack {path} (mtp.path): {HOW}")
        tensors = ctx.weight_source(path).tensors() if path else target.tensors()
        try:
            head = ctx.aux_model(NAMESPACE, spec, tensors)
        except Exception as e:              # the same type: its failure kind (a resolver's: no start would serve)
            if path:                        # (any cause: binding the head's state and building it fail here too)
                raise type(e)(f"drafters.mtp: the MTP head did not load from {path} ({e}); a head file must match "
                              f"the model's own form; {HOW}") from e
            raise type(e)(f"drafters.mtp: the MTP head did not load from the model's files ({e}), and no pack of its "
                          f"own is named (mtp.path): a lock drafting from one records it under its [sources] as "
                          f"`mtp.path` (the lock `holon serve` named at start); {HOW}") from e
        return MTPDrafter(ctx, target, head, ids)


def subset(options, vocab: int) -> list[int] | None:
    """The draft vocabulary's ids (ascending) the options select, or None (`mtp.vocab` unset: the full head)."""
    digest = str(options.get("mtp.vocab", "")).strip()
    if not digest:
        return None
    path = VOCABS / f"{digest}.json"
    if not path.is_file():
        raise ValueError(f"drafters.mtp: no draft vocabulary {digest} (mtp.vocab) in {VOCABS}: {MAKE}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()[:16] != digest:
        raise ValueError(f"drafters.mtp: {path.name} does not hash to its name (edited by hand?): {MAKE}")
    d = json.loads(data)
    if d["vocab"] != vocab:
        raise ValueError(f"drafters.mtp: draft vocabulary {digest} was counted on {d['model']} over {d['vocab']} "
                         f"tokens; this target has {vocab}: {MAKE}")
    least = int(options.get("mtp.vocab_min", 1))
    ids = [i for i, n in zip(d["ids"], d["counts"], strict=True) if n >= least]
    if not ids or any(b <= a for a, b in itertools.pairwise(ids)) or ids[0] < 0 or ids[-1] >= vocab:
        raise ValueError(f"drafters.mtp: draft vocabulary {digest} at mtp.vocab_min {least}: {len(ids)} ids, which "
                         f"must be ascending, unique and below {vocab}: {MAKE}")
    return ids


def subset_head(ctx, target, ids: list[int]) -> torch.nn.Module:
    """The target's own head over the rows `ids`: its `lm_head` unit built with N rows (on `meta`), the checkpoint's
    rows gathered into it (a quantized tensor adopted, its parts by row, the extents dropped; a dense one in the
    engine's dtype), its kernel bound. Its logits are the full head's at its rows bitwise where the kernel picks the
    same path for N rows of output as for the full V at each activation row count: `kernels.ggml_cuda`'s `mmvq_rows`
    is llama.cpp's threshold unless the class has a `CROSSOVER` entry for this shape, keyed on `out`, which an N-row
    head would not share (lossless still: verification is greedy; only the bitwise equality goes)."""
    spec, ref = target.spec, target.spec.lm_head
    weights = spec.weights
    rule = next((r for r in weights.rules if r.target == "lm_head.weight" and "{" not in r.pattern), None)
    if dict(ref.params).get("tied") or rule is None or rule.transform:
        raise ValueError("drafters.mtp: mtp.vocab needs an output head of the target's own, read as stored (a weight "
                         f"rule for lm_head.weight without a transform; tied: {dict(ref.params).get('tied', False)})")
    w = next((t for name, t in target.tensors() if name.removeprefix(weights.root) == rule.pattern), None)
    if w is None:
        raise ValueError(f"drafters.mtp: mtp.vocab: the checkpoint holds no {rule.pattern} (a tied head)")
    at = torch.tensor(ids)
    with torch.device("meta"):
        head = ctx.unit(ref, vocab=len(ids), hidden=spec.hidden, embed=None)
    if isinstance(w, QTensor):
        parts = {}
        for role, p in w.parts.items():
            if p.dim() and p.shape[0] == spec.vocab:
                parts[role] = p[at.to(p.device)]
            elif p.numel() == 1:
                parts[role] = p
            else:
                raise ValueError(f"drafters.mtp: mtp.vocab: {rule.pattern}'s part {role} {tuple(p.shape)} is neither "
                                 f"per row of the {spec.vocab} nor one value")
        if not head.adopt_weights(ctx, "weight", QTensor(w.layout, (len(ids), *w.logical_shape[1:]), parts)):
            raise ValueError(f"drafters.mtp: mtp.vocab: the head cannot read {rule.pattern}'s layout {w.layout}")
    else:
        head.weight = torch.nn.Parameter(w[at.to(w.device)].to(ctx.device, ctx.dtype), requires_grad=False)
    head.bind_kernels(ctx)
    return head.eval()


class MTPDrafter:
    def __init__(self, ctx, target, head, ids: list[int] | None = None) -> None:
        self.head = head
        self.embed, self.norm, self.lm_head = (target.shared(n) for n in ("embed", "norm", "lm_head"))
        self.ids = None                             # a draft vocabulary's ids: a draft is ids[the subset's argmax]
        if ids is not None:
            self.lm_head = subset_head(ctx, target, ids)
            self.ids = ctx.static("drafter.mtp.vocab", (len(ids),), torch.int64)
            self.ids.copy_(torch.tensor(ids))
        self.residual = getattr(head, "carries", "norm") == "residual"
        self.out = head.out if self.residual else (lambda x: x)
        if self.residual:
            self.embed = getattr(self.embed, "inner", self.embed)
        r = target.spec.residual
        width, dtype = ((r.width, getattr(torch, r.dtype)) if self.residual and r is not None
                        else (target.spec.hidden, ctx.dtype))
        slots = ctx.options["max_seqs"] + 1
        self.dtype = ctx.dtype                      # what the head's predecessor hiddens are cast to
        self.front = str(ctx.options.get("plugins", {}).get("mtp.front", "on")) != "off"
        self.carry = ctx.static("drafter.mtp.carry", (slots, width), dtype)          # per slot: a hidden ...
        self.carry_at = ctx.static("drafter.mtp.carry_at", (slots,), torch.int64)    # ... and its position
        self.carry_at.fill_(-1)
        self.kernel = None                          # the glue's Triton kernels where CUDA runs them
        if torch.device(ctx.device).type == "cuda":
            from . import kernel
            self.kernel = kernel

    def substeps(self, k: int) -> list[int]:
        return [1] * k

    def lookahead(self, k: int) -> int:
        return k

    def admit(self, slot: int, tokens: list[int]) -> None:
        self.carry_at[slot] = -1                    # nothing carried for the new owner

    def run(self, ctx, h: torch.Tensor) -> None:
        dev, table, plan = ctx.batch.dev, ctx.seq_table, ctx.batch.plan
        view = ctx.view(NAMESPACE)
        hn = h if self.residual else self.norm(h)                        # what the head takes, of every step token
        first = dev.query_start[:-1]
        slots = dev.slots
        # each token's predecessor in its row, in the model's dtype (the head casts it so first: half a float32
        # residual's bytes in a prompt step's peak) …
        prev = torch.empty(hn.shape, dtype=self.dtype, device=hn.device)
        if self.kernel is not None:                                      # (one launch, bitwise the ops below)
            self.kernel.pair(hn, prev, self.carry, self.carry_at, dev.positions, dev.query_start, slots)
        else:
            prev[1:] = hn[:-1]
            start = dev.positions[first]                                 # a request's first token carries nothing
            carried = self.carry[slots] * ((self.carry_at[slots] == start - 1) & (start > 0))[:, None]
            prev[first] = carried.to(prev.dtype)                         # … or the slot's carried hidden
        # the head's KV for the step's tokens: its state writes only where the head has them (nothing reads its output
        # here), else its whole forward; `mtp.front=off` runs the whole forward
        write = getattr(self.head, "write_kv", None) if self.front else None
        (write or self.head)(self.embed(dev.input_ids), prev, view)
        verify = bool((plan.n_logits > 1).any())
        if self.kernel is not None:
            self.kernel.commit(hn, self.carry, self.carry_at, dev.positions, dev.query_start, slots,
                               table.n_accept if verify else None)
        else:
            last = first + table.n_accept[slots] if verify else dev.query_start[1:] - 1
            self.carry[slots] = hn[last]
            self.carry_at[slots] = dev.positions[last]
        sampled = dev.slots[dev.logits_rows] if not verify else slots
        k = plan.draft_k
        if not k or not len(dev.logits_rows):
            table.n_draft.index_fill_(0, sampled, 0)
            return
        x, token = self.carry[sampled], table.last_token[sampled]
        for i in range(k):
            sub = view.substep(1, i)
            x = self.head(self.embed(token), x, sub)
            logits = self.lm_head(self.out(x))
            if self.kernel is not None:                                  # (argmax and its store: two launches)
                token = self.kernel.argmax(logits, table.draft_tokens, sampled, i, self.ids)
            else:
                token = logits.argmax(-1) if self.ids is None else self.ids[logits.argmax(-1)]
                table.draft_tokens[sampled, i] = token
        table.n_draft.index_fill_(0, sampled, k)
