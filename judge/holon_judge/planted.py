"""Planted bugs that calibrate the judge: each breaks one path a check guards, and the check must fail.

- The bounded check (`bounded --plant`, judge/tests/test_bounded.py): the configurations using the broken path fail.
- GGUF Tier A (`l2 --plant`, M0.1 design §4.6): bugs in what a GGUF file means (configuration, names, layouts),
  planted in the weights the engine loads; L2 fails.
- Speculative decoding on a recurrent mixer (`bounded --spec-vs-plain --plant replay-off-by-one`, …): the GDN
  rollback broken; the speculating configurations fail.
- Speculation across slots (`bounded --spec-vs-plain --plant neighbour-token`, `neighbour-accept`,
  `neighbour-commit`): a verify row's next input token, or the accepted count its length keeps on the device or the
  host, taken from the step's next row, a no-op at one sequence; judgement (2) fails the batched arms using it. The
  rare one takes one token id in 127. Their power on Muse rests on the rare one's runs (depth 1); depth 0's is
  inferred from the clean arms' headroom.
- Logits processors' masks inside graphs (`mask-rows-not-reset`): the toy processor's graphs-vs-eager proof
  (plugins/tests/test_ngram.py) fails.
- grammar.xgrammar (docs/dev/m05-grammar.md §5; plugins/tests/test_grammar.py): a verify row's probe shifted by one
  column or never rolled back (the masked L0-dist and the CPU spec identity fail), the apply kernel's bit order
  reversed (L0-mask fails), a completed constraint's stop tokens or every closing bracket masked (the finish reasons
  of constrained generation change).
- Graphs captured at the start only (docs/dev/v1-graph-mem.md D5): a draft policy answering a k 0 its `ks()` does not
  declare; the serve check (`bench/serve_memory.py --plant`) sees its steps eager, with no capture or memory growth.
- GGUF Tier B (`l2 --plant`): bugs in the quantized kernels' use (`kernels.ggml_cuda`); L2 fails, except the rare
  stale workspace, which measures Tier B's sensitivity (predicted before running: fails the decode run, likely passes
  the looser prefill run).
- The router on prompt chunks (docs/dev/v1-moe-prefill.md D3): its logits rounded to bf16 before the selection (near
  the bound), or summed over hidden less its last 256 values (far); each counts the chunks it changed.
- Dense mmq calls past one 512-row chunk (docs/dev/v1-moe-prefill.md D5): the stream-k partials rounded to bf16 before
  the fixup (near the bound), or the fixup skipped (far); each counts the fixups it saw and planted.
- FP4 in `kernels.ggml_cuda` (docs/dev/m06-lowp.md §4.8: N2–N6, N8, N8b, M1, M4): its repack, `scale2` paths, mmq
  precision and zeroed tail broken, and a checkpoint's `scale2` misread; each also fails L0 where L0 reaches it
  (plugins/tests/test_ggml_cuda*.py), N6 as the pre-launch precision check's error on sm_120.
- FP8 in `kernels.triton_fp8` (§4.8: P1–P4, P7): its block scales, activation scales and weight decode misread, and a
  checkpoint's block scales misread; P1–P4 also fail its L0 (plugins/tests/test_triton_fp8.py).
- The fused q/k norm + rope + KV write (docs/dev/m07-perf.md D3, §6): a token that opens a page written one slot late
  (L2 fails; so would its L0), and decode rows rotated one position late (`bounded`: the configurations' decode
  rows against the reference's teacher-forced prefill rows).
- The windowed prefill (docs/dev/v1-muse-glimmer.md §3): kernels.triton_attn's window one key wide on the left
  (`window_left_off_by_one`); its L0 at W 16 fails (plugins/tests/test_attention_kv_quant.py). The same prefill
  unmasked (`prefill_window_off`), the decode kernels' window right: 2(c)'s decode pair fails (judge/consistency.py).
- Muse Glimmer's math (docs/dev/v1-muse-glimmer.md §4, `MUSE_PLANTS`): its q / k rows, NoPE, window, output gate,
  sandwich norms, normed embedding and soft-capped head each misread; the tiny model's 2(a) fails
  (plugins/tests/test_muse_glimmer_cpu.py). DFlash2 on it scoring with the soft-capped head, not the raw one
  (`dflash_wrapped_head`, D12): its drafts change (the same test; `drafter --head dflash --plant`).
- Expert offload (docs/dev/v1-offload.md §6, the snapshots with adaptive placement on): a staged
  miss read from the neighbouring slot; a two-phase swap's copy unordered and unwaited (with an unseeded delay on
  the copy stream), or its map to another swap's slot; a host edit in F11's device-owned cache (with the
  precondition check, and without it); F11's victims chosen without the step's needs, or two admissions into one
  victim's slot (the kernel's plant bits); a lent slot returned while still mapped to its expert, and a tail's
  (docs/dev/v1-moe-prefill.md D11: parity and the prompt-logprob identity fail). Each reports how often it fired. F5b
  (bounded L2 with frozen placement, run-identical ×3 with adaptive placement): the CPU's rows read without waiting
  for the CPU in one layer; the CPU experts' gate / up halves swapped.

The GGUF plants patch names, so they rely on how the engine reaches them: `_loaded` replaces `load_weights` and
`resolve_model` in `holon.core.engine`'s namespace (it imports them by name), and the kernel plants wrap
`QLinear` in Python, so they act on eagerly run steps — all of L2's (prompt-logprob steps are never graphed); in
a graphed decode step they would act only while the graph is captured.

They patch engine classes, so they apply to every engine built inside the context, graph captures included. The
reference re-scoring is untouched by all three: prompt-logprob requests never adopt cached blocks, and it samples one
token per request, which is never fed back.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import itertools
import math
import sys
from collections.abc import Callable, Iterator
from unittest import mock

import numpy as np
import torch


@contextlib.contextmanager
def adoption_off_by_one() -> Iterator[None]:
    """A prefix hit claims one token more than it adopted, so that token's state is never computed."""
    from holon.core.state import StateManager

    admit = StateManager.admit

    def planted(self, seq):
        ok = admit(self, seq)
        if ok and seq.num_computed and seq.num_computed + 2 <= len(seq.tokens):
            seq.num_computed += 1
        return ok
    with mock.patch.object(StateManager, "admit", planted):
        yield


def _when() -> str:
    """Where a planted path runs: in a graph capture (then on every replay) or eagerly."""
    return "captured" if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing() else "eager"


@contextlib.contextmanager
def replay_off_by_one() -> Iterator[None]:
    """Speculation on a recurrent mixer: the GDN rewind keeps the state after n accepted tokens, not 1 + n (the
    verify row's own input token is lost whenever a draft was accepted). Reports how often it fired: verify steps
    (the group's first layer, whose rewind writes every layer's windows), eagerly and in graph captures (a captured
    rewind fires on every replay); the startup profile and graph warm-up are included."""
    from holon_std.mixers.gdn.units import GDN, GROUP

    rewind, fired = GDN.rewind, collections.Counter()

    def off_by_one(self, ctx):
        n_accept = ctx.seq_table.n_accept
        before = n_accept.clone()
        n_accept.sub_(1).clamp_(min=0)
        if self._state is not None and self._state[2] == 0 and ctx.meta(GROUP).verify:
            fired[_when()] += 1
        rewind(self, ctx)
        n_accept.copy_(before)

    with mock.patch.object(GDN, "rewind", off_by_one):
        yield
    print(f"plant replay-off-by-one fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_select_shift(decode_only: bool) -> Iterator[None]:
    """QSA (docs/dev/v1-flash-next.md §6.3): every selected complete block b read as its successor b + 1 (still
    complete;
    the open block kept), in every sparse step, or with `decode_only` in decode and verify steps only (prefill rows
    right: L2's teacher-forced prompts never see it, the decode-divergence gate must). Reports how often it fired,
    eagerly and in graph captures (a captured shift fires on every replay)."""
    from holon_std.mixers.qsa import units

    forward, fired = units.QSA.forward, collections.Counter()

    def planted(self, x, ctx):
        plan = getattr(getattr(ctx, "batch", None), "plan", None)
        decode = plan is not None and bool(((plan.n_query == 1) | (plan.n_logits == plan.n_query)).all())
        if decode_only and not decode or getattr(self, "_idx", None) is None:
            return forward(self, x, ctx)
        select, ratio = self._select, self.ratio

        def shifted(q, pooled, table, seq, positions):
            blocks = select(q, pooled, table, seq, positions)
            complete = ((positions + 1) // ratio).to(blocks.dtype)[:, None]
            fired[_when()] += 1
            return torch.where((blocks >= 0) & (blocks < complete), torch.minimum(blocks + 1, complete - 1), blocks)
        self._select = shifted
        try:
            return forward(self, x, ctx)
        finally:
            self._select = select
    with mock.patch.object(units.QSA, "forward", planted):
        yield
    print(f"plant qsa-{'decode-' if decode_only else ''}select-shift fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_no_mirror(head: bool) -> Iterator[None]:
    """Streamed QSA (docs/dev/v1-long-context.md 1(e)): the cache path's KV writes skip their mirror into the block
    cache (`no_mirror`: a resident block goes stale), or (`head`, `mtp_no_mirror`) `write_kv`'s do (the MTP head's
    cache goes stale before its sub-steps read it). Reports how often it fired."""
    from holon_std.mixers.gqa.units import GQA
    from holon_std.mixers.qsa import units

    fired, write = collections.Counter(), GQA.write_kv
    if head:
        def planted(self, x, ctx, mirror=None, **kw):
            fired[_when()] += mirror is not None
            return write(self, x, ctx, **kw)
        target, name = GQA, "write_kv"
    else:
        streamed = units.QSA._streamed

        def planted(self, x, ctx, iq, pooled):
            if ctx.meta("kv").staged is not None:
                return streamed(self, x, ctx, iq, pooled)
            fired[_when()] += 1
            attn, write_ = self.attn, self.attn.project_and_write
            attn.project_and_write = lambda x, ctx, kv, mirror=None: write_(x, ctx, kv)
            try:
                return streamed(self, x, ctx, iq, pooled)
            finally:
                del attn.project_and_write
        target, name = units.QSA, "_streamed"
    with mock.patch.object(target, name, planted):
        yield
    print(f"plant {'mtp_' if head else ''}no_mirror fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_no_seed_refresh() -> Iterator[None]:
    """Streamed QSA (1(e)): `qsa_cache@1.seed` skips the refresh of the cached blocks a staged step wrote (their slots'
    bytes put back after the call; any provider). Reports how often it fired."""
    fired = collections.Counter()

    def planted(self, state, layer, staging, stable, seq, written, staged, prompt, *, _seed):
        slots = []
        for r, w, n in zip(seq.tolist(), written.tolist(), staged.tolist(), strict=True):
            for b in range(w, n) if r >= 0 else ():
                s = int(state.maps[layer, r, b])
                if s >= 0 and state.tags[layer, :, s].tolist() == [r, b, int(state.epoch[r])]:
                    slots.append(s)
        kept = state.cache[layer, slots].clone()
        _seed(self, state, layer, staging, stable, seq, written, staged, prompt)
        state.cache[layer, slots] = kept
        fired[_when()] += len(slots)
    with contextlib.ExitStack() as stack:
        for cls in _qsa_cache_classes():
            seed = cls.seed
            stack.enter_context(mock.patch.object(cls, "seed", functools.partialmethod(planted, _seed=seed)))
        yield
    print(f"plant no_seed_refresh fired: {dict(fired)}", file=sys.stderr)


def _qsa_cache_classes() -> list[type]:
    """The `qsa_cache@1` classes whose methods a plant patches: the oracle (std's reference, which the CPU provider
    subclasses, calling it) and Triton's provider where it imports."""
    from holon_std.mixers.qsa import reference
    classes = [reference.QsaCache]
    with contextlib.suppress(ImportError):
        from holon_plugins.kernels.qsa_triton import cache
        classes.append(cache.QsaCache)
    return classes


@contextlib.contextmanager
def qsa_stale_map() -> Iterator[None]:
    """Streamed QSA (1(e)): a claim leaves the victim's old map entry (the oracle's claim, its conditional clear
    undone): a mirror write may land in another row's slot; the CPU provider's invariant assertion fails at the first
    such claim. Reports how often it fired."""
    from holon_std.mixers.qsa import reference

    fired, claim = collections.Counter(), reference.QsaCache._claim

    def planted(self, st, layer, r, b, now, src=None):
        before = st.maps[layer].copy()
        claim(self, st, layer, r, b, now, src)
        cleared = (before >= 0) & (st.maps[layer] == -1)
        st.maps[layer][cleared] = before[cleared]
        fired[_when()] += int(cleared.sum())
    with mock.patch.object(reference.QsaCache, "_claim", planted):
        yield
    print(f"plant stale_map fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_no_epoch() -> Iterator[None]:
    """Streamed QSA (1(e)): the cache's tag ignores the row's epoch (the oracle's: an epoch miss counts as a hit), so
    what a row's previous request, a swapped or a loaded column left is read. Reports how often it fired."""
    from holon_std.mixers.qsa import reference

    fired, find = collections.Counter(), reference.QsaCache._find

    def planted(st, layer, r, b):
        s, kind = find(st, layer, r, b)
        if kind == reference.OWN:
            fired[_when()] += 1
            return s, reference.CURRENT
        return s, kind
    with mock.patch.object(reference.QsaCache, "_find", staticmethod(planted)):
        yield
    print(f"plant no_epoch fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def no_materialize_bump() -> Iterator[None]:
    """Streamed QSA (1(e)): `reset_padding()` leaves the rows' epochs (docs/dev/v1-long-context.md D3), so the tags the
    startup profile's steps left on real slots survive into serving. Reports how often it fired."""
    from holon.core.state import StateManager

    fired, reset = collections.Counter(), StateManager.reset_padding

    def planted(self):
        bump = self.bump
        self.bump = lambda slot=None: fired.update(["reset_padding"]) if slot is None else bump(slot)
        try:
            reset(self)
        finally:
            del self.bump
    with mock.patch.object(StateManager, "reset_padding", planted):
        yield
    print(f"plant no_materialize_bump fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def select_bound_short() -> Iterator[None]:
    """QSA (docs/dev/v1-long-context.md D8, rev 8): the eager steps' idx table narrowed one column too far, so the
    selection's table stops short of the longest rows' last blocks (`qsa_select@1`'s precondition broken). Reports
    how often it fired."""
    from holon_std.mixers.qsa import units

    fired, bounds = collections.Counter(), units.IndexPlanner.plan_bounds

    def planted(self, batch, pages):
        meta = bounds(self, batch, pages)
        if meta.cols is not None:                               # the columns the rows reach, less one, unrounded
            fired["eager"] += 1
            meta.cols = -(-int((batch.plan.start_upper + batch.plan.n_query).max(initial=0)) // pages.page) - 1
        return meta
    with mock.patch.object(units.IndexPlanner, "plan_bounds", planted):
        yield
    print(f"plant select_bound_short fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_dma(name: str) -> Iterator[None]:
    """Streamed QSA (docs/dev/v1-long-context.md §11, the staged step's DMA to the host): `dma_last_run_kv` (the KV
    copies drop their last run) and `dma_last_run_raw` (the raw index keys' do), so those host units keep what they
    held; `dma_no_part` (a write without attention stages none of the blocks begun before it writes into them, so
    their earlier tokens reach the host as the staging region held them); `dma_no_raw_gather` (the raw keys' first
    pages written from mid-page are not gathered from the host first, so their earlier keys reach the host as the
    scratch held them). Reports how often it fired."""
    from holon_std.mixers.qsa import stream

    fired = collections.Counter()
    raw = name in ("dma_last_run_raw", "dma_no_raw_gather")
    target, method = (stream.RawPlanner, "_staged") if raw else (stream._Cache, "staging_plan")
    plan = getattr(target, method)

    def planted(self, *a):
        staged = plan(self, *a)
        if name == "dma_no_raw_gather":
            if staged is not None and staged.gathered:
                fired[_when()] += 1
                staged.src, staged.dst, staged.gathered = staged.src[:0], staged.dst[:0], 0
        elif staged is not None and staged.runs is not None and len(staged.runs):
            fired[_when()] += 1
            if name == "dma_no_part":
                staged.part = tuple(t[:0] for t in staged.part)
            else:
                staged.runs = staged.runs[:-1]
        return staged
    with mock.patch.object(target, method, planted):
        yield
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_meta_off_by_one() -> Iterator[None]:
    """Streamed QSA (docs/dev/v1-long-context.md D15): a drafter sub-step's `step_meta` gives, per layer, its first
    token with a mirror unit (and a next block in the map) the unit of its block + 1 instead (that block's current
    slot, else −1), so the head's KV lands in another block's slot or nowhere. Reports how often it fired: tokens
    eagerly, calls in graph captures (a captured one fires on every replay)."""
    from holon_std.mixers.qsa import stream

    fired, step_meta = collections.Counter(), stream._Cache.step_meta

    def planted(self, meta, dev, blocks: bool, units: bool) -> None:
        step_meta(self, meta, dev, blocks, units)
        if not units:
            return
        st, u = meta.state, meta.units
        mb, row = st.maps.shape[2], meta.seq.long()
        block = dev.positions[:u.shape[1]] // self.host.tokens_per_unit
        nxt = (block + 1).clamp(max=mb - 1)
        slot = st.maps[:, row.clamp(min=0), nxt]
        s = slot.clamp(min=0).long()
        tag = lambda i: st.tags[:, i].gather(1, s)                                     # noqa: E731
        current = (slot >= 0) & (row >= 0) & (tag(0) == row) & (tag(1) == nxt) & (tag(2) == st.epoch[row.clamp(
            min=0)])
        cand = (u >= 0) & (block + 1 < mb)
        first = cand & (cand.int().cumsum(1) == 1)
        u.copy_(torch.where(first, torch.where(current, slot, -1), u))
        fired[_when()] += 1 if _when() == "captured" else int(first.sum())
    with mock.patch.object(stream._Cache, "step_meta", planted):
        yield
    print(f"plant qsa_meta_off_by_one fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_dense_rows_skip() -> Iterator[None]:
    """Streamed QSA (D15): a dense cached step's `resolve` of a group's second layer does not write the dense table
    (it keeps the first layer's map: other slots once the layers' CLOCKs diverge). Any provider. Reports how often it
    fired."""
    fired = collections.Counter()

    def planted(self, state, layer, blocks, seq, dense=None, *, _resolve):
        if dense is not None and layer == 1:
            fired[_when()] += 1
            dense = None
        _resolve(self, state, layer, blocks, seq, dense=dense)
    with contextlib.ExitStack() as stack:
        for cls in _qsa_cache_classes():
            stack.enter_context(mock.patch.object(cls, "resolve", functools.partialmethod(planted,
                                                                                          _resolve=cls.resolve)))
        yield
    print(f"plant qsa_dense_rows_skip fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_mirror(name: str) -> Iterator[None]:
    """Streamed QSA's pooled-key mirror (docs/dev/v1-arena-tables.md D4, §6): `mirror_tag_ignores_generation` (a tag
    whose unit matches passes whatever its generation: the ABA case, a unit reused, promoted or loaded keeps the
    mirror's old bytes); `mirror_write_host_only` (`qsa_index@3` writes the host's pooled keys only, so the pages a
    step begins are tagged but hold what they held); `mirror_window_short` (a grown partition asks its hosting store
    for an entry less than its pages need, so its last pages are the store's to hand out); `mirror_epoch_ignored` (a
    row whose host epoch moved is checked as if it had not: a graphed step checks only its new columns, so a slot's
    next request, its prefix loaded into fresh units, keeps the old pages' tags and bytes below the last request's
    columns). Reports how often it fired (the skipped refills that harm: for `mirror_epoch_ignored` each, its page's
    tag left stale for the step to read; for `mirror_tag_ignores_generation` those whose bytes differ from the
    host's, its tags rewritten)."""
    from holon_std import tenants
    from holon_std.mixers.qsa import mirror, units

    fired = collections.Counter()
    if name in ("mirror_tag_ignores_generation", "mirror_epoch_ignored"):
        target, method = mirror.Mirror, "_check"
        check = mirror.Mirror._check

        def planted(self, slot, start, end, table, gens, epoch, full):
            kept = self.tags.copy(), dict(self.rows), dict(self.counts)
            due = check(self, slot, start, end, table, gens, epoch, full)   # the refills the rule finds …
            self.tags[:], self.rows, self.counts = kept
            if name == "mirror_epoch_ignored":                               # … skipped: the row's last epoch
                epoch = self.rows[slot].epoch if slot in self.rows else epoch
            else:                                                            # … skipped: ids compared only
                now = gens[np.maximum(self.tags[:, 0], 0)].astype(np.int64)
                stale = (self.tags[:, 0] >= 0) & (self.tags[:, 1] != now)
                self.tags[stale, 1] = now[stale]
            out = check(self, slot, start, end, table, gens, epoch, full)
            host = self.ctx.state(self.spec.name, self.spec.layers[0])[1]
            host = host.view(torch.uint8, (host.capacity, self.unit))
            for unit, page in {tuple(p) for p in due.tolist()} - {tuple(p) for p in out.tolist()}:
                fired["pages"] += (name == "mirror_epoch_ignored"         # harmful ones only: a tag left stale …
                                   or not torch.equal(self.view[page].cpu(), host[unit].cpu()))  # … or wrong bytes
            return out
    elif name == "mirror_write_host_only":
        target, method = units.QSA, "_write_index"
        write = units.QSA._write_index

        def planted(self, ik, ctx):
            meta = ctx.meta("idx")
            if not self.streamed:
                return write(self, ik, ctx)
            fired[_when()] += 1
            table, meta.table = meta.table, torch.full_like(meta.table, -1)
            try:
                return write(self, ik, ctx)
            finally:
                meta.table = table
    else:
        target, method = mirror.Mirror, "need"
        need = mirror.Mirror.need

        def planted(self, plan):
            out = need(self, plan)
            grown = [i for i, p in enumerate(self.parts) if p.row is not None and out and i in out["hold"]
                     and out["hold"][i]]
            host = tenants.registry(self.ctx).host if grown else None
            blocks = {b.part: b for b in host.tenancy.blocks if b.tenant is self.tenant} if host else {}
            for i in grown:
                full, nbytes = blocks[i].entries(out["hold"][i]), out["hold"][i]
                while nbytes > 0 and blocks[i].entries(nbytes) == full:
                    nbytes -= self.unit
                fired["holds"] += 1
                out["hold"][i] = nbytes
            return out
    with mock.patch.object(target, method, planted):
        yield
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def refill_unjoined() -> Iterator[None]:
    """Streamed QSA's mirror on a GPU (docs/dev/v1-arena-tables.md D4): a refill's copies issued behind a spin on the
    copy stream, and its event dropped, so the group's first `qsa_index` waits for nothing and the step reads mirror
    pages before they land. Bites only where nothing synchronizes the device between the planner and the forward (a
    run with the §6 hook off). Reports how often it fired (refills of pages whose bytes differ from the host's)."""
    from holon_std.mixers.qsa import mirror

    fired, refill = collections.Counter(), mirror.Mirror.refill

    def planted(self, pairs):
        if self.stream is not None and len(pairs):
            host = self.ctx.state(self.spec.name, self.spec.layers[0])[1]
            host = host.view(torch.uint8, (host.capacity, self.unit))
            units, pages = torch.as_tensor(pairs[:, 0]), torch.as_tensor(pairs[:, 1])
            fired["refills"] += not torch.equal(self.view[pages].cpu(), host[units].cpu())
            with self.stream:
                torch.cuda._sleep(10_000_000_000)           # ≈ 6 s at the A5000's clock: past a 4K chunk's forward
            refill(self, pairs)
            return None
        return refill(self, pairs)
    with mock.patch.object(mirror.Mirror, "refill", planted):
        yield
    print(f"plant refill_unjoined fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qsa_pool_rope_last() -> Iterator[None]:
    """QSA (docs/dev/v1-flash-next.md §6.3): every pooled key rotated at its block's last position ratio·b + ratio − 1,
    not
    its first (`qsa_index@1` handed the rope table from row ratio − 1 on). Reports how often it fired."""
    from holon_std.mixers.qsa import units

    forward, fired = units.QSA.forward, collections.Counter()

    def planted(self, x, ctx):
        index = self._index

        def late(k, raw, pooled, table, seq, positions, weight, cos_sin):
            fired[_when()] += 1
            index(k, raw, pooled, table, seq, positions, weight, cos_sin[self.ratio - 1:])
        self._index = late
        try:
            return forward(self, x, ctx)
        finally:
            self._index = index
    with mock.patch.object(units.QSA, "forward", planted):
        yield
    print(f"plant qsa-pool-rope-last fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def hc_inject_unscaled() -> Iterator[None]:
    """The gated residual (§6.3): its combine weights 2σ(norm(R)·injectᵀ) without the 1/n (the mix kernel handed
    n · inject). Reports how often it fired."""
    from holon_std.hyper import units

    mix, fired = units._HC.mix, collections.Counter()

    def planted(self, r, y_prev=None, w_prev=None):
        down, inject = self.parts()
        if inject is None:
            return mix(self, r, y_prev, w_prev)
        fired[_when()] += 1
        return self._mix(r, self.norm, down, self.up, inject * inject.shape[0], y_prev, w_prev)
    with mock.patch.object(units._HC, "mix", planted):
        yield
    print(f"plant hc-inject-unscaled fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def ple_state_not_carried() -> Iterator[None]:
    """PLE (§6.3): its conv window read as zeros at every prompt chunk's start (`has_init` False for the block on prompt
    steps; the n-gram history still carried) — chunked prefill differs from one-shot. Reports how often it fired."""
    from holon_plugins.models.qwen4_exp import units

    run, fired = units.PLE._run, collections.Counter()

    def planted(self, r, ids, history, state, slots, query_start, has_init):
        if len(ids) <= len(slots) * 4:                      # decode and verify steps (at most 1 + 3 rows each)
            return run(self, r, ids, history, state, slots, query_start, has_init)
        fired[_when()] += 1
        block = self._block
        self._block = lambda *a: block(*a[:-1], torch.zeros_like(a[-1]))
        try:
            return run(self, r, ids, history, state, slots, query_start, has_init)
        finally:
            self._block = block
    with mock.patch.object(units.PLE, "_run", planted):
        yield
    print(f"plant ple-state-not-carried fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def ple_state_bf16() -> Iterator[None]:
    """PLE (§6.3): its conv history stored in bf16 (the window rounded after every step's block, eagerly and in graph
    captures). Reports how often it fired."""
    from holon_plugins.models.qwen4_exp import units

    run, fired = units.PLE._run, collections.Counter()

    def planted(self, r, ids, history, state, slots, query_start, has_init):
        c = run(self, r, ids, history, state, slots, query_start, has_init)
        fired[_when()] += 1
        index = slots.long()
        state[index] = state[index].bfloat16().float()
        return c
    with mock.patch.object(units.PLE, "_run", planted):
        yield
    print(f"plant ple-state-bf16 fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def shexp_gate_off() -> Iterator[None]:
    """The shared expert (§6.3, D7): ungated (`swiglu(x)`, its σ(gate · x) dropped), eagerly and in graph captures.
    Reports how often it fired."""
    from holon_std.ffn import units

    fired = collections.Counter()

    def planted(self, x):
        fired[_when()] += 1
        return units.SwiGLU.forward(self, x)
    with mock.patch.object(units.GatedSwiGLU, "forward", planted):
        yield
    print(f"plant shexp-gate-off fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def mhc_comb_transposed() -> Iterator[None]:
    """GLM's mHC (docs/dev/v1-glm.md §6.3): the comb applied as C, not Cᵀ, in every write-back (the pending one in the
    FFN half's mix and the block's last), handed to the kernels transposed. Reports how often it fired."""
    from holon_std.hyper import units

    mix, writeback, fired = units._MHC.mix, units._MHC.writeback, collections.Counter()

    def planted_mix(self, r, pending=None):
        if pending is not None:
            fired[_when()] += 1
            pending = (pending[0], pending[1], pending[2].transpose(-1, -2).contiguous())
        return mix(self, r, pending)

    def planted_writeback(self, r, y, post, comb):
        fired[_when()] += 1
        writeback(self, r, y, post, comb.transpose(-1, -2).contiguous())
    with mock.patch.object(units._MHC, "mix", planted_mix), mock.patch.object(units._MHC, "writeback",
                                                                             planted_writeback):
        yield
    print(f"plant mhc-comb-transposed fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def mhc_sinkhorn_short() -> Iterator[None]:
    """GLM's mHC (§6.3): one Sinkhorn normalisation short (19 iterations, not 20) — the mix computed by the oracle at
    `iters` − 1 (the CPU providers' path). Reports how often it fired."""
    from holon_std.hyper import reference, units

    fired = collections.Counter()

    def planted(self, r, pending=None):
        fired[_when()] += 1
        k, n = self._mix, round(math.sqrt(len(self.base) + 1)) - 1            # (n² + 2n mix weights: any provider)
        return reference.hc_mhc_mix(r, self.fn, self.base, self.scale, *(pending or (None, None, None)), n,
                                    k.eps, k.hc_eps, k.iters - 1, k.dtype)
    with mock.patch.object(units._MHC, "mix", planted):
        yield
    print(f"plant mhc-sinkhorn-short fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def dsa_pool_ape_off() -> Iterator[None]:
    """GLM's DSA (§6.3): the pooling's APE left out (zeros handed to `dsa_index@1`). Reports how often it fired."""
    from holon_std.mixers.qsa import units

    forward, fired = units.DSAMLA.forward, collections.Counter()

    def planted(self, x, ctx):
        ape = self.ape
        self.ape = torch.nn.Parameter(torch.zeros_like(ape), requires_grad=False)
        fired[_when()] += 1
        try:
            return forward(self, x, ctx)
        finally:
            self.ape = ape
    with mock.patch.object(units.DSAMLA, "forward", planted):
        yield
    print(f"plant dsa-pool-ape-off fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def router_bias_in_weights() -> Iterator[None]:
    """GLM's router (§6.3): the selection bias added to the combine weights too (std.moe's route). Reports how often it
    fired."""
    from holon_std.moe import units

    route, fired = units.MoE._route, collections.Counter()

    def planted(self, x):
        weights, ids, xin = route(self, x)
        if self.bias is None:
            return weights, ids, xin
        fired[_when()] += 1
        return weights + self.bias[ids.long()], ids, xin
    with mock.patch.object(units.MoE, "_route", planted):
        yield
    print(f"plant router-bias-in-weights fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def kda_state_not_carried() -> Iterator[None]:
    """GLM's KDA (§6.3): a prompt step (or sub-batch) starts every row from zero state — chunked prefill differs from
    one-shot. Reports how often it fired."""
    from holon_std.mixers.gdn import units

    call, fired = units.KDA._rule_call, collections.Counter()

    def planted(self, rule, handle, mixed, f, b, ssm_state, slots, has_init, snapshot=None):
        if len(mixed) > 1:
            fired[_when()] += 1
            has_init = torch.zeros_like(has_init)
        return call(self, rule, handle, mixed, f, b, ssm_state, slots, has_init, snapshot)
    with mock.patch.object(units.KDA, "_rule_call", planted):
        yield
    print(f"plant kda-state-not-carried fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def dsa_decode_select_shift() -> Iterator[None]:
    """GLM's DSA (§6.3): in decode and verify steps every selected complete pool b read as its successor b + 1 (still
    complete; the open pool kept), FN's form. Reports how often it fired."""
    from holon_std.mixers.qsa import units

    forward, fired = units.DSAMLA.forward, collections.Counter()

    def planted(self, x, ctx):
        plan = getattr(getattr(ctx, "batch", None), "plan", None)
        if plan is None or getattr(self, "_kv", None) is None or not bool(
                ((plan.n_query == 1) | (plan.n_logits == plan.n_query)).all()):
            return forward(self, x, ctx)
        select, ratio = self._select, self.ratio

        def shifted(q, pooled, table, seq, positions, w):
            blocks = select(q, pooled, table, seq, positions, w)
            complete = ((positions + 1) // ratio).to(blocks.dtype)[:, None]
            fired[_when()] += 1
            return torch.where((blocks >= 0) & (blocks < complete), torch.minimum(blocks + 1, complete - 1), blocks)
        self._select = shifted
        try:
            return forward(self, x, ctx)
        finally:
            self._select = select
    with mock.patch.object(units.DSAMLA, "forward", planted):
        yield
    print(f"plant dsa-decode-select-shift fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def kda_gate_softplus() -> Iterator[None]:
    """GLM's KDA (§6.3): the recurrent (decode) kernel's gate unbounded — GDN's softplus form per channel, without
    KDA's `lower_bound · σ` (kernels.fla). Must be active when the engine is built."""
    from holon_plugins.kernels.fla import plugin

    init = plugin.KDA.__init__

    def planted(self, *args, **kw):
        init(self, *args, **kw)
        self._recurrent = {"is_kda": True}
    with mock.patch.object(plugin.KDA, "__init__", planted):
        yield


@contextlib.contextmanager
def router_prompt_softmax() -> Iterator[None]:
    """GLM's router (§6.3): the prompt path's `moe_topk` left at softmax (kernels.ggml_cuda; the fused decode router
    keeps the sigmoid). Reports how often it fired."""
    from holon_plugins.kernels.ggml_cuda import plugin

    call, fired = plugin.MoeTopk.__call__, collections.Counter()

    def planted(self, logits, bias=None):
        sigmoid, self.sigmoid = self.sigmoid, False
        fired[_when()] += sigmoid
        try:
            return call(self, logits, bias)
        finally:
            self.sigmoid = sigmoid
    with mock.patch.object(plugin.MoeTopk, "__call__", planted):
        yield
    print(f"plant router-prompt-softmax fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def glu_clamp_off() -> Iterator[None]:
    """GLM's clamp (§6.3): the decode (mmvq) path of kernels.ggml_cuda's experts without the SwiGLU clamp. Reports how
    often it fired."""
    from holon_plugins.kernels.ggml_cuda import plugin

    call, fired = plugin.LinearExperts.__call__, collections.Counter()

    def planted(self, x, parts, ids, *args, **kw):
        if not self.limit or len(ids) > self.mmvq_tokens:
            return call(self, x, parts, ids, *args, **kw)
        limit, self.limit = self.limit, 0.0
        fired[_when()] += 1
        try:
            return call(self, x, parts, ids, *args, **kw)
        finally:
            self.limit = limit
    with mock.patch.object(plugin.LinearExperts, "__call__", planted):
        yield
    print(f"plant glu-clamp-off fired: {dict(fired)}", file=sys.stderr)


STREAMK_SMS = 170       # the RTX 5090's: the card whose dense mmq split-K the D15a plants fault


def _dense_mmq_on(sms: int, fault) -> Iterator[None]:
    """kernels.ggml_cuda's dense mmq calls (`QLinear` past its mmvq rows; expert calls always tile) computed by
    `fault(call, self, x, parts)` on a card of `sms` SMs only, as mmq's stream-k splits K by the SM count (Q13).
    Reports how often it fired."""
    from holon_plugins.kernels.ggml_cuda import plugin

    call, fired = plugin.QLinear.__call__, collections.Counter()

    def planted(self, x, parts):
        rows = len(x if isinstance(x, torch.Tensor) else x.x)
        if rows <= self.mmvq_rows or torch.cuda.get_device_properties(self.device).multi_processor_count != sms:
            return call(self, x, parts)
        fired[_when()] += 1
        return fault(call, self, x if isinstance(x, torch.Tensor) else x.x, parts)
    with mock.patch.object(plugin.QLinear, "__call__", planted):
        yield
    print(f"plant dense-mmq fired: {dict(fired)}", file=sys.stderr)


def _k_masked(x: torch.Tensor, keep: slice) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[:, keep] = x[:, keep]
    return out


@contextlib.contextmanager
def streamk_fixup_dropped() -> Iterator[None]:
    """D15a's cross-card must-fail (C-M1): on the RTX 5090 alone (`STREAMK_SMS`), kernels.ggml_cuda's mmq skips the
    stream-k fixup of its dense calls (`qlinear-large-no-fixup`, the native plant): every dense projection that splits
    K is wrong on that card, right on every other. Elsewhere it does not fire, and says so."""
    if torch.cuda.get_device_properties(0).multi_processor_count != STREAMK_SMS:
        print(f"plant streamk-fixup-dropped fired: {{}} (not a {STREAMK_SMS}-SM card)", file=sys.stderr)
        yield
        return
    with qlinear_fixup(2, "streamk-fixup-dropped"):
        yield


@contextlib.contextmanager
def streamk_fixup_reordered() -> Iterator[None]:
    """D15a's must-pass control (C-M1): on the RTX 5090 alone, a dense mmq call summed as its two K halves, each
    rounded to the output dtype, added in f32: the same values in other bits. A call's own chunks of rows at a time,
    so its temporaries stay a chunk's (a whole call's would move the startup profile's peak, and with it the layout)."""
    from holon_plugins.kernels.ggml_cuda.plugin import calls

    def fault(call, self, x, parts):
        half = self.k // 2 // 256 * 256 or self.k // 2
        y = torch.empty(len(x), self.out, dtype=self.out_dtype, device=x.device)
        for start, end in calls(len(x), self.call_rows):
            lo, hi = (call(self, _k_masked(x[start:end], keep), parts).float()
                      for keep in (slice(0, half), slice(half, None)))
            y[start:end] = hi + lo
        return y
    yield from _dense_mmq_on(STREAMK_SMS, fault)


@contextlib.contextmanager
def experts_swapped_one_layer() -> Iterator[None]:
    """D15a's detection limit, reported not gated (C-M1): the first routed layer's experts 0 and 1 swapped, as if their
    slots were exchanged. Reports how often it fired."""
    from holon_std.moe import units

    route, fired, first = units.MoE._route, collections.Counter(), []

    def planted(self, x):
        weights, ids, xin = route(self, x)
        if not first:
            first.append(self.layer)
        if self.layer != first[0]:
            return weights, ids, xin
        fired[_when()] += 1
        return weights, torch.where(ids == 0, 1, torch.where(ids == 1, 0, ids)).to(ids.dtype), xin
    with mock.patch.object(units.MoE, "_route", planted):
        yield
    print(f"plant experts-swapped-one-layer fired: {dict(fired)}", file=sys.stderr)


def _mla_variant(name: str, old: str, new: str) -> Iterator[None]:
    """kernels.qsa_triton's `mla_attend` from its own source with `old` replaced by `new` (once), in a module of its
    own (Triton reads a kernel's source from its file), the plugin's calls routed to it. Reports how often it fired."""
    import importlib.util
    import inspect
    import tempfile

    from holon_plugins.kernels.qsa_triton import mla

    src = inspect.getsource(mla)
    assert src.count(old) == 1, f"plant {name}: the kernel changed"
    fired = collections.Counter()
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/holon_plant_{name.replace('-', '_')}.py"
        with open(path, "w") as f:
            f.write(src.replace(old, new))
        spec = importlib.util.spec_from_file_location(f"holon_plant_{name.replace('-', '_')}", path)
        variant = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(variant)

        def planted(*a, **kw):
            fired[_when()] += 1
            return variant.mla_attend(*a, **kw)
        with mock.patch.object(mla, "mla_attend", planted):
            yield
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def dsa_attend_chunk_unscaled() -> Iterator[None]:
    """GLM's DSA attend (step 7's chunks): a chunk combined without its own rescale (its weights taken at its own
    maximum, not the joint one) — the merge's softmax wrong wherever a row's chunks peak apart."""
    yield from _mla_variant("dsa-attend-chunk-unscaled", "    b = tl.exp(m_c - m_new)\n", "    b = tl.exp(m_c - m_c)\n")


@contextlib.contextmanager
def dsa_attend_chunk_dropped() -> Iterator[None]:
    """GLM's DSA attend (step 7's chunks): every chunk after a row's first dropped at the combine (the state so far
    kept as it is) — the tokens past the first CHUNK selected never read."""
    yield from _mla_variant("dsa-attend-chunk-dropped", "    b = tl.exp(m_c - m_new)\n",
                            "    b = tl.exp(m_c - m_new) * 0.0\n")


GLM_PLANTS = {"mhc_comb_transposed": mhc_comb_transposed, "mhc_sinkhorn_short": mhc_sinkhorn_short,
              "dsa_pool_ape_off": dsa_pool_ape_off, "router_bias_in_weights": router_bias_in_weights,
              "kda_state_not_carried": kda_state_not_carried, "dsa_attend_chunk_unscaled": dsa_attend_chunk_unscaled,
              "dsa_attend_chunk_dropped": dsa_attend_chunk_dropped}
# (a′)'s plants (the GPU tiny run, L0): kernel paths the CPU providers do not take
GLM_GPU_PLANTS = {"dsa_decode_select_shift": dsa_decode_select_shift, "kda_gate_softplus": kda_gate_softplus,
                  "router_prompt_softmax": router_prompt_softmax, "glu_clamp_off": glu_clamp_off}
# L2's reference form (docs/dev/v1-glm.md D15a): must fail / must pass / reported, against a reference's budgets
REFERENCE_PLANTS = {"streamk_fixup_dropped": streamk_fixup_dropped, "streamk_fixup_reordered": streamk_fixup_reordered,
                    "experts_swapped_one_layer": experts_swapped_one_layer}


# Muse Glimmer's math misread (docs/dev/v1-muse-glimmer.md §0 M1–M9, §4): the tiny model's 2(a) fails each
# (plugins/tests/test_muse_glimmer_cpu.py). The `MUSE_BUILD_PLANTS` change how units are built, so they act on engines
# built inside the context; the rest act on every forward, an engine built before the context included.
@contextlib.contextmanager
def _patched(owner: type, name: str, planted: Callable) -> Iterator[None]:
    with mock.patch.object(owner, name, planted):
        yield


def _gqa(name: str, planted: Callable) -> contextlib.AbstractContextManager[None]:
    from holon_std.mixers.gqa import units

    return _patched(units.GQA, name, planted)


def _gqa_built(edit: Callable[[dict], dict]) -> contextlib.AbstractContextManager[None]:
    """std.mixers.gqa built with its arguments changed by `edit`."""
    from holon_std.mixers.gqa import units

    init = units.GQA.__init__
    return _gqa("__init__", lambda self, ctx, **kw: init(self, ctx, **edit(kw)))


def _gqa_window(edit: Callable[[int], int]) -> contextlib.AbstractContextManager[None]:
    """std.mixers.gqa's window, as every attention kernel it selects is given it (`masks`), changed by `edit`."""
    from holon_std.mixers.gqa import units

    masks = units.GQA.masks
    return _gqa("masks", staticmethod(lambda params: masks(params | {"window": edit(params.get("window", 0))})))


def _nope_rotated(kw: dict) -> dict:
    """The NoPE layers rotated, at the sliding layers' θ."""
    from holon.api import Ref

    return kw if kw.get("rope") is not None else kw | {"rope": Ref("std.ops.rope@1", theta=5e5)}


def _post_norm_eps(eps: float) -> contextlib.AbstractContextManager[None]:
    """std.blocks.sandwich's post norms built at `eps` (the pre norms' 1e-5, not llama.cpp's hard-coded 1e-8)."""
    from holon_std.blocks import units

    init = units.Sandwich.__init__
    return _patched(units.Sandwich, "__init__",
                    lambda self, ctx, **kw: init(self, ctx, **kw | {"post_norms": kw["post_norms"].with_(eps=eps)}))


def _sandwich(forward: Callable) -> contextlib.AbstractContextManager[None]:
    from holon_std.blocks import units

    return _patched(units.Sandwich, "forward", forward)


def _post_norms_skipped(self, h, ctx):
    """Each half's output joins the residual unnormed (a prenorm block)."""
    x, h = self.pre_ffn_norm.add(self.mixer(self.input_norm(h), ctx), h)
    return h + self.ffn(x)


def _ffn_norms_swapped() -> contextlib.AbstractContextManager[None]:
    """`ffn_norm` read as the post-FFN norm and `post_ffw_norm` as the pre-FFN one (their weights swapped, each
    position's eps kept)."""
    from holon_std.blocks import units

    forward = units.Sandwich.forward

    def planted(self, h, ctx):
        a, b = self.pre_ffn_norm.weight, self.post_ffn_norm.weight
        a.data, b.data = b.data, a.data
        try:
            return forward(self, h, ctx)
        finally:
            a.data, b.data = b.data, a.data
    return _patched(units.Sandwich, "forward", planted)


def _final_norm_centred() -> contextlib.AbstractContextManager[None]:
    """The final norm read as the block norms are, centred: x̂·(1 + w), not x̂·w."""
    from holon.core import build

    head = build.Model.head

    def planted(self, h):
        w = self.norm.weight
        kept = w.clone()
        w.add_(1)
        try:
            return head(self, h)
        finally:
            w.copy_(kept)
    return _patched(build.Model, "head", planted)


def _muse_unit(name: str, forward: Callable) -> contextlib.AbstractContextManager[None]:
    from holon_plugins.models.muse_glimmer import units

    return _patched(getattr(units, name), "forward", forward)


MUSE_BUILD_PLANTS = {
    "qk_rows_kept": lambda: _gqa("_restore_qk_rows", lambda self: None),       # the converter's rows rotated
    "nope_rotated": lambda: _gqa_built(_nope_rotated),
    "window_off": lambda: _gqa_window(lambda w: 0),
    "window_plus_one": lambda: _gqa_window(lambda w: w + 1 if w else 0),
    "post_norm_eps_1e-5": lambda: _post_norm_eps(1e-5)}
MUSE_PLANTS = {
    **MUSE_BUILD_PLANTS,
    "gate_off": lambda: _gqa("_gate", lambda self, q, gate: None),
    "post_norm_skipped": lambda: _sandwich(_post_norms_skipped),
    "ffn_norms_swapped": _ffn_norms_swapped,
    "final_norm_centred": _final_norm_centred,
    "embed_norm_off": lambda: _muse_unit("Embed", lambda self, ids: self.raw(ids)),
    "softcap_off": lambda: _muse_unit("LMHead", lambda self, x: self.raw(x).mul_(self.scale)),
    "softcap_order_swapped": lambda: _muse_unit(                     # the cap, then the multiplier
        "LMHead", lambda self, x: self.raw(x).div_(self.softcap).tanh_().mul_(self.softcap * self.scale))}


@contextlib.contextmanager
def mtp_stream0() -> Iterator[None]:
    """The MTP head (§6.3): its input reads the trunk's stream 0 for every stream (fc_hidden over stream 0 n times) —
    the drafts worse, the verified outputs unchanged. Reports how often it fired."""
    from holon_std.spec.mtp_head import units

    input_, fired = units.MTPHCHead._input, collections.Counter()

    def planted(self, embedded, r):
        fired[_when()] += 1
        h = self.hidden
        return input_(self, embedded, r[:, :h].repeat(1, self.n))
    with mock.patch.object(units.MTPHCHead, "_input", planted):
        yield
    print(f"plant mtp-stream0 fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def gdn_ba_swapped() -> Iterator[None]:
    """GDN's fused β / α projection (docs/dev/v1-qwen4-35b.md F2, D2): split with a's rows taken first (`merge_ab`'s
    order, not the file's b-then-a). Reports how often it fired."""
    from holon_std.mixers.gdn import units

    split, fired = units.GDN._split, collections.Counter()

    def planted(self, qkvz, ba):
        qkv_z, ab = split(self, qkvz, ba)
        if ab is None:
            return qkv_z, ab
        fired[_when()] += 1
        return qkv_z, ab[::-1]
    with mock.patch.object(units.GDN, "_split", planted):
        yield
    print(f"plant gdn-ba-swapped fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def gdn_z_heads_untiled() -> Iterator[None]:
    """GDN's fused q / k / v / z projection (F1, D2): z's heads read in grouped order, not the file's tiled one (each
    v-head's output gated by another head's z). Reports how often it fired."""
    from holon_std.mixers.gdn import units

    split, fired = units.GDN._split, collections.Counter()

    def planted(self, qkvz, ba):
        qkv_z, ab = split(self, qkvz, ba)
        if qkv_z is None:
            return qkv_z, ab
        fired[_when()] += 1
        qkv, z = qkv_z
        heads = z.reshape(len(z), self.hv // self.hk, self.hk, self.dv)          # tiled: v-head j = r·Hk + g
        return (qkv, heads.transpose(1, 2).reshape(len(z), -1)), ab
    with mock.patch.object(units.GDN, "_split", planted):
        yield
    print(f"plant gdn-z-heads-untiled fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def mtp_eh_halves_swapped() -> Iterator[None]:
    """The MTP head's fused input projection (`fused_fc`, F6, D2): its input taken as [h ‖ e], not the file's
    [e ‖ h] (`eh_proj`'s columns). Reports how often it fired."""
    from holon_std.spec.mtp_head import units

    input_, fired = units.MTPHCHead._input, collections.Counter()

    def planted(self, embedded, r):
        if not self.fused_fc:
            return input_(self, embedded, r)
        fired[_when()] += 1
        t, h, n = len(r), self.hidden, self.n
        e = self.enorm(embedded.to(self.dtype))[:, None].expand(t, n, h)
        g = self.hnorm(r.to(self.dtype)).view(t, n, h)
        return self.fc(torch.cat([g, e], dim=-1).view(t * n, 2 * h)).view(t, n * h).float()
    with mock.patch.object(units.MTPHCHead, "_input", planted):
        yield
    print(f"plant mtp-eh-halves-swapped fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def linear_rows_swap() -> Iterator[None]:
    """`linear_rows@1` (FN §23.8, a dense weight's 2-16-row matmul): its first two output rows swapped, eagerly and in
    graph captures — verify passes and short prompt steps only (one-row decode steps never bind it). Gate (c)'s
    MTP-vs-plain pair must fail it (§22.8). Reports how often it fired."""
    from holon_plugins.kernels.triton_fp8 import plugin

    call, fired = plugin.LinearRows.__call__, collections.Counter()

    def planted(self, x, weight):
        fired[_when()] += 1
        y = call(self, x, weight)
        return torch.cat([y[1:2], y[:1], y[2:]])            # (device ops only: capturable)
    with mock.patch.object(plugin.LinearRows, "__call__", planted):
        yield
    print(f"plant linear-rows-swap fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def rows_off_by_one() -> Iterator[None]:
    """The PLE table's SSD tier (§6.3, D5): every row read one row past its id's (`std.tiered.rows@1`'s read list), in
    eager steps and graph captures alike; the RAM-vs-SSD identity fails (judge/exact.py, the GPU unit test)."""
    from holon_std.tiered import rows
    with mock.patch.object(rows._Reads, "plant", 1):
        yield


@contextlib.contextmanager
def aux_row_padding() -> Iterator[None]:
    """MTP experts in the offload store (§6.3, acceptance 4): the drafter's sub-steps' first row marked PADDING, so its
    routes read the null slot (zero weights) — the offload snapshot with MTP experts in the store differs from the
    all-resident one. Reports how often it fired."""
    from holon_std.tiered import store

    kinds, fired = store.TieredStore.decode_kinds, collections.Counter()

    def planted(self, tokens):
        out = kinds(self, tokens).clone()
        out[:1] = store.PADDING
        fired["sub-steps"] += 1
        return out
    with mock.patch.object(store.TieredStore, "decode_kinds", planted):
        yield
    print(f"plant aux-row-padding fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def ple_gate_no_sqrt() -> Iterator[None]:
    """PLE (§6.3): its gate σ(u) without the signed √: the unit's `qwen4_exp.ple_block@1` instance replaced by the
    oracle (torch, on the unit's device) with that gate, in eager steps (L2's); graph captures keep the kernel.
    Reports how often it fired."""
    from holon_plugins.models.qwen4_exp import reference, units

    init, fired = units.PLE.__init__, collections.Counter()

    def planted(self, ctx, **params):
        init(self, ctx, **params)
        streams, eps, dilation = self.n, self.eps, self.window // (params.get("kernel", 4) - 1)
        kernel = self._block

        def block(key, value, r, w_key, w_query, w_conv, conv, state, slots, query_start, has_init):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return kernel(key, value, r, w_key, w_query, w_conv, conv, state, slots, query_start, has_init)
            fired["eager"] += 1                        # (the oracle syncs: graph captures keep the kernel)
            return reference.ple_block(key, value, r, w_key, w_query, w_conv, conv, state, slots, query_start,
                                       has_init, streams, dilation, eps)
        self._block = block
    with mock.patch.object(units.PLE, "__init__", planted), mock.patch.object(reference, "_gate", torch.sigmoid):
        yield
    print(f"plant ple-gate-no-sqrt fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def verify_writes_state() -> Iterator[None]:
    """Speculation on a recurrent mixer: a verify row's delta rule writes its final state over the live one (no
    sink), so the replay starts from the state after every draft, rejected ones included. Reports how often it fired:
    verify steps (the group's first layer's verify call; the rewind's `out_slots` are its slots), eagerly and in graph
    captures; the startup profile and graph warm-up are included."""
    from holon_std.mixers.gdn.units import GDN

    call, fired = GDN._rule_call, collections.Counter()

    def live(self, rule, handle, mixed, a, b, ssm_state, slots, has_init, snapshot=None, out_slots=None):
        if out_slots is not None and out_slots is not slots and self._state[2] == 0:
            fired[_when()] += 1
        return call(self, rule, handle, mixed, a, b, ssm_state, slots, has_init, snapshot, None)

    with mock.patch.object(GDN, "_rule_call", live):
        yield
    print(f"plant verify-writes-state fired: {dict(fired)}", file=sys.stderr)


def _arm_count(fired: list, owner, make: Callable[[], torch.Tensor]) -> torch.Tensor:
    """A neighbour plant's count of changed rows for the engine `owner` belongs to (made on its first call), kept in
    build order with the engine's settings, so each arm's dose is printed apart (`_print_arms`)."""
    count = getattr(owner, "_plant_fired", None)
    if count is None:
        count = owner._plant_fired = make()
        fired.append((owner.cfg, count))
    return count


def _print_arms(name: str, fired: list) -> None:
    arms = "; ".join(f"{cfg.max_seqs} seq{'s' * (cfg.max_seqs > 1)}, depth {int(cfg.overlap)}"
                     f"{', prefix on' * bool(cfg.prefix_cache)}: {int(count)}" for cfg, count in fired)
    print(f"plant {name} fired (rows changed, per engine in build order): {arms}", file=sys.stderr)


@contextlib.contextmanager
def neighbour_verify(what: str, every: int = 1) -> Iterator[None]:
    """Speculation, across slots (any mixer): a verify row takes what the step's next row has ((i + 1) mod the rows;
    at one sequence the row is its own neighbour, a no-op). `token`: its next input token, where that id is divisible
    by `every`, so the device's last token (fed at depth 1) is another sequence's and the state at that position is
    computed from it. `accept`: the accepted count its length keeps, so it keeps rejected drafts' state or drops
    accepted tokens' (`every` unused). Reports the rows it changed per engine, counted on the device (a captured
    step's replays included)."""
    from holon.core.executor import Executor

    store, fired = Executor._store, []

    def planted(self, ctx, tokens, accepts=None):
        out = store(self, ctx, tokens, accepts)
        if accepts is not None:
            width = int(ctx.batch.plan.n_logits.max())
            slots = ctx.batch.dev.slots[ctx.batch.dev.logits_rows.view(-1, width)[:, 0]]
            real = slots != self.state.padding_slot              # graph padding rows come last
            nxt = (torch.arange(len(slots), device=slots.device) + 1) % real.sum().clamp(min=1)
            if what == "token":
                mine = self.last_token[slots]
                taken = torch.where(real & (mine[nxt] % every == 0), mine[nxt], mine)
                self.last_token[slots] = taken
            else:
                mine, taken = accepts, torch.where(real, accepts[nxt], accepts)
                self.num_computed[slots] += taken - accepts
            changed = (taken != mine).sum()            # (the first call is eager: the startup profile's)
            _arm_count(fired, self, lambda: torch.zeros_like(changed)).add_(changed)
        return out
    with mock.patch.object(Executor, "_store", planted):
        yield
    _print_arms(f"neighbour-{what}" + (f", every {every}" if every > 1 else ""), fired)


@contextlib.contextmanager
def unmasked_padding() -> Iterator[None]:
    """Speculative verification ignores `n_draft`: every column of a verify row counts as a real draft, so padding
    and a drafter's stale rows past its real drafts (tokens and laws) can be accepted (docs/dev/m04-spec.md §5)."""
    from holon_std.spec.greedy import verifier as greedy
    from holon_std.spec.rejection import verifier as rejection

    def unmasked(verify):
        def planted(logits, ctx):
            n_draft = ctx.seq_table.n_draft
            before = n_draft.clone()
            n_draft.fill_(ctx.seq_table.draft_tokens.shape[1])
            try:
                return verify(logits, ctx)
            finally:
                n_draft.copy_(before)
        return planted

    with contextlib.ExitStack() as stack:
        for module in (greedy, rejection):
            planted = unmasked(module.verify)
            stack.enter_context(mock.patch.object(module, "verify", planted))
            stack.enter_context(mock.patch.object(module.Plugin, "verify", staticmethod(planted)))
        yield


@contextlib.contextmanager
def dflash_tap_offset() -> Iterator[None]:
    """DFlash reads the target one layer late: the residual stream after layer id + 1 for each `target_layer_ids`
    entry (llama.cpp's stored numbering, the next layer's input, taken as HF's)."""
    from holon_plugins.drafters.dflash import plugin

    taps = plugin.tap_layers
    with mock.patch.object(plugin, "tap_layers", lambda cfg: tuple(i + 1 for i in taps(cfg))):
        yield


@contextlib.contextmanager
def dflash_wrapped_head() -> Iterator[None]:
    """DFlash scores its candidates with the target's head as the model applies it (Muse Glimmer: scaled and
    soft-capped, M9), not raw (docs/dev/v1-muse-glimmer.md D12): the top-k is the same (a monotone map), the
    selector's walk over it is not. Acts on drafters built inside the context."""
    from holon_plugins.drafters.dflash import plugin

    init = plugin.DFlashDrafter.__init__

    def planted(self, ctx, target, source):
        init(self, ctx, target, source)
        self.lm_head = target.shared("lm_head")
    with mock.patch.object(plugin.DFlashDrafter, "__init__", planted):
        yield


@contextlib.contextmanager
def wrong_block() -> Iterator[None]:
    """A prefix hit of two or more blocks adopts its first block's state in place of its last block's. (Swapping two
    adopted blocks would be no bug: keys are cached after RoPE, and attention over a prefix ignores its order.)"""
    from holon.core.prefix import PrefixIndex

    match = PrefixIndex.match

    def planted(self, keys, tokens):
        entries = match(self, keys, tokens)
        if len(entries) >= 2:
            entries = [*entries[:-1], dataclasses.replace(entries[-1], units=entries[0].units)]
        return entries
    with mock.patch.object(PrefixIndex, "match", planted):
        yield


@contextlib.contextmanager
def stale_device_token(every: int = 7) -> Iterator[None]:
    """After a sampled token id divisible by `every`, the next step's device-sourced input (depth 1) is the previous
    token."""
    from holon.core.executor import Executor

    store = Executor._store

    def planted(self, ctx, tokens, accepts=None):
        if accepts is not None:
            return store(self, ctx, tokens, accepts)
        slots = ctx.batch.dev.slots[ctx.batch.dev.logits_rows]
        before = self.last_token[slots]
        out = store(self, ctx, tokens, accepts)
        self.last_token[slots] = torch.where(tokens % every == 0, before, tokens)
        return out
    with mock.patch.object(Executor, "_store", planted):
        yield


@contextlib.contextmanager
def neighbour_commit() -> Iterator[None]:
    """Speculation, across slots, on the host: a verify row's commit keeps the length of the step's next verify row's
    accepted count ((i + 1) mod the rows; at one sequence, its own: a no-op) where that is fewer (more would claim
    the uncomputed last token: at depth 0 the host's length is exact); its emitted tokens stay right. Reports the
    rows it changed per engine."""
    from holon.core.engine import Engine, Status

    commit, fired = Engine._commit, []

    def planted(self, step):
        step.out.done.synchronize()
        verify = [seq for seq, _, m in step.rows if m > 1]
        accepts = step.out.accepts.tolist() if verify else []
        deltas = commit(self, step)
        if verify:                                  # (an engine that verified and changed nothing prints 0)
            count = _arm_count(fired, self, lambda: torch.zeros((), dtype=torch.int64))
        for i, seq in enumerate(verify):
            own, other = accepts[i], accepts[(i + 1) % len(verify)]
            if other < own and seq.status is Status.RUNNING:
                seq.num_computed -= own - other
                count.add_(1)
        return deltas
    with mock.patch.object(Engine, "_commit", planted):
        yield
    _print_arms("neighbour-commit", fired)


@contextlib.contextmanager
def _loaded(edit: Callable[..., tuple[str, torch.Tensor]] | None = None, cfg: dict | None = None,
            rename: Callable[[str], str] | None = None) -> Iterator[None]:
    """Every engine built inside loads `edit(name, tensor, config)` for each dense checkpoint tensor, `rename(name)`
    for every tensor (quantized ones included), with `cfg` over its weight source's configuration."""
    from holon.core import engine

    load_weights, resolve = engine.load_weights, engine.resolve_model
    config: dict = {}                                   # of the engine being built: resolved, then loaded

    def planted_resolve(plugins, c):
        source, plugin = resolve(plugins, c)
        config.clear()
        config.update(source.config(), **(cfg or {}))
        source.config = lambda: config
        return source, plugin

    def planted_load(model, ctx, tensors):
        renamed = ((rename(n) if rename else n, t) for n, t in tensors)
        return load_weights(model, ctx, (edit(n, t, config) if edit and isinstance(t, torch.Tensor) else (n, t)
                                         for n, t in renamed))
    with mock.patch.object(engine, "load_weights", planted_load), \
            mock.patch.object(engine, "resolve_model", planted_resolve):
        yield


def _transposed_attn_output(name, t, config):
    return name, (t.T.contiguous() if name.endswith(".attn_output.weight") else t)


def _gate_up_swapped(name, t, config):
    swap = {".ffn_gate.": ".ffn_up.", ".ffn_up.": ".ffn_gate."}
    return next((name.replace(a, b) for a, b in swap.items() if a in name), name), t


def _qk_permuted(name, t, config):
    """llama.cpp's HF -> GGUF rope permutation (convert_hf_to_gguf.py `permute`), applied where it must not be: Qwen
    files keep NEOX order."""
    if name.endswith((".attn_q.weight", ".attn_k.weight")):
        t = t.reshape(-1, 2, config["head_dim"] // 2, t.shape[-1]).transpose(1, 2).reshape(t.shape)
    return name, t


@contextlib.contextmanager
def ggml_wrong_type() -> Iterator[None]:
    """The first Q4_K `qlinear` built reads its blocks as Q4_0 (the same 144 bytes per 256 values)."""
    from holon_plugins.kernels.ggml_cuda import plugin

    init, done = plugin.QLinear.__init__, []

    def planted(self, ext, ctx, **facts):
        init(self, ext, ctx, **facts)
        if not done and self.type == plugin.TYPES["q4_k"]:
            self.type = plugin.TYPES["q4_0"]
            done.append(facts)
    with mock.patch.object(plugin.QLinear, "__init__", planted):
        yield
    print(f"plant ggml-wrong-type: {done}", file=sys.stderr)


@contextlib.contextmanager
def ggml_stale_q8_1(every: int = 97) -> Iterator[None]:
    """Every `every`-th `qlinear` call reads the activations of the previous call sharing its q8_1 workspace (same
    `in`) — what a workspace left stale by a skipped quantization holds; a call given a prepared input (D6, shared
    quantization) is handed the stale rows instead of it. Reports how often it fired on each path."""
    from holon_plugins.kernels.ggml_cuda import plugin

    call, last, calls, fired = plugin.QLinear.__call__, {}, itertools.count(1), collections.Counter()

    def planted(self, x, parts):
        rows = x.x if isinstance(x, plugin.Prepared) else x
        prev, last[self.k] = last.get(self.k), rows.clone()
        if next(calls) % every == 0 and prev is not None and len(prev) >= len(rows):
            fired[("mmvq" if len(rows) <= self.mmvq_rows else "mmq") + ("" if x is rows else ", prepared")] += 1
            x = prev[:len(rows)]
        return call(self, x, parts)
    with mock.patch.object(plugin.QLinear, "__call__", planted):
        yield
    print(f"plant ggml-stale-q8_1 fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qk_rope_kv_page_slot() -> Iterator[None]:
    """D3: `attention.qk_rope_kv@1` writes each token that opens a page (offset 0) into the page's second slot, only
    at page boundaries; the first slot keeps what it held. Reports how many calls it changed."""
    from holon_plugins.kernels.triton_attn import plugin

    call, fired = plugin.QkRopeKv.__call__, collections.Counter()

    def planted(self, q, k, v, positions, q_weight, k_weight, kv, unit, off):
        fired["calls"] += 1
        return call(self, q, k, v, positions, q_weight, k_weight, kv, unit, torch.where(off == 0, 1, off))
    with mock.patch.object(plugin.QkRopeKv, "__call__", planted):
        yield
    print(f"plant qk-rope-kv-page-slot fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def qk_rope_kv_decode_position() -> Iterator[None]:
    """D3: in decode steps (every row one token) the fused kernel rotates q and k at position + 1; prefill and verify
    rows are right. Reports how many decode calls it changed (graph captures included: the + 1 is captured)."""
    from holon_std.mixers.gqa import units

    project, fired = units.GQA.project_and_write, collections.Counter()

    def planted(self, x, ctx, kv):
        fused = self._fused
        if fused is None or not (ctx.batch.plan.n_query == 1).all():
            return project(self, x, ctx, kv)
        fired["decode"] += 1
        self._fused = lambda q, k, v, positions, *rest: fused(q, k, v, positions + 1, *rest)
        try:
            return project(self, x, ctx, kv)
        finally:
            self._fused = fused
    with mock.patch.object(units.GQA, "project_and_write", planted):
        yield
    print(f"plant qk-rope-kv-decode-position fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def window_left_off_by_one() -> Iterator[None]:
    """kernels.triton_attn's windowed prefill (docs/dev/v1-muse-glimmer.md §3) one key wide on the left: the row at p
    sees the key at p − W too (its mask and its walk's first key alike). Its L0 at W 16 fails
    (plugins/tests/test_attention_kv_quant.py). Reports how often it fired."""
    from holon_plugins.kernels.triton_attn import plugin

    prefill, fired = plugin.paged_prefill, collections.Counter()

    def planted(*args, window: int = 0, **kw):
        if window:
            fired[_when()] += 1
        return prefill(*args, window=window + 1 if window else 0, **kw)
    with mock.patch.object(plugin, "paged_prefill", planted):
        yield
    print(f"plant window-left-off-by-one fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def prefill_window_off() -> Iterator[None]:
    """kernels.triton_attn's windowed prefill unmasked (causal over every key; docs/dev/v1-muse-glimmer.md §4 2(c)),
    the decode kernels' window right: decode rows differ from a prefill's past the window, so 2(c)'s decode pair
    fails. Reports how often it fired."""
    from holon_plugins.kernels.triton_attn import plugin

    prefill, fired = plugin.paged_prefill, collections.Counter()

    def planted(*args, window: int = 0, **kw):
        if window:
            fired[_when()] += 1
        return prefill(*args, window=0, **kw)
    with mock.patch.object(plugin, "paged_prefill", planted):
        yield
    print(f"plant prefill-window-off fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def _moe(layer: int | None = None, init: Callable[[dict], dict] | None = None,
         topk: Callable | None = None, combine: Callable | None = None, merge_swapped: bool = False) -> Iterator[None]:
    """MoE bugs in the engine's std.moe unit, in every layer or only `layer`: its constructor arguments changed by
    `init`, its routing or combine kernel's arguments or results changed, or its gate/up merge given up first."""
    from holon_std.moe import units

    construct, merge = units.MoE.__init__, units.ExpertLinear.merge

    def planted_init(self, ctx, **kw):
        here = layer is None or kw.get("layer") == layer
        construct(self, ctx, **(init(kw) if init and here else kw))
        if here and topk:
            def route(f, x):                    # (weights, ids, the gate/up input): the routing planted
                weights, ids, xin = f(x)
                return *topk(weights, ids, kw["experts"]), xin
            self._route = functools.partial(route, self._route)
        if here and combine:
            self._combine = functools.partial(lambda f, y, w, out: f(*combine(y, w), out), self._combine)
    with mock.patch.object(units.MoE, "__init__", planted_init), \
            mock.patch.object(units.ExpertLinear, "merge",
                              staticmethod(lambda gate, up: merge(up, gate) if merge_swapped else merge(gate, up))):
        yield


def _swap_gate_up_experts(name: str) -> str:
    swap = {".ffn_gate_exps.": ".ffn_up_exps.", ".ffn_up_exps.": ".ffn_gate_exps."}
    return next((name.replace(a, b) for a, b in swap.items() if a in name), name)


@contextlib.contextmanager
def qlinear_fixup(bits: int, name: str) -> Iterator[None]:
    """docs/dev/v1-moe-prefill.md D5 (dense `qlinear` mmq calls of up to `call_rows` rows): kernels.ggml_cuda's mmq
    plant
    `bits` on every stream-k fixup of a dense call past one 512-row chunk — 1, `qlinear-partials-bf16`, rounds the
    blocks' partials to bf16 before the fixup adds them (near the bound); 2, `qlinear-large-no-fixup`, skips the fixup
    (far). Reports how many such fixups launched and how many it planted: zero means the plant never fired on that
    card and shape (calls that tile need no fixup)."""
    import torch
    from holon_plugins.kernels.ggml_cuda import extension

    major, minor = torch.cuda.get_device_capability()
    lib = extension.load(10 * major + minor)
    lib.mmq_fixups()                                       # zero the counters
    before = lib.mmq_plant(bits)
    try:
        yield
    finally:
        lib.mmq_plant(before)
        launched, planted = lib.mmq_fixups()
        print(f"plant {name} fired: {{'fixups': {launched}, 'planted': {planted}}}", file=sys.stderr)


@contextlib.contextmanager
def router_prefill(name: str) -> Iterator[None]:
    """docs/dev/v1-moe-prefill.md D3 (`moe_router@1` on prompt chunks, kernels.ggml_cuda's router GEMM):
    `router-prefill-
    bf16-logits` rounds a chunk's f32 logits to bf16 before the selection (near the bound: ties and near-ties move);
    `router-prefill-short-k` sums them over hidden less its last 256 values (far). Reports the chunks it changed."""
    from holon_plugins.kernels.ggml_cuda import plugin

    logits, fired = plugin.MoeRouter._logits, collections.Counter()

    def planted(self, x, router):
        fired["chunks"] += 1
        if name == "router-prefill-short-k":
            x = x.clone()
            x[:, -256:] = 0
            return logits(self, x, router)
        return logits(self, x, router).bfloat16().float()
    with mock.patch.object(plugin.MoeRouter, "_logits", planted):
        yield
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def ggml_experts_wrong_type() -> Iterator[None]:
    """The first expert stack of a type with a same-size twin is read as the twin (IQ3_S as Q3_K, Q4_K as Q4_0: 110
    and 144 bytes per 256 values)."""
    from holon_plugins.kernels.ggml_cuda import plugin

    twin = {plugin.TYPES["iq3_s"]: plugin.TYPES["q3_k"], plugin.TYPES["q4_k"]: plugin.TYPES["q4_0"]}
    init, done = plugin.LinearExperts.__init__, []

    def planted(self, ext, ctx, **facts):
        init(self, ext, ctx, **facts)
        if not done and self.type in twin:
            self.type = twin[self.type]
            done.append(facts)
    with mock.patch.object(plugin.LinearExperts, "__init__", planted):
        yield
    print(f"plant ggml-experts-wrong-type: {done}", file=sys.stderr)


@contextlib.contextmanager
def ggml_experts_stale_q8_1(every: int = 97) -> Iterator[None]:
    """Every `every`-th expert call reads the activations of the previous call with the same `in` and rows per token
    (what a stale q8_1 input would hold; it models a stale per-token input, not a stale compacted buffer); a call
    given a router-prepared input is handed the stale rows instead of it. Reports how often it fired on each path."""
    from holon_plugins.kernels.ggml_cuda import plugin

    call, last, calls, fired = plugin.LinearExperts.__call__, {}, itertools.count(1), collections.Counter()

    def planted(self, x, parts, ids, **kw):                         # (`sparse=True`: D8g's parts)
        rows = x.x if isinstance(x, plugin.Prepared) else x           # a router-prepared input (step 3c)
        key = (self.k, rows.shape[1])
        prev, last[key] = last.get(key), rows.clone()
        if next(calls) % every == 0 and prev is not None and len(prev) >= len(rows):
            fired[("mmvq" if len(rows) <= self.mmvq_tokens else "mmq") + ("" if x is rows else ", prepared")] += 1
            x = prev[:len(rows)]
        return call(self, x, parts, ids, **kw)
    with mock.patch.object(plugin.LinearExperts, "__call__", planted):
        yield
    print(f"plant ggml-experts-stale-q8_1 fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def _fp4_blocks_edited(elem: str, edit: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """kernels.ggml_cuda's repack of `elem` (what `prepare` holds) with its ggml blocks edited: `edit(blocks [rows,
    blocks per row, block bytes])`."""
    from holon_plugins.kernels.ggml_cuda import plugin

    blocks = plugin._blocks

    def planted(e, w, s):
        out = blocks(e, w, s)
        return out if e != elem else edit(out.view(len(out), -1, plugin.BLOCKS[e][1]).clone()).view(len(out), -1)
    with mock.patch.object(plugin, "_blocks", planted):
        yield


def _nibbles_swapped(b: torch.Tensor) -> torch.Tensor:
    b[..., 4:] = (b[..., 4:] >> 4) | (b[..., 4:] << 4)
    return b


def _sub_scales_permuted(b: torch.Tensor) -> torch.Tensor:
    b[..., :4] = b[..., :4].flip(-1)
    return b


def _e8m0_off_by_one(b: torch.Tensor) -> torch.Tensor:
    b[..., 0] += 1
    return b


@contextlib.contextmanager
def scale2_by_slot() -> Iterator[None]:
    """N4: mmq with ids (down) scales each slot by `scale2[slot]`, not by its expert's."""
    from holon_plugins.kernels.ggml_cuda import plugin

    def planted(y, scale, ids):
        y.mul_(scale[torch.arange(ids.shape[1], device=ids.device).expand_as(ids)][..., None])
    with mock.patch.object(plugin.LinearExperts, "_scale_slots", staticmethod(planted)):
        yield


@contextlib.contextmanager
def scale2_after_swiglu() -> Iterator[None]:
    """N5: mmq's gate/up SwiGLU takes `scale2` after the product (silu(g)·u·s_g·s_u), not on each half before it — on
    the unfused path (mmq's f32 output, then our SwiGLU), which the plant forces where mmq's store would fuse it
    (docs/dev/v1-moe-prefill.md D4: the fused store's scales are held by the same bitwise check against our SwiGLU)."""
    from holon_plugins.kernels.ggml_cuda import plugin

    init = plugin.LinearExperts.__init__

    def unfused(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.glu_store = False

    def planted(self, gate_up, y, gate_scale, up_scale, ids):
        self.lib.swiglu(gate_up, y, None, None, None)
        if up_scale is not None:
            y.mul_((gate_scale * up_scale)[ids][..., None])
    with mock.patch.object(plugin.LinearExperts, "_swiglu", planted), \
            mock.patch.object(plugin.LinearExperts, "__init__", unfused):
        yield


@contextlib.contextmanager
def ggml_prec_default() -> Iterator[None]:
    """N6, N6b: every mmq call leaves dst's `op_params[3]` zero (llama.cpp's default precision: native W4A4 for FP4
    types on Blackwell), whatever its spec's mode."""
    from holon_plugins.kernels.ggml_cuda import plugin

    init = plugin._Matmul.__init__

    def planted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.prec = 0
    with mock.patch.object(plugin._Matmul, "__init__", planted):
        yield


@contextlib.contextmanager
def fp4_tail_not_zeroed() -> Iterator[None]:
    """M4: the `fp4` spec's tail after each FP4 tensor left as found (here 0xFF: NaN scales), not zeroed."""
    from holon_plugins.kernels.ggml_cuda import plugin

    def planted(blocks, nbytes, copy=True):
        buf = torch.full((blocks.numel() + nbytes,), 0xFF, dtype=torch.uint8, device=blocks.device)
        out = buf[:blocks.numel()].view(blocks.shape)
        return out.copy_(blocks) if copy else out
    with mock.patch.object(plugin, "with_tail", planted):
        yield


@contextlib.contextmanager
def _part_scaled(module: str, role: str, factor: float) -> Iterator[None]:
    """N8, N8b, P7: `module`'s `role` part (NVFP4 `scale2`, FP8 block `scale`) read × `factor` by std.weights.hf
    (the judge reads the checkpoint itself)."""
    from holon_std.weights.hf import quant

    load = quant.load

    def planted(d, m, get):
        q = load(d, m, get)
        if m.name == module and role in q.parts:
            q.parts[role] = q.parts[role] * factor
        return q
    with mock.patch.object(quant, "load", planted):
        yield


def fp4_plants(layer: int) -> dict[str, Callable[[], contextlib.AbstractContextManager[None]]]:
    """kernels.ggml_cuda's FP4 plants (docs/dev/m06-lowp.md §4.8), the scale2 ones at `layer`'s o_proj."""
    o_proj = f"model.layers.{layer}.self_attn.o_proj"
    return {
        "nvfp4-repack-nibbles-swapped": lambda: _fp4_blocks_edited("nvfp4", _nibbles_swapped),            # N2
        "nvfp4-repack-scales-permuted": lambda: _fp4_blocks_edited("nvfp4", _sub_scales_permuted),        # N3
        "nvfp4-scale2-by-slot": scale2_by_slot,                                                            # N4
        "nvfp4-scale2-after-swiglu": scale2_after_swiglu,                                                  # N5
        "ggml-prec-default": ggml_prec_default,                                                            # N6, N6b
        "nvfp4-o-proj-scale2-1.25": lambda: _part_scaled(o_proj, "scale2", 1.25),                         # N8
        "nvfp4-o-proj-scale2-1.1": lambda: _part_scaled(o_proj, "scale2", 1.1),                           # N8b
        "mxfp4-repack-scale-off-by-one": lambda: _fp4_blocks_edited("mxfp4", _e8m0_off_by_one),           # M1
        "fp4-tail-not-zeroed": fp4_tail_not_zeroed}                                                         # M4


@contextlib.contextmanager
def _fp8_kernel(scale: Callable | None = None, weight: Callable | None = None,
                act_quant: Callable | None = None) -> Iterator[None]:
    """kernels.triton_fp8 misreading its operands: every call's block scales (`scale(s)`, both paths), W8A16's weight
    bytes (`weight(w)`, decode) or W8A8's activation quantizer (`act_quant`, prefill) replaced."""
    from holon_plugins.kernels.triton_fp8 import kernel

    decode, prefill = kernel.decode, kernel.prefill

    def planted_decode(x, w, s, out_dtype, cfg):
        return decode(x, weight(w) if weight else w, scale(s) if scale else s, out_dtype, cfg)

    def planted_prefill(x, w, s, out_dtype, cfg):
        return prefill(x, w, scale(s) if scale else s, out_dtype, cfg)
    with (mock.patch.object(kernel, "decode", planted_decode), mock.patch.object(kernel, "prefill", planted_prefill),
          mock.patch.object(kernel, "act_quant", act_quant or kernel.act_quant)):
        yield


def _column_major(s: torch.Tensor) -> torch.Tensor:
    """P1: the block scales `[out / 128, in / 128]` read as if stored column-major (a transposed index)."""
    return s.reshape(s.shape[1], s.shape[0]).T.contiguous()


def _subnormals_as_normals(w: torch.Tensor) -> torch.Tensor:
    """P4: e4m3 subnormals (exponent field 0, mantissa m > 0: m · 2^-9) decoded as normals ((1 + m / 8) · 2^-6)."""
    mag = w & 0x7F
    return torch.where((mag > 0) & (mag < 8), w | 0x08, w)


def _act_scale_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """P3: W8A8's activation scale per row, not per row and 128 columns."""
    a_s = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448
    q = (x.float() / a_s).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, a_s.expand(-1, x.shape[1] // 128).contiguous()


def fp8_plants(layer: int) -> dict[str, Callable[[], contextlib.AbstractContextManager[None]]]:
    """kernels.triton_fp8's plants (docs/dev/m06-lowp.md §4.8, P1–P4) and a checkpoint's FP8 scales misread at
    `layer`'s o_proj (P7). The kernel ones wrap its calls in Python: eager steps only (module docstring)."""
    return {
        "fp8-scale-transposed": lambda: _fp8_kernel(scale=_column_major),                                  # P1
        "fp8-scale-k-shifted": lambda: _fp8_kernel(scale=lambda s: s.roll(-1, 1)),                         # P2
        "fp8-act-scale-per-token": lambda: _fp8_kernel(act_quant=_act_scale_per_token),                    # P3
        "fp8-subnormals-as-normals": lambda: _fp8_kernel(weight=_subnormals_as_normals),                   # P4
        "fp8-o-proj-scales-1.25": lambda: _part_scaled(f"model.layers.{layer}.self_attn.o_proj", "scale", 1.25)}  # P7


def _hf_experts(layer: int, edit: Callable[[int, str], tuple[int, str]]) -> Callable[[str], str]:
    """A rename of HF per-expert tensor names in `layer`: (expert, projection) -> (expert, projection)."""
    import re

    pattern = re.compile(rf"model\.layers\.{layer}\.mlp\.experts\.(\d+)\.(\w+)_proj\.weight")

    def rename(name: str) -> str:
        m = pattern.fullmatch(name)
        if m is None:
            return name
        e, proj = edit(int(m[1]), m[2])
        return f"model.layers.{layer}.mlp.experts.{e}.{proj}_proj.weight"
    return rename


def hf_moe_plants(layer: int, experts: int) -> dict[str, Callable[[], contextlib.AbstractContextManager[None]]]:
    """The bf16 HF path's plants (docs/dev/m02-moe.md §4.6), in `layer` of a model with `experts` experts."""
    swap = {"gate": "up", "up": "gate"}
    return {
        "hf-stack-off-by-one": lambda: _loaded(rename=_hf_experts(layer, lambda e, p: ((e + 1) % experts, p))),
        "hf-gate-up-swapped": lambda: _loaded(rename=_hf_experts(layer, lambda e, p: (e, swap.get(p, p)))),
        "hf-two-experts-swapped": lambda: _loaded(rename=_hf_experts(layer, lambda e, p: ({0: 1, 1: 0}.get(e, e), p))),
        "hf-renormalize-ignored": lambda: _moe(init=lambda kw: kw | {"renormalize": False})}


@contextlib.contextmanager
def _hf_dialect(**changes) -> Iterator[None]:
    """Every dialect std.weights.hf picks, with `changes` (a misread producer convention)."""
    from holon_std.weights.hf import quant

    pick = quant.dialect
    with mock.patch.object(quant, "dialect", lambda qc: dataclasses.replace(pick(qc), **changes)):
        yield


@contextlib.contextmanager
def _hf_grouped(edit: Callable[[dict], dict]) -> Iterator[None]:
    """std.weights.hf's grouping with modules re-pointed: `edit(quantized modules by name)` returns the ones it
    changes (a dialect pairing a part with the wrong module)."""
    from holon_std.weights.hf import quant

    group = quant.group

    def planted(d, header):
        plan, checks = group(d, header)
        changed = edit({m.name: m for m in plan if isinstance(m, quant.Module)})
        return [changed.get(m.name, m) if isinstance(m, quant.Module) else m for m in plan], checks
    with mock.patch.object(quant, "group", planted):
        yield


def _part_from(modules: dict, name: str, other: str, role: str = "scale") -> dict:
    """Module `name` with `other`'s `role` part."""
    m = modules[name]
    return {name: dataclasses.replace(m, parts=m.parts | {role: modules[other].parts[role]})}


def _expert_scales_shifted(layer: int, role: str = "scale") -> Callable[[dict], dict]:
    """Each expert of `layer` takes the next expert's `role` part (that stack off by one)."""
    def edit(modules: dict) -> dict:
        prefix, changed = f"model.layers.{layer}.mlp.experts.", {}
        experts = len({n.split(".")[5] for n in modules if n.startswith(prefix)})
        for name in modules:
            if name.startswith(prefix):
                e, proj = name.removeprefix(prefix).split(".")
                changed |= _part_from(modules, name, f"{prefix}{(int(e) + 1) % experts}.{proj}", role)
        return changed
    return edit


@contextlib.contextmanager
def _gate_up_merge_gate_scales() -> Iterator[None]:
    """A dense gate/up merge that keeps gate's scale rows for up's half too."""
    from holon_std.ops import units

    merged_parts = units._merged_parts

    def planted(us):
        parts = merged_parts(us)
        if parts is not None and len(us) == 2 and "scale" in parts:
            parts["scale"] = torch.cat([us[0].parts["scale"]] * 2)
        return parts
    with mock.patch.object(units, "_merged_parts", planted):
        yield


@contextlib.contextmanager
def _gate_up_scale2_swapped() -> Iterator[None]:
    """An expert gate/up merge whose per-tensor `scale2` rows are swapped (up's for gate's half, and back)."""
    from holon_std.moe import units

    merge = units.ExpertLinear.merge

    def planted(gate, up):
        merged = merge(gate, up)
        if merged is not None and "scale2" in merged.parts:
            merged.parts["scale2"] = merged.parts["scale2"].flip(0)
        return merged
    with mock.patch.object(units.ExpertLinear, "merge", staticmethod(planted)):
        yield


@contextlib.contextmanager
def _mxfp4_scales_edited(edit: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """The dialects' MXFP4 normalization yielding `edit(scale)`."""
    from holon_std.weights.hf.quant import base

    normalize = base.NORMALIZE["mxfp4"]
    with mock.patch.dict(base.NORMALIZE, {"mxfp4": lambda weight, scale: normalize(weight, edit(scale))}):
        yield


def hf_quant_plants(layer: int) -> dict[str, Callable[[], contextlib.AbstractContextManager[None]]]:
    """Quantized HF checkpoints' Tier A and structural plants (docs/dev/m06-lowp.md §4.8: N1, T1, M3, M5, P5, P6; M2 is
    `hf-stack-off-by-one`; and the per-tensor `scale2` stack off by one or its gate/up rows swapped in the merge), the
    one-layer ones in `layer`."""
    attn = f"model.layers.{layer}.self_attn"
    return {
        "ct-global-not-inverted": lambda: _hf_dialect(inverted=frozenset()),                          # N1
        "dialect-k-scale-on-v": lambda: _hf_grouped(                                                   # T1
            lambda m: _part_from(m, f"{attn}.v_proj", f"{attn}.k_proj")),
        "mxfp4-scale-as-e4m3": lambda: mock.patch(                                                     # M3
            "holon_std.weights.hf.reference.e8m0", lambda s: s.view(torch.float8_e4m3fn).float()),
        # M5; a 0 byte would wrap to 0xFF (NaN, refused at load): none in the real files or the fixtures
        "mxfp4-scale-halved": lambda: _mxfp4_scales_edited(lambda s: s - 1),
        "gate-up-merge-gate-scales": _gate_up_merge_gate_scales,                                       # P5
        "hf-scale-stack-off-by-one": lambda: _hf_grouped(_expert_scales_shifted(layer)),               # P6
        "hf-scale2-stack-off-by-one": lambda: _hf_grouped(_expert_scales_shifted(layer, "scale2")),
        "hf-gate-up-scale2-swapped": _gate_up_scale2_swapped}


def moe_plants(layer: int) -> dict[str, Callable[[], contextlib.AbstractContextManager[None]]]:
    """Tier A's MoE plants (docs/dev/m02-moe.md §4.6), the one-layer ones at `layer`."""
    return {
        "moe-renormalize-off": lambda: _moe(init=lambda kw: kw | {"renormalize": False}),
        "moe-renormalize-off-one-layer": lambda: _moe(layer, init=lambda kw: kw | {"renormalize": False}),
        "moe-ids-shifted-one-layer": lambda: _moe(layer, topk=lambda w, ids, experts: (w, (ids + 1) % experts)),
        "moe-gate-up-swapped": lambda: _loaded(rename=_swap_gate_up_experts),
        "moe-top-k-7": lambda: _moe(init=lambda kw: kw | {"top_k": kw["top_k"] - 1}),
        "moe-combine-slots-reversed": lambda: _moe(combine=lambda y, w: (y, w.flip(-1).contiguous())),
        "moe-merge-up-first": lambda: _moe(merge_swapped=True)}


@contextlib.contextmanager
def _qwen35_facts(**changes) -> Iterator[None]:
    """models.qwen3_5's recipe reading `changes` into its facts (a misread configuration or file)."""
    from holon_plugins.models.qwen3_5 import recipe

    facts = recipe._facts
    with mock.patch.object(recipe, "_facts", lambda c, s: facts(c, s) | changes):
        yield


@contextlib.contextmanager
def _qwen35_transform(name: str, fn: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """One of models.qwen3_5's weight-map value transforms replaced (a misread GGUF tensor)."""
    from holon.core.plugins import Registry

    get = Registry.get

    def planted(self, key):
        return fn if key == name else get(self, key)
    with mock.patch.object(Registry, "get", planted):
        yield


@contextlib.contextmanager
def qwen35_gate_one_block() -> Iterator[None]:
    """The attention output gate split as q's whole block, then the gate's (not per head)."""
    from holon_std.mixers.gqa import units

    projections = units.GQA._projections

    def planted(self, x):
        q, k, v, gate = projections(self, x)
        if self.gated:            # each head's [queries, gate] taken from the block split instead
            t, width = q.shape[0], self.heads * self.head_dim
            flat = q.reshape(t, 2 * width)
            q = torch.cat([flat[:, :width].reshape(t, self.heads, self.head_dim),
                           flat[:, width:].reshape(t, self.heads, self.head_dim)], dim=-1)
        return q, k, v, gate
    with mock.patch.object(units.GQA, "_projections", planted):
        yield


@contextlib.contextmanager
def qwen35_stale_state() -> Iterator[None]:
    """Every row reads its recurrent-state unit, also a row that starts a request (has-initial-state forced)."""
    from holon_std.mixers.gdn import units

    prepare = units.Planner.prepare_device

    def planted(self, meta, ctx):
        prepare(self, meta, ctx)
        meta.has_init = torch.ones_like(meta.has_init)
    with mock.patch.object(units.Planner, "prepare_device", planted):
        yield


@contextlib.contextmanager
def qwen35_qk_unnormalized() -> Iterator[None]:
    """The delta rule without its q/k l2 normalisation."""
    from holon_plugins.kernels.fla import plugin

    def without(fn):
        return functools.wraps(fn)(lambda *a, **kw: fn(*a, **(kw | {"use_qk_l2norm_in_kernel": False})))
    with mock.patch.object(plugin, "chunk_gated_delta_rule", without(plugin.chunk_gated_delta_rule)), \
            mock.patch.object(plugin, "fused_sigmoid_gating_delta_rule_update",
                              without(plugin.fused_sigmoid_gating_delta_rule_update)):
        yield


@contextlib.contextmanager
def qwen35_conv_state_dropped() -> Iterator[None]:
    """The causal conv forgets its carried inputs between prefill chunks (a later chunk restarts its window); decode
    rows keep theirs, so one-shot prefill and decode stay correct and only chunked prefill differs."""
    from holon_plugins.kernels.gdn_triton import plugin

    call = plugin.CausalConv1d.__call__

    def planted(self, x, weight, state, slots, query_start, has_init):
        decode = (query_start[1:] - query_start[:-1]) == 1
        return call(self, x, weight, state, slots, query_start, has_init & decode.to(has_init.dtype))
    with mock.patch.object(plugin.CausalConv1d, "__call__", planted):
        yield


@contextlib.contextmanager
def payload_one_block_early() -> Iterator[None]:
    """A published payload filed at the block before its position (a hit there resumes from a later state)."""
    from holon.core import state

    register = state.StateManager.register

    def planted(self, seq, spec, at, payload, done=None):
        register(self, seq, spec, at - self.index.block, payload, done)
    with mock.patch.object(state.StateManager, "register", planted):
        yield


@contextlib.contextmanager
def padding_on_a_real_slot() -> Iterator[None]:
    """Graph padding rows on request slot 0 instead of the padding slot (their writes land in a real request)."""
    from holon.core import executor

    padded = executor.padded
    with mock.patch.object(executor, "padded", lambda plan, rows, slot: padded(plan, rows, 0)):
        yield


@contextlib.contextmanager
def k_zero_undeclared() -> Iterator[collections.Counter]:
    """`std.spec.fixed_k` answers 0 every fourth time it is asked while its `ks()` still declares no 0, so the start
    captured no graph of width 1 for its buckets (docs/dev/v1-graph-mem.md D5). Signal: the serve check
    (`bench/serve_memory.py --plant`) counts those steps eager (`graph_misses` > 0), with no graph captured and no
    memory taken while serving."""
    from holon_std.spec.fixed_k.plugin import FixedK

    fired, k = collections.Counter(), FixedK.k

    def planted(self, seqs) -> int:
        fired["asked"] += 1
        if fired["asked"] % 4:
            return k(self, seqs)
        fired["zero"] += 1
        return 0
    with mock.patch.object(FixedK, "k", planted):
        yield fired


@contextlib.contextmanager
def mask_rows_not_reset() -> Iterator[None]:
    """A step with constrained rows stages their logits rows without the padding (an index past the step's rows) up
    to its count of logits rows. An eager step reads only the staged ones, but a graph replay reads as many as it was
    captured with, so it masks the rows past them by indices earlier steps left: a free request on a row a
    constrained one held is masked as that one (docs/dev/m05-grammar.md §3.6). Signal: the graphed run's tokens differ
    from
    the eager run's on the same padded plans (plugins/tests/test_ngram.py)."""
    from holon.core.inputs import Uploader

    put = Uploader.put

    def planted(self, name, values):
        if name == "mask_rows" and (real := values[values < len(values)]).size:
            values = real
        return put(self, name, values)
    with mock.patch.object(Uploader, "put", planted):
        yield


@contextlib.contextmanager
def mask_column_shift() -> Iterator[None]:
    """grammar.xgrammar masks verify column j with the matcher's state after j + 1 drafts instead of j."""
    from holon_plugins.grammar.xgrammar import plugin

    probe = plugin.probe

    def planted(matcher, drafts, out, stop_row):
        if not drafts or not matcher.accept_token(drafts[0]):
            return probe(matcher, drafts, out, stop_row)
        refused = probe(matcher, drafts[1:], out, stop_row)
        matcher.rollback(1)
        return refused
    with mock.patch.object(plugin, "probe", planted):
        yield


@contextlib.contextmanager
def no_rollback_after_probe() -> Iterator[None]:
    """grammar.xgrammar's probe leaves the matcher at the drafts it accepted (xgrammar's rollback does nothing)."""
    import xgrammar

    with mock.patch.object(xgrammar.GrammarMatcher, "rollback", lambda self, n: None):
        yield


def _int32(words: torch.Tensor) -> torch.Tensor:
    """int64 values in [0, 2³²) as the int32 words with the same bits."""
    return torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)


@contextlib.contextmanager
def mask_bit_order() -> Iterator[None]:
    """grammar.xgrammar's apply reads bit 31 − t of a mask word for token 32·w + t."""
    from holon_plugins.grammar.xgrammar import kernel

    apply = kernel.apply

    def planted(logits, mask, rows):
        bits = torch.arange(32, device=mask.device)
        flipped = (((mask.long()[..., None] >> bits) & 1) << (31 - bits)).sum(-1)
        apply(logits, _int32(flipped), rows)
    with mock.patch.object(kernel, "apply", planted):
        yield


@contextlib.contextmanager
def stop_tokens_masked() -> Iterator[None]:
    """A completed constraint's mask omits the stop tokens (xgrammar's fill, planted)."""
    import xgrammar

    fill = xgrammar.GrammarMatcher.fill_next_token_bitmask

    def planted(self, bitmask, index=0, **kwargs):
        out = fill(self, bitmask, index, **kwargs)
        if self.is_completed():
            for t in self.stop_token_ids:
                bitmask[index, t >> 5] &= int(_int32(torch.tensor(~(1 << (t & 31)) & 0xFFFFFFFF)))
        return out
    with mock.patch.object(xgrammar.GrammarMatcher, "fill_next_token_bitmask", planted):
        yield


@contextlib.contextmanager
def closing_tokens_masked() -> Iterator[None]:
    """grammar.xgrammar never allows a token holding `}` or `]` (no JSON can close)."""
    from holon_plugins.grammar.xgrammar import plugin

    fill, closing = plugin.XGrammar.fill, {}

    def planted(self, rows, buf):
        fill(self, rows, buf)
        if id(self) not in closing:
            ids = torch.tensor([i for i, t in enumerate(self.info.decoded_vocab) if b"}" in t or b"]" in t])
            words = torch.zeros(buf.shape[1], dtype=torch.int64).index_add_(0, ids >> 5, 1 << (ids & 31))
            closing[id(self)] = _int32(~words & 0xFFFFFFFF).numpy()
        buf &= closing[id(self)]
    with mock.patch.object(plugin.XGrammar, "fill", planted):
        yield


def _store_tap(tap: Callable) -> contextlib.AbstractContextManager:
    """`tap(store, step, record)` on every tiered store built inside the context (as a route tap)."""
    from holon_std.tiered import store as tiered

    init = tiered.TieredStore.__init__

    def planted(self, ctx, **kw):
        init(self, ctx, **kw)
        self.taps.append(functools.partial(tap, self))
    return mock.patch.object(tiered.TieredStore, "__init__", planted)


@contextlib.contextmanager
def resolve_off_by_one() -> Iterator[None]:
    """Every staged miss reads the next staging slot (the last one the first): a miss maps to the neighbouring slot.
    Reports the resolves it wrapped (captured ones fire on every replay) and the steps with misses."""
    from holon_std.tiered.resolver import DeviceResolver

    from .placement import device_maps

    call, fired = DeviceResolver.__call__, collections.Counter()

    def planted(self, ids, first, *share, **kw):
        slots, cpu = call(self, ids, first, *share, **kw)
        k, staging = self.store.top_k, self.store.staging
        fired[_when()] += 1
        return torch.where((slots >= k) & (slots < k + staging), k + (slots - k + 1) % staging, slots), cpu

    def missed(store, step, record):          # against the device's map as the step left it (not the host mirror)
        fired["steps with misses"] += bool((record["routed"] & ~resident(store, step.step)).any())
    with mock.patch.object(DeviceResolver, "__call__", planted), device_maps() as resident, _store_tap(missed):
        yield
    print(f"plant resolve-off-by-one fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def map_before_landing(most: float = 2e-3) -> Iterator[None]:
    """A two-phase swap's copy keeps neither its ordering after the unmap step nor the map step's wait: it starts on
    the copy stream at once (while the steps launched before it may still read the victim's slots), after an unseeded
    delay of 0–`most` seconds, and the map step does not wait for it. Reports the copies."""
    import random

    from holon.core import memory
    from holon_std.tiered import store as tiered

    copy, run = tiered.SlotClass.copy, memory.Copies._run
    fired, rng = collections.Counter(), random.SystemRandom()
    cycles = int(most * torch.cuda.get_device_properties(torch.cuda.current_device()).clock_rate * 1e3) \
        if torch.cuda.is_available() else 0

    def planted_copy(self, unit, slot, after, lands_by):
        fired["copies"] += 1
        return dataclasses.replace(copy(self, unit, slot, after, lands_by), after=None)

    def planted_run(self, ops, after):
        self.stream.run(lambda: torch.cuda._sleep(rng.randrange(cycles)) if cycles else None)
        return run(self, ops, after)
    unwaited = mock.patch.object(memory.Copies, "launching", lambda self, step: self.landing.pop(step, None))
    with mock.patch.object(tiered.SlotClass, "copy", planted_copy), unwaited, \
            mock.patch.object(memory.Copies, "_run", planted_run):
        yield
    print(f"plant map-before-landing fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def map_stale_slot() -> Iterator[None]:
    """A two-phase swap maps each incoming item to the slot the previous swap of its role and class freed (the first
    to the last one's): a deterministic map to a slot already reassigned. Reports the rotated maps."""
    from holon_std.tiered import store as tiered

    swap, fired = tiered.TieredStore._swap, collections.Counter()

    def planted(self, commit, swaps):
        edit = self.residency.edit

        def rotated(commit, entries, later=0):
            if later:
                groups = self.layers
                by: dict = {}
                for n, (g, _, r, _, _) in enumerate(entries):
                    by.setdefault((r, self.groups[groups[g]][r].name), []).append(n)
                entries = list(entries)
                for ns in (ns for ns in by.values() if len(ns) > 1):
                    slots = [entries[n][4] for n in ns]
                    for n, slot in zip(ns, slots[-1:] + slots[:-1], strict=True):
                        entries[n] = (*entries[n][:4], slot)
                    fired["maps"] += len(ns)
            return edit(commit, entries, later)
        self.residency.edit = rotated
        try:
            return swap(self, commit, swaps)
        finally:
            del self.residency.edit
    with mock.patch.object(tiered.TieredStore, "_swap", planted):
        yield
    print(f"plant map-stale-slot fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def owner_race(checked: bool = True) -> Iterator[None]:
    """At every commit of a step with decode rows, a host lending edit in F11's device-owned cache: the coldest
    resident of the layer with the most admissions that step (by the device's scores; the store's view of it, one
    step behind the device at the edit's launch) is unmapped at launch c + 2 and its slots filled with another
    piece's bytes (a ring would), copied after that step. The edit's precondition fails, and stops the engine, once
    the device has moved that expert in between; `checked=False` removes the check (the edit applies regardless).
    Reports the edits issued."""
    from holon_std.tiered import residency as maps
    from holon_std.tiered.store import LAND

    fired, apply = collections.Counter(), maps.ResidencyMap.apply

    def lend(store, step, record):
        records = record["records"]
        if not len(records):
            return
        g = int(collections.Counter(records[:, 0].tolist()).most_common(1)[0][0])
        view, groups = store.residency.host, store.layers
        whole = (view[g] >= 0).all(-1)
        if not whole.any():                                  # every expert of the layer lent or gone: none to take
            return
        score = store.state["score"][g].float().cpu().numpy()
        x = int(min(whole.nonzero()[0], key=lambda e: (score[e], e)))
        store.residency.edit(step.step, [(g, x, r, int(view[g, x, r]), -1) for r in range(store.roles)])
        copies = store._copies.setdefault(step.step + maps.LAG, [])
        for r, c in store.groups[groups[g]].items():
            copies.append(c.copy(0, int(view[g, x, r]), step.step + maps.LAG, step.step + maps.LAG + LAND))
        fired["edits"] += 1

    def unchecked(self, errors):
        index, _, value = self._list
        self._flat.scatter_(0, index, value.int())
        self._clear()
    with _store_tap(lend), mock.patch.object(maps.ResidencyMap, "apply", apply if checked else unchecked):
        yield
    print(f"plant owner-race{'' if checked else '-unchecked'} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def _lfu_kernel(bit: int, name: str, fires: Callable) -> Iterator[None]:
    """kernels.expert_io's resolve with plant bit `bit` set (the variants read it); `fires(records, counts)` counts a
    step's firings from its delta log, at its commit before the store checks the step's error words."""
    from holon_plugins.kernels.expert_io import plugin
    from holon_std.tiered import store as tiered

    fired, commit = collections.Counter(), tiered.TieredStore.after_commit

    def counted(self, step, telemetry):
        delta, n = telemetry["delta"].numpy(), telemetry["n_delta"].numpy()
        records = np.concatenate([delta[g, :n[g]] for g in range(len(n))])
        fired["admissions"] += len(records)
        fired["fired"] += fires(records, telemetry["counts"].numpy())
        return commit(self, step, telemetry)
    with mock.patch.object(plugin.MoeResolve, "plant", bit), mock.patch.object(tiered.TieredStore, "after_commit",
                                                                               counted):
        yield
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def lent_slot_still_mapped() -> Iterator[None]:
    """A prefill step's lending (D4) logs its experts unmapped but leaves them mapped: their slots serve the step's
    ring or staging and come back as empty slots while the experts still name them. Reports the experts lent."""
    from holon_std.tiered import store as tiered

    lend, fired = tiered.TieredStore.lend, collections.Counter()

    def planted(self, *args):
        before = self.residency.device.clone()
        picked = lend(self, *args)
        self.residency.device.copy_(before)                     # the unmap undone
        fired["lent"] += picked.sum()                          # a tensor: the step goes on without a host sync
        return picked
    with mock.patch.object(tiered.TieredStore, "lend", planted):
        yield
    print(f"plant lent-slot-still-mapped fired: { {k: int(v) for k, v in fired.items()} }", file=sys.stderr)


@contextlib.contextmanager
def exclusive_lent_not_demoted() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8b): under exclusive tiers a lent expert parks in RAM without its copy — its RAM unit
    keeps whatever it held, its map says RAM. A later fetch of it reads stale bytes. Reports how often it fired."""
    from holon_std.tiered import store as tiered

    fired = collections.Counter()

    def planted(self, cls, slots, to, placed):
        fired["parks"] += 1
    with mock.patch.object(tiered.TieredStore, "_copy_parked", planted):
        yield
    print(f"plant exclusive-lent-not-demoted fired: {dict(fired)}", file=sys.stderr)


def _call_spares(store, g: int) -> torch.Tensor:
    """[L] bool: group g's delta records of the current call (from `call_start`) that make a spare (F10's refills
    under exclusive tiers, `moe_tiers@2`'s SPARE: the slots' old owner to be placed in RAM)."""
    from holon_std.tiered.residency import SPARE

    d = store.delta[g]
    i = torch.arange(len(d), device=d.device)
    return (i >= store.call_start) & (i < store.n_delta[g]) & (d[:, 1] == SPARE)


@contextlib.contextmanager
def promote_spare_unlogged() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8a): F10's refill records dropped under exclusive tiers — the call's SPARE records
    turned into no-ops before `moe_tiers@2` reads them, so a refilled spare's old owner is never placed in RAM and keeps
    naming the slots the spare now holds. Reports how often it fired."""
    from holon_std.tiered import resolver

    tiers, fired = resolver.DeviceResolver._tiers, collections.Counter()

    def planted(self, *args):
        d = self.store.delta[self.group]
        d[:, 1].copy_(torch.where(_call_spares(self.store, self.group), -6, d[:, 1]))   # (a < 0: skipped)
        fired[_when()] += 1
        return tiers(self, *args)
    with mock.patch.object(resolver.DeviceResolver, "_tiers", planted):
        yield
    print(f"plant promote-spare-unlogged fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def promote_victim_code() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8a): a refill victim's tier code not moved — `moe_tiers@2` demotes F10's refilled
    spare's old owner into RAM, but its map entry is put back to the slots the spare now holds. Reports how often it
    fired."""
    from holon_std.tiered import resolver

    tiers, fired = resolver.DeviceResolver._tiers, collections.Counter()

    def planted(self, *args):
        store, g = self.store, self.group
        res = store.residency.device[g]                                  # [E, roles]
        before = torch.cat([res, res[:1]]).clone()                       # (+ a sink row)
        finish = tiers(self, *args)
        spares = _call_spares(store, g)
        at = torch.where(spares, store.delta[g][:, 2].long(), len(res))
        out = torch.cat([res, res[:1]])
        out.index_copy_(0, at, before.index_select(0, at))
        res.copy_(out[:len(res)])
        fired[_when()] += 1
        return finish
    with mock.patch.object(resolver.DeviceResolver, "_tiers", planted):
        yield
    print(f"plant promote-victim-code fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def landing_reuse_unfenced() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8f): the read-ahead of layer g + 2 signalled at layer g's first pass, before layer g's
    gather of its own set from the same rows (made to land first), instead of after its last pass. Reports how often
    it fired."""
    from holon_std.tiered import store as tiered

    sources, done, fired = tiered.TieredStore.sources, tiered.TieredStore.layer_done, collections.Counter()

    def early(self, g):
        if self._ahead and g + tiered.DEPTH < self.borrowing_groups:
            self.read_ahead(g + tiered.DEPTH)
            self.io.wait(self.ahead_slots[g + tiered.DEPTH])
            fired[_when()] += 1
        return sources(self, g)

    def late(self, g):
        ahead, self._ahead = self._ahead, False                         # (its read-ahead went at the layer's start)
        try:
            return done(self, g)
        finally:
            self._ahead = ahead
    with mock.patch.object(tiered.TieredStore, "sources", early), mock.patch.object(tiered.TieredStore, "layer_done",
                                                                                     late):
        yield
    print(f"plant landing-reuse-unfenced fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def ondemand_round_unjoined() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8f): round r + 1 of a call's on-demand SSD reads signalled before round r's gather on
    main (made to land first: its rows are round r's). Reports how often it fired."""
    from holon_std.tiered import resolver

    tiers, fired = resolver.DeviceResolver._tiers, collections.Counter()

    def planted(self, ids, kinds, fetch, n, split):
        store, slot = self.store, self.io_slot
        rounds = -(-min(store.items, store.top_k * len(ids)) // store.landing_rows)
        finish, at = tiers(self, ids, kinds, fetch, n, split), {"r": 0}
        wait, rows = store.io.wait, store.round_rows

        def round_rows(r):
            at["r"] = r
            rows(r)

        def unjoined(s):
            wait(s)
            if s == slot and at["r"] + 1 < rounds:
                rows(at["r"] + 1)                                        # the next round's reads, into these rows
                store.io.signal(slot)
                wait(slot)
                fired[_when()] += 1

        def planted_finish():
            store.io.wait, store.round_rows = unjoined, round_rows
            try:
                finish()
            finally:
                del store.io.wait, store.round_rows
        return planted_finish
    with mock.patch.object(resolver.DeviceResolver, "_tiers", planted):
        yield
    print(f"plant ondemand-round-unjoined fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def _late_demotions(ns: int) -> Iterator[None]:
    """A store's demotions (its moves stream's copies into RAM units) each after a sleep on that stream: they finish
    calls later than they would."""
    from holon_plugins.kernels.expert_io import plugin

    call = plugin.ExpertFetch.__call__

    def late(self, fetch, n, src, dst, runs=None, beside=False):
        if beside and dst.data_ptr() != src.data_ptr():        # (a demotion: slots into units; a move: slots)
            torch.cuda._sleep(ns)
        return call(self, fetch, n, src, dst, runs, beside)
    with mock.patch.object(plugin.ExpertFetch, "__call__", late):
        yield


class _Never(set):
    """A store's `recorded` fences that never hold one: no call waits for an earlier call's moves."""
    def add(self, key) -> None:
        pass


@contextlib.contextmanager
def moves_unfenced() -> Iterator[collections.Counter]:
    """GLM step 7: under a policy with spares a call's moves run on the store's moves stream; here no later call of the
    step waits for them (the fences `admitted`, `moved` never count as recorded) and each call's demotions run as
    late as that allows — after the call two later (the same move table's parity) rewrote the table, enqueued there,
    then the rest at the step's last layer: a deterministic delay, not a race — so they copy another call's list and
    the victims' RAM units keep other experts' bytes. Yields its counts (`calls` it unfenced, `deferred`
    demotions)."""
    from holon_std.tiered import store as tiered
    from holon_std.tiered.resolver import DeviceResolver

    start, done, fired = tiered.TieredStore.start_step, tiered.TieredStore.layer_done, collections.Counter()
    pending: dict[int, list] = {}

    def planted(self, early=False):
        start(self, early)
        if self.exclusive and self.moves_async:
            self.recorded = _Never()
            fired["calls"] += 1

    def moves(self, ids):                            # `DeviceResolver._moves` with its demotions deferred
        store, g = self.store, self.group
        if not (store.exclusive and store.moves_async):
            return original(self, ids)
        for demote in pending.pop(g % 2, []):        # the call two before's, over this call's table
            demote()
        table, n_moves = store.moves[g % 2], store.n_moves[g % 2]
        moving = list(zip(self.classes, self._fetch, strict=True))
        stream = store.moves_stream()
        stream.wait_stream(torch.cuda.current_stream())
        beside = [{"beside": True} if getattr(gather, "beside", False) else {} for _, gather in moving]
        with stream:
            for r, (c, gather) in enumerate(moving):
                gather(table[r, 2:4], n_moves[r, 1:2], c.slots(), c.slots(), **beside[r])

        def demote():
            fired["deferred"] += 1
            stream.wait_stream(torch.cuda.current_stream())
            with stream:
                for r, (c, gather) in enumerate(moving):
                    gather(table[r, 0:2], n_moves[r, 0:1], c.slots(), c.units(), **beside[r])
        pending.setdefault(g % 2, []).append(demote)

    def layer_done(self, g):
        if self.exclusive and self.moves_async and g == len(self._order) - 1:
            for demote in [d for k in sorted(pending) for d in pending.pop(k)]:
                demote()
        return done(self, g)

    original = DeviceResolver._moves
    with mock.patch.object(tiered.TieredStore, "start_step", planted), \
            mock.patch.object(DeviceResolver, "_moves", moves), \
            mock.patch.object(tiered.TieredStore, "layer_done", layer_done):
        yield fired
    print(f"plant moves-unfenced fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def pending_victims(stamped: bool = True, ns: int = 20_000_000) -> Iterator[collections.Counter]:
    """GLM step 7 (A's D8p-M3): every layer call's RAM-coldest forced to the experts the previous call demoted into
    RAM (their heat dropped below every other for the call), the demotions late (a sleep before each), eager steps
    (each call's tables read back). With `stamped` the store's stamps stand (the fix: those experts are not
    displaceable); without, they are dropped (`keep_into_pending_demotion`). Yields its counts: `forced` calls,
    `keeps_on_pending` keeps given a unit whose demotion was still pending."""
    from holon_plugins.kernels.expert_io import plugin

    call, fired = plugin.MoeTiers.__call__, collections.Counter()
    last: list[tuple[int, int]] = []                     # the previous call's demotion targets (class, unit)

    def planted(self, ids, kinds, group, fetch, n_fetch, stage, delta, start, n_delta, residency, host, piece,
                classes, owner, capacity, heat, io, moves, n_moves, ssd, n_ssd, n_ram, rows, ahead, hit, n_hit,
                stamp=None, clock=None):
        nonlocal last
        saved = None
        if last and heat is not None:                    # those experts RAM's coldest, by far
            owners = sorted({int(owner[c, u]) for c, u in last if int(owner[c, u]) >= 0})
            if owners:
                experts = heat.shape[1]
                at = (torch.tensor([x // experts for x in owners]), torch.tensor([x % experts for x in owners]))
                saved = (at, heat[at].clone())
                heat[at] = heat.min() - 1000
                fired["forced"] += 1
        call(self, ids, kinds, group, fetch, n_fetch, stage, delta, start, n_delta, residency, host, piece, classes,
             owner, capacity, heat, io, moves, n_moves, ssd, n_ssd, n_ram, rows, ahead, hit, n_hit,
             *((stamp, clock) if stamped else (None, None)))
        if saved is not None:
            heat[saved[0]] = saved[1]
        cls = classes[group].tolist()
        keeps = {(cls[r], int(io[r, 1 + i, 2])) for r in range(io.shape[0]) for i in range(int(io[r, 0, 0]))
                 if int(io[r, 1 + i, 2]) >= 0}
        fired["keeps_on_pending"] += len(keeps & set(last))
        last = [(cls[r], int(moves[r, 1, m])) for r in range(moves.shape[0]) for m in range(int(n_moves[r, 0]))]
    with mock.patch.object(plugin.MoeTiers, "__call__", planted), _late_demotions(ns):
        yield fired
    print(f"plant pending-victims (stamped {stamped}) fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def parking_late(waited: bool = True, ns: int = 20_000_000) -> Iterator[collections.Counter]:
    """Step 1's parking fence (C S1-M2) under a forced delay: each step's parking copies (lent slots into RAM units, on
    the store's copy stream) start after a sleep and the step's first resolve waits for them as built; without
    `waited` (`parking_unwaited`) nothing waits for them, and they run after the step's last layer — its staging has
    overwritten the lent slots before the copies read them (deferred, not slept: a sleep the main stream outlasted
    let them read the slots intact, the plant passing in a long suite run).
    Yields its counts: `delayed` parkings."""
    from holon_std.tiered import store as tiered

    copy, wait, done = tiered.TieredStore._copy_parked, tiered.TieredStore.wait_parked, tiered.TieredStore.layer_done
    fired, deferred = collections.Counter(), []

    def late(self, *a, **kw):
        if a[1].is_cuda:
            fired["delayed"] += 1
            if not waited:
                deferred.append((a, kw))
                self._parked = torch.Event(device=a[1].device)     # (recorded now: a tail step's guard sees one)
                self._parked.record(torch.cuda.current_stream(a[1].device))
                return None
            with self.fetch_stream():
                torch.cuda._sleep(ns)
        return copy(self, *a, **kw)

    def unwaited(self):
        self._parked = None

    def last(self, g):
        done(self, g)
        if deferred and g == len(self._order) - 1:          # the step's staging all enqueued: the copies after it
            for a, kw in deferred:
                copy(self, *a, **kw)
            deferred.clear()
            self._parked = None
    with mock.patch.object(tiered.TieredStore, "_copy_parked", late), \
            mock.patch.object(tiered.TieredStore, "wait_parked", wait if waited else unwaited), \
            mock.patch.object(tiered.TieredStore, "layer_done", last):
        yield fired
    print(f"plant parking-late (waited {waited}) fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def _loan_parking(kind: str, ns: int = 20_000_000) -> Iterator[collections.Counter]:
    """D8l (docs/dev/v1-glm.md): a tail step's parking copies (the activation loan's lent experts' among them) on a
    stream of their own after a sleep, and the forward's first writes made to cover its whole loan (every range filled
    on the main stream as the loan is handed out: a 32K step's residual streams reach most of it, a small model's few
    bytes would not). "control" breaks nothing (the harness: the waits hold, the copies late but issued in place);
    the others issue the copies only after the loan is handed out and written — deterministically after the writes,
    not by a race a host sync could hide (the loan's hand-out may wait for the device) — with the wait broken:
    "skip" (`loan_write_before_parked`: the forward waits for nothing before its writes; the staging still waits for
    the copies), "early" (`parking_event_early`: the parking event recorded before the copies, every wait on it),
    "unissued" (`loan_wait_unrecorded`: the early start skipped, so no parking copy precedes the loan — the store
    refuses: an event never recorded would be no wait). Yields its counts: `delayed` parkings, `filled` loans."""
    from holon_std.tiered import store as tiered

    cls_ = tiered.TieredStore
    copy, acts, start = cls_._copy_parked, cls_.activations, cls_.start_step
    fired, streams, deferred = collections.Counter(), {}, []

    def issue(self, args):
        side = streams.setdefault(id(self), torch.cuda.Stream(device=args[1].device))
        side.wait_stream(torch.cuda.current_stream(args[1].device))
        with torch.cuda.stream(side):
            torch.cuda._sleep(ns)
        fired["delayed"] += 1
        self.fetch_stream = lambda split=False: side            # (the copies on the late stream)
        try:
            copy(self, *args)
        finally:
            del self.fetch_stream

    def late(self, cls, slots, to, placed):
        if not slots.is_cuda:
            return copy(self, cls, slots, to, placed)
        if kind == "control":
            return issue(self, (cls, slots, to, placed))
        deferred.append((cls, slots, to, placed))
        self._parked = torch.Event(device=slots.device)         # recorded now: the guard sees an event
        self._parked.record(torch.cuda.current_stream(slots.device))
        return None

    def activations(self, step):
        loan, ranges = self._loan, []
        if loan is not None:                     # (the ranges handed out, to fill as the forward's writes)
            use_ranges, use = type(loan).use_ranges, type(loan).use
            loan.use_ranges = lambda rs: (ranges.extend(rs), use_ranges(loan, rs))[1]
            loan.use = lambda r: (ranges.append(r), use(loan, r))[1]
        try:
            out = acts(self, step)
        finally:
            if loan is not None:
                loan.__dict__.pop("use_ranges", None)
                loan.__dict__.pop("use", None)
        for r in ranges:
            r.fill_(0xA5)
        fired["filled"] += bool(ranges)
        early = self._parked
        for args in deferred:                    # the copies after the loan's writes
            issue(self, args)
        deferred.clear()
        if kind == "early" and early is not None:
            self._parked = early                 # (the waits keep the event recorded before the copies)
        return out

    def start_step(self, early=False):
        if kind == "unissued" and early:
            return None
        return start(self, early)
    with mock.patch.object(cls_, "_copy_parked", late), mock.patch.object(cls_, "activations", activations), \
            mock.patch.object(cls_, "start_step", start_step):
        yield fired
    print(f"plant loan-parking ({kind}) fired: {dict(fired)}", file=sys.stderr)


def loan_parking_late() -> contextlib.AbstractContextManager[collections.Counter]:
    """D8l's harness: the parking copies late, the loan written whole, every wait as built (must stay exact)."""
    return _loan_parking("control")


def loan_write_before_parked() -> contextlib.AbstractContextManager[collections.Counter]:
    """D8l: the forward writes the loan before the loan's experts are parked (`_loan_parking` "skip")."""
    return _loan_parking("skip")


def parking_event_early() -> contextlib.AbstractContextManager[collections.Counter]:
    """D8l: the parking event recorded before the copies (`_loan_parking` "early")."""
    return _loan_parking("early")


def loan_wait_unrecorded() -> contextlib.AbstractContextManager[collections.Counter]:
    """D8l: no parking copy issued before the loan is handed out (`_loan_parking` "unissued")."""
    return _loan_parking("unissued")


@contextlib.contextmanager
def _d8x(kind: str) -> Iterator[collections.Counter]:
    """D8x (docs/dev/v1-glm.md): a short prompt step's lent experts parked in the idle read-ahead rows, then moved
    into RAM over its coldest by the store's thread, chunk by chunk. Each plant breaks one rule; where the bug needs
    the thread late, its copies are held (`gate`) until the plant's moment, or the engine's shutdown:
    "superset_runs" (`parked_row_superset_runs`: a parked row's runs the I/O worker's aligned ones, not its piece as a
    slot holds it: the hits' bits), "hit_early" (`row_hit_before_parked`: the slot → row copies after the step's last
    layer, after its hits read the rows), "unmapped" (`row_move_before_unmapped`: the victims stay mapped to the units
    the thread fills: their bytes), "unjoined" (`row_mapped_before_copied`: a chunk mapped without waiting its copies,
    the thread held: the bytes), "reused" (`row_reused_before_moved`: the next short prompt maps the last one's chunks
    without waiting their copies — every chunk left to it (the lag past any step) and the thread held until that
    step's commit, so it copies rows the new parking rewrote: the bytes), "unfinished" (`row_reused_before_mapped`:
    the next short prompt joins the thread but neither maps the last move's chunks nor resets the row map — the old
    parked experts hit rows the new parking took: the bits), "named" (`reserved_unit_named`: the parked expert's
    `host_units` name its reserved unit from phase 1, the thread held: the residency check, the bits), "promoted"
    (`row_moved_after_promoted`: phase 3 maps an expert routed into another tier meanwhile: the residency check).
    Yields its counts: `fired`; held by the caller ("unjoined", "named"), the thread goes on at `fired.release()`
    (after the caller's check of the step its bug shows in)."""
    import threading

    from holon_std.tiered import move as moves
    from holon_std.tiered import store as tiered

    cls_, fired, gates, every = tiered.TieredStore, collections.Counter(), {}, threading.Event()
    copy, wait, commit, shutdown = cls_._move_copy, cls_._move_wait, cls_.after_commit, cls_.shutdown
    park_rows, done, due, reserve = cls_._park_rows, cls_.layer_done, cls_._move_due, cls_._reserve
    patches, deferred, stale, opening, unjoined = [], [], {}, [], []

    def gate(m) -> threading.Event:              # a move's gate
        return gates.setdefault(id(m), threading.Event())

    def held(self, m, entries):                  # the thread's copies of a move, held until its gate opens
        while not (gate(m).wait(0.01) or every.is_set()):
            pass
        return copy(self, m, entries)

    def opened(self):
        every.set()
        return shutdown(self)
    if kind in ("unjoined", "reused", "named"):
        patches += [mock.patch.object(cls_, "_move_copy", held), mock.patch.object(cls_, "shutdown", opened)]
    fired.release = lambda: [gate(m).set() for m in unjoined]
    if kind == "superset_runs":
        def superset(desc):
            fired["superset"] += 1
            return tiered._runs(desc)
        patches.append(mock.patch.object(tiered, "_canonical", superset))
    elif kind == "hit_early":
        def late(self, *a):
            self._fetch_lists = lambda lists: deferred.append(lists)
            try:
                park_rows(self, *a)
            finally:
                del self._fetch_lists
            fired["deferred"] += 1

        def last(self, g):
            if deferred and g == len(self._order) - 1:      # the copies after the step's hits, before its move
                for lists in deferred:
                    for name, fetch, count, dst in lists:
                        self._class_fetch[name](fetch, count, self.classes[name].slots(), dst)
                deferred.clear()
            done(self, g)
        patches += [mock.patch.object(cls_, "_park_rows", late), mock.patch.object(cls_, "layer_done", last)]
    elif kind == "unmapped":
        def kept(self, victim):
            fired["kept"] += 1
        patches.append(mock.patch.object(cls_, "_displace", kept))
    elif kind == "unjoined":
        def unwaited(self, m, chunks):
            fired["unjoined"] += 1
            self._mover.entries(m)               # (the map needs them)
            unjoined.append(m)
        patches.append(mock.patch.object(cls_, "_move_wait", unwaited))
    elif kind == "reused":
        def finishing(self, launch, every=False):
            if every and self._move is not None:
                opening.append((launch, self._move))
            return due(self, launch, every)

        def finish(self, m, chunks):
            if chunks is not None:
                return wait(self, m, chunks)
            fired["unjoined"] += 1
            self._mover.entries(m)
            return None

        def opened_after(self, step, telemetry):  # a move's copies go on once the step that reused its rows ran
            commit(self, step, telemetry)
            for launch, m in opening:
                if step.step >= launch:
                    gate(m).set()
        patches += [mock.patch.object(moves, "LAG", 1 << 30), mock.patch.object(cls_, "_move_due", finishing),
                    mock.patch.object(cls_, "_move_wait", finish),
                    mock.patch.object(cls_, "after_commit", opened_after)]
    elif kind == "unfinished":
        patches.append(mock.patch.object(moves, "LAG", 1 << 30))       # (every chunk left to the next short prompt)

        def forget(self, launch, every=False):
            m = self._move
            if not (every and m is not None):
                return due(self, launch, every)
            self._mover.wait(m)
            stale[id(self)] = self.ahead_map.clone()
            self._move = None
            fired["forgotten"] += 1
            return None

        def unreset(self, *a):
            if (old := stale.pop(id(self), None)) is not None:
                self.ahead_map.copy_(torch.where(self.ahead_map >= 0, self.ahead_map, old))
            return park_rows(self, *a)
        patches += [mock.patch.object(cls_, "_move_due", forget), mock.patch.object(cls_, "_park_rows", unreset)]
    elif kind == "named":
        def named(self, moving, to):
            reserve(self, moving, to)
            host = self.host_units.view(-1, self.roles)
            host.copy_(torch.where(moving[:, None], to, host))
            fired["named"] += 1

        def first(self, m, chunks):
            gate(m).set()
            return wait(self, m, chunks)
        patches += [mock.patch.object(cls_, "_reserve", named), mock.patch.object(cls_, "_move_wait", first)]
    elif kind == "promoted":
        def mapped(now, own):
            fired["promoted"] += 1
            return own
        patches.append(mock.patch.object(cls_, "_still_parked", staticmethod(mapped)))
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        try:
            yield fired
        finally:
            every.set()
    print(f"plant d8x ({kind}) fired: {dict(fired)}", file=sys.stderr)


D8X_PLANTS = {"parked_row_superset_runs": "superset_runs", "row_hit_before_parked": "hit_early",
              "row_move_before_unmapped": "unmapped", "row_mapped_before_copied": "unjoined",
              "row_reused_before_moved": "reused", "row_reused_before_mapped": "unfinished",
              "reserved_unit_named": "named", "row_moved_after_promoted": "promoted"}


def d8x_plant(name: str) -> contextlib.AbstractContextManager[collections.Counter]:
    """One of D8x's plants by name (`D8X_PLANTS`, `_d8x`)."""
    return _d8x(D8X_PLANTS[name])


@contextlib.contextmanager
def demotion_before_gather() -> Iterator[collections.Counter]:
    """D8t (docs/dev/v1-glm.md): each call's demotions enqueued on the main stream right after its tier op — before
    its gathers, which read a RAM-sourced admission's units the call gives its victim — and never again: the admitted
    expert is staged from its victim's bytes. Yields its counts: `early` calls."""
    from holon_std.tiered.resolver import DeviceResolver

    tier_op, moves, fired = DeviceResolver._tier_op, DeviceResolver._moves, collections.Counter()

    def early(self, ids, kinds, fetch, n):
        tier_op(self, ids, kinds, fetch, n)
        store, g = self.store, self.group
        if store.moves_async:
            for r, (c, gather) in enumerate(zip(self.classes, self._fetch, strict=True)):
                gather(store.moves[g % 2][r, 0:2], store.n_moves[g % 2][r, 0:1], c.slots(), c.units())
            fired["early"] += 1

    def without(self, ids):
        moves(self, ids)
        self.store.pending_demotions = None      # (enqueued already)
    with mock.patch.object(DeviceResolver, "_tier_op", early), mock.patch.object(DeviceResolver, "_moves", without):
        yield fired
    print(f"plant demotion-before-gather fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def demotion_table_rewritten() -> Iterator[collections.Counter]:
    """D8t (A's M1, m1): a call's deferred demotions not enqueued before the next call of its table's parity
    rewrites the table (consecutive calls of one layer: a drafter's sub-steps, decode rows across a pass): they copy
    the later call's list, the victims' RAM units left stale. Yields its counts: `rewritten` calls."""
    from holon_std.tiered.resolver import DeviceResolver

    tier_op, fired = DeviceResolver._tier_op, collections.Counter()

    def unflushed(self, ids, kinds, fetch, n):
        store, pending = self.store, self.store.pending_demotions
        if pending is not None and pending[0] % 2 == self.group % 2:
            store.pending_demotions = None       # (hidden from the call's flush, then back: enqueued after it)
            tier_op(self, ids, kinds, fetch, n)
            store.pending_demotions = pending
            fired["rewritten"] += 1
            return None
        return tier_op(self, ids, kinds, fetch, n)
    with mock.patch.object(DeviceResolver, "_tier_op", unflushed):
        yield fired
    print(f"plant demotion-table-rewritten fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def parking_unwaited() -> Iterator[collections.Counter]:
    """Step 1's parking copies late and not waited for (`parking_late`)."""
    with parking_late(waited=False) as fired:
        yield fired


@contextlib.contextmanager
def keep_into_pending_demotion() -> Iterator[collections.Counter]:
    """GLM step 7 (A's D8p-M3): a keep given a unit the previous call's late demotion is still writing — the store's
    stamps dropped, RAM's coldest forced onto those experts (`pending_victims`)."""
    with pending_victims(stamped=False) as fired:
        yield fired


@contextlib.contextmanager
def _relocation(skip: str, ns: int = 0) -> Iterator[collections.Counter]:
    """D8w's compaction (`TieredStore._relocate`, docs/dev/v1-glm.md) with one of its parts dropped (`skip`): "copies"
    (no piece leaves the loan's ranges: `tail_down_not_compacted`), "map" (the pieces copied, the map not moved:
    `compaction_map_stale`), "swap" (the lent experts' layers get their old slots back: `compaction_return_wrong_layer`)
    or "fences" (the copies after a sleep, nothing waiting for them or waited by them, and the loan's down ranges
    written at once as the forward's first allocations may: `compaction_beside_moves`).
    Yields its counts (`compactions`)."""
    from holon_std.tiered import store as tiered

    relocate, fired = tiered.TieredStore._relocate, collections.Counter()

    def planted(self, moves):
        fired["compactions"] += 1
        if skip == "copies":
            return
        res, lent = self.residency.device, self.lent_slots
        keep = (res.clone(), lent.clone())
        if skip == "fences":                     # (then the forward's first writes into the loan, at once)
            with self.fetch_stream():
                torch.cuda._sleep(ns)
            with mock.patch.object(tiered.TieredStore, "_compaction_fence", lambda *a, **kw: None):
                relocate(self, moves)
            classes = list(self.classes.values())
            for c, m in self._step_down.items():
                classes[c].slots()[classes[c].size - m:].fill_(0xFF)
            return
        relocate(self, moves)
        if skip == "map":
            moved = torch.zeros_like(res, dtype=torch.bool)
            for _, moving, *_ in moves:
                moved |= moving.view(res.shape)
            res.copy_(torch.where(moved, keep[0], res))
        elif skip == "swap":
            lent.copy_(keep[1])
    with mock.patch.object(tiered.TieredStore, "_relocate", planted):
        yield fired
    print(f"plant relocation-{skip} fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def tail_down_not_compacted() -> Iterator[collections.Counter]:
    """D8w: the down classes' tails lent with their residents still mapped there (no relocation)."""
    with _relocation("copies") as fired:
        yield fired


@contextlib.contextmanager
def compaction_map_stale() -> Iterator[collections.Counter]:
    """D8w: the relocated pieces copied, their map entries left at the tail slots the loan overwrites."""
    with _relocation("map") as fired:
        yield fired


@contextlib.contextmanager
def compaction_return_wrong_layer() -> Iterator[collections.Counter]:
    """D8w: a lent expert's layer gets back the slot its relocated neighbour now holds, not the tail slot."""
    with _relocation("swap") as fired:
        yield fired


@contextlib.contextmanager
def compaction_beside_moves() -> Iterator[collections.Counter]:
    """D8w (C's fence): the relocation copies after a sleep on the copy stream, with neither the last moves waited for
    before them nor them before the forward writes the loan."""
    with _relocation("fences", 20_000_000) as fired:
        yield fired


@contextlib.contextmanager
def loan_range_overlap() -> Iterator[collections.Counter]:
    """D8w: the tail's class's loan range handed out over a down class's range too (the provider refuses it)."""
    from holon_plugins.kernels.expert_io import plugin

    use, fired = plugin.ActivationLoan.use_ranges, collections.Counter()

    def planted(self, ranges):
        fired["uses"] += 1
        return use(self, [*ranges, ranges[0]])
    with mock.patch.object(plugin.ActivationLoan, "use_ranges", planted):
        yield fired


@contextlib.contextmanager
def round_slots_reused_early() -> Iterator[collections.Counter]:
    """D8s (docs/dev/v1-glm.md): a rounds call's parts all gathered before its first part computes — later parts reuse
    the fixed slots under the earlier parts' pieces."""
    from holon_std.tiered.resolver import DeviceResolver

    rounds, fired = DeviceResolver._rounds, collections.Counter()

    def planted(self, *a, **kw):
        slots, part, landed = rounds(self, *a, **kw)
        fired["calls"] += 1
        return slots, part, [lambda: [f() for f in landed]] + [lambda: None] * (len(landed) - 1)
    with mock.patch.object(DeviceResolver, "_rounds", planted):
        yield fired


@contextlib.contextmanager
def round_slot_shared() -> Iterator[collections.Counter]:
    """D8s: two places of one round given one fixed slot (the round's set halved)."""
    from holon_std.tiered.resolver import DeviceResolver

    slot, fired = DeviceResolver._round_slot, collections.Counter()

    def planted(at, pos, size):
        fired["lists"] += 1
        return slot(at, pos // 2, size)
    with mock.patch.object(DeviceResolver, "_round_slot", staticmethod(planted)):
        yield fired


@contextlib.contextmanager
def part_one_role() -> Iterator[collections.Counter]:
    """D8s (C-M1): one role's pieces a part later than the expert's other pieces — the expert computes at the later
    part, its earlier piece's slot already reused."""
    from holon_std.tiered.resolver import DeviceResolver

    part, fired = DeviceResolver._round_part, collections.Counter()

    def planted(role, first, pos, size):
        fired["lists"] += 1
        return part(role, first, pos, size) + (role == 1)
    with mock.patch.object(DeviceResolver, "_round_part", staticmethod(planted)):
        yield fired


@contextlib.contextmanager
def _beside_patched(patches: dict, fired: collections.Counter) -> Iterator[collections.Counter]:
    """D8g's plants (docs/dev/v1-glm.md): `patches` {(class, name): f(original) → replacement}, each counted in
    `fired` where its condition occurred."""
    with contextlib.ExitStack() as stack:
        for (cls, name), make in patches.items():
            stack.enter_context(mock.patch.object(cls, name, make(getattr(cls, name))))
        yield fired


@contextlib.contextmanager
def worker_late() -> Iterator[collections.Counter]:
    """D8g's harness for the I/O worker (no plant): a call's round 0 seen by the worker late — its signal deferred
    from main, before `tiered`, to the control stream after round 1's rows and signal — as a busy worker would."""
    from holon_std.tiered.resolver import DeviceResolver, _Beside

    fired = collections.Counter()

    def beside(f):
        def run(self, *a):
            with mock.patch.object(self.store.io, "signal", lambda slot: None):
                out = f(self, *a)
            out[2].late = self.io_slots[0]
            return out
        return run

    def next_round(f):
        def run(self, r):
            f(self, r)
            if r == 1 and getattr(self, "late", None) is not None:
                fired["deferred"] += self.n_rounds > 1
                self.store.io.signal(self.late)
                self.late = None
        return run
    with _beside_patched({(DeviceResolver, "_beside"): beside, (_Beside, "next_round"): next_round}, fired):
        yield fired


@contextlib.contextmanager
def gather_part_unwaited() -> Iterator[collections.Counter]:
    """D8g F2 dropped: a part's pass not waiting its copies (calls of two parts or more)."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def land(f):
        def run(self, i):
            fired["parts"] += len(self.front) + self.n_rounds > 1
        return run
    with _beside_patched({(_Beside, "land"): land}, fired):
        yield fired


@contextlib.contextmanager
def round_set_reused_early() -> Iterator[collections.Counter]:
    """D8g F3a dropped: a rounds call's front part p ≥ 1 started under the control stream, not after part p − 1's
    pass."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def start(f):
        def run(self, p):
            if not (self.rounds and p):
                return f(self, p)
            fired["parts"] += 1
            with self.store.control_stream():
                return f(self, p)
        return run
    with _beside_patched({(_Beside, "start"): start}, fired):
        yield fired


@contextlib.contextmanager
def ssd_set_reused_early() -> Iterator[collections.Counter]:
    """D8g F3b dropped: a rounds call's SSD round r ≥ 1 copied into the fixed set without waiting round r − 1's
    pass (`computed`)."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def ssd(f):
        def run(self, r):
            fired["rounds"] += self.computed.pop(r - 1, None) is not None
            return f(self, r)
        return run
    with _beside_patched({(_Beside, "ssd"): ssd}, fired):
        yield fired


@contextlib.contextmanager
def fence_waits_unrecorded() -> Iterator[collections.Counter]:
    """D8g F3b's wait enqueued before its record (an unrecorded event's wait is no wait)."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def round_(f):
        def run(self, r):
            if not (r and self.rounds):
                return f(self, r)
            fired["rounds"] += 1
            event = self.computed[r - 1] = torch.Event(device=self.ids.device)
            self.ssd(r)
            event.record(self.main)
            self.land(len(self.front) + r)
            if len(self.front) + r == len(self.parts) - 1:
                self.finish()
        return run
    with _beside_patched({(_Beside, "round"): round_}, fired):
        yield fired


@contextlib.contextmanager
def landing_half_reused_early() -> Iterator[collections.Counter]:
    """D8g F5 dropped: round r + 2's rows and signal before round r's copies from the same landing half (calls of
    three rounds or more)."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def ssd(f):
        def run(self, r):
            if r + 2 < self.n_rounds:
                fired["rounds"] += 1
                with self.store.control_stream():
                    self.next_round(r + 2)
                self.n_rounds, n = r + 2, self.n_rounds         # (not signalled again after the copies)
                try:
                    return f(self, r)
                finally:
                    self.n_rounds = n
            return f(self, r)
        return run
    with _beside_patched({(_Beside, "ssd"): ssd}, fired):
        yield fired


@contextlib.contextmanager
def round_rows_shared() -> Iterator[collections.Counter]:
    """D8g (A G2-M1): both landing halves' tasks on one request table, the worker late (`worker_late`): round 1's
    rows overwrite round 0's request before the worker reads it."""
    from holon_std.tiered import store as tiered

    with worker_late() as fired:
        bind, rows = tiered._Reads.bind, tiered.TieredStore.round_rows

        def shared_bind(self):
            half, self.half = self.half, 0
            try:
                bind(self)
            finally:
                self.half = half

        def shared_rows(self, r, half=0):
            fired["rows"] += half
            rows(self, r, half=half)
            if half:                                 # (half 1's rows, as half 0's table holds them)
                self.io_device(0).copy_(self.io_device(1))
        with mock.patch.object(tiered._Reads, "bind", shared_bind), \
                mock.patch.object(tiered.TieredStore, "round_rows", shared_rows):
            yield fired


@contextlib.contextmanager
def io_word_stale() -> Iterator[collections.Counter]:
    """D8g: a round's wait on its slot's word before the round's request (rounds r ≥ 2: their rows and signal moved
    after the wait): the wait passes on round r − 2's answer, the copies read the half before round r landed."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def next_round(f):
        def run(self, r):
            if r < 2 or r >= self.n_rounds:
                return f(self, r)
            self.held = getattr(self, "held", set()) | {r}
            self.signalled.add(r)
        return run

    def ssd(f):
        def run(self, r):
            if r not in getattr(self, "held", ()):
                return f(self, r)
            fired["rounds"] += 1
            io = self.store.io
            wait = io.wait

            def stale(slot):                     # the wait, then the request it should have followed
                wait(slot)
                self.store.round_rows(r, half=r % 2)
                io.signal(slot)
            with mock.patch.object(io, "wait", stale):
                return f(self, r)
        return run
    with _beside_patched({(_Beside, "next_round"): next_round, (_Beside, "ssd"): ssd}, fired):
        yield fired


@contextlib.contextmanager
def cuda_event_on_generic() -> Iterator[collections.Counter]:
    """D8g F2 as a CUDA-typed event (`ssd[r]`): main, a generic stream, ignores its wait (torch 2.11)."""
    from holon_std.tiered.resolver import _Beside

    fired = collections.Counter()

    def ssd(f):
        def run(self, r):
            f(self, r)
            with self.store.control_stream():
                self.events[r] = torch.cuda.Event()
                self.events[r].record()
            fired["rounds"] += 1
        return run
    with _beside_patched({(_Beside, "ssd"): ssd}, fired):
        yield fired


@contextlib.contextmanager
def readback_unwaited() -> Iterator[collections.Counter]:
    """D8g F1's host wait dropped: a call's lists taken before its readback landed."""
    from holon_std.tiered.store import TieredStore

    fired = collections.Counter()

    def lists(f):
        def run(self, tiered):
            fired["calls"] += 1
            self._unread = False
            return {k: v.numpy().copy() for k, v in self._readback.items()}
        return run
    with _beside_patched({(TieredStore, "read_lists"): lists}, fired):
        yield fired


@contextlib.contextmanager
def readahead_wait_after_tiered() -> Iterator[collections.Counter]:
    """D8g (A G3-m1): the read-ahead set's wait on main after `tiered`, so the hits' copies under the control stream
    do not follow it."""
    from holon_std.tiered.resolver import DeviceResolver

    fired = collections.Counter()

    def beside(f):
        def run(self, *a):
            store = self.store
            if not store._ahead:
                return f(self, *a)
            with mock.patch.object(store.io, "wait", lambda slot: None):
                out = f(self, *a)
            store.io.wait(store.ahead_slots[self.group])
            fired["calls"] += 1
            return out
        return run
    with _beside_patched({(DeviceResolver, "_beside"): beside}, fired):
        yield fired


@contextlib.contextmanager
def readahead_slot_reused() -> Iterator[collections.Counter]:
    """D8g: layer g + DEPTH's read-ahead set (layer g's set's rows) requested as layer g's lists come back, and waited
    before its hits' copies from those rows run (on the control stream they follow): the rows are overwritten first on
    any file system and load, not only where the I/O worker lands them within a copy's delay."""
    from holon_std.tiered import store as tiered
    from holon_std.tiered.resolver import _Beside

    fired, early = collections.Counter(), set()

    def start(f):
        def run(self, p):
            s, g = self.store, self.resolver.group
            if (p == 0 and self.parts is None and s._ahead and g + tiered.DEPTH < s.borrowing_groups
                    and self.lists["n_hit"].max() > 0):        # (a fresh call's first copies, `load`'s)
                fired["calls"] += 1
                s.read_ahead(g + tiered.DEPTH)
                s.io.wait(s.ahead_slots[g + tiered.DEPTH])
                early.add((s.step, g + tiered.DEPTH))
            return f(self, p)
        return run

    def read_ahead(f):
        def run(self, g):
            if (self.step, g) not in early:
                return f(self, g)
        return run
    with _beside_patched({(_Beside, "start"): start, (tiered.TieredStore, "read_ahead"): read_ahead}, fired):
        yield fired


@contextlib.contextmanager
def union_one_pass() -> Iterator[collections.Counter]:
    """D8h: a layer's one resolve over its first pass's rows only (the later passes' ids −1 there): their misses
    outside the first pass's are never staged, their entries read what the resolve left them."""
    from holon_std.moe.offload import Offload

    union, fired = Offload.route_union, collections.Counter()

    def planted(self, ids, x):
        size = self.pass_tokens(len(ids))
        if len(ids) > size:
            fired["layers"] += 1
            ids = torch.where(torch.arange(len(ids), device=ids.device)[:, None] < size, ids, -1)
        return union(self, ids, x)
    with mock.patch.object(Offload, "route_union", planted):
        yield fired


@contextlib.contextmanager
def spare_lent_outside_tail() -> Iterator[collections.Counter]:
    """D8s (C): a staging step's lending (calls ≥ 1, not the tail's) given a spare's slots — the first lent expert of
    each layer with a spare holds it. Output-invisible (a spare's bytes are its owner's): judged by the count of spare
    slots lent outside the tail."""
    from holon_std.tiered import store as tiered

    lend, fired = tiered.TieredStore.lend, collections.Counter()

    def planted(self, need, call=1, residency=None):
        picked = lend(self, need, call, residency)
        spare = self.state.get("spare")
        if spare is None:
            return picked
        has = spare[:, 0, 0] > 0                          # [G]: a layer's first spare is set
        first = picked.int().argmax(1)                    # each layer's first lent expert
        hit = has & picked.any(1)
        g = torch.arange(len(first), device=first.device)
        self.lent_slots[g, first] = torch.where(hit[:, None], spare[:, 0, 1:], self.lent_slots[g, first])
        fired["calls"] += 1
        return picked
    with mock.patch.object(tiered.TieredStore, "lend", planted):
        yield fired


@contextlib.contextmanager
def keep_copy_skipped() -> Iterator[None]:
    """docs/dev/v1-glm.md §6.3 (D8f): a kept SSD miss's copy into its RAM unit dropped — the request rows' keep unit
    cleared before the I/O worker reads them, so the unit `moe_tiers@2` gave it keeps its old bytes. Reports how
    often it fired."""
    from holon_std.tiered import store as tiered

    rows, fired = tiered.TieredStore.round_rows, collections.Counter()

    def planted(self, r, half=0):                                     # (D8g's rounds: a landing half each)
        rows(self, r, half=half)
        self.io_device(half)[:, 1:, 2].fill_(-1)
        fired[_when()] += 1
    with mock.patch.object(tiered.TieredStore, "round_rows", planted):
        yield
    print(f"plant keep-copy-skipped fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def tail_unmap_undone() -> Iterator[None]:
    """A tail step's lending (docs/dev/v1-moe-prefill.md D11) logs the range's experts unmapped but leaves them mapped:
    they keep naming slots the step's expert passes write their buffers into (D10), and the slots come back as empty
    slots while the experts still name them. `lent-slot-still-mapped` cannot stand in: the tail never calls `lend`.
    Reports the experts lent."""
    from holon_std.tiered import store as tiered

    lend_tail, fired = tiered.TieredStore.lend_tail, collections.Counter()

    def planted(self, *args):
        before = self.residency.device.clone()
        picked = lend_tail(self, *args)
        self.residency.device.copy_(before)                     # the unmap undone
        fired["lent"] += picked.sum()                          # a tensor: the step goes on without a host sync
        return picked
    with mock.patch.object(tiered.TieredStore, "lend_tail", planted):
        yield
    print(f"plant tail-unmap-undone fired: { {k: int(v) for k, v in fired.items()} }", file=sys.stderr)


# The tenancy's plants (docs/dev/v1-arena-tables.md §6) yield their counts, the first step each did harm at ("first
# bad step": a test checks it is the step caught, or the next launch's)


@contextlib.contextmanager
def arena_hold_keeps_expert() -> Iterator[collections.Counter]:
    """docs/dev/v1-arena-tables.md §6: a grown hold leaves one occupant of its range mapped — the grant's `lend_range`
    misses its first pick —, so the tenant writes over an expert's slots (the grant's errors bit must stop the step at
    its commit). Reports the grants."""
    from holon_std.tiered import tenancy

    grant, fired = tenancy.Tenancy._grant, collections.Counter()

    def planted(self, lo, hi):
        resolve = self.store.resolvers[0].resolve
        lend_range = resolve.lend_range

        def missing_one(*args, **kw):
            picked = lend_range(*args, **kw)
            if picked.any():
                fired.setdefault("first bad step", self.store._step)
            return picked & (picked.reshape(-1).cumsum(0).view_as(picked) != 1)
        resolve.lend_range = missing_one
        try:
            grant(self, lo, hi)
        finally:
            del resolve.lend_range
        fired["grants"] += 1
    with mock.patch.object(tenancy.Tenancy, "_grant", planted):
        yield fired
    print(f"plant arena_hold_keeps_expert fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def staging_lend_unborrowed() -> Iterator[collections.Counter]:
    """D6: a step lending a tenant S and borrowing nothing else (mode None) leaves the empty stacks visible — no
    `begin()` hiding them —: its admissions pop S's empty entries the tenant writes, and `_give_back` stacks the slots
    over them (harm: a step whose admissions popped). Reports the steps."""
    from holon_std.tiered.ring import Lent

    begin, give_back, fired = Lent.begin, Lent._give_back, collections.Counter()

    def planted(self):
        begin(self)
        if self.mode is None and self.lends is not None:
            self.store.n_empty.copy_(self.store.n_before)              # the stacks not hidden for the step
            fired["steps"] += 1

    def given_back(self):
        s = self.store
        if self.mode is None and self.lends is not None and bool((s.n_empty < s.n_before).any()):
            fired.setdefault("first bad step", s._step)
        give_back(self)
    with mock.patch.object(Lent, "begin", planted), mock.patch.object(Lent, "_give_back", given_back):
        yield fired
    print(f"plant staging_lend_unborrowed fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def staging_over_r() -> Iterator[collections.Counter]:
    """D2: S overlaps R by one unit — S's first unit is the first page of the first partition's —, so a step's
    staging would overwrite a held page (§6's structural check must refuse the layout as it is seeded: no step).
    Reports the layouts."""
    from holon_std.tiered import tenancy

    layout, fired = tenancy.Tenancy.layout, collections.Counter()

    def planted(self, seed, free):
        placed = layout(self, seed, free)
        first = next(b for b in self.blocks if b.part is not None)
        lent = next((b for b in self.blocks if b.part is None), None)
        if lent is not None and len(lent.pages):
            over = first.pages[0] * first.unit // lent.unit
            lent.pages = np.concatenate([[over], lent.pages[:-1]]).astype(np.int64)
            fired["layouts"] += 1
        return placed
    with mock.patch.object(tenancy.Tenancy, "layout", planted):
        yield fired
    print(f"plant staging_over_r fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def staging_down_pooled() -> Iterator[collections.Counter]:
    """D6: a step lending S holes only the tail's class at S's range (the down classes' S lendable), so its pool hands
    S's down slots to the ring and staging (harm: a step pooling one). Reports the layouts."""
    from holon_std.tiered import tenancy
    from holon_std.tiered.ring import Lent

    layout, pool_, fired, base = tenancy.Tenancy.layout, Lent._pool, collections.Counter(), {}

    def planted(self, seed, free):
        placed = layout(self, seed, free)
        s = self.store
        base[s] = s.s_ends, s.s_tops.clone()
        s.s_tops = torch.where(torch.arange(len(s.classes), device=s.s_ends.device) == s.tail[0], s.s_tops, s.s_ends)
        fired["layouts"] += 1
        return placed

    def pooled(self, *args):
        pool_(self, *args)
        s = self.store
        if self.lends is not None and self.mode is not None and s in base:
            pool, (lo, hi) = s.pool[:, :-1], base[s]
            if bool(((pool >= lo[:, None]) & (pool < hi[:, None])).any()):
                fired.setdefault("first bad step", s._step)
    with mock.patch.object(tenancy.Tenancy, "layout", planted), mock.patch.object(Lent, "_pool", pooled):
        yield fired
    print(f"plant staging_down_pooled fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def held_unfiltered() -> Iterator[collections.Counter]:
    """D6: a step lending S counts its held slots from every slot it found or lent — S's (call 0's lent entries) and
    the step's tail's included —, more than its pool holds: its stage lists run past the pool (harm: a count that
    differs). Reports the steps."""
    from holon_std.tiered.ring import Lent

    held, fired = Lent._held, collections.Counter()

    def unfiltered(count):
        def planted(self, *args):
            if self.lends is None:
                return count(self, *args)
            right, end, hole = count(self, *args), self.end, self.hole
            self.end, self.hole = torch.full_like(end, 1 << 30), None
            try:
                wrong = count(self, *args)
            finally:
                self.end, self.hole = end, hole
            fired["counts"] += 1
            if not torch.equal(right, wrong):
                fired.setdefault("first bad step", self.store._step)
            return wrong
        return planted
    with mock.patch.object(Lent, "_held", unfiltered(held)):
        yield fired
    print(f"plant held_unfiltered fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def coldest_hidden() -> Iterator[collections.Counter]:
    """Not a fault: an order a policy can reach (its heat moves with admission timing) — in each step lending S, the
    residents with a slot the step does not lend (S's unlent entries') rank coldest for the step's rounds (the
    policy's heat lowest, restored after). Reports the steps."""
    from holon_std.tiered.ring import Lent

    begin, fired = Lent.begin, collections.Counter()

    def ordered(self):
        s = self.store
        heat = s.state.get(getattr(s.policy, "heat", None) or "")
        if self.lends is None or self.mode is None or heat is None:
            return begin(self)
        res, saved = s.residency.device, heat.clone()
        heat.masked_fill_(((res >= 0) & ~self.lendable(res, s._class_index[:, None, :])).any(-1), -1)
        fired["steps"] += 1
        fired["tail steps"] += self.tail is not None
        try:
            begin(self)
        finally:
            heat.copy_(saved)
    with mock.patch.object(Lent, "begin", ordered):
        yield fired


@contextlib.contextmanager
def lend_hidden() -> Iterator[collections.Counter]:
    """D6: a step lending S lets its rounds pick S's residents (the term dropped: `lend` sees the whole map), counted
    but not pooled — the pool short of what the step holds, its staging past the pool —; under `coldest_hidden`'s
    order, so it bites (harm: a round's pick the step does not lend). Reports the steps."""
    from holon_std.tiered.ring import Lent

    pool, fired = Lent._pool, collections.Counter()

    def pooled(self, res, classes):
        s, n = self.store, self.store.borrowing_groups
        if self.lends is not None:
            fired["steps"] += 1
            ok = self.lendable(s.lent_slots[:n], s._class_index[:n][:, None, :])
            if bool(((s.lent_call[:n] >= 1)[..., None] & ~ok).any()):
                fired.setdefault("first bad step", s._step)
        return pool(self, res, classes)
    with mock.patch.object(Lent, "_hidden", lambda self, res, classes: torch.zeros_like(res[..., :1], dtype=bool)), \
            mock.patch.object(Lent, "_pool", pooled), coldest_hidden():
        yield fired
    print(f"plant lend_hidden fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def need_graphed() -> Iterator[collections.Counter]:
    """D3: a decode step whose `need` returned a return keeps its graph key — the tenant forgets it answered (its
    `answered` steps, the obligation's carry) —, so a graph replays it and its pending ranges are never applied (the
    store's pending-range assertion must fire at its commit). Reports the steps."""
    from holon_std.tiered import tenancy

    pull, fired = tenancy.Tenancy.pull, collections.Counter()

    def planted(self, step):
        lend = pull(self, step)
        if bool((step.n_query == 1).all()):
            for b, *_ in self.pending.get(step.step, ([],))[0]:
                getattr(b.tenant.need, "__self__", None).answered.discard(step.step)
                fired["steps"] += 1
                fired.setdefault("first bad step", int(step.step))
        return lend
    with mock.patch.object(tenancy.Tenancy, "pull", planted):
        yield fired
    print(f"plant need_graphed fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def partition_missing() -> Iterator[None]:
    """D4: a selecting row is left without its mirror partition (the partition freed after the row took it), which
    must raise QSA's assertion naming the row, never a read. Reports the rows."""
    from holon_std.mixers.qsa import mirror

    need, fired = mirror.Mirror.need, collections.Counter()

    def planted(self, plan):
        out = need(self, plan)
        for p in self.parts:
            if p.row is not None:
                p.row = None
                fired["rows"] += 1
                break
        return out
    with mock.patch.object(mirror.Mirror, "need", planted):
        yield
    print(f"plant partition_missing fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def cpu_wait_skipped(layers: tuple[int, ...] = (0,)) -> Iterator[None]:
    """F5b: the graph reads the CPU's rows of the layers in `layers` (by default the first: 1 in 48 on the vehicle,
    § 6's ≈ 1%) without waiting for the CPU — the row patch races the worker writing them. Reports the patches that
    skipped their wait (captured ones on every replay)."""
    from holon_std.moe import cpu

    collect, fired, slots = cpu.CpuShare.collect, collections.Counter(), set(layers)

    def planted(self, slot, y, rows):
        if slot not in slots:
            return collect(self, slot, y, rows)
        fired[_when()] += 1
        self.patch(y, self.device["rows"], rows)
    with mock.patch.object(cpu.CpuShare, "collect", planted):
        yield
    print(f"plant cpu-wait-skipped fired: {dict(fired)}", file=sys.stderr)


@contextlib.contextmanager
def cpu_gate_up_order() -> Iterator[None]:
    """F5b: the CPU experts read the merged gate / up halves swapped (silu(up) · gate; kernels.ggml_cpu's plant bit).
    Reports the CPU expert instances built with it."""
    from holon_plugins.kernels.ggml_cpu import plugin

    init, fired = plugin.CpuExperts.__init__, collections.Counter()

    def planted(self, *args, **kw):
        init(self, *args, **kw)
        self.plant, fired["instances"] = 1, fired["instances"] + 1
    with mock.patch.object(plugin.CpuExperts, "__init__", planted):
        yield
    print(f"plant cpu-gate-up-order fired: {dict(fired)}", file=sys.stderr)


def _shared(records, counts) -> int:
    """Admissions into a victim slot an earlier admission of the step took."""
    seen, n = set(), 0
    for g, _, b in records.tolist():
        n += (g, b) in seen
        seen.add((g, b))
    return n


def _landed(fence) -> bool:
    """Whether a copy's fence has passed: a deferred CPU job ran, a CUDA event completed, every fence of a load (std's
    `HostLoad`, the toy tier's)."""
    if hasattr(fence, "ran"):
        return fence.ran
    if callable(getattr(fence, "done", None)):              # a level I/O job's ticket
        return fence.done()
    if getattr(fence, "level", False):                     # a load reading the level: its copy, once enqueued
        return fence.enqueued and (fence.copy is None or _landed(fence.copy))
    if isinstance(getattr(fence, "fences", None), list):
        return all(_landed(f) for f in fence.fences)
    if hasattr(fence, "fence"):
        return _landed(fence.fence)
    event = getattr(fence, "_event", None)
    return event is None or event.query()


@contextlib.contextmanager
def _tier_plant(name: str, make: Callable[[collections.Counter], list]) -> Iterator[collections.Counter]:
    """The patches `make(fired)` returns in place; yields the plant's counter (`fired`: the times its broken path ran
    where the bug can matter) and reports it."""
    fired: collections.Counter = collections.Counter()
    with contextlib.ExitStack() as stack:
        for patch in make(fired):
            stack.enter_context(patch)
        yield fired
    print(f"plant {name} fired: {dict(fired)}", file=sys.stderr)


def _tier(name: str, make: Callable[[collections.Counter], list]) -> Callable[[], contextlib.AbstractContextManager]:
    return lambda: _tier_plant(name, make)


def _promote_unwaited(fired):
    """A step's launch does not wait for its rows' loads (copies on freed units it still waits for). Fired: loads
    not landed at that launch."""
    from holon.core.state import StateManager

    def planted(self, seqs):
        if self.index is None or not (self.waits or self.index.freed):
            return []
        loads = list({id(load): load for seq in seqs for load in self.waits.pop(seq.slot, ())}.values())
        for fence in self.index.freed.values():
            fence.wait()
        self.index.freed.clear()
        fired["fired"] += sum(not _landed(x) for x in loads)
        for seq in seqs:
            self.due.pop(seq.slot, None)
        return loads
    return [mock.patch.object(StateManager, "launching", planted)]


def _freed_unwaited(loading: bool):
    """Device units freed while a copy is on them are reused without waiting for it: an evicted loading block's
    load (`loading`), or a store reading the units (pages, and staging payload units). Fired: such copies not landed
    when their units were freed."""
    def make(fired):
        from holon.core.prefix import PrefixIndex

        free, attach = PrefixIndex._free, PrefixIndex.attach

        def planted_free(self, e):
            copy, load = e.copy, e.loading
            free(self, e)
            mine = load is not None if loading else copy is not None and not hasattr(copy, "due")   # a store's
            if mine and self.freed.pop(id(copy), None) is not None:
                fired["fired"] += not _landed(copy)

        def planted_attach(self, e, spec, payload, after=()):
            before = set(self.freed)
            held = attach(self, e, spec, payload, after)
            for key in set(self.freed) - before:
                if not hasattr(self.freed[key], "due"):        # the payload store's (not a load `poll` freed)
                    fired["fired"] += not _landed(self.freed.pop(key))
            return held
        return [mock.patch.object(PrefixIndex, "_free", planted_free)] + (
            [] if loading else [mock.patch.object(PrefixIndex, "attach", planted_attach)])
    return make


def _waiter_unref(fired):
    """A request publishing onto a block another request's promotion is loading (`_swap`) takes no reference on its
    units. Fired: such swaps."""
    from holon.core.state import StateManager

    swap = StateManager._swap

    def planted(self, slot, spec, span, units):
        before = tuple(self.held[slot][spec][span])
        swap(self, slot, spec, span, units)
        if before != tuple(units) and any(e.loading is not None and e.units.get(spec) == tuple(units)
                                          for e in self.index.entries.values()):
            self._pool(spec).decref(np.asarray(units, dtype=np.int32))
            fired["fired"] += 1
    return [mock.patch.object(StateManager, "_swap", planted)]


def _host_reads(tier, keys, payloads) -> list:
    return [(name, u) for k in [*((key, None) for key in keys), *payloads]
            for name, us in tier.copies[k].items() for u in us]


def _load_before_store(fired):
    """std.state_tier's load leaves out the stores that wrote the host units it reads (its copy's `after`, a payload
    load's fence). Fired: loads with such a store not landed."""
    from holon_std.state_tier.tier import HostTier

    load = HostTier.load

    def planted(self, keys, units, payloads, after):
        fired["fired"] += any(not _landed(f) for r in _host_reads(self, keys, payloads)
                              if (f := self.written.get(r)) is not None)
        written, self.written = self.written, {}
        try:
            return load(self, keys, units, payloads, after)
        finally:
            self.written = written
    return [mock.patch.object(HostTier, "load", planted)]


def _promote_wrong_unit(fired):
    """std.state_tier's page loads copy each block's neighbouring host units. Fired: blocks loaded."""
    from holon_std.state_tier.tier import HostTier

    load = HostTier.load

    def planted(self, keys, units, payloads, after):
        saved = {(k, None): self.copies[k, None] for k in keys}
        for (k, _), host in saved.items():
            self.copies[k, None] = {s: [(u + 1) % self.host[s].capacity for u in us] for s, us in host.items()}
        fired["fired"] += len(keys)
        try:
            return load(self, keys, units, payloads, after)
        finally:
            self.copies.update(saved)
    return [mock.patch.object(HostTier, "load", planted)]


def _swap_onto_lower(fired):
    """A block a request recomputes that only the tier holds is promoted into the request's own units, but the tier
    loads nothing into them: the request keeps its recomputed bytes (rev 8.2's semantic form). Fired: such blocks."""
    from holon.core.state import StateManager

    publish = StateManager.publish

    def planted(self, seq):
        tier = self.index.tier if self.index is not None else None
        if tier is None:
            return publish(self, seq)
        own, load = tier.__dict__.get("load"), tier.load

        def skipped(keys, units, payloads, after):
            fired["fired"] += len(keys)
            return load([], {}, payloads, after)
        tier.load = skipped
        try:
            return publish(self, seq)
        finally:
            if own is None:
                del tier.load
            else:
                tier.load = own
    return [mock.patch.object(StateManager, "publish", planted)]


def _gate_on_landing(fired):
    """A load-gated request runs once its copies have landed, not when the tier's clock reaches their due time.
    Fired: gating decisions that differ."""
    from holon.core.sched import Scheduler

    prefill = Scheduler._prefill

    def planted(self, budget):
        due, now = self.state.due, self.clock()
        saved = dict(due)
        for slot, t in saved.items():
            landed = all(_landed(x) for x in self.state.waits.get(slot, ()))
            fired["fired"] += landed != (t <= now)
            due[slot] = -math.inf if landed else math.inf
        try:
            return prefill(self, budget)
        finally:
            for slot in saved.keys() & due.keys():
                if math.isinf(due[slot]):                      # not a request admitted into the slot meanwhile
                    due[slot] = saved[slot]
    return [mock.patch.object(Scheduler, "_prefill", planted)]


def _promote_preempts(fired):
    """An admission whose promotion was trimmed for want of units refuses, so the scheduler preempts lower requests
    to make room. Fired: such refusals."""
    from holon.core.state import StateManager

    admit, promote, short = StateManager.admit, StateManager._promote, set()

    def planted_promote(self, seq, entries, resident):
        got = promote(self, seq, entries, resident)
        if len(got) < len(entries):
            short.add(id(seq))
        return got

    def planted_admit(self, seq):
        ok = admit(self, seq)
        if ok and id(seq) in short and len(self.held) > 1:
            short.discard(id(seq))
            self.release(seq)
            seq.num_computed = 0
            fired["fired"] += 1
            return False
        short.discard(id(seq))
        return ok
    return [mock.patch.object(StateManager, "_promote", planted_promote),
            mock.patch.object(StateManager, "admit", planted_admit)]


def _kids_any_level(fired):
    """A demoted block still counts as its parent's child for device eligibility (kids over every level). Fired:
    demotions under a parent."""
    from holon.core.prefix import PrefixIndex

    evict = PrefixIndex._evict

    def planted(self, e):
        parent = self.entries.get(e.parent) if e.parent is not None else None
        evict(self, e)
        if parent is not None and e.key in self.lower:
            parent.kids += 1
            fired["fired"] += 1
    return [mock.patch.object(PrefixIndex, "_evict", planted)]


def _interior_drop(fired):
    """std.state_tier's host level evicts page copies least recently used whether or not a child copy hangs below
    them (parents, older than their children, tend to go first). Fired: interior copies evicted."""
    from holon_std.state_tier.tier import HostTier

    room, release = HostTier._room, HostTier._release

    def planted(self, need, pages):
        kids = self.kids

        def released(k):                              # its bookkeeping on the real child sets
            fired["fired"] += k[1] is None and bool(kids.get(k[0]))
            self.kids = kids
            try:
                release(self, k)
            finally:
                self.kids = {}
        self.kids, self._release = {}, released                             # every copy looks like a leaf
        try:
            return room(self, need, pages)
        finally:
            self.kids = kids
            del self._release
    return [mock.patch.object(HostTier, "_room", planted)]


def _filed_early(which: Callable) -> Callable:
    """A payload `which(seq, at, payload, its kind)` picks is filed one block before its position (`register`)."""
    def make(fired):
        from holon.core.state import StateManager

        register = StateManager.register

        def planted(self, seq, spec, at, payload, done=None):
            kind = next(b.kind for b in self.bound if b.spec.name == spec)
            if which(seq, at, payload, kind) and at > self.index.block:
                at -= self.index.block
                fired["fired"] += 1
            return register(self, seq, spec, at, payload, done)
        return [mock.patch.object(StateManager, "register", planted)]
    return make


def _adopt_source_reused(fired):
    """std.state_tier's `loaded` ignores a reading step's end (`done`): a host payload unit an adopt reads may be
    reused by a later store without waiting for that step. Fired: reading steps ignored (on the CPU a step's adopt
    has run by its launch's end, so nothing can change there)."""
    from holon_std.state_tier.tier import HostTier

    loaded = HostTier.loaded

    def planted(self, load, done):
        if done is not None and done is not load and load.payloads:
            fired["fired"] += 1
            done = load
        return loaded(self, load, done)
    return [mock.patch.object(HostTier, "loaded", planted)]


def _adopt_source_reused_join(fired):
    """A request adopting a payload an earlier request loaded adopts it through that earlier load instead of its own
    (no reader of its own: the host unit may be reused before its step). Fired: adopts through an earlier load."""
    from holon.core.state import StateManager

    adopt = StateManager._adopt

    def planted(self, seq, entry):
        tier = self.index.tier if self.index is not None else None
        if tier is None:
            return adopt(self, seq, entry)
        own, load, reused = tier.__dict__.get("load"), tier.load, []
        earlier = self.__dict__.setdefault("_planted_loads", {})        # this engine's: keys repeat across engines

        def joined(keys, units, payloads, after):
            old = earlier.get(tuple(payloads))
            if old is not None and not keys:
                reused.append(old)
                fired["fired"] += 1
                return old
            earlier[tuple(payloads)] = got = load(keys, units, payloads, after)
            return got
        tier.load = joined
        try:
            adopt(self, seq, entry)
        finally:
            if own is None:
                del tier.load
            else:
                tier.load = own
        for old in reused:                     # its first reader told the tier already: not again
            if (track := self.index.loads.get(id(old))) is not None and old.told:
                track[2] = True
    return [mock.patch.object(StateManager, "_adopt", planted)]


def _store_early(fired):
    """A page store at publish is ordered after the committed step, not the last launched one (which may still write
    the published blocks). Fired: stores issued while the last launched step had not ended."""
    from holon.core.engine import Engine
    from holon.core.prefix import PrefixIndex

    commit, store, committing = Engine._commit, PrefixIndex.store, []

    def planted_commit(self, step):
        committing.append(step.out.done)
        try:
            return commit(self, step)
        finally:
            committing.pop()

    def planted_store(self, entries, evicting=False):
        if evicting or not committing or self.last is None or committing[-1] is self.last:
            return store(self, entries, evicting)
        fired["fired"] += not _landed(self.last)
        last, self.last = self.last, committing[-1]
        try:
            return store(self, entries, evicting)
        finally:
            self.last = last
    return [mock.patch.object(Engine, "_commit", planted_commit),
            mock.patch.object(PrefixIndex, "store", planted_store)]


def _load_no_after(fired):
    """A promotion's load ignores its `after` (the last launched step, copies on reused units). Fired: promotions
    with such a fence not landed."""
    from holon.core.prefix import PrefixIndex

    promote = PrefixIndex.promote

    def planted(self, entries, units, after):
        fired["fired"] += any(not _landed(f) for f in after)
        return promote(self, entries, units, [])
    return [mock.patch.object(PrefixIndex, "promote", planted)]


def _read_unwaited(fired):
    """std.state_tier enqueues a level load's H2D at once, not once its reads are done. Fired: such enqueues with a
    read not done."""
    from holon_std.state_tier.tier import HostTier

    def planted(self, load, jobs, after, written):
        fired["fired"] += any(not f.done() for f in written if callable(getattr(f, "done", None)))
        self._enqueue(load, jobs, after)
    return [mock.patch.object(HostTier, "_after_reads", planted)]


def _store_no_after(fired):
    """A page store's D2H is not ordered after the last launched step (which may still write the published
    blocks). Fired: stores issued with that step not landed."""
    from holon.core.prefix import PrefixIndex

    store = PrefixIndex.store

    def planted(self, entries, evicting=False):
        last = self.last
        fired["fired"] += last is not None and not _landed(last)
        self.last = None
        try:
            return store(self, entries, evicting)
        finally:
            self.last = last
    return [mock.patch.object(PrefixIndex, "store", planted)]


def _slot_reuse_unwaited(fired):
    """std.state_tier writes a copy into a level slot without waiting for the last job of the copy that held it (a
    write still running there lands after, over it). Fired: writes into such slots."""
    from holon_std.state_tier.tier import HostTier

    write_back = HostTier._write_back

    def planted(self, k, urgent, dependent=None):
        held = self.slot_jobs
        fired["fired"] += sum(1 for name in self.copies[k] for s in list(self.slots[name])[:len(self.copies[k][name])]
                              if (name, s) in held and not held[name, s].ticket.done())
        self.slot_jobs = {}
        try:
            return write_back(self, k, urgent, dependent)
        finally:
            self.slot_jobs = held
    return [mock.patch.object(HostTier, "_write_back", planted)]


def _free_on_ticket(fired):
    """std.state_tier frees a written-back copy's host units when the write completes, not when it is decided (its
    next decisions then depend on I/O timing). Fired: such write-backs."""
    import threading

    from holon_std.state_tier.tier import HostTier

    write_back = HostTier._write_back

    def planted(self, k, urgent, dependent=None):
        units = {name: list(us) for name, us in self.copies[k].items()}
        write_back(self, k, urgent, dependent)
        ticket = self.jobs[k].ticket
        for name, us in units.items():
            for u in us:
                if u in self.free[name]:                     # (one still read sits in limbo instead)
                    self.free[name].remove(u)
        fired["fired"] += 1

        def back():
            ticket._event.wait()
            for name, us in units.items():
                self.free[name].extend(us)
        threading.Thread(target=back, daemon=True).start()
    return [mock.patch.object(HostTier, "_write_back", planted)]


def _torn_manifest(checked: bool):
    """At a persisting close the snapshot is renamed into place but the data writes of the close never land (killed
    before the data `fdatasync`); `checked` False also disables restore's crc check. Fired: data writes lost."""
    def make(fired):
        from holon_std.state_tier.ssd import SsdLevel
        from holon_std.state_tier.tier import HostTier

        close = HostTier.close

        def planted(self):
            level = self.level
            if isinstance(level, SsdLevel) and level.persist == "close":
                io = level._io

                def killed(name, slot, unit, write):
                    if write:
                        fired["fired"] += 1
                        return None
                    return io(name, slot, unit, write)
                level._io = killed
            return close(self)
        return [mock.patch.object(HostTier, "close", planted)] + (
            [] if checked else [mock.patch.object(SsdLevel, "_verify", lambda self, name, slot, crc, local: True)])
    return make


def _stale_slot(fired):
    """The SSD level does not unlink the manifest at startup: a later crash leaves the old snapshot naming slots that
    were rewritten since. Fired: manifests kept."""
    from holon_std.state_tier.ssd import MANIFEST, SsdLevel

    bind = SsdLevel.bind

    def planted(self, ctx, shapes, identity):
        path = self.root / MANIFEST
        text = path.read_text() if path.exists() else None
        out = bind(self, ctx, shapes, identity)
        if text is not None:
            path.write_text(text)
            fired["fired"] += 1
        return out
    return [mock.patch.object(SsdLevel, "bind", planted)]


# Tier plants (docs/dev/v1-kv-tiers.md §6, `holon_judge tiers --plant`): name -> (plant, the checks it must fail;
# `reuse`
# and `fork` are run-identity's closed-loop variants, `tiers.LOOPS`). Each yields its counter (`fired`).
# tentative-shift is also a policy plant: here the audit (a payload filed away from its position) catches it. The SSD
# level's (read-unwaited, free-on-ticket, torn-manifest, stale-slot) need `state_tier.levels = ssd`; `restart` is
# the restart check.
TIER_PLANTS: dict[str, tuple[Callable[[], contextlib.AbstractContextManager], tuple[str, ...]]] = {
    name: (_tier(name, make), checks) for name, make, checks in [
        ("promote-unwaited", _promote_unwaited, ("invariance", "identity")),
        ("load-reuse-unwaited", _freed_unwaited(loading=True), ("identity", "reuse")),
        ("waiter-unref", _waiter_unref, ("identity",)),
        ("load-before-store", _load_before_store, ("invariance", "identity")),
        ("store-unwaited", _freed_unwaited(loading=False), ("invariance", "identity")),
        ("promote-wrong-unit", _promote_wrong_unit, ("invariance",)),
        ("swap-onto-lower", _swap_onto_lower, ("invariance",)),
        ("gate-on-landing", _gate_on_landing, ("identity",)),
        ("promote-preempts", _promote_preempts, ("identity",)),
        ("kids-any-level", _kids_any_level, ("identity",)),
        ("interior-drop", _interior_drop, ("identity",)),
        ("adopt-source-reused", _adopt_source_reused, ("identity", "fork")),
        ("adopt-source-reused-join", _adopt_source_reused_join, ("identity", "fork")),
        ("store-early", _store_early, ("invariance", "identity")),
        ("load-no-after", _load_no_after, ("invariance", "identity")),
        ("tentative-shift", _filed_early(lambda seq, at, p, kind: p.tentative), ("identity",)),
        ("read-unwaited", _read_unwaited, ("invariance", "identity")),
        ("free-on-ticket", _free_on_ticket, ("identity",)),
        ("slot-reuse-unwaited", _slot_reuse_unwaited, ("identity",)),
        ("store-no-after", _store_no_after, ("invariance", "identity")),
        ("torn-manifest", _torn_manifest(checked=True), ("restart",)),
        ("torn-manifest-unchecked", _torn_manifest(checked=False), ("restart",)),
        ("stale-slot", _stale_slot, ("restart",))]}
# The checkpoint policies' plants (`bounded --policies --plant`): a `branch` payload (at the request's branch point)
# or an `answer` one (tentative) filed one block early.
POLICY_PLANTS: dict[str, Callable[[], contextlib.AbstractContextManager]] = {
    "branch-off-by-one": _tier("branch-off-by-one", _filed_early(          # where a `branch` policy checkpoints
        lambda seq, at, p, kind: not p.tentative and at == seq.branch_at > 0 and any(
            type(x).__name__ == "Branch" for x in getattr(kind, "policies", ())))),
    "tentative-shift": _tier("tentative-shift", _filed_early(lambda seq, at, p, kind: p.tentative))}


QWEN35_PLANTS: dict[str, Callable[[], contextlib.AbstractContextManager[None]]] = {
    "qwen35-tiled-as-grouped": lambda: _qwen35_facts(order="grouped"),
    "qwen35-rotary-all-dims": lambda: _qwen35_facts(rotary_dim=256, sections=[]),     # partial_rotary_factor read as 1
    "qwen35-norm-offset-twice": lambda: _qwen35_transform("qwen3_5.minus_one", lambda t: t.float()),
    "qwen35-a-log-sign": lambda: _qwen35_transform("qwen3_5.a_log", lambda t: -torch.log(-t.float())),
    "qwen35-gate-one-block": qwen35_gate_one_block, "qwen35-stale-state": qwen35_stale_state,
    "qwen35-qk-unnormalized": qwen35_qk_unnormalized, "qwen35-conv-state-dropped": qwen35_conv_state_dropped,
    "payload-one-block-early": payload_one_block_early, "padding-on-a-real-slot": padding_on_a_real_slot}


PLANTS: dict[str, Callable[[], contextlib.AbstractContextManager[None]]] = {
    "adoption-off-by-one": adoption_off_by_one, "wrong-block": wrong_block,
    "stale-device-token": stale_device_token, "rare-stale-device-token": lambda: stale_device_token(every=101),
    # GGUF Tier A: S5's calibration bug on the file's rope base, and three misreadings of its tensors.
    "gguf-rope-theta-9e5": lambda: _loaded(cfg={"rope_theta": 9e5}),
    "gguf-transposed-attn-output": lambda: _loaded(_transposed_attn_output),
    "gguf-gate-up-swapped": lambda: _loaded(_gate_up_swapped),
    "gguf-qk-permuted": lambda: _loaded(_qk_permuted),
    # GGUF Tier B
    "ggml-wrong-type": ggml_wrong_type, "ggml-stale-q8_1": ggml_stale_q8_1,
    "rare-ggml-stale-q8_1": lambda: ggml_stale_q8_1(every=9973),      # ~ one linear in 55 forwards
    # MoE Tier A and the bf16 HF path (Qwen3-30B-A3B: the one-layer plants at layer 24)
    **moe_plants(24), **hf_moe_plants(24, 128),
    # Quantized HF checkpoints (docs/dev/m06-lowp.md §4.8)
    **hf_quant_plants(18), **fp4_plants(18), **fp8_plants(18),
    # MoE Tier B
    "ggml-experts-wrong-type": ggml_experts_wrong_type, "ggml-experts-stale-q8_1": ggml_experts_stale_q8_1,
    "router-prefill-bf16-logits": lambda: router_prefill("router-prefill-bf16-logits"),
    "router-prefill-short-k": lambda: router_prefill("router-prefill-short-k"),
    "qlinear-partials-bf16": lambda: qlinear_fixup(1, "qlinear-partials-bf16"),
    "qlinear-large-no-fixup": lambda: qlinear_fixup(2, "qlinear-large-no-fixup"),
    "rare-ggml-experts-stale-q8_1": lambda: ggml_experts_stale_q8_1(every=9973),
    **QWEN35_PLANTS,
    # The fused q/k norm + rope + KV write (docs/dev/m07-perf.md D3)
    "qk-rope-kv-page-slot": qk_rope_kv_page_slot, "qk-rope-kv-decode-position": qk_rope_kv_decode_position,
    # The windowed prefill (docs/dev/v1-muse-glimmer.md §3)
    "window_left_off_by_one": window_left_off_by_one, "prefill_window_off": prefill_window_off,
    # Expert offload with adaptive placement (docs/dev/v1-offload.md §6)
    "resolve-off-by-one": resolve_off_by_one, "map-before-landing": map_before_landing,
    "map-stale-slot": map_stale_slot, "owner-race": owner_race,
    "owner-race-unchecked": lambda: owner_race(checked=False),
    "lfu-victim-needed": lambda: _lfu_kernel(1, "lfu-victim-needed",           # victims the step's decode rows route
                                             lambda r, c: int(sum(c[g, b] > 0 for g, _, b in r.tolist()))),
    "lfu-shared-victim": lambda: _lfu_kernel(2, "lfu-shared-victim", _shared),
    "lent-slot-still-mapped": lent_slot_still_mapped, "tail-unmap-undone": tail_unmap_undone,
    "exclusive_lent_not_demoted": exclusive_lent_not_demoted, "promote_spare_unlogged": promote_spare_unlogged,
    "promote_victim_code": promote_victim_code, "landing_reuse_unfenced": landing_reuse_unfenced,
    "ondemand_round_unjoined": ondemand_round_unjoined, "keep_copy_skipped": keep_copy_skipped,
    "moves_unfenced": moves_unfenced,
    # D8w (docs/dev/v1-glm.md): the whole-expert tail's compaction and its loan ranges
    "tail_down_not_compacted": tail_down_not_compacted, "compaction_map_stale": compaction_map_stale,
    "compaction_return_wrong_layer": compaction_return_wrong_layer, "compaction_beside_moves": compaction_beside_moves,
    "loan_range_overlap": loan_range_overlap,
    # Tenants in the arena (docs/dev/v1-arena-tables.md §6): the store's holds, lends and counts, QSA's partitions
    "arena_hold_keeps_expert": arena_hold_keeps_expert, "staging_lend_unborrowed": staging_lend_unborrowed,
    "staging_over_r": staging_over_r, "staging_down_pooled": staging_down_pooled, "held_unfiltered": held_unfiltered,
    "lend_hidden": lend_hidden,
    "need_graphed": need_graphed, "partition_missing": partition_missing,
    # D8s: a staging step's rounds through fixed slots
    "round_slots_reused_early": round_slots_reused_early, "round_slot_shared": round_slot_shared,
    "part_one_role": part_one_role, "spare_lent_outside_tail": spare_lent_outside_tail,
    # D8g: gathers by copy engines beside the compute (`worker_late`: its harness's late worker, no plant)
    "worker_late": worker_late, "gather_part_unwaited": gather_part_unwaited,
    "round_set_reused_early": round_set_reused_early, "ssd_set_reused_early": ssd_set_reused_early,
    "fence_waits_unrecorded": fence_waits_unrecorded, "landing_half_reused_early": landing_half_reused_early,
    "round_rows_shared": round_rows_shared, "io_word_stale": io_word_stale,
    "cuda_event_on_generic": cuda_event_on_generic,
    "readback_unwaited": readback_unwaited, "readahead_wait_after_tiered": readahead_wait_after_tiered,
    "readahead_slot_reused": readahead_slot_reused, "union_one_pass": union_one_pass,
    # The CPU's share of the misses (F5b; bounded L2 with placement frozen, run-identical with adaptive placement on)
    "cpu-wait-skipped": cpu_wait_skipped, "cpu-gate-up-order": cpu_gate_up_order,
    # QSA's selection (docs/dev/v1-flash-next.md §6.3): L2 on v1-long, and the decode-divergence gate
    "qsa_select_shift": lambda: qsa_select_shift(False), "qsa_decode_select_shift": lambda: qsa_select_shift(True),
    "qsa_pool_rope_last": qsa_pool_rope_last, "hc_inject_unscaled": hc_inject_unscaled,
    "ple_gate_no_sqrt": ple_gate_no_sqrt, "rows_off_by_one": rows_off_by_one, "aux_row_padding": aux_row_padding,
    "ple_state_not_carried": ple_state_not_carried, "ple_state_bf16": ple_state_bf16, "shexp_gate_off": shexp_gate_off,
    "mtp_stream0": mtp_stream0, "linear_rows_swap": linear_rows_swap,
    "no_mirror": lambda: qsa_no_mirror(False), "mtp_no_mirror": lambda: qsa_no_mirror(True),
    "no_seed_refresh": qsa_no_seed_refresh, "stale_map": qsa_stale_map, "no_epoch": qsa_no_epoch,
    "no_materialize_bump": no_materialize_bump, "select_bound_short": select_bound_short,
    "qsa_meta_off_by_one": qsa_meta_off_by_one, "qsa_dense_rows_skip": qsa_dense_rows_skip,
    **{name: functools.partial(qsa_dma, name) for name in ("dma_last_run_kv", "dma_last_run_raw", "dma_no_part",
                                                         "dma_no_raw_gather")},
    **{name: functools.partial(qsa_mirror, name) for name in ("mirror_tag_ignores_generation", "mirror_epoch_ignored",
                                                            "mirror_write_host_only", "mirror_window_short")},
    "refill_unjoined": refill_unjoined,
    # Qwen4-35B-A3B's merged layouts (docs/dev/v1-qwen4-35b.md §4): the LCm tiny model's CPU tests
    "gdn_ba_swapped": gdn_ba_swapped, "gdn_z_heads_untiled": gdn_z_heads_untiled,
    "mtp_eh_halves_swapped": mtp_eh_halves_swapped,
    # GLM-5.3-Flash (docs/dev/v1-glm.md §6.3): the tiny CPU model's
    **GLM_PLANTS, **GLM_GPU_PLANTS, **REFERENCE_PLANTS,
    # Muse Glimmer (docs/dev/v1-muse-glimmer.md §4): the tiny CPU model's 2(a)
    **MUSE_PLANTS,
    # Speculative decoding on a recurrent mixer (bounded --spec-vs-plain; docs/dev/m04-spec.md §5)
    "replay-off-by-one": replay_off_by_one, "verify-writes-state": verify_writes_state,
    # … and across slots: bounded --spec-vs-plain's judgement (2) (judge/tests/test_bounded.py)
    "neighbour-token": lambda: neighbour_verify("token"),
    "rare-neighbour-token": lambda: neighbour_verify("token", 127),
    "neighbour-accept": lambda: neighbour_verify("accept"),
    "neighbour-commit": neighbour_commit,
    # Speculative verification (L0-dist, plugins/tests/test_rejection.py; the n_draft cap, test_spec.py)
    "unmasked-padding": unmasked_padding,
    # Draft heads (L0-drafter, `holon_judge drafter`)
    "dflash-tap-offset": dflash_tap_offset, "dflash_wrapped_head": dflash_wrapped_head,
    # Logits processors (docs/dev/m05-grammar.md §5): the graphs-vs-eager toy proof (plugins/tests/test_ngram.py), and
    # grammar.xgrammar's (plugins/tests/test_grammar.py)
    "mask-rows-not-reset": mask_rows_not_reset, "mask-column-shift": mask_column_shift,
    # A draft policy's undeclared k 0 (docs/dev/v1-graph-mem.md D5): the serve check's misses
    "k_zero_undeclared": k_zero_undeclared,
    "no-rollback-after-probe": no_rollback_after_probe, "mask-bit-order": mask_bit_order,
    "stop-tokens-masked": stop_tokens_masked, "closing-tokens-masked": closing_tokens_masked,
    # State tiers (docs/dev/v1-kv-tiers.md §6): `holon_judge tiers --plant`, and the policies' `bounded --policies`
    **{name: plant for name, (plant, _) in TIER_PLANTS.items()}, **POLICY_PLANTS}
