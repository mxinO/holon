"""The op contracts of QSA, Qwen3.8-Flash-Next's indexed sparse attention (docs/dev/v1-flash-next.md D6). Their oracles
are in `reference.py`; kernels come from kernel plugins. Kernel instances are stateless across steps and safe to call
inside CUDA graphs. (The unit, `std.mixers.qsa@1`, lands with FN's core seams; these contracts stand alone.)

**Blocks.** A sequence's tokens form blocks of `ratio` (4) consecutive positions; block b holds positions
ratio·b … ratio·b + ratio − 1. A query at position p sees n = (p + 1) // ratio complete blocks and, when
(p + 1) % ratio ≠ 0, the open block n (its positions up to p).

**State** (two paged specs of the mixer, in separate page groups, `page % ratio == 0`): the gqa KV cache (`"kv"`, any
of `std.mixers.gqa`'s layouts) and the index keys (`"idx"`): per unit, `raw` [units, page, Dk] in the model dtype —
every token's index key as projected (unnormed, unrotated) — and `pooled` [units, page / ratio, Dk] float32, one key per
complete block. Block b of a sequence lives in its page (ratio·b) // page, at (ratio·b % page) / ratio. Within a unit
both are dense rows; units may be strided (a layer's segment of a unit holds its raw keys, then its pooled keys):
kernels address units by `raw.stride(0)` and `pooled.stride(0)`.

**Addressing** (every op): `seq` [T] int32, each token's row of `table` [slots, max_pages] (int32 unit ids; −1: a
padding token, which reads nothing and writes nothing), and `positions` [T] int64, its position in that sequence.
**Precondition:** each sequence's tokens are consecutive rows of the call, in position order (the batch layout).

- `qsa_index@1`: instance `(k [T, Dk] (its rows may be strided), raw, pooled, table, seq, positions, weight [Dk],
  cos_sin) -> None`: stores each
  token's k into `raw` at its position, then, for every token that completes a block (p % ratio = ratio − 1), pools that
  block **from the raw keys as stored after the call** (a position the call stores reads the value it stores; never
  values kept from an earlier step, so a block completed by rejected drafts is rewritten when its positions are
  appended again): `pooled[b] = rope(norm(bf16(mean_f32(raw[ratio·b … ratio·b + ratio − 1]))))`:
  the mean in float32 rounded once to the model dtype, then a zero-centred RMSNorm (x · rsqrt(mean(x²) + eps) ·
  (1 + weight)) and a neox rotation of the first `rotary_dim` dims at position ratio·b (`cos_sin`: `rope@1`'s table),
  both in float32, stored float32. Facts: head_dim, ratio, page, rotary_dim, max_positions, eps, dtype.
- `qsa_index@2` (docs/dev/v1-long-context.md D2): `@1` plus a last argument `raw_table` [slots, max_pages'] | None: the
  raw keys are addressed through it (their own page group, e.g. a host pool's, page `raw.shape[1]`), the pooled keys
  through `table` (page `pooled.shape[1]` · ratio); `@1` is `@2` with `raw_table = table` (or None). Resident sites
  select `@1` (one provider spec serves every major).
- `qsa_index@3` (docs/dev/v1-arena-tables.md D4): `@2` plus optional last arguments `mirror` [pages, page / ratio, Dk]
  float32 (pages may be strided, as `pooled`'s units) and `mirror_table` [slots, max_pages'] int32: every pooled key the
  call stores through `table` it also stores, the same bits, at the same offset of the mirror page
  `mirror_table[seq, start // page]` when that entry is ≥ 0 (−1: the row has no mirror page there) and `seq` is one of
  its rows (it may have fewer than `table`: a unit-keyed mirror passes the host table less its padding row, whose
  null unit it does not hold). `@2` is `@3` without them. Streamed QSA selects `@3`.
- `qsa_select@1`: instance `(q [T, Hi, Dk], pooled, table, seq, positions, w [T, Hi] f32 | None = None) -> blocks
  [T, budget / ratio + 1] int32`: per query (q normed and rotated by the unit, any float dtype), the scores of its n
  complete blocks `s_b = Σ_h relu(⟨q_h, pooled_b⟩) / √Dk` — with the fact `head_weights` (true; GLM's DSA indexer,
  docs/dev/v1-glm.md D5; given only then) `Σ_h w_h · relu(⟨q_h, pooled_b⟩) / √Dk`, `w` the row's signed head weights —
  in float32 with IEEE products, and its top min(budget / ratio, n) blocks, ties
  to the lower block (D2's rule); written ascending, then the open block n when there is one, then −1. A query with
  n ≤ budget / ratio thus selects every block (dense). Rows of padding tokens are all −1. Score workspaces are
  sub-batched (at most 512 queries per pass). **Shape-invariant:** a query's scores, and so its selection, are the same
  bits alone and inside any call, whatever its other rows and their number, and whatever the table's width:
  `table` covers every row's positions (a caller may hand a narrower view), and its width may size the work, never
  the bits (docs/dev/v1-long-context.md D8, rev 8). A provider may keep `error`, a `BuildCtx.static` int32 [1] (one
  a model may serve all its sites) it adds 1 to for each row past the table, whose selection is then unspecified,
  never reading past the table; the unit stops the engine at the step's commit when it is nonzero. Facts: heads,
  head_dim, ratio, budget, page[, head_weights].
- `qsa_select@2` (docs/dev/v1-arena-tables.md D5): `@1`, and a query with n ≤ budget / ratio (which selects every
  block) reads no pooled key and no entry of `table`: its row's entries may be −1 or name units it does not own (a
  short row beside a long one in a sparse step; streamed QSA mirrors no short row's pages). Its output is `@1`'s.
- `qsa_attend@1` (prefill, decode and verify rows alike): instance `(q [T, Hq, D], kv, blocks, table, seq, positions,
  gate [T, Hq, D] | None) -> [T, Hq, D]` of q's dtype: per query, softmax(q k^T / √D) v over exactly the tokens of its
  `blocks` (all `ratio` of a complete block; the open block's up to p), kv heads shared by Hq / Hkv query heads,
  float32 softmax and sums; with `gate` (the attention's output gate, any row and head strides), times σ(gate) in
  float32 before the one rounding, so the gate costs no launch of its own.
  **Every `kv` layout of `std.mixers.gqa` is read in the kernel**, `kv.hnd.q8_0` (values int8 and fp16 scales per 32)
  included, so a q8_0 deployment never dequantizes the cache first (panel C, step 0). A padding token's output is 0.
  Facts: heads, kv_heads, head_dim, ratio, width (budget / ratio + 1), page, layout, q_dtype, kv_dtype.

A step whose rows all have host-known lengths ≤ (budget / ratio) · ratio + ratio − 1 (2,051) runs the dense gqa ops
instead (D6).

GLM-5.3-Flash's DSA (docs/dev/v1-glm.md D5; HF's `Glm5NextTextIndexer` and absorbed `Glm5NextTextAttention`) shares the
blocks (pools of `ratio` = 4), the addressing and `qsa_select@1` (with head weights); its state is a latent `"kv"`
spec — per unit `[page, Dc]` in the model dtype, one copy read as both keys and values — and an `"idx"` spec — per
unit its raw keys [page, Dk] and gates [page, Dk] (model dtype) and pooled keys [page / ratio, Dk] float32:

- `dsa_index@1`: instance `(k [T, Dk], gate [T, Dk], raw, gates, pooled, ape [ratio, Dk] f32, table, seq, positions)
  -> None`: stores each token's k and gate at its position, then, for every token that completes a block, pools that
  block **from the raw keys and gates as stored after the call** (as `qsa_index@1`): `pooled[b] = Σ_c softmax_c(gate_c
  + ape_c) · k_c` per channel over the block's `ratio` tokens c, in float32 (the softmax over the tokens, per channel),
  stored float32. Facts: head_dim, ratio, page, dtype.
- `mla_attend@1` (prefill, decode and verify rows alike): instance `(q [T, H, Dc], kv [units, page, Dc], blocks,
  table, seq, positions) -> [T, H, Dc]` of q's dtype: per query the absorbed attention over the latent —
  `softmax(scale · q · cᵀ) · c` over exactly the tokens of its `blocks` (as `qsa_attend@1`'s), in float32, one rounding;
  `scale` the fact (1 / √(the query-key head dim)). A padding token's output is 0. Facts: heads, latent, ratio, width,
  page, scale, q_dtype, kv_dtype.

**The block cache** (docs/dev/v1-long-context.md D5, D6; streamed QSA: the authoritative KV in a mapped host pool of
`ratio`-token units, so a block is a unit and every copy below is a whole unit of `unit_bytes` bytes, whatever the KV
layout). `qsa_cache@1`'s state is QSA's, one `CacheState` per page group of L layers (`layer` below: the index within
the group), every tensor on the device:

- `maps` [L, R, MB] int32, R = max_seqs + 1 table rows, MB the `kv` table's columns: `maps[l, row, block]` → a cache
  slot or −1. **The attention reads `maps[l]` as its page table** (page = `ratio`) and `cache[l]` as its pool.
- `tags` [L, 3, C] int32: per slot its (row, block, epoch); row −1: empty (the initial state).
- `stamps` [L, 2, C] int32: per slot the last call value that stamped it, and its reference bit (0 / 1).
- `clock` [L, 2] int32: the layer's call counter and its CLOCK hand.
- `cache` [L, C, unit_bytes] uint8: the slots, a segmented pool's buffer (one segment a layer).
- `host` [L, U, unit_bytes] uint8: the `kv` pool's device view (`Pool.device_view`; one segment a layer).
- `table` [R, MB] int32: the `kv` page table (host units; page `ratio`, so block b is column b).
- `epoch` [R] int32: each row's epoch (the core's `Pages.epoch`).

`cache_state` builds the first four in their initial state. Terms: a (row, block) is **current** when its map entry
names a slot whose tag is (row, block, epoch[row]); an **epoch miss** when it names a slot tagged (row, block) at
another epoch; **fresh** otherwise. A slot is **stamped** by a call when its stamp equals the call's value; stamping
also sets its reference bit.

**The map invariant**, kept by every call (the CPU provider asserts it after each): `maps[l, row, block]` is −1 or a
slot whose tag holds (row, block) at some epoch, and each (row, block) has at most one tagged slot. Hence a stale entry
(a row's next request, a re-pointed or loaded column: every such change bumps the row's epoch) is an epoch miss, never
a wrong read.

**Every call** takes a fresh value of its layer's counter (`clock[l, 0] + 1`, wrapping; `prepare`: every layer's) and
**stamps first**: before its first claim it stamps every slot it will use or keep — its current blocks' slots and the
slots its epoch misses will be re-claimed into — so no claim of the same call can take them. **A claim** of a (row,
block) that is not current: an epoch miss keeps its slot; a fresh one takes a **victim**: second-chance CLOCK, the hand
passing slots stamped by this call untouched, clearing set reference bits as it passes, and stopping after the first
slot with neither, which it takes (the next search starts after it). The callers' caps guarantee an unstamped slot, so
two sweeps find one. The claim reads the victim's tag at claim time and clears the victim's old entry `maps[l, r', b']`
**only if it still names the victim** (then sets the new entry): the conditional clear. A claimed slot is tagged (row,
block, epoch[row]) and stamped. Claims run in the order each method gives, one at a time as far as any result shows.

Instance facts: `layers` (L), `capacity` (C), `unit_bytes` (a multiple of 16), `ratio`, `reserve` (G: the most
distinct blocks one `resolve` call can name, D5's (the most query tokens of a cache-path step) × width; C > G). Every
method is fixed-shape (its grid follows its arguments' shapes) and graph-safe (state, counts and lists on the device,
no host sync); a provider may keep per-instance device scratch. A call's copies land before the next kernel on the
stream reads them.

- `qsa_cache@1.prepare(state, seq [T] int32, positions [T] int64, units [L, T] int32, ahead: int = 0) -> None`: every
  layer at once, before the forward's KV writes. `seq` and `positions` as the addressing above (each sequence's
  tokens consecutive and in position order; −1: padding). The call **covers**, per row, each token's block, then
  after the row's last token (at p) the blocks starting in (p, p + `ahead`]; a covered block is **claimable** when its
  first position is a token's position or past the row's last. Stamps first, then claims every claimable block that
  is not current, in the covered order, with no copy (its positions this step does not write are past the row's
  length); then `units[l, t]` = the slot of token t's block when current, else −1: the KV write's mirror unit. So a
  decoding row stays all-hit when it opens a block; `ahead` (a drafter's sub-steps) maps the blocks they will write.
- `qsa_cache@1.resolve(state, layer: int, blocks [T, W] int32, seq [T] int32, dense: [R, MB] int32 | None = None)
  -> None`: the entries (t, j) with `seq[t]` ≥ 0 and `blocks[t, j]` ≥ 0 (a selection's output, or every block of a
  dense row) each name (seq[t], blocks[t, j]). Stamps first (current entries and epoch misses), then claims, in (t, j)
  order, each entry not current at its turn (so each (row, block) once), copying the host unit
  `host[l, table[row, block]]` into its slot. After the call every entry's block is current and its slot holds the host
  unit's bytes. With `dense` (the dense ops' table, the map's shape): after the call's claims, `dense[row, :W]` =
  `maps[layer, row, :W]` for every row `seq` names (≥ 0), all-hit calls included; its other rows and columns untouched.
- `qsa_cache@1.step_meta(state, slots [B] int64, query_start [B + 1] int64, positions [T] int64, write_index [T]
  int64, page: int, out: StepMeta) -> None`: a step's (or a drafter sub-step's) per-token metadata, written into
  `out`'s tensors (each T long: [T], [T, W], [L, T]): `seq[t]` = `slots[r]` for the r with query_start[r] ≤ t <
  query_start[r + 1], −1 past the last; `write_unit[t]`, `write_off[t]` = write_index[t] floor-divided by `page` and its
  remainder (int64); with `out.blocks` (not None), each token's every block as `qsa_select@1` writes them when a query
  selects all it sees (its n = (p + 1) // ratio complete blocks ascending, the open block n when (p + 1) % ratio ≠ 0,
  then −1; W = its width, at least n + 1); with `out.units` (not None), `units[l, t]` = the slot of token t's block
  (positions[t] // ratio) in layer l when that block is current, else −1 (−1 for a padding token). **State-free:**
  `seq`, `write_unit`, `write_off` and `blocks` depend only on the arguments, never on `state` (only `units` reads it,
  and nothing is written to it).
- `qsa_cache@1.seed(state, layer, staging [S, unit_bytes] uint8, stable [R, MB] int32, seq [n] int32, written [n]
  int32, staged [n] int32, prompt [n] bool) -> None`: a staged step, after its attention. Row i (`seq[i]`, distinct;
  −1 skipped) holds its blocks [0, staged[i]) in staging at `stable[row, block]` and wrote blocks [written[i],
  staged[i]) this step. (1) **Refresh**: every written block that is current is stamped and copied out of staging into
  its slot (no claim); f such blocks. (2) The **walk**: the prompt rows' (`prompt[i]`) blocks [0, staged[i]) not
  refreshed, rows in order, each row's newest first; its **window** is its first max(0, C − G − f) blocks (so the
  call's stamps stay within C − G). Stamps first (the window's current blocks and epoch misses), then claims, in walk
  order, every window block not current, copying its staging unit.
- `qsa_cache@1.stage(state, layer, staging, seq [N] int32, blocks [N] int32, dst [N] int32) -> None`: before a staged
  step's forward, `staging[dst[i]]` = the (seq[i], blocks[i]) block's bytes: its slot's when current (stamped), else
  the host unit's; entries with −1 skipped; no claims. The `dst` distinct.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

INDEX, SELECT, ATTEND = "qsa_index@1", "qsa_select@2", "qsa_attend@1"
INDEX3 = "qsa_index@3"             # with `raw_table` and the mirror (streamed QSA; v1-arena-tables D4)
DSA_INDEX, MLA_ATTEND = "dsa_index@1", "mla_attend@1"
CACHE = "qsa_cache@1"


class StepMeta(NamedTuple):
    """`qsa_cache@1.step_meta`'s outputs (above): `blocks` and `units` None when not wanted."""

    seq: torch.Tensor
    write_unit: torch.Tensor
    write_off: torch.Tensor
    blocks: torch.Tensor | None = None
    units: torch.Tensor | None = None


class CacheState(NamedTuple):
    """`qsa_cache@1`'s tensors for one page group (above)."""

    maps: torch.Tensor
    tags: torch.Tensor
    stamps: torch.Tensor
    clock: torch.Tensor
    cache: torch.Tensor
    host: torch.Tensor
    table: torch.Tensor
    epoch: torch.Tensor


def cache_state(cache: torch.Tensor, host: torch.Tensor, table: torch.Tensor, epoch: torch.Tensor) -> CacheState:
    """A group's state in its initial form (maps −1, tags empty, stamps, reference bits and clocks 0), on `cache`'s
    device: `cache` [L, C, unit_bytes], `host` [L, U, unit_bytes], `table` [R, MB], `epoch` [R]."""
    layers, capacity, _ = cache.shape
    i32 = dict(dtype=torch.int32, device=cache.device)
    tags = torch.zeros(layers, 3, capacity, **i32)
    tags[:, 0] = -1
    return CacheState(torch.full((layers, *table.shape), -1, **i32), tags, torch.zeros(layers, 2, capacity, **i32),
                      torch.zeros(layers, 2, **i32), cache, host, table, epoch)


def width(budget: int, ratio: int) -> int:
    """`qsa_select@1`'s output width: the selected complete blocks and the open one."""
    return budget // ratio + 1


def dense_limit(budget: int, ratio: int) -> int:
    """The longest sequence whose every query selects all its blocks (2,051 for Flash-Next): D6's dense rule."""
    return budget + ratio - 1
