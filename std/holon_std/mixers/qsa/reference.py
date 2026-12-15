"""Oracles of the QSA ops (`kernels.py`): HF's indexer and sparse attention (transformers 5.19.0,
`models/qwen4_exp/modeling_qwen4_exp.py:665-893`) on paged state, written out per token in float32 (float64 sums for
the scores), with D2's tie rule."""
from __future__ import annotations

import math

import torch


def cos_sin(max_positions: int, rotary_dim: int, theta: float) -> torch.Tensor:
    """`rope@1`'s table: per position, cos(p·θ_i) for i < rotary_dim / 2, then sin(p·θ_i),
    θ_i = theta^(−2i/rotary_dim)."""
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    angles = torch.arange(max_positions, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def rope(x: torch.Tensor, position: int, table: torch.Tensor) -> torch.Tensor:
    """x [..., D] f32 with its first `rotary_dim` dims rotated (neox) at `position`."""
    half = table.shape[1] // 2
    cos, sin = table[position, :half].to(x.device), table[position, half:].to(x.device)
    a, b = x[..., :half], x[..., half:2 * half]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 2 * half:]), dim=-1)


def stable_topk(x: torch.Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
    """D2's tie rule: a stable sort, so equal scores keep their order (the lower block first). `torch.topk`'s
    signature, so the judge's scoped wrapper of HF's indexer (`holon_judge.qwen4exp.wrap_indexers`) uses it too."""
    values, indices = torch.sort(x, dim=dim, descending=largest, stable=True)
    return torch.return_types.topk((values.narrow(dim, 0, k), indices.narrow(dim, 0, k)))


def _where(table: torch.Tensor, seq: int, position: int, page: int) -> tuple[int, int]:
    return int(table[seq, position // page]), position % page


def qsa_index(k: torch.Tensor, raw: torch.Tensor, pooled: torch.Tensor, table: torch.Tensor, seq: torch.Tensor,
              positions: torch.Tensor, weight: torch.Tensor, cos_sin: torch.Tensor, ratio: int, eps: float,
              raw_table: torch.Tensor | None = None, mirror: torch.Tensor | None = None,
              mirror_table: torch.Tensor | None = None) -> None:
    """`qsa_index@3` (`@2`: no mirror; `@1`: `raw_table` None too, the raw keys through `table`)."""
    page, raw_table = raw.shape[1], table if raw_table is None else raw_table
    for t in range(len(k)):
        if seq[t] >= 0:
            unit, off = _where(raw_table, int(seq[t]), int(positions[t]), page)
            raw[unit, off] = k[t]
    for t in range(len(k)):
        p = int(positions[t])
        if seq[t] < 0 or p % ratio != ratio - 1:
            continue
        start = p - ratio + 1
        keys = torch.stack([raw[_where(raw_table, int(seq[t]), start + i, page)] for i in range(ratio)])
        x = keys.float().mean(0).to(raw.dtype).float()
        x = x * torch.rsqrt(x.pow(2).mean() + eps) * (1.0 + weight.float())
        unit, off = _where(table, int(seq[t]), start, pooled.shape[1] * ratio)
        pooled[unit, off // ratio] = rope(x, start, cos_sin)
        if mirror is not None and int(seq[t]) < len(mirror_table) and (
                at := _where(mirror_table, int(seq[t]), start, pooled.shape[1] * ratio)[0]) >= 0:
            mirror[at, off // ratio] = pooled[unit, off // ratio]


def qsa_select(q: torch.Tensor, pooled: torch.Tensor, table: torch.Tensor, seq: torch.Tensor, positions: torch.Tensor,
               ratio: int, budget: int, w: torch.Tensor | None = None) -> torch.Tensor:
    """`qsa_select@2`: a query with n ≤ budget / ratio selects its n blocks without reading `table` or `pooled`."""
    page = pooled.shape[1] * ratio
    top = budget // ratio
    out = torch.full((len(q), top + 1), -1, dtype=torch.int32)
    for t in range(len(q)):
        if seq[t] < 0:
            continue
        p = int(positions[t])
        n = (p + 1) // ratio
        if 0 < n <= top:
            out[t, :n] = torch.arange(n, dtype=torch.int32)
        elif n:
            first = torch.arange(n) * ratio                          # each block's first position
            keys = pooled[table[int(seq[t]), first // page].long(), (first % page) // ratio].double()
            heads = (keys @ q[t].double().T).relu()                  # [n, Hi]
            heads = heads if w is None else heads * w[t].double()
            scores = heads.sum(-1) / math.sqrt(q.shape[-1])
            scores = scores.float()                                  # the contract's float32 scores
            chosen = stable_topk(scores, min(top, n)).indices.sort().values
            out[t, :len(chosen)] = chosen.int()
        if (p + 1) % ratio:
            out[t, min(top, n)] = n
    return out


def dsa_index(k: torch.Tensor, gate: torch.Tensor, raw: torch.Tensor, gates: torch.Tensor, pooled: torch.Tensor,
              ape: torch.Tensor, table: torch.Tensor, seq: torch.Tensor, positions: torch.Tensor, ratio: int) -> None:
    """HF's pooling (`get_pooled_states`, transformers 5.19.0 `models/glm5_next/modeling_glm5_next.py:977-1033`) on
    paged state: per complete block, the gate-and-APE softmax over its tokens per channel, the keys' weighted sum,
    f32."""
    page = raw.shape[1]
    for t in range(len(k)):
        if seq[t] >= 0:
            unit, off = _where(table, int(seq[t]), int(positions[t]), page)
            raw[unit, off], gates[unit, off] = k[t], gate[t]
    for t in range(len(k)):
        p = int(positions[t])
        if seq[t] < 0 or p % ratio != ratio - 1:
            continue
        start = p - ratio + 1
        at = [_where(table, int(seq[t]), start + i, page) for i in range(ratio)]
        keys = torch.stack([raw[u, o] for u, o in at]).float()
        logits = torch.stack([gates[u, o] for u, o in at]).float() + ape.float()
        unit, off = at[0]
        pooled[unit, off // ratio] = (logits.softmax(dim=0) * keys).sum(0)


def mla_attend(q: torch.Tensor, kv: torch.Tensor, blocks: torch.Tensor, table: torch.Tensor, seq: torch.Tensor,
               positions: torch.Tensor, ratio: int, scale: float) -> torch.Tensor:
    """Absorbed MQA over the latent: per query softmax(scale · q cᵀ) c over its selected blocks' tokens, f32."""
    page = kv.shape[1]
    out = torch.zeros_like(q)
    for t in range(len(q)):
        if seq[t] < 0:
            continue
        p = int(positions[t])
        tokens = torch.tensor([ratio * int(b) + i for b in blocks[t] if b >= 0 for i in range(ratio)
                               if ratio * int(b) + i <= p])
        c = kv[table[int(seq[t]), tokens // page].long(), tokens % page].float()          # [n, Dc]
        scores = (q[t].float() @ c.T) * scale                                             # [H, n]
        out[t] = (scores.softmax(-1) @ c).to(q.dtype)
    return out


def all_blocks(positions: torch.Tensor, ratio: int, width: int) -> torch.Tensor:
    """`qsa_select@1`'s output where a query selects every block it sees (D5: the dense path is the sparse kernel over
    every pool): its n complete blocks ascending, the open one, then −1 (n < width by the dense rule)."""
    n = (positions + 1) // ratio
    j = torch.arange(width, device=positions.device)
    opened = (positions + 1) % ratio != 0
    out = torch.where(j[None] < n[:, None], j[None], -1)
    return torch.where((j[None] == n[:, None]) & opened[:, None], n[:, None], out).int()


def _kv(kv) -> torch.Tensor:
    """The cache in float32, read through its format (gqa's layouts: model dtype, fp8, or q8_0's pair of int8 values
    and an fp16 scale per 32)."""
    if isinstance(kv, tuple):
        values, scales = kv
        return (values.float().unflatten(-1, (-1, 32)) * scales.float()[..., None]).flatten(-2)
    return kv.float()


def qsa_attend(q: torch.Tensor, kv, blocks: torch.Tensor, table: torch.Tensor, seq: torch.Tensor,
               positions: torch.Tensor, gate: torch.Tensor | None, ratio: int) -> torch.Tensor:
    cache = _kv(kv)                                                  # [units, 2, Hkv, page, D]
    page, rep = cache.shape[3], q.shape[1] // cache.shape[2]
    out = torch.zeros_like(q)
    for t in range(len(q)):
        if seq[t] < 0:
            continue
        p = int(positions[t])
        tokens = torch.tensor([ratio * int(b) + i for b in blocks[t] if b >= 0 for i in range(ratio)
                               if ratio * int(b) + i <= p])
        units, offsets = table[int(seq[t]), tokens // page].long(), tokens % page
        k = cache[units, 0, :, offsets].repeat_interleave(rep, dim=1)                # [n, Hq, D]
        v = cache[units, 1, :, offsets].repeat_interleave(rep, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[t].float(), k) / math.sqrt(q.shape[-1])
        o = torch.einsum("hn,nhd->hd", scores.softmax(-1), v)
        out[t] = (o if gate is None else o * torch.sigmoid(gate[t].float())).to(q.dtype)   # padding rows stay 0
    return out


class QsaCache:
    """`qsa_cache@1`'s oracle (`kernels.py`, docs/dev/v1-long-context.md D5): one claim at a time, in each method's
    order. It runs on CPU tensors in place (any other device: through a CPU copy written back). `counts`: claims that
    took a victim, victims that held a block (evictions), epoch misses re-claimed in place, and units copied."""

    def __init__(self, ctx=None, *, layers: int, capacity: int, unit_bytes: int, ratio: int, reserve: int) -> None:
        if unit_bytes % 16 or capacity <= reserve:
            raise ValueError(f"qsa_cache@1: unit_bytes {unit_bytes} (a multiple of 16), capacity {capacity} > "
                             f"reserve {reserve}")
        self.layers, self.c, self.ratio, self.reserve = layers, capacity, ratio, reserve
        self.counts = dict(victims=0, evictions=0, rereads=0, copies=0)

    # -- the methods
    def prepare(self, state, seq, positions, units, ahead: int = 0) -> None:
        with _cpu(state, seq, positions, units) as (st, seq, positions, units):
            seq, positions = seq.tolist(), positions.tolist()
            mb = st.maps.shape[2]
            covered = []                                       # (row, block, claimable), in the covered order
            for t, (r, p) in enumerate(zip(seq, positions, strict=True)):
                if r < 0:
                    continue
                covered.append((r, p // self.ratio, p % self.ratio == 0))
                if t == len(seq) - 1 or seq[t + 1] != r:       # the row's last token
                    end = min((p + ahead) // self.ratio + 1, mb)
                    covered += [(r, b, True) for b in range(p // self.ratio + 1, end)]
            for lay in range(self.layers):
                now = self._begin(st, lay)
                for r, b, claim in covered:
                    s, kind = self._find(st, lay, r, b)
                    if kind == CURRENT or kind == OWN and claim:
                        self._stamp(st, lay, s, now)
                for r, b, claim in covered:
                    if claim and self._find(st, lay, r, b)[1] != CURRENT:
                        self._claim(st, lay, r, b, now)
                for t, (r, p) in enumerate(zip(seq, positions, strict=True)):
                    s, kind = self._find(st, lay, r, p // self.ratio) if r >= 0 else (-1, None)
                    units[lay, t] = s if kind == CURRENT else -1
                st.clock[lay, 0] = now

    def resolve(self, state, layer: int, blocks, seq, dense=None) -> None:
        with _cpu(state, blocks, seq, dense) as (st, blocks, seq, dense):
            rows = zip(seq.tolist(), blocks.tolist(), strict=True)
            entries = [(r, b) for r, row in rows if r >= 0 for b in row if b >= 0]
            now = self._begin(st, layer)
            self._stamp_first(st, layer, entries, now)
            for r, b in entries:
                if self._find(st, layer, r, b)[1] != CURRENT:
                    self._claim(st, layer, r, b, now, st.host[layer, int(st.table[r, b])])
            st.clock[layer, 0] = now
            if dense is not None:
                width = blocks.shape[1]
                for r in {r for r in seq.tolist() if r >= 0}:
                    dense[r, :width] = st.maps[layer, r, :width]

    def step_meta(self, state, slots, query_start, positions, write_index, page: int, out) -> None:
        t = torch.arange(len(positions), device=query_start.device, dtype=query_start.dtype)
        r = torch.searchsorted(query_start, t, right=True) - 1            # the last row starting at or before t
        seq = torch.where(r < len(slots), slots[r.clamp(max=len(slots) - 1)], -1).to(torch.int32)
        out.seq.copy_(seq)
        unit = torch.div(write_index, page, rounding_mode="floor")
        out.write_unit.copy_(unit)
        out.write_off.copy_(write_index - unit * page)
        if out.blocks is not None:
            out.blocks.copy_(all_blocks(positions, self.ratio, out.blocks.shape[1]))
        if out.units is not None:                  # each token's block's slot where its map entry is current
            row, block = seq.long(), positions // self.ratio
            slot = state.maps[:, row.clamp(min=0), block]                                 # [L, T]
            s = slot.clamp(min=0).long()
            tag = lambda i: state.tags[:, i].gather(1, s)                                 # noqa: E731
            ok = (slot >= 0) & (row >= 0) & (tag(0) == row) & (tag(1) == block) & (tag(2) == state.epoch[row.clamp(
                min=0)])
            out.units.copy_(torch.where(ok, slot, -1))

    def seed(self, state, layer: int, staging, stable, seq, written, staged, prompt) -> None:
        with _cpu(state, staging, stable, seq, written, staged, prompt) as (st, staging, stable, *rows):
            now = self._begin(st, layer)
            rows = [row for row in zip(*(x.tolist() for x in rows), strict=True) if row[0] >= 0]
            fresh = set()                                      # the refreshed blocks
            for r, w, n, _ in rows:
                for b in range(w, n):
                    s, kind = self._find(st, layer, r, b)
                    if kind == CURRENT:
                        self._stamp(st, layer, s, now)
                        self._copy(st.cache[layer, s], staging[int(stable[r, b])])
                        fresh.add((r, b))
            budget = max(0, self.c - self.reserve - len(fresh))
            walk = [(r, b) for r, _, n, p in rows if p for b in range(n - 1, -1, -1) if (r, b) not in fresh]
            window = walk[:budget]
            self._stamp_first(st, layer, window, now)
            for r, b in window:
                if self._find(st, layer, r, b)[1] != CURRENT:
                    self._claim(st, layer, r, b, now, staging[int(stable[r, b])])
            st.clock[layer, 0] = now

    def stage(self, state, layer: int, staging, seq, blocks, dst) -> None:
        with _cpu(state, staging, seq, blocks, dst) as (st, staging, seq, blocks, dst):
            now = self._begin(st, layer)
            for r, b, d in zip(seq.tolist(), blocks.tolist(), dst.tolist(), strict=True):
                if r < 0 or b < 0:
                    continue
                s, kind = self._find(st, layer, r, b)
                if kind == CURRENT:
                    self._stamp(st, layer, s, now)
                    self._copy(staging[d], st.cache[layer, s])
                else:
                    self._copy(staging[d], st.host[layer, int(st.table[r, b])])
            st.clock[layer, 0] = now

    # -- the rules
    @staticmethod
    def _begin(st, layer: int) -> int:
        return (int(st.clock[layer, 0]) + 1 + 2 ** 31) % 2 ** 32 - 2 ** 31         # int32, wrapping

    @staticmethod
    def _find(st, layer: int, r: int, b: int) -> tuple[int, str | None]:
        """(the slot `maps` names, CURRENT / OWN (an epoch miss) / None (fresh))."""
        s = int(st.maps[layer, r, b])
        if s < 0 or int(st.tags[layer, 0, s]) != r or int(st.tags[layer, 1, s]) != b:
            return s, None
        return s, CURRENT if int(st.tags[layer, 2, s]) == int(st.epoch[r]) else OWN

    @staticmethod
    def _stamp(st, layer: int, s: int, now: int) -> None:
        st.stamps[layer, 0, s], st.stamps[layer, 1, s] = now, 1

    def _stamp_first(self, st, layer: int, blocks, now: int) -> None:
        for r, b in blocks:
            s, kind = self._find(st, layer, r, b)
            if kind is not None:
                self._stamp(st, layer, s, now)

    def _victim(self, st, layer: int, now: int) -> int:
        stamps, clock = st.stamps[layer], st.clock[layer]
        for _ in range(2 * self.c + 1):
            h = int(clock[1])
            clock[1] = (h + 1) % self.c
            if int(stamps[0, h]) == now:
                continue
            if int(stamps[1, h]):
                stamps[1, h] = 0
                continue
            return h
        raise RuntimeError("qsa_cache@1: no unstamped slot (a caller exceeded its cap)")

    def _claim(self, st, layer: int, r: int, b: int, now: int, src=None) -> None:
        s, kind = self._find(st, layer, r, b)
        if kind == OWN:
            self.counts["rereads"] += 1
        else:
            s = self._victim(st, layer, now)
            self.counts["victims"] += 1
            r0, b0 = int(st.tags[layer, 0, s]), int(st.tags[layer, 1, s])
            if r0 >= 0:
                self.counts["evictions"] += 1
                if int(st.maps[layer, r0, b0]) == s:                 # the conditional clear
                    st.maps[layer, r0, b0] = -1
            st.maps[layer, r, b] = s
        st.tags[layer, :, s] = (r, b, int(st.epoch[r]))
        self._stamp(st, layer, s, now)
        if src is not None:
            self._copy(st.cache[layer, s], src)

    def _copy(self, dst, src) -> None:
        dst[...] = src
        self.counts["copies"] += 1


CURRENT, OWN = "current", "own"


def check_map_invariant(state) -> None:
    """Raises AssertionError where `qsa_cache@1`'s map invariant fails: a map entry naming a slot not tagged with its
    (row, block), or a (row, block) with two tagged slots."""
    maps, tags = state.maps.cpu(), state.tags.cpu()
    for lay in range(len(maps)):
        rows, blocks = torch.nonzero(maps[lay] >= 0, as_tuple=True)
        slots = maps[lay, rows, blocks].long()
        wrong = (tags[lay, 0, slots] != rows) | (tags[lay, 1, slots] != blocks)
        if wrong.any():
            i = int(wrong.nonzero()[0, 0])
            raise AssertionError(f"qsa_cache@1, layer {lay}: map ({int(rows[i])}, {int(blocks[i])}) names slot "
                                 f"{int(slots[i])}, tagged {tags[lay, :2, slots[i]].tolist()}")
        tagged = tags[lay, 0] >= 0
        keys = tags[lay, 0, tagged].long() * maps.shape[2] + tags[lay, 1, tagged]
        if len(keys.unique()) != len(keys):
            raise AssertionError(f"qsa_cache@1, layer {lay}: a (row, block) with two tagged slots")


class _cpu:
    """The arguments as numpy views of CPU tensors for the body (fast scalar access), written back to their device
    after it (a CPU tensor is used in place)."""

    def __init__(self, state, *args) -> None:
        self.state, self.args = state, args

    def __enter__(self):
        self.moved = [(t, t.cpu()) for t in (*self.state, *self.args) if isinstance(t, torch.Tensor)]
        cpu = {id(t): c.numpy() for t, c in self.moved}
        st = type(self.state)(*(cpu[id(t)] for t in self.state))
        return (st, *(cpu.get(id(a), a) for a in self.args))

    def __exit__(self, *exc) -> None:
        for t, c in self.moved:
            if c is not t:
                t.copy_(c)
