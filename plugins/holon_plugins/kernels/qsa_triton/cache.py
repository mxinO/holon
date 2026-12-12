"""`qsa_cache@1` in Triton (std.mixers.qsa's contract, docs/dev/v1-long-context.md D5, D6): streamed QSA's block
cache. Every launch is fixed-shape (its grid follows its arguments' shapes) and graph-safe: the call counter, the counts
and the lists live on the device; a single-CTA pass keeps (row, block) order where the contract needs it.

- `prepare`: one launch, a CTA a layer, the call's tokens a tile at a time: stamps first, then the claims in the covered
  order (a tile's fresh blocks bid for their map entry, the lowest lane owning it, so a (row, block) that graph padding
  rows repeat is claimed once), then each token's mirror unit.
- `resolve`: two launches (S5b, S5c). The check: one thread an entry, entries past the call's count masked; a hit is
  stamped; an epoch miss stamps its slot and the first entry to move the slot's epoch (a compare-and-swap) lists its
  re-read; a fresh entry bids for its map entry (the lowest entry owns it) and lists itself. Each CTA then arrives on a
  device counter; the last to arrive orders the owners ((row, column) order: a sort of the listed few, else a scan of
  every entry), takes their victims, claims, and — when the call copies at most 8 units — copies them itself. The copy
  launch, a fixed grid over the device count, then has nothing to do (S5c: ≈ 1 µs saved). With `dense`, the last CTA
  then copies the call's rows of the map into the dense table (D15: no launch of its own).
- `step_meta`: one launch, a token a lane (each token's row by a binary search over `query_start`); `blocks` a row of
  1,024 lanes a token, `units` every layer's map lookup.
- `seed`: a single-CTA pass (refresh, then the walk's window: stamps first, claims) listing its copies, then a copy
  launch from staging.
- `stage`: one launch, each program copying its share of the list from the slot or the host unit; the last program to
  arrive advances the counter.

The victim scan (`_scan`) is CTA-parallel: a window of 1,024 slots from the hand at a time, a ballot of the slots
neither stamped by this call nor referenced and a prefix sum over it; set reference bits are cleared up to the last
slot taken, so the result is the one-slot-at-a-time CLOCK of the contract. At most two sweeps (16 windows at C =
8,192); a scan that finds too few counts an error (`errors`; the callers' caps make it unreachable).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BID = tl.constexpr(1 << 30)      # a fresh entry's bid in its map entry: its index − BID (≤ −2: never a slot or −1)
NOT = tl.constexpr(-2)           # a masked compare-and-swap's compare value, against the zero word `work[3]`
BIG = tl.constexpr(2147483647)
CHECK_BLOCK = 256                # entries a check CTA (S5b)
LISTED = 1024                    # a check's fresh entries listed (sorted in a tile of 64, 256 or 1,024; more: scanned)
WINDOW = 1024                    # the victim scan's window (D5)
FOLD = tl.constexpr(8)           # a resolve copying at most this many units copies them in its last CTA (D5, S5c)
TILE = 1024                      # a single-CTA pass's lanes (prepare, seed)
PIECE = 512                      # int32 words a copy work item
COPY_PROGRAMS = 128              # resolve's copy launch (S5b, S5d: 128 × 4 warps)
BULK_PROGRAMS = 512              # seed's and stage's copies
META_TOKENS = 128                # step_meta's tokens a CTA
META_BLOCKS = 1024               # its lanes a token's `blocks` row (W ≤ 1,024)


@triton.jit
def _find(maps, tags, epoch, r, b, ok, MB, C: tl.constexpr, VOLATILE: tl.constexpr):
    """For (r, b): the slot its map entry names (−1: none), whether that slot's tag holds (r, b) (`own`) and at r's
    epoch now (`cur`), the tag's epoch and r's (`r` broadcast to `b`'s shape)."""
    r = b * 0 + r
    s = tl.load(maps + r.to(tl.int64) * MB + b, mask=ok, other=-1, volatile=VOLATILE)
    m = ok & (s >= 0)
    tr = tl.load(tags + s, mask=m, other=-1, volatile=VOLATILE)
    tb = tl.load(tags + C + s, mask=m, other=-1, volatile=VOLATILE)
    te = tl.load(tags + 2 * C + s, mask=m, other=0, volatile=VOLATILE)
    want = tl.load(epoch + r, mask=ok, other=0)
    own = m & (tr == r) & (tb == b)
    return s, own, own & (te == want), te, want


@triton.jit
def _stamp(stamps, s, now, m, C: tl.constexpr):
    tl.store(stamps + s, now, mask=m)
    tl.store(stamps + C + s, 1, mask=m)


@triton.jit
def _scan(stamps, clock, victims, need, now, C: tl.constexpr, SPAN: tl.constexpr, WIN: tl.constexpr):
    """`need` CLOCK victims into victims[0, need), in the hand's order; the hand left after the last; how many found."""
    jj = tl.arange(0, WIN)
    lane = jj < SPAN
    hand = tl.load(clock + 1, volatile=True)
    got = need * 0
    rounds = need * 0
    while (got < need) & (rounds < 2 * ((C + SPAN - 1) // SPAN) + 1):
        c = hand + jj
        c = tl.where(c >= C, c - C, c)
        st = tl.load(stamps + c, mask=lane, other=now, volatile=True)        # (lanes past C look stamped)
        rf = tl.load(stamps + C + c, mask=lane, other=0, volatile=True)
        free = st != now
        cand = free & (rf == 0)
        k = cand.to(tl.int32)
        rank = tl.cumsum(k, 0) - k
        take = cand & (rank < need - got)
        tl.store(victims + got + rank, c, mask=take)
        tl.store(stamps + c, now, mask=take)
        n = tl.sum(take.to(tl.int32), 0)
        cut = tl.where(got + n == need, tl.max(tl.where(take, jj, -1), 0) + 1, SPAN)
        tl.store(stamps + C + c, 0, mask=(jj < cut) & free & (rf != 0))       # the bits the hand passed
        hand = (hand + cut) % C
        got += n
        rounds += 1
        tl.debug_barrier()
    tl.store(clock + 1, hand)
    return got


@triton.jit
def _claim(maps, tags, stamps, epoch, r, b, s, victim, do, now, MB, C: tl.constexpr):
    """Claims (r, b) into slot s for the lanes `do`; a `victim` lane's slot first loses its old entry when that entry
    still names it (the conditional clear). One CTA claims at a time and the victims are distinct, so no other thread
    writes an old entry between its read and its clear."""
    r = s * 0 + r
    r0 = tl.load(tags + s, mask=victim, other=-1, volatile=True)
    old = maps + r0.to(tl.int64) * MB + tl.load(tags + C + s, mask=victim, other=0, volatile=True)
    clear = victim & (r0 >= 0)
    tl.store(old, -1, mask=clear & (tl.load(old, mask=clear, other=-1, volatile=True) == s))
    tl.debug_barrier()
    tl.store(maps + r.to(tl.int64) * MB + b, s, mask=do)
    tl.store(tags + s, r, mask=do)
    tl.store(tags + C + s, b, mask=do)
    tl.store(tags + 2 * C + s, tl.load(epoch + r, mask=do, other=0), mask=do)
    _stamp(stamps, s, now, do, C)


@triton.jit
def _entry(blocks, seq, x, ok, stride_b, W: tl.constexpr):
    t = x // W
    r = tl.load(seq + t, mask=ok, other=-1)
    b = tl.load(blocks + t * stride_b + x % W, mask=ok, other=-1)
    return r, b, ok & (r >= 0) & (b >= 0)


@triton.jit
def _copy_few(src, dst, copies, n, CAP: tl.constexpr, GRAN: tl.constexpr, HEAD: tl.constexpr, TAIL: tl.constexpr):
    """Up to 8 listed units, every load in flight before the first store."""
    r8 = tl.arange(0, 8)
    rok = r8 < n
    us = tl.load(copies + r8, mask=rok, other=0, volatile=True).to(tl.int64)
    ud = tl.load(copies + CAP + r8, mask=rok, other=0, volatile=True).to(tl.int64)
    ch = tl.arange(0, HEAD)[None, :]
    mh = rok[:, None] & (ch < GRAN)
    a = tl.load(src + us[:, None] * GRAN + ch, mask=mh)
    if TAIL > 0:
        ct = HEAD + tl.arange(0, TAIL)[None, :]
        mt = rok[:, None] & (ct < GRAN)
        tl.store(dst + ud[:, None] * GRAN + ct, tl.load(src + us[:, None] * GRAN + ct, mask=mt), mask=mt)
    tl.store(dst + ud[:, None] * GRAN + ch, a, mask=mh)


@triton.jit
def _sorted(blocks, seq, maps, listed, order, total, stride_b, MB, W: tl.constexpr, N: tl.constexpr):
    """The listed entries that own their bid (their map entry holds it), ascending into `order`; how many."""
    j = tl.arange(0, N)
    e = tl.load(listed + j, mask=j < total, other=0, volatile=True)
    er, eb, eok = _entry(blocks, seq, e, j < total, stride_b, W)
    mine = eok & (tl.load(maps + er.to(tl.int64) * MB + eb, mask=eok, other=0, volatile=True) == e - BID)
    e = tl.sort(tl.where(mine, e, BIG))
    kept = e != BIG
    tl.store(order + j, e, mask=kept)
    return tl.sum(kept.to(tl.int32), 0)


@triton.jit(do_not_specialize=["n_entries", "NCTA"])
def _check(blocks, seq, maps, tags, stamps, clock, epoch, table, host, cache, work, listed, order, victims, copies,
           n_copy, errors, dense, n_entries, stride_b, stride_t, stride_d, MB, NCTA, W: tl.constexpr, C: tl.constexpr,
           CAP: tl.constexpr, BLOCK: tl.constexpr, LIST: tl.constexpr, SPAN: tl.constexpr, WIN: tl.constexpr,
           GRAN: tl.constexpr, HEAD: tl.constexpr, TAIL: tl.constexpr, FEW: tl.constexpr, DENSE: tl.constexpr,
           BW: tl.constexpr):
    """`resolve`'s first launch (module docstring)."""
    now = tl.load(clock) + 1
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r, b, ok = _entry(blocks, seq, x, x < n_entries, stride_b, W)
    s, own, cur, te, want = _find(maps, tags, epoch, r, b, ok, MB, C, False)
    _stamp(stamps, s, now, own, C)
    miss = own & ~cur                                  # an epoch miss: re-read into its slot, by one entry
    if tl.sum(miss.to(tl.int32), 0) > 0:
        prev = tl.atomic_cas(tl.where(miss, tags + 2 * C + s, work + 3), tl.where(miss, te, NOT),
                             tl.where(miss, want, 0))
        won = miss & (prev == te)
        k = won.to(tl.int32)
        at = tl.atomic_add(work + 2, tl.sum(k, 0)) + tl.cumsum(k, 0) - k
        tl.store(copies + at, tl.load(table + r.to(tl.int64) * stride_t + b, mask=won, other=0), mask=won)
        tl.store(copies + CAP + at, s, mask=won)
    fresh = ok & ~own
    k = fresh.to(tl.int32)
    n = tl.sum(k, 0)
    if n > 0:
        tl.atomic_min(maps + r.to(tl.int64) * MB + b, x - BID, mask=fresh)
        at = tl.atomic_add(work + 1, n) + tl.cumsum(k, 0) - k
        tl.store(listed + at, x, mask=fresh & (at < LIST))
    tl.debug_barrier()
    if tl.atomic_add(work, 1) == NCTA - 1:            # the last CTA: every check, stamp and bid is done
        total = tl.load(work + 1, volatile=True)
        rereads = tl.load(work + 2, volatile=True)
        tl.store(work, 0)
        tl.store(work + 1, 0)
        tl.store(work + 2, 0)
        u = total * 0
        if total > 0:
            if total <= LIST // 16:                  # the listed owners, sorted into (row, column) order
                u = _sorted(blocks, seq, maps, listed, order, total, stride_b, MB, W, LIST // 16)
            elif total <= LIST // 4:
                u = _sorted(blocks, seq, maps, listed, order, total, stride_b, MB, W, LIST // 4)
            elif total <= LIST:
                u = _sorted(blocks, seq, maps, listed, order, total, stride_b, MB, W, LIST)
            else:                                      # many: every entry, in order
                for e0 in range(0, n_entries, BLOCK):
                    e = e0 + tl.arange(0, BLOCK)
                    er, eb, eok = _entry(blocks, seq, e, e < n_entries, stride_b, W)
                    mine = eok & (tl.load(maps + er.to(tl.int64) * MB + eb, mask=eok, other=0,
                                          volatile=True) == e - BID)
                    k = mine.to(tl.int32)
                    tl.store(order + u + tl.cumsum(k, 0) - k, e, mask=mine)
                    u += tl.sum(k, 0)
            tl.debug_barrier()
            got = _scan(stamps, clock, victims, u, now, C, SPAN, WIN)
            tl.debug_barrier()
            for i0 in range(0, u, BLOCK):              # victim i to owner i
                i = i0 + tl.arange(0, BLOCK)
                e = tl.load(order + i, mask=i < u, other=0, volatile=True)
                er, eb, eok = _entry(blocks, seq, e, i < u, stride_b, W)
                good = eok & (i < got)
                v = tl.load(victims + i, mask=good, other=0, volatile=True)
                _claim(maps, tags, stamps, epoch, er, eb, v, good, good, now, MB, C)
                tl.store(maps + er.to(tl.int64) * MB + eb, -1, mask=eok & ~good)     # no victim: the bid withdrawn
                at = rereads + i
                tl.store(copies + at, tl.load(table + er.to(tl.int64) * stride_t + eb, mask=good, other=0), mask=good)
                tl.store(copies + CAP + at, v, mask=good)
            if got < u:
                tl.atomic_add(errors, u - got)
            u = got
        if DENSE:                                      # the step's rows of the map into the dense table, every call
            tl.debug_barrier()                         # (after the claims and withdrawn bids): a row at its first token
            j = tl.arange(0, BW)
            jm = (j < W) & (j < MB)
            prev = n_entries * 0 - 1
            for t in range(0, n_entries // W):
                rt = tl.load(seq + t)
                if (rt >= 0) & (rt != prev):
                    row = rt.to(tl.int64)
                    tl.store(dense + row * stride_d + j, tl.load(maps + row * MB + j, mask=jm, volatile=True), mask=jm)
                prev = rt
        n = rereads + u
        if FEW:
            if (n > 0) & (n <= FOLD):
                tl.debug_barrier()
                _copy_few(host, cache, copies, n, CAP, GRAN, HEAD, TAIL)
                n = n * 0
        tl.store(n_copy, n)
        tl.store(clock, now)


@triton.jit
def _copy(src, dst, copies, n_copy, CAP: tl.constexpr, GRAN: tl.constexpr, PIECE_: tl.constexpr,
          NPROG: tl.constexpr):
    """The listed units `src[copies[0, i]]` → `dst[copies[1, i]]`, i < n_copy, over a fixed grid."""
    per: tl.constexpr = (GRAN + PIECE_ - 1) // PIECE_
    col = tl.arange(0, PIECE_)
    n = tl.load(n_copy)
    for w in range(tl.program_id(0), n * per, NPROG):
        g = w // per
        c = (w % per) * PIECE_ + col
        m = c < GRAN
        s = tl.load(copies + g).to(tl.int64)
        d = tl.load(copies + CAP + g).to(tl.int64)
        tl.store(dst + d * GRAN + c, tl.load(src + s * GRAN + c, mask=m), mask=m)


@triton.jit
def _covered(seq, pos, t, j, T, ahead, MB, RATIO: tl.constexpr):
    """Lane (t, j) of `prepare`'s covered order: j = 0 token t's block, j ≥ 1 the j-th block after it when t is its
    row's last token and that block starts within `ahead` positions: (row, block, claimable, valid)."""
    inb = t < T
    r = tl.load(seq + t, mask=inb, other=-1)
    p = tl.load(pos + t, mask=inb, other=0)
    last = tl.load(seq + t + 1, mask=inb & (t + 1 < T), other=-1) != r
    b = p // RATIO + j
    ok = inb & (r >= 0) & (b < MB) & ((j == 0) | (last & (b <= (p + ahead) // RATIO)))
    return r, b.to(tl.int32), ok & ((j > 0) | (p % RATIO == 0)), ok


@triton.jit(do_not_specialize=["T", "ahead", "SH", "S_MAP"])
def _prepare(seq, pos, units, maps, tags, stamps, clock, epoch, victims, errors, T, ahead, SH, stride_u, S_MAP, MB,
             C: tl.constexpr, RATIO: tl.constexpr, LANES: tl.constexpr, SPAN: tl.constexpr, WIN: tl.constexpr):
    """`prepare`, one CTA a layer (module docstring): 2^SH lanes a token (its block and the `ahead` ones), LANES 16 or
    1,024 (a variant a size class, not a step's T: none compiles while serving)."""
    lay = tl.program_id(0).to(tl.int64)
    maps += lay * S_MAP
    tags += lay * 3 * C
    stamps += lay * 2 * C
    clock += lay * 2
    victims += lay * LANES
    units += lay * stride_u
    now = tl.load(clock) + 1
    TOK = LANES >> SH
    i = tl.arange(0, LANES)
    ti, tj = i >> SH, i & ((1 << SH) - 1)
    for t0 in range(0, T, TOK):                        # stamps first
        r, b, claim, ok = _covered(seq, pos, t0 + ti, tj, T, ahead, MB, RATIO)
        s, own, cur, _, _ = _find(maps, tags, epoch, r, b, ok, MB, C, True)
        _stamp(stamps, s, now, cur | (own & claim), C)
    tl.debug_barrier()
    for t0 in range(0, T, TOK):                        # the claims, in the covered order
        r, b, claim, ok = _covered(seq, pos, t0 + ti, tj, T, ahead, MB, RATIO)
        s, own, cur, _, _ = _find(maps, tags, epoch, r, b, ok, MB, C, True)
        want = claim & ~cur
        if tl.sum(want.to(tl.int32), 0) > 0:
            fresh = want & ~own
            x = (t0 << SH) + i
            key = maps + r.to(tl.int64) * MB + b
            tl.atomic_min(key, x - BID, mask=fresh)
            tl.debug_barrier()
            mine = fresh & (tl.load(key, mask=fresh, other=0, volatile=True) == x - BID)
            k = mine.to(tl.int32)
            rank = tl.cumsum(k, 0) - k
            need = tl.sum(k, 0)
            got = need * 0
            if need > 0:
                got = _scan(stamps, clock, victims, need, now, C, SPAN, WIN)
                tl.debug_barrier()
                if got < need:
                    tl.atomic_add(errors, need - got)
            good = mine & (rank < got)
            slot = tl.where(good, tl.load(victims + rank, mask=good, other=0, volatile=True), s)
            _claim(maps, tags, stamps, epoch, r, b, slot, good, good | (want & own), now, MB, C)
            tl.store(key, -1, mask=mine & ~good)
            tl.debug_barrier()
    for t0 in range(0, T, LANES):                      # the mirror units
        t = t0 + i
        r = tl.load(seq + t, mask=t < T, other=-1)
        b = (tl.load(pos + t, mask=t < T, other=0) // RATIO).to(tl.int32)
        s, own, cur, _, _ = _find(maps, tags, epoch, r, b, r >= 0, MB, C, True)
        tl.store(units + t, tl.where(cur, s, -1), mask=t < T)
    tl.store(clock, now)


@triton.jit(do_not_specialize=["T", "B", "TOP", "stride_b", "stride_u", "S_MAP", "MB"])
def _step_meta(slots, query_start, positions, write_index, seq, write_unit, write_off, blocks, units, maps, tags, epoch,
               T, B, TOP, page, stride_b, stride_u, S_MAP, MB, LAYERS: tl.constexpr, C: tl.constexpr,
               RATIO: tl.constexpr, W: tl.constexpr, BT: tl.constexpr, BW: tl.constexpr, BLOCKS: tl.constexpr,
               UNITS: tl.constexpr):
    """`step_meta` (module docstring): TOP the highest power of 2 ≤ B (0 when B is)."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    ok = t < T
    r = t * 0                                          # the last row starting at or before t (query_start[0] = 0)
    step = TOP
    while step > 0:
        c = r + step
        m = ok & (c <= B)
        r = tl.where(m & (tl.load(query_start + c, mask=m, other=0) <= t), c, r)
        step = step // 2
    row = tl.load(slots + r, mask=ok & (r < B), other=-1).to(tl.int32)
    tl.store(seq + t, row, mask=ok)
    wi = tl.load(write_index + t, mask=ok, other=0)
    q = wi // page
    q = tl.where((wi < 0) & (q * page != wi), q - 1, q)            # floor division (Triton's rounds toward zero)
    tl.store(write_unit + t, q, mask=ok)
    tl.store(write_off + t, wi - q * page, mask=ok)
    if UNITS:
        b = (tl.load(positions + t, mask=ok, other=0) // RATIO).to(tl.int32)
        for lay in range(LAYERS):
            s, _, cur, _, _ = _find(maps + lay * S_MAP, tags + lay * 3 * C, epoch, row, b, ok & (row >= 0), MB, C,
                                    False)
            tl.store(units + lay * stride_u + t, tl.where(cur, s, -1), mask=ok)
    if BLOCKS:
        j = tl.arange(0, BW)
        t0 = tl.program_id(0) * BT
        for i in range(0, tl.minimum(BT, T - t0)):
            ti = t0 + i
            p1 = tl.load(positions + ti) + 1
            n = p1 // RATIO
            v = tl.where(j < n, j, tl.where((j == n) & (p1 % RATIO != 0), n, -1))
            tl.store(blocks + ti.to(tl.int64) * stride_b + j, v.to(tl.int32), mask=j < W)


@triton.jit
def _walk(maps, tags, epoch, r, w, e, b0, lane, walked, budget, MB, C: tl.constexpr):
    """A tile of row r's walk (its blocks newest first, the refreshed ones left out): its blocks, slots and classes,
    which lanes are in the walk and which in its window."""
    b = e - 1 - b0 - lane
    s, own, cur, _, _ = _find(maps, tags, epoch, r, b, b >= 0, MB, C, True)
    walk = (b >= 0) & ~(cur & (b >= w))
    k = walk.to(tl.int32)
    return b, s, own, cur, walk, walk & (walked + tl.cumsum(k, 0) - k < budget)


@triton.jit(do_not_specialize=["n"])
def _seed(seq, written, staged, prompt, n, maps, tags, stamps, clock, epoch, stable, stride_s, copies, n_copy,
          victims, errors, budget0, MB, C: tl.constexpr, CAP: tl.constexpr, TILE_: tl.constexpr,
          SPAN: tl.constexpr, WIN: tl.constexpr):
    """`seed`'s single-CTA pass: the refresh, the window's stamps, its claims; the copies listed (staging unit,
    slot)."""
    now = tl.load(clock) + 1
    lane = tl.arange(0, TILE_)
    nc = n * 0
    for i in range(n):                                 # the refresh
        r = tl.load(seq + i)
        e = tl.load(staged + i)
        for b0 in range(tl.load(written + i), e, TILE_):
            b = b0 + lane
            s, own, cur, _, _ = _find(maps, tags, epoch, r, b, (b < e) & (r >= 0), MB, C, True)
            _stamp(stamps, s, now, cur, C)
            k = cur.to(tl.int32)
            at = nc + tl.cumsum(k, 0) - k
            tl.store(copies + at, tl.load(stable + r.to(tl.int64) * stride_s + b, mask=cur, other=0), mask=cur)
            tl.store(copies + CAP + at, s, mask=cur)
            nc += tl.sum(k, 0)
    tl.debug_barrier()
    budget = tl.maximum(budget0 - nc, 0)
    walked = nc * 0
    for i in range(n):                                 # stamps first: the window's current blocks and epoch misses
        r = tl.load(seq + i)
        w = tl.load(written + i)
        e = tl.load(staged + i)
        if (r >= 0) & (tl.load(prompt + i) != 0):
            for b0 in range(0, e, TILE_):
                if walked < budget:
                    _, s, own, _, walk, win = _walk(maps, tags, epoch, r, w, e, b0, lane, walked, budget, MB, C)
                    _stamp(stamps, s, now, own & win, C)
                    walked += tl.sum(walk.to(tl.int32), 0)
    tl.debug_barrier()
    walked = nc * 0
    for i in range(n):                                 # the claims, in walk order
        r = tl.load(seq + i)
        w = tl.load(written + i)
        e = tl.load(staged + i)
        if (r >= 0) & (tl.load(prompt + i) != 0):
            for b0 in range(0, e, TILE_):
                if walked < budget:
                    b, s, own, cur, walk, win = _walk(maps, tags, epoch, r, w, e, b0, lane, walked, budget, MB, C)
                    want = win & ~cur
                    fresh = want & ~own
                    k = fresh.to(tl.int32)
                    rank = tl.cumsum(k, 0) - k
                    need = tl.sum(k, 0)
                    got = need * 0
                    if need > 0:
                        got = _scan(stamps, clock, victims, need, now, C, SPAN, WIN)
                        tl.debug_barrier()
                        if got < need:
                            tl.atomic_add(errors, need - got)
                    good = fresh & (rank < got)
                    slot = tl.where(good, tl.load(victims + rank, mask=good, other=0, volatile=True), s)
                    do = good | (want & own)
                    _claim(maps, tags, stamps, epoch, r, b, slot, good, do, now, MB, C)
                    k = do.to(tl.int32)
                    at = nc + tl.cumsum(k, 0) - k
                    tl.store(copies + at, tl.load(stable + r.to(tl.int64) * stride_s + b, mask=do, other=0), mask=do)
                    tl.store(copies + CAP + at, slot, mask=do)
                    nc += tl.sum(k, 0)
                    walked += tl.sum(walk.to(tl.int32), 0)
                    tl.debug_barrier()
    tl.store(n_copy, nc)
    tl.store(clock, now)


@triton.jit(do_not_specialize=["N"])
def _stage(seq, blocks, dst, N, maps, tags, stamps, clock, epoch, table, stride_t, host, cache, staging, work, MB,
           C: tl.constexpr, GRAN: tl.constexpr, PIECE_: tl.constexpr, NPROG: tl.constexpr):
    """`stage`: each listed block's unit into staging, from its slot when current (stamped), else from the host."""
    now = tl.load(clock) + 1
    per: tl.constexpr = (GRAN + PIECE_ - 1) // PIECE_
    col = tl.arange(0, PIECE_)
    for w in range(tl.program_id(0), N * per, NPROG):
        g = w // per
        r = tl.load(seq + g)
        b = tl.load(blocks + g)
        ok = (r >= 0) & (b >= 0)
        s, _, cur, _, _ = _find(maps, tags, epoch, r, b, ok, MB, C, False)
        if ok:
            c = (w % per) * PIECE_ + col
            m = c < GRAN
            src = tl.where(cur, cache + s.to(tl.int64) * GRAN,
                           host + tl.load(table + r.to(tl.int64) * stride_t + b).to(tl.int64) * GRAN)
            tl.store(staging + tl.load(dst + g).to(tl.int64) * GRAN + c, tl.load(src + c, mask=m), mask=m)
            if cur & (w % per == 0):
                _stamp(stamps, s, now, cur, C)
    tl.debug_barrier()
    if tl.atomic_add(work, 1) == NPROG - 1:           # every program has read the counter: advance it
        tl.store(work, 0)
        tl.store(clock, now)


def _words(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


class QsaCache:
    """`qsa_cache@1` (std.mixers.qsa.kernels): the instance's scratch is static device memory, shared by instances of
    the same sizes (calls are stream-ordered; every count is reset by the call that used it)."""

    def __init__(self, ctx, *, layers: int, capacity: int, unit_bytes: int, ratio: int, reserve: int) -> None:
        if unit_bytes % 16 or capacity <= reserve:
            raise ValueError(f"qsa_cache@1: unit_bytes {unit_bytes} (a multiple of 16), capacity {capacity} > "
                             f"reserve {reserve}")
        self.layers, self.c, self.ratio, self.reserve, self.gran = layers, capacity, ratio, reserve, unit_bytes // 4
        self.cap = max(capacity, reserve)
        self.span = min(WINDOW, capacity)
        self.head = 1 << (self.gran.bit_length() - 1)
        self.tail = triton.next_power_of_2(self.gran - self.head) if self.gran > self.head else 0
        name, i32 = "kernels.qsa_triton.cache", torch.int32
        self.work = ctx.static(f"{name}.work", (4,), i32)       # arrivals, listed fresh entries, re-reads, a zero word
        self.listed = ctx.static(f"{name}.listed", (LISTED,), i32)
        self.order = ctx.static(f"{name}.order[{reserve}]", (reserve,), i32)
        self.victims = ctx.static(f"{name}.victims[{reserve},{layers}]", (max(reserve, layers * TILE),), i32)
        self.copies = ctx.static(f"{name}.copies[{self.cap}]", (2, self.cap), i32)
        self.n_copy = ctx.static(f"{name}.n_copy", (1,), i32)
        self.errors = ctx.static(f"{name}.errors", (1,), i32)    # claims without a victim (never, by the caps)

    def prepare(self, state, seq, positions, units, ahead: int = 0) -> None:
        sh = ((ahead + self.ratio - 1) // self.ratio).bit_length()          # lanes a token: the next power of 2
        assert sh <= 10, ahead                                                 # (a token a 1,024-lane tile at most)
        lanes = 16 if max(1, len(seq)) << sh <= 16 else TILE
        _prepare[(self.layers,)](seq, positions, units, state.maps, state.tags, state.stamps, state.clock,
                                 state.epoch, self.victims, self.errors, len(seq), ahead, sh, units.stride(0),
                                 state.maps[0].numel(), state.maps.shape[2], self.c, self.ratio, lanes, self.span,
                                 WINDOW, num_warps=4)

    def resolve(self, state, layer: int, blocks, seq, dense=None) -> None:
        t, w = blocks.shape
        ncta = max(1, triton.cdiv(t * w, CHECK_BLOCK))
        host, cache = _words(state.host[layer]), _words(state.cache[layer])
        table = state.maps[layer] if dense is None else dense
        if dense is not None and w > META_BLOCKS:
            raise ValueError(f"qsa_cache@1.resolve: a dense table of {w} columns a row, at most {META_BLOCKS}")
        _check[(ncta,)](blocks, seq, state.maps[layer], state.tags[layer], state.stamps[layer], state.clock[layer],
                        state.epoch, state.table, host, cache, self.work, self.listed, self.order, self.victims,
                        self.copies, self.n_copy, self.errors, table, t * w, blocks.stride(0), state.table.stride(0),
                        table.stride(0), state.maps.shape[2], ncta, w, self.c, self.cap, CHECK_BLOCK, LISTED,
                        self.span, WINDOW, self.gran, self.head, self.tail, True, dense is not None, META_BLOCKS,
                        num_warps=8)
        _copy[(COPY_PROGRAMS,)](host, cache, self.copies, self.n_copy, self.cap, self.gran, PIECE, COPY_PROGRAMS,
                                num_warps=4)

    def step_meta(self, state, slots, query_start, positions, write_index, page: int, out) -> None:
        t, b = len(positions), len(slots)
        blocks, units = out.blocks, out.units
        if blocks is not None and blocks.shape[1] > META_BLOCKS:
            raise ValueError(f"qsa_cache@1.step_meta: blocks {blocks.shape[1]} wide, at most {META_BLOCKS}")
        maps, tags, epoch = (out.seq,) * 3 if units is None else (state.maps, state.tags, state.epoch)
        s_map, mb = (1, 1) if units is None else (maps[0].numel(), maps.shape[-1])
        _step_meta[(max(1, triton.cdiv(t, META_TOKENS)),)](
            slots, query_start, positions, write_index, out.seq, out.write_unit, out.write_off,
            out.seq if blocks is None else blocks, out.seq if units is None else units, maps, tags, epoch, t, b,
            1 << (b.bit_length() - 1) if b else 0, page, 0 if blocks is None else blocks.stride(0),
            0 if units is None else units.stride(0), s_map, mb, self.layers, self.c, self.ratio,
            1 if blocks is None else blocks.shape[1], META_TOKENS, META_BLOCKS, blocks is not None,
            units is not None, num_warps=4)

    def seed(self, state, layer: int, staging, stable, seq, written, staged, prompt) -> None:
        _seed[(1,)](seq, written, staged, prompt.view(torch.uint8), len(seq), state.maps[layer], state.tags[layer],
                    state.stamps[layer], state.clock[layer], state.epoch, stable, stable.stride(0), self.copies,
                    self.n_copy, self.victims, self.errors, self.c - self.reserve, state.maps.shape[2],
                    self.c, self.cap, TILE, self.span, WINDOW, num_warps=8)
        _copy[(BULK_PROGRAMS,)](_words(staging), _words(state.cache[layer]), self.copies, self.n_copy, self.cap,
                                self.gran, PIECE, BULK_PROGRAMS, num_warps=4)

    def stage(self, state, layer: int, staging, seq, blocks, dst) -> None:
        _stage[(BULK_PROGRAMS,)](seq, blocks, dst, len(seq), state.maps[layer], state.tags[layer],
                                 state.stamps[layer], state.clock[layer], state.epoch, state.table,
                                 state.table.stride(0), _words(state.host[layer]), _words(state.cache[layer]),
                                 _words(staging), self.work, state.maps.shape[2], self.c, self.gran, PIECE,
                                 BULK_PROGRAMS, num_warps=4)
