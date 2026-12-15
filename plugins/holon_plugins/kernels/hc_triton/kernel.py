"""Our kernels for the gated-residual hyper-connections (`hc_gr_mix@1`, `hc_gr_combine@1`; std.hyper). Written for
Holon after studying FreeToken's `kernel/triton/hc.py` (its separate norm, SiLU and mix kernels around cuBLAS
projections). Decode and verify (GEMV-shaped, Triton): the norm (its sums of squares too) folded into the down
projection, the mix into the up projection, a pending combine (the same block's previous half) riding along. Prefill:
the two projections as cuBLAS SGEMMs (FN step 7: the Triton tiles' float32 dots reached 9% of the card's float32 peak,
cuBLAS's 50%) between Triton prologue and epilogues. Every product in float32 with IEEE sums (D10), each weight read in
float32. A ggml Q8_0 weight (the fact weight_dtype = "q8_0"; docs/dev/v1-qwen4-35b.md L1) is a pair (int8 values,
float16 scales per 32-run), read as stored: q · d in float32 (exact) in the GEMV kernels; in prefill under bf16x3,
bf16x3's products of q (exact in bf16) per 32-run, times d, in two kernels that fuse the prologue and the mix
(`_down_x3`, `_up_mix_x3`: no float32 scratch of the residual's size), or dequantized to float32 per call for the
SGEMMs. Correct and graph-safe."""
from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from holon_plugins import _warm

BM, BN, BK = 16, 64, 64          # token, output and reduction tiles (`_down_sum`'s, and the hidden size's multiple)
PREFILL_ROWS = 4096               # prefill: rows per pass (its float32 scratch: 2 × rows × S·H) — under bf16x3
PREFILL_ROWS_X3 = 1024           # 1,024 (`_mm3`'s products are per row tile and K order: whole tiles, the same bits)
# Decode and verify steps (at most GEMV_ROWS tokens) run GEMV-shaped kernels, `_down_gemv` over one (stream, K chunk)
# with its weight tile held while the rows loop. A one-token step takes two launches: every program of `_mix_gemv`
# sums the partials in a fixed order and a pending combine rides along (`rn`). At 2-16 tokens `_down_sum` sums once
# and `_mix_rows` holds each up tile while the rows loop (FN step 7, lever B: 69 -> 49 µs per 4-token mix, 117 -> 78
# at 8 on an RTX A5000; per-row reductions keep it above 1.5x the one-token time). FN step 5 measured the tiled
# `_down` at 442 µs per decode call on the RTX PRO 6000 (six programs for a 10,240-long reduction): 78% of the step.
GEMV_ROWS, KCHUNK, BNV, BJ = 16, 512, 16, 16
# 2-16 tokens: `_down_gemv`'s outputs per program, chunk and warps, `_mix_rows`' columns and warps (RTX A5000 sweep);
# a Q8_0 up's `_mix_rows` its rows unrolled, at MIX_ROWS_Q8 (RTX 5090 and 5080 sweeps at 2-16 rows: 7.85 -> 6.44 µs
# per 4-row call on the RTX 5090, 10.59 -> 8.61 on the RTX 5080; the same bits, each row's sum in the same layout)
DOWN_ROWS, MIX_ROWS, MIX_ROWS_Q8 = (8, 512, 1), (8, 4), (4, 1)
WARPS = 4                        # every launch's; L0's stress case runs others
TC_TILE = (8, 2, 4)              # `_mix_tc`'s columns per stream, warps and stages (RTX 5090 sweep at 4 tokens)


@triton.jit
def _weights(w_ptr, d_ptr, row, c0, ld, mask, R: tl.constexpr, C: tl.constexpr, Q8: tl.constexpr):
    """Rows `row` [R] by columns c0 … c0 + C of a row-major [·, ld] weight in float32 (`mask` [R, C]); with Q8 a Q8_0
    one's: the int8 values at `w_ptr` times their 32-run's float16 scale at `d_ptr` ([·, ld / 32]; c0 a multiple of
    32), each run's scale read once and broadcast over it."""
    row = row.to(tl.int64)[:, None]
    w = tl.load(w_ptr + row * ld + c0 + tl.arange(0, C)[None, :], mask=mask, other=0).to(tl.float32)
    if Q8:
        run = c0 // 32 + tl.arange(0, C // 32)[None, :]
        d = tl.load(d_ptr + row * (ld // 32) + run, mask=(tl.max(mask.to(tl.int32), 1) > 0)[:, None] & (run < ld // 32),
                    other=0.0).to(tl.float32)
        w = w * tl.reshape(tl.broadcast_to(d[:, :, None], (R, C // 32, 32)), (R, C))
    return w


@triton.jit
def _down_gemv(r_ptr, y_ptr, wp_ptr, norm_ptr, down_ptr, inj_ptr, down_d, inj_d, part_ptr, sq_ptr, rn_ptr, T, H, RANK,
               NOUT, S: tl.constexpr, PENDING: tl.constexpr, INJECT: tl.constexpr, BNV: tl.constexpr, CH: tl.constexpr,
               Q8D: tl.constexpr, Q8I: tl.constexpr):
    """`_down`'s products over one (stream, K chunk of CH) for BNV outputs, every token: `part` [S·KS, T, NOUT];
    the first output tile also writes the chunk's sums of squares `sq` [S·KS, T] and, with a pending combine, the
    combined R + w · y into the scratch `rn` (R itself is written by `_mix_gemv`, from `rn`: no kernel stores into a
    buffer it reads, which raced on sm_86 when one did). Products summed within a thread, float32."""
    n = tl.program_id(0) * BNV + tl.arange(0, BNV)
    z = tl.program_id(1)
    ks = H // CH
    s = z // ks
    k = (z % ks) * CH + tl.arange(0, CH)
    col = s * H + k
    is_down = n < RANK
    is_inj = (n >= RANK) & (n < NOUT) & INJECT
    c0 = s * H + (z % ks) * CH
    w = tl.where(is_down[:, None], _weights(down_ptr, down_d, n, c0, S * H, is_down[:, None], BNV, CH, Q8D),
                 _weights(inj_ptr, inj_d, n - RANK, c0, S * H, is_inj[:, None], BNV, CH, Q8I))
    scale = 1.0 + tl.load(norm_ptr + col).to(tl.float32)
    for t in range(T):
        x = tl.load(r_ptr + t * S * H + col)
        if PENDING:
            x = x + tl.load(wp_ptr + t * S + s) * tl.load(y_ptr + t * H + k).to(tl.float32)
        if tl.program_id(0) == 0:
            tl.store(sq_ptr + z * T + t, tl.sum(x * x, 0))
            if PENDING:
                tl.store(rn_ptr + t * S * H + col, x)
        tl.store(part_ptr + (z * T + t) * NOUT + n, tl.sum(w * (x * scale)[None, :], 1), mask=n < NOUT)


@triton.jit
def _mix_row(t, w, out, tt, kk, km, jm, col, scale, s, a_ptr, rstd_ptr, r_ptr, rn_ptr, H, RANK, S: tl.constexpr,
             PENDING: tl.constexpr):
    """`_mix_rows`' row t: its contribution added into row t of `out`."""
    a = tl.load(a_ptr + t * RANK + kk, mask=km, other=0.0)
    up = tl.sum(w * a[None, :], 1)
    if PENDING:
        r_s = tl.load(rn_ptr + t * S * H + col, mask=jm, other=0.0)
        tl.store(r_ptr + t * S * H + col, r_s, mask=jm)
    else:
        r_s = tl.load(r_ptr + t * S * H + col, mask=jm, other=0.0)
    c = tl.sigmoid(up) * (r_s * (tl.load(rstd_ptr + t * S + s) * scale))
    return tl.where((tt == t)[:, None], out + c[None, :], out)


@triton.jit
def _mix_rows(a_ptr, rstd_ptr, up_ptr, up_d, r_ptr, rn_ptr, norm_ptr, x_ptr, T, H, RANK, S: tl.constexpr,
              PENDING: tl.constexpr, BJ: tl.constexpr, RK: tl.constexpr, TP: tl.constexpr, Q8U: tl.constexpr,
              UNROLL: tl.constexpr):
    """`_mix_gemv` for 2 to TP tokens (`_down_sum`'s `a` and `rstd`): per stream the up tile [BJ, RK] is read once
    and held while the rows loop over it (UNROLL = T: unrolled, so their loads overlap), each row's contribution
    added into its row of a [TP, BJ] accumulator; a pending combine's R from `rn`, written to R for exactly this
    program's columns."""
    j = tl.program_id(0) * BJ + tl.arange(0, BJ)
    kk = tl.arange(0, RK)
    tt = tl.arange(0, TP)
    jm, km = j < H, kk < RANK
    out = tl.zeros((TP, BJ), tl.float32)
    for s in tl.static_range(S):
        w = _weights(up_ptr, up_d, s * H + j, 0, RANK, jm[:, None] & km[None, :], BJ, RK, Q8U)
        col = s * H + j
        scale = 1.0 + tl.load(norm_ptr + col, mask=jm, other=0.0).to(tl.float32)
        if UNROLL:
            for t in tl.static_range(UNROLL):
                out = _mix_row(t, w, out, tt, kk, km, jm, col, scale, s, a_ptr, rstd_ptr, r_ptr, rn_ptr, H, RANK,
                               S, PENDING)
        else:
            for t in range(T):
                out = _mix_row(t, w, out, tt, kk, km, jm, col, scale, s, a_ptr, rstd_ptr, r_ptr, rn_ptr, H, RANK,
                               S, PENDING)
    tl.store(x_ptr + tt[:, None] * H + j[None, :], (out / S).to(x_ptr.dtype.element_ty),
             mask=(tt < T)[:, None] & jm[None, :])


@triton.jit
def _down_sum(part_ptr, sq_ptr, a_ptr, inj_out_ptr, rstd_ptr, T, H, RANK, NOUT, eps, S: tl.constexpr,
              KS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """`_down`'s epilogue over the partials, chunks summed in order: per stream its rstd and partial, then the mean
    over streams and the activations."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = m < T
    row = m[:, None].to(tl.int64)
    ok = rows[:, None] & (n < NOUT)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for s in tl.static_range(S):
        sq = tl.zeros((BM,), tl.float32)
        part = tl.zeros((BM, BN), tl.float32)
        for c in tl.static_range(KS):
            z = s * KS + c
            sq += tl.load(sq_ptr + z * T + m, mask=rows, other=0.0)
            part += tl.load(part_ptr + (z * T + row) * NOUT + n[None, :], mask=ok, other=0.0)
        rstd = tl.rsqrt(sq / H + eps)
        acc += part * rstd[:, None]
        if tl.program_id(1) == 0:
            tl.store(rstd_ptr + m.to(tl.int64) * S + s, rstd, mask=rows)
    acc = acc / S
    tl.store(a_ptr + row * RANK + n[None, :], acc * tl.sigmoid(acc), mask=rows[:, None] & (n < RANK)[None, :])
    tl.store(inj_out_ptr + row * S + (n - RANK)[None, :], 2.0 * tl.sigmoid(acc),
             mask=rows[:, None] & ((n >= RANK) & (n < NOUT))[None, :])


@triton.jit
def _mix_gemv(part_ptr, sq_ptr, a_ptr, rstd_ptr, up_ptr, up_d, r_ptr, rn_ptr, norm_ptr, x_ptr, inj_out_ptr, T, H,
              RANK, NOUT, eps, S: tl.constexpr, KS: tl.constexpr, SUMMED: tl.constexpr, PENDING: tl.constexpr,
              BJ: tl.constexpr, RK: tl.constexpr, SP: tl.constexpr, Q8U: tl.constexpr):
    """`_up_mix` for BJ columns of every stream, every token, each up tile held once (RK ≥ RANK, masked), and unless
    `_down_sum` ran (SUMMED: its activations `a` and `rstd`) `_down`'s epilogue too: every program then sums the
    partials itself, chunks in order (per stream its rstd and partial, then the mean over streams and the activations:
    `_down_sum`'s expressions in its order in every program, so the same bits), and the first stores the combine
    weights (inject). With a pending combine the mixed R is `rn` (R + w · y, `_down_gemv`'s), which this program also
    writes to R for exactly its columns (no other program touches them)."""
    j = tl.program_id(0) * BJ + tl.arange(0, BJ)
    kk = tl.arange(0, RK)
    ii = RANK + tl.arange(0, SP)
    jm, km, im = j < H, kk < RANK, ii < NOUT
    for t in range(T):
        if SUMMED:
            a = tl.load(a_ptr + t * RANK + kk, mask=km, other=0.0)
        else:
            a = _activations(part_ptr, sq_ptr, inj_out_ptr, t, T, H, RANK, NOUT, eps, kk, ii, km, im, S, KS, RK, SP)
        out = tl.zeros((BJ,), tl.float32)
        for s in tl.static_range(S):
            if SUMMED:
                rstd = tl.load(rstd_ptr + t * S + s)
            else:
                sq = 0.0
                for c in tl.static_range(KS):
                    sq += tl.load(sq_ptr + (s * KS + c) * T + t)
                rstd = tl.rsqrt(sq / H + eps)
            w = _weights(up_ptr, up_d, s * H + j, 0, RANK, jm[:, None] & km[None, :], BJ, RK, Q8U)
            up = tl.sum(w * a[None, :], 1)
            col = s * H + j
            if PENDING:
                r_s = tl.load(rn_ptr + t * S * H + col, mask=jm, other=0.0)
                tl.store(r_ptr + t * S * H + col, r_s, mask=jm)
            else:
                r_s = tl.load(r_ptr + t * S * H + col, mask=jm, other=0.0)
            scale = rstd * (1.0 + tl.load(norm_ptr + col, mask=jm, other=0.0).to(tl.float32))
            out += tl.sigmoid(up) * (r_s * scale)
        tl.store(x_ptr + t * H + j, (out / S).to(x_ptr.dtype.element_ty), mask=jm)


@triton.jit
def _mix_tc(a_ptr, rstd_ptr, up_ptr, up_d, r_ptr, rn_ptr, norm_ptr, x_ptr, T, H, RANK, S: tl.constexpr,
            SP: tl.constexpr, PENDING: tl.constexpr, BJ: tl.constexpr, TP: tl.constexpr, Q8U: tl.constexpr):
    """`_mix_rows` with the up projection on tensor cores (`hc.verify=tc`, 2 to TP tokens; `_down_sum`'s `a` and
    `rstd`): per depth run of 32, a's run split in three bf16 terms times every stream's up rows of this program's BJ
    columns at once (`_x3`: Q8_0 runs or bf16 tiles; columns c = s · BJ + jj of an [SP · BJ] tile), then σ(U) · Rn
    and the mean over streams (a tree, not `_mix_rows`' order). A pending combine's R from `rn`, written to R for
    exactly this program's columns."""
    tt = tl.arange(0, TP)
    rows = tt < T
    c = tl.arange(0, SP * BJ)
    sc, j = c // BJ, tl.program_id(0) * BJ + c % BJ
    cm = (sc < S) & (j < H)
    col = sc * H + j
    u = tl.zeros((TP, SP * BJ), tl.float32)
    for k0 in range(0, RANK, 32):
        k = k0 + tl.arange(0, 32)
        hi, mid, lo = _split(tl.load(a_ptr + tt[:, None] * RANK + k[None, :], mask=rows[:, None], other=0.0))
        w = tl.load(up_ptr + col[None, :].to(tl.int64) * RANK + k[:, None], mask=cm[None, :], other=0)
        u = _x3(hi, mid, lo, w, up_d + col.to(tl.int64) * (RANK // 32) + k0 // 32, cm, u, Q8U)
    here = rows[:, None] & cm[None, :]
    p = tt[:, None] * S * H + col[None, :]
    if PENDING:
        r_s = tl.load(rn_ptr + p, mask=here, other=0.0)
        tl.store(r_ptr + p, r_s, mask=here)
    else:
        r_s = tl.load(r_ptr + p, mask=here, other=0.0)
    rstd = tl.load(rstd_ptr + tt[:, None] * S + sc[None, :], mask=here, other=0.0)
    scale = 1.0 + tl.load(norm_ptr + col, mask=cm, other=0.0).to(tl.float32)
    term = tl.sigmoid(u) * (r_s * (rstd * scale[None, :]))
    out = tl.sum(tl.reshape(tl.where(here, term, 0.0), (TP, SP, BJ)), 1)
    jo = tl.program_id(0) * BJ + tl.arange(0, BJ)
    tl.store(x_ptr + tt[:, None] * H + jo[None, :], (out / S).to(x_ptr.dtype.element_ty),
             mask=rows[:, None] & (jo < H)[None, :])


@triton.jit
def _activations(part_ptr, sq_ptr, inj_out_ptr, t, T, H, RANK, NOUT, eps, kk, ii, km, im, S: tl.constexpr,
                 KS: tl.constexpr, RK: tl.constexpr, SP: tl.constexpr):
    """`_down_sum` for token t, in registers: the activations over kk (RANK, masked); program 0 stores the combine
    weights."""
    acc = tl.zeros((RK,), tl.float32)
    inj = tl.zeros((SP,), tl.float32)
    for s in tl.static_range(S):
        sq = 0.0
        part = tl.zeros((RK,), tl.float32)
        part_i = tl.zeros((SP,), tl.float32)
        for c in tl.static_range(KS):
            z = s * KS + c
            sq += tl.load(sq_ptr + z * T + t)
            part += tl.load(part_ptr + (z * T + t) * NOUT + kk, mask=km, other=0.0)
            part_i += tl.load(part_ptr + (z * T + t) * NOUT + ii, mask=im, other=0.0)
        rstd = tl.rsqrt(sq / H + eps)
        acc += part * rstd
        inj += part_i * rstd
    acc = acc / S
    if tl.program_id(0) == 0:
        tl.store(inj_out_ptr + t * S + (ii - RANK), 2.0 * tl.sigmoid(inj / S), mask=im)
    return tl.where(km, acc * tl.sigmoid(acc), 0.0)


@triton.jit
def _prep(r_ptr, y_ptr, wp_ptr, norm_ptr, xn_ptr, sq_ptr, T, H, S: tl.constexpr, PENDING: tl.constexpr,
          BM: tl.constexpr, BH: tl.constexpr):
    """Prefill: Xn = (R + w · y) · (1 + norm) [T, S·H] (a pending combine applied as R is read; R unchanged) and each
    (token, stream)'s sum of squares of R + w · y, for this program's rows of one stream."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    s = tl.program_id(1)
    rows = m < T
    row = m[:, None].to(tl.int64)
    if PENDING:
        wv = tl.load(wp_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
    sq = tl.zeros((BM,), tl.float32)
    for h0 in range(0, H, BH):
        k = h0 + tl.arange(0, BH)
        col = s * H + k
        x = tl.load(r_ptr + row * S * H + col[None, :], mask=rows[:, None], other=0.0)
        if PENDING:
            x = x + wv[:, None] * tl.load(y_ptr + row * H + k[None, :], mask=rows[:, None], other=0.0).to(tl.float32)
        sq += tl.sum(x * x, 1)
        tl.store(xn_ptr + row * S * H + col[None, :], x * (1.0 + tl.load(norm_ptr + col).to(tl.float32))[None, :],
                 mask=rows[:, None])
    tl.store(sq_ptr + m.to(tl.int64) * S + s, sq, mask=rows)


@triton.jit
def _act(p_ptr, sq_ptr, a_ptr, inj_out_ptr, rstd_ptr, T, H, RANK, NOUT, eps, S: tl.constexpr, BM: tl.constexpr,
         BN: tl.constexpr):
    """Prefill: the down projection's epilogue over the per-stream products P [S, T, NOUT] (cuBLAS's): per stream its
    rstd, the mean over streams of P · rstd, then silu (a) and 2σ (the combine weights)."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = m < T
    row = m[:, None].to(tl.int64)
    ok = rows[:, None] & (n < NOUT)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for s in tl.static_range(S):
        rstd = tl.rsqrt(tl.load(sq_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0) / H + eps)
        acc += tl.load(p_ptr + (s * T + row) * NOUT + n[None, :], mask=ok, other=0.0) * rstd[:, None]
        if tl.program_id(1) == 0:
            tl.store(rstd_ptr + m.to(tl.int64) * S + s, rstd, mask=rows)
    acc = acc / S
    tl.store(a_ptr + row * RANK + n[None, :], acc * tl.sigmoid(acc), mask=rows[:, None] & (n < RANK)[None, :])
    tl.store(inj_out_ptr + row * S + (n - RANK)[None, :], 2.0 * tl.sigmoid(acc),
             mask=rows[:, None] & ((n >= RANK) & (n < NOUT))[None, :])


@triton.jit
def _mix_out(u_ptr, r_ptr, y_ptr, wp_ptr, rstd_ptr, norm_ptr, x_ptr, T, H, S: tl.constexpr, PENDING: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr):
    """Prefill: x[:, j] = mean_s(σ(U[:, sH + j]) · Rn[:, sH + j]) for this program's columns j, U = a · upᵀ (cuBLAS's),
    Rn = (R + w · y) · rstd · (1 + norm) from R as left; with a pending combine, R + w · y stored for exactly these
    elements — R read once, written in the same layout after the value is used."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = m < T
    row = m[:, None].to(tl.int64)
    here = rows[:, None] & (j < H)[None, :]
    out = tl.zeros((BM, BN), tl.float32)
    for s in tl.static_range(S):
        col = s * H + j
        p = r_ptr + row * S * H + col[None, :]
        rn = tl.load(p, mask=here, other=0.0)
        if PENDING:
            wv = tl.load(wp_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
            rn = rn + wv[:, None] * tl.load(y_ptr + row * H + j[None, :], mask=here, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + row * S * H + col[None, :], mask=here, other=0.0)
        rstd = tl.load(rstd_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
        scale = (1.0 + tl.load(norm_ptr + col, mask=j < H, other=0.0).to(tl.float32))[None, :]
        out += tl.sigmoid(u) * (rn * rstd[:, None] * scale)
        if PENDING:
            tl.store(p, rn, mask=here)           # after its use, in the layout it was read in
    tl.store(x_ptr + row * H + j[None, :], (out / S).to(x_ptr.dtype.element_ty), mask=here)


@triton.jit
def _combine(r_ptr, y_ptr, w_ptr, H, S: tl.constexpr, BLOCK: tl.constexpr):
    row, s = tl.program_id(0).to(tl.int64), tl.program_id(1)
    c = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(w_ptr + row * S + s)
    y = tl.load(y_ptr + row * H + c, mask=c < H, other=0.0).to(tl.float32)
    p = r_ptr + row * S * H + s * H + c
    tl.store(p, tl.load(p, mask=c < H, other=0.0) + w * y, mask=c < H)


@triton.jit
def _mm3(a_ptr, b_ptr, c_ptr, M, N, K, sab, sam, sak, sbb, sbk, sbn, scb, scm, scn,
         BM: tl.constexpr, BN: tl.constexpr, BK3: tl.constexpr):
    """C[b] = A[b] (float32) · B[b] (bf16): A's exact split into three bf16 terms (hi, mid, lo: 24 bits of mantissa),
    each times B on tensor cores into one float32 accumulator — float32 products of B's exact values, sums in the
    tensor cores' order (FN step 7 item 7, the lead's D10 call)."""
    pid_m, pid_n, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm, rn, rk = pid_m * BM + tl.arange(0, BM), pid_n * BN + tl.arange(0, BN), tl.arange(0, BK3)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK3):
        a = tl.load(a_ptr + b * sab + rm[:, None] * sam + (k0 + rk)[None, :] * sak,
                    mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.0)
        w = tl.load(b_ptr + b * sbb + (k0 + rk)[:, None] * sbk + rn[None, :] * sbn,
                    mask=((k0 + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        hi = a.to(tl.bfloat16)
        rest = a - hi.to(tl.float32)
        mid = rest.to(tl.bfloat16)
        lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(hi, w, acc)
        acc = tl.dot(mid, w, acc)
        acc = tl.dot(lo, w, acc)
    tl.store(c_ptr + b * scb + rm[:, None] * scm + rn[None, :] * scn, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


MM3 = (128, 64, 32)                  # its tile (rows, columns, depth): FN's shapes on an RTX A5000 and RTX 5080


def bf16x3_bmm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[B, M, K] float32 · [B, K, N] bf16 → [B, M, N] float32 by `_mm3` (any strides)."""
    b, m, k = x.shape
    n = w.shape[2]
    c = torch.empty(b, m, n, dtype=torch.float32, device=x.device)
    bm, bn, bk = MM3
    _mm3[(triton.cdiv(m, bm), triton.cdiv(n, bn), b)](x, w, c, m, n, k, *x.stride(), *w.stride(), *c.stride(),
                                                      bm, bn, bk, num_warps=4, num_stages=3)
    return c


@triton.jit
def _split(a):
    """a (float32) as three bf16 terms, hi + mid + lo exactly (`_mm3`'s)."""
    hi = a.to(tl.bfloat16)
    rest = a - hi.to(tl.float32)
    mid = rest.to(tl.bfloat16)
    return hi, mid, (rest - mid.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _x3(hi, mid, lo, w, d_ptr, mask, acc, Q8: tl.constexpr):
    """acc + a · w by `_mm3`'s three bf16 products of a's split (`_split`); with Q8, w a depth tile of 32 of a Q8_0
    weight's int8 values (exact in bf16) and `d_ptr` [BN] their scales: the tile's products summed, then times
    them."""
    if Q8:
        w = w.to(tl.bfloat16)
        d = tl.load(d_ptr, mask=mask, other=0.0).to(tl.float32)
        return acc + tl.dot(lo, w, tl.dot(mid, w, tl.dot(hi, w))) * d[None, :]
    return tl.dot(lo, w, tl.dot(mid, w, tl.dot(hi, w, acc)))


@triton.jit
def _down_x3(r_ptr, y_ptr, wp_ptr, norm_ptr, w_ptr, d_ptr, p_ptr, sq_ptr, T, H, RANK, NOUT, S: tl.constexpr,
             PENDING: tl.constexpr, INJECT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BI: tl.constexpr,
             Q8: tl.constexpr):
    """Prefill with Q8_0 weights, `_prep` and the down projection in one: one stream's Xn = (R + w · y) · (1 + norm)
    read from R as it goes (R unchanged) times [down; inject] ([NOUT, S·H], Q8_0 or bf16) by `_x3` over depth tiles
    of 32: P [S, T, NOUT], this program's BN columns of down; the first column tile also the inject's (NOUT − RANK
    ≤ BI of them) and the sums of squares of R + w · y, sq [T, S]."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    ni = RANK + tl.arange(0, BI)
    s = tl.program_id(2)
    first = tl.program_id(1) == 0
    rows, cols, icols = m < T, n < RANK, ni < NOUT
    row = m[:, None].to(tl.int64)
    if PENDING:
        wv = tl.load(wp_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
    acc = tl.zeros((BM, BN), tl.float32)
    acc_i = tl.zeros((BM, BI), tl.float32)
    sq = tl.zeros((BM,), tl.float32)
    for k0 in range(0, H, 32):
        k = k0 + tl.arange(0, 32)
        col = s * H + k
        x = tl.load(r_ptr + row * S * H + col[None, :], mask=rows[:, None], other=0.0)
        if PENDING:
            x = x + wv[:, None] * tl.load(y_ptr + row * H + k[None, :], mask=rows[:, None], other=0.0).to(tl.float32)
        sq += tl.sum(x * x, 1)
        hi, mid, lo = _split(x * (1.0 + tl.load(norm_ptr + col).to(tl.float32))[None, :])
        w = tl.load(w_ptr + n[None, :].to(tl.int64) * S * H + col[:, None], mask=cols[None, :], other=0)
        acc = _x3(hi, mid, lo, w, d_ptr + n.to(tl.int64) * (S * H // 32) + (s * H + k0) // 32, cols, acc, Q8)
        if INJECT:
            if first:
                wi = tl.load(w_ptr + ni[None, :].to(tl.int64) * S * H + col[:, None], mask=icols[None, :], other=0)
                acc_i = _x3(hi, mid, lo, wi, d_ptr + ni.to(tl.int64) * (S * H // 32) + (s * H + k0) // 32, icols,
                            acc_i, Q8)
    tl.store(p_ptr + (s * T + row) * NOUT + n[None, :], acc, mask=rows[:, None] & cols[None, :])
    if first:
        tl.store(sq_ptr + m.to(tl.int64) * S + s, sq, mask=rows)
        if INJECT:
            tl.store(p_ptr + (s * T + row) * NOUT + ni[None, :], acc_i, mask=rows[:, None] & icols[None, :])


@triton.jit
def _up_mix_x3(a_ptr, w_ptr, d_ptr, r_ptr, y_ptr, wp_ptr, rstd_ptr, norm_ptr, x_ptr, T, H, RANK, S: tl.constexpr,
               PENDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, Q8: tl.constexpr):
    """Prefill with Q8_0 weights, the up projection and `_mix_out` in one: per stream U = a · upᵀ for this program's
    columns j by `_x3` over depth tiles of 32 (up Q8_0 or bf16), then `_mix_out`'s expressions on it (U never
    stored): x[:, j] = mean_s(σ(U_s) · Rn_s), and with a pending combine R + w · y stored for exactly these
    elements after their use."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    rows, jm = m < T, j < H
    row = m[:, None].to(tl.int64)
    here = rows[:, None] & jm[None, :]
    out = tl.zeros((BM, BN), tl.float32)
    for s in tl.static_range(S):
        col = s * H + j
        u = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, RANK, 32):
            k = k0 + tl.arange(0, 32)
            hi, mid, lo = _split(tl.load(a_ptr + row * RANK + k[None, :], mask=rows[:, None], other=0.0))
            w = tl.load(w_ptr + col[None, :].to(tl.int64) * RANK + k[:, None], mask=jm[None, :], other=0)
            u = _x3(hi, mid, lo, w, d_ptr + col.to(tl.int64) * (RANK // 32) + k0 // 32, jm, u, Q8)
        p = r_ptr + row * S * H + col[None, :]
        rn = tl.load(p, mask=here, other=0.0)
        if PENDING:
            wv = tl.load(wp_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
            rn = rn + wv[:, None] * tl.load(y_ptr + row * H + j[None, :], mask=here, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + m.to(tl.int64) * S + s, mask=rows, other=0.0)
        scale = (1.0 + tl.load(norm_ptr + col, mask=jm, other=0.0).to(tl.float32))[None, :]
        out += tl.sigmoid(u) * (rn * rstd[:, None] * scale)
        if PENDING:
            tl.store(p, rn, mask=here)           # after its use, in the layout it was read in
    tl.store(x_ptr + row * H + j[None, :], (out / S).to(x_ptr.dtype.element_ty), mask=here)


# `_down_x3`'s and `_up_mix_x3`'s (rows, columns, warps, stages) per arch (sm), the default an RTX A5000 sweep at
# 4,096 tokens of Qwen4's shapes. Every entry the default's bits (each product in the same order, each row's sums of
# squares in the same layout; checked bitwise in the sweeps): sm_120's `_down_x3` tile fills the RTX 5090 at 1,024
# tokens (128 programs of the default's on 170 SMs) and is the faster at 1,024-4,096 on the RTX 5080 and 5090 too.
X3_TILES_DEFAULT = (64, 128, 4, 3), (16, 64, 2, 3)
X3_TILES = {120: ((64, 64, 4, 3), (16, 64, 2, 3))}


def _pair(w) -> tuple[torch.Tensor, torch.Tensor]:
    """A Q8_0 weight's (values, scales), or a float weight with itself as the (unread) scales."""
    return w if isinstance(w, tuple) else (w, w)


def _dense(w) -> torch.Tensor:
    """A weight in float32: a Q8_0 pair's values times their scales (exact), else the tensor's values."""
    if not isinstance(w, tuple):
        return w.float()
    values, scales = w
    return (values.view(len(values), -1, 32).float() * scales.float()[:, :, None]).view(values.shape)


def _stacked(a, b):
    """b's rows after a's: a view where b's follow a's in memory (a fused `down_inject`'s halves), else a copy; a pair
    of Q8_0 pairs pairwise; a Q8_0 one beside a float one in float32."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return tuple(_stacked(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, tuple) or isinstance(b, tuple):
        return torch.cat([_dense(a), _dense(b)])
    if (a.dtype == b.dtype and a.is_contiguous() and b.is_contiguous() and a.shape[1:] == b.shape[1:]
            and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
            and b.data_ptr() == a.data_ptr() + a.numel() * a.element_size()):
        return a.as_strided((len(a) + len(b), *a.shape[1:]), a.stride())
    return torch.cat([a, b])


def hc_gr_mix(r, norm, down, up, inject, y_prev, w_prev, streams: int, eps: float, dtype: torch.dtype,
              prefill: str = "sgemm", x3_tiles=X3_TILES_DEFAULT, verify: str = "gemv", warmed: set | None = None):
    """At most GEMV_ROWS tokens (decode, verify): `_down_gemv`, then `_mix_gemv` for one token, `_down_sum` and
    `_mix_rows` for more (a pending combine through `rn`; under verify="tc" `_mix_tc` instead of `_mix_rows`, for a
    Q8_0 or bf16 up and a rank that is a multiple of 32). Prefill, in passes of PREFILL_ROWS rows: `_prep`
    (Xn and the sums of squares, a pending combine applied as R is read), the down projection as one cuBLAS batched
    SGEMM per stream (TF32 off: float32 products, IEEE sums, D10), `_act`, the up projection as one SGEMM, and
    `_mix_out` (which applies a pending combine to R); under bf16x3 `_mm3`'s products instead of the SGEMMs, and with
    a Q8_0 weight (any of down, up and inject may be a pair (values, scales)) `_down_x3`, `_act` and `_up_mix_x3`
    over all rows in one pass. A fused `down_inject`'s halves are read in place (`_stacked`). The returned w is a new
    tensor, never w_prev. `warmed` (the caller's set; None: no warm here): the pending-combine cases whose `_mix_rows`
    is compiled for every row count (a variant each under a Q8_0 up), all at their first call, in parallel."""
    t, width = r.shape
    hidden, rank = width // streams, len(down[0] if isinstance(down, tuple) else down)
    if hidden % BK or r.stride(1) != 1 or r.stride(0) != width:
        raise ValueError(f"hc_gr_mix: hidden {hidden} must be a multiple of {BK}, r contiguous")
    x = torch.empty(t, hidden, dtype=dtype, device=r.device)
    w = None if inject is None else torch.empty(t, streams, dtype=torch.float32, device=r.device)
    if t == 0:
        return x, w
    pending = y_prev is not None
    rstd = torch.empty(t, streams, dtype=torch.float32, device=r.device)
    a = torch.empty(t, rank, dtype=torch.float32, device=r.device)
    sink = w if w is not None else rstd                           # never written without inject
    y, w_prev = (y_prev.contiguous(), w_prev.contiguous()) if pending else (rstd, rstd)
    contiguous = lambda w: tuple(v.contiguous() for v in w) if isinstance(w, tuple) else w.contiguous()  # noqa: E731
    down, up = contiguous(down), contiguous(up)
    inj = contiguous(inject) if inject is not None else down
    nout = rank + (streams if inject is not None else 0)
    (down_v, down_d), (up_v, up_d), (inj_v, inj_d) = map(_pair, (down, up, inj))
    q8d, q8u, q8i = (isinstance(w, tuple) for w in (down, up, inj))
    if t <= GEMV_ROWS and hidden % KCHUNK == 0:                 # decode and verify steps
        bnv, kchunk, warps = (BNV, KCHUNK, WARPS) if t == 1 else DOWN_ROWS
        ks = hidden // kchunk
        part = torch.empty(streams * ks, t, nout, dtype=torch.float32, device=r.device)
        sq = torch.empty(streams * ks, t, dtype=torch.float32, device=r.device)
        rn = torch.empty_like(r) if pending else r              # R + w · y, written by `_down_gemv`
        _down_gemv[(triton.cdiv(nout, bnv), streams * ks)](
            r, y, w_prev, norm, down_v, inj_v, down_d, inj_d, part, sq, rn, t, hidden, rank, nout, streams, pending,
            inject is not None, bnv, kchunk, q8d, q8i, num_warps=warps)
        if t == 1:                       # two launches: every `_mix_gemv` program sums the partials itself
            _mix_gemv[(triton.cdiv(hidden, BJ),)](
                part, sq, a, rstd, up_v, up_d, r, rn, norm, x, sink, t, hidden, rank, nout, eps, streams, ks,
                False, pending, BJ, triton.next_power_of_2(rank), triton.next_power_of_2(max(nout - rank, 1)), q8u,
                num_warps=WARPS)
            return x, w
        _down_sum[(triton.cdiv(t, BM), triton.cdiv(nout, BN))](
            part, sq, a, sink, rstd, t, hidden, rank, nout, eps, streams, ks, BM, BN, num_warps=WARPS)
        if verify == "tc" and rank % 32 == 0 and (q8u or up_v.dtype == torch.bfloat16):
            bj, warps, stages = TC_TILE
            _mix_tc[(triton.cdiv(hidden, bj),)](
                a, rstd, up_v, up_d, r, rn, norm, x, t, hidden, rank, streams, triton.next_power_of_2(streams),
                pending, bj, GEMV_ROWS, q8u, num_warps=warps, num_stages=stages)
            return x, w
        bj, warps = MIX_ROWS_Q8 if q8u else MIX_ROWS
        rows = functools.partial(_mix_rows_args, a, rstd, up_v, up_d, r, rn, norm, x, hidden, rank, streams, pending,
                                 q8u)
        if warmed is not None and pending not in warmed and not torch.cuda.is_current_stream_capturing():
            _warm.warm(functools.partial(_mix_rows.warmup, *rows(n), num_warps=warps, grid=(1,))
                       for n in range(2, GEMV_ROWS + 1))
            warmed.add(pending)
        _mix_rows[(triton.cdiv(hidden, bj),)](*rows(t), num_warps=warps)
        return x, w
    if torch.backends.cuda.matmul.allow_tf32:                  # D10: float32 products, IEEE sums
        raise RuntimeError("hc_gr_mix: TF32 matmuls are enabled (torch.backends.cuda.matmul.allow_tf32)")
    q8 = q8d or q8u or q8i
    x3 = prefill == "bf16x3" and all(q or w.dtype == torch.bfloat16 for q, w in ((q8d, down), (q8u, up), (q8i, inj)))
    w_down = _stacked(down, inj) if inject is not None else down                    # [NOUT, S·H]
    if x3 and q8 and q8d == q8i:          # Q8_0: `_prep` and `_mix_out` fused into the products, one pass
        (wd, dd), (wu, du) = _pair(w_down), (up_v, up_d)
        p = torch.empty(streams, t, nout, dtype=torch.float32, device=r.device)
        sq = torch.empty(t, streams, dtype=torch.float32, device=r.device)
        (bm, bn, warps, stages), (bm_up, bn_up, warps_up, stages_up) = x3_tiles
        _down_x3[(triton.cdiv(t, bm), triton.cdiv(rank, bn), streams)](
            r, y, w_prev, norm, wd, dd, p, sq, t, hidden, rank, nout, streams, pending, inject is not None, bm, bn,
            max(16, triton.next_power_of_2(streams)), q8d, num_warps=warps, num_stages=stages)
        _act[(triton.cdiv(t, BM), triton.cdiv(nout, BN))](
            p, sq, a, sink, rstd, t, hidden, rank, nout, eps, streams, BM, BN, num_warps=WARPS)
        _up_mix_x3[(triton.cdiv(t, bm_up), triton.cdiv(hidden, bn_up))](
            a, wu, du, r, y, w_prev, rstd, norm, x, t, hidden, rank, streams, pending, bm_up, bn_up, q8u,
            num_warps=warps_up, num_stages=stages_up)
        return x, w
    x3 = x3 and not q8                    # else bf16x3 reads bf16 weights as they are, the SGEMMs float32 ones
    w_down = (w_down if x3 else _dense(w_down)).view(nout, streams, hidden).permute(1, 2, 0)     # [S, H, NOUT]
    w_up = (up if x3 else _dense(up)).t()                                                       # [rank, S·H]
    rows = PREFILL_ROWS_X3 if x3 else PREFILL_ROWS
    for c0 in range(0, t, rows):                               # the scratch bounded at `rows` rows
        c1 = min(t, c0 + rows)
        n = c1 - c0
        rc, xc = r[c0:c1], x[c0:c1]
        yc, wc = (y[c0:c1], w_prev[c0:c1]) if pending else (y, w_prev)
        xn = torch.empty(n, width, dtype=torch.float32, device=r.device)
        sq = torch.empty(n, streams, dtype=torch.float32, device=r.device)
        _prep[(triton.cdiv(n, 16), streams)](rc, yc, wc, norm, xn, sq, n, hidden, streams, pending, 16, BK,
                                             num_warps=WARPS)
        xs = xn.view(n, streams, hidden).transpose(0, 1)
        p = bf16x3_bmm(xs, w_down) if x3 else torch.bmm(xs, w_down)                # [S, n, NOUT]
        ac, rs = a[c0:c1], rstd[c0:c1]
        _act[(triton.cdiv(n, BM), triton.cdiv(nout, BN))](
            p, sq, ac, sink[c0:c1], rs, n, hidden, rank, nout, eps, streams, BM, BN, num_warps=WARPS)
        u = bf16x3_bmm(ac[None], w_up[None])[0] if x3 else ac @ w_up              # [n, S·H]
        del xn
        _mix_out[(triton.cdiv(n, 16), triton.cdiv(hidden, 128))](
            u, rc, yc, wc, rs, norm, xc, n, hidden, streams, pending, 16, 128, num_warps=WARPS)
    return x, w


def _mix_rows_args(a, rstd, up_v, up_d, r, rn, norm, x, hidden, rank, streams, pending, q8u, t) -> tuple:
    """`_mix_rows`' arguments for t rows: a Q8_0 up's rows unrolled (a variant each row count), else looped."""
    bj = (MIX_ROWS_Q8 if q8u else MIX_ROWS)[0]
    return (a, rstd, up_v, up_d, r, rn, norm, x, t, hidden, rank, streams, pending, bj, triton.next_power_of_2(rank),
            triton.next_power_of_2(t) if q8u else GEMV_ROWS, q8u, t if q8u else 0)


def hc_gr_combine(r, y, w) -> None:
    t, width = r.shape
    streams = w.shape[1]
    if t:
        _combine[(t, streams, triton.cdiv(width // streams, 1024))](r, y.contiguous(), w.contiguous(), width // streams,
                                                                     streams, 1024)
