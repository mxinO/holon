"""Our Triton kernel for `gdn_rewind@1` (op contract: std.mixers.gdn; docs/dev/m07-perf.md D5): one launch per verify
step
for every GDN layer of a group — the saved gates masked past each row's accepted tokens, and the conv state at the
accepted end gathered from window ‖ saved x straight into the pool. Data movement only (the oracle's values exactly);
nothing is read back to the host, so it captures into the verify step's graph. The gate a may be wider than b (KDA's
per-channel gate, H·Dk a token, docs/dev/v1-glm.md D4): each is masked over its own width, in blocks. Its `save`: a
verify step's copies for the rewind (x, a, b and the rows' conv windows), one launch per layer where they were four."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

MASKED = tl.constexpr(float("-inf"))     # the contract's gates past the accepted tokens (the rules' identity step)
BLOCK_C = 256                   # channels per program
BLOCK_G = 1024                  # gate columns per masking pass (KDA's a: 8,192 a token)
BLOCK_SAVE = 1024               # elements per program of `save`


@triton.jit
def _rewind(state_ptr, window_ptr, x_ptr, a_ptr, b_ptr, slots_ptr, accepted_ptr, W, C, HA, HB, stride_sl,
            stride_su, stride_wl, stride_xl, stride_al, stride_bl, K1: tl.constexpr, KP: tl.constexpr,
            BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr):
    """Program (layer, row, channel block): the row's K-1 conv inputs at its accepted end; the first channel block
    also masks the row's gates."""
    layer, r, cb = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    unit = tl.load(slots_ptr + r).to(tl.int64)
    keep = 1 + tl.load(accepted_ptr + unit)                   # the row's accepted tokens (its input token included)
    c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    i = tl.arange(0, KP)
    src = keep + i                                            # position in (window K-1 ‖ the row's W tokens)
    ok = (c < C)[:, None] & (i < K1)[None, :]
    from_x = (src >= K1)[None, :]
    win = tl.load(window_ptr + layer * stride_wl + r * C * K1 + c[:, None] * K1 + src[None, :], mask=ok & ~from_x)
    tok = (r * W + src - K1).to(tl.int64)
    xs = tl.load(x_ptr + layer * stride_xl + tok[None, :] * C + c[:, None], mask=ok & from_x)
    tl.store(state_ptr + layer * stride_sl + unit * stride_su + c[:, None] * K1 + i[None, :], tl.where(from_x, xs, win),
             mask=ok)
    if cb == 0:
        w = tl.arange(0, BLOCK_W)
        rows = (w >= keep) & (w < W)
        for h0 in range(0, HA, BLOCK_A):
            h = h0 + tl.arange(0, BLOCK_A)
            at = layer * stride_al + (r * W + w)[:, None] * HA + h[None, :]
            tl.store(a_ptr + at, tl.full([BLOCK_W, BLOCK_A], MASKED, tl.float32).to(a_ptr.dtype.element_ty),
                     mask=rows[:, None] & (h < HA)[None, :])
        for h0 in range(0, HB, BLOCK_B):
            h = h0 + tl.arange(0, BLOCK_B)
            at = layer * stride_bl + (r * W + w)[:, None] * HB + h[None, :]
            tl.store(b_ptr + at, tl.full([BLOCK_W, BLOCK_B], MASKED, tl.float32).to(b_ptr.dtype.element_ty),
                     mask=rows[:, None] & (h < HB)[None, :])


@triton.jit
def _save(x_ptr, a_ptr, b_ptr, state_ptr, slots_ptr, sx_ptr, sa_ptr, sb_ptr, win_ptr, NX, NA, NB, NW, C, HA, HB,
          stride_x, stride_a, stride_b, stride_su, UNIT: tl.constexpr, BLOCK: tl.constexpr):
    """Program i: block i of x's, then a's, b's and the windows' elements (each destination contiguous)."""
    pid = tl.program_id(0)
    bx, ba, bb = tl.cdiv(NX, BLOCK), tl.cdiv(NA, BLOCK), tl.cdiv(NB, BLOCK)
    if pid < bx:
        e = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(sx_ptr + e, tl.load(x_ptr + (e // C).to(tl.int64) * stride_x + e % C, mask=e < NX), mask=e < NX)
    elif pid < bx + ba:
        e = (pid - bx) * BLOCK + tl.arange(0, BLOCK)
        tl.store(sa_ptr + e, tl.load(a_ptr + (e // HA).to(tl.int64) * stride_a + e % HA, mask=e < NA), mask=e < NA)
    elif pid < bx + ba + bb:
        e = (pid - bx - ba) * BLOCK + tl.arange(0, BLOCK)
        tl.store(sb_ptr + e, tl.load(b_ptr + (e // HB).to(tl.int64) * stride_b + e % HB, mask=e < NB), mask=e < NB)
    else:
        e = (pid - bx - ba - bb) * BLOCK + tl.arange(0, BLOCK)
        unit = tl.load(slots_ptr + e // UNIT, mask=e < NW, other=0).to(tl.int64)
        tl.store(win_ptr + e, tl.load(state_ptr + unit * stride_su + e % UNIT, mask=e < NW), mask=e < NW)


class GDNRewind:
    def __init__(self, ctx, *, channels: int, kernel_size: int, heads_v: int, dtype: str, gate_width: int = 0) -> None:
        pass

    @torch.no_grad()
    def save(self, x, a, b, state, slots, saved_x, saved_a, saved_b, window) -> None:
        """What a verify step saves for its rewind, in one launch (std.mixers.gdn's contract): x, a and b (each token's
        row contiguous, tokens evenly strided: column views of the projections' outputs) into the heads of saved_x,
        saved_a and saved_b, and the rows' conv states state[slots] into the head of window."""
        t, c = x.shape
        ha, hb, rows, unit = a.shape[1], b.shape[1], len(slots), state.shape[1] * state.shape[2]
        if not (x.stride(1) == a.stride(1) == b.stride(1) == 1 and state.stride()[1:] == (state.shape[2], 1)
                and all(s.is_contiguous() for s in (saved_x, saved_a, saved_b, window))):
            raise ValueError("gdn_rewind.save: rows and units contiguous, the destinations contiguous")
        n = (t * c, t * ha, t * hb, rows * unit)
        if any(n):
            _save[(sum(triton.cdiv(m, BLOCK_SAVE) for m in n),)](
                x, a, b, state, slots, saved_x, saved_a, saved_b, window, *n, c, ha, hb, x.stride(0), a.stride(0),
                b.stride(0), state.stride(0), UNIT=unit, BLOCK=BLOCK_SAVE)

    @torch.no_grad()
    def __call__(self, state, window, x, a, b, slots, accepted, width: int) -> None:
        layers, _, c, k1 = state.shape
        rows = len(slots)
        if not (state.stride(-1) == 1 and state.stride(-2) == k1 and state.stride(1) == c * k1
                and window.is_contiguous() and x.is_contiguous() and a.is_contiguous() and b.is_contiguous()):
            raise ValueError("gdn_rewind takes contiguous buffers and units")
        if rows:
            ha, hb = a.shape[2], b.shape[2]
            _rewind[(layers, rows, triton.cdiv(c, BLOCK_C))](
                state, window, x, a, b, slots, accepted, width, c, ha, hb, state.stride(0), state.stride(1),
                window.stride(0), x.stride(0), a.stride(0), b.stride(0), K1=k1, KP=triton.next_power_of_2(k1),
                BLOCK_C=BLOCK_C, BLOCK_W=triton.next_power_of_2(width),
                BLOCK_A=min(triton.next_power_of_2(ha), BLOCK_G), BLOCK_B=min(triton.next_power_of_2(hb), BLOCK_G))


def supports(f: dict) -> bool:
    return f["dtype"] == "bfloat16" and 2 <= f["kernel_size"] <= 8           # the L0's dtype; any gate width
