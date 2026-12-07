"""Our Triton kernel for `gated_delta_rule@1`'s `layers` (op contract: std.mixers.gdn): a verify step's per-token replay
for every GDN layer of a group in one launch, where one call per layer was one launch each. Each program is the vendored
recurrent kernel's (`vendor/fused_sigmoid_gating.py`) for a per-token GDN row that stores its final state once
(`STORE_FINAL_ONCE`), on its layer's slice of q, k, v, a, b, A_log, dt_bias and the state pool: the same loads, the same
operations in the same order and the same tile and warps, so each layer's state gets that kernel's bits (tested). The
outputs o, which the replay discards, are neither computed nor stored."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _replay(A_log, a, b, dt_bias, beta, threshold, k, v, h, cu_seqlens, slots, has_init, out_slots, stride_k,
            stride_v, stride_a, stride_b, stride_lk, stride_lv, stride_la, stride_lb, stride_lh, stride_unit, R,
            H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
            BK: tl.constexpr, BV: tl.constexpr, V_HEAD_TILED: tl.constexpr):
    """Program (layer · row · v-head, v block): the larger on the grid's x (2^31 − 1; y and z hold 65,535)."""
    i_lnh, i_v = tl.program_id(0), tl.program_id(1)
    i_l, i_nh = i_lnh // (R * HV), i_lnh % (R * HV)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv % H if V_HEAD_TILED else i_hv // (HV // H)
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    layer = i_l.to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    p_k = k + layer * stride_lk + bos * stride_k + i_h * K + o_k
    p_v = v + layer * stride_lv + bos * stride_v + i_hv * V + o_v
    p_A_log = A_log + layer * HV + i_hv
    p_a = a + layer * stride_la + bos * stride_a + i_hv
    p_dt_bias = dt_bias + layer * HV + i_hv
    p_b = b + layer * stride_lb + bos * stride_b + i_hv
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    state_idx = tl.load(slots + i_n).to(tl.int64)
    if state_idx < 0:
        return
    p_h = h + layer * stride_lh + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    mask_h0 = mask_h & (tl.load(has_init + i_n) != 0)
    b_h += tl.load(p_h + state_idx * stride_unit, mask=mask_h0, other=0).to(tl.float32)
    for _ in range(0, T):
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)
        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
        b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x
        b_beta = tl.sigmoid(b_b.to(tl.float32))
        b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        p_k += stride_k
        p_v += stride_v
        p_b += stride_b
        p_a += stride_a
    out_idx = tl.load(out_slots + i_n).to(tl.int64)
    if out_idx >= 0:
        tl.store(p_h + out_idx * stride_unit, b_h.to(h.dtype.element_ty), mask=mask_h)


def replay(cu_seqlens: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
           a_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor, slots: torch.Tensor,
           has_init: torch.Tensor, out_slots: torch.Tensor, tiled: bool) -> None:
    """k [L, T, H, K], v [L, T, HV, V], a, b [L, T, HV] (each token's row contiguous, tokens evenly strided),
    a_log, dt_bias [L, HV] f32, state [L, units, HV, V, K] f32 (units contiguous); the rows of `cu_seqlens`."""
    layers, tokens, heads, dk = k.shape
    hv, dv = v.shape[2], v.shape[3]
    rows = len(slots)
    if not (k.stride()[2:] == (dk, 1) and v.stride()[2:] == (dv, 1) and a.stride(2) == 1 and b.stride(2) == 1
            and state.stride()[2:] == (dv * dk, dk, 1) and a_log.is_contiguous() and dt_bias.is_contiguous()
            and tuple(a_log.shape) == tuple(dt_bias.shape) == (layers, hv)):
        raise ValueError("gated_delta_rule.layers: a token's rows, the state units and A_log / dt_bias [L, HV] must "
                         "be contiguous")
    if not rows or not tokens:
        return
    bk, bv = triton.next_power_of_2(dk), min(triton.next_power_of_2(dv), 32)   # the vendored kernel's tile
    _replay[(layers * rows * hv, triton.cdiv(dv, bv))](
        a_log, a, b, dt_bias, 1.0, 20.0, k, v, state, cu_seqlens, slots, has_init, out_slots, k.stride(1),
        v.stride(1), a.stride(1), b.stride(1), k.stride(0), v.stride(0), a.stride(0), b.stride(0), state.stride(0),
        state.stride(1), rows, H=heads, HV=hv, K=dk, V=dv, BK=bk, BV=bv, V_HEAD_TILED=tiled, num_warps=4,
        num_stages=3)
