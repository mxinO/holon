"""Our Triton kernel for the chunked path's initial states: `state[units]` with zeros for the rows without has_init,
whose units are never read (a fresh sequence's unit holds whatever its last owner, or nothing, left). One launch where
`index_select` and `masked_fill_` were two, and the same bits."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024                    # elements of a unit per program


@triton.jit
def _gather(state_ptr, units_ptr, init_ptr, out_ptr, N, stride_u, BLOCK: tl.constexpr):
    r, b = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i = b * BLOCK + tl.arange(0, BLOCK)
    keep = tl.load(init_ptr + r) != 0
    unit = tl.load(units_ptr + r).to(tl.int64)
    x = tl.load(state_ptr + unit * stride_u + i, mask=(i < N) & keep, other=0.0)
    tl.store(out_ptr + r * N + i, x, mask=i < N)


def initial_states(state: torch.Tensor, units: torch.Tensor, has_init: torch.Tensor) -> torch.Tensor:
    """[R, *unit] in the state's dtype: row r's unit `state[units[r]]` if `has_init[r]`, else zeros (each unit
    contiguous; units and has_init 1-D, contiguous)."""
    if units.dim() != 1 or has_init.shape != units.shape or not (units.is_contiguous() and has_init.is_contiguous()):
        raise ValueError(f"initial_states: units {tuple(units.shape)} and has_init {tuple(has_init.shape)} must be "
                         "1-D, contiguous and of one length")
    out = torch.empty((len(units), *state.shape[1:]), dtype=state.dtype, device=state.device)
    n = out[0].numel() if len(units) else 0
    if n:
        _gather[(len(units), triton.cdiv(n, BLOCK))](state, units, has_init, out, n, state.stride(0), BLOCK)
    return out
