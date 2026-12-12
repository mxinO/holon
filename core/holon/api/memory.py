"""Memory pools (design §6.1).

Plugins never allocate device memory directly: they request named pools while the model is built
(`BuildCtx.pool`); the core's ledger sizes and allocates every pool once weights are loaded. A pool's buffer is
stable for its lifetime, so captured graphs stay valid. Units are reference-counted by the core: `alloc` returns
units holding one reference, which the core releases.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    import torch

class OutOfUnits(RuntimeError):
    """Memory does not hold what was requested: a pool's units, a ledger's budget, a host pool (the engine's start
    fails with the kind "memory", which every retry of that configuration would repeat)."""


class Pool(Protocol):
    """A pool's buffer is `[segments, capacity, unit_bytes / segments]`: one unit is a chunk in every segment (e.g.
    one KV page in every layer, layer-major), so the core can copy units without knowing what they hold."""

    name: str
    unit_bytes: int
    segments: int                    # a unit is one chunk in each segment
    capacity: int
    num_free: int                    # units not allocated
    host: bool                       # in host memory (ABI 1.12): a host pool's, a host-placed state spec's
    tokens_per_unit: int | None      # a paged pool's tokens a unit (ABI 1.12); None: a fixed or fill pool

    def view(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """The whole pool buffer as a tensor; the owning unit decides the shape, which starts with
        (segments, capacity) when the pool is segmented. Valid until the pool's next materialize: a device pool's
        buffer, and a host-placed paged pool's, is replaced each time (the profile's freed before the final budget
        read). Hold the pool and take its view per use: a view kept across a materialize keeps the old memory and
        reads none of the new."""

    def alloc(self, n: int) -> np.ndarray: ...

    def device_view(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """A mapped host pool's buffer (`BuildCtx.pool(device="host", mapped=True)`) as a device tensor over the same
        memory, which kernels read and write in place across the bus (`view` is its host side); a device pool's, its
        buffer. Valid as `view`'s; made once a buffer and (dtype, shape), so taking it per step pays a lookup. The
        tensor is shared: never change its metadata in place (`set_`, `resize_`, `as_strided_`, `.data =`)."""

