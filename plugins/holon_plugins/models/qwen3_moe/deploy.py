"""How `holon serve` fits a Qwen3 MoE checkpoint to a machine: `lockless`, how one larger than the card serves without
a lock (its experts offloaded, docs/dev/v1-draft-start.md D6)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

OFFLOAD = "std.moe.offload@1"     # the expert store that offloads to host memory (std.moe's)


def lockless(cfg: Mapping[str, Any], source: str, options: Mapping[str, object], *, vram: int
             ) -> tuple[dict[str, str], str] | None:
    """`holon serve` of a checkpoint larger than the card's VRAM with no lock (or below its lock, as the fallback):
    the routed experts offloaded to host memory (`std.moe.offload@1`, which serves GGUF files' experts), unless the
    options already name that store; None for another store, a checkpoint without experts or another format."""
    if source != "gguf" or not cfg.get("gguf", {}).get("expert_count") or options.get("moe.store", OFFLOAD) != OFFLOAD:
        return None
    return {} if "moe.store" in options else {"moe.store": OFFLOAD}, (
        f"the routed experts in host memory, the GPU's {vram / 2**30:.0f} GiB caching the ones in use (slower than "
        "a lock tuned for this card: `holon_tools tune` makes one)")
