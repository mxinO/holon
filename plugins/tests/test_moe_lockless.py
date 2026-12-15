"""The MoE model plugins' `lockless` answers (docs/dev/v1-draft-start.md D6): how a checkpoint larger than the card
serves without a lock, through each plugin's own wiring."""
import importlib

import pytest

OFFLOAD = "std.moe.offload@1"
GGUF_MOE = {"gguf": {"expert_count": 128}}


@pytest.mark.parametrize("module", ["qwen4_exp", "qwen3_moe", "glm5_next"])
def test_a_gguf_moe_larger_than_the_card_offloads_its_experts(module):
    """GGUF with experts: the offload store, noting the card's VRAM; the store already given: `{}` (served as
    given); another store, a dense checkpoint or another format: None (no answer)."""
    lockless = importlib.import_module(f"holon_plugins.models.{module}.plugin").Plugin().lockless
    options, note = lockless(GGUF_MOE, "gguf", {}, vram=24 * 2**30)
    assert options == {"moe.store": OFFLOAD} and "the GPU's 24 GiB caching the ones in use" in note
    assert lockless(GGUF_MOE, "gguf", {"moe.store": OFFLOAD, "x": "1"}, vram=24 * 2**30)[0] == {}
    assert lockless(GGUF_MOE, "gguf", {"moe.store": "std.moe.resident@1"}, vram=24 * 2**30) is None
    assert lockless({"gguf": {"expert_count": 0}}, "gguf", {}, vram=24 * 2**30) is None
    assert lockless({"gguf": {}}, "gguf", {}, vram=24 * 2**30) is None
    assert lockless(GGUF_MOE, "safetensors", {}, vram=24 * 2**30) is None
