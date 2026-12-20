"""Per-architecture hooks of the golden recorder (`golden`): what a model needs beyond transformers' own forward,
kept out of the generic driver. A model type without an entry needs nothing."""
from __future__ import annotations

import importlib
import pathlib
from types import ModuleType

import torch

MODULES = {"qwen4_exp_text": ".qwen4exp", "glm5_next_text": ".glm5next",    # HF text model type -> its module
           "muse_glimmer_text": ".museglimmer"}
# GGUF architecture (`general.architecture`) -> its module: `GGUF_NAMES` (layer part -> HF parameter), `GGUF_FUSED`
# and `gguf_tensor(name, x, pending)`, for `gguf.hf_state` (a file of another architecture: the shared maps only); and
# optionally `gguf_rows(name, x, fields)` (a tensor's rows, or its q8_1 offsets, in HF's order)
GGUF_ARCHS = {"glm5-next": ".glm5next", "muse-glimmer": ".museglimmer"}


def _by_type(model_type: str) -> ModuleType | None:
    name = MODULES.get(model_type)
    return importlib.import_module(name, __package__) if name else None


def gguf_module(arch: str) -> ModuleType | None:
    """The module that maps GGUF architecture `arch`'s own tensors, if any."""
    name = GGUF_ARCHS.get(arch)
    return importlib.import_module(name, __package__) if name else None


def _module(model: torch.nn.Module) -> ModuleType | None:
    return _by_type(model.config.model_type)


def register(model_type: str) -> None:
    """Before an HF model of `model_type` is built: its module's `register` (e.g. a causal LM transformers lacks)."""
    m = _by_type(model_type)
    if m is not None and hasattr(m, "register"):
        m.register()


def prepare(model: torch.nn.Module, path: pathlib.Path | None, device: str, dtype: torch.dtype) -> dict:
    """Ready `model` (a skeleton or a loaded HF model; `path`: its GGUF, if any) for recording; returns the metadata
    its changes add (e.g. a documented deviation from HF)."""
    m = _module(model)
    return m.prepare(model, path, device, dtype) if m else {}


def kept_f32(model: torch.nn.Module) -> set[str]:
    """The parameters the architecture holds in float32 whatever the recording's dtype (e.g. a float32 head)."""
    m = _module(model)
    return m.kept_f32(model) if m and hasattr(m, "kept_f32") else set()


def final_norm(model: torch.nn.Module) -> torch.nn.Module:
    """The module between the last decoder layer and the head."""
    m = _module(model)
    return m.final_norm(model) if m and hasattr(m, "final_norm") else model.model.norm


def stand_in(model: torch.nn.Module, hidden: torch.Tensor):
    """What a decoder layer returns for `hidden` (the streamed driver's stand-in): the hidden states, or the
    architecture's own tuple."""
    m = _module(model)
    return m.stand_in(hidden) if m and hasattr(m, "stand_in") else hidden


def layer_out(model: torch.nn.Module, out) -> torch.Tensor:
    """A decoder layer's output hidden states (its own tuple's first, where it returns one)."""
    m = _module(model)
    return m.streams(out) if m and hasattr(m, "streams") else out
