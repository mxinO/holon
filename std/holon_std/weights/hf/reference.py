"""Reference dequantization of the `hf` layouts (docs/dev/m06-lowp.md D10): the oracle every provider of these layouts
is
scored against, itself cross-checked against each format owner's decoder (transformers, compressed-tensors, ModelOpt,
amd-quark, gguf-py on llama.cpp's repacks). Group and block sizes come from the parts' shapes, so a weight merged by
rows (D5) dequantizes as its units would; fp32 out, every product rounded once.
"""
from __future__ import annotations

import torch

# e2m1 code -> value: bit 3 the sign, bits 2..0 index the magnitudes (OCP MX v1.0; ModelOpt and compressed-tensors
# share the table). On the CPU whatever the device context at import: a build imports under a meta one.
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    device="cpu")


def dequantize(elem: str, parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """The fp32 [out, in] weight of one `<elem>/hf` tensor's parts (the dialects' normalized parts, D2):

    - `fp8_e4m3`: `weight` (e4m3 bits) · `scale` [out / bm, in / bn], one f32 multiplier per block.
    - `nvfp4`: `(e2m1(weight) · e4m3(scale)) · scale2`, a scale per 16 (`in / scale columns`) and one per tensor.
    - `mxfp4`: `e2m1(weight) · 2^(scale − 127)`, an e8m0 scale per 32.
    """
    w, s = parts["weight"], parts["scale"]
    if elem == "fp8_e4m3":
        rows, cols = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
        return w.view(torch.float8_e4m3fn).float() * s.float().repeat_interleave(rows, 0).repeat_interleave(cols, 1)
    codes = torch.stack((w & 0x0F, w >> 4), dim=-1).reshape(w.shape[0], -1)       # element 2i in the low nibble
    values = E2M1.to(w.device)[codes.long()]
    group = values.shape[1] // s.shape[1]
    if elem == "nvfp4":
        return values * s.view(torch.float8_e4m3fn).float().repeat_interleave(group, 1) * parts["scale2"].float()
    if elem == "mxfp4":
        return values * e8m0(s).repeat_interleave(group, 1)
    raise ValueError(f"no reference dequantization for {elem!r}/hf")


def e8m0(s: torch.Tensor) -> torch.Tensor:
    """2^(s − 127) in f32, exactly: the biased exponent placed in the f32 exponent field (s = 0 is the subnormal
    2^-127; 255, NaN, is refused at load)."""
    bits = torch.where(s > 0, s.int() << 23, torch.tensor(1 << 22, dtype=torch.int32, device=s.device))
    return bits.view(torch.float32)
