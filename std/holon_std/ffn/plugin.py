from . import kernels, units
from . import reference as ref


class Plugin:
    def register(self, regs) -> None:
        regs.units.add("std.ffn.swiglu", units.SwiGLU)
        regs.units.add("std.ffn.gated_swiglu", units.GatedSwiGLU)
        regs.units.add("std.ffn.sum", units.Sum)
        regs.ops.add(kernels.SILU_MUL.split("@")[0], ref.silu_mul)
        regs.ops.add(kernels.SIGMOID_GATE.split("@")[0], ref.sigmoid_gate)
