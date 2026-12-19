from . import units


class Plugin:
    def register(self, regs) -> None:
        regs.units.add("std.blocks.prenorm", units.PreNorm)
        regs.units.add("std.blocks.sandwich", units.Sandwich)
