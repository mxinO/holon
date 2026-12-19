"""Holon's in-process engine (the checkout the bench belongs to; `run.py` puts it first on the path).
`HOLON_ENGINE_ARGS` adds engine flags, as for `holon serve` (e.g. `--no-prefix-cache`); the host memory is
`holon serve`'s budget unless `--host-memory` is given (`config`)."""
from __future__ import annotations

import argparse
import dataclasses
import os
import shlex

from driver import Delta
from holon.api import SamplingParams
from holon.core import platform
from holon.core.cli import engine_config, engine_flags, host_budget
from holon.core.engine import Engine, EngineConfig

PACKAGES = ("torch", "triton", "flashinfer-python")


def config(model: str, argv: list[str]) -> EngineConfig:
    """The EngineConfig of `argv` (engine flags, as for `holon serve`) with `holon serve`'s host memory budget
    (`cli.host_budget`, docs/dev/v1-auto-config.md D1) unless `--host-memory` is given: in process nothing else derives
    it, and a host pool (e.g. `rows.place=token_embd:host`) needs one."""
    flags = argparse.ArgumentParser()
    engine_flags(flags)
    flags.set_defaults(host_memory=None)                    # (whether it was given)
    args = flags.parse_args(argv)
    budget = host_budget({} if args.host_memory is None else {"host_memory": args.host_memory})
    args.host_memory = args.host_memory if budget is None else budget
    return engine_config(model, args)


class Backend:
    def __init__(self, model: str, max_batch: int, max_model_len: int, max_step_tokens: int, *,
                 temperature: float = 0.0) -> None:
        cfg = config(model, shlex.split(os.environ.get("HOLON_ENGINE_ARGS", "")))
        self.engine = Engine(dataclasses.replace(cfg, max_seqs=max_batch, max_model_len=max_model_len,
                                                 max_step_tokens=max_step_tokens))
        self._rids: dict[str, int] = {}
        self.temperature = temperature

    def add(self, rid: int, prompt: list[int], max_tokens: int) -> None:
        params = SamplingParams(temperature=self.temperature, max_tokens=max_tokens, ignore_eos=True)
        self._rids[self.engine.add(prompt, params)] = rid

    def step(self) -> list[Delta]:
        out = []
        for d in self.engine.step():
            done = d.finish_reason is not None
            out.append((self._rids.pop(d.rid) if done else self._rids[d.rid], d.token_ids, done))
        return out

    def has_work(self) -> bool:
        return self.engine.has_work()

    def stats(self) -> dict[str, int]:
        """Counters (the worker reports each trace's increase): prefix hits, mixed steps, preemptions, drafts, dropped
        checkpoint publishes and a state tier's counts."""
        return {k: v for k, v in self.engine.stats().items()
                if k in ("prefix_tokens_saved", "mixed_steps", "preemptions", "dropped_publishes")
                or k.startswith(("spec_", "std.state_tier."))}

    def info(self) -> dict:
        pools = [p for p in self.engine.ledger.pools.values() if p.tokens_per_unit]
        cfg = {k: v for k, v in dataclasses.asdict(self.engine.cfg).items() if k != "model"}
        return {"config": cfg,
                "fingerprint": platform.fingerprint(self.engine.device).cls,
                "kv_tokens": min(p.capacity * p.tokens_per_unit for p in pools) if pools else None}
