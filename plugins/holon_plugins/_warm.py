"""Triton kernel variants compiled in parallel at a start (docs/dev/v1-draft-start.md D9 P0): a kernel's warm-up names
its variants as launch-free `.warmup` calls; these run under Triton's `AsyncCompileMode` over a pool of threads (its
compiles run outside the interpreter's lock for the most part: the backend's passes and ptxas), and each compiled
kernel's module is then loaded serially on the calling thread, before the start's free-memory read.

A library of the plugins distribution outside every plugin's directory, so no unit's `src` hashes it: it only
compiles what the kernels' own warm-ups name and shapes no output.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import torch
import triton

WIDTH = max(1, min(4, len(os.sched_getaffinity(0))))   # compile threads (8 were no faster, and held more host memory)


def compile_all(warmups: Iterable[Callable[[], object]]) -> list:
    """Compile every variant `warmups` name (each a launch-free `.warmup(…)` call), in parallel; their kernels."""
    # (ignore_errors: the mode's exit then always unsets it, where a failed compile left it set; `result` raises it)
    with ThreadPoolExecutor(WIDTH) as pool, triton.AsyncCompileMode(pool, ignore_errors=True):
        kernels = [w() for w in warmups]          # a FutureKernel each (or a cached kernel), finalized at the exit
    return [k.result() if hasattr(k, "result") else k for k in kernels]     # (a future's kernel; it raises a failure)


def warm(warmups: Iterable[Callable[[], object]]) -> None:
    """`compile_all`, then each kernel's module loaded (launching nothing)."""
    for kernel in compile_all(warmups):
        kernel[(1, 1, 1)]


class Background:
    """`compile_all` on a thread of its own from now (e.g. while the weights load), for the variants a kernel's build
    facts fix; `join` waits for it. A compile that fails here is left to the first-call warm, which compiles it again
    (and raises)."""

    def __init__(self, device: torch.device, warmups: list[Callable[[], object]]) -> None:
        index = device.index if device.index is not None else triton.runtime.driver.active.get_current_device()
        self._thread = threading.Thread(target=self._run, args=(index, warmups), daemon=True)
        self._thread.start()

    @staticmethod
    def _run(device: int, warmups: list[Callable[[], object]]) -> None:
        triton.runtime.driver.active.set_current_device(device)     # (a new thread's current device is the first)
        try:
            compile_all(warmups)
        except Exception:  # noqa: BLE001, S110 — the first-call warm compiles it again, and raises
            pass

    def join(self) -> None:
        self._thread.join()

    shutdown = join                             # (the engine's close: no compile outlives it, e.g. an in-process arm)
