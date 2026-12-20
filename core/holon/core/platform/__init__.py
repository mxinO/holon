"""Device abstraction (design §8). The only place in the core allowed to touch `torch.cuda` (invariant 6)."""
from __future__ import annotations

import contextlib
import gc
import mmap
import os
import pathlib
import re
import time
import types
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch

from holon.api import Fingerprint

# CPU tiers by machine, best first: prebuilt compiler flag sets (never `-march=native`); a host's is the best whose
# flags its CPU lists.
CPU_TIERS = {"x86_64": (("x86-avx512", frozenset({"avx512f", "avx512bw", "avx512dq", "avx512vl", "avx2", "fma",
                                                    "f16c"})),
                        ("x86-avx2", frozenset({"avx2", "fma", "f16c"})),
                        ("x86", frozenset())),
             "aarch64": (("arm64", frozenset()),)}
OutOfMemory = torch.OutOfMemoryError     # a device allocation that does not fit (a start failing so: kind "memory")


def fingerprint(device: torch.device) -> Fingerprint:
    """Static facts of `device`; the GPU class is the product name without vendor words, e.g. "rtx-5090"."""
    toolchain = f"cu{(torch.version.cuda or 'none').replace('.', '')}-torch{'.'.join(torch.__version__.split('.')[:2])}"
    if device.type != "cuda":
        return Fingerprint(gpu="cpu", sm=0, vram_gib=0, toolchain=toolchain, cpu_isa=cpu_tier())
    p = torch.cuda.get_device_properties(device)
    words = [w for w in re.split(r"[\s_]+", p.name.lower()) if w not in ("nvidia", "geforce")]
    return Fingerprint(gpu="-".join(words), sm=10 * p.major + p.minor, vram_gib=round(p.total_memory / 2**30),
                       toolchain=toolchain, num_sms=p.multi_processor_count, cpu_isa=cpu_tier())


def cpu_tier(machine: str | None = None, flags: set[str] | None = None) -> str:
    """The best of `CPU_TIERS` this host's CPU runs (the kernel's flag list); "" for an unknown machine."""
    if flags is None:
        try:
            with open("/proc/cpuinfo") as f:          # x86's "flags", arm's "Features"
                line = next((ln for ln in f if ln.startswith(("flags", "Features"))), "")
            flags = set(line.partition(":")[2].split())
        except OSError:
            flags = set()
    return next((name for name, need in CPU_TIERS.get(machine or os.uname().machine, ()) if need <= flags), "")


def pin_loop(core: int) -> None:
    """Run the calling thread, the engine loop, on CPU `core` only (e.g. one no CPU worker spins on); threads it starts
    later (torch's CPU pool, if it starts one) inherit that."""
    os.sched_setaffinity(0, {core})


def visible_sms() -> list[int]:
    """The SMs of the visible CUDA devices, each once, e.g. [86, 120] (none without CUDA)."""
    if not torch.cuda.is_available():
        return []
    return sorted({10 * a + b for a, b in map(torch.cuda.get_device_capability, range(torch.cuda.device_count()))})


def _cuda(device: torch.device, what: str) -> None:
    if device.type != "cuda":
        raise ValueError(f"{what} is only measured on CUDA devices (device {device}); configure it explicitly")


def configure_allocator(device: torch.device) -> None:
    """Expandable segments: freed memory is reused across allocation sizes, so long-running mixes of large prefill
    activations and graph pools do not fragment the budget the ledger computed. Set in process (a launcher's
    PYTORCH_CUDA_ALLOC_CONF works too) and checked here, as torch offers no getter and its API for it is private: a
    probe larger than any hole of the process's earlier segments must land in an expandable one. Memory a caller
    allocated before the engine keeps its segments, and a small pool may take a hole in one: memory the ledger
    counted as used, so no fragmentation of its budget."""
    if device.type != "cuda":
        return
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    index = device.index if device.index is not None else torch.cuda.current_device()
    hole = 0                    # a run of blocks not held: free, or pending a free the probe's malloc completes
    for s in torch.cuda.memory_snapshot():
        if s["device"] == index and not s.get("is_expandable"):
            run = 0
            for b in s["blocks"]:                          # (in address order)
                run = 0 if b["state"] == "active_allocated" else run + b["size"]
                hole = max(hole, run)
    try:
        probe = torch.empty(hole + (2 << 20), dtype=torch.uint8, device=device)
    except torch.OutOfMemoryError as e:
        raise RuntimeError(f"checking the CUDA allocator setting needs {(hole >> 20) + 2} MiB past the largest hole "
                           "in CUDA memory allocated before the engine; free that memory (torch.cuda.empty_cache() "
                           "after releasing its tensors) or set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                           "before it is allocated") from e
    address = probe.data_ptr()
    expandable = next(s for s in torch.cuda.memory_snapshot()
                      if s["address"] <= address < s["address"] + s["total_size"]).get("is_expandable")
    del probe
    if not expandable:
        raise RuntimeError("could not enable expandable CUDA allocator segments, which the engine requires (the "
                           "ledger's budget assumes no fragmentation): this platform has no CUDA virtual memory "
                           "support")


def jit_cache() -> tuple[pathlib.Path, str] | None:
    """The directory the kernels' JIT compiler (Triton) keeps compiled kernels in, by its own setting, and what besides
    a kernel's source its cache keys hold (its build's hash and the environment variables that invalidate it); None
    where it is not installed."""
    try:
        import triton
        from triton._C.libtriton import get_cache_invalidating_env_vars
        from triton.runtime.cache import triton_key
        env = sorted(get_cache_invalidating_env_vars().items())
        return pathlib.Path(triton.knobs.cache.dir), f"{triton_key()} {env}"
    except (ImportError, AttributeError):                # (another Triton: no marker, every start warms up)
        return None


def jit_entries(path: pathlib.Path) -> set[str]:
    """What a JIT cache directory holds: a compile adds an entry."""
    return set(os.listdir(path)) if path.is_dir() else set()


@contextlib.contextmanager
def jit_kernels(source: Any = None) -> Iterator[tuple[set, set]]:
    """The JIT compiler's (Triton's) kernels launched and those loaded inside the block, by their loaded function
    (each variant is one): its hooks are in a process-global chain, so they are added for the block only (no launch
    outside it pays for them, and engines never stack them). `source`: the chains (Triton's runtime knobs; a test's
    own); empty sets where it is not installed."""
    launched, loaded = set(), set()
    if source is None:
        with contextlib.suppress(ImportError):
            from triton import knobs
            source = knobs.runtime
    hooks = ((source.launch_enter_hook, lambda meta: launched.add(meta.get()["function"])),
             (source.kernel_load_end_hook, lambda module, function, *_: loaded.add(function))) if source else ()
    for chain, hook in hooks:
        chain.add(hook)
    try:
        yield launched, loaded
    finally:
        for chain, hook in hooks:
            chain.remove(hook)


def free_memory(device: torch.device) -> int:
    """Bytes free on `device` after returning cached allocator blocks to the driver."""
    _cuda(device, "free memory")
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info(device)[0]


def peak_memory(device: torch.device, fn: Callable[[], object]) -> int:
    """Peak bytes `fn()` takes on `device` beyond what it held before: its allocations' peak, or what the caching
    allocator maps for them where that is more — its segments' rounding and the holes its blocks leave (allocations
    alone left an RTX 5090 at --memory-fraction 0.99 with 3 MiB free after 32K-token steps). It returns cached,
    unused blocks to the driver first, as `held_memory` does, so the growth is measured from a clean cache."""
    _cuda(device, "peak memory")
    synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    fn()
    synchronize(device)
    grown = torch.cuda.max_memory_reserved(device) - reserved
    return max(torch.cuda.max_memory_allocated(device) - allocated, grown)


def gpu_shared(device: torch.device) -> str | None:
    """Why other clients may grow on `device` after the start ("" if none seen; None: unknown, without NVML as on
    arm64): it drives a display, or a process visible in this PID namespace, not this engine nor its parent, holds
    memory on it."""
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(device).uuid}")
        if pynvml.nvmlDeviceGetDisplayActive(gpu):
            return "drives a display"
        pids = {p.pid for f in (pynvml.nvmlDeviceGetComputeRunningProcesses,
                                pynvml.nvmlDeviceGetGraphicsRunningProcesses) for p in f(gpu)}
    except Exception:  # noqa: BLE001 — no NVML or no answer
        return None
    others = sorted(p for p in pids - {os.getpid(), os.getppid()} if os.path.exists(f"/proc/{p}"))
    return f"processes {others} use it" if others else ""


def host_ram(proc: str = "/proc", cgroup: str = "/sys/fs/cgroup") -> tuple[int, int, str]:
    """(available, total, what limits it): the lesser of `MemAvailable` and, for this process's cgroup (v2) and each
    ancestor with a limit, the limit less what it holds besides clean file pages; total the lesser of `MemTotal` and
    the lowest limit (docs/dev/v1-auto-config.md D1). Under cgroup v1, `MemAvailable` alone."""
    info = {k: int(v.split()[0]) << 10 for k, v in (ln.split(":", 1) for ln in _read(f"{proc}/meminfo").splitlines())}
    available, total, why = info["MemAvailable"], info["MemTotal"], "meminfo"
    groups, own = _cgroup(proc, cgroup)
    if ":memory:" in groups:
        return available, total, "meminfo; cgroup v1 limits not read: --host-memory sets them"
    root, found = pathlib.Path(cgroup), (available, total, why)
    try:
        for d in (own, *own.parents):
            if limits := [int(v) for f in ("max", "high")
                          if (v := _read(d / f"memory.{f}").strip()) not in ("", "max")]:
                stat = {k: int(v) for k, v in (ln.split() for ln in _read(d / "memory.stat").splitlines())}
                free = min(limits) - int(_read(d / "memory.current")) + sum(stat.get(k, 0) * s for k, s in (
                    ("active_file", 1), ("inactive_file", 1), ("file_dirty", -1), ("file_writeback", -1)))
                binds = free < found[0]
                found = (max(0, min(found[0], free)), min(found[1], *limits),
                         f"cgroup /{d.relative_to(root)}" if binds else found[2])
            if d == root:
                break
    except (OSError, ValueError) as e:             # unreadable: what meminfo says, and why
        return available, total, f"meminfo; cgroup not read ({e}): --host-memory sets a limit"
    return found


def oom_kills(proc: str = "/proc", cgroup: str = "/sys/fs/cgroup") -> int | None:
    """Processes the OOM killer has killed in this process's cgroup and below (v2 `memory.events`, v1
    `memory.oom_control`); None where neither can be read."""
    groups, own = _cgroup(proc, cgroup)
    v1 = next((ln.split(":", 2)[2] for ln in groups.splitlines() if ":memory:" in ln), None)
    mount = pathlib.Path(cgroup, "memory")                     # (v1, cgroupns=host: a container's is the mount's root)
    v1 = v1 if v1 is None else p if (p := mount / v1.lstrip("/")).is_dir() else mount
    with contextlib.suppress(OSError, ValueError):
        text = _read(v1 / "memory.oom_control" if v1 is not None else own / "memory.events")
        return next((int(ln.split()[1]) for ln in text.splitlines() if ln.startswith("oom_kill ")), None)
    return None


def _cgroup(proc: str, cgroup: str) -> tuple[str, pathlib.Path]:
    """`/proc/self/cgroup` and this process's cgroup (v2) directory: a container's own cgroup is its mount's root."""
    groups, root = _read(f"{proc}/self/cgroup"), pathlib.Path(cgroup)
    path = root / next((ln[3:].lstrip("/") for ln in groups.splitlines() if ln.startswith("0::")), "")
    return groups, path if path.is_dir() else root


def _read(f) -> str:
    return pathlib.Path(f).read_text() if os.path.exists(f) else ""


def host_headroom(total: int) -> int:
    """Host memory kept free of pinned pools: what grows after the start (worker processes, the frontend, a desktop)."""
    return max(6 << 30, total // 20)


def held_memory(device: torch.device, fn: Callable[[], object]) -> int:
    """Bytes `fn()`'s result holds on `device` that a free-memory read after it is dropped does not show: what dropping
    it gives back, in the allocator (e.g. a CUDA-graph pool) and outside it (e.g. graph execs). What `fn` leaves in use
    for good is not counted, as that read sees it: kernel code it loaded, workspaces, and the exec memory the driver
    keeps after graphs are destroyed to serve the next ones (docs/dev/v1-graph-mem.md D1)."""
    _cuda(device, "held memory")
    synchronize(device)
    torch.cuda.empty_cache()
    held = fn()
    synchronize(device)
    torch.cuda.empty_cache()                 # only what `held` keeps (live graph pools are not released)
    reserved, free = torch.cuda.memory_reserved(device), torch.cuda.mem_get_info(device)[0]
    del held
    gc.collect()                             # (a cycle holding a capture-time tensor would hold its segment)
    synchronize(device)
    torch.cuda.empty_cache()
    pool = reserved - torch.cuda.memory_reserved(device)
    return pool + max(torch.cuda.mem_get_info(device)[0] - free - pool, 0)


def loaded_memory(device: torch.device, fn: Callable[[], object]) -> int:
    """Bytes `fn()` leaves taken on `device` outside the caching allocator: the free-memory drop across it less what
    the allocator grew by (tensors it keeps) — the code of the kernel modules it loaded and the driver's memory. Both
    reads follow `free_memory`'s return of cached, unused blocks."""
    free, reserved = free_memory(device), torch.cuda.memory_reserved(device)
    fn()
    return max(0, free - free_memory(device) - (torch.cuda.memory_reserved(device) - reserved))


def release_cache(device: torch.device) -> None:
    """Return cached, unused allocator blocks to the driver."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def allocated_memory(device: torch.device) -> int | None:
    """Bytes the caching allocator has handed out on `device` (`BuildCtx.allocated`); None off CUDA."""
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else None


def pinned_empty(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Host staging memory for `device`: page-locked for CUDA (async copies need it), plain memory otherwise."""
    return torch.empty(n, dtype=dtype, pin_memory=device.type == "cuda")


def host_memory(nbytes: int, device: torch.device, mapped: bool) -> torch.Tensor:
    """Exactly `nbytes` of host memory in whole pages (an anonymous map), page-locked for CUDA by registering it — not
    torch's pinned allocator, which rounds up to a power of two —, with `mapped` also addressable by kernels
    (`device_alias`). Plain memory off CUDA. It is unregistered and unmapped with the last tensor viewing it. The map is
    private (never shared with a child process). On CUDA its pages are faulted in first (`_fault_in`), as transparent
    huge pages where they come cheaply: the link reads them faster, kernels' zero-copy reads ≈ 4% and copy-engine DMA
    ≈ 13% on an RTX 5090, and they page-lock 4× faster (0.06 s per GiB there, 0.26 with 4 KiB pages; FN §23.6)."""
    region = _Pinned(-1, nbytes, flags=mmap.MAP_PRIVATE)                # anonymous: fileno -1
    out = torch.frombuffer(region, dtype=torch.uint8)                    # its views keep the map alive
    if device.type == "cuda":
        _fault_in(region, out)
        _check(torch.cuda.cudart().cudaHostRegister(out.data_ptr(), nbytes, 1 | 2 * mapped),  # portable, mapped
               "cudaHostRegister")
        region.registered = out.data_ptr()
    return out


_HUGE_CHUNK = 64 << 20      # bytes faulted in at a time while huge pages come cheaply
_HUGE_SLOW = 1.0, 1.0       # (s per GiB, s): faulting slower than that, so the kernel is compacting (4 KiB pages
                            # fault in at ≈ 0.3 s per GiB), ends huge pages for the rest of a map


def _fault_in(region: mmap.mmap, out: torch.Tensor) -> None:
    """Fault a fresh map's pages in by writing them, as huge pages (`MADV_HUGEPAGE`) while the time spent stays within
    `_HUGE_SLOW`; the rest of the map is then left to 4 KiB pages (`MADV_NOHUGEPAGE`), which registering faults in.
    Registering a map not faulted in first stalls where memory is fragmented and THP defragments on fault (`defrag`
    `madvise` or `always`): a long-term pin's huge pages come from unmovable memory, whose compaction fails (7–20 s per
    GiB measured, against 0.1 by plain faults of huge pages); plain faults stall too once no free huge page is left
    (17 s per GiB; docs/dev/v1-serve-fixes.md, bug 1)."""
    region.madvise(mmap.MADV_HUGEPAGE)
    per_gib, grace = _HUGE_SLOW
    began = time.perf_counter()
    for start in range(0, len(out), _HUGE_CHUNK):
        out[start:start + _HUGE_CHUNK:mmap.PAGESIZE].zero_()           # one write a page faults it in
        done = min(start + _HUGE_CHUNK, len(out))
        if time.perf_counter() - began > per_gib * done / 2**30 + grace:
            if done < len(out):
                region.madvise(mmap.MADV_NOHUGEPAGE, done)
            return


class _Pinned(mmap.mmap):
    """An anonymous map that unregisters itself before it is unmapped."""

    registered: int | None = None

    def __del__(self) -> None:
        if self.registered is None:
            return
        try:
            err = int(torch.cuda.cudart().cudaHostUnregister(self.registered))
        except Exception:  # noqa: BLE001 — the interpreter is shutting down: the process's memory goes with it
            return
        if err not in _CUDA_GONE:
            _check(err, "cudaHostUnregister")


_CUDA_GONE = (0, 4, 709)     # success, cudaErrorCudartUnloading, cudaErrorContextIsDestroyed (CUDA shut down first)


def device_alias(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """`host_memory(…, mapped=True)` as a tensor on `device` over the same bytes (unified addressing: registered
    memory has its host address on the device); `t` itself off CUDA."""
    if device.type != "cuda":
        return t
    view = types.SimpleNamespace(host=t, __cuda_array_interface__={   # (one class: a class made per call outlived
        "shape": (t.numel(),), "typestr": "|u1", "data": (t.data_ptr(), False), "version": 3})   # its last alias)
    alias = torch.as_tensor(view, device=device)                # keeps `view`, which keeps the host memory
    if alias.data_ptr() != t.data_ptr():          # not the current device: torch copied instead
        raise RuntimeError(f"no alias of host memory on {device} (make it the current device)")
    return alias


def _check(err: object, what: str) -> None:
    if int(err):
        raise RuntimeError(f"{what}: {torch.cuda.cudart().cudaGetErrorString(err)}")


class Event:
    """Orders host work after device work: `record()` in stream order, `synchronize()` waits for it on the host,
    `wait()` makes work enqueued next on the current stream wait for it on the device."""

    def __init__(self, device: torch.device) -> None:
        self._event = torch.cuda.Event() if device.type == "cuda" else None

    def record(self) -> None:
        if self._event is not None:
            self._event.record()

    def synchronize(self) -> None:
        if self._event is not None:
            self._event.synchronize()

    def wait(self) -> None:
        if self._event is not None:
            torch.cuda.current_stream().wait_event(self._event)


class Stream:
    """A stream beside the step's (the core's copies); off CUDA, work runs at once, in order."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None

    def run(self, fn: Callable[[], object], after: Sequence[Event] = ()) -> Event:
        """Enqueue `fn()`'s device work on this stream, after `after`; the event recorded once it is done."""
        done = Event(self.device)
        if self._stream is None:
            fn()
            return done
        with torch.cuda.stream(self._stream):
            for event in after:
                event.wait()
            fn()
            done.record()
        return done


class no_host_sync:  # noqa: N801 — used as a context manager
    """Make any implicit device→host synchronization an error inside the block (CUDA only; a test tripwire)."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"

    def __enter__(self) -> None:
        if self.cuda:
            torch.cuda.set_sync_debug_mode("error")

    def __exit__(self, *exc: object) -> None:
        if self.cuda:
            torch.cuda.set_sync_debug_mode("default")


class Graphs:
    """Captured CUDA graphs by key, sharing one memory pool. `capture` runs its function once eagerly (a warm-up:
    kernel compilation, allocator growth), then captures it; `replay` replays it. Outputs live in the shared pool, so
    read them before the next replay. Captures run on `stream` (default: one from torch's per-device pool), their
    warm-ups too: what a library creates once per stream (a cuBLAS workspace) is then made by a warm-up, outside any
    graph pool — made inside one, it would hold that pool's segment for good, past the graphs' price
    (docs/dev/v1-graph-mem.md D1). Graphs that replace others (the start's, the profile's) pass theirs on, so nothing is
    made again. The graphs use what the warm-ups made for as long as they live: a warm-up's allocation must be kept as
    long, or freed only after the default stream waits for the capture stream (expandable segments unmap a freed
    block after its own stream only)."""

    def __init__(self, device: torch.device, stream: torch.cuda.Stream | None = None) -> None:
        self._graphs: dict[object, tuple[torch.cuda.CUDAGraph, object]] = {}
        self._pool = torch.cuda.graph_pool_handle()
        self.stream = stream if stream is not None else torch.cuda.Stream(device)

    def __len__(self) -> int:
        return len(self._graphs)

    def __contains__(self, key: object) -> bool:
        return key in self._graphs

    def capture(self, key: object, fn: Callable[[], object], keep: bool = True) -> object:
        """Capture `fn` under `key`, replay it once (capturing runs nothing: its outputs then hold its values, and the
        graph is uploaded now) and return its outputs; `keep` False: `replay` returns None, and their memory goes back
        to the pool for later captures once the caller drops them."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            fn()
        torch.cuda.current_stream().wait_stream(self.stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=self.stream):
            out = fn()
        graph.replay()
        self._graphs[key] = (graph, out if keep else None)
        return out

    def replay(self, key: object) -> object:
        graph, out = self._graphs[key]
        graph.replay()
        return out
