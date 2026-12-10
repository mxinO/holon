# v1 — Serve fixes: four open items of the Qwen4-35B-A3B evals

Status: **built; one lock round with the 0.3.0 version bump: all 31 locks advanced, each snapshot trace
byte-identical over three runs (RTX 5080: 10, RTX 5090: 7, RTX 4090: 9, RTX 3090: 5).**

Four items from `docs/dev/v1-qwen4-evals.md` §10. Each has its cause, its evidence, its fix and a test that fails
before the fix and passes after it. Bugs 1 to 3 change core (`holon.core.platform`, `holon.core.plans`,
`holon.api.Lock` with plugin ABI 1.10, `holon.core.ipc`, `holon.core.cli`); bug 4 is in the HTTP frontend plugin.

## Bug 1. A start under load took ≈ 10 minutes

**Cause.** `platform.host_memory` page-locks each host pool. It mapped the pool, asked for transparent huge pages
(`MADV_HUGEPAGE`) and called `cudaHostRegister`, which faults the pages in. The register is a long-term pin, and the
kernel allocates its pages as unmovable memory. On a host where THP defragments on fault (`defrag` = `madvise` or
`always`) and memory is fragmented, each of those huge-page faults compacts memory synchronously, and the compaction
fails. Faults outside a pin get huge pages at once while free ones exist, but they stall too once those run out.

**Evidence.** A microbenchmark on a host with THP `enabled = madvise`, `defrag = madvise` and fragmented memory. It
maps N GiB fresh and page-locks it in four ways, with `/proc/vmstat` read
around each:
- `thp`: as main did;
- `thp-touch`: `MADV_HUGEPAGE`, then a write to each page, then the register;
- `nothp`: `MADV_NOHUGEPAGE`, then the register;
- `plain`: no advice, then the register.

| Run | Mode | GiB | Time | s per GiB | Huge pages | `/proc/vmstat` change |
|---|---|---|---|---|---|---|
| 1 | `thp` | 4 | 82.1 s | **20.5** | 4.0 GiB | 1,608 compaction stalls, all failed; 804 direct reclaims |
| 1 | `thp-touch` | 4 | 1.27 s | 0.32 | 4.0 GiB | 22 compaction stalls, in the first 256 MiB |
| 1 | `nothp` | 4 | 1.42 s | 0.36 | 0 | none |
| 1 | `plain` | 4 | 1.55 s | 0.39 | 0 | none |
| 2 | `thp` | 2 | 15.4 s | **7.7** | 2.0 GiB | 306 compaction stalls, all failed; 153 direct reclaims |
| 2 | `thp-touch` | 2 | 0.23 s | 0.11 | 2.0 GiB | huge-page faults only |
| 2 | `thp-touch` | 11 | 186.7 s | **17.0** | 5.8 GiB | 9,101 compaction stalls; 2,647 faults fell back to 4 KiB |
| 2 | `nothp` | 11 | 4.08 s | 0.37 | 0 | none |

In run 2's 11 GiB `thp-touch`, the first 4.5 GiB faulted in at 0.01 s per 256 MiB. After that, free huge pages ran out
and each 256 MiB took 4 to 16 s. In a real start on main (Qwen4-35B-A3B from the RTX 5080's offload lock, on an RTX
PRO 6000 of the same host), the PLE table's 10.7 GiB pool took 292 s to page-lock; the start's 8 host pools, 31.4 GiB,
took 1,424 s (below). The supervisor's 600 s start timeout stopped such a start on the first try here, as in the
evals, whose profile measured 37 s per GiB.

**Fix.** `host_memory` faults the pages in itself before registering them (`platform._fault_in`). It writes one byte
per page, 64 MiB at a time, under `MADV_HUGEPAGE`. When the time spent passes 1 s per GiB faulted plus 1 s, the kernel
is compacting (4 KiB pages fault in at ≈ 0.3–0.4 s per GiB). The rest of the map is then marked `MADV_NOHUGEPAGE`, and
the register faults it in as 4 KiB pages, which never stall. A host whose huge pages come cheaply keeps them all and
their faster link reads (FN §23.6). There is no THP setting to read and no flag.

**Measured.** Starts of the same lock on the same host and GPU, alternating main's `host_memory` and the fix's (both
on main's core otherwise, the start timeout raised so main's start can finish). Time to "engine ready":

| Run | `host_memory` | Engine ready | Page-locking 31.4 GiB | Process huge pages | Compaction stalls (failed) | Direct reclaims |
|---|---|---|---|---|---|---|
| 1 | main | 1,495 s | 1,424 s | 5.9 GiB | 39,966 (39,962) | 13,695 |
| 2 | fix | **86 s** | **26.6 s** | 2.1 GiB | 1,951 (1,852) | 858 |
| 3 | main | 1,647 s | 1,581 s | 6.1 GiB | 45,585 (45,583) | 16,591 |
| 4 | fix | **98 s** | **30.4 s** | 6.1 GiB | 528 (528) | 178 |

The `/proc/vmstat` counters are the whole host's over each start (direct reclaims: `allocstall_normal` and
`allocstall_movable`); huge pages are the process's `AnonHugePages` after its last pool (≈ 0.3 GiB of it from before the
pools). Page-locking is ≈ 50× faster and a start ≈ 17× shorter; the rest of a start (59–71 s: reading the model,
building the engine) is unchanged.

**Test.** `core/tests/test_seams.py::test_host_memory_is_registered_exactly_and_unregistered_with_its_last_view`
forces the budget to zero and a 4 KiB chunk. It then reads `/proc/self/smaps` as the register is called: the first page
is faulted in under `hg` (huge pages asked) and the rest of the map is `nh`. It runs on CPU, with the register faked.

## Bug 2. An RTX PRO 6000 borrowed the RTX 5080's offload lock

**Cause.** `plans.nearest_class` ranked another GPU's locks by the same SM, then the same toolchain, and took the
first in name order on a tie. An RTX PRO 6000 (SM 120, 96 GB) with no lock of its own tied the RTX 5080's lock (SM 120,
16 GB, experts offloaded) with the RTX 5090's (SM 120, 32 GB, every expert resident), and took the RTX 5080's.

**Fix.** A lock records its class's VRAM (`Lock.vram_gib`, written by `holon_tools.propagate` from the fingerprint;
0 in older locks: not recorded). Among other GPUs' locks, the rank is the same SM, then a lock whose VRAM fits in this
card's, then the nearest VRAM, then the same toolchain. The field is in `holon.api`, so the plugin ABI is 1.10. It is
not part of `plan_id`: a lock round writes it into every lock and still advances them on identical snapshot traces.
Until that round, locks record 0 and the order is as before. The round recorded what the cards report, rounded:
16 GiB for the RTX 5080, 31 for the RTX 5090, 22 for the RTX 4090 and 24 for the RTX 3090; an RTX PRO 6000 (96)
now borrows the RTX 5090's locks.

**Test.** `tools/tests/test_locks.py::test_nearest_class_borrows_the_class_that_fits_nearest`, with RTX 5080, RTX 5090
and RTX 4090 locks and an unknown card: SM 120 with 96 GiB takes the RTX 5090's (main: the RTX 5080's), SM 120 with
24 GiB the RTX 5080's, SM 89 with 16 GiB the RTX 4090's (same SM first), and SM 86 with 24 GiB the RTX 4090's (it fits;
the RTX 5090's does not).

## Bug 3. A stop during the engine's start left the engine running

**Cause.** The engine is a child process. While it starts, nothing talks to it, and two paths lost it:
- **SIGTERM** (`kill`, systemd, docker). Python's default ends the launcher at once, so its `finally` blocks, which stop
  the engine, never ran. The engine was re-parented and kept building, holding the GPU and its pinned memory
  (21.5 GiB of GPU memory for Qwen3-0.6B). The engine checks for its launcher only once serving,
  and a ready engine blocks on its first send while no launcher reads it.
- **SIGKILL** or a crash of the launcher: nothing runs, the same result.

SIGINT (Ctrl-C) during the start already stopped the engine: asyncio cancels the main task, and the `finally` blocks
run.

**Fix.**
- `holon serve` handles SIGTERM as it does SIGINT (asyncio's handler, which cancels the main task), so the same
  `finally` blocks stop the engine. With SIGINT ignored, as in a background job, SIGTERM raises `KeyboardInterrupt`.
  The previous handler is restored after `asyncio.run`.
- `ipc.serve` asks the kernel to SIGKILL the engine when its launcher exits (`prctl(PR_SET_PDEATHSIG)`), from its first
  line until it reports ready. After that it clears the signal and keeps its own check, which shuts the engine down
  cleanly. The launcher is identified by its pid, so an engine whose launcher exited before the `prctl` exits at once.
  The signal follows the thread that started the engine, not the process: a caller starting an engine from a
  short-lived thread would see it killed when that thread exits during the start. `launch` runs on the event
  loop's thread (`holon serve`, the supervisor), which lives as long as the launcher.

**Measured** (Qwen3-0.6B, `holon serve` on an RTX A5000, signal sent 3 s into the engine's start, the process tree
checked 15 s later):

| Signal | main | fix |
|---|---|---|
| SIGTERM during the start | launcher gone; engine alive, re-parented, holding GPU memory | both gone |
| SIGINT during the start | both gone | both gone |

While serving, uvicorn handles SIGTERM itself; with the fix, a SIGTERM 60 s into serving still stops both cleanly
(its cleanup runs, no traceback, no socket directory left; as with Ctrl-C, the engine is stopped, not drained).

**Test.** `plugins/tests/test_ipc.py::test_an_engine_dies_with_a_launcher_killed_while_it_starts` starts an engine
whose factory sleeps, SIGKILLs its launcher, and expects the engine gone within 10 s (12–18 s with the spawn; marked
`slow`). On main, the engine keeps running.

## Bug 4. No reasoning token count

**Cause.** The chat usage had no `completion_tokens_details`, and Responses' usage had no `output_tokens_details`.

**Fix.** The HTTP frontend counts the tokens generated while the model reasons. The reasoning parser is text-based,
so a piece (one engine step's tokens) counts whole when the reasoning was open as it began or as it ended. This
counts the reasoning's markers, and a step of several drafted tokens that opens or closes the reasoning counts whole.
Chat completions report `usage.completion_tokens_details.reasoning_tokens` (summed over `n`), and Responses
`usage.output_tokens_details.reasoning_tokens`. Text completions and Anthropic's messages have no such field, and
none is added.

**Test.** `plugins/tests/test_frontend_http.py`: the usage test, parametrized over streaming and over a reasoning that
the prompt opens or that the model opens, checks both counts. The tool-call stream test checks that the tool-call
opener that ends the reasoning counts, streamed and not.

## Left open

- A start stopped while its engine starts leaves an empty `holon-*` socket directory in the temporary directory. This
  happened on main too, with SIGINT.
- An engine whose launcher is SIGKILLed while it streams results can block on its send. This also happened before; the
  engine's start is covered here.
