"""The frontend ↔ engine process boundary (design §7.8).

The engine runs in its own process and speaks token ids. Frontends reach it through `Client` (an `EngineClient`):
requests, aborts and control messages go in over one ZeroMQ socket, and each engine step's deltas come back as one
message over another. Messages are two frames — a kind and a msgspec/msgpack payload of the API's plain records — so
a native frontend could speak the same protocol.

Failure model: if the engine fails to start or inside a step it sends a `failed` message — what failed and its kind
(`FAILED_KINDS`) — before exiting; if it dies outright the client notices (the process is gone). Either way the client
ends every open request with an error, refuses new ones and names the reason in `failure` — so no frontend waits
forever, and the supervisor can tell an engine failure from a rejected request. Restarting the engine is the
supervisor's job (design §7.7, `supervisor.py`).
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import ctypes
import dataclasses
import gc
import multiprocessing
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import msgspec
import zmq
import zmq.asyncio

from holon.api import Abort, EngineRequest, HostError, RequestError, SamplingParams, TokenDelta

from . import platform
from .memory import OutOfUnits
from .plugins import PluginError, PluginLoadFailed

_encode = msgspec.msgpack.encode
_DECODE = {b"submit": msgspec.msgpack.Decoder(EngineRequest), b"abort": msgspec.msgpack.Decoder(Abort),
           b"control": msgspec.msgpack.Decoder(str), b"deltas": msgspec.msgpack.Decoder(list[TokenDelta]),
           b"stats": msgspec.msgpack.Decoder(dict[str, Any]), b"ready": msgspec.msgpack.Decoder(dict[str, Any]),
           b"failed": msgspec.msgpack.Decoder(tuple[str, str])}
_POLL_MS = 1000
_SOCKET_PATH = 107         # the longest path of a Unix socket (sockaddr_un's 108 bytes less the NUL)
_PR_SET_PDEATHSIG = 1      # prctl(2)
# Kinds of `failed` messages, the first type that matches: "plugin" and "memory" fail every start of that configuration
# alike (the resolver's errors — no provider, another plugin ABI, an unknown slot — and state or a device allocation
# that does not fit; a CUDA failure surfacing as a plain RuntimeError stays "error");
# "host" every start on this host (a plugin's `HostError`: a missing C compiler, a torch build its binaries do not
# fit); "error" is anything else, a plugin's own import or registration failure included (it may be transient).
FAILED_KINDS = {PluginLoadFailed: "error", PluginError: "plugin", OutOfUnits: "memory", platform.OutOfMemory: "memory",
                HostError: "host"}


def _kind(e: BaseException | None) -> str:
    """The first kind other than "error" along `e`'s explicit causes, outermost first: a generic wrapper (a plugin's
    failed load) is transparent, a refusal keeps its own kind over what it wraps."""
    while e is not None:
        if (kind := next((k for t, k in FAILED_KINDS.items() if isinstance(e, t)), "error")) != "error":
            return kind
        e = e.__cause__
    return "error"


def _failed(e: BaseException, prefix: str = "") -> list[bytes]:
    return [b"failed", _encode((_kind(e), f"{prefix}{type(e).__name__}: {e}"))]


class StartFailed(RuntimeError):
    def __init__(self, kind: str, error: str) -> None:
        super().__init__(f"engine failed to start: {error}")
        self.kind = kind


@dataclasses.dataclass(frozen=True)
class Endpoints:
    requests: str            # frontends -> engine
    results: str             # engine -> frontends
    directory: str           # holds the sockets; removed by the launcher

    @classmethod
    def local(cls) -> Endpoints:
        """In a new directory (mode 0700) under TMPDIR, or under /tmp where TMPDIR is too long for a socket's path."""
        base = pathlib.Path(tempfile.mkdtemp(prefix="holon-"))
        if len(os.fsencode(base / "requests")) > _SOCKET_PATH:
            base.rmdir()
            base = pathlib.Path(tempfile.mkdtemp(prefix="holon-", dir="/tmp"))
        return cls(f"ipc://{base / 'requests'}", f"ipc://{base / 'results'}", str(base))


def serve(engine_factory: Callable[[], Any], endpoints: Endpoints,
          report: Callable[[Any], dict[str, Any]] = lambda engine: {}) -> None:
    """The engine process: build the engine, report it ready (`report(engine)`), then step while there is work and
    serve messages in between. Until it is ready it dies with its launcher (a launcher killed while it starts sends no
    shutdown, and nothing would read the ready report); once serving it notices the launcher gone and shuts down."""
    parent = multiprocessing.parent_process()
    launcher = os.getppid() if parent is None else parent.pid
    _on_launcher_exit(signal.SIGKILL)
    if os.getppid() != launcher:                  # it exited before that: nothing would tell us
        raise SystemExit(1)
    ctx = zmq.Context()
    inbox, outbox = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
    inbox.bind(endpoints.requests)
    outbox.bind(endpoints.results)
    try:
        engine = engine_factory()
        ready = report(engine)
        gc.collect()  # startup's garbage cycles go first: frozen, they (and any CUDA tensors they hold) would live on
        gc.freeze()   # startup's objects leave the collector: a full pass over them (≈ 75 ms) would land in a request
    except Exception as e:  # noqa: BLE001 — reported to the launcher, which raises it
        outbox.send_multipart(_failed(e))
        if _kind(e) != "error":                   # a refusal ("memory", "plugin"): its reason, which the launcher
            raise SystemExit(1) from None         # prints, without a traceback (an unexpected error keeps its own)
        raise
    outbox.send_multipart([b"ready", _encode(ready)])
    _on_launcher_exit(0)
    try:
        _serve(engine, inbox, outbox, launcher)
    finally:                                      # shut down, failed or orphaned: the helpers stop (`ShutsDown`)
        engine.close()


def _on_launcher_exit(sig: int) -> None:
    """Have the kernel send this process `sig` when its launcher (the thread that started it) exits; 0: nothing."""
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, sig)


def _serve(engine: Any, inbox: Any, outbox: Any, launcher: int) -> None:
    while os.getppid() == launcher:               # the launcher died without shutting us down: free the GPU
        deltas: list[TokenDelta] = []
        idle = engine.idle_for()                  # 0 while work can run; a short poll while it waits on a plugin
        timeout = _POLL_MS if idle is None else round(idle * 1000)
        while inbox.poll(timeout):
            kind, payload = inbox.recv_multipart()
            msg = _DECODE[kind].decode(payload)
            if kind == b"submit":
                try:
                    engine.add(msg.token_ids, msg.params, rid=msg.rid, resume_output=msg.resume_output)
                except (ValueError, NotImplementedError) as e:      # a rejected request, not an engine failure
                    deltas.append(TokenDelta(msg.rid, [], finish_reason="error", error=str(e),
                                             kind=e.kind if isinstance(e, RequestError) else "client"))
            elif kind == b"abort":
                deltas += engine.abort(msg.rid)
            elif msg == "stats":
                outbox.send_multipart([b"stats", _encode(engine.stats())])
            elif msg == "flush_prefix":
                deltas += engine.flush_prefix()
            elif msg == "shutdown":
                deltas += engine.drain()
                if deltas:
                    outbox.send_multipart([b"deltas", _encode(deltas)])
                return
            timeout = 0
        try:
            if engine.has_work():
                deltas += engine.step()
        except Exception as e:  # noqa: BLE001 — the client ends every open request with this reason
            if deltas:
                outbox.send_multipart([b"deltas", _encode(deltas)])
            outbox.send_multipart(_failed(e, "engine failed: "))
            raise
        if deltas:
            outbox.send_multipart([b"deltas", _encode(deltas)])


class Client:
    """An `EngineClient` over the engine process's endpoints (asyncio)."""

    def __init__(self, endpoints: Endpoints, alive: Callable[[], bool] = lambda: True) -> None:
        self._alive = alive                       # whether the engine process still runs
        self._ctx = zmq.asyncio.Context()
        self._requests = self._ctx.socket(zmq.PUSH)
        self._requests.connect(endpoints.requests)
        self._results = self._ctx.socket(zmq.PULL)
        self._results.connect(endpoints.results)
        self._queues: dict[str, asyncio.Queue[TokenDelta]] = {}
        self._stats: collections.deque[asyncio.Future[dict[str, Any]]] = collections.deque()
        self._reader: asyncio.Task[None] | None = None
        self._dead: str | None = None             # why the engine is gone, once it is
        self.ready: dict[str, Any] = {}           # what the engine reported when it started (its plan)

    @property
    def failure(self) -> str | None:
        """Why the engine is gone (it failed, exited, or the reader broke); None while it serves."""
        return self._dead

    async def wait_ready(self) -> None:
        while not await self._results.poll(_POLL_MS):
            if not self._alive():
                raise RuntimeError("engine process exited during startup")
        kind, payload = await self._results.recv_multipart()
        if kind == b"failed":
            raise StartFailed(*_DECODE[kind].decode(payload))
        self.ready = _DECODE[kind].decode(payload)
        self._reader = asyncio.get_running_loop().create_task(self._read())

    async def generate(self, token_ids: list[int], params: SamplingParams, rid: str | None = None,
                       resume_output: int = 0) -> AsyncIterator[TokenDelta]:
        if self._dead is not None:
            raise RuntimeError(self._dead)
        rid = rid or uuid.uuid4().hex
        if rid in self._queues:
            raise ValueError(f"request id {rid!r} is already in flight")
        queue: asyncio.Queue[TokenDelta] = asyncio.Queue()
        self._queues[rid] = queue
        finished = 0
        try:
            request = EngineRequest(rid, list(token_ids), params, resume_output)
            await self._requests.send_multipart([b"submit", _encode(request)])
            while finished < params.n:
                delta = await queue.get()
                if delta.finish_reason is not None:
                    finished += params.n if delta.finish_reason == "error" else 1
                yield delta
        finally:
            del self._queues[rid]
            if finished < params.n and self._dead is None:           # the caller left early
                await self.abort(rid)

    async def abort(self, rid: str) -> None:
        await self._requests.send_multipart([b"abort", _encode(Abort(rid))])

    async def stats(self) -> dict[str, Any]:
        if self._dead is not None:
            raise RuntimeError(self._dead)
        future = asyncio.get_running_loop().create_future()
        self._stats.append(future)                # replies arrive in request order (one socket each way)
        await self._requests.send_multipart([b"control", _encode("stats")])
        return await future | self.ready

    async def control(self, op: str) -> None:
        """`flush_prefix` or `shutdown`."""
        await self._requests.send_multipart([b"control", _encode(op)])

    async def _read(self) -> None:
        try:
            while True:
                if not await self._results.poll(_POLL_MS):
                    if not self._alive():
                        self._fail("engine process exited")
                        return
                    continue
                kind, payload = await self._results.recv_multipart()
                if kind == b"failed":
                    self._fail(_DECODE[kind].decode(payload)[1])
                    return
                if kind == b"stats":
                    if self._stats and not (future := self._stats.popleft()).done():    # its caller may have left
                        future.set_result(_DECODE[kind].decode(payload))
                    continue
                for delta in _DECODE[kind].decode(payload):
                    if (queue := self._queues.get(delta.rid)) is not None:
                        queue.put_nowait(delta)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — nothing may be left waiting on a reader that is gone
            self._fail(f"client reader failed: {type(e).__name__}: {e}")

    def _fail(self, reason: str) -> None:
        """End every open request and pending stats call; refuse new ones."""
        if self._dead is not None:
            return
        self._dead = reason
        for rid, queue in self._queues.items():
            queue.put_nowait(TokenDelta(rid, [], finish_reason="error", error=reason))
        while self._stats:
            if not (future := self._stats.popleft()).done():
                future.set_exception(RuntimeError(reason))

    def close(self) -> None:
        self._fail("client closed")               # nothing may be left waiting on a closed client
        if self._reader is not None:
            self._reader.cancel()
        self._ctx.destroy(linger=0)


def engine_main(config: Any, endpoints: Endpoints, lock: str | None = None) -> None:
    """The engine process's default target: reports its plan, and against `lock` (the lock it was configured from)."""
    from .engine import Engine  # imported in the child: CUDA initializes only there
    from .plans import served

    serve(lambda: Engine(config), endpoints, lambda engine: served(engine, lock))


def launch(config: Any, target: Callable[..., None] = engine_main, lock: str | None = None
           ) -> tuple[multiprocessing.process.BaseProcess, Endpoints]:
    """Start an engine process for `config` (an EngineConfig, from `lock` if one); connect a `Client` to the returned
    endpoints. Until it is ready the engine dies with the thread that called this (`serve`'s PR_SET_PDEATHSIG), so the
    caller's thread must outlive the start: the event loop's, today."""
    endpoints = Endpoints.local()
    proc = multiprocessing.get_context("spawn").Process(target=target, args=(config, endpoints, lock), daemon=True)
    try:
        proc.start()
    except BaseException:                         # no socket directory is left
        shutil.rmtree(endpoints.directory, ignore_errors=True)
        raise
    return proc, endpoints


@dataclasses.dataclass
class EngineProcess:
    """A running engine process and its ready client."""

    proc: multiprocessing.process.BaseProcess
    endpoints: Endpoints
    client: Client

    @classmethod
    async def start(cls, config: Any, target: Callable[..., None] = engine_main, lock: str | None = None
                    ) -> EngineProcess:
        """Launch an engine for `config` (configured from `lock`, if one) and wait until it is ready; raises
        RuntimeError (StartFailed when the engine reports why, or "memory" when the OOM killer killed it) if it fails
        to start. `target` runs in the child (tests substitute engines that fail on purpose)."""
        kills = platform.oom_kills()
        proc, endpoints = launch(config, target, lock)
        try:
            engine = cls(proc, endpoints, Client(endpoints, alive=proc.is_alive))
        except BaseException:                     # (a socket ZeroMQ refuses): no child or socket directory is left
            proc.kill()
            shutil.rmtree(endpoints.directory, ignore_errors=True)
            await asyncio.to_thread(proc.join)
            raise
        try:
            await engine.client.wait_ready()
        except BaseException as e:
            await engine.stop(graceful=False)
            if type(e) is RuntimeError and proc.exitcode == -signal.SIGKILL:     # it died before stop killed it
                if kills is None or platform.oom_kills() != kills:      # the OOM killer's (no count read: most likely)
                    raise StartFailed("memory", "the engine was killed (SIGKILL) while starting: out of memory") from e
                raise RuntimeError("the engine was killed (SIGKILL) while starting, not by the OOM killer") from e
            raise
        ready = engine.client.ready
        if "plan_id" in ready:
            print(f"holon: engine ready, plan {ready['plan_id']}" + (f", from {ready['lock']}" if ready["lock"] else "")
                  + "".join(f"\n  differs from the lock: {d}" for d in ready["diff"]), file=sys.stderr, flush=True)
        return engine

    async def stop(self, graceful: bool = True) -> None:
        """Shut the engine down (`graceful`: let it finish the step in flight, else kill it) and clean up."""
        try:
            if graceful and self.client.failure is None:
                with contextlib.suppress(Exception):
                    await self.client.control("shutdown")
                await asyncio.to_thread(self.proc.join, 30)
        finally:                                  # even when cancelled: no process or socket directory is left
            self.client.close()
            if self.proc.is_alive():
                self.proc.kill()
            shutil.rmtree(self.endpoints.directory, ignore_errors=True)
        await asyncio.to_thread(self.proc.join)   # its device memory is free before anything starts again


@contextlib.asynccontextmanager
async def engine_process(config: Any, target: Callable[..., None] = engine_main, lock: str | None = None
                         ) -> AsyncIterator[Client]:
    """An engine process and a ready client for it; shuts the engine down on exit."""
    engine = await EngineProcess.start(config, target, lock)
    try:
        yield engine.client
    finally:
        await engine.stop()
