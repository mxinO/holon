"""The engine behind a process boundary: concurrent streams, n > 1, rejections, aborts, stats, failures."""
import asyncio
import contextlib
import dataclasses
import errno
import multiprocessing
import os
import pathlib
import shutil
import signal
import tempfile
import time

import pytest
import torch
import zmq
from holon.api import SamplingParams
from holon.core import ipc
from holon.core.engine import BLOCKED_POLL_S, EngineConfig
from holon.core.ipc import Endpoints, EngineProcess, StartFailed, engine_process

from .test_engine import GREEDY, tiny_case, tiny_checkpoint  # noqa: F401 — fixtures


def _config(path):
    return EngineConfig(model=str(path), device="cpu", dtype=torch.float32, page_size=4, max_seqs=3,
                        max_step_tokens=10, max_model_len=40, state_memory=1 << 20)


def _closing_engine(config, endpoints, lock=None):
    """Engine-process target that records its engine's `close` (runs in the spawned child)."""
    from holon.core.engine import Engine
    from holon.core.ipc import serve

    def factory():
        engine = Engine(config)
        close = engine.close
        engine.close = lambda: (close(), pathlib.Path(config.plugin_options["tests.closed"]).touch())
        return engine
    serve(factory, endpoints)


@pytest.mark.slow
def test_engine_process_serves_concurrent_streams(tiny_checkpoint, tiny_case, tmp_path):  # noqa: F811
    """Concurrent streams, n > 1, a rejection, an abort, stats and a processor ready late; at shutdown the engine is
    closed, so the logits processor and shared objects stop their helpers (docs/dev/v1-offload.md S0)."""
    prompts, expected = tiny_case
    marker = tmp_path / "closed"
    config = dataclasses.replace(_config(tiny_checkpoint), slots={"logits_processor": "testing.toy_mask"},
                                 plugin_options={"tests.closed": str(marker)})
    waits = SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True,      # its processor is ready at the 20th
                           ext={"toy.even_after@1": {"marker": -1, "polls": 19}})   # poll; it constrains nothing

    async def run():
        async with engine_process(config, target=_closing_engine) as client:
            async def collect(prompt, params):
                out: dict[int, list[int]] = {}
                async for d in client.generate(prompt, params):
                    out.setdefault(d.index, []).extend(d.token_ids)
                    last = d
                return out, last

            results = await asyncio.gather(*(collect(p, GREEDY) for p in prompts),
                                           collect(prompts[1], SamplingParams(temperature=0.0, max_tokens=12,
                                                                             ignore_eos=True, n=2)),
                                           collect(list(range(40)), GREEDY))                     # too long
            stream = client.generate(prompts[3], SamplingParams(temperature=0.0, max_tokens=30, ignore_eos=True))
            first = await anext(stream)
            await stream.aclose()                                                               # aborts it
            start = time.monotonic()
            blocked = await collect(prompts[0], waits)           # on an idle engine: it polls, without spinning
            return results, first, await client.stats(), blocked, time.monotonic() - start

    results, first, stats, blocked, elapsed = asyncio.run(run())
    assert [r[0][0] for r in results[:4]] == expected
    assert results[4][0] == {0: expected[1], 1: expected[1]}
    assert results[5][1].finish_reason == "error" and "max_model_len" in results[5][1].error
    assert results[5][1].kind == "client"
    assert first.token_ids and stats["running"] + stats["waiting"] == 0
    assert blocked[0][0] == expected[0] and elapsed > 19 * BLOCKED_POLL_S / 2
    assert marker.exists()


def _failing_engine(config, endpoints, lock=None):
    """Engine-process target whose third step raises (runs in the spawned child)."""
    from holon.core.engine import Engine
    from holon.core.ipc import serve

    def factory():
        engine, calls = Engine(config), [0]
        step = engine.step

        def failing_step():
            calls[0] += 1
            if calls[0] == 3:
                raise RuntimeError("boom")
            return step()
        engine.step = failing_step
        return engine
    serve(factory, endpoints)


@pytest.mark.slow
def test_a_failing_step_ends_every_request_with_an_error(tiny_checkpoint, tiny_case):  # noqa: F811
    prompts, _ = tiny_case

    async def run():
        async with engine_process(_config(tiny_checkpoint), target=_failing_engine) as client:
            async def last(prompt):
                async for d in client.generate(prompt, SamplingParams(temperature=0.0, max_tokens=30,
                                                                      ignore_eos=True, n=2)):
                    final = d
                return final
            return await asyncio.gather(*(last(p) for p in prompts[:3]))

    finals = asyncio.run(run())
    assert all(d.finish_reason == "error" and "boom" in d.error for d in finals)


def test_a_killed_engine_ends_open_streams(tiny_checkpoint, tiny_case):  # noqa: F811
    prompts, _ = tiny_case

    async def run():
        async with engine_process(_config(tiny_checkpoint)) as client:
            stream = client.generate(prompts[3], SamplingParams(temperature=0.0, max_tokens=30, ignore_eos=True))
            await anext(stream)
            stats = await asyncio.gather(client.stats(), client.stats())          # concurrent stats both answer
            with contextlib.suppress(asyncio.TimeoutError):                        # a caller that gives up early
                await asyncio.wait_for(client.stats(), timeout=0)
            stats.append(await client.stats())                                     # the reader survived it
            first = client.generate([1, 2], SamplingParams(temperature=0.0, max_tokens=30, ignore_eos=True), rid="same")
            await anext(first)
            with pytest.raises(ValueError, match="in flight"):
                await anext(client.generate([1, 2], GREEDY, rid="same"))
            await first.aclose()
            for proc in multiprocessing.active_children():
                proc.kill()
            rest = [d async for d in stream]
            with pytest.raises(RuntimeError, match="exited"):
                await anext(client.generate([1, 2], GREEDY))
            return stats, rest

    stats, rest = asyncio.run(asyncio.wait_for(run(), timeout=60))
    assert len(stats) == 3 and rest[-1].finish_reason == "error" and "exited" in rest[-1].error



def _slow_starting_engine(config, endpoints, lock=None):
    """Engine-process target that records its pid (in the file `config` names), then takes forever to start."""
    from holon.core.ipc import serve

    def factory():
        pathlib.Path(config).write_text(str(os.getpid()))
        time.sleep(600)
    serve(factory, endpoints)


def _launcher(config):
    asyncio.run(EngineProcess.start(config, _slow_starting_engine))


@pytest.mark.slow
def test_an_engine_dies_with_a_launcher_killed_while_it_starts(tmp_path, monkeypatch):
    """A launcher killed while its engine starts (SIGKILL: no cleanup can run) takes the engine with it: nothing else
    would free its GPU and pinned memory, and its ready report would block with no one to read it."""
    record = tmp_path / "engine.pid"
    launcher = multiprocessing.get_context("spawn").Process(target=_launcher, args=(str(record),))
    monkeypatch.setenv("TMPDIR", str(tmp_path))         # the socket directory the killed launcher leaves
    launcher.start()
    deadline = time.monotonic() + 60
    while not record.exists() or not record.read_text():
        assert time.monotonic() < deadline and launcher.is_alive()
        time.sleep(0.1)
    engine = int(record.read_text())
    try:
        launcher.kill()
        launcher.join()

        def gone():
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):     # (gone between open and read)
                return pathlib.Path(f"/proc/{engine}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
            return True
        deadline = time.monotonic() + 10
        while not gone() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert gone()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(engine, signal.SIGKILL)


def _killed_engine(config, endpoints, lock=None):
    """Engine-process target killed while starting, as by the OOM killer (runs in the spawned child)."""
    import os
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.slow
@pytest.mark.parametrize("oom", [True, False])
def test_an_engine_killed_while_starting_by_the_oom_killer_is_a_memory_failure(monkeypatch, oom):
    """A SIGKILL while starting is "memory" (the supervisor rolls back to a spill) when the cgroup's OOM-kill count
    rose, or cannot be read; else a plain failure, said so."""
    from holon.core import platform

    counts = iter([3, 4 if oom else 3])
    monkeypatch.setattr(platform, "oom_kills", lambda: next(counts))
    with pytest.raises(RuntimeError, match="SIGKILL") as got:
        asyncio.run(EngineProcess.start(None, _killed_engine))
    assert isinstance(got.value, StartFailed) == oom and ("not by the OOM killer" in str(got.value)) != oom


def _sleeping_engine(config, endpoints, lock=None):
    time.sleep(600)


def test_sockets_fit_under_a_long_tmpdir_and_a_failed_client_leaves_nothing(tmp_path, monkeypatch):
    """docs/dev/v1-draft-start.md D8 (a): under a TMPDIR too long for a socket's path, the socket directory is made
    under /tmp instead (0700), and a ZeroMQ pair works on it; a client that cannot connect leaves no engine process
    or directory (the engine is spawned, never forked)."""
    long = tmp_path / ("x" * max(1, 101 - len(str(tmp_path))))
    long.mkdir()
    monkeypatch.setenv("TMPDIR", str(long))
    monkeypatch.setattr(tempfile, "tempdir", None)                 # (read again from TMPDIR)
    ends = Endpoints.local()
    try:
        paths = [e.removeprefix("ipc://") for e in (ends.requests, ends.results)]
        assert len(str(long)) > 100 and all(len(os.fsencode(p)) <= 107 for p in paths)
        assert os.stat(ends.directory).st_mode & 0o777 == 0o700 and not ends.directory.startswith(str(long))
        ctx = zmq.Context()
        pull, push = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
        pull.bind(ends.requests)
        push.connect(ends.requests)
        push.send(b"one")
        assert pull.recv() == b"one"
        ctx.destroy(linger=0)
    finally:
        shutil.rmtree(ends.directory)
    made, local = [], Endpoints.local

    def recorded():
        made.append(local())
        return made[-1]

    def refused(*args, **kwargs):
        raise zmq.ZMQError(errno.ENAMETOOLONG)
    monkeypatch.setattr(Endpoints, "local", recorded)
    monkeypatch.setattr(ipc, "Client", refused)
    monkeypatch.setattr(os, "fork", lambda: pytest.fail("forked"))
    with pytest.raises(zmq.ZMQError):
        asyncio.run(EngineProcess.start(None, _sleeping_engine))
    assert len(made) == 1 and not os.path.exists(made[0].directory) and not multiprocessing.active_children()
