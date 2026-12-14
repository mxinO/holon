"""Run `judge/nel/ruler-long.yaml` (RULER through NeMo Evaluator Launcher, docs/dev/v1-long-context.md acceptance 2(a))
against an OpenAI-compatible endpoint, through a recording proxy.

The proxy forwards every request to the endpoint unchanged and writes one line per chat request to
`<run>/samples.jsonl`: the task, the prompt's sha256 (pairs a sample across engines), the endpoint's
`usage.prompt_tokens` and `completion_tokens`, `finish_reason`, the HTTP status and the time. A reply that reaches the
harness's own answer cap (`length`) is part of the benchmark: recorded, counted and scored as the harness does. A sample
whose prompt the engine refused or cut is an error: not 200 or no usage (refused), a finish other than `stop` or
`length`, or `prompt_tokens` under 0.99 of the harness's own count of that prompt (truncated: its data files'
`length` less the answer cap; RULER's QA prompts run to ~0.9 of the task's length, so a fixed share of it cannot
tell). The proxy answers it and every later request with 503, the run is killed (`nel kill`) and this script exits 1.
NEL's readiness probe (`max_tokens` 1) is recorded as `probe`, never an error.

Telemetry is off twice: `telemetry.level: 0` in NEL's config file (`<run>/nelhome/.config/nemo-evaluator/config.yaml`,
NEL's HOME set there) and `NEMO_EVALUATOR_TELEMETRY_LEVEL=0`, which NEL passes into the eval container.

    python judge/nel/run_ruler.py --endpoint http://127.0.0.1:8000 --work <dir> --run <name> \
        [--tasks ruler-32k-chat ...] [--limit N] [--subtasks niah_single_1,qa_1] [--nel <nel executable>]

`--work` is a directory that holds only what the container reads and writes: `tokenizer/` (the model's tokenizer files,
real files, not a hub snapshot's symlinks), `nltk/` (`tokenizers/punkt`, `tokenizers/punkt_tab`) and `runs/<name>/`
(this run's output). The eval container shares the host's network (it reaches the proxy on 127.0.0.1); its proxy
variables point at a closed port, so it reaches nothing else. It runs as the caller (`--user`), so it reads and writes
with the caller's permissions. The Docker daemon itself resolves the bind mounts' sources as a user without them (root
squashed on a network filesystem), so for the run only, others get execute (traverse) on the path's components that lack
it, never read or write; the run's own directories are made 0701 and closed to others after it. The grants are logged in
`<work>/PERMS_TO_REVERT.txt` before they are made and reverted in a `finally` (SIGINT and SIGTERM included), checked
with `stat`. Stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import http.server
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
CONFIG = ROOT / "judge" / "nel" / "ruler-long.yaml"
TASKS = ("ruler-32k-chat", "ruler-64k-chat", "ruler-128k-chat", "ruler-256k-chat")   # the config's order


class Proxy(http.server.ThreadingHTTPServer):
    def __init__(self, endpoint: str, log: pathlib.Path, timeout: float):
        super().__init__(("127.0.0.1", 0), Handler)
        u = urllib.parse.urlsplit(endpoint)
        self.host, self.port_up, self.base = u.hostname, u.port or 80, u.path.rstrip("/")
        self.log, self.timeout = log, timeout
        self.lock, self.n, self.task = threading.Lock(), 0, None
        self.error: dict | None = None
        self.run: pathlib.Path | None = None           # NEL's invocation directory, once launched
        self.lengths: dict[str, int] = {}              # sha256 of a prompt -> the harness's `length` for it
        self.read: set[tuple] = set()

    def harness_length(self, text: str) -> int | None:
        """The harness's own count for this prompt (`length`: its tokens plus the answer cap), from the task's data
        files, which the harness writes before it sends their prompts."""
        if self.run is not None:
            for f in self.run.glob(f"{self.task}.*/artifacts/*/synthetic/*/data/*/validation.jsonl"):
                key = (f, f.stat().st_mtime_ns, f.stat().st_size)
                if key not in self.read:
                    self.read.add(key)
                    for line in f.read_text().splitlines():
                        d = json.loads(line)
                        self.lengths[hashlib.sha256(d["input"].encode()).hexdigest()] = d["length"]
        return self.lengths.get(hashlib.sha256(text.encode()).hexdigest())


class Handler(http.server.BaseHTTPRequestHandler):
    server: Proxy

    def log_message(self, *args) -> None:
        pass

    def reply(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def forward(self, method: str, body: bytes | None) -> tuple[int, bytes, str]:
        s = self.server
        conn = http.client.HTTPConnection(s.host, s.port_up, timeout=s.timeout)
        try:
            path = self.path if self.path.startswith(s.base) else s.base + self.path
            conn.request(method, path, body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read(), r.getheader("Content-Type") or "application/json"
        finally:
            conn.close()

    def do_GET(self) -> None:
        try:
            self.reply(*self.forward("GET", None))
        except OSError as e:
            self.reply(502, json.dumps({"error": str(e)}).encode())

    def do_POST(self) -> None:
        s = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if s.error is not None:
            self.reply(503, json.dumps({"error": "run stopped: " + s.error["why"]}).encode())
            return
        try:
            req = json.loads(body)
        except ValueError:
            req = {}
        prompt = json.dumps(req.get("messages", req.get("prompt")), ensure_ascii=False, sort_keys=True)
        t0 = time.monotonic()
        try:
            status, out, ctype = self.forward("POST", body)
        except OSError as e:
            status, out, ctype = 0, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json"
        rec = {"task": s.task, "kind": "probe" if req.get("max_tokens") == 1 else "sample",
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "max_tokens": req.get("max_tokens"),
               "status": status, "seconds": round(time.monotonic() - t0, 3)}
        try:
            resp = json.loads(out)
            usage = resp.get("usage") or {}
            rec |= {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                    "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason")}
        except (ValueError, AttributeError, IndexError):
            rec |= {"prompt_tokens": None, "completion_tokens": None, "finish_reason": None}
        if rec["kind"] == "sample":
            if status != 200 or rec["prompt_tokens"] is None:
                rec["error"] = f"refused: HTTP {status}: {out[:300].decode(errors='replace')}"
            elif rec["finish_reason"] not in ("stop", "length"):
                rec["error"] = f"finish_reason {rec['finish_reason']}"
            else:
                text = (req.get("messages") or [{}])[-1].get("content") or ""
                n = s.harness_length(text)
                rec["harness_prompt_tokens"] = n - req["max_tokens"] if n is not None else None
                if n is None:
                    rec["error"] = "a prompt not in the harness's data"
                elif rec["prompt_tokens"] < 0.99 * rec["harness_prompt_tokens"]:
                    rec["error"] = f"truncated: {rec['prompt_tokens']} prompt tokens, the harness counts " \
                                   f"{rec['harness_prompt_tokens']}"
        with s.lock:
            s.n += 1
            rec = {"n": s.n} | rec
            with open(s.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if "error" in rec and s.error is None:
                s.error = {"why": rec["error"], "n": s.n}
        if "error" in rec:
            self.reply(503, json.dumps({"error": "run stopped: " + rec["error"]}).encode())
        else:
            self.reply(status, out, ctype)


def grant_traverse(paths: list[pathlib.Path], log: pathlib.Path) -> list[tuple[pathlib.Path, int]]:
    """Others' execute on every component of `paths` (and their parents) that lacks it; logged before it is made."""
    todo = []
    for p in paths:
        for q in reversed((p, *p.parents)):
            mode = os.stat(q).st_mode & 0o7777
            if not mode & 0o001 and q not in [x for x, _ in todo]:
                todo.append((q, mode))
    if todo:
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} grant o+x (revert: chmod o-x): "
                    + " ".join(str(q) for q, _ in todo) + "\n")
    for q, mode in todo:
        os.chmod(q, mode | 0o001)
    return todo


def revert(granted: list[tuple[pathlib.Path, int]], log: pathlib.Path) -> None:
    for q, mode in reversed(granted):
        os.chmod(q, mode)
    bad = [str(q) for q, mode in granted if os.stat(q).st_mode & 0o7777 != mode]
    if granted:
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} reverted, checked with stat: "
                    + ("ok" if not bad else "FAILED " + " ".join(bad)) + "\n")
    if bad:
        print(f"PERMISSIONS NOT REVERTED: {bad} (see {log})", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--endpoint", required=True, help="the engine's base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--work", required=True, help="the dedicated directory: tokenizer/, nltk/, runs/")
    ap.add_argument("--run", required=True, help="this run's name: its output is <work>/runs/<run>")
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--limit", type=int, help="samples per subtask for every task (a smoke run; default: the config's)")
    ap.add_argument("--subtasks", help="comma-separated subtasks (a smoke run; default: all 13)")
    ap.add_argument("--nel", default="nel", help="the NEL 0.2.6 executable")
    ap.add_argument("--timeout", type=float, default=3600, help="the proxy's upstream timeout, s")
    a = ap.parse_args()

    work = pathlib.Path(a.work).resolve()
    out = work / "runs" / a.run
    if out.exists():
        sys.exit(f"{out} exists: name a new run")
    for d in ("tokenizer", "nltk"):
        if not (work / d).is_dir():
            sys.exit(f"{work / d} is missing")
    os.umask(0o077)
    out.mkdir(parents=True)                            # 0700: traversed only while the run's grant lasts
    os.umask(0o076)                                    # below it 0701 (NEL makes the mounts' parents), files 0600
    (out / "nel").mkdir()
    home = out / "nelhome"
    (home / ".config" / "nemo-evaluator").mkdir(parents=True)
    (home / ".config" / "nemo-evaluator" / "config.yaml").write_text("telemetry:\n  level: 0\n")
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), NEMO_EVALUATOR_TELEMETRY_LEVEL="0")

    proxy = Proxy(a.endpoint, out / "samples.jsonl", a.timeout)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    cmd = [a.nel, "run", "--config", str(CONFIG),
           "-o", f"execution.output_dir={out / 'nel'}",
           "-o", f"target.api_endpoint.url=http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions",
           "-o", f"execution.extra_docker_args='--network host --user {os.getuid()}:{os.getgid()} --workdir /tmp "
                 f"-e HOME=/tmp -v {work / 'tokenizer'}:/data/tokenizer:ro -v {work / 'nltk'}:/data/nltk:ro'"]
    for t in a.tasks:
        cmd += ["-t", t]
    if a.limit is not None:
        for i in range(len(TASKS)):
            cmd += ["-o", f"evaluation.tasks.{i}.nemo_evaluator_config.config.params.limit_samples={a.limit}"]
    if a.subtasks:
        cmd += ["-o", f"++evaluation.nemo_evaluator_config.config.params.extra.subtasks='{a.subtasks}'"]

    def on_signal(signum, frame):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    log = work / "PERMS_TO_REVERT.txt"
    granted: list[tuple[pathlib.Path, int]] = []
    invocation, exits = None, {}
    try:
        granted = grant_traverse([work / "tokenizer", work / "nltk", out / "nel"], log)
        with open(out / "launch.log", "w") as f:       # a file, not a pipe: the detached run keeps NEL's stdout open
            launch = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        runs = list((out / "nel").iterdir())
        if launch.returncode != 0 or len(runs) != 1:
            sys.exit(f"nel run failed (exit {launch.returncode}): see {out / 'launch.log'}")
        run = proxy.run = runs[0]
        invocation = run.name.rsplit("-", 1)[1]
        print(f"invocation {invocation}: {run}", flush=True)

        def stage(task: str, name: str) -> pathlib.Path:
            return next(run.glob(f"{task}.*")) / "logs" / f"stage.{name}"

        while len(exits) < len(a.tasks) and proxy.error is None:
            for t in a.tasks:
                if t not in exits and stage(t, "exit").exists():
                    exits[t] = int(stage(t, "exit").read_text().split()[-1])
                    print(f"{t}: exit {exits[t]}", flush=True)
                elif t not in exits and stage(t, "running").exists():
                    proxy.task = t
            time.sleep(2)
        if proxy.error is not None:
            print(f"STOP at request {proxy.error['n']}: {proxy.error['why']}", flush=True)
    finally:
        if invocation is not None and len(exits) < len(a.tasks):
            subprocess.run([a.nel, "kill", invocation], env=env, capture_output=True)
        for q in (out, *out.rglob("*")):               # the run's own 0701 and NEL's 0777 directories: closed too
            if not q.is_symlink():
                os.chmod(q, os.stat(q).st_mode & 0o7770)
        revert(granted, log)

    recs = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()] \
        if (out / "samples.jsonl").exists() else []
    for t in a.tasks:
        mine = [r for r in recs if r["task"] == t and r["kind"] == "sample"]
        lens = [r["prompt_tokens"] for r in mine if r["prompt_tokens"] is not None]
        fins = dict(collections.Counter(str(r["finish_reason"]) for r in mine))
        secs = sorted(r["seconds"] for r in mine)
        print(f"{t}: {len(mine)} samples, errors {sum('error' in r for r in mine)}, prompt tokens "
              f"{min(lens, default=None)}-{max(lens, default=None)}, finish {fins} (length {fins.get('length', 0)}), "
              f"s/sample median {secs[len(secs) // 2] if secs else None}, exit {exits.get(t)}")
    bad = proxy.error is not None or any(v != 0 for v in exits.values()) or len(exits) < len(a.tasks)
    proxy.shutdown()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
