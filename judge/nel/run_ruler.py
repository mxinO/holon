"""Run `judge/nel/ruler-long.yaml` (RULER through NeMo Evaluator Launcher, docs/dev/v1-long-context.md acceptance 2(a))
against an OpenAI-compatible endpoint, through a recording proxy.

The proxy forwards every request to the endpoint unchanged and writes one line per chat request to
`<out>/samples.jsonl`: the task, the prompt's sha256 (pairs a sample across engines), the endpoint's
`usage.prompt_tokens` and `completion_tokens`, `finish_reason`, the HTTP status and the time. A sample that is refused
(not 200, or no usage) or truncated (a finish other than `stop`) is an error: the proxy answers it and every later
request with 503, the run is killed (`nel kill`) and this script exits 1. NEL's readiness probe (`max_tokens` 1) is
recorded as `probe`, never an error.

Telemetry is off twice: `telemetry.level: 0` in NEL's config file (`<out>/nelhome/.config/nemo-evaluator/config.yaml`,
NEL's HOME set there) and `NEMO_EVALUATOR_TELEMETRY_LEVEL=0`, which NEL passes into the eval container.

    python judge/nel/run_ruler.py --endpoint http://127.0.0.1:8000 --tokenizer <dir with tokenizer.json> \\
        --nltk <dir holding tokenizers/punkt and tokenizers/punkt_tab> --out <dir> \\
        [--tasks ruler-32k-chat ...] [--limit N] [--subtasks niah_single_1,qa_1] [--nel <nel executable>]

The eval container shares the host's network (it reaches the proxy on 127.0.0.1); its proxy variables point at a
closed port, so it reaches nothing else. The Docker daemon mounts `--out`'s run directories, `--tokenizer` (real
files, not a hub snapshot's symlinks) and `--nltk`, so it must be able to reach them (others' x on every parent, r on
the mounts); the run's own directories are made with umask 022. Stdlib only.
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
import subprocess
import sys
import threading
import time
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
CONFIG = ROOT / "judge" / "nel" / "ruler-long.yaml"
IMAGE = "nvcr.io/nvidia/eval-factory/long-context-eval:26.03"                         # the harness's (NEL 0.2.6)
TASKS = ("ruler-32k-chat", "ruler-64k-chat", "ruler-128k-chat", "ruler-256k-chat")   # the config's order


class Proxy(http.server.ThreadingHTTPServer):
    def __init__(self, endpoint: str, log: pathlib.Path, timeout: float):
        super().__init__(("127.0.0.1", 0), Handler)
        u = urllib.parse.urlsplit(endpoint)
        self.host, self.port_up, self.base = u.hostname, u.port or 80, u.path.rstrip("/")
        self.log, self.timeout = log, timeout
        self.lock, self.n, self.task = threading.Lock(), 0, None
        self.error: dict | None = None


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
            elif rec["finish_reason"] != "stop":
                rec["error"] = f"truncated: finish_reason {rec['finish_reason']}"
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--endpoint", required=True, help="the engine's base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--tokenizer", required=True, help="a directory with the model's tokenizer.json")
    ap.add_argument("--nltk", required=True, help="NLTK data: tokenizers/punkt and tokenizers/punkt_tab")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--limit", type=int, help="samples per subtask for every task (a smoke run; default: the config's)")
    ap.add_argument("--subtasks", help="comma-separated subtasks (a smoke run; default: all 13)")
    ap.add_argument("--nel", default="nel", help="the NEL 0.2.6 executable")
    ap.add_argument("--timeout", type=float, default=3600, help="the proxy's upstream timeout, s")
    a = ap.parse_args()

    os.umask(0o022)                                    # the Docker daemon walks into the run's directories
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for p in (out, pathlib.Path(a.tokenizer).resolve(), pathlib.Path(a.nltk).resolve()):
        if shut := [str(q) for q in (p, *p.parents) if not os.stat(q).st_mode & 0o001]:
            sys.exit(f"the Docker daemon cannot enter {shut[0]} (no x for others)")
    home = out / "nelhome"
    (home / ".config" / "nemo-evaluator").mkdir(parents=True, exist_ok=True)
    (home / ".config" / "nemo-evaluator" / "config.yaml").write_text("telemetry:\n  level: 0\n")
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), NEMO_EVALUATOR_TELEMETRY_LEVEL="0")

    proxy = Proxy(a.endpoint, out / "samples.jsonl", a.timeout)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    mounts = (f"-v {pathlib.Path(a.tokenizer).resolve()}:/data/tokenizer:ro "
              f"-v {pathlib.Path(a.nltk).resolve()}:/data/nltk:ro")
    cmd = [a.nel, "run", "--config", str(CONFIG),
           "-o", f"execution.output_dir={out / 'nel'}",
           "-o", f"target.api_endpoint.url=http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions",
           "-o", f"execution.extra_docker_args=--network host {mounts}"]
    for t in a.tasks:
        cmd += ["-t", t]
    if a.limit is not None:
        for i in range(len(TASKS)):
            cmd += ["-o", f"evaluation.tasks.{i}.nemo_evaluator_config.config.params.limit_samples={a.limit}"]
    if a.subtasks:
        cmd += ["-o", f"++evaluation.nemo_evaluator_config.config.params.extra.subtasks='{a.subtasks}'"]
    (out / "nel").mkdir(parents=True, exist_ok=True)
    before = set((out / "nel").iterdir())
    with open(out / "launch.log", "w") as f:           # a file, not a pipe: the detached run keeps NEL's stdout open
        launch = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    runs = sorted(set((out / "nel").iterdir()) - before)
    if launch.returncode != 0 or len(runs) != 1:
        sys.exit(f"nel run failed (exit {launch.returncode}): see {out / 'launch.log'}")
    run = runs[0]
    invocation = run.name.rsplit("-", 1)[1]
    print(f"invocation {invocation}: {run}", flush=True)

    def stage(task: str, name: str) -> pathlib.Path:
        return next(run.glob(f"{task}.*")) / "logs" / f"stage.{name}"

    exits: dict[str, int] = {}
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
        subprocess.run([a.nel, "kill", invocation], env=env, capture_output=True)
        # the killed container never ran its closing `chmod 777 -R /results`: open what it wrote (as the daemon's
        # squashed root) so the run can be read and removed
        subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{run}:/r", "--entrypoint", "chmod",
                        IMAGE, "-R", "a+rwX", "/r"], capture_output=True)

    recs = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()] \
        if (out / "samples.jsonl").exists() else []
    for t in a.tasks:
        mine = [r for r in recs if r["task"] == t and r["kind"] == "sample"]
        lens = [r["prompt_tokens"] for r in mine if r["prompt_tokens"] is not None]
        fins = dict(collections.Counter(str(r["finish_reason"]) for r in mine))
        secs = sorted(r["seconds"] for r in mine)
        print(f"{t}: {len(mine)} samples, errors {sum('error' in r for r in mine)}, prompt tokens "
              f"{min(lens, default=None)}-{max(lens, default=None)}, finish {fins}, s/sample median "
              f"{secs[len(secs) // 2] if secs else None}, exit {exits.get(t)}")
    bad = proxy.error is not None or any(v != 0 for v in exits.values()) or len(exits) < len(a.tasks)
    proxy.shutdown()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
