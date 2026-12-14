"""An agent with subagents, served through each engine's OpenAI `/v1/chat/completions` (docs/dev/v1-agent-bench.md).

`trace` writes a fixed, seeded workload of natural text in chat messages; `run` replays it against servers started
from an arms file, ABBA over rounds (each round runs every arm once, in reverse order on odd rounds, in a fresh server
process); `report` summarizes the rows.

The trace has three phases, each with its own system prompt (instructions, tool definitions and project notes) shared
by its conversations, so no phase reuses another's prefix:
- `alternate`: a main conversation and three subagents take turns one request at a time (main, sub 1, sub 2, sub 3,
  main, ...);
- `concurrent`: the main conversation dispatches, four subagents run their turns at once (each a closed loop with a
  short tool latency between its turns), then the main conversation reads their reports;
- `side`: the main conversation alternates with short side requests (a title, a summary) that share none of its
  prefix, as agent clients send between turns.

`trace --long` writes another trace, its one phase `long` (docs/dev/v1-long-context.md D13b): a main agent reads this
repository's Python files at a pinned public commit (`git show`, as `edit_trace.py`: build it in a clone that has the
commit), 4-8K tokens of `read_file` output a turn, until its prompt reaches 180K tokens; two side requests every 10
turns; once its prompt passes 150K, one subagent (the phase's system prompt, other files) runs to about 30K and the main
conversation reads its report. Replies are capped at 128-256 tokens, so the phase is bound by prefill and prefix reuse.

Every turn appends a tool result or report (a span of natural text from the judge's prompt sets) and asks for a long
answer; it generates at most its `max_tokens` (100-500), greedy with a fixed seed. The history carries the trace's own
assistant replies (natural text of the turn's length), not the engine's, so every engine reads the same prompts and a
prompt cache can reuse a conversation up to its previous prompt's end, never the generated tokens. Thinking is off
(`chat_template_kwargs.enable_thinking = false`) on every engine. Each request streams; the client stamps its first
and last content chunk and reads `usage` (`prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`).

    python bench/agent_bench.py trace --tokenizer <tokenizer.json> --out trace.json [--seed 0] [--long]
    python bench/agent_bench.py run --trace trace.json --arms arms.json --out <dir> [--rounds 3] [--gpu 0]
    python bench/agent_bench.py report <dir> [--json summary.json]

arms.json: [{"name": "h1", "cmd": "python -m holon serve <model> --host 127.0.0.1 --port {port}", "cwd": ".",
             "env": {...}}, ...]; `{port}` is filled in per start. The `trace` step needs `tokenizers`; `run` and
`report` are stdlib-only. `report` gives per phase the TTFT sum and decode by round, and the prefix hit: Σ cached over
Σ the previous prompt of the same conversation (what a prompt cache can serve), over every request after a first.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import random
import re
import shlex
import signal
import socket
import statistics
import subprocess
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SETS = ("v1-long.jsonl", "v1.jsonl")                  # judge/prompts: wiki articles, news, chat, code, agent files
COMMIT = "a748c69c9836bb57e66734e631b6e50ee61aa569"   # public main: the long phase's source (Apache-2.0)
MARKUP = re.compile(r"<\|im_(start|end)\|>(system|user|assistant)?|<think>|</think>|</?tool_(call|response)>")

# ---- the trace ----

INSTRUCTIONS = """You are the coding and research agent of a small engineering team. You work inside the team's \
repository and its document store through the tools listed below. A main agent plans the work, splits it into tasks \
and hands each task to a subagent; a subagent works on its own task until it is done and then reports back.

How to work:
- Read before you write. Open the files and documents a task names, and the ones they cite, before you propose a change.
- Keep a short plan and update it as you learn. Say which step you are on and what you expect the next call to show.
- Prefer small, reversible steps. When a command fails, read its output in full before you try again.
- Quote the exact lines you rely on, with their file and line numbers, so a reviewer can check them.
- When the evidence is incomplete, say what is missing and how you would get it; do not guess.
- Write for a colleague who has not seen the task: full sentences, concrete names, no filler.
- Report results with the numbers you measured, the command that produced them and anything that surprised you."""

TOOLS = [
    ("read_file", "Read a text file from the repository or the document store. Returns its content with line numbers. "
     "Large files are returned in pages; ask for the next page with `offset`.",
     {"path": "the file's path, relative to the repository root", "offset": "the first line to return (default 1)",
      "limit": "the number of lines to return (default 2000)"}),
    ("write_file", "Create or overwrite a text file. The previous content is kept in the undo log for this session.",
     {"path": "the file's path, relative to the repository root", "content": "the complete new content of the file"}),
    ("edit_file", "Replace one exact occurrence of a string in a file. Fails when the string is missing or occurs more "
     "than once, so include enough surrounding lines to make it unique.",
     {"path": "the file's path", "old": "the exact text to replace", "new": "the text to put in its place"}),
    ("search", "Search the repository for a regular expression. Returns matching lines with their files and line "
     "numbers, at most 200 matches, newest files first.",
     {"pattern": "a regular expression", "glob": "limit the search to files matching this glob", "context":
      "lines of context to show around each match"}),
    ("list_dir", "List a directory's entries with their sizes and modification times.",
     {"path": "the directory, relative to the repository root", "depth": "how many levels to descend (default 1)"}),
    ("run", "Run a shell command in the repository's sandbox and return its exit code, standard output and standard "
     "error. Commands time out after ten minutes; long jobs should be started in the background.",
     {"command": "the command line", "timeout": "seconds before the command is stopped", "background":
      "start the command detached and return its process id"}),
    ("fetch_doc", "Fetch a document from the team's document store by its title or identifier and return its text.",
     {"title": "the document's title or identifier", "section": "return only this section"}),
    ("web_search", "Search the public web and return the titles, addresses and summaries of the best results.",
     {"query": "the search query", "count": "how many results to return (default 8)"}),
    ("ask_user", "Ask the user a question and wait for the answer. Use it only when the task cannot go on without one.",
     {"question": "the question, with the options you see"}),
    ("dispatch", "Hand a task to a subagent. The subagent starts with this system prompt and the task text, works on "
     "its own and returns a report.", {"task": "the task, with the files and documents it concerns", "deadline":
                                       "how many tool calls the subagent may make"}),
    ("note", "Append a line to the session's notes, which every agent of the session can read.",
     {"text": "the note"}),
]

ASKS = ("Explain in your own words what this output tells us about the task, and describe in detail the next step you "
        "would take and why. Write at least 500 words.",
        "Discuss the material above in your own words: what it establishes, what contradicts what we saw earlier, and "
        "the open questions. Write at least 500 words.",
        "Write the next part of your report: what you learned from this, how it changes the plan, and which file or "
        "document you will read next. Write at least 500 words.",
        "Describe the main facts in the text above as you would to a colleague who has not read it, then say how they "
        "bear on our task. Write at least 500 words.")
SIDES = (("You write titles for conversations. Answer with the title only, at most ten words.",
          "Write a short title for a conversation that starts with this message.", 32),
         ("You summarize conversations for a list of recent sessions. Answer in two sentences.",
          "Summarize what this part of the conversation is about.", 96))


def tool_text() -> str:
    defs = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in p.items()},
        "required": [next(iter(p))]}}} for n, d, p in TOOLS]
    return "# Tools\n\nYou may call one or more of these functions:\n\n<tools>\n" + "\n".join(
        json.dumps(x) for x in defs) + "\n</tools>"


def paragraphs() -> list[str]:
    """The prompt sets' text, chat markup removed, as paragraphs of at least 200 characters (wiki sections, news
    articles, answers, code)."""
    out = []
    for name in SETS:
        for line in (ROOT / "judge" / "prompts" / name).read_text().splitlines():
            if line.strip():
                text = MARKUP.sub("\n", json.loads(line)["text"])
                for p in re.split(r"\n\s*\n| \n = = ", text):
                    p = p.strip()
                    if len(p) >= 200:
                        out.append(p)
    return list(dict.fromkeys(out))                    # (v1.jsonl repeats some of v1-long's)


class Text:
    """Spans of the paragraph pool cut to exact token counts; a conversation never reads a paragraph twice."""

    def __init__(self, tokenizer: str, rng: random.Random):
        from tokenizers import Tokenizer
        self.tok, self.rng = Tokenizer.from_file(tokenizer), rng
        self.pool = paragraphs()
        self.ids = [self.tok.encode(p, add_special_tokens=False).ids for p in self.pool]

    def take(self, n: int, used: set[int]) -> str:
        parts, have = [], 0
        while have < n:
            free = [i for i in range(len(self.pool)) if i not in used]
            i = self.rng.choice(free)
            used.add(i)
            ids = self.ids[i][:n - have]
            parts.append(self.tok.decode(ids))
            have += len(ids)
        return "\n\n".join(parts)

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)


class Source:
    """This repository's Python files at `commit` in a seeded order, read as `read_file` results of whole numbered lines
    (a large file in pages); no line is read twice in a trace."""

    def __init__(self, text: Text, rng: random.Random, commit: str):
        self.text, self.commit = text, commit
        self.files = sorted(f for f in self.git("ls-tree", "-r", "--name-only", commit).split() if f.endswith(".py"))
        rng.shuffle(self.files)
        self.path, self.lines, self.at = "", [], 0

    @staticmethod
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout

    def take(self, n: int) -> str:
        """`read_file` results of about `n` tokens: the next lines of the current file, then of the next files."""
        parts, have = [], 0
        while have < n:
            if self.at == len(self.lines):
                self.path, self.at = self.files.pop(), 0
                self.lines = self.git("show", f"{self.commit}:{self.path}").splitlines()
                continue
            body, start = [], self.at
            while self.at < len(self.lines) and have < n:
                body.append(f"{self.at + 1:6}\t{self.lines[self.at]}")
                have += self.text.count(body[-1]) + 1
                self.at += 1
            parts.append(f"read_file(path={self.path!r}, offset={start + 1}):\n" + "\n".join(body))
        return "Result of " + "\n\nResult of ".join(parts)


def conversation(text: Text, task: str, task_tokens: int, turns: int, append: tuple[int, int], kind: str,
                 rng: random.Random, notes: set[int], report: bool = False) -> dict:
    """A conversation's turns: turn 0's user message is the task; each later one a tool result (or, `report`, the
    subagents' reports) and an ask; each turn's reply in the history is natural text of its `max_tokens`. No paragraph
    repeats inside the conversation, its system prompt's `notes` included."""
    used = set(notes)
    out = []
    for i in range(turns):
        n = rng.randint(100, 500)
        if i == 0:
            user = f"{task}\n\n{text.take(task_tokens, used)}\n\n{rng.choice(ASKS)}"
        elif report:
            user = f"The subagents' reports:\n\n{text.take(rng.randint(*append), used)}\n\n{rng.choice(ASKS)}"
        else:
            tool = rng.choice(("read_file", "fetch_doc", "search", "run"))
            user = f"Result of {tool}:\n\n{text.take(rng.randint(*append), used)}\n\n{rng.choice(ASKS)}"
        out.append({"user": user, "max_tokens": n, "reply": text.take(n, used),
                    "gap": round(rng.uniform(0.1, 0.5), 3) if i else 0.0})
    return {"kind": kind, "turns": out}


def system_prompt(text: Text, system_tokens: int) -> tuple[str, set[int]]:
    """A phase's system prompt (instructions, tools, project notes) and the paragraphs its notes read."""
    head = INSTRUCTIONS + "\n\n" + tool_text() + "\n\n# Project notes\n\n"
    notes: set[int] = set()
    return head + text.take(system_tokens - text.count(head), notes), notes


def phase(text: Text, rng: random.Random, name: str, system_tokens: int) -> dict:
    system, notes = system_prompt(text, system_tokens)
    convs: dict[str, dict] = {}
    if name == "warmup":                                   # untimed: a long prompt, its follow-up (a hit), two at once
        convs["w"] = conversation(text, "Read this first.", 2000, 2, (1000, 1500), "main", rng, notes)
        for s in (1, 2):
            convs[f"x{s}"] = conversation(text, f"Side task {s}.", 1500, 1, (0, 0), "sub", rng, notes)
        stages = [[[("w", 0), ("w", 1)]], [[("x1", 0)], [("x2", 0)]]]
    elif name == "alternate":                              # 8 main turns, 3 subagents x 10, one at a time
        convs["main"] = conversation(text, "Plan the review below and dispatch its parts.", 1000, 8, (1300, 2000),
                                     "main", rng, notes)
        for s in range(1, 4):
            convs[f"sub{s}"] = conversation(text, f"Subagent task {s}: review this material.", 800, 10, (900, 1500),
                                            "sub", rng, notes)
        order = [(c, t) for t in range(10) for c in ("main", "sub1", "sub2", "sub3") if t < len(convs[c]["turns"])]
        stages = [[order]]
    elif name == "concurrent":                             # main dispatches, 4 subagents x 8 at once, main reads
        convs["main"] = conversation(text, "Split the work below into four tasks.", 1000, 2, (1500, 2500), "main",
                                     rng, notes, report=True)
        for s in range(1, 5):
            convs[f"sub{s}"] = conversation(text, f"Subagent task {s}: work through this material.", 800, 8,
                                            (1000, 1700), "sub", rng, notes)
        stages = [[[("main", 0)]], [[(f"sub{s}", t) for t in range(8)] for s in range(1, 5)], [[("main", 1)]]]
    else:                                                  # side: 12 main turns, each followed by a side request
        convs["main"] = conversation(text, "Work through the material below.", 1000, 12, (1200, 2000), "main", rng,
                                     notes)
        order = []
        for t in range(12):
            sys_, ask, n = SIDES[t % 2]
            convs[f"side{t}"] = {"kind": "side", "system": sys_, "turns": [
                {"user": f"{ask}\n\n{text.take(rng.randint(600, 1500), set())}", "max_tokens": n, "reply": "",
                 "gap": 0.0}]}
            order += [("main", t), (f"side{t}", 0)]
        stages = [[order]]
    return {"name": name, "system": system, "conversations": convs, "stages": stages}


def long_phase(text: Text, rng: random.Random, system_tokens: int, src: Source, main_tokens: int = 180_000,
               sub_at: int = 150_000, sub_tokens: int = 30_000) -> dict:
    """D13b's long agent: main turns of 4-8K tokens of source until its prompt reaches `main_tokens` (estimated from
    its messages' tokens; the template adds a few a message), two side requests after every 10th main turn, and one
    subagent after the first main turn past `sub_at`, run until its prompt reaches `sub_tokens`; the main conversation's
    next turn reads its report."""
    system, notes = system_prompt(text, system_tokens)
    convs = {c: {"kind": c, "turns": []} for c in ("main", "sub")}
    size, used, order = dict.fromkeys(convs, text.count(system)), {c: set(notes) for c in convs}, []

    def turn(cid: str, body: str) -> int:
        """Append a turn of `cid` (`body` and an ask); its prompt's size."""
        turns, n = convs[cid]["turns"], rng.randint(128, 256)
        user = f"{body}\n\n{rng.choice(ASKS)}"
        size[cid] += text.count(user) + (turns[-1]["max_tokens"] if turns else 0)
        turns.append({"user": user, "max_tokens": n, "reply": text.take(n, used[cid]),
                      "gap": round(rng.uniform(0.1, 0.5), 3) if turns else 0.0})
        order.append((cid, len(turns) - 1))
        return size[cid]

    body = ("Work through this repository's source below: read each file, say what it does and how it connects to what "
            "you read before.\n\n" + src.take(rng.randint(4000, 8000)))
    while turn("main", body) < main_tokens:
        if len(convs["main"]["turns"]) % 10 == 0:
            for k, (sys_, ask, n) in enumerate(SIDES):
                cid = f"side{len(convs['main']['turns'])}_{k}"
                convs[cid] = {"kind": "side", "system": sys_, "turns": [
                    {"user": f"{ask}\n\n{text.take(rng.randint(600, 1500), set())}", "max_tokens": n, "reply": "",
                     "gap": 0.0}]}
                order.append((cid, 0))
        if size["main"] >= sub_at and not convs["sub"]["turns"]:
            sub = ("Subagent task: read the files below and report what each one does, how they fit together and what "
                   "looks risky.\n\n" + src.take(rng.randint(4000, 8000)))
            while turn("sub", sub) < sub_tokens:
                sub = src.take(rng.randint(4000, 8000))
            body = "The subagent's report:\n\n" + text.take(rng.randint(4000, 8000), used["main"])
        else:
            body = src.take(rng.randint(4000, 8000))
    return {"name": "long", "system": system, "conversations": convs, "stages": [[order]]}


def build(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    text = Text(a.tokenizer, rng)
    trace = {"seed": a.seed, "sets": list(SETS), "tokenizer_sha256": hashlib.sha256(
        pathlib.Path(a.tokenizer).read_bytes()).hexdigest(),
        "phases": [long_phase(text, rng, a.system_tokens, Source(text, rng, a.commit))] if a.long else
        [phase(text, rng, name, a.system_tokens) for name in ("alternate", "concurrent", "side")]}
    if a.long:
        trace["commit"] = a.commit
    trace["warmup"] = phase(text, rng, "warmup", a.system_tokens)
    blob = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
    pathlib.Path(a.out).write_text(blob)
    print(f"wrote {a.out} sha256 {hashlib.sha256(blob.encode()).hexdigest()}")
    for p in [trace["warmup"], *trace["phases"]]:
        sizes = {}
        for cid, c in p["conversations"].items():
            msgs = messages(p, cid, len(c["turns"]) - 1)
            sizes[cid] = sum(text.count(m["content"]) for m in msgs) + c["turns"][-1]["max_tokens"]
        n = sum(len(lane) for stage in p["stages"] for lane in stage)
        print(f"{p['name']}: {n} requests, system {text.count(p['system'])} tokens, final contexts (est.) "
              + ", ".join(f"{k} {v} ({len(p['conversations'][k]['turns'])} turns)" for k, v in sizes.items()
                          if not k.startswith("side")))


def messages(p: dict, cid: str, turn: int, own: dict | None = None) -> list[dict]:
    """Turn `turn`'s request: the system prompt, then each earlier turn's user message and reply (the trace's, or with
    `own` the engine's own output for (cid, turn)), then this turn's user message."""
    c = p["conversations"][cid]
    out = [{"role": "system", "content": c.get("system", p["system"])}]
    for i in range(turn + 1):
        out.append({"role": "user", "content": c["turns"][i]["user"]})
        if i < turn:
            out.append({"role": "assistant", "content": own[cid, i] if own is not None else c["turns"][i]["reply"]})
    return out


# ---- the client ----

def chat(port: int, msgs: list[dict], max_tokens: int, timeout: float = 3600) -> dict:
    """One streamed request: client stamps (s, from the send) of the first and last content chunk, the usage, and the
    output text. A finish other than `stop` or `length` (an engine's `error`) is an error."""
    body = {"model": "default", "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "seed": 1,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    first = last = None
    usage, finish, parts = None, None, []
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            return {"error": f"HTTP {r.status}: {r.read()[:300].decode(errors='replace')}"}
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            c = json.loads(data)
            if c.get("error"):
                return {"error": json.dumps(c["error"])[:300]}
            for ch in c.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    now = time.perf_counter() - t0
                    first = now if first is None else first
                    last = now
                    parts.append(piece)
                finish = ch.get("finish_reason") or finish
            if c.get("usage"):
                usage = c["usage"]
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        conn.close()
    end = time.perf_counter() - t0
    if usage is None or first is None or finish not in ("stop", "length"):
        return {"error": f"finish {finish}, usage {usage is not None}, content {first is not None}",
                "end": round(end, 4), "text": "".join(parts)}
    n = usage.get("completion_tokens", 0)
    return {"ttft": round(first, 4), "end": round(end, 4), "decode_s": round(last - first, 4),
            "prompt": usage.get("prompt_tokens", 0),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "completion": n, "finish": finish, "text": "".join(parts)}


def run_phase(port: int, p: dict, t_run: float, own: bool = False) -> tuple[list[dict], float]:
    """The phase's stages in order, each stage's lanes at once, each lane's requests one after another; `own`: the
    history carries the engine's own replies."""
    rows, lock, replies = [], threading.Lock(), {}

    def lane(refs: list) -> None:
        for cid, t in refs:
            turn = p["conversations"][cid]["turns"][t]
            time.sleep(turn["gap"])
            sent = time.perf_counter() - t_run
            r = chat(port, messages(p, cid, t, replies if own else None), turn["max_tokens"])
            replies[cid, t] = r.get("text", "")
            with lock:
                rows.append({"phase": p["name"], "conv": cid, "kind": p["conversations"][cid]["kind"], "turn": t,
                             "sent": round(sent, 3), "max_tokens": turn["max_tokens"]} | r)

    t0 = time.perf_counter()
    for stage in p["stages"]:
        threads = [threading.Thread(target=lane, args=(refs,)) for refs in stage]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    return sorted(rows, key=lambda r: r["sent"]), round(time.perf_counter() - t0, 3)


# ---- servers and samplers ----

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tree(root: int) -> list[int]:
    """`root` and its descendants, from /proc."""
    parent = {}
    for d in pathlib.Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                parent[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += [c for c, pp in parent.items() if pp == p]
    return out


def rss_kib(pids: list[int]) -> int:
    """Resident memory of `pids` (pinned host buffers are not in it: the host's MemAvailable drop is the RAM figure)."""
    total = 0
    for p in pids:
        try:
            m = re.search(r"VmRSS:\s+(\d+)", pathlib.Path(f"/proc/{p}/status").read_text())
            total += int(m.group(1)) if m else 0
        except OSError:
            pass
    return total


def mem_available_mib() -> int:
    return int(re.search(r"MemAvailable:\s+(\d+)", pathlib.Path("/proc/meminfo").read_text()).group(1)) >> 10


def vram_mib(gpu: int) -> int:
    q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    return int(q) if q.isdigit() else 0


class Sampler(threading.Thread):
    """Each second: VRAM (nvidia-smi), the server tree's RSS and the host's MemAvailable; peaks by phase mark."""

    def __init__(self, gpu: int, pid: int):
        super().__init__(daemon=True)
        self.gpu, self.pid, self.halt, self.mark = gpu, pid, threading.Event(), "start"
        self.peaks: dict[str, dict] = {}

    def run(self) -> None:
        while not self.halt.wait(1.0):
            v, r, m = vram_mib(self.gpu), rss_kib(tree(self.pid)), mem_available_mib()
            p = self.peaks.setdefault(self.mark, {"vram_mib": 0, "rss_mib": 0, "min_available_mib": 1 << 40})
            p["vram_mib"] = max(p["vram_mib"], v)
            p["rss_mib"] = max(p["rss_mib"], r >> 10)
            p["min_available_mib"] = min(p["min_available_mib"], m)


def settle(gpu: int, base: dict, timeout: float = 900) -> str | None:
    """Wait for the previous server to let go: no compute process on the GPU, its memory back at the baseline, and the
    host's MemAvailable within 2 GiB of the baseline (pinned memory takes a while to return). None, or why not."""
    deadline, why = time.monotonic() + timeout, ""
    smi = ["nvidia-smi", "-i", str(gpu), "--format=csv,noheader,nounits", "--query-compute-apps=pid"]
    while time.monotonic() < deadline:
        apps = subprocess.run(smi, capture_output=True, text=True).stdout.split()
        used, avail = vram_mib(gpu), mem_available_mib()
        if not apps and used <= base["vram_mib"] + 512 and avail >= base["available_mib"] - 2048:
            return None
        why = f"{len(apps)} GPU processes, {used} MiB VRAM, {avail} MiB available"
        time.sleep(5)
    return why


def ready(port: int, proc: subprocess.Popen, deadline: float) -> str | None:
    """None once `/v1/models` answers 200; else why not."""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return f"exited with {proc.returncode} before ready"
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/v1/models")
            if conn.getresponse().status == 200:
                return None
        except OSError:
            pass
        time.sleep(2)
    return "not ready in time"


def metrics(port: int) -> bytes | None:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        return resp.read() if resp.status == 200 else None
    except OSError:
        return None


def stop(proc: subprocess.Popen) -> None:
    """SIGINT to the server's process group (a clean exit), SIGKILL after 3 min."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run_arm(arm: dict, trace: dict, a: argparse.Namespace, base: dict, log: pathlib.Path) -> dict:
    out: dict = {}
    if why := settle(a.gpu, base):
        return {"error": f"not settled: {why}"}
    port = free_port()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               **{k: str(v) for k, v in arm.get("env", {}).items()})
    out["available_before_mib"] = mem_available_mib()
    t_start = time.monotonic()
    with open(log, "w") as f:
        proc = subprocess.Popen(shlex.split(arm["cmd"].format(port=port)), cwd=arm.get("cwd") or None, env=env,
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = Sampler(a.gpu, proc.pid)
    sampler.start()
    try:
        if why := ready(port, proc, time.monotonic() + a.start_timeout):
            out |= {"error": f"start: {why}", "refused": proc.poll() is not None}
            return out
        out["ready_s"] = round(time.monotonic() - t_start, 1)
        sampler.mark = "warmup"
        warm, _ = run_phase(port, trace["warmup"], time.perf_counter())
        if errs := [w["error"] for w in warm if "error" in w]:
            out |= {"error": f"warm-up: {errs[0]}", "warmup": warm}
            return out
        t_run = time.perf_counter()
        rows, walls = [], {}
        for p in trace["phases"]:
            sampler.mark = p["name"]
            r, walls[p["name"]] = run_phase(port, p, t_run, own=a.own_replies)
            rows += r
            if (m := metrics(port)) is not None:      # the server's own counters after each phase (kept raw, local)
                log.with_suffix(f".{p['name']}.metrics").write_bytes(m)
        out |= {"rows": rows, "wall_s": walls, "total_wall_s": round(time.perf_counter() - t_run, 3),
                "warmup_ttft": [w["ttft"] for w in warm]}
        return out
    finally:
        sampler.halt.set()
        stop(proc)
        sampler.join()
        out["peaks"], out["exit_code"] = sampler.peaks, proc.returncode


def orchestrate(a: argparse.Namespace) -> None:
    trace = json.loads(pathlib.Path(a.trace).read_text())
    arms = json.loads(pathlib.Path(a.arms).read_text())
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw.jsonl"
    prior = [json.loads(x) for x in raw.read_text().splitlines()] if raw.exists() else []
    if any(r.get("own_replies", False) != a.own_replies for r in prior):
        raise SystemExit(f"{out}: holds runs of the other history mode (--own-replies); use another --out")
    done = {(r["round"], r["arm"]) for r in prior if "error" not in r}
    base_file = out / "baseline.json"                  # the idle node, measured once before the first arm
    if not base_file.exists():
        base_file.write_text(json.dumps({"vram_mib": vram_mib(a.gpu), "available_mib": mem_available_mib()}))
    base = json.loads(base_file.read_text())
    only = set(a.only or [])
    for rnd in range(a.first_round, a.first_round + a.rounds):
        for arm in (arms if rnd % 2 == 0 else arms[::-1]):
            if (rnd, arm["name"]) in done or (only and arm["name"] not in only):
                continue
            print(f"{datetime.datetime.now().isoformat(timespec='seconds')} round {rnd} {arm['name']}", flush=True)
            r = {"round": rnd, "arm": arm["name"], "date": datetime.date.today().isoformat(),
                 "own_replies": a.own_replies} | run_arm(arm, trace, a, base, out / f"r{rnd}_{arm['name']}.log")
            errs = sum(1 for x in r.get("rows", []) if "error" in x)
            print(f"  wall {r.get('total_wall_s')} s, ready {r.get('ready_s')} s, request errors {errs}"
                  + (f", ERROR {r['error']}" if "error" in r else ""), flush=True)
            with open(raw, "a") as f:
                f.write(json.dumps(r) + "\n")


# ---- the report ----

def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo = int(k)
    return round(xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo), 3)


def ngrams(words: list[str], n: int) -> list[tuple]:
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def text_checks(row: dict, prompt: str) -> dict:
    """The output's share of word 8-grams found in its prompt (copying, which lookup drafting turns into speed) and of
    distinct word 4-grams (a loop collapses it)."""
    words = row.get("text", "").split()
    out8, out4 = ngrams(words, 8), ngrams(words, 4)
    seen = set(ngrams(prompt.split(), 8)) if out8 else set()
    return {"copy8": sum(g in seen for g in out8) / len(out8) if out8 else 0.0,
            "distinct4": len(set(out4)) / len(out4) if out4 else 1.0}


def cell(rows: list[dict]) -> dict:
    """TTFT percentiles; decode as Σ (tokens − 1) / Σ (last − first chunk) over replies of 64 tokens or more (short
    ones are a chunk or two); prompt, re-read and completion tokens; the prefix hit (Σ cached / Σ `prefix`, the
    previous prompt of the request's conversation); errors."""
    ok = [r for r in rows if "error" not in r]
    ttft = [r["ttft"] for r in ok]
    long = [r for r in ok if r["completion"] >= 64 and r["decode_s"] > 0]
    pre = [r for r in ok if r.get("prefix")]
    return {"requests": len(rows), "errors": len(rows) - len(ok), "ttft_p50": pct(ttft, 0.5),
            "ttft_p90": pct(ttft, 0.9), "ttft_sum": round(sum(ttft), 2),
            "decode_tps": round(sum(r["completion"] - 1 for r in long) / sum(r["decode_s"] for r in long), 1)
            if long else None,
            "prompt_tokens": sum(r["prompt"] for r in ok), "reread_tokens": sum(r["prompt"] - r["cached"] for r in ok),
            "completion_tokens": sum(r["completion"] for r in ok),
            "max_prompt": max((r["prompt"] for r in ok), default=0),
            "prefix_tokens": sum(r["prefix"] for r in pre), "prefix_hit": round(sum(
                min(r["cached"], r["prefix"]) for r in pre) / sum(r["prefix"] for r in pre), 4) if pre else None,
            "copy8_mean": round(statistics.mean(r["copy8"] for r in ok), 4) if ok and "copy8" in ok[0] else None,
            "loops": sum(1 for r in ok if r.get("distinct4", 1.0) < 0.5)}


def agreement(runs: list[dict], ref: str) -> dict:
    """Each arm's outputs against the reference arm's for the same request and round: the common prefix in words and
    the share of identical outputs, split by whether the arm served part of the prompt from its cache. Greedy outputs
    drift with numerics alone (the cold split is that baseline); a wrong restored state diverges within a few words."""
    key = lambda r, x: (r["round"], x["phase"], x["conv"], x["turn"])  # noqa: E731
    base = {key(r, x): x.get("text", "").split() for r in runs if r["arm"] == ref for x in r.get("rows", [])
            if "error" not in x}
    out: dict = {}
    for arm in dict.fromkeys(r["arm"] for r in runs if r["arm"] != ref):
        split: dict = {"cold": [], "warm": []}
        for r in runs:
            for x in r.get("rows", []) if r["arm"] == arm else []:
                if "error" in x or (b := base.get(key(r, x))) is None:
                    continue
                w = x.get("text", "").split()
                n = next((i for i, (u, v) in enumerate(zip(w, b, strict=False)) if u != v), min(len(w), len(b)))
                split["warm" if x["cached"] > 0 else "cold"].append((n, w == b))
        out[arm] = {k: {"requests": len(v), "prefix_words_p10": pct([n for n, _ in v], 0.1),
                        "prefix_words_p50": pct([n for n, _ in v], 0.5),
                        "identical": round(sum(e for _, e in v) / len(v), 3) if v else None}
                    for k, v in split.items()}
    return out


def summarize(runs: list[dict], trace: dict | None) -> dict:
    """Per arm: pooled cells over its rounds (all requests, by phase, by kind), each round's own cells and walls, the
    peaks. With the trace, each output's copy and loop checks."""
    phases = {p["name"]: p for p in trace["phases"]} if trace else {}
    out: dict = {}
    for arm in dict.fromkeys(r["arm"] for r in runs):
        mine = [r for r in runs if r["arm"] == arm]
        good = [r for r in mine if "rows" in r]
        for r in good:
            prompts = {(x["phase"], x["conv"], x["turn"]): x["prompt"] for x in r["rows"] if "error" not in x}
            for x in r["rows"]:
                x["prefix"] = prompts.get((x["phase"], x["conv"], x["turn"] - 1), 0)
                if x["phase"] in phases and "error" not in x and not r.get("own_replies"):
                    prompt = "\n".join(m["content"] for m in messages(phases[x["phase"]], x["conv"], x["turn"]))
                    x |= text_checks(x, prompt)
        rows = [x for r in good for x in r["rows"]]
        names = list(dict.fromkeys(x["phase"] for x in rows))
        peaks = [(r, p) for r in mine for p in r.get("peaks", {}).values()]
        out[arm] = {
            "rounds": [r["round"] for r in good], "failed_runs": [r.get("error") for r in mine if "rows" not in r],
            "all": cell(rows),
            "phase": {p: cell([x for x in rows if x["phase"] == p]) for p in names},
            "kind": {k: cell([x for x in rows if x["kind"] == k]) for k in ("main", "sub", "side")},
            "by_round": [{"round": r["round"], "total_wall_s": r["total_wall_s"], "wall_s": r["wall_s"],
                          "all": cell(r["rows"]), "phase": {p: cell([x for x in r["rows"] if x["phase"] == p])
                                                            for p in names}} for r in good],
            "ready_s": [r.get("ready_s") for r in mine],
            "peak_vram_mib": max((p["vram_mib"] for _, p in peaks), default=None),
            "peak_rss_mib": max((p["rss_mib"] for _, p in peaks), default=None),
            "host_drop_mib": max((r["available_before_mib"] - p["min_available_mib"] for r, p in peaks
                                  if "available_before_mib" in r), default=None)}
    return out


def report(a: argparse.Namespace) -> None:
    runs = [json.loads(x) for x in (pathlib.Path(a.dir) / "raw.jsonl").read_text().splitlines()]
    s = summarize(runs, json.loads(pathlib.Path(a.trace).read_text()) if a.trace else None)
    print("| arm | rounds | TTFT p50 / p90 s (a, b, c) | wall s (median) | decode tok/s (a, b, c) | re-read tokens "
          "per run | errors | peak VRAM MiB | host RAM drop MiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, x in s.items():
        n = max(len(x["rounds"]), 1)
        walls = [r["total_wall_s"] for r in x["by_round"]]
        ph = x["phase"].values()
        print(f"| {arm} | {len(x['rounds'])} | " + ", ".join(f"{c['ttft_p50']} / {c['ttft_p90']}" for c in ph)
              + f" | {statistics.median(walls) if walls else None} | " + ", ".join(str(c["decode_tps"]) for c in ph)
              + f" | {x['all']['reread_tokens'] // n} | {x['all']['errors']} | {x['peak_vram_mib']} | "
              f"{x['host_drop_mib']} |")
    print("\n| arm | phase | requests | errors | TTFT sum s by round | decode tok/s by round | prefix hit (of "
          "tokens) | largest prompt |\n|---|---|---|---|---|---|---|---|")
    for arm, x in s.items():
        for p, c in x["phase"].items():
            by = [b["phase"][p] for b in x["by_round"] if p in b["phase"]]
            print(f"| {arm} | {p} | {c['requests']} | {c['errors']} | " + ", ".join(str(b["ttft_sum"]) for b in by)
                  + " | " + ", ".join(str(b["decode_tps"]) for b in by)
                  + f" | {c['prefix_hit']} ({c['prefix_tokens']}) | {c['max_prompt']} |")
    if a.ref:
        g = agreement(runs, a.ref)
        print(f"\n| arm | vs {a.ref}, cold: n, prefix words p10 / p50, identical | warm: n, prefix words p10 / p50, "
              "identical |\n|---|---|---|")
        for arm, x in g.items():
            print(f"| {arm} | " + " | ".join(f"{c['requests']}, {c['prefix_words_p10']} / {c['prefix_words_p50']}, "
                                            f"{c['identical']}" for c in x.values()) + " |")
        s = {"arms": s, "agreement": {"ref": a.ref, "arms": g}}
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(s, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--tokenizer", required=True, help="the model's tokenizer.json (sizes the spans)")
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--system-tokens", type=int, default=6000)
    t.add_argument("--long", action="store_true", help="write the long trace (its one phase `long`) instead")
    t.add_argument("--commit", default=COMMIT, help="the commit the long phase's source is read at")
    r = sub.add_parser("run")
    r.add_argument("--trace", required=True)
    r.add_argument("--arms", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--first-round", type=int, default=0, help="the first round's number (ABBA parity follows it)")
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--only", nargs="*", help="run only these arms")
    r.add_argument("--own-replies", action="store_true", help="the history carries the engine's own replies")
    r.add_argument("--start-timeout", type=float, default=1800)
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--trace", help="the run's trace: adds the copy and loop checks of each output")
    p.add_argument("--json")
    p.add_argument("--ref", help="an arm whose outputs the others are compared with (a cold-cache arm)")
    a = ap.parse_args()
    {"trace": build, "run": orchestrate, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
