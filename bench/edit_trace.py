"""An edit-heavy decode workload: requests whose replies copy text from their own prompt, as a coding agent's file
rewrites, edit turns and quoted tool output do (docs/dev/v1-qwen4-lookup.md D8). It writes a request plan in
`offload_ctx.py`'s `requests.json` form, so `offload_ctx.py run --requests <plan>` times it on every engine there
(Holon in process, Strata's `--serve` with raw ids, llama-server), batch 1, greedy.

Material is public only: Python files of this repository (Apache-2.0) read at a pinned commit (`git show`: run it in a
clone that has the commit), so the plan is the same wherever it is built. The prompts are rendered by the model's own
chat template (its Holon bundle, thinking off), the ids every engine reads. Four kinds, three requests each, each over
its own files (two disjoint sets of files, `--set`):
- `rewrite`: a file in a code block and an instruction to rename one of its functions everywhere and reply with the
  whole file (the reply copies the file with a few changed lines);
- `edit`: an agent's turn: its instructions, three files read through a `read_file` tool (line-numbered, as agent
  tools return them), then a request to change one function, answered through an `edit_file` call whose `old` is the
  function's current text and whose `new` its changed text (two copies, the second with edits);
- `short`: the same agent, one file read, and a one-line change answered by an `edit_file` call over the line and its
  neighbours (a few copied lines: the common agent edit);
- `quote`: a tool's output (a line-numbered file) and a request to quote one function exactly, then explain it.
A request generates its whole reply: `write` caps each one's tokens (`output`); `trim` then sets each to the length of
the reply a reference run produced (the ids an `offload_ctx.py` Holon arm records, up to its first end-of-turn token),
so every arm and engine times the same reply, run past EOS for none (ignore-EOS at that length).

    python bench/edit_trace.py write --model <model file or id> --out plan.json [--commit <sha>] [--set a|b]
    python bench/edit_trace.py trim --model <model> --plan plan.json --raw <run>/raw.jsonl --arm <arm> \\
        --out trimmed.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMIT = "b88c6ad4185c962154221a7127d60963e9307423"      # public main when the tool was written
SETS = {   # each kind's target files: public files of this repository, two disjoint sets of like sizes ("b" held out
    "a": {  # from the tuning of docs/dev/v1-qwen4-lookup.md, which judges both)
        "rewrite": ["std/holon_std/spec/rejection/verifier.py", "bench/clock_check.py", "std/holon_std/tiered/fit.py"],
        "edit": ["plugins/holon_plugins/drafters/mtp/plugin.py", "std/holon_std/sampling/sampler.py",
                 "std/holon_std/weights/hf/source.py"],
        "short": ["std/holon_std/spec/greedy/verifier.py", "plugins/holon_plugins/drafters/ngram/plugin.py",
                  "std/holon_std/moe/units.py"],
        "quote": ["judge/holon_judge/snapshot.py", "std/holon_std/weights/gguf/hub.py",
                  "plugins/holon_plugins/host.py"],
    },
    "b": {
        "rewrite": ["std/holon_std/tiered/move.py", "judge/holon_judge/modes.py",
                    "plugins/holon_plugins/placement/promote/plugin.py"],
        "edit": ["std/holon_std/weights/gguf/source.py", "judge/holon_judge/placement.py",
                 "std/holon_std/state/recurrent/kind.py"],
        "short": ["std/holon_std/spec/fixed_k/plugin.py", "std/holon_std/tiered/residency.py",
                  "std/holon_std/mixers/gqa/units.py"],
        "quote": ["tools/holon_tools/locks.py", "bench/timeline.py", "std/holon_std/spec/mtp_head/units.py"],
    },
}
WARMUP = "core/holon/api/batch.py"      # 2.3K tokens: its copy's steps reach past 2,051 tokens (Qwen4's dense
                                       # attention limit), so no timed step meets a graph captured on first use
AGENT = ("You are a coding agent working in a Python repository. Read files with `read_file`; change them with "
         "`edit_file`, whose `old` must be the exact current text (copied character for character, indentation "
         "included) and `new` its replacement. Make one call per turn and no other text.")
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file; returns numbered lines.",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}},
         {"type": "function", "function": {"name": "edit_file", "description": "Replace `old` with `new` in a file.",
                                           "parameters": {"type": "object", "properties": {
                                               "path": {"type": "string"}, "old": {"type": "string"},
                                               "new": {"type": "string"}}, "required": ["path", "old", "new"]}}}]


def show(commit: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout


def numbered(text: str) -> str:
    return "\n".join(f"{i:6}\t{line}" for i, line in enumerate(text.splitlines(), 1))


def functions(text: str) -> list[tuple[str, str]]:
    """The file's functions and methods (name, source), longest first."""
    lines = text.splitlines()
    out = [(n.name, "\n".join(lines[n.lineno - 1 - len(n.decorator_list): n.end_lineno]))
           for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    return sorted(out, key=lambda f: -len(f[1]))


def call(name: str, args: dict, i: int) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": f"call_{i}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


def read(path: str, text: str, i: int) -> list[dict]:
    return [call("read_file", {"path": path}, i),
            {"role": "tool", "tool_call_id": f"call_{i}", "content": numbered(text)}]


def requests(commit: str, files: dict[str, list[str]], render, count) -> tuple[dict, list[dict]]:
    """The warm-up and the timed requests, each with its token cap (`output`: the reply's text and some to spare)."""
    out = []
    for path in files["rewrite"]:
        text = show(commit, path)
        tree = ast.parse(text)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        name = next(n for n, _ in functions(text) if n in names and not n.startswith("__"))   # one it calls too
        msgs = [{"role": "user", "content": f"Here is `{path}`:\n\n```python\n{text}```\n\nRename `{name}` to "
                 f"`{name}_v2` everywhere in this file. Reply with the whole updated file in one code block and "
                 f"nothing else."}]
        out.append(("rewrite", path, msgs, count(text) + 256))
    for path in files["edit"]:
        msgs = [{"role": "system", "content": AGENT}, {"role": "user", "content": f"Add input validation to the "
                 f"longest function in `{path}`; first read the files it works with."}]
        for j, p in enumerate([p for p in files["edit"] if p != path] + [path]):   # the target last, two before it
            msgs += read(p, show(commit, p), j)
        name, body = functions(show(commit, path))[0]
        msgs.append({"role": "user", "content": f"Now edit `{name}` in `{path}`: at its start, raise ValueError "
                     f"on an invalid argument. `old` is the whole current function."})
        out.append(("edit", path, msgs, 2 * count(body) + 384))
    for path in files["short"]:
        text = show(commit, path)
        lines = text.splitlines()
        body = functions(text)[0][1].splitlines()
        line = next(x for x in body[len(body) // 2:] if x.strip() and not x.strip().startswith("#")
                    and lines.count(x) == 1)
        msgs = [{"role": "system", "content": AGENT},
                {"role": "user", "content": f"Mark the line `{line.strip()}` in `{path}` as checked."}]
        msgs += read(path, text, 0)
        msgs.append({"role": "user", "content": "Add the comment `# checked` at the end of that line. `old` is the "
                     "line with the line before and after it."})
        out.append(("short", path, msgs, 384))
    for path in files["quote"]:
        text = show(commit, path)
        name, body = functions(text)[0]
        msgs = [{"role": "user", "content": f"Show me how `{path}` works."}, *read(path, text, 0),
                {"role": "user", "content": f"Quote the function `{name}` from that output exactly, without the line "
                 f"numbers, in one code block; then explain what it does in one paragraph."}]
        out.append(("quote", path, msgs, count(body) + 512))
    reqs = []
    for kind, path, msgs, cap in out:
        ids = render(msgs)
        reqs.append({"key": f"{kind}/{pathlib.Path(path).stem}", "context": len(ids), "path": path, "output": cap,
                     "ids": ids})
    warm = render([{"role": "user", "content": f"```python\n{show(commit, WARMUP)}```\n\nReply with this file "
                    f"unchanged."}])
    return {"ids": warm, "output": 64}, reqs


def bundle(model: str):
    from holon.core.assembly import resolve_model
    from holon.core.engine import EngineConfig
    from holon.core.plugins import PluginSet, discover
    source, plugin = resolve_model(PluginSet(discover()), EngineConfig(model))
    return source, plugin.bundle(source)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="build the plan, each reply capped")
    w.add_argument("--model", required=True, help="the model whose bundle renders the prompts (its file or id)")
    w.add_argument("--out", required=True)
    w.add_argument("--commit", default=COMMIT, help="the commit the files are read at")
    w.add_argument("--set", default="a", choices=sorted(SETS), help="the file set (b: held out from the tuning)")
    t = sub.add_parser("trim", help="set each request's tokens to a reference run's reply")
    t.add_argument("--model", required=True, help="the model (its end-of-turn ids)")
    t.add_argument("--plan", required=True)
    t.add_argument("--raw", required=True, help="an offload_ctx.py run's raw.jsonl with a Holon arm's ids")
    t.add_argument("--arm", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    source, b = bundle(a.model)
    if a.cmd == "trim":
        plan = json.loads(pathlib.Path(a.plan).read_text())
        ref = next(json.loads(x) for x in pathlib.Path(a.raw).read_text().splitlines() if json.loads(x)["arm"] == a.arm)
        stop = set(source.eos_token_ids)
        for r in plan["requests"]:
            ids = ref["results"][r["key"]]["ids"]
            r["output"] = next((i for i, x in enumerate(ids) if x in stop), len(ids))
            print(f"{r['key']:28} context {r['context']:6}  reply {r['output']:5}")
        pathlib.Path(a.out).write_text(json.dumps(plan))
        return

    def render(msgs: list[dict]) -> list[int]:
        return list(b.render_chat(msgs, tools=TOOLS if any("tool_calls" in m for m in msgs) else None,
                                  enable_thinking=False))

    warm, reqs = requests(a.commit, SETS[a.set], render, lambda text: len(b.tokenizer.encode(text)))
    corpus = [r["ids"] for r in reqs]
    name = "edit" if a.set == "a" else f"edit-{a.set}"
    plan = {"corpus": f"{name}@{a.commit}", "corpus_tokens": sum(map(len, corpus)),
            "corpus_sha256": hashlib.sha256(json.dumps(corpus).encode()).hexdigest(), "warmup": warm,
            "requests": reqs}
    pathlib.Path(a.out).write_text(json.dumps(plan))
    for r in reqs:
        print(f"{r['key']:28} context {r['context']:6}  cap {r['output']:5}")


if __name__ == "__main__":
    main()
