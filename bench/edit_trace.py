"""An edit-heavy decode workload: requests whose replies copy text from their own prompt, as a coding agent's file
rewrites, edit turns and quoted tool output do (docs/dev/v1-qwen4-lookup.md §5). It writes a request plan in
`offload_ctx.py`'s `requests.json` form, so `offload_ctx.py run --requests <plan>` times it on every engine there
(Holon in process, Strata's `--serve` with raw ids, llama-server), batch 1, greedy, each request generating its
`--output` tokens.

Material is public only: Python files of this repository (Apache-2.0) read at a pinned commit (`git show`), so the
plan is the same wherever it is built. The prompts are rendered by the model's own chat template (its Holon bundle,
thinking off), the ids every engine reads. Three kinds, each over its own files:
- `rewrite`: a file in a code block and an instruction to rename one of its functions everywhere and reply with the
  whole file (the reply copies the file with a few changed lines);
- `edit`: an agent's turn: its instructions, three files read through a `read_file` tool (line-numbered, as agent
  tools return them), then a request to change one function, answered through an `edit_file` call whose `old` is the
  function's current text and whose `new` its changed text (two copies, the second with edits);
- `quote`: a tool's output (a line-numbered file) and a request to quote one function exactly, then explain it.
Every reply is longer than `--output` (a request's target text is at least `--output` tokens), so a fixed-length,
ignore-EOS run times copying, not the text after the reply.

    python bench/edit_trace.py --model <model id or path> --out requests.json [--commit <sha>] [--output 256]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMIT = "b88c6ad4"                                  # public main when the tool was written
# (kind, target file, the files an edit turn reads before it): each a public file of this repository
FILES = {
    "rewrite": ["std/holon_std/spec/rejection/verifier.py", "bench/clock_check.py", "std/holon_std/tiered/fit.py"],
    "edit": ["plugins/holon_plugins/drafters/mtp/plugin.py", "std/holon_std/sampling/sampler.py",
             "std/holon_std/weights/hf/source.py"],
    "quote": ["judge/holon_judge/snapshot.py", "std/holon_std/weights/gguf/hub.py", "plugins/holon_plugins/host.py"],
}
WARMUP = "std/holon_std/spec/fixed_k/plugin.py"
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


def requests(commit: str, output: int, render, count) -> tuple[dict, list[dict]]:
    out = []
    for path in FILES["rewrite"]:
        text = show(commit, path)
        name = next(n for n, _ in functions(text) if text.count(n) >= 2 and not n.startswith("__"))
        msgs = [{"role": "user", "content": f"Here is `{path}`:\n\n```python\n{text}```\n\nRename `{name}` to "
                 f"`{name}_v2` everywhere in this file. Reply with the whole updated file in one code block and "
                 f"nothing else."}]
        out.append(("rewrite", path, msgs, count(text)))
    for i, path in enumerate(FILES["edit"]):
        reads = [p for p in FILES["edit"] if p != path] + [path]       # the target read last, two others before it
        msgs = [{"role": "system", "content": AGENT}, {"role": "user", "content": f"Add input validation to the "
                 f"longest function in `{path}`; first read the files it works with."}]
        for j, p in enumerate(reads):
            msgs += [call("read_file", {"path": p}, j),
                     {"role": "tool", "tool_call_id": f"call_{j}", "content": numbered(show(commit, p))}]
        name, body = next(f for f in functions(show(commit, path)) if count(f[1]) >= output)
        msgs.append({"role": "user", "content": f"Now edit `{name}` in `{path}`: at its start, raise ValueError "
                     f"on an invalid argument. `old` is the whole current function."})
        out.append(("edit", path, msgs, count(body)))
    for path in FILES["quote"]:
        text = show(commit, path)
        name, body = next(f for f in functions(text) if count(f[1]) >= output)
        msgs = [call("read_file", {"path": path}, 0),
                {"role": "tool", "tool_call_id": "call_0", "content": numbered(text)},
                {"role": "user", "content": f"Quote the function `{name}` from that output exactly, without the line "
                 f"numbers, in one code block; then explain what it does in one paragraph."}]
        msgs.insert(0, {"role": "user", "content": f"Show me how `{path}` works."})
        out.append(("quote", path, msgs, count(body)))
    reqs = []
    for kind, path, msgs, target in out:
        if target < output:
            raise SystemExit(f"{kind} {path}: the reply's target text is {target} tokens, under --output {output}")
        ids = render(msgs)
        reqs.append({"key": f"{kind}/{pathlib.Path(path).stem}", "context": len(ids), "path": path,
                     "target_tokens": target, "ids": ids})
    text = show(commit, WARMUP)
    warm = render([{"role": "user", "content": f"```python\n{text}```\n\nReply with this file unchanged."}])
    return {"ids": warm, "output": 64}, reqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the model whose bundle renders the prompts (a Holon model id)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=COMMIT, help="the commit the files are read at")
    ap.add_argument("--output", type=int, default=256, help="the tokens each request will generate (offload_ctx's)")
    a = ap.parse_args()
    from holon.core.assembly import resolve_model
    from holon.core.engine import EngineConfig
    from holon.core.plugins import PluginSet, discover
    source, plugin = resolve_model(PluginSet(discover()), EngineConfig(a.model))
    bundle = plugin.bundle(source)

    def render(msgs: list[dict]) -> list[int]:
        return list(bundle.render_chat(msgs, tools=TOOLS if any("tool_calls" in m for m in msgs) else None,
                                       enable_thinking=False))

    def count(text: str) -> int:
        return len(bundle.tokenizer.encode(text))

    warm, reqs = requests(a.commit, a.output, render, count)
    corpus = [r["ids"] for r in reqs]
    plan = {"corpus": f"edit@{a.commit}", "corpus_tokens": sum(map(len, corpus)),
            "corpus_sha256": hashlib.sha256(json.dumps(corpus).encode()).hexdigest(), "warmup": warm,
            "requests": reqs}
    pathlib.Path(a.out).write_text(json.dumps(plan))
    for r in reqs:
        print(f"{r['key']:28} context {r['context']:6}  target {r['target_tokens']:5}")


if __name__ == "__main__":
    main()
