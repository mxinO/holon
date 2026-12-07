"""No private infrastructure details in files that would be published.

Checks every tracked or trackable (non-ignored) file — recordings' safetensors metadata included — for absolute user
paths, machine details (CPU models, memory generations, driver versions: records name the GPU and nothing else of
the host), plus the host/cluster/user patterns listed one regex per line in the untracked `.private-patterns` file,
so the names themselves never enter the repo. A worktree without its own copy reads the main checkout's; with
neither, a note says those patterns went unchecked (not under CI, which has none by design).

`--wheels DIR` scans built wheels instead (docs/dev/v1-pip.md D10.6, before any upload): every member, binaries
through their printable strings (what a compiled module embeds: `__FILE__`, header paths), RECORD and METADATA
included. A binary is held to the path and host/user patterns only: its compressed device code reads as random text,
where the machine patterns (a CPU model is four digits and an X) match by chance, and a build host's details reach a
binary only as paths and names.
"""
from __future__ import annotations

import functools
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import zipfile

from _common import ROOT, fail

GENERIC = [r"/home/[\w.-]+", r"/Users/[\w.-]+", r"/scratch[\w.-]*/"]
MACHINE = [r"\b(?:EPYC|Xeon|Threadripper|Ryzen)\b", r"\bCore\(TM\)", r"\bZen ?[1-6]\b", r"\bDDR[3-6]\b",
           r"\bdriver[ _:=\"]{1,4}\d{3}\.\d+",
           r"\b[1-9]\d{3}X(?:3D)?\b", r"\bi[3579]-\d{4,5}[A-Z]{0,2}\b", r"\bLinux \d+\.\d{2,}"]
# Upstream files (public, pinned by SHA256SUMS or a commit) can match the patterns; our patches on them are checked.
VENDORED = ("plugins/holon_plugins/kernels/ggml_cuda/vendor/", "plugins/holon_plugins/kernels/ggml_cpu/vendor/",
            "std/holon_std/vendor/gguf/", "docs/dev/spikes/s2_gguf/third_party/")
SELF = "scripts/ci/check_private.py"         # its patterns name what they look for


@functools.cache
def _local() -> pathlib.Path | None:
    """The untracked `.private-patterns`: this checkout's, else the main checkout's (a worktree's git common dir's
    parent), else None with a note."""
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True)
    homes = [ROOT] + ([(ROOT / common.stdout.strip()).resolve().parent] if common.returncode == 0 else [])
    if found := next((h / ".private-patterns" for h in homes if (h / ".private-patterns").is_file()), None):
        return found
    if not os.environ.get("CI"):
        print("note: no .private-patterns here or in the main checkout: host, cluster and user names went unchecked")
    return None


def patterns(machine: bool = True) -> re.Pattern[str]:
    local = _local()
    extra = [] if local is None else [
        line.strip() for line in local.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return re.compile("|".join(f"(?:{p})" for p in GENERIC + MACHINE * machine + extra), re.IGNORECASE)


def _files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True,
                         check=True).stdout
    return [f for f in out.decode().split("\0")
            if f and (ROOT / f).is_file() and not f.startswith(VENDORED) and f != SELF]


def _safetensors_meta(path) -> str:
    """The header's metadata, one entry per line (the tensors are numbers)."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return "\n".join(f"{k}: {v}" for k, v in header.get("__metadata__", {}).items())


def wheels(directory: pathlib.Path) -> list[str]:
    """Hits in every member of every wheel in `directory`; vendored upstream members are skipped as in the tree."""
    pat, binary, msgs = patterns(), patterns(machine=False), []
    vendored = tuple(v.split("/", 1)[1] for v in VENDORED)       # the distribution's path, without its directory
    for wheel in sorted(directory.glob("*.whl")):
        with zipfile.ZipFile(wheel) as z:
            for name in z.namelist():
                if name.startswith(vendored):
                    continue
                data = z.read(name)
                printable = re.findall(rb"[\x20-\x7e]{6,}", data) if b"\0" in data else None
                strings = None if printable is None else "\n".join(m.decode() for m in printable)
                text, found = (strings, binary) if strings is not None else (data.decode(errors="replace"), pat)
                msgs += [f"{wheel.name}:{name}: {m.group(0)!r}" for m in found.finditer(name + "\n" + text)]
    return msgs


def main() -> None:
    if sys.argv[1:2] == ["--wheels"]:
        msgs = wheels(pathlib.Path(sys.argv[2]))
        fail(msgs[:40] + ([f"… {len(msgs) - 40} more"] if len(msgs) > 40 else []), "no private details in the wheels")
        return
    pat = patterns()
    msgs = []
    for name in _files():
        if pat.search(name):
            msgs.append(f"{name}: private name in the file name")
        try:
            text = _safetensors_meta(ROOT / name) if name.endswith(".safetensors") else (ROOT / name).read_text()
        except (UnicodeDecodeError, OSError, ValueError):
            continue
        msgs += [f"{name}:{i}: {m.group(0)!r}" for i, line in enumerate(text.splitlines(), 1)
                 if (m := pat.search(line))]
    fail(msgs[:40] + ([f"… {len(msgs) - 40} more"] if len(msgs) > 40 else []), "no private infrastructure details")


if __name__ == "__main__":
    main()
