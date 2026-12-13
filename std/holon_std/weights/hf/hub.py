"""`holon serve <org>/<name>[@<revision>]`: a Hugging Face Hub repository holding a safetensors checkpoint, fetched into
the HF cache (release design §14.3) at that revision if named. The hub library is imported only here, when a reference
is resolved, so serving a local path never needs it; its own configuration applies (`HF_HOME`, `HF_TOKEN`,
`HF_HUB_OFFLINE`)."""
from __future__ import annotations

import fnmatch
import json
import pathlib
import re
import sys

from holon.api import Resolved

REPO = re.compile(r"\w[\w.-]*/\w[\w.-]*")          # `<org>/<name>`: a hub repository id
FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken")   # what a checkpoint directory reads
INDEX = "model.safetensors.index.json"
COMMIT = re.compile(r"[0-9a-f]{40}")                 # a revision that is a commit (its cache snapshot's name)


def resolve(ref: str) -> Resolved | None:
    """A repository with `config.json` and safetensors weights (files or an index): its top-level files the source
    reads — with an index, only the weight files it names (a repository may also ship other weights, e.g. a
    consolidated copy), at `@<revision>` if given (`hooks.ResolvesRefs`: that revision's files or a ValueError).
    Anything else is not this plugin's (None)."""
    ref, _, rev = ref.partition("@")
    if not REPO.fullmatch(ref):
        return None
    for hub in (False, True):                         # a pinned commit's cached snapshot first, if it holds the files
        found, snapshot, blobs = listing(ref, rev, hub)
        files = {p: n for p, n in found.items() if "/" not in p and any(fnmatch.fnmatch(p, f) for f in FILES)}
        if "config.json" not in files or not any(p.endswith((".safetensors", INDEX)) for p in files):
            if not hub and snapshot == rev:
                continue
            if snapshot is not None:                  # the hub unreachable: say what the cache lacks
                raise ValueError(f"{ref}: its cached snapshot holds no safetensors checkpoint (config.json and "
                                 "weights)")
            return None
        named = None
        if INDEX in files:
            try:
                named = set(indexed(ref, snapshot or rev).values())
            except Exception:  # noqa: BLE001 — the index only trims: without it, every top-level weight file is fetched
                pass
            if named is not None:
                files = {p: n for p, n in files.items() if not p.endswith(".safetensors") or p in named}
        if hub or snapshot != rev or (named is None or named <= files.keys()) and any(
                p == "tokenizer.json" or p.endswith((".model", ".tiktoken")) for p in files):
            break                                     # (cached: config, the index's shards and a tokenizer at least)
    cached = not hub and snapshot == rev              # every file in that snapshot: fetched with no network call

    def fetch() -> str:
        from huggingface_hub import constants, snapshot_download

        if cached:
            return str(pathlib.Path(constants.HF_HUB_CACHE, "models--" + ref.replace("/", "--"), "snapshots", rev))
        return snapshot_download(ref, allow_patterns=sorted(files), revision=snapshot or rev or None)

    what = f"{ref} ({len(files)} files)" + (f" at {snapshot or rev}" if rev else "")    # (offline: the one listed)
    return Resolved(what + uncached(ref, files, blobs), sum(files.values()), fetch)


def indexed(repo: str, rev: str = "") -> dict[str, str]:
    """The repository's safetensors index (tensor -> file) at `rev` ("": main): the index file alone is fetched (from
    the cache if there), to know which weight files to size and fetch."""
    from huggingface_hub import hf_hub_download

    return json.loads(pathlib.Path(hf_hub_download(repo, INDEX, revision=rev or None)).read_text())["weight_map"]


def listing(repo: str, rev: str = "", hub: bool = True, ref: str = "") -> tuple[dict[str, int], str | None, dict]:
    """Path in the repository -> size, the cached snapshot's revision if it came from the cache (None: the hub's), and
    (the hub's) path -> its blob's name in the cache, at `rev` ("": main): without `hub`, a commit's cached snapshot (a
    cached, locked start makes no network call); else the hub's listing; offline or unreachable, the snapshot `rev`
    names (a commit's, or a branch's or tag's through `refs/`), else (warned, for a `rev`) the one `refs/main` names. A
    ValueError says why neither is there (`ref`: the reference it names). Kept in step with weights/gguf/hub.py's."""
    from huggingface_hub import HfApi, constants, errors

    root = pathlib.Path(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    error, snapshots = "HF_HUB_OFFLINE is set", root / "snapshots"
    if not hub and COMMIT.fullmatch(rev) and (snapshots / rev).is_dir():
        return _cached(snapshots / rev)
    if not constants.HF_HUB_OFFLINE:
        try:
            tree = [f for f in HfApi().list_repo_tree(repo, recursive=True, revision=rev or None) if hasattr(f, "size")]
            return {f.path: f.size for f in tree}, None, {     # (a blob's name: an LFS file's sha256, else git's)
                f.path: getattr(getattr(f, "lfs", None), "sha256", None) or getattr(f, "blob_id", None) for f in tree}
        except errors.HFValidationError as e:
            raise ValueError(f"{repo}: not a hub repository id ({e})") from None
        except errors.GatedRepoError:
            raise ValueError(f"{repo} is gated: accept its terms on the hub, then `hf auth login`") from None
        except errors.RevisionNotFoundError:
            raise ValueError(f"{repo} has no revision {rev} (its history rewritten?): `holon serve {ref or repo}@main` "
                             "serves its latest files (a developer's `holon_tools tune` locks the revision it "
                             "has)") from None
        except errors.RepositoryNotFoundError:
            raise ValueError(f"{repo}: no such repository on the hub (private ones need `hf auth login`)") from None
        except Exception as e:  # noqa: BLE001 — a connection failure: the cache may still have it
            error = f"the hub is unreachable ({type(e).__name__}; offline, HF_HUB_OFFLINE=1 serves cached models)"
    named = root / "refs" / rev if rev and not COMMIT.fullmatch(rev) else None
    commit = named.read_text().strip() if named is not None and named.is_file() else rev
    if commit and (snapshots / commit).is_dir():
        return _cached(snapshots / commit)
    main = root / "refs" / "main"
    snapshot = snapshots / main.read_text().strip() if main.is_file() else None
    if snapshot is None or not snapshot.is_dir():
        raise ValueError(f"{error}, and {repo}{f'@{rev}' if rev else ''} is not in the HF cache")
    if rev:
        print(f"holon: WARNING: {repo}@{rev} is not in the HF cache ({error}): its cached snapshot {snapshot.name} "
              f"instead (`hf download {repo} --revision {rev}` fetches it)", file=sys.stderr, flush=True)
    return _cached(snapshot)


def _cached(snapshot: pathlib.Path) -> tuple[dict[str, int], str, dict[str, str]]:
    return {p.relative_to(snapshot).as_posix(): p.stat().st_size for p in snapshot.rglob("*") if p.is_file()}, \
        snapshot.name, {}


def uncached(repo: str, files: dict[str, int], blobs: dict[str, str]) -> str:
    """The size log's note, from the hub's listing (`blobs`; none offline): the bytes of `files` whose blobs the cache
    lacks, where it holds some of the repository already."""
    from huggingface_hub import constants

    root = pathlib.Path(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    lacking = sum(n for p, n in files.items() if blobs.get(p) and not (root / "blobs" / blobs[p]).exists())
    if not lacking or not (root / "snapshots").is_dir() or not any((root / "snapshots").iterdir()):
        return ""
    return f"; {lacking / 2**30:.1f} GiB to fetch"
