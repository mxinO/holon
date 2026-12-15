"""`holon serve <org>/<repo>:<TAG>` or `<org>/<repo>/<stem>`, either at `@<revision>`: one GGUF file of a Hugging Face
Hub repository (a split file: all its shards, FN D14), fetched into the HF cache (release design §14.3). The hub
library is imported only here, when a reference is resolved, so serving a local path never needs it; its own
configuration applies (`HF_HOME`, `HF_TOKEN`, `HF_HUB_OFFLINE`)."""
from __future__ import annotations

import collections
import pathlib
import re
import sys

from holon.api import Resolved

REPO = re.compile(r"\w[\w.-]*/\w[\w.-]*")          # `<org>/<repo>`: a hub repository id
COMMIT = re.compile(r"[0-9a-f]{40}")                 # a revision that is a commit (its cache snapshot's name)
SPLIT = re.compile(r"-\d{5}-of-\d{5}$")          # a split file's suffix: `<stem>-00001-of-00003.gguf`


def resolve(ref: str) -> Resolved | None:
    """`<repo>:<TAG>` (the file the tag names), `<repo>/<stem>[.gguf]` (that file, in any directory: the source's name
    drops it), or a bare `<repo>` with `.gguf` files (its only one), each at `@<revision>` if given
    (`hooks.ResolvesRefs`: that revision's files or a ValueError). Anything else is not this plugin's (None)."""
    ref, _, rev = ref.partition("@")
    if ":" in ref:
        (repo, tag), stem = ref.split(":", 1), ""
    else:
        parts = ref.split("/")
        repo, tag, stem = "/".join(parts[:2]), None, "/".join(parts[2:]).removesuffix(".gguf")
    if not REPO.fullmatch(repo):
        return None
    for hub in (False, True) if stem else (True,):    # one file named: a pinned commit's cached snapshot first
        found, snapshot, blobs = listing(repo, rev, hub, ref)
        files = {p: n for p, n in found.items() if p.endswith(".gguf") and "mmproj" not in p.lower()}
        try:
            if not files and tag is None and not stem:
                if snapshot is not None:              # the hub unreachable: say what the cache lacks
                    raise ValueError(f"{repo}: its cached snapshot holds no GGUF file")
                return None                           # not a GGUF repository: another source's
            paths = pick(dict(sorted(files.items())), tag, stem, repo)
            break
        except ValueError:
            if hub or snapshot != rev:
                raise

    def fetch() -> str:
        from huggingface_hub import hf_hub_download

        # the shards side by side; the source opens the first (offline: the listed snapshot's, refs/main or not)
        return [hf_hub_download(repo, p, revision=snapshot or rev or None) for p in paths][0]

    what = f"{repo}/{paths[0]}" + (f" ({len(paths)} files)" if len(paths) > 1 else "") + (
        f" at {snapshot or rev}" if rev else "")                     # (offline: the snapshot listed)
    return Resolved(what + uncached(repo, {p: files[p] for p in paths}, blobs), sum(files[p] for p in paths), fetch)


def pick(files: dict[str, int | None], tag: str | None, stem: str, repo: str) -> list[str]:
    """The file a reference names among the repository's model files (path in it -> size, None if not known), as its
    paths (a split file's shards, in order): with `tag`, of the files whose stem ends in `-TAG` or `.TAG` (any case),
    the shortest stem (`Q4_K_M` takes `X-Q4_K_M` over `X-UD-Q4_K_M`); with `stem`, the file of that stem; else the
    only file. Failing, it lists the stems, and as tags what follows the name most of them start with, each a tag
    that picks its file, with that file's size (all its shards; none where one is not known). The example command
    keeps `<TAG>`: no quant is chosen for the user (std reads no lock, so none is marked as locked)."""
    whole = {p: SPLIT.sub("", pathlib.PurePosixPath(p).stem) for p in files}      # the stem without a split suffix
    if tag is not None:
        found = tagged(whole, tag)
    else:
        found = [p for p, s in whole.items() if not stem or s == stem]
    split = [p for p in found if whole[p] != pathlib.PurePosixPath(p).stem]
    singles = {whole[p] for p in found if p not in split}     # a single file beside a split set of its name: the file
    found = [p for p in found if p not in split or whole[p] not in singles]
    split = [p for p in split if p in found]
    if len(found) == 1 and not split:
        return found
    if found and len(split) == len(found) and len({whole[p] for p in found}) == 1:
        if len(found) != (n := int(found[0][-10:-5])):              # `-<i>-of-<n>.gguf`
            raise ValueError(f"{repo}: {whole[found[0]]} is split into {n} files, of which it has {len(found)}")
        return sorted(found)
    what = "several GGUF files" if found else f"no GGUF file {stem}" if stem else f"no GGUF file tagged {tag}"
    stems = sorted(set(whole.values()))
    heads = collections.Counter(s[:i + 1] for s in stems for i, c in enumerate(s) if c in "-.")
    head = max(heads, key=lambda h: (heads[h], len(h)), default="")     # the model's name: most files', to a - or .
    tags = [s[len(head):] for s in stems if heads[head] > 1 and s.startswith(head)
            and {whole[p] for p in tagged(whole, s[len(head):])} == {s}]           # (a draft file's is not a tag)
    if not tags:
        raise ValueError(f"{what} in {repo}; name one as {repo}:<TAG> or {repo}/<name>: "
                         + (", ".join(stems) or "it has none"))
    raise ValueError(f"{what} in {repo}; name one by its tag, `holon serve {repo}:<TAG>` with <TAG> one of "
                     + ", ".join(t + _size(files, t, repo) for t in tags) + f"; or as {repo}/<name>: "
                     + ", ".join(stems))


def _size(files: dict[str, int | None], tag: str, repo: str) -> str:
    """` (<GiB>)`: the size of the file `tag` picks, all its shards; "" if one's is not known (or a shard missing)."""
    try:
        sizes = [files[p] for p in pick(files, tag, "", repo)]
    except ValueError:
        return ""
    return "" if None in sizes else f" ({sum(sizes) / 2**30:.1f} GiB)"


def tagged(whole: dict[str, str], tag: str) -> list[str]:
    """The paths `:TAG` picks among `whole` (path -> stem without a split suffix): of the stems ending in `-TAG` or
    `.TAG` (any case), the shortest."""
    found = [p for p, s in whole.items() if s.lower().endswith((f"-{tag.lower()}", f".{tag.lower()}"))]
    return [p for p in found if len(whole[p]) == min(len(whole[q]) for q in found)]


def listing(repo: str, rev: str = "", hub: bool = True, ref: str = "") -> tuple[dict[str, int], str | None, dict]:
    """Path in the repository -> size, the cached snapshot's revision if it came from the cache (None: the hub's), and
    (the hub's) path -> its blob's name in the cache, at `rev` ("": main): without `hub`, a commit's cached snapshot (a
    cached, locked start by file name makes no network call; `resolve` lists a tag's or a bare repository's); else the
    hub's listing; offline or unreachable, the snapshot `rev` names (a commit's, or a branch's or tag's through
    `refs/`), else (warned, for a `rev`) the one `refs/main` names, else the only one (a revision-pinned download writes
    no `refs/main`). A ValueError says why neither is there (`ref`: the reference it names). Kept in step with
    weights/hf/hub.py's."""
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
    found = [snapshots / main.read_text().strip()] if main.is_file() else (
        list(snapshots.iterdir()) if snapshots.is_dir() else [])
    if len(found) != 1 or not found[0].is_dir():
        raise ValueError(f"{error}, and {repo}{f'@{rev}' if rev else ''} is not in the HF cache"
                         + (f" (no refs/main among its {len(found)} snapshots)" if len(found) > 1 else ""))
    if rev:
        print(f"holon: WARNING: {repo}@{rev} is not in the HF cache ({error}): its cached snapshot {found[0].name} "
              f"instead (`hf download {repo} --revision {rev}` fetches it)", file=sys.stderr, flush=True)
    return _cached(found[0])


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
