"""The GGUF weight source on the cached unsloth Qwen3-8B files, checked against the HF checkpoint they were made
from (M0.1 design §4.2): the reader, the configuration, the self-contained tokenizer, the stop set, the template. And
the hub references both weight sources resolve (release design §14.3), on listings faked here: no network."""
import itertools
import json
import pathlib

import gguf
import numpy as np
import pytest
from holon.core.assembly import detect_source
from holon.core.plugins import PluginSet, discover
from holon_std.weights.gguf import reader
from holon_std.weights.gguf.source import GGUFSource

HUB = pathlib.Path.home() / ".cache/huggingface/hub"
FILES = sorted(HUB.glob("models--unsloth--Qwen3-8B-GGUF/snapshots/*/Qwen3-8B-*.gguf"))
HF = max(HUB.glob("models--Qwen--Qwen3-8B/snapshots/*"), default=None)
PROMPTS = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts" / "v1.jsonl"
ADVERSARIAL = ["Hello world!", "<think>\n\n</think>\n\n", "  leading  spaces\tand\ttabs\r\nCRLF\n\n\n", "1234567890123",
               "中文测试，日本語のテスト", "emoji 🤖🚀👍🏽", "é vs é", "가 Hangul jamo", "don't I'll they're",
               "<tool_call>{\"a\": 1}</tool_call><|im_end|>", "[PAD151669] text", "non breaking", " 　 ",
               "<|im_start|>user\nhi<|im_end|>"]


@pytest.fixture(scope="module")
def hf_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(HF)


@pytest.fixture(scope="module", params=[pytest.param(f.name, marks=pytest.mark.model) for f in FILES] if HF else [None])
def source(request):            # every test of the source needs it: they skip without the cached files
    if request.param is None:
        pytest.skip("needs the cached Qwen3-8B GGUF files and HF model")
    return GGUFSource(next(f for f in FILES if f.name == request.param))


def test_the_reader_sees_what_gguf_py_sees(source):
    ref = gguf.GGUFReader(source.path)
    ours = {t.name: (t, data) for t, data in reader.views(source.path, source._tensors)}
    assert set(ours) == {t.name for t in ref.tensors}
    for t in ref.tensors[:24]:                                       # every kind of tensor, bytes and shapes
        info, data = ours[t.name]
        assert info.type == t.tensor_type and data.tobytes() == bytes(t.data)
        assert info.shape == tuple(int(n) for n in reversed(t.shape))
    for key in ("general.architecture", "tokenizer.ggml.pre", "qwen3.rope.freq_base", "tokenizer.ggml.merges"):
        assert source._fields[key] == ref.fields[key].contents()


def test_config_equals_the_hf_checkpoints(source):
    hf = json.loads((HF / "config.json").read_text())
    skip = ("gguf", "gguf_tensors", "add_bos_token")           # add_bos_token: HF's is tokenizer_config.json's
    ours = {k: v for k, v in source.config().items() if k not in skip}
    assert ours == {k: hf[k] for k in ours}, {k: (v, hf.get(k)) for k, v in ours.items() if v != hf.get(k)}


def test_tokenizer_encodes_as_hf(source, hf_tok):
    tok = source.tokenizer()
    for text in ADVERSARIAL:
        assert tok.encode(text, add_special_tokens=False) == hf_tok.encode(text, add_special_tokens=False), text
    for i, added in hf_tok.added_tokens_decoder.items():             # every special/added token is atomic
        assert tok.encode(added.content, add_special_tokens=False) == [i]
    for line in PROMPTS.read_text().splitlines():                    # the judge's prompts round-trip
        ids = json.loads(line)["ids"]
        text = hf_tok.decode(ids)
        assert tok.decode(ids) == text and tok.encode(text, add_special_tokens=False) == ids


QWEN4 = sorted(HUB.glob("models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_XL/*-00001-of-00002.gguf"))
QWEN4_HF = max(HUB.glob("models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"), default=None)


@pytest.fixture(scope="module")
def qwen4_source():
    """The cached Qwen4-35B-A3B GGUF's source, read once for both tokenizer tests (a 248K vocabulary)."""
    if not QWEN4:
        pytest.skip("needs the cached Qwen4-35B-A3B GGUF")
    return GGUFSource(QWEN4[0])


@pytest.mark.model
@pytest.mark.skipif(not QWEN4_HF, reason="needs the Qwen4-35B-A3B HF tokenizer")
def test_qwen4_tokenizer_encodes_as_hf(qwen4_source):
    """`qwen4` (docs/dev/v1-qwen4-35b.md F7): qwen35's split, no NFC, a word in the vocabulary taken whole — the
    first two strings tell those two settings apart; then every judge prompt."""
    from tokenizers import Tokenizer

    tok, hf = qwen4_source.tokenizer(), Tokenizer.from_file(str(QWEN4_HF))
    prompts = pathlib.Path(__file__).resolve().parents[2] / "judge" / "prompts"
    texts = ["俱乐部 毛泽东", "été", *ADVERSARIAL] + [
        json.loads(line)["text"] for p in sorted(prompts.glob("*.jsonl")) for line in p.read_text().splitlines()
        if line and json.loads(line).get("text")]
    for text in texts:
        assert tok.encode(text, add_special_tokens=False) == hf.encode(text, add_special_tokens=False).ids, text[:80]


@pytest.mark.model
def test_qwen4_bundle_keeps_the_template_tags(qwen4_source):
    """F8 / D6: the six reasoning and tool tags are CONTROL tokens in this file; `models.qwen4_exp`'s bundle decodes
    them as text (the frontend parses reasoning and tool calls out of it), and drops the other control tokens."""
    from holon_plugins.models.qwen4_exp.bundle import TAGS, Bundle

    tok = Bundle(qwen4_source).tokenizer
    text = ("<think>\nhm\n</think>\n\n<tool_call>\n<function=f>\n</function>\n</tool_call>"
            "<tool_response>x</tool_response>")
    ids = tok.encode(text + "<|im_end|>")
    assert all(tok._tok.added_tokens_decoder[tok._tok.convert_tokens_to_ids(t)].special for t in TAGS)
    assert tok.decode(ids) == text


def test_stop_set_equals_hf_generation_config(source):
    gen = json.loads((HF / "generation_config.json").read_text())["eos_token_id"]
    assert source.eos_token_ids == frozenset(gen)


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]
AGENT = [{"role": "system", "content": "You are a helpful agent."},
         {"role": "user", "content": "Weather in Paris and Rome?"},
         {"role": "assistant", "reasoning_content": "Two cities: two calls.", "content": "",
          "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                         {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]},
         {"role": "tool", "content": "18C, sunny"}, {"role": "tool", "content": "24C, clear"},
         {"role": "assistant", "content": "<think>\nBoth known.\n</think>\n\nParis 18C, Rome 24C."},
         {"role": "user", "content": "Thanks!"}]
CHATS = {"plain": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "4"}, {"role": "user", "content": "And 3+3?"}], {}),
         "agent with tools and reasoning": (AGENT, {"tools": TOOLS}),
         "thinking off": (AGENT[:2], {"enable_thinking": False})}


@pytest.mark.parametrize("chat", CHATS)
def test_chat_template_renders_like_hf(source, hf_tok, chat):
    messages, kw = CHATS[chat]
    ours = source.tokenizer().apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    assert ours == hf_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)


def test_identity_and_detection(source):
    model, digest = source.identity().split("@")
    assert model == f"unsloth/Qwen3-8B-GGUF/{source.path.stem}" and len(digest) == 16
    plugins = PluginSet(discover())
    assert detect_source(plugins, str(source.path)) == "gguf" and detect_source(plugins, str(HF)) == "hf_safetensors"


def test_a_files_digest_is_read_once_until_the_file_changes(tmp_path, monkeypatch):
    """A restart reads none of a file's bytes for its digest (a 75 GiB checkpoint's digest reads 75 GiB); a changed
    file is hashed again."""
    import hashlib
    import os

    from holon_std.weights.gguf import source as gguf_source

    monkeypatch.setattr(gguf_source, "_CACHE", tmp_path / "cache")
    reads = []
    real = hashlib.file_digest
    monkeypatch.setattr(gguf_source.hashlib, "file_digest", lambda f, how: reads.append(f.name) or real(f, how))
    path = tmp_path / "w.gguf"
    path.write_bytes(b"a" * 100)
    first = gguf_source._file_digest(path)
    assert gguf_source._file_digest(path) == first == hashlib.sha256(b"a" * 100).hexdigest() and len(reads) == 1
    mtime = path.stat().st_mtime_ns
    path.write_bytes(b"b" * 100)                         # same size: the change times tell (a coarse clock aside)
    os.utime(path, ns=(mtime + 10**9, mtime + 10**9))
    assert gguf_source._file_digest(path) == hashlib.sha256(b"b" * 100).hexdigest() and len(reads) == 2


def _numpy_read(path):
    """The reader before its header parse moved to `struct` (kept here, not in std, as the fast path's reference):
    numpy slices of a memory map of the whole file; its metadata, tensor table (name, type, dims, offset) and end."""
    buf, at = np.memmap(path, dtype=np.uint8, mode="r"), 0

    def take(n):
        nonlocal at
        if at + n > len(buf):
            raise ValueError(f"{path}: truncated GGUF header")
        at += n
        return buf[at - n:at]

    def scalar(dtype):
        return take(np.dtype(dtype).itemsize).view(dtype)[0].item()

    def string():
        return take(scalar(np.uint64)).tobytes().decode("utf-8", errors="replace")

    def value(kind):
        if kind == 8:
            return string()
        if kind != 9:
            return scalar(reader._SCALARS[kind])
        elem, n = scalar(np.uint32), scalar(np.uint64)
        if elem == 8:
            return [string() for _ in range(n)]
        return take(n * np.dtype(reader._SCALARS[elem]).itemsize).view(reader._SCALARS[elem]).tolist()

    assert take(4).tobytes() == b"GGUF" and scalar(np.uint32) in (2, 3)
    n_tensors, n_fields = scalar(np.uint64), scalar(np.uint64)
    fields = {string(): value(scalar(np.uint32)) for _ in range(n_fields)}
    table = []
    for _ in range(n_tensors):
        name = string()
        dims = [scalar(np.uint64) for _ in range(scalar(np.uint32))]
        table.append((name, scalar(np.uint32), dims, scalar(np.uint64)))
    return fields, table, at


@pytest.mark.parametrize("which", ["tiny", pytest.param("qwen4", marks=pytest.mark.model)])
def test_the_header_parse_equals_the_numpy_one(tmp_path, monkeypatch, which):
    """`reader.read`'s header, parsed from the file's bytes in growing chunks, equals the memory-map parse it
    replaced (`_numpy_read`), values and types: on a file holding every value type (read in 7-byte first chunks, so
    strings and arrays straddle them), and on Qwen4's first shard (a 248K vocabulary and its merges); a header cut
    short, or a length past the file's end, fails as it did (that length never read)."""
    if which == "qwen4":
        if not QWEN4:
            pytest.skip("needs the cached Qwen4-35B-A3B GGUF")
        path = QWEN4[0]
    else:
        monkeypatch.setattr(reader, "CHUNK", 7)
        w = gguf.GGUFWriter(path := tmp_path / "t.gguf", "llama")
        for i, kind in enumerate(gguf.GGUFValueType):
            if kind == gguf.GGUFValueType.ARRAY:
                w.add_array("a.strings", ["", "é", "x" * 40])
            else:
                one = {"STRING": "Ünï", "BOOL": True}.get(kind.name, 3.5 if "FLOAT" in kind.name else 7 + i)
                w.add_key_value(f"s.{kind.name}", one, kind)
                if kind != gguf.GGUFValueType.STRING:
                    w.add_key_value(f"a.{kind.name}", [one, one], gguf.GGUFValueType.ARRAY, sub_type=kind)
        w.add_tensor("t", np.arange(64, dtype=np.float32).reshape(2, 32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    fields, infos = reader.read(path)
    want, table, end = _numpy_read(path)
    assert [(k, v, type(v)) for k, v in fields.items()] == [(k, v, type(v)) for k, v in want.items()]
    lists = [k for k, v in fields.items() if isinstance(v, list)]
    assert all(type(a) is type(b) for k in lists for a, b in zip(fields[k], want[k], strict=True))
    align = fields.get("general.alignment", 32)
    start = -(-end // align) * align
    assert [(t.name, t.type, list(reversed(t.shape)), t.offset - start) for t in infos] == table
    if which == "tiny":
        cut = tmp_path / "cut.gguf"
        cut.write_bytes(path.read_bytes()[:end - 3])
        data = path.read_bytes()
        corrupt = tmp_path / "corrupt.gguf"                       # the first key's length: 2^40 bytes, never read
        corrupt.write_bytes(data[:24] + (1 << 40).to_bytes(8, "little") + data[32:])
        for parse, bad in itertools.product((reader.read, _numpy_read), (cut, corrupt)):
            with pytest.raises(ValueError, match="truncated GGUF header"):
                parse(bad)


REPOS = {"o/gguf": {"Qwen3-8B-Q4_K_M.gguf": 5, "Qwen3-8B-UD-Q4_K_M.gguf": 6, "Qwen3-8B-UD-IQ3_XXS.gguf": 4,
                    "BF16/Qwen3-8B-BF16-00001-of-00002.gguf": 9, "BF16/Qwen3-8B-BF16-00002-of-00002.gguf": 9,
                    "UD-Q8_K_XL/Qwen3-8B-UD-Q8_K_XL.gguf": 8, "mmproj-F16.gguf": 1, "config.json": 1, "README.md": 1,
                    "Qwen3-8B-F16.gguf": 3, "F16/Qwen3-8B-F16-00001-of-00002.gguf": 2,
                    "F16/Qwen3-8B-F16-00002-of-00002.gguf": 2},
         "o/one": {"Qwen3-8B-Q4_K_M.gguf": 5}, "o/half": {"BF16/Qwen3-8B-BF16-00001-of-00002.gguf": 9},
         "o/two": {"Qwen3-8B-Q2_K.gguf": 1, "BF16/Qwen3-8B-BF16-00001-of-00002.gguf": 2,
                   "BF16/Qwen3-8B-BF16-00002-of-00002.gguf": 2},
         "o/hf": {"config.json": 1, "model-00001-of-00002.safetensors": 7, "model-00002-of-00002.safetensors": 7,
                  "model.safetensors.index.json": 1, "tokenizer.json": 2, "original/consolidated.safetensors": 99,
                  "consolidated.safetensors": 99, "README.md": 1}}
REPOS["o/hf-unindexed"] = REPOS["o/hf"]                # its index cannot be fetched: every top-level weight file


G, H = "gguf", "hf"
UNREACHABLE = "the hub is unreachable (ConnectError; offline, HF_HUB_OFFLINE=1 serves cached models), and"


@pytest.mark.parametrize("ref, want", [
    ("o/gguf:Q4_K_M", {G: ("o/gguf/Qwen3-8B-Q4_K_M.gguf", 5)}),            # the plain file, not UD-Q4_K_M
    ("o/gguf:ud-q4_k_m", {G: ("o/gguf/Qwen3-8B-UD-Q4_K_M.gguf", 6)}),
    ("o/gguf/Qwen3-8B-UD-Q8_K_XL", {G: ("o/gguf/UD-Q8_K_XL/Qwen3-8B-UD-Q8_K_XL.gguf", 8)}),   # in a directory
    ("o/gguf:BF16", {G: ("o/gguf/BF16/Qwen3-8B-BF16-00001-of-00002.gguf (2 files)", 18)}),   # a split file (D14)
    ("o/half", {G: "o/half: Qwen3-8B-BF16 is split into 2 files, of which it has 1"}),
    ("o/gguf:F16", {G: ("o/gguf/Qwen3-8B-F16.gguf", 3)}),                    # the single file beside a split set
    ("o/gguf:Q2_K", {G: "no GGUF file tagged Q2_K in o/gguf; name one by its tag, `holon serve o/gguf:<TAG>` with "
                        "<TAG> one of BF16 ("}),          # (the tags, their sizes: test_a_failed_pick_lists_the_tags)
    ("o/gguf", {G: "several GGUF files"}),               # its config.json does not make it the HF source's
    ("o/one", {G: ("o/one/Qwen3-8B-Q4_K_M.gguf", 5)}),
    ("o/two", {G: "several GGUF files in o/two"}),       # a split set is a file too: not "the only one"
    ("o/hf", {H: ("o/hf (5 files)", 18)}),               # top-level files the index names: not original/, README.md,
                                                         # or a consolidated copy beside the shards
    ("o/hf-unindexed", {H: ("o/hf-unindexed (6 files)", 117)}),
    ("./o/hf", {}),                                      # a path, never a reference
    ("cached:o/gguf:Q4_K_M", {G: ("o/gguf/Qwen3-8B-Q4_K_M.gguf", 5),        # the hub unreachable: the cache's listing
                              H: None}),
    ("cached:o/gguf", {G: ("o/gguf/Qwen3-8B-Q4_K_M.gguf", 5),               # the only cached file
                       H: "o/gguf: its cached snapshot holds no safetensors checkpoint"}),
    ("cached:o/hf", {G: f"{UNREACHABLE} o/hf is not in the HF cache", H: f"{UNREACHABLE} o/hf is not in the HF cache"}),
    ("unref:o/gguf:Q4_K_M", {G: ("o/gguf/Qwen3-8B-Q4_K_M.gguf", 5)}),        # no refs/main (a pinned download): the
])                                                                           # only snapshot
def test_hub_references_are_claimed_by_one_source(tmp_path, monkeypatch, ref, want):
    """Each source's `resolve` on a faked hub: a reference is claimed by the source whose files the repository holds
    (HF: config.json and safetensors; GGUF: .gguf files), the file a tag names chosen without the listing's order
    mattering; claiming downloads nothing (the fetch runs here on faked download functions); unreachable, the cached
    snapshot is listed (GGUF: the only one where no `refs/main` names it) and fetched at its revision, and what it
    lacks is said. `want`: per source, its claim (what, bytes), its error's start, or None (not its reference; a source
    left out is None)."""
    import huggingface_hub
    from holon_std.weights.gguf import hub as gguf_hub
    from holon_std.weights.hf import hub as hf_hub
    from huggingface_hub import constants

    class ConnectError(Exception):
        pass

    def tree(api, repo, recursive, revision=None):
        if cached:
            raise ConnectError(repo)
        return [type("RepoFile", (), {"path": p, "size": n})() for p, n in REPOS[repo].items()]

    mode = next((m for m in ("cached", "unref") if ref.startswith(f"{m}:")), None)       # unref: no refs/main
    cached, ref = mode is not None, ref.removeprefix(f"{mode}:")
    snapshot = tmp_path / "models--o--gguf" / "snapshots" / "abc"            # the cache: one GGUF file of o/gguf
    snapshot.mkdir(parents=True)
    (snapshot / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"12345")
    (tmp_path / "models--o--gguf" / "refs").mkdir()
    if mode != "unref":
        (tmp_path / "models--o--gguf" / "refs" / "main").write_text("abc")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    index = tmp_path / "index.json"                                           # the HF index: the shards only
    index.write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                "b": "model-00002-of-00002.safetensors"}}))
    def download(repo, path, revision=None):
        if repo == "o/hf-unindexed":
            raise OSError(repo)
        return str(index) if path.endswith(".index.json") else f"fetched {repo} {path} @{revision}"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, allow_patterns, revision=None:
                        f"fetched {allow_patterns}")
    for name, hub in ((G, gguf_hub), (H, hf_hub)):
        expect = want.get(name)
        try:
            claim = hub.resolve(ref)
        except ValueError as e:
            assert isinstance(expect, str) and str(e).startswith(expect), (name, str(e))
            continue
        if expect is None:
            assert claim is None, name
            continue
        assert (claim.what, claim.nbytes) == expect, name
        if name == G:
            org, repo, path = expect[0].split(" (")[0].split("/", 2)
            revision = "abc" if cached else None                              # (the hub's listing: its main)
            assert claim.fetch() == f"fetched {org}/{repo} {path} @{revision}"     # (a split file: its first)
        else:
            files = ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                     "model.safetensors.index.json", "tokenizer.json"]
            files = sorted(files + ["consolidated.safetensors"]) if ref.endswith("unindexed") else files
            assert claim.fetch() == f"fetched {files}"


def test_a_failed_pick_lists_the_tags():
    """A reference naming no single file lists the tags that pick each of the model's files (a draft file's name is
    none), with the file's size (a split file's shards summed; left out where a shard's is not known), and an example
    command that keeps `<TAG>` (no quant chosen); without a name the files share, the stems alone."""
    from holon_std.weights.gguf import hub as gguf_hub

    files = {"M-Q8_0.gguf": 9 * 2**30, "mtp-M-Q8_0.gguf": 1, "M-UD-Q4_K_XL.gguf": None,
                         "BF16/M-BF16-00001-of-00002.gguf": 3 * 2**29, "BF16/M-BF16-00002-of-00002.gguf": 2**29}
    with pytest.raises(ValueError) as e:
        gguf_hub.pick(files, None, "", "o/m")
    assert str(e.value) == ("several GGUF files in o/m; name one by its tag, `holon serve o/m:<TAG>` with <TAG> one "
                            "of BF16 (2.0 GiB), Q8_0 (9.0 GiB), UD-Q4_K_XL; or as o/m/<name>: M-BF16, M-Q8_0, "
                            "M-UD-Q4_K_XL, mtp-M-Q8_0")
    no_name = "^no GGUF file tagged Q2_K in o/x; name one as o/x:<TAG> or o/x/<name>: A, B$"
    with pytest.raises(ValueError, match=no_name):
        gguf_hub.pick({"A.gguf": 1, "B.gguf": 1}, "Q2_K", "", "o/x")


def test_hub_revisions(tmp_path, monkeypatch, capsys):
    """`<ref>@<revision>` (`hooks.ResolvesRefs`) in both sources, on a faked hub and a cache holding two snapshots of
    each repository (`refs/main` names the newer; the older holds only some GGUF files): a cached commit is listed and
    fetched with no network call where the reference names one file (HF: config, the index's shards and a tokenizer
    cached), else listed at that revision (a tag picks among the hub's files, not the cache's), as is a commit not
    cached (the HF index too), the size log saying the cache holds other files; a repository never fetched is listed
    and sized too; offline, a commit or a branch (`refs/`) finds its snapshot, and a missing one warns and uses (and
    names) `refs/main`'s; a revision the hub lacks fails naming `<ref>@main`."""
    import httpx
    import huggingface_hub
    from holon_std.weights.gguf import hub as gguf_hub
    from holon_std.weights.hf import hub as hf_hub
    from huggingface_hub import constants, errors

    old, new, gone = "a" * 40, "b" * 40, "c" * 40
    files = {"o/gguf": {"M-Q4_K_M.gguf": 5, "M-UD-Q4_K_M.gguf": 6},
             "o/hf": {"config.json": 1, "model.safetensors.index.json": 1, "model-00001-of-00001.safetensors": 7,
                      "tokenizer.json": 2}}
    for repo, held in files.items():
        root = tmp_path / f"models--{repo.replace('/', '--')}"
        for rev in (old, new):
            for p, n in held.items():
                if rev == new or p != "M-Q4_K_M.gguf":             # the old snapshot: only the UD file of o/gguf
                    (root / "snapshots" / rev / p).parent.mkdir(parents=True, exist_ok=True)
                    (root / "snapshots" / rev / p).write_bytes(b"x" * n)
                    (root / "blobs").mkdir(exist_ok=True)
                    (root / "blobs" / f"{rev}{p}").write_bytes(b"x" * n)
        (root / "refs").mkdir()
        (root / "refs" / "main").write_text(new)
        (root / "refs" / "v1").write_text(old)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
    calls = []

    def tree(api, repo, recursive, revision=None):
        calls.append(("tree", repo, revision))
        if revision == "gone":
            raise errors.RevisionNotFoundError("no", response=httpx.Response(404, request=httpx.Request("GET", "u")))
        return [type("RepoFile", (), {"path": p, "size": n, "lfs": None, "blob_id": f"{revision}{p}"})()
                for p, n in files.get(repo, {"M-Q4_K_M.gguf": 5, **files["o/hf"]}).items()]

    def download(repo, path, revision=None):
        calls.append(("file", path, revision))
        return str(index) if path.endswith(".index.json") else f"{repo}/{path}@{revision}"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, allow_patterns, revision=None:
                        calls.append(("snapshot", repo, revision)) or f"{repo}@{revision}")

    def claim(ref, offline=False):
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", offline)
        calls.clear()
        got = (hf_hub if "hf" in ref.split("/")[1] else gguf_hub).resolve(ref)
        return got.what, got.fetch(), calls[:]

    q4, note = "o/gguf/M-Q4_K_M.gguf", "; 0.0 GiB to fetch"
    assert claim(f"o/gguf/M-UD-Q4_K_M@{old}") == (f"o/gguf/M-UD-Q4_K_M.gguf at {old}", f"o/gguf/M-UD-Q4_K_M.gguf@{old}",
                                                 [("file", "M-UD-Q4_K_M.gguf", old)])     # cached: no listing
    assert claim(f"o/gguf:Q4_K_M@{old}") == (f"{q4} at {old}{note}", f"{q4}@{old}", [            # the hub's Q4_K_M,
        ("tree", "o/gguf", old), ("file", "M-Q4_K_M.gguf", old)])                    # not the cache's UD-Q4_K_M
    what, path, seen = claim(f"o/hf@{old}")
    assert (what, seen) == (f"o/hf (4 files) at {old}", [("file", "model.safetensors.index.json", old)])
    assert path == str(tmp_path / "models--o--hf" / "snapshots" / old)                          # no download call
    assert claim(f"o/gguf:Q4_K_M@{gone}") == (f"{q4} at {gone}{note}", f"{q4}@{gone}",
                                              [("tree", "o/gguf", gone), ("file", "M-Q4_K_M.gguf", gone)])
    assert claim(f"o/hf@{gone}")[1:] == (f"o/hf@{gone}", [("tree", "o/hf", gone), (
        "file", "model.safetensors.index.json", gone), ("snapshot", "o/hf", gone)])             # the index pinned too
    for ref in (f"o/fresh:Q4_K_M@{old}", f"o/fresh/M-Q4_K_M@{old}", "o/fresh:Q4_K_M", f"o/fresh-hf@{old}"):
        assert claim(ref)[0].startswith(("o/fresh/M-Q4_K_M.gguf", "o/fresh-hf (4 files)")), ref   # never fetched
    for ref in (f"o/gguf/M-UD-Q4_K_M@{old}", "o/gguf/M-UD-Q4_K_M@v1", f"o/hf@{old}", "o/hf@v1"):
        assert claim(ref, offline=True)[1].endswith(old) and "WARNING" not in capsys.readouterr().err, ref
    assert claim(f"o/gguf:Q4_K_M@{gone}", offline=True)[:2] == (f"{q4} at {new}", f"{q4}@{new}")
    assert claim(f"o/hf@{gone}", offline=True)[:2] == (f"o/hf (4 files) at {new}", f"o/hf@{new}")
    assert capsys.readouterr().err.count(f"is not in the HF cache (HF_HUB_OFFLINE is set): its cached snapshot "
                                         f"{new} instead (`hf download") == 2
    for ref in ("o/gguf:Q4_K_M@gone", "o/hf@gone"):
        with pytest.raises(ValueError, match=rf"has no revision gone .*`holon serve {ref[:-5]}@main` serves its l"):
            claim(ref)
