"""models.qwen4_exp's deployment hooks (docs/dev/v1-auto-config.md D1, D5): the PLE spill only onto a disk that is
not positively rotating or networked, the drives found through stacked devices; the MTP pack, unpublished, refused
with the reason, remembered. And the recipe Qwen3.8-Flash-Next's files get, generalized for Qwen4-35B-A3B
(docs/dev/v1-qwen4-35b.md D1), still the one each history's newest lock records (its `recipe` hash, from the cached
files' headers)."""
import pathlib
import tomllib

import pytest
from holon_plugins.models.qwen4_exp import deploy

HUB = pathlib.Path.home() / ".cache/huggingface/hub"
FN_HISTORIES = sorted((pathlib.Path(__file__).resolve().parents[2] / "plans" / "ISTA-DASLab").glob("*/*"))


def _host(tmp_path, fstype="ext4", rotational=("0",), stacked=True):
    """A mountinfo with `/data` on 253:0 (a LUKS / LVM `dm-0` over `slaves`, or a plain partition 259:2 of nvme0n1)."""
    sysfs, dev = tmp_path / "sys", "253:0" if stacked else "259:2"
    block = sysfs / "dev" / "block"
    block.mkdir(parents=True)
    if stacked:
        dm = sysfs / "devices" / "dm-0"
        for i, flag in enumerate(rotational):
            drive = sysfs / "devices" / f"sd{i}"
            (drive / "queue").mkdir(parents=True)
            (drive / "queue" / "rotational").write_text(flag + "\n")
            (dm / "slaves").mkdir(parents=True, exist_ok=True)
            (dm / "slaves" / f"sd{i}").symlink_to(drive)
        (block / dev).symlink_to(dm)
    else:
        part = sysfs / "devices" / "nvme0n1" / "nvme0n1p2"
        part.mkdir(parents=True)
        (part.parent / "queue").mkdir()
        (part.parent / "queue" / "rotational").write_text(rotational[0] + "\n")
        (block / dev).symlink_to(part)
    info = tmp_path / "mountinfo"
    info.write_text(f"1 0 8:1 / / rw - ext4 /dev/sda1 rw\n2 1 {dev} / /data rw - {fstype} /dev/x rw\n")
    return str(info), str(sysfs)


@pytest.mark.parametrize("case, want", [("nvme partition", "ssd"), ("luks on nvme", "ssd"), ("raid with a hdd", "hdd"),
                                        ("nfs", "network"), ("no sysfs", "unknown")])
def test_the_spill_targets_any_disk_not_known_to_rotate_or_be_remote(tmp_path, monkeypatch, case, want):
    info, sysfs = _host(tmp_path, "nfs4" if case == "nfs" else "ext4",
                        ("0", "1") if case == "raid with a hdd" else ("0", "0"), stacked=case != "nvme partition")
    if case == "no sysfs":
        sysfs = str(tmp_path / "nowhere")
    assert deploy.storage("/data/model.gguf", info, sysfs) == want
    monkeypatch.setattr(deploy, "storage", lambda path: want)
    got = deploy.spill({"rows.place": "ple:host,token_embd:host"}, "/data/model.gguf")
    if want in ("hdd", "network"):
        assert got is None
    else:
        assert got[0] == {"rows.place": "ple:ssd,token_embd:host"} and want in got[1]
        assert "without the MTP head" in got[1]                                 # where RAM holds a share (m8)
        assert not any(c.isdigit() for c in got[1])     # model-neutral: no sizes or measurements (v1-qwen4-35b D5)
    assert deploy.spill({"rows.place": "ple:ssd"}, "/data/model.gguf") is None        # nothing in RAM to spill


def test_the_pack_hint_names_strata_s_commands_and_the_cost():
    assert deploy.source_hint("other@0123456789abcdef") is None
    hint = deploy.source_hint(deploy.MTP)
    assert "24–37% of decode" in hint and f"--out ~/.cache/holon/sources/{deploy.MTP}/mtp-q2_0.gguf" in hint


@pytest.mark.model
@pytest.mark.parametrize("history", FN_HISTORIES, ids=lambda h: h.name.split("@")[0])
def test_fn_recipe_is_its_locks(history):
    from holon.api import canonical_hash
    from holon_plugins.models.qwen4_exp.recipe import recipe
    from holon_std.weights.gguf.source import GGUFSource

    stem = history.name.split("@")[0]
    files = sorted(HUB.glob(f"models--ISTA-DASLab--*/snapshots/*/**/{stem}-00001-of-*.gguf"))
    if not files:
        pytest.skip(f"needs the cached {stem} GGUF")
    lock = max(history.glob("*/*/*.lock"), key=lambda p: int(p.stem))
    want = tomllib.loads(lock.read_text())["recipe"]
    assert canonical_hash(recipe(GGUFSource(files[0]).config(), "gguf")) == want, lock
