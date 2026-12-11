"""Unit tests for tar_hssd_cd.py -- pure filesystem operations, no habitat-sim needed."""

import filecmp
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tar_hssd_cd import copy_passthrough, tar_scene  # noqa: E402


def make_fake_dataset(root: Path):
    src = root / "HSSD_CD"
    for split, scenes in [("train", ["111", "222"]), ("test", ["333"])]:
        for scene in scenes:
            scene_dir = src / split / scene
            (scene_dir / "scene0_frames").mkdir(parents=True)
            (scene_dir / "scene0_frames" / "frame_0001.jpg").write_bytes(b"jpgdata" * 10)
            (scene_dir / "scene0_frames" / "frame_0002.jpg").write_bytes(b"jpgdata2" * 10)
            (scene_dir / "manifest.json").write_text('{"scene": "%s"}' % scene)
            (scene_dir / "scene0.mp4").write_bytes(b"fakevideo")
    (src / "scenes-cd-meta").mkdir(parents=True)
    (src / "scenes-cd-meta" / "info.npz").write_bytes(b"metadata")
    (src / "render_config.yaml").write_text("some: config\n")
    (src / "logs").mkdir()
    (src / "logs" / "run.log").write_text("log line\n")
    return src


def extract_tar(tar_path: Path, out_dir: Path):
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(out_dir)


def test_tar_scene_roundtrips_byte_identical(tmp_path):
    src = make_fake_dataset(tmp_path)
    scene_dir = src / "train" / "111"
    dst_tar = tmp_path / "HSSD_CD_tar" / "train" / "111.tar"

    result = tar_scene(scene_dir, dst_tar, overwrite=False, verify=True, dry_run=False)

    assert result["status"] == "written"
    assert result.get("verified") is True
    assert dst_tar.exists()

    extract_dir = tmp_path / "extracted"
    extract_tar(dst_tar, extract_dir)

    cmp = filecmp.dircmp(scene_dir, extract_dir / "111")
    assert not cmp.left_only and not cmp.right_only
    _assert_dirs_equal(scene_dir, extract_dir / "111")


def _assert_dirs_equal(a: Path, b: Path):
    a_files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    b_files = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert a_files == b_files
    for rel in a_files:
        assert (a / rel).read_bytes() == (b / rel).read_bytes()


def test_copy_passthrough_copies_non_split_entries(tmp_path):
    src = make_fake_dataset(tmp_path)
    dst = tmp_path / "HSSD_CD_tar"

    copy_passthrough(src, dst, {"train", "test"}, dry_run=False)

    assert (dst / "scenes-cd-meta" / "info.npz").read_bytes() == b"metadata"
    assert (dst / "render_config.yaml").read_text() == "some: config\n"
    assert (dst / "logs" / "run.log").read_text() == "log line\n"
    assert not (dst / "train").exists()
    assert not (dst / "test").exists()


def test_copy_passthrough_excludes_unrequested_split_too(tmp_path):
    """Even if --splits only requested 'train' this run, 'test' must still be
    excluded from the passthrough copy -- not wholesale-copied."""
    src = make_fake_dataset(tmp_path)
    dst = tmp_path / "HSSD_CD_tar"

    copy_passthrough(src, dst, {"train"}, dry_run=False)

    assert not (dst / "train").exists()
    assert not (dst / "test").exists()
    assert (dst / "scenes-cd-meta" / "info.npz").read_bytes() == b"metadata"


def test_tar_scene_skips_existing_by_default(tmp_path):
    src = make_fake_dataset(tmp_path)
    scene_dir = src / "train" / "222"
    dst_tar = tmp_path / "HSSD_CD_tar" / "train" / "222.tar"

    first = tar_scene(scene_dir, dst_tar, overwrite=False, verify=False, dry_run=False)
    assert first["status"] == "written"
    mtime_before = dst_tar.stat().st_mtime_ns

    second = tar_scene(scene_dir, dst_tar, overwrite=False, verify=False, dry_run=False)
    assert second["status"] == "skipped"
    assert dst_tar.stat().st_mtime_ns == mtime_before


def test_tar_scene_overwrite_rebuilds(tmp_path):
    src = make_fake_dataset(tmp_path)
    scene_dir = src / "test" / "333"
    dst_tar = tmp_path / "HSSD_CD_tar" / "test" / "333.tar"

    tar_scene(scene_dir, dst_tar, overwrite=False, verify=False, dry_run=False)
    # mutate source, then overwrite should re-pack the new contents
    (scene_dir / "scene0_frames" / "frame_0003.jpg").write_bytes(b"newframe")

    result = tar_scene(scene_dir, dst_tar, overwrite=True, verify=True, dry_run=False)
    assert result["status"] == "written"
    assert result.get("verified") is True

    with tarfile.open(dst_tar, "r") as tf:
        names = tf.getnames()
    assert any("frame_0003.jpg" in n for n in names)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
