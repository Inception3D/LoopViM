"""Preparation must reject ambiguous inputs and incomplete or modified outputs."""

import io
import json
from pathlib import Path
import pickle
import sys
import tarfile

import h5py
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "cut3r-preparation"))
from cut3r_preparation.io import extract_archive, transaction
from cut3r_preparation.mapfree import _MetadataUnpickler, validate_h5
from cut3r_preparation.prepare import DATASETS, _selection, main, parser


@pytest.mark.parametrize("member", ["../escape.txt", "/absolute", "folder/../../escape", "a\\b"])
def test_extract_rejects_path_escape(tmp_path, member):
    path = tmp_path / "archive.tar"
    with tarfile.open(path, "w") as handle:
        entry = tarfile.TarInfo(member)
        entry.size = 3
        handle.addfile(entry, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(path, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_extract_rejects_links_and_collisions(tmp_path):
    path = tmp_path / "archive.tar"
    with tarfile.open(path, "w") as handle:
        entry = tarfile.TarInfo("link")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "outside"
        handle.addfile(entry)
    with pytest.raises(ValueError, match="Non-regular"):
        extract_archive(path, tmp_path / "out")
    with tarfile.open(path, "w") as handle:
        for content in (b"a", b"b"):
            entry = tarfile.TarInfo("same.txt")
            entry.size = 1
            handle.addfile(entry, io.BytesIO(content))
    with pytest.raises(ValueError, match="Conflicting"):
        extract_archive(path, tmp_path / "out")


def test_output_completion_and_input_change_detection(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    (raw / "data.txt").write_text("original")
    operation = lambda target: (target / "data.txt").write_text("converted")
    assert transaction(out, {"stage": "preprocess"}, [raw], operation)["status"] == "complete"
    assert transaction(out, {"stage": "preprocess"}, [raw], operation, resume=True)["status"] == "already_complete"
    with pytest.raises(FileExistsError):
        transaction(out, {"stage": "preprocess"}, [raw], operation)
    (out / "data.txt").write_text("modified")
    with pytest.raises(ValueError, match="changed or is incomplete"):
        transaction(out, {"stage": "preprocess"}, [raw], operation, resume=True)
    (out / "data.txt").write_text("converted")
    (raw / "data.txt").write_text("different raw content")
    with pytest.raises(ValueError, match="inputs or options changed"):
        transaction(out, {"stage": "preprocess"}, [raw], operation, resume=True)


def test_failed_staging_cannot_resume_or_publish(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()

    def fail(target):
        (target / "unfinished").write_text("partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        transaction(out, {}, [raw], fail)
    assert not out.exists() and out.with_name("out.partial").is_dir()
    with pytest.raises(ValueError, match="mismatched"):
        transaction(out, {"different": True}, [raw], fail, resume=True)
    result = transaction(out, {}, [raw], lambda target: (target / "complete").write_text("done"), resume=True)
    assert result["status"] == "complete" and not (out / "unfinished").exists()
    assert len(list(tmp_path.glob("out.partial.failed-*"))) == 1
    with pytest.raises(ValueError, match="non-nested"):
        transaction(raw / "out", {}, [raw], fail)


def test_mapfree_requires_explicit_group_filter(tmp_path):
    with pytest.raises(ValueError, match="explicit"):
        main(
            [
                "--dataset",
                "mapfree",
                "--stage",
                "metadata",
                "--raw-root",
                str(tmp_path / "raw"),
                "--output-root",
                str(tmp_path / "out"),
                "--metadata-root",
                str(tmp_path / "metadata"),
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="not both"):
        main(
            [
                "--dataset",
                "mapfree",
                "--stage",
                "metadata",
                "--raw-root",
                str(tmp_path / "raw"),
                "--output-root",
                str(tmp_path / "out"),
                "--metadata-root",
                str(tmp_path / "metadata"),
                "--min-group-size",
                "64",
                "--h5-source",
                "cache.h5",
                "--dry-run",
            ]
        )


def test_restricted_metadata_rejects_executable_pickle():
    with pytest.raises(pickle.UnpicklingError, match="Unsupported"):
        _MetadataUnpickler(io.BytesIO(pickle.dumps(eval))).load()


def test_mapfree_h5_rejects_invalid_ranges(tmp_path):
    path = tmp_path / "invalid.h5"
    with h5py.File(path, "w") as data:
        for name, values in dict(
            scenes=[b"scene"],
            sceneids=[0],
            scope=[0],
            video_flags=[False],
            groups=[[0.0, 0.0, 1.0]],
            id_ranges=[[0, 2]],
            images=[[0, 0]],
        ).items():
            data[name] = values
    with pytest.raises(ValueError, match="out of range"):
        validate_h5(path)


@pytest.mark.parametrize("dataset", DATASETS)
def test_dry_run_has_no_filesystem_effects(tmp_path, capsys, dataset):
    root = tmp_path / "missing"
    result = main(["--dataset", dataset, "--stage", "validate", "--raw-root", str(root), "--dry-run"])
    assert result == 0 and not root.exists()
    assert json.loads(capsys.readouterr().out)["writes"] is False


def test_download_dry_run_and_immutable_revision(tmp_path, capsys):
    out = tmp_path / "out"
    main(["--dataset", "omniworld", "--stage", "download", "--output-root", str(out), "--dry-run"])
    assert not out.exists()
    with pytest.raises(ValueError, match="immutable"):
        main(
            [
                "--dataset",
                "omniworld",
                "--stage",
                "download",
                "--output-root",
                str(out),
                "--revision",
                "main",
                "--dry-run",
            ]
        )


def test_frozen_wildrgbd_nested_sequence_and_traversal(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"apple": {"scenes/scene_01": [0, 1]}}))
    args = parser().parse_args(
        [
            "--dataset",
            "wildrgbd",
            "--stage",
            "preprocess",
            "--selection-file",
            str(selection),
            "--scene",
            "apple/scenes/scene_01",
        ]
    )
    assert _selection(args) == {"apple": {"scenes/scene_01": [0, 1]}}
    selection.write_text(json.dumps({"apple": {"../escape": [0]}}))
    with pytest.raises(ValueError, match="Unsafe"):
        _selection(args)


def test_mapfree_staging_preserves_raw_and_checks_subprocess(tmp_path, monkeypatch):
    from cut3r_preparation.vendor import preprocess_mapfree

    raw, colmap, out = tmp_path / "rgb", tmp_path / "colmap", tmp_path / "out"
    (raw / "s00000/seq0").mkdir(parents=True)
    (raw / "s00000/seq0/frame_00000.jpg").write_bytes(b"rgb")
    (colmap / "s00000/seq0").mkdir(parents=True)
    (colmap / "s00000/seq0/cameras.bin").write_bytes(b"calibration")
    calls = []

    def call(argv, check):
        assert check is True and isinstance(argv, list)
        calls.append(argv)
        destination = Path(argv[argv.index("--output_path") + 1])
        (destination / "images").mkdir(parents=True)
        (destination / "sparse").mkdir()

    monkeypatch.setattr(preprocess_mapfree.subprocess, "run", call)
    preprocess_mapfree.prepare(colmap, raw, out)
    assert len(calls) == 1
    assert (colmap / "s00000/seq0/cameras.bin").read_bytes() == b"calibration"
    assert not (colmap / "s00000/dense0").exists()
    assert (out / "s00000/dense0/images/seq0/frame_00000.jpg").read_bytes() == b"rgb"


def test_native_download_uses_pinned_scope_and_standard_auth(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cut3r_preparation.prepare import OMNI_REVISION

    calls = []

    def snapshot(repository, **kwargs):
        calls.append((repository, kwargs))
        target = Path(kwargs["local_dir"]) / "metadata/omniworld_game_metadata.csv"
        target.parent.mkdir(parents=True)
        target.write_text("uid\nscene1\n")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    out = tmp_path / "download"
    main(["--dataset", "omniworld", "--stage", "download", "--output-root", str(out), "--scene", "scene1"])
    assert len(calls) == 1 and calls[0][0] == "InternRobotics/OmniWorld"
    kwargs = calls[0][1]
    assert kwargs["revision"] == OMNI_REVISION and "token" not in kwargs
    assert all("scene1" in value or value.startswith("metadata/") for value in kwargs["allow_patterns"])
    main(["--dataset", "omniworld", "--stage", "download", "--output-root", str(out), "--scene", "scene1", "--resume"])
    assert len(calls) == 1


def test_vkitti_requires_complete_scene_set(tmp_path):
    from cut3r_preparation.prepare import validate

    (tmp_path / "Scene01").mkdir()
    with pytest.raises(ValueError, match="five official"):
        validate("vkitti", tmp_path)


def test_interrupted_download_resumes_identified_staging(tmp_path, monkeypatch):
    from types import SimpleNamespace

    calls = []

    def snapshot(repository, **kwargs):
        target = Path(kwargs["local_dir"]) / "asset.tar.gz"
        calls.append(kwargs)
        if len(calls) == 1:
            target.write_bytes(b"partial-download")
            raise RuntimeError("network interruption")
        assert target.read_bytes() == b"partial-download"
        target.write_bytes(b"completed-download")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    out = tmp_path / "download"
    argv = ["--dataset", "omniworld", "--stage", "download", "--output-root", str(out)]
    with pytest.raises(RuntimeError, match="network interruption"):
        main(argv)
    assert not out.exists() and (tmp_path / "download.partial/.preparation-pending.json").is_file()
    main([*argv, "--resume"])
    assert (out / "asset.tar.gz").read_bytes() == b"completed-download"
    assert not (out / ".preparation-pending.json").exists()
    assert len(calls) == 2


def test_interrupted_archive_resumes_without_rewriting_completed_member(tmp_path, monkeypatch):
    import cut3r_preparation.io as preparation_io

    path = tmp_path / "archive.tar"
    with tarfile.open(path, "w") as handle:
        for name in ("first.txt", "second.txt"):
            entry = tarfile.TarInfo(name)
            entry.size = 4
            handle.addfile(entry, io.BytesIO(b"data"))
    original = preparation_io._copy_member

    def interrupted(stream, target):
        if target.name == "second.txt":
            raise RuntimeError("extraction interruption")
        return original(stream, target)

    monkeypatch.setattr(preparation_io, "_copy_member", interrupted)
    out = tmp_path / "out"
    operation = lambda staging: extract_archive(path, staging)
    with pytest.raises(RuntimeError, match="extraction interruption"):
        transaction(out, {"stage": "extract"}, [path], operation)
    first = tmp_path / "out.partial/first.txt"
    mtime = first.stat().st_mtime_ns
    monkeypatch.setattr(preparation_io, "_copy_member", original)
    transaction(out, {"stage": "extract"}, [path], operation, resume=True)
    assert (out / "first.txt").stat().st_mtime_ns == mtime
    assert (out / "second.txt").read_bytes() == b"data"


def test_partial_extraction_file_is_never_published(tmp_path):
    from cut3r_preparation.io import _copy_member

    class Interrupted:
        def __init__(self):
            self.calls = 0

        def read(self, size):
            self.calls += 1
            if self.calls == 1:
                return b"partial"
            raise RuntimeError("read interruption")

    target = tmp_path / "asset.bin"
    with pytest.raises(RuntimeError, match="read interruption"):
        _copy_member(Interrupted(), target)
    assert not target.exists() and (tmp_path / ".asset.bin.preparation-part").exists()
    _copy_member(io.BytesIO(b"complete"), target)
    assert target.read_bytes() == b"complete"
    assert not (tmp_path / ".asset.bin.preparation-part").exists()


def test_extraction_refuses_preexisting_symlink_parent(tmp_path):
    archive = tmp_path / "archive.tar"
    with tarfile.open(archive, "w") as handle:
        entry = tarfile.TarInfo("link/asset.txt")
        entry.size = 3
        handle.addfile(entry, io.BytesIO(b"bad"))
    out, outside = tmp_path / "out", tmp_path / "outside"
    out.mkdir()
    outside.mkdir()
    (out / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        extract_archive(archive, out)
    assert not (outside / "asset.txt").exists()
