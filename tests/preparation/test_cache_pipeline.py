import hashlib
import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from dvlt.scripts import prepare_data
from dvlt.scripts.preprocess.tav2_wb_covisibility_graph_cache import (
    build_cache,
    graph_receipt_path,
    validate_cache_identity,
)


def source_scene(root, names=("first", "second", "last"), shape=None):
    scene = root / "Example"
    (scene / "covisibility/v0").mkdir(parents=True)
    metadata = {"frames": [{"frame_name": name} for name in names]}
    (scene / "scene_meta.json").write_text(json.dumps(metadata))
    matrix = scene / "covisibility/v0/matrix.npy"
    np.save(matrix, np.ones(shape or (len(names), len(names)), np.float32))
    matrix.with_name(matrix.name + ".frames.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "frame_names": list(names),
                "matrix_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
            }
        )
    )
    return scene, matrix


def build(root, output, *, overwrite=False):
    build_cache(
        root=root,
        output=output,
        scene_names=None,
        threshold=0.25,
        covisibility_version="v0",
        block_rows=2,
        store_scores=False,
        score_dtype=np.float16,
        overwrite=overwrite,
        compression=None,
        progress=False,
    )


def test_default_stage_order_and_unchanged_parameters(tmp_path):
    plan = prepare_data.build_plan(environ={}, root=tmp_path)
    assert [step["stage"] for step in plan["commands"]] == [
        "graph",
        "inventory",
        "index",
        "index",
        "orientation",
        "validation",
    ]
    assert plan["workers"] == 8
    assert plan["config_name"] == "loopvim-final-recipe-stage1"
    assert plan["environment"]["CUDA_VISIBLE_DEVICES"] == ""
    assert plan["environment"]["DVLT_SOURCE_ORIENTATION_BUILD_WORKERS"] == "8"
    assert "--threshold" in plan["commands"][0]["argv"]
    assert "0.25" in plan["commands"][0]["argv"]
    assert "--checksums" in plan["commands"][1]["argv"]
    assert "--checksums" in plan["commands"][3]["argv"]
    assert "--verify" in plan["commands"][-1]["argv"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", prepare_data.STAGES)
def test_targeted_stage_requires_graph_identity_without_rebuild(tmp_path, stage):
    plan = prepare_data.build_plan(stage=stage, workers=3, environ={}, root=tmp_path)
    assert plan["workers"] == 3
    if stage != "graph":
        assert plan["commands"][0]["stage"] == "graph-identity"
        assert plan["commands"][0]["argv"][-1] == "--verify-existing"
        assert {row["stage"] for row in plan["commands"][1:]} == {stage}


def test_environment_paths_workers_and_explicit_rebuild(tmp_path):
    plan = prepare_data.build_plan(
        stage="graph",
        rebuild_graph=True,
        root=tmp_path,
        environ={
            "PYTHON": "chosen-python",
            "WAI_DATA": "/datasets/wai",
            "DVLT_PREP_WORKERS": "4",
            "DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH": "/cache/graph.h5",
        },
    )
    assert plan["workers"] == 4
    command = plan["commands"][0]["argv"]
    assert command[0] == "chosen-python"
    assert "/datasets/wai/tav2_wb" in command and "/cache/graph.h5" in command
    assert command[-1] == "--overwrite"
    with pytest.raises(ValueError, match="requires"):
        prepare_data.build_plan(stage="inventory", rebuild_graph=True)
    with pytest.raises(ValueError, match="positive"):
        prepare_data.build_plan(workers=0)


def test_dry_run_never_creates_directories_or_subprocesses(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run attempted a mutation or subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    from pathlib import Path

    monkeypatch.setattr(Path, "mkdir", forbidden)
    prepare_data.main(["--dry-run", "--workers", "2"])
    assert json.loads(capsys.readouterr().out)["workers"] == 2
    assert not list(tmp_path.iterdir())


def test_execution_stops_before_inventory_if_graph_validation_fails(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        prepare_data.main([])
    assert len(calls) == 1
    assert calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_valid_graph_receipt_and_repeated_readonly_verification(tmp_path):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    source_scene(root)
    build(root, output)
    before = {path: path.stat().st_mtime_ns for path in (output, graph_receipt_path(output))}
    for _ in range(2):
        receipt = validate_cache_identity(root=root, output=output)
        assert receipt["sources"][0]["frame_count"] == 3
        assert receipt["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert all(path.stat().st_mtime_ns == timestamp for path, timestamp in before.items())
    with pytest.raises(FileExistsError):
        build(root, output)
    build(root, output, overwrite=True)
    validate_cache_identity(root=root, output=output)


@pytest.mark.parametrize("shape", [(2, 2), (4, 4), (3, 4)])
def test_matrix_size_must_match_exactly_no_prefix_truncation(tmp_path, shape):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    source_scene(root, shape=shape)
    with pytest.raises(ValueError, match="shape"):
        build(root, output)
    assert not output.exists()


def test_unknown_row_order_cannot_be_inferred_from_matching_shape(tmp_path):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    _, matrix = source_scene(root)
    matrix.with_name(matrix.name + ".frames.json").unlink()
    with pytest.raises(ValueError, match="frame-order identity is missing"):
        build(root, output)
    assert not output.exists()


def test_wrong_row_order_rejected(tmp_path):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    scene, _ = source_scene(root)
    path = scene / "scene_meta.json"
    metadata = json.loads(path.read_text())
    metadata["frames"].reverse()
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="frame-order"):
        build(root, output)


@pytest.mark.parametrize("change", ["dense", "metadata", "graph", "threshold", "version", "frame_order"])
def test_stale_graph_identity_is_rejected(tmp_path, change):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    scene, matrix = source_scene(root)
    build(root, output)
    kwargs = {}
    if change == "dense":
        np.save(matrix, np.eye(3, dtype=np.float32))
    elif change == "metadata":
        path = scene / "scene_meta.json"
        value = json.loads(path.read_text())
        value["extra"] = "changed"
        path.write_text(json.dumps(value))
    elif change == "graph":
        with h5py.File(output, "r+") as handle:
            handle["scenes/Example/indices"][0] = 2
    elif change == "threshold":
        kwargs["threshold"] = 0.5
    elif change == "version":
        kwargs["covisibility_version"] = "v1"
    else:
        path = matrix.with_name(matrix.name + ".frames.json")
        value = json.loads(path.read_text())
        value["frame_names"].reverse()
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        validate_cache_identity(root=root, output=output, **kwargs)


def test_legacy_graph_requires_explicit_rebuild(tmp_path):
    root, output = tmp_path / "data", tmp_path / "graph.h5"
    source_scene(root)
    build(root, output)
    graph_receipt_path(output).unlink()
    with pytest.raises(ValueError, match="Legacy graphs"):
        validate_cache_identity(root=root, output=output)
    build(root, output, overwrite=True)
    assert validate_cache_identity(root=root, output=output)["schema_version"] == 1


def test_cli_reuse_preserves_existing_valid_graph(tmp_path, monkeypatch):
    from dvlt.scripts.preprocess import tav2_wb_covisibility_graph_cache as module

    root, output = tmp_path / "data", tmp_path / "graph.h5"
    source_scene(root)
    build(root, output)
    before = output.stat().st_mtime_ns
    monkeypatch.setattr(sys, "argv", ["graph", "--root", str(root), "--output", str(output), "--reuse-existing"])
    module.main()
    assert output.stat().st_mtime_ns == before
