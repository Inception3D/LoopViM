"""Archived rendering verifies records while leaving the original run untouched."""

import fcntl
from types import SimpleNamespace

import pytest

from dvlt.evaluation import render
from dvlt.evaluation.manifest import digest, fingerprint, read_json, save_json, validate_manifest


@pytest.fixture
def archived_run(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    spec = dict(id="model", config_sha256="config")
    manifest = dict(
        run_id="run",
        sampling_sha256="samples",
        models=[spec],
        accuracy_views=[2],
        datasets=["ETH3DWAI"],
        paths=dict(accuracy="accuracy", profile="profile", flops="flops", samples="samples.json"),
        source_hashes={"/unavailable/original_source.py": "original"},
        weights={"/unavailable/original_model.safetensors": dict(sha256="weight", size=1, mtime_ns=1)},
    )
    manifest["manifest_sha256"] = fingerprint(manifest)
    save_json(root / "manifest.json", manifest)
    save_json(
        root / "status.json",
        dict(run_id="run", manifest_sha256=manifest["manifest_sha256"], status="complete", phase="render"),
    )
    (root / "coordinator.lock").write_text("original coordinator\n")
    data = SimpleNamespace(
        manifest=manifest, models={"model": spec}, profile={"model": {2: {}}}, flops={("model", 2): {}}
    )
    monkeypatch.setattr(render, "load_paper_data", lambda path: data)
    calls = []
    monkeypatch.setattr(render, "validate_record", lambda *args: calls.append(args))
    return root, manifest, calls


def test_render_is_read_only_and_independent_of_inference_installation(archived_run, monkeypatch):
    root, manifest, calls = archived_run
    before = {path.relative_to(root): digest(path) for path in root.rglob("*") if path.is_file()}
    output = root.parent / "figures"
    monkeypatch.setattr(render, "render_paper_figures", lambda source, destination: destination)
    assert render.render_completed_run(root, output) == output
    assert [(args[3], args[4]) for args in calls] == [("accuracy", 2), ("profile", 2), ("flops", 2)]
    assert {path.relative_to(root): digest(path) for path in root.rglob("*") if path.is_file()} == before


def test_dataset_suite_keeps_completed_run_validation(archived_run, monkeypatch):
    root, _, calls = archived_run
    before = {path.relative_to(root): digest(path) for path in root.rglob("*") if path.is_file()}
    output = root.parent / "datasets"
    rendered = []
    monkeypatch.setattr(render, "render_dataset_figures", lambda *args: rendered.append(args) or output)
    assert render.render_completed_run(root, output, suite="datasets") == output
    assert len(calls) == 3
    assert rendered == [(root / "manifest.json", output)]
    assert {path.relative_to(root): digest(path) for path in root.rglob("*") if path.is_file()} == before
    with pytest.raises(ValueError, match="Unknown"):
        render.render_completed_run(root, output, suite="missing")


@pytest.mark.parametrize("status,phase", [("running", "profile"), ("failed", "render"), ("phase_complete", "accuracy")])
def test_render_rejects_incomplete_run(archived_run, status, phase):
    root, manifest, _ = archived_run
    save_json(
        root / "status.json",
        dict(run_id="run", manifest_sha256=manifest["manifest_sha256"], status=status, phase=phase),
    )
    with pytest.raises(ValueError, match="completed"):
        render.validate_completed_run(root)


def test_render_rejects_altered_definition_and_wrong_status_identity(archived_run):
    root, manifest, _ = archived_run
    status = read_json(root / "status.json")
    save_json(root / "status.json", {**status, "run_id": "another"})
    with pytest.raises(ValueError, match="another run"):
        render.validate_completed_run(root)
    save_json(root / "status.json", status)
    save_json(root / "manifest.json", {**manifest, "sampling_sha256": "changed"})
    with pytest.raises(ValueError, match="identity hash"):
        render.validate_completed_run(root)


def test_render_rejects_invalid_record_before_creating_figures(archived_run, monkeypatch):
    root, _, _ = archived_run

    def reject(*args):
        raise ValueError("Incomplete warmup measurements")

    monkeypatch.setattr(render, "validate_record", reject)
    monkeypatch.setattr(render, "render_paper_figures", lambda *args: pytest.fail("must not render"))
    with pytest.raises(ValueError, match="warmup"):
        render.render_completed_run(root, root.parent / "figures")


def test_render_refuses_run_output_and_active_coordinator(archived_run):
    root, _, _ = archived_run
    with pytest.raises(ValueError, match="outside"):
        render.render_completed_run(root, root / "figures")
    with (root / "coordinator.lock").open() as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="active coordinator"):
            render.render_completed_run(root, root.parent / "figures")


def test_execution_manifest_still_requires_original_sources(tmp_path):
    sample = tmp_path / "samples.json"
    sample.write_text("{}")
    source = tmp_path / "source.py"
    source.write_text("original")
    manifest = dict(
        paths={"samples": "samples.json"},
        sampling_sha256=digest(sample),
        weights={},
        source_hashes={str(source): digest(source)},
    )
    manifest["manifest_sha256"] = fingerprint(manifest)
    save_json(tmp_path / "manifest.json", manifest)
    source.write_text("changed")
    with pytest.raises(ValueError, match="Implementation changed"):
        validate_manifest(tmp_path / "manifest.json")
