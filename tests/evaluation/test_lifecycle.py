"""Run failures and explicit retries preserve measurement identities and evidence."""

import json
from types import SimpleNamespace

import pytest

from dvlt.evaluation import data, scheduler
from dvlt.evaluation.manifest import digest, read_json
from dvlt.scripts import evaluate


@pytest.fixture
def run_fixture(tmp_path, monkeypatch):
    model = dict(id="dvlt_r8", family="dvlt", config_sha256="config")
    manifest = dict(
        run_id="run",
        manifest_sha256="identity",
        sampling_sha256="sampling",
        models=[model],
        datasets=["ETH3DWAI"],
        accuracy_views=[2, 4, 100],
        profile_views=[2, 4, 100],
        data_root=str(tmp_path / "data"),
        paths=dict(samples="samples.json"),
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    args = SimpleNamespace(
        manifest=path,
        dry_run=False,
        retry_failed=False,
        phase="accuracy",
        gpus=(0,),
        cpu_workers=1,
        figures=tmp_path / "figures",
    )
    monkeypatch.setattr(evaluate, "validate_manifest", lambda path: manifest)
    monkeypatch.setattr(data, "validate_manifest", lambda *args: {})
    return args, manifest


def _record(root, manifest, *, phase="profile", views=2, status="ok", **overrides):
    model = manifest["models"][0]
    dataset = "ETH3DWAI" if phase in {"accuracy", "smoke"} else None
    path = scheduler.task_output(root, phase, model["id"], views, dataset)
    row = dict(
        run_id=manifest["run_id"],
        manifest_sha256=manifest["manifest_sha256"],
        config_sha256=model["config_sha256"],
        model_id=model["id"],
        views=views,
        sampling_sha256=manifest["sampling_sha256"],
        status=status,
        warmup=3,
        iterations=5,
        warmup_timings_s=[1.0] * 3,
        timings_s=[1.0] * 5,
        allocated_bytes=[100] * 5,
        reserved_bytes=[200] * 5,
    )
    if dataset:
        row["dataset"] = dataset
    row.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row))
    return path


@pytest.mark.parametrize(
    "error,expected", [(RuntimeError("worker failed"), "failed"), (KeyboardInterrupt(), "interrupted")]
)
def test_phase_exception_updates_status_and_retains_original_error(run_fixture, monkeypatch, error, expected):
    args, manifest = run_fixture

    def fail(*a, **k):
        raise error

    monkeypatch.setattr(scheduler, "run_tasks", fail)
    with pytest.raises(type(error)) as raised:
        evaluate.run(args)
    assert raised.value is error
    status = read_json(args.manifest.parent / "status.json")
    assert status["status"] == expected
    assert status["phase"] == "accuracy"
    assert status["manifest_sha256"] == manifest["manifest_sha256"]
    receipts = list((args.manifest.parent / "failures").glob("*.json"))
    assert len(receipts) == 1
    assert read_json(receipts[0]) == status


def test_validation_failure_is_recorded_without_trusting_manifest(run_fixture, monkeypatch):
    args, _ = run_fixture
    monkeypatch.setattr(evaluate, "validate_manifest", lambda path: (_ for _ in ()).throw(ValueError("changed source")))
    with pytest.raises(ValueError, match="changed source"):
        evaluate.run(args)
    status = read_json(args.manifest.parent / "status.json")
    assert status["status"] == "failed"
    assert status["phase"] == "validation"
    assert "manifest_sha256" not in status


def test_lock_contention_does_not_overwrite_live_status(run_fixture):
    args, _ = run_fixture
    status = args.manifest.parent / "status.json"
    status.write_text('{"status":"running","coordinator_pid":999}')
    before = status.read_bytes()
    with scheduler.CoordinatorLock(args.manifest.parent):
        with pytest.raises(RuntimeError, match="Another coordinator"):
            evaluate.run(args)
    assert status.read_bytes() == before
    assert not (args.manifest.parent / "failures").exists()


def test_failure_receipt_io_error_does_not_hide_original_error(run_fixture, monkeypatch, capsys):
    args, _ = run_fixture
    original = RuntimeError("model execution failed")
    real_save = evaluate.save_json

    def save(path, receipt, **kwargs):
        if receipt.get("status") == "failed":
            raise PermissionError("receipt unwritable")
        return real_save(path, receipt, **kwargs)

    def fail(*a, **k):
        raise original

    monkeypatch.setattr(evaluate, "save_json", save)
    monkeypatch.setattr(scheduler, "run_tasks", fail)
    with pytest.raises(RuntimeError) as raised:
        evaluate.run(args)
    assert raised.value is original
    assert "receipt unwritable" in capsys.readouterr().err


def test_dry_run_retry_flag_never_archives_or_rewrites_status(run_fixture):
    args, manifest = run_fixture
    args.dry_run = args.retry_failed = True
    failed = _record(args.manifest.parent, manifest, phase="accuracy", status="error")
    status = args.manifest.parent / "status.json"
    status.write_text('{"status":"failed"}')
    before = {path: path.read_bytes() for path in (failed, status)}
    evaluate.run(args)
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (args.manifest.parent / "attempts").exists()
    assert not (args.manifest.parent / "failures").exists()


def test_explicit_retry_archives_failed_artifacts_but_preserves_success(run_fixture, monkeypatch):
    args, manifest = run_fixture
    args.retry_failed = True
    root = args.manifest.parent
    failed = _record(root, manifest, phase="accuracy", status="error")
    log = failed.with_suffix(".log")
    log.write_text("error traceback")
    success = _record(root, manifest)
    success_hash = digest(success)
    failed_hash, log_hash = digest(failed), digest(log)
    calls = []

    def resume(*a, **k):
        assert not failed.exists()
        assert digest(success) == success_hash
        calls.append(True)

    monkeypatch.setattr(scheduler, "run_tasks", resume)
    evaluate.run(args)
    assert calls == [True]
    archives = list((root / "attempts").iterdir())
    assert len(archives) == 1
    assert digest(archives[0] / failed.relative_to(root)) == failed_hash
    assert digest(archives[0] / log.relative_to(root)) == log_hash
    receipt = read_json(archives[0] / "retry.json")
    assert receipt["manifest_sha256"] == manifest["manifest_sha256"]
    assert receipt["files"][failed.relative_to(root).as_posix()] == failed_hash
    assert read_json(root / "status.json")["status"] == "phase_complete"


@pytest.mark.parametrize("problem", ["partial", "unknown", "wrong_identity", "wrong_type", "invalid"])
def test_retry_rejects_unverified_files_before_archiving_any_task(run_fixture, problem):
    args, manifest = run_fixture
    root = args.manifest.parent
    failed = _record(root, manifest, phase="accuracy", status="error")
    other = _record(root, manifest, phase="accuracy", status="error", views=4)
    if problem == "partial":
        other.write_text('{"status":')
    elif problem == "unknown":
        other.rename(other.with_name("unknown.json"))
    elif problem == "wrong_identity":
        contents = read_json(other)
        contents["manifest_sha256"] = "another-run"
        other.write_text(json.dumps(contents))
    elif problem == "wrong_type":
        other.write_text("[]")
    else:
        other.with_suffix(".invalid.json").write_text("{}")
    before = failed.read_bytes()
    with pytest.raises(ValueError):
        evaluate.archive_failed_tasks(root, manifest)
    assert failed.read_bytes() == before
    assert not (root / "attempts").exists()


def test_identity_validation_happens_before_retry_archive(run_fixture, monkeypatch):
    args, manifest = run_fixture
    args.retry_failed = True
    failed = _record(args.manifest.parent, manifest, phase="accuracy", status="error")
    monkeypatch.setattr(
        evaluate, "validate_manifest", lambda path: (_ for _ in ()).throw(ValueError("weights changed"))
    )
    with pytest.raises(ValueError, match="weights changed"):
        evaluate.run(args)
    assert failed.exists()
    assert not (args.manifest.parent / "attempts").exists()


def test_bad_profile_identity_cannot_skip_larger_tasks(run_fixture, monkeypatch):
    args, manifest = run_fixture
    _record(args.manifest.parent, manifest, views=4, status="oom", failed_stage="timed", config_sha256="wrong-model")
    monkeypatch.setattr(
        scheduler, "run_tasks", lambda *a, **k: pytest.fail("No GPU tasks should start before validation")
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        evaluate.profile_all(args.manifest, manifest, (0,))


def test_missing_manifest_in_existing_run_records_validation_failure(run_fixture, monkeypatch):
    args, _ = run_fixture
    args.manifest.unlink()
    monkeypatch.setattr(evaluate, "validate_manifest", read_json)
    with pytest.raises(FileNotFoundError):
        evaluate.run(args)
    status = read_json(args.manifest.parent / "status.json")
    assert status["status"] == "failed"
    assert status["phase"] == "validation"
