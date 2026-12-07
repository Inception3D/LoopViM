"""Scheduling failures must not produce reusable, falsely exclusive timings."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dvlt.evaluation import scheduler


def identity(pid, parent=1, start=123, uid=None, cgroup="job_55/step_0"):
    return dict(pid=pid, parent=parent, start=start, uid=os.getuid() if uid is None else uid, cgroup=cgroup)


@pytest.fixture
def records(tmp_path):
    manifest = dict(run_id="run", manifest_sha256="manifest", sampling_sha256="samples", models=[])
    spec = dict(id="model", family="dvlt", config_sha256="config")
    manifest["models"] = [spec]
    row = dict(
        run_id="run",
        manifest_sha256="manifest",
        config_sha256="config",
        model_id="model",
        views=2,
        status="ok",
        warmup=3,
        iterations=5,
        warmup_timings_s=[1.0, 1.0, 1.0],
        timings_s=[1.0] * 5,
        allocated_bytes=[100] * 5,
        reserved_bytes=[200] * 5,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, manifest, spec, row


def test_pid_reuse_or_foreign_user_is_never_accepted(monkeypatch):
    live = {100: identity(100, start=77), 200: identity(200, parent=100)}
    monkeypatch.setattr(scheduler, "process_identity", lambda pid: live.get(pid))
    assert scheduler.descendants_of(200, {100: identity(100, start=77)})
    assert not scheduler.descendants_of(200, {100: identity(100, start=76)})
    live[200]["uid"] = os.getuid() + 1
    assert not scheduler.descendants_of(200, {100: identity(100, start=77)})
    live[200]["uid"] = os.getuid()
    live[200]["cgroup"] = "job_56/step_0"
    assert not scheduler.descendants_of(200, {100: identity(100, start=77)})
    live[200]["cgroup"] = "job_55/step_0"
    live[100]["cgroup"] = "job_56/step_0"
    assert not scheduler.descendants_of(200, {100: identity(100, start=77)})


def test_disappearing_nvml_pid_is_requeried_not_assumed_owned(monkeypatch):
    snapshots = iter([[("GPU-1", 100)], []])
    monkeypatch.setattr(scheduler, "gpu_processes", lambda: next(snapshots))
    monkeypatch.setattr(scheduler, "process_identity", lambda pid: None)
    monkeypatch.setattr(scheduler.time, "sleep", lambda _: None)
    assert scheduler.stable_gpu_processes({"GPU-1"}) == []
    monkeypatch.setattr(scheduler, "gpu_processes", lambda: [("GPU-1", 100)])
    assert scheduler.stable_gpu_processes({"GPU-1"}) == [("GPU-1", 100)]


def test_allocation_owner_uses_userid_not_matching_groupid(monkeypatch):
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *a, **k: "0::/job_55/step_0" if str(path) == "/proc/self/cgroup" else original(path, *a, **k),
    )
    info = f"JobId=55 JobState=RUNNING UserId=other({os.getuid()+1}) GroupId=group({os.getuid()}) AllocTRES=gres/gpu=8 NodeList=node"
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=info))
    with pytest.raises(RuntimeError, match="owned"):
        scheduler.require_allocation()


def test_allocation_requires_gpu_and_current_node(monkeypatch):
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *a, **k: "0::/job_55/step_0" if str(path) == "/proc/self/cgroup" else original(path, *a, **k),
    )
    info = f"JobId=55 JobState=RUNNING UserId=user({os.getuid()}) AllocTRES=cpu=8 NodeList=node"
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=info))
    with pytest.raises(RuntimeError, match="no GPUs"):
        scheduler.require_allocation()
    info = info.replace("cpu=8", "cpu=8,gres/gpu=8")
    monkeypatch.setattr(
        scheduler.subprocess,
        "run",
        lambda command, **k: SimpleNamespace(stdout="other-node\n" if command[2] == "hostnames" else info),
    )
    monkeypatch.setattr(scheduler.socket, "gethostname", lambda: "node")
    with pytest.raises(RuntimeError, match="not in"):
        scheduler.require_allocation()


def test_worker_inherits_run_lock_until_it_exits(tmp_path):
    with scheduler.CoordinatorLock(tmp_path):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(0.5)"], pass_fds=tuple(scheduler._LOCK_FDS)
        )
        with pytest.raises(RuntimeError, match="Another coordinator"):
            with scheduler.CoordinatorLock(tmp_path):
                pass
    try:
        with pytest.raises(RuntimeError, match="Another coordinator"):
            with scheduler.CoordinatorLock(tmp_path):
                pass
    finally:
        child.wait(timeout=5)
    with scheduler.CoordinatorLock(tmp_path):
        pass


def test_resume_preserves_completed_tasks_and_original_logs(records, monkeypatch):
    path, manifest, spec, row = records
    output = scheduler.task_output(path.parent, "profile", "model", 2)
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps(row))
    monkeypatch.setattr(scheduler, "require_allocation", lambda: pytest.fail("Completed task should not relaunch"))
    scheduler.run_tasks(path, [dict(phase="profile", model_id="model", views=2)], gpus=(0,))
    log = output.with_suffix(".log")
    log.write_text("old attempt")
    with scheduler._log_stream(output) as stream:
        stream.write("new attempt")
    assert log.read_text() == "old attempt"
    assert len(list(output.parent.glob("*.log"))) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"manifest_sha256": "different"},
        {"timings_s": [1.0]},
        {"allocated_bytes": [float("nan")] * 5},
        {"status": "oom", "failed_stage": "load_model"},
    ],
)
def test_resume_rejects_wrong_identity_incomplete_or_setup_failure(records, change):
    path, manifest, spec, row = records
    row.update(change)
    output = path.parent / "result.json"
    output.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        scheduler.validate_record(output, manifest, spec, "profile", 2)


def test_measured_resource_limit_is_accepted_but_contamination_is_not(records):
    path, manifest, spec, row = records
    row.update(status="oom", failed_stage="timed")
    output = path.parent / "result.json"
    output.write_text(json.dumps(row))
    assert scheduler.validate_record(output, manifest, spec, "profile", 2)["status"] == "oom"
    scheduler._invalidate(output, "GPU was shared", {})
    with pytest.raises(RuntimeError, match="invalid"):
        scheduler.validate_record(output, manifest, spec, "profile", 2)


def test_foreign_gpu_work_invalidates_current_measurement_without_signalling_foreign_pid(records, monkeypatch):
    path, manifest, spec, row = records
    task = dict(phase="profile", model_id="model", views=2)
    output = scheduler.task_output(path.parent, "profile", "model", 2)
    child = SimpleNamespace(pid=100, returncode=None)
    child.poll = lambda: child.returncode
    child.wait = lambda **kwargs: setattr(child, "returncode", -15)
    snapshots = iter([[], [], [("GPU-1", 100), ("GPU-1", 999)]])
    monkeypatch.setattr(scheduler, "stable_gpu_processes", lambda selected: next(snapshots))
    monkeypatch.setattr(scheduler, "process_identity", lambda pid: identity(pid))
    monkeypatch.setattr(scheduler.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(scheduler.time, "sleep", lambda _: None)
    signalled = []
    monkeypatch.setattr(scheduler.os, "killpg", lambda pid, sig: signalled.append((pid, sig)))
    with pytest.raises(RuntimeError, match="Unowned GPU work"):
        scheduler._run_gpu_tasks(path, [(task, output)], manifest, {"model": spec}, (0,), {"GPU-1"}, 0)
    assert signalled == [(100, signal.SIGTERM)]
    assert output.with_suffix(".invalid.json").exists()
    output.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="invalid"):
        scheduler.validate_record(output, manifest, spec, "profile", 2)


def test_worker_exiting_while_stop_is_requested_does_not_break_cleanup(tmp_path, monkeypatch):
    child = SimpleNamespace(pid=100, poll=lambda: None, wait=lambda **kwargs: 0)
    monkeypatch.setattr(scheduler, "process_identity", lambda pid: identity(pid))

    def exited(pid, sig):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(scheduler.os, "killpg", exited)
    stream = (tmp_path / "log").open("w")
    scheduler._stop_owned_workers({0: (child, {}, tmp_path / "result", stream, identity(100))})
    assert stream.closed


@pytest.mark.parametrize("views,batch_size", [(2, 10), (100, 1)])
def test_smoke_requires_the_formal_batch_size(records, views, batch_size):
    from dvlt.evaluation.catalog import METRICS

    path, manifest, spec, row = records
    row.update(
        views=views,
        dataset="ETH3DWAI",
        sampling_sha256=manifest["sampling_sha256"],
        sample_count=batch_size,
        samples=[{}] * batch_size,
        batch_size=batch_size,
        smoke=True,
        metrics={key: 1.0 for key in METRICS},
    )
    output = path.parent / "smoke.json"
    output.write_text(json.dumps(row))
    scheduler.validate_record(output, manifest, spec, "smoke", views, "ETH3DWAI")
    row["batch_size"] = batch_size + 1
    output.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="batch size"):
        scheduler.validate_record(output, manifest, spec, "smoke", views, "ETH3DWAI")
