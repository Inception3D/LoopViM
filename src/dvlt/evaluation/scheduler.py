"""A resumable coordinator with one worker per GPU and explicit device ownership."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import fcntl
import io
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

from .manifest import read_json, save_json


RESOURCE_LIMITS = {"oom", "indexing_limit"}
_LOCK_FDS = set()


def gpu_processes():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [(row[0].strip(), int(row[1])) for row in csv.reader(io.StringIO(result.stdout)) if row]


def gpu_uuids():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return {int(row[0]): row[1].strip() for row in csv.reader(io.StringIO(result.stdout)) if row}


def process_identity(pid):
    """Read kernel process identity, including start time to distinguish PID reuse."""
    try:
        directory = Path(f"/proc/{pid}")
        stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        return dict(
            pid=pid,
            parent=int(stat[1]),
            start=int(stat[19]),
            uid=directory.stat().st_uid,
            cgroup=(directory / "cgroup").read_text(),
        )
    except FileNotFoundError:
        return None


def descendants_of(pid, ancestors):
    """Match ancestry against recorded start times, user and allocation cgroup."""
    seen = set()
    allowed_cgroups = {identity["cgroup"] for identity in ancestors.values()}
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            identity = process_identity(pid)
            if identity is None or identity["uid"] != os.getuid() or identity["cgroup"] not in allowed_cgroups:
                return False
            if pid in ancestors:
                expected = ancestors[pid]
                return identity["start"] == expected["start"] and identity["cgroup"] == expected["cgroup"]
            pid = identity["parent"]
        except (OSError, ValueError, IndexError):
            return False
    return False


def stable_gpu_processes(selected):
    """Requery exited PIDs instead of treating a stale NVML snapshot as ownership."""
    for attempt in range(3):
        rows = [(uuid, pid) for uuid, pid in gpu_processes() if uuid in selected]
        missing = []
        for _, pid in rows:
            try:
                if process_identity(pid) is None:
                    missing.append(pid)
            except (OSError, ValueError, IndexError):
                # Inaccessible processes remain unknown and block scheduling.
                pass
        if not missing or attempt == 2:
            return rows
        time.sleep(0.1)


def require_allocation():
    """The caller must already be inside an allocated Slurm task."""
    cgroup = Path("/proc/self/cgroup").read_text()
    match = re.search(r"job[_/-](\d+)", cgroup)
    if not match:
        raise RuntimeError("GPU evaluation must run inside an existing Slurm allocation")
    job = match.group(1)
    info = subprocess.run(["scontrol", "show", "job", "-o", job], check=True, capture_output=True, text=True).stdout
    fields = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", info))
    owner = re.fullmatch(r"[^()]+\((\d+)\)", fields.get("UserId", ""))
    if (
        fields.get("JobState") != "RUNNING"
        or fields.get("JobId") != job
        or not owner
        or int(owner.group(1)) != os.getuid()
    ):
        raise RuntimeError(f"Not a running allocation owned by this user: {job}")
    if not re.search(r"(?:^|,)gres/gpu(?:\:[^=,]+)?=[1-9]\d*(?:,|$)", fields.get("AllocTRES", "")):
        raise RuntimeError("The current Slurm allocation has no GPUs")
    hosts = subprocess.run(
        ["scontrol", "show", "hostnames", fields["NodeList"]], check=True, capture_output=True, text=True
    ).stdout.split()
    if socket.gethostname().split(".")[0] not in {host.split(".")[0] for host in hosts}:
        raise RuntimeError("This host is not in the current Slurm allocation")
    return job


class CoordinatorLock:
    def __init__(self, root):
        self.path = Path(root) / "coordinator.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.stream.close()
            raise RuntimeError("Another coordinator owns this run") from error
        self.stream.seek(0)
        self.stream.truncate()
        self.stream.write(str(os.getpid()) + "\n")
        self.stream.flush()
        _LOCK_FDS.add(self.stream.fileno())
        return self

    def __exit__(self, *args):
        _LOCK_FDS.discard(self.stream.fileno())
        self.stream.close()


def _log_stream(output):
    """Keep failed attempts while allowing an interrupted task to be retried."""
    path = output.with_suffix(".log")
    if path.exists():
        path = output.with_suffix(f".attempt-{time.time_ns()}.log")
    return path.open("x")


def _invalidate(output, reason, task):
    save_json(output.with_suffix(".invalid.json"), dict(reason=reason, task=task, updated_unix=time.time()))


def _stop_owned_workers(running):
    """Signal only the subprocess groups that this coordinator created."""
    for process, _, _, _, identity in running.values():
        if process.poll() is None and descendants_of(process.pid, {process.pid: identity}):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process, _, _, stream, identity in running.values():
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if descendants_of(process.pid, {process.pid: identity}):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
        finally:
            stream.close()


def task_output(root, phase, model_id, views, dataset=None):
    directory = Path(root) / phase / model_id
    if phase in {"accuracy", "smoke"}:
        return directory / f"v{views:04d}" / f"{dataset}.json"
    return directory / f"v{views:04d}.json"


def validate_record_identity(row, manifest, spec, phase, views, dataset=None):
    """Check identity independently of success, including retryable errors."""
    if not isinstance(row, dict):
        raise ValueError("A task record must be a JSON object; inspect the malformed result")
    expected = dict(
        run_id=manifest["run_id"],
        manifest_sha256=manifest["manifest_sha256"],
        config_sha256=spec["config_sha256"],
        model_id=spec["id"],
        views=views,
    )
    if phase in {"accuracy", "smoke"}:
        expected.update(sampling_sha256=manifest["sampling_sha256"], dataset=dataset)
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Result identity mismatch for {phase}/{spec['id']}/{views}/{dataset}")


def validate_record(path, manifest, spec, phase, views, dataset=None):
    if path.with_suffix(".invalid.json").exists():
        raise RuntimeError(f"Interrupted or shared-GPU measurement is invalid: {path}")
    row = read_json(path)
    validate_record_identity(row, manifest, spec, phase, views, dataset)
    allowed = {"ok"} | (RESOURCE_LIMITS if phase in {"profile", "pilot"} else set())
    if row.get("status") not in allowed:
        raise RuntimeError(f"Failed task retained at {path}; inspect it before creating a new run")
    if phase == "profile" and (row.get("warmup"), row.get("iterations")) != (3, 5):
        raise ValueError(f"Non-formal measurement in profile: {path}")
    if phase == "pilot" and (row.get("warmup"), row.get("iterations")) != (1, 1):
        raise ValueError(f"Wrong pilot measurement protocol: {path}")
    if phase in {"profile", "pilot"}:
        if row["status"] in RESOURCE_LIMITS:
            if row.get("failed_stage") not in {"synthetic_input", "warmup", "timed"}:
                raise ValueError(f"Failure outside measurement cannot define capacity: {path}")
        else:
            warmup, iterations = (3, 5) if phase == "profile" else (1, 1)
            if len(row.get("warmup_timings_s", [])) != warmup:
                raise ValueError(f"Incomplete warmup measurements: {path}")
            if any(not math.isfinite(v) or v <= 0 for v in row["warmup_timings_s"]):
                raise ValueError(f"Invalid warmup measurements: {path}")
            for key in ("timings_s", "allocated_bytes", "reserved_bytes"):
                values = row.get(key, [])
                if len(values) != iterations or any(not math.isfinite(v) or v <= 0 for v in values):
                    raise ValueError(f"Incomplete or non-finite {key}: {path}")
    if phase in {"accuracy", "smoke"}:
        if row.get("sampling_sha256") != manifest["sampling_sha256"] or row.get("dataset") != dataset:
            raise ValueError(f"Sampling or dataset mismatch: {path}")
        from .catalog import METRICS, accuracy_batch_size

        expected_count = (
            accuracy_batch_size(spec, views)
            if phase == "smoke"
            else {"ETH3DWAI": 130, "ScanNetPPWAI": 300, "TartanAirV2WBWAI": 50}[dataset]
        )
        if (
            row.get("sample_count") != expected_count
            or len(row.get("samples", [])) != expected_count
            or bool(row.get("smoke")) != (phase == "smoke")
        ):
            raise ValueError(f"Incomplete or wrong accuracy protocol: {path}")
        if row.get("batch_size") != accuracy_batch_size(spec, views):
            raise ValueError(f"Wrong accuracy batch size: {path}")
        if any(not math.isfinite(row.get("metrics", {}).get(key, float("nan"))) for key in METRICS):
            raise ValueError(f"Missing or non-finite accuracy metrics: {path}")
    return row


def run_tasks(manifest_path, tasks, *, gpus=(), cpu_workers=4, stagger=5.0):
    """Run a finite task batch; preserve completed records and stop on real errors.

    A task contains phase, model_id, views and optional dataset. Resource failures
    are accepted only for cost measurements. No task's failure creates synthetic
    records for unmeasured larger view counts.
    """
    path = Path(manifest_path).resolve()
    root = path.parent
    manifest = read_json(path)
    models = {s["id"]: s for s in manifest["models"]}
    waiting = []
    seen = set()
    for task in tasks:
        output = task_output(root, task["phase"], task["model_id"], task["views"], task.get("dataset"))
        if output in seen:
            raise ValueError(f"Duplicate task output: {output}")
        seen.add(output)
        if output.with_suffix(".invalid.json").exists():
            raise RuntimeError(f"Invalid measurement retained at {output}; inspect its .invalid.json record")
        if output.exists():
            validate_record(
                output, manifest, models[task["model_id"]], task["phase"], task["views"], task.get("dataset")
            )
        else:
            waiting.append((task, output))
    if not waiting:
        return
    if not gpus:
        if any(task["phase"] != "flops" for task, _ in waiting):
            raise ValueError("GPU IDs are required for numerical evaluation")
        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            futures = [pool.submit(_execute_cpu, path, task, output) for task, output in waiting]
            for future in futures:
                future.result()
        for task, output in waiting:
            validate_record(
                output, manifest, models[task["model_id"]], task["phase"], task["views"], task.get("dataset")
            )
        return

    require_allocation()
    devices = gpu_uuids()
    if len(set(gpus)) != len(gpus) or any(gpu not in devices for gpu in gpus):
        raise ValueError("Unknown or duplicate GPU IDs")
    selected = {devices[gpu] for gpu in gpus}
    declared = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
    if declared and all(item.isdigit() for item in declared.split(",")):
        if not set(gpus).issubset({int(item) for item in declared.split(",")}):
            raise ValueError("Requested GPU IDs are outside the Slurm task's GPU assignment")
    with ExitStack() as locks:
        lock_root = Path(tempfile.gettempdir()) / f"dvlt-evaluation-gpus-{os.getuid()}"
        for uuid in sorted(selected):
            locks.enter_context(CoordinatorLock(lock_root / uuid))
        _run_gpu_tasks(path, waiting, manifest, models, gpus, selected, stagger)


def _run_gpu_tasks(path, waiting, manifest, models, gpus, selected, stagger):
    root = path.parent
    occupied = stable_gpu_processes(selected)
    if occupied:
        raise RuntimeError(f"Selected GPUs already have compute processes: {occupied}")
    running = {}
    next_start = 0.0
    failed = None
    count = 0
    total = len(waiting)
    try:
        while waiting or running:
            active_pids = {process.pid: identity for process, _, _, _, identity in running.values()}
            unknown = [
                (uuid, pid) for uuid, pid in stable_gpu_processes(selected) if not descendants_of(pid, active_pids)
            ]
            if unknown:
                reason = f"Unowned GPU work appeared during measurement: {unknown}"
                for _, task, output, _, _ in running.values():
                    _invalidate(output, reason, task)
                raise RuntimeError(reason)
            for gpu, (process, task, output, stream, _) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                stream.close()
                del running[gpu]
                count += 1
                try:
                    if code:
                        raise RuntimeError(f"Worker exit {code}: {task}; see {output.with_suffix('.log')}")
                    validate_record(
                        output, manifest, models[task["model_id"]], task["phase"], task["views"], task.get("dataset")
                    )
                except Exception as error:
                    failed = error
                print(f"Completed {count}/{total}: {task}", flush=True)
                save_json(
                    root / "progress.json",
                    dict(
                        phase=task["phase"],
                        completed=count,
                        total=total,
                        active=[item[1] for item in running.values()],
                        pending=len(waiting),
                        error=str(failed) if failed else None,
                        updated_unix=time.time(),
                    ),
                )
            if failed:
                # Drain independently valid workers; stop admitting new tasks.
                waiting.clear()
            else:
                free = [gpu for gpu in gpus if gpu not in running]
                if waiting and free and time.monotonic() >= next_start:
                    task, output = waiting.pop(0)
                    gpu = free[0]
                    output.parent.mkdir(parents=True, exist_ok=True)
                    stream = _log_stream(output)
                    try:
                        process = subprocess.Popen(
                            _command(path, task, output),
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            env=_environment(str(gpu)),
                            start_new_session=True,
                            pass_fds=tuple(_LOCK_FDS),
                        )
                    except BaseException:
                        stream.close()
                        raise
                    identity = process_identity(process.pid)
                    if identity is None:
                        # A child that already exited remains a zombie until reaped;
                        # unexpected /proc invisibility must not authorize a PID.
                        process.terminate()
                        process.wait()
                        stream.close()
                        raise RuntimeError("Cannot establish worker process identity")
                    running[gpu] = (process, task, output, stream, identity)
                    next_start = time.monotonic() + stagger
                    print(f"Started GPU {gpu}: {task}", flush=True)
            if waiting or running:
                time.sleep(0.25)
    except BaseException:
        # A completed file not yet accepted when coordination is interrupted must
        # not be silently reused. Incomplete workers without files can be retried.
        for _, task, output, _, _ in running.values():
            if output.exists() and not output.with_suffix(".invalid.json").exists():
                _invalidate(output, "Coordinator interrupted before result acceptance", task)
        raise
    finally:
        _stop_owned_workers(running)
    if failed:
        raise failed


def _command(manifest, task, output):
    result = [
        sys.executable,
        "-u",
        "-m",
        "dvlt.evaluation.worker",
        "--manifest",
        str(manifest),
        "--phase",
        task["phase"],
        "--model",
        task["model_id"],
        "--views",
        str(task["views"]),
        "--output",
        str(output),
    ]
    if task.get("dataset"):
        result += ["--dataset", task["dataset"]]
    return result


def _environment(gpu):
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLBACKEND="Agg",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )


def _execute_cpu(manifest, task, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with _log_stream(output) as stream:
        subprocess.run(
            _command(manifest, task, output),
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=_environment(""),
            check=True,
            pass_fds=tuple(_LOCK_FDS),
        )
