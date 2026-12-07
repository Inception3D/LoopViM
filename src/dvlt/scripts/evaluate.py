"""Prepare, execute, resume and render a complete multi-view evaluation."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys
import time
import traceback

from dvlt.evaluation.catalog import ACCURACY_VIEWS, DATASETS, PROFILE_VIEWS, build_catalog
from dvlt.evaluation.manifest import (
    digest,
    fingerprint,
    read_json,
    save_json,
    serialize_config,
    source_identity,
    validate_manifest,
)


def prepare(args):
    from dvlt.evaluation.data import prepare_samples
    from dvlt.evaluation.models import recurrent_config, mapanything_config

    output = args.output.expanduser().resolve()
    models = build_catalog(
        args.final_model, args.offline_root, read_json(args.checkpoints) if args.checkpoints else None
    )
    output.mkdir(parents=True, exist_ok=False)
    print("Preparing fixed scene/frame samples", flush=True)
    prepare_samples(args.data_root, args.metadata_root, output / "samples.json", views=ACCURACY_VIEWS, data_seed=777)
    weights = {}
    for model in models:
        model["seed"] = args.seed
        if model["family"] == "mapanything":
            model["model_config"] = serialize_config(mapanything_config(model))
        elif model["family"] in {"dvlt", "loopvim"}:
            model["resolved_model_config"] = serialize_config(recurrent_config(model))
        weight = Path(model["checkpoint"])
        if str(weight) not in weights:
            print(f"Fingerprinting {model['id']} weights", flush=True)
            stat = weight.stat()
            weights[str(weight)] = dict(sha256=digest(weight), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        model["checkpoint_sha256"] = weights[str(weight)]["sha256"]
        model["config_sha256"] = fingerprint({key: value for key, value in model.items() if key != "checkpoint"})
    import dvlt
    import mapanything
    import torch

    roots = [Path(dvlt.__file__).resolve().parent, Path(mapanything.__file__).resolve().parent]
    if args.external_sources_root:
        # Only the optional inference packages used by the catalog are included.
        third_party = args.external_sources_root.expanduser().resolve()
        roots += [third_party / name for name in ("vggt-omega", "Pi3", "Depth-Anything-3")]
        if any(not root.is_dir() for root in roots):
            raise FileNotFoundError("An optional baseline implementation root is missing")
    manifest = dict(
        schema_version=1,
        run_id=output.name,
        created_utc=datetime.now(timezone.utc).isoformat(),
        models=models,
        datasets=list(DATASETS),
        accuracy_views=list(ACCURACY_VIEWS),
        profile_views=list(PROFILE_VIEWS),
        seed=args.seed,
        data_seed=777,
        num_workers=args.num_workers,
        data_root=str(args.data_root.expanduser().resolve(strict=True)),
        metadata_root=str(args.metadata_root.expanduser().resolve(strict=True)),
        paths=dict(
            samples="samples.json", accuracy="accuracy", profile="profile", flops="flops", capacity="capacity.json"
        ),
        sampling_sha256=digest(output / "samples.json"),
        weights=weights,
        source_hashes=source_identity(roots),
        environment=dict(python=os.sys.version, torch=torch.__version__, cuda=torch.version.cuda),
        protocol=dict(
            amp_dtype="bf16",
            profile_batch_size=1,
            warmup=3,
            iterations=5,
            capacity_spacing=50,
            capacity_max_views=1700,
            native_resolution=True,
            flops="matmul/convolution/attention QK and AV; MAC=2",
            metric_dataset_weight="equal",
            metric_view_weight="equal",
            timing_scope="wrapper forward including postprocessing",
        ),
    )
    manifest["manifest_sha256"] = fingerprint(manifest)
    save_json(output / "manifest.json", manifest, exclusive=True)
    save_json(output / "plan.json", execution_plan(manifest), exclusive=True)
    print(f"Prepared {output / 'manifest.json'}", flush=True)
    print("600 accuracy tasks; 25 model configurations; 8 accuracy view counts; no GPU work started", flush=True)


def execution_plan(manifest):
    return dict(
        run_id=manifest["run_id"],
        manifest_sha256=manifest["manifest_sha256"],
        accuracy=[
            dict(phase="accuracy", model_id=model["id"], views=views, dataset=dataset)
            for model in manifest["models"]
            for views in manifest["accuracy_views"]
            for dataset in manifest["datasets"]
        ],
        smoke=[dict(phase="smoke", model_id=model["id"], views=2, dataset=DATASETS[0]) for model in manifest["models"]]
        + [
            dict(phase="smoke", model_id=model, views=100, dataset=DATASETS[0])
            for model in ("loopvim_c16_r32", "loopvim_c128_r32", "mapanything_me")
        ]
        + [
            dict(phase="profile", model_id=model["id"], views=2)
            for model in manifest["models"]
            if model["family"] != "loopvim" or model["id"] == "loopvim_c64_r16"
        ],
        flops=[
            dict(phase="flops", model_id=model["id"], views=views)
            for model in manifest["models"]
            for views in (*ACCURACY_VIEWS, 1000)
        ],
        profile_candidates=[
            dict(phase="profile", model_id=model["id"], views=views)
            for model in manifest["models"]
            for views in manifest["profile_views"]
        ],
        notes=[
            "Larger unmeasured view counts are not labelled OOM after a resource failure.",
            "Capacity refinement adds formal measurements on a 50-view grid.",
            "All datasets use the same precomputed frame sequences for all models.",
        ],
    )


def _profile_rows(root, manifest, model):
    from dvlt.evaluation.scheduler import validate_record

    invalid = list((root / "profile" / model["id"]).glob("*.invalid.json"))
    if invalid:
        raise ValueError(f"Contaminated profiling measurements require a new run: {invalid[0]}")
    rows = []
    for path in sorted((root / "profile" / model["id"]).glob("*.json")):
        if path.name.endswith(".progress.json"):
            continue
        match = re.fullmatch(r"v(\d{4,})\.json", path.name)
        if not match:
            raise ValueError(f"Unknown profiling record requires inspection: {path}")
        rows.append(validate_record(path, manifest, model, "profile", int(match.group(1))))
    return rows


def profile_all(path, manifest, gpus):
    from dvlt.evaluation.scheduler import RESOURCE_LIMITS, run_tasks

    root = path.parent
    for views in manifest["profile_views"]:
        tasks = []
        for model in manifest["models"]:
            rows = _profile_rows(root, manifest, model)
            if any(row["status"] in RESOURCE_LIMITS and row["views"] < views for row in rows):
                continue
            tasks.append(dict(phase="profile", model_id=model["id"], views=views))
        run_tasks(path, tasks, gpus=gpus)


def refine_capacity(path, manifest, gpus):
    from dvlt.evaluation.scheduler import RESOURCE_LIMITS, run_tasks

    root = path.parent
    step = manifest["protocol"]["capacity_spacing"]
    maximum = manifest["protocol"]["capacity_max_views"]
    while True:
        tasks, bounds = [], {}
        for model in manifest["models"]:
            rows = _profile_rows(root, manifest, model)
            successes = [row["views"] for row in rows if row["status"] == "ok"]
            failures = [row["views"] for row in rows if row["status"] in RESOURCE_LIMITS]
            if not successes:
                raise RuntimeError(f"No successful formal measurement for {model['id']}")
            low, high = max(successes), min(failures, default=None)
            if high is not None and low >= high:
                raise RuntimeError(f"Non-monotone resource boundary for {model['id']}; inspect measurements")
            if high is None and low < maximum:
                raise RuntimeError(f"Incomplete capacity grid for {model['id']}")
            bounds[model["id"]] = dict(
                last_success_views=low,
                first_failure_views=high,
                failure_type=next((row["status"] for row in rows if row["views"] == high), None),
                right_censored=high is None,
                last_success_record=f"profile/{model['id']}/v{low:04d}.json",
                first_failure_record=f"profile/{model['id']}/v{high:04d}.json" if high is not None else None,
            )
            if high is not None and high - low > step:
                middle = ((low + high) // (2 * step)) * step
                if not low < middle < high:
                    raise RuntimeError(f"Cannot refine capacity interval {low}, {high}")
                tasks.append(dict(phase="profile", model_id=model["id"], views=middle))
        if not tasks:
            result = dict(
                run_id=manifest["run_id"],
                manifest_sha256=manifest["manifest_sha256"],
                models=bounds,
                spacing=step,
                max_views=maximum,
                protocol="formal 3+5 at all reported points",
            )
            save_json(root / "capacity.json", result)
            return
        run_tasks(path, tasks, gpus=gpus)


def _task_from_output(root, path, manifest):
    """Decode only known task locations; unknown files require inspection."""
    parts = path.relative_to(root).parts
    phase = parts[0]
    if phase in {"accuracy", "smoke"} and len(parts) == 4:
        model_id, view_part, filename = parts[1:]
        match = re.fullmatch(r"v(\d{4,})", view_part)
        dataset = Path(filename).stem
        valid = match and filename == f"{dataset}.json" and dataset in manifest["datasets"]
    elif phase in {"profile", "pilot", "flops"} and len(parts) == 3:
        model_id, filename = parts[1:]
        match = re.fullmatch(r"v(\d{4,})\.json", filename)
        dataset = None
        valid = match is not None
    else:
        valid = False
    if not valid:
        raise ValueError(f"Unknown task JSON requires manual inspection: {path}")
    models = {model["id"]: model for model in manifest["models"]}
    if model_id not in models:
        raise ValueError(f"Unknown model in task JSON: {path}")
    views = int(match.group(1))
    if views < 2 or (phase in {"accuracy", "smoke"} and views not in manifest["accuracy_views"]):
        raise ValueError(f"Unknown view count in task JSON: {path}")
    return dict(phase=phase, model_id=model_id, views=views, dataset=dataset), models[model_id]


def archive_failed_tasks(root, manifest):
    """Archive verified error records after full run validation and under its lock.

    All candidates are checked before any file is moved. Successful results and
    resource boundaries remain in place. Neither unknown JSON nor invalidated
    measurements can be made retryable by this operation.
    """
    from dvlt.evaluation.scheduler import validate_record, validate_record_identity

    invalid = next(root.rglob("*.invalid.json"), None)
    if invalid is not None:
        raise ValueError(f"Invalidated measurements cannot be retried: {invalid}")
    failed, files = [], set()
    for phase in ("smoke", "accuracy", "profile", "pilot", "flops"):
        for path in sorted((root / phase).rglob("*.json")):
            if path.name.endswith(".progress.json"):
                # Progress is a known sidecar, but its location must still name
                # a real task. It is never mistaken for a final measurement.
                _task_from_output(root, path.with_name(path.name.replace(".progress.json", ".json")), manifest)
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Linked task JSON requires manual inspection: {path}")
            task, model = _task_from_output(root, path, manifest)
            try:
                row = read_json(path)
            except (ValueError, OSError) as error:
                raise ValueError(f"Unreadable task JSON requires manual inspection: {path}") from error
            validate_record_identity(row, manifest, model, phase, task["views"], task["dataset"])
            if row.get("status") != "error":
                validate_record(path, manifest, model, phase, task["views"], task["dataset"])
                continue
            failed.append(task)
            files.add(path)
            files.update(path.parent.glob(f"{path.stem}.attempt-*.log"))
            files.update(
                file for file in (path.with_suffix(".log"), path.with_suffix(".progress.json")) if file.exists()
            )
    if not failed:
        return None
    for file in files:
        if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Linked task artifact requires manual inspection: {file}")
    receipt = dict(
        run_id=manifest["run_id"],
        manifest_sha256=manifest["manifest_sha256"],
        operation="archive_failed_tasks",
        created_unix=time.time(),
        tasks=failed,
        files={file.relative_to(root).as_posix(): digest(file) for file in sorted(files)},
    )
    archive = root / "attempts" / f"retry-{time.time_ns()}"
    archive.mkdir(parents=True, exist_ok=False)
    save_json(archive / "retry.json", receipt, exclusive=True)
    for file in sorted(files):
        destination = archive / file.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        file.rename(destination)
    print(f"Archived {len(failed)} failed tasks in {archive}; successful results remain unchanged", flush=True)
    return archive


def _save_failure(root, manifest, phase, error):
    receipt = dict(
        run_id=manifest["run_id"] if manifest else root.name,
        status="interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError, SystemExit)) else "failed",
        phase=phase,
        exception_type=type(error).__name__,
        error=str(error),
        traceback=traceback.format_exc(),
        coordinator_pid=os.getpid(),
        updated_unix=time.time(),
    )
    if manifest is not None:
        receipt["manifest_sha256"] = manifest["manifest_sha256"]
    # Try both receipts even when one location cannot be written, and preserve
    # the original evaluation exception if recording its failure also fails.
    for destination, exclusive in (
        (root / "status.json", False),
        (root / "failures" / f"failure-{time.time_ns()}.json", True),
    ):
        try:
            save_json(destination, receipt, exclusive=exclusive)
        except Exception as receipt_error:
            print(f"Could not write failure receipt {destination}: {receipt_error}", file=sys.stderr, flush=True)


def run(args):
    from dvlt.evaluation.data import validate_manifest as validate_samples
    from dvlt.evaluation.scheduler import CoordinatorLock, run_tasks

    path = args.manifest.expanduser().resolve()
    root = path.parent
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {root}")
    # Lock contention must never overwrite another live coordinator's status.
    with CoordinatorLock(root):
        manifest, phase = None, "validation"
        try:
            invalid = next(root.rglob("*.invalid.json"), None)
            if invalid is not None:
                raise ValueError(f"Invalidated measurements cannot be resumed: {invalid}")
            manifest = validate_manifest(path)
            validate_samples(root / manifest["paths"]["samples"], manifest["data_root"])
            plan = execution_plan(manifest)
            if args.dry_run:
                print(f"Identity and samples verified: {path}")
                print(
                    f"smoke={len(plan['smoke'])}, accuracy={len(plan['accuracy'])}, "
                    f"FLOPs={len(plan['flops'])}, profiling candidates={len(plan['profile_candidates'])}"
                )
                if args.retry_failed:
                    print("Dry-run leaves failed records and all attempts unchanged")
                return
            if args.retry_failed:
                phase = "retry_failed"
                archive_failed_tasks(root, manifest)
            phases = (
                ("smoke", "flops", "accuracy", "profile", "capacity", "render")
                if args.phase == "all"
                else (args.phase,)
            )
            for phase in phases:
                print(f"Starting phase: {phase}", flush=True)
                save_json(
                    root / "status.json",
                    dict(
                        run_id=manifest["run_id"],
                        manifest_sha256=manifest["manifest_sha256"],
                        status="running",
                        phase=phase,
                        coordinator_pid=os.getpid(),
                        updated_unix=time.time(),
                    ),
                )
                # Inference sources and weights stay pinned across every phase/resume.
                validate_manifest(path)
                if phase in {"smoke", "accuracy"}:
                    run_tasks(path, plan[phase], gpus=args.gpus)
                elif phase == "flops":
                    run_tasks(path, plan[phase], cpu_workers=args.cpu_workers)
                elif phase == "profile":
                    profile_all(path, manifest, args.gpus)
                elif phase == "capacity":
                    refine_capacity(path, manifest, args.gpus)
                else:
                    from dvlt.evaluation.paper import render_paper_figures

                    render_paper_figures(path, args.figures)
            save_json(
                root / "status.json",
                dict(
                    run_id=manifest["run_id"],
                    manifest_sha256=manifest["manifest_sha256"],
                    status="complete" if args.phase == "all" else "phase_complete",
                    phase=phases[-1],
                    coordinator_pid=os.getpid(),
                    updated_unix=time.time(),
                ),
            )
        except BaseException as error:
            if not args.dry_run:
                _save_failure(root, manifest, phase, error)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("prepare", help="Fix the model and sample identities; no GPU work")
    create.add_argument("--data-root", type=Path, required=True)
    create.add_argument("--metadata-root", type=Path, required=True)
    create.add_argument("--offline-root", type=Path, required=True)
    create.add_argument("--final-model", type=Path, default=Path("outputs/final_models/loopvim-stage4-conv-final"))
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--checkpoints", type=Path, help="JSON mapping of baseline IDs to local checkpoint paths")
    create.add_argument("--external-sources-root", type=Path)
    create.add_argument("--seed", type=int, default=0)
    create.add_argument("--num-workers", type=int, default=12)
    execute = sub.add_parser("run", help="Execute or resume an existing immutable run")
    execute.add_argument("--manifest", type=Path, required=True)
    execute.add_argument(
        "--phase", choices=("all", "smoke", "accuracy", "profile", "capacity", "flops", "render"), default="all"
    )
    execute.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    execute.add_argument("--cpu-workers", type=int, default=4)
    execute.add_argument("--dry-run", action="store_true")
    execute.add_argument(
        "--retry-failed", action="store_true", help="Archive verified error records and retry those tasks"
    )
    execute.add_argument("--figures", type=Path, default=Path("outputs/selected_visualizations/loopvim_paper_layout"))
    render = sub.add_parser("render", help="Render completed measurements on CPU without modifying the run")
    render.add_argument("--run", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument(
        "--suite",
        choices=("paper", "datasets"),
        default="paper",
        help="Original eleven figures, or twelve figures per dataset and Average3",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "render":
        from dvlt.evaluation.render import render_completed_run

        print(render_completed_run(args.run, args.output, suite=args.suite))
    else:
        run(args)


if __name__ == "__main__":
    main()
