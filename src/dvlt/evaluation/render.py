"""Read completed measurement records without changing their source run."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

from .dataset_figures import render_dataset_figures
from .manifest import fingerprint, read_json
from .paper import load_paper_data, render_paper_figures
from .scheduler import validate_record


@contextmanager
def _read_lock(root):
    """Share an existing coordinator lock without creating or rewriting it."""
    path = root / "coordinator.lock"
    if not path.exists():
        yield
        return
    with path.open("r") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An active coordinator owns this evaluation run") from error
        yield


def validate_completed_run(run):
    """Check recorded identity and completeness independently of installed code.

    Rendering uses stored measurements, so the original inference installation,
    datasets, and weights need not remain available. Executing or resuming an
    evaluation continues to require their identities through validate_manifest.
    """
    root = Path(run).expanduser().resolve(strict=True)
    manifest = read_json(root / "manifest.json")
    expected = manifest.get("manifest_sha256")
    if not expected or fingerprint({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != expected:
        raise ValueError("Run manifest has changed or lacks its identity hash")
    status = read_json(root / "status.json")
    if (status.get("run_id"), status.get("manifest_sha256")) != (manifest["run_id"], expected):
        raise ValueError("Completion status belongs to another run definition")
    if status.get("status") != "complete" and not (
        status.get("status") == "phase_complete" and status.get("phase") == "render"
    ):
        raise ValueError("Only a completed evaluation run can be rendered")
    data = load_paper_data(root / "manifest.json")
    for spec in data.models.values():
        name = spec["id"]
        for view in manifest["accuracy_views"]:
            for dataset in manifest["datasets"]:
                path = root / manifest["paths"]["accuracy"] / name / f"v{view:04d}" / f"{dataset}.json"
                validate_record(path, manifest, spec, "accuracy", view, dataset)
        for view in data.profile[name]:
            path = root / manifest["paths"]["profile"] / name / f"v{view:04d}.json"
            validate_record(path, manifest, spec, "profile", view)
        for model_id, view in data.flops:
            if model_id == name:
                path = root / manifest["paths"]["flops"] / name / f"v{view:04d}.json"
                validate_record(path, manifest, spec, "flops", view)
    return data


def render_completed_run(run, output, *, suite="paper"):
    """Publish new figures while leaving every file in the completed run intact."""
    root = Path(run).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("Render output must be outside the immutable evaluation run")
    renderers = {"paper": render_paper_figures, "datasets": render_dataset_figures}
    if suite not in renderers:
        raise ValueError(f"Unknown figure suite: {suite}")
    with _read_lock(root):
        validate_completed_run(root)
        return renderers[suite](root / "manifest.json", output)
