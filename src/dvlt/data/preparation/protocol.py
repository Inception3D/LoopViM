"""Portable, ordered dataset selections used by the released training recipe."""

from __future__ import annotations

import hashlib
import io
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any


def _resource(name: str):
    return files("dvlt.data.preparation").joinpath("resources", name)


def list_selections() -> dict[str, dict[str, Any]]:
    """Return metadata indexed by ``dataset_id/split`` without loading the lists."""
    manifest = json.loads(_resource("manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported dataset selection schema")
    return manifest["selections"]


def selection_identity(dataset_id: str, split: str = "train") -> dict[str, Any]:
    key = f"{dataset_id}/{split}"
    try:
        return dict(list_selections()[key])
    except KeyError as exc:
        raise ValueError(f"No frozen selection for {key}") from exc


def _valid_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and not any(character in value for character in ("/", "\\", "\n", "\r", "\0"))
    )


def load_selection(dataset_id: str, split: str = "train") -> list[str] | dict[str, dict[str, list[int]]]:
    """Read the frozen selection and check its hash, counts and safe identifiers.

    Scene lists and frame lists retain their original order. No available-data
    filtering or new train/validation split is performed here.
    """
    identity = selection_identity(dataset_id, split)
    data = _resource(identity["resource"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != identity["sha256"]:
        raise ValueError(f"Dataset selection checksum mismatch: {dataset_id}/{split}")
    if identity["kind"] == "scene_list":
        result = data.decode("utf-8").splitlines()
        if len(result) != identity["count"] or len(set(result)) != len(result) or not all(map(_valid_name, result)):
            raise ValueError(f"Invalid scene selection: {dataset_id}/{split}")
        return result
    result = json.loads(data)
    sequence_count = frame_count = 0
    for category, instances in result.items():
        if not _valid_name(category) or not isinstance(instances, dict):
            raise ValueError("Invalid selected-sequence category")
        for instance, frame_ids in instances.items():
            if (
                not isinstance(instance, str)
                or not all(_valid_name(part) for part in instance.split("/"))
                or not isinstance(frame_ids, list)
            ):
                raise ValueError("Invalid selected sequence")
            if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in frame_ids):
                raise ValueError("Invalid selected frame ID")
            if len(set(frame_ids)) != len(frame_ids):
                raise ValueError("Duplicate selected frame ID")
            sequence_count += 1
            frame_count += len(frame_ids)
    if sequence_count != identity["count"] or frame_count != identity["frame_count"]:
        raise ValueError("Selected sequence/frame count mismatch")
    return result


def validate_selection_file(dataset_id: str, split: str, path: str | Path) -> dict[str, Any]:
    """Reject a missing or reordered split instead of substituting a new one."""
    import numpy as np

    identity = selection_identity(dataset_id, split)
    path = Path(path)
    if identity["kind"] == "scene_list":
        # Upstream scene-list NPY files may contain object strings. These files
        # are trusted dataset metadata; do not use untrusted pickled NPY input.
        actual_array = np.load(path, allow_pickle=True)
        if actual_array.ndim != 1:
            raise ValueError(f"Expected a one-dimensional scene selection: {path}")
        actual = actual_array.tolist()
    else:
        actual = json.loads(path.read_text())
    if actual != load_selection(dataset_id, split):
        raise ValueError(f"Selection differs from the released protocol: {dataset_id}/{split}")
    return identity


def materialize_selection(dataset_id: str, split: str, output_root: str | Path) -> Path:
    """Write the exact reader-compatible NPY/JSON; refuse to replace different data.

    ``output_root`` is the shared WAI metadata root for scene lists, and the
    processed dataset root for CO3D/WildRGBD selections. Existing equivalent
    files are accepted without rewriting them.
    """
    import numpy as np

    identity = selection_identity(dataset_id, split)
    value = load_selection(dataset_id, split)
    path = Path(output_root) / identity["target"]
    if path.exists():
        validate_selection_file(dataset_id, split, path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if identity["kind"] == "scene_list":
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(value, dtype=identity["numpy_dtype"]), allow_pickle=True)
        data = buffer.getvalue()
    else:
        data = (json.dumps(value, separators=(",", ":")) + "\n").encode("utf-8")
    # Publish only a complete file; O_EXCL on the final link prevents two
    # writers from replacing a different selection between existence checks.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
        try:
            os.link(temporary, path)
        except FileExistsError:
            validate_selection_file(dataset_id, split, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
