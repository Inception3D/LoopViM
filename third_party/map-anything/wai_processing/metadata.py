"""Preserve fixed scene splits and align covisibility by explicit frame identity."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def write_covisibility_identity(matrix_path, names):
    """Bind an ordered list of actually processed frames to immutable matrix bytes."""
    matrix_path = Path(matrix_path)
    names = [str(name) for name in names]
    if not names or len(set(names)) != len(names):
        raise ValueError("Dense covisibility requires a nonempty, unique frame order")
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(names), len(names)) or matrix.dtype != np.float32:
        raise ValueError("Dense matrix shape/dtype does not match the processed frames")
    digest = hashlib.sha256()
    with matrix_path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    receipt = {
        "schema_version": 1,
        "frame_names": names,
        "matrix_sha256": digest.hexdigest(),
    }
    sidecar = Path(str(matrix_path) + ".frames.json")
    with NamedTemporaryFile(mode="w", dir=sidecar.parent, prefix=".identity-", delete=False) as stream:
        json.dump(receipt, stream, indent=2)
        temporary = Path(stream.name)
    temporary.replace(sidecar)
    return sidecar


def frame_names(scene_meta):
    meta = json.loads(Path(scene_meta).read_text())
    return [str(frame["frame_name"]) for frame in meta["frames"]]


def alignment_indices(source_names, target_names):
    source_names, target_names = list(source_names), list(target_names)
    if len(set(source_names)) != len(source_names) or len(set(target_names)) != len(target_names):
        raise ValueError("Frame identities must be unique")
    lookup = {name: index for index, name in enumerate(source_names)}
    if any(name not in lookup for name in target_names):
        raise ValueError("A converted frame has no matching source covisibility row")
    return np.asarray([lookup[name] for name in target_names], dtype=np.int64)


def align_covisibility(source, source_names, target_scene, *, version="v0", overwrite=False):
    """Write a selected matrix and metadata without modifying the source matrix."""
    from wai_processing.utils.state import SceneProcessLock, set_processing_state

    if Path(version).name != version or version in {".", ".."}:
        raise ValueError("Covisibility version must be a single directory name")
    source, target_scene = Path(source), Path(target_scene)
    names = frame_names(target_scene / "scene_meta.json")
    indices = alignment_indices(source_names, names)
    matrix = np.load(source, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(source_names), len(source_names)) or matrix.dtype != np.float32:
        raise ValueError("Source covisibility must be float32 and match the supplied source frame order")
    if not names:
        raise ValueError("Cannot align an empty scene")
    destination = target_scene / "covisibility" / version
    if source.resolve().is_relative_to(destination.resolve()):
        raise ValueError("Source and destination covisibility must be separate")
    with SceneProcessLock(target_scene):
        existing = list(destination.glob("*.npy")) if destination.exists() else []
        if existing and not overwrite:
            raise FileExistsError(f"Covisibility already exists: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"pairwise_covisibility--{len(names)}x{len(names)}.npy"
        with NamedTemporaryFile(dir=destination, prefix=".matrix-", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            output = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.float32,
                shape=(len(names), len(names)),
            )
            for start in range(0, len(names), 128):
                values = matrix[np.ix_(indices[start : start + 128], indices)]
                if not np.isfinite(values).all():
                    raise ValueError("Covisibility contains non-finite values")
                output[start : start + len(values)] = values
            output.flush()
            del output
            temporary_path.replace(target)
        finally:
            temporary_path.unlink(missing_ok=True)
        for old in existing:
            if old != target:
                old.unlink()
        meta_path = target_scene / "scene_meta.json"
        meta = json.loads(meta_path.read_text())
        meta.setdefault("scene_modalities", {})["pairwise_covisibility"] = {
            "scene_key": target.relative_to(target_scene).as_posix(),
            "format": "mmap",
        }
        with NamedTemporaryFile(mode="w", dir=target_scene, prefix=".metadata-", delete=False) as stream:
            json.dump(meta, stream, indent=2)
            temporary_meta = Path(stream.name)
        temporary_meta.replace(meta_path)
        write_covisibility_identity(target, names)
        set_processing_state(target_scene, "covisibility", "finished")
    return target


def materialize_split(scene_ids, wai_root, destination):
    """Write an exact ordered split; missing scenes never silently shrink it."""
    names = [str(name) for name in scene_ids]
    if len(set(names)) != len(names) or not names:
        raise ValueError("A fixed split must contain nonempty, unique scene IDs")
    for name in names:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid scene name: {name}")
    missing = [name for name in names if not (Path(wai_root) / name / "scene_meta.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Fixed split has {len(missing)} missing scenes: {missing[:10]}")
    destination = Path(destination)
    if destination.exists():
        if np.load(destination, allow_pickle=True).tolist() != names:
            raise FileExistsError("Existing split differs from the fixed ordered scene IDs")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=".split-", delete=False) as stream:
        np.save(stream, np.asarray(names, dtype=object), allow_pickle=True)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--source-frames",
        type=Path,
        required=True,
        help="JSON array containing the source matrix frame order",
    )
    parser.add_argument("--target-scene", type=Path, required=True)
    parser.add_argument("--version", default="v0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    align_covisibility(
        args.source,
        json.loads(args.source_frames.read_text()),
        args.target_scene,
        version=args.version,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
