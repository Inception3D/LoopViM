"""Immutable run definitions and atomic measurement records."""

import hashlib
import json
import math
import os
from pathlib import Path


def serialize_config(value):
    """Represent infinite configuration bounds without nonstandard JSON numbers."""
    if isinstance(value, dict):
        return {key: serialize_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_config(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN is not a valid model configuration")
        return {"__config_float__": str(value)}
    return value


def deserialize_config(value):
    if isinstance(value, dict):
        if set(value) == {"__config_float__"}:
            if value["__config_float__"] not in {"inf", "-inf"}:
                raise ValueError("Invalid configuration bound")
            return float(value["__config_float__"])
        return {key: deserialize_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [deserialize_config(item) for item in value]
    return value


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(text)
        if exclusive:
            # A hard link publishes the completed bytes atomically and fails if
            # another worker already owns the result. A crash cannot expose a
            # partly written final JSON file.
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def source_identity(roots):
    """Fingerprint installed implementation/configuration files, excluding outputs."""
    files = {}
    for root in map(Path, roots):
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml"} and "__pycache__" not in path.parts:
                files[str(path.resolve())] = digest(path)
    return files


def validate_manifest(path, *, full=True):
    manifest = read_json(path)
    expected = manifest.pop("manifest_sha256")
    if fingerprint(manifest) != expected:
        raise ValueError("Run manifest changed; create a new run for a different protocol")
    manifest["manifest_sha256"] = expected
    root = Path(path).resolve().parent
    if digest(root / manifest["paths"]["samples"]) != manifest["sampling_sha256"]:
        raise ValueError("Sample manifest changed")
    for weight, info in manifest["weights"].items():
        stat = Path(weight).stat()
        if stat.st_size != info["size"] or stat.st_mtime_ns != info["mtime_ns"]:
            raise ValueError(f"Weights changed during this run: {weight}")
        if full and digest(weight) != info["sha256"]:
            raise ValueError(f"Weight identity mismatch: {weight}")
    if full:
        for file, sha in manifest["source_hashes"].items():
            if digest(file) != sha:
                raise ValueError(f"Implementation changed during this run: {file}")
    return manifest


def receipt(manifest, spec):
    return dict(
        run_id=manifest["run_id"],
        manifest_sha256=manifest["manifest_sha256"],
        config_sha256=spec["config_sha256"],
        sampling_sha256=manifest["sampling_sha256"],
    )
