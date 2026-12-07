# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent cache for deterministic, fully processed evaluation samples."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset


EVAL_CACHE_SCHEMA_VERSION = 1
EVAL_CACHE_MODES = {"off", "readonly"}
_CHUNK_SIZE = 8 * 1024 * 1024
_FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class EvalCacheError(RuntimeError):
    """Raised when an evaluation cache is missing, incompatible, or corrupt."""


def _to_plain_config(config: Any) -> dict[str, Any]:
    if OmegaConf.is_config(config):
        value = OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, Mapping):
        value = dict(config)
    else:
        raise TypeError(f"Expected an OmegaConf config or mapping, got {type(config)!r}")
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping-like data config, got {type(value)!r}")
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _safe_dataset_id(index: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "dataset"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{index:03d}-{slug[:64]}-{suffix}"


def _sample_summary(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {"type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {str(key): _sample_summary(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value)}
    return {"type": type(value).__name__}


def _copy_sample_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous()
    if isinstance(value, Mapping):
        return {key: _copy_sample_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_sample_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_sample_to_cpu(item) for item in value)
    return value


def validate_eval_sample(sample: Any) -> None:
    """Validate the stable cache contract without changing the sample."""
    if not isinstance(sample, Mapping) or not sample:
        raise EvalCacheError(f"Cached evaluation sample must be a non-empty mapping, got {type(sample)!r}")

    def visit(value: Any, path: str) -> None:
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                raise EvalCacheError(f"Cached tensor {path} must be on CPU, got {value.device}")
            if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
                raise EvalCacheError(f"Cached tensor {path} contains non-finite values")
        elif isinstance(value, np.ndarray):
            if np.issubdtype(value.dtype, np.inexact) and not bool(np.isfinite(value).all()):
                raise EvalCacheError(f"Cached array {path} contains non-finite values")
        elif isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")

    visit(sample, "sample")


@dataclass(frozen=True)
class EvalCacheSpec:
    """Resolved cache identity for one deterministic evaluation data configuration."""

    root: Path
    fingerprint: str
    revision: str
    dataset_names: tuple[str, ...]

    @property
    def directory(self) -> Path:
        return self.root / self.fingerprint

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"


def build_eval_cache_spec(data_config: Any, cache_root: str | os.PathLike[str] | None = None) -> EvalCacheSpec:
    """Build a model-independent cache fingerprint from the resolved data config."""
    data = _to_plain_config(data_config)
    root_value = cache_root if cache_root is not None else data.get("eval_cache_root")
    if not root_value:
        raise EvalCacheError(
            "Evaluation cache root is not set. Pass --cache-root, set data.eval_cache_root, "
            "or export DVLT_VALIDATION_CACHE_ROOT and pass it through Hydra."
        )

    configured_test_datasets = data.get("test_datasets", {})
    if not isinstance(configured_test_datasets, Mapping):
        raise EvalCacheError("data.test_datasets must be a mapping")
    disabled_test_datasets = data.get("disabled_test_datasets", [])
    if not isinstance(disabled_test_datasets, (list, tuple)) or any(
        not isinstance(name, str) for name in disabled_test_datasets
    ):
        raise EvalCacheError("data.disabled_test_datasets must be a list of dataset names")
    disabled = set(disabled_test_datasets)
    unknown_disabled = disabled.difference(configured_test_datasets)
    if unknown_disabled:
        raise EvalCacheError(f"data.disabled_test_datasets contains unknown datasets: {sorted(unknown_disabled)}")
    test_datasets = {name: dataset for name, dataset in configured_test_datasets.items() if name not in disabled}
    revision = str(data.get("eval_cache_revision", "v1"))
    fingerprint_payload = {
        "schema_version": EVAL_CACHE_SCHEMA_VERSION,
        "revision": revision,
        "dataset_order": list(test_datasets.keys()),
        "test_datasets": test_datasets,
        "test_config": data.get("test_config", {}),
        "image_size": data.get("image_size"),
        "patch_size": data.get("patch_size"),
    }
    computed_fingerprint = hashlib.sha256(_canonical_json(fingerprint_payload).encode("utf-8")).hexdigest()
    fingerprint_override = data.get("eval_cache_fingerprint")
    if fingerprint_override:
        fingerprint = str(fingerprint_override)
        if _FINGERPRINT_PATTERN.fullmatch(fingerprint) is None:
            raise EvalCacheError(
                "data.eval_cache_fingerprint must be a lowercase 64-character SHA-256 namespace, "
                f"got {fingerprint!r}"
            )
    else:
        fingerprint = computed_fingerprint
    return EvalCacheSpec(
        root=Path(root_value).expanduser().resolve(),
        fingerprint=fingerprint,
        revision=revision,
        dataset_names=tuple(str(name) for name in test_datasets.keys()),
    )


def eval_cache_mode(data_config: Any) -> str:
    data = _to_plain_config(data_config)
    mode = str(data.get("eval_cache_mode", "off"))
    if mode not in EVAL_CACHE_MODES:
        raise EvalCacheError(f"data.eval_cache_mode must be one of {sorted(EVAL_CACHE_MODES)}, got {mode!r}")
    return mode


class EvalCacheReader:
    """Validated readonly view of a completed evaluation cache."""

    def __init__(self, spec: EvalCacheSpec, *, verify_files: bool = True) -> None:
        self.spec = spec
        self.manifest = self._read_manifest()
        self._validate_manifest()
        if verify_files:
            self.verify(checksums=False, load_samples=False)

    def _read_manifest(self) -> dict[str, Any]:
        if not self.spec.manifest_path.is_file():
            raise EvalCacheError(
                f"Evaluation cache manifest is missing: {self.spec.manifest_path}. "
                "Run dvlt.scripts.prewarm_validation_cache before starting training."
            )
        try:
            with self.spec.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise EvalCacheError(f"Failed to read evaluation cache manifest: {self.spec.manifest_path}") from error
        if not isinstance(manifest, dict):
            raise EvalCacheError(f"Evaluation cache manifest must contain an object: {self.spec.manifest_path}")
        return manifest

    def _validate_manifest(self) -> None:
        manifest = self.manifest
        if manifest.get("schema_version") != EVAL_CACHE_SCHEMA_VERSION:
            raise EvalCacheError(
                f"Evaluation cache schema mismatch: expected {EVAL_CACHE_SCHEMA_VERSION}, "
                f"got {manifest.get('schema_version')!r}"
            )
        if manifest.get("fingerprint") != self.spec.fingerprint:
            raise EvalCacheError("Evaluation cache fingerprint does not match the resolved validation config")
        if manifest.get("revision") != self.spec.revision:
            raise EvalCacheError(
                f"Evaluation cache revision mismatch: expected {self.spec.revision!r}, "
                f"got {manifest.get('revision')!r}"
            )
        if not manifest.get("complete", False):
            raise EvalCacheError(
                f"Evaluation cache is incomplete: {self.spec.directory}. Resume the prewarm command first."
            )
        datasets = manifest.get("datasets")
        if not isinstance(datasets, dict):
            raise EvalCacheError("Evaluation cache manifest is missing its datasets mapping")
        if tuple(datasets.keys()) != self.spec.dataset_names:
            raise EvalCacheError(
                "Evaluation cache dataset order mismatch: "
                f"expected {self.spec.dataset_names}, got {tuple(datasets.keys())}"
            )

    def dataset_length(self, name: str) -> int:
        try:
            return int(self.manifest["datasets"][name]["length"])
        except (KeyError, TypeError, ValueError) as error:
            raise EvalCacheError(f"Invalid length metadata for cached dataset {name!r}") from error

    def _sample_entry(self, name: str, index: int) -> tuple[dict[str, Any], Path]:
        try:
            entry = self.manifest["datasets"][name]["samples"][str(index)]
            relative_path = entry["path"]
        except (KeyError, TypeError) as error:
            raise EvalCacheError(f"Cached sample {name}[{index}] is missing from the manifest") from error
        path = self.spec.directory / relative_path
        return entry, path

    def load_sample(self, name: str, index: int, *, validate: bool = False) -> dict[str, Any]:
        entry, path = self._sample_entry(name, index)
        if not path.is_file():
            raise EvalCacheError(f"Cached sample file is missing: {path}")
        if path.stat().st_size != int(entry["size_bytes"]):
            raise EvalCacheError(f"Cached sample size mismatch: {path}")
        try:
            sample = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:
            raise EvalCacheError(f"Failed to load cached evaluation sample: {path}") from error
        if validate:
            validate_eval_sample(sample)
        return sample

    def verify(self, *, checksums: bool, load_samples: bool) -> None:
        """Verify every manifest entry, optionally hashing and deserializing payloads."""
        for name in self.spec.dataset_names:
            length = self.dataset_length(name)
            samples = self.manifest["datasets"][name].get("samples", {})
            if len(samples) != length:
                raise EvalCacheError(f"Cached dataset {name!r} has {len(samples)} manifest entries, expected {length}")
            for index in range(length):
                entry, path = self._sample_entry(name, index)
                if not path.is_file():
                    raise EvalCacheError(f"Cached sample file is missing: {path}")
                if path.stat().st_size != int(entry.get("size_bytes", -1)):
                    raise EvalCacheError(f"Cached sample size mismatch: {path}")
                if checksums and _sha256_file(path) != entry.get("sha256"):
                    raise EvalCacheError(f"Cached sample checksum mismatch: {path}")
                if load_samples:
                    self.load_sample(name, index, validate=True)


class EvalCacheWriter(AbstractContextManager["EvalCacheWriter"]):
    """Atomic, resumable writer for one evaluation cache namespace."""

    def __init__(self, spec: EvalCacheSpec, *, force: bool = False) -> None:
        self.spec = spec
        self.force = force
        self._lock_handle = None
        self.manifest: dict[str, Any] = {}

    def __enter__(self) -> "EvalCacheWriter":
        self.spec.root.mkdir(parents=True, exist_ok=True)
        lock_dir = self.spec.root / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f"{self.spec.fingerprint}.lock"
        self._lock_handle = lock_path.open("a+")
        fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX)
        if self.force and self.spec.directory.exists():
            shutil.rmtree(self.spec.directory)
        self.spec.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self._load_or_create_manifest()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._lock_handle is not None:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    def _load_or_create_manifest(self) -> dict[str, Any]:
        if self.spec.manifest_path.exists():
            with self.spec.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("schema_version") != EVAL_CACHE_SCHEMA_VERSION:
                raise EvalCacheError("Cannot resume an evaluation cache with a different schema version")
            if manifest.get("fingerprint") != self.spec.fingerprint:
                raise EvalCacheError("Cannot resume an evaluation cache with a different fingerprint")
            if manifest.get("revision") != self.spec.revision:
                raise EvalCacheError("Cannot resume an evaluation cache with a different revision")
            return manifest
        manifest = {
            "schema_version": EVAL_CACHE_SCHEMA_VERSION,
            "fingerprint": self.spec.fingerprint,
            "revision": self.spec.revision,
            "complete": False,
            "datasets": {},
        }
        _atomic_write_json(self.spec.manifest_path, manifest)
        return manifest

    def register_dataset(self, name: str, length: int, index: int) -> None:
        datasets = self.manifest["datasets"]
        if name in datasets:
            if int(datasets[name].get("length", -1)) != length:
                raise EvalCacheError(
                    f"Cannot resume cached dataset {name!r}: length changed from "
                    f"{datasets[name].get('length')} to {length}"
                )
            return
        datasets[name] = {
            "id": _safe_dataset_id(index, name),
            "length": int(length),
            "samples": {},
        }
        self.manifest["complete"] = False
        _atomic_write_json(self.spec.manifest_path, self.manifest)

    def _entry_is_valid(self, name: str, index: int) -> bool:
        dataset = self.manifest["datasets"][name]
        entry = dataset["samples"].get(str(index))
        if not isinstance(entry, dict):
            return False
        path = self.spec.directory / entry.get("path", "")
        if not path.is_file() or path.stat().st_size != int(entry.get("size_bytes", -1)):
            return False
        return _sha256_file(path) == entry.get("sha256")

    def pending_indices(self, name: str) -> list[int]:
        dataset = self.manifest["datasets"][name]
        pending = []
        changed = False
        for index in range(int(dataset["length"])):
            if self._entry_is_valid(name, index):
                continue
            dataset["samples"].pop(str(index), None)
            pending.append(index)
            changed = True
        if changed:
            self.manifest["complete"] = False
            _atomic_write_json(self.spec.manifest_path, self.manifest)
        return pending

    def write_sample(self, name: str, index: int, sample: dict[str, Any]) -> None:
        sample = _copy_sample_to_cpu(sample)
        validate_eval_sample(sample)
        dataset = self.manifest["datasets"][name]
        relative_path = Path("datasets") / dataset["id"] / f"{index:06d}.pt"
        path = self.spec.directory / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            torch.save(sample, tmp_path)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
        dataset["samples"][str(index)] = {
            "path": relative_path.as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "summary": _sample_summary(sample),
        }
        self.manifest["complete"] = False
        _atomic_write_json(self.spec.manifest_path, self.manifest)

    def finalize(self) -> None:
        if tuple(self.manifest["datasets"].keys()) != self.spec.dataset_names:
            raise EvalCacheError(
                "Cannot finalize evaluation cache before every configured dataset is registered: "
                f"expected {self.spec.dataset_names}, got {tuple(self.manifest['datasets'].keys())}"
            )
        for name in self.spec.dataset_names:
            dataset = self.manifest["datasets"][name]
            length = int(dataset["length"])
            samples = dataset["samples"]
            if len(samples) != length:
                raise EvalCacheError(
                    f"Cannot finalize evaluation cache: {name!r} has {len(samples)} samples, expected {length}"
                )
            for index in range(length):
                entry = samples.get(str(index))
                if not isinstance(entry, dict):
                    raise EvalCacheError(f"Cannot finalize evaluation cache: {name}[{index}] is missing")
                path = self.spec.directory / entry.get("path", "")
                if not path.is_file() or path.stat().st_size != int(entry.get("size_bytes", -1)):
                    raise EvalCacheError(f"Cannot finalize evaluation cache: invalid payload {path}")
        self.manifest["complete"] = True
        _atomic_write_json(self.spec.manifest_path, self.manifest)


class CachedEvalDataset(Dataset):
    """Dataset backed only by cached post-processing outputs."""

    def __init__(self, reader: EvalCacheReader, dataset_name: str) -> None:
        if dataset_name not in reader.spec.dataset_names:
            raise EvalCacheError(f"Dataset {dataset_name!r} is not present in evaluation cache")
        self.reader = reader
        self.dataset_name = dataset_name

    def __len__(self) -> int:
        return self.reader.dataset_length(self.dataset_name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.reader.load_sample(self.dataset_name, index)


def prepare_readonly_eval_cache(data_config: Any) -> EvalCacheReader | None:
    """Validate the configured cache before model/GPU initialization."""
    mode = eval_cache_mode(data_config)
    if mode == "off":
        return None
    spec = build_eval_cache_spec(data_config)
    return EvalCacheReader(spec, verify_files=True)
