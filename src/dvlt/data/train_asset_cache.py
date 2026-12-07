# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

"""Readonly metadata-only training indexes and source corruption filtering."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from omegaconf import OmegaConf


TRAIN_ASSET_CACHE_SCHEMA_VERSION = 1
TRAIN_ASSET_CACHE_MODES = {"off", "readonly"}
TRAIN_ASSET_CACHE_BACKENDS = {"wai_raw_index"}
_HASH_CHUNK_SIZE = 8 * 1024 * 1024
_FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class TrainAssetCacheError(RuntimeError):
    """Raised when a training-asset cache is missing, incompatible, or corrupt."""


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


def _safe_dataset_id(index: int, name: str) -> str:
    slug = "".join(char if char.isalnum() or char in "_.-" else "-" for char in name).strip("-.") or "dataset"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{index:03d}-{slug[:64]}-{suffix}"


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train_asset_cache_mode(data_config: Any) -> str:
    data = _to_plain_config(data_config)
    mode = str(data.get("train_asset_cache_mode", "off"))
    if mode not in TRAIN_ASSET_CACHE_MODES:
        raise TrainAssetCacheError(
            f"data.train_asset_cache_mode must be one of {sorted(TRAIN_ASSET_CACHE_MODES)}, got {mode!r}"
        )
    return mode


@dataclass(frozen=True)
class TrainAssetCacheSpec:
    """Resolved identity for a subset of deterministic training assets."""

    root: Path
    fingerprint: str
    revision: str
    dataset_names: tuple[str, ...]
    dataset_ids: tuple[str, ...]

    @property
    def directory(self) -> Path:
        return self.root / self.fingerprint

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    @property
    def lock_path(self) -> Path:
        return self.root / f".{self.fingerprint}.lock"

    def dataset_directory(self, name: str) -> Path:
        try:
            index = self.dataset_names.index(name)
        except ValueError as error:
            raise KeyError(name) from error
        return self.directory / "datasets" / self.dataset_ids[index]


def build_train_asset_cache_spec(
    data_config: Any,
    *,
    cache_root: str | os.PathLike[str] | None = None,
    dataset_names: Sequence[str] | None = None,
) -> TrainAssetCacheSpec:
    """Build a model-independent cache fingerprint from resolved train data config."""
    data = _to_plain_config(data_config)
    root_value = cache_root if cache_root is not None else data.get("train_asset_cache_root")
    if not root_value:
        raise TrainAssetCacheError(
            "Training asset cache root is not set. Pass --cache-root, set data.train_asset_cache_root, "
            "or export DVLT_TRAIN_ASSET_CACHE_ROOT and pass it through Hydra."
        )

    train_datasets = data.get("train_datasets", {})
    if not isinstance(train_datasets, Mapping):
        raise TrainAssetCacheError("data.train_datasets must be a mapping")
    configured = list(data.get("train_asset_cache_datasets", [])) if dataset_names is None else list(dataset_names)
    if not configured:
        raise TrainAssetCacheError(
            "No training datasets were selected for caching. Set data.train_asset_cache_datasets or pass --datasets."
        )
    if len(configured) != len(set(configured)):
        raise TrainAssetCacheError(f"Cached training dataset names must be unique, got {configured!r}")
    unknown = [name for name in configured if name not in train_datasets]
    if unknown:
        raise TrainAssetCacheError(
            f"Cached training datasets are not present in data.train_datasets: {unknown}. "
            f"Available: {list(train_datasets)}"
        )

    revision = str(data.get("train_asset_cache_revision", "v1"))
    selected_configs = {name: train_datasets[name] for name in configured}
    fingerprint_payload = {
        "schema_version": TRAIN_ASSET_CACHE_SCHEMA_VERSION,
        "revision": revision,
        "dataset_order": configured,
        "train_datasets": selected_configs,
    }
    computed_fingerprint = hashlib.sha256(_canonical_json(fingerprint_payload).encode("utf-8")).hexdigest()
    fingerprint_override = data.get("train_asset_cache_fingerprint")
    if fingerprint_override:
        fingerprint = str(fingerprint_override)
        if _FINGERPRINT_PATTERN.fullmatch(fingerprint) is None:
            raise TrainAssetCacheError(
                "data.train_asset_cache_fingerprint must be a lowercase 64-character SHA-256 namespace, "
                f"got {fingerprint!r}"
            )
    else:
        fingerprint = computed_fingerprint
    dataset_ids = tuple(_safe_dataset_id(index, str(name)) for index, name in enumerate(configured))
    return TrainAssetCacheSpec(
        root=Path(root_value).expanduser().resolve(),
        fingerprint=fingerprint,
        revision=revision,
        dataset_names=tuple(str(name) for name in configured),
        dataset_ids=dataset_ids,
    )


class _FileLock(AbstractContextManager):
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: BinaryIO | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+b")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
        return False


class TrainAssetDatasetReader:
    """Lazy readonly blacklist and scene index; RGB/depth stay at their source."""

    def __init__(self, directory: Path, manifest: Mapping[str, Any]) -> None:
        self.directory = directory
        self.manifest = dict(manifest)
        self.name = str(self.manifest["name"])
        self.backend = str(self.manifest["backend"])
        if self.backend != "wai_raw_index":
            raise TrainAssetCacheError(f"Unsupported training index backend {self.backend!r}")
        self.index_path = directory / str(self.manifest.get("index", "index.sqlite3"))
        self._connection = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        return state

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def read_bytes(self, source_path: str | os.PathLike[str]) -> bytes:
        raise TrainAssetCacheError("Raw-index preflight does not cache asset bytes; read the canonical source directly")

    def _db(self) -> sqlite3.Connection:
        if self._connection is None:
            if not self.index_path.is_file():
                raise TrainAssetCacheError(f"Training cache index is missing for {self.name}: {self.index_path}")
            uri = f"file:{self.index_path}?mode=ro&immutable=1"
            self._connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._connection.row_factory = sqlite3.Row
        return self._connection

    def sequence_records(self) -> list[dict[str, Any]]:
        rows = (
            self._db()
            .execute("SELECT sequence_index, sequence_key, sequence_root FROM sequences ORDER BY sequence_index")
            .fetchall()
        )
        return [dict(row) for row in rows]

    def invalid_frame_indices(self, scene_key: str) -> frozenset[int]:
        rows = (
            self._db()
            .execute(
                "SELECT frame_index FROM frames WHERE sequence_key = ? AND status != 'valid'",
                (str(scene_key),),
            )
            .fetchall()
        )
        return frozenset(int(row[0]) for row in rows)

    def invalid_frame_indices_by_scene(self) -> dict[str, frozenset[int]]:
        """Return the complete raw-index blacklist without per-scene SQL queries."""

        rows = (
            self._db()
            .execute(
                "SELECT sequence_key, frame_index FROM frames WHERE status != 'valid' ORDER BY sequence_key, frame_index"
            )
            .fetchall()
        )
        mutable: dict[str, set[int]] = {}
        for row in rows:
            mutable.setdefault(str(row[0]), set()).add(int(row[1]))
        return {key: frozenset(indices) for key, indices in mutable.items()}

    def invalid_scene_keys(self) -> frozenset[str]:
        rows = self._db().execute("SELECT sequence_key FROM sequences WHERE status != 'valid'").fetchall()
        return frozenset(str(row[0]) for row in rows)

    def verify(self, *, checksums: bool = False) -> None:
        blacklist_name = self.manifest.get("blacklist")
        if not blacklist_name:
            raise TrainAssetCacheError(f"Training cache blacklist is missing from manifest for {self.name!r}")
        blacklist_path = self.directory / str(blacklist_name)
        if not blacklist_path.is_file():
            raise TrainAssetCacheError(f"Training cache blacklist is missing for {self.name!r}: {blacklist_path}")
        if blacklist_path.stat().st_size != int(self.manifest.get("blacklist_size_bytes", -1)):
            raise TrainAssetCacheError(f"Training cache blacklist has the wrong size: {blacklist_path}")
        if sha256_file(blacklist_path) != self.manifest.get("blacklist_sha256"):
            raise TrainAssetCacheError(f"Training cache blacklist checksum mismatch: {blacklist_path}")
        try:
            with blacklist_path.open("r", encoding="utf-8") as handle:
                blacklist = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise TrainAssetCacheError(f"Training cache blacklist is unreadable: {blacklist_path}") from error
        if not isinstance(blacklist, list):
            raise TrainAssetCacheError(f"Training cache blacklist must contain a list: {blacklist_path}")

        if not self.index_path.is_file():
            raise TrainAssetCacheError(f"Training cache index is missing for {self.name}: {self.index_path}")
        result = self._db().execute("PRAGMA integrity_check").fetchone()
        if result is None or result[0] != "ok":
            raise TrainAssetCacheError(f"SQLite integrity check failed for {self.index_path}: {result}")


class TrainAssetCacheReader:
    """Validated readonly view of a completed partial training-asset cache."""

    def __init__(
        self,
        spec: TrainAssetCacheSpec,
        *,
        verify_files: bool = True,
    ) -> None:
        self.spec = spec
        self.manifest = self._read_manifest()
        self._validate_manifest()
        self._datasets: dict[str, TrainAssetDatasetReader] = {}
        if verify_files:
            self.verify(checksums=False)

    def _read_manifest(self) -> dict[str, Any]:
        if not self.spec.manifest_path.is_file():
            raise TrainAssetCacheError(
                f"Training asset cache manifest is missing: {self.spec.manifest_path}. "
                "Run dvlt.scripts.prewarm_training_assets inventory and finalize first."
            )
        try:
            with self.spec.manifest_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise TrainAssetCacheError(
                f"Failed to read training asset cache manifest: {self.spec.manifest_path}"
            ) from error
        if not isinstance(value, dict):
            raise TrainAssetCacheError(f"Training asset cache manifest must be an object: {self.spec.manifest_path}")
        return value

    def _validate_manifest(self) -> None:
        value = self.manifest
        if value.get("schema_version") != TRAIN_ASSET_CACHE_SCHEMA_VERSION:
            raise TrainAssetCacheError(
                f"Training asset cache schema mismatch: expected {TRAIN_ASSET_CACHE_SCHEMA_VERSION}, "
                f"got {value.get('schema_version')!r}"
            )
        if value.get("fingerprint") != self.spec.fingerprint:
            raise TrainAssetCacheError("Training asset cache fingerprint does not match the resolved train config")
        if value.get("revision") != self.spec.revision:
            raise TrainAssetCacheError(
                f"Training asset cache revision mismatch: expected {self.spec.revision!r}, "
                f"got {value.get('revision')!r}"
            )
        if not value.get("complete", False):
            raise TrainAssetCacheError(f"Training asset cache is incomplete: {self.spec.directory}")
        datasets = value.get("datasets")
        cached_order = tuple(value.get("dataset_order", tuple(datasets) if isinstance(datasets, dict) else ()))
        if not isinstance(datasets, dict) or cached_order != self.spec.dataset_names:
            raise TrainAssetCacheError(
                f"Training asset cache dataset order mismatch: expected {self.spec.dataset_names}, "
                f"got {cached_order if isinstance(datasets, dict) else datasets!r}"
            )
        incomplete = [name for name, entry in datasets.items() if not entry.get("complete", False)]
        if incomplete:
            raise TrainAssetCacheError(f"Training asset cache contains incomplete datasets: {incomplete}")

    @property
    def dataset_names(self) -> tuple[str, ...]:
        return self.spec.dataset_names

    def dataset(self, name: str) -> TrainAssetDatasetReader:
        if name not in self.spec.dataset_names:
            raise KeyError(f"Dataset {name!r} is not covered by this training asset cache")
        if name not in self._datasets:
            index = self.spec.dataset_names.index(name)
            entry = self.manifest["datasets"][name]
            self._datasets[name] = TrainAssetDatasetReader(
                self.spec.directory / "datasets" / self.spec.dataset_ids[index],
                entry,
            )
        return self._datasets[name]

    def verify(self, *, checksums: bool = False) -> None:
        for name in self.spec.dataset_names:
            self.dataset(name).verify(checksums=checksums)


def prepare_readonly_train_asset_cache(data_config: Any) -> TrainAssetCacheReader | None:
    """Preflight a readonly training cache before model or CUDA initialization."""
    if train_asset_cache_mode(data_config) == "off":
        return None
    data = _to_plain_config(data_config)
    root = data.get("train_asset_cache_root") or os.environ.get("DVLT_TRAIN_ASSET_CACHE_ROOT")
    spec = build_train_asset_cache_spec(data_config, cache_root=root)
    return TrainAssetCacheReader(spec, verify_files=True)


def initial_manifest(spec: TrainAssetCacheSpec) -> dict[str, Any]:
    """Return the stable top-level manifest skeleton used by preprocessing CLIs."""
    return {
        "schema_version": TRAIN_ASSET_CACHE_SCHEMA_VERSION,
        "fingerprint": spec.fingerprint,
        "revision": spec.revision,
        "complete": False,
        "dataset_order": list(spec.dataset_names),
        "datasets": OrderedDict(),
    }


def write_manifest(spec: TrainAssetCacheSpec, manifest: dict[str, Any]) -> None:
    _atomic_write_json(spec.manifest_path, manifest)


def cache_build_lock(spec: TrainAssetCacheSpec) -> AbstractContextManager:
    return _FileLock(spec.lock_path)
