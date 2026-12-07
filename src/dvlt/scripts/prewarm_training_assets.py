# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

"""Inventory training sources and finalize readonly WAI raw indexes."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import time
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from hydra.utils import instantiate
from PIL import Image
from tqdm.auto import tqdm

from dvlt.config.cli import cli
from dvlt.config.schema import register_configs
from dvlt.data.datasets.parser.dataverse import DataverseTrainDataset
from dvlt.data.datasets.parser.mapanything_wai import MapAnythingWAITrainDataset
from dvlt.data.sources.datasets.stream3r_cut3r import (
    _FrameInfo,
    _Stream3RCut3RBase,
)
from dvlt.data.train_asset_cache import (
    TrainAssetCacheError,
    TrainAssetCacheReader,
    build_train_asset_cache_spec,
    cache_build_lock,
    initial_manifest,
    sha256_file,
    write_manifest,
)


logger = logging.getLogger(__name__)

_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS sequences (
    sequence_index INTEGER PRIMARY KEY,
    sequence_key TEXT NOT NULL,
    sequence_root TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    frame_count INTEGER NOT NULL DEFAULT 0,
    valid_frame_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS frames (
    sequence_index INTEGER NOT NULL,
    sequence_key TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    rgb_path TEXT NOT NULL,
    depth_path TEXT NOT NULL,
    cam_path TEXT,
    sky_mask_path TEXT,
    outlier_mask_path TEXT,
    intrinsic BLOB,
    pose BLOB,
    metadata_json TEXT,
    status TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY(sequence_index, frame_index)
);
CREATE TABLE IF NOT EXISTS assets (
    source_path TEXT PRIMARY KEY,
    scene_key TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    modality TEXT NOT NULL,
    status TEXT NOT NULL,
    size_bytes INTEGER,
    mtime_ns INTEGER,
    sha256 TEXT,
    shard TEXT,
    byte_offset INTEGER,
    byte_length INTEGER,
    codec TEXT NOT NULL DEFAULT 'raw',
    suffix TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS metadata_files (
    name TEXT PRIMARY KEY,
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scannet_exact_records (
    sequence_index INTEGER NOT NULL,
    sequence_key TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    shard TEXT NOT NULL,
    byte_offset INTEGER NOT NULL,
    byte_length INTEGER NOT NULL,
    rgb_length INTEGER NOT NULL,
    depth_length INTEGER NOT NULL,
    height INTEGER NOT NULL,
    width INTEGER NOT NULL,
    rgb_sha256 TEXT NOT NULL,
    depth_sha256 TEXT NOT NULL,
    PRIMARY KEY(sequence_index, frame_index)
);
CREATE INDEX IF NOT EXISTS idx_frames_sequence_status ON frames(sequence_index, status);
CREATE INDEX IF NOT EXISTS idx_frames_key_status ON frames(sequence_key, status);
"""

_INVENTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    dataset TEXT NOT NULL,
    scene_key TEXT NOT NULL,
    source_path TEXT NOT NULL,
    modality TEXT NOT NULL,
    size_bytes INTEGER,
    mtime_ns INTEGER,
    format TEXT,
    shape_json TEXT,
    dtype_or_mode TEXT,
    sha256 TEXT,
    status TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY(dataset, source_path)
);
CREATE TABLE IF NOT EXISTS asset_frames (
    dataset TEXT NOT NULL,
    source_path TEXT NOT NULL,
    scene_key TEXT NOT NULL,
    frame_key TEXT NOT NULL,
    PRIMARY KEY(dataset, source_path, scene_key, frame_key)
);
CREATE INDEX IF NOT EXISTS idx_inventory_asset_frames_scene
ON asset_frames(dataset, scene_key, frame_key);
CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    scene_count INTEGER NOT NULL,
    asset_count INTEGER NOT NULL,
    total_bytes INTEGER NOT NULL,
    elapsed_seconds REAL NOT NULL,
    invalid_asset_count INTEGER NOT NULL DEFAULT 0,
    validation_level TEXT NOT NULL DEFAULT 'header'
);
"""


def _parse_dataset_names(config, value: str | None) -> list[str]:
    if value:
        names = [item.strip() for item in value.split(",") if item.strip()]
    else:
        names = list(config.data.train_asset_cache_datasets)
    if not names:
        names = list(config.data.train_datasets)
    unknown = [name for name in names if name not in config.data.train_datasets]
    if unknown:
        raise ValueError(f"Unknown training datasets: {unknown}")
    return names


def _asset_paths(frame: _FrameInfo) -> tuple[tuple[str, Path], ...]:
    values = [
        ("rgb", frame.rgb_path),
        ("depth", frame.depth_path),
        ("camera", frame.cam_path),
        ("sky_mask", frame.sky_mask_path),
        ("outlier_mask", frame.outlier_mask_path),
    ]
    return tuple((kind, path) for kind, path in values if path is not None)


def _ordered_parallel_map(function, items: Iterable[Any], workers: int) -> Iterator[Any]:
    if workers <= 1:
        for item in items:
            yield function(*item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="train-asset") as executor:
        pending: list[Future] = []
        iterator = iter(items)
        for _ in range(workers * 2):
            try:
                pending.append(executor.submit(function, *next(iterator)))
            except StopIteration:
                break
        while pending:
            future = pending.pop(0)
            yield future.result()
            try:
                pending.append(executor.submit(function, *next(iterator)))
            except StopIteration:
                pass


def _open_index(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(_INDEX_SCHEMA)
    return connection


def _inspect_asset_header(path: Path) -> tuple[str, str | None, str | None]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return "npy", json.dumps(list(array.shape)), str(array.dtype)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            shapes = {key: list(archive[key].shape) for key in archive.files}
            dtypes = {key: str(archive[key].dtype) for key in archive.files}
        return "npz", json.dumps(shapes, sort_keys=True), json.dumps(dtypes, sort_keys=True)
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        with Image.open(path) as image:
            return str(image.format or suffix.lstrip(".")).lower(), json.dumps(list(image.size[::-1])), image.mode
    return suffix.lstrip(".") or "unknown", None, None


def _decode_inventory_asset(path: Path) -> tuple[str, str | None, str | None]:
    """Fully decode structured assets while preserving their source representation."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.size:
            # Touch both ends so truncated payloads fail even before the checksum pass completes.
            array.reshape(-1)[0]
            array.reshape(-1)[-1]
        return "npy", json.dumps(list(array.shape)), str(array.dtype)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
            shapes = {key: list(value.shape) for key, value in arrays.items()}
            dtypes = {key: str(value.dtype) for key, value in arrays.items()}
        return "npz", json.dumps(shapes, sort_keys=True), json.dumps(dtypes, sort_keys=True)
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        with Image.open(path) as image:
            image.load()
            return str(image.format or suffix.lstrip(".")).lower(), json.dumps(list(image.size[::-1])), image.mode
    if suffix == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2  # noqa: PLC0415 - OpenEXR must be enabled before importing OpenCV.

        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if array is None or array.size == 0:
            raise ValueError(f"OpenCV could not decode EXR asset {path}")
        return "exr", json.dumps(list(array.shape)), str(array.dtype)
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)
        return "json", None, "json"
    if suffix in {".yaml", ".yml"}:
        import yaml  # noqa: PLC0415 - optional structured metadata validation.

        with path.open("r", encoding="utf-8") as handle:
            yaml.safe_load(handle)
        return suffix.lstrip("."), None, "yaml"
    if suffix in {".txt", ".csv"}:
        with path.open("r", encoding="utf-8", errors="strict") as handle:
            for _ in handle:
                pass
        return suffix.lstrip("."), None, "text"
    if suffix in {".h5", ".hdf5"}:
        import h5py  # noqa: PLC0415 - optional structured metadata validation.

        with h5py.File(path, "r") as handle:
            handle.visit(lambda _: None)
        return suffix.lstrip("."), None, "hdf5"
    # Checksumming still validates that every byte is readable for formats that
    # do not have a safe, dependency-light decoder in the training process.
    return suffix.lstrip(".") or "unknown", None, "bytes"


_SINGLE_READ_DECODE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".exr",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".csv",
}


def _decode_inventory_payload(path: Path, payload: bytes) -> tuple[str, str | None, str | None]:
    """Decode common assets from the same bytes used for their checksum."""
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        with Image.open(BytesIO(payload)) as image:
            image.load()
            return str(image.format or suffix.lstrip(".")).lower(), json.dumps(list(image.size[::-1])), image.mode
    if suffix == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2  # noqa: PLC0415 - OpenEXR must be enabled before importing OpenCV.

        array = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if array is None or array.size == 0:
            raise ValueError(f"OpenCV could not decode EXR asset {path}")
        return "exr", json.dumps(list(array.shape)), str(array.dtype)
    if suffix == ".json":
        json.loads(payload.decode("utf-8"))
        return "json", None, "json"
    if suffix in {".yaml", ".yml"}:
        import yaml  # noqa: PLC0415 - optional structured metadata validation.

        yaml.safe_load(payload.decode("utf-8"))
        return suffix.lstrip("."), None, "yaml"
    if suffix in {".txt", ".csv"}:
        payload.decode("utf-8", errors="strict")
        return suffix.lstrip("."), None, "text"
    raise ValueError(f"Single-read decoding is not implemented for {path}")


def _instantiate_train_wrapper(config, name: str):
    wrapper = instantiate(config.data.train_datasets[name])
    wrapper.set_image_params(config.data.image_size, config.data.patch_size)
    wrapper.set_name(name)
    return wrapper


def _inspect_inventory_asset(
    scene_key: str,
    modality: str,
    path_value: str,
    checksums: bool = False,
) -> tuple[
    str,
    str,
    str,
    int | None,
    int | None,
    str,
    str | None,
    str | None,
    str | None,
    str,
    str | None,
]:
    path = Path(path_value)
    try:
        stat = path.stat()
        size_bytes, mtime_ns = stat.st_size, stat.st_mtime_ns
    except OSError as exc:
        status = "missing"
        error = f"{type(exc).__name__}: {exc}"
        size_bytes, mtime_ns = None, None
        digest = None
        file_format, shape_json, dtype_or_mode = path.suffix.lower().lstrip("."), None, None
    else:
        try:
            if checksums:
                failures: list[str] = []
                for attempt in range(3):
                    try:
                        if path.suffix.lower() in _SINGLE_READ_DECODE_SUFFIXES:
                            payload = path.read_bytes()
                            file_format, shape_json, dtype_or_mode = _decode_inventory_payload(path, payload)
                            digest = hashlib.sha256(payload).hexdigest()
                        else:
                            file_format, shape_json, dtype_or_mode = _decode_inventory_asset(path)
                            digest = sha256_file(path)
                        break
                    except Exception as exc:  # noqa: BLE001 - transient source reads are retried.
                        failures.append(f"{type(exc).__name__}: {exc}")
                        if attempt < 2:
                            time.sleep(0.25 * (2**attempt))
                else:
                    raise TrainAssetCacheError(f"Asset failed full decode/checksum after 3 attempts: {failures[-1]}")
                status = "decode-valid"
            else:
                file_format, shape_json, dtype_or_mode = _inspect_asset_header(path)
                digest = None
                status = "header-valid"
            error = None
        except Exception as exc:  # noqa: BLE001 - full decode follows during build.
            status = "decode-invalid" if checksums else "header-invalid"
            error = f"{type(exc).__name__}: {exc}"
            digest = None
            file_format, shape_json, dtype_or_mode = path.suffix.lower().lstrip("."), None, None
    return (
        scene_key,
        modality,
        path_value,
        size_bytes,
        mtime_ns,
        file_format,
        shape_json,
        dtype_or_mode,
        digest,
        status,
        error,
    )


def _pending_inventory_records(
    connection: sqlite3.Connection,
    dataset_name: str,
    records: Iterable[tuple[str, str | None, str, str]],
    *,
    checksums: bool,
) -> Iterator[tuple[str, str, str, bool]]:
    """Skip source assets whose previously inspected bytes are unchanged."""
    for scene_key, frame_key, modality, path_value in records:
        connection.execute(
            "INSERT OR IGNORE INTO asset_frames(dataset, source_path, scene_key, frame_key) VALUES (?, ?, ?, ?)",
            (dataset_name, path_value, scene_key, frame_key or ""),
        )
        existing = connection.execute(
            "SELECT size_bytes, mtime_ns, status, sha256 FROM assets WHERE dataset = ? AND source_path = ?",
            (dataset_name, path_value),
        ).fetchone()
        if existing is not None:
            try:
                stat = Path(path_value).stat()
            except OSError:
                stat = None
            if (
                stat is not None
                and existing[0] is not None
                and existing[1] is not None
                and int(existing[0]) == stat.st_size
                and int(existing[1]) == stat.st_mtime_ns
                and (not checksums or (existing[2] == "decode-valid" and existing[3] is not None))
            ):
                continue
        yield scene_key, modality, path_value, checksums


def _wai_scene_asset_records(
    wrapper: MapAnythingWAITrainDataset,
    *,
    start_scene_index: int = 0,
    scene_shard_index: int = 0,
    scene_shard_count: int = 1,
) -> Iterator[tuple[str, str | None, str, str]]:
    root = Path(wrapper.wai_dataset.ROOT).expanduser().resolve()
    for scene_index, scene_value in enumerate(wrapper.wai_dataset.scenes):
        if scene_index < start_scene_index or scene_index % scene_shard_count != scene_shard_index:
            continue
        scene_key = str(scene_value)
        scene_root = root / scene_key
        frame_paths: dict[str, str] = {}
        frame_stems: dict[str, str] = {}
        scene_meta_path = scene_root / "scene_meta.json"
        try:
            with scene_meta_path.open("r", encoding="utf-8") as handle:
                scene_meta = json.load(handle)
            for frame_index, frame in enumerate(scene_meta.get("frames", [])):
                frame_key = str(frame_index)
                frame_name = frame.get("frame_name")
                if isinstance(frame_name, str):
                    frame_stems[frame_name] = frame_key
                for value in frame.values():
                    if not isinstance(value, str):
                        continue
                    candidate = Path(value)
                    if candidate.is_absolute():
                        try:
                            candidate = candidate.relative_to(scene_root)
                        except ValueError:
                            continue
                    frame_paths[candidate.as_posix()] = frame_key
        except (OSError, json.JSONDecodeError, TypeError):
            # The scene metadata itself is yielded below and will become a
            # scene-level blacklist entry during the decode pass.
            pass

        for path in scene_root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(scene_root).as_posix()
            frame_key = frame_paths.get(relative, frame_stems.get(path.stem))
            modality = path.parent.name if path.parent != scene_root else "scene"
            yield scene_key, frame_key, modality, str(path.resolve())


def _prepare_incomplete_wai_inventory_resume(
    connection: sqlite3.Connection,
    dataset_name: str,
    scene_values: Sequence[Any],
) -> int | None:
    """Resume an interrupted ordered WAI scan at its last partially committed scene."""
    if connection.execute("SELECT 1 FROM datasets WHERE name = ?", (dataset_name,)).fetchone() is not None:
        return None

    existing_scene_keys = {
        str(row[0])
        for row in connection.execute(
            "SELECT DISTINCT scene_key FROM assets WHERE dataset = ?",
            (dataset_name,),
        )
    }
    if not existing_scene_keys:
        return None

    scene_indices = {str(scene_value): index for index, scene_value in enumerate(scene_values)}
    unknown_scene_keys = existing_scene_keys.difference(scene_indices)
    if unknown_scene_keys:
        logger.warning(
            "Cannot fast-resume %s inventory because %d recorded scenes are absent from the current source; "
            "falling back to per-asset verification",
            dataset_name,
            len(unknown_scene_keys),
        )
        return None

    resume_scene_index = max(scene_indices[scene_key] for scene_key in existing_scene_keys)
    resume_scene_key = str(scene_values[resume_scene_index])
    removed_assets = connection.execute(
        "SELECT COUNT(*) FROM assets WHERE dataset = ? AND scene_key = ?",
        (dataset_name, resume_scene_key),
    ).fetchone()[0]
    connection.execute(
        "DELETE FROM asset_frames WHERE dataset = ? AND scene_key = ?",
        (dataset_name, resume_scene_key),
    )
    connection.execute(
        "DELETE FROM assets WHERE dataset = ? AND scene_key = ?",
        (dataset_name, resume_scene_key),
    )
    connection.commit()
    logger.info(
        "Fast-resuming interrupted %s inventory at scene %s (index %d/%d): preserved %d completed scenes "
        "and will replay %d committed assets from the tail scene",
        dataset_name,
        resume_scene_key,
        resume_scene_index,
        len(scene_values),
        len(existing_scene_keys) - 1,
        removed_assets,
    )
    return resume_scene_index


def _write_inventory_reports(connection: sqlite3.Connection, output: Path) -> tuple[Path, Path]:
    invalid_statuses = ("header-valid", "decode-valid")
    rows = connection.execute(
        """
        SELECT a.dataset, af.scene_key, af.frame_key, a.modality, a.source_path, a.status, a.error
        FROM assets AS a
        LEFT JOIN asset_frames AS af
          ON af.dataset = a.dataset AND af.source_path = a.source_path
        WHERE a.status NOT IN (?, ?)
        ORDER BY a.dataset, af.scene_key, af.frame_key, a.source_path
        """,
        invalid_statuses,
    ).fetchall()
    blacklist = [
        {
            "dataset": str(row[0]),
            "scene": None if row[1] is None else str(row[1]),
            "frame_key": None if not row[2] else str(row[2]),
            "modality": str(row[3]),
            "source_path": str(row[4]),
            "status": str(row[5]),
            "error": None if row[6] is None else str(row[6]),
        }
        for row in rows
    ]
    summary = {
        "inventory": output.name,
        "generated_at_unix": time.time(),
        "datasets": [
            {
                "name": str(row[0]),
                "kind": str(row[1]),
                "scene_count": int(row[2]),
                "asset_count": int(row[3]),
                "total_bytes": int(row[4]),
                "elapsed_seconds": float(row[5]),
                "invalid_asset_count": int(row[6]),
                "validation_level": str(row[7]),
            }
            for row in connection.execute(
                """
                SELECT name, kind, scene_count, asset_count, total_bytes, elapsed_seconds,
                       invalid_asset_count, validation_level
                FROM datasets ORDER BY name
                """
            )
        ],
        "invalid_assets": len(blacklist),
    }

    blacklist_path = output.with_suffix(".blacklist.json")
    summary_path = output.with_suffix(".summary.json")
    for destination, payload in ((blacklist_path, blacklist), (summary_path, summary)):
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return blacklist_path, summary_path


def _inventory(
    config,
    names: list[str],
    output: Path,
    *,
    workers: int,
    checksums: bool = False,
    scene_start_index: int = 0,
    scene_shard_index: int = 0,
    scene_shard_count: int = 1,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(output)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.executescript(_INVENTORY_SCHEMA)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(assets)")}
    for name in ("format", "shape_json", "dtype_or_mode", "sha256"):
        if name not in columns:
            connection.execute(f"ALTER TABLE assets ADD COLUMN {name} TEXT")
    dataset_columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)")}
    if "invalid_asset_count" not in dataset_columns:
        connection.execute("ALTER TABLE datasets ADD COLUMN invalid_asset_count INTEGER NOT NULL DEFAULT 0")
    if "validation_level" not in dataset_columns:
        connection.execute("ALTER TABLE datasets ADD COLUMN validation_level TEXT NOT NULL DEFAULT 'header'")
    for name in names:
        start = time.perf_counter()
        wrapper = _instantiate_train_wrapper(config, name)
        kind = type(wrapper).__name__
        rebuild_asset_frames = True
        if isinstance(wrapper, DataverseTrainDataset) and isinstance(wrapper.ds, _Stream3RCut3RBase):
            source = wrapper.ds
            scene_count = source.num_videos()

            def records(source=source):
                for sequence_index, sequence in enumerate(source.sequences):
                    if sequence_index < scene_start_index or sequence_index % scene_shard_count != scene_shard_index:
                        continue
                    for frame_index, frame in enumerate(source._sequence_frames(sequence_index)):  # noqa: SLF001
                        for modality, path in _asset_paths(frame):
                            yield sequence.key, str(frame_index), modality, str(path.resolve())

        elif isinstance(wrapper, MapAnythingWAITrainDataset):
            scene_count = len(wrapper.wai_dataset)
            resume_scene_index = _prepare_incomplete_wai_inventory_resume(
                connection,
                name,
                wrapper.wai_dataset.scenes,
            )
            rebuild_asset_frames = resume_scene_index is None
            effective_start_scene_index = max(
                scene_start_index,
                resume_scene_index if resume_scene_index is not None else 0,
            )

            def records(wrapper=wrapper, effective_start_scene_index=effective_start_scene_index):
                yield from _wai_scene_asset_records(
                    wrapper,
                    start_scene_index=effective_start_scene_index,
                    scene_shard_index=scene_shard_index,
                    scene_shard_count=scene_shard_count,
                )

        else:
            raise TrainAssetCacheError(f"Unsupported training dataset wrapper for inventory: {name} ({kind})")

        if rebuild_asset_frames:
            connection.execute("DELETE FROM asset_frames WHERE dataset = ?", (name,))
        processed_count = 0
        pending = _pending_inventory_records(connection, name, records(), checksums=checksums)
        inspected = _ordered_parallel_map(_inspect_inventory_asset, pending, workers)
        for (
            scene_key,
            modality,
            path_value,
            size_bytes,
            mtime_ns,
            file_format,
            shape_json,
            dtype_or_mode,
            digest,
            status,
            error,
        ) in tqdm(inspected, desc=f"inventory:{name}", unit="asset"):
            processed_count += 1
            connection.execute(
                """
                INSERT OR REPLACE INTO assets(
                    dataset, scene_key, source_path, modality, size_bytes, mtime_ns,
                    format, shape_json, dtype_or_mode, sha256, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    scene_key,
                    path_value,
                    modality,
                    size_bytes,
                    mtime_ns,
                    file_format,
                    shape_json,
                    dtype_or_mode,
                    digest,
                    status,
                    error,
                ),
            )
            if processed_count % 10000 == 0:
                connection.commit()
        asset_count, total_bytes = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM assets WHERE dataset = ?",
            (name,),
        ).fetchone()
        invalid_asset_count = connection.execute(
            "SELECT COUNT(*) FROM assets WHERE dataset = ? AND status NOT IN ('header-valid', 'decode-valid')",
            (name,),
        ).fetchone()[0]
        connection.execute(
            """
            INSERT OR REPLACE INTO datasets(
                name, kind, scene_count, asset_count, total_bytes, elapsed_seconds,
                invalid_asset_count, validation_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                kind,
                scene_count,
                asset_count,
                total_bytes,
                time.perf_counter() - start,
                invalid_asset_count,
                "decode+sha256" if checksums else "header",
            ),
        )
        connection.commit()
        blacklist_path, summary_path = _write_inventory_reports(connection, output)
        logger.info(
            "Inventory %s complete: assets=%d invalid=%d blacklist=%s summary=%s",
            name,
            asset_count,
            invalid_asset_count,
            blacklist_path,
            summary_path,
        )
    _write_inventory_reports(connection, output)
    connection.close()


def _inventory_databases(roots: Sequence[Path]) -> list[Path]:
    databases: set[Path] = set()
    for root in roots:
        resolved = root.expanduser().resolve()
        if resolved.is_file():
            databases.add(resolved)
        elif resolved.is_dir():
            databases.update(path.resolve() for path in resolved.rglob("*.sqlite3"))
        else:
            raise TrainAssetCacheError(f"Inventory root does not exist: {resolved}")
    if not databases:
        raise TrainAssetCacheError(f"No SQLite inventory databases found under {list(roots)!r}")
    return sorted(databases)


def _database_contains_inventory_dataset(connection: sqlite3.Connection, dataset_name: str) -> bool:
    tables = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"assets", "asset_frames"}.issubset(tables):
        return False
    return connection.execute("SELECT 1 FROM assets WHERE dataset = ? LIMIT 1", (dataset_name,)).fetchone() is not None


def _inventory_blacklist_rows(
    connection: sqlite3.Connection,
    database: Path,
    dataset_name: str,
) -> Iterator[dict[str, Any]]:
    report = database.with_suffix(".blacklist.json")
    if report.is_file():
        with report.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, list):
            raise TrainAssetCacheError(f"Inventory blacklist must contain a list: {report}")
        yield from (value for value in values if value.get("dataset") == dataset_name)
        return

    rows = connection.execute(
        """
        SELECT a.scene_key, af.frame_key, a.modality, a.status, a.error
        FROM assets AS a
        LEFT JOIN asset_frames AS af
          ON af.dataset = a.dataset AND af.source_path = a.source_path
        WHERE a.dataset = ? AND a.status NOT IN ('header-valid', 'decode-valid')
        ORDER BY a.scene_key, af.frame_key, a.source_path
        """,
        (dataset_name,),
    )
    for scene_key, frame_key, modality, status, error in rows:
        yield {
            "dataset": dataset_name,
            "scene": str(scene_key),
            "frame_key": None if not frame_key else str(frame_key),
            "modality": str(modality),
            "status": str(status),
            "error": None if error is None else str(error),
        }


def _inventory_summary_dataset(database: Path, dataset_name: str) -> dict[str, Any] | None:
    report = database.with_suffix(".summary.json")
    if not report.is_file():
        return None
    with report.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise TrainAssetCacheError(f"Inventory summary must contain an object: {report}")
    for dataset in summary.get("datasets", []):
        if dataset.get("name") == dataset_name:
            return dict(dataset)
    return None


def _write_raw_index_dataset(
    dataset_name: str,
    expected_scenes: Sequence[str],
    databases: Sequence[Path],
    dataset_directory: Path,
) -> dict[str, Any]:
    scanned_scenes: set[str] = set()
    invalid_scenes: dict[str, list[str]] = {}
    invalid_frames: dict[tuple[str, int], list[str]] = {}
    matching_databases: list[Path] = []

    for database in databases:
        uri = f"file:{database}?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True) as connection:
            if not _database_contains_inventory_dataset(connection, dataset_name):
                continue
            matching_databases.append(database)

    if not matching_databases:
        raise TrainAssetCacheError(f"No inventory database contains dataset {dataset_name!r}")

    expected = {str(scene) for scene in expected_scenes}
    complete_summary = (
        _inventory_summary_dataset(matching_databases[0], dataset_name) if len(matching_databases) == 1 else None
    )
    if complete_summary is not None and int(complete_summary.get("scene_count", -1)) == len(expected):
        # A single completed inventory was produced by iterating the exact resolved
        # WAI scene list. Avoid rescanning its potentially multi-million-row frame index.
        scanned_scenes.update(expected)
    else:
        for database in matching_databases:
            uri = f"file:{database}?mode=ro&immutable=1"
            with sqlite3.connect(uri, uri=True) as connection:
                scanned_scenes.update(
                    str(row[0])
                    for row in connection.execute(
                        "SELECT DISTINCT scene_key FROM asset_frames WHERE dataset = ?", (dataset_name,)
                    )
                )

    for database in matching_databases:
        uri = f"file:{database}?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True) as connection:
            for row in _inventory_blacklist_rows(connection, database, dataset_name):
                scene = str(row["scene"])
                message = f"{row.get('modality', 'unknown')}: {row.get('error') or row.get('status', 'invalid')}"
                frame_key = row.get("frame_key")
                try:
                    frame_index = int(frame_key) if frame_key not in (None, "") else None
                except (TypeError, ValueError):
                    frame_index = None
                if frame_index is None:
                    invalid_scenes.setdefault(scene, []).append(message)
                else:
                    invalid_frames.setdefault((scene, frame_index), []).append(message)

    missing = sorted(expected - scanned_scenes)
    unexpected = sorted(scanned_scenes - expected)
    if missing or unexpected:
        raise TrainAssetCacheError(
            f"Inventory scene coverage mismatch for {dataset_name!r}: missing={len(missing)}, "
            f"unexpected={len(unexpected)}, examples={missing[:3] + unexpected[:3]}"
        )

    building = dataset_directory.with_name(f".{dataset_directory.name}.building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)
    connection = _open_index(building / "index.sqlite3")
    scene_indices = {scene: index for index, scene in enumerate(sorted(expected))}
    for scene, sequence_index in scene_indices.items():
        errors = invalid_scenes.get(scene, [])
        connection.execute(
            """
            INSERT INTO sequences(sequence_index, sequence_key, sequence_root, status, frame_count, valid_frame_count)
            VALUES (?, ?, '', ?, 0, 0)
            """,
            (sequence_index, scene, "invalid" if errors else "valid"),
        )
    for (scene, frame_index), errors in sorted(invalid_frames.items()):
        connection.execute(
            """
            INSERT INTO frames(
                sequence_index, sequence_key, frame_index, rgb_path, depth_path, status, error
            ) VALUES (?, ?, ?, '', '', 'invalid', ?)
            """,
            (scene_indices[scene], scene, frame_index, "; ".join(sorted(set(errors)))),
        )
    connection.commit()
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.close()

    blacklist = [{"scene": scene, "frame_index": None, "error_type": "scene_asset"} for scene in sorted(invalid_scenes)]
    blacklist.extend(
        {"scene": scene, "frame_index": frame_index, "error_type": "frame_asset"}
        for scene, frame_index in sorted(invalid_frames)
    )
    blacklist_path = building / "blacklist.json"
    with blacklist_path.open("w", encoding="utf-8") as handle:
        json.dump(blacklist, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())

    entry = {
        "name": dataset_name,
        "backend": "wai_raw_index",
        "complete": True,
        "index": "index.sqlite3",
        "pilot": False,
        "scene_count": len(expected),
        "invalid_scenes": len(invalid_scenes),
        "invalid_frames": len(invalid_frames),
        "inventory_database_count": len(matching_databases),
        "stored_bytes": (building / "index.sqlite3").stat().st_size + blacklist_path.stat().st_size,
        "blacklist": blacklist_path.name,
        "blacklist_size_bytes": blacklist_path.stat().st_size,
        "blacklist_sha256": sha256_file(blacklist_path),
    }
    with (building / "dataset_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(entry, handle, indent=2, sort_keys=True)
    shutil.rmtree(dataset_directory, ignore_errors=True)
    os.replace(building, dataset_directory)
    return entry


def _finalize_raw_indexes(
    config,
    names: list[str],
    cache_root: Path,
    inventory_roots: Sequence[Path],
    *,
    force: bool,
) -> Path:
    databases = _inventory_databases(inventory_roots)
    spec = build_train_asset_cache_spec(config.data, cache_root=cache_root, dataset_names=names)
    with cache_build_lock(spec):
        if force:
            shutil.rmtree(spec.directory, ignore_errors=True)
        if spec.manifest_path.is_file():
            return TrainAssetCacheReader(spec, verify_files=True).spec.directory
        spec.directory.mkdir(parents=True, exist_ok=True)
        manifest = initial_manifest(spec)
        manifest["cache_kind"] = "raw_index"
        write_manifest(spec, manifest)
        for name in names:
            wrapper = _instantiate_train_wrapper(config, name)
            if not isinstance(wrapper, MapAnythingWAITrainDataset):
                raise TrainAssetCacheError(
                    f"Raw-index v1 supports MapAnything WAI datasets only, got {type(wrapper).__name__} for {name!r}"
                )
            expected_scenes = [str(scene) for scene in wrapper.wai_dataset.scenes]
            entry = _write_raw_index_dataset(
                name,
                expected_scenes,
                databases,
                spec.dataset_directory(name),
            )
            manifest["datasets"][name] = entry
            write_manifest(spec, manifest)
        manifest["complete"] = True
        write_manifest(spec, manifest)
    TrainAssetCacheReader(spec, verify_files=True)
    return spec.directory


register_configs()


@cli(
    config_path="../config/experiments",
    config_name="loopvim-final-recipe-stage1",
    version_base=None,
    extra_args=[
        ("command", {"choices": ["inventory", "finalize", "verify"]}),
        ("--cache-root", {"type": str, "default": None}),
        ("--work-root", {"type": str, "default": None}),
        ("--inventory-roots", {"type": str, "default": None}),
        ("--datasets", {"type": str, "default": None}),
        ("--num-workers", {"type": int, "default": 8}),
        ("--force", {"action": "store_true", "default": False}),
        ("--checksums", {"action": "store_true", "default": False}),
        ("--scene-start-index", {"type": int, "default": 0}),
        ("--scene-shard-index", {"type": int, "default": 0}),
        ("--scene-shard-count", {"type": int, "default": 1}),
    ],
)
def main(
    config,
    command,
    cache_root,
    work_root,
    inventory_roots,
    datasets,
    num_workers,
    force,
    checksums,
    scene_start_index,
    scene_shard_index,
    scene_shard_count,
):
    """Inventory source data or build/verify a metadata-only WAI raw index on CPU."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if num_workers < 0 or scene_start_index < 0:
        raise ValueError("Worker count and scene start index must be non-negative")
    if scene_shard_count < 1 or not 0 <= scene_shard_index < scene_shard_count:
        raise ValueError("Invalid scene shard index/count")
    names = _parse_dataset_names(config, datasets)
    work = Path(work_root or os.environ.get("DVLT_TRAIN_PREPROCESS_ROOT", "outputs/preprocess")).expanduser().resolve()
    root = Path(cache_root or config.data.train_asset_cache_root).expanduser().resolve()
    if command == "inventory":
        spec = build_train_asset_cache_spec(config.data, cache_root=work / "inventory", dataset_names=names)
        path = work / "inventory" / f"inventory-{spec.fingerprint}.sqlite3"
        if force:
            path.unlink(missing_ok=True)
            Path(f"{path}-wal").unlink(missing_ok=True)
            Path(f"{path}-shm").unlink(missing_ok=True)
        _inventory(
            config,
            names,
            path,
            workers=num_workers,
            checksums=checksums,
            scene_start_index=scene_start_index,
            scene_shard_index=scene_shard_index,
            scene_shard_count=scene_shard_count,
        )
        logger.info("Inventory ready: %s", path)
    elif command == "finalize":
        if not inventory_roots:
            raise ValueError("finalize requires --inventory-roots")
        roots = [Path(value.strip()) for value in inventory_roots.split(",") if value.strip()]
        directory = _finalize_raw_indexes(config, names, root, roots, force=force)
        logger.info("Raw index ready: %s", directory)
    else:
        spec = build_train_asset_cache_spec(config.data, cache_root=root, dataset_names=names)
        reader = TrainAssetCacheReader(spec, verify_files=True)
        reader.verify(checksums=checksums)
        logger.info("Raw index verified: %s", spec.directory)


if __name__ == "__main__":
    main()
