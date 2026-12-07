# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

"""Versioned source-sequence orientation manifests for opt-in training."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


SOURCE_ORIENTATION_MANIFEST_VERSION = 2
LANDSCAPE = "landscape"
PORTRAIT = "portrait"
SQUARE = "square"
MIXED = "mixed"
_VALID_ORIENTATIONS = {LANDSCAPE, PORTRAIT, SQUARE, MIXED}


class SourceOrientationManifestError(ValueError):
    """Raised when a source-orientation manifest is missing, stale, or invalid."""


@dataclass(frozen=True)
class LoadedSourceOrientationManifest:
    """Validated orientation lookup aligned with the currently configured datasets."""

    path: Path
    fingerprint: str
    raw_orientations: dict[str, tuple[str, ...]]
    sampling_orientations: dict[str, tuple[str, ...]]
    counts: dict[str, dict[str, int]]
    sampling_counts: dict[str, dict[str, int]]
    mixed_sampling_counts: dict[str, dict[str, int]]


@dataclass(frozen=True)
class SequenceOrientationClassification:
    """Raw sequence statistics plus the binary direction used for sampling."""

    raw_orientation: str
    sampling_orientation: str
    first_height: int
    first_width: int
    frame_count: int
    landscape_frame_count: int
    portrait_frame_count: int


def classify_image_sizes(sizes: Iterable[tuple[int, int]]) -> tuple[str, int, int, int]:
    """Classify a sequence from visual ``(height, width)`` frame sizes.

    Square frames are neutral when non-square frames are present. A sequence is
    mixed only when it contains both landscape and portrait non-square frames.
    """

    classification = classify_image_sizes_for_sampling(sizes)
    return (
        classification.raw_orientation,
        classification.first_height,
        classification.first_width,
        classification.frame_count,
    )


def classify_image_sizes_for_sampling(sizes: Iterable[tuple[int, int]]) -> SequenceOrientationClassification:
    """Classify and resolve one sequence to a landscape/portrait sampling bucket.

    Square frames do not vote when a sequence has non-square frames. Mixed
    sequences use the majority non-square direction; an exact tie uses the
    first non-square frame. All-square sequences retain their raw ``square``
    label and enter the landscape bucket.
    """

    landscape_frame_count = 0
    portrait_frame_count = 0
    first_non_square_orientation: str | None = None
    first_height = 0
    first_width = 0
    frame_count = 0
    for height, width in sizes:
        height = int(height)
        width = int(width)
        if height <= 0 or width <= 0:
            raise SourceOrientationManifestError(f"Image dimensions must be positive, got {(height, width)}")
        if frame_count == 0:
            first_height, first_width = height, width
        frame_count += 1
        if height > width:
            portrait_frame_count += 1
            if first_non_square_orientation is None:
                first_non_square_orientation = PORTRAIT
        elif width > height:
            landscape_frame_count += 1
            if first_non_square_orientation is None:
                first_non_square_orientation = LANDSCAPE

    if frame_count == 0:
        raise SourceOrientationManifestError("Sequence has no readable image dimensions")
    if landscape_frame_count and portrait_frame_count:
        raw_orientation = MIXED
    elif portrait_frame_count:
        raw_orientation = PORTRAIT
    elif landscape_frame_count:
        raw_orientation = LANDSCAPE
    else:
        raw_orientation = SQUARE

    if portrait_frame_count > landscape_frame_count:
        sampling_orientation = PORTRAIT
    elif landscape_frame_count > portrait_frame_count:
        sampling_orientation = LANDSCAPE
    elif first_non_square_orientation is not None:
        sampling_orientation = first_non_square_orientation
    else:
        sampling_orientation = LANDSCAPE

    return SequenceOrientationClassification(
        raw_orientation=raw_orientation,
        sampling_orientation=sampling_orientation,
        first_height=first_height,
        first_width=first_width,
        frame_count=frame_count,
        landscape_frame_count=landscape_frame_count,
        portrait_frame_count=portrait_frame_count,
    )


def _sequence_key(dataset, sequence_index: int) -> str:
    getter = getattr(dataset, "get_sequence_key", None)
    if getter is None:
        raise SourceOrientationManifestError(
            f"Training dataset {type(dataset).__name__} does not expose get_sequence_key()"
        )
    key = str(getter(sequence_index))
    if not key:
        raise SourceOrientationManifestError(
            f"Training dataset {type(dataset).__name__} returned an empty key for sequence {sequence_index}"
        )
    return key


def _dataset_signature(datasets: Mapping[str, object], cache_revision: str) -> tuple[str, dict[str, list[str]]]:
    keys_by_dataset: dict[str, list[str]] = {}
    payload: dict[str, object] = {
        "schema_version": SOURCE_ORIENTATION_MANIFEST_VERSION,
        "cache_revision": str(cache_revision),
        "datasets": [],
    }
    dataset_entries: list[dict[str, object]] = []
    for name, dataset in datasets.items():
        keys = [_sequence_key(dataset, index) for index in range(len(dataset))]
        keys_by_dataset[name] = keys
        dataset_entries.append({"name": name, "length": len(keys), "keys": keys})
    payload["datasets"] = dataset_entries
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), keys_by_dataset


def _connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=60)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
    connection.row_factory = sqlite3.Row
    return connection


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS manifest_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sequence_orientation (
            dataset_name TEXT NOT NULL,
            sequence_index INTEGER NOT NULL,
            sequence_key TEXT NOT NULL,
            orientation TEXT NOT NULL,
            sampling_orientation TEXT NOT NULL,
            first_height INTEGER NOT NULL,
            first_width INTEGER NOT NULL,
            frame_count INTEGER NOT NULL,
            PRIMARY KEY (dataset_name, sequence_index)
        );
        """
    )
    connection.commit()


def _meta(connection: sqlite3.Connection) -> dict[str, str]:
    return {str(row["key"]): str(row["value"]) for row in connection.execute("SELECT key, value FROM manifest_meta")}


def _set_meta(connection: sqlite3.Connection, **values: object) -> None:
    connection.executemany(
        "INSERT OR REPLACE INTO manifest_meta(key, value) VALUES (?, ?)",
        [(key, str(value)) for key, value in values.items()],
    )
    connection.commit()


def _manifest_fingerprint(connection: sqlite3.Connection, dataset_signature: str) -> str:
    digest = hashlib.sha256()
    digest.update(dataset_signature.encode("ascii"))
    for row in connection.execute(
        """
        SELECT dataset_name, sequence_index, sequence_key, orientation, sampling_orientation,
               first_height, first_width, frame_count
        FROM sequence_orientation
        ORDER BY dataset_name, sequence_index
        """
    ):
        digest.update(json.dumps(tuple(row), separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def _build_one(dataset_name: str, dataset, sequence_index: int, sequence_key: str) -> tuple[object, ...]:
    size_getter = getattr(dataset, "get_sequence_image_sizes", None)
    if size_getter is None:
        raise SourceOrientationManifestError(
            f"Training dataset {dataset_name!r} ({type(dataset).__name__}) does not expose "
            "get_sequence_image_sizes()"
        )
    try:
        classification = classify_image_sizes_for_sampling(size_getter(sequence_index))
    except Exception as exc:
        raise SourceOrientationManifestError(
            f"Failed to determine source orientation for {dataset_name}[{sequence_index}]={sequence_key!r}: {exc}"
        ) from exc
    return (
        dataset_name,
        sequence_index,
        sequence_key,
        classification.raw_orientation,
        classification.sampling_orientation,
        classification.first_height,
        classification.first_width,
        classification.frame_count,
    )


def build_source_orientation_manifest(
    datasets: Mapping[str, object],
    output_path: str | os.PathLike[str],
    *,
    cache_revision: str = "v1",
    repeat_factors: Mapping[str, float] | None = None,
    workers: int = 16,
    force: bool = False,
) -> LoadedSourceOrientationManifest:
    """Build or resume a source-orientation manifest for concrete train datasets."""

    path = Path(output_path).expanduser().resolve()
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    dataset_signature, keys_by_dataset = _dataset_signature(datasets, cache_revision)
    for dataset in datasets.values():
        prepare = getattr(dataset, "prepare_source_orientation_scan", None)
        if prepare is not None:
            prepare()

    if force and path.exists():
        path.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()

    connection = _connect(path)
    try:
        _create_schema(connection)
        metadata = _meta(connection)
        if metadata:
            if metadata.get("schema_version") != str(SOURCE_ORIENTATION_MANIFEST_VERSION):
                raise SourceOrientationManifestError(
                    f"Manifest schema mismatch at {path}; pass DVLT_SOURCE_ORIENTATION_FORCE_REBUILD=1"
                )
            if metadata.get("dataset_signature") != dataset_signature:
                raise SourceOrientationManifestError(
                    f"Manifest dataset signature is stale at {path}; pass DVLT_SOURCE_ORIENTATION_FORCE_REBUILD=1"
                )
        else:
            _set_meta(
                connection,
                schema_version=SOURCE_ORIENTATION_MANIFEST_VERSION,
                cache_revision=cache_revision,
                dataset_signature=dataset_signature,
                status="building",
            )

        completed = {
            (str(row["dataset_name"]), int(row["sequence_index"]))
            for row in connection.execute("SELECT dataset_name, sequence_index FROM sequence_orientation")
        }
        expected_rows = sum(len(keys) for keys in keys_by_dataset.values())
        missing_rows = expected_rows - len(completed)
        if missing_rows:
            task_iterator = (
                (name, dataset, index, key)
                for name, dataset in datasets.items()
                for index, key in enumerate(keys_by_dataset[name])
                if (name, index) not in completed
            )
            print(
                f"Building source-orientation manifest at {path}: "
                f"{len(completed):,}/{expected_rows:,} rows already complete, "
                f"{workers} workers"
            )
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="orientation") as executor:
                # Keep submission bounded. Creating one Future for every sequence can
                # otherwise consume minutes and substantial memory before the first
                # completed row reaches SQLite on large WAI mixtures.
                in_flight = set()
                for _ in range(min(missing_rows, workers * 4)):
                    in_flight.add(executor.submit(_build_one, *next(task_iterator)))
                pending_rows: list[tuple[object, ...]] = []
                processed_rows = 0
                while in_flight:
                    done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending_rows.append(future.result())
                        processed_rows += 1
                        try:
                            task = next(task_iterator)
                        except StopIteration:
                            pass
                        else:
                            in_flight.add(executor.submit(_build_one, *task))
                    if len(pending_rows) >= 256:
                        connection.executemany(
                            """
                            INSERT OR REPLACE INTO sequence_orientation(
                                dataset_name, sequence_index, sequence_key, orientation, sampling_orientation,
                                first_height, first_width, frame_count
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            pending_rows,
                        )
                        connection.commit()
                        pending_rows.clear()
                    if processed_rows % 5_000 < len(done) or processed_rows == missing_rows:
                        print(
                            f"Source-orientation manifest: "
                            f"{len(completed) + processed_rows:,}/{expected_rows:,} rows"
                        )
                if pending_rows:
                    connection.executemany(
                        """
                        INSERT OR REPLACE INTO sequence_orientation(
                            dataset_name, sequence_index, sequence_key, orientation, sampling_orientation,
                            first_height, first_width, frame_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        pending_rows,
                    )
                    connection.commit()

        actual_rows = int(connection.execute("SELECT COUNT(*) FROM sequence_orientation").fetchone()[0])
        if actual_rows != expected_rows:
            raise SourceOrientationManifestError(
                f"Manifest is incomplete at {path}: expected {expected_rows} rows, found {actual_rows}"
            )
        fingerprint = _manifest_fingerprint(connection, dataset_signature)
        _set_meta(connection, status="ready", fingerprint=fingerprint)
    finally:
        connection.close()

    loaded = load_source_orientation_manifest(datasets, path, cache_revision=cache_revision)
    _print_manifest_summary(loaded, repeat_factors=repeat_factors)
    return loaded


def load_source_orientation_manifest(
    datasets: Mapping[str, object],
    manifest_path: str | os.PathLike[str],
    *,
    cache_revision: str = "v1",
) -> LoadedSourceOrientationManifest:
    """Load a ready manifest and align it with the current dataset objects."""

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise SourceOrientationManifestError(
            f"Source-orientation manifest does not exist: {path}. Build it before launching match_source training."
        )
    dataset_signature, keys_by_dataset = _dataset_signature(datasets, cache_revision)
    connection = _connect(path, readonly=True)
    try:
        metadata = _meta(connection)
        if metadata.get("schema_version") != str(SOURCE_ORIENTATION_MANIFEST_VERSION):
            raise SourceOrientationManifestError(f"Unsupported source-orientation manifest schema at {path}")
        if metadata.get("status") != "ready":
            raise SourceOrientationManifestError(f"Source-orientation manifest is incomplete at {path}")
        if metadata.get("cache_revision") != str(cache_revision):
            raise SourceOrientationManifestError(
                f"Source-orientation manifest cache revision mismatch: "
                f"{metadata.get('cache_revision')!r} != {cache_revision!r}"
            )
        if metadata.get("dataset_signature") != dataset_signature:
            raise SourceOrientationManifestError(
                f"Source-orientation manifest does not match the configured datasets: {path}"
            )

        raw_orientations: dict[str, tuple[str, ...]] = {}
        sampling_orientations: dict[str, tuple[str, ...]] = {}
        counts: dict[str, dict[str, int]] = {}
        sampling_counts: dict[str, dict[str, int]] = {}
        mixed_sampling_counts: dict[str, dict[str, int]] = {}
        for name, keys in keys_by_dataset.items():
            rows = list(
                connection.execute(
                    """
                    SELECT sequence_index, sequence_key, orientation, sampling_orientation
                    FROM sequence_orientation
                    WHERE dataset_name = ?
                    ORDER BY sequence_index
                    """,
                    (name,),
                )
            )
            if len(rows) != len(keys):
                raise SourceOrientationManifestError(
                    f"Manifest dataset {name!r} has {len(rows)} rows, expected {len(keys)}"
                )
            raw_values: list[str] = []
            sampling_values: list[str] = []
            dataset_counts = {orientation: 0 for orientation in sorted(_VALID_ORIENTATIONS)}
            dataset_sampling_counts = {LANDSCAPE: 0, PORTRAIT: 0}
            dataset_mixed_sampling_counts = {LANDSCAPE: 0, PORTRAIT: 0}
            for expected_index, (expected_key, row) in enumerate(zip(keys, rows, strict=True)):
                if int(row["sequence_index"]) != expected_index or str(row["sequence_key"]) != expected_key:
                    raise SourceOrientationManifestError(
                        f"Manifest sequence mismatch for {name}[{expected_index}] at {path}"
                    )
                orientation = str(row["orientation"])
                if orientation not in _VALID_ORIENTATIONS:
                    raise SourceOrientationManifestError(
                        f"Manifest has invalid orientation {orientation!r} for {name}[{expected_index}]"
                    )
                sampling_orientation = str(row["sampling_orientation"])
                if sampling_orientation not in {LANDSCAPE, PORTRAIT}:
                    raise SourceOrientationManifestError(
                        f"Manifest has invalid sampling orientation {sampling_orientation!r} "
                        f"for {name}[{expected_index}]"
                    )
                raw_values.append(orientation)
                sampling_values.append(sampling_orientation)
                dataset_counts[orientation] += 1
                dataset_sampling_counts[sampling_orientation] += 1
                if orientation == MIXED:
                    dataset_mixed_sampling_counts[sampling_orientation] += 1
            raw_orientations[name] = tuple(raw_values)
            sampling_orientations[name] = tuple(sampling_values)
            counts[name] = dataset_counts
            sampling_counts[name] = dataset_sampling_counts
            mixed_sampling_counts[name] = dataset_mixed_sampling_counts
        fingerprint = metadata.get("fingerprint")
        if not fingerprint:
            raise SourceOrientationManifestError(f"Manifest is missing its fingerprint: {path}")
    finally:
        connection.close()
    return LoadedSourceOrientationManifest(
        path=path,
        fingerprint=fingerprint,
        raw_orientations=raw_orientations,
        sampling_orientations=sampling_orientations,
        counts=counts,
        sampling_counts=sampling_counts,
        mixed_sampling_counts=mixed_sampling_counts,
    )


def _print_manifest_summary(
    manifest: LoadedSourceOrientationManifest,
    *,
    repeat_factors: Mapping[str, float] | None,
) -> None:
    weighted_landscape = 0.0
    weighted_portrait = 0.0
    print(f"Source-orientation manifest ready: {manifest.path}")
    print(f"Fingerprint: {manifest.fingerprint}")
    for name, counts in manifest.counts.items():
        repeat = float(repeat_factors.get(name, 1.0)) if repeat_factors is not None else 1.0
        landscape = manifest.sampling_counts[name][LANDSCAPE]
        portrait = manifest.sampling_counts[name][PORTRAIT]
        mixed_landscape = manifest.mixed_sampling_counts[name][LANDSCAPE]
        mixed_portrait = manifest.mixed_sampling_counts[name][PORTRAIT]
        weighted_landscape += repeat * landscape
        weighted_portrait += repeat * portrait
        print(
            f"  {name}: landscape={counts[LANDSCAPE]}, portrait={counts[PORTRAIT]}, "
            f"square={counts[SQUARE]}, mixed={counts[MIXED]} "
            f"(resolved landscape={mixed_landscape}, portrait={mixed_portrait}), repeat={repeat:.6g}"
        )
    eligible = weighted_landscape + weighted_portrait
    portrait_share = weighted_portrait / eligible if eligible else 0.0
    print(f"Expected repeat-weighted portrait share (all sequences included): {portrait_share:.4%}")
