# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a sparse TartanAir v2/WB WAI covisibility graph cache.

The MapAnything WAI TAV2 reader samples connected view sets from a dense NxN
pairwise covisibility matrix. Large scenes such as Hospital have >1 GB matrices
and MapAnything's ``load_data(..., "mmap")`` path copies them into memory. This
script converts those matrices into a sparse directed graph that follows the
current WAI sampling semantics:

    ((C[i, j] + C[j, i]) / 2) / (C[i, i] + 1e-8) > covisibility_thres

Example:
    python -m dvlt.scripts.preprocess.tav2_wb_covisibility_graph_cache \
        --root /path/to/wai_data/tav2_wb \
        --output /path/to/cache/tav2_wb_covis_graph_v0_bidirectional_selfnorm_thres025.h5 \
        --threshold 0.25 \
        --block-rows 256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np

from dvlt.data.datasets.parser.wai_covisibility_graph import (
    DEFAULT_COVISIBILITY_THRESHOLD,
    DEFAULT_COVISIBILITY_VERSION,
    SceneGraphArrays,
    WAICovisibilityGraphCache,
    build_scene_graph_arrays,
    find_tav2_covisibility_matrix,
    iter_tav2_scene_roots,
    write_graph_cache,
)


try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - progress bars are optional
    tqdm = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_frames(scene_root: Path) -> list[str]:
    metadata = json.loads((scene_root / "scene_meta.json").read_text())
    frames = metadata.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Scene {scene_root.name!r} needs an ordered nonempty frames list")
    names = [frame.get("frame_name") for frame in frames]
    if not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"Scene {scene_root.name!r} has invalid or duplicate frame names")
    explicit = metadata.get("frame_names")
    if isinstance(explicit, dict) and (list(explicit) != names or list(explicit.values()) != list(range(len(names)))):
        raise ValueError(f"Scene {scene_root.name!r} has inconsistent frame order metadata")
    return names


def graph_receipt_path(output: Path) -> Path:
    return output.with_name(output.name + ".identity.json")


def _source_identity(scene_name: str, scene_root: Path, version: str) -> dict:
    matrix = find_tav2_covisibility_matrix(scene_root, covisibility_version=version)
    order_path = matrix.with_name(matrix.name + ".frames.json")
    if not order_path.is_file():
        raise ValueError(
            f"Dense matrix frame-order identity is missing for {scene_name!r}: {order_path}. "
            "Prepare covisibility metadata using the original source frame list; "
            "the current filtered frame list and matrix shape do not prove row order."
        )
    frame_names = _ordered_frames(scene_root)
    provenance = json.loads(order_path.read_text())
    if provenance.get("schema_version") != 1 or provenance.get("frame_names") != frame_names:
        raise ValueError(f"Dense matrix frame-order identity does not match scene metadata: {scene_name}")
    array = np.load(matrix, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(frame_names), len(frame_names))
    if array.shape != expected_shape or array.dtype.kind != "f":
        raise ValueError(
            f"Scene {scene_name!r} needs a floating-point covisibility matrix of shape {expected_shape}, "
            f"got {array.shape} {array.dtype}; explicit frame mapping is required, never prefix truncation."
        )
    del array
    matrix_sha = _sha256(matrix)
    if provenance.get("matrix_sha256") != matrix_sha:
        raise ValueError(f"Dense matrix checksum differs from its frame-order identity: {scene_name}")
    return {
        "scene": scene_name,
        "frame_count": len(frame_names),
        "frame_names_sha256": hashlib.sha256(json.dumps(frame_names, separators=(",", ":")).encode()).hexdigest(),
        "scene_meta_sha256": _sha256(scene_root / "scene_meta.json"),
        "matrix": matrix.relative_to(scene_root).as_posix(),
        "matrix_sha256": matrix_sha,
        "matrix_size": matrix.stat().st_size,
        "matrix_frame_identity_sha256": _sha256(order_path),
    }


def validate_cache_identity(
    *,
    root: Path,
    output: Path,
    scene_names: list[str] | None = None,
    threshold: float = DEFAULT_COVISIBILITY_THRESHOLD,
    covisibility_version: str = DEFAULT_COVISIBILITY_VERSION,
) -> dict:
    """Fully hash source matrices and the output before reusing a graph cache."""
    root, output = Path(root), Path(output)
    receipt_path = graph_receipt_path(output)
    if not output.is_file() or not receipt_path.is_file():
        raise ValueError(
            f"Graph cache or identity receipt missing: {output}. Legacy graphs without a receipt are not reused. "
            "Use a new cache path, or explicitly use prepare_data --stage graph --rebuild-graph "
            "after preparing verified dense frame-order metadata."
        )
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema_version") != 1:
        raise ValueError("Unsupported graph identity receipt schema")
    if receipt.get("threshold") != float(threshold) or receipt.get("covisibility_version") != covisibility_version:
        raise ValueError("Graph cache identity threshold/version differs from requested sampling")
    scenes = list(iter_tav2_scene_roots(root, scene_names))
    identities = [_source_identity(name, scene_root, covisibility_version) for name, scene_root in scenes]
    if receipt.get("sources") != identities:
        raise ValueError(
            "Graph cache source identity is stale (scene selection, order, metadata or dense matrix changed)"
        )
    if receipt.get("output_sha256") != _sha256(output):
        raise ValueError("Graph cache output checksum differs from its identity receipt")
    graph = WAICovisibilityGraphCache(output)
    try:
        graph.validate_sampler_settings(covisibility_thres=threshold, use_bidirectional_covis=True)
        with h5py.File(output, "r") as handle:
            if handle.attrs.get("covisibility_version") != covisibility_version:
                raise ValueError("Graph header covisibility version differs from receipt")
            if set(handle["scenes"]) != {row["scene"] for row in identities}:
                raise ValueError("Graph header scene set differs from receipt")
        for row in identities:
            if graph.num_frames(row["scene"]) != row["frame_count"]:
                raise ValueError("Graph header frame count differs from receipt")
    finally:
        graph.close()
    return receipt


def build_cache(
    *,
    root: Path,
    output: Path,
    scene_names: list[str] | None,
    threshold: float,
    covisibility_version: str,
    block_rows: int,
    store_scores: bool,
    score_dtype: np.dtype,
    overwrite: bool,
    compression: str | None,
    progress: bool,
) -> None:
    root, output = Path(root), Path(output)
    if not np.isfinite(threshold) or threshold < 0 or block_rows < 1:
        raise ValueError("Threshold must be finite and nonnegative; block_rows must be positive")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Cache already exists: {output}")
    scene_items = list(iter_tav2_scene_roots(root, scene_names))
    if not scene_items:
        raise ValueError("No scenes were selected for graph construction")
    # Binding the matrix to its known row order is mandatory. The source list
    # must originate before bad-frame filtering, or from the matrix producer.
    identities = [_source_identity(name, scene_root, covisibility_version) for name, scene_root in scene_items]
    iterator = scene_items
    if progress and tqdm is not None:
        iterator = tqdm(scene_items, desc="Building TAV2 covisibility graph cache")

    def scene_graphs() -> Iterator[tuple[str, SceneGraphArrays]]:
        for scene_name, scene_root in iterator:
            matrix_path = find_tav2_covisibility_matrix(scene_root, covisibility_version=covisibility_version)
            covis = np.load(matrix_path, mmap_mode="r")
            expected_frames = len(_ordered_frames(scene_root))
            if covis.shape != (expected_frames, expected_frames):
                raise ValueError(f"Scene {scene_name!r} frame count and matrix shape changed during graph construction")
            yield scene_name, build_scene_graph_arrays(
                covis,
                threshold=threshold,
                block_rows=block_rows,
                store_scores=store_scores,
                score_dtype=score_dtype,
            )

    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.building")
    temporary_receipt = graph_receipt_path(temporary)
    try:
        write_graph_cache(
            temporary,
            scene_graphs(),
            threshold=threshold,
            covisibility_version=covisibility_version,
            overwrite=False,
            compression=compression,
        )
        after = [_source_identity(name, scene_root, covisibility_version) for name, scene_root in scene_items]
        if after != identities:
            raise ValueError("Graph input changed during construction; output was not published")
        receipt = {
            "schema_version": 1,
            "threshold": float(threshold),
            "covisibility_version": covisibility_version,
            "sources": identities,
            "output_sha256": _sha256(temporary),
        }
        temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
        os.replace(temporary_receipt, graph_receipt_path(output))
    finally:
        temporary.unlink(missing_ok=True)
        temporary_receipt.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="TAV2-WB WAI root, e.g. wai_data/tav2_wb")
    parser.add_argument("--output", type=Path, required=True, help="Output HDF5 graph cache path")
    parser.add_argument(
        "--scene",
        action="append",
        dest="scenes",
        help="Scene name to include. Repeat to build a subset. Defaults to all scenes under --root.",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_COVISIBILITY_THRESHOLD)
    parser.add_argument("--covisibility-version", default=DEFAULT_COVISIBILITY_VERSION)
    parser.add_argument("--block-rows", type=int, default=256)
    parser.add_argument("--store-scores", action="store_true", help="Store edge scores for debugging")
    parser.add_argument("--score-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--overwrite", action="store_true", help="Explicitly replace an existing graph and identity receipt"
    )
    mode.add_argument(
        "--reuse-existing", action="store_true", help="Validate an existing graph or build a missing graph"
    )
    mode.add_argument("--verify-existing", action="store_true", help="Verify source/output identities without writing")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_existing or (args.reuse_existing and args.output.exists()):
        validate_cache_identity(
            root=args.root,
            output=args.output,
            scene_names=args.scenes,
            threshold=args.threshold,
            covisibility_version=args.covisibility_version,
        )
        print(f"Verified graph identity: {args.output}")
        return
    compression = None if args.compression == "none" else args.compression
    score_dtype = np.float16 if args.score_dtype == "float16" else np.float32
    build_cache(
        root=args.root,
        output=args.output,
        scene_names=args.scenes,
        threshold=args.threshold,
        covisibility_version=args.covisibility_version,
        block_rows=args.block_rows,
        store_scores=args.store_scores,
        score_dtype=score_dtype,
        overwrite=args.overwrite,
        compression=compression,
        progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
