# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build exact top-360 pose-neighbor sidecars for CUT3R/STream3R ScanNet.

The training reader samples from at most the first ``2 * S * ratio`` ranked
poses. For the current ``S<=18`` and ratio ``10`` recipe, storing 360 entries
per anchor removes repeated full-scene camera reads and pose sorting without
changing sampled views.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from dvlt.data.sources.datasets.stream3r_cut3r import (
    SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME,
    SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME,
    validate_scannet_pose_neighbor_cache,
    write_scannet_pose_neighbor_cache,
)
from dvlt.scripts.preprocess.stream3r_scannet_camera_cache import (
    _resolve_processed_scannet_root,
    iter_scene_dirs,
)


try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - progress bars are optional
    tqdm = None


@dataclass(frozen=True)
class BuildResult:
    scene: str
    status: str
    frame_count: int = 0
    elapsed_seconds: float = 0.0
    error: str | None = None


def _process_scene(scene_dir: Path, *, overwrite: bool, verify_rankings: bool) -> BuildResult:
    started = time.perf_counter()
    data_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME
    metadata_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME
    existed = data_path.is_file() and metadata_path.is_file() and not overwrite
    try:
        if existed:
            try:
                frame_count, _ = validate_scannet_pose_neighbor_cache(
                    scene_dir,
                    verify_rankings=verify_rankings,
                )
                return BuildResult(
                    scene=str(scene_dir),
                    status="verified" if verify_rankings else "exists",
                    frame_count=frame_count,
                    elapsed_seconds=time.perf_counter() - started,
                )
            except Exception:
                # An interrupted or stale sidecar is derived data: rebuild it
                # atomically instead of requiring manual cleanup.
                overwrite = True
        write_scannet_pose_neighbor_cache(scene_dir, overwrite=overwrite)
        frame_count, _ = validate_scannet_pose_neighbor_cache(scene_dir, verify_rankings=verify_rankings)
        return BuildResult(
            scene=str(scene_dir),
            status="verified" if verify_rankings else "written",
            frame_count=frame_count,
            elapsed_seconds=time.perf_counter() - started,
        )
    except Exception as exc:  # noqa: BLE001 - report all failed scenes together
        return BuildResult(
            scene=str(scene_dir),
            status="error",
            elapsed_seconds=time.perf_counter() - started,
            error=str(exc),
        )


def build_caches(
    *,
    data_root: Path,
    split: str,
    scenes: set[str] | None,
    overwrite: bool,
    verify_rankings: bool,
    workers: int,
    progress: bool,
) -> list[BuildResult]:
    root = _resolve_processed_scannet_root(data_root)
    scene_dirs = iter_scene_dirs(root, split=split, scenes=scenes)
    if not scene_dirs:
        raise RuntimeError(f"No ScanNet scenes found under {root} for split={split!r}")

    kwargs = {"overwrite": overwrite, "verify_rankings": verify_rankings}
    if workers <= 1:
        iterator = scene_dirs
        if progress and tqdm is not None:
            iterator = tqdm(iterator, desc="Building ScanNet pose-neighbor caches")
        return [_process_scene(scene_dir, **kwargs) for scene_dir in iterator]

    results: list[BuildResult] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_scene, scene_dir, **kwargs) for scene_dir in scene_dirs]
        iterator = as_completed(futures)
        if progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="Building ScanNet pose-neighbor caches")
        for future in iterator:
            results.append(future.result())
    return sorted(results, key=lambda result: result.scene)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Either processed_scannet or the data root containing processed_scannet.",
    )
    parser.add_argument("--split", choices=("train", "test", "both"), default="train")
    parser.add_argument(
        "--scene",
        action="append",
        dest="scenes",
        help="Scene name to process. Repeat this option to select multiple scenes.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify-rankings",
        action="store_true",
        help="Recompute every pose ranking after writing. This roughly doubles runtime.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    results = build_caches(
        data_root=args.data_root,
        split=args.split,
        scenes=set(args.scenes) if args.scenes else None,
        overwrite=args.overwrite,
        verify_rankings=args.verify_rankings,
        workers=max(1, args.workers),
        progress=not args.no_progress,
    )
    elapsed = time.perf_counter() - started
    counts: dict[str, int] = {}
    total_frames = 0
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
        total_frames += result.frame_count
    print(
        "ScanNet pose-neighbor cache summary: "
        + ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
    )
    print(
        f"Processed {len(results)} scenes / {total_frames} frames in {elapsed:.1f}s "
        f"({total_frames / max(elapsed, 1e-9):.1f} frames/s)"
    )
    errors = [result for result in results if result.status == "error"]
    for result in errors[:20]:
        print(f"ERROR {result.scene}: {result.error}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
