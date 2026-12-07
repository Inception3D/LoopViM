# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build scene-level camera caches for CUT3R/STream3R ScanNet.

``Stream3RScanNet`` can train with ``view_ranking=pose``. Without this cache,
each sample has to read every ``cam/*.npz`` file in the sampled scene to rank
candidate frames by pose. ScanNet scenes commonly contain thousands of frames,
so this script packs per-frame intrinsics and poses into one small NPZ per
scene.

Example:
    python -m dvlt.scripts.preprocess.stream3r_scannet_camera_cache \
        --data-root "$DVLT_CUT3R_ROOT/processed_scannet" \
        --split train \
        --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from dvlt.data.sources.datasets.stream3r_cut3r import (
    SCANNET_CAMERA_CACHE_FILENAME,
    write_scannet_camera_cache,
)


try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - progress bars are optional
    tqdm = None


@dataclass(frozen=True)
class BuildResult:
    scene: str
    cache_path: Path | None
    status: str
    error: str | None = None


def _resolve_processed_scannet_root(data_root: Path) -> Path:
    data_root = data_root.expanduser()
    if (data_root / "scans_train").is_dir() or (data_root / "scans_test").is_dir():
        return data_root
    nested = data_root / "processed_scannet"
    if (nested / "scans_train").is_dir() or (nested / "scans_test").is_dir():
        return nested
    return data_root


def _split_dirs(root: Path, split: str) -> list[Path]:
    split_names = ["scans_train", "scans_test"] if split == "both" else [f"scans_{split}"]
    dirs = []
    for split_name in split_names:
        split_dir = root / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing ScanNet split directory: {split_dir}")
        dirs.append(split_dir)
    return dirs


def iter_scene_dirs(root: Path, *, split: str, scenes: set[str] | None = None) -> list[Path]:
    scene_dirs = []
    for split_dir in _split_dirs(root, split):
        for scene_dir in sorted(
            path for path in split_dir.iterdir() if path.is_dir() and path.name.startswith("scene")
        ):
            if (
                scenes is not None
                and scene_dir.name not in scenes
                and f"{split_dir.name}/{scene_dir.name}" not in scenes
            ):
                continue
            scene_dirs.append(scene_dir)
    return scene_dirs


def _build_one(scene_dir: Path, *, overwrite: bool) -> BuildResult:
    cache_path = scene_dir / SCANNET_CAMERA_CACHE_FILENAME
    if cache_path.is_file() and not overwrite:
        return BuildResult(scene=str(scene_dir), cache_path=cache_path, status="exists")
    try:
        return BuildResult(
            scene=str(scene_dir),
            cache_path=write_scannet_camera_cache(scene_dir, overwrite=overwrite),
            status="written",
        )
    except Exception as exc:  # noqa: BLE001 - collect all scene failures for a useful summary
        return BuildResult(scene=str(scene_dir), cache_path=None, status="error", error=str(exc))


def build_caches(
    *,
    data_root: Path,
    split: str,
    scenes: set[str] | None,
    overwrite: bool,
    workers: int,
    progress: bool,
) -> list[BuildResult]:
    root = _resolve_processed_scannet_root(data_root)
    scene_dirs = iter_scene_dirs(root, split=split, scenes=scenes)
    if not scene_dirs:
        raise RuntimeError(f"No ScanNet scenes found under {root} for split={split!r}")

    if workers <= 1:
        iterator = scene_dirs
        if progress and tqdm is not None:
            iterator = tqdm(scene_dirs, desc="Building ScanNet camera caches")
        return [_build_one(scene_dir, overwrite=overwrite) for scene_dir in iterator]

    results: list[BuildResult] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_build_one, scene_dir, overwrite=overwrite) for scene_dir in scene_dirs]
        iterator = as_completed(futures)
        if progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="Building ScanNet camera caches")
        for future in iterator:
            results.append(future.result())
    return sorted(results, key=lambda result: result.scene)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Either processed_scannet or the CUT3R root containing processed_scannet.",
    )
    parser.add_argument("--split", choices=("train", "test", "both"), default="train")
    parser.add_argument(
        "--scene",
        action="append",
        dest="scenes",
        help="Scene name to process, e.g. scene0000_00 or scans_train/scene0000_00. Repeat for subsets.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = build_caches(
        data_root=args.data_root,
        split=args.split,
        scenes=set(args.scenes) if args.scenes else None,
        overwrite=args.overwrite,
        workers=max(1, args.workers),
        progress=not args.no_progress,
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print("ScanNet camera cache summary: " + ", ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    errors = [result for result in results if result.status == "error"]
    for result in errors[:20]:
        print(f"ERROR {result.scene}: {result.error}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
