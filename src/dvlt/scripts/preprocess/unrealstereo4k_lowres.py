# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001

"""Build a low-resolution UnrealStereo4K WAI runtime root.

The MapAnything WAI UnrealStereo4K reader loads 4K RGBA PNGs and EXR depth maps
before DVLT gets a chance to resize them. This preprocessor keeps the WAI layout
and frame names intact, but writes downsampled RGB/depth files and a matching
``scene_meta.json`` with scaled pinhole intrinsics.

Example:
    python -m dvlt.scripts.preprocess.unrealstereo4k_lowres \
        --src-root /path/to/wai_data/unrealstereo4k \
        --dst-root /path/to/wai_data_lowres/unrealstereo4k_1024w \
        --max-width 1024 \
        --workers 8
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - progress bars are optional
    tqdm = None


_AUX_SKIP_NAMES = {"images", "depth", "scene_meta.json"}
_PINHOLE_KEYS = ("fl_x", "fl_y", "cx", "cy")


@dataclass(frozen=True)
class ResizeSpec:
    old_w: int
    old_h: int
    new_w: int
    new_h: int

    @property
    def scale_x(self) -> float:
        return self.new_w / self.old_w

    @property
    def scale_y(self) -> float:
        return self.new_h / self.old_h


@dataclass(frozen=True)
class FrameTask:
    scene_src: Path
    scene_dst: Path
    frame: dict[str, Any]
    spec: ResizeSpec
    overwrite: bool
    strict_size: bool
    depth_exr_type: str
    png_compress_level: int


@dataclass(frozen=True)
class FrameResult:
    frame_name: str
    wrote_image: bool
    wrote_depth: bool
    skipped_image: bool
    skipped_depth: bool


def compute_resized_size(
    old_w: int,
    old_h: int,
    *,
    max_width: int | None,
    max_height: int | None,
    scale: float | None,
) -> tuple[int, int]:
    """Return an aspect-preserving target size."""

    if old_w <= 0 or old_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(old_w, old_h)}")

    if scale is not None:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        resize_scale = float(scale)
    else:
        candidates: list[float] = []
        if max_width is not None:
            candidates.append(max_width / old_w)
        if max_height is not None:
            candidates.append(max_height / old_h)
        if not candidates:
            raise ValueError("At least one of max_width, max_height, or scale must be provided")
        resize_scale = min(candidates)

    new_w = max(1, int(round(old_w * resize_scale)))
    new_h = max(1, int(round(old_h * resize_scale)))
    return new_w, new_h


def scale_pinhole_fields(
    values: dict[str, Any],
    spec: ResizeSpec,
    *,
    pixel_center_intrinsics: bool,
) -> None:
    """Scale WAI/NeRFStudio pinhole fields in-place for a pure resize."""

    if "w" in values:
        values["w"] = spec.new_w
    if "h" in values:
        values["h"] = spec.new_h

    if "fl_x" in values:
        values["fl_x"] = float(values["fl_x"]) * spec.scale_x
    if "fl_y" in values:
        values["fl_y"] = float(values["fl_y"]) * spec.scale_y

    if "cx" in values:
        cx = float(values["cx"])
        values["cx"] = (cx + 0.5) * spec.scale_x - 0.5 if pixel_center_intrinsics else cx * spec.scale_x
    if "cy" in values:
        cy = float(values["cy"])
        values["cy"] = (cy + 0.5) * spec.scale_y - 0.5 if pixel_center_intrinsics else cy * spec.scale_y


def _frame_size(frame: dict[str, Any], scene_meta: dict[str, Any]) -> tuple[int, int]:
    old_w = frame.get("w", scene_meta.get("w"))
    old_h = frame.get("h", scene_meta.get("h"))
    if old_w is None or old_h is None:
        raise ValueError(f"Frame {frame.get('frame_name', '<unknown>')} is missing w/h metadata")
    return int(old_w), int(old_h)


def build_lowres_scene_meta(
    scene_meta: dict[str, Any],
    *,
    max_width: int | None,
    max_height: int | None,
    scale: float | None,
    pixel_center_intrinsics: bool,
    limit_frames: int | None = None,
) -> tuple[dict[str, Any], dict[str, ResizeSpec]]:
    """Return rewritten scene metadata plus per-frame resize specs."""

    out = copy.deepcopy(scene_meta)
    frames = out.get("frames")
    if not isinstance(frames, list):
        raise ValueError("scene_meta.json must contain a frames list")
    if limit_frames is not None:
        frames[:] = frames[:limit_frames]

    specs: dict[str, ResizeSpec] = {}
    first_spec: ResizeSpec | None = None
    for frame in frames:
        frame_name = str(frame["frame_name"])
        old_w, old_h = _frame_size(frame, scene_meta)
        new_w, new_h = compute_resized_size(old_w, old_h, max_width=max_width, max_height=max_height, scale=scale)
        spec = ResizeSpec(old_w=old_w, old_h=old_h, new_w=new_w, new_h=new_h)
        specs[frame_name] = spec
        first_spec = first_spec or spec

        # UnrealStereo4K stores intrinsics per frame, but this also handles scenes
        # where only w/h are per frame.
        scale_pinhole_fields(frame, spec, pixel_center_intrinsics=pixel_center_intrinsics)

    if first_spec is not None:
        scale_pinhole_fields(out, first_spec, pixel_center_intrinsics=pixel_center_intrinsics)

    out.pop("frame_names", None)
    return out, specs


def _read_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Failed to read EXR depth: {path}")
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected single-channel depth in {path}, got shape {depth.shape}")
    return depth.astype(np.float32, copy=False)


def _write_depth(path: Path, depth: np.ndarray, *, depth_exr_type: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if depth_exr_type == "half":
        params = [
            cv2.IMWRITE_EXR_TYPE,
            cv2.IMWRITE_EXR_TYPE_HALF,
            cv2.IMWRITE_EXR_COMPRESSION,
            cv2.IMWRITE_EXR_COMPRESSION_ZIP,
        ]
    elif depth_exr_type == "float":
        params = [
            cv2.IMWRITE_EXR_TYPE,
            cv2.IMWRITE_EXR_TYPE_FLOAT,
            cv2.IMWRITE_EXR_COMPRESSION,
            cv2.IMWRITE_EXR_COMPRESSION_ZIP,
        ]
    else:
        raise ValueError(f"Unknown depth_exr_type: {depth_exr_type}")
    ok = cv2.imwrite(str(path), depth.astype(np.float32, copy=False), params)
    if not ok:
        raise OSError(f"Failed to write EXR depth: {path}")


def _load_rgb_for_unreal(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        if img.mode == "RGBA":
            # Match MapAnything's UnrealStereo4K reader, which drops alpha rather
            # than compositing it over a background.
            return Image.fromarray(np.asarray(img)[..., :3])
        if img.mode == "RGB":
            return img.copy()
        return img.convert("RGB")


def preprocess_frame(task: FrameTask) -> FrameResult:
    frame_name = str(task.frame["frame_name"])
    src_image = task.scene_src / task.frame["image"]
    src_depth = task.scene_src / task.frame["depth"]
    dst_image = task.scene_dst / task.frame["image"]
    dst_depth = task.scene_dst / task.frame["depth"]

    skipped_image = dst_image.exists() and not task.overwrite
    skipped_depth = dst_depth.exists() and not task.overwrite
    wrote_image = False
    wrote_depth = False

    if not skipped_image:
        image = _load_rgb_for_unreal(src_image)
        if task.strict_size and image.size != (task.spec.old_w, task.spec.old_h):
            raise ValueError(
                f"Image size mismatch for {src_image}: metadata {(task.spec.old_w, task.spec.old_h)}, "
                f"actual {image.size}"
            )
        if image.size != (task.spec.new_w, task.spec.new_h):
            image = image.resize((task.spec.new_w, task.spec.new_h), Image.Resampling.LANCZOS)
        dst_image.parent.mkdir(parents=True, exist_ok=True)
        image.save(dst_image, optimize=False, compress_level=task.png_compress_level)
        wrote_image = True

    if not skipped_depth:
        depth = _read_depth(src_depth)
        if task.strict_size and depth.shape[:2] != (task.spec.old_h, task.spec.old_w):
            raise ValueError(
                f"Depth size mismatch for {src_depth}: metadata {(task.spec.old_h, task.spec.old_w)}, "
                f"actual {depth.shape[:2]}"
            )
        if depth.shape[:2] != (task.spec.new_h, task.spec.new_w):
            depth = cv2.resize(depth, (task.spec.new_w, task.spec.new_h), interpolation=cv2.INTER_NEAREST)
        _write_depth(dst_depth, depth, depth_exr_type=task.depth_exr_type)
        wrote_depth = True

    return FrameResult(
        frame_name=frame_name,
        wrote_image=wrote_image,
        wrote_depth=wrote_depth,
        skipped_image=skipped_image,
        skipped_depth=skipped_depth,
    )


def _replace_dir_or_link(dst: Path, src: Path, *, mode: str, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()

    if mode == "skip":
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    elif mode == "copy":
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown aux mode: {mode}")


def prepare_auxiliary_entries(scene_src: Path, scene_dst: Path, *, aux_mode: str, overwrite: bool) -> None:
    for entry in scene_src.iterdir():
        if entry.name in _AUX_SKIP_NAMES:
            continue
        _replace_dir_or_link(scene_dst / entry.name, entry, mode=aux_mode, overwrite=overwrite)


def write_scene_meta(path: Path, scene_meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(scene_meta, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def _iter_completed(futures: list[Any], *, show_progress: bool):
    completed = as_completed(futures)
    if tqdm is None or not show_progress:
        return completed
    return tqdm(completed, total=len(futures), leave=False)


def preprocess_scene(
    scene_src: Path,
    scene_dst: Path,
    *,
    max_width: int | None,
    max_height: int | None,
    scale: float | None,
    pixel_center_intrinsics: bool,
    workers: int,
    overwrite: bool,
    aux_mode: str,
    depth_exr_type: str,
    png_compress_level: int,
    strict_size: bool,
    show_progress: bool = True,
    limit_frames: int | None = None,
    dry_run: bool = False,
) -> tuple[int, int]:
    with (scene_src / "scene_meta.json").open("r", encoding="utf-8") as f:
        scene_meta = json.load(f)

    lowres_meta, specs = build_lowres_scene_meta(
        scene_meta,
        max_width=max_width,
        max_height=max_height,
        scale=scale,
        pixel_center_intrinsics=pixel_center_intrinsics,
        limit_frames=limit_frames,
    )

    frames = lowres_meta["frames"]
    print(
        f"{scene_src.name}: {len(frames)} frames -> {scene_dst} "
        f"({next(iter(specs.values())).new_w}x{next(iter(specs.values())).new_h})",
        flush=True,
    )
    if dry_run:
        return len(frames), 0

    prepare_auxiliary_entries(scene_src, scene_dst, aux_mode=aux_mode, overwrite=overwrite)

    tasks = [
        FrameTask(
            scene_src=scene_src,
            scene_dst=scene_dst,
            frame=frame,
            spec=specs[str(frame["frame_name"])],
            overwrite=overwrite,
            strict_size=strict_size,
            depth_exr_type=depth_exr_type,
            png_compress_level=png_compress_level,
        )
        for frame in frames
    ]

    written = 0
    if workers <= 1:
        for task in tasks:
            result = preprocess_frame(task)
            written += int(result.wrote_image or result.wrote_depth)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(preprocess_frame, task) for task in tasks]
        try:
            for future in _iter_completed(futures, show_progress=show_progress):
                result = future.result()
                written += int(result.wrote_image or result.wrote_depth)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

    write_scene_meta(scene_dst / "scene_meta.json", lowres_meta)
    return len(frames), written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a low-resolution UnrealStereo4K WAI runtime root")
    parser.add_argument("--src-root", type=Path, required=True, help="Original wai_data/unrealstereo4k root")
    parser.add_argument("--dst-root", type=Path, required=True, help="Output low-resolution UnrealStereo4K root")
    parser.add_argument("--scene-ids", nargs="+", default=None, help="Optional scene ids to process, e.g. 00003")
    parser.add_argument("--max-width", type=int, default=1024, help="Aspect-preserving maximum output width")
    parser.add_argument("--max-height", type=int, default=None, help="Optional aspect-preserving maximum output height")
    parser.add_argument("--scale", type=float, default=None, help="Explicit resize scale; overrides max width/height")
    parser.add_argument("--workers", type=int, default=4, help="Parallel frame workers per scene")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing output files")
    parser.add_argument(
        "--aux-mode",
        choices=["symlink", "copy", "skip"],
        default="symlink",
        help="How to materialize non-image/depth scene entries such as covisibility",
    )
    parser.add_argument(
        "--depth-exr-type",
        choices=["half", "float"],
        default="half",
        help="EXR storage type for resized depth maps",
    )
    parser.add_argument("--png-compress-level", type=int, default=1, choices=range(10), help="PNG compression level")
    parser.add_argument(
        "--no-pixel-center-intrinsics",
        action="store_true",
        help="Use simple cx*=sx, cy*=sy instead of DVLT train-style pixel-center scaling",
    )
    parser.add_argument(
        "--allow-size-mismatch",
        action="store_true",
        help="Do not fail if image/depth file sizes differ from scene_meta w/h",
    )
    parser.add_argument(
        "--limit-frames", type=int, default=None, help="Debug option: only process first N frames per scene"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without writing data")
    parser.add_argument("--no-progress", action="store_true", help="Disable per-frame tqdm progress bars")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.src_root.exists():
        raise FileNotFoundError(f"Source root does not exist: {args.src_root}")
    if args.scale is not None and (args.max_width is not None or args.max_height is not None):
        # max_width has a default for convenience; just ignore it when scale is explicit.
        args.max_width = None
        args.max_height = None

    if args.scene_ids:
        scene_dirs = [args.src_root / scene_id for scene_id in args.scene_ids]
    else:
        scene_dirs = sorted(p for p in args.src_root.iterdir() if p.is_dir())

    missing = [str(p) for p in scene_dirs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing scene directories: {', '.join(missing)}")

    total_frames = 0
    total_written = 0
    for scene_src in scene_dirs:
        frames, written = preprocess_scene(
            scene_src,
            args.dst_root / scene_src.name,
            max_width=args.max_width,
            max_height=args.max_height,
            scale=args.scale,
            pixel_center_intrinsics=not args.no_pixel_center_intrinsics,
            workers=args.workers,
            overwrite=args.overwrite,
            aux_mode=args.aux_mode,
            depth_exr_type=args.depth_exr_type,
            png_compress_level=args.png_compress_level,
            strict_size=not args.allow_size_mismatch,
            show_progress=not args.no_progress,
            limit_frames=args.limit_frames,
            dry_run=args.dry_run,
        )
        total_frames += frames
        total_written += written

    action = "would process" if args.dry_run else "processed"
    print(
        f"Done: {action} {total_frames} frames across {len(scene_dirs)} scenes; wrote/resized {total_written} frames.",
        flush=True,
    )


if __name__ == "__main__":
    main()
