# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progressive camera-pose geometry for the offline Open3D renderer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LineGeometry:
    """Renderer-neutral indexed line geometry with per-segment RGB colors."""

    points: np.ndarray
    lines: np.ndarray
    colors: np.ndarray


@dataclass(frozen=True)
class ProgressivePoseOverlay:
    """Historical camera trail plus all configured progressive frustums."""

    trail: LineGeometry | None
    frustums: LineGeometry | None


def estimate_pose_overlay_scale(points: np.ndarray, camera_centers: np.ndarray) -> float:
    """Estimate a robust world-space scale for camera-frustum visualization."""
    points = np.asarray(points, dtype=np.float32)
    camera_centers = np.asarray(camera_centers, dtype=np.float32)
    if len(points) > 100_000:
        points = points[np.linspace(0, len(points) - 1, 100_000, dtype=np.int64)]
    parts = [array for array in (points, camera_centers) if len(array) > 0]
    if not parts:
        return 1.0
    combined = np.concatenate(parts, axis=0)
    center = np.median(combined, axis=0)
    distances = np.linalg.norm(combined - center, axis=1)
    return max(float(np.quantile(distances, 0.99)), 1e-3)


def _frustum_points_world(
    camera_to_world: np.ndarray,
    intrinsic: np.ndarray,
    image_hw: tuple[int, int],
    depth: float,
) -> np.ndarray:
    height, width = image_hw
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    pixels = np.asarray(
        [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
        dtype=np.float64,
    )
    corners_camera = np.stack(
        [
            (pixels[:, 0] - cx) * depth / fx,
            (pixels[:, 1] - cy) * depth / fy,
            np.full(4, depth),
        ],
        axis=-1,
    )
    vertices_camera = np.concatenate([np.zeros((1, 3), dtype=np.float64), corners_camera], axis=0)
    return vertices_camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


_FRUSTUM_LINES = np.asarray(
    [
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 1],
    ],
    dtype=np.int32,
)


_TEMPORAL_GRADIENT = np.asarray(
    [
        [0.24, 0.12, 0.70],
        [0.02, 0.45, 0.95],
        [0.02, 0.85, 0.82],
        [0.30, 0.90, 0.30],
        [1.00, 0.82, 0.08],
        [1.00, 0.16, 0.08],
    ],
    dtype=np.float64,
)


def _temporal_colors(recency: np.ndarray) -> np.ndarray:
    """Map normalized pose time to a bright purple-to-red gradient."""
    recency = np.clip(np.asarray(recency, dtype=np.float64), 0.0, 1.0)
    scaled = recency * (len(_TEMPORAL_GRADIENT) - 1)
    lower = np.floor(scaled).astype(np.int64)
    upper = np.minimum(lower + 1, len(_TEMPORAL_GRADIENT) - 1)
    weight = (scaled - lower)[..., None]
    return _TEMPORAL_GRADIENT[lower] * (1.0 - weight) + _TEMPORAL_GRADIENT[upper] * weight


def _trail_geometry(camera_to_worlds: np.ndarray, frame_index: int) -> LineGeometry | None:
    centers = camera_to_worlds[: frame_index + 1, :3, 3].astype(np.float64, copy=False)
    if len(centers) < 2:
        return None
    lines = np.stack([np.arange(len(centers) - 1), np.arange(1, len(centers))], axis=-1).astype(np.int32)
    recency = np.arange(1, len(centers), dtype=np.float64) / frame_index
    colors = _temporal_colors(recency)
    return LineGeometry(points=centers, lines=lines, colors=colors)


def _frustum_geometry(
    camera_to_worlds: np.ndarray,
    intrinsics: np.ndarray,
    image_hw: tuple[int, int],
    frame_index: int,
    *,
    include_current_frustum: bool,
    scene_scale: float,
    max_frustums: int | None,
    frustum_scale: float,
) -> LineGeometry | None:
    if max_frustums == 0 or frustum_scale == 0:
        return None
    last_index = frame_index if include_current_frustum else frame_index - 1
    if last_index < 0:
        return None
    first_index = 0 if max_frustums is None else max(0, last_index - max_frustums + 1)
    camera_indices = np.arange(first_index, last_index + 1)
    vertices = []
    lines = []
    colors = []
    depth = scene_scale * frustum_scale
    for relative_index, camera_index in enumerate(camera_indices):
        vertices.append(
            _frustum_points_world(
                camera_to_worlds[camera_index],
                intrinsics[camera_index],
                image_hw,
                depth,
            )
        )
        lines.append(_FRUSTUM_LINES + relative_index * 5)
        recency = 1.0 if frame_index == 0 else camera_index / frame_index
        color = _temporal_colors(np.asarray(recency))
        colors.append(np.tile(color, (len(_FRUSTUM_LINES), 1)))
    return LineGeometry(
        points=np.concatenate(vertices, axis=0),
        lines=np.concatenate(lines, axis=0),
        colors=np.concatenate(colors, axis=0),
    )


def build_progressive_pose_overlay(
    camera_to_worlds: np.ndarray,
    intrinsics: np.ndarray,
    image_hw: tuple[int, int],
    frame_index: int,
    *,
    scene_scale: float,
    max_frustums: int | None = None,
    frustum_scale: float = 0.05,
    include_current_frustum: bool = True,
) -> ProgressivePoseOverlay:
    """Build an overlay containing poses only through ``frame_index``.

    The full historical center trail remains visible. By default every
    calibrated frustum through ``frame_index`` is retained and colored by time,
    from purple/blue for old poses to red for the newest pose. A positive
    ``max_frustums`` can limit the overlay for unusually long videos without
    exposing future poses; zero disables frustums while retaining the trail.
    Source-camera rendering can set ``include_current_frustum=False`` so the
    frustum coincident with the virtual view does not cover the image.
    """
    camera_to_worlds = np.asarray(camera_to_worlds, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if camera_to_worlds.ndim != 3 or camera_to_worlds.shape[1:] != (4, 4):
        raise ValueError(f"camera_to_worlds must have shape (N, 4, 4), got {camera_to_worlds.shape}")
    if intrinsics.shape != (len(camera_to_worlds), 3, 3):
        raise ValueError(f"intrinsics must have shape ({len(camera_to_worlds)}, 3, 3), got {intrinsics.shape}")
    if not 0 <= frame_index < len(camera_to_worlds):
        raise IndexError(f"frame_index {frame_index} is outside [0, {len(camera_to_worlds)})")
    if max_frustums is not None and max_frustums < 0:
        raise ValueError("max_frustums must be non-negative")
    if scene_scale <= 0 or frustum_scale < 0:
        raise ValueError("scene_scale must be positive and frustum_scale must be non-negative")
    if len(image_hw) != 2 or image_hw[0] <= 0 or image_hw[1] <= 0:
        raise ValueError(f"image_hw must contain positive (height, width), got {image_hw}")

    return ProgressivePoseOverlay(
        trail=_trail_geometry(camera_to_worlds, frame_index),
        frustums=_frustum_geometry(
            camera_to_worlds,
            intrinsics,
            image_hw,
            frame_index,
            include_current_frustum=include_current_frustum,
            scene_scale=scene_scale,
            max_frustums=max_frustums,
            frustum_scale=frustum_scale,
        ),
    )
