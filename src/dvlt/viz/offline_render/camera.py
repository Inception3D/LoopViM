# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Virtual camera paths for offline rendering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dvlt.viz.offline_render.config import CameraConfig
from dvlt.viz.offline_render.scene import PointScene


def _normalized(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return np.asarray(fallback, dtype=np.float32)
    return np.asarray(vector / norm, dtype=np.float32)


@dataclass(frozen=True)
class RenderCamera:
    eye: np.ndarray
    center: np.ndarray
    up: np.ndarray
    fov_deg: float


def _global_up(c2ws: np.ndarray) -> np.ndarray:
    return _normalized(np.median(-c2ws[:, :3, 1], axis=0), np.array([0.0, 1.0, 0.0]))


def _follow_scale(c2ws: np.ndarray, scale_frames: int, fallback: float) -> float:
    """Use a local trajectory extent so long relative-scale paths do not over-offset follow views."""
    if scale_frames <= 0 or scale_frames >= len(c2ws):
        return fallback
    centers = c2ws[:scale_frames, :3, 3]
    return max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-3)


def _source_path(scene: PointScene, config: CameraConfig) -> list[RenderCamera]:
    cameras = []
    for c2w in scene.camera_to_worlds:
        eye = c2w[:3, 3]
        forward = _normalized(c2w[:3, 2], np.array([0.0, 0.0, 1.0]))
        up = _normalized(-c2w[:3, 1], np.array([0.0, 1.0, 0.0]))
        cameras.append(RenderCamera(eye.copy(), eye + forward, up, config.fov_deg))
    return cameras


def _follow_path(scene: PointScene, config: CameraConfig) -> list[RenderCamera]:
    c2ws = scene.camera_to_worlds
    frame_count = len(c2ws)
    global_up = _global_up(c2ws)
    follow_scale = _follow_scale(c2ws, config.follow_scale_frames, scene.scene_scale)
    half_window = config.smooth_window // 2
    cameras = []
    last_horizontal = None
    for frame_index in range(frame_count):
        start = max(0, frame_index - half_window)
        end = min(frame_count, frame_index + half_window + 1)
        position = c2ws[start:end, :3, 3].mean(axis=0)
        forward = _normalized(c2ws[start:end, :3, 2].mean(axis=0), np.array([0.0, 0.0, 1.0]))
        horizontal = forward - np.dot(forward, global_up) * global_up
        if np.linalg.norm(horizontal) < 0.1:
            velocity_half_window = max(half_window, 5)
            before = c2ws[max(0, frame_index - velocity_half_window), :3, 3]
            after = c2ws[min(frame_count - 1, frame_index + velocity_half_window), :3, 3]
            velocity = after - before
            horizontal = velocity - np.dot(velocity, global_up) * global_up
        if np.linalg.norm(horizontal) < 1e-4:
            horizontal = last_horizontal if last_horizontal is not None else np.array([1.0, 0.0, 0.0])
        horizontal = _normalized(horizontal, np.array([1.0, 0.0, 0.0]))
        last_horizontal = horizontal
        eye = (
            position
            - horizontal * follow_scale * config.back_offset
            + global_up * follow_scale * config.up_offset
        )
        center = position + forward * follow_scale * config.look_offset
        cameras.append(RenderCamera(eye.astype(np.float32), center.astype(np.float32), global_up, config.fov_deg))
    return cameras


def _birdeye_path(scene: PointScene, config: CameraConfig, render_width: int, render_height: int) -> list[RenderCamera]:
    c2ws = scene.camera_to_worlds
    global_up = _global_up(c2ws)
    trajectory = c2ws[:, :3, 3]
    trajectory_direction = trajectory[-1] - trajectory[0]
    trajectory_direction -= np.dot(trajectory_direction, global_up) * global_up
    trajectory_direction = _normalized(trajectory_direction, np.array([1.0, 0.0, 0.0]))

    if render_height > render_width:
        camera_up = trajectory_direction
    else:
        camera_up = _normalized(np.cross(global_up, trajectory_direction), np.array([1.0, 0.0, 0.0]))
    camera_forward = -global_up
    camera_right = _normalized(np.cross(camera_forward, camera_up), np.array([1.0, 0.0, 0.0]))

    center = trajectory.mean(axis=0)
    sample = scene.points
    if len(sample) > 500_000:
        sample = sample[np.linspace(0, len(sample) - 1, 500_000, dtype=np.int64)]
    centered = sample - center
    projected_right = centered @ camera_right
    projected_up = centered @ camera_up
    right_lo, right_hi = np.percentile(projected_right, [1.0, 99.0])
    up_lo, up_hi = np.percentile(projected_up, [1.0, 99.0])
    center = center + 0.5 * (right_lo + right_hi) * camera_right + 0.5 * (up_lo + up_hi) * camera_up

    half_width = 0.5 * (right_hi - right_lo)
    half_height = 0.5 * (up_hi - up_lo)
    tangent = max(np.tan(np.radians(config.fov_deg) / 2.0), 1e-6)
    aspect = render_width / render_height
    fitted_height = max(half_height / tangent, half_width / (aspect * tangent)) * 1.15
    height = fitted_height if fitted_height > 1e-4 else scene.scene_scale * config.reveal_height_mult
    eye = center + global_up * height - camera_up * scene.scene_scale * 0.1
    camera = RenderCamera(eye.astype(np.float32), center.astype(np.float32), camera_up, config.fov_deg)
    return [camera] * scene.num_frames


def build_camera_path(
    scene: PointScene,
    config: CameraConfig,
    *,
    render_width: int,
    render_height: int,
) -> list[RenderCamera]:
    """Build one virtual camera per source frame."""
    config.validate()
    if config.mode == "source":
        return _source_path(scene, config)
    if config.mode == "follow":
        return _follow_path(scene, config)
    return _birdeye_path(scene, config, render_width, render_height)
