# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open3D/Filament backend for headless point-cloud rendering."""

from __future__ import annotations

import contextlib
import fcntl
import gc
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from dvlt.viz.offline_render.camera import RenderCamera
from dvlt.viz.offline_render.config import VideoConfig
from dvlt.viz.offline_render.pose_overlay import (
    LineGeometry,
    build_progressive_pose_overlay,
    estimate_pose_overlay_scale,
)


logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _suppress_native_output():
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)
    try:
        yield
    finally:
        os.dup2(stdout_fd, 1)
        os.close(stdout_fd)
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)


def _parse_background(value: str) -> np.ndarray:
    text = value.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"background must be #RRGGBB, got {value!r}")
    try:
        rgb = [int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4)]
    except ValueError as exc:
        raise ValueError(f"background must be #RRGGBB, got {value!r}") from exc
    return np.asarray([*rgb, 1.0], dtype=np.float32)


class Open3DBackend:
    """Reusable offscreen renderer whose point buffer is updated per frame."""

    def __init__(self, config: VideoConfig) -> None:
        # CUDA_VISIBLE_DEVICES controls model inference, but Open3D's EGL
        # context independently selects a physical graphics device (typically
        # GPU 0 on a headless multi-GPU host). Serialize renderer lifetimes
        # across DVLT processes to avoid concurrent Filament contexts there.
        lock_path = Path(
            os.environ.get(
                "DVLT_OPEN3D_LOCK_PATH",
                Path(tempfile.gettempdir()) / f"dvlt-open3d-render-{os.getuid()}.lock",
            )
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._render_lock_handle = lock_path.open("a+")
        logger.info("Waiting for the process-wide Open3D renderer lock: %s", lock_path)
        fcntl.flock(self._render_lock_handle.fileno(), fcntl.LOCK_EX)
        logger.info("Acquired the process-wide Open3D renderer lock")

        try:
            os.environ.setdefault("EGL_PLATFORM", "surfaceless")
            import open3d as o3d  # noqa: PLC0415 - expensive optional backend import

            self._initialize(o3d, config)
        except BaseException:
            self._release_render_lock()
            raise

    def _initialize(self, o3d, config: VideoConfig) -> None:
        """Initialize Filament after the inter-process lock is held."""

        self._o3d = o3d
        self.config = config
        with _suppress_native_output():
            self._renderer = o3d.visualization.rendering.OffscreenRenderer(config.width, config.height)
        self._renderer.scene.set_background(_parse_background(config.background))
        grading = o3d.visualization.rendering.ColorGrading(
            o3d.visualization.rendering.ColorGrading.Quality.ULTRA,
            o3d.visualization.rendering.ColorGrading.ToneMapping.LINEAR,
        )
        self._renderer.scene.view.set_color_grading(grading)

        self._point_material = o3d.visualization.rendering.MaterialRecord()
        self._point_material.shader = "defaultUnlit"
        self._point_material.point_size = config.point_size
        self._point_material.sRGB_color = True
        self._point_cloud = o3d.geometry.PointCloud()
        self._point_capacity = 0
        self._active_point_count = 0
        self._hidden_point = np.full(3, config.far * 4.0, dtype=np.float64)

        self._camera_to_worlds = None
        self._camera_intrinsics = None
        self._camera_image_hw = None
        self._pose_overlay_scale = None
        self._pose_overlay_frame = None
        self._include_current_frustum = True
        self._pose_overlay_geometries: set[str] = set()

        self._path_material = o3d.visualization.rendering.MaterialRecord()
        self._path_material.shader = "unlitLine"
        self._path_material.line_width = config.camera_path_line_width
        self._frustum_material = o3d.visualization.rendering.MaterialRecord()
        self._frustum_material.shader = "unlitLine"
        self._frustum_material.line_width = config.camera_frustum_line_width

    def _release_render_lock(self) -> None:
        lock_handle = getattr(self, "_render_lock_handle", None)
        if lock_handle is None:
            return
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()
        self._render_lock_handle = None
        logger.info("Released the process-wide Open3D renderer lock")

    def set_camera_poses(
        self,
        camera_to_worlds: np.ndarray,
        intrinsics: np.ndarray,
        image_hw: tuple[int, int],
        scene_points: np.ndarray,
        *,
        include_current_frustum: bool = True,
    ) -> None:
        """Register calibrated capture poses for progressive visualization."""
        scene_points = np.asarray(scene_points)
        camera_to_worlds = np.asarray(camera_to_worlds)
        finite_scene = scene_points[np.isfinite(scene_points).all(axis=1)]
        finite_centers = camera_to_worlds[:, :3, 3]
        finite_centers = finite_centers[np.isfinite(finite_centers).all(axis=1)]
        max_coordinate = 0.0
        if len(finite_scene):
            max_coordinate = max(max_coordinate, float(np.abs(finite_scene).max()))
        if len(finite_centers):
            max_coordinate = max(max_coordinate, float(np.abs(finite_centers).max()))
        self._hidden_point = np.full(3, max_coordinate + self.config.far * 4.0, dtype=np.float64)
        self._reserve_point_capacity(len(scene_points))
        if not self.config.show_camera_path:
            return
        self._camera_to_worlds = camera_to_worlds
        self._camera_intrinsics = np.asarray(intrinsics)
        self._camera_image_hw = image_hw
        self._include_current_frustum = include_current_frustum
        self._pose_overlay_scale = estimate_pose_overlay_scale(
            scene_points,
            self._camera_to_worlds[:, :3, 3],
        )

    def _add_line_geometry(self, name: str, geometry: LineGeometry | None, material) -> None:
        if geometry is None:
            return
        line_set = self._o3d.geometry.LineSet(
            points=self._o3d.utility.Vector3dVector(geometry.points),
            lines=self._o3d.utility.Vector2iVector(geometry.lines),
        )
        line_set.colors = self._o3d.utility.Vector3dVector(geometry.colors)
        self._renderer.scene.add_geometry(name, line_set, material)
        self._pose_overlay_geometries.add(name)

    def _update_pose_overlay(self, frame_index: int) -> None:
        if self._camera_to_worlds is None or frame_index == self._pose_overlay_frame:
            return
        for name in self._pose_overlay_geometries:
            self._renderer.scene.remove_geometry(name)
        self._pose_overlay_geometries.clear()
        overlay = build_progressive_pose_overlay(
            self._camera_to_worlds,
            self._camera_intrinsics,
            self._camera_image_hw,
            frame_index,
            scene_scale=self._pose_overlay_scale,
            max_frustums=self.config.camera_frustum_count,
            frustum_scale=self.config.camera_frustum_scale,
            include_current_frustum=self._include_current_frustum,
        )
        self._add_line_geometry("camera_path", overlay.trail, self._path_material)
        self._add_line_geometry("camera_frustums", overlay.frustums, self._frustum_material)
        self._pose_overlay_frame = frame_index

    def _reserve_point_capacity(self, capacity: int) -> None:
        """Allocate a fixed-size Filament point buffer.

        Open3D's ``update_geometry`` can update attributes but cannot increase
        the vertex count of an existing geometry. Reserve the final scene size
        once, and keep inactive entries outside the far clipping plane.
        """
        capacity = max(int(capacity), 1)
        if capacity <= self._point_capacity:
            return

        previous_points = np.asarray(self._point_cloud.points).copy()
        previous_colors = np.asarray(self._point_cloud.colors).copy()
        previous_count = min(self._active_point_count, len(previous_points))
        point_buffer = np.repeat(self._hidden_point[None], capacity, axis=0)
        color_buffer = np.zeros((capacity, 3), dtype=np.float64)
        if previous_count:
            point_buffer[:previous_count] = previous_points[:previous_count]
            color_buffer[:previous_count] = previous_colors[:previous_count]

        if self._point_capacity:
            self._renderer.scene.remove_geometry("points")
        self._point_cloud.points = self._o3d.utility.Vector3dVector(point_buffer)
        self._point_cloud.colors = self._o3d.utility.Vector3dVector(color_buffer)
        self._renderer.scene.add_geometry("points", self._point_cloud, self._point_material)
        self._point_capacity = capacity

    def _update_points(self, points: np.ndarray, colors: np.ndarray) -> None:
        point_count = len(points)
        self._reserve_point_capacity(point_count)
        point_buffer = np.asarray(self._point_cloud.points)
        color_buffer = np.asarray(self._point_cloud.colors)
        if point_count:
            point_buffer[:point_count] = points
            color_buffer[:point_count] = colors
        if point_count < self._active_point_count:
            point_buffer[point_count : self._active_point_count] = self._hidden_point
            color_buffer[point_count : self._active_point_count] = 0.0
        self._active_point_count = point_count
        if hasattr(self._renderer.scene, "update_geometry"):
            flags = (
                self._o3d.visualization.rendering.Scene.UPDATE_POINTS_FLAG
                | self._o3d.visualization.rendering.Scene.UPDATE_COLORS_FLAG
            )
            self._renderer.scene.update_geometry("points", self._point_cloud, flags)
        else:
            self._renderer.scene.remove_geometry("points")
            self._renderer.scene.add_geometry("points", self._point_cloud, self._point_material)

    def render(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        camera: RenderCamera,
        *,
        frame_index: int,
    ) -> np.ndarray:
        """Render one RGB uint8 frame."""
        self._update_points(points, colors)
        self._update_pose_overlay(frame_index)
        self._renderer.setup_camera(
            camera.fov_deg,
            camera.center.astype(np.float64),
            camera.eye.astype(np.float64),
            camera.up.astype(np.float64),
            self.config.near,
            self.config.far,
        )
        image = np.asarray(self._renderer.render_to_image())
        if image.shape[-1] == 4:
            image = image[..., :3]
        return np.ascontiguousarray(image, dtype=np.uint8)

    def close(self) -> None:
        self._renderer = None
        self._point_cloud = None
        self._point_capacity = 0
        self._active_point_count = 0
        gc.collect()
        self._release_render_lock()

    def __enter__(self) -> "Open3DBackend":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
