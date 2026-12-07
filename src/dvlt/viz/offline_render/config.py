# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for DVLT's offline point-cloud video renderer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

import yaml


CameraMode = Literal["follow", "birdeye", "source"]
TimelineMode = Literal["source", "sampled"]


@dataclass
class SceneConfig:
    """Controls RGB-D unprojection and point filtering."""

    downsample: int = 2
    max_depth: float = 100.0
    confidence_percentile: float = 10.0
    max_points: int = 500_000
    voxel_size: float = 0.0
    mask_sky: bool = True
    keyframes_only_points: bool = False

    def validate(self) -> None:
        if self.downsample < 1:
            raise ValueError("scene.downsample must be at least 1")
        if self.max_depth <= 0:
            raise ValueError("scene.max_depth must be positive")
        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("scene.confidence_percentile must be in [0, 100]")
        if self.max_points < 0:
            raise ValueError("scene.max_points must be non-negative")
        if self.voxel_size < 0:
            raise ValueError("scene.voxel_size must be non-negative")


@dataclass
class CameraConfig:
    """Controls the virtual camera used for the rendered panel."""

    mode: CameraMode = "birdeye"
    fov_deg: float = 60.0
    smooth_window: int = 40
    back_offset: float = 0.2
    up_offset: float = 0.05
    look_offset: float = 0.5
    follow_scale_frames: int = 100
    reveal_height_mult: float = 2.5

    def validate(self) -> None:
        if self.mode not in {"follow", "birdeye", "source"}:
            raise ValueError(f"unsupported camera mode: {self.mode!r}")
        if not 1.0 <= self.fov_deg < 179.0:
            raise ValueError("camera.fov_deg must be in [1, 179)")
        if self.smooth_window < 1:
            raise ValueError("camera.smooth_window must be at least 1")
        if self.back_offset < 0 or self.up_offset < 0 or self.look_offset < 0:
            raise ValueError("camera follow offsets must be non-negative")
        if self.follow_scale_frames < 0:
            raise ValueError("camera.follow_scale_frames must be non-negative")
        if self.reveal_height_mult <= 0:
            raise ValueError("camera.reveal_height_mult must be positive")


@dataclass
class VideoConfig:
    """Controls rendering resolution and the final H.264 stream."""

    width: int = 1280
    height: int = 720
    fps: float = 30.0
    timeline: TimelineMode = "source"
    point_size: float = 1.0
    near: float = 0.01
    far: float = 1000.0
    background: str = "#2b2b2b"
    crf: float = 18.5
    preset: str = "medium"
    show_camera_path: bool = True
    camera_path_line_width: float = 2.0
    camera_frustum_count: int | None = None
    camera_frustum_scale: float = 0.03
    camera_frustum_line_width: float = 1.5
    frame_tag: bool = True
    frame_tag_position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "top_right"

    def validate(self) -> None:
        if self.width < 2 or self.height < 2:
            raise ValueError("video width and height must both be at least 2")
        if self.fps <= 0:
            raise ValueError("video.fps must be positive")
        if self.timeline not in {"source", "sampled"}:
            raise ValueError(f"unsupported video timeline: {self.timeline!r}")
        if self.point_size <= 0:
            raise ValueError("video.point_size must be positive")
        if self.near <= 0 or self.far <= self.near:
            raise ValueError("video clipping planes must satisfy 0 < near < far")
        if not 0 <= self.crf <= 51:
            raise ValueError("video.crf must be in [0, 51]")
        if self.camera_path_line_width <= 0 or self.camera_frustum_line_width <= 0:
            raise ValueError("camera overlay line widths must be positive")
        if self.camera_frustum_count is not None and self.camera_frustum_count < 0:
            raise ValueError("video.camera_frustum_count must be non-negative")
        if self.camera_frustum_scale < 0:
            raise ValueError("video.camera_frustum_scale must be non-negative")
        if self.frame_tag_position not in {"top_left", "top_right", "bottom_left", "bottom_right"}:
            raise ValueError(f"unsupported frame tag position: {self.frame_tag_position!r}")


@dataclass
class OfflineRenderConfig:
    """Top-level offline rendering configuration.

    The default output is a single side-by-side H.264 video. Rendered PNGs,
    RGB-only videos, and point-cloud-only videos are intentionally not part of
    this API so long jobs do not multiply their storage footprint.
    """

    scene: SceneConfig = field(default_factory=SceneConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    reveal_points: bool = True

    def validate(self) -> None:
        self.scene.validate()
        self.camera.validate()
        self.video.validate()

    @classmethod
    def from_yaml(cls, path: str | Path, *, defaults: OfflineRenderConfig | None = None) -> OfflineRenderConfig:
        """Apply fields supplied by the YAML file over the caller's defaults."""
        with Path(path).open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle) or {}
        if not isinstance(values, dict):
            raise ValueError("offline render config must contain a YAML mapping")
        allowed = {"scene", "camera", "video", "reveal_points"}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"unknown offline render config field(s): {unknown}")
        defaults = defaults or cls()
        config = cls(
            scene=replace(defaults.scene, **(values.get("scene") or {})),
            camera=replace(defaults.camera, **(values.get("camera") or {})),
            video=replace(defaults.video, **(values.get("video") or {})),
            reveal_points=bool(values.get("reveal_points", defaults.reveal_points)),
        )
        config.validate()
        return config

    def to_yaml(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(asdict(self), handle, sort_keys=False)
