# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RGB-D unprojection and compact progressive point-scene construction."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from dvlt.viz.offline_render.config import SceneConfig
from dvlt.viz.offline_render.data import RenderSequence


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PointScene:
    """Point cloud sorted by the source frame that first contributes it."""

    points: np.ndarray
    colors: np.ndarray
    frame_ids: np.ndarray
    frame_ptrs: np.ndarray
    camera_to_worlds: np.ndarray
    images: np.ndarray
    scene_scale: float

    @property
    def num_frames(self) -> int:
        return int(self.camera_to_worlds.shape[0])

    def active_points(self, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        pointer = int(self.frame_ptrs[frame_index])
        return self.points[:pointer], self.colors[:pointer]


def _non_sky_masks(sequence: RenderSequence) -> np.ndarray:
    if sequence.non_sky_masks is not None:
        return sequence.non_sky_masks
    from dvlt.util.skyseg import apply_sky_segmentation  # noqa: PLC0415 - optional ONNX dependency

    images = torch.from_numpy(sequence.images).permute(0, 3, 1, 2).float().div_(255.0)
    masks = apply_sky_segmentation(
        np.ones(sequence.depths.shape, dtype=np.float32),
        images,
    )
    return masks > 0.5


def _voxel_keep_first(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0 or len(points) == 0:
        return np.arange(len(points), dtype=np.int64)
    origin = points.min(axis=0)
    coordinates = np.floor((points - origin) / voxel_size).astype(np.int64)
    _, first = np.unique(coordinates, axis=0, return_index=True)
    return np.sort(first)


def build_point_scene(sequence: RenderSequence, config: SceneConfig) -> PointScene:
    """Lift a :class:`RenderSequence` to a progressive world-space cloud."""
    config.validate()
    valid_masks = sequence.valid_masks.copy()
    valid_masks &= np.isfinite(sequence.depths) & (sequence.depths > 0) & (sequence.depths <= config.max_depth)
    if sequence.confidence is not None:
        valid_masks &= np.isfinite(sequence.confidence)
    if config.mask_sky:
        try:
            valid_masks &= _non_sky_masks(sequence)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sky segmentation failed (%s); continuing without a sky mask.", exc)

    confidence_threshold = None
    if sequence.confidence is not None and config.confidence_percentile > 0:
        confidence = sequence.confidence[:, :: config.downsample, :: config.downsample]
        sampled_valid = valid_masks[:, :: config.downsample, :: config.downsample]
        values = confidence[sampled_valid]
        if values.size:
            confidence_threshold = float(np.percentile(values, config.confidence_percentile))

    height, width = sequence.image_hw
    ys, xs = np.mgrid[0 : height : config.downsample, 0 : width : config.downsample]
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    frame_parts: list[np.ndarray] = []

    for frame_index in range(sequence.num_frames):
        if config.keyframes_only_points and sequence.keyframes is not None and not sequence.keyframes[frame_index]:
            continue
        depth = sequence.depths[frame_index, :: config.downsample, :: config.downsample]
        keep = valid_masks[frame_index, :: config.downsample, :: config.downsample]
        if confidence_threshold is not None:
            confidence = sequence.confidence[frame_index, :: config.downsample, :: config.downsample]
            keep &= confidence >= confidence_threshold
        if not np.any(keep):
            continue

        intrinsic = sequence.intrinsics[frame_index]
        z = depth[keep]
        camera_points = np.stack(
            [
                (xs[keep] - intrinsic[0, 2]) * z / intrinsic[0, 0],
                (ys[keep] - intrinsic[1, 2]) * z / intrinsic[1, 1],
                z,
            ],
            axis=-1,
        )
        c2w = sequence.camera_to_worlds[frame_index]
        world_points = camera_points @ c2w[:3, :3].T + c2w[:3, 3]
        colors = sequence.images[frame_index, :: config.downsample, :: config.downsample][keep]
        point_parts.append(world_points.astype(np.float32, copy=False))
        color_parts.append(colors.astype(np.float32) / 255.0)
        frame_parts.append(np.full(len(world_points), frame_index, dtype=np.int32))

    if not point_parts:
        raise ValueError("no valid points remain after depth and confidence filtering")

    points = np.concatenate(point_parts)
    colors = np.concatenate(color_parts)
    frame_ids = np.concatenate(frame_parts)
    del point_parts, color_parts, frame_parts

    voxel_keep = _voxel_keep_first(points, config.voxel_size)
    points = points[voxel_keep]
    colors = colors[voxel_keep]
    frame_ids = frame_ids[voxel_keep]

    if config.max_points > 0 and len(points) > config.max_points:
        rng = np.random.default_rng(0)
        selected = np.sort(rng.choice(len(points), config.max_points, replace=False))
        points = points[selected]
        colors = colors[selected]
        frame_ids = frame_ids[selected]

    order = np.argsort(frame_ids, kind="stable")
    points = np.ascontiguousarray(points[order], dtype=np.float32)
    colors = np.ascontiguousarray(colors[order], dtype=np.float32)
    frame_ids = np.ascontiguousarray(frame_ids[order], dtype=np.int32)
    frame_ptrs = np.searchsorted(frame_ids, np.arange(sequence.num_frames), side="right").astype(np.int64)

    camera_centers = sequence.camera_to_worlds[:, :3, 3]
    scene_scale = max(float(np.linalg.norm(np.ptp(camera_centers, axis=0))), 1e-3)
    return PointScene(
        points=points,
        colors=colors,
        frame_ids=frame_ids,
        frame_ptrs=frame_ptrs,
        camera_to_worlds=sequence.camera_to_worlds,
        images=sequence.images,
        scene_scale=scene_scale,
    )
