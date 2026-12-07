# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-neutral input data for offline rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from dvlt.common.constants import DataField, PredictionField
from dvlt.common.pose import to4x4
from dvlt.util.preprocess import RestoredInference


def _stack_uniform(name: str, arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        raise ValueError(f"{name} must contain at least one frame")
    shapes = {tuple(np.asarray(array).shape) for array in arrays}
    if len(shapes) != 1:
        raise ValueError(
            f"offline video rendering currently requires uniform frame sizes; {name} has shapes {sorted(shapes)}"
        )
    return np.stack(arrays)


@dataclass
class RenderSequence:
    """RGB-D frames and calibrated OpenCV cameras for one sequence.

    All geometry uses OpenCV camera coordinates: +X right, +Y down, +Z
    forward. ``camera_to_worlds`` is homogeneous ``(S, 4, 4)``.
    """

    images: np.ndarray
    depths: np.ndarray
    camera_to_worlds: np.ndarray
    intrinsics: np.ndarray
    valid_masks: np.ndarray
    non_sky_masks: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    keyframes: Optional[np.ndarray] = None
    source_fps: Optional[float] = None
    source_frame_indices: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.images = np.asarray(self.images)
        self.depths = np.asarray(self.depths, dtype=np.float32)
        self.camera_to_worlds = np.asarray(self.camera_to_worlds, dtype=np.float32)
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float32)
        self.valid_masks = np.asarray(self.valid_masks, dtype=bool)
        if self.non_sky_masks is not None:
            self.non_sky_masks = np.asarray(self.non_sky_masks, dtype=bool)
        if self.confidence is not None:
            self.confidence = np.asarray(self.confidence, dtype=np.float32)
        if self.keyframes is not None:
            self.keyframes = np.asarray(self.keyframes, dtype=bool)
        if self.source_frame_indices is not None:
            self.source_frame_indices = np.asarray(self.source_frame_indices, dtype=np.int64)
        self.validate()

    @property
    def num_frames(self) -> int:
        return int(self.images.shape[0])

    @property
    def image_hw(self) -> tuple[int, int]:
        return int(self.images.shape[1]), int(self.images.shape[2])

    def validate(self) -> None:
        if self.images.ndim != 4 or self.images.shape[-1] != 3:
            raise ValueError(f"images must have shape (S, H, W, 3), got {self.images.shape}")
        if self.images.dtype != np.uint8:
            raise ValueError(f"images must be uint8, got {self.images.dtype}")
        expected_hw = self.images.shape[:3]
        if self.depths.shape != expected_hw:
            raise ValueError(f"depths must have shape {expected_hw}, got {self.depths.shape}")
        if self.valid_masks.shape != expected_hw:
            raise ValueError(f"valid_masks must have shape {expected_hw}, got {self.valid_masks.shape}")
        if self.non_sky_masks is not None and self.non_sky_masks.shape != expected_hw:
            raise ValueError(f"non_sky_masks must have shape {expected_hw}, got {self.non_sky_masks.shape}")
        if self.camera_to_worlds.shape != (self.num_frames, 4, 4):
            raise ValueError(
                f"camera_to_worlds must have shape ({self.num_frames}, 4, 4), got {self.camera_to_worlds.shape}"
            )
        if self.intrinsics.shape != (self.num_frames, 3, 3):
            raise ValueError(f"intrinsics must have shape ({self.num_frames}, 3, 3), got {self.intrinsics.shape}")
        if self.confidence is not None and self.confidence.shape != expected_hw:
            raise ValueError(f"confidence must have shape {expected_hw}, got {self.confidence.shape}")
        if self.keyframes is not None and self.keyframes.shape != (self.num_frames,):
            raise ValueError(f"keyframes must have shape ({self.num_frames},), got {self.keyframes.shape}")
        if self.source_fps is not None and self.source_fps <= 0:
            raise ValueError("source_fps must be positive when provided")
        if self.source_frame_indices is not None:
            if self.source_frame_indices.shape != (self.num_frames,):
                raise ValueError(
                    f"source_frame_indices must have shape ({self.num_frames},), got {self.source_frame_indices.shape}"
                )
            if np.any(self.source_frame_indices < 0) or np.any(np.diff(self.source_frame_indices) <= 0):
                raise ValueError("source_frame_indices must be non-negative and strictly increasing")
        if not np.isfinite(self.camera_to_worlds).all() or not np.isfinite(self.intrinsics).all():
            raise ValueError("camera matrices must contain only finite values")
        if np.any(self.intrinsics[:, 0, 0] <= 0) or np.any(self.intrinsics[:, 1, 1] <= 0):
            raise ValueError("camera focal lengths must be positive")

    @classmethod
    def from_restored(
        cls,
        restored: RestoredInference,
        *,
        source_fps: Optional[float] = None,
        keyframes: Optional[np.ndarray] = None,
        source_frame_indices: Optional[np.ndarray] = None,
        non_sky_masks: Optional[np.ndarray] = None,
    ) -> "RenderSequence":
        """Create a render sequence in DVLT's display-aligned world gauge."""
        cameras = restored.cameras_for_display()
        c2ws = to4x4(cameras.camera_to_worlds).detach().float().cpu().numpy()
        intrinsics = cameras.get_intrinsics_matrices().detach().float().cpu().numpy()
        confidence = None
        if restored.depth_confidence is not None:
            confidence = _stack_uniform("depth confidence", restored.depth_confidence).astype(np.float32, copy=False)
        return cls(
            images=_stack_uniform("images", restored.images).astype(np.uint8, copy=False),
            depths=_stack_uniform("depths", restored.depths).astype(np.float32, copy=False),
            camera_to_worlds=c2ws,
            intrinsics=intrinsics,
            valid_masks=_stack_uniform("valid masks", restored.valid_masks).astype(bool, copy=False),
            non_sky_masks=non_sky_masks,
            confidence=confidence,
            keyframes=keyframes,
            source_fps=source_fps,
            source_frame_indices=source_frame_indices,
        )

    @classmethod
    def from_predictions(
        cls,
        predictions: dict,
        batch: dict,
        *,
        source_fps: Optional[float] = None,
        keyframes: Optional[np.ndarray] = None,
        source_frame_indices: Optional[np.ndarray] = None,
        non_sky_masks: Optional[np.ndarray] = None,
    ) -> "RenderSequence":
        """Adapt a same-resolution baseline prediction without restoration."""
        image_tensor = batch[DataField.IMAGES][0].detach().float().cpu()
        images_float = image_tensor.permute(0, 2, 3, 1).numpy()
        images = np.clip(images_float * 255.0, 0, 255).astype(np.uint8)
        depths = predictions[PredictionField.DEPTHS][0].detach().float().cpu().numpy()
        cameras = predictions[PredictionField.CAMERAS][0]
        c2ws = to4x4(cameras.camera_to_worlds).detach().float().cpu().numpy()
        intrinsics = cameras.get_intrinsics_matrices().detach().float().cpu().numpy()
        valid_masks = np.isfinite(depths) & (depths > 0)
        pad_mask = batch.get("gradio_valid_pixels")
        if pad_mask is not None:
            valid_masks &= pad_mask[0].detach().cpu().numpy().astype(bool)

        confidence_tensor = predictions.get(PredictionField.DEPTHS_CONF)
        if confidence_tensor is None:
            confidence_tensor = predictions.get(PredictionField.WORLD_POINTS_DIRECT_CONF)
        confidence = None
        if confidence_tensor is not None:
            confidence = confidence_tensor[0].detach().float().cpu().numpy()
            if confidence.ndim == 4 and confidence.shape[-1] == 1:
                confidence = confidence[..., 0]

        return cls(
            images=images,
            depths=depths,
            camera_to_worlds=c2ws,
            intrinsics=intrinsics,
            valid_masks=valid_masks,
            non_sky_masks=non_sky_masks,
            confidence=confidence,
            keyframes=keyframes,
            source_fps=source_fps,
            source_frame_indices=source_frame_indices,
        )

    def save(self, path: str | Path) -> None:
        """Save an optional re-render bundle.

        This is deliberately opt-in: RGB-D bundles can be much larger than
        the final H.264 video, and the in-memory inference path does not need
        one.
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "images": self.images,
            "depths": self.depths,
            "camera_to_worlds": self.camera_to_worlds,
            "intrinsics": self.intrinsics,
            "valid_masks": self.valid_masks,
        }
        if self.confidence is not None:
            payload["confidence"] = self.confidence
        if self.non_sky_masks is not None:
            payload["non_sky_masks"] = self.non_sky_masks
        if self.keyframes is not None:
            payload["keyframes"] = self.keyframes
        if self.source_fps is not None:
            payload["source_fps"] = np.asarray(self.source_fps, dtype=np.float32)
        if self.source_frame_indices is not None:
            payload["source_frame_indices"] = self.source_frame_indices
        np.savez_compressed(output_path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "RenderSequence":
        """Load a bundle created by :meth:`save` without pickle support."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                images=data["images"],
                depths=data["depths"],
                camera_to_worlds=data["camera_to_worlds"],
                intrinsics=data["intrinsics"],
                valid_masks=data["valid_masks"],
                non_sky_masks=data["non_sky_masks"] if "non_sky_masks" in data.files else None,
                confidence=data["confidence"] if "confidence" in data.files else None,
                keyframes=data["keyframes"] if "keyframes" in data.files else None,
                source_fps=float(data["source_fps"]) if "source_fps" in data.files else None,
                source_frame_indices=(data["source_frame_indices"] if "source_frame_indices" in data.files else None),
            )
