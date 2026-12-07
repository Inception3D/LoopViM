# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Readers for STream3R/CUT3R processed training data.

These classes intentionally only read the on-disk CUT3R-style folders. They do
not import STream3R code or consume STream3R pickle caches.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import pickle
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, List

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from safetensors.numpy import load_file

from dvlt.data.datasets.util import rank_views_by_pose_similarity

from . import CameraModel, DataField, DatasetMetadata, DataSource, DepthType
from .base import BaseDataset


logger = logging.getLogger(__name__)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
SCANNET_CAMERA_CACHE_FILENAME = "dvlt_camera_cache.npz"
SCANNET_CAMERA_CACHE_VERSION = 1
SCANNET_POSE_NEIGHBOR_CACHE_MAX_NEIGHBORS = 360
SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME = "dvlt_pose_neighbors_top360.npy"
SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME = "dvlt_pose_neighbors_top360.json"
SCANNET_POSE_NEIGHBOR_CACHE_VERSION = 1
SCANNET_FAST_ASSET_CACHE_DATA_FILENAME = "dvlt_fast_assets_lz4_v1.bin"
SCANNET_FAST_ASSET_CACHE_INDEX_FILENAME = "dvlt_fast_assets_lz4_v1.npz"
SCANNET_FAST_ASSET_CACHE_VERSION = 1
_SCANNET_FRAME_EXECUTORS: dict[tuple[int, int], ThreadPoolExecutor] = {}


def _scannet_frame_executor(num_workers: int) -> ThreadPoolExecutor:
    key = (os.getpid(), num_workers)
    executor = _SCANNET_FRAME_EXECUTORS.get(key)
    if executor is None:
        executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix=f"dvlt-scannet-{os.getpid()}")
        _SCANNET_FRAME_EXECUTORS[key] = executor
    return executor


@dataclass(frozen=True)
class _FrameInfo:
    rgb_path: Path
    depth_path: Path
    cam_path: Path | None = None
    sky_mask_path: Path | None = None
    outlier_mask_path: Path | None = None
    intrinsic: np.ndarray | None = None
    pose: np.ndarray | None = None
    metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class _SequenceInfo:
    key: str
    root: Path
    required_dirs: dict[str, object]


@dataclass(frozen=True)
class _MapFreeH5Index:
    cache_path: Path
    scene_idx_by_name: dict[str, int]
    sceneids: np.ndarray
    scope: np.ndarray
    dense_ids_by_group: np.ndarray
    groups_len: int


@dataclass(frozen=True)
class _CameraCache:
    frame_names: tuple[str, ...]
    intrinsics: np.ndarray
    poses: np.ndarray


@dataclass
class _ScanNetFastAssetCache:
    data_path: Path
    frame_index_by_name: dict[str, int]
    rgb_offsets: np.ndarray
    rgb_lengths: np.ndarray
    depth_offsets: np.ndarray
    depth_lengths: np.ndarray
    heights: np.ndarray
    widths: np.ndarray
    fd: int

    def close(self) -> None:
        os.close(self.fd)


class _Stream3RCut3RBase(BaseDataset):
    """Common implementation for single-view CUT3R-style trajectory folders."""

    _cam_intrinsic_key: str
    _cam_pose_key = "pose"
    _has_background_mask: bool
    _depth_scale = 1.0
    _depth_percentile: float | None = None
    _max_depth: float | None = None
    _invalid_depth_ge: float | None = None

    def __init__(self, data_root: str, split: str = "train", validate_counts: bool = True) -> None:
        super().__init__()
        self.data_root = Path(data_root).expanduser()
        self.split = split
        self.validate_counts = validate_counts
        self._train_asset_cache = None
        self._frames_cache: dict[int, tuple[_FrameInfo, ...]] = {}
        self._covisibility_cache: dict[int, tuple[np.ndarray, ...]] = {}
        if not self.data_root.exists():
            raise FileNotFoundError(f"STream3R/CUT3R data root does not exist: {self.data_root}")
        self.sequences = self._discover_sequences()
        if not self.sequences:
            raise RuntimeError(f"No valid STream3R/CUT3R sequences found under {self.data_root}")
        logger.info("%s: discovered %d sequences under %s", type(self).__name__, len(self.sequences), self.data_root)

    def _asset_bytes(self, path: Path) -> bytes:
        return path.read_bytes()

    def _load_numpy(self, path: Path, *, allow_pickle: bool = False):
        return np.load(path, allow_pickle=allow_pickle)

    def _load_rgb(self, path: Path) -> torch.Tensor:
        return _load_rgb_tensor(path)

    def _load_mask_asset(self, path: Path) -> np.ndarray:
        return _load_mask(path)

    def _load_depth_png_asset(self, path: Path) -> np.ndarray:
        return _load_depth_png(path)

    def _discover_sequences(self) -> list[_SequenceInfo]:
        raise NotImplementedError

    def get_dataset_metadata(self) -> DatasetMetadata:
        raise NotImplementedError

    def available_data_fields(self) -> List[DataField]:
        fields = [
            DataField.KEY,
            DataField.IMAGE_RGB,
            DataField.DEPTH,
            DataField.CAMERA_C2W_TRANSFORM,
            DataField.CAMERA_INTRINSICS,
            DataField.CAMERA_MODEL,
        ]
        if self._has_background_mask:
            fields.append(DataField.BACKGROUND_MASK)
        return fields

    def num_videos(self) -> int:
        return len(self.sequences)

    def num_views(self, video_idx: int) -> int:
        self._check_video_idx(video_idx)
        return 1

    def num_frames(self, video_idx: int, view_idx: int = 0) -> int:
        self._check_video_idx(video_idx)
        self._check_view_idx(view_idx)
        return len(self._sequence_frames(video_idx))

    def read_video_metadata(self, video_idx: int) -> dict[str, object]:
        self._check_video_idx(video_idx)
        sequence = self.sequences[video_idx]
        return {"key": sequence.key, "root": str(sequence.root)}

    def sample_covisible_frame_idxs(
        self,
        video_idx: int,
        start_idx: int,
        total_ids: int,
        *,
        full_seq_num: int | None = None,
        view_sampling: str = "random",
        window_size: int | None = None,
        window_size_ratio: float | None = None,
    ) -> np.ndarray:
        self._check_video_idx(video_idx)
        if full_seq_num is None:
            full_seq_num = self.num_frames(video_idx)
        neighbors = self._covisibility_neighbors(video_idx, start_idx)
        if not _has_valid_covisible_neighbor(neighbors, start_idx, full_seq_num):
            candidate_order = np.random.permutation(full_seq_num)
            for candidate_idx in candidate_order[: min(full_seq_num, 64)]:
                candidate_neighbors = self._covisibility_neighbors(video_idx, int(candidate_idx))
                if _has_valid_covisible_neighbor(candidate_neighbors, int(candidate_idx), full_seq_num):
                    start_idx = int(candidate_idx)
                    neighbors = candidate_neighbors
                    break
        return _sample_covisible_indices(
            start_idx=start_idx,
            total_ids=total_ids,
            full_seq_num=full_seq_num,
            neighbors=neighbors,
            view_sampling=view_sampling,
            window_size=window_size,
            window_size_ratio=window_size_ratio,
        )

    def _covisibility_neighbors(self, video_idx: int, start_idx: int) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__} does not provide covisibility metadata")

    def _check_video_idx(self, video_idx: int) -> None:
        if video_idx < 0 or video_idx >= len(self.sequences):
            raise IndexError(f"video_idx={video_idx} is out of range for {len(self.sequences)} sequences")

    def _check_view_idx(self, view_idx: int) -> None:
        if view_idx != 0:
            raise IndexError("STream3R/CUT3R readers expose exactly one view per sequence")

    def _read_data(
        self, video_idx: int, frame_idxs: List[int], view_idxs: List[int], data_fields: List[DataField]
    ) -> dict[DataField, object]:
        self._check_video_idx(video_idx)
        for view_idx in view_idxs:
            self._check_view_idx(view_idx)
        sequence = self.sequences[video_idx]
        frame_infos = []
        sequence_frames = self._sequence_frames(video_idx)
        for frame_idx in frame_idxs:
            if frame_idx < 0 or frame_idx >= len(sequence_frames):
                raise IndexError(
                    f"frame_idx={frame_idx} is out of range for sequence {sequence.key} with {len(sequence_frames)} frames"
                )
            frame_infos.append(sequence_frames[frame_idx])
        out: dict[DataField, object] = {DataField.KEY: sequence.key}
        needs_camera = DataField.CAMERA_C2W_TRANSFORM in data_fields or DataField.CAMERA_INTRINSICS in data_fields
        cameras = [self._load_camera(frame) for frame in frame_infos] if needs_camera else []
        needs_rgb = DataField.IMAGE_RGB in data_fields
        needs_depth = DataField.DEPTH in data_fields
        rgb_frames, depth_frames = self._load_frame_assets(frame_infos, needs_rgb=needs_rgb, needs_depth=needs_depth)
        if needs_rgb:
            out[DataField.IMAGE_RGB] = _stack_if_same_shape(rgb_frames)
        if needs_depth:
            out[DataField.DEPTH] = _stack_if_same_shape([torch.from_numpy(depth) for depth in depth_frames])
        if DataField.CAMERA_C2W_TRANSFORM in data_fields:
            out[DataField.CAMERA_C2W_TRANSFORM] = torch.stack([torch.from_numpy(pose) for _, pose in cameras])
        if DataField.CAMERA_INTRINSICS in data_fields:
            out[DataField.CAMERA_INTRINSICS] = torch.stack(
                [torch.from_numpy(_intrinsics_to_vector(intrinsic)) for intrinsic, _ in cameras]
            )
        if DataField.CAMERA_MODEL in data_fields:
            out[DataField.CAMERA_MODEL] = torch.full((len(frame_infos),), CameraModel.PINHOLE.value, dtype=torch.uint8)
        if DataField.BACKGROUND_MASK in data_fields:
            out[DataField.BACKGROUND_MASK] = _stack_if_same_shape(
                [torch.from_numpy(self._load_background_mask(frame)) for frame in frame_infos]
            )
        return out

    def _load_frame_assets(
        self, frame_infos: list[_FrameInfo], *, needs_rgb: bool, needs_depth: bool
    ) -> tuple[list[torch.Tensor], list[np.ndarray]]:
        rgb_frames = [self._load_rgb_frame(frame) for frame in frame_infos] if needs_rgb else []
        depth_frames = [self._load_depth(frame) for frame in frame_infos] if needs_depth else []
        return (rgb_frames, depth_frames)

    def _load_rgb_frame(self, frame: _FrameInfo) -> torch.Tensor:
        return self._load_rgb(frame.rgb_path)

    def _load_camera(self, frame: _FrameInfo) -> tuple[np.ndarray, np.ndarray]:
        if frame.intrinsic is not None and frame.pose is not None:
            intrinsic = np.asarray(frame.intrinsic, dtype=np.float32)
            pose = np.asarray(frame.pose, dtype=np.float32)
        else:
            if frame.cam_path is None:
                raise ValueError(f"Frame {frame.rgb_path} does not have camera metadata")
            if frame.cam_path.suffix == ".safetensor":
                cam_data = load_file(frame.cam_path)
                intrinsic = np.asarray(cam_data[self._cam_intrinsic_key], dtype=np.float32)
                pose = np.asarray(cam_data[self._cam_pose_key], dtype=np.float32)
            else:
                with self._load_numpy(frame.cam_path) as cam_data:
                    intrinsic = np.asarray(cam_data[self._cam_intrinsic_key], dtype=np.float32)
                    pose = np.asarray(cam_data[self._cam_pose_key], dtype=np.float32)
        if intrinsic.shape != (3, 3):
            raise ValueError(f"Expected 3x3 intrinsics in {frame.cam_path}, got {intrinsic.shape}")
        if pose.shape != (4, 4):
            raise ValueError(f"Expected 4x4 pose in {frame.cam_path}, got {pose.shape}")
        return (intrinsic, pose)

    def _load_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._process_raw_depth(frame, self._load_raw_depth(frame))

    def _process_raw_depth(self, frame: _FrameInfo, raw_depth: np.ndarray) -> np.ndarray:
        depth = np.asarray(raw_depth, dtype=np.float32)
        if depth.ndim != 2:
            raise ValueError(f"Expected 2D depth map in {frame.depth_path}, got {depth.shape}")
        depth = depth.copy()
        depth *= self._depth_scale
        if frame.sky_mask_path is not None:
            depth[self._load_mask_asset(frame.sky_mask_path)] = 0.0
        if frame.outlier_mask_path is not None:
            depth[self._load_mask_asset(frame.outlier_mask_path)] = 0.0
        if self._invalid_depth_ge is not None:
            depth[depth >= self._invalid_depth_ge] = 0.0
        if self._max_depth is not None:
            depth[depth > self._max_depth] = 0.0
        depth[~np.isfinite(depth) | (depth < 0.0)] = 0.0
        if self._depth_percentile is not None and np.any(depth > 0.0):
            threshold = np.percentile(depth[depth > 0.0], self._depth_percentile)
            depth[depth > threshold] = 0.0
        return depth

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._load_numpy(frame.depth_path)

    def _load_background_mask(self, frame: _FrameInfo) -> np.ndarray:
        if frame.sky_mask_path is None:
            return np.zeros_like(np.asarray(self._load_numpy(frame.depth_path)), dtype=bool)
        return self._load_mask_asset(frame.sky_mask_path)

    def _build_sequence(self, key: str, root: Path, required_dirs: dict[str, Path]) -> _SequenceInfo | None:
        missing_dirs = [name for name, path in required_dirs.items() if not path.is_dir()]
        if missing_dirs:
            message = f"Skipping {root}: missing directories {missing_dirs}"
            if self.validate_counts:
                logger.warning(message)
                return None
            raise FileNotFoundError(message)
        return _SequenceInfo(key=key, root=root, required_dirs=required_dirs)

    def _sequence_frames(self, video_idx: int) -> tuple[_FrameInfo, ...]:
        if video_idx not in self._frames_cache:
            sequence = self.sequences[video_idx]
            self._frames_cache[video_idx] = self._build_frame_index(sequence)
        return self._frames_cache[video_idx]

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        required_dirs = sequence.required_dirs
        rgb_dir = required_dirs["rgb"]
        depth_dir = required_dirs["depth"]
        cam_dir = required_dirs["cam"]
        sky_mask_dir = required_dirs.get("sky_mask")
        outlier_mask_dir = required_dirs.get("outlier_mask")
        frames: list[_FrameInfo] = []
        for rgb_path in _iter_image_files(rgb_dir):
            stem = rgb_path.stem
            depth_path = depth_dir / f"{stem}.npy"
            cam_path = cam_dir / f"{stem}.npz"
            sky_mask_path = sky_mask_dir / rgb_path.name if sky_mask_dir is not None else None
            outlier_mask_path = outlier_mask_dir / rgb_path.name if outlier_mask_dir is not None else None
            required_files = [depth_path, cam_path]
            if sky_mask_path is not None:
                required_files.append(sky_mask_path)
            if outlier_mask_path is not None:
                required_files.append(outlier_mask_path)
            missing_files = [str(path) for path in required_files if not path.is_file()]
            if missing_files:
                message = f"Skipping frame {rgb_path}: missing paired files {missing_files}"
                if self.validate_counts:
                    logger.warning(message)
                    continue
                raise FileNotFoundError(message)
            frames.append(
                _FrameInfo(
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    cam_path=cam_path,
                    sky_mask_path=sky_mask_path,
                    outlier_mask_path=outlier_mask_path,
                )
            )
        if not frames:
            message = f"No complete frames found in {sequence.root}"
            raise RuntimeError(message)
        return tuple(frames)

    def _build_paired_frame_index(
        self,
        sequence: _SequenceInfo,
        *,
        image_dir_name: str,
        depth_dir_name: str,
        cam_dir_name: str,
        image_suffixes: tuple[str, ...],
        depth_suffix: str,
        cam_suffix: str,
    ) -> tuple[_FrameInfo, ...]:
        image_dir = sequence.root / image_dir_name
        depth_dir = sequence.root / depth_dir_name
        cam_dir = sequence.root / cam_dir_name
        frames: list[_FrameInfo] = []
        for image_path in sorted(
            (child for child in image_dir.iterdir() if child.is_file() and child.suffix in image_suffixes)
        ):
            stem = image_path.stem
            depth_path = depth_dir / f"{stem}{depth_suffix}"
            cam_path = cam_dir / f"{stem}{cam_suffix}"
            if self.validate_counts and (not depth_path.is_file() or not cam_path.is_file()):
                logger.warning("Skipping frame %s: missing depth or camera", image_path)
                continue
            frames.append(_FrameInfo(rgb_path=image_path, depth_path=depth_path, cam_path=cam_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)


class Stream3RDL3DV(_Stream3RCut3RBase):
    """CUT3R/STream3R DL3DV reader for ``processed_dl3dv_ours`` folders."""

    _cam_intrinsic_key = "intrinsic"
    _has_background_mask = True

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=True,
            depth_type=None,
            is_metric_scale=False,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences: list[_SequenceInfo] = []
        for dense_dir in sorted(self.data_root.glob("*/*/dense")):
            if not dense_dir.is_dir():
                continue
            key = dense_dir.parent.relative_to(self.data_root).as_posix()
            sequence = self._build_sequence(
                key=key,
                root=dense_dir,
                required_dirs={
                    "rgb": dense_dir / "rgb",
                    "depth": dense_dir / "depth",
                    "cam": dense_dir / "cam",
                    "sky_mask": dense_dir / "sky_mask",
                    "outlier_mask": dense_dir / "outlier_mask",
                },
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences


class Stream3RSpring(_Stream3RCut3RBase):
    """CUT3R/STream3R Spring reader for ``processed_spring`` folders."""

    _cam_intrinsic_key = "intrinsics"
    _has_background_mask = False

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences: list[_SequenceInfo] = []
        for scene_dir in sorted((path for path in self.data_root.iterdir() if path.is_dir())):
            key = scene_dir.relative_to(self.data_root).as_posix()
            sequence = self._build_sequence(
                key=key,
                root=scene_dir,
                required_dirs={"rgb": scene_dir / "rgb", "depth": scene_dir / "depth", "cam": scene_dir / "cam"},
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences


class Stream3RMVSSynth(_Stream3RCut3RBase):
    """CUT3R/STream3R MVS-Synth reader."""

    _cam_intrinsic_key = "intrinsics"
    _has_background_mask = False
    _depth_percentile = 98
    _max_depth = 1000.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=None,
            is_metric_scale=False,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for scene_dir in sorted((path for path in self.data_root.iterdir() if path.is_dir())):
            sequence = self._build_sequence(
                key=scene_dir.relative_to(self.data_root).as_posix(),
                root=scene_dir,
                required_dirs={"rgb": scene_dir / "rgb", "depth": scene_dir / "depth", "cam": scene_dir / "cam"},
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences


class Stream3RMapFree(_Stream3RCut3RBase):
    """CUT3R/STream3R MapFree reader using each dense split as one sequence."""

    _cam_intrinsic_key = "intrinsic"
    _has_background_mask = True
    _depth_percentile = 98
    _max_depth = 400.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._mapfree_h5_index: _MapFreeH5Index | None = None
        self._mapfree_h5_group_cache: dict[int, dict[int, int]] = {}
        self._mapfree_local_frame_cache: dict[int, dict[int, int]] = {}
        cached_h5 = None
        self._mapfree_h5_path = cached_h5 or self.data_root / "cached_metadata_50_col_only.h5"

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=True,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for dense_dir in sorted(self.data_root.glob("*/dense*")):
            if not dense_dir.is_dir():
                continue
            sequence = self._build_sequence(
                key=dense_dir.relative_to(self.data_root).as_posix(),
                root=dense_dir,
                required_dirs={
                    "rgb": dense_dir / "rgb",
                    "depth": dense_dir / "depth",
                    "cam": dense_dir / "cam",
                    "sky_mask": dense_dir / "sky_mask",
                },
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = super()._build_frame_index(sequence)
        dense_id = _parse_mapfree_dense_id(sequence.root.name)
        return tuple(
            (
                replace(frame, metadata={"dense_id": dense_id, "frame_id": _frame_stem_to_int(frame.rgb_path.stem)})
                for frame in frames
            )
        )

    def _covisibility_neighbors(self, video_idx: int, start_idx: int) -> np.ndarray:
        if self._mapfree_h5_path.is_file():
            return self._covisibility_neighbors_from_h5(video_idx, start_idx)
        if video_idx not in self._covisibility_cache:
            self._covisibility_cache[video_idx] = self._build_covisibility_graph_from_pickle(video_idx)
        return self._covisibility_cache[video_idx][start_idx]

    def _mapfree_index(self) -> _MapFreeH5Index:
        if self._mapfree_h5_index is not None:
            return self._mapfree_h5_index
        cache_path = self._mapfree_h5_path
        with h5py.File(cache_path, "r") as h5f:
            scenes_raw = h5f["scenes"][:]
            scene_names = [scene.decode("utf-8") if isinstance(scene, bytes) else str(scene) for scene in scenes_raw]
            sceneids = np.asarray(h5f["sceneids"][:], dtype=np.int32)
            id_ranges = np.asarray(h5f["id_ranges"][:], dtype=np.int64)
            scope = np.asarray(h5f["scope"][:], dtype=np.int64)
            images = np.asarray(h5f["images"][:], dtype=np.int64)
            groups_len = int(h5f["groups"].shape[0])
        dense_ids_by_group = images[id_ranges[:, 0], 0].astype(np.int16, copy=False)
        self._mapfree_h5_index = _MapFreeH5Index(
            cache_path=cache_path,
            scene_idx_by_name={scene: idx for idx, scene in enumerate(scene_names)},
            sceneids=sceneids,
            scope=scope,
            dense_ids_by_group=dense_ids_by_group,
            groups_len=groups_len,
        )
        return self._mapfree_h5_index

    def _mapfree_local_frame_ids(self, video_idx: int) -> dict[int, int]:
        if video_idx not in self._mapfree_local_frame_cache:
            frames = self._sequence_frames(video_idx)
            self._mapfree_local_frame_cache[video_idx] = {
                int(frame.metadata["frame_id"]): local_idx
                for local_idx, frame in enumerate(frames)
                if frame.metadata is not None
            }
        return self._mapfree_local_frame_cache[video_idx]

    def _mapfree_group_indices(self, video_idx: int) -> dict[int, int]:
        if video_idx in self._mapfree_h5_group_cache:
            return self._mapfree_h5_group_cache[video_idx]
        index = self._mapfree_index()
        sequence = self.sequences[video_idx]
        scene_name = sequence.root.parent.name
        scene_idx = index.scene_idx_by_name.get(scene_name)
        if scene_idx is None:
            self._mapfree_h5_group_cache[video_idx] = {}
            return self._mapfree_h5_group_cache[video_idx]
        dense_id = _parse_mapfree_dense_id(sequence.root.name)
        group_indices = np.flatnonzero((index.sceneids == scene_idx) & (index.dense_ids_by_group == dense_id))
        local_by_frame_id = self._mapfree_local_frame_ids(video_idx)
        by_frame_id: dict[int, int] = {}
        with h5py.File(index.cache_path, "r") as h5f:
            groups = h5f["groups"]
            for group_idx in group_indices:
                ref_dense_id, ref_frame_id = groups[index.scope[group_idx], :2]
                if int(ref_dense_id) != dense_id:
                    continue
                ref_frame_id = int(ref_frame_id)
                if ref_frame_id in local_by_frame_id:
                    by_frame_id[ref_frame_id] = int(group_idx)
        self._mapfree_h5_group_cache[video_idx] = by_frame_id
        return by_frame_id

    def _covisibility_neighbors_from_h5(self, video_idx: int, start_idx: int) -> np.ndarray:
        frames = self._sequence_frames(video_idx)
        if start_idx < 0 or start_idx >= len(frames):
            raise IndexError(f"start_idx={start_idx} is out of range for {len(frames)} frames")
        frame = frames[start_idx]
        if frame.metadata is None:
            return np.empty((0, 2), dtype=np.float32)
        dense_id = int(frame.metadata["dense_id"])
        frame_id = int(frame.metadata["frame_id"])
        group_idx = self._mapfree_group_indices(video_idx).get(frame_id)
        if group_idx is None:
            return np.empty((0, 2), dtype=np.float32)
        index = self._mapfree_index()
        start = int(index.scope[group_idx])
        end = int(index.scope[group_idx + 1]) if group_idx + 1 < len(index.scope) else index.groups_len
        local_by_frame_id = self._mapfree_local_frame_ids(video_idx)
        with h5py.File(index.cache_path, "r") as h5f:
            group = np.asarray(h5f["groups"][start:end], dtype=np.float32)
        neighbors = []
        for neighbor_dense_id, neighbor_frame_id, score in group:
            if int(neighbor_dense_id) != dense_id:
                continue
            local_idx = local_by_frame_id.get(int(neighbor_frame_id))
            if local_idx is not None and local_idx != start_idx:
                neighbors.append((local_idx, float(score)))
        return _sorted_neighbor_array(neighbors)

    def _build_covisibility_graph_from_pickle(self, video_idx: int) -> tuple[np.ndarray, ...]:
        sequence = self.sequences[video_idx]
        metadata_path = sequence.root.parent / "metadata.pkl"
        if not metadata_path.is_file():
            return tuple((np.empty((0, 2), dtype=np.float32) for _ in self._sequence_frames(video_idx)))
        with metadata_path.open("rb") as f:
            raw_metadata = pickle.load(f)
        frames = self._sequence_frames(video_idx)
        local_by_key = {
            (int(frame.metadata["dense_id"]), int(frame.metadata["frame_id"])): local_idx
            for local_idx, frame in enumerate(frames)
            if frame.metadata is not None
        }
        graph: list[np.ndarray] = []
        for frame in frames:
            if frame.metadata is None:
                graph.append(np.empty((0, 2), dtype=np.float32))
                continue
            dense_id = int(frame.metadata["dense_id"])
            frame_id = int(frame.metadata["frame_id"])
            entries = raw_metadata.get((np.uint32(dense_id), np.uint32(frame_id)))
            if entries is None:
                entries = raw_metadata.get((dense_id, frame_id), [])
            neighbors: list[tuple[int, float]] = []
            for neighbor_key, score in entries:
                neighbor_dense_id = int(neighbor_key[0])
                neighbor_frame_id = int(neighbor_key[1])
                local_idx = local_by_key.get((neighbor_dense_id, neighbor_frame_id))
                if local_idx is not None:
                    neighbors.append((local_idx, float(score)))
            graph.append(_sorted_neighbor_array(neighbors))
        return tuple(graph)


class Stream3RScanNet(_Stream3RCut3RBase):
    """CUT3R/STream3R ScanNet reader."""

    _cam_intrinsic_key = "intrinsics"
    _has_background_mask = False
    _depth_scale = 1.0 / 1000.0
    _pose_neighbor_cache_limit = 32
    _fast_asset_cache_limit = 32

    def __init__(
        self, *args, scannet_fast_asset_cache_mode: str = "off", scannet_frame_decode_workers: int = 1, **kwargs
    ) -> None:
        if scannet_fast_asset_cache_mode not in {"off", "auto", "readonly"}:
            raise ValueError(
                f"scannet_fast_asset_cache_mode must be one of ['auto', 'off', 'readonly'], got {scannet_fast_asset_cache_mode!r}"
            )
        if (
            isinstance(scannet_frame_decode_workers, bool)
            or not isinstance(scannet_frame_decode_workers, int)
            or scannet_frame_decode_workers < 1
        ):
            raise ValueError(
                f"scannet_frame_decode_workers must be a positive integer, got {scannet_frame_decode_workers!r}"
            )
        self.scannet_fast_asset_cache_mode = scannet_fast_asset_cache_mode
        self.scannet_frame_decode_workers = int(scannet_frame_decode_workers)
        super().__init__(*args, **kwargs)
        if self.scannet_fast_asset_cache_mode == "readonly":
            missing = [
                sequence.root
                for sequence in self.sequences
                if not (sequence.root / SCANNET_FAST_ASSET_CACHE_DATA_FILENAME).is_file()
                or not (sequence.root / SCANNET_FAST_ASSET_CACHE_INDEX_FILENAME).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"ScanNet readonly fast-asset cache is missing for {len(missing)}/{len(self.sequences)} scenes; first missing scene: {missing[0]}"
                )

    def pose_ranked_frame_idxs(self, video_idx: int, start_idx: int, *, limit: int) -> np.ndarray | None:
        """Return a precomputed pose-ranked prefix, or ``None`` for the legacy path."""
        self._check_video_idx(video_idx)
        frame_count = self.num_frames(video_idx)
        if start_idx < 0 or start_idx >= frame_count:
            raise IndexError(f"start_idx={start_idx} is out of range for {frame_count} ScanNet frames")
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if limit == 0:
            return np.empty(0, dtype=np.int32)
        cache = self._pose_neighbor_cache(video_idx)
        if cache is None or limit > cache.shape[1]:
            return None
        return np.asarray(cache[start_idx, :limit], dtype=np.int64)

    def _pose_neighbor_cache(self, video_idx: int) -> np.ndarray | None:
        caches = getattr(self, "_pose_neighbor_caches", None)
        if caches is None:
            caches = OrderedDict()
            self._pose_neighbor_caches = caches
        if video_idx in caches:
            cache = caches.pop(video_idx)
            caches[video_idx] = cache
            return cache
        sequence = self.sequences[video_idx]
        data_path = sequence.root / SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME
        metadata_path = sequence.root / SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME
        if not data_path.is_file() or not metadata_path.is_file():
            return None
        frames = self._sequence_frames(video_idx)
        try:
            metadata = json.loads(metadata_path.read_text())
            expected_hash = _frame_names_sha256((frame.rgb_path.stem for frame in frames))
            if int(metadata["version"]) != SCANNET_POSE_NEIGHBOR_CACHE_VERSION:
                raise ValueError(f"unsupported version {metadata['version']}")
            if int(metadata["frame_count"]) != len(frames):
                raise ValueError(f"frame count mismatch: {metadata['frame_count']} cache vs {len(frames)} current")
            if str(metadata["frame_names_sha256"]) != expected_hash:
                raise ValueError("frame name/order hash does not match current frames")
            cache = np.load(data_path, mmap_mode="r", allow_pickle=False)
            expected_width = min(len(frames), int(metadata["max_neighbors"]))
            if cache.shape != (len(frames), expected_width) or cache.dtype != np.int32:
                raise ValueError(
                    f"expected int32 shape {(len(frames), expected_width)}, got {cache.dtype} {cache.shape}"
                )
        except Exception as exc:
            warned = getattr(self, "_invalid_pose_neighbor_caches", None)
            if warned is None:
                warned = set()
                self._invalid_pose_neighbor_caches = warned
            if video_idx not in warned:
                logger.warning("Ignoring invalid ScanNet pose-neighbor cache in %s: %s", sequence.root, exc)
                warned.add(video_idx)
            return None
        caches[video_idx] = cache
        while len(caches) > self._pose_neighbor_cache_limit:
            _, evicted = caches.popitem(last=False)
            _close_memmap(evicted)
        return cache

    def _close_pose_neighbor_caches(self) -> None:
        caches = getattr(self, "_pose_neighbor_caches", None)
        if caches is not None:
            for cache in caches.values():
                _close_memmap(cache)
            caches.clear()

    def _fast_asset_cache(self, frame: _FrameInfo) -> tuple[_ScanNetFastAssetCache, int] | None:
        if self.scannet_fast_asset_cache_mode == "off":
            return None
        scene_root = frame.rgb_path.parent.parent
        unavailable = getattr(self, "_unavailable_fast_asset_caches", None)
        if unavailable is None:
            unavailable = set()
            self._unavailable_fast_asset_caches = unavailable
        if scene_root in unavailable:
            return None
        caches = getattr(self, "_fast_asset_caches", None)
        if caches is None:
            caches = OrderedDict()
            self._fast_asset_caches = caches
        cache = caches.pop(scene_root, None)
        if cache is None:
            data_path = scene_root / SCANNET_FAST_ASSET_CACHE_DATA_FILENAME
            index_path = scene_root / SCANNET_FAST_ASSET_CACHE_INDEX_FILENAME
            if self.scannet_fast_asset_cache_mode == "auto" and (not data_path.is_file() or not index_path.is_file()):
                unavailable.add(scene_root)
                return None
            try:
                cache = _load_scannet_fast_asset_cache(scene_root)
            except Exception as exc:
                if self.scannet_fast_asset_cache_mode == "readonly":
                    raise ValueError(f"Invalid required ScanNet fast-asset cache in {scene_root}: {exc}") from exc
                unavailable.add(scene_root)
                warned = getattr(self, "_invalid_fast_asset_caches", None)
                if warned is None:
                    warned = set()
                    self._invalid_fast_asset_caches = warned
                if scene_root not in warned:
                    logger.warning("Ignoring invalid ScanNet fast-asset cache in %s: %s", scene_root, exc)
                    warned.add(scene_root)
                return None
        caches[scene_root] = cache
        while len(caches) > self._fast_asset_cache_limit:
            _, evicted = caches.popitem(last=False)
            evicted.close()
        frame_index = cache.frame_index_by_name.get(frame.rgb_path.stem)
        if frame_index is None:
            if self.scannet_fast_asset_cache_mode == "readonly":
                raise ValueError(f"Frame {frame.rgb_path.stem!r} is missing from the required fast-asset cache")
            return None
        return (cache, frame_index)

    def _close_fast_asset_caches(self) -> None:
        caches = getattr(self, "_fast_asset_caches", None)
        if caches is not None:
            for cache in caches.values():
                cache.close()
            caches.clear()
        unavailable = getattr(self, "_unavailable_fast_asset_caches", None)
        if unavailable is not None:
            unavailable.clear()

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        split_dir = "scans_train" if self.split == "train" else "scans_test"
        root = self.data_root / split_dir
        sequences = []
        for scene_dir in sorted((path for path in root.iterdir() if path.is_dir() and path.name.startswith("scene"))):
            sequence = self._build_sequence(
                key=f"{split_dir}/{scene_dir.name}",
                root=scene_dir,
                required_dirs={"color": scene_dir / "color", "depth": scene_dir / "depth", "cam": scene_dir / "cam"},
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = self._build_paired_frame_index(
            sequence,
            image_dir_name="color",
            depth_dir_name="depth",
            cam_dir_name="cam",
            image_suffixes=(".jpg", ".png"),
            depth_suffix=".png",
            cam_suffix=".npz",
        )
        cache_path = sequence.root / SCANNET_CAMERA_CACHE_FILENAME
        if not cache_path.is_file():
            return frames
        try:
            camera_cache = _load_scannet_camera_cache(cache_path)
            return _apply_camera_cache_to_frames(frames, camera_cache, cache_path=cache_path)
        except Exception as exc:
            message = f"Ignoring invalid ScanNet camera cache {cache_path}: {exc}"
            if self.validate_counts:
                logger.warning(message)
                return frames
            raise ValueError(message) from exc

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        fast = self._fast_asset_cache(frame)
        if fast is not None:
            return _read_scannet_fast_depth(*fast)
        return self._load_depth_png_asset(frame.depth_path)

    def _load_rgb_frame(self, frame: _FrameInfo) -> torch.Tensor:
        fast = self._fast_asset_cache(frame)
        if fast is not None:
            return _load_rgb_tensor_bytes(_read_scannet_fast_rgb(*fast), frame.rgb_path)
        return super()._load_rgb_frame(frame)

    def _load_frame_assets(
        self, frame_infos: list[_FrameInfo], *, needs_rgb: bool, needs_depth: bool
    ) -> tuple[list[torch.Tensor], list[np.ndarray]]:
        if self.scannet_frame_decode_workers == 1 or not (needs_rgb or needs_depth):
            return self._load_frame_assets_serial(frame_infos, needs_rgb=needs_rgb, needs_depth=needs_depth)
        fast_assets = [self._fast_asset_cache(frame) for frame in frame_infos]

        def load_source_frame(item):
            frame, fast = item
            if fast is None:
                rgb = _load_rgb_tensor(frame.rgb_path) if needs_rgb else None
                raw_depth = self._load_depth_png_asset(frame.depth_path) if needs_depth else None
            else:
                rgb = _load_rgb_tensor_bytes(_read_scannet_fast_rgb(*fast), frame.rgb_path) if needs_rgb else None
                raw_depth = _read_scannet_fast_depth(*fast) if needs_depth else None
            depth = self._process_raw_depth(frame, raw_depth) if needs_depth else None
            return (rgb, depth)

        loaded = list(
            _scannet_frame_executor(self.scannet_frame_decode_workers).map(
                load_source_frame, zip(frame_infos, fast_assets, strict=True)
            )
        )
        rgb_frames = [rgb for rgb, _ in loaded] if needs_rgb else []
        depth_frames = [depth for _, depth in loaded] if needs_depth else []
        return (rgb_frames, depth_frames)

    def _load_frame_assets_serial(
        self, frame_infos: list[_FrameInfo], *, needs_rgb: bool, needs_depth: bool
    ) -> tuple[list[torch.Tensor], list[np.ndarray]]:
        return super()._load_frame_assets(frame_infos, needs_rgb=needs_rgb, needs_depth=needs_depth)


class Stream3RTartanAir(_Stream3RCut3RBase):
    """CUT3R/STream3R TartanAir reader."""

    _cam_intrinsic_key = "camera_intrinsics"
    _cam_pose_key = "camera_pose"
    _has_background_mask = False
    _depth_percentile = 98
    _invalid_depth_ge = 1000.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for seq_dir in sorted((path for path in self.data_root.glob("*/*/*") if path.is_dir())):
            if any(seq_dir.glob("*_rgb.png")):
                sequences.append(
                    _SequenceInfo(key=seq_dir.relative_to(self.data_root).as_posix(), root=seq_dir, required_dirs={})
                )
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = []
        for image_path in sorted(sequence.root.glob("*_rgb.png")):
            stem = image_path.name[: -len("_rgb.png")]
            depth_path = sequence.root / f"{stem}_depth.npy"
            cam_path = sequence.root / f"{stem}_cam.npz"
            if self.validate_counts and (not depth_path.is_file() or not cam_path.is_file()):
                continue
            frames.append(_FrameInfo(rgb_path=image_path, depth_path=depth_path, cam_path=cam_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)


class Stream3RVKITTI2(_Stream3RCut3RBase):
    """CUT3R/STream3R Virtual KITTI 2 reader."""

    _cam_intrinsic_key = "camera_intrinsics"
    _cam_pose_key = "camera_pose"
    _has_background_mask = False
    _depth_scale = 1.0 / 100.0
    _invalid_depth_ge = 655.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        scenes = sorted((path for path in self.data_root.iterdir() if path.is_dir()))
        if self.split == "train":
            scenes = scenes[:-1]
        elif self.split == "test":
            scenes = scenes[-1:]
        sequences = []
        for scene_dir in scenes:
            for seq_dir in sorted((path for path in scene_dir.iterdir() if path.is_dir())):
                for camera_dir in (seq_dir / "Camera_0", seq_dir / "Camera_1"):
                    if camera_dir.is_dir() and any(camera_dir.glob("*_rgb.jpg")):
                        sequences.append(
                            _SequenceInfo(
                                key=camera_dir.relative_to(self.data_root).as_posix(), root=camera_dir, required_dirs={}
                            )
                        )
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = []
        for image_path in sorted(sequence.root.glob("*_rgb.jpg")):
            stem = image_path.name[: -len("_rgb.jpg")]
            depth_path = sequence.root / f"{stem}_depth.png"
            cam_path = sequence.root / f"{stem}_cam.npz"
            if self.validate_counts and (not depth_path.is_file() or not cam_path.is_file()):
                continue
            frames.append(_FrameInfo(rgb_path=image_path, depth_path=depth_path, cam_path=cam_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._load_depth_png_asset(frame.depth_path)


class Stream3RHyperSim(_Stream3RCut3RBase):
    """CUT3R/STream3R HyperSim reader."""

    _cam_intrinsic_key = "intrinsics"
    _has_background_mask = False
    _broken_scenes = {
        "ai_003_001",
        "ai_004_009",
        "ai_012_007",
        "ai_013_001",
        "ai_015_006",
        "ai_023_004",
        "ai_023_006",
        "ai_023_008",
        "ai_023_009",
        "ai_026_013",
        "ai_026_018",
        "ai_026_020",
        "ai_038_007",
        "ai_046_001",
        "ai_046_009",
        "ai_048_004",
        "ai_053_005",
    }

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for scene_dir in sorted((path for path in self.data_root.iterdir() if path.is_dir())):
            if scene_dir.name in self._broken_scenes:
                continue
            for subscene_dir in sorted((path for path in scene_dir.iterdir() if path.is_dir())):
                if any(subscene_dir.glob("*_rgb.png")):
                    sequences.append(
                        _SequenceInfo(
                            key=subscene_dir.relative_to(self.data_root).as_posix(), root=subscene_dir, required_dirs={}
                        )
                    )
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = []
        for image_path in sorted(sequence.root.glob("*_rgb.png")):
            stem = image_path.name[: -len("_rgb.png")]
            depth_path = sequence.root / f"{stem}_depth.npy"
            cam_path = sequence.root / f"{stem}_cam.npz"
            if self.validate_counts and (not depth_path.is_file() or not cam_path.is_file()):
                continue
            frames.append(_FrameInfo(rgb_path=image_path, depth_path=depth_path, cam_path=cam_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)


class Stream3RDynamicReplica(_Stream3RCut3RBase):
    """CUT3R/STream3R DynamicReplica reader."""

    _cam_intrinsic_key = "intrinsics"
    _has_background_mask = False

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        split_root = self.data_root / self.split
        sequences = []
        for left_dir in sorted(split_root.glob("*/left")):
            sequence = self._build_sequence(
                key=left_dir.relative_to(self.data_root).as_posix(),
                root=left_dir,
                required_dirs={"rgb": left_dir / "rgb", "depth": left_dir / "depth", "cam": left_dir / "cam"},
            )
            if sequence is not None:
                sequences.append(sequence)
        return sequences

    def _load_camera(self, frame: _FrameInfo) -> tuple[np.ndarray, np.ndarray]:
        intrinsic, pose = super()._load_camera(frame)
        return (intrinsic, _pytorch3d_to_opencv_c2w(pose))


class Stream3RAriaSeq(_Stream3RCut3RBase):
    """CUT3R/STream3R Aria sequence reader."""

    _has_background_mask = False

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        scenes = sorted(
            [path for path in self.data_root.iterdir() if path.is_dir() and path.name.isdigit()],
            key=lambda p: int(p.name),
        )
        if self.split == "train":
            scenes = scenes[: int(len(scenes) * 0.9)]
        elif self.split == "test":
            scenes = scenes[int(len(scenes) * 0.9) :]
        sequences = []
        for scene_dir in scenes:
            required_dirs = {
                "color": scene_dir / "color",
                "depth": scene_dir / "depth",
                "pose": scene_dir / "pose",
                "intrinsic": scene_dir / "intrinsic",
            }
            sequence = self._build_sequence(key=scene_dir.name, root=scene_dir, required_dirs=required_dirs)
            if sequence is not None:
                sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        intrinsic = np.loadtxt(sequence.root / "intrinsic" / "intrinsic_color.txt")[:3, :3].astype(np.float32)
        frames = []
        for image_path in sorted((sequence.root / "color").glob("*.jpg")):
            stem = image_path.stem
            depth_path = sequence.root / "depth" / f"{stem}.png"
            pose_path = sequence.root / "pose" / f"{stem}.txt"
            if self.validate_counts and (not depth_path.is_file() or not pose_path.is_file()):
                continue
            frames.append(
                _FrameInfo(
                    rgb_path=image_path,
                    depth_path=depth_path,
                    intrinsic=intrinsic,
                    pose=np.loadtxt(pose_path).astype(np.float32),
                )
            )
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        depth = self._load_depth_png_asset(frame.depth_path).astype(np.float32) / 1000.0
        if frame.intrinsic is not None:
            depth = _distance_to_z_depth(depth, frame.intrinsic)
        depth[depth > 20.0] = 0.0
        return depth


class Stream3RARKitScenes(_Stream3RCut3RBase):
    """CUT3R/STream3R ARKitScenes reader."""

    _has_background_mask = False
    _depth_scale = 1.0 / 1000.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        split_name = "Training" if self.split == "train" else "Test"
        split_root = self.data_root / split_name
        sequences = []
        for scene_dir in sorted((path for path in split_root.iterdir() if path.is_dir())):
            required_dirs = {"vga_wide": scene_dir / "vga_wide", "lowres_depth": scene_dir / "lowres_depth"}
            if (scene_dir / "new_scene_metadata.npz").is_file():
                sequence = self._build_sequence(
                    key=scene_dir.relative_to(self.data_root).as_posix(), root=scene_dir, required_dirs=required_dirs
                )
                if sequence is not None:
                    sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        with np.load(sequence.root / "new_scene_metadata.npz", allow_pickle=True) as data:
            image_names = data["images"]
            intrinsics_raw = data["intrinsics"]
            poses = data["trajectories"]
        frames = []
        for idx, basename in enumerate(image_names):
            basename = str(basename)
            rgb_path = sequence.root / "vga_wide" / basename.replace(".png", ".jpg")
            depth_path = sequence.root / "lowres_depth" / basename
            if self.validate_counts and (not rgb_path.is_file() or not depth_path.is_file()):
                continue
            frames.append(
                _FrameInfo(
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    intrinsic=_arkit_intrinsics_to_k(intrinsics_raw[idx]),
                    pose=poses[idx].astype(np.float32),
                    metadata={"metadata_idx": idx},
                )
            )
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._load_depth_png_asset(frame.depth_path)

    def _covisibility_neighbors(self, video_idx: int, start_idx: int) -> np.ndarray:
        if video_idx not in self._covisibility_cache:
            self._covisibility_cache[video_idx] = self._build_covisibility_graph(video_idx)
        return self._covisibility_cache[video_idx][start_idx]

    def _build_covisibility_graph(self, video_idx: int) -> tuple[np.ndarray, ...]:
        sequence = self.sequences[video_idx]
        frames = self._sequence_frames(video_idx)
        metadata_path = sequence.root / "new_scene_metadata.npz"
        with np.load(metadata_path, allow_pickle=True) as data:
            if "pairs" not in data:
                return tuple((np.empty((0, 2), dtype=np.float32) for _ in frames))
            pairs = np.asarray(data["pairs"], dtype=np.float32)
        local_by_metadata_idx = {
            int(frame.metadata["metadata_idx"]): local_idx
            for local_idx, frame in enumerate(frames)
            if frame.metadata is not None and "metadata_idx" in frame.metadata
        }
        neighbor_lists: list[list[tuple[int, float]]] = [[] for _ in frames]
        for src_idx, dst_idx, score in pairs.reshape(-1, 3):
            src_local = local_by_metadata_idx.get(int(src_idx))
            dst_local = local_by_metadata_idx.get(int(dst_idx))
            if src_local is None or dst_local is None or src_local == dst_local:
                continue
            score = float(score)
            neighbor_lists[src_local].append((dst_local, score))
            neighbor_lists[dst_local].append((src_local, score))
        return tuple((_sorted_neighbor_array(neighbors) for neighbors in neighbor_lists))


class Stream3RScanNetpp(_Stream3RCut3RBase):
    """CUT3R/STream3R ScanNet++ reader."""

    _has_background_mask = False
    _depth_scale = 1.0 / 1000.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for scene_dir in sorted((path for path in self.data_root.iterdir() if path.is_dir())):
            if (scene_dir / "new_scene_metadata.npz").is_file():
                sequence = self._build_sequence(
                    key=scene_dir.name,
                    root=scene_dir,
                    required_dirs={"images": scene_dir / "images", "depth": scene_dir / "depth"},
                )
                if sequence is not None:
                    sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        with np.load(sequence.root / "new_scene_metadata.npz", allow_pickle=True) as data:
            image_names = data["images"]
            intrinsics = data["intrinsics"]
            poses = data["trajectories"]
        frames = []
        for idx, basename in enumerate(image_names):
            basename = str(basename)
            rgb_path = sequence.root / "images" / f"{basename}.jpg"
            depth_path = sequence.root / "depth" / f"{basename}.png"
            if self.validate_counts and (not rgb_path.is_file() or not depth_path.is_file()):
                continue
            frames.append(
                _FrameInfo(
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    intrinsic=intrinsics[idx].astype(np.float32),
                    pose=poses[idx].astype(np.float32),
                )
            )
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._load_depth_png_asset(frame.depth_path)


class Stream3RCo3D(_Stream3RCut3RBase):
    """CUT3R/STream3R CO3D reader based on selected sequence JSON."""

    _has_background_mask = False

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=True,
            depth_type=None,
            is_metric_scale=False,
            data_origin=DataSource.REAL,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        with open(self.data_root / f"selected_seqs_{self.split}.json", "r") as file_obj:
            selected = json.load(file_obj)
        sequences = []
        for category, instances in sorted(selected.items()):
            for instance, frame_ids in sorted(instances.items()):
                if not frame_ids:
                    continue
                root = self.data_root / category / instance
                sequence = self._build_sequence(
                    key=f"{category}/{instance}",
                    root=root,
                    required_dirs={"images": root / "images", "depths": root / "depths"},
                )
                if sequence is not None:
                    sequence.required_dirs["frame_ids"] = frame_ids
                    sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = []
        frame_ids = sequence.required_dirs["frame_ids"]
        for frame_id in frame_ids:
            basename = f"frame{int(frame_id):06d}"
            rgb_path = sequence.root / "images" / f"{basename}.jpg"
            metadata_path = sequence.root / "images" / f"{basename}.npz"
            depth_path = sequence.root / "depths" / f"{basename}.jpg.geometric.png"
            if self.validate_counts and (
                not rgb_path.is_file() or not metadata_path.is_file() or (not depth_path.is_file())
            ):
                continue
            frames.append(_FrameInfo(rgb_path=rgb_path, depth_path=depth_path, cam_path=metadata_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_camera(self, frame: _FrameInfo) -> tuple[np.ndarray, np.ndarray]:
        with self._load_numpy(frame.cam_path) as data:
            intrinsic = data["camera_intrinsics"].astype(np.float32)
            pose = data["camera_pose"].astype(np.float32)
        return (intrinsic, pose)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        with self._load_numpy(frame.cam_path) as data:
            maximum_depth = float(np.nan_to_num(data["maximum_depth"]))
        return self._load_depth_png_asset(frame.depth_path).astype(np.float32) / 65535.0 * maximum_depth


class Stream3RWildRGBD(Stream3RCo3D):
    """CUT3R/STream3R WildRGBD reader based on selected sequence JSON."""

    _depth_scale = 1.0 / 1000.0

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=True,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.REAL,
        )

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frames = []
        frame_ids = sequence.required_dirs["frame_ids"]
        for frame_id in frame_ids:
            basename = f"{int(frame_id):05d}"
            rgb_path = sequence.root / "rgb" / f"{basename}.jpg"
            metadata_path = sequence.root / "metadata" / f"{basename}.npz"
            depth_path = sequence.root / "depth" / f"{basename}.png"
            if self.validate_counts and (
                not rgb_path.is_file() or not metadata_path.is_file() or (not depth_path.is_file())
            ):
                continue
            frames.append(_FrameInfo(rgb_path=rgb_path, depth_path=depth_path, cam_path=metadata_path))
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _discover_sequences(self) -> list[_SequenceInfo]:
        with open(self.data_root / f"selected_seqs_{self.split}.json", "r") as file_obj:
            selected = json.load(file_obj)
        sequences = []
        for category, instances in sorted(selected.items()):
            for instance, frame_ids in sorted(instances.items()):
                if not frame_ids:
                    continue
                root = self.data_root / category / instance
                sequence = self._build_sequence(
                    key=f"{category}/{instance}",
                    root=root,
                    required_dirs={"rgb": root / "rgb", "depth": root / "depth", "metadata": root / "metadata"},
                )
                if sequence is not None:
                    sequence.required_dirs["frame_ids"] = frame_ids
                    sequences.append(sequence)
        return sequences

    def _load_camera(self, frame: _FrameInfo) -> tuple[np.ndarray, np.ndarray]:
        with self._load_numpy(frame.cam_path) as data:
            intrinsic = data["camera_intrinsics"].astype(np.float32)
            pose = data["camera_pose"].astype(np.float32)
        return (intrinsic, pose)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return self._load_depth_png_asset(frame.depth_path)


class Stream3ROmniWorldGame(_Stream3RCut3RBase):
    """CUT3R/STream3R OmniWorld game reader."""

    _has_background_mask = False
    _depth_percentile = 98

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            depth_type=DepthType.METRIC,
            is_metric_scale=True,
            data_origin=DataSource.SYNTHETIC,
        )

    def _discover_sequences(self) -> list[_SequenceInfo]:
        sequences = []
        for scene_dir in sorted((path for path in self.data_root.iterdir() if path.is_dir())):
            split_path = scene_dir / "split_info.json"
            camera_dir = scene_dir / "camera"
            if not split_path.is_file() or not camera_dir.is_dir() or (not (scene_dir / "color").is_dir()):
                continue
            split_info = json.loads(split_path.read_text())
            for split_idx, frame_ids in enumerate(split_info.get("split", [])):
                camera_path = camera_dir / f"split_{split_idx}.json"
                if len(frame_ids) == 0 or not camera_path.is_file():
                    continue
                sequence = _SequenceInfo(
                    key=f"{scene_dir.name}/split_{split_idx}",
                    root=scene_dir,
                    required_dirs={"camera_json": camera_path, "frame_ids": frame_ids},
                )
                sequences.append(sequence)
        return sequences

    def _build_frame_index(self, sequence: _SequenceInfo) -> tuple[_FrameInfo, ...]:
        frame_ids = np.asarray(sequence.required_dirs["frame_ids"], dtype=np.int32)
        cam = json.loads(Path(sequence.required_dirs["camera_json"]).read_text())
        intrinsics, poses, valid_indices = _omniworld_camera_arrays(cam, frame_ids)
        frames = []
        for local_idx, frame_idx in enumerate(valid_indices):
            basename = f"{int(frame_idx):06d}"
            rgb_path = sequence.root / "color" / f"{basename}.png"
            depth_path = sequence.root / "depth" / f"{basename}.png"
            if self.validate_counts and (not rgb_path.is_file() or not depth_path.is_file()):
                continue
            frames.append(
                _FrameInfo(
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    intrinsic=intrinsics[local_idx],
                    pose=np.linalg.inv(poses[local_idx]).astype(np.float32),
                )
            )
        if not frames:
            raise RuntimeError(f"No complete frames found in {sequence.root}")
        return tuple(frames)

    def _load_raw_depth(self, frame: _FrameInfo) -> np.ndarray:
        return _decode_omniworld_depth(self._load_depth_png_asset(frame.depth_path))


def _iter_image_files(path: Path) -> Iterable[Path]:
    return sorted((child for child in path.iterdir() if child.is_file() and child.suffix in _IMAGE_EXTENSIONS))


def _sample_covisible_indices(
    *,
    start_idx: int,
    total_ids: int,
    full_seq_num: int,
    neighbors: np.ndarray,
    view_sampling: str,
    window_size: int | None,
    window_size_ratio: float | None,
) -> np.ndarray:
    if total_ids <= 0:
        raise ValueError(f"total_ids must be positive, got {total_ids}")
    if start_idx < 0 or start_idx >= full_seq_num:
        raise IndexError(f"start_idx={start_idx} is out of range for {full_seq_num} frames")
    window = _resolved_window_size(total_ids, window_size, window_size_ratio)
    neighbors = np.asarray(neighbors, dtype=np.float32)
    if neighbors.size == 0:
        sampled = np.full((total_ids,), start_idx, dtype=np.int64)
    else:
        neighbors = neighbors.reshape(-1, 2)
        valid = (
            np.isfinite(neighbors[:, 0])
            & np.isfinite(neighbors[:, 1])
            & (neighbors[:, 0] >= 0)
            & (neighbors[:, 0] < full_seq_num)
            & (neighbors[:, 0] != start_idx)
            & (neighbors[:, 1] > 0.0)
        )
        neighbors = neighbors[valid]
        if neighbors.size == 0:
            sampled = np.full((total_ids,), start_idx, dtype=np.int64)
        else:
            order = np.argsort(-neighbors[:, 1], kind="stable")
            candidate_limit = max(total_ids - 1, 2 * window)
            candidate_idxs = neighbors[order[:candidate_limit], 0].astype(np.int64)
            sampled_neighbors = np.random.choice(candidate_idxs, size=(total_ids - 1,), replace=True)
            sampled = np.insert(sampled_neighbors, 0, start_idx)
    if view_sampling == "random_ordered":
        sampled = np.sort(sampled)
    elif view_sampling != "random":
        raise ValueError(f"Unknown view_sampling: {view_sampling!r}")
    return sampled.astype(np.int64, copy=False)


def _has_valid_covisible_neighbor(neighbors: np.ndarray, start_idx: int, full_seq_num: int) -> bool:
    neighbors = np.asarray(neighbors, dtype=np.float32)
    if neighbors.size == 0:
        return False
    neighbors = neighbors.reshape(-1, 2)
    valid = (
        np.isfinite(neighbors[:, 0])
        & np.isfinite(neighbors[:, 1])
        & (neighbors[:, 0] >= 0)
        & (neighbors[:, 0] < full_seq_num)
        & (neighbors[:, 0] != start_idx)
        & (neighbors[:, 1] > 0.0)
    )
    return bool(np.any(valid))


def _resolved_window_size(total_ids: int, window_size: int | None, window_size_ratio: float | None) -> int:
    if window_size is not None:
        return max(1, int(window_size))
    if window_size_ratio is not None:
        return max(1, int(total_ids * window_size_ratio))
    return 256


def _parse_mapfree_dense_id(name: str) -> int:
    if not name.startswith("dense"):
        raise ValueError(f"Expected MapFree dense directory name, got {name!r}")
    return int(name.removeprefix("dense"))


def _frame_stem_to_int(stem: str) -> int:
    return int(stem.rsplit("_", 1)[-1])


def _sorted_neighbor_array(items: Iterable[tuple[int, float]]) -> np.ndarray:
    by_idx: dict[int, float] = {}
    for idx, score in items:
        idx = int(idx)
        score = float(score)
        if idx not in by_idx or score > by_idx[idx]:
            by_idx[idx] = score
    if not by_idx:
        return np.empty((0, 2), dtype=np.float32)
    sorted_items = sorted(by_idx.items(), key=lambda item: item[1], reverse=True)
    return np.asarray(sorted_items, dtype=np.float32)


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _load_rgb_tensor_bytes(data: bytes, source_path: Path) -> torch.Tensor:
    try:
        with Image.open(io.BytesIO(data)) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    except Exception as error:
        raise ValueError(f"Failed to decode cached RGB asset {source_path}") from error
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _stack_if_same_shape(values: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
    if not values:
        return torch.empty(0)
    first_shape = values[0].shape
    if all((value.shape == first_shape for value in values)):
        return torch.stack(values)
    return values


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"))
    return mask >= 127


def _load_mask_bytes(data: bytes, source_path: Path) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            mask = np.asarray(image.convert("L"))
    except Exception as error:
        raise ValueError(f"Failed to decode cached mask asset {source_path}") from error
    return mask >= 127


def _load_depth_png(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(path)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def _load_depth_png_bytes(data: bytes, source_path: Path) -> np.ndarray:
    depth = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"Failed to decode cached depth asset {source_path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def _array_from_blob(value: bytes | None, shape: tuple[int, int]) -> np.ndarray | None:
    if value is None:
        return None
    array = np.frombuffer(value, dtype=np.float32)
    expected = int(np.prod(shape))
    if array.size != expected:
        raise ValueError(f"Cached float array has {array.size} values, expected {expected} for shape {shape}")
    return array.reshape(shape).copy()


def write_scannet_camera_cache(scene_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Write the per-scene ScanNet camera cache used by :class:`Stream3RScanNet`.

    The cache preserves the exact camera values from ``cam/*.npz`` but stores
    them in one scene-level NPZ so pose-ranked training samples do not reopen
    thousands of tiny camera files for every sample.
    """
    scene_dir = Path(scene_dir)
    cache_path = scene_dir / SCANNET_CAMERA_CACHE_FILENAME
    if cache_path.exists() and (not overwrite):
        return cache_path
    image_dir = scene_dir / "color"
    cam_dir = scene_dir / "cam"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing ScanNet color directory: {image_dir}")
    if not cam_dir.is_dir():
        raise FileNotFoundError(f"Missing ScanNet camera directory: {cam_dir}")
    frame_names: list[str] = []
    intrinsics: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    for image_path in sorted(
        (child for child in image_dir.iterdir() if child.is_file() and child.suffix in (".jpg", ".png"))
    ):
        cam_path = cam_dir / f"{image_path.stem}.npz"
        if not cam_path.is_file():
            raise FileNotFoundError(f"Missing camera file for {image_path}: {cam_path}")
        with np.load(cam_path) as cam_data:
            intrinsic = np.asarray(cam_data["intrinsics"], dtype=np.float32)
            pose = np.asarray(cam_data["pose"], dtype=np.float32)
        if intrinsic.shape != (3, 3):
            raise ValueError(f"Expected 3x3 intrinsics in {cam_path}, got {intrinsic.shape}")
        if pose.shape != (4, 4):
            raise ValueError(f"Expected 4x4 pose in {cam_path}, got {pose.shape}")
        frame_names.append(image_path.stem)
        intrinsics.append(intrinsic)
        poses.append(pose)
    if not frame_names:
        raise RuntimeError(f"No ScanNet color frames found in {image_dir}")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=cache_path.parent, prefix=f".{cache_path.name}.", suffix=".tmp", delete=False
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.savez(
                tmp_file,
                version=np.asarray(SCANNET_CAMERA_CACHE_VERSION, dtype=np.int32),
                frame_names=np.asarray(frame_names),
                intrinsics=np.stack(intrinsics).astype(np.float32, copy=False),
                poses=np.stack(poses).astype(np.float32, copy=False),
            )
        tmp_path.replace(cache_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return cache_path


def write_scannet_pose_neighbor_cache(scene_dir: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    """Write the exact top-360 pose ranking for every frame in one ScanNet scene."""
    scene_dir = Path(scene_dir)
    data_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME
    metadata_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME
    if data_path.is_file() and metadata_path.is_file() and (not overwrite):
        return (data_path, metadata_path)
    camera_cache_path = write_scannet_camera_cache(scene_dir)
    camera_cache = _load_scannet_camera_cache(camera_cache_path)
    frame_count = len(camera_cache.frame_names)
    width = min(frame_count, SCANNET_POSE_NEIGHBOR_CACHE_MAX_NEIGHBORS)
    rankings = np.empty((frame_count, width), dtype=np.int32)
    for start_idx in range(frame_count):
        rankings[start_idx] = rank_views_by_pose_similarity(start_idx, camera_cache.poses)[:width]
    metadata = {
        "version": SCANNET_POSE_NEIGHBOR_CACHE_VERSION,
        "frame_count": frame_count,
        "max_neighbors": SCANNET_POSE_NEIGHBOR_CACHE_MAX_NEIGHBORS,
        "frame_names_sha256": _frame_names_sha256(camera_cache.frame_names),
        "dtype": "int32",
        "shape": [frame_count, width],
    }
    data_tmp_path: Path | None = None
    metadata_tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=scene_dir, prefix=f".{data_path.name}.", suffix=".tmp", delete=False
        ) as tmp_file:
            data_tmp_path = Path(tmp_file.name)
            np.save(tmp_file, rankings, allow_pickle=False)
        data_tmp_path.replace(data_path)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=scene_dir, prefix=f".{metadata_path.name}.", suffix=".tmp", delete=False
        ) as tmp_file:
            metadata_tmp_path = Path(tmp_file.name)
            json.dump(metadata, tmp_file, sort_keys=True)
            tmp_file.write("\n")
        metadata_tmp_path.replace(metadata_path)
    except Exception:
        if data_tmp_path is not None:
            data_tmp_path.unlink(missing_ok=True)
        if metadata_tmp_path is not None:
            metadata_tmp_path.unlink(missing_ok=True)
        raise
    return (data_path, metadata_path)


def validate_scannet_pose_neighbor_cache(scene_dir: str | Path, *, verify_rankings: bool = False) -> tuple[int, int]:
    """Validate one ScanNet neighbor sidecar and optionally recompute every row."""
    scene_dir = Path(scene_dir)
    data_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_DATA_FILENAME
    metadata_path = scene_dir / SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME
    if not data_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing ScanNet pose-neighbor sidecar in {scene_dir}")
    metadata = json.loads(metadata_path.read_text())
    camera_cache = _load_scannet_camera_cache(scene_dir / SCANNET_CAMERA_CACHE_FILENAME)
    frame_count = len(camera_cache.frame_names)
    width = min(frame_count, SCANNET_POSE_NEIGHBOR_CACHE_MAX_NEIGHBORS)
    if int(metadata["version"]) != SCANNET_POSE_NEIGHBOR_CACHE_VERSION:
        raise ValueError(f"unsupported version {metadata['version']}")
    if int(metadata["frame_count"]) != frame_count:
        raise ValueError(f"frame count mismatch: {metadata['frame_count']} sidecar vs {frame_count} camera cache")
    if int(metadata["max_neighbors"]) != SCANNET_POSE_NEIGHBOR_CACHE_MAX_NEIGHBORS:
        raise ValueError(f"max_neighbors mismatch: {metadata['max_neighbors']}")
    if str(metadata["frame_names_sha256"]) != _frame_names_sha256(camera_cache.frame_names):
        raise ValueError("frame name/order hash does not match camera cache")
    rankings = np.load(data_path, mmap_mode="r", allow_pickle=False)
    try:
        if rankings.shape != (frame_count, width) or rankings.dtype != np.int32:
            raise ValueError(f"expected int32 shape {(frame_count, width)}, got {rankings.dtype} {rankings.shape}")
        if rankings.size and (int(rankings.min()) < 0 or int(rankings.max()) >= frame_count):
            raise ValueError("ranking contains out-of-range frame indices")
        if verify_rankings:
            for start_idx in range(frame_count):
                expected = rank_views_by_pose_similarity(start_idx, camera_cache.poses)[:width]
                if not np.array_equal(rankings[start_idx], expected):
                    raise ValueError(f"ranking mismatch at frame {start_idx}")
    finally:
        _close_memmap(rankings)
    return (frame_count, width)


def write_scannet_fast_asset_cache(scene_dir: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    """Pack exact JPEG bytes and LZ4-compressed uint16 depth into one scene shard."""
    try:
        import lz4.block  # noqa: PLC0415 - optional cache codec
    except ImportError as error:
        raise RuntimeError("ScanNet fast-asset preprocessing requires the optional lz4 package") from error
    scene_dir = Path(scene_dir)
    data_path = scene_dir / SCANNET_FAST_ASSET_CACHE_DATA_FILENAME
    index_path = scene_dir / SCANNET_FAST_ASSET_CACHE_INDEX_FILENAME
    if data_path.is_file() and index_path.is_file() and (not overwrite):
        return (data_path, index_path)
    image_dir = scene_dir / "color"
    depth_dir = scene_dir / "depth"
    image_paths = sorted(
        (child for child in image_dir.iterdir() if child.is_file() and child.suffix in (".jpg", ".png"))
    )
    if not image_paths:
        raise RuntimeError(f"No ScanNet color frames found in {image_dir}")
    frame_names: list[str] = []
    rgb_offsets: list[int] = []
    rgb_lengths: list[int] = []
    depth_offsets: list[int] = []
    depth_lengths: list[int] = []
    heights: list[int] = []
    widths: list[int] = []
    data_tmp_path: Path | None = None
    index_tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=scene_dir, prefix=f".{data_path.name}.", suffix=".tmp", delete=False
        ) as output:
            data_tmp_path = Path(output.name)
            for image_path in image_paths:
                depth_path = depth_dir / f"{image_path.stem}.png"
                if not depth_path.is_file():
                    raise FileNotFoundError(f"Missing ScanNet depth for {image_path}: {depth_path}")
                rgb_data = image_path.read_bytes()
                rgb_offsets.append(output.tell())
                rgb_lengths.append(len(rgb_data))
                output.write(rgb_data)
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth is None:
                    raise FileNotFoundError(depth_path)
                if depth.ndim == 3:
                    depth = depth[..., 0]
                if depth.ndim != 2 or depth.dtype != np.uint16:
                    raise ValueError(
                        f"Expected uint16 2D ScanNet depth in {depth_path}, got {depth.shape}/{depth.dtype}"
                    )
                depth = np.ascontiguousarray(depth)
                compressed_depth = lz4.block.compress(depth.tobytes(), mode="fast", acceleration=1, store_size=False)
                depth_offsets.append(output.tell())
                depth_lengths.append(len(compressed_depth))
                output.write(compressed_depth)
                frame_names.append(image_path.stem)
                heights.append(depth.shape[0])
                widths.append(depth.shape[1])
            output.flush()
            os.fsync(output.fileno())
        data_size = data_tmp_path.stat().st_size
        data_tmp_path.replace(data_path)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=scene_dir, prefix=f".{index_path.name}.", suffix=".tmp", delete=False
        ) as output:
            index_tmp_path = Path(output.name)
            np.savez(
                output,
                version=np.asarray(SCANNET_FAST_ASSET_CACHE_VERSION, dtype=np.int32),
                frame_names=np.asarray(frame_names),
                frame_names_sha256=np.asarray(_frame_names_sha256(frame_names)),
                data_size=np.asarray(data_size, dtype=np.int64),
                rgb_offsets=np.asarray(rgb_offsets, dtype=np.int64),
                rgb_lengths=np.asarray(rgb_lengths, dtype=np.int64),
                depth_offsets=np.asarray(depth_offsets, dtype=np.int64),
                depth_lengths=np.asarray(depth_lengths, dtype=np.int64),
                heights=np.asarray(heights, dtype=np.int32),
                widths=np.asarray(widths, dtype=np.int32),
            )
            output.flush()
            os.fsync(output.fileno())
        index_tmp_path.replace(index_path)
    except Exception:
        if data_tmp_path is not None:
            data_tmp_path.unlink(missing_ok=True)
        if index_tmp_path is not None:
            index_tmp_path.unlink(missing_ok=True)
        raise
    return (data_path, index_path)


def validate_scannet_fast_asset_cache(scene_dir: str | Path, *, compare_source: bool = False) -> tuple[int, int]:
    """Validate one scene shard and optionally compare every record to source assets."""
    scene_dir = Path(scene_dir)
    cache = _load_scannet_fast_asset_cache(scene_dir)
    try:
        frame_count = len(cache.frame_index_by_name)
        stored_bytes = cache.data_path.stat().st_size
        if compare_source:
            for frame_name, frame_index in cache.frame_index_by_name.items():
                image_path = next(
                    (path for path in (scene_dir / "color").glob(f"{frame_name}.*") if path.suffix in (".jpg", ".png"))
                )
                if _read_scannet_fast_rgb(cache, frame_index) != image_path.read_bytes():
                    raise ValueError(f"RGB byte mismatch for {image_path}")
                source_depth = cv2.imread(str(scene_dir / "depth" / f"{frame_name}.png"), cv2.IMREAD_UNCHANGED)
                if source_depth is None or not np.array_equal(
                    _read_scannet_fast_depth(cache, frame_index), source_depth
                ):
                    raise ValueError(f"Depth mismatch for {frame_name}")
        return (frame_count, stored_bytes)
    finally:
        cache.close()


def _load_scannet_fast_asset_cache(scene_dir: Path) -> _ScanNetFastAssetCache:
    data_path = scene_dir / SCANNET_FAST_ASSET_CACHE_DATA_FILENAME
    index_path = scene_dir / SCANNET_FAST_ASSET_CACHE_INDEX_FILENAME
    if not data_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(f"Missing ScanNet fast-asset cache in {scene_dir}")
    with np.load(index_path, allow_pickle=False) as data:
        version = int(np.asarray(data["version"]).item())
        frame_names = tuple((str(name) for name in np.asarray(data["frame_names"]).tolist()))
        frame_names_sha256 = str(np.asarray(data["frame_names_sha256"]).item())
        expected_data_size = int(np.asarray(data["data_size"]).item())
        rgb_offsets = np.asarray(data["rgb_offsets"], dtype=np.int64)
        rgb_lengths = np.asarray(data["rgb_lengths"], dtype=np.int64)
        depth_offsets = np.asarray(data["depth_offsets"], dtype=np.int64)
        depth_lengths = np.asarray(data["depth_lengths"], dtype=np.int64)
        heights = np.asarray(data["heights"], dtype=np.int32)
        widths = np.asarray(data["widths"], dtype=np.int32)
    if version != SCANNET_FAST_ASSET_CACHE_VERSION:
        raise ValueError(f"unsupported version {version}, expected {SCANNET_FAST_ASSET_CACHE_VERSION}")
    if frame_names_sha256 != _frame_names_sha256(frame_names):
        raise ValueError("frame-name checksum mismatch")
    if len(frame_names) != len(set(frame_names)):
        raise ValueError("frame names are not unique")
    arrays = (rgb_offsets, rgb_lengths, depth_offsets, depth_lengths, heights, widths)
    if any((array.shape != (len(frame_names),) for array in arrays)):
        raise ValueError(f"fast-asset index arrays do not all have length {len(frame_names)}")
    actual_data_size = data_path.stat().st_size
    if actual_data_size != expected_data_size:
        raise ValueError(f"data shard size mismatch: {actual_data_size} actual vs {expected_data_size} expected")
    for offsets, lengths, modality in ((rgb_offsets, rgb_lengths, "RGB"), (depth_offsets, depth_lengths, "depth")):
        if np.any(offsets < 0) or np.any(lengths <= 0) or np.any(offsets + lengths > actual_data_size):
            raise ValueError(f"{modality} record falls outside the scene shard")
    if np.any(heights <= 0) or np.any(widths <= 0):
        raise ValueError("depth shapes must be positive")
    return _ScanNetFastAssetCache(
        data_path=data_path,
        frame_index_by_name={name: index for index, name in enumerate(frame_names)},
        rgb_offsets=rgb_offsets,
        rgb_lengths=rgb_lengths,
        depth_offsets=depth_offsets,
        depth_lengths=depth_lengths,
        heights=heights,
        widths=widths,
        fd=os.open(data_path, os.O_RDONLY),
    )


def _read_scannet_fast_rgb(cache: _ScanNetFastAssetCache, frame_index: int) -> bytes:
    offset = int(cache.rgb_offsets[frame_index])
    length = int(cache.rgb_lengths[frame_index])
    data = os.pread(cache.fd, length, offset)
    if len(data) != length:
        raise ValueError(f"Short RGB read from {cache.data_path}: expected {length}, got {len(data)}")
    return data


def _read_scannet_fast_depth(cache: _ScanNetFastAssetCache, frame_index: int) -> np.ndarray:
    try:
        import lz4.block  # noqa: PLC0415 - optional cache codec
    except ImportError as error:
        raise RuntimeError("Reading ScanNet fast-asset caches requires the optional lz4 package") from error
    offset = int(cache.depth_offsets[frame_index])
    length = int(cache.depth_lengths[frame_index])
    compressed = os.pread(cache.fd, length, offset)
    if len(compressed) != length:
        raise ValueError(f"Short depth read from {cache.data_path}: expected {length}, got {len(compressed)}")
    height = int(cache.heights[frame_index])
    width = int(cache.widths[frame_index])
    raw = lz4.block.decompress(compressed, uncompressed_size=height * width * np.dtype(np.uint16).itemsize)
    return np.frombuffer(raw, dtype=np.uint16).reshape(height, width).copy()


def _frame_names_sha256(frame_names: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for frame_name in frame_names:
        digest.update(str(frame_name).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _close_memmap(array: np.ndarray) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _load_scannet_camera_cache(cache_path: Path) -> _CameraCache:
    with np.load(cache_path, allow_pickle=False) as data:
        version = int(np.asarray(data["version"]).item())
        if version != SCANNET_CAMERA_CACHE_VERSION:
            raise ValueError(f"unsupported version {version}, expected {SCANNET_CAMERA_CACHE_VERSION}")
        frame_names = tuple((str(name) for name in np.asarray(data["frame_names"]).tolist()))
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
        poses = np.asarray(data["poses"], dtype=np.float32)
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError(f"expected intrinsics shape [N,3,3], got {intrinsics.shape}")
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"expected poses shape [N,4,4], got {poses.shape}")
    if len(frame_names) != intrinsics.shape[0] or len(frame_names) != poses.shape[0]:
        raise ValueError(
            f"frame_names, intrinsics, and poses length mismatch: {len(frame_names)}, {intrinsics.shape[0]}, {poses.shape[0]}"
        )
    return _CameraCache(frame_names=frame_names, intrinsics=intrinsics, poses=poses)


def _apply_camera_cache_to_frames(
    frames: tuple[_FrameInfo, ...], camera_cache: _CameraCache, *, cache_path: Path
) -> tuple[_FrameInfo, ...]:
    expected_names = tuple((frame.rgb_path.stem for frame in frames))
    if camera_cache.frame_names != expected_names:
        raise ValueError(
            f"{cache_path} frame name order does not match current color directory ({len(camera_cache.frame_names)} cache frames vs {len(expected_names)} discovered frames)"
        )
    return tuple(
        (
            replace(frame, intrinsic=camera_cache.intrinsics[idx], pose=camera_cache.poses[idx])
            for idx, frame in enumerate(frames)
        )
    )


def _intrinsics_to_vector(intrinsic: np.ndarray) -> np.ndarray:
    return np.asarray([intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]], dtype=np.float32)


def _pytorch3d_to_opencv_c2w(pose: np.ndarray) -> np.ndarray:
    pytorch3d_w2c = np.linalg.inv(pose)
    pytorch3d_w2c[:2, 3] *= -1
    opencv_w2c = np.eye(4, dtype=np.float32)
    opencv_w2c[:3, :3] = pytorch3d_w2c[:3, :3].T
    opencv_w2c[:3, 3] = pytorch3d_w2c[:3, 3]
    opencv_w2c[:2] *= -1
    return np.linalg.inv(opencv_w2c).astype(np.float32)


def _distance_to_z_depth(depthmap: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    height, width = depthmap.shape
    fx, fy = (intrinsics[0, 0], intrinsics[1, 1])
    cx, cy = (intrinsics[0, 2], intrinsics[1, 2])
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x = (u - cx) / fx
    y = (v - cy) / fy
    denom = np.sqrt(x * x + y * y + 1.0)
    return np.where(denom > 0, depthmap / denom, 0.0).astype(np.float32)


def _arkit_intrinsics_to_k(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape == (3, 3):
        return raw
    k = np.eye(3, dtype=np.float32)
    k[0, 0] = raw[2]
    k[1, 1] = raw[3]
    k[0, 2] = raw[4]
    k[1, 2] = raw[5]
    return k


def _quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    x, y, z, w = quat
    xx, yy, zz = (x * x, y * y, z * z)
    xy, xz, yz = (x * y, x * z, y * z)
    wx, wy, wz = (w * x, w * y, w * z)
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _omniworld_camera_arrays(
    cam: dict[str, object], frame_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focals = np.asarray(cam["focals"], dtype=np.float32)
    quat_wxyz = np.asarray(cam["quats"], dtype=np.float32)
    translations = np.asarray(cam["trans"], dtype=np.float32)
    frame_count = min(len(frame_ids), len(focals), len(quat_wxyz), len(translations))
    frame_ids = frame_ids[:frame_count]
    focals = focals[:frame_count]
    quat_wxyz = quat_wxyz[:frame_count]
    translations = translations[:frame_count]
    valid = np.isfinite(focals)
    valid &= np.isfinite(quat_wxyz).all(axis=1)
    valid &= np.isfinite(translations).all(axis=1)
    invalid_frames = np.asarray(cam.get("invalid_frame", []), dtype=np.int32)
    if invalid_frames.size:
        valid &= ~np.isin(frame_ids, invalid_frames)
    quat_xyzw = np.concatenate([quat_wxyz[:, 1:], quat_wxyz[:, :1]], axis=1)
    quat_norm = np.linalg.norm(quat_xyzw, axis=1)
    valid &= quat_norm > 1e-08
    frame_ids = frame_ids[valid]
    focals = focals[valid]
    quat_xyzw = quat_xyzw[valid] / quat_norm[valid, None]
    translations = translations[valid]
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, ...], len(frame_ids), axis=0)
    intrinsics[:, 0, 0] = focals
    intrinsics[:, 1, 1] = focals
    intrinsics[:, 0, 2] = np.float32(cam["cx"])
    intrinsics[:, 1, 2] = np.float32(cam["cy"])
    w2c = np.repeat(np.eye(4, dtype=np.float32)[None, ...], len(frame_ids), axis=0)
    for idx, quat in enumerate(quat_xyzw):
        w2c[idx, :3, :3] = _quat_xyzw_to_matrix(quat)
        w2c[idx, :3, 3] = translations[idx]
    return (intrinsics, w2c, frame_ids)


def _load_omniworld_depth(path: Path) -> np.ndarray:
    return _decode_omniworld_depth(_load_depth_png(path))


def _decode_omniworld_depth(raw_depth: np.ndarray) -> np.ndarray:
    depthmap = raw_depth / 65535.0
    near_mask = depthmap < 0.0015
    far_mask = depthmap > 65500.0 / 65535.0
    near, far = (1.0, 1000.0)
    depthmap = depthmap / (far - depthmap * (far - near)) / 0.004
    depthmap[~np.isfinite(depthmap)] = 0.0
    depthmap[near_mask | far_mask] = 0.0
    return depthmap.astype(np.float32)
