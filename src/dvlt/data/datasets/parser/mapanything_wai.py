# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

"""MapAnything WAI training adapter.

This module lazily imports the bundled MapAnything readers and wraps them as
DVLT ``TrainDataset`` instances while leaving
the final geometry preprocessing in DVLT's ``prepare_view`` pipeline.
"""

from __future__ import annotations

import importlib
import json
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from dvlt.common.constants import DataField
from dvlt.common.numpy.geometry import depth_to_world_coords_points
from dvlt.data.datasets.eval import EvalDataset
from dvlt.data.datasets.parser.wai_covisibility_graph import (
    WAICovisibilityGraphCache,
    sample_view_indices_from_graph,
)
from dvlt.data.datasets.train import TrainDataset
from dvlt.data.datasets.util import sample_scale_aug_factor


_SAMPLING_DVLT = "dvlt"
_SAMPLING_WAI = "wai"


_WAI_CLASS_MODULES = {
    "ASEWAI": "mapanything.datasets.wai.ase",
    "BlendedMVSWAI": "mapanything.datasets.wai.blendedmvs",
    "DL3DVWAI": "mapanything.datasets.wai.dl3dv",
    "DynamicReplicaWAI": "mapanything.datasets.wai.dynamicreplica",
    "MegaDepthWAI": "mapanything.datasets.wai.megadepth",
    "MPSDWAI": "mapanything.datasets.wai.mpsd",
    "MVSSynthWAI": "mapanything.datasets.wai.mvs_synth",
    "ParallelDomain4DWAI": "mapanything.datasets.wai.paralleldomain4d",
    "SAILVOS3DWAI": "mapanything.datasets.wai.sailvos3d",
    "ScanNetPPWAI": "mapanything.datasets.wai.scannetpp",
    "SpringWAI": "mapanything.datasets.wai.spring",
    "TartanAirV2WBWAI": "mapanything.datasets.wai.tav2_wb",
    "UnrealStereo4KWAI": "mapanything.datasets.wai.unrealstereo4k",
}


def _optional_import_error(exc: Exception) -> ImportError:
    return ImportError(
        "The bundled MapAnything WAI reader could not be imported. "
        "Install this repository and its training dependencies with `pip install -e .` "
        "from the repository root; inspect the chained exception for a missing dependency."
    )


def _import_symbol(path_or_name: str) -> type:
    if "." in path_or_name:
        module_name, class_name = path_or_name.rsplit(".", 1)
    else:
        class_name = path_or_name
        try:
            module_name = _WAI_CLASS_MODULES[class_name]
        except KeyError as exc:
            known = ", ".join(sorted(_WAI_CLASS_MODULES))
            raise ValueError(f"Unknown WAI class {path_or_name!r}. Use a full import path or one of: {known}") from exc

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - provide an actionable optional-dependency message
        raise _optional_import_error(exc) from exc

    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(f"Could not find {class_name!r} in module {module_name!r}") from exc


def _to_plain_container(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _normalize_resolution(value: Any) -> Any:
    """Convert Hydra lists into the tuple shapes MapAnything expects."""
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) for v in value):
        return tuple(value)
    if isinstance(value, list) and all(isinstance(v, list) and len(v) == 2 for v in value):
        return [tuple(v) for v in value]
    return value


def _normalize_wai_kwargs(wai_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
    kwargs = dict(_to_plain_container(wai_kwargs) or {})
    if "resolution" in kwargs:
        kwargs["resolution"] = _normalize_resolution(kwargs["resolution"])
    return kwargs


@contextmanager
def _patched_attr(obj: object, name: str, value: Any) -> Iterator[None]:
    old_value = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old_value)


def _identity_crop_resize_if_necessary(
    *,
    image: Image.Image | np.ndarray,
    resolution: tuple[int, int] | list[int],
    depthmap: np.ndarray,
    intrinsics: np.ndarray,
    additional_quantities: Optional[list[np.ndarray]] = None,
):
    """Bypass MapAnything's training-resolution crop/resize.

    WAI readers call this with keyword arguments. Returning the inputs keeps
    dataset-specific loading and mask/depth filtering but leaves final
    geometry preprocessing to DVLT.
    """

    if isinstance(image, Image.Image):
        image = np.array(image)
    if additional_quantities is not None:
        return image, depthmap, intrinsics, additional_quantities
    return image, depthmap, intrinsics


class _WAIOSProxy:
    """Delegate ``os`` calls while tolerating an unused missing covisibility directory."""

    _unused_covisibility_name = "__dvlt_unused_covisibility__.npy"

    def __init__(self, original_os: object) -> None:
        self._original_os = original_os

    @staticmethod
    def _is_covisibility_v0(path: Any) -> bool:
        normalized = str(path).replace("\\", "/").rstrip("/")
        return normalized.endswith("/covisibility/v0")

    def listdir(self, path: Any) -> list[str]:
        is_covisibility_v0 = self._is_covisibility_v0(path)
        try:
            entries = list(self._original_os.listdir(path))
        except FileNotFoundError:
            if not is_covisibility_v0:
                raise
            entries = []
        if is_covisibility_v0 and not any(str(entry).endswith(".npy") for entry in entries):
            entries.append(self._unused_covisibility_name)
        return entries

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original_os, name)


def _rewrite_covisibility_path(path: Any, *, source_root: str | Path, fallback_root: str | Path) -> Any:
    """Redirect only a WAI scene's covisibility assets to a second data root."""

    source_path = Path(source_root)
    try:
        relative_path = Path(path).relative_to(source_path)
    except (TypeError, ValueError):
        return path
    if "covisibility" not in relative_path.parts:
        return path
    rewritten = Path(fallback_root) / relative_path
    return str(rewritten) if isinstance(path, str) else rewritten


class _WAICovisibilityOSProxy:
    """Delegate ``os`` calls while redirecting covisibility directory reads."""

    def __init__(self, original_os: object, *, source_root: str | Path, fallback_root: str | Path) -> None:
        self._original_os = original_os
        self._source_root = source_root
        self._fallback_root = fallback_root

    def listdir(self, path: Any) -> list[str]:
        path = _rewrite_covisibility_path(
            path,
            source_root=self._source_root,
            fallback_root=self._fallback_root,
        )
        return list(self._original_os.listdir(path))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original_os, name)


@contextmanager
def _patched_wai_covisibility_root(ds: object, fallback_root: str | Path) -> Iterator[None]:
    """Read WAI covisibility metadata from ``fallback_root`` without moving data."""

    try:
        module = importlib.import_module(ds.__class__.__module__)
    except Exception:  # noqa: BLE001 - leave third-party readers untouched if their module is unavailable
        yield
        return
    original_load_data = getattr(module, "load_data", None)
    module_os = getattr(module, "os", None)
    if original_load_data is None or module_os is None or not hasattr(module_os, "listdir"):
        yield
        return

    def load_data_from_fallback(path, *args, **kwargs):
        path = _rewrite_covisibility_path(path, source_root=ds.ROOT, fallback_root=fallback_root)
        return original_load_data(path, *args, **kwargs)

    with _patched_attr(module, "load_data", load_data_from_fallback):
        with _patched_attr(
            module,
            "os",
            _WAICovisibilityOSProxy(module_os, source_root=ds.ROOT, fallback_root=fallback_root),
        ):
            yield


@contextmanager
def _patched_wai_mmap_load(ds: object) -> Iterator[None]:
    """Skip WAI covisibility mmap loads when DVLT already fixed the view ids.

    Several WAI readers unconditionally load ``load_data(..., "mmap")`` before
    calling ``_sample_view_indices``. In ``sampling_mode: dvlt`` the adapter
    patches that sampler to return precomputed indices and never consults the
    covisibility matrix, so loading multi-GB matrices is pure overhead. Some
    readers also enumerate the covisibility directory before calling
    ``load_data``. Patch only their module-local ``os`` binding so a low-res
    runtime copy may omit that otherwise-unused directory.
    """

    try:
        module = importlib.import_module(ds.__class__.__module__)
    except Exception:  # noqa: BLE001 - this is only a performance patch
        yield
        return
    original_load_data = getattr(module, "load_data", None)
    if original_load_data is None:
        yield
        return

    def load_data_without_mmap(*args, **kwargs):
        format_type = kwargs.get("format_type")
        if len(args) >= 2:
            format_type = args[1]
        if format_type == "mmap":
            return np.empty((0, 0), dtype=np.float32)
        return original_load_data(*args, **kwargs)

    with _patched_attr(module, "load_data", load_data_without_mmap):
        module_os = getattr(module, "os", None)
        if module_os is None or not hasattr(module_os, "listdir"):
            yield
        else:
            with _patched_attr(module, "os", _WAIOSProxy(module_os)):
                yield


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, Image.Image):
        return np.array(value)
    return np.asarray(value)


def _as_uint8_rgb(image: Any) -> np.ndarray:
    arr = _as_numpy(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating) and np.nanmax(np.abs(arr)) <= 1.0:
        arr = arr * 255.0
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def _as_depth(depth: Any) -> np.ndarray:
    arr = _as_numpy(depth).astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    arr[~np.isfinite(arr)] = 0.0
    return np.ascontiguousarray(arr)


def _as_matrix(value: Any, *, shape: tuple[int, int]) -> np.ndarray:
    arr = _as_numpy(value).astype(np.float32)
    return np.ascontiguousarray(arr.reshape(shape))


def _frame_ids_from_views(views: list[dict[str, Any]], frame_names: list[Any]) -> np.ndarray:
    by_name = {str(name): idx for idx, name in enumerate(frame_names)}
    ids: list[int] = []
    for view in views:
        instance = str(view.get("instance", ""))
        candidates = [instance, Path(instance).name]
        if "/" in instance:
            candidates.append(instance.split("/", 1)[1])
        ids.append(next((by_name[c] for c in candidates if c in by_name), -1))
    return np.asarray(ids, dtype=np.int64)


def _apply_non_ambiguous_mask(depth: np.ndarray, view: dict[str, Any]) -> np.ndarray:
    if "non_ambiguous_mask" not in view:
        return depth
    non_ambiguous = _as_numpy(view["non_ambiguous_mask"]).astype(bool)
    if non_ambiguous.shape[:2] == depth.shape[:2]:
        return np.where(non_ambiguous, depth, 0.0).astype(np.float32)
    return depth


def _filter_sample_to_requested(sample: dict[str, Any], requested_fields: Optional[list[str]]) -> dict[str, Any]:
    if requested_fields is None:
        return sample
    metadata_keys = {
        DataField.SEQ_NAME,
        DataField.IDS,
        DataField.ORIGINAL_SIZES,
        DataField.SCALE_FACTOR,
        DataField.CONSISTENT_AUG,
        DataField.METRIC_SCALE,
        DataField.IS_SYNTHETIC,
    }
    keep_keys = metadata_keys.union(set(requested_fields))
    return {k: v for k, v in sample.items() if k in keep_keys and v is not None}


@contextmanager
def _patched_wai_reader(
    ds: object,
    *,
    disable_crop_resize: bool,
    selected_indices: Optional[np.ndarray] = None,
    covisibility_graph_cache: WAICovisibilityGraphCache | None = None,
    covisibility_fallback_root: str | Path | None = None,
    scene_name: str | None = None,
    invalid_indices: frozenset[int] = frozenset(),
) -> Iterator[None]:
    patchers: list[Callable[[], Any]] = []

    if disable_crop_resize:
        patchers.append(lambda: _patched_attr(ds, "_crop_resize_if_necessary", _identity_crop_resize_if_necessary))
    if covisibility_fallback_root is not None:
        patchers.append(lambda: _patched_wai_covisibility_root(ds, covisibility_fallback_root))

    sampler_override = None
    skip_wai_mmap = False
    if selected_indices is not None:
        selected_indices = np.asarray(selected_indices, dtype=np.int64)

        def fixed_sample_view_indices(
            num_views_to_sample,
            num_views_in_scene,
            scene_pairwise_covisibility,
            *args,
            **kwargs,
        ):  # noqa: ARG001
            if len(selected_indices) != num_views_to_sample:
                raise ValueError(f"Expected {num_views_to_sample} selected indices, got {len(selected_indices)}")
            return selected_indices

        sampler_override = fixed_sample_view_indices
        skip_wai_mmap = True
    elif covisibility_graph_cache is not None:
        if scene_name is None:
            raise ValueError("scene_name is required when using a WAI covisibility graph cache")

        def graph_sample_view_indices(
            num_views_to_sample,
            num_views_in_scene,
            scene_pairwise_covisibility,
            use_bidirectional_covis=True,
            *args,
            **kwargs,
        ):  # noqa: ARG001
            return sample_view_indices_from_graph(
                covisibility_graph_cache,
                scene_name=scene_name,
                num_views_to_sample=int(num_views_to_sample),
                num_views_in_scene=int(num_views_in_scene),
                rng=ds._rng,
                covisibility_thres=float(ds.covisibility_thres),
                use_bidirectional_covis=bool(use_bidirectional_covis),
            )

        sampler_override = graph_sample_view_indices
        skip_wai_mmap = True

    if invalid_indices:
        base_sampler = sampler_override or ds._sample_view_indices

        def valid_sample_view_indices(
            num_views_to_sample,
            num_views_in_scene,
            scene_pairwise_covisibility,
            *args,
            **kwargs,
        ):
            sampled = np.asarray(
                base_sampler(
                    num_views_to_sample,
                    num_views_in_scene,
                    scene_pairwise_covisibility,
                    *args,
                    **kwargs,
                ),
                dtype=np.int64,
            )
            valid = np.asarray(
                [index for index in range(int(num_views_in_scene)) if index not in invalid_indices], dtype=np.int64
            )
            if valid.size == 0:
                raise ValueError(f"WAI scene {scene_name!r} has no valid frames after cache preflight")
            bad_positions = np.asarray([index in invalid_indices for index in sampled], dtype=bool)
            if np.any(bad_positions):
                sampled = sampled.copy()
                sampled[bad_positions] = ds._rng.choice(valid, size=int(bad_positions.sum()), replace=True)
            return sampled

        sampler_override = valid_sample_view_indices

    if sampler_override is not None:
        if skip_wai_mmap:
            patchers.append(lambda: _patched_wai_mmap_load(ds))
        patchers.append(lambda: _patched_attr(ds, "_sample_view_indices", sampler_override))

    exits = []
    try:
        for make_patcher in patchers:
            ctx = make_patcher()
            exits.append(ctx)
            ctx.__enter__()
        yield
    finally:
        for ctx in reversed(exits):
            ctx.__exit__(None, None, None)


class MapAnythingWAITrainDataset(TrainDataset):
    """DVLT training wrapper for MapAnything WAI datasets."""

    def __init__(
        self,
        *args,
        wai_class: str,
        wai_kwargs: Optional[dict[str, Any]] = None,
        sampling_mode: str = _SAMPLING_DVLT,
        disable_wai_crop_resize: bool = True,
        covisibility_graph_cache_path: Optional[str] = None,
        covisibility_fallback_root: Optional[str] = None,
        virtual_size: Optional[int] = None,
        virtual_seed: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if sampling_mode not in {_SAMPLING_DVLT, _SAMPLING_WAI}:
            raise ValueError(f"sampling_mode must be 'dvlt' or 'wai', got {sampling_mode!r}")
        if virtual_size is not None and virtual_size <= 0:
            raise ValueError(f"virtual_size must be positive when provided, got {virtual_size}")

        self.wai_class = wai_class
        self.wai_kwargs = _normalize_wai_kwargs(wai_kwargs)
        self.sampling_mode = sampling_mode
        self.disable_wai_crop_resize = disable_wai_crop_resize
        self.covisibility_graph_cache_path = (
            str(covisibility_graph_cache_path) if covisibility_graph_cache_path else None
        )
        self.covisibility_fallback_root = str(covisibility_fallback_root) if covisibility_fallback_root else None
        self.virtual_size = virtual_size
        self.virtual_seed = virtual_seed

        self._wai_dataset = None
        self._covisibility_graph_cache: WAICovisibilityGraphCache | None = None
        self._scene_info_cache: dict[int, tuple[str, Path, dict[str, Any], list[Any]]] = {}
        self._train_asset_cache = None
        self._orientation_invalid_frames: dict[str, frozenset[int]] | None = None

    def __getstate__(self):
        """Drop process-local readers and parsed scene metadata before worker startup."""
        state = self.__dict__.copy()
        state["_wai_dataset"] = None
        state["_covisibility_graph_cache"] = None
        state["_scene_info_cache"] = {}
        return state

    def configure_train_asset_cache(self, cache) -> None:
        """Attach a preflighted metadata-only raw-source blacklist."""
        if cache.backend != "wai_raw_index":
            raise ValueError(f"MapAnything WAI requires a WAI cache, got {cache.backend!r}")
        if self._wai_dataset is not None:
            raise RuntimeError("Configure the WAI training asset cache before the lazy WAI reader is instantiated")
        self._train_asset_cache = cache
        self._orientation_invalid_frames = None

    @property
    def wai_dataset(self):
        if self._wai_dataset is None:
            cls = _import_symbol(self.wai_class)
            self._wai_dataset = cls(**self.wai_kwargs)
            if self._train_asset_cache is not None and self._train_asset_cache.backend == "wai_raw_index":
                invalid_scenes = self._train_asset_cache.invalid_scene_keys()
                if invalid_scenes:
                    self._wai_dataset.scenes = [
                        scene for scene in self._wai_dataset.scenes if str(scene) not in invalid_scenes
                    ]
                    self._wai_dataset.num_of_scenes = len(self._wai_dataset.scenes)
        return self._wai_dataset

    @property
    def covisibility_graph_cache(self) -> WAICovisibilityGraphCache | None:
        if self.covisibility_graph_cache_path is None:
            return None
        if self._covisibility_graph_cache is None:
            self._covisibility_graph_cache = WAICovisibilityGraphCache(self.covisibility_graph_cache_path)
        return self._covisibility_graph_cache

    def __len__(self) -> int:
        if self.virtual_size is not None:
            return int(self.virtual_size)
        return len(self.wai_dataset)

    def _map_virtual_index(self, seq_index: int) -> int:
        real_len = len(self.wai_dataset)
        if real_len <= 0:
            raise ValueError(f"WAI dataset {self.wai_class} is empty")
        if self.virtual_size is None:
            return seq_index % real_len
        rng = np.random.default_rng(self.virtual_seed + int(seq_index))
        return int(rng.integers(0, real_len))

    def _load_scene_info(self, real_seq_index: int) -> tuple[str, Path, dict[str, Any], list[Any]]:
        if real_seq_index not in self._scene_info_cache:
            try:
                from mapanything.utils.wai.core import load_data  # noqa: PLC0415 - lazy optional dependency
            except Exception as exc:  # noqa: BLE001
                raise _optional_import_error(exc) from exc

            ds = self.wai_dataset
            scene_name = str(ds.scenes[real_seq_index])
            scene_root = Path(ds.ROOT) / scene_name
            scene_meta = load_data(scene_root / "scene_meta.json", "scene_meta")
            frame_names = list(scene_meta["frame_names"].keys())
            scene_info = (scene_name, scene_root, scene_meta, frame_names)
            self._scene_info_cache = {real_seq_index: scene_info}
        return self._scene_info_cache[real_seq_index]

    def num_frames(self, seq_idx: int) -> int:
        real_idx = self._map_virtual_index(seq_idx)
        _, _, _, frame_names = self._load_scene_info(real_idx)
        return len(frame_names)

    def num_views(self, seq_idx: int) -> int:  # noqa: ARG002 - WAI scenes are sampled as frame sequences
        return 1

    def get_sequence_key(self, seq_idx: int) -> str:
        real_idx = self._map_virtual_index(seq_idx)
        scene_name = str(self.wai_dataset.scenes[real_idx])
        if self.virtual_size is None:
            return scene_name
        return f"virtual:{seq_idx}:{scene_name}"

    def prepare_source_orientation_scan(self) -> None:
        if self._train_asset_cache is None:
            self._orientation_invalid_frames = {}
        else:
            self._orientation_invalid_frames = self._train_asset_cache.invalid_frame_indices_by_scene()

    def get_sequence_image_sizes(self, seq_idx: int):
        """Read WAI frame dimensions from scene metadata, with an image-header fallback."""

        real_idx = self._map_virtual_index(seq_idx)
        ds = self.wai_dataset
        scene_name = str(ds.scenes[real_idx])
        scene_root = Path(ds.ROOT) / scene_name
        metadata_bytes = (scene_root / "scene_meta.json").read_bytes()
        try:
            import orjson  # noqa: PLC0415 - optional fast path already used by WAI

            scene_meta = orjson.loads(metadata_bytes)
        except ImportError:
            scene_meta = json.loads(metadata_bytes)
        if self._orientation_invalid_frames is None:
            raise RuntimeError("prepare_source_orientation_scan() must run before parallel WAI orientation scanning")
        invalid = self._orientation_invalid_frames.get(scene_name, frozenset())
        frames = scene_meta.get("frames", [])
        shared_height = scene_meta.get("h", scene_meta.get("height"))
        shared_width = scene_meta.get("w", scene_meta.get("width"))
        if scene_meta.get("shared_intrinsics") and shared_height is not None and shared_width is not None:
            for frame_idx in range(len(frames)):
                if frame_idx not in invalid:
                    yield int(shared_height), int(shared_width)
            return
        for frame_idx, frame in enumerate(frames):
            if frame_idx in invalid:
                continue
            height = frame.get("h", frame.get("height"))
            width = frame.get("w", frame.get("width"))
            if height is not None and width is not None:
                yield int(height), int(width)
                continue
            relative_path = frame.get("file_path") or frame.get("image_path") or frame.get("image")
            if not relative_path:
                raise ValueError(f"WAI frame {frame_idx} has neither h/w nor an image path")
            with Image.open(scene_root / str(relative_path)) as image:
                width, height = image.size
            yield int(height), int(width)

    def available_data_fields(self):
        return [
            DataField.IMAGES,
            DataField.EXTRINSICS_C2W,
            DataField.INTRINSICS,
            DataField.DEPTHS,
            DataField.WORLD_POINTS,
            DataField.POINT_MASKS,
        ]

    def _set_wai_rng(self, real_seq_index: int) -> None:
        # MultiSourceDataset seeds numpy per sample before calling get_data, so
        # this draw is deterministic for a given sampler seed.
        seed = int(np.random.randint(0, 2**32 - 1, dtype=np.uint32))
        self.wai_dataset._rng = np.random.default_rng(seed + real_seq_index)

    def _choose_dvlt_indices(self, real_seq_index: int, img_per_seq: int) -> np.ndarray:
        _, _, scene_meta, frame_names = self._load_scene_info(real_seq_index)
        full_seq_num = len(frame_names)
        if full_seq_num <= 0:
            raise ValueError(f"WAI scene index {real_seq_index} has no frames")

        invalid = self._invalid_frame_indices(real_seq_index)
        valid_indices = [index for index in range(full_seq_num) if index not in invalid]
        if not valid_indices:
            raise ValueError(f"WAI scene index {real_seq_index} has no valid frames after cache preflight")
        start_idx = random.choice(valid_indices)
        if img_per_seq == 1:
            return np.asarray([start_idx], dtype=np.int64)

        extrinsics = None
        if self.view_ranking == "pose":
            extrinsics = np.asarray(
                [
                    np.asarray(frame["transform_matrix"], dtype=np.float32).reshape(4, 4)
                    for frame in scene_meta["frames"]
                ]
            )
        indices = self.pick_neighbor_views(start_idx, img_per_seq, full_seq_num, extrinsics).astype(np.int64)
        for position, index in enumerate(indices):
            if int(index) in invalid:
                indices[position] = random.choice(valid_indices)
        return indices

    def _invalid_frame_indices(self, real_seq_index: int) -> frozenset[int]:
        if self._train_asset_cache is None:
            return frozenset()
        scene_name = str(self.wai_dataset.scenes[real_seq_index])
        return self._train_asset_cache.invalid_frame_indices(scene_name)

    def _call_wai_get_views(
        self,
        real_seq_index: int,
        img_per_seq: int,
        selected_indices: Optional[np.ndarray],
    ) -> list[dict[str, Any]]:
        ds = self.wai_dataset
        resolution = tuple(ds._resolutions[0])
        scene_name = str(ds.scenes[real_seq_index])
        graph_cache = self.covisibility_graph_cache if selected_indices is None else None
        with _patched_wai_reader(
            ds,
            disable_crop_resize=self.disable_wai_crop_resize,
            selected_indices=selected_indices,
            covisibility_graph_cache=graph_cache,
            covisibility_fallback_root=self.covisibility_fallback_root,
            scene_name=scene_name,
            invalid_indices=self._invalid_frame_indices(real_seq_index),
        ):
            return ds._get_views(real_seq_index, img_per_seq, resolution)

    def get_data(
        self,
        seq_index: int,
        data_fields: Optional[list[str]] = None,  # noqa: ARG002 - all core geometry fields are built together
        img_per_seq: Optional[int] = None,
        aspect_ratio: Optional[float] = None,
        target_hw: Optional[tuple[int, int]] = None,
    ) -> dict[str, Any]:
        assert img_per_seq is not None
        real_idx = self._map_virtual_index(seq_index)
        scene_name, _, _, frame_names = self._load_scene_info(real_idx)

        self._set_wai_rng(real_idx)
        selected_indices = None
        if self.sampling_mode == _SAMPLING_DVLT:
            selected_indices = self._choose_dvlt_indices(real_idx, img_per_seq)

        views = self._call_wai_get_views(real_idx, img_per_seq, selected_indices)
        if len(views) != img_per_seq:
            raise ValueError(f"WAI reader returned {len(views)} views, expected {img_per_seq}")

        target_hw = self.resolve_target_hw(aspect_ratio=aspect_ratio, target_hw=target_hw)
        imgs_out: list[np.ndarray] = []
        depths_out: list[np.ndarray] = []
        wp_out: list[np.ndarray] = []
        masks_out: list[np.ndarray] = []
        exts_out: list[np.ndarray] = []
        ks_out: list[np.ndarray] = []
        orig_sz: list[tuple[int, int]] = []

        consistent_aug = random.random() <= self.consistent_aug_ratio
        scale_aug_factor = sample_scale_aug_factor(self.scale_aug_max) if (consistent_aug and self.scale_aug) else None

        for view_idx, view in enumerate(views):
            img = _as_uint8_rgb(view["img"])
            depth = _as_depth(view["depthmap"])
            ext = _as_matrix(view["camera_pose"], shape=(4, 4))
            intrinsics = _as_matrix(view["camera_intrinsics"], shape=(3, 3))
            depth = _apply_non_ambiguous_mask(depth, view)

            (
                img_p,
                depth_p,
                ext_p,
                k_p,
                wp,
                _,
                mask,
            ) = self.prepare_view(
                image=img,
                depth_map=depth,
                extrinsics_c2w=ext,
                intrinsics=intrinsics,
                original_hw=np.asarray(img.shape[:2]),
                target_hw=target_hw,
                filepath=f"{self.name}_{scene_name}_{view_idx}.png",
                scale_aug_factor=scale_aug_factor,
            )

            if not consistent_aug and self.scale_aug:
                scale_aug_factor = sample_scale_aug_factor(self.scale_aug_max)

            imgs_out.append(img_p)
            depths_out.append(depth_p)
            exts_out.append(ext_p)
            ks_out.append(k_p)
            wp_out.append(wp)
            masks_out.append(mask)
            orig_sz.append(tuple(img.shape[:2]))

        ids = (
            selected_indices.astype(np.int64)
            if selected_indices is not None
            else _frame_ids_from_views(views, frame_names)
        )
        ds = self.wai_dataset
        sample = {
            DataField.SEQ_NAME: f"{self.name}_{scene_name}",
            DataField.IS_SYNTHETIC: bool(getattr(ds, "is_synthetic", False)),
            DataField.METRIC_SCALE: bool(getattr(ds, "is_metric_scale", False)),
            DataField.IDS: ids,
            DataField.IMAGES: imgs_out,
            DataField.DEPTHS: depths_out,
            DataField.EXTRINSICS_C2W: exts_out,
            DataField.INTRINSICS: ks_out,
            DataField.WORLD_POINTS: wp_out,
            DataField.POINT_MASKS: masks_out,
            DataField.ORIGINAL_SIZES: orig_sz,
            DataField.CONSISTENT_AUG: consistent_aug,
        }
        return sample


class MapAnythingWAIEvalDataset(EvalDataset):
    """DVLT evaluation wrapper for MapAnything WAI datasets."""

    def __init__(
        self,
        *args,
        wai_class: str,
        wai_kwargs: Optional[dict[str, Any]] = None,
        sampling_mode: str = _SAMPLING_DVLT,
        disable_wai_crop_resize: bool = True,
        covisibility_graph_cache_path: Optional[str] = None,
        covisibility_fallback_root: Optional[str] = None,
        max_scenes: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if sampling_mode not in {_SAMPLING_DVLT, _SAMPLING_WAI}:
            raise ValueError(f"sampling_mode must be 'dvlt' or 'wai', got {sampling_mode!r}")
        if max_scenes is not None and max_scenes <= 0:
            raise ValueError(f"max_scenes must be positive when provided, got {max_scenes}")

        self.wai_class = wai_class
        self.wai_kwargs = _normalize_wai_kwargs(wai_kwargs)
        self.sampling_mode = sampling_mode
        self.disable_wai_crop_resize = disable_wai_crop_resize
        self.covisibility_graph_cache_path = (
            str(covisibility_graph_cache_path) if covisibility_graph_cache_path else None
        )
        self.covisibility_fallback_root = str(covisibility_fallback_root) if covisibility_fallback_root else None
        self.max_scenes = max_scenes

        self._wai_dataset = None
        self._covisibility_graph_cache: WAICovisibilityGraphCache | None = None
        self._scene_info_cache: dict[int, tuple[str, Path, dict[str, Any], list[Any]]] = {}

    @property
    def wai_dataset(self):
        if self._wai_dataset is None:
            cls = _import_symbol(self.wai_class)
            self._wai_dataset = cls(**self.wai_kwargs)
        return self._wai_dataset

    @property
    def covisibility_graph_cache(self) -> WAICovisibilityGraphCache | None:
        if self.covisibility_graph_cache_path is None:
            return None
        if self._covisibility_graph_cache is None:
            self._covisibility_graph_cache = WAICovisibilityGraphCache(self.covisibility_graph_cache_path)
        return self._covisibility_graph_cache

    def __len__(self) -> int:
        base_len = len(self.wai_dataset)
        if self.max_scenes is None:
            return base_len
        return min(int(self.max_scenes), base_len)

    def _load_scene_info(self, seq_index: int) -> tuple[str, Path, dict[str, Any], list[Any]]:
        if seq_index not in self._scene_info_cache:
            try:
                from mapanything.utils.wai.core import load_data  # noqa: PLC0415 - lazy optional dependency
            except Exception as exc:  # noqa: BLE001
                raise _optional_import_error(exc) from exc

            ds = self.wai_dataset
            scene_name = str(ds.scenes[seq_index])
            scene_root = Path(ds.ROOT) / scene_name
            scene_meta = load_data(scene_root / "scene_meta.json", "scene_meta")
            frame_names = list(scene_meta["frame_names"].keys())
            scene_info = (scene_name, scene_root, scene_meta, frame_names)
            self._scene_info_cache = {seq_index: scene_info}
        return self._scene_info_cache[seq_index]

    def available_data_fields(self):
        return [
            DataField.IMAGES,
            DataField.EXTRINSICS_C2W,
            DataField.INTRINSICS,
            DataField.DEPTHS,
            DataField.WORLD_POINTS,
            DataField.POINT_MASKS,
        ]

    def _set_wai_rng(self, seq_index: int) -> None:
        seed = int(self.wai_kwargs.get("seed") or 0)
        self.wai_dataset._rng = np.random.default_rng(seed + seq_index)

    def _call_wai_get_views(
        self,
        seq_index: int,
        num_views_to_sample: int,
        selected_indices: Optional[np.ndarray],
    ) -> list[dict[str, Any]]:
        ds = self.wai_dataset
        resolution = tuple(ds._resolutions[0])
        scene_name = str(ds.scenes[seq_index])
        graph_cache = self.covisibility_graph_cache if selected_indices is None else None
        with _patched_wai_reader(
            ds,
            disable_crop_resize=self.disable_wai_crop_resize,
            selected_indices=selected_indices,
            covisibility_graph_cache=graph_cache,
            covisibility_fallback_root=self.covisibility_fallback_root,
            scene_name=scene_name,
        ):
            return ds._get_views(seq_index, num_views_to_sample, resolution)

    def get_data(self, seq_index: int, data_fields: Optional[list[str]] = None) -> dict[str, Any]:
        scene_name, _, scene_meta, frame_names = self._load_scene_info(seq_index)
        video_len = len(frame_names)
        if video_len <= 0:
            raise ValueError(f"WAI scene index {seq_index} has no frames")

        self._set_wai_rng(seq_index)

        all_c2w = None
        if self.view_ranking == "pose":
            all_c2w = np.asarray(
                [
                    np.asarray(frame["transform_matrix"], dtype=np.float32).reshape(4, 4)
                    for frame in scene_meta["frames"]
                ]
            )

        idxs = np.asarray(self._get_indices(video_len, self.max_frames, all_c2w), dtype=np.int64)
        if len(idxs) == 0:
            raise ValueError(f"WAI scene index {seq_index} produced no eval frame indices")
        target_num_views = len(idxs)

        if self.sampling_mode == _SAMPLING_DVLT:
            views = self._call_wai_get_views(seq_index, target_num_views, idxs)
        else:
            views = self._call_wai_get_views(seq_index, target_num_views, None)
            idxs = _frame_ids_from_views(views, frame_names)
        if len(views) != target_num_views:
            raise ValueError(f"WAI reader returned {len(views)} views, expected {target_num_views}")

        images: list[np.ndarray] = []
        depths: list[np.ndarray] = []
        exts: list[np.ndarray] = []
        ks: list[np.ndarray] = []

        for view in views:
            img = _as_uint8_rgb(view["img"])
            depth = _apply_non_ambiguous_mask(_as_depth(view["depthmap"]), view)
            ext = _as_matrix(view["camera_pose"], shape=(4, 4))
            intrinsics = _as_matrix(view["camera_intrinsics"], shape=(3, 3))

            images.append(img)
            depths.append(depth)
            exts.append(ext)
            ks.append(intrinsics)

        imgs_proc, depths_proc, ks_proc = self._preprocess_images_depths_intrinsics(images, depths, ks)

        wp_out, mask_out = [], []
        if depths_proc is not None and ks_proc is not None:
            for depth, ext, intrinsics in zip(depths_proc, exts, ks_proc, strict=False):
                wp, _, point_mask = depth_to_world_coords_points(depth, ext, intrinsics)
                wp_out.append(wp)
                mask_out.append(point_mask)
        else:
            wp_out = None
            mask_out = None

        ds = self.wai_dataset
        sample = {
            DataField.SEQ_NAME: f"{self.name}_{scene_name}",
            DataField.IS_SYNTHETIC: bool(getattr(ds, "is_synthetic", False)),
            DataField.METRIC_SCALE: bool(getattr(ds, "is_metric_scale", False)),
            DataField.IDS: idxs,
            DataField.IMAGES: imgs_proc,
            DataField.DEPTHS: depths_proc,
            DataField.EXTRINSICS_C2W: exts,
            DataField.INTRINSICS: ks_proc,
            DataField.WORLD_POINTS: wp_out,
            DataField.POINT_MASKS: mask_out,
            DataField.ORIGINAL_SIZES: [(im.shape[0], im.shape[1]) for im in images],
        }

        return _filter_sample_to_requested(sample, data_fields)
