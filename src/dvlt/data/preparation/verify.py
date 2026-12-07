"""Read-only, bounded checks of processed datasets with the release readers.

Checks decode selected frames and inspect their scene metadata. They do not
certify every asset, infer physical depth units from image values, construct
training caches, or replace the full inventory/checksum preflight.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import load_selection, selection_identity, validate_selection_file


WAI_READERS = {
    "ase_wai": ("ase", "ASEWAI"),
    "blendedmvs_wai": ("blendedmvs", "BlendedMVSWAI"),
    "dl3dv_wai": ("dl3dv", "DL3DVWAI"),
    "dynamicreplica_wai": ("dynamicreplica", "DynamicReplicaWAI"),
    "megadepth_wai": ("megadepth", "MegaDepthWAI"),
    "mpsd_wai": ("mpsd", "MPSDWAI"),
    "mvs_synth_wai": ("mvs_synth", "MVSSynthWAI"),
    "paralleldomain4d_wai": ("paralleldomain4d", "ParallelDomain4DWAI"),
    "sailvos3d_wai": ("sailvos3d", "SAILVOS3DWAI"),
    "scannetpp_wai": ("scannetpp", "ScanNetPPWAI"),
    "spring_wai": ("spring", "SpringWAI"),
    "tav2_wb_wai": ("tav2_wb", "TartanAirV2WBWAI"),
    "unrealstereo4k_wai": ("unrealstereo4k", "UnrealStereo4KWAI"),
    "eth3d_benchmark": ("eth3d", "ETH3DWAI"),
    "scannetpp_benchmark": ("scannetpp", "ScanNetPPWAI"),
    "tav2_wb_benchmark": ("tav2_wb", "TartanAirV2WBWAI"),
}
CUT3R_READERS = {
    "co3d_stream3r": "Stream3RCo3D",
    "wildrgbd_stream3r": "Stream3RWildRGBD",
    "arkitscenes_stream3r": "Stream3RARKitScenes",
    "scannet_stream3r": "Stream3RScanNet",
    "mapfree_stream3r": "Stream3RMapFree",
    "tartanair_stream3r": "Stream3RTartanAir",
    "hypersim_stream3r": "Stream3RHyperSim",
    "omniworld_stream3r": "Stream3ROmniWorldGame",
    "vkitti_stream3r": "Stream3RVKITTI2",
}
MASK_READERS = {"blendedmvs", "dl3dv", "megadepth", "mpsd", "spring", "tav2_wb"}


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _safe_child(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Expected a relative dataset identifier: {relative!r}")
    # Dataset roots themselves may be symlinks. Scene-local assets may also be
    # symlinked (e.g. the full-resolution UnrealStereo4K covisibility graph).
    return path


def _frame_check(image, depth, intrinsic, pose) -> dict[str, Any]:
    image, depth, intrinsic, pose = map(_array, (image, depth, intrinsic, pose))
    if image.ndim != 3 or image.shape[-1] != 3 or depth.ndim != 2 or depth.shape != image.shape[:2]:
        raise ValueError(f"RGB/depth shapes are not aligned: {image.shape}, {depth.shape}")
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all() or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Invalid finite pinhole intrinsics")
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-4):
        raise ValueError("Invalid camera-to-world transform")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.02) or not np.isclose(
        np.linalg.det(rotation), 1, atol=0.02
    ):
        raise ValueError("Camera rotation is not a right-handed orthonormal matrix")
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        raise ValueError("Decoded frame has no positive finite depth")
    return {
        "image_shape": list(image.shape),
        "depth_shape": list(depth.shape),
        "valid_depth_fraction": float(valid.mean()),
        "positive_depth_median": float(np.median(depth[valid])),
        "camera_convention": "camera_to_world_opencv",
        "physical_units_independently_verified": False,
    }


def _matrix(scene: Path, metadata: dict, *, benchmark: bool) -> tuple[Path, np.ndarray]:
    declaration = metadata.get("scene_modalities", {}).get("pairwise_covisibility")
    if benchmark:
        if not declaration or declaration.get("format") != "mmap" or not declaration.get("scene_key"):
            raise ValueError("Benchmark requires an explicit pairwise_covisibility mmap declaration")
        path = _safe_child(scene, declaration["scene_key"])
    else:
        # This is exactly the v0 directory used by all released WAI readers.
        candidates = sorted((scene / "covisibility" / "v0").glob("*.npy"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one WAI v0 covisibility matrix, found {len(candidates)}")
        path = candidates[0]
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    count = len(metadata["frames"])
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.dtype.kind != "f":
        raise ValueError("Covisibility matrix must be a square floating-point array")
    if matrix.shape[0] != count:
        raise ValueError(f"Frame/covisibility alignment mismatch: {count} frames and {matrix.shape} matrix")
    return path, matrix


def verify_covisibility_graph(
    cache_path: str | Path, source_root: str | Path, *, scenes: list[str], max_frames: int = 2, threshold: float = 0.25
) -> dict[str, Any]:
    """Check graph header/counts and bounded rows against their dense source.

    The old HDF5 format does not store frame-name hashes. Comparing selected
    source rows checks their content without claiming an all-row identity check.
    """
    import h5py

    from dvlt.data.datasets.parser.wai_covisibility_graph import DATASET_NAME, EDGE_SEMANTICS, WAICovisibilityGraphCache

    if max_frames < 1 or not scenes:
        raise ValueError("Provide at least one scene and one frame")
    with h5py.File(cache_path, "r") as handle:
        for key, expected in (
            ("dataset", DATASET_NAME),
            ("covisibility_version", "v0"),
            ("edge_semantics", EDGE_SEMANTICS),
        ):
            actual = handle.attrs.get(key)
            if isinstance(actual, bytes):
                actual = actual.decode()
            if actual != expected:
                raise ValueError(f"Graph {key} mismatch: expected {expected!r}, got {actual!r}")
    graph = WAICovisibilityGraphCache(cache_path)
    checked = []
    try:
        graph.validate_sampler_settings(covisibility_thres=threshold, use_bidirectional_covis=True)
        for name in scenes:
            scene = _safe_child(Path(source_root), name)
            metadata = json.loads((scene / "scene_meta.json").read_text())
            _, matrix = _matrix(scene, metadata, benchmark=False)
            count = len(metadata["frames"])
            if graph.num_frames(name) != count:
                raise ValueError(f"Graph frame count differs for {name}")
            for index in range(min(max_frames, count)):
                row = np.asarray(matrix[index, :count], dtype=np.float32)
                column = np.asarray(matrix[:count, index], dtype=np.float32)
                scores = ((row + column) * 0.5) / (np.float32(matrix[index, index]) + 1e-8)
                scores[index] = 0
                expected = np.flatnonzero(scores > threshold)
                actual = graph.neighbors(name, index, expected_num_frames=count)
                if not np.array_equal(actual, expected):
                    raise ValueError(f"Graph neighbors differ from dense source in {name}, frame {index}")
            checked.append({"scene": name, "frames": min(max_frames, count), "scene_frame_count": count})
    finally:
        graph.close()
    return {"ok": True, "coverage": "bounded_rows", "scenes": checked}


def _verify_wai(dataset_id, root, metadata_root, split, scenes, max_scenes, max_frames, covisibility_root):
    import torch

    from dvlt.data.datasets.parser.mapanything_wai import _patched_wai_reader
    from mapanything.utils.wai.core import load_data, load_frame

    if metadata_root is None:
        raise ValueError("WAI verification requires metadata_root")
    identity = selection_identity(dataset_id, split)
    validate_selection_file(dataset_id, split, Path(metadata_root) / identity["target"])
    ordered = load_selection(dataset_id, split)
    chosen = list(scenes) if scenes is not None else ordered[:max_scenes]
    if (
        not chosen
        or len(chosen) > max_scenes
        or len(set(chosen)) != len(chosen)
        or any(name not in ordered for name in chosen)
    ):
        raise ValueError("Selected scenes must be unique released split members within max_scenes")
    module_name, class_name = WAI_READERS[dataset_id]
    cls = getattr(importlib.import_module(f"mapanything.datasets.wai.{module_name}"), class_name)
    benchmark = dataset_id.endswith("_benchmark")
    modalities = ["image", "rendered_depth" if module_name == "scannetpp" else "depth"]
    if module_name == "dl3dv":
        modalities = ["image", "pred_depth/mvsanywhere", "depth_confidence/mvsanywhere"]
    if module_name in MASK_READERS:
        modalities.append("pred_mask/moge2")
    if module_name == "spring":
        modalities.append("skymask")
    records = []
    for name in chosen:
        scene = _safe_child(root, name)
        metadata = load_data(scene / "scene_meta.json", "scene_meta")
        frame_ids = [f["frame_name"] for f in metadata["frames"]]
        if not frame_ids or len(set(frame_ids)) != len(frame_ids) or list(metadata["frame_names"]) != frame_ids:
            raise ValueError(f"Duplicate or reordered frame metadata: {name}")
        count = min(max_frames, len(frame_ids))
        covis_scene = _safe_child(Path(covisibility_root), name) if covisibility_root else scene
        matrix_path, matrix = _matrix(covis_scene, metadata, benchmark=benchmark)
        selected_rows = np.asarray(matrix[:count, :])
        if not np.isfinite(selected_rows).all() or np.any(selected_rows < 0):
            raise ValueError(f"Invalid covisibility values in sampled rows: {name}")
        del selected_rows, matrix
        # The raw modality pass catches absent masks/depth variants before any
        # dataset-specific resize or mask operation can obscure the input issue.
        for frame_id in frame_ids[:count]:
            raw = load_frame(scene, frame_id, modalities=modalities, scene_meta=metadata)
            if raw.get("camera_model") != "PINHOLE":
                raise ValueError("Prepared WAI assets must use pinhole camera metadata")
            if raw["frame_name"] != frame_id:
                raise ValueError("WAI reader changed the selected frame order")
        kwargs = dict(
            ROOT=str(root),
            dataset_metadata_dir=str(metadata_root),
            split=split,
            num_views=count,
            resolution=(518, 518),
            transform="imgnorm",
            data_norm_type="identity",
            seed=777,
            covisibility_thres=0.025 if module_name == "eth3d" else (0.15 if module_name == "mpsd" else 0.25),
            sample_specific_scene=True,
            specific_scene_name=name,
        )
        reader = cls(**kwargs)
        reader._rng = np.random.default_rng(777)
        with torch.no_grad(), _patched_wai_reader(reader, disable_crop_resize=True, selected_indices=np.arange(count)):
            views = reader._get_views(0, count, (518, 518))
        if len(views) != count:
            raise ValueError("WAI reader returned an unexpected frame count")
        frames = []
        for frame_id, view in zip(frame_ids, views, strict=False):
            result = _frame_check(view["img"], view["depthmap"], view["camera_intrinsics"], view["camera_pose"])
            result["frame_id"] = frame_id
            frames.append(result)
        records.append(
            {
                "scene": name,
                "scene_frame_count": len(frame_ids),
                "frames": frames,
                "frame_order_sha256": hashlib.sha256(json.dumps(frame_ids, separators=(",", ":")).encode()).hexdigest(),
                "required_modalities": modalities,
                "covisibility_file": matrix_path.name,
            }
        )
    return {"reader": f"{cls.__module__}.{cls.__name__}", "selection": identity, "scenes": records}


def _directories(path: Path):
    return sorted(child for child in path.iterdir() if child.is_dir())


def _cut_sequence_names(dataset_id, root, split, max_scenes):
    """Discover only directory/selection metadata, stopping before extra scenes."""
    if dataset_id in {"co3d_stream3r", "wildrgbd_stream3r"}:
        value = load_selection(dataset_id, split)
        return list(
            islice(
                (f"{category}/{instance}" for category in sorted(value) for instance in sorted(value[category])),
                max_scenes,
            )
        )
    if dataset_id == "scannet_stream3r":
        prefix = "scans_train" if split == "train" else "scans_test"
        return [f"{prefix}/{p.name}" for p in _directories(root / prefix) if p.name.startswith("scene")][:max_scenes]
    if dataset_id == "arkitscenes_stream3r":
        prefix = "Training" if split == "train" else "Test"
        return [f"{prefix}/{p.name}" for p in _directories(root / prefix)][:max_scenes]
    if dataset_id == "mapfree_stream3r":
        return list(
            islice(
                (
                    f"{scene.name}/{dense.name}"
                    for scene in _directories(root)
                    for dense in _directories(scene)
                    if dense.name.startswith("dense")
                ),
                max_scenes,
            )
        )
    if dataset_id == "vkitti_stream3r":
        scene_dirs = _directories(root)
        scene_dirs = scene_dirs[:-1] if split == "train" else scene_dirs[-1:]
        return list(
            islice(
                (
                    f"{scene.name}/{variant.name}/{camera}"
                    for scene in scene_dirs
                    for variant in _directories(scene)
                    for camera in ("Camera_0", "Camera_1")
                ),
                max_scenes,
            )
        )
    if dataset_id == "hypersim_stream3r":
        from dvlt.data.sources.datasets.stream3r_cut3r import Stream3RHyperSim

        return list(
            islice(
                (
                    f"{scene.name}/{sub.name}"
                    for scene in _directories(root)
                    if scene.name not in Stream3RHyperSim._broken_scenes
                    for sub in _directories(scene)
                ),
                max_scenes,
            )
        )
    if dataset_id == "tartanair_stream3r":
        return list(
            islice(
                (
                    f"{scene.name}/{difficulty.name}/{sequence.name}"
                    for scene in _directories(root)
                    for difficulty in _directories(scene)
                    for sequence in _directories(difficulty)
                ),
                max_scenes,
            )
        )
    if dataset_id == "omniworld_stream3r":

        def names():
            for scene in _directories(root):
                info = json.loads((scene / "split_info.json").read_text())
                for index, frames in enumerate(info["split"]):
                    if frames:
                        yield f"{scene.name}/split_{index}"

        return list(islice(names(), max_scenes))
    raise ValueError(f"Unsupported CUT3R source: {dataset_id}")


def _cut_sequence(dataset_id, root, name, split):
    from dvlt.data.sources.datasets.stream3r_cut3r import _SequenceInfo

    scene = _safe_child(root, name)
    if dataset_id == "scannet_stream3r" and (not name.startswith("scans_train/scene") or len(Path(name).parts) != 2):
        raise ValueError("ScanNet sequence is outside the released training split")
    if dataset_id == "arkitscenes_stream3r" and (not name.startswith("Training/") or len(Path(name).parts) != 2):
        raise ValueError("ARKitScenes sequence is outside the released training split")
    if dataset_id == "vkitti_stream3r":
        training_scenes = {p.name for p in _directories(root)[:-1]}
        if Path(name).parts[0] not in training_scenes:
            raise ValueError("VKITTI2 sequence is outside the released training split")
    if dataset_id == "hypersim_stream3r":
        from dvlt.data.sources.datasets.stream3r_cut3r import Stream3RHyperSim

        if Path(name).parts[0] in Stream3RHyperSim._broken_scenes:
            raise ValueError("HyperSim sequence is excluded by the released protocol")
    required = {}
    if dataset_id == "scannet_stream3r":
        required = {key: scene / key for key in ("color", "depth", "cam")}
    elif dataset_id == "arkitscenes_stream3r":
        required = {key: scene / key for key in ("vga_wide", "lowres_depth")}
        with np.load(scene / "new_scene_metadata.npz", allow_pickle=True) as metadata:
            if "pairs" not in metadata or np.asarray(metadata["pairs"]).size == 0:
                raise ValueError("ARKitScenes covisibility pairs are missing or empty")
            pairs = np.asarray(metadata["pairs"])
            if pairs.ndim != 2 or pairs.shape[1] != 3 or not np.isfinite(pairs).all():
                raise ValueError("Invalid ARKitScenes pairs shape or values")
            if np.any(pairs[:, :2] < 0) or np.any(pairs[:, :2] >= len(metadata["images"])):
                raise ValueError("ARKitScenes pairs reference unknown frames")
            if np.any(pairs[:, :2] != np.floor(pairs[:, :2])):
                raise ValueError("ARKitScenes pair frame IDs must be integers")
    elif dataset_id == "mapfree_stream3r":
        required = {key: scene / key for key in ("rgb", "depth", "cam", "sky_mask")}
        if not (root / "cached_metadata_50_col_only.h5").is_file() and not (scene.parent / "metadata.pkl").is_file():
            raise ValueError("MapFree covisibility HDF5 and per-scene metadata.pkl are both missing")
    elif dataset_id in {"co3d_stream3r", "wildrgbd_stream3r"}:
        category, instance = name.split("/", 1)
        selected = load_selection(dataset_id, split)
        if category not in selected or instance not in selected[category]:
            raise ValueError("Sequence is not in the released selection")
        fields = ("images", "depths") if dataset_id == "co3d_stream3r" else ("rgb", "depth", "metadata")
        required = {key: scene / key for key in fields}
        required["frame_ids"] = selected[category][instance]
    elif dataset_id == "omniworld_stream3r":
        scene_name, split_name = name.split("/")
        scene = _safe_child(root, scene_name)
        index = int(split_name.removeprefix("split_"))
        required = {
            "camera_json": scene / "camera" / f"{split_name}.json",
            "frame_ids": json.loads((scene / "split_info.json").read_text())["split"][index],
        }
    for key, path in required.items():
        if isinstance(path, Path) and not path.exists():
            raise FileNotFoundError(f"Required {key} is missing: {path}")
    return _SequenceInfo(key=name, root=scene, required_dirs=required)


def _mapfree_metadata_check(reader, scene_index, frame_count, *, max_pickle_bytes):
    """Inspect selected anchor edges; never load the multi-GB HDF5 groups array."""
    import pickle

    scene = reader.sequences[scene_index]
    h5_path = reader._mapfree_h5_path
    pickle_path = scene.root.parent / "metadata.pkl"
    result = {"active_format": "hdf5" if h5_path.is_file() else "pickle", "anchors": []}
    payload = None
    if pickle_path.is_file() and pickle_path.stat().st_size <= max_pickle_bytes:
        with pickle_path.open("rb") as stream:
            payload = pickle.load(stream)  # Trusted local dataset preprocessing metadata.
    elif pickle_path.is_file():
        result["pickle_comparison"] = "not_checked_size_exceeds_bound"
    else:
        result["pickle_comparison"] = "not_available"
    if not h5_path.is_file() and payload is None:
        raise ValueError("MapFree pickle-only verification exceeds the configured metadata read bound")
    frames = reader._sequence_frames(scene_index)
    for index in range(frame_count):
        neighbors = reader._covisibility_neighbors(scene_index, index)
        if neighbors.size and (
            not np.isfinite(neighbors).all() or np.any(neighbors[:, 0] < 0) or np.any(neighbors[:, 0] >= len(frames))
        ):
            raise ValueError("Invalid MapFree covisibility neighbor IDs or scores")
        row = {"frame_index": index, "neighbor_count": len(neighbors)}
        if payload is not None and h5_path.is_file():
            frame = frames[index]
            key = (int(frame.metadata["dense_id"]), int(frame.metadata["frame_id"]))
            source_edges = {tuple(map(int, edge)): float(score) for edge, score in payload.get(key, [])}
            for neighbor_index, score in neighbors:
                target = frames[int(neighbor_index)]
                edge = (int(target.metadata["dense_id"]), int(target.metadata["frame_id"]))
                if edge not in source_edges or not np.isclose(score, source_edges[edge], rtol=1e-5, atol=1e-6):
                    raise ValueError("MapFree HDF5 edge disagrees with per-scene source metadata")
            row["hdf5_edges_match_pickle"] = True
            row["pickle_edge_count"] = len(source_edges)
            result["pickle_comparison"] = "bounded_hdf5_edges_checked_not_full_graph_equivalence"
        result["anchors"].append(row)
    return result


def _verify_cut3r(dataset_id, root, split, scenes, max_scenes, max_frames, max_pickle_bytes):
    from dvlt.data.sources.datasets import DataField
    from dvlt.data.sources.datasets import stream3r_cut3r as module

    if split != "train":
        raise ValueError("The released CUT3R mixture specifies only the train split")
    identity = None
    if dataset_id in {"co3d_stream3r", "wildrgbd_stream3r"}:
        identity = validate_selection_file(dataset_id, split, root / "selected_seqs_train.json")
    chosen = list(scenes) if scenes is not None else _cut_sequence_names(dataset_id, root, split, max_scenes)
    if not chosen or len(chosen) > max_scenes or len(set(chosen)) != len(chosen):
        raise ValueError("No unique sequences selected within max_scenes")
    sequences = [_cut_sequence(dataset_id, root, name, split) for name in chosen]
    cls = getattr(module, CUT3R_READERS[dataset_id])
    # Limit discovery to named scenes while preserving the actual reader's
    # frame indexing, camera/depth conversion and mask implementation.
    bounded_cls = type("BoundedDataset", (cls,), {"_discover_sequences": lambda self: sequences})
    reader = bounded_cls(str(root), split=split, validate_counts=False)
    records = []
    fields = [DataField.IMAGE_RGB, DataField.DEPTH, DataField.CAMERA_C2W_TRANSFORM, DataField.CAMERA_INTRINSICS]
    for scene_index, sequence in enumerate(reader.sequences):
        frames = reader._sequence_frames(scene_index)
        frame_names = [frame.rgb_path.relative_to(sequence.root).as_posix() for frame in frames]
        if len(set(frame_names)) != len(frame_names):
            raise ValueError("Sequence metadata contains duplicate frame names")
        count = min(max_frames, len(frames))
        data = reader.read(scene_index, frame_idxs=list(range(count)), view_idxs=[0] * count, data_fields=fields)
        checked = []
        for index in range(count):
            image = _array(data[DataField.IMAGE_RGB][index]).transpose(1, 2, 0)
            depth = data[DataField.DEPTH][index]
            fx, fy, cx, cy = _array(data[DataField.CAMERA_INTRINSICS][index])
            intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            result = _frame_check(image, depth, intrinsic, data[DataField.CAMERA_C2W_TRANSFORM][index])
            result["frame_id"] = frames[index].rgb_path.name
            result["reader_depth_scale"] = reader._depth_scale
            result["metric_depth"] = bool(reader.get_dataset_metadata().is_metric_scale)
            checked.append(result)
        record = {
            "scene": sequence.key,
            "scene_frame_count": len(frames),
            "frames": checked,
            "frame_order_sha256": hashlib.sha256(json.dumps(frame_names, separators=(",", ":")).encode()).hexdigest(),
        }
        if dataset_id == "mapfree_stream3r":
            record["covisibility"] = _mapfree_metadata_check(
                reader, scene_index, count, max_pickle_bytes=max_pickle_bytes
            )
        if dataset_id == "arkitscenes_stream3r":
            record["covisibility"] = {
                "active_format": "pairs",
                "neighbor_counts": [len(reader._covisibility_neighbors(scene_index, i)) for i in range(count)],
            }
        records.append(record)
    return {"reader": f"{cls.__module__}.{cls.__name__}", "selection": identity, "scenes": records}


def verify_dataset(
    dataset_id: str,
    output_root: str | Path,
    metadata_root: str | Path | None = None,
    split: str = "train",
    scenes: list[str] | None = None,
    max_scenes: int = 1,
    max_frames: int = 2,
    covisibility_root: str | Path | None = None,
    max_pickle_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Check selected processed scenes on CPU without changing any source files.

    ``output_root`` names one dataset directory (not its shared parent).
    Benchmark IDs require ``split='test'``. Reports explicitly distinguish a
    bounded pass from full data/cache readiness. Missing selected scenes fail;
    another locally available scene is never substituted.
    """
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (max_scenes, max_frames, max_pickle_bytes)
    ):
        raise ValueError("Verification bounds must be positive integers")
    if dataset_id not in WAI_READERS and dataset_id not in CUT3R_READERS:
        raise ValueError(f"Unknown dataset: {dataset_id}")
    report = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "split": split,
        "ok": False,
        "coverage": "bounded",
        "max_scenes": max_scenes,
        "max_frames_per_scene": max_frames,
        "full_integrity_verified": False,
        "training_cache_ready": False,
        "errors": [],
    }
    try:
        root = Path(output_root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Processed dataset root is missing: {root}")
        if dataset_id.endswith("_benchmark") and split != "test":
            raise ValueError("Benchmark verification requires split='test'")
        if dataset_id in WAI_READERS:
            detail = _verify_wai(
                dataset_id, root, metadata_root, split, scenes, max_scenes, max_frames, covisibility_root
            )
        else:
            detail = _verify_cut3r(dataset_id, root, split, scenes, max_scenes, max_frames, max_pickle_bytes)
        report.update(detail)
        report["checked_scenes"] = len(detail["scenes"])
        report["checked_frames"] = sum(len(row["frames"]) for row in detail["scenes"])
        report["ok"] = True
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, AssertionError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report
