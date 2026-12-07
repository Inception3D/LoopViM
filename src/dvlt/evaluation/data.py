"""Fixed WAI benchmark samples shared by every evaluated model.

Frame decoding and preprocessing follow the Apache-2.0 MapAnything WAI
readers bundled in ``third_party/map-anything`` (Meta Platforms, Inc. and
affiliates). The manifest fixes sampling before model-specific resizing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import cv2
import numpy as np

from dvlt.data.preparation.protocol import load_selection, validate_selection_file
from mapanything.datasets.base.base_dataset import BaseDataset
from mapanything.utils.wai.core import load_data, load_frame


VIEWS = (2, 4, 8, 16, 24, 32, 50, 100)
DATASETS = {
    "ETH3DWAI": {
        "directory": "eth3d",
        "selection": "eth3d_benchmark",
        "scenes": 13,
        "threshold": 0.025,
        "label": "ETH3D",
    },
    "ScanNetPPWAI": {
        "directory": "scannetppv2",
        "selection": "scannetpp_benchmark",
        "scenes": 30,
        "threshold": 0.25,
        "label": "ScanNetPP",
    },
    "TartanAirV2WBWAI": {
        "directory": "tav2_wb",
        "selection": "tav2_wb_benchmark",
        "scenes": 5,
        "threshold": 0.25,
        "label": "TartanAirV2WB",
    },
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(value: str, root: Path) -> Path:
    """Resolve a portable manifest path, rejecting traversal and escaping links."""
    relative = PurePosixPath(value)
    if not value or relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise ValueError(f"Expected a relative path within the data root: {value!r}")
    result = root.joinpath(*relative.parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the data root: {value!r}")
    return result


def _canonical_matrix(scene_root: Path, metadata: dict[str, Any]) -> Path:
    """Use the declared matrix; never infer a choice from directory order."""
    entry = metadata.get("scene_modalities", {}).get("pairwise_covisibility")
    if not isinstance(entry, dict) or not isinstance(entry.get("scene_key"), str):
        raise ValueError(f"Missing explicit pairwise_covisibility scene_key in {scene_root.name}")
    if entry.get("format") != "mmap":
        raise ValueError(f"Expected mmap pairwise_covisibility in {scene_root.name}")
    path = _relative_path(entry["scene_key"], scene_root)
    if not path.is_file():
        raise FileNotFoundError(f"Declared covisibility matrix does not exist: {path}")
    return path


def prepare_samples(
    data_root: str | Path,
    metadata_root: str | Path,
    output_path: str | Path,
    views: Sequence[int] = VIEWS,
    data_seed: int = 777,
) -> dict[str, Any]:
    """Write a new manifest of 48 scenes and ten samples per scene/view count.

    Only scene metadata, split lists and covisibility matrices are read. The
    permutation and repetition seeds match ``ResizedDataset.set_epoch(0)``.
    Each sample also stores the generator state after view selection, keeping
    downstream WAI RNG metadata identical when loading the fixed frames.
    Existing output files are never overwritten.
    """
    data_root, metadata_root, output_path = Path(data_root), Path(metadata_root), Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    views = tuple(int(value) for value in views)
    if not views or any(value < 2 for value in views) or len(set(views)) != len(views):
        raise ValueError("View counts must be unique integers of at least two")
    if not isinstance(data_seed, int) or data_seed <= 0:
        raise ValueError("data_seed must be a positive integer")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "data_seed": data_seed,
        "epoch": 0,
        "permutation_seed": 777,
        "repetitions": 10,
        "views": list(views),
        "datasets": {},
        "scenes": [],
        "samples": [],
    }
    for dataset_id, info in DATASETS.items():
        split_relative = f"test/{info['directory']}_scene_list_test.npy"
        split_path = _relative_path(split_relative, metadata_root)
        validate_selection_file(info["selection"], "test", split_path)
        scene_names = load_selection(info["selection"], "test")
        sampler = BaseDataset(
            num_views=2,
            resolution=2,
            transform="imgnorm",
            data_norm_type="identity",
            covisibility_thres=info["threshold"],
            seed=data_seed,
            max_num_retries=0,
        )
        scene_records, matrices = [], []
        for scene_index, scene_name in enumerate(scene_names):
            scene_relative = f"{info['directory']}/{scene_name}"
            scene_root = _relative_path(scene_relative, data_root)
            meta_path = scene_root / "scene_meta.json"
            metadata = load_data(meta_path, "scene_meta")
            frame_ids = [frame["frame_name"] for frame in metadata["frames"]]
            if not frame_ids or len(set(frame_ids)) != len(frame_ids) or not all(isinstance(x, str) for x in frame_ids):
                raise ValueError(f"Invalid or duplicate frame names in {scene_relative}")
            matrix_path = _canonical_matrix(scene_root, metadata)
            matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
            if matrix.shape != (len(frame_ids), len(frame_ids)) or matrix.dtype.kind != "f":
                raise ValueError(f"Invalid covisibility matrix shape/dtype in {scene_relative}")
            record = {
                "scene_id": f"{dataset_id}/{scene_name}",
                "dataset_id": dataset_id,
                "scene_index": scene_index,
                "name": scene_name,
                "path": scene_relative,
                "metadata_sha256": file_sha256(meta_path),
                "matrix_path": matrix_path.relative_to(data_root).as_posix(),
                "matrix_sha256": file_sha256(matrix_path),
                "frame_ids": frame_ids,
            }
            scene_records.append(record)
            matrices.append(matrix)
        manifest["scenes"].extend(scene_records)
        manifest["datasets"][dataset_id] = {
            "scene_count": len(scene_names),
            "samples_per_view": len(scene_names) * 10,
            "split_path": split_relative,
            "split_sha256": file_sha256(split_path),
            "covisibility_threshold": info["threshold"],
        }
        permutation = np.random.default_rng(777).permutation(len(scene_names))
        for num_views in views:
            for repetition in range(10):
                for position, scene_index in enumerate(permutation):
                    scene_index = int(scene_index)
                    record = scene_records[scene_index]
                    seed = data_seed + repetition + scene_index
                    sampler._rng = np.random.default_rng(seed)
                    indices = sampler._sample_view_indices(num_views, len(record["frame_ids"]), matrices[scene_index])
                    if len(indices) != num_views:
                        raise ValueError(f"Wrong sample size in {record['scene_id']}")
                    sample_index = repetition * len(scene_names) + position
                    manifest["samples"].append(
                        {
                            "sample_id": f"{dataset_id}/v{num_views:04d}/s{sample_index:04d}",
                            "sample_index": sample_index,
                            "dataset_id": dataset_id,
                            "views": num_views,
                            "scene_id": record["scene_id"],
                            "scene_index": scene_index,
                            "repetition": repetition,
                            "seed": seed,
                            "frame_ids": [record["frame_ids"][int(index)] for index in indices],
                            "rng_state": sampler._rng.bit_generator.state,
                        }
                    )
        del matrices
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return manifest


def validate_manifest(sample_manifest_path: str | Path, data_root: str | Path) -> dict[str, Any]:
    """Verify scene metadata and matrix hashes once before starting workers."""
    manifest = json.loads(Path(sample_manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported sample manifest schema")
    root = Path(data_root)
    for scene in manifest["scenes"]:
        checks = (
            (_relative_path(scene["path"], root) / "scene_meta.json", scene["metadata_sha256"]),
            (_relative_path(scene["matrix_path"], root), scene["matrix_sha256"]),
        )
        for path, expected in checks:
            if file_sha256(path) != expected:
                raise ValueError(f"Benchmark input changed: {path}")
    return manifest


def benchmark_resolution(dataset_id: str, resolution: int | Sequence[int]) -> tuple[int, int]:
    """Translate a model's native width to the benchmark's per-dataset shape."""
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown benchmark dataset: {dataset_id}")
    if isinstance(resolution, int):
        heights = {504: 322, 512: 336, 518: 336}
        if resolution not in heights:
            raise ValueError("Pass an explicit (width, height) for nonstandard benchmark resolutions")
        return (resolution, resolution if dataset_id == "TartanAirV2WBWAI" else heights[resolution])
    if len(resolution) != 2 or any(not isinstance(value, int) or value <= 0 for value in resolution):
        raise ValueError("Resolution must contain positive integer width and height")
    return tuple(resolution)


class PinnedWAIDataset(BaseDataset):
    """WAI decoding with fixed frame identities and no replacement on errors."""

    def __init__(self, manifest, dataset_id, views, resolution, data_norm_type, data_root):
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported sample manifest schema")
        if dataset_id not in DATASETS or views not in manifest["views"]:
            raise ValueError(f"Dataset/view count not present in manifest: {dataset_id}/{views}")
        self.dataset_id = dataset_id
        self.data_root = Path(data_root)
        self.samples = [row for row in manifest["samples"] if row["dataset_id"] == dataset_id and row["views"] == views]
        expected = manifest["datasets"][dataset_id]["samples_per_view"]
        if len(self.samples) != expected or [row["sample_index"] for row in self.samples] != list(range(expected)):
            raise ValueError(f"Incomplete or unordered samples for {dataset_id}/{views}")
        self.scene_records = {
            scene["scene_id"]: scene for scene in manifest["scenes"] if scene["dataset_id"] == dataset_id
        }
        for row in self.samples:
            scene = self.scene_records[row["scene_id"]]
            if len(row["frame_ids"]) != views or any(frame not in scene["frame_ids"] for frame in row["frame_ids"]):
                raise ValueError(f"Invalid pinned frames in {row['sample_id']}")
        super().__init__(
            num_views=views,
            resolution=benchmark_resolution(dataset_id, resolution),
            transform="imgnorm",
            data_norm_type=data_norm_type,
            seed=manifest["data_seed"],
            split="test",
            principal_point_centered=False,
            max_num_retries=0,
        )
        self.is_metric_scale = True
        self.is_synthetic = dataset_id == "TartanAirV2WBWAI"
        self.num_of_scenes = len(self.scene_records)
        self.scenes = [scene["name"] for scene in self.scene_records.values()]
        self._metadata = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        views = super().__getitem__(index)
        sample = self.samples[index]
        for view_index, view in enumerate(views):
            view["idx"] = (sample["scene_index"], 0, view_index)
        return views

    def _get_views(self, index, num_views_to_sample, resolution):
        sample = self.samples[index]
        scene = self.scene_records[sample["scene_id"]]
        scene_root = _relative_path(scene["path"], self.data_root)
        if scene["scene_id"] not in self._metadata:
            meta_path = scene_root / "scene_meta.json"
            if file_sha256(meta_path) != scene["metadata_sha256"]:
                raise ValueError(f"Scene metadata changed: {scene['scene_id']}")
            metadata = load_data(meta_path, "scene_meta")
            if list(metadata["frame_names"]) != scene["frame_ids"]:
                raise ValueError(f"Frame order changed: {scene['scene_id']}")
            self._metadata[scene["scene_id"]] = metadata
        metadata = self._metadata[scene["scene_id"]]
        self._rng.bit_generator.state = sample["rng_state"]
        depth_modality = "rendered_depth" if self.dataset_id == "ScanNetPPWAI" else "depth"
        modalities = ["image", depth_modality]
        if self.is_synthetic:
            modalities.append("pred_mask/moge2")
        result = []
        for frame_id in sample["frame_ids"]:
            frame = load_frame(scene_root, frame_id, modalities=modalities, scene_meta=metadata)
            image = (frame["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            depth = frame[depth_modality].numpy().astype(np.float32)
            intrinsics = frame["intrinsics"].numpy().astype(np.float32)
            pose = frame["extrinsics"].numpy().astype(np.float32)
            if self.dataset_id != "ETH3DWAI":
                depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
            extra = {}
            if self.is_synthetic:
                depth[depth > np.percentile(depth, 95)] = 0
                mask = cv2.resize(
                    frame["pred_mask/moge2"].numpy().astype(int),
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                depth = np.where(mask, depth, 0)
                image, depth, intrinsics, resized = self._crop_resize_if_necessary(
                    image, resolution, depth, intrinsics, additional_quantities=[mask]
                )
                extra["non_ambiguous_mask"] = resized[0]
            else:
                image, depth, intrinsics = self._crop_resize_if_necessary(image, resolution, depth, intrinsics)
            result.append(
                dict(
                    img=image,
                    depthmap=depth,
                    camera_pose=pose,
                    camera_intrinsics=intrinsics,
                    dataset=DATASETS[self.dataset_id]["label"],
                    label=scene["name"],
                    instance=f"images/{frame_id}",
                    sample_id=sample["sample_id"],
                    frame_id=frame_id,
                    **extra,
                )
            )
        return result


def make_dataset(sample_manifest_path, dataset_id, views, resolution, data_norm_type, data_root) -> PinnedWAIDataset:
    """Construct a sequential dataset; use DataLoader with shuffle/drop_last=False.

    The coordinator must call :func:`validate_manifest` before scheduling the
    run. Workers verify scene metadata when first reading it; fixed frame IDs
    remove any dependence on directory iteration or matrix reads at inference.
    """
    manifest = json.loads(Path(sample_manifest_path).read_text(encoding="utf-8"))
    return PinnedWAIDataset(manifest, dataset_id, views, resolution, data_norm_type, data_root)
