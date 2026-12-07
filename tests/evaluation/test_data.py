"""Portable sample identities and real WAI decoding across model resolutions."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from dvlt.data.preparation.protocol import load_selection, materialize_selection
from dvlt.evaluation.data import (
    DATASETS,
    benchmark_resolution,
    make_dataset,
    prepare_samples,
    validate_manifest,
)
from mapanything.datasets.wai.eth3d import ETH3DWAI
from mapanything.datasets.wai.scannetpp import ScanNetPPWAI
from mapanything.datasets.wai.tav2_wb import TartanAirV2WBWAI
from mapanything.utils.wai.core import store_data


@pytest.fixture
def benchmark_data(tmp_path):
    root, metadata_root = tmp_path / "data", tmp_path / "metadata"
    (metadata_root / "test").mkdir(parents=True)
    for info in DATASETS.values():
        names = load_selection(info["selection"], "test")
        np.save(metadata_root / "test" / f"{info['directory']}_scene_list_test.npy", names)
        for name in names:
            scene = root / info["directory"] / name
            for directory in ("images", "depth", "masks", "covisibility/v0"):
                (scene / directory).mkdir(parents=True)
            matrix = np.full((4, 4), 0.8, dtype=np.float32)
            np.fill_diagonal(matrix, 1)
            np.save(scene / "covisibility/v0/canonical--4x4.npy", matrix)
            frames = []
            for index in range(4):
                frame_id = f"frame_{index}"
                Image.new("RGB", (56, 42), (30 + index * 20, 90, 120)).save(scene / f"images/{frame_id}.png")
                depth = np.full((42, 56), 2 + index / 10, dtype=np.float32)
                depth[0, 0] = 50
                assert store_data(scene / f"depth/{frame_id}.exr", depth, "depth")
                mask = np.full((42, 56), 255, dtype=np.uint8)
                mask[:, 0] = 0
                Image.fromarray(mask).save(scene / f"masks/{frame_id}.png")
                pose = np.eye(4)
                pose[0, 3] = index / 10
                frames.append(
                    {
                        "frame_name": frame_id,
                        "image": f"images/{frame_id}.png",
                        "depth": f"depth/{frame_id}.exr",
                        "mask": f"masks/{frame_id}.png",
                        "transform_matrix": pose.tolist(),
                    }
                )
            metadata = {
                "scene_name": name,
                "dataset_name": info["directory"],
                "camera_model": "PINHOLE",
                "shared_intrinsics": True,
                "w": 56,
                "h": 42,
                "fl_x": 50,
                "fl_y": 50,
                "cx": 28,
                "cy": 21,
                "scene_modalities": {
                    "pairwise_covisibility": {"scene_key": "covisibility/v0/canonical--4x4.npy", "format": "mmap"}
                },
                "frame_modalities": {
                    "image": {"frame_key": "image", "format": "image"},
                    "depth": {"frame_key": "depth", "format": "depth"},
                    "rendered_depth": {"frame_key": "depth", "format": "depth"},
                    "pred_mask": {"moge2": {"frame_key": "mask", "format": "binary"}},
                },
                "frames": frames,
            }
            (scene / "scene_meta.json").write_text(json.dumps(metadata))
    manifest_path = tmp_path / "samples.json"
    return root, metadata_root, manifest_path


@pytest.mark.parametrize("change", ["replace", "reorder"])
def test_rejects_changed_test_split_before_sampling(tmp_path, change):
    metadata = tmp_path / "metadata"
    split = materialize_selection("eth3d_benchmark", "test", metadata)
    names = np.load(split, allow_pickle=True).tolist()
    if change == "replace":
        names[0] = "unlisted_scene"
    else:
        names[0], names[1] = names[1], names[0]
    np.save(split, names)
    output = tmp_path / "samples.json"
    with pytest.raises(ValueError, match="Selection differs.*eth3d_benchmark/test"):
        prepare_samples(tmp_path / "data", metadata, output, views=(2,))
    assert not output.exists()


def test_complete_portable_manifest_and_declared_matrix(benchmark_data):
    root, metadata, path = benchmark_data
    scene = root / "scannetppv2" / load_selection("scannetpp_benchmark", "test")[0]
    np.save(scene / "covisibility/v0/alternate.npy", np.eye(4, dtype=np.float32))
    manifest = prepare_samples(root, metadata, path)
    assert len(manifest["scenes"]) == 48
    assert len(manifest["samples"]) == 3840
    assert len({sample["sample_id"] for sample in manifest["samples"]}) == 3840
    assert all(scene["matrix_path"].endswith("canonical--4x4.npy") for scene in manifest["scenes"])
    assert str(root) not in path.read_text()
    assert validate_manifest(path, root) == manifest
    with pytest.raises(FileExistsError):
        prepare_samples(root, metadata, path)


@pytest.mark.parametrize(
    "dataset_id,reader",
    [
        ("ETH3DWAI", ETH3DWAI),
        ("ScanNetPPWAI", ScanNetPPWAI),
        ("TartanAirV2WBWAI", TartanAirV2WBWAI),
    ],
)
@pytest.mark.parametrize("num_views", [2, 4, 8])
def test_exact_original_sampling_and_preprocessing(benchmark_data, dataset_id, reader, num_views):
    root, metadata, path = benchmark_data
    prepare_samples(root, metadata, path, views=(num_views,))
    info = DATASETS[dataset_id]
    kwargs = {} if reader is ETH3DWAI else {"split": "test"}
    original = reader(
        ROOT=str(root / info["directory"]),
        dataset_metadata_dir=str(metadata),
        num_views=num_views,
        resolution=(28, 14),
        transform="imgnorm",
        data_norm_type="identity",
        seed=777,
        covisibility_thres=info["threshold"],
        max_num_retries=0,
        **kwargs,
    )
    original = (info["scenes"] * 10) @ original
    original.set_epoch(0)
    pinned = make_dataset(path, dataset_id, num_views, (28, 14), "identity", root)
    for index in (0, info["scenes"], len(pinned) - 1):
        expected, actual = original[index], pinned[index]
        assert len(actual) == num_views
        for old, new in zip(expected, actual):
            assert old.keys() == new.keys() - {"sample_id", "frame_id"}
            for key in old:
                if isinstance(old[key], torch.Tensor):
                    assert torch.equal(old[key], new[key]), key
                elif isinstance(old[key], np.ndarray):
                    np.testing.assert_array_equal(old[key], new[key], err_msg=key)
                elif key == "instance":
                    assert Path(old[key]).as_posix() == new[key]
                else:
                    assert old[key] == new[key], key


def test_cross_resolution_and_normalization_keep_frame_order(benchmark_data):
    root, metadata, path = benchmark_data
    prepare_samples(root, metadata, path, views=(2,))
    small = make_dataset(path, "ScanNetPPWAI", 2, (28, 14), "identity", root)
    large = make_dataset(path, "ScanNetPPWAI", 2, (42, 28), "dinov2", root)
    for index in (0, 30, 299):
        left, right = small[index], large[index]
        assert [view["frame_id"] for view in left] == [view["frame_id"] for view in right]
        assert [view["sample_id"] for view in left] == [view["sample_id"] for view in right]
        assert left[0]["img"].shape != right[0]["img"].shape
    assert small.max_num_retries == 0


def test_broken_frame_is_not_replaced(benchmark_data):
    root, metadata, path = benchmark_data
    prepare_samples(root, metadata, path, views=(2,))
    dataset = make_dataset(path, "ETH3DWAI", 2, (28, 14), "identity", root)
    sample = dataset.samples[0]
    scene = dataset.scene_records[sample["scene_id"]]
    (root / scene["path"] / "images" / f"{sample['frame_ids'][0]}.png").unlink()
    with pytest.raises((FileNotFoundError, OSError, ValueError, RuntimeError)):
        dataset[0]


@pytest.mark.parametrize("declared", [None, "covisibility/v0/missing.npy", "../../outside.npy"])
def test_ambiguous_missing_or_escaping_matrix_rejected(benchmark_data, declared):
    root, metadata, path = benchmark_data
    scene = root / "eth3d" / load_selection("eth3d_benchmark", "test")[0]
    meta_path = scene / "scene_meta.json"
    contents = json.loads(meta_path.read_text())
    if declared is None:
        del contents["scene_modalities"]["pairwise_covisibility"]
        np.save(scene / "covisibility/v0/second.npy", np.eye(4, dtype=np.float32))
    else:
        contents["scene_modalities"]["pairwise_covisibility"]["scene_key"] = declared
    meta_path.write_text(json.dumps(contents))
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_samples(root, metadata, path, views=(2,))
    assert not path.exists()


def test_changed_metadata_or_matrix_fails_validation(benchmark_data):
    root, metadata, path = benchmark_data
    manifest = prepare_samples(root, metadata, path, views=(2,))
    record = manifest["scenes"][0]
    matrix_path = root / record["matrix_path"]
    matrix_bytes = matrix_path.read_bytes()
    np.save(matrix_path, np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError, match="input changed"):
        validate_manifest(path, root)
    matrix_path.write_bytes(matrix_bytes)
    meta_path = root / record["path"] / "scene_meta.json"
    meta_path.write_text(meta_path.read_text() + "\n")
    with pytest.raises(ValueError, match="input changed"):
        validate_manifest(path, root)
    dataset = make_dataset(path, "ETH3DWAI", 2, (28, 14), "identity", root)
    first_scene_index = next(i for i, row in enumerate(dataset.samples) if row["scene_id"] == record["scene_id"])
    with pytest.raises(ValueError, match="metadata changed"):
        dataset[first_scene_index]


def test_native_benchmark_shapes():
    assert benchmark_resolution("ETH3DWAI", 504) == (504, 322)
    assert benchmark_resolution("ScanNetPPWAI", 518) == (518, 336)
    assert benchmark_resolution("TartanAirV2WBWAI", 512) == (512, 512)
    with pytest.raises(ValueError):
        benchmark_resolution("ETH3DWAI", 500)
