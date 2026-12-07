import json
import pickle
import threading
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from dvlt.common.constants import DataField as UnifiedField
from dvlt.data.datasets.parser.dataverse import DataverseTrainDataset
from dvlt.data.datasets.util import rank_views_by_pose_similarity
from dvlt.data.sources.datasets import DataField, stream3r_cut3r
from dvlt.data.sources.datasets.stream3r_cut3r import (
    SCANNET_FAST_ASSET_CACHE_DATA_FILENAME,
    SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME,
    Stream3RARKitScenes,
    Stream3RMapFree,
    Stream3RScanNet,
    validate_scannet_fast_asset_cache,
    validate_scannet_pose_neighbor_cache,
    write_scannet_camera_cache,
    write_scannet_fast_asset_cache,
    write_scannet_pose_neighbor_cache,
)


H, W = 64, 80


def _write_rgb(path: Path, value: int) -> None:
    array = np.full((H, W, 3), value, dtype=np.uint8)
    array[..., 1] = np.arange(W, dtype=np.uint8)[None, :]
    array[..., 2] = np.arange(H, dtype=np.uint8)[:, None]
    Image.fromarray(array, mode="RGB").save(path)


def _write_mask(path: Path, coords: list[tuple[int, int]]) -> None:
    array = np.zeros((H, W), dtype=np.uint8)
    for y, x in coords:
        array[y, x] = 255
    Image.fromarray(array, mode="L").save(path)


def _write_depth_png(path: Path, value: int = 1000) -> None:
    Image.fromarray(np.full((H, W), value, dtype=np.uint16), mode="I;16").save(path)


def _camera(frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    intrinsic = np.array(
        [
            [72.0, 0.0, W / 2.0],
            [0.0, 72.0, H / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = frame_idx * 0.1
    return intrinsic, pose


def _make_scannet_root(tmp_path: Path, num_frames: int = 4) -> Path:
    root = tmp_path / "processed_scannet"
    scene = root / "scans_train" / "scene0000_00"
    for subdir in ["color", "depth", "cam"]:
        (scene / subdir).mkdir(parents=True, exist_ok=True)

    for frame_idx in range(num_frames):
        name = f"{frame_idx:05d}"
        _write_rgb(scene / "color" / f"{name}.jpg", value=90 + frame_idx)
        _write_depth_png(scene / "depth" / f"{name}.png", value=1000 + frame_idx)
        intrinsic, pose = _camera(frame_idx)
        np.savez(scene / "cam" / f"{name}.npz", intrinsics=intrinsic, pose=pose)

    return root


def _make_arkitscenes_root(tmp_path: Path, num_frames: int = 4) -> Path:
    root = tmp_path / "arkitscenes_processed"
    scene = root / "Training" / "42897780"
    (scene / "vga_wide").mkdir(parents=True, exist_ok=True)
    (scene / "lowres_depth").mkdir(parents=True, exist_ok=True)

    image_names = []
    intrinsics = []
    poses = []
    for frame_idx in range(num_frames):
        basename = f"frame_{frame_idx:05d}.png"
        image_names.append(basename)
        _write_rgb(scene / "vga_wide" / basename.replace(".png", ".jpg"), value=100 + frame_idx)
        _write_depth_png(scene / "lowres_depth" / basename)
        intrinsic, pose = _camera(frame_idx)
        intrinsics.append(np.array([H, W, intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]]))
        poses.append(pose)

    pairs = np.array(
        [
            [0, 3, 0.95],
            [0, 1, 0.20],
            [1, 2, 0.80],
            [2, 3, 0.60],
        ],
        dtype=np.float32,
    )
    np.savez(
        scene / "new_scene_metadata.npz",
        images=np.asarray(image_names),
        intrinsics=np.asarray(intrinsics, dtype=np.float32),
        trajectories=np.asarray(poses, dtype=np.float32),
        pairs=pairs,
    )
    return root


def _make_mapfree_root(tmp_path: Path, num_frames: int = 4) -> Path:
    root = tmp_path / "processed_mapfree"
    dense = root / "s00117" / "dense0"
    for subdir in ["rgb", "depth", "cam", "sky_mask"]:
        (dense / subdir).mkdir(parents=True, exist_ok=True)

    for frame_idx in range(num_frames):
        name = f"frame_{frame_idx:05d}"
        _write_rgb(dense / "rgb" / f"{name}.jpg", value=120 + frame_idx)
        np.save(dense / "depth" / f"{name}.npy", np.full((H, W), 2.0 + frame_idx, dtype=np.float32))
        intrinsic, pose = _camera(frame_idx)
        np.savez(dense / "cam" / f"{name}.npz", intrinsic=intrinsic, pose=pose)
        _write_mask(dense / "sky_mask" / f"{name}.jpg", [])

    metadata = {
        (np.uint32(0), np.uint32(0)): [
            ((np.uint32(1), np.uint32(0)), np.float32(0.99)),
            ((np.uint32(0), np.uint32(3)), np.float32(0.95)),
            ((np.uint32(0), np.uint32(1)), np.float32(0.50)),
        ],
        (np.uint32(0), np.uint32(1)): [((np.uint32(0), np.uint32(2)), np.float32(0.90))],
        (np.uint32(0), np.uint32(2)): [((np.uint32(0), np.uint32(1)), np.float32(0.90))],
        (np.uint32(0), np.uint32(3)): [((np.uint32(0), np.uint32(0)), np.float32(0.95))],
    }
    with (dense.parent / "metadata.pkl").open("wb") as f:
        pickle.dump(metadata, f)
    return root


def _make_mapfree_root_with_h5_cache(tmp_path: Path, num_frames: int = 4) -> Path:
    root = tmp_path / "processed_mapfree_h5"
    dense = root / "s00117" / "dense0"
    for subdir in ["rgb", "depth", "cam", "sky_mask"]:
        (dense / subdir).mkdir(parents=True, exist_ok=True)

    for frame_idx in range(num_frames):
        name = f"frame_{frame_idx:05d}"
        _write_rgb(dense / "rgb" / f"{name}.jpg", value=130 + frame_idx)
        np.save(dense / "depth" / f"{name}.npy", np.full((H, W), 2.0 + frame_idx, dtype=np.float32))
        intrinsic, pose = _camera(frame_idx)
        np.savez(dense / "cam" / f"{name}.npz", intrinsic=intrinsic, pose=pose)
        _write_mask(dense / "sky_mask" / f"{name}.jpg", [])

    # This mirrors STream3R's compact MapFree cache: one row in `scope` points
    # into the flattened `groups` array for each reference frame.
    groups = np.array(
        [
            [0, 0, 1.00],
            [0, 3, 0.95],
            [0, 1, 0.50],
            [0, 1, 1.00],
            [0, 2, 0.90],
            [0, 2, 1.00],
            [0, 1, 0.90],
            [0, 3, 1.00],
            [0, 0, 0.95],
        ],
        dtype=np.float64,
    )
    with h5py.File(root / "cached_metadata_50_col_only.h5", "w") as h5f:
        h5f.create_dataset("scenes", data=np.asarray(["s00117"], dtype=object), dtype=h5py.string_dtype())
        h5f.create_dataset("sceneids", data=np.zeros(4, dtype=np.int64))
        h5f.create_dataset("scope", data=np.array([0, 3, 5, 7], dtype=np.int64))
        h5f.create_dataset("video_flags", data=np.zeros(4, dtype=bool))
        h5f.create_dataset("groups", data=groups)
        h5f.create_dataset("id_ranges", data=np.tile(np.array([[0, num_frames]], dtype=np.int64), (4, 1)))
        h5f.create_dataset("images", data=np.array([[0, i] for i in range(num_frames)], dtype=np.int64))
    return root


def test_scannet_uses_scene_level_camera_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _make_scannet_root(tmp_path)
    scene = root / "scans_train" / "scene0000_00"
    cache_path = write_scannet_camera_cache(scene)
    assert cache_path.is_file()

    dataset = Stream3RScanNet(str(root))
    assert dataset.num_videos() == 1
    assert dataset.num_frames(0) == 4

    real_np_load = np.load

    def fail_on_per_frame_camera_npz(path, *args, **kwargs):
        if Path(path).suffix == ".npz" and Path(path).parent.name == "cam":
            raise AssertionError(f"per-frame camera file should not be loaded when cache exists: {path}")
        return real_np_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", fail_on_per_frame_camera_npz)
    data = dataset.read(
        0,
        frame_idxs=[0, 2],
        data_fields=[
            DataField.CAMERA_INTRINSICS,
            DataField.CAMERA_C2W_TRANSFORM,
            DataField.CAMERA_MODEL,
        ],
    )

    assert data[DataField.CAMERA_INTRINSICS].shape == (2, 4)
    assert data[DataField.CAMERA_C2W_TRANSFORM].shape == (2, 4, 4)
    torch.testing.assert_close(data[DataField.CAMERA_INTRINSICS][0], torch.tensor([72.0, 72.0, 40.0, 32.0]))
    assert data[DataField.CAMERA_C2W_TRANSFORM][1, 0, 3].item() == pytest.approx(0.2)


def test_scannet_uses_exact_pose_neighbor_cache(tmp_path: Path):
    root = _make_scannet_root(tmp_path, num_frames=7)
    scene = root / "scans_train" / "scene0000_00"
    write_scannet_camera_cache(scene)
    data_path, metadata_path = write_scannet_pose_neighbor_cache(scene)

    assert data_path.is_file()
    assert metadata_path.is_file()
    assert validate_scannet_pose_neighbor_cache(scene, verify_rankings=True) == (7, 7)

    dataset = Stream3RScanNet(str(root))
    frames = dataset._sequence_frames(0)
    poses = np.stack([frame.pose for frame in frames])
    for start_idx in range(7):
        expected = rank_views_by_pose_similarity(start_idx, poses)
        np.testing.assert_array_equal(dataset.pose_ranked_frame_idxs(0, start_idx, limit=7), expected)


def test_scannet_invalid_pose_neighbor_cache_falls_back(tmp_path: Path):
    root = _make_scannet_root(tmp_path, num_frames=5)
    scene = root / "scans_train" / "scene0000_00"
    write_scannet_camera_cache(scene)
    write_scannet_pose_neighbor_cache(scene)
    metadata_path = scene / SCANNET_POSE_NEIGHBOR_CACHE_METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text())
    metadata["frame_names_sha256"] = "invalid"
    metadata_path.write_text(json.dumps(metadata))

    dataset = Stream3RScanNet(str(root))
    assert dataset.pose_ranked_frame_idxs(0, 2, limit=5) is None


def test_scannet_fast_asset_cache_is_exact_and_avoids_source_decoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _make_scannet_root(tmp_path, num_frames=4)
    scene = root / "scans_train" / "scene0000_00"
    raw_dataset = Stream3RScanNet(str(root))
    fields = [
        DataField.IMAGE_RGB,
        DataField.DEPTH,
        DataField.CAMERA_INTRINSICS,
        DataField.CAMERA_C2W_TRANSFORM,
    ]
    expected = raw_dataset.read(0, frame_idxs=[0, 2, 3], data_fields=fields)

    data_path, index_path = write_scannet_fast_asset_cache(scene)
    assert data_path.name == SCANNET_FAST_ASSET_CACHE_DATA_FILENAME
    assert index_path.is_file()
    assert validate_scannet_fast_asset_cache(scene, compare_source=True)[0] == 4

    fast_dataset = Stream3RScanNet(str(root), scannet_fast_asset_cache_mode="readonly")
    real_imread = cv2.imread

    def fail_on_source_depth(path, *args, **kwargs):
        if Path(path).parent.name == "depth":
            raise AssertionError(f"source depth PNG should not be decoded in fast-cache mode: {path}")
        return real_imread(path, *args, **kwargs)

    monkeypatch.setattr(cv2, "imread", fail_on_source_depth)
    actual = fast_dataset.read(0, frame_idxs=[0, 2, 3], data_fields=fields)
    for field in fields:
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)


def test_scannet_parallel_frame_decode_is_exact_and_preserves_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _make_scannet_root(tmp_path, num_frames=4)
    fields = [DataField.IMAGE_RGB, DataField.DEPTH]
    frame_idxs = [3, 1, 3, 0]
    expected = Stream3RScanNet(str(root)).read(0, frame_idxs=frame_idxs, data_fields=fields)

    real_load_rgb = stream3r_cut3r._load_rgb_tensor
    barrier = threading.Barrier(2)
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def synchronized_load_rgb(path):
        with lock:
            thread_ids.add(threading.get_ident())
        barrier.wait(timeout=5)
        return real_load_rgb(path)

    monkeypatch.setattr(stream3r_cut3r, "_load_rgb_tensor", synchronized_load_rgb)
    actual = Stream3RScanNet(str(root), scannet_frame_decode_workers=2).read(
        0,
        frame_idxs=frame_idxs,
        data_fields=fields,
    )

    assert len(thread_ids) == 2
    for field in fields:
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)


def test_scannet_parallel_frame_decode_uses_fast_sidecar_exactly(tmp_path: Path):
    root = _make_scannet_root(tmp_path, num_frames=4)
    scene = root / "scans_train" / "scene0000_00"
    write_scannet_fast_asset_cache(scene)
    fields = [DataField.IMAGE_RGB, DataField.DEPTH]
    frame_idxs = [2, 0, 1]

    expected = Stream3RScanNet(
        str(root),
        scannet_fast_asset_cache_mode="readonly",
    ).read(0, frame_idxs=frame_idxs, data_fields=fields)
    actual = Stream3RScanNet(
        str(root),
        scannet_fast_asset_cache_mode="readonly",
        scannet_frame_decode_workers=2,
    ).read(0, frame_idxs=frame_idxs, data_fields=fields)

    for field in fields:
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)


@pytest.mark.parametrize("num_workers", [0, -1, True, 1.5])
def test_scannet_rejects_invalid_frame_decode_workers(tmp_path: Path, num_workers):
    root = _make_scannet_root(tmp_path, num_frames=2)
    with pytest.raises(ValueError, match="positive integer"):
        Stream3RScanNet(str(root), scannet_frame_decode_workers=num_workers)


def test_scannet_readonly_fast_asset_cache_requires_every_scene(tmp_path: Path):
    root = _make_scannet_root(tmp_path, num_frames=3)
    with pytest.raises(FileNotFoundError, match="readonly fast-asset cache is missing"):
        Stream3RScanNet(str(root), scannet_fast_asset_cache_mode="readonly")


def test_scannet_auto_fast_asset_cache_silently_falls_back_when_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    root = _make_scannet_root(tmp_path, num_frames=3)
    dataset = Stream3RScanNet(str(root), scannet_fast_asset_cache_mode="auto")

    for _ in range(2):
        data = dataset.read(0, frame_idxs=[0, 1], data_fields=[DataField.IMAGE_RGB, DataField.DEPTH])
        assert data[DataField.IMAGE_RGB].shape[0] == 2
        assert data[DataField.DEPTH].shape[0] == 2

    assert "fast-asset cache" not in caplog.text
    assert dataset._unavailable_fast_asset_caches == {root / "scans_train" / "scene0000_00"}


def test_arkitscenes_covisibility_neighbors(tmp_path: Path):
    root = _make_arkitscenes_root(tmp_path)
    dataset = Stream3RARKitScenes(str(root))

    assert dataset.num_videos() == 1
    assert dataset.num_frames(0) == 4

    neighbors = dataset._covisibility_neighbors(0, 0)
    assert neighbors[:, 0].astype(np.int64).tolist() == [3, 1]
    np.testing.assert_allclose(neighbors[:, 1], [0.95, 0.20], rtol=1e-6)

    np.random.seed(0)
    sampled = dataset.sample_covisible_frame_idxs(
        0,
        0,
        3,
        full_seq_num=dataset.num_frames(0),
        view_sampling="random_ordered",
        window_size_ratio=8.0,
    )
    assert sampled.shape == (3,)
    assert sampled[0] == 0
    assert set(sampled.tolist()).issubset({0, 1, 3})


def test_mapfree_covisibility_neighbors_filter_to_current_dense(tmp_path: Path):
    root = _make_mapfree_root(tmp_path)
    dataset = Stream3RMapFree(str(root))

    assert dataset.num_videos() == 1
    assert dataset.num_frames(0) == 4

    neighbors = dataset._covisibility_neighbors(0, 0)
    assert neighbors[:, 0].astype(np.int64).tolist() == [3, 1]
    np.testing.assert_allclose(neighbors[:, 1], [0.95, 0.50], rtol=1e-6)


def test_mapfree_covisibility_neighbors_use_compact_h5_cache(tmp_path: Path):
    root = _make_mapfree_root_with_h5_cache(tmp_path)
    dataset = Stream3RMapFree(str(root))

    assert dataset.num_videos() == 1
    assert dataset.num_frames(0) == 4

    neighbors = dataset._covisibility_neighbors(0, 0)
    assert neighbors[:, 0].astype(np.int64).tolist() == [3, 1]
    np.testing.assert_allclose(neighbors[:, 1], [0.95, 0.50], rtol=1e-6)


def test_dataverse_covisibility_sampling_smoke(tmp_path: Path):
    root = _make_mapfree_root(tmp_path, num_frames=4)
    dataset = DataverseTrainDataset(
        dataverse_cfg=OmegaConf.create(
            {
                "target": "stream3r_cut3r.Stream3RMapFree",
                "params": {"data_root": str(root), "split": "train"},
            }
        ),
        view_ranking="covisibility",
        view_sampling="random_ordered",
        window_size_ratio=30.0,
        depth_filter_background=True,
        scale_aug=False,
        allow_orientation_swap=False,
    )
    dataset.set_image_params(img_size=56, patch_size=14)
    dataset.set_name("mapfree_stream3r")

    sample = dataset[(0, 3, 1.0)]
    assert sample[UnifiedField.SEQ_NAME].startswith("mapfree_stream3r_s00117/dense0")
    assert sample[UnifiedField.IMAGES][0].shape == (56, 56, 3)
    assert len(sample[UnifiedField.IDS]) == 3
    assert sample[UnifiedField.IDS].tolist() == sorted(sample[UnifiedField.IDS].tolist())
