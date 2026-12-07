"""Exercise the bundled WAI reader against small real files, without CUDA."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from mapanything.datasets.wai.ase import ASEWAI
from mapanything.utils.wai.core import load_modality_data, store_data
from omegaconf import OmegaConf
from PIL import Image

from dvlt.common.constants import DataField
from dvlt.data.eval_cache import EvalCacheReader, build_eval_cache_spec
from dvlt.data.source_orientation import LANDSCAPE, build_source_orientation_manifest, load_source_orientation_manifest
from dvlt.data.train_asset_cache import TrainAssetCacheReader, build_train_asset_cache_spec
from dvlt.scripts import prewarm_validation_cache
from dvlt.scripts.preprocess.tav2_wb_covisibility_graph_cache import build_cache
from dvlt.scripts.prewarm_training_assets import _finalize_raw_indexes, _inventory


@pytest.mark.parametrize("location", ["relative", "absolute", "archive", "export"])
def test_raw_modality_reads_relative_absolute_and_relocated_metadata(tmp_path, location):
    scene = tmp_path / "scene-one"
    image = scene / "images" / "frame.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 6), (30, 80, 120)).save(image)
    if location == "relative":
        filename = "images/frame.png"
    elif location == "absolute":
        filename = str(image)
    else:
        filename = str(tmp_path / location / "scene-one" / "images" / "frame.png")
    result = load_modality_data(
        scene, {}, {"format": "image", "file": filename}, "image", fmt="pil"
    )
    assert result["image"].size == (8, 6)
    assert result["image"].getpixel((0, 0)) == (30, 80, 120)


def test_existing_absolute_modality_is_not_replaced_by_a_local_namesake(tmp_path):
    scene = tmp_path / "current" / "scene-one"
    local = scene / "images" / "frame.png"
    external = tmp_path / "external" / "scene-one" / "images" / "frame.png"
    for path, color in ((local, (255, 0, 0)), (external, (0, 0, 255))):
        path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 6), color).save(path)
    result = load_modality_data(
        scene, {}, {"format": "image", "file": str(external)}, "image", fmt="pil"
    )
    assert result["image"].getpixel((0, 0)) == (0, 0, 255)


def test_ambiguous_relocated_modality_is_rejected(tmp_path):
    scene = tmp_path / "current" / "scene-one"
    for parent in (scene, scene / "scene-one"):
        image = parent / "images" / "frame.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (8, 6)).save(image)
    filename = tmp_path / "archive" / "scene-one" / "scene-one" / "images" / "frame.png"
    with pytest.raises(ValueError, match="Ambiguous modality path"):
        load_modality_data(scene, {}, {"format": "image", "file": str(filename)}, "image", fmt="pil")


def test_missing_relocated_modality_still_reports_missing_file(tmp_path):
    scene = tmp_path / "current" / "scene-one"
    filename = tmp_path / "archive" / "scene-one" / "images" / "missing.png"
    with pytest.raises(FileNotFoundError):
        load_modality_data(scene, {}, {"format": "image", "file": str(filename)}, "image", fmt="pil")


def _write_ase_scene(root: Path, name: str, *, corrupt_frame: int | None = None):
    scene = root / name
    (scene / "images").mkdir(parents=True)
    (scene / "depth").mkdir()
    (scene / "covisibility" / "v0").mkdir(parents=True)
    covisibility = np.full((4, 4), 0.8, dtype=np.float32)
    np.fill_diagonal(covisibility, 1.0)
    store_data(scene / "covisibility" / "v0" / "matrix.npy", covisibility, "mmap")
    matrix = next((scene / "covisibility" / "v0").glob("*.npy"))
    matrix.with_name(matrix.name + ".frames.json").write_text(
        json.dumps({
            "schema_version": 1,
            "frame_names": [f"{index:03d}" for index in range(4)],
            "matrix_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
        })
    )
    frames = []
    for index in range(4):
        image_name = f"images/{index:03d}.png"
        depth_name = f"depth/{index:03d}.exr"
        Image.new("RGB", (56, 42), (50 + index, 100, 150)).save(scene / image_name)
        if index == corrupt_frame:
            (scene / depth_name).write_bytes(b"invalid-exr")
        else:
            assert store_data(scene / depth_name, np.full((42, 56), 2.0 + index / 10, dtype=np.float32), "depth")
        pose = np.eye(4)
        pose[0, 3] = index / 10
        frames.append(
            {
                "frame_name": f"{index:03d}",
                "image_path": image_name,
                "depth_path": depth_name,
                "transform_matrix": pose.tolist(),
            }
        )
    (scene / "scene_meta.json").write_text(
        json.dumps(
            {
                "scene_name": name,
                "dataset_name": "ase",
                "camera_model": "PINHOLE",
                "shared_intrinsics": True,
                "w": 56,
                "h": 42,
                "fl_x": 50,
                "fl_y": 50,
                "cx": 28,
                "cy": 21,
                "frame_modalities": {
                    "image": {"format": "image", "file": "image_path"},
                    "depth": {"format": "depth", "file": "depth_path"},
                },
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )


def _config(tmp_path):
    root, metadata = tmp_path / "wai", tmp_path / "metadata"
    _write_ase_scene(root, "train_scene", corrupt_frame=1)
    _write_ase_scene(root, "val_scene")
    for split, scene in (("train", "train_scene"), ("val", "val_scene")):
        (metadata / split).mkdir(parents=True)
        np.save(metadata / split / f"ase_scene_list_{split}.npy", [scene])
    wai_kwargs = {
        "ROOT": str(root),
        "dataset_metadata_dir": str(metadata),
        "split": "train",
        "num_views": 2,
        "resolution": [56, 42],
        "transform": "imgnorm",
        "data_norm_type": "identity",
        "covisibility_thres": 0.25,
        "seed": 5,
    }
    train = {
        "_target_": "dvlt.data.datasets.parser.mapanything_wai.MapAnythingWAITrainDataset",
        "wai_class": "ASEWAI",
        "wai_kwargs": wai_kwargs,
        "sampling_mode": "dvlt",
        "view_ranking": "index",
        "view_sampling": "random_ordered",
        "scale_aug": False,
        "allow_orientation_swap": False,
    }
    validation = {
        "_target_": "dvlt.data.datasets.parser.mapanything_wai.MapAnythingWAIEvalDataset",
        "wai_class": "ASEWAI",
        "wai_kwargs": {**wai_kwargs, "split": "val"},
        "max_frames": 2,
    }
    return OmegaConf.create(
        {
            "data": {
                "_target_": "dvlt.data.module.DataModule",
                "train_datasets": {"ase_wai": train},
                "test_datasets": {"ase_wai": validation},
                "test_config": {"normalize_scene": False},
                "image_size": 56,
                "patch_size": 14,
                "test_num_workers": 0,
                "train_asset_cache_root": str(tmp_path / "rawindex"),
                "train_asset_cache_mode": "readonly",
                "train_asset_cache_datasets": ["ase_wai"],
                "eval_cache_root": str(tmp_path / "validation"),
                "eval_cache_mode": "readonly",
            }
        }
    )


@pytest.mark.parametrize("sampling_mode", ["dvlt", "wai", "graph"])
def test_real_wai_raw_index_orientation_and_validation_cache(tmp_path, sampling_mode):
    cuda_was_initialized = torch.cuda.is_initialized()
    config = _config(tmp_path)
    config.data.train_datasets.ase_wai.sampling_mode = "wai" if sampling_mode == "graph" else sampling_mode
    if sampling_mode == "graph":
        graph_path = tmp_path / "covisibility.h5"
        build_cache(
            root=tmp_path / "wai",
            output=graph_path,
            scene_names=["train_scene", "val_scene"],
            threshold=0.25,
            covisibility_version="v0",
            block_rows=2,
            store_scores=False,
            score_dtype=np.float16,
            overwrite=False,
            compression="lzf",
            progress=False,
        )
        config.data.train_datasets.ase_wai.covisibility_graph_cache_path = str(graph_path)
    inventory = tmp_path / "inventory.sqlite3"
    _inventory(config, ["ase_wai"], inventory, workers=0, checksums=True)
    blacklist = json.loads(inventory.with_suffix(".blacklist.json").read_text())
    assert len(blacklist) == 1
    assert blacklist[0]["frame_key"] == "1"
    assert blacklist[0]["modality"] == "depth"

    _finalize_raw_indexes(config, ["ase_wai"], tmp_path / "rawindex", [inventory], force=False)
    spec = build_train_asset_cache_spec(config.data)
    cache = TrainAssetCacheReader(spec, verify_files=True)
    assert cache.dataset("ase_wai").invalid_frame_indices("train_scene") == frozenset({1})
    dataset = instantiate(config.data.train_datasets.ase_wai)
    dataset.configure_train_asset_cache(cache.dataset("ase_wai"))
    dataset.set_image_params(56, 14)
    dataset.set_name("ase_wai")
    assert isinstance(dataset.wai_dataset, ASEWAI)
    assert Path(dataset.wai_dataset.ROOT) == tmp_path / "wai"
    dataset.prepare_source_orientation_scan()
    assert list(dataset.get_sequence_image_sizes(0)) == [(42, 56)] * 3
    for seed in range(12):
        np.random.seed(seed)
        random.seed(seed)
        sample = dataset.get_data(0, img_per_seq=3, target_hw=(42, 56))
        assert 1 not in sample[DataField.IDS]
        assert len(sample[DataField.IMAGES]) == 3
        assert all(image.shape == (42, 56, 3) for image in sample[DataField.IMAGES])
        assert all(np.isfinite(depth).all() and (depth > 0).all() for depth in sample[DataField.DEPTHS])

    orientation_path = tmp_path / "orientation.sqlite3"
    orientations = build_source_orientation_manifest({"ase_wai": dataset}, orientation_path, workers=1)
    assert orientations.sampling_orientations["ase_wai"] == (LANDSCAPE,)
    assert load_source_orientation_manifest({"ase_wai": dataset}, orientation_path) == orientations

    prewarm_validation_cache.main.__wrapped__(config, cache_root=None, num_workers=0, force=False, verify=True)
    validation = EvalCacheReader(build_eval_cache_spec(config.data))
    assert validation.dataset_length("ase_wai") == 1
    cached_sample = validation.load_sample("ase_wai", 0)
    assert cached_sample[DataField.IMAGES].shape == (2, 3, 42, 56)
    assert torch.isfinite(cached_sample[DataField.DEPTHS]).all()
    raw_sample = instantiate(config.data).build_uncached_test_dataset("ase_wai")[0]
    for field in (DataField.IMAGES, DataField.DEPTHS, DataField.INTRINSICS, DataField.EXTRINSICS_C2W):
        torch.testing.assert_close(cached_sample[field], raw_sample[field], rtol=0, atol=0)
    assert torch.cuda.is_initialized() is cuda_was_initialized
