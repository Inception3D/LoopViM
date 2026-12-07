from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from dvlt.data.datasets.parser.mapanything_wai import MapAnythingWAITrainDataset
from dvlt.data.train_asset_cache import (
    TrainAssetCacheError,
    TrainAssetDatasetReader,
    build_train_asset_cache_spec,
)
from dvlt.scripts.prewarm_training_assets import (
    _INVENTORY_SCHEMA,
    _inventory,
    _prepare_incomplete_wai_inventory_resume,
    _wai_scene_asset_records,
    _write_raw_index_dataset,
)


_HEIGHT = 32

_WIDTH = 48

_CONFIG_DIR = str((Path(__file__).parents[2] / "src/dvlt/config/experiments").resolve())


def _write_scannet(root: Path, *, num_frames: int = 4, corrupt_frame: int | None = None) -> Path:
    scene = root / "scans_train" / "scene0000_00"
    for directory in ("color", "depth", "cam"):
        (scene / directory).mkdir(parents=True, exist_ok=True)

    for index in range(num_frames):
        stem = f"{index:05d}"
        rgb = np.full((_HEIGHT, _WIDTH, 3), 30 + index, dtype=np.uint8)
        rgb[..., 1] = np.arange(_WIDTH, dtype=np.uint8)[None, :]
        Image.fromarray(rgb, mode="RGB").save(scene / "color" / f"{stem}.jpg")
        depth_path = scene / "depth" / f"{stem}.png"
        if index == corrupt_frame:
            depth_path.write_bytes(b"not-a-png")
        else:
            depth = np.full((_HEIGHT, _WIDTH), 1000 + index, dtype=np.uint16)
            Image.fromarray(depth, mode="I;16").save(depth_path)
        intrinsic = np.array(
            [[40.0, 0.0, _WIDTH / 2], [0.0, 40.0, _HEIGHT / 2], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = index * 0.1
        np.savez(scene / "cam" / f"{stem}.npz", intrinsics=intrinsic, pose=pose)
    return root


def _config(source_root: Path, cache_root: Path, *, revision: str = "v1", mode: str = "off"):
    return OmegaConf.create(
        {
            "data": {
                "train_datasets": {
                    "scannet_stream3r": {
                        "_target_": "dvlt.data.datasets.parser.dataverse.DataverseTrainDataset",
                        "dataverse_cfg": {
                            "target": "stream3r_cut3r.Stream3RScanNet",
                            "params": {"data_root": str(source_root), "split": "train"},
                        },
                        "view_ranking": "index",
                        "view_sampling": "random_ordered",
                        "window_size_ratio": 30.0,
                        "scale_aug": False,
                        "allow_orientation_swap": False,
                    }
                },
                "train_asset_cache_mode": mode,
                "train_asset_cache_root": str(cache_root),
                "train_asset_cache_revision": revision,
                "train_asset_cache_datasets": ["scannet_stream3r"],
                "image_size": 56,
                "patch_size": 14,
            }
        }
    )


def test_fingerprint_tracks_selected_source_and_revision(tmp_path: Path):
    first = _config(tmp_path / "source-a", tmp_path / "cache")
    baseline = build_train_asset_cache_spec(first.data)
    same_model_change = OmegaConf.create(OmegaConf.to_container(first, resolve=True))
    same_model_change["model"] = {"hidden_size": 123}
    assert build_train_asset_cache_spec(same_model_change.data).fingerprint == baseline.fingerprint

    source_changed = _config(tmp_path / "source-b", tmp_path / "cache")
    assert build_train_asset_cache_spec(source_changed.data).fingerprint != baseline.fingerprint
    revision_changed = _config(tmp_path / "source-a", tmp_path / "cache", revision="v2")
    assert build_train_asset_cache_spec(revision_changed.data).fingerprint != baseline.fingerprint


def test_parallel_inventory_matches_serial_inventory(tmp_path: Path):
    source_root = _write_scannet(tmp_path / "source")
    config = _config(source_root, tmp_path / "cache")
    serial_path = tmp_path / "serial.sqlite3"
    parallel_path = tmp_path / "parallel.sqlite3"

    _inventory(config, ["scannet_stream3r"], serial_path, workers=0)
    _inventory(config, ["scannet_stream3r"], parallel_path, workers=2)

    query = """
        SELECT dataset, scene_key, source_path, modality, size_bytes, mtime_ns,
               format, shape_json, dtype_or_mode, status, error
        FROM assets ORDER BY dataset, source_path
    """
    with sqlite3.connect(serial_path) as serial, sqlite3.connect(parallel_path) as parallel:
        assert serial.execute(query).fetchall() == parallel.execute(query).fetchall()
        assert serial.execute("SELECT name, kind, scene_count, asset_count, total_bytes FROM datasets").fetchall() == (
            parallel.execute("SELECT name, kind, scene_count, asset_count, total_bytes FROM datasets").fetchall()
        )


def test_inventory_resume_skips_unchanged_assets(tmp_path: Path, monkeypatch):
    source_root = _write_scannet(tmp_path / "source")
    config = _config(source_root, tmp_path / "cache")
    inventory_path = tmp_path / "inventory.sqlite3"
    _inventory(config, ["scannet_stream3r"], inventory_path, workers=0)

    def unexpected_inspection(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("unchanged inventory assets must not be inspected again")

    monkeypatch.setattr(
        "dvlt.scripts.prewarm_training_assets._inspect_inventory_asset",
        unexpected_inspection,
    )
    _inventory(config, ["scannet_stream3r"], inventory_path, workers=0)

    with sqlite3.connect(inventory_path) as connection:
        asset_count = connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        recorded_count = connection.execute(
            "SELECT asset_count FROM datasets WHERE name = 'scannet_stream3r'"
        ).fetchone()[0]
    assert recorded_count == asset_count


def test_incomplete_wai_inventory_resume_preserves_completed_scenes_and_replays_tail(tmp_path: Path):
    inventory_path = tmp_path / "inventory.sqlite3"
    with sqlite3.connect(inventory_path) as connection:
        connection.executescript(_INVENTORY_SCHEMA)
        for scene_key, asset_count in (("0", 2), ("1", 1)):
            for asset_index in range(asset_count):
                source_path = str(tmp_path / scene_key / f"{asset_index}.jpg")
                connection.execute(
                    """
                    INSERT INTO assets(dataset, scene_key, source_path, modality, status)
                    VALUES ('ase_wai', ?, ?, 'images', 'decode-valid')
                    """,
                    (scene_key, source_path),
                )
                connection.execute(
                    """
                    INSERT INTO asset_frames(dataset, source_path, scene_key, frame_key)
                    VALUES ('ase_wai', ?, ?, ?)
                    """,
                    (source_path, scene_key, str(asset_index)),
                )
        connection.commit()

        resume_index = _prepare_incomplete_wai_inventory_resume(connection, "ase_wai", ["0", "1", "2"])

        assert resume_index == 1
        assert (
            connection.execute("SELECT COUNT(*) FROM assets WHERE dataset = 'ase_wai' AND scene_key = '0'").fetchone()[
                0
            ]
            == 2
        )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM asset_frames WHERE dataset = 'ase_wai' AND scene_key = '0'"
            ).fetchone()[0]
            == 2
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM assets WHERE dataset = 'ase_wai' AND scene_key = '1'").fetchone()[
                0
            ]
            == 0
        )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM asset_frames WHERE dataset = 'ase_wai' AND scene_key = '1'"
            ).fetchone()[0]
            == 0
        )


def test_wai_inventory_scene_shards_are_disjoint_after_start_index(tmp_path: Path):
    root = tmp_path / "wai"
    scenes = [str(index) for index in range(8)]
    for scene in scenes:
        scene_root = root / scene
        scene_root.mkdir(parents=True)
        (scene_root / "scene_meta.json").write_text('{"frames": []}', encoding="utf-8")
    wrapper = SimpleNamespace(wai_dataset=SimpleNamespace(ROOT=str(root), scenes=scenes))

    shard_scene_keys = []
    for shard_index in range(3):
        records = _wai_scene_asset_records(
            wrapper,
            start_scene_index=2,
            scene_shard_index=shard_index,
            scene_shard_count=3,
        )
        shard_scene_keys.append({record[0] for record in records})

    assert shard_scene_keys == [{"3", "6"}, {"4", "7"}, {"2", "5"}]
    assert set.union(*shard_scene_keys) == set(scenes[2:])
    assert not any(
        left & right for index, left in enumerate(shard_scene_keys) for right in shard_scene_keys[index + 1 :]
    )


def test_decode_inventory_hashes_assets_and_writes_frame_blacklist(tmp_path: Path):
    source_root = _write_scannet(tmp_path / "source", corrupt_frame=1)
    config = _config(source_root, tmp_path / "cache")
    inventory_path = tmp_path / "inventory.sqlite3"

    _inventory(config, ["scannet_stream3r"], inventory_path, workers=2, checksums=True)

    with sqlite3.connect(inventory_path) as connection:
        statuses = dict(connection.execute("SELECT status, COUNT(*) FROM assets GROUP BY status"))
        valid_hashes = connection.execute(
            "SELECT COUNT(*) FROM assets WHERE status = 'decode-valid' AND LENGTH(sha256) = 64"
        ).fetchone()[0]
        validation_level, invalid_count = connection.execute(
            "SELECT validation_level, invalid_asset_count FROM datasets WHERE name = 'scannet_stream3r'"
        ).fetchone()
    blacklist = json.loads(inventory_path.with_suffix(".blacklist.json").read_text(encoding="utf-8"))

    assert statuses["decode-invalid"] == 1
    assert valid_hashes == statuses["decode-valid"]
    assert validation_level == "decode+sha256"
    assert invalid_count == 1
    assert len(blacklist) == 1
    assert blacklist[0]["dataset"] == "scannet_stream3r"
    assert blacklist[0]["frame_key"] == "1"
    assert blacklist[0]["modality"] == "depth"


def test_raw_index_finalization_filters_frames_without_copying_assets(tmp_path: Path):
    inventory_path = tmp_path / "inventory.sqlite3"
    with sqlite3.connect(inventory_path) as connection:
        connection.executescript(_INVENTORY_SCHEMA)
        records = [
            ("scene-a", "0", "images", "decode-valid", None),
            ("scene-b", "1", "depth", "decode-invalid", "broken depth"),
            ("scene-c", "", "scene", "decode-invalid", "broken metadata"),
        ]
        for index, (scene, frame, modality, status, error) in enumerate(records):
            source = str(tmp_path / f"asset-{index}")
            connection.execute(
                """
                INSERT INTO assets(dataset, scene_key, source_path, modality, status, error)
                VALUES ('wai', ?, ?, ?, ?, ?)
                """,
                (scene, source, modality, status, error),
            )
            connection.execute(
                """
                INSERT INTO asset_frames(dataset, source_path, scene_key, frame_key)
                VALUES ('wai', ?, ?, ?)
                """,
                (source, scene, frame),
            )
        connection.commit()

    dataset_directory = tmp_path / "raw-index"
    manifest = _write_raw_index_dataset(
        "wai",
        ["scene-a", "scene-b", "scene-c"],
        [inventory_path],
        dataset_directory,
    )
    reader = TrainAssetDatasetReader(dataset_directory, manifest)

    assert manifest["backend"] == "wai_raw_index"
    assert manifest["invalid_frames"] == 1
    assert manifest["invalid_scenes"] == 1
    assert reader.invalid_frame_indices("scene-b") == frozenset({1})
    assert reader.invalid_scene_keys() == frozenset({"scene-c"})
    reader.verify(checksums=True)
    with pytest.raises(TrainAssetCacheError, match="does not cache asset bytes"):
        reader.read_bytes(tmp_path / "asset-0")


def test_wai_raw_index_keeps_source_root_and_filters_invalid_scenes(monkeypatch):
    class FakeWAI:
        def __init__(self, ROOT):
            self.ROOT = ROOT
            self.scenes = ["scene-a", "scene-b"]
            self.num_of_scenes = 2

    class RawIndex:
        backend = "wai_raw_index"

        @staticmethod
        def invalid_scene_keys():
            return frozenset({"scene-b"})

    wrapper = object.__new__(MapAnythingWAITrainDataset)
    wrapper.wai_class = "fake.FakeWAI"
    wrapper.wai_kwargs = {"ROOT": "/canonical/raw"}
    wrapper._wai_dataset = None
    wrapper._train_asset_cache = None
    monkeypatch.setattr("dvlt.data.datasets.parser.mapanything_wai._import_symbol", lambda _: FakeWAI)

    wrapper.configure_train_asset_cache(RawIndex())
    dataset = wrapper.wai_dataset

    assert dataset.ROOT == "/canonical/raw"
    assert dataset.scenes == ["scene-a"]
    assert dataset.num_of_scenes == 1
