# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from dvlt.data.datasets.eval import EvalDataset
from dvlt.data.eval_cache import (
    EvalCacheError,
    EvalCacheReader,
    EvalCacheWriter,
    build_eval_cache_spec,
    prepare_readonly_eval_cache,
)
from dvlt.data.module import DataModule
from dvlt.scripts import prewarm_validation_cache


def _data_config(root, *, mode="off", revision="v1"):
    return {
        "test_datasets": {
            "alpha": {"_target_": "example.Alpha", "root": "/example/source-a"},
            "beta": {"_target_": "example.Beta", "max_frames": 24},
        },
        "test_config": {"normalize_scene": False, "load_data_fields": ["images", "depths"]},
        "image_size": 504,
        "patch_size": 14,
        "eval_cache_mode": mode,
        "eval_cache_root": str(root),
        "eval_cache_revision": revision,
        "train_config": {"ignored": "by-fingerprint"},
    }


def _sample(index: int):
    return {
        "images": torch.full((2, 3, 4, 5), float(index), dtype=torch.float32),
        "ids": torch.tensor([index, index + 1], dtype=torch.int64),
        "seq_name": f"scene-{index}",
        "metadata": {"valid": torch.tensor(True)},
    }


def _write_cache(spec, datasets):
    with EvalCacheWriter(spec) as writer:
        for dataset_index, (name, samples) in enumerate(datasets.items()):
            writer.register_dataset(name, len(samples), dataset_index)
            for index in writer.pending_indices(name):
                writer.write_sample(name, index, samples[index])
        writer.finalize()


def test_fingerprint_tracks_eval_inputs_but_not_training_fields(tmp_path):
    config = _data_config(tmp_path)
    baseline = build_eval_cache_spec(config)

    train_changed = deepcopy(config)
    train_changed["train_config"] = {"completely": "different"}
    assert build_eval_cache_spec(train_changed).fingerprint == baseline.fingerprint

    dataset_changed = deepcopy(config)
    dataset_changed["test_datasets"]["beta"]["max_frames"] = 16
    assert build_eval_cache_spec(dataset_changed).fingerprint != baseline.fingerprint

    order_changed = deepcopy(config)
    order_changed["test_datasets"] = {
        "beta": order_changed["test_datasets"]["beta"],
        "alpha": order_changed["test_datasets"]["alpha"],
    }
    assert build_eval_cache_spec(order_changed).fingerprint != baseline.fingerprint

    resize_changed = deepcopy(config)
    resize_changed["image_size"] = 518
    assert build_eval_cache_spec(resize_changed).fingerprint != baseline.fingerprint

    revision_changed = deepcopy(config)
    revision_changed["eval_cache_revision"] = "v2"
    assert build_eval_cache_spec(revision_changed).fingerprint != baseline.fingerprint


def test_cache_spec_filters_disabled_test_datasets_without_changing_default_namespace(tmp_path):
    config = _data_config(tmp_path)
    baseline = build_eval_cache_spec(config)
    explicit_default = deepcopy(config)
    explicit_default["disabled_test_datasets"] = []
    assert build_eval_cache_spec(explicit_default).fingerprint == baseline.fingerprint

    filtered = deepcopy(config)
    filtered["disabled_test_datasets"] = ["beta"]
    filtered_spec = build_eval_cache_spec(filtered)
    assert filtered_spec.dataset_names == ("alpha",)
    assert filtered_spec.fingerprint != baseline.fingerprint

    unknown = deepcopy(config)
    unknown["disabled_test_datasets"] = ["missing"]
    with pytest.raises(EvalCacheError, match="unknown datasets"):
        build_eval_cache_spec(unknown)


def test_cache_round_trip_and_full_verification(tmp_path):
    spec = build_eval_cache_spec(_data_config(tmp_path))
    datasets = {"alpha": [_sample(0), _sample(1)], "beta": [_sample(2)]}
    _write_cache(spec, datasets)

    reader = EvalCacheReader(spec)
    reader.verify(checksums=True, load_samples=True)
    restored = reader.load_sample("alpha", 1)
    manifest_text = spec.manifest_path.read_text(encoding="utf-8")

    assert torch.equal(restored["images"], datasets["alpha"][1]["images"])
    assert torch.equal(restored["ids"], datasets["alpha"][1]["ids"])
    assert restored["seq_name"] == "scene-1"
    assert "/example/source-a" not in manifest_text


def test_partial_cache_is_rejected_then_resumes(tmp_path):
    spec = build_eval_cache_spec(_data_config(tmp_path))
    with EvalCacheWriter(spec) as writer:
        writer.register_dataset("alpha", 2, 0)
        writer.write_sample("alpha", 0, _sample(0))

    with pytest.raises(EvalCacheError, match="incomplete"):
        EvalCacheReader(spec)

    with EvalCacheWriter(spec) as writer:
        assert writer.pending_indices("alpha") == [1]
        writer.write_sample("alpha", 1, _sample(1))
        writer.register_dataset("beta", 1, 1)
        writer.write_sample("beta", 0, _sample(2))
        writer.finalize()

    reader = EvalCacheReader(spec)
    assert reader.dataset_length("alpha") == 2
    assert reader.dataset_length("beta") == 1


def test_readonly_preflight_rejects_changed_payload_size(tmp_path):
    config = _data_config(tmp_path, mode="readonly")
    spec = build_eval_cache_spec(config)
    _write_cache(spec, {"alpha": [_sample(0)], "beta": [_sample(1)]})

    entry = json_entry = EvalCacheReader(spec).manifest["datasets"]["alpha"]["samples"]["0"]
    payload_path = spec.directory / json_entry["path"]
    with payload_path.open("ab") as handle:
        handle.write(b"corrupt")

    with pytest.raises(EvalCacheError, match="size mismatch"):
        prepare_readonly_eval_cache(config)
    assert entry["size_bytes"] < payload_path.stat().st_size


class _NeverReadEvalDataset(EvalDataset):
    def __init__(self):
        super().__init__()

    def __len__(self):
        return 99

    def available_data_fields(self):
        return []

    def get_data(self, seq_index: int, data_fields=None):
        raise AssertionError("readonly cache unexpectedly called the raw evaluation dataset")


@pytest.mark.parametrize("num_workers", [0, 2])
def test_cached_dataloader_never_reads_raw_dataset(tmp_path, num_workers):
    config = {
        "test_datasets": {"dummy": {"_target_": "example.Dummy"}},
        "test_config": {},
        "image_size": 504,
        "patch_size": 14,
        "eval_cache_mode": "readonly",
        "eval_cache_root": str(tmp_path),
        "eval_cache_revision": "v1",
    }
    spec = build_eval_cache_spec(config)
    _write_cache(spec, {"dummy": [_sample(3), _sample(4)]})
    reader = prepare_readonly_eval_cache(config)
    data = DataModule(
        train_datasets={},
        test_datasets={"dummy": _NeverReadEvalDataset()},
        image_size=504,
        patch_size=14,
        images_per_batch=24,
        test_num_workers=num_workers,
        eval_cache_mode="readonly",
        eval_cache_root=str(tmp_path),
        pin_memory=True,
    )
    data.configure_eval_cache(reader)

    loader = data.test_dataloaders()["dummy"]
    batch = next(iter(loader))

    assert loader.pin_memory is True
    assert tuple(batch["images"].shape) == (1, 2, 3, 4, 5)
    assert batch["seq_name"] == ["scene-3"]


def test_cache_off_needs_no_root():
    assert prepare_readonly_eval_cache({"eval_cache_mode": "off"}) is None


def test_invalid_cache_mode_is_rejected():
    with pytest.raises(EvalCacheError, match="eval_cache_mode"):
        prepare_readonly_eval_cache({"eval_cache_mode": "write-through"})


class _PrewarmDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return _sample(index)


class _PrewarmDataModule:
    def build_uncached_test_dataset(self, name):
        assert name == "dummy"
        return _PrewarmDataset()


def test_prewarm_entrypoint_builds_cache_without_cuda(tmp_path, monkeypatch):
    config = OmegaConf.create(
        {
            "data": {
                "test_datasets": {"dummy": {"_target_": "example.Dummy"}},
                "test_config": {},
                "image_size": 504,
                "patch_size": 14,
                "test_num_workers": 0,
                "eval_cache_mode": "off",
                "eval_cache_root": None,
                "eval_cache_revision": "v1",
            }
        }
    )
    monkeypatch.setattr(prewarm_validation_cache, "instantiate", lambda unused: _PrewarmDataModule())
    cuda_was_initialized = torch.cuda.is_initialized()

    prewarm_validation_cache.main.__wrapped__(
        config,
        cache_root=str(tmp_path),
        num_workers=0,
        force=False,
        verify=True,
    )

    spec = build_eval_cache_spec(config.data, cache_root=tmp_path)
    reader = EvalCacheReader(spec)
    assert reader.dataset_length("dummy") == 2
    assert torch.cuda.is_initialized() is cuda_was_initialized
