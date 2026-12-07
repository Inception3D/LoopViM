"""Fresh cache identity and CPU preflight errors before model construction."""

import json

import pytest
from omegaconf import OmegaConf

from dvlt.data.eval_cache import EVAL_CACHE_SCHEMA_VERSION, build_eval_cache_spec
from dvlt.data.train_asset_cache import TRAIN_ASSET_CACHE_SCHEMA_VERSION, build_train_asset_cache_spec
from dvlt.scripts.train_recipe import check_assets


def test_preflight_computes_fresh_fingerprints_and_rejects_incomplete_assets(tmp_path, monkeypatch):
    source = tmp_path / "dataset"
    source.mkdir()
    orientation = tmp_path / "orientation.sqlite"
    orientation.write_bytes(b"fixture")
    offline = tmp_path / "weights"
    dino = offline / "torch_hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
    dino.parent.mkdir(parents=True)
    dino.write_bytes(b"fixture")
    monkeypatch.setenv("OFFLINE_CKPTS", str(offline))
    config = OmegaConf.create(
        {
            "model": {"patch_embed": "dinov2_vitb14_reg"},
            "data": {
                "train_datasets": {"example": {"ROOT": str(source)}},
                "test_datasets": {"validation": {"ROOT": str(source)}},
                "train_orientation_manifest": str(orientation),
                "train_asset_cache_datasets": ["example"],
                "train_asset_cache_root": str(tmp_path / "train-cache"),
                "train_asset_cache_fingerprint": None,
                "eval_cache_root": str(tmp_path / "val-cache"),
                "eval_cache_fingerprint": None,
            },
        }
    )
    train = build_train_asset_cache_spec(config.data)
    validation = build_eval_cache_spec(config.data)
    for spec, schema in ((train, TRAIN_ASSET_CACHE_SCHEMA_VERSION), (validation, EVAL_CACHE_SCHEMA_VERSION)):
        spec.directory.mkdir(parents=True)
        spec.manifest_path.write_text(
            json.dumps(
                {
                    "complete": True,
                    "fingerprint": spec.fingerprint,
                    "schema_version": schema,
                    "revision": "v1",
                    "datasets": {"example": {"complete": True}},
                }
            )
        )
    result = check_assets(config, require_dino=True)
    assert result["caches"]["train_asset"]["fingerprint"] == train.fingerprint
    assert result["caches"]["eval"]["fingerprint"] == validation.fingerprint
    assert result["dino"] == str(dino)
    dino.unlink()
    with pytest.raises(ValueError, match="missing"):
        check_assets(config, require_dino=True)
    check_assets(config, require_dino=False)
    manifest = json.loads(train.manifest_path.read_text())
    manifest["datasets"]["example"]["complete"] = False
    train.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete datasets"):
        check_assets(config, require_dino=False)


def test_live_orientation_writer_is_rejected(tmp_path):
    path = tmp_path / "orientation.sqlite"
    path.write_bytes(b"fixture")
    path.with_name(path.name + "-wal").write_bytes(b"pending writes")
    config = OmegaConf.create({"data": {"train_orientation_manifest": str(path)}})
    with pytest.raises(ValueError, match="live WAL"):
        check_assets(config, require_dino=False)
