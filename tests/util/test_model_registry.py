"""The public catalog composes locally and keeps inference overrides."""

import logging
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from dvlt.util import model_registry as registry


EXPECTED = [
    "dvlt",
    "loopvim-stage2-linear-final",
    "loopvim-stage4-conv-final",
    "vggt",
    "vggt_omega",
    "da3-base",
    "da3-large",
    "da3-giant",
    "pi3",
    "pi3x",
    "mapanything",
]


def test_public_catalog():
    assert [name for _, name in registry.DEFAULT_DEMO_MODELS] == EXPECTED
    assert registry.DEFAULT_INFERENCE_MODELS == registry.DEFAULT_DEMO_MODELS


@pytest.mark.parametrize("name", EXPECTED)
def test_config_composition(name):
    cfg = registry.compose_experiment(name)
    assert cfg.model._target_
    assert cfg.trainer.ckpt_dir


def test_loading_final_entry_uses_explicit_checkpoint_and_strict_config(monkeypatch, tmp_path):
    path = tmp_path / "replacement.safetensors"
    path.write_bytes(b"weights")
    cfg = registry.compose_experiment("loopvim-stage4-conv-final")
    cfg.trainer.ckpt_dir = str(path)
    cfg.model.recurrent_depth = 24
    cfg.model.memory_capacity = 128
    observed = {}
    model = SimpleNamespace(
        load_pretrained=lambda path, **kwargs: observed.update(path=path, **kwargs), setup_test=lambda accelerator: None
    )
    monkeypatch.setattr(
        registry, "instantiate", lambda value: observed.update(config=OmegaConf.to_container(value)) or model
    )
    monkeypatch.setattr(registry, "resolve_offline_checkpoint", lambda path: path)
    monkeypatch.setattr(registry, "logger", logging.getLogger(__name__))
    entry = registry.ModelEntry("final", "loopvim-stage4-conv-final", config=cfg)
    entry.ensure_loaded(object())
    assert observed["strict"] is True
    assert observed["path"] == str(path)
    assert observed["config"]["recurrent_depth"] == 24
    assert observed["config"]["memory_capacity"] == 128


@pytest.mark.parametrize(
    "field,value",
    [("depth_head_type", "linear"), ("global_attention_mode", "full"), ("embed_dim", 384), ("img_size", 252)],
)
def test_final_entry_rejects_architecture_override(field, value):
    from dvlt.util.final_models import validate_final_config

    cfg = registry.compose_experiment("loopvim-stage4-conv-final")
    cfg.model[field] = value
    with pytest.raises(ValueError, match=field):
        validate_final_config("loopvim-stage4-conv-final", cfg)


def test_runtime_overrides_keep_final_architecture():
    from dvlt.util.final_models import validate_final_config

    cfg = registry.compose_experiment("loopvim-stage4-conv-final")
    cfg.model.recurrent_depth = 32
    cfg.model.memory_capacity = 128
    cfg.model.memory_init_seed = 17
    cfg.model.decode_chunk_size = 8
    validate_final_config("loopvim-stage4-conv-final", cfg)
