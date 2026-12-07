"""Replaceable local final weights and strict architecture compatibility."""

from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from dvlt.util import final_models as fm


MODEL_ID = "loopvim-stage2-linear-final"


class TinyWrapper:
    def __init__(self, config):
        self.config = config
        self.model = torch.nn.Linear(2, 2)
        self.accelerator = None

    def load_pretrained(self, path, strict):
        self.model.load_state_dict(load_file(path), strict=strict)

    def setup_test(self, accelerator):
        self.accelerator = accelerator


def config():
    return OmegaConf.create(
        {
            "model": {"recurrent_depth": 32, "memory_capacity": 128, "memory_init_seed": 7},
            "trainer": {"ckpt_dir": None},
        }
    )


@pytest.fixture(autouse=True)
def tiny_canonical_config(monkeypatch):
    # Tests exercise strict state loading with a tiny architecture instead of
    # allocating final model weights. Structural acceptance tests below restore
    # the real canonical config explicitly.
    from dvlt.util import model_registry

    monkeypatch.setattr(model_registry, "compose_experiment", lambda model_id: config())


def bundle(root, state=None):
    directory = root / MODEL_ID
    directory.mkdir(exist_ok=True)
    save_file(state if state is not None else torch.nn.Linear(2, 2).state_dict(), directory / "model.safetensors")
    return directory


def test_replace_weights_without_manifest_or_fixed_hash(monkeypatch, tmp_path):
    directory = bundle(tmp_path)
    monkeypatch.setattr(fm, "instantiate", lambda cfg, **kwargs: TinyWrapper(cfg))
    cfg = config()
    accelerator = SimpleNamespace(device="cpu")
    first = fm.load_final_model(MODEL_ID, tmp_path, accelerator=accelerator, config=cfg)
    replacement = {key: torch.full_like(value, 3) for key, value in first.model.state_dict().items()}
    save_file(replacement, directory / "model.safetensors")
    # Metadata is never consulted: a user only replaces the weight file.
    (directory / "manifest.json").write_text('{"obsolete": true}')
    second = fm.load_final_model(MODEL_ID, tmp_path, accelerator=accelerator, config=cfg)
    assert torch.equal(second.model.weight, replacement["weight"])
    assert second.config.recurrent_depth == 32
    assert second.config.memory_capacity == 128
    assert second.config.memory_init_seed == 7
    assert second.accelerator is accelerator


@pytest.mark.parametrize("invalid", ["missing", "unexpected", "shape"])
def test_bad_weights_fail_strict_load(monkeypatch, tmp_path, invalid):
    state = torch.nn.Linear(2, 2).state_dict()
    if invalid == "missing":
        del state["bias"]
    elif invalid == "unexpected":
        state["other"] = torch.ones(1)
    else:
        state["weight"] = torch.ones(3, 2)
    bundle(tmp_path, state)
    monkeypatch.setattr(fm, "instantiate", lambda cfg, **kwargs: TinyWrapper(cfg))
    with pytest.raises(RuntimeError):
        fm.load_final_model(MODEL_ID, tmp_path, accelerator=object(), config=config())


def test_local_resolution_and_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPVIM_FINAL_MODELS_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        fm.resolve_final_checkpoint(MODEL_ID)
    directory = bundle(tmp_path)
    assert fm.resolve_final_checkpoint(MODEL_ID) == str(directory / "model.safetensors")
    assert fm.resolve_final_checkpoint(MODEL_ID, checkpoint=directory / "model.safetensors") == str(
        directory / "model.safetensors"
    )
    with pytest.raises(ValueError, match="Unknown final model"):
        fm.resolve_final_checkpoint("unknown", tmp_path)


def test_explicit_checkpoint_preserves_config(monkeypatch, tmp_path):
    directory = bundle(tmp_path)
    cfg = config()
    cfg.trainer.ckpt_dir = str(directory / "model.safetensors")
    monkeypatch.setattr(fm, "instantiate", lambda value, **kwargs: TinyWrapper(value))
    model = fm.load_final_model(MODEL_ID, accelerator=object(), config=cfg)
    assert model.config == cfg.model


def test_relative_paths_use_working_directory_in_any_install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOOPVIM_FINAL_MODELS_ROOT", raising=False)
    root = tmp_path / "outputs" / "final_models"
    root.mkdir(parents=True)
    directory = bundle(root)
    assert fm.final_models_root() == root
    assert fm.resolve_final_checkpoint(MODEL_ID) == str(directory / "model.safetensors")
    assert fm.resolve_final_checkpoint(MODEL_ID, checkpoint=Path("outputs/final_models") / MODEL_ID) == str(
        directory / "model.safetensors"
    )
    monkeypatch.setenv("LOOPVIM_FINAL_MODELS_ROOT", "outputs/final_models")
    assert fm.resolve_final_checkpoint(MODEL_ID) == str(directory / "model.safetensors")
