"""Final K validation routes isolate training RNG and replay only missing results."""

import logging
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dvlt.engine import trainer as module
from dvlt.engine.trainer import Trainer


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "logger", logging.getLogger(__name__))
    monkeypatch.setattr(module, "broadcast_object_list", lambda values: values)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    trainer = Trainer.__new__(Trainer)
    core = SimpleNamespace(recurrent_depth=16, interval_sampling="linspace")
    trainer.model = SimpleNamespace(model=core, setup_test=lambda *args: None, setup_train=lambda *args, **kwargs: None)
    trainer.accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        is_main_process=True,
        unwrap_model=lambda value: value,
        wait_for_everyone=lambda: None,
    )
    trainer.output_dir = tmp_path
    trainer.validation_steps = 2000
    trainer.validation_recurrent_depths = (16, 24, 32)
    trainer.gradient_checkpointing = False
    trainer.preserve_training_rng_during_validation = True
    trainer.replay_incomplete_validation_on_resume = True
    trainer.tensorboard_purge_on_resume = True
    trainer._resume_incomplete_recurrent_depths = ()
    trainer._recurrent_depth_tensorboard_purge_steps = {}
    trainer.remove_validation_result = lambda: None
    trainer._make_recurrent_depth_validation_trackers = lambda step: []
    trainer._test_loop = lambda **kwargs: None
    return trainer


def test_validation_sweeps_final_k_and_restores_default(trainer):
    observed = []
    trainer._test_loop = lambda **kwargs: observed.append(
        (trainer.model.model.recurrent_depth, Path(kwargs["output_dir"]).name)
    )
    trainer._run_validation_cycle(2000)
    assert observed == [
        (16, "validation-2000"),
        (24, "validation-recurrent_depth_24-2000"),
        (32, "validation-recurrent_depth_32-2000"),
    ]
    assert trainer.model.model.recurrent_depth == 16


@pytest.mark.parametrize("failure", [False, True])
def test_validation_rng_and_model_mode_restored_on_success_or_failure(trainer, failure):
    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    saved = module._capture_training_rng_state(torch.device("cpu"))
    expected = draw()
    module._restore_training_rng_state(saved, torch.device("cpu"))
    modes = []
    trainer.model.setup_test = lambda accelerator: modes.append("test")
    trainer.model.setup_train = lambda accelerator, **kwargs: modes.append("train")

    def validation(**kwargs):
        draw()
        if failure:
            raise RuntimeError("validation failed")

    trainer._test_loop = validation
    if failure:
        with pytest.raises(RuntimeError, match="validation failed"):
            trainer._run_validation_cycle(2000)
    else:
        trainer._run_validation_cycle(2000)
    assert draw() == pytest.approx(expected)
    assert modes == ["test", "train"]
    assert trainer.model.model.recurrent_depth == 16


def test_resume_replays_only_missing_route_and_purges_correct_steps(trainer):
    for name in ("validation-2000", "validation-recurrent_depth_32-2000"):
        directory = trainer.output_dir / name
        directory.mkdir()
        (directory / "summary_metrics.json").write_text("{}")
    assert trainer._resume_validation_replay_required(2000)
    assert trainer._resume_incomplete_recurrent_depths == (24,)
    trainer._configure_resume_tensorboard_purge_steps(2000, replay_validation=True)
    assert trainer._recurrent_depth_tensorboard_purge_steps == {24: 2000, 32: 2001}
    observed = []

    def validate(**kwargs):
        observed.append(trainer.model.model.recurrent_depth)
        (Path(kwargs["output_dir"]) / "summary_metrics.json").write_text("{}")

    trainer._test_loop = validate
    trainer._run_validation_cycle(2000, recurrent_depths_override=trainer._resume_incomplete_recurrent_depths)
    assert observed == [24]
    assert trainer.model.model.recurrent_depth == 16
    assert not trainer._resume_validation_replay_required(2000)
    assert not trainer._resume_validation_replay_required(2001)


def test_non_main_rank_uses_broadcast_replay_decision(trainer, monkeypatch):
    trainer.accelerator.is_main_process = False
    monkeypatch.setattr(module, "broadcast_object_list", lambda values: [(24, 32)])
    assert trainer._resume_validation_replay_required(2000)
    assert trainer._resume_incomplete_recurrent_depths == (24, 32)


def test_model_memory_sampler_spec_reaches_data_module(trainer):
    spec = object()
    trainer.model.model.memory_capacity_train_sampler_spec = spec
    observed = []
    trainer.data_module = SimpleNamespace(configure_memory_train_sampler=observed.append)
    trainer._configure_memory_train_sampler()
    assert observed == [spec]
