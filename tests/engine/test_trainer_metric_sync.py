from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dvlt.config.schema import TrainerConfig
from dvlt.engine.trainer import (
    Trainer,
    _gather_metric_means,
    _metric_log_due,
    _MetricWindowAccumulator,
    _reduce_batched_metric_means,
    _reduce_metric_extrema,
    _train_loader_rebuild_due,
)


class FakeMetricAccelerator:
    def __init__(self, distributed_offset=0.0):
        self.distributed_offset = distributed_offset
        self.gather_calls = 0
        self.reduce_calls = 0

    def gather(self, local_value):
        self.gather_calls += 1
        return torch.stack((local_value, local_value + 2 * self.distributed_offset))

    def reduce(self, packed_values, reduction):
        assert reduction == "mean"
        self.reduce_calls += 1
        reduced = packed_values.clone()
        reduced[:-1] += self.distributed_offset
        return reduced


def _local_metrics():
    loss = torch.tensor(2.0)
    pbar = {"pbar_b": torch.tensor(4.0), "pbar_a": torch.tensor(6.0)}
    tracker = {"tracker_b": torch.tensor(8.0), "tracker_a": torch.tensor(10.0)}
    return loss, pbar, tracker


def test_batched_metric_sync_defaults_off():
    assert TrainerConfig().batched_metric_sync is False
    assert TrainerConfig().metric_log_interval == 1
    assert TrainerConfig().tensorboard_purge_on_resume is False
    assert TrainerConfig().rebuild_train_dataloader_after_validation is False
    assert TrainerConfig().rebuild_train_dataloader_every_n_validations == 1
    assert TrainerConfig().preserve_training_rng_during_validation is False
    assert TrainerConfig().replay_incomplete_validation_on_resume is False


def test_train_loader_rebuild_only_triggers_on_enabled_validation_boundaries():
    assert not _train_loader_rebuild_due(True, 1_999, 2_000, False)
    assert _train_loader_rebuild_due(True, 2_000, 2_000, False)
    assert not _train_loader_rebuild_due(False, 2_000, 2_000, False)
    assert not _train_loader_rebuild_due(True, 2_000, 2_000, True)


def test_train_loader_rebuild_uses_global_validation_ordinal_after_resume():
    every_n_validations = 2
    validation_steps = 2_000

    assert not _train_loader_rebuild_due(True, 2_000, validation_steps, False, every_n_validations)
    assert _train_loader_rebuild_due(True, 4_000, validation_steps, False, every_n_validations)

    # A resume from checkpoint-6000 must retain ordinal 3 rather than restarting at ordinal 1.
    resumed_global_step = 6_000
    assert not _train_loader_rebuild_due(
        True,
        resumed_global_step,
        validation_steps,
        False,
        every_n_validations,
    )
    assert _train_loader_rebuild_due(True, 8_000, validation_steps, False, every_n_validations)
    assert not _train_loader_rebuild_due(True, 10_000, validation_steps, False, every_n_validations)


def test_train_loader_rebuild_interval_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        Trainer(
            model=Mock(),
            data=Mock(train_loader_mode="batched"),
            experiment_logger=(),
            rebuild_train_dataloader_every_n_validations=0,
        )


def test_train_loader_rebuild_rejects_sample_parallel_mode():
    with pytest.raises(ValueError, match="supports only.*batched or bounded_reusable"):
        Trainer(
            model=Mock(),
            data=Mock(train_loader_mode="sample_parallel"),
            experiment_logger=(),
            rebuild_train_dataloader_after_validation=True,
        )


def test_windowed_metric_logging_requires_batched_sync_and_minimal_profiler():
    with pytest.raises(ValueError, match="requires batched_metric_sync"):
        Trainer(model=Mock(), data=Mock(), experiment_logger=(), metric_log_interval=20)

    with pytest.raises(ValueError, match="requires trainer.profiler=minimal"):
        Trainer(
            model=Mock(),
            data=Mock(),
            experiment_logger=(),
            batched_metric_sync=True,
            metric_log_interval=20,
            profiler="full",
        )

    with pytest.raises(ValueError, match="at least 1"):
        Trainer(
            model=Mock(),
            data=Mock(),
            experiment_logger=(),
            batched_metric_sync=True,
            metric_log_interval=0,
        )


def test_metric_window_accumulates_local_means_and_resets():
    accumulator = _MetricWindowAccumulator()
    loss, pbar, tracker = _local_metrics()
    accumulator.add(loss, pbar, tracker)
    accumulator.add(
        loss + 2,
        {key: value + 2 for key, value in pbar.items()},
        {key: value + 2 for key, value in tracker.items()},
    )

    mean_loss, mean_pbar, mean_tracker, local_error = accumulator.means()

    assert mean_loss.item() == pytest.approx(3.0)
    assert {key: value.item() for key, value in mean_pbar.items()} == pytest.approx({"pbar_b": 5.0, "pbar_a": 7.0})
    assert {key: value.item() for key, value in mean_tracker.items()} == pytest.approx(
        {"tracker_b": 9.0, "tracker_a": 11.0}
    )
    assert local_error is None

    accumulator.reset()
    with pytest.raises(RuntimeError, match="empty metric window"):
        accumulator.means()


def test_metric_window_accumulates_low_precision_metrics_in_float32():
    accumulator = _MetricWindowAccumulator()
    accumulator.add(
        torch.tensor(1.0, dtype=torch.bfloat16),
        {"pbar": torch.tensor(2.0, dtype=torch.bfloat16)},
        {"tracker": torch.tensor(3.0, dtype=torch.bfloat16)},
    )

    mean_loss, mean_pbar, mean_tracker, _ = accumulator.means()

    assert mean_loss.dtype == torch.float32
    assert mean_pbar["pbar"].dtype == torch.float32
    assert mean_tracker["tracker"].dtype == torch.float32


def test_metric_window_records_direct_memory_capacity_distribution_and_extrema():
    accumulator = _MetricWindowAccumulator(
        memory_capacity_histogram_values=(16, 32, 64, 128),
    )
    for memory_capacity in (16, 64, 64, 128):
        accumulator.add(
            torch.tensor(1.0),
            {},
            {"memory_capacity": torch.tensor(float(memory_capacity))},
        )

    _, _, tracker_means, error = accumulator.means()
    extrema = accumulator.extrema()

    assert error is None
    assert tracker_means["memory_capacity"].item() == 68
    assert tracker_means["memory_capacity_fraction_16"].item() == pytest.approx(0.25)
    assert tracker_means["memory_capacity_fraction_32"].item() == 0
    assert tracker_means["memory_capacity_fraction_64"].item() == pytest.approx(0.5)
    assert tracker_means["memory_capacity_fraction_128"].item() == pytest.approx(0.25)
    assert extrema["memory_capacity_min"].item() == 16
    assert extrema["memory_capacity_max"].item() == 128


def test_metric_window_records_indexed_recurrent_depth_distribution_and_extrema():
    accumulator = _MetricWindowAccumulator(recurrent_depth_histogram_values=(8, 16, 32, 64))
    for recurrent_depth in (8, 16, 32, 32, 64):
        accumulator.add(torch.tensor(1.0), {}, {"recurrent_depth": torch.tensor(float(recurrent_depth))})

    _, _, tracker_means, error = accumulator.means()
    extrema = accumulator.extrema()

    assert error is None
    assert tracker_means["recurrent_depth"].item() == pytest.approx(30.4)
    assert tracker_means["recurrent_depth_fraction_8"].item() == pytest.approx(0.2)
    assert tracker_means["recurrent_depth_fraction_16"].item() == pytest.approx(0.2)
    assert tracker_means["recurrent_depth_fraction_32"].item() == pytest.approx(0.4)
    assert tracker_means["recurrent_depth_fraction_64"].item() == pytest.approx(0.2)
    assert extrema["recurrent_depth_min"].item() == 8
    assert extrema["recurrent_depth_max"].item() == 64


def test_weighted_recurrent_depth_sampler_registers_all_histogram_candidates():
    trainer = Trainer.__new__(Trainer)
    core_model = SimpleNamespace(
        recurrent_depth_train_sampler_spec=SimpleNamespace(
            is_dynamic=True,
            mode="weighted_categorical",
            depths=(8, 16, 24, 32, 48, 64),
        )
    )
    trainer.model = SimpleNamespace(model=core_model)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda model: model)

    assert trainer._recurrent_depth_training_histogram_values() == (8, 16, 24, 32, 48, 64)


def test_metric_window_extrema_reduce_with_global_min_and_max(monkeypatch):
    class FakeExtremaAccelerator:
        num_processes = 8

    reductions = []

    def fake_all_reduce(values, op):
        reductions.append(op)
        if op == torch.distributed.ReduceOp.MIN:
            values.sub_(1)
        else:
            values.add_(2)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    accelerator = FakeExtremaAccelerator()
    reduced = _reduce_metric_extrema(
        accelerator,
        {
            "batch_views_min": torch.tensor(8.0),
            "batch_views_max": torch.tensor(12.0),
            "effective_tokens_min": torch.tensor(100.0),
            "effective_tokens_max": torch.tensor(140.0),
        },
    )

    assert reductions == [torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX]
    assert reduced == pytest.approx(
        {
            "batch_views_min": 7,
            "effective_tokens_min": 99,
            "batch_views_max": 14,
            "effective_tokens_max": 142,
        }
    )


def test_metric_window_retains_key_mismatch_until_collective_boundary():
    accumulator = _MetricWindowAccumulator()
    loss, pbar, tracker = _local_metrics()
    accumulator.add(loss, pbar, tracker)
    accumulator.add(loss, {"pbar_a": pbar["pbar_a"]}, tracker)
    mean_loss, mean_pbar, mean_tracker, local_error = accumulator.means()
    accelerator = FakeMetricAccelerator()

    assert "pbar keys changed" in local_error
    with patch(
        "dvlt.engine.trainer.broadcast_object_list",
        return_value=[list(mean_pbar), list(mean_tracker)],
    ):
        with pytest.raises(RuntimeError, match="Metric key mismatch across ranks"):
            _reduce_batched_metric_means(
                accelerator,
                mean_loss,
                mean_pbar,
                mean_tracker,
                local_error=local_error,
            )
    assert accelerator.reduce_calls == 1


def test_metric_log_due_uses_optimizer_steps_and_flushes_final_partial_window():
    assert not _metric_log_due(18, 100, 20, True)
    assert _metric_log_due(19, 100, 20, True)
    assert not _metric_log_due(19, 100, 20, False)
    assert _metric_log_due(94, 95, 20, True)


def test_batched_and_legacy_metric_means_match_and_preserve_global_key_order():
    loss, pbar, tracker = _local_metrics()
    global_keys = [["pbar_a", "pbar_b"], ["tracker_a", "tracker_b"]]
    legacy_accelerator = FakeMetricAccelerator(distributed_offset=1.0)
    batched_accelerator = FakeMetricAccelerator(distributed_offset=1.0)

    with patch("dvlt.engine.trainer.broadcast_object_list", side_effect=[global_keys, global_keys]):
        legacy = _gather_metric_means(legacy_accelerator, loss, pbar, tracker)
        batched = _reduce_batched_metric_means(batched_accelerator, loss, pbar, tracker)

    assert batched[:3] == legacy
    assert list(batched[1]) == global_keys[0]
    assert list(batched[2]) == global_keys[1]
    assert batched[3] == (tuple(global_keys[0]), tuple(global_keys[1]))
    assert legacy_accelerator.gather_calls == 5
    assert batched_accelerator.reduce_calls == 1


def test_batched_metric_means_reuses_cached_keys_without_broadcast():
    loss, pbar, tracker = _local_metrics()
    cached_keys = (("pbar_a", "pbar_b"), ("tracker_a", "tracker_b"))
    accelerator = FakeMetricAccelerator(distributed_offset=1.0)

    with patch("dvlt.engine.trainer.broadcast_object_list") as broadcast:
        _, pbar_means, tracker_means, returned_keys = _reduce_batched_metric_means(
            accelerator,
            loss,
            pbar,
            tracker,
            cached_keys,
        )

    broadcast.assert_not_called()
    assert list(pbar_means) == ["pbar_a", "pbar_b"]
    assert list(tracker_means) == ["tracker_a", "tracker_b"]
    assert returned_keys is cached_keys
    assert accelerator.reduce_calls == 1


def test_batched_metric_means_single_process():
    loss, pbar, tracker = _local_metrics()
    accelerator = FakeMetricAccelerator()

    with patch(
        "dvlt.engine.trainer.broadcast_object_list",
        return_value=[list(pbar), list(tracker)],
    ):
        total_loss, pbar_means, tracker_means, _ = _reduce_batched_metric_means(
            accelerator,
            loss,
            pbar,
            tracker,
        )

    assert total_loss == pytest.approx(loss.item())
    assert pbar_means == pytest.approx({key: value.item() for key, value in pbar.items()})
    assert tracker_means == pytest.approx({key: value.item() for key, value in tracker.items()})
    assert accelerator.reduce_calls == 1


def test_batched_metric_means_reports_cached_key_mismatch_after_reduce():
    accelerator = FakeMetricAccelerator()
    cached_keys = (("expected_pbar",), ("expected_tracker",))

    with pytest.raises(RuntimeError, match="Metric key mismatch across ranks") as error:
        _reduce_batched_metric_means(
            accelerator,
            torch.tensor(1.0),
            {"unexpected_pbar": torch.tensor(2.0)},
            {"expected_tracker": torch.tensor(3.0)},
            cached_keys,
        )

    assert "missing pbar=['expected_pbar']" in str(error.value)
    assert "unexpected pbar=['unexpected_pbar']" in str(error.value)
    assert accelerator.reduce_calls == 1
