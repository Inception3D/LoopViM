from unittest.mock import Mock

import pytest
import torch

from dvlt.engine.trainer import (
    Trainer,
    _gather_timing_metric_maxima,
    _gather_timing_window_statistics,
    _gather_train_loader_rebuild_time_max,
    _TimingWindowAccumulator,
)


class FakeTimingAccelerator:
    def __init__(self, gathered_values):
        self.device = torch.device("cpu")
        self.gathered_values = torch.tensor(gathered_values, dtype=torch.float32)

    def gather(self, local_values):
        assert local_values.ndim == 2
        assert local_values.shape[0] == 1
        return self.gathered_values


def test_gather_timing_metric_maxima_reports_slowest_rank():
    # Timing keys are sorted as data, forward, total. Non-time metrics are ignored.
    accelerator = FakeTimingAccelerator(
        [
            [0.1, 1.0, 2.0],
            [4.0, 0.8, 5.0],
            [0.2, 3.0, 4.5],
        ]
    )

    maxima = _gather_timing_metric_maxima(
        accelerator,
        {
            "total_time": 2.0,
            "data_time": 0.1,
            "forward_time": 1.0,
            "other_time": 0.5,
            "cpu_memory_used_gb": 12.0,
        },
    )

    assert maxima == {
        "data_time_max": pytest.approx(4.0),
        "forward_time_max": pytest.approx(3.0),
        "total_time_max": pytest.approx(5.0),
        "data_time_max_rank": 1,
        "total_time_max_rank": 1,
    }


def test_gather_timing_metric_maxima_single_process():
    accelerator = FakeTimingAccelerator([[0.25, 0.75]])

    maxima = _gather_timing_metric_maxima(
        accelerator,
        {"total_time": 0.75, "data_time": 0.25},
    )

    assert maxima == {
        "data_time_max": pytest.approx(0.25),
        "total_time_max": pytest.approx(0.75),
        "data_time_max_rank": 0,
        "total_time_max_rank": 0,
    }


def test_gather_train_loader_rebuild_time_reports_slowest_rank():
    accelerator = FakeTimingAccelerator([[2.0], [30.0], [4.0]])

    maximum = _gather_train_loader_rebuild_time_max(accelerator, 2.0)

    assert maximum == {
        "train_loader_rebuild_time_max": pytest.approx(30.0),
        "train_loader_rebuild_time_max_rank": 1,
    }


def test_timing_window_accumulates_means_and_maxima():
    timing_window = _TimingWindowAccumulator()
    timing_window.add({"data_time": 0.1, "metrics_sync_time": 0.0, "total_time": 2.0})
    timing_window.add({"data_time": 0.3, "metrics_sync_time": 0.4, "total_time": 3.0})

    means, maxima = timing_window.statistics()

    assert means == pytest.approx({"data_time": 0.2, "metrics_sync_time": 0.2, "total_time": 2.5})
    assert maxima == pytest.approx({"data_time": 0.3, "metrics_sync_time": 0.4, "total_time": 3.0})


def test_gather_timing_window_statistics_reports_global_window_tail():
    timing_window = _TimingWindowAccumulator()
    timing_window.add({"data_time": 0.1, "metrics_sync_time": 0.0, "total_time": 2.0})
    accelerator = FakeTimingAccelerator(
        [
            [0.2, 0.1, 2.5, 0.3, 0.5, 3.0],
            [0.4, 0.2, 3.5, 1.2, 0.4, 5.0],
        ]
    )

    statistics = _gather_timing_window_statistics(accelerator, timing_window)

    assert statistics == {
        "data_time": pytest.approx(0.3),
        "metrics_sync_time": pytest.approx(0.15),
        "total_time": pytest.approx(3.0),
        "data_time_max": pytest.approx(1.2),
        "metrics_sync_time_max": pytest.approx(0.5),
        "total_time_max": pytest.approx(5.0),
        "data_time_max_rank": 1,
        "total_time_max_rank": 1,
    }


def test_trainer_reuses_prepared_test_dataloaders():
    expected = {"dataset": object()}
    data_module = Mock()
    data_module.test_dataloaders.return_value = expected
    trainer = Trainer(model=Mock(), data=data_module, experiment_logger=())
    trainer.accelerator = object()

    first = trainer._get_test_dataloaders()
    second = trainer._get_test_dataloaders()

    assert first is expected
    assert second is expected
    data_module.test_dataloaders.assert_called_once_with(accelerator=trainer.accelerator)
