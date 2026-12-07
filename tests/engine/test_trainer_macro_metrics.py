import pytest
import torch

from dvlt.engine.trainer import (
    _compute_macro_average_metrics,
    _compute_validation_group_summaries,
    _flatten_metrics_for_logging,
    _normalize_validation_dataset_groups,
)


def test_flatten_metrics_for_logging_skips_nested_std_and_nonfinite_values():
    metrics = {
        "depth": {
            "AbsRel": 0.2,
            "AbsRel_std": 0.1,
            "Delta1": torch.tensor(0.9),
            "per_sequence": {"scene_a": {"AbsRel": 0.3}},
            "bad": float("nan"),
        },
        "scalar_callback": 4,
        "vector_callback": torch.tensor([1.0, 2.0]),
    }

    flat = _flatten_metrics_for_logging(metrics)

    assert flat == {
        "depth_AbsRel": 0.2,
        "depth_Delta1": pytest.approx(0.9),
        "scalar_callback": 4.0,
    }


def test_compute_macro_average_metrics_uses_available_dataset_metrics_only():
    dataset_metrics = {
        "dataset_a": {"depth_AbsRel": 1.0, "depth_Delta1": 0.5},
        "dataset_b": {"depth_AbsRel": 3.0},
        "dataset_c": {"depth_AbsRel": float("nan"), "depth_Delta1": 0.7},
    }

    macro, counts = _compute_macro_average_metrics(dataset_metrics)

    assert macro == {
        "depth_AbsRel": 2.0,
        "depth_Delta1": pytest.approx(0.6),
    }
    assert counts == {
        "depth_AbsRel": 2,
        "depth_Delta1": 2,
    }


def test_validation_dataset_groups_are_disjoint_and_stable():
    groups = _normalize_validation_dataset_groups({"continuous_camera": ["a", "b"], "non_temporal": ["c"]})

    assert groups == {"continuous_camera": ("a", "b"), "non_temporal": ("c",)}
    with pytest.raises(ValueError, match="only one group"):
        _normalize_validation_dataset_groups({"first": ["a"], "second": ["a"]})


def test_validation_group_summaries_reuse_dataset_metrics_with_counts():
    summaries = _compute_validation_group_summaries(
        {"a": {"depth_absrel": 1.0}, "b": {"depth_absrel": 3.0}, "c": {"depth_absrel": 9.0}},
        {"temporal": ("a", "b"), "non_temporal": ("c",)},
    )

    assert summaries["temporal"] == {
        "macro_average": {"depth_absrel": 2.0},
        "macro_counts": {"depth_absrel": 2},
        "dataset_count": 2,
        "datasets": ["a", "b"],
    }
    assert summaries["non_temporal"]["macro_average"] == {"depth_absrel": 9.0}
