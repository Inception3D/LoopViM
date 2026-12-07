"""Dataset scopes and Pareto membership are computed from unrounded observations."""

import copy
import json
import math

import numpy as np
import pytest
import test_paper

from dvlt.evaluation import dataset_figures as figures
from dvlt.evaluation import paper


complete_run = test_paper.complete_run


@pytest.mark.parametrize(
    "costs,values,higher,expected",
    [
        ([1, 1, 2, 3], [2, 2, 1, 3], True, [True, True, False, True]),
        ([1, 1, 2, 3], [2, 2, 3, 1], False, [True, True, False, True]),
        ([1, 1], [1, 1 + 1e-13], True, [False, True]),
        ([1, 2, 3], [3, 3, 3], True, [True, False, False]),
    ],
)
def test_strict_dominance_retains_ties_and_precision(costs, values, higher, expected):
    assert figures.nondominated(costs, values, higher_is_better=higher) == expected


@pytest.mark.parametrize("costs,values", [([], []), ([1], []), ([0], [1]), ([math.inf], [1]), ([1], [math.nan])])
def test_invalid_pareto_observations(costs, values):
    with pytest.raises(ValueError):
        figures.nondominated(costs, values)


def test_dataset_means_match_raw_records_without_mutating_shared_data(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    original = copy.deepcopy(data)
    for group in figures.GROUPS:
        selected = figures.dataset_data(data, group)
        datasets = paper.DATASETS if group == "Average3" else (group,)
        for name in data.models:
            observations = [
                json.loads((complete_run / "accuracy" / name / f"v{v:04d}" / f"{d}.json").read_text())["metrics"]
                for v in paper.VIEWS
                for d in datasets
            ]
            for metric in paper.METRICS:
                expected = math.fsum(r[metric] for r in observations) / len(observations)
                assert selected.means[name][metric] == pytest.approx(expected, rel=1e-14)
            assert selected.cost(name) == data.cost(name)
            assert selected.flops is data.flops
    assert data == original
    with pytest.raises(ValueError, match="Unknown"):
        figures.dataset_data(data, "Other")
    data.manifest["datasets"] = [*paper.DATASETS[:2], "Other"]
    with pytest.raises(ValueError, match="require"):
        figures.dataset_data(data, "Average3")


@pytest.mark.parametrize("thousand", [False, True])
def test_all_cr_cost_axes_and_values(complete_run, thousand):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, rows = paper._cost_figure(data, all_grid=True, at_1000_views=thousand)
    try:
        paper._verify_layout(fig)
        assert len(rows) == 16 * 6
        for row in rows:
            name = row["profile_model"]
            costs = [
                json.loads((complete_run / "flops" / name / f"v{v:04d}.json").read_text())["flops"]
                for v in ((1000,) if thousand else paper.VIEWS)
            ]
            expected = math.fsum(costs) / len(costs) / (1e15 if thousand else 1e12)
            assert row["cost_value"] == expected
            assert row["cost_unit"] == ("PFLOPs" if thousand else "TFLOPs")
        for ax in fig.axes:
            assert ax.get_xlabel() == ("PFLOPs" if thousand else "Mean TFLOPs")
    finally:
        paper.plt.close(fig)


@pytest.mark.parametrize("thousand", [False, True])
def test_frontier_contains_all_models_and_only_nondominated_connections(complete_run, thousand):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, rows = figures.frontier_figure(data, at_1000_views=thousand)
    try:
        paper._verify_layout(fig)
        assert len(rows) == 25
        assert {r["profile_model"] for r in rows} == set(data.models)
        keep = []
        for row in rows:
            competitors = [r for r in rows if r["cost"] <= row["cost"] and r["task_score"] >= row["task_score"]]
            optimal = all((r["cost"], r["task_score"]) == (row["cost"], row["task_score"]) for r in competitors)
            assert row["pareto_optimal"] == optimal
            if optimal:
                keep.append((row["cost"], row["task_score"]))
        line = next(line for line in fig.axes[0].lines if line.get_gid() == "pareto-frontier")
        np.testing.assert_array_equal(line.get_xydata(), sorted(set(keep)))
        assert not any(line.get_gid() == "preset-sweep" for line in fig.axes[0].collections)
    finally:
        paper.plt.close(fig)


def test_failed_export_never_publishes_partial_figures(complete_run, tmp_path, monkeypatch):
    output = tmp_path / "figures"
    saved = []

    def fail(destination, fig, rows, group):
        paper.plt.close(fig)
        saved.append(destination)
        if len(saved) == 2:
            raise ValueError("failed figure validation")
        destination.parent.mkdir(parents=True)
        destination.with_suffix(".csv").write_text("staged")

    monkeypatch.setattr(figures, "_save", fail)
    with pytest.raises(ValueError, match="validation"):
        figures.render_dataset_figures(complete_run / "manifest.json", output)
    assert not list(tmp_path.iterdir())
    output.mkdir()
    with pytest.raises(FileExistsError):
        figures.render_dataset_figures(complete_run / "manifest.json", output)
