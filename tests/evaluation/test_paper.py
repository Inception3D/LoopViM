"""Paper figures require a complete, consistently identified evaluation run."""

import csv
import json
import math
import re
import shutil

import numpy as np
import pytest
from PIL import Image

from dvlt.evaluation import paper


PRIVATE_FIXTURE_MARKER = "private-fixture-metadata"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture(scope="module")
def complete_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper-input")
    models = [
        dict(id=paper.model_id(c, r), label=f"LoopViM C{c}/R{r}", family="loopvim", capacity=c, depth=r)
        for c in paper.CAPACITIES
        for r in paper.DEPTHS
    ] + [
        dict(
            id=name,
            label=label,
            family=name,
            capacity=None,
            depth=8 if name == "dvlt_r8" else 16 if name == "dvlt_r16" else None,
        )
        for name, (label, *_) in paper.BASELINES.items()
    ]
    profile_views = [*paper.VIEWS, 200, 500, 750, 1000, 1700]
    sample_specs = {
        (dataset, views): dict(
            sample_id=f"{dataset}/v{views:04d}/s0000",
            dataset_id=dataset,
            views=views,
            frame_ids=[f"frame{index:04d}" for index in range(views)],
        )
        for dataset in paper.DATASETS
        for views in paper.VIEWS
    }
    write_json(root / "samples.json", dict(samples=list(sample_specs.values())))
    sampling_sha256 = paper.digest(root / "samples.json")
    manifest = dict(
        schema_version=1,
        run_id="fixture",
        private_note=PRIVATE_FIXTURE_MARKER,
        models=models,
        accuracy_views=list(paper.VIEWS),
        profile_views=profile_views,
        datasets=list(paper.DATASETS),
        sampling_sha256=sampling_sha256,
        paths=dict(
            accuracy="accuracy", profile="profile", flops="flops", capacity="capacity.json", samples="samples.json"
        ),
    )
    capacities = {}
    for model_number, model in enumerate(models):
        name = model["id"]
        model["config_sha256"] = "config-" + name
        for views in paper.VIEWS:
            for dataset_number, dataset in enumerate(paper.DATASETS):
                # Each dataset/view/model contributes distinguishable values.
                base = 0.05 + model_number / 1000 + dataset_number / 100 + views / 10000
                values = dict(
                    pointmaps_abs_rel=base,
                    pose_ate_rmse=base * 2,
                    z_depth_abs_rel=base / 2,
                    pointmaps_inlier_thres_103=0.90 - base,
                    pose_auc_5=95 - base * 100,
                    z_depth_inlier_thres_103=0.85 - base,
                )
                record = dict(
                    model_id=name,
                    views=views,
                    dataset=dataset,
                    metrics=values,
                    samples=[dict(sample_specs[dataset, views], metrics=values)],
                    status="ok",
                    run_id="fixture",
                    config_sha256=model["config_sha256"],
                    sampling_sha256=sampling_sha256,
                )
                write_json(root / "accuracy" / name / f"v{views:04d}" / f"{dataset}.json", record)
        for views in profile_views:
            runtime = views * (1 + model_number / 50) / 100
            timings = [runtime * factor for factor in (0.98, 0.99, 1, 1.01, 1.02)]
            record = dict(
                model_id=name,
                views=views,
                status="ok",
                runtime_s=float(np.mean(timings)),
                runtime_std_s=float(np.std(timings)),
                timings_s=timings,
                peak_allocated_gib=1 + views / 30,
                warmup=3,
                iterations=5,
                run_id="fixture",
                config_sha256=model["config_sha256"],
            )
            write_json(root / "profile" / name / f"v{views:04d}.json", record)
        for views in [*paper.VIEWS, 1000]:
            record = dict(
                model_id=name,
                views=views,
                flops=views * (model_number + 10) * 1e11,
                parameters=100_000_000 if model["capacity"] else 100_000_000 + model_number * 20_000_000,
                unsupported_major_ops=0,
                status="ok",
                run_id="fixture",
                config_sha256=model["config_sha256"],
            )
            write_json(root / "flops" / name / f"v{views:04d}.json", record)
        capacities[name] = dict(
            last_success_views=1700, first_failure_views=None, failure_type=None, right_censored=True
        )
    write_json(root / "capacity.json", dict(run_id="fixture", models=capacities))
    write_json(root / "manifest.json", manifest)
    return root


@pytest.fixture
def mutable_run(complete_run, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(complete_run, target)
    return target


def change(path, **updates):
    record = json.loads(path.read_text())
    record.update(updates)
    write_json(path, record)


def test_independent_macro_means_and_compute(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    assert len(data.models) == 25
    name = "loopvim_c16_r8"
    values = [0.05 + dataset / 100 + views / 10000 for dataset in range(3) for views in paper.VIEWS]
    assert data.means[name]["pointmaps_abs_rel"] == pytest.approx(math.fsum(values) / 24)
    tier = "loopvim_c16_r16"
    assert data.cost(tier) == pytest.approx(sum(paper.VIEWS) / 8 * 11 / 10)
    metrics = dict(pointmaps_inlier_thres_103=0.5, pose_auc_5=80, z_depth_inlier_thres_103=0.8)
    assert paper.task_score(metrics) == pytest.approx(70)
    assert paper.parameter_area(400_000_000) == 2 * paper.parameter_area(200_000_000)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("run_id", "another-run", "Wrong run"),
        ("config_sha256", "another-mode", "configuration mismatch"),
        ("sampling_sha256", "other-samples", "different sampling"),
        ("dataset", "other-dataset", "wrong-dataset"),
    ],
)
def test_rejects_mixed_accuracy_protocols(mutable_run, field, value, message):
    path = mutable_run / "accuracy/loopvim_c16_r8/v0002/ETH3DWAI.json"
    change(path, **{field: value})
    with pytest.raises(ValueError, match=message):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_missing_dataset_never_uses_an_existing_average(mutable_run):
    (mutable_run / "accuracy/loopvim_c16_r8/v0002/ETH3DWAI.json").unlink()
    with pytest.raises(FileNotFoundError):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_rejects_duplicate_catalog_model(mutable_run):
    path = mutable_run / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["models"].append(manifest["models"][0])
    write_json(path, manifest)
    with pytest.raises(ValueError, match="distinct baselines"):
        paper.load_paper_data(path)


def test_rejects_fraction_metrics_in_percent(mutable_run):
    path = mutable_run / "accuracy/loopvim_c16_r8/v0002/ETH3DWAI.json"
    record = json.loads(path.read_text())
    record["metrics"]["pointmaps_inlier_thres_103"] = 70
    write_json(path, record)
    with pytest.raises(ValueError, match="Unexpected units"):
        paper.load_paper_data(mutable_run / "manifest.json")


@pytest.mark.parametrize(
    "updates,message",
    [
        ({"warmup": 1, "iterations": 1}, "three warmups"),
        ({"runtime_s": 2000}, "does not match"),
        ({"runtime_std_s": 999}, "standard deviation"),
    ],
)
def test_rejects_nonformal_or_corrupt_profiles(mutable_run, updates, message):
    change(mutable_run / "profile/loopvim_c16_r8/v0002.json", **updates)
    with pytest.raises(ValueError, match=message):
        paper.load_paper_data(mutable_run / "manifest.json")


def add_capacity_failure(root, model="dvlt_r16", status="oom"):
    directory = root / "profile" / model
    for path in directory.glob("v*.json"):
        if int(path.stem[1:]) > 100:
            path.unlink()
    ref = json.loads((directory / "v0100.json").read_text())
    failure = {key: ref[key] for key in ("model_id", "config_sha256", "run_id")}
    failure.update(views=150, status=status)
    write_json(directory / "v0150.json", failure)
    path = root / "capacity.json"
    record = json.loads(path.read_text())
    record["models"][model] = dict(
        last_success_views=100, first_failure_views=150, failure_type=status, right_censored=False
    )
    write_json(path, record)


def test_resource_failure_is_not_interpolated_into_speedup(mutable_run):
    add_capacity_failure(mutable_run)
    data = paper.load_paper_data(mutable_run / "manifest.json")
    fig, rows = paper._speedup_figure(data)
    try:
        successful = [row for row in rows if row["views"] == 100]
        assert len(successful) == 5
        assert all(row["speedup"] == row["baseline_runtime_s"] / row["model_runtime_s"] for row in successful)
        assert all(row["speedup"] is None for row in rows if row["views"] > 100)
        assert all(row["baseline_status"] == "not_measured" for row in rows if row["views"] > 150)
    finally:
        paper.plt.close(fig)
    fig, rows = paper._profile_figure(data)
    try:
        markers = [row for row in rows if row["kind"] == "failure_marker_display_only"]
        assert len(markers) == 1 and markers[0]["views"] == 150
        assert markers[0]["runtime_s"] is None and markers[0]["peak_allocated_gib"] is None
        assert markers[0]["display_memory_gib"] > 0
    finally:
        paper.plt.close(fig)


@pytest.mark.parametrize("status", ["indexing_limit", "error"])
def test_distinguishes_capacity_failure_from_software_error(mutable_run, status):
    add_capacity_failure(mutable_run, status=status)
    if status == "error":
        with pytest.raises(ValueError, match="capacity boundary"):
            paper.load_paper_data(mutable_run / "manifest.json")
    else:
        assert paper.load_paper_data(mutable_run / "manifest.json").capacity["dvlt_r16"]["failure_type"] == status


def test_right_censored_models_do_not_receive_failure_markers(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, rows = paper._profile_figure(data)
    try:
        assert not any(row["kind"] == "failure_marker_display_only" for row in rows)
        assert not any((line.get_gid() or "").startswith("capacity_display:") for ax in fig.axes for line in ax.lines)
    finally:
        paper.plt.close(fig)


def test_paths_cannot_fall_back_to_external_results(mutable_run, tmp_path):
    path = mutable_run / "manifest.json"
    record = json.loads(path.read_text())
    record["paths"]["accuracy"] = str(tmp_path / "other-run")
    write_json(path, record)
    with pytest.raises(ValueError, match="relative"):
        paper.load_paper_data(path)


def test_structural_counts_require_valid_audit(mutable_run):
    change(mutable_run / "flops/dvlt_r16/v0002.json", unsupported_major_ops=1)
    with pytest.raises(ValueError, match="Unaudited"):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_progress_sidecars_are_not_measurements(mutable_run):
    write_json(mutable_run / "profile/dvlt_r16/v0100.progress.json", {"status": "in_progress"})
    write_json(mutable_run / "flops/dvlt_r16/v0100.progress.json", {"status": "in_progress"})
    assert len(paper.load_paper_data(mutable_run / "manifest.json").models) == 25


def test_manifest_receipt_does_not_accept_edited_protocol(mutable_run):
    path = mutable_run / "manifest.json"
    record = json.loads(path.read_text())
    record["manifest_sha256"] = paper.fingerprint(record)
    record["seed"] = 918
    write_json(path, record)
    with pytest.raises(ValueError, match="manifest has changed"):
        paper.load_paper_data(path)


@pytest.mark.parametrize(
    "case,message",
    [
        ("smoke", "Smoke checks"),
        ("missing_sample", "coverage"),
        ("wrong_frame", "input frame"),
        ("wrong_mean", "mean of its sample"),
    ],
)
def test_rejects_partial_or_mismatched_sample_results(mutable_run, case, message):
    path = mutable_run / "accuracy/loopvim_c16_r8/v0002/ETH3DWAI.json"
    record = json.loads(path.read_text())
    if case == "smoke":
        record["smoke"] = True
    elif case == "missing_sample":
        record["samples"] = []
    elif case == "wrong_frame":
        record["samples"][0]["frame_ids"][0] = "a-different-frame"
    else:
        record["samples"][0]["metrics"]["pointmaps_abs_rel"] *= 2
    write_json(path, record)
    with pytest.raises(ValueError, match=message):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_loopvim_parameter_counts_are_shared_across_inference_settings(mutable_run):
    for path in (mutable_run / "flops/loopvim_c16_r8").glob("*.json"):
        change(path, parameters=200_000_000)
    with pytest.raises(ValueError, match="same model parameters"):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_invalidated_measurements_anywhere_in_run_prevent_publication(mutable_run):
    write_json(mutable_run / "worker_logs/task.invalid.json", dict(reason="foreign GPU process"))
    with pytest.raises(ValueError, match="invalidated measurements"):
        paper.load_paper_data(mutable_run / "manifest.json")


def test_task_axes_include_new_values_above_old_figure_domain(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, _ = paper._capacity_depth_figure(data, single=True)
    try:
        low, high = fig.axes[0].get_ylim()
        values = [task for line in fig.axes[0].lines for task in line.get_ydata()]
        assert max(values) > 73
        assert low < min(values) <= max(values) < high
    finally:
        paper.plt.close(fig)


def test_capacity_depth_legends_do_not_overlap_metric_titles(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, _ = paper._cost_figure(data, all_grid=True)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for legend in fig.legends:
            for axis in fig.axes:
                assert not legend.get_window_extent(renderer).overlaps(axis._left_title.get_window_extent(renderer))
    finally:
        paper.plt.close(fig)


def test_layout_validation_rejects_legend_title_overlap(complete_run):
    data = paper.load_paper_data(complete_run / "manifest.json")
    fig, _ = paper._cost_figure(data, all_grid=True)
    try:
        fig.canvas.draw()
        bounds = fig.axes[0]._left_title.get_window_extent(fig.canvas.get_renderer())
        fig.legends[0].set_bbox_to_anchor((bounds.x0 / fig.bbox.width, bounds.y1 / fig.bbox.height))
        with pytest.raises(ValueError, match="legend.*title"):
            paper._verify_layout(fig)
    finally:
        paper.plt.close(fig)


@pytest.mark.parametrize("builder", [paper._cost_figure, paper._task_cost_figure])
def test_1000_view_compute_preserves_accuracy_and_all_comparison_models(complete_run, builder):
    data = paper.load_paper_data(complete_run / "manifest.json")
    original, original_rows = builder(data)
    updated, rows = builder(data, at_1000_views=True)
    try:
        assert {row["profile_model"] for row in rows} == set(paper.BASELINES) | {
            paper._tier_id(tier) for tier in paper.TIERS
        }
        for before, row in zip(original_rows, rows, strict=True):
            name = row["profile_model"]
            raw = json.loads((complete_run / "flops" / name / "v1000.json").read_text())
            cost_field = "cost_value" if "cost_value" in row else "cost"
            assert row[cost_field] == raw["flops"] / 1e15
            assert row["cost_key"] == "pflops_1000"
            assert row["cost_unit"] == "PFLOPs"
            assert row["cost_views"] == "1000"
            assert row["accuracy_views"] == "2|4|8|16|24|32|50|100"
            assert row["accuracy_view_weight"] == 0.125
            for field in ("accuracy_raw", "accuracy_display", "task_score", *paper.METRICS):
                if field in before:
                    assert row[field] == before[field]
        for old_axis, new_axis in zip(original.axes, updated.axes, strict=True):
            assert old_axis.get_xlabel() == "Mean TFLOPs"
            assert new_axis.get_xlabel() == "PFLOPs"
            for old_line, new_line in zip(old_axis.lines, new_axis.lines, strict=True):
                np.testing.assert_array_equal(old_line.get_ydata(), new_line.get_ydata())
                name = new_line.get_gid()
                raw = json.loads((complete_run / "flops" / name / "v1000.json").read_text())
                np.testing.assert_array_equal(new_line.get_xdata(), [raw["flops"] / 1e15])
    finally:
        paper.plt.close(original)
        paper.plt.close(updated)


def test_full_render_has_exactly_eleven_portable_triplets(complete_run, tmp_path):
    output = paper.render_paper_figures(complete_run / "manifest.json", tmp_path / "figures")
    files = [path for path in output.rglob("*") if path.is_file()]
    assert len(files) == 33
    expected_counts = {0: 108, 1: 672, 2: 96, 3: 84, 5: 18, 6: 14, 7: 14}
    layout_indices = (0, 1, 2, 3, 4, 3, 5, 6, 7, 8, 7)
    for index, stem in enumerate(paper.FULL_STEMS + paper.SINGLE_STEMS):
        full_width = index < len(paper.FULL_STEMS)
        path = output / ("full_width" if full_width else "single_column") / stem
        width = 6.875 if full_width else 3.28125
        layout = layout_indices[index]
        height = paper.HEIGHTS[layout]
        with Image.open(path.with_suffix(".png")) as image:
            assert image.width == pytest.approx(width * 300, abs=1)
            assert image.height == pytest.approx(height * 300, abs=1)
            assert image.getpixel((0, 0))[:3] == (255, 255, 255)
        pdf = path.with_suffix(".pdf").read_bytes()
        assert pdf.startswith(b"%PDF")
        media = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
        assert media and float(media[1]) == pytest.approx(width * 72, abs=0.01)
        assert float(media[2]) == pytest.approx(height * 72, abs=0.01)
        text = path.with_suffix(".csv").read_text()
        assert str(complete_run) not in text
        assert PRIVATE_FIXTURE_MARKER not in text
        rows = list(csv.DictReader(text.splitlines()))
        assert not {"agent", "steps", "capacity", "depth"}.intersection(rows[0])
        if layout != 4:
            assert {"memory_capacity", "recurrent_depth"}.issubset(rows[0])
        assert not any(term in stem for term in ("agent_steps", "all_ka", "loopmem"))
        if layout in expected_counts:
            assert len(rows) == expected_counts[layout]
        assert rows
    with pytest.raises(FileExistsError):
        paper.render_paper_figures(complete_run / "manifest.json", output)
