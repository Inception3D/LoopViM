"""Render the quantitative evaluation plots from a completed run on the CPU."""

from __future__ import annotations

import csv
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from dvlt.evaluation.manifest import digest, fingerprint


VIEWS = (2, 4, 8, 16, 24, 32, 50, 100)
CAPACITIES = (16, 32, 64, 128)
DEPTHS = (8, 16, 24, 32)
CAPACITY_COLORS = {16: "#c8a044", 32: "#d37c36", 64: "#bd4b32", 128: "#823d45"}
INK = "#252522"
BASELINE_DASH = (0, (4, 2.6))
DATASETS = ("ETH3DWAI", "ScanNetPPWAI", "TartanAirV2WBWAI")
METRICS = {
    "pointmaps_abs_rel": ("Points AbsRel ↓", 1),
    "pose_ate_rmse": ("Pose ATE ↓", 1),
    "z_depth_abs_rel": ("Depth AbsRel ↓", 1),
    "pointmaps_inlier_thres_103": ("Points inliers @1.03 (%) ↑", 100),
    "pose_auc_5": ("Pose AUC@5° (%) ↑", 1),
    "z_depth_inlier_thres_103": ("Depth inliers @1.03 (%) ↑", 100),
}
TIERS = {
    "low": (16, 16, "#c8a044", "o"),
    "med": (32, 16, "#d37c36", "o"),
    "high": (64, 16, "#c25c34", "o"),
    "xhigh": (64, 24, "#9f4137", "o"),
    "max": (128, 24, "#823d45", "o"),
}
BASELINES = {
    "dvlt_r8": ("DVLT R8", "#1457c7", "o"),
    "dvlt_r16": ("DVLT R16", "#1457c7", "s"),
    "vggt_omega": ("VGGT-Ω", "#258875", "^"),
    "vggt": ("VGGT", "#258875", "s"),
    "da3_giant": ("DA3-Giant", "#8a769e", "o"),
    "da3_large": ("DA3-Large", "#8a769e", "p"),
    "pi3": ("Pi3", "#748993", "v"),
    "pi3x": ("Pi3X", "#748993", ">"),
    "mapanything_me": ("MapAnything", "#89867e", "D"),
}
FULL_STEMS = (
    "capacity_depth/capacity_depth_mean",
    "benchmark/average/benchmark_average_6metrics",
    "flops_accuracy/all_cr/flops_accuracy_1000views_loopvim_zoom",
    "flops_accuracy/tiers/flops_accuracy_weighted_2_100views",
    "profiling/profiling_memory_runtime_tiers_from100_through1000",
    "flops_accuracy/tiers/flops_accuracy_1000views",
)
SINGLE_STEMS = (
    "capacity_depth/task_score_vs_depth",
    "flops_accuracy/task_score_vs_flops_weighted_2_100views_model_size",
    "flops_accuracy/task_score_vs_flops_weighted_2_100views",
    "speedup/loopvim_speedup_tiers_vs_dvlt_r16_from100_through1000",
    "flops_accuracy/task_score_vs_flops_1000views",
)
HEIGHTS = (4.32, 5.82, 4.32, 4.92, 3.84, 3.26, 3.49, 3.49, 3.01)
STATUSES = {"ok", "oom", "indexing_limit", "error"}


def model_id(capacity, depth):
    return f"loopvim_c{capacity}_r{depth}"


def task_score(metrics):
    """Equal mean of three task rates; inliers are fractions and AUC is percent."""
    return (
        100 * metrics["pointmaps_inlier_thres_103"] + metrics["pose_auc_5"] + 100 * metrics["z_depth_inlier_thres_103"]
    ) / 3


def parameter_area(parameters):
    """Area in pt², shared by plotted circles and the parameter-count legend."""
    if isinstance(parameters, bool) or not isinstance(parameters, int) or parameters <= 0:
        raise ValueError("Parameter count must be a positive integer")
    return 225 * parameters / 1e9


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _number(value, label, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value <= 0 if positive else value < 0)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _run_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Evaluation inputs must be relative to their run manifest")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Evaluation input escapes the run directory")
    return resolved


@dataclass
class PaperData:
    manifest: dict
    models: dict
    accuracy: dict
    means: dict
    profile: dict
    capacity: dict
    flops: dict

    def cost(self, name):
        return math.fsum(self.flops[name, view]["flops"] for view in VIEWS) / len(VIEWS) / 1e12

    def parameters(self, name):
        return self.flops[name, 100]["parameters"]


def _identity(record, manifest, spec, views, kind):
    if (record.get("run_id"), record.get("model_id"), record.get("views")) != (
        manifest["run_id"],
        spec["id"],
        views,
    ):
        raise ValueError(f"Wrong run, model, or view identity in {kind}: {spec['id']}/{views}")
    if manifest.get("manifest_sha256") and record.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError(f"Run definition mismatch in {kind}: {spec['id']}")
    if spec.get("config_sha256") and record.get("config_sha256") != spec["config_sha256"]:
        raise ValueError(f"Inference configuration mismatch in {kind}: {spec['id']}")
    if kind == "accuracy" and manifest.get("sampling_sha256"):
        if record.get("sampling_sha256") != manifest["sampling_sha256"]:
            raise ValueError("Accuracy records use different sampling manifests")


def _expected_samples(root, manifest):
    if "samples" not in manifest["paths"]:
        return None
    path = _run_path(root, manifest["paths"]["samples"])
    if digest(path) != manifest.get("sampling_sha256"):
        raise ValueError("Sample manifest content does not match the run")
    samples = _read(path)["samples"]
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("Duplicate IDs in the sample manifest")
    result = {}
    for sample in samples:
        result.setdefault((sample["dataset_id"], sample["views"]), []).append(sample)
    expected = {(dataset, view) for dataset in manifest.get("datasets", DATASETS) for view in VIEWS}
    if set(result) != expected:
        raise ValueError("Sample manifest lacks the complete dataset/view grid")
    return result


def _validate_sample_results(record, expected):
    if record.get("smoke"):
        raise ValueError("Smoke checks cannot supply formal accuracy results")
    samples = record.get("samples", [])
    if [row.get("sample_id") for row in samples] != [row["sample_id"] for row in expected]:
        raise ValueError("Accuracy sample coverage or order differs from the shared sample manifest")
    if record.get("sample_count", len(samples)) != len(expected):
        raise ValueError("Accuracy sample count is incomplete")
    for actual, source in zip(samples, expected, strict=True):
        if actual.get("frame_ids") != source["frame_ids"]:
            raise ValueError("Accuracy used different input frame sequences")
    for metric in METRICS:
        values = [_number(row["metrics"][metric], f"sample {metric}") for row in samples]
        mean = math.fsum(values) / len(values)
        if not math.isclose(record["metrics"][metric], mean, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Accuracy metric does not match the mean of its sample records")


def _load_accuracy(root, manifest, models, expected_samples=None):
    datasets = manifest.get("datasets", list(DATASETS))
    if len(datasets) != 3 or len(set(datasets)) != 3:
        raise ValueError("Exactly three distinct benchmark datasets are required")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", dataset) for dataset in datasets):
        raise ValueError("Dataset IDs must be portable filename components")
    accuracy, means = {}, {}
    for name, spec in models.items():
        for view in VIEWS:
            for dataset in datasets:
                path = root / name / f"v{view:04d}" / f"{dataset}.json"
                record = _read(path)
                _identity(record, manifest, spec, view, "accuracy")
                if record.get("status") != "ok" or record.get("dataset") != dataset:
                    raise ValueError(f"Incomplete or wrong-dataset accuracy record: {name}/{view}/{dataset}")
                if record.get("smoke"):
                    raise ValueError("Smoke checks cannot supply formal accuracy results")
                values = record["metrics"]
                if not set(METRICS).issubset(values):
                    raise ValueError("Missing required accuracy metrics")
                for metric in METRICS:
                    value = _number(values[metric], metric)
                    upper = 1 if "inlier" in metric else 100 if metric == "pose_auc_5" else None
                    if upper is not None and value > upper:
                        raise ValueError(f"Unexpected units for {metric}")
                if expected_samples is not None:
                    _validate_sample_results(record, expected_samples[dataset, view])
                accuracy[name, view, dataset] = {metric: values[metric] for metric in METRICS}
            accuracy[name, view, "Average"] = {
                metric: math.fsum(accuracy[name, view, dataset][metric] for dataset in datasets) / 3
                for metric in METRICS
            }
        means[name] = {
            metric: math.fsum(accuracy[name, view, "Average"][metric] for view in VIEWS) / len(VIEWS)
            for metric in METRICS
        }
    return accuracy, means


def _load_profiles(root, manifest, models, boundaries):
    records = {}
    for name, spec in models.items():
        points = {}
        for path in sorted((root / name).glob("v*.json")):
            if path.name.endswith(".progress.json"):
                continue
            if not re.fullmatch(r"v\d{4,}\.json", path.name):
                raise ValueError(f"Invalid profiling record name: {path.name}")
            views = int(path.stem[1:])
            record = _read(path)
            _identity(record, manifest, spec, views, "profile")
            if record.get("status") not in STATUSES:
                raise ValueError("Unknown profiling status")
            if record["status"] == "ok":
                if record.get("warmup") != 3 or record.get("iterations") != 5:
                    raise ValueError("Formal profiles require three warmups and five measurements")
                runtime = _number(record.get("runtime_s"), "runtime", positive=True)
                std = _number(record.get("runtime_std_s"), "runtime standard deviation")
                _number(record.get("peak_allocated_gib"), "GPU memory", positive=True)
                timings = record.get("timings_s", [])
                if len(timings) != 5:
                    raise ValueError("Five raw timing observations are required")
                for value in timings:
                    _number(value, "timing observation", positive=True)
                if not math.isclose(runtime, math.fsum(timings) / 5, rel_tol=1e-8, abs_tol=1e-10):
                    raise ValueError("Runtime does not match its observations")
                # The producer may report population or sample standard deviation.
                if not any(
                    math.isclose(std, float(np.std(timings, ddof=d)), rel_tol=1e-7, abs_tol=1e-10) for d in (0, 1)
                ):
                    raise ValueError("Runtime standard deviation does not match its observations")
            points[views] = record
        boundary = boundaries[name]
        last, first = boundary.get("last_success_views"), boundary.get("first_failure_views")
        if not isinstance(last, int) or isinstance(last, bool) or last not in points or points[last]["status"] != "ok":
            raise ValueError(f"Missing formal last-success record: {name}")
        if first is None:
            if boundary.get("right_censored") is not True or boundary.get("failure_type"):
                raise ValueError("An open capacity boundary must be explicitly right-censored")
        elif (
            not isinstance(first, int)
            or isinstance(first, bool)
            or not 0 < first - last <= 50
            or boundary.get("right_censored") is not False
            or first not in points
            or points[first]["status"] not in {"oom", "indexing_limit"}
            or boundary.get("failure_type") != points[first]["status"]
        ):
            raise ValueError(f"Invalid or unrefined measured capacity boundary: {name}")
        expected = set(manifest.get("profile_views", VIEWS)) | set(VIEWS)
        expected = {view for view in expected if first is None or view <= first}
        if not expected.issubset(points):
            raise ValueError(f"Missing formal profiling points: {name}: {sorted(expected - points.keys())}")
        if any(view > last and record["status"] == "ok" for view, record in points.items()):
            raise ValueError("Capacity last-success disagrees with a larger successful measurement")
        if any(record["status"] == "error" for record in points.values()):
            raise ValueError(f"Unresolved profiling error for {name}")
        records[name] = points
    return records


def _load_flops(root, manifest, models):
    records = {}
    shared_parameters = set()
    tier_ids = {model_id(c, r) for c, r, *_ in TIERS.values()}
    for name, spec in models.items():
        parameters = set()
        for path in sorted((root / name).glob("v*.json")):
            if path.name.endswith(".progress.json"):
                continue
            views = int(path.stem[1:])
            record = _read(path)
            _identity(record, manifest, spec, views, "flops")
            if record.get("status") != "ok" or record.get("unsupported_major_ops") != 0:
                raise ValueError(f"Unaudited structural FLOPs record: {name}/{views}")
            _number(record.get("flops"), "FLOPs", positive=True)
            parameter_area(record.get("parameters"))
            parameters.add(record["parameters"])
            records[name, views] = record
        required = set(VIEWS) if name in tier_ids or name in BASELINES else set()
        if spec.get("capacity") is not None:
            required.add(1000)
        if len(parameters) != 1 or any((name, view) not in records for view in required):
            raise ValueError(f"Missing FLOPs views or inconsistent parameters: {name}")
        if spec.get("capacity") is not None:
            shared_parameters.update(parameters)
    if len(shared_parameters) != 1:
        raise ValueError("LoopViM inference settings must retain the same model parameters")
    return records


def load_paper_data(run_manifest_path):
    """Validate fresh measurements without consulting any repository defaults."""
    path = Path(run_manifest_path).resolve()
    if next(path.parent.rglob("*.invalid.json"), None) is not None:
        raise ValueError("The run contains invalidated measurements; resolve them before publication")
    manifest = _read(path)
    if manifest.get("manifest_sha256"):
        value = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        if fingerprint(value) != manifest["manifest_sha256"]:
            raise ValueError("Run manifest has changed")
    if manifest.get("schema_version") != 1 or not manifest.get("run_id"):
        raise ValueError("Expected an evaluation run manifest with schema_version=1")
    if tuple(manifest.get("accuracy_views", ())) != VIEWS:
        raise ValueError("The paper protocol requires all eight accuracy view counts")
    models = {model["id"]: model for model in manifest["models"]}
    expected = {model_id(c, r) for c in CAPACITIES for r in DEPTHS} | BASELINES.keys()
    if set(models) != expected or len(models) != len(manifest["models"]):
        raise ValueError("Exactly sixteen C/R configurations and nine distinct baselines are required")
    for capacity in CAPACITIES:
        for depth in DEPTHS:
            spec = models[model_id(capacity, depth)]
            if (spec.get("capacity"), spec.get("depth")) != (capacity, depth):
                raise ValueError("Model identity disagrees with its capacity/depth")
    paths = {
        name: _run_path(path.parent, manifest["paths"][name]) for name in ("accuracy", "profile", "flops", "capacity")
    }
    expected_samples = _expected_samples(path.parent, manifest)
    accuracy, means = _load_accuracy(paths["accuracy"], manifest, models, expected_samples)
    capacity_record = _read(paths["capacity"])
    if capacity_record.get("run_id", manifest["run_id"]) != manifest["run_id"]:
        raise ValueError("Capacity boundaries belong to a different run")
    if manifest.get("manifest_sha256") and capacity_record.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Capacity boundaries use a different run definition")
    capacity = capacity_record["models"]
    if set(capacity) != set(models):
        raise ValueError("All model capacity boundaries are required")
    profiles = _load_profiles(paths["profile"], manifest, models, capacity)
    flops = _load_flops(paths["flops"], manifest, models)
    return PaperData(manifest, models, accuracy, means, profiles, capacity, flops)


def _tier_id(tier):
    return model_id(*TIERS[tier][:2])


def _style(name):
    if name in BASELINES:
        label, color, marker = BASELINES[name]
        return label, color, marker, True
    for tier, (capacity, depth, color, marker) in TIERS.items():
        if name == model_id(capacity, depth):
            return tier, color, marker, False
    raise ValueError(name)


def _handle(label, color, marker, baseline=False, line=True):
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        marker=marker,
        markersize=3.5,
        linestyle=BASELINE_DASH if baseline and line else "-" if line else "None",
        linewidth=1,
        markerfacecolor="white" if baseline else color,
        markeredgecolor=color if baseline else INK,
        markeredgewidth=0.65,
    )


def _canvas(index, panels=6):
    width, height = (6.875 if index < 5 else 3.28125), HEIGHTS[index]
    fig, axes = plt.subplots(
        2 if panels == 6 else 1, 3 if panels == 6 else panels, figsize=(width, height), squeeze=False
    )
    axes = list(axes.flat)
    if panels == 6:
        header = 1.10 if index in (1, 3) else 0.50
        left, right, gap_x, bottom, gap_y = 0.47, 0.11, 0.43, 0.39, 0.43
        panel_width = (width - left - right - 2 * gap_x) / 3
        panel_height = (height - header - bottom - gap_y) / 2
        for i, ax in enumerate(axes):
            row, col = divmod(i, 3)
            ax.set_position(
                [
                    (left + col * (panel_width + gap_x)) / width,
                    (bottom + (1 - row) * (panel_height + gap_y)) / height,
                    panel_width / width,
                    panel_height / height,
                ]
            )
    elif panels == 2:
        left, right, gap, bottom, header = 0.48, 0.13, 0.60, 0.43, 1.06
        panel_width = (width - left - right - gap) / 2
        for i, ax in enumerate(axes):
            ax.set_position(
                [
                    (left + i * (panel_width + gap)) / width,
                    bottom / height,
                    panel_width / width,
                    (height - bottom - header) / height,
                ]
            )
    else:
        left, right, bottom = (0.68 if index == 8 else 0.48), 0.09, 0.44
        axes[0].set_position([left / width, bottom / height, (width - left - right) / width, 2.15 / height])
    for ax in axes:
        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.6)
        ax.spines[["left", "bottom"]].set_color("#666666")
        ax.grid(axis="y", color="#dddddd", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8 if index < 5 else 7.5, length=2, width=0.5, pad=2.5, color="#666666")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.label.set_fontsize(9 if index < 5 else 8.5)
        ax.yaxis.label.set_fontsize(9 if index < 5 else 8.5)
        ax.xaxis.labelpad = 4 if index < 5 else 5
        ax.yaxis.labelpad = 5 if index < 5 else 4
        ax.margins(y=0.12)
    return fig, axes


def _legend_row(fig, handles, top_inches, left=0.08, font_size=8.5):
    width, height = fig.get_size_inches()
    small = width < 4
    for handle in handles:
        handle.set_linewidth(1.0 if small else 1.1)
        handle.set_markersize(3.2 if small else 3.3)
        handle.set_markeredgewidth(0.6)
    spacings = (
        ((0.85, 1.1), (0.4, 1.0), (0.18, 0.8)) if small else ((1.4, 1.6), (0.75, 1.35), (0.45, 1.25), (0.25, 1.1))
    )
    for spacing, handle_length in spacings:
        legend = fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(left / width, 1 - top_inches / height),
            ncol=len(handles),
            frameon=False,
            fontsize=font_size,
            handlelength=handle_length,
            handletextpad=0.3 if small else 0.35,
            columnspacing=spacing,
            borderaxespad=0,
            borderpad=0,
        )
        fig.canvas.draw()
        if legend.get_window_extent(fig.canvas.get_renderer()).x1 <= fig.bbox.width - 0.035 * fig.dpi:
            return legend
        legend.remove()
    raise ValueError("Paper legend does not fit the physical canvas")


def _legend_group(fig, label, legend, small=False):
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    text = fig.text(
        (0.09 if small else 0.105) / fig.get_figwidth(),
        (box.y0 + box.y1) / 2 / fig.bbox.height,
        label,
        fontsize=7.5 if small else 8,
        va="center",
        weight="semibold",
        color="#333333" if label == "LoopViM" else "#666666",
    )
    text.set_gid("legend-group:" + label)


def _legend_frame(fig, small=False):
    width, height = fig.get_size_inches()
    left, top, bottom = (0.025, 0.035, 0.29) if small else (0.035, 0.025, 0.335)
    frame = Rectangle(
        (left / width, 1 - bottom / height),
        (width - 2 * left) / width,
        (bottom - top) / height,
        transform=fig.transFigure,
        fill=False,
        edgecolor="#b9b0a7",
        linewidth=0.6 if small else 0.65,
    )
    frame.set_gid("loopvim-legend-frame")
    fig.add_artist(frame)


def _legends(fig, index, kind="tiers"):
    small = index >= 5
    if kind == "capacities":
        handles = [_handle(f"C{c}" if small else f"LoopViM C{c}", color, None) for c, color in CAPACITY_COLORS.items()]
        if index in (0, 5):
            if small:
                own = _legend_row(fig, handles, 0.09, 0.68, 7.2)
                own.set_gid("loopvim-legend")
                baseline = _legend_row(
                    fig, [_handle("DVLT R8/R16", BASELINES["dvlt_r16"][1], None, True)], 0.35, 0.68, 7.2
                )
                _legend_group(fig, "LoopViM", own, small=True)
                _legend_group(fig, "Baseline", baseline, small=True)
                _legend_frame(fig, small=True)
            else:
                handles.append(_handle("DVLT R8/R16", BASELINES["dvlt_r16"][1], None, True))
                _legend_row(fig, handles, 0.035)
        else:
            handles.append(_handle("R: 8 → 16 → 24 → 32", INK, None, line=False))
            _legend_row(fig, handles, 0.035)
        return
    own = [
        _handle(tier if small else f"{tier} C{c}/R{r}", color, marker) for tier, (c, r, color, marker) in TIERS.items()
    ]
    own_legend = _legend_row(fig, own, 0.085 if small else 0.08, 0.68 if small else 0.76, 7.2 if small else 8.5)
    own_legend.set_gid("loopvim-legend")
    _legend_group(fig, "LoopViM", own_legend, small)
    _legend_frame(fig, small)
    if index == 8:
        return
    baseline = [_handle(*_style(name)[:3], baseline=True, line=index in (1, 4)) for name in BASELINES]
    if small:
        text = fig.text(
            0.09 / fig.get_figwidth(),
            1 - 0.37 / fig.get_figheight(),
            "Baselines",
            fontsize=7.5,
            va="top",
            weight="semibold",
            color="#666666",
        )
        text.set_gid("legend-group:Baselines")
        _legend_row(fig, baseline[:4], 0.57, 0.08, 7.2)
        _legend_row(fig, baseline[4:], 0.76, 0.08, 7.2)
    else:
        baseline_legend = _legend_row(fig, baseline[:4], 0.42, 0.82)
        _legend_group(fig, "Baselines", baseline_legend)
        _legend_row(fig, baseline[4:], 0.64, 0.82)


def _point_style(name, line=False):
    _, color, marker, baseline = _style(name)
    return dict(
        color=color,
        marker=marker,
        markersize=3.6,
        markeredgewidth=0.65,
        markerfacecolor="white" if baseline else color,
        markeredgecolor=color if baseline else INK,
        linewidth=1.1,
        linestyle=BASELINE_DASH if baseline and line else "-" if line else "None",
        zorder=2 if baseline else 3,
    )


def _metric_title(ax, metric):
    ax.set_title(METRICS[metric][0], fontsize=9, fontweight="semibold", loc="left", pad=5)


def _capacity_depth_figure(data, single=False):
    index = 5 if single else 0
    fig, axes = _canvas(index, 1 if single else 6)
    rows = []
    for ax, metric in zip(axes, (None,) if single else METRICS, strict=False):
        for capacity in (*CAPACITIES, None):
            depths = (8, 16) if capacity is None else DEPTHS
            values = []
            for depth in depths:
                name = f"dvlt_r{depth}" if capacity is None else model_id(capacity, depth)
                means = data.means[name]
                value = task_score(means) if single else means[metric] * METRICS[metric][1]
                values.append(value)
                if single:
                    rows.append(
                        dict(model_id=name, memory_capacity=capacity, recurrent_depth=depth, task_score=value, **means)
                    )
                else:
                    rows.append(
                        dict(
                            memory_capacity=capacity,
                            recurrent_depth=depth,
                            metric=metric,
                            mean_raw=means[metric],
                            mean_display=value,
                        )
                    )
            color = BASELINES["dvlt_r16"][1] if capacity is None else CAPACITY_COLORS[capacity]
            ax.plot(
                depths,
                values,
                color=color,
                linewidth=1.1,
                linestyle=BASELINE_DASH if capacity is None else "-",
                gid=f"capacity:{capacity}",
            )
            for depth, value in zip(depths, values, strict=True):
                ax.plot(
                    [depth],
                    [value],
                    color=color,
                    marker="o",
                    linestyle="None",
                    markersize=3.6,
                    markerfacecolor="white" if capacity is None else color,
                    markeredgecolor=color if capacity is None else INK,
                    markeredgewidth=0.65 if single else 0.55,
                    gid=f"capacity:{capacity}:depth:{depth}",
                )
        ax.set_xticks(DEPTHS)
        ax.set_xlabel("Depth R")
        ax.set_xlim(6.8, 33.2)
        if single:
            ax.set_ylabel("Mean task score ↑")
        else:
            _metric_title(ax, metric)
    _legends(fig, index, "capacities")
    return fig, rows


def _benchmark_figure(data, *, dataset="Average"):
    fig, axes = _canvas(1)
    rows = []
    names = list(BASELINES) + [_tier_id(tier) for tier in TIERS]
    for ax, metric in zip(axes, METRICS, strict=False):
        for name in names:
            values = []
            tier = next((t for t in TIERS if _tier_id(t) == name), "")
            for view in VIEWS:
                raw = data.accuracy[name, view, dataset][metric]
                display = raw * METRICS[metric][1]
                values.append(display)
                spec = data.models[name]
                rows.append(
                    dict(
                        model=name,
                        tier=tier,
                        memory_capacity=spec.get("capacity"),
                        recurrent_depth=spec.get("depth"),
                        views=view,
                        dataset=dataset,
                        metric=metric,
                        value=raw,
                        displayed_value=display,
                    )
                )
            (line,) = ax.plot(VIEWS, values, **_point_style(name, line=True), gid=name)
            line.set_markevery([0, 2, 5, 7] if name in BASELINES else [0, 2, 4, 6, 7])
            line.set_markersize(3.2)
            line.set_markeredgewidth(0.55)
            line.set_linewidth(1.15)
        ax.set_xscale("log", base=2)
        # Every measured view stays on the curve; omit only the crowded 24-view label.
        ticks = [v for v in VIEWS if v != 24]
        ax.set_xticks(ticks, labels=[str(v) for v in ticks])
        ax.tick_params(axis="x", labelsize=8, labelrotation=0, labelbottom=ax in axes[3:])
        _metric_title(ax, metric)
    fig.text(0.526, 0.045 / fig.get_figheight(), "Number of input views", ha="center", fontsize=9)
    _legends(fig, 1)
    return fig, rows


def _numeric_log_ticks(ax, values):
    low, high = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([value for value in values if low <= value <= high]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(NullLocator())


def _preferred_direction(ax, higher_is_better, reference_points):
    """Place a qualitative axis-direction cue in free space near the method sweep."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    points = ax.transAxes.inverted().transform(ax.transData.transform(reference_points))
    preferred = np.median(points, axis=0) + (0.025, -0.18 if higher_is_better else 0.18)
    unit = ax.figure.dpi / 72
    dx, dy = 12 * unit / ax.bbox.width, 12 * unit / ax.bbox.height
    sign = 1 if higher_is_better else -1
    arrow = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(0, 0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="#696962", lw=0.85, mutation_scale=9, shrinkA=0, shrinkB=0),
        annotation_clip=False,
        gid="preferred-direction-arrow",
    )
    label = ax.text(
        0,
        0,
        "Better",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.5,
        color="#696962",
        gid="preferred-direction",
    )

    def position(x, y):
        arrow.xy = (x - dx / 2, y + sign * dy / 2)
        arrow.set_position((x + dx / 2, y - sign * dy / 2))
        label.set_position((x + dx / 2 + 3 * unit / ax.bbox.width, y))

    candidates = [tuple(preferred)] + [(x, y) for x in np.linspace(0.10, 0.78, 18) for y in np.linspace(0.12, 0.88, 20)]
    candidates.sort(key=lambda point: np.sum((np.asarray(point) - preferred) ** 2))
    best, fewest = candidates[0], math.inf
    for candidate in candidates:
        position(*candidate)
        boxes = [label.get_window_extent(renderer).padded(2 * unit), arrow.get_window_extent(renderer).padded(2 * unit)]
        if any(not ax.bbox.contains(*corner) for box in boxes for corner in box.get_points()):
            continue
        collisions = 0
        for line in ax.lines:
            path = line.get_path().transformed(line.get_transform())
            radius = line.get_markersize() * unit / 2
            for box in boxes:
                collisions += any(box.padded(radius).contains(*point) for point in path.vertices)
                if line.get_linestyle() != "None":
                    collisions += path.intersects_bbox(box, filled=False)
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                collisions += sum(
                    path.transformed(collection.get_transform()).intersects_bbox(box, filled=False)
                    for path in collection.get_paths()
                    for box in boxes
                )
                continue
            points = collection.get_offset_transform().transform(collection.get_offsets())
            radius = math.sqrt(max(collection.get_sizes(), default=0)) * unit / 2
            collisions += sum(any(box.padded(radius).contains(*point) for point in points) for box in boxes)
        if ax.get_legend() is not None:
            collisions += sum(box.overlaps(ax.get_legend().get_window_extent(renderer)) for box in boxes)
        if collisions < fewest:
            best, fewest = candidate, collisions
        if not collisions:
            break
    position(*best)


def _preset_sweep(ax, costs, values):
    """Interpolate preset colors along straight segments on the logarithmic cost axis."""
    colors = np.asarray([to_rgb(spec[2]) for spec in TIERS.values()])
    fractions = np.linspace(0, 1, 65)
    midpoints = (fractions[:-1] + fractions[1:]) / 2
    segments, shades = [], []
    for i in range(len(TIERS) - 1):
        x = np.geomspace(costs[i], costs[i + 1], len(fractions))
        y = np.linspace(values[i], values[i + 1], len(fractions))
        points = np.column_stack((x, y))
        segments.extend(np.stack((points[:-1], points[1:]), axis=1))
        shades.extend(colors[i] + midpoints[:, None] * (colors[i + 1] - colors[i]))
    ax.add_collection(
        LineCollection(segments, colors=shades, linewidths=0.8, capstyle="round", zorder=1, gid="preset-sweep")
    )


def _comparison_cost(data, name, at_1000_views):
    return data.flops[name, 1000]["flops"] / 1e15 if at_1000_views else data.cost(name)


def _cost_figure(data, all_grid=False, *, at_1000_views=None):
    if at_1000_views is None:
        at_1000_views = all_grid
    index = 2 if all_grid else 3
    fig, axes = _canvas(index)
    rows = []
    for ax, metric in zip(axes, METRICS, strict=False):
        reference_points = []
        if all_grid:
            for capacity, color in CAPACITY_COLORS.items():
                x, y = [], []
                for depth in DEPTHS:
                    name = model_id(capacity, depth)
                    cost = _comparison_cost(data, name, at_1000_views)
                    raw = data.means[name][metric]
                    display = raw * METRICS[metric][1]
                    ax.plot(
                        [cost],
                        [display],
                        color=color,
                        marker="o",
                        linestyle="None",
                        markersize=4,
                        markeredgecolor=INK,
                        markeredgewidth=0.6,
                    )
                    x.append(cost)
                    y.append(display)
                    reference_points.append((cost, display))
                    rows.append(
                        dict(
                            profile_model=name,
                            memory_capacity=capacity,
                            recurrent_depth=depth,
                            metric=metric,
                            accuracy_raw=raw,
                            accuracy_display=display,
                            cost_key="pflops_1000" if at_1000_views else "mean_tflops_2_100views",
                            cost_value=cost,
                            cost_unit="PFLOPs" if at_1000_views else "TFLOPs",
                            cost_views="1000" if at_1000_views else "|".join(map(str, VIEWS)),
                            accuracy_views="|".join(map(str, VIEWS)),
                            accuracy_view_weight=0.125,
                        )
                    )
                if any(right <= left for left, right in zip(x, x[1:], strict=False)):
                    raise ValueError("Compute must increase with recurrent depth for left-to-right depth labels")
                ax.plot(x, y, color=color, linewidth=1)
        else:
            names = [_tier_id(t) for t in TIERS]
            _preset_sweep(
                ax,
                [_comparison_cost(data, name, at_1000_views) for name in names],
                [data.means[name][metric] * METRICS[metric][1] for name in names],
            )
            for name in list(BASELINES) + names:
                cost, raw = _comparison_cost(data, name, at_1000_views), data.means[name][metric]
                display = raw * METRICS[metric][1]
                ax.plot([cost], [display], **_point_style(name), gid=name)
                if name in names:
                    reference_points.append((cost, display))
                spec = data.models[name]
                rows.append(
                    dict(
                        profile_model=name,
                        memory_capacity=spec.get("capacity"),
                        recurrent_depth=spec.get("depth"),
                        cost_key="pflops_1000" if at_1000_views else "mean_tflops_2_100views",
                        cost_views="1000" if at_1000_views else "|".join(map(str, VIEWS)),
                        cost_value=cost,
                        metric=metric,
                        accuracy_raw=raw,
                        accuracy_display=display,
                        tier=next((t for t in TIERS if _tier_id(t) == name), ""),
                        view_weight=0.125,
                    )
                )
                if at_1000_views:
                    rows[-1].update(
                        cost_unit="PFLOPs", accuracy_views="|".join(map(str, VIEWS)), accuracy_view_weight=0.125
                    )
        ax.set_xscale("log")
        ticks = (
            (2, 3, 5, 10, 20, 30, 50)
            if all_grid and at_1000_views
            else (10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000)
        )
        if at_1000_views and not all_grid:
            ticks = (3, 5, 10, 20, 50, 100, 200)
        _numeric_log_ticks(ax, ticks)
        ax.set_xlabel("PFLOPs" if at_1000_views else "Mean TFLOPs", fontsize=8)
        _metric_title(ax, metric)
        _preferred_direction(
            ax, higher_is_better="inlier" in metric or metric == "pose_auc_5", reference_points=reference_points
        )
    _legends(fig, index, "capacities" if all_grid else "tiers")
    return fig, rows


def _boundary_display(points, first, metric):
    successes = sorted((v, r[metric]) for v, r in points.items() if v < first and r["status"] == "ok")
    if not successes:
        return None
    x, y = successes[-1]
    if len(successes) < 2:
        return y
    previous_x, previous_y = successes[-2]
    return max(y, y + (first - x) * (y - previous_y) / (x - previous_x))


def _profile_figure(data):
    fig, axes = _canvas(4, 2)
    names = list(BASELINES) + [_tier_id(t) for t in TIERS]
    rows = []
    for name in names:
        points = data.profile[name]
        boundary = data.capacity[name]
        for views, record in sorted(points.items()):
            if not 100 <= views <= 1000:
                continue
            rows.append(
                dict(
                    kind="measurement",
                    model=name,
                    views=views,
                    status=record["status"],
                    runtime_s=record.get("runtime_s") if record["status"] == "ok" else None,
                    runtime_std_s=record.get("runtime_std_s") if record["status"] == "ok" else None,
                    peak_allocated_gib=record.get("peak_allocated_gib") if record["status"] == "ok" else None,
                    last_success_views=boundary["last_success_views"],
                    first_failure_views=boundary.get("first_failure_views"),
                    right_censored=boundary["right_censored"],
                    display_runtime_s=None,
                    display_memory_gib=None,
                )
            )
        first = boundary.get("first_failure_views")
        marker_values = {}
        for ax, metric, label in zip(
            axes,
            ("peak_allocated_gib", "runtime_s"),
            ("Peak allocated memory (GiB)", "Inference time (s)"),
            strict=False,
        ):
            selected = sorted(v for v in points if 100 <= v <= 1000)
            values = [points[v][metric] if points[v]["status"] == "ok" else np.nan for v in selected]
            (line,) = ax.plot(selected, values, **_point_style(name, line=True), gid=f"{metric}:{name}")
            if metric == "peak_allocated_gib" and name in (_tier_id("high"), _tier_id("xhigh")):
                # Alternate symbols keep coincident C64 curves visible without moving measurements.
                offset = 0 if name == _tier_id("high") else 1
                line.set_markevery(list(range(offset, len(selected), 2)))
            if first is not None and 100 <= first <= 1000:
                value = _boundary_display(points, first, metric)
                marker_values[metric] = value
                ax.plot(
                    [first],
                    [value],
                    color=_style(name)[1],
                    marker="x",
                    linestyle="None",
                    markersize=5,
                    gid=f"capacity_display:{metric}:{name}",
                )
            ax.set_xlabel("Input views")
            ax.set_ylabel(label)
            ax.set_xlim(90, 1030)
            ax.set_xticks([100, 200, 500, 750, 1000])
        if marker_values:
            rows.append(
                dict(
                    kind="failure_marker_display_only",
                    model=name,
                    views=first,
                    status=boundary["failure_type"],
                    runtime_s=None,
                    runtime_std_s=None,
                    peak_allocated_gib=None,
                    last_success_views=boundary["last_success_views"],
                    first_failure_views=first,
                    right_censored=False,
                    display_runtime_s=marker_values["runtime_s"],
                    display_memory_gib=marker_values["peak_allocated_gib"],
                )
            )
    # Setting limits disables autoscaling; wait until every model has contributed.
    for ax in axes:
        ax.set_ylim(bottom=0)
    _legends(fig, 4)
    return fig, rows


def _task_cost_figure(data, with_parameters=False, *, at_1000_views=False):
    index = 6 if with_parameters else 7
    fig, (ax,) = _canvas(index, 1)
    rows = []
    names = [_tier_id(t) for t in TIERS]
    _preset_sweep(
        ax,
        [_comparison_cost(data, name, at_1000_views) for name in names],
        [task_score(data.means[name]) for name in names],
    )
    for name in list(BASELINES) + names:
        cost = _comparison_cost(data, name, at_1000_views)
        score, spec = task_score(data.means[name]), data.models[name]
        row = dict(
            profile_model=name,
            memory_capacity=spec.get("capacity"),
            recurrent_depth=spec.get("depth"),
            tier=next((t for t in TIERS if _tier_id(t) == name), ""),
            cost=cost,
            task_score=score,
            **data.means[name],
        )
        if at_1000_views:
            row.update(
                cost_key="pflops_1000",
                cost_unit="PFLOPs",
                cost_views="1000",
                accuracy_views="|".join(map(str, VIEWS)),
                accuracy_view_weight=0.125,
            )
        if with_parameters:
            parameters = data.parameters(name)
            area = parameter_area(parameters)
            ax.scatter(
                [cost],
                [score],
                s=[area],
                facecolor=_style(name)[1],
                edgecolor=_style(name)[1],
                alpha=0.2,
                linewidth=0.6,
                zorder=1,
                gid=f"parameter-size:{name}",
            )
            row.update(parameter_count=parameters, parameters_m=parameters / 1e6, bubble_s_pt2=area)
        ax.plot([cost], [score], **_point_style(name), gid=name)
        rows.append(row)
    ax.set_xscale("log")
    _numeric_log_ticks(ax, (5, 10, 50, 200) if at_1000_views else (40, 100, 400))
    ax.set_xlabel("PFLOPs" if at_1000_views else "Mean TFLOPs")
    ax.set_ylabel("Mean task score ↑")
    if with_parameters:
        references = (100_000_000, 500_000_000, 1_000_000_000)
        handles = [
            Line2D(
                [],
                [],
                linestyle="None",
                marker="o",
                markersize=math.sqrt(parameter_area(n)),
                markerfacecolor="#f0f0f0",
                markeredgecolor="#888888",
                markeredgewidth=0.6,
                label=f"{n / 1e6:g}",
            )
            for n in references
        ]
        ax.legend(
            handles=handles,
            title="Parameters (M)",
            loc="upper right",
            ncol=3,
            frameon=False,
            fontsize=7,
            title_fontsize=7,
            handlelength=1.6,
            handletextpad=0.25,
            columnspacing=0.4,
        )
    _preferred_direction(
        ax,
        higher_is_better=True,
        reference_points=[
            (_comparison_cost(data, name, at_1000_views), task_score(data.means[name])) for name in names
        ],
    )
    _legends(fig, index)
    return fig, rows


def _speedup_figure(data):
    fig, (ax,) = _canvas(8, 1)
    rows = []
    baseline = data.profile["dvlt_r16"]
    for tier in TIERS:
        name = _tier_id(tier)
        points = data.profile[name]
        views = sorted(v for v in points.keys() | baseline.keys() if 100 <= v <= 1000)
        values = []
        for view in views:
            own, ref = points.get(view), baseline.get(view)
            success = own and ref and own["status"] == ref["status"] == "ok"
            value = ref["runtime_s"] / own["runtime_s"] if success else None
            values.append(value if success else np.nan)
            rows.append(
                dict(
                    tier=tier,
                    memory_capacity=TIERS[tier][0],
                    recurrent_depth=TIERS[tier][1],
                    views=view,
                    baseline="dvlt_r16",
                    model_status=own["status"] if own else "not_measured",
                    baseline_status=ref["status"] if ref else "not_measured",
                    model_runtime_s=own["runtime_s"] if own and own["status"] == "ok" else None,
                    baseline_runtime_s=ref["runtime_s"] if ref and ref["status"] == "ok" else None,
                    speedup=value,
                )
            )
        ax.plot(views, values, **_point_style(name, line=True), gid=f"speedup:{tier}")
    ax.axhline(1, color=BASELINES["dvlt_r16"][1], linestyle="--", linewidth=0.8, gid="equal_runtime")
    ax.set_xlim(90, 1030)
    ax.set_xticks([100, 200, 500, 750, 1000])
    ax.set_xlabel("Input views")
    ax.set_ylabel("Speedup over DVLT R16 ↑")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    _legends(fig, 8)
    return fig, rows


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot publish a figure without source rows")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _verify_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for legend in fig.legends:
        legend_box = legend.get_window_extent(renderer)
        for ax in fig.axes:
            for title in (ax.title, ax._left_title, ax._right_title):
                if title.get_visible() and title.get_text() and legend_box.overlaps(title.get_window_extent(renderer)):
                    raise ValueError("Paper legend overlaps a subplot title")
    artists = [*fig.legends, *fig.texts]
    for legend in fig.legends:
        box = legend.get_window_extent(renderer)
        for text in fig.texts:
            if (text.get_gid() or "").startswith("legend-group:") and box.overlaps(text.get_window_extent(renderer)):
                raise ValueError("Paper legend overlaps its group label")
    for frame in fig.artists:
        if frame.get_gid() != "loopvim-legend-frame":
            continue
        box = frame.get_window_extent(renderer)
        contents = [
            *[legend for legend in fig.legends if legend.get_gid() == "loopvim-legend"],
            *[text for text in fig.texts if text.get_gid() == "legend-group:LoopViM"],
        ]
        for artist in contents:
            inner = artist.get_window_extent(renderer)
            if not (box.x0 < inner.x0 < inner.x1 < box.x1 and box.y0 < inner.y0 < inner.y1 < box.y1):
                raise ValueError("LoopViM legend content escapes its frame")
        if any(
            box.overlaps(legend.get_window_extent(renderer))
            for legend in fig.legends
            if legend.get_gid() != "loopvim-legend"
        ):
            raise ValueError("LoopViM legend frame overlaps baseline legends")
    for ax in fig.axes:
        artists.extend([ax.xaxis.label, ax.yaxis.label, ax._left_title, *ax.texts])
        if ax.get_legend() is not None:
            artists.append(ax.get_legend())
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            labels = [tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high]
            artists.extend(labels)
            boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible() and label.get_text()]
            if any(left.overlaps(right) for left, right in zip(boxes, boxes[1:], strict=False)):
                raise ValueError("Paper tick labels overlap")
    for artist in artists:
        if not artist.get_visible() or (hasattr(artist, "get_text") and not artist.get_text()):
            continue
        box = artist.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            raise ValueError("Paper labels or legends extend outside the canvas")


PAPER_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def render_paper_figures(run_manifest_path, output_dir):
    """Validate a run and atomically publish eleven PNG/PDF/CSV triplets."""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Use a new figure directory; existing outputs are never overwritten")
    data = load_paper_data(run_manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    renderers = (
        lambda: _capacity_depth_figure(data),
        lambda: _benchmark_figure(data),
        lambda: _cost_figure(data, all_grid=True),
        lambda: _cost_figure(data),
        lambda: _profile_figure(data),
        lambda: _cost_figure(data, at_1000_views=True),
        lambda: _capacity_depth_figure(data, single=True),
        lambda: _task_cost_figure(data, with_parameters=True),
        lambda: _task_cost_figure(data),
        lambda: _speedup_figure(data),
        lambda: _task_cost_figure(data, at_1000_views=True),
    )
    with plt.rc_context(PAPER_RC):
        with tempfile.TemporaryDirectory(prefix=".paper-", dir=output.parent) as temporary:
            staging = Path(temporary) / "figures"
            for index, (stem, render) in enumerate(zip(FULL_STEMS + SINGLE_STEMS, renderers, strict=True)):
                destination = staging / ("full_width" if index < len(FULL_STEMS) else "single_column") / stem
                destination.parent.mkdir(parents=True, exist_ok=True)
                fig, rows = render()
                try:
                    if len(fig.axes) == 6:
                        for ax in fig.axes[:3]:
                            ax.set_xlabel("")
                    _verify_layout(fig)
                    _write_csv(destination.with_suffix(".csv"), rows)
                    for extension in ("png", "pdf"):
                        fig.savefig(
                            destination.with_suffix("." + extension), dpi=300, facecolor="white", bbox_inches=None
                        )
                finally:
                    plt.close(fig)
            staging.rename(output)
    return output
