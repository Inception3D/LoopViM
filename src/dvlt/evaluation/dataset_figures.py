"""Per-dataset accuracy and compute comparisons from the three-benchmark protocol."""

import math
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path

from matplotlib.lines import Line2D

from . import paper


GROUPS = (*paper.DATASETS, "Average3")
VARIANTS = (
    ("tiers", False, "full_width/flops_accuracy/tiers/flops_accuracy_weighted_2_100views"),
    ("tiers", True, "full_width/flops_accuracy/tiers/flops_accuracy_1000views"),
    ("grid", False, "full_width/flops_accuracy/all_cr/flops_accuracy_weighted_2_100views_loopvim_zoom"),
    ("grid", True, "full_width/flops_accuracy/all_cr/flops_accuracy_1000views_loopvim_zoom"),
    ("task", False, "single_column/flops_accuracy/task_score_vs_flops_weighted_2_100views"),
    ("size", False, "single_column/flops_accuracy/task_score_vs_flops_weighted_2_100views_model_size"),
    ("task", True, "single_column/flops_accuracy/task_score_vs_flops_1000views"),
    ("frontier", False, "single_column/flops_accuracy/all_cr/task_score_pareto_weighted_2_100views"),
    ("frontier", True, "single_column/flops_accuracy/all_cr/task_score_pareto_1000views"),
)


def nondominated(costs, values, *, higher_is_better=True):
    """Keep exact ties; dominance requires at least one strict improvement."""
    if len(costs) != len(values) or not costs:
        raise ValueError("Pareto observations must be nonempty and paired")
    if not all(math.isfinite(v) for v in (*costs, *values)) or any(c <= 0 for c in costs):
        raise ValueError("Pareto observations require finite values and positive compute")
    sign = 1 if higher_is_better else -1
    return [
        not any(
            other_cost <= cost
            and sign * other_value >= sign * value
            and (other_cost < cost or sign * other_value > sign * value)
            for other_cost, other_value in zip(costs, values, strict=True)
        )
        for cost, value in zip(costs, values, strict=True)
    ]


def dataset_data(data, group):
    """Select dataset means without changing shared records or compute estimates."""
    if group not in GROUPS:
        raise ValueError(f"Unknown dataset figure group: {group}")
    if set(data.manifest["datasets"]) != set(paper.DATASETS):
        raise ValueError("Dataset figures require ETH3D, ScanNet++ and TartanAirV2-WB")
    if group == "Average3":
        return data
    means = {
        name: {
            metric: math.fsum(data.accuracy[name, view, group][metric] for view in paper.VIEWS) / len(paper.VIEWS)
            for metric in paper.METRICS
        }
        for name in data.models
    }
    return replace(data, means=means)


def _frontier_legend(fig):
    handles = [paper._handle(f"C{c}", color, "o") for c, color in paper.CAPACITY_COLORS.items()]
    own = paper._legend_row(fig, handles, 0.085, 0.68, 7.2)
    own.set_gid("loopvim-legend")
    paper._legend_group(fig, "LoopViM", own, small=True)
    paper._legend_frame(fig, small=True)
    line = Line2D([], [], color="#777777", linewidth=0.8, linestyle=(0, (2, 2)), label="Pareto frontier")
    paper._legend_row(fig, [line], 0.35, 0.68, 7.2)
    fig.text(
        0.09 / fig.get_figwidth(),
        1 - 0.57 / fig.get_figheight(),
        "Baselines",
        va="top",
        fontsize=7.5,
        weight="semibold",
        color="#666666",
        gid="legend-group:Baselines",
    )
    baseline = [paper._handle(*paper._style(m)[:3], baseline=True, line=False) for m in paper.BASELINES]
    paper._legend_row(fig, baseline[:4], 0.77, 0.08, 7.2)
    paper._legend_row(fig, baseline[4:], 0.96, 0.08, 7.2)


def frontier_figure(data, *, at_1000_views=False):
    """Minimize compute and maximize task score over all 25 configurations."""
    fig, (ax,) = paper._canvas(7, 1)
    width, height = fig.get_size_inches()
    position = ax.get_position()
    fig.set_size_inches(width, height + 0.2)
    ax.set_position(
        [position.x0, position.y0 * height / (height + 0.2), position.width, position.height * height / (height + 0.2)]
    )
    names = list(data.models)
    costs = [paper._comparison_cost(data, name, at_1000_views) for name in names]
    scores = [paper.task_score(data.means[name]) for name in names]
    optimal = nondominated(costs, scores)
    frontier = sorted({(x, y) for x, y, keep in zip(costs, scores, optimal, strict=True) if keep})
    ax.plot(
        *zip(*frontier, strict=True),
        color="#777777",
        linewidth=0.8,
        linestyle=(0, (2, 2)),
        zorder=1,
        gid="pareto-frontier",
    )
    rows, reference_points = [], []
    for name, cost, score, keep in zip(names, costs, scores, optimal, strict=True):
        spec = data.models[name]
        if name in paper.BASELINES:
            settings = paper._point_style(name)
        else:
            color = paper.CAPACITY_COLORS[spec["capacity"]]
            settings = dict(
                color=color,
                marker="o",
                markersize=3.6,
                markerfacecolor=color,
                markeredgecolor=paper.INK,
                markeredgewidth=0.65,
                linestyle="None",
                zorder=3,
            )
            reference_points.append((cost, score))
        ax.plot([cost], [score], **settings, gid=name)
        rows.append(
            dict(
                profile_model=name,
                memory_capacity=spec.get("capacity"),
                recurrent_depth=spec.get("depth"),
                cost=cost,
                task_score=score,
                pareto_optimal=keep,
                **data.means[name],
            )
        )
    ax.set_xscale("log")
    paper._numeric_log_ticks(ax, (2, 5, 10, 50, 200) if at_1000_views else (20, 40, 100, 400))
    ax.set_xlabel("PFLOPs" if at_1000_views else "Mean TFLOPs")
    ax.set_ylabel("Mean task score ↑")
    paper._preferred_direction(ax, higher_is_better=True, reference_points=reference_points)
    _frontier_legend(fig)
    return fig, rows


def _build_compute(data, kind, thousand):
    if kind == "frontier":
        return frontier_figure(data, at_1000_views=thousand)
    if kind in ("tiers", "grid"):
        return paper._cost_figure(data, all_grid=kind == "grid", at_1000_views=thousand)
    fig, rows = paper._task_cost_figure(data, with_parameters=kind == "size", at_1000_views=thousand)
    if kind == "size":
        fig.axes[0].get_legend().set_loc("best")
    return fig, rows


def _compute_metadata(rows, thousand):
    """Record the displayed population and its strict Pareto membership."""
    for metric in dict.fromkeys(row.get("metric") for row in rows):
        subset = [row for row in rows if row.get("metric") == metric]
        costs = [row.get("cost_value", row.get("cost")) for row in subset]
        values = [row.get("accuracy_display", row.get("task_score")) for row in subset]
        higher = metric is None or "inlier" in metric or metric == "pose_auc_5"
        for row, keep in zip(subset, nondominated(costs, values, higher_is_better=higher), strict=True):
            row.update(
                cost_key="pflops_1000" if thousand else "mean_tflops_2_100views",
                cost_unit="PFLOPs" if thousand else "TFLOPs",
                cost_views="1000" if thousand else "|".join(map(str, paper.VIEWS)),
                compute_input="native_square",
                pareto_optimal=keep,
                pareto_scope="displayed_configurations",
            )


def _save(destination, fig, rows, group):
    try:
        sources = paper.DATASETS if group == "Average3" else (group,)
        for row in rows:
            row.update(dataset=group, source_datasets="|".join(sources), dataset_weight=1 / len(sources))
            if "views" not in row:
                row.update(accuracy_views="|".join(map(str, paper.VIEWS)), accuracy_view_weight=1 / len(paper.VIEWS))
        if len(fig.axes) == 6:
            for ax in fig.axes[:3]:
                ax.set_xlabel("")
        paper._verify_layout(fig)
        destination.parent.mkdir(parents=True, exist_ok=True)
        paper._write_csv(destination.with_suffix(".csv"), rows)
        for extension in ("png", "pdf"):
            fig.savefig(destination.with_suffix("." + extension), dpi=300, facecolor="white", bbox_inches=None)
    finally:
        paper.plt.close(fig)


def render_dataset_figures(run_manifest_path, output_dir):
    """Atomically publish 12 triplets for each benchmark and their equal-weight mean."""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Use a new figure directory; existing outputs are never overwritten")
    data = paper.load_paper_data(run_manifest_path)
    groups = {group: dataset_data(data, group) for group in GROUPS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with paper.plt.rc_context(paper.PAPER_RC):
        with tempfile.TemporaryDirectory(prefix=".dataset-figures-", dir=output.parent) as temporary:
            staging = Path(temporary) / "figures"
            for group, scoped in groups.items():
                builders = (
                    (
                        "full_width/benchmark/benchmark_6metrics",
                        partial(paper._benchmark_figure, scoped, dataset="Average" if group == "Average3" else group),
                    ),
                    ("full_width/capacity_depth/capacity_depth_mean", partial(paper._capacity_depth_figure, scoped)),
                    (
                        "single_column/capacity_depth/task_score_vs_depth",
                        partial(paper._capacity_depth_figure, scoped, single=True),
                    ),
                )
                for stem, build in builders:
                    fig, rows = build()
                    _save(staging / group / stem, fig, rows, group)
                for kind, thousand, stem in VARIANTS:
                    fig, rows = _build_compute(scoped, kind, thousand)
                    try:
                        _compute_metadata(rows, thousand)
                        _save(staging / group / stem, fig, rows, group)
                    finally:
                        paper.plt.close(fig)
            if output.exists():
                raise FileExistsError("Figure output appeared during rendering")
            staging.rename(output)
    return output
