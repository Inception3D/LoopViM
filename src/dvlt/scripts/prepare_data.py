"""Build CPU training caches from processed WAI and CUT3R datasets."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping


STAGES = ("graph", "inventory", "index", "orientation", "validation")
CONFIG_NAME = "loopvim-final-recipe-stage1"


def build_plan(
    *,
    stage: str = "all",
    workers: int | None = None,
    rebuild_graph: bool = False,
    environ: Mapping[str, str] | None = None,
    root: str | Path | None = None,
) -> dict:
    """Resolve commands and environment without filesystem writes or processes."""
    if stage not in ("all", *STAGES):
        raise ValueError(f"Unknown preparation stage: {stage}")
    if rebuild_graph and stage not in ("all", "graph"):
        raise ValueError("--rebuild-graph requires --stage graph or --stage all")
    env = dict(os.environ if environ is None else environ)
    root = Path.cwd() if root is None else Path(root)
    workers = int(env.get("DVLT_PREP_WORKERS", "8")) if workers is None else workers
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    python = env.get("PYTHON") or sys.executable
    defaults = {
        "DVLT_TRAIN_ASSET_CACHE_ROOT": root / "outputs/cache/train",
        "DVLT_VALIDATION_CACHE_ROOT": root / "outputs/cache/validation",
        "DVLT_SOURCE_ORIENTATION_MANIFEST": root / "outputs/cache/orientation.sqlite3",
        "DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH": root / "outputs/cache/tav2-covisibility.h5",
        "DVLT_TRAIN_PREPROCESS_ROOT": root / "outputs/preprocess",
    }
    resolved = {key: env.get(key) or str(value) for key, value in defaults.items()}
    resolved["CUDA_VISIBLE_DEVICES"] = ""
    resolved["DVLT_SOURCE_ORIENTATION_BUILD_WORKERS"] = str(workers)
    graph_root = str(Path(env.get("WAI_DATA") or "datasets/wai_data") / "tav2_wb")
    graph_mode = "--overwrite" if rebuild_graph else "--reuse-existing"
    graph = [
        python,
        "-m",
        "dvlt.scripts.preprocess.tav2_wb_covisibility_graph_cache",
        "--root",
        graph_root,
        "--output",
        resolved["DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH"],
        "--threshold",
        "0.25",
        graph_mode,
    ]
    inventory = [
        python,
        "-m",
        "dvlt.scripts.prewarm_training_assets",
        "inventory",
        "--config-name",
        CONFIG_NAME,
        "--work-root",
        resolved["DVLT_TRAIN_PREPROCESS_ROOT"],
        "--num-workers",
        str(workers),
        "--checksums",
    ]
    index = [
        python,
        "-m",
        "dvlt.scripts.prewarm_training_assets",
        "finalize",
        "--config-name",
        CONFIG_NAME,
        "--inventory-roots",
        resolved["DVLT_TRAIN_PREPROCESS_ROOT"],
        "--cache-root",
        resolved["DVLT_TRAIN_ASSET_CACHE_ROOT"],
    ]
    verify = [
        python,
        "-m",
        "dvlt.scripts.prewarm_training_assets",
        "verify",
        "--config-name",
        CONFIG_NAME,
        "--cache-root",
        resolved["DVLT_TRAIN_ASSET_CACHE_ROOT"],
        "--checksums",
    ]
    orientation = [python, "-m", "dvlt.scripts.build_train_orientation_manifest", "--config-name", CONFIG_NAME]
    validation = [
        python,
        "-m",
        "dvlt.scripts.prewarm_validation_cache",
        "--config-name",
        CONFIG_NAME,
        "--cache-root",
        resolved["DVLT_VALIDATION_CACHE_ROOT"],
        "--num-workers",
        str(workers),
        "--verify",
    ]
    definitions = {
        "graph": [graph],
        "inventory": [inventory],
        "index": [index, verify],
        "orientation": [orientation],
        "validation": [validation],
    }
    commands = []
    if stage not in ("all", "graph"):
        # Every later stage resolves the graph path into the formal data config.
        # Never let a targeted resume consume an old graph without provenance.
        commands.append({"stage": "graph-identity", "argv": [*graph[:-1], "--verify-existing"]})
    for name in STAGES if stage == "all" else (stage,):
        commands.extend({"stage": name, "argv": command} for command in definitions[name])
    return {
        "stage": stage,
        "workers": workers,
        "config_name": CONFIG_NAME,
        "environment": resolved,
        "commands": commands,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--workers", type=int, help="CPU workers; defaults to DVLT_PREP_WORKERS or 8")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writes or child processes")
    parser.add_argument(
        "--rebuild-graph", action="store_true", help="Explicitly replace the configured graph and receipt"
    )
    args = parser.parse_args(argv)
    try:
        plan = build_plan(stage=args.stage, workers=args.workers, rebuild_graph=args.rebuild_graph)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    env = dict(os.environ)
    env.update(plan["environment"])
    for command in plan["commands"]:
        subprocess.run(command["argv"], check=True, env=env)


if __name__ == "__main__":
    main()
