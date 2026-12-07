"""Explicit per-dataset preprocessing stages; dry-run never loads GPU libraries."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

DATASETS = tuple(
    "ase blendedmvs dl3dv dynamicreplica megadepth mpsd mvs_synth paralleldomain4d sailvos3d scannetppv2 spring tav2_wb unrealstereo4k".split()
)
MOGE_DATASETS = {"blendedmvs", "dl3dv", "megadepth", "mpsd", "spring", "tav2_wb"}
COVISIBILITY_CONFIGS = {
    "ase": "covisibility_gt_depth_224x224.yaml",
    "blendedmvs": "covisibility_gt_depth_mvs.yaml",
    "dl3dv": "covisibility_pred_depth_mvsa.yaml",
    "megadepth": "covisibility_gt_depth_224x224.yaml",
    "mpsd": "covisibility_gt_depth_mvs_126x224.yaml",
}
STAGES = {
    "convert": DATASETS,
    "undistort": ("dl3dv", "scannetppv2"),
    "moge": MOGE_DATASETS,
    "mvsanywhere": ("dl3dv",),
    "render": ("scannetppv2",),
    "covisibility": DATASETS,
    "confidence": ("dl3dv",),
}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, choices=DATASETS)
    cli.add_argument("--stage", required=True, choices=STAGES)
    cli.add_argument("--raw-root", type=Path)
    cli.add_argument("--output-root", type=Path, required=True)
    cli.add_argument("--metadata-root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--scene", action="append", default=[])
    cli.add_argument("--selection-file", type=Path, help="Fixed text or JSON-array scene IDs")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--overwrite", action="store_true")
    cli.add_argument("--moge-model", default="Ruicheng/moge-2-vitl-normal")
    cli.add_argument("--mvsanywhere-root", type=Path)
    cli.add_argument("--mvsanywhere-checkpoint", type=Path)
    return cli


def stage_command(args):
    from omegaconf import OmegaConf

    if args.dataset not in STAGES[args.stage]:
        raise ValueError(f"{args.stage} is not part of the {args.dataset} preparation pipeline")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.selection_file and args.scene:
        raise ValueError("Choose either --scene or --selection-file")
    for name in args.scene:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid scene name: {name}")
    output = args.output_root.resolve()
    if args.stage == "convert":
        if args.raw_root is None:
            raise ValueError("Conversion requires --raw-root")
        raw = args.raw_root.resolve()
        if raw == output or raw in output.parents or output in raw.parents:
            raise ValueError("Raw and output roots must be separate, non-nested directories")
        if args.dataset == "ase":
            command = [
                sys.executable,
                "-m",
                "wai_processing.public_ase",
                "--raw-root",
                str(raw),
                "--output-root",
                str(output),
                "--workers",
                str(args.workers),
            ]
            for scene in args.scene:
                command += ["--scene", scene]
            if args.selection_file:
                command += ["--selection-file", str(args.selection_file.resolve())]
            if args.overwrite:
                command += ["--overwrite"]
            return command
        module = f"conversion.{args.dataset}"
        config = f"conversion/{args.dataset}.yaml"
    else:
        module, config = {
            "undistort": (
                "undistort",
                f"undistortion/{'scannetppv2' if args.dataset == 'scannetppv2' else 'default'}.yaml",
            ),
            "moge": ("run_moge", "moge/default.yaml"),
            "mvsanywhere": ("run_mvsanywhere", "mvs_anywhere/default.yaml"),
            "render": ("run_rendering", "rendering.yaml"),
            "covisibility": (
                "covisibility",
                "covisibility/" + COVISIBILITY_CONFIGS.get(args.dataset, "covisibility_gt_depth.yaml"),
            ),
            "confidence": (
                "depth_consistency_confidence",
                "depth_consistency_confidence/depth_consistency_confidence_mvsa.yaml",
            ),
        }[args.stage]
    config_path = Path(__file__).parent / "configs" / config
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    filters = cfg.get("scene_filters", [])
    if args.stage == "convert":
        # The conversion wrapper verifies metadata before accepting a finished scene.
        filters = [item for item in filters if not (isinstance(item, dict) and "process_state_not" in item)]
    if args.overwrite:
        filters = [item for item in filters if not (isinstance(item, dict) and "process_state_not" in item)]
    if args.scene:
        filters += [args.scene]
    values = {
        "root": str(output),
        "overwrite": args.overwrite,
        "scene_filters": filters,
    }
    if args.selection_file:
        values["scene_selection_file"] = str(args.selection_file.resolve())
    if args.stage == "convert":
        values["original_root"] = str(args.raw_root.resolve())
    else:
        values["num_workers"] = args.workers
        values["device"] = args.device
    if args.stage == "moge":
        values["model_path"] = args.moge_model
        values["batch_size"] = 1
    if args.stage == "mvsanywhere":
        if args.mvsanywhere_root is None or args.mvsanywhere_checkpoint is None:
            raise ValueError("MVSAnywhere requires --mvsanywhere-root and --mvsanywhere-checkpoint")
        if args.device != "cuda":
            raise ValueError("MVSAnywhere preprocessing requires CUDA")
        root = args.mvsanywhere_root.resolve()
        values.update(
            model_path=str(root / "src"),
            ckpt_path=str(args.mvsanywhere_checkpoint.resolve()),
            config_file=str(root / "configs/models/mvsanywhere_model.yaml"),
            data_config_file=str(root / "configs/data/wai/wai_empty.yaml"),
        )
    if args.stage == "render" and args.device != "cuda":
        raise ValueError("ScanNet++ mesh rendering requires CUDA")
    return [
        sys.executable,
        "-m",
        f"wai_processing.scripts.{module}",
        str(config_path),
        *[f"{key}={json.dumps(value)}" for key, value in values.items()],
    ]


def main(argv=None):
    args = parser().parse_args(argv)
    command = stage_command(args)
    if args.dry_run:
        print(
            json.dumps(
                {"dataset": args.dataset, "stage": args.stage, "argv": command},
                indent=2,
            )
        )
        return
    from wai_processing.cli import read_selection

    selected = args.scene or (read_selection(args.selection_file) if args.selection_file else [])
    if args.stage == "convert" and not args.raw_root.is_dir():
        raise FileNotFoundError(f"Raw data root does not exist: {args.raw_root}")
    if args.stage != "convert" and not args.output_root.is_dir():
        raise FileNotFoundError(f"Converted WAI root does not exist: {args.output_root}")
    if args.stage != "convert":
        metadata_name = "scene_meta_distorted.json" if args.stage == "undistort" else "scene_meta.json"
        missing = [name for name in selected if not (args.output_root / name / metadata_name).is_file()]
        if missing:
            raise FileNotFoundError(f"Selected scenes lack {metadata_name}: {missing[:10]}")
    state_key = {
        "convert": "conversion",
        "render": "rendering",
        "undistort": "undistortion",
        "confidence": "depth_consistency_confidence",
    }.get(args.stage, args.stage)
    if args.stage != "convert" and not args.overwrite:
        names = selected or [p.name for p in args.output_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        output_suffix = {
            "undistort": "scene_meta.json",
            "moge": "moge/v0",
            "mvsanywhere": "mvsanywhere/v0",
            "render": "rendered_depth",
            "covisibility": "covisibility/v0",
            "confidence": "mvsanywhere/v0/depth_confidence",
        }[args.stage]
        for name in names:
            scene = args.output_root / name
            path = scene / "_process_log.json"
            records = json.loads(path.read_text()) if path.is_file() else {}
            state = records.get(state_key, {}).get("state")
            if state != "finished" and (state is not None or (scene / output_suffix).exists()):
                raise FileExistsError(f"Incomplete {state_key} output for {name}; use --overwrite explicitly")
    optional = {"moge": "moge", "render": "nvdiffrast"}
    requirement = "projectaria_tools" if args.dataset == "ase" and args.stage == "convert" else optional.get(args.stage)
    if requirement and importlib.util.find_spec(requirement) is None:
        raise RuntimeError(f"This stage requires the optional preprocessing dependency: {requirement}")
    environment = dict(os.environ, OPENCV_IO_ENABLE_OPENEXR="1")
    subprocess.run(command, check=True, env=environment)
    state_key = {
        "convert": "conversion",
        "render": "rendering",
        "undistort": "undistortion",
        "confidence": "depth_consistency_confidence",
    }.get(args.stage, args.stage)
    names = selected or [p.name for p in args.output_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not names:
        raise RuntimeError("No WAI scenes were produced or selected")
    failed = []
    for name in names:
        path = args.output_root / name / "_process_log.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get(state_key, {}).get("state") != "finished":
            failed.append(name)
        elif args.stage == "convert" and not any(
            (args.output_root / name / suffix).is_file() for suffix in ("scene_meta.json", "scene_meta_distorted.json")
        ):
            failed.append(name)
    if failed:
        raise RuntimeError(f"{len(failed)} scenes have incomplete {state_key} state: {failed[:10]}")


if __name__ == "__main__":
    main()
