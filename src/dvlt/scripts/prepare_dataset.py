"""Download, convert and check one dataset without changing the training environment."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from dvlt.data.preparation.catalog import DATASETS, get_dataset


WAI_DOWNLOADERS = {
    "blendedmvs": ("download_bmvs", "--target_dir"),
    "dynamicreplica": ("download_dynamicreplica", "--target_dir"),
    "megadepth": ("download_megadepth", ""),
    "mvs_synth": ("download_mvs_synth", "--target_dir"),
    "paralleldomain4d": ("download_paralleldomain4d", "--target_dir"),
    "sailvos3d": ("download_sailvos3d", "--target_dir"),
    "unrealstereo4k": ("download_unrealstereo4k", "--target_dir"),
    "tav2_wb": ("download_tav2_wb_hf", "--root_dir"),
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("list", "plan", "download", "preprocess", "verify"))
    p.add_argument("--dataset", choices=[item.dataset_id for item in DATASETS])
    p.add_argument("--raw-root", type=Path, help="Dataset-specific extracted input or download destination")
    p.add_argument("--output-root", type=Path, help="Dataset-specific processed output directory")
    p.add_argument("--metadata-root", type=Path, help="WAI split metadata root, or MapFree pair metadata input")
    p.add_argument("--covisibility-root", type=Path, help="Original-resolution WAI covisibility root for verification")
    p.add_argument("--stage", default="all", help="One stage from the dataset plan, or all")
    p.add_argument("--python", dest="processing_python", help="Interpreter in the optional preprocessing environment")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--scene", action="append", default=[])
    p.add_argument("--split", choices=("train", "val", "test"))
    p.add_argument("--max-scenes", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Recompute the selected generated preprocessing stage")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--lowres-root", type=Path, help="Separate UnrealStereo4K 1024px output")
    p.add_argument("--moge-model")
    p.add_argument("--mvsanywhere-root", type=Path)
    p.add_argument("--mvsanywhere-checkpoint", type=Path)
    p.add_argument("--pairs-root", type=Path)
    p.add_argument("--assets-root", type=Path)
    p.add_argument("--colmap-root", type=Path)
    p.add_argument("--h5-source", type=Path)
    p.add_argument("--min-group-size", type=int)
    p.add_argument("--selection-file", type=Path)
    p.add_argument("--resume", action="store_true", help="Verify and reuse a complete CUT3R preprocessing output")
    p.add_argument("--url", help="Explicit artifact URL obtained from the official acquisition instructions")
    p.add_argument("--filename", help="Filename for --url; defaults to the URL basename")
    p.add_argument("--sha256", help="Expected artifact SHA256")
    p.add_argument("--revision", help="Immutable dataset Hub revision; stored in the download receipt")
    p.add_argument("--report", type=Path, help="Optional JSON report outside the source and dataset inputs")
    return p


def _metadata(args):
    return args.metadata_root or Path(os.environ.get("WAI_META", "/path/to/mapanything_dataset_metadata"))


def _output(spec, args):
    if args.output_root:
        return args.output_root
    if args.action == "verify" and spec.source_name == "unrealstereo4k":
        if os.environ.get("DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT"):
            return Path(os.environ["DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT"])
    if spec.family == "benchmark":
        return Path(os.environ.get("LOOPVIM_BENCHMARK_ROOT", "/path/to/benchmark")) / spec.output_subdir
    variable = "WAI_DATA" if spec.family == "wai" else "DVLT_CUT3R_ROOT"
    return (
        Path(os.environ.get(variable, f"/path/to/{'wai_data' if spec.family == 'wai' else 'cut3r'}"))
        / spec.output_subdir
    )


def _python(spec, args):
    variable = "WAI_PROCESSING_PYTHON" if spec.family == "wai" else "CUT3R_PROCESSING_PYTHON"
    return args.processing_python or os.environ.get(variable, f"/path/to/{variable.lower()}")


def _append(argv, args, names):
    for name in names:
        value = getattr(args, name)
        if value is not None:
            argv += ["--" + name.replace("_", "-"), str(value)]


def _wai_selection(spec):
    from dvlt.data.preparation.protocol import load_selection

    return list(dict.fromkeys(load_selection(spec.dataset_id, "train") + load_selection(spec.dataset_id, "val")))


def _wai_selection_path(spec, args):
    return args.selection_file or _output(spec, args).parent / ("." + spec.dataset_id + "_selection") / "scenes.txt"


def _prepare_wai_selection(spec, args):
    if args.scene:
        if args.selection_file:
            raise ValueError("Use --scene or --selection-file, not both")
        unknown = set(args.scene) - set(_wai_selection(spec))
        if unknown:
            raise ValueError(f"Scenes outside the released selection: {sorted(unknown)}")
        return
    path = _wai_selection_path(spec, args)
    expected = "\n".join(_wai_selection(spec)) + "\n"
    if path.exists():
        if path.read_text() != expected:
            raise ValueError("WAI selection differs from the frozen train/validation union")
    elif args.selection_file:
        raise FileNotFoundError(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(expected)
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_text() != expected:
                    raise ValueError("Concurrent writer created an incompatible scene selection") from None
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)


def preprocessing_commands(spec, args):
    output = _output(spec, args)
    raw = args.raw_root or Path("/path/to/raw") / spec.source_name
    stages = list(spec.stages) if args.stage == "all" else [args.stage]
    allowed = (*spec.stages, *(("metadata",) if spec.source_name == "mapfree" else ()))
    if any(stage not in allowed for stage in stages):
        raise ValueError(f"Supported stages for {spec.dataset_id}: {', '.join(spec.stages)}")
    commands = []
    for stage in stages:
        if stage == "metadata" and spec.family in {"wai", "benchmark"}:
            commands.append(
                {"stage": stage, "operation": "materialize_frozen_selection", "output": str(_metadata(args))}
            )
            continue
        if stage == "lowres":
            lowres = args.lowres_root or Path(
                os.environ.get(
                    "DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT",
                    str(output.parent.parent / "wai_data_lowres/unrealstereo4k_1024w"),
                )
            )
            argv = [
                sys.executable,
                "-m",
                "dvlt.scripts.preprocess.unrealstereo4k_lowres",
                "--src-root",
                str(output),
                "--dst-root",
                str(lowres),
                "--max-width",
                "1024",
                "--depth-exr-type",
                "half",
                "--aux-mode",
                "symlink",
                "--png-compress-level",
                "1",
                "--workers",
                str(args.workers),
            ]
            if args.scene:
                argv += ["--scene-ids", *args.scene]
            else:
                argv += ["--scene-ids", *_wai_selection(spec)]
            if args.overwrite:
                argv += ["--overwrite"]
        elif spec.family == "benchmark":
            commands.append(
                {"stage": stage, "operation": "extract_benchmark_archives", "input": str(raw), "output": str(output)}
            )
            continue
        else:
            package = "wai_processing" if spec.family == "wai" else "cut3r_preparation"
            argv = [
                _python(spec, args),
                "-m",
                package + ".prepare",
                "--dataset",
                spec.source_name,
                "--stage",
                stage,
                "--raw-root",
                str(raw),
                "--output-root",
                str(output),
                "--workers",
                str(args.workers),
            ]
            for scene in args.scene:
                argv += ["--scene", scene]
            if spec.family == "wai":
                argv += ["--metadata-root", str(_metadata(args)), "--device", args.device]
                if not args.scene:
                    argv += ["--selection-file", str(_wai_selection_path(spec, args))]
                _append(argv, args, ("moge_model", "mvsanywhere_root", "mvsanywhere_checkpoint"))
                if args.overwrite:
                    argv.append("--overwrite")
            else:
                _append(
                    argv,
                    args,
                    (
                        "metadata_root",
                        "pairs_root",
                        "assets_root",
                        "colmap_root",
                        "h5_source",
                        "min_group_size",
                        "selection_file",
                    ),
                )
                if args.split:
                    if args.split == "val":
                        raise ValueError("CUT3R preparation supports train/test splits, not val")
                    argv += ["--split", args.split]
                if args.sha256:
                    argv += ["--archive-sha256", args.sha256]
                if args.overwrite:
                    raise ValueError(
                        "CUT3R outputs are immutable; select a new output directory instead of --overwrite"
                    )
                if args.resume:
                    argv += ["--resume"]
                if spec.source_name == "scannet":
                    staging = output.parent / ("." + output.name + "_extracted")
                    if stage == "extract":
                        argv[argv.index("--output-root") + 1] = str(staging)
                    elif args.stage == "all":
                        argv[argv.index("--raw-root") + 1] = str(staging)
                if spec.source_name in {"co3d", "wildrgbd"} and not args.selection_file:
                    # The file is materialized only when execution is requested.
                    selection = output.parent / ("." + spec.dataset_id + "_selection") / "selected_seqs_train.json"
                    argv += ["--selection-file", str(selection)]
        commands.append({"stage": stage, "argv": argv})
    return commands


def _check_roots(raw, output):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if raw == output or raw.is_relative_to(output) or output.is_relative_to(raw):
        raise ValueError("Raw and generated output directories must be separate, non-nested paths")


def _require_path(path):
    if str(path).startswith("/path/to/"):
        raise ValueError("Set explicit data paths or source a configured .env before execution")


def _run_preprocessing(spec, args, commands):
    from dvlt.data.preparation.protocol import materialize_selection
    from dvlt.data.preparation.transfers import extract_archive

    if args.raw_root is None and any(item["stage"] not in {"metadata", "lowres"} for item in commands):
        raise ValueError("--raw-root is required for conversion/extraction")
    output = _output(spec, args)
    if any(item["stage"] != "metadata" for item in commands) or spec.family == "cut3r":
        _require_path(output)
    if any(item.get("operation") == "materialize_frozen_selection" for item in commands):
        _require_path(_metadata(args))
    if args.raw_root:
        _require_path(args.raw_root)
        _check_roots(args.raw_root, output)
    if spec.family == "wai" and any(item["stage"] != "metadata" for item in commands):
        _prepare_wai_selection(spec, args)
    for item in commands:
        if item.get("operation") == "materialize_frozen_selection":
            splits = ("test",) if spec.family == "benchmark" else ("train", "val")
            for split in splits:
                materialize_selection(spec.dataset_id, split, _metadata(args))
        elif item.get("operation") == "extract_benchmark_archives":
            archives = [args.raw_root / (name + ".zip") for name in _benchmark_selection(spec, args)]
            missing = [p.name for p in archives if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing selected benchmark archives: {missing}; pass the dataset archive directory"
                )
            for archive in archives:
                extract_archive(archive, output)
        else:
            if item["stage"] == "lowres":
                _require_path(item["argv"][item["argv"].index("--dst-root") + 1])
                _check_roots(output, item["argv"][item["argv"].index("--dst-root") + 1])
            if spec.source_name in {"co3d", "wildrgbd"} and not args.selection_file:
                materialize_selection(spec.dataset_id, "train", output.parent / ("." + spec.dataset_id + "_selection"))
            if item["argv"][0].startswith("/path/to/"):
                raise ValueError("Set --python or the appropriate *_PROCESSING_PYTHON environment variable")
            subprocess.run(item["argv"], check=True)
    return {"dataset": spec.dataset_id, "executed": commands, "scope": "selected preprocessing stages; run verify next"}


def _benchmark_selection(spec, args):
    from dvlt.data.preparation.protocol import load_selection

    ordered = load_selection(spec.dataset_id, "test")
    if args.scene:
        if len(set(args.scene)) != len(args.scene) or any(scene not in ordered for scene in args.scene):
            raise ValueError("Benchmark scenes must be unique members of the frozen test selection")
        return args.scene
    return ordered


def download_plan(spec, args):
    raw = args.raw_root or Path("/path/to/raw") / spec.source_name
    if args.url:
        from urllib.parse import urlsplit

        filename = args.filename or Path(urlsplit(args.url).path).name
        if not filename or Path(filename).name != filename:
            raise ValueError("--filename must be a single file name")
        return {
            "operation": "download_file",
            "destination": str(raw / filename),
            "expected_sha256": args.sha256,
            "source": spec.acquisition,
        }
    if spec.family == "benchmark":
        return {
            "operation": "hub_snapshot",
            "repository": "facebook/map-anything-benchmarking",
            "revision": args.revision or "4e93cd6969ccf2a8836c2d256df5aaf2ffa91936",
            "allow_patterns": [spec.source_name + "/" + scene + ".zip" for scene in _benchmark_selection(spec, args)],
            "destination": str(raw),
        }
    if spec.family == "wai" and args.stage == "metadata":
        patterns = (
            [f"wai_data/{spec.source_name}/{scene}/**" for scene in args.scene]
            if args.scene
            else [f"wai_data/{spec.source_name}/**"]
        )
        return {
            "operation": "hub_snapshot",
            "repository": "facebook/map-anything",
            "revision": args.revision or "012fcca1e39dc55717eae7917df4037dbe682cf0",
            "allow_patterns": patterns,
            "destination": str(raw),
        }
    if spec.source_name in WAI_DOWNLOADERS and spec.family == "wai":
        if args.scene and args.action == "download":
            raise ValueError(
                "This archive downloader cannot select individual scenes; use --url for an obtained scene artifact"
            )
        module, flag = WAI_DOWNLOADERS[spec.source_name]
        argv = [_python(spec, args), "-m", "wai_processing.download_scripts." + module]
        argv += ([flag] if flag else []) + [str(raw)]
        if spec.source_name == "blendedmvs":
            argv += ["--max_workers", str(args.workers)]
        elif spec.source_name == "tav2_wb":
            argv += ["--workers", str(args.workers)]
        elif spec.source_name != "megadepth":
            argv += ["--n_workers", str(args.workers)]
        if args.revision:
            if spec.source_name != "tav2_wb":
                raise ValueError("--revision applies only to Hub datasets")
            argv += ["--revision", args.revision]
        return {"operation": "upstream_downloader", "argv": argv, "source": spec.acquisition}
    if spec.source_name in {"omniworld", "vkitti"}:
        argv = [
            _python(spec, args),
            "-m",
            "cut3r_preparation.prepare",
            "--dataset",
            spec.source_name,
            "--stage",
            "download",
            "--output-root",
            str(raw),
            "--workers",
            str(args.workers),
        ]
        for scene in args.scene:
            argv += ["--scene", scene]
        if args.revision:
            argv += ["--revision", args.revision]
        if args.sha256:
            argv += ["--archive-sha256", args.sha256]
        if args.resume:
            argv.append("--resume")
        return {"operation": "native_downloader", "argv": argv, "source": spec.acquisition}
    return {
        "operation": "official_acquisition",
        "source": spec.acquisition,
        "required_downloads": spec.required_downloads,
        "instructions": "Follow this dataset's acquisition instructions; use --url and --filename for an obtained artifact URL.",
    }


def _download(spec, args, plan):
    from dvlt.data.preparation.transfers import _json, download_file

    if not args.raw_root:
        raise ValueError("--raw-root is required for downloads")
    _require_path(args.raw_root)
    if plan["operation"] == "download_file":
        return download_file(args.url, plan["destination"], sha256=args.sha256)
    if plan["operation"] == "hub_snapshot":
        from huggingface_hub import HfApi, snapshot_download

        revision = HfApi().dataset_info(plan["repository"], revision=plan["revision"]).sha
        receipt = args.raw_root / ".preparation" / "hub.json"
        identity = {"repository": plan["repository"], "revision": revision, "allow_patterns": plan["allow_patterns"]}
        if receipt.exists() and json.loads(receipt.read_text()) != identity:
            raise ValueError("Download directory belongs to another Hub revision or selection")
        # Record the identity before transferring, so interrupted downloads
        # cannot be resumed using a different revision or scene selection.
        _json(receipt, identity)
        snapshot_download(
            repo_id=plan["repository"],
            repo_type="dataset",
            revision=revision,
            local_dir=args.raw_root,
            allow_patterns=plan["allow_patterns"],
            max_workers=args.workers,
        )
        if spec.family == "benchmark":
            missing = [
                name
                for name in plan["allow_patterns"]
                if not (args.raw_root / name).is_file() or (args.raw_root / name).stat().st_size == 0
            ]
            if missing:
                raise FileNotFoundError(f"Hub revision did not provide the selected benchmark archives: {missing}")
        else:
            roots = [args.raw_root / "wai_data" / spec.source_name / scene for scene in args.scene]
            if not roots:
                roots = [args.raw_root / "wai_data" / spec.source_name]
            if any(not root.is_dir() or next(root.rglob("*.npy"), None) is None for root in roots):
                raise FileNotFoundError("Hub revision did not provide dense metadata for every requested source/scene")
        _json(receipt.with_name("hub.complete.json"), identity)
        return identity
    if "argv" in plan:
        if plan["argv"][0].startswith("/path/to/"):
            raise ValueError("Set the preprocessing interpreter with --python")
        subprocess.run(plan["argv"], check=True)
        return plan
    raise ValueError(
        f"This source requires the official acquisition step: {spec.acquisition}. Then supply --url or extracted data."
    )


def _write_report(args, result):
    from dvlt.data.preparation.transfers import _json

    path = args.report
    if path.suffix.lower() != ".json" or path.is_symlink():
        raise ValueError("--report must be a regular JSON file outside dataset inputs")
    roots = [args.raw_root, args.metadata_root]
    if args.dataset:
        roots += [_output(get_dataset(args.dataset), args)]
    if any(path.resolve().is_relative_to(root.resolve()) for root in roots if root is not None):
        raise ValueError("--report must be outside dataset input/output directories")
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(result, default=str)):
            raise FileExistsError("Existing report differs; choose a new report filename")
        return
    _json(path, result)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.workers < 1 or args.max_scenes < 1 or args.max_frames < 1:
        p.error("Worker and sample counts must be positive")
    try:
        if args.action == "list":
            result = [spec.describe() for spec in DATASETS]
        else:
            if not args.dataset:
                p.error("--dataset is required")
            spec = get_dataset(args.dataset)
            if args.action == "plan":
                result = {
                    **spec.describe(),
                    "download": download_plan(spec, args),
                    "preprocessing": preprocessing_commands(spec, args),
                }
            elif args.action == "download":
                if args.stage != "all" and not (spec.family == "wai" and args.stage == "metadata"):
                    raise ValueError("download supports --stage all, or WAI --stage metadata")
                plan = download_plan(spec, args)
                result = plan if args.dry_run else _download(spec, args, plan)
            elif args.action == "preprocess":
                commands = preprocessing_commands(spec, args)
                result = (
                    {"dataset": spec.dataset_id, "commands": commands}
                    if args.dry_run
                    else _run_preprocessing(spec, args, commands)
                )
            else:
                from dvlt.data.preparation.verify import verify_dataset

                options = dict(
                    output_root=_output(spec, args),
                    metadata_root=_metadata(args),
                    split=args.split or ("test" if spec.family == "benchmark" else "train"),
                    scenes=args.scene or None,
                    max_scenes=args.max_scenes,
                    max_frames=args.max_frames,
                )
                options["covisibility_root"] = args.covisibility_root
                if spec.source_name == "unrealstereo4k" and options["covisibility_root"] is None:
                    options["covisibility_root"] = os.environ.get("DVLT_MAPANYTHING_UNREALSTEREO4K_COVISIBILITY_ROOT")
                result = {
                    "dataset": spec.dataset_id,
                    "verify": {k: str(v) if isinstance(v, Path) else v for k, v in options.items()},
                }
                if not args.dry_run:
                    result = verify_dataset(spec.dataset_id, **options)
        text = json.dumps(result, indent=2, default=str)
        if args.report:
            _write_report(args, result)
        print(text)
        if isinstance(result, dict) and (result.get("passed") is False or result.get("ok") is False):
            return 1
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as error:
        p.exit(2, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
