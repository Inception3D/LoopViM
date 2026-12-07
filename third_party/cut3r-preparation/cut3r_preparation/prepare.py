"""Portable download, conversion and metadata commands for CUT3R-format inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import shutil
import tempfile

from .io import extract_archive, safe_name, sha256, transaction

OMNI_REVISION = "4e34897a2fcf8e1cc44b1ae8d2bbd0188c8f2841"
VKITTI_URL = "https://drive.google.com/uc?id=1KdAH4ztRkzss1HCkGrPjQNnMg5c-f3aD"
DATASETS = ("co3d", "wildrgbd", "arkitscenes", "scannet", "mapfree", "tartanair", "hypersim", "omniworld", "vkitti")
STAGES = {
    "co3d": ("preprocess", "validate"),
    "wildrgbd": ("preprocess", "validate"),
    "arkitscenes": ("preprocess", "validate"),
    "scannet": ("extract", "preprocess", "validate"),
    "mapfree": ("preprocess", "metadata", "validate"),
    "tartanair": ("preprocess", "validate"),
    "hypersim": ("preprocess", "validate"),
    "omniworld": ("download", "extract", "validate"),
    "vkitti": ("download", "extract", "validate"),
}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", choices=DATASETS, required=True)
    result.add_argument("--stage", choices=("download", "extract", "preprocess", "metadata", "validate"), required=True)
    result.add_argument("--raw-root", type=Path)
    result.add_argument("--output-root", type=Path)
    result.add_argument("--workers", type=int, default=4)
    result.add_argument(
        "--scene", action="append", default=[], help="Repeat to select scenes; CO3D/WildRGBD use category/sequence"
    )
    result.add_argument("--selection-file", type=Path, help="Frozen selected_seqs_train.json for CO3D/WildRGBD")
    result.add_argument("--pairs-root", type=Path, help="Extracted DUSt3R ARKitScenes pairs")
    result.add_argument("--colmap-root", type=Path, help="MapFree's downloaded seq0/seq1 COLMAP models")
    result.add_argument("--assets-root", type=Path, help="Extracted MapFree MVS depth and sky-mask release")
    result.add_argument("--metadata-root", type=Path, help="MapFree scene metadata.pkl root")
    result.add_argument(
        "--min-group-size", type=int, help="Explicit threshold when building MapFree H5; never inferred"
    )
    result.add_argument("--h5-source", type=Path, help="Existing MapFree compact H5, copied independently")
    result.add_argument("--split", default="train", choices=("train", "test"))
    result.add_argument("--img-size", type=int, default=512)
    result.add_argument("--revision", default=OMNI_REVISION, help="Immutable OmniWorld Hugging Face dataset revision")
    result.add_argument("--colmap-executable", default="colmap")
    result.add_argument("--archive-sha256", help="Optional expected checksum for a downloaded VKITTI archive")
    result.add_argument(
        "--resume", action="store_true", help="Resume identified staging or validate a completed output"
    )
    result.add_argument(
        "--dry-run", action="store_true", help="Print paths and operations without imports, writes or network access"
    )
    return result


def _job(job):
    module, function, args, kwargs = job
    return getattr(import_module("cut3r_preparation.vendor." + module), function)(*args, **kwargs)


def _jobs(jobs, workers):
    if workers == 1:
        return [_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_job, jobs))


def _select(names, selected):
    names = sorted(names)
    for name in names:
        safe_name(name)
    if selected:
        missing = set(selected) - set(names)
        if missing:
            raise ValueError(f"Requested scenes not present: {sorted(missing)}")
        names = [name for name in names if name in selected]
    if not names:
        raise ValueError("No input scenes found")
    return names


def _selection(args, *, selected_only=True):
    selected = json.loads(args.selection_file.read_text())
    if not isinstance(selected, dict) or not selected:
        raise ValueError("Selection must be a nonempty category/sequence/frame-id mapping")
    result = {}
    all_names = []
    for category, sequences in selected.items():
        if len(safe_name(category).parts) != 1 or not isinstance(sequences, dict):
            raise ValueError("Invalid selection category")
        for sequence, frames in sequences.items():
            if (
                (args.dataset == "co3d" and len(safe_name(sequence).parts) != 1)
                or not isinstance(frames, list)
                or not frames
            ):
                raise ValueError("Invalid sequence selection")
            if any(type(index) is not int or index < 0 for index in frames):
                raise ValueError("Selected frame IDs must be nonnegative integers")
            safe_name(sequence)
            all_names.append(f"{category}/{sequence}")
            if not selected_only or not args.scene or f"{category}/{sequence}" in args.scene:
                result.setdefault(category, {})[sequence] = frames
    _select(all_names, args.scene)
    return result


def preprocess(args, output):
    raw = args.raw_root.resolve()
    if args.dataset in ("co3d", "wildrgbd"):
        selection = _selection(args)
        jobs = []
        for category, sequences in selection.items():
            kwargs = dict(
                category=category,
                output_dir=str(output),
                img_size=args.img_size,
                split=args.split,
                max_num_sequences_per_object=50,
                seed=42,
                selection=sequences,
            )
            if args.dataset == "co3d":
                kwargs.update(co3d_dir=str(raw), min_quality=0.5)
            else:
                kwargs.update(wildrgbd_dir=str(raw), output_num_frames=100)
            jobs.append(("preprocess_" + args.dataset, "prepare_sequences", (), kwargs))
        values = _jobs(jobs, args.workers)
        actual = dict(zip(selection, values))
        if actual != selection:
            raise ValueError("Preprocessing did not preserve the frozen sequence selection")
        # The protocol identifies the complete selection even for a bounded conversion.
        # Only the requested scenes are materialized and covered by this receipt.
        (output / f"selected_seqs_{args.split}.json").write_text(
            json.dumps(_selection(args, selected_only=False), indent=2) + "\n"
        )
    elif args.dataset == "scannet":
        split = "scans_train" if args.split == "train" else "scans_test"
        names = _select(
            (p.name for p in (raw / split).iterdir() if p.is_dir() and p.name.startswith("scene")), args.scene
        )
        _jobs(
            [("preprocess_scannet", "process_scene", ((str(raw), str(output), split, name),), {}) for name in names],
            args.workers,
        )
    elif args.dataset == "tartanair":
        names = _select(
            (str(p.relative_to(raw)) for p in raw.glob("*/*/*") if p.is_dir() and (p / "pose_left.txt").is_file()),
            args.scene,
        )
        from .vendor.preprocess_tartanair import main

        main(str(raw), str(output), scenes=names)
    elif args.dataset == "hypersim":
        names = _select((p.name for p in raw.iterdir() if p.is_dir() and p.name.startswith("ai_")), args.scene)
        _jobs(
            [("preprocess_hypersim", "process_scene", ((str(raw), str(output), name),), {}) for name in names],
            args.workers,
        )
    elif args.dataset == "arkitscenes":
        from .vendor.preprocess_arkitscenes import main
        from .vendor.generate_set_arkitscenes import process_scene

        split = "Training" if args.split == "train" else "Test"
        names = _select(json.loads((args.pairs_root / split / "scene_list.json").read_text()), args.scene)
        main(str(raw), str(args.pairs_root.resolve()), str(output), scenes=names, splits=(split,))
        for name in names:
            if not (output / split / name / "scene_metadata.npz").is_file():
                raise ValueError(f"ARKitScenes conversion incomplete: {name}")
            process_scene(str(output), split, name, 5.0)
    elif args.dataset == "mapfree":
        from .vendor.preprocess_mapfree import prepare
        from .vendor.preprocess_mapfree2 import main

        with tempfile.TemporaryDirectory(prefix="mapfree-colmap-", dir=output.parent) as temporary:
            prepare(args.colmap_root.resolve(), raw, temporary, scenes=args.scene, executable=args.colmap_executable)
            main(temporary, str(output))
        for scene in output.iterdir():
            if not scene.is_dir():
                continue
            for dense in scene.glob("dense*"):
                for kind in ("depth", "sky_mask"):
                    source = args.assets_root / scene.name / dense.name / kind
                    if not source.is_dir():
                        raise FileNotFoundError(source)
                    shutil.copytree(source, dense / kind)
        metadata(args, output, processed_root=output)
    validate(args.dataset, output, split=args.split, scenes=args.scene)


def metadata(args, output, *, processed_root=None):
    from .mapfree import build_h5, copy_h5

    if args.h5_source:
        copy_h5(args.h5_source, output)
    else:
        build_h5(
            processed_root or args.raw_root,
            args.metadata_root,
            output,
            min_group_size=args.min_group_size,
            selected_scenes=args.scene,
        )


def extract(args, output):
    raw = args.raw_root.resolve()
    if args.dataset == "scannet":
        from .sensor import export_sensor

        paths = sorted(raw.rglob("*.sens"))
        by_name = {}
        for path in paths:
            if args.split == "train" and "scans_test" in path.relative_to(raw).parts:
                raise ValueError("Test sensors cannot be exported into scans_train; select the train input root")
            if args.split == "test" and "scans_train" in path.relative_to(raw).parts:
                raise ValueError("Train sensors cannot be exported into scans_test; select the test input root")
            if path.stem in by_name:
                raise ValueError(f"Duplicate ScanNet sensor scene: {path.stem}")
            by_name[path.stem] = path
        names = _select(by_name, args.scene)
        split = "scans_train" if args.split == "train" else "scans_test"
        for name in names:
            export_sensor(by_name[name], output / split / name)
    elif args.dataset == "omniworld":
        annotations = raw / "annotations" / "OmniWorld-Game"
        names = _select((p.name for p in annotations.iterdir() if p.is_dir()), args.scene)
        for name in names:
            rgb = sorted((raw / "videos" / "OmniWorld-Game" / name).glob(f"{name}_rgb_*.tar.gz"))
            depth = sorted((annotations / name).glob(f"{name}_depth_*.tar.gz"))
            other = annotations / name / f"{name}_others.tar.gz"
            if not rgb or not depth or not other.is_file():
                raise ValueError(f"OmniWorld scene archives are incomplete: {name}")
            allowed = lambda path: path.parts[0] in ("color", "depth", "camera", "split_info.json")
            for archive in [*rgb, *depth, other]:
                extract_archive(archive, output / name, allowed=allowed)
        validate("omniworld", output)
    elif args.dataset == "vkitti":
        archives = [raw] if raw.is_file() else [p for p in raw.iterdir() if p.is_file() and not p.name.startswith(".")]
        if len(archives) != 1:
            raise ValueError("Provide the single CUT3R preprocessed VKITTI archive as --raw-root")
        if args.archive_sha256 and sha256(archives[0]) != args.archive_sha256:
            raise ValueError("VKITTI archive checksum mismatch")
        extract_archive(archives[0], output)
        directories = [p for p in output.iterdir() if p.is_dir()]
        if len(directories) == 1 and directories[0].name == "processed_vkitti":
            nested = directories[0]
            for entry in list(nested.iterdir()):
                shutil.move(str(entry), output / entry.name)
            nested.rmdir()
        validate("vkitti", output)


def download(args, output):
    if args.dataset == "vkitti":
        import gdown

        archive = output / "vkitti_processed.zip"
        if not gdown.download(VKITTI_URL, str(archive), quiet=False, resume=args.resume):
            raise RuntimeError("VKITTI download did not complete")
        if args.archive_sha256 and sha256(archive) != args.archive_sha256:
            raise ValueError("VKITTI archive checksum mismatch")
    else:
        from huggingface_hub import snapshot_download

        patterns = ["metadata/omniworld_game_metadata.csv"]
        names = args.scene or ["*"]
        for name in names:
            patterns.extend(
                [
                    f"videos/OmniWorld-Game/{name}/*_rgb_*.tar.gz",
                    f"annotations/OmniWorld-Game/{name}/*_depth_*.tar.gz",
                    f"annotations/OmniWorld-Game/{name}/*_others.tar.gz",
                ]
            )
        snapshot_download(
            "InternRobotics/OmniWorld",
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=patterns,
            local_dir=str(output),
            max_workers=args.workers,
        )


def validate(dataset, root, *, split="train", scenes=None):
    """Use the released reader contract; this never builds indexes or modifies inputs."""
    if dataset == "vkitti":
        directories = {path.name for path in Path(root).iterdir() if path.is_dir()}
        if directories != {"Scene01", "Scene02", "Scene06", "Scene18", "Scene20"}:
            raise ValueError("VKITTI requires the five official scene directories before applying its last-scene split")
    from dvlt.data.sources.datasets import stream3r_cut3r as readers

    classes = dict(
        zip(
            DATASETS,
            (
                "Stream3RCo3D",
                "Stream3RWildRGBD",
                "Stream3RARKitScenes",
                "Stream3RScanNet",
                "Stream3RMapFree",
                "Stream3RTartanAir",
                "Stream3RHyperSim",
                "Stream3ROmniWorldGame",
                "Stream3RVKITTI2",
            ),
        )
    )
    source_class = getattr(readers, classes[dataset])
    if dataset in ("co3d", "wildrgbd") and scenes:

        class SelectedDataset(source_class):
            def _build_sequence(self, key, root, required_dirs):
                if key not in scenes:
                    return None
                return super()._build_sequence(key, root, required_dirs)

        source_class = SelectedDataset
    source = source_class(str(root), split=split, validate_counts=False)
    if dataset in ("co3d", "wildrgbd") and scenes:
        _select((sequence.key for sequence in source.sequences), scenes)
    import numpy as np

    count = 0
    indices = [
        index
        for index, sequence in enumerate(source.sequences)
        if not scenes
        or any(
            sequence.key == name or sequence.key.startswith(name + "/") or sequence.key.endswith("/" + name)
            for name in scenes
        )
    ]
    if not indices:
        raise ValueError("No requested processed sequences found")
    for index in indices:
        frames = source._sequence_frames(index)
        if not frames:
            raise ValueError("Empty processed sequence")
        for frame in frames:
            for name in ("rgb_path", "depth_path", "cam_path", "sky_mask_path", "outlier_mask_path"):
                path = getattr(frame, name)
                if path is not None and not path.is_file():
                    raise FileNotFoundError(f"Incomplete processed frame: {path}")
        for frame in (frames[0], frames[-1]):
            image = source._load_rgb(frame.rgb_path)
            depth = source._load_raw_depth(frame)
            intrinsic, pose = source._load_camera(frame)
            if not np.isfinite(intrinsic).all() or not np.isfinite(pose).all() or pose.shape != (4, 4):
                raise ValueError(f"Invalid processed camera: {frame.rgb_path}")
            if tuple(depth.shape) != tuple(image.shape[-2:]):
                raise ValueError(f"Image/depth resolution mismatch: {frame.rgb_path}")
        if dataset in ("arkitscenes", "mapfree"):
            if not any(len(source._covisibility_neighbors(index, frame)) for frame in range(min(len(frames), 64))):
                raise ValueError(f"No valid covisibility metadata: {source.sequences[index].key}")
        count += len(frames)
    return {"sequences": len(indices), "frames": count}


def main(argv=None):
    args = parser().parse_args(argv)
    if args.stage not in STAGES[args.dataset]:
        raise ValueError(f"Unsupported stage for {args.dataset}; available: {STAGES[args.dataset]}")
    if args.workers < 1 or args.img_size < 1:
        raise ValueError("Workers and image size must be positive")
    for name in args.scene:
        safe_name(name)
    if args.stage != "download" and args.raw_root is None:
        raise ValueError("--raw-root is required")
    if args.stage != "validate" and args.output_root is None:
        raise ValueError("--output-root is required")
    if args.dataset in ("co3d", "wildrgbd") and args.stage == "preprocess" and args.selection_file is None:
        raise ValueError("--selection-file is required to preserve the published split")
    if args.dataset == "arkitscenes" and args.stage == "preprocess" and args.pairs_root is None:
        raise ValueError("--pairs-root is required")
    if args.dataset == "mapfree" and args.stage in ("metadata", "preprocess"):
        if args.h5_source and (args.metadata_root or args.min_group_size is not None):
            raise ValueError("Choose existing H5 or a metadata build, not both")
        if not args.h5_source and (
            args.metadata_root is None or args.min_group_size is None or args.min_group_size < 2
        ):
            raise ValueError("MapFree requires --h5-source, or --metadata-root and explicit --min-group-size >= 2")
        if args.stage == "preprocess" and (args.colmap_root is None or args.assets_root is None):
            raise ValueError("MapFree preprocessing needs --colmap-root and --assets-root")
    if (
        args.dataset == "omniworld"
        and args.stage == "download"
        and (len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision))
    ):
        raise ValueError("Use an immutable 40-character dataset revision")
    specification = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("dry_run", "resume", "output_root")
    }
    specification["coverage"] = "bounded" if args.scene else "all_requested_inputs"
    if args.dry_run:
        print(json.dumps({"operation": specification, "output": str(args.output_root), "writes": False}, indent=2))
        return 0
    if args.stage == "validate":
        print(json.dumps(validate(args.dataset, args.raw_root, split=args.split, scenes=args.scene)))
        return 0
    inputs = (
        []
        if args.stage == "download"
        else [
            getattr(args, name)
            for name in (
                "raw_root",
                "selection_file",
                "pairs_root",
                "colmap_root",
                "assets_root",
                "metadata_root",
                "h5_source",
            )
        ]
    )
    operation = {"preprocess": preprocess, "extract": extract, "metadata": metadata, "download": download}[args.stage]
    print(
        json.dumps(
            transaction(args.output_root, specification, inputs, lambda out: operation(args, out), resume=args.resume)
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
