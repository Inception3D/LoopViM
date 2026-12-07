"""Convert the public ASE V1 RGB release through the WAI camera conversion."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def build_compat_scene(raw_root, compat_root, scene):
    if Path(scene).name != scene or not scene.isdecimal():
        raise ValueError(f"ASE V1 scene IDs must be decimal names: {scene}")
    source = Path(raw_root) / scene
    target = Path(compat_root) / scene
    trajectory = source / "trajectory.csv"
    images = sorted((source / "rgb").glob("vignette*.jpg"))
    if not trajectory.is_file() or not images:
        raise ValueError(f"Missing ASE V1 trajectory or RGB frames: {source}")
    pairs = [
        (
            image,
            source / "depth" / ("depth" + image.stem.removeprefix("vignette") + ".png"),
        )
        for image in images
    ]
    if any(not depth.is_file() for _, depth in pairs):
        raise ValueError(f"ASE V1 RGB/depth frames are incomplete: {source}")
    folder = target / "render/images/2"
    folder.mkdir(parents=True, exist_ok=True)
    links = [(trajectory, target / "gt_trajectory_mps.csv")]
    for image, depth in pairs:
        links.extend(
            [
                (image, folder / ("rgb" + image.name.removeprefix("vignette"))),
                (depth, folder / depth.name),
            ]
        )
    for original, link in links:
        if link.is_symlink() and link.resolve() == original.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError(f"Compatibility link conflicts with an existing file: {link}")
        link.symlink_to(original.resolve())
    config = target / "scene_config.json"
    if not config.exists():
        config.write_text("{}\n")
    return target


def make_calibration(path):
    from projectaria_tools.projects import ase
    from projectaria_tools.core.calibration import (
        CameraCalibration,
        CameraModelType,
        DeviceCalibration,
        DeviceVersion,
        device_calibration_to_json_string,
    )

    base = ase.get_ase_rgb_calibration(704)
    cameras = {
        label: CameraCalibration(
            label,
            CameraModelType.FISHEYE624,
            base.get_projection_params(),
            base.get_transform_device_camera(),
            *base.get_image_size(),
            base.get_valid_radius(),
            base.get_max_solid_angle(),
            base.get_serial_number(),
        )
        for label in ("camera-slam-left", "camera-rgb")
    }
    device = DeviceCalibration(
        camera_calibs=cameras,
        origin_label="camera-slam-left",
        device_subtype="DVT-S",
        device_version=DeviceVersion.Gen1,
    )
    text = device_calibration_to_json_string(device)
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != json.loads(text):
        raise ValueError("Existing ASE calibration differs from the public V1 RGB calibration")
    if not path.exists():
        path.write_text(text)


def _convert_one(task):
    raw, output, compat, calibration_path, scene, overwrite = task
    from omegaconf import OmegaConf
    from projectaria_tools.core.calibration import device_calibration_from_json_string
    from wai_processing.scripts.conversion.ase import convert_ase_scene
    from wai_processing.utils.wrapper import convert_scenes_wrapper

    build_compat_scene(raw, compat, scene)
    config = OmegaConf.create(
        dict(
            original_root=str(compat),
            root=str(output),
            dataset_name="asev2",
            version="0.1",
            sensor_names=["camera-rgb"],
            rotate_to_portrait=True,
            overwrite=overwrite,
            additional_processing_states=[["undistortion", "finished"]],
        )
    )
    sensors = device_calibration_from_json_string(Path(calibration_path).read_text())
    convert_scenes_wrapper(convert_ase_scene, config, lambda _: [scene], sensors_calib=sensors)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-root", type=Path, required=True)
    cli.add_argument("--output-root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--scene", action="append", default=[])
    cli.add_argument("--selection-file", type=Path)
    cli.add_argument("--overwrite", action="store_true")
    args = cli.parse_args(argv)
    raw, output = args.raw_root.resolve(), args.output_root.resolve()
    if raw == output or raw in output.parents or output in raw.parents:
        raise ValueError("Raw and output roots must be separate and non-nested")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.scene and args.selection_file:
        raise ValueError("Choose either --scene or --selection-file")
    from wai_processing.cli import read_selection

    names = (
        args.scene
        or (read_selection(args.selection_file) if args.selection_file else [])
        or sorted(p.name for p in raw.iterdir() if p.is_dir() and p.name.isdecimal())
    )
    if not names:
        raise ValueError("No public ASE V1 scenes found")
    compat = output.parent / ("." + output.name + "-ase-v1-compat")
    compat.mkdir(parents=True, exist_ok=True)
    calibration = compat / "ase_rgb_calib.json"
    make_calibration(calibration)
    tasks = [(raw, output, compat, calibration, name, args.overwrite) for name in names]
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    if args.workers == 1:
        for task in tasks:
            _convert_one(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(_convert_one, tasks))


if __name__ == "__main__":
    main()
