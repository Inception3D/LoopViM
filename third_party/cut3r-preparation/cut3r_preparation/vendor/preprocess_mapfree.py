# Adapted from CUT3R/CUT3R datasets_preprocess/preprocess_mapfree.py.
# CUT3R is licensed under CC BY-NC-SA 4.0; see the distributed LICENSE.
"""Stage COLMAP image collections without modifying downloaded inputs."""
from pathlib import Path
import shutil
import subprocess


def prepare(root_colmap_dir, root_img_dir, output_dir, *, scenes=None, executable="colmap"):
    root_colmap_dir, root_img_dir, output_dir = map(Path, (root_colmap_dir, root_img_dir, output_dir))
    scene_dirs = sorted(path for path in root_colmap_dir.iterdir() if path.is_dir())
    if scenes:
        missing = set(scenes) - {path.name for path in scene_dirs}
        if missing:
            raise ValueError(f"Unknown COLMAP scenes: {sorted(missing)}")
        scene_dirs = [path for path in scene_dirs if path.name in scenes]
    for scene in scene_dirs:
        image_root = root_img_dir / scene.name
        for index in (0, 1):
            source = scene / f"seq{index}"
            if not source.is_dir():
                continue
            destination = output_dir / scene.name / f"dense{index}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([executable, "image_undistorter", "--image_path", str(image_root),
                            "--input_path", str(source), "--output_path", str(destination),
                            "--output_type", "COLMAP"], check=True)
            # Preserve upstream's final RGB and sparse model choice, within staging only.
            for path in (destination / "images" / f"seq{index}", destination / "sparse"):
                if path.is_dir():
                    shutil.rmtree(path)
            shutil.copytree(source, destination / "sparse")
            (destination / "images").mkdir(exist_ok=True)
            shutil.copytree(image_root / f"seq{index}", destination / "images" / f"seq{index}")
