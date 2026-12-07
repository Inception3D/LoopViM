# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0; see LICENSE.
"""Scene conversion with explicit overwrite and failure propagation."""

import json
import logging
import shutil
from pathlib import Path
from mapanything.utils.wai.scene_frame import get_scene_names
from wai_processing.utils.state import SceneProcessLock, set_processing_state

logger = logging.getLogger(__name__)


def get_original_scene_names(cfg):
    names = get_scene_names(cfg, root=cfg.original_root)
    return get_scene_names(cfg, scene_names=names)


def convert_scenes_wrapper(converter_func, cfg, get_original_scene_names_func=None, **kwargs):
    output = Path(cfg.root)
    output.mkdir(parents=True, exist_ok=True)
    names = (get_original_scene_names_func or get_original_scene_names)(cfg)
    failures = []
    for name in sorted(names):
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid scene name: {name}")
        scene = output / name
        with SceneProcessLock(output / ".conversion_locks" / name):
            if scene.exists():
                state_path = scene / "_process_log.json"
                state = json.loads(state_path.read_text()) if state_path.exists() else {}
                if not cfg.get("overwrite", False):
                    complete = (scene / "scene_meta.json").exists() or (scene / "scene_meta_distorted.json").exists()
                    if state.get("conversion", {}).get("state") == "finished" and complete:
                        continue
                    raise FileExistsError(f"Incomplete or unverified output: {scene}; use --overwrite to rebuild")
                if scene.is_symlink():
                    raise ValueError(f"Refusing to overwrite a scene symlink: {scene}")
                shutil.rmtree(scene)
            scene.mkdir()
            set_processing_state(scene, "conversion", "running")
            try:
                result = converter_func(cfg, name, **kwargs)
                state = result[0] if isinstance(result, tuple) else result
                if state not in {None, "finished"}:
                    raise ValueError(f"Conversion returned {result}")
                if not (scene / "scene_meta.json").exists() and not (scene / "scene_meta_distorted.json").exists():
                    raise ValueError("Conversion did not produce scene metadata")
                set_processing_state(scene, "conversion", "finished")
                for stage, state in cfg.get("additional_processing_states", []):
                    set_processing_state(scene, stage, state)
            except Exception as exc:
                set_processing_state(scene, "conversion", "failed", message=str(exc))
                failures.append((name, str(exc)))
                logger.exception("Conversion failed for %s", name)
    if failures:
        raise RuntimeError(f"{len(failures)} scene conversions failed: {failures[:5]}")
