# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

"""Interactive Gradio demo for LoopViM model inference and 3D visualization.

The UI's model dropdown is populated from
:data:`dvlt.util.model_registry.DEFAULT_DEMO_MODELS` (the two final models
and released baselines). Custom inference configs can be added with ``--add-model``.

Preprocessing, point-cloud export and video rendering use shared modules.

- :mod:`dvlt.util.model_registry` — ``ModelEntry`` + curated registry.
- :mod:`dvlt.viz.pointcloud` — depth-unprojection + filtering pipeline.
- :mod:`dvlt.viz.glb` — GLB export with the camera-overlay node.
- :mod:`dvlt.viz.camera_overlay` — trimesh builders for the overlay itself.

Usage::

    # Default launch — final models + baselines, stage4 Conv preselected.
    python src/dvlt/scripts/gradio_demo.py

    # Pre-select a different model from the curated list:
    python src/dvlt/scripts/gradio_demo.py --default-model "VGGT 1B"

    # Append a custom inference yaml in addition to the curated list.
    # Format: LABEL:CONFIG_NAME  (YAML must pin trainer.ckpt_dir).
    python src/dvlt/scripts/gradio_demo.py \\
        --add-model "LoopViM (custom):my_loopvim_eval"

    # Offline / batch mode: skip Gradio and write <cfg_name>.glb / .rrd
    # under demo_outputs/<sequence_name>/. --input may be repeated and
    # accepts a directory of images, a single image, or a video file.
    # --models is a comma-separated list of config names (or 'all').
    python src/dvlt/scripts/gradio_demo.py --offline \\
        --input /path/to/scene_a \\
        --input /path/to/clip.mp4 \\
        --models dvlt,vggt
"""
import gc
import hashlib
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from PIL import Image, ImageOps
from dvlt.common.constants import DataField, PredictionField
from dvlt.common.pose import to4x4
from dvlt.config.cli import cli
from dvlt.config.schema import register_configs
from dvlt.util.final_models import FINAL_MODELS
from dvlt.util.model_registry import DEFAULT_DEMO_MODELS, ModelEntry, parse_model_spec
from dvlt.util.preprocess import (
    VIDEO_EXTS,
    RestoredInference,
    load_sequence,
    preprocess_images,
    restore_inference_outputs,
    restore_spatial_field,
)
from dvlt.viz.depth import overlay_depth_map
from dvlt.viz.glb import pointcloud_to_glb
from dvlt.viz.offline_render import OfflineRenderConfig, RenderSequence, render_offline_video
from dvlt.viz.offline_render.config import SceneConfig, VideoConfig
from dvlt.viz.offline_render.video import sampled_source_frame_indices
from dvlt.viz.pointcloud import (
    SPATIAL_PERCENTILE_DEFAULT,
    build_pointcloud,
    get_or_compute_non_sky_mask,
    zero_depths_on_pad,
)
from dvlt.viz.scene_rerun import visualize_scene

logger = get_logger(__name__)
_DVLT_MODEL_TARGET = "dvlt.model.dvlt.model.DVLT"
_LOOPVIM_MODEL_TARGET = "dvlt.model.loopvim.model.LoopViM"
_CAMERA_HEAD_POSE_SOURCE = "camera_head"
_DVLT_PREPROCESS_PROFILES = ("preserve", "dvlt_landscape", "validation_crop")


def _supports_recurrent_depth(entry: ModelEntry) -> bool:
    target = getattr(getattr(entry.config, "model", None), "_target_", None)
    return str(target) in {_DVLT_MODEL_TARGET, _LOOPVIM_MODEL_TARGET}


def _preprocess_profile(entry: ModelEntry, requested_profile: Optional[str] = None) -> str:
    """Choose preprocessing by configured model family, never by UI label."""
    if _supports_recurrent_depth(entry):
        profile = "preserve" if requested_profile is None else str(requested_profile)
        if profile not in _DVLT_PREPROCESS_PROFILES:
            raise ValueError(f"Unknown preprocessing profile {profile!r}.")
        return profile
    return "preserve"


_DISTRIBUTED_ENV_KEYS = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_RESTART_COUNT",
    "TORCHELASTIC_MAX_RESTARTS",
)
_DUAL_ADDRESS_MODE = "memory_dual_address"
_MEMORY_CAPACITY_CHOICES = (16, 32, 64, 128)
_RECURRENT_DEPTH_CHOICES = (8, 16, 24, 32)
_EFFORT_PRESETS = {
    "low": (16, 16),
    "med": (32, 16),
    "high": (64, 16),
    "xhigh": (64, 24),
    "max": (128, 24),
    "ultra": (128, 32),
}
_DEFAULT_EFFORT = "xhigh"
_GRADIO_CACHE_DIRNAME = ".gradio_cache"
_GRADIO_CACHE_DELETE_FREQUENCY_SECONDS = 3600
_GRADIO_CACHE_MAX_AGE_SECONDS = 86400
_MEMORY_INIT_SEED_MIN = 0
_MEMORY_INIT_SEED_MAX = 2**31 - 1


def _clear_stale_distributed_env_for_demo() -> None:
    """Avoid letting stale training env vars turn a local demo into DDP."""
    if not any((key in os.environ for key in _DISTRIBUTED_ENV_KEYS)):
        return
    if "LOCAL_RANK" in os.environ or "LOCAL_WORLD_SIZE" in os.environ:
        return
    cleared = [key for key in _DISTRIBUTED_ENV_KEYS if key in os.environ]
    for key in cleared:
        os.environ.pop(key, None)
    print("[gradio_demo] Cleared stale distributed env vars before Accelerator: " + ", ".join(cleared), flush=True)


def _entry_model_setting(entry: ModelEntry, name: str, default=None):
    """Read a runtime model setting, falling back to the composed config."""
    runtime_core = getattr(entry.model, "model", None)
    config_model = getattr(entry.config, "model", None)
    for source in (runtime_core, entry.model, config_model):
        if source is not None and hasattr(source, name):
            return getattr(source, name)
    return default


def _configured_model_setting(entry: ModelEntry, name: str, default=None):
    """Read the composed-config default before any mutable runtime override."""
    config_model = getattr(entry.config, "model", None)
    runtime_core = getattr(entry.model, "model", None)
    for source in (config_model, runtime_core, entry.model):
        if source is not None and hasattr(source, name):
            return getattr(source, name)
    return default


def _supports_memory_controls(entry: ModelEntry) -> bool:
    return _entry_model_setting(entry, "global_attention_mode") == _DUAL_ADDRESS_MODE


def _configured_recurrent_depth(entry: ModelEntry) -> int:
    if _supports_memory_controls(entry):
        return int(_configured_model_setting(entry, "recurrent_depth", 16))
    return int(_configured_model_setting(entry, "inference_steps") or _configured_model_setting(entry, "num_steps", 16))


def _demo_memory_settings(entry: ModelEntry) -> tuple[int, int]:
    """Choose Demo C/R defaults without mutating the composed configuration."""
    if _supports_memory_controls(entry):
        return _EFFORT_PRESETS[_DEFAULT_EFFORT]
    return int(_configured_model_setting(entry, "memory_capacity", 64)), _configured_recurrent_depth(entry)


def _parse_recurrent_depth(value) -> int:
    message = "Recurrent depth must be an integer between 1 and 64."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not numeric.is_integer() or not 1 <= numeric <= 64:
        raise ValueError(message)
    return int(numeric)


def _effort_for_settings(recurrent_depth, memory_capacity) -> str:
    pair = (_parse_memory_capacity(memory_capacity), _parse_recurrent_depth(recurrent_depth))
    return next((name for name, setting in _EFFORT_PRESETS.items() if setting == pair), "custom")


def _apply_demo_settings(entry: ModelEntry, recurrent_depth, memory_capacity, seed) -> None:
    if not _supports_recurrent_depth(entry):
        return
    depth = _parse_recurrent_depth(recurrent_depth)
    if _supports_memory_controls(entry):
        settings = {
            "recurrent_depth": depth,
            "memory_capacity": _parse_memory_capacity(memory_capacity),
            "memory_init_seed": _parse_memory_init_seed(seed),
        }
    else:
        settings = dict(inference_steps=depth)
    for model in (entry.model, getattr(entry.model, "model", None)):
        if model is not None:
            for key, value in settings.items():
                setattr(model, key, value)


def _parse_memory_init_seed(value) -> int:
    if isinstance(value, bool):
        raise ValueError("Random Seed must be an integer between 0 and 2^31-1.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Random Seed must be an integer between 0 and 2^31-1.") from exc
    if not numeric.is_integer():
        raise ValueError("Random Seed must be an integer between 0 and 2^31-1.")
    seed = int(numeric)
    if not _MEMORY_INIT_SEED_MIN <= seed <= _MEMORY_INIT_SEED_MAX:
        raise ValueError("Random Seed must be an integer between 0 and 2^31-1.")
    return seed


def _parse_memory_capacity(value) -> int:
    message = "Memory capacity must be one of 16, 32, 64, or 128."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not numeric.is_integer():
        raise ValueError(message)
    memory_capacity = int(numeric)
    if memory_capacity not in _MEMORY_CAPACITY_CHOICES:
        raise ValueError(message)
    return memory_capacity


EXTRA_CLI_ARGS = [
    ("--max-points", {"type": int, "default": SceneConfig.max_points, "help": "Max points (default: %(default)s)"}),
    (
        "--conf-threshold",
        {"type": float, "default": SceneConfig.confidence_percentile, "help": "Confidence percentile (default: %(default)s)"},
    ),
    ("--server-port", {"type": int, "default": 7860, "help": "Gradio server port (default: 7860)"}),
    ("--share", {"action": "store_true", "default": False, "help": "Create a public Gradio link"}),
    (
        "--default-model",
        {
            "type": str,
            "default": None,
            "metavar": "LABEL",
            "help": "Label of the dropdown entry to preselect (and pre-load at startup). Defaults to loopvim-stage4-conv-final.",
        },
    ),
    (
        "--add-model",
        {
            "action": "append",
            "default": None,
            "dest": "model_specs",
            "metavar": "LABEL:CONFIG_NAME",
            "help": "Append an entry to the model dropdown beyond DEFAULT_DEMO_MODELS. May be repeated. LABEL is shown in the UI, CONFIG_NAME is an experiment YAML name (without extension) under src/dvlt/config/experiments. The checkpoint must be pinned via trainer.ckpt_dir in that YAML.",
        },
    ),
    (
        "--offline",
        {
            "action": "store_true",
            "default": False,
            "help": "Run headlessly: process --input sequences with --models and write GLB/RRD under --output-root/<sequence_name>/. Skips Gradio launch entirely.",
        },
    ),
    (
        "--input",
        {
            "action": "append",
            "default": None,
            "dest": "inputs",
            "metavar": "PATH",
            "help": "Offline mode only. Path to a directory of images, a single image, or a video file. May be repeated; each value becomes one sequence under --output-root.",
        },
    ),
    (
        "--models",
        {
            "type": str,
            "default": None,
            "metavar": "LIST",
            "help": "Offline mode only. Comma-separated list of config names from DEFAULT_DEMO_MODELS (e.g. dvlt,vggt,pi3). Special value 'all' runs every entry in the registry.",
        },
    ),
    (
        "--output-root",
        {
            "type": str,
            "default": "demo_outputs",
            "metavar": "DIR",
            "help": "Root directory for offline outputs and interactive rendered videos (default: demo_outputs).",
        },
    ),
    (
        "--overwrite",
        {
            "action": "store_true",
            "default": False,
            "help": "Offline mode only. Re-run a (sequence, model) pair even if its .glb and .rrd already exist (default: skip).",
        },
    ),
    (
        "--frustum-scale",
        {
            "type": float,
            "default": VideoConfig.camera_frustum_scale,
            "metavar": "FRAC",
            "help": "Camera frustum size as a fraction of scene radius (default: 0.03 = 3%%). Used by the viewer, offline GLB and video. Set to 0 to disable the GLB camera overlay.",
        },
    ),
    (
        "--render-video",
        {
            "action": "store_true",
            "default": False,
            "help": "Offline mode only. Also write a combined point-cloud + RGB H.264 video.",
        },
    ),
    (
        "--video-only",
        {
            "action": "store_true",
            "default": False,
            "help": "Offline mode only. Write only the combined H.264 video, without GLB/RRD artifacts.",
        },
    ),
    (
        "--render-config",
        {
            "type": str,
            "default": None,
            "metavar": "YAML",
            "help": "Override individual video-render settings in YAML. Other fields use the Demo defaults and CLI settings.",
        },
    ),
    (
        "--save-render-bundle",
        {
            "action": "store_true",
            "default": False,
            "help": "Save an RGB-D .npz bundle for re-rendering. Disabled by default because it can be large.",
        },
    ),
    (
        "--video-target-fps",
        {
            "type": float,
            "default": 2.0,
            "metavar": "FPS",
            "help": "Offline video input sampling rate (default: 2). Use 0 to keep every source frame.",
        },
    ),
]


def _cameras_to_glb_inputs(
    predictions: dict, batch: dict, restored: Optional[RestoredInference] = None
) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | np.ndarray]:
    """Pull ``(c2ws, intrinsics, image_hw)`` numpy/python out of a predictions dict.

    Centralized so the three GLB call sites stay in sync.
    """
    cameras = restored.cameras_for_display() if restored is not None else predictions[PredictionField.CAMERAS][0]
    c2ws = to4x4(cameras.camera_to_worlds).detach().float().cpu().numpy()
    intrinsics = cameras.get_intrinsics_matrices().detach().float().cpu().numpy()
    image_hw = restored.image_sizes_hw if restored is not None else tuple(batch[DataField.IMAGES].shape[-2:])
    return (c2ws, intrinsics, image_hw)


def _restored_depth_overlays(restored: RestoredInference) -> list[np.ndarray]:
    overlays: list[np.ndarray] = []
    for image, depth, valid in zip(restored.images, restored.depths, restored.valid_masks, strict=True):
        overlay = overlay_depth_map(image, depth)
        overlay[~valid] = (image[~valid].astype(np.float32) * 0.25).astype(np.uint8)
        overlays.append(overlay)
    return overlays


def pointcloud_to_rrd(
    pts: np.ndarray,
    rgb: np.ndarray,
    predictions: dict,
    batch: dict,
    output_path: Optional[Path] = None,
    restored: Optional[RestoredInference] = None,
) -> str:
    """Export predicted point cloud and cameras to an RRD file. Returns path.

    When ``output_path`` is None (Gradio path), writes to ``tempfile.mktemp``.
    Otherwise writes to ``output_path``, creating parent directories.
    """
    if restored is not None:
        pts = restored.world_points_for_display(pts)
        cameras_pred = restored.cameras_for_display()
        blended = _restored_depth_overlays(restored)
    else:
        cameras_pred = predictions[PredictionField.CAMERAS][0]
        images_np = batch[DataField.IMAGES][0].detach().float().cpu().permute(0, 2, 3, 1).numpy()
        depths_np = predictions[PredictionField.DEPTHS][0].detach().float().cpu().numpy()
        depths_np = zero_depths_on_pad(depths_np, batch)
        blended = [overlay_depth_map(img, d) for img, d in zip(images_np, depths_np, strict=False)]
    if output_path is None:
        path = tempfile.mktemp(suffix=".rrd")
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        path = str(output_path)
    tag = output_path.stem if output_path is not None else f"gradio_demo_{time.time()}"
    visualize_scene(
        log_path=tag,
        server_address=None,
        cameras=cameras_pred,
        points=pts,
        rgb=rgb,
        images=blended,
        save_path=path,
        view_coordinates="RDF",
        max_num_points=min(len(pts), 1000000),
    )
    return path


def depth_gallery(predictions: dict, batch: dict, restored: Optional[RestoredInference] = None) -> list[np.ndarray]:
    """Return list of depth maps alpha-blended with input images for the gallery."""
    if restored is not None:
        return _restored_depth_overlays(restored)
    depths = predictions[PredictionField.DEPTHS][0].detach().float().cpu().numpy()
    depths = zero_depths_on_pad(depths, batch)
    images = batch[DataField.IMAGES][0].detach().float().cpu().permute(0, 2, 3, 1).numpy()
    return [overlay_depth_map(img, d) for img, d in zip(images, depths, strict=False)]


def _demo_render_config(max_points: int, conf_threshold: float, frustum_scale: float) -> OfflineRenderConfig:
    return OfflineRenderConfig(
        scene=SceneConfig(max_points=int(max_points), confidence_percentile=float(conf_threshold)),
        video=VideoConfig(camera_frustum_scale=float(frustum_scale)),
    )


def _offline_sequence_dir(output_root: Path, input_path: Path, seq_name: str) -> Path:
    """Keep each input's exports together, even across separate CLI invocations."""
    source = input_path.resolve()
    identity = hashlib.sha256(os.fsencode(os.path.normcase(source))).hexdigest()
    marker = f".loopvim-input-{identity}"
    name = seq_name if seq_name not in {"", ".", ".."} else source.name or "scene"
    # Keep the usual short name when available. Reserve new directories with
    # their marker already inside so simultaneous claims cannot share a name.
    for candidate in (output_root / name, output_root / f"{name}--{identity[:12]}"):
        if not candidate.exists():
            with tempfile.TemporaryDirectory(dir=output_root) as tmp:
                pending = Path(tmp) / "scene"
                pending.mkdir()
                (pending / marker).touch()
                try:
                    pending.rename(candidate)
                except OSError:
                    if not candidate.exists():
                        raise
        if (candidate / marker).is_file():
            return candidate
    raise FileExistsError(f"Output directories for {input_path} are occupied. Choose another --output-root.")


def _run_offline(
    accelerator: Accelerator,
    registry_by_config: dict[str, ModelEntry],
    model_keys: list[str],
    input_paths: list[Path],
    output_root: Path,
    max_points: int,
    conf_threshold: float,
    overwrite: bool,
    frustum_scale: float = VideoConfig.camera_frustum_scale,
    render_video: bool = False,
    video_only: bool = False,
    render_config: Optional[Path] = None,
    save_render_bundle: bool = False,
    video_target_fps: float = 2.0,
) -> None:
    """Iterate models (outer) x sequences (inner), writing GLB and RRD per pair.

    Loops models on the outside so each checkpoint is loaded once, used for
    every sequence, then unloaded before the next model. This keeps peak GPU
    memory bounded to a single model regardless of ``len(model_keys)``.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    video_config = _demo_render_config(max_points, conf_threshold, frustum_scale)
    if render_config is not None and (render_video or video_only or save_render_bundle):
        video_config = OfflineRenderConfig.from_yaml(render_config, defaults=video_config)
    sampled_video_fps = None if video_target_fps <= 0 else video_target_fps
    sequences: list[tuple[str, list[Image.Image], Optional[float], Optional[Path], Optional[np.ndarray]]] = []
    for input_path in input_paths:
        seq_name, frames = load_sequence(input_path, video_target_fps=sampled_video_fps)
        seq_name = _offline_sequence_dir(output_root, input_path, seq_name).name
        logger.info(f"[{seq_name}] {len(frames)} frame(s) from {input_path} -> {output_root / seq_name}")
        is_video = input_path.suffix.lower() in VIDEO_EXTS
        source_fps = sampled_video_fps if is_video else None
        source_video_path = input_path if is_video else None
        source_frame_indices = (
            sampled_source_frame_indices(input_path, target_fps=sampled_video_fps, sample_count=len(frames))
            if is_video
            else None
        )
        sequences.append((seq_name, frames, source_fps, source_video_path, source_frame_indices))
    for cfg_name in model_keys:
        entry = registry_by_config[cfg_name]
        try:
            entry.ensure_loaded(accelerator)
            if cfg_name in FINAL_MODELS:
                capacity, depth = _demo_memory_settings(entry)
                seed = _configured_model_setting(entry, "memory_init_seed", 0)
                _apply_demo_settings(entry, depth, capacity, seed)
            for seq_name, frames, source_fps, source_video_path, source_frame_indices in sequences:
                seq_dir = output_root / seq_name
                glb_path = seq_dir / f"{cfg_name}.glb"
                rrd_path = seq_dir / f"{cfg_name}.rrd"
                video_path = seq_dir / f"{cfg_name}_combined.mp4"
                bundle_path = seq_dir / f"{cfg_name}_render.npz"
                wants_video = render_video or video_only
                expected_paths = [video_path] if video_only else [glb_path, rrd_path]
                if wants_video and (not video_only):
                    expected_paths.append(video_path)
                if save_render_bundle:
                    expected_paths.append(bundle_path)
                if not overwrite and all((path.exists() for path in expected_paths)):
                    logger.info(f"[{seq_name}/{cfg_name}] skipping (exists). Pass --overwrite to redo.")
                    continue
                logger.info(f"[{seq_name}/{cfg_name}] running inference")
                t0 = time.time()
                profile = _preprocess_profile(entry)
                batch = preprocess_images(
                    frames,
                    entry.img_size,
                    entry.patch_size,
                    accelerator.device,
                    profile=profile,
                )
                with torch.no_grad(), accelerator.autocast():
                    predictions = entry.model.predict(batch, accelerator)
                restored = (
                    restore_inference_outputs(frames, batch, predictions) if profile == "dvlt_landscape" else None
                )
                if not video_only:
                    pts, rgb = build_pointcloud(
                        predictions, batch, int(max_points), conf_threshold, SPATIAL_PERCENTILE_DEFAULT
                    )
                    c2ws, intrinsics, image_hw = _cameras_to_glb_inputs(predictions, batch, restored)
                    display_pts = restored.world_points_for_display(pts) if restored is not None else pts
                    pointcloud_to_glb(
                        display_pts,
                        rgb,
                        output_path=glb_path,
                        name=f"{seq_name}_{cfg_name}",
                        cameras_c2w=c2ws,
                        intrinsics=intrinsics,
                        image_hw=image_hw,
                        frustum_frac=frustum_scale,
                    )
                    pointcloud_to_rrd(pts, rgb, predictions, batch, output_path=rrd_path, restored=restored)
                if wants_video or save_render_bundle:
                    non_sky = _cached_non_sky_masks_for_render(batch, restored) if video_config.scene.mask_sky else None
                    sequence_options = dict(
                        source_fps=source_fps, source_frame_indices=source_frame_indices, non_sky_masks=non_sky
                    )
                    render_sequence = (
                        RenderSequence.from_restored(restored, **sequence_options)
                        if restored is not None
                        else RenderSequence.from_predictions(predictions, batch, **sequence_options)
                    )
                    if save_render_bundle:
                        render_sequence.save(bundle_path)
                    if wants_video:
                        render_offline_video(
                            render_sequence, video_path, video_config, rgb_video_path=source_video_path
                        )
                del predictions, batch, restored
                if not video_only:
                    del pts, rgb
                if wants_video or save_render_bundle:
                    del render_sequence
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info(
                    f"[{seq_name}/{cfg_name}] wrote {[path.name for path in expected_paths]} ({time.time() - t0:.1f}s)"
                )
        finally:
            entry.unload()


def _frames_to_gallery(frames: list[Image.Image]) -> list[tuple[np.ndarray, str]]:
    """Format PIL frames as (image, caption) tuples for a gr.Gallery."""
    out: list[tuple[np.ndarray, str]] = []
    for i, img in enumerate(frames):
        caption = f"#{i} (ref)" if i == 0 else f"#{i}"
        out.append((np.array(ImageOps.exif_transpose(img).convert("RGB")), caption))
    return out


def _load_files_to_frames(files: list[str], video_target_fps: float = 2.0) -> list[Image.Image]:
    """Expand a list of upload paths (images and/or videos) into PIL frames."""
    frames: list[Image.Image] = []
    for f in files:
        _, fs = load_sequence(f, video_target_fps=video_target_fps)
        frames.extend(fs)
    return frames


def _safe_output_component(value: str) -> str:
    """Return a stable filesystem-safe component for interactive outputs."""
    component = re.sub("[^A-Za-z0-9._-]+", "_", value).strip("._")
    return component or "render"


def _cached_non_sky_masks_for_render(batch: dict, restored: Optional[RestoredInference]) -> np.ndarray:
    """Reuse the preview's model-space sky mask in the renderer's raster coordinates."""
    model_masks = get_or_compute_non_sky_mask(batch)
    if restored is None:
        return model_masks.copy()
    if len(restored.transforms) != len(model_masks):
        raise ValueError(
            f"sky-mask count {len(model_masks)} does not match restored frame count {len(restored.transforms)}"
        )
    restored_masks = []
    for model_mask, transform in zip(model_masks, restored.transforms, strict=True):
        restored_mask, observed = restore_spatial_field(model_mask.astype(np.float32), transform, mode="nearest")
        restored_masks.append((restored_mask > 0.5) & observed)
    shapes = {mask.shape for mask in restored_masks}
    if len(shapes) != 1:
        raise ValueError(f"offline rendering requires uniform restored sky-mask shapes, got {sorted(shapes)}")
    return np.stack(restored_masks)


def _sequence_in_source_order(
    sequence: RenderSequence, frame_order: np.ndarray, *, source_fps: float, source_frame_indices: np.ndarray
) -> RenderSequence:
    """Undo interactive reference rotation while preserving its world gauge."""
    frame_order = np.asarray(frame_order, dtype=np.int64)
    if frame_order.shape != (sequence.num_frames,) or not np.array_equal(
        np.sort(frame_order), np.arange(sequence.num_frames)
    ):
        raise ValueError("interactive frame order must be a permutation of the render sequence")
    source_frame_indices = np.asarray(source_frame_indices, dtype=np.int64)
    if source_frame_indices.shape != (sequence.num_frames,):
        raise ValueError(
            f"source frame indices must have shape ({sequence.num_frames},), got {source_frame_indices.shape}"
        )
    source_order = np.argsort(frame_order)
    return RenderSequence(
        images=sequence.images[source_order],
        depths=sequence.depths[source_order],
        camera_to_worlds=sequence.camera_to_worlds[source_order],
        intrinsics=sequence.intrinsics[source_order],
        valid_masks=sequence.valid_masks[source_order],
        non_sky_masks=sequence.non_sky_masks[source_order] if sequence.non_sky_masks is not None else None,
        confidence=sequence.confidence[source_order] if sequence.confidence is not None else None,
        keyframes=sequence.keyframes[source_order] if sequence.keyframes is not None else None,
        source_fps=source_fps,
        source_frame_indices=source_frame_indices,
    )


def build_app(
    accelerator: Accelerator,
    registry: dict[str, ModelEntry],
    default_label: str,
    default_max_points: int = SceneConfig.max_points,
    default_conf_threshold: float = SceneConfig.confidence_percentile,
    default_frustum_scale: float = VideoConfig.camera_frustum_scale,
    render_output_root: str | Path = "demo_outputs",
    gradio_temp_dir: Optional[str | Path] = None,
):
    """Build the final-method Demo with shared input, export and rendering paths."""
    if default_label not in registry:
        raise ValueError(f"Unknown default model: {default_label}")
    default_entry = registry[default_label]
    default_capacity, default_depth = _demo_memory_settings(default_entry)
    render_output_root = Path(render_output_root).expanduser().resolve()
    gradio_temp_dir = Path(gradio_temp_dir or os.environ.get("GRADIO_TEMP_DIR") or render_output_root / ".gradio_cache")
    gradio_temp_dir.mkdir(parents=True, exist_ok=True)
    render_defaults = OfflineRenderConfig()
    state = {"active_label": default_label, "all_points": False, "frames": [], "pose_source": "raymap"}

    def _invalidate_inference() -> None:
        for k in ("model_predictions", "predictions", "batch", "restored", "pts", "rgb", "render_video_path"):
            state.pop(k, None)

    def _export_glb(pts: np.ndarray, rgb: np.ndarray, frustum_scale_pct: float) -> str:
        """Wrap pointcloud_to_glb so the two handlers stay in sync."""
        restored = state.get("restored")
        c2ws, intrinsics, image_hw = _cameras_to_glb_inputs(state["predictions"], state["batch"], restored)
        display_pts = restored.world_points_for_display(pts) if restored is not None else pts
        return pointcloud_to_glb(
            display_pts,
            rgb,
            output_path=_temporary_export_path(".glb"),
            cameras_c2w=c2ws,
            intrinsics=intrinsics,
            image_hw=image_hw,
            frustum_frac=float(frustum_scale_pct) / 100.0,
        )

    def _temporary_export_path(suffix: str) -> Path:
        """Reserve one export path inside Gradio's configured cache."""
        fd, path = tempfile.mkstemp(suffix=suffix, dir=gradio_temp_dir)
        os.close(fd)
        return Path(path)

    def _effective_max_points(max_pts) -> int:
        """Resolve the shared Max Points slider and All Points override."""
        return 0 if state.get("all_points", False) else int(max_pts)

    def _on_all_points_change(enabled: bool):
        state["all_points"] = bool(enabled)
        state.pop("render_video_path", None)
        return gr.update(interactive=not enabled)

    def _update_viz(max_pts, conf_thresh, frustum_scale_pct):
        if "predictions" not in state:
            raise gr.Error("Run inference first.")
        pts, rgb = build_pointcloud(
            state["predictions"],
            state["batch"],
            _effective_max_points(max_pts),
            conf_thresh,
            SPATIAL_PERCENTILE_DEFAULT,
        )
        state["pts"] = pts
        state["rgb"] = rgb
        if not len(pts):
            gr.Warning("No valid 3D points remain after filtering. Try other input images.")
            return (None, None)
        glb_path = _export_glb(pts, rgb, frustum_scale_pct)
        rrd_path = pointcloud_to_rrd(
            pts,
            rgb,
            state["predictions"],
            state["batch"],
            output_path=_temporary_export_path(".rrd"),
            restored=state.get("restored"),
        )
        return (glb_path, rrd_path)

    def _render_ready_update():
        state.pop("render_video_path", None)
        if "predictions" not in state:
            return (gr.update(value=None), "Run inference before generating a video.", gr.update(interactive=False))
        if state.get("source_video_path") is None:
            return (
                gr.update(value=None),
                "Interactive video export requires exactly one uploaded video with valid FPS metadata.",
                gr.update(interactive=False),
            )
        return (
            gr.update(value=None),
            "Ready. Rendering reuses the current inference; choose the playback timeline below.",
            gr.update(interactive=True),
        )

    def _render_parameters_changed():
        state.pop("render_video_path", None)
        ready = "predictions" in state and state.get("source_video_path") is not None
        status = (
            "Render settings changed. Click Generate Render Video."
            if ready
            else "Run inference on one uploaded video before generating a video."
        )
        return (gr.update(value=None), status, gr.update(interactive=ready))

    def _render_video(
        render_timeline,
        mask_sky,
        camera_mode,
        point_size,
        show_camera_path,
        camera_frustum_count,
        follow_scale_frames,
        follow_back_offset,
        follow_up_offset,
        follow_look_offset,
        max_pts,
        conf_thresh,
        frustum_scale_pct,
        video_target_fps,
        progress=gr.Progress(),
    ):
        if "predictions" not in state:
            raise gr.Error("Run inference before generating a video.")
        source_video_path = state.get("source_video_path")
        source_frame_indices = state.get("source_frame_indices")
        if source_video_path is None or source_frame_indices is None:
            raise gr.Error("Interactive video export requires exactly one uploaded video with valid FPS metadata.")
        sampled_fps = float(state.get("video_target_fps", 2.0))
        if float(video_target_fps) != sampled_fps:
            raise gr.Error("Sampling FPS changed. Wait for the frames to reload, then run inference again.")
        try:
            progress(0, desc="Preparing render sequence")
            restored = state.get("restored")
            non_sky_masks = _cached_non_sky_masks_for_render(state["batch"], restored) if bool(mask_sky) else None
            sequence = (
                RenderSequence.from_restored(restored, non_sky_masks=non_sky_masks)
                if restored is not None
                else RenderSequence.from_predictions(state["predictions"], state["batch"], non_sky_masks=non_sky_masks)
            )
            sequence = _sequence_in_source_order(
                sequence,
                np.asarray(state.get("frame_order", np.arange(sequence.num_frames))),
                source_fps=sampled_fps,
                source_frame_indices=np.asarray(source_frame_indices),
            )
            render_config = _demo_render_config(
                _effective_max_points(max_pts), conf_thresh, float(frustum_scale_pct) / 100.0
            )
            render_config.scene.mask_sky = bool(mask_sky)
            render_config.camera.mode = str(camera_mode)
            render_config.camera.follow_scale_frames = int(follow_scale_frames)
            render_config.camera.back_offset = float(follow_back_offset)
            render_config.camera.up_offset = float(follow_up_offset)
            render_config.camera.look_offset = float(follow_look_offset)
            render_config.video.point_size = float(point_size)
            render_config.video.timeline = str(render_timeline)
            render_config.video.show_camera_path = bool(show_camera_path)
            frustum_count = int(camera_frustum_count)
            render_config.video.camera_frustum_count = None if frustum_count == 0 else frustum_count
            render_config.validate()
            label = state["active_label"]
            entry = registry[label]
            model_name = entry.config_name or label
            source_name = _safe_output_component(Path(source_video_path).stem)
            model_name = _safe_output_component(model_name)
            fps_name = f"{sampled_fps:g}".replace(".", "p")
            timeline_suffix = "" if render_timeline == "source" else "_sampled30fps"
            pose_source_suffix = "_pose-camera-head" if state.get("pose_source") == _CAMERA_HEAD_POSE_SOURCE else ""
            output_path = (
                render_output_root
                / source_name
                / f"{model_name}{pose_source_suffix}_{camera_mode}_{fps_name}fps{timeline_suffix}_combined.mp4"
            )
            started = time.perf_counter()
            result = render_offline_video(
                sequence,
                output_path,
                render_config,
                progress=lambda done, total: progress((done, total), desc="Rendering point cloud + RGB", unit="frames"),
                rgb_video_path=source_video_path,
            )
        except gr.Error:
            raise
        except Exception as exc:
            logger.exception("Interactive video rendering failed: %s", exc)
            raise gr.Error(f"Video rendering failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        state["render_video_path"] = result
        size_mb = result.stat().st_size / 1024**2
        return (str(result), f"Saved `{result}` ({size_mb:.1f} MiB) in {elapsed:.1f} seconds.")

    def _clear():
        _invalidate_inference()
        return (None, None, None)

    def _on_effort_change(effort):
        if effort == "custom":
            return (gr.skip(), gr.skip(), *_clear())
        if effort not in _EFFORT_PRESETS:
            raise gr.Error("Choose a listed inference effort.")
        capacity, depth = _EFFORT_PRESETS[effort]
        return (depth, capacity, *_clear())

    def _on_memory_controls_change(recurrent_depth, memory_capacity):
        if not _supports_memory_controls(registry[state["active_label"]]):
            return (gr.skip(), *_clear())
        try:
            effort = _effort_for_settings(recurrent_depth, memory_capacity)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return (effort, *_clear())

    def _settings(entry):
        is_dvlt = _supports_recurrent_depth(entry)
        is_final = _supports_memory_controls(entry)
        count, depth = _demo_memory_settings(entry)
        seed = _configured_model_setting(entry, "memory_init_seed", 0)
        return (
            gr.update(value=_DEFAULT_EFFORT, visible=is_final),
            gr.update(value=int(depth), visible=is_dvlt),
            gr.update(value=int(count), visible=is_final),
            gr.update(value=int(seed), visible=is_final),
        )

    def _on_model_change(label):
        if label not in registry:
            raise gr.Error(f"Unknown model: {label}")
        _invalidate_inference()
        for other_label, other in registry.items():
            if other_label != label:
                other.unload()
        state["active_label"] = label
        entry = registry[label]
        entry.ensure_loaded(accelerator)
        return (f"Loaded {label}", None, None, None, *_settings(entry))

    def _load_files(files, video_target_fps=2):
        _invalidate_inference()
        state.update(
            selected_idx=None,
            source_video_path=None,
            source_frame_indices=None,
            video_target_fps=float(video_target_fps),
        )
        paths = [str(path) for path in files or []]
        video = Path(paths[0]) if len(paths) == 1 and Path(paths[0]).suffix.lower() in VIDEO_EXTS else None
        try:
            frames = _load_files_to_frames(paths, float(video_target_fps)) if paths else []
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        state["frames"] = frames
        state["frame_order"] = np.arange(len(frames), dtype=np.int64)
        status = f"Loaded {len(frames)} frame(s). Reference is #0."
        if video is not None:
            try:
                state["source_frame_indices"] = sampled_source_frame_indices(
                    video, target_fps=float(video_target_fps), sample_count=len(frames)
                )
                state["source_video_path"] = video
            except ValueError as exc:
                status += f" Video export unavailable: {exc}"
        return (_frames_to_gallery(frames), status, None, None, None)

    def _on_select(evt: gr.SelectData):
        state["selected_idx"] = int(evt.index)
        return f"Selected frame #{int(evt.index)}."

    def _set_reference():
        frames = state["frames"]
        idx = state.get("selected_idx")
        if not frames or idx is None:
            raise gr.Error("Upload inputs and select a frame first.")
        if not 0 <= idx < len(frames):
            raise gr.Error("The selected frame is no longer available.")
        frames = frames[idx:] + frames[:idx]
        order = state["frame_order"]
        state["frame_order"] = np.concatenate([order[idx:], order[:idx]])
        state["frames"] = frames
        state["selected_idx"] = 0
        _invalidate_inference()
        return (
            _frames_to_gallery(frames),
            "Reference updated; video export keeps chronological order.",
            None,
            None,
            None,
        )

    def _run(max_pts, conf_thresh, frustum_scale_pct, recurrent_depth, memory_capacity, seed):
        frames = state["frames"]
        if not frames:
            raise gr.Error("Upload at least one image or video.")
        entry = registry[state["active_label"]]
        entry.ensure_loaded(accelerator)
        try:
            _apply_demo_settings(entry, recurrent_depth, memory_capacity, seed)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        profile = _preprocess_profile(entry)
        batch = preprocess_images(frames, entry.img_size, entry.patch_size, accelerator.device, profile=profile)
        with torch.no_grad(), accelerator.autocast():
            predictions = entry.model.predict(batch, accelerator)
        restored = restore_inference_outputs(frames, batch, predictions) if profile == "dvlt_landscape" else None
        state.update(predictions=predictions, batch=batch, restored=restored)
        glb, rrd = _update_viz(max_pts, conf_thresh, frustum_scale_pct)
        return (glb, rrd, depth_gallery(predictions, batch, restored))

    with gr.Blocks(
        title="LoopViM 3D Demo", delete_cache=(_GRADIO_CACHE_DELETE_FREQUENCY_SECONDS, _GRADIO_CACHE_MAX_AGE_SECONDS)
    ) as demo:
        gr.Markdown("# LoopViM 3D Demo")
        gr.Markdown(
            "Upload images or a video, select a model, and run inference. Select a frame to set the reconstruction reference. Download GLB from the 3D viewer or RRD below."
        )
        with gr.Row():
            with gr.Column(scale=1):
                model_dropdown = gr.Dropdown(choices=list(registry), value=default_label, label="Model")
                model_status = gr.Markdown(f"Loaded {default_label}")
                file_input = gr.File(
                    label="Images or Videos",
                    file_count="multiple",
                    file_types=["image", "video", ".gif"],
                    type="filepath",
                )
                video_target_fps_slider = gr.Slider(1, 30, value=2, step=1, label="Video Sampling FPS")
                effort_control = gr.Radio(
                    choices=[*_EFFORT_PRESETS, "custom"],
                    value=_DEFAULT_EFFORT,
                    label="Reasoning Effort",
                    visible=_supports_memory_controls(default_entry),
                )
                with gr.Row():
                    recurrent_depth_control = gr.Dropdown(
                        choices=list(_RECURRENT_DEPTH_CHOICES),
                        value=default_depth,
                        allow_custom_value=True,
                        label="Recurrent Depth (R)",
                        visible=_supports_recurrent_depth(default_entry),
                    )
                    memory_capacity_control = gr.Dropdown(
                        choices=list(_MEMORY_CAPACITY_CHOICES),
                        value=default_capacity,
                        label="Memory Capacity (C)",
                        visible=_supports_memory_controls(default_entry),
                    )
                seed_control = gr.Number(
                    value=int(_configured_model_setting(default_entry, "memory_init_seed", 0)),
                    precision=0,
                    minimum=0,
                    maximum=2**31 - 1,
                    label="Sampling Seed",
                    visible=_supports_memory_controls(default_entry),
                )
                max_pts_slider = gr.Slider(1000, 2000000, value=default_max_points, step=1000, label="Max Points")
                all_points_checkbox = gr.Checkbox(False, label="All Points")
                conf_slider = gr.Slider(
                    0, 100, value=default_conf_threshold, step=0.5, label="Confidence Threshold (percentile)"
                )
                frustum_scale_slider = gr.Slider(
                    0,
                    5,
                    value=float(default_frustum_scale) * 100,
                    step=0.01,
                    label="Camera Frustum Size (% of scene radius)",
                )
                run_btn = gr.Button("Run Inference", variant="primary")
                update_btn = gr.Button("Update Visualization")
                rrd_download = gr.File(label="Download RRD", interactive=False)
            with gr.Column(scale=3):
                model3d_output = gr.Model3D(label="3D Point Cloud", height=560)
                image_gallery_output = gr.Gallery(
                    label="Input Frames (#0 is reference)", columns=4, height=320, object_fit="contain"
                )
                selection_status = gr.Markdown("No frames loaded.")
                set_ref_btn = gr.Button("Set selected as reference")
                depth_gallery_output = gr.Gallery(label="Depth Maps", columns=4, height=320, object_fit="contain")
        with gr.Accordion("Render Video", open=False):
            gr.Markdown(
                "Generate one combined H.264 video from the current cached inference. Original Timeline keeps the uploaded video's native FPS and duration. Sampled Frames at 30 FPS emits one RGB/point-cloud frame per reconstruction sample, so lower sampling rates produce a shorter, accelerated visualization."
            )
            with gr.Row():
                render_timeline = gr.Dropdown(
                    choices=[("Original RGB Timeline", "source"), ("Sampled Frames at 30 FPS", "sampled")],
                    value=render_defaults.video.timeline,
                    label="Playback Timeline",
                    info="Rendering-only choice; changing it does not rerun inference.",
                )
                render_camera_mode = gr.Dropdown(
                    choices=["birdeye", "follow", "source"], value=render_defaults.camera.mode, label="Render Camera"
                )
                render_point_size = gr.Slider(
                    0.5, 5.0, value=render_defaults.video.point_size, step=0.1, label="Rendered Point Size"
                )
                render_mask_sky = gr.Checkbox(
                    value=render_defaults.scene.mask_sky, label="Mask Sky",
                    info="Reuses the sky mask already computed for the 3D preview.",
                )
                render_camera_path = gr.Checkbox(
                    value=render_defaults.video.show_camera_path,
                    label="Show all progressive camera frustums (time gradient)",
                )
                render_camera_frustum_count = gr.Slider(
                    minimum=0,
                    maximum=1000,
                    value=render_defaults.video.camera_frustum_count or 0,
                    step=1,
                    precision=0,
                    label="Recent Camera Frustum Limit (0 = all)",
                    info="Limits rendering only; changing it does not rerun inference.",
                )
            with gr.Accordion("Follow Camera Settings", open=False):
                gr.Markdown(
                    "Used only by follow mode. Local scale avoids excessive offsets on long relative-scale paths."
                )
                with gr.Row():
                    render_follow_scale_frames = gr.Slider(
                        minimum=0,
                        maximum=1000,
                        value=render_defaults.camera.follow_scale_frames,
                        step=1,
                        precision=0,
                        label="Follow Scale Frames (0 = full path)",
                    )
                    render_follow_back_offset = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=render_defaults.camera.back_offset,
                        step=0.01,
                        label="Follow Back Offset",
                    )
                    render_follow_up_offset = gr.Slider(
                        minimum=0.0,
                        maximum=0.5,
                        value=render_defaults.camera.up_offset,
                        step=0.01,
                        label="Follow Up Offset",
                    )
                    render_follow_look_offset = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=render_defaults.camera.look_offset,
                        step=0.01,
                        label="Follow Look-Ahead Offset",
                    )
            gr.Markdown(
                "Uses the current Max Points, Confidence Threshold, and Camera Frustum Size. Output is fixed to a 1280×720 render panel, CRF 18.5, preset medium, and no audio."
            )
            render_video_btn = gr.Button("Generate Render Video", variant="primary", interactive=False)
            render_video_status = gr.Markdown("Run inference on one uploaded video before generating a video.")
            render_video_output = gr.Video(
                label="Rendered Point Cloud + RGB",
                format="mp4",
                interactive=False,
                include_audio=False,
                buttons=["download", "fullscreen"],
            )
        prediction_outputs = [model3d_output, rrd_download, depth_gallery_output]
        render_state_outputs = [render_video_output, render_video_status, render_video_btn]
        gpu_args = dict(concurrency_id="dvlt_gpu", concurrency_limit=1)
        event = model_dropdown.change(
            fn=_on_model_change,
            inputs=[model_dropdown],
            outputs=[
                model_status,
                *prediction_outputs,
                effort_control,
                recurrent_depth_control,
                memory_capacity_control,
                seed_control,
            ],
            **gpu_args,
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        event = effort_control.input(
            fn=_on_effort_change,
            inputs=[effort_control],
            outputs=[recurrent_depth_control, memory_capacity_control, *prediction_outputs],
            **gpu_args,
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        event = gr.on(
            triggers=[recurrent_depth_control.input, memory_capacity_control.input],
            fn=_on_memory_controls_change,
            inputs=[recurrent_depth_control, memory_capacity_control],
            outputs=[effort_control, *prediction_outputs],
            **gpu_args,
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        for trigger in (file_input.change, video_target_fps_slider.release):
            event = trigger(
                fn=_load_files,
                inputs=[file_input, video_target_fps_slider],
                outputs=[image_gallery_output, selection_status, *prediction_outputs],
                **gpu_args,
            )
            event.then(fn=_render_ready_update, outputs=render_state_outputs)
        image_gallery_output.select(fn=_on_select, outputs=[selection_status])
        event = set_ref_btn.click(
            fn=_set_reference, outputs=[image_gallery_output, selection_status, *prediction_outputs], **gpu_args
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        event = run_btn.click(
            fn=_run,
            inputs=[
                max_pts_slider,
                conf_slider,
                frustum_scale_slider,
                recurrent_depth_control,
                memory_capacity_control,
                seed_control,
            ],
            outputs=prediction_outputs,
            **gpu_args,
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        event = seed_control.input(
            fn=_clear,
            outputs=prediction_outputs,
            **gpu_args,
        )
        event.then(fn=_render_ready_update, outputs=render_state_outputs)
        event = update_btn.click(
            fn=_update_viz,
            inputs=[max_pts_slider, conf_slider, frustum_scale_slider],
            outputs=[model3d_output, rrd_download],
            **gpu_args,
        )
        event.then(fn=_render_parameters_changed, outputs=render_state_outputs)
        event = all_points_checkbox.change(
            fn=_on_all_points_change, inputs=[all_points_checkbox], outputs=[max_pts_slider]
        )
        event.then(fn=_render_parameters_changed, outputs=render_state_outputs)
        render_video_btn.click(
            fn=_render_video,
            inputs=[
                render_timeline,
                render_mask_sky,
                render_camera_mode,
                render_point_size,
                render_camera_path,
                render_camera_frustum_count,
                render_follow_scale_frames,
                render_follow_back_offset,
                render_follow_up_offset,
                render_follow_look_offset,
                max_pts_slider,
                conf_slider,
                frustum_scale_slider,
                video_target_fps_slider,
            ],
            outputs=[render_video_output, render_video_status],
            **gpu_args,
        )
        for control in [
            render_timeline,
            render_mask_sky,
            render_camera_mode,
            render_point_size,
            render_camera_path,
            render_camera_frustum_count,
            render_follow_scale_frames,
            render_follow_back_offset,
            render_follow_up_offset,
            render_follow_look_offset,
            max_pts_slider,
            conf_slider,
            frustum_scale_slider,
        ]:
            control.change(fn=_render_parameters_changed, outputs=render_state_outputs)
    return demo


register_configs()


def _prepare_gradio_temp_dir(output_root: str | Path) -> Path:
    """Route interactive Gradio cache files away from the system temp disk."""
    configured = os.environ.get("GRADIO_TEMP_DIR")
    if configured:
        temp_dir = Path(configured).expanduser().resolve()
    else:
        temp_dir = Path(output_root).expanduser().resolve() / _GRADIO_CACHE_DIRNAME
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = str(temp_dir)
    return temp_dir


@cli(config_path="../config/experiments", config_name="dvlt", version_base=None, extra_args=EXTRA_CLI_ARGS)
def main(
    config,
    *,
    max_points: int,
    conf_threshold: float,
    server_port: int,
    share: bool,
    default_model: Optional[str] = None,
    model_specs: Optional[list[str]] = None,
    offline: bool = False,
    inputs: Optional[list[str]] = None,
    models: Optional[str] = None,
    output_root: str = "demo_outputs",
    overwrite: bool = False,
    frustum_scale: float = VideoConfig.camera_frustum_scale,
    render_video: bool = False,
    video_only: bool = False,
    render_config: Optional[str] = None,
    save_render_bundle: bool = False,
    video_target_fps: float = 2.0,
):
    """Launch Gradio demo, or run headless when ``--offline`` is set."""
    _clear_stale_distributed_env_for_demo()
    accelerator = Accelerator(mixed_precision=config.trainer.mixed_precision)
    logging.basicConfig(
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO
    )
    logger.info(f"Using device: {accelerator.device}")
    logger.info(f"Mixed precision: {config.trainer.mixed_precision}")
    registry: dict[str, ModelEntry] = {}
    for label, cfg_name in DEFAULT_DEMO_MODELS:
        registry[label] = ModelEntry(label=label, config_name=cfg_name)
    for spec in model_specs or []:
        label, cfg_name = parse_model_spec(spec)
        if label in registry:
            raise ValueError(f"Duplicate model label in --add-model: {label!r}")
        logger.info(f"Registering extra model entry '{label}' (config={cfg_name})")
        registry[label] = ModelEntry(label=label, config_name=cfg_name)
    if offline:
        if not inputs:
            raise ValueError("--offline requires at least one --input PATH.")
        if not models:
            raise ValueError("--offline requires --models LIST (comma-separated config names, or 'all').")
        if video_target_fps < 0:
            raise ValueError("--video-target-fps must be non-negative; use 0 to keep every frame.")
        render_config_path = Path(render_config).expanduser().resolve() if render_config is not None else None
        if render_config_path is not None and (not render_config_path.is_file()):
            raise FileNotFoundError(f"offline render config does not exist: {render_config_path}")
        by_config: dict[str, ModelEntry] = {
            entry.config_name: entry for entry in registry.values() if entry.config_name
        }
        if models.strip().lower() == "all":
            model_keys = list(by_config)
        else:
            requested = [m.strip() for m in models.split(",") if m.strip()]
            unknown = [m for m in requested if m not in by_config]
            if unknown:
                raise ValueError(f"--models contains unknown config name(s) {unknown}. Available: {sorted(by_config)}")
            model_keys = requested
        input_paths = [Path(p).expanduser().resolve() for p in inputs]
        out_root = Path(output_root).expanduser().resolve()
        logger.info(f"Offline mode: {len(input_paths)} sequence(s) x {len(model_keys)} model(s) -> {out_root}")
        _run_offline(
            accelerator=accelerator,
            registry_by_config=by_config,
            model_keys=model_keys,
            input_paths=input_paths,
            output_root=out_root,
            max_points=max_points,
            conf_threshold=conf_threshold,
            overwrite=overwrite,
            frustum_scale=frustum_scale,
            render_video=render_video,
            video_only=video_only,
            render_config=render_config_path,
            save_render_bundle=save_render_bundle,
            video_target_fps=video_target_fps,
        )
        return
    if default_model is not None:
        if default_model not in registry:
            raise ValueError(
                f"--default-model {default_model!r} not in registry. Available labels: {list(registry.keys())}"
            )
        default_label = default_model
    else:
        default_label = "loopvim-stage4-conv-final"
    render_output_root = Path(output_root).expanduser().resolve()
    gradio_temp_dir = _prepare_gradio_temp_dir(render_output_root)
    logger.info(f"Gradio cache and temporary exports: {gradio_temp_dir}")
    logger.info(f"Pre-loading default model '{default_label}'")
    registry[default_label].ensure_loaded(accelerator)
    logger.info(
        f"Launching Gradio on port {server_port} (share={share}) with {len(registry)} model(s): {list(registry.keys())}"
    )
    demo = build_app(
        accelerator,
        registry=registry,
        default_label=default_label,
        default_max_points=max_points,
        default_conf_threshold=conf_threshold,
        default_frustum_scale=frustum_scale,
        render_output_root=render_output_root,
        gradio_temp_dir=gradio_temp_dir,
    )
    demo.launch(server_port=server_port, share=share)


if __name__ == "__main__":
    main()
