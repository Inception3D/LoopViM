"""Dense images-only evaluation on an immutable multi-view sample manifest."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .metrics import (
    METRICS,
    calculate_auc_np,
    evaluate_ate,
    get_all_info_for_metric_computation,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)
from .models import load_model


def batch_metrics(batch, predictions):
    """Return the original six MapAnything metrics per multi-view sample."""
    gt, pred, masks = get_all_info_for_metric_computation(batch, predictions)
    records = []
    for index in range(batch[0]["img"].shape[0]):
        point_error, point_inlier, depth_error, depth_inlier = [], [], [], []
        gt_poses, pred_poses = [], []
        for view in range(len(batch)):
            mask = masks[view][index].numpy()
            if not mask.any():
                raise ValueError(f"Sample {index}, view {view} has no valid depth pixels")
            gt_points, pred_points = gt["pts3d"][view][index].numpy(), pred["pts3d"][view][index].numpy()
            gt_depth, pred_depth = gt["z_depths"][view][index].numpy(), pred["z_depths"][view][index].numpy()
            point_error.append(m_rel_ae(gt_points, pred_points, mask=mask))
            point_inlier.append(thresh_inliers(gt_points, pred_points, thresh=1.03, mask=mask))
            depth_error.append(m_rel_ae(gt_depth, pred_depth, mask=mask))
            depth_inlier.append(thresh_inliers(gt_depth, pred_depth, thresh=1.03, mask=mask))
            gt_poses.append(gt["poses"][view][index])
            pred_poses.append(pred["poses"][view][index])
        ate = evaluate_ate(gt_traj=gt_poses, est_traj=pred_poses)
        gt_poses, pred_poses = torch.stack(gt_poses), torch.stack(pred_poses)
        rotation_error, translation_error = se3_to_relative_pose_error(
            pred_se3=pred_poses, gt_se3=gt_poses, num_frames=len(batch)
        )
        auc, _ = calculate_auc_np(rotation_error.cpu().numpy(), translation_error.cpu().numpy(), max_threshold=5)
        record = dict(
            pointmaps_abs_rel=float(np.mean(point_error)),
            pose_ate_rmse=float(ate),
            z_depth_abs_rel=float(np.mean(depth_error)),
            pointmaps_inlier_thres_103=float(np.mean(point_inlier)),
            pose_auc_5=float(auc * 100),
            z_depth_inlier_thres_103=float(np.mean(depth_inlier)),
        )
        if not all(math.isfinite(value) for value in record.values()):
            raise ValueError(f"Non-finite evaluation metrics: {record}")
        records.append(record)
    return records


def aggregate_samples(samples):
    """Average samples within each dataset; never pool different datasets."""
    if not samples:
        raise ValueError("No evaluated samples")
    scene_values = {}
    for sample in samples:
        for metric in METRICS:
            if not math.isfinite(sample["metrics"][metric]):
                raise ValueError(f"Non-finite {metric}")
        scene_values.setdefault(sample["scene"], []).append(sample["metrics"])
    per_scene = {
        scene: {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}
        for scene, rows in scene_values.items()
    }
    # The protocol supplies exactly ten samples per scene. Preserve the original
    # benchmark's concatenation order and sample mean (also an equal scene mean).
    ordered = [row for rows in scene_values.values() for row in rows]
    return {metric: float(np.mean([row[metric] for row in ordered])) for metric in METRICS}, per_scene


def validate_predictions(predictions, view_count):
    if len(predictions) != view_count:
        raise ValueError("Prediction count differs from input view count")
    for index, prediction in enumerate(predictions):
        for field in ("pts3d", "pts3d_cam", "ray_directions", "depth_along_ray", "cam_trans", "cam_quats"):
            tensor = prediction[field]
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite prediction: view={index}, field={field}")


def run_task(
    spec,
    sample_manifest,
    data_root,
    output,
    views,
    dataset_id,
    batch_size,
    num_workers,
    seed=0,
    max_samples=None,
    device="cuda",
):
    """Evaluate a single model/view-count/dataset task, failing on bad samples.

    ``max_samples`` is reserved for a separately labelled smoke test. Formal
    results always cover the complete pinned sample list. ``output=None`` lets
    the coordinator add run identity before its own atomic write.
    """
    from .data import make_dataset

    # Hundreds of view tensors per batch otherwise exhaust worker file handles.
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    if device.startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This benchmark protocol requires BF16 support")
    dataset = make_dataset(sample_manifest, dataset_id, views, spec["resolution"], spec["data_norm_type"], data_root)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        dataset = torch.utils.data.Subset(dataset, range(min(max_samples, len(dataset))))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
    )
    model = load_model(spec, device=device)
    samples = []
    started = time.perf_counter()
    print(
        f"Loaded {spec['id']}; dataset={dataset_id}, views={views}, samples={len(dataset)}, "
        f"batch_size={batch_size}, workers={num_workers}",
        flush=True,
    )
    with torch.inference_mode():
        for batch in loader:
            scenes = list(batch[0]["label"])
            sample_ids = list(batch[0]["sample_id"])
            frame_ids = [list(view["frame_id"]) for view in batch]
            # Preserve the original benchmark's tensors and images-only schema.
            ignore = {"depthmap", "idx", "true_shape", "rng"}
            for view in batch:
                for name, value in view.items():
                    if torch.is_tensor(value) and name not in ignore:
                        view[name] = value.to(device, non_blocking=True)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                predictions = model(batch, **spec.get("inference_kwargs", {}))
            validate_predictions(predictions, views)
            values = batch_metrics(batch, predictions)
            for index, metrics in enumerate(values):
                samples.append(
                    dict(
                        sample_id=sample_ids[index],
                        scene=scenes[index],
                        frame_ids=[row[index] for row in frame_ids],
                        metrics=metrics,
                    )
                )
            print(
                f"Evaluated {len(samples)}/{len(dataset)} samples in {time.perf_counter() - started:.2f}s", flush=True
            )
    if len(samples) != len(dataset):
        raise ValueError(f"Incomplete result: {len(samples)} of {len(dataset)} samples")
    metrics, per_scene = aggregate_samples(samples)
    result = dict(
        model_id=spec["id"],
        views=views,
        dataset=dataset_id,
        metrics=metrics,
        samples=samples,
        per_scene=per_scene,
        status="ok",
        sample_count=len(samples),
        batch_size=batch_size,
        seed=seed,
        precision="bf16" if device.startswith("cuda") else "fp32",
        smoke=max_samples is not None,
    )
    if output is not None:
        path = Path(output)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite result: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    return result
