"""The published inference configurations and their local weights."""

from pathlib import Path


ACCURACY_VIEWS = (2, 4, 8, 16, 24, 32, 50, 100)
PROFILE_VIEWS = (*ACCURACY_VIEWS, 200, 500, 750, 1000, 1200, 1400, 1700)
DATASETS = ("ETH3DWAI", "ScanNetPPWAI", "TartanAirV2WBWAI")
METRICS = (
    "pointmaps_abs_rel",
    "pose_ate_rmse",
    "z_depth_abs_rel",
    "pointmaps_inlier_thres_103",
    "pose_auc_5",
    "z_depth_inlier_thres_103",
)
TIERS = {"low": (16, 16), "med": (32, 16), "high": (64, 16), "xhigh": (64, 24), "max": (128, 24)}


def weight_file(checkpoint):
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing model weights: {path}")
    return path


def build_catalog(final_model, offline_root, overrides=None):
    """Resolve replaceable local weights, without downloads or historical metadata.

    ``overrides`` maps baseline IDs to a checkpoint directory or file. Both DVLT
    depths use the same baseline checkpoint; the LoopViM grid uses ``final_model``.
    """
    offline = Path(offline_root).expanduser().resolve()
    overrides = dict(overrides or {})
    models = []
    for capacity in (16, 32, 64, 128):
        for depth in (8, 16, 24, 32):
            models.append(
                dict(
                    id=f"loopvim_c{capacity}_r{depth}",
                    label=f"LoopViM C{capacity}/R{depth}",
                    family="loopvim",
                    checkpoint=str(weight_file(final_model)),
                    resolution=504,
                    data_norm_type="identity",
                    capacity=capacity,
                    depth=depth,
                    decode_chunk_size=8,
                    world_points_from_rays=True,
                    inference_kwargs={},
                    tier=next((t for t, pair in TIERS.items() if pair == (capacity, depth)), None),
                )
            )
    definitions = (
        ("dvlt_r8", "DVLT R8", "dvlt", 504, "identity", "hf/nvidia/dvlt", 8),
        ("dvlt_r16", "DVLT R16", "dvlt", 504, "identity", "hf/nvidia/dvlt", 16),
        (
            "vggt_omega",
            "VGGT-Ω",
            "vggt_omega",
            512,
            "identity",
            "local/vggt-omega/VGGT-Omega-1B-512/vggt_omega_1b_512.pt",
            None,
        ),
        ("vggt", "VGGT", "vggt", 518, "identity", "hf/facebook/VGGT-1B", None),
        ("da3_giant", "DA3-Giant", "da3", 504, "dinov2", "hf/depth-anything/DA3-GIANT-1.1", None),
        ("da3_large", "DA3-Large", "da3", 504, "dinov2", "hf/depth-anything/DA3-LARGE-1.1", None),
        ("pi3", "Pi3", "pi3", 518, "identity", "hf/yyfz233/Pi3", None),
        ("pi3x", "Pi3X", "pi3x", 518, "identity", "hf/yyfz233/Pi3X", None),
        ("mapanything_me", "MapAnything", "mapanything", 518, "dinov2", "hf/facebook/map-anything", None),
    )
    for model_id, label, family, resolution, norm, relative, depth in definitions:
        spec = dict(
            id=model_id,
            label=label,
            family=family,
            checkpoint=str(weight_file(overrides.pop(model_id, offline / relative))),
            resolution=resolution,
            data_norm_type=norm,
            capacity=None,
            depth=depth,
            inference_kwargs={},
            tier=None,
        )
        if family == "dvlt":
            spec.update(decode_chunk_size=8, world_points_from_rays=True)
        elif family == "da3":
            spec["model_name"] = "da3-large" if model_id == "da3_large" else "da3-giant"
        elif family == "mapanything":
            spec["inference_kwargs"] = dict(memory_efficient_inference=True, minibatch_size=1)
        models.append(spec)
    if overrides:
        raise ValueError(f"Unknown baseline checkpoint overrides: {sorted(overrides)}")
    return models


def accuracy_batch_size(spec, views):
    if spec["family"] == "da3" and views >= 16:
        return 1
    return dict(zip(ACCURACY_VIEWS, (10, 10, 10, 5, 4, 2, 1, 1), strict=True))[views]
