"""Strict local checkpoint loading and images-only benchmark adapters."""

from __future__ import annotations

import copy
import json

import torch


def checkpoint_file(spec):
    from mapanything.utils.checkpoint import resolve_checkpoint_path

    return resolve_checkpoint_path(spec["checkpoint"])


def recurrent_config(spec):
    """Resolve the released architecture; inference effort never changes weights."""
    from omegaconf import OmegaConf
    from dvlt.util.model_registry import compose_experiment

    family = spec["family"]
    if family not in {"loopvim", "dvlt"}:
        raise ValueError(f"Not a recurrent model family: {family}")
    name = "loopvim-stage4-conv-final" if family == "loopvim" else "dvlt"
    config = OmegaConf.to_container(compose_experiment(name).model, resolve=True)
    config.pop("_target_")
    config.update(
        load_patch_embed_weights=False,
        world_points_from_rays=True,
        decode_chunk_size=int(spec.get("decode_chunk_size", 8)),
    )
    if spec["family"] == "loopvim":
        config["recurrent_depth"] = int(spec.get("depth") or 16)
        config["memory_capacity"] = int(spec.get("capacity") or 64)
        config["memory_init_seed"] = int(spec.get("seed", 0))
    else:
        config["inference_steps"] = int(spec.get("depth") or 16)
    return config


def mapanything_config(spec):
    config = copy.deepcopy(spec.get("model_config"))
    if config is not None:
        from .manifest import deserialize_config

        config = deserialize_config(config)
    if config is None:
        path = checkpoint_file(spec).parent / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"MapAnything requires its architecture config: {path}")
        config = json.loads(path.read_text())
    # The benchmark always supplies RGB only, never ground-truth geometry.
    config["geometric_input_config"]["overall_prob"] = 0.0
    config["load_specific_pretrained_submodules"] = False
    config["pretrained_checkpoint_path"] = None
    config["encoder_config"]["uses_torch_hub"] = True
    return config


def construct_network(spec):
    """Construct the exact inference network without loading numerical weights.

    The caller may disable initialization and move the result to ``meta`` for
    structural counting. Optional baseline packages must already be installed.
    """
    family = spec["family"]
    if family in ("loopvim", "dvlt"):
        return _recurrent_method(spec).model
    if family == "vggt":
        from mapanything.models.external.vggt.models.vggt import VGGT

        return VGGT()
    if family == "pi3":
        from mapanything.models.external.pi3.models.pi3 import Pi3

        return Pi3()
    if family == "pi3x":
        from pi3.models.pi3x import Pi3X

        return Pi3X()
    if family == "vggt_omega":
        from vggt_omega.models import VGGTOmega

        return VGGTOmega()
    if family == "da3":
        from depth_anything_3.api import DepthAnything3

        name = spec.get("model_name") or (spec.get("model_config") or {}).get("model_name")
        if not name:
            name = "da3-large" if "large" in spec["id"].lower() else "da3-giant"
        return DepthAnything3(model_name=name).model
    if family == "mapanything":
        from mapanything.models.mapanything import MapAnything
        from mapanything.utils.checkpoint import skip_dinov2_hub_pretrained_for_full_model_load

        with skip_dinov2_hub_pretrained_for_full_model_load():
            return MapAnything(**mapanything_config(spec))
    raise ValueError(f"Unsupported evaluation family: {family}")


def strict_load(network, spec):
    """Load every tensor, permitting only provable omitted shared aliases."""
    from mapanything.utils.checkpoint import load_checkpoint, model_state_dict_from_checkpoint

    saved = dict(model_state_dict_from_checkpoint(load_checkpoint(checkpoint_file(spec), map_location="cpu")))
    if spec["family"] == "da3":
        if not all(k.startswith("model.") for k in saved):
            raise ValueError("DA3 checkpoint must use its model. namespace")
        saved = {k.removeprefix("model."): v for k, v in saved.items()}
    actual = network.state_dict()
    unexpected = set(saved) - set(actual)
    mismatched = {
        k: (tuple(v.shape), tuple(actual[k].shape))
        for k, v in saved.items()
        if k in actual and v.shape != actual[k].shape
    }
    if unexpected or mismatched:
        raise ValueError(f"Checkpoint architecture mismatch: unexpected={sorted(unexpected)}, shapes={mismatched}")
    aliases = {}
    for name, tensor in [
        *network.named_parameters(remove_duplicate=False),
        *network.named_buffers(remove_duplicate=False),
    ]:
        aliases.setdefault(id(tensor), []).append(name)
    for names in aliases.values():
        present = next((name for name in names if name in saved), None)
        if present:
            for name in names:
                if name not in saved:
                    saved[name] = saved[present]
    network.load_state_dict(saved, strict=True)


def _recurrent_method(spec):
    if spec["family"] == "loopvim":
        from dvlt.model.loopvim.model import LoopViM

        return LoopViM(**recurrent_config(spec))
    if spec["family"] == "dvlt":
        from dvlt.model.dvlt.model import DVLT

        return DVLT(**recurrent_config(spec))
    raise ValueError(f"Not a recurrent model family: {spec['family']}")


class RecurrentAdapter(torch.nn.Module):
    """Camera fitting and raw-rays pointmaps in MapAnything's schema."""

    def __init__(self, spec):
        super().__init__()
        self.method = _recurrent_method(spec)
        # The method owns configuration/postprocessing, not an nn.Module.
        # Register its network so .to(), .eval() and parameter traversal recurse.
        self.model = self.method.model

    @property
    def network(self):
        return self.model

    def forward(self, views):
        from dvlt.common.constants import DataField, PredictionField
        from mapanything.models.external.vggt.utils.rotation import mat_to_quat
        from mapanything.utils.geometry import (
            convert_z_depth_to_depth_along_ray,
            depthmap_to_camera_frame,
            get_rays_in_camera_frame,
        )

        if views[0]["data_norm_type"][0] != "identity":
            raise ValueError("Recurrent models expect identity-normalized RGB")
        images = torch.stack([view["img"] for view in views], dim=1)
        batch = {DataField.IMAGES: images}
        predictions = self.method._postprocess_predictions(batch, self.network(batch))
        cameras = predictions[PredictionField.CAMERAS]
        depths = predictions[PredictionField.DEPTHS]
        points = predictions[PredictionField.WORLD_POINTS]
        confidence = predictions[PredictionField.DEPTHS_CONF]
        result = []
        for index in range(len(views)):
            poses = torch.stack([camera.camera_to_worlds[index] for camera in cameras]).to(depths.device)
            intrinsics = torch.stack([camera.get_intrinsics_matrices()[index] for camera in cameras]).to(depths.device)
            depth = depths[:, index]
            local_points, _ = depthmap_to_camera_frame(depth, intrinsics)
            _, rays = get_rays_in_camera_frame(intrinsics, *images.shape[-2:], normalize_to_unit_sphere=True)
            result.append(
                dict(
                    pts3d=points[:, index],
                    pts3d_cam=local_points,
                    ray_directions=rays,
                    depth_along_ray=convert_z_depth_to_depth_along_ray(depth, intrinsics).unsqueeze(-1),
                    cam_trans=poses[..., :3, 3],
                    cam_quats=mat_to_quat(poses[..., :3, :3]),
                    conf=confidence[:, index],
                )
            )
        return result


class MapAnythingAdapter(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, views, **kwargs):
        return self.network(views, **kwargs)


def load_model(spec, device="cuda", load_weights=True):
    """Create an evaluation adapter from local weights and installed packages."""
    family = spec["family"]
    if family in ("loopvim", "dvlt"):
        wrapper = RecurrentAdapter(spec)
    else:
        network = construct_network(spec)
        if family == "mapanything":
            wrapper = MapAnythingAdapter(network)
        else:
            import importlib

            names = dict(
                vggt="VGGTWrapper",
                vggt_omega="VGGTOmegaWrapper",
                pi3="Pi3Wrapper",
                pi3x="Pi3XWrapper",
                da3="DA3Wrapper",
            )
            module = importlib.import_module(f"dvlt.evaluation.adapters.{family}")
            wrapper = getattr(module, names[family])(network)
    if load_weights:
        strict_load(wrapper.network, spec)
    return wrapper.eval().requires_grad_(False).to(device)
