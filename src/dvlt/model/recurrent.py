# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

"""Shared recurrent transformer and geometry training implementation."""
import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from dvlt.common.amp import force_fp32
from dvlt.common.constants import DataField, PredictionField
from dvlt.common.geometry import depth_to_world_coords_points
from dvlt.common.rays import compute_world_rays, rays_to_pose
from dvlt.config.schema import LossConfig
from dvlt.model.base import Model, Module
from dvlt.model_components import (
    CameraLoss,
    DepthLoss,
    MultiTaskLoss,
    PointLoss,
    PositionGetter,
    RayLoss,
    RotaryPositionEmbedding2D,
    activate_head,
    vit_base,
    vit_giant2,
    vit_large,
    vit_small,
)
from dvlt.struct.util import extri_intri_to_cameras
from dvlt.util.recurrent_depth_sampling import build_recurrent_depth_train_sampler_spec, sample_recurrent_depth
from dvlt.util.offline_checkpoints import configure_torch_hub_for_offline
from dvlt.util.memory_sampling import (
    build_memory_capacity_train_sampler_spec,
    sample_memory_capacity,
)
from dvlt.model.dvlt.blocks import LoopedAABlock
from dvlt.model.dvlt.heads import DecoderHead, SimpleCameraHead

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

_PATCH_EMBED_URLS = {
    "dinov2_vitl14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2_vitb14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vits14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
    "dinov2_vitg2_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_reg4_pretrain.pth",
}

_PATCH_EMBED_BUILDERS = {
    "dinov2_vitl14_reg": vit_large,
    "dinov2_vitb14_reg": vit_base,
    "dinov2_vits14_reg": vit_small,
    "dinov2_vitg2_reg": vit_giant2,
}


def _slice_expand_flatten(token: Tensor, B: int, S: int) -> Tensor:
    """Expand a (1, 2, X, C) token for B batches and S sequences.

    Index 0 is used for the first frame, index 1 for the remaining S-1 frames.
    """
    first = token[:, 0:1].expand(B, 1, -1, -1)
    rest = token[:, 1:2].expand(B, S - 1, -1, -1)
    return torch.cat([first, rest], dim=1).reshape(B * S, *token.shape[2:])


class RecurrentModel(Model):
    """Shared encoder, recurrent blocks and geometry heads for LoopViM and DVLT.

    Training samples recurrent depth independently from the memory capacity.
    Inference uses the explicit, fixed ``recurrent_depth``.
    """

    ATTENTION_MODE = "memory_dual_address"

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 768,
        train_recurrent_depth_max: int = 16,
        train_recurrent_depth_min: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 4,
        patch_embed: str = "dinov2_vitb14_reg",
        load_patch_embed_weights: bool = True,
        decoder_depth: int = 2,
        decoder_embed_dim: int = 384,
        decoder_num_heads: int = 6,
        gradient_checkpointing_config: Optional[Dict[str, Any]] = None,
        camera_head: bool = True,
        drop_path: float = 0.1,
        stochastic_depth: float = 0.3,
        stochastic_depth_mode: str = "random",
        sync_stochastic_depth: bool = True,
        recurrence_mode: str = "gated",
        time_conditioning: str = "interval",
        interval_sampling: Optional[str] = "linspace",
        train_recurrent_depth_beta_a: int = 2,
        train_recurrent_depth_beta_b: int = 1,
        train_recurrent_depths: Optional[List[int]] = None,
        train_recurrent_depth_sampling: Optional[str] = None,
        train_recurrent_depth_weights: Optional[List[float]] = None,
        recurrent_depth: int = 16,
        decoder_head_type: str = "linear",
        depth_head_type: Optional[str] = "conv",
        decoder_init_values: Optional[float] = None,
        decode_chunk_size: Optional[int] = 128,
        global_attention_mode: str = "memory_dual_address",
        memory_init_method: str = "random_sample",
        memory_init_scope: str = "sequence",
        memory_init_seed: int = 0,
        memory_init_train_seed_mode: str = "fixed",
        memory_capacity: int = 64,
        train_memory_capacities: Optional[List[int]] = None,
        train_memory_capacity_sampling: Optional[str] = None,
        train_memory_capacity_beta_a: float = 2.0,
        train_memory_capacity_beta_b: float = 1.0,
    ):
        super().__init__(gradient_checkpointing_config=gradient_checkpointing_config)
        if global_attention_mode != self.ATTENTION_MODE:
            raise ValueError(f"Unsupported global_attention_mode={global_attention_mode!r}")
        if (recurrence_mode, time_conditioning, interval_sampling) != ("gated", "interval", "linspace"):
            raise ValueError("The model uses gated recurrence with interval conditioning and linspace intervals")
        if (
            not isinstance(train_recurrent_depth_max, int)
            or not isinstance(train_recurrent_depth_min, int)
            or not 0 < train_recurrent_depth_min <= train_recurrent_depth_max
        ):
            raise ValueError(
                "train_recurrent_depth_max and train_recurrent_depth_min must satisfy 0 < train_recurrent_depth_min <= train_recurrent_depth_max"
            )
        if not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 1
            for value in (train_recurrent_depth_beta_a, train_recurrent_depth_beta_b)
        ):
            raise ValueError("Recurrent-depth Beta parameters must be positive integers")
        if not isinstance(recurrent_depth, int) or isinstance(recurrent_depth, bool) or recurrent_depth <= 0:
            raise ValueError("recurrent_depth must be a positive integer")
        if decoder_head_type not in ("linear", "conv") or depth_head_type not in (None, "linear", "conv"):
            raise ValueError("decoder head types must be linear or conv")
        if decode_chunk_size is not None and decode_chunk_size <= 0:
            raise ValueError("decode_chunk_size must be positive")
        if not isinstance(memory_capacity, int) or isinstance(memory_capacity, bool) or memory_capacity <= 0:
            raise ValueError("memory_capacity must be a positive integer")
        if memory_init_method != "random_sample" or memory_init_scope != "sequence":
            raise ValueError("Memory initialization uses random_sample over the sequence")
        if (
            not isinstance(memory_init_seed, int)
            or isinstance(memory_init_seed, bool)
            or not 0 <= memory_init_seed <= 2**31 - 1
        ):
            raise ValueError("memory_init_seed must be an integer between 0 and 2^31-1")
        if memory_init_train_seed_mode not in ("fixed", "step_rank"):
            raise ValueError("memory_init_train_seed_mode must be fixed or step_rank")
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.train_recurrent_depth_max = train_recurrent_depth_max
        self.train_recurrent_depth_min = train_recurrent_depth_min
        self.num_register_tokens = num_register_tokens
        self.stochastic_depth = stochastic_depth
        self.stochastic_depth_mode = stochastic_depth_mode
        self.sync_stochastic_depth = sync_stochastic_depth
        self.recurrence_mode = recurrence_mode
        self.time_conditioning = time_conditioning
        self.interval_sampling = interval_sampling
        self.train_recurrent_depth_beta_a = train_recurrent_depth_beta_a
        self.train_recurrent_depth_beta_b = train_recurrent_depth_beta_b
        self.train_recurrent_depth_sampling = train_recurrent_depth_sampling
        self.decode_chunk_size = decode_chunk_size
        self.global_attention_mode = global_attention_mode
        self.memory_init_method = memory_init_method
        self.memory_init_scope = memory_init_scope
        self.memory_init_seed = memory_init_seed
        self.memory_init_train_seed_mode = memory_init_train_seed_mode
        self.memory_capacity = memory_capacity
        self.train_memory_capacity_sampling = train_memory_capacity_sampling
        self.train_memory_capacity_beta_a = train_memory_capacity_beta_a
        self.train_memory_capacity_beta_b = train_memory_capacity_beta_b
        self.has_camera_head = camera_head
        self.recurrent_depth = recurrent_depth
        self.recurrent_depth_train_sampler_spec = build_recurrent_depth_train_sampler_spec(
            depths=train_recurrent_depths,
            sampling=train_recurrent_depth_sampling,
            weights=train_recurrent_depth_weights,
            beta_a=train_recurrent_depth_beta_a,
            beta_b=train_recurrent_depth_beta_b,
            recurrence_mode=recurrence_mode,
            interval_sampling=interval_sampling,
            sync_stochastic_depth=sync_stochastic_depth,
        )
        self.train_recurrent_depths = self.recurrent_depth_train_sampler_spec.depths
        self.train_recurrent_depth_weights = self.recurrent_depth_train_sampler_spec.weights
        self.last_train_recurrent_depth = None
        self.memory_capacity_train_sampler_spec = build_memory_capacity_train_sampler_spec(
            memory_capacity=memory_capacity,
            memory_capacities=train_memory_capacities,
            sampling=train_memory_capacity_sampling,
            beta_a=train_memory_capacity_beta_a,
            beta_b=train_memory_capacity_beta_b,
        )
        self.train_memory_capacities = self.memory_capacity_train_sampler_spec.memory_capacities
        self._active_memory_capacity = None
        self.last_train_memory_capacity = None
        self._active_memory_init_seed = None
        self.last_train_memory_init_seed = None
        self._sd_rng = torch.Generator(device="cpu")
        self._build_patch_embed(patch_embed, img_size, patch_size, num_register_tokens, load_patch_embed_weights)
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()
        self.patch_start_idx = 1 + num_register_tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        nn.init.normal_(self.camera_token, std=1e-6)
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)
        self.patch_embed_encoder.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.recurrent_blocks = nn.ModuleList(
            [
                LoopedAABlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=0.01,
                    qk_norm=True,
                    rope=self.rope,
                    drop_path=drop_path,
                )
            ]
        )
        decoder_kw = dict(
            in_dim=embed_dim,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            patch_size=patch_size,
            rope=self.rope,
        )
        self.ray_decoder = DecoderHead(
            out_dim=6, head_type=decoder_head_type, init_values=decoder_init_values, **decoder_kw
        )
        self.depth_decoder = DecoderHead(
            out_dim=2, head_type=depth_head_type or decoder_head_type, init_values=decoder_init_values, **decoder_kw
        )
        self.camera_head = (
            SimpleCameraHead(in_dim=decoder_embed_dim, hidden_dim=decoder_embed_dim, pose_dim=9)
            if self.has_camera_head
            else None
        )
        self.register_buffer("_resnet_mean", torch.FloatTensor(_RESNET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("_resnet_std", torch.FloatTensor(_RESNET_STD).view(1, 1, 3, 1, 1), persistent=False)
        self.gradient_checkpointing_config = gradient_checkpointing_config or {
            "use_reentrant": False,
            "modules": ["recurrent_blocks", "ray_decoder", "depth_decoder"],
        }

    def set_recurrent_depth(self, recurrent_depth: int) -> int:
        if not isinstance(recurrent_depth, int) or isinstance(recurrent_depth, bool) or recurrent_depth <= 0:
            raise ValueError(f"recurrent_depth must be a positive int, got {recurrent_depth!r}")
        previous = self.recurrent_depth
        self.recurrent_depth = recurrent_depth
        return previous

    def _sample_train_memory_capacity(self, step: int) -> int | None:
        return sample_memory_capacity(self.memory_capacity_train_sampler_spec, step)

    def _effective_memory_capacity(self) -> int | None:
        if self._active_memory_capacity is not None:
            return self._active_memory_capacity
        return self.memory_capacity

    @staticmethod
    def _distributed_rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _sample_train_memory_init_seed(self, step: int, rank: Optional[int] = None) -> int:
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"training step must be a non-negative int, got {step!r}")
        if rank is None:
            rank = self._distributed_rank()
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
            raise ValueError(f"DDP rank must be a non-negative int, got {rank!r}")
        if self.memory_init_train_seed_mode == "fixed":
            return self.memory_init_seed
        # Both odd strides are coprime to 2^31, so a rank's first 200K
        # optimizer steps cannot collapse onto a shorter repeating sequence.
        return (self.memory_init_seed + step * 1_000_003 + rank * 97_409) % (2**31)

    def _effective_memory_init_seed(self) -> int:
        if self._active_memory_init_seed is not None:
            return self._active_memory_init_seed
        return self.memory_init_seed

    def _build_patch_embed(self, patch_embed, img_size, patch_size, num_register_tokens, load_weights):
        self.patch_embed_encoder = _PATCH_EMBED_BUILDERS[patch_embed](
            img_size=518,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
            interpolate_antialias=True,
            interpolate_offset=0.0,
            block_chunks=0,
            init_values=1.0,
        )
        if load_weights:
            configure_torch_hub_for_offline()
            self.patch_embed_encoder.load_state_dict(
                torch.hub.load_state_dict_from_url(_PATCH_EMBED_URLS[patch_embed], map_location="cpu"),
                strict=False,
            )
        if hasattr(self.patch_embed_encoder, "mask_token"):
            self.patch_embed_encoder.mask_token.requires_grad_(False)

    def _normalize_images(self, images: Tensor) -> Tensor:
        return (images - self._resnet_mean) / self._resnet_std

    def _get_rope_positions(self, BS, H, W, device):
        pos = self.position_getter(BS, H // self.patch_size, W // self.patch_size, device) + 1
        special = torch.zeros(BS, self.patch_start_idx, 2, device=device, dtype=pos.dtype)
        return torch.cat([special, pos], dim=1)

    def _sample_recurrent_depth(self, rng, step: Optional[int] = None) -> int:
        """Sample recurrent depth from Beta(a, b) scaled to [train_recurrent_depth_min, train_recurrent_depth_max] with round-to-bin.

        E[R] = train_recurrent_depth_min + a/(a+b) * (train_recurrent_depth_max - train_recurrent_depth_min). Uses the gamma-ratio
        identity Beta(a, b) = Gamma(a) / (Gamma(a) + Gamma(b)) with integer shapes
        (sum of Exp(1) samples), so the call can be piped through ``rng`` to sync
        R across DDP ranks when desired.
        """
        if self.recurrent_depth_train_sampler_spec.is_dynamic:
            if step is None:
                raise ValueError("step is required for dynamic recurrent-depth sampling")
            return sample_recurrent_depth(self.recurrent_depth_train_sampler_spec, step)
        a, b = self.train_recurrent_depth_beta_a, self.train_recurrent_depth_beta_b
        e = torch.empty(a + b).exponential_(generator=rng)
        ga = e[:a].sum()
        gb = e[a:].sum()
        m = (ga / (ga + gb)).item()
        span = self.train_recurrent_depth_max - self.train_recurrent_depth_min
        return self.train_recurrent_depth_min + min(int(round(m * span)), span)

    def _get_sd_rng(self, step: int):
        """Return the generator for stochastic depth coin flips.

        When sync_stochastic_depth is True, returns _sd_rng seeded with a rank-
        independent key so all GPUs agree on step counts. Otherwise returns None
        (global RNG, already per-rank via set_seed and resume-safe via accelerator
        checkpoint).
        """
        if self.sync_stochastic_depth:
            self._sd_rng.manual_seed(42 + step)
            return self._sd_rng
        return None

    def _encode_images(self, images: Tensor) -> Tensor:
        B, S, C, H, W = images.shape
        images = self._normalize_images(images).view(B * S, C, H, W)
        return self.patch_embed_encoder(images, is_training=True)["x_norm_patchtokens"]

    def _solve(self, x, rope_pos, B, S, K):
        """Run K recurrent iterations. LoopViM updates the dense visual state and working memory at each iteration."""
        memory = None
        ts = torch.linspace(0.0, 1.0, K).tolist()
        for i in range(K):
            t_now = ts[i]
            t_next = ts[i + 1] if i + 1 < K else 1.0
            t_pair = torch.tensor([[t_now, t_next]], device=x.device, dtype=torch.float32)
            x, memory = self.recurrent_blocks[0](
                x,
                t_pair.expand(B * S, -1),
                t_pair.expand(B, -1),
                rope_pos,
                B,
                S,
                memory_tokens=memory,
                global_attention_mode=self.global_attention_mode,
                num_register_tokens=self.num_register_tokens,
                memory_init_seed=self._effective_memory_init_seed(),
                memory_capacity=self._effective_memory_capacity(),
            )
        return x, memory

    def _decode(self, features, H, W, B, S, rope_pos):
        BS = B * S
        chunk = self.decode_chunk_size if self.decode_chunk_size is not None else BS
        need_cam_tokens = self.has_camera_head
        patch_start_idx, camera_token_idx = self.patch_start_idx, 0

        ray_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        cam_token_chunks: list[Tensor] = [] if need_cam_tokens else []
        for start in range(0, BS, chunk):
            end = min(start + chunk, BS)
            f = features[start:end]
            p = rope_pos[start:end]
            _dec_kw = dict(H=H, W=W, patch_start_idx=patch_start_idx, pos=p)
            ray_out_c, ray_features_c = self.ray_decoder(f, **_dec_kw)
            depth_out_c, _ = self.depth_decoder(f, **_dec_kw)
            ray_chunks.append(ray_out_c)
            depth_chunks.append(depth_out_c)
            if need_cam_tokens:
                cam_token_chunks.append(ray_features_c[:, camera_token_idx])

        ray_out = ray_chunks[0] if len(ray_chunks) == 1 else torch.cat(ray_chunks, dim=0)
        depth_out = depth_chunks[0] if len(depth_chunks) == 1 else torch.cat(depth_chunks, dim=0)

        pred_rays, _ = activate_head(ray_out, activation="identity", conf_activation=None)
        pred_rays = pred_rays.view(B, S, H, W, 6)

        pred_depth, depth_conf = activate_head(depth_out, activation="exp_clamped", conf_activation="exp_plus_one")
        pred_depth = pred_depth.view(B, S, H, W, 1)
        depth_conf = depth_conf.view(B, S, H, W)

        # World points derived from depth + ray (origin + direction * depth).
        pred_points = pred_rays[..., 3:6] + pred_rays[..., :3] * pred_depth

        predictions = {
            "world_points": pred_points,
            "world_points_conf": depth_conf,
            "depth": pred_depth,
            "depth_conf": depth_conf,
            "rays": pred_rays,
        }
        if need_cam_tokens:
            cam_tokens = cam_token_chunks[0] if len(cam_token_chunks) == 1 else torch.cat(cam_token_chunks, dim=0)
            predictions["pose_enc"] = self.camera_head(cam_tokens, B, S)
        return predictions

    def _forward_images(self, images, *, step=0, return_features=False):
        B, S, _, H, W = images.shape
        z_0 = self._encode_images(images)
        register_token = self.register_token.expand(B, S, -1, -1).reshape(B * S, self.num_register_tokens, -1)
        camera_token = _slice_expand_flatten(self.camera_token, B, S)
        x = torch.cat([camera_token, register_token, z_0], dim=1)
        rope_pos = self._get_rope_positions(B * S, H, W, images.device)
        previous_memory_capacity = self._active_memory_capacity
        previous_random_seed = self._active_memory_init_seed
        if self.training:
            self._active_memory_capacity = self._sample_train_memory_capacity(step)
            self._active_memory_init_seed = self._sample_train_memory_init_seed(step)
            self.last_train_memory_capacity = self._active_memory_capacity
            self.last_train_memory_init_seed = self._active_memory_init_seed
            K = self._sample_recurrent_depth(self._get_sd_rng(step), step=step)
            self.last_train_recurrent_depth = K
        else:
            K = self.recurrent_depth
        try:
            features, memory = self._solve(x, rope_pos, B, S, K)
        finally:
            self._active_memory_capacity = previous_memory_capacity
            self._active_memory_init_seed = previous_random_seed
        predictions = self._decode(features, H, W, B, S, rope_pos)
        if return_features:
            predictions["final_recurrent_tokens"] = features
            if self.global_attention_mode == "memory_dual_address":
                predictions["final_scene_memory"] = memory
        return predictions

    def forward_train(self, images, step: int = 0, return_features: bool = False):
        return self._forward_images(images, step=step, return_features=return_features)

    @torch.no_grad()
    def forward_inference(self, images, return_features: bool = False):
        return self._forward_images(images, return_features=return_features)

    def forward(self, batch, step: int = 0, return_features: bool = False):
        images = batch[DataField.IMAGES]
        if self.training:
            return self.forward_train(images, step=step, return_features=return_features)
        return self.forward_inference(images, return_features=return_features)


class RecurrentModule(Module):
    MODEL_CLASS = RecurrentModel

    DEFAULT_LOSS_CONFIG = {
        "losses": {
            "pmap": LossConfig(PointLoss, weight=1.0, kwargs={"grad_loss": None, "disable_conf": True}),
            "depth": LossConfig(DepthLoss, weight=1.0, kwargs={"grad_loss": "edge", "disable_conf": True}),
            "ray": LossConfig(RayLoss, weight=1.0),
            "cam": LossConfig(CameraLoss, weight=1.0),
        },
        "normalize": True,
    }

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 768,
        train_recurrent_depth_max: int = 16,
        train_recurrent_depth_min: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 4,
        patch_embed: str = "dinov2_vitb14_reg",
        load_patch_embed_weights: bool = True,
        decoder_depth: int = 2,
        decoder_embed_dim: int = 384,
        decoder_num_heads: int = 6,
        gradient_checkpointing_config: Optional[Dict[str, Any]] = None,
        loss: Optional[Dict[str, Any]] = None,
        camera_head: bool = True,
        drop_path: float = 0.1,
        stochastic_depth: float = 0.3,
        stochastic_depth_mode: str = "random",
        sync_stochastic_depth: bool = True,
        recurrence_mode: str = "gated",
        time_conditioning: str = "interval",
        interval_sampling: Optional[str] = "linspace",
        train_recurrent_depth_beta_a: int = 2,
        train_recurrent_depth_beta_b: int = 1,
        train_recurrent_depths: Optional[List[int]] = None,
        train_recurrent_depth_sampling: Optional[str] = None,
        train_recurrent_depth_weights: Optional[List[float]] = None,
        recurrent_depth: int = 16,
        decoder_head_type: str = "linear",
        depth_head_type: Optional[str] = "conv",
        finetune_mode: Optional[str] = None,
        pretrained_depth_output_transition: Optional[str] = None,
        decoder_init_values: Optional[float] = None,
        decode_chunk_size: Optional[int] = None,
        global_attention_mode: str = "memory_dual_address",
        memory_init_method: str = "random_sample",
        memory_init_scope: str = "sequence",
        memory_init_seed: int = 0,
        memory_init_train_seed_mode: str = "fixed",
        memory_capacity: int = 64,
        train_memory_capacities: Optional[List[int]] = None,
        train_memory_capacity_sampling: Optional[str] = None,
        train_memory_capacity_beta_a: float = 2.0,
        train_memory_capacity_beta_b: float = 1.0,
        use_depth_conf_for_pose: bool = False,
        world_points_from_rays: bool = False,
        *args,
        **kwargs,
    ):
        unknown = set(kwargs) - {"freeze", "log_params", "log_every_n_steps"}
        if unknown:
            raise TypeError(f"Unsupported model arguments: {sorted(unknown)}")
        assert finetune_mode in (None, "depth_decoder"), f"Unsupported finetune_mode={finetune_mode!r}"
        assert pretrained_depth_output_transition in (None, "linear_to_conv"), "Unsupported depth output transition"
        if pretrained_depth_output_transition == "linear_to_conv":
            assert (
                depth_head_type or decoder_head_type
            ) == "conv", "linear_to_conv requires a convolutional target depth head"
            assert finetune_mode == "depth_decoder", "linear_to_conv requires finetune_mode='depth_decoder'"
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.train_recurrent_depth_max = train_recurrent_depth_max
        self.train_recurrent_depth_min = train_recurrent_depth_min
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.num_register_tokens = num_register_tokens
        self.patch_embed = patch_embed
        self.load_patch_embed_weights = load_patch_embed_weights
        self.decoder_depth = decoder_depth
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_num_heads = decoder_num_heads
        self.gradient_checkpointing_config = gradient_checkpointing_config
        self.camera_head = camera_head
        self.drop_path = drop_path
        self.stochastic_depth = stochastic_depth
        self.stochastic_depth_mode = stochastic_depth_mode
        self.sync_stochastic_depth = sync_stochastic_depth
        self.recurrence_mode = recurrence_mode
        self.time_conditioning = time_conditioning
        self.interval_sampling = interval_sampling
        self.train_recurrent_depth_beta_a = train_recurrent_depth_beta_a
        self.train_recurrent_depth_beta_b = train_recurrent_depth_beta_b
        self.train_recurrent_depths = train_recurrent_depths
        self.train_recurrent_depth_sampling = train_recurrent_depth_sampling
        self.train_recurrent_depth_weights = train_recurrent_depth_weights
        self.recurrent_depth = recurrent_depth
        self.decoder_head_type = decoder_head_type
        self.depth_head_type = depth_head_type
        self.decoder_init_values = decoder_init_values
        self.decode_chunk_size = decode_chunk_size
        self.global_attention_mode = global_attention_mode
        self.memory_init_method = memory_init_method
        self.memory_init_scope = memory_init_scope
        self.memory_init_seed = memory_init_seed
        self.memory_init_train_seed_mode = memory_init_train_seed_mode
        self.memory_capacity = memory_capacity
        self.train_memory_capacities = train_memory_capacities
        self.train_memory_capacity_sampling = train_memory_capacity_sampling
        self.train_memory_capacity_beta_a = train_memory_capacity_beta_a
        self.train_memory_capacity_beta_b = train_memory_capacity_beta_b
        self.finetune_mode = finetune_mode
        self.pretrained_depth_output_transition = pretrained_depth_output_transition
        self.use_depth_conf_for_pose = use_depth_conf_for_pose
        self.world_points_from_rays = world_points_from_rays
        if finetune_mode == "depth_decoder" and gradient_checkpointing_config is None:
            self.gradient_checkpointing_config = {"use_reentrant": False, "modules": ["depth_decoder"]}
        loss_cfg = self._prepare_loss_config(loss)
        self.loss_fn = MultiTaskLoss(**loss_cfg)
        super().__init__(*args, **kwargs)
        self.model_file = "model.safetensors"
        if self.finetune_mode is not None:
            self._setup_finetune()

    def _prepare_loss_config(self, loss):
        if loss is None:
            return deepcopy(self.DEFAULT_LOSS_CONFIG)
        if isinstance(loss, DictConfig):
            return OmegaConf.to_container(loss, resolve=True)
        return deepcopy(loss)

    def build_model(self):
        return self.MODEL_CLASS(
            img_size=self.img_size,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            train_recurrent_depth_max=self.train_recurrent_depth_max,
            train_recurrent_depth_min=self.train_recurrent_depth_min,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            num_register_tokens=self.num_register_tokens,
            patch_embed=self.patch_embed,
            load_patch_embed_weights=self.load_patch_embed_weights,
            decoder_depth=self.decoder_depth,
            decoder_embed_dim=self.decoder_embed_dim,
            decoder_num_heads=self.decoder_num_heads,
            gradient_checkpointing_config=self.gradient_checkpointing_config,
            camera_head=self.camera_head,
            drop_path=self.drop_path,
            stochastic_depth=self.stochastic_depth,
            stochastic_depth_mode=self.stochastic_depth_mode,
            sync_stochastic_depth=self.sync_stochastic_depth,
            recurrence_mode=self.recurrence_mode,
            time_conditioning=self.time_conditioning,
            interval_sampling=self.interval_sampling,
            train_recurrent_depth_beta_a=self.train_recurrent_depth_beta_a,
            train_recurrent_depth_beta_b=self.train_recurrent_depth_beta_b,
            train_recurrent_depths=self.train_recurrent_depths,
            train_recurrent_depth_sampling=self.train_recurrent_depth_sampling,
            train_recurrent_depth_weights=self.train_recurrent_depth_weights,
            recurrent_depth=self.recurrent_depth,
            decoder_head_type=self.decoder_head_type,
            depth_head_type=self.depth_head_type,
            decoder_init_values=self.decoder_init_values,
            decode_chunk_size=self.decode_chunk_size,
            global_attention_mode=self.global_attention_mode,
            memory_init_method=self.memory_init_method,
            memory_init_scope=self.memory_init_scope,
            memory_init_seed=self.memory_init_seed,
            memory_init_train_seed_mode=self.memory_init_train_seed_mode,
            memory_capacity=self.memory_capacity,
            train_memory_capacities=self.train_memory_capacities,
            train_memory_capacity_sampling=self.train_memory_capacity_sampling,
            train_memory_capacity_beta_a=self.train_memory_capacity_beta_a,
            train_memory_capacity_beta_b=self.train_memory_capacity_beta_b,
        )

    def _setup_finetune(self):
        """Stage 3 trains the complete depth decoder; other stages train the model."""
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(self.finetune_mode is None or name.startswith("depth_decoder."))

    def _transform_state_dict(self, state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        state_dict = super()._transform_state_dict(state_dict)
        if self.pretrained_depth_output_transition == "linear_to_conv":
            state_dict = self._transform_linear_depth_output_to_conv(state_dict)
        return state_dict

    def _transform_linear_depth_output_to_conv(self, state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Make the one allowed Linear-to-Conv depth-head mismatch strict-loadable."""
        linear_keys = {"depth_decoder.head.weight", "depth_decoder.head.bias"}
        target_state = self.model.state_dict()
        conv_prefixes = ("depth_decoder.upsample_blocks.", "depth_decoder.output_block.")
        conv_keys = {key for key in target_state if key.startswith(conv_prefixes)}
        if not conv_keys:
            raise ValueError("Linear-to-Conv depth transition found no convolutional target output tensors.")

        present_linear = linear_keys.intersection(state_dict)
        present_conv = conv_keys.intersection(state_dict)
        if present_linear and present_linear != linear_keys:
            missing = sorted(linear_keys - present_linear)
            raise ValueError(
                "Checkpoint contains only part of the linear depth output; refusing an ambiguous transition. "
                f"Missing keys: {missing}"
            )
        if present_conv and present_conv != conv_keys:
            missing = sorted(conv_keys - present_conv)
            raise ValueError(
                "Checkpoint contains only part of the convolutional depth output; refusing an ambiguous load. "
                f"Missing keys: {missing}"
            )
        if present_linear and present_conv:
            raise ValueError(
                "Checkpoint mixes complete linear and convolutional depth outputs; refusing an ambiguous transition."
            )
        if present_conv:
            return state_dict
        if not present_linear:
            raise ValueError(
                "Linear-to-Conv depth transition requires either a complete linear source output or a complete "
                "convolutional output checkpoint."
            )

        transformed = dict(state_dict)
        for key in linear_keys:
            del transformed[key]
        for key in conv_keys:
            transformed[key] = target_state[key].detach().cpu().clone()
        logger.info(
            "Converted pretrained linear depth output to convolutional output for strict loading: "
            "removed %d linear tensors and kept %d freshly initialized convolutional tensors.",
            len(linear_keys),
            len(conv_keys),
        )
        return transformed

    def _get_param_groups(self):
        if self.finetune_mode == "depth_decoder":
            return {"depth_decoder": list(self.model.depth_decoder.parameters())}
        groups = {
            "patch_embed": list(self.model.patch_embed_encoder.parameters()),
            "recurrent_blocks": list(self.model.recurrent_blocks.parameters()),
            "camera_token": [self.model.camera_token],
            "register_token": [self.model.register_token],
            "ray_decoder": list(self.model.ray_decoder.parameters()),
            "depth_decoder": list(self.model.depth_decoder.parameters()),
        }
        if self.model.camera_head is not None:
            groups["camera_head"] = list(self.model.camera_head.parameters())
        return groups

    def train_step(self, batch, step, accelerator):
        H, W = batch[DataField.IMAGES].shape[-2:]
        batch[DataField.WORLD_RAYS] = compute_world_rays(
            batch[DataField.EXTRINSICS_C2W],
            batch[DataField.INTRINSICS],
            H,
            W,
        )
        predictions = self.model(batch, step=step)
        total_loss, pbar_logs, tracker_logs = self.loss_fn(predictions, batch)
        core_model = accelerator.unwrap_model(self.model) if accelerator is not None else self.model
        sampled_memory_capacity = getattr(core_model, "last_train_memory_capacity", None)
        if core_model.memory_capacity_train_sampler_spec.is_dynamic and sampled_memory_capacity is not None:
            tracker_logs["memory_capacity"] = total_loss.new_tensor(sampled_memory_capacity)
        sampled_recurrent_depth = getattr(core_model, "last_train_recurrent_depth", None)
        if core_model.recurrent_depth_train_sampler_spec.is_dynamic and sampled_recurrent_depth is not None:
            tracker_logs["recurrent_depth"] = total_loss.new_tensor(sampled_recurrent_depth)
        return total_loss, pbar_logs, tracker_logs, predictions

    @force_fp32
    def _postprocess_predictions(self, batch, predictions):
        H, W = batch[DataField.IMAGES].shape[-2:]
        rays = predictions["rays"]
        depth_conf = predictions["depth_conf"]
        pose_conf = depth_conf if self.use_depth_conf_for_pose else torch.ones_like(depth_conf)
        extrinsics_c2w, intrinsics = rays_to_pose(rays, pose_conf, H, W, self.patch_size)
        cameras = [extri_intri_to_cameras(e, i, (H, W)) for e, i in zip(extrinsics_c2w, intrinsics, strict=False)]
        preds = {
            PredictionField.CAMERAS: cameras,
            PredictionField.DEPTHS: predictions["depth"].squeeze(-1),
            PredictionField.DEPTHS_CONF: depth_conf,
        }
        # ``predictions["world_points"]`` is the training-style direct compose
        # ``ray_origin + ray_direction * depth`` (computed in the model decoder)
        # and is always exposed under ``WORLD_POINTS_DIRECT``. The default
        # ``WORLD_POINTS`` goes through the fitted pose; the
        # ``world_points_from_rays`` flag overrides ``WORLD_POINTS`` to use the
        # same rays+depth value (and skips the unprojection).
        rays_world_points = predictions["world_points"]
        if self.world_points_from_rays:
            preds[PredictionField.WORLD_POINTS] = rays_world_points
        else:
            unproj_world_points, _, _ = depth_to_world_coords_points(
                preds[PredictionField.DEPTHS], extrinsics_c2w, intrinsics
            )
            preds[PredictionField.WORLD_POINTS] = unproj_world_points
        preds[PredictionField.WORLD_POINTS_DIRECT] = rays_world_points
        preds[PredictionField.WORLD_POINTS_DIRECT_CONF] = predictions["world_points_conf"]
        if "pose_enc" in predictions:
            # Keep the camera-head output available to opt-in inference
            # consumers.  ``PredictionField.CAMERAS`` deliberately remains
            # the ray-fitted camera so evaluation and existing callers retain
            # the ray-fitted camera interface.
            preds["pose_enc"] = predictions["pose_enc"]
        return preds

    def predict(self, batch, accelerator):
        return self._postprocess_predictions(batch, self.model(batch))
