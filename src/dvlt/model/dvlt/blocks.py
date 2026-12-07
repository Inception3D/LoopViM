# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.


"""Local and global attention blocks for DVLT and LoopViM."""
import torch
from torch import Tensor, nn

from dvlt.model_components import Attention, DropPath, LayerScale, Mlp
from .depth_scaling import IntervalDepthScaling


class DepthScaledAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        init_values=0.01,
        qk_norm=True,
        rope=None,
        drop_path=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, qk_norm=qk_norm, rope=rope
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * ffn_ratio), bias=ffn_bias)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.depth_scale = IntervalDepthScaling(dim, num_gates=3)

    def _depth_scales(self, k: Tensor):
        return self.depth_scale(k).unsqueeze(1).chunk(3, dim=-1)

    def forward(self, x: Tensor, k: Tensor, pos=None) -> Tensor:
        s_attn, s_mlp, s_out = self._depth_scales(k)
        branch = self.attn(self.norm1(x), pos=pos)
        branch = s_attn * self.ls1(branch)
        x = x + self.drop1(branch)
        branch = s_mlp * self.ls2(self.mlp(self.norm2(x)))
        x = x + self.drop2(branch)
        return s_out * x

    def forward_persistent_memory(
        self,
        x: Tensor,
        memory: Tensor,
        k: Tensor = None,
    ) -> tuple[Tensor, Tensor]:
        """Update the dense visual state and working memory using Gather and Broadcast."""
        if x.ndim != 3 or memory.ndim != 3 or x.shape[0] != memory.shape[0] or x.shape[-1] != memory.shape[-1]:
            raise ValueError(
                "Dense visual tokens and working memory must have the same batch size and feature dimension, "
                f"got x={tuple(x.shape)} memory={tuple(memory.shape)}"
            )

        token_count = x.shape[1]
        combined = torch.cat([x, memory], dim=1)
        normalized = self.norm1(combined)
        normalized_x = normalized[:, :token_count]
        normalized_memory = normalized[:, token_count:]

        s_attn, s_mlp, s_out = self._depth_scales(k)
        token_branch, memory_branch = self.attn.forward_persistent_memory(
            normalized_x,
            normalized_memory,
        )
        branch = self.ls1(torch.cat([token_branch, memory_branch], dim=1))
        if s_attn is not None:
            branch = s_attn * branch
        combined = combined + self.drop1(branch)

        branch = self.ls2(self.mlp(self.norm2(combined)))
        if s_mlp is not None:
            branch = s_mlp * branch
        combined = combined + self.drop2(branch)
        if s_out is not None:
            combined = s_out * combined
        return combined[:, :token_count], combined[:, token_count:]


class LoopedAABlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        init_values=0.01,
        qk_norm=True,
        rope=None,
        drop_path=0.0,
    ):
        super().__init__()
        kwargs = dict(
            dim=dim,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            init_values=init_values,
            qk_norm=qk_norm,
            rope=rope,
            drop_path=drop_path,
        )
        self.frame_attn = DepthScaledAttentionBlock(**kwargs)
        self.global_attn = DepthScaledAttentionBlock(**kwargs)

    @staticmethod
    def initialize_working_memory(x, B, S, num_register_tokens, memory_capacity, random_seed):
        """Initialize memory with copies of the camera and register tokens and patches sampled across all views."""
        _, P, C = x.shape
        special_count = 1 + num_register_tokens
        if not isinstance(memory_capacity, int) or isinstance(memory_capacity, bool) or memory_capacity <= 0:
            raise ValueError("memory_capacity must be a positive integer")
        x = x.reshape(B, S, P, C)
        special_tokens = x[:, :, :special_count]
        patch_tokens = x[:, :, special_count:]
        patch_count = patch_tokens.shape[2]
        if memory_capacity > patch_count:
            raise ValueError(
                f"Cannot sample S*C={S}*{memory_capacity} memory patches without replacement from S*P={S}*{patch_count} patches"
            )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(random_seed)
        with torch.no_grad():
            total_patch_count = S * patch_count
            num_sampled_patch_tokens = S * memory_capacity
            selection_scores = torch.rand(B, total_patch_count, generator=generator, dtype=torch.float32, device="cpu")
            selected_indices = selection_scores.topk(num_sampled_patch_tokens, dim=1, largest=False).indices
            selected_indices = selected_indices.sort(dim=1).values.to(device=patch_tokens.device)
        sampled_patch_tokens = (
            patch_tokens.reshape(B, total_patch_count, C)
            .gather(
                1,
                selected_indices.unsqueeze(-1).expand(-1, -1, C),
            )
            .reshape(B, S, memory_capacity, C)
        )
        return (
            torch.cat([special_tokens, sampled_patch_tokens], dim=2)
            .contiguous()
            .reshape(B, S * (special_count + memory_capacity), C)
        )

    def forward(
        self,
        x,
        k_frame,
        k_batch,
        rope_pos,
        B,
        S,
        memory_tokens=None,
        global_attention_mode="full",
        num_register_tokens=4,
        memory_init_seed=0,
        memory_capacity=64,
    ):
        """Apply local attention, then full global attention (DVLT) or Gather and Broadcast (LoopViM)."""
        _, P, C = x.shape
        x = x.reshape(B * S, P, C)
        x = self.frame_attn(x, k_frame, pos=rope_pos.reshape(B * S, P, 2))
        if global_attention_mode == "full":
            if memory_tokens is not None:
                raise ValueError("Full attention expects memory_tokens=None")
            x = self.global_attn(x.reshape(B, S * P, C), k_batch, pos=None)
            return x.reshape(B * S, P, C), None
        if global_attention_mode != "memory_dual_address":
            raise ValueError(f"Unsupported global_attention_mode={global_attention_mode!r}")
        expected_memory_shape = (B, S * (1 + num_register_tokens + memory_capacity), C)
        if memory_tokens is None:
            memory_tokens = self.initialize_working_memory(
                x, B, S, num_register_tokens, memory_capacity, memory_init_seed
            )
        elif tuple(memory_tokens.shape) != expected_memory_shape:
            raise ValueError(
                f"Working memory must have shape {expected_memory_shape}, got {tuple(memory_tokens.shape)}"
            )
        local_tokens = x.reshape(B, S * P, C).contiguous()
        x, memory_tokens = self.global_attn.forward_persistent_memory(local_tokens, memory_tokens.contiguous(), k_batch)
        return x.reshape(B * S, P, C), memory_tokens
