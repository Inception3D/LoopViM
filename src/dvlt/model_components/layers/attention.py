# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Originally from DINOv2 (https://github.com/facebookresearch/dinov2),
# distributed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified for use in dvlt.
#
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified for LoopViM.


"""Self-attention and Gather/Broadcast with shared projections."""
import logging

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from flash_attn_interface import flash_attn_func as _fa3_flash_attn_func
except ImportError:
    _fa3_flash_attn_func = None

XFORMERS_AVAILABLE = False
logger = logging.getLogger(__name__)
_SDPA_BACKEND_MAP = {"flash": SDPBackend.FLASH_ATTENTION}
_attn_state: dict = {"backend": "auto"}


def set_attn_backend(backend: str) -> None:
    """Set the global attention backend used by all ``Attention`` modules.

    Args:
        backend: One of ``"auto"``, ``"flash"``, ``"fa3"``.
    """
    valid = ("auto", "flash", "fa3")
    if backend not in valid:
        raise ValueError(f"attn_backend must be one of {valid}, got '{backend}'")
    if backend == "fa3" and _fa3_flash_attn_func is None:
        raise ImportError(
            "Flash Attention 3 backend selected but `flash_attn_interface` is not installed. "
            "Install it on a Hopper GPU or pick `attn_backend=auto|flash`."
        )
    _attn_state["backend"] = backend
    logger.info(f"Attention backend set to '{backend}'")


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        rope=None,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: Tensor, pos=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        x = self._unmasked_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    def forward_persistent_memory(
        self,
        x: Tensor,
        memory: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Gather visual values with memory queries, then broadcast the gathered values with dense queries."""
        B, N, C = x.shape
        if memory.ndim != 3 or memory.shape[0] != B or memory.shape[-1] != C:
            raise ValueError(
                "Working memory must have shape (batch size, memory length, feature dimension), got "
                f"{tuple(memory.shape)} for input {tuple(x.shape)}"
            )
        if memory.shape[1] == 0:
            raise ValueError("Working memory must contain at least one token")

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q_weight, q_bias = self._linear_component(self.qkv, component=0)
        memory_q = F.linear(memory, q_weight, q_bias)

        def split_heads(tokens):
            return tokens.reshape(B, tokens.shape[1], self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        q = self.q_norm(split_heads(q))
        k = self.k_norm(split_heads(k))
        v = split_heads(v)
        memory_q = self.q_norm(split_heads(memory_q))
        k_weight, k_bias = self._linear_component(self.qkv, component=1)
        memory_k = self.k_norm(split_heads(F.linear(memory, k_weight, k_bias)))

        memory_values = self._unmasked_attention(memory_q, k, v)
        token_values = self._unmasked_attention(q, memory_k, memory_values)

        token_count = token_values.shape[2]
        memory_count = memory_values.shape[2]
        combined = torch.cat([token_values, memory_values], dim=2)
        combined = combined.transpose(1, 2).reshape(B, token_count + memory_count, C)
        combined = self.proj_drop(self.proj(combined))
        return combined[:, :token_count], combined[:, token_count:]

    def _unmasked_attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Run one unmasked attention operation with the configured backend."""
        if _attn_state["backend"] == "fa3":
            q_fa3 = q.transpose(1, 2).to(v.dtype)
            k_fa3 = k.transpose(1, 2).to(v.dtype)
            v_fa3 = v.transpose(1, 2)
            out = _fa3_flash_attn_func(q_fa3, k_fa3, v_fa3)
            if isinstance(out, tuple):
                out = out[0]
            return out.transpose(1, 2)

        if self.fused_attn:
            kwargs = {"dropout_p": self.attn_drop.p if self.training else 0.0}
            if _attn_state["backend"] in _SDPA_BACKEND_MAP:
                with sdpa_kernel(_SDPA_BACKEND_MAP[_attn_state["backend"]]):
                    return F.scaled_dot_product_attention(q, k, v, **kwargs)
            return F.scaled_dot_product_attention(q, k, v, **kwargs)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        return attn @ v

    @staticmethod
    def _linear_component(linear: nn.Linear, component: int):
        weight = linear.weight.chunk(3, dim=0)[component]
        bias = None if linear.bias is None else linear.bias.chunk(3, dim=0)[component]
        return weight, bias
