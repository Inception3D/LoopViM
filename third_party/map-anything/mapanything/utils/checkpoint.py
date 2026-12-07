# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# Modified for Dual-Address DVLT integration.

"""Checkpoint loading for the bundled MapAnything model."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

@contextmanager
def skip_dinov2_hub_pretrained_for_full_model_load(enabled: bool = True):
    """Build DINOv2 locally when full-model weights will immediately replace it."""
    if not enabled:
        yield
        return

    original_torch_hub_load = torch.hub.load

    def _load_without_pretrained(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2" and str(model).startswith(
            "dinov2_"
        ):
            from mapanything.models.external.dinov2.hub import backbones

            if not hasattr(backbones, model):
                raise ValueError(f"Unknown local DINOv2 backbone: {model}")
            print(
                "Skipping DINOv2 torch hub pretrained weights during model "
                f"construction because a full model checkpoint will be loaded: {model}"
            )
            return getattr(backbones, model)(pretrained=False)
        return original_torch_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = _load_without_pretrained
    try:
        yield
    finally:
        torch.hub.load = original_torch_hub_load


def resolve_checkpoint_path(path: str | os.PathLike[str]) -> Path:
    """Resolve a checkpoint file or local model directory."""

    original_path = Path(os.path.expandvars(os.fspath(path))).expanduser()
    checkpoint_path = original_path
    if checkpoint_path.is_dir():
        candidates = (
            checkpoint_path / "model.safetensors",
            checkpoint_path / "pytorch_model.bin",
            checkpoint_path / "model.pt",
            checkpoint_path / "checkpoint.pth",
        )
        checkpoint_path = next(
            (candidate for candidate in candidates if candidate.is_file()),
            checkpoint_path,
        )
    if checkpoint_path.is_file():
        return checkpoint_path

    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")


def load_checkpoint(
    path: str | os.PathLike[str],
    map_location: str | torch.device | None = "cpu",
) -> Any:
    """Load a PyTorch or safetensors checkpoint from disk."""

    resolved_path = resolve_checkpoint_path(path)

    if resolved_path.suffix == ".safetensors":
        from safetensors.torch import load_file as load_safetensors

        return load_safetensors(str(resolved_path), device="cpu")

    return torch.load(resolved_path, map_location=map_location, weights_only=False)


def model_state_dict_from_checkpoint(
    checkpoint: Any,
) -> Mapping[str, torch.Tensor]:
    """Return the model state dict from common checkpoint layouts."""

    if isinstance(checkpoint, Mapping):
        if "model" in checkpoint:
            return checkpoint["model"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        return checkpoint
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")


def extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    """Backward-compatible alias for generic state-dict extraction."""
    return model_state_dict_from_checkpoint(checkpoint)


def load_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | os.PathLike[str],
    *,
    map_location: str | torch.device | None = "cpu",
    strict: bool = False,
):
    """Load a local checkpoint into ``model`` and return PyTorch's load result."""
    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    state_dict = model_state_dict_from_checkpoint(checkpoint)
    return model.load_state_dict(state_dict, strict=strict)
