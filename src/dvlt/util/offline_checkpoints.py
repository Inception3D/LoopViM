# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import torch


logger = logging.getLogger(__name__)


OFFLINE_CHECKPOINT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "nvidia/dvlt": ("hf/nvidia/dvlt",),
    "facebook/VGGT-1B": ("hf/facebook/VGGT-1B",),
    "facebook/VGGT-Omega": (
        "local/vggt-omega/VGGT-Omega-1B-512",
        "hf/facebook/VGGT-Omega",
    ),
    "depth-anything/DA3-BASE": ("hf/depth-anything/DA3-BASE",),
    "depth-anything/DA3-LARGE-1.1": ("hf/depth-anything/DA3-LARGE-1.1",),
    "depth-anything/DA3-GIANT-1.1": ("hf/depth-anything/DA3-GIANT-1.1",),
    "yyfz233/Pi3": ("hf/yyfz233/Pi3",),
    "yyfz233/Pi3X": ("hf/yyfz233/Pi3X",),
    "facebook/map-anything": ("hf/facebook/map-anything",),
    "facebook/map-anything-apache": ("hf/facebook/map-anything-apache",),
}

_CHECKPOINT_FILENAMES = (
    "model.safetensors",
    "model.pt",
    "vggt_omega_1b_512.pt",
    "vggt_omega_1b_256_text.pt",
)


def _workspace_offline_root() -> Optional[Path]:
    """Return the workspace-local offline bundle when this checkout has one."""
    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        repo_root.parent / "models" / "offline-ckpts",
        repo_root / "models" / "offline-ckpts",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def offline_root() -> Optional[Path]:
    root = os.environ.get("OFFLINE_CKPTS")
    if root:
        return Path(root).expanduser()

    fallback = _workspace_offline_root()
    if fallback is None:
        return None

    os.environ["OFFLINE_CKPTS"] = str(fallback)
    logger.info(f"Using workspace-local OFFLINE_CKPTS fallback: {fallback}")
    return fallback



def configure_torch_hub_for_offline() -> None:
    root = offline_root()
    if root is None:
        return

    torch_hub_dir = root / "torch_hub"
    if not (torch_hub_dir / "checkpoints").is_dir():
        return

    current = Path(torch.hub.get_dir()).expanduser()
    if current == torch_hub_dir:
        return

    torch.hub.set_dir(str(torch_hub_dir))
    logger.info(f"Using offline torch hub cache: {torch_hub_dir}")


def _looks_like_checkpoint_path(path: Path) -> bool:
    if path.is_file():
        return True
    if not path.is_dir():
        return False
    return any((path / name).is_file() for name in _CHECKPOINT_FILENAMES)


def resolve_offline_checkpoint(ckpt: str) -> str:
    """Return the matching local checkpoint under ``$OFFLINE_CKPTS``, or the original ID."""
    root = offline_root()
    if root is None:
        return ckpt

    configure_torch_hub_for_offline()
    for rel_path in OFFLINE_CHECKPOINT_CANDIDATES.get(ckpt, ()):
        candidate = root / rel_path
        if _looks_like_checkpoint_path(candidate):
            resolved = str(candidate)
            if resolved != ckpt:
                logger.info(f"Resolved checkpoint {ckpt} -> {resolved}")
            return resolved

    if ckpt in OFFLINE_CHECKPOINT_CANDIDATES:
        logger.warning(f"OFFLINE_CKPTS is set, but no local checkpoint was found for {ckpt} under {root}")
    return ckpt
