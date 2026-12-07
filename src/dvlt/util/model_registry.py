# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

"""Lazy inference-model loading for the final methods and supported baselines."""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from accelerate import Accelerator
from hydra import compose as hydra_compose
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from dvlt.config.schema import register_configs
from dvlt.util.final_models import FINAL_MODELS, resolve_final_checkpoint, validate_final_config
from dvlt.util.offline_checkpoints import (
    OFFLINE_CHECKPOINT_CANDIDATES as OFFLINE_CHECKPOINT_CANDIDATES,
)
from dvlt.util.offline_checkpoints import (
    resolve_offline_checkpoint as resolve_offline_checkpoint,
)


logger = logging.getLogger(__name__)


# Anchor experiment lookups to ``<repo>/src/dvlt/config/experiments`` so this
# module works no matter where it's imported from.
EXPERIMENTS_DIR: str = str((Path(__file__).resolve().parent.parent / "config" / "experiments"))


# Final methods and the released baselines supported by the Demo.
DEFAULT_DEMO_MODELS: list[tuple[str, str]] = [
    ("DVLT", "dvlt"),
    ("loopvim-stage2-linear-final", "loopvim-stage2-linear-final"),
    ("loopvim-stage4-conv-final", "loopvim-stage4-conv-final"),
    ("VGGT 1B", "vggt"),
    ("VGGT-Omega 1B", "vggt_omega"),
    ("DA3 Base", "da3-base"),
    ("DA3 Large", "da3-large"),
    ("DA3 Giant", "da3-giant"),
    ("Pi3", "pi3"),
    ("Pi3X", "pi3x"),
    ("MapAnything", "mapanything"),
]
DEFAULT_INFERENCE_MODELS = DEFAULT_DEMO_MODELS


__all__ = [
    "EXPERIMENTS_DIR",
    "DEFAULT_INFERENCE_MODELS",
    "DEFAULT_DEMO_MODELS",
    "OFFLINE_CHECKPOINT_CANDIDATES",
    "ModelEntry",
    "compose_experiment",
    "parse_model_spec",
    "resolve_offline_checkpoint",
]


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse a ``LABEL:CONFIG_NAME`` string (e.g. ``--add-model`` CLI flag)."""
    parts = spec.split(":", 1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"Bad --add-model spec {spec!r}: expected LABEL:CONFIG_NAME")
    return parts[0].strip(), parts[1].strip()


def compose_experiment(config_name: str, cfg_dir: str = EXPERIMENTS_DIR) -> Any:
    """Compose an experiment Hydra config by name from ``cfg_dir``.

    The ``@cli`` decorator runs its own ``compose`` and tears the global
    Hydra context down before main(). We re-initialize here to load
    additional configs on demand without disturbing that flow.
    """
    # Scripts normally register structured configs before entering @cli, but
    # this public helper is also used directly by tests and ad-hoc inference.
    register_configs()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=os.path.abspath(cfg_dir)):
        return hydra_compose(config_name=config_name, overrides=[], return_hydra_config=False)


@dataclass
class ModelEntry:
    """One row in the dropdown. ``model`` is populated on first ``ensure_loaded``."""

    label: str
    config_name: Optional[str] = None  # name of YAML to compose lazily; None when ``config`` is already set
    config: Any = None  # may be pre-supplied (e.g. for the primary entry from --config-name)
    model: Any = None
    img_size: int = 518
    patch_size: int = 14

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def ensure_loaded(self, accelerator: Accelerator) -> None:
        if self.is_loaded:
            return
        if self.config is None:
            if not self.config_name:
                raise ValueError(f"Model '{self.label}' has no config_name and no pre-composed config.")
            logger.info(f"[{self.label}] Composing config '{self.config_name}'")
            self.config = compose_experiment(self.config_name)
        cfg = self.config
        ckpt = getattr(getattr(cfg, "trainer", None), "ckpt_dir", "") or ""
        if self.config_name in FINAL_MODELS:
            validate_final_config(self.config_name, cfg)
            # Final weights are local and replaceable; architecture comes from cfg.model.
            ckpt = resolve_final_checkpoint(self.config_name, checkpoint=ckpt or None)
            cfg.trainer.ckpt_dir = ckpt
        if ckpt:
            resolved_ckpt = resolve_offline_checkpoint(str(ckpt))
            if resolved_ckpt != ckpt:
                cfg.trainer.ckpt_dir = resolved_ckpt
                ckpt = resolved_ckpt

        logger.info(f"[{self.label}] Instantiating model")
        model = instantiate(cfg.model)

        if ckpt:
            logger.info(f"[{self.label}] Loading checkpoint from {ckpt}")
            model.load_pretrained(ckpt, strict=True)
        else:
            logger.warning(f"[{self.label}] No checkpoint specified — running with random weights.")
        model.setup_test(accelerator)

        self.model = model
        self.img_size = int(cfg.data.image_size)
        self.patch_size = int(cfg.data.patch_size)
        logger.info(f"[{self.label}] Using img_size={self.img_size}, patch_size={self.patch_size}")

    def unload(self) -> None:
        """Drop the model and free GPU memory. ``ensure_loaded`` rebuilds later."""
        if self.model is None:
            return
        logger.info(f"[{self.label}] Unloading model")
        try:
            self.model.to("cpu")
        except Exception:  # noqa: BLE001
            pass
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
