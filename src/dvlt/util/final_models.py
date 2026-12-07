"""Local weight lookup for the two final inference architectures.

Weights can be replaced in place. No manifest or training metadata is required.
The instantiated model enforces key and tensor-shape compatibility at load time.
"""

from __future__ import annotations

import os
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf


FINAL_MODELS = {
    "loopvim-stage2-linear-final": {"head": "linear"},
    "loopvim-stage4-conv-final": {"head": "conv"},
}


def model_spec(model_id: str) -> dict:
    if model_id not in FINAL_MODELS:
        raise ValueError(f"Unknown final model {model_id!r}; choose {tuple(FINAL_MODELS)}")
    return FINAL_MODELS[model_id]


def final_models_root(root: str | Path | None = None) -> Path:
    path = Path(root or os.environ.get("LOOPVIM_FINAL_MODELS_ROOT", "outputs/final_models")).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def resolve_final_checkpoint(
    model_id: str,
    root: str | Path | None = None,
    *,
    checkpoint: str | Path | None = None,
) -> str:
    """Resolve local weights without downloads or a metadata requirement.

    An explicit checkpoint can be a safetensors file or a directory containing
    model.safetensors. Relative paths use the current working directory.
    Otherwise use ``<root>/<model_id>``. Missing weights always fail locally.
    """
    model_spec(model_id)
    path = Path(checkpoint).expanduser() if checkpoint else final_models_root(root) / model_id
    path = (path if path.is_absolute() else Path.cwd() / path).resolve()
    if path.is_dir():
        weights = path / "model.safetensors" if (path / "model.safetensors").is_file() else None
    else:
        weights = path if path.suffix == ".safetensors" and path.is_file() else None
    if weights is None or weights.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing or empty weights for {model_id}: {path}. "
            "Set LOOPVIM_FINAL_MODELS_ROOT or trainer.ckpt_dir to your local weights."
        )
    # Return the file to avoid directory-level filename ambiguity.
    return str(weights)


# These options do not change the learned architecture or attention method.
INFERENCE_OVERRIDES = frozenset(
    {
        "recurrent_depth",
        "memory_capacity",
        "memory_init_seed",
        "decode_chunk_size",
        "freeze",
        "log_params",
        "log_every_n_steps",
        "gradient_checkpointing_config",
        "loss",
    }
)


def validate_final_config(model_id: str, config) -> None:
    """Keep the final architecture fixed while accepting runtime inference options."""
    from dvlt.util.model_registry import compose_experiment

    model_spec(model_id)
    expected = OmegaConf.to_container(compose_experiment(model_id).model, resolve=True)
    actual = OmegaConf.to_container(config.model, resolve=True)
    changed = sorted(
        key
        for key in expected.keys() | actual.keys()
        if key not in INFERENCE_OVERRIDES and (key not in expected or key not in actual or expected[key] != actual[key])
    )
    if changed:
        raise ValueError(f"{model_id}: final architecture differs at {', '.join(changed)}")


def load_final_model(model_id: str, root: str | Path | None = None, *, accelerator, config=None):
    """Strict-load final weights with an optional caller-supplied model config.

    Pass a composed experiment config to customize recurrent depth, memory capacity,
    or random seed. The config is used as supplied and is not reset from a bundle.
    """
    from dvlt.util.model_registry import compose_experiment

    model_spec(model_id)
    config = config if config is not None else compose_experiment(model_id)
    validate_final_config(model_id, config)
    checkpoint = None if root is not None else getattr(config.trainer, "ckpt_dir", None)
    weights = resolve_final_checkpoint(model_id, root, checkpoint=checkpoint)
    model = instantiate(config.model, _convert_="all")
    model.load_pretrained(weights, strict=True)
    model.setup_test(accelerator)
    return model
