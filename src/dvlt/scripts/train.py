# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training script."""

from hydra.utils import instantiate
from omegaconf import OmegaConf

from dvlt.config.cli import cli
from dvlt.config.schema import register_configs
from dvlt.data.eval_cache import prepare_readonly_eval_cache
from dvlt.data.train_asset_cache import prepare_readonly_train_asset_cache


register_configs()


@cli(config_path="../config/experiments", config_name="default", version_base=None)
def main(config):
    """Main training function using structured configs."""
    # Save the exact values used by this run, including environment-based paths.
    # Lazy interpolations in config.yaml would otherwise change at resume time.
    OmegaConf.resolve(config)
    eval_cache = prepare_readonly_eval_cache(config.data)
    train_asset_cache = prepare_readonly_train_asset_cache(config.data)

    # Instantiate the model, data and trainer
    model = instantiate(config.model)
    data = instantiate(config.data)
    data.configure_train_asset_cache(train_asset_cache)
    data.configure_eval_cache(eval_cache)
    trainer = instantiate(config.trainer, model=model, data=data)

    # Train the model
    trainer.setup(mode="train", config=config)
    trainer.fit()


if __name__ == "__main__":
    main()
