# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

"""Build the explicit source-sequence orientation manifest used by opt-in training."""

import os

from hydra.utils import instantiate

from dvlt.config.cli import cli
from dvlt.config.schema import register_configs
from dvlt.data.train_asset_cache import prepare_readonly_train_asset_cache


register_configs()


@cli(config_path="../config/experiments", config_name="default", version_base=None)
def main(config):
    train_asset_cache = prepare_readonly_train_asset_cache(config.data)
    data = instantiate(config.data)
    data.configure_train_asset_cache(train_asset_cache)
    workers = int(os.environ.get("DVLT_SOURCE_ORIENTATION_BUILD_WORKERS", "16"))
    force = os.environ.get("DVLT_SOURCE_ORIENTATION_FORCE_REBUILD", "0") == "1"
    data.build_source_orientation_manifest(
        workers=workers,
        force=force,
    )


if __name__ == "__main__":
    main()
