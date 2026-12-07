# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precompute deterministic validation samples into a local readonly cache."""

from __future__ import annotations

import logging
import os
from functools import partial
from typing import Any

from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from dvlt.config.cli import cli
from dvlt.config.schema import register_configs
from dvlt.data.eval_cache import EvalCacheReader, EvalCacheWriter, build_eval_cache_spec
from dvlt.data.module import _worker_init_fn


logger = logging.getLogger(__name__)

register_configs()


class _IndexedSubset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[int, dict[str, Any]]:
        index = self.indices[position]
        return index, self.dataset[index]


def _single_item_collate(batch):
    if len(batch) != 1:
        raise ValueError(f"Validation cache prewarm expects batch_size=1, got {len(batch)}")
    return batch[0]


@cli(
    config_path="../config/experiments",
    config_name="default",
    version_base=None,
    extra_args=[
        (
            "--cache-root",
            {
                "type": str,
                "default": None,
                "help": "Local cache root. Defaults to data.eval_cache_root or DVLT_VALIDATION_CACHE_ROOT.",
            },
        ),
        (
            "--num-workers",
            {
                "type": int,
                "default": None,
                "help": "CPU workers used for preprocessing. Defaults to data.test_num_workers.",
            },
        ),
        (
            "--force",
            {
                "action": "store_true",
                "default": False,
                "help": "Delete and rebuild the matching cache namespace.",
            },
        ),
        (
            "--verify",
            {
                "action": "store_true",
                "default": False,
                "help": "Re-read, checksum, deserialize, and validate every cached sample.",
            },
        ),
    ],
)
def main(config, cache_root: str | None, num_workers: int | None, force: bool, verify: bool) -> None:
    """Build or resume a deterministic validation cache without initializing CUDA."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    root = cache_root or config.data.eval_cache_root or os.environ.get("DVLT_VALIDATION_CACHE_ROOT")
    spec = build_eval_cache_spec(config.data, cache_root=root)
    workers = config.data.test_num_workers if num_workers is None else num_workers
    if workers < 0:
        raise ValueError(f"--num-workers must be non-negative, got {workers}")

    logger.info("Evaluation cache fingerprint: %s", spec.fingerprint)
    logger.info("Evaluation cache directory: %s", spec.directory)

    data = instantiate(config.data)
    with EvalCacheWriter(spec, force=force) as writer:
        for dataset_index, name in enumerate(spec.dataset_names):
            dataset = data.build_uncached_test_dataset(name)
            writer.register_dataset(name, len(dataset), dataset_index)
            pending = writer.pending_indices(name)
            if not pending:
                logger.info("Cache dataset %s is already complete (%d samples)", name, len(dataset))
                continue

            indexed_dataset = _IndexedSubset(dataset, pending)
            loader_kwargs = {
                "dataset": indexed_dataset,
                "batch_size": 1,
                "shuffle": False,
                "num_workers": workers,
                "collate_fn": _single_item_collate,
                "pin_memory": False,
            }
            if workers > 0:
                loader_kwargs["worker_init_fn"] = partial(_worker_init_fn, rank=0)
            loader = DataLoader(**loader_kwargs)
            progress = tqdm(loader, desc=f"prewarm:{name}", unit="sample")
            for sample_index, sample in progress:
                writer.write_sample(name, int(sample_index), sample)
        writer.finalize()

    reader = EvalCacheReader(spec, verify_files=True)
    if verify:
        reader.verify(checksums=True, load_samples=True)
    total_bytes = sum(
        int(entry["size_bytes"])
        for dataset in reader.manifest["datasets"].values()
        for entry in dataset["samples"].values()
    )
    logger.info(
        "Validation cache is ready: %d samples, %.2f GiB",
        sum(reader.dataset_length(name) for name in spec.dataset_names),
        total_bytes / 1024**3,
    )


if __name__ == "__main__":
    main()
