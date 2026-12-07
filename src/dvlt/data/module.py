# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

import random
from functools import partial
from typing import Any, Callable, Dict, Tuple

import cv2
import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from dvlt.common.constants import DataField
from dvlt.data.collate import default_collate_fn
from dvlt.data.datasets.eval import EvalDataset
from dvlt.data.datasets.multi_source import MultiSourceDataset
from dvlt.data.datasets.train import TrainDataset
from dvlt.data.eval_cache import CachedEvalDataset, EvalCacheError, EvalCacheReader
from dvlt.data.loader import AccelerateDataLoader, BoundedReusableDataLoader, SampleParallelDataLoader
from dvlt.data.sampler import AdaptiveBatchSampler, DistributedAdaptiveBatchSampler
from dvlt.data.source_orientation import (
    LoadedSourceOrientationManifest,
    build_source_orientation_manifest,
    load_source_orientation_manifest,
)
from dvlt.data.train_asset_cache import TrainAssetCacheError, TrainAssetCacheReader
from dvlt.util.memory_sampling import (
    MEMORY_BASE_TOKENS_PER_IMAGE,
    MemoryCapacityTrainSamplerSpec,
)


def _worker_init_fn(worker_id: int, rank: int = 0) -> None:
    """Configure and seed one data worker.

    PyTorch automatically seeds torch per worker (base_seed + worker_id), but
    this doesn't account for distributed rank. We add rank offset to make seeds
    unique across GPUs.
    cf. https://docs.pytorch.org/docs/stable/data.html#data-loading-randomness

    Args:
        worker_id: The worker ID (0 to num_workers-1), provided by DataLoader.
        rank: The global rank in distributed training (default 0 for single-GPU).
    """
    # Multiply rank by large offset to avoid collision with worker_id increments
    worker_seed = (torch.initial_seed() + rank * 10000) % (2**32)
    torch.manual_seed(worker_seed)
    random.seed(worker_seed)
    np.random.seed(worker_seed)

    # Scene-level DataLoader workers already provide process parallelism. OpenCV
    # otherwise creates a full-machine pthread pool in every worker (192 threads
    # per worker on the H100 nodes), causing severe oversubscription and retained
    # malloc arenas during long runs.
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


class DataModule:
    """Data module for managing dataset loading and processing."""

    def __init__(
        self,
        train_datasets: Dict[str, TrainDataset] | None = None,
        train_config: Dict[str, Any] | None = None,
        test_datasets: Dict[str, EvalDataset] | None = None,
        test_config: Dict[str, Any] | None = None,
        image_size: int = 518,
        patch_size: int = 14,
        tokens_per_batch: int | None = None,
        images_per_batch: int = 48,
        images_per_element: Tuple[int, int] | int = (2, 24),
        aspect_ratios: Tuple[float, float] | float = (0.33, 1.0),
        train_num_workers: int = 2,
        train_prefetch_factor: int = 2,
        disabled_train_datasets: list[str] | None = None,
        disabled_test_datasets: list[str] | None = None,
        train_loader_mode: str = "batched",
        train_worker_start_method: str = "fork",
        train_logical_batch_lookahead: int = 1,
        train_reusable_buffer_count: int = 4,
        train_asset_cache_mode: str = "off",
        train_asset_cache_root: str | None = None,
        train_asset_cache_fingerprint: str | None = None,
        train_asset_cache_revision: str = "v1",
        train_asset_cache_datasets: list[str] | None = None,
        train_asset_cache_allow_disabled_datasets: bool = False,
        test_num_workers: int = 2,
        test_worker_start_method: str = "forkserver",
        eval_cache_mode: str = "off",
        eval_cache_root: str | None = None,
        eval_cache_fingerprint: str | None = None,
        eval_cache_revision: str = "v1",
        collate_fn: Callable | str = default_collate_fn,
        infinite_sampling: bool = True,
        distributed_eval: bool = True,
        pin_memory: bool = False,
        tokens_per_image_overhead: int = 0,
        enforce_images_per_batch_cap: bool = False,
        log_training_workload_metrics: bool = False,
        dynamic_memory_token_accounting: bool = False,
        dynamic_memory_min_accounted_capacity_per_image: int = 0,
        portrait_probability: float = 0.0,
        train_allow_orientation_swap: bool | None = None,
        train_target_orientation_mode: str = "random",
        train_orientation_manifest: str | None = None,
    ):
        """Initialize the data module with configuration options.

        Args:
            train_datasets: Dict of training datasets with dataset names as keys.
            train_config: MultiSourceDataset configuration for training.
            test_datasets: Dict of testing datasets with dataset names as keys.
            test_config: MultiSourceDataset configuration for testing.
            image_size: Image size (longest side). Default is 518.
            patch_size: Patch size (i.e. factor by which image dimensions must be divisible). Default is 14.
            tokens_per_batch: Maximum number of tokens that can fit in GPU memory. If None, no token optimization is performed.
            tokens_per_image_overhead: Fixed effective-token cost added for every image during token-aware packing.
            log_training_workload_metrics: Log actual scene, view, patch-token, and effective-token workload for
                each training batch. The Trainer aggregates these metrics over its configured logging window.
            dynamic_memory_token_accounting: Add the step-matched memory capacity to each
                image's token cost. The Trainer supplies the model's sampler specification before loader creation.
            dynamic_memory_min_accounted_capacity_per_image: Lower bound applied to the memory capacity
                used for packing when dense decoder and loss memory needs a fixed token allowance.
            images_per_batch: Number of images per batch.
            enforce_images_per_batch_cap: Whether images_per_batch remains a hard cap after token optimization.
            images_per_element: Number of images per batch element (min, max) or a single value.
            aspect_ratios: Aspect ratios for the training data (min, max) or a single value.
            portrait_probability: Probability that a non-square training batch swaps its target height and width.
            train_allow_orientation_swap: Optional global override for the legacy per-dataset 90-degree rotation.
            train_target_orientation_mode: ``random`` uses probabilistic orientation sampling; ``match_source`` batches
                sequences by the directions stored in ``train_orientation_manifest``.
            train_orientation_manifest: Versioned SQLite manifest required by ``match_source``.
            train_num_workers: Number of subprocesses to use for data loading during training.
            train_prefetch_factor: Number of samples to prefetch for data loading during training.
            disabled_train_datasets: Configured training datasets to omit on this deployment.
            disabled_test_datasets: Configured evaluation datasets to omit on this deployment.
            train_loader_mode: Whether workers load complete batches (``batched``), individual scenes
                (``sample_parallel``), or bounded scene chunks assembled into reusable buffers
                (``bounded_reusable``).
            train_worker_start_method: Multiprocessing start method for training workers. ``fork`` preserves
                the standard fork behavior; ``forkserver`` and ``spawn`` start workers without inheriting the
                rank process's initialized model, CUDA, or NCCL state.
            train_logical_batch_lookahead: Number of logical batches whose scene requests are interleaved in
                sample-parallel or bounded-reusable mode. Ignored by the batched loader.
            train_reusable_buffer_count: Number of fixed-capacity host batch buffers in bounded-reusable mode.
            train_asset_cache_mode: Training source-asset cache policy (``off`` or ``readonly``).
            train_asset_cache_root: Root directory containing versioned training source-asset caches.
            train_asset_cache_fingerprint: Explicit cache namespace override. Leave unset for computed fingerprints.
            train_asset_cache_revision: User-controlled training source-asset cache invalidation revision.
            train_asset_cache_datasets: Dataset names that must use the readonly training cache.
            train_asset_cache_allow_disabled_datasets: Allow a readonly cache manifest to include configured
                datasets disabled on this deployment. Active cached datasets remain mandatory and strict.
            test_num_workers: Number of subprocesses to use for data loading during testing.
            test_worker_start_method: Multiprocessing start method for evaluation workers. ``forkserver`` avoids
                inheriting initialized model, CUDA, or threaded-library state; ``fork`` and ``spawn`` remain
                available for deployments that require them.
            eval_cache_mode: Evaluation cache policy (``off`` or ``readonly``).
            eval_cache_root: Root directory containing versioned evaluation caches.
            eval_cache_fingerprint: Explicit cache namespace override. Leave unset for computed fingerprints.
            eval_cache_revision: User-controlled cache invalidation revision.
            collate_fn: Function to collate samples into a batch. Can be a callable or a string reference.
            infinite_sampling: Whether to sample infinitely or stop after one epoch. This is to keep
            the prefetch queue from being empty. Default is True.
            distributed_eval: Whether to distribute evaluation across GPUs. When False, the GPUs
                process all samples independently and only rank 0 results are logged. This avoids
                NCCL deadlocks when validation datasets are smaller than the number of GPUs.
                Default is True.
            pin_memory: Whether to pin memory for faster host-to-device transfers during training. Default is False.
        """
        # if not single value, it should be a tuple
        if not isinstance(images_per_element, int):
            images_per_element = tuple(images_per_element)
        else:
            images_per_element = (images_per_element, images_per_element)
        if not isinstance(aspect_ratios, float):
            aspect_ratios = tuple(aspect_ratios)
        else:
            aspect_ratios = (aspect_ratios, aspect_ratios)

        # Validate the aspect ratio and image number ranges
        if len(aspect_ratios) != 2 or aspect_ratios[0] > aspect_ratios[1]:
            raise ValueError(f"aspect_ratios must be [min, max] with min <= max, got {aspect_ratios}")
        if isinstance(portrait_probability, bool) or not isinstance(portrait_probability, (int, float)):
            raise ValueError(f"portrait_probability must be a number in [0, 1], got {portrait_probability!r}")
        if not 0.0 <= float(portrait_probability) <= 1.0:
            raise ValueError(f"portrait_probability must be in [0, 1], got {portrait_probability}")
        if portrait_probability > 0 and (aspect_ratios[0] <= 0 or aspect_ratios[1] > 1):
            raise ValueError(
                "portrait_probability > 0 requires short/long aspect_ratios within (0, 1], " f"got {aspect_ratios}"
            )
        if train_allow_orientation_swap is not None and not isinstance(train_allow_orientation_swap, bool):
            raise ValueError(
                "train_allow_orientation_swap must be a bool or null, " f"got {train_allow_orientation_swap!r}"
            )
        if train_target_orientation_mode not in {"random", "match_source"}:
            raise ValueError(
                "train_target_orientation_mode must be 'random' or 'match_source', "
                f"got {train_target_orientation_mode!r}"
            )
        if train_target_orientation_mode == "match_source":
            if float(portrait_probability) != 0.0:
                raise ValueError("train_target_orientation_mode='match_source' requires portrait_probability=0")
            if train_allow_orientation_swap is not False:
                raise ValueError(
                    "train_target_orientation_mode='match_source' requires train_allow_orientation_swap=false"
                )
            if not train_orientation_manifest:
                raise ValueError("train_target_orientation_mode='match_source' requires train_orientation_manifest")
        if len(images_per_element) != 2 or images_per_element[0] < 1 or images_per_element[0] > images_per_element[1]:
            raise ValueError(f"images_per_element must be [min, max] with 1 <= min <= max, got {images_per_element}")
        if max(images_per_element) > images_per_batch:
            raise ValueError(
                f"images_per_element must be <= images_per_batch, got {max(images_per_element)} > {images_per_batch}"
            )
        if tokens_per_image_overhead < 0:
            raise ValueError(f"tokens_per_image_overhead must be non-negative, got {tokens_per_image_overhead}")
        if not isinstance(log_training_workload_metrics, bool):
            raise ValueError(f"log_training_workload_metrics must be a bool, got {log_training_workload_metrics!r}")
        if not isinstance(dynamic_memory_token_accounting, bool):
            raise ValueError(f"dynamic_memory_token_accounting must be a bool, got {dynamic_memory_token_accounting!r}")
        if (
            not isinstance(dynamic_memory_min_accounted_capacity_per_image, int)
            or isinstance(dynamic_memory_min_accounted_capacity_per_image, bool)
            or dynamic_memory_min_accounted_capacity_per_image < 0
        ):
            raise ValueError(
                "dynamic_memory_min_accounted_capacity_per_image must be a non-negative int, "
                f"got {dynamic_memory_min_accounted_capacity_per_image!r}"
            )
        if dynamic_memory_min_accounted_capacity_per_image and not dynamic_memory_token_accounting:
            raise ValueError(
                "dynamic_memory_min_accounted_capacity_per_image requires " "dynamic_memory_token_accounting=true"
            )

        configured_train_datasets = train_datasets if train_datasets is not None else {}
        if not isinstance(train_asset_cache_allow_disabled_datasets, bool):
            raise ValueError(
                "train_asset_cache_allow_disabled_datasets must be a bool, "
                f"got {train_asset_cache_allow_disabled_datasets!r}"
            )
        disabled = set(disabled_train_datasets or [])
        unknown_disabled = disabled.difference(configured_train_datasets)
        if unknown_disabled:
            raise ValueError(f"disabled_train_datasets contains unknown datasets: {sorted(unknown_disabled)}")
        disabled_cached = disabled.intersection(train_asset_cache_datasets or [])
        if disabled_cached and not train_asset_cache_allow_disabled_datasets:
            raise ValueError(
                f"Disabled training datasets cannot also require a readonly training cache: {sorted(disabled_cached)}"
            )
        self.disabled_train_datasets = sorted(disabled)
        self.train_datasets = {
            name: dataset for name, dataset in configured_train_datasets.items() if name not in disabled
        }
        self.train_config = dict(train_config or {})
        if "repeat_factors" in self.train_config:
            self.train_config["repeat_factors"] = {
                name: factor for name, factor in self.train_config["repeat_factors"].items() if name not in disabled
            }
        configured_test_datasets = test_datasets if test_datasets is not None else {}
        disabled_test = set(disabled_test_datasets or [])
        unknown_disabled_test = disabled_test.difference(configured_test_datasets)
        if unknown_disabled_test:
            raise ValueError(f"disabled_test_datasets contains unknown datasets: {sorted(unknown_disabled_test)}")
        self.disabled_test_datasets = sorted(disabled_test)
        self.test_datasets = {
            name: dataset for name, dataset in configured_test_datasets.items() if name not in disabled_test
        }
        self.test_config = test_config if test_config is not None else {}
        self.tokens_per_batch = tokens_per_batch
        self.tokens_per_image_overhead = tokens_per_image_overhead
        self.log_training_workload_metrics = log_training_workload_metrics
        self.dynamic_memory_token_accounting = dynamic_memory_token_accounting
        self.dynamic_memory_min_accounted_capacity_per_image = dynamic_memory_min_accounted_capacity_per_image
        self.memory_train_sampler_spec: MemoryCapacityTrainSamplerSpec | None = None
        self._train_batch_sampler: AdaptiveBatchSampler | None = None
        self.images_per_batch = images_per_batch
        self.enforce_images_per_batch_cap = enforce_images_per_batch_cap
        self.images_per_element = images_per_element
        self.aspect_ratios = aspect_ratios
        self.portrait_probability = float(portrait_probability)
        self.train_allow_orientation_swap = train_allow_orientation_swap
        self.train_target_orientation_mode = train_target_orientation_mode
        self.train_orientation_manifest = train_orientation_manifest
        self._source_orientation_manifest: LoadedSourceOrientationManifest | None = None
        self.image_size = image_size
        self.patch_size = patch_size
        self.train_num_workers = train_num_workers
        self.train_prefetch_factor = train_prefetch_factor
        if train_loader_mode not in {"batched", "sample_parallel", "bounded_reusable"}:
            raise ValueError(
                "train_loader_mode must be 'batched', 'sample_parallel', or 'bounded_reusable', "
                f"got {train_loader_mode!r}"
            )
        self.train_loader_mode = train_loader_mode
        if train_worker_start_method not in {"fork", "forkserver", "spawn"}:
            raise ValueError(
                f"train_worker_start_method must be 'fork', 'forkserver', or 'spawn', got {train_worker_start_method!r}"
            )
        self.train_worker_start_method = train_worker_start_method
        if train_logical_batch_lookahead < 1:
            raise ValueError(f"train_logical_batch_lookahead must be >= 1, got {train_logical_batch_lookahead}")
        self.train_logical_batch_lookahead = train_logical_batch_lookahead
        if train_reusable_buffer_count < 1:
            raise ValueError(f"train_reusable_buffer_count must be >= 1, got {train_reusable_buffer_count}")
        self.train_reusable_buffer_count = train_reusable_buffer_count
        if train_asset_cache_mode not in {"off", "readonly"}:
            raise ValueError(f"train_asset_cache_mode must be 'off' or 'readonly', got {train_asset_cache_mode!r}")
        self.train_asset_cache_mode = train_asset_cache_mode
        self.train_asset_cache_root = train_asset_cache_root
        self.train_asset_cache_fingerprint = train_asset_cache_fingerprint
        self.train_asset_cache_revision = train_asset_cache_revision
        self.train_asset_cache_datasets = list(train_asset_cache_datasets or [])
        self.train_asset_cache_allow_disabled_datasets = train_asset_cache_allow_disabled_datasets
        self._train_asset_cache_reader: TrainAssetCacheReader | None = None
        self.test_num_workers = test_num_workers
        if test_worker_start_method not in {"fork", "forkserver", "spawn"}:
            raise ValueError(
                f"test_worker_start_method must be 'fork', 'forkserver', or 'spawn', got {test_worker_start_method!r}"
            )
        self.test_worker_start_method = test_worker_start_method
        if eval_cache_mode not in {"off", "readonly"}:
            raise ValueError(f"eval_cache_mode must be 'off' or 'readonly', got {eval_cache_mode!r}")
        self.eval_cache_mode = eval_cache_mode
        self.eval_cache_root = eval_cache_root
        self.eval_cache_fingerprint = eval_cache_fingerprint
        self.eval_cache_revision = eval_cache_revision
        self._eval_cache_reader: EvalCacheReader | None = None
        self.infinite_sampling = infinite_sampling
        self.distributed_eval = distributed_eval
        self.pin_memory = pin_memory

        # Set image size, patch size, and name
        for name, train_dataset in self.train_datasets.items():
            train_dataset.set_image_params(image_size, patch_size)
            train_dataset.set_name(name)
            if self.train_allow_orientation_swap is not None:
                train_dataset.allow_orientation_swap = self.train_allow_orientation_swap
        for name, test_dataset in self.test_datasets.items():
            test_dataset.set_image_params(image_size, patch_size)
            test_dataset.set_name(name)

        # Handle string reference to collate_fn
        if isinstance(collate_fn, str):
            module_path, function_name = collate_fn.rsplit(".", 1)
            module = __import__(module_path, fromlist=[function_name])
            self.collate_fn = getattr(module, function_name)
        else:
            self.collate_fn = collate_fn
        if self.train_loader_mode == "bounded_reusable":
            if self.collate_fn is not default_collate_fn:
                raise ValueError(
                    "train_loader_mode='bounded_reusable' requires dvlt.data.collate.default_collate_fn; "
                    "use data.train_loader_mode=batched for a custom batch schema"
                )
            if self.tokens_per_batch is None:
                raise ValueError("train_loader_mode='bounded_reusable' requires tokens_per_batch")
            if not self.enforce_images_per_batch_cap:
                raise ValueError(
                    "train_loader_mode='bounded_reusable' requires enforce_images_per_batch_cap=true "
                    "to derive a fixed buffer capacity"
                )

    def configure_eval_cache(self, reader: EvalCacheReader | None) -> None:
        """Attach a cache that was preflighted before model initialization."""
        if self.eval_cache_mode == "off":
            if reader is not None:
                raise EvalCacheError("Cannot attach an evaluation cache while eval_cache_mode='off'")
            self._eval_cache_reader = None
            return
        if reader is None:
            raise EvalCacheError("eval_cache_mode='readonly' requires a preflighted EvalCacheReader")
        self._eval_cache_reader = reader

    def configure_train_asset_cache(
        self,
        reader: TrainAssetCacheReader | None,
        *,
        allow_pilot: bool = False,
    ) -> None:
        """Attach a training-asset cache that was preflighted before model initialization."""
        if self.train_asset_cache_mode == "off":
            if reader is not None:
                raise TrainAssetCacheError("Cannot attach a training asset cache while mode='off'")
            self._train_asset_cache_reader = None
            return
        if reader is None:
            raise TrainAssetCacheError("train_asset_cache_mode='readonly' requires a preflighted cache")
        if tuple(self.train_asset_cache_datasets) != reader.dataset_names:
            raise TrainAssetCacheError(
                "Configured training cache datasets do not match the preflighted cache: "
                f"{self.train_asset_cache_datasets!r} != {reader.dataset_names!r}"
            )
        for name in reader.dataset_names:
            cached_dataset = reader.dataset(name)
            if cached_dataset.manifest.get("pilot", False) and not allow_pilot:
                raise TrainAssetCacheError(
                    f"Dataset {name!r} is a partial pilot cache and cannot be used for formal training"
                )
            dataset = self.train_datasets.get(name) if self.train_datasets is not None else None
            if dataset is None:
                if self.train_asset_cache_allow_disabled_datasets and name in self.disabled_train_datasets:
                    continue
                raise TrainAssetCacheError(f"Cached training dataset is not configured: {name!r}")
            configure = getattr(dataset, "configure_train_asset_cache", None)
            if configure is None:
                raise TrainAssetCacheError(
                    f"Training dataset {name!r} ({type(dataset).__name__}) does not support source-asset caching"
                )
            configure(cached_dataset)
        self._train_asset_cache_reader = reader

    def build_uncached_test_dataset(self, name: str) -> MultiSourceDataset:
        """Build the canonical deterministic evaluation dataset used by cache prewarm."""
        if name not in self.test_datasets:
            raise KeyError(f"Unknown test dataset {name!r}")
        return MultiSourceDataset({name: self.test_datasets[name]}, training=False, **self.test_config)

    def _build_test_dataset(self, name: str):
        if self.eval_cache_mode == "off":
            return self.build_uncached_test_dataset(name)
        if self._eval_cache_reader is None:
            raise EvalCacheError(
                "Readonly evaluation cache was not configured. Call prepare_readonly_eval_cache before creating loaders."
            )
        return CachedEvalDataset(self._eval_cache_reader, name)

    def _bounded_reusable_max_spatial_elements(self) -> int:
        """Return a fixed spatial capacity that preserves sampler semantics."""
        assert self.tokens_per_batch is not None
        max_target_height = int(self.image_size * self.aspect_ratios[1])
        max_target_height -= max_target_height % self.patch_size

        token_budget_elements = self.tokens_per_batch * self.patch_size**2
        max_single_sample_elements = self.images_per_element[1] * self.image_size * max_target_height

        # AdaptiveBatchSampler deliberately keeps at least one legal sample
        # even when that sample alone exceeds the token budget.
        return max(token_budget_elements, max_single_sample_elements)

    def configure_memory_train_sampler(self, spec: MemoryCapacityTrainSamplerSpec) -> None:
        """Receive the model-owned memory-capacity sampler spec before building the train loader."""

        if self._train_batch_sampler is not None:
            raise RuntimeError("memory-capacity sampler must be configured before creating the train dataloader")
        self.memory_train_sampler_spec = spec

    def build_source_orientation_manifest(
        self,
        *,
        workers: int = 16,
        force: bool = False,
    ):
        """Build the explicit manifest consumed by opt-in ``match_source`` training."""

        if not self.train_orientation_manifest:
            raise ValueError("data.train_orientation_manifest must be set before building the manifest")
        if self.train_asset_cache_mode == "readonly" and self._train_asset_cache_reader is None:
            raise TrainAssetCacheError(
                "Readonly training asset cache was not configured before building the orientation manifest"
            )
        return build_source_orientation_manifest(
            self.train_datasets,
            self.train_orientation_manifest,
            cache_revision=self.train_asset_cache_revision,
            repeat_factors=self.train_config.get("repeat_factors"),
            workers=workers,
            force=force,
        )

    def _load_source_orientation_manifest(self) -> LoadedSourceOrientationManifest | None:
        if self.train_target_orientation_mode != "match_source":
            return None
        if self._source_orientation_manifest is None:
            assert self.train_orientation_manifest is not None
            self._source_orientation_manifest = load_source_orientation_manifest(
                self.train_datasets,
                self.train_orientation_manifest,
                cache_revision=self.train_asset_cache_revision,
            )
        return self._source_orientation_manifest

    def assert_memory_sampler_step(self, expected_step: int) -> None:
        """Fail fast if the committed logical loader step diverges from Trainer global_step."""

        if not self.dynamic_memory_token_accounting:
            return
        if self._train_batch_sampler is None:
            raise RuntimeError("Capacity-aware train sampler has not been created")
        actual_step = self._train_batch_sampler.committed_next_logical_batch_step
        if actual_step != expected_step:
            raise RuntimeError(
                "Capacity-aware sampler/Trainer step mismatch: "
                f"sampler next logical batch step={actual_step}, Trainer expected={expected_step}"
            )

    def memory_training_metrics(
        self,
        batch,
        memory_capacity: int | None = None,
    ) -> dict[str, int | float | torch.Tensor]:
        """Compute opt-in and memory-capacity workload metrics from the actual training batch."""

        if not self.log_training_workload_metrics and memory_capacity is None:
            return {}
        images = batch[DataField.IMAGES]
        batch_size, views = images.shape[:2]
        height, width = images.shape[-2:]
        height_patches = height // self.patch_size
        width_patches = width // self.patch_size
        view_count = batch_size * views
        patch_tokens_per_view = height_patches * width_patches
        metrics = {}
        if self.log_training_workload_metrics:
            metrics.update(
                {
                    "batch_scenes": batch_size,
                    "batch_views": view_count,
                    "patch_tokens": view_count * patch_tokens_per_view,
                    "effective_tokens": view_count * (patch_tokens_per_view + self.tokens_per_image_overhead),
                    "target_height": height,
                    "target_width": width,
                    "target_portrait": float(height > width),
                }
            )
        if memory_capacity is None:
            return metrics
        sampled_patch_tokens_per_view = memory_capacity
        fixed_accounted_patch_tokens = max(self.tokens_per_image_overhead - MEMORY_BASE_TOKENS_PER_IMAGE, 0)
        accounted_patch_tokens_per_view = max(sampled_patch_tokens_per_view, fixed_accounted_patch_tokens)
        metrics.update(
            {
                "batch_views": view_count,
                "spatial_patch_tokens": view_count * patch_tokens_per_view,
                "num_sampled_patch_tokens": view_count * sampled_patch_tokens_per_view,
                "memory_capacity": sampled_patch_tokens_per_view,
                "accounted_patch_tokens": view_count * accounted_patch_tokens_per_view,
                "accounted_patch_tokens_per_view": accounted_patch_tokens_per_view,
                "effective_tokens": view_count
                * (patch_tokens_per_view + accounted_patch_tokens_per_view + MEMORY_BASE_TOKENS_PER_IMAGE),
            }
        )
        return metrics

    def train_dataloader(self, accelerator: Accelerator | None = None) -> DataLoader:
        assert self.train_datasets is not None, "train_datasets is not set"
        if self.train_asset_cache_mode == "readonly" and self._train_asset_cache_reader is None:
            raise TrainAssetCacheError(
                "Readonly training asset cache was not configured. Preflight it before creating loaders."
            )
        source_orientation_manifest = self._load_source_orientation_manifest()
        train_dataset = MultiSourceDataset(
            self.train_datasets,
            training=True,
            source_orientations=(
                source_orientation_manifest.sampling_orientations if source_orientation_manifest is not None else None
            ),
            source_orientation_manifest_fingerprint=(
                source_orientation_manifest.fingerprint if source_orientation_manifest is not None else None
            ),
            **self.train_config,
        )

        # Choose the appropriate sampler based on distributed training
        if accelerator is not None and accelerator.num_processes > 1:
            batch_sampler = DistributedAdaptiveBatchSampler(
                dataset=train_dataset,
                aspect_ratio_bounds=self.aspect_ratios,
                frames_per_sample_range=self.images_per_element,
                max_tokens_per_gpu=self.tokens_per_batch,
                tokens_per_image_overhead=self.tokens_per_image_overhead,
                max_frames_per_gpu=self.images_per_batch,
                enforce_max_frames_per_gpu=self.enforce_images_per_batch_cap,
                dynamic_memory_token_accounting=self.dynamic_memory_token_accounting,
                dynamic_memory_min_accounted_capacity_per_image=(self.dynamic_memory_min_accounted_capacity_per_image),
                memory_train_sampler_spec=self.memory_train_sampler_spec,
                image_size=self.image_size,
                patch_size=self.patch_size,
                portrait_probability=self.portrait_probability,
                target_orientation_mode=self.train_target_orientation_mode,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                infinite=self.infinite_sampling,
            )
        else:
            batch_sampler = AdaptiveBatchSampler(
                dataset=train_dataset,
                aspect_ratio_bounds=self.aspect_ratios,
                frames_per_sample_range=self.images_per_element,
                max_tokens_per_gpu=self.tokens_per_batch,
                tokens_per_image_overhead=self.tokens_per_image_overhead,
                max_frames_per_gpu=self.images_per_batch,
                enforce_max_frames_per_gpu=self.enforce_images_per_batch_cap,
                dynamic_memory_token_accounting=self.dynamic_memory_token_accounting,
                dynamic_memory_min_accounted_capacity_per_image=(self.dynamic_memory_min_accounted_capacity_per_image),
                memory_train_sampler_spec=self.memory_train_sampler_spec,
                image_size=self.image_size,
                patch_size=self.patch_size,
                portrait_probability=self.portrait_probability,
                target_orientation_mode=self.train_target_orientation_mode,
                infinite=self.infinite_sampling,
            )

        self._train_batch_sampler = batch_sampler

        # All loader modes use the same logical sampler and commit boundary.
        dataloader_kwargs = {
            "num_workers": self.train_num_workers,
            "device": accelerator.device if accelerator is not None else None,
            "non_blocking": True,
        }
        if self.train_num_workers > 0:
            dataloader_kwargs["prefetch_factor"] = self.train_prefetch_factor
            dataloader_kwargs["persistent_workers"] = True
            dataloader_kwargs["timeout"] = 600  # 10 min timeout to detect stalled workers before NCCL timeout
            dataloader_kwargs["multiprocessing_context"] = self.train_worker_start_method
            rank = accelerator.process_index if accelerator is not None else 0
            dataloader_kwargs["worker_init_fn"] = partial(_worker_init_fn, rank=rank)

        if self.train_loader_mode == "sample_parallel":
            train_dataloader = SampleParallelDataLoader(
                train_dataset,
                logical_batch_sampler=batch_sampler,
                collate_fn=self.collate_fn,
                pin_memory=self.pin_memory,
                logical_batch_lookahead=self.train_logical_batch_lookahead,
                **dataloader_kwargs,
            )
        elif self.train_loader_mode == "bounded_reusable":
            max_batch_elements = self.images_per_batch // self.images_per_element[0]
            max_spatial_elements = self._bounded_reusable_max_spatial_elements()
            train_dataloader = BoundedReusableDataLoader(
                train_dataset,
                logical_batch_sampler=batch_sampler,
                collate_fn=self.collate_fn,
                max_frames=self.images_per_batch,
                max_batch_elements=max_batch_elements,
                max_spatial_elements=max_spatial_elements,
                reusable_buffer_count=self.train_reusable_buffer_count,
                logical_batch_lookahead=self.train_logical_batch_lookahead,
                pin_memory=self.pin_memory,
                **dataloader_kwargs,
            )
        else:
            train_dataloader = AccelerateDataLoader(
                train_dataset,
                batch_sampler=batch_sampler,
                shuffle=False,
                collate_fn=self.collate_fn,
                pin_memory=self.pin_memory,
                **dataloader_kwargs,
            )

        # Register batch_sampler for checkpointing (saves epoch, RNG state, remaining indices)
        if accelerator is not None:
            accelerator.register_for_checkpointing(batch_sampler)

        return train_dataloader

    def test_dataloaders(self, accelerator: Accelerator | None = None) -> Dict[str, DataLoader]:
        assert self.test_datasets is not None, "test_datasets is not set"
        test_dataloaders = {}
        for name in self.test_datasets:
            dataloader_kwargs = {
                "dataset": self._build_test_dataset(name),
                "batch_size": 1,
                "shuffle": False,
                "collate_fn": self.collate_fn,
                "num_workers": self.test_num_workers,
                "pin_memory": self.pin_memory,
            }
            if self.test_num_workers > 0:
                rank = accelerator.process_index if accelerator is not None else 0
                dataloader_kwargs["worker_init_fn"] = partial(_worker_init_fn, rank=rank)
                dataloader_kwargs["multiprocessing_context"] = self.test_worker_start_method
            test_dataloader = DataLoader(**dataloader_kwargs)
            test_dataloaders[name] = test_dataloader
        # Only distribute evaluation if distributed_eval is True
        # When False, all GPUs process all samples independently to avoid NCCL deadlocks
        if accelerator is not None and self.distributed_eval:
            test_dataloaders = {k: accelerator.prepare(v) for k, v in test_dataloaders.items()}
        return test_dataloaders
