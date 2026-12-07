# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in
# LICENSES/VGGT-LICENSE.txt in the root of this source tree.
#
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified for LoopViM integration.

import random
from collections import deque
from typing import Iterator, List, Optional, Tuple

import torch
from accelerate.logging import get_logger
from rich.table import Table
from torch.utils.data import Dataset, DistributedSampler, Sampler

from dvlt.data.source_orientation import LANDSCAPE, PORTRAIT
from dvlt.util.console import render_table_to_text
from dvlt.util.memory_sampling import (
    MemoryCapacityTrainSamplerSpec,
    sample_memory_capacity,
)


logger = get_logger(__name__)


class AdaptiveBatchSampler(Sampler):
    """
    Dynamic batch sampler that adjusts batch size, aspect ratio, and image number
    for each batch based on randomly generated parameters.

    This sampler generates batches where each batch has a consistent aspect ratio
    and image number, but these parameters vary between batches. The batch size
    is calculated as max_frames_per_gpu // image_num to respect GPU memory limits.

    Additionally, if max_tokens_per_gpu is set, the sampler will optimize the batch
    size to maximize token utilization.

    Args:
        dataset: The dataset to sample from
        aspect_ratio_bounds: [min, max] range for aspect ratio generation
        frames_per_sample_range: [min, max] range for number of images per sample
        max_frames_per_gpu: Maximum number of images that can fit in GPU memory
        max_tokens_per_gpu: Maximum number of tokens that can fit in GPU memory.
                           If None, uses simpler mode without token optimization.
        image_size: Base image size (default: 512)
        patch_size: Vision transformer patch size (default: 16)
        shuffle: Whether to shuffle the dataset indices
        seed: Random seed for reproducible sampling
        epoch: Initial epoch number for seeding
        drop_last: Whether to drop the last incomplete batch (default: False)
        infinite: Whether to repeat the dataset indices indefinitely (default: True)
            This setting still uses epochs but avoids the dataloader iterator from
            being exhausted, so that the prefetch queue is never empty.
    """

    def __init__(
        self,
        dataset: Dataset,
        aspect_ratio_bounds: List[float],
        frames_per_sample_range: List[int],
        max_frames_per_gpu: int = 48,
        max_tokens_per_gpu: Optional[int] = None,
        image_size: int = 512,
        patch_size: int = 16,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
        drop_last: bool = False,
        infinite: bool = True,
        tokens_per_image_overhead: int = 0,
        enforce_max_frames_per_gpu: bool = False,
        dynamic_memory_token_accounting: bool = False,
        dynamic_memory_min_accounted_capacity_per_image: int = 0,
        memory_train_sampler_spec: MemoryCapacityTrainSamplerSpec | None = None,
        portrait_probability: float = 0.0,
        target_orientation_mode: str = "random",
    ) -> None:
        self.dataset = dataset
        self.aspect_ratio_bounds = aspect_ratio_bounds
        self.frames_per_sample_range = frames_per_sample_range
        self.max_frames_per_gpu = max_frames_per_gpu
        self.image_size = image_size
        self.patch_size = patch_size
        self.shuffle = shuffle
        self.seed = seed
        self.max_tokens_per_gpu = max_tokens_per_gpu
        if tokens_per_image_overhead < 0:
            raise ValueError(f"tokens_per_image_overhead must be non-negative, got {tokens_per_image_overhead}")
        self.tokens_per_image_overhead = tokens_per_image_overhead
        self.enforce_max_frames_per_gpu = enforce_max_frames_per_gpu
        self.dynamic_memory_token_accounting = dynamic_memory_token_accounting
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
        self.dynamic_memory_min_accounted_capacity_per_image = dynamic_memory_min_accounted_capacity_per_image
        self.memory_train_sampler_spec = memory_train_sampler_spec
        if isinstance(portrait_probability, bool) or not isinstance(portrait_probability, (int, float)):
            raise ValueError(f"portrait_probability must be a number in [0, 1], got {portrait_probability!r}")
        if not 0.0 <= float(portrait_probability) <= 1.0:
            raise ValueError(f"portrait_probability must be in [0, 1], got {portrait_probability}")
        if portrait_probability > 0 and (self.aspect_ratio_bounds[0] <= 0 or self.aspect_ratio_bounds[1] > 1):
            raise ValueError(
                "portrait_probability > 0 requires short/long aspect_ratio_bounds within (0, 1], "
                f"got {self.aspect_ratio_bounds}"
            )
        self.portrait_probability = float(portrait_probability)
        if target_orientation_mode not in {"random", "match_source"}:
            raise ValueError(
                f"target_orientation_mode must be 'random' or 'match_source', got {target_orientation_mode!r}"
            )
        if target_orientation_mode == "match_source":
            if self.portrait_probability != 0.0:
                raise ValueError("target_orientation_mode='match_source' requires portrait_probability=0")
            if not bool(getattr(dataset, "has_source_orientations", False)):
                raise ValueError("target_orientation_mode='match_source' requires dataset source orientations")
            if not getattr(dataset, "source_orientation_manifest_fingerprint", None):
                raise ValueError("match_source dataset is missing its orientation manifest fingerprint")
        self.target_orientation_mode = target_orientation_mode
        self.source_orientation_manifest_fingerprint = getattr(dataset, "source_orientation_manifest_fingerprint", None)
        if self.dynamic_memory_token_accounting:
            if self.memory_train_sampler_spec is None:
                raise ValueError("dynamic_memory_token_accounting requires a memory_train_sampler_spec")
            if self.max_tokens_per_gpu is None:
                raise ValueError("dynamic_memory_token_accounting requires max_tokens_per_gpu")
        self.drop_last = drop_last
        self.infinite = infinite
        self._next_logical_batch_step = 0
        self.last_memory_capacity: int | None = None

        # RNG for parameter generation and per-sample seeds. Each dataset sample
        # receives a deterministic seed derived from this RNG, making in-worker
        # randomness (view selection, frame selection, augmentation) reproducible
        # across checkpoint/resume cycles.
        self.param_rng = random.Random()
        self.orientation_rng = random.Random()
        self.landscape_indices: list[int] = []
        self.portrait_indices: list[int] = []

        # Prefetch-aware state tracking: the DataLoader prefetches batches, advancing
        # the sampler state ahead of what the training loop has actually consumed.
        # We snapshot state after each yielded batch and "commit" when the training
        # loop consumes it, so state_dict() always reflects training loop position.
        self._state_snapshots: deque = deque()
        self._committed_state: Optional[dict] = None

        self.set_epoch(epoch)

        # Print out dataset distribution
        if len(self.cumulative_sizes) > 1:
            # Create a table showing dataset distribution
            table = Table(title="Dataset Distribution", show_header=True, header_style="bold magenta")
            table.add_column("Dataset", style="cyan", justify="center")
            table.add_column("Size", style="green", justify="right")
            table.add_column("Repeat", style="blue", justify="right")
            table.add_column("Samples/Epoch", style="purple", justify="right")
            table.add_column("Epoch %", style="yellow", justify="right")

            dataset_sizes = [
                size - self.cumulative_sizes[i - 1] if i > 0 else size for i, size in enumerate(self.cumulative_sizes)
            ]

            # Calculate samples per epoch based on repeat factors
            if self.repeat_factors is not None:
                samples_per_epoch = [
                    int(size * rf) for size, rf in zip(dataset_sizes, self.repeat_factors, strict=False)
                ]
            else:
                samples_per_epoch = dataset_sizes
            total_samples = sum(samples_per_epoch)

            for i, size in enumerate(dataset_sizes):
                repeat_factor = self.repeat_factors[i] if self.repeat_factors is not None else 1.0
                samples = samples_per_epoch[i]
                proportion = (samples / total_samples) * 100 if total_samples > 0 else 0
                table.add_row(
                    f"{self.dataset.names[i] if hasattr(self.dataset, 'names') else i}",
                    f"{size:,}",
                    f"×{repeat_factor:.2f}",
                    f"{samples:,}",
                    f"{proportion:.2f}%",
                )

            # Add total row
            table.add_section()
            table.add_row(
                "TOTAL",
                f"{sum(dataset_sizes):,}",
                "-",
                f"{total_samples:,}",
                "100.00%",
                style="bold",
            )

            logger.info(render_table_to_text(table))

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for reproducible sampling.

        This method should be called at the beginning of each epoch to ensure
        proper randomization while maintaining reproducibility across runs.

        Always clears indices to start the epoch fresh. For mid-epoch resume,
        use load_state_dict() instead, which restores saved indices.

        Args:
            epoch: The current epoch number
        """
        self._set_epoch_state(epoch, clear_prefetch_state=True)

    def _set_epoch_state(self, epoch: int, *, clear_prefetch_state: bool) -> None:
        """Reset epoch-local generation state, optionally discarding explicit-reset prefetch."""

        self.epoch = epoch
        self.indices = []
        self.landscape_indices = []
        self.portrait_indices = []
        self.param_rng.seed(self.seed + epoch)
        if self.target_orientation_mode == "match_source":
            self.orientation_rng.seed(self.seed + 1_000_003 + epoch)
        if clear_prefetch_state:
            self._state_snapshots.clear()
            self._committed_state = None

    def _advance_epoch(self) -> None:
        """Advance after exhaustion without dropping batches already queued by worker prefetch."""

        self._set_epoch_state(self.epoch + 1, clear_prefetch_state=False)

    def _next_epoch_param_rng_state(self):
        """Return the RNG state represented by a checkpoint at an exhausted epoch boundary."""

        next_epoch_rng = random.Random(self.seed + self.epoch + 1)
        return next_epoch_rng.getstate()

    def _next_epoch_orientation_rng_state(self):
        next_epoch_rng = random.Random(self.seed + 1_000_003 + self.epoch + 1)
        return next_epoch_rng.getstate()

    def commit_batch(self):
        """Mark the oldest prefetched batch as consumed by the training loop.

        Called by the dataloader after each batch is yielded to the user.
        This keeps the committed state in sync with actual training progress,
        regardless of how many batches the DataLoader has prefetched ahead.
        """
        if self._state_snapshots:
            self._committed_state = self._state_snapshots.popleft()

    def state_dict(self):
        """
        Return state for checkpointing.

        Returns the last committed state (matching training loop position) rather
        than the sampler's current internal state, which may be ahead due to
        DataLoader prefetching. This prevents skipping batches on resume.

        Stores only the count of remaining indices rather than the full list,
        significantly reducing checkpoint size. Indices are deterministically
        regenerated on restore based on epoch and seed.
        """
        if self._committed_state is not None:
            return dict(self._committed_state)
        if self.target_orientation_mode == "match_source":
            state = {
                "orientation_mode": "match_source",
                "orientation_manifest_fingerprint": self.source_orientation_manifest_fingerprint,
                "landscape_num_remaining": len(self.landscape_indices),
                "portrait_num_remaining": len(self.portrait_indices),
                "num_remaining": len(self.landscape_indices) + len(self.portrait_indices),
                "epoch": self.epoch,
                "param_rng_state": self.param_rng.getstate(),
                "orientation_rng_state": self.orientation_rng.getstate(),
            }
            if self.dynamic_memory_token_accounting:
                state["next_logical_batch_step"] = self._next_logical_batch_step
            return state
        state = {
            "num_remaining": len(self.indices),
            "epoch": self.epoch,
            "param_rng_state": self.param_rng.getstate(),
        }
        if self.dynamic_memory_token_accounting:
            state["next_logical_batch_step"] = self._next_logical_batch_step
        return state

    @property
    def committed_next_logical_batch_step(self) -> int:
        """Optimizer step for which the next user-consumed logical batch will be generated."""

        if self._committed_state is not None:
            return self._committed_state.get("next_logical_batch_step", self._next_logical_batch_step)
        return self._next_logical_batch_step

    def load_state_dict(self, state_dict):
        """
        Load state from checkpoint.

        Regenerates the full indices list deterministically and truncates to
        the saved position.
        """
        self.epoch = state_dict.get("epoch", 0)
        self._state_snapshots.clear()
        self._committed_state = None

        checkpoint_orientation_mode = state_dict.get("orientation_mode", "random")
        if checkpoint_orientation_mode != self.target_orientation_mode:
            raise ValueError(
                "Sampler orientation-mode mismatch: "
                f"checkpoint={checkpoint_orientation_mode!r}, current={self.target_orientation_mode!r}"
            )
        if self.target_orientation_mode == "match_source":
            checkpoint_fingerprint = state_dict.get("orientation_manifest_fingerprint")
            if checkpoint_fingerprint != self.source_orientation_manifest_fingerprint:
                raise ValueError(
                    "Source-orientation manifest fingerprint changed across resume: "
                    f"{checkpoint_fingerprint!r} != {self.source_orientation_manifest_fingerprint!r}"
                )

        # Restore param_rng state (critical for batch parameter and sample seed generation)
        self.param_rng.setstate(state_dict["param_rng_state"])
        if self.target_orientation_mode == "match_source":
            if "orientation_rng_state" not in state_dict:
                raise ValueError("match_source sampler checkpoint is missing orientation_rng_state")
            self.orientation_rng.setstate(state_dict["orientation_rng_state"])
        if self.dynamic_memory_token_accounting and "next_logical_batch_step" not in state_dict:
            raise ValueError(
                "Capacity-aware sampler checkpoint is missing next_logical_batch_step; "
                "resume from a checkpoint created with Capacity-aware packing"
            )
        self._next_logical_batch_step = state_dict.get("next_logical_batch_step", 0)

        if self.target_orientation_mode == "match_source":
            landscape_remaining = state_dict.get("landscape_num_remaining", 0)
            portrait_remaining = state_dict.get("portrait_num_remaining", 0)
            if landscape_remaining > 0 or portrait_remaining > 0:
                self._generate_indices()
                if landscape_remaining > len(self.landscape_indices) or portrait_remaining > len(self.portrait_indices):
                    raise ValueError("match_source sampler checkpoint has invalid remaining bucket counts")
                self.landscape_indices = self.landscape_indices[:landscape_remaining]
                self.portrait_indices = self.portrait_indices[:portrait_remaining]
            else:
                self.indices = []
                self.landscape_indices = []
                self.portrait_indices = []
            return

        num_remaining = state_dict.get("num_remaining", 0)
        if num_remaining > 0:
            # Generate full indices list deterministically
            # (uses epoch and seed internally)
            self._generate_indices()

            # Truncate to keep only remaining indices
            # Since we pop from the end, remaining indices are at the front
            self.indices = self.indices[:num_remaining]
        else:
            self.indices = []

    @property
    def repeat_factors(self) -> Optional[List[float]]:
        if hasattr(self.dataset, "repeat_factors"):
            return self.dataset.repeat_factors
        else:
            return None

    @property
    def cumulative_sizes(self) -> List[int]:
        if hasattr(self.dataset, "cumulative_sizes"):
            return self.dataset.cumulative_sizes
        else:
            return [len(self.dataset)]

    def _target_hw(self, aspect_ratio: float, source_orientation: str | None = None) -> Tuple[int, int]:
        """Convert a sampled short/long ratio into a patch-aligned target shape."""

        short_size = int(self.image_size * aspect_ratio)
        if short_size % self.patch_size != 0:
            short_size = (short_size // self.patch_size) * self.patch_size
        short_size = max(self.patch_size, short_size)
        landscape_hw = (short_size, self.image_size)
        if self.target_orientation_mode == "match_source":
            if source_orientation == PORTRAIT:
                return landscape_hw[::-1]
            if source_orientation != LANDSCAPE:
                raise ValueError(f"Expected a source orientation, got {source_orientation!r}")
            return landscape_hw
        if (
            self.portrait_probability > 0
            and short_size != self.image_size
            and self.param_rng.random() < self.portrait_probability
        ):
            return landscape_hw[::-1]
        return landscape_hw

    def _generate_parameters(self, source_orientation: str | None = None) -> Tuple[int, Tuple[int, int], int]:
        """
        Generate dynamic parameters for a batch.

        Returns:
            Tuple of (image_num, target_hw, batch_size) for the current batch
        """
        image_num = self.param_rng.randint(self.frames_per_sample_range[0], self.frames_per_sample_range[1])
        aspect_ratio = round(self.param_rng.uniform(self.aspect_ratio_bounds[0], self.aspect_ratio_bounds[1]), 2)
        target_hw = self._target_hw(aspect_ratio, source_orientation=source_orientation)

        # Calculate initial batch_size from max_frames_per_gpu
        batch_size = max(1, self.max_frames_per_gpu // image_num)

        # If max_tokens_per_gpu is not set, use old behavior (no token optimization)
        if self.max_tokens_per_gpu is None:
            return image_num, target_hw, batch_size

        # Token-based optimization
        # Calculate tokens per image for this aspect ratio
        target_height, target_width = target_hw
        height_patches = target_height // self.patch_size
        width_patches = target_width // self.patch_size
        spatial_tokens_per_image = height_patches * width_patches
        tokens_per_image = spatial_tokens_per_image + self.tokens_per_image_overhead
        if self.dynamic_memory_token_accounting:
            assert self.memory_train_sampler_spec is not None
            actual_memory_capacity = sample_memory_capacity(
                self.memory_train_sampler_spec,
                self._next_logical_batch_step,
            )
            if actual_memory_capacity is None:
                raise ValueError("Dynamic token accounting requires an explicit memory capacity")
            self.last_memory_capacity = actual_memory_capacity
            tokens_per_image += max(actual_memory_capacity, self.dynamic_memory_min_accounted_capacity_per_image)

        if self.enforce_max_frames_per_gpu:
            token_batch_size = max(1, self.max_tokens_per_gpu // (image_num * tokens_per_image))
            return image_num, target_hw, min(batch_size, token_batch_size)

        # Optimize batch_size and image_num to maximize token utilization
        current_tokens = batch_size * image_num * tokens_per_image

        # If we exceed max tokens, reduce batch_size (prefer reducing batch_size over image_num)
        if current_tokens > self.max_tokens_per_gpu:
            batch_size = max(1, self.max_tokens_per_gpu // (image_num * tokens_per_image))
            current_tokens = batch_size * image_num * tokens_per_image

        # Try to increase batch_size to better utilize available tokens
        # Only increase if we can fit at least one more full batch item
        elif current_tokens < self.max_tokens_per_gpu:
            optimal_batch_size = self.max_tokens_per_gpu // (image_num * tokens_per_image)
            # Only increase batch_size if it improves utilization by at least 10%
            if optimal_batch_size > batch_size:
                new_tokens = optimal_batch_size * image_num * tokens_per_image
                if new_tokens <= self.max_tokens_per_gpu:
                    batch_size = optimal_batch_size

        return image_num, target_hw, batch_size

    def _generate_indices(self) -> None:
        """
        Generate and store dataset indices for the current epoch.

        When repeat_factors are provided, each value determines
        how many times samples from that dataset are seen per epoch:
        - repeat_factor = 1.0: each sample seen once (natural distribution)
        - repeat_factor = 2.0: each sample seen twice (oversampling)
        - repeat_factor = 0.5: half the samples seen once (undersampling)
        - repeat_factor = 0.0: skip this dataset entirely

        Samples are drawn using repeated permutations for oversampling and
        random subsampling for undersampling.

        Stores indices in self.indices for consumption via popping.

        Uses a local generator seeded by epoch and seed for deterministic
        index generation, enabling efficient checkpoint/resume.
        """
        # Create local generator for deterministic index generation
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        total_size = len(self.dataset)

        if self.repeat_factors is not None and len(self.cumulative_sizes) > 1:
            cumulative_sizes = torch.LongTensor(self.cumulative_sizes)
            dataset_low = torch.cat([torch.zeros(1, dtype=torch.long), cumulative_sizes[:-1]])

            all_indices = []
            for i, repeat_factor in enumerate(self.repeat_factors):
                if repeat_factor == 0:
                    continue

                low = dataset_low[i].item()
                high = cumulative_sizes[i].item()
                base_indices = torch.arange(low, high)
                dataset_size = len(base_indices)

                # repeat_factor directly controls repetition
                full_repeats = int(repeat_factor)
                fractional_part = repeat_factor - full_repeats

                dataset_indices = []

                # Add full repetitions, each with different random permutation
                for _ in range(full_repeats):
                    perm = torch.randperm(dataset_size, generator=generator)
                    dataset_indices.append(base_indices[perm])

                # Add fractional part as random subsample
                if fractional_part > 0:
                    subsample_size = int(dataset_size * fractional_part)
                    perm = torch.randperm(dataset_size, generator=generator)
                    dataset_indices.append(base_indices[perm[:subsample_size]])

                if dataset_indices:
                    all_indices.append(torch.cat(dataset_indices))

            if not all_indices:
                raise ValueError("No indices to sample from")
            indices = torch.cat(all_indices)
        else:
            indices = torch.arange(total_size, dtype=torch.long)

        if self.shuffle:
            # Convert to torch tensor for randperm
            indices = indices[torch.randperm(len(indices), generator=generator)]

        # Reverse so that pop() yields indices in correct order (0, 1, 2, ... for shuffle=False)
        self.indices = indices.tolist()[::-1]
        if self.target_orientation_mode == "match_source":
            self.landscape_indices = []
            self.portrait_indices = []
            for index in self.indices:
                orientation = self.dataset.source_orientation(index)
                if orientation == LANDSCAPE:
                    self.landscape_indices.append(index)
                elif orientation == PORTRAIT:
                    self.portrait_indices.append(index)
                else:
                    raise ValueError(f"Unexpected source orientation {orientation!r} for index {index}")
            self.indices = []
            if not self.landscape_indices and not self.portrait_indices:
                raise ValueError("No landscape or portrait indices are available for match_source sampling")

    def _create_batches(self) -> Iterator[List[Tuple[int, int, Tuple[int, int], int]]]:
        """
        Create batches by popping indices from self.indices.

        Each batch contains tuples of (index, image_num, target_hw, sample_seed)
        where all tuples in a batch share the same image_num and target shape.
        The sample_seed makes in-worker randomness deterministic across resume.

        After each yielded batch, a state snapshot is pushed so that
        commit_batch() can track which batches the training loop has consumed.

        Yields:
            Batches as lists of (index, image_num, target_hw, sample_seed) tuples
        """
        if self.target_orientation_mode == "match_source":
            yield from self._create_source_matched_batches()
            return

        while self.indices:
            image_num, target_hw, batch_size = self._generate_parameters()

            batch = []
            for _ in range(batch_size):
                if not self.indices:
                    break
                idx = self.indices.pop()
                sample_seed = self.param_rng.randint(0, 2**31 - 1)
                batch.append((idx, image_num, target_hw, sample_seed))

            # Yield batch if it's complete, or if drop_last=False and it's non-empty
            if len(batch) == batch_size or (not self.drop_last and batch):
                self._next_logical_batch_step += 1
                epoch_exhausted = not self.indices
                state = {
                    "num_remaining": len(self.indices),
                    "epoch": self.epoch + int(epoch_exhausted),
                    "param_rng_state": (
                        self._next_epoch_param_rng_state() if epoch_exhausted else self.param_rng.getstate()
                    ),
                }
                if self.dynamic_memory_token_accounting:
                    state["next_logical_batch_step"] = self._next_logical_batch_step
                self._state_snapshots.append(state)
                yield batch

    def _choose_source_orientation(self) -> str:
        landscape_remaining = len(self.landscape_indices)
        portrait_remaining = len(self.portrait_indices)
        if landscape_remaining == 0:
            return PORTRAIT
        if portrait_remaining == 0:
            return LANDSCAPE
        portrait_probability = portrait_remaining / (landscape_remaining + portrait_remaining)
        return PORTRAIT if self.orientation_rng.random() < portrait_probability else LANDSCAPE

    def _create_source_matched_batches(self) -> Iterator[List[Tuple[int, int, Tuple[int, int], int]]]:
        """Consume homogeneous source-orientation buckets with one shared global schedule."""

        while self.landscape_indices or self.portrait_indices:
            source_orientation = self._choose_source_orientation()
            image_num, target_hw, batch_size = self._generate_parameters(source_orientation)
            source_indices = self.portrait_indices if source_orientation == PORTRAIT else self.landscape_indices

            batch = []
            for _ in range(batch_size):
                if not source_indices:
                    break
                idx = source_indices.pop()
                sample_seed = self.param_rng.randint(0, 2**31 - 1)
                batch.append((idx, image_num, target_hw, sample_seed))

            if len(batch) == batch_size or (not self.drop_last and batch):
                self._next_logical_batch_step += 1
                epoch_exhausted = not self.landscape_indices and not self.portrait_indices
                state = {
                    "orientation_mode": "match_source",
                    "orientation_manifest_fingerprint": self.source_orientation_manifest_fingerprint,
                    "landscape_num_remaining": len(self.landscape_indices),
                    "portrait_num_remaining": len(self.portrait_indices),
                    "num_remaining": len(self.landscape_indices) + len(self.portrait_indices),
                    "epoch": self.epoch + int(epoch_exhausted),
                    "param_rng_state": (
                        self._next_epoch_param_rng_state() if epoch_exhausted else self.param_rng.getstate()
                    ),
                    "orientation_rng_state": (
                        self._next_epoch_orientation_rng_state() if epoch_exhausted else self.orientation_rng.getstate()
                    ),
                }
                if self.dynamic_memory_token_accounting:
                    state["next_logical_batch_step"] = self._next_logical_batch_step
                self._state_snapshots.append(state)
                yield batch

    def __iter__(self) -> Iterator[List[Tuple[int, int, Tuple[int, int], int]]]:
        """
        Iterate over batches for one epoch.

        If indices were restored via load_state_dict() (mid-epoch resume),
        continues from where it left off. Otherwise generates fresh indices.

        Auto-increments epoch after finishing all batches to ensure proper
        RNG seeding for the next epoch.

        If infinite is True, the sampler will continue to yield batches indefinitely.

        Yields:
            Batches as lists of (index, image_num, target_hw, sample_seed) tuples
        """
        while True:
            # Generate indices if not already present (e.g., from load_state_dict)
            if self.target_orientation_mode == "match_source":
                has_indices = bool(self.landscape_indices or self.portrait_indices)
            else:
                has_indices = bool(self.indices)
            if not has_indices:
                self._generate_indices()

            # Yield all batches for this epoch
            yield from self._create_batches()

            # Auto-increment epoch after completing all batches
            # This ensures the next iteration uses a different RNG seed
            self._advance_epoch()

            if not self.infinite:
                break

    def __len__(self) -> int:
        """Approximate number of batches (batch sizes vary dynamically)."""
        avg_image_num = (self.frames_per_sample_range[0] + self.frames_per_sample_range[1]) / 2
        avg_batch_size = max(1, self.max_frames_per_gpu // avg_image_num)
        dataset_size = len(self.dataset)
        batch_size = int(avg_batch_size)
        if self.drop_last:
            return max(1, dataset_size // batch_size)
        else:
            return max(1, (dataset_size + batch_size - 1) // batch_size)


class DistributedAdaptiveBatchSampler(AdaptiveBatchSampler, DistributedSampler):
    """
    Dynamic batch sampler for distributed training.

    Combines the functionality of AdaptiveBatchSampler with DistributedSampler
    to enable dynamic batching in multi-GPU distributed training scenarios.

    This sampler ensures that:
    - Each GPU gets a disjoint subset of the dataset (via DistributedSampler)
    - Dynamic parameters are synchronized across all GPUs
    - When max_tokens_per_gpu is set: batch sizes and image_num are optimized
      to maximize GPU token utilization
    - When max_tokens_per_gpu is None: uses simpler batch_size = max_frames_per_gpu // image_num

    Args:
        dataset: The dataset to sample from
        aspect_ratio_bounds: [min, max] range for aspect ratio generation
        frames_per_sample_range: [min, max] range for number of images per sample
        max_frames_per_gpu: Maximum number of images that can fit in GPU memory
        max_tokens_per_gpu: Maximum number of tokens that can fit in GPU memory.
                           If None, uses simpler mode without token optimization.
        image_size: Base image size (default: 512)
        patch_size: Vision transformer patch size (default: 16)
        num_replicas: Number of processes participating in distributed training.
                     If None, uses torch.distributed.get_world_size()
        rank: Rank of the current process. If None, uses torch.distributed.get_rank()
        shuffle: Whether to shuffle the dataset indices
        seed: Random seed for reproducible sampling
        drop_last: Whether to drop the last incomplete batch
        epoch: Initial epoch number for seeding
        infinite: Whether to repeat the dataset indices indefinitely (default: True)
            This setting still uses epochs but avoids the dataloader iterator from
            being exhausted, so that the prefetch queue is never empty.
    """

    def __init__(
        self,
        dataset: Dataset,
        aspect_ratio_bounds: List[float],
        frames_per_sample_range: List[int],
        max_frames_per_gpu: int = 48,
        max_tokens_per_gpu: Optional[int] = None,
        image_size: int = 512,
        patch_size: int = 16,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
        epoch: int = 0,
        infinite: bool = True,
        tokens_per_image_overhead: int = 0,
        enforce_max_frames_per_gpu: bool = False,
        dynamic_memory_token_accounting: bool = False,
        dynamic_memory_min_accounted_capacity_per_image: int = 0,
        memory_train_sampler_spec: MemoryCapacityTrainSamplerSpec | None = None,
        portrait_probability: float = 0.0,
        target_orientation_mode: str = "random",
    ) -> None:
        # Initialize AdaptiveBatchSampler
        AdaptiveBatchSampler.__init__(
            self,
            dataset=dataset,
            aspect_ratio_bounds=aspect_ratio_bounds,
            frames_per_sample_range=frames_per_sample_range,
            max_frames_per_gpu=max_frames_per_gpu,
            max_tokens_per_gpu=max_tokens_per_gpu,
            image_size=image_size,
            patch_size=patch_size,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            drop_last=drop_last,
            infinite=infinite,
            tokens_per_image_overhead=tokens_per_image_overhead,
            enforce_max_frames_per_gpu=enforce_max_frames_per_gpu,
            dynamic_memory_token_accounting=dynamic_memory_token_accounting,
            dynamic_memory_min_accounted_capacity_per_image=(dynamic_memory_min_accounted_capacity_per_image),
            memory_train_sampler_spec=memory_train_sampler_spec,
            portrait_probability=portrait_probability,
            target_orientation_mode=target_orientation_mode,
        )

        # Initialize DistributedSampler
        DistributedSampler.__init__(self, dataset, num_replicas, rank, shuffle, seed, drop_last)

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for both dynamic and distributed functionality.

        This ensures that both the dynamic parameter generation and the
        distributed sampling are properly seeded for the given epoch.

        Args:
            epoch: The current epoch number
        """
        AdaptiveBatchSampler.set_epoch(self, epoch)
        DistributedSampler.set_epoch(self, epoch)

    def state_dict(self):
        """Return state for checkpointing (delegates to parent class)."""
        return AdaptiveBatchSampler.state_dict(self)

    def load_state_dict(self, state_dict):
        """Load state from checkpoint (delegates to parent class)."""
        AdaptiveBatchSampler.load_state_dict(self, state_dict)

    def _generate_indices(self) -> None:
        """
        Generate distributed indices for this rank.

        For non-weighted sampling, uses DistributedSampler's built-in logic.
        For weighted sampling, generates weighted indices then distributes.
        """
        if self.target_orientation_mode == "match_source":
            AdaptiveBatchSampler._generate_indices(self)
            self.landscape_indices = self._pad_and_shard_orientation_bucket(self.landscape_indices)
            self.portrait_indices = self._pad_and_shard_orientation_bucket(self.portrait_indices)
        elif self.repeat_factors is None or len(self.cumulative_sizes) <= 1:
            # Use DistributedSampler's built-in logic (handles padding and distribution)
            self.indices = list(DistributedSampler.__iter__(self))
            # Reverse so that pop() yields indices in correct order (consistent with parent class)
            self.indices = self.indices[::-1]
        else:
            # Weighted sampling: generate indices then distribute
            AdaptiveBatchSampler._generate_indices(self)

            # Pad to make evenly divisible by num_replicas
            total_size = len(self.indices)
            num_samples_per_rank = (total_size + self.num_replicas - 1) // self.num_replicas
            padded_size = num_samples_per_rank * self.num_replicas

            if padded_size > total_size:
                self.indices = self.indices + self.indices[: padded_size - total_size]

            # Distribute across ranks
            self.indices = self.indices[self.rank :: self.num_replicas]

    def _pad_and_shard_orientation_bucket(self, indices: list[int]) -> list[int]:
        if not indices:
            return []
        total_size = len(indices)
        num_samples_per_rank = (total_size + self.num_replicas - 1) // self.num_replicas
        padded_size = num_samples_per_rank * self.num_replicas
        if padded_size > total_size:
            padding = (indices * ((padded_size - total_size + total_size - 1) // total_size))[
                : padded_size - total_size
            ]
            indices = indices + padding
        return indices[self.rank :: self.num_replicas]
