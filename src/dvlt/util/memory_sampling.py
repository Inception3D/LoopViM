# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

"""Deterministic training-time samplers for direct memory capacities."""

import math
from dataclasses import dataclass
from typing import Iterable

import torch


MEMORY_CAPACITY_TRAIN_SEED = 2_000_033
MEMORY_BASE_TOKENS_PER_IMAGE = 32


@dataclass(frozen=True)
class MemoryCapacityTrainSamplerSpec:
    """Normalized specification for memory capacity sampling."""

    mode: str
    memory_capacity: int | None
    memory_capacities: tuple[int, ...] | None = None
    beta_a: float | None = None
    beta_b: float | None = None
    seed: int = MEMORY_CAPACITY_TRAIN_SEED

    @property
    def is_dynamic(self) -> bool:
        return self.mode != "fixed"


def _positive_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AssertionError(f"{name} must be a positive int, got {value!r}")
    return value


def _positive_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise AssertionError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _normalize_memory_capacities(memory_capacities: Iterable[int] | None) -> tuple[int, ...] | None:
    if memory_capacities is None:
        return None
    if isinstance(memory_capacities, (str, bytes)):
        raise AssertionError(
            "train_memory_capacities must be a non-empty strictly increasing sequence of positive ints"
        )
    try:
        normalized = tuple(memory_capacities)
    except TypeError as exc:
        raise AssertionError(
            "train_memory_capacities must be a non-empty strictly increasing sequence of positive ints"
        ) from exc
    if not normalized:
        raise AssertionError("train_memory_capacities must not be empty")
    if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in normalized):
        raise AssertionError("train_memory_capacities must contain only positive ints, " f"got {normalized!r}")
    if any(current >= following for current, following in zip(normalized, normalized[1:], strict=False)):
        raise AssertionError("train_memory_capacities must be strictly increasing and unique, " f"got {normalized!r}")
    return normalized


def build_memory_capacity_train_sampler_spec(
    *,
    memory_capacity: int | None,
    memory_capacities: Iterable[int] | None = None,
    sampling: str | None = None,
    beta_a: float = 2.0,
    beta_b: float = 1.0,
) -> MemoryCapacityTrainSamplerSpec:
    """Validate memory capacity configuration shared by training and inference."""

    if memory_capacity is not None:
        memory_capacity = _positive_int(memory_capacity, "memory_capacity")
    normalized_counts = _normalize_memory_capacities(memory_capacities)
    if sampling not in (None, "indexed_beta"):
        raise AssertionError("train_memory_capacity_sampling must be None or 'indexed_beta', " f"got {sampling!r}")
    if normalized_counts is None:
        if sampling is not None:
            raise AssertionError("train_memory_capacity_sampling requires train_memory_capacities")
        return MemoryCapacityTrainSamplerSpec(mode="fixed", memory_capacity=memory_capacity)
    if memory_capacity is None:
        raise AssertionError("train_memory_capacities requires memory_capacity for inference")
    if sampling != "indexed_beta":
        raise AssertionError("train_memory_capacities requires train_memory_capacity_sampling='indexed_beta'")
    return MemoryCapacityTrainSamplerSpec(
        mode="indexed_beta",
        memory_capacity=memory_capacity,
        memory_capacities=normalized_counts,
        beta_a=_positive_number(beta_a, "train_memory_capacity_beta_a"),
        beta_b=_positive_number(beta_b, "train_memory_capacity_beta_b"),
    )


def sample_memory_capacity(spec: MemoryCapacityTrainSamplerSpec, step: int) -> int | None:
    """Sample memory capacity for this training step using a separate random generator."""

    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step!r}")
    if spec.mode == "fixed":
        return spec.memory_capacity
    if spec.mode == "indexed_beta":
        assert spec.memory_capacities is not None
        assert spec.beta_a is not None
        assert spec.beta_b is not None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(spec.seed + step)
        gamma_a = torch._standard_gamma(torch.tensor(spec.beta_a, dtype=torch.float64), generator=generator)
        gamma_b = torch._standard_gamma(torch.tensor(spec.beta_b, dtype=torch.float64), generator=generator)
        beta_sample = (gamma_a / (gamma_a + gamma_b)).item()
        index = round((len(spec.memory_capacities) - 1) * beta_sample)
        return spec.memory_capacities[index]
    raise RuntimeError(f"Unsupported memory capacity sampler mode {spec.mode!r}")
