# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic training-time samplers for recurrent loop depth."""

import math
from dataclasses import dataclass
from typing import Iterable

import torch


RECURRENT_DEPTH_TRAIN_SEED = 3_000_049


@dataclass(frozen=True)
class RecurrentDepthTrainSamplerSpec:
    """Normalized optional indexed sampler for one recurrent rollout."""

    mode: str
    depths: tuple[int, ...] | None = None
    weights: tuple[float, ...] | None = None
    beta_a: int | None = None
    beta_b: int | None = None
    seed: int = RECURRENT_DEPTH_TRAIN_SEED

    @property
    def is_dynamic(self) -> bool:
        return self.mode != "continuous_beta"


def _normalize_depths(depths: Iterable[int] | None) -> tuple[int, ...] | None:
    if depths is None:
        return None
    if isinstance(depths, (str, bytes)):
        raise AssertionError(
            "train_recurrent_depths must be a strictly increasing sequence of at least two positive ints"
        )
    try:
        normalized = tuple(depths)
    except TypeError as exc:
        raise AssertionError(
            "train_recurrent_depths must be a strictly increasing sequence of at least two positive ints"
        ) from exc
    if len(normalized) < 2:
        raise AssertionError("train_recurrent_depths must contain at least two values")
    if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in normalized):
        raise AssertionError(f"train_recurrent_depths must contain only positive ints, got {normalized!r}")
    if any(current >= following for current, following in zip(normalized, normalized[1:], strict=False)):
        raise AssertionError("train_recurrent_depths must be strictly increasing and unique, " f"got {normalized!r}")
    return normalized


def _normalize_depth_weights(
    weights: Iterable[float] | None,
    *,
    expected_length: int,
) -> tuple[float, ...] | None:
    if weights is None:
        return None
    if isinstance(weights, (str, bytes)):
        raise AssertionError("train_recurrent_depth_weights must be a sequence of finite positive numbers")
    try:
        raw_weights = tuple(weights)
    except TypeError as exc:
        raise AssertionError("train_recurrent_depth_weights must be a sequence of finite positive numbers") from exc
    if len(raw_weights) != expected_length:
        raise AssertionError(
            "train_recurrent_depth_weights must have the same length as train_recurrent_depths, "
            f"got {len(raw_weights)} and {expected_length}"
        )
    if not raw_weights:
        raise AssertionError("train_recurrent_depth_weights must not be empty")
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
        for value in raw_weights
    ):
        raise AssertionError(
            f"train_recurrent_depth_weights must contain only finite positive numbers, got {raw_weights!r}"
        )
    total = sum(float(value) for value in raw_weights)
    return tuple(float(value) / total for value in raw_weights)


def build_recurrent_depth_train_sampler_spec(
    *,
    depths: Iterable[int] | None,
    sampling: str | None,
    weights: Iterable[float] | None,
    beta_a: int,
    beta_b: int,
    recurrence_mode: str,
    interval_sampling: str | None,
    sync_stochastic_depth: bool,
) -> RecurrentDepthTrainSamplerSpec:
    """Validate the optional indexed recurrent-depth sampler."""

    normalized_counts = _normalize_depths(depths)
    if sampling not in (None, "indexed_beta", "weighted_categorical"):
        raise AssertionError(
            "train_recurrent_depth_sampling must be None, 'indexed_beta', or 'weighted_categorical', "
            f"got {sampling!r}"
        )
    if normalized_counts is None:
        if sampling is not None:
            raise AssertionError("train_recurrent_depth_sampling requires train_recurrent_depths")
        if weights is not None:
            raise AssertionError("train_recurrent_depth_weights requires train_recurrent_depths")
        return RecurrentDepthTrainSamplerSpec(mode="continuous_beta")
    if sampling is None:
        raise AssertionError(
            "train_recurrent_depths requires train_recurrent_depth_sampling='indexed_beta' or 'weighted_categorical'"
        )
    normalized_weights = _normalize_depth_weights(weights, expected_length=len(normalized_counts))
    if sampling == "indexed_beta" and normalized_weights is not None:
        raise AssertionError(
            "train_recurrent_depth_weights cannot be combined with train_recurrent_depth_sampling='indexed_beta'"
        )
    if sampling == "weighted_categorical" and normalized_weights is None:
        raise AssertionError(
            "train_recurrent_depth_sampling='weighted_categorical' requires train_recurrent_depth_weights"
        )
    if recurrence_mode == "none":
        raise AssertionError("train_recurrent_depths requires shared recurrent blocks")
    if interval_sampling != "linspace":
        raise AssertionError("train_recurrent_depths requires interval_sampling='linspace'")
    if not sync_stochastic_depth:
        raise AssertionError("train_recurrent_depths requires sync_stochastic_depth=true")
    if sampling == "indexed_beta":
        if not isinstance(beta_a, int) or isinstance(beta_a, bool) or beta_a <= 0:
            raise AssertionError(f"train_recurrent_depth_beta_a must be a positive int, got {beta_a!r}")
        if not isinstance(beta_b, int) or isinstance(beta_b, bool) or beta_b <= 0:
            raise AssertionError(f"train_recurrent_depth_beta_b must be a positive int, got {beta_b!r}")
    return RecurrentDepthTrainSamplerSpec(
        mode=sampling,
        depths=normalized_counts,
        weights=normalized_weights,
        beta_a=beta_a if sampling == "indexed_beta" else None,
        beta_b=beta_b if sampling == "indexed_beta" else None,
    )


def sample_recurrent_depth(spec: RecurrentDepthTrainSamplerSpec, step: int) -> int:
    """Draw one rank-synchronized loop count without perturbing global RNG."""

    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step!r}")
    if spec.mode not in ("indexed_beta", "weighted_categorical"):
        raise RuntimeError("sample_recurrent_depth requires a dynamic recurrent-depth sampler spec")
    assert spec.depths is not None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(spec.seed + step)
    if spec.mode == "indexed_beta":
        assert spec.beta_a is not None
        assert spec.beta_b is not None
        gamma_a = torch._standard_gamma(torch.tensor(float(spec.beta_a), dtype=torch.float64), generator=generator)
        gamma_b = torch._standard_gamma(torch.tensor(float(spec.beta_b), dtype=torch.float64), generator=generator)
        beta_sample = (gamma_a / (gamma_a + gamma_b)).item()
        index = min(round((len(spec.depths) - 1) * beta_sample), len(spec.depths) - 1)
        return spec.depths[index]

    assert spec.weights is not None
    draw = torch.rand((), dtype=torch.float64, generator=generator).item()
    cumulative = 0.0
    for depth, probability in zip(spec.depths, spec.weights, strict=True):
        cumulative += probability
        if draw < cumulative:
            return depth
    return spec.depths[-1]
