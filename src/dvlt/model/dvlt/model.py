# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original full-attention DVLT baseline and its native depth-control interface."""

from huggingface_hub import PyTorchModelHubMixin

from dvlt.model.recurrent import RecurrentModel, RecurrentModule


def _baseline_options(
    options,
    *,
    num_steps,
    min_steps,
    inference_steps,
    k_sampling,
    k_sampler_beta_a,
    k_sampler_beta_b,
    train_loop_step_counts,
    train_loop_step_sampling,
    train_loop_step_weights,
):
    values = dict(options)
    native_fields = {
        "train_recurrent_depth_max": num_steps,
        "train_recurrent_depth_min": min_steps,
        "recurrent_depth": inference_steps,
        "interval_sampling": k_sampling,
        "train_recurrent_depth_beta_a": k_sampler_beta_a,
        "train_recurrent_depth_beta_b": k_sampler_beta_b,
        "train_recurrent_depths": train_loop_step_counts,
        "train_recurrent_depth_sampling": train_loop_step_sampling,
        "train_recurrent_depth_weights": train_loop_step_weights,
    }
    for name, value in native_fields.items():
        if value is None:
            continue
        if name in values and values[name] != value:
            raise ValueError(f"Conflicting DVLT depth arguments for {name}")
        values[name] = value
    if "recurrent_depth" not in values and num_steps is not None:
        values["recurrent_depth"] = num_steps
    if values.get("global_attention_mode", "full") != "full":
        raise ValueError("DVLT baseline requires global_attention_mode='full'")
    values["global_attention_mode"] = "full"
    return values


class DVLTModel(
    RecurrentModel,
    PyTorchModelHubMixin,
    library_name="dvlt",
    repo_url="https://research.nvidia.com/labs/dvl/projects/dvlt/",
    paper_url="https://arxiv.org/abs/2605.30215",
    docs_url="https://research.nvidia.com/labs/dvl/projects/dvlt/",
    pipeline_tag="image-to-3d",
    license="other",
    license_name="nvidia-internal-scientific-research-and-development-model-license",
    license_link="https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-internal-scientific-research-and-development-model-license/",
    tags=[
        "3d-reconstruction",
        "depth-estimation",
        "camera-pose",
        "pointmap",
        "looped-transformer",
    ],
):
    """Déjà View Looping Transformer with full global attention."""

    ATTENTION_MODE = "full"

    def __init__(
        self,
        *args,
        num_steps=None,
        min_steps=None,
        inference_steps=None,
        k_sampling=None,
        k_sampler_beta_a=None,
        k_sampler_beta_b=None,
        train_loop_step_counts=None,
        train_loop_step_sampling=None,
        train_loop_step_weights=None,
        **kwargs,
    ):
        options = _baseline_options(
            kwargs,
            num_steps=num_steps,
            min_steps=min_steps,
            inference_steps=inference_steps,
            k_sampling=k_sampling,
            k_sampler_beta_a=k_sampler_beta_a,
            k_sampler_beta_b=k_sampler_beta_b,
            train_loop_step_counts=train_loop_step_counts,
            train_loop_step_sampling=train_loop_step_sampling,
            train_loop_step_weights=train_loop_step_weights,
        )
        super().__init__(*args, **options)

    @property
    def inference_steps(self):
        return self.recurrent_depth

    @inference_steps.setter
    def inference_steps(self, value):
        self.set_recurrent_depth(value)

    @property
    def num_steps(self):
        return self.train_recurrent_depth_max

    @property
    def min_steps(self):
        return self.train_recurrent_depth_min

    def set_inference_steps(self, inference_steps):
        return self.set_recurrent_depth(inference_steps)


_DEFAULT_INFERENCE_STEPS = object()


class DVLT(RecurrentModule):
    """Training and inference wrapper for the original DVLT baseline."""

    MODEL_CLASS = DVLTModel

    def __init__(
        self,
        *args,
        num_steps=None,
        min_steps=None,
        inference_steps=_DEFAULT_INFERENCE_STEPS,
        k_sampling=None,
        k_sampler_beta_a=None,
        k_sampler_beta_b=None,
        train_loop_step_counts=None,
        train_loop_step_sampling=None,
        train_loop_step_weights=None,
        **kwargs,
    ):
        if inference_steps is _DEFAULT_INFERENCE_STEPS:
            inference_steps = None if "recurrent_depth" in kwargs else 12
        options = _baseline_options(
            kwargs,
            num_steps=num_steps,
            min_steps=min_steps,
            inference_steps=inference_steps,
            k_sampling=k_sampling,
            k_sampler_beta_a=k_sampler_beta_a,
            k_sampler_beta_b=k_sampler_beta_b,
            train_loop_step_counts=train_loop_step_counts,
            train_loop_step_sampling=train_loop_step_sampling,
            train_loop_step_weights=train_loop_step_weights,
        )
        super().__init__(*args, **options)
