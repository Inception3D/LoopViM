# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

"""LoopViM: Looped Visual Memory Transformer."""

from huggingface_hub import PyTorchModelHubMixin

from dvlt.model.recurrent import RecurrentModel, RecurrentModule


class LoopViMModel(RecurrentModel, PyTorchModelHubMixin, library_name="loopvim", pipeline_tag="image-to-3d"):
    """LoopViM for multi-view 3D reconstruction.

    ``memory_capacity`` (C) is the per-view-equivalent patch budget. For S views,
    working memory contains S * (C + 1 + num_register_tokens) tokens.
    ``recurrent_depth`` (R) is the number of recurrent iterations.
    """

    ATTENTION_MODE = "memory_dual_address"


class LoopViM(RecurrentModule):
    """LoopViM geometry prediction, losses and four-stage training transitions."""

    MODEL_CLASS = LoopViMModel
