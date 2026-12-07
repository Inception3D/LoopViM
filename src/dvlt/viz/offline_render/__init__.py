# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headless point-cloud video rendering for DVLT inference results.

The renderer consumes a model-neutral :class:`RenderSequence`; model output
adaptation stays outside the Open3D backend so another rasterizer can be added
without changing inference code.
"""

from dvlt.viz.offline_render.config import OfflineRenderConfig
from dvlt.viz.offline_render.data import RenderSequence
from dvlt.viz.offline_render.pipeline import render_offline_video


__all__ = ["OfflineRenderConfig", "RenderSequence", "render_offline_video"]
