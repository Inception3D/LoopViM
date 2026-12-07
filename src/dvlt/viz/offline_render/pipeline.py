# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline render orchestration."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dvlt.viz.offline_render.camera import build_camera_path
from dvlt.viz.offline_render.config import OfflineRenderConfig
from dvlt.viz.offline_render.data import RenderSequence
from dvlt.viz.offline_render.open3d_backend import Open3DBackend
from dvlt.viz.offline_render.scene import build_point_scene
from dvlt.viz.offline_render.video import (
    H264Writer,
    combine_render_and_rgb,
    iter_video_rgb_frames,
    iter_video_rgb_frames_at_indices,
    probe_video,
    sampled_source_frame_indices,
    stamp_frame_tag,
)


logger = logging.getLogger(__name__)


def render_offline_video(
    sequence: RenderSequence,
    output_path: str | Path,
    config: OfflineRenderConfig | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
    rgb_video_path: str | Path | None = None,
) -> Path:
    """Render one combined point-cloud/RGB H.264 video.

    Rendered frames are passed directly to FFmpeg. The only persistent output
    is ``output_path``; no PNG frame directory or redundant component videos
    are created.
    """
    config = config or OfflineRenderConfig()
    config.validate()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    scene = build_point_scene(sequence, config.scene)
    logger.info(
        "Offline render scene: %d points, %d frames (built in %.1fs)",
        len(scene.points),
        scene.num_frames,
        time.perf_counter() - start,
    )
    camera_path = build_camera_path(
        scene,
        config.camera,
        render_width=config.video.width,
        render_height=config.video.height,
    )

    source_video_info = probe_video(rgb_video_path) if rgb_video_path is not None else None
    sampled_timeline = source_video_info is not None and config.video.timeline == "sampled"
    output_fps = config.video.fps if source_video_info is None or sampled_timeline else source_video_info.fps
    output_frame_count = (
        scene.num_frames if source_video_info is None or sampled_timeline else source_video_info.frame_count
    )

    sample_source_indices = sequence.source_frame_indices
    if source_video_info is not None and sample_source_indices is None:
        if sequence.source_fps is not None:
            sample_source_indices = sampled_source_frame_indices(
                rgb_video_path,
                target_fps=sequence.source_fps,
                sample_count=scene.num_frames,
            )
        else:
            sample_source_indices = np.rint(np.linspace(0, source_video_info.frame_count - 1, scene.num_frames)).astype(
                np.int64
            )
    writer = None
    render_start = time.perf_counter()
    try:
        backend_start = time.perf_counter()
        logger.info(
            "Initializing Open3D renderer: %dx%d, %d reserved points",
            config.video.width,
            config.video.height,
            len(scene.points),
        )
        with Open3DBackend(config.video) as backend:
            backend.set_camera_poses(
                scene.camera_to_worlds,
                sequence.intrinsics,
                sequence.image_hw,
                scene.points,
                include_current_frustum=config.camera.mode != "source",
            )
            logger.info(
                "Open3D renderer ready in %.1fs: %d point-cloud states -> %d output frames",
                time.perf_counter() - backend_start,
                scene.num_frames,
                output_frame_count,
            )

            def render_sample(sample_index: int):
                if config.reveal_points:
                    points, colors = scene.active_points(sample_index)
                else:
                    points, colors = scene.points, scene.colors
                return backend.render(points, colors, camera_path[sample_index], frame_index=sample_index)

            if rgb_video_path is None:
                output_frames = (
                    (sample_index, scene.num_frames, render_sample(sample_index), sequence.images[sample_index])
                    for sample_index in range(scene.num_frames)
                )
            else:
                assert sample_source_indices is not None  # noqa: S101 - resolved above for every source video
                if config.video.timeline == "sampled":

                    def sampled_timeline_frames():
                        selected_rgb_frames = iter_video_rgb_frames_at_indices(rgb_video_path, sample_source_indices)
                        for sample_index, (_, source_rgb) in enumerate(selected_rgb_frames):
                            yield (
                                sample_index,
                                scene.num_frames,
                                render_sample(sample_index),
                                source_rgb,
                            )

                    output_frames = sampled_timeline_frames()
                else:

                    def source_timeline_frames():
                        sample_index = -1
                        rendered_rgb = None
                        for source_frame_index, source_rgb in iter_video_rgb_frames(rgb_video_path):
                            while (
                                sample_index + 1 < scene.num_frames
                                and sample_source_indices[sample_index + 1] <= source_frame_index
                            ):
                                sample_index += 1
                                rendered_rgb = render_sample(sample_index)
                            if rendered_rgb is None:
                                sample_index = 0
                                rendered_rgb = render_sample(sample_index)
                            yield source_frame_index, source_video_info.frame_count, rendered_rgb, source_rgb

                    output_frames = source_timeline_frames()

            for output_frame_index, frame_count, rendered_rgb, source_rgb in output_frames:
                combined_bgr = combine_render_and_rgb(rendered_rgb, source_rgb)
                if config.video.frame_tag:
                    stamp_frame_tag(combined_bgr, output_frame_index, frame_count, config.video.frame_tag_position)
                if writer is None:
                    writer = H264Writer(
                        output_path,
                        width=combined_bgr.shape[1],
                        height=combined_bgr.shape[0],
                        fps=output_fps,
                        crf=config.video.crf,
                        preset=config.video.preset,
                    )
                writer.write(combined_bgr)
                if progress is not None:
                    progress(output_frame_index + 1, output_frame_count)
        if writer is None:
            raise ValueError("cannot render an empty sequence")
        result = writer.close()
    except Exception:
        if writer is not None:
            writer.abort()
        raise

    logger.info("Wrote %s in %.1fs", result, time.perf_counter() - render_start)
    return result
