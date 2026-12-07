# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct raw-frame to H.264 encoding with no intermediate image files."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int


def probe_video(path: str | Path) -> VideoInfo:
    """Read constant-frame-rate metadata with OpenCV."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"failed to open source RGB video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"source RGB video does not expose a valid FPS: {path}")
    if frame_count <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"source RGB video has invalid metadata: {path}")
    return VideoInfo(fps=fps, frame_count=frame_count, width=width, height=height)


def sampled_source_frame_indices(
    path: str | Path,
    *,
    target_fps: float | None,
    sample_count: int,
) -> np.ndarray:
    """Reproduce ``load_sequence``'s stride and map samples to source frames."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    info = probe_video(path)
    stride = 1 if target_fps is None else max(1, int(round(info.fps / target_fps)))
    return np.arange(sample_count, dtype=np.int64) * stride


def iter_video_rgb_frames(path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield every decoded source frame as ``(index, RGB uint8)``."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"failed to open source RGB video: {path}")
    frame_index = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            yield frame_index, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        capture.release()


def iter_video_rgb_frames_at_indices(
    path: str | Path,
    frame_indices: Iterable[int],
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield exact source RGB frames for strictly increasing frame indices."""
    requested = np.asarray(list(frame_indices), dtype=np.int64)
    if requested.ndim != 1:
        raise ValueError("frame_indices must be one-dimensional")
    if np.any(requested < 0) or np.any(np.diff(requested) <= 0):
        raise ValueError("frame_indices must be non-negative and strictly increasing")
    if len(requested) == 0:
        return

    request_index = 0
    for source_frame_index, source_rgb in iter_video_rgb_frames(path):
        if source_frame_index != requested[request_index]:
            continue
        yield source_frame_index, source_rgb
        request_index += 1
        if request_index == len(requested):
            return
    raise ValueError(f"source RGB video ended before requested frame {int(requested[request_index])}: {path}")


def _find_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable
    try:
        import imageio_ffmpeg  # noqa: PLC0415 - optional packaged binary fallback
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is required for offline H.264 rendering; install the demos extra or put ffmpeg on PATH"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


class H264Writer:
    """Write fixed-size BGR frames to an atomic browser-compatible MP4."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        width: int,
        height: int,
        fps: float,
        crf: float,
        preset: str,
    ) -> None:
        ffmpeg = _find_ffmpeg()
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.partial_path = self.output_path.with_name(f".{self.output_path.name}.partial.mp4")
        self.width = width
        self.height = height
        self._closed = False
        self._process = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s:v",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.partial_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("cannot write to a closed H264Writer")
        if frame_bgr.shape != (self.height, self.width, 3) or frame_bgr.dtype != np.uint8:
            raise ValueError(
                f"expected uint8 BGR frame {(self.height, self.width, 3)}, got {frame_bgr.shape} {frame_bgr.dtype}"
            )
        assert self._process.stdin is not None  # noqa: S101 - guaranteed by Popen(stdin=PIPE)
        try:
            self._process.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("ffmpeg stopped while receiving rendered frames") from exc

    def close(self) -> Path:
        if self._closed:
            return self.output_path
        self._closed = True
        assert self._process.stdin is not None  # noqa: S101 - guaranteed by Popen(stdin=PIPE)
        try:
            self._process.stdin.close()
        except BrokenPipeError:
            pass
        self._process.stdin = None
        _, stderr = self._process.communicate()
        if self._process.returncode != 0:
            self.partial_path.unlink(missing_ok=True)
            detail = stderr.decode(errors="replace").strip() if stderr else "unknown ffmpeg error"
            raise RuntimeError(f"ffmpeg encoding failed: {detail}")
        os.replace(self.partial_path, self.output_path)
        return self.output_path

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
            self._process.stdin = None
        self._process.terminate()
        self._process.wait()
        self.partial_path.unlink(missing_ok=True)

    def __enter__(self) -> "H264Writer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def combine_render_and_rgb(render_rgb: np.ndarray, source_rgb: np.ndarray) -> np.ndarray:
    """Join the rendered view and source RGB at the rendered view's height."""
    target_height = render_rgb.shape[0]
    source_height, source_width = source_rgb.shape[:2]
    resized_width = max(1, round(source_width * target_height / source_height))
    source_resized = cv2.resize(source_rgb, (resized_width, target_height), interpolation=cv2.INTER_AREA)
    combined_rgb = np.concatenate([render_rgb, source_resized], axis=1)
    return cv2.cvtColor(combined_rgb, cv2.COLOR_RGB2BGR)


def stamp_frame_tag(
    frame_bgr: np.ndarray,
    frame_index: int,
    frame_count: int,
    position: str,
) -> None:
    """Draw a compact source-frame tag in place."""
    label = f"Frame {frame_index + 1}/{frame_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(frame_bgr.shape[0] / 1080.0, 0.55)
    thickness = max(1, round(scale * 2))
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    margin = max(10, round(frame_bgr.shape[0] * 0.018))
    if position.endswith("right"):
        x = frame_bgr.shape[1] - text_width - 2 * margin
    else:
        x = margin
    if position.startswith("bottom"):
        y = frame_bgr.shape[0] - margin - baseline
    else:
        y = margin + text_height
    cv2.rectangle(
        frame_bgr,
        (x - margin // 2, y - text_height - margin // 2),
        (x + text_width + margin // 2, y + baseline + margin // 2),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(frame_bgr, label, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
