# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image / video loading and preprocessing helpers for DVLT inference.

Promoted from ``dvlt.scripts.gradio_demo`` so the same routines can drive both
the Gradio demo and ad-hoc Python usage after ``pip install -e .``.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms.functional import InterpolationMode, resize

from dvlt.common.constants import DataField, PredictionField
from dvlt.common.pose import to4x4
from dvlt.struct.cameras import Cameras


VIDEO_EXTS = {".mp4", ".mov", ".gif", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Extensions considered when looking for a mask file paired with an image by stem.
MASK_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
# Separate from DataField.POINT_MASKS, which is reserved for depth conditioning
# at training time; this one is a UI/inference filter for the demo.
SEGMENTATION_MASK_FIELD = "gradio_segmentation_mask"
INFERENCE_TRANSFORMS_FIELD = "inference_image_transforms"
PreprocessProfile = Literal["preserve", "dvlt_landscape", "validation_crop"]


@dataclass(frozen=True)
class InferenceImageTransform:
    """Exact per-frame raster transform used by restorable preprocessing profiles.

    Coordinates start in the EXIF-corrected input image, optionally rotate 90
    degrees clockwise, resize to ``resized_hw``, crop, and optionally pad into
    the common model canvas ``crop_hw``. ``forward_xy`` maps pixel-center
    coordinates from the EXIF-corrected image to that model canvas.
    """

    original_hw: tuple[int, int]
    rotated_clockwise: bool
    oriented_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    scale_x: float
    scale_y: float
    crop_top: int
    crop_left: int
    crop_hw: tuple[int, int]
    forward_xy: np.ndarray
    model_valid_top: int = 0
    model_valid_left: int = 0
    model_valid_hw: Optional[tuple[int, int]] = None

    @property
    def valid_model_rect(self) -> tuple[int, int, int, int]:
        valid_h, valid_w = self.crop_hw if self.model_valid_hw is None else self.model_valid_hw
        return self.model_valid_top, self.model_valid_left, valid_h, valid_w

    def original_to_model(self, x: float, y: float) -> tuple[float, float]:
        point = self.forward_xy @ np.array([x, y, 1.0], dtype=np.float64)
        return float(point[0]), float(point[1])

    def model_to_original(self, x: float, y: float) -> tuple[float, float]:
        point = np.linalg.inv(self.forward_xy) @ np.array([x, y, 1.0], dtype=np.float64)
        return float(point[0]), float(point[1])

    def contains_model_pixel(self, x: float, y: float) -> bool:
        top, left, height, width = self.valid_model_rect
        return left <= x < left + width and top <= y < top + height


@dataclass
class RestoredInference:
    """DVLT predictions expressed in each frame's original display coordinates."""

    images: list[np.ndarray]
    valid_masks: list[np.ndarray]
    depths: list[np.ndarray]
    depth_confidence: Optional[list[np.ndarray]]
    world_points: list[np.ndarray]
    world_points_direct: Optional[list[np.ndarray]]
    world_points_direct_confidence: Optional[list[np.ndarray]]
    cameras: Cameras
    image_sizes_hw: np.ndarray
    transforms: list[InferenceImageTransform]
    display_world_transform: np.ndarray

    def world_points_for_display(self, points: np.ndarray) -> np.ndarray:
        """Align world points with the unrotated reference frame for 3D viewers.

        Restoring a portrait camera changes its local image axes but deliberately
        leaves the reconstructed world coordinates untouched.  Applying this
        rigid gauge transform to both points and cameras removes the resulting
        90-degree roll without changing any image projection.
        """
        points_array = np.asarray(points)
        rotation = self.display_world_transform[:3, :3]
        translation = self.display_world_transform[:3, 3]
        return (points_array @ rotation.T + translation).astype(points_array.dtype, copy=False)

    def cameras_for_display(self) -> Cameras:
        """Return restored cameras in the same display-aligned world frame."""
        camera_to_worlds = to4x4(self.cameras.camera_to_worlds)
        transform = torch.as_tensor(
            self.display_world_transform,
            dtype=camera_to_worlds.dtype,
            device=camera_to_worlds.device,
        )
        camera_to_worlds = transform @ camera_to_worlds
        return Cameras(
            camera_to_worlds=camera_to_worlds[..., :3, :],
            fx=self.cameras.fx,
            fy=self.cameras.fy,
            cx=self.cameras.cx,
            cy=self.cameras.cy,
            width=self.cameras.width,
            height=self.cameras.height,
            distortion_params=self.cameras.distortion_params,
            camera_type=self.cameras.camera_type,
            times=self.cameras.times,
            metadata=self.cameras.metadata,
        )

    def world_rays(self, frame_index: int) -> np.ndarray:
        """Compute one restored frame's rays lazily to avoid high-resolution retention."""
        from dvlt.common.rays import compute_world_rays  # noqa: PLC0415 - lazy high-resolution path

        camera = self.cameras[frame_index]
        extrinsics = to4x4(camera.camera_to_worlds).unsqueeze(0).unsqueeze(0)
        intrinsics = camera.get_intrinsics_matrices().unsqueeze(0).unsqueeze(0)
        height, width = map(int, self.image_sizes_hw[frame_index])
        return compute_world_rays(extrinsics, intrinsics, height, width)[0, 0].detach().cpu().numpy()


_EXIF_ORIENTATION_TAG = 274
_EXIF_TRANSPOSE_METHODS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _exif_transpose_with_method(image: Image.Image) -> tuple[Image.Image, Optional[Image.Transpose]]:
    orientation = image.getexif().get(_EXIF_ORIENTATION_TAG, 1)
    method = _EXIF_TRANSPOSE_METHODS.get(int(orientation))
    return ImageOps.exif_transpose(image), method


def _open_image_copy(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.copy()


def _frames_from_video(path: str, target_fps: Optional[float] = 2.0, video_fps: float = 24.0) -> list[Image.Image]:
    """Decode a video and return frames downsampled to ~target_fps.

    Falls back to ``video_fps`` when the container does not expose frame rate.
    Pass ``target_fps=None`` to keep every frame (stride = 1).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Failed to open video: {path}")

    if target_fps is None:
        stride = 1
    else:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or not math.isfinite(src_fps) or src_fps <= 0:
            src_fps = video_fps
        stride = max(1, int(round(src_fps / target_fps)))

    frames: list[Image.Image] = []
    idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        idx += 1
    cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from video: {path}")
    return frames


def load_sequence(
    path: str | Path,
    video_target_fps: Optional[float] = 2.0,
    video_fps: float = 24.0,
) -> tuple[str, list[Image.Image]]:
    """Resolve a single path into a (sequence_name, frames) pair.

    - Directory: name = directory basename, frames = images inside (sorted).
    - Video file (extension in :data:`VIDEO_EXTS`): name = file stem, frames
      are sampled at ~``video_target_fps`` (falling back to ``video_fps`` if
      the container does not expose frame rate). Pass
      ``video_target_fps=None`` to keep every frame.
    - Image file (extension in :data:`IMAGE_EXTS`): name = file stem,
      frames = ``[image]``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"path does not exist: {path}")

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise ValueError(f"directory {path} contains no images (looked for {sorted(IMAGE_EXTS)}).")
        return path.name, [_open_image_copy(p) for p in files]

    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return path.stem, _frames_from_video(str(path), target_fps=video_target_fps, video_fps=video_fps)
    if ext in IMAGE_EXTS:
        return path.stem, [_open_image_copy(path)]

    raise ValueError(
        f"{path}: unsupported file type {ext!r}. "
        f"Expected a directory, an image ({sorted(IMAGE_EXTS)}), or a video ({sorted(VIDEO_EXTS)})."
    )


def _make_divisible(v: int, divisor: int) -> int:
    return max(divisor, (v // divisor) * divisor)


def _prepare_exif_pair(
    image: Image.Image,
    mask: Optional[Image.Image],
    index: int,
) -> tuple[Image.Image, Optional[Image.Image]]:
    source_hw = (image.height, image.width)
    corrected, transpose_method = _exif_transpose_with_method(image)
    corrected = corrected.convert("RGB")
    if mask is None:
        return corrected, None
    if (mask.height, mask.width) != source_hw:
        raise ValueError(
            f"mask {index} shape ({mask.height}, {mask.width}) (H, W) does not match "
            f"image shape {source_hw}. Preprocess masks to the image resolution first."
        )
    corrected_mask = mask.convert("L")
    if transpose_method is not None:
        corrected_mask = corrected_mask.transpose(transpose_method)
    if corrected_mask.size != corrected.size:
        raise ValueError(
            f"EXIF-corrected mask {index} size {corrected_mask.size} does not match image size {corrected.size}"
        )
    return corrected, corrected_mask


def _forward_pixel_transform(
    original_hw: tuple[int, int],
    rotated_clockwise: bool,
    scale_x: float,
    scale_y: float,
    crop_left: int,
    crop_top: int,
    model_valid_left: int = 0,
    model_valid_top: int = 0,
) -> np.ndarray:
    original_h, _ = original_hw
    if rotated_clockwise:
        rotate_cw = np.array(
            [[0.0, -1.0, original_h - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    else:
        rotate_cw = np.eye(3, dtype=np.float64)
    # ``resize(..., align_corners=False)`` maps pixel centres with this half-pixel offset.
    resize_xy = np.array(
        [[scale_x, 0.0, (scale_x - 1.0) * 0.5], [0.0, scale_y, (scale_y - 1.0) * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    crop_xy = np.array([[1.0, 0.0, -crop_left], [0.0, 1.0, -crop_top], [0.0, 0.0, 1.0]])
    model_pad_xy = np.array([[1.0, 0.0, model_valid_left], [0.0, 1.0, model_valid_top], [0.0, 0.0, 1.0]])
    return model_pad_xy @ crop_xy @ resize_xy @ rotate_cw


def _preprocess_dvlt_landscape(
    images: list[Image.Image],
    masks: list[Optional[Image.Image]],
    img_size: int,
    patch_size: int,
    device: torch.device,
) -> dict:
    oriented_images: list[Image.Image] = []
    oriented_masks: list[Optional[Image.Image]] = []
    originals_hw: list[tuple[int, int]] = []
    rotations: list[bool] = []
    for image, mask in zip(images, masks, strict=True):
        original_hw = (image.height, image.width)
        rotate_clockwise = image.height > image.width
        if rotate_clockwise:
            image = image.transpose(Image.Transpose.ROTATE_270)
            mask = mask.transpose(Image.Transpose.ROTATE_270) if mask is not None else None
        originals_hw.append(original_hw)
        rotations.append(rotate_clockwise)
        oriented_images.append(image)
        oriented_masks.append(mask)

    ref = oriented_images[0]
    reference_ratio = min(1.0, max(0.33, ref.height / ref.width))
    target_w = int(img_size)
    target_h = max(patch_size, int(img_size * reference_ratio) // patch_size * patch_size)

    tensors: list[torch.Tensor] = []
    mask_tensors: list[torch.Tensor] = []
    transforms: list[InferenceImageTransform] = []
    for image, mask, original_hw, rotated_clockwise in zip(
        oriented_images, oriented_masks, originals_hw, rotations, strict=True
    ):
        oriented_h, oriented_w = image.height, image.width
        cover_scale = max(target_h / oriented_h, target_w / oriented_w)
        resized_h = max(target_h, int(round(oriented_h * cover_scale)))
        resized_w = max(target_w, int(round(oriented_w * cover_scale)))
        crop_top = (resized_h - target_h) // 2
        crop_left = (resized_w - target_w) // 2
        scale_x = resized_w / oriented_w
        scale_y = resized_h / oriented_h

        image_tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        image_tensor = resize(image_tensor, [resized_h, resized_w], antialias=True)
        image_tensor = image_tensor[:, crop_top : crop_top + target_h, crop_left : crop_left + target_w]
        tensors.append(image_tensor)

        if mask is not None:
            mask_tensor = torch.from_numpy((np.asarray(mask) > 127).astype(np.uint8)).unsqueeze(0).float()
            mask_tensor = resize(mask_tensor, [resized_h, resized_w], interpolation=InterpolationMode.NEAREST)
            mask_tensor = mask_tensor[:, crop_top : crop_top + target_h, crop_left : crop_left + target_w]
            mask_tensors.append(mask_tensor)

        transforms.append(
            InferenceImageTransform(
                original_hw=original_hw,
                rotated_clockwise=rotated_clockwise,
                oriented_hw=(oriented_h, oriented_w),
                resized_hw=(resized_h, resized_w),
                scale_x=scale_x,
                scale_y=scale_y,
                crop_top=crop_top,
                crop_left=crop_left,
                crop_hw=(target_h, target_w),
                forward_xy=_forward_pixel_transform(
                    original_hw,
                    rotated_clockwise,
                    scale_x,
                    scale_y,
                    crop_left,
                    crop_top,
                ),
            )
        )

    images_tensor = torch.stack(tensors, dim=0).unsqueeze(0).to(device)
    valid_pixels = torch.ones((1, len(tensors), target_h, target_w), dtype=torch.bool, device=device)
    out: dict = {
        DataField.IMAGES: images_tensor,
        "gradio_valid_pixels": valid_pixels,
        INFERENCE_TRANSFORMS_FIELD: transforms,
    }
    if any(mask is not None for mask in masks):
        out[SEGMENTATION_MASK_FIELD] = (
            torch.stack([mask.squeeze(0) for mask in mask_tensors], dim=0).unsqueeze(0).bool().to(device)
        )
    return out


def _preprocess_validation_crop(
    images: list[Image.Image],
    masks: list[Optional[Image.Image]],
    img_size: int,
    patch_size: int,
    device: torch.device,
) -> dict:
    """Reproduce ``EvalDataset(mode="crop")`` with reversible metadata.

    Every frame is resized to ``W=img_size``. Tall resized frames are center
    cropped to ``H=img_size``; shorter frames retain their aspect ratio. Mixed
    shapes are then black-padded to the largest frame in the sequence, exactly
    as the dataset evaluation path does.
    """
    resized_frames: list[torch.Tensor] = []
    resized_masks: list[torch.Tensor] = []
    frame_geometry: list[tuple[tuple[int, int], tuple[int, int], int, int]] = []
    for image, mask in zip(images, masks, strict=True):
        original_hw = (image.height, image.width)
        resized_w = int(img_size)
        resized_h = max(
            patch_size,
            round(image.height * (resized_w / image.width) / patch_size) * patch_size,
        )
        crop_top = max(0, (resized_h - img_size) // 2)
        content_h = min(resized_h, img_size)

        resized_image = image.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
        image_tensor = torch.from_numpy(np.asarray(resized_image).copy()).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor[:, crop_top : crop_top + content_h, :]
        resized_frames.append(image_tensor)

        if mask is not None:
            mask_tensor = torch.from_numpy((np.asarray(mask) > 127).astype(np.uint8)).unsqueeze(0).float()
            mask_tensor = resize(mask_tensor, [resized_h, resized_w], interpolation=InterpolationMode.NEAREST)
            resized_masks.append(mask_tensor[:, crop_top : crop_top + content_h, :])

        frame_geometry.append((original_hw, (resized_h, resized_w), crop_top, content_h))

    target_h = max(tensor.shape[1] for tensor in resized_frames)
    target_w = max(tensor.shape[2] for tensor in resized_frames)
    aligned_frames: list[torch.Tensor] = []
    aligned_masks: list[torch.Tensor] = []
    valid_pixels: list[torch.Tensor] = []
    transforms: list[InferenceImageTransform] = []
    for index, (tensor, geometry) in enumerate(zip(resized_frames, frame_geometry, strict=True)):
        original_hw, resized_hw, crop_top, content_h = geometry
        _, content_height, content_width = tensor.shape
        pad_h = target_h - content_height
        pad_w = target_w - content_width
        pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
        pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2
        padding = (pad_left, pad_right, pad_top, pad_bottom)
        aligned_frames.append(F.pad(tensor, padding, value=0.0))
        valid_pixels.append(F.pad(torch.ones(content_height, content_width), padding, value=0.0).bool())
        if masks[index] is not None:
            aligned_masks.append(F.pad(resized_masks[index], padding, value=0.0).squeeze(0).bool())

        resized_h, resized_w = resized_hw
        scale_x = resized_w / original_hw[1]
        scale_y = resized_h / original_hw[0]
        transforms.append(
            InferenceImageTransform(
                original_hw=original_hw,
                rotated_clockwise=False,
                oriented_hw=original_hw,
                resized_hw=resized_hw,
                scale_x=scale_x,
                scale_y=scale_y,
                crop_top=crop_top,
                crop_left=0,
                crop_hw=(target_h, target_w),
                forward_xy=_forward_pixel_transform(
                    original_hw,
                    False,
                    scale_x,
                    scale_y,
                    0,
                    crop_top,
                    pad_left,
                    pad_top,
                ),
                model_valid_top=pad_top,
                model_valid_left=pad_left,
                model_valid_hw=(content_h, content_width),
            )
        )

    output: dict = {
        DataField.IMAGES: torch.stack(aligned_frames).unsqueeze(0).to(device),
        "gradio_valid_pixels": torch.stack(valid_pixels).unsqueeze(0).to(device),
        INFERENCE_TRANSFORMS_FIELD: transforms,
    }
    if any(mask is not None for mask in masks):
        output[SEGMENTATION_MASK_FIELD] = torch.stack(aligned_masks).unsqueeze(0).to(device)
    return output


def load_masks_for_directory(mask_dir: str | Path, image_dir: str | Path) -> list[Image.Image]:
    """Load binary masks paired by stem with the sorted images in ``image_dir``.

    Images in ``image_dir`` are enumerated with the same sort/filter that
    :func:`load_sequence` uses for directory inputs, so the returned list is
    aligned with ``load_sequence(image_dir)[1]`` index-for-index. Each image
    must have a sibling mask file under ``mask_dir`` whose stem matches
    (extensions in :data:`MASK_EXTS` are tried). Masks are assumed to be at
    the **original image resolution**; callers are responsible for matching
    the resolution beforehand (see ``scripts/preprocess_dtu_masks.py`` for
    DTU's preprocessing pipeline).
    """
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    if not image_dir.is_dir():
        raise ValueError(f"--mask-dir paired with non-directory input: {image_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"mask dir does not exist: {mask_dir}")
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"no images under {image_dir} to pair with masks")
    masks: list[Image.Image] = []
    missing: list[str] = []
    for img_path in images:
        for ext in MASK_EXTS:
            mp = mask_dir / f"{img_path.stem}{ext}"
            if mp.exists():
                with Image.open(mp) as mask_image:
                    mask = mask_image.copy()
                masks.append(mask)
                break
        else:
            missing.append(img_path.name)
    if missing:
        raise FileNotFoundError(
            f"no matching mask in {mask_dir} for {len(missing)} image(s) "
            f"(first: {missing[0]}; looked for extensions {list(MASK_EXTS)})"
        )
    return masks


def preprocess_images(
    pil_images: list[Image.Image],
    img_size: int,
    patch_size: int,
    device: torch.device,
    pil_masks: Optional[list[Image.Image]] = None,
    *,
    profile: PreprocessProfile = "preserve",
) -> dict:
    """Convert PIL images into a model-ready batch dict.

    ``profile="preserve"`` uses longest-side resize and
    common black-padding behaviour. ``profile="dvlt_landscape"`` rotates
    portrait inputs clockwise and cover-crops the whole sequence to one
    landscape shape from the DVLT training distribution, with no padding.
    ``profile="validation_crop"`` reproduces ``EvalDataset(mode="crop")``:
    resize to a fixed width, center-crop overly tall frames, then black-pad
    mixed shapes to one batch canvas while retaining reversible transforms.
    Returns ``images`` ``[1, S, 3, H, W]`` and ``gradio_valid_pixels``
    ``[1, S, H, W]`` (True on real pixels, False on synthetic pad).

    When ``pil_masks`` is given (one per image, **already at the same H×W as
    the corresponding image**), each mask follows the identical resize / crop /
    pad pipeline as its image but with NEAREST interpolation, and the result
    is emitted as :data:`SEGMENTATION_MASK_FIELD` shaped ``[1, S, H, W]``
    (bool, True = keep).
    """
    if pil_masks is not None and len(pil_masks) != len(pil_images):
        raise ValueError(f"pil_masks length ({len(pil_masks)}) must match pil_images length ({len(pil_images)})")
    if not pil_images:
        raise ValueError("pil_images must contain at least one image")
    if profile not in ("preserve", "dvlt_landscape", "validation_crop"):
        raise ValueError(f"unknown preprocessing profile {profile!r}")

    source_masks: list[Optional[Image.Image]] = [None] * len(pil_images) if pil_masks is None else list(pil_masks)
    if profile == "dvlt_landscape":
        corrected_pairs = [
            _prepare_exif_pair(image, mask, index)
            for index, (image, mask) in enumerate(zip(pil_images, source_masks, strict=True))
        ]
        corrected_images = [pair[0] for pair in corrected_pairs]
        corrected_masks = [pair[1] for pair in corrected_pairs]
        return _preprocess_dvlt_landscape(
            corrected_images,
            corrected_masks,
            img_size,
            patch_size,
            device,
        )

    if profile == "validation_crop":
        corrected_pairs = [
            _prepare_exif_pair(image, mask, index)
            for index, (image, mask) in enumerate(zip(pil_images, source_masks, strict=True))
        ]
        return _preprocess_validation_crop(
            [pair[0] for pair in corrected_pairs],
            [pair[1] for pair in corrected_pairs],
            img_size,
            patch_size,
            device,
        )

    corrected_images = [image.convert("RGB") for image in pil_images]
    corrected_masks = [mask.convert("L") if mask is not None else None for mask in source_masks]
    for index, (image, mask) in enumerate(zip(corrected_images, corrected_masks, strict=True)):
        if mask is not None and mask.size != image.size:
            raise ValueError(
                f"mask {index} shape ({mask.height}, {mask.width}) (H, W) does not match "
                f"image shape ({image.height}, {image.width}). Preprocess masks to the image resolution first."
            )

    tensors: list[torch.Tensor] = []
    mask_tensors: list[torch.Tensor] = []
    for i, img in enumerate(corrected_images):
        t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        _, h, w = t.shape
        scale = img_size / max(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        t = resize(t, [new_h, new_w], antialias=True)

        crop_h = _make_divisible(new_h, patch_size)
        crop_w = _make_divisible(new_w, patch_size)
        top = (new_h - crop_h) // 2
        left = (new_w - crop_w) // 2
        t = t[:, top : top + crop_h, left : left + crop_w]

        tensors.append(t)

        if corrected_masks[i] is not None:
            m_arr = np.array(corrected_masks[i])
            mt = torch.from_numpy((m_arr > 127).astype(np.uint8)).unsqueeze(0).float()  # (1, h, w)
            mt = resize(mt, [new_h, new_w], interpolation=InterpolationMode.NEAREST)
            mt = mt[:, top : top + crop_h, left : left + crop_w]
            mask_tensors.append(mt)

    # Same longest-side scaling still yields different H×W when aspect ratios differ.
    max_h = max(t.shape[1] for t in tensors)
    max_w = max(t.shape[2] for t in tensors)
    aligned: list[torch.Tensor] = []
    valid_masks: list[torch.Tensor] = []
    aligned_segs: list[torch.Tensor] = []
    for i, t in enumerate(tensors):
        _, h, w = t.shape
        pad_h, pad_w = max_h - h, max_w - w
        pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
        pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2
        # F.pad: (left, right, top, bottom) for (C, H, W)
        aligned.append(F.pad(t, (pad_left, pad_right, pad_top, pad_bottom), value=0.0))
        # Same padding on a ones mask; padded regions become False (do not use POINT_MASKS — that field is reserved for depth conditioning).
        vm = torch.ones(1, h, w, dtype=torch.float32)
        vm = F.pad(vm, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
        valid_masks.append(vm.squeeze(0).bool())
        if corrected_masks[i] is not None:
            sm = F.pad(mask_tensors[i], (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
            aligned_segs.append(sm.squeeze(0).bool())

    images = torch.stack(aligned, dim=0).unsqueeze(0).to(device)  # (1, S, 3, H, W)
    gradio_valid_pixels = torch.stack(valid_masks, dim=0).unsqueeze(0).to(device)  # (1, S, H, W)
    out: dict = {DataField.IMAGES: images, "gradio_valid_pixels": gradio_valid_pixels}
    if pil_masks is not None:
        seg = torch.stack(aligned_segs, dim=0).unsqueeze(0).to(device)  # (1, S, H, W)
        out[SEGMENTATION_MASK_FIELD] = seg
    return out


def restore_spatial_field(
    field: torch.Tensor | np.ndarray,
    transform: InferenceImageTransform,
    *,
    mode: Literal["bilinear", "nearest"] = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-warp one model-space scalar/vector field to the original image canvas.

    The returned boolean mask is false outside the resized crop that the model
    observed. Vector channels are expected last (``H, W, C``) and remain last.
    """
    value = torch.as_tensor(field).detach().float().cpu()
    crop_h, crop_w = transform.crop_hw
    scalar = value.ndim == 2
    if scalar:
        if tuple(value.shape) != (crop_h, crop_w):
            raise ValueError(f"spatial field shape {tuple(value.shape)} does not match crop {transform.crop_hw}")
        value_chw = value.unsqueeze(0)
    elif value.ndim == 3 and tuple(value.shape[:2]) == (crop_h, crop_w):
        value_chw = value.permute(2, 0, 1)
    else:
        raise ValueError(
            f"spatial field must be (H, W) or (H, W, C) for crop {transform.crop_hw}, got {tuple(value.shape)}"
        )

    model_top, model_left, valid_h, valid_w = transform.valid_model_rect
    value_chw = value_chw[:, model_top : model_top + valid_h, model_left : model_left + valid_w]
    resized_h, resized_w = transform.resized_hw
    canvas = torch.zeros((1, value_chw.shape[0], resized_h, resized_w), dtype=value_chw.dtype)
    top, left = transform.crop_top, transform.crop_left
    canvas[:, :, top : top + valid_h, left : left + valid_w] = value_chw.unsqueeze(0)
    valid_canvas = torch.zeros((1, 1, resized_h, resized_w), dtype=torch.float32)
    valid_canvas[:, :, top : top + valid_h, left : left + valid_w] = 1.0

    interpolate_kwargs = {"mode": mode, "size": transform.oriented_hw}
    if mode == "bilinear":
        interpolate_kwargs["align_corners"] = False
    restored = F.interpolate(canvas, **interpolate_kwargs)[0]
    valid = F.interpolate(valid_canvas, size=transform.oriented_hw, mode="nearest")[0, 0].bool()
    if transform.rotated_clockwise:
        restored = torch.rot90(restored, k=1, dims=(-2, -1))
        valid = torch.rot90(valid, k=1, dims=(-2, -1))

    original_h, original_w = transform.original_hw
    if tuple(restored.shape[-2:]) != (original_h, original_w):
        raise RuntimeError(
            f"restored field shape {tuple(restored.shape[-2:])} does not match original {transform.original_hw}"
        )
    restored = restored * valid.unsqueeze(0)
    if scalar:
        restored_np = restored[0].numpy()
    else:
        restored_np = restored.permute(1, 2, 0).numpy()
    return restored_np, valid.numpy()


def restore_cameras_to_original(
    cameras: Cameras,
    transforms: list[InferenceImageTransform],
) -> Cameras:
    """Undo crop/resize/orientation changes on a predicted camera sequence."""
    from dvlt.data.datasets.util import (  # noqa: PLC0415 - optional camera restoration path
        rotate_extrinsics_90,
        rotate_intrinsics_90,
    )

    extrinsics = to4x4(cameras.camera_to_worlds).detach().float().cpu().numpy()
    intrinsics = cameras.get_intrinsics_matrices().detach().float().cpu().numpy()
    if len(extrinsics) != len(transforms):
        raise ValueError(f"camera count {len(extrinsics)} does not match transform count {len(transforms)}")

    restored_extrinsics: list[np.ndarray] = []
    restored_intrinsics: list[np.ndarray] = []
    for extrinsic, intrinsic, transform in zip(extrinsics, intrinsics, transforms, strict=True):
        restored_k = intrinsic.copy()
        restored_k[0, 2] -= transform.model_valid_left
        restored_k[1, 2] -= transform.model_valid_top
        restored_k[0, 2] += transform.crop_left
        restored_k[1, 2] += transform.crop_top
        restored_k[0, 0] /= transform.scale_x
        restored_k[0, 2] /= transform.scale_x
        restored_k[1, 1] /= transform.scale_y
        restored_k[1, 2] /= transform.scale_y
        restored_e = extrinsic.copy()
        if transform.rotated_clockwise:
            oriented_h, oriented_w = transform.oriented_hw
            restored_k = rotate_intrinsics_90(
                restored_k,
                image_width=oriented_w,
                image_height=oriented_h,
                clockwise=False,
            )
            restored_e = rotate_extrinsics_90(restored_e, clockwise=False)
        restored_intrinsics.append(restored_k.astype(np.float32))
        restored_extrinsics.append(restored_e.astype(np.float32))

    k_tensor = torch.from_numpy(np.stack(restored_intrinsics))
    e_tensor = torch.from_numpy(np.stack(restored_extrinsics))
    heights = torch.tensor([t.original_hw[0] for t in transforms], dtype=torch.int64).unsqueeze(-1)
    widths = torch.tensor([t.original_hw[1] for t in transforms], dtype=torch.int64).unsqueeze(-1)
    return Cameras(
        camera_to_worlds=e_tensor[:, :3, :],
        fx=k_tensor[:, 0, 0, None],
        fy=k_tensor[:, 1, 1, None],
        cx=k_tensor[:, 0, 2, None],
        cy=k_tensor[:, 1, 2, None],
        width=widths,
        height=heights,
    )


def _prediction_frames(predictions: dict, field: PredictionField) -> Optional[torch.Tensor]:
    value = predictions.get(field)
    if value is None:
        return None
    if not isinstance(value, torch.Tensor) or value.ndim < 3:
        raise ValueError(f"prediction field {field.value!r} must be a batched spatial tensor")
    return value[0]


def restore_inference_outputs(
    pil_images: list[Image.Image],
    batch: dict,
    predictions: dict,
) -> RestoredInference:
    """Restore a DVLT inference result to EXIF-corrected original image coordinates."""
    from dvlt.common.geometry import depth_to_world_coords_points  # noqa: PLC0415 - optional geometry path

    transforms = batch.get(INFERENCE_TRANSFORMS_FIELD)
    if transforms is None:
        raise ValueError("batch does not contain DVLT landscape transform metadata")
    transforms = list(transforms)
    if len(pil_images) != len(transforms):
        raise ValueError(f"image count {len(pil_images)} does not match transform count {len(transforms)}")

    images = [np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy() for image in pil_images]
    depths_model = _prediction_frames(predictions, PredictionField.DEPTHS)
    if depths_model is None:
        raise ValueError("predictions do not contain depth maps")
    depth_conf_model = _prediction_frames(predictions, PredictionField.DEPTHS_CONF)
    direct_points_model = _prediction_frames(predictions, PredictionField.WORLD_POINTS_DIRECT)
    direct_conf_model = _prediction_frames(predictions, PredictionField.WORLD_POINTS_DIRECT_CONF)

    depths: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    depth_confidence: Optional[list[np.ndarray]] = [] if depth_conf_model is not None else None
    direct_points: Optional[list[np.ndarray]] = [] if direct_points_model is not None else None
    direct_confidence: Optional[list[np.ndarray]] = [] if direct_conf_model is not None else None
    for index, transform in enumerate(transforms):
        depth, valid = restore_spatial_field(depths_model[index], transform)
        depths.append(depth.astype(np.float32, copy=False))
        valid_masks.append(valid)
        if depth_confidence is not None:
            confidence, _ = restore_spatial_field(depth_conf_model[index].squeeze(-1), transform)
            depth_confidence.append(confidence.astype(np.float32, copy=False))
        if direct_points is not None:
            points, _ = restore_spatial_field(direct_points_model[index], transform)
            direct_points.append(points.astype(np.float32, copy=False))
        if direct_confidence is not None:
            confidence, _ = restore_spatial_field(direct_conf_model[index].squeeze(-1), transform)
            direct_confidence.append(confidence.astype(np.float32, copy=False))

    cameras_model = predictions[PredictionField.CAMERAS][0]
    cameras = restore_cameras_to_original(cameras_model, transforms)
    model_extrinsics = to4x4(cameras_model.camera_to_worlds).detach().float().cpu().numpy()
    restored_extrinsics = to4x4(cameras.camera_to_worlds).detach().float().cpu().numpy()
    # The model builds its world gauge from the preprocessed reference frame.
    # If that frame was rotated, local camera restoration alone leaves the
    # reconstructed scene rolled in a generic 3D viewer.  Mapping the restored
    # reference pose back onto the model reference pose supplies a rigid world
    # transform that can be applied to both points and cameras for display.
    display_world_transform = model_extrinsics[0] @ np.linalg.inv(restored_extrinsics[0])
    extrinsics = to4x4(cameras.camera_to_worlds).detach().float().cpu()
    intrinsics = cameras.get_intrinsics_matrices().detach().float().cpu()
    world_points: list[np.ndarray] = []
    for index, (depth, valid) in enumerate(zip(depths, valid_masks, strict=True)):
        points, _, _ = depth_to_world_coords_points(
            torch.from_numpy(depth),
            extrinsics[index],
            intrinsics[index],
        )
        points[~torch.from_numpy(valid)] = 0.0
        world_points.append(points.numpy())

    image_sizes_hw = np.asarray([transform.original_hw for transform in transforms], dtype=np.int64)
    return RestoredInference(
        images=images,
        valid_masks=valid_masks,
        depths=depths,
        depth_confidence=depth_confidence,
        world_points=world_points,
        world_points_direct=direct_points,
        world_points_direct_confidence=direct_confidence,
        cameras=cameras,
        image_sizes_hw=image_sizes_hw,
        transforms=transforms,
        display_world_transform=display_world_transform.astype(np.float32),
    )
