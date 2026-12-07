# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
"""Minimal image loading helper adapted from CUT3R / DUSt3R."""
import cv2


def imread_cv2(path, options=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), options)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image
