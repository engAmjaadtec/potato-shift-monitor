"""Imaging-drift suite in the style of ImageNet-C (Hendrycks & Dietterich, 2019).

Severities 1/2/3 are fixed here and reported in the paper (Table: corruption parameters).
Every corruption is deterministic given (image, type, severity, index).
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

PARAMS = {
    "brightness": [0.10, 0.30, 0.50],       # added to HSV value channel (0-1 scale)
    "contrast": [0.60, 0.40, 0.20],         # contrast factor around the image mean
    "gaussian_blur": [1.0, 3.0, 6.0],       # sigma in pixels (224x224 images)
    "motion_blur": [7, 15, 25],             # horizontal kernel length (conveyor direction)
    "jpeg": [30, 15, 7],                    # JPEG quality
}


def corrupt(img: Image.Image, kind: str, severity: int, index: int = 0) -> Image.Image:
    """Return a corrupted copy of an RGB PIL image. severity in {1, 2, 3}."""
    p = PARAMS[kind][severity - 1]
    x = np.asarray(img.convert("RGB"))
    if kind == "brightness":
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] + p * 255.0, 0, 255)
        y = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif kind == "contrast":
        xf = x.astype(np.float32)
        m = xf.mean(axis=(0, 1), keepdims=True)
        y = np.clip((xf - m) * p + m, 0, 255).astype(np.uint8)
    elif kind == "gaussian_blur":
        y = cv2.GaussianBlur(x, (0, 0), sigmaX=p)
    elif kind == "motion_blur":
        k = np.zeros((p, p), np.float32)
        k[p // 2, :] = 1.0 / p
        y = cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    elif kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(x).save(buf, format="JPEG", quality=int(p))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    else:
        raise ValueError(kind)
    return Image.fromarray(y)


def domain_name(kind: str, severity: int) -> str:
    return f"{kind}-{severity}"


def parse_domain(name: str):
    """'gaussian_blur-3' -> ('gaussian_blur', 3); anything else -> (name, None)."""
    if "-" in name:
        k, s = name.rsplit("-", 1)
        if k in PARAMS and s.isdigit():
            return k, int(s)
    return name, None
