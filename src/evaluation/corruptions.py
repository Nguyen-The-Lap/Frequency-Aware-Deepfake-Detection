"""Deterministic evaluation corruptions for tensor batches in [0, 1]."""

import logging
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

CorruptionKind = Literal["jpeg", "blur", "resize", "noise"]


def corrupt_batch(
    images: torch.Tensor,
    kind: CorruptionKind,
    severity: int = 1,
    seed: int = 0,
) -> torch.Tensor:
    """Apply corruption to a batch of images.

    Args:
        images: Input tensor of shape (B, C, H, W) in range [0, 1].
        kind: Corruption type.
        severity: Severity level 1-5.
        seed: Random seed for noise corruption.

    Returns:
        Corrupted tensor of same shape and range.

    Raises:
        ValueError: If severity is out of range or kind is invalid.
    """
    if not 1 <= severity <= 5:
        raise ValueError("severity must be from 1 to 5")

    if kind == "blur":
        return _blur(images, severity)
    if kind == "resize":
        return _resize(images, severity)
    if kind == "noise":
        return _noise(images, severity, seed)
    if kind == "jpeg":
        return _jpeg(images, severity)

    raise ValueError("kind must be jpeg, blur, resize, or noise")


def _blur(images: torch.Tensor, severity: int) -> torch.Tensor:
    """Apply average pooling blur."""
    kernel_size = 2 * severity + 1
    return F.avg_pool2d(
        images, kernel_size=kernel_size, stride=1, padding=severity
    ).clamp(0, 1)


def _resize(images: torch.Tensor, severity: int) -> torch.Tensor:
    """Apply down-up resize corruption."""
    scale = max(0.1, 1 - 0.16 * severity)
    small = F.interpolate(
        images, scale_factor=scale, mode="bilinear", align_corners=False
    )
    return F.interpolate(
        small, size=images.shape[-2:], mode="bilinear", align_corners=False
    ).clamp(0, 1)


def _noise(images: torch.Tensor, severity: int, seed: int) -> torch.Tensor:
    """Add Gaussian noise."""
    generator = torch.Generator(device=images.device).manual_seed(seed)
    sigma = 0.02 * severity
    noise = torch.randn(
        images.shape,
        generator=generator,
        device=images.device,
        dtype=images.dtype,
    )
    return (images + noise * sigma).clamp(0, 1)


def _jpeg(images: torch.Tensor, severity: int) -> torch.Tensor:
    """Apply JPEG compression artifacts."""
    quality = max(5, 100 - 19 * severity)

    # Move to CPU for OpenCV processing
    arrays = []
    for image in images.detach().cpu().permute(0, 2, 3, 1).numpy():
        rgb = np.uint8(np.clip(image * 255, 0, 255))
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not ok:
            raise RuntimeError("OpenCV JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        arrays.append(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))

    result = np.stack(arrays).copy()
    return (
        torch.from_numpy(result).to(images.device, images.dtype).permute(0, 3, 1, 2)
        / 255
    )
