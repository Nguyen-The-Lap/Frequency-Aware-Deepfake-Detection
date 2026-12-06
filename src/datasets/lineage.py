"""Scalable, review-oriented file and frame similarity auditing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_phash(path: str | Path) -> str:
    """64-bit DCT perceptual hash, suitable for resize/compression candidates."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeff = cv2.dct(small)[:8, :8]
    bits = coeff > np.median(coeff.flatten()[1:])
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def candidate_pairs(hashes: list[str], max_distance: int = 8):
    """LSH-style four-band candidate generation; avoids all-pairs scans."""
    buckets: dict[tuple[int, str], list[int]] = {}
    pairs: set[tuple[int, int]] = set()
    for index, value in enumerate(hashes):
        for band in range(4):
            key = (band, value[band * 4 : (band + 1) * 4])
            for other in buckets.get(key, []):
                pairs.add((other, index))
            buckets.setdefault(key, []).append(index)
    return [
        (i, j) for i, j in pairs if hamming_hex(hashes[i], hashes[j]) <= max_distance
    ]
