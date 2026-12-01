"""CSV-backed frame manifests and strict video-level split validation."""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

LABELS = {"REAL": 0, "FAKE": 1, "0": 0, "1": 1}
VALID_LABELS = frozenset(LABELS.keys())


def load_manifest(
    csv_path: str | Path,
    image_column: str = "image_path",
    label_column: str = "label",
    video_column: str = "video_id",
) -> pd.DataFrame:
    """Load and validate a frame manifest CSV.

    Args:
        csv_path: Path to manifest CSV.
        image_column: Column name for image paths.
        label_column: Column name for labels.
        video_column: Column name for video IDs.

    Returns:
        Validated DataFrame with normalized labels.

    Raises:
        FileNotFoundError: If manifest file doesn't exist.
        ValueError: If manifest is invalid (missing columns, null values, unknown labels).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    frame = pd.read_csv(path)
    required = {image_column, label_column, video_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    if frame.empty:
        raise ValueError(f"Manifest is empty: {path}")

    # Check for null values in required columns
    null_cols = frame[[image_column, label_column, video_column]].isnull().any()
    if null_cols.any():
        null_list = null_cols[null_cols].index.tolist()
        raise ValueError(f"Manifest has null values in columns: {null_list}")

    # Normalize labels
    normalized = frame[label_column].astype(str).str.strip().str.upper()
    unknown = sorted(set(normalized) - VALID_LABELS)
    if unknown:
        raise ValueError(f"Unsupported labels {unknown}; use REAL/FAKE or 0/1")

    frame = frame.copy()
    frame[label_column] = normalized.map(LABELS).astype("int64")
    frame[image_column] = frame[image_column].astype(str)
    frame[video_column] = frame[video_column].astype(str)

    logger.debug(f"Loaded manifest {path}: {len(frame)} frames")
    return frame


def validate_split_manifests(
    manifests: Dict[str, Optional[str]],
    image_column: str = "image_path",
    label_column: str = "label",
    video_column: str = "video_id",
) -> Dict[str, int]:
    """Validate named splits using explicit lineage when available, then video IDs.

    Args:
        manifests: Mapping from split name to CSV path (None skips that split).
        image_column: Column name for image paths.
        label_column: Column name for labels.
        video_column: Column name for video IDs.

    Returns:
        Dictionary mapping split names to frame counts.

    Raises:
        ValueError: If leakage or inconsistent labels detected.
    """
    frames = {
        name: load_manifest(path, image_column, label_column, video_column)
        for name, path in manifests.items()
        if path is not None
    }

    owners: Dict[Tuple[str, str], str] = {}

    for split, frame in frames.items():
        # Check video-level lineage columns
        keys = [video_column] + [
            c for c in ("source_video_id", "source_group_id") if c in frame.columns
        ]

        for column in keys:
            for video in frame[column].dropna().astype(str).unique():
                if not video.strip():
                    continue
                key = (column, video)
                if key in owners:
                    raise ValueError(
                        f"Video leakage ({column}): {video!r} occurs in "
                        f"{owners[key]!r} and {split!r}"
                    )
                owners[key] = split

        # Check file hashes for exact duplicates
        if "file_hash" in frame.columns:
            for value in frame["file_hash"].dropna().astype(str).unique():
                key = ("file_hash", value)
                if key in owners:
                    raise ValueError(
                        f"Exact duplicate leakage: {value!r} occurs in "
                        f"{owners[key]!r} and {split!r}"
                    )
                owners[key] = split

        # Check label consistency within each video
        labels_per_video = frame.groupby(video_column)[label_column].nunique()
        inconsistent = labels_per_video[labels_per_video > 1].index.tolist()
        if inconsistent:
            raise ValueError(
                f"Videos have inconsistent labels in {split}: {inconsistent[:5]}"
            )

    counts = {name: len(frame) for name, frame in frames.items()}
    logger.info(f"Validated splits: {counts}")
    return counts


class FrameDataset(Dataset):
    """PyTorch Dataset for frame manifests."""

    def __init__(
        self,
        manifest: str | Path,
        image_size: int = 224,
        image_column: str = "image_path",
        label_column: str = "label",
        video_column: str = "video_id",
    ):
        """Initialize dataset.

        Args:
            manifest: Path to manifest CSV.
            image_size: Target image size (square).
            image_column: Column name for image paths.
            label_column: Column name for labels.
            video_column: Column name for video IDs.

        Raises:
            ValueError: If image_size is not positive.
        """
        if image_size < 1:
            raise ValueError("image_size must be positive")

        self.frame = load_manifest(manifest, image_column, label_column, video_column).reset_index(
            drop=True
        )
        self.image_column = image_column
        self.label_column = label_column
        self.video_column = video_column
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        """Get a single sample.

        Args:
            index: Sample index.

        Returns:
            Dictionary with keys: image (Tensor), label (Tensor), video_id (str), image_path (str).

        Raises:
            RuntimeError: If image cannot be read.
        """
        row = self.frame.iloc[index]
        path = Path(row[self.image_column])

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255.0)

        return {
            "image": tensor,
            "label": torch.tensor(int(row[self.label_column]), dtype=torch.long),
            "video_id": str(row[self.video_column]),
            "image_path": str(path),
        }
