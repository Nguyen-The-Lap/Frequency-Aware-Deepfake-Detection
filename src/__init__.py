"""Frequency-aware deepfake detection research package."""

__version__ = "0.1.0"

from .models import DeepfakeDetector
from .datasets import FrameDataset, load_manifest, validate_split_manifests
from .training import Trainer
from .evaluation import evaluate_predictions, aggregate_video_predictions, corrupt_batch

__all__ = [
    "DeepfakeDetector",
    "FrameDataset",
    "load_manifest",
    "validate_split_manifests",
    "Trainer",
    "evaluate_predictions",
    "aggregate_video_predictions",
    "corrupt_batch",
]
