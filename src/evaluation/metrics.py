"""Evaluation metrics for deepfake detection."""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def _eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER).

    Args:
        labels: Ground truth labels (0/1).
        scores: Predicted probabilities for class 1.

    Returns:
        EER value.
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    index = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[index] + fnr[index]) / 2)


def evaluate_predictions(
    labels: np.ndarray | list,
    scores: np.ndarray | list,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate binary classification predictions.

    Args:
        labels: Ground truth labels (0/1).
        scores: Predicted probabilities for class 1.
        threshold: Decision threshold for accuracy/confusion matrix.

    Returns:
        Dictionary with accuracy, confusion_matrix, roc_auc, and eer.

    Raises:
        ValueError: If inputs are empty or shape mismatch.
    """
    labels_arr = np.asarray(labels, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)

    if labels_arr.size == 0 or labels_arr.shape != scores_arr.shape:
        raise ValueError("labels and scores must be non-empty arrays of equal shape")

    pred = (scores_arr >= threshold).astype(int)

    result = {
        "accuracy": float(accuracy_score(labels_arr, pred)),
        "confusion_matrix": confusion_matrix(labels_arr, pred, labels=[0, 1]).tolist(),
    }

    unique_labels = np.unique(labels_arr)
    if unique_labels.size == 2:
        result["roc_auc"] = float(roc_auc_score(labels_arr, scores_arr))
        result["eer"] = _eer(labels_arr, scores_arr)
    else:
        result["roc_auc"] = float("nan")
        result["eer"] = float("nan")
        logger.warning(
            "Only one class present in labels; ROC-AUC and EER set to NaN"
        )

    return result


def aggregate_video_predictions(
    video_ids: np.ndarray | list,
    labels: np.ndarray | list,
    scores: np.ndarray | list,
) -> pd.DataFrame:
    """Aggregate frame-level predictions to video-level by mean score.

    Args:
        video_ids: Video identifier for each frame.
        labels: Ground truth labels for each frame.
        scores: Predicted scores for each frame.

    Returns:
        DataFrame with columns: video_id, label, score (mean per video).

    Raises:
        ValueError: If any video has inconsistent ground-truth labels.
    """
    frame = pd.DataFrame({"video_id": video_ids, "label": labels, "score": scores})
    grouped = frame.groupby("video_id", sort=True)

    if (grouped["label"].nunique() > 1).any():
        raise ValueError("A video has inconsistent ground-truth labels")

    return grouped.agg(label=("label", "first"), score=("score", "mean")).reset_index()
