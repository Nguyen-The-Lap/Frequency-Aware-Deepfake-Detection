import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_curve

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze thresholds from frame predictions."
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default="outputs/results/threshold_analysis.json")
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    if not predictions_path.exists():
        logger.error(f"Predictions file not found: {predictions_path}")
        return

    frame = pd.read_csv(predictions_path)
    required = {"label", "score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")

    fpr, tpr, thresholds = roc_curve(frame["label"], frame["score"])
    if len(thresholds) == 0:
        raise ValueError("No thresholds could be computed")

    index = int(((tpr - fpr).argmax()))
    threshold = float(thresholds[index])
    predicted = (frame["score"].to_numpy() >= threshold).astype(int)
    accuracy = float((predicted == frame["label"].to_numpy()).mean())

    report = {
        "threshold_method": "Youden J",
        "threshold": threshold,
        "frame_accuracy": accuracy,
        "fpr": float(fpr[index]),
        "tpr": float(tpr[index]),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(f"Threshold analysis: {json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
