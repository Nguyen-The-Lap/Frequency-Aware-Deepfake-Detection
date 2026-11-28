import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_curve


def main():
    parser = argparse.ArgumentParser(description="Analyze thresholds from frame predictions.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default="outputs/results/threshold_analysis.json")
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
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
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
