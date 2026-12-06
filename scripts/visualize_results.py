import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Plot experiment JSON result summaries."
    )
    parser.add_argument("--input", default="outputs/results/experiment_summary.json")
    parser.add_argument("--output", default="outputs/figures/results.png")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return

    summary = json.loads(input_path.read_text(encoding="utf-8"))
    rows = []
    for item in summary["experiments"]:
        if item.get("corruption"):
            continue
        result_path = Path(item["result"])
        if not result_path.is_file():
            continue
        report = json.loads(result_path.read_text(encoding="utf-8"))
        if item["split"] == "test":
            rows.append(
                (item["run"], report["video"]["accuracy"], report["video"]["roc_auc"])
            )

    if not rows:
        raise ValueError("No test result files were found")

    names = [row[0] for row in rows]
    accuracy = [row[1] for row in rows]
    auc = [row[2] for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(names, accuracy)
    axes[0].set_title("Video Accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[1].bar(names, auc)
    axes[1].set_title("Video ROC-AUC")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    logger.info(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
