import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.manifest import FrameDataset
from src.evaluation.metrics import aggregate_video_predictions, evaluate_predictions
from src.evaluation.corruptions import corrupt_batch
from src.models import DeepfakeDetector
from src.utils.reproducibility import seed_everything

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Frame and video level evaluation.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--kind", choices=["rgb", "frequency", "dual"], default="rgb")
    parser.add_argument("--fusion", choices=["concat", "gated"], default="concat")
    parser.add_argument(
        "--frequency-method", choices=["dct", "fft", "srm"], default="dct"
    )
    parser.add_argument(
        "--frequency-bands", help="Comma-separated frequency bands (low,mid,high)"
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--corruption", choices=["jpeg", "blur", "resize", "noise"])
    parser.add_argument("--severity", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="Optional JSON output path")
    parser.add_argument("--predictions-output", help="Optional CSV output path")
    args = parser.parse_args()

    seed_everything(args.seed)

    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    logger.info(f"Using device: {device}")

    ds = FrameDataset(args.manifest, image_size=args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    selected_bands = (
        tuple(args.frequency_bands.split(",")) if args.frequency_bands else None
    )

    model = DeepfakeDetector(
        args.kind,
        pretrained=False,
        fusion=args.fusion,
        frequency_method=args.frequency_method,
        selected_bands=selected_bands,
    ).to(device)

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.eval()

    labels, scores, videos = [], [], []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            if args.corruption:
                images = corrupt_batch(
                    images, args.corruption, args.severity, seed=args.seed
                )
            logits = model(images)
            scores.extend(logits.softmax(1)[:, 1].cpu().numpy())
            labels.extend(batch["label"].numpy())
            videos.extend(batch["video_id"])

    frame_metrics = evaluate_predictions(labels, scores)
    logger.info(f"Frame-level: {frame_metrics}")

    video = aggregate_video_predictions(videos, labels, scores)
    video_metrics = evaluate_predictions(video.label, video.score)
    logger.info(f"Video-level: {video_metrics}")

    if args.predictions_output:
        predictions_path = Path(args.predictions_output)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "video_id": videos,
                "label": labels,
                "score": np.asarray(scores, dtype=float),
            }
        ).to_csv(predictions_path, index=False)
        logger.info(f"Saved frame predictions to {predictions_path}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "manifest": str(args.manifest),
            "checkpoint": str(args.checkpoint),
            "kind": args.kind,
            "fusion": args.fusion,
            "frequency_method": args.frequency_method,
            "frequency_bands": args.frequency_bands,
            "corruption": args.corruption,
            "severity": args.severity,
            "seed": args.seed,
            "frame": frame_metrics,
            "video": video_metrics,
        }
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info(f"Saved evaluation report to {output_path}")


if __name__ == "__main__":
    main()
