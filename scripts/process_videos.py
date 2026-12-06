"""Deterministic CSV-driven face-frame extraction; never fetches dataset files."""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.lineage import sha256_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--videos",
        required=True,
        help="CSV with video_path,label,video_id and provenance columns",
    )
    parser.add_argument("--config", required=True, help="YAML processing parameters")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg_blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    config_id = hashlib.sha256(cfg_blob.encode()).hexdigest()[:16]

    out = Path(args.output) / config_id
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(args.videos)
    required = {"video_path", "video_id", "label"}
    if required - set(source.columns):
        raise ValueError(
            f"Video CSV missing columns: {sorted(required - set(source.columns))}"
        )

    manifest_path = out / "manifest.csv"
    failures_path = out / "processing_failures.csv"

    existing = (
        pd.read_csv(manifest_path).to_dict("records") if manifest_path.exists() else []
    )
    completed = {str(row.get("video_id")) for row in existing}
    failures = (
        pd.read_csv(failures_path).to_dict("records") if failures_path.exists() else []
    )

    detector_path = cfg.get("face_cascade") or (
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(str(detector_path))
    if cascade.empty():
        raise RuntimeError(f"Unable to load face detector: {detector_path}")

    margin = float(cfg.get("crop_margin", 0.2))
    resolution = int(cfg.get("image_size", 224))
    frame_count = int(cfg.get("frames_per_video", 16))
    seed = int(cfg.get("seed", 42))

    if frame_count < 1 or resolution < 1 or margin < 0:
        raise ValueError("Invalid extraction configuration")

    for _, row in source.iterrows():
        video_id = str(row.video_id)
        if video_id in completed:
            continue

        path = Path(row.video_path)
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Video not found: {path}")

            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError("Video cannot be opened")

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if total < 1 or fps <= 0:
                raise ValueError("Invalid frame count or FPS")

            indices = sorted(
                set(np.linspace(0, total - 1, frame_count).round().astype(int))
            )
            video_records = []
            source_hash = sha256_file(path)
            written = 0

            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, image = cap.read()
                if not ok or image is None:
                    raise ValueError(f"Frame decode failed at index {index}")

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
                )
                if len(faces) == 0:
                    raise ValueError(f"No face detected at sampled frame {index}")

                # Largest detected face; deterministic tie-breaking by coordinate ordering.
                x, y, w, h = sorted(
                    faces.tolist(), key=lambda b: (-b[2] * b[3], b[1], b[0])
                )[0]
                pad = int(max(w, h) * margin)
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(image.shape[1], x + w + pad)
                y1 = min(image.shape[0], y + h + pad)

                crop = cv2.resize(
                    image[y0:y1, x0:x1],
                    (resolution, resolution),
                    interpolation=cv2.INTER_AREA,
                )

                target = (
                    frames_dir
                    / f"{hashlib.sha256(video_id.encode()).hexdigest()[:16]}_{index:08d}.jpg"
                )
                if not cv2.imwrite(
                    str(target),
                    crop,
                    [cv2.IMWRITE_JPEG_QUALITY, int(cfg.get("jpeg_quality", 95))],
                ):
                    raise OSError(f"Image write failed: {target}")

                record = {
                    key: row[key] for key in source.columns if key != "video_path"
                }
                record.update(
                    image_path=str(target.resolve()),
                    dataset_name=row.get("dataset_name", ""),
                    frame_index=int(index),
                    timestamp=float(index) / fps,
                    extraction_config_id=config_id,
                    file_hash=sha256_file(target),
                    source_video_file_hash=source_hash,
                )
                video_records.append(record)
                written += 1

            existing.extend(video_records)
            cap.release()
            completed.add(video_id)
            logger.info(f"processed {video_id}: {written} frames")

        except Exception as exc:
            try:
                cap.release()
            except Exception:
                pass
            failures.append(
                {
                    "video_id": video_id,
                    "video_path": str(path),
                    "reason": str(exc),
                    "extraction_config_id": config_id,
                }
            )
            logger.error(f"FAILED {video_id}: {exc}")

        pd.DataFrame(existing).to_csv(manifest_path, index=False)
        pd.DataFrame(
            failures,
            columns=["video_id", "video_path", "reason", "extraction_config_id"],
        ).to_csv(failures_path, index=False)

    metadata = {
        "extraction_config_id": config_id,
        "configuration": cfg,
        "software": {"opencv": cv2.__version__, "pandas": pd.__version__},
        "source_csv_sha256": sha256_file(args.videos),
        "seed": seed,
        "note": "Sampling is deterministic linspace; seed is recorded but not used by this strategy.",
    }
    (out / "processing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info(f"manifest: {manifest_path}; failures: {failures_path}")


if __name__ == "__main__":
    main()
