"""Create leakage and duplicate review reports from one or more frame manifests."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.lineage import candidate_pairs, hamming_hex, image_phash, sha256_file
from src.datasets.manifest import load_manifest

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="outputs/data_audit")
    parser.add_argument("--phash-distance", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    for split in ("train", "val", "test"):
        frame = load_manifest(getattr(args, split))
        frame["split"] = split
        parts.append(frame)

    data = pd.concat(parts, ignore_index=True)
    data["resolved_path"] = data.image_path.map(lambda p: str(Path(p).resolve()))

    errors = []
    hashes, phashes = [], []
    for path in data.resolved_path:
        try:
            hashes.append(sha256_file(path))
            phashes.append(image_phash(path))
        except (OSError, ValueError) as exc:
            hashes.append("")
            phashes.append("")
            errors.append({"path": path, "error": str(exc)})

    data["file_hash"], data["perceptual_hash"] = hashes, phashes

    key_cols = [
        c for c in ("source_group_id", "source_video_id", "video_id") if c in data
    ]
    if "source_group_id" not in data:
        # Fallback is deliberately conservative: this encodes only known video identity.
        data["source_group_id"] = data.video_id.astype(str)
        key_cols.insert(0, "source_group_id")

    duplicate_rows = []
    for field in ("file_hash", "source_group_id", "source_video_id", "video_id"):
        if field not in data:
            continue
        for value, group in data[data[field].astype(str).ne("")].groupby(field):
            splits = sorted(group.split.unique())
            if len(group) > 1:
                duplicate_rows.append(
                    {
                        "relationship": field,
                        "identifier": value,
                        "count": len(group),
                        "splits": ";".join(splits),
                        "paths": ";".join(group.resolved_path.unique()),
                    }
                )

    valid = (
        data[data.perceptual_hash.ne("")]
        .drop_duplicates("resolved_path")
        .reset_index(drop=True)
    )

    near = []
    for i, j in candidate_pairs(valid.perceptual_hash.tolist(), args.phash_distance):
        a, b = valid.iloc[i], valid.iloc[j]
        if a.resolved_path != b.resolved_path:
            near.append(
                {
                    "relationship": "suspected_frame_near_duplicate",
                    "path_a": a.resolved_path,
                    "path_b": b.resolved_path,
                    "video_a": a.video_id,
                    "video_b": b.video_id,
                    "split_a": a.split,
                    "split_b": b.split,
                    "distance": hamming_hex(a.perceptual_hash, b.perceptual_hash),
                    "review_status": "needs_manual_review",
                }
            )

    pd.DataFrame(duplicate_rows).to_csv(out / "duplicate_report.csv", index=False)
    pd.DataFrame(
        near,
        columns=[
            "relationship",
            "path_a",
            "path_b",
            "video_a",
            "video_b",
            "split_a",
            "split_b",
            "distance",
            "review_status",
        ],
    ).to_csv(out / "uncertain_matches_review.csv", index=False)

    data.to_csv(out / "source_groups.csv", index=False)

    conflicts = [r for r in duplicate_rows if len(r["splits"].split(";")) > 1]

    summary = {
        "videos_inspected": int(data.video_id.nunique()),
        "frames_inspected": len(data),
        "unique_source_groups": int(data.source_group_id.nunique()),
        "exact_file_duplicate_groups": int(
            (data[data.file_hash.ne("")].groupby("file_hash").size() > 1).sum()
        ),
        "suspected_near_duplicate_pairs": len(near),
        "cross_split_conflict_groups": len(conflicts),
        "uncertain_relationships": len(near),
        "processing_errors": errors,
        "remediation": (
            "Review uncertain_matches_review.csv; reconcile provenance with "
            "official dataset metadata; rebuild group-consistent splits. "
            "No rows were reassigned or deleted."
        ),
    }

    (out / "leakage_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        [{"type": "cross_split_conflict", **r} for r in conflicts]
        + [{"type": "uncertain_near_duplicate", **r} for r in near]
    ).to_csv(out / "leakage_report.csv", index=False)
    (out / "split_integrity_report.json").write_text(
        json.dumps(
            {
                "status": (
                    "review_required"
                    if conflicts or near or errors
                    else "no_detected_conflicts"
                ),
                **summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
