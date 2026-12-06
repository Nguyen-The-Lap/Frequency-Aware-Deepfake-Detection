#!/usr/bin/env python
"""Reproducible experiment runner for frequency-aware deepfake detection.

Reads configs/experiments.yaml, executes each condition with configuration
snapshots (git hash, seed, manifest checksums, dependency versions), and
records video-level metrics. Supports resuming interrupted experiments.
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.reproducibility import seed_everything

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def get_dependency_versions() -> Dict[str, str]:
    versions = {}
    try:
        versions["torch"] = torch.__version__
        versions["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            versions["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    try:
        import torchvision

        versions["torchvision"] = torchvision.__version__
    except Exception:
        pass
    try:
        import cv2

        versions["opencv"] = cv2.__version__
    except Exception:
        pass
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import pandas

        versions["pandas"] = pandas.__version__
    except Exception:
        pass
    try:
        import sklearn

        versions["sklearn"] = sklearn.__version__
    except Exception:
        pass
    return versions


def file_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_checksums(manifest_paths: Dict[str, Optional[str]]) -> Dict[str, str]:
    checksums = {}
    for split, path in manifest_paths.items():
        if path and Path(path).exists():
            checksums[split] = file_checksum(Path(path))
        else:
            checksums[split] = "missing"
    return checksums


def load_experiment_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def build_experiment_grid(exp_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build list of experiment configurations from experiments.yaml."""
    experiments = []

    # Baseline
    baseline = exp_config.get("baseline", {})
    if baseline:
        experiments.append({"name": "baseline", **baseline})

    # Branch ablation
    for i, cond in enumerate(exp_config.get("branch_ablation", [])):
        experiments.append({"name": f"branch_ablation_{i}", **cond})

    # Frequency ablation
    for i, cond in enumerate(exp_config.get("frequency_ablation", [])):
        experiments.append({"name": f"frequency_ablation_{i}", **cond})

    # Frequency bands ablation
    for i, cond in enumerate(exp_config.get("frequency_bands_ablation", [])):
        experiments.append({"name": f"frequency_bands_ablation_{i}", **cond})

    # Robustness
    robustness = exp_config.get("robustness", {})
    corruptions = robustness.get("corruptions", [])
    severities = robustness.get("severities", [1])
    seeds = robustness.get("seeds", [42])
    for corr in corruptions:
        for sev in severities:
            for seed in seeds:
                experiments.append(
                    {
                        "name": f"robustness_{corr}_sev{sev}_seed{seed}",
                        "corruption": corr,
                        "severity": sev,
                        "seed": seed,
                    }
                )

    return experiments


def run_training(
    config_path: Path,
    kind: str,
    fusion: str,
    frequency_method: str,
    frequency_bands: Optional[str],
    pretrained: bool,
    run_name: str,
    epochs: int,
    output_dir: Path,
    seed: int,
) -> Optional[Path]:
    """Run training script and return checkpoint path."""
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--config",
        str(config_path),
        "--kind",
        kind,
        "--fusion",
        fusion,
        "--frequency-method",
        frequency_method,
        "--run-name",
        run_name,
        "--epochs",
        str(epochs),
    ]
    if frequency_bands:
        cmd.extend(["--frequency-bands", frequency_bands])
    if not pretrained:
        cmd.append("--no-pretrained")

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)

    if result.returncode != 0:
        logger.error(f"Training failed for {run_name}:")
        logger.error(result.stdout)
        logger.error(result.stderr)
        return None

    checkpoint = output_dir / "checkpoints" / f"{run_name}.pt"
    if checkpoint.exists():
        return checkpoint
    return None


def run_evaluation(
    checkpoint: Path,
    manifest: str,
    kind: str,
    fusion: str,
    frequency_method: str,
    frequency_bands: Optional[str],
    image_size: int,
    batch_size: int,
    device: str,
    corruption: Optional[str],
    severity: int,
    seed: int,
    output_path: Path,
) -> Optional[Dict[str, Any]]:
    """Run evaluation script and return metrics."""
    cmd = [
        sys.executable,
        "scripts/evaluate.py",
        "--manifest",
        manifest,
        "--checkpoint",
        str(checkpoint),
        "--kind",
        kind,
        "--fusion",
        fusion,
        "--frequency-method",
        frequency_method,
        "--image-size",
        str(image_size),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
        "--seed",
        str(seed),
        "--output",
        str(output_path),
    ]
    if frequency_bands:
        cmd.extend(["--frequency-bands", frequency_bands])
    if corruption:
        cmd.extend(["--corruption", corruption, "--severity", str(severity)])

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)

    if result.returncode != 0:
        logger.error(f"Evaluation failed for {output_path}:")
        logger.error(result.stdout)
        logger.error(result.stderr)
        return None

    if output_path.exists():
        with output_path.open("r") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Run experiment grid")
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--data-config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="outputs/experiments")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from existing results"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print experiment plan without running"
    )
    parser.add_argument(
        "--only", nargs="+", help="Only run experiments matching these names"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training, only evaluate existing checkpoints",
    )
    args = parser.parse_args()

    exp_config = load_experiment_config(Path(args.config))
    data_config = load_experiment_config(Path(args.data_config))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build experiment grid
    experiments = build_experiment_grid(exp_config)

    if args.only:
        experiments = [
            e for e in experiments if any(name in e["name"] for name in args.only)
        ]

    # Load or create results index
    index_path = output_dir / "experiment_index.json"
    if args.resume and index_path.exists():
        with index_path.open("r") as f:
            index = json.load(f)
        completed = {e["name"] for e in index.get("completed", [])}
        logger.info(f"Resuming: {len(completed)} experiments already completed")
    else:
        index = {
            "created": datetime.now().isoformat(),
            "git_hash": get_git_hash(),
            "dependencies": get_dependency_versions(),
            "data_config": data_config,
            "manifest_checksums": manifest_checksums(
                {
                    "train": data_config["data"]["train_csv"],
                    "val": data_config["data"]["val_csv"],
                    "test": data_config["data"]["test_csv"],
                    "unseen": data_config["data"].get("unseen_csv"),
                }
            ),
            "completed": [],
            "failed": [],
        }
        completed = set()

    if args.dry_run:
        logger.info("Experiment plan:")
        for exp in experiments:
            status = "[done]" if exp["name"] in completed else "[pending]"
            logger.info(f"  {status}: {exp['name']} - {exp}")
        return

    for exp in experiments:
        name = exp["name"]
        if name in completed:
            logger.info(f"Skipping {name} (already completed)")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Running experiment: {name}")
        logger.info(f"{'='*60}")

        seed = exp.get("seed", data_config["seed"])
        seed_everything(seed)

        # Training parameters
        kind = exp.get("kind", data_config["model"]["kind"])
        fusion = exp.get("fusion", data_config["model"]["fusion"])
        frequency_method = exp.get("frequency_method", "dct")
        frequency_bands = exp.get("frequency_bands")
        pretrained = data_config["model"]["pretrained"]
        epochs = data_config["epochs"]
        image_size = data_config["image_size"]
        batch_size = data_config["batch_size"]
        device = data_config["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        run_name = name
        exp_output_dir = output_dir / name
        exp_output_dir.mkdir(parents=True, exist_ok=True)

        # Save experiment config snapshot
        exp_snapshot = {
            "name": name,
            "git_hash": index["git_hash"],
            "seed": seed,
            "dependencies": index["dependencies"],
            "manifest_checksums": index["manifest_checksums"],
            "config": exp,
            "data_config": data_config,
            "timestamp": datetime.now().isoformat(),
        }
        (exp_output_dir / "config_snapshot.json").write_text(
            json.dumps(exp_snapshot, indent=2)
        )

        checkpoint = None
        if not args.skip_training:
            logger.info(f"Training {run_name}...")
            checkpoint = run_training(
                Path(args.data_config),
                kind,
                fusion,
                frequency_method,
                frequency_bands,
                pretrained,
                run_name,
                epochs,
                output_dir,
                seed,
            )
            if checkpoint is None:
                logger.error(f"Training failed for {name}")
                index["failed"].append(
                    {
                        "name": name,
                        "reason": "training_failed",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                with index_path.open("w") as f:
                    json.dump(index, f, indent=2)
                continue
            # Copy checkpoint to experiment dir
            shutil.copy2(checkpoint, exp_output_dir / "checkpoint.pt")
        else:
            checkpoint = output_dir / "checkpoints" / f"{run_name}.pt"
            if not checkpoint.exists():
                logger.error(f"Checkpoint not found: {checkpoint}")
                index["failed"].append(
                    {
                        "name": name,
                        "reason": "checkpoint_missing",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                with index_path.open("w") as f:
                    json.dump(index, f, indent=2)
                continue

        # Evaluation
        eval_results = {}
        test_manifest = data_config["data"]["test_csv"]
        unseen_manifest = data_config["data"].get("unseen_csv")

        corruption = exp.get("corruption")
        severity = exp.get("severity", 1)

        # Test set evaluation
        test_output = exp_output_dir / "test_metrics.json"
        metrics = run_evaluation(
            checkpoint,
            test_manifest,
            kind,
            fusion,
            frequency_method,
            frequency_bands,
            image_size,
            batch_size,
            device,
            corruption,
            severity,
            seed,
            test_output,
        )
        if metrics:
            eval_results["test"] = metrics
            logger.info(
                f"Test video ROC-AUC: {metrics.get('video', {}).get('roc_auc', 'N/A'):.4f}"
            )

        # Unseen set evaluation
        if unseen_manifest and Path(unseen_manifest).exists():
            unseen_output = exp_output_dir / "unseen_metrics.json"
            metrics = run_evaluation(
                checkpoint,
                unseen_manifest,
                kind,
                fusion,
                frequency_method,
                frequency_bands,
                image_size,
                batch_size,
                device,
                corruption,
                severity,
                seed,
                unseen_output,
            )
            if metrics:
                eval_results["unseen"] = metrics
                logger.info(
                    f"Unseen video ROC-AUC: {metrics.get('video', {}).get('roc_auc', 'N/A'):.4f}"
                )

        # Save experiment result
        result = {
            "name": name,
            "config": exp,
            "seed": seed,
            "checkpoint": str(checkpoint),
            "eval_results": eval_results,
            "timestamp": datetime.now().isoformat(),
        }
        (exp_output_dir / "result.json").write_text(json.dumps(result, indent=2))

        index["completed"].append(result)
        with index_path.open("w") as f:
            json.dump(index, f, indent=2)

        logger.info(f"Completed {name}")

    logger.info(f"\nAll experiments done. Results in {output_dir}")
    logger.info(f"Index: {index_path}")


if __name__ == "__main__":
    main()
