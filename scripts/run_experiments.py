import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def command_args(script, args):
    return [sys.executable, str(script), *args]


def run(name, args):
    print(f"\n== {name} ==")
    subprocess.run(command_args(Path(__file__).with_name(args[0]), args[1]), check=True)


def main():
    parser = argparse.ArgumentParser(description="Run configured training and evaluation experiments.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--grid", default="configs/experiments.yaml")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    grid = yaml.safe_load((root / args.grid).read_text(encoding="utf-8"))
    data = cfg["data"]
    manifests = [
        ("test", data["test_csv"]),
        ("unseen", data["unseen_csv"]),
    ]

    experiment_rows = []
    ablations = [grid["baseline"], *grid.get("branch_ablation", [])]
    seen_names = set()
    for index, experiment in enumerate(ablations):
        kind = experiment["kind"]
        fusion = experiment.get("fusion", "concat")
        method = experiment.get("frequency_method", "dct")
        run_name = f"{index:02d}_{kind}_{fusion}_{method}"
        if run_name in seen_names:
            run_name += f"_{index}"
        seen_names.add(run_name)

        train_args = [
            "--config", str(root / args.config),
            "--kind", kind,
            "--fusion", fusion,
            "--frequency-method", method,
            "--run-name", run_name,
        ]
        if args.no_pretrained:
            train_args.append("--no-pretrained")
        if args.epochs:
            train_args.extend(["--epochs", str(args.epochs)])
        run(f"training {run_name}", ["train.py", *train_args])

        checkpoint = root / cfg["output_dir"] / "checkpoints" / f"{run_name}.pt"
        for split, manifest in manifests:
            if not manifest or not (root / manifest).is_file():
                continue
            result = root / cfg["output_dir"] / "results" / f"{run_name}_{split}.json"
            evaluate_args = [
                "--manifest", str(root / manifest),
                "--checkpoint", str(checkpoint),
                "--kind", kind,
                "--fusion", fusion,
                "--frequency-method", method,
                "--output", str(result),
            ]
            if split == "test":
                evaluate_args.extend([
                    "--predictions-output",
                    str(root / cfg["output_dir"] / "results" / f"{run_name}_predictions.csv"),
                ])
            run(f"evaluation {run_name} {split}", ["evaluate.py", *evaluate_args])
            experiment_rows.append({"run": run_name, "split": split, "result": str(result)})

        for corruption in grid.get("robustness", {}).get("corruptions", []):
            for severity in grid.get("robustness", {}).get("severities", []):
                if not (root / data["test_csv"]).is_file():
                    continue
                result = root / cfg["output_dir"] / "results" / f"{run_name}_robust_{corruption}_{severity}.json"
                evaluate_args = [
                    "--manifest", str(root / data["test_csv"]),
                    "--checkpoint", str(checkpoint),
                    "--kind", kind,
                    "--fusion", fusion,
                    "--frequency-method", method,
                    "--corruption", corruption,
                    "--severity", str(severity),
                    "--output", str(result),
                ]
                run(f"robustness {run_name} {corruption} {severity}",
                    ["evaluate.py", *evaluate_args])
                experiment_rows.append({
                    "run": run_name,
                    "split": "test",
                    "corruption": corruption,
                    "severity": severity,
                    "result": str(result),
                })

    summary_path = root / cfg["output_dir"] / "results" / "experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"experiments": experiment_rows}, indent=2), encoding="utf-8")
    print(f"\nExperiment summary: {summary_path}")


if __name__ == "__main__":
    main()
