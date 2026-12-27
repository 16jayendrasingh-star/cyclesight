"""Inspect a mounted CycleSight run without starting training or loading model weights."""

import json
import sys
from pathlib import Path

SEEDS = range(42, 47)
VARIANTS = ("cnn", "hybrid", "ssl", "no_physics", "no_fusion")
CUTOFFS = (10, 20, 30, 50, 75, 100)


def training_folds(splits):
    batches = splits["severson"]
    return splits["matr_cv"] + [
        {"train": batches["train"], "val": batches["primary_test"] + batches["secondary_test"]}
    ]


def progress(root):
    root = Path(root)
    splits = json.loads((root / "artifacts/splits.json").read_text())
    expected = [
        f"{model}-{seed}-{fold}.pt"
        for seed in SEEDS
        for fold in range(len(training_folds(splits)))
        for model in VARIANTS
    ]
    folder = root / "checkpoints"
    saved = {p.name for p in folder.glob("*.pt") if p.is_file() and p.stat().st_size}
    missing = [name for name in expected if name not in saved]
    print(f"{len(expected) - len(missing)}/{len(expected)} nonempty checkpoint files")
    if missing:
        print("First missing:", missing[0])
    for name in (
        "neural_predictions.csv",
        "ensemble.json",
        "neural_summary.csv",
        "explanations.json",
    ):
        path = root / "artifacts" / name
        print(name, "present" if path.is_file() and path.stat().st_size else "missing")
    return missing


if __name__ == "__main__":
    progress(sys.argv[1])
