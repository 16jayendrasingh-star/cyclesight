"""Evaluate intervals and transfer using frozen MATR predictors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.stats import paired_bootstrap_delta_rmse
from src.models.tabular import fit_predict_tabular
from src.uq.conformal import adaptive_conformal_stream, cv_plus_intervals


def audit(train, test, folds, model, seed, output):
    """Pair each held-out residual with the same fold's test predictions."""
    idx = train.set_index("cell_id", drop=False)
    truth = []
    estimates = []
    paired = []
    for split in folds:
        fitting = idx.loc[split["train"]]
        _, val = fit_predict_tabular(
            model, fitting, idx.loc[split["val"]], seed=seed + split["fold"]
        )
        _, external = fit_predict_tabular(model, fitting, test, seed=seed + split["fold"])
        truth.extend(val.y_true_log10)
        estimates.extend(val.y_pred_log10)
        paired.extend([external.y_pred_log10] * len(val.cell_ids))
    _, base = fit_predict_tabular(model, train, test, seed=seed)
    scores = np.abs(np.array(truth) - np.array(estimates))
    rows = []
    for alpha in (0.2, 0.1, 0.05):
        intervals = {
            "CV+": cv_plus_intervals(
                np.asarray(truth), np.asarray(estimates), np.asarray(paired), alpha=alpha
            ),
            "ACI (cell ID order)": adaptive_conformal_stream(
                base.y_true_log10, base.y_pred_log10, scores, target_alpha=alpha
            ),
        }
        for method, interval in intervals.items():
            lo, hi = 10**interval.lower, 10**interval.upper
            y = base.y_true_cycles
            rows.append(
                dict(
                    method=method,
                    nominal=1 - alpha,
                    coverage=float(np.mean((lo <= y) & (y <= hi))),
                    mean_width=float(np.mean(hi - lo)),
                )
            )
    (output / "interval_audit.json").write_text(json.dumps({"results": rows}, allow_nan=False))


def stack_comparison(directory, baseline):
    """Resample paired cell errors separately within each held-out batch."""
    splits = json.loads((directory / "splits.json").read_text())["severson"]
    table = pd.read_csv(directory / "ensemble_cells.csv", index_col="cell_id")
    predictions = pd.read_csv(directory / "neural_predictions.csv")
    labels = predictions.groupby("cell_id").actual
    if not labels.nunique().eq(1).all():
        raise ValueError("Inconsistent lifetime labels across seeds")
    rows = []
    for partition in ("primary_test", "secondary_test"):
        cells = splits[partition]
        delta = paired_bootstrap_delta_rmse(
            labels.first().loc[cells], table.loc[cells, baseline], table.loc[cells, "stack"]
        )
        rows.append(
            {
                "split": partition,
                "RMSE change": delta["delta_rmse_b_minus_a"],
                "lower 95%": delta["ci_low"],
                "upper 95%": delta["ci_high"],
            }
        )
    return pd.DataFrame(rows)


def summarize(directory):
    """Write reports only from a completed benchmark run."""
    directory = Path(directory)
    data = json.loads((directory / "benchmarks.json").read_text())
    worst = pd.read_csv(directory / "worst_cells.csv")
    model = data["best_tier1_model"]
    bench = pd.DataFrame(data["results"])
    selected = bench.loc[bench.model == model].iloc[0]
    report = [
        "# Drona battery lifetime study",
        f"The lowest training-fold RMSE selected {model}. The model uses the first 100 cycles.",
        f"Primary RMSE was {selected.primary_rmse:.1f} cycles. Secondary RMSE was {selected.secondary_rmse:.1f} cycles.",
        "## Largest primary errors",
        "Positive residuals overestimate life. Negative residuals underestimate life.",
        worst.to_markdown(index=False, floatfmt=".1f"),
        "## Calibration",
        "The deployed interval uses pooled training-fold errors. Model selection shares these folds. Coverage is empirical. The adaptive audit reveals one lifetime after each prediction in cell ID order.",
        pd.DataFrame(
            json.loads((directory / "interval_audit.json").read_text())["results"]
        ).to_markdown(index=False, floatfmt=".3f"),
    ]
    ensemble = directory / "ensemble.json"
    if ensemble.exists():
        saved = json.loads(ensemble.read_text())
        results = pd.DataFrame(saved["results"])
        errors = results.pivot(index="model", columns="split", values="rmse")
        weights = ", ".join(
            f"{name} {weight:.1%}" for name, weight in saved["weights"].items() if weight > 0
        )
        report.extend(
            [
                "## Predictions after 100 cycles",
                "RMSE in cycles on 43 primary and 40 secondary cells. Each neural prediction "
                "averages five seeds. The table compares models on the held-out batches. "
                "The deployed model was selected using training folds only.",
                errors.to_markdown(floatfmt=".1f"),
                f"The stack uses normalized nonnegative weights fitted on out-of-fold predictions "
                f"from the training cells ({weights}).",
            ]
        )
        report.extend(
            [
                f"### Stack versus {model}",
                "Negative values favor the stack. Intervals use 10,000 paired bootstrap samples "
                "of cells within each test batch, holding fitted models fixed. These intervals "
                "omit training variability and shifts to new batches.",
                stack_comparison(directory, model).to_markdown(index=False, floatfmt=".1f"),
            ]
        )
    transfer = directory / "transfer.json"
    if transfer.exists():
        rows = pd.DataFrame(json.loads(transfer.read_text())["results"])
        if not rows.empty:
            report.extend(
                [
                    "## Transfer after 100 cycles",
                    "A capacity-only Ridge model uses the MATR training batch and the listed "
                    "number of labeled target cells (support). Errors are in cycles. Each support "
                    "size changes the test subset, so the scores cannot isolate the effect of adding labels.",
                    rows.to_markdown(index=False, floatfmt=".1f"),
                ]
            )
    (directory / "report.md").write_text("\n\n".join(report), encoding="utf-8", newline="\n")
    card = {
        "model": model,
        "target": "Total cycle life in cycles",
        "training": "MATR batch 1",
        "testing": ["MATR batch 2", "MATR batch 3"],
        "limits": "Illustrative trajectory and knee. Validate coverage on each new protocol and chemistry.",
        "primary_rmse": float(selected.primary_rmse),
        "secondary_rmse": float(selected.secondary_rmse),
    }
    (directory / "model_card.json").write_text(json.dumps(card, indent=2))
    (directory / "model_card.md").write_text(
        "# Drona model card\n\n" + "\n".join(f"- **{key}** {value}" for key, value in card.items())
    )


def run(root):
    from src.config import load_config

    root = Path(root)
    out = root / "artifacts"
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    model = json.loads((out / "benchmarks.json").read_text())["best_tier1_model"]
    splits = json.loads((out / "splits.json").read_text())
    table = pd.read_parquet(root / "processed/features_matr_k100.parquet").set_index(
        "cell_id", drop=False
    )
    train = table.loc[splits["severson"]["train"]]
    test = table.loc[splits["severson"]["primary_test"]]
    audit(train, test, splits["matr_cv"], model, seed, out)
    import joblib

    from src.features.early_cycle import build_feature_table

    bundle = joblib.load(out / "models/serving_bundle.joblib")
    pipe = bundle["pipeline"]
    shapley = permutation_shap(pipe, train, test, seed)
    shapley.to_csv(out / "shap_log10.csv")
    cells = pd.read_parquet(root / "processed/cells.parquet")
    cycles = pd.read_parquet(root / "processed/cycles.parquet")
    external = cells.loc[
        (cells.dataset != "MATR") & (cells.cycle_life > 100) & (cells.qc_flag != "right_censored")
    ]
    if len(external):
        features = []
        with np.load(root / "processed/early_curves.npz") as archive:
            for ds, subset in external.groupby("dataset"):
                prefix = "q_d_" if ds == "CLO" else "q_norm_"
                grids = {
                    cid: archive[prefix + cid] for cid in subset.cell_id if prefix + cid in archive
                }
                features.append(
                    build_feature_table(
                        subset,
                        cycles,
                        grids,
                        np.linspace(0, 1, next(iter(grids.values())).shape[1] if grids else 200),
                        cutoff_k=100,
                        include_temperature=False,
                    )
                )
        external_features = pd.concat(features, ignore_index=True)
        evaluate_transfer(train, external_features, seed, out)
    summarize(out)


def evaluate_transfer(train, external, seed, output):
    """Evaluate capacity-only extrapolation, never fit on held-out cell labels."""
    from src.evaluation.stats import regression_metrics
    from src.models.tabular import get_feature_columns

    common = [
        col
        for col in get_feature_columns(train, include_temperature=False)
        if col.startswith(("soh_", "qd_")) and col in external
    ]
    rows = []
    for dataset, sub in external.groupby("dataset"):
        sub = sub.sort_values("cell_id")
        for frac in [0, 0.1, 0.2]:
            count = int(len(sub) * frac)
            if frac and count == 0:
                continue
            support = sub.sample(n=count, random_state=seed)
            target = sub.drop(index=support.index)
            if target.empty:
                continue
            source = pd.concat([train, support], ignore_index=True)
            cols = [col for col in common if train[col].notna().any() and target[col].notna().any()]
            if not cols:
                continue
            _, pred = fit_predict_tabular("ridge", source, target, feature_cols=cols, seed=seed)
            metrics = regression_metrics(pred.y_true_cycles, pred.y_pred_cycles)
            rows.append(
                dict(
                    dataset=dataset,
                    support=count,
                    test=len(target),
                    rmse=metrics["rmse"],
                    mae=metrics["mae"],
                )
            )
    (output / "transfer.json").write_text(json.dumps({"results": rows}, allow_nan=False))


def permutation_shap(pipe, train, test, seed, n_permutations=64):
    """Monte Carlo Shapley values in log10 cycles with training median reference."""
    cols = list(pipe.feature_names_in_)
    reference = train[cols].median().to_numpy()
    observations = test[cols].to_numpy()
    rng = np.random.default_rng(seed)
    results = np.zeros_like(observations, dtype=float)
    for _ in range(n_permutations):
        order = rng.permutation(len(cols))
        path = np.broadcast_to(reference, (len(cols) + 1, len(test), len(cols))).copy()
        for step, j in enumerate(order, 1):
            path[step:, :, j] = observations[:, j]
        y = pipe.predict(pd.DataFrame(path.reshape(-1, len(cols)), columns=cols))
        results[:, order] += np.diff(y.reshape(len(cols) + 1, len(test)), axis=0).T
    return pd.DataFrame(results / n_permutations, columns=cols, index=test.index)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
