"""Fit a nonnegative stack on cell-level out-of-fold predictions, evaluate once by batch."""

import json
from pathlib import Path

import pandas as pd
from scipy.optimize import nnls

from src.evaluation.stats import regression_metrics
from src.models.tabular import fit_predict_tabular


def evaluate(root):
    root = Path(root)
    out = root / "artifacts"
    split = json.loads((out / "splits.json").read_text())
    holdouts = split["severson"]
    neural = pd.read_csv(out / "neural_predictions.csv")
    features = pd.read_parquet(root / "processed/features_matr_k100.parquet").set_index(
        "cell_id", drop=False
    )
    k = neural[neural.cutoff == 100]
    if k.duplicated(["model", "seed", "cell_id"]).any():
        raise ValueError("Repeated cell across validation folds")
    counts = k.groupby(["cell_id", "model"]).seed.nunique()
    if (counts != 5).any():
        raise ValueError("Need all five seeds for each cell and architecture")
    table = k.pivot_table(index="cell_id", columns="model", values="eol", aggfunc="mean")
    list(table.columns)
    train = features.loc[holdouts["train"]]
    evaluation = holdouts["primary_test"] + holdouts["secondary_test"]
    for model in ["ridge", "lightgbm", "gpr"]:
        for fold in split["matr_cv"] + [{"train": holdouts["train"], "val": evaluation}]:
            _, pred = fit_predict_tabular(
                model, features.loc[fold["train"]], features.loc[fold["val"]], seed=42
            )
            table.loc[pred.cell_ids, model] = pred.y_pred_cycles
    if table.isna().any().any() or (table <= 0).any().any():
        raise ValueError("Missing or nonpositive prediction")
    weights, _ = nnls(table.loc[train.index].to_numpy(), train.cycle_life.to_numpy())
    if weights.sum() <= 0:
        raise ValueError("Degenerate stack")
    weights /= weights.sum()
    result = {"weights": dict(zip(table.columns, weights.tolist(), strict=True)), "results": []}
    table["stack"] = table.to_numpy() @ weights
    for partition in ["primary_test", "secondary_test"]:
        cells = holdouts[partition]
        actual = features.loc[cells].cycle_life.to_numpy()
        for column in table:
            metrics = regression_metrics(actual, table.loc[cells, column].to_numpy())
            result["results"].append({"split": partition, "model": column, **metrics})
    table.to_csv(out / "ensemble_cells.csv")
    (out / "ensemble.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    scores = []
    for (name, seed, kval), frame in neural.groupby(["model", "seed", "cutoff"]):
        for partition in ["primary_test", "secondary_test"]:
            test = frame.loc[frame.cell_id.isin(holdouts[partition])]
            score = regression_metrics(test.actual.to_numpy(), test.eol.to_numpy())
            scores.append(
                dict(
                    model=name,
                    seed=seed,
                    cutoff=kval,
                    split=partition,
                    rmse=score["rmse"],
                    mae=score["mae"],
                )
            )
    pd.DataFrame(scores).groupby(["model", "cutoff", "split"])[["rmse", "mae"]].agg(
        ["mean", "std"]
    ).to_csv(out / "neural_summary.csv")
    return result
