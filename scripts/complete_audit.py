"""Recompute held-out comparisons from the frozen partitions and early features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from scripts.ensemble import validate_predictions
from scripts.research_audit import audit, summarize
from scripts.training_progress import VARIANTS
from src.evaluation.latex_tables import df_to_latex_booktabs
from src.evaluation.stats import (
    holm_bonferroni,
    paired_bootstrap_delta_rmse,
    paired_wilcoxon_abs_error,
    regression_metrics,
)
from src.models.tabular import fit_predict_tabular, get_feature_columns
from src.uq.conformal import (
    IntervalPrediction,
    adaptive_conformal_stream,
    cv_plus_intervals,
    normalized_conformal_intervals,
)
from src.uq.metrics import crps_gaussian, evaluate_intervals


def interval_study(train, domains, folds, columns):
    """Fit on source cells only. Each target stream starts with fresh calibration."""
    combined = pd.concat(domains.values(), ignore_index=True)
    observed, predicted, paired = [], [], []
    for fold in folds:
        fit = train.loc[fold["train"]]
        _, valid = fit_predict_tabular("ridge", fit, train.loc[fold["val"]], columns)
        _, test = fit_predict_tabular("ridge", fit, combined, columns)
        observed.extend(valid.y_true_log10)
        predicted.extend(valid.y_pred_log10)
        paired.extend([test.y_pred_log10] * len(valid.cell_ids))
    # Fixed random calibration subset independent of lifetime and holdout labels.
    calibration = train.sample(n=15, random_state=42)
    fitting = train.drop(calibration.index)
    _, gp = fit_predict_tabular("gpr", fitting, pd.concat([calibration, combined]), columns)
    n = len(calibration)
    sigma = gp.y_std_log10
    _, full = fit_predict_tabular("ridge", train, combined, columns)
    residuals = np.abs(np.array(observed) - np.array(predicted))
    rows = []
    offset = 0
    for domain, frame in domains.items():
        idx = slice(offset, offset + len(frame))
        offset += len(frame)
        truth = full.y_true_log10[idx]
        mean = gp.y_pred_log10[n:][idx]
        spread = sigma[n:][idx]
        width = norm.ppf(0.95) * spread
        intervals = {
            "GPR": IntervalPrediction(mean, mean - width, mean + width, 0.1),
            "Normalized CP": normalized_conformal_intervals(
                gp.y_true_log10[:n], gp.y_pred_log10[:n], sigma[:n], mean, spread
            ),
            "Ridge CV+": cv_plus_intervals(
                np.array(observed), np.array(predicted), np.array(paired)[:, idx]
            ),
            "Ridge ACI": adaptive_conformal_stream(truth, full.y_pred_log10[idx], residuals),
        }
        for method, interval in intervals.items():
            scores = evaluate_intervals(full.y_true_cycles[idx], interval.to_cycle_space())
            row = dict(
                domain=domain,
                method=method,
                n=len(frame),
                coverage=scores["picp"],
                width=scores["mpiw"],
                winkler=scores["winkler_score"],
                worst_group=scores["worst_group_picp"],
            )
            if method == "GPR":
                row["crps_log10"] = crps_gaussian(truth, mean, spread)
            rows.append(row)
    return rows


def comparisons(out, cells, batches):
    table = pd.read_csv(out / "ensemble_cells.csv", index_col="cell_id")
    rows = []
    for split in ("primary_test", "secondary_test"):
        ids = batches[split]
        actual = cells.loc[ids].cycle_life.to_numpy()
        reference = table.loc[ids, "ridge"].to_numpy()
        for name in table.columns.drop("ridge"):
            pred = table.loc[ids, name].to_numpy()
            bounds = paired_bootstrap_delta_rmse(actual, reference, pred)
            test = paired_wilcoxon_abs_error(actual, reference, pred)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    delta_rmse=bounds["delta_rmse_b_minus_a"],
                    low=bounds["ci_low"],
                    high=bounds["ci_high"],
                    p=test["p_value"],
                )
            )
    for row, adjusted in zip(rows, holm_bonferroni([r["p"] for r in rows]), strict=True):
        row["holm_p"] = adjusted
    return rows


def ablations(train, tests):
    columns = get_feature_columns(train)
    groups = {
        "capacity": ("qd_", "soh_"),
        "resistance": ("ir_",),
        "charge": ("chargetime_",),
        "thermal": ("temp_",),
        "curve": ("dq_", "de_"),
        "derivatives": ("dqdv_", "dvdq_"),
    }
    rows = []
    for name, prefix in {"none": (), **groups}.items():
        kept = [c for c in columns if not c.startswith(prefix)]
        if prefix and len(kept) == len(columns):
            raise ValueError(f"Missing feature group: {name}")
        row = {"removed": name, "features": len(kept)}
        for split, test in tests.items():
            _, pred = fit_predict_tabular("ridge", train, test, kept)
            row[split] = regression_metrics(pred.y_true_cycles, pred.y_pred_cycles)["rmse"]
        rows.append(row)
    return rows


def support_study(train, domains, columns):
    """Use the same evaluation cells at each label budget within a repetition."""
    results = []
    for dataset, target in domains.items():
        if dataset.endswith("_test"):
            continue
        sizes = [int(len(target) * fraction) for fraction in (0, 0.1, 0.2)]
        if min(sizes[1:]) < 1 or len(target) - max(sizes) < 2:
            continue
        for seed in range(42, 47):
            ordered = target.sample(frac=1, random_state=seed)
            test = ordered.iloc[max(sizes) :]
            for n in sizes:
                fitting = pd.concat([train, ordered.iloc[:n]], ignore_index=True)
                _, pred = fit_predict_tabular("ridge", fitting, test, columns, seed=seed)
                metrics = regression_metrics(pred.y_true_cycles, pred.y_pred_cycles)
                results.append(
                    dict(
                        dataset=dataset,
                        seed=seed,
                        support=n,
                        test=len(test),
                        rmse=metrics["rmse"],
                        mae=metrics["mae"],
                    )
                )
    return results


def leave_one_domain_out(train, domains, columns):
    """Pool source domains and exclude every label from the target dataset."""
    pool = {
        "MATR": train,
        **{name: frame for name, frame in domains.items() if not name.endswith("_test")},
    }
    records = []
    for dataset, test in pool.items():
        if dataset == "MATR":
            continue
        source = pd.concat(
            [frame for key, frame in pool.items() if key != dataset], ignore_index=True
        )
        if set(source.cell_id) & set(test.cell_id):
            raise ValueError("Repeated transfer cell")
        _, est = fit_predict_tabular("ridge", source, test, columns)
        scores = regression_metrics(est.y_true_cycles, est.y_pred_cycles)
        records.append(
            dict(
                dataset=dataset,
                training_cells=len(source),
                test_cells=len(test),
                rmse=scores["rmse"],
                mae=scores["mae"],
                bias=scores["bias"],
            )
        )
    return records


def budget_summary(directory, batches, metadata):
    predictions = pd.read_csv(directory / "label_budget.csv")
    keys = ["cell_id", "seed", "model", "fraction"]
    expected = pd.MultiIndex.from_product(
        [
            batches["primary_test"] + batches["secondary_test"],
            range(42, 47),
            ["scratch", "ssl"],
            [0.1, 0.2],
        ],
        names=keys,
    )
    observed = pd.MultiIndex.from_frame(predictions[keys])
    if (
        not observed.is_unique
        or len(observed) != len(expected)
        or not observed.isin(expected).all()
    ):
        raise ValueError("Incomplete paired label-budget study")
    if not predictions.actual.eq(predictions.cell_id.map(metadata.cycle_life)).all():
        raise ValueError("Few-shot labels disagree with source data")
    if not predictions.labels.eq((predictions.fraction * len(batches["train"])).astype(int)).all():
        raise ValueError("Wrong support size")
    if not np.isfinite(predictions.eol).all() or (predictions.eol <= 0).any():
        raise ValueError("Invalid few-shot predictions")
    rows = []
    for split in ("primary_test", "secondary_test"):
        test = predictions[predictions.cell_id.isin(batches[split])]
        for (labels, model), part in test.groupby(["labels", "model"]):
            losses = [
                regression_metrics(group.actual.to_numpy(), group.eol.to_numpy())["rmse"]
                for _, group in part.groupby("seed")
            ]
            rows.append(
                dict(
                    split=split,
                    labels=labels,
                    model=model,
                    rmse_mean=float(np.mean(losses)),
                    rmse_sd=float(np.std(losses, ddof=1)),
                )
            )
    return rows


def serving_intervals(out, expected_cells, metadata, samples):
    """Score the exact portable serving outputs on every primary cell."""
    from src.api.main import ARTIFACTS_DIR, predict
    from src.api.schemas import PredictRequest

    if out.resolve() != ARTIFACTS_DIR.resolve():
        raise ValueError("Run the serving audit against the local deployment exports")
    rows = []
    for cutoff, group in samples.groupby("cutoff_k"):
        if sorted(group.cell_id) != sorted(expected_cells):
            raise ValueError(f"Expected every primary sample at {cutoff}")
        for nominal in (0.8, 0.9, 0.95):
            hits = []
            widths = []
            for sample in group.to_dict("records"):
                features = {
                    key: float(sample[key])
                    for key in get_feature_columns(group)
                    if pd.notna(sample[key])
                }
                response = predict(
                    PredictRequest(
                        cell_id=sample["cell_id"],
                        cutoff_k=int(cutoff),
                        features=features,
                        nominal_coverage=nominal,
                    )
                )
                actual = metadata.at[sample["cell_id"], "cycle_life"]
                hits.append(response.interval_low_cycles <= actual <= response.interval_high_cycles)
                widths.append(response.interval_high_cycles - response.interval_low_cycles)
            rows.append(
                dict(
                    cutoff=int(cutoff),
                    nominal=nominal,
                    n=len(group),
                    covered=sum(map(int, hits)),
                    coverage=float(np.mean(hits)),
                    mean_width=float(np.mean(widths)),
                )
            )
    return rows


def write_tables(out, results):
    for key, rows in results.items():
        payload = json.dumps({"results": rows}, allow_nan=False, indent=2)
        (out / f"{key}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
        frame = pd.DataFrame(rows)
        if key == "domain_intervals":
            frame = frame.rename(columns={"crps_log10": "CRPS", "worst_group": "min PICP"})
        if key == "trajectory_summary":
            frame["soh_rmse"] = frame.soh_rmse.map(lambda v: f"{v:.4f}")
        if key == "seed_metrics":
            frame = frame[["model", "split", "rmse_mean", "rmse_sd", "mae_mean", "mae_sd"]]
        if key == "support_study":
            frame = (
                frame.groupby(["dataset", "support", "test"])
                .rmse.agg(["mean", "std"])
                .reset_index()
            )
        if key == "paired_tests":
            for col in ["p", "holm_p"]:
                frame[col] = frame[col].map(lambda x: f"{x:.3g}")
        tex = df_to_latex_booktabs(
            frame.fillna("--"), key.replace("_", " ").capitalize(), f"tab:{key}"
        )
        dest = out / "paper/tables" / f"{key}.tex"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(tex, encoding="utf-8", newline="\n")


def audit_figures(out, results):
    """Plot measured coverage alongside sharpness and the paired low-label runs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluation.figures import apply_paper_style

    apply_paper_style()
    folder = out / "paper/figures"
    folder.mkdir(parents=True, exist_ok=True)
    domain = pd.DataFrame(results["domain_intervals"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, group in domain.groupby("method"):
        axes[0].plot(group.domain, group.coverage * 100, marker="o", label=method)
        axes[1].plot(group.domain, group.width, marker="o")
    axes[0].axhline(90, color="#52645f", ls="--", lw=1)
    axes[0].set(ylim=(-3, 104), ylabel="Empirical coverage (%)", title="90% target intervals")
    axes[1].set(yscale="log", ylabel="Mean width (cycles, log scale)", title="Interval width")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    fig.legend(loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(folder / "domain_coverage.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    if "label_summary" not in results:
        return
    data = pd.DataFrame(results["label_summary"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True, layout="constrained")
    for ax, (batch, frame) in zip(axes, data.groupby("split"), strict=True):
        for model, group in frame.groupby("model"):
            ax.errorbar(
                group.labels,
                group.rmse_mean,
                yerr=group.rmse_sd,
                marker="o",
                capsize=4,
                label=model,
            )
        ax.set(
            title=batch.replace("_", " ").capitalize(),
            xlabel="Labeled training cells",
            xticks=sorted(frame.labels.unique()),
        )
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Lifetime RMSE (cycles)")
    axes[1].legend()
    fig.savefig(folder / "limited_labels.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def run(root):
    root = Path(root)
    out = root / "artifacts"
    proc = root / "processed" if (root / "processed").is_dir() else root / "data/processed"
    split = json.loads((out / "splits.json").read_text())
    batches = split["severson"]
    cells = pd.read_parquet(proc / "features_matr_k100.parquet").set_index("cell_id", drop=False)
    neural = pd.read_csv(out / "neural_predictions.csv")
    validate_predictions(neural, split, cells)
    train = cells.loc[batches["train"]]
    domains = {k: cells.loc[batches[k]].sort_index() for k in ("primary_test", "secondary_test")}
    results = {
        "paired_tests": comparisons(out, cells, batches),
        "feature_groups": ablations(train, domains),
    }
    for path in sorted(proc.glob("transfer_*.parquet")):
        data = pd.read_parquet(path).sort_values("cell_id")
        name = path.stem.removeprefix("transfer_")
        if (
            set(data.dataset) != {name}
            or data.cell_id.duplicated().any()
            or set(data.cell_id) & set(cells.index)
            or (data.cycle_life <= 100).any()
        ):
            raise ValueError(f"Invalid transfer cache: {name}")
        domains[name] = data
    capacity = [
        c
        for c in get_feature_columns(train)
        if c.startswith(("qd_", "soh_"))
        and train[c].notna().any()
        and all(c in d for d in domains.values())
    ]
    if not capacity:
        raise ValueError("No shared capacity features")
    for dataset, frame in domains.items():
        if not frame[capacity].notna().any(axis=1).all():
            raise ValueError(f"Missing early capacity signals in {dataset}")
    results["domain_intervals"] = interval_study(train, domains, split["matr_cv"], capacity)
    results["seed_metrics"] = []
    for name in VARIANTS:
        for split_name in ("primary_test", "secondary_test"):
            subset = neural[
                (neural.model == name)
                & (neural.cutoff == 100)
                & neural.cell_id.isin(batches[split_name])
            ]
            scores = pd.DataFrame(
                [
                    regression_metrics(f.actual.to_numpy(), f.eol.to_numpy())
                    for _, f in subset.groupby("seed")
                ]
            )
            row = dict(model=name, split=split_name)
            for key in ["rmse", "mae", "mape_pct", "bias", "r2_linear", "r2_log10"]:
                row[key + "_mean"] = scores[key].mean()
                row[key + "_sd"] = scores[key].std()
            results["seed_metrics"].append(row)
    horizons = pd.read_parquet(proc / "serving_primary.parquet")
    if set(horizons.cutoff_k) != {10, 20, 30, 50, 75, 100}:
        raise ValueError("Missing serving cutoffs")
    results["serving_audit"] = serving_intervals(out, batches["primary_test"], cells, horizons)
    results["lodo"] = leave_one_domain_out(train, domains, capacity)
    if (out / "label_budget.csv").exists():
        results["label_summary"] = budget_summary(out, batches, cells)
    results["support_study"] = support_study(train, domains, capacity)
    traj_path = out / "trajectory_audit.json"
    if traj_path.exists():
        trajectories = pd.DataFrame(json.loads(traj_path.read_text())["results"])
        if trajectories.duplicated(["model", "split", "seed"]).any():
            raise ValueError("Repeated trajectory checkpoint")
        for row in trajectories.itertuples():
            if row.n != len(batches[row.split]) or row.transitions != 63 * row.n:
                raise ValueError("Incorrect trajectory counts")
        summary = (
            trajectories.groupby(["model", "split"])
            .agg(
                seeds=("seed", "nunique"),
                soh_rmse=("soh_rmse", "mean"),
                knee_mae=("knee_mae", "mean"),
                increases=("increases", "sum"),
                transitions=("transitions", "sum"),
            )
            .reset_index()
        )
        if not summary.seeds.eq(5).all() or len(summary) != 8:
            raise ValueError("Incomplete trajectory scores")
        results["trajectory_summary"] = summary.to_dict("records")
    write_tables(out, results)
    audit_figures(out, results)
    audit(train, domains["primary_test"], split["matr_cv"], "ridge", 42, out)
    summarize(out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path.cwd())
