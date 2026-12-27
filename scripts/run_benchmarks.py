"""End-to-end Tier 0, Tier 1, Tier 3 (Conformal + Stats + Paper Exports) CPU runner.

Reads canonical `cells.parquet`, `cycles.parquet`, and `early_curves.npz` from processed_dir,
runs leakage-free Severson (41/43/40) and 5-fold StratifiedGroupKFold evaluations, performs
paired bootstrap CIs & Wilcoxon tests, fits CV+ / Normalized conformal intervals, exports
serving_bundle.joblib for FastAPI, and generates LaTeX tables & vector PDF/PNG figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data.splits import build_severson_splits, build_stratified_group_kfold, save_splits
from src.evaluation.figures import (
    plot_horizon_sweep,
    plot_parity_with_intervals,
    plot_reliability_diagram,
)
from src.evaluation.latex_tables import df_to_latex_booktabs
from src.evaluation.stats import (
    holm_bonferroni,
    paired_bootstrap_delta_rmse,
    paired_wilcoxon_abs_error,
    regression_metrics,
)
from src.features.early_cycle import build_feature_table
from src.models.baselines import TIER0_VARIANTS, fit_predict_tier0
from src.models.tabular import (
    fit_predict_tabular,
    run_cv_oof,
)
from src.uq.conformal import (
    normalized_conformal_intervals,
    split_conformal_intervals,
)
from src.uq.metrics import evaluate_intervals


def _load_curves_map(
    npz_path: Path, cell_ids: list[str], key_prefix: str = "q_d_"
) -> dict[str, np.ndarray]:
    if not npz_path.exists():
        return {}
    data = np.load(npz_path, allow_pickle=False)
    out: dict[str, np.ndarray] = {}
    for cid in cell_ids:
        k = f"{key_prefix}{cid}"
        if k in data:
            out[cid] = data[k]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CycleSight Tier 0/1/3 CPU benchmarks.")
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--skip-horizons", action="store_true")
    parser.add_argument(
        "--published-split",
        action="store_true",
        help="Use alternating indices within the first 84 curated cells",
    )
    args = parser.parse_args()

    cfg = load_config()
    proc_dir = (
        Path(args.processed_dir)
        if args.processed_dir
        else resolve_path(cfg["paths"]["data_processed"])
    )
    art_dir = (
        Path(args.artifacts_dir) if args.artifacts_dir else resolve_path(cfg["paths"]["artifacts"])
    )
    if args.published_split:
        art_dir = art_dir / "published_split"
    fig_dir = art_dir / "paper" / "figures"
    tab_dir = art_dir / "paper" / "tables"
    model_dir = art_dir / "models"
    for d in (art_dir, fig_dir, tab_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    cells_df = pd.read_parquet(proc_dir / "cells.parquet")
    cycles_df = pd.read_parquet(proc_dir / "cycles.parquet")
    curves_map = _load_curves_map(proc_dir / "early_curves.npz", cells_df["cell_id"].tolist())

    v_cfg = cfg["task"]["voltage_grid"]["lfp"]
    v_grid = np.linspace(v_cfg["v_min"], v_cfg["v_max"], v_cfg["n_points"], dtype=np.float64)
    cutoff_k = int(cfg["task"]["primary_cutoff_k"])
    baseline_c0 = int(cfg["task"]["baseline_cycle"])
    seed = int(cfg["project"]["seed"])

    matr_cells = cells_df.loc[cells_df["dataset"] == "MATR"].copy()
    feat_k100 = build_feature_table(
        matr_cells, cycles_df, curves_map, v_grid, cutoff_k=cutoff_k, baseline_c0=baseline_c0
    )
    feat_k100.to_parquet(proc_dir / f"features_matr_k{cutoff_k}.parquet", index=False)

    if args.published_split:
        from src.data.splits import published_split

        sev_splits = published_split(matr_cells)
    else:
        sev_splits = build_severson_splits(matr_cells)
    cv_folds = build_stratified_group_kfold(
        matr_cells.loc[matr_cells["cell_id"].isin(sev_splits["train"])],
        n_splits=int(cfg["cv"]["n_splits"]),
        n_bins=int(cfg["cv"]["stratify_bins"]),
        seed=seed,
        dataset_filter="MATR",
    )
    save_splits({"severson": sev_splits, "matr_cv": cv_folds}, art_dir / "splits.json")

    idx_df = feat_k100.set_index("cell_id", drop=False)
    tr_df = idx_df.loc[[c for c in sev_splits["train"] if c in idx_df.index]]
    pr_df = idx_df.loc[[c for c in sev_splits["primary_test"] if c in idx_df.index]]
    sc_df = idx_df.loc[[c for c in sev_splits["secondary_test"] if c in idx_df.index]]

    rows: list[dict[str, Any]] = []
    primary_preds: dict[str, np.ndarray] = {}
    secondary_preds: dict[str, np.ndarray] = {}
    oof_bundles: dict[str, Any] = {}

    # --- Tier 0: Severson (2019) reproductions ---
    for variant in TIER0_VARIANTS:
        _, pr_b = fit_predict_tier0(tr_df, pr_df, variant=variant, seed=seed)
        _, sc_b = fit_predict_tier0(tr_df, sc_df, variant=variant, seed=seed)
        pm = regression_metrics(pr_b.y_true_cycles, pr_b.y_pred_cycles)
        sm = regression_metrics(sc_b.y_true_cycles, sc_b.y_pred_cycles)
        primary_preds[variant] = pr_b.y_pred_cycles
        secondary_preds[variant] = sc_b.y_pred_cycles
        rows.append(
            {
                "model": variant,
                "tier": "Tier 0",
                "primary_rmse": pm["rmse"],
                "primary_mape_pct": pm["mape_pct"],
                "primary_r2_log10": pm["r2_log10"],
                "secondary_rmse": sm["rmse"],
                "secondary_mape_pct": sm["mape_pct"],
                "cv_oof_rmse": float("nan"),
            }
        )

    # --- Tier 1: Rich electrochemical features + ML/GPR ---
    tier1_models = ["ridge", "elasticnet", "svr", "gpr", "lightgbm", "xgboost", "catboost"]
    for m_name in tier1_models:
        _, pr_b = fit_predict_tabular(m_name, tr_df, pr_df, seed=seed)
        _, sc_b = fit_predict_tabular(m_name, tr_df, sc_df, seed=seed)
        oof_b, _ = run_cv_oof(m_name, tr_df.reset_index(drop=True), cv_folds, seed=seed)
        pm = regression_metrics(pr_b.y_true_cycles, pr_b.y_pred_cycles)
        sm = regression_metrics(sc_b.y_true_cycles, sc_b.y_pred_cycles)
        om = regression_metrics(oof_b.y_true_cycles, oof_b.y_pred_cycles)
        primary_preds[m_name] = pr_b.y_pred_cycles
        secondary_preds[m_name] = sc_b.y_pred_cycles
        oof_bundles[m_name] = oof_b
        rows.append(
            {
                "model": m_name,
                "tier": "Tier 1",
                "primary_rmse": pm["rmse"],
                "primary_mape_pct": pm["mape_pct"],
                "primary_r2_log10": pm["r2_log10"],
                "secondary_rmse": sm["rmse"],
                "secondary_mape_pct": sm["mape_pct"],
                "cv_oof_rmse": om["rmse"],
            }
        )

    bench_df = (
        pd.DataFrame(rows).sort_values("cv_oof_rmse", na_position="last").reset_index(drop=True)
    )

    # Statistical tests vs Severson Full baseline
    ref_name = "severson_full"
    y_pr = pr_df["cycle_life"].to_numpy(dtype=np.float64)
    stat_records = []
    raw_ps = []
    for name in tier1_models:
        boot = paired_bootstrap_delta_rmse(
            y_pr,
            primary_preds[ref_name],
            primary_preds[name],
            n_resamples=int(cfg["stats"]["bootstrap_resamples"]),
            confidence=float(cfg["stats"]["confidence_level"]),
            seed=seed,
        )
        wil = paired_wilcoxon_abs_error(y_pr, primary_preds[ref_name], primary_preds[name])
        raw_ps.append(wil["p_value"])
        stat_records.append(
            {"model": name, "reference": ref_name, **boot, "wilcoxon_p": wil["p_value"]}
        )
    adj_ps = holm_bonferroni(raw_ps)
    for rec, ap in zip(stat_records, adj_ps, strict=True):
        rec["wilcoxon_p_holm"] = ap

    # Conformal UQ evaluation on best CV Tier 1 model & GPR
    best_model = str(bench_df.loc[bench_df["tier"] == "Tier 1", "model"].iloc[0])
    best_oof = oof_bundles[best_model]
    gpr_oof = oof_bundles["gpr"]

    nom_levels = [1.0 - a for a in cfg["uq"]["alphas"]]
    rel_methods: dict[str, list[float]] = {"Split CP (best Tier 1)": [], "Normalized CP (GPR)": []}
    uq_summary: list[dict[str, Any]] = []
    q_by_alpha: dict[str, float] = {}

    for alpha in cfg["uq"]["alphas"]:
        scores = np.abs(best_oof.y_true_log10 - best_oof.y_pred_log10)
        rank = min(len(scores), max(1, int(np.ceil((len(scores) + 1) * (1.0 - alpha)))))
        q_by_alpha[f"{alpha:.2f}"] = float(np.sort(scores)[rank - 1])

        # Honest check on primary test set calibrated from Batch 1 CV OOF
        _, pr_best = fit_predict_tabular(best_model, tr_df, pr_df, seed=seed)
        iv_sp = split_conformal_intervals(
            best_oof.y_true_log10, best_oof.y_pred_log10, pr_best.y_pred_log10, alpha=alpha
        ).to_cycle_space()
        m_sp = evaluate_intervals(pr_best.y_true_cycles, iv_sp)
        rel_methods["Split CP (best Tier 1)"].append(m_sp["picp"])
        uq_summary.append(
            {"method": "split_conformal", "model": best_model, "alpha": alpha, **m_sp}
        )

        _, pr_gpr = fit_predict_tabular("gpr", tr_df, pr_df, seed=seed)
        iv_gpr = normalized_conformal_intervals(
            gpr_oof.y_true_log10,
            gpr_oof.y_pred_log10,
            gpr_oof.y_std_log10,
            pr_gpr.y_pred_log10,
            pr_gpr.y_std_log10,
            alpha=alpha,
        ).to_cycle_space()
        m_gpr = evaluate_intervals(pr_gpr.y_true_cycles, iv_gpr)
        rel_methods["Normalized CP (GPR)"].append(m_gpr["picp"])
        uq_summary.append(
            {"method": "normalized_conformal", "model": "gpr", "alpha": alpha, **m_gpr}
        )

        if abs(alpha - float(cfg["uq"]["primary_alpha"])) < 1e-6:
            plot_parity_with_intervals(
                pr_best.y_true_cycles,
                pr_best.y_pred_cycles,
                iv_sp.lower,
                iv_sp.upper,
                f"MATR Primary Test — {best_model} (90% Split CP)",
                fig_dir / "parity_primary_best_tier1",
            )

    plot_reliability_diagram(
        nom_levels,
        rel_methods,
        "Calibration Reliability (MATR Primary Test)",
        fig_dir / "reliability_matr",
    )

    # Horizon sweep K in [10, 20, 30, 50, 75, 100]
    horizon_results: dict[str, list[float]] = {}
    samples = []

    def export_cutoff(train, test, k):
        pipeline, predictions = fit_predict_tabular(best_model, train, test, seed=seed)
        columns = list(pipeline.feature_names_in_)
        oof, _ = run_cv_oof(best_model, train.reset_index(drop=True), cv_folds, seed=seed)
        errors = np.sort(np.abs(oof.y_true_log10 - oof.y_pred_log10))
        quantiles = {}
        for alpha in cfg["uq"]["alphas"]:
            rank = min(len(errors), int(np.ceil((len(errors) + 1) * (1 - alpha))))
            quantiles[f"{alpha:.2f}"] = float(errors[rank - 1])
        bundle = dict(
            model_name=best_model,
            pipeline=pipeline,
            feature_cols=columns,
            conformal_q_log10=quantiles,
            cutoff_k=k,
        )
        filename = "serving_bundle.joblib" if k == cutoff_k else f"serving_k{k}.joblib"
        joblib.dump(bundle, model_dir / filename)
        portable_path = (model_dir / filename).with_suffix(".json")
        if best_model == "ridge":
            imputer, scaler, estimator = (step for _, step in pipeline.steps)
            portable = {key: value for key, value in bundle.items() if key != "pipeline"}
            portable.update(
                median=imputer.statistics_.tolist(),
                mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),
                coef=estimator.coef_.tolist(),
                intercept=float(estimator.intercept_),
            )
            portable_path.write_text(json.dumps(portable, allow_nan=False))
        else:
            portable_path.unlink(missing_ok=True)
        for cid, row in test[columns].iterrows():
            features = {name: float(value) for name, value in row.items() if np.isfinite(value)}
            samples.append({"cell_id": str(cid), "cutoff_k": k, "features": features})
        return predictions

    if not args.skip_horizons:
        horizons = [int(h) for h in cfg["task"]["horizons_k"]]
        sweep_models = ["elasticnet", "lightgbm", "gpr"]
        horizon_results = {m: [] for m in sweep_models}
        primary_frames = []
        for k_val in horizons:
            fk = build_feature_table(
                matr_cells,
                cycles_df,
                curves_map,
                v_grid,
                cutoff_k=k_val,
                baseline_c0=min(10, k_val // 2),
            )
            fidx = fk.set_index("cell_id", drop=False)
            trk = fidx.loc[[c for c in sev_splits["train"] if c in fidx.index]]
            prk = fidx.loc[[c for c in sev_splits["primary_test"] if c in fidx.index]]
            if not args.published_split:
                primary_frames.append(prk)
            if k_val != cutoff_k:
                export_cutoff(trk, prk, k_val)
            for m in sweep_models:
                _, bk = fit_predict_tabular(m, trk, prk, seed=seed)
                horizon_results[m].append(
                    regression_metrics(bk.y_true_cycles, bk.y_pred_cycles)["rmse"]
                )
        if primary_frames:
            pd.concat(primary_frames, ignore_index=True).to_parquet(
                proc_dir / "serving_primary.parquet", index=False
            )
        plot_horizon_sweep(
            horizons,
            horizon_results,
            "Early-Cycle Error vs Observation Horizon K",
            fig_dir / "horizon_sweep",
        )

    primary = export_cutoff(tr_df, pr_df, cutoff_k)
    errors = pd.DataFrame(
        {
            "cell_id": primary.cell_ids,
            "actual": primary.y_true_cycles,
            "predicted": primary.y_pred_cycles,
        }
    )
    errors["residual"] = errors.predicted - errors.actual
    errors["absolute_error"] = errors.residual.abs()
    errors.nlargest(10, "absolute_error").to_csv(art_dir / "worst_cells.csv", index=False)
    ablations = []
    for thermal in [True, False]:
        _, pred = fit_predict_tabular(
            best_model, tr_df, pr_df, include_temperature=thermal, seed=seed
        )
        ablations.append(
            {
                "temperature": thermal,
                "rmse": float(np.sqrt(np.mean((pred.y_true_cycles - pred.y_pred_cycles) ** 2))),
            }
        )
    (art_dir / "ablations.json").write_text(json.dumps({"results": ablations}), encoding="utf-8")
    (art_dir / "sample_cells.json").write_text(
        json.dumps({"samples": samples}, allow_nan=False), encoding="utf-8"
    )

    # Save structured JSON & LaTeX table exports
    payload = {
        "split_protocol": "alternating" if args.published_split else "batch_holdout",
        "best_tier1_model": best_model,
        "results": json.loads(bench_df.to_json(orient="records")),
        "statistical_tests": stat_records,
        "uq_summary": uq_summary,
        "horizon_sweep": horizon_results,
    }
    (art_dir / "benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    df_to_latex_booktabs(
        bench_df[
            ["model", "tier", "primary_rmse", "primary_mape_pct", "secondary_rmse", "cv_oof_rmse"]
        ],
        "Early-cycle life prediction benchmarks on MIT-Stanford MATR (K = 100).",
        "tab:matr-benchmarks",
        bold_min_cols=("primary_rmse", "primary_mape_pct", "secondary_rmse", "cv_oof_rmse"),
        output_path=tab_dir / "matr_benchmarks.tex",
    )
    print(f"Benchmarks complete. Best Tier 1 model: {best_model}")
    print(bench_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
