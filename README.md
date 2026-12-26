# Drona — Battery Early-Cycle Degradation & RUL Predictor

Publication-grade, physics-informed, uncertainty-aware early-cycle battery lifetime prediction across multi-lab, multi-chemistry benchmarks (`MATR`, `CLO`, `HUST`, and `CRUSH`: `CALCE`, `RWTH`, `SNL`, `HNEI`, `UL_PUR`).

## Highlights
- **Zero-leakage evaluation:** Exact Severson (2019) 41/43/40 batch split, 5-fold `StratifiedGroupKFold` by `cell_id`, unseen charging-policy (`CLO`), cross-protocol (`HUST`), and cross-chemistry (`CRUSH`) transfer suites.
- **Multi-tier modeling ladder:**
  - *Tier 0:* Exact Severson ElasticNet reproductions (`Variance`, `Discharge`, `Full`).
  - *Tier 1:* Physics-informed electrochemical features (`ΔQ(V)`, `dQ/dV`, `dV/dQ`, DCIR, CC/CV, thermal) + Ridge/ElasticNet/SVR/GPR/LightGBM/XGBoost/CatBoost.
  - *Tier 2:* 1D/2D ResNet-CNN & **Physics-Informed Hybrid Transformer (`EarlyCycleNet`)** trained on Google Colab GPU with monotonic SOH trajectory & knee-point heads, plus unlabeled SSL masked-cycle pretraining.
  - *Tier 3:* OOF ensemble + finite-sample **CV+ / Normalized Conformal Prediction** & **Adaptive Conformal Inference (ACI)**.
- **Academic rigor:** Paired bootstrap 95% CIs, Wilcoxon signed-rank tests, 6-axis ablations, auto-generated LaTeX tables & vector PDF/SVG figures.
- **Interactive demo:** FastAPI inference service + Next.js dashboard (cycle cutoff slider, SOH conformal fan chart, knee marker, SHAP & voltage-region saliency).

> **Compute policy:** Heavy neural training and SSL pretraining run exclusively on **Google Colab GPU** with checkpoints and canonical processed datasets persisted on **Google Drive**. Raw datasets are never committed to Git.

## Quick Start

```bash
uv python install 3.11
uv sync --extra dev
uv run pytest -m "not slow and not network"
uv run ruff check src tests scripts
```

## Status

The five-seed Colab run finished all 150 folds and variants. The [study report](artifacts/report.md)
compares performance on both held-out batches and documents the transfer and coverage audits.
The demo serves Ridge for lifetime estimates. Its intervals undercovered on the primary batch.
The [run handoff](RESUME.md) describes the saved Drive state and how to reproduce the analysis.
