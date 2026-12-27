# Drona — Project Handoff Context

> **Current handoff** · [Repository](https://github.com/16jayendrasingh-star/drona-battery-rul) · [Demo and verification commands](README.md) · [Colab recovery](RESUME.md) · [Study results](docs/report.md)
>
> The main training run and follow-up audits are complete. Use the checked-in Ridge exports for the CPU demo. Keep GPU work on Colab. The original phase checklist below predates the completed run.
>
> **Demo check** · Select MATR_batch2_c001 and move the slider to 100 cycles. The exported Ridge model estimates 7.8 total cycles. The predictor flags the contradiction and hides the illustrative trajectory. See the [error analysis](docs/report.md#error-analysis) for the other large residuals.
>
> **Open data** · RWTH and the additional Battery Archive evaluations require source files. See the [data guide](docs/dataset_guide.md) for the expected layout.

---

## 1. Project Overview & Confirmed Decisions

- **Title:** Battery Early-Cycle Degradation & RUL Predictor (`Drona`)
- **Workspace:** `c:\Users\Jayendra\OneDrive\Desktop\Drona`
- **Target Audience / Positioning:** **Academic / publication-grade flagship** designed to impress professors — exact published benchmark reproductions, paired statistical significance tests, 6-axis ablations, cross-protocol & cross-chemistry transfer, conformal uncertainty quantification, auto-generated LaTeX tables & vector PDF/PNG figures, technical report, model card, presentation outline, and live interactive demo.
- **GitHub Repo:** **Private** — `https://github.com/16jayendrasingh-star/drona-battery-rul` (remote `origin` configured locally; **first commit/push NOT done yet**).
- **Dataset Scope ("no compromise on quality"):**
  - **Primary Benchmark:** `MATR1` + `MATR2` (Severson et al., *Nature Energy* 2019 — 124 A123 APR18650M1A LFP/graphite cells, 1.1 Ah, ~8.3 GB MATLAB v7.3 HDF5; exact 41 train / 43 primary test / 40 secondary test split).
  - **Policy Shift:** `CLO` (Attia et al., *Nature* 2020 — `MATR_batch_20190124.mat`, closed-loop optimized fast-charging LFP).
  - **Protocol Shift:** `HUST` (Ma et al., *Energy Environ. Sci.* 2022 — 77 LFP cells, diverse multi-stage discharge protocols, DOI `10.17632/nsc7hnsg4s.2`).
  - **Cross-Chemistry `CRUSH` (Microsoft `BatteryML`-aligned):** `CALCE` (13 LCO CS2/CX2 cells, direct URL), `RWTH` (NMC archive, direct URL), plus manual browser downloads from `batteryarchive.org` for `SNL` (LFP/NMC/NCA), `HNEI` (NMC+LCO), `UL_PUR` (NCA).
- **Strict Hardware / Compute Policy:**
  - **NEVER use the local GPU** anywhere in this project.
  - Local machine is **strictly CPU-only** (`configs/experiment.yaml` sets `use_local_gpu: false`; PyTorch/CUDA are NOT installed locally).
  - All heavy downloads, MATLAB v7.3 streaming ETL, 5-seed deep neural training (`ResNet-CNN`, `EarlyCycleNet` Hybrid Transformer), and unlabeled SSL pretraining run exclusively on **Google Colab GPU** with persistence on **Google Drive**.
- **Chosen Tech Stack:**
  - **Core ML (local CPU):** Python 3.11.15 managed via `uv` (`.venv`), NumPy 2.4.6, SciPy 1.17.1, Pandas 3.1.2, PyArrow 27.0.0, `h5py` 3.16.0, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.2.0, CatBoost 1.2.10, SHAP 0.51.0, Matplotlib 3.11.2, Plotly 7.3.0, Ruff 0.17.8, Pytest 9.2.0.
  - **Deep Learning (Colab GPU only):** PyTorch (`src/models/cnn.py`, `hybrid_transformer.py`, `ssl.py`, `losses.py`).
  - **Serving API:** FastAPI 0.168.5 + Pydantic v2 + Uvicorn (`src/api/`).
  - **Frontend Live Demo (planned, not scaffolded yet):** Next.js (TypeScript) + Tailwind CSS + interactive charts (`web/`).

---

## 2. Installed Tools, MCP Servers & Plugins (Previous Machine Setup)

- **Global MCP config:** `C:\Users\Jayendra\.gemini\config\mcp_config.json`
  - `colab-mcp` v1.0.1 (`C:\Users\Jayendra\.local\bin\colab-mcp.exe`)
  - `headroom` (`headroom-ai[mcp]` v0.46.0: `C:\Users\Jayendra\.local\bin\headroom.exe mcp serve`)
- **Installed Antigravity plugins:** `github`, `context7`, `gdrive`, `chrome-devtools-plugin`, `firebase`, `google-antigravity-sdk`, `modern-web-guidance-plugin`, built-in `swarm`.
- **Suggested (not yet installed):** `scientific-literature` (`antigravity-plugins-official/plugin/scientific-literature`) for verified literature synthesis & citation checking during the report phase.
- **Note when switching accounts:** Reconnect Google Drive (`gdrive`), GitHub (`gh`), and Colab OAuth (`colab-mcp`) on the new account if needed. Also verify whether the new Google account has access to the Drive folder below (or share it from `[redacted]`, which had 40.4 GB / 400.0 GB used).

---

## 3. Cloud Resources (Google Drive & GitHub)

- **Private GitHub Repo:** `https://github.com/16jayendrasingh-star/drona-battery-rul` (empty on remote until first commit & push)
- **Google Drive Root:** `Drona-Battery-RUL` — ID `[redacted]`
  - URL: `https://drive.google.com/drive/folders/[redacted]`
  - `raw`: `[redacted]`
  - `processed`: `[redacted]`
  - `checkpoints`: `[redacted]`
  - `notebooks`: `[redacted]`
  - `artifacts`: `[redacted]`
- **Uploaded Colab Notebooks (on Drive `notebooks/`):**
  - `01_colab_data_etl.ipynb` — ID `1Goq-ObkZTRxa7FJ9W3i7m-Oluyu3xSrl` — `https://colab.research.google.com/drive/1Goq-ObkZTRxa7FJ9W3i7m-Oluyu3xSrl`
  - `02_colab_gpu_training.ipynb` — ID `1KAj39WufR6M_X8HPykPPKRmnPWHZXPWH` — `https://colab.research.google.com/drive/1KAj39WufR6M_X8HPykPPKRmnPWHZXPWH`
- *(Mirror stored in `configs/drive_manifest.json`.)*

---

## 4. Repository Inventory (Built & Verified)

| Area | Files | What's Implemented |
| :--- | :--- | :--- |
| Config & CI | `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`, `configs/experiment.yaml`, `configs/drive_manifest.json`, `README.md`, `src/config.py` | `uv` Python 3.11 CPU-only env, strict `.gitignore` (excludes raw data, checkpoints, `.env`, `web/node_modules`), GitHub Actions lint + format + pytest CI, master YAML experiment config. |
| Data Layer | `src/data/canonical.py`, `mat_v73_loader.py`, `hust_loader.py`, `batteryml_adapter.py`, `splits.py` | `CanonicalCell` schema, Parquet/NPZ persistence, streaming `h5py` loader for MATLAB v7.3 (`MATR`/`CLO`), HUST `.zip`/`.pkl` loader, Battery Archive CSV adapter (`SNL`/`HNEI`/`UL_PUR`), chemistry-aware & normalized voltage grids, `compute_eol_cycle`, exact Severson 41/43/40 splits, 5-fold `StratifiedGroupKFold`, LODO splits, `assert_no_cell_leakage`. |
| Features | `src/features/knee.py`, `early_cycle.py` | Bacon–Watts segmented hinge knee detector (+ Kneedle fallback), Savitzky–Golay smoothing, Tier 0 Severson feature sets (`variance`, `discharge`, `full`), Tier 1 features (`ΔQ(V)`, `ΔE(V)`, `dQ/dV` peak shift/height/area, `dV/dQ`, DCIR trends, CC/CV proxies, capacity fade slope/curvature, thermal toggle `include_temperature`). |
| Models | `src/models/baselines.py`, `tabular.py`, `losses.py`, `cnn.py`, `hybrid_transformer.py`, `ssl.py` | Tier 0 ElasticNetCV reproductions; Tier 1 Ridge/ElasticNet/SVR/Matérn+WhiteNoise GPR/LightGBM/XGBoost/CatBoost (`device='cpu'`); Tier 2 Colab-GPU-only `EarlyCycleResNetCNN`, `EarlyCycleNet` (Hybrid Transformer with late physics fusion, chemistry/cutoff embeddings, hard-monotonic SOH trajectory head, knee head), `MaskedCyclePretrainer` (unlabeled SSL), `PhysicsInformedBatteryLoss`. |
| UQ & Stats | `src/uq/conformal.py`, `metrics.py`, `src/evaluation/stats.py`, `latex_tables.py`, `figures.py` | Split CP, Normalized CP, CV+ / Jackknife+, Adaptive Conformal Inference (ACI); PICP, MPIW, Winkler score, Gaussian CRPS, worst-group coverage; RMSE/MAE/MAPE/R² (linear & log10), paired bootstrap 95% CIs (10,000 resamples), Wilcoxon signed-rank, Holm–Bonferroni; `booktabs` LaTeX table generator; Okabe–Ito vector PDF + 300-DPI PNG plotting (`parity`, `reliability`, `horizon_sweep`). |
| API | `src/api/schemas.py`, `main.py` | FastAPI service with `/health`, `/benchmarks`, `/ablations`, `/model-card`, `/cells/samples`, `/predict` (returns EOL, RUL, conformal interval, monotonic SOH fan, linear proxy contributions). |
| Scripts & Notebooks | `scripts/download_open_data.py`, `validate_manual_data.py`, `run_benchmarks.py`, `build_colab_notebooks.py`, `notebooks/01_colab_data_etl.ipynb`, `notebooks/02_colab_gpu_training.ipynb` | Direct streaming downloader using official MIT-licensed `microsoft/BatteryML` URLs for `MATR` (3 batches + `20190124` CLO), `HUST`, `CALCE` (13 CS2/CX2 zips), and `RWTH` (`Rawdata.zip`); raw layout validator; end-to-end Tier 0/1/3 benchmark + figure + LaTeX runner; notebook generator. |
| Docs | `docs/dataset_guide.md` | Raw dataset layout, Google Drive paths, and manual Battery Archive download notes. |
| Tests | `tests/test_smoke.py`, `test_splits_and_leakage.py`, `test_features_and_knee.py`, `test_models_cpu.py` | Config/CPU-policy checks, Severson/CV/LODO zero-leakage checks, duplicate rejection, EOL spike immunity, curve resampling, Bacon–Watts knee recovery, feature + thermal ablation, conformal coverage/ACI simulation, bootstrap/Wilcoxon/Holm/LaTeX checks, FastAPI endpoints, all Tier 0 + Tier 1 CPU model fit/predict checks. |

### Latest Verified Check Output
- `uv run ruff check src tests scripts` → **All checks passed!**
- `uv run ruff format --check src tests scripts` → **36/36 files formatted**
- `uv run pytest -m "not slow and not network" -v` → **17 passed, 1 Starlette `httpx2` deprecation warning in 6.00s**

---

## 5. Known Gotchas & Fixes Already Applied

1. **`scikit-learn 1.9.1` removed `ElasticNetCV(n_alphas=...)`:** Fixed in both `src/models/baselines.py` and `src/models/tabular.py` by passing explicit `alphas=np.logspace(-5, 1, ...)`, which works across both old Colab sklearn and sklearn 1.9+.
2. **MATLAB v7.3 `.mat` files are HDF5:** `scipy.io.loadmat` fails on them; `mat_v73_loader.py` streams cell-by-cell with `h5py`.
3. **Google Drive API per-minute rate limit:** Rapid back-to-back uploads hit a transient 403 `RATE_LIMIT_EXCEEDED`; retrying cleanly succeeded for `02_colab_gpu_training.ipynb`.
4. **`colab-mcp` bridge timed out (`false`):** `open_colab_browser_connection` returned `false` (no active Colab browser session bridged yet). Either reconnect inside Chrome when using the next account, or open the uploaded Colab notebooks directly via their Drive links above.
5. **Local Python 3.14 vs Project Python 3.11:** System Python is 3.14, so `uv python install 3.11` was run and `.venv` is pinned to Python 3.11.15 (matching Colab and avoiding wheel issues).

---

## 6. Original phase checklist (historical)

- **Phase 0 (Foundation & Repo):** Nearly done — **only pending step** is setting `git config user.name` & `user.email`, committing all files, and pushing to `main` on the private repo `16jayendrasingh-star/drona-battery-rul`.
- **Phase 1 (Data Lake & ETL):** Run `01_colab_data_etl.ipynb` in Colab (add GitHub token as Colab Secret `GH_TOKEN` so it can clone the private repo). It downloads `MATR` (+ `20190124` CLO), `HUST`, `CALCE`, `RWTH` straight to Drive `raw/` and builds `processed/cells.parquet`, `cycles.parquet`, `early_curves.npz`, plus `artifacts/benchmarks.json` & LaTeX table. **Still TODO:** add dedicated raw archive parsers for `CALCE` (`.zip` Excel/CSV) and `RWTH` (`Rawdata.zip`) in `src/data/` (currently `SNL`/`HNEI`/`UL_PUR` Battery Archive CSVs are parsed; `CALCE`/`RWTH` download automatically but need raw-zip parsing wired in!). Optional: manually upload `SNL`/`HNEI`/`UL_PUR` CSVs from `https://www.batteryarchive.org/` into Drive `raw/`.
- **Phase 2 (Tier 0 Reproduction & Tier 1):** Ready to execute via `scripts/run_benchmarks.py` once `processed/` exists on Drive. Verify Severson Full Primary RMSE lands near **~118 cycles (~100 ex. outlier), ~9.1% mean % error; Secondary ~214 cycles**. Add SHAP attribution export (`src/evaluation/explain.py`) and feature-group / temperature ablation runner (`src/evaluation/ablations.py`).
- **Phase 3 (Tier 2 Deep Models & SSL on Colab GPU):** Complete the full 5-seed training/resume loop inside `02_colab_gpu_training.ipynb` (or a dedicated `src/models/trainer.py`): `EarlyCycleResNetCNN`, `EarlyCycleNet` (multi-cutoff $K \in [10, 100]$, monotonic SOH + knee), `MaskedCyclePretrainer` SSL pretraining → fine-tuning (incl. 10%/20% few-shot), physics-loss & late-fusion ablations, attention saliency extraction. Check 0% monotonicity violation.
- **Phase 4 (Tier 3 Ensembling, Conformal UQ & Transfer):** Implement OOF stacked/blended ensemble combining Tier 1 + Tier 2; compare GPR vs CV+ vs Normalized CP vs ACI across `MATR` (in-domain), `CLO` (policy shift), `HUST` (discharge-protocol shift, zero-shot & few-shot), and `CRUSH` LODO cross-chemistry. Target 90% nominal coverage within **87–93%** in-domain; document shift coverage honestly.
- **Phase 5 (Live Demo UI):** Scaffold `web/` (Next.js + TypeScript + Tailwind + interactive charts) connected to `src/api/main.py` — 4 views: Live Predictor & Cutoff Slider ($K=10\to 100$ animating shrinking conformal bands + SOH fan chart + knee marker), Explainability & Electrochemistry Lab (`ΔQ(V)`, `dQ/dV`, SHAP, attention heatmap), Benchmark & Significance Explorer, Uncertainty & Shift Audit. Export `sample_cells.json` and real `serving_bundle.joblib`.
- **Phase 6 (Academic Paper Pack & Final Verification):** Complete auto-generated LaTeX tables (`artifacts/paper/tables/*.tex`), vector figures (`artifacts/paper/figures/*.pdf`), `docs/report.md`, `docs/model_card.md`, `docs/presentation_outline.md`, error-taxonomy analysis of worst 10 cells, and confirm GitHub Actions CI is green.

---

## 7. Scientific Targets & Evaluation Guardrails

- **Splits (strictly by `cell_id`, zero leakage):** Severson 41/43/40 batch split; 5-fold `StratifiedGroupKFold`; `MATR → CLO` unseen policy; `MATR → HUST` zero-shot & few-shot; `CRUSH` LODO.
- **Metrics:** `RMSE`, `MAE`, `MAPE`, `Bias`, `R²` (linear & $\log_{10}$), SOH curve `RMSE`, knee `MAE`, monotonicity violation rate (0%), `PICP`, `MPIW`, Winkler score, `CRPS`, worst-group coverage.
- **Stats:** 10,000-resample paired bootstrap 95% CIs, Wilcoxon signed-rank tests, Holm–Bonferroni correction, 5-seed mean ± std for all neural models.
