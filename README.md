# CycleSight — Early Battery Lifetime Prediction

CycleSight estimates how many cycles a battery will last from its first 10–100 cycles. The FastAPI and Next.js demo runs from the models included in this repository. Training data and GPU checkpoints stay on Google Drive.

**[Full project explanation](docs/project_explained.md) · [Two-page brief](artifacts/paper/study_brief.pdf) · [Full results](artifacts/report.md) · [Methods and limitations](docs/report.md) · [Model card](docs/model_card.md) · [Presentation outline](docs/presentation_outline.md)**

## What the study found

All 124 MATR cells were split by cell and batch. We trained on 41 cells and held out 43 primary and 40 secondary cells. The table shows RMSE in cycles after observing the first 100 cycles. Lower is better.

| Model | Primary | Secondary |
|---|---:|---:|
| Ridge, selected on training folds and served in the demo | 257.0 | 324.1 |
| Gaussian process regression | 161.5 | 266.4 |
| LightGBM | 213.3 | 192.6 |
| Out-of-fold stack | 204.8 | 288.5 |

The best held-out model changed by batch. The stack assigned positive weight to Ridge, LightGBM and Gaussian process regression. All neural weights were zero. See the [weights and errors](artifacts/ensemble.json) and [paired bootstrap and Holm-adjusted tests](artifacts/paired_tests.json).

**Coverage is a limitation.** At 100 cycles the served 90% interval contained 24 of 43 primary lifetimes (55.8%). The [serving audit](artifacts/serving_audit.json) measures the exact exported bounds for six cutoffs and three nominal levels. The separate [interval audit](artifacts/interval_audit.json) evaluates CV+ and adaptive calibration. Adaptive results assume earlier outcomes are available. The lifetime estimates are exploratory.

## Run the demo

Use Python 3.11, uv and Node.js 22. Start each block in a separate terminal from the repository root.

```bash
uv sync --extra dev
uv run python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```bash
cd web
npm ci
npm run dev
```

Open [the dashboard](http://localhost:3000) and [API documentation](http://127.0.0.1:8000/docs). The sample cells and portable Ridge exports are checked in. The four views cover prediction, cell features, benchmarks and uncertainty. Select a cell and move the cutoff between 10, 20, 30, 50, 75 and 100 cycles.

The serving model predicts total lifetime. Remaining cycles are the positive part of predicted lifetime minus cycles already observed. The fan chart illustrates a fade assumption. The diagnostic panel displays separate transformer estimates, attention, cycle-by-voltage gradients, capacity differences and 100-cycle Shapley values for the demo cells.

## Completed experiments

- **Training and evaluation.** Five neural variants, five seeds, five validation folds and one held-out evaluation produced 150 checkpoints and [18,600 prediction rows](artifacts/neural_predictions.csv) across six observation horizons. The [seed summary](artifacts/seed_metrics.json) reports mean and sample deviation. [Feature removal](artifacts/feature_groups.json) and [paired tests](artifacts/paired_tests.json) quantify sensitivity.
- **Few-shot learning.** A Colab T4 ran 20 paired fits with four or eight labeled training cells, producing [1,660 test predictions](artifacts/label_budget.csv). Masked pretraining improved average error on the primary batch but worsened it on the secondary batch at both budgets. [Five-seed comparison](artifacts/label_summary.json) · [Figure](artifacts/paper/figures/limited_labels.pdf)
- **Health trajectories.** The [held-out checkpoint audit](artifacts/trajectory_summary.json) evaluated four transformer variants over five seeds. No increases occurred across 104,580 adjacent health estimates. The output architecture constrains monotonicity. Knee and health errors are reported separately.
- **Uncertainty.** Gaussian regression, normalized conformal, CV+ and adaptive intervals were scored on both held-out batches and three external datasets. [Coverage and width](artifacts/domain_intervals.json) · [Domain plot](artifacts/paper/figures/domain_coverage.pdf)
- **Transfer.** The evaluation includes 45 CLO, 77 HUST and 10 eligible CALCE cells. [Transfer scores](artifacts/transfer.json) · [Fixed test cells across label budgets](artifacts/support_study.json) · [Leave-one-dataset-out scores](artifacts/lodo.json)
- **Study materials.** [Vector figures](artifacts/paper/figures/) · [LaTeX tables](artifacts/paper/tables/) · [Error analysis](artifacts/worst_cells.csv) · [Serving measurements](artifacts/serving_audit.json)

## Reproduce and verify

The demo and tests use the checked-in artifacts. Raw files and heavy model weights are excluded. For the Colab workflow, use the [run handoff](RESUME.md), [data guide](docs/dataset_guide.md) and [read-only progress check](notebooks/RESUME_CYCLESIGHT_CHECK.ipynb). The completed run has 150 saved checkpoint files. Check the Drive state before starting a trainer. Keep processed tables, partitions and weights from the same run together.

Use a Colab T4 for neural work. The [paired study](scripts/label_budget.py), [trajectory scoring](scripts/check_trajectories.py) and [diagnostics](scripts/neural_explanations.py) use the mounted project directory. Source-only masked reconstruction uses 41 training curves. Both test batches stay out of training.

For the full CPU audit, place the matching feature tables, serving horizons and transfer caches in `data/processed/`. Run from the repository root.

```bash
uv run python -m scripts.complete_audit
uv run python -m scripts.study_brief
```

To check the repository and build the web app:

```bash
uv run pytest -m "not slow and not network"
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
npm --prefix web ci
npm --prefix web run build
```

## Data access and scope

Dataset sources and attribution are listed in the [data notice](docs/data_sources.md).

The three external datasets above support the reported comparisons. RWTH and the additional Battery Archive datasets are pending access. The RWTH download returned HTML during the run. The [official RWTH record](https://publications.rwth-aachen.de/record/818642/files/) lists the required ZIP. [Battery Archive](https://www.batteryarchive.org/faq.html) provides access instructions. The [transfer loader](scripts/transfer_study.py) checks for archives and manual cycle files. No score is claimed for an unavailable source.

Chemistry, protocol and laboratory conditions vary together. The results do not establish reliability for a new chemistry or an operational replacement decision.

## License

Original project code is available under the [MIT License](LICENSE). Third-party datasets and other external material remain subject to their own terms. See the [data notice](docs/data_sources.md).
