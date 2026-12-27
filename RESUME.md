# CycleSight run handoff

The Colab training run completed. Drive contains 150 checkpoint files and the final prediction table. For a read-only status check, run the first code cell of notebooks/RESUME_CYCLESIGHT_CHECK.ipynb. Use the recovery instructions below only if an output needs rebuilding.

## Saved state

- The private repository includes the FastAPI and Next.js sources, the CPU results, six portable Ridge exports and a six-cell interactive subset. Run `.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000` from the project folder. In web, run `npm ci` then `npm run dev`. Open http://localhost:3000.
- Drive contains Drona-Battery-RUL/raw, processed, checkpoints, and artifacts. The processed tables cover 124 curated MATR and 45 CLO cells. Four HDF5 files, 13 CALCE ZIPs and the HUST archive were saved during this run.
- Batch holdout trains on 41 and tests on 43 and 40. The alternating-index comparison is stored in artifacts/published_split. The two protocols produce different errors. Pooled out-of-fold uncertainty is undercalibrated on the first test batch. Read artifacts/report.md and artifacts/model_card.md.
- The original CPU runtime ended after switching to T4. The completed GPU job used scripts/train_gpu.py, seeds 42–46, 40 epochs, 5 variants, 5 training folds plus a batch holdout. Expect 150 checkpoint files. Each completed fold is written atomically. Keep the processed files and splits.json paired with this run. The full neural_predictions.csv appears after the last fold.
- The private GitHub mirror contains the current notebooks. Older copies in Drive may predate these changes.

## Resume after a disconnected runtime

Open notebooks/02_colab_gpu_training.ipynb on Colab from the private repository. Select T4 and mount the same Drive. The bootstrap uses the Colab secret GH_TOKEN with repository read access. If using a session ZIP saved in Drive, unzip it into /content and switch to the directory containing src and scripts. The required commands in a fresh Colab GPU session are below.

```python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
root = Path('/content/drive/MyDrive/Drona-Battery-RUL')
print(len(list((root/'checkpoints').glob('*.pt'))), 'of 150')
from scripts.train_gpu import train
train(root)
from scripts.ensemble import evaluate
evaluate(root)
from scripts.neural_explanations import explain
explain(root)
```

Only run one trainer at a time. The GPU outputs have already been copied to the project. For future transfer reruns, use `python -m scripts.transfer_study` with the mounted project path. The RWTH endpoint previously returned HTML. The loader requires the original ZIP.

## Verified outputs

The local artifacts include 18,600 predictions for 124 cells, five model variants, five seeds and six observation windows. The stored splits, benchmarks and interval audit matched the Drive copies byte for byte. The Drive feature table matched the lifetime labels. The 18 batch metrics and stack predictions were recomputed from the saved cell-level values.

Run `uv run python -c "from scripts.research_audit import summarize; summarize('artifacts')"` to regenerate the report. The dashboard uses Ridge for the lifetime estimate. Its empirical intervals undercovered on the primary test batch. The offline stack combines Ridge, LightGBM and Gaussian process regression. Neural diagnostics are separate from the serving prediction.

The CPU transfer rerun evaluated 45 CLO, 10 CALCE and 77 HUST cells. The HUST cache is saved in processed/transfer_HUST.parquet. The combined metrics are saved in artifacts/transfer_verified.json on Drive and artifacts/transfer.json in the repository. Drive also contains artifacts/report_verified.md. The earlier HUST log was incomplete.

RWTH and Battery Archive results remain unavailable pending access to the original data.
