# Drona run handoff

Use the same Google Drive account as the T4 run. Keep the runtime connected until checkpoints finish. Chat availability and Colab runtime lifetime are independent. The runtime can be reclaimed. The trainer resumes from completed fold and variant files.

## Saved state

- The private repository includes the FastAPI and Next.js sources, the CPU results, six portable Ridge exports and a six-cell interactive subset. Run `.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000` from the project folder. In web, run `npm ci` then `npm run dev`. Open http://localhost:3000.
- Drive contains Drona-Battery-RUL/raw, processed, checkpoints, and artifacts. The processed tables cover 124 curated MATR and 45 CLO cells. Four HDF5 files, 13 CALCE ZIPs and the HUST archive were saved during this run.
- Batch holdout trains on 41 and tests on 43 and 40. The alternating-index comparison is stored in artifacts/published_split. The two protocols produce different errors. Pooled out-of-fold uncertainty is undercalibrated on the first test batch. Read artifacts/report.md and artifacts/model_card.md.
- The original CPU runtime ended after switching to T4. The current GPU job uses scripts/train_gpu.py, seeds 42–46, 40 epochs, 5 variants, 5 training folds plus a batch holdout. Expect 150 checkpoint files. Each completed fold is written atomically. Keep the processed files and splits.json paired with this run. The full neural_predictions.csv appears after the last fold.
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

Run a single trainer at a time. If training is still running in the connected runtime, inspect gpu_job.done() and gpu_job.exception() only after completion. A new session needs no local CUDA installation. Copy artifacts/ensemble.json and artifacts/neural_summary.csv back to the repository after the GPU run. Use python -m scripts.transfer_study with the mounted project directory to rerun the chemistry study. Check the CALCE and HUST caches and confirm sample counts before reporting errors. RWTH returned an HTML page from the university download endpoint. The loader needs the original ZIP. Battery Archive datasets require manual access.

## Remaining verification

Inspect the GPU and transfer results, regenerate the report with validated measurements and check private GitHub Actions after the final push. The UI presents Ridge lifetime intervals and separate neural diagnostics. The empirical SOH fan is illustrative. Avoid deployment claims until coverage is validated for the target use case.
