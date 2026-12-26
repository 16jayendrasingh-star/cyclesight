"""Generate clean, reproducible Google Colab notebooks under `notebooks/` using nbformat.

Heavy ETL (8.3 GB MATR + HUST) and ALL neural GPU training (ResNet-CNN, Hybrid Transformer,
SSL pretraining) execute exclusively on Google Colab GPU with Drive persistence.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "notebooks"


def build_etl_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["colab"] = {"provenance": [], "gpuType": "CPU"}
    cells = [
        nbf.v4.new_markdown_cell(
            "# Drona Phase 1 — Multi-Chemistry Data Lake & Canonical ETL (Google Colab)\n\n"
            "This notebook mounts Google Drive (`Drona-Battery-RUL/`), verifies or downloads raw datasets "
            "(`MATR`, `CLO`, `HUST`, and manual `CRUSH` exports), streams MATLAB v7.3 HDF5 files cell-by-cell "
            "using `h5py`, detects Bacon-Watts knee points, and writes compact canonical Parquet + NPZ caches "
            "back to Google Drive so all future runs load in seconds."
        ),
        nbf.v4.new_code_cell(
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/Drona-Battery-RUL'\n"
            "RAW_DIR = f'{DRIVE_ROOT}/raw'\n"
            "PROC_DIR = f'{DRIVE_ROOT}/processed'\n"
            "!mkdir -p {RAW_DIR}/MATR {RAW_DIR}/CLO {RAW_DIR}/HUST {RAW_DIR}/CALCE {RAW_DIR}/RWTH {RAW_DIR}/SNL {RAW_DIR}/HNEI {RAW_DIR}/UL_PUR {PROC_DIR}"
        ),
        nbf.v4.new_code_cell(
            "# Clone or update private repo (set GITHUB_TOKEN in Colab Secrets if private)\n"
            "import os\n"
            "REPO_DIR = '/content/drona-battery-rul'\n"
            "if not os.path.exists(REPO_DIR):\n"
            "    # Replace or authenticate via Colab Secret `GH_TOKEN`\n"
            "    from google.colab import userdata\n"
            "    import subprocess, base64\n"
            "    auth = base64.b64encode(('x-access-token:' + userdata.get('GH_TOKEN')).encode()).decode()\n"
            "    subprocess.run(['git', 'clone', 'https://github.com/16jayendrasingh-star/drona-battery-rul.git', REPO_DIR], check=True, env={**os.environ, 'GIT_CONFIG_COUNT':'1','GIT_CONFIG_KEY_0':'http.extraHeader','GIT_CONFIG_VALUE_0':'Authorization: Basic ' + auth})\n"
            "    del auth\n"
            "%cd {REPO_DIR}\n"
            "!pip install -q python-calamine openpyxl xlrd tabulate h5py pyarrow scipy scikit-learn pandas numpy pyyaml tqdm lightgbm xgboost catboost shap matplotlib"
        ),
        nbf.v4.new_code_cell(
            "# Automated download of MATR (incl. 20190124 CLO batch), HUST, CALCE, RWTH straight to Google Drive!\n"
            "!python -m scripts.download_open_data --out-dir {RAW_DIR} --datasets MATR HUST CALCE RWTH\n"
            "!python -m scripts.validate_manual_data {RAW_DIR}"
        ),
        nbf.v4.new_code_cell(
            "# Build canonical Parquet + NPZ cache from all available datasets in RAW_DIR\n"
            "from pathlib import Path\n"
            "import numpy as np, pandas as pd\n"
            "from tqdm.auto import tqdm\n"
            "from src.data.canonical import save_canonical_dataset\n"
            "from src.data.mat_v73_loader import iter_mat_v73_cells\n"
            "from src.data.hust_loader import iter_hust_cells\n"
            "from src.data.batteryml_adapter import iter_battery_archive_cells\n"
            "from src.features.knee import detect_knee_bacon_watts\n\n"
            "raw = Path(RAW_DIR)\n"
            "cell_rows, cycle_frames, curves = [], [], {}\n\n"
            "matr_batches = [\n"
            "    ('MATR', 'batch1', ['MATR_batch_20170512.mat', '2017-05-12_batchdata_updated_struct_errorcorrect.mat']),\n"
            "    ('MATR', 'batch2', ['MATR_batch_20170630.mat', '2017-06-30_batchdata_updated_struct_errorcorrect.mat']),\n"
            "    ('MATR', 'batch3', ['MATR_batch_20180412.mat', '2018-04-12_batchdata_updated_struct_errorcorrect.mat']),\n"
            "    ('CLO',  'batch4', ['MATR_batch_20190124.mat']),\n"
            "]\n"
            "from src.data.matr_cohort import prepare_matr\n"
            "batches = {}\n"
            "for ds_name, bname, candidates in matr_batches:\n"
            "    fpath = next((raw / 'MATR' / fn for fn in candidates if (raw / 'MATR' / fn).exists()), None)\n"
            "    if fpath is None:\n"
            "        if ds_name == 'MATR': raise FileNotFoundError(candidates[0])\n"
            "        continue\n"
            "    batches[bname] = list(tqdm(iter_mat_v73_cells(fpath, bname, dataset_name=ds_name), desc=bname))\n"
            "for cell in [*prepare_matr(batches), *batches.get('batch4', [])]:\n"
            "    c_df = cell.to_cycle_frame()\n"
            "    knee = detect_knee_bacon_watts(c_df['cycle_index'].to_numpy(), c_df['soh'].to_numpy())\n"
            "    cell_rows.append(cell.to_cell_row(knee_cycle=knee))\n"
            "    cycle_frames.append(c_df)\n"
            "    if cell.q_d_grid is not None:\n"
            "        curves[f'q_d_{cell.cell_id}'] = cell.q_d_grid\n"
            "    if cell.q_d_norm_grid is not None:\n"
            "        curves[f'q_norm_{cell.cell_id}'] = cell.q_d_norm_grid\n\n"
            "hust_zips = sorted((raw / 'HUST').glob('*.zip')) if (raw / 'HUST').exists() else []\n"
            "hust_src = hust_zips[0] if hust_zips else (raw / 'HUST')\n"
            "if hust_src.exists() and (hust_zips or list(hust_src.rglob('*.pkl'))):\n"
            "    for cell in tqdm(iter_hust_cells(hust_src), desc='HUST'):\n"
            "        c_df = cell.to_cycle_frame()\n"
            "        knee = detect_knee_bacon_watts(c_df['cycle_index'].to_numpy(), c_df['soh'].to_numpy())\n"
            "        cell_rows.append(cell.to_cell_row(knee_cycle=knee))\n"
            "        cycle_frames.append(c_df)\n"
            "        if cell.q_d_grid is not None:\n"
            "            curves[f'q_d_{cell.cell_id}'] = cell.q_d_grid\n"
            "        if cell.q_d_norm_grid is not None:\n"
            "            curves[f'q_norm_{cell.cell_id}'] = cell.q_d_norm_grid\n\n"
            "from src.data.raw_archives import iter_raw_cells\n"
            "for ds in ('CALCE', 'RWTH', 'SNL', 'HNEI', 'UL_PUR'):\n"
            "    dpath = raw / ds\n"
            "    if ds in ('CALCE','RWTH'):\n"
            "        source = iter_raw_cells(dpath,ds)\n"
            "    elif list(dpath.glob('*_cycle_data.csv')):\n"
            "        source = iter_battery_archive_cells(dpath,ds)\n"
            "    else:\n"
            "        continue\n"
            "    for cell in tqdm(source, desc=ds):\n"
            "        c_df = cell.to_cycle_frame()\n"
            "        knee = detect_knee_bacon_watts(c_df['cycle_index'].to_numpy(), c_df['soh'].to_numpy())\n"
            "        cell_rows.append(cell.to_cell_row(knee_cycle=knee))\n"
            "        cycle_frames.append(c_df)\n"
            "        if cell.q_d_norm_grid is not None:\n"
            "            curves[f'q_norm_{cell.cell_id}'] = cell.q_d_norm_grid\n\n"
            "cells_df = pd.DataFrame(cell_rows)\n"
            "cycles_df = pd.concat(cycle_frames, ignore_index=True)\n"
            "save_canonical_dataset(PROC_DIR, cells_df, cycles_df, curves=curves)\n"
            "print(cells_df.groupby(['dataset', 'chemistry']).size())"
        ),
        nbf.v4.new_code_cell(
            "# Run Tier 0/1/3 CPU benchmarks and save LaTeX tables + figures directly to Drive artifacts/\n"
            "!python -m scripts.run_benchmarks --processed-dir {PROC_DIR} --artifacts-dir {DRIVE_ROOT}/artifacts\n"
            "!python -m scripts.research_audit {DRIVE_ROOT}\n"
            "!python -m scripts.run_benchmarks --published-split --skip-horizons --processed-dir {PROC_DIR} --artifacts-dir {DRIVE_ROOT}/artifacts"
        ),
    ]
    nb.cells = cells
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "01_colab_data_etl.ipynb"
    nbf.write(nb, out)
    return out


def build_gpu_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    cells = [
        nbf.v4.new_markdown_cell(
            "# Drona Phase 3 — Deep Sequence Models & SSL Pretraining (Colab GPU ONLY)\n\n"
            "Trains **Tier 2A** (`EarlyCycleResNetCNN`), **Tier 2B** (`EarlyCycleNet` Physics-Informed Hybrid "
            "Transformer with hard monotonic SOH trajectory & knee-point heads), and **Tier 2C** (unlabeled "
            "`MaskedCyclePretrainer` SSL pretraining → supervised fine-tuning) across 5 random seeds on Colab GPU. "
            "All checkpoints, OOF predictions, and ablation logs persist directly to Google Drive."
        ),
        nbf.v4.new_code_cell(
            "import torch\n"
            "assert torch.cuda.is_available(), 'Enable GPU runtime: Runtime -> Change runtime type -> T4 GPU'\n"
            "print('Colab GPU:', torch.cuda.get_device_name(0))\n\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/Drona-Battery-RUL'\n"
            "PROC_DIR = f'{DRIVE_ROOT}/processed'\n"
            "CKPT_DIR = f'{DRIVE_ROOT}/checkpoints'\n"
            "ART_DIR = f'{DRIVE_ROOT}/artifacts'\n"
            "!mkdir -p {CKPT_DIR} {ART_DIR}"
        ),
        nbf.v4.new_code_cell(
            "import os\n"
            "REPO_DIR = '/content/drona-battery-rul'\n"
            "if not os.path.exists(REPO_DIR):\n"
            "    from google.colab import userdata\n"
            "    import subprocess, base64\n"
            "    auth = base64.b64encode(('x-access-token:' + userdata.get('GH_TOKEN')).encode()).decode()\n"
            "    subprocess.run(['git', 'clone', 'https://github.com/16jayendrasingh-star/drona-battery-rul.git', REPO_DIR], check=True, env={**os.environ, 'GIT_CONFIG_COUNT':'1','GIT_CONFIG_KEY_0':'http.extraHeader','GIT_CONFIG_VALUE_0':'Authorization: Basic ' + auth})\n"
            "    del auth\n"
            "%cd {REPO_DIR}\n"
            "!pip install -q pyarrow pyyaml scipy scikit-learn pandas numpy tqdm"
        ),
        nbf.v4.new_code_cell(
            "# Load canonical tensors and verify shapes before training\n"
            "import json, numpy as np, pandas as pd\n"
            "from src.models.hybrid_transformer import EarlyCycleNet\n"
            "from src.models.ssl import MaskedCyclePretrainer\n"
            "from src.models.losses import PhysicsInformedBatteryLoss\n\n"
            "cells_df = pd.read_parquet(f'{PROC_DIR}/cells.parquet')\n"
            "cycles_df = pd.read_parquet(f'{PROC_DIR}/cycles.parquet')\n"
            "curves_npz = np.load(f'{PROC_DIR}/early_curves.npz')\n"
            "splits = json.loads(open(f'{ART_DIR}/splits.json').read())\n"
            "print('Cells:', len(cells_df), '| Datasets:', cells_df['dataset'].value_counts().to_dict())\n\n"
            "# Sanity forward pass on GPU\n"
            "device = torch.device('cuda')\n"
            "model = EarlyCycleNet(in_channels=2, n_physics_features=20, n_chemistries=6).to(device)\n"
            "x_dummy = torch.randn(4, 100, 2, 200, device=device)\n"
            "p_dummy = torch.randn(4, 20, device=device)\n"
            "out = model(x_dummy, physics_feats=p_dummy)\n"
            "print('Output shapes:', {k: tuple(v.shape) for k, v in out.items() if k != 'embedding'})\n"
            "# Hard monotonicity check\n"
            "diffs = out['soh_curve'][:, 1:] - out['soh_curve'][:, :-1]\n"
            "print('Max SOH rebound violation:', float(diffs.max().detach().cpu()))"
        ),
        nbf.v4.new_code_cell(
            "from scripts.train_gpu import train\ntrain(DRIVE_ROOT)\nfrom scripts.ensemble import evaluate\nevaluate(DRIVE_ROOT)"
        ),
    ]
    nb.cells = cells
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "02_colab_gpu_training.ipynb"
    nbf.write(nb, out)
    return out


def main() -> int:
    p1 = build_etl_notebook()
    p2 = build_gpu_notebook()
    print(f"Generated:\n  - {p1}\n  - {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
