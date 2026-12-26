# Dataset Acquisition & Google Drive Layout Guide

Raw datasets are **never committed to Git**. All raw files and processed Parquet/NPZ caches live under Google Drive folder **`Drona-Battery-RUL/`** (`ID: [redacted]`).

## 1. Automated / Direct Datasets (`MATR`, `CLO`, `HUST`)
Run from Google Colab (recommended — fast cloud bandwidth, saves straight to Drive `raw/`):
- **MATR1 & MATR2 (Severson et al., *Nature Energy* 2019, 124 LFP cells, ~8.3 GB)**
  - Portal: https://data.matr.io/1/projects/5c48dd2bc625d700019f3204
  - Place in `Drona-Battery-RUL/raw/MATR/`:
    - `2017-05-12_batchdata_updated_struct_errorcorrect.mat` (Batch 1 — Train, 41 cells)
    - `2017-06-30_batchdata_updated_struct_errorcorrect.mat` (Batch 2 — Primary Test, 43 cells)
    - `2018-04-12_batchdata_updated_struct_errorcorrect.mat` (Batch 3 — Secondary Test, 40 cells)
- **CLO (Attia et al., *Nature* 2020, Closed-Loop Fast Charging LFP)**
  - Portal: https://data.matr.io/1/ (same project family, Batch 8 / `CLO` files)
  - Place in `Drona-Battery-RUL/raw/CLO/`
- **HUST (Ma et al., *Energy Environ. Sci.* 2022, 77 LFP cells, ~1.11 GB)**
  - DOI: https://doi.org/10.17632/nsc7hnsg4s.2
  - Download `our_data.zip` → place in `Drona-Battery-RUL/raw/HUST/`

## 2. Manual Portal Downloads for Cross-Chemistry `CRUSH`
Due to academic portal download policies, download these in a browser and upload directly to `Drona-Battery-RUL/raw/`:
- **CALCE (LCO):** CS2 & CX2 series `.zip` files from the UMD CALCE Battery Research Group → `raw/CALCE/`
- **RWTH (NMC):** Aachen aging archive (`raw.zip`) → `raw/RWTH/`
- **SNL (LFP/NMC/NCA), HNEI (NMC+LCO), UL_PUR (NCA):** Download paired `*_cycle_data.csv` and `*_timeseries.csv` files from https://www.batteryarchive.org/ → `raw/SNL/`, `raw/HNEI/`, `raw/UL_PUR/`

## 3. Validate Everything
```bash
uv run python scripts/validate_manual_data.py /content/drive/MyDrive/Drona-Battery-RUL/raw
```
