"""Evaluate transfer in a dedicated cache, without mutating MATR inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research_audit import evaluate_transfer
from src.data.raw_archives import iter_raw_cells
from src.features.early_cycle import build_feature_table


def run(root):
    root = Path(root)
    out = root / "artifacts"
    proc = root / "processed"
    splits = json.loads((out / "splits.json").read_text())
    table = pd.read_parquet(proc / "features_matr_k100.parquet")
    source = table.loc[table.cell_id.isin(splits["severson"]["train"])]
    domains = []
    cells = pd.read_parquet(proc / "cells.parquet")
    cycles = pd.read_parquet(proc / "cycles.parquet")
    policy = cells[cells.dataset == "CLO"]
    if not policy.empty:
        with np.load(proc / "early_curves.npz") as z:
            grids = {key: z["q_d_" + key] for key in policy.cell_id}
        domains.append(
            build_feature_table(
                policy,
                cycles,
                grids,
                np.linspace(2, 3.6, 1000),
                cutoff_k=100,
                include_temperature=False,
            )
        )
        domains[-1].to_parquet(proc / "transfer_CLO.parquet", index=False)
    for dataset in ["CALCE", "HUST", "RWTH", "SNL", "HNEI", "UL_PUR"]:
        folder = root / "raw" / dataset
        manual = dataset in {"SNL", "HNEI", "UL_PUR"}
        pattern = "*_cycle_data.csv" if manual else "*.zip"
        if not any(folder.glob(pattern)):
            continue
        cache = proc / f"transfer_{dataset}.parquet"
        if manual or not cache.exists():
            if manual:
                from src.data.batteryml_adapter import iter_battery_archive_cells

                stream = iter_battery_archive_cells(folder, dataset)
            elif dataset == "HUST":
                from src.data.hust_loader import iter_hust_cells

                stream = iter_hust_cells(next(folder.glob("*.zip")))
            else:
                stream = iter_raw_cells(folder, dataset)
            rows = []
            for cell in stream:
                if (
                    cell.cycle_life <= 100
                    or "censored" in cell.qc_flag
                    or cell.cycle_life >= len(cell.cycle_index)
                ):
                    continue
                frame = cell.to_cycle_frame()
                features = build_feature_table(
                    pd.DataFrame([cell.to_cell_row()]),
                    frame,
                    {},
                    np.linspace(0, 1, 200),
                    cutoff_k=100,
                    include_temperature=False,
                )
                rows.append(features)
                print(cell.cell_id, cell.cycle_life, flush=True)
            if not rows:
                continue
            pd.concat(rows, ignore_index=True).to_parquet(cache, index=False)
        domains.append(pd.read_parquet(cache))
    if domains:
        evaluate_transfer(source, pd.concat(domains, ignore_index=True), 42, out)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
