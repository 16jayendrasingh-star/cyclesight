"""Stream CALCE workbooks and nested RWTH cycling archives into canonical records."""

import re
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from tempfile import SpooledTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data.batteryml_adapter import NORM_V_GRID
from src.data.canonical import CanonicalCell, compute_eol_cycle, resample_discharge_curve


def chronological_key(name):
    date = re.search(r"_(\d{1,2})_(\d{1,2})_(\d{2,4})(?:_|\.)", Path(name).name)
    if date:
        m, d, y = map(int, date.groups())
        return (y % 100, m, d, name)
    return (0, 0, 0, name)


def tables(archive, dataset, depth=0):
    if depth > 4:
        raise ValueError("Unexpected ZIP nesting")
    for name in sorted(archive.namelist(), key=chronological_key):
        path = Path(name)
        if path.name.startswith((".", "~")) or "BOL" in name.upper():
            continue
        ext = path.suffix.lower()
        if ext == ".zip":
            with archive.open(name) as member, SpooledTemporaryFile(max_size=32 << 20) as buffer:
                copyfileobj(member, buffer)
                buffer.seek(0)
                with ZipFile(buffer) as nested:
                    yield from tables(nested, dataset, depth + 1)
        elif dataset == "RWTH" and ext == ".csv" and "=ZYK" in name.upper():
            cid = re.search(r"(\d+)=ZYK", path.stem, re.I)
            if not cid:
                raise ValueError(f"Cannot identify cell in {name}")
            with archive.open(name) as stream:
                yield (
                    cid[1],
                    pd.read_csv(
                        stream, skiprows=[1], usecols=["Spannung", "Strom", "Programmdauer"]
                    ),
                )
        elif dataset == "CALCE" and ext in {".xlsx", ".xls", ".txt", ".csv"}:
            with archive.open(name) as stream:
                if ext in {".xlsx", ".xls"}:
                    with pd.ExcelFile(stream, engine="calamine") as book:
                        for sheet in book.sheet_names:
                            if sheet.lower().startswith(("channel", "sheet")):
                                yield "", book.parse(sheet)
                else:
                    yield "", pd.read_csv(stream, sep=None, engine="python")


def discharge_cycles(frame, dataset):
    frame = frame.rename(columns=lambda c: re.sub("[^a-z0-9]", "", str(c).lower()))
    if dataset == "CALCE":
        cols = ["cycleindex", "testtimes", "currenta", "voltagev"]
        if not set(cols) <= set(frame):
            return
        data = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
        groups = data.groupby(data.cycleindex.ne(data.cycleindex.shift()).cumsum(), sort=False)
        for _, g in groups:
            yield g.testtimes.to_numpy(), g.currenta.to_numpy(), g.voltagev.to_numpy()
    else:
        data = (
            frame[["programmdauer", "strom", "spannung"]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )
        current = data.strom.to_numpy()
        active = current < -0.02
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        valid = [i for i in starts if active[i : i + 10].sum() == 10]
        for start, stop in zip(valid, valid[1:], strict=False):
            g = data.iloc[start:stop]
            yield g.programmdauer.to_numpy(), g.strom.to_numpy(), g.spannung.to_numpy()


def iter_raw_cells(folder, dataset):
    if dataset not in {"CALCE", "RWTH"}:
        raise ValueError(dataset)
    for path in sorted(Path(folder).glob("*.zip")):
        records = defaultdict(list)
        with ZipFile(path) as archive:
            for key, frame in tables(archive, dataset):
                cid = key or path.stem
                for t, current, v in discharge_cycles(frame, dataset):
                    mask = current < -0.02
                    if mask.sum() < 10:
                        continue
                    dt = np.diff(t, prepend=t[0])
                    if (dt < 0).any():
                        raise ValueError(f"Nonmonotone test time in {cid}")
                    q = np.cumsum(np.where(mask, -current * dt, 0.0)) / 3600
                    if q[-1] <= 0:
                        continue
                    nominal = (
                        1.11 if dataset == "RWTH" else (1.1 if cid.startswith("CS2") else 1.35)
                    )
                    curve = None
                    if len(records[cid]) < 100:
                        low, high = (3.5, 3.9) if dataset == "RWTH" else (2.7, 4.2)
                        curve, _ = resample_discharge_curve(
                            v[mask], q[mask], np.linspace(low, high, len(NORM_V_GRID))
                        )
                        curve = curve / nominal
                    records[cid].append((q[-1], curve, nominal))
        if not records:
            raise ValueError(f"No supported discharge records in {path.name}")
        for cid, rows in records.items():
            capacity = np.array([r[0] for r in rows])
            nominal = rows[0][2]
            life = compute_eol_cycle(capacity, nominal)
            grid = np.full((100, len(NORM_V_GRID)), np.nan, dtype=np.float32)
            grid[: min(100, len(rows))] = np.stack([r[1] for r in rows[:100]])
            yield CanonicalCell(
                cell_id=f"{dataset}_{cid}",
                dataset=dataset,
                chemistry="NMC" if dataset == "RWTH" else "LCO",
                batch=dataset.lower(),
                nominal_capacity_ah=nominal,
                cycle_life=life,
                qc_flag="right_censored" if life == len(rows) else "ok",
                cycle_index=np.arange(1, len(rows) + 1),
                q_discharge_ah=capacity,
                q_d_norm_grid=grid,
            )
