"""Dataset presence and integrity validator for CycleSight raw/ directory."""

from __future__ import annotations

import sys
from pathlib import Path

from src.config import load_config, resolve_path

MATR_ALIASES = [
    ("MATR_batch_20170512.mat", "2017-05-12_batchdata_updated_struct_errorcorrect.mat"),
    ("MATR_batch_20170630.mat", "2017-06-30_batchdata_updated_struct_errorcorrect.mat"),
    ("MATR_batch_20180412.mat", "2018-04-12_batchdata_updated_struct_errorcorrect.mat"),
]
CLO_ALIAS = "MATR_batch_20190124.mat"


def check_raw_layout(raw_root: Path) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}

    matr_dir = raw_root / "MATR"
    found_batches = []
    missing_batches = []
    for group in MATR_ALIASES:
        match = next((name for name in group if (matr_dir / name).exists()), None)
        if match:
            found_batches.append(match)
        else:
            missing_batches.append(group[0])
    report["MATR"] = {
        "present": len(found_batches) == len(MATR_ALIASES),
        "found": len(found_batches),
        "expected": len(MATR_ALIASES),
        "missing": missing_batches,
    }

    clo_present = (matr_dir / CLO_ALIAS).exists() or (
        (raw_root / "CLO").exists() and any((raw_root / "CLO").glob("*.mat"))
    )
    report["CLO"] = {"present": clo_present}

    hust_dir = raw_root / "HUST"
    hust_zips = [p.name for p in hust_dir.glob("*.zip")] if hust_dir.exists() else []
    hust_pkls = list(hust_dir.rglob("*.pkl")) if hust_dir.exists() else []
    report["HUST"] = {
        "present": bool(hust_zips or hust_pkls),
        "zips": hust_zips,
        "pkl_count": len(hust_pkls),
    }

    for ds in ("CALCE", "RWTH", "SNL", "HNEI", "UL_PUR"):
        d = raw_root / ds
        if not d.exists():
            report[ds] = {"present": False, "file_count": 0}
            continue
        if ds in ("SNL", "HNEI", "UL_PUR"):
            cycs = list(d.glob("*_cycle_data.csv"))
            tss = list(d.glob("*_timeseries.csv"))
            report[ds] = {
                "present": len(cycs) > 0,
                "cycle_csvs": len(cycs),
                "timeseries_csvs": len(tss),
            }
        else:
            files = [p for p in d.rglob("*") if p.is_file()]
            report[ds] = {"present": len(files) > 0, "file_count": len(files)}

    return report


def main() -> int:
    cfg = load_config()
    raw_root = resolve_path(cfg["paths"]["data_raw"])
    if len(sys.argv) > 1:
        raw_root = Path(sys.argv[1])
    print(f"Checking dataset directory: {raw_root}\n")
    report = check_raw_layout(raw_root)
    for name, info in report.items():
        status = "READY" if info["present"] else "MISSING"
        print(f"  [{status:7s}] {name:8s} -> {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
