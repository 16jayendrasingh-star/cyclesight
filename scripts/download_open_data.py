"""Stream open battery benchmark datasets directly to a target directory (Colab / Drive).

Source URLs mirror Microsoft Research's MIT-licensed BatteryML download manifest:
  - MATR (Severson et al., Nature Energy 2019; 3 batches + 20190124 CLO batch)
  - HUST (Ma et al., Energy & Environmental Science 2022; 77 LFP cells)
  - CALCE (University of Maryland; 13 CS2/CX2 LCO cells)
  - RWTH (RWTH Aachen University; NMC aging archive)

Recommended usage inside Google Colab (saves straight to Google Drive, zero local bloat):
    python scripts/download_open_data.py --out-dir /content/drive/MyDrive/Drona-Battery-RUL/raw
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import h5py
import requests
from tqdm import tqdm

DOWNLOAD_MANIFEST: dict[str, list[tuple[str, str]]] = {
    "MATR": [
        (
            "https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download",
            "MATR_batch_20170512.mat",
        ),
        (
            "https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download",
            "MATR_batch_20170630.mat",
        ),
        (
            "https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download",
            "MATR_batch_20180412.mat",
        ),
        (
            "https://data.matr.io/1/api/v1/file/5dcef152110002c7215b2c90/download",
            "MATR_batch_20190124.mat",
        ),
    ],
    "HUST": [
        (
            "https://data.mendeley.com/public-api/zip/nsc7hnsg4s/download/1",
            "hust_data.zip",
        ),
    ],
    "CALCE": [
        (f"https://web.calce.umd.edu/batteries/data/{cell}.zip", f"{cell}.zip")
        for cell in (
            "CS2_33",
            "CS2_34",
            "CS2_35",
            "CS2_36",
            "CS2_37",
            "CS2_38",
            "CX2_16",
            "CX2_33",
            "CX2_34",
            "CX2_35",
            "CX2_36",
            "CX2_37",
            "CX2_38",
        )
    ],
    "RWTH": [
        ("https://publications.rwth-aachen.de/record/818642/files/Rawdata.zip", "RWTH.zip"),
    ],
}


def is_valid_download(path, extension):
    if not path.is_file():
        return False
    if extension == ".mat":
        return h5py.is_hdf5(path)
    if extension == ".zip":
        return zipfile.is_zipfile(path)
    return path.stat().st_size > 0


def stream_download(
    url: str, dest: Path, chunk_size: int = 1024 * 1024, force: bool = False
) -> None:
    """Download URL to dest via streaming chunks with atomic `.part` rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and is_valid_download(dest, dest.suffix):
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or None
        with (
            tmp.open("wb") as fh,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))
    if total and tmp.stat().st_size != total:
        raise OSError(f"Incomplete download for {dest.name}")
    if not is_valid_download(tmp, dest.suffix):
        raise ValueError(f"{dest.name}: unexpected archive format. Check dataset access.")
    tmp.replace(dest)
    print(f"[DONE] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open battery datasets.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Target raw/ directory")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["MATR", "HUST", "CALCE", "RWTH"],
        choices=list(DOWNLOAD_MANIFEST.keys()),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    failures: list[tuple[str, str]] = []
    for ds in args.datasets:
        print(f"\n=== {ds} ===")
        for url, filename in DOWNLOAD_MANIFEST[ds]:
            dest = args.out_dir / ds / filename
            try:
                stream_download(url, dest, force=args.force)
            except Exception as exc:
                print(f"[WARN] Failed {filename}: {exc}")
                failures.append((ds, f"{filename}: {exc}"))

    if failures:
        print(f"\nCompleted with {len(failures)} warning(s):")
        for ds, msg in failures:
            print(f"  - [{ds}] {msg}")
        return 1
    print("\nAll requested open datasets downloaded cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
