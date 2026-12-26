"""Quality control for the three original MATR files, before any model fitting."""

from dataclasses import replace

import numpy as np

from src.data.canonical import CanonicalCell

# Cell numbers are zero-based positions in the original HDF5 structs.
EXCLUSIONS = {
    "batch1": {8, 10, 12, 13, 22},
    "batch2": {7, 8, 9, 15, 16},
    "batch3": {2, 23, 32, 37, 42, 43},
}
CONTINUATIONS = {0: 7, 1: 8, 2: 9, 3: 15, 4: 16}
SUMMARY_FIELDS = (
    "q_discharge_ah",
    "q_charge_ah",
    "ir_ohm",
    "t_avg_c",
    "t_min_c",
    "t_max_c",
    "charge_time_s",
)


def prepare_matr(batches: dict[str, list[CanonicalCell]]):
    """Join continuation summaries once and retain only first-run early curves."""
    for batch, count in zip(EXCLUSIONS, (46, 48, 46), strict=True):
        if len(batches[batch]) != count:
            raise ValueError(f"Expected {count} original cells in {batch}")
        for index, cell in enumerate(batches[batch]):
            if not cell.cell_id.endswith(f"_c{index:03d}"):
                raise ValueError(f"Unexpected raw cell order in {batch}")
            if index in EXCLUSIONS[batch]:
                continue
            if batch == "batch1" and index in CONTINUATIONS:
                tail = batches["batch2"][CONTINUATIONS[index]]
                fields = {}
                for key in SUMMARY_FIELDS:
                    a = getattr(cell, key)
                    b = getattr(tail, key)
                    if len(a) != len(cell.cycle_index) or len(b) != len(tail.cycle_index):
                        continue
                    fields[key] = np.concatenate([a, b])
                cell = replace(
                    cell,
                    **fields,
                    cycle_life=cell.cycle_life + len(tail.cycle_index),
                    cycle_index=np.arange(1, len(cell.cycle_index) + len(tail.cycle_index) + 1),
                    notes=f"Continued in {tail.cell_id}",
                )
            yield cell
