from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data.raw_archives import iter_raw_cells


def test_calce_cycle_reset(tmp_path):
    frame = pd.DataFrame(
        {
            "Cycle_Index": np.repeat([1, 2], 20),
            "Test_Time(s)": np.arange(40) * 180,
            "Current(A)": -1.1,
            "Voltage(V)": np.tile(np.linspace(4.2, 2.7, 20), 2),
        }
    )
    with ZipFile(tmp_path / "CS2_33.zip", "w") as z:
        for i in range(2):
            z.writestr(f"{i}.csv", frame.to_csv(index=False))
    (cell,) = iter_raw_cells(tmp_path, "CALCE")
    assert len(cell.to_cycle_frame()) == 4
    np.testing.assert_allclose(cell.q_discharge_ah, 1.045)
    assert cell.q_d_norm_grid.shape == (100, 200)


def test_nested_rwth(tmp_path):
    frame = pd.DataFrame(
        {
            "Programmdauer": np.arange(80) * 180,
            "Strom": np.tile(np.repeat([-1.0, 1.0], 10), 4),
            "Spannung": np.tile(np.linspace(3.9, 3.5, 20), 4),
        }
    )
    data = frame.to_csv(index=False).replace("\n", "\ns,A,V\n", 1)
    buf = BytesIO()
    with ZipFile(buf, "w") as inner:
        inner.writestr("001=ZYK_Zyk.csv", data)
    with ZipFile(tmp_path / "Rawdata.zip", "w") as outer:
        outer.writestr("Rawdata/001.zip", buf.getvalue())
    (cell,) = iter_raw_cells(tmp_path, "RWTH")
    assert cell.cell_id == "RWTH_001"
    assert len(cell.to_cycle_frame()) == 3
