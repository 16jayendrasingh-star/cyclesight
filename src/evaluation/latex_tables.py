"""Auto-generator for publication-ready LaTeX tables (`booktabs`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def df_to_latex_booktabs(
    df: pd.DataFrame,
    caption: str,
    label: str,
    bold_min_cols: tuple[str, ...] = (),
    bold_max_cols: tuple[str, ...] = (),
    float_fmt: str = "{:.2f}",
    output_path: str | Path | None = None,
) -> str:
    """Render a clean booktabs LaTeX table highlighting best numeric cells."""
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    header = " & ".join(str(c).replace("_", r"\_") for c in cols) + r" \\"

    best_min = {
        c: pd.to_numeric(df[c], errors="coerce").min() for c in bold_min_cols if c in df.columns
    }
    best_max = {
        c: pd.to_numeric(df[c], errors="coerce").max() for c in bold_max_cols if c in df.columns
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]

    for _, row in df.iterrows():
        cells: list[str] = []
        for c in cols:
            val = row[c]
            if isinstance(val, (int, float)) and not pd.isna(val):
                txt = float_fmt.format(val) if isinstance(val, float) else str(val)
                if (c in best_min and val == best_min[c]) or (c in best_max and val == best_max[c]):
                    txt = rf"\textbf{{{txt}}}"
            else:
                txt = str(val).replace("_", r"\_").replace("%", r"\%")
            cells.append(txt)
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex = "\n".join(lines) + "\n"

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex, encoding="utf-8")
    return tex
