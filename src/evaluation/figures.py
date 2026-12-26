"""Publication-grade vector PDF/SVG and 300-DPI PNG plotting utilities.

Uses clean typography and the colorblind-safe Okabe-Ito palette suitable for
IEEE / Nature Energy style academic reports.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#CC79A7",  # Reddish purple
    "#000000",  # Black
]


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_fig_dual(fig: plt.Figure, out_stem: str | Path) -> list[Path]:
    """Save figure as both vector PDF and 300-DPI PNG."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return [pdf_path, png_path]


def plot_parity_with_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray | None,
    upper: np.ndarray | None,
    title: str,
    out_stem: str | Path,
) -> list[Path]:
    """Parity plot (Predicted vs True cycle life) with optional conformal error bars."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if lower is not None and upper is not None:
        yerr = np.vstack([np.maximum(yp - lower, 0.0), np.maximum(upper - yp, 0.0)])
        ax.errorbar(
            yt,
            yp,
            yerr=yerr,
            fmt="o",
            markersize=4.5,
            color=OKABE_ITO[0],
            ecolor=OKABE_ITO[4],
            elinewidth=1.0,
            alpha=0.85,
            capsize=2,
            label="Predictions (90% PI)",
        )
    else:
        ax.scatter(yt, yp, s=26, color=OKABE_ITO[0], alpha=0.85, label="Predictions")

    lo = float(min(yt.min(), yp.min())) * 0.85
    hi = float(max(yt.max(), yp.max())) * 1.15
    ax.plot([lo, hi], [lo, hi], "--", color="#555555", linewidth=1.2, label="Ideal (y = x)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed cycle life (cycles)")
    ax.set_ylabel("Predicted cycle life (cycles)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25, linestyle=":")
    return save_fig_dual(fig, out_stem)


def plot_reliability_diagram(
    nominal_levels: list[float],
    empirical_by_method: dict[str, list[float]],
    title: str,
    out_stem: str | Path,
) -> list[Path]:
    """Expected vs empirical coverage reliability curve comparing UQ methods."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    xs = np.asarray(nominal_levels, dtype=np.float64)
    ax.plot(
        [xs.min(), xs.max()],
        [xs.min(), xs.max()],
        "--",
        color="#444444",
        label="Perfect calibration",
    )

    for i, (name, emp) in enumerate(empirical_by_method.items()):
        ax.plot(
            xs,
            emp,
            marker="o",
            linewidth=1.8,
            color=OKABE_ITO[i % len(OKABE_ITO)],
            label=name,
        )

    ax.set_xlabel("Target nominal coverage (1 - α)")
    ax.set_ylabel("Empirical coverage (PICP)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25, linestyle=":")
    return save_fig_dual(fig, out_stem)


def plot_horizon_sweep(
    horizons: list[int],
    rmse_by_model: dict[str, list[float]],
    title: str,
    out_stem: str | Path,
) -> list[Path]:
    """RMSE vs early observation horizon K."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for i, (name, rmses) in enumerate(rmse_by_model.items()):
        ax.plot(
            horizons,
            rmses,
            marker="s",
            linewidth=1.8,
            color=OKABE_ITO[i % len(OKABE_ITO)],
            label=name,
        )
    ax.set_xlabel("Observed early-cycle horizon K (cycles)")
    ax.set_ylabel("Test RMSE (cycles)")
    ax.set_title(title)
    ax.set_xticks(horizons)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25, linestyle=":")
    return save_fig_dual(fig, out_stem)
