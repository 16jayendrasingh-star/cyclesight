"""Build a printable two-page study brief from the verified cell-level experiments."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

DARK = "#0e3639"
TEAL = "#087765"
ORANGE = "#ad4625"


def page(title, subtitle, number):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    fig.text(
        0.08,
        0.943,
        "CYCLESIGHT    /    BATTERY LIFETIME STUDY",
        fontsize=10,
        color=TEAL,
        weight="bold",
    )
    fig.text(0.08, 0.884, title, fontsize=23, color=DARK, weight="bold")
    fig.text(0.08, 0.85, subtitle, fontsize=10, color=DARK)
    fig.text(
        0.08,
        0.047,
        "MATR    /    Batch holdout     •     Exploratory research",
        color=DARK,
        fontsize=9,
    )
    fig.text(0.92, 0.047, f"{number} / 2", ha="right", fontsize=9, color=DARK)
    return fig


def chart(fig, bottom, title, height=0.22):
    ax = fig.add_axes([0.12, bottom, 0.77, height])
    ax.set_title(title, loc="left", pad=16, fontsize=12, fontweight="bold", color=DARK)
    ax.grid(axis="y", color="#d9e3e2", lw=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)
    return ax


def caption(fig, y, heading, lines):
    fig.text(0.08, y, heading, fontsize=12, color=DARK, weight="bold")
    fig.text(0.08, y - 0.027, "\n".join(lines), fontsize=10, linespacing=1.5, va="top", color=DARK)


def build(directory):
    art = Path(directory)

    def frame(key):
        return pd.DataFrame(json.loads((art / f"{key}.json").read_text())["results"])

    models = frame("ensemble").pivot(index="model", columns="split", values="rmse")
    coverage = frame("serving_audit")
    budget = frame("label_summary")
    transfer = frame("transfer")
    with PdfPages(
        art / "paper/study_brief.pdf",
        metadata={"CreationDate": None, "Title": "CycleSight | Early-cycle battery lifetime"},
    ) as pdf:
        fig = page(
            "The best model changes by batch",
            "41 training cells   /   43 primary and 40 secondary test cells   /   100 cycles observed",
            1,
        )
        ax = chart(fig, 0.595, "Lifetime error by held-out batch   ·   RMSE in cycles", 0.17)
        subset = models.loc[["ridge", "gpr", "lightgbm", "stack"]]
        for shift, (name, values), color in zip(
            [-0.19, 0.19], subset.items(), [TEAL, ORANGE], strict=True
        ):
            bars = ax.bar(
                np.arange(4) + shift, values, width=0.35, color=color, label=name.split("_")[0]
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set(
            xticks=range(4),
            xticklabels=["Ridge", "Gaussian process", "LightGBM", "Stack"],
            ylim=(0, 420),
        )
        ax.legend(ncol=2, frameon=False, fontsize=9)
        caption(
            fig,
            0.522,
            "Why the demo serves Ridge",
            [
                "Training-fold performance selected Ridge. The offline stack combines three tabular",
                "models. All neural weights were zero. Each batch contains different cell protocols,",
                "so selecting the lowest error on a test batch would bias the comparison.",
            ],
        )
        ax = chart(fig, 0.218, "How often did the served intervals cover the true lifetime?", 0.16)
        for name, group in coverage.groupby("nominal"):
            ax.plot(
                group.cutoff, 100 * group.coverage, marker="o", label=f"{100 * name:.0f}% setting"
            )
        ax.set(
            xticks=sorted(coverage.cutoff.unique()),
            ylabel="Observed coverage (%)",
            ylim=(0, 105),
            xlabel="Cycles observed",
        )
        ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower right")
        row = coverage[(coverage.cutoff == 100) & (coverage.nominal == 0.9)].iloc[0]
        caption(
            fig,
            0.125,
            "Calibration depends on protocol",
            [
                f"The 90% setting covered {int(row.covered)} of {int(row.n)} primary cells at cycle 100. Mean interval width was",
                f"{row.mean_width:.0f} cycles. Coverage across the six horizons uses the same cells repeatedly.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(
            "What happens with fewer labels?",
            "Five paired seeds   /   10 pretraining epochs   /   40 supervised epochs   /   RMSE in cycles",
            2,
        )
        ax = chart(fig, 0.59, "Lower average RMSE on the primary batch only", 0.17)
        for j, (model, part) in enumerate(budget.groupby("model")):
            x = np.arange(len(part))
            bars = ax.bar(
                x + (j - 0.5) * 0.36,
                part.rmse_mean,
                yerr=part.rmse_sd,
                capsize=3,
                width=0.33,
                label={"scratch": "Scratch", "ssl": "Masked pretraining"}[model],
                color=[TEAL, ORANGE][j],
            )
        ax.set(
            xticks=x,
            xticklabels=[
                f"{v.split('_')[0].capitalize()} / {k} labels"
                for v, k in zip(part.split, part.labels, strict=True)
            ],
            ylim=(0, 850),
        )
        ax.legend(ncol=2, frameon=False, fontsize=8)
        caption(
            fig,
            0.52,
            "What the comparison controls",
            [
                "Each pair starts from the same initialization and sees the same lifetime labels.",
                "Masked reconstruction uses only the 41 training curves. Error bars show sample",
                "standard deviations over five seeds. The 83 test cells stay out of fitting.",
            ],
        )
        ax = chart(fig, 0.245, "Transfer without labeled target cells   ·   RMSE in cycles", 0.14)
        target = transfer[transfer.support == 0]
        bars = ax.bar(
            [
                f"{name}  (n={count})"
                for name, count in zip(target.dataset, target.test, strict=True)
            ],
            target.rmse,
            width=0.5,
            color=TEAL,
        )
        ax.bar_label(bars, padding=4, fmt="%.1f")
        ax.set_ylim(0, 1.28 * target.rmse.max())
        caption(
            fig,
            0.17,
            "How to interpret transfer",
            [
                "These estimates use a capacity-only Ridge model on the first training batch.",
                "The datasets differ in chemistry, protocol and laboratory conditions. Further",
                "evaluation requires additional records and independently calibrated intervals.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    build(Path("artifacts"))
