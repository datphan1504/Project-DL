"""Draw the figures of the final report from numbers already reported in it.

Every value below is copied from a repository artifact; the source is noted
next to it. Run from the repository root:

    python reports/final_report/make_report_figures.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


def ablation_fp() -> None:
    """2x2 ablation, false alarms (results_v4/results_factorial_resize.csv)."""
    fp = {"letterbox": (74, 73), "stretch": (59, 52)}  # (light, strong)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    width = 0.36
    for i, (resize, color) in enumerate((("letterbox", ORANGE), ("stretch", BLUE))):
        xs = [j + (i - 0.5) * width for j in range(2)]
        bars = ax.bar(xs, fp[resize], width - 0.03, color=color, label=resize)
        for bar, value in zip(bars, fp[resize]):
            ax.annotate(
                str(value),
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT,
            )
    ax.set_xticks([0, 1], ["light augmentation", "strong augmentation"])
    ax.set_ylabel("False alarms (of 225)")
    ax.set_ylim(0, 90)
    ax.grid(axis="x", visible=False)
    ax.legend(
        title="Resize",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        fontsize=8,
    )
    _save(fig, "fig_ablation_fp.pdf")


def auc_vs_fp() -> None:
    """Single models: test AUC vs false alarms, per generation.

    Development: artifacts/research/res02/benchmark_comparison.csv.
    Final: artifacts/research/res06/ensemble_comparison.csv.
    """
    development = [
        ("ResNet18 (B1)", 0.9779, 52),
        ("DenseNet121", 0.9801, 44),
        ("DeiT-Small", 0.9789, 77),
    ]
    final = [("ResNet18", 0.9765, 45), ("DenseNet121", 0.9786, 37)]
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    for rows, color, marker, label in (
        (development, ORANGE, "o", "development run"),
        (final, BLUE, "s", "final run"),
    ):
        ax.scatter(
            [r[1] for r in rows],
            [r[2] for r in rows],
            s=40,
            color=color,
            marker=marker,
            edgecolors="white",
            linewidths=1.5,
            label=label,
            zorder=3,
        )
        for name, auc, fp in rows:
            ax.annotate(
                f"{name}\n{fp} FP",
                (auc, fp),
                xytext=(6, -3),
                textcoords="offset points",
                fontsize=7.5,
                color=TEXT,
                va="center",
            )
    ax.set_xlim(0.9755, 0.9830)
    ax.set_ylim(30, 85)
    ax.set_xlabel("Test AUC (group level)")
    ax.set_ylabel("False alarms (of 225)")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "fig_auc_vs_fp.pdf")


def oof_vs_test() -> None:
    """2x2 ablation, OOF AUC vs test AUC (results_factorial_resize.csv)."""
    rows = [
        ("letterbox + light (B0)", 0.9994, 0.9489, (-6, 0), "right"),
        ("stretch + light", 0.9991, 0.9669, (-6, 0), "right"),
        ("letterbox + strong", 0.9990, 0.9561, (-6, 0), "right"),
        ("stretch + strong (B1)", 0.9980, 0.9779, (6, 0), "left"),
    ]
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    ax.scatter(
        [r[1] for r in rows],
        [r[2] for r in rows],
        s=40,
        color=BLUE,
        edgecolors="white",
        linewidths=1.5,
        zorder=3,
    )
    for name, oof, test, offset, ha in rows:
        ax.annotate(
            name,
            (oof, test),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            color=TEXT,
            ha=ha,
            va="center",
        )
    ax.set_xlim(0.9968, 0.9998)
    ax.set_ylim(0.944, 0.982)
    ax.set_xlabel("OOF AUC (internal validation)")
    ax.set_ylabel("Test AUC")
    _save(fig, "fig_oof_vs_test.pdf")


def fp_distribution() -> None:
    """Scores of the 39 false alarms of the final ensemble (res06 predictions)."""
    bins = ["0.502–0.70", "0.70–0.90", "> 0.90"]
    counts = [12, 10, 17]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    bars = ax.bar(bins, counts, 0.6, color=BLUE)
    for bar, value in zip(bars, counts):
        ax.annotate(
            str(value),
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
        )
    ax.set_xlabel("Ensemble probability $p_g$ of the false alarm")
    ax.set_ylabel("False alarms")
    ax.set_ylim(0, 20)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig_fp_distribution.pdf")


def jpeg_shortcut() -> None:
    """Share of images whose JPEG quantisation table occurs in one class only.

    Computed by scripts/jpeg_encoding_audit.py from
    notebooks/results_v4/jpeg_encoding_audit.csv (1 - shared fraction).
    """
    labels = ["development\n(train + val, 5,232)", "test\n(624)"]
    values = [96.6, 6.1]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    bars = ax.bar(labels, values, 0.55, color=[ORANGE, BLUE])
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.1f}%",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
        )
    ax.set_ylabel("Images with a class-specific\nquantisation table (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig_jpeg_shortcut.pdf")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ablation_fp()
    auc_vs_fp()
    oof_vs_test()
    fp_distribution()
    jpeg_shortcut()
    shutil.copyfile(
        ROOT / "artifacts/final/explainability_v2/fig_gradcam_final.pdf",
        OUT / "fig_gradcam_final.pdf",
    )


if __name__ == "__main__":
    main()
