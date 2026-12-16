"""APP-01 report figures drawn only from frozen tables.

Every figure is rebuilt from CSV/JSON already in the repository or written by
``scripts/final_evaluation.py``. ``figure_manifest.csv`` records each figure's
checksum together with the checksums of the tables it was drawn from.

Usage:
    python scripts/make_final_figures.py --release v2 \
        --metrics artifacts/final/v2/metrics --output artifacts/final/v2/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.final_evaluation import LATEST, RELEASES  # noqa: E402
from src.provenance import sha256_file  # noqa: E402

# Reference data-viz palette, light surface (two categorical slots only).
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES_1, SERIES_2, MUTED = "#257de0", "#f47230", "#b7b7b7"
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]
CANDIDATES = {
    "R": "ResNet18 B1",
    "D": "DenseNet121",
    "T": "DeiT-Small",
    "R+D": "ResNet18 + DenseNet121 (final)",
    "R+T": "ResNet18 + DeiT",
    "D+T": "DenseNet121 + DeiT",
    "R+D+T": "ResNet18 + DenseNet121 + DeiT",
    "R+D rank": "ResNet18 + DenseNet121 (rank)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            # Bundled with matplotlib, so figures render identically everywhere.
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
            "lines.linewidth": 2,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    # Strip the version stamp so rebuilt figures hash the same.
    fig.savefig(path, dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def confusion_figure(metrics: dict, path: Path) -> None:
    """Draw the benchmark confusion matrix at the locked threshold."""
    bench = metrics["benchmark"]
    cells = np.array([[bench["tn"], bench["fp"]], [bench["fn"], bench["tp"]]])
    rows = np.array([[bench["n_normal"]] * 2, [bench["n_pneumonia"]] * 2])
    share = cells / rows
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.grid(False)
    bins = np.digitize(share, [0.05, 0.25, 0.75])
    colors = np.array(SEQUENTIAL)[bins]
    for (i, j), count in np.ndenumerate(cells):
        ax.add_patch(
            plt.Rectangle((j, i), 1, 1, facecolor=colors[i, j], edgecolor=SURFACE, lw=4)
        )
        ink = SURFACE if bins[i, j] >= 2 else INK
        ax.text(
            j + 0.5,
            i + 0.45,
            f"{count}",
            ha="center",
            va="center",
            fontsize=20,
            color=ink,
            weight="bold",
        )
        ax.text(
            j + 0.5,
            i + 0.7,
            f"{share[i, j]:.1%} of row",
            ha="center",
            va="center",
            fontsize=9,
            color=ink,
        )
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ["NORMAL", "PNEUMONIA"])
    ax.set_yticks([0.5, 1.5], ["NORMAL", "PNEUMONIA"])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Predicted (group)")
    ax.set_ylabel("True (group)")
    ax.set_title(f"Known benchmark at locked threshold {metrics['threshold']:.6f}")
    _save(fig, path)


def roc_figure(metrics: dict, oof: pd.DataFrame, bench: pd.DataFrame, path: Path):
    """Draw OOF and benchmark ROC curves with the locked operating points."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    # Text anchors in data coordinates, placed in empty plot regions.
    anchors = {"oof_at_lock": (0.02, 0.945), "benchmark": (0.29, 0.90)}
    for frame, color, name, key in (
        (oof, SERIES_1, "Pooled OOF", "oof_at_lock"),
        (bench, SERIES_2, "Known benchmark", "benchmark"),
    ):
        fpr, tpr, _ = roc_curve(frame["label"], frame["p_pneumonia"])
        block = metrics[key]
        ax.plot(
            fpr,
            tpr,
            color=color,
            drawstyle="steps-post",
            label=f"{name} (AUC {block['roc_auc']:.3f})",
        )
        x, y = 1 - block["specificity"], block["sensitivity"]
        ax.scatter(
            [x], [y], s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3
        )
        ax.annotate(
            f"{name} at lock\nspec {block['specificity']:.3f}, "
            f"sens {block['sensitivity']:.3f}",
            (x, y),
            xytext=anchors[key],
            ha="left" if key == "oof_at_lock" else "right",
            color=INK,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8},
        )
    ax.axhline(0.97, color=AXIS, lw=1, ls="--")
    ax.text(
        0.295, 0.966, "sensitivity 0.97", color=INK_2, fontsize=8, ha="right", va="top"
    )
    ax.set_xlim(0, 0.3)
    ax.set_ylim(0.8, 1.005)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("Sensitivity")
    ax.set_title("ROC by filename-derived group (zoomed to top-left)")
    ax.legend(loc="lower right")
    _save(fig, path)


def distribution_figure(
    metrics: dict, oof: pd.DataFrame, bench: pd.DataFrame, path: Path
) -> None:
    """Compare OOF and benchmark group scores within each true class."""
    cut = float(_logit(np.array([metrics["threshold"]]))[0])
    edges = np.linspace(-14, 14, 57)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    for ax, label, name in zip(axes, (0, 1), ("NORMAL", "PNEUMONIA")):
        sizes = []
        for frame, color, series in (
            (oof, SERIES_1, "Pooled OOF"),
            (bench, SERIES_2, "Known benchmark"),
        ):
            values = _logit(frame.loc[frame["label"] == label, "p_pneumonia"])
            sizes.append(len(values))
            ax.hist(
                np.clip(values, edges[0], edges[-1]),
                bins=edges,
                density=True,
                histtype="step",
                color=color,
                linewidth=2,
                label=series,
            )
        ax.axvline(cut, color=INK, lw=1, ls="--")
        ax.set_title(
            f"True {name}  (OOF n={sizes[0]}, benchmark n={sizes[1]} groups)",
            fontsize=10,
        )
        ax.set_ylabel("Density")
        ax.text(
            cut + 0.3,
            ax.get_ylim()[1] * 0.55,
            "locked\nthreshold",
            color=INK,
            fontsize=8,
        )
    axes[1].set_xlabel("Ensemble log-odds of PNEUMONIA (clipped to +/-14)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Group score distributions: benchmark NORMAL shifts, PNEUMONIA does not",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
        weight="bold",
    )
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save(fig, path)


def comparison_figure(table: pd.DataFrame, path: Path) -> None:
    """Rank candidate models by benchmark FP at their own OOF thresholds."""
    frame = table.assign(name=table["candidate"].map(CANDIDATES)).sort_values(
        "fp", ascending=False
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colors = [SERIES_1 if c == "R+D" else MUTED for c in frame["candidate"]]
    ax.barh(frame["name"], frame["fp"], color=colors, height=0.6)
    ax.grid(axis="y", visible=False)
    for y, (fp, fn) in enumerate(zip(frame["fp"], frame["fn"])):
        ax.text(fp + 1, y, f"{fp} FP / {fn} FN", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, frame["fp"].max() * 1.25)
    ax.set_xlabel("False positives among 225 benchmark NORMAL groups")
    ax.set_title("Each candidate at its own OOF-locked threshold")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    _save(fig, path)


def frontier_figure(frontier: pd.DataFrame, metrics: dict, path: Path) -> None:
    """Show the oracle FP floor per FN budget next to the locked result."""
    shown = frontier[frontier["fn_budget"] <= 10]
    bench = metrics["benchmark"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.step(
        shown["fn_budget"],
        shown["fp"],
        where="post",
        color=SERIES_1,
        label="Oracle minimum FP (uses benchmark labels; diagnostic only)",
    )
    ax.scatter(
        [bench["fn"]],
        [bench["fp"]],
        s=64,
        color=SERIES_2,
        edgecolor=SURFACE,
        linewidth=2,
        zorder=3,
        label="Locked OOF threshold",
    )
    ax.annotate(
        f"locked: {bench['fp']} FP at {bench['fn']} FN",
        (bench["fn"], bench["fp"]),
        xytext=(10, 6),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    zero = int(frontier.loc[frontier["fn_budget"] == 0, "fp"].item())
    ax.text(
        0.1, 57, f"0 FN needs {zero} FP\n(off scale)", color=INK_2, fontsize=8, va="top"
    )
    ax.set_ylim(0, 60)
    ax.set_xlim(-0.3, 10.3)
    ax.set_xticks(range(0, 11))
    ax.set_xlabel("False negatives allowed (203 PNEUMONIA groups)")
    ax.set_ylabel("False positives")
    ax.set_title("Best FP reachable by any single threshold on these scores")
    ax.legend(loc="lower left", fontsize=9)
    _save(fig, path)


def make_figures(
    root: Path, metrics_dir: Path, output: Path, release: str = LATEST
) -> pd.DataFrame:
    """Render all report figures into a new directory and write their manifest.

    Args:
        root: Repository root.
        metrics_dir: Directory written by scripts/final_evaluation.py.
        output: New figure directory; must not exist.
        release: Key of ``RELEASES`` whose research tables are drawn.

    Returns:
        The figure manifest.

    Raises:
        FileExistsError: The output directory already exists.
    """
    _style()
    spec = RELEASES[release]
    oof_path = spec.oof
    comparison_path = f"{spec.research}/ensemble_comparison.csv"
    frontier_path = f"{spec.research}/oracle_frontier.csv"
    metrics_path = metrics_dir / "final_metrics.json"
    decisions_path = metrics_dir / "benchmark_group_decisions.csv"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    oof = pd.read_csv(root / oof_path)
    bench = pd.read_csv(decisions_path)
    output.mkdir(parents=True, exist_ok=False)

    def rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    plans = [
        ("fig_confusion_matrix.png", [metrics_path], confusion_figure, (metrics,)),
        (
            "fig_roc_oof_vs_benchmark.png",
            [metrics_path, root / oof_path, decisions_path],
            roc_figure,
            (metrics, oof, bench),
        ),
        (
            "fig_score_distribution_by_class.png",
            [metrics_path, root / oof_path, decisions_path],
            distribution_figure,
            (metrics, oof, bench),
        ),
        (
            "fig_candidate_comparison.png",
            [root / comparison_path],
            comparison_figure,
            (pd.read_csv(root / comparison_path),),
        ),
        (
            "fig_oracle_frontier.png",
            [root / frontier_path, metrics_path],
            frontier_figure,
            (pd.read_csv(root / frontier_path), metrics),
        ),
    ]
    rows = []
    for name, sources, draw, args in plans:
        target = output / name
        draw(*args, target)
        rows.append(
            {
                "figure": rel(target),
                "sha256": sha256_file(target),
                "sources": ";".join(f"{rel(s)}={sha256_file(s)}" for s in sources),
            }
        )
    manifest = pd.DataFrame(rows)
    with (output / "figure_manifest.csv").open(
        "x", encoding="utf-8", newline=""
    ) as handle:
        manifest.to_csv(handle, index=False, lineterminator="\n")
    return manifest


def main() -> None:
    """Render the APP-01 figures from the command line."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", choices=sorted(RELEASES), default=LATEST)
    args = parser.parse_args()
    figures = make_figures(args.root.resolve(), args.metrics, args.output, args.release)
    print(figures.to_string())


if __name__ == "__main__":
    main()
