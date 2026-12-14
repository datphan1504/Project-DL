"""Paired bootstrap comparison of aspect-ratio shortcut reliance across cells.

All four 2x2 resize/augmentation configurations are evaluated on the same 225
benchmark ``NORMAL`` groups. Resampling those shared groups jointly cancels
between-case variance when comparing Cliff's delta (FP vs TN aspect ratio) and
Spearman correlation between aspect ratio and predicted pneumonia probability.

Usage:
    python scripts/paired_shortcut_reliance.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS = Path("notebooks/results_v4")
CANONICAL_MANIFEST = Path("artifacts/data/manifest.csv")
NAMES = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
LAB = {
    "resnet18": "letterbox+nhẹ",
    "stretch_nhe": "stretch+nhẹ",
    "augment_manh": "letterbox+mạnh",
    "stretch_manh": "stretch+mạnh",
}


def load_group_aspect(
    manifest_path: Path | None = None, results_dir: Path = RESULTS
) -> pd.Series:
    """Compute median width-to-height aspect ratio per group from a manifest.

    Args:
        manifest_path: Optional explicit manifest CSV path.
        results_dir: Directory checked for ``manifest_fold0.csv`` first.

    Returns:
        Series indexed by ``group_id`` containing median group aspect ratio.
    """
    if manifest_path is not None:
        source = manifest_path
    elif (results_dir / "manifest_fold0.csv").is_file():
        source = results_dir / "manifest_fold0.csv"
    else:
        source = CANONICAL_MANIFEST

    manifest = pd.read_csv(source)
    if "aspect" not in manifest.columns:
        if {"width", "height"}.issubset(manifest.columns):
            manifest = manifest.copy()
            manifest["aspect"] = manifest["width"] / manifest["height"]
        else:
            raise ValueError(f"Manifest {source} lacks aspect or width/height columns")
    return manifest.groupby("group_id")["aspect"].median()


def cliffs_delta_fp_vs_tn(
    indices: np.ndarray, predictions: np.ndarray, aspect: np.ndarray
) -> float:
    """Compute Cliff's delta between FP and TN aspect ratios on ``indices``.

    Args:
        indices: Sample indices into the benchmark NORMAL subset.
        predictions: Hard binary predictions for every group.
        aspect: Group-level aspect ratios aligned with ``predictions``.

    Returns:
        Cliff's delta in ``[-1, 1]``, or ``NaN`` when either cell has <3 items.
    """
    fp_idx = indices[predictions[indices] == 1]
    tn_idx = indices[predictions[indices] == 0]
    fp, tn = aspect[fp_idx], aspect[tn_idx]
    if len(fp) < 3 or len(tn) < 3:
        return float("nan")
    diff = fp[:, None] - tn[None, :]
    return float((diff > 0).mean() - (diff < 0).mean())


def run_paired_reliance(
    results_dir: Path = RESULTS,
    manifest_path: Path | None = None,
    reps: int = 5000,
) -> pd.DataFrame:
    """Run paired bootstrap comparisons of shortcut reliance across 2x2 cells.

    Args:
        results_dir: Directory holding ``predictions_known_benchmark_*_groups.csv``.
        manifest_path: Optional manifest path providing group aspect ratios.
        reps: Number of paired bootstrap replicates.

    Returns:
        DataFrame of paired Cliff's delta and Spearman correlation differences.
    """
    aspect_series = load_group_aspect(manifest_path, results_dir)
    frames: Dict[str, pd.DataFrame] = {
        name: pd.read_csv(
            results_dir / f"predictions_known_benchmark_{name}_groups.csv"
        )
        .set_index("group_id")
        .sort_index()
        for name in NAMES
    }
    base = frames[NAMES[0]]
    aspect = aspect_series.reindex(base.index)
    if aspect.isna().any():
        raise ValueError("Missing aspect ratio for one or more benchmark groups")

    labels = base["label"].to_numpy()
    normal = np.where(labels == 0)[0]
    aspect_arr = aspect.to_numpy(dtype=float)
    preds = {name: frames[name]["pred"].to_numpy() for name in NAMES}

    obs = {
        name: cliffs_delta_fp_vs_tn(normal, preds[name], aspect_arr) for name in NAMES
    }
    rng = np.random.default_rng(42)
    draws: Dict[str, list[float]] = {name: [] for name in NAMES}
    for _ in range(reps):
        idx = rng.choice(normal, len(normal), replace=True)
        for name in NAMES:
            draws[name].append(cliffs_delta_fp_vs_tn(idx, preds[name], aspect_arr))
    draw_arrays = {
        name: np.asarray(values, dtype=float) for name, values in draws.items()
    }

    rows = []
    comparisons = [
        ("resnet18", "stretch_nhe", "cùng nhẹ:  letterbox → stretch"),
        ("augment_manh", "stretch_manh", "cùng mạnh: letterbox → stretch"),
        ("resnet18", "augment_manh", "cùng letterbox: nhẹ → mạnh"),
        ("stretch_nhe", "stretch_manh", "cùng stretch:   nhẹ → mạnh"),
        ("resnet18", "stretch_manh", "baseline → cấu hình bền nhất"),
    ]
    for baseline, variant, desc in comparisons:
        diff = draw_arrays[variant] - draw_arrays[baseline]
        diff = diff[np.isfinite(diff)]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        pvalue = float(2.0 * min((diff >= 0).mean(), (diff <= 0).mean()))
        rows.append(
            {
                "comparison": desc,
                "baseline": baseline,
                "variant": variant,
                "delta_baseline": obs[baseline],
                "delta_variant": obs[variant],
                "delta_diff": obs[variant] - obs[baseline],
                "ci_low": float(lo),
                "ci_high": float(hi),
                "p_two_sided": pvalue,
            }
        )

    probs = {name: frames[name]["p_pneumonia"].to_numpy(dtype=float) for name in NAMES}
    rho_obs = {
        name: float(spearmanr(aspect_arr[normal], probs[name][normal])[0])
        for name in NAMES
    }
    rho_draws: Dict[str, list[float]] = {name: [] for name in NAMES}
    rng = np.random.default_rng(7)
    for _ in range(reps):
        idx = rng.choice(normal, len(normal), replace=True)
        if len(np.unique(aspect_arr[idx])) < 3:
            continue
        for name in NAMES:
            rho_draws[name].append(
                float(spearmanr(aspect_arr[idx], probs[name][idx])[0])
            )
    rho_arrays = {
        name: np.asarray(values, dtype=float) for name, values in rho_draws.items()
    }
    for baseline, variant, desc in [
        ("resnet18", "stretch_nhe", "cùng nhẹ:  letterbox → stretch"),
        ("augment_manh", "stretch_manh", "cùng mạnh: letterbox → stretch"),
        ("resnet18", "stretch_manh", "baseline → cấu hình bền nhất"),
    ]:
        diff = rho_arrays[variant] - rho_arrays[baseline]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        pvalue = float(2.0 * min((diff >= 0).mean(), (diff <= 0).mean()))
        rows.append(
            {
                "comparison": "Spearman: " + desc,
                "baseline": baseline,
                "variant": variant,
                "delta_baseline": rho_obs[baseline],
                "delta_variant": rho_obs[variant],
                "delta_diff": rho_obs[variant] - rho_obs[baseline],
                "ci_low": float(lo),
                "ci_high": float(hi),
                "p_two_sided": pvalue,
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for paired aspect-ratio shortcut reliance tests.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "results_paired_shortcut_reliance.csv",
    )
    args = parser.parse_args(argv)

    frame = run_paired_reliance(args.results_dir, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(frame.to_string(index=False))
    print(f"\n→ {args.output.name}")


if __name__ == "__main__":
    main()
