"""Match development groups on log aspect ratio and audit score rankings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score


def _match(groups: pd.DataFrame, caliper_sd: float) -> pd.DataFrame:
    negative = groups.loc[groups["label"].eq(0), "log_aspect"]
    positive = groups.loc[groups["label"].eq(1), "log_aspect"]
    if min(len(negative), len(positive)) < 2:
        raise ValueError("Need at least two development groups in each class.")
    spread = ((negative.var() + positive.var()) / 2) ** 0.5
    caliper = caliper_sd * spread
    distances = abs(
        negative.to_numpy()[:, None] - positive.to_numpy()[None, :]
    )
    in_caliper = distances <= caliper
    penalty = (distances.max() + 1) * (min(distances.shape) + 1)
    row, column = linear_sum_assignment(distances + penalty * ~in_caliper)
    keep = in_caliper[row, column]
    return pd.DataFrame(
        {
            "normal_group": negative.index[row[keep]],
            "pneumonia_group": positive.index[column[keep]],
            "log_aspect_distance": distances[row[keep], column[keep]],
        }
    )


def main() -> None:
    """Match groups and optionally evaluate existing development scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/data/manifest.csv")
    )
    parser.add_argument("--caliper-sd", type=float, default=0.2)
    parser.add_argument(
        "--predictions", type=Path, help="group_id,p_pneumonia"
    )
    parser.add_argument(
        "--output", type=Path, help="Optional matched pairs CSV"
    )
    args = parser.parse_args()
    if not np.isfinite(args.caliper_sd) or args.caliper_sd < 0:
        parser.error("--caliper-sd must be finite and nonnegative.")
    manifest = pd.read_csv(args.manifest)
    dev = manifest.loc[
        manifest["original_split"].isin(("train", "val"))
    ].copy()
    dimensions = dev[["width", "height"]].to_numpy()
    if not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        parser.error(
            "Development image dimensions must be finite and positive."
        )
    dev["log_aspect"] = np.log(dev["width"] / dev["height"])
    grouped = dev.groupby("group_id", sort=True)
    if grouped["label"].nunique().gt(1).any():
        parser.error("A development group has conflicting labels.")
    groups = grouped.agg(
        label=("label", "first"), log_aspect=("log_aspect", "median")
    )
    if args.predictions:
        predictions = pd.read_csv(args.predictions).set_index("group_id")
        scores = predictions["p_pneumonia"]
        if not scores.index.is_unique or not scores.between(0, 1).all():
            parser.error("Prediction IDs must be unique and scores in [0, 1].")
        groups = groups.join(scores, how="inner")

    pairs = _match(groups, args.caliper_sd)
    print(f"Matched pairs: {len(pairs)} from {len(groups)} development groups")
    if not pairs.empty:
        matched = groups.loc[
            pairs["normal_group"].tolist() + pairs["pneumonia_group"].tolist()
        ]
        for score in ("log_aspect", "p_pneumonia"):
            if score in groups:
                full_auc = roc_auc_score(groups["label"], groups[score])
                matched_auc = roc_auc_score(matched["label"], matched[score])
                print(f"{score}: AUC {full_auc:.4f} → {matched_auc:.4f}")
    if args.output is not None:
        pairs.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
