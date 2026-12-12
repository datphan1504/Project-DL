"""Auditable group OOF exports and the benchmark gate for RES-02.

Notebook generators embed this module so Kaggle needs no local package import.
No function in this module reads benchmark data.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def validate_group_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate one prediction per group without silently removing rows.

    Args:
        frame: Predictions with group_id, label and p_pneumonia columns.

    Returns:
        A copy indexed and sorted by group_id.

    Raises:
        ValueError: If identifiers, labels or probabilities are invalid.
    """
    required = {"group_id", "label", "p_pneumonia"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Missing or empty group predictions")
    if frame[list(required)].isna().any().any():
        raise ValueError("Null group predictions")
    if frame["group_id"].duplicated().any():
        raise ValueError("Duplicate group_id")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be binary")
    probs = frame["p_pneumonia"].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return frame.copy().set_index("group_id").sort_index()


def pool_oof_runs(
    runs: Sequence[Mapping[str, Any]], expected_folds: Sequence[int]
) -> pd.DataFrame:
    """Pool validation images while preserving each group's held-out fold.

    Args:
        runs: Fold results containing val_groups, val_labels and val_probs.
        expected_folds: Exact fold IDs required for this run mode.

    Returns:
        One row per group with label, probability, fold and experiment.

    Raises:
        ValueError: If folds are missing, repeated, or leak groups or labels.
    """
    folds = [run["fold"] for run in runs]
    if not folds or len(set(folds)) != len(folds):
        raise ValueError("Missing or duplicate folds")
    if set(folds) != set(expected_folds):
        raise ValueError("OOF does not contain exactly the required folds")
    if len({run["experiment"] for run in runs}) != 1:
        raise ValueError("Pool one experiment at a time")
    images = pd.concat(
        [
            pd.DataFrame(
                {
                    "group_id": run["val_groups"],
                    "label": run["val_labels"],
                    "p_pneumonia": run["val_probs"],
                    "fold": run["fold"],
                    "experiment": run["experiment"],
                }
            )
            for run in runs
        ],
        ignore_index=True,
    )
    # Validate image probabilities before averaging could conceal bad inputs.
    validate_group_predictions(images.assign(group_id=np.arange(len(images))))
    if images["group_id"].isna().any():
        raise ValueError("Null group_id")
    counts = images.groupby("group_id")[["label", "fold"]].nunique()
    if (counts != 1).any().any():
        raise ValueError("A group crosses folds or has conflicting labels")
    pooled = images.groupby("group_id", as_index=False).agg(
        label=("label", "first"),
        p_pneumonia=("p_pneumonia", "mean"),
        fold=("fold", "first"),
        experiment=("experiment", "first"),
    )
    validate_group_predictions(pooled)
    return pooled


def align_oof_members(members: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Align ensemble members only when group coverage and labels match.

    Args:
        members: Named group prediction frames from frozen OOF runs.

    Returns:
        Frame indexed by group_id with labels and named probability columns.

    Raises:
        ValueError: If any member is missing groups or disagrees on labels.
    """
    table = None
    for name, frame in members.items():
        indexed = validate_group_predictions(frame)
        if table is None:
            table = indexed[["label"]].copy()
        elif not table.index.equals(indexed.index):
            raise ValueError(f"OOF group coverage differs for {name}")
        elif not np.array_equal(table["label"], indexed["label"]):
            raise ValueError(f"OOF labels differ for {name}")
        table[name] = indexed["p_pneumonia"]
    if table is None:
        raise ValueError("No OOF members")
    return table


def c2_upstream_gate(candidates: pd.DataFrame, full_run: bool) -> dict[str, Any]:
    """Select a preregistered ensemble on OOF, keeping E0 on an exact tie.

    Args:
        candidates: E0/E1/E2 metrics computed on identical complete OOF groups.
        full_run: Whether all five folds were trained in full mode.

    Returns:
        JSON-compatible decision including the frozen threshold and gate state.

    Raises:
        ValueError: If candidate metrics or the preregistered set are invalid.
    """
    names = ["E0 R_v4+D", "E1 R_v6+D", "E2 R_v4+R_v6+D"]
    columns = ["specificity", "hsas_97", "nll", "threshold", "n_members"]
    if (
        len(candidates) != 3
        or set(candidates["ensemble"]) != set(names)
        or not np.isfinite(candidates[columns].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Expected finite OOF metrics for exactly E0, E1, E2")
    for column in ["specificity", "hsas_97", "threshold"]:
        if not candidates[column].between(0, 1).all():
            raise ValueError(f"Invalid {column}")
    if (candidates["nll"] < 0).any():
        raise ValueError("Invalid NLL")
    top = candidates[
        candidates["specificity"].max() - candidates["specificity"] < 0.005
    ]
    top = top[top["hsas_97"].max() - top["hsas_97"] < 0.002]
    winner = (
        top.assign(
            priority=top["ensemble"].map({name: i for i, name in enumerate(names)})
        )
        .sort_values(["nll", "n_members", "priority"])
        .iloc[0]
    )
    improved = winner["ensemble"] != names[0]
    return {
        "winner": str(winner["ensemble"]),
        "threshold": float(winner["threshold"]),
        "full_run": bool(full_run),
        "open_benchmark": bool(full_run and improved),
        "reason": (
            "incomplete_or_smoke_run"
            if not full_run
            else "challenger_wins_oof" if improved else "E0_wins_oof"
        ),
        "selection_rule": "specificity(0.005) -> HSAS(0.002) -> NLL -> members -> E0",
    }
