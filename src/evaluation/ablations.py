"""Source-only decisions for RES-03 intervention and null studies."""

from typing import Any

import numpy as np
import pandas as pd


def development_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    """Restrict image access to development before constructing file paths.

    Args:
        manifest: Image manifest with group_id, path and split columns.

    Returns:
        Train/val rows only, with no group shared with an excluded split.

    Raises:
        ValueError: If development rows are absent or groups cross boundaries.
    """
    required = ["group_id", "path", "split"]
    if manifest[required].isna().any().any():
        raise ValueError("Manifest contains null identifiers or splits")
    keep = manifest["split"].isin(["train", "val"])
    frame = manifest.loc[keep].copy()
    if frame.empty or set(frame["group_id"]) & set(manifest.loc[~keep, "group_id"]):
        raise ValueError("Missing development rows or development/benchmark overlap")
    return frame


def heldout_cascade(
    stage_one: np.ndarray,
    verifier: np.ndarray,
    assignment: np.ndarray,
    gates: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Score each held-out group with its fold gate, never a pooled gate.

    Args:
        stage_one: Frozen first-stage probabilities.
        verifier: Held-out scores; NaN allowed only below the fold's gate.
        assignment: Held-out fold for each group.
        gates: Threshold learned outside each held-out fold.

    Returns:
        Cascade scores and the corresponding per-group gates.

    Raises:
        ValueError: If fold coverage, gates or required scores are invalid.
    """
    if (
        not (stage_one.shape == verifier.shape == assignment.shape)
        or set(assignment) != set(gates)
        or not np.isfinite(stage_one).all()
        or not np.isfinite(list(gates.values())).all()
        or any(not 0 <= gate <= 1 for gate in gates.values())
        or ((stage_one < 0) | (stage_one > 1)).any()
    ):
        raise ValueError("Invalid cascade inputs or incomplete fold coverage")
    score = np.empty(len(stage_one))
    thresholds = np.empty(len(stage_one))
    for fold, gate in gates.items():
        inside = assignment == fold
        passed = stage_one[inside] >= gate
        required = verifier[inside][passed]
        if not np.isfinite(required).all() or ((required < 0) | (required > 1)).any():
            raise ValueError(
                "Missing or invalid held-out verifier score above fold gate"
            )
        values = np.where(passed, verifier[inside], 0.0)
        score[inside] = np.where(
            passed,
            0.5 + 0.5 * values,
            0.5 * stage_one[inside] / max(gate, 1e-9),
        )
        thresholds[inside] = gate
    return score, thresholds


def stage_b_epoch(history: pd.DataFrame, margin: float = 0.005) -> int:
    """Replay the historical specificity/NLL rule, retaining epoch zero on ties.

    Args:
        history: Ordered validation metrics including the untouched checkpoint.
        margin: Specificity tie band used by the source v5 experiment.

    Returns:
        Selected epoch without consulting benchmark metrics.

    Raises:
        ValueError: If epochs or selection metrics are invalid.
    """
    metrics = history[["epoch", "specificity", "nll"]]
    if (
        metrics.empty
        or not np.isfinite(metrics.to_numpy(dtype=float)).all()
        or metrics["epoch"].tolist() != list(range(len(metrics)))
        or not metrics["specificity"].between(0, 1).all()
        or (metrics["nll"] < 0).any()
    ):
        raise ValueError(
            "Expected consecutive epochs starting at zero and valid metrics"
        )
    best = metrics.iloc[0]
    for _, candidate in metrics.iloc[1:].iterrows():
        gap = candidate["specificity"] - best["specificity"]
        if gap > margin or (
            abs(gap) <= margin and candidate["nll"] < best["nll"] - 1e-9
        ):
            best = candidate
    return int(best["epoch"])


def c3_source_gate(table: pd.DataFrame, full_oof: bool) -> dict[str, Any]:
    """Apply the preregistered single-encoder OOF gate, failing closed.

    Args:
        table: Baseline and V1/V2/V3 source OOF operating metrics.
        full_oof: Whether complete five-fold source predictions were verified.

    Returns:
        Auditable decision; dual features alone cannot authorize the next stage.

    Raises:
        ValueError: If the candidate set or metrics are invalid.
    """
    expected = {"R+D (Stage 1)", "V1_all", "V2_rsna", "V3_dual"}
    columns = ["specificity", "sensitivity", "hsas_97", "threshold"]
    if (
        len(table) != 4
        or set(table["verifier"]) != expected
        or not np.isfinite(table[columns].to_numpy(dtype=float)).all()
        or not table[columns].apply(lambda col: col.between(0, 1)).all().all()
    ):
        raise ValueError("Expected finite source OOF metrics for baseline and V1/V2/V3")
    indexed = table.set_index("verifier")
    baseline = indexed.loc["R+D (Stage 1)"]
    gains = indexed.loc[["V1_all", "V2_rsna"]]
    eligible = gains[
        (
            (gains["specificity"] - baseline["specificity"] >= 0.005)
            | (gains["hsas_97"] - baseline["hsas_97"] >= 0.01)
        )
        & (gains["sensitivity"] >= 0.97)
    ]
    passed = bool(full_oof and not eligible.empty)
    return {
        "full_oof_verified": bool(full_oof),
        "eligible_verifiers": eligible.index.tolist(),
        "go_partial_finetune": passed,
        # A GO proposes another source study; it never authorizes benchmark IO.
        "open_benchmark": False,
        "benchmark_loaded": False,
        "reason": (
            "incomplete_oof"
            if not full_oof
            else "source_gain_passed" if passed else "insufficient_source_gain"
        ),
        "rule": "V1/V2: sensitivity >= .97 and (delta spec >= .005 or HSAS >= .01)",
        "delta_specificity": (gains["specificity"] - baseline["specificity"]).to_dict(),
        "delta_hsas_97": (gains["hsas_97"] - baseline["hsas_97"]).to_dict(),
    }
