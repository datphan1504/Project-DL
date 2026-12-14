"""Phase 2A.2 — multivariable nuisance-only domain classifiers and overlap.

Fits nuisance-only classifiers separately inside each class using grouped
cross-validation so no group appears on both sides of a split, and quantifies
positivity overlap along the pre-registered nuisance propensity vector.

Usage:
    python scripts/nuisance_domain_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.nuisance_features import (  # noqa: E402
    ALL_FEATURES,
    propensity_overlap,
)

RESULTS = Path("notebooks/results_v4")
CONFIGS = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
SEED = 42


def cross_validated_auc(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model: Callable[[], Any],
    splits: int = 5,
) -> Tuple[float, List[float]]:
    """Compute out-of-fold ROC-AUC under grouped stratified cross-validation.

    Args:
        x: Feature matrix.
        y: Binary target.
        groups: Grouping key preventing leakage across folds.
        model: Estimator factory returning a fresh classifier.
        splits: Number of folds.

    Returns:
        Tuple of ``(out_of_fold_auc, per_fold_aucs)``.
    """
    predictions = np.zeros(len(y), dtype=float)
    per_fold: List[float] = []
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    for train_index, test_index in splitter.split(x, y, groups):
        estimator = model()
        estimator.fit(x[train_index], y[train_index])
        scores = estimator.predict_proba(x[test_index])[:, 1]
        predictions[test_index] = scores
        per_fold.append(float(roc_auc_score(y[test_index], scores)))
    return float(roc_auc_score(y, predictions)), per_fold


def main() -> None:
    """Fit grouped nuisance domain models and measure positivity overlap."""
    features = pd.read_csv(RESULTS / "nuisance_feature_manifest.csv")
    grouped = features.groupby(
        ["group_id", "class_id", "split_original"], as_index=False
    )[ALL_FEATURES].median()
    grouped["is_benchmark"] = (grouped["split_original"] == "test").astype(int)

    factories: dict[str, Callable[[], Any]] = {
        "logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)
        ),
        "boosting": lambda: HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, random_state=SEED
        ),
    }

    rows = []
    print("PHÂN LOẠI MIỀN CHỈ TỪ ĐẶC TRƯNG THU NHẬN (không thấy phổi)\n")
    print(f"{'lớp':<12} {'mô hình':<10} {'AUC OOF':>9} {'theo fold':>28}")
    print("-" * 62)
    for class_id, class_name in ((0, "NORMAL"), (1, "PNEUMONIA")):
        block = grouped[grouped["class_id"] == class_id]
        x = block[ALL_FEATURES].to_numpy()
        y = block["is_benchmark"].to_numpy()
        groups = block["group_id"].to_numpy()
        for model_name, factory in factories.items():
            auc, per_fold = cross_validated_auc(x, y, groups, factory)
            spread = " ".join(f"{v:.3f}" for v in per_fold)
            print(f"{class_name:<12} {model_name:<10} {auc:>9.4f}   {spread}")
            rows.append(
                {
                    "target": "domain",
                    "class": class_name,
                    "model": model_name,
                    "auc_oof": auc,
                    "n": int(len(y)),
                    "n_positive": int(y.sum()),
                }
            )

    print("\n\nĐỘ CHỒNG LẤN POSITIVITY THEO VECTOR ĐẶC TRƯNG NHIỄU\n")
    development = grouped[grouped["is_benchmark"] == 0]
    dev_overlap = propensity_overlap(
        development[ALL_FEATURES].to_numpy(),
        development["class_id"].to_numpy(),
        development["group_id"].to_numpy(),
        seed=SEED,
    )
    normal_block = grouped[grouped["class_id"] == 0]
    normal_overlap = propensity_overlap(
        normal_block[ALL_FEATURES].to_numpy(),
        normal_block["is_benchmark"].to_numpy(),
        normal_block["group_id"].to_numpy(),
        seed=SEED,
    )
    dev_band = dev_overlap["band_overlap_fraction"]
    dev_gap = dev_overlap["median_logit_gap"]
    norm_common = normal_overlap["common_range_fraction"]
    norm_gap = normal_overlap["median_logit_gap"]
    print(
        f"  Lớp trong development: chồng lấn {dev_band:.1%} "
        f"(Δlogit = {dev_gap:.2f})"
    )
    print(
        f"  Miền trong NORMAL:     chồng lấn {norm_common:.1%} "
        f"(Δlogit = {norm_gap:.2f})"
    )

    print("\n\nDỰ ĐOÁN FALSE POSITIVE trong riêng benchmark NORMAL\n")
    benchmark_normal = grouped[
        (grouped["class_id"] == 0) & (grouped["is_benchmark"] == 1)
    ]
    for name in CONFIGS:
        predictions = pd.read_csv(
            RESULTS / f"predictions_known_benchmark_{name}_groups.csv"
        )
        predictions = predictions[predictions["label"] == 0].set_index("group_id")
        target = predictions.loc[benchmark_normal["group_id"], "pred"].to_numpy()
        x = benchmark_normal[ALL_FEATURES].to_numpy()
        groups = benchmark_normal["group_id"].to_numpy()
        for model_name, factory in factories.items():
            auc, _ = cross_validated_auc(x, target, groups, factory)
            print(f"{name:<16} {model_name:<10} {auc:>9.4f}")
            rows.append(
                {
                    "target": "false_positive",
                    "class": name,
                    "model": model_name,
                    "auc_oof": auc,
                    "n": int(len(target)),
                    "n_positive": int(target.sum()),
                }
            )

    pd.DataFrame(rows).to_csv(
        RESULTS / "results_multivariable_domain_models.csv", index=False
    )
    print("\n→ results_multivariable_domain_models.csv")


if __name__ == "__main__":
    main()
