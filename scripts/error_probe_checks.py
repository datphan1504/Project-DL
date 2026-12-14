"""Test whether the hard-NORMAL axis survives removing the disease boundary.

Two checks separate linear classifier tautology from genuine latent structure:
(1) projecting out the classifier's own disease direction ``w_1 - w_0`` before
probing FP vs TN, and (2) cross-model error prediction (predicting model B's
false positives from model A's frozen features), plus a permutation null for
direction alignment cosine similarity.

Usage:
    python scripts/error_probe_checks.py
    python scripts/error_probe_checks.py --verify-frozen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.compression import resize_for_cache  # noqa: E402

RESULTS = Path("notebooks/results_v4")
CANONICAL_MANIFEST = Path("artifacts/data/manifest.csv")
ROOTS = [Path("../chest_xray"), Path("data/raw/chest_xray")]
CONFIGS = {"resnet18": "letterbox", "stretch_manh": "stretch"}
LABEL = {"resnet18": "B0", "stretch_manh": "B1"}
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED, PERMUTATIONS = 42, 2000


def load_model(name: str, results_dir: Path = RESULTS) -> nn.Module:
    """Rebuild a frozen fold-0 ResNet18 checkpoint on CPU.

    Args:
        name: Experiment name.
        results_dir: Directory containing ``<name>_fold0.pth``.

    Returns:
        The restored model in evaluation mode.
    """
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(
        torch.load(
            results_dir / f"{name}_fold0.pth", map_location="cpu", weights_only=True
        )
    )
    return model.eval()


@torch.no_grad()
def penultimate(model: nn.Module, cache: np.ndarray, batch: int = 64) -> np.ndarray:
    """Extract 512-dimensional pooled penultimate features feeding ``model.fc``.

    Args:
        model: Frozen ResNet18 network.
        cache: Grayscale ``uint8`` array shaped ``(n, 224, 224)``.
        batch: Inference batch size.

    Returns:
        Feature matrix shaped ``(n, 512)``.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(cache), batch):
        chunk = torch.from_numpy(cache[start : start + batch]).float() / 255.0
        chunk = (chunk.unsqueeze(1).repeat(1, 3, 1, 1) - mean) / std
        stem = model.maxpool(model.relu(model.bn1(model.conv1(chunk))))
        deep = model.layer4(model.layer3(model.layer2(model.layer1(stem))))
        out.append(model.avgpool(deep).flatten(1).cpu())
    return torch.cat(out).numpy()


def grouped_auc(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: int = 5
) -> float:
    """Compute grouped out-of-fold ROC-AUC of a linear probe.

    Args:
        x: Feature matrix.
        y: Binary target.
        groups: Grouping key preventing cross-fold leakage.
        splits: Number of folds.

    Returns:
        Out-of-fold ROC-AUC, or ``NaN`` when a class has fewer than ``splits`` items.
    """
    counts = np.bincount(y.astype(int))
    if len(counts) < 2 or min(counts) < splits:
        return float("nan")
    predictions = np.zeros(len(y), dtype=float)
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    for train, test in splitter.split(x, y, groups):
        probe = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)
        )
        probe.fit(x[train], y[train])
        predictions[test] = probe.predict_proba(x[test])[:, 1]
    return float(roc_auc_score(y, predictions))


def residualise(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Project out the component of every row of ``x`` along ``direction``.

    Args:
        x: Feature matrix shaped ``(n, d)``.
        direction: Non-zero vector shaped ``(d,)`` to remove.

    Returns:
        Residual feature matrix orthogonal to ``direction``.
    """
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero norm")
    unit = direction / norm
    return x - np.outer(x @ unit, unit)


def direction_alignment_null(
    observed_cosine: float,
    dimension: int,
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Compute a two-sided random-direction null distribution for cosine alignment.

    Args:
        observed_cosine: Observed cosine between domain and disease directions.
        dimension: Embedding dimension.
        permutations: Number of isotropic random draws.
        seed: Random seed.

    Returns:
        Mapping with ``cosine``, ``null_mean``, ``null_sd`` and ``p_two_sided``.
    """
    rng = np.random.default_rng(seed)
    reference = np.zeros(dimension, dtype=float)
    reference[0] = 1.0
    draws = rng.normal(size=(permutations, dimension))
    norms = np.linalg.norm(draws, axis=1)
    nulls = (draws @ reference) / np.maximum(norms, 1e-12)
    pvalue = float((np.abs(nulls) >= abs(observed_cosine)).mean())
    return {
        "cosine": float(observed_cosine),
        "null_mean": float(nulls.mean()),
        "null_sd": float(nulls.std()),
        "p_two_sided": pvalue,
    }


def load_manifest(results_dir: Path = RESULTS) -> pd.DataFrame:
    """Load manifest normalized to path, group_id, class_id, and split_original.

    Args:
        results_dir: Directory checked for ``manifest_fold0.csv`` first.

    Returns:
        Normalized manifest DataFrame.
    """
    source = (
        results_dir / "manifest_fold0.csv"
        if (results_dir / "manifest_fold0.csv").is_file()
        else CANONICAL_MANIFEST
    )
    frame = pd.read_csv(source)
    if "relative_path" in frame.columns and "path" not in frame.columns:
        frame = frame.rename(
            columns={
                "relative_path": "path",
                "label": "class_id",
                "original_split": "split_original",
            }
        )
    return frame


def verify_frozen(results_dir: Path = RESULTS) -> None:
    """Print saved error-probe checks and direction-alignment null tables.

    Args:
        results_dir: Directory containing frozen XAI-03 CSV outputs.
    """
    checks = pd.read_csv(results_dir / "results_error_probe_checks.csv")
    null_table = pd.read_csv(results_dir / "results_direction_alignment_null.csv")
    print("ERROR PROBE CHECKS:")
    print(checks.to_string(index=False))
    print("\nDIRECTION ALIGNMENT NULL:")
    print(null_table.to_string(index=False))


def main(argv: Sequence[str] | None = None) -> None:
    """Run error-probe independence checks or verify frozen CSV outputs.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--root-dir", type=Path, default=None)
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_frozen:
        verify_frozen(args.results_dir)
        return

    roots = [args.root_dir] if args.root_dir is not None else ROOTS
    root = next((p for p in roots if p is not None and p.is_dir()), None)
    if root is None:
        raise SystemExit(f"Không tìm thấy dataset trong {roots}")

    manifest = load_manifest(args.results_dir)
    benchmark = manifest[manifest["split_original"] == "test"].reset_index(drop=True)
    paths = [root / str(p).split("chest_xray/")[-1] for p in benchmark["path"]]

    features: Dict[str, pd.DataFrame] = {}
    directions: Dict[str, np.ndarray] = {}
    for name, mode in CONFIGS.items():
        resized_list = []
        for path in paths:
            with Image.open(path) as img:
                resized_list.append(resize_for_cache(img, 224, mode))
        cache = np.stack(resized_list)
        model = load_model(name, args.results_dir)
        pooled = penultimate(model, cache)
        frame = pd.DataFrame(pooled)
        frame["group_id"] = benchmark["group_id"].to_numpy()
        frame["class_id"] = benchmark["class_id"].to_numpy()
        features[name] = frame.groupby(["group_id", "class_id"]).mean().reset_index()
        head = model.fc.weight.detach().numpy()
        directions[name] = head[1] - head[0]
        del cache, pooled

    errors = {}
    for name in CONFIGS:
        predictions = pd.read_csv(
            args.results_dir / f"predictions_known_benchmark_{name}_groups.csv"
        )
        errors[name] = predictions[predictions["label"] == 0].set_index("group_id")

    rows = []
    for source in CONFIGS:
        block = features[source]
        normal = (block["class_id"] == 0).to_numpy()
        x = block.iloc[:, 2:].to_numpy()[normal]
        groups = block["group_id"].to_numpy()[normal]
        x_residual = residualise(x, directions[source])
        for target in CONFIGS:
            y = errors[target].loc[groups, "pred"].to_numpy()
            plain = grouped_auc(x, y, groups)
            stripped = grouped_auc(x_residual, y, groups)
            rows.append(
                {
                    "embedding": source,
                    "errors_of": target,
                    "same_model": source == target,
                    "auc_raw": plain,
                    "auc_residualised": stripped,
                    "n": int(len(y)),
                    "n_fp": int(y.sum()),
                }
            )

    alignment = []
    rng = np.random.default_rng(SEED)
    stored = pd.read_csv(args.results_dir / "results_direction_alignment.csv")
    for name in CONFIGS:
        block = features[name]
        normal = (block["class_id"] == 0).to_numpy()
        x = block.iloc[:, 2:].to_numpy()[normal]
        scaler = StandardScaler().fit(x)
        disease = directions[name] * scaler.scale_

        nulls = []
        for _ in range(PERMUTATIONS):
            random_direction = rng.normal(size=disease.shape)
            nulls.append(
                float(
                    np.dot(random_direction, disease)
                    / (np.linalg.norm(random_direction) * np.linalg.norm(disease))
                )
            )
        null_arr = np.asarray(nulls, dtype=float)
        observed = float(stored.loc[stored["experiment"] == name, "cosine"].iloc[0])
        pvalue = float((np.abs(null_arr) >= abs(observed)).mean())
        alignment.append(
            {
                "experiment": name,
                "cosine": observed,
                "null_mean": float(null_arr.mean()),
                "null_sd": float(null_arr.std()),
                "p_two_sided": pvalue,
            }
        )

    pd.DataFrame(rows).to_csv(
        args.results_dir / "results_error_probe_checks.csv", index=False
    )
    pd.DataFrame(alignment).to_csv(
        args.results_dir / "results_direction_alignment_null.csv", index=False
    )
    print("→ results_error_probe_checks.csv")
    print("→ results_direction_alignment_null.csv")


if __name__ == "__main__":
    main()
