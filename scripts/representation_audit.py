"""Phase 2C — intermediate representation probing on frozen backbones.

Extracts global-average-pooled activations across ``layer1``..``layer4`` and
the penultimate representation of frozen ResNet18 models, fits group-stratified
linear probes to measure domain encoding across network depth, regresses onto
acquisition descriptors, and computes cosine alignment between the learned
domain direction and disease classification direction.

Usage:
    python scripts/representation_audit.py
    python scripts/representation_audit.py --verify-frozen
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.compression import resize_for_cache  # noqa: E402

RESULTS = Path("notebooks/results_v4")
CANONICAL_MANIFEST = Path("artifacts/data/manifest.csv")
ROOTS = [Path("../chest_xray"), Path("data/raw/chest_xray")]
CONFIGS = {"resnet18": "letterbox", "stretch_manh": "stretch"}
LABEL = {"resnet18": "B0 letterbox+nhẹ", "stretch_manh": "B1 stretch+mạnh"}
LAYERS = ("layer1", "layer2", "layer3", "layer4", "penultimate")
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42


def load_model(name: str, results_dir: Path = RESULTS) -> nn.Module:
    """Rebuild a frozen Baseline-v4 fold-0 checkpoint on CPU.

    Args:
        name: Experiment name whose fold-0 checkpoint is loaded.
        results_dir: Directory containing ``<name>_fold0.pth``.

    Returns:
        The restored ResNet18 model in evaluation mode.
    """
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = torch.load(
        results_dir / f"{name}_fold0.pth", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def embed(
    model: nn.Module, cache: np.ndarray, batch: int = 64
) -> Dict[str, np.ndarray]:
    """Extract global-average-pooled activations across ``layer1``..penultimate.

    Forward hooks are always released in a ``finally`` block so repeated calls
    across checkpoints never leak module hooks or activation tensors.

    Args:
        model: Frozen ResNet18 network.
        cache: Grayscale ``uint8`` array shaped ``(n, height, width)``.
        batch: Inference batch size.

    Returns:
        Mapping from layer name to ``(n, channels)`` numpy array.
    """
    captured: Dict[str, torch.Tensor] = {}
    handles = []

    def hook(layer_name: str):
        def store(
            _module: nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            captured[layer_name] = output.detach().mean(dim=(2, 3)).cpu()

        return store

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    gathered: Dict[str, list[torch.Tensor]] = {name: [] for name in LAYERS}
    try:
        for name in ("layer1", "layer2", "layer3", "layer4"):
            handles.append(getattr(model, name).register_forward_hook(hook(name)))

        for start in range(0, len(cache), batch):
            chunk = torch.from_numpy(cache[start : start + batch]).float() / 255.0
            chunk = chunk.unsqueeze(1).repeat(1, 3, 1, 1)
            chunk = (chunk - mean) / std
            stem = model.maxpool(model.relu(model.bn1(model.conv1(chunk))))
            deep = model.layer4(model.layer3(model.layer2(model.layer1(stem))))
            features = model.avgpool(deep).flatten(1)
            gathered["penultimate"].append(features.detach().cpu())
            for name in ("layer1", "layer2", "layer3", "layer4"):
                gathered[name].append(captured[name])
            captured.clear()
    finally:
        for handle in handles:
            handle.remove()

    return {name: torch.cat(values).numpy() for name, values in gathered.items()}


def probe_auc(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: int = 5
) -> float:
    """Compute grouped out-of-fold ROC-AUC of an L2 linear probe.

    Args:
        x: Feature matrix.
        y: Binary target.
        groups: Grouping key preventing cross-fold group leakage.
        splits: Number of folds.

    Returns:
        Out-of-fold ROC-AUC.
    """
    predictions = np.zeros(len(y), dtype=float)
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    for train, test in splitter.split(x, y, groups):
        probe = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)
        )
        probe.fit(x[train], y[train])
        predictions[test] = probe.predict_proba(x[test])[:, 1]
    return float(roc_auc_score(y, predictions))


def probe_r2(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: int = 5
) -> float:
    """Compute grouped out-of-fold R-squared of a Ridge regression probe.

    Args:
        x: Feature matrix.
        y: Continuous target.
        groups: Grouping key preventing cross-fold group leakage.
        splits: Number of folds.

    Returns:
        Out-of-fold R-squared.
    """
    predictions = np.zeros(len(y), dtype=float)
    for train, test in GroupKFold(n_splits=splits).split(x, y, groups):
        probe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        probe.fit(x[train], y[train])
        predictions[test] = probe.predict(x[test])
    return float(r2_score(y, predictions))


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
    """Print saved representation-probing and direction-alignment results.

    Args:
        results_dir: Directory containing frozen probing CSVs.
    """
    probes = pd.read_csv(results_dir / "results_representation_probes.csv")
    alignment = pd.read_csv(results_dir / "results_direction_alignment.csv")
    print("REPRESENTATION PROBES:")
    print(probes.to_string(index=False))
    print("\nDIRECTION ALIGNMENT:")
    print(alignment.to_string(index=False))


def main(argv: Sequence[str] | None = None) -> None:
    """Run intermediate representation probing or verify frozen CSV outputs.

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
    features = pd.read_csv(args.results_dir / "nuisance_feature_manifest.csv")
    paths = [root / str(p).split("chest_xray/")[-1] for p in manifest["path"]]

    rows, alignment_rows = [], []
    for name, mode in CONFIGS.items():
        print(f"--- {LABEL[name]} ---", flush=True)
        cache = np.zeros((len(paths), 224, 224), dtype=np.uint8)
        for position, path in enumerate(paths):
            with Image.open(path) as image:
                cache[position] = resize_for_cache(image, 224, mode)
        model = load_model(name, args.results_dir)
        embeddings = embed(model, cache)
        del cache

        frame = manifest[["group_id", "class_id", "split_original"]].copy()
        frame["is_benchmark"] = (frame["split_original"] == "test").astype(int)

        for layer in LAYERS:
            matrix = embeddings[layer]
            pooled = (
                pd.DataFrame(matrix)
                .groupby([frame["group_id"], frame["class_id"], frame["is_benchmark"]])
                .mean()
                .reset_index()
            )
            x = pooled.iloc[:, 3:].to_numpy()
            meta = pooled.iloc[:, :3]

            for class_id, class_name in ((0, "NORMAL"), (1, "PNEUMONIA")):
                mask = (meta["class_id"] == class_id).to_numpy()
                auc = probe_auc(
                    x[mask],
                    meta["is_benchmark"].to_numpy()[mask],
                    meta["group_id"].to_numpy()[mask],
                )
                rows.append(
                    {
                        "experiment": name,
                        "layer": layer,
                        "probe": f"domain_in_{class_name}",
                        "score": auc,
                        "metric": "auc",
                        "n": int(mask.sum()),
                    }
                )
                print(
                    f"  {layer:<12} domain trong {class_name:<10} AUC {auc:.4f}",
                    flush=True,
                )

        matrix = embeddings["penultimate"]
        pooled = (
            pd.DataFrame(matrix)
            .groupby([frame["group_id"], frame["class_id"], frame["is_benchmark"]])
            .mean()
            .reset_index()
        )
        x = pooled.iloc[:, 3:].to_numpy()
        meta = pooled.iloc[:, :3]
        acquisition = features.assign(
            megapixels=features["width"] * features["height"] / 1e6
        )
        nuisance = (
            acquisition.groupby("group_id")[
                [
                    "megapixels",
                    "noise_estimate",
                    "laplacian_variance",
                    "file_size_per_pixel",
                ]
            ]
            .median()
            .reindex(meta["group_id"])
        )
        for column in nuisance.columns:
            score = probe_r2(
                x, nuisance[column].to_numpy(), meta["group_id"].to_numpy()
            )
            rows.append(
                {
                    "experiment": name,
                    "layer": "penultimate",
                    "probe": f"nuisance_{column}",
                    "score": score,
                    "metric": "r2",
                    "n": int(len(x)),
                }
            )

        predictions = pd.read_csv(
            args.results_dir / f"predictions_known_benchmark_{name}_groups.csv"
        )
        predictions = predictions[predictions["label"] == 0].set_index("group_id")
        benchmark_normal = (
            (meta["class_id"] == 0) & (meta["is_benchmark"] == 1)
        ).to_numpy()
        target = predictions.loc[
            meta["group_id"].to_numpy()[benchmark_normal], "pred"
        ].to_numpy()
        auc = probe_auc(
            x[benchmark_normal],
            target,
            meta["group_id"].to_numpy()[benchmark_normal],
        )
        rows.append(
            {
                "experiment": name,
                "layer": "penultimate",
                "probe": "false_positive",
                "score": auc,
                "metric": "auc",
                "n": int(benchmark_normal.sum()),
            }
        )

        normal = (meta["class_id"] == 0).to_numpy()
        domain_probe = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)
        )
        domain_probe.fit(x[normal], meta["is_benchmark"].to_numpy()[normal])
        domain_direction = domain_probe[-1].coef_.ravel()
        head = model.fc.weight.detach().numpy()
        disease_direction = head[1] - head[0]
        cosine = float(
            np.dot(domain_direction, disease_direction)
            / (np.linalg.norm(domain_direction) * np.linalg.norm(disease_direction))
        )
        alignment_rows.append(
            {"experiment": name, "cosine": cosine, "abs_cosine": abs(cosine)}
        )
        del embeddings

    pd.DataFrame(rows).to_csv(
        args.results_dir / "results_representation_probes.csv", index=False
    )
    pd.DataFrame(alignment_rows).to_csv(
        args.results_dir / "results_direction_alignment.csv", index=False
    )
    print("→ results_representation_probes.csv")
    print("→ results_direction_alignment.csv")


if __name__ == "__main__":
    main()
