"""C3.0 and C3.1 — a second-stage verifier built on chest-X-ray encoders.

The oracle frontier put a floor of 22 false positives on the current ensemble's
ranking, so no threshold or fusion reaches twenty. Getting below that needs the
hard normals reordered, which means a representation the ImageNet-pretrained
CNNs do not have.

TorchXRayVision encoders were trained on chest radiographs from several
sources. This stage extracts their frozen features, fits linear verifiers on
top, and applies them only to the cases a very sensitive Stage-1 gate lets
through. Stage 1 already catches 202 of 203 pneumonia groups; the verifier's
only job is to decide which of the survivors are actually normal.

Nothing is fine-tuned here and the benchmark is never opened. This patch
answers one question: do these features carry signal the CNNs lack?

    python3 scripts/c3_xrv_verifier.py
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ablations import (  # noqa: E402
    c3_source_gate,
    development_rows,
    heldout_cascade,
)
from src.evaluation.research import (  # noqa: E402
    align_oof_members,
    pool_oof_runs,
    validate_group_predictions,
)
from src.evaluation.selection import (  # noqa: E402
    exact_threshold_at_sensitivity,
    high_sensitivity_average_specificity,
    specificity_at_sensitivity,
)
from src.research import validate_cv_manifest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V4 = PROJECT_ROOT / "artifacts/research/b1"
V5 = PROJECT_ROOT / "artifacts/research/v5"
OUT = PROJECT_ROOT / "artifacts/research/c3"
ENCODERS = {"all": "densenet121-res224-all", "rsna": "densenet121-res224-rsna"}
GATE_SENSITIVITY = 0.995
#: Share of below-gate normals added to the verifier training set.
HARD_NORMAL_SHARE = 0.40
TARGET_SENSITIVITY = 0.97
SEED = 42


def load_encoder(weights: str) -> torch.nn.Module:
    """Load a frozen chest-X-ray encoder with no output rescaling.

    op_threshs is populated by default and rescales logits around per-pathology
    operating points, which is meant for reading the published classifier
    rather than for using it as a feature extractor. Left in place it would
    warp the representation before the verifier ever sees it.

    Args:
        weights: TorchXRayVision weight name.

    Returns:
        The model in eval mode.
    """
    import torchxrayvision as xrv

    model = xrv.models.DenseNet(weights=weights, apply_sigmoid=False)
    model.op_threshs = None
    model.requires_grad_(False)
    return model.eval()


def xrv_tensor(path: Path, resizer: Any, cropper: Any) -> torch.Tensor:
    """Read one radiograph through the encoder's own preprocessing.

    The ImageNet pipeline used elsewhere in this project is wrong here: these
    weights expect one channel scaled to roughly [-1024, 1024], not three
    channels with ImageNet statistics.

    Args:
        path: Image path.
        resizer: XRayResizer instance.
        cropper: XRayCenterCrop instance.

    Returns:
        Tensor of shape (1, 224, 224).
    """
    import torchxrayvision as xrv

    with Image.open(path) as handle:
        array = np.asarray(handle.convert("L"), dtype=np.uint8)
    normalised = xrv.datasets.normalize(array, maxval=255)
    return torch.from_numpy(resizer(cropper(normalised[None, ...]))).float()


@torch.no_grad()
def extract(
    model: torch.nn.Module,
    paths: Sequence[Path],
    resizer: Any,
    cropper: Any,
    batch: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled embeddings and raw pathology logits for a list of images.

    Args:
        model: Frozen encoder.
        paths: Image paths.
        resizer: XRayResizer instance.
        cropper: XRayCenterCrop instance.
        batch: Batch size.

    Returns:
        Tuple of (embeddings, logits) arrays.
    """
    embeddings, logits = [], []
    for start in range(0, len(paths), batch):
        chunk = torch.stack(
            [xrv_tensor(p, resizer, cropper) for p in paths[start : start + batch]]
        )
        features = model.features(chunk)
        if features.dim() == 4:
            features = torch.nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        embeddings.append(features.numpy())
        logits.append(model(chunk).numpy())
        if (start + batch) % 960 == 0:
            print(f"    {min(start + batch, len(paths)):,}/{len(paths):,}", flush=True)
    return np.concatenate(embeddings), np.concatenate(logits)


def group_features(
    manifest: pd.DataFrame,
    embeddings: np.ndarray,
    logits: np.ndarray,
    prefix: str,
) -> pd.DataFrame:
    """Reduce image features to one row per filename-derived group.

    Args:
        manifest: Image-level manifest.
        embeddings: Per-image embeddings.
        logits: Per-image pathology logits.
        prefix: Column prefix identifying the encoder.

    Returns:
        Frame indexed by group.
    """
    frame = pd.DataFrame(
        embeddings, columns=[f"{prefix}_emb{i}" for i in range(embeddings.shape[1])]
    )
    for index in range(logits.shape[1]):
        frame[f"{prefix}_path{index}"] = logits[:, index]
    frame["group_id"] = manifest["group_id"].to_numpy()

    embedding_columns = [c for c in frame.columns if "_emb" in c]
    pathology_columns = [c for c in frame.columns if "_path" in c]
    pooled = frame.groupby("group_id")[embedding_columns + pathology_columns].mean()
    maxed = frame.groupby("group_id")[pathology_columns].max()
    maxed.columns = [f"{c}_max" for c in maxed.columns]
    return pooled.join(maxed).sort_index()


def stage_one_features(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Everything Stage 1 already knows about each group.

    The verifier should not have to rediscover the screening model's own
    confidence, and disagreement between the two CNNs is itself informative
    about which cases sit near the boundary.

    Args:
        oof: Frame with the two model probabilities per group.
        threshold: The frozen ensemble's out-of-fold threshold.

    Returns:
        Frame of Stage-1 derived features.
    """

    def logit(p: Any) -> Any:
        return np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))

    frame = pd.DataFrame(index=oof.index)
    frame["s1_resnet"] = oof["p_resnet"]
    frame["s1_densenet"] = oof["p_densenet"]
    frame["s1_rd"] = (oof["p_resnet"] + oof["p_densenet"]) / 2
    frame["s1_logit_resnet"] = logit(frame["s1_resnet"])
    frame["s1_logit_densenet"] = logit(frame["s1_densenet"])
    frame["s1_logit_rd"] = logit(frame["s1_rd"])
    frame["s1_disagreement"] = (frame["s1_resnet"] - frame["s1_densenet"]).abs()
    frame["s1_margin"] = frame["s1_logit_rd"] - logit(np.array([threshold]))[0]
    frame["s1_n_images"] = oof["n_images"]
    return frame


def cascade_score(
    stage_one: np.ndarray,
    verifier: np.ndarray,
    gate: float,
) -> np.ndarray:
    """Blend gate and verifier into one monotone score.

    Below the gate the case is settled and compresses into [0, 0.5); above it
    the verifier decides within [0.5, 1]. Keeping them on one axis allows AUC
    and HSAS to be computed over the whole cohort, and constraining the final
    threshold to at least 0.5 stops the verifier overriding the gate.

    Args:
        stage_one: Stage-1 probabilities.
        verifier: Verifier probabilities, used only above the gate.
        gate: Stage-1 gate threshold.

    Returns:
        Cascade scores in [0, 1].
    """
    passed = stage_one >= gate
    score = np.where(passed, 0.5 + 0.5 * verifier, 0.5 * stage_one / max(gate, 1e-9))
    return np.clip(score, 0.0, 1.0)


def load_development_manifest(path: Path) -> pd.DataFrame:
    """Adapt DATA-03 rows to the verifier without resolving test image paths.

    Args:
        path: Project-DL Protocol B manifest CSV.

    Returns:
        Development rows with integer folds and the XRV image path column.
    """
    canonical = validate_cv_manifest(pd.read_csv(path))
    manifest = canonical.rename(columns={"relative_path": "path"}).copy()
    manifest["split"] = np.where(
        manifest["partition"].eq("development"), "train", "test"
    )
    manifest = development_rows(manifest)
    manifest["fold"] = pd.to_numeric(manifest["fold"], errors="raise").astype(int)
    return manifest


def main() -> None:
    """Fit source-only frozen verifiers and persist a fail-closed OOF decision."""
    global V4, V5, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--b1-run", type=Path, default=V4)
    parser.add_argument("--dense-run", type=Path, default=V5)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "artifacts/data/splits_protocol_b.csv",
    )
    args = parser.parse_args()
    import torchxrayvision as xrv

    V4, V5, OUT = args.b1_run, args.dense_run, args.output
    root = args.data_root
    if not root.is_dir():
        raise FileNotFoundError(root)
    # Filter before resolving any image path or extracting features.
    manifest = load_development_manifest(args.manifest)
    paths = [root / p for p in manifest["path"]]
    OUT.mkdir(parents=True, exist_ok=False)

    print("PREFLIGHT\n")
    print(f"  torchxrayvision {xrv.__version__}")
    provenance = {"torchxrayvision": xrv.__version__, "encoders": {}}
    resizer = xrv.datasets.XRayResizer(224)
    cropper = xrv.datasets.XRayCenterCrop()

    features = {}
    for name, weights in ENCODERS.items():
        cache = OUT / f"xrv_{name}_group_features.pkl"
        model = load_encoder(weights)
        digest = hashlib.sha256(
            b"".join(v.numpy().tobytes() for _, v in sorted(model.state_dict().items()))
        ).hexdigest()[:16]
        provenance["encoders"][name] = {
            "weights": weights,
            "sha256": digest,
            "pathologies": len(model.pathologies),
            "op_threshs_disabled": model.op_threshs is None,
            "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        }
        print(
            f"  {weights}: sha256 {digest}, {len(model.pathologies)} pathology, "
            f"op_threshs tắt = {model.op_threshs is None}"
        )

        if cache.exists():
            features[name] = pd.read_pickle(cache)
            expected = pd.Index(manifest["group_id"].unique()).sort_values()
            if not features[name].index.sort_values().equals(expected):
                raise ValueError(
                    "Cache must contain exactly development groups; rebuild it"
                )
            print(f"    dùng lại cache {cache.name}")
            continue

        probe = xrv_tensor(paths[0], resizer, cropper)
        assert probe.shape == (1, 224, 224), f"shape lạ: {tuple(probe.shape)}"
        assert torch.isfinite(probe).all()
        assert (
            -1100 <= probe.min() <= probe.max() <= 1100
        ), f"khoảng pixel lạ: [{probe.min():.0f}, {probe.max():.0f}]"
        print(
            f"    tiền xử lý XRV: shape {tuple(probe.shape)}, "
            f"khoảng [{probe.min():.0f}, {probe.max():.0f}]"
        )

        print(f"    trích {len(paths):,} ảnh ...", flush=True)
        embeddings, logits = extract(model, paths, resizer, cropper)
        table = group_features(manifest, embeddings, logits, name)
        table.to_pickle(cache)
        features[name] = table
        print(
            f"    {table.shape[0]:,} group × {table.shape[1]} feature "
            f"→ {cache.name}"
        )
        del model, embeddings, logits

    # --- Stage-1 predictions, frozen -----------------------------------------
    def oof(root_dir, name):
        path = root_dir / f"predictions_oof_{name}_groups.csv"
        if path.exists():
            frame = pd.read_csv(path)
            validate_group_predictions(frame)
            if "fold" not in frame or set(frame["fold"]) != set(range(5)):
                raise ValueError("Source OOF must preserve all five folds")
            return frame
        runs = []
        for k in range(5):
            part = pd.read_csv(root_dir / f"validation_predictions_{name}_fold{k}.csv")
            runs.append(
                {
                    "fold": k,
                    "experiment": name,
                    "val_groups": part["group_id"],
                    "val_labels": part["class_id"],
                    "val_probs": part["p_pneumonia"],
                }
            )
        return pool_oof_runs(runs, range(5))

    resnet = oof(V4, "stretch_manh").rename(columns={"p_pneumonia": "p_resnet"})
    densenet = oof(V5, "densenet121_robust").rename(
        columns={"p_pneumonia": "p_densenet"}
    )
    stage1 = align_oof_members(
        {
            "p_resnet": resnet.rename(columns={"p_resnet": "p_pneumonia"}),
            "p_densenet": densenet.rename(columns={"p_densenet": "p_pneumonia"}),
        }
    ).reset_index()
    counts = manifest.groupby("group_id").size().rename("n_images")
    stage1 = stage1.join(counts, on="group_id").set_index("group_id").sort_index()

    development = stage1.index
    for table in features.values():
        if not table.index.sort_values().equals(development.sort_values()):
            raise ValueError("Feature coverage differs from source OOF")
    y = stage1["label"].to_numpy()
    p_rd = ((stage1["p_resnet"] + stage1["p_densenet"]) / 2).to_numpy()
    rd_threshold = exact_threshold_at_sensitivity(y, p_rd, TARGET_SENSITIVITY)
    rd_specificity, _ = specificity_at_sensitivity(y, p_rd, TARGET_SENSITIVITY)
    rd_hsas = high_sensitivity_average_specificity(y, p_rd, TARGET_SENSITIVITY)
    print(
        f"\nStage 1 trên OOF: {len(y):,} group, "
        f"spec@sens97 {rd_specificity:.4f}, HSAS {rd_hsas:.4f}"
    )

    s1_features = stage_one_features(stage1, 0.5)

    # --- Fold-specific gates and verifier out-of-fold predictions -------------
    assignment = manifest.groupby("group_id")["fold"].first().reindex(stage1.index)
    if (assignment < 0).any() or set(assignment) != set(range(5)):
        raise ValueError("Expected complete five-fold source OOF")
    for source in (resnet, densenet):
        source_assignment = source.set_index("group_id")["fold"].reindex(
            assignment.index
        )
        if not np.array_equal(source_assignment, assignment):
            raise ValueError("Source OOF and verifier folds differ")

    candidates = {
        "V1_all": [c for c in features["all"].columns] + list(s1_features.columns),
        "V2_rsna": [c for c in features["rsna"].columns] + list(s1_features.columns),
    }
    # Feature tables cover every group in the dataset; restrict them to the
    # development groups the labels and folds describe.
    combined = features["all"].join(features["rsna"]).loc[development].join(s1_features)
    assert len(combined) == len(y), "feature và nhãn lệch số hàng"

    print("\nCỔNG STAGE 1 THEO TỪNG FOLD (độ nhạy ≥99.5%)\n")
    print(f"{'fold':>4} {'gate':>9} {'PNEU qua':>16} {'NORMAL qua':>16}")
    print("-" * 50)
    gates, gate_rows = {}, []
    for index in range(5):
        outside = assignment != index
        gate = exact_threshold_at_sensitivity(
            y[outside], p_rd[outside], GATE_SENSITIVITY
        )
        gates[index] = gate
        inside = assignment == index
        passed = p_rd[inside] >= gate
        labels = y[inside]
        entry = {
            "fold": index,
            "gate": gate,
            "pneumonia_passed": int((passed & (labels == 1)).sum()),
            "pneumonia_total": int((labels == 1).sum()),
            "normal_passed": int((passed & (labels == 0)).sum()),
            "normal_total": int((labels == 0).sum()),
        }
        gate_rows.append(entry)
        print(
            f"{index:>4} {gate:>9.5f} "
            f"{entry['pneumonia_passed']:>7}/{entry['pneumonia_total']:<8} "
            f"{entry['normal_passed']:>7}/{entry['normal_total']:<8}"
        )
    pd.DataFrame(gate_rows).to_csv(OUT / "results_c3_gates.csv", index=False)

    print("\nHUẤN LUYỆN VERIFIER (chỉ trên group qua cổng)\n")
    verifier_scores = {}
    for name, columns in list(candidates.items()) + [("V3_dual", None)]:
        scores = np.full(len(y), np.nan)
        for index in range(5):
            gate = gates[index]
            # Training on gated groups alone would give the verifier almost
            # no negatives: Stage 1 is strong out-of-fold, so only 70 of 1,219
            # normals clear the gate across the whole development set, about
            # fourteen per fold. The benchmark behaves differently -- all forty
            # of its false positives clear it -- so a verifier fitted on
            # fourteen negatives would never have seen the population it must
            # judge. The hardest normals below the gate are added to fix that.
            outer = (assignment != index).to_numpy()
            gated = p_rd >= gate
            normal_below = outer & ~gated & (y == 0)
            if normal_below.sum():
                cutoff = np.quantile(p_rd[normal_below], 1.0 - HARD_NORMAL_SHARE)
                normal_below = normal_below & (p_rd >= cutoff)
            train_mask = outer & (gated | normal_below)
            test_mask = (assignment == index).to_numpy() & gated
            if train_mask.sum() < 20 or test_mask.sum() < 1:
                continue

            if name == "V3_dual":
                # PCA inside the training split only; fitting it across all
                # groups would leak the validation fold into the basis.
                blocks = []
                for encoder in ("all", "rsna"):
                    embedding_columns = [
                        c for c in features[encoder].columns if "_emb" in c
                    ]
                    pca = PCA(n_components=128, random_state=SEED)
                    pca.fit(combined.loc[train_mask, embedding_columns])
                    blocks.append(
                        pd.DataFrame(
                            pca.transform(combined[embedding_columns]),
                            index=combined.index,
                            columns=[f"{encoder}_pc{i}" for i in range(128)],
                        )
                    )
                pathology = [c for c in combined.columns if "_path" in c]
                matrix = pd.concat(blocks + [combined[pathology], s1_features], axis=1)
            else:
                matrix = combined[columns]

            best, best_nll = None, np.inf
            for regularisation in (0.01, 0.1, 1.0):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=regularisation, max_iter=4000, class_weight="balanced"
                    ),
                )
                inner = StratifiedGroupKFold(
                    n_splits=3, shuffle=True, random_state=SEED
                )
                losses = []
                sub = matrix[train_mask].to_numpy()
                sub_y = y[train_mask]
                groups = np.arange(train_mask.sum())
                for fit_index, score_index in inner.split(sub, sub_y, groups):
                    model.fit(sub[fit_index], sub_y[fit_index])
                    predicted = np.clip(
                        model.predict_proba(sub[score_index])[:, 1], 1e-7, 1 - 1e-7
                    )
                    actual = sub_y[score_index]
                    losses.append(
                        -np.mean(
                            actual * np.log(predicted)
                            + (1 - actual) * np.log(1 - predicted)
                        )
                    )
                if np.mean(losses) < best_nll:
                    best, best_nll = regularisation, float(np.mean(losses))

            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=best, max_iter=4000, class_weight="balanced"),
            )
            model.fit(matrix[train_mask].to_numpy(), y[train_mask])
            scores[test_mask] = model.predict_proba(matrix[test_mask].to_numpy())[:, 1]
        verifier_scores[name] = scores

    # --- Cascade evaluation on pooled out-of-fold data ------------------------
    final_gate = exact_threshold_at_sensitivity(y, p_rd, GATE_SENSITIVITY)
    print(f"\ncổng cuối trên OOF gộp: {final_gate:.5f}")

    rows = []
    for name, scores in verifier_scores.items():
        cascade, held_out_gates = heldout_cascade(
            p_rd, scores, assignment.to_numpy(), gates
        )
        threshold = max(
            exact_threshold_at_sensitivity(y, cascade, TARGET_SENSITIVITY), 0.5
        )
        predicted = (cascade >= threshold).astype(int)
        negative, positive = y == 0, y == 1
        pd.DataFrame(
            {
                "group_id": development,
                "label": y,
                "fold": assignment.to_numpy(),
                "stage_one_probability": p_rd,
                "fold_gate": held_out_gates,
                "verifier_probability": scores,
                "cascade_score": cascade,
                "threshold": threshold,
                "pred": predicted,
            }
        ).to_csv(OUT / f"predictions_oof_{name}_groups.csv", index=False)
        rows.append(
            {
                "verifier": name,
                "specificity": float((predicted[negative] == 0).mean()),
                "sensitivity": float((predicted[positive] == 1).mean()),
                "hsas_97": high_sensitivity_average_specificity(y, cascade),
                "threshold": threshold,
                "n_gated": int((p_rd >= final_gate).sum()),
            }
        )
    baseline = {
        "verifier": "R+D (Stage 1)",
        "specificity": rd_specificity,
        "sensitivity": float((p_rd[y == 1] >= rd_threshold).mean()),
        "hsas_97": rd_hsas,
        "threshold": rd_threshold,
        "n_gated": len(y),
    }
    table = pd.DataFrame([baseline] + rows)
    table.to_csv(OUT / "results_c3_frozen_verifiers.csv", index=False)

    print("\nKẾT QUẢ OOF — benchmark chưa được đọc\n")
    print(f"{'verifier':<16} {'spec@sens97':>12} {'HSAS@97':>9} {'ngưỡng':>9}")
    print("-" * 52)
    for _, row in table.iterrows():
        print(
            f"{row['verifier']:<16} {row['specificity']:>12.4f} "
            f"{row['hsas_97']:>9.4f} {row['threshold']:>9.4f}"
        )

    gain_specificity = table.iloc[1:]["specificity"] - rd_specificity
    gain_hsas = table.iloc[1:]["hsas_97"] - rd_hsas
    decision = c3_source_gate(table, full_oof=True)
    (OUT / "source_gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(
        f"\nso với Stage 1: Δspec {gain_specificity.max():+.4f}, "
        f"ΔHSAS {gain_hsas.max():+.4f}"
    )
    print(
        f"\n=> fine-tune từng phần: "
        f"{'GO' if decision['go_partial_finetune'] else 'NO-GO'} "
        f"(cần Δspec ≥0.005 hoặc ΔHSAS ≥0.01 ở V1 hoặc V2)"
    )

    provenance.update(
        {
            "gate_sensitivity": GATE_SENSITIVITY,
            "final_gate": final_gate,
            "rd_threshold": rd_threshold,
            "evaluation_protocol": "fold_specific_cascade_v2",
            "feature_scope": "development_only",
            "benchmark_loaded": False,
        }
    )
    with open(OUT / "feature_manifest.json", "w") as handle:
        json.dump(provenance, handle, indent=2)
    print("\nBenchmark chưa được đọc ở bước này.")


if __name__ == "__main__":
    main()
