"""Generate or verify post-hoc multi-architecture Grad-CAM ensemble artifacts.

Runs per-checkpoint Grad-CAM across all 5 ResNet18 folds and all 5 DenseNet121
folds of a frozen final ensemble release (``--release``), reporting
per-architecture median consensus heatmaps and fold spatial IQR agreement across
the four canonical confusion-matrix categories (TN, FP, FN, TP).

Methodological safeguard:
    Grad-CAM runs strictly post-hoc after model and threshold locking. Heatmaps
    visualize logit sensitivity and must not be interpreted as validated
    clinical lesion localization.

Usage:
    python scripts/generate_ensemble_gradcam.py --release v2 --verify-frozen
    python scripts/generate_ensemble_gradcam.py --release v2 \
        --data-root ../chest_xray --checkpoint-dir models
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import models  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.final_evaluation import LATEST, RELEASES  # noqa: E402
from src.dataset import find_data_root  # noqa: E402
from src.evaluation.selection import exact_threshold_at_sensitivity  # noqa: E402
from src.explainability import (  # noqa: E402
    border_activation_mass,
    compute_member_gradcam,
    summarize_architecture_consensus,
)

V4 = Path("notebooks/results_v4")
V5 = Path("notebooks/results_v5")
RES04_PREDICTIONS = Path("artifacts/research/res04/reference/predictions")
FINAL_XAI = Path("artifacts/final/explainability")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_cam_model(
    architecture: str, checkpoint: Path, device: torch.device
) -> nn.Module:
    """Restore one frozen ensemble member checkpoint without pretrained downloads.

    Args:
        architecture: ``"resnet18"`` or ``"densenet121"``.
        checkpoint: Path to ``.pth`` state dict file.
        device: Target torch device.

    Returns:
        Model in evaluation mode on ``device``.
    """
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif architecture == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        raise ValueError(f"Unsupported ensemble architecture: {architecture!r}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_cam_inputs(
    cases: Sequence[Dict[str, Any]], data_root: Path, device: torch.device
) -> Tuple[List[np.ndarray], torch.Tensor]:
    """Load selected radiographs using the deterministic stretch-224 eval pipeline.

    Args:
        cases: Case records containing ``class_name`` and ``filename``.
        data_root: Root directory containing ``test/NORMAL`` and ``test/PNEUMONIA``.
        device: Target torch device.

    Returns:
        Tuple ``(grayscale_arrays, normalized_batch_tensor)``.
    """
    arrays: List[np.ndarray] = []
    tensors: List[torch.Tensor] = []
    for row in cases:
        path = data_root / "test" / str(row["class_name"]) / str(row["filename"])
        if not path.is_file():
            raise FileNotFoundError(f"Grad-CAM source image not found: {path}")
        with Image.open(path) as image:
            gray = (
                np.asarray(
                    image.convert("L").resize((224, 224), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        arrays.append(gray)
        tensors.append(torch.from_numpy(gray).unsqueeze(0).repeat(3, 1, 1))

    batch = torch.stack(tensors).to(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return arrays, (batch - mean) / std


def select_cases_from_frozen_manifest(
    output_dir: Path = FINAL_XAI,
    predictions_dir: Path = RES04_PREDICTIONS,
) -> List[Dict[str, Any]]:
    """Load deterministic boundary cases from ``gradcam_case_manifest.csv`` if present.

    Args:
        output_dir: Directory holding ``gradcam_case_manifest.csv``.
        predictions_dir: Release ``reference/predictions`` directory used when
            no case manifest exists yet.

    Returns:
        List of case dictionaries covering TN, FP, FN and TP.
    """
    manifest_path = output_dir / "gradcam_case_manifest.csv"
    if manifest_path.is_file():
        return pd.read_csv(manifest_path).to_dict(orient="records")

    oof = pd.read_csv(predictions_dir / "predictions_oof_final_ensemble_groups.csv")
    bench = pd.read_csv(
        predictions_dir / "predictions_benchmark_final_ensemble_groups.csv"
    )
    canonical = pd.read_csv("artifacts/data/manifest.csv")
    test_images = canonical[canonical["original_split"] == "test"].copy()
    test_images["filename"] = test_images["relative_path"].map(
        lambda p: Path(str(p)).name
    )

    threshold = exact_threshold_at_sensitivity(
        oof["label"].to_numpy(), oof["p_pneumonia"].to_numpy()
    )
    groups = bench.set_index("group_id").copy()
    groups["pred"] = (groups["p_pneumonia"] >= threshold).astype(int)

    selected: List[Dict[str, Any]] = []
    for category, label, prediction in (
        ("TN", 0, 0),
        ("FP", 0, 1),
        ("FN", 1, 0),
        ("TP", 1, 1),
    ):
        candidates = groups[
            (groups["label"] == label) & (groups["pred"] == prediction)
        ].copy()
        candidates["distance_to_threshold"] = (
            candidates["p_pneumonia"] - threshold
        ).abs()
        group_id = str(candidates["distance_to_threshold"].idxmin())
        group_row = candidates.loc[group_id]
        image_row = (
            test_images[test_images["group_id"] == group_id]
            .sort_values("filename")
            .iloc[0]
        )
        selected.append(
            {
                "category": category,
                "group_id": group_id,
                "filename": str(image_row["filename"]),
                "class_name": str(image_row["class_name"]),
                "label": int(label),
                "prediction": int(prediction),
                "p_ensemble_group": float(group_row["p_pneumonia"]),
                "p_ensemble_image": float(group_row["p_pneumonia"]),
                "threshold": float(threshold),
                "selection_rule": (
                    "group nearest locked threshold within confusion cell; "
                    "image nearest group mean"
                ),
            }
        )
    return selected


def verify_frozen_artifacts(output_dir: Path = FINAL_XAI) -> Dict[str, Any]:
    """Validate integrity and methodological invariants of frozen Grad-CAM files.

    Args:
        output_dir: Directory containing the four XAI-04 deliverables.

    Returns:
        Dictionary summarizing verified counts and locked threshold.
    """
    figure_path = output_dir / "fig_gradcam_final.pdf"
    cases_path = output_dir / "gradcam_case_manifest.csv"
    members_path = output_dir / "gradcam_member_metrics.csv"
    consensus_path = output_dir / "gradcam_consensus_metrics.csv"

    for path in (figure_path, cases_path, members_path, consensus_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty Grad-CAM artifact: {path}")

    cases = pd.read_csv(cases_path)
    members = pd.read_csv(members_path)
    consensus = pd.read_csv(consensus_path)

    if set(cases["category"]) != {"TN", "FP", "FN", "TP"}:
        raise ValueError("Case manifest must cover TN, FP, FN and TP")
    if len(members) != 40:
        raise ValueError(
            f"Expected 40 member rows (10 checkpoints x 4 cases), got {len(members)}"
        )
    if set(members["architecture"]) != {"resnet18", "densenet121"}:
        raise ValueError("Member metrics must include both resnet18 and densenet121")
    if len(consensus) != 8:
        raise ValueError(
            f"Expected 8 consensus rows (2 backbones x 4 cases), got {len(consensus)}"
        )

    threshold = float(cases["threshold"].iloc[0])
    print("POST-HOC MULTI-ARCHITECTURE GRAD-CAM ARTIFACT VERIFICATION")
    print("  Lưu ý phương pháp luận: chỉ chạy hậu kiểm sau khi khóa ngưỡng OOF;")
    print(
        "  bản đồ nhiệt giải thích logit mô hình, "
        "KHÔNG phải nhãn khoanh vùng lâm sàng.\n"
    )
    print(f"  Locked OOF threshold : {threshold:.6f}")
    print(f"  Figure PDF size      : {figure_path.stat().st_size:,} bytes")
    print("\nCASE MANIFEST:")
    print(
        cases[
            ["category", "group_id", "class_name", "p_ensemble_group", "threshold"]
        ].to_string(index=False)
    )
    print("\nARCHITECTURE CONSENSUS METRICS (5-fold median & pixelwise IQR):")
    print(consensus.to_string(index=False))
    return {
        "threshold": threshold,
        "n_cases": len(cases),
        "n_member_rows": len(members),
        "n_consensus_rows": len(consensus),
        "pdf_bytes": figure_path.stat().st_size,
    }


def write_showcase(
    cases: Sequence[Dict[str, Any]], data_root: Path, output_dir: Path
) -> Path:
    """Copy the selected test images and record their checksums for the app.

    Args:
        cases: Case records containing ``category``, ``class_name`` and
            ``filename``.
        data_root: Root directory containing ``test/<class>/``.
        output_dir: Grad-CAM directory; images go to ``showcase/``.

    Returns:
        Path to ``showcase/showcase_images.csv``.
    """
    showcase = output_dir / "showcase"
    showcase.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        source = data_root / "test" / str(case["class_name"]) / str(case["filename"])
        target = showcase / str(case["filename"])
        shutil.copyfile(source, target)
        data = target.read_bytes()
        rows.append(
            {
                "category": case["category"],
                "filename": case["filename"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        )
    path = showcase / "showcase_images.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return path


def generate_gradcam_artifacts(
    output_dir: Path = FINAL_XAI,
    data_root: Path | None = None,
    v4_dir: Path = V4,
    v5_dir: Path = V5,
    predictions_dir: Path = RES04_PREDICTIONS,
    showcase: bool = False,
) -> None:
    """Compute 10-checkpoint Grad-CAM consensus figure and CSV metrics.

    Args:
        output_dir: Destination directory for ``fig_gradcam_final.pdf`` and CSVs.
        data_root: Optional root directory of raw ``chest_xray`` images.
        v4_dir: Directory containing ``stretch_manh_fold*.pth``.
        v5_dir: Directory containing ``densenet121_robust_fold*.pth``.
        predictions_dir: Release predictions used to select the four cases.
        showcase: Also copy the four images for the app's showcase mode.
    """
    resnet_ckpts = sorted(v4_dir.glob("stretch_manh_fold*.pth"))
    densenet_ckpts = sorted(v5_dir.glob("densenet121_robust_fold*.pth"))
    if len(resnet_ckpts) != 5 or len(densenet_ckpts) != 5:
        raise FileNotFoundError(
            "Cần đủ 5 checkpoint ResNet18 (stretch_manh_fold0..4.pth) và "
            "5 checkpoint DenseNet121 (densenet121_robust_fold0..4.pth)."
        )

    resolved_root = (
        data_root
        if data_root is not None
        else find_data_root([Path("../chest_xray"), Path("data/raw"), Path("../data")])
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = select_cases_from_frozen_manifest(output_dir, predictions_dir)
    originals, inputs = load_cam_inputs(cases, resolved_root, device)

    member_records: List[Dict[str, Any]] = []
    family_stacks: Dict[str, np.ndarray] = {}
    for architecture, ckpts in (
        ("resnet18", resnet_ckpts),
        ("densenet121", densenet_ckpts),
    ):
        fold_maps = []
        for fold, ckpt in enumerate(ckpts):
            model = build_cam_model(architecture, ckpt, device)
            cams, probs = compute_member_gradcam(
                model, architecture, inputs, target_class=1
            )
            fold_maps.append(cams)
            for case, cam, prob in zip(cases, cams, probs):
                member_records.append(
                    {
                        "architecture": architecture,
                        "fold": fold,
                        "checkpoint": ckpt.name,
                        "category": case["category"],
                        "group_id": case["group_id"],
                        "filename": case["filename"],
                        "p_pneumonia": float(prob),
                        "border_mass_15pct": border_activation_mass(cam),
                    }
                )
            del model
        family_stacks[architecture] = np.stack(fold_maps)

    resnet_consensus = summarize_architecture_consensus(
        "resnet18", family_stacks["resnet18"]
    )
    densenet_consensus = summarize_architecture_consensus(
        "densenet121", family_stacks["densenet121"]
    )

    medians = {
        "ResNet18 — trung vị 5 fold": resnet_consensus.median_maps,
        "DenseNet121 — trung vị 5 fold": densenet_consensus.median_maps,
    }
    figure, axes = plt.subplots(
        3, len(cases), figsize=(3.0 * len(cases), 8.1), constrained_layout=True
    )
    heat_cmap = matplotlib.colormaps["jet"]
    for column, (case, original) in enumerate(zip(cases, originals)):
        axes[0, column].imshow(original, cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(
            f"{case['category']} | nhãn {case['class_name']}\n"
            f"$p_g$={case['p_ensemble_group']:.3f}, $t$={case['threshold']:.3f}",
            fontsize=9,
        )
        for row, (label, maps) in enumerate(medians.items(), start=1):
            coloured = heat_cmap(maps[column])[..., :3]
            base = np.repeat(original[..., None], 3, axis=2)
            overlay = np.clip(0.55 * base + 0.45 * coloured, 0.0, 1.0)
            axes[row, column].imshow(overlay)
            if column == 0:
                axes[row, column].set_ylabel(label, fontsize=9)
        for row in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    axes[0, 0].set_ylabel("Ảnh đầu vào\n(stretch 224×224)", fontsize=9)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "fig_gradcam_final.pdf")
    plt.close(figure)

    pd.DataFrame(cases).to_csv(
        output_dir / "gradcam_case_manifest.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(member_records).to_csv(
        output_dir / "gradcam_member_metrics.csv", index=False, lineterminator="\n"
    )

    consensus_rows = []
    for summary in (resnet_consensus, densenet_consensus):
        for idx, case in enumerate(cases):
            consensus_rows.append(
                {
                    "architecture": summary.architecture,
                    "category": case["category"],
                    "group_id": case["group_id"],
                    "filename": case["filename"],
                    "consensus_border_mass_15pct": float(
                        summary.consensus_border_mass[idx]
                    ),
                    "mean_pixelwise_iqr": float(summary.mean_pixelwise_iqr[idx]),
                }
            )
    pd.DataFrame(consensus_rows).to_csv(
        output_dir / "gradcam_consensus_metrics.csv", index=False, lineterminator="\n"
    )
    if showcase:
        write_showcase(cases, resolved_root, output_dir)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for generating or verifying XAI-04 Grad-CAM artifacts.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=sorted(RELEASES), default=LATEST)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory with all ten checkpoints (default: notebooks/results_v4|v5)",
    )
    parser.add_argument("--showcase", action="store_true")
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args(argv)
    release = RELEASES[args.release]
    output_dir = args.output_dir or Path(release.explainability)

    if args.verify_frozen:
        verify_frozen_artifacts(output_dir)
        return

    generate_gradcam_artifacts(
        output_dir=output_dir,
        data_root=args.data_root,
        v4_dir=args.checkpoint_dir or V4,
        v5_dir=args.checkpoint_dir or V5,
        predictions_dir=Path(release.research) / "reference/predictions",
        showcase=args.showcase,
    )
    verify_frozen_artifacts(output_dir)


if __name__ == "__main__":
    main()
