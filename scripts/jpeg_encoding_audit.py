"""Read JPEG quantization tables directly from headers rather than file size.

Bytes per megapixel was the first evidence that ``train/NORMAL`` was produced
differently, but file size answers to content entropy, sensor noise and
sharpness as much as to encoder settings. JPEG stores its quantization tables
in the file header, separating encoder pipeline differences from image content.

Usage:
    python scripts/jpeg_encoding_audit.py
    python scripts/jpeg_encoding_audit.py --verify-frozen
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.nuisance_features import (  # noqa: E402
    STANDARD_LUMINANCE,
    audit_jpeg_header,
    estimated_jpeg_quality,
)

RESULTS = Path("notebooks/results_v4")
CANDIDATE_ROOTS = [Path("../chest_xray"), Path("data/raw/chest_xray")]


def estimated_quality(table: Sequence[float]) -> float:
    """Recover the IJG quality setting a luminance table was scaled from.

    Args:
        table: Flattened 64-entry quantization table.

    Returns:
        Estimated quality in ``[1, 100]``, or ``NaN`` when invalid.
    """
    return estimated_jpeg_quality(table)


def audit(path: str | Path) -> Dict[str, Any]:
    """Read encoder settings and container facts for one file.

    Args:
        path: Path to the image.

    Returns:
        Mapping describing how the file was encoded.
    """
    return audit_jpeg_header(path)


def summarize_audit_frame(frame: pd.DataFrame) -> Dict[str, float]:
    """Print and summarize class/domain quantization table separation.

    Args:
        frame: Table produced by ``jpeg_encoding_audit.py``.

    Returns:
        Summary metrics including ``development_exclusive_fraction``.
    """
    print(f"{len(frame):,} file\n")
    print("BẢNG LƯỢNG TỬ HÓA — thiết lập của bộ mã hóa, không phụ thuộc nội dung\n")
    print(
        f"{'thư mục':<20} {'n':>5} {'số qtable khác nhau':>20} "
        f"{'qtable phổ biến nhất':>22} {'tỉ lệ':>7}"
    )
    print("-" * 80)
    for (split, class_name), block in frame.groupby(["split", "class"]):
        counts = Counter(block["qtable_hash"])
        top, top_count = counts.most_common(1)[0]
        print(
            f"{str(split) + '/' + str(class_name):<20} {len(block):>5} "
            f"{len(counts):>20} {top:>22} {top_count / len(block):>6.1%}"
        )

    print("\n\nCHẤT LƯỢNG JPEG ƯỚC LƯỢNG từ bảng lượng tử hóa\n")
    print(
        f"{'thư mục':<20} {'trung vị':>9} {'p25':>7} {'p75':>7} "
        f"{'progressive':>12} {'KB/MP trung vị':>15}"
    )
    print("-" * 76)
    for (split, class_name), block in frame.groupby(["split", "class"]):
        quality = block["estimated_quality"].dropna()
        print(
            f"{str(split) + '/' + str(class_name):<20} {quality.median():>9.1f} "
            f"{quality.quantile(0.25):>7.1f} {quality.quantile(0.75):>7.1f} "
            f"{block['progressive'].mean():>11.1%} "
            f"{block['bytes_per_megapixel'].median():>15.1f}"
        )

    print("\n\nBẢNG LƯỢNG TỬ HÓA CÓ ĐI THEO LỚP KHÔNG?\n")
    development = frame[frame["split"].isin(["train", "val"])]
    benchmark = frame[frame["split"] == "test"]
    summary: Dict[str, float] = {}
    for name, block in (("development", development), ("benchmark", benchmark)):
        shared = set(block[block["class"] == "NORMAL"]["qtable_hash"]) & set(
            block[block["class"] == "PNEUMONIA"]["qtable_hash"]
        )
        normal_only = set(block[block["class"] == "NORMAL"]["qtable_hash"]) - shared
        pneu_only = set(block[block["class"] == "PNEUMONIA"]["qtable_hash"]) - shared
        overlap_rows = float(block["qtable_hash"].isin(shared).mean())
        summary[f"{name}_shared_fraction"] = overlap_rows
        summary[f"{name}_exclusive_fraction"] = 1.0 - overlap_rows
        print(
            f"  {name:<12} qtable chỉ ở NORMAL: {len(normal_only):>4}   "
            f"chỉ ở PNEUMONIA: {len(pneu_only):>4}   "
            f"dùng chung: {len(shared):>4}   "
            f"tỉ lệ ảnh dùng qtable chung: {overlap_rows:.1%}"
        )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Run the JPEG quantization header audit or verify the frozen CSV.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=None,
        help="Optional path to raw chest_xray directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "jpeg_encoding_audit.csv",
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--verify-frozen",
        action="store_true",
        help="Summarize existing frozen CSV without reading raw JPEG files.",
    )
    args = parser.parse_args(argv)

    if args.verify_frozen:
        frame = pd.read_csv(args.output)
        summarize_audit_frame(frame)
        return

    roots = [args.root_dir] if args.root_dir is not None else CANDIDATE_ROOTS
    root = next((p for p in roots if p is not None and p.is_dir()), None)
    if root is None:
        raise SystemExit(f"Không tìm thấy dataset trong {roots}")

    rows = []
    for split in ("train", "val", "test"):
        for class_name in ("NORMAL", "PNEUMONIA"):
            folder = root / split / class_name
            for path in sorted(folder.glob("*.jpeg")):
                rows.append({"split": split, "class": class_name, **audit(path)})
    frame = pd.DataFrame(rows)
    frame["bytes_per_megapixel"] = frame["file_size"] / 1e3 / frame["megapixels"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    summarize_audit_frame(frame)
    print(f"\n→ {args.output.name}")


__all__ = [
    "STANDARD_LUMINANCE",
    "audit",
    "estimated_quality",
    "main",
    "summarize_audit_frame",
]


if __name__ == "__main__":
    main()
