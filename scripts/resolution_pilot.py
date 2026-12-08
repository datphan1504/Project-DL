"""Measure the effect of source resolution caps on development images."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.resolution import Letterbox, LimitResolution
from src.dataset import find_data_root


def _edge_energy(pixels: np.ndarray) -> float:
    horizontal = np.abs(np.diff(pixels, axis=1)).mean()
    vertical = np.abs(np.diff(pixels, axis=0)).mean()
    return float((horizontal + vertical) / 2)


def main() -> None:
    """Compare native and capped versions of the same development images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/data/manifest.csv")
    )
    parser.add_argument("--max-side", type=int, default=128)
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive.")

    root = find_data_root(args.root_dir)
    manifest = pd.read_csv(args.manifest)
    dev = manifest.loc[manifest["original_split"].isin(("train", "val"))]
    if set(dev["label"]) != {0, 1}:
        parser.error("The development manifest needs both classes.")
    cap, resize = LimitResolution(args.max_side), Letterbox(224)
    results = []
    for _, block in dev.groupby("label", sort=True):
        selected = block.sort_values("image_id").sample(
            n=min(args.per_class, len(block)), random_state=args.seed
        )
        for row in selected.itertuples(index=False):
            with Image.open(root / row.relative_path) as source:
                image = source.convert("L")
            capped = cap(image)
            native = np.asarray(resize(image), dtype=np.float32) / 255
            modified = np.asarray(resize(capped), dtype=np.float32) / 255
            results.append(
                {
                    "image_id": row.image_id,
                    "label": row.label,
                    "source_pixels": image.width * image.height,
                    "capped_pixels": capped.width * capped.height,
                    "changed_resolution": image.size != capped.size,
                    "native_edge_energy": _edge_energy(native),
                    "capped_edge_energy": _edge_energy(modified),
                    "pixel_mae": float(np.abs(native - modified).mean()),
                }
            )
    table = pd.DataFrame(results)
    print(table.groupby("label").mean(numeric_only=True).to_string())
    if args.output is not None:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
