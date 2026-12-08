"""Dataset backed by split-manifest rows."""

from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

Sample = tuple[torch.Tensor, int, dict[str, str]]


class CXRDataset(Dataset[Sample]):
    """Read grayscale radiographs and preserve prediction identifiers."""

    def __init__(
        self,
        data_root: Path,
        rows: list[dict[str, str]],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.data_root = data_root
        self.rows = rows
        self.transform = transform

    @property
    def labels(self) -> list[int]:
        """Return class IDs in dataset order, without decoding images."""
        return [int(row["label"]) for row in self.rows]

    def verify_paths(self) -> None:
        """Report the image ID and path of any missing file."""
        for row in self.rows:
            path = self.data_root / row["relative_path"]
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing image {row['image_id']}: {path}"
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        path = self.data_root / row["relative_path"]
        try:
            with Image.open(path) as source:
                image = source.convert("L")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            detail = f"Could not decode image {row['image_id']}: {path}"
            raise RuntimeError(detail) from error
        keys = ("image_id", "group_id", "relative_path")
        return (
            self.transform(image),
            int(row["label"]),
            {k: row[k] for k in keys},
        )
