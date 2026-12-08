"""Extract only the canonical image tree from the Kaggle archive."""

import argparse
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

_SPLITS = {"train", "val", "test"}
_CLASSES = {"NORMAL", "PNEUMONIA"}


def _extract(archive_path: Path, destination: Path) -> int:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        images = {}
        for member in archive.infolist():
            parts = member.filename.split("/")
            if len(parts) != 4 or parts[0] != "chest_xray":
                continue
            _, split, label, filename = parts
            if (
                split not in _SPLITS
                or label not in _CLASSES
                or member.is_dir()
                or filename.startswith(".")
                or "\\" in filename
                or Path(filename).suffix.lower() not in {".jpg", ".jpeg"}
            ):
                continue
            relative = (split, label, filename)
            if relative in images:
                raise ValueError(f"Duplicate archive entry: {member.filename}")
            images[relative] = member

        expected = {(split, label) for split in _SPLITS for label in _CLASSES}
        if {parts[:2] for parts in images} != expected:
            raise ValueError("Archive must contain all six class folders.")

        with TemporaryDirectory(dir=destination.parent, prefix=".cxr-") as tmp:
            staging = Path(tmp) / "chest_xray"
            for parts, member in images.items():
                image = staging.joinpath(*parts)
                image.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, image.open("xb") as file:
                    shutil.copyfileobj(source, file)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            staging.rename(destination)
    return len(images)


def main() -> None:
    """Extract the canonical tree from the archive selected on the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        count = _extract(args.archive, args.destination)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Extracted {count} JPEG files into {args.destination}")


if __name__ == "__main__":
    main()
