"""Assemble and upload the web demo to a Hugging Face Docker Space.

Run by ``.github/workflows/mlops.yml`` on every push to ``main``. The Space
receives the tracked runtime files, the Space card from
``deploy/huggingface/README.md`` and the repository Dockerfile switched to the
standalone Streamlit service on port 7860 (the Space's ``app_port``).

Usage:
    python scripts/deploy_hf_space.py --space user/space-name [--dry-run]

``HF_TOKEN`` must hold a Hugging Face token with write access to the Space.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = (
    ".dockerignore",
    "Dockerfile",
    "requirements-notebook.txt",
    "requirements-app.txt",
    "docker/entrypoint.sh",
    "app",
    "src",
    "artifacts/final",
)
SPACE_CARD = Path("deploy/huggingface/README.md")
SPACE_ENV = (
    "\n# Hugging Face Space: standalone web demo on app_port.\n"
    "ENV CXR_SERVICE=web PORT=7860\n"
)


def tracked_files(root: Path = ROOT) -> list[Path]:
    """Return tracked and new non-ignored files under ``INCLUDE``."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        + ["--", *INCLUDE],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [Path(name) for name in listing.split("\0") if name]


def build_bundle(target: Path, root: Path = ROOT, commit: str = "") -> list[Path]:
    """Copy the Space contents into ``target``.

    Args:
        target: Empty output directory.
        root: Repository root.
        commit: Commit recorded in the image as ``CXR_GIT_COMMIT``.

    Returns:
        Relative paths written.
    """
    files = tracked_files(root)
    for relative in files:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)
    shutil.copy2(root / SPACE_CARD, target / "README.md")
    dockerfile = target / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8") + SPACE_ENV
    if commit:
        text += f"ENV CXR_GIT_COMMIT={commit}\n"
    dockerfile.write_text(text, encoding="utf-8", newline="\n")
    return [*files, Path("README.md")]


def main(argv: Sequence[str] | None = None) -> None:
    """Build the bundle and upload it, replacing the Space contents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True, help="owner/name of the Space")
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as folder:
        written = build_bundle(Path(folder), commit=args.commit)
        print(f"{len(written)} files prepared for {args.space}")
        if args.dry_run:
            return
        from huggingface_hub import HfApi

        HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
            folder_path=folder,
            repo_id=args.space,
            repo_type="space",
            commit_message=f"Deploy {args.commit[:7] or 'local build'}",
            # Drop stale code from earlier deploys; keep the Space's own
            # .gitattributes.
            delete_patterns=["app/**", "src/**", "artifacts/**", "docker/**"],
        )
        print(f"https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
