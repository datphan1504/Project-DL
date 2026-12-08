#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="$(dirname "$project_dir")"
archive=""
dataset_url="https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia?datasetVersionNumber=2"

usage() {
  echo "Usage: bash scripts/download_data.sh [--output-dir DIR] [--archive ZIP]"
  echo "Extract the Kaggle v2 archive to DIR/chest_xray (default: project parent)."
  echo "Set PYTHON to select another Python interpreter."
}

while (($#)); do
  case "$1" in
    --output-dir|--archive)
      if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
        echo "$1 requires a path." >&2
        exit 2
      fi
      if [[ "$1" == --output-dir ]]; then
        output_dir="$2"
      else
        archive="$2"
      fi
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -e "$output_dir/chest_xray" || -L "$output_dir/chest_xray" ]]; then
  echo "Dataset path already exists: $output_dir/chest_xray" >&2
  exit 1
fi

if [[ -z "$archive" ]]; then
  work_dir="$(mktemp -d "${TMPDIR:-/tmp}/project-dl-download.XXXXXX")"
  trap 'rm -rf -- "$work_dir"' EXIT
  archive="$work_dir/chest-xray-v2.zip"
  curl --fail --location --retry 3 --connect-timeout 20 \
    --output "$archive" "$dataset_url"
fi

"${PYTHON:-python3}" "$project_dir/scripts/data/extract_dataset.py" \
  "$archive" "$output_dir/chest_xray"
