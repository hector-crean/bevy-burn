#!/usr/bin/env bash
# Fetch a YOLOv11 ONNX file into models/yolov11/assets/.
#
# Usage: scripts/download.sh [variant]
#   where variant ∈ {yolo11n, yolo11s, yolo11m, yolo11l, yolo11x}
#   (default: yolo11n).
#
# Source: https://github.com/ultralytics/assets/releases (public domain).
# We pin to v8.3.0 of the assets release for reproducibility; bump it
# explicitly when you want a newer drop.

set -euo pipefail

variant="${1:-yolo11n}"
release="v8.3.0"
crate_root="$(cd "$(dirname "$0")/.." && pwd)"
assets_dir="${crate_root}/assets"
dest="${assets_dir}/${variant}.onnx"
url="https://github.com/ultralytics/assets/releases/download/${release}/${variant}.onnx"

case "${variant}" in
    yolo11n|yolo11s|yolo11m|yolo11l|yolo11x) ;;
    *)
        echo "error: unknown variant '${variant}'" >&2
        echo "       expected one of: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x" >&2
        exit 2
        ;;
esac

mkdir -p "${assets_dir}"

if [[ -f "${dest}" ]]; then
    echo "${dest} already exists; nothing to do." >&2
    exit 0
fi

echo "downloading ${url}"
curl --fail --location --progress-bar "${url}" --output "${dest}"

echo "wrote ${dest}"
echo
echo "next: cargo build -p yolov11 --features ${variant/yolo11/yolov11}"
