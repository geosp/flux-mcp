#!/usr/bin/env bash
# Download the FILM frame interpolation model finish_video uses (fps=32/48) into the shared
# model store. Usage: scripts/download_frame_interpolation.sh [MODELS_DIR]   (default:
# $MODELS_DIR, then .env, then the compose default). 69 MB. Needs curl.
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -z "${1:-}" && -z "${MODELS_DIR:-}" && -f .env ]]; then
    MODELS_DIR=$(sed -n 's/^MODELS_DIR=//p' .env | tail -1)
fi
DEST=${1:-${MODELS_DIR:-/mnt/shared/huggingface/comfyui}}
FILE=frame_interpolation/film_net_fp16.safetensors
URL=https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/$FILE

target="$DEST/$FILE"
if [[ -f "$target" ]]; then
    echo "have $FILE"
    exit 0
fi
mkdir -p "$(dirname "$target")"
echo "downloading $FILE"
curl -fL --retry 3 -o "$target.part" "$URL"
mv "$target.part" "$target"
echo "FILM model is in $DEST/frame_interpolation"
