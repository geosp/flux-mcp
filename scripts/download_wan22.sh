#!/usr/bin/env bash
# Download the Wan 2.2 A14B files the video workflows use into the shared model store.
# Usage: scripts/download_wan22.sh [MODELS_DIR]   (default: $MODELS_DIR, then .env, then the
# compose default). About 66 GB. Needs the `hf` CLI (pip install -U huggingface_hub).
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -z "${1:-}" && -z "${MODELS_DIR:-}" && -f .env ]]; then
    MODELS_DIR=$(sed -n 's/^MODELS_DIR=//p' .env | tail -1)
fi
DEST=${1:-${MODELS_DIR:-/mnt/shared/huggingface/comfyui}}
REPO=Comfy-Org/Wan_2.2_ComfyUI_Repackaged
STAGING="$DEST/.wan22-download"

FILES=(
    diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors
    diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors
    diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors
    diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors
    text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
    vae/wan_2.1_vae.safetensors
    loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors
    loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors
    loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors
    loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors
)

for file in "${FILES[@]}"; do
    target="$DEST/$file"
    if [[ -f "$target" ]]; then
        echo "have $file"
        continue
    fi
    echo "downloading $file"
    hf download "$REPO" "split_files/$file" --local-dir "$STAGING" >/dev/null
    mkdir -p "$(dirname "$target")"
    mv "$STAGING/split_files/$file" "$target"
done
rm -rf "$STAGING"
echo "Wan 2.2 files are in $DEST"
