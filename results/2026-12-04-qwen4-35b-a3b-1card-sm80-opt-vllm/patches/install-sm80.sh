#!/usr/bin/env bash
# install-sm80.sh [SITE_PACKAGES_ROOT]
#
# Installs the PixelML SM80 (CMP 170HX / A100) Qwen4-35B-A3B optimization tree
# (PixelML/sm80vllm@c2bd4bf33c599624346165b319f126727018536b) onto
# vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
# from source (zero .so blobs in git; compiles libsm80_qwen4_rej.so via nvcc -arch=sm_80).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE_ROOT="${1:-/usr/local/lib/python3.14/dist-packages}"

python3 "$SCRIPT_DIR/apply_sm80_overlay.py" "$SITE_ROOT"
echo "[install-sm80] Ready at $SITE_ROOT (sm80vllm@c2bd4bf33c599624346165b319f126727018536b)"
