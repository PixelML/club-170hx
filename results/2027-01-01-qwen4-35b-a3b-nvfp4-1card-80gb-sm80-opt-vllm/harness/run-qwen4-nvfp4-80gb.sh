#!/usr/bin/env bash
# Reproducible single-card 80 GiB CMP 170HX launch for RadixArk/Qwen4-35B-A3B-NVFP4
# Uses pinned vLLM image + PixelML/sm80vllm@c2bd4bf33c599624346165b319f126727018536b (Humming R9 0-ULP + MTP k=2).
#
# Defaults: 262,144 context, BF16 KV cache (1,088,597 KV tokens = 4.15x @ 262K).
# For 1M-context single-card mode (2,480,726 FP8 KV tokens = 2.37x @ 1M):
#   CONTEXT_LEN=1048576 KV_DTYPE=fp8 MEM_UTIL=0.96 bash run-qwen4-nvfp4-80gb.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

IMG="vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
MODEL_DIR="${MODEL_DIR:-/models/qwen4-35b-a3b/nvfp4}"
PATCH_DIR="${PATCH_DIR:-$REPO_ROOT/results/2026-12-04-qwen4-35b-a3b-1card-sm80-opt-vllm/patches}"
CACHE_DIR="${CACHE_DIR:-$PWD/.cache-qwen4-nvfp4-80gb}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18000}"
NAME="${CONTAINER_NAME:-qwen4-nvfp4-80gb}"
CONTEXT_LEN="${CONTEXT_LEN:-262144}"
KV_DTYPE="${KV_DTYPE:-auto}"
MEM_UTIL="${MEM_UTIL:-0.95}"

mkdir -p "$CACHE_DIR"/{humming_r9,hf,vllm,triton,inductor,torch_compile,flashinfer}

KV_FLAG=""
if [ "$KV_DTYPE" != "auto" ]; then
  KV_FLAG="--kv-cache-dtype $KV_DTYPE"
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true

exec docker run --rm --init --name "$NAME" \
  --gpus "device=${GPU_ID}" \
  --shm-size 16g \
  -p "127.0.0.1:${PORT}:18000" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$CACHE_DIR:/cache" \
  -v "$PATCH_DIR:/patches:ro" \
  -e HUMMING_CACHE_DIR=/cache/humming_r9 \
  -e HF_HOME=/cache/hf \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TORCH_COMPILE_CACHE_DIR=/cache/torch_compile \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  --entrypoint bash "$IMG" -lc "
    ln -sfn /cache/humming_r9 /root/.humming &&
    bash /patches/install-sm80.sh &&
    exec vllm serve /model \
      --served-model-name qwen4 \
      --host 0.0.0.0 --port 18000 \
      --trust-remote-code \
      --max-model-len ${CONTEXT_LEN} \
      --max-num-seqs 16 \
      --max-num-batched-tokens 8192 \
      --gpu-memory-utilization ${MEM_UTIL} \
      ${KV_FLAG} \
      --engram-config '{\"cpu_offload\":false}' \
      --moe-backend humming \
      --disable-flashinfer-autotune \
      --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}' \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen4 \
      --reasoning-parser qwen4
  "
