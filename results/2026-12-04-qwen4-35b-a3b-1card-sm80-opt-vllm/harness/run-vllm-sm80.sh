#!/usr/bin/env bash
# One-command launcher for Qwen4-35B-A3B-NVFP4 on 1x NVIDIA CMP 170HX (64 GiB, sm_80, 140 W)
# Supports 262,144 context default (BF16 KV, max decode speed) or CONTEXT_LEN=1048576 KV_DTYPE=fp8 (1M-ctx fit).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
MODEL_DIR="${MODEL_DIR:-/models/qwen4-35b-a3b/nvfp4}"
CACHE_DIR="${CACHE_DIR:-/models/qwen4-35b-a3b/cache}"
PORT="${PORT:-18000}"
CONTEXT_LEN="${CONTEXT_LEN:-262144}"
KV_DTYPE="${KV_DTYPE:-auto}"
MEM_UTIL="${MEM_UTIL:-0.93}"

mkdir -p "$CACHE_DIR"/{humming_r9,hf,vllm,triton,inductor,torch_compile,flashinfer}

EXTRA_KV=()
if [ "$KV_DTYPE" != "auto" ]; then
  EXTRA_KV=(--kv-cache-dtype "$KV_DTYPE")
fi

exec docker run --rm --gpus device=0 --ipc=host --shm-size=16g \
  -p "127.0.0.1:${PORT}:18000" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$CACHE_DIR:/cache" \
  -v "$HERE/patches:/patches:ro" \
  -e HUMMING_CACHE_DIR=/cache/humming_r9 \
  -e HF_HOME=/cache/hf \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TORCH_COMPILE_CACHE_DIR=/cache/torch_compile \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  --entrypoint bash "$IMAGE" -lc "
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
      --engram-config '{\"cpu_offload\":false}' \
      --moe-backend humming \
      --disable-flashinfer-autotune \
      --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}' \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen4 \
      --reasoning-parser qwen4 \
      ${EXTRA_KV[*]:-}
  "
