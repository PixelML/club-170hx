#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (official OOTB MXFP4+MXFP8) on 4x 80 GiB CMP 170HX (sm_80)
# Uses the official public vLLM image pinned by digest + source-only bind-mounted overlay.
set -euo pipefail

ARM="${1:-arm5-dspark-nogemv}"
shift || true

IMG="${IMG:-vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e}"
NAME="${NAME:-dsv41-1214}"
PORT="${PORT:-8040}"
MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to local DeepSeek-V4.1-Flash-1214 snapshot directory}"
OVERLAY_DIR="${OVERLAY_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CACHE_DIR="${CACHE_DIR:-${OVERLAY_DIR}/cache}"
mkdir -p "${CACHE_DIR}/tilelang"

FAST_OPS=0; HOSTAR=0; HOTCACHE=0; DSPARK_K=0; DISABLE_GEMV_PACK=0; DRAFT_LM_QUANT=""
CG_MODE="FULL_DECODE_ONLY"; ASYNC=1; MAX_SEQS=8; MAX_BATCHED=2048; GPU_UTIL=0.97
CG_SIZES='[1,2,4,8]'

case "$ARM" in
  arm0-baseline)
    CG_MODE="PIECEWISE"; ASYNC=0; MAX_SEQS=4; CG_SIZES=""
    ;;
  arm1-graphs)
    ;;
  arm2-triton)
    FAST_OPS=1
    ;;
  arm3-hostar)
    FAST_OPS=1; HOSTAR=1
    ;;
  arm4-engram)
    FAST_OPS=1; HOSTAR=1; HOTCACHE=1
    ;;
  arm5-dspark-nogemv)
    FAST_OPS=1; HOSTAR=1; HOTCACHE=1; DSPARK_K=5; DISABLE_GEMV_PACK=1; GPU_UTIL=0.985
    ;;
  arm5b-dspark-nvfp4head)
    FAST_OPS=1; HOSTAR=1; HOTCACHE=1; DSPARK_K=5; DISABLE_GEMV_PACK=1; GPU_UTIL=0.99; DRAFT_LM_QUANT="nvfp4"
    ;;
  *)
    echo "Unknown ARM: $ARM" >&2
    exit 2
    ;;
esac

GPU_UTIL="${GPU_UTIL_OVERRIDE:-$GPU_UTIL}"
MAX_SEQS="${MAX_SEQS_OVERRIDE:-$MAX_SEQS}"
MAX_LEN="${MAX_LEN:-65536}"
ENGRAM_CACHE_BITS="${VLLM_DSV41_ENGRAM_CACHE_BITS:-22}"
ENGRAM_IO_THREADS="${VLLM_DSV41_ENGRAM_IO_THREADS:-$([ "$HOTCACHE" = 1 ] && echo 64 || echo 16)}"

if [ -n "$CG_SIZES" ]; then
  COMP_CFG="{\"cudagraph_mode\":\"${CG_MODE}\",\"custom_ops\":[\"none\"],\"decode_cudagraph_capture_request_sizes\":${CG_SIZES}}"
else
  COMP_CFG="{\"cudagraph_mode\":\"${CG_MODE}\",\"custom_ops\":[\"none\"]}"
fi

EXTRA_VLLM=()
[ "$ASYNC" = "1" ] && EXTRA_VLLM+=(--async-scheduling)
if [ "$DSPARK_K" -gt 0 ]; then
  if [ -n "$DRAFT_LM_QUANT" ]; then
    EXTRA_VLLM+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK_K},\"draft_lm_head_quantization\":\"${DRAFT_LM_QUANT}\"}")
  else
    EXTRA_VLLM+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK_K}}")
  fi
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
sleep 3

exec docker run -d --init --name "$NAME" \
  --device nvidia.com/gpu=all \
  --ulimit memlock=-1 \
  --shm-size 16g \
  -p "0.0.0.0:${PORT}:${PORT}" \
  -v "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash-1214:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  -v "${CACHE_DIR}/tilelang:/root/.tilelang" \
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang \
  -v "${OVERLAY_DIR}/engram.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/common/engram.py:ro" \
  -v "${OVERLAY_DIR}/vocab_parallel_embedding.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:ro" \
  -v "${OVERLAY_DIR}/moe_align_block_size.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/moe_align_block_size.py:ro" \
  -v "${OVERLAY_DIR}/fused_moe_activation.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/activation.py:ro" \
  -v "${OVERLAY_DIR}/_custom_ops.py:/usr/local/lib/python3.14/dist-packages/vllm/_custom_ops.py:ro" \
  -v "${OVERLAY_DIR}/attention.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/attention.py:ro" \
  -v "${OVERLAY_DIR}/sm80_dsv41_ops.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/sm80_dsv41_ops.py:ro" \
  -v "${OVERLAY_DIR}/sm80_fast_ops.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/sm80_fast_ops.py:ro" \
  -v "${OVERLAY_DIR}/sm80_engram_hostcb.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/sm80_engram_hostcb.py:ro" \
  -v "${OVERLAY_DIR}/cuda_communicator.py:/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py:ro" \
  -v "${OVERLAY_DIR}/dsv41_host_shm_all_reduce.py:/usr/local/lib/python3.14/dist-packages/dsv41_host_shm_all_reduce.py:ro" \
  -v "${OVERLAY_DIR}/dspark.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia/dspark.py:ro" \
  -v "${OVERLAY_DIR}/quantization.py:/usr/local/lib/python3.14/dist-packages/vllm/models/deepseek_v41/nvidia/quantization.py:ro" \
  -e VLLM_DSV41_ENGRAM_DISK=1 \
  -e "VLLM_DSV41_ENGRAM_IO_THREADS=${ENGRAM_IO_THREADS}" \
  -e "VLLM_DSV41_ENGRAM_HOTCACHE=${HOTCACHE}" \
  -e "VLLM_DSV41_ENGRAM_CACHE_BITS=${ENGRAM_CACHE_BITS}" \
  -e "VLLM_SM80_FAST_OPS=${FAST_OPS}" \
  -e "VLLM_HOST_ALLREDUCE=${HOSTAR}" \
  -e "VLLM_DSV41_DISABLE_GEMV_PACK=${DISABLE_GEMV_PACK}" \
  -e NCCL_P2P_DISABLE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  -e VLLM_ENGINE_ITERATION_TIMEOUT_S=600 \
  "$IMG" \
  /models/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-v4.1-flash \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 4 \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --disable-custom-all-reduce \
  --tokenizer-mode deepseek_v41 \
  --trust-remote-code \
  --compilation-config "$COMP_CFG" \
  --kernel-config '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"],"rotary_embedding":["native"],"rotary_embedding_query_only":["native"]}}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  "${EXTRA_VLLM[@]}" \
  "$@"
