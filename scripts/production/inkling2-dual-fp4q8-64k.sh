#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Production startup script for Inkling-2-Mini lbf16-NativeFP4-Q8 (64k Context) on Dual-AMD-Lab
# Phase 6.3 Flagship Hybrid: 100% official native NVFP4 experts (blk.0..19) + 100% full Q8_0/BF16/F32 on blk.20..23 & non-expert layers
# Default (INKLING2_64K_SINGLE_GPU=1): Pure single-GPU RX 7900 XT (HIP_VISIBLE_DEVICES=1, all 24 layers + K8V4 global KV, 0 PCIe hops, MI50 idle @ 22W)
# Fallback (INKLING2_64K_SINGLE_GPU=0): Heterogeneous dual-GPU (MI50 blk.22 + 7900 XT blk.0..21,23 + Q8_0 global KV)
# Notes:
#   - DRAFTER supports: dflash2_ngram (default; per-slot isolated via INKLING2_NGRAM_ISOLATE=1, multi-tenant safe), dflash2, dspark, none
#   - Probabilistic rejection sampling (--spec-draft-sampling probabilistic) is enabled by default for temp > 0 (AVX2+FMA vectorized softmax)
#   - Do NOT enable --backend-sampling on the target model
#   - Binds to 127.0.0.1 by default; override HOST=0.0.0.0 only with LLAMA_API_KEY set
#   - Optional SLOT_SAVE_PATH enables disk KV cache save/restore (chmod 700 enforced)
# Usage: bash inkling2-dual-fp4q8-64k.sh [port] [host] [ctx]
set -euo pipefail

PORT="${1:-${PORT:-8080}}"
HOST="${2:-${HOST:-127.0.0.1}}"
CTX="${3:-${CTX:-65536}}"
DRAFTER="${DRAFTER:-dflash2_ngram}"
SINGLE_GPU_64K="${INKLING2_64K_SINGLE_GPU:-1}"

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ -z "${LLAMA_API_KEY:-}" ]; then
  echo "ERROR: Refusing to bind non-loopback host '$HOST' without LLAMA_API_KEY set." >&2
  exit 1
fi

if [ "$SINGLE_GPU_64K" = "1" ]; then
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"
  DRAFT_DEV="${INKLING2_DRAFT_DEV:-ROCm0}"
  export INKLING2_GLOBAL_KV_Q8="${INKLING2_GLOBAL_KV_Q8:-k8v4}"
else
  export INKLING2_FAST_DEV_LAYERS="${INKLING2_FAST_DEV_LAYERS:-0-21,23}"
  export INKLING2_OUTPUT_DEV="1"
  DRAFT_DEV="${INKLING2_DRAFT_DEV:-ROCm1}"
  export INKLING2_GLOBAL_KV_Q8="${INKLING2_GLOBAL_KV_Q8:-1}"
fi
export INKLING2_IMPLICIT_CAUSAL_MASK="${INKLING2_IMPLICIT_CAUSAL_MASK:-1}"
export INKLING2_FAR_DECODE_MAX_Q="${INKLING2_FAR_DECODE_MAX_Q:-8}"
export INKLING2_DFLASH_SWA_TAIL_ONLY="${INKLING2_DFLASH_SWA_TAIL_ONLY:-1}"
export INKLING2_DFLASH2_ADAPTIVE="${INKLING2_DFLASH2_ADAPTIVE:-1}"
export INKLING2_DFLASH2_CTX_AWARE="${INKLING2_DFLASH2_CTX_AWARE:-1}"
export INKLING2_DFLASH2_GREEDY_P_MIN="${INKLING2_DFLASH2_GREEDY_P_MIN:-0.0}"
export INKLING2_NGRAM_ISOLATE="${INKLING2_NGRAM_ISOLATE:-1}"
export INKLING2_DSPARK_ADAPTIVE="${INKLING2_DSPARK_ADAPTIVE:-1}"
export GGML_CUDA_INK2_MMA_FAR_MIN_Q="${GGML_CUDA_INK2_MMA_FAR_MIN_Q:-4}"
export GGML_CUDA_INK2_MOE_F16_Q="64"
export GGML_CUDA_INK2_MOE_RPB="4"
export GGML_CUDA_INK2_MOE_LDS1_Q8="${GGML_CUDA_INK2_MOE_LDS1_Q8:-1}"
export GGML_CUDA_INK2_MOE_MMVQ_SITU="${GGML_CUDA_INK2_MOE_MMVQ_SITU:-1}"
export GGML_CUDA_INK2_MOE_SITU_RPB="${GGML_CUDA_INK2_MOE_SITU_RPB:-2}"

BIN="${LLAMA_SERVER_BIN:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server}"
MODEL="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
UBATCH="${INKLING2_UBATCH:-1024}"

EXTRA_ARGS=()
case "$DRAFTER" in
  dflash2_ngram)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type ngram-mod,draft-dflash2
      --spec-ngram-mod-n-match "${INKLING2_NGRAM_MATCH:-12}"
      --spec-ngram-mod-n-min "${INKLING2_NGRAM_MIN:-3}"
      --spec-ngram-mod-n-max "${INKLING2_NGRAM_MAX:-7}"
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-7}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-64}"
    )
    ;;
  dflash2)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type draft-dflash2
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-7}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-64}"
    )
    ;;
  dspark)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type draft-dspark
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-3}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-512}"
    )
    ;;
  none)
    ;;
  *)
    echo "ERROR: Unsupported DRAFTER='$DRAFTER' (expected: dflash2_ngram, dflash2, dspark, none)." >&2
    exit 1
    ;;
esac

if [ -n "${LLAMA_API_KEY:-}" ]; then
  EXTRA_ARGS+=(--api-key "$LLAMA_API_KEY")
fi
if [ -n "${SLOT_SAVE_PATH:-}" ]; then
  mkdir -p "$SLOT_SAVE_PATH"
  chmod 700 "$SLOT_SAVE_PATH"
  EXTRA_ARGS+=(--slot-save-path "$SLOT_SAVE_PATH")
fi

exec "$BIN" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 -c "$CTX" -b 2048 -ub "$UBATCH" -np 1 --ctx-checkpoints 2 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}"
