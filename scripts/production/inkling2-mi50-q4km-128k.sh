#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Inkling-2-Mini production launch script for AMD Instinct MI50 32GB (gfx906): 128k context
# Model: Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf (lossless BF16 loop gates, native NVFP4 experts)
# Notes:
#   - Uses CPU sampling (do NOT enable --backend-sampling in non-speculative mode on gfx906)
#   - Binds to 127.0.0.1 by default; override HOST=0.0.0.0 only with LLAMA_API_KEY set
# Usage: bash inkling2-mi50-q4km-128k.sh [port] [host]
set -euo pipefail

PORT="${1:-${PORT:-8081}}"
HOST="${2:-${HOST:-127.0.0.1}}"
if [ -n "${LLAMA_SERVER_BIN:-}" ]; then
  BIN="$LLAMA_SERVER_BIN"
elif [ -x "${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-mi50/bin/llama-server" ]; then
  BIN="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-mi50/bin/llama-server"
elif [ -x "${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server" ]; then
  BIN="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
elif [ -x "$HOME/Packages/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server" ]; then
  BIN="$HOME/Packages/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
else
  BIN="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
fi
MODEL="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf}"

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ "$HOST" != "::1" ] && [ -z "${LLAMA_API_KEY:-}" ]; then
  echo "ERROR: Refusing to bind non-loopback host '$HOST' without LLAMA_API_KEY set." >&2
  exit 1
fi

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
unset INKLING2_FAST_DEV_LAYERS INKLING2_OUTPUT_DEV
# Phase 6.4 verified baseline defaults; set INKLING2_ENABLE_P65_P66=1 to opt into experimental Phase 6.5/6.6 switches
P65_DEFAULT="${INKLING2_ENABLE_P65_P66:-0}"
export INKLING2_SWA_KV_Q8="${INKLING2_SWA_KV_Q8:-$P65_DEFAULT}"
export INKLING2_SERVER_CKPT_EQUAL="${INKLING2_SERVER_CKPT_EQUAL:-$P65_DEFAULT}"
export INKLING2_SERVER_CKPT_PINNED="${INKLING2_SERVER_CKPT_PINNED:-$P65_DEFAULT}"
export GGML_CUDA_INK2_FWHT_DPP="${GGML_CUDA_INK2_FWHT_DPP:-$P65_DEFAULT}"
export GGML_CUDA_INK2_FUSE_V2="${GGML_CUDA_INK2_FUSE_V2:-$P65_DEFAULT}"
export GGML_CUDA_INK2_MOE_RPB="${GGML_CUDA_INK2_MOE_RPB:-4}"
export GGML_CUDA_INK2_GQA3_MAX_Q="${GGML_CUDA_INK2_GQA3_MAX_Q:-32}"

EXTRA_ARGS=()
if [ -n "${LLAMA_API_KEY:-}" ]; then
  EXTRA_ARGS+=(--api-key "$LLAMA_API_KEY")
fi

exec "$BIN" \
  -m "$MODEL" \
  -ngl 99 -fa 1 -c 131072 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2 \
  --jinja \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}"
