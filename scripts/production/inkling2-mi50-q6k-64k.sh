#!/bin/bash
# Legacy baseline launch script: AMD Instinct MI50 32GB single-GPU Q6_K 64k context (Plan B historical baseline)
# Notes:
#   - Retained for historical comparison; prefer inkling2-dual-q8-*.sh or inkling2-mi50-q4km-*.sh for production
#   - Binds to 127.0.0.1 by default; override HOST=0.0.0.0 only with LLAMA_API_KEY set
# Usage: bash inkling2-mi50-q6k-64k.sh [port] [host]
set -euo pipefail

PORT="${1:-${PORT:-8081}}"
HOST="${2:-${HOST:-127.0.0.1}}"
BIN="${LLAMA_SERVER_BIN:-$HOME/Packages/llama.cpp/build-hip/bin/llama-server}"
MODEL="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/thinkingmachines_Inkling-2-Mini-Q6_K.gguf}"

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ "$HOST" != "::1" ] && [ -z "${LLAMA_API_KEY:-}" ]; then
  echo "ERROR: Refusing to bind non-loopback host '$HOST' without LLAMA_API_KEY set." >&2
  exit 1
fi

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
unset INKLING2_FAST_DEV_LAYERS INKLING2_OUTPUT_DEV

EXTRA_ARGS=()
if [ -n "${LLAMA_API_KEY:-}" ]; then
  EXTRA_ARGS+=(--api-key "$LLAMA_API_KEY")
fi

REASONING_EFFORT="${INKLING2_REASONING_EFFORT:-low}"      # Options: none / minimal / low / medium / high
REASONING_BUDGET="${INKLING2_REASONING_BUDGET:-4096}"     # Keep strictly smaller than client max_tokens (-1 to disable)
REASONING_BUDGET_MSG="${INKLING2_REASONING_BUDGET_MSG:-Enough thinking. Now output the final answer or call the next tool directly.}"
TEMP="${INKLING2_TEMP:-0.6}"                              # 0.6 recommended for coding/agent; set 1.0 for creative chat

exec "$BIN" \
  -m "$MODEL" \
  -ngl 99 -fa 1 -c 65536 -np 1 -b 2048 -ub 512 \
  --jinja \
  --temp "$TEMP" --top-p 1.0 --top-k 0 --min-p 0.0 \
  --reasoning-effort "$REASONING_EFFORT" \
  --reasoning-budget "$REASONING_BUDGET" \
  --reasoning-budget-message "$REASONING_BUDGET_MSG" \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}"
