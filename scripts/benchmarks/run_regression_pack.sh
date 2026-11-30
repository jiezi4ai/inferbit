#!/usr/bin/env bash
set -euo pipefail

# End-to-end launcher: start Inkling-2-Mini 128k dual-GPU server with Prometheus /metrics,
# run local-llm-regression-pack with speed proxy + AMD GPU sysfs telemetry, and tear down cleanly.
# Usage: bash scripts/benchmarks/run_regression_pack.sh [profile] [tag] [only_suites]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_PACK_DIR="${EVAL_PACK_DIR:-$(cd "${REPO_ROOT}/../local-llm-regression-pack" && pwd)}"

PROFILE="${1:-smoke}"
TAG="${2:-inkling2-128k-fp4q8-${PROFILE}}"
ONLY_SUITES="${3:-}"

if [ -f "${REPO_ROOT}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
export ENABLE_METRICS=1
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"

BIN="${LLAMA_SERVER_BIN:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server}"
MODEL="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"

if [ ! -x "$BIN" ]; then
  echo "ERROR: llama-server binary not executable or missing: $BIN" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "ERROR: Target model GGUF missing: $MODEL" >&2
  exit 1
fi
if [ "${DRAFTER:-dflash2_ngram}" != "none" ] && [ ! -f "$DRAFT_MODEL" ]; then
  echo "ERROR: Draft model GGUF missing: $DRAFT_MODEL" >&2
  exit 1
fi
if [ ! -d "$EVAL_PACK_DIR" ]; then
  echo "ERROR: local-llm-regression-pack directory not found: $EVAL_PACK_DIR" >&2
  exit 1
fi

if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: A service is already listening on http://${HOST}:${PORT}. Stop it or pass another PORT." >&2
  exit 1
fi

LOG_DIR="${EVAL_PACK_DIR}/logs"
mkdir -p "$LOG_DIR"
SERVER_LOG="${LOG_DIR}/${TAG}_llama_server.log"
SERVER_PID=""

cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Stopping llama-server (PID=${SERVER_PID})..."
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting Inkling-2-Mini 128k dual-GPU server on ${HOST}:${PORT} (log: ${SERVER_LOG})..."
bash "${REPO_ROOT}/scripts/production/inkling2-dual-fp4q8-128k.sh" "$PORT" "$HOST" "$CTX" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "Waiting for /health readiness..."
READY=0
for _ in $(seq 1 240); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: llama-server exited prematurely! Last 40 log lines:" >&2
    tail -n 40 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if curl -sf "http://${HOST}:${PORT}/health" | grep -q '"status":"ok"'; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "ERROR: llama-server health check timed out after 240s." >&2
  tail -n 40 "$SERVER_LOG" >&2 || true
  exit 1
fi
echo "llama-server is healthy."

CMD=(
  uv run eval-pack run
  --profile "$PROFILE"
  --tag "$TAG"
  --max-connections 1
  --track-speed
  --monitor-gpu
  --metrics-url "http://${HOST}:${PORT}/metrics"
)
if [ -n "$ONLY_SUITES" ]; then
  CMD+=(--only "$ONLY_SUITES")
fi

echo "Running eval-pack (${PROFILE}, tag=${TAG}, max_connections=1)..."
(
  cd "$EVAL_PACK_DIR"
  TARGET_BASE_URL="http://${HOST}:${PORT}/v1" "${CMD[@]}"
)
