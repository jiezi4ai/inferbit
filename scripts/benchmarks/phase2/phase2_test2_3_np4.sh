#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase II Test 2.3: Multi-concurrency throughput benchmark (-np 4 -kvu)
set -u
BIN=${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-mi50/bin
MODEL=${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf
PORT=8081
CARD=""
for d in /sys/class/drm/card*/; do
  if readlink -f "${d}device" 2>/dev/null | grep -q "0c:00.0"; then CARD=$(basename "$d"); break; fi
done
[ -z "$CARD" ] && CARD=card0

wait_server() {
  for i in $(seq 1 480); do
    curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1 && return 0
    kill -0 $LPID 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

echo "=== Test 2.3: llama-server -np 4 -kvu -c 32768 -b 2048 -ub 1024 --ctx-checkpoints 2 ==="
SRVLOG=/tmp/phase2_test2_3_srv_np4.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -ngl 99 -fa 1 -c 32768 -np 4 -kvu -b 2048 -ub 1024 --ctx-checkpoints 2 \
  --jinja --temp 0.7 --top-p 0.95 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  grep -E "n_slots|n_ctx_slot|kv_unified|checkpoint" "$SRVLOG" | head -n 10
  python3 /tmp/p2_concurrent.py --port $PORT --card $CARD --out /tmp/phase2_test2_3_np4.json
else
  echo "NP4_SERVER_FAILED"; tail -n 20 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
echo "TEST_2_3_DONE"
