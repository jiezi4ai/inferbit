#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# 阶段 I Test 1.3：64k / 128k 实流补齐 (-ub 1024 -np 1 --ctx-checkpoints 2 --backend-sampling)
set -u
BIN=${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-mi50/bin
MODEL=${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf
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

echo "=== Test 1.3A: 64k real-flow + needle (-c 65536 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2 --backend-sampling) ==="
SRVLOG=/tmp/phase1_test1_3_srv_64k.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -ngl 99 -fa 1 -c 65536 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2 --backend-sampling \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  grep -E "n_slots|n_ctx_slot|checkpoint" "$SRVLOG" | head -n 10
  python3 /tmp/p2_flow.py --port $PORT --card $CARD --depths 2110,16096,64019 \
    --needle-depth 64000 --out /tmp/phase1_test1_3_flow_64k.json 2>&1 | tail -n 25
else
  echo "64K_SERVER_FAILED"; tail -n 15 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null

echo "=== Test 1.3B: 128k real-flow + needle (-c 131072 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2 --backend-sampling) ==="
SRVLOG=/tmp/phase1_test1_3_srv_128k.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -ngl 99 -fa 1 -c 131072 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2 --backend-sampling \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  grep -E "n_slots|n_ctx_slot|checkpoint" "$SRVLOG" | head -n 10
  python3 /tmp/p2_flow.py --port $PORT --card $CARD --depths 120000 \
    --needle-depth 100000 --out /tmp/phase1_test1_3_flow_128k.json 2>&1 | tail -n 25
else
  echo "128K_SERVER_FAILED"; tail -n 15 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
echo "TEST_1_3_DONE"
