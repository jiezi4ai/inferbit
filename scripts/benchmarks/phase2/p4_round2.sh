#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# 阶段B-Plus 步骤4 第二轮: A) pp16384@ub1024  B) DSpark逐步耗时归因  C) n_max=2+greedy
#                       D) 64k 实流+Needle  E) 128k 探索
set -u
BIN=${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-mi50/bin
MODEL=${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf
DRAFT=${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf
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

gen() { # $1 n_predict $2 temp
  curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d "{\"prompt\":\"Write a detailed travel diary about a week spent in Kyoto, describing temples, food, weather and people.\",\"n_predict\":$1,\"stream\":false,\"temperature\":$2,\"top_p\":1.0,\"top_k\":0,\"min_p\":0.0}" \
    | python3 -c '
import sys, json
d = json.load(sys.stdin)
t = d.get("timings", {})
n, ms = t.get("predicted_n"), t.get("predicted_ms")
print("TG n=%s tg=%.2f" % (n, 1000.0*n/ms if n and ms else -1))
'
}

echo "=== A: pp16384 @ -ub 1024 ==="
HIP_VISIBLE_DEVICES=0 $BIN/llama-bench -m $MODEL -ngl 99 -fa 1 -b 2048 -ub 1024 \
  -p 16384 -n 128 -r 2 2>&1 | grep -E 'pp16384|tg128|rror'

echo "=== B: DSpark STEP_LOG (n_max=3, backend-sampling) ==="
SRVLOG=/tmp/p4_srv_steplog.log
INKLING2_STEP_LOG=1 HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -md $DRAFT -ngl 99 -ngld 99 --spec-type draft-dspark \
  --spec-draft-n-max 3 --spec-draft-n-ubatch 512 -fa 1 -c 32768 -b 2048 -ub 512 \
  --backend-sampling --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d '{"prompt":"Hello","n_predict":16,"stream":false}' > /dev/null
  echo "RUN temp1.0:"; gen 384 1.0
  echo "STEP_STATS:"
  grep '^step ' "$SRVLOG" | awk '{k=$2"_"$3; c[k]++; s1[k]+=$6; s2[k]+=$9}
    END {for (k in c) printf "  ctx%s n=%s count=%d avg_since=%.0fus avg_decode=%.0fus\n", substr(k,1,6), substr(k,index(k,"_")+1), c[k], s1[k]/c[k], s2[k]/c[k]}' | sort
  echo "SAMPLE_LINES:"
  grep '^step ' "$SRVLOG" | tail -n 6
else
  echo "B_SERVER_FAILED"; tail -n 5 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null

echo "=== C: DSpark n_max=2 (temp1 + greedy) ==="
SRVLOG=/tmp/p4_srv_nmax2.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -md $DRAFT -ngl 99 -ngld 99 --spec-type draft-dspark \
  --spec-draft-n-max 2 --spec-draft-n-ubatch 512 -fa 1 -c 32768 -b 2048 -ub 512 \
  --backend-sampling --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d '{"prompt":"Hello","n_predict":16,"stream":false}' > /dev/null
  echo "RUN temp1.0:";  gen 384 1.0
  echo "RUN temp1.0(2):"; gen 384 1.0
  echo "RUN greedy:";    gen 384 0.0
else
  echo "C_SERVER_FAILED"; tail -n 5 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null

echo "=== D: 64k real-flow + needle (no drafter) ==="
SRVLOG=/tmp/p4_srv_64k.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -ngl 99 -fa 1 -c 65536 -b 2048 -ub 512 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  python3 /tmp/p2_flow.py --port $PORT --card $CARD --depths 2110,16096,64019 \
    --needle-depth 64000 --out /tmp/p4_flow_64k.json 2>&1 | tail -n 25
  echo "FLOW_JSON:"; cat /tmp/p4_flow_64k.json 2>/dev/null
else
  echo "D_SERVER_FAILED"; tail -n 8 "$SRVLOG"
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null

echo "=== E: 128k exploration ==="
SRVLOG=/tmp/p4_srv_128k.log
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -ngl 99 -fa 1 -c 131072 -b 2048 -ub 512 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
if wait_server; then
  python3 /tmp/p2_flow.py --port $PORT --card $CARD --depths 120000 \
    --needle-depth 100000 --out /tmp/p4_flow_128k.json 2>&1 | tail -n 25
  echo "FLOW_JSON:"; cat /tmp/p4_flow_128k.json 2>/dev/null
else
  echo "E_SERVER_FAILED"; grep -iE 'alloc|oom|error' "$SRVLOG" | tail -n 5
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
echo "ALL_DONE"
