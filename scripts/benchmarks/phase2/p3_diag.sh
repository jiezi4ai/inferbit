#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# 阶段B-Plus 步骤4诊断: ① DSpark 接受率与无backend-sampling对照 ② Q8 GEMV 调参扫描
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
VR=/sys/class/drm/$CARD/device/mem_info_vram_used

echo "=== PART A: DSpark without --backend-sampling, full metrics ==="
SRVLOG=/tmp/p3_srv_dspark_nobs.log
rm -f "$SRVLOG"
cd ${REPO_ROOT}/src/llama.cpp-inkling2-amd
HIP_VISIBLE_DEVICES=0 $BIN/llama-server \
  -m $MODEL -md $DRAFT \
  -ngl 99 -ngld 99 --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
  -fa 1 -c 32768 -b 2048 -ub 512 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!
( while :; do echo "$(date +%s) $(cat $VR 2>/dev/null)"; sleep 1; done > /tmp/p3_vram_dspark_nobs.log ) &
SPID=$!
ok=0
for i in $(seq 1 420); do
  if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 $LPID 2>/dev/null; then echo "SERVER_DIED_EARLY"; break; fi
  sleep 1
done
echo "SERVER_READY:$ok"
if [ $ok -eq 1 ]; then
  curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d '{"prompt":"Hello","n_predict":16,"stream":false}' > /dev/null
  PROMPT='Write a detailed travel diary about a week spent in Kyoto, describing the temples, the food, the weather and the people you met.'
  for run in 1 2; do
    echo "RUN:$run"
    curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
      -d "{\"prompt\":\"$PROMPT\",\"n_predict\":384,\"stream\":false,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0.0}" \
      | python3 -c '
import sys, json
d = json.load(sys.stdin)
t = d.get("timings", {})
n, ms = t.get("predicted_n"), t.get("predicted_ms")
print("TG_NOBS n=%s tg=%.2f" % (n, 1000.0*n/ms if n and ms else -1))
'
  done
  echo "METRICS_SPEC:"
  curl -s http://127.0.0.1:$PORT/metrics | grep -viE '^#' | grep -iE 'spec|draft|accept' | head -n 15
fi
kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
kill $SPID 2>/dev/null

echo ""
echo "=== PART B: Q8 GEMV wave64 tuning sweep (tg128 only) ==="
cd ${REPO_ROOT}/src/llama.cpp-inkling2-amd
for CFG in \
  "BASE::" \
  "NR4:GGML_CUDA_INK2_Q8_NR=4,4,2,2,2,2,2,2,2:" \
  "WPB8:GGML_CUDA_INK2_Q8_WPB=1,8,8,4,4,4,4,4,4:" \
  "NR4WPB8:GGML_CUDA_INK2_Q8_NR=4,4,2,2,2,2,2,2,2 GGML_CUDA_INK2_Q8_WPB=1,8,8,4,4,4,4,4,4:" ; do
  NAME="${CFG%%:*}"; REST="${CFG#*:}"; ENVS="${REST%%:*}"
  echo "--- $NAME (env: $ENVS) ---"
  env HIP_VISIBLE_DEVICES=0 $ENVS $BIN/llama-bench \
    -m $MODEL -ngl 99 -fa 1 -b 2048 -ub 512 -p 0 -n 128 -r 2 2>&1 | grep -E 'tg128|error'
done
echo "ALL_DONE"
