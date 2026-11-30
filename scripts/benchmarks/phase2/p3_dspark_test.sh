#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# 阶段B-Plus 步骤4: DSpark 投机解码实流测试 (MI50 gfx906, inkling2-amd build)
set -u
PORT=8081
CARD=""
for d in /sys/class/drm/card*/; do
  if readlink -f "${d}device" 2>/dev/null | grep -q "0c:00.0"; then CARD=$(basename "$d"); break; fi
done
[ -z "$CARD" ] && CARD=card0
VR=/sys/class/drm/$CARD/device/mem_info_vram_used
SRVLOG=/tmp/p3_server_dspark.log
VRLOG=/tmp/p3_vram_dspark.log
rm -f "$VRLOG" "$SRVLOG"

cd ${REPO_ROOT}/src/llama.cpp-inkling2-amd
HIP_VISIBLE_DEVICES=0 ./build-hip-mi50/bin/llama-server \
  -m ${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -md ${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -ngld 99 --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
  -fa 1 -c 32768 -b 2048 -ub 512 --backend-sampling \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

( while :; do echo "$(date +%s) $(cat $VR 2>/dev/null)"; sleep 1; done >> "$VRLOG" ) &
SPID=$!

ok=0
for i in $(seq 1 420); do
  if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 $LPID 2>/dev/null; then echo "SERVER_DIED_EARLY"; break; fi
  sleep 1
done
echo "SERVER_READY:$ok"

if [ $ok -eq 1 ]; then
  # warmup
  curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d '{"prompt":"Hello","n_predict":16,"stream":false}' > /dev/null

  PROMPT='Write a detailed travel diary about a week spent in Kyoto, describing the temples, the food, the weather and the people you met.'
  for run in 1 2 3; do
    echo "RUN:$run"
    curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
      -d "{\"prompt\":\"$PROMPT\",\"n_predict\":384,\"stream\":false,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0.0}" \
      | python3 -c '
import sys, json
d = json.load(sys.stdin)
t = d.get("timings", {})
n  = t.get("predicted_n")
ms = t.get("predicted_ms")
if n and ms:
    print("TG_RESULT n=%s tg=%.2f (prompt_n=%s prompt_ms=%s)" % (n, 1000.0*n/ms, t.get("prompt_n"), t.get("prompt_ms")))
else:
    print("TG_RESULT parse_failed keys=%s" % list(d.keys()))
'
  done
  echo "METRICS:"
  curl -s http://127.0.0.1:$PORT/metrics | grep -iE 'spec|draft|accept|tokens_per_second' | head -n 12
fi

kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
kill $SPID 2>/dev/null
MAX=$(awk 'NF==2 {if($2>m) m=$2} END {print m+0}' "$VRLOG")
echo "VRAM_PEAK_BYTES:$MAX"
echo "SRV_TAIL:"
grep -iE 'dspark|spec|error|warn' "$SRVLOG" | tail -n 10
