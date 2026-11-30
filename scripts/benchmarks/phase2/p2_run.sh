#!/bin/bash
# 阶段二（方案 B）llama-server 实流压测编排
# usage: p2_run.sh <hip|vulkan> <port> <ctx> <ub> <depths> <needle_depth>
set -u
BACKEND=$1; PORT=$2; CTX=$3; UB=$4; DEPTHS=$5; ND=$6; EXTRA=${7:-}
MODEL=${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/thinkingmachines_Inkling-2-Mini-Q6_K.gguf
TAG=${BACKEND}_c${CTX}_ub${UB}
[ -n "$EXTRA" ] && TAG=${TAG}_$(echo "$EXTRA" | tr -cd 'a-zA-Z0-9' | cut -c1-20)
SRVLOG=/tmp/p2_server_$TAG.log
VRLOG=/tmp/p2_vram_$TAG.log
OUT=/tmp/p2_flow_$TAG.json
# 自动探测 MI50 所在 DRM card（PCI 0c:00.0），免疫重启枚举漂移
MI_CARD=""
for d in /sys/class/drm/card*/; do
  if readlink -f "${d}device" 2>/dev/null | grep -q "0c:00.0"; then MI_CARD=$(basename "$d"); break; fi
done
[ -z "$MI_CARD" ] && MI_CARD=card0
echo "MI50_CARD:$MI_CARD"
VR_CARD1=/sys/class/drm/$MI_CARD/device/mem_info_vram_used

rm -f "$VRLOG" "$OUT"
( while :; do echo "$(date +%s) $(cat $VR_CARD1 2>/dev/null)"; sleep 1; done >> "$VRLOG" ) &
SPID=$!

if [ "$BACKEND" = "hip" ]; then
  BIN=$HOME/packages/llama.cpp/build-hip/bin/llama-server
  export HIP_VISIBLE_DEVICES=0
else
  BIN=$HOME/packages/llama.cpp/build-vulkan/bin/llama-server
  export GGML_VK_VISIBLE_DEVICES=1
fi

$BIN -m $MODEL -ngl 99 -fa 1 -c $CTX -np 1 -b 2048 -ub $UB $EXTRA \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

ok=0
for i in $(seq 1 420); do
  if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 $LPID 2>/dev/null; then echo "SERVER_DIED_EARLY"; break; fi
  sleep 1
done

if [ $ok -eq 1 ]; then
  echo "SERVER_READY ctx=$CTX ub=$UB port=$PORT backend=$BACKEND"
  python3 /tmp/p2_flow.py --port $PORT --card $MI_CARD --depths "$DEPTHS" --needle-depth $ND --out "$OUT" 2>&1
else
  echo "SERVER_HEALTH_FAILED"
fi

kill $LPID 2>/dev/null; wait $LPID 2>/dev/null
kill $SPID 2>/dev/null
MAX=$(awk 'NF==2 {if($2>m) m=$2} END {print m+0}' "$VRLOG")
echo "VRAM_PEAK_BYTES:$MAX"
echo "SRV_TAIL:"
tail -6 "$SRVLOG"
echo "FLOW_JSON:"
cat "$OUT" 2>/dev/null
