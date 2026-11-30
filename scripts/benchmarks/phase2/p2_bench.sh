#!/bin/bash
# 阶段二（方案 B）llama-bench 包装：MI50 单卡 + VRAM 峰值采样
# usage: p2_bench.sh <hip|vulkan> [cardN]
set -u
BACKEND=$1
# 自动探测 MI50 所在 DRM card（PCI 0c:00.0），免疫重启枚举漂移
CARD=""
for d in /sys/class/drm/card*/; do
  if readlink -f "${d}device" 2>/dev/null | grep -q "0c:00.0"; then CARD=$(basename "$d"); break; fi
done
[ -z "$CARD" ] && CARD=card0
echo "MI50_CARD:$CARD"
MODEL=${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/thinkingmachines_Inkling-2-Mini-Q6_K.gguf
VR=/sys/class/drm/$CARD/device/mem_info_vram_used
LOG=/tmp/p2_bench_${BACKEND}.log
VRLOG=/tmp/p2_vram_bench_${BACKEND}.log

if [ "$BACKEND" = "hip" ]; then
  BIN=$HOME/Packages/llama.cpp/build-hip/bin/llama-bench
  export HIP_VISIBLE_DEVICES=0
elif [ "$BACKEND" = "vulkan" ]; then
  BIN=$HOME/Packages/llama.cpp/build-vulkan/bin/llama-bench
  export GGML_VK_VISIBLE_DEVICES=1
else
  echo "unknown backend $BACKEND"; exit 1
fi

rm -f "$VRLOG" "$LOG"
( while :; do echo "$(date +%s) $(cat $VR 2>/dev/null)"; sleep 2; done >> "$VRLOG" ) &
SPID=$!

{
  echo "=== Phase2 方案B llama-bench backend=$BACKEND card=$CARD start $(date '+%F %T') ==="
  $BIN -m $MODEL -ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,16384 -n 128 -r 2 2>&1
  echo "BENCH_EXIT:$?"
} >> "$LOG"

kill $SPID 2>/dev/null
MAX=$(awk 'NF==2 {if($2>m) m=$2} END {print m}' "$VRLOG")
echo "VRAM_PEAK_BYTES:$MAX" >> "$LOG"
echo "=== done $(date '+%F %T') ===" >> "$LOG"
cat "$LOG"
