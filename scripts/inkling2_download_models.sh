#!/usr/bin/env bash
# Inkling-2-Mini ModelScope 批量下载脚本（方案 A-D，运行于 Dual-AMD-Lab）
# 用法: nohup bash download_models.sh &
set -u
MS=$HOME/miniconda3/bin/modelscope
D=${INKLING2_MODEL_DIR:-$HOME/Models}/VLM/Inkling-2-Mini
LOG="$D/download.log"
STATUS="$D/status.txt"
mkdir -p "$D"
: > "$STATUS"
exec >>"$LOG" 2>&1
echo "=== batch start $(date '+%F %T') ==="

dl() {  # repo file outname expect_size
  local repo="$1" file="$2" out="$3" expect="$4" got tries=0
  echo "[$(date '+%F %T')] START $repo/$file -> $out"
  while [ "$tries" -lt 3 ]; do
    tries=$((tries + 1))
    if "$MS" download --model "$repo" "$file" --local_dir "$D"; then break; fi
    echo "[$(date '+%F %T')] RETRY $tries for $file"
    sleep 10
  done
  got=$(find "$D" -name "$(basename "$file")" -not -path "*/.*" | head -1)
  if [ -z "$got" ]; then
    echo "FAIL $out" >> "$STATUS"
    return 1
  fi
  if [ "$got" != "$D/$out" ]; then mv -f "$got" "$D/$out"; fi
  local sz
  sz=$(stat -c%s "$D/$out" 2>/dev/null || echo 0)
  if [ "$sz" -eq "$expect" ]; then
    echo "OK $out $sz" >> "$STATUS"
    echo "[$(date '+%F %T')] DONE $out ($sz bytes)"
  else
    echo "SIZE_MISMATCH $out got=$sz expect=$expect" >> "$STATUS"
    echo "[$(date '+%F %T')] SIZE_MISMATCH $out got=$sz expect=$expect"
  fi
}

# 方案 D 投机头（已试跑完成，会秒过校验）
dl unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf dspark-Inkling-2-Mini-Q8_0.gguf 402278560
# 多模态视觉投影器
dl unsloth/Inkling-2-Mini-GGUF mmproj-F16.gguf mmproj-F16.gguf 639348160
# 方案 A/D 稳健主力（Mainline_Support inkling2_loop 布局，需重命名 .gguf）
dl unsloth/Inkling-2-Mini-GGUF "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file" Inkling-2-Mini-UD-IQ4_XS.gguf 15733756512
# 方案 A/D 满血 4-bit
dl unsloth/Inkling-2-Mini-GGUF "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file" Inkling-2-Mini-UD-Q4_K_M.gguf 16610544608
# 方案 B：MI50 32G 高精度 Q6_K
dl bartowski/thinkingmachines_Inkling-2-Mini-GGUF thinkingmachines_Inkling-2-Mini-Q6_K.gguf thinkingmachines_Inkling-2-Mini-Q6_K.gguf 24699073600
# 方案 C：双卡 Q8_0
dl ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-Q8_0.gguf Inkling-2-Mini-Q8_0.gguf 27820099264

echo "ALL_DONE $(date '+%F %T')" >> "$STATUS"
echo "=== batch end $(date '+%F %T') ==="
