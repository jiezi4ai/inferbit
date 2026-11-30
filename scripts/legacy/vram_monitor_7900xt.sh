#!/bin/bash
CARD_FILE=/sys/class/drm/card2/device/mem_info_vram_used
OUT_FILE=$HOME/vram_peak_7900xt.txt
echo 0 > $OUT_FILE
MAX=0
while true; do
  if [ -f "$CARD_FILE" ]; then
    VAL=$(cat "$CARD_FILE")
    if [ "$VAL" -gt "$MAX" ]; then
      MAX=$VAL
      echo "$MAX" > $OUT_FILE
    fi
  fi
  sleep 0.1
done
