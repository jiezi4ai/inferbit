#!/bin/bash
CARD_DIR=/sys/class/drm/card1/device/mem_info_vram_used
MAX=0
while true; do
  if [ -f "$CARD_DIR" ]; then
    VAL=$(cat "$CARD_DIR")
    if [ "$VAL" -gt "$MAX" ]; then
      MAX=$VAL
      echo "$MAX" > $HOME/max_vram_card1.txt
    fi
  fi
  sleep 0.2
done
