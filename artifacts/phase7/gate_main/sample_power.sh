#!/usr/bin/env bash
# High-rate power/clock sampler for the dual-AMD lab (5 Hz).
# usage: sample_power.sh <out.csv> <seconds>
set -u
out="$1"; secs="${2:-600}"
MI50=/sys/class/drm/card1/device
X7900=/sys/class/drm/card2/device
hm() { ls -d "$1"/hwmon/hwmon* 2>/dev/null | head -1; }
H0=$(hm "$MI50"); H1=$(hm "$X7900")
pwr() { local h="$1"; if [[ -r "$h/power1_average" ]]; then cat "$h/power1_average"; elif [[ -r "$h/power1_input" ]]; then cat "$h/power1_input"; else echo 0; fi; }
sclk() { local d="$1"; awk '/\*/{print $2; exit}' "$d/pp_dpm_sclk" 2>/dev/null || echo NA; }
echo "ts,mi50_w,x7900_w,mi50_sclk,x7900_sclk,mi50_temp_j,x7900_temp_j,mi50_busy,x7900_busy,mi50_vram_b,x7900_vram_b" > "$out"
end=$(( $(date +%s) + secs ))
while [[ $(date +%s) -lt $end ]]; do
  echo "$(date +%s%3N),$(pwr "$H0"),$(pwr "$H1"),$(sclk "$MI50"),$(sclk "$X7900"),$(awk '{printf "%.1f", $1/1000}' "$H0/temp2_input" 2>/dev/null || echo 0),$(awk '{printf "%.1f", $1/1000}' "$H1/temp2_input" 2>/dev/null || echo 0),$(cat "$MI50/gpu_busy_percent" 2>/dev/null || echo NA),$(cat "$X7900/gpu_busy_percent" 2>/dev/null || echo NA),$(cat "$MI50/mem_info_vram_used" 2>/dev/null || echo 0),$(cat "$X7900/mem_info_vram_used" 2>/dev/null || echo 0)" >> "$out"
  sleep 0.2
done
