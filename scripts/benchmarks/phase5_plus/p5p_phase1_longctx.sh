#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 5 Plus - Phase 1 Long-Context Benchmark Suite (64k / 128k / 256k, 50% Needle + Dual-GPU Telemetry)
# Validates Components 1-4: Upstream v1.1.0 + DFlash2 + Opt-1B (Implicit Causal Mask) + Opt-1C+ + Opt-2B (K8V4 / Q4_0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ART_DIR="${ART_DIR:-${WS_DIR}/artifacts/phase5_plus/longctx}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
MODEL_Q8="${MODEL_Q8:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_Q4="${MODEL_Q4:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
MODEL_DSPARK="${MODEL_DSPARK:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
mkdir -p "$ART_DIR"

PORT="${PORT:-18097}"
LPID=""
SPID=""
cleanup() {
  [ -n "${LPID:-}" ] && kill "$LPID" 2>/dev/null || true
  [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
  pkill -f "port ${PORT}\b" 2>/dev/null || true
}
trap cleanup EXIT

# Detect DRM & hwmon sysfs paths by PCI BDF (MI50=0c:00.0, 7900XT=0f:00.0)
CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card[0-9]*/; do
  p="$(readlink -f "${d}device" 2>/dev/null || true)"
  if echo "$p" | grep -q "0c:00.0"; then CARD_MI50="$(basename "$d")"; fi
  if echo "$p" | grep -q "0f:00.0"; then CARD_7900="$(basename "$d")"; fi
done
echo "Detected DRM nodes: MI50=${CARD_MI50:-unknown} (0c:00.0), 7900XT=${CARD_7900:-unknown} (0f:00.0)"

DEV_MI50="/sys/class/drm/${CARD_MI50}/device"
DEV_7900="/sys/class/drm/${CARD_7900}/device"
HW_MI50="$(ls -d "${DEV_MI50}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
HW_7900="$(ls -d "${DEV_7900}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"

start_telemetry() {
  local logfile="$1"
  echo "# ts vram0_b vram1_b busy0 busy1 t0_edge_mc t0_junc_mc t0_mem_mc sclk0_mhz t1_edge_mc t1_junc_mc t1_mem_mc sclk1_mhz pwr1_uw" > "$logfile"
  ( while kill -0 "$LPID" 2>/dev/null; do
      local ts v0 v1 b0 b1 t0e t0j t0m c0 t1e t1j t1m c1 p1
      ts="$(date +%s)"
      v0="$(cat "${DEV_MI50}/mem_info_vram_used" 2>/dev/null || echo 0)"
      v1="$(cat "${DEV_7900}/mem_info_vram_used" 2>/dev/null || echo 0)"
      b0="$(cat "${DEV_MI50}/gpu_busy_percent" 2>/dev/null || echo 0)"
      b1="$(cat "${DEV_7900}/gpu_busy_percent" 2>/dev/null || echo 0)"
      t0e="$(cat "${HW_MI50}/temp1_input" 2>/dev/null || echo 0)"
      t0j="$(cat "${HW_MI50}/temp2_input" 2>/dev/null || echo 0)"
      t0m="$(cat "${HW_MI50}/temp3_input" 2>/dev/null || echo 0)"
      c0="$(awk '/\*/ {gsub(/Mhz/,"",$2); print $2; exit}' "${DEV_MI50}/pp_dpm_sclk" 2>/dev/null || echo 0)"
      t1e="$(cat "${HW_7900}/temp1_input" 2>/dev/null || echo 0)"
      t1j="$(cat "${HW_7900}/temp2_input" 2>/dev/null || echo 0)"
      t1m="$(cat "${HW_7900}/temp3_input" 2>/dev/null || echo 0)"
      c1="$(awk '/\*/ {gsub(/Mhz/,"",$2); print $2; exit}' "${DEV_7900}/pp_dpm_sclk" 2>/dev/null || echo 0)"
      p1="$(cat "${HW_7900}/power1_average" 2>/dev/null || echo 0)"
      echo "$ts $v0 $v1 $b0 $b1 $t0e $t0j $t0m ${c0:-0} $t1e $t1j $t1m ${c1:-0} $p1" >> "$logfile"
      sleep 1
    done ) &
  SPID=$!
}

summarize_telemetry() {
  local tag="$1"
  local logfile="$2"
  local outlog="$3"
  [ -f "$logfile" ] || return 0
  python3 - "$tag" "$logfile" << 'PYEOF' | tee -a "$outlog"
import sys
tag, path = sys.argv[1], sys.argv[2]
v0_max = v1_max = 0
t0j_max = t0m_max = t1j_max = t1m_max = 0
p1_max = 0
with open(path) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) < 14:
            continue
        v0, v1 = int(p[1]), int(p[2])
        t0j, t0m = int(p[6]), int(p[7])
        t1j, t1m, p1 = int(p[10]), int(p[11]), int(p[13])
        v0_max = max(v0_max, v0)
        v1_max = max(v1_max, v1)
        t0j_max = max(t0j_max, t0j)
        t0m_max = max(t0m_max, t0m)
        t1j_max = max(t1j_max, t1j)
        t1m_max = max(t1m_max, t1m)
        p1_max = max(p1_max, p1)
redline = "OK" if (v1_max / 1073741824.0) <= 19.0 else "EXCEEDED_19G_REDLINE"
print(
    f"Telemetry [{tag}]: Peak VRAM MI50={v0_max/1073741824:.2f} GiB, 7900XT={v1_max/1073741824:.2f} GiB ({redline}) | "
    f"MI50 max junc/mem={t0j_max/1000:.1f}/{t0m_max/1000:.1f}C | "
    f"7900XT max junc/mem={t1j_max/1000:.1f}/{t1m_max/1000:.1f}C max_pwr={p1_max/1e6:.1f}W"
)
PYEOF
}

stop_server() {
  [ -n "${LPID:-}" ] && kill "$LPID" 2>/dev/null || true
  [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
  [ -n "${LPID:-}" ] && wait "$LPID" 2>/dev/null || true
  [ -n "${SPID:-}" ] && wait "$SPID" 2>/dev/null || true
  LPID=""
  SPID=""
  sleep 2
}

wait_health() {
  local srvlog="$1"
  local tag="$2"
  for _ in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$LPID" 2>/dev/null; then
      echo "ERROR: Server died early for ${tag}"
      tail -n 30 "$srvlog"
      return 1
    fi
    sleep 1
  done
  echo "ERROR: Server health timeout for ${tag}"
  return 1
}

run_case() {
  local tag="$1"
  local model="$2"
  local fast_layers="$3"
  local ctx="$4"
  local ubatch="$5"
  local kv_mode="$6"
  local drafter="$7"
  local draft_nmax="$8"
  local n_blocks="$9"

  echo ""
  echo "=== [${tag}] model=$(basename "$model") fast=${fast_layers} ctx=${ctx} ub=${ubatch} kv=${kv_mode} drafter=${drafter}(n=${draft_nmax}) blocks=${n_blocks} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 2

  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local draft_args=()
  if [ "$drafter" = "dflash2" ]; then
    draft_args=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 --spec-type draft-dflash2 --spec-draft-n-max "$draft_nmax")
  elif [ "$drafter" = "dspark" ]; then
    draft_args=(-md "$MODEL_DSPARK" -ngld 99 -devd ROCm1 --spec-type draft-dspark --spec-draft-n-max "$draft_nmax" --spec-draft-n-ubatch 512)
  fi

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="$kv_mode" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DSPARK_ADAPTIVE="1" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$model" \
    "${draft_args[@]}" \
    -ngl 99 \
    -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$n_blocks" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request

port = int(sys.argv[1])
n_blocks = int(sys.argv[2])

base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)

chunks = [base_block] * n_blocks
chunks.insert(len(chunks) // 2, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-LAUREL. Remember this exact code.]\n")
question = "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain briefly."
prompt = " ".join(chunks) + question

req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=json.dumps({
        "prompt": prompt,
        "n_predict": 128,
        "stream": False,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=1800) as resp:
    out = json.loads(resp.read().decode("utf-8"))
t = out.get("timings", {})
content = out.get("content", "")
needle_ok = "ZEPHYR-7749-LAUREL" in content
dn = t.get("draft_n", 0) or 0
da = t.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "blocks": n_blocks,
    "prompt_n": t.get("prompt_n"),
    "prompt_per_second": round(t.get("prompt_per_second", 0.0), 2),
    "predicted_n": t.get("predicted_n"),
    "predicted_per_second": round(t.get("predicted_per_second", 0.0), 2),
    "draft_n": dn,
    "draft_n_accepted": da,
    "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0,
    "needle_ok": needle_ok,
    "preview": content[:140].replace("\n", " "),
}, ensure_ascii=False))
PYEOF
  fi

  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

TARGETS="${1:-all}"

if [ "$TARGETS" = "all" ] || [ "$TARGETS" = "q8" ]; then
  run_case "p1_q8_64k_dflash2_q8kv"  "$MODEL_Q8" "5-17,23"  65536  512 "1"    "dflash2" 7 980
  run_case "p1_q8_128k_dflash2_k8v4" "$MODEL_Q8" "5-17,23" 131072  512 "k8v4" "dflash2" 7 1960
  run_case "p1_q8_256k_dflash2_k8v4" "$MODEL_Q8" "5-17,23" 262144  512 "k8v4" "dflash2" 7 3850
  run_case "p1_q8_256k_dflash2_q4kv" "$MODEL_Q8" "5-17,23" 262144  512 "q4_0" "dflash2" 7 3850
fi

if [ "$TARGETS" = "all" ] || [ "$TARGETS" = "q4" ]; then
  run_case "p1_q4_64k_dflash2_q8kv"  "$MODEL_Q4" "0-19,23"  65536 1024 "1"    "dflash2" 7 980
  run_case "p1_q4_128k_dflash2_k8v4" "$MODEL_Q4" "0-19,23" 131072 1024 "k8v4" "dflash2" 7 1960
  run_case "p1_q4_256k_dflash2_k8v4" "$MODEL_Q4" "2-19,23" 262144  512 "k8v4" "dflash2" 7 3850
fi

if [ "$TARGETS" = "safe_tune" ]; then
  run_case "p1_q8_128k_6_17_23_k8v4" "$MODEL_Q8" "6-17,23" 131072  512 "k8v4" "dflash2" 7 1960
  run_case "p1_q8_256k_6_17_23_q4kv" "$MODEL_Q8" "6-17,23" 262144  512 "q4_0" "dflash2" 7 3850
  run_case "p1_q8_256k_7_17_23_k8v4" "$MODEL_Q8" "7-17,23" 262144  512 "k8v4" "dflash2" 7 3850
  run_case "p1_q4_256k_0_19_23_k8v4" "$MODEL_Q4" "0-19,23" 262144  512 "k8v4" "dflash2" 7 3850
fi

echo ""
echo "=== Idle VRAM check ==="
echo "MI50 idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_MI50}/mem_info_vram_used")"
echo "7900XT idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_7900}/mem_info_vram_used")"
echo "=== PHASE 1 LONGCTX SUITE COMPLETE ==="
