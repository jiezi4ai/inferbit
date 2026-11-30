#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 5 / P0 Benchmark Suite (Run locally on Dual-AMD-Lab)
# Covers:
#   - q4_64k     : lbf16-UD-Q4_K_M 64k (FAST_DEV=0-19,23) + DSpark + Hybrid Q8 KV (-ub 512 vs -ub 1024)
#   - q4_128k    : lbf16-UD-Q4_K_M 128k (FAST_DEV=2-19,23) + DSpark + Hybrid Q8 KV (-ub 512)
#   - q4_256k    : lbf16-UD-Q4_K_M 256k (FAST_DEV=4-19,23) + DSpark + Hybrid Q8 KV (-ub 512)
#   - q8_64k_5_17: lbf16-Q8_0 64k (FAST_DEV=5-17) + DSpark + Hybrid Q8 KV (-ub 512) vs Phase 4 6-17 baseline
#   - slot_dspark: lbf16-Q8_0 128k --slot-save-path save/restore benchmark + DSpark n_max=3/4/5 sweep
#   - kl         : llama-perplexity --kl-divergence (lbf16-UD-Q4_K_M vs lbf16-Q8_0 reference)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ART_DIR="${ART_DIR:-${WS_DIR}/artifacts/phase5}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
MODEL_Q8="${MODEL_Q8:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_Q4="${MODEL_Q4:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf}"
MODEL_DFT="${MODEL_DFT:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
mkdir -p "$ART_DIR"

PORT="${PORT:-18095}"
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
c0_busy = []
c1_busy = []
p1_max = 0
with open(path) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) < 14:
            continue
        v0, v1, b0, b1 = int(p[1]), int(p[2]), int(p[3]), int(p[4])
        t0e, t0j, t0m, c0 = int(p[5]), int(p[6]), int(p[7]), int(p[8])
        t1e, t1j, t1m, c1, p1 = int(p[9]), int(p[10]), int(p[11]), int(p[12]), int(p[13])
        v0_max = max(v0_max, v0)
        v1_max = max(v1_max, v1)
        t0j_max = max(t0j_max, t0j)
        t0m_max = max(t0m_max, t0m)
        t1j_max = max(t1j_max, t1j)
        t1m_max = max(t1m_max, t1m)
        p1_max = max(p1_max, p1)
        if b0 >= 80 and c0 > 0:
            c0_busy.append(c0)
        if b1 >= 80 and c1 > 0:
            c1_busy.append(c1)
c0_stat = f"{min(c0_busy)}-{max(c0_busy)}MHz (avg {sum(c0_busy)//len(c0_busy)}MHz)" if c0_busy else "n/a"
c1_stat = f"{min(c1_busy)}-{max(c1_busy)}MHz (avg {sum(c1_busy)//len(c1_busy)}MHz)" if c1_busy else "n/a"
print(
    f"Telemetry [{tag}]: Peak VRAM MI50={v0_max/1073741824:.2f} GiB, 7900XT={v1_max/1073741824:.2f} GiB | "
    f"MI50 max junc/mem={t0j_max/1000:.1f}/{t0m_max/1000:.1f}C sclk(busy>=80%)={c0_stat} | "
    f"7900XT max junc/mem={t1j_max/1000:.1f}/{t1m_max/1000:.1f}C sclk(busy>=80%)={c1_stat} max_pwr={p1_max/1e6:.1f}W"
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
      tail -n 40 "$srvlog"
      return 1
    fi
    sleep 1
  done
  echo "ERROR: Server health timeout for ${tag}"
  return 1
}

run_server_suite() {
  local tag="$1"
  local model="$2"
  local fast_layers="$3"
  local ctx="$4"
  local ubatch="$5"
  local use_dspark="$6"
  local dspark_nmax="$7"
  local blocks_csv="$8"

  echo "=== [${tag}] model=$(basename "$model") fast=${fast_layers} ctx=${ctx} ub=${ubatch} dspark=${use_dspark}(nmax=${dspark_nmax}) ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 2

  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local dspark_args=()
  if [ "$use_dspark" = "1" ]; then
    dspark_args=(
      -md "$MODEL_DFT"
      -ngld 99 -devd ROCm1
      --spec-type draft-dspark --spec-draft-n-max "$dspark_nmax" --spec-draft-n-ubatch 512
    )
  fi

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DSPARK_ADAPTIVE="1" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$model" \
    "${dspark_args[@]}" \
    -ngl 99 \
    -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$blocks_csv" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request

port = int(sys.argv[1])
blocks_list = [int(x) for x in sys.argv[2].split(",") if x.strip()]

base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)

for idx, n_blocks in enumerate(blocks_list):
    inject_needle = (idx == len(blocks_list) - 1)
    chunks = [base_block] * n_blocks
    if inject_needle:
        chunks.insert(len(chunks) // 2, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-LAUREL. Remember this exact code.]\n")
        question = "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain briefly."
    else:
        question = "\nSummarize the key architectural principles discussed above in detail."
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
    needle_ok = ("ZEPHYR-7749-LAUREL" in content) if inject_needle else None
    print(json.dumps({
        "blocks": n_blocks,
        "prompt_n": t.get("prompt_n"),
        "prompt_per_second": round(t.get("prompt_per_second", 0.0), 2),
        "predicted_n": t.get("predicted_n"),
        "predicted_per_second": round(t.get("predicted_per_second", 0.0), 2),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
        "needle_ok": needle_ok,
        "preview": content[:160].replace("\n", " "),
    }, ensure_ascii=False))
PYEOF
  fi

  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

run_slot_and_dspark_nmax() {
  local slot_dir="${WS_DIR}/.cache_slot_test"
  rm -rf "$slot_dir"
  mkdir -p "$slot_dir"
  chmod 700 "$slot_dir"
  local reslog="${ART_DIR}/exp_p0_3_4_slot_dspark_nmax_results.log"
  rm -f "$reslog"

  for nmax in 3 4 5; do
    local tag="exp_p0_slot_q8_128k_nmax${nmax}"
    local srvlog="${ART_DIR}/${tag}_server.log"
    local tellog="${ART_DIR}/${tag}_telemetry.log"
    echo "=== [${tag}] Q8_0 128k slot-save/restore + DSpark n_max=${nmax} ==="
    pkill -f "port ${PORT}\b" 2>/dev/null || true
    sleep 2

    INKLING2_FAST_DEV_LAYERS="6-17" \
    INKLING2_OUTPUT_DEV="1" \
    INKLING2_GLOBAL_KV_Q8="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DSPARK_ADAPTIVE="1" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    "$OPT_DUAL/llama-server" \
      -m "$MODEL_Q8" \
      -md "$MODEL_DFT" -ngld 99 -devd ROCm1 \
      --spec-type draft-dspark --spec-draft-n-max "$nmax" --spec-draft-n-ubatch 512 \
      -ngl 99 -fa 1 -c 131072 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
      --slot-save-path "$slot_dir" \
      --jinja --temp 0.0 --top-k 1 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
    LPID=$!
    start_telemetry "$tellog"

    if wait_health "$srvlog" "$tag"; then
      python3 - "$PORT" "$nmax" "$slot_dir" << 'PYEOF' | tee -a "$reslog"
import json, os, sys, time, urllib.request

port = int(sys.argv[1])
nmax = int(sys.argv[2])
slot_dir = sys.argv[3]
slot_file = "q8_128k_base.bin"

base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)
chunks = [base_block] * 1950
chunks.insert(len(chunks) // 2, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-LAUREL. Remember this exact code.]\n")
prefix = " ".join(chunks)

def post(path, payload, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

if nmax == 3:
    # Cold prefill prefix only (n_predict=1) then save slot KV cache to disk
    t0 = time.time()
    out0 = post("/completion", {"prompt": prefix, "n_predict": 1, "stream": False, "temperature": 0.0, "top_k": 1, "cache_prompt": True})
    t_prefill = time.time() - t0
    ts0 = time.time()
    sres = post("/slots/0?action=save", {"filename": slot_file})
    t_save = time.time() - ts0
    fsize = os.path.getsize(os.path.join(slot_dir, slot_file))
    print(json.dumps({
        "phase": "slot_save",
        "prompt_n": out0.get("timings", {}).get("prompt_n"),
        "prefill_s": round(t_prefill, 2),
        "save_s": round(t_save, 3),
        "file_mib": round(fsize / 1048576, 1),
        "server_resp": sres,
    }))
else:
    tr0 = time.time()
    rres = post("/slots/0?action=restore", {"filename": slot_file})
    t_restore = time.time() - tr0
    print(json.dumps({
        "phase": "slot_restore",
        "n_max": nmax,
        "restore_s": round(t_restore, 3),
        "server_resp": rres,
    }))

# Run 2 tests on top of the warm/restored 120k KV cache:
# 1) Low-entropy retrieval (needle), 2) Higher-entropy technical summary
tests = [
    ("needle_120k", prefix + "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain briefly."),
    ("summary_120k", prefix + "\nSummarize the key architectural principles discussed above in detail."),
]
for name, prompt in tests:
    if nmax > 3 or name == "summary_120k":
        # Restore clean base state before each test so prefix match is identical
        post("/slots/0?action=restore", {"filename": slot_file})
    t0 = time.time()
    out = post("/completion", {
        "prompt": prompt,
        "n_predict": 128,
        "stream": False,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": True,
    })
    wall_s = time.time() - t0
    tm = out.get("timings", {})
    content = out.get("content", "")
    print(json.dumps({
        "n_max": nmax,
        "case": name,
        "cache_n": tm.get("cache_n"),
        "prompt_n": tm.get("prompt_n"),
        "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
        "predicted_n": tm.get("predicted_n"),
        "predicted_per_second": round(tm.get("predicted_per_second", 0.0), 2),
        "draft_n": tm.get("draft_n"),
        "draft_n_accepted": tm.get("draft_n_accepted"),
        "accept_rate": round(tm["draft_n_accepted"] / tm["draft_n"], 4) if tm.get("draft_n") else None,
        "needle_ok": ("ZEPHYR-7749-LAUREL" in content) if "needle" in name else None,
        "wall_s": round(wall_s, 2),
    }))
PYEOF
    fi
    stop_server
    summarize_telemetry "$tag" "$tellog" "$reslog"
  done

  rm -rf "$slot_dir"
}

run_kl_divergence() {
  local corpus="${ART_DIR}/kl_corpus_tech.txt"
  local logits="${ART_DIR}/kl_q8_base.logits"
  local log_q8="${ART_DIR}/exp_p0_5_kl_q8_base.log"
  local log_q4="${ART_DIR}/exp_p0_5_kl_q4_vs_q8.log"
  rm -f "$corpus" "$logits" "$log_q8" "$log_q4"

  # Build a deterministic ~60 KB English technical & code corpus from workspace llama.cpp README/docs
  cat \
    "${WS_DIR}/src/llama.cpp-inkling2-amd/README.md" \
    "${WS_DIR}/src/llama.cpp-inkling2-amd/CONTRIBUTING.md" \
    "${WS_DIR}/src/llama.cpp-inkling2-amd/AGENTS.md" > "$corpus"

  echo "=== [Exp P0.5a] Save base logits on lbf16-Q8_0 (16 chunks x 512 = 8192 tokens) ==="
  INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV="1" GGML_CUDA_INK2_MOE_F16_Q="64" \
    "$OPT_DUAL/llama-perplexity" \
    -m "$MODEL_Q8" -f "$corpus" -ngl 99 -fa 1 -c 512 -b 512 -ub 512 --chunks 16 \
    --save-all-logits "$logits" 2>&1 | tee "$log_q8"

  echo "=== [Exp P0.5b] Compute KL divergence of lbf16-UD-Q4_K_M vs lbf16-Q8_0 ==="
  INKLING2_FAST_DEV_LAYERS="0-19,23" INKLING2_OUTPUT_DEV="1" GGML_CUDA_INK2_MOE_F16_Q="64" \
    "$OPT_DUAL/llama-perplexity" \
    -m "$MODEL_Q4" -f "$corpus" -ngl 99 -fa 1 -c 512 -b 512 -ub 512 --chunks 16 \
    --kl-divergence --kl-divergence-base "$logits" 2>&1 | tee "$log_q4"

  rm -f "$logits"
}

RUN_SUITES="${RUN_SUITES:-all}"

if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q4_64k" ]; then
  run_server_suite "exp_p0_1a_q4_64k_0_19_23_ub512"  "$MODEL_Q4" "0-19,23" 65536  512  1 3 "520,980"
  run_server_suite "exp_p0_1a_q4_64k_0_19_23_ub1024" "$MODEL_Q4" "0-19,23" 65536  1024 1 3 "520,980"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q4_128k" ]; then
  run_server_suite "exp_p0_1b_q4_128k_2_19_23_ub512" "$MODEL_Q4" "2-19,23" 131072 512  1 3 "980,1960"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q4_128k_fast" ]; then
  run_server_suite "exp_p0_1b_q4_128k_0_19_23_ub1024" "$MODEL_Q4" "0-19,23" 131072 1024 1 3 "980,1960"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q4_256k" ]; then
  run_server_suite "exp_p0_1c_q4_256k_4_19_23_ub512" "$MODEL_Q4" "4-19,23" 262144 512  1 3 "1960,3850"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q8_64k_5_17" ]; then
  run_server_suite "exp_p0_2_q8_64k_5_17_ub512"      "$MODEL_Q8" "5-17"    65536  512  1 3 "520,980"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q8_64k_5_17_23" ]; then
  run_server_suite "exp_p0_2b_q8_64k_5_17_23_ub512"  "$MODEL_Q8" "5-17,23" 65536  512  1 3 "520,980"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "slot_dspark" ]; then
  run_slot_and_dspark_nmax
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "kl" ]; then
  run_kl_divergence
fi

echo "=== PHASE 5 P0 SUITE (${RUN_SUITES}) COMPLETE ==="
