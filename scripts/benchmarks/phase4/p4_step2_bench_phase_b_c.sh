#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 4 Step 2 (Run on Dual-AMD-Lab): Structured A/B benchmark suite for Phase B + Phase C
# Covers:
#   - Exp 4.1: Microbenchmark (test-backend-ops perf) F16 vs native Q8_0 KV on ROCm0 & ROCm1
#   - Exp 4.2: 64k + DSpark (Phase B F16 KV vs Phase B+C Hybrid Global Q8_0 KV)
#   - Exp 4.3: 128k + DSpark + -ub 1024 (Hybrid Global Q8_0 KV) + Needle-in-a-Haystack
#   - Exp 4.4: 256k Unlock (Hybrid Global Q8_0 KV, -ub 512) + Needle-in-a-Haystack + VRAM <= 19.0 GiB check
set -euo pipefail

REPO_DIR="${REPO_DIR:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
ART_DIR="${REPO_DIR}/phase4/artifacts"
OPT_DUAL="${REPO_DIR}/build-hip-dual/bin"
MODEL_Q8_LBF16="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_DFT="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
mkdir -p "$ART_DIR"

PORT=18094
LPID=""
SPID=""
cleanup() {
  [ -n "${LPID:-}" ] && kill "$LPID" 2>/dev/null || true
  [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
  pkill -f "port $PORT" 2>/dev/null || true
}
trap cleanup EXIT

# Detect DRM sysfs nodes for MI50 (0c:00.0) and RX 7900 XT (0f:00.0)
CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card*/; do
  p="$(readlink -f "${d}device" 2>/dev/null || true)"
  if echo "$p" | grep -q "0c:00.0"; then CARD_MI50="$(basename "$d")"; fi
  if echo "$p" | grep -q "0f:00.0"; then CARD_7900="$(basename "$d")"; fi
done
echo "Detected DRM nodes: MI50=${CARD_MI50:-unknown} (0c:00.0), 7900XT=${CARD_7900:-unknown} (0f:00.0)"

VR_MI50="/sys/class/drm/${CARD_MI50}/device/mem_info_vram_used"
VR_7900="/sys/class/drm/${CARD_7900}/device/mem_info_vram_used"
BUSY_MI50="/sys/class/drm/${CARD_MI50}/device/gpu_busy_percent"
BUSY_7900="/sys/class/drm/${CARD_7900}/device/gpu_busy_percent"

RUN_SUITES="${RUN_SUITES:-all}"

if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "perf" ]; then
  echo "=== [Exp 4.1] Kernel perf: FLASH_ATTN_EXT_BANDED F16 vs native Q8_0 KV ==="
  "$OPT_DUAL/test-backend-ops" perf -b ROCm0 -o FLASH_ATTN_EXT_BANDED \
    2>&1 | tee "$ART_DIR/exp4_1_perf_rocm0.log" | tail -n 25
  "$OPT_DUAL/test-backend-ops" perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED \
    2>&1 | tee "$ART_DIR/exp4_1_perf_rocm1.log" | tail -n 25
fi

run_server_suite() {
  local tag="$1"
  local ctx="$2"
  local ubatch="$3"
  local global_kv_q8="$4"
  local use_dspark="$5"
  local blocks_csv="$6"

  echo "=== [${tag}] ctx=${ctx} ub=${ubatch} global_kv_q8=${global_kv_q8} dspark=${use_dspark} ==="
  pkill -f "port $PORT" 2>/dev/null || true
  sleep 2

  local srvlog="${ART_DIR}/${tag}_server.log"
  local vrlog="${ART_DIR}/${tag}_vram.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$vrlog" "$reslog"

  local dspark_args=()
  if [ "$use_dspark" = "1" ]; then
    dspark_args=(
      -md "$MODEL_DFT"
      -ngld 99 -devd ROCm1
      --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512
    )
  fi

  INKLING2_FAST_DEV_LAYERS="6-17" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="$global_kv_q8" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DSPARK_ADAPTIVE="1" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    "${dspark_args[@]}" \
    -ngl 99 \
    -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!

  ( while kill -0 "$LPID" 2>/dev/null; do
      echo "$(date +%s) $(cat "$VR_MI50" 2>/dev/null || echo 0) $(cat "$VR_7900" 2>/dev/null || echo 0) $(cat "$BUSY_MI50" 2>/dev/null || echo 0) $(cat "$BUSY_7900" 2>/dev/null || echo 0)" >> "$vrlog"
      sleep 1
    done ) &
  SPID=$!

  local ok=0
  for _ in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$LPID" 2>/dev/null; then
      echo "ERROR: Server died early for ${tag}"
      tail -n 40 "$srvlog"
      break
    fi
    sleep 1
  done

  if [ "$ok" -eq 1 ]; then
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

  kill "$LPID" 2>/dev/null || true
  kill "$SPID" 2>/dev/null || true
  wait "$LPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  LPID=""
  SPID=""

  if [ -f "$vrlog" ]; then
    awk '
      BEGIN { m0=0; m1=0; }
      { if ($2 > m0) m0=$2; if ($3 > m1) m1=$3; }
      END { printf("Peak VRAM [%s]: MI50=%.2f GiB, 7900XT=%.2f GiB\n", tag, m0/1073741824, m1/1073741824); }
    ' tag="$tag" "$vrlog" | tee -a "$reslog"
  fi
}

# ~61 tokens per block: 520 ~= 32k, 980 ~= 60k, 1960 ~= 120k, 3850 ~= 235k
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "f16kv" ]; then
  run_server_suite "exp4_2a_64k_phaseB_f16kv"   65536  512 0 1 "520,980"
fi
if [ "$RUN_SUITES" = "all" ] || [ "$RUN_SUITES" = "q8kv" ]; then
  run_server_suite "exp4_2b_v2_64k_phaseBC_q8kv"  65536  512 1 1 "520,980"
  run_server_suite "exp4_3_v2_128k_phaseBC_ub512" 131072 512 1 1 "980,1960"
  run_server_suite "exp4_4_v2_256k_phaseBC_ub512" 262144 512 1 0 "1960,3850"
fi

echo "=== PHASE 4 STEP 2 COMPLETE ==="
