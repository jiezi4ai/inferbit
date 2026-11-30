#!/usr/bin/env bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6.3 Benchmark Suite: P0 (AVX2+FMA Softmax + Lazy Clone), P1-A (64k Single-GPU K8V4),
# P1-B (RDNA3 K8V4 FA + Context-Aware Adaptive), P2 (Per-Slot N-gram Isolation), Final Acceptance.
set -euo pipefail

MODE="${1:-p0}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
PUBLIC_SRC="${PUBLIC_SRC:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
MODEL_FP4Q8="${MODEL_FP4Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
ART_DIR="${ART_DIR:-${REPO_ROOT}/artifacts/phase6/phase63_${MODE}}"
PORT="${PORT:-18190}"
mkdir -p "$ART_DIR"

CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card[0-9]*/; do
  p="$(readlink -f "${d}device" 2>/dev/null || true)"
  if echo "$p" | grep -q "0c:00.0"; then CARD_MI50="$(basename "$d")"; fi
  if echo "$p" | grep -q "0f:00.0"; then CARD_7900="$(basename "$d")"; fi
done
DEV_MI50="/sys/class/drm/${CARD_MI50}/device"
DEV_7900="/sys/class/drm/${CARD_7900}/device"
HWMON_MI50="$(ls -d "${DEV_MI50}"/hwmon/hwmon* | head -n 1)"
HWMON_7900="$(ls -d "${DEV_7900}"/hwmon/hwmon* | head -n 1)"

LPID=""
MON_PID=""

cleanup() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; MON_PID=""; fi
  if [[ -n "$LPID" ]]; then kill "$LPID" 2>/dev/null || true; wait "$LPID" 2>/dev/null || true; LPID=""; fi
}
trap cleanup EXIT

read_temp_c() {
  local p="$1"
  if [[ -r "$p" ]]; then awk '{printf "%.1f", $1/1000.0}' "$p"; else echo "NA"; fi
}

read_pwr_w() {
  local hwm="$1"
  if [[ -r "${hwm}/power1_average" ]]; then
    awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_average" 2>/dev/null || echo "NA"
  elif [[ -r "${hwm}/power1_input" ]]; then
    awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_input" 2>/dev/null || echo "NA"
  else
    echo "NA"
  fi
}

start_telemetry() {
  local outfile="$1"
  echo "ts,mi50_vram_b,rx7900_vram_b,mi50_junc_c,mi50_mem_c,mi50_pwr_w,rx7900_junc_c,rx7900_mem_c,rx7900_pwr_w" > "$outfile"
  (
    while true; do
      local ts v0 v1 t0j t0m p0 t1j t1m p1
      ts="$(date +%s)"
      v0="$(cat "${DEV_MI50}/mem_info_vram_used" 2>/dev/null || echo 0)"
      v1="$(cat "${DEV_7900}/mem_info_vram_used" 2>/dev/null || echo 0)"
      t0j="$(read_temp_c "${HWMON_MI50}/temp2_input")"
      t0m="$(read_temp_c "${HWMON_MI50}/temp3_input")"
      p0="$(read_pwr_w "${HWMON_MI50}")"
      t1j="$(read_temp_c "${HWMON_7900}/temp2_input")"
      t1m="$(read_temp_c "${HWMON_7900}/temp3_input")"
      p1="$(read_pwr_w "${HWMON_7900}")"
      echo "${ts},${v0},${v1},${t0j},${t0m},${p0},${t1j},${t1m},${p1}" >> "$outfile"
      sleep 1
    done
  ) &
  MON_PID=$!
}

stop_server() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; wait "$MON_PID" 2>/dev/null || true; MON_PID=""; fi
  if [[ -n "$LPID" ]]; then kill "$LPID" 2>/dev/null || true; wait "$LPID" 2>/dev/null || true; LPID=""; fi
  sleep 2
}

wait_health() {
  local srvlog="$1" tag="$2"
  for _ in $(seq 1 240); do
    if ! kill -0 "$LPID" 2>/dev/null; then
      echo "ERROR [${tag}]: llama-server exited prematurely!"
      tail -n 30 "$srvlog" || true
      return 1
    fi
    if curl -s "http://127.0.0.1:${PORT}/health" | grep -q '"status":"ok"'; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR [${tag}]: server health timeout"
  return 1
}

summarize_telemetry() {
  local tag="$1" tellog="$2" reslog="$3"
  python3 - "$tag" "$tellog" << 'PYEOF' | tee -a "$reslog"
import csv, sys
tag, path = sys.argv[1], sys.argv[2]
max_v0 = max_v1 = 0
max_t0j = max_t0m = max_t1j = max_t1m = 0.0
max_p0 = max_p1 = 0.0
with open(path) as f:
    for r in csv.DictReader(f):
        try:
            max_v0 = max(max_v0, int(r["mi50_vram_b"]))
            max_v1 = max(max_v1, int(r["rx7900_vram_b"]))
            if r["mi50_junc_c"] != "NA": max_t0j = max(max_t0j, float(r["mi50_junc_c"]))
            if r["mi50_mem_c"]  != "NA": max_t0m = max(max_t0m, float(r["mi50_mem_c"]))
            if r["mi50_pwr_w"]  != "NA": max_p0  = max(max_p0,  float(r["mi50_pwr_w"]))
            if r["rx7900_junc_c"] != "NA": max_t1j = max(max_t1j, float(r["rx7900_junc_c"]))
            if r["rx7900_mem_c"]  != "NA": max_t1m = max(max_t1m, float(r["rx7900_mem_c"]))
            if r["rx7900_pwr_w"]  != "NA": max_p1  = max(max_p1,  float(r["rx7900_pwr_w"]))
        except Exception:
            pass
v0g, v1g = max_v0 / (1024**3), max_v1 / (1024**3)
ok_v1 = "OK" if v1g <= 19.0 else "OVER_REDLINE"
ok_t0 = "OK" if max_t0j <= 88.0 else "OVER_REDLINE"
print(f"Telemetry [{tag}]: Peak VRAM MI50={v0g:.2f} GiB, 7900XT={v1g:.2f} GiB ({ok_v1}) | MI50 max junc/mem={max_t0j:.1f}/{max_t0m:.1f}C ({ok_t0}) max_pwr={max_p0:.1f}W | 7900XT max junc/mem={max_t1j:.1f}/{max_t1m:.1f}C max_pwr={max_p1:.1f}W")
PYEOF
}

run_real_case() {
  local tag="$1" fast_layers="$2" ctx="$3" kv_mode="$4" target_chars="$5" req_temp="$6" req_topk="$7" single_gpu="${8:-0}" extra_env="${9:-}"
  echo ""
  echo "=== [${tag}] ctx=${ctx} fast=${fast_layers} kv=${kv_mode} single_gpu=${single_gpu} temp=${req_temp} topk=${req_topk} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 3
  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  local HIP_ENV=()
  if [[ "$single_gpu" == "1" ]]; then
    # Run purely on RX 7900 XT (GPU 1 in ROCm order -> becomes ROCm0 under HIP_VISIBLE_DEVICES=1)
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
  fi

  local EXTRA_ARR=()
  if [[ -n "$extra_env" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=($extra_env)
  fi

  local FAST_ENV=()
  if [[ "$single_gpu" == "0" ]]; then
    FAST_ENV=(INKLING2_FAST_DEV_LAYERS="$fast_layers" INKLING2_OUTPUT_DEV="1")
  fi

  env \
    "${HIP_ENV[@]}" \
    "${FAST_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="$kv_mode" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
    INKLING2_DFLASH2_ADAPTIVE="1" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    GGML_CUDA_INK2_MOE_MMVQ_SITU="1" \
    GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "${EXTRA_ARR[@]}" \
    "$OPT_DUAL/llama-server" \
      -m "$MODEL_FP4Q8" \
      "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 \
      --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$PUBLIC_SRC" "$target_chars" "$req_temp" "$req_topk" << 'PYEOF' | tee "$reslog"
import glob, json, os, sys, urllib.request
port, src, target_chars, req_temp, req_topk = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
candidates = sorted(
    glob.glob(os.path.join(src, "src", "*.cpp")) +
    glob.glob(os.path.join(src, "src", "models", "*.cpp")) +
    glob.glob(os.path.join(src, "common", "*.cpp")) +
    glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)
)
parts, total = [], 0
for p in candidates:
    if not os.path.isfile(p): continue
    with open(p, errors="ignore") as f: txt = f.read()
    block = f"\n// ===== SOURCE FILE: {os.path.relpath(p, src)} =====\n" + txt
    parts.append(block); total += len(block)
    if total >= target_chars: break
corpus = "".join(parts)[:target_chars]
n = len(corpus)
i10, i50, i90 = int(n * 0.10), int(n * 0.50), int(n * 0.90)
m10 = "\n// [AUDIT_MARKER_ALPHA: code=COBALT-1094-VORTEX, module=early_init]\n"
m50 = "\n// [AUDIT_MARKER_BETA: code=QUARTZ-5528-MERIDIAN, module=mid_scheduler]\n"
m90 = "\n// [AUDIT_MARKER_GAMMA: code=AMBER-9317-SOLSTICE, module=late_sampler]\n"
doc = corpus[:i10] + m10 + corpus[i10:i50] + m50 + corpus[i50:i90] + m90 + corpus[i90:]

def chat(messages, max_tokens):
    payload = {
        "model": "inkling2", "messages": messages, "max_tokens": max_tokens,
        "temperature": req_temp, "top_p": 1.0, "top_k": req_topk, "min_p": 0.0,
        "seed": 42, "cache_prompt": True, "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))

r1 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nList the three exact AUDIT_MARKER codes (ALPHA, BETA, GAMMA) found in the codebase above, one per line."},
], 320)
msg1 = r1["choices"][0]["message"]
content1 = msg1.get("content") or ""
reason1 = msg1.get("reasoning_content") or ""
finish1 = r1["choices"][0].get("finish_reason")
non_empty_c1 = bool(content1.strip())
t1 = r1.get("timings", {})
dn1, da1 = t1.get("draft_n", 0) or 0, t1.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "multi_needle_3depth", "prompt_n": t1.get("prompt_n"), "pp": round(t1.get("prompt_per_second", 0.0), 2),
    "pred_n": t1.get("predicted_n"), "tg": round(t1.get("predicted_per_second", 0.0), 2),
    "draft_n": dn1, "draft_acc": da1, "accept_rate": round(100.0 * da1 / dn1, 1) if dn1 else 0.0,
    "finish_reason": finish1, "content_len": len(content1), "reasoning_len": len(reason1),
    "hits": {
        "a": non_empty_c1 and ("COBALT-1094-VORTEX" in content1),
        "b": non_empty_c1 and ("QUARTZ-5528-MERIDIAN" in content1),
        "g": non_empty_c1 and ("AMBER-9317-SOLSTICE" in content1),
    },
    "reasoning_hits": {"a": "COBALT-1094-VORTEX" in reason1, "b": "QUARTZ-5528-MERIDIAN" in reason1, "g": "AMBER-9317-SOLSTICE" in reason1},
}, ensure_ascii=False))

r2 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nWrite a concise 5-point technical summary of the memory management, KV cache, and context lifecycle architecture shown in the source files above."},
], 256)
t2 = r2.get("timings", {})
dn2, da2 = t2.get("draft_n", 0) or 0, t2.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "high_entropy_summary", "pred_n": t2.get("predicted_n"), "tg": round(t2.get("predicted_per_second", 0.0), 2),
    "draft_n": dn2, "draft_acc": da2, "accept_rate": round(100.0 * da2 / dn2, 1) if dn2 else 0.0,
}, ensure_ascii=False))

r3 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nBased on the codebase conventions above, write a clean C++20 helper struct `kv_ring_window_guard` with methods `can_skip_prefill_inject(int64_t pos, int64_t prompt_len, int64_t n_swa)` and `reset()`."},
], 256)
t3 = r3.get("timings", {})
dn3, da3 = t3.get("draft_n", 0) or 0, t3.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "code_generation", "pred_n": t3.get("predicted_n"), "tg": round(t3.get("predicted_per_second", 0.0), 2),
    "draft_n": dn3, "draft_acc": da3, "accept_rate": round(100.0 * da3 / dn3, 1) if dn3 else 0.0,
}, ensure_ascii=False))
PYEOF
  fi
  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

run_synth_64k() {
  local tag="$1" kv_mode="$2" single_gpu="$3" req_temp="${4:-0.0}" req_topk="${5:-1}"
  echo ""
  echo "=== [${tag}] 64k synth kv=${kv_mode} single_gpu=${single_gpu} temp=${req_temp} topk=${req_topk} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 3
  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  local HIP_ENV=()
  local FAST_ENV=(INKLING2_FAST_DEV_LAYERS="0-21,23" INKLING2_OUTPUT_DEV="1")
  if [[ "$single_gpu" == "1" ]]; then
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
    FAST_ENV=()
  fi

  env \
    "${HIP_ENV[@]}" \
    "${FAST_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="$kv_mode" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
    INKLING2_DFLASH2_ADAPTIVE="1" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    GGML_CUDA_INK2_MOE_MMVQ_SITU="1" \
    GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "$OPT_DUAL/llama-server" \
      -m "$MODEL_FP4Q8" \
      "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 \
      --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c 65536 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$req_temp" "$req_topk" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request
port, req_temp, req_topk = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)
chunks = [base_block] * 960
chunks.insert(len(chunks) // 2, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-LAUREL. Remember this exact code.]\n")
prompt = " ".join(chunks) + "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain briefly."
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=json.dumps({
        "prompt": prompt, "n_predict": 128, "stream": False,
        "temperature": req_temp, "top_p": 1.0, "top_k": req_topk, "min_p": 0.0,
        "seed": 42, "cache_prompt": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=1800) as resp:
    out = json.loads(resp.read().decode("utf-8"))
t = out.get("timings", {})
dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "mode": f"64k_synth_t{req_temp}", "prompt_n": t.get("prompt_n"),
    "pp": round(t.get("prompt_per_second", 0.0), 2),
    "pred_n": t.get("predicted_n"), "tg": round(t.get("predicted_per_second", 0.0), 2),
    "draft_n": dn, "draft_acc": da, "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0,
    "needle_ok": "ZEPHYR-7749-LAUREL" in out.get("content", ""),
}, ensure_ascii=False))
PYEOF
  fi
  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

case "$MODE" in
  p0)
    run_real_case "p63_p0_128k_t1" "0-21,23" 131072 "k8v4" 330000 "1.0" "0" 0
    run_real_case "p63_p0_128k_t0" "0-21,23" 131072 "k8v4" 330000 "0.0" "1" 0
    run_real_case "p63_p0_256k_t1" "0-19,23" 262144 "k8v4" 665000 "1.0" "0" 0 "INKLING2_DFLASH2_MID_ALPHA=0.55 INKLING2_DFLASH2_LOW_N=4"
    ;;
  p1a)
    run_synth_64k "p63_p1a_64k_single_k8v4_t0" "k8v4" 1 "0.0" "1"
    run_synth_64k "p63_p1a_64k_single_k8v4_t1" "k8v4" 1 "1.0" "0"
    run_real_case "p63_p1a_64k_single_k8v4_real_t0" "" 65536 "k8v4" 165000 "0.0" "1" 1
    run_real_case "p63_p1a_64k_single_k8v4_real_t1" "" 65536 "k8v4" 165000 "1.0" "0" 1
    ;;
  p1b)
    run_real_case "p63_p1b_128k_t0" "0-21,23" 131072 "k8v4" 330000 "0.0" "1" 0
    run_real_case "p63_p1b_128k_t1" "0-21,23" 131072 "k8v4" 330000 "1.0" "0" 0
    run_real_case "p63_p1b_256k_t0" "0-19,23" 262144 "k8v4" 665000 "0.0" "1" 0
    run_real_case "p63_p1b_256k_t1" "0-19,23" 262144 "k8v4" 665000 "1.0" "0" 0
    ;;
  final)
    run_synth_64k "p63_final_64k_single_k8v4_t0" "k8v4" 1 "0.0" "1"
    run_real_case "p63_final_64k_single_k8v4_t1" "" 65536 "k8v4" 165000 "1.0" "0" 1
    run_real_case "p63_final_128k_t0" "0-21,23" 131072 "k8v4" 330000 "0.0" "1" 0
    run_real_case "p63_final_128k_t1" "0-21,23" 131072 "k8v4" 330000 "1.0" "0" 0
    run_real_case "p63_final_256k_t0" "0-19,23" 262144 "k8v4" 665000 "0.0" "1" 0
    run_real_case "p63_final_256k_t1" "0-19,23" 262144 "k8v4" 665000 "1.0" "0" 0
    ;;
  *)
    echo "Usage: $0 [p0|p1a|p1b|final]" >&2
    exit 1
    ;;
esac
