#!/usr/bin/env bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6.2 Step 2 (P0): Dual-temperature (temp=1.0 & temp=0.0) Pareto scan,
# DSpark probabilistic O(V+|q|) smoke check, and 64k/128k fast-GPU VRAM expansion.
set -euo pipefail

MODE="${1:-all}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
PUBLIC_SRC="${PUBLIC_SRC:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
MODEL_FP4Q8="${MODEL_FP4Q8:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
MODEL_DSPARK="${MODEL_DSPARK:-${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
ART_DIR="${ART_DIR:-${REPO_ROOT}/artifacts/phase6/phase62_p0}"
PORT="${PORT:-18189}"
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
v0 = v1 = 0
t0j = t0m = p0 = t1j = t1m = p1 = 0.0
with open(path) as f:
    for r in csv.DictReader(f):
        v0 = max(v0, int(r["mi50_vram_b"]))
        v1 = max(v1, int(r["rx7900_vram_b"]))
        for k, nm in [("mi50_junc_c","t0j"),("mi50_mem_c","t0m"),("mi50_pwr_w","p0"),
                      ("rx7900_junc_c","t1j"),("rx7900_mem_c","t1m"),("rx7900_pwr_w","p1")]:
            val = r[k]
            if val not in ("NA", ""):
                fv = float(val)
                if nm == "t0j": t0j = max(t0j, fv)
                elif nm == "t0m": t0m = max(t0m, fv)
                elif nm == "p0": p0 = max(p0, fv)
                elif nm == "t1j": t1j = max(t1j, fv)
                elif nm == "t1m": t1m = max(t1m, fv)
                elif nm == "p1": p1 = max(p1, fv)
g0, g1 = v0 / (1024**3), v1 / (1024**3)
vf = "OVER_19G!" if g1 > 19.0 else ("TIGHT_18.85+" if g1 > 18.85 else "OK")
tf = "OVER_88C!" if t0j > 88.0 else "OK"
print(f"Telemetry [{tag}]: Peak VRAM MI50={g0:.2f} GiB, 7900XT={g1:.2f} GiB ({vf}) | MI50 max junc/mem={t0j:.1f}/{t0m:.1f}C ({tf}) max_pwr={p0:.1f}W | 7900XT max junc/mem={t1j:.1f}/{t1m:.1f}C max_pwr={p1:.1f}W")
PYEOF
}

run_real_128k_case() {
  local tag="$1" fast_layers="$2" draft_sampling="$3" n_max="$4" greedy_pmin="$5" adaptive="$6" req_temp="$7" req_topk="$8"
  echo ""
  echo "=== [${tag}] fast=${fast_layers} draft_sampling=${draft_sampling} n_max=${n_max} gpmin=${greedy_pmin} adapt=${adaptive} temp=${req_temp} topk=${req_topk} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 3

  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="k8v4" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
  INKLING2_DFLASH2_ADAPTIVE="$adaptive" \
  INKLING2_DFLASH2_GREEDY_P_MIN="$greedy_pmin" \
  GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$MODEL_FP4Q8" \
    -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 \
    --spec-type draft-dflash2 \
    --spec-draft-sampling "$draft_sampling" \
    --spec-draft-n-max "$n_max" \
    --spec-draft-n-ubatch 64 \
    -ngl 99 -fa 1 -c 131072 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$PUBLIC_SRC" "$req_temp" "$req_topk" << 'PYEOF' | tee "$reslog"
import glob, json, os, sys, urllib.request
port, src, req_temp, req_topk = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
target_chars = 330000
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
        "model": "inkling2",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": req_temp,
        "top_p": 1.0,
        "top_k": req_topk,
        "min_p": 0.0,
        "seed": 42,
        "cache_prompt": True,
        "chat_template_kwargs": {"reasoning_effort": "low"},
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
c1 = (r1["choices"][0]["message"].get("content") or "") + (r1["choices"][0]["message"].get("reasoning_content") or "")
t1 = r1.get("timings", {})
dn1, da1 = t1.get("draft_n", 0) or 0, t1.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "multi_needle_3depth", "prompt_n": t1.get("prompt_n"), "pp": round(t1.get("prompt_per_second", 0.0), 2),
    "pred_n": t1.get("predicted_n"), "tg": round(t1.get("predicted_per_second", 0.0), 2),
    "draft_n": dn1, "draft_acc": da1, "accept_rate": round(100.0 * da1 / dn1, 1) if dn1 else 0.0,
    "hits": {"a": "COBALT-1094-VORTEX" in c1, "b": "QUARTZ-5528-MERIDIAN" in c1, "g": "AMBER-9317-SOLSTICE" in c1},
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

run_synth_64k_case() {
  local tag="$1" fast_layers="$2" n_max="$3" greedy_pmin="$4" adaptive="$5"
  echo ""
  echo "=== [${tag}] 64k synth fast=${fast_layers} n_max=${n_max} gpmin=${greedy_pmin} adapt=${adaptive} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 3
  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="1" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
  INKLING2_DFLASH2_ADAPTIVE="$adaptive" \
  INKLING2_DFLASH2_GREEDY_P_MIN="$greedy_pmin" \
  GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$MODEL_FP4Q8" \
    -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 \
    --spec-type draft-dflash2 --spec-draft-sampling probabilistic --spec-draft-n-max "$n_max" --spec-draft-n-ubatch 64 \
    -ngl 99 -fa 1 -c 65536 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request
port = int(sys.argv[1])
base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)
chunks = [base_block] * 960
chunks.insert(len(chunks) // 2, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-LAUREL. Remember this exact code.]\n")
prompt = " ".join(chunks) + "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain briefly."
for label, temp, topk in [("temp0", 0.0, 1), ("temp1", 1.0, 0)]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps({
            "prompt": prompt, "n_predict": 128, "stream": False,
            "temperature": temp, "top_p": 1.0, "top_k": topk, "min_p": 0.0,
            "seed": 42, "cache_prompt": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    t = out.get("timings", {})
    dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
    print(json.dumps({
        "mode": label, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n", 0),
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

run_dspark_prob_smoke() {
  local tag="p0_dspark_prob_smoke"
  echo ""
  echo "=== [${tag}] Verifying DSpark + probabilistic O(V+|q|) fix (no O(V^2) hang) ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 2
  local srvlog="${ART_DIR}/${tag}_server.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$reslog"

  INKLING2_FAST_DEV_LAYERS="0-19,23" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="1" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  "$OPT_DUAL/llama-server" \
    -m "$MODEL_FP4Q8" \
    -md "$MODEL_DSPARK" -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-sampling probabilistic --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
    -ngl 99 -fa 1 -c 16384 -b 2048 -ub 1024 -np 1 \
    --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request
port = int(sys.argv[1])
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({
        "model": "inkling2",
        "messages": [{"role": "user", "content": "Write a concise C++20 ring buffer class with push and pop methods."}],
        "max_tokens": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=180) as resp:
    out = json.loads(resp.read().decode("utf-8"))
t = out.get("timings", {})
dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "drafter": "dspark_prob_temp1", "pred_n": t.get("predicted_n"),
    "tg": round(t.get("predicted_per_second", 0.0), 2),
    "draft_n": dn, "draft_acc": da, "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0,
}, ensure_ascii=False))
PYEOF
  fi
  stop_server
}

case "$MODE" in
  smoke)
    run_dspark_prob_smoke
    ;;
  temp1)
    run_real_128k_case "p0_t10_greedy_base"   "0-19,23" "greedy"        7 "0.0" "0" "1.0" "0"
    run_real_128k_case "p0_t10_prob_noadapt"  "0-19,23" "probabilistic" 7 "0.0" "0" "1.0" "0"
    run_real_128k_case "p0_t10_prob_adapt"    "0-19,23" "probabilistic" 7 "0.0" "1" "1.0" "0"
    ;;
  temp0)
    run_real_128k_case "p0_t00_adapt_n7_p0"   "0-19,23" "probabilistic" 7 "0.0"  "1" "0.0" "1"
    run_real_128k_case "p0_t00_adapt_n7_p025" "0-19,23" "probabilistic" 7 "0.25" "1" "0.0" "1"
    run_real_128k_case "p0_t00_adapt_n7_p035" "0-19,23" "probabilistic" 7 "0.35" "1" "0.0" "1"
    run_real_128k_case "p0_t00_noadapt_n5_p0" "0-19,23" "probabilistic" 5 "0.0"  "0" "0.0" "1"
    ;;
  vram)
    run_synth_64k_case "p0_64k_0_21_23"       "0-21,23" 7 "${BEST_GPMIN:-0.0}" "${BEST_ADAPT:-1}"
    run_real_128k_case "p0_128k_0_20_23_t0"   "0-20,23" "probabilistic" 7 "${BEST_GPMIN:-0.0}" "${BEST_ADAPT:-1}" "0.0" "1"
    run_real_128k_case "p0_128k_0_21_23_t0"   "0-21,23" "probabilistic" 7 "${BEST_GPMIN:-0.0}" "${BEST_ADAPT:-1}" "0.0" "1"
    run_real_128k_case "p0_128k_0_20_23_t1"   "0-20,23" "probabilistic" 7 "${BEST_GPMIN:-0.0}" "${BEST_ADAPT:-1}" "1.0" "0"
    ;;
  all)
    run_dspark_prob_smoke
    run_real_128k_case "p0_t10_greedy_base"   "0-19,23" "greedy"        7 "0.0" "0" "1.0" "0"
    run_real_128k_case "p0_t10_prob_noadapt"  "0-19,23" "probabilistic" 7 "0.0" "0" "1.0" "0"
    run_real_128k_case "p0_t10_prob_adapt"    "0-19,23" "probabilistic" 7 "0.0" "1" "1.0" "0"
    run_real_128k_case "p0_t00_adapt_n7_p0"   "0-19,23" "probabilistic" 7 "0.0"  "1" "0.0" "1"
    run_real_128k_case "p0_t00_adapt_n7_p025" "0-19,23" "probabilistic" 7 "0.25" "1" "0.0" "1"
    run_real_128k_case "p0_t00_adapt_n7_p035" "0-19,23" "probabilistic" 7 "0.35" "1" "0.0" "1"
    run_real_128k_case "p0_t00_noadapt_n5_p0" "0-19,23" "probabilistic" 5 "0.0"  "0" "0.0" "1"
    ;;
  *)
    echo "Usage: $0 [smoke|temp1|temp0|vram|all]" >&2
    exit 1
    ;;
esac
