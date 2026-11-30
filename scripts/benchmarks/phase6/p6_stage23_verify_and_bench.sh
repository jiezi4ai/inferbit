#!/usr/bin/env bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6 Stage 2 & Stage 3 Verification and Full End-to-End Benchmark Suite
# Targets:
#   - unit:          test-backend-ops (ROCm0 & ROCm1) + test-chat
#   - perf:          ROCm1 & ROCm0 FLASH_ATTN_EXT_BANDED microbenchmarks (MMA_FAR_MIN_Q=4 vs 1 vs tile)
#   - stage2_equiv:  INKLING2_DFLASH_SWA_TAIL_ONLY=0 vs 1 greedy token equivalence + prefill speedup
#   - e2e_synth:     Apples-to-apples Phase 5 Plus parity (Q8 128k/256k, Q4 128k/256k)
#   - e2e_realistic: Real non-repetitive codebase multi-task (/v1/chat/completions 3-depth Needle + Summary + Codegen)
#   - adaptive_ab:   DFlash2 adaptive backoff A/B on high-entropy non-repetitive output

set -euo pipefail

MODE="${1:-all}"
OPT_DUAL="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin"
PUBLIC_SRC="${REPO_ROOT}/src/llama.cpp-inkling2-amd"
MODEL_Q8="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"
MODEL_Q4="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf"
MODEL_DFLASH2="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf"
ART_DIR="${REPO_ROOT}/artifacts/phase6/stage23"
PORT=18186
mkdir -p "$ART_DIR"

DEV_MI50="/sys/class/drm/card1/device"
DEV_7900="/sys/class/drm/card2/device"
HWMON_MI50=$(ls -d "${DEV_MI50}"/hwmon/hwmon* | head -n 1)
HWMON_7900=$(ls -d "${DEV_7900}"/hwmon/hwmon* | head -n 1)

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

start_telemetry() {
  local outfile="$1"
  echo "ts,mi50_vram_b,rx7900_vram_b,mi50_edge_c,mi50_junc_c,mi50_mem_c,rx7900_edge_c,rx7900_junc_c,rx7900_mem_c,rx7900_pwr_w" > "$outfile"
  (
    while true; do
      local ts v0 v1 t0e t0j t0m t1e t1j t1m p1
      ts=$(date +%s)
      v0=$(cat "${DEV_MI50}/mem_info_vram_used" 2>/dev/null || echo 0)
      v1=$(cat "${DEV_7900}/mem_info_vram_used" 2>/dev/null || echo 0)
      t0e=$(read_temp_c "${HWMON_MI50}/temp1_input")
      t0j=$(read_temp_c "${HWMON_MI50}/temp2_input")
      t0m=$(read_temp_c "${HWMON_MI50}/temp3_input")
      t1e=$(read_temp_c "${HWMON_7900}/temp1_input")
      t1j=$(read_temp_c "${HWMON_7900}/temp2_input")
      t1m=$(read_temp_c "${HWMON_7900}/temp3_input")
      p1=$(awk '{printf "%.1f", $1/1000000.0}' "${HWMON_7900}/power1_average" 2>/dev/null || echo "NA")
      echo "${ts},${v0},${v1},${t0e},${t0j},${t0m},${t1e},${t1j},${t1m},${p1}" >> "$outfile"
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
  for _ in $(seq 1 180); do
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
t0j = t0m = t1j = t1m = p1 = 0.0
with open(path) as f:
    for r in csv.DictReader(f):
        v0 = max(v0, int(r["mi50_vram_b"]))
        v1 = max(v1, int(r["rx7900_vram_b"]))
        for k, cur in [("mi50_junc_c", "t0j"), ("mi50_mem_c", "t0m"), ("rx7900_junc_c", "t1j"), ("rx7900_mem_c", "t1m"), ("rx7900_pwr_w", "p1")]:
            val = r[k]
            if val != "NA":
                fv = float(val)
                if cur == "t0j": t0j = max(t0j, fv)
                elif cur == "t0m": t0m = max(t0m, fv)
                elif cur == "t1j": t1j = max(t1j, fv)
                elif cur == "t1m": t1m = max(t1m, fv)
                elif cur == "p1": p1 = max(p1, fv)
g0, g1 = v0 / (1024**3), v1 / (1024**3)
flag = "OVER_19G!" if g1 > 19.0 else "OK"
print(f"Telemetry [{tag}]: Peak VRAM MI50={g0:.2f} GiB, 7900XT={g1:.2f} GiB ({flag}) | MI50 max junc/mem={t0j:.1f}/{t0m:.1f}C | 7900XT max junc/mem={t1j:.1f}/{t1m:.1f}C max_pwr={p1:.1f}W")
PYEOF
}

run_unit_tests() {
  echo "=== [Unit Tests] test-backend-ops + test-chat ==="
  "$OPT_DUAL/test-backend-ops" test -b ROCm0 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/unit_rocm0_fa_banded.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm1 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/unit_rocm1_fa_banded.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm0 -o MUL_MAT_ID | tee "$ART_DIR/unit_rocm0_mmid.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm1 -o MUL_MAT_ID | tee "$ART_DIR/unit_rocm1_mmid.log"
  (cd "$PUBLIC_SRC" && "$OPT_DUAL/test-chat") | tee "$ART_DIR/unit_test_chat.log"
}

run_perf_tests() {
  echo "=== [Perf Microbenchmarks] ROCm1 & ROCm0 FLASH_ATTN_EXT_BANDED ==="
  echo "--- ROCm1 default (auto GQA3, Stream-K thresh=90, MMA_FAR_MIN_Q=4) ---"
  "$OPT_DUAL/test-backend-ops" perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/perf_rocm1_default_minq4.log"
  echo "--- ROCm1 MMA_FAR_MIN_Q=1 (test WMMA at n_q=1 as well) ---"
  GGML_CUDA_INK2_MMA_FAR_MIN_Q=1 \
  "$OPT_DUAL/test-backend-ops" perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/perf_rocm1_minq1.log"
  echo "--- ROCm1 MMA_FAR_MIN_Q=999 (tile kernel only for dyn_pos, isolate single-read Q4/Q8 loader) ---"
  GGML_CUDA_INK2_MMA_FAR_MIN_Q=999 \
  "$OPT_DUAL/test-backend-ops" perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/perf_rocm1_tile_only.log"
  echo "--- ROCm0 (MI50 tile kernel with single-read Q4/Q8 loader) ---"
  "$OPT_DUAL/test-backend-ops" perf -b ROCm0 -o FLASH_ATTN_EXT_BANDED | tee "$ART_DIR/perf_rocm0_tile.log"
}

run_stage2_equiv() {
  echo "=== [Stage 2A Equivalence] INKLING2_DFLASH_SWA_TAIL_ONLY=0 vs 1 (16k non-repetitive prompt) ==="
  for tail_only in 0 1; do
    local tag="s2_swa_tail_${tail_only}"
    local srvlog="${ART_DIR}/${tag}_server.log"
    local respfile="${ART_DIR}/${tag}_resp.json"
    pkill -f "port ${PORT}\b" 2>/dev/null || true
    sleep 2

    INKLING2_FAST_DEV_LAYERS="6-17,23" \
    INKLING2_GLOBAL_ATTN_FAST_DEV="1" \
    INKLING2_OUTPUT_DEV="1" \
    INKLING2_GLOBAL_KV_Q8="k8v4" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="$tail_only" \
    INKLING2_DFLASH2_ADAPTIVE="0" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    "$OPT_DUAL/llama-server" \
      -m "$MODEL_Q8" \
      -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 \
      --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 0.0 --top-k 1 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
    LPID=$!

    if wait_health "$srvlog" "$tag"; then
      python3 - "$PORT" "$PUBLIC_SRC" "$respfile" << 'PYEOF'
import glob, json, os, sys, urllib.request
port, src, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
files = sorted(glob.glob(os.path.join(src, "src", "*.cpp")))[:8]
buf = []
for p in files:
    with open(p, errors="ignore") as f:
        buf.append(f"\n// FILE: {os.path.basename(p)}\n" + f.read())
corpus = "".join(buf)[:65000]
prompt = corpus + "\n\nSummarize the three main architectural components shown in the source files above in 4 numbered bullet points."
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=json.dumps({
        "prompt": prompt, "n_predict": 128, "stream": False,
        "temperature": 0.0, "top_k": 1, "cache_prompt": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as resp:
    data = json.loads(resp.read().decode("utf-8"))
with open(out_path, "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
t = data.get("timings", {})
print(f"tail_only_run: prompt_n={t.get('prompt_n')} pp={t.get('prompt_per_second',0):.2f} tg={t.get('predicted_per_second',0):.2f} draft_n={t.get('draft_n')} accepted={t.get('draft_n_accepted')}")
PYEOF
    fi
    stop_server
  done

  python3 - "$ART_DIR/s2_swa_tail_0_resp.json" "$ART_DIR/s2_swa_tail_1_resp.json" << 'PYEOF' | tee "$ART_DIR/s2_swa_tail_equiv.log"
import json, sys
r0 = json.load(open(sys.argv[1]))
r1 = json.load(open(sys.argv[2]))
c0, c1 = r0.get("content", ""), r1.get("content", "")
t0, t1 = r0.get("timings", {}), r1.get("timings", {})
exact = (c0 == c1)
dn0, da0 = t0.get("draft_n", 0), t0.get("draft_n_accepted", 0)
dn1, da1 = t1.get("draft_n", 0), t1.get("draft_n_accepted", 0)
print(f"SWA_TAIL_ONLY Equivalence: exact_text_match={exact} | len={len(c0)} vs {len(c1)}")
print(f"  tail=0: pp={t0.get('prompt_per_second',0):.2f} t/s, tg={t0.get('predicted_per_second',0):.2f} t/s, draft={da0}/{dn0}")
print(f"  tail=1: pp={t1.get('prompt_per_second',0):.2f} t/s, tg={t1.get('predicted_per_second',0):.2f} t/s, draft={da1}/{dn1}")
if not exact:
    for i, (a, b) in enumerate(zip(c0, c1)):
        if a != b:
            print(f"  first_char_diff={i}: '{c0[max(0,i-20):i+40]}' vs '{c1[max(0,i-20):i+40]}'")
            break
PYEOF
}

run_synth_case() {
  local tag="$1" model="$2" fast_layers="$3" opt1a="$4" ctx="$5" ubatch="$6" kv_mode="$7" draft_nmax="$8" n_blocks="$9" dub="${10:-64}"

  echo ""
  echo "=== [SYNTH ${tag}] model=$(basename "$model") fast=${fast_layers} opt1a=${opt1a} ctx=${ctx} ub=${ubatch} kv=${kv_mode} nmax=${draft_nmax} dub=${dub} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 15

  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_GLOBAL_ATTN_FAST_DEV="$opt1a" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="$kv_mode" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
  INKLING2_DFLASH2_ADAPTIVE="1" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$model" \
    -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 \
    --spec-type draft-dflash2 --spec-draft-n-max "$draft_nmax" --spec-draft-n-ubatch "$dub" \
    -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$n_blocks" << 'PYEOF' | tee "$reslog"
import json, sys, urllib.request
port, n_blocks = int(sys.argv[1]), int(sys.argv[2])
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
        "prompt": prompt, "n_predict": 128, "stream": False,
        "temperature": 0.0, "top_k": 1, "cache_prompt": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=1800) as resp:
    out = json.loads(resp.read().decode("utf-8"))
t = out.get("timings", {})
content = out.get("content", "")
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
    "needle_ok": "ZEPHYR-7749-LAUREL" in content,
}, ensure_ascii=False))
PYEOF
  fi

  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

run_realistic_case() {
  local tag="$1" model="$2" fast_layers="$3" opt1a="$4" ctx="$5" ubatch="$6" kv_mode="$7" draft_nmax="$8" target_chars="$9" adaptive="${10:-1}"

  echo ""
  echo "=== [REALISTIC ${tag}] model=$(basename "$model") fast=${fast_layers} opt1a=${opt1a} ctx=${ctx} ub=${ubatch} kv=${kv_mode} nmax=${draft_nmax} adaptive=${adaptive} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 15

  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  INKLING2_FAST_DEV_LAYERS="$fast_layers" \
  INKLING2_GLOBAL_ATTN_FAST_DEV="$opt1a" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="$kv_mode" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  INKLING2_FAR_DECODE_MAX_Q="8" \
  INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
  INKLING2_DFLASH2_ADAPTIVE="$adaptive" \
  GGML_CUDA_INK2_MOE_F16_Q="64" \
  GGML_CUDA_INK2_MOE_RPB="4" \
  GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
  "$OPT_DUAL/llama-server" \
    -m "$model" \
    -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1 \
    --spec-type draft-dflash2 --spec-draft-n-max "$draft_nmax" --spec-draft-n-ubatch 64 \
    -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$PUBLIC_SRC" "$target_chars" << 'PYEOF' | tee "$reslog"
import glob, json, os, sys, urllib.request
port, src, target_chars = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])

candidates = sorted(
    glob.glob(os.path.join(src, "src", "*.cpp")) +
    glob.glob(os.path.join(src, "src", "models", "*.cpp")) +
    glob.glob(os.path.join(src, "common", "*.cpp")) +
    glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)
)
parts = []
total = 0
for p in candidates:
    if not os.path.isfile(p): continue
    with open(p, errors="ignore") as f:
        txt = f.read()
    block = f"\n// ===== SOURCE FILE: {os.path.relpath(p, src)} =====\n" + txt
    parts.append(block)
    total += len(block)
    if total >= target_chars:
        break
corpus = "".join(parts)[:target_chars]

n = len(corpus)
i10, i50, i90 = int(n * 0.10), int(n * 0.50), int(n * 0.90)
m10 = "\n// [AUDIT_MARKER_ALPHA: code=COBALT-1094-VORTEX, module=early_init]\n"
m50 = "\n// [AUDIT_MARKER_BETA: code=QUARTZ-5528-MERIDIAN, module=mid_scheduler]\n"
m90 = "\n// [AUDIT_MARKER_GAMMA: code=AMBER-9317-SOLSTICE, module=late_sampler]\n"
doc = corpus[:i10] + m10 + corpus[i10:i50] + m50 + corpus[i50:i90] + m90 + corpus[i90:]

def chat(messages, max_tokens):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({
            "model": "inkling2",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }).encode("utf-8"),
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
hits = {
    "alpha_10pct": "COBALT-1094-VORTEX" in c1,
    "beta_50pct": "QUARTZ-5528-MERIDIAN" in c1,
    "gamma_90pct": "AMBER-9317-SOLSTICE" in c1,
}
print(json.dumps({
    "task": "multi_needle_3depth",
    "prompt_n": t1.get("prompt_n"),
    "cache_n": t1.get("cache_n", 0),
    "pp": round(t1.get("prompt_per_second", 0.0), 2),
    "pred_n": t1.get("predicted_n"),
    "tg": round(t1.get("predicted_per_second", 0.0), 2),
    "accept_rate": round(100.0 * da1 / dn1, 1) if dn1 else 0.0,
    "finish": r1["choices"][0].get("finish_reason"),
    "hits": hits,
}, ensure_ascii=False))

r2 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nWrite a concise 5-point technical summary of the memory management, KV cache, and context lifecycle architecture shown in the source files above."},
], 256)
t2 = r2.get("timings", {})
dn2, da2 = t2.get("draft_n", 0) or 0, t2.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "high_entropy_summary",
    "prompt_n": t2.get("prompt_n"),
    "cache_n": t2.get("cache_n", 0),
    "pred_n": t2.get("predicted_n"),
    "tg": round(t2.get("predicted_per_second", 0.0), 2),
    "accept_rate": round(100.0 * da2 / dn2, 1) if dn2 else 0.0,
}, ensure_ascii=False))

r3 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nBased on the codebase conventions above, write a clean C++20 helper struct `kv_ring_window_guard` with methods `can_skip_prefill_inject(int64_t pos, int64_t prompt_len, int64_t n_swa)` and `reset()`."},
], 256)
t3 = r3.get("timings", {})
dn3, da3 = t3.get("draft_n", 0) or 0, t3.get("draft_n_accepted", 0) or 0
print(json.dumps({
    "task": "code_generation",
    "prompt_n": t3.get("prompt_n"),
    "cache_n": t3.get("cache_n", 0),
    "pred_n": t3.get("predicted_n"),
    "tg": round(t3.get("predicted_per_second", 0.0), 2),
    "accept_rate": round(100.0 * da3 / dn3, 1) if dn3 else 0.0,
}, ensure_ascii=False))
PYEOF
  fi

  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

case "$MODE" in
  unit)
    run_unit_tests
    ;;
  perf)
    run_perf_tests
    ;;
  stage2_equiv)
    run_stage2_equiv
    ;;
  e2e_synth)
    # Full Phase 6 4-tier synthetic parity suite (same prompts as Phase 5 Plus)
    run_synth_case "p6_q8_128k_synth" "$MODEL_Q8" "6-17,23" 1 131072 1024 "k8v4" 7 1960 64
    run_synth_case "p6_q8_256k_synth" "$MODEL_Q8" "6-17"    1 262144  512 "k8v4" 7 3850 64
    run_synth_case "p6_q4_128k_synth" "$MODEL_Q4" "0-19,23" 0 131072 1024 "k8v4" 7 1960 64
    run_synth_case "p6_q4_256k_synth" "$MODEL_Q4" "0-19,23" 0 262144 1024 "k8v4" 7 3850 64
    ;;
  e2e_realistic)
    # Non-repetitive real codebase suite across 128k (330k chars -> ~114k tokens) and 256k (665k chars -> ~229k tokens)
    run_realistic_case "p6_real_q8_128k" "$MODEL_Q8" "6-17,23" 1 131072 1024 "k8v4" 7 330000 1
    run_realistic_case "p6_real_q4_128k" "$MODEL_Q4" "0-19,23" 0 131072 1024 "k8v4" 7 330000 1
    run_realistic_case "p6_real_q4_256k" "$MODEL_Q4" "0-19,23" 0 262144 1024 "k8v4" 7 665000 1
    run_realistic_case "p6_real_q8_256k" "$MODEL_Q8" "6-17"    1 262144  512 "k8v4" 7 665000 1
    ;;
  q4_128k_tuned)
    run_synth_case "p6_q4_128k_synth_tuned" "$MODEL_Q4" "0-19,23" 0 131072 1024 "k8v4" 7 1960 64
    ;;
  all)
    run_unit_tests
    run_perf_tests
    run_stage2_equiv
    ;;
  *)
    echo "Usage: $0 [unit|perf|stage2_equiv|e2e_synth|e2e_realistic|all]" >&2
    exit 1
    ;;
esac

echo ""
echo "=== Idle VRAM check ==="
echo "MI50 idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_MI50}/mem_info_vram_used")"
echo "7900XT idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_7900}/mem_info_vram_used")"
