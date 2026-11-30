#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6 - Stage 1: Credibility Audit Closure & Zero-Code Configuration Sweep
# Subcommands: opt1a | kld16k | p0_sweep | realistic | all
set -euo pipefail

MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ART_DIR="${ART_DIR:-${WS_DIR}/artifacts/phase6/stage1}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
MODEL_Q8="${MODEL_Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_Q4="${MODEL_Q4:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
PUBLIC_SRC="${WS_DIR}/src/llama.cpp-inkling2-amd"
mkdir -p "$ART_DIR"

PORT="${PORT:-18099}"
LPID=""
SPID=""
cleanup() {
  [ -n "${LPID:-}" ] && kill "$LPID" 2>/dev/null || true
  [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
  pkill -f "port ${PORT}\b" 2>/dev/null || true
}
trap cleanup EXIT

CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card[0-9]*/; do
  p="$(readlink -f "${d}device" 2>/dev/null || true)"
  if echo "$p" | grep -q "0c:00.0"; then CARD_MI50="$(basename "$d")"; fi
  if echo "$p" | grep -q "0f:00.0"; then CARD_7900="$(basename "$d")"; fi
done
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
  local tag="$1" logfile="$2" outlog="$3"
  [ -f "$logfile" ] || return 0
  python3 - "$tag" "$logfile" << 'PYEOF' | tee -a "$outlog"
import sys
tag, path = sys.argv[1], sys.argv[2]
v0_max = v1_max = t0j_max = t0m_max = t1j_max = t1m_max = p1_max = 0
with open(path) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) < 14:
            continue
        v0_max = max(v0_max, int(p[1]))
        v1_max = max(v1_max, int(p[2]))
        t0j_max = max(t0j_max, int(p[6]))
        t0m_max = max(t0m_max, int(p[7]))
        t1j_max = max(t1j_max, int(p[10]))
        t1m_max = max(t1m_max, int(p[11]))
        p1_max = max(p1_max, int(p[13]))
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
  local srvlog="$1" tag="$2"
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

run_opt1a_equivalence() {
  echo "=== [Test 1.1] Opt-1A=1 vs Opt-1A=0 Token-by-Token Greedy Equivalence ==="
  for opt1a in 0 1; do
    local tag="t1_1_opt1a_${opt1a}"
    local srvlog="${ART_DIR}/${tag}_server.log"
    local outjson="${ART_DIR}/${tag}_resp.json"
    pkill -f "port ${PORT}\b" 2>/dev/null || true
    sleep 2
    INKLING2_FAST_DEV_LAYERS="6-17" \
    INKLING2_GLOBAL_ATTN_FAST_DEV="$opt1a" \
    INKLING2_OUTPUT_DEV="1" \
    INKLING2_GLOBAL_KV_Q8="k8v4" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    "$OPT_DUAL/llama-server" \
      -m "$MODEL_Q8" \
      -ngl 99 -fa 1 -c 16384 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 0.0 --top-k 1 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
    LPID=$!
    wait_health "$srvlog" "$tag"
    python3 - "$PORT" "$outjson" << 'PYEOF'
import json, sys, urllib.request
port, outjson = int(sys.argv[1]), sys.argv[2]
prompt = (
    "Explain in exact technical detail how FlashAttention online softmax maintains numerical stability "
    "when splitting K/V blocks across multiple GPU threadblocks, and write a short C++20 reference snippet."
)
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/completion",
    data=json.dumps({
        "prompt": prompt, "n_predict": 128, "stream": False,
        "temperature": 0.0, "top_k": 1, "cache_prompt": False,
        "n_probs": 1,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=300) as resp:
    out = json.loads(resp.read().decode("utf-8"))
with open(outjson, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"opt1a_out_len={len(out.get('content',''))}, tokens={out.get('timings',{}).get('predicted_n')}")
PYEOF
    stop_server
  done

  python3 - "$ART_DIR/t1_1_opt1a_0_resp.json" "$ART_DIR/t1_1_opt1a_1_resp.json" "$ART_DIR/t1_1_opt1a_equiv.log" << 'PYEOF'
import json, sys
with open(sys.argv[1]) as f: a = json.load(f)
with open(sys.argv[2]) as f: b = json.load(f)
ca, cb = a.get("content", ""), b.get("content", "")
pa, pb = a.get("completion_probabilities", []), b.get("completion_probabilities", [])
same_text = (ca == cb)
tok_a = [x.get("id") for x in pa]
tok_b = [x.get("id") for x in pb]
same_toks = (tok_a == tok_b)
first_diff = next((i for i, (x, y) in enumerate(zip(tok_a, tok_b)) if x != y), None)
max_pdiff = max((abs(x["top_probs"][0]["prob"] - y["top_probs"][0]["prob"]) for x, y in zip(pa, pb) if x.get("top_probs") and y.get("top_probs")), default=0.0)
summary = (
    f"Opt-1A Equivalence: same_text={same_text}, same_tokens={same_toks}, "
    f"n_tokens={len(tok_a)}/{len(tok_b)}, first_diff_idx={first_diff}, max_top1_prob_diff={max_pdiff:.6e}\n"
)
print(summary, end="")
with open(sys.argv[3], "w") as f:
    f.write(summary)
    if not same_text:
        f.write("--- OPT1A=0 ---\n" + ca + "\n--- OPT1A=1 ---\n" + cb + "\n")
PYEOF
}

run_kld_16k() {
  echo "=== [Test 1.3] Long-Context KLD Verification (n_ctx=16384, 3 chunks = 48K tokens) ==="
  local corpus="/tmp/p6_kld16k_corpus.txt"
  python3 - "$PUBLIC_SRC" "$corpus" << 'PYEOF'
import glob, os, sys
src, out = sys.argv[1], sys.argv[2]
files = [
    os.path.join(src, "README.md"),
    *sorted(glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)),
    os.path.join(src, "src", "llama-context.cpp"),
    os.path.join(src, "src", "llama-kv-cache.cpp"),
]
buf = []
total = 0
for p in files:
    if not os.path.isfile(p): continue
    with open(p, errors="ignore") as f:
        txt = f.read()
    buf.append(f"\n// === FILE: {os.path.relpath(p, src)} ===\n" + txt)
    total += len(txt)
    if total >= 230000:
        break
with open(out, "w") as f:
    f.write("\n".join(buf))
print(f"Built public technical corpus: {out} ({os.path.getsize(out)} bytes)")
PYEOF

  local logits_base="/tmp/p6_kld16k_f16_base.logits"
  rm -f "$logits_base"
  echo "--- Running F16 KV baseline (n_ctx=16384, chunks=3) ---"
  INKLING2_FAST_DEV_LAYERS="6-17,23" \
  INKLING2_GLOBAL_ATTN_FAST_DEV="1" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="0" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  "$OPT_DUAL/llama-perplexity" \
    -m "$MODEL_Q8" -f "$corpus" \
    -ngl 99 -fa 1 -c 16384 -b 2048 -ub 512 --chunks 3 \
    --kl-divergence-base "$logits_base" \
    > "$ART_DIR/t1_3_kld16k_f16_base.log" 2>&1
  tail -n 5 "$ART_DIR/t1_3_kld16k_f16_base.log"

  for kv in 1 k8v4; do
    local tag="t1_3_kld16k_${kv}"
    echo "--- Running KV=${kv} vs F16 baseline (n_ctx=16384, chunks=3) ---"
    INKLING2_FAST_DEV_LAYERS="6-17,23" \
    INKLING2_GLOBAL_ATTN_FAST_DEV="1" \
    INKLING2_OUTPUT_DEV="1" \
    INKLING2_GLOBAL_KV_Q8="$kv" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    "$OPT_DUAL/llama-perplexity" \
      -m "$MODEL_Q8" -f "$corpus" \
      -ngl 99 -fa 1 -c 16384 -b 2048 -ub 512 --chunks 3 \
      --kl-divergence --kl-divergence-base "$logits_base" \
      > "$ART_DIR/${tag}.log" 2>&1
    grep -E "Mean PPL|Mean    KLD|Same top p" "$ART_DIR/${tag}.log" || true
  done
  rm -f "$logits_base" "$corpus"
}

run_synth_case() {
  local tag="$1" model="$2" fast_layers="$3" opt1a="$4" ctx="$5" ubatch="$6" kv_mode="$7" draft_nmax="$8" n_blocks="$9" gqa3="${10:-16}" dub="${11:-64}"

  echo ""
  echo "=== [${tag}] model=$(basename "$model") fast=${fast_layers} opt1a=${opt1a} ctx=${ctx} ub=${ubatch} kv=${kv_mode} nmax=${draft_nmax} dub=${dub} gqa3=${gqa3} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 2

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
  GGML_CUDA_INK2_FA_GQA3="$gqa3" \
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
  local tag="$1" model="$2" fast_layers="$3" opt1a="$4" ctx="$5" ubatch="$6" kv_mode="$7" draft_nmax="$8" target_chars="$9" gqa3="${10:-16}" dub="${11:-64}"

  echo ""
  echo "=== [REALISTIC ${tag}] model=$(basename "$model") fast=${fast_layers} opt1a=${opt1a} ctx=${ctx} ub=${ubatch} kv=${kv_mode} nmax=${draft_nmax} dub=${dub} ==="
  pkill -f "port ${PORT}\b" 2>/dev/null || true
  sleep 2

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
  GGML_CUDA_INK2_FA_GQA3="$gqa3" \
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
    python3 - "$PORT" "$PUBLIC_SRC" "$target_chars" << 'PYEOF' | tee "$reslog"
import glob, json, os, sys, urllib.request
port, src, target_chars = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])

# Build non-repetitive real C++/Markdown codebase corpus from public llama.cpp source tree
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

# Inject 3 distinct synthetic markers at 10%, 50%, 90% depth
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

# Task 1: Multi-depth 3-needle exact recall (cold prefill + decode)
r1 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nList the three exact AUDIT_MARKER codes (ALPHA, BETA, GAMMA) found in the codebase above, one per line."},
], 160)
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
    "hits": hits,
}, ensure_ascii=False))

# Task 2: High-entropy architectural summary (reuses cached KV prefix!)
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

# Task 3: Code refactoring / implementation (reuses cached KV prefix!)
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
  opt1a)
    run_opt1a_equivalence
    ;;
  kld16k)
    run_kld_16k
    ;;
  p0_sweep)
    # 1) Q8 128k: dub=64 closure (ub=512, gqa3=16) vs ub=1024 + gqa3=32 unlock
    run_synth_case "p0_q8_128k_ub512_dub64_gqa16_n7"  "$MODEL_Q8" "6-17,23" 1 131072  512 "k8v4" 7 1960 16 64
    run_synth_case "p0_q8_128k_ub1024_dub64_gqa32_n7" "$MODEL_Q8" "6-17,23" 1 131072 1024 "k8v4" 7 1960 32 64
    # 2) Q4 256k: dub=64 closure (ub=512, gqa3=16) vs ub=1024 + gqa3=32 unlock
    run_synth_case "p0_q4_256k_ub512_dub64_gqa16_n7"  "$MODEL_Q4" "0-19,23" 0 262144  512 "k8v4" 7 3850 16 64
    run_synth_case "p0_q4_256k_ub1024_dub64_gqa32_n7" "$MODEL_Q4" "0-19,23" 0 262144 1024 "k8v4" 7 3850 32 64
    # 3) Q8 256k: ub=512 gqa3=32 vs ub=768 gqa3=32
    run_synth_case "p0_q8_256k_ub512_dub64_gqa32_n7"  "$MODEL_Q8" "6-17"    1 262144  512 "k8v4" 7 3850 32 64
    run_synth_case "p0_q8_256k_ub768_dub64_gqa32_n7"  "$MODEL_Q8" "6-17"    1 262144  768 "k8v4" 7 3850 32 64
    ;;
  realistic)
    # Non-repetitive real codebase corpus (~114k tokens for 128k ctx -> 330k chars at ~2.90 chars/tok)
    run_realistic_case "real_q8_128k_base_n7" "$MODEL_Q8" "6-17,23" 1 131072  512 "k8v4" 7 330000 16 64
    run_realistic_case "real_q4_128k_base_n7" "$MODEL_Q4" "0-19,23" 0 131072 1024 "k8v4" 7 330000 16 64
    ;;
  all)
    run_opt1a_equivalence
    run_kld_16k
    run_realistic_case "real_q8_128k_ub512_n7" "$MODEL_Q8" "6-17,23" 1 131072  512 "k8v4" 7 410000 16 64
    run_realistic_case "real_q4_128k_ub1024_n7" "$MODEL_Q4" "0-19,23" 0 131072 1024 "k8v4" 7 410000 16 64
    ;;
  *)
    echo "Usage: $0 [opt1a|kld16k|p0_sweep|realistic|all]" >&2
    exit 1
    ;;
esac

echo ""
echo "=== Idle VRAM check ==="
echo "MI50 idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_MI50}/mem_info_vram_used")"
echo "7900XT idle VRAM: $(awk '{printf "%.2f GiB", $1/1073741824}' "${DEV_7900}/mem_info_vram_used")"
