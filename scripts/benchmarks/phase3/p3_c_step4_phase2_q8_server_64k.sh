#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
set -euo pipefail

ART_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/artifacts"
mkdir -p "$ART_DIR"

OPT_DUAL="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin"
MODEL_Q8_LBF16="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"
MODEL_DFT="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf"

PORT=18093
LPID=""
SPID=""
cleanup() {
    [ -n "${LPID:-}" ] && kill "$LPID" 2>/dev/null || true
    [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null || true
    pkill -f "port $PORT" 2>/dev/null || true
}
trap cleanup EXIT

# Clean up any leftover server on PORT from previous aborted run
pkill -f "port $PORT" 2>/dev/null || true
sleep 2

# Detect DRM sysfs nodes for MI50 (0c:00.0) and RX 7900 XT (0f:00.0)
CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card*/; do
    p=$(readlink -f "${d}device" 2>/dev/null || true)
    if echo "$p" | grep -q "0c:00.0"; then CARD_MI50=$(basename "$d"); fi
    if echo "$p" | grep -q "0f:00.0"; then CARD_7900=$(basename "$d"); fi
done
echo "Detected DRM nodes: MI50=$CARD_MI50 (0c:00.0), 7900XT=$CARD_7900 (0f:00.0)"

VR_MI50="/sys/class/drm/$CARD_MI50/device/mem_info_vram_used"
VR_7900="/sys/class/drm/$CARD_7900/device/mem_info_vram_used"
BUSY_MI50="/sys/class/drm/$CARD_MI50/device/gpu_busy_percent"
BUSY_7900="/sys/class/drm/$CARD_7900/device/gpu_busy_percent"

# 1. Exp 2.4a: Dual-GPU lbf16-Q8_0 64k Real Streaming + Needle-in-a-Haystack Test (with ROCm1 DFlash/DSpark)
echo "=== [Exp 2.4a] Dual-GPU Q8_0 (6-17, OUTPUT_DEV=1) + ROCm1 DSpark: 64k Streaming & Needle Verification ==="
SRVLOG="$ART_DIR/exp2_4a_dual_q8_64k_server.log"
VRLOG="$ART_DIR/exp2_4a_dual_q8_64k_vram.log"
rm -f "$SRVLOG" "$VRLOG"

INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
    "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    -md "$MODEL_DFT" \
    -ngl 99 -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
    -fa 1 -c 65536 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

( while kill -0 $LPID 2>/dev/null; do
    echo "$(date +%s) $(cat $VR_MI50 2>/dev/null || echo 0) $(cat $VR_7900 2>/dev/null || echo 0) $(cat $BUSY_MI50 2>/dev/null || echo 0) $(cat $BUSY_7900 2>/dev/null || echo 0)" >> "$VRLOG"
    sleep 1
done ) &
SPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "Server died early"; tail -n 30 "$SRVLOG"; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    python3 - << 'PYEOF' | tee "$ART_DIR/exp2_4a_dual_q8_64k_results.log"
import json, urllib.request

PORT = 18093
# ~61 tokens per block
base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)

def run_ctx_test(target_label, repeat_blocks, inject_needle=False):
    chunks = [base_block] * repeat_blocks
    if inject_needle:
        mid = len(chunks) // 2
        chunks.insert(mid, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-月桂叶. Remember this exact code.]\n")
        question = "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain."
    else:
        question = "\nSummarize the key architectural principles discussed above in detail."
    prompt = " ".join(chunks) + question

    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": 128,
            "stream": False,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    t = d.get("timings", {})
    pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 1.0)
    gn, gms = t.get("predicted_n", 0), t.get("predicted_ms", 1.0)
    dft_n = t.get("draft_n", 0)
    dft_acc = t.get("draft_n_accepted", 0)
    content = d.get("content", "").strip().replace("\n", " ")[:160]
    hit = "ZEPHYR-7749-月桂叶" in d.get("content", "")
    print(f"[Dual_Q8_64k_DSpark] {target_label}: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s TTFT={pms/1000.0:.2f}s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | dft={dft_acc}/{dft_n} | needle_hit={hit} | reply='{content}'")

run_ctx_test("warmup", 4, False)
run_ctx_test("2k", 34, False)
run_ctx_test("16k", 268, False)
run_ctx_test("32k", 536, False)
run_ctx_test("64k_needle", 1045, True)
PYEOF
fi

kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true
kill $SPID 2>/dev/null || true
LPID=""; SPID=""

awk 'NF>=3 {if($2>m0) m0=$2; if($3>m1) m1=$3} END {printf "Dual_Q8_64k_DSpark Peak VRAM: MI50=%.2f GiB (%d B), 7900XT=%.2f GiB (%d B)\n", m0/(1024^3), m0, m1/(1024^3), m1}' "$VRLOG" | tee -a "$ART_DIR/exp2_4a_dual_q8_64k_results.log"

# 2. Exp 2.4b: Single-Card MI50 32GB Q8_0 64k Control Group
echo "=== [Exp 2.4b] Single-Card MI50 32GB Q8_0 64k Streaming Control Group ==="
SRVLOG_M="$ART_DIR/exp2_4b_mi50_q8_64k_server.log"
VRLOG_M="$ART_DIR/exp2_4b_mi50_q8_64k_vram.log"
rm -f "$SRVLOG_M" "$VRLOG_M"

HIP_VISIBLE_DEVICES=0 "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    -ngl 99 -fa 1 -c 65536 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG_M" 2>&1 &
LPID=$!

( while kill -0 $LPID 2>/dev/null; do
    echo "$(date +%s) $(cat $VR_MI50 2>/dev/null || echo 0)" >> "$VRLOG_M"
    sleep 1
done ) &
SPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "MI50 server died early"; tail -n 30 "$SRVLOG_M"; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    python3 - << 'PYEOF' | tee "$ART_DIR/exp2_4b_mi50_q8_64k_results.log"
import json, urllib.request

PORT = 18093
base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)

def run_ctx_test(target_label, repeat_blocks, inject_needle=False):
    chunks = [base_block] * repeat_blocks
    if inject_needle:
        mid = len(chunks) // 2
        chunks.insert(mid, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-月桂叶. Remember this exact code.]\n")
        question = "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain."
    else:
        question = "\nSummarize the key architectural principles discussed above in detail."
    prompt = " ".join(chunks) + question

    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": 128,
            "stream": False,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    t = d.get("timings", {})
    pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 1.0)
    gn, gms = t.get("predicted_n", 0), t.get("predicted_ms", 1.0)
    hit = "ZEPHYR-7749-月桂叶" in d.get("content", "")
    print(f"[MI50_Single_Q8_64k] {target_label}: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s TTFT={pms/1000.0:.2f}s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | needle_hit={hit}")

run_ctx_test("warmup", 4, False)
run_ctx_test("2k", 34, False)
run_ctx_test("16k", 268, False)
run_ctx_test("32k", 536, False)
run_ctx_test("64k_needle", 1045, True)
PYEOF
fi

kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true
kill $SPID 2>/dev/null || true
LPID=""; SPID=""

awk 'NF>=2 {if($2>m0) m0=$2} END {printf "MI50_Single_Q8_64k Peak VRAM: MI50=%.2f GiB (%d B)\n", m0/(1024^3), m0}' "$VRLOG_M" | tee -a "$ART_DIR/exp2_4b_mi50_q8_64k_results.log"

# 3. Exp 2.4c: Dual-GPU lbf16-Q8_0 128k Long-Context + 100k Needle Exploration
echo "=== [Exp 2.4c] Dual-GPU Q8_0 (6-17, OUTPUT_DEV=1): 128k Long-Context & 100k Needle Verification ==="
SRVLOG_128="$ART_DIR/exp2_4c_dual_q8_128k_server.log"
VRLOG_128="$ART_DIR/exp2_4c_dual_q8_128k_vram.log"
rm -f "$SRVLOG_128" "$VRLOG_128"

INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
    "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    -ngl 99 -fa 1 -c 131072 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG_128" 2>&1 &
LPID=$!

( while kill -0 $LPID 2>/dev/null; do
    echo "$(date +%s) $(cat $VR_MI50 2>/dev/null || echo 0) $(cat $VR_7900 2>/dev/null || echo 0)" >> "$VRLOG_128"
    sleep 1
done ) &
SPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "128k server died early"; tail -n 30 "$SRVLOG_128"; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    python3 - << 'PYEOF' | tee "$ART_DIR/exp2_4c_dual_q8_128k_results.log"
import json, urllib.request

PORT = 18093
base_block = (
    "In distributed systems engineering, consensus protocols such as Paxos and Raft ensure fault-tolerant state machine replication across asynchronous network partitions. "
    "Memory hierarchy optimization on modern GPUs requires careful management of high-bandwidth memory, L2 cache residency, wavefront occupancy, and register pressure. "
)

chunks = [base_block] * 1640
mid = len(chunks) // 2
chunks.insert(mid, "\n[CRITICAL SYSTEM RECORD: The emergency vault authorization code is ZEPHYR-7749-月桂叶. Remember this exact code.]\n")
prompt = " ".join(chunks) + "\nBased on the system records above, what is the exact emergency vault authorization code? Output the exact code first, then explain."

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/completion",
    data=json.dumps({
        "prompt": prompt,
        "n_predict": 128,
        "stream": False,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=900) as resp:
    d = json.loads(resp.read().decode("utf-8"))
t = d.get("timings", {})
pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 1.0)
gn, gms = t.get("predicted_n", 0), t.get("predicted_ms", 1.0)
content = d.get("content", "").strip().replace("\n", " ")[:160]
hit = "ZEPHYR-7749-月桂叶" in d.get("content", "")
print(f"[Dual_Q8_128k] 100k_needle: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s TTFT={pms/1000.0:.2f}s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | needle_hit={hit} | reply='{content}'")
PYEOF
fi

kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true
kill $SPID 2>/dev/null || true
LPID=""; SPID=""

awk 'NF>=3 {if($2>m0) m0=$2; if($3>m1) m1=$3} END {printf "Dual_Q8_128k Peak VRAM: MI50=%.2f GiB (%d B), 7900XT=%.2f GiB (%d B)\n", m0/(1024^3), m0, m1/(1024^3), m1}' "$VRLOG_128" | tee -a "$ART_DIR/exp2_4c_dual_q8_128k_results.log"

# 4. Install production startup script on Dual-AMD-Lab
mkdir -p ${REPO_ROOT}/scripts/production
cat << 'SCRIPTEOF' > ./scripts/production/inkling2-dual-q8-64k.sh
#!/bin/bash
# Production startup script for Inkling-2-Mini Q8_0 on Dual-AMD-Lab Heterogeneous Dual-GPU
# GPU 0 (ROCm0): AMD Instinct MI50 32GB (gfx906) -> 12 non-looped layers (blk.0..5, 18..23 = 12/48 visits)
# GPU 1 (ROCm1): AMD Radeon RX 7900 XT 20GB (gfx1100) -> 12 looped core layers (blk.6..17 = 36/48 visits) + output + DSpark draft
set -euo pipefail

export INKLING2_FAST_DEV_LAYERS="6-17"
export INKLING2_OUTPUT_DEV="1"
export GGML_CUDA_INK2_MOE_F16_Q="64"
export GGML_CUDA_INK2_MOE_RPB="4"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"

exec ./src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server \
  -m ${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf \
  -md ${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -ngld 99 -devd ROCm1 \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
  -fa 1 -c "$CTX" -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host "$HOST" --port "$PORT"
SCRIPTEOF
chmod +x ${REPO_ROOT}/scripts/production/inkling2-dual-q8-64k.sh
echo "Installed ${REPO_ROOT}/scripts/production/inkling2-dual-q8-64k.sh"

# Final VRAM zero check
sleep 2
echo "Final Idle VRAM check: MI50=$(cat $VR_MI50 2>/dev/null || echo 0) B, 7900XT=$(cat $VR_7900 2>/dev/null || echo 0) B"
echo "=== STEP 4 COMPLETE ==="
