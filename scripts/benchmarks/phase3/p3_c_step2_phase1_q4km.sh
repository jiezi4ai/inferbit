#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
set -euo pipefail

ART_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/artifacts"
mkdir -p "$ART_DIR"

cmake --build ${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual --config Release -j $(nproc) --target llama-bench llama-server

BIN_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin"
MODEL_Q4="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf"
MODEL_DFT="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf"
BENCH_ARGS="-ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096,16384 -n 128 -r 2"

echo "=== [Exp 1.1 & 1.2] Q4_K_M Dual-GPU: -sm layer -ts 32/20 (15:9 phys, 33:15 visits) vs -ts 9/15 (9:15 phys, 15:33 visits) ==="
"$BIN_DIR/llama-bench" -m "$MODEL_Q4" -sm layer -ts 32/20,9/15 $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_1_2_q4_sm_layer.log"

echo "=== [Exp 1.3a & 1.3b] Q4_K_M Dual-GPU: -sm tensor -ts 1/1 (256:256) vs -ts 1/3 (128:384 = 25%:75%) ==="
"$BIN_DIR/llama-bench" -m "$MODEL_Q4" -sm tensor -ts 1/1,1/3 $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_3_q4_sm_tensor.log"

echo "=== [Exp 1.4a] Q4_K_M Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-19 (10:14 phys, 10:38 visits = 20.8%:79.2%) ==="
INKLING2_FAST_DEV_LAYERS="6-19" GGML_CUDA_INK2_MOE_F16=16 \
    "$BIN_DIR/llama-bench" -m "$MODEL_Q4" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_4a_q4_fast_6_19.log"

echo "=== [Exp 1.4b] Q4_K_M Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-23 (6:18 phys, 6:42 visits = 12.5%:87.5%) ==="
INKLING2_FAST_DEV_LAYERS="6-23" GGML_CUDA_INK2_MOE_F16=16 \
    "$BIN_DIR/llama-bench" -m "$MODEL_Q4" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_4b_q4_fast_6_23.log"

echo "=== [Exp 1.5] Q4_K_M Dual-GPU (6-23) + ROCm1 Zero-Copy DFlash/DSpark + MOE_F16=4 (Target: pp 1000+ / tg 70+) ==="
PORT=18091
SRVLOG="$ART_DIR/exp1_5_q4_dspark_server.log"
rm -f "$SRVLOG"

INKLING2_FAST_DEV_LAYERS="6-23" GGML_CUDA_INK2_MOE_F16=4 \
    "$BIN_DIR/llama-server" \
    -m "$MODEL_Q4" \
    -md "$MODEL_DFT" \
    -ngl 99 -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-n-max 8 --spec-draft-p-split 0.25 --spec-draft-n-ubatch 512 \
    -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 --backend-sampling \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "Q4 DSpark server died early"; cat "$SRVLOG" | tail -n 30; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    # Warmup
    curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
        -d '{"prompt":"Hello","n_predict":16,"stream":false,"temperature":0.0}' > /dev/null

    python3 - << 'PYEOF' | tee "$ART_DIR/exp1_5_q4_dspark_results.log"
import json, urllib.request

prompts = [
    ("technical_essay", "Write a comprehensive technical analysis of looped transformer architectures with sparse Mixture-of-Experts layers, explaining depth-wise residual attention, short convolution caches, banded relative position biases, and speculative decoding on heterogeneous multi-GPU systems. Include mathematical formulations and pseudocode examples in C++."),
    ("code_generation", "Implement a complete, production-ready C++20 lock-free ring buffer and thread pool scheduler with work-stealing queues, detailed comments, and unit tests."),
    ("kyoto_diary", "Write a detailed travel diary about a week spent in Kyoto, describing the temples, the food, the weather and the people you met, followed by a 10-day itinerary.")
]

for name, p in prompts:
    req = urllib.request.Request(
        "http://127.0.0.1:18091/completion",
        data=json.dumps({
            "prompt": p,
            "n_predict": 512,
            "stream": False,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        t = d.get("timings", {})
        pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 1.0)
        gn, gms = t.get("predicted_n", 0), t.get("predicted_ms", 1.0)
        dft_n = t.get("draft_n", 0)
        dft_acc = t.get("draft_n_accepted", 0)
        print(f"[Q4_Dual_DSpark] {name}: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | draft_n={dft_n} accepted={dft_acc} accept_rate={(100.0*dft_acc/dft_n if dft_n else 0):.1f}%")
PYEOF
fi

kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true
echo "=== PHASE 1 (Q4_K_M DUAL-GPU) COMPLETE ==="
