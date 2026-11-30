#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
set -euo pipefail

ART_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/artifacts"
mkdir -p "$ART_DIR"

cmake --build ${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual --config Release -j $(nproc) --target llama-bench llama-server

OPT_DUAL="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin"
MODEL_Q8_LBF16="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"
MODEL_Q8_ORIG="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-Q8_0.gguf"
MODEL_DFT="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf"

BENCH_ARGS="-ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096,16384 -n 128 -r 2"

echo "=== [Exp 2.3a-fixed] Optimized Dual-GPU Q8_0: -sm layer -ts 32/20 vs 18/6 vs 9/15 (with loop_visit weight co-location) ==="
"$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ts 32/20,18/6,9/15 $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3a_fixed_q8_sm_layer.log"

echo "=== [Exp 2.3c-1] Q8_0 Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-17 (12:12 phys, 12:36 visits = 25%:75%, OUTPUT_DEV=1, DSpark-ready) ==="
INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c1_q8_fast_6_17_out1.log"

echo "=== [Exp 2.3c-2] Q8_0 Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-18 (11:13 phys, 11:37 visits = 22.9%:77.1%, OUTPUT_DEV=1, DSpark-ready) ==="
INKLING2_FAST_DEV_LAYERS="6-18" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c2_q8_fast_6_18_out1.log" || true

echo "=== [Exp 2.3c-3] Q8_0 Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-19 (10:14 phys, 10:38 visits = 20.8%:79.2%, OUTPUT_DEV=0) ==="
INKLING2_FAST_DEV_LAYERS="6-19" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c3_q8_fast_6_19_out0.log" || true

echo "=== [Exp 2.3c-4] Q8_0 Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-20 (9:15 phys, 9:39 visits = 18.75%:81.25%, OUTPUT_DEV=0) ==="
INKLING2_FAST_DEV_LAYERS="6-20" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c4_q8_fast_6_20_out0.log" || true

echo "=== [Exp 2.3c-5] Q8_0 Dual-GPU: INKLING2_FAST_DEV_LAYERS=6-21 (8:16 phys, 8:40 visits = 16.67%:83.33%, OUTPUT_DEV=0, ub=512) ==="
INKLING2_FAST_DEV_LAYERS="6-21" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,16384 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c5_q8_fast_6_21_out0_ub512.log" || true

echo "=== [Exp 2.3c-6] Q8_0 Operator Ablation on 6-19 (OUTPUT_DEV=0): F32 Gate vs lbf16 Gate & MOE_F16_Q=0/64/256 & MOE_RPB=4 ==="
INKLING2_FAST_DEV_LAYERS="6-19" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_ORIG" -sm layer -ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c6_q8_ablation_orig_f32gate.log"

INKLING2_FAST_DEV_LAYERS="6-19" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=0 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c6_q8_ablation_moef16q0.log"

INKLING2_FAST_DEV_LAYERS="6-19" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=256 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c6_q8_ablation_moef16q256.log"

INKLING2_FAST_DEV_LAYERS="6-19" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c6_q8_ablation_rpb4.log"

echo "=== [Exp 2.3d] Q8_0 Dual-GPU (6-18, OUTPUT_DEV=1) + ROCm1 Zero-Copy DFlash/DSpark (n_max=3, MOE_F16_Q=64, ub=512) ==="
PORT=18092
SRVLOG="$ART_DIR/exp2_3d_q8_dspark_server.log"
rm -f "$SRVLOG"

INKLING2_FAST_DEV_LAYERS="6-18" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    -md "$MODEL_DFT" \
    -ngl 99 -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
    -fa 1 -c 32768 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "Q8 DSpark server died early"; tail -n 30 "$SRVLOG"; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
        -d '{"prompt":"Hello","n_predict":16,"stream":false,"temperature":0.0}' > /dev/null

    python3 - << 'PYEOF' | tee "$ART_DIR/exp2_3d_q8_dspark_results.log"
import json, urllib.request

prompts = [
    ("cpp_algorithms", "Implement the following 5 algorithms in standard C++20 with full code: 1) Red-Black Tree insertion, 2) Dijkstra shortest path with priority_queue, 3) Merge sort on std::vector<int>, 4) LRU Cache using std::list and std::unordered_map, 5) KMP string matching. Put all code inside one markdown block."),
    ("technical_essay", "Write a comprehensive technical analysis of looped transformer architectures with sparse Mixture-of-Experts layers, explaining depth-wise residual attention, short convolution caches, banded relative position biases, and speculative decoding on heterogeneous multi-GPU systems. Include mathematical formulations and pseudocode examples in C++."),
    ("sql_schema", "Write a complete PostgreSQL database schema and 10 complex analytical SQL queries with CTEs and window functions for an enterprise e-commerce order, inventory, warehouse, and shipment tracking platform.")
]

for name, p in prompts:
    req = urllib.request.Request(
        "http://127.0.0.1:18092/completion",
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
        print(f"[Q8_Dual_DSpark_n3] {name}: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | draft_n={dft_n} accepted={dft_acc} accept_rate={(100.0*dft_acc/dft_n if dft_n else 0):.1f}%")
PYEOF
fi

kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true
echo "=== EXP 2.3c & 2.3d COMPLETE ==="
