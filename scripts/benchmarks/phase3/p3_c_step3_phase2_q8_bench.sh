#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
set -euo pipefail

ART_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/artifacts"
mkdir -p "$ART_DIR"

MAIN_HIP="$HOME/packages/llama.cpp/build-hip/bin"
MAIN_VK="$HOME/packages/llama.cpp/build-vulkan/bin"
OPT_DUAL="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin"

MODEL_Q4="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf"
MODEL_Q8_ORIG="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-Q8_0.gguf"
MODEL_Q8_LBF16="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"
MODEL_DFT="${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf"

BENCH_ARGS="-ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096,16384 -n 128 -r 2"

echo "=== [Exp 1.4c] Q4_K_M Dual-GPU Extreme Fast-GPU Windows: 3-23 (3:45 visits = 6.25%:93.75%) & 2-23 (2:46 visits = 4.17%:95.83%) ==="
INKLING2_FAST_DEV_LAYERS="3-23" GGML_CUDA_INK2_MOE_F16=16 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q4" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_4c_q4_fast_3_23.log"

INKLING2_FAST_DEV_LAYERS="2-23" GGML_CUDA_INK2_MOE_F16=16 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q4" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp1_4d_q4_fast_2_23.log"

echo "=== [Exp 1.5b] Q4_K_M Dual-GPU (2-23) + ROCm1 Zero-Copy DFlash/DSpark (n_max=3, no main backend-sampling, default MOE_F16=16) ==="
PORT=18091
SRVLOG="$ART_DIR/exp1_5b_q4_dspark_server.log"
rm -f "$SRVLOG"

INKLING2_FAST_DEV_LAYERS="2-23" GGML_CUDA_INK2_MOE_F16=16 \
    "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q4" \
    -md "$MODEL_DFT" \
    -ngl 99 -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
    -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 \
    --host 127.0.0.1 --port $PORT > "$SRVLOG" 2>&1 &
LPID=$!

ok=0
for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $LPID 2>/dev/null; then echo "Q4 DSpark server died early"; tail -n 30 "$SRVLOG"; break; fi
    sleep 1
done

if [ $ok -eq 1 ]; then
    curl -s http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
        -d '{"prompt":"Hello","n_predict":16,"stream":false,"temperature":0.0}' > /dev/null

    python3 - << 'PYEOF' | tee "$ART_DIR/exp1_5b_q4_dspark_results.log"
import json, urllib.request

prompts = [
    ("cpp_algorithms", "Implement the following 5 algorithms in standard C++20 with full code: 1) Red-Black Tree insertion, 2) Dijkstra shortest path with priority_queue, 3) Merge sort on std::vector<int>, 4) LRU Cache using std::list and std::unordered_map, 5) KMP string matching. Put all code inside one markdown block."),
    ("technical_essay", "Write a comprehensive technical analysis of looped transformer architectures with sparse Mixture-of-Experts layers, explaining depth-wise residual attention, short convolution caches, banded relative position biases, and speculative decoding on heterogeneous multi-GPU systems. Include mathematical formulations and pseudocode examples in C++."),
    ("sql_schema", "Write a complete PostgreSQL database schema and 10 complex analytical SQL queries with CTEs and window functions for an enterprise e-commerce order, inventory, warehouse, and shipment tracking platform.")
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
        print(f"[Q4_Dual_DSpark_n3] {name}: prompt_n={pn} pp={1000.0*pn/pms:.2f} tok/s | pred_n={gn} tg={1000.0*gn/gms:.2f} tok/s | draft_n={dft_n} accepted={dft_acc} accept_rate={(100.0*dft_acc/dft_n if dft_n else 0):.1f}%")
PYEOF
fi
kill $LPID 2>/dev/null || true
wait $LPID 2>/dev/null || true

echo "=== [Exp 2.1a] Mainline HIP + Q8_0: -sm row (Verify deprecation error) ==="
"$MAIN_HIP/llama-bench" -m "$MODEL_Q8_ORIG" -sm row -ts 32/20 -ngl 99 -fa 1 -p 512 -n 32 -r 1 \
    > "$ART_DIR/exp2_1a_mainline_hip_sm_row.log" 2>&1 || true
tail -n 15 "$ART_DIR/exp2_1a_mainline_hip_sm_row.log"

echo "=== [Exp 2.1b] Mainline Vulkan + Q8_0: -sm row (Verify deprecation error) ==="
"$MAIN_VK/llama-bench" -m "$MODEL_Q8_ORIG" -sm row -ts 20/32 -ngl 99 -fa 1 -p 512 -n 32 -r 1 \
    > "$ART_DIR/exp2_1b_mainline_vk_sm_row.log" 2>&1 || true
tail -n 15 "$ART_DIR/exp2_1b_mainline_vk_sm_row.log"

echo "=== [Exp 2.1c] Mainline HIP + Q8_0: -sm layer -ts 32/20 ==="
"$MAIN_HIP/llama-bench" -m "$MODEL_Q8_ORIG" -sm layer -ts 32/20 -ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_1c_mainline_hip_sm_layer.log"

echo "=== [Exp 2.1d] Mainline Vulkan + Q8_0: -sm layer -ts 20/32 (Vulkan0=7900XT 20G, Vulkan1=MI50 32G) ==="
"$MAIN_VK/llama-bench" -m "$MODEL_Q8_ORIG" -sm layer -ts 20/32 -ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096 -n 128 -r 1 \
    2>&1 | tee "$ART_DIR/exp2_1d_mainline_vk_sm_layer.log"

echo "=== [Exp 2.2] Single-Card MI50 32GB Control Group (HIP_VISIBLE_DEVICES=0, lbf16-Q8_0) ==="
HIP_VISIBLE_DEVICES=0 "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_2_mi50_single_q8.log"

echo "=== [Exp 2.3a] Optimized Dual-GPU Q8_0: -sm layer -ts 32/20 vs 18/6 vs 9/15 ==="
"$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ts 32/20,18/6,9/15 $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3a_q8_sm_layer.log"

echo "=== [Exp 2.3b] Optimized Dual-GPU Q8_0: -sm tensor -ts 1/1 (256:256) vs -ts 1/3 (128:384) ==="
"$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm tensor -ts 1/1,1/3 $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3b_q8_sm_tensor.log"

echo "=== [Exp 2.3c-1] Optimized Dual-GPU Q8_0: INKLING2_FAST_DEV_LAYERS=6-19 (10:14 phys, 10:38 visits) Default Ops (MOE_F16_Q=256) ==="
INKLING2_FAST_DEV_LAYERS="6-19" "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c1_q8_fast_6_19_def.log"

echo "=== [Exp 2.3c-2] Optimized Dual-GPU Q8_0: INKLING2_FAST_DEV_LAYERS=6-20 (9:15 phys, 9:39 visits = 18.75%:81.25%) + MOE_F16_Q=64 ==="
INKLING2_FAST_DEV_LAYERS="6-20" GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c2_q8_fast_6_20_moef16q64.log"

echo "=== [Exp 2.3c-3] Optimized Dual-GPU Q8_0: INKLING2_FAST_DEV_LAYERS=6-17,20-23 (8:16 phys, 8:40 visits = 16.67%:83.33%, 1 PCIe jump after loop!) + INKLING2_OUTPUT_DEV=0 + MOE_F16_Q=64 ==="
INKLING2_FAST_DEV_LAYERS="6-17,20-23" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer $BENCH_ARGS \
    2>&1 | tee "$ART_DIR/exp2_3c3_q8_fast_6_17_20_23.log"

echo "=== [Exp 2.3c-4] Optimized Dual-GPU Q8_0: INKLING2_FAST_DEV_LAYERS=6-17,19-23 (7:17 phys, 7:41 visits = 14.58%:85.42%, 1 PCIe jump after loop!) + INKLING2_OUTPUT_DEV=0 + MOE_F16_Q=64 ==="
INKLING2_FAST_DEV_LAYERS="6-17,19-23" INKLING2_OUTPUT_DEV=0 GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_Q8_LBF16" -sm layer -ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096 -n 128 -r 2 \
    2>&1 | tee "$ART_DIR/exp2_3c4_q8_fast_6_17_19_23.log" || true

echo "=== [Exp 2.3d] Q8_0 Dual-GPU (6-20) + ROCm1 Zero-Copy DFlash/DSpark (n_max=3, no main backend-sampling, MOE_F16_Q=64) ==="
PORT=18092
SRVLOG="$ART_DIR/exp2_3d_q8_dspark_server.log"
rm -f "$SRVLOG"

INKLING2_FAST_DEV_LAYERS="6-20" GGML_CUDA_INK2_MOE_F16_Q=64 \
    "$OPT_DUAL/llama-server" \
    -m "$MODEL_Q8_LBF16" \
    -md "$MODEL_DFT" \
    -ngl 99 -ngld 99 -devd ROCm1 \
    --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
    -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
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
echo "=== PHASE 2 BENCHMARKS COMPLETE ==="
