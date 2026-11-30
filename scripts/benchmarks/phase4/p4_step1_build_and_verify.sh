#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 4 Step 1 (Run on Dual-AMD-Lab): Dual-arch HIP build (gfx906;gfx1100) + unit test & numerical verification.
set -euo pipefail

REPO_DIR="${REPO_DIR:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
ART_DIR="${REPO_DIR}/phase4/artifacts"
MODEL_Q8_LBF16="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
mkdir -p "$ART_DIR"

cd "$REPO_DIR"

echo "=== [1/4] Configuring & building build-hip-dual (gfx906;gfx1100) ==="
GCC_DIR="$(dirname "$(g++ -print-libgcc-file-name)")"
echo "Detected GCC_DIR: $GCC_DIR"

# Re-run cmake configure so new template-instances/*q8_0.cu files are globbed into build.ninja
cmake -B build-hip-dual -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx906;gfx1100" \
  -DGPU_TARGETS="gfx906;gfx1100" \
  -DGGML_CUDA_FA=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=${GCC_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_CURL=OFF \
  2>&1 | tee "$ART_DIR/cmake_config_hip_dual.log"

cmake --build build-hip-dual --config Release -j "$(nproc)" \
  --target llama-cli llama-bench llama-server llama-perplexity test-backend-ops test-chat \
  2>&1 | tee "$ART_DIR/cmake_build_hip_dual.log"

ls -lh build-hip-dual/bin/llama-server build-hip-dual/bin/test-backend-ops build-hip-dual/bin/test-chat

echo "=== [2/4] Running test-chat (Phase A.2 Inkling parser & grammar tests) ==="
./build-hip-dual/bin/test-chat 2>&1 | tee "$ART_DIR/test_chat.log" | tail -n 20

echo "=== [3/4] Running test-backend-ops FLASH_ATTN_EXT_BANDED on ROCm0 (MI50) & ROCm1 (7900 XT) ==="
./build-hip-dual/bin/test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT_BANDED \
  2>&1 | tee "$ART_DIR/test_backend_ops_rocm0.log" | tail -n 15
./build-hip-dual/bin/test-backend-ops test -b ROCm1 -o FLASH_ATTN_EXT_BANDED \
  2>&1 | tee "$ART_DIR/test_backend_ops_rocm1.log" | tail -n 15

echo "=== [4/4] Running GGML_CUDA_INK2_VERIFY=1 on Dual-GPU Q8_0 (Hybrid Global Q8_0 KV) ==="
GGML_CUDA_INK2_VERIFY=1 GGML_CUDA_DISABLE_GRAPHS=1 \
  INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV=1 INKLING2_GLOBAL_KV_Q8=1 \
  ./build-hip-dual/bin/llama-bench \
  -m "$MODEL_Q8_LBF16" \
  -ngl 99 -fa 1 -p 64 -n 4 -r 1 \
  > "$ART_DIR/ink2_verify_dual_gpu_q8kv.log" 2>&1
grep -E "ink2 verify|INKLING2_|global_kv|WARN|ERROR" "$ART_DIR/ink2_verify_dual_gpu_q8kv.log" || true

echo "=== PHASE 4 STEP 1 COMPLETE ==="
