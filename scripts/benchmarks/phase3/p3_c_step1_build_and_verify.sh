#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
set -euo pipefail

ART_DIR="${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/artifacts"
mkdir -p "$ART_DIR"

echo "=== [1/4] Building build-hip-dual (gfx906;gfx1100) ==="
cd ${REPO_ROOT}/src/llama.cpp-inkling2-amd

# Inspect existing working build-hip-mi50 CMakeCache.txt to mirror its exact compiler/toolchain config
if [ -f build-hip-mi50/CMakeCache.txt ]; then
    echo "--- Reference build-hip-mi50 CMakeCache compiler settings ---"
    grep -E "^CMAKE_(C|CXX|HIP)_(COMPILER|FLAGS)|^AMDGPU_TARGETS|^GPU_TARGETS" build-hip-mi50/CMakeCache.txt || true
fi

GCC_DIR=$(dirname $(g++ -print-libgcc-file-name))
echo "Detected GCC_DIR: $GCC_DIR"

if [ ! -f build-hip-dual/build.ninja ]; then
    cmake -B build-hip-dual -G Ninja \
        -DGGML_HIP=ON \
        -DAMDGPU_TARGETS="gfx906;gfx1100" \
        -DGPU_TARGETS="gfx906;gfx1100" \
        -DGGML_CUDA_FA=ON \
        -DGGML_HIP_GRAPHS=ON \
        -DCMAKE_HIP_FLAGS="--gcc-install-dir=$GCC_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CURL=OFF \
        2>&1 | tee "$ART_DIR/cmake_config_hip_dual.log"
fi

cmake --build build-hip-dual --config Release -j $(nproc) \
    --target llama-cli llama-bench llama-server llama-speculative-simple llama-perplexity test-backend-ops \
    2>&1 | tee "$ART_DIR/cmake_build_hip_dual.log"

echo "Build complete. Verifying dual-arch binaries:"
ls -lh build-hip-dual/bin/llama-bench build-hip-dual/bin/llama-server build-hip-dual/bin/test-backend-ops

echo "=== [2/4] Running test-backend-ops FLASH_ATTN_EXT_BANDED on ROCm0 (gfx906) & ROCm1 (gfx1100) ==="
./build-hip-dual/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED 2>&1 | tee "$ART_DIR/test_backend_ops_rocm0.log" | tail -n 10
./build-hip-dual/bin/test-backend-ops -b ROCm1 -o FLASH_ATTN_EXT_BANDED 2>&1 | tee "$ART_DIR/test_backend_ops_rocm1.log" | tail -n 10

echo "=== [3/4] Running GGML_CUDA_INK2_VERIFY=1 on Heterogeneous Dual-GPU (ROCm0 + ROCm1) ==="
GGML_CUDA_INK2_VERIFY=1 GGML_CUDA_DISABLE_GRAPHS=1 INKLING2_FAST_DEV_LAYERS="6-23" \
    ./build-hip-dual/bin/llama-bench \
    -m ${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf \
    -ngl 99 -fa 1 -p 64 -n 4 -r 1 \
    > "$ART_DIR/ink2_verify_dual_gpu.log" 2>&1
grep -E "ink2 verify|INKLING2_FAST_DEV_LAYERS" "$ART_DIR/ink2_verify_dual_gpu.log" || true

echo "=== [4/4] Converting Inkling-2-Mini-Q8_0.gguf 144 Loop Gate Tensors F32 -> BF16 (Lossless) ==="
SRC_Q8="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-Q8_0.gguf"
DST_Q8="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"
if [ -f "$DST_Q8" ] && [ $(stat -c%s "$DST_Q8") -gt 20000000000 ]; then
    echo "Already exists: $DST_Q8 ($(ls -lh "$DST_Q8"))"
else
    python3 ${REPO_ROOT}/src/llama.cpp-inkling2-amd/phase3/convert_loop_gates_bf16.py "$SRC_Q8" "$DST_Q8" 2>&1 | tee "$ART_DIR/convert_q8_lbf16.log"
fi
ls -lh "$SRC_Q8" "$DST_Q8"
echo "=== STEP 1 COMPLETE ==="
