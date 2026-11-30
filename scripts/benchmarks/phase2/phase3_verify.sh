#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase III verification: rebuild, TILE + FAR_VEC=1 ops regression, lbf16 tg128 archive,
# production script smoke tests (64k & 128k), and post-run GPU VRAM idle check.
set -euo pipefail

REPO="${REPO_ROOT}/src/llama.cpp-inkling2-amd"
BUILD="$REPO/build-hip-mi50"
BIN="$BUILD/bin"
MODEL="${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf"
PORT=8081

# Locate MI50 DRM card by PCI 0c:00.0
MI50_CARD=""
for d in /sys/class/drm/card*/; do
  if readlink -f "${d}device" 2>/dev/null | grep -q "0c:00.0"; then
    MI50_CARD="$(basename "$d")"
    break
  fi
done
[ -z "$MI50_CARD" ] && MI50_CARD="card0"

show_vram() {
  for f in /sys/class/drm/card*/device/mem_info_vram_used; do
    [ -r "$f" ] || continue
    c="$(basename "$(dirname "$(dirname "$f")")")"
    b="$(cat "$f")"
    printf "  %s: %s bytes (%.1f MiB)\n" "$c" "$b" "$(python3 -c "print($b/1048576.0)")"
  done
}

wait_server() {
  local pid="$1"
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      return 0
    fi
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

echo "=== [1/6] Incremental build (test-backend-ops, llama-bench, llama-server) ==="
cmake --build "$BUILD" --target test-backend-ops llama-bench llama-server -j"$(nproc)" 2>&1 | tee /tmp/phase3_build.log

echo "=== [2/6] test-backend-ops (default TILE / GQA=3) ==="
HIP_VISIBLE_DEVICES=0 "$BIN/test-backend-ops" -b ROCm0 -o FLASH_ATTN_EXT_BANDED > /tmp/phase3_ops_tile.log 2>&1
tail -n 6 /tmp/phase3_ops_tile.log

echo "=== [3/6] test-backend-ops (GGML_CUDA_INK2_FAR_VEC=1) ==="
HIP_VISIBLE_DEVICES=0 GGML_CUDA_INK2_FAR_VEC=1 "$BIN/test-backend-ops" -b ROCm0 -o FLASH_ATTN_EXT_BANDED > /tmp/phase3_ops_far_vec.log 2>&1
tail -n 6 /tmp/phase3_ops_far_vec.log

echo "=== [4/6] Standalone lbf16 tg128 (-p 0) + depth d0/d65536 sanity ==="
HIP_VISIBLE_DEVICES=0 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -b 2048 -ub 1024 -p 0 -n 128 -r 3 > /tmp/phase3_bench_lbf16_tg128.log 2>&1
cat /tmp/phase3_bench_lbf16_tg128.log

HIP_VISIBLE_DEVICES=0 "$BIN/llama-bench" -m "$MODEL" -ngl 99 -fa 1 -b 2048 -ub 1024 -p 0 -n 128 -d 0,65536 -r 2 > /tmp/phase3_bench_lbf16_depth.log 2>&1
cat /tmp/phase3_bench_lbf16_depth.log

echo "=== [5/6] Production script smoke & VRAM check (64k and 128k) ==="
{
  echo "--- Baseline VRAM before server ---"
  show_vram

  echo "--- Smoke: inkling2-mi50-q4km-64k.sh ---"
  bash ${REPO_ROOT}/scripts/production/inkling2-mi50-q4km-64k.sh "$PORT" > /tmp/phase3_srv_64k_smoke.log 2>&1 &
  LPID=$!
  if wait_server "$LPID"; then
    echo "64k server healthy; VRAM after load:"
    show_vram
    RESP="$(curl -sf "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" \
      -d '{"prompt":"请用两句话简要说明HBM2高带宽显存的特点：","n_predict":64,"temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.0,"cache_prompt":false}')"
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); t=d.get("timings",{}); print("64k_resp:", repr(d.get("content","")[:120]), "tg:", round(t.get("predicted_per_second",0),2))' "$RESP"
    echo "VRAM after 64k completion:"
    show_vram
  else
    echo "64k server FAILED"
    tail -n 20 /tmp/phase3_srv_64k_smoke.log
  fi
  kill "$LPID" 2>/dev/null || true
  wait "$LPID" 2>/dev/null || true
  sleep 2

  echo "--- Smoke: inkling2-mi50-q4km-128k.sh ---"
  bash ${REPO_ROOT}/scripts/production/inkling2-mi50-q4km-128k.sh "$PORT" > /tmp/phase3_srv_128k_smoke.log 2>&1 &
  LPID=$!
  if wait_server "$LPID"; then
    echo "128k server healthy; VRAM after load:"
    show_vram
    RESP="$(curl -sf "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" \
      -d '{"prompt":"请用两句话简要说明GPU显存带宽的重要性：","n_predict":64,"temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.0,"cache_prompt":false}')"
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); t=d.get("timings",{}); print("128k_resp:", repr(d.get("content","")[:120]), "tg:", round(t.get("predicted_per_second",0),2))' "$RESP"
    echo "VRAM after 128k completion:"
    show_vram
  else
    echo "128k server FAILED"
    tail -n 20 /tmp/phase3_srv_128k_smoke.log
  fi
  kill "$LPID" 2>/dev/null || true
  wait "$LPID" 2>/dev/null || true
  sleep 2

  echo "--- Guard check: non-loopback without API key must fail ---"
  if bash ${REPO_ROOT}/scripts/production/inkling2-mi50-q4km-64k.sh "$PORT" 0.0.0.0 >/dev/null 2>&1; then
    echo "GUARD_CHECK_FAILED"
    exit 1
  else
    echo "GUARD_CHECK_OK (refused 0.0.0.0 without LLAMA_API_KEY)"
  fi

  echo "--- [6/6] Final idle VRAM check across all GPUs ---"
  show_vram
} 2>&1 | tee /tmp/phase3_smoke_vram.log

echo "PHASE3_VERIFY_ALL_DONE"
