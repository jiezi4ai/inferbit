#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Production startup script for Inkling-2-Mini lbf16-NativeFP4-Q8 (64k Context) on Dual-AMD-Lab
# Phase 6.6 Flagship Hybrid: 100% official native NVFP4 experts (blk.0..19) + 100% full Q8_0/BF16/F32 on blk.20..23 & non-expert layers
# Default (NP=1, INKLING2_64K_SINGLE_GPU=1): Pure single-GPU RX 7900 XT (HIP_VISIBLE_DEVICES=1, all 24 layers + K8V4 global KV + Q8_0 SWA KV, 18.79 GiB peak, 0 PCIe hops, MI50 idle @ 20W)
# Multi-slot (NP=2 / NP=4): Auto dual-GPU + -ub 512 VRAM guardrail + uniform speculative draft sync (<= 19.0 GiB redline):
#   - NP=2 -> INKLING2_FAST_DEV_LAYERS=0-21,23, -ub 512, --ctx-checkpoints 1 (verified 18.93 GiB, 79.45 t/s pure decode)
#   - NP=4 -> INKLING2_FAST_DEV_LAYERS=0-20,23, -ub 512, --ctx-checkpoints 1 (verified 18.02 GiB, 115.15 t/s pure decode)
# Notes:
#   - DRAFTER supports: dflash2_ngram (default; per-slot isolated + Bayesian compete via INKLING2_NGRAM_ISOLATE=1 & INKLING2_NGRAM_COMPETE=1), dflash2, dspark, none
#   - Probabilistic rejection sampling (--spec-draft-sampling probabilistic) is enabled by default for temp > 0 (AVX2+FMA vectorized softmax)
#   - Do NOT enable --backend-sampling on the target model
#   - Binds to 127.0.0.1 by default; override HOST=0.0.0.0 only with LLAMA_API_KEY set
#   - Optional SLOT_SAVE_PATH enables disk KV cache save/restore (chmod 700 enforced)
# Usage: bash inkling2-dual-fp4q8-64k.sh [port] [host] [ctx] [np]
set -euo pipefail

PORT="${1:-${PORT:-8080}}"
HOST="${2:-${HOST:-127.0.0.1}}"
CTX="${3:-${CTX:-65536}}"
NP="${4:-${NP:-${INKLING2_NP:-1}}}"
DRAFTER="${DRAFTER:-dflash2_ngram}"

if ! [[ "$NP" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: Invalid NP='$NP' (expected positive integer, e.g. 1, 2, or 4)." >&2
  exit 1
fi

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ "$HOST" != "::1" ] && [ -z "${LLAMA_API_KEY:-}" ]; then
  echo "ERROR: Refusing to bind non-loopback host '$HOST' without LLAMA_API_KEY set." >&2
  exit 1
fi

if [ "$NP" -ge 2 ]; then
  SINGLE_GPU_64K="${INKLING2_64K_SINGLE_GPU:-0}"
  UBATCH="${INKLING2_UBATCH:-512}"
  CTX_CHECKPOINTS="${INKLING2_CTX_CHECKPOINTS:-1}"
else
  SINGLE_GPU_64K="${INKLING2_64K_SINGLE_GPU:-1}"
  UBATCH="${INKLING2_UBATCH:-1024}"
  CTX_CHECKPOINTS="${INKLING2_CTX_CHECKPOINTS:-2}"
fi

if [ "$SINGLE_GPU_64K" = "1" ]; then
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"
  unset INKLING2_FAST_DEV_LAYERS INKLING2_OUTPUT_DEV
  DRAFT_DEV="${INKLING2_DRAFT_DEV:-ROCm0}"
  export INKLING2_GLOBAL_KV_Q8="${INKLING2_GLOBAL_KV_Q8:-k8v4}"
else
  if [ "$NP" -ge 3 ]; then
    DEFAULT_FAST_LAYERS="0-20,23"
  else
    DEFAULT_FAST_LAYERS="0-21,23"
  fi
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
  export INKLING2_FAST_DEV_LAYERS="${INKLING2_FAST_DEV_LAYERS:-$DEFAULT_FAST_LAYERS}"
  export INKLING2_OUTPUT_DEV="${INKLING2_OUTPUT_DEV:-1}"
  DRAFT_DEV="${INKLING2_DRAFT_DEV:-ROCm1}"
  export INKLING2_GLOBAL_KV_Q8="${INKLING2_GLOBAL_KV_Q8:-k8v4}"
fi

# Phase 6.4 verified baseline defaults; set INKLING2_ENABLE_P65_P66=1 to opt into experimental Phase 6.5/6.6 switches
P65_DEFAULT="${INKLING2_ENABLE_P65_P66:-0}"
if [ "$NP" -ge 2 ]; then
  SWA_Q8_DEFAULT="1"
  if [ -z "${INKLING2_SWA_KV_Q8:-}" ] && [ "$P65_DEFAULT" = "0" ]; then
    echo "INFO: NP=$NP enables INKLING2_SWA_KV_Q8=1 as VRAM guardrail (override with INKLING2_SWA_KV_Q8=0)." >&2
  fi
else
  SWA_Q8_DEFAULT="$P65_DEFAULT"
fi
export INKLING2_SWA_KV_Q8="${INKLING2_SWA_KV_Q8:-$SWA_Q8_DEFAULT}"
export INKLING2_IMPLICIT_CAUSAL_MASK="${INKLING2_IMPLICIT_CAUSAL_MASK:-1}"
export INKLING2_FAR_DECODE_MAX_Q="${INKLING2_FAR_DECODE_MAX_Q:-8}"
export INKLING2_DFLASH_SWA_TAIL_ONLY="${INKLING2_DFLASH_SWA_TAIL_ONLY:-1}"
export INKLING2_DFLASH2_ADAPTIVE="${INKLING2_DFLASH2_ADAPTIVE:-1}"
export INKLING2_DFLASH2_CTX_AWARE="${INKLING2_DFLASH2_CTX_AWARE:-1}"
export INKLING2_DFLASH2_RLS="${INKLING2_DFLASH2_RLS:-$P65_DEFAULT}"
export INKLING2_DFLASH2_GREEDY_P_MIN="${INKLING2_DFLASH2_GREEDY_P_MIN:-0.0}"
export INKLING2_NGRAM_ISOLATE="${INKLING2_NGRAM_ISOLATE:-1}"
export INKLING2_NGRAM_COMPETE="${INKLING2_NGRAM_COMPETE:-$P65_DEFAULT}"
export INKLING2_DSPARK_ADAPTIVE="${INKLING2_DSPARK_ADAPTIVE:-1}"
export INKLING2_SERVER_CKPT_EQUAL="${INKLING2_SERVER_CKPT_EQUAL:-$P65_DEFAULT}"
export INKLING2_SERVER_CKPT_PINNED="${INKLING2_SERVER_CKPT_PINNED:-$P65_DEFAULT}"
export INKLING2_NP_SYNC_DRAFT="${INKLING2_NP_SYNC_DRAFT:-1}"
export INKLING2_NP_MAX_VERIFY_TOKENS="${INKLING2_NP_MAX_VERIFY_TOKENS:-32}"
export GGML_CUDA_INK2_FWHT_DPP="${GGML_CUDA_INK2_FWHT_DPP:-$P65_DEFAULT}"
export GGML_CUDA_INK2_FUSE_V2="${GGML_CUDA_INK2_FUSE_V2:-$P65_DEFAULT}"
export GGML_CUDA_INK2_MMA_FAR_MIN_Q="${GGML_CUDA_INK2_MMA_FAR_MIN_Q:-4}"
export GGML_CUDA_INK2_MOE_F16="${GGML_CUDA_INK2_MOE_F16:-16}"
export GGML_CUDA_INK2_MOE_F16_Q="${GGML_CUDA_INK2_MOE_F16_Q:-64}"
export GGML_CUDA_INK2_MOE_RPB="${GGML_CUDA_INK2_MOE_RPB:-4}"
export GGML_CUDA_INK2_MOE_LDS1_Q8="${GGML_CUDA_INK2_MOE_LDS1_Q8:-1}"
export GGML_CUDA_INK2_MOE_MMVQ_SITU="${GGML_CUDA_INK2_MOE_MMVQ_SITU:-1}"
export GGML_CUDA_INK2_MOE_SITU_RPB="${GGML_CUDA_INK2_MOE_SITU_RPB:-2}"
export GGML_CUDA_INK2_MOE_SITU_MAX_B="${GGML_CUDA_INK2_MOE_SITU_MAX_B:-15}"
export GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q="${GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q:-16}"

if [ -n "${LLAMA_SERVER_BIN:-}" ]; then
  BIN="$LLAMA_SERVER_BIN"
elif [ -x "${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server" ]; then
  BIN="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
elif [ -x "$HOME/Packages/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server" ]; then
  BIN="$HOME/Packages/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
else
  BIN="${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"
fi
MODEL="${INKLING2_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"

EXTRA_ARGS=()
case "$DRAFTER" in
  dflash2_ngram)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type ngram-mod,draft-dflash2
      --spec-ngram-mod-n-match "${INKLING2_NGRAM_MATCH:-12}"
      --spec-ngram-mod-n-min "${INKLING2_NGRAM_MIN:-3}"
      --spec-ngram-mod-n-max "${INKLING2_NGRAM_MAX:-7}"
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-7}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-64}"
    )
    ;;
  dflash2)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type draft-dflash2
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-7}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-64}"
    )
    ;;
  dspark)
    DRAFT_MODEL="${INKLING2_DRAFT_MODEL:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf}"
    EXTRA_ARGS+=(
      -md "$DRAFT_MODEL" -ngld 99 -devd "$DRAFT_DEV"
      --spec-type draft-dspark
      --spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"
      --spec-draft-n-max "${INKLING2_DRAFT_N_MAX:-3}"
      --spec-draft-n-ubatch "${INKLING2_DRAFT_UBATCH:-512}"
    )
    ;;
  none)
    ;;
  *)
    echo "ERROR: Unsupported DRAFTER='$DRAFTER' (expected: dflash2_ngram, dflash2, dspark, none)." >&2
    exit 1
    ;;
esac

if [ -n "${LLAMA_API_KEY:-}" ]; then
  EXTRA_ARGS+=(--api-key "$LLAMA_API_KEY")
fi
if [ "${ENABLE_METRICS:-0}" = "1" ]; then
  EXTRA_ARGS+=(--metrics)
fi
if [ -n "${SLOT_SAVE_PATH:-}" ]; then
  mkdir -p "$SLOT_SAVE_PATH"
  chmod 700 "$SLOT_SAVE_PATH"
  EXTRA_ARGS+=(--slot-save-path "$SLOT_SAVE_PATH")
fi

REASONING_EFFORT="${INKLING2_REASONING_EFFORT:-low}"      # Options: none / minimal / low / medium / high
REASONING_BUDGET="${INKLING2_REASONING_BUDGET:-4096}"     # Keep strictly smaller than client max_tokens (-1 to disable)
REASONING_BUDGET_MSG="${INKLING2_REASONING_BUDGET_MSG:-Enough thinking. Now output the final answer or call the next tool directly.}"
TEMP="${INKLING2_TEMP:-0.6}"                              # 0.6 recommended for coding/agent; set 1.0 for creative chat

exec "$BIN" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 -c "$CTX" -b 2048 -ub "$UBATCH" -np "$NP" --ctx-checkpoints "$CTX_CHECKPOINTS" \
  --jinja --temp "$TEMP" --top-p 1.0 --top-k 0 --min-p 0.0 \
  --reasoning-effort "$REASONING_EFFORT" \
  --reasoning-budget "$REASONING_BUDGET" \
  --reasoning-budget-message "$REASONING_BUDGET_MSG" \
  --host "$HOST" --port "$PORT" \
  "${EXTRA_ARGS[@]}"
