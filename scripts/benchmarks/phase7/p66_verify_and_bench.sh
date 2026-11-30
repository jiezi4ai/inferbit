#!/usr/bin/env bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6.6 (Route A Single-User Latency + -np 2/4 Concurrency Optimization)
# Verification, Gate G2, Single-User E2E, and -np 2/4 Concurrent Benchmark Suite
# Subcommands:
#   - gate: fwht/fused ISA audit, Decode launch count check, ROCm0/ROCm1 ops, NMSE verify, 16K KLD (F16 & SWA Q8_0)
#   - e2e:  Single-user 64k (F16 vs SWA Q8_0) / 128k / 256k dual-temp real 3-task codebase suite + telemetry
#   - np:   -np 2 & -np 4 concurrent multi-slot A/B benchmark (Phase 6.5 switches vs Phase 6.6 full stack) + telemetry
set -euo pipefail

MODE="${1:-gate}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
BUILD_DIR="${BUILD_DIR:-$(dirname "$OPT_DUAL")}"
PUBLIC_SRC="${PUBLIC_SRC:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
MODEL_Q8="${MODEL_Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_FP4Q8="${MODEL_FP4Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
ART_DIR="${ART_DIR:-${REPO_ROOT}/artifacts/phase7/p66_run}"
PORT="${PORT:-18198}"
mkdir -p "$ART_DIR"

CARD_MI50=""
CARD_7900=""
for d in /sys/class/drm/card[0-9]*/; do
  p="$(readlink -f "${d}device" 2>/dev/null || true)"
  if echo "$p" | grep -q "0c:00.0"; then CARD_MI50="$(basename "$d")"; fi
  if echo "$p" | grep -q "0f:00.0"; then CARD_7900="$(basename "$d")"; fi
done
DEV_MI50="/sys/class/drm/${CARD_MI50}/device"
DEV_7900="/sys/class/drm/${CARD_7900}/device"
HWMON_MI50="$(ls -d "${DEV_MI50}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
HWMON_7900="$(ls -d "${DEV_7900}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"

LPID=""
MON_PID=""
KLD_GOLD="${KLD_GOLD:-${ART_DIR}/.tmp_kld16k_gold.logits}"
KLD_CORPUS="${KLD_CORPUS:-${ART_DIR}/.tmp_kld16k_corpus.txt}"
KLD_CLEANUP_TMP=0

cleanup() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; MON_PID=""; fi
  if [[ -n "$LPID" ]]; then kill "$LPID" 2>/dev/null || true; wait "$LPID" 2>/dev/null || true; LPID=""; fi
  if [[ "$KLD_CLEANUP_TMP" == "1" ]]; then rm -f "$KLD_GOLD" "$KLD_CORPUS"; fi
}
trap cleanup EXIT

read_temp_c() { local p="$1"; if [[ -r "$p" ]]; then awk '{printf "%.1f", $1/1000.0}' "$p"; else echo "NA"; fi; }
read_pwr_w() {
  local hwm="$1"
  if [[ -r "${hwm}/power1_average" ]]; then awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_average" 2>/dev/null || echo "NA"
  elif [[ -r "${hwm}/power1_input" ]]; then awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_input" 2>/dev/null || echo "NA"
  else echo "NA"; fi
}

start_telemetry() {
  local outfile="$1"
  # Make the sampled sysfs nodes explicit: MI50 exposes power1_input, 7900 XT exposes power1_average
  local p0="${HWMON_MI50}/power1_average"; [[ -r "$p0" ]] || p0="${HWMON_MI50}/power1_input"
  local p1="${HWMON_7900}/power1_average"; [[ -r "$p1" ]] || p1="${HWMON_7900}/power1_input"
  echo "telemetry nodes: MI50=${p0} 7900XT=${p1} mi50_temp=${HWMON_MI50}/temp2_input 7900xt_temp=${HWMON_7900}/temp2_input" >&2
  echo "ts,mi50_vram_b,rx7900_vram_b,mi50_junc_c,mi50_mem_c,mi50_pwr_w,rx7900_junc_c,rx7900_mem_c,rx7900_pwr_w" > "$outfile"
  (
    while true; do
      echo "$(date +%s),$(cat "${DEV_MI50}/mem_info_vram_used" 2>/dev/null || echo 0),$(cat "${DEV_7900}/mem_info_vram_used" 2>/dev/null || echo 0),$(read_temp_c "${HWMON_MI50}/temp2_input"),$(read_temp_c "${HWMON_MI50}/temp3_input"),$(read_pwr_w "${HWMON_MI50}"),$(read_temp_c "${HWMON_7900}/temp2_input"),$(read_temp_c "${HWMON_7900}/temp3_input"),$(read_pwr_w "${HWMON_7900}")" >> "$outfile"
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
  for _ in $(seq 1 240); do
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
  echo "ERROR [${tag}]: health timeout"
  return 1
}

summarize_telemetry() {
  local tag="$1" tellog="$2" reslog="$3" write_mode="${4:-append}"
  local tee_flags=(-a)
  if [[ "$write_mode" == "overwrite" ]]; then
    tee_flags=()
  fi
  python3 - "$tag" "$tellog" << 'PYEOF' | tee "${tee_flags[@]}" "$reslog"
import csv, sys
tag, path = sys.argv[1], sys.argv[2]
max_v0 = max_v1 = 0
max_t0j = max_t0m = max_t1j = max_t1m = max_p0 = max_p1 = 0.0
with open(path) as f:
    for r in csv.DictReader(f):
        try:
            max_v0 = max(max_v0, int(r["mi50_vram_b"]))
            max_v1 = max(max_v1, int(r["rx7900_vram_b"]))
            if r["mi50_junc_c"] != "NA": max_t0j = max(max_t0j, float(r["mi50_junc_c"]))
            if r["mi50_mem_c"]  != "NA": max_t0m = max(max_t0m, float(r["mi50_mem_c"]))
            if r["mi50_pwr_w"]  != "NA": max_p0  = max(max_p0,  float(r["mi50_pwr_w"]))
            if r["rx7900_junc_c"] != "NA": max_t1j = max(max_t1j, float(r["rx7900_junc_c"]))
            if r["rx7900_mem_c"]  != "NA": max_t1m = max(max_t1m, float(r["rx7900_mem_c"]))
            if r["rx7900_pwr_w"]  != "NA": max_p1  = max(max_p1,  float(r["rx7900_pwr_w"]))
        except Exception:
            pass
v0g, v1g = max_v0 / (1024**3), max_v1 / (1024**3)
ok_v1 = "OK" if v1g <= 19.0 else "OVER_REDLINE"
ok_t0 = "OK" if max_t0j <= 88.0 else "OVER_REDLINE"
print(f"Telemetry [{tag}]: Peak VRAM MI50={v0g:.2f} GiB, 7900XT={v1g:.2f} GiB ({ok_v1}) | MI50 max junc/mem={max_t0j:.1f}/{max_t0m:.1f}C ({ok_t0}) max_pwr={max_p0:.1f}W | 7900XT max junc/mem={max_t1j:.1f}/{max_t1m:.1f}C max_pwr={max_p1:.1f}W")
PYEOF
}

run_gate() {
  echo "=== [G2-1] GPU Fatbin ISA Audit: fwht.cu.o & ink2_rms_norm3_mul_kernel ==="
  python3 - "$BUILD_DIR" "$ART_DIR/isa_p66_audit.txt" << 'PYEOF'
import os, subprocess, sys, tempfile
build_dir, out_path = sys.argv[1], sys.argv[2]
llvm = "/opt/rocm/lib/llvm/bin"
objs = [
    ("fwht.cu.o",           os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/fwht.cu.o")),
    ("inkling2-fused.cu.o", os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/inkling2-fused.cu.o")),
]
lines = []
with tempfile.TemporaryDirectory() as td:
    for name, obj in objs:
        fb = os.path.join(td, name + ".fb")
        subprocess.run([f"{llvm}/llvm-objcopy", "--dump-section", f".hip_fatbin={fb}", obj], check=True)
        for arch in ("gfx906", "gfx1100"):
            hsaco = os.path.join(td, f"{name}.{arch}.hsaco")
            target = f"hipv4-amdgcn-amd-amdhsa--{arch}"
            r = subprocess.run([f"{llvm}/clang-offload-bundler", "--unbundle", "--type=o", f"--targets={target}", f"--input={fb}", f"--output={hsaco}"], capture_output=True, text=True)
            if r.returncode != 0:
                lines.append(f"{name} [{arch}]: unbundle failed")
                continue
            dis = subprocess.run([f"{llvm}/llvm-objdump", "-d", f"--mcpu={arch}", hsaco], capture_output=True, text=True, errors="ignore").stdout
            if name == "fwht.cu.o":
                # Filter USE_DPP=true kernels (mangled 'Lb1E')
                in_dpp = False
                dpp = swz = bpr = 0
                for ln in dis.splitlines():
                    if ln.endswith(">:") and "<" in ln:
                        in_dpp = ("fwht_cuda" in ln and "Lb1E" in ln)
                    elif in_dpp:
                        if "_dpp" in ln: dpp += 1
                        if "ds_swizzle_b32" in ln: swz += 1
                        if "ds_bpermute_b32" in ln: bpr += 1
                lines.append(f"fwht.cu.o (USE_DPP=1) [{arch:7s}]: dpp={dpp}, ds_swizzle={swz}, ds_bpermute={bpr}")
            else:
                # Check ink2_rms_norm3_mul_kernel
                in_k = False
                dpp = swz = bpr = 0
                for ln in dis.splitlines():
                    if ln.endswith(">:") and "<" in ln:
                        in_k = "ink2_rms_norm3_mul_kernel" in ln
                    elif in_k:
                        if "_dpp" in ln: dpp += 1
                        if "ds_swizzle_b32" in ln: swz += 1
                        if "ds_bpermute_b32" in ln: bpr += 1
                lines.append(f"ink2_rms_norm3_mul    [{arch:7s}]: dpp={dpp}, ds_swizzle={swz}, ds_bpermute={bpr}")
open(out_path, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PYEOF

  echo "=== [G2-2] Decode Launch Count Reduction Audit (FUSE_V2=1 vs FUSE_V2=0) ==="
  for fv2 in 0 1; do
    HIP_VISIBLE_DEVICES=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_TRACE=1 GGML_CUDA_INK2_FUSE_V2="$fv2" \
      INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 INKLING2_FAR_DECODE_MAX_Q=8 \
      "$OPT_DUAL/llama-bench" -m "$MODEL_FP4Q8" -ngl 99 -fa 1 -p 8 -n 2 -b 8 -ub 8 -r 1 > "$ART_DIR/trace_fv2_${fv2}.log" 2>&1
    echo "--- FUSE_V2=${fv2} ---"
    grep -E "launches in the last large graph|RMS_NORM" "$ART_DIR/trace_fv2_${fv2}.log" | head -n 5
  done

  echo "=== [G2-3] test-backend-ops (ROCm0 & ROCm1: FLASH_ATTN_EXT_BANDED, MUL_MAT_ID, RMS_NORM) ==="
  for dev in ROCm0 ROCm1; do
    for op in FLASH_ATTN_EXT_BANDED MUL_MAT_ID RMS_NORM; do
      "$OPT_DUAL/test-backend-ops" test -b "$dev" -o "$op" > "$ART_DIR/ops_${dev}_${op}.log" 2>&1
      echo -n "${dev} ${op}: "
      tail -n 1 "$ART_DIR/ops_${dev}_${op}.log"
    done
  done

  echo "=== [G2-4] GGML_CUDA_INK2_VERIFY=1 NMSE check (n_tokens=1..16 via llama-bench -p 16 -n 4) ==="
  HIP_VISIBLE_DEVICES=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_VERIFY=1 INKLING2_GLOBAL_KV_Q8=k8v4 \
    INKLING2_IMPLICIT_CAUSAL_MASK=1 GGML_CUDA_INK2_FUSE_V2=1 GGML_CUDA_INK2_FWHT_DPP=1 \
    "$OPT_DUAL/llama-bench" -m "$MODEL_FP4Q8" -ngl 99 -fa 1 -p 16 -n 4 -b 16 -ub 16 -r 1 > "$ART_DIR/verify_p66_nmse.log" 2>&1
  grep -E "ink2 verify" "$ART_DIR/verify_p66_nmse.log" || true

  echo "=== [G2-5] 16K Decode KLD Gate (F16 SWA & SWA Q8_0 via INKLING2_SWA_KV_Q8=1) ==="
  local GOLD_BATCH="${KLD_GOLD_BATCH:-8}"
  local GOLD_UBATCH="${KLD_GOLD_UBATCH:-8}"
  local GOLD_META_ARGS=()
  if [[ ! -s "$KLD_CORPUS" || ! -s "$KLD_GOLD" ]]; then
    KLD_CLEANUP_TMP=1
    python3 - "$PUBLIC_SRC" "$KLD_CORPUS" << 'PYEOF'
import glob, os, sys
src, out = sys.argv[1], sys.argv[2]
files = [
    os.path.join(src, "README.md"),
    *sorted(glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)),
    os.path.join(src, "src", "llama-context.cpp"),
    os.path.join(src, "src", "llama-kv-cache.cpp"),
]
buf, total = [], 0
for p in files:
    if not os.path.isfile(p): continue
    with open(p, errors="ignore") as f: txt = f.read()
    buf.append(f"\n// === FILE: {os.path.relpath(p, src)} ===\n" + txt)
    total += len(txt)
    if total >= 230000: break
with open(out, "w") as f:
    f.write("\n".join(buf))
print(f"Built 16K KLD corpus: {out} ({os.path.getsize(out)} bytes)")
PYEOF
    rm -f "$KLD_GOLD"
    # Match decode-path -b 8 -ub 8 on gold base so candidate and reference use symmetric batching
    # (significantly slower than -b 2048 prefill gold; override with KLD_GOLD_BATCH=2048 KLD_GOLD_UBATCH=512 if needed).
    echo "[G2-5] Building Q8_0 F16-KV gold logits with -b ${GOLD_BATCH} -ub ${GOLD_UBATCH} (symmetric decode gold takes longer than -b 2048)..."
    INKLING2_FAST_DEV_LAYERS="6-17,23" \
    INKLING2_GLOBAL_ATTN_FAST_DEV="1" \
    INKLING2_OUTPUT_DEV="1" \
    INKLING2_GLOBAL_KV_Q8="0" \
    INKLING2_SWA_KV_Q8="0" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    "$OPT_DUAL/llama-perplexity" \
      -m "$MODEL_Q8" -f "$KLD_CORPUS" \
      -ngl 99 -fa 1 -c 16384 -b "$GOLD_BATCH" -ub "$GOLD_UBATCH" --chunks 1 \
      --kl-divergence-base "$KLD_GOLD" \
      > "$ART_DIR/kld16k_base_q8_f16.log" 2>&1
    GOLD_META_ARGS=(--gold-batch "$GOLD_BATCH" --gold-ubatch "$GOLD_UBATCH")
  fi
  python3 "$REPO_ROOT/scripts/benchmarks/inferbit_quality_gate.py" kld \
    --bin "$OPT_DUAL/llama-perplexity" --model "$MODEL_FP4Q8" --corpus "$KLD_CORPUS" \
    --kld-base "$KLD_GOLD" --kv-mode k8v4 --hip-visible-devices 1 \
    --extra-env INKLING2_IMPLICIT_CAUSAL_MASK=1 --extra-env INKLING2_FAR_DECODE_MAX_Q=8 \
    --extra-env GGML_CUDA_INK2_FWHT_DPP=1 --extra-env GGML_CUDA_INK2_FUSE_V2=1 \
    --ctx 16384 --batch 8 --ubatch 8 --chunks 1 "${GOLD_META_ARGS[@]}" --max-mean-kld 0.008 --min-top1 97.0 \
    --out "$ART_DIR/gate_p66_kld_f16swa.json"

  python3 "$REPO_ROOT/scripts/benchmarks/inferbit_quality_gate.py" kld \
    --bin "$OPT_DUAL/llama-perplexity" --model "$MODEL_FP4Q8" --corpus "$KLD_CORPUS" \
    --kld-base "$KLD_GOLD" --kv-mode k8v4 --hip-visible-devices 1 \
    --extra-env INKLING2_SWA_KV_Q8=1 --extra-env INKLING2_IMPLICIT_CAUSAL_MASK=1 \
    --extra-env INKLING2_FAR_DECODE_MAX_Q=8 --extra-env GGML_CUDA_INK2_FWHT_DPP=1 \
    --extra-env GGML_CUDA_INK2_FUSE_V2=1 \
    --ctx 16384 --batch 8 --ubatch 8 --chunks 1 "${GOLD_META_ARGS[@]}" --max-mean-kld 0.008 --min-top1 97.0 \
    --out "$ART_DIR/gate_p66_kld_q8swa.json"
}

run_single_case() {
  local tag="$1" fast_layers="$2" ctx="$3" kv_mode="$4" swa_q8="$5" target_chars="$6" req_temp="$7" req_topk="$8" single_gpu="$9"
  echo ""
  echo "=== [${tag}] ctx=${ctx} fast=${fast_layers} kv=${kv_mode} swa_q8=${swa_q8} single=${single_gpu} temp=${req_temp} ==="
  stop_server
  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local HIP_ENV=() FAST_ENV=() DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  if [[ "$single_gpu" == "1" ]]; then
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
  else
    FAST_ENV=(INKLING2_FAST_DEV_LAYERS="$fast_layers" INKLING2_OUTPUT_DEV="1")
  fi

  env "${HIP_ENV[@]}" "${FAST_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="$kv_mode" INKLING2_SWA_KV_Q8="$swa_q8" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" INKLING2_DFLASH2_ADAPTIVE="1" \
    INKLING2_DFLASH2_CTX_AWARE="1" INKLING2_DFLASH2_RLS="1" \
    INKLING2_NGRAM_ISOLATE="1" INKLING2_NGRAM_COMPETE="1" \
    INKLING2_SERVER_CKPT_EQUAL="1" INKLING2_SERVER_CKPT_PINNED="1" \
    GGML_CUDA_INK2_FWHT_DPP="1" GGML_CUDA_INK2_FUSE_V2="1" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    GGML_CUDA_INK2_MOE_MMVQ_SITU="1" GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "$tag"; then
    python3 - "$PORT" "$PUBLIC_SRC" "$target_chars" "$req_temp" "$req_topk" << 'PYEOF' | tee "$reslog"
import glob, json, os, sys, urllib.request
port, src, target_chars, req_temp, req_topk = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
candidates = sorted(
    glob.glob(os.path.join(src, "src", "*.cpp")) +
    glob.glob(os.path.join(src, "src", "models", "*.cpp")) +
    glob.glob(os.path.join(src, "common", "*.cpp")) +
    glob.glob(os.path.join(src, "docs", "**", "*.md"), recursive=True)
)
parts, total = [], 0
for p in candidates:
    if not os.path.isfile(p): continue
    txt = open(p, errors="ignore").read()
    parts.append(f"\n// ===== SOURCE FILE: {os.path.relpath(p, src)} =====\n" + txt)
    total += len(parts[-1])
    if total >= target_chars: break
corpus = "".join(parts)[:target_chars]
n = len(corpus)
i10, i50, i90 = int(n * 0.10), int(n * 0.50), int(n * 0.90)
m10 = "\n// [AUDIT_MARKER_ALPHA: code=COBALT-1094-VORTEX, module=early_init]\n"
m50 = "\n// [AUDIT_MARKER_BETA: code=QUARTZ-5528-MERIDIAN, module=mid_scheduler]\n"
m90 = "\n// [AUDIT_MARKER_GAMMA: code=AMBER-9317-SOLSTICE, module=late_sampler]\n"
doc = corpus[:i10] + m10 + corpus[i10:i50] + m50 + corpus[i50:i90] + m90 + corpus[i90:]

def chat(messages, max_tokens):
    payload = {
        "model": "inkling2", "messages": messages, "max_tokens": max_tokens,
        "temperature": req_temp, "top_p": 1.0, "top_k": req_topk, "min_p": 0.0,
        "seed": 42, "cache_prompt": True, "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode())

def fmt(task, resp, extra=None):
    t = resp.get("timings", {})
    dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
    pn, pms = t.get("predicted_n", 0) or 0, t.get("predicted_ms", 0.0) or 0.0
    steps = max(1, pn - da)
    out = {"task": task, "prompt_n": t.get("prompt_n"), "pp": round(t.get("prompt_per_second", 0.0), 2),
           "pred_n": pn, "tg": round(t.get("predicted_per_second", 0.0), 2),
           "ms_per_step": round(pms / steps, 2), "mean_len": round(pn / steps, 2),
           "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0}
    if extra: out.update(extra)
    return out

r1 = chat([{"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
           {"role": "user", "content": doc + "\n\nList the three exact AUDIT_MARKER codes (ALPHA, BETA, GAMMA) found in the codebase above, one per line."}], 384)
msg1 = r1["choices"][0]["message"]
content1 = msg1.get("content") or ""
reason1 = msg1.get("reasoning_content") or ""
finish1 = r1["choices"][0].get("finish_reason")
non_empty_c1 = bool(content1.strip())
print(json.dumps(fmt("multi_needle_3depth", r1, {
    "finish_reason": finish1,
    "content_len": len(content1),
    "reasoning_len": len(reason1),
    "hits": {
        "a": non_empty_c1 and ("COBALT-1094-VORTEX" in content1),
        "b": non_empty_c1 and ("QUARTZ-5528-MERIDIAN" in content1),
        "g": non_empty_c1 and ("AMBER-9317-SOLSTICE" in content1),
    },
    "reasoning_hits": {"a": "COBALT-1094-VORTEX" in reason1, "b": "QUARTZ-5528-MERIDIAN" in reason1, "g": "AMBER-9317-SOLSTICE" in reason1},
})))

r2 = chat([{"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
           {"role": "user", "content": doc + "\n\nWrite a concise 5-point technical summary of the memory management, KV cache, and context lifecycle architecture shown in the source files above."}], 256)
print(json.dumps(fmt("high_entropy_summary", r2)))

r3 = chat([{"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
           {"role": "user", "content": doc + "\n\nBased on the codebase conventions above, write a clean C++20 helper struct `kv_ring_window_guard` with methods `can_skip_prefill_inject(int64_t pos, int64_t prompt_len, int64_t n_swa)` and `reset()`."}], 256)
print(json.dumps(fmt("code_generation", r3)))
PYEOF
  fi
  stop_server
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

run_e2e_np1() {
  # np=1, t=0 (max-speed) dual-GPU matrix for 64k/128k/256k
  run_single_case "mx_64k_np1_dual_t0"  "0-21,23" 65536  "k8v4" 1 165000 "0.0" "1" 0
  run_single_case "mx_128k_np1_dual_t0" "0-21,23" 131072 "k8v4" 1 330000 "0.0" "1" 0
  run_single_case "mx_256k_np1_dual_t0" "0-19,23" 262144 "k8v4" 1 665000 "0.0" "1" 0
}

run_e2e_64k_single() {
  run_single_case "mx_64k_np1_single_t0" "" 65536 "k8v4" 1 165000 "0.0" "1" 1
}

run_e2e() {
  run_single_case "p66_64k_single_f16swa_t0" ""        65536  "k8v4" 0 165000 "0.0" "1" 1
  run_single_case "p66_64k_single_q8swa_t0"  ""        65536  "k8v4" 1 165000 "0.0" "1" 1
  run_single_case "p66_64k_single_q8swa_t1"  ""        65536  "k8v4" 1 165000 "1.0" "0" 1
  run_single_case "p66_128k_q8swa_t0"        "0-21,23" 131072 "k8v4" 1 330000 "0.0" "1" 0
  run_single_case "p66_128k_q8swa_t1"        "0-21,23" 131072 "k8v4" 1 330000 "1.0" "0" 0
  run_single_case "p66_256k_q8swa_t0"        "0-19,23" 262144 "k8v4" 1 665000 "0.0" "1" 0
  run_single_case "p66_256k_q8swa_t1"        "0-19,23" 262144 "k8v4" 1 665000 "1.0" "0" 0
}

run_np_case() {
  local tag="$1" np="$2" ctx="$3" ub="$4" fast_layers="$5" single_gpu="$6" p66_mode="$7"
  echo ""
  echo "=== [NP ${tag}] np=${np} ctx=${ctx} ub=${ub} fast=${fast_layers} single=${single_gpu} p66_mode=${p66_mode} ==="
  stop_server
  local srvlog="${ART_DIR}/np_${tag}_server.log"
  local tellog="${ART_DIR}/np_${tag}_telemetry.log"
  local reslog="${ART_DIR}/np_${tag}_results.json"
  rm -f "$srvlog" "$tellog" "$reslog"

  local HIP_ENV=() FAST_ENV=() DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  if [[ "$single_gpu" == "1" ]]; then
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
  else
    FAST_ENV=(INKLING2_FAST_DEV_LAYERS="$fast_layers" INKLING2_OUTPUT_DEV="1")
  fi

  local P66_ENV=()
  if [[ "$p66_mode" == "1" ]]; then
    P66_ENV=(
      INKLING2_SWA_KV_Q8="1"
      GGML_CUDA_INK2_FWHT_DPP="1"
      GGML_CUDA_INK2_FUSE_V2="1"
      GGML_CUDA_INK2_MOE_SITU_MAX_B="15"
      GGML_CUDA_INK2_MOE_F16="16"
      GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q="16"
      INKLING2_NP_MAX_VERIFY_TOKENS="32"
      INKLING2_NP_SYNC_DRAFT="1"
    )
  else
    P66_ENV=(
      INKLING2_SWA_KV_Q8="0"
      GGML_CUDA_INK2_FWHT_DPP="0"
      GGML_CUDA_INK2_FUSE_V2="0"
      GGML_CUDA_INK2_MOE_SITU_MAX_B="8"
      GGML_CUDA_INK2_MOE_F16="32"
      GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q="8"
      INKLING2_NP_MAX_VERIFY_TOKENS="0"
      INKLING2_NP_SYNC_DRAFT="0"
    )
  fi

  env "${HIP_ENV[@]}" "${FAST_ENV[@]}" "${P66_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="k8v4" INKLING2_IMPLICIT_CAUSAL_MASK="1" INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" INKLING2_DFLASH2_ADAPTIVE="1" \
    INKLING2_DFLASH2_CTX_AWARE="1" INKLING2_DFLASH2_RLS="1" \
    INKLING2_NGRAM_ISOLATE="1" INKLING2_NGRAM_COMPETE="1" \
    INKLING2_SERVER_CKPT_EQUAL="1" INKLING2_SERVER_CKPT_PINNED="1" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    GGML_CUDA_INK2_MOE_MMVQ_SITU="1" GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub "$ub" -np "$np" --ctx-checkpoints 1 \
      --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health "$srvlog" "np_${tag}"; then
    python3 - "$PORT" "$PUBLIC_SRC" "$np" "$reslog" << 'PYEOF' || { echo "ERROR [np_${tag}]: client request failed (likely OOM/crash)"; tail -n 12 "$srvlog" || true; echo '{"error":"server_failed"}' > "$reslog"; }
import concurrent.futures, glob, json, os, sys, time, urllib.request
port, src, np_slots, out_path = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
files = sorted(glob.glob(os.path.join(src, "src", "*.cpp")))[:8]
texts = [open(p, errors="ignore").read()[:14000] for p in files]
tasks = [
    ("slot0_summary", texts[0] + "\n\nWrite a concise 5-point technical architecture summary of the C++ file above."),
    ("slot1_codegen", texts[1] + "\n\nImplement a C++20 RAII scoped lock-free ring buffer helper inspired by the file above."),
    ("slot2_audit",   texts[2] + "\n\nIdentify 4 potential edge cases or invariants in the C++ source above."),
    ("slot3_design",  texts[3] + "\n\nDesign a unit test plan covering boundary conditions for the C++ module above."),
][:np_slots]

def run_one(item):
    name, prompt = item
    payload = json.dumps({
        "model": "inkling2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": 42,
        "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    wall_s = time.perf_counter() - t0
    tm = d.get("timings", {})
    dn, da = tm.get("draft_n", 0) or 0, tm.get("draft_n_accepted", 0) or 0
    return {
        "name": name, "wall_s": round(wall_s, 3),
        "prompt_n": tm.get("prompt_n", 0), "pp": round(tm.get("prompt_per_second", 0.0), 2),
        "pred_n": tm.get("predicted_n", 0), "tg": round(tm.get("predicted_per_second", 0.0), 2),
        "pred_ms": round(tm.get("predicted_ms", 0.0), 1),
        "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0,
    }

t_all0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
    results = list(ex.map(run_one, tasks))
wall_all = time.perf_counter() - t_all0
total_pred = sum(r["pred_n"] for r in results)
total_prompt = sum(r["prompt_n"] for r in results)
max_pred_s = max(r["pred_ms"] for r in results) / 1000.0
agg_gen_tps = round(total_pred / max_pred_s, 2) if max_pred_s > 0 else 0.0

# Pure concurrent decode phase: short prompts (~300 tok) so all slots decode simultaneously
short_tasks = [
    (f"pure_slot{i}", texts[i][:1000] + "\n\nWrite a detailed C++20 implementation with inline comments explaining concurrency invariants.")
    for i in range(np_slots)
]
t_p0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
    pure_results = list(ex.map(run_one, short_tasks))
pure_wall = time.perf_counter() - t_p0
pure_pred = sum(r["pred_n"] for r in pure_results)
pure_max_pred_s = max(r["pred_ms"] for r in pure_results) / 1000.0
pure_agg_tps = round(pure_pred / pure_max_pred_s, 2) if pure_max_pred_s > 0 else 0.0

summary = {
    "np": np_slots,
    "mixed_wall_s": round(wall_all, 3),
    "mixed_total_prompt": total_prompt,
    "mixed_total_pred": total_pred,
    "mixed_agg_decode_tps": agg_gen_tps,
    "mixed_avg_slot_tg": round(sum(r["tg"] for r in results) / len(results), 2),
    "pure_wall_s": round(pure_wall, 3),
    "pure_agg_decode_tps": pure_agg_tps,
    "pure_avg_slot_tg": round(sum(r["tg"] for r in pure_results) / len(pure_results), 2),
    "pure_accept_rate": round(sum(r["accept_rate"] for r in pure_results) / len(pure_results), 1),
    "slots": results,
    "pure_slots": pure_results,
}
open(out_path, "w").write(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k not in ("slots", "pure_slots")}, indent=2))
PYEOF
  fi
  grep -E "graphs reused|graph reallocs" "$srvlog" | tail -n 4 || true
  stop_server
  summarize_telemetry "np_${tag}" "$tellog" "${ART_DIR}/np_${tag}_telemetry_summary.log" overwrite
}

run_np() {
  # 64k dual-GPU -np 2 (0-21,23, -ub 512) & -np 4 (0-20,23, -ub 512): strictly <= 19.0 GiB redline
  run_np_case "64k_d_np2_p65"  2 65536  512 "0-21,23" 0 0
  run_np_case "64k_d_np2_p66"  2 65536  512 "0-21,23" 0 1
  run_np_case "64k_d_np4_p65"  4 65536  512 "0-20,23" 0 0
  run_np_case "64k_d_np4_p66"  4 65536  512 "0-20,23" 0 1
  # 128k dual-GPU -np 2 (0-19,23, -ub 512) & -np 4 (0-19,23, -ub 512): strictly <= 19.0 GiB redline
  run_np_case "128k_d_np2_p65" 2 131072 512 "0-19,23" 0 0
  run_np_case "128k_d_np2_p66" 2 131072 512 "0-19,23" 0 1
  run_np_case "128k_d_np4_p65" 4 131072 512 "0-19,23" 0 0
  run_np_case "128k_d_np4_p66" 4 131072 512 "0-19,23" 0 1
}

run_np_one() {
  # Single targeted np case for A/B sweeps (power wall, ub, mode); env: NP_TAG/NP_N/NP_CTX/NP_UB/NP_FAST/NP_P66
  run_np_case "${NP_TAG:-64k_d_np4_p66}" "${NP_N:-4}" "${NP_CTX:-65536}" "${NP_UB:-512}" "${NP_FAST:-0-20,23}" 0 "${NP_P66:-1}"
}

case "$MODE" in
  gate)    run_gate ;;
  e2e)     run_e2e ;;
  np)      run_np ;;
  np_one)  run_np_one ;;
  e2e_np1) run_e2e_np1 ;;
  e2e_64k_single) run_e2e_64k_single ;;
  np2_128) run_np_case "128k_d_np2_p65" 2 131072 512 "0-19,23" 0 0; run_np_case "128k_d_np2_p66" 2 131072 512 "0-19,23" 0 1 ;;
  all)     run_gate; run_e2e; run_np ;;
  *) echo "Usage: $0 [gate|e2e|e2e_np1|np|np_one|np2_128|all]" >&2; exit 1 ;;
esac
