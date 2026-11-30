#!/usr/bin/env bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Phase 6.5 (HIP DPP + ON_DEVICE + RLS Discrete Tiers + Equal-ubatch + Async Pinned Checkpoint + N-gram Compete)
# Verification, Quality Gate, TTFT A/B, NativeFP4-Q8 E2E, and Pure Q8_0 E2E Telemetry Suite
# Subcommands:
#   - gate: ISA DPP check, ROCm0/ROCm1 test-backend-ops, ctest, 16K decode KLD gate, greedy identity gate
#   - ttft: Multi-turn follow-up & mid-increment TTFT A/B (PINNED=1 vs 0, EQUAL=1 vs 0) + slot-save verify
#   - e2e:  NativeFP4-Q8 64k single-GPU / 128k / 256k dual-temp real 3-task codebase suite + telemetry
#   - q8:   Pure Q8_0 128k / 256k (Opt-1A + K8V4 + dflash2_ngram) dual-temp real 3-task codebase suite + telemetry
set -euo pipefail

MODE="${1:-gate}"
OPT_DUAL="${OPT_DUAL:-${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-dual/bin}"
BUILD_DIR="${BUILD_DIR:-$(dirname "$OPT_DUAL")}"
PUBLIC_SRC="${PUBLIC_SRC:-${REPO_ROOT}/src/llama.cpp-inkling2-amd}"
MODEL_Q8="${MODEL_Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf}"
MODEL_FP4Q8="${MODEL_FP4Q8:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf}"
MODEL_DFLASH2="${MODEL_DFLASH2:-${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf}"
ART_DIR="${ART_DIR:-${REPO_ROOT}/artifacts/phase7/p65_run}"
PORT="${PORT:-18194}"
PORT2="${PORT2:-18195}"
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
LPID2=""
MON_PID=""
KLD_TMP_LOGITS="${ART_DIR}/.tmp_kld16k_gold.logits"
KLD_TMP_CORPUS="${ART_DIR}/.tmp_kld16k_corpus.txt"

cleanup() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; MON_PID=""; fi
  if [[ -n "$LPID" ]]; then kill "$LPID" 2>/dev/null || true; wait "$LPID" 2>/dev/null || true; LPID=""; fi
  if [[ -n "$LPID2" ]]; then kill "$LPID2" 2>/dev/null || true; wait "$LPID2" 2>/dev/null || true; LPID2=""; fi
  rm -f "$KLD_TMP_LOGITS" "$KLD_TMP_CORPUS"
}
trap cleanup EXIT

read_temp_c() {
  local p="$1"
  if [[ -r "$p" ]]; then awk '{printf "%.1f", $1/1000.0}' "$p"; else echo "NA"; fi
}

read_pwr_w() {
  local hwm="$1"
  if [[ -r "${hwm}/power1_average" ]]; then
    awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_average" 2>/dev/null || echo "NA"
  elif [[ -r "${hwm}/power1_input" ]]; then
    awk '{printf "%.1f", $1/1000000.0}' "${hwm}/power1_input" 2>/dev/null || echo "NA"
  else
    echo "NA"
  fi
}

start_telemetry() {
  local outfile="$1"
  echo "ts,mi50_vram_b,rx7900_vram_b,mi50_junc_c,mi50_mem_c,mi50_pwr_w,rx7900_junc_c,rx7900_mem_c,rx7900_pwr_w" > "$outfile"
  (
    while true; do
      local ts v0 v1 t0j t0m p0 t1j t1m p1
      ts="$(date +%s)"
      v0="$(cat "${DEV_MI50}/mem_info_vram_used" 2>/dev/null || echo 0)"
      v1="$(cat "${DEV_7900}/mem_info_vram_used" 2>/dev/null || echo 0)"
      t0j="$(read_temp_c "${HWMON_MI50}/temp2_input")"
      t0m="$(read_temp_c "${HWMON_MI50}/temp3_input")"
      p0="$(read_pwr_w "${HWMON_MI50}")"
      t1j="$(read_temp_c "${HWMON_7900}/temp2_input")"
      t1m="$(read_temp_c "${HWMON_7900}/temp3_input")"
      p1="$(read_pwr_w "${HWMON_7900}")"
      echo "${ts},${v0},${v1},${t0j},${t0m},${p0},${t1j},${t1m},${p1}" >> "$outfile"
      sleep 1
    done
  ) &
  MON_PID=$!
}

stop_servers() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; wait "$MON_PID" 2>/dev/null || true; MON_PID=""; fi
  if [[ -n "$LPID" ]]; then kill "$LPID" 2>/dev/null || true; wait "$LPID" 2>/dev/null || true; LPID=""; fi
  if [[ -n "$LPID2" ]]; then kill "$LPID2" 2>/dev/null || true; wait "$LPID2" 2>/dev/null || true; LPID2=""; fi
  sleep 2
}

wait_health_port() {
  local pid="$1" port="$2" srvlog="$3" tag="$4"
  for _ in $(seq 1 240); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR [${tag}]: llama-server exited prematurely!"
      tail -n 30 "$srvlog" || true
      return 1
    fi
    if curl -s "http://127.0.0.1:${port}/health" | grep -q '"status":"ok"'; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR [${tag}]: server health timeout on port ${port}"
  return 1
}

summarize_telemetry() {
  local tag="$1" tellog="$2" reslog="$3"
  python3 - "$tag" "$tellog" << 'PYEOF' | tee -a "$reslog"
import csv, sys
tag, path = sys.argv[1], sys.argv[2]
max_v0 = max_v1 = 0
max_t0j = max_t0m = max_t1j = max_t1m = 0.0
max_p0 = max_p1 = 0.0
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
  echo "=== [G1-1] ISA Audit: DPP / ds_swizzle vs ds_bpermute in mmvq & ink2_moe_mmvq_situ (per-arch fatbin) ==="
  python3 - "$BUILD_DIR" "$ART_DIR/isa_dpp_audit.txt" << 'PYEOF'
import os, subprocess, sys, tempfile
build_dir, out_path = sys.argv[1], sys.argv[2]
llvm = "/opt/rocm/lib/llvm/bin"
objs = [
    ("mmvq.cu.o", os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvq.cu.o")),
    ("mmvf.cu.o", os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvf.cu.o")),
]
targets = ("mul_mat_vec_q", "ink2_moe_mmvq_situ", "mul_mat_vec_f")
lines, tot = [], {"dpp": 0, "swizzle": 0, "bpermute": 0}
with tempfile.TemporaryDirectory() as td:
    for name, obj in objs:
        if not os.path.exists(obj):
            lines.append(f"{name}: missing object {obj}")
            continue
        fb = os.path.join(td, name + ".fb")
        subprocess.run([f"{llvm}/llvm-objcopy", "--dump-section", f".hip_fatbin={fb}", obj], check=True)
        for arch in ("gfx906", "gfx1100"):
            hsaco = os.path.join(td, f"{name}.{arch}.hsaco")
            target = f"hipv4-amdgcn-amd-amdhsa--{arch}"
            r = subprocess.run([f"{llvm}/clang-offload-bundler", "--unbundle", "--type=o",
                                f"--targets={target}", f"--input={fb}", f"--output={hsaco}"],
                               capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(hsaco):
                lines.append(f"{name} [{arch}]: unbundle failed")
                continue
            dis = subprocess.run([f"{llvm}/llvm-objdump", "-d", f"--mcpu={arch}", hsaco],
                                 capture_output=True, text=True, errors="ignore").stdout
            stats, cur = {}, ""
            matched = 0
            for ln in dis.splitlines():
                if ln.endswith(">:") and "<" in ln:
                    sym = ln.split("<", 1)[1].rsplit(">:", 1)[0]
                    cur = sym if any(t in sym for t in targets) else ""
                    if cur:
                        stats.setdefault(cur, {"dpp": 0, "swizzle": 0, "bpermute": 0})
                elif cur:
                    if "_dpp" in ln or "dpp" in ln: stats[cur]["dpp"] += 1
                    if "ds_swizzle_b32" in ln:     stats[cur]["swizzle"] += 1
                    if "ds_bpermute_b32" in ln:    stats[cur]["bpermute"] += 1
            tot_dpp = sum(v["dpp"] for v in stats.values())
            tot_swz = sum(v["swizzle"] for v in stats.values())
            tot_bpr = sum(v["bpermute"] for v in stats.values())
            for k in ("dpp", "swizzle", "bpermute"):
                tot[k] += {"dpp": tot_dpp, "swizzle": tot_swz, "bpermute": tot_bpr}[k]
            lines.append(f"{name:10s} [{arch:7s}]: kernels={len(stats):4d} dpp={tot_dpp:5d}, ds_swizzle={tot_swz:4d}, ds_bpermute={tot_bpr:4d}")
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"ISA audit (fatbin): dpp={tot['dpp']}, ds_swizzle={tot['swizzle']}, ds_bpermute={tot['bpermute']}")
PYEOF

  echo "=== [G1-2] test-backend-ops on ROCm0 (MI50) and ROCm1 (7900 XT) ==="
  "$OPT_DUAL/test-backend-ops" test -b ROCm0 -o MUL_MAT > "$ART_DIR/ops_rocm0_mulmat.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm0_mulmat.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm0 -o MUL_MAT_ID > "$ART_DIR/ops_rocm0_mulmatid.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm0_mulmatid.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm0 -o FLASH_ATTN_EXT_BANDED > "$ART_DIR/ops_rocm0_fa.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm0_fa.log"

  "$OPT_DUAL/test-backend-ops" test -b ROCm1 -o MUL_MAT > "$ART_DIR/ops_rocm1_mulmat.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm1_mulmat.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm1 -o MUL_MAT_ID > "$ART_DIR/ops_rocm1_mulmatid.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm1_mulmatid.log"
  "$OPT_DUAL/test-backend-ops" test -b ROCm1 -o FLASH_ATTN_EXT_BANDED > "$ART_DIR/ops_rocm1_fa.log" 2>&1
  tail -n 3 "$ART_DIR/ops_rocm1_fa.log"

  echo "=== [G1-3] ctest (sampling / chat / speculative rejection sampling) ==="
  ctest --test-dir "$BUILD_DIR" -R "^(test-sampling|test-chat|test-speculative-rejection-sampling)$" --output-on-failure | tee "$ART_DIR/ctest_p65.log"

  echo "=== [G1-4] 16K Decode-Path KLD Gate (inferbit_quality_gate.py) ==="
  python3 - "$PUBLIC_SRC" "$KLD_TMP_CORPUS" << 'PYEOF'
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
  rm -f "$KLD_TMP_LOGITS"
  INKLING2_FAST_DEV_LAYERS="6-17,23" \
  INKLING2_GLOBAL_ATTN_FAST_DEV="1" \
  INKLING2_OUTPUT_DEV="1" \
  INKLING2_GLOBAL_KV_Q8="0" \
  INKLING2_IMPLICIT_CAUSAL_MASK="1" \
  "$OPT_DUAL/llama-perplexity" \
    -m "$MODEL_Q8" -f "$KLD_TMP_CORPUS" \
    -ngl 99 -fa 1 -c 16384 -b 2048 -ub 512 --chunks 1 \
    --kl-divergence-base "$KLD_TMP_LOGITS" \
    > "$ART_DIR/kld16k_base_q8_f16.log" 2>&1

  python3 "$REPO_ROOT/scripts/benchmarks/inferbit_quality_gate.py" kld \
    --bin "$OPT_DUAL/llama-perplexity" \
    --model "$MODEL_FP4Q8" \
    --corpus "$KLD_TMP_CORPUS" \
    --kld-base "$KLD_TMP_LOGITS" \
    --kv-mode k8v4 --hip-visible-devices 1 \
    --extra-env INKLING2_IMPLICIT_CAUSAL_MASK=1 \
    --extra-env INKLING2_FAR_DECODE_MAX_Q=8 \
    --ctx 16384 --batch 8 --ubatch 8 --chunks 1 \
    --max-mean-kld 0.008 --min-top1 97.0 \
    --out "$ART_DIR/gate_p65_kld_k8v4.json"

  echo "=== [G1-5] Greedy Identity Gate (DRAFTER=none vs Phase 6.5 dflash2_ngram, temp=0 seed=42) ==="
  stop_servers
  HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
  INKLING2_FAR_DECODE_MAX_Q=8 GGML_CUDA_INK2_MMA_FAR_MIN_Q=4 \
  GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 GGML_CUDA_INK2_MOE_LDS1_Q8=1 \
  GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
  "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$ART_DIR/id_ref_server.log" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$ART_DIR/id_ref_server.log" "id_ref"
  python3 - "$PORT" "$ART_DIR/id_ref_outputs.json" << 'PYEOF'
import json, os, sys, urllib.request
port, out_path = int(sys.argv[1]), sys.argv[2]
prompts = [
    "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
    "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
]
prompts = [p for p in prompts]
outs = []
if os.environ.get("ID_WARMUP", "0") == "1":
    warm = [{"role": "user", "content": "Write a one-line haiku about PCIe latency."}]
    payload = json.dumps({
        "model": "inkling2", "messages": warm,
        "temperature": 0.0, "top_k": 1, "seed": 7, "max_tokens": 16, "stream": False,
        "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()
    print("[identity] warm-up request done (first-inference effect excluded)")
for p in prompts:
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": p}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    outs.append(((d["choices"][0]["message"].get("reasoning_content") or "") + "\n" + (d["choices"][0]["message"].get("content") or "")).strip())
assert all(len(x) > 20 for x in outs), f"Empty ref outputs: {[len(x) for x in outs]}"
with open(out_path, "w") as f: json.dump(outs, f, indent=2)
print(f"Captured {len(outs)} ref greedy outputs (lens={[len(x) for x in outs]})")
PYEOF
  stop_servers

  HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
  INKLING2_FAR_DECODE_MAX_Q=8 INKLING2_DFLASH_SWA_TAIL_ONLY=1 INKLING2_DFLASH2_ADAPTIVE=1 \
  INKLING2_DFLASH2_CTX_AWARE=1 INKLING2_DFLASH2_RLS=1 INKLING2_NGRAM_ISOLATE=1 INKLING2_NGRAM_COMPETE=1 \
  INKLING2_SERVER_CKPT_EQUAL=1 INKLING2_SERVER_CKPT_PINNED=1 \
  GGML_CUDA_INK2_MMA_FAR_MIN_Q=4 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
  GGML_CUDA_INK2_MOE_LDS1_Q8=1 GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
  "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0 \
    --spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
    --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
    -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$ART_DIR/id_cand_server.log" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$ART_DIR/id_cand_server.log" "id_cand"
  python3 - "$PORT" "$ART_DIR/id_ref_outputs.json" "$ART_DIR/gate_p65_identity.json" << 'PYEOF'
import json, sys, urllib.request
port, ref_path, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ref_outs = json.load(open(ref_path))
prompts = [
    "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
    "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
]
mismatches = []
results = []
for idx, (p, ref_out) in enumerate(zip(prompts, ref_outs)):
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": p}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    cand_out = ((d["choices"][0]["message"].get("reasoning_content") or "") + "\n" + (d["choices"][0]["message"].get("content") or "")).strip()
    assert len(ref_out) > 20 and len(cand_out) > 20, f"Empty output on prompt {idx}"
    exact = (ref_out == cand_out)
    if not exact:
        first_diff = next((i for i, (a, b) in enumerate(zip(ref_out, cand_out)) if a != b), min(len(ref_out), len(cand_out)))
        mismatches.append({"prompt_idx": idx, "first_diff_char": first_diff,
                           "ref_snippet": ref_out[max(0, first_diff-20):first_diff+40],
                           "cand_snippet": cand_out[max(0, first_diff-20):first_diff+40]})
    results.append({"prompt_idx": idx, "exact_match": exact, "len_ref": len(ref_out), "len_cand": len(cand_out)})
report = {"gate": "greedy_identity_single_gpu", "passed": len(mismatches) == 0, "results": results, "mismatches": mismatches}
with open(out_path, "w") as f: json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
sys.exit(0 if report["passed"] else 1)
PYEOF
  stop_servers
}

run_ttft_case() {
  local tag="$1" single_gpu="$2" fast_layers="$3" ctx="$4" pinned="$5" equal="$6"
  echo "=== [TTFT ${tag}] single=${single_gpu} ctx=${ctx} PINNED=${pinned} EQUAL=${equal} ==="
  stop_servers
  local srvlog="$ART_DIR/ttft_${tag}_server.log"
  local reslog="$ART_DIR/ttft_${tag}_results.json"
  local slotdir="$ART_DIR/.slot_tmp_${tag}"
  rm -rf "$slotdir"; mkdir -p "$slotdir"; chmod 700 "$slotdir"

  local HIP_ENV=() FAST_ENV=() DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  if [[ "$single_gpu" == "1" ]]; then
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
  else
    FAST_ENV=(INKLING2_FAST_DEV_LAYERS="$fast_layers" INKLING2_OUTPUT_DEV="1")
  fi

  env "${HIP_ENV[@]}" "${FAST_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="k8v4" INKLING2_IMPLICIT_CAUSAL_MASK="1" INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" INKLING2_DFLASH2_ADAPTIVE="1" INKLING2_DFLASH2_CTX_AWARE="1" \
    INKLING2_DFLASH2_RLS="1" INKLING2_NGRAM_ISOLATE="1" INKLING2_NGRAM_COMPETE="1" \
    INKLING2_SERVER_CKPT_PINNED="$pinned" INKLING2_SERVER_CKPT_EQUAL="$equal" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" GGML_CUDA_INK2_MOE_F16_Q="64" GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" GGML_CUDA_INK2_MOE_MMVQ_SITU="1" GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --slot-save-path "$slotdir" --jinja --temp 0.0 --top-k 1 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$srvlog" "ttft_${tag}"

  python3 - "$PORT" "$PUBLIC_SRC" "$reslog" << 'PYEOF'
import glob, json, os, sys, time, urllib.request
port, src, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
files = sorted(glob.glob(os.path.join(src, "src", "*.cpp")))
parts = []
for p in files[:6]:
    parts.append(open(p, errors="ignore").read())
base_doc = "\n".join(parts)[:48000]
mid_addon = "\n".join(parts)[48000:53500]  # ~1,300-1,600 token mid-increment

def stream_ttft(messages, max_tokens=48):
    payload = json.dumps({
        "model": "inkling2", "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": True, "stream": True,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    timings = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "timings" in obj:
                timings = obj["timings"]
            delta = obj.get("choices", [{}])[0].get("delta", {})
            tok_txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if tok_txt:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(tok_txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {"ttft_ms": round(ttft_ms or total_ms, 2), "total_ms": round(total_ms, 2),
            "prompt_n": timings.get("prompt_n"), "cache_n": timings.get("cache_n"),
            "pred_n": timings.get("predicted_n"), "text": "".join(chunks)}

# Turn 0: warm base prefix
msgs0 = [{"role": "user", "content": base_doc + "\n\nSummarize the file structure in 2 sentences."}]
r0 = stream_ttft(msgs0, 48)

# Turns 1..5: short follow-up edits (~20 tokens delta, hits checkpoint rewind + new checkpoint capture!)
short_ttfts = []
short_texts = []
for i in range(5):
    m = [{"role": "user", "content": base_doc + f"\n\nQuestion {i}: list 3 function names from the snippet above."}]
    ri = stream_ttft(m, 32)
    short_ttfts.append(ri["ttft_ms"])
    short_texts.append(ri["text"])

# Turn 6: mid-increment (~1,400 tokens delta, exercises equal-ubatch checkpoint boundary)
mid_ttfts = []
for i in range(3):
    m = [{"role": "user", "content": base_doc + mid_addon + f"\n\nMid-question {i}: state the key invariant in 2 sentences."}]
    rm = stream_ttft(m, 32)
    mid_ttfts.append(rm["ttft_ms"])

# Slot save & restore verification
def slot_action(action):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/slots/0?action={action}",
        data=json.dumps({"filename": "slot0_p65.bin"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())

save_res = slot_action("save")
restore_res = slot_action("restore")
# Re-run exact Question 0 after restore to confirm deterministic rewind consistency
recheck = stream_ttft([{"role": "user", "content": base_doc + "\n\nQuestion 0: list 3 function names from the snippet above."}], 32)

summary = {
    "turn0_ttft_ms": r0["ttft_ms"],
    "short_followup_ttft_ms": short_ttfts,
    "short_followup_median_ms": sorted(short_ttfts)[len(short_ttfts)//2],
    "mid_increment_ttft_ms": mid_ttfts,
    "mid_increment_median_ms": sorted(mid_ttfts)[len(mid_ttfts)//2],
    "slot_save_bytes": save_res.get("n_saved") or save_res.get("n_bytes"),
    "slot_restore_ok": bool(restore_res),
    "rewind_exact_match": (recheck["text"] == short_texts[0]),
    "rewind_diff_first_char": (next((i for i, (a, b) in enumerate(zip(short_texts[0], recheck["text"])) if a != b), min(len(short_texts[0]), len(recheck["text"]))) if recheck["text"] != short_texts[0] else -1),
    "rewind_q0_sample": short_texts[0][:160],
    "rewind_recheck_sample": recheck["text"][:160],
    "rewind_recheck_ttft_ms": recheck["ttft_ms"],
    "q0_sample": short_texts[0][:120],
}
with open(out_path, "w") as f: json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
PYEOF
  stop_servers
  rm -rf "$slotdir"
}

run_ttft() {
  run_ttft_case "64k_single_off" 1 ""        65536  0 0
  run_ttft_case "64k_single_on"  1 ""        65536  1 1
  run_ttft_case "128k_dual_off"  0 "0-21,23" 131072 0 0
  run_ttft_case "128k_dual_on"   0 "0-21,23" 131072 1 1
}

run_real_case() {
  local tag="$1" model="$2" fast_layers="$3" ctx="$4" ubatch="$5" kv_mode="$6" target_chars="$7" req_temp="$8" req_topk="$9" single_gpu="${10:-0}" opt1a="${11:-0}"
  echo ""
  echo "=== [${tag}] model=$(basename "$model") ctx=${ctx} ub=${ubatch} fast=${fast_layers} kv=${kv_mode} single=${single_gpu} opt1a=${opt1a} temp=${req_temp} ==="
  stop_servers
  local srvlog="${ART_DIR}/${tag}_server.log"
  local tellog="${ART_DIR}/${tag}_telemetry.log"
  local reslog="${ART_DIR}/${tag}_results.log"
  rm -f "$srvlog" "$tellog" "$reslog"

  local HIP_ENV=() FAST_ENV=() OPT1A_ENV=() DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm1)
  if [[ "$single_gpu" == "1" ]]; then
    HIP_ENV=(HIP_VISIBLE_DEVICES=1)
    DEV_ARGS=(-md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0)
  else
    FAST_ENV=(INKLING2_FAST_DEV_LAYERS="$fast_layers" INKLING2_OUTPUT_DEV="1")
  fi
  if [[ "$opt1a" == "1" ]]; then
    OPT1A_ENV=(INKLING2_GLOBAL_ATTN_FAST_DEV="1")
  fi

  env "${HIP_ENV[@]}" "${FAST_ENV[@]}" "${OPT1A_ENV[@]}" \
    INKLING2_GLOBAL_KV_Q8="$kv_mode" \
    INKLING2_IMPLICIT_CAUSAL_MASK="1" \
    INKLING2_FAR_DECODE_MAX_Q="8" \
    INKLING2_DFLASH_SWA_TAIL_ONLY="1" \
    INKLING2_DFLASH2_ADAPTIVE="1" \
    INKLING2_DFLASH2_CTX_AWARE="1" \
    INKLING2_DFLASH2_RLS="1" \
    INKLING2_DFLASH2_RLS_LOG="1" \
    INKLING2_NGRAM_ISOLATE="1" \
    INKLING2_NGRAM_COMPETE="1" \
    INKLING2_NGRAM_COMPETE_LOG="1" \
    INKLING2_SERVER_CKPT_EQUAL="1" \
    INKLING2_SERVER_CKPT_PINNED="1" \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="4" \
    GGML_CUDA_INK2_MOE_F16_Q="64" \
    GGML_CUDA_INK2_MOE_RPB="4" \
    GGML_CUDA_INK2_MOE_LDS1_Q8="1" \
    GGML_CUDA_INK2_MOE_MMVQ_SITU="1" \
    GGML_CUDA_INK2_MOE_SITU_RPB="2" \
    "$OPT_DUAL/llama-server" \
      -m "$model" \
      "${DEV_ARGS[@]}" \
      --spec-type ngram-mod,draft-dflash2 \
      --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c "$ctx" -b 2048 -ub "$ubatch" -np 1 --ctx-checkpoints 2 \
      --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
      --host 127.0.0.1 --port "$PORT" > "$srvlog" 2>&1 &
  LPID=$!
  start_telemetry "$tellog"

  if wait_health_port "$LPID" "$PORT" "$srvlog" "$tag"; then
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
    with open(p, errors="ignore") as f: txt = f.read()
    block = f"\n// ===== SOURCE FILE: {os.path.relpath(p, src)} =====\n" + txt
    parts.append(block); total += len(block)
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
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))

def fmt(task, resp, extra=None):
    t = resp.get("timings", {})
    dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
    pn = t.get("predicted_n", 0) or 0
    pms = t.get("predicted_ms", 0.0) or 0.0
    steps = max(1, pn - da)
    out = {
        "task": task, "prompt_n": t.get("prompt_n"), "pp": round(t.get("prompt_per_second", 0.0), 2),
        "pred_n": pn, "tg": round(t.get("predicted_per_second", 0.0), 2),
        "ms_per_step": round(pms / steps, 2), "mean_len": round(pn / steps, 2),
        "draft_n": dn, "draft_acc": da, "accept_rate": round(100.0 * da / dn, 1) if dn else 0.0,
    }
    if extra:
        out.update(extra)
    return out

r1 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nList the three exact AUDIT_MARKER codes (ALPHA, BETA, GAMMA) found in the codebase above, one per line."},
], 384)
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
    "reasoning_hits": {
        "a": "COBALT-1094-VORTEX" in reason1,
        "b": "QUARTZ-5528-MERIDIAN" in reason1,
        "g": "AMBER-9317-SOLSTICE" in reason1,
    },
}), ensure_ascii=False))

r2 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nWrite a concise 5-point technical summary of the memory management, KV cache, and context lifecycle architecture shown in the source files above."},
], 256)
print(json.dumps(fmt("high_entropy_summary", r2), ensure_ascii=False))

r3 = chat([
    {"role": "system", "content": "You are a precise systems engineer auditing a C++ codebase."},
    {"role": "user", "content": doc + "\n\nBased on the codebase conventions above, write a clean C++20 helper struct `kv_ring_window_guard` with methods `can_skip_prefill_inject(int64_t pos, int64_t prompt_len, int64_t n_swa)` and `reset()`."},
], 256)
print(json.dumps(fmt("code_generation", r3), ensure_ascii=False))
PYEOF
  fi
  stop_servers
  summarize_telemetry "$tag" "$tellog" "$reslog"
}

run_e2e() {
  run_real_case "p65_64k_single_k8v4_t0" "$MODEL_FP4Q8" ""        65536  1024 "k8v4" 165000 "0.0" "1" 1 0
  run_real_case "p65_64k_single_k8v4_t1" "$MODEL_FP4Q8" ""        65536  1024 "k8v4" 165000 "1.0" "0" 1 0
  run_real_case "p65_128k_k8v4_t0"       "$MODEL_FP4Q8" "0-21,23" 131072 1024 "k8v4" 330000 "0.0" "1" 0 0
  run_real_case "p65_128k_k8v4_t1"       "$MODEL_FP4Q8" "0-21,23" 131072 1024 "k8v4" 330000 "1.0" "0" 0 0
  run_real_case "p65_256k_k8v4_t0"       "$MODEL_FP4Q8" "0-19,23" 262144 1024 "k8v4" 665000 "0.0" "1" 0 0
  run_real_case "p65_256k_k8v4_t1"       "$MODEL_FP4Q8" "0-19,23" 262144 1024 "k8v4" 665000 "1.0" "0" 0 0
}

run_q8() {
  run_real_case "p65_q8_128k_k8v4_t0" "$MODEL_Q8" "6-17,23" 131072 1024 "k8v4" 330000 "0.0" "1" 0 1
  run_real_case "p65_q8_128k_k8v4_t1" "$MODEL_Q8" "6-17,23" 131072 1024 "k8v4" 330000 "1.0" "0" 0 1
  run_real_case "p65_q8_256k_k8v4_t0" "$MODEL_Q8" "6-17"    262144 512  "k8v4" 665000 "0.0" "1" 0 1
  run_real_case "p65_q8_256k_k8v4_t1" "$MODEL_Q8" "6-17"    262144 512  "k8v4" 665000 "1.0" "0" 0 1
}

run_isa_and_identity() {
  echo "=== [G1-1b] Real GPU Fatbin ISA Audit (gfx906 & gfx1100 mmvq.cu.o / mmvf.cu.o) ==="
  python3 - "$BUILD_DIR" "$ART_DIR/isa_gpu_dpp_audit.txt" << 'PYEOF'
import os, subprocess, sys, tempfile
build_dir, out_path = sys.argv[1], sys.argv[2]
llvm = "/opt/rocm/lib/llvm/bin"
objs = [
    ("mmvq.cu.o", os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvq.cu.o")),
    ("mmvf.cu.o", os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda/mmvf.cu.o")),
]
lines_out = []
with tempfile.TemporaryDirectory() as td:
    for name, obj in objs:
        fb = os.path.join(td, name + ".fb")
        subprocess.run([f"{llvm}/llvm-objcopy", "--dump-section", f".hip_fatbin={fb}", obj], check=True)
        for arch in ("gfx906", "gfx1100"):
            hsaco = os.path.join(td, f"{name}.{arch}.hsaco")
            target = f"hipv4-amdgcn-amd-amdhsa--{arch}"
            r = subprocess.run([f"{llvm}/clang-offload-bundler", "--unbundle", "--type=o", f"--targets={target}", f"--input={fb}", f"--output={hsaco}"], capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(hsaco):
                lines_out.append(f"{name} [{arch}]: unbundle failed: {r.stderr.strip()}")
                continue
            dis = subprocess.run([f"{llvm}/llvm-objdump", "-d", f"--mcpu={arch}", hsaco], capture_output=True, text=True, errors="ignore").stdout
            dpp = dis.count("_dpp")
            swz = dis.count("ds_swizzle_b32")
            bpr = dis.count("ds_bpermute_b32")
            # Check ink2_moe_mmvq_situ specifically in mmvq.cu.o
            situ_dpp = situ_swz = situ_bpr = 0
            in_situ = False
            for ln in dis.splitlines():
                if ln.endswith(">:") and "<" in ln:
                    in_situ = "ink2_moe_mmvq_situ" in ln
                elif in_situ:
                    if "_dpp" in ln: situ_dpp += 1
                    if "ds_swizzle_b32" in ln: situ_swz += 1
                    if "ds_bpermute_b32" in ln: situ_bpr += 1
            msg = f"{name:10s} [{arch:7s}]: dpp={dpp:5d}, ds_swizzle={swz:4d}, ds_bpermute={bpr:4d}"
            if name == "mmvq.cu.o":
                msg += f" | ink2_moe_mmvq_situ: dpp={situ_dpp}, ds_swizzle={situ_swz}, ds_bpermute={situ_bpr}"
            lines_out.append(msg)
with open(out_path, "w") as f:
    f.write("\n".join(lines_out) + "\n")
print("\n".join(lines_out))
PYEOF

  echo "=== [G1-5b] Non-Empty Greedy Identity Gate (DRAFTER=none vs Phase 6.5 dflash2_ngram, temp=0 seed=42) ==="
  stop_servers
  HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
  INKLING2_FAR_DECODE_MAX_Q=8 GGML_CUDA_INK2_MMA_FAR_MIN_Q=4 \
  GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 GGML_CUDA_INK2_MOE_LDS1_Q8=1 \
  GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
  "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$ART_DIR/id_ref_server.log" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$ART_DIR/id_ref_server.log" "id_ref"
  python3 - "$PORT" "$ART_DIR/id_ref_outputs.json" << 'PYEOF'
import json, os, sys, urllib.request
port, out_path = int(sys.argv[1]), sys.argv[2]
prompts = [
    "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
    "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
]
prompts = [p for p in prompts]
outs = []
if os.environ.get("ID_WARMUP", "0") == "1":
    warm = [{"role": "user", "content": "Write a one-line haiku about PCIe latency."}]
    payload = json.dumps({
        "model": "inkling2", "messages": warm,
        "temperature": 0.0, "top_k": 1, "seed": 7, "max_tokens": 16, "stream": False,
        "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()
    print("[identity] warm-up request done (first-inference effect excluded)")
for p in prompts:
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": p}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    outs.append(((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).strip())
assert all(len(x) > 20 for x in outs), f"Empty ref outputs: {[len(x) for x in outs]}"
with open(out_path, "w") as f: json.dump(outs, f, indent=2)
print(f"Captured {len(outs)} non-empty ref greedy outputs (lens={[len(x) for x in outs]})")
PYEOF
  stop_servers

  HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
  INKLING2_FAR_DECODE_MAX_Q=8 INKLING2_DFLASH_SWA_TAIL_ONLY=1 INKLING2_DFLASH2_ADAPTIVE=1 \
  INKLING2_DFLASH2_CTX_AWARE=1 INKLING2_DFLASH2_RLS=1 INKLING2_NGRAM_ISOLATE=1 INKLING2_NGRAM_COMPETE=1 \
  INKLING2_SERVER_CKPT_EQUAL=1 INKLING2_SERVER_CKPT_PINNED=1 \
  GGML_CUDA_INK2_MMA_FAR_MIN_Q=4 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
  GGML_CUDA_INK2_MOE_LDS1_Q8=1 GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
  "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0 \
    --spec-type ngram-mod,draft-dflash2 --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
    --spec-draft-sampling probabilistic --spec-draft-n-max 7 --spec-draft-n-ubatch 64 \
    -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$ART_DIR/id_cand_server.log" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$ART_DIR/id_cand_server.log" "id_cand"
  python3 - "$PORT" "$ART_DIR/id_ref_outputs.json" "$ART_DIR/gate_p65_identity.json" << 'PYEOF'
import json, sys, urllib.request
port, ref_path, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ref_outs = json.load(open(ref_path))
prompts = [
    "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
    "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
]
mismatches, results = [], []
for idx, (p, ref_out) in enumerate(zip(prompts, ref_outs)):
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": p}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    cand_out = ((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).strip()
    assert len(ref_out) > 20 and len(cand_out) > 20, f"Empty output on prompt {idx}"
    exact = (ref_out == cand_out)
    if not exact:
        first_diff = next((i for i, (a, b) in enumerate(zip(ref_out, cand_out)) if a != b), min(len(ref_out), len(cand_out)))
        mismatches.append({"prompt_idx": idx, "first_diff_char": first_diff,
                           "ref_snippet": ref_out[max(0, first_diff-20):first_diff+40],
                           "cand_snippet": cand_out[max(0, first_diff-20):first_diff+40]})
    results.append({"prompt_idx": idx, "exact_match": exact, "len_ref": len(ref_out), "len_cand": len(cand_out)})
report = {"gate": "greedy_identity_single_gpu", "passed": len(mismatches) == 0, "results": results, "mismatches": mismatches}
with open(out_path, "w") as f: json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
sys.exit(0 if report["passed"] else 1)
PYEOF
  stop_servers
}

run_ttft_split() {
  # Phase 6.5 checkpoint rollback split: PINNED and EQUAL must each be isolated
  run_ttft_case "64k_single_p1e0" 1 ""        65536  1 0
  run_ttft_case "64k_single_p0e1" 1 ""        65536  0 1
  run_ttft_case "128k_dual_p1e0"  0 "0-21,23" 131072 1 0
  run_ttft_case "128k_dual_p0e1"  0 "0-21,23" 131072 0 1
}

run_ttft_on() {
  run_ttft_case "64k_single_on"  1 ""        65536  1 1
  run_ttft_case "128k_dual_on"   0 "0-21,23" 131072 1 1
}

identity_capture() {
  # $1=server pid port tag env... ; writes $ART_DIR/id_ref_outputs.json when tag=ref
  local tag="$1"; local out="${ART_DIR}/id_${tag}_outputs.json"
  python3 - "$PORT" "$out" << 'PYEOF'
import json, os, sys, urllib.request
port, out_path = int(sys.argv[1]), sys.argv[2]
prompts = [
    "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
    "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
]
prompts = [p for p in prompts]
outs = []
if os.environ.get("ID_WARMUP", "0") == "1":
    warm = [{"role": "user", "content": "Write a one-line haiku about PCIe latency."}]
    payload = json.dumps({
        "model": "inkling2", "messages": warm,
        "temperature": 0.0, "top_k": 1, "seed": 7, "max_tokens": 16, "stream": False,
        "cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()
    print("[identity] warm-up request done (first-inference effect excluded)")
for p in prompts:
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": p}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    outs.append(((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).strip())
assert all(len(x) > 20 for x in outs), f"Empty outputs: {[len(x) for x in outs]}"
with open(out_path, "w") as f: json.dump(outs, f, indent=2)
print(f"[{sys.argv[2]}] captured {len(outs)} non-empty outputs (lens={[len(x) for x in outs]})")
PYEOF
}

identity_compare() {
  local tag="$1"
  python3 - "$ART_DIR/id_ref_outputs.json" "$ART_DIR/id_${tag}_outputs.json" "$ART_DIR/gate_p65_identity_${tag}.json" "$tag" << 'PYEOF'
import json, sys
ref_path, cand_path, out_path, tag = sys.argv[1:5]
ref_outs = json.load(open(ref_path)); cand_outs = json.load(open(cand_path))
mismatches, results = [], []
for idx, (ref_out, cand_out) in enumerate(zip(ref_outs, cand_outs)):
    exact = (ref_out == cand_out)
    if not exact:
        first_diff = next((i for i, (a, b) in enumerate(zip(ref_out, cand_out)) if a != b), min(len(ref_out), len(cand_out)))
        mismatches.append({"prompt_idx": idx, "first_diff_char": first_diff,
                           "ref_snippet": ref_out[max(0, first_diff-20):first_diff+40],
                           "cand_snippet": cand_out[max(0, first_diff-20):first_diff+40]})
    # also compare the first 64 chars (near-tie divergence headroom used by prior Opt-1A audit)
    results.append({"prompt_idx": idx, "exact_match": exact, "first64_match": ref_out[:64] == cand_out[:64],
                    "len_ref": len(ref_out), "len_cand": len(cand_out)})
report = {"gate": "greedy_identity_single_gpu", "tag": tag, "passed": len(mismatches) == 0,
          "results": results, "mismatches": mismatches}
with open(out_path, "w") as f: json.dump(report, f, indent=2)
print(f"[{tag}] passed={report['passed']} exact={[r['exact_match'] for r in results]} first64={[r['first64_match'] for r in results]}")
for m in mismatches:
    print(f"  prompt{m['prompt_idx']} first_diff_char={m['first_diff_char']}")
    print(f"    ref : {m['ref_snippet']!r}")
    print(f"    cand: {m['cand_snippet']!r}")
PYEOF
}

_identity_start_cand() {
  local tag="$1"; shift
  local candlog="${ART_DIR}/id_${tag}_server.log"
  local sampling="${ID_DRAFT_SAMPLING:-probabilistic}"
  env "$@" \
    HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
    INKLING2_FAR_DECODE_MAX_Q=8 \
    GGML_CUDA_INK2_MMA_FAR_MIN_Q="${GGML_CUDA_INK2_MMA_FAR_MIN_Q:-4}" \
    GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 \
    GGML_CUDA_INK2_MOE_LDS1_Q8=1 GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
    "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -md "$MODEL_DFLASH2" -ngld 99 -devd ROCm0 \
      --spec-type "${ID_SPEC_TYPE:-ngram-mod,draft-dflash2}" \
      --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 7 \
      --spec-draft-sampling "$sampling" --spec-draft-n-max "${ID_DRAFT_NMAX:-7}" --spec-draft-n-ubatch 64 \
      -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
      --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$candlog" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$candlog" "id_${tag}"
  identity_capture "$tag"
  stop_servers
}

_identity_start_ref() {
  local tag="${1:-id_ref}"
  local logf="${ART_DIR}/${tag}_server.log"
  HIP_VISIBLE_DEVICES=1 INKLING2_GLOBAL_KV_Q8=k8v4 INKLING2_IMPLICIT_CAUSAL_MASK=1 \
  INKLING2_FAR_DECODE_MAX_Q=8 GGML_CUDA_INK2_MMA_FAR_MIN_Q=4 \
  GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4 GGML_CUDA_INK2_MOE_LDS1_Q8=1 \
  GGML_CUDA_INK2_MOE_MMVQ_SITU=1 GGML_CUDA_INK2_MOE_SITU_RPB=2 \
  "$OPT_DUAL/llama-server" -m "$MODEL_FP4Q8" -ngl 99 -fa 1 -c 32768 -b 2048 -ub 1024 -np 1 --ctx-checkpoints 2 \
    --jinja --temp 0.0 --top-k 1 --host 127.0.0.1 --port "$PORT" > "$logf" 2>&1 &
  LPID=$!
  wait_health_port "$LPID" "$PORT" "$logf" "$tag"
}

_run_identity_ref() {
  if [[ -s "${ART_DIR}/id_ref_outputs.json" ]]; then
    echo "[identity] reusing existing ref outputs: ${ART_DIR}/id_ref_outputs.json"
    return 0
  fi
  stop_servers
  _identity_start_ref "id_ref"
  identity_capture "ref"
  stop_servers
}

run_ref_repeat() {
  local n="${ID_REPEATS:-2}"
  local i
  for i in $(seq 1 "$n"); do
    stop_servers
    echo "=== [ref_repeat ${i}/${n}] drafter=none, temp=0 seed=42 ==="
    _identity_start_ref "id_ref_rep${i}"
    identity_capture "ref_rep${i}"
    stop_servers
  done
  _repeat_summary "ref_rep" "$n" "${ART_DIR}/ref_repeat_summary.json"
}

_repeat_summary() {
  local prefix="$1" n="$2" out_json="$3"
  python3 - "$ART_DIR" "$n" "$prefix" "$out_json" << 'PYEOF'
import json, sys, itertools
art, n, prefix, out_json = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
outs = {i: json.load(open(f"{art}/id_{prefix}{i}_outputs.json")) for i in range(1, n+1)}
print(f"[{prefix}] {n} independent server runs")
same = True
for a, b in itertools.combinations(range(1, n+1), 2):
    for p in range(len(outs[a])):
        eq = outs[a][p] == outs[b][p]
        same &= eq
        print(f"  run{a} vs run{b} prompt{p}: exact={eq} lens={len(outs[a][p])}/{len(outs[b][p])}")
        if not eq:
            d = next((i for i, (x, y) in enumerate(zip(outs[a][p], outs[b][p])) if x != y), min(len(outs[a][p]), len(outs[b][p])))
            print(f"    first_diff_char={d}: {outs[a][p][max(0,d-25):d+35]!r} vs {outs[b][p][max(0,d-25):d+35]!r}")
print(f"[{prefix}] deterministic={same}")
json.dump({"runs": n, "deterministic": same}, open(out_json, "w"), indent=2)
PYEOF
}

run_cand_repeat() {
  local n="${ID_REPEATS:-2}"
  local base="${ID_TAG:-cand}"
  local i
  for i in $(seq 1 "$n"); do
    stop_servers
    echo "=== [cand_repeat ${i}/${n}] tag=${base} sampling=${ID_DRAFT_SAMPLING:-probabilistic} ==="
    _identity_start_cand "${base}_rep${i}"
    stop_servers
  done
  _repeat_summary "${base}_rep" "$n" "${ART_DIR}/${base}_repeat_summary.json"
}

# P65/P66=0 -> 1 ladder for bisecting greedy divergence.
_identity_ladder() {
  local -a CASES=(
    "p6566_0:0:0:0:0:0:0:0"
    "ngram_compete:1:0:0:0:0:0:1"
    "rls:1:1:0:0:0:0:1"
    "ckpt_equal:1:1:1:0:0:0:1"
    "ckpt_pinned:1:1:1:1:0:0:1"
    "fwht_dpp:1:1:1:1:1:0:1"
    "p6566_1:1:1:1:1:1:1:1"
  )
  local spec
  for spec in "${CASES[@]}"; do
    IFS=':' read -r tag ngram rls eq pin fwht fv2 swa <<< "$spec"
    echo ""
    echo "=== [identity ${tag}] NGRAM_COMPETE=${ngram} RLS=${rls} CKPT_EQUAL=${eq} CKPT_PINNED=${pin} FWHT_DPP=${fwht} FUSE_V2=${fv2} ==="
    _identity_start_cand "$tag" \
      INKLING2_NGRAM_COMPETE="$ngram" \
      INKLING2_DFLASH2_RLS="$rls" \
      INKLING2_SERVER_CKPT_EQUAL="$eq" \
      INKLING2_SERVER_CKPT_PINNED="$pin" \
      GGML_CUDA_INK2_FWHT_DPP="$fwht" \
      GGML_CUDA_INK2_FUSE_V2="$fv2" \
      INKLING2_NGRAM_ISOLATE=1 INKLING2_DFLASH_SWA_TAIL_ONLY=1 \
      INKLING2_DFLASH2_ADAPTIVE=1 INKLING2_DFLASH2_CTX_AWARE=1
    identity_compare "$tag"
  done
}

run_identity() {
  _run_identity_ref
  _identity_ladder
}

run_identity_one() {
  # Single targeted config: switches come from the ambient environment, tag from ID_TAG
  local tag="${ID_TAG:-one}"
  _run_identity_ref
  stop_servers
  echo "=== [identity ${tag}] ambient toggles ==="
  _identity_start_cand "$tag"
  identity_compare "$tag"
}

case "$MODE" in
  gate) run_gate ;;
  isa_id) run_isa_and_identity ;;
  identity) run_identity ;;
  identity_one) run_identity_one ;;
  ref_repeat) run_ref_repeat ;;
  cand_repeat) run_cand_repeat ;;
  ttft) run_ttft ;;
  ttft_split) run_ttft_split ;;
  ttft_on) run_ttft_on ;;
  e2e)  run_e2e ;;
  q8)   run_q8 ;;
  all)  run_gate; run_ttft; run_e2e; run_q8 ;;
  *)
    echo "Usage: $0 [gate|isa_id|identity|identity_one|ttft|ttft_split|e2e|q8|all]" >&2
    exit 1
    ;;
esac
