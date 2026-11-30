#!/usr/bin/env python3
"""inferbit automated quality & determinism regression gate.

Inspired by jesdga95/basalt's tools/ppl_gate.py and docs/precision/quality.md,
tailored to inferbit's custom llama.cpp (gfx906 + gfx1100) binaries and red lines:
  1. Decode-path 16K KLD gate (`llama-perplexity -b 8 -ub 8 --kl-divergence`):
     enforces Mean KLD < 0.008 and Same-Top1 >= 97.0% vs Q8_0 + F16-KV gold base.
  2. Speculative & cross-topology greedy identity gate (`temp=0, seed=42`):
     compares token-by-token outputs between baseline (`DRAFTER=none`) and
     speculative (`dflash2_ngram`), or single-GPU vs heterogeneous dual-GPU.
  3. Structured JSON report + `diff A.json B.json` regression comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PERPLEXITY_BIN = os.environ.get(
    "LLAMA_PERPLEXITY_BIN",
    str(REPO_ROOT / "src" / "llama.cpp-inkling2-amd" / "build-hip-dual" / "bin" / "llama-perplexity"),
)

PM = r"(?:±|\+/-)"
NUM = r"(?:[+-]?(?:inf(?:inity)?|nan|[0-9]+(?:\.[0-9]*)?(?:e[+-]?[0-9]+)?|\.[0-9]+(?:e[+-]?[0-9]+)?))"
KLD_RE = re.compile(rf"Mean\s+KLD\s*:\s*({NUM})(?:\s*{PM}\s*({NUM}))?", re.IGNORECASE)
MAX_KLD_RE = re.compile(rf"Maximum\s+KLD\s*:\s*({NUM})", re.IGNORECASE)
TOP1_RE = re.compile(rf"Same\s+top\s+p\s*:\s*({NUM})(?:\s*{PM}\s*({NUM}))?\s*%", re.IGNORECASE)
PPL_Q_RE = re.compile(rf"Mean\s+PPL\(Q\)\s*:\s*({NUM})(?:\s*{PM}\s*({NUM}))?", re.IGNORECASE)
PPL_BASE_RE = re.compile(rf"Mean\s+PPL\(base\)\s*:\s*({NUM})(?:\s*{PM}\s*({NUM}))?", re.IGNORECASE)
PPL_FINAL_RE = re.compile(rf"Final\s+estimate:\s*PPL\s*=\s*({NUM})(?:\s*{PM}\s*({NUM}))?", re.IGNORECASE)


def parse_perplexity_kld(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if m := KLD_RE.search(output):
        metrics["mean_kld"] = float(m.group(1))
        if m.group(2):
            metrics["mean_kld_se"] = float(m.group(2))
    if m := MAX_KLD_RE.search(output):
        metrics["max_kld"] = float(m.group(1))
    if m := TOP1_RE.search(output):
        metrics["same_top1_pct"] = float(m.group(1))
        if m.group(2):
            metrics["same_top1_se"] = float(m.group(2))
    if m := PPL_Q_RE.search(output):
        metrics["ppl"] = float(m.group(1))
        if m.group(2):
            metrics["ppl_se"] = float(m.group(2))
    elif m := PPL_FINAL_RE.search(output):
        metrics["ppl"] = float(m.group(1))
        if m.group(2):
            metrics["ppl_se"] = float(m.group(2))
    if m := PPL_BASE_RE.search(output):
        metrics["ppl_base"] = float(m.group(1))
    return metrics


def validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL (expected http/https): {url!r}")
    return url.rstrip("/")


def cmd_kld(args: argparse.Namespace) -> int:
    cmd = [
        args.bin,
        "-m", args.model,
        "-f", args.corpus,
        "-c", str(args.ctx),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--chunks", str(args.chunks),
        "-ngl", "99",
        "-fa", "1",
        "--kl-divergence",
        "--kl-divergence-base", args.kld_base,
    ]
    if args.ctk:
        cmd.extend(["-ctk", args.ctk])
    if args.ctv:
        cmd.extend(["-ctv", args.ctv])

    env = os.environ.copy()
    if args.kv_mode:
        env["INKLING2_GLOBAL_KV_Q8"] = args.kv_mode
    if args.fast_dev:
        env["INKLING2_FAST_DEV_LAYERS"] = args.fast_dev
    if args.hip_visible_devices:
        env["HIP_VISIBLE_DEVICES"] = args.hip_visible_devices
    for item in args.extra_env:
        if "=" not in item:
            print(f"[kld-gate] ERROR: invalid --extra-env '{item}', expected KEY=VAL", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        env[k] = v

    print(f"[kld-gate] running: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        print(combined, file=sys.stderr)
        return proc.returncode

    metrics = parse_perplexity_kld(combined)
    if "mean_kld" not in metrics or "same_top1_pct" not in metrics:
        print("[kld-gate] ERROR: failed to parse Mean KLD or Same top p from output", file=sys.stderr)
        print(combined[-2000:], file=sys.stderr)
        return 2

    passed = (
        math.isfinite(metrics["mean_kld"])
        and metrics["mean_kld"] < args.max_mean_kld
        and math.isfinite(metrics["same_top1_pct"])
        and metrics["same_top1_pct"] >= args.min_top1
    )
    if args.max_peak_kld is not None:
        if "max_kld" not in metrics or not math.isfinite(metrics["max_kld"]) or metrics["max_kld"] > args.max_peak_kld:
            passed = False
    report = {
        "gate": "kld",
        "model": args.model,
        "kv_mode": args.kv_mode,
        "ctk": args.ctk or "f16",
        "ctv": args.ctv or "f16",
        "extra_env": list(args.extra_env or []),
        "ctx": args.ctx,
        "batch": args.batch,
        "ubatch": args.ubatch,
        "gold_batch": args.gold_batch,
        "gold_ubatch": args.gold_ubatch,
        "chunks": args.chunks,
        "thresholds": {
            "max_mean_kld": args.max_mean_kld,
            "max_peak_kld": args.max_peak_kld,
            "min_top1_pct": args.min_top1,
        },
        "metrics": metrics,
        "passed": passed,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if passed else 1


def query_greedy(
    url: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    api_key: str | None,
    model_name: str = "inkling2",
    reasoning_effort: str = "low",
) -> str:
    base_url = validate_http_url(url)
    body: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    combined = (f"<think>{reasoning}</think>\n{content}" if reasoning else content)
    if not combined.strip():
        raise RuntimeError(f"Empty greedy completion returned by {base_url}")
    return combined


def find_first_diff(ref_out: str, cand_out: str) -> int:
    if ref_out == cand_out:
        return -1
    for pos, (a, b) in enumerate(zip(ref_out, cand_out)):
        if a != b:
            return pos
    return min(len(ref_out), len(cand_out))


def cmd_identity(args: argparse.Namespace) -> int:
    validate_http_url(args.ref_url)
    validate_http_url(args.cand_url)
    prompts = [
        "Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) in 5 concise bullet points.",
        "Write a C++20 lock-free ring buffer template with acquire/release atomics and no heap allocations.",
    ]
    if args.prompt_file:
        prompts = [Path(args.prompt_file).read_text(encoding="utf-8")]

    api_key = args.api_key or os.environ.get("LLAMA_API_KEY")
    mismatches = []
    results = []
    for idx, prompt in enumerate(prompts):
        ref_out = query_greedy(
            args.ref_url, prompt, args.max_tokens, args.seed, api_key,
            model_name=args.model, reasoning_effort=args.reasoning_effort,
        )
        cand_out = query_greedy(
            args.cand_url, prompt, args.max_tokens, args.seed, api_key,
            model_name=args.model, reasoning_effort=args.reasoning_effort,
        )
        first_diff = find_first_diff(ref_out, cand_out)
        exact = first_diff < 0
        if not exact:
            mismatches.append({
                "prompt_idx": idx,
                "first_diff_char": first_diff,
                "ref_snippet": ref_out[max(0, first_diff - 20):first_diff + 40],
                "cand_snippet": cand_out[max(0, first_diff - 20):first_diff + 40],
            })
        results.append({"prompt_idx": idx, "exact_match": exact, "len_ref": len(ref_out), "len_cand": len(cand_out)})

    report = {
        "gate": "greedy_identity",
        "ref_url": args.ref_url,
        "cand_url": args.cand_url,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "results": results,
        "mismatches": mismatches,
        "passed": len(mismatches) == 0,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


def cmd_diff(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.report_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.report_b).read_text(encoding="utf-8"))
    ma, mb = a.get("metrics", {}), b.get("metrics", {})
    delta: dict[str, Any] = {}
    warnings: list[str] = []
    for k in sorted(set(ma) | set(mb)):
        if k in ma and k in mb:
            delta[k] = {"a": ma[k], "b": mb[k], "diff": round(mb[k] - ma[k], 6)}
        else:
            missing_in = "report_b" if k in ma else "report_a"
            warnings.append(f"Metric '{k}' missing in {missing_in}")
    passed_a = a.get("passed")
    passed_b = b.get("passed")
    status_regressed = (passed_a is True and passed_b is False)
    if status_regressed:
        warnings.append("Gate status regressed: passed True -> False")
    summary = {
        "report_a": args.report_a,
        "report_b": args.report_b,
        "passed_a": passed_a,
        "passed_b": passed_b,
        "status_regressed": status_regressed,
        "warnings": warnings,
        "delta": delta,
    }
    print(json.dumps(summary, indent=2))
    if warnings:
        for w in warnings:
            print(f"[diff] WARNING: {w}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="inferbit automated KLD & greedy identity regression gate")
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("kld", help="Run decode-path 16K KLD gate via llama-perplexity")
    pk.add_argument("--bin", default=DEFAULT_PERPLEXITY_BIN)
    pk.add_argument("--model", required=True)
    pk.add_argument("--corpus", required=True)
    pk.add_argument("--kld-base", required=True)
    pk.add_argument("--kv-mode", default="k8v4")
    pk.add_argument("--ctk", default="")
    pk.add_argument("--ctv", default="")
    pk.add_argument("--fast-dev", default="")
    pk.add_argument("--hip-visible-devices", default="")
    pk.add_argument("--extra-env", action="append", default=[], help="Extra KEY=VAL environment variable")
    pk.add_argument("--ctx", type=int, default=16384)
    pk.add_argument("--batch", type=int, default=8)
    pk.add_argument("--ubatch", type=int, default=8)
    pk.add_argument("--gold-batch", type=int, default=None, help="Batch size used to generate --kld-base gold logits (e.g. 8 for symmetric decode, 2048 for prefill)")
    pk.add_argument("--gold-ubatch", type=int, default=None, help="Ubatch size used to generate --kld-base gold logits")
    pk.add_argument("--chunks", type=int, default=1)
    pk.add_argument("--max-mean-kld", type=float, default=0.008)
    pk.add_argument("--max-peak-kld", type=float, default=None, help="Optional upper bound on Maximum KLD")
    pk.add_argument("--min-top1", type=float, default=97.0)
    pk.add_argument("--out", default="")
    pk.set_defaults(func=cmd_kld)

    pi = sub.add_parser("identity", help="Compare greedy (temp=0) outputs across two llama-server endpoints")
    pi.add_argument("--ref-url", required=True, help="Reference server URL (e.g. http://127.0.0.1:8080)")
    pi.add_argument("--cand-url", required=True, help="Candidate server URL (e.g. http://127.0.0.1:8081)")
    pi.add_argument("--prompt-file", default="")
    pi.add_argument("--model", default="inkling2", help="Model name sent in chat completion payload")
    pi.add_argument("--reasoning-effort", default="low", help="chat_template_kwargs.reasoning_effort (empty to omit)")
    pi.add_argument("--max-tokens", type=int, default=256)
    pi.add_argument("--seed", type=int, default=42)
    pi.add_argument("--api-key", default=None)
    pi.add_argument("--out", default="")
    pi.set_defaults(func=cmd_identity)

    pd = sub.add_parser("diff", help="Diff two KLD JSON reports")
    pd.add_argument("report_a")
    pd.add_argument("report_b")
    pd.set_defaults(func=cmd_diff)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
