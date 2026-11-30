#!/usr/bin/env python3
"""Concurrent multi-stream throughput benchmark for llama-server (-np 4 -kvu)."""

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.request


PROMPTS = [
    "Explain the architecture of GPU HBM2 memory subsystems, bank conflicts, and cache coalescing in detail.",
    "Write a comprehensive guide to distributed consensus algorithms comparing Raft, Paxos, and Zab.",
    "Describe how modern compilers perform register allocation, instruction scheduling, and loop vectorization.",
    "Analyze the physics and engineering trade-offs in liquid-cooled data center thermal management systems.",
]


def build_prompt(base: str, target_chars: int) -> str:
    if len(base) >= target_chars:
        return base
    filler = (
        " In high-performance computing systems, memory bandwidth utilization and compute occupancy "
        "interact across warp scheduling, shared memory bank layouts, and L2 cache residency."
    )
    parts = [base]
    cur = len(base)
    while cur < target_chars:
        parts.append(filler)
        cur += len(filler)
    parts.append("\nNow provide a detailed, structured technical answer to the opening request:\n")
    return "".join(parts)


class VramMonitor:
    def __init__(self, card: str):
        self.path = f"/sys/class/drm/{card}/device/mem_info_vram_used"
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    val = int(f.read().strip())
                    if val > self.peak_bytes:
                        self.peak_bytes = val
            except OSError:
                pass
            time.sleep(0.1)

    def start(self):
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        return self.peak_bytes / (1024.0 * 1024.0)


def send_completion(url: str, prompt: str, n_predict: int, seed: int) -> dict:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": seed,
        "cache_prompt": False,
        "ignore_eos": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    timings = body.get("timings", {})
    content = body.get("content", "")
    return {
        "wall_s": round(wall_s, 3),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_ms": round(timings.get("predicted_ms", 0.0), 2),
        "predicted_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "sample_head": content[:80].replace("\n", " "),
    }


def run_wave(url: str, concurrency: int, prompt_chars: int, n_predict: int) -> dict:
    prompts = [
        build_prompt(PROMPTS[i % len(PROMPTS)], prompt_chars)
        for i in range(concurrency)
    ]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(send_completion, url, prompts[i], n_predict, 100 + i)
            for i in range(concurrency)
        ]
        results = [f.result() for f in futs]
    wall_total_s = time.monotonic() - t0

    total_pred = sum(r["predicted_n"] for r in results)
    total_prompt = sum(r["prompt_n"] for r in results)
    avg_stream_tg = sum(r["predicted_tps"] for r in results) / len(results)
    sum_stream_tg = sum(r["predicted_tps"] for r in results)
    max_pred_s = max(r["predicted_ms"] for r in results) / 1000.0
    agg_gen_tps = total_pred / max_pred_s if max_pred_s > 0 else 0.0
    e2e_pred_tps = total_pred / wall_total_s if wall_total_s > 0 else 0.0

    return {
        "concurrency": concurrency,
        "prompt_chars": prompt_chars,
        "n_predict": n_predict,
        "wall_total_s": round(wall_total_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_predicted_tokens": total_pred,
        "avg_stream_tg_tps": round(avg_stream_tg, 2),
        "sum_stream_tg_tps": round(sum_stream_tg, 2),
        "agg_gen_wall_tps": round(agg_gen_tps, 2),
        "e2e_pred_tps": round(e2e_pred_tps, 2),
        "streams": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--card", type=str, default="card0")
    parser.add_argument("--out", type=str, default="/tmp/phase2_test2_3_np4.json")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}/completion"
    mon = VramMonitor(args.card)
    mon.start()

    # Warmup single short request
    _ = send_completion(url, "Hello.", 16, 42)

    scenarios = [
        ("short_np1", 1, 200, 256),
        ("short_np2", 2, 200, 256),
        ("short_np4", 4, 200, 256),
        ("ctx4k_np4", 4, 16000, 256),
    ]
    report = {"scenarios": {}}
    for name, conc, pchars, npred in scenarios:
        res = run_wave(url, conc, pchars, npred)
        report["scenarios"][name] = res
        print(
            f"[{name}] conc={conc} prompt_tok={res['total_prompt_tokens']} "
            f"pred_tok={res['total_predicted_tokens']} avg_stream_tg={res['avg_stream_tg_tps']} tok/s "
            f"agg_gen_tps={res['agg_gen_wall_tps']} tok/s sum_tg={res['sum_stream_tg_tps']} tok/s "
            f"wall={res['wall_total_s']}s",
            flush=True,
        )

    report["vram_max_mib"] = round(mon.stop(), 1)
    print(f"VRAM_PEAK_MIB={report['vram_max_mib']}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
