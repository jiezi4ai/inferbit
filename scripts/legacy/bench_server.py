import urllib.request, json, time, sys

url = "http://127.0.0.1:8080/v1/chat/completions"

def run_test(name, repeat_blocks):
    base_text = "The Mixture of Experts (MoE) architecture scales transformer model capacity without a proportional increase in computational cost by routing each token to a sparse subset of expert feed-forward networks. "
    prompt_body = (base_text * repeat_blocks)
    payload = {
        "model": "Inkling-2-Mini",
        "messages": [{"role": "user", "content": prompt_body + "\nBased on the text above, summarize the core advantage of MoE in 2 sentences."}],
        "max_tokens": 128,
        "temperature": 1.0,
        "top_p": 1.0,
        "cache_prompt": False
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    t = res.get("timings", {})
    with open("/sys/class/drm/card2/device/mem_info_vram_used") as f:
        vram_mib = int(f.read().strip()) / (1024*1024)
    p_n = t.get("prompt_n", 0)
    pp_s = t.get("prompt_per_second", 0.0)
    p_ms = t.get("prompt_ms", 0.0)
    g_n = t.get("predicted_n", 0)
    tg_s = t.get("predicted_per_second", 0.0)
    print(f"[{name}] prompt_tokens={p_n}, pp={pp_s:.2f} tok/s, TTFT={p_ms:.1f} ms, gen_tokens={g_n}, tg={tg_s:.2f} tok/s, VRAM={vram_mib:.1f} MiB ({vram_mib/1024:.2f} GiB)")
    sys.stdout.flush()

run_test("2k_ctx", 64)
run_test("16k_ctx", 512)
run_test("30k_ctx", 810)
