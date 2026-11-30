#!/usr/bin/env python3
"""Within-process vs cross-process greedy determinism probe.

Sends the same prompt N times to one llama-server with cache_prompt=false.
Identical outputs within a process but differing across processes point at
allocation/kernel-dispatch differences (address alignment) rather than RNG.
"""
import json, sys, urllib.request

port, out_path = int(sys.argv[1]), sys.argv[2]
warmup = len(sys.argv) > 3 and sys.argv[3] == "warmup"
prompt = ("Explain the memory hierarchy of AMD RDNA3 (gfx1100) vs GCN5 (gfx906) "
          "in 5 concise bullet points.")
warm_prompt = "Write a haiku about PCIe latency."

def ask(text=None):
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": text or prompt}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": 256,
        "cache_prompt": False, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    return ((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).strip()

if warmup:
    w = ask(warm_prompt)
    print(f"[probe] warmup len={len(w)}")
outs = [ask() for _ in range(3)]
print(f"[probe] lens={[len(x) for x in outs]} identical_within_process={outs[0] == outs[1] == outs[2]}")
for i in (1, 2):
    if outs[0] != outs[i]:
        d = next((j for j, (a, b) in enumerate(zip(outs[0], outs[i])) if a != b), min(len(outs[0]), len(outs[i])))
        print(f"  run0 vs run{i}: first_diff={d} {outs[0][max(0,d-20):d+30]!r} | {outs[i][max(0,d-20):d+30]!r}")
json.dump(outs, open(out_path, "w"), indent=2)
