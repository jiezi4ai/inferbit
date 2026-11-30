#!/usr/bin/env python3
"""Slot save/restore rewind probe: repeats (prompt -> save -> restore -> prompt)
inside one server process and reports the first differing character, so a
prefix-level mismatch (char 0) is distinguishable from a near-tie tail split.
"""
import glob, json, os, sys, urllib.request

port, src, out_path, iters = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])

parts = []
for p in sorted(glob.glob(os.path.join(src, "src", "*.cpp")))[:6]:
    parts.append(open(p, errors="ignore").read())
base = "\n".join(parts)[:48000]

def stream(prompt, max_tokens=32):
    payload = json.dumps({
        "model": "inkling2", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "top_k": 1, "seed": 42, "max_tokens": max_tokens,
        "cache_prompt": True, "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    m = d["choices"][0]["message"]
    t = d.get("timings", {})
    return {
        "text": ((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).strip(),
        "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
    }

def slot(action):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/slots/0?action={action}",
        data=json.dumps({"filename": "probe_slot0.bin"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())

prompt = base + "\n\nQuestion 0: list 3 function names from the snippet above."
first = stream(prompt)
report = {"iters": iters, "first": {"len": len(first["text"]), "prompt_n": first["prompt_n"], "prefix": first["text"][:80]}, "runs": []}
prev = first["text"]
for i in range(1, iters + 1):
    slot("save")
    slot("restore")
    cur = stream(prompt)
    same = cur["text"] == prev
    d = -1 if same else next((j for j, (a, b) in enumerate(zip(prev, cur["text"])) if a != b),
                             min(len(prev), len(cur["text"])))
    report["runs"].append({
        "iter": i, "exact": same, "first_diff_char": d,
        "len_prev": len(prev), "len_cur": len(cur["text"]),
        "prompt_n": cur["prompt_n"], "cache_n": cur["cache_n"],
        "prev_head": prev[:120], "cur_head": cur["text"][:120],
    })
    print(f"[rewind {i}] exact={same} first_diff={d} lens={len(prev)}/{len(cur['text'])} "
          f"prompt_n={cur['prompt_n']} cache_n={cur['cache_n']}")
    if not same:
        print(f"  prev: {prev[max(0,d-30):d+50]!r}")
        print(f"  cur : {cur['text'][max(0,d-30):d+50]!r}")
    prev = cur["text"]

json.dump(report, open(out_path, "w"), indent=2)
