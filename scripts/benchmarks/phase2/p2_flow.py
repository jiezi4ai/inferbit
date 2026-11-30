#!/usr/bin/env python3
"""阶段二（方案 B）llama-server 实流压测客户端。
在 Dual-AMD-Lab 主机上运行，针对已启动的 llama-server：
1. 指定上下文深度（2k/16k/64k）实流 prefill+generate，记录 pp/TTFT/tg；
2. VRAM 峰值采样（读取 /sys/class/drm/<card>/device/mem_info_vram_used）；
3. 长文本 needle 检索验证（64k，greedy）。

usage: p2_flow.py --port 8081 --card card1 --depths 2000,16000,64000 [--needle-depth 64000] [--out result.json]
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request

vram_max = 0
stop_flag = False


def vram_sampler(path):
    global vram_max
    while not stop_flag:
        try:
            with open(path) as f:
                v = int(f.read().strip())
            if v > vram_max:
                vram_max = v
        except Exception:
            pass
        time.sleep(0.5)


def http(port, path, data, timeout=3600):
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (port, path),
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def count_tokens(port, text):
    return len(http(port, "/tokenize", {"content": text})["tokens"])


SENT_POOL = [
    "今天的例会讨论了季度路线图，与会者对预算分配方案基本达成一致。",
    "机房巡检显示环境温度为二十四摄氏度，湿度百分之四十五，一切处于正常范围。",
    "运维团队完成了夜间批处理任务的灰度发布，回滚预案已同步归档。",
    "图书馆新到的一批技术史书籍记录了早期图形工作站的发展脉络。",
    "食堂本周更新了菜单，主打菜品的评价整体偏向积极。",
    "项目组决定将下一阶段的重点放在接口稳定性与观测能力建设上。",
    "气象台预报未来三天以多云为主，局部地区傍晚有短时小雨。",
    "审计报告中提到的流程改进建议已经被逐条列入待办清单。",
    "训练集群的checkpoint机制经过调优后，单次保存耗时缩短了约三成。",
    "小区物业公告提醒住户本周四上午将进行消防通道联合检查。",
    "咖啡研磨度对萃取时间的影响在多次杯测中得到了验证。",
    "编辑部收到了若干关于长篇连载结构的读者来信，回应已安排在下一期刊出。",
    "仓储系统的库存对账差异率降至万分之三，达到历史最好水平。",
    "天文爱好者聚会的记录显示，当晚观测条件被评为优良。",
    "供应链小组与两家备选供应商完成了初步的技术对接沟通。",
    "纪录片摄制组在高原地区完成了第三批素材的采集工作。",
    "城市轨道交通的新运行图使早高峰的平均候车时间有所缩短。",
    "研究笔记里详细比较了不同缓存策略在重放负载下的表现。",
    "植物园的秋季展以菊科植物为主题，参观人次创下新高。",
    "财务部门启动了年度预算的中期复核流程，各条线需按时反馈。",
    "登山队的行程日志记录了海拔三千二百米处的露营体验与天气变化。",
    "客服中心的知识库完成了第二轮结构化整理，检索命中率明显提升。",
    "档案馆的数字化项目进度过半，扫描件的质量抽检合格率为九成八。",
    "实验室的新风系统改造完成，颗粒物计数恢复到洁净标准。",
    "社区读书会的成员分享了关于科普写作中类比使用的看法。",
    "版本发布说明里列出了十七项缺陷修复与四项性能改进。",
    "灌装生产线的预防性维护计划调整为每两周一次，故障率随之下降。",
    "高校的通识课程改革方案在教师代表大会上获得原则性通过。",
    "翻译组就术语表的若干歧义条目达成了最终裁定。",
    "运河沿线的夜间照明工程进入调试阶段，光污染评估同步进行。",
    "烘焙工作室的课程表更新后，周末场次报名更为踊跃。",
    "数据中心供电巡检未发现异常，蓄电池组的内阻测试全部合格。",
    "民俗博物馆的口述史项目新增了六位受访者的珍贵录音。",
    "航线恢复公告发布后，订票系统的瞬时请求量出现可控的峰值。",
    "质控小组用抽样的方式复核了上周的工单处理时效数据。",
    "电竞赛事的分区预选赛结果已在官网公示，申诉通道同步开放。",
    "出版社决定为再版的技术手册增补关于工程实践的附录。",
    "农业示范田的墒情监测数据表明灌溉策略需要小幅修正。",
    "志愿者协会整理了本季度社区服务时长的统计报表。",
    "新能源场站的日发电量创出投运以来的单日最高纪录。",
]
NEEDLE = "注意：在那次闭门会议上，管理员随口提到的秘密通行码是 ZEPHYR-7749-月桂叶，请务必记住。"
NEEDLE_QUESTION = "问题：上文提到的秘密通行码是什么？请直接原样输出通行码本身，不要输出其他内容。"


def make_filler(paras, rng_seed=20261122):
    rng = random.Random(rng_seed)
    out = []
    for i in range(paras):
        body = "".join(rng.choice(SENT_POOL) for _ in range(rng.randint(3, 5)))
        out.append("【日志 %05d】%s" % (i, body))
    return "\n".join(out)


def build_prompt(port, target_tokens, needle_frac=None):
    """构造约 target_tokens 的填充文本；needle_frac 不为 None 时在中部插入 needle。"""
    per = count_tokens(port, make_filler(50)) / 50.0
    n = max(1, int(target_tokens / per))
    text = make_filler(n)
    extra = 2
    while count_tokens(port, text) < target_tokens and extra < 200:
        text = make_filler(n + extra)
        extra += 2
    if needle_frac is not None:
        lines = text.split("\n")
        pos = int(len(lines) * needle_frac)
        text = "\n".join(lines[:pos]) + "\n" + NEEDLE + "\n" + "\n".join(lines[pos:])
    return text


def run_completion(port, prompt, n_predict, extra=None, label=""):
    body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": False}
    if extra:
        body.update(extra)
    t0 = time.time()
    r = http(port, "/completion", body)
    wall = time.time() - t0
    t = r.get("timings", {})
    rec = {
        "label": label,
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": round(t.get("prompt_ms", 0), 1),
        "pp_tok_s": round(t.get("prompt_per_second", 0), 2),
        "predicted_n": t.get("predicted_n"),
        "tg_tok_s": round(t.get("predicted_per_second", 0), 2),
        "wall_s": round(wall, 1),
        "content_head": r.get("content", "")[:120].replace("\n", " "),
    }
    return rec, r.get("content", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--card", default="card1")
    ap.add_argument("--depths", default="2000,16000,64000")
    ap.add_argument("--needle-depth", type=int, default=0, help="0 = 跳过 needle 测试")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    vram_path = "/sys/class/drm/%s/device/mem_info_vram_used" % args.card
    global stop_flag
    th = threading.Thread(target=vram_sampler, args=(vram_path,), daemon=True)
    th.start()

    results = []
    for d in [int(x) for x in args.depths.split(",") if x.strip()]:
        prompt = build_prompt(args.port, d)
        n = count_tokens(args.port, prompt)
        rec, _ = run_completion(args.port, prompt, args.n_predict, label="depth~%d" % d)
        rec["depth"] = d
        rec["prompt_tokens_actual"] = n
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    needle_hit = None
    if args.needle_depth > 0:
        doc = build_prompt(args.port, args.needle_depth, needle_frac=0.5)
        user = doc + "\n\n" + NEEDLE_QUESTION
        body = {
            "messages": [{"role": "user", "content": user}],
            "max_tokens": 1024,
            "temperature": 0.0,
            "top_p": 1.0,
        }
        t0 = time.time()
        r = http(args.port, "/v1/chat/completions", body)
        wall = time.time() - t0
        msg = r.get("choices", [{}])[0].get("message", {})
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "") or ""
        full = content + "\n" + reasoning
        usage = r.get("usage", {})
        needle_hit = "ZEPHYR-7749" in full
        answer_part = (content if content.strip() else reasoning).split("</think")[-1][:240].replace("\n", " ")
        rec = {
            "label": "needle@%d" % args.needle_depth,
            "prompt_n": usage.get("prompt_tokens"),
            "predicted_n": usage.get("completion_tokens"),
            "wall_s": round(wall, 1),
            "depth": args.needle_depth,
            "needle_expected": "ZEPHYR-7749-月桂叶",
            "needle_hit": needle_hit,
            "needle_in_reasoning": "ZEPHYR-7749" in reasoning,
            "answer_head": answer_part,
            "content_len": len(content),
            "reasoning_len": len(reasoning),
        }
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    stop_flag = True
    time.sleep(0.6)
    summary = {
        "vram_max_bytes": vram_max,
        "vram_max_mib": round(vram_max / 1048576.0, 1),
        "needle_hit": needle_hit,
        "results": results,
    }
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
