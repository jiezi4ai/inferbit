# `inferbit` 优化演进与实验洞察追踪手册

本手册将 `Inkling-2-Mini`（26.4B MoE 循环 Transformer，中间 12 层循环 3 次等效 48 层）在异构双卡（`MI50 32GB gfx906` + `RX 7900 XT 20GB gfx1100`）上的完整优化链路结构化沉淀为 **「假设 → 架构/内核改动 → 源码提交 → 实测指标 → 关键洞见」**，方便后续基于 `artifacts/` 原始数据进一步挖掘性能边界。

> [!WARNING]
> **待进一步核实**：本手册由总览资料整理而成，标有 ⚠️ 的内容（阶段与提交的对应范围、部分痛点假设、工程洞见中的机理推断）尚未逐条对照各阶段原始报告与提交 diff 核对，引用前请以 `docs/` 中各阶段实测报告与 `artifacts/` 原始数据为准。

---

## 一、整体优化演进路线图

```mermaid
flowchart LR
    P0["阶段 0: 环境与基线\nHIP vs Vulkan / lbf16"] --> P1["阶段 1-2: 单卡摸底\n7900XT 极限 & MI50 移植"]
    P1 --> P3["阶段 3: 范式 IV\nINKLING2_FAST_DEV_LAYERS\n循环一致性层切分"]
    P3 --> P4["阶段 4-5: 长文本突破\nQ8_0 混合 KV & slot-save\n256k 解锁"]
    P4 --> P5P["阶段 5 Plus: 深度内核\nDFlash2 / Opt-1A/1B/1C+/2B\nK8V4 KV 缓存"]
    P5P --> P6P["阶段 6 & 6 Plus\nNativeFP4-Q8 混合权重\nStream-K 空块守卫 & 温控"]
    P6P --> P62["Phase 6.2-6.4\nprobabilistic 拒绝采样\n单卡 64k 零跳 & Split-K Opt-2A"]
```

---

## 二、分阶段优化追踪矩阵

| 阶段 | 核心痛点与假设 ⚠️待进一步核实 | 关键工程与内核改动 | 关联源码提交 ⚠️待进一步核实 ([ENGINE_CHANGELOG](ENGINE_CHANGELOG.md)) | 代表性实测提升 | 原始数据与报告 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1–2** | `gfx906` 缺少原生 GQA=3 FA 与 Far-Mode；loop gate `F32` 转换有冗余精度损耗 | 144 个 Loop Gate 无损 `F32→BF16`；`gfx906` 动态位置 Far-Decode 与原生 `GQA=3` `fattn-tile` | `f3ca3de` ~ `723ec0e` | MI50 `lbf16-UD-Q4_K_M` 64k `tg 30.55 t/s`；128k `tg 26.79 t/s` | [artifacts/phase2](../artifacts/phase2/)<br>[阶段二报告](Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md) |
| **Phase 3** | 传统 `--split-mode layer/row` 在循环 Transformer + PCIe 4.0 x8 下存在高频跨卡通信墙 | 首创**范式 IV**（`INKLING2_FAST_DEV_LAYERS` 循环一致性切分）+ `ROCm1` 零拷贝 DSpark | `7c5cd66` ~ `b3fde9b` | `Q8_0` 64k `pp 944.5 / tg 70.32 t/s`；`UD-Q4_K_M` `pp2048 2,342.5` | [artifacts/phase3](../artifacts/phase3/)<br>[阶段三报告](Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md) |
| **Phase 4–5** | 长上下文 KV 临时 `to_fp16` 缓冲爆炸；冷启动 Prefill 耗时过长 | 原生 `Q8_0` 混合 KV（零 `to_fp16` 临时缓冲）+ 动态位置 Far-Mode + `slot-save` 磁盘快照 | `4faccd0` ~ `a0ed9fc` | `Q8_0` 解锁 256k（235k `tg 28.82`）；128k KV 恢复 `157.5s → 1.5~2.0s` | [artifacts/phase4](../artifacts/phase4/)、[phase5](../artifacts/phase5/)<br>[阶段四报告](Inkling-2-Mini_Dual-AMD-Lab_阶段四_异构双卡Q8长文本深度优化实测报告_2026-11-24.md) |
| **Phase 5 Plus** | RDNA3 算子占用率与显存带宽未吃满；`DFlash2` 需适配双卡零拷贝与低损 KV | `DFlash2` 双卡零拷贝、`Opt-1B` 隐式因果掩码、`Opt-1C+` RDNA3 算子、`Opt-2B` `K8V4`、`Opt-1A` 全局注意力解耦 | `56a6b0e`、`ade9e9c` | `Q8_0` 128k/256k `tg 63.0 / 46.8 t/s`；`UD-Q4_K_M` 256k `tg 62.3 t/s` | [artifacts/phase5_plus](../artifacts/phase5_plus/)<br>[阶段五 Plus 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md) |
| **Phase 6 & 6 Plus** | `UD-Q4_K_M` 存在尾层精度妥协；MI50 连续高负载结温逼近 92°C；Stream-K 存在空块冗余 | 合成 `lbf16-NativeFP4-Q8`（`blk.0..19` NVFP4 + `blk.20..23` Q8_0）；`195W/270W` 甜点限功；Stream-K 因果截断空块守卫 | `64ed096`、`49be92a` | 16K `K8V4` KLD `0.00551`（Top1 `97.92%`）；230k 高熵摘要 `60.22 t/s`（较 `Q8_0` `+70.1%`） | [artifacts/phase6](../artifacts/phase6/)<br>[阶段六 Plus 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Plus_第一梯队无损混合权重与温控内核闭环实测报告_2026-11-28.md) |
| **Phase 6.2–6.4** | `t > 0` 交互态采样开销大；64k 场景跨卡 PCIe 跳数冗余；RDNA3 `GQA=3` `K8V4` 解码核未寄存器化 | `O(V+\|q\|)` 无损 `probabilistic` 拒绝采样 + AVX2+FMA Softmax (`4.92×`)；每槽位隔离 `ngram-mod(12)+DFlash2`；64k 单卡零跳；RDNA3 Split-K `Opt-2A` | `01b70db`、`4c82aa6`、`1748383` | 64k 单卡合成 **`pp 2,255 / tg 149.7 t/s`**；128k `t=1` Needle **`93.7 t/s`**；256k `t=0` Needle **`92.2 t/s`** | [artifacts/phase6](../artifacts/phase6/)<br>[Phase 6.3 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.3_交互态采样向量化与单卡零跳全栈调优实测报告_2026-11-29.md)、[Phase 6.4 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.4_RDNA3寄存器级Split-K_GQA3_Opt2A解码核实测报告_2026-11-29.md) |

---

## 三、关键工程洞见与避坑红线

1. **异构双卡切分核心原则（循环一致性）**：对于循环 Transformer，按层顺序对半切分会导致每次循环往返跨 PCIe 传输；将热点循环体整体锚定在算力更强的 RX 7900 XT（`INKLING2_FAST_DEV_LAYERS`），仅把少数尾部/溢出层放在大显存 MI50，可将跨卡通信压降至最低。 **（⚠️ 待进一步核实）**
2. **混合量化甜点（`NativeFP4-Q8` + `K8V4`）**：前 20 层专家采用原生 `NVFP4`，后 4 层（`blk.20..23`）与非专家层保持 `Q8_0/BF16`，搭配 `K8V4`（Key Q8_0 / Value Q4_0）KV Cache，在 16K KLD 仅 `0.00551` 的无损级精度下，实现了 20GB 显存单/双卡的高吞吐长上下文部署。 **（⚠️ 待进一步核实）**
3. **投机采样多租户安全边界**：`ngram-mod` 若共享全局状态会在多并发请求间产生上下文污染，必须开启 `INKLING2_NGRAM_ISOLATE=1`（按槽位隔离并在请求边界重置）。 **（⚠️ 待进一步核实）**
4. **硬件甜点功耗与温控**：MI50 被动散热在连续多任务长文本下需锁定 `195W` 甜点限功与合适风扇曲线，否则结温逼近 92°C 会触发降频，反而降低有效 `tg` 吞吐。 **（⚠️ 待进一步核实）**
5. **非回环服务安全守卫**：生产脚本默认绑定 `127.0.0.1`；跨机暴露 `0.0.0.0` 时强制校验 `LLAMA_API_KEY`。

---

## 四、数据与脚本索引

- **自动化基准脚本**：`scripts/benchmarks/phase2/` ~ `scripts/benchmarks/phase6/`
- **原始日志与指标**：`artifacts/phase2/` ~ `artifacts/phase6/`（含 `llama-bench` 输出、VRAM 采样、KLD 对比与真实代码库 Needle JSON）
- **历史早期脚本**：`scripts/legacy/`（Phase 1–2 原型补丁与监控脚本）
- **核心工具脚本**：
  - [build_native_fp4_q8_gguf.py](../scripts/build_native_fp4_q8_gguf.py)：合成 `NativeFP4-Q8` 混合权重（含原子写入与校验）
  - [convert_loop_gates_bf16.py](../scripts/convert_loop_gates_bf16.py)：144 个 Loop Gate `F32→BF16` 无损转换
