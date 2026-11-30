# Inkling-2-Mini 异构双卡阶段六 Phase 6.2：交互态投机拒绝采样修复与解码吞吐（`tg`）深度优化实施方案（v2 审计修订版）

> - **初稿日期**：2026-11-28 ｜ **审计修订**：2026-11-29 ｜ **实施结项**：2026-11-29（✅ 全阶段实施验收通过，引擎 `inkling2-amd` 提交 `01b70db`，详单见[Phase 6.2 实测验收报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.2_投机接受率跃升与解码吞吐深度优化实测报告_2026-11-29.md)）
> - **前置基线**：[阶段六 Plus 第一梯队无损混合权重与温控内核闭环实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Plus_第一梯队无损混合权重与温控内核闭环实测报告_2026-11-28.md)（引擎提交 `49be92a`，工作区提交 `1349cc1`）
> - **目标模型**：`/path/to/models/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf`（`16.37 GiB` 无损混合旗舰）+ `dflash2-Inkling-2-Mini-Q8_0.gguf`（`494M`）
> - **目标硬件**：`Dual-AMD-Lab`（`lab-host`）— GPU 0: AMD Instinct MI50 32GB (`gfx906`, `195W`)；GPU 1: AMD Radeon RX 7900 XT 20GB (`gfx1100`, `270W`, 显存红线 `≤ 19.0 GiB`)；PCIe 4.0 x8 P2P (`14.3 GB/s`)
> - **核心目标与北极星指标**：
>   - **以端到端解码吞吐 `tg (tok/s)` 为唯一北极星指标**，严禁通过盲目缩减起草步长分母来虚高表观接受率；
>   - **双温度口径分离**：
>     1. **生产交互态（`--temp 1.0 --top-p 1.0 --top-k 0`）**：修复 `probabilistic` 缺失与 CPU 采样瓶颈（去 `200k` 全排序 + 根除 `O(V·|q|)` / `O(V²)` 残差扫描），将交互态有效接受率从 `< 25%` 拉升至与 `temp=0` 持平或更高水平，彻底释放日常对话解码吞吐；
>     2. **确定性基准态（`--temp 0.0 --top-k 1`）**：通过无棘轮死锁的自适应步长、`p_min` 截断、64k/128k 快卡扩容、`ngram-mod + DFlash2` 串联及 RDNA3 小批 `NVFP4` MoE 内核优化，在严守全部精度、显存与温控红线的前提下，将 **64k / 128k（代码 · 摘要）/ 256k 解码吞吐 `tg` 分别推向 `100~118` / `88~102 · 66~76` / `70~82 tok/s`**。

---

## 一、现状痛点与源码级根因诊断

### 1.1 痛点一：为什么当前投机接受率显示 `< 50%`，而此前体验在 `~75%` 左右？

结合历史实测日志（[阶段三报告](Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md)、[阶段四报告](Inkling-2-Mini_Dual-AMD-Lab_阶段四_异构双卡Q8长文本深度优化实测报告_2026-11-24.md)、[p61_real_fp4q8_128k_server.log](../artifacts/phase6/tier1/p61_real_fp4q8_128k_server.log)）、GGUF 元数据及源码逐行审计，定位出 **1 项统计口径差异 + 3 项可修复的真实工程缺陷**：

1. **统计分母稀释效应（底层逐位条件命中率实际已达 `~77%`）**
   - 阶段三/四的 `73% ~ 91%` 接受率来自 **`DSpark`（`--spec-draft-n-max 3`）**：每步仅起草 `3` 个 token，平均接受 `2.3 ~ 2.7` 个（`mean_len = 3.3 ~ 3.7`），因此表观 `accepted / draft_n ≈ 80%`。
   - 阶段五 Plus 起切换为 **`DFlash2`（`--spec-draft-n-max 7`）**：单次块扩散前向并行预测 7 个 `<mask>` 槽位，第 $k$ 位的累计存活率按 $\alpha^k$ 指数衰减。以 Phase 6.1 128k 真实代码生成（`p61_real_fp4q8_128k`，**`temp = 0.0, top_k = 1`**）为例，实测 `188 accepted / 449 generated = 41.9%`，**`mean_len = 3.81` tokens/步**（净接受 `2.81` 个草稿 + `1` 个奖励 token），反推单位置条件命中率 $\alpha \approx 77.0\%$（$\sum_{k=1}^{7} 0.770^k \approx 2.810$）；仅因每步起草约 `6.7 ~ 7.0` 个草稿作为分母，表观接受率才显示为 `~42%`。
   - **重要口径提醒**：Phase 6.1 全部基线压测脚本（[p6_tier1_verify_and_bench.sh](../scripts/benchmarks/phase6/p6_tier1_verify_and_bench.sh#L293)）均在 `temp = 0.0, top_k = 1` 下执行，而生产脚本默认以 `--temp 1.0 --top-p 1.0 --top-k 0` 启动，两者底层采样链路完全不同，必须分表评估。

2. **【真缺陷 #1 · 致命】日常交互态（`temp = 1.0`）漏配 `probabilistic`，且拒绝采样存在 `O(V log V)` 与 `O(V²)` CPU 瓶颈**
   - **源码定位**：[common.h](../src/llama.cpp-inkling2-amd/common/common.h#L350-L355)、[arg.cpp](../src/llama.cpp-inkling2-amd/common/arg.cpp#L4302-L4315)、[speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1694-L1719) / [L1983-L1988](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1983-L1988)、[server-context.cpp](../src/llama.cpp-inkling2-amd/tools/server/server-context.cpp#L4927-L4941)、[sampling.cpp](../src/llama.cpp-inkling2-amd/common/sampling.cpp#L758-L837)。
   - **机理拆解**：所有生产脚本默认以官方推荐采样参数 `--temp 1.0 --top-p 1.0 --top-k 0` 启动，但未指定 `--spec-draft-sampling probabilistic`（默认值为 `greedy`，即 `params.probabilistic = false`）。
   - 当 `temp > 0` 且 `probabilistic == false` 时：
     - `speculative.cpp:1984` 中 `sample = params.probabilistic && dp.result_q` 为 `false`，`DFlash2` 不填充候选概率分布 `spec_draft_q`，仅输出贪心 `argmax`；
     - `server-context.cpp:4927` 因 `spec_draft_q.empty()` 被迫回退至 `common_sampler_sample_and_accept_n`，**用主模型在 `temp = 1.0` 下的随机抽样 token 与草稿贪心 `argmax` 硬比相等（`draft[i] == id`）**，彻底跳过了标准无损投机拒绝采样 $\min(1, p(x)/q(x))$！
     - 即使草稿分布 $q$ 与主模型分布 $p$ 完全重合（例如 top-1 概率为 $0.55$、其余候选占 $0.45$），标准拒绝采样单步接受率为 $\sum_x \min(p(x), q(x)) = 100\%$，而硬相等比对单步接受率直接跌至 $0.55$，多步累计接受率崩塌至 `< 25%`。
   - **两处连带 CPU 性能陷阱（开启 `probabilistic` 前必同时修复）**：
     1. **`O(V log V)` 无效全排序**（`sampling.cpp:763`）：`common_sampler_sample_and_accept_n_rejection` 调用了 `common_sampler_get_candidates(gsmpl, true)`。在 `--top-k 0 --top-p 1.0 --min-p 0.0` 下，`cur_p->sorted` 为 `false`，触发对全量 **`200,058` 个元素执行 CPU `std::sort`**，而后续第 `781/796/812` 行全部按 `id` 遍历，完全不依赖排序；
     2. **`O(V · |q|)` / `O(V²)` 残差扫描（对 `DSpark` 为致命卡死）**（`sampling.cpp:812-818`）：每次拒绝时，外层遍历 `200,058` 个目标词表项，内层逐项调用线性扫描 `prob_of(q.data(), q.size(), id)`：
        - 对 `DFlash2`（`|q| = 16`）：每步额外执行 `320 万次`无谓比较与 `200k` 长度 `residual` 构造；
        - 对 `DSpark`（`speculative.cpp:1694` 填充全词表 `|q| = 200,058`）：会触发 **`4 × 10¹⁰` 次循环**，直接导致单 token 卡死数十秒！必须一并重写为 `O(V + |q|)`。

3. **【真缺陷 #2 · 关键】`p_min = 0.0` 关闭尾步截断，且现有 `adapt_ema` 机制过于迟钝（且按绝对数控窗易引发棘轮死锁）**
   - **源码定位**：[speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1820-L1935)、[L2006-L2020](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L2006-L2020)。
   - `DFlash2` 的 Selector Lattice 在每步已算出 top-16 局部最大置信度 `1.0f / sum`，但默认 `--spec-draft-p-min 0.0` 彻底关闭早停，导致多深度检索任务（`p61_real_fp4q8_128k` task 0）每轮送出 `466 / 67 = 6.96` 个草稿，代码生成任务（task 2）每轮送出 `449 / 67 = 6.70` 个草稿，高熵摘要任务（task 1，`mean_len = 2.70`，净接受 `1.70`）也从未触发当前 `adapt_mid_acc = 0.85` 缩窗阈值。
   - **稀疏 MoE 专家扇出放大律**：Inkling-2-Mini 每层有 $E = 128$ 个专家、每 token 激活 $k = 8$ 个专家。目标模型验证批大小为 $B = n_{\text{draft}} + 1$（含 1 个锚点/奖励槽位）。在独立均匀路由上界假设下，$B$ 个验证 token 激活的唯一专家期望数为：
     $$E_{\text{active}}(B) \approx 128 \times \left[1 - \left(\frac{120}{128}\right)^B\right]$$
     - 当 $n_{\text{draft}} = 3$（$B = 4$）：$E_{\text{active}}(4) \approx \mathbf{29.1}$ 个/层；
     - 当 $n_{\text{draft}} = 4$（$B = 5$）：$E_{\text{active}}(5) \approx \mathbf{35.3}$ 个/层；
     - 当 $n_{\text{draft}} = 7$（$B = 8$）：$E_{\text{active}}(8) \approx \mathbf{51.6}$ 个/层。
     （注：真实序列相邻 token 存在路由局部性，实际唯一专家数略低于 i.i.d. 上界，但在高熵摘要段尾部 5~7 位几乎不贡献有效 token 却实打实推高 48 次 MoE 专家访存与 FA 批宽。）
   - **自适应控制防棘轮死锁要求**：
     - 现有 `speculative.cpp:1893` 的 `adapt_ema` 统计的是**绝对接受数 `n_accepted`**。若简单按绝对值降档（例如 `< 2.0 -> n_draft = 3`），一旦缩窗至 `n_draft = 3`（或被 `p_min` 截断），`n_accepted` 上限即被锁死在 `3`，即使后续进入易预测代码段，`adapt_ema` 也极难回升至高档阈值，形成“只降不升”的棘轮锁死！
     - 必须改为追踪**归一化条件接受率**（结合每轮实际起草数 `n_drafted` 计算逐位存活率估计 $\hat{\alpha}$）并辅以低档周期性探测升档机制。
   - **贪心/概率双模 `p_min` 区分**：
     - `temp = 0`（`!sample`）下，匹配率与局部最大概率 `1.0f / sum` 强相关，可用 `greedy_p_min ≈ 0.25 ~ 0.40` 精准剪枝；
     - `temp > 0`（`sample == true`）下，接受率取决于分布重叠度 $\sum \min(p(x), q(x))$ 而非分布尖锐度，平坦分布下即使 `max q = 0.20` 仍有极高接受率；因此概率模式下 `prob_p_min` 应默认为 `0.0`（或极小值 `≤ 0.05`，且保持在抽样 `u` 之前判定以严格维持条件分布 $q$ 无偏），主要交由归一化自适应步长控制器调节。

4. **【真缺陷 #3 · 结构短板】`DFlash2` 全 `2048` 滑窗无全局层，缺乏跨长距离精确复写能力**
   - 实测解析 GGUF 元数据确认：`dflash2-Inkling-2-Mini-Q8_0.gguf` 的 5 层全部为 `sliding_window = 2048`（`sliding_window_pattern = [True, True, True, True, True]`，**0 个全局注意力层**）。
   - 在 128k / 256k 代码审计、重构或长文档检索中，当生成内容需要逐字复写 `> 2,048` tokens 之前的函数签名、结构体定义、常量或埋针密钥时，`DFlash2` 只能依赖锚点目标隐藏态摘要，无法直接回看远距原文。

---

### 1.2 痛点二：当前 `tg`（128k 代码生成 `76.35 tok/s` / 摘要 `53.84 tok/s`）的逐毫秒瓶颈拆解

以 `p61_real_fp4q8_128k` 代码生成（`temp = 0.0`，`256` tokens / `3,340.07 ms`，`67` 个验证步，单步耗时 **`49.85 ms`**，`mean_len = 3.81`）为基准，结合源码核实后的物理拆解如下：

| 子阶段（单验证步 `B = 8` tokens） | 耗时 (`ms`) | 占比 | 源码核实后的关键发现与真实可挖掘空间 |
| :--- | :---: | :---: | :--- |
| **1. 48 次稀疏 MoE 专家计算与访存** | **`~32.5 ms`** | **65.2%** | ① 尾部低命中草稿推高唯一专家扇出（44 次 `NVFP4` 访问理论最低访存时间仅 `~14.3 ms`，当前实际效率仅约 `45% ~ 50%` 带宽，潜力最大）；<br>② **64k/128k 下 RX 7900 XT 仍有 `2.31 ~ 2.78 GiB` 显存余量**，可将 `blk.20`（或 `blk.20..21`）共 1~2 层非循环 `Q8_0` 专家（`1.0365 GiB/层`）从 MI50 迁入快卡（`blk.22` 仍留 MI50，PCIe 跳数保持 2 跳，预计省 `~1.0 ~ 2.5 ms/步`）；<br>③ RDNA3 上 `mmq_few` 在 HIP 下关闭（[mmq-few.cu:938](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmq-few.cu#L938)），`ink2_moe_f16`（`INK2_MOE_TN = 64`, `min_tokens = 32`）不触发，`B = 4..8` 全部走 [mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu) + [vecdotq.cuh:334](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/vecdotq.cuh#L334-L362) 的 `vec_dot_nvfp4_q8_1` 查表 + 标量转换路径。 |
| **2. 8 次全局注意力 (`K8V4`)** | `~7.6 ms`<br>*(256k 约 `15.6 ms`)* | 15.2% | Phase 6.1 [perf_rocm1_fa_banded.log](../artifacts/phase6/tier1/perf_rocm1_fa_banded.log#L31) 实测 131k `K8V4 n_q=8` 为 **`1.095 ms/层`**（114k 实流约 `7.6 ms`）；核实 [fattn.cu:245-296](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L245-L296)：`gqa_ratio = 3`（`ncols2 = 4`）下当验证批缩至 `n_q ≤ 4` 时，可命中更窄的 `ncols1 = 4` WMMA 分支，单步省 `~15%` FA 耗时。 |
| **3. 40 次 SWA 注意力 + 卷积 + 门控** | `~4.5 ms` | 9.0% | 已由 13 类 `ink2_*` 融合核收口，保持现状。 |
| **4. `DFlash2` 起草 + `lm_head` + PCIe D2H + CPU 采样** | **`~5.25 ms`**<br>*(temp=1 开启拒绝采样前若不修 `sampling.cpp`，采样段会暴涨至 `15~30+ ms`)* | **10.6%** | ① `DFlash2`（494 MB）前向 `~1.8 ~ 2.5 ms` + `lm_head`（469 MB `Q8_0`）`~0.7 ms` + `6.4 MB` Logits PCIe D2H `~0.5 ms` + CPU 采样 `~1.0 ~ 1.5 ms`；<br>② **审计纠正**：`softcap` 已在 [ggml-cuda.cu:7200-7203](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/ggml-cuda.cu#L7200-L7203) 融合为单核 `ggml_cuda_op_softcap`；`ggml_cont`（`12.8 MB` 显存内搬运）在 7900 XT 上仅耗时 `~0.02 ms`；真正的大头是 `temp = 1.0` 下的 CPU `200k` 排序与残差扫描。 |

---

## 二、总体优化架构与分温度口径阶段目标（SLO）

### 2.1 Phase 6.2 升级后全链路架构图

```mermaid
flowchart LR
    subgraph SPEC["混合双引擎高命中起草链 (ROCm1 + Host RAM)"]
        NG["第一级: ngram-mod (Host 16 MiB, 0 GPU 显存)<br/>--spec-ngram-mod-n-match 12/16, n-min 3, n-max <= 7<br/>全 256k 精确复写/检索命中直接返回"]
        DF2["第二级: DFlash2 (Q8_0, SWA=2048)<br/>Greedy p_min 早停 + Probabilistic 无损拒绝采样<br/>+ 归一化存活率自适应步长 (无棘轮死锁)"]
        NG -->|"未命中时无缝回落"| DF2
    end

    subgraph SPLIT["吃满快卡显存余量的非对称分层"]
        S64["64k: FAST_DEV = 0-21,23<br/>(47/48 步驻留 7900 XT, ~18.31 GiB)"]
        S128["128k: FAST_DEV = 0-20,23 / 0-21,23<br/>(46~47/48 步驻留 7900 XT, <=18.85 GiB)"]
        S256["256k: FAST_DEV = 0-19,23<br/>(45/48 步驻留 7900 XT, 18.31 GiB)"]
    end

    subgraph KERNEL["采样修复与 RDNA3 NVFP4 MoE 内核攻坚"]
        SMPL["精确拒绝采样加速 (sampling.cpp)<br/>消除 200k std::sort + O(V+|q|) 残差抽样<br/>严格保持 --top-k 0 数学无损分布"]
        LM["(可选清理) lm_head 预裁剪 +<br/>ink2_mmv_q8_0_f32_mr 尾行边界守卫"]
        MOE["RDNA3 Path A: B=4..8 NVFP4 MoE 提速<br/>指令化 vec_dot_nvfp4_q8_1 +<br/>小批 gate_up/SITU 融合与专家复用"]
    end

    SPEC --> SPLIT --> KERNEL
```

### 2.2 生产刚性红线与双温度 SLO 目标矩阵（基于 `lbf16-NativeFP4-Q8`）

> **四条刚性生产红线（全程不得突破）**：
> 1. RX 7900 XT 峰值显存 **`≤ 19.0 GiB`**（128k 扩容尝试门禁从严至 `≤ 18.85 GiB`）；
> 2. MI50 连续多任务最高结温 **`≤ 88.0°C`**；
> 3. 16K 上下文相对黄金基准 **`Mean KLD < 0.008`**，`temp = 0` 贪心解码无回归、`temp > 0` 拒绝采样在 `--top-k 0 --top-p 1.0` 下**严格保持数学精确目标分布**（严禁为提速暗改 Top-K 截断）；
> 4. 128k / 256k 真实代码库 3 深度（`10% / 50% / 90%`）大海捞针 **`100%` 命中**，双架构 `gfx906;gfx1100` **0 编译警告**。

#### 表 2.2a：生产交互态主战场（`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0`）

| 评估维度（`temp = 1.0` 交互态） | Phase 6.1 现状<br>*(默认 `greedy` 硬比对)* | **阶段 P0 目标**<br>*(无损 `probabilistic` + 去排序/O(V+\|q\|) + 自适应 + 快卡扩容)* | **阶段 P0 + P1 目标**<br>*(+ `ngram-mod` 串联)* | **阶段 P0 + P1 + P2 目标**<br>*(+ RDNA3 `NVFP4` MoE Path A)* |
| :--- | :---: | :---: | :---: | :---: |
| **有效投机接受率（代码 / 检索）** | `< 25%` *(待首轮补测实录)* | **`55% ~ 72%`** *(与 `tg` 联合最优)* | **`60% ~ 78%`** *(复写/检索段更高)* | **`60% ~ 78%`** |
| **128k 真实代码对话 `tg`** | *大幅低于 `temp=0` 基线* | **`76 ~ 86 tok/s`** *(接近或追平 `temp=0`)* | **`78 ~ 90 tok/s`** | **`86 ~ 100 tok/s`** |
| **128k 真实高熵摘要 `tg`** | *低接受率拖累* | **`56 ~ 65 tok/s`** | **`57 ~ 66 tok/s`** | **`63 ~ 74 tok/s`** |

#### 表 2.2b：确定性回归基准态（`--temp 0.0 --top-k 1`，同源对标 Phase 6.1 基线）

| 评估维度（`temp = 0.0` 基准态） | Phase 6.1 实测基线 | **阶段 P0 目标**<br>*(归一化自适应 + `p_min` + 快卡扩容)* | **阶段 P0 + P1 目标**<br>*(+ `ngram-mod` 长距精确复写)* | **阶段 P0 + P1 + P2 目标**<br>*(+ RDNA3 `NVFP4` MoE Path A)* |
| :--- | :---: | :---: | :---: | :---: |
| **64k 合成实流 `tg`** | `88.5 tok/s` (`50.8%`) | **`93 ~ 102 tok/s`** | **`96 ~ 106 tok/s`** *(重复/检索受益)* | **`102 ~ 118 tok/s`** |
| **128k 真实代码库 `tg`（Needle / 代码）** | `73.3 ~ 76.4 tok/s`<br>(`38.6% ~ 41.9%`) | **`80 ~ 87 tok/s`** | **`82 ~ 92 tok/s`** *(Needle 提速更显著)* | **`88 ~ 102 tok/s`** |
| **128k 真实代码库 `tg`（高熵摘要）** | `53.8 tok/s` (`25.3%`) | **`60 ~ 66 tok/s`** | **`60 ~ 67 tok/s`** | **`66 ~ 76 tok/s`** |
| **256k 真实代码库 `tg`（全任务区间）** | `60.2 ~ 67.1 tok/s`<br>(`36.1% ~ 42.7%`) | **`63 ~ 71 tok/s`** | **`64 ~ 74 tok/s`** | **`70 ~ 82 tok/s`** |

> [!NOTE]
> 表 2.2b 中 `temp = 0.0` 下 P0-1（`probabilistic`）不触发，P0 净增益主要来自高熵段自适应缩窗（压低 MoE 专家扇出与 FA `ncols1=4` 分支）以及 `0-20,23` / `0-21,23` 迁移 1~2 层 `Q8_0` 专家至 7900 XT（约 `+2% ~ +5%`）；P1 的 `ngram-mod` 主要提升 Needle 与长距代码复写场景，不夸大其对自由生成摘要的增益；真正的 `temp = 0` 全任务吞吐大跃升由 P2（攻坚占单步 65% 耗时的 RDNA3 `NVFP4` MoE Path A）兑现。

---

## 三、分阶段详细技术实施蓝图（P0 → P1 → P2）

### 阶段 P0：高确定性速胜（预计 0.5 ~ 1 天，低风险、交互态收益极大）

#### Task P0-1：激活 `probabilistic` 无损拒绝采样并彻底优化 `sampling.cpp` 拒绝采样路径
- **修改文件**：
  1. [common/sampling.cpp](../src/llama.cpp-inkling2-amd/common/sampling.cpp#L744-L848)
  2. [common/speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L3758-L3762)
  3. [scripts/production/inkling2-dual-*.sh](../scripts/production/)
- **具体改动**：
  1. **消除 `200k` 词表无效全排序**：在 `common_sampler_sample_and_accept_n_rejection`（`sampling.cpp:763`）中将 `common_sampler_get_candidates(gsmpl, true)` 改为 `common_sampler_get_candidates(gsmpl, false)`，直接消除 `--top-k 0` 下每验证 token 对 `200,058` 个元素的 `O(V log V)` CPU 排序。
  2. **根除 `O(V · |q|)` / `O(V²)` 残差计算瓶颈（启用 `dspark` `probabilistic` 的前置硬条件）**：
     - 重写 `sampling.cpp:795-831`：
       - 对于查找 `p_x`：若 `cur_p->size == (size_t) n_vocab && !cur_p->sorted` 且 `cur_p->data[draft[i]].id == draft[i]`，直接 `O(1)` 下标读取（否则回退线性扫描）；
       - 对于拒绝时的残差抽样 `norm(max(0, p - q))`：不再对每个 `k ∈ [0, V)` 线性调用 `prob_of(q)`！改为预先将稀疏 `q`（`DFlash2` 仅 16 项）或全词表 `q`（`DSpark` 200k 项，按 `q[id].id == id` 直接索引，否则构建一次性临时数组 `q_lut[n_vocab]` 或仅在 `|q| <= 64` 时先计算 `total_p` 再仅对 `q` 覆盖的 ≤16 个槽位做修正）实现严格 **`O(V + |q|)`** 单趟扫描 + 零冗余 `residual` 堆分配（直接两趟轻扫或前缀和抽样），使单次拒绝耗时从 `DSpark` 的数十秒 / `DFlash2` 的数毫秒降至 **`< 0.3 ms`**。
  3. **生产脚本默认启用 `probabilistic`**：
     - 在全部双卡生产脚本的 `dflash2`（及验证 `O(V + |q|)` 修复通过后的 `dspark`）分支中默认加入 `--spec-draft-sampling "${INKLING2_DRAFT_SAMPLING:-probabilistic}"`：
       - `temperature == 0` 时 `server-context.cpp:585` 自动零开销走贪心匹配快路径；
       - `temperature > 0`（如生产默认 `temp=1.0`）时自动走精确无损拒绝采样 $\min(1, p(x)/q(x))$。

#### Task P0-2：`DFlash2` 双模置信度截断与“无棘轮死锁”归一化自适应步长控制器
- **修改文件**：[common/speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1810-L2055)
- **具体改动**：
  1. **解耦贪心与概率模式的 `p_min` 行为**：
     - 区分 `!sample`（贪心匹配）与 `sample`（概率拒绝采样）：新增环境变量 `INKLING2_DFLASH2_GREEDY_P_MIN`（网格寻优后锁定，初探区间 `0.0 ~ 0.40`）与 `INKLING2_DFLASH2_PROB_P_MIN`（默认 **`0.0`**，仅在极端需要时允许设为 `≤ 0.05`，且保持在抽样 `u` 之前判定以严格维持条件分布 $q$ 无偏，同时抑制 `speculative.cpp:3759` 的误报告警）。
  2. **升级为“归一化存活率”自适应 `n_draft` 控制器（彻底根除低档棘轮锁死）**：
     - 为每序列记录上轮实际起草数 `adapt_last_draft[seq_id]`，在 `accept(seq_id, n_accepted, is_other)` 中不再只看绝对数 `n_accepted`，而是按**单步条件存活率**更新平滑估计 $\hat{\alpha}$：
       - 当一轮起草了 $m \ge 1$ 个草稿、接受了 $a \in [0, m]$ 个时：
         - 若 $a < m$（发生拒绝，观测到 $a$ 次命中与 $1$ 次未命中）：本轮条件命中率样本为 $\alpha_{\text{obs}} = \frac{a}{a + 1}$（精确对应几何分布的 MLE 估计 $\hat{\alpha} = \frac{\sum a}{\sum (a + 1)}$，**完全不受分母 $m$ 缩窗上限截断的影响**！）；
         - 若 $a = m$（全部命中，右删失样本）：本轮条件命中率下界至少为 $\frac{m}{m + 0.5}$（或按分子分母累积 EMA：`ema_hits = (1-λ)*ema_hits + λ*a`，`ema_trials = (1-λ)*ema_trials + λ*(a + (a < m ? 1 : 0))`，$\hat{\alpha} = \text{ema\_hits} / \max(\text{ema\_trials}, 10^{-3})$）！
       - **数学优势**：即使控制器当前已将 `n_draft` 缩至 `3`，只要后续进入易预测代码段（连续 `3/3` 全部命中），`ema_trials` 不增加失败计数，$\hat{\alpha}$ 会迅速攀升至 `> 0.80` 并立即自动解锁回 `n_draft = 6 ~ 7`，**100% 杜绝绝对数 EMA 的棘轮死锁**，且与 `p_min` 截断完全正交兼容！
     - **平滑分档映射**（结合实测网格微调）：
       - $\hat{\alpha} \ge 0.78$：`n_draft = n_max`（`6` 或 `7`）；
       - $0.68 \le \hat{\alpha} < 0.78$：`n_draft = 5`；
       - $0.52 \le \hat{\alpha} < 0.68$（典型高熵摘要段）：`n_draft = 3`（验证批 $B = 4$，将唯一专家期望上界压至 `29.1` 个并命中全局 FA `ncols1 = 4` WMMA 分支）；
       - $\hat{\alpha} < 0.30$：进入短冷却窗口（`cooldown = 12 ~ 16` 步）。
  3. **双温度帕累托扫描**：在 128k 真实代码库 3 任务（`temp = 0.0` 与 `temp = 1.0` 各跑一轮）上扫描 `n_max ∈ {5, 6, 7}` × `greedy_p_min ∈ {0.0, 0.25, 0.35}`，严格以**最高综合 `tg (tok/s)`** 锁定默认参数。

#### Task P0-3：吃满 64k / 128k 快卡显存余量（`0-20,23` / `0-21,23` 拓扑上探）
- **显存账本精确核算（经 GGUF 实测复核）**：
  - Phase 6.1 实测 `NativeFP4-Q8` 在 `0-19,23` 下：
    - **64k** 7900 XT 峰值显存 = `16.22 GiB`（余量 `2.78 GiB`）；
    - **128k** 7900 XT 峰值显存 = `16.69 GiB`（余量 `2.31 GiB`）；
  - GGUF 实测 `blk.20`、`blk.21` 物理层（非循环 SWA 层，`Q8_0` 专家 + 注意力）单层权重精确为 **`1.0365 GiB`**，迁入 7900 XT 仅新增约 **`~9 MiB`** SWA KV 缓存。
- **迁移测试矩阵**：
  - **64k 档**：实测 `INKLING2_FAST_DEV_LAYERS="0-21,23"`（理论峰值 `~18.31 GiB ≤ 19.0 GiB`，`47/48` 层访问驻留 RX 7900 XT，MI50 仅剩 `blk.22` 单层）；
  - **128k 档**：先测 `"0-20,23"`（理论峰值 `~17.74 GiB`，`46/48` 驻留快卡），再测 `"0-21,23"`（理论峰值 `~18.78 GiB`），以连续 3 任务峰值 **`≤ 18.85 GiB`** 为硬门禁锁定生产配置；
  - **256k 档**：保持 `"0-19,23"`（`18.31 GiB`）不变。
  - *注：因 `blk.22` 仍驻留 MI50，PCIe 跨卡跳数仍为 2 跳，本项预计贡献约 `+2% ~ +5%` 稳健 `tg` 收益并进一步降低 MI50 发热。*

---

### 阶段 P1：长距视野补齐与低开销清理（预计 0.5 天）

#### Task P1-1：`ngram-mod + draft-dflash2` 混合双引擎串联投机
- **设计原理**：利用 `common_speculative` 原生多投机器优先级队列（`--spec-type ngram-mod,draft-dflash2`），让主机内存哈希表（`4M × 4B = 16 MiB` Host RAM、**0 字节 GPU 显存**）承担全 256k 上下文的精确片段复写（多深度埋针密钥、函数签名、结构体模板、引用代码），未命中时在 `1~2 µs` 内无缝交由 `ROCm1` 上的 `DFlash2` 起草。
- **修改文件**：
  1. [common/speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L3841-L3876)
  2. [scripts/production/inkling2-dual-fp4q8-*.sh](../scripts/production/)
- **关键防退化守卫（必改）**：
  - 修改 `common_speculative_swa_prefill_window`（`speculative.cpp:3856`）：遍历 `spec->impls` 时，对 `process()` 为空操作的纯主机 N-gram 投机器（`NGRAM_SIMPLE`、`NGRAM_MAP_K`、`NGRAM_MAP_K4V`、`NGRAM_MOD`、`NGRAM_CACHE`）直接 `continue` 放行，只要存在至少一个全 SWA `DFlash2` 且无其他有状态全局草稿模型，即照常返回 `max_win = 2048`（`ngram-mod::begin()` 在 `server-context.cpp:4846` 会完整索引全 prompt，与 `SWA_TAIL_ONLY` 100% 兼容）。
- **正确参数与安全护栏**：
  - 使用当前引擎有效的 CLI 参数（旧 `--spec-ngram-size-n / --spec-ngram-min / --spec-ngram-max` 已被 `arg.cpp:4492-4508` 移除）：
    ```bash
    --spec-type ngram-mod,draft-dflash2 \
    --spec-ngram-mod-n-match "${INKLING2_NGRAM_MATCH:-16}" \
    --spec-ngram-mod-n-min   "${INKLING2_NGRAM_MIN:-3}" \
    --spec-ngram-mod-n-max   "${INKLING2_NGRAM_MAX:-7}"
    ```
  - **必守护栏 1（批大小上限）**：`--spec-ngram-mod-n-max` 严禁超过 **`7`**（其默认值为 `64`！若漏设会击穿 `MMVQ_MAX_BATCH_SIZE=8` 与 `INKLING2_FAR_DECODE_MAX_Q=8` 导致严重掉速）；
  - **必守护栏 2（匹配长度对比）**：实测对比 `n-match = 16`（零哈希碰撞告警）与 `n-match = 12`（命中更灵敏），以真实代码库 3 任务 `tg` 与误触发率择优；
  - **必守护栏 3（安全隔离）**：`common_ngram_mod` 在进程内跨请求共享（`speculative.cpp:2827`），仅推荐在单用户本地部署（`-np 1`）默认开启；若用于多用户共享服务，应通过 `DRAFTER=dflash2` 关闭或改为每会话重置以防提示词片段侧信道泄露。

#### Task P1-2（精简修正项）：`lm_head` 零退化预裁剪（可选代码整洁项，移除伪优化）
- **审计精简说明（已剔除两项无效/违背红线的原方案内容）**：
  1. **移除 `softcap` 融合**：[ggml-cuda.cu:4605-4631, 7200-7203](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/ggml-cuda.cu#L7200-L7203) 已原生融合 `scale -> tanh -> scale` 为单内核 `ggml_cuda_op_softcap`，无需重复实现；
  2. **移除 Top-64 `--backend-sampling` 方案**：[inkling2.cpp:1074](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L1074) 本就已将 `t_logits` 裁剪为 `200,058`，早期 MI50 采样坍缩源于 `dist_cumsum` GPU 图而非填充词表；且在官方 `--top-k 0 --top-p 1.0` 下，[llama-sampler.cpp:1342](../src/llama.cpp-inkling2-amd/src/llama-sampler.cpp#L1342) + [llama-context.cpp:2894](../src/llama.cpp-inkling2-amd/src/llama-context.cpp#L2894) 仍会回传整份 `6.4 MB` `t_sampled_probs`，而擅加 GPU Top-64 截断会篡改目标分布、违背红线 3。
- **保留的可选轻量改动**（仅在 P0 完成后顺手清理）：
  - 若在 [inkling2.cpp:1064](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L1064-L1074) 中通过 `ggml_view_2d` 将 `model.output` 预裁剪为 `{n_embd, 200058}` 以删掉第 1074 行 `ggml_cont`，**必须同步在 [inkling2-fused.cu:1093](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu#L1093) 的 `ink2_mmv_q8_0_f32_mr` 内核中补齐尾行边界守卫（`row < nrows`）**，防止 `200058 % 8 == 2` 导致 `ncols = 1, 2` 时静默退化回慢速单行内核 `ink2_mmv_q8_0_f32`！（注：本项主要消除 `966` 行冗余计算与 `12.8 MB` 中间拷贝，预计节省 `~0.03 ms/步`，作为整洁优化项而非吞吐主力。）
  - 若 P0-1 完成后实测 CPU 采样 + `6.4 MB` PCIe D2H 仍超过 `1.5 ms/步`，后续可考虑在**严格保持 `top_k = 0` 数学精确性**的前提下，实现按需回传（仅回传被拒绝槽位的单行 `800 KB` Logits 或设备端精确拒绝采样）。

---

### 阶段 P2：内核深水区（预计 1 ~ 2 天，攻坚占单步 `65%` 的 RDNA3 小批 `NVFP4` 稀疏 MoE）

#### Task P2-1：RDNA3 验证批（`B = 4..8`）`NVFP4` 稀疏 MoE 指令化解包与融合优化（聚焦 Path A）
- **瓶颈与物理分析**：
  - 在 `NativeFP4-Q8` 的 `0-20,23` / `0-21,23` 布局下，RX 7900 XT 承担了 **44 次 `NVFP4` MoE 访问**（占全模型 MoE 步数的 `91.7%`）。按 `B = 8` 约 `45` 个唯一专家/层、`4.48 MB/专家` 核算，全步 `NVFP4` 权重理论读取量约 `8.87 GB`，在 7900 XT 上理论极限时间仅 **`~14.3 ms`**，而当前实际 MoE 总耗时约 **`~32.5 ms`**（扣除 MI50 残留层后仍存在 `12 ~ 16 ms` 可挖掘空间）。
  - 当前 `B = 4..8` 时，`ink2_moe_f16`（`INK2_MOE_TN = 64`, `GGML_CUDA_INK2_MOE_F16` 默认 `min_tokens = 32`）不触发，`mmq_few` 在 HIP 平台恒为关闭（`mmq-few.cu:938`），全部落入 [mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu) + [vecdotq.cuh:334](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/vecdotq.cuh#L334-L362) 的 `vec_dot_nvfp4_q8_1`。
  - **为什么放弃原 Path B（`TN = 16` WMMA Tile）**：在 `B = 4..8` 下，总路由槽位 `32..64` 分散到 `~29..51` 个唯一专家，**平均每个激活专家仅命中 `1.10 ~ 1.25` 个 token**！使用 `TN = 16` WMMA 会浪费 `~90%` 列算力并引入每层 `ink2_f32_to_f16` 与 `mm_ids_helper` 排序启动开销，性价比远低于针对 `mmvq` 路径的直接攻坚。
- **聚焦 Path A（两步递进实施）**：
  1. **Step P2-A1（RDNA3 专属无查表 `vec_dot_nvfp4_q8_1`）**：将 [inkling2-fused.cu:1551-1558](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu#L1551-L1558) 验证有效的 `__builtin_amdgcn_perm` 指令级 `NVFP4` 解包思路（或基于 RDNA3 `v_dot4_i32_i8` / `FP16` 打包 FMA 的无查表位运算解码）移植入 RDNA3 `vec_dot_nvfp4_q8_1`，消除 `kvalues_mxfp4` 查表与逐子块标量 `ggml_cuda_ue4m3_to_fp32` 瓶颈，并提供 `GGML_CUDA_INK2_NVFP4_FAST=0` 一键回退开关；
  2. **Step P2-A2（小批 `NVFP4` `gate_up + SITU` 融合 / 同专家槽位复用）**：在 `mmvq` / 小批专用核中将 `ffn_gate_up_exps` 与 `SITU` 激活融合输出（直接写出 `1152` 维激活，免去 `2304` 维中间张量写回与二次读入，同时对同一验证批内命中同一热门专家的多个槽位复用已加载权重）。
- **准入标准**：`test-backend-ops -o MUL_MAT_ID`（`1380/1380`）全通过 + `GGML_CUDA_INK2_VERIFY=1` NMSE `< 1e-6` + `n_tokens = 4, 6, 8` 微基准实测净提速 `≥ 10%` 方可合入默认路径。

---

## 四、验证方案、回退开关与执行清单

### 4.1 标准验证流水线（每阶段必跑）

1. **算子与核心单测门禁**：
   - 双架构 `build-hip-dual`（`gfx906;gfx1100`）**0 编译警告**；
   - `test-backend-ops test -b ROCm0/ROCm1 -o FLASH_ATTN_EXT_BANDED`（`130/130`）与 `-o MUL_MAT_ID`（`1380/1380`）全绿；
   - `test-chat` 与 **`test-speculative-rejection-sampling`**（含 `|q| = 16` 与全词表 `|q| = V` 性能/分布校验）全绿；
   - 若涉及 Python 辅助分析或测试脚本，必跑 `pytest` 全绿。
2. **双温度采样正确性与精度门禁**：
   - **`temp = 0.0` 等价性校验**：16k 非重复代码提示词下，对比开启优化前后 `128` tokens 贪心生成序列（验证 `SWA_TAIL_ONLY + ngram-mod`、可选 `lm_head` 预裁剪零数值退化）；
   - **`temp = 1.0` 概率投机分布与延迟校验**：在同一 128k 真实代码库任务下对比 `greedy` vs `probabilistic` 的接受率、`tg (tok/s)`、单步采样耗时（确认 `O(V + |q|)` 消除卡顿，且 `DRAFTER=dspark` 无挂起）及输出质量。
3. **64k / 128k / 256k 全档位端到端压测与遥测门禁**：
   - 复用 [p6_tier1_verify_and_bench.sh](../scripts/benchmarks/phase6/p6_tier1_verify_and_bench.sh) 同源评测框架（新增 `p6_tier2_bench.sh`），分别执行 **`temp = 0.0` 回归基准**（合成长文 + 真实非重复代码库 3 任务：3 深度 Needle + 高熵摘要 + C++20 生成）与 **`temp = 1.0` 生产交互基准**；
   - 1 Hz 采集双卡显存、结温、显存温与功耗，确认 RX 7900 XT `≤ 19.0 GiB`（128k 扩容门禁 `≤ 18.85 GiB`）、MI50 `≤ 88.0°C`。

### 4.2 独立环境变量回退开关设计（零侵入安全网）

所有新增特性均提供独立环境变量一键回退，无需重编译即可隔离排障：
- `INKLING2_DRAFT_SAMPLING=greedy|probabilistic`（回退采样模式）
- `INKLING2_DFLASH2_GREEDY_P_MIN=0` / `INKLING2_DFLASH2_PROB_P_MIN=0` / `INKLING2_DFLASH2_ADAPTIVE=0`（回退固定 `n_max` 起草）
- `DRAFTER=dflash2_ngram|dflash2|dspark|none`（一键切换单/双投机器；多租户场景切回 `dflash2`）
- `INKLING2_NGRAM_MATCH=16` / `INKLING2_NGRAM_MIN=3` / `INKLING2_NGRAM_MAX=7`（微调 N-gram 串联参数）
- `INKLING2_FAST_DEV_LAYERS="0-19,23"`（回退保守显存分层）
- `GGML_CUDA_INK2_NVFP4_FAST=0`（回退 P2-A1 RDNA3 `NVFP4` 点积优化）

### 4.3 推荐实施顺序 Checklist（✅ 已全部完成，详见[实测验收报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.2_投机接受率跃升与解码吞吐深度优化实测报告_2026-11-29.md)）

- [x] **Step 1（阶段 P0 源码修改与单测）**：落地 Task P0-1（`sampling.cpp` 去 `std::sort` + **`O(V + |q|)` 残差抽样重写** + `probabilistic`）与 Task P0-2（`speculative.cpp` 双模 `p_min` + **归一化存活率自适应步长**），双架构 0 警告编译并通过 `test-speculative-rejection-sampling` 与 `test-chat`。
- [x] **Step 2（阶段 P0 双温度帕累托扫描与快卡扩容）**：补齐 `temp = 1.0` 交互基线，执行 `p_min × n_max` 寻优（以 `tg` 为北极星，锁定 `greedy_p_min = 0.0`）及 64k/128k `0-20,23` / `0-21,23` 显存与吞吐实测（Task P0-3）。
- [x] **Step 3（阶段 P1 长距复写串联与可选清理）**：落地 Task P1-1（`ngram-mod + draft-dflash2` 使用正确 `--spec-ngram-mod-n-{match,min,max}` 参数、限制 `n-max <= 7` 并补齐 `swa_prefill_window` 守卫）与 Task P1-2（带 `ink2_mmv_q8_0_f32_mr` 尾行守卫的 `lm_head` 预裁剪）。
- [x] **Step 4（阶段 P2 RDNA3 `NVFP4` MoE Path A 内核攻坚）**：落地 `vec_dot_nvfp4_q8_1` 打包缩放外提与小批 `ink2_moe_mmvq_situ` 融合（Task P2-1），双卡 `MUL_MAT_ID` `1187/1187` + `NMSE ≤ 4.21e-14` 全绿，并完成 `768~829 GB/s` 硬件带宽摸底。
- [x] **Step 5（生产脚本固化与验收归档）**：更新 `./scripts/production/inkling2-dual-fp4q8-{64,128,256}k.sh` 及全系双卡脚本、输出阶段六 Phase 6.2 双温度实测验收报告并完成本地 Git 提交。

---

## 五、实测结果回写与后续可优化方向（2026-11-29 结项汇总）

### 5.1 方案实施与实测验收对照表（引擎 `01b70db`，四条红线 100% 通过）

- **单测与数值精度**：双架构 `gfx906;gfx1100` 修改文件 **0 警告**；`test-chat`、`test-speculative-rejection-sampling`（`2/2`）、`MUL_MAT`（`2835/2835`）、双卡 `MUL_MAT_ID`（各 `1187/1187`）、`GGML_CUDA_INK2_VERIFY=1`（`max nmse = 4.21e-14 << 1e-6`）、`pytest -q tests/`（`3/3`）及 9 份生产脚本语法与鉴权防线全绿；`DSpark + probabilistic`（`temp=1.0, top_k=0`）实测 `58.62 tok/s`（`52.4%`），彻底消除 `O(V²)` 卡死。

| 档位与温度口径 | 生产配置（`FAST_DEV` / 投机） | Phase 6.1 基线 | **Phase 6.2 实测结果** | 显存 / 结温红线实测 | 达标与关键结论 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **64k 合成 (`temp=0.0`)** | `0-21,23` / `ngram(12)+dflash2` | `pp 1,885`<br>`tg 88.49` (`50.8%`) | **`pp 2,133.1 (+13.1%)`**<br>**`tg 144.76 (+63.6%，74.1%)`** · Needle ✅ | 7900XT `18.15 GiB / 79°C`<br>MI50 `2.22 GiB / 65°C` | **大幅超额达标**（目标 `102~118`） |
| **128k 真实 (`temp=0.0`)** | `0-21,23` / `ngram(12)+dflash2` | `pp 1,589`<br>Needle `73.3` · 摘要 `53.8` · 代码 `76.4` | **`pp 1,778.4 (+11.9%)`**<br>**Needle `108.86 (+48.5%，3/3 ✅)`**<br>**摘要 `61.55 (+14.3%)`** · 代码 `72.94` *(0-20,23 达 `89.51`)* | 7900XT **`18.77 GiB`** (`≤18.85`)<br>MI50 `2.24 GiB / 60°C` | Needle 超额达标，摘要稳步提速 |
| **128k 真实 (`temp=1.0`)** | `0-21,23` / `probabilistic` + `ngram(12)` | 旧 `greedy` 基线：<br>Needle `69.9` · 摘要 `43.2` · 代码 `60.4` | **`pp 1,775.7`**<br>**Needle `85.16 (+21.9%，3/3 ✅)`** *(0-20,23 `102.91`)*<br>**摘要 `52.00 (+20.4%)`** *(0-20,23 `55.29`)* · **代码 `65.98 (+9.2%)`** | 7900XT **`18.77 GiB`** (`≤18.85`)<br>MI50 `2.24 GiB / 66°C` | 交互态全面跃升，暴露 `+5.3~6.0 ms/步` CPU Softmax 余量 |
| **256k 真实 (`temp=0.0` / `1.0`)** | `0-19,23` / `probabilistic` + `ngram(12)` | `pp 1,199`<br>Needle `67.1` · 摘要 `60.2` · 代码 `62.6` | **`pp 1,229.7 (+2.6%)`**<br>**`t=0` Needle `87.88 (+31.0%，3/3 ✅)`**<br>**`t=1` Needle `81.40 (62.5%，3/3 ✅)`** | 7900XT `18.30~18.31 GiB`<br>MI50 `4.90 GiB / 76~78°C` | Needle 超额达标；脚本已对 256k 放宽 `MID_ALPHA=0.55, LOW_N=4` |

> **关键工程纠偏记录**：
> 1. `greedy_p_min = 0.25 / 0.35` 会因变长草稿引发 HIP Graph 重分配（`4 → 11` 次）导致 `tg` 下降，最终锁定 `greedy_p_min = 0.0` + 离散三档（`7/5/3`）；
> 2. `test-backend-ops perf` 证实 RDNA3 `NVFP4` MoE `n = 4` 已跑出 **`768 ~ 829 GB/s`**（触达 RX 7900 XT `800 GB/s` 理论峰值 `96%~104%`），`ink2_moe_mmvq_situ (rpb=2)` 在此硬件极限上再榨出 `+0.4% ~ +1.0%` 无损净收益。

### 5.2 基于当前实测瓶颈的后续可优化方向（✅ 已于 Phase 6.3 `4c82aa6` 全部闭环落地）

> **结项状态更新（2026-11-29）**：以下 P0 → P1 → P2 全部优化项均已于 Phase 6.3 按序实施、验证并固化至生产脚本，完整变更说明、双温度实测数据与下一阶段方向详见 **[Phase 6.3 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.3_交互态采样向量化与单卡零跳全栈调优实测报告_2026-11-29.md)**。

结合本轮逐任务单步耗时拆解（`ms/step`）与算子微基准，下一阶段按投入产出比（ROI）排序的高价值优化点如下：

1. **【P0 · 高 ROI / 100% 无损】消除 `temp = 1.0` 交互态下 `+5.3 ~ +7.7 ms/step` 的 CPU 单线程 Softmax 与冗余采样器克隆开销（预计交互态 `tg` 再涨 `+11% ~ +15%`）**
   - **实测定位**：同配置 `avg_draft` 几乎一致时，`temp = 1.0` 单步耗时比 `temp = 0.0` 恒定多出 **`+5.3 ~ +6.0 ms/step`（128k）**与 **`+6.5 ~ +7.7 ms/step`（256k）**；
   - **根因**：① [llama-sampler.cpp:294-320](../src/llama.cpp-inkling2-amd/src/llama-sampler.cpp#L294-L320) 的 `llama_sampler_softmax_impl` 在每步接受循环内对 `200,058` 词表执行 `3.3 ~ 6.2` 次**单线程标量 `expf()`**（单步约 `66万 ~ 124万` 次 `expf`，耗时 `5~7 ms`），且对每个接受槽位重复执行了最终被丢弃的 `llama_sample_dist`；② [server-context.cpp:4920](../src/llama.cpp-inkling2-amd/tools/server/server-context.cpp#L4920) 每验证步无条件调用 `common_sampler_clone`，对无需 checkpoint 回滚的纯 KV 模型也反复分配并复制 `2.4 MB` 的 `gsmpl->cur`；
   - **优化方案**：将 `softmax(logits / temp)` 下沉至 RX 7900 XT GPU 计算（`8 × 200k` 仅 `~0.08 ms`）或在 CPU 侧做 SIMD + OpenMP 多线程向量化并跳过无用 `llama_sample_dist`，同时按 `use_ckpt_tgt` 条件跳过冗余 `common_sampler_clone`，即可让 **`temp = 1.0` 交互态速度直接追平 `temp = 0.0`**。

2. **【P1 · 64k 单卡零 PCIe 跳突破】64k 档切换 `K8V4` 全局 KV 并将 `blk.22` 迁入 RX 7900 XT（消除全部跨卡同步）**
   - **实测定位**：64k 当前在 `0-21,23` + `Q8_0` KV 下 7900 XT 仅占 `18.15 GiB`，距离装下最后 1 层 `blk.22`（`1.0365 GiB`）仅差 `0.19 GiB`；当前 `blk.22` 独留 MI50 仍引入每步 2 次跨卡 PCIe 跳与双卡流同步（`~1.5 ~ 2.5 ms/step`）；
   - **优化方案**：将 64k 全局 KV 改为已验收通过的 `K8V4`（`Mean KLD = 0.00551`，立省 `~0.45 GiB`），即可将 `blk.22` 迁入快卡（总显存预计 **`~18.74 GiB ≤ 19.0 GiB`**），实现 **64k 全 24 层单卡 7900 XT 零 PCIe 跳运行**，MI50 彻底静默降温省电，64k `tg` 冲击 `155+ tok/s`。

3. **【P1 · 256k 长上下文主力攻坚】优化 RDNA3 超长 KV `K8V4` FlashAttention（`Opt-2A`）与上下文长度感知自适应步长**
   - **实测定位**：[perf_rocm1_fa_banded.log](../artifacts/phase6/tier1/perf_rocm1_fa_banded.log) 实测 256k `K8V4 n_q=8` 单层耗时 `2.018 ms`（8 层 `16.14 ms/step`，占 256k 总耗时 `~33%`），但等效带宽仅 **`216 GB/s`（约 7900 XT 峰值的 `27%`）**；
   - **优化方案**：① 针对 RDNA3 `fattn-mma-f16.cuh`（`GQA=3, n_q=4..8`）优化超长 KV 的 Stream-K 切分与 `K8/V4` 寄存器反量化预取，若单层压至 `1.1~1.2 ms`，**256k 单步可省 `~7 ms`（`+14% ~ +16%` `tg`）**，128k 亦同步获益 `~8%`；② 将当前 `n_kv` 纳入 `DFlash2` 自适应步长代价模型，自动随上下文增长放宽缩窗阈值（替代当前 256k 手动覆写 `MID_ALPHA=0.55, LOW_N=4`，并先对 256k 新阈值补跑实测确认）。

4. **【P2 · 投机上限突破与多租户安全加固】`DFlash2` 树状草稿验证（Tree Speculation）与每槽位隔离 `ngram-mod`**
   - **树状草稿验证**：`DFlash2` Selector Lattice 已原生输出每步 `top-16` 条件转移分数；在固定验证批 `B = 8` 内改为 2~3 分支小型草稿树（配合 `fattn-banded` 树掩码），可在高熵摘要段（当前 `mean_len = 2.4`）在不增加显存带宽开销的前提下显著拉升单步有效接受数；
   - **每槽位 `ngram-mod` 隔离**：将 `common_ngram_mod` 哈希表由进程级全局共享改为按 `slot_id` 独立隔离（单槽 `16 MiB` Host RAM），使多用户/非回环共享部署也能安全开启 `dflash2_ngram` 而不泄露跨会话提示词片段。

5. **【防踩坑边界：已触达物理上限、不建议继续深挖的方向】**
   - RDNA3 小批 `NVFP4` MoE（`B = 4..8`）已达 `768~829 GB/s`（GDDR6 理论峰值 `96%~104%`），单纯精雕细琢 `MMVQ` 已无显著余量；
   - 连续变长 `p_min` 截断会击穿 HIP Graph 缓存，后续任何步长调控均应保持**有限离散档位**（确保 `graph reallocs ≈ 0`）。
