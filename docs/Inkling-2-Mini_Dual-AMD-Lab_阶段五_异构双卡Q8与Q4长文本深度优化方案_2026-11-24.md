# Dual-AMD-Lab 异质双卡 `Inkling-2-Mini`（`Q8_0` & `UD-Q4_K_M`）长文本（64k/128k/256k）深度优化分析与实施计划

> **文档日期**：2026-11-24  
> **目标硬件**：`Dual-AMD-Lab`（`lab-host`）— GPU 0: AMD Instinct MI50 32GB (`gfx906`, HBM2 `1024 GB/s`, 无矩阵核)；GPU 1: AMD Radeon RX 7900 XT 20GB (`gfx1100`, GDDR6 `~800 GB/s` + 80 MB Infinity Cache, WMMA, 显存红线 `≤ 19.0 GiB`)；PCIe 4.0 x8 P2P (`14.3 GB/s`)  
> **目标模型**：`Inkling-2-Mini-lbf16-Q8_0.gguf` (`25.86 GiB`) & `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf` (`15.41 GiB`) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`0.37 GiB`)  
> **当前基线引擎**：[src/llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd)（制定时基线 `a0ed9fc`, `build-hip-dual`）  
> **后续进展（2026-11-27）**：本方案中的 `Opt-1A/1B/1C+` 与 `Opt-2B`（`K8V4` 全局 KV）已演进并合入[阶段五 Plus 实施计划](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化升级实施计划_2026-11-27.md)，并已于 `ade9e9c` 全阶段落地验收，最新实测结论见**[阶段五 Plus 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md)**。

---

## 一、目标描述（Goal Description）

阶段四完成后，异质双卡 `Q8_0` 已打通 `64k / 128k / 256k`，但在对底层源码、模型物理层分布与实测微基准进行逐毫秒审计，并结合社区最新 ROCm/HIP 实践（如 `Canahmetozguven/inkling-rocm` & `Strata`、`nahcmon/inkling-fast`、`Unsloth UD-Q8_K_XL` 等）横向对标后，我们发现当前方案**远未触及硬件真实物理天花板**：

1. **`Q8_0` 存在严重的长上下文“全局层木桶效应”**：4 个物理全局注意力层位于 **`blk.5, blk.11, blk.17, blk.23`**。当前 `FAST_DEV_LAYERS="6-17"` 把 `blk.5` 和 `blk.23` 留在慢卡 MI50 上，**这 2 层仅占全局层访问次数的 25%（2/8），却吃掉了全部全局注意力 Prefill 时间的 53.1%（`212 ms` vs 7900 XT 6 层的 `188 ms` @52k）**。而每层 Attention 权重仅 **`27.6 MiB`**，其余 `1,034 MiB`（97.4%）全是 MoE 专家！
2. **原生 `Q8_0` KV 解码带宽利用率严重偏低**：从阶段四单算子实测（[exp4_1_v2_perf_rocm0.log](../artifacts/phase4/exp4_1_v2_perf_rocm0.log) / [exp4_1_v2_perf_rocm1.log](../artifacts/phase4/exp4_1_v2_perf_rocm1.log)）反算，256k `n_q=1 Q8_0` 单层 KV 流量 `570.4 MB`，**MI50 仅跑出 `208 GB/s`（20.3% HBM2），7900 XT 仅跑出 `378 GB/s`（47.2% GDDR6）**。根因是 `fattn-tile` 先反量化到 LDS 再同步读出，且 RDNA3 `ncols=3/6/12` 的 `occupancy` 被锁死在 `2`（比常规 `8` 低 4 倍），同时 `fattn-mma-f16.cuh` 尚未应用 `a0ed9fc` 寄存器化加载优化。
3. **`Q8_0` 256k 被物理掩码缓冲卡住 DSpark**：256k 下双卡各自实例化 `[262144, 512]` 的 `kq_mask_gen` 吃掉 `256 MiB/卡`，迫使 256k 关闭 DSpark（`tg` 仅 `28.8 t/s`）；改为内核隐式因果判断（零物理掩码）+ 非对称 `K8V4` 全局 KV 后，可无缝塞入 `0.55 GiB` DSpark 将 256k `tg` 翻倍级拉升。
4. **`UD-Q4_K_M` 尚未在阶段四长文本链路实测，且切分方案可大幅改进**：GGUF 审计发现 `blk.0..19` 每层仅 `575~580 MiB`（原生 NVFP4 专家），而 `blk.20..23` 高达 `818.4 MiB`（`Q5_K/Q8_0`）。将笨重的 `blk.20..22`（`2.45 GiB`，仅 6.25% 算力）放回空闲的 MI50，改用 `FAST_DEV_LAYERS="0-19,23"` / `"4-19,23"`，**零代码改动即可让 `UD-Q4_K_M` 全部 8/8 全局层进 7900 XT，且在 64k / 128k / 256k 全档位开满 DSpark**。

---

## 二、当前链路深度盘点与社区前沿对标

### 2.1 当前异质双卡长文本核心瓶颈拓扑

```mermaid
flowchart LR
    subgraph MI50["GPU 0: MI50 32GB (gfx906, 空余 ~16.5 GiB)"]
        M_SWA["10 SWA 非循环层<br/>(blk.0..4, 18..22)"]
        M_GLOB["瓶颈①: blk.5 & blk.23 全局层<br/>Attn 仅 55 MiB / MoE 2.07 GiB<br/>吃掉 53% 全局 Prefill 耗时!"]
        M_Q8["瓶颈②: fattn-tile Q8_0 Decode<br/>仅 208 GB/s (20% HBM2)"]
    end

    subgraph PCIE["PCIe 4.0 x8 P2P (14.3 GB/s)"]
        LINK["隐藏状态传输<br/>Decode 仅 9 KB (~10 us)<br/>Prefill ub512 仅 4.5 MB (0.31 ms)"]
    end

    subgraph RDNA3["GPU 1: RX 7900 XT 20GB (gfx1100, 18.0~18.7 GiB)"]
        R_CORE["12 循环核 blk.6..17 (36/48 步)<br/>含 6/8 全局层 + Output + DSpark"]
        R_ATTN["瓶颈②: Q8_0 Decode 仅 378 GB/s<br/>(occupancy=2, 经 LDS 往返)<br/>MMA Q8_0 loader 未寄存器化"]
        R_MASK["瓶颈③: 256k kq_mask 占 256 MiB<br/>挤压 256k 无法开启 DSpark"]
    end

    M_SWA --> M_GLOB --> LINK --> R_CORE
```

### 2.2 社区前沿优化调研与可吸收灵感拆解

| 社区项目 / 来源 | 硬件与典型成果 | 核心技术亮点 | 对 `Dual-AMD-Lab` 异质双卡的适用性与吸收策略 |
| :--- | :--- | :--- | :--- |
| **[Canahmetozguven/inkling-rocm](https://github.com/Canahmetozguven/inkling-rocm)** & **[Strata 分支](https://github.com/Canahmetozguven/Strata/tree/port-upstream-feat-inkling2)**<br>([Reddit `1y32a1n`](https://www.reddit.com/r/ROCm/comments/1y32a1n/inkling2mini_at_the_full_1m_context_on_one_rx/)) | 单卡 RX 7900 XTX 24GB (Windows ROCm)，**1M 上下文** `UD-Q8_K_XL`（Prefill 37 min, Decode `~10.5 t/s`, 9/9 检索命中） | ① **Split-Key Decode Attention**：KV 读取带宽 `260 → 530 GB/s`；<br>② **WMMA int8 KV FA + Register-cached $P$**：注意力提速 `~1.5×`；<br>③ **Skinny-GEMM Split-K**：窄门控矩阵 `1.7 TFLOPS` 显著抬升；<br>④ **fp16-output Projection GEMM**；<br>⑤ **1M KV 落盘持久化**；<br>⑥ 选用 Unsloth `UD-Q8_K_XL`（专家保原版 NVFP4，非专家全 Q8/BF16） | **战略判定：不替换引擎，精准拆件吸收！**<br>`Strata` 面向单卡 RDNA3/4 + 主机内存热专家流式缓存，缺乏本机 `gfx906+gfx1100` 异构协同与 `ROCm1` 零拷贝 DSpark。但它的 **① Split-Key 寄存器直算 Q8_0 解码、② Skinny-GEMM Split-K、③ KV 持久化落盘、④ `UD-Q8_K_XL` 权重思路** 可直接移植到 `llama.cpp-inkling2-amd`！ |
| **[nahcmon/inkling-fast-llama.cpp](https://github.com/nahcmon/inkling-fast-llama.cpp)** | 单卡 RTX 3080 Ti 12GB，64k `pp 1,632~2,330 / tg 76.7~80` | ① **离线权重折叠（Weight Folding）**：同输入 `Q/K/V/R/Sink` 物理打包 1 次 GEMM；<br>② **Banded FA 支持 `q4_0` KV** + 共享 Attention Mask；<br>③ `--ctx-checkpoints 2` | **高价值吸收**：**`V=Q4_0`（非对称 `K8V4`）与 `Q4_0` 原生 Far-Mode KV** 对 256k 显存与带宽价值极大；Weight Folding 适合作为后期压低底座延迟的可选项。 |
| **社区 `Harsha001/Inkling-2-Mini-ROCmFPX` & `tatuut/llama.cpp-inkling2-vulkan`** | AMD Strix Halo / RDNA Vulkan | 硬件感知 FP4 布局、Vulkan Banded FA 量化 KV | 参考价值有限（Vulkan 缺乏 HIP Graph 与 `gfx906` 矩阵优化，继续仅做兜底）。 |
| **上游 `llama.cpp`（DPP 规约 / `vLLM` / `SGLang`）** | NVIDIA Hopper/Blackwell 等 | `vLLM` 支持 `num_speculative_tokens` 更高步长；`llama.cpp` 原生 `--slot-save-path` 落盘 | `vLLM/SGLang` 不支持 ROCm 6.3.3 `gfx906+gfx1100` 异构混跑；可吸收 **长文本下探索 DSpark `n_max=4/5`** 与 **`--slot-save-path` 会话 KV 持久化**。 |

---

## 三、全维度优化机会清单与 ROI 评估矩阵

按 **ROI（收益 / 难度成本比）** 从高到低划分为 **P0 ~ P3 四个梯队**：

| 优先级 | 编号 | 优化项 | 适用版本 | 预期核心收益（64k / 128k / 256k） | 难度与工作量 | 风险评估 | ROI 评级 |
| :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| **P0**<br>*(零代码)* | **Opt-0A** | **`UD-Q4_K_M` 阶段四最优切分（`0-19,23` / `2-19,23` / `4-19,23`）+ 混合 Q8 KV + DSpark 实测与脚本固化** | `Q4` | 避开笨重 `blk.20..22`（省 `2.45 GiB`），8/8 全局层全进 7900 XT；**256k 零改码直接开 DSpark**（`pp ~750 / tg 48~72`），64k `pp ~1,540 / tg 72~108` | 极低<br>*(0.5 天，仅脚本+压测)* | 极低 | ⭐⭐⭐⭐⭐ |
| **P0**<br>*(零代码)* | **Opt-0B** | **`Q8_0` 64k 迁移 `blk.5`（`FAST_DEV_LAYERS="5-17"`）+ DSpark `n_max=3/4/5` 扫描 + MI50 散热/风扇治理 + `slot-save-path` KV 持久化** | `Q8` & `Q4` | 64k `Q8_0` `pp +10%~15%`；消除 MI50 长文本 `10%~14%` 热降频；验证长文 DSpark `n_max=4/5` 摊薄增益；重启免冷启动 Prefill | 极低<br>*(0.5 天)* | 极低 | ⭐⭐⭐⭐⭐ |
| **P0**<br>*(选型验证)* | **Opt-0C** | **量化质量定量复核（`KL 散度`）与评估 `UD-Q8_K_XL`（原生 NVFP4 专家 + 全 Q8 非专家）** | 模型层 | 核实 `UD-Q4_K_M` vs `Q8_0` 真实精度差距；若引入 `UD-Q8_K_XL`（`~17 GiB`），有望兼具 **`Q8` 级精度 + `Q4` 级双卡速度（8/8 全局层进 7900 XT）** | 低<br>*(0.5 天)* | 低 | ⭐⭐⭐⭐⭐ |
| **P1**<br>*(小改码)* | **Opt-1A** | **注意力-MoE 解耦分层（`INKLING2_GLOBAL_ATTN_FAST_DEV=1`）⭐** | `Q8` | 仅将 `blk.5` & `blk.23` 的 Attention（`55.2 MiB`）+ KV 放 7900 XT，MoE（`2.07 GiB`）留 MI50；**根治 53% 全局 Prefill 瓶颈**：128k `pp +15%~25%`，**256k `pp +30%~40%`**（`495 → ~660+ t/s`） | 低~中<br>*(~60 行 C++，1 天)* | 低（严格保留原有逻辑开关） | ⭐⭐⭐⭐⭐ |
| **P1**<br>*(小改码)* | **Opt-1B** | **零物理因果掩码（隐式 `dist < 0` 掩码）+ `--ctx-checkpoints 0` 组合** | `Q8` & `Q4` | 消除全局层 256k `kq_mask_gen`（立省 **`256 MiB/卡`**），配合 `cp=0` 总省 `~400 MiB`；**直接解锁 `Q8_0` 256k + DSpark**，256k `tg` 从 `28.8` 跳至 **`~44~54 t/s`** | 中<br>*(~100 行 C++/HIP，1~2 天)* | 中（需 95/95 算子回归） | ⭐⭐⭐⭐⭐ |
| **P1**<br>*(小改码)* | **Opt-1C** | **将 `a0ed9fc` 寄存器向量化 `Q8_0` 加载器同步移植至 `fattn-mma-f16.cuh` + 调优 RDNA3 `fattn-tile` `ncols=3/6/12` `occupancy`** | `Q8` & `Q4` | 消除 7900 XT WMMA `Q8_0` `q[8]` 标量数组与 `occupancy=2` 锁死瓶颈；7900 XT 全局 Prefill `+5%~10%`，`n_q=1/4` Decode/Verify `+10%~20%` | 低~中<br>*(~80 行 HIP，1 天)* | 低 | ⭐⭐⭐⭐⭐ |
| **P2**<br>*(中改码)* | **Opt-2A** | **Split-Key 寄存器直算 `GQA=3` `Q8_0` Decode/Verify 内核（吸收 `Strata` 思路）⭐** | `Q8` & `Q4` | 针对 `n_q=1..4` 绕过 `Q8_0 → F16 → LDS` 往返，使用寄存器 `Q8_1 × Q8_0` `v_dot4`/`dp4a` + 高并行 Split-K；7900 XT KV 带宽 `378 → 550~620 GB/s`，MI50 `208 → 600+ GB/s`；**128k/256k `tg` 再提 `+15%~28%`** | 中~高<br>*(~350 行 HIP，2~3 天)* | 中（需 `test-backend-ops` 全量校验） | ⭐⭐⭐⭐☆ |
| **P2**<br>*(中改码)* | **Opt-2B** | **全局层非对称 `K=Q8_0, V=Q4_0` 原生零缓冲 KV（吸收 `nahcmon` 思路）** | `Q8` & `Q4` | 全局 KV 显存再省 `25%`（256k 7900 XT 再省 `~0.8~1.1 GiB`，可同时满足 `Opt-1A` 8/8 全局层 + DSpark + 余量 `>1.5 GiB`）；256k Decode 带宽再省 25%，精度几乎无损（`Q·K` 保持 Q8_0） | 中<br>*(~180 行 HIP，1.5 天)* | 中（需 235k Needle & KL 精度验证） | ⭐⭐⭐⭐ |
| **P2**<br>*(小改码)* | **Opt-2C** | **按设备非对称全局 KV 精度（MI50 F16 + 7900 XT Q8_0）** *(若不做 Opt-1A 时的备选)* | `Q8` | MI50 上 2 个全局层保 F16（`1.65 ms` vs `2.74 ms` @256k），零额外风险省 `2.2 ms/tok`（256k `tg +6%`） | 极低<br>*(~30 行 C++，0.5 天)* | 极低 | ⭐⭐⭐☆ |
| **P3**<br>*(重型)* | **Opt-3A** | **离线权重折叠（Weight Folding：`Q/K/V/R/Sink` 合并）+ Skinny-GEMM Split-K（吸收 `nahcmon` & `Strata`）** | `Q8` & `Q4` | 压缩短中上下文固定底座延迟（`tg +10%~15%`，`pp +6%~10%`），长文本下因全局注意力占比高而边际收益收敛至 `+6%~10%` | 高<br>*(~600 行 + 离线转换脚本，4~5 天)* | 中~高（需重转 GGUF） | ⭐⭐⭐ |
| **P3**<br>*(重型)* | **Opt-3B** | **双卡 Prefill 1F1B 微批次流水线 & MI50 Vega20 MMQ 调优** | `Q8` | 仅优化冷启动无缓存 Prefill（受 1:3 算力不对称与阿姆达尔定律封顶，理论总提速 `≤ 15%~20%`），工程侵入极大（需改 `ggml-backend-sched`） | 极高<br>*(>1000 行，1~2 周)* | 高 | ⭐⭐ |

---

## 四、64k / 128k / 256k 极限推理速度预测（Roofline 与耗时拆解）

> **口径说明**：
> - 所有实流预测均按生产安全红线 **`RX 7900 XT ≤ 19.0 GiB`** 约束；
> - `tg` 标注为 **`常规/高接受率 DSpark 区间`**（例如低熵代码/检索接受率 `75%~90%` 落在高沿，高熵自由总结 `40%~55%` 落在低沿；括号内附纯自回归无 DSpark 基准）；
> - 预测公式严格基于 `exp4_4_v2` 实测斜率（`Q8_0` 底座 `0.74 ms/tok`、MI50 全局层 `106 ms` / 7900 XT `31.3 ms` @52k，`Q4_K_M` 底座 `0.43 ms/tok`）与硬件有效带宽（7900 XT GDDR6 上限 `~650 GB/s`，MI50 HBM2 上限 `~750 GB/s`）。

### 4.1 异质双卡 `lbf16-Q8_0`（`25.86 GiB`，精度优先主力）

| 上下文深度 | 当前阶段四基线<br>(`6-17`, 混合 Q8 KV) | **阶段 P0+P1 落地后**<br>(`Opt-1A` 8/8全局迁快卡 + `Opt-1B` 零掩码解锁 256k DSpark + `Opt-1C`) | **阶段 P2 落地后（推荐终极目标）**<br>(`+ Opt-2A` Split-Key Q8核 + `Opt-2B` K8V4 KV) | **理论工程天花板（含 P3）**<br>(`+ Weight Folding / 1F1B / 散热满血`) |
| :--- | :---: | :---: | :---: | :---: |
| **64k** (`~60k`) | `pp`: `954 t/s`<br>`tg`: `44 ~ 77.8 t/s` *(无DSpark ~45)*<br>7900XT: `16.95 GiB` | `pp`: **`1,080 ~ 1,180 t/s`** (`+13~24%`)<br>`tg`: **`50 ~ 86 t/s`** *(无DSpark ~48)*<br>7900XT: `~17.3 GiB` | `pp`: **`1,120 ~ 1,240 t/s`** (`+17~30%`)<br>`tg`: **`54 ~ 94 t/s`** *(无DSpark ~51)*<br>7900XT: `~17.0 GiB` | `pp`: **`1,250 ~ 1,400 t/s`**<br>`tg`: **`62 ~ 105 t/s`** |
| **128k** (`~120k`) | `pp`: `748 t/s`<br>`tg`: `44 ~ 60.5 t/s` *(无DSpark 36.7)*<br>7900XT: `18.00 GiB` | `pp`: **`880 ~ 980 t/s`** (`+18~31%`)<br>`tg`: **`48 ~ 70 t/s`** *(无DSpark ~41)*<br>7900XT: `~18.2 GiB` | `pp`: **`920 ~ 1,030 t/s`** (`+23~38%`)<br>`tg`: **`52 ~ 82 t/s`** *(无DSpark ~46)*<br>7900XT: `~17.5 GiB` | `pp`: **`1,050 ~ 1,180 t/s`**<br>`tg`: **`58 ~ 92 t/s`** |
| **256k** (`~235k`) | `pp`: `495 t/s`<br>`tg`: `28.8 t/s` *(无 DSpark)*<br>7900XT: `18.72 GiB` | `pp`: **`640 ~ 730 t/s`** (**`+29~47%`**)<br>`tg`: **`36 ~ 54 t/s`** (**`+25~88%`**, 解锁 DSpark!)<br>7900XT: `~18.6 GiB` *(需配 K8V4 或 6层留快卡)* | `pp`: **`680 ~ 780 t/s`** (**`+37~58%`**)<br>`tg`: **`42 ~ 66 t/s`** (**`+46~129%`**, 无DSpark ~39)<br>7900XT: **`~18.2 GiB`** | `pp`: **`780 ~ 900 t/s`**<br>`tg`: **`48 ~ 75 t/s`** |

### 4.2 异质双卡 `lbf16-UD-Q4_K_M`（`15.41 GiB`，速度优先主力）

| 上下文深度 | 当前状态<br>*(阶段四未实测长文)* | **阶段 P0 零代码立即可达**<br>(`0-19,23` / `2-19,23` / `4-19,23` + 混合 Q8 KV + DSpark) | **阶段 P1+P2 落地后（推荐终极目标）**<br>(`+ 零掩码 + MMA/Tile 优化 + Split-Key + K8V4`) | **理论工程天花板（含 P3）**<br>(`+ Weight Folding / Skinny-GEMM / ub1024`) |
| :--- | :---: | :---: | :---: | :---: |
| **64k** (`~60k`) | 仅测 16k (`2,179` / `74~123`) | `pp`: **`1,450 ~ 1,650 t/s`**<br>`tg`: **`68 ~ 108 t/s`** *(无DSpark ~58)*<br>7900XT: `~16.4 GiB` (`0-19,23`) | `pp`: **`1,600 ~ 1,800 t/s`**<br>`tg`: **`76 ~ 118 t/s`** *(无DSpark ~64)*<br>7900XT: `~15.8 GiB` | `pp`: **`1,750 ~ 1,980 t/s`**<br>`tg`: **`85 ~ 130+ t/s`** |
| **128k** (`~120k`) | 未测 | `pp`: **`1,050 ~ 1,200 t/s`**<br>`tg`: **`58 ~ 92 t/s`** *(无DSpark ~49)*<br>7900XT: `~17.0 GiB` (`2-19,23`) | `pp`: **`1,180 ~ 1,350 t/s`**<br>`tg`: **`68 ~ 106 t/s`** *(无DSpark ~58)*<br>7900XT: `~16.5 GiB` | `pp`: **`1,300 ~ 1,480 t/s`**<br>`tg`: **`75 ~ 118 t/s`** |
| **256k** (`~235k`) | 未测 | `pp`: **`700 ~ 820 t/s`**<br>`tg`: **`46 ~ 72 t/s`** *(无DSpark ~38)*<br>7900XT: `~17.7 GiB` (`4-19,23`) | `pp`: **`800 ~ 950 t/s`**<br>`tg`: **`56 ~ 88 t/s`** *(无DSpark ~49)*<br>7900XT: `~16.9 GiB` (`2-19,23`) | `pp`: **`900 ~ 1,050 t/s`**<br>`tg`: **`64 ~ 98 t/s`** |

> **关键洞察**：
> - **多轮热对话（Prefix Cache 命中，增量 +1.5k tok）**：完成 P1+P2 后，双卡 `Q8_0` 256k 增量 TTFT 可从 `~4.5 s` 压至 **`~2.2 ~ 2.8 s`**，`tg` 达 **`42 ~ 66 t/s`**；`UD-Q4_K_M` 256k 增量 TTFT 仅 **`~1.5 ~ 2.0 s`**，`tg` 达 **`56 ~ 88 t/s`**，全面达到甚至超越云端旗舰 API 交互体验。
> - **冷启动 235k Prefill**：`Q8_0` 从当前 `474 s`（7.9 min）缩短至 **`~300 ~ 345 s`（5.0~5.7 min）**；`UD-Q4_K_M` 仅需 **`~250 ~ 295 s`（4.2~4.9 min）**；搭配 `--slot-save-path` 落盘后二次加载仅需数秒。

---

## 五、待评审与拍板的决策点（User Review Required）

> [!IMPORTANT]
> 执行前需确认以下 3 项关键决策：

1. **执行档位选择（推荐：P0 + P1 + P2 分批推进，暂不做 P3）**：
   - **选项 A（稳健速胜 · 约 1 天）**：仅执行 **P0**（实测固化 `UD-Q4_K_M` 64k/128k/256k+DSpark、`Q8_0` 64k `5-17`、`KL` 散度对比、MI50 散热/DSpark `n_max` 调优、`slot-save-path` 落盘与环境安全收尾）。
   - **选项 B（最高 ROI 推荐 · 约 3~4 天）**：执行 **P0 + P1**（在 P0 基础上落地 **注意力-MoE 解耦分层 `Opt-1A`**、**零物理因果掩码解锁 `Q8_0` 256k DSpark `Opt-1B`**、**`fattn-mma-f16` 寄存器化 `Q8_0` loader + RDNA3 `occupancy` 调优 `Opt-1C`**）。
   - **选项 C（极致压榨 · 约 6~7 天）**：执行 **P0 + P1 + P2**（进一步攻克 **Split-Key 寄存器直算 `GQA=3` `Q8_0` 内核 `Opt-2A`** 与 **非对称 `K=Q8_0, V=Q4_0` 原生零缓冲 KV `Opt-2B`**，榨干双卡最后 20%~30% 带宽红利）。
2. **关于 `UD-Q8_K_XL` 模型**：
   - 是否在 P0 阶段通过本机 `llama-perplexity --kl-divergence` 先定量测出 `UD-Q4_K_M` vs `Q8_0` 的精度差异？若实测差距极小或希望兼顾高精度与 8/8 全局层进快卡，是否一并考察 ModelScope 上是否有 `UD-Q8_K_XL`（或自制 `NVFP4 专家 + 全 Q8 非专家`）？
3. **关于 `K=Q8_0, V=Q4_0` 非对称 KV 量化（Opt-2B）**：
   - 仅将 8 个全局层的 `V` 压缩至 `Q4_0`（`K` 仍保持 `Q8_0`，40 个 SWA 层保持 `F16`）可显著释放 256k 显存并提速，是否接受在通过 235k 大海捞针 + KL 散度验收后作为 256k 默认配置？

---

## 六、分阶段详细技术实施蓝图（Proposed Changes）

> 以下设计基于 [src/llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd)（并与 `<workspace>/src/llama.cpp-inkling2-amd` 同步构建 `build-hip-dual`）。

### Phase P0：零代码配置级红利收割、基线补齐与环境治理

#### [NEW] [scripts/production/inkling2-dual-q4-{64k,128k,256k}.sh](../scripts/production)
- 固化 `UD-Q4_K_M` 异质双卡三档生产脚本（统一 `127.0.0.1` 回环默认绑定 + `LLAMA_API_KEY` 守卫 + `INKLING2_GLOBAL_KV_Q8=1` + `ROCm1` DSpark）：
  - `64k`：`INKLING2_FAST_DEV_LAYERS="0-19,23"`（测试 `-ub 512` 与 `-ub 1024`）；
  - `128k`：`INKLING2_FAST_DEV_LAYERS="2-19,23"`；
  - `256k`：`INKLING2_FAST_DEV_LAYERS="4-19,23"`（开启 DSpark，实测 7900 XT 显存红线与 235k 大海捞针）。

#### [NEW] [scripts/benchmarks/phase5/run_p0_baselines.sh](../scripts/benchmarks)
- 依次采集：
  1. `UD-Q4_K_M` 64k / 128k / 256k 实流 + 大海捞针 + 双卡 VRAM 峰值；
  2. `Q8_0` 64k `FAST_DEV_LAYERS="5-17"` vs `"6-17"` A/B 对比；
  3. 128k 下 DSpark `--spec-draft-n-max`（`3` vs `4` vs `5`）扫描；
  4. `llama-perplexity --kl-divergence` 定量对比 `lbf16-UD-Q4_K_M` vs `lbf16-Q8_0`；
  5. `--slot-save-path` 128k KV 状态落盘与秒级恢复验证；
  6. MI50 压测全程 `rocm-smi --showtemp --showclocks --showpower` 热降频排查。

#### 环境与安全收尾
- 同步最新加固版生产脚本至 `./scripts/production/`，修正 `<workspace>/src/llama.cpp-inkling2-amd/phase4/production` `777 → 755` 权限；整理 `<workspace>/src/llama.cpp-inkling2-amd` Git 状态与工作区 `a0ed9fc` 对齐（可选安装 `ccache` 加速后续编译）。

---

### Phase P1：架构级与内核级高 ROI 突破（Opt-1A / 1B / 1C）

#### Component 1: 注意力-MoE 解耦分层（Opt-1A）
##### [MODIFY] [src/llama-model.h](../src/llama.cpp-inkling2-amd/src/llama-model.h) & [src/llama-model.cpp](../src/llama.cpp-inkling2-amd/src/llama-model.cpp)
- 新增环境变量 `INKLING2_GLOBAL_ATTN_FAST_DEV=1` 与辅助方法 `dev_layer_attn(int il)`（默认与 `dev_layer(il)` 一致）：
  - 当开启时，对所有 `!hparams.is_swa(il)` 且 `dev_layer(il) != d1` 的全局层（即 `blk.5` 与 `blk.23`），在 `create_tensor` 中将 `attn_*`（`wq/wk/wv/wo/rel/conv/clip/sink/norm`，合计 `27.6 MiB/层`）分配到快卡 `d1`（`ROCm1`），而 `ffn_*`（MoE 专家 `1,034 MiB/层`）保持在 `d0`（`ROCm0`）。
- 同步修改 `src/llama-kv-cache.cpp`（或 `llama-kv-cache-iswa.cpp`）使全局 KV 缓存按 `model.dev_layer_attn(il)` 分配，从而 `blk.5` 与 `blk.23` 的全局 KV 驻留 `ROCm1` 并直接触发 RDNA3 WMMA `fattn-mma-f16`！
- 同步修改 [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp) 中的 `far_probe`、`use_far` 及 `far_mask_gen_dev` 键从 `model.dev_layer(il)` 改为 `model.dev_layer_attn(il)`。

#### Component 2: 零物理因果掩码（Opt-1B）
##### [MODIFY] [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp)
- 新增 `INKLING2_IMPLICIT_CAUSAL_MASK=1` 路径：在单序列、非 SWA 全局层（`!is_swa && inp->kq_dev[0]`）的 Far-Mode 中，不再构造 `[n_kv_p, n_tokens]` 的 `kq_mask_gen`（省 `256 MiB/卡` @256k），改为传递 `mask = nullptr`（或 1-byte 哨兵）+ `q_pos` / `q_off` 参数。
##### [MODIFY] [fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu), [fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh), [fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh)
- 允许 Far-Mode 在 `mask == nullptr` 且 `rel_extent < 0` 时启用：在内核计算相对距离 `dist = q_idx + q_off - kv_log` 处，当 `dist < 0` 或 `kv_idx >= n_kv_valid` 时直接置 `KQ = -INFINITY`，跳过所有全局内存 `mask` 读写与 `flash_attn_mask_to_KV_max` 扫描（改用几何上界 `k_VKQ_max = GGML_PAD(q_pos_max + 1, nbatch_fa)`）。

#### Component 3: WMMA `Q8_0` 加载器寄存器化 & RDNA3 `fattn-tile` 配置调优（Opt-1C）
##### [MODIFY] [fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L547-L592)
- 将 `flash_attn_ext_f16_load_tile_q8_0` 改写为与 `a0ed9fc` 相同的编译期常量 trip count `c0` + 纯寄存器 `uint32_t` 加载 + `__hmul2` 打包 FP16 反量化，消除 `int8_t q[8]` 潜在 VGPR 溢出与冗余标量乘。
##### [MODIFY] [fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L315-L325)
- 扫描并优化 RDNA3 (`ggml_cuda_fattn_tile_get_config_amd_rdna`) 中 `DKQ=128, DV=128, ncols=3/6/12` 的 `(nthreads, occupancy, nbatch_fa, nbatch_K)`（解除 `occupancy=2` 限制，测试 `nthreads=96/128, occupancy=4~6, nbatch_K=64`）。

---

### Phase P2：榨干硬件带宽上限的深度内核优化（Opt-2A / 2B）

#### Component 4: Split-Key 寄存器直算 `GQA=3` `Q8_0` Decode/Verify 内核（Opt-2A）
##### [NEW] `ggml/src/ggml-cuda/fattn-ink2-q8.cuh`（并在 [fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu) 接入分派）
- 面向 `n_q ∈ [1, 4]`、`DKQ = DV = 128`、`gqa_ratio = 3`、`K = Q8_0`、`V ∈ {Q8_0, Q4_0}` 的专用 **Split-Key** 解码内核：
  1. 将 3 个共享同一 KV Head 的 `Q` 向量在线量化为 `Q8_1` 驻留寄存器（无 LDS 往返）；
  2. `K` 块从显存向量化读入寄存器后，直接用硬件 `v_dot4_i32_i8` (`ggml_cuda_dp4a`) 一次性与 3 个 `Q` Head 做点积，内联 `rel_f` 偏置与隐式因果掩码；
  3. `V` 块直接在线反量化并与寄存器中的 softmax 权重 `p_h` 累加（`f32` / `v_pk_fma_f16`），全程 **0 字节 KV 经过 LDS**；
  4. 按 KV 长度动态切分 `parallel_blocks`（Split-K，如 64~128 blocks 铺满 84 CU / 60 CU），复用现有 `flash_attn_combine_results<128>` 归约，冲刺 **7900 XT `550~620 GB/s`** / **MI50 `600~700 GB/s`** 实测带宽。

#### Component 5: 全局层非对称 `K=Q8_0, V=Q4_0` 原生零缓冲 KV（Opt-2B）
##### [MODIFY] [llama-kv-cache-iswa.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache-iswa.cpp#L95-L115), [fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh), [fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh)
- 扩展 `INKLING2_GLOBAL_KV_Q8=k8v4`（40 SWA 保 F16，8 全局 `K=Q8_0, V=Q4_0`）；
- 为 `fattn-mma-f16` / `fattn-tile` / `fattn-ink2-q8` 补充 `block_q4_0` 寄存器向量化 `V` 加载器（32 字节/块仅 18 字节，含 1 个 `half` scale + 16 字节 4-bit nibbles），并在 `fattn.cu` 保持 `to_fp16` 临时缓冲清零。

---

## 七、验证计划（Verification Plan）

### 自动化单测与数值校验（每完成一个 Component 必跑）
1. **双架构 0 警告编译**：
   ```bash
   cmake --build <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual -j 12 --target llama-server llama-bench llama-perplexity test-backend-ops
   ```
2. **双卡算子正确性回归（新增 `implicit_causal`、`K=Q8_0/V=Q4_0`、`split-key` 用例）**：
   ```bash
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops -b ROCm1 -o FLASH_ATTN_EXT_BANDED
   ```
3. **双卡单算子微基准（验证 `GB/s` 与 `TFLOPS` 达标）**：
   ```bash
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT_BANDED
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED
   ```
4. **融合算子精度校验**：`GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_VERIFY=1` 全模式最大 NMSE `< 1e-11`。

### 端到端实流与质量验收（人工核验标准）
1. **64k / 128k / 256k 实流压测**（分别覆盖 `lbf16-Q8_0` 与 `lbf16-UD-Q4_K_M`）：
   - 7900 XT 全程峰值 VRAM **`≤ 19.0 GiB`**（按 PCI BDF `0f:00.0` 每秒采样）；
   - 60k / 120k / 235k 50% 深度大海捞针（`ZEPHYR-7749-LAUREL`）**100% 精确命中**，且输出正常无坍缩；
   - `K8V4` 方案额外通过 `llama-perplexity --kl-divergence` 与 F16/Q8_0 KV 对照，确认 KL 散度与 Top-1 保持率无明显退化。
2. **现场恢复**：每轮测试后确认双卡显存回归空闲基线（MI50 ~10 MiB / 7900 XT ~58 MiB），无残留进程。
