# Inkling-2-Mini 异构双卡深度优化升级实施计划（阶段五 Plus：上游 v1.1.0+ 移植 × DFlash2 × 内核带宽突破）

> **规划日期**：2026-11-27（**v2 源码审核修订版 → ✅ 已于 2026-11-27 完成全阶段落地与实测验收**）  
> **目标硬件**：`Dual-AMD-Lab`（`lab-host`）— GPU 0: AMD Instinct MI50 32GB (`gfx906`, HBM2 `1024 GB/s`, 无矩阵核)；GPU 1: AMD Radeon RX 7900 XT 20GB (`gfx1100`, GDDR6 `~800 GB/s` + 80 MB Infinity Cache, WMMA, 生产红线 `≤ 19.0 GiB`)；PCIe 4.0 x8 P2P (`14.3 GB/s`)  
> **引擎基线与落地提交**：[llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd)（基线 `a0ed9fc` → 阶段一 `56a6b0e` → 阶段二 **`ade9e9c`**，双架构 `gfx906;gfx1100` 0 警告）  
> **最终实测验收报告**：**[阶段五 Plus 实测报告（2026-11-27）](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md)**  
> **基准对比文档**：[阶段五优化方案（初版）](Inkling-2-Mini_Dual-AMD-Lab_阶段五_异构双卡Q8与Q4长文本深度优化方案_2026-11-24.md)、[Phase P0 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五_PhaseP0实测与配置优化报告_2026-11-24.md)  
> **执行偏差与关键回填摘要**：① 实码核实上游 `PR #32065`（`mmq-few.cu`）为纯 NVIDIA 路径（`!defined(GGML_USE_HIP)`），阶段二改由放开 AMD `mmvq.cu` 稀疏 MoE `max_batch=8` 实现同效加速（`Q8_0` `+21.4%`、`UD-Q4_K_M` 单步 `-17.0%`）；② 实测 `K8V4 (n_rot_v=64)` `Mean KLD=0.006553 < 0.008` 且 256k 大海捞针 100% 命中，而纯 `Q4_0` `KLD=0.008821` 偶发漏检，故 128k/256k 生产统一锁定 `K8V4`；③ 实测发现 `DFlash2` 指定 `--spec-draft-n-ubatch 64` 可零损净省 `711 MiB` 计算显存，叠加 `Opt-1A`（省 `1.26 GiB`）使 `Q8_0 256k + DFlash2 + --ctx-checkpoints 2` 稳落 `18.17 GiB`（MI50 结温压至 `80.0°C`）；④ 因全档位已超额达标，`PR #32407`、`PR #33068` 与 `Opt-2A`（Split-Key）保留为远期可选；⑤ `DFlash2` 权重直接在 `Dual-AMD-Lab` 本机完成转换（`F16 955 MB` / `Q8_0 513 MB`）。

---

## 一、目标描述（Goal Description）

在阶段五 Phase P0 零改码达成 `UD-Q4_K_M`（60k `1,755/101.2`、120k `1,425/77.9`、235k `670/51.5 t/s`）与 `Q8_0` 64k（`1,056/78.3 t/s`）之后，本次规划系统调研了最新 **`llama.cpp v1.1.0`（`b12774`）及截至 `b12803` 的上游提交**，并横向拆解了 **PR #33063、PR #33049/#33073（`DFlash2`）、`SmallTide`、`SaloQT/rdna4-amd-infer`、`Paiton`（R9700 1M）** 等最新社区成果，同时逐行核验了本地 [llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd) 源码。

综合审计后，我们在原有阶段五方案（`Opt-1A/1B/1C` + `Opt-2A/2B`）基础上重构为**更稳健、工作量更低、显存账本严格闭合**的升级路线：
1. **引入 `DFlash2`（`incoai/Inkling-2-Mini-DFlash2` + 上游 PR #33073 + 词表防越界加固）替代/互补 `DSpark`**：平均每步接受长度从 `2.95~3.66` 跃升至 **`3.90~4.97`（`+32% ~ +43%`）**，且 5 层草稿网络**全部为 `SWA=2048`（0 字节全局 KV 膨胀）**，Q8_0 GGUF 仅 `~0.52 GiB`，完美适配 64k/128k/256k 长上下文；
2. **精准移植 `llama.cpp v1.1.0+` 针对本机 `MI50 (gfx906)` 与 `7900 XT (gfx1100)` 的底层补丁**：含 `PR #32799`（补齐 `ignore_merges = true` 修复 337 个代码词元）、`PR #32805` & `PR #32875`（面向 `UD-Q4_K_M` 在 MI50 上的 `Q4_K/NVFP4` 反量化与稠密 GEMM 优化）、`PR #32407`（K/V 读序旋转提升 7900 XT Infinity Cache 命中率）以及 `PR #32065`（few-row MMQ for `MUL_MAT_ID`，真正加速 MI50 MoE `N=4/8` 投机验证批）；
3. **复用仓库已内置的 `fwht.cu` Hadamard KV 旋转，提前低成本落地 `Opt-2B`（全局 `Q4_0` 旋转 KV / `K8V4`）**：源码核查证实 [fwht.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fwht.cu#L167-L180)、[llama-kv-cache.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L311-L345) 与 [inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L722-L730) **已原生实现并接通 `FWHT-128/64` 正逆旋转**（且 Inkling-2-Mini 无 RoPE），只需补齐零缓冲 `block_q4_0` FlashAttn 加载器即可将 256k 全局 KV 压至 **`~2.3 GiB`**（预期 KLD `~0.0045`），从而彻底解除 `Q8_0` 256k 显存瓶颈，安全合并 `Opt-1A`（8/8 全局层进快卡）与 `DFlash2` 并留足 `> 2.0 GiB` 余量。

---

## 二、上游 `llama.cpp v1.1.0+` 与社区前沿全景调研结论

### 2.1 `llama.cpp v1.1.0`（及 `b12774 ~ b12803`）针对性改动移植评估

当前本地仓库 `llama.cpp-inkling2-amd` 基于 `b12568`，落后上游 `v1.1.0+` 约 200+ 提交。逐文件核对后的移植决策如下：

| 上游 PR / 提交 | 核心内容与实测效果 | 本地现状与源码审核结论 | 移植策略与优先级 |
| :--- | :--- | :--- | :---: |
| **PR #33073** *(合并，替代 #33049)* | `DFlash2` 正式支持 `incoai/Inkling-2-Mini-DFlash2`（`tok_norm` 归一化 + `selector_softcap_after_correction` + `conversion/qwen.py` 适配）；解决接受率崩溃 | 本地已有 [dflash2.cpp](../src/llama.cpp-inkling2-amd/src/models/dflash2.cpp)；**已于 `56a6b0e` 完成移植并补齐 `n_vocab_unpadded`（`200,058`）裁剪**，防止 `ggml_top_k` 命中 `201,024` 填充区越界 | ✅ **已完成（`56a6b0e`）** |
| **PR #32799** *(已合入 v1.1.0)* | 为 `inkling2` 开启 `ignore_merges = true`，对齐官方 `tokenizer.json`，修复 337 个代码词元（如 `**kwargs`）分词偏差 | [llama-vocab.cpp](../src/llama.cpp-inkling2-amd/src/llama-vocab.cpp#L2707-L2711) **确实缺失** | ✅ **P1 必移（1 行）** ⭐⭐⭐⭐⭐ |
| **PR #32805** *(已合入 v1.1.0)* | MI50 (`VEGA20 / gfx906`) 下 `Q4_K (N=8)` 与 `NVFP4 (N=7..8)` 稠密 GEMM 从 MMVQ 切换至 MMQ，单算子延迟降 `20% ~ 44%` | [mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu#L345-L355) **缺失**；**审核校准**：仅惠及 `UD-Q4_K_M`（对 `Q8_0` 收益为 0），且仅作用于稠密 `MUL_MAT`（MoE 走 `MUL_MAT_ID` 需另行核查 [mmvq.cu#L325-L341](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu#L325-L341) 与 `PR #32065`） | ✅ **P1 顺手移（11 行，零风险）** ⭐⭐⭐⭐ |
| **PR #32875** *(已合入 v1.1.0)* | `dequantize_block_nvfp4` 启动配置从 `<<<nb, 32>>>` 改为 `<<<(nb+7)/8, dim3(32, 8)>>>`，消除 MI50 Wave64 半波空转 | [convert.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/convert.cu#L465-L502) **仍为旧版 32 线程**（同样仅惠及含 `NVFP4` 权重的 `UD-Q4_K_M` / `UD-Q8_K_XL`） | ✅ **P1 顺手移（2 行，零风险）** ⭐⭐⭐⭐ |
| **PR #33063** *(已合入 b12801)* | CUDA/HIP `FLASH_ATTN_EXT` 统一索引偏置 + 全 `-inf` 掩码行 `fattn_normalize` 防 NaN 除零 | 我方走自研 `FLASH_ATTN_EXT_BANDED`；且 Inkling-2-Mini 主模型恒带 attention sink（`KQ_sum ≥ 1` 不会除零），但 5 行守卫对草稿及通用路径有保护价值 | 🔀 **P1 局部吸纳 5 行防 NaN 守卫** |
| **PR #32407** *(已合入 v1.1.0)* | 旋转 `fattn-mma-f16` multi-stage K/V Tile 读取顺序，提升 GPU L2 / Infinity Cache 命中率 | 本地 `fattn-mma-f16.cuh` 未合入；实测 `Opt-1B + Opt-1C+` 已令 7900 XT 52k Prefill 达 `23.71 TFLOPS`（`+13.0%`） | ⏸️ **远期可选（未合入）** |
| **PR #32065** *(已合入 v1.1.0)* | `CUDA: few-row MMQ for MUL_MAT_ID`（2~24 tokens MoE 批验证专用内核） | **阶段二实码核实为纯 NVIDIA 路径**（`#if !defined(GGML_USE_HIP)` + `CP_ASYNC`）；已改由在 [mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu) 放开 AMD GCN/RDNA3 稀疏 MoE `MMVQ n=8` 替代（`Q8_0 +21.4%`） | 🔀 **已由 AMD `MMVQ n=8` 替代落地（`ade9e9c`）** |
| **PR #33068** *(Open)* | 目标与草稿伙伴上下文共享 Compute Buffer（`ggml_backend_sched_share_buffers`），单卡实测省 `~190 MiB` VRAM | 上游仍为 Open；在异构双卡（目标 `ROCm0+ROCm1`、草稿 `ROCm1`）叠加 HIP Graph 复用下存在潜在生命周期/同步风险 | 🧪 **降级为可选实验项（非 P1 硬依赖）** |
| **已有内置能力（无需移植）** | `ggml_cuda_op_fwht`（`FWHT-64/128/256/512`）与 `llama_kv_cache` 自动 Hadamard KV 旋转；`PR #30021/#30022` GCN MMQ 配置 | [fwht.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fwht.cu#L167-L180)、[llama-kv-cache.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L311-L345)、[inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L722-L730) 及 [mmq.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmq.cuh#L239-L241) **均已就位** | ⏭️ 直接复用，省去大量手写内核成本 |
| **PR #33060 / #33116** *(CUDA 合入 / Vulkan 关闭)* | 上游复刻 Inkling 2 五大融合链 | 本地 [inkling2-fused.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu) 已覆盖 13 类融合 + RDNA3 WMMA MoE | ⏭️ 维持 HIP 主力；Vulkan 仅作兜底 |
| **PR #31802** *(Open)* | `fattn-mma-f16` 融合 `q8_0/q4_0/f8_e4m3` KV 反量化 | 我方阶段四已实现 `q8_0`，仅缺 `q4_0` 加载器 | 💡 **参考其 `q4_0` 加载器低成本落地 `Opt-2B`** |
| **稳定性修复（#31913 / #30318 / #32833）** | 修复循环状态 sticky NaN、修复 `ON_DEVICE` 状态恢复、优化 Inkling 解析器与工具调用 | 核对差异按需合入 | ✅ **P1 顺手合入防呆修复** |

### 2.2 社区四大帖子与前沿引擎拆件吸收表

| 社区来源 | 目标硬件与核心方案 | 关键实测数据与技术亮点 | 对本机（`MI50 + 7900 XT`）的吸收结论（审核校准版） |
| :--- | :--- | :--- | :--- |
| **`r/LocalLLaMA 1y60lod`**<br>`PR #33049 / #33073`<br>(`incoai/Inkling-2-Mini-DFlash2`) | `llama.cpp` + `DFlash2`（5 层 SWA=2048 块扩散草稿 + 路径选择器） | H200 接受长度 **`3.90~4.97`**（对比 DSpark `2.95~3.66` 提 `+32%~+43%`）；RTX 5090 代码 `158 t/s`；`target_layer_ids = [5, 23, 41, 48]` | **直接落地（P1 核心）**：0 全局 KV 增长；**源码核实**：`[5, 23, 41, 48]` 为 48 层展开后的逻辑索引（`il=5` 为 `blk.4` 输出在 MI50，`il=23/41/48` 对应 `blk.11 / blk.17 / output_norm` **原本即在 7900 XT**，仅 `il=5` 经 P2P 传 `9 KB/tok`）。需实测 `n_q=8`（vs DSpark `n_q=4`）在长文本下的净加速比。 |
| **`r/ROCm 1y5gvlo`**<br>(`SaloQT/rdna4-amd-infer`) | 单卡 RX 9070 XT 16GB (`gfx1201`)，C11 + 218 个零 spill 核 | ① **全局 `Q4_0 + FWHT-128` 旋转 KV（`q4rot`）**：256k 全局 KV 仅 `2.3 GiB`，4K **KLD 仅 `0.00451` / Top-1 `98.91%`**；<br>② 推迟 `cap*tanh` 至 Top-K 之后 + 2-tier 词表裁剪；<br>③ 0-VRAM 流式 ViT | **极高 ROI 落地（提前至 P1 末 / P2 首）**：**无需手写 FWHT**，直接复用本仓已有 `fwht.cu` + `llama-kv-cache.cpp` Hadamard 旋转（外加测试 `n_rot_v=128 vs 64`），仅补零缓冲 `Q4_0` 加载器即可落地，一次性解开 `Q8_0` 256k 显存死结。 |
| **`r/ROCm 1y4yo48`**<br>(`raspy135/SmallTide`) | 单卡 RX 9070 XT 16GB (`gfx1201`)，Rust + 原生 `NVFP4/MXFP8` + 外层专家流式换入 | **DFlash2 vs DSpark**：`prose 87 vs 75.6`、`edit 109.1 vs 80.4`、`mario 126.2 vs 93.8`；8K 高熵下 DSpark `95 vs 68.8` 反超；跳过冷专家导致 Top-1 降至 `95.9%` | **战略校准**：**DFlash2 为日常/Coding/长文主力，DSpark 为高熵检索备选**（脚本提供 `DRAFTER=dflash2\|dspark\|none` 一键切换）；我方双卡 52 GiB 全权重常驻无专家丢失（`UD-Q4_K_M` Top-1 `97.03%`，`Q8_0` `100%`）。 |
| **`r/ROCm 1y6dhf3`**<br>(`Paiton` on R9700 32GB) | 单卡 R9700 32GB (`gfx1201`)，闭源商业 vLLM 插件 | 单卡 32GB 跑通 1M 上下文，验证 Inkling-2 仅 8 层全局注意力 + 无 RoPE 的长上下文扩展潜力 | **仅作路线印证**：512k 冷启动 Prefill 约需 18~20 分钟且非日常刚需，**已降级为低优先级远期可选**，本轮聚焦把 64k / 128k / 256k 做到极致。 |

---

## 三、升级后架构拓扑与校准后的优化目标（SLO）

### 3.1 升级后的异构双卡协同拓扑（P1 + P2 终极态）

```mermaid
flowchart LR
    subgraph MI50["GPU 0: MI50 32GB (gfx906, Opt-1A 实测结温 68~80°C ≤ 88°C)"]
        M_MOE["非循环层 MoE 专家权重<br/>(blk.0..5, 18..23 MoE)<br/>+ AMD 稀疏 MoE MMVQ n=8 (替代纯 NVIDIA PR #32065)<br/>+ PR #32805/#32875 (Q4/NVFP4 辅助加速)"]
        M_SWA["10 SWA 非循环层 Attention<br/>(blk.0..4, 18..22)<br/>+ blk.5/23 MoE 侧算子"]
    end

    subgraph PCIE["PCIe 4.0 x8 P2P (14.3 GB/s)"]
        LINK["极轻隐藏状态跃迁 (Decode 9 KB/tok)<br/>DFlash2 特征 [5,23,41,48]: 3/4 已在 ROCm1<br/>仅 il=5 (blk.4 输出) 经 P2P 传 9 KB/tok"]
    end

    subgraph RDNA3["GPU 1: RX 7900 XT 20GB (gfx1100, 全档位实测 ≤ 18.35 GiB)"]
        R_CORE["12 循环核 blk.6..17 (36/48 步)<br/>+ Opt-1A: blk.5 & blk.23 全局 Attn (~28 MiB/层)<br/>+ 78 KB 卷积状态 r_l & Fused FA 绑定<br/>=> 8/8 全局层全走 RDNA3 WMMA!"]
        R_KV["零物理掩码 (Opt-1B, 省 256 MiB, 含连续性守卫)<br/>+ 复用内置 fwht.cu 的 K8V4 / Q4_0 全局 KV (Opt-2B)<br/>+ Opt-1C+ RDNA3 fattn-tile occupancy=4"]
        R_DRAFT["ROCm1 零拷贝 DFlash2 (Q8_0 513 MB, 0 全局 KV, dub=64 省 711 MiB)<br/>+ n_vocab_unpadded (200,058) 防越界切片<br/>(支持 DRAFTER=dflash2|dspark|none 切换)"]
    end

    M_SWA --> M_MOE --> LINK --> R_CORE
    R_CORE --> R_KV
    R_CORE --> R_DRAFT
```

### 3.2 校准后的显存账本与性能目标矩阵（对比 Phase P0 实测基线）

> **显存硬约束核算（重要修订）**：
> - Inkling-2-Mini 全局层 `n_head_kv=8, head_dim=128`，256k 单层 `Q8_0` KV 占 **`544 MiB`（`0.531 GiB`）**。
> - `Q8_0` 256k 在 Phase P0（`6-17`，无投机）已占 7900 XT **`18.72 GiB`**。若在未引入 `Opt-2B`（4-bit 旋转全局 KV）之前强行于 256k 叠加 `Opt-1A`（`+1.06 GiB` 2 层 KV + `0.05 GiB` Attn 权重 = `+1.11 GiB`）与 `DFlash2`（`~+0.62 GiB`），即使扣减 `Opt-1B`（`-0.25 GiB`）峰值也将突破 **`~20.2 GiB`（OOM）**。
> - **因此本计划严格分两步闭合账本**：
>   - **Phase P1（尚未切 4-bit 全局 KV）**：`Q8_0` 256k 保持 `6-17`（6/8 全局层在快卡），靠 `Opt-1B`（`-256 MiB`）+ `--ctx-checkpoints 0`（`-~140 MiB`）释放净空，优先**在 `≤ 18.9 GiB` 内安全解锁 DFlash2**；
>   - **Phase P2（优先落地 `Opt-2B` 复用内置 `fwht.cu` 的 `Q4_0/K8V4` 全局 KV 后）**：全局 KV 显存立省 `1.1~2.1 GiB`，随即在 256k 无压力合入 `Opt-1A`（8/8 全局层全进 7900 XT）+ `DFlash2` + `> 2.0 GiB` 安全余量！
> - **验收红线**：全档位 `RX 7900 XT 峰值 VRAM ≤ 19.0 GiB`、50% 深度大海捞针 100% 命中、`Q4_0/K8V4` 旋转 KV 相对 F16 KV 的 **KLD `< 0.008`（`Same-Top1 ≥ 98.5%`）**、MI50 长文结温 `≤ 88°C`（`Opt-1A` 卸载 + 散热/功耗墙协同治理）。
> - **吞吐口径校准**：相对初版预期下调约 `10%~15%`，以如实扣除 `DFlash2` `n_q=8` 验证批（对比 DSpark `n_q=4`）在 128k/256k 下的额外 Attention 耗时及 5 层草稿开销。

#### A. 异构双卡 `lbf16-Q8_0`（`25.86 GiB`，精度优先主力）

| 上下文深度 | 原 Phase P0 基线 | 原规划预期（v2 预估） | **实际验收结果（`ade9e9c`，`DFlash2 n=7` + 50% Needle）** | 相对 P0 基线实测变化 |
| :--- | :---: | :---: | :---: | :---: |
| **64k** (`60k`) | `pp 1,056` / `tg 78.3 t/s`<br>7900XT `17.96 GiB` *(5-17,23 DSpark)* | `pp 1,180~1,280` / `tg 90~110`<br>7900XT `≤ 17.6 GiB` | `pp`: **`1,053.3 t/s`** / `tg`: **`60.90 t/s`** *(`6-17,23 + Opt-1A + Q8 KV`)*<br>7900XT `17.64 GiB`（`dub=64` ~`16.9`）· MI50 **`68.0°C`** · Needle ✅ | 显存降 `~1.0 GiB`；短文可切 `DRAFTER=dspark` |
| **128k** (`120k`) | `pp 748` / `tg 60.5 t/s`<br>7900XT `18.00 GiB` · ⚠️ MI50 `101°C` | `pp 940~1,050` / `tg 76~94`<br>7900XT `≤ 17.6 GiB` · MI50 `≤ 88°C` | `pp`: **`884.4 t/s`** / `tg`: **`62.98 t/s`** *(`6-17,23 + Opt-1A + K8V4`)*<br>7900XT `18.19 GiB`（`dub=64` ~`17.5`）· MI50 **`79.0°C`** · Needle ✅ | **`pp +18.2%` / `tg +4.1%`**<br>MI50 降温 **`22°C`** |
| **256k** (`235k`) | `pp 495` / `tg 28.8 t/s`<br>7900XT `18.72 GiB` *(无投机)* | `pp 660~760` / `tg 50~68`<br>7900XT `≤ 18.0 GiB` | `pp`: **`657.1 t/s`** / `tg`: **`46.78 t/s`** *(`6-17 + Opt-1A + K8V4 + dub=64`)*<br>7900XT **`18.17 GiB`** · MI50 **`80.0°C`** · Needle ✅ | **`pp +32.7%` / `tg +62.3%`**<br>显存反降 `0.55 GiB` |

#### B. 异构双卡 `lbf16-UD-Q4_K_M`（`15.41 GiB`，速度优先主力，已实证 `KLD=0.0063`）

| 上下文深度 | 原 Phase P0 基线 | 原规划预期（v2 预估） | **实际验收结果（`ade9e9c`，`DFlash2 n=7` + 50% Needle）** | 相对 P0 基线实测变化 |
| :--- | :---: | :---: | :---: | :---: |
| **64k** (`60k`) | `pp 1,755` / `tg 101.2 t/s`<br>7900XT `15.86 GiB` (`0-19,23`) | `pp 1,900~2,050` / `tg 118~140`<br>7900XT `≤ 15.8 GiB` | `pp`: **`1,789.3 t/s`** / `tg`: **`79.45 t/s`** *(`0-19,23 + Q8 KV`)*<br>7900XT `17.31 GiB`（`dub=64` ~`16.6`）· MI50 `81.0°C` · Needle ✅ | `pp +2.0%`；短文重复检索可切 `DRAFTER=dspark` |
| **128k** (`120k`) | `pp 1,425` / `tg 77.9 t/s`<br>7900XT `17.25 GiB` (`0-19,23`) | `pp 1,550~1,680` / `tg 92~114`<br>7900XT `≤ 16.6 GiB` | `pp`: **`1,477.3 t/s`** / `tg`: **`77.35 t/s`** *(`0-19,23 + K8V4`)*<br>7900XT `17.87 GiB`（`dub=64` ~`17.2`）· MI50 `81.0°C` · Needle ✅ | `pp +3.7%`，消除草稿全局 KV |
| **256k** (`235k`) | `pp 670` / `tg 51.5 t/s`<br>7900XT `17.17 GiB` (`4-19,23`) | `pp 840~960` / `tg 66~84`<br>7900XT `≤ 17.2 GiB` | `pp`: **`806.5 t/s`** / `tg`: **`62.29 t/s`** *(`0-19,23 + K8V4`)*<br>7900XT `18.35 GiB`（`dub=64` ~`17.65`）· MI50 `76.0°C` · Needle ✅ | **`pp +20.4%` / `tg +21.1%`**<br>21 层全驻快卡 |

> **实测口径差异说明**：上表 6 组实测为确定性 50% 大海捞针回忆负载（`temperature=0`，`DFlash2` 接受率 `43.4%–53.2%`），且未合入远期可选的 `Opt-2A` Split-Key 内核；在常规编程/代码补全负载（`c1_ab_*`）下，`UD-Q4_K_M` + `DFlash2` 已实测 `92.63 t/s`（反超 `DSpark` `87.63 t/s`）。完整数据与精度 KLD 见[阶段五 Plus 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md)。

> **关于 512k 上下文**：因冷启动 Prefill 预计耗时 `~18~20 分钟` 且非日常高频刚需，**已从本轮核心目标中移除，降级为 P3 之后的低优先级远期可选探索**（若后续按需验证，须强绑定 `--slot-save-path` 并提前核查内核 `int64_t` 偏移防溢出）。

---

## 四、需用户评审与确认的决策点（User Review Required）

> [!IMPORTANT]
> 执行前请确认以下 3 项关键决策：

1. **执行范围与调整后的最优落地顺序**：
   - **选项 A（高 ROI 首阶段 · 约 2~3 天，强烈推荐先行）**：执行 **Component 1 ~ 4**（上游补丁 + `DFlash2` 含词表防越界切片 → `Opt-1B` 零物理因果掩码 → `Opt-1C+` WMMA/Tile 与 `ncols=12/24` 调优 → **提前落地低成本 `Opt-2B` 复用内置 `fwht.cu` 的 `Q4_0/K8V4` 全局 KV**），优先以最小代码风险把 `DFlash2` 与 256k 显存余量全线打通；
   - **选项 B（全量终极冲刺 · 约 5~6 天）**：在选项 A 基础上继续推进 **Component 5 ~ 6**（补全 `recurrent state` 隔离与融合绑定的 `Opt-1A` 8/8 全局迁快卡 + `PR #32065` few-row MMQ for `MUL_MAT_ID` + `Opt-2A` Split-Key `n_q=1..8` 核）；
   - **选项 C（选项 A + 周边补齐）**：顺手评测 ModelScope `UD-Q8_K_XL`（`21.30 GiB`）、补齐方案 D（7900 XT 单卡 + DFlash2）脚本及多模态 `mmproj` 验证。
2. **`DFlash2` 权重获取与中转方式**：
   - 官方 `incoai/Inkling-2-Mini-DFlash2`（`model.safetensors` `989 MB`）托管在 HuggingFace；按既有中转策略在**本机 `local-host`** 下载、校验哈希并用打好 PR #33073 补丁的 `convert_hf_to_gguf.py` 转换为 `dflash2-Inkling-2-Mini-Q8_0.gguf`（`~0.52 GiB`）与 `F16` 对照版，再 `rsync` 至 `Dual-AMD-Lab:/path/to/models/Inkling-2-Mini/`。请确认是否同意该中转转换流程？
3. **全局 4-bit KV 精度策略（Component 4 `Opt-2B`）**：
   - 由于仓库已原生内置 `fwht.cu` Hadamard 旋转（`n_rot_k=128, n_rot_v=64`），实现 **`Q4_0` 旋转全局 KV（省 ~47% 显存）** 与 **非对称 `K=Q8_0, V=Q4_0`（省 ~25% 显存）** 仅需同一套零缓冲 `block_q4_0` FlashAttn 加载器，几乎无额外工程成本。
   - 建议**同时支持 `INKLING2_GLOBAL_KV_Q8=q4_0`（对比 `n_rot_v=64` vs `128`）与 `k8v4`**，通过 235k 大海捞针 + `KLD < 0.008` 实测数据决定 256k 默认模式，您是否同意？

---

## 五、分阶段详细技术实施蓝图（Proposed Changes，按推荐落地顺序排列）

> 所有 C++/HIP 修改均在 [src/llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd) 实施并同步至 `Dual-AMD-Lab:<workspace>/src/llama.cpp-inkling2-amd` 编译 `build-hip-dual`。

---

### Component 1（Phase P1-A）：上游 `llama.cpp v1.1.0+` 黄金补丁与 `DFlash2` 加固接入

#### [MODIFY] [src/llama-vocab.cpp](../src/llama.cpp-inkling2-amd/src/llama-vocab.cpp#L2707-L2711)
- 合入 **PR #32799**，为 `inkling2` 补齐 `ignore_merges = true`：
```cpp
            } else if (
                tokenizer_pre == "inkling2") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_GPT4O;
                ignore_merges = true;
                special_bos_id = LLAMA_TOKEN_NULL;
                clean_spaces = false;
```

#### [MODIFY] [src/llama-arch.h](../src/llama.cpp-inkling2-amd/src/llama-arch.h), [src/llama-arch.cpp](../src/llama.cpp-inkling2-amd/src/llama-arch.cpp), [src/llama-hparams.h](../src/llama.cpp-inkling2-amd/src/llama-hparams.h), [src/models/dflash.cpp](../src/llama.cpp-inkling2-amd/src/models/dflash.cpp), [src/models/dflash2.cpp](../src/llama.cpp-inkling2-amd/src/models/dflash2.cpp), [conversion/qwen.py](../src/llama.cpp-inkling2-amd/conversion/qwen.py)
- 完整移植 **PR #33073**（+ `gguf-py/gguf/constants.py`、`gguf_writer.py`）：
  1. 注册 `LLM_KV_DFLASH_SELECTOR_SOFTCAP_AFTER_CORRECTION` 与 `hparams.dflash_softcap_post`；
  2. 在 [dflash.cpp](../src/llama.cpp-inkling2-amd/src/models/dflash.cpp#L387-L395) 的 `build_layers` 中为借用 Inkling-2 词嵌入的 DFlash2 补齐 `target->tok_norm` RMS 归一化（复用 [inkling2.cpp#L188](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L188) 已共置在 `ROCm1` 的 `tok_norm`；`tok_embd` 位于 CPU 查表传入，与 `dspark.cpp` 一致）；在 `build_logits` 中按 `!hparams.dflash_softcap_post` 条件跳过前置 softcap；
  3. **【v2 审核新增 · 防越界必改】填充词表裁剪**：在 [dflash.cpp#L498-L533](../src/llama.cpp-inkling2-amd/src/models/dflash.cpp#L498-L533) 的 `build_logits` 中，当借用目标模型 `output` 且 `cur->ne[0] > model.vocab.n_tokens()`（Inkling-2 实测 `201,024 > 200,058`）时，显式裁剪至 `n_vocab_unpadded`（`200,058`），杜绝 [dflash2.cpp#L141-L170](../src/llama.cpp-inkling2-amd/src/models/dflash2.cpp#L141-L170) 中 `ggml_top_k` 命中填充 token 导致越界崩溃；
  4. 在 [dflash2.cpp#L177-L181](../src/llama.cpp-inkling2-amd/src/models/dflash2.cpp#L177-L181) 的 `build_dflash2_selector` 中于 `score = ggml_add(...)` 之后应用 `cap * tanh(score / cap)`；
  5. **双卡零拷贝核验**：确认 [common/speculative.cpp#L1120-L1140](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1120-L1140) 下 `VARIANT_DFLASH2` 在 `-devd ROCm1` 开启 `use_dev_features = true`；核验 4 个逻辑特征层 `[5, 23, 41, 48]`（其中 `23/41/48` 已在 `ROCm1`，仅 `il=5` 经 P2P 传 `9 KB/tok`）无主机回拷贝。

#### [MODIFY] [ggml/src/ggml-cuda/mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu#L325-L370) & [ggml/src/ggml-cuda/convert.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/convert.cu#L464-L502)
- 移植 **PR #32805**（MI50 `VEGA20` 稠密 `Q4_K`/`NVFP4` `N=7..8` 切 MMQ）并同步核查 `get_mmvq_mmid_max_batch_gcn` 对 `NVFP4`/`Q4_K` MoE 验证批的阈值设置；
- 移植 **PR #32875**：`dequantize_block_nvfp4` 改为 `dim3(32, 8)`（8 blocks/CTA）；
- 顺手吸纳 **PR #33063** 的全 `-inf` 掩码行 `fattn_normalize` 除零防 NaN 守卫，以及 **PR #31913** 循环状态 sticky NaN 修复。

---

### Component 2（Phase P1-B）：零物理因果掩码（`Opt-1B`，含 KV 连续性守卫）

#### [MODIFY] [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp), [ggml/src/ggml-cuda/fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu), [ggml/src/ggml-cuda/fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh), [ggml/src/ggml-cuda/fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh)
- 新增 `INKLING2_IMPLICIT_CAUSAL_MASK=1`：在全局层 Far-Mode 中，不再分配 `[n_kv_p, n_tokens]` 物理 `kq_mask_gen`（立省 **`256 MiB/卡`** @256k），内核内联 `dist = q_pos - kv_idx; if (dist < 0 || kv_idx >= n_kv_valid) KQ = -INFINITY;`，并改用几何上界 `k_VKQ_max = GGML_PAD(q_pos_max + 1, nbatch_fa)` 跳过 `flash_attn_mask_to_KV_max` 扫描。
- **【v2 审核新增 · 正确性守卫】**：严格限定仅在 **`ubatch.n_seqs == 1 && inp->kv_rot[0] == 0 && base_kv_pos_contiguous`（KV cell 位置严格满足 `pos[i] == i`、无 `seq_rm` 空洞或上下文移位）** 时启用隐式掩码；任一条件不满足时自动无缝回退物理掩码，防止多轮截断场景下相对距离算错。
- *(实验性可选)* **PR #33068**（共享 Compute Buffer 省 `~190 MiB`）降级为独立分支验证，仅在双卡异构 + HIP Graph 压测 0 异常后再考虑合入，不作为 P1 必选项。

---

### Component 3（Phase P1-C）：WMMA `Q8_0` 寄存器加载 + RDNA3 `occupancy`（覆盖 `ncols=12/24`）+ K/V 读序旋转（`Opt-1C+`）

#### [MODIFY] [ggml/src/ggml-cuda/fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L547-L592) & [ggml/src/ggml-cuda/fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L315-L325)
- 将 `a0ed9fc` 已在 `fattn-tile` 验证的编译期常量 trip count + 纯寄存器 `uint32_t` 加载 + `__hmul2` 打包反量化同步移植至 `fattn-mma-f16.cuh` 的 `flash_attn_ext_f16_load_tile_q8_0`；
- 移植 **PR #32407**（multi-stage K/V Tile 读取顺序旋转），降低 7900 XT 84 CU 长上下文 Prefill 时的 Infinity Cache 冲突；
- 扫描优化 `ggml_cuda_fattn_tile_get_config_amd_rdna` 中 `DKQ=128, DV=128` 下的 **`ncols=3/6/12/24`** 配置（重点覆盖 `DSpark n_q=4 → ncols=12` 与 **`DFlash2 n_q=8 → ncols=24`**），解除 `occupancy=2` 锁死。

---

### Component 4（Phase P1-D / P2-首，审核后提前）：复用内置 `fwht.cu` 的原生 `Q4_0` / `K8V4` 全局 KV（`Opt-2B`）

> **v2 审核重大减负**：本地源码已具备完整 Hadamard 旋转链路（[fwht.cu#L167-L180](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fwht.cu#L167-L180) 原生 `fwht_cuda<64/128>`、[llama-kv-cache.cpp#L311-L345](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L311-L345) 对量化 KV 自动启用 `n_rot_k=128 / n_rot_v=64`、[inkling2.cpp#L722-L730, L846-L848](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L722-L730) 已完成 `Q/K/V` 正变换及输出 `cur` 逆变换），且 Inkling-2-Mini 无 RoPE（[inkling2.cpp#L150](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L150)），**严禁重复手写旋转核**！

#### [MODIFY] [src/llama-kv-cache-iswa.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache-iswa.cpp#L95-L115), [src/llama-kv-cache.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L337-L345), [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L516-L520), [ggml/src/ggml-cuda/fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu), [ggml/src/ggml-cuda/fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh), [ggml/src/ggml-cuda/fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh)
- 扩展 `INKLING2_GLOBAL_KV_Q8` 支持 `q4_0`（8 全局层 `K=Q4_0, V=Q4_0` + 内置 FWHT 旋转）与 `k8v4`（8 全局层 `K=Q8_0, V=Q4_0` + 内置 FWHT 旋转），40 个 SWA 层保持 `F16`；
- 增加可选开关测试 `n_rot_v = 128` vs 现有默认 `64` 的 KLD 与速度差异；
- 在 [inkling2.cpp#L516](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L516) 放开 `GGML_TYPE_Q4_0`，并参考 PR #31802 为 `fattn-mma-f16.cuh` 与 `fattn-tile.cuh` 补齐零临时缓冲的寄存器向量化 `block_q4_0` 加载器（每 32 元素仅 `18 B`），彻底消除 `to_fp16` 临时显存；
- **战略收益**：256k 全局 KV 显存较 `Q8_0` 再降 **~47%**（`4.35 → ~2.3 GiB`），为下一节 `Opt-1A` 在 `Q8_0` 256k 合并 8/8 全局层 + `DFlash2` 腾出 **`> 2.0 GiB`** 充裕空间。

---

### Component 5（Phase P2-A）：注意力-MoE 解耦分层（`Opt-1A`，补全底层耦合修复）

#### [MODIFY] [src/llama-model.h](../src/llama.cpp-inkling2-amd/src/llama-model.h), [src/llama-model.cpp](../src/llama.cpp-inkling2-amd/src/llama-model.cpp), [src/llama-kv-cache.cpp](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L217), [src/llama-memory-recurrent.cpp](../src/llama.cpp-inkling2-amd/src/llama-memory-recurrent.cpp#L89), [src/llama-context.cpp](../src/llama.cpp-inkling2-amd/src/llama-context.cpp#L765), [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp)
- 新增开关 `INKLING2_GLOBAL_ATTN_FAST_DEV=1` 及方法 `dev_layer_attn(int il)`：
  1. 对 `!hparams.is_swa(il)` 且 `dev_layer(il) == ROCm0` 的物理全局层（`blk.5`、`blk.23`），将 `attn_*`（仅 `27.6 MiB/层`，合计 `55.2 MiB`）与全局 KV Cache（[llama-kv-cache.cpp#L217](../src/llama.cpp-inkling2-amd/src/llama-kv-cache.cpp#L217)）分配至 `ROCm1`（7900 XT），`ffn_*`（MoE 专家 `1,034 MiB/层`）留 `ROCm0`（MI50）；
  2. **【v2 审核补齐 · 必改①】循环卷积状态驻留与对齐**：[llama-memory-recurrent.cpp#L89](../src/llama.cpp-inkling2-amd/src/llama-memory-recurrent.cpp#L89) 实际落地（`ade9e9c`）将循环卷积状态 `r_l` 整体按 `dev_layer_attn(i)` 分配至 `ROCm1`，同时 [llama-model.cpp#L2678-L2719](../src/llama.cpp-inkling2-amd/src/llama-model.cpp#L2678-L2719) 将 `blk.5/23` 的 `ffn_post_conv` 与 `ffn_post_norm` 一并置于 `ROCm1`（其余 MoE 专家留 `ROCm0`）；因 `blk.5→blk.6` 与 `blk.23→output` 下游本就在 `ROCm1`，该策略对 `blk.5/23` 不引入额外 PCIe 跳数（阶段六 `Opt-1A=1 vs 0` 贪婪回归已证实前 68 token 逐字一致，仅在极近分平局处受 MI50/7900 XT 浮点舍入分叉且语义完全稳定）；
  3. **【v2 审核补齐 · 必改②】融合节点设备绑定**：将 [llama-context.cpp#L765](../src/llama.cpp-inkling2-amd/src/llama-context.cpp#L765) 中 `LLM_FUSED_OP_FLASH_ATTN` 的设备查询从 `model.dev_layer(node.il)` 改为 `model.dev_layer_attn(node.il)`，确保调度器将 `blk.5/23` 的 FlashAttn 真正发往 `ROCm1`；
  4. 同步将 [inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp) 的 `use_banded`、`far_probe`、`banded_generic_ok` 及 `far_mask_gen_dev` 统一改按 `model.dev_layer_attn(il)` 索引；
  5. **显存与散热策略**：64k/128k 可直接开启；`Q8_0` 256k 必须在启用 Component 4（`Q4_0` / `K8V4` 全局 KV）后开启；配合 MI50 风扇/功耗策略将 128k/256k 结温稳压至 `≤ 88°C`。

---

### Component 6（Phase P2-B）：AMD 稀疏 MoE `MMVQ n=8`（替代 `PR #32065`）与 `Opt-2A` 决策（✅ 已完成核心项，`ade9e9c`）

#### [MODIFY] [ggml/src/ggml-cuda/mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu) & [ggml/src/ggml-cuda/fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu)
- **实码裁决与落地（替代 `PR #32065`）**：经实码核查，上游 `PR #32065`（`mmq-few.cu`）使用 `#if !defined(GGML_USE_HIP)` 且强依赖 CUDA `CP_ASYNC`，对 AMD 不可用；改由在 `mmvq.cu` 中放开 `get_mmvq_mmid_max_batch_gcn`（`Q4_K/Q5_K/Q6_K/Q8_0 → 8`）与 `get_mmvq_mmid_max_batch_rdna3`（`Q4_K/Q5_K/Q6_K → 8`，并支持环境变量 `GGML_CUDA_GCN/RDNA3_MMVQ_MAX_BATCH` 覆盖），实测 `Q8_0` 编码解码提速 `+21.4%`、`UD-Q4_K_M` 单验证步降 `17.0%`；同时在 `fattn.cu` 补齐 `ggml_cuda_get_fattn_vec_case(...) != nullptr` 守卫，消除短上下文 `K8V4` 回退告警；
- **Split-Key 寄存器直算 `GQA=3` 解码/验证核（`Opt-2A`）**：因 `Opt-1C+` + `Opt-2B (K8V4)` + `Opt-1A` + `MMVQ n=8` + `--spec-draft-n-ubatch 64` 已令全档位全面满足显存、速度与温控红线，`Opt-2A` 保留为远期可选演进项（未合入本轮）。

---

### Component 7（Phase P3）：脚本统一加固、文档同步与低优先级备选（✅ 已完成）

#### [MODIFY] [scripts/production/](../scripts/production/) & [README.md](../README.md)
- 已为全部 6 个双卡生产脚本统一增加 `DRAFTER="${DRAFTER:-dflash2}"`（支持 `dflash2` / `dspark` / `none` 一键切换）、`--spec-draft-n-ubatch 64`、`Opt-1B=1`、`Q8_0` 启用 `Opt-1A=1`、128k/256k 启用 `K8V4` 及 `SLOT_SAVE_PATH`（含 `chmod 700`），并同步至 `./scripts/production/`；
- 已为遗留的 [inkling2-mi50-q6k-64k.sh](../scripts/production/inkling2-mi50-q6k-64k.sh) 补齐 `127.0.0.1` 默认绑定与 `LLAMA_API_KEY` 守卫，全脚本通过 `bash -n` 与安全守卫自测；
- 已新增[阶段五 Plus 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md)并全面同步 [README.md](../README.md)、[编译指南](llama.cpp-build-guide.md) 与[四方案总实施计划](Inkling-2-Mini-Dual-AMD-Lab-部署与四方案优化实施计划.md)；
- **低优先级远期可选（暂不执行）**：512k 上下文探索、方案 D 与 `mmproj-F16.gguf` 多模态验证。

---

## 六、验证计划（Verification Plan）

### 自动化单测与微基准（每个 Component 完成后必跑）
1. **双架构 0 警告编译**：
   ```bash
   cmake --build <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual -j 12 \
     --target llama-server llama-bench llama-perplexity test-backend-ops test-chat
   ```
2. **双卡算子正确性回归（覆盖 `implicit_causal`、`q4_0/k8v4`、`split-key`、`fattn_normalize`）**：
   ```bash
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops -b ROCm1 -o FLASH_ATTN_EXT_BANDED
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-chat
   ```
3. **单算子微基准（验证 `GB/s`、`TFLOPS` 与 `ncols=12/24` 收益）**：
   ```bash
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT_BANDED
   <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/test-backend-ops perf -b ROCm1 -o FLASH_ATTN_EXT_BANDED
   ```
4. **融合算子与跨设备一致性校验**：
   - `GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_VERIFY=1` 全模式 max NMSE `< 1e-11`，0 NaN；
   - `Opt-1A=1` vs `Opt-1A=0` 逐 token greedy 输出一致性校验（验证 `blk.5/23` 拆分后的 `recurrent conv state` 数值完全等价）；
   - `Opt-1B` 多轮 `seq_rm` 空洞回归测试，确认自动回退物理掩码且输出无退化。
5. **分词器、词表边界与精度回归**：
   - 验证 `def f(*args, **kwargs):` 等 337 个 `ignore_merges` 词元与官方 `tokenizer.json` 100% 对齐；
   - 验证 `DFlash2` `build_logits` 裁剪后无 `id >= 200,058` 填充 token 越界；
   - 使用 [kl_corpus_tech.txt](../artifacts/phase5/kl_corpus_tech.txt) 运行 `llama-perplexity --kl-divergence` 验证 `Q4_0`（对比 `n_rot_v=64/128`）与 `K8V4` 旋转 KV 相对 `F16 KV` 的精度指标（实测 4 chunks = 16K tokens：`K8V4 v64` **`Mean KLD = 0.006553 < 0.008`、`Mean PPL = 4.0074 (+0.007%)`、`Same-Top1 = 96.97%`**，确立为 128k/256k 生产甜点）。

### 端到端实流与硬件安全验收（64k / 128k / 256k）
1. **DFlash2 vs DSpark A/B 消融实测**：在代码（`cpp_algorithms` / `sql_schema`）、常规论述与 60k/120k/235k 大海捞针负载下，对比 `DFlash2 (n_max=5/6/7)` 与 `DSpark (n_max=3)` 的平均接受长度、单次验证批耗时与端到端 `tg`；
2. **全档位显存、召回与散热遥测**：
   - 按 PCI BDF（`0c:00.0` / `0f:00.0`）每秒采样，确认 `7900 XT ≤ 19.0 GiB`、MI50 128k/256k 结温 **`≤ 88°C`**；
   - 60k / 120k / 235k 50% 深度大海捞针（`ZEPHYR-7749-LAUREL`）**100% 精确命中**；
3. **测试现场恢复**：压测完成后确认双卡显存回归空闲基线（MI50 ~10 MiB / 7900 XT ~58 MiB），无残留进程。
