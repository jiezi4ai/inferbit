# Dual-AMD-Lab 异构双卡 `Inkling-2-Mini` 阶段六 Phase 6.3：交互态采样向量化、64k 单卡零跳与多租户隔离调优实测报告

> - **报告日期**：2026-11-29
> - **前置基线**：[阶段六 Phase 6.2 实测验收报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.2_投机接受率跃升与解码吞吐深度优化实测报告_2026-11-29.md)（引擎 `01b70db`）
> - **本次引擎提交**：[src/llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd) 分支 `inkling2-amd` 提交 **`4c82aa6`**（3 个核心文件 `+206/-44`，双架构 `gfx906;gfx1100` **0 警告**）
> - **交付脚本与原始日志**：
>   - 已同步 `./scripts/production/`：[inkling2-dual-fp4q8-64k.sh](../scripts/production/inkling2-dual-fp4q8-64k.sh)（默认单卡零跳）、[128k](../scripts/production/inkling2-dual-fp4q8-128k.sh)、[256k](../scripts/production/inkling2-dual-fp4q8-256k.sh)
>   - 基准脚本与原始日志：[p63_bench.sh](../scripts/benchmarks/phase6/p63_bench.sh)、[artifacts/phase6/phase63_p0/](../artifacts/phase6/phase63_p0/)、[phase63_p1a/](../artifacts/phase6/phase63_p1a/)、[phase63_p2/](../artifacts/phase6/phase63_p2/)

---

## 一、执行摘要与 P0 → P1 → P2 逐项战果

按 **P0 → P1 → P2** 顺序完成全栈调优、反编译剖析、安全隔离验证与双温度实测，**四条生产红线（7900 XT `≤ 19.0 GiB`、MI50 `≤ 88.0°C`、无损分布、100% Needle 命中）全绿通过**：

1. **P0（AVX2+FMA 8 路向量化 Softmax + 惰性采样器克隆，`100%` 无损分布）**：
   - 将 `200,058` 词表单次 Softmax 由 `1,029 us` 压降至 `209 us`（提速 **`4.92×`**，`max_rel = 2.5e-7`），并消除每验证步 `2.4 MB` 冗余采样器克隆；
   - **实测效果**：128k `temp = 1.0` 在 `seed=42` 下生成 token 与接受数与 Phase 6.2 **100% 逐位一致**，单步延迟直降 **`-2.36 ~ -4.89 ms/step`**（Needle `52.31 → 47.42 ms`），Needle **`85.16 → 93.94 tok/s (+10.3%)`**、摘要 **`52.00 → 54.89 (+5.6%)`**、代码 **`65.98 → 70.68 (+7.1%)`**；64k 交互态单步与 `temp=0.0` 差距缩小至 `< 1 ms`。
2. **P1-A（64k 档切换 `K8V4` 全局 KV 实现 RX 7900 XT 纯单卡零 PCIe 跳）**：
   - 全部 24 层 + `DFlash2` 驻留单卡 RX 7900 XT（`HIP_VISIBLE_DEVICES=1`），消除 `blk.22` 跨卡 2 跳与双卡同步；
   - **实测效果**：64k 合成 `pp` **`2,133.1 → 2,255.2 t/s (+5.7%)`**、`tg` **`144.76 → 149.68 t/s (+3.4%，较 Phase 6.1 +69.2%)`**；64k 真实代码库 3 任务 `t=0` 达 **`65.5–132.3 t/s`**、`t=1` 达 **`60.7–125.5 t/s`**（3/3 全命中）；7900 XT 峰值显存 **`18.84 ~ 18.90 GiB ≤ 19.0 GiB`**，**MI50 全程 `0.01 GiB / 48~52°C / 22.0 W` 零负载待机**。
3. **P1-B（RDNA3 `K8V4` FlashAttention 7 组摸底 + 上下文长度感知自适应 `DFlash2`）**：
   - 完成 `fattn-mma-f16` 7 组全空间微基准对比，证实原生 `(128, 2, 64, true)` 已是全局帕累托最优（`1,984 us`，其余 6 组慢 `+13% ~ +166%`），干净回退保留最优基线；
   - 上线 `INKLING2_DFLASH2_CTX_AWARE=1`（`dp.pos0 >= 163840` 自动放宽至 `0.55 / 0.66 / low_n=4`），256k 无需手工特调即实现 `t=0` Needle **`92.16 (+4.9%)`** / 摘要 **`59.27 (+10.6%)`**，`t=1` Needle **`88.63 (+8.9%)`** / 摘要 **`49.90 (+5.3%)`** / 代码 **`67.97 (+32.8%)`**。
4. **P2（每槽位独立隔离 `ngram-mod` 安全落地 + 树状草稿可行性结论）**：
   - 默认启用 `INKLING2_NGRAM_ISOLATE=1`，`-np 2` 正反实测同槽复用与跨槽并发泄露均由旧基线的 **`7 / 7`** 降至 **`0 / 0`**（`NGRAM_ISOLATION_VERIFIED_OK`），多租户场景亦可安全开启 `dflash2_ngram`；
   - 源码论证确认 Inkling-2-Mini 含因果 1D 深度卷积 `shortconv`（`k=4`）且 `Opt-1B` 隐式因果掩码依赖严格 1D 线性位置（省 `256 MiB/GPU`），树状分支会同时破坏卷积因果与显存红线，正式结论为**坚持线性 `ngram-mod + DFlash2` 范式，不实施树状分支**。

---

## 二、代码、脚本与配置变更说明

| 模块 / 阶段 | 变更文件 | 关键变更内容 | 环境变量与回退开关 |
| :--- | :--- | :--- | :--- |
| **引擎 · P0** | [src/llama-sampler.cpp](../src/llama.cpp-inkling2-amd/src/llama-sampler.cpp#L273-L398) | 新增运行期自检分派的 AVX2+FMA 8 路 6 阶极小极大 `expf`（`llama_sampler_exp_sum_avx2`，`max_rel = 2.5e-7`）；`llama_sampler_temp_impl` 新增 `temp == 1.0f` 零除法快路径与 `*= inv_temp`；`llama_sampler_softmax_impl` 与 `llama_sampler_dist_apply` 统一改用向量化 `exp` 与 `*= inv_sum` | `LLAMA_SAMPLER_FAST_EXP=0`（回退标量 `expf`） |
| **引擎 · P0** | [tools/server/server-context.cpp](../src/llama.cpp-inkling2-amd/tools/server/server-context.cpp#L4918-L4935) | 将 `use_ckpt_tgt` 判定提前至 `common_sampler_clone` 之前，仅在需要循环状态 checkpoint 回滚时克隆采样器，避免纯 KV 模型每验证步复制 `2.4 MB` `gsmpl->cur` | 始终生效（零行为改变） |
| **引擎 · P1-B** | [common/speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1822-L2000) | `common_speculative_impl_draft_dflash2` 新增上下文长度感知自适应控制：当 `dp.pos0 >= 163840` 且用户未显式覆写时自动放宽为 `mid_alpha=0.55, high_alpha=0.66, low_n=4` | `INKLING2_DFLASH2_CTX_AWARE=0`（关闭自动放宽）；保留 `MID_ALPHA`/`HIGH_ALPHA`/`LOW_N` 显式覆写优先 |
| **引擎 · P2** | [common/speculative.cpp](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L2898-L3075) | `common_speculative_impl_ngram_mod` 改为按 `seq_id` 懒分配独立 `16 MiB` 哈希表，并在 `begin()` 请求边界强制调用 `mod.reset()` 与清空 `n_low`；低命中重置仅作用于当前槽位 | `INKLING2_NGRAM_ISOLATE=0`（回退旧共享模式，多租户禁用） |
| **生产脚本 · P1-A** | [inkling2-dual-fp4q8-64k.sh](../scripts/production/inkling2-dual-fp4q8-64k.sh) | 默认启用纯单卡 RX 7900 XT 模式（`HIP_VISIBLE_DEVICES=1`, `K8V4` 全局 KV, `-devd ROCm0`），MI50 零负载待机；导出 `INKLING2_NGRAM_ISOLATE=1` 与 `INKLING2_DFLASH2_CTX_AWARE=1`（已同步 `./scripts/production/`） | `INKLING2_64K_SINGLE_GPU=0`（一键回退双卡 `0-21,23` + `Q8_0` KV） |
| **生产脚本 · P1-B/P2** | [inkling2-dual-fp4q8-128k.sh](../scripts/production/inkling2-dual-fp4q8-128k.sh)<br>[inkling2-dual-fp4q8-256k.sh](../scripts/production/inkling2-dual-fp4q8-256k.sh) | 导出 `INKLING2_NGRAM_ISOLATE=1` 与 `INKLING2_DFLASH2_CTX_AWARE=1`；256k 移除硬编码 `MID_ALPHA`/`LOW_N` 改由引擎内置自动感知（已同步 `./scripts/production/`） | 支持按需覆写全部环境变量 |
| **评测脚本** | [p63_bench.sh](../scripts/benchmarks/phase6/p63_bench.sh) | 新增 Phase 6.3 自动化压测套件（支持 `p0`/`p1a`/`p1b`/`final` 与单/双卡模式切换及 1 Hz 遥测） | — |

---

## 三、RDNA3 `K8V4` FlashAttention 7 组微基准全表（ROCm1 `n_q=8, n_kv=262,144`）

| 实验配置（`nthreads, occ, nbatch_fa, Q_in_reg` / 路径） | `131k K8V4` (`us`) | `262k K8V4` (`us`) | 相对基线 | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **`(128, 2, 64, true)`（原生最优基线）** ⭐ | **`1,079.82`** | **`1,984.21`** | **基准 (`1.00×`)** | **全局帕累托最优，保留 ✅** |
| `(128, 3, 32, false)` | `1,200.53` | `2,242.67` | `+13.0%` 变慢 | 栅栏与重缩放翻倍抵消溢出下降 |
| `(128, 2, 64, false)` | `1,404.80` | `2,604.63` | `+31.3%` 变慢 | 重复读 LDS `Q` 拖慢内循环 |
| `(256, 2, 64, true)` | `1,519.62` | `2,925.14` | `+47.4%` 变慢 | `np=4` 跨 warp 规约开销激增 |
| `fattn-vec` (`MMA_FAR_MIN_Q=16`) | `1,712.79` | `3,390.04` | `+70.9%` 变慢 | 无 GQA 共享，K/V 读 3 遍 |
| `(64, 4, 64, true)` | `2,319.29` | `4,244.31` | `+113.9%` 变慢 | 加载线程减半，延迟翻倍 |
| `(128, 1, 128, true)` | `2,746.01` | `5,276.32` | `+165.9%` 变慢 | LDS 翻倍迫降 `occ=1`，溢出激增 |

---

## 四、全档位最终端到端与单步延迟（`ms/step`）验收数据

### 4.1 端到端吞吐、显存与温控全表（Phase 6.3 `4c82aa6` vs Phase 6.2 `01b70db`）

| 档位与温度口径 | 拓扑 / KV | `pp` (`t/s`) | Needle `tg` *(接受率 · 命中)* | 高熵摘要 `tg` *(接受率)* | 代码生成 `tg` *(接受率)* | MI50 显存 / 结温 / 功耗 | 7900 XT 显存 / 结温 | 对比 Phase 6.2 增幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **64k 合成 (`t=0.0`)** | **单卡 7900XT / `K8V4`** | **`2,255.2`** | **`149.68`** (`74.1%` · ✅) | — | — | **`0.01 GiB` / `52°C` / `22W`** | **`18.84 GiB`** / `80°C` | **`pp +5.7%` · `tg +3.4%` · MI50 零功耗** |
| **64k 真实 (`t=0.0`)** | **单卡 7900XT / `K8V4`** | **`2,256.4`** | **`132.28`** (`66.3%` · **3/3 ✅**) | **`65.54`** (`31.4%`) | **`83.19`** (`40.9%`) | **`0.01 GiB` / `49°C` / `22W`** | **`18.90 GiB`** / `79°C` | 64k 单卡全 3 任务实测补齐 |
| **64k 真实 (`t=1.0`)** | **单卡 7900XT / `K8V4`** | **`2,258.7`** | **`125.50`** (`63.4%` · **3/3 ✅**) | **`60.72`** (`29.8%`) | **`84.66`** (`44.3%`) | **`0.01 GiB` / `48°C` / `22W`** | **`18.89 GiB`** / `79°C` | 64k 交互态零跳全速 |
| **128k 真实 (`t=0.0`)** | `0-21,23` / `K8V4` | **`1,780.9`** | **`108.84`** (`58.3%` · **3/3 ✅**) | **`61.78`** (`35.2%`) | **`73.17`** (`41.9%`) | `2.24 GiB` / **`56°C`** / `151W` | **`18.77 GiB`** / `79°C` | 逐位等价零回归 |
| **128k 真实 (`t=1.0`)** | `0-21,23` / `K8V4` | **`1,782.2`** | **`93.68`** (`52.9%` · **3/3 ✅**) | **`54.94`** (`29.8%`) | **`70.87`** (`41.0%`) | `2.24 GiB` / **`62°C`** / `193W` | **`18.77 GiB`** / `79°C` | **交互态 `+10.0% / +5.7% / +7.4%`** |
| **256k 真实 (`t=0.0`)** | `0-19,23` / `K8V4` | **`1,231.7`** | **`92.16`** (`59.6%` · **3/3 ✅**) | **`59.27`** (`36.3%`) | `52.40` (`32.8%`) | `4.90 GiB` / **`73°C`** / `215W` | **`18.31 GiB`** / `83°C` | **Needle `+4.9%` · 摘要 `+10.6%`** |
| **256k 真实 (`t=1.0`)** | `0-19,23` / `K8V4` | **`1,230.0`** | **`88.63`** (`60.4%` · **3/3 ✅**) | **`49.90`** (`30.5%`) | **`67.97`** (`43.8%`) | `4.90 GiB` / **`76°C`** / `217W` | **`18.30 GiB`** / `85°C` | **Needle `+8.9%` · 摘要 `+5.3%` · 代码 `+32.8%`** |

### 4.2 单步验证延迟（`ms/step`）与双温度收口对照

| 档位 / 温度 | Needle (`ms/step`, `mean_len`) | 高熵摘要 (`ms/step`, `mean_len`) | 代码生成 (`ms/step`, `mean_len`) | 对比 Phase 6.2 单步改善 |
| :--- | :---: | :---: | :---: | :--- |
| **64k 单卡 `t=0.0`** | `42.02 ms` (`5.58`) *(合成 `40.10 ms`)* | `36.48 ms` (`2.40`) | `39.51 ms` (`3.30`) | 合成 `41.47 → 40.10 ms` (`-1.37 ms`) |
| **64k 单卡 `t=1.0`** | `42.97 ms` (`5.41`) | `36.42 ms` (`2.22`) | `39.77 ms` (`3.38`) | **与 `t=0.0` 仅差 `0.06 ~ 0.95 ms/step`** |
| **128k `t=0.0`** | `46.31 ms` (`5.06`) | `39.18 ms` (`2.43`) | `41.39 ms` (`3.04`) | 稳态零回归 |
| **128k `t=1.0`** | **`47.55 ms`** (`4.47`) | **`42.24 ms`** (`2.33`) | **`40.76 ms`** (`2.90`) | **较 6.2 直降 `-4.76 / -2.40 / -3.02 ms/step`** |
| **256k `t=0.0`** | `55.31 ms` (`5.12`) | `54.28 ms` (`3.23`) | `52.46 ms` (`2.76`) | 自动放宽步长拉升 `mean_len`（摘要 `2.65 → 3.23`） |
| **256k `t=1.0`** | **`57.46 ms`** (`5.11`) | **`51.90 ms`** (`2.60`) | **`56.42 ms`** (`3.85`) | **Needle 较 6.2 (`63.07 ms`) 直降 `-5.61 ms/step`** |

---

## 五、单测与安全验收汇总

- `build-hip-dual` (`gfx906;gfx1100`) 修改文件：**0 警告 PASS ✅**
- `ctest`：`test-sampling`、`test-chat`、`test-generate-speculative-target`、`test-speculative-rejection-sampling` **4/4 PASS ✅**
- `test-backend-ops test -b ROCm1 -o FLASH_ATTN_EXT_BANDED`：**OK PASS ✅**
- 每槽位 `ngram-mod` 跨会话隔离自检（[ngram_isolation_test.log](../artifacts/phase6/phase63_p2/ngram_isolation_test.log)）：`INKLING2_NGRAM_ISOLATE=1` 同槽/跨槽泄露 **`0 / 0`** vs 旧共享基线 **`7 / 7`**（**`NGRAM_ISOLATION_VERIFIED_OK` ✅**）
- 工作区 `pytest -q tests/`：**3/3 PASS ✅**；9 份生产脚本 `bash -n` 与非回环无 `LLAMA_API_KEY` 拒绝绑定守卫 **ALL PASS ✅**。

---

## 六、进一步可优化方向与物理边界研判

经阶段六全系列（Phase 6.1 → 6.3）深度优化后，**64k / 128k 单用户解码已高度贴近硬件物理天花板**（RDNA3 `NVFP4` MoE 已跑出 `768~829 GB/s` 达理论峰值 `96%~104%`；64k 已实现全 24 层单卡零 PCIe 跳；`temp=1.0` 交互态与 `temp=0.0` 单步延迟差已压至 `< 1 ms`）。后续仍有实质工程价值的演进方向按 ROI 排序如下：

1. **【中长期内核攻坚 · 256k 主力】编写独立 RDNA3 专用寄存器级 Split-K `GQA=3` `K8V4` 解码核（真正意义的 `Opt-2A`）**
   - **依据**：Phase 6.3 7 组微基准证实 `fattn-mma-f16` 调参已到尽头（`256k K8V4 n_q=8 = 1,984 us/层`，8 层 `~15.9 ms/step`，受限于 WMMA 4 列填充浪费 25% 与 `256 VGPR` 溢出，等效带宽仅 `220 GB/s`）；
   - **路线**：脱离 `fattn-mma-f16` 模板，仿 `fattn-vec` 编写无 LDS 转置/无 WMMA 填充的 `GQA=3 × n_q=4..8` 专用 Split-K 寄存器点积核，目标将 256k 单层压至 `~1.0–1.2 ms`（单步省 `~6–7 ms`，256k `tg` 有望冲击 `105+ t/s`）。
2. **【128k 单卡化探索】`DFlash2` `Q4_K` 轻量化 + 128k 零 PCIe 跳边界评估**
   - **依据**：128k `0-21,23` 占 7900 XT `18.77 GiB`，距塞下最后 1 层 `blk.22`（`1.04 GiB`）差 `~0.8 GiB`；
   - **路线**：评估量化 `DFlash2` 至 `Q4_K_M`（省 `~250 MiB`）+ 测试 `blk.22` 采用原生 `NVFP4`/`Q6_K`（省 `~0.30~0.45 GiB`，须严格验证 16K `Mean KLD < 0.008` 与接受率无明显回退），验证 128k 是否可复刻 64k 的单卡零跳与 MI50 零功耗待机。
3. **【异构硬件协同复用】盘活 64k 场景下空闲的 MI50 32GB 与并发多槽位压测**
   - **路线**：64k 默认单卡运行后 MI50 32GB 全程处于 `0.01 GiB / 22W` 满额空闲，可直接承载多模态视觉编码器（`mmproj-F16.gguf`）、本地 RAG Embedding/Reranker 或第二路独立推理服务；同时依托 Phase 6.3 落地的每槽位 `ngram-mod` 隔离，推进 `-np 2/4` 并发吞吐与 `slot-save` 生产级压测。
4. **【超长上下文按需扩展】512k 上下文双卡分层与 3 深度 Needle 验证**
   - 在现有 `NativeFP4-Q8` + `K8V4` + `Opt-1B`（512k 省 `512 MiB` 掩码）栈上，按需验证 512k 显存布局与精度红线。

> **已明确不建议继续投入的物理边界**：
> - RDNA3 小批 `NVFP4` MoE `MMVQ` 算子（已达 `96%~104%` GDDR6 带宽峰值）；
> - `fattn-mma-f16` 现有模板内 `nthreads/nbatch_fa/Q_in_reg` 参数微调（7 组实测已证明 `(128,2,64,true)` 为局部全局最优）；
> - 树状草稿验证（Tree Speculation，与 `shortconv` 因果一维卷积及 `Opt-1B` 隐式因果掩码冲突）；
> - 连续变长 `p_min` 截断（破坏 HIP Graph 复用）。
