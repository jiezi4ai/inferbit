# Inkling-2-Mini（Dual-AMD-Lab 异构双卡）阶段五 Plus：上游 v1.1.0 移植与 DFlash2 深度优化实测报告

> **日期**：2026-11-27  
> **硬件平台**：`Dual-AMD-Lab`（`lab-host`，GPU 0 = AMD Instinct MI50 32GB `gfx906` PCI `0c:00.0`；GPU 1 = AMD Radeon RX 7900 XT 20GB `gfx1100` PCI `0f:00.0`）  
> **定制引擎**：`src/llama.cpp-inkling2-amd`（分支 `inkling2-amd`，阶段一提交 `56a6b0e` → 阶段二提交 `ade9e9c`，双架构 `gfx906;gfx1100` 0 警告编译）  
> **依据计划**：[阶段五 Plus 实施计划（v2 审核修订版）](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化升级实施计划_2026-11-27.md)  
> **生产红线**：RX 7900 XT 峰值显存 `≤ 19.0 GiB`、MI50 最高结温 `≤ 88°C`、50% 大海捞针 100% 命中、`K8V4` KV 精度 `Mean KLD < 0.008`

---

## 一、核心成果摘要

阶段五 Plus 按既定优先级完成了 **阶段一（组件 1–4）**、**阶段二（组件 5–6）** 与 **阶段三（组件 7 生产脚本升级与文档同步）** 全链路落地（512k 测试依需求降为低优可选项，`Opt-2A` Split-Key 内核在现有性能、显存与温控均全面达标后留作远期备选）：

1. **上游 v1.1.0 与 `DFlash2` 零拷贝投机落地（组件 1，`56a6b0e`）**：精准移植上游 `PR #32799`（Tokenizer `ignore_merges=true`，`/tokenize` 与官方 HF 100% 比特一致）、`PR #33073`（`DFlash2` + `token_embd_norm` + `dflash_softcap_post` + `build_logits` 裁剪未填充词表 `201,024 → 200,058`）、`PR #32805`（Vega20 MMVQ）、`PR #32875`（NVFP4 8 blocks/CTA）及 `PR #33063`（`fattn_normalize` 0/0 NaN 防护）；在 `Dual-AMD-Lab` 本机完成 `dflash2-Inkling-2-Mini-F16.gguf`（`955 MB`）与 `dflash2-Inkling-2-Mini-Q8_0.gguf`（`513 MB`）转换并接入 64k–256k 双卡生产链路（零全局 KV 增长）。
2. **`Opt-1B` 零物理因果掩码（组件 2，`56a6b0e`）**：在 `inkling2.cpp`、CPU 路径、`fattn-mma-f16.cuh`、`fattn-tile.cuh` 与 `fattn.cu` 实现隐式因果掩码（`INKLING2_IMPLICIT_CAUSAL_MASK=1` 默认开启，含单序列/KV 连续性回退守卫），128k/256k 计算缓冲直省 `126 / 256 MiB`，7900 XT 52k `Q8_0` Prefill 由阶段四 `31.30 ms (20.99 TFLOPS)` 提速至 **`27.72 ms (23.71 TFLOPS，+13.0%)`**。
3. **`Opt-1C+` RDNA3 `fattn-tile` 占有率与向量化加载（组件 3，`56a6b0e`）**：提升 RDNA3 `fattn-tile` 占有率（`ncols=3/6/12 → (192,4,64,64)`、`ncols=24 → (192,3,64,64)`）并为 WMMA `Q8_0` 补充 `uint32_t` + `__hmul2` 向量化加载，7900 XT `Q8_0` 单步解码吞吐提升 **`+22.0%–22.6%`**（延迟降 **`18.0%–18.4%`**，`262k: 1,509.47 → 1,231.32 us`、`131k: 765.31 → 626.28 us`、`65k: 388.19 → 318.17 us`）。
4. **`Opt-2B` 原生零缓冲 `Q4_0 / K8V4` 全局 KV（组件 4，`56a6b0e`）**：复用仓库内置 `fwht.cu`（`n_rot_k=128, n_rot_v=64`）并新增 `fattn-{mma-f16,tile}-instance-q4_0.cu`，支持 `INKLING2_GLOBAL_KV_Q8=k8v4|q4_0`（及可选 `INKLING2_KV_ROT_V128=1`）。16K 技术语料库 KLD 实测 **`K8V4 (n_rot_v=64)` `Mean KLD = 0.006553`（`< 0.008` 达标）、`Mean PPL = 4.0074`（相对 F16 基线 `4.0071` 仅 `+0.007%`）**，确立为 128k/256k 生产甜点。
5. **`Opt-1A` 全局注意力与 MoE 权重跨卡解耦（组件 5，`ade9e9c`）**：新增 `dev_layer_attn(il)`（`INKLING2_GLOBAL_ATTN_FAST_DEV=1`），将 `blk.5` / `blk.23` 仅 `~28 MiB/层` 的全局注意力权重、KV 缓存与 78 KB 卷积状态 `r_l` 全部固定到 `ROCm1`（7900 XT），同时把 `~1.04 GiB/层` 的 MoE 专家留在 `ROCm0`（MI50）。这一改动不仅消除跨卡计算缓冲膨胀（`ROCm1` compute buffer 从 `1,581 MiB` 骤降至 `321~376 MiB`，净省 **`1.26 GiB`**），还将 256k 满载下 MI50 最高结温从阶段一/四的 **`99~102°C` 压降至 `80.0°C`（`-22°C`）**。
6. **AMD 稀疏 MoE `MMVQ n=8` 替代方案 + `DFlash2` 微批显存优化（组件 6，`ade9e9c`）**：逐行核查上游 `PR #32065`（`mmq-few.cu`）证实其为纯 NVIDIA 路径（`#if !defined(GGML_USE_HIP)` + `CP_ASYNC`），改由在 [mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu) 中放开 GCN/RDNA3 稀疏 MoE `max_batch` 至 `8`（适配 `DFlash2 n=7` 的 8-token 验证批），并修复 [fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu) 短上下文 `K8V4` 回退告警；实测 C++20 LRU 编码负载下 `Q8_0` 解码提速 **`+21.4%`**（`49.47 → 60.08 t/s`）、`UD-Q4_K_M` 单步验证延迟降低 **`17.0%`**（`66.30 → 76.39 t/s`）。同时发现为 `DFlash2` 指定 `--spec-draft-n-ubatch 64` 可将草稿模型 `ROCm1` 计算缓冲从 `812.88 MiB` 压缩至 `101.59 MiB`（零损净省 **`711 MiB`**），彻底解锁 **`Q8_0` 256k + `DFlash2 n=7` + `--ctx-checkpoints 2`** 稳定运行在 **`18.17 GiB`**。

---

## 二、质量校验、算子微基准与 KV 精度（KLD / PPL）实测

### 2.1 单元测试与数值一致性

| 校验项 | 覆盖范围与日志来源 | 实测结果 |
| :--- | :--- | :--- |
| GGUF 转换器单测 | `pytest tests/test_gguf_writer.py` | **2/2 PASS** |
| 对话模板与推理解析 | `build-hip-dual/bin/test-chat`（`c1_test_chat.log` 及阶段二复跑） | **ALL PASS** |
| Tokenizer 对齐 | `/tokenize` vs 官方 HF Tokenizer（含 337 个 `ignore_merges` 代码词元） | **100% 比特一致** |
| Banded FlashAttention 算子 | `test-backend-ops test -b ROCm0/ROCm1 -o FLASH_ATTN_EXT_BANDED` | **121/121 PASS**（双卡 `not supported = 0`） |
| 稀疏 MoE `MUL_MAT_ID` 算子 | `test-backend-ops test -b ROCm0/ROCm1 -o MUL_MAT_ID`（`p2_mmid_rocm{0,1}.log`） | **1187/1187 PASS**（双卡零回归） |
| 融合算子与 `Opt-1A` 数值自检 | `GGML_CUDA_INK2_VERIFY=1`（`p2_verify_opt1a.log`，`6-17,23 + Opt-1A + k8v4`） | **PASS**（`gate` max NMSE `2.91e-13`、`mix` `8.29e-14`，0 告警） |

### 2.2 单算子微基准对比（RX 7900 XT，`p1_bcd_perf_rocm1_v3.log` vs 阶段四 `exp4_1_v2_perf_rocm1.log`）

| 算子场景（`d=128, H=24, H_kv=8`） | 阶段四基线（`a0ed9fc`） | 阶段五 Plus（`56a6b0e` / `ade9e9c`） | 实测增益 |
| :--- | :---: | :---: | :---: |
| `Q8_0` 52k Prefill（`n_q=1024, n_kv=52224`） | `31,302.19 us`（`20.99 TFLOPS`，物理掩码） | **`27,719.76 us`（`23.71 TFLOPS`）**（`mask_kind=0` 隐式掩码） | **延迟 `-11.4%` / 算力 `+13.0%`** |
| `Q4_0` 52k Prefill（`n_q=1024, n_kv=52224`） | 不支持 | **`27,719.19 us`（`23.71 TFLOPS`）**（零临时缓冲原生加载） | 与 `Q8_0` 持平 |
| `Q8_0` 单步解码（`n_q=1, n_kv=65536`） | `388.19 us`（`2.07 TFLOPS`） | **`318.17 us`（`2.53 TFLOPS`）**（`Opt-1C+` `occupancy=4`） | **延迟 `-18.0%` / 吞吐 `+22.0%`** |
| `Q8_0` 单步解码（`n_q=1, n_kv=131072`） | `765.31 us`（`2.10 TFLOPS`） | **`626.28 us`（`2.57 TFLOPS`）** | **延迟 `-18.2%` / 吞吐 `+22.2%`** |
| `Q8_0` 单步解码（`n_q=1, n_kv=262144`） | `1,509.47 us`（`2.13 TFLOPS`） | **`1,231.32 us`（`2.62 TFLOPS`）** | **延迟 `-18.4%` / 吞吐 `+22.6%`** |
| `Q8_0 / K8V4 / Q4_0` 8-tok 验证批（`n_q=8, n_kv=131072`） | 仅 F16/Q8 物理掩码 | `Q8_0`: `1,855.68 us` / `K8V4`: `2,007.74 us` / `Q4_0`: `2,017.98 us` | 均达 `6.39–6.94 TFLOPS` |

### 2.3 全局 KV 量化精度评估（`n_ctx=4096`，4 chunks = 16K tokens，`kl_corpus_tech.txt`，原始日志 `artifacts/phase5_plus/kld_*.log`）

> 说明：`llama-perplexity` 独立运行基线 `kld_f16kv_base.log` 报告 `Final estimate: PPL = 4.0083 ± 0.09927`；在 `--kl-divergence` 逐 token 对齐评估口径下，所有对比项均相对 `Mean PPL(base) = 4.007066 ± 0.099133` 计算。

| 全局 KV 配置（40 SWA 均保持 F16） | Mean PPL(Q)（相对 base `4.0071`） | Mean KLD | Same Top-1 | 结论与定位 |
| :--- | :---: | :---: | :---: | :--- |
| **F16 基线**（`kld_f16kv_base.log`） | `4.0071`（`Final PPL 4.0083`） | `0.000000` | `100.00%` | 参考基线 |
| **`Q8_0`**（`INKLING2_GLOBAL_KV_Q8=1`） | `4.0116`（`+0.113%`） | **`0.004924 ± 0.000180`** | `97.18 ± 0.18%` | **64k 默认推荐**（零 Hadamard 额外开销） |
| **`K8V4 (n_rot_v=64)`**（`=k8v4`）⭐ | **`4.0074`（`+0.007%`）** | **`0.006553 ± 0.000298`** | **`96.97 ± 0.19%`** | **128k / 256k 生产甜点**（`< 0.008` 达标，256k 大海捞针 100% 命中） |
| `K8V4 (n_rot_v=128)`（`+KV_ROT_V128=1`） | `4.0147`（`+0.190%`） | `0.006627 ± 0.000265` | `96.83 ± 0.19%` | 略逊于 `v64`，保持默认 `v64` |
| `Q4_0 (n_rot_v=64)`（`=q4_0`） | `4.0151`（`+0.201%`） | `0.008821 ± 0.000343` | `96.40 ± 0.21%` | 高于 `0.008` 红线，阶段一 256k 出现 1 次大海捞针漏检，不作默认 |
| `Q4_0 (n_rot_v=128)`（`+KV_ROT_V128=1`） | `4.0244`（`+0.431%`） | `0.008522 ± 0.000260` | `96.40 ± 0.21%` | 仍高于 `0.008` 红线，仅作极限显存备选 |

### 2.4 投机草稿与 AMD `MMVQ n=8` 消融实测（编码负载，原始日志 `c1_ab_*` 与 `p2_ab_*`）

| 消融实验 | 配置对照 | `tg` (`t/s`) | 接受率 / 平均步长 | 估算单验证步耗时 | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **组件 1 草稿对比（`UD-Q4_K_M`，短编码）** | `DSpark (n=3)` vs `DFlash2 (n=5)` vs `DFlash2 (n=7)` | `87.63` vs **`92.63`** vs `92.19` | `52.7%` vs `42.4%` vs `39.1%` | — | `UD-Q4_K_M` 下 `DFlash2` 即时领先 `+5.7%` |
| **组件 1 草稿对比（`Q8_0`，阶段一 `MMVQ n=4`）** | `DSpark (n=3)` vs `DFlash2 (n=5)` vs `DFlash2 (n=7)` | `66.85` vs `63.03` vs `61.49` | `51.7%` vs `42.5%` vs `37.9%` | — | 暴露 MI50 `MMVQ n=4` 验证批瓶颈，驱动阶段二改造 |
| **组件 6 `MMVQ n=8`（`Q8_0` `6-17,23 + Opt-1A`，512-tok C++20 LRU）** | `GCN max_batch=4` → **`GCN max_batch=8`** | `49.47` → **`60.08`**（**`+21.4%`**） | `29.3% (3.04)` → `34.9% (3.43)` | `61.5 ms` → **`57.1 ms`（`-7.2%`）** | 消除 MI50 8-token MoE 验证批回退，综合 `+21.4%` |
| **组件 6 `MMVQ n=8`（`UD-Q4_K_M` `0-19,23`，512-tok C++20 LRU）** | `RDNA3 max_batch=4` → **`RDNA3 max_batch=8`** | `66.30` → **`76.39`**（**`+15.2%`**） | `31.7% (3.21)` → `29.7% (3.06)` | `48.2 ms` → **`40.0 ms`（`-17.0%`）** | 即使接受率略低，纯单步延迟仍直降 `17.0%` |

---

## 三、异构双卡 64k / 128k / 256k 全档位实流基准

测试脚本：[p5p_phase2_longctx.sh](../scripts/benchmarks/phase5_plus/p5p_phase2_longctx.sh)，原始日志位于 `artifacts/phase5_plus/phase2_longctx/`（阶段一对照日志位于 `artifacts/phase5_plus/longctx/`）。所有档位均开启 `DFlash2 (n=7)`、`Opt-1B=1`、`--ctx-checkpoints 2`，于 50% 文本深度注入密钥 `ZEPHYR-7749-LAUREL`（`temperature=0, top_k=1`）。

### 3.1 最终生产验收矩阵（阶段二实测）

| 档位与模型 | 核心配置（`FAST_DEV` / `Opt-1A` / KV / `ub`） | 实测 `pp` (`t/s`) | 实测 `tg` (`t/s`) | `DFlash2` 接受率 | MI50 峰值显存 / 最高结温 | 7900 XT 峰值显存 / 最高结温 | 50% Needle | 较阶段四/五 P0 变化 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0` 64k** | `6-17,23` / `Opt-1A=1` / `Q8_0` / `512` | **`1,053.3`** | **`60.90`** | `47.1%` | `13.06 GiB` / **`68.0°C`** | **`17.64 GiB`**¹ / `80.0°C` | ✅ HIT | 较阶段一 `5-17,23` 省 `0.95 GiB`，`tg +6.0%` |
| **`Q8_0` 128k** | `6-17,23` / `Opt-1A=1` / `K8V4` / `512` | **`884.4`** | **`62.98`** | `53.2%` | `13.03 GiB` / **`79.0°C`** | **`18.19 GiB`**¹ / `82.0°C` | ✅ HIT | 较阶段四 `pp +18.2%`、`tg +4.1%`（0 额外全局 KV） |
| **`Q8_0` 256k** ⭐ | `6-17` / `Opt-1A=1` / `K8V4` / `512` (`dub=64`) | **`657.1`** | **`46.78`** | `45.3%` | `14.25 GiB` / **`80.0°C`** | **`18.17 GiB`** / `85.0°C` | ✅ HIT | 较阶段四 **`pp +32.7%`、`tg +62.3%`**，显存反降 `0.55 GiB`，MI50 降温 `22°C` |
| **`UD-Q4_K_M` 64k** | `0-19,23` / `0` / `Q8_0` / `1024` | **`1,789.3`** | **`79.45`** | `43.4%` | `4.17 GiB` / **`81.0°C`** | **`17.31 GiB`**¹ / `89.0°C` | ✅ HIT | 较阶段五 P0 `pp +2.0%`（短语境可选 `DRAFTER=dspark` 冲 `101 t/s`） |
| **`UD-Q4_K_M` 128k** | `0-19,23` / `0` / `K8V4` / `1024` | **`1,477.3`** | **`77.35`** | `49.5%` | `4.17 GiB` / **`81.0°C`** | **`17.87 GiB`**¹ / `87.0°C` | ✅ HIT | 较阶段五 P0 `pp +3.7%`，显存与 `tg` 持平且消除草稿全局 KV |
| **`UD-Q4_K_M` 256k** ⭐ | `0-19,23` / `0` / `K8V4` / `512` | **`806.5`** | **`62.29`** | `49.2%` | `3.49 GiB` / **`76.0°C`** | **`18.35 GiB`**¹ / `85.0°C` | ✅ HIT | 较阶段五 P0（`4-19,23`）**`pp +20.4%`、`tg +21.1%`**，21 层全驻快卡 |

> ¹ 注：标注 `¹` 的 5 组用例在批量基准脚本中运行于草稿微批 `dub=512`；生产脚本已全线统一启用 `--spec-draft-n-ubatch 64`（与 `Q8_0 256k` 实测验证一致），可在零质量损失下再净省 **`~0.70 GiB`** 7900 XT 显存（实际生产峰值约 `16.6~17.65 GiB`）。基准结束后双卡空闲显存自动归零（MI50 `0.01 GiB` / 7900 XT `0.06 GiB`）。

### 3.2 关键对照与淘汰配置记录（为何锁定上述生产预设）

- **淘汰纯 `Q4_0` KV（`p1_q8_256k_6_17_23_q4kv`）**：在 256k `Q8_0` 实测中 `Mean KLD = 0.00882` 且 50% 大海捞针出现漏检（`needle_ok: false`），而同期 `K8V4` 在 128k/256k 全部 100% 命中（`Mean KLD = 0.00655`），因此生产环境一律锁定 **`K8V4`**。
- **淘汰 `Q8_0 256k` 的 `6-17,23 + dub=512`（`p2_q8_256k_6_17_23_opt1a_k8v4`）**：虽实测 `pp 666.9 / tg 46.32 t/s` 且 Needle 命中，但 7900 XT 峰值 `19.78 GiB` 越过 `19.0 GiB` 红线；改用 **`6-17 + Opt-1A=1 + K8V4 + dub=64`** 后，7900 XT 峰值直降至 **`18.17 GiB`**（余量 `1.83 GiB`），同时 `tg` 反而微升至 **`46.78 t/s`**，MI50 最高结温由 `85.0°C` 进一步降至 **`80.0°C`**。
- **`DFlash2` 与 `DSpark` 选型说明**：在 128k–256k 长上下文和编码任务中，`DFlash2`（默认 `DRAFTER=dflash2`）具备 **0 全局 KV 增长**与 `n=7` 大块验证优势；在 64k 高重复短检索场景下，因 `DSpark (n=3)` 单验证步仅 4 tokens，如需极致短文 `tg` 可通过环境变量一键切换 `DRAFTER=dspark`。

---

## 四、关键工程排障与架构洞察

1. **为什么 `Opt-1A` 额外省下 `1.26 GiB` 计算缓冲**：在阶段一将 `blk.5` 全局层留在 MI50、而 `blk.11/17/23` 放在 7900 XT 时（如 `p1_q8_128k_6_17_23_k8v4` 峰值 `19.13 GiB`），`ggml_backend_sched` 跨卡切分导致 `ROCm1 compute buffer` 从 `267 MiB` 暴涨至 `1,581 MiB`。启用 `Opt-1A` 将 8/8 全局注意力收口至 `ROCm1` 后，计算缓冲回落至 `321~376 MiB`，成为 `Q8_0` 128k/256k 全面压回 `19.0 GiB` 红线内的决定性一击。
2. **为什么 `--spec-draft-n-ubatch 64` 净省 `711 MiB`**：`DFlash2` 仅在 `block_size=8` 的噪声块上做解码，且 `common/speculative.cpp` 对目标特征注入按 `n_ubatch` 自动分块；未显式指定 `--spec-draft-n-ubatch` 时会默认按 `512` 预留 `812.88 MiB` 图计算空间，设为 `64` 后直接降至 `101.59 MiB`（`-711 MiB`）。
3. **为什么用 `MMVQ n=8` 替代 `PR #32065`**：上游 `PR #32065` 的 `mmq-few.cu` 强依赖 CUDA `CP_ASYNC` 且用 `#if !defined(GGML_USE_HIP)` 屏蔽了 AMD 后端。在 Inkling-2-Mini 的 128-expert top-8 稀疏 MoE 上，8-token 验证批平均每个活跃专家仅分摊 `~1.2` 个 token，放开 AMD `MMVQ` 至 `n=8` 比走 `MMQ` 更契合硬件带宽特征。
4. **`K8V4` 短上下文回退修复**：在 `ggml/src/ggml-cuda/fattn.cu` 为 `BEST_FATTN_KERNEL_VEC` 补齐 `ggml_cuda_get_fattn_vec_case(...) != nullptr` 校验，使短上下文 `q8_0-q4_0` 直接命中原生零缓冲 `TILE` 内核，彻底消除启动告警与隐式 F16 临时缓冲。

---

## 五、生产脚本交付与后续可选方向

- **生产脚本同步完成**：已升级 [scripts/production/](../scripts/production/) 下全部 6 个双卡脚本（默认 `DRAFTER=dflash2`、`--spec-draft-n-ubatch 64`、`Opt-1B=1`、`Q8_0` 启用 `Opt-1A=1`、128k/256k 启用 `K8V4`、支持 `SLOT_SAVE_PATH` 与 `DRAFTER=dflash2|dspark|none`），并完成旧脚本 [inkling2-mi50-q6k-64k.sh](../scripts/production/inkling2-mi50-q6k-64k.sh) 的回环绑定与 `LLAMA_API_KEY` 安全加固，全部通过 `bash -n` 与守卫自测并已同步至 `./scripts/production/`。
- **远期可选保留项**：
  1. `Opt-2A`（`GQA=3` 专属 Split-Key 解码内核）与 `PR #32407` / `PR #33068`：在 256k+ 单步解码带宽仍需进一步压榨时按需投入；
  2. 512k 极长上下文探索：依用户决策保持低优先级可选（现有 `Opt-1A + K8V4 + dub=64` 框架已具备 512k 延展基础）。
