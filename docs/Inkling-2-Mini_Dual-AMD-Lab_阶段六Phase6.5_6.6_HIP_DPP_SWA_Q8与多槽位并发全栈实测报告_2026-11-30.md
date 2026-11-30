# Inkling-2-Mini（Dual-AMD-Lab）阶段六 Phase 6.5 与 Phase 6.6 全栈优化与多槽位并发实测报告

> **日期**：2026-11-30  
> **硬件平台**：Dual-AMD-Lab 异构双卡（`ROCm0`: AMD Instinct MI50 32GB `gfx906`，甜点功耗墙 `195W`；`ROCm1`: AMD Radeon RX 7900 XT 20GB `gfx1100`，甜点功耗墙 `270W`）  
> **软件栈与红线**：ROCm `6.3.3-74`（冻结，保留 `gfx906` 完整支持）；禁止整库 rebase 上游 `ggml-org/llama.cpp` master，仅单 PR 精准移植与独立定制  
> **关联提交**：引擎分支 `phase65-work` (`14b49db`) / `phase66-work` (`00c5665`)；仓库主线 `1422551`（Phase 6.5）、`eb4df88`（Phase 6.6）、`2b8f406`（生产脚本同步）  
> **原始产物**：[artifacts/phase7/p65_run](../artifacts/phase7/p65_run/)、[artifacts/phase7/p66_run](../artifacts/phase7/p66_run/)  
> **自动化脚本与质量门禁**：[p65_verify_and_bench.sh](../scripts/benchmarks/phase7/p65_verify_and_bench.sh)、[p66_verify_and_bench.sh](../scripts/benchmarks/phase7/p66_verify_and_bench.sh)、[inferbit_quality_gate.py](../scripts/benchmarks/inferbit_quality_gate.py)、[test_inferbit_quality_gate.py](../tests/test_inferbit_quality_gate.py)

---

## 一、背景与阶段目标

在完成 Phase 6.2–6.4 后，`NativeFP4-Q8` 单用户推理已达到 64k 单卡零跳与 128k/256k 双卡高吞吐，但在底层 HIP 原语效率、长文本多轮交互 TTFT、投机长度自适应控制、纯 `Q8_0` 128k/256k 复测以及 `-np 2/4` 多槽位并发场景下仍存在显著优化空间。本轮分两阶段推进：

1. **Phase 0（基线保护与功耗甜点）**：为 Phase 6.4 已验证工作区建立本地回滚分支 `phase64-baseline`，并配置 `195W` (MI50) / `270W` (7900 XT) 甜点功耗墙。
2. **Phase 6.5（稳健性加固、HIP DPP 规约、在线 2D RLS、异步锁页 Checkpoint 与质量门禁）**：落地四项经严格代码审计加固的引擎优化与独立质量门禁工具，同时补测纯 `Q8_0` 128k/256k 端到端数据。
3. **Phase 6.6（路线 A 单用户极限延迟 + `-np 2/4` 多槽位并发优化）**：通过 `fwht.cu` HIP DPP 蝶形、三路注意力输入 RMSNorm 融合、40 层 SWA `Q8_0` KV 量化、`n_tokens=9..32` 阶梯 MoE 路由（`MOE_F16=16`）与 `-np 2/4` 跨槽位统一投机合批，全面拉升单用户与并发性能，且所有拓扑严守 RX 7900 XT 峰值显存 `≤ 19.0 GiB` 与 MI50 结温 `≤ 88.0°C` 生产红线。

---

## 二、Phase 6.5 工程实施与实测验收

### 2.1 四大核心改动与加固修正

| 模块 | 涉及文件 | 核心优化与加固要点 |
| :--- | :--- | :--- |
| **6.5-A：HIP DPP 归约与 PR `#30318` 移植** | `ggml/src/ggml-cuda/common.cuh`、`mmvq.cu`、`inkling2-fused.cu`、`ggml-cuda.cu` | 为 `warp_reduce_sum` 引入 RDNA3/GFX9 原生 HIP DPP 指令（`__builtin_amdgcn_update_dpp`），消除跨 lane `ds_bpermute`；同步移植 `ggml-org/llama.cpp` PR `#30318` 修复 `ON_DEVICE` 空闲同步问题。 |
| **6.5-B：DFlash2 在线 2D RLS + 等长 ubatch Checkpoint** | `common/speculative.cpp`、`tools/server/server-context.cpp` | 在 `draft_dflash2`（修正原始草案误指 `draft_dflash`/`draft_dspark` 的落位）中实现在线 2D RLS 离散档位控制（`INKLING2_DFLASH2_RLS=1`，4 步滞回 + `3%` 切换阈值防 HIP Graph 抖动）；移植 Avalon `910fc5d` 实现等长 ubatch 提示词 Checkpoint（`INKLING2_SERVER_CKPT_EQUAL=1`）。 |
| **6.5-C：异步锁页 Checkpoint 与空闲池加固** | `common/common.h`、`common/common.cpp`、`tools/server/server-context.cpp` | 新增 `common_checkpoint_spare` 异步锁页内存池（`INKLING2_SERVER_CKPT_PINNED=1`）；加固 `std::weak_ptr` 生命周期校验与 `view_src` 保护，解决 `slot.prompt.checkpoints` 常量智能指针在 `use_count()==1` 回收路径下的安全转换问题。 |
| **6.5-D：`ngram-mod` 4 桶贝叶斯竞争与独立门禁** | `common/speculative.cpp`、`scripts/benchmarks/inferbit_quality_gate.py`、`tests/test_inferbit_quality_gate.py` | 实现每槽位隔离的 `ngram-mod` 与 `DFlash2` 4 桶贝叶斯竞争调度（`INKLING2_NGRAM_COMPETE=1`）；新增 `inferbit_quality_gate.py` 自动化门禁（16K KLD + 贪婪/交互一致率 + 3 深度 Needle，5/5 `pytest` 单测通过）。 |

### 2.2 Gate G1 验收与 TTFT 异步锁页 Checkpoint 实测

- **双架构零告警编译**：`AMDGPU_TARGETS="gfx906;gfx1100"` 全目标编译零告警，`ctest` 与双卡 `test-backend-ops` 全通过。
- **GPU Fatbin ISA 审计**：确认 `mmvq.cu.o` 与 `inkling2-fused.cu.o` 在 `gfx906` / `gfx1100` 均生成原生 `_dpp` 归约指令（详见 [isa_gpu_dpp_audit.txt](../artifacts/phase7/p65_run/isa_gpu_dpp_audit.txt)）。
- **16K Decode KLD（`NativeFP4-Q8` + `K8V4`，`-b 8 -ub 8`）**：`Mean KLD = 0.00648`（`< 0.008`）、`Same Top-1 = 97.34%`（`≥ 97.0%`），通过门禁（[gate_p65_kld_k8v4.json](../artifacts/phase7/p65_run/gate_p65_kld_k8v4.json)）。
- **多轮中段增量 TTFT A/B（`SERVER_CKPT_EQUAL=1` + `SERVER_CKPT_PINNED=1`）**：
  - 64k 单卡中段增量 TTFT：**`-73.1 ms`**（[ttft_64k_single_on_results.json](../artifacts/phase7/p65_run/ttft_64k_single_on_results.json)）。
  - 128k 双卡中段增量 TTFT：**`-82.7 ms`**（[ttft_128k_dual_on_results.json](../artifacts/phase7/p65_run/ttft_128k_dual_on_results.json)）。

### 2.3 Phase 6.5 全档实测成绩（`NativeFP4-Q8` 与纯 `Q8_0` 补测）

#### (1) `NativeFP4-Q8`（64k 单卡 / 128k 双卡 / 256k 双卡，双温度）

| 档位与温度 | 拓扑 / KV | `pp` (`t/s`) | 3 深度 Needle `tg` *(ms/step · 命中)* | 高熵摘要 `tg` *(ms/step)* | 代码生成 `tg` *(ms/step)* | 7900 XT 显存 | MI50 显存 / 结温 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64k 单卡 `t=0.0`** | 单卡 / `K8V4` | `2,202.0` | `113.55` (`41.4 ms` · **3/3 ✅**) | `69.80` (`29.8 ms`) | `90.52` (`32.76 ms`) | `18.90 GiB` ✅ | `0.01 GiB` / `39°C` |
| **64k 单卡 `t=1.0`** | 单卡 / `K8V4` | `2,199.4` | `117.42` (`42.76 ms` · **3/3 ✅**) | `65.20` (`28.34 ms`) | `84.92` (`31.95 ms`) | `18.90 GiB` ✅ | `0.01 GiB` / `40°C` |
| **128k 双卡 `t=0.0`** | `0-21,23` / `K8V4` | `1,744.8` | `108.20` (`44.18 ms` · **3/3 ✅**) | `67.02` (`33.67 ms`) | `80.47` (`34.82 ms`) | `18.87 GiB` ✅ | `2.24 GiB` / `58°C` |
| **128k 双卡 `t=1.0`** | `0-21,23` / `K8V4` | `1,740.6` | `118.28` (`46.42 ms` · **3/3 ✅**) | `61.93` (`31.92 ms`) | `92.73` (`38.73 ms`) | `18.77 GiB` ✅ | `2.24 GiB` / `65°C` |
| **256k 双卡 `t=0.0`** | `0-19,23` / `K8V4` | `1,204.7` | `97.02` (`52.52 ms` · **3/3 ✅**) | `64.13` (`41.42 ms`) | `77.88` (`45.47 ms`) | `18.31 GiB` ✅ | `4.90 GiB` / `76°C` |
| **256k 双卡 `t=1.0`** | `0-19,23` / `K8V4` | `1,203.6` | `84.66` (`51.51 ms` · **3/3 ✅**) | `51.85` (`36.16 ms`) | `66.32` (`40.90 ms`) | `18.31 GiB` ✅ | `4.90 GiB` / `77°C` |

> **在线 2D RLS 收敛记录**：实测日志显示 `dflash2-rls` 自动收敛至各上下文物理曲线（64k `theta0=19.70 ms, theta1=2.96 ms`；128k `21.24 / 3.17 ms`；256k `24.51 / 3.90 ms`），128k/256k 全程 `graph reallocs (changed size) = 0`。

#### (2) 纯 `Q8_0` 128k / 256k 复测全表（对比 Phase 6.1 基线）

| 档位与温度 | 拓扑 / KV / `-ub` | `pp` (`t/s`) | 3 深度 Needle `tg` *(ms/step · 命中)* | 高熵摘要 `tg` *(ms/step)* | 代码生成 `tg` *(ms/step)* | 7900 XT 显存 | MI50 显存 / 结温 | 对比 Phase 6.1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **纯 `Q8_0` 128k `t=0.0`** | `6-17,23` / `K8V4` / `1024` | `1,185.9` | **`75.75`** (`61.18 ms` · **3/3 ✅**) | **`48.30`** (`44.00 ms`) | **`63.91`** (`55.41 ms`) | `18.01 GiB` ✅ | `14.26 GiB` / `85.0°C` ✅ | Needle **`+24.6%`** · 摘要 **`+11.5%`** · 代码 **`+17.0%`** |
| **纯 `Q8_0` 128k `t=1.0`** | `6-17,23` / `K8V4` / `1024` | `1,188.1` | **`79.83`** (`65.14 ms` · **3/3 ✅**) | `41.69` (`40.24 ms`) | **`62.90`** (`48.27 ms`) | `18.01 GiB` ✅ | `16.48 GiB` / `87.0°C` ✅ | 交互态 128k 破 `79.8 t/s` |
| **纯 `Q8_0` 256k `t=0.0`** | `6-17` / `K8V4` / `512` | `815.4` | **`76.93`** (`66.55 ms` · **3/3 ✅**) | **`47.37`** (`45.62 ms`) | **`59.49`** (`57.93 ms`) | `18.25 GiB` ✅ | `14.23 GiB` / `88.0°C` ✅ | Needle **`+43.8%`** · 摘要 **`+33.8%`** · 代码 **`+32.2%`** |
| **纯 `Q8_0` 256k `t=1.0`** | `6-17` / `K8V4` / `512` | `814.0` | **`75.88`** (`70.39 ms` · **3/3 ✅**) | **`45.66`** (`46.16 ms`) | **`54.61`** (`49.68 ms`) | `18.25 GiB` ✅ | `14.23 GiB` / `92.0°C` ⚠️* | 256k 全 `Q8_0` 稳定 `45.7–75.9 t/s` |

> *注：第 4 组纯 `Q8_0` 256k `t=1.0` 紧接第 3 组零冷却背靠背连续执行 230k Prefill，被动散热 MI50 累积蓄热至 `92.0°C`；连续高强度纯 `Q8_0` 256k 生产运行需保证 MI50 主动风道。

---

## 三、Phase 6.6（路线 A 单用户极限延迟 + `-np 2/4` 并发优化）深度剖析与实测

### 3.1 热点剖析与关键源码改动

通过 `GGML_CUDA_INK2_TRACE=2` 剖析 1,620 次 Decode kernel launch 分布，结合 `-np 2/4` 实机崩溃与吞吐定位，落地 5 项核心优化（全部具备独立环境变量回退开关）：

1. **`fwht.cu` HIP DPP + `ds_swizzle` 蝶形旋转（`GGML_CUDA_INK2_FWHT_DPP=1`）**：
   - 为 `head_dim=128` 零 LDS Hadamard 旋转引入原生 DPP 蝶形：`h=1` 用 `QUAD_PERM_1032`，`h=2` 用 `QUAD_PERM_2301`，**`h=4` 用精确 `ds_swizzle(0x101F)`**（关键避坑：AMD `ROW_HALF_MIRROR` 计算的是 `lane ^ 7` 而非 `lane ^ 4`），`h=8` 用 `ROW_ROR_8`，`h=16` 用 `ds_swizzle(0x401F)`。
   - GPU Fatbin 实证：`gfx1100` 上 `fwht.cu.o (USE_DPP=1)` 实现 `dpp=540, ds_swizzle=360, ds_bpermute=0`（彻底清零昂贵的跨 lane `ds_bpermute_b32`）；当开启 SWA `Q8_0` 使每步 FWHT 调用从 `32 → 192` 次时收益成倍放大。
2. **三路注意力输入 RMSNorm 融合（`GGML_CUDA_INK2_FUSE_V2=1`）**：
   - 在 `src/models/inkling2.cpp` 显式展开三路前置图节点使 3 对 `(RMS_NORM, MUL)` 形成连续 6 节点子图；针对循环层 `ggml_gallocr` 对前置 `control` 缓冲区做同基址原地复用（`ds[b]->data == xs[b2]->data, b2 < b`）的问题，在 `inkling2-fused.cu` 实现 `ink2_rms_norm3_mul_kernel<SEQ>`（`ncols==2048` 寄存器单趟读 + `SEQ=true` 按行顺序分支安全路径，拒绝一切非同基址偏移重叠）。
   - 实测全部 28 个三路输入层 100% 命中 `FUSED RMS_NORM x6`，单步 Decode launch 从 `1620 → 1564`（**`-56` 次/步**）。
3. **40 层 SWA KV `Q8_0` 正交开关（`INKLING2_SWA_KV_Q8=1`）**：
   - 在 `src/llama-kv-cache-iswa.cpp` 新增独立开关，仅将 40 层 SWA KV 量化为 `Q8_0/Q8_0`，与 `INKLING2_GLOBAL_KV_Q8=k8v4` 正交共存；每槽位省显存 `~75–115 MiB`（`-np 4` 直省 **`~450 MiB`**），并将 `PARTIAL_ONLY` Checkpoint 体积减半（`~162 → ~87 MiB`）。
4. **`n_tokens=9..32` 阶梯 MoE 路由与微基准突破（`GGML_CUDA_INK2_MOE_F16=16` + `MOE_SITU_MAX_B=15`）**：
   - 早期通过 `mmvq.cu` `blockIdx.z` 扩展 `ink2_moe_mmvq_situ` 至 `n_tokens=31`，但在 `n_tokens=8,16,24,28,32` 实机微基准扫描中发现：`blockIdx.z=4` 会重复读 4 次专家权重，而 RDNA3 WMMA 核 `ink2_moe_f16` 早在 **`n_tokens=16`** 起即大幅超越 `MMQ+SITU` 与 `mmvq_situ`：

| `n_tokens` | 旧配置 (`MOE_F16=32, SITU_MAX_B=8`) | `SITU_MAX_B=16` (`MOE_F16=32`) | **新默认 `MOE_F16=16, SITU_MAX_B=15`** | 对比旧配置提升 |
| :---: | :---: | :---: | :---: | :---: |
| `pp8` (`-np 1 × 8`) | `250.4 t/s` (`31.9 ms`) | `250.1 t/s` | `250.5 t/s` (`31.9 ms`) | 保持 `mmvq_situ` 最优 |
| **`pp16` (`-np 2 × 8`)** | `317.8 t/s` (`50.3 ms`) | `332.4 t/s` (`+4.6%`) | **`363.3 t/s` (`44.0 ms`)** | **`+14.3%` (`-6.3 ms`)** |
| **`pp24` (`-np 4 × 6`)** | `337.2 t/s` (`71.2 ms`) | `337.2 t/s` | **`396.5 t/s` (`60.5 ms`)** | **`+17.6%` (`-10.7 ms`)** |
| **`pp28` (`-np 4 × 7`)** | `386.5 t/s` (`72.4 ms`) | `385.1 t/s` | **`456.8 t/s` (`61.3 ms`)** | **`+18.2%` (`-11.1 ms`)** |
| **`pp32` (`-np 4 × 8`)** | `503.5 t/s` (`63.6 ms`) | `503.5 t/s` | **`505.7 t/s` (`63.3 ms`)** | 保持 WMMA 满载最优 |

   - 因此最终确立三段最优路由：`1..8` 走 `mmvq_situ (z=1)`、`9..15` 走 `mmvq_situ (z=2)`、`16+` 在 `gfx1100` 无缝切换至 WMMA `ink2_moe_f16`（`gfx906` 自动由 `amd_wmma_available` 门控隔离）；同时在 `fattn-rdna3-gqa3.cu` 修复多 tile `n_tiles_dst` 并提升 `REG_MAX_Q=16`。
5. **`-np 2/4` 跨槽位统一投机合批（`INKLING2_NP_SYNC_DRAFT=1` + `INKLING2_NP_MAX_VERIFY_TOKENS=32`）**：
   - **根因诊断**：Inkling-2-Mini 采用循环短卷积混合记忆（`llama-memory-hybrid-iswa.cpp`，`n_rs_seq = 8`），`split_equal(n_ubatch, !unified, n_keep_tail = 9)` 要求批次内所有活跃解码槽位具有**完全相同的 Token 数**；一旦各槽位因自适应 RLS / 冷却 / `ngram-mod` 产出不同草稿长度，`split_equal` 即触发 `remaining < 9` 将批次强制拆回单槽位串行前向（吞吐归零、HIP Graph 频繁重建）。同时实测证实开启 `-kvu` 虽放宽 `sequential` 限制，但在并发预填充与解码交错时会把预填充从 `~1,400 t/s` 拖慢至 `150 t/s`（`~10×` 降速）。
   - **精准解法**：在 `common/speculative.cpp` 与 `tools/server/server-context.cpp` 中，当 `n_active > 1` 时暂停单槽位自适应差异并在入批前将所有活跃文本解码槽位的 `spec_draft`（及 `spec_draft_q`）统一对齐至最小长度。无需 `-kvu`，即可 100% 合并为单个 ubatch（`-np 2` 为 `16` tokens、`-np 4` 为 `32` tokens，正中 `MOE_F16=16` WMMA 甜点！）。
6. **Roofline 理性否决项——2-bit LM Head 粗筛**：
   - 200k 词表 `Q8_0` LM Head 权重仅 `435 MB`，RX 7900 XT 实测理论耗时约 `0.67 ms`（不足单步 `33–40 ms` 的 `1.8%`），且粗筛仅适用于 `temp == 0` 贪婪解码（`temp > 0` 拒绝采样需全词表 logits），还需常驻 `~110 MiB` 额外显存；综合收益/显存比不具性价比，明确否决。

### 3.2 Gate G2 验收结果

| 门禁项 | 实测指标 | 结果 |
| :--- | :--- | :---: |
| **GPU Fatbin ISA 审计** | `fwht.cu.o [gfx1100]`: `dpp=540, ds_swizzle=360, ds_bpermute=0`；`ink2_rms_norm3_mul [gfx1100/gfx906]`: `ds_bpermute=0` | ✅ PASS |
| **Decode Launch 计数** | `FUSE_V2=0`: `1620` → `FUSE_V2=1`: **`1564`**（`-56` launches/step，28 组 `FUSED RMS_NORM x6` 全命中） | ✅ PASS |
| **双卡 `test-backend-ops`** | `ROCm0` & `ROCm1` `FLASH_ATTN_EXT_BANDED` / `MUL_MAT_ID` / `RMS_NORM` 全部 **6/6 OK** | ✅ PASS |
| **NMSE 校验（含 `n_tokens=16`）** | `moe_situ` (`240` + `88` 组) `max nmse = 3.06e-14 / 6.74e-15`，全算子 0 异常 | ✅ PASS |
| **16K KLD（F16 SWA）** | `Mean KLD = 0.006528 ± 0.000250`（`< 0.008`）、`Same Top-1 = 97.58%`（`≥ 97.0%`） | ✅ PASS |
| **16K KLD（`SWA Q8_0` + `FUSE_V2`）** | `Mean KLD = 0.007006 ± 0.000274`（`< 0.008`）、`Same Top-1 = 97.44%`（`≥ 97.0%`）、`PPL = 2.7178`（金标 `2.7168`） | ✅ PASS |

### 3.3 路线 A 单用户全档实测（`NativeFP4-Q8`，对比 Phase 6.5）

| 档位与配置 | 增量 `pp` (摘要/代码) | Needle `tg` *(ms/step · 命中)* | 高熵摘要 `tg` *(ms/step)* | 代码生成 `tg` *(ms/step)* | 7900 XT 显存 | MI50 显存 / 结温 | 对比 Phase 6.5 关键增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **64k 单卡 `F16 SWA` `t=0.0`** | `1,384.6` / `942.5` | **`119.60`** (`40.74 ms` · **3/3 ✅**) | **`72.76`** (`29.70 ms`) | **`99.25`** (`33.81 ms`) | `18.91 GiB` ✅ | `0.01 GiB` / `40°C` | 代码 **`+9.6%`** · Needle **`+5.3%`** |
| **64k 单卡 `Q8 SWA` `t=0.0`** | **`1,511.7`** / **`1,029.9`** | **`134.02`** (**`40.53 ms`** · **3/3 ✅**) | `65.72` (**`28.53 ms`**) | `84.91` (**`33.37 ms`**) | **`18.79 GiB` ✅** | `0.01 GiB` / `41°C` | 增量 `pp` **`+9.2%`** · Needle **`134.0 t/s`** · 显存 **`-0.12 GiB`** |
| **64k 单卡 `Q8 SWA` `t=1.0`** | **`1,527.1`** / **`1,021.0`** | `114.17` (**`42.11 ms`** · **3/3 ✅**) | **`67.01`** (`29.05 ms`) | **`95.83`** (`37.48 ms`) | **`18.79 GiB` ✅** | `0.01 GiB` / `42°C` | 增量 `pp` **`+10.7%`** · 代码 **`+12.8%`** |
| **128k 双卡 `Q8 SWA` `t=0.0`** | **`1,107.0`** / **`814.0`** | **`127.74`** (`44.01 ms` · **3/3 ✅**) | `61.98` (**`31.65 ms`**) | **`82.40`** (`34.77 ms`) | **`18.65 GiB` ✅** | `2.34 GiB` / `59°C` | Needle **`+18.1%`** · 摘要 **`-2.02 ms/step`** · 显存 **`-0.22 GiB`** |
| **128k 双卡 `Q8 SWA` `t=1.0`** | **`1,106.6`** / **`817.4`** | `112.85` (**`45.83 ms`** · **3/3 ✅**) | `58.91` (**`30.27 ms`**) | `86.16` (**`36.54 ms`**) | **`18.65 GiB` ✅** | `2.34 GiB` / `65°C` | 增量 `pp` **`+8.5%`** · 延迟 **`-1.65~2.19 ms/step`** |
| **256k 双卡 `Q8 SWA` `t=0.0`** | **`703.5`** / **`577.6`** | `95.88` (**`50.59 ms`** · **3/3 ✅**) | `62.54` (`44.32 ms`) | `74.98` (**`43.05 ms`**) | **`18.19 GiB` ✅** | `5.00 GiB` / `76°C` | 延迟 **`-1.93~2.42 ms/step`** · 增量 `pp` **`+5.8%`** |
| **256k 双卡 `Q8 SWA` `t=1.0`** | **`700.4`** / **`574.0`** | **`101.01`** (`54.04 ms` · **3/3 ✅**) | **`52.73`** (**`35.56 ms`**) | **`73.04`** (`43.10 ms`) | **`18.19 GiB` ✅** | `5.00 GiB` / `78°C` | 256k `t=1.0` Needle 首破 **`101.0 t/s` (`+19.3%`)** |

> **关键消融结论**：在 `fwht.cu` DPP 消除旋转开销后，`INKLING2_SWA_KV_Q8=1` 在 64k 单卡上不仅释放 `120 MiB` 显存、令多轮增量预填充加速 `+9.2% ~ +10.7%`，而且三项任务的单步延迟（`40.53 / 28.53 / 33.37 ms`）**全面优于 F16 SWA**。

### 3.4 `-np 2` / `-np 4` 四象限并发 A/B 实测（全部满足 `≤ 19.0 GiB` 生产红线）

> 并发场景统一采用 `-ub 512` 与 `--ctx-checkpoints 1` 显存护栏（实测 `-ub 1024` 在多槽位下会额外占用 `~1.2 GiB` 计算缓冲并触发 `hipblasCreate` OOM）。每组包含混合阶段（每槽 `~5.3k` 并发预填充 + 256 token 解码）与纯并发解码阶段（全槽位同步解码 256 token）。

| 并发拓扑 (`-ub 512`) | Phase 6.5 基线（纯并发解码 / 混合 / Graph 复用 / 7900 XT 显存） | **Phase 6.6 全栈（纯并发解码 / 混合 / Graph 复用 / 7900 XT 显存）** | **纯并发解码跃升** | **7900 XT 显存变化** |
| :--- | :--- | :--- | :---: | :---: |
| **64k `-np 2`** (`0-21,23`) | `74.23 t/s` (`38.18`/slot) · 混合 `67.26` · 复用 `92–110` · `19.14 GiB` ⚠️ | **`79.45 t/s`** (`41.41`/slot) · 混合 `65.14` · 复用 **`182–205`** · **`18.93 GiB` ✅** | **`+7.0%`** | **`-0.21 GiB`**（拉回红线内） |
| **128k `-np 2`** (`0-19,23`) | `72.51 t/s` (`36.78`/slot) · 混合 `61.42` · 复用 `67–76` · `19.07 GiB` ⚠️ | **`85.32 t/s`** (`44.78`/slot) · 混合 **`64.98`** · 复用 **`165–188`** · **`18.86 GiB` ✅** | **`+17.7%`** | **`-0.21 GiB`**（拉回红线内） |
| **64k `-np 4`** (`0-20,23`) | `82.27 t/s` (`20.90`/slot) · 混合 `48.60` · 复用 `36–40` · `18.48 GiB` ✅ | **`115.15 t/s`** (`29.76`/slot) · 混合 **`53.19`** · 复用 **`157–158`** · **`18.02 GiB` ✅** | **`+40.0%`** | **`-0.46 GiB`** |
| **128k `-np 4`** (`0-19,23`) | `80.59 t/s` (`20.66`/slot) · 混合 `44.19` · 复用 `34–39` · `19.18 GiB` ⚠️ | **`106.85 t/s`** (`28.36`/slot) · 混合 **`54.86` (`+24.1%`)** · 复用 **`165`** · **`18.74 GiB` ✅** | **`+32.6%`** | **`-0.44 GiB`**（拉回红线内） |

- 四组并发场景 MI50 峰值结温稳定在 **`46–63°C`**（远低于 `88°C` 红线），HIP Graph 复用率提升 **`1.9×–4.5×`**，`changed size reallocs = 0`。

---

## 四、生产脚本同步与一键启动用法

全部已验证开关及 `-np 1/2/4` 自适应拓扑与 `-ub 512` 护栏已同步至 `scripts/production/*.sh`（提交 `2b8f406`），支持第 4 参数或 `NP` 环境变量一键切换并发槽位数：

```bash
# 单用户默认（64k 自动单卡零跳 -ub 1024；128k 0-21,23；256k 0-19,23）
bash scripts/production/inkling2-dual-fp4q8-64k.sh
bash scripts/production/inkling2-dual-fp4q8-128k.sh
bash scripts/production/inkling2-dual-fp4q8-256k.sh

# 多槽位并发（自动切换安全双卡分层 + -ub 512 + --ctx-checkpoints 1 + 跨槽位投机对齐）
bash scripts/production/inkling2-dual-fp4q8-64k.sh  8080 127.0.0.1 65536  4
bash scripts/production/inkling2-dual-fp4q8-128k.sh 8080 127.0.0.1 131072 4
```

---

## 五、后续可选路线（路线 B，均非阻塞）

1. **128k 单卡零跳边界探索**：评估 `DFlash2` `Q4_K` 轻量化 + `blk.22` 精细量化（严守 16K `KLD < 0.008`）是否可释放 `~0.8 GiB` 令 128k 单用户全驻留 7900 XT。
2. **盘活 64k 空闲 MI50 32GB**：在 64k 单卡零跳模式下，利用完全空闲的 MI50 32GB（`0.01 GiB / 20W`）独立挂载多模态视觉编码器（`mmproj`）或本地 Embedding/RAG 服务。

---

## 六、终版门禁复验补记（2026-11-30，仓库 `e88d4ba`）

本报告发布后，在最终二进制上重新执行了四步门禁（构建、终版核函数、贪心一致性、Checkpoint 拆分、并发/功耗），完整数据见 **[终版门禁复验与投机确定性归因报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md)**，要点如下：

- **终版核函数**：`fwht` gfx1100 `dpp=540 / swizzle=360 / ds_bpermute=0`；launch `1620 → 1564（−56）`；双卡 ops `6/6`；`gate` NMSE 在 `T=1` 为 `~1e-12`、`T>1` 为 `3.9e-5`（与 `FUSE_V2`/`GATE_MT` 无关，属批次路径差异）；16K KLD 复测 `0.005522`（F16 SWA）/ `0.005902`（SWA Q8_0）——**注意 p66 金标自 `1104133` 起已改为对称 `-b 8`，与本报告 3.2 节的旧金标值不可直接比较**。
- **贪心一致性**：`gate_p65_identity` 仍然失败，但经 `P65/P66 = 0→1` 六级二分与预热复测证实 **`P65/P66=0` 基线同样失败**（只投机 1 token 也复现），非本阶段回归；根因是 `Q=1` 解码核与 `Q≥2` 验证核的跨路径数值差异。此前“同配置两次运行分叉”已定位为**每进程首次推理效应**，预热后进程内/跨进程逐字一致。
- **Checkpoint 回退**：`PINNED=1/EQUAL=0` 与 `PINNED=0/EQUAL=1` 均通过；both-on 首轮 `rewind_exact_match=False` 在专项 save/restore 探针中 **3/3 未复现**（`cache_n=17520`），既非“确定性交互缺陷”也无“前缀丢失”证据；TTFT 收益全部来自 `EQUAL=1`。
- **并发/功耗**：`195W/270W` 墙下 `-np 2/4` 纯并发 `+12.7% ~ +30.7%`，p66 全拓扑 `≤ 18.93 GiB`（p65 基线 3/4 组越 `19.0 GiB` 红线），MI50 峰值结温 `≤66 °C`；`-np 4` 的 ±10% 波动由草稿接受率驱动（同配置复跑 `114.3 t/s ≈ 归档 115.15`），5 Hz 采样下 7900XT `p95 ≈ 264–277 W` 贴墙、峰值 `311–332 W`。

> 因此本报告第 3.2 节的性能/质量结论维持有效；转正阻断点改为**首次推理一致性修复 + 跨路径门禁口径重定义**（逐字跨路径一致本身不可达，不得作为判据）。

### 6.1 矩阵补测（`64k/128k/256k × -np 1/2/4`）

`e88d4ba` 上补测了并发矩阵，详见 **[64k / 128k / 256k × `-np 1/2/4` 并发矩阵实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_64k_128k_256k_并发矩阵实测报告_2026-11-30.md)**。要点：

| 上下文 | `np=1` | `np=2`（聚合 / 单流） | `np=4`（聚合 / 单流） |
| :--- | ---: | ---: | ---: |
| 64k | **`132.47`**（单卡 7900XT）/ `128.55`（双卡） | `94.15 / 49.77` | **`111.97 / 30.18`** |
| 128k | **`121.59`** | `81.11 / 41.13` | **`104.51 / 27.58`** |
| 256k | **`101.01`** | 不可行（OOM） | 不可行（OOM） |

- 单用户 64k 最优是**单卡零跳**（`132.47 t/s`，MI50 完全空闲 `0.01 GiB / 20 W`）；双卡因 PCIe 往返慢约 `3%`。
- `np=4` 聚合吞吐高于 `np=2`，但单流下降 `25–40%`；`64k np4` 显存本次达 `19.00 GiB`（临界）。
- `256k np≥2` 在 `graph_reserve` 申请 `5.43 GiB` 计算缓冲时 OOM，当前版本不支持。
