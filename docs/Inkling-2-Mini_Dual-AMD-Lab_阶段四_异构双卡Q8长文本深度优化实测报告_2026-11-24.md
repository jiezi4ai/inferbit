# Dual-AMD-Lab 主机 Inkling-2-Mini 异构双卡 `Q8_0` 长文本（64k / 128k / 256k）深度优化实测报告（阶段四）

> - **报告日期**：2026-11-24
> - **目标主机**：`Dual-AMD-Lab`（Ubuntu 24.04.5 LTS，ROCm 6.3.3，Mesa RADV 25.2.8，**PCIe 4.0 x8 P2P** `14.3 GB/s`）
> - **异构双卡硬件**（ROCm 顺序；Vulkan 后端下设备编号相反）：
>   - **GPU 0 (`ROCm0` / `Vulkan1`, PCI `0c:00.0`)**：AMD Instinct MI50 32GB（`gfx906`，Wave64，1024 GB/s HBM2，`32,752 MiB`）
>   - **GPU 1 (`ROCm1` / `Vulkan0`, PCI `0f:00.0`)**：AMD Radeon RX 7900 XT 20GB（`gfx1100`，Wave32，~800 GB/s GDDR6 + 80 MB Infinity Cache，WMMA，`20,464 MiB`，生产显存红线 `≤ 19.0 GiB`）
> - **目标模型与基线**：`Inkling-2-Mini-lbf16-Q8_0.gguf`（`25.86 GiB`）+ `dspark-Inkling-2-Mini-Q8_0.gguf`（`0.37 GiB`），基于 [llama.cpp-inkling2-amd](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd) 双架构构建 `build-hip-dual`（`gfx906;gfx1100`，提交 `4faccd0` → `9c8045b` → `a0ed9fc`，**0 编译警告**）
> - **核心 KV 策略**：优先采用 **“40 个 SWA 滑动窗口层保 F16 + 8 个全局注意力层走原生 `Q8_0`”** 的混合保真方案（`INKLING2_GLOBAL_KV_Q8=1`，零 `to_fp16` 临时转换缓冲）

---

## 一、四阶段演进全景与核心战果总览

### 1.1 四阶段演进全景（`Inkling-2-Mini Q8_0`, 25.86 GiB）

| 演进里程碑 | 64k Prefill / Decode | 128k Prefill / Decode | 256k (235k) Prefill / Decode | 7900 XT 显存峰值 (64k / 128k / 256k) |
| :--- | :---: | :---: | :---: | :---: |
| **主线基线（HIP `-sm layer`）** | `~361` / `21.2 t/s` *(短文)* | ❌ OOM / 坍塌 | ❌ 不可运行 | 超红线 |
| **单卡 MI50 黄金对照** | `451.4` / `31.5 t/s` | ❌ 显存吃紧 | ❌ OOM | — *(MI50 64k 已 `28.8 GiB`)* |
| **阶段三最优（`6-17` + DSpark）** | `944.5` / `70.3 t/s` | `807.4` / `39.9 t/s` *(无 DSpark)* | ❌ **OOM (~22.4 GiB)** | `17.98` / `18.81` / ❌ OOM |
| **阶段四最终 v2（混合 `Q8_0` KV）** ⭐ | **`953.6` / `77.8 t/s`** | **`748.1` / `60.5 t/s`** *(带 DSpark)* | **`495.3` / `28.8 t/s`** | **`16.95` / `18.00` / `18.72 GiB`** |

> **总体跨度**：相比主线双卡 HIP，吞吐累计提升 **`3.5× ~ 4×`**；相比阶段三最优基线，64k Decode 再提 **`+10.7% ~ +11.1%`** 且省 `1.03 GiB`，128k 首次装下 DSpark 使 Decode 暴涨 **`+51.6%`** 且再省 `0.81 GiB`，256k 从 OOM 直接解锁并保持 `495 t/s` Prefill 与 100% 大海捞针命中。

### 1.2 阶段四各实验组明细（对比阶段三基线）

全部 64k / 128k / 256k 目标**全项达成并严守 `RX 7900 XT ≤ 19.0 GiB` 显存红线**，且 60k / 120k / 235k 三档 50% 深度大海捞针（`ZEPHYR-7749-LAUREL`）**100% 精确命中**：

| 上下文档位与方案 | 实测 Prompt 深度 | Prefill (`pp`) | Decode (`tg`) | DSpark 接受率 | MI50 / 7900 XT 显存峰值 | 大海捞针 | 相对阶段三基线变化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **阶段三基线 · 64k + DSpark** (`F16 KV`) | `63,801` | `944.50 t/s` | `70.32 t/s` | 83.3% | `14.61` / `17.98 GiB` | ✅ | 基线 |
| **阶段四 · 64k + DSpark（阶段 B，F16 KV）** | `59,837` | **`959.14 t/s`** | **`78.14 t/s`** | **90.2%** (`92/102`) | `14.60` / `17.77 GiB` | ✅ | **TG `+11.1%`**，7900 XT `-0.21 GiB` |
| **阶段四 · 64k + DSpark（阶段 B+C v2，混合 Q8 KV）** ⭐ | `59,837` | **`953.56 t/s`** | **`77.83 t/s`** | **91.2%** (`93/102`) | `14.49` / **`16.95 GiB`** | ✅ | **TG `+10.7%`**，PP 与 F16 持平（99.4%），7900 XT **`-1.03 GiB`** |
| **阶段三基线 · 128k 无 DSpark** (`F16 KV`) | `100,096` | `807.43 t/s` | `39.92 t/s` | 无 *(显存不足)* | `15.14` / `18.81 GiB` | — | 基线 *(无法开 DSpark)* |
| **阶段四 · 128k + DSpark（阶段 B+C v2，`-ub 512`）** ⭐ | **`119,617`** | **`748.06 t/s`** | **`60.50 t/s`** | **80.2%** (`89/111`) | **`14.82` / `18.00 GiB`** | ✅ | **首次解锁 128k+DSpark，TG `+51.6%`**，7900 XT 反而**再省 `0.81 GiB`**（严守 `≤ 19.0 GiB`） |
| **阶段四 · 256k 解锁（阶段 B+C v2，`-ub 512`）** 🚀 | **`234,907`** | **`495.33 t/s`** | **`28.82 t/s`** | 无 *(留安全余量)* | **`15.47` / `18.72 GiB`** | ✅ | **从 OOM 彻底解锁 256k**，235k 大海捞针 100% 命中，严守 `≤ 19.0 GiB` |

> **关键发现**：`-ub 1024` 在 `128k + DSpark` 实测（`exp4_3_128k_phaseBC_ub1024`）中会使 7900 XT 峰值推高至 `19.74 GiB`（超过 `19.0 GiB` 红线）；采用 **`-ub 512`** 后，7900 XT 峰值回落至 **`18.00 GiB`**（留出 `2.0 GiB` 余量），且在优化后的 v2 内核下 `120k` Prefill 依然高达 `748.06 t/s`、`tg = 60.50 t/s`。

---

## 二、阶段 A → B → C 核心工程优化与热修闭环

### 2.1 三阶段已落地优化项
1. **阶段 A（解析器与上游补丁）**：
   - 同步 PR #32735（[ggml-vulkan.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-vulkan/ggml-vulkan.cpp) & [scale.comp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-vulkan/vulkan-shaders/scale.comp)）解除非连续 `GGML_OP_SCALE` 限制；
   - 修复 [inkling.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/common/parsers/inkling.cpp) 中 `has_response_format` 与 `"[^<]+"` 懒语法误触发问题（`test-chat` 全量通过）。
2. **阶段 B（DSpark 验证批与异构双卡通信/缓冲瘦身）**：
   - **B.1 小批次动态位置 Far-Mode（`n_tokens = 1..8`）**：[inkling2.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/src/models/inkling2.cpp)、[fattn-tile.cuh](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh)、[fattn-vec.cuh](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-vec.cuh)、[ops.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cpu/ops.cpp) 升级为逐 query 行读取 `q_pos[q_idx]`，消除 DSpark `n=4` 验证批退回稠密偏置与丧失 `GQA=3` 的问题（64k TG 直接 `+11.1%`）；
   - **B.2 RDNA3 WMMA MoE `Q8_0` `lds1` 单缓冲**：[inkling2-fused.cu](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu#L1935-L1950) 默认启用 `GGML_CUDA_INK2_MOE_LDS1_Q8=1`；
   - **B.3 双卡本地掩码构造 + `ggml_clamp_inplace`**：[inkling2.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L755-L822) 消除 `ROCm0` ↔ `ROCm1` 跨 PCIe 搬运巨型 F16 掩码并使峰值临时掩码减半；
   - **B.4 DSpark 自适应接受率回退**：[speculative.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/common/speculative.cpp) 新增每序列 EMA 接受率监控与冷却跳过机制。
3. **阶段 C（原生 `Q8_0` KV 零临时缓冲内核 + 混合保真策略）**：
   - [llama-kv-cache-iswa.cpp](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/src/llama-kv-cache-iswa.cpp#L95-L115) 实现 `INKLING2_GLOBAL_KV_Q8=1`（40 个 SWA 层保 F16，8 个全局层用 `Q8_0`）；
   - [fattn-tile.cuh](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh) + [fattn-tile-instance-q8_0.cu](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/template-instances/fattn-tile-instance-q8_0.cu) 实现 MI50 & 7900 XT Decode/Verify 原生 `Q8_0` 加载；
   - [fattn-mma-f16.cuh](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh) + [fattn-mma-f16-instance-q8_0.cu](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-q8_0.cu) + [fattn.cu](file:///home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu) 实现 RDNA3 WMMA 原生 `Q8_0` 加载并将 `ggml_cuda_flash_attn_ext_get_alloc_size` 中的 `to_fp16` 临时显存清零。

### 2.2 实测发现并根治的 MI50 `fattn-tile` 3.62× 性能与编译警告问题（`a0ed9fc`）
- **问题现象**：初版（`v1`）编译 `fattn-tile-instance-q8_0.cu` 时出现 `465` 条 `-Wpass-failed=transform-warning` 未展开警告，且 `Exp 4.1` 显示 MI50 `n_q=1024, n_kv=52224, Q8_0` 耗时 `384.30 ms`（`1.71 TFLOPS`，慢于 F16 `112.46 ms` 达 `3.42×`），拖慢了 64k/128k/256k 端到端 Prefill。
- **根因与热修**：循环初值为运行期 `tid` 导致 LLVM 拒绝展开，叠加局部数组 `q[8]`/`dst_h2[4]` 在 `gfx906` 触发 VGPR 溢出与多次 16-bit 标量访存。改写为**编译期常量迭代次数 `c0` + 纯寄存器 32-bit `memcpy` 加载 + 打包 FP16 `__hmul2`（`v_pk_mul_f16`）**后：
  - 编译警告 **`465 → 0`**；
  - MI50 `n_q=1024, n_kv=52224, Q8_0` 从 `384.30 ms` 骤降至 **`106.03 ms`（`6.20 TFLOPS`，`3.62×` 提速，反超原生 F16 `6.1%`！）**；
  - 235k 端到端 Prefill 速度从 `251.99 t/s` 暴涨至 **`495.33 t/s`（`1.97×`）**，120k Prefill 从 `491.25 t/s` 跃升至 **`748.06 t/s`（`+52.3%`）**！

---

## 三、单算子微基准明细（`Exp 4.1 v2`）

日志存档：[exp4_1_v2_perf_rocm0.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/exp4_1_v2_perf_rocm0.log)、[exp4_1_v2_perf_rocm1.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/exp4_1_v2_perf_rocm1.log)。

| 算子形状 (`d=128, 24/8 heads`) | MI50 (`ROCm0`) F16 | MI50 (`ROCm0`) 原生 `Q8_0` (v2) | 7900 XT (`ROCm1`) F16 | 7900 XT (`ROCm1`) 原生 `Q8_0` (v2) |
| :--- | :---: | :---: | :---: | :---: |
| Prefill `n_q=1024, n_kv=52224` | `112.46 ms` (`5.84 TFLOPS`) | **`106.03 ms` (`6.20 TFLOPS`, +6.1%)** | `30.65 ms` (`21.44 TFLOPS`) | **`31.30 ms` (`20.99 TFLOPS`, 97.9%)** |
| DSpark Verify `n_q=4, n_kv=52224` | `503.41 us` | `784.19 us` *(dyn_pos=1)* | `421.37 us` | `572.71 us` *(dyn_pos=1)* |
| Decode `n_q=1, n_kv=65536` | `422.72 us` | `696.43 us` | `369.75 us` | `388.19 us` |
| Decode `n_q=1, n_kv=131072` | `827.40 us` | `1,371.72 us` | `731.02 us` | `765.31 us` |
| Decode `n_q=1, n_kv=262144` | *(未测)* | `2,739.67 us` | *(未测)* | **`1,509.47 us`** |

- 双卡正确性自检：[test_backend_ops_rocm0.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/test_backend_ops_rocm0.log)（`95/95 OK`）、[test_backend_ops_rocm1.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/test_backend_ops_rocm1.log)（`95/95 OK`）、[test_chat.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/test_chat.log)（全部通过）、[ink2_verify_dual_gpu_q8kv.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/ink2_verify_dual_gpu_q8kv.log)（全融合模式最大 NMSE `2.46e-13`）。

---

## 四、深度结果解读：物理归因与反直觉现象拆解

### 4.1 四大核心收益的底层物理机制

1. **为什么“40 SWA F16 + 8 全局 `Q8_0`”一招打通 128k+DSpark 与 256k？**
   - 在 `6-17` 范式下，RX 7900 XT（20GB）承担了 **6/8 = 75% 的全局注意力层**（`blk.11` 与 `blk.17` 各循环 3 次），全局 KV 是 7900 XT 随上下文线性暴涨的唯一元凶；而 40 个 SWA 层 KV 恒定仅 `~0.34 GiB`。
   - 原生 `Q8_0` 核函数（零 `to_fp16` 临时缓冲）精准将 7900 XT 的全局 KV 砍去 **46.9%**：64k 下显存从 `17.98 → 16.95 GiB`，128k 即便叠加 `0.55 GiB` DSpark 仍仅 **`18.00 GiB`**，256k 稳压在 **`18.72 GiB ≤ 19.0 GiB`**。
   - **精度几乎零损**：60k / 120k / 235k 三档 50% 深度大海捞针 **100% 精确召回**；60k 下 DSpark 草稿接受率在 `Q8_0` KV 下达 **`91.2%`**，不低于 F16 KV 的 `90.2%`，证实全局层 `Q8_0` 量化未扰动长距注意力分布。
2. **DSpark `n=4` 验证批重回 Far-Mode + 自适应冷却实证**：
   - B.1 消除验证批稠密偏置回退与 `GQA=3` 丧失后，64k F16 `tg` 直接由 `70.32 → 78.14 t/s`（`+11.1%`）；128k 叠加 DSpark 后 `tg` 由 `39.92 → 60.50 t/s`（`+51.6%`）。
   - 在 `32k` 抽象总结低接受率负载（[exp4_2b_v2_64k_phaseBC_q8kv_results.log](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/exp4_2b_v2_64k_phaseBC_q8kv_results.log)）中，生成 128 tokens 仅接受 41 个草稿（若无回退理论会发起 `~261` 次草稿），实际 `draft_n` 被 `INKLING2_DSPARK_ADAPTIVE=1` 冷却机制压降至 **`109`**，有效抑制低命中场景的负加速；而在高命中的检索场景则全程满速放行。
3. **全链路已逼近硬件 Roofline 物理极限（理论与实测误差仅 `0.23 ms`）**：
   - 对比 `exp4_4_v2` 中 120k（`tg = 36.65 t/s`, `27.29 ms/tok`）与 235k（`tg = 28.82 t/s`, `34.70 ms/tok`），每 token 实测增量耗时为 **`+7.41 ms`**。
   - 按 `Exp 4.1 v2` 单算子实测核算 8 层全局注意力增量：`2 × (2.74 - 1.37) [MI50] + 6 × (1.51 - 0.77) [7900XT] = 2.74 + 4.44 = 7.18 ms`。
   - **理论单算子增量与端到端实测增量吻合度高达 `97%`（仅差 `0.23 ms`）**，说明全链路除全局 KV 线性扫描外已几乎无软件层冗余开销。

### 4.2 三项反直觉现象拆解

1. **为何单步解码（`n_q=1`）`Q8_0` 未比 F16 快 1.8×，反而略慢？**
   - `Exp 4.1 v2`（`64k`, `n_q=1`）：7900 XT `Q8_0 = 388 us` vs `F16 = 370 us`（慢 5%）；MI50 `Q8_0 = 696 us` vs `F16 = 423 us`（慢 65%）。
   - **根因**：`fattn-tile` 需先在线将 `Q8_0` 反量化为 `half2` 写入 LDS、同步后再读出做点积；在 `n_q=1`（`ncols = 3`）低算术强度下，反量化 ALU + LDS 往返抵消了带宽减半收益（尤其是 MI50 HBM2 本身具备 1024 GB/s 高带宽）；而在 `n_q=1024` Prefill 下，64 列复用了同一份 LDS 数据，反量化成本被摊薄 64 倍，因此 MI50 `Q8_0` 反而比 F16 快 `6.1%`。端到端 64k 仅差 `0.65 ms/tok`（`78.14` vs `77.83 t/s`，`-0.4%`），可忽略。
2. **为何 `128k` 下 `-ub 1024` 不如 `-ub 512`？**
   - 对比 `exp4_3 (ub=1024)` 与 `exp4_3_v2 (ub=512)`：`-ub 1024` 使 `kq_mask_gen` 与 MoE/MLP 中间激活缓冲翻倍，把 7900 XT 峰值推至 `19.74 GiB`（突破 `19.0 GiB` 安全红线，MI50 也升至 `18.38 GiB`）；而 `-ub 512` 仅占 `18.00 GiB` 就足以喂饱 RDNA3 WMMA 与 MI50 Tile 算子，**故 `-ub 512` 为 64k/128k/256k 全档位统一黄金配置**。
3. **32k/60k 总结任务 vs 埋针任务的 `tg` 差异（`44 ~ 78 t/s`）**：
   - 属于 DSpark 投机接受率随文本熵变化的固有规律：开放式摘要/论述熵高（接受率 `38% ~ 50%`，`tg 44 ~ 53 t/s`），事实检索/代码/结构化输出熵低（接受率 `80% ~ 91%`，`tg 60 ~ 78 t/s`）。

---

## 五、硬件 × 量化全景选型分析 & AI Agent / Coding 对比云端 API 定位

### 5.1 显卡与量化版本全景推荐矩阵（综合阶段一至阶段四全部实测）

| 硬件 × 量化组合 | 可用上下文 | 典型实测速度 (`pp` / `tg`) | 精度表现 | 推荐评级与定位 |
| :--- | :---: | :---: | :---: | :--- |
| **异质双卡 + `lbf16-Q8_0`** ⭐<br>(`FAST_DEV=6-17` + DSpark + 混合 Q8 KV) | **64k / 128k / 256k** | 64k: `954 / 77.8 t/s`<br>128k: `748 / 60.5 t/s`<br>256k: `495 / 28.8 t/s` | **近无损最高精度**（60k/120k/235k 大海捞针 100% 命中） | ⭐⭐⭐⭐⭐ **精度优先主力**（复杂重构、疑难 Debug、256k 审计、单会话长上下文深耕） |
| **异质双卡 + `lbf16-UD-Q4_K_M`** ⭐<br>(`FAST_DEV=2-23` + DSpark + 混合 Q8 KV) | **64k / 128k / 256k** | 16k: `2,179` / `tg 74~123 t/s`<br>*(64k/128k 预计 `pp 1,600+/1,200+`, `tg 80~115+`)* | 动态 4-bit 良好（普通任务损 `~0.5~1.5%`，Coding 偶发长尾精度风险） | ⭐⭐⭐⭐⭐ **速度优先主力**（高频多子 Agent、经常冷启动重建上下文的 64k~128k 工作流） |
| **7900 XT 单卡 + `lbf16-UD-Q4_K_M`**<br>(`ROCm1` 独占，可选 DSpark) | **≤ 32k** | 无投机: `1,864~2,482 / 58~73 t/s`<br>*(带 DSpark 预计 `80~120+ t/s`)* | 动态 4-bit 良好 | ⭐⭐⭐⭐ **双卡解耦首选**（短中上下文极速运行，同时腾空 MI50 32GB 跑其它模型/服务） |
| **MI50 单卡 + `lbf16-UD-Q4_K_M`**<br>(`ROCm0` 独占) | 64k / 128k | 64k: `386 / 30.6 t/s`<br>128k: `307~332 / 26.8 t/s` | 动态 4-bit 良好 | ⭐⭐ **保底备选**（仅当 7900 XT 被游戏/图形渲染/其它独占任务占用时启用） |
| **任意硬件 + `Q6_K`** | 单卡 MI50 仅 64k | MI50 单卡 `~31 t/s`（`31.5 GiB` 顶满） | 介于 Q4 与 Q8 之间 | ❌ **直接淘汰**（装不进 7900 XT 20GB，双卡上仅省 `~2 GiB` 却丧失 `Q8_0` 专属 WMMA/MMVQ 算子红利） |

### 5.2 异质双卡 `UD-Q4_K_M` (`2-23`) vs `Q8_0` (`6-17`) 深度权衡

1. **为什么双卡 `UD-Q4_K_M` (`2-23`) 长上下文 Prefill 与 Decode 均大幅领先 `Q8_0` (`6-17`)？**
   - `Q8_0 (6-17)` 受 7900 XT 20GB 限制，只能将 12 层循环核（75% 计算量、6/8 全局层）放快卡，MI50 保留的 2 个全局层在 52k+ Prefill 时耗时甚至超过 7900 XT 的 6 个全局层；
   - `UD-Q4_K_M (2-23)` 可将 **22/24 层（95.8% 计算量，含全部 8/8 全局注意力层）** 全部放入 7900 XT，MI50 仅剩 2 个非循环 SWA 入口层，因此长上下文 `pp` 可快 **`1.6× ~ 1.9×`**（冷启动 TTFT 几乎砍半），`tg` 快 **`1.4× ~ 1.5×`**。
2. **`UD-Q4_K_M` 相对 `Q8_0` 的质量损失有多大？**
   - **普通对话/总结（损失很轻）**：Unsloth Dynamic `UD-Q4_K_M` 通过 imatrix 将 Attention 投影、Router、共享专家、Embedding、Output Head 及无损 `lbf16` 的 144 个循环门控均保留在 `Q6_K/Q8_0/BF16`，常规评测相对 `Q8_0` 仅退化约 **`0.5% ~ 1.5%`**；
   - **Coding & AI Agent 场景（需警惕长尾精确度）**：受 Inkling-2-Mini **3× 循环核误差迭代累积**、**128 专家细粒度路由边界漂移**以及 **代码/Diff/JSON 工具调用“断崖式”容错**影响，`Q8_0` 在复杂多文件修改、严苛 Schema 工具调用与深层 Bug 定位上的一次通过率与稳定性更优。
   - *(如需定量实测本模型 Q4 vs Q8 精确差异，可在 `Dual-AMD-Lab` 运行 `llama-perplexity --kl-divergence` 获取 KL 散度与 `same-top1%`。)*

### 5.3 本地双卡 `Q8_0` 速度在云端旗舰 API 坐标系中的定位（AI Agent / Coding 口径）

| 服务 / 方案 | 生成速度 `tg` (tok/s) | 64k 冷启动 TTFT | 128k 冷启动 TTFT | 256k 冷启动 TTFT | 多轮 Agent 增量 TTFT<br>*(前缀缓存命中, +1.5k 新 token)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek 官方 API** (`V3 / R1`) | `25 ~ 45 t/s` *(高峰常 20~35)* | `~5 ~ 15 s` | `~10 ~ 25 s` | *(上限 128k)* | `~1 ~ 3 s` |
| **Claude API** (`Sonnet 4.x / Opus`) | Sonnet `50 ~ 80 t/s`<br>Opus `30 ~ 55 t/s` | `~4 ~ 12 s` | `~8 ~ 20 s` | *(200k 上限)* | `~1 ~ 3 s` |
| **Gemini API** (`2.5 Pro / Flash`) | Pro `70 ~ 130 t/s`<br>Flash `150 ~ 250+ t/s` | `~3 ~ 8 s` | `~6 ~ 15 s` | `~12 ~ 30 s` | `~1 ~ 2 s` |
| **本机双卡 `Q8_0` (`6-17`)** | **64k: `77.8 t/s`**<br>**128k: `60.5 t/s`**<br>**256k: `28.8 t/s`** | **`~63 s`** (`954 t/s`) | **`~160 s`** (`748 t/s`) | **`~474 s`** (`495 t/s`) | **64k: `~1.8 s`**<br>**128k: `~2.5 s`**<br>**256k: `~4.5 s`** |
| **本机双卡 `UD-Q4_K_M` (`2-23`, 估算)** | **64k: `~100+ t/s`**<br>**128k: `~80+ t/s`** | **`~35 ~ 40 s`** | **`~90 ~ 110 s`** | **`~250 ~ 300 s`** | **64k~128k: `~1 ~ 2 s`** |

- **生成速度 (`tg`)**：64k（`77.8 t/s`）与 128k（`60.5 t/s`）已**显著快于 DeepSeek 官方 API（`1.5× ~ 2.5×`）、持平 Claude Sonnet 并快于 Claude Opus**，且具备零网络抖动、零 429 限流与 100% 本地代码隐私优势；256k（`28.8 t/s`）与 DeepSeek 常规速率相当。
- **冷启动 vs 多轮热运行**：冷启动 Prefill（`63 s / 160 s / 474 s`）是相对云端集群（`5,000~20,000+ t/s`）的物理算力短板；但在 Coding Agent 90%+ 轮次的**前缀缓存命中（Warm Prefix Cache）**场景下，每轮仅计算追加的 `500~3,000` 增量 token，64k/128k 首字延迟仅 **`1.8 ~ 2.5 s`**，互动体验直逼云端旗舰 API。
- **本地长上下文 Agent 两条实战守则**：
  1. **严格保持 Append-Only 前缀**：严禁在 System Prompt 顶部注入动态时间戳、变动文件树或乱序工具定义，避免击穿 KV 前缀缓存触发分钟级冷重算；
  2. **按冷启动频率切换主力**：单会话长对话深耕同一代码库（缓存命中 > 85%）首选 **双卡 `Q8_0` (`6-17`, 128k)**；高频开新会话/多子 Agent 频繁冷读大仓库优先 **双卡 `UD-Q4_K_M` (`2-23`)**。

---

## 六、生产选型矩阵、后续 ROI 建议与环境清理确认

### 6.1 生产档位选型推荐矩阵

| 使用场景 | 推荐脚本 | 关键参数 | 预期性能 (`pp` / `tg`) | 7900 XT 显存余量 |
| :--- | :--- | :--- | :---: | :---: |
| **日常 64k 极速高精** | [inkling2-dual-q8-64k.sh](file:///home/user/sandbox/inkling-2-mini-deployment/scripts/production/inkling2-dual-q8-64k.sh) | F16 KV（或加 `INKLING2_GLOBAL_KV_Q8=1` 再省 1 GiB）+ DSpark + `-ub 512` | `954 ~ 1091` / `45 ~ 78 t/s` | `2.2 ~ 3.0 GiB` |
| **长文档/代码库 128k 主力** ⭐ | [inkling2-dual-q8-128k.sh](file:///home/user/sandbox/inkling-2-mini-deployment/scripts/production/inkling2-dual-q8-128k.sh) | `INKLING2_GLOBAL_KV_Q8=1` + DSpark + `-ub 512` | `748 ~ 959` / `45 ~ 61 t/s` | **`2.0 GiB`** |
| **超长上下文 256k 检索/分析** | [inkling2-dual-q8-256k.sh](file:///home/user/sandbox/inkling-2-mini-deployment/scripts/production/inkling2-dual-q8-256k.sh) | `INKLING2_GLOBAL_KV_Q8=1` + `-ub 512`（默认关 DSpark） | `495 ~ 737` / `29 ~ 37 t/s` | **`1.3 GiB`** |

### 6.2 后续优化（阶段 D / E）投入 ROI 判断
- **高性价比微调（低改动、按需优先）**：
  1. **256k 尝试解锁 DSpark**：当前 256k 7900 XT 峰值 `18.72 GiB`（距 20GB 物理上限余 `1.26 GiB`），通过 `--ctx-checkpoints 0` 或进一步压缩 256k 掩码缓冲（省 `~256 MiB`），有望塞入 `0.55 GiB` DSpark 将 256k `tg` 从 `28.8 t/s` 推至 `~45 t/s`；
  2. **非对称每卡全局 KV 精度（MI50 保 F16 + 7900 XT 用 `Q8_0`）**：MI50 在 256k 仍空闲 `16.5 GiB`，其 2 个全局层保 F16 可在 256k 解码省 `~2.2 ms/tok`（`28.8 → ~30.8 t/s`，`+6%`）。
- **中低性价比（阶段 D / E，工程复杂度高、边际收益收敛）**：
  1. **阶段 E（Prefill 1F1B 流水线）**：仅优化长文本无缓存冷启动 Prefill（理论 `+15% ~ 25%`），但当前 120k 已 `748 t/s`、235k 已 `495 t/s`，除非高频执行 200k+ 冷启动阅读，否则暂无需投入；
  2. **阶段 D（MI50 Vega20 MMQ / 权重折叠）**：MI50 仅承担 25% 算力（12/48 步），受阿姆达尔定律限制对双卡端到端提升封顶 `≤ 5% ~ 8%`。

### 6.3 归档与远端清理确认
- **全量日志存档**：全部 31 份实测日志已归档至 [artifacts/phase4/](file:///home/user/sandbox/inkling-2-mini-deployment/artifacts/phase4/)；远端同步、编译与压测脚本存档于 [scripts/benchmarks/phase4/](file:///home/user/sandbox/inkling-2-mini-deployment/scripts/benchmarks/phase4/)。
- **压测后显存归零确认**：`Dual-AMD-Lab` MI50（`0c:00.0`）空闲 `10.38 MiB`、RX 7900 XT（`0f:00.0`）空闲 `58.25 MiB`，无残留 `llama-server` 进程。
