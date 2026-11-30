# Inkling-2-Mini（Dual-AMD-Lab 异构双卡）阶段六：异构双卡最佳结果审计复核与内核/框架深度优化实测报告

> **日期**：2026-11-27  
> **硬件平台**：`Dual-AMD-Lab`（`lab-host`，GPU 0 = AMD Instinct MI50 32GB `gfx906` PCI `0c:00.0`；GPU 1 = AMD Radeon RX 7900 XT 20GB `gfx1100` PCI `0f:00.0`）  
> **定制引擎**：`src/llama.cpp-inkling2-amd`（分支 `inkling2-amd`，阶段五 Plus 基线 `ade9e9c` → 阶段六提交 **`64ed096`**，11 个修改文件双架构 `gfx906;gfx1100` **0 警告**编译）  
> **生产红线**：RX 7900 XT 峰值显存 `≤ 19.0 GiB`、MI50 最高结温 `≤ 88°C`（单请求基线）、多深度大海捞针 100% 命中、`K8V4` 16K 长上下文 `Mean KLD < 0.008`

---

## 一、阶段五 Plus 最佳结果独立审计与复核结论

针对阶段五 Plus（`ade9e9c`）在 `Q8_0` 128k/256k 与 `UD-Q4_K_M` 128k/256k 取得的四组最佳成绩，本阶段逐行复核了原始服务端日志、1 Hz 硬件遥测 CSV、算子微基准与 C++/HIP 源码，并完成以下闭环补测（原始日志见 `artifacts/phase6/stage1/`）：

### 1.1 真实性与可信度复核总结
1. **底层数据 100% 硬件真实**：阶段五 Plus 的 `pp`（Prefill 吞吐）、VRAM 峰值、结温/功耗采样、大海捞针命中与算子微基准均与 `server.log`、`telemetry.log` 和 `test-backend-ops` 逐条吻合，无造假或口径拼凑。
2. **揭示并闭环的 6 项透明度注记**：
   - **合成重复文本对 `tg` 的放大效应**：阶段五 Plus 长上下文基准使用两句英文重复 1,960 / 3,850 次的 raw `/completion` 提示词，使 `DFlash2` 平均步长升至 `4.10–4.70`；本阶段新增 **真实非重复 C++ 代码库（`113,859` / `229,502 tokens`，`/v1/chat/completions` 三任务：10%/50%/90% 多深度检索 + 高熵架构总结 + C++20 代码生成）** 作为真实工作负载基准；
   - **`dub=64` 显存推算实测闭环**：阶段五 Plus 中 5 组用例实跑于 `dub=512`，本阶段对 `Q8 128k`（`18.19 → 17.50 GiB`，`-0.69 GiB`）、`Q4 128k`（`17.87 → 16.41 GiB`，`-1.46 GiB`）与 `Q4 256k`（`18.35 → 17.66 GiB`，`-0.69 GiB`）完成实机验证，误差 `≤ 0.01 GiB`；
   - **16K 长上下文 KLD 复核（49K tokens）**：将 `K8V4` 精度验证从 `n_ctx=4096` 升级至 **`n_ctx=16384`（3 chunks = 49,152 tokens 公开技术源码）**，实测 `F16` 基线 `PPL = 2.0069`，`Q8_0` KV `Mean KLD = 0.004863`（`Same Top-1 = 98.30%`），**`K8V4` KV `Mean KLD = 0.005699 ± 0.000179`（远低于 `0.008` 红线）、`Same Top-1 = 98.06%`、`ΔPPL = +0.0021`**；
   - **`Opt-1A=1 vs 0` 贪婪回归与文档修正**：实测前 **68 个 token 100% 比特一致**（第 68 token 处因 MI50 FP32/FP16 与 7900 XT WMMA FP16 舍入打破极近分平局，后续语义完全连贯、零卷积状态串扰）；同步修正[阶段五 Plus 实施计划](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化升级实施计划_2026-11-27.md#L200)中关于 `r_l` 拆分的旧描述（实际为 `r_l` 整体与 `blk.5/23` 的 `ffn_post_conv` 共驻 `ROCm1`，零额外 PCIe 跳数）；并顺带修复 [llama-context.cpp](../src/llama.cpp-inkling2-amd/src/llama-context.cpp#L766-L769) 一处 `enum llm_fused_op` vs `enum ggml_op` 遗留误比对告警；
   - **`INKLING2_DSPARK_ADAPTIVE=1` 对 `DFlash2` 空转修复**：原 `DFlash2` 未重写 `accept()`，阶段六已补齐 `INKLING2_DFLASH2_ADAPTIVE=1` 动态降档与冷却；
   - **`PR #32407` 旋转调度核实**：上游 K/V 旋转代码已位于 `fattn-mma-f16.cuh:2405`，但仅在 `nstages > 1` 时激活（RDNA3 单阶段加载未走该分支）。

---

## 二、阶段六三阶段优化落地架构（`64ed096`）

### Stage 1：零改码配置红利扫测（`dub=64` 解锁 `-ub 1024` + `GQA3=32`）
- 借助 `--spec-draft-n-ubatch 64` 释放的 `~0.70 GiB` 7900 XT 显存，率先验证 `Q8 128k` 与 `Q4 256k` 可在 `< 18.0 GiB` 下直接启用 `-ub 1024` 叠加 `GGML_CUDA_INK2_FA_GQA3=32`：零改码即令 `Q8 128k pp` 从 `880.4 → 1,186.7 t/s (+34.8%)`、`Q4 256k pp` 从 `802.1 → 1,191.3 t/s (+48.5%)`。

### Stage 2：框架级 `DFlash2` 深度优化
- **Stage 2A（纯 SWA 尾部窗口裁剪，`INKLING2_DFLASH_SWA_TAIL_ONLY=1` 默认开启）**：
  - 核查 `dflash2-Inkling-2-Mini-Q8_0.gguf` 元数据证实其全部 5 层均为纯 `SWA=2048`（`sliding_window_pattern = [True, True, True, True, True]`）且 `build_inject()` 完全无状态；
  - 新增 [`llama_model_is_swa_all`](../src/llama.cpp-inkling2-amd/src/llama-model.cpp#L3876-L3890)、[`common_speculative_swa_prefill_window`](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L3840-L3875) 并在 [server-context.cpp](../src/llama.cpp-inkling2-amd/tools/server/server-context.cpp#L4715-L4740) 中跳过早于提示词末尾 `n_swa + n_ubatch + 64` 的全部草稿 Prefill 注入（128k 跳过 `97.4%`、256k 跳过 `98.7%` 无效 `dub=64` 注入调用），同时确保 `--ctx-checkpoints 2` 的末尾检查点与生成起点拥有 100% 比特一致的完整 2048 窗口 KV 缓存；
  - **等价性实测**（`24,259 tokens` 真实代码提示词，[s2_swa_tail_equiv.log](../artifacts/phase6/stage23/s2_swa_tail_equiv.log)）：`SWA_TAIL_ONLY=0 vs 1` 输出 **`592/592` 字符 100% 比特一致**、接受数完全一致（`109 vs 109`）。
- **Stage 2B（`DFlash2` 自适应动态 `n_max` 与低接受率退火，`INKLING2_DFLASH2_ADAPTIVE=1` 默认开启）**：
  - 在 [`common_speculative_impl_draft_dflash2`](../src/llama.cpp-inkling2-amd/common/speculative.cpp#L1810-L1955) 中新增 `accept()` 回调与每序列 EMA 统计，当接受草稿数 EMA 跌破 `0.85` 时自动降档至 `n_max=4`（兼容多序列等长块约束），跌破 `0.35` 时冷却 `16` 步直跑单步解码。

### Stage 3：HIP 内核级三大突破
- **Stage 3A（RDNA3 WMMA 支持动态 `q_pos` 接管 `n_q=4..8` 验证批）**：
  - 利用 `launch_fattn` 闲置的 `m0` 参数（`m0 < 0` 标记 `q_pos`，[fattn-common.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-common.cuh#L1464)）在 [fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L1049-L1135) 中完整贯通动态 `q_pos`（含 `q_pos_min` 远场快路径与 `q_tile_max` 提前截断），并在 [fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L767-L824) 中对 `Q->ne[1] >= GGML_CUDA_INK2_MMA_FAR_MIN_Q`（默认 `4`）放开 RDNA3 WMMA + Stream-K，无需任何新 `.cu` 模板实例。
- **Stage 3B（`block_q4_0` 单次读入半块重写 + IEEE-754 FP16 Magic-Bias 精确解包）**：
  - 在 [fattn-common.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-common.cuh#L93-L128) 引入零精度损失的 IEEE-754 FP16 Magic-Bias 向量化解包（`Q4_0`: `(0x6400 | n) - 0x6408`；`Q8_0`: `(0x6400 | (q ^ 0x80)) - 0x6480`）；
  - 重写 [fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L623-L742) 与 [fattn-mma-f16.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-mma-f16.cuh#L583-L660) 的 `Q4_0` 加载器为 **每线程单次读入 16 元素半块**（`d` 读减半、`qs` 读减半、全局访存指令直降 50%）。
- **Stage 3C（长 KV 自动 `GQA3=32` + RDNA3 Stream-K 阈值 `90%`）**：
  - [fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L259-L280) 未显式指定 `GGML_CUDA_INK2_FA_GQA3` 时自动对 `n_kv >= 4096` 选 `32`、短 SWA 选 `16`（长文提速 +22% 且 SWA 零回退）；
  - [fattn-common.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-common.cuh#L1357-L1376) 对 RDNA3 长 KV（`ntiles_KV >= 128`）将 Stream-K 触发阈值由 `75%` 提至 `90%`，彻底消除 `ub=512` 的 24% CU 空转波尾。

---

## 三、单元测试与 HIP 算子微基准验证

### 3.1 自动化回归测试（全部 PASS，双卡 0 失败）
| 回归项 | 覆盖规模 | 日志来源 | 结果 |
| :--- | :--- | :--- | :---: |
| `FLASH_ATTN_EXT_BANDED`（MI50 `ROCm0`） | 125 组（含 `dyn_pos=1` `n_q=1,4,8` `Q8_0/Q4_0/K8V4`） | `artifacts/phase6/stage23/unit_rocm0_fa_banded.log` | **125/125 PASS** |
| `FLASH_ATTN_EXT_BANDED`（7900 XT `ROCm1`） | 125 组（覆盖新 WMMA `q_pos` + 单读 `Q4/Q8` 核） | `artifacts/phase6/stage23/unit_rocm1_fa_banded.log` | **125/125 PASS** |
| `MUL_MAT_ID`（双卡 `ROCm0` & `ROCm1`） | 各 1,187 组 | `unit_rocm{0,1}_mmid.log` | **1187/1187 PASS** |
| `test-chat` 模板与工具调用 | 全模板套件 | `unit_test_chat.log` | **ALL PASS** |
| 16K 长上下文 KLD（`Q8_0` 模型） | `n_ctx=16384`，49K tokens | `artifacts/phase6/stage1/t1_3_kld16k_k8v4.log` | **`K8V4 Mean KLD = 0.005699`** |

### 3.2 RX 7900 XT（`ROCm1`）`FLASH_ATTN_EXT_BANDED` 算子微基准突破
原始日志：[perf_rocm1_default_minq4.log](../artifacts/phase6/stage23/perf_rocm1_default_minq4.log)（对照 `MMA_FAR_MIN_Q=1` 与 `tile_only` 证实默认 `MIN_Q=4` 在全 `n_q` 区间为全局最优）：

| 算子场景（`d=128, H=24, H_kv=8, mask=0`） | 阶段五 Plus (`ade9e9c`) | 阶段六 (`64ed096`) | 实测增益 |
| :--- | :---: | :---: | :---: |
| **`K8V4` 128k 8-tok 验证批**（`n_q=8, n_kv=131072, dyn_pos`） | `2,007.7 us` (`6.41 TFLOPS`) | **`1,082.9 us` (`11.90 TFLOPS`)** | **延迟 `-46.1%` / `+85.4%`** |
| **`K8V4` 256k 8-tok 验证批**（`n_q=8, n_kv=262144, dyn_pos`） | `~4,015 us` (`~6.4 TFLOPS`) | **`1,993.7 us` (`12.93 TFLOPS`)** | **延迟 `-50.3%` / `2.01×`** |
| **`Q4_0` 128k 8-tok 验证批**（`n_q=8, n_kv=131072, dyn_pos`） | `2,018.0 us` (`6.38 TFLOPS`) | **`927.2 us` (`13.90 TFLOPS`)** | **延迟 `-54.1%` / `2.18×`** |
| **`Q8_0` 128k 8-tok 验证批**（`n_q=8, n_kv=131072, dyn_pos`） | `1,855.7 us` (`6.94 TFLOPS`) | **`1,228.2 us` (`10.49 TFLOPS`)** | **延迟 `-33.8%` / `+51.1%`** |
| **`Q4_0` 256k 单步解码**（`n_q=1, n_kv=262144, dyn_pos`） | `1,408.7 us` (`2.29 TFLOPS`) | **`948.2 us` (`3.40 TFLOPS`)** | **延迟 `-32.7%` / `+48.6%`** |
| **`K8V4` 256k 单步解码**（`n_q=1, n_kv=262144, dyn_pos`） | `1,538.9 us` (`2.09 TFLOPS`) | **`1,275.1 us` (`2.53 TFLOPS`)** | **延迟 `-17.1%` / `+20.7%`** |
| **`Q4_0` 52k Prefill**（`n_q=1024, n_kv=52224`） | `27,719.2 us` (`23.71 TFLOPS`) | **`19,603.8 us` (`33.52 TFLOPS`)** | **延迟 `-29.3%` / `+41.4%`** |
| **`K8V4` 128k Prefill（`ub=512` vs `1024`）** | `ub=512` 无 Stream-K 掉速 `~32%` | **`29.92` vs `30.36 TFLOPS`** | **`ub=512` 达 `ub=1024` 的 `98.5%`** |

---

## 四、异构双卡全档位端到端实测对比

原始日志位于 `artifacts/phase6/stage23/`（合成与真实多任务脚本：[p6_stage23_verify_and_bench.sh](../scripts/benchmarks/phase6/p6_stage23_verify_and_bench.sh)）。所有用例结束后双卡空闲显存均回归基线（MI50 `0.01 GiB` / 7900 XT `0.06 GiB`）。

### 4.1 合成同题对照（100% 沿用阶段五 Plus 提示词与 50% Needle）

| 档位与生产配置 | 阶段五 Plus `pp / tg` | 阶段六 `pp / tg` | `pp` 增幅 | 单验证步硬件延迟变化 | 7900 XT 峰值显存 | MI50 峰值 / 结温 | Needle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0` 128k** (`6-17,23 + Opt-1A + K8V4 + ub=1024`) | `884.4` / `62.98 t/s` | **`1,215.2`** / **`70.08 t/s`** | **`+37.4%`** | `72.0 → 64.7 ms` (**`-10.1%`**) | **`17.96 GiB`** | `14.26 GiB` / **`80.0°C`** | ✅ HIT |
| **`Q8_0` 256k** (`6-17 + Opt-1A + K8V4 + ub=512`) | `657.1` / `46.78 t/s` | **`838.0`** / **`52.85 t/s`** | **`+27.5%`** | `84.9 → 68.7 ms` (**`-19.1%`**) | **`18.21 GiB`** | `14.25 GiB` / **`87.0°C`** | ✅ HIT |
| **`UD-Q4_K_M` 128k** (`0-19,23 + K8V4 + ub=1024`) | `1,477.3` / `77.35 t/s` | **`1,591.4`** / **`75.61 t/s`**\* | **`+7.7%`** | `54.7 → 48.4 ms` (**`-11.6%`**) | **`16.41 GiB`** | `4.17 GiB` / **`75.0°C`** | ✅ HIT |
| **`UD-Q4_K_M` 256k** (`0-19,23 + K8V4 + ub=1024`) | `806.5` / `62.29 t/s` | **`1,210.6`** / **`72.67 t/s`** | **`+50.1%`** | `68.0 → 54.6 ms` (**`-19.6%`**) | **`18.04 GiB`** | `4.17 GiB` / **`78.0°C`** | ✅ HIT |

> \* 注：`UD-Q4_K_M` 128k 合成用例单步验证延迟实际由 `54.73 ms` 降至 **`48.37 ms (-11.6%)`**（在相同接受率 `98/198` 下等效 `88.2 t/s`），因该次草稿接受波动为 `93/209 (44.5%)` 而录得 `75.61 t/s`；在下方真实非重复代码库多任务中，该档位三项任务 `tg` 全面净提速 **`+16.3% ~ +20.5%`**。

### 4.2 真实非重复 C++ 代码库多任务实测（`/v1/chat/completions`，`reasoning_effort=low`）
语料由公开 `llama.cpp` 源码拼接构建（128k 档 **`113,859 tokens`**，256k 档 **`229,502 tokens`**），零重复，于 10% / 50% / 90% 深度注入 3 枚独立锚点并顺序执行三类任务（后两任务复用 KV 前缀）：

| 档位与版本 | 冷启 `pp` (`t/s`) | 3 深度 Needle (10/50/90%) & `tg` | 高熵架构总结 `tg` | C++20 代码生成 `tg` | 7900 XT 峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q8_0` 128k（Stage 1 阶段五 Plus 基线） | `873.1` | `46.25 t/s` (`35.0%`) | `39.54 t/s` (`26.6%`) | `48.55 t/s` (`36.4%`) | `17.55 GiB` |
| **`Q8_0` 128k（阶段六 `64ed096`）** ⭐ | **`1,200.0` (`+37.4%`)** | **3/3 全命中** · **`56.82 t/s` (`+22.9%`)** | **`43.33 t/s` (`+9.6%`)** | **`54.12 t/s` (`+11.5%`)** | **`18.03 GiB`** |
| `UD-Q4_K_M` 128k（Stage 1 阶段五 Plus 基线） | `1,453.3` | `60.00 t/s` (`36.1%`) | `44.98 t/s` (`21.4%`) | `67.51 t/s` (`39.4%`) | `16.40 GiB` |
| **`UD-Q4_K_M` 128k（阶段六 `64ed096`）** ⭐ | **`1,590.8` (`+9.5%`)** | **3/3 全命中** · **`69.77 t/s` (`+16.3%`)** | **`54.21 t/s` (`+20.5%`)** | **`80.07 t/s` (`+18.6%`)** | **`16.46 GiB`** |
| **`UD-Q4_K_M` 256k（阶段六 `64ed096`）** ⭐ | **`1,211.8`** *(230k 仅 189s)* | **3/3 全命中** · **`67.09 t/s`** (`42.7%`) | **`52.94 t/s`** (`30.8%`) | **`66.15 t/s`** (`39.6%`) | **`18.08 GiB`** |
| **`Q8_0` 256k（阶段六 `64ed096`）** ⭐ | **`825.8`** *(230k 仅 278s)* | **3/3 全命中** · **`53.51 t/s`** (`45.0%`) | **`35.35 t/s`** (`25.6%`) | **`45.97 t/s`** (`39.2%`) | **`18.27 GiB`** |

> **关键结论**：四档真实超长上下文多深度检索取得 **12/12（100%）全命中**；在 230k 真实代码库深度下，`UD-Q4_K_M` 依然跑出 **`pp 1,212 / 代码生成 66.2 t/s`**，`Q8_0` 跑出 **`pp 826 / 检索 53.5 / 代码生成 46.0 t/s`**，全档位 7900 XT 显存稳控于 `16.41–18.27 GiB`（余量 `0.73–2.59 GiB`）。

---

## 五、生产脚本升级与交付状态

全部 6 个双卡生产脚本已升级至阶段六默认参数并通过 `bash -n` 与非回环 `LLAMA_API_KEY` 守卫自测，同时同步至 `./scripts/production/`：
- 统一启用 `INKLING2_DFLASH_SWA_TAIL_ONLY=1`、`INKLING2_DFLASH2_ADAPTIVE=1`、`GGML_CUDA_INK2_MMA_FAR_MIN_Q=4`（以及内核内置长 KV 自动 `GQA3=32` 与 Stream-K `thresh=90`）；
- 解锁高吞吐微批默认值：[inkling2-dual-q8-64k.sh](../scripts/production/inkling2-dual-q8-64k.sh)、[inkling2-dual-q8-128k.sh](../scripts/production/inkling2-dual-q8-128k.sh)、[inkling2-dual-q4-256k.sh](../scripts/production/inkling2-dual-q4-256k.sh) 默认升级至 **`-ub 1024`**；[inkling2-dual-q8-256k.sh](../scripts/production/inkling2-dual-q8-256k.sh) 保持 `-ub 512` 以兼顾 256k Stream-K 高速（`838 t/s`）、显存余量（`18.21 GiB`）与 MI50 结温红线（`87.0°C ≤ 88°C`）。
