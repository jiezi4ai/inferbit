# Dual-AMD-Lab 主机 Inkling-2-Mini 部署与优化实战报告（阶段三：方案 C —— 异构双卡多切分范式与 Q8_0 极限探索）

> - **报告日期**：2026-11-23
> - **目标主机**：`Dual-AMD-Lab`（Ubuntu 24.04.5 LTS，ROCm 6.3.3，Mesa RADV 25.2.8，PCIe 4.0 x8 P2P 单向实测 `14.3 GB/s`）
> - **异构双卡硬件**：
>   - **GPU 0 (`ROCm0` / `Vulkan1`, PCI `0c:00.0`)**：AMD Instinct MI50 32GB（`gfx906` / Vega 20，60 CU，Wave64，1024 GB/s HBM2，4 MB L2，无矩阵核，`32,752 MiB` VRAM）
>   - **GPU 1 (`ROCm1` / `Vulkan0`, PCI `0f:00.0`)**：AMD Radeon RX 7900 XT 20GB（`gfx1100` / RDNA3，84 CU，Wave32，~800 GB/s GDDR6 + 80 MB Infinity Cache @ 3.2 TB/s，FP16/INT8 WMMA 矩阵核，`20,464 MiB` VRAM）
> - **目标模型**：
>   - 对照 Benchmark：`Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`（15.41 GiB）
>   - 生产标准测试：`Inkling-2-Mini-Q8_0.gguf`（25.91 GiB）→ 无损门控转换版 `Inkling-2-Mini-lbf16-Q8_0.gguf`（25.86 GiB）
>   - 投机草稿模型：`dspark-Inkling-2-Mini-Q8_0.gguf`（0.37 GiB，`general.architecture = dflash`）
> - **引擎构建**：`llama.cpp-inkling2-amd` 双架构构建 `build-hip-dual`（`-DAMDGPU_TARGETS="gfx906;gfx1100"`，本地提交 `7c5cd66` → `9913b84` → `b3fde9b`）

---

## 一、核心结论与目标达成度总览

本阶段围绕 **“异构双卡四大分割范式全景对比 + 方案 A/B 全量优化融合 + 双卡零拷贝 DFlash/DSpark 投机加速 + `Q8_0` 64k/128k 生产实流验证”** 展开，**全部核心性能与显存目标均超额达成**：

| 评测维度 | 预期冲击目标 | 方案 C 异构双卡实测最佳成绩 | 相对对照基线增益 | 达成结论 |
| :--- | :---: | :--- | :--- | :---: |
| **`UD-Q4_K_M` 异构双卡 Prefill (`pp`)** | `≥ 1,000 tok/s` | **`pp2048 = 2,342.54 tok/s`**<br>**`pp16384 = 2,178.67 tok/s`** (`2-23`) | 较 `-sm layer -ts 32/20` (`638.8`) 提升 **`3.67×`**；甚至小幅超越方案 A 7900XT 单卡 (`2,302.5`) | ✅ **超额达成 (`2.34×`)** |
| **`UD-Q4_K_M` 异构双卡 Generation (`tg`)** | `≥ 70 tok/s` | 纯自回归 `tg128 = 69.27 tok/s`<br>**双卡 DSpark 实流：`74.15 ~ 122.88 tok/s`**（均值 `96.6 tok/s`） | 较 `-sm layer -ts 32/20` (`38.34`) 提升 **`1.93× ~ 3.21×`** | ✅ **超额达成** |
| **`Q8_0` 异构双卡 Prefill (`pp`)** | `≥ 800 tok/s` | `6-17`（64k 生产配置）：**`pp2048 = 1,440.37 tok/s`**<br>`6-20` 极限窗口：**`pp2048 = 1,514.75 tok/s`**<br>64k 实流：`pp16k = 1,155.38`, `pp64k = 944.50 tok/s` | 较主线双卡 HIP (`382.69`) 提升 **`3.76× ~ 3.96×`**；较单卡 MI50 `Q8_0` (`858.20`) 提升 **`+67.8% ~ +76.5%`** | ✅ **超额达成 (`1.80×~1.89×`)** |
| **`Q8_0` 异构双卡 Generation (`tg`)** | `≥ 50 tok/s` | 纯自回归 **`tg128 = 55.28 tok/s`** (`6-17`)<br>**双卡 DSpark 实流：`56.47 ~ 82.92 tok/s`**（64k 埋针 **`70.32 tok/s`**） | 较主线双卡 HIP (`21.22`) 提升 **`2.61× ~ 3.91×`**；较单卡 MI50 `Q8_0` 64k (`31.53`) 提升 **`2.23×`** | ✅ **超额达成（纯自回归即破 50+）** |
| **双卡显存红线与 64k/128k 稳定性** | RX 7900 XT `≤ 19.0 GiB` | 64k + DSpark 峰值：MI50 `14.61 GiB` / **7900 XT `17.98 GiB`**<br>128k 峰值：MI50 `15.14 GiB` *(原录 `25.63 GiB` 经阶段四复核为前序 `exp2_4b` 释放残留)* / **7900 XT `18.81 GiB`** | 64k 大海捞针 **100% 精确命中 `ZEPHYR-7749-月桂叶`**；128k `100,096` tok 稳定跑完 `pp=807.43 / tg=39.92` | ✅ **严格守住红线** |

---

## 二、核心工程改造、跨代内核融合与无损权重校验

### 2.1 源码级五大关键突破（`llama.cpp-inkling2-amd`）
在完整继承方案 A（`gfx1100` 13 类融合算子、4-Query `ink2_depth_mix`、RDNA3 WMMA `fattn-mma-f16` 与 `ink2_moe_f16`、设备端 DSpark）与方案 B（`gfx906` 融合算子解锁、无分支 `ue4m3`、`fattn-tile` `rel_f` Far-Mode、动态位置 `set_far_pos` 单步 Far-Decode + 原生 `GQA=3`）基础上，方案 C 新增 5 项核心源码改造（对应本地提交 `7c5cd66`、`9913b84`、`b3fde9b`）：

1. **解锁 `Inkling-2-Mini` 专属异构 MoE 张量并行（`-sm tensor`）**：
   - 修改 [src/llama-arch.cpp](../src/llama.cpp-inkling2-amd/src/llama-arch.cpp#L1650-L1656) 放行 `LLM_ARCH_INKLING2`；
   - 在 [src/llama-model.cpp](../src/llama.cpp-inkling2-amd/src/llama-model.cpp#L544-L563)（`llama_meta_device_get_split_state`）中将占 94% 权重的 128 专家 MoE 层（`ffn_gate_up_exps.weight` 走 `SPLIT_AXIS_1`、`ffn_down_exps.weight` 走 `SPLIT_AXIS_0`，固定 `tc.rotation = 0` 支持 `-ts 1/3` 异构配比）跨双卡张量并行，仅占 6% 权重的 Attention / ShortConv / Loop Gate / Output 设为 `MIRRORED`；
   - 在 [ggml/src/ggml-backend-meta.cpp](../src/llama.cpp-inkling2-amd/ggml/src/ggml-backend-meta.cpp#L853-L864) 修复 `handle_flash_attn_ext_banded` 对 `MIRRORED` 与空槽位 `src[5]` 的校验，并在 [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L525-L532) 让 `Meta(ROCm0,ROCm1)` 正确触发 `far_probe`。
2. **修复循环模型 `-sm layer` 的 24→48 物理/访问层映射与 `create_tensor` 尾声层错位 Bug**：
   - 在 [src/llama-model.cpp](../src/llama.cpp-inkling2-amd/src/llama-model.cpp#L1846-L1924) 改为先按 24 个物理层切分，再通过 `pimpl->dev_layer[il] = phys_dev[hparams.loop_layer(il)]` 映射全部 48 个访问槽位；
   - **关键排障修复（`b3fde9b`）**：在 [src/llama-model.cpp](../src/llama.cpp-inkling2-amd/src/llama-model.cpp#L2645-L2654) 的 `llama_model_base::create_tensor` 中，将 `pimpl->dev_layer.at(tn.bid)` 修正为 `pimpl->dev_layer.at(hparams.loop_visit(tn.bid))`，根除了原先尾声物理层 `blk.18..23` 被误索引到第 1 轮循环卡（访问槽 `18..23`）而导致快卡 OOM 与跨卡拷回的底层隐患。
3. **首创“循环核整块驻留快卡窗口切分”（`INKLING2_FAST_DEV_LAYERS`）与双卡零拷贝 DFlash 共址**：
   - 支持逗号分隔多区间配置（如 `"6-17"`、`"6-18"`、`"6-20"`、`"2-23"`）将 3× 循环核 `blk.6..17`（占 50% 物理层权重却承担 **75% 全图计算量**）锁定在快卡 RX 7900 XT（`ROCm1`），实现循环核 36 步内部 **0 PCIe 通信**；
   - 通过 `INKLING2_OUTPUT_DEV=1` 及在 [src/models/inkling2.cpp](../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L185-L190) 将 `tok_norm`（`9 KB`）共址至 `dev_output`（`ROCm1`），使 `output.weight`、`tok_norm`、DSpark 4 个目标特征抽取层（`il = 12, 24, 36, 48`）、`layer_inp_dev`、`dspark_head_c`（`55 MiB`）与草稿模型（`-devd ROCm1`）**100% 驻留 RX 7900 XT 本地显存，特征收集 0 字节经过 PCIe**。
4. **跨代内核反哺：为 `gfx1100` 解锁方案 B 单步动态位置 Far-Decode 与原生 `GQA=3`**：
   - 修改 [ggml/src/ggml-cuda/fattn.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L693-L696) 与 [ggml/src/ggml-cuda/fattn-tile.cuh](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L1457-L1467)，使 `ROCm1`（`gfx1100`）在 `n_tokens >= 2` 走 RDNA3 WMMA `fattn-mma-f16`，在 `n_tokens == 1` 长上下文单步解码时同样走动态位置 Far-Decode + 原生 `GQA=3`（100% 复用 HIP Graph）。
5. **解锁 `Q8_0` 专家 `GGML_CUDA_INK2_MOE_RPB` 调优**：
   - 修改 [ggml/src/ggml-cuda/mmvq.cu](../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/mmvq.cu#L1169-L1203) 将 `MOE_RPB` 支持从 `NVFP4` 扩展至 `Q8_0`。

### 2.2 双卡算子自检、融合数值精度与 `lbf16-Q8_0` 无损校验
- **双卡 `test-backend-ops -o FLASH_ATTN_EXT_BANDED`**：
  - `ROCm0`（MI50 `gfx906`）：**83/83 全部通过（OK）**；
  - `ROCm1`（RX 7900 XT `gfx1100`）：**83/83 全部通过（OK）**（含 `n_q=1, n_kv=33792, dyn_pos=1` 动态位置 Far-Decode）。
- **双卡同进程融合算子数值精度校验（`GGML_CUDA_INK2_VERIFY=1`）**：
  - 全部 13 类融合算子（`gate` `4.39e-13`、`mix` `1.11e-13`、`situ` `1.06e-14`、`clip` `9.55e-15`、`wnorm` `9.04e-15`、`moe_situ` `4.89e-15`、`dconv` `4.2e-15`、`gate_tail` `2.66e-15`、`relbias`/`q8group`/`sconv_full` 均为 `0`），**0 NaN，全部远优于 `< 1e-11` 标准**。
- **`Inkling-2-Mini-Q8_0.gguf` 144 个 Loop Gate 无损 `BF16` 转换**：
  - 实测校验 `144` 个 `loop_*_ctrl_{down,gain,forget}.weight` 张量 **`non_zero_low16 = 0`（100% Bit-Exact 无损）**，压缩体积 `54.00 MiB`，耗时 `40.7 s` 生成 `/path/to/models/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf`（`25.8568 GiB`）。

---

## 三、阶段 I：`UD-Q4_K_M` 异构双卡多分割范式对照 Benchmark（vs 方案 A & B 单卡）

统一评测参数：`-ngl 99 -fa 1 -b 2048 -ub 1024 -p 512,2048,4096,16384 -n 128 -r 2`（模型 `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`，15.41 GiB）。

### 3.1 四大切分范式与单卡上下界横向对比

| 实验组 | 引擎与分割范式 | 物理层 / 访问步分布 (MI50 : 7900XT) | 跨卡通信特征 | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pp16384 (tok/s) | tg128 (tok/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1.0a** *(方案 A 基线)* | RX 7900 XT 单卡 (`ROCm1`, `-ub 512`) | `0 : 24` 层 (`0 : 48` 步) | 0 次 | 2,448.17 | 2,302.45 | 2,345.52 | 2,154.41 | 72.76 |
| **Exp 1.0b** *(方案 B 基线)* | MI50 32GB 单卡 (`ROCm0`, `-ub 1024`) | `24 : 0` 层 (`48 : 0` 步) | 0 次 | — | 645.40 | — | 580.80 | 43.89 |
| **Exp 1.1** *(范式 IIa)* | 双卡 `-sm layer -ts 32/20` (按容量切分) | 物理 `15 : 9` 层 (`33 : 15` 步) | 切穿循环核 (5 次跃迁) | 562.93 | 638.81 | 632.86 | 549.43 | 38.34 |
| **Exp 1.2** *(范式 IIb)* | 双卡 `-sm layer -ts 9/15` (快卡优先前缀) | 物理 `9 : 15` 层 (`15 : 33` 步) | 切穿循环核 (5 次跃迁) | 811.63 | 867.21 | 850.59 | 802.17 | 47.11 |
| **Exp 1.3a** *(范式 IIIa)* | 双卡 `-sm tensor -ts 1/1` (对称张量并行) | MoE `256 : 256` 维 | 48 次 AllReduce/tok | 653.59 | 665.55 | 644.08 | 586.06 | 37.25 |
| **Exp 1.3b** *(范式 IIIb)* | 双卡 `-sm tensor -ts 1/3` (异构 25%:75%) | MoE `128 : 384` 维 | 48 次 AllReduce/tok | 780.16 | 762.31 | 741.95 | 673.86 | 38.49 |
| **Exp 1.4a** *(范式 IV)* | 双卡 `INKLING2_FAST_DEV_LAYERS="6-19"` | 物理 `10 : 14` 层 (`10 : 38` 步) | 循环核 0 通信 | 1,296.28 | 1,462.66 | 1,448.19 | 1,377.59 | 55.19 |
| **Exp 1.4b** *(范式 IV)* | 双卡 `INKLING2_FAST_DEV_LAYERS="6-23"` | 物理 `6 : 18` 层 (`6 : 42` 步) | 仅 1 次跃迁 | 1,439.91 | 1,679.73 | 1,649.79 | 1,540.99 | 61.82 |
| **Exp 1.4c** *(范式 IV)* | 双卡 `INKLING2_FAST_DEV_LAYERS="3-23"` | 物理 `3 : 21` 层 (`3 : 45` 步) | 仅 1 次跃迁 | 1,820.22 | 2,212.71 | 2,185.57 | 2,053.07 | 68.06 |
| **Exp 1.4d** ⭐ *(范式 IV 极限)* | **双卡 `INKLING2_FAST_DEV_LAYERS="2-23"`** | **物理 `2 : 22` 层 (`2 : 46` 步 = `4.2%:95.8%`)** | **循环核 0 通信 + 仅 1 次跃迁** | **1,913.43** | **2,342.54** | **2,319.76** | **2,178.67** | **69.27** |

### 3.2 Exp 1.5b：`UD-Q4_K_M` 异构双卡（`2-23`）+ `ROCm1` 零拷贝共址 DFlash/DSpark 实流冲刺
配置：`INKLING2_FAST_DEV_LAYERS="2-23" GGML_CUDA_INK2_MOE_F16=16 -md dspark-Inkling-2-Mini-Q8_0.gguf -ngld 99 -devd ROCm1 --spec-type draft-dspark --spec-draft-n-max 3`（关闭主模型 `--backend-sampling`，生成 `512` tokens，`temperature=0.0`）：

| 测试负载 | 有效生成长度 | 草稿接受数 / 生成数 | 接受率 | 实测生成速度 (`tg`) | 对比纯自回归 (`69.27`) 增益 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cpp_algorithms`** (C++20 算法实现) | 512 tok | `374 / 408` | **91.7%** | **`122.88 tok/s`** | **`+77.4%`** |
| **`sql_schema`** (PostgreSQL 建模与分析 SQL) | 512 tok | `325 / 554` | **58.7%** | **`92.72 tok/s`** | **`+33.9%`** |
| **`technical_essay`** (长篇技术架构论述) | 512 tok | `278 / 697` | **39.9%** | **`74.15 tok/s`** | **`+7.0%`** |

> **关键发现**：① 必须使用 `--spec-draft-n-max 3`（验证批 `n=4`），避免 `n_max=8` 导致后半段低准确率草稿拖慢验证；② 严禁开启主模型 `--backend-sampling`（防 201,024 填充词表越界）；③ 保持 `MOE_F16` 阈值为 `16`（勿降为 `4`，防止 4-token 验证批落入 32-token WMMA Tile 浪费带宽）。

---

## 四、阶段 II：`Q8_0` 异构双卡极限探索与标准应用测试

### 4.1 四大切分范式、主线 2×2 基线与单卡 MI50 对照（`llama-bench`）

| 实验组 | 引擎、模型与分割范式 | 物理层 / 访问步分布 (MI50 : 7900XT) | 跨卡通信与显存特征 | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pp16384 (tok/s) | tg128 (tok/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 2.1a** *(范式 I)* | 主线 HIP (`build-hip`) + `-sm row` | — | **报错退出**：`device ROCm0 does not support split buffers` | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 |
| **Exp 2.1b** *(范式 I)* | 主线 Vulkan (`build-vulkan`) + `-sm row` | — | **报错退出**：`device Vulkan0 does not support split buffers` | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 | ❌ 废弃 |
| **Exp 2.1c** *(主线基线)* | 主线 HIP (`build-hip`) + `-sm layer -ts 32/20` | 主线默认切分 | 稠密偏置触发 9.4 GiB reserve OOM 警告 | 404.70 | 382.69 | 361.06 | — | 21.22 |
| **Exp 2.1d** *(主线基线)* | 主线 Vulkan (`build-vulkan`) + `-sm layer -ts 20/32` | 主线默认切分 | RADV 稠密偏置 20.5 GiB reserve OOM，解码坍塌 | 219.24 | 243.50 | 174.27 | — | 2.83 |
| **Exp 2.2** *(单卡黄金对照)* | **`build-hip-dual` 单卡 MI50 32GB** (`lbf16-Q8_0`) | `24 : 0` 层 (`48 : 0` 步) | 0 次通信（全 HBM2 驻留，Far-Mode 解锁） | 703.24 | 858.20 | 839.86 | 680.39 | 40.64 |
| **Exp 2.3a-1** *(范式 II)* | 双卡 `-sm layer -ts 18/6` (`loop_visit` 修复后) | 物理 `18 : 6` 层 (`42 : 6` 步) | 1 次跃迁（循环核在慢卡 MI50） | 727.53 | 816.73 | 777.34 | 647.55 | 41.19 |
| **Exp 2.3a-2** *(范式 II)* | 双卡 `-sm layer -ts 32/20` (`loop_visit` 修复后) | 物理 `15 : 9` 层 (`33 : 15` 步) | 切穿循环核（5 次跃迁） | 788.60 | 996.24 | 997.43 | 903.50 | 46.42 |
| **Exp 2.3a-3** *(范式 II)* | 双卡 `-sm layer -ts 9/15` (`loop_visit` 修复后) | 物理 `9 : 15` 层 (`15 : 33` 步) | 切穿循环核（5 次跃迁，`-ub 1024` 存在 reserve 告警） | 1,078.58 | 1,275.10 | 1,274.78 | 1,210.15 | 51.00 |
| **Exp 2.3b-1** *(范式 IIIa)* | 双卡 `-sm tensor -ts 1/1` (对称张量并行) | MoE `256 : 256` 维 | 48 次 AllReduce/tok（快卡等慢卡） | 740.45 | 757.72 | 731.09 | 658.09 | 39.49 |
| **Exp 2.3b-2** *(范式 IIIb)* | 双卡 `-sm tensor -ts 1/3` (异构 25%:75%) | MoE `128 : 384` 维 | **OOM**：7900XT 需 `20,488.65 MiB > 20,464 MiB` | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM |
| **Exp 2.3c-1** ⭐ *(范式 IV 黄金生产)* | **双卡 `FAST_DEV=6-17, OUTPUT_DEV=1` + `MOE_F16_Q=64`** | **物理 `12 : 12` 层 (`12 : 36` 步 = `25%:75%`)** | **循环核 0 通信，零 OOM 告警，7900XT 余量 6.6 GiB（64k+DSpark 完美适配）** | **1,252.45** | **1,440.37** | **1,408.55** | **1,292.63** | **55.28** |
| **Exp 2.3c-2** ⭐ *(范式 IV)* | **双卡 `FAST_DEV=6-18, OUTPUT_DEV=1` + `MOE_F16_Q=64`** | **物理 `11 : 13` 层 (`11 : 37` 步 = `22.9%:77.1%`)** | **循环核 0 通信，零 OOM 告警（32k+DSpark 完美适配）** | **1,283.50** | **1,489.46** | **1,458.84** | **1,338.15** | **54.77** |
| **Exp 2.3c-3** *(范式 IV)* | 双卡 `FAST_DEV=6-19, OUTPUT_DEV=0` + `MOE_F16_Q=64` | 物理 `10 : 14` 层 (`10 : 38` 步) | `output` 在 MI50（`tg` 略降 `-1.9 tok/s`） | 1,278.90 | 1,472.18 | 1,438.97 | 1,338.83 | 53.35 |
| **Exp 2.3c-4** *(范式 IV 极限 pp)* | 双卡 `FAST_DEV=6-20, OUTPUT_DEV=0` + `MOE_F16_Q=64` | 物理 `9 : 15` 层 (`9 : 39` 步 = `18.8%:81.3%`) | `pp2048` 冲顶 **`1,514.75 tok/s`** | **1,308.74** | **1,514.75** | **1,478.61** | **1,375.74** | 53.16 |

### 4.2 `Q8_0` 算子消融实验总结（基于 `6-19, OUTPUT_DEV=0`）
- **`GGML_CUDA_INK2_MOE_F16_Q`（RDNA3 WMMA FP16 + SITU 融合 vs MMQ）**：从 `=0`（纯 MMQ，`pp2048 = 1,403.22`）开启 `=256` / `=64` 后，`pp2048` 提升至 `1,488.47 ~ 1,510.80 tok/s`（**`+6.1% ~ +7.7%`**）。
- **`lbf16-Q8_0` 无损 BF16 循环门控 vs 原版 F32 门控**：`tg128` 从 `52.61` 提升至 **`53.18 tok/s`（`+1.1%`）**，且节省 `54 MiB` 显存。
- **`GGML_CUDA_INK2_MOE_RPB=4` vs 默认 `2`**：`tg128` 从 `53.18` 进一步微升至 **`53.29 tok/s`**。
- **`OUTPUT_DEV=1`（7900 XT）vs `OUTPUT_DEV=0`（MI50）**：将 `468 MiB` 的 `output.weight` 留在 RX 7900 XT 上可充分利用其 80 MB Infinity Cache，使 `tg128` 直接提升 **`+2.1 tok/s`**（`53.16` → **`55.28 tok/s`**），且为 `ROCm1` 零拷贝 DSpark 共址提供前提。

### 4.3 Exp 2.3d：`Q8_0` 异构双卡（`6-18, OUTPUT_DEV=1`）+ `ROCm1` 零拷贝 DFlash/DSpark 实流冲刺

| 测试负载 (`Q8_0`, 512 tokens) | 草稿接受数 / 生成数 | 接受率 | 实测生成速度 (`tg`) | 对比单卡 MI50 `Q8_0` (`40.64`) 加速比 |
| :--- | :---: | :---: | :---: | :---: |
| **`cpp_algorithms`** (C++20 算法实现) | `351 / 479` | **73.3%** | **`82.92 tok/s`** | **`2.04×`** |
| **`sql_schema`** (PostgreSQL 建模与 SQL) | `324 / 561` | **57.8%** | **`71.32 tok/s`** | **`1.75×`** |
| **`technical_essay`** (长篇技术论述) | `270 / 723` | **37.3%** | **`56.47 tok/s`** | **`1.39×`** |

---

## 五、Exp 2.4：`Q8_0` 64k / 128k `llama-server` 端到端实流压测与大海捞针终验

统一采用生产级配置 `INKLING2_FAST_DEV_LAYERS="6-17" INKLING2_OUTPUT_DEV=1 GGML_CUDA_INK2_MOE_F16_Q=64 GGML_CUDA_INK2_MOE_RPB=4`（关闭 prompt 缓存，完整实测各深度 Prefill + 128 tokens 生成 + 50% 深度大海捞针检索 `ZEPHYR-7749-月桂叶`）。

| 方案与上下文模式 | 实测 Prompt 深度 (tokens) | Prefill 速度 `pp` (tok/s) | 首字延迟 `TTFT` (s) | 生成速度 `tg` (tok/s) | DSpark 接受率 | 埋针命中 | 双卡 VRAM 峰值 (MI50 / 7900 XT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 2.4a ⭐**<br>**异构双卡 `lbf16-Q8_0`**<br>(`6-17` + `ROCm1` DSpark, `-c 65536`) | `2,086` (~2k)<br>`16,360` (~16k)<br>`32,708` (~32k)<br>**`63,801` (~64k)** | **1,049.80**<br>**1,155.38**<br>**1,079.83**<br>**944.50** | **1.99 s**<br>**14.16 s**<br>**30.29 s**<br>**67.55 s** | **53.11**<br>**44.12**<br>**57.98**<br>**70.32** | 43.3%<br>32.6%<br>58.0%<br>**83.3%** | —<br>—<br>—<br>✅ **100% 命中** | MI50: **`14.61 GiB`**<br>7900XT: **`17.98 GiB`**<br>*(严守 ≤ 19.0 GiB 红线)* |
| **Exp 2.4b**<br>单卡 MI50 32GB `lbf16-Q8_0`<br>(`HIP_VISIBLE_DEVICES=0`, `-c 65536`) | `2,086` (~2k)<br>`16,360` (~16k)<br>`32,708` (~32k)<br>`63,801` (~64k) | 703.31<br>664.19<br>550.36<br>451.41 | 2.97 s<br>24.63 s<br>59.43 s<br>141.34 s | 42.46<br>37.89<br>33.79<br>31.53 | 无 | —<br>—<br>—<br>✅ **100% 命中** | MI50: `28.80 GiB` |
| **Exp 2.4c 🚀**<br>**异构双卡 `lbf16-Q8_0` 128k**<br>(`6-17`, 无 DSpark, `-c 131072`) | **`100,096` (~100k)** | **807.43** | **123.97 s** | **39.92** | 无 | *(原始续写模式下未命中，需走 Chat 模板)* | MI50: **`15.14 GiB`** *(原录 25.63 GiB 为前序残留)*<br>7900XT: **`18.81 GiB`**<br>*(严守 ≤ 19.0 GiB 红线)* |

> **64k 实流双卡 vs 单卡 MI50 总结**：在 `63,801` tokens 满载下，异构双卡 `Q8_0` 将首字延迟 TTFT 从单卡 MI50 的 `141.34 s` 砍半至 **`67.55 s`（`2.09×` Prefill 加速）**，将生成速度从 `31.53 tok/s` 跃升至 **`70.32 tok/s`（`2.23×` Generation 加速）**，且双卡显存分别仅为 `14.61 GiB`（MI50）与 `17.98 GiB`（RX 7900 XT），彻底化解了单卡显存吃紧与速度偏慢的双重矛盾！
> *(注：Exp 2.4c 在 `100,096` tokens 下成功验证了双卡 `Q8_0` 128k 上下文的物理显存可行性与 `pp=807.43 / tg=39.92` 极速吞吐；该用例由于使用 `/completion` 原始续写接口重复 1,640 遍相同段落，触发了原始续写复读而未回答末尾问题，生产长上下文检索应使用 `--jinja` 对应的 `/v1/chat/completions` 对话接口。)*

---

## 六、分割范式架构级深度复盘：为什么范式 IV 完胜 `-sm layer` 与 `-sm tensor`？

1. **为什么 `-sm row` 已退出历史舞台**：HIP 与 Vulkan 后端均已彻底移除 `ggml_backend_split_buffer_type` 接口，执行即报错退出，由基于 `ggml-backend-meta` 与 `allreduce.cu` 的 `-sm tensor` 取代。
2. **为什么 `-sm tensor` 不适合 32GB 慢卡 + 20GB 快卡的 PCIe 4.0 x8 异构双卡**：
   - 每生成一个 Token 必须跨 PCIe 4.0 x8 P2P（`14.3 GB/s`）执行 **48 次同步 AllReduce**；
   - 在 `Q4_K_M` 下，虽然我们通过固定 `rotation = 0` + `-ts 1/3`（25%:75%）使 `pp2048` 较对称 `-ts 1/1` 提升了 `+14.5%`（`665.6 → 762.3`），但仍受制于每层同步栅栏与通信延迟；
   - 在 `Q8_0` 下，由于每专家 `512` 维按 `128` 粒度切分仅支持 `256:256`（`-ts 1/1`）或 `128:384`（`-ts 1/3`），而 `-ts 1/3` 在 RX 7900 XT 上需要 `20,488.65 MiB` 权重（直接突破 20GB 显存上限 OOM），被迫退回 `-ts 1/1`（`pp2048 = 757.7 / tg128 = 39.49`），被慢卡 MI50 强行拖平。
3. **为什么标准 `-sm layer` 切穿循环核存在双重损耗**：
   - 标准层切分只能按连续前缀/后缀切割物理层 `0..23`，必然将循环核 `blk.6..17` 从中间劈开（`-ts 32/20` 劈在层 15，`-ts 9/15` 劈在层 9），导致 3 轮循环内触发 **5 次 PCIe 激活跃迁**，且慢卡被迫反复执行 3× 循环层。
4. **范式 IV（`INKLING2_FAST_DEV_LAYERS`）如何实现 3:1 算力杠杆最优解**：
   - 精准利用 `Inkling-2-Mini` 的结构非对称性：**中间 12 个物理层（仅占 50% 显存）承载了 36/48 步 = 75% 全图计算量，首尾 12 个物理层（占 50% 显存）仅承载 12/48 步 = 25% 计算量**；
   - 将中间 12 个循环核 + `output` + `dspark` 整块锁定在 RX 7900 XT（`17.98 GiB ≤ 19.0 GiB`），首尾 12 个 1× 非循环层留在 MI50（`14.61 GiB`），实现 **循环核 36 步内部 0 通信 + 全图仅 2 次 PCIe 跃迁 + DFlash 特征抽取 0 跨卡拷贝**，在 `Q8_0` 上一举跑出 **`pp2048 = 1,440.37`、`tg128 = 55.28`（DSpark 最高 `82.92 tok/s`）** 的双卡极限性能！

---

## 七、生产一键启动脚本与显存清理确认

已在 `Dual-AMD-Lab` 主机部署经过 64k 实流与大海捞针终验的生产启动脚本 `./scripts/production/inkling2-dual-q8-64k.sh`（本地加固版镜像位于 [scripts/production/inkling2-dual-q8-64k.sh](../scripts/production/inkling2-dual-q8-64k.sh)，阶段三测试脚本与全部 48 份实测日志分别存档于 [scripts/benchmarks/phase3/](../scripts/benchmarks/phase3/) 与 [artifacts/phase3/](../artifacts/phase3/)）：

```bash
#!/bin/bash
export INKLING2_FAST_DEV_LAYERS="6-17"
export INKLING2_OUTPUT_DEV="1"
export GGML_CUDA_INK2_MOE_F16_Q="64"
export GGML_CUDA_INK2_MOE_RPB="4"

exec <workspace>/src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server \
  -m /path/to/models/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf \
  -md /path/to/models/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -ngld 99 -devd ROCm1 \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
  -fa 1 -c 65536 -b 2048 -ub 512 -np 1 --ctx-checkpoints 2 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 0.0.0.0 --port 8080
```

- **测试后双卡显存归零确认**：MI50 空闲占用 `10.36 MiB`，RX 7900 XT 空闲占用 `58.21 MiB`，无残留后台进程。
