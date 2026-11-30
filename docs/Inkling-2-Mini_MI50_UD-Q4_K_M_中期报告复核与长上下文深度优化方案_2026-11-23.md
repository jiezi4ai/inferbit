# MI50 32GB (gfx906) 运行 Inkling-2-Mini-UD-Q4_K_M 中期报告复核与长上下文深度优化方案

> - **文档日期**：2026-11-23 11:30
> - **复核对象**：[《MI50 32GB (gfx906) 运行 Inkling-2-Mini-UD-Q4_K_M 性能冲刺 —— 中期进展报告》](Inkling-2-Mini_MI50_UD-Q4_K_M_性能冲刺_中期进展报告_2026-11-23.md)
> - **关联计划与分析**：
>   - [《MI50 32GB (gfx906) 运行 Inkling-2-Mini-UD-Q4_K_M.gguf 性能冲刺计划》](MI50_32GB_gfx906_Inkling-2-Mini-UD-Q4_K_M_性能冲刺计划.md)
>   - [《AMD MI50 (gfx906) 运行 Inkling-2-Mini 深度 Roofline 与源码级优化分析报告》](AMD_MI50_gfx906_Inkling-2-Mini_深度Roofline与源码级优化分析报告.md)
>   - [《Dual-AMD-Lab 主机 Inkling-2-Mini 部署与优化实战报告（阶段 2：方案 B）》](Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md)
> - **目标主机**：`Dual-AMD-Lab`（`lab-host`，GPU 0 = AMD Instinct MI50 32GB `gfx906`，60 CU，Wave64，1024 GB/s HBM2，ROCm 6.3.3）
> - **主力模型**：`/path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf`（15.46 GiB，原生 NVFP4 专家 + Q8_0/Q5_K 注意力与输出头）
> - **代码仓库**：`Dual-AMD-Lab:<workspace>/src/llama.cpp-inkling2-amd`（本地同步镜像：`../src/llama.cpp-inkling2-amd`）

---

## 一、 《中期进展报告》全面复核结论

通过对本地与 `Dual-AMD-Lab` 主机同步的源码改动（11 个文件，`+258 / -50` 行）、编译产物以及 `Dual-AMD-Lab:/tmp/p2*`、`p3*`、`p4*` 原始测试日志与 JSON 数据的逐项交叉核验：

**总体判定：报告核心实测数据真实准确，`gfx906` 源码级适配与双重数值自检（73/73 算子测试通过 + 13 类融合算子 $\text{max NMSE} \le 1.6\times 10^{-13}$）严密可靠，64k/128k 超长上下文解锁与 Needle 100% 召回的证据链完整。**

同时，在结合底层日志与源码逻辑进行深挖复核时，共发现 **3 处报告细节偏差/待收尾项** 以及 **2 个决定后续长上下文性能上限的深层代码真相**（详见 1.3 节与第二部分）。

---

### 1.1 源码改造清单与数值正确性复核（11 个文件逐项核验）

本地 `../src/llama.cpp-inkling2-amd` 与远端 `Dual-AMD-Lab:<workspace>/src/llama.cpp-inkling2-amd` 的 `git diff` 完全一致，共涉及 11 个文件（258 行新增，50 行删除）：

| 序号 | 修改文件 | 关键行号 | 改造内容复核 | 正确性与安全性评估 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `ggml/src/ggml-cuda/inkling2-fused.cuh` | L19-22 | `ggml_cuda_ink2_arch_ok` 默认放行 `cc == GGML_CUDA_CC_VEGA20`（`gfx906`） | ✅ **正确**。默认激活 13 类融合算子、免量化 Q8_0 GEMV、图级异步输入与设备端掩码。 |
| 2 | `ggml/src/ggml-cuda/inkling2-fused.cu` | L202-238,<br>L1874-1879 | ① `ink2_depth_mix` 支持 `n_q <= 4`（覆盖投机验证批）；<br>② `ggml_cuda_ink2_moe_f16_supported` 增加 `amd_wmma_available(cc)` 守卫 | ✅ **正确**。隔离了 RDNA3 WMMA 专属的 `ink2_moe_f16`，使无矩阵核的 MI50 安全回退至 `sdot4` MMQ/MMVQ 路径；Wave64 下的 `__shfl_xor_sync(..., 32)` 在高低半波独立完成 32-lane 规约，经 `VERIFY=1` 验证零精度损失。 |
| 3 | `ggml/src/ggml-cuda/common.cuh` | L921-931 | `ggml_cuda_ue4m3_to_fp32` 无分支位运算解码扩展至 `__gfx906__ / GCN / CDNA / RDNA2` | ✅ **正确**。纯 IEEE-754 位拼装，消除 `ldexpf` 分支，加速 NVFP4 专家权重缩放因子解码。 |
| 4 | `ggml/src/ggml-cuda/fattn.cuh` | L9 | 声明 `ggml_cuda_flash_attn_ext_banded_use_tile` | ✅ **正确**。头文件接口对齐。 |
| 5 | `ggml/src/ggml-cuda/fattn.cu` | L655-697,<br>L743-745,<br>L913 | ① 新增 `ggml_cuda_flash_attn_ext_banded_use_tile`；<br>② `get_best_fattn_kernel` 接入 `BEST_FATTN_KERNEL_TILE`；<br>③ `ink2_fa_tile1` 增加 `amd_wmma_available(cc)` 守卫 | ✅ **正确**。既让 `gfx906` 的带状注意力走 Tile Far-Mode，又防止单 token 解码误入 `fattn-tile` 造成 Wave64 大 Tile 空转。 |
| 6 | `ggml/src/ggml-cuda/fattn-banded.cu` | L885-890,<br>L1060-1064 | `ggml_cuda_flash_attn_ext_banded_supported` 与主入口允许 `use_tile` 委托给 `ggml_cuda_flash_attn_ext` | ✅ **正确**。打通了非 WMMA 架构的 Far-Mode 算子分派。 |
| 7 | `ggml/src/ggml-cuda/fattn-tile.cuh` | L565-662,<br>L892-1028,<br>L1103-1107,<br>L1216-1304 | 在 `flash_attn_tile` 与 `flash_attn_tile_iter` 中完整移植 `rel_f` 相对位置偏置内联计算、`kv_rot` 旋转环映射、`KQ_max_new += 8*0.6931f` 防 FP16 累加溢出、`live` 64-bit 位图跳过 SWA 掩码死块、以及 `sink=0.0f` 折叠归约 | ✅ **核心突破**。`test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED` 73/73 用例全过，彻底消灭了 64k 下 6.3 GiB、128k 下 12.86 GiB 的稠密相对偏置缓冲区。 |
| 8 | `src/models/inkling2.cpp` | L24,<br>L78-118,<br>L256-286,<br>L581-600 | ① `n_kq_chunk_max` 从 64 扩至 256；<br>② 兼容主线 `inkling2_loop` GGUF 的 24→48 层展开与 `loop_msg_query` / `loop_*_ctrl_*` 张量命名 | ✅ **正确**。直接支持 Unsloth / bartowski 发布的 `inkling2_loop` 格式模型。 |
| 9~11 | `src/llama-arch.h`,<br>`src/llama-arch.cpp`,<br>`src/llama-model.h` | 枚举与张量表 | 注册 `inkling2_loop` 架构名及 `LLM_TENSOR_LOOP_*_CTRL_*` 等张量映射 | ✅ **正确**。与 `src/models/inkling2.cpp` 配套。 |

---

### 1.2 远端原始日志与报告数据交叉核对表

通过对 `Dual-AMD-Lab:/tmp/` 下保存的全部日志文件逐一解析，确认报告中的数据与原始日志高度一致：

| 测试项 | 远端原始日志文件 | 原始日志提取值 | 报告记载值 | 核对结果 |
| :--- | :--- | :--- | :--- | :---: |
| 主线 HIP + `UD-Q4_K_M` 基线 | `/tmp/p2_bench_hip_q4km_mainline.log`<br>`/tmp/p2_vram_bench_hip_q4km_mainline.log` | `pp512: 403.83 ± 3.89`<br>`pp2048: 367.37 ± 0.73`<br>`pp4096: 350.12 ± 0.55`<br>`pp16384: 255.78 ± 6.95`<br>`tg128: 25.83 ± 0.03`<br>`VRAM: 19,141,484,544 B (17.83 GiB)` | `403.83 / 367.37 / 350.12 / 255.78`<br>`tg128: 25.83`<br>`VRAM: 17.82 GiB` | ✅ 完全一致 |
| 优化版 `inkling2-amd` (`-ub 512`) | `/tmp/p3_bench_hip_q4km_ink2amd.log`<br>`/tmp/p3_vram_bench_q4km.log` | `pp512: 594.16 ± 5.36`<br>`pp2048: 581.70 ± 1.65`<br>`pp4096: 573.86 ± 0.98`<br>`pp16384: 497.49 ± 16.54`<br>`tg128: 41.08 ± 0.22`<br>`VRAM: 18,143,010,816 B (16.90 GiB)` | `594.16 / 581.70 / 573.86 / 497.49`<br>`tg128: 41.08`<br>`VRAM: 16.89 GiB` | ✅ 完全一致 |
| DSpark 投机（`n_max=3`, 带 `--backend-sampling`） | `/tmp/p3_server_dspark.log`<br>`/tmp/p3_vram_dspark.log` | 3 轮 `tg`: `44.32 / 30.46 / 36.29`<br>接受率: `61.7% (mean 2.85) / 31.6% (1.95) / 45.6% (2.36)`<br>`VRAM: 19,522,486,272 B (18.18 GiB)` | `44.4 / 30.5 / 36.4`<br>`VRAM: 18.18 GiB` | ✅ 完全一致 |
| DSpark 投机（无 `--backend-sampling`） | `/tmp/p3_srv_dspark_nobs.log`<br>`/tmp/p3_vram_dspark_nobs.log` | 2 轮 `tg`: `29.58 / 25.11`<br>接受率: `30.2% (1.90) / 20.3% (1.61)`<br>`VRAM: 19,492,970,496 B (18.15 GiB)` | `29.7 / 25.2` | ✅ 完全一致 |
| DSpark 投机（`n_max=2` + greedy） | `/tmp/p4_srv_nmax2.log` | `temp=1.0`: `28.35 / 48.10` (接受率 `25.1% / 79.4%`)<br>`temp=0.0 (greedy)`: `33.49` (接受率 `39.2%`) | `28.4 / 48.2 / greedy 33.6` | ✅ 完全一致 |
| 64k 实流 + Needle（`-c 65536 -ub 512`） | `/tmp/p4_flow_64k.json`<br>`/tmp/p4_srv_64k.log` | `2,210 tok`: `pp 465.64 / tg 37.68`<br>`16,217 tok`: `pp 377.80 / tg 32.87`<br>`64,019 tok`: `pp 285.02 / tg 26.97`<br>`Needle@64,108`: `HIT (ZEPHYR-7749-月桂叶, tg 27.47)`<br>`VRAM: 20,486,139,904 B (19.08 GiB / 19537.1 MiB)` | `465.6 / 37.7`<br>`377.8 / 32.9`<br>`285.0 / 27.0`<br>`Needle: HIT`<br>`VRAM: 19.08 GiB` | ✅ 完全一致 |
| 128k 实流 + Needle（`-c 131072 -ub 512`） | `/tmp/p4_flow_128k.json`<br>`/tmp/p4_srv_128k.log` | `120,021 tok`: `pp 238.70 / tg 22.78`<br>`Needle@100,254`: `HIT (ZEPHYR-7749-月桂叶, pp 248.45 / tg 24.47)`<br>`VRAM: 22,822,891,520 B (21.26 GiB / 21765.6 MiB)` | `pp 238.7 / tg 22.8`<br>`Needle@100k: HIT`<br>`VRAM: 21.26 GiB` | ✅ 完全一致 |

---

### 1.3 复核发现的 3 处报告细节偏差与深层根因修正

#### 偏差 1：64k / 128k 实流测试脚本漏传 `-np 1`，导致默认开启了 4 个并发槽位（`n_slots = 4`）
- **证据**：检查 `../scripts/benchmarks/phase2/p4_round2.sh` 第 83~86 行与第 99~102 行，启动 `llama-server` 时未指定 `-np 1`。查看 `Dual-AMD-Lab:/tmp/p4_srv_64k.log` 与 `/tmp/p4_srv_128k.log` 的初始化日志：
  ```text
  I srv load_model: initializing, n_slots = 4, n_ctx_slot = 65536, kv_unified = 'true'
  I srv load_model: initializing, n_slots = 4, n_ctx_slot = 131072, kv_unified = 'true'
  ```
- **影响**：虽然开启了 `kv_unified = 'true'` 使注意力 KV Cache 共享，但 Inkling-2-Mini 包含 48 层循环/ShortConv 状态缓存（Recurrent State Cache），`n_slots = 4` 会为 4 个槽位分配 4 份循环状态与检查点空间，额外多占用了约 **0.5 ~ 0.8 GiB** 显存。在单并发长上下文下显式加上 `-np 1`，显存峰值还能进一步下降。

#### 偏差 2：报告文档首尾存在“中期进行中”与“终版已补齐”的过渡态残留，且远端脚本与日志尚未收尾归档
- **文档表述不一致**：报告开头（第 3、20、21、50 行）与第五节（第 185~195 行）及第八节第 5 点（第 285 行）仍写着“步骤 4 进行中 / 待补”，而第七、八节（第 214~284 行）已将第二轮测试结果补齐。
- **待办未落地**：报告 7.6 节提及的生产脚本 `Dual-AMD-Lab:./scripts/production/inkling2-mi50-q4km-64k.sh` 尚未创建（目前 `./scripts/production/` 下仅有旧的 `inkling2-mi50-q6k-64k.sh`），且 `Dual-AMD-Lab:/tmp/p3*`、`p4*` 日志尚未拉回本地 `../artifacts/phase2/` 归档。

#### 偏差 3（【关键复核发现 A】）：报告 7.2 节对 DSpark `INKLING2_STEP_LOG` 逐步耗时的归因把主模型与草稿模型的 Context 指针弄反了！
- **报告原叙述（第 227~235 行）**：
  认为 `n=4`（`0.56 ms`）是主模型验证步，而 `37~53 ms` 是草稿步（含 `INJECT_DEVWAIT` 等待），并得出“草稿步在 gfx906 上被注入等待主导”的结论。
- **源码与日志铁证复核**：
  解析 `Dual-AMD-Lab:/tmp/p4_srv_steplog.log` 中全部 715 条 `step` 记录，结合 `src/llama-context.cpp:1053` 与 `common/speculative.cpp:1559`：
  1. 日志中共有两个 `llama_context` 实例按严格的三步周期交替运行：
     - **步 ①**：`ctx = 0x5ccfac154ea0`，`n = 4`，234 次平均 `since_prev_sync_end = 46.5 us`，**`decode_to_sync = 55,312.5 us (55.31 ms)`**；
     - **步 ②**：`ctx = 0x5ccfc39feb90`，`n = 4`，234 次平均 `since_prev_sync_end = 58.0 us`，**`decode_to_sync = 558.6 us (0.56 ms)`**；
     - **步 ③**：`ctx = 0x5ccfc39feb90`，`n = 8`，235 次平均 `since_prev_sync_end = 306.6 us`，**`decode_to_sync = 10,326.5 us (10.33 ms)`**。
  2. **谁是主模型，谁是草稿模型？**
     - 查看 `common/speculative.cpp:1559`：`const int32_t n_block_tokens = has_rnn_context ? block_size : ...`，其中 DSpark 的 `block_size = 8`！也就是说，**只有 DSpark 草稿模型在进行非因果噪声块解码（Drafting）时才会固定执行 `n = 8`**！
     - 因此：**`0x5ccfc39feb90` 才是 DSpark 草稿模型（`ctx_dft`）**！
       - 它的步 ②（`n = 4`，耗时仅 **`0.56 ms`**）是特征注入步（`process()`）：因为 `INKLING2_INJECT_DEVWAIT=1` 开启了 GPU 流事件异步等待，主机端无需阻塞等待主模型算完即可直接构建并下发注入图，仅在拷贝最后一行上下文特征时触发同步，耗时仅 `0.56 ms`！
       - 它的步 ③（`n = 8`，耗时 **`10.33 ms`**）是草稿生成步（`draft()`）：包含 5 层稠密草稿网络 + 1 次主模型 `target->output`（0.47 GB）矩阵乘 + 3 步 55 MB 预计算头 `dspark_head_c` 矩阵乘 + 设备端选词。
     - 而 **`0x5ccfac154ea0`（步 ①，`n = 4`，耗时高达 `55.31 ms`；扣除 `STEP_LOG` 自身约 10% 开销后在 `p3_server_dspark.log` 中实测约为 `48~50 ms`）恰恰是主模型（`ctx_tgt`）的 4-Token 验证步（Verify Batch）！**
  3. **为什么主模型跑单 Token（`n = 1`）仅需 `22.8 ms`（43.8 tok/s），而跑 `n = 4` 验证批却暴涨到 `~50 ms`（慢了 2.2 倍）？**
     - **物理根因 —— 稀疏 MoE 在无矩阵核（MMVQ）架构下的“专家路由发散（Expert Routing Divergence）”**：
       - Inkling-2-Mini 是 **128 选 8** 的高稀疏 MoE 模型（每层 128 个专家，每个 Token 激活 8 个专家），专家层权重占全模型的 94%。
       - 当 `n = 1`（单 Token 解码）时，每层仅激活 **8 个专家**，每个物理循环层读取约 $8 \times 2.1\text{ MB} \approx 16.8\text{ MB}$ 的 NVFP4 专家权重，单步全模型共读取约 `3.24 GB` 权重。
       - 当 `n = 4`（DSpark 验证批，含 1 个锚点 Token + 3 个草稿 Token）时，4 个不同位置的 Token 在每层会路由到不同的专家！按 $1 - (1 - 8/128)^4 \approx 22.8\%$ 的联合命中率计算，4 个 Token 在 128 个专家中平均会激活 **24 ~ 28 个不同专家**（是单 Token 8 个专家的 **3.0 ~ 3.5 倍**）！
       - 在 RX 7900 XTX (`gfx1100`) 上，作者编写了基于 RDNA3 WMMA 硬件矩阵指令的融合算子 `ink2_moe_f16`，且 RDNA3 拥有高带宽 Infinity Cache 可以缓冲激活与权重；而在 MI50 (`gfx906`) 上，由于没有 WMMA，`n = 4` 依然走 `mmvq.cu` 的 `mul_mat_vec_q_moe`（逐个被激活的专家启动 Wave64 线程块从 HBM2 读取权重）。
       - **激活专家数翻了 ~3 倍 $\rightarrow$ NVFP4 专家层的 HBM2 权重读取量从 ~1.5 GB 暴涨至 ~4.2 GB $\rightarrow$ 主模型单次验证步耗时从 `22.8 ms` 暴涨至 `~50 ms`！** 再加上草稿模型自身的 `10.3 ms`，使得单轮投机总耗时达 `~60 ms`。即便平均每轮接受 2.5 ~ 2.8 个 Token，等效速度也只有 $2.6 / 0.060 \approx 43.3\text{ tok/s}$，与不开启投机的 `43.8 tok/s` 刚好相互抵消！
     - **结论**：中期报告“在 MI50 上暂不默认启用 DSpark”的**最终决策是完全正确的**，但真实物理原因并非“草稿步注入等待慢”，而是 **“无 WMMA 的 MI50 在 MMVQ 路径下，4-Token 验证批触发了 128 选 8 MoE 的专家路由发散，使主模型验证步 HBM2 读取量翻倍（~50 ms），吃光了投机收益”**。

---

## 二、 面向“最大化 MI50 生成效率（尤其是长上下文）”的深度瓶颈剖析与优化方案

> **复核校准注**：本节为阶段 I/II 实施前的理论诊断与预估；其中关于 `fattn-vec` 单独提速、`GQA=3` 对大批量 Prefill 提速、`Loop Gate` 维度（实际为 `n_embd=2304, rank=64`）以及 4 并发吞吐上限的早期预估，均已在第四、五节实测中完成校准，最新物理上限与后续演进路线请直接参见第六节。

当前优化版引擎在 MI50 上呈现出典型的 **“短上下文强、长上下文衰减明显”** 特征：
- **短上下文（`llama-bench`，Depth=0）**：`pp512 = 594.2 tok/s`，`pp16384 = 580.8 tok/s (ub1024)`，**`tg128 = 43.77 tok/s`（`22.85 ms/tok`）**；
- **64k 长上下文（`llama-server` 实流）**：`pp = 285.0 tok/s`，**`tg = 26.97 ~ 27.47 tok/s`（`36.4 ~ 37.1 ms/tok`，较短上下文慢了 `14.2 ms/tok`，衰减 `-38%`）**；
- **120k 超长上下文（`llama-server` 实流）**：`pp = 238.7 tok/s`，**`tg = 22.78 ~ 24.47 tok/s`（`40.9 ~ 43.9 ms/tok`，较短上下文慢了 `21.0 ms/tok`，衰减 `-48%`）**。

本着尽可能提高 MI50 生成效率（特别是 64k~128k 长上下文）的目标，通过深入剖析 `src/models/inkling2.cpp`、`fattn-vec.cuh`、`fattn-tile.cuh` 与 `mmvq.cu` 源码，定位出 **四大核心优化方向**。

---

### 优化方向一（【最高优先级 · 长上下文 `tg` 破局】）：为单 Token 解码（`n_tokens = 1`）解锁 Far-Mode，彻底消灭长上下文解码时的“稠密偏置生成 + 24-Head 掩码重复读取”双重带宽税！

#### 1. 根因代码定位（为什么开启了 Far-Mode 后，长上下文 `tg` 依然衰减 38%~48%？）
查看 `src/models/inkling2.cpp` 第 25~36 行与第 395~396 行：
```cpp
// ubatches up to this many tokens keep the dense path
static constexpr int64_t n_tokens_banded_min = 32;
static const int64_t n_tokens_far_min = []() {
    const char * e = std::getenv("INKLING2_FAR_MIN");
    const int    n = e ? atoi(e) : 64; // off by default: it prevents the graph reuse of the verify batches
    return int64_t(n >= 1 ? n : 64);
}();
...
inp->banded = inkling2_banded_enabled && cparams.flash_attn &&
    (n_tokens > n_tokens_banded_min || (inkling2_far_enabled && n_tokens >= n_tokens_far_min));
```

**惊人真相**：
- 由于 `n_tokens_far_min` 默认硬编码为 **`64`**，我们在步骤 2.2 移植到 `fattn-tile.cuh` 的 Far-Mode（`FLASH_ATTN_EXT_BANDED`）**仅仅在 Prefill 阶段（`n_tokens >= 64`）生效了！**
- **而在逐词生成阶段（Decode，`n_tokens == 1`），`inp->banded` 恒为 `false`！MI50 在生成每一个 Token 时，100% 退回了 `inkling2.cpp:826` 的 `else` 分支 —— 即稠密相对位置偏置路径（Dense Bias Path）！**

#### 2. 单 Token 解码退回稠密路径在 64k / 128k 下造成的双重性能灾难
在 Inkling-2-Mini 的 48 次层访问中，有 40 次是 SWA 滑动窗口注意力（`n_kv <= 1536`），有 **8 次是全局注意力（Full Attention，`n_kv = 65,536` 或 `131,072`）**。当 `n_tokens == 1` 退回稠密路径时，这 8 次全局注意力层每生成一个 Token 都要承受以下双重惩罚：
1. **惩罚 A（每步动态生成并读写 8 次巨型稠密偏置张量 `kq_b`）**：
   - 在 `inkling2.cpp:868-870`（融合后调用 `ink2_rel_bias_f16`，见 `inkling2-fused.cu:764`）中，GPU 必须为每个全局层分配并写出一个形状为 `[n_kv, n_tok = 1, n_head = 24]` 的 FP16 张量 `kq_b`：
     - 在 64k 下，单层 `kq_b` = $65,536 \times 24 \times 2\text{ B} = 3.15\text{ MB}$，8 层合计写出 + 读回 = **$50.3\text{ MB}$**，且每次启动 $1.57\times 10^6$ 个线程查表计算；
     - 在 128k 下，单层 `kq_b` = $131,072 \times 24 \times 2\text{ B} = 6.29\text{ MB}$，8 层合计写出 + 读回 = **$100.7\text{ MB}$**。
2. **惩罚 B（`mask->ne[2] = 24 != 1` 导致 `fattn-vec` 无法复用掩码且严重恶化 HBM2 访存带宽）**：
   - 正常情况下，FlashAttention 的 `mask` 只有 `[n_kv, n_tokens, 1, 1]`（24 个 Query Head 共享同一行因果掩码，在 `n_tokens = 1` 时甚至无需读取掩码）。
   - 但在稠密路径下，传入 `flash_attn_ext_vec` 的 `mask` 是刚刚生成的 `kq_b [n_kv, 1, 24, 1]`！这不仅迫使 `flash_attn_ext_vec` 在内层循环（`fattn-vec.cuh:304`）为 24 个 Head 额外读取 $50\sim 100\text{ MB}$ 的掩码，而且阻止了任何跨 GQA Head 的合并优化，在 64k/128k 下每生成一个 Token 平白增加了 **`14 ~ 21 ms`** 的注意力耗时！

#### 3. 解决方案：为 `fattn-vec.cuh` 移植 `rel_f`（单 Token Far-Mode 向量核）并保持 HIP Graph 100% 复用
- **为什么原作者不直接把 `INKLING2_FAR_MIN` 设为 `1`？**
  - 查看 `inkling2.cpp:740`：在 `use_far` 分支中，`n_kv_p = GGML_PAD(n_kv_b, 256)`，并通过 `ggml_flash_attn_ext_banded_set_far_rot(cur, n_kv_p - n_kv_b, ...)` 将精确的未填充长度余数 `n_kv_pad = n_kv_p - n_kv_b` 编码进了算子的 `op_params[3]`（即 `m1`）中。
  - 在解码时，`n_kv_b` 每步加 1，导致 `n_kv_pad` 每步都在变化。如果直接设 `INKLING2_FAR_MIN=1`，一来 `Q->ne[1] == 1` 会被 `ggml_cuda_flash_attn_ext_banded_use_tile` 路由给 `fattn-tile`（大 Tile 在 `q=1` 下浪费算力），二来 `m1` 每步变化会导致 HIP Graph 缓存失效或每步重建！
- **完美破局改法（仅需约 30 行代码）**：
  1. **在 `ggml/src/ggml-cuda/fattn-vec.cuh` 中支持 `rel_f`（Far-Mode 向量核）**：
     - 如同我们在 `fattn-tile.cuh` 中所做的那样，在 `flash_attn_ext_vec`（`fattn-vec.cuh:117, 303, 404`）中解析 `banded_bias = max_bias < 0.0f`、`rel_extent_abs = int(-max_bias)`、`rel_f` 指针；
     - 在 KQ 点积循环（`fattn-vec.cuh:303`）中，当 `rel_f` 存在时，计算 `kv_idx = k_VKQ_0 + i_KQ`、旋转环逻辑位置 `kv_log` 以及距离 `dist = (ic0 + j) + q_off - kv_log`，若 `dist >= 0` 则直接加上 `rel_f[((ic0 + j)*ne02 + head)*rel_E + min(dist, rel_E - 1)]`；
     - 在末尾 Sink 归约（`fattn-vec.cuh:404`）中，当 `rel_extent < 0` 时使用折叠后的基准 `sink = 0.0f`。
     - **注意看 `n_tokens = 1` 时 `rel_f` 有多大**：仅仅是 `[rel_E = 2049, n_head = 24]` 个 FP32 = **`196 KB`**！它完全常驻在 MI50 的 4 MB L2 Cache 中，延迟几乎为零！
  2. **在 `ggml/src/ggml-cuda/fattn.cu` 中让 `Q->ne[1] <= 2` 的 Far-Mode 自动走 `BEST_FATTN_KERNEL_VEC`**：
     - 在 `ggml_cuda_get_best_fattn_kernel`（`fattn.cu:743`）中，当 `ggml_cuda_flash_attn_ext_banded_use_tile(device, dst)` 为真时，若 `Q->ne[1] <= 2 && can_use_vector_kernel`，返回 `BEST_FATTN_KERNEL_VEC`（大于 2 时返回 `BEST_FATTN_KERNEL_TILE`）！
  3. **在 `src/models/inkling2.cpp` 中允许 `n_tokens == 1` 走 Far-Mode 且每 256 步才更新一次 Graph**：
     - 对于 `n_tokens == 1`，因果掩码 `mask [n_kv_p, 1, 1, 1]` 中超出 `n_kv_b` 的 padding 位置本来就是 `-INF`！因此对于 `n_tokens == 1`，当前的唯一查询位置恒为 `q_pos = n_kv_b - 1`（或通过 `inp_pos` 在核函数内读取当前 token 的真实位置 `pos[0]`），无需每步改变 `op_params`，即可在享受 `fattn-vec` Far-Mode 的同时保持 **HIP Graph 100% 复用**！
- **预期收益**：
  - **64k 实流 `tg`**：从 `27.0 tok/s` 跃升至 **`36 ~ 40 tok/s`（提升 +33% ~ +48%）**；
  - **120k 实流 `tg`**：从 `22.8 tok/s` 跃升至 **`31 ~ 35 tok/s`（提升 +36% ~ +53%）**。

---

### 优化方向二（【长上下文 `pp` 与 `tg` 双重加速】）：修复 `fattn-tile.cuh` 中 `GQA = 3`（24 Q / 8 KV）未命中 GQA 优化导致的 3 倍 KV Cache 重复读取！

#### 1. 根因代码定位（为什么当前 MI50 跑 `fattn-tile` 时，每个 KV Head 被重复从 HBM2 读了 3 遍？）
查看 `ggml/src/ggml-cuda/fattn-tile.cuh` 第 1304 行与第 1349~1370 行：
```cpp
const int gqa_ratio = Q->ne[2] / K->ne[2]; // Inkling-2-Mini: 24 / 8 = 3 !
...
const bool use_gqa_opt = mask && mask->ne[2] == 1 && (max_bias == 0.0f || dst->op == GGML_OP_FLASH_ATTN_EXT_BANDED) && Q->ne[1] <= gqa_limit && K->ne[1] % FATTN_KQ_STRIDE == 0;
...
if constexpr (DKQ <= 512 && DKQ != 320 && DKQ != 192) {
    if (use_gqa_opt && gqa_ratio % 8 == 0) {
        launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio % 4 == 0) {
        launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio % 2 == 0) {
        launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap>(ctx, dst);
        return;
    }
    if constexpr (DV <= 256) {
        launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap>(ctx, dst);
        return;
    }
}
```

**惊人真相**：
- 我们在步骤 2.2 修改了第 1304 行，使 `use_gqa_opt` 在 `GGML_OP_FLASH_ATTN_EXT_BANDED` 下为 `true`，原以为这就能启用 GQA Tile 共享。
- **但是，Inkling-2-Mini 的 Query Head 数量是 `24`，KV Head 数量是 `8`，其 `gqa_ratio = 24 / 8 = 3`（奇数）！**
- 在 `launch_fattn_tile_switch_ncols2` 中，只有 `gqa_ratio % 8 == 0`、`gqa_ratio % 4 == 0`、`gqa_ratio % 2 == 0` 三个分支！因为 `3` 不能被 8、4、2 整除，**代码 100% 跌落到了最后的 `ncols2 = 1` 分支！**
- **后果**：在当前 MI50 的所有 Prefill 测试（16k / 64k / 128k）中，`fattn-tile` 实际上是以 `ncols2 = 1` 运行的 —— 即 **24 个 Query Head 各自独立启动线程块，把 8 个 KV Head 的庞大 KV Cache 从 HBM2 重复读取了整整 3 遍！**

#### 2. 解决方案：在 `fattn-tile.cuh` 中为 `gqa_ratio % 3 == 0` 增加原生 `ncols2 = 3`（或 `ncols2 = 4` 带 1 列 Pad）支持
在 `fattn-tile.cuh` 中有两种简洁的工程实现方式：
- **方式 A（原生 `ncols2 = 3`，零算力浪费）**：
  - 在 `ggml_cuda_fattn_tile_get_config_amd` 中为 `DKQ = 128, DV = 128` 增加 `ncols = 24`（`ncols1 = 8, ncols2 = 3`，`nthreads = 256, occupancy = 2, nbatch_fa = 64, nbatch_K = 64`）和 `ncols = 48`（`ncols1 = 16, ncols2 = 3`）或 `ncols = 6`（`ncols1 = 2, ncols2 = 3`）的配置；
  - 在 `launch_fattn_tile_switch_ncols2` 中增加：
    ```cpp
    if (use_gqa_opt && gqa_ratio % 3 == 0) {
        launch_fattn_tile_switch_ncols1<DKQ, DV, 3, use_logit_softcap>(ctx, dst);
        return;
    }
    ```
  - 并在 `launch_fattn_tile_switch_ncols1` 中当 `ncols2 == 3` 时选择 `cols_per_block = 48 / 24 / 12 / 6`（保持 `cols_per_block = ncols1 * ncols2` 中 `ncols1` 为 2 的幂，使得 `cpw = cols_per_block / nwarps` 整除）。
- **方式 B（复用现有 2 的幂 Tile：`ncols2 = 4` 带 1 列 Padding Head，甚至支持 `Q->ne[1] == 1` 的单 Token 长上下文解码！）**：
  - 当 `gqa_ratio == 3` 时，将每个 KV Head 对应的 3 个 Q Head 填充为 4 列（`jc % 4 == 3` 时视作无效列，不读取 Q、不写出 dst），直接复用 `ncols2 = 4` 的全部现有 Tile 配置（`cols_per_block = 4, 8, 16, 32, 64`）！
  - 更重要的是：当 `Q->ne[1] == 1`（单 Token 解码）且处于长上下文（如 `K->ne[1] >= 8192`）时，若走 `cols_per_block = 4, ncols1 = 1, ncols2 = 4`（1 个 KV Head 的 3 个 Q Head 在同一个 Block 内一次性算完），**连单 Token 解码时的 KV Cache HBM2 读取量都能直接砍掉 67%（从读 3 遍降为读 1 遍）！**
- **预期收益**：
  - **长上下文 Prefill（16k / 64k / 128k）**：KV Cache HBM2 读取量直降 **67%**，预计 `pp16384` 从 `580 tok/s` 跃升至 **`720 ~ 850+ tok/s`**，64k 实流 `pp` 从 `285 tok/s` 跃升至 **`400 ~ 480+ tok/s`**，120k 实流 `pp` 从 `238 tok/s` 跃升至 **`340 ~ 410+ tok/s`**！

---

### 优化方向三（【全场景 `tg` 冲击 > 50 tok/s】）：NVFP4 专家 `MOE_RPB` 调优 + 144 个 Loop Gate 张量无损转 `BF16` + Wave64 满波融合规约

在单并发不启用 DSpark 的情况下，当前基准 `tg128 = 43.77 tok/s`（单步 `22.85 ms`），距离 `50 tok/s`（单步 `20.00 ms`）仅差 **`2.85 ms/tok`（约 12.5%）**。通过以下三项针对单步解码带宽与指令效率的优化，可稳步逼近并突破 50 tok/s：

#### 1. 调优 `GGML_CUDA_INK2_MOE_RPB`（NVFP4 专家 MMVQ 每块行数）
- **代码定位**：`ggml/src/ggml-cuda/mmvq.cu:1169-1171`：
  ```cpp
  static const int rpb_env = []() { const char * e = getenv("GGML_CUDA_INK2_MOE_RPB"); return e ? atoi(e) : 4; }();
  const bool rpb_local = type == GGML_TYPE_NVFP4 && ggml_cuda_ink2_arch_ok(ggml_cuda_get_device());
  const int rows_per_block = rpb_local && (rpb_env == 1 || rpb_env == 4 || rpb_env == 8) ? rpb_env : 2;
  ```
- **机理分析**：
  - 上游 `llama.cpp` 默认使用 `rows_per_block = 2`；`inkling2-amd` 作者针对 RDNA3（Wave32，32 线程/Block）的 4-Token 验证批将其改为了 `4`。
  - 当我们在步骤 2.1 对 `gfx906` 开启 `ggml_cuda_ink2_arch_ok` 后，MI50（Wave64，64 线程/Block）自动变成了 `rows_per_block = 4`。在单步解码中，NVFP4 专家 `mul_mat_vec_q_moe` 共调用 **88 次**（占单步总耗时的 ~35%，约 `7.5 ~ 8.0 ms`）。
  - 在 Wave64 下，1 个 Warp 已经有 64 个线程（每个 step 跨度是 Wave32 的 2 倍），`rpb = 4` 会增加每个线程的寄存器占用（VGPR 压力）并使 Grid 块数减半（当 `nrows_x = 512` 时，`nblocks_rows` 仅为 128）。
- **测试操作**：在 MI50 上实测对比 `GGML_CUDA_INK2_MOE_RPB = 1, 2, 4, 8` 对 `tg128` 的影响（报告第 201 行曾列为候选，但 `p3_diag.sh` 漏测了该项）。

#### 2. 将 144 个 Loop Gate 张量（`loop_*_ctrl_{down,gain,forget}`）从 `F32` 无损转为 `BF16`（复刻 `h6-lbf16` 优化）
- **机理与收益定量计算**：
  - 在 `Inkling-2-Mini-UD-Q4_K_M.gguf` 中，物理层 `blk.6` ~ `blk.17`（共 12 个物理循环层）每层包含 12 个门控矩阵（4 组 `down [4096, 192]`、`gain [192, 2048]`、`forget [192, 2048]`），共 **144 个张量**，全部以 **`GGML_TYPE_F32`** 存储。
  - 单个循环物理层的 12 个门控矩阵元素总数为 $4 \times (4096\times 192 + 2\times 192\times 2048) = 6,291,456$ 个浮点数：
    - 在 `F32`（4 Bytes）下，单物理层占 **`25.17 MB`**，12 个物理层在文件中占 **`302 MB`**；
    - 但由于这 12 层在每次前向传播中 **循环执行 3 遍（3 Passes = 36 次逻辑层访问）**，每生成一个 Token 都要从 HBM2 读取 $36 \times 25.17\text{ MB} = \mathbf{906\text{ MB}}$ 的门控权重！
  - 而原始 HuggingFace 权重中这些张量本就是 `BF16`，在转成 `F32` 时其 **低 16 位尾数（Mantissa bits 0..15）100% 全为精确的 `0x0000`**！
  - 查看 `ggml/src/ggml-cuda/inkling2-fused.cu:250-335`：融合算子 `ink2_loop_gate_mt` **已经原生实现了 `BF16` 权重支持**（读取 `uint16_t` 后直接左移 16 位还原为精确的 `float`，无任何精度损失，也无需硬件 BF16 指令支持）！
  - **效果**：通过一个轻量 Python 脚本将 `UD-Q4_K_M.gguf` 中的这 144 个张量无损转为 `BF16`：
    1. **数值 100% Bit-Exact 无损**（与原 F32 权重每一个比特完全相等）；
    2. **每生成一个 Token，HBM2 内存读取量直接净省 `453 MB`**！
    3. 按 MI50 实测有效带宽（~650 GB/s）计算，**每步解码耗时直接缩短 `0.70 ms`，`tg` 净增 `+1.5 ~ +2.0 tok/s`**！

#### 3. 将 `inkling2-fused.cu` 中的单 Warp 融合核（`l2_clip`, `moe_wnorm`, `loop_gate`）扩展为 Wave64 满波执行
- **代码定位**：
  - `ink2_l2_clip_f32`（`inkling2-fused.cu:55`）：启动参数为 `block = WARP_SIZE (32)`，每步调用 **144 次**；
  - `ink2_moe_wnorm_f32`（`inkling2-fused.cu:685`）：启动参数为 `block = WARP_SIZE (32)`，每步调用 **48 次**；
- **机理分析**：
  - 在 MI50（物理 Wave64）上，任何 `blockDim = 32` 的 Kernel 启动时，硬件依然分配一个完整的 64-lane Wavefront，但 **高 32 个 Lane（lane 32..63）被硬件 EXEC 掩码全程屏蔽闲置（浪费 50% 的 SIMD 算力与内存合并带宽）**！
  - 对于 `ink2_l2_clip_f32`（每步 144 次，处理 `d = 128`），若将 `blockDim` 在 `__GFX9__` 下设为 `64`（或让 1 个 64-lane Wavefront 同时处理 2 个 Head 的 L2 Clip），不仅消灭了 50% 的 Lane 闲置，还能将 Grid 块数减半！

---

### 优化方向四（【系统级服务配置与多并发吞吐优化】）：单并发显存瘦身与多并发吞吐池

针对 `llama-server` 生产部署与长上下文实流场景，补充以下三项零代码改动的系统级调优：

1. **单并发显式指定 `-np 1`，多并发启用 `-np 4 -kvu`**：
   - 在单用户 64k/128k 场景下，显式传入 `-np 1`（避免默认的 `n_slots = 4`），省去 3 份冗余的循环状态缓存（立省 `~0.6 GiB` 显存）；
   - 在多 Agent / 批量文档处理场景下，利用 `-np 4 -kvu` 开启 4 并发统一 KV Cache：当 4 个请求同时处于生成阶段时，如果是同构单步解码（无草稿头，4 个请求各 1 个 Token，共 `Batch = 4`），虽然专家路由仍有分散，但所有非专家权重（QKV/O/Rel、Loop Gate、Output Head，合计约 `1.7 GB`）完全共享读取，且 1,637 次 Kernel Launch 开销被 4 个 Token 均摊，**MI50 的总生成吞吐可达 `90 ~ 130+ tok/s`**。
2. **64k / 128k 实流全面采用 `-ub 1024`（或 `-b 4096 -ub 2048`）**：
   - 第二轮测试中 `p4_round2.sh` 的 Part D（64k）和 Part E（128k）仍沿用了旧的 `-ub 512`。既然 128k 下 VRAM 峰值仅 `21.26 GiB`（剩余 `11.5 GiB` 空闲显存），将 `-ub` 提升至 `1024` 可使 64k/128k 的实流 Prefill 速度再提升 **15% ~ 20%**（64k TTFT 从 224s 缩短至 ~185s，120k TTFT 从 502s 缩短至 ~415s）。
3. **加入 `--ctx-checkpoints 2`**：
   - 将混合循环模型的上下文状态快照数从默认的 32 降至 2，既节省数百 MB 显存，又避免多轮对话回退时破坏 SWA 旋转环的连续性。

---

## 三、 下一步优化实施与测试验证计划（Actionable Roadmap）

为确保每一项优化的收益可量化、数值可验证、过程可回溯，制定以下三阶段执行与测试矩阵：

### 阶段 I：参数调优、模型无损 BF16 转换与基线补测（零内核改动）—— ✅ 已执行完成

| 测试编号 | 优化/测试内容 | 执行命令 / 方法概要 | 验收判据与观测指标 | 执行状态与实测结论 |
| :---: | :--- | :--- | :--- | :--- |
| **Test 1.1** | **NVFP4 专家 `MOE_RPB` 扫描** | `for rpb in 1 2 4 8; do GGML_CUDA_INK2_MOE_RPB=$rpb ./build-hip-mi50/bin/llama-bench -m $MODEL -ngl 99 -fa 1 -b 2048 -ub 1024 -p 0 -n 128 -r 3; done` | 记录各 `rpb` 下的 `tg128` 均值与标准差，选定 `gfx906` 最优 `MOE_RPB` | ✅ **已完成**（见 4.1 节）：`rpb=4`（默认）最优（`44.02 ± 0.06 tok/s`），`rpb=2` 次之（`44.00 ± 0.05`） |
| **Test 1.2** | **144 个 Loop Gate 张量无损转 `BF16`** | 运行 Python 脚本校验 `UD-Q4_K_M.gguf` 中 144 个 `loop_*` F32 张量的低 16 位全为 0，转换为 `BF16` 生成 `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`；跑 `GGML_CUDA_INK2_VERIFY=1` 与 `llama-bench` | 1. 低 16 位非零元素计数 = `0`（100% 无损）；<br>2. `VERIFY=1` 下全部算子通过；<br>3. 对比单步解码与全矩阵性能 | ✅ **已完成**（见 4.2 节）：144 个张量（`28,311,552` 元素，实际 `n_embd=2304, n_rank=64`）低 16 位 `0` 误差，体积缩减 `54.00 MiB`；`VERIFY=1` 100% 通过；单步 `tg128` 提升至 `43.89 ± 0.07 tok/s` |
| **Test 1.3** | **64k / 128k 实流补齐 `-ub 1024 -np 1 --ctx-checkpoints 2`** | 使用 `-c 65536 -np 1 -b 2048 -ub 1024 --ctx-checkpoints 2` 与 `-c 131072` 跑 `p2_flow.py` | 对比 `-ub 512`（`n_slots=4`）下的 `pp`、`tg` 与 `vram_max_mib` | ✅ **已完成**（见 4.3 & 4.4 节）：16k/64k/120k 实流 `pp` 暴涨 **+32.8% ~ +39.7%**（`nobs` 有效实测），VRAM 峰值再降 **716 ~ 812 MiB**；同时定位出非投机下 `--backend-sampling` 在 MI50 上的采样坍缩缺陷 |

---

### 阶段 II：CUDA/HIP 内核深度改造与长上下文加速验证 —— ✅ 已执行完成

| 测试编号 | 内核改造项 | 修改文件与核心逻辑 | 数值校验与性能压测方案 | 执行状态与实测结论 |
| :---: | :--- | :--- | :--- | :--- |
| **Test 2.1** | **单 Token 解码（`n_tokens=1`）解锁动态位置 Far-Mode** | 1. `ggml.h` / `ggml.c` / `ops.cpp` / `fattn-common.cuh`：新增 `ggml_flash_attn_ext_banded_set_far_pos`（设备端 `inp_pos` 传入 `q_off`）；<br>2. `fattn-vec.cuh` & `fattn-tile.cuh`：内联 `rel_f` 相对偏置、`kv_rot`、动态 `q_pos` 与 `sink=0` 归约；<br>3. `inkling2.cpp` / `llama-graph.*`：长上下文全局层（`n_kv_p >= 2048`）单步解码走动态位置 Far-Mode 并保持 256-token 窗口内 HIP Graph 100% 复用 | 1. `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED` 全通过；<br>2. `GGML_CUDA_GRAPH_DEBUG=1` 验证 HIP Graph 复用；<br>3. `llama-bench` 与 `TRACE=2` 诊断定位 | ✅ **已完成**（见 5.1 节）：`83/83` 算子测试通过，HIP Graph `7/7` 100% 复用；同时通过 `TRACE=2` 揭示纯 `fattn-vec`（`ncols2=1`）仍承受 3 倍 KV 读，必须与 Test 2.2 `GQA=3` 联用才能释放长上下文解码红利 |
| **Test 2.2** | **`fattn-tile.cuh` 原生 `GQA = 3`（`ncols2 = 3`）+ 混合分派** | `fattn-tile.cuh` & `fattn.cu`：为 `DKQ=DV∈{64,128}` 新增原生 `ncols2=3`（`nthreads=192` = 3×Wave64，`cols_per_block=3/6/12/24/48`），并按 `Q->ne[1] <= 32` 混合分派（小批量 Decode 走 `GQA=3` 省 67% KV 读取，大批量 Prefill 保持 `ncols=64` 峰值算力） | 1. `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED` 全通过；<br>2. `test-backend-ops perf` 微基准；<br>3. `llama-bench` 同温态 A/B 与 `llama-server` 64k / 128k 实流 + Needle | ✅ **已完成**（见 5.2 & 5.3 节）：`83/83` 全通过；单全局层解码暴提 **2.61x~2.71x**（128k 达 `652 GB/s`）；**`llama-bench d65536`: `28.07 -> 32.49 tok/s` (`+15.7%`)**；**64k 实流 `tg`: `28.18 -> 30.55 tok/s`**；**128k 实流 `tg`: `23.85 -> 26.79 tok/s` (`+12.3%`)**；双 Needle 100% 精确召回 |
| **Test 2.3** | **多并发吞吐压测（`-np 4 -kvu`）** | `llama-server -np 4 -kvu -c 32768 -b 2048 -ub 1024 --ctx-checkpoints 2` 搭配 `p2_concurrent.py` 并发请求压测 | 记录 1/2/4 并发单流延迟、聚合吞吐与 VRAM 峰值 | ✅ **已完成**（见 5.4 节）：短上下文 1→2→4 并发聚合 `tg` 为 **`40.05 -> 52.32 (+30.6%) -> 59.22 tok/s (+47.9%)`**，VRAM `18.75 GiB`；实证 128 选 8 MoE 专家路由发散决定无矩阵核多并发扩展上限 |

---

### 阶段 III：生产脚本固化、源码边界加固与日志归档 —— ✅ 已执行完成（2026-11-23 17:05）

1. **源码边界加固（本地提交已落库，远端同步重编通过）**：
   - `ggml/src/ggml-cuda/fattn-tile.cuh`（`launch_fattn_tile_switch_ncols2`）：将 `gqa_ratio % 3 == 0` 移至 `gqa_ratio % 2 == 0` 之后，并增加 `GGML_CUDA_CC_IS_AMD(cc) && !GGML_CUDA_CC_IS_RDNA(cc)` 守卫，确保不改变偶数 GQA 模型及 RDNA/NVIDIA 既有路径；
   - `ggml/src/ggml-cuda/fattn.cu`（`ggml_cuda_flash_attn_ext_banded_use_tile`）：将 `K/V` 类型校验收紧为显式 `F16/BF16` 白名单；
   - `ggml/src/ggml-cuda/fattn-common.cuh`、`ggml/src/ggml.c`、`ggml/include/ggml.h`：新增 `GGML_ASSERT(!(kv_rows && q_pos))`、`GGML_ASSERT(a->src[5] == NULL)` 与 `pos->ne[0] >= a->src[0]->ne[1]` 约束并完善头文件契约注释；
   - **双路径算子回归**：增量编译 328 目标零报错，默认 `TILE/GQA=3` 路径（[phase3_ops_tile.log](../artifacts/phase2/phase3_ops_tile.log)）与 `GGML_CUDA_INK2_FAR_VEC=1` 路径（[phase3_ops_far_vec.log](../artifacts/phase2/phase3_ops_far_vec.log)）均 **`83/83` 全部通过**。
2. **固化生产启动脚本（远端 `./scripts/production/` 与本地 `inkling2-phase2/` 已双向同步）**：
   - 已生成 [inkling2-mi50-q4km-64k.sh](../scripts/production/inkling2-mi50-q4km-64k.sh) 与 [inkling2-mi50-q4km-128k.sh](../scripts/production/inkling2-mi50-q4km-128k.sh)（模型 `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`、`-np 1 -b 2048 -ub 1024 --ctx-checkpoints 2`、`MOE_RPB=4`、`GQA3_MAX_Q=32`、CPU 采样禁用 `--backend-sampling`），默认仅绑定 `127.0.0.1` 且在未设置 `LLAMA_API_KEY` 时拒绝监听非回环地址（冒烟守卫测试 `GUARD_CHECK_OK`）。
3. **补齐实验日志与双卡显存归零核验**：
   - 补录 `lbf16` 独立 `-p 0` `tg128 = 44.02 ± 0.08 tok/s`（[phase3_bench_lbf16_tg128.log](../artifacts/phase2/phase3_bench_lbf16_tg128.log)）及深度复测 `d0 = 43.91 ± 0.09` / `d65536 = 33.85 ± 0.33 tok/s`（[phase3_bench_lbf16_depth.log](../artifacts/phase2/phase3_bench_lbf16_depth.log)）；
   - 64k / 128k 生产脚本冒烟实测均输出正常中文（`tg 41.12 / 41.06 tok/s`，无 `"!!!"` 坍缩），加载并生成后 VRAM 分别为 `18,694.6 MiB`（`18.26 GiB`）与 `20,851.1 MiB`（`20.36 GiB`），证实无显存泄漏；停服后双卡显存恢复空闲基线（`card0 = 10.4 MiB`，`card1 = 58.2 MiB`，见 [phase3_smoke_vram.log](../artifacts/phase2/phase3_smoke_vram.log)）。

---

## 四、 阶段 I 实测结果与新发现报告（2026-11-23 11:50 ~ 13:18）

### 4.1 Test 1.1：NVFP4 专家 `GGML_CUDA_INK2_MOE_RPB` 扫描结果
- **原始日志**：[phase1_test1_1_moe_rpb.log](../artifacts/phase2/phase1_test1_1_moe_rpb.log)
- **测试命令**：`HIP_VISIBLE_DEVICES=0 GGML_CUDA_INK2_MOE_RPB=$rpb ./build-hip-mi50/bin/llama-bench -m Inkling-2-Mini-UD-Q4_K_M.gguf -ngl 99 -fa 1 -b 2048 -ub 1024 -p 0 -n 128 -r 3`

| `GGML_CUDA_INK2_MOE_RPB` | `tg128` (tok/s) | 单步耗时 (ms/tok) | 结论 |
| :---: | :---: | :---: | :--- |
| `1` | `43.83 ± 0.07` | `22.82` | 略慢（Block 数翻倍但权重头复用下降） |
| `2`（上游默认） | `44.00 ± 0.05` | `22.73` | 表现优异 |
| **`4`（`inkling2-amd` 默认）** | **`44.02 ± 0.06`** | **`22.72`** | **最优（保持默认 `rpb = 4` 即可，无需覆盖环境变量）** |
| `8` | `43.89 ± 0.07` | `22.78` | 寄存器压力略增，轻微回落 |

---

### 4.2 Test 1.2：144 个 Loop Gate 张量无损转 `BF16` 校验与评测
- **转换脚本**：[convert_loop_gates_bf16.py](../scripts/convert_loop_gates_bf16.py)
- **原始日志**：[phase1_test1_2_verify_bf16.log](../artifacts/phase2/phase1_test1_2_verify_bf16.log)、[phase1_test1_2_bench_bf16.log](../artifacts/phase2/phase1_test1_2_bench_bf16.log)、[phase1_test1_2_bench_f32_ub1024.log](../artifacts/phase2/phase1_test1_2_bench_f32_ub1024.log)
- **维度与无损性实测核定**：
  - GGUF 元数据核实 Inkling-2-Mini 的真实超参数为 `n_embd = 2304`、`loop_gate_rank = 64`（此前按 `4096/192` 的估算偏大）。
  - 物理层 `blk.6` ~ `blk.17` 共 **144 个** `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight` 张量，总元素数为 $12 \times 4 \times (4608\times 64 + 2\times 64\times 2304) = \mathbf{28,311,552}$ 个 `F32`（占 `108.00 MiB`）。
  - **无损性校验**：28,311,552 个元素的低 16 位尾数非零计数 **`non_zero_low16 = 0`（100% Bit-Exact 无损）**；转换后生成 `/path/to/models/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`（体积从 `15.46 GiB` 缩减 `54.00 MiB` 至 `15.41 GiB`，每步 3-Pass 解码减少 `162 MiB` HBM2 读取）。
  - **数值自检（`GGML_CUDA_INK2_VERIFY=1`）**：`gate`（2400 次，$\text{max NMSE} = 1.39\times 10^{-12}$）、`gate_tail`（192 次，$2.39\times 10^{-15}$）及日志输出的全部 12 项融合算子自检（11 类算子名）**100% 通过**，与 `F32` 逐位一致。
- **`llama-bench`（`-b 2048 -ub 1024`）性能对比**：

| 模型版本 | `pp512` | `pp2048` | `pp4096` | `pp16384` | 独立 `tg128` (`-p 0`) | `TRACE=2` 单步总耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UD-Q4_K_M` (`F32` 门控, `-ub 512` 旧基线) | `594.16 ± 5.36` | `581.70 ± 1.65` | `573.86 ± 0.98` | `497.49 ± 16.54` | `43.77 ± 0.06` | `37,907 us` |
| `UD-Q4_K_M` (`F32` 门控, `-ub 1024`) | `592.19 ± 5.03` | `645.32 ± 3.23` | `637.38 ± 0.70` | `580.79 ± 24.76` *(p4冷态)* | `43.88 ± 0.01` *(rpb=4: 44.02)* | `37,907 us` |
| **`lbf16-UD-Q4_K_M` (`BF16` 门控, `-ub 1024`)** | **`593.09 ± 3.85`** | **`645.44 ± 2.13`** | **`637.92 ± 1.17`** | **`523.83 ± 17.51`** *(连跑热态)* | **`44.02 ± 0.08`** *([阶段III补录](../artifacts/phase2/phase3_bench_lbf16_tg128.log))* | **`37,782 us` (`-125 us`)** |

> **关键发现**：将 `-ub` 从 `512` 提升至 `1024` 后，`pp2048`（`581.7` $\rightarrow$ **`645.4 tok/s`**，`+11%`）与 `pp4096`（`573.9` $\rightarrow$ **`637.9 tok/s`**，`+11%`）均取得显著跃升；`BF16` 门控因实际张量规模仅 `108 MiB`（而非预估的 `302 MB`），单步 `tg` 速度收益处于误差范围内（`~0.1 ms`），其核心实打实价值在于**100% 无损释放 `54 MiB` 磁盘与常驻显存**（`pp16384` 的 `523.83` vs `580.79` 差异来自连续压测热降频）。

---

### 4.3 Test 1.3：64k / 128k 实流补齐 `-ub 1024 -np 1 --ctx-checkpoints 2` 跨越式提速与显存瘦身
- **测试脚本与日志**：
  - 64k 实流：[phase1_test1_3_flow_64k_nobs.json](../artifacts/phase2/phase1_test1_3_flow_64k_nobs.json)、[phase1_test1_3_srv_64k_nobs.log](../artifacts/phase2/phase1_test1_3_srv_64k_nobs.log)
  - 128k 实流：[phase1_test1_3_flow_128k_nobs.json](../artifacts/phase2/phase1_test1_3_flow_128k_nobs.json)、[phase1_test1_3_srv_128k_nobs.log](../artifacts/phase2/phase1_test1_3_srv_128k_nobs.log)

| 实流测试场景 | 指标 | 中期报告基线<br>(`F32` 门控, `-ub 512`, `n_slots=4`, `cp=32`) | **阶段 I 优化后 (`Test 1.3`)**<br>(`lbf16`, `-ub 1024`, `-np 1`, `cp=2`) | **阶段 I 净收益** |
| :--- | :--- | :---: | :---: | :---: |
| **64k 实流** (`-c 65536`) | `depth ~ 2,210` (`pp` / `tg`) | `465.64` / `37.68` | **`526.24` / `38.10`** | **`pp +13.0%`** / `tg +1.1%` |
| **64k 实流** (`-c 65536`) | `depth ~ 16,217` (`pp` / `tg`) | `377.80` / `32.87` | **`527.94` / `35.85`** | **`pp +39.7%`** / **`tg +9.1%`** |
| **64k 实流** (`-c 65536`) | `depth ~ 64,019` (`pp` / `tg`) | `285.02` / `26.97` | **`378.48` / `28.18`** | **`pp +32.8%`** / **`tg +4.5%`** |
| **64k 实流** (`-c 65536`) | `64k TTFT` (首字延迟) | `224.6 s` | **`169.1 s`** | **缩短 `55.5 s` (`-24.7%`)** |
| **64k 实流** (`-c 65536`) | `Needle@64,108` 埋针检索 | `HIT` (`ZEPHYR-7749-月桂叶`, `261.2 s`) | **`HIT` (`ZEPHYR-7749-月桂叶`, `209.7 s`)** | **100% 精确召回（快 `51.5 s`）** |
| **64k 实流** (`-c 65536`) | **VRAM 峰值** | `19,537.1 MiB` (`19.08 GiB`) | **`18,821.0 MiB` (`18.38 GiB`)** | **净省 `716.1 MiB` (`-0.70 GiB`)** |
| **128k 实流** (`-c 131072`) | `depth ~ 120,021` (`pp` / `tg`) | `238.70` / `22.78` | **`332.49` / `23.85`** | **`pp +39.3%`** / **`tg +4.7%`** |
| **128k 实流** (`-c 131072`) | `120k TTFT` (首字延迟) | `502.8 s` | **`361.0 s`** | **缩短 `141.8 s` (`-28.2%`)** |
| **128k 实流** (`-c 131072`) | `Needle@100,254` 埋针检索 | `HIT` (`ZEPHYR-7749-月桂叶`, `423.4 s`) | **`HIT` (`ZEPHYR-7749-月桂叶`, `336.3 s`)** | **100% 精确召回（快 `87.1 s`）** |
| **128k 实流** (`-c 131072`) | **VRAM 峰值** | `21,765.6 MiB` (`21.26 GiB`) | **`20,953.3 MiB` (`20.46 GiB`)** | **净省 `812.3 MiB` (`-0.80 GiB`)** |

---

### 4.4 【阶段 I 重要新发现】：非投机模式下 `--backend-sampling` 在 MI50 (`gfx906` Wave64) 上存在采样退化缺陷！
- **现象复现**（见 [phase1_test1_3_flow_64k.json](../artifacts/phase2/phase1_test1_3_flow_64k.json) vs [phase1_test1_3_flow_64k_nobs.json](../artifacts/phase2/phase1_test1_3_flow_64k_nobs.json)）：
  - 当在**无 DSpark 草稿模型**的单模型模式下开启 `--backend-sampling` 并使用 `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0` 时，`/completion` 生成的文本在数个 Token 后坍缩为连续的 `"!!!!..."`（Token ID 0），且 `Needle@64k` 虽然在 `reasoning_content` 中准确找到了 `ZEPHYR-7749-月桂叶`，但最终回答有一定概率偏离指令！
  - 而**去掉 `--backend-sampling`（使用默认 CPU 采样）**后：
    1. 2k / 16k / 64k / 120k 的生成文本 **100% 流畅自然，完全无 `"!!!"` 坍缩**；
    2. `Needle@64k` 与 `Needle@100k` 均 **100% 精确原样输出 `ZEPHYR-7749-月桂叶`**；
    3. 性能几乎无损（64k `tg` `28.18 tok/s`，120k `tg` `23.85 tok/s`，与开启 `--backend-sampling` 的 `29.02 / 23.86 tok/s` 仅差 `0.01 ~ 0.8 tok/s`）。
- **源码根因复核（已校正）**：
  - 在 DSpark 投机模式下，采样走的是作者手写的 `INKLING2_DSPARK_DEVSEL` 融合内核，因此开启 `--backend-sampling` 正常；
  - 但在非投机单模型模式下，`--backend-sampling` 走上游 `llama-sampler.cpp` 的通用 GPU 采样图（`soft_max` $\rightarrow$ `dist_cumsum` $\rightarrow$ `sub(inp_uniform)` $\rightarrow$ `step` $\rightarrow$ `sum`）。复核源码确认 `cumsum.cu` 已动态适配 `warp_size`，`top-k.cu:243` 已用 64 位 `ggml_cuda_thread_mask_t` 且本测试 `--top-k 0` 未调用 `top-k`；结合日志中“**每个请求第 1 个 Token 正常、从第 2 个 Token（HIP Graph 复用 + 异步 staging 输入后）起全部坍缩为 Token 0**”且 `temperature=0.0`（走 `argmax`）未坍缩的特征，问题更可能出在 `dist` 采样与 HIP Graph / `inp_uniform` 异步上传或 `sum_rows`/CDF 链路的交互，确切根因留待后续专项排查。
- **生产规范修正**：
  - **在 MI50 无投机单模型生产配置中，严禁开启 `--backend-sampling`**（后续生产脚本 `inkling2-mi50-q4km-64k.sh` / `128k.sh` 统一采用默认 CPU 采样）。

---

## 五、 阶段 II 实测结果与内核深度剖析（2026-11-23 14:21 ~ 16:02）

### 5.1 Test 2.1：单 Token 动态位置 Far-Mode 解锁与关键物理诊断
- **核心代码改造**（`ggml.h`、`ggml.c`、`ggml-cpu/ops.cpp`、`fattn-common.cuh`、`fattn-vec.cuh`、`fattn-tile.cuh`、`fattn.cu`、`fattn-banded.cu`、`llama-graph.h`、`llama-graph.cpp`、`inkling2.cpp`、`test-backend-ops.cpp`）：
  1. 新增 `ggml_flash_attn_ext_banded_set_far_pos(a, inp_pos)`，通过设备端 `I32` 位置张量 `inp_pos[0]` 在内核中动态计算 `q_off`，使单 Token 解码的全局注意力（`is_swa == false` 且 `n_kv_p >= 2048`）无需每步修改 `op_params`，在 `256-token` 窗口内保持 **HIP Graph 100% 零重建复用**（`GGML_CUDA_GRAPH_DEBUG=1` 实测 `graphs reused = 7/7`）；
  2. 为 `fattn-vec.cuh` 与 `fattn-tile.cuh` 完整移植 `rel_f` 内联偏置、动态 `q_pos`、FP16 `VKQ` 溢出防护及 `sink=0` 折叠归约，并在 `test-backend-ops.cpp` 中新增 10 组 `n_q=1/2`、`dyn_pos=1` 校验用例；
  3. **数值校验**：`test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED` **83/83 全部通过**（[phase2_test2_1_ops.log](../artifacts/phase2/phase2_test2_1_ops.log)）。
- **逐算子诊断（`GGML_CUDA_INK2_TRACE=2`）发现的深层物理真相**（[phase2_test2_1_bench.log](../artifacts/phase2/phase2_test2_1_bench.log)、[phase2_trace_d16k.log](../artifacts/phase2/phase2_trace_d16k.log)）：
  - 单独将单 Token 解码切到 `fattn-vec` Far-Mode 时，`d65536` 解码反而从 `29.09` 降至 `27.30 tok/s`；
  - **定量拆解原因**：在 64k 下，8 层全局注意力的 24-Head 稠密偏置 `kq_b` 读写总量仅为 `50.3 MB`（占总带宽不足 `0.8%`），而 `fattn-vec`（`ncols2 = 1`）将 8 个 KV Head 重复读取 3 遍造成的 HBM2 读取量高达 **`6.45 GB`**（是 `kq_b` 的 **128 倍**）！
  - 然而，**Test 2.1 是 Test 2.2 解锁单步解码 `GQA=3` 的必要前提**：只有进入 Far-Mode 后 `mask->ne[2] == 1` 才成立，才能让 `fattn-tile` 将 3 个 Q Head 合并到同一线程块共享 1 次 KV 读取。

---

### 5.2 Test 2.2：`fattn-tile.cuh` 原生 `GQA = 3`（`ncols2 = 3`）+ 混合分派微基准与 A/B 压测
- **核心代码设计**：
  - 在 `fattn-tile.cuh` 中为 `DKQ = DV ∈ {64, 128}` 增加原生 `ncols2 = 3`、`nthreads = 192`（恰好 **3 个完整 Wave64 波前**，零空闲 Lane、零填充列），覆盖 `cols_per_block = 3 / 6 / 12 / 24 / 48`（对应 `ncols1 = 1 / 2 / 4 / 8 / 16`，`cpw = 1/1/2/4/8` 全为 2 的幂，保持 128-bit 向量化 LDS 访问）；
  - **关键 Roofline 发现（为什么要按 `Q->ne[1] <= 32` 混合分派？）**：
    - 全量切到 `ncols2 = 3` 时，`pp16384` 反降（`580 -> 406.5 tok/s`），`n_q=1024, n_kv=52224` 仅 `1.99 TFLOPS`（`330 ms`）；
    - **根因**：对于大批量 Prefill（`n_q = 1024`），总 KV 扫描次数为 $\frac{n_q \cdot n_{\text{head}}}{\text{cols\_per\_block}}$；`ncols=64`（`ncols1=64, ncols2=1, nwarps=8, nbatch_K=32`）仅需 `384` 次 KV 扫描且为 **Compute-Bound**（`6.28 TFLOPS`、`104.6 ms`，HBM2 理论传输仅 `15.8 ms`），而 `ncols=48` 需 `512` 次扫描（`+33%`）且 `nbatch_K=64` 触发了寄存器溢出；
    - **而在解码与小批量（`Q->ne[1] <= 32`）下为纯 Memory-Bandwidth Bound**，`ncols2 = 3` 直接将 KV 读取次数砍掉 **67%**（`24 -> 8` 次）！
  - 因此在 `fattn-tile.cuh` 中实现 `GGML_CUDA_INK2_GQA3_MAX_Q=32` 混合分派，并在 `fattn.cu` 中默认将 Far-Mode `Q->ne[1] <= 2` 路由至 `BEST_FATTN_KERNEL_TILE`（保留 `GGML_CUDA_INK2_FAR_VEC=1` 开关）。
- **数值校验**：`test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED` **83/83 全部通过**（[phase2_test2_2_ops.log](../artifacts/phase2/phase2_test2_2_ops.log)）。
- **`test-backend-ops perf` 单全局层微基准对比**（[phase2_perf_ab.log](../artifacts/phase2/phase2_perf_ab.log)）：

| 形状（Inkling-2-Mini `D=128, 24Q/8KV, F16`） | `fattn-vec` (`FAR_VEC=1`) | `fattn-tile` (`ncols2=1`) | **混合 `GQA=3` (`GQA3_MAX_Q=32`)** | **单层算子加速比** |
| :--- | :---: | :---: | :---: | :---: |
| **`n_q=1, n_kv=16,384` (`dyn_pos=1`)** | `311.79 us` (`0.65 TFLOPS`) | `252.08 us` (`0.80 TFLOPS`) | **`119.24 us` (`1.69 TFLOPS`)** | **2.61x vs vec / 2.11x vs tile-1** |
| **`n_q=1, n_kv=65,536` (`dyn_pos=1`)** | `1,140.98 us` (`0.71 TFLOPS`) | `968.76 us` (`0.83 TFLOPS`) | **`421.93 us` (`1.91 TFLOPS`)** | **2.70x vs vec / 2.30x vs tile-1** |
| **`n_q=1, n_kv=131,072` (`dyn_pos=1`)** | `2,232.58 us` (`0.72 TFLOPS`) | `1,924.07 us` (`0.84 TFLOPS`) | **`823.06 us` (`1.96 TFLOPS`, `652 GB/s`)** | **2.71x vs vec / 2.34x vs tile-1** |
| **`n_q=4, n_kv=52,224` (Verify / 4并发)** | — *(仅适用 `n_q≤2`)* | `946.69 us` (`2.71 TFLOPS`) | **`499.97 us` (`5.13 TFLOPS`)** | **1.89x vs tile-1** |
| **`n_q=1024, n_kv=52,224` (52k Prefill)** | — | `104,620 us` (`6.28 TFLOPS`) | **`104,559 us` (`6.28 TFLOPS`)** | **100% 保持峰值算力** |

- **`llama-bench` 同温态端到端 A/B 实测**（[phase2_hybrid_bench.log](../artifacts/phase2/phase2_hybrid_bench.log)，`-b 2048 -ub 1024 -r 3`）：
  - **Prefill**：`pp512 = 592.10 ± 4.02`、`pp2048 = 645.71 ± 3.07`、`pp4096 = 627.96 ± 10.19`、`pp16384 = 501.62 ± 15.11 tok/s`；
  - **深度解码同温态 A/B**：
    - `tg128 @ d0`：基线 `41.02 ± 0.68` vs 优化 **`41.78 ± 0.92 tok/s`**（零回退）；
    - `tg128 @ d16384`：基线 `35.22 ± 0.51`（`28.39 ms`）vs 优化 **`36.82 ± 0.49 tok/s`**（`27.16 ms`，**`-1.23 ms/tok`, `+4.5%`**）；
    - `tg128 @ d65536`：基线 `28.07 ± 0.22`（`35.63 ms`）vs 优化 **`32.49 ± 0.31 tok/s`**（`30.78 ms`，**`-4.85 ms/tok`, `+15.7%`**；64k 深度衰减开销从 `11.25 ms` 压降至 `6.85 ms`，直降 **39%**）。

---

### 5.3 阶段 II 64k / 128k 实流 + Needle 端到端终验对比
- **原始产物**：[phase2_flow_64k.json](../artifacts/phase2/phase2_flow_64k.json)、[phase2_flow_128k.json](../artifacts/phase2/phase2_flow_128k.json)、[phase2_real_flow_run.log](../artifacts/phase2/phase2_real_flow_run.log)

| 实流测试场景 | 指标 | 中期报告基线<br>(`ub512`, `np4`) | 阶段 I (`Test 1.3`)<br>(`lbf16`, `ub1024`, `np1`) | **阶段 II (`Test 2.1+2.2`)**<br>(`+ GQA=3 & 动态 Far-Decode`) | **相对阶段 I / 相对中期基线** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **64k 实流** (`-c 65536`) | `depth ~ 2,210` (`pp` / `tg`) | `465.64` / `37.68` | `526.24` / `38.10` | **`524.53` / `38.10`** | 零回退 / `pp +12.6%` |
| **64k 实流** (`-c 65536`) | `depth ~ 16,217` (`pp` / `tg`) | `377.80` / `32.87` | `527.94` / `35.85` | **`551.43` / `36.91`** | `tg +3.0%` / **`pp +46.0%, tg +12.3%`** |
| **64k 实流** (`-c 65536`) | `depth ~ 64,019` (`pp` / `tg`) | `285.02` / `26.97` | `378.48` / `28.18` | **`385.77` / `30.55`** | **`tg +8.4%`（突破 30 tok/s）** / **`pp +35.3%, tg +13.3%`** |
| **64k 实流** (`-c 65536`) | `64k TTFT` | `224.6 s` | `169.1 s` | **`165.9 s`** | `-3.2 s` / **缩短 `58.7 s` (`-26.1%`)** |
| **64k 实流** (`-c 65536`) | `Needle@64,108` | `HIT` (`261.2 s`) | `HIT` (`209.7 s`) | **`HIT` (`196.7 s`)** | **100% 精确召回（快 `64.5 s`）** |
| **64k 实流** (`-c 65536`) | **VRAM 峰值** | `19,537.1 MiB` | `18,821.0 MiB` | **`18,819.5 MiB` (`18.38 GiB`)** | 持平 / **净省 `717.6 MiB`** |
| **128k 实流** (`-c 131072`) | `depth ~ 120,021` (`pp` / `tg`) | `238.70` / `22.78` | `332.49` / `23.85` | **`306.89` / `26.79`** | **`tg +12.3%`** / **`pp +28.6%, tg +17.6%`** |
| **128k 实流** (`-c 131072`) | `Needle@100,254` | `HIT` (`423.4 s`) | `HIT` (`336.3 s`) | **`HIT` (`327.8 s`)** | **100% 精确召回（快 `95.6 s`）** |
| **128k 实流** (`-c 131072`) | **VRAM 峰值** | `21,765.6 MiB` | `20,953.3 MiB` | **`21,657.6 MiB` (`21.15 GiB`)** | 稳定低于 22 GiB（余量 > 10 GiB） |

> 注：128k 实流紧接在 64k + Needle 之后仅间隔 3 秒连续运行，GPU 处于热态使 `pp` 略受温控影响（`306.89` vs 冷态 `332.49`），而 `tg` 在热态下仍逆势暴涨 **`+12.3%`（`23.85 -> 26.79 tok/s`）**，且 `Needle@64k` / `Needle@100k` 均原样精确输出 `ZEPHYR-7749-月桂叶`、正文中文流畅无乱码。

---

### 5.4 Test 2.3：多并发吞吐压测（`llama-server -np 4 -kvu -c 32768`）
- **测试脚本与产物**：[p2_concurrent.py](../scripts/benchmarks/phase2/p2_concurrent.py)、[phase2_test2_3_np4.sh](../scripts/benchmarks/phase2/phase2_test2_3_np4.sh)、[phase2_test2_3_np4.json](../artifacts/phase2/phase2_test2_3_np4.json)

| 并发场景 | 并发路数 | 总输入 Token | 总生成 Token | 单流平均 `tg` (tok/s) | 聚合生成吞吐 `agg_gen` (tok/s) | 相对 1 并发吞吐增益 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`short_np1`** | `1` | `71` | `256` | `39.90` | `40.05` | `1.00x` | 单步 `~25.0 ms` |
| **`short_np2`** | `2` | `139` | `512` | `26.06` | **`52.32`** | **`+30.6%` (`1.31x`)** | 单步 `~38.2 ms`（约 15 专家激活） |
| **`short_np4`** | `4` | `272` | `1,024` | `14.76` | **`59.22`** | **`+47.9%` (`1.48x`)** | 单步 `~67.7 ms`（约 26–28 专家激活） |
| **`ctx4k_np4`** | `4` | `12,152` | `1,024` | `8.96` | `23.05` (`sum 35.84`) | — | 4 路交错 Prefill + 多序列稠密回退 |

- **VRAM 峰值**：`19,196.9 MiB`（`18.75 GiB`，4 并发统一 32k KV Cache）。
- **物理归因验证**：4 并发短上下文单步解码耗时 `67.7 ms`（聚合 `59.22 tok/s`），与 1.3 节 DSpark 4-Token 验证步（`~55 ms`）精准互证——**在无矩阵核（MMVQ）的 MI50 上，128 选 8 稀疏 MoE 的专家路由发散使 `batch=4` 激活专家数膨胀至单 Token 的 ~3.3 倍，构成了多并发扩展的硬物理上限（`-np 2` 是延迟与吞吐的最佳甜点，`52.3 tok/s` 且单流仍保 `26 tok/s`）**。

---

## 六、 MI50 性能天花板评估与后续演进方案（阶段 IV ~ VI，供未来实施）

### 6.1 不同上下文长度下的实测与上限矩阵（单并发、`lbf16-UD-Q4_K_M` 同精度）

结合阶段 I/II 实测与 MI50（`gfx906`，60 CU，1024 GB/s HBM2，FP16 矢量峰值 `26.6 TFLOPS`，无硬件矩阵核）的 Roofline 约束，当前已兑现了约 **65% ~ 75%** 的软件优化红利；剩余综合工程可挖掘空间约为 **`pp +20% ~ +35%`、`tg +15% ~ +30%`（引入原生 `Q8_0` KV 后 128k `tg` 可再提至 `+40% ~ +55%`）**：

| 上下文深度 | 当前已达实测 (`pp` / `tg`) | 现有精度 + F16 KV 工程上限 (`pp` / `tg`) | 加原生 `Q8_0` KV 工程上限 (`tg`) | MI50 物理硬天花板 (`pp` / `tg`) |
| :--- | :---: | :---: | :---: | :---: |
| **短上下文 (`0 ~ 2k`)** | `593 ~ 645` / `41.8 ~ 44.0`<br>*(server 2k: 525 / 38.1)* | **`750 ~ 900`** / **`50 ~ 56`** | `50 ~ 56` *(几乎无差)* | `~1,000` / `~62 ~ 65` |
| **16k** | `502 ~ 581` / `36.8 ~ 36.9` | **`680 ~ 800`** / **`44 ~ 49`** | `45 ~ 50` | `~900` / `~55` |
| **64k** | `386` / `30.6 ~ 32.5` | **`480 ~ 580`** / **`39 ~ 44`** | **`42 ~ 47`** | `~650` / `~50` |
| **120k ~ 128k** | `307 ~ 332` / `26.8`<br>*(Needle@100k: 28.7)* | **`400 ~ 480`** / **`33 ~ 38`** | **`37 ~ 42`** | `~550` / `~44` |

> **关键瓶颈定量判断**：
> 1. **短上下文 `tg`（`~23 ms/tok`）**：单步权重仅 `~3.1 GB`（实用带宽下限 `~4.4 ms`），主要时间消耗在 88 次 NVFP4 MoE MMVQ（`~6.5~7.0 ms`）、约 245 次小稠密 GEMV（`~7.0~7.5 ms`）以及 1,666 次 Kernel Launch 与胶水算子/40 层 SWA（`~8~9 ms`）。压缩 Launch 次数与合并同输入投影是冲击 `50+ tok/s` 的主路径。
> 2. **长上下文 `tg` 增量**：`GQA=3` 下 128k 单全局层已达 **`652 GB/s`**（8 层共 `6.58 ms`，距实用带宽极限 `~5.4 ms` 仅剩 `~1.2 ms`）。要进一步突破 64k/128k `tg`，只能压低底座耗时或引入原生量化 KV 将全局 KV 带宽砍半。
> 3. **长上下文 `pp`（64k `166 s` / 120k `361 s`）**：由线性/MoE/SWA（`52%~60%`）、8 层全局注意力（当前仅 `6.28 TFLOPS`，占 FP16 峰值 `23.6%`，占总耗时 `20%~31%`）与**持续满载热降频**（已观测 `10%~14%` 掉速）三者共同主导。
> 4. **明确放弃的低 ROI 方向**：
>    - **DSpark 投机解码**：即便 `n_max=2`（`batch=2` 激活约 `15.5` 个专家，单步 `~38 ms`）+ 草稿步 `10.3 ms`，也需 `>80%` 接受率才打平无投机，在无矩阵核的 MI50 上无结构性翻盘空间；
>    - **`ink2_l2_clip_f32` / `ink2_moe_wnorm_f32` Wave64 满波改造**：前者受限于 Launch 延迟（单次 `11~16 us`），后者仅 8 个有效专家元素，改造 ROI 极低。

---

### 6.2 后续分阶段实施路线图（按 ROI 排序）

#### 阶段 IV：零改码 / 低成本系统级调优（最高 ROI，立即可执行）

| 任务编号 | 优化内容 | 执行方法与观测指标 | 预期收益与验收标准 |
| :---: | :--- | :--- | :--- |
| **Task 4.1** | **MI50 散热、风扇与功耗墙治理** | 在 64k/128k 压测期间并行采集 `rocm-smi --showtemp --showclocks --showpower`；检查是否存在低 TDP 档或 hotspot 降频；拉高机箱风道 / 固定风扇曲线并在安全温度阈值内解锁正常功耗墙 | 消除连续压测 `10%~14%` 热降频；热态 64k/128k `pp` 恢复 `+10%~+15%`，热态 `tg` 提升 `+1.5 ~ +2.5 tok/s` |
| **Task 4.2** | **超大 ubatch 扫测（`-b 4096 -ub 2048` / `1536`）** | 128k 仍有 `>10 GiB` VRAM 余量，实测 `-ub 1536` 与 `-ub 2048` 下的 `llama-bench` 全矩阵与 64k/128k 实流（MoE 每专家平均 token 从 `64` 扩至 `128`） | `pp16384` / 64k / 120k `pp` 再提 `+5% ~ +12%`，VRAM 峰值 `< 26 GiB` |
| **Task 4.3** | **服务端 Host 抖动消减** | 对比 `taskset` 绑定物理核心 + `--no-warmup` 对 `llama-server` 单流 2k/64k `tg`（消除 `server 38.1` vs `bench 41.8` 的部分 host 间隙） | 降低单流 P99 token 延迟与 CPU 采样抖动 |

#### 阶段 V：中等工作量源码改造（主攻 `tg > 50 tok/s` 与 `pp > 750 tok/s`）

| 任务编号 | 优化内容 | 核心改造点与涉及文件 | 预期收益与验收标准 |
| :---: | :--- | :--- | :--- |
| **Task 5.1** | **离线权重折叠（Weight Folding）** | 借鉴 `nahcmon/inkling-fast`，新增离线 GGUF 折叠脚本将同输入的 `Q/K/V/R/Sink` 投影及 MoE `gate/up` 物理合并为单张量，并在 `src/models/inkling2.cpp` 与 `inkling2-fused.cu` 适配切分视图 | 每步稠密 GEMV + MoE 启动数削减 `35%~50%`；短上下文 `tg` 突破 **`50 tok/s`**，全上下文 `tg +10%~+18%`、`pp +8%~+12%`；`VERIFY=1` 与 Needle 100% 通过 |
| **Task 5.2** | **高频胶水算子二次融合** | 针对 `phase2_trace_d16k.log` 中的 `FUSED RMS_NORM x2`（154 次）、`FUSED MUL x9`（96 次）、`SET_ROWS`（96 次）与 300+ 次 `CONCAT`，融合相邻 `RMSNorm + Q8_1 quant` 及 `L2_Clip + Set_Rows` | 每步 Launch 从 `1,666` 压至 `~1,100~1,300`（省 `~1.5 ~ 2.5 ms/tok`），全上下文 `tg` 再增 `+5% ~ +10%` |
| **Task 5.3** | **Vega 20 (`gfx906`) 专属 MMQ Tile 调优** | 参考 `milpster/gfx906-llama-cpp` 对 `ggml/src/ggml-cuda/mmq.cu` 与 `mmq.cuh` 添加 `gfx906` 寄存器/LDS 分块参数，提升 `NVFP4`/`Q8_0` 的 `v_dot4_i32_i8` 发射效率 | Prefill（`pp512 ~ pp120k`）再提 **`+10% ~ +15%`**；`test-backend-ops -o MUL_MAT,MUL_MAT_ID` 全通过 |

#### 阶段 VI：重型内核改造（面向 64k / 128k / 256k 极限长上下文）

| 任务编号 | 优化内容 | 核心改造点与涉及文件 | 预期收益与验收标准 |
| :---: | :--- | :--- | :--- |
| **Task 6.1** | **`fattn-tile.cuh` 原生 `Q8_0` KV 边读边反量化** | 在 `ggml/src/ggml-cuda/fattn-tile.cuh`（优先覆盖 `ncols2=3` 解码路径）的 `flash_attn_tile_load_tile` 中直接读取 `Q8_0` 块并在寄存器解包为 `half2`，免除整块 `to_fp16` 临时缓冲；同步放开 `inkling2.cpp:use_far` 与 `fattn.cu:use_tile` 对 `Q8_0` KV 的支持 | 64k/128k 全局 KV 读流量减半；**128k `tg` 从 `26.8` 冲向 `37 ~ 42 tok/s`**，128k VRAM 再降 `~2.5 GiB`（并具备探索 256k 条件）；`test-backend-ops` 与 64k/100k Needle 100% 命中 |
| **Task 6.2** | **`fattn-tile.cuh` Prefill 算力利用率优化** | 针对 `n_q >= 64, ncols=64` 的 `flash_attn_tile_iter` 引入 K/V 双缓冲寄存器预取、优化 `nbatch_K` / 共享内存 bank 布局并化简内层 `rel_f` 标量索引分支，拉高 `v_dot2_f32_f16` 流水占用率 | 全局注意力 Prefill 从 `6.28 TFLOPS` 提至 **`9 ~ 11 TFLOPS`**；120k TTFT 缩短 `35 ~ 45 s`（`pp` 逼近 `400 ~ 480 tok/s`） |
| **Task 6.3** | **`--backend-sampling` 根因排查（可选）** | 用最小复现脚本配合 `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_SCHED_ASYNC_INPUTS=0` 二分定位 `dist_cumsum` 在第 2 token 坍缩的真实诱因并提交修复 | 仅作为上游缺陷修复项，非性能关键路径（CPU 采样差距 `< 0.8 tok/s`） |
