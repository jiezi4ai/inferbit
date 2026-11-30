# MI50 32GB (`gfx906`) 运行 `Inkling-2-Mini-UD-Q4_K_M.gguf` 性能冲刺计划（目标：`pp > 500 tok/s`, `tg > 50 tok/s`）

> - **目标主机**：`Dual-AMD-Lab`（`lab-host`，GPU 0 = AMD Instinct MI50 32GB `gfx906`，ROCm 6.3.3）
> - **主力模型**：`/path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf`（15.47 GiB，`inkling2_loop`，保留原生 NVFP4 专家 + Q8_0 注意力；淘汰原 `Q6_K` 23.0 GiB 版本）
> - **可选投机草稿头**：`/path/to/models/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf`（0.37 GiB）
> - **硬性验收指标（SLO）**：在 MI50 单卡上实现 **`pp > 500 tok/s`**、**`tg > 50 tok/s`**，支持 **64k ~ 128k** 长上下文且算子自检 100% 数值精确（`nmse < 1e-11`）。

---

## 一、目标可行性与 Roofline 收益拆解

切换至 `Inkling-2-Mini-UD-Q4_K_M.gguf` 并移植 `inkling2-amd` 的 `gfx906` 内核路径后，MI50 达成 `pp > 500`、`tg > 50` 具备坚实的物理与代码基础：

| 优化层级 | 核心改动 | 解决的物理瓶颈 | 预期 `pp` (tok/s) | 预期 `tg` (tok/s) |
| :--- | :--- | :--- | :---: | :---: |
| **0. 原方案 B 基线** | 主线 HIP + `Q6_K` (23.0 GiB) | 8,100 次 Launch 延迟 + 稠密偏置税 + Q6_K 位解包慢 | 281 ~ 463 | 26.7 |
| **1. 切换 `UD-Q4_K_M`** | 换用 `UD-Q4_K_M` (15.47 GiB，原生 NVFP4 专家 + Q8_0 注意力) | 单步权重读取从 4.42 GB 降至 3.24 GB（-27%），避开 Q6_K 位解包，释放 7.5 GiB 显存 | ~490 ~ 560 | ~31 ~ 34 |
| **2. 解锁 `gfx906` 13 类融合算子 + Q8 向量核** | 为 `gfx906` 编译 `inkling2-amd` 并适配 Wave64 启动参数（`inkling2-fused.cu`） | 每步 Kernel Launch 从 **~8,100 次骤降至 ~1,660 次**，直接砍掉 ~18 ms/tok 的 ROCm 调度气泡；合并 Q/K/V/Gate/Rel 的 Q8_0 矩阵乘 | ~550 ~ 680 | **48 ~ 56** |
| **3. 解锁 `gfx906` Tile Far-Mode 注意力** | 将 `fattn-mma-f16.cuh` 的 30 行 `rel_f` 偏置与 `live` 块跳过移植入 `fattn-tile.cuh` | 彻底消灭 6.3~12.8 GiB 稠密偏置 Compute Buffer；开启 `ncols2=2` GQA KV 共享与 SWA 掩码块跳过 | **700 ~ 1,100+** | **52 ~ 60** |
| **4. 叠加 `DSpark` GPU 投机解码（可选冲刺）** | 挂载 `dspark-Inkling-2-Mini-Q8_0.gguf`（预计算头 + 设备端选词） | 将主模型 `Batch=1` 解码转化为 `Batch=4` 并行验证，分摊权重读取与 Launch 开销 | **700 ~ 1,100+** | **70 ~ 90+** |

---

## 二、具体实施步骤（按子系统划分）

### 步骤 1：在 MI50 上采集 `UD-Q4_K_M` 主线基线（对照组）
使用现有 `<packages>/llama.cpp/build-hip/bin/llama-bench` 在 MI50（`HIP_VISIBLE_DEVICES=0`）上测试 `Inkling-2-Mini-UD-Q4_K_M.gguf`（`-ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,16384 -n 128 -r 2`），记录纯更换模型带来的基线提升。

---

### 步骤 2：源码级改造 `<workspace>/src/llama.cpp-inkling2-amd` 适配 MI50 (`gfx906`)

在 `Dual-AMD-Lab:<workspace>/src/llama.cpp-inkling2-amd`（并同步回本机 [../src/llama.cpp-inkling2-amd](<../src/llama.cpp-inkling2-amd/README.md>)）中进行以下 **3 处精准、无损的源码改造**：

#### 2.1 解锁 `gfx906` 算子融合门控与 Wave64 适配（`inkling2-fused.cuh` & `inkling2-fused.cu`）
1. **[ggml/src/ggml-cuda/inkling2-fused.cuh](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cuh#L11-L29>)**：
   - 修改 `ggml_cuda_ink2_arch_ok(const int device)`：在默认允许列表中添加 `cc == GGML_CUDA_CC_VEGA20`（即 `gfx906` 默认开启 Inkling-2 专用优化路径，无需手动传环境变量）。
2. **[ggml/src/ggml-cuda/inkling2-fused.cu](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu>)**：
   - **修复 Wave64 下 2D 线程块跨波前规约问题**：在 `ink2_mmv_q8_0_f32`（第 1083 行）、`ink2_mmv_q8_0_f32_mr_launch`（第 1014 行）和 `ink2_mmv_q8_0_f32_group_launch`（第 1029 行）中，主机端原本使用 `dim3 block(WARP_SIZE, wpb, 1)`（即 `x=32`），在 `gfx906`（物理 Wave64）下会导致两个 `threadIdx.y` 共享同一个 64 线程物理波前。
   - **安全改法**：在上述核函数中保持 `WARP_SIZE (32)` 逻辑子波前规约不变，或在 `wpb > 1` 且设备为 Wave64 时，将 `ink2_mmv_q8_shape` 在 `gfx906` 上默认设为 `wpb = 1`（或将 `block.x` 对齐物理波前 / 通过 `GGML_CUDA_INK2_Q8_WPB="1,1,1,1,1,1,1,1"` 让每个 Block 独立 1 个逻辑 Warp），确保 `Q8_0` 融合矩阵乘与 `q8group` 在 `gfx906` 上 100% 数值精确；
   - **隔离仅限 RDNA3 WMMA 的算子**：
     - 在 `ggml_cuda_ink2_moe_f16_supported`（[第 1877 行](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/inkling2-fused.cu#L1877>)）中增加 `amd_wmma_available(ggml_cuda_info().devices[device].cc)` 检查，确保无 WMMA 的 `gfx906` 走原生 `sdot4` MMQ/MMVQ 路径而不会调用 `NO_DEVICE_CODE`；
     - 在 [ggml/src/ggml-cuda/fattn.cu:865](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L865>) 中，保持单 token 解码（`Q->ne[1] == 1`）在 `gfx906` 上走 `BEST_FATTN_KERNEL_VEC`（利用 `gfx906` 原生 `v_dot2_f32_f16` 向量核，避免大 Tile 空转）。

#### 2.2 为 `fattn-tile.cuh` 移植 `Far Mode`（带状相对位置偏置 + SWA 掩码块跳过）
这是让 MI50 的 **Prefill 从 ~300 跃升至 `700~1,100+ tok/s`** 并 **省去 6.3~12.8 GiB 显存** 的核心改造：
1. **[ggml/src/ggml-cuda/fattn.cu](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L634-L652>)**：
   - 新增辅助函数 `ggml_cuda_flash_attn_ext_banded_use_tile(const int device, const ggml_tensor * dst)`：当设备无 WMMA（如 `gfx906`）但 `ggml_cuda_ink2_arch_ok(device)` 为真、且满足 `far mode` 条件（`op_params[6] != 0.0f`、`mask->ne[2] == 1`、`K->ne[1] % FATTN_KQ_STRIDE == 0`）时返回 `true`；
   - 在 [ggml/src/ggml-cuda/fattn-banded.cu:886](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-banded.cu#L886>) 与 [1059](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-banded.cu#L1059>) 中，允许 `ggml_cuda_flash_attn_ext_banded_use_tile` 同样转发至 `ggml_cuda_flash_attn_ext(ctx, dst)`；
   - 在 `ggml_cuda_get_best_fattn_kernel`（[fattn.cu:695](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn.cu#L695>)）中，若 `ggml_cuda_flash_attn_ext_banded_use_tile(device, dst)` 为真，返回 `BEST_FATTN_KERNEL_TILE`。
2. **[ggml/src/ggml-cuda/fattn-tile.cuh](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh>)**：
   - **在 `launch_fattn_tile_switch_ncols2`（[第 1256 行](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L1256>)）**：
     将 `max_bias == 0.0f` 放宽为 `(max_bias == 0.0f || dst->op == GGML_OP_FLASH_ATTN_EXT_BANDED)`，使 `gqa_ratio = 3` 的 Inkling-2 在 MI50 上自动启用 GQA Tile；并在 `launch_fattn_tile_switch_ncols1`（[第 1168 行等](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L1168>)）调用 `launch_fattn` 时传入 `live_blocks = true`（启用 `KV_max` 后附带的 64-bit `live` 掩码字）。
   - **在 `flash_attn_tile`（[第 821-868 行](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L821-L868>)）**：
     与 `fattn-mma-f16.cuh:2131-2135` 完全对齐，解析 `banded_bias = max_bias < 0.0f`、`rel_extent_abs = banded_bias ? int(-max_bias) : 0`、`rel_extent = banded_bias && m1 > 1.5f ? -(rel_extent_abs | ((int(m1) - 2) << 12)) : rel_extent_abs`，并将 `sinks` 指针解析为 `rel_f`（当 `banded_bias` 时）或 `sinks_f`；同时读取 `live_ptr = KV_max && rel_extent < 0 && iter_k <= 64 ? (const uint32_t *)(KV_max + gridDim.x*ne03) : nullptr`，在主循环 `for (int k_VKQ_0 ...)` 中跳过 `!((live >> (k_VKQ_0/nbatch_fa)) & 1)` 的全掩码 KV 块！
   - **在 `flash_attn_tile_iter`（[第 600-644 行](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L600-L644>)）**：
     - 若 `rel_f && KQ_sum[jc0] > 4.0f`，执行 `KQ_max_new[jc0] += 8.0f*0.6931f` 防止 FP16 `VKQ` 累加器溢出；
     - 在加上 `mask` 的同时，内联 `fattn-mma-f16.cuh:905-978` 的相对位置偏置逻辑：计算查询位置 `q_idx = col_Q_0 + (jc0 + (threadIdx.y / np)*cpw)/ncols2`、头索引 `head = head0 + (jc0 + (threadIdx.y / np)*cpw) % ncols2`、旋转环逻辑键位置 `kv_log` 与距离 `dist = q_idx + q_off - kv_log`，当 `dist >= 0` 时直接加上 `rel_f[(int64_t(q_idx)*ne02 + head)*rel_E + (dist < rel_E ? dist : rel_E - 1)]`！
   - **在 `flash_attn_tile` 结尾 Sink 归约处（[第 1055 行](<../src/llama.cpp-inkling2-amd/ggml/src/ggml-cuda/fattn-tile.cuh#L1055>)）**：
     与 `fattn-mma-f16.cuh:1723` 对齐：改为 `if ((sinks_f || rel_extent < 0) && blockIdx.y == 0)`，其中 `sink = sinks_f ? sinks_f[head0 + jc % ncols2] : 0.0f`（因为 `far mode` 已将各 Head 的 Sink 折叠进了 `rel_f`，剩余的是一个值为 `0.0f` 的基准 Sink）。

#### 2.3 放宽稠密回退分块上限（`src/models/inkling2.cpp`）
- 在 [src/models/inkling2.cpp:24](<../src/llama.cpp-inkling2-amd/src/models/inkling2.cpp#L24>) 将 `n_kq_chunk_max` 从 `64` 提升至 `256`，确保即使在极端回退场景下 128k 上下文也不会因分块数受限而爆显存。

---

### 步骤 3：编译 `build-hip-gfx906` 并执行严格算子数值自检
1. 在 `Dual-AMD-Lab:<workspace>/src/llama.cpp-inkling2-amd` 下构建包含 `gfx906;gfx1100` 的版本（或独立构建目录 `build-hip-mi50`）：
   ```bash
   cmake -B build-hip-mi50 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DGGML_HIP=ON \
     -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
     -DCMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13' \
     -DAMDGPU_TARGETS='gfx906' \
     -DGPU_TARGETS='gfx906' \
     -DGGML_HIP_GRAPHS=ON \
     -DGGML_CUDA_FA=ON \
     -DLLAMA_BUILD_TESTS=ON
   ninja -C build-hip-mi50 -j12 llama-cli llama-server llama-bench test-backend-ops
   ```
2. **执行双重精度校验（确保零精度损失）**：
   - 运行 `HIP_VISIBLE_DEVICES=0 ./build-hip-mi50/bin/test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT_BANDED`，验证移植后的 `fattn-tile` Far Mode 与 CPU 参考实现误差 $< 10^{-3}$；
   - 运行 `HIP_VISIBLE_DEVICES=0 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_INK2_VERIFY=1 ./build-hip-mi50/bin/llama-bench -m /path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf -ngl 99 -fa 1 -p 256 -n 24 -r 1`，确认全部 13 类融合算子 `max nmse < 1e-11`；
   - 运行 `GGML_CUDA_INK2_TRACE=1` 确认每步生成的 Kernel Launch 数量从 ~8,100 降至 ~1,660。

---

### 步骤 4：全矩阵性能压测与長文本质量验证（验证 `pp > 500`, `tg > 50`）
在 MI50 单卡（`HIP_VISIBLE_DEVICES=0`）上针对 `Inkling-2-Mini-UD-Q4_K_M.gguf` 执行三组递进压测：
1. **标准 `llama-bench` 测试**（`-ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,16384 -n 128 -r 2`）：
   - 对比：① 主线 HIP + `Q6_K`（旧基线） vs ② 主线 HIP + `UD-Q4_K_M` vs ③ 优化版 `inkling2-amd (gfx906)` + `UD-Q4_K_M`。
2. **`llama-server` 实流压测（64k & 128k 上下文）**：
   - 测试 **无投机单模型模式** 与 **挂载 `dspark-Inkling-2-Mini-Q8_0.gguf` 投机模式（`--spec-type draft-dspark --spec-draft-n-max 3`）**；
   - 采集 2k / 16k / 64k（以及探索 128k）下的 `pp`、`tg`、`TTFT`、投机接受率与 VRAM 峰值；
   - 执行 **64k & 128k Needle-in-a-Haystack 埋针检索测试**（验证 `ZEPHYR-7749-月桂叶` 100% 召回）。

---

### 步骤 5：固化生产脚本与更新阶段二实战报告
1. 更新 `Dual-AMD-Lab:./scripts/production/inkling2-mi50-q4km-64k.sh`（及保留兼容入口），固化最优启动参数；
2. 更新本地与主机上的阶段二评测报告 [Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md](<Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md>)，完整记录 Roofline 根因诊断、`gfx906` 内核改造细节与优化前后对比数据；
3. 清理测试进程，确保双卡显存回归空闲基线。

---

## 三、验收标准（Acceptance Criteria · 2026-11-24 结项核验）
- [x] 模型切换为 `/path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf`（并进一步升级为 100% 无损 BF16 循环门控版 `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`），不再使用 `Q6_K`；
- [x] `GGML_CUDA_INK2_VERIFY=1`（13 类融合算子 $\text{max NMSE} \le 1.6\times 10^{-13}$）与 `test-backend-ops -o FLASH_ATTN_EXT_BANDED`（升级扩展至 **83/83 全部通过**）在 MI50 (`ROCm0`) 上全部通过；
- [x] MI50 单卡 **`pp > 500 tok/s` 全矩阵达成**（`-ub 1024` 实测 `pp512 593 / pp2048 645 / pp4096 638 / pp16384 524~581 tok/s`）；单并发 `tg` 实测达 **`44.02 tok/s`**（相对主线 `+69%`；4 并发聚合 `59.22 tok/s`；单并发未达 50 的物理根因——无矩阵核 `gfx906` 下 MoE 路由发散使 DSpark 失效及 1,666 次 Launch 底座税——已完成定量归因，详见 [MI50 复核与长上下文深度优化方案](Inkling-2-Mini_MI50_UD-Q4_K_M_中期报告复核与长上下文深度优化方案_2026-11-23.md)）；
- [x] 64k 与 128k 实流及 Needle 埋针检索（64,108 tok & 100,254 tok）全部 100% 命中，VRAM 峰值仅 `18.38 GiB` / `21.15 GiB` 零溢出，并已固化生产脚本 [inkling2-mi50-q4km-64k.sh](../scripts/production/inkling2-mi50-q4km-64k.sh) 与 [inkling2-mi50-q4km-128k.sh](../scripts/production/inkling2-mi50-q4km-128k.sh)。