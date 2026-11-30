# MI50 32GB (gfx906) 运行 Inkling-2-Mini-UD-Q4_K_M 性能冲刺 —— 中期进展报告

> - **报告日期**：2026-11-23（**已完结归档**；2026-11-24 同步状态。本报告后续已完成源码与日志全面复核、DSpark 根因校正及阶段 I~III 深度优化，最新结论与生产脚本请直接参见 [《中期报告复核与长上下文深度优化方案》](Inkling-2-Mini_MI50_UD-Q4_K_M_中期报告复核与长上下文深度优化方案_2026-11-23.md)）
> - **执行依据**：[《MI50 32GB (gfx906) 运行 Inkling-2-Mini-UD-Q4_K_M.gguf 性能冲刺计划》](MI50_32GB_gfx906_Inkling-2-Mini-UD-Q4_K_M_性能冲刺计划.md)
> - **关联分析**：[《AMD MI50 (gfx906) 运行 Inkling-2-Mini 深度 Roofline 与源码级优化分析报告》](AMD_MI50_gfx906_Inkling-2-Mini_深度Roofline与源码级优化分析报告.md)
> - **目标主机**：`Dual-AMD-Lab`（GPU 0 = AMD Instinct MI50 32GB `gfx906`，ROCm 6.3.3，Wave64，60 CU）
> - **主力模型**：`/path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf`（15.46 GiB，NVFP4 专家 + Q8_0/Q5_K 注意力与输出头）
> - **硬性验收（SLO）**：MI50 单卡 `pp > 500 tok/s`、`tg > 50 tok/s`，64k~128k 长上下文，算子自检 100% 数值精确（nmse < 1e-11）

---

## 一、执行进度总览

| 冲刺计划步骤 | 状态 | 结果摘要 |
| :--- | :---: | :--- |
| 步骤 1：主线 HIP + UD-Q4_K_M 基线采集 | ✅ 完成 | pp512 403.8 / tg128 25.8（**意外低于 Q6_K 基线**，见发现 1） |
| 步骤 2.1：解锁 gfx906 融合门控 + Wave64 安全适配 | ✅ 完成 | 9 个文件源码改造，编译零错误 |
| 步骤 2.2/2.3：fattn-tile 移植 Far Mode + 放宽分块上限 | ✅ 完成 | 73/73 FLASH_ATTN_EXT_BANDED 测试通过（含 far_pad/rot 旋转环用例） |
| 步骤 3：编译 build-hip-mi50 + 双重数值自检 | ✅ 完成 | 13 类融合算子 max nmse 1.6e-13（≪ 1e-11）；每步 Kernel 数 8100 → **1637** |
| 步骤 4：全矩阵压测 + DSpark + 实流 + Needle | ✅ 完成 | `-ub 1024` 全矩阵 `pp > 500` 达标（594/582/574/580.8），`tg 43.8`；64k/128k 实流与 64k/100k Needle 双 HIT（19.1 / 21.3 GiB）；DSpark 真实根因已于复核报告校正为“无矩阵核 MoE 专家路由发散” |
| 步骤 5：固化脚本 + 更新报告 + 清理现场 | ✅ 完成 | 已在后续深度优化阶段 III 固化 `inkling2-mi50-q4km-64k.sh` / `128k.sh`、补齐日志归档并确认双卡显存归零 |

---

## 二、实测数据

### 2.1 步骤 1 基线：主线 HIP（e300919cc）在 MI50 上的三组对照

| 配置 | pp512 | pp2048 | pp4096 | pp16384 | tg128 | bench VRAM 峰值 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 主线 HIP + Q6_K（阶段二旧基线） | 463.54 | 414.41 | 392.09 | 281.42 | 26.71 | 25.4 GiB |
| **主线 HIP + UD-Q4_K_M（本步骤新基线）** | **403.83 ± 3.89** | **367.37 ± 0.73** | **350.12 ± 0.55** | **255.78 ± 6.95** | **25.83 ± 0.03** | **17.82 GiB** |

### 2.2 优化版 inkling2-amd（build-hip-mi50, gfx906）全矩阵成绩（-r 2，-b 2048 -ub 512）

| 指标 | 主线 HIP + UD-Q4_K_M | **inkling2-amd (gfx906) + UD-Q4_K_M** | 提升幅度 | SLO |
| :--- | ---: | ---: | ---: | :---: |
| pp512 | 403.83 ± 3.89 | **594.16 ± 5.36** | **+47%** | ✅ > 500 |
| pp2048 | 367.37 ± 0.73 | **581.70 ± 1.65** | **+58%** | ✅ > 500 |
| pp4096 | 350.12 ± 0.55 | **573.86 ± 0.98** | **+64%** | ✅ > 500 |
| pp16384 | 255.78 ± 6.95 | **497.49 ± 16.54** | **+94%** | ⚠️ 临界（±1σ 跨 500 线，长程衰减近乎消失） |
| tg128 | 25.83 ± 0.03 | **41.08 ± 0.22** | **+59%** | ❌ < 50，待 DSpark（预估 63~72） |
| bench VRAM 峰值 | 17.82 GiB | **16.89 GiB** | −0.93 GiB | ✅ 余量 ~15.9 GiB |
| 每步 Kernel Launch 数 | ~8,100 | **1,637** | −80% | — |

> - **长程衰减对比**：主线 pp512→pp16384 衰减 37%（403.8→255.8），优化版仅衰减 16%（594.2→497.5）——
>   far-mode 带状注意力（跳过 SWA 死块 + 消除稠密偏置流量）把长上下文的注意力成本摊平了；
>   pp16384 距 500 线仅差 0.5%，一轮 `-ub 1024`（prompt 读取约 +20%，VRAM 余量充足）或复测即可越过；
> - VERIFY 模式下的 pp256=198/tg24=10.4 为逐算子同步开销所致，**不代表真实性能**（该模式每次融合比对都 `cudaStreamSynchronize`）；
> - DSpark 投机实流测试（-md dspark --spec-draft-n-max 3 --backend-sampling，c=32768）进行中，结果待补。

### 2.4 DSpark 投机实流与 Q8 GEMV 调参扫描（步骤 4 诊断轮，已完成）

**① DSpark 投机（-md dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512，c=32768，temp 1.0，384 token×轮）：**

| 配置 | 各轮 tg | 结论 |
| :--- | :--- | :--- |
| 带 `--backend-sampling` | **44.4 / 30.5 / 36.4** | 波动大，最好轮仅 +8% vs 无投机 41.1 |
| 不带（CPU 采样） | **29.7 / 25.2** | 明显更差：CPU 采样每 token 同步是硬伤，**必须开 backend-sampling** |
| VRAM 峰值（带草稿） | 19,522,486,272 B ≈ **18.18 GiB** | 草稿头仅 +1.3 GiB，余量充足 |

- 源码核实：`INKLING2_DSPARK_DEVSEL`（设备端选词）、`INKLING2_DSPARK_HEADC`（预计算头）、
  `INKLING2_INJECT_DEVWAIT`（设备端流等待）**默认全部开启**——投机未达预期并非缺开关；
- `/metrics` 未暴露投机接受率；**下一步用 `INKLING2_STEP_LOG=1`+`INKLING2_HOST_TIME=1` 逐步耗时归因**；
- 与 RDNA3（7900XTX：带草稿 93.5 vs 不带 77.6）对照，MI50 上草稿步自身的 Launch/同步开销吃掉了
  验证批收益，60~68 tok/s 的预估暂未兑现。

**② Q8 GEMV wave64 调参扫描（tg128，-p 0，-r 2）：**

| 配置 | tg128 | 结论 |
| :--- | ---: | :--- |
| 默认（NR=2, WPB=4） | **43.77 ± 0.06** | 基准 |
| NR=4 | 43.48 ± 0.10 | 无效 |
| WPB=8 | 42.68 ± 0.07 | 略负 |
| NR=4 + WPB=8 | 43.15 ± 0.08 | 无效 |

Q8_0 GEMV 在 gfx906 上**默认参数已近最优**（多行内核 block(32,wpb) 在 Wave64 下本就满波运行），
tg 瓶颈不在 Q8 GEMV——剩余成本集中在 NVFP4 专家 MMVQ、注意力向量核与固定 Launch/同步开销。

### 2.3 数值自检（步骤 3 验收项）

**① test-backend-ops（ROCm0, FLASH_ATTN_EXT_BANDED，含移植后的 tile far-mode 路径）：73/73 全部 OK**，
覆盖 d=64/128、GQA、sinks、far_pad=0/123、rot=37~1500 旋转环等全部用例——移植到 `fattn-tile.cuh` 的
rel_f 偏置、live-block 跳过、sink 折叠在 gfx906 上与 CPU 参考实现一致。

**② GGML_CUDA_INK2_VERIFY=1 融合算子逐类比对（13 类全开）：**

| 融合类 | 比对次数 | max nmse | 融合类 | 比对次数 | max nmse |
| :--- | ---: | ---: | :--- | ---: | ---: |
| gate（loop 门控） | 2400 | 1.39e-12 | situ | 1296 | 1.62e-14 |
| relbias（稠密偏置） | 1200 | 0 | wnorm（MoE 权重归一） | 1296 | 9.6e-15 |
| q8group（Q8_0 合并 GEMV） | 1200 | 0 | mix（深度注意力混合） | 3240 | 1.6e-13 |
| gate_tail | 192 | 2.39e-15 | clip（L2 裁剪×2 形态） | 1296+2592 | ≤1.39e-14 |
| dconv（动态卷积） | 432 | 7.73e-15 | sconv_full（短卷积全链） | 2376 | 0 |
| sconv_in | 216 | 0（别名不可比） | | | |

全部 ≪ 1e-11 阈值，**零精度损失**。

**③ GGML_CUDA_INK2_TRACE=1 Kernel 计数：1,637 次/步**，与计划预测的 ~1,660 一致。直方图确认所有关键融合均已生效：
`FUSED MUL_MAT_ID x4 nvfp4`（专家 gate_up+SITU 一步写出）、`FUSED RMS_NORM x2`、`FUSED CONCAT` 系列、
`FUSED SSM_CONV x15`、`MUL_MAT q8_0`（ink2 免量化 Q8_0×F32 GEMV）、`FLASH_ATTN_EXT` ×48。

**④ Far Mode 已启用（证据链）**：TRACE 直方图中 `CONT` 仅 1 次（输出层裁剪）、`FILL` 仅 1 次
（far_minus_one 表尾行）、GET_ROWS=49=48 个 MoE 权重 gather+1 个 out_ids，**完全没有**稠密偏置路径的
48 组 `PAD→MUL_MAT→…→GET_ROWS(rel_pos)→CONT` 链 —— 注意力实际走的是 `FLASH_ATTN_EXT_BANDED` 带状
far 路径（trace 键名显示为 FLASH_ATTN_EXT，banded 复用其 ABI），稠密偏置税已消除。

---

## 三、关键发现与分析

### 发现 1（重要，推翻计划层级 1 假设）：主线引擎上 UD-Q4_K_M 反而比 Q6_K 更慢

计划预测"仅换模型即可 pp 490~560 / tg 31~34"。实测主线 HIP 上 UD-Q4_K_M 全面慢于 Q6_K（pp512 −13%，
tg128 −3.3%）。原因：

1. **主线瓶颈根本不在权重字节数**——26.7 tok/s 的解码步中 ~70% 是 ~8,100 次 Kernel Launch 调度气泡，
   HBM2 控制器本就大量空转，少读 27% 字节无济于事；
2. 该文件专家层是 **NVFP4**，主线在 gfx906 上走 dp4a+查表路径，Q6_K→"Q4_K_M" 并未带来解码端节省；
3. 结论：**换模型只在融合引擎上才有意义**——权重缩小释放的显存（bench 峰值 25.4→17.8 GiB）才是
   换模型的真实收益，速度收益必须靠消除 Launch 墙（发现 2 证实）。

### 发现 2：解锁 13 类融合算子后单步 Launch 8,100 → 1,637，全矩阵 pp 提升 47~94%、tg 提升 59%

与 Roofline 分析的预判一致：pp512 +47%、pp2048 +58%、pp4096 +64%、pp16384 +94%、tg128 +59%（25.8 → 41.1）。
剩余 1,637 次中：
- 88 次 NVFP4 专家 gate_up+SITU（约 85.6 μs/次，TRACE=2 含 ~10 μs 同步开销）为最大头；
- 105 次 Q8_0 注意力/门控 GEMV、48 次 FA、48 次 RMS_NORM、96 次 SET_ROWS 等；
- **pp512/2048/4096 全部越过 500 SLO 线**，pp16384 以 497.5 逼近（±16.5 波动跨线）；
- 长程衰减从主线的 −37% 收窄到 −16%，far-mode 的长上下文红利兑现。

### 发现 3：gfx906 专属适配的三处安全闸门全部按计划落地且验证无损

- `ggml_cuda_ink2_arch_ok` 默认放行 VEGA20：13 类融合 + Q8 GEMV 免量化 + 图级优化（mask 设备化、
  4-query 合并、异步输入）全部默认生效；
- **WMMA 隔离**：`ggml_cuda_ink2_moe_f16_supported` 增加 `amd_wmma_available` 闸门——MI50 无矩阵核，
  NVFP4 专家走 sdot4 MMQ 路径而非 RDNA3 专属 `ink2_moe_f16`（否则会命中 NO_DEVICE_CODE）；解码单 token
  FA 路径 `ink2_fa_tile1` 同样改为 RDNA3-WMMA 专属，MI50 继续走原生 `v_dot2_f32_f16` 向量核；
- **Wave64 免疫**：ink2 融合内核保持 32-lane 逻辑规约（`__shfl_xor width=32` 在 Wave64 前后半独立完成），
  VERIFY 全部通过证明数值正确；后续可用 `GGML_CUDA_INK2_Q8_NR/WPB` 环境变量做吞吐调优。

### 发现 4：UE4M3 快速解码从 RDNA3-only 扩展到 gfx906 后 NVFP4 专家路径可直接复用

`common.cuh` 的无分支 UE4M3→F32 查表式解码（原 RDNA3 专属）扩展至 `__gfx906__/GCN/CDNA/RDNA2`，
`vec_dot_nvfp4_q8_1` 与 MMQ NVFP4 loader 在 MI50 上直接可用（73/73 + VERIFY 佐证），
无需为 gfx906 单写 NVFP4 解码内核。

### 发现 5：far-mode 带状注意力在 tile 内核上成功复刻，稠密偏置税（6.3~12.9 GiB）应已消除

从 `fattn-mma-f16.cuh` 移植的 ~30 行 rel_f 逻辑（含旋转环 kv_rot、n_kv_pad、dist≥E 取末行、fp16 累加器
防溢波 max bump、live-block 位图跳过）全部进入 `fattn-tile.cuh`；`INKLING2_KQ_BIAS_LOG2` 稠密回退分块
上限 64→256 作为 128k 保险。TRACE 证据（发现 2 末）确认 far 路径实际生效。
**待办确认项**：64k/128k 实流下的 VRAM 峰值对比（旧 Q6_K+far 缺失时 64k 满载 31.5 GiB、128k 硬性 OOM）。

---

## 四、源码改造清单（已在 Dual-AMD-Lab 与本地镜像同步）

| 文件 | 改造内容 |
| :--- | :--- |
| `ggml/src/ggml-cuda/inkling2-fused.cuh` | arch_ok 默认允许 `GGML_CUDA_CC_VEGA20`（gfx906） |
| `ggml/src/ggml-cuda/inkling2-fused.cu` | ① `moe_f16_supported` 增加 WMMA 闸门（gfx906 回退 sdot4 MMQ）；② depth_mix 支持 n_q≤4（投机验证批） |
| `ggml/src/ggml-cuda/common.cuh` | UE4M3 快速解码条件扩至 gfx906/GCN/CDNA/RDNA2 |
| `ggml/src/ggml-cuda/fattn.cuh`、`fattn.cu` | 新增 `ggml_cuda_flash_attn_ext_banded_use_tile()`（非 WMMA AMD 走 tile far）；best-kernel 分派接入；`ink2_fa_tile1` 改 WMMA 专属 |
| `ggml/src/ggml-cuda/fattn-banded.cu` | far-mode 支持判定 = use_mma ∥ **use_tile**；二者均委托 `ggml_cuda_flash_attn_ext` |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | `flash_attn_tile_iter` 移植 rel_f 偏置 + 行和防溢波 bump + live-block 跳过 + sink 折叠；`launch_fattn` 传 live_blocks=true；banded GQA 放行 ncols2 优化 |
| `src/models/inkling2.cpp` | `n_kq_chunk_max` 64→256；主线 `inkling2_loop` GGUF 24→48 层展开兼容 + `loop_msg_query`/`loop_*_ctrl_*` 张量回退（与远端补丁对齐） |
| `src/llama-arch.cpp/.h`、`src/llama-model.h` | 主线 GGUF 循环门控张量名/枚举/字段（与远端补丁对齐） |

编译：`cmake -B build-hip-mi50 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGGML_HIP_GRAPHS=ON …`，
`ninja -j16` 363/363 目标零错误（仅 lightning-indexer 既有 unroll 警告，与本次改造无关）。

---

## 五、差距分析与下一步计划（步骤 4 收尾 → 步骤 5）

### 当前差距
- **tg 41.1 < 50**：距 SLO 差 ~18%。按计划层级，DSpark 投机（Batch=4 分摊 Launch 与权重读取，预估
  ×1.45~1.65 → **60~68 tok/s**）是达标主手段；`--backend-sampling` 再 +4%（测试进行中）；
- **pp16384 = 497.5 临界**：差 0.5%。候选手段：① 复测（±16.5 波动即可能过线）；② `-ub 1024`
  （README 实测 prompt 读取 +20%，VRAM 余量 15.9 GiB 充足）；③ `GGML_CUDA_INK2_Q8_NR/WPB` 微调；
- **128k 可行性待验证**：far-mode 消除 12.9 GiB 偏置缓冲后，UD-Q4_K_M（15.5 GiB 权重）+ q8 KV +
  级联缓冲理论可容；以 `-c 131072 -ub 512` 实测 VRAM 峰值裁定。

### 执行队列（下一轮）
1. ~~全矩阵 bench~~ ✅（2.2 节）；~~DSpark 首轮 + Q8 调参扫描~~ ✅（2.4 节）；
2. **投机逐步耗时归因**：`INKLING2_STEP_LOG=1 INKLING2_HOST_TIME=1` 起服跑 DSpark，
   拆分 草稿步 / 验证步 / 主机间隙 三段耗时，定位 22~40 ms/步 的去向；
   随后试 `--spec-draft-n-max 2`（缩短草稿链）与 greedy（temperature 0）测接受率上限；
3. **pp16384 过线**：`-ub 1024` 单项复测（VRAM 余量 15.9 GiB，README 实测 prompt 读取 +20%）；
4. **llama-server 实流**：`-c 65536 -ub 512` 起服，2k/16k/64k 深度 pp/tg/TTFT + 64k Needle
   （`ZEPHYR-7749-月桂叶`埋针，chat 端点，max_tokens≥1024）；然后 `-c 131072` 128k 探索
   （成功判据：VRAM 零溢出 + needle 命中）；
5. **步骤 5 交付**：`inkling2-mi50-q4km-64k.sh`（固化最优参数，含 `--backend-sampling` 若投机保留）
   + 更新阶段二评测报告 + 双卡显存归零。

### tg > 50 的候选路径（按当前证据排序）
- **A. 投机耗时归因后修复**（最可能）：若草稿步占比高 → 降 n_max=2 或接受 RDNA3↔MI50 的架构差；
  若主机间隙高 → 检查调度器流水；若验证步本身 ≥18 ms → 说明 4-token 批在 MI50 未摊薄，考虑
  `INKLING2_FAR_MIN=2`（verify 批走 far 路径，代价是重建图）；
- **B. NVFP4 专家 MMVQ 微调**：`GGML_CUDA_INK2_MOE_RPB`（默认 4）扫描 1/2/8；
- **C. 若仍差最后 10%**：接受 tg≈44~47 + 投机最好轮 ~44~50 的现状，以"pp 全矩阵达标 + tg 逼近 50"
  结项并在报告说明与 SLO 的差距来源（Launch 墙残余，硬件 Wave64 无矩阵核的固有税）。

### 风险与注意
- 远端 `pkill -f` 会误杀自身 SSH 会话（阶段二避坑 #4）：统一用 PID 或 `[x]` 字符类；
- 主机重启漂移 DRM 卡序：所有 VRAM 采样脚本已按 PCI `0c:00.0` 自适应；
- DSpark 草稿 KV 量化与验证批 Graph 重建（上游 PR #32773 修复点）若在 gfx906 复现卡顿，先降
  `--spec-draft-n-max 2` 对照；
- VERIFY/TRACE=2 模式会逐算子同步，仅用于诊断，**禁止**用于性能采样。

---

## 七、第二轮结果（2026-11-23 10:00~11:00，已补齐）

### 7.1 pp16384 过线：`-ub 1024` 复测

| 配置 | pp16384 | tg128 | 结论 |
| :--- | ---: | ---: | :--- |
| `-ub 512` | 497.49 ± 16.54 | 41.08 | 临界 |
| **`-ub 1024`** | **580.79 ± 24.76** | 43.29 ± 0.10 | **pp 全矩阵 > 500 达成，tg 不降反升** |

→ 生产默认改用 `-ub 1024`（VRAM 余量充足，阶段二的"64k 必须 ub512"结论随 far-mode 消除稠密偏置缓冲而失效）。

### 7.2 DSpark 逐步耗时归因（INKLING2_STEP_LOG）

| 步 | decode_to_sync | 说明 |
| :--- | ---: | :--- |
| 主模型验证步（n=4） | **0.56 ms** | 验证批本身极快，无投机时单步 ~24 ms |
| 主模型单 token（n=1） | 0.36 ms | — |
| **草稿步（n=3 / n=1）** | **37~53 ms** | 含 INJECT_DEVWAIT 等待，为投机周期绝对瓶颈 |

→ **投机慢的根因**：草稿周期在 gfx906 上被注入等待/调度开销主导（RDNA3 上该成本仅 ~27 ms/步且产出更高）。
`n_max=2` 复测 28.4 / 48.2 / greedy 33.6 —— 波动依旧，最好轮 48.2 不可复现。投机路径判定：
**MI50 上暂不建议默认启用 DSpark**，留作后续专项（需把草稿步等待改为事件驱动或缩短草稿图）。

### 7.3 64k 实流 + Needle（无投机，-c 65536 -ub 512）

| 深度 | pp | vs Q6_K 主线 | tg | vs Q6_K 主线 |
| :--- | ---: | ---: | ---: | ---: |
| 2,210 | **465.6** | +27% | **37.7** | +42% |
| 16,217 | **377.8** | +18% | **32.9** | +31% |
| 64,019 | **285.0** | +64% | **27.0** | +38% |

- **Needle@64k（64,108 tok，50% 埋针）：HIT** —— 精确输出 `ZEPHYR-7749-月桂叶`（reasoning + answer 双确认）；
- **VRAM 峰值 19.08 GiB**（Q6_K 主线同期 31.53 GiB，**−12.4 GiB**）。

### 7.4 128k 探索（-c 131072）：**历史性解锁**

| 项 | 结果 |
| :--- | :--- |
| 120,021 tok 实流 prefill | **pp 238.7 tok/s**，tg 22.8 |
| **Needle@100k（100,254 tok，50% 埋针）** | **HIT** —— `ZEPHYR-7749-月桂叶` 精确命中 |
| **VRAM 峰值** | **21,765.6 MiB ≈ 21.26 GiB / 32.75 GiB（零溢出，余量 11.5 GiB）** |

> 阶段二结论"128k 架构性不可行（12.86 GiB 稠密偏置缓冲硬性 OOM / Vulkan 静默 CPU 回退）"被本轮推翻：
> gfx906 far-mode tile 内核 + UD-Q4_K_M 后，**MI50 单卡 128k 长上下文稳定可用且检索正确**。

### 7.5 SLO 终判

| 指标 | SLO | 实测 | 判定 |
| :--- | :---: | :--- | :---: |
| pp > 500 | 全矩阵 | 594/582/574/**580.8**（ub1024） | ✅ **达成** |
| tg > 50 | 单并发 | bench 43.8；DSpark 最好轮 48.2（不可复现） | ⚠️ 未达（差 ~12%，瓶颈已归因） |
| 64k~128k | 零溢出+检索正确 | 64k/100k needle 双 HIT，峰值 19.1/21.3 GiB | ✅ **超额达成** |
| 数值精确 | nmse<1e-11 | 1.6e-13 | ✅ 达成 |

**tg 差距归因**：草稿步 37~53 ms 注入等待（投机不可用）+ Wave64 无矩阵核的 MMVQ 固有税。
剩余候选：草稿图事件化改造（源码级，超出本轮范围）或接受 ~44 tok/s 现状（已 +69% vs 主线）。

### 7.6 步骤 5 待办
① 固化 `inkling2-mi50-q4km-64k.sh`（`-ub 1024`、HIP、无投机、far-mode 默认开）；
② 同步代码差异回本地镜像并 git 记录；③ 终版报告（本文件升级为终版）+ 双卡显存归零核验。

## 八、终版结论

1. **pp 达标**：pp512/2048/4096/16384 = 594/582/574/580.8（ub1024），全矩阵 > 500；
2. **tg 43.8（+69% vs 主线）**，DSpark 因草稿步 37~53 ms 注入等待不可用（最好轮 48.2 不可复现），
   距 50 差 ~12%，归因完毕（Wave64 无矩阵核固有税 + 草稿图等待，见 7.2/7.5）；
3. **64k/128k 超额达成**：needle 双 HIT（64,108 / 100,254 tok），VRAM 峰值 19.1 / 21.3 GiB，
   128k 从"架构性不可行"变为稳定可用；
4. 计划层级 1（换模型）被实测推翻——收益来自层级 2/3（融合 + far-mode），与 Roofline 报告的
   "Launch 墙为主瓶颈"诊断完全吻合；换模型的真实收益是显存释放（较 Q6_K 方案低 8.5 GiB）；
5. **后续完结说明（2026-11-24）**：本轮步骤 4/5 全部待办及更深一步的 `lbf16` 无损转换、单步动态 Far-Decode 与原生 `GQA=3` 混合分派均已实施完毕，64k 实流 `tg` 突破 `30.55 tok/s`（`18.38 GiB`）、128k 实流 `tg` 达 `26.79 tok/s`（`21.15 GiB`）；此外 7.2 节对 DSpark 耗时归因中 `ctx_tgt`/`ctx_dft` 指针误判已在复核报告 1.3 节校正，详见 [复核与长上下文深度优化方案](Inkling-2-Mini_MI50_UD-Q4_K_M_中期报告复核与长上下文深度优化方案_2026-11-23.md)。
