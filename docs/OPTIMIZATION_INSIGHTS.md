# `inferbit` 优化演进与实验洞察追踪手册

本手册将 `Inkling-2-Mini`（26.4B MoE 循环 Transformer，中间 12 层循环 3 次等效 48 层）在异构双卡（`MI50 32GB gfx906` + `RX 7900 XT 20GB gfx1100`）上的完整优化链路结构化沉淀为 **「假设 → 架构/内核改动 → 源码提交 → 实测指标 → 关键洞见」**，方便后续基于 `artifacts/` 原始数据进一步挖掘性能边界。

> [!NOTE]
> **核验说明**：本手册已逐项对照 `docs/` 各阶段实测报告、`artifacts/` 原始产物与 [ENGINE_CHANGELOG.md](ENGINE_CHANGELOG.md) 核验，明确区分上游 AMD 基线提交（`8a99999` ~ `b9a7f70`）与本项目定制提交（`3d6f749` 起），并统一标注 16K KLD 统计口径与当前门禁状态。

---

## 一、整体优化演进路线图

```mermaid
flowchart LR
    P0["阶段 0: 环境与基线\nHIP vs Vulkan / lbf16"] --> P1["阶段 1-2: 单卡摸底\n7900XT 极限 & MI50 移植"]
    P1 --> P3["阶段 3: 范式 IV\nINKLING2_FAST_DEV_LAYERS\n循环一致性层切分"]
    P3 --> P4["阶段 4-5: 长文本突破\nQ8_0 混合 KV & slot-save\n256k 解锁"]
    P4 --> P5P["阶段 5 Plus: 深度内核\nDFlash2 / Opt-1A/1B/1C+/2B\nK8V4 KV 缓存"]
    P5P --> P6P["阶段 6 & 6 Plus\nNativeFP4-Q8 混合权重\nStream-K 空块守卫 & 温控"]
    P6P --> P62["Phase 6.2-6.4\nprobabilistic 拒绝采样\n单卡 64k 零跳 & Split-K Opt-2A"]
    P62 --> P65["Phase 6.5\nHIP DPP / 2D RLS\n异步锁页 Ckpt / 质量门禁"]
    P65 --> P66["Phase 6.6\nFWHT DPP / 三路融合 / SWA Q8\nWMMA16 / -np 2&4 统一合批"]
```

---

## 二、分阶段优化追踪矩阵

| 阶段 | 核心痛点与假设 | 关键工程与内核改动 | 关联源码提交 ([ENGINE_CHANGELOG](ENGINE_CHANGELOG.md)) | 代表性实测提升 | 原始数据与报告 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1–2** | `gfx906` 缺少原生 GQA=3 FA 与 Far-Mode；144 个 Loop Gate `F32` 权重低 16 位全零存在显存冗余 | 144 个 Loop Gate 无损 `F32→BF16`；`gfx906` 动态位置 Far-Decode 与原生 `GQA=3` `fattn-tile` | 上游基线 `f3ca3de` ~ `b9a7f70`；本项目 `3d6f749` ~ `723ec0e` | MI50 `lbf16-UD-Q4_K_M` 64k `tg 30.55 t/s`；128k `tg 26.79 t/s` | [artifacts/phase2](../artifacts/phase2/)<br>[阶段二报告](Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md) |
| **Phase 3** | 传统 `--split-mode layer/row` 在循环 Transformer + PCIe 4.0 x8 下存在高频跨卡通信墙 | 首创**范式 IV**（`INKLING2_FAST_DEV_LAYERS` 循环一致性切分）+ `ROCm1` 零拷贝 DSpark | 本项目 `7c5cd66` ~ `b3fde9b` | `Q8_0` 64k `pp 944.5 / tg 70.32 t/s`；`UD-Q4_K_M` `pp2048 2,342.5` | [artifacts/phase3](../artifacts/phase3/)<br>[阶段三报告](Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md) |
| **Phase 4–5** | 长上下文 KV 临时 `to_fp16` 缓冲爆炸；冷启动 Prefill 耗时过长 | 原生 `Q8_0` 混合 KV（零 `to_fp16` 临时缓冲）+ 动态位置 Far-Mode + `slot-save` 磁盘快照 | 本项目 `4faccd0` ~ `a0ed9fc` | `Q8_0` 解锁 256k（235k `tg 28.82`）；128k KV 恢复 `157.5s → 1.5~2.0s` | [artifacts/phase4](../artifacts/phase4/)、[phase5](../artifacts/phase5/)<br>[阶段四报告](Inkling-2-Mini_Dual-AMD-Lab_阶段四_异构双卡Q8长文本深度优化实测报告_2026-11-24.md) |
| **Phase 5 Plus** | RDNA3 算子占用率与显存带宽未吃满；`DFlash2` 需适配双卡零拷贝与低损 KV | `DFlash2` 双卡零拷贝、`Opt-1B` 隐式因果掩码、`Opt-1C+` RDNA3 算子、`Opt-2B` `K8V4`、`Opt-1A` 全局注意力解耦 | 本项目 `56a6b0e`、`ade9e9c` | `Q8_0` 128k/256k `tg 63.0 / 46.8 t/s`；`UD-Q4_K_M` 256k `tg 62.3 t/s` | [artifacts/phase5_plus](../artifacts/phase5_plus/)<br>[阶段五 Plus 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md) |
| **Phase 6 & 6 Plus** | `UD-Q4_K_M` 存在尾层精度妥协；MI50 连续高负载结温逼近 92°C；Stream-K 存在空块冗余 | 合成 `lbf16-NativeFP4-Q8`（`blk.0..19` NVFP4 + `blk.20..23` Q8_0）；`195W/270W` 甜点限功；Stream-K 因果截断空块守卫 | 本项目 `64ed096`、`49be92a` | 16K `K8V4` Prefill 态 (`-b 2048`) KLD `0.00551`（Top1 `97.92%`）；230k 高熵摘要 `60.22 t/s`（较 `Q8_0` `+70.1%`） | [artifacts/phase6](../artifacts/phase6/)<br>[阶段六 Plus 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Plus_第一梯队无损混合权重与温控内核闭环实测报告_2026-11-28.md) |
| **Phase 6.2–6.4** | `t > 0` 交互态采样开销大；64k 场景跨卡 PCIe 跳数冗余；RDNA3 `GQA=3` `K8V4` 解码核未寄存器化 | `O(V+\|q\|)` 无损 `probabilistic` 拒绝采样 + AVX2+FMA Softmax (`4.92×`)；每槽位隔离 `ngram-mod(12)+DFlash2`；64k 单卡零跳；RDNA3 Split-K `Opt-2A` | 本项目 `01b70db`、`4c82aa6`、`1748383` | 64k 单卡合成 **`pp 2,255 / tg 149.7 t/s`**（`t=0`）；16K Decode 态 (`-b 8`) KLD `0.007136`；128k `t=1` Needle **`93.7 t/s`** | [artifacts/phase6](../artifacts/phase6/)<br>[Phase 6.3 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.3_交互态采样向量化与单卡零跳全栈调优实测报告_2026-11-29.md)、[Phase 6.4 报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.4_RDNA3寄存器级Split-K_GQA3_Opt2A解码核实测报告_2026-11-29.md) |
| **Phase 6.5** *(实验 opt-in)* | `warp_reduce_sum` 存在跨 lane `ds_bpermute`；多轮 Checkpoint 同步拷贝拖累 TTFT；静态投机阈值难适配动态熵变；纯 `Q8_0` 128k/256k 缺复测 | HIP DPP 归约 + PR `#30318` `ON_DEVICE` 修复；`draft_dflash2` 在线 2D RLS 离散档位；等长 ubatch + 异步锁页 Checkpoint（`weak_ptr` 加固）；4 桶贝叶斯 `ngram` 竞争；`inferbit_quality_gate.py` | 本项目 `14b49db`（仓库 `1422551`） | 中段增量 TTFT **`-73.1 ms` (64k) / `-82.7 ms` (128k)**；纯 `Q8_0` 256k `t=0` Needle **`76.93 t/s` (`+43.8%`)**；16K Decode KLD `0.00648`；终版复验 `0.00711`（p65 口径）。逐字贪心门禁经六级二分证实为**投机批量验证路径运行间非确定性（基线 `P65/P66=0` 同样失败）**，非本项回归 | [artifacts/phase7/p65_run](../artifacts/phase7/p65_run/)<br>[Phase 6.5 & 6.6 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_HIP_DPP_SWA_Q8与多槽位并发全栈实测报告_2026-11-30.md)<br>[终版复验报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md) |
| **Phase 6.6** *(实验 opt-in)* | `fwht.cu` 旋转存在大量 `ds_bpermute`；28 组三路输入层拆成 3 次 RMSNorm；SWA F16 KV 挤占多槽位显存；`-np 2/4` 因 `split_equal(n_keep_tail=9)` 投机不等长被迫串行拆批且 `n_tokens=16..31` 处于 MoE 真空带 | `fwht.cu` DPP + `ds_swizzle`（`gfx1100` `ds_bpermute=0`）；`ink2_rms_norm3_mul` 融合（`-56` launches/step）；40 层 SWA `Q8_0`（`INKLING2_SWA_KV_Q8=1`）；`MOE_F16=16` / `SITU_MAX_B=15` 阶梯路由；`INKLING2_NP_SYNC_DRAFT=1` 跨槽位统一投机对齐 + `-ub 512` 护栏 | 本项目 `00c5665`（仓库 `eb4df88` / `2b8f406`） | 64k 单卡 Needle **`134.02 t/s`**（增量 `pp +9.2%~10.7%`）；128k Needle **`127.74 t/s`**；256k `t=1` 首破 **`101.01 t/s`**；**`-np 4` 纯并发解码 `+40.0%`（64k `115.15 t/s`）/ `+32.6%`（128k `106.85 t/s`）**，16K Decode KLD `0.007006`；终版复验（`195W/270W` 墙）KLD `0.005522` / `0.005902`，纯并发 `+12.7% ~ +30.7%`、全拓扑 `≤ 18.93 GiB` | [artifacts/phase7/p66_run](../artifacts/phase7/p66_run/)<br>[Phase 6.5 & 6.6 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_HIP_DPP_SWA_Q8与多槽位并发全栈实测报告_2026-11-30.md)<br>[终版复验报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md) |

---

## 三、关键工程洞见与避坑红线

1. **异构双卡切分核心原则（循环一致性）**：对于循环 Transformer，按层顺序对半切分会导致每次循环往返跨 PCIe 传输；将热点循环体整体锚定在算力更强的 RX 7900 XT（`INKLING2_FAST_DEV_LAYERS`），仅把少数尾部/溢出层放在大显存 MI50，可将跨卡通信压降至最低（详见阶段三报告范式 IV 实证）。
2. **混合量化甜点与 KLD 口径统一（`NativeFP4-Q8` + `K8V4`）**：前 20 层专家采用原生 `NVFP4`，后 4 层（`blk.20..23`）与非专家层保持 `Q8_0/BF16`，搭配 `K8V4`（Key Q8_0 / Value Q4_0）全局 KV Cache。16K KLD 需按评测批大小区分口径：Prefill 态（`-b 2048`）为 `0.00551`（Top-1 `97.92%`），严格 Decode 态（`-b 8`）为 `0.007136`（F16 SWA）/ `0.007006`（Q8 SWA），均严守 `< 0.008` 与 `≥ 97.0%` 质量门禁。
3. **投机采样多租户安全边界**：`ngram-mod` 若共享全局状态会在多并发请求间产生上下文污染，必须开启 `INKLING2_NGRAM_ISOLATE=1`（按槽位隔离并在请求边界重置）；同时在 `-np >= 2` 跨槽位截断草稿后必须调用 `common_speculative_truncate_last_draft` 同步更新 `dflash2` `adapt_last_draft` 与 `ngram-mod` `n_draft_last`，防止右删失 MLE 漂移与 `ngram-mod` 误清空重哈希。
4. **硬件甜点功耗与温控**：MI50 被动散热在连续多任务长文本下需锁定 `195W` 甜点限功与主动风道，否则在纯 `Q8_0` 256k 连续背靠背预填充等极限负载下结温可达 `92.0°C`（突破 `88.0°C` 生产红线）。
5. **非回环服务安全守卫**：生产脚本默认绑定 `127.0.0.1`（放行 `localhost` / `::1`）；跨机暴露 `0.0.0.0` 时强制校验 `LLAMA_API_KEY`。
6. **AMD HIP DPP 语义陷阱与原地别名安全边界（Phase 6.6 实证）**：在 `fwht.cu` `head_dim=128` 蝶形中，`h=4` 对应 `lane ^ 4` 必须使用 `ds_swizzle(0x101F)`（`ROW_HALF_MIRROR` 实际计算 `lane ^ 7`，混用会导致数值错误）；在 `ink2_rms_norm3_mul` 三路融合中，循环层 `ggml_gallocr` 会将前路 `control` 缓冲区原地复用于后路输出（`ds[b]->data == xs[b2]->data`），需通过按行顺序分支（`SEQ=true`）严格限定仅允许同基址指针复用并拒绝偏移重叠，方可安全命中全部 28 组三路层（`-56` launches/step）。
7. **40 层 SWA `Q8_0` + `fwht.cu` DPP 正交协同（Phase 6.6 实证）**：开启 `INKLING2_SWA_KV_Q8=1` 后每步 FWHT 旋转从 32 次增至 192 次，但因 `fwht.cu` 在 `gfx1100` 实现 `ds_bpermute=0`，SWA `Q8_0` 不仅每槽位省 `75–115 MiB`（`-np 4` 省 `~450 MiB`）、令多轮增量 `pp` 提速 `+9.2% ~ +10.7%`，而且在 64k 单卡上三项任务的单步延迟全面优于 F16 SWA（16K Decode KLD `0.007006 < 0.008`）。
8. **混合循环记忆 `-np 2/4` 并发合批根因、`-kvu` 陷阱与多流注意力边界**：Inkling-2-Mini 的 `llama-memory-hybrid-iswa` 要求 `split_equal(..., n_keep_tail = n_rs_seq + 1 = 9)`，各槽位自适应投机长度不等时会触发强制串行拆批；切忌盲目开启 `-kvu`（并发预填充与解码交错时会被拖慢至 `150 t/s`）；正确解法是在 `n_active > 1` 时通过 `INKLING2_NP_SYNC_DRAFT=1` 对齐草稿长度（配合 `common_speculative_truncate_last_draft` 状态同步）+ 将 RDNA3 WMMA 阈值 `GGML_CUDA_INK2_MOE_F16` 降至 `16`（`pp16/24/28` 提速 `+14.3% ~ +18.2%`）+ `-ub 512` 显存护栏。此外需注意当前 `banded_decode_base` 受限于 `llama_kv_cache::get_n_kv_pos_contiguous()` 的单流约束（`sinfo.n_stream() == 1`），`-np >= 2` 合并验证批（`n_tokens <= 32`）仍会走全局层稠密相对偏置分块路径，彻底消除该退化需后续协同改造多流 KV 连续性追踪与 `ne[3] = n_stream` banded FA 内核。
9. **Roofline 理性否决记录——2-bit LM Head 粗筛**：200k 词表 `Q8_0` LM Head 权重仅 `435 MB`（RX 7900 XT 耗时 `~0.67 ms`，不足单步 `1.8%`），且仅对 `temp=0` 生效并额外挤占 `~110 MiB` 紧缺显存，不具工程性价比，已明确否决。
10. **审计门禁闭环纪律**：任何涉及核函数累加顺序、投机采样或异步 Checkpoint 的优化在合入默认生产路径前，必须同步归档终版二进制的 `NMSE`、`KLD` 与 `rewind_exact_match` 门禁产物；同时 Needle 评测必须严格校验非空 `content` 正文，杜绝 `reasoning_content` 拼接引发的空正文假阳性。
11. **投机解码的逐字一致性要分两层看（Phase 6.5/6.6 二次复验实证）**：① **跨路径**：`DRAFTER=none`（`Q=1`）与投机验证（`Q≥2`）走不同数值核，近分平局处分叉（前 64 字符一致、语义等价），`P65/P66=0` 基线同样失败，只投机 1 token 也复现；已排除 `dft_ms` RLS 计时（仅 `RLS=1` 生效）、`atomicAdd`（定制核函数为 0）、HIP Graph、`FUSE_V2`、`GATE_MT`。② **同路径重复性**：每个进程的**首次推理**与后续推理数值不同（同一进程同一请求三次为 `[704,692,692]`），预热一次后进程内与跨进程均逐字一致。故门禁必须先预热、再分层判定（同路径严格逐字 + 跨路径 logit margin），不能只用“前 N token 一致率”。
12. **功耗墙结论依赖采样率与采样节点**：1 Hz 的 `power1_average` 会把短时尖峰与滚动平均混叠，曾导致 `p95 = 295–364 W` 的误判；5 Hz 复测同一 `64k -np 4` 场景得 `p95 ≈ 264–277 W`（贴 `270 W` 墙）、峰值 `311–332 W`、越限样本 `4–7%`，`sclk` 无明显掉频。同时 `-np 4` 同一配置复跑可得 `114.37 / 114.33 / 115.15 t/s`（`accept≈31%`），而首轮 `103.69` 对应 `accept=28.6%`，`t/s÷accept ≈ 3.6–3.7`——吞吐波动由**草稿接受率**驱动，不能归因于功耗墙限频。温控评估应使用 ≥5 Hz 采样并同时记录 `sclk`。

---

## 四、数据与脚本索引

- **自动化基准脚本**：`scripts/benchmarks/phase2/` ~ `scripts/benchmarks/phase7/`（含 [p65_verify_and_bench.sh](../scripts/benchmarks/phase7/p65_verify_and_bench.sh)、[p66_verify_and_bench.sh](../scripts/benchmarks/phase7/p66_verify_and_bench.sh)）
- **质量门禁与单元测试**：[inferbit_quality_gate.py](../scripts/benchmarks/inferbit_quality_gate.py)、[test_inferbit_quality_gate.py](../tests/test_inferbit_quality_gate.py)
- **原始日志与指标**：`artifacts/phase2/` ~ `artifacts/phase7/`（含 `p65_run/`、`p66_run/`、`llama-bench` 输出、ISA 审计、VRAM/温度遥测、KLD 对比、TTFT A/B 与 `-np 2/4` JSON）
- **并发矩阵实测（64k/128k/256k × `-np 1/2/4`）**：[矩阵报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_64k_128k_256k_并发矩阵实测报告_2026-11-30.md)、`artifacts/phase7/gate_main/matrix/`（含 5 Hz `pw_*.csv`：功耗/`sclk`/`gpu_busy_percent`/显存）
- **历史早期脚本**：`scripts/legacy/`（Phase 1–2 原型补丁与监控脚本）
- **核心工具脚本**：
  - [build_native_fp4_q8_gguf.py](../scripts/build_native_fp4_q8_gguf.py)：合成 `NativeFP4-Q8` 混合权重（含原子写入与校验）
  - [convert_loop_gates_bf16.py](../scripts/convert_loop_gates_bf16.py)：144 个 Loop Gate `F32→BF16` 无损转换
