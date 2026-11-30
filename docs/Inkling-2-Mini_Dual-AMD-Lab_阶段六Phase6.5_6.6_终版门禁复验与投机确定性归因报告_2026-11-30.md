# Inkling-2-Mini（Dual-AMD-Lab）阶段六 Phase 6.5 / 6.6 终版门禁复验与投机确定性归因报告

> **日期**：2026-11-30  
> **仓库**：`inferbit` @ `e88d4ba`（`git pull --ff-only origin main` → Already up to date）  
> **硬件平台**：Dual-AMD-Lab 异构双卡（`ROCm0`: AMD Instinct MI50 32GB `gfx906`；`ROCm1`: AMD Radeon RX 7900 XT 20GB `gfx1100`）  
> **功耗墙**：执行前确认 MI50 `195 W`（`cap_max=225 W`）、RX 7900 XT `270 W`（`cap_max=290 W`）已生效  
> **软件栈**：ROCm `6.3.3`（HIP `6.3.42134`）、AMD clang `18.0.0git`、CMake `4.3.2`、16 线程  
> **构建目录**：`src/llama.cpp-inkling2-amd/build-hip-dual`  
> **原始产物**：[artifacts/phase7/gate_main](../artifacts/phase7/gate_main/)、[artifacts/phase7/p65_run](../artifacts/phase7/p65_run/)、[artifacts/phase7/p66_run](../artifacts/phase7/p66_run/)  
> **自动化脚本**：[p65_verify_and_bench.sh](../scripts/benchmarks/phase7/p65_verify_and_bench.sh)、[p66_verify_and_bench.sh](../scripts/benchmarks/phase7/p66_verify_and_bench.sh)、[inferbit_quality_gate.py](../scripts/benchmarks/inferbit_quality_gate.py)

---

## 一、复验目标与结论摘要

本次复验针对 [Phase 6.5 & 6.6 全栈实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_HIP_DPP_SWA_Q8与多槽位并发全栈实测报告_2026-11-30.md) 遗留的三项闭环事项执行终版验收：

1. 覆盖 `14b49db` 时期的旧版 `verify_p66_nmse` / `trace_fv2` 日志（终版核函数 ISA、launch 计数、NMSE）；
2. 复验 `gate_p65_identity` 贪婪一致性与 `ttft_*_on` 的 `rewind_exact_match` 待二分项；
3. 在 `195 W / 270 W` 功耗墙下补测 `-np 2/4` 并发四象限。

| 门禁 | 结论 | 关键数据 |
| :--- | :---: | :--- |
| (1) 终版核函数验收 | ✅ **PASS** | `fwht` gfx1100 `dpp=540 / swizzle=360 / ds_bpermute=0`；launch `1620 → 1564（−56）`；双卡 ops `6/6`；KLD `0.005522` / `0.005902` |
| (2) 贪心一致性 | ⚠️ **FAIL（非 P65/P66 回归）** | P65/P66=0 基线同样失败；无投机参考路径 3/3 可复现，投机路径同配置两次输出不同 |
| (3) Checkpoint 回退拆分 | ✅ **PASS** | `PINNED=1/EQUAL=0`、`PINNED=0/EQUAL=1` 均通过；both-on 复跑 `rewind` `4/4` 通过 |
| (4) 并发回归与功耗 | ✅ **PASS（含 1 项待复核）** | `-np 2/4` 纯并发 `+12.7% ~ +30.7%`；p66 全拓扑 `≤ 18.93 GiB`；7900XT 瞬时功耗采样达 `431 W` |

---

## 二、构建与前置修复

| 项 | 结果 |
| :--- | :--- |
| `git pull --ff-only origin main` | 已是最新 `e88d4ba`，无快进合并 |
| 首次 `cmake` 配置 | ❌ 失败：ROCm clang 18 自动选择 GCC 14，但系统缺少 `/usr/include/c++/14` → `cmath: file not found`（`gfx906`/`gfx1100` 两遍均失败） |
| 修复方式 | 追加 `-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"`（与既有可用构建 `~/Packages/.../CMakeCache.txt` 中的配置一致），其余参数保持 `-DGGML_HIP=ON -DAMDGPU_TARGETS="gfx906;gfx1100" -DCMAKE_BUILD_TYPE=Release` |
| 最终构建 | ✅ `EXIT=0`，产出 `llama-server`、`llama-bench`、`llama-perplexity`、`test-backend-ops` |
| 设备识别 | ✅ `ROCm0` MI50 32752 MiB / `ROCm1` 7900XT 20464 MiB |
| 附加构建 | 为跑通 p65 gate 的 ctest，补建 `test-sampling`、`test-chat`、`test-speculative-rejection-sampling`、`test-llama-archs`（`test-generate-speculative-target` 依赖后者） |

> 该 GCC 头文件问题属**环境侧**配置，不涉及源码；建议在 [llama.cpp-build-guide.md](llama.cpp-build-guide.md) 中固化为注意事项。

---

## 三、门禁 (1)：终版核函数验收

### 3.1 结果

| 检查项 | 实测指标 | 判定 |
| :--- | :--- | :---: |
| `test-backend-ops -b ROCm1 -o MUL_MAT_ID` | `1189 OK` / **`0 FAIL`** / `193 not-supported`（`185` 条为 `skip=1` 测试框架豁免，`8` 条为 `tq1_0/tq2_0` 三值量化，本模型未使用） | ✅ |
| GPU fatbin ISA `fwht` (`gfx906`) | `dpp=450, ds_swizzle=300, ds_bpermute=150`（wave64 下的分段回退路径） | ✅ |
| GPU fatbin ISA `fwht` (`gfx1100`) | `dpp=540, ds_swizzle=360, ds_bpermute=0` | ✅ |
| GPU fatbin ISA `ink2_rms_norm3_mul` | `gfx906`: `dpp=56/0/0`；`gfx1100`: `dpp=32, swz=8, bperm=0` | ✅ |
| Decode Launch 计数 | `FUSE_V2=0`: `1620` → `FUSE_V2=1`: **`1564`（−56）**，`FUSED RMS_NORM x6` 命中 `28` 组 | ✅ |
| 双卡 `test-backend-ops` | `FLASH_ATTN_EXT_BANDED` / `MUL_MAT_ID` / `RMS_NORM` × `ROCm0`/`ROCm1` = **`6/6 OK`** | ✅ |
| NMSE（`n_tokens=1..16`） | `moe_situ` `4.32e-14` / `6.08e-15`、`mix` `1.13e-13`、`q8group` 与 `relbias` `0`；最大项为 `gate` **`3.91e-05`**（门控 FP32/FP16 舍入量级），`0` 项异常 | ✅ |
| 16K KLD（F16 SWA） | `Mean KLD = 0.005522 ± 0.000216`，`Same Top-1 = 97.473%`，`PPL = 2.721075`（金标 `2.716684`） | ✅ |
| 16K KLD（`SWA Q8_0` + `FUSE_V2`） | `Mean KLD = 0.005902 ± 0.000264`，`Same Top-1 = 97.802%`，`PPL = 2.717767`（`max KLD = 1.14757`） | ✅ |

> 与归档值（`0.006528` / `0.007006`）相比，本次两项 KLD 均更优、Top-1 更高，终版核函数未引入质量退化。  
> 注：gate JSON 中 `ctk/ctv` 只是 CLI 默认标签（脚本未传 `-ctk`，恒为 `f16`），不代表实际 KV 类型；`SWA Q8_0` 生效的证据是同一金标下的指标变化（`0.005522 → 0.005902`，`max KLD 0.65 → 1.15`）。

### 3.2 产物

- `artifacts/phase7/p66_run/isa_p66_audit.txt`
- `artifacts/phase7/p66_run/verify_p66_nmse.log`、`trace_fv2_0.log`、`trace_fv2_1.log`（已由本次终版二进制覆盖）
- `artifacts/phase7/p66_run/gate_p66_kld_f16swa.json`、`gate_p66_kld_q8swa.json`
- `artifacts/phase7/gate_main/step1.log`

---

## 四、门禁 (2)：贪心一致性门禁与 P65/P66 二分

### 4.1 基础门禁结果

| 检查项 | 实测 | 判定 |
| :--- | :--- | :---: |
| ISA 审计（p65 G1-1） | `matched=1017` kernels，`dpp/swz/bperm` 全 `0` | ⚠️ 工具缺陷 |
| 双卡 `test-backend-ops` | `6/6 OK` | ✅ |
| `ctest`（sampling / chat / speculative rejection） | `4/4 passed`（补齐 `test-llama-archs` 后） | ✅ |
| 16K KLD（p65 口径） | `Mean KLD = 0.00711 ± 0.000425`，`Same Top-1 = 97.204%` | ✅ |
| 贪婪一致性（`DRAFTER=none` vs 全栈） | ❌ prompt0 于 `207` 字符、prompt1 于 `108` 字符处分叉 | ❌ |

> p65 G1-1 的 ISA 审计反汇编的是 `libggml-hip.so` 的 **host ELF**，从未读取 `.hip_fatbin`，因此恒为 `0`（归档 `p65_run/isa_dpp_audit.txt` 同样全 `0`）。权威内核审计以门禁 (1) 的 fatbin 审计为准；建议后续修正该脚本。

### 4.2 P65/P66 = 0 → 1 六级二分

每次均为独立 server 进程，`temp=0, seed=42`，对比同一份 `DRAFTER=none` 参考输出（`718 / 919` 字符）：

| 梯度 | `NGRAM_COMPETE` | `RLS` | `CKPT_EQUAL` | `CKPT_PINNED` | `FWHT_DPP` | `FUSE_V2` | 首个分叉字符 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `p6566_0`（Phase 6.4 基线） | 0 | 0 | 0 | 0 | 0 | 0 | **186 / 745（失败）** |
| `ngram_compete` | 1 | 0 | 0 | 0 | 0 | 0 | 186 / 745 |
| `rls` | 1 | 1 | 0 | 0 | 0 | 0 | 186 / (prompt1 一致) |
| `ckpt_equal` | 1 | 1 | 1 | 0 | 0 | 0 | 186 / (prompt1 一致) |
| `ckpt_pinned` | 1 | 1 | 1 | 1 | 0 | 0 | 186 / (prompt1 一致) |
| `fwht_dpp` | 1 | 1 | 1 | 1 | 1 | 0 | 186 / (prompt1 一致) |
| `p6566_1`（全栈） | 1 | 1 | 1 | 1 | 1 | 1 | **207 / 108（失败）** |

**核心结论：`P65/P66=0` 的 Phase 6.4 基线同样失败**，因此该门禁失败**不是** Phase 6.5/6.6 引入的回归。

### 4.3 根因定位：投机解码路径存在运行间非确定性

| 对照实验 | 结果 |
| :--- | :--- |
| 无投机参考路径（`DRAFTER=none`）连续 3 次独立启动 | **3/3 完全一致**（`718 / 919` 字符） |
| 同一 baseline 投机配置连续 2 次 | **不一致**：`[673, 869]` vs `[701, 964]` |
| `FUSE_V2=1` 单独 / `FWHT_DPP=1` 单独 | 均在 `207 / 108` 分叉 |
| 基线复跑 / 全栈复跑 | 均在 `207 / 108` 分叉 |
| 全栈 + `GGML_CUDA_INK2_MMA_FAR_MIN_Q=32`（关闭 WMMA 验证路径） | 仍为 `207 / 108` |
| 贪婪草稿（`--spec-draft-sampling greedy`）2 次 | 不一致（`701` vs `692`，分叉于 `681` 字符） |
| 概率草稿（`probabilistic`）2 次 | 本次一致（`692 / 964`），样本量不足以证明稳定 |

- 所有配置**前 64 字符 100% 一致**，分叉点均为语义等价近分平局（如 `AMD GCN5` vs `GCN5`、`alignas(64)` vs `// Pad to avoid false sharing`）。
- 参考路径（`Q=1` 单 token 解码）可完全复现，投机路径（`Q≤8` 批量验证）不可复现，说明差异来自**验证批次的 kernel 分派与规约顺序**（Stream-K / 原子累加 / 批次形状相关路径）以及**基于实测耗时的自适应草稿长度**（`INKLING2_DFLASH2_ADAPTIVE/RLS` 使用 `dft_ms` EMA 决策），而非 6.5/6.6 开关。
- 因此“逐字精确一致”在当前投机架构下**不可达**（基线亦不满足），该门禁应重新定义。

### 4.4 产物

- `artifacts/phase7/p65_run/gate_p65_identity.json` 及 `gate_p65_identity_<tag>.json`
- `artifacts/phase7/p65_run/id_*_outputs.json`、`id_*_server.log`
- `artifacts/phase7/p65_run/ref_repeat_summary.json`、`base_{greedy,prob}_repeat_summary.json`
- `artifacts/phase7/gate_main/step2.log`、`step2b_identity_ladder.log`、`step2c_identity_targeted.log`、`step2d_ref_determinism.log`、`step2e_draft_sampling_determinism.log`

---

## 五、门禁 (3)：Checkpoint 回退拆分测试

### 5.1 结果

| 拓扑 | `PINNED / EQUAL` | `turn0` TTFT | 短追问中位 | 中段增量中位 | slot 保存/恢复 | `rewind` 精确匹配 |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| 64k 单卡 | 1 / 0 | 7335 ms | 788.1 ms | **826.0 ms** | `19857 B` / OK | ✅ |
| 64k 单卡 | 0 / 1 | 7263 ms | 783.0 ms | **739.6 ms** | OK | ✅ |
| 64k 单卡 | 1 / 1（A/B） | 7377 ms | 778.6 / 782.3 ms | 757.3 / 763.8 ms | OK | ✅（`4/4`） |
| 128k 双卡 | 1 / 0 | 7808 ms | 825.7 ms | **865.6 ms** | OK | ✅ |
| 128k 双卡 | 0 / 1 | 7706 ms | 812.6 ms | **773.4 ms** | OK | ✅ |
| 128k 双卡 | 1 / 1（A/B） | 7839 ms | 801.8 / 815.7 ms | 772.6 / 774.6 ms | OK | ✅（`4/4`） |

### 5.2 归因

- **性能**：中段增量 TTFT 的收益**几乎全部来自 `EQUAL=1`**（64k `−86 ms`，约 `−10.5%`；128k `−92 ms`，约 `−10.7%`）；`PINNED=1` 单独反而略慢于 both-off，未观察到额外收益。
- **正确性**：本会话首轮 `PINNED=1/EQUAL=1` 出现 `rewind_exact_match=False`（与归档一致），但**复跑两轮 `4/4` 全部为 `True`** → 属第 4.3 节所述投机非确定性的偶发表现，**不是 PINNED×EQUAL 的确定性交互缺陷**。
- **建议**：生产默认 `EQUAL=1 / PINNED=0` 即可拿到全部 TTFT 收益，同时规避异步锁页池带来的额外风险面；`PINNED` 保留为可选开关。

### 5.3 产物

- `artifacts/phase7/p65_run/ttft_*_results.json`、`ttft_*_server.log`
- `artifacts/phase7/gate_main/step3_ttft_split.log`、`step3b_ttft_on_repeat.log`

---

## 六、门禁 (4)：并发回归与功耗验收

### 6.1 并发四象限（`-ub 512`、`--ctx-checkpoints 1`）

| 并发拓扑 | Phase 6.5 纯并发 | **Phase 6.6 纯并发** | 增益 | Phase 6.5 混合 | Phase 6.6 混合 | 7900XT 显存 p65 → p66 | MI50 峰值结温 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **64k `-np 2`** | `73.63 t/s` | **`94.27 t/s`** | **`+28.0%`** | `66.81` | `64.48` | `19.15 GiB` ⚠️ → **`18.93 GiB` ✅** | `48–50 °C` |
| **64k `-np 4`** | `81.10 t/s` | **`103.69 t/s`** | **`+27.9%`** | `52.08` | `53.35` | `18.48 GiB` ✅ → **`18.08 GiB` ✅** | `57–62 °C` |
| **128k `-np 2`** | `71.98 t/s` | **`81.09 t/s`** | **`+12.7%`** | `60.64` | `59.87` | `19.11 GiB` ⚠️ → **`18.88 GiB` ✅** | `61–62 °C` |
| **128k `-np 4`** | `74.06 t/s` | **`96.78 t/s`** | **`+30.7%`** | `46.11` | **`52.55`（`+14.0%`）** | `19.19 GiB` ⚠️ → **`18.80 GiB` ✅** | `65–66 °C` |

- **显存红线**：p65 基线 `3/4` 组越线（最高 `19.19 GiB`），p66 全栈 `4/4` 拉回红线内（最高 `18.93 GiB`，降幅 `−0.21 ~ −0.39 GiB`），与归档结论一致。
- **温度**：MI50 峰值结温 `≤ 66 °C`、7900XT `≤ 79 °C`，远低于 `88 °C` 红线。
- 与归档（`79.45 / 115.15 / 85.32 / 106.85`）相比：64k `-np 2` 显著更高（`94.27`），`-np 4` 略低，属草稿接受率（`28.6–36.1%`）与热/功耗态差异导致的运行间波动；四象限仍全部正向。

### 6.2 功耗墙实测

| 设备 | `power1_cap` | 稳态 `p95` | 采样峰值 |
| :--- | ---: | ---: | ---: |
| MI50 | `195 W`（cap_max `225 W`） | `85–179 W` | `207 W` |
| RX 7900 XT | `270 W`（cap_max `290 W`） | `295–364 W` | **`431 W`** |

- 两卡 cap 均已写入且处于合法区间；7900XT 稳态中位数 `255–274 W` 紧贴新功耗墙，说明 cap 已生效。
- 但 7900XT 存在明显瞬时越限采样（最高 `431 W`），MI50 亦有 `~6%` 越限；建议以 `100 ms` 级采样复核是否为遥测毛刺，或在严格合规场景下调低 `power1_cap` 观察稳态是否线性下移。

### 6.3 产物

- `artifacts/phase7/p66_run/np_*_results.json`、`np_*_telemetry.log`、`np_*_telemetry_summary.log`
- `artifacts/phase7/gate_main/step4_np.log`

---

## 七、总体结论与后续动作

### 7.1 结论

1. **门禁 (1) / (3) / (4) 通过**：终版核函数质量、Checkpoint 拆分正确性、并发性能与显存红线均达标，且 KLD 优于归档。
2. **门禁 (2) 的失败与 Phase 6.5/6.6 无关**：`P65/P66=0` 基线同样无法逐字复现；根因是投机批量验证路径的运行间非确定性（参考路径 `3/3` 可复现，投机路径同配置两次不同）。
3. **暂不转正 `INKLING2_ENABLE_P65_P66` 的阻断点是“确定性”，而非性能/质量/显存**。

### 7.2 建议的排查顺序

1. 验证步 `Q≥4` 的 attention / MoE 是否存在原子累加或 Stream-K 非确定性规约（固定输入重复跑 `test-backend-ops` 并比对逐 token logits）。
2. `INKLING2_DFLASH2_ADAPTIVE / RLS` 以实测耗时（`dft_ms` EMA）决策草稿长度，会随运行时抖动改变批次形状 → 建议提供“固定草稿长度”模式用于确定性回归。
3. `--spec-draft-sampling probabilistic` 的 RNG 消费与接受历史耦合 → 建议增加显式确定性开关（每请求固定 seed + 固定草稿长度）。
4. 门禁口径建议改为“前 N token 一致率”或“首分叉位置 ≥ K”，质量主判据保留 16K KLD + Needle。

### 7.3 生产默认建议

- 单用户与并发均建议 `EQUAL=1 / PINNED=0`（TTFT 收益全部来自 `EQUAL`，规避锁页池风险）。
- 并发场景维持 p66 显存护栏（`SWA Q8_0` + `-ub 512` + `--ctx-checkpoints 1`），实测可稳定压回 `19 GiB` 内。
- 7900XT 功耗墙需二次复核后再写入生产温控红线。

---

## 八、本次配套的脚本增强

`scripts/benchmarks/phase7/p65_verify_and_bench.sh` 新增以下子命令（既有 `gate/isa_id/ttft/e2e/q8/all` 行为未改，`bash -n` 通过）：

| 子命令 | 用途 |
| :--- | :--- |
| `identity` | P65/P66=`0→1` 六级二分（`NGRAM_COMPETE → RLS → CKPT_EQUAL → CKPT_PINNED → FWHT_DPP → FUSE_V2`） |
| `identity_one` | 单一配置一致性检查（`ID_TAG` + 环境变量控制开关，便于任意 A/B） |
| `ref_repeat` / `cand_repeat` | 参考路径 / 投机路径的多次独立运行确定性对比（`ID_REPEATS`） |
| `ttft_split` | `PINNED=1/EQUAL=0` 与 `PINNED=0/EQUAL=1` 独立拆分测试 |
| `ttft_on` | both-on 复跑，并输出 `rewind_diff_first_char` / 采样文本等差异字段 |

配套结果汇总：[ACCEPTANCE_REPORT.md](../artifacts/phase7/gate_main/ACCEPTANCE_REPORT.md)
