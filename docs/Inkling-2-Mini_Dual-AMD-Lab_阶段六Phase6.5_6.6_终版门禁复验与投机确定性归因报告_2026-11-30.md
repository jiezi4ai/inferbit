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
| (2) 贪心一致性 | ⚠️ **FAIL（非 P65/P66 回归）** | 预热后基线仍失败（跨路径 `Q=1` vs `Q≥2` 近分平局）；同配置重复性在预热后成立，未预热时的漂移为“首次推理效应”（见 4.5） |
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
| NMSE（`n_tokens=1..16`） | `moe_situ` `4.32e-14` / `6.08e-15`、`mix` `1.13e-13`、`q8group` 与 `relbias` `0`；`gate` 最大 **`3.91e-05`**（批次相关，专项复核见 3.2） | ✅（附条件） |
| 16K KLD（F16 SWA） | `Mean KLD = 0.005522 ± 0.000216`，`Same Top-1 = 97.473%`，`PPL = 2.721075`（金标 `2.716684`） | ✅ |
| 16K KLD（`SWA Q8_0` + `FUSE_V2`） | `Mean KLD = 0.005902 ± 0.000264`，`Same Top-1 = 97.802%`，`PPL = 2.717767`（`max KLD = 1.14757`） | ✅ |

> **口径提示（二次复验修正）**：p66 金标自 `1104133` 起已从预置的 `-b 2048` 金标改为**对称 `-b 8 -ub 8`** 现场生成，因此 `0.005522 / 0.005902` 与归档 `0.006528 / 0.007006` **不是同一口径**，不能据此宣称“KLD 变优”；归档值对应旧金标。同一二进制在 p65 口径（金标 `-b 2048 -ub 512`、候选 `-b 8 -ub 8`，非对称）下为 `0.00711`，三者需并列阅读。建议后续把 p65/p66 统一到同一套对称金标后再做跨版本比较。  
> 注：gate JSON 中 `ctk/ctv` 只是 CLI 默认标签（脚本未传 `-ctk`，恒为 `f16`），不代表实际 KV 类型；`SWA Q8_0` 生效的证据是同一金标下的指标变化（`0.005522 → 0.005902`，`max KLD 0.65 → 1.15`）。


### 3.2 `gate` NMSE 专项复核（二次复验）

初版把 `gate` 的 `3.91e-05` 直接判为“FP32/FP16 舍入量级”，未与归档 `1.17e-12` 对齐口径。二次复验按“同一二进制、逐项控制”重测：

| 实验 | 配置 | `gate` 最大 NMSE | pattern 数 |
| :--- | :--- | ---: | ---: |
| 今天门禁 | `FUSE_V2=1`、`DPP=1`、`-p16 -n4 -b16 -ub16` | `3.91e-05` | 672 |
| 关融合 | `FUSE_V2=0`、`DPP=0`，其余同上 | `3.66e-05` | 672 |
| 关 MT gate 核 | `GGML_CUDA_INK2_GATE_MT=0`，其余同上 | `3.91e-05` | 672 |
| 更大批次 | `-p8 -n8 -b8 -ub8` | `6.55e-05` | 1056 |
| **强制单 token 评估** | `-p16 -n4 -b1 -ub1` | **`1.09e-12`** | 3552 |
| 门禁单 token | `-p1 -n1 -b1 -ub1` | `3.05e-13` | 384 |
| 归档（`1422551` 构建） | `verify_nmse_nograph.log` | `1.17e-12` | 1632 |

结论：
1. **与 `FUSE_V2` 无关**，也**与 `GATE_MT` 多 token 快速核无关**（关掉后数值不变）。
2. 差异只在**一次评估处理多 token（T>1）**时出现；强制 `T=1` 即回到 `~1e-12`。这说明全栈在 `T>1` 时 fused 路径与通用算子路径的规约/分派不同。
3. 归档 `1.17e-12` 是单 token 形态（pattern 数与今天 `-b1 -ub1` 的 3552 同量级），因此“7 个数量级退化”属**跨口径比较**，不是同一测度下的回退。
4. 仍需注意：该 NMSE 是**相对量**（分母为 pattern 输出范数），对近零输出敏感；建议后续同时输出绝对误差（max abs / RMS）再决定是否需要在 gate 路径保留 FP32 归约。

### 3.3 产物

- `artifacts/phase7/p66_run/isa_p66_audit.txt`
- `artifacts/phase7/p66_run/verify_p66_nmse.log`、`trace_fv2_0.log`、`trace_fv2_1.log`（已由本次终版二进制覆盖）
- `artifacts/phase7/p66_run/gate_p66_kld_f16swa.json`、`gate_p66_kld_q8swa.json`
- `artifacts/phase7/gate_main/step1.log`

---

## 四、门禁 (2)：贪心一致性门禁与 P65/P66 二分

### 4.1 基础门禁结果

| 检查项 | 实测 | 判定 |
| :--- | :--- | :---: |
| ISA 审计（p65 G1-1，二次修正后） | `mmvq.cu.o` gfx1100: `dpp=5420/swz=1355/bperm=0`；gfx906: `dpp=15259/swz=0/bperm=1142`；`mmvf.cu.o` gfx1100: `dpp=12300/swz=3075/bperm=0` | ✅ |
| 双卡 `test-backend-ops` | `6/6 OK` | ✅ |
| `ctest`（sampling / chat / speculative rejection） | `4/4 passed`（补齐 `test-llama-archs` 后） | ✅ |
| 16K KLD（p65 口径） | `Mean KLD = 0.00711 ± 0.000425`，`Same Top-1 = 97.204%` | ✅ |
| 贪婪一致性（`DRAFTER=none` vs 全栈） | ❌ prompt0 于 `207` 字符、prompt1 于 `108` 字符处分叉 | ❌ |

> **工具缺陷已修复**：初版 p65 G1-1 反汇编的是 `libggml-hip.so` 的 **host ELF**，从未读取 `.hip_fatbin`，因此恒为 `0`（归档 `p65_run/isa_dpp_audit.txt` 亦全 `0`）。已改为按 `gfx906`/`gfx1100` 分别解包 fatbin 再反汇编，结果如上表：两种架构均使用 DPP，`gfx1100` 无 `ds_bpermute`，`gfx906` 保留 `1142/1400` 次回退，符合 wave64 预期。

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

### 4.3 根因定位（第一次结论已于二次复验修正，见第 4.5 节）

初版把“同配置两次运行输出不同”归因为 `ADAPTIVE/RLS` 的墙钟计时与核函数 `atomicAdd`。二次复验后**两项推测均被源码与实验排除**，正式结论以第 4.5 节为准。

### 4.4 产物

- `artifacts/phase7/p65_run/gate_p65_identity.json` 及 `gate_p65_identity_<tag>.json`
- `artifacts/phase7/p65_run/id_*_outputs.json`、`id_*_server.log`
- `artifacts/phase7/p65_run/ref_repeat_summary.json`、`base_{greedy,prob}_repeat_summary.json`
- `artifacts/phase7/gate_main/step2.log`、`step2b_identity_ladder.log`、`step2c_identity_targeted.log`、`step2d_ref_determinism.log`、`step2e_draft_sampling_determinism.log`
- 二次复验：`artifacts/phase7/gate_main/exp_*.log`、`probe_*.json`、`nmse_*.log`

### 4.5 二次复验：根因修正

#### 4.5.1 排除 `dft_ms` 计时与 `atomicAdd`

| 结论 | 证据 |
| :--- | :--- |
| `dft_ms` 墙钟计时**仅在 `RLS=1` 时启用** | `common/speculative.cpp` 中 `t_draft_entry = adapt_rls_enabled ? ggml_time_us() : 0`、`dft_ms = adapt_rls_enabled ? ... : 0.0`、`if (adapt_rls_enabled)` 才更新 2D RLS；`p6566_0` 为 `RLS=0` |
| 定制核函数**不含 `atomicAdd`** | `fattn-rdna3-gqa3.cu`、`inkling2-fused.cu`、`mmvq.cu`、`fwht.cu` 的 `atomicAdd` 计数均为 `0`（仅 `allreduce/count-equal/mmid/top-k` 使用） |
| 关闭 WMMA 验证路径仍分叉 | 正确设置默认值后，`GGML_CUDA_INK2_MMA_FAR_MIN_Q=32` 的基线仍在 `186 / 745` 分叉 |

#### 4.5.2 混淆项披露：这些开关未设置时**默认为开启**

二次核查源码后确认：`GGML_CUDA_INK2_FUSE_V2`、`GGML_CUDA_INK2_FWHT_DPP`、`INKLING2_DFLASH2_ADAPTIVE`、`INKLING2_DFLASH2_RLS`、`INKLING2_NGRAM_COMPETE`、`INKLING2_SERVER_CKPT_PINNED/EQUAL` 的默认值均为 **ON**（`!(e && e[0]=='0')`）。

因此第一次“单开关对照”（`identity_one` 仅设置 `ID_TAG` 与一个开关）实际上跑的都是**近似全栈配置**，其“均在 207/108 分叉”的结论不能用于归因；仅第 4.2 节的六级二分（每级显式写出全部开关）有效。

#### 4.5.3 受控复验：真正的重复性问题是“首次推理效应”

| 实验（全部显式设置开关，`temp=0 seed=42`） | 结果 |
| :--- | :--- |
| `dflash2` only + `ADAPTIVE=0` + `RLS=0` + `greedy` + `DISABLE_GRAPHS=1` ×2 | 一致 |
| 同上但开启 HIP Graph ×2 | 一致 |
| 同上但 `ADAPTIVE=1` ×2 | 一致 |
| `ngram-mod` only（greedy）×3 | **3/3 一致** |
| 组合投机（greedy，6.4 基线）×3 | **3/3 一致** |
| 组合投机（probabilistic，6.4 基线）×3 | **3/3 一致** |
| 组合投机（全部默认开启，greedy）×4 | 不一致（可复现的“首个请求”差异） |
| **同一进程内同一请求 ×3（`cache_prompt=false`）** | **`[704, 692, 692]`**：第 1 次不同，第 2/3 次相同 |
| 两个独立进程各跑 3 次（无预热） | 进程 1 为 `[704,692,692]`，进程 2 为 `[692,692,692]` → 跨进程不同 |
| **先发一次预热请求，再测 3 次（两个独立进程）** | **两进程均为 `[692,692,692]`，逐字完全一致** |

结论：
1. 之前观察到的“运行间漂移”是**每个进程的首次推理**（`first-inference-in-process`）产生的差异，而非 RNG、计时或原子累加；预热后进程内、跨进程均可逐字复现。
2. 该效应只出现在投机路径：无投机参考路径冷/热均稳定（`718/919`）。
3. 可能机制是首次推理触发惰性分配/缓冲区复用，导致与地址对齐相关的 kernel 分派（如 `mt_ok` 的 16 字节判定）或批次组成不同；**尚未最终定位到具体分配点**，列为待办。
4. 门禁含义：任何确定性门禁都必须先预热（脚本已支持 `ID_WARMUP=1`），且对照双方使用相同请求序号。

#### 4.5.4 跨路径分歧仍然存在（且与 P65/P66 无关）

预热后（参考与候选都预热）复测：

| 配置 | 首个分叉字符 | 结果 |
| :--- | :--- | :--- |
| 全栈 `P65/P66=1` | `207 / 108` | 失败 |
| 6.4 基线 `P65/P66=0` | `186 / 745` | 失败 |
| 基线 + `MMA_FAR_MIN_Q=32` | `186 / 745` | 失败 |
| 基线 + `--spec-draft-n-max 1`（最小投机） | `186 / (prompt1 一致)` | 失败 |

即使只投机 1 个 token（验证批次 `Q=2`），首个分叉仍固定在 `186`（`AMD GCN5` vs `GCN5`）。这与“`Q=1` 解码核与 `Q≥2` 验证核数值路径不同”一致（GQA3 Split-K 选择、far-mode 分派、MoE 批次阈值等），且基线同样复现，故**不是 6.5/6.6 回归**。

#### 4.5.5 修正后的判断

- 逐字一致性门禁失败 = **跨路径（`Q=1` vs `Q≥2`）近分平局**，不是“同配置不可复现”。
- 同配置可复现的前提是**先预热**；这同时解释了归档 `gate_p65_identity` 与 `ttft_*_on` 的不稳定表现。
- 仍需修复的是“首次推理与后续推理数值不同”，它比跨路径分歧更值得排查（可能是未初始化/对齐相关分派），但不影响“6.5/6.6 是否回归”的结论。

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
- **正确性（二次修正）**：初版把 both-on 首轮 `rewind_exact_match=False` 归因为“第 4.3 节投机非确定性的偶发表现”，但该节已确认所有跨路径分叉都发生在第 `108–745` 字符，**无法解释前缀级差异**，该归因不成立，予以撤回。
- **专项复验**：独立编写 `probe_rewind.py`，在 `PINNED=1/EQUAL=1` 下对同一 48k 提示连续执行 3 次“save → restore → 重发”。结果 **`3/3` 逐字一致**，且 `prompt_n=4 / cache_n=17520`，说明 restore 确实复用了 checkpoint、只增量计算 4 个 token，**未观察到前缀丢失或第 0 字符差异**。
- **结论**：目前**没有证据**支持“PINNED×EQUAL 存在冷启动前缀竞态”；归档中的 `False` 更可能与首次推理效应（第 4.5.3 节）或当时的其他开关组合有关，需用新版脚本（已记录 `rewind_diff_first_char` 与两段采样文本）重跑归档场景才能定论。在拿到前缀级差异证据前，不应再把它写成“确定性缺陷”。
- **建议**：生产默认 `EQUAL=1 / PINNED=0` 仍成立——理由是 `PINNED` 无 TTFT 收益且额外引入异步锁页池风险面，而非因为它已证伪。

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
- 与归档（`79.45 / 115.15 / 85.32 / 106.85`）相比：64k `-np 2` 显著更高（`94.27`），`-np 4` 则取决于当次草稿接受率。二次复验在同一 `270 W` 墙、同一配置下复跑 `64k -np 4` 两轮，得到 `114.37 / 114.33 t/s`（`accept=30.9%`），与归档 `115.15`（`accept=31.1%`）一致；而首轮 `103.69` 对应 `accept=28.6%`。`t/s ÷ accept` 在三组中为 `3.63 / 3.70 / 3.70`，说明该 ±10% 波动由**草稿接受率**驱动，**不能归因于功耗墙限频**。四象限仍全部正向。

### 6.2 功耗墙实测

| 设备 | `power1_cap` | 稳态 `p95` | 采样峰值 |
| :--- | ---: | ---: | ---: |
| MI50 | `195 W`（cap_max `225 W`） | `85–179 W` | `207 W` |
| RX 7900 XT | `270 W`（cap_max `290 W`） | `295–364 W` | **`431 W`** |

- 两卡 cap 均已写入且处于合法区间（`power1_cap` 为 root 所有，普通用户只读；本次无法做 270 W vs 290 W 的 A/B，需管理员权限）。
- **采样口径（二次修正）**：上述 `p95 / 峰值` 来自 **1 Hz** 遥测，且 7900 XT 暴露的是 `power1_average`（滚动平均），MI50 暴露的是 `power1_input`（瞬时）。用 5 Hz 独立采样复测 `64k -np 4` 两轮（`sample_power.sh`）：

| 轮次 | `p50` | `p95` | 峰值 | `>270 W` 样本占比 | `sclk` p50 / p95 / max |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `np4_rep1` | `224 W` | `264 W` | `332 W` | `4%` | `2666 / 2984 / 3002 MHz` |
| `np4_rep2` | `220 W` | `277 W` | `311 W` | `7%` | `2696 / 2972 / 2999 MHz` |

- 结论修正：**1 Hz 下 `p95 = 295–364 W` 主要是低采样率/滚动平均混叠造成的伪影**；5 Hz 下 `p95 ≈ 264–277 W` 基本贴住 `270 W` 墙，只有 `4–7%` 的样本越限，且峰值 `311–332 W` 属短时尖峰（`sclk` 未出现明显掉频）。因此“p95 持续高于功耗墙 25–94 W”的说法不成立，但“存在真实短时越限尖峰”成立。
- 建议：严格合规评估用 ≥5 Hz 采样并同时记录 `sclk`；1 Hz 的 `power1_average` 只能用于趋势判断。

### 6.3 产物

- `artifacts/phase7/p66_run/np_*_results.json`、`np_*_telemetry.log`、`np_*_telemetry_summary.log`
- `artifacts/phase7/gate_main/step4_np.log`

---

## 七、总体结论与后续动作

### 7.1 结论

1. **门禁 (1) / (3) / (4) 通过**：终版核函数、Checkpoint 拆分、并发性能与显存红线均达标。
2. **门禁 (2) 的失败与 Phase 6.5/6.6 无关**：`P65/P66=0` 基线在预热后同样在 `186 / 745` 分叉；只投机 1 token（`Q=2`）也复现。根因是 **`Q=1` 解码核与 `Q≥2` 验证核的数值路径差异在近分平局处被放大**。
3. **“同配置不可复现”已被推翻**：真正的重复性问题是**每个进程的首次推理**与后续推理数值不同（进程内 `[704,692,692]`）。预热后进程内与跨进程均逐字一致（`692`）。
4. **转正阻断点修正**：不是“投机路径随机”，而是 ① 首次推理与稳态推理不一致（需修，可能是分配/对齐相关分派）；② 跨路径逐字一致本身不可达（需改门禁口径）。P65/P66 开关没有引入可测回归。

### 7.2 建议的排查顺序（按二次复验更新）

1. **首次推理效应（最高优先）**：对比进程首请求与第 2 请求的 kernel 分派与缓冲区地址（`mt_ok` 的 16 字节对齐、`MMA_FAR_MIN_Q` 命中、pool 复用），定位首个请求为何走向不同数值路径；可先以“启动后强制预热一次”作为生产/门禁的临时规避。
2. **跨路径容差**：在首个分叉 token 处记录 `|logit_top1 − logit_top2|`，确认是否属于良性平票；同时比较 `Q=1` 与 `Q=2` 的 GQA3 Split-K / far-mode / MoE 分派差异。
3. **已排除项（不要重复投入）**：`dft_ms` RLS 计时（仅 `RLS=1` 生效）、`atomicAdd`（定制核函数为 0）、HIP Graph（开关不影响）、`FUSE_V2`、`GATE_MT`。
4. **门禁设计（两层）**：
   - **严格确定性层**：固定 `ADAPTIVE/RLS` 与草稿长度、`greedy`、**预热后**同配置连跑 2 次，要求 100% 逐字一致；
   - **跨路径容差层**：参考路径 vs 投机路径，在首分叉 token 校验 logit margin（例如 `< 5e-3` 判良性），否则 FAIL；
   - 不能只用“前 N token 一致率”，否则会漏掉 `SWA` 滑窗边界/长文本回绕类前缀无关缺陷。

### 7.3 生产默认建议

- 单用户与并发均建议 `EQUAL=1 / PINNED=0`（TTFT 收益全部来自 `EQUAL`，规避锁页池风险）。
- 并发场景维持 p66 显存护栏（`SWA Q8_0` + `-ub 512` + `--ctx-checkpoints 1`），实测可稳定压回 `19 GiB` 内。
- 7900XT 功耗墙：5 Hz 复测 `p95 ≈ 264–277 W` 基本贴墙、峰值 `311–332 W`；建议以 ≥5 Hz 采样作为温控依据，1 Hz `power1_average` 仅看趋势。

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
| `ID_WARMUP=1` | 在一致性对比前先发一次预热请求，排除“首次推理效应” |
| `ID_SPEC_TYPE` / `ID_DRAFT_SAMPLING` / `ID_DRAFT_NMAX` | 指定投机模块组合、草稿采样方式与草稿长度，便于单项二分 |
| `p66_verify_and_bench.sh np_one` | 单点并发复跑（`NP_TAG/NP_N/NP_CTX/NP_UB/NP_FAST/NP_P66`），用于功耗/显存 A/B |
| `p65` G1-1 ISA 审计 | 改为解析 `.hip_fatbin`（按 `gfx906`/`gfx1100` 分别反汇编），不再输出假 0 |
| `p66` 遥测 | 启动时打印实际采样的 sysfs 节点（MI50 `power1_input` / 7900XT `power1_average`） |

配套结果汇总：[ACCEPTANCE_REPORT.md](../artifacts/phase7/gate_main/ACCEPTANCE_REPORT.md)

---

## 九、外部评审意见逐条核实（二审）

复审针对 v1 报告提出 6 项质疑。本节记录逐条核实结论、支撑实验与处置；所有实验均在 `e88d4ba` 终版二进制上完成，原始日志见 `artifacts/phase7/gate_main/exp_*.log`、`nmse_*.log`、`probe_*.json`、`pw_np4_rep*.csv`。

### 9.1 结论总览

| 评审点 | 结论 | 关键证据 |
| :--- | :---: | :--- |
| ① 基线漂移不是 `dft_ms`/`atomicAdd`，应查 DFlash2 状态 / rocBLAS Split-K / HIP Graph | **排除项成立**，替代假设未获支持 | 计时仅 `RLS=1` 生效、定制核 `atomicAdd=0`；但 `dflash2-only`、`ngram-only`、组合投机在受控配置下均 2/2 或 3/3 一致；真因是**首次推理效应**（4.5.3） |
| ② `gate` NMSE 从 `1.17e-12` 涨到 `3.91e-05` 不能按舍入放过 | **问题成立，量级判断需修正** | 与 `FUSE_V2`、`GATE_MT` 无关；`T=1` 为 `1.09e-12`、`T>1` 为 `3.91e-05`；归档值本身是 `T=1` 口径（3.2） |
| ③ `rewind=False` 是第 0 字符吞前缀，不能归因近分平局 | **未复现** | 专项 save/restore 探针 `3/3` 逐字一致，`prompt_n=4 / cache_n=17520`，无前缀差异（5.2） |
| ④ KLD 对比跨口径美化 | **成立** | `1104133` 已将 p66 金标改为对称 `-b 8`；p65 仍为非对称金标，三者不可横比（3.1） |
| ⑤ `p95=295–364 W` 是真实功耗，并解释 `-np 4` 掉速 | **一半成立** | 短时峰值真实（`311–332 W`）；`p95` 为 1 Hz 采样混叠，5 Hz 下 `264–277 W`；`np4` 波动由草稿接受率驱动，非限频（6.1/6.2） |
| ⑥ 门禁改为“严格确定性 + 跨路径容差”两层 | **采纳** | 已写入 7.2，并落实 `ID_WARMUP` 与 logit-margin 建议 |

### 9.2 评审点 ①：重复性漂移的真因

**排除项（与评审一致）**

- `common/speculative.cpp`：`t_draft_entry`、`dft_ms`、2D RLS 更新全部位于 `if (adapt_rls_enabled)` 分支；`p6566_0` 的 `RLS=0` 不会读取墙钟。
- `fattn-rdna3-gqa3.cu`、`inkling2-fused.cu`、`mmvq.cu`、`fwht.cu`：`atomicAdd` 计数均为 `0`（仅 `allreduce/count-equal/mmid/top-k` 使用）。

**受控确定性矩阵（全部显式设置开关，`temp=0 seed=42`）**

| 配置 | 重复次数 | 结果 | 日志 |
| :--- | :-: | :---: | :--- |
| `dflash2` only + `ADAPTIVE=0` + `RLS=0` + `greedy` + `DISABLE_GRAPHS=1` | 2 | 一致 | `exp_determinism_nmse.log` |
| 同上 + HIP Graph 开启 | 2 | 一致 | 同上 |
| 同上 + `ADAPTIVE=1` | 2 | 一致 | 同上 |
| `ngram-mod` only + `greedy` | 3 | 一致 | `exp_mt_determinism2.log` |
| 组合投机 + `greedy`（6.4 基线） | 3 | 一致 | 同上 |
| 组合投机 + `probabilistic`（6.4 基线） | 3 | 一致 | 同上 |
| 组合投机（全部默认开启）+ `greedy` | 4 | **不一致（首次请求差异）** | `exp_probes.log` |

**首次推理探针（决定性）**

| 场景 | 输出长度序列 | 判定 |
| :--- | :--- | :--- |
| 进程 1，同一请求 ×3（`cache_prompt=false`） | `[704, 692, 692]` | 第 1 次与后续不同 |
| 进程 2，同一请求 ×3 | `[692, 692, 692]` | 与进程 1 的第 1 次不同 |
| 先预热一次，再测 ×3（进程 1 / 进程 2） | `[692,692,692]` / `[692,692,692]` | **跨进程逐字一致** |

结论：v1 的“运行间非确定性”应更正为 **`first-inference-in-process` 效应**；评审提出的 DFlash2 未初始化、rocBLAS Split-K、HIP Graph 三个候选**均未被实验支持**（三者开关组合都稳定），但“不是计时/原子”这一判断成立。可能机制为首次推理触发惰性分配，导致地址对齐相关的 kernel 分派或批次组成不同；**具体分配点尚未定位**，列为第一优先待办。

### 9.3 评审点 ②：`gate` NMSE 专项

见 3.2 节完整表格。补充两点：

1. **与融合开关无关**：`FUSE_V2=0`（`3.66e-05`）、`GATE_MT=0`（`3.91e-05`）与默认（`3.91e-05`）基本一致，排除“Phase 6.6 融合导致 FP16 截断”的假设。
2. **只在 `T>1` 出现**：强制 `-b1 -ub1` 后回到 `1.09e-12`（3552 patterns），与归档 `1.17e-12`（1632 patterns）同量级；因此“3300 万倍退化”是**跨口径比较**得出的伪结论，但 `T>1` 下 fused 与通用路径的差异仍需绝对误差佐证。

### 9.4 评审点 ③：`rewind` 前缀级差异

- v1 的分叉位置数据（`108–745` 字符）确实无法解释“第 0 字符吞前缀”，该归因不成立，已撤回。
- 但“存在冷启动前缀竞态”同样未获证据：专项探针在 `PINNED=1/EQUAL=1` 下执行 3 次 save→restore→重发，全部逐字一致，且 `cache_n=17520` 证明 restore 命中 checkpoint。
- 归档失败样本缺少响应文本，无法事后判定；`p65_verify_and_bench.sh` 已新增 `rewind_diff_first_char`、`rewind_q0_sample`、`rewind_recheck_sample`，重跑归档场景即可定论。

### 9.5 评审点 ④：KLD 口径

`git show 1104133` 确认：p66 金标由预置 `p66_probe/kld16k_gold.logits` 改为**现场对称 `-b 8 -ub 8`** 生成；p65 仍为“`-b 2048 -ub 512` 金标 + `-b 8` 候选”的非对称口径。因此：

| 口径 | F16 SWA | SWA Q8_0 |
| :--- | ---: | ---: |
| p66 对称金标（本次） | `0.005522` | `0.005902` |
| p65 非对称金标（本次） | `0.00711` | — |
| 归档（旧金标） | `0.006528` | `0.007006` |

三者需并列阅读，不得据此宣称“KLD 变优”。已建议统一到对称金标后再做跨版本回归。

### 9.6 评审点 ⑤：功耗与 `-np 4`

5 Hz 采样（`sample_power.sh`，同时记录 `sclk`）在同一次 `64k -np 4` 配置下复跑两轮：

| 轮次 | `p50` | `p95` | 峰值 | `>270 W` 占比 | `sclk` p50 / max | 纯并发 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `np4_rep1` | `224 W` | `264 W` | `332 W` | `4%` | `2666 / 3002 MHz` | `114.37 t/s` |
| `np4_rep2` | `220 W` | `277 W` | `311 W` | `7%` | `2696 / 2999 MHz` | `114.33 t/s` |
| 首轮 | — | — | — | — | — | `103.69 t/s` |
| 归档 | — | — | — | — | — | `115.15 t/s` |

- **峰值真实**：短时越限到 `311–332 W`，评审对“不是单纯毛刺”的判断成立。
- **`p95` 不成立**：1 Hz 的 `power1_average` 滚动平均与采样混叠把 `p95` 抬到 `295–364 W`；5 Hz 下 `p95` 基本贴墙。
- **`np4` 掉速另有其因**：同墙同配置复跑可回到 `114.3 t/s`；`t/s ÷ accept` 在三组为 `3.63 / 3.70 / 3.70`，而 `103.69` 对应 `accept=28.6%` → 由**草稿接受率**驱动，非功耗墙限频。
- `power1_cap` 属 root 只读、本机无免密 sudo，`270 W vs 290 W` 的 A/B 未能执行，列为待办。

### 9.7 评审点 ⑥：门禁设计

已采纳两层方案（7.2）：严格确定性层要求“预热 + 固定草稿长度 + 同路径 + 连跑 2 次逐字一致”；跨路径容差层要求“首分叉 token 的 logit margin 判定”。并明确反对只用“前 N token 一致率”，因为会漏检 `SWA` 滑窗边界与长文本回绕类缺陷。

### 9.8 本轮新增/更新的产物

| 产物 | 内容 |
| :--- | :--- |
| `artifacts/phase7/gate_main/exp_determinism_nmse.log` | D1–D3 确定性矩阵 + 4 组 NMSE |
| `artifacts/phase7/gate_main/exp_mt_determinism2.log` | `GATE_MT=0` 反证 + E1–E3 确定性（各 3 次） |
| `artifacts/phase7/gate_main/exp_probes.log` | 进程内/跨进程探针、`rewind` 探针 |
| `artifacts/phase7/gate_main/exp_warmup.log`、`probe_warm_*.json` | 预热后跨进程一致性 |
| `artifacts/phase7/gate_main/exp_warm_identity.log` | 预热后参考 vs 全栈 / 基线一致性 |
| `artifacts/phase7/gate_main/exp_mma_nmax.log` | `MMA_FAR_MIN_Q=32`、`--spec-draft-n-max 1` 对照 |
| `artifacts/phase7/gate_main/exp_np4_repeat.log`、`pw_np4_rep*.csv` | 5 Hz 功耗/频率与 `np4` 复跑 |
| `artifacts/phase7/gate_main/nmse_*.log` | 6 组 NMSE 专项配置 |
| `artifacts/phase7/gate_main/probe_within_process.py`、`probe_rewind.py`、`sample_power.sh` | 可复现探针脚本 |

## 十、修订记录（二次复验）

| 版本 | 日期 | 主要修正 |
| :--- | :--- | :--- |
| v1 | 2026-11-30 | 首版：四步门禁数据与“投机路径运行间非确定性”结论 |
| **v2** | **2026-11-30** | ① 撤回 `dft_ms` 计时与 `atomicAdd` 归因（源码 + 实验双重排除）；② 披露 `FUSE_V2/FWHT_DPP/RLS/NGRAM_COMPETE/CKPT_*` **默认开启**导致首版“单开关对照”失效；③ 定位重复性漂移为**首次推理效应**，预热后进程内/跨进程逐字一致；④ `gate` NMSE 复核：与 `FUSE_V2`/`GATE_MT` 无关，仅在 `T>1` 出现，`T=1` 为 `~1e-12`，归档值属不同口径；⑤ KLD 口径注明 p66 已改对称金标，不能与归档跨口径比较；⑥ `rewind` 前缀级差异未复现（3/3 一致，`cache_n=17520`），撤回“确定性缺陷/投机抖动”两种过度归因；⑦ 5 Hz 功耗采样显示 1 Hz `p95` 为混叠伪影，`np4` ±10% 由草稿接受率驱动，非功耗墙限频；⑧ 新增第九章“外部评审意见逐条核实”，公开评审判定与未复现项 |
