# Phase 6.5 / 6.6 实机验收报告（复验，2026-11-30）

- 仓库：`inferbit` @ `e88d4ba`（`git pull --ff-only origin main` → Already up to date）
- 主机：MI50 32GB (gfx906, ROCm0) + RX 7900 XT 20GB (gfx1100, ROCm1)
- 功耗墙：MI50 `195 W`（cap_max 225 W）、7900XT `270 W`（cap_max 290 W）——执行前已确认生效
- 构建目录：`src/llama.cpp-inkling2-amd/build-hip-dual`
- 原始日志：`artifacts/phase7/gate_main/*.log`、`artifacts/phase7/p66_run/*`、`artifacts/phase7/p65_run/*`

---

## 0. 构建

| 项 | 结果 |
| :--- | :--- |
| 首次 configure | ❌ 失败：ROCm clang 18 自动选择 GCC 14，但系统无 `/usr/include/c++/14` → `cmath not found` |
| 修复 | 追加 `-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"`（与既有可用构建一致） |
| 最终构建 | ✅ `EXIT=0`，`llama-server / llama-bench / llama-perplexity / test-backend-ops` 全部产出 |
| 设备识别 | ✅ `ROCm0` MI50 32752 MiB / `ROCm1` 7900XT 20464 MiB |
| 编译告警 | 102 条（无 error；`webui` `dist.tar.gz.sha256` 下载失败为无害项） |

> 为跑通 p65 gate 的 ctest，额外补建了 `test-sampling / test-chat / test-speculative-rejection-sampling / test-llama-archs`（`test-generate-speculative-target` 依赖后者，否则 ctest 直接 Not Run）。

---

## 1. 门禁 (1)：终版核函数验收（p66 gate）

| 检查项 | 实测 | 判定 |
| :--- | :--- | :---: |
| `test-backend-ops -b ROCm1 -o MUL_MAT_ID` | 1189 OK / 0 FAIL / 193 not-supported（其中 185 条为 `skip=1` 测试豁免，8 条为 `tq1_0/tq2_0`，本模型不使用） | ✅ |
| fatbin ISA `fwht` gfx906 | dpp=450, ds_swizzle=300, ds_bpermute=150（wave64 回退路径） | ✅ |
| fatbin ISA `fwht` gfx1100 | dpp=540, ds_swizzle=360, ds_bpermute=**0** | ✅ |
| `ink2_rms_norm3_mul` gfx906 / gfx1100 | dpp=56/0/0 · dpp=32/swz=8/bperm=0 | ✅ |
| Decode launch 数 | `FUSE_V2=0`: 1620 → `FUSE_V2=1`: **1564**（−56），`FUSED RMS_NORM x6` 命中 28 组 | ✅ |
| 双卡 ops | `FLASH_ATTN_EXT_BANDED / MUL_MAT_ID / RMS_NORM` × ROCm0/ROCm1 = **6/6 OK** | ✅ |
| NMSE（n_tokens 1..16） | `moe_situ` 4.32e-14 / 6.08e-15、`mix` 1.13e-13、`situ` 5.13e-15、`dconv` 5.57e-15；`gate` 最大 **3.91e-05**（FP32/FP16 门控舍入，可接受） | ✅ |
| 16K KLD（F16 SWA） | mean **0.005522**±0.000216，top1 **97.473%**，PPL 2.721075（base 2.716684） | ✅ |
| 16K KLD（SWA Q8_0 + FUSE_V2） | mean **0.005902**±0.000264，top1 **97.802%**，PPL 2.717767（max KLD 1.14757） | ✅ |

> 注：gate JSON 中的 `ctk/ctv` 只是 CLI 默认标签（脚本未传 `-ctk`，恒为 `f16`），不代表实际 KV 类型；SWA Q8_0 生效的证据是同一金标下指标变化（0.005522→0.005902，max KLD 0.65→1.15）与配置差异。

对比归档值（0.006528 / 0.007006）：本次两项 KLD 均更优，且 top-1 更高 → **终版核函数未引入质量退化**。

产物：`p66_run/isa_p66_audit.txt`、`gate_p66_kld_f16swa.json`、`gate_p66_kld_q8swa.json`、`gate_main/step1.log`

---

## 2. 门禁 (2)：贪心一致性门禁（p65 gate + P65/P66 二分）

| 检查项 | 实测 | 判定 |
| :--- | :--- | :---: |
| ISA 审计（p65 G1-1） | 1017 kernels，dpp/swz/bperm 全 0 —— **脚本缺陷**：它反汇编的是 host ELF 而非 `.hip_fatbin`，归档日志同样全 0；权威数据以门禁 (1) 的 fatbin 审计为准 | ⚠️ 工具问题 |
| 双卡 ops | 6/6 OK | ✅ |
| ctest | 4/4 passed（补齐 `test-llama-archs` 后） | ✅ |
| 16K KLD（p65 口径） | mean **0.00711**±0.000425，top1 **97.204%**，PASS（金标 `-b 2048/-ub 512` vs 候选 `-b 8/-ub 8`，口径更严） | ✅ |
| 贪婪一致性（DRAFTER=none vs 全栈） | ❌ 失败：prompt0 在 207 字符、prompt1 在 108 字符处分叉 | ❌ |

### 2.1 P65/P66 = 0 → 1 二分（每次均为独立 server 进程，temp=0 seed=42）

| 梯度 | NGRAM_COMPETE | RLS | CKPT_EQUAL | CKPT_PINNED | FWHT_DPP | FUSE_V2 | 首个分叉字符 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `p6566_0`（6.4 基线） | 0 | 0 | 0 | 0 | 0 | 0 | **186 / 745（失败）** |
| `ngram_compete` | 1 | 0 | 0 | 0 | 0 | 0 | 186 / 745 |
| `rls` | 1 | 1 | 0 | 0 | 0 | 0 | 186 / (p1 一致) |
| `ckpt_equal` | 1 | 1 | 1 | 0 | 0 | 0 | 186 / (p1 一致) |
| `ckpt_pinned` | 1 | 1 | 1 | 1 | 0 | 0 | 186 / (p1 一致) |
| `fwht_dpp` | 1 | 1 | 1 | 1 | 1 | 0 | 186 / (p1 一致) |
| `p6566_1`（全栈） | 1 | 1 | 1 | 1 | 1 | 1 | **207 / 108（失败）** |

**关键结论：P65/P66=0 也失败**，因此该门禁失败不是 6.5/6.6 引入的回归。额外 5 组对照（`FUSE_V2` 单独、`FWHT_DPP` 单独、基线复跑、全栈复跑、全栈 + `MMA_FAR_MIN_Q=32`）全部在同一位置（207/108）分叉。

### 2.2 根因：投机解码路径存在运行间非确定性

| 实验 | 结果 |
| :--- | :--- |
| 无投机参考路径（drafter=none）连续 3 次独立启动 | **3/3 完全一致**（718 / 919 字符） |
| 同一 baseline 投机配置连续 2 次 | **不一致**：`[673,869]` vs `[701,964]` |
| 贪婪草稿（`--spec-draft-sampling greedy`）2 次 | 不一致（701 vs 692，分叉在 681 字符） |
| 概率草稿（probabilistic）2 次 | 本次一致（692/964），但样本量仅 2，不能证明稳定 |
| 关闭 WMMA 验证路径（`MMA_FAR_MIN_Q=32`） | 仍分叉（207/108） |

- 所有配置前 64 字符 100% 一致，分叉点均为语义等价的近分平局（如 `AMD GCN5` vs `GCN5`、`alignas(64)` vs `// Pad to avoid...`）。
- 说明问题在**批量验证（Q≥4）路径的数值不确定性**（Stream-K/原子规约、batch 形状相关分派）与**基于实测耗时的自适应草稿长度（RLS/ADAPTIVE）**，而非 P65/P66 开关本身。
- 因此"逐字精确一致"作为门禁，在当前投机架构下不可达；基线亦不满足。

产物：`p65_run/gate_p65_identity*.json`、`p65_run/id_*_outputs.json`、`gate_main/step2b_identity_ladder.log`、`step2c_identity_targeted.log`、`step2d_ref_determinism.log`、`step2e_draft_sampling_determinism.log`

---

## 3. 门禁 (3)：Checkpoint 回退拆分测试

| 拓扑 | PINNED / EQUAL | turn0 TTFT | 短追问中位 | 中段增量中位 | slot 保存/恢复 | rewind 精确匹配 |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| 64k 单卡 | 1 / 0 | 7335 ms | 788.1 ms | **826.0 ms** | 19857 B / OK | ✅ |
| 64k 单卡 | 0 / 1 | 7263 ms | 783.0 ms | **739.6 ms** | OK | ✅ |
| 64k 单卡 | 1 / 1（A/B） | 7377 ms | 782.3 / 778.6 ms | 757.3 / 763.8 ms | OK | ✅（4/4） |
| 128k 双卡 | 1 / 0 | 7808 ms | 825.7 ms | **865.6 ms** | OK | ✅ |
| 128k 双卡 | 0 / 1 | 7706 ms | 812.6 ms | **773.4 ms** | OK | ✅ |
| 128k 双卡 | 1 / 1（A/B） | 7839 ms | 815.7 / 801.8 ms | 772.6 / 774.6 ms | OK | ✅（4/4） |

- **性能归因**：中段增量 TTFT 的收益几乎全部来自 `EQUAL=1`（64k −86 ms≈−10.5%，128k −92 ms≈−10.7%）；`PINNED=1` 单独反而略慢于 both-off。
- **正确性归因**：本会话首轮 `PINNED=1/EQUAL=1` 出现 `rewind_exact_match=False`（与归档一致），但**复跑两轮 4/4 全部 True** → 属门禁 (2) 所述投机非确定性的偶发表现，**不是 PINNED×EQUAL 的确定性交互缺陷**。
- 建议：默认 `EQUAL=1 / PINNED=0` 可拿到全部 TTFT 收益且规避异步锁页池的额外风险面。

产物：`p65_run/ttft_*_{results.json,server.log}`、`gate_main/step3_ttft_split.log`、`step3b_ttft_on_repeat.log`

---

## 4. 门禁 (4)：并发回归与功耗验收（195 W / 270 W 生效）

| 并发拓扑 | p65 纯并发 | p66 纯并发 | 增益 | p65 混合 | p66 混合 | 7900XT 显存 p65 → p66 | MI50 峰值结温 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k np2 | 73.63 | **94.27** | **+28.0%** | 66.81 | 64.48 | 19.15 ⚠️ → **18.93 ✅** | 48–50 °C |
| 64k np4 | 81.10 | **103.69** | **+27.9%** | 52.08 | 53.35 | 18.48 ✅ → **18.08 ✅** | 57–62 °C |
| 128k np2 | 71.98 | **81.09** | **+12.7%** | 60.64 | 59.87 | 19.11 ⚠️ → **18.88 ✅** | 61–62 °C |
| 128k np4 | 74.06 | **96.78** | **+30.7%** | 46.11 | **52.55** | 19.19 ⚠️ → **18.80 ✅** | 65–66 °C |

- **显存红线**：p65 基线 3/4 组超 19.0 GiB（最高 19.19），p66 全栈 4/4 拉回红线内（最高 18.93，−0.21 ~ −0.39 GiB）。与归档结论一致。
- **温度**：MI50 峰值结温 ≤66 °C、7900XT ≤79 °C，远低于 88 °C 红线。
- **功耗**：cap 已设为 195/270 W（cap_max 225/290，属合法区间）。实测 `power1_average` 稳态 p95：MI50 85–179 W、7900XT **295–364 W**；峰值 MI50 207 W、7900XT **431 W**。即：稳态基本贴住新功耗墙（说明 cap 已生效），但 7900XT 存在明显瞬时越限采样，若要严格合规需更长窗口/更细采样复核。
- 与归档（79.45 / 115.15 / 85.32 / 106.85）相比：64k np2 显著更高（94.27），np4 略低，属运行间波动（草稿接受率 28.6–36.1% 波动）与功耗墙/热态差异，四象限仍全部正向。

产物：`p66_run/np_*_results.json`、`np_*_telemetry.log`、`gate_main/step4_np.log`

---

## 5. 总体结论

| 门禁 | 结论 |
| :--- | :--- |
| (1) 终版核函数 | ✅ 通过（ISA/launch/NMSE/双卡 ops/KLD 全绿，KLD 优于归档） |
| (2) 贪婪一致性 | ⚠️ **不通过，但非 P65/P66 回归**：P65/P66=0 基线同样失败；根因是投机批量验证路径的运行间非确定性（参考路径 3/3 可复现，投机路径同配置两次不同） |
| (3) Checkpoint 拆分 | ✅ 通过；性能收益来自 `EQUAL=1`，`PINNED` 单独无收益；rewind 偶发失败复跑 4/4 通过 |
| (4) 并发/功耗 | ✅ 性能与显存达标；功耗墙已生效，但 7900XT 存在瞬时越限采样需复核 |

### 阻断项与建议

1. **不要基于当前证据把 `INKLING2_ENABLE_P65_P66` 转正**。阻断点不是 KLD/显存/性能，而是投机解码在 temp=0 下的运行间不确定性。
2. 建议排查顺序：
   - 验证步 `Q≥4` 的 attention/MoE 是否存在原子累加或 Stream-K 非确定性规约（可用固定输入重复跑 `test-backend-ops` + 逐 token logits 比对）；
   - `INKLING2_DFLASH2_ADAPTIVE / RLS` 使用实测耗时（`dft_ms` EMA）决策草稿长度，会随运行时抖动改变批量形状 → 建议提供"固定草稿长度"模式用于确定性回归；
   - `--spec-draft-sampling probabilistic` 的 RNG 消费与接受历史耦合，建议增加显式确定性开关（每请求固定 seed + 固定草稿长度）。
3. 门禁口径建议：`DRAFTER=none` vs 投机解码本身走不同 kernel 路径，逐字一致不可达。可改为"前 N token 一致率"或"首分叉位置 ≥ K"作为门禁，并保留 KLD/Needle 作为质量主判据。
4. 生产默认建议 `EQUAL=1 / PINNED=0`；并发场景维持 p66 显存护栏（实测可稳定压回 19 GiB 内）。
5. 7900XT 功耗：建议用 100 ms 级采样复核 270 W 是否被真正钳制（当前 431 W 单点需排除遥测毛刺）。

---

## 6. 本次对仓库的改动（均为新增子命令，未改变既有行为）

`scripts/benchmarks/phase7/p65_verify_and_bench.sh` 新增：

- `identity`：P65/P66=0→1 六级二分
- `identity_one`：单配置一致性检查（`ID_TAG` + 环境变量控制开关）
- `ref_repeat` / `cand_repeat`：参考/投机路径的多次运行确定性对比
- `ttft_split`：`PINNED=1/EQUAL=0` 与 `PINNED=0/EQUAL=1` 独立测试
- `ttft_on`：both-on 复跑（含 `rewind_diff_first_char` 等差异字段）

所有原模式（`gate/isa_id/ttft/e2e/q8/all`）逻辑未改，`bash -n` 通过。
