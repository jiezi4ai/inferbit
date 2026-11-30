# inferbit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**`inferbit`** 是一个围绕 **Inkling-2-Mini**（26.4B MoE 循环 Transformer，中间 12 层循环 3 次等效 48 层）在**异构 AMD 双卡**（Instinct MI50 32GB `gfx906` + Radeon RX 7900 XT 20GB `gfx1100`）上开展全栈推理优化的开源工程与实验档案库。

本项目完整保留了从 **Phase 0 环境基线** 到 **Phase 6.6 路线 A 单用户极限延迟与 `-np 2/4` 多槽位并发优化** 的全部源码修改、过程实验数据（`artifacts/`）、自动化基准与质量门禁脚本（`scripts/benchmarks/`）、生产启动脚本（`scripts/production/`）以及详尽的技术分析报告（`docs/`），用于**追踪、复现与进一步挖掘异构 GPU 长上下文推理、投机采样与多槽位并发的优化洞见**。

---

## 核心成果亮点

- **异构双卡循环一致性调度（范式 IV）**：提出 `INKLING2_FAST_DEV_LAYERS` 调度策略，打破循环 Transformer 在 PCIe 4.0 x8 下的跨卡通信墙。
- **无损混合权重 `NativeFP4-Q8` + `Global K8V4` / 可选 `SWA Q8_0` 混合 KV**：前 20 层专家采用原生 `NVFP4`，尾部 `blk.20..23` 及非专家层保留 `Q8_0/BF16`。16K KLD 口径明确区分：**Prefill 态（`-b 2048`）** `Mean KLD = 0.00551`（Same-Top1 `97.92%`）；**严格 Decode 态（`-b 8`）** `F16 SWA + K8V4` 为 `0.007136`（Same-Top1 `97.34%`），开启实验项 `SWA Q8_0`（`INKLING2_SWA_KV_Q8=1`）+ `fwht.cu` HIP DPP 后为 **`0.007006`**（Same-Top1 **`97.44%`**，每槽位省显存 `75–115 MiB` 且多轮增量 `pp` 提速 `+9.2% ~ +10.7%`）。
- **全栈投机采样与生产门禁分级**：已闭环的 Phase 6.4 生产默认基线包含 `O(V+|q|)` 无损 `probabilistic` 拒绝采样 + AVX2+FMA Softmax（`4.92×`）+ 每槽位隔离 `ngram-mod(12)` + `DFlash2`；Phase 6.5/6.6 新增的 2D RLS、贝叶斯竞争、异步锁页 Checkpoint、`fwht` DPP 与三路 RMSNorm 融合（`-56` launches/step）通过 `INKLING2_ENABLE_P65_P66=1` 显式 opt-in（默认 `0`）。**终版门禁复验（2026-11-30）**：核函数 ISA/launch/NMSE/双卡 ops 与 16K KLD（`0.005522` / `0.005902`）全部通过；`gate_p65_identity` 的逐字失败经六级二分与预热复测证实**并非 6.5/6.6 回归**——`P65/P66=0` 基线同样在 `186/745` 分叉，只投机 1 token 也复现，根因是 `Q=1` 解码核与 `Q≥2` 验证核的数值路径差异在近分平局处被放大；此前的“同配置两次不同”实为**每进程首次推理效应**（进程内 `[704,692,692]`，预热后进程内/跨进程逐字一致）。因此转正阻断点改为“首次推理一致性 + 跨路径门禁口径”，见 [复验报告修订记录](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md#九修订记录二次复验)。详见 [终版门禁复验与投机确定性归因报告](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md)。
- **单用户全档位实测成绩（Phase 6.6 `eb4df88`）**：
  - **64k 纯单卡（7900 XT 零 PCIe 跳）**：真实代码库 `t=0` Needle **`134.02 t/s`**（`40.53 ms/step`）、增量 `pp 1,511.7`（`+9.2%`），`t=1` 代码 **`95.83 t/s`**（`+12.8%`），7900 XT 显存 **`18.79 GiB`**（MI50 静默 `20W`）。
  - **128k 异构双卡（`0-21,23`）**：真实代码库 `t=0` Needle **`127.74 t/s`**（`+18.1%`），`t=1` `58.9–112.9 t/s`，7900 XT 显存 **`18.65 GiB`**，MI50 结温 `59–65°C`。
  - **256k 异构双卡（`0-19,23`）**：真实 230k 代码库 `t=1` Needle 首破 **`101.01 t/s`**（`+19.3%`），`t=0` 单步延迟直降 `1.93–2.42 ms/step`，7900 XT 显存 **`18.19 GiB`**，MI50 结温 `76–78°C`。
  - **纯 `Q8_0` 128k / 256k（Phase 6.5 复测）**：256k `t=0` Needle **`76.93 t/s`（较 Phase 6.1 `+43.8%`）**，摘要 `+33.8%` / 代码 `+32.2%`。
- **`-np 2 / -np 4` 多槽位并发突破（Phase 6.6 `eb4df88`）**：通过 `INKLING2_NP_SYNC_DRAFT=1` 跨槽位统一投机合批 + RDNA3 WMMA 阈值 `GGML_CUDA_INK2_MOE_F16=16`（`pp16/24/28` 提速 `+14.3% ~ +18.2%`）+ `-ub 512` 护栏，**64k `-np 4` 纯并发解码达 `115.15 t/s`（`+40.0%`，`18.02 GiB`）**、**128k `-np 4` 达 `106.85 t/s`（`+32.6%`，`18.74 GiB`）**，四象限全部严格满足 `≤ 19.0 GiB` 与 MI50 `46–63°C` 红线。

---

## 目录结构

```text
inferbit/
├── README.md                                  # 项目主页、核心成果与快速开始
├── LICENSE                                    # MIT 开源协议
├── .env.example                               # 环境变量配置模板
├── docs/                                      # 优化洞察、架构方案、编译指南与各阶段实测报告
│   ├── OPTIMIZATION_INSIGHTS.md               # ⭐ 优化演进路线图与因果洞察总表
│   ├── ENGINE_CHANGELOG.md                    # 定制推理引擎完整提交演进历史
│   ├── llama.cpp-build-guide.md               # 双架构 (gfx906;gfx1100) 编译指南
│   └── ...                                    # Phase 1 ~ Phase 6.6 详细方案与实测报告
├── scripts/
│   ├── build_native_fp4_q8_gguf.py            # NativeFP4-Q8 无损混合权重合成工具
│   ├── convert_loop_gates_bf16.py             # Loop Gate F32→BF16 无损转换工具
│   ├── inkling2_download_models.sh            # ModelScope 模型批量下载脚本
│   ├── production/                            # 64k / 128k / 256k（支持 -np 1/2/4）生产级一键启动脚本
│   ├── benchmarks/                            # Phase 2 ~ Phase 7 自动化压测、审计与质量门禁脚本
│   └── legacy/                                # 早期补丁原型与显存监控归档脚本
├── artifacts/                                 # Phase 2 ~ Phase 7 原始日志、VRAM 采样、KLD 与 JSON 数据
├── tests/                                     # Python 单元测试（含 inferbit_quality_gate 门禁测试）
└── src/
    └── llama.cpp-inkling2-amd/                # 定制优化版 llama.cpp 源码（含 ROCm/HIP 内核优化）
```

---

## 快速开始

### 1. 环境准备与编译引擎

硬件要求：ROCm 6.3+ 环境（支持 `gfx906` / `gfx1100` 或按需调整 `AMDGPU_TARGETS`）。详细编译参数见 [llama.cpp-build-guide.md](docs/llama.cpp-build-guide.md)。

```bash
cd src/llama.cpp-inkling2-amd
cmake -B build-hip-dual -DGGML_HIP=ON -DAMDGPU_TARGETS="gfx906;gfx1100" -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip-dual -j"$(nproc)" --target llama-server llama-bench llama-cli
```

### 2. 配置环境变量与模型路径

复制 `.env.example` 为 `.env`，按本地路径修改模型与二进制位置（模型权重可使用 `scripts/inkling2_download_models.sh` 获取，并使用 `scripts/build_native_fp4_q8_gguf.py` 合成旗舰混合权重）：

```bash
cp .env.example .env
set -a && source .env && set +a
```

### 3. 启动推荐生产服务

```bash
# 64k 单卡极速零跳（默认 127.0.0.1:8080，NP=1）
bash scripts/production/inkling2-dual-fp4q8-64k.sh

# 128k / 256k 异构双卡单用户主力
bash scripts/production/inkling2-dual-fp4q8-128k.sh
bash scripts/production/inkling2-dual-fp4q8-256k.sh

# 多槽位并发（第 4 参数或 NP=2/4 自动启用双卡安全分层 + -ub 512 护栏 + 跨槽位投机合批）
bash scripts/production/inkling2-dual-fp4q8-64k.sh  8080 127.0.0.1 65536  4
bash scripts/production/inkling2-dual-fp4q8-128k.sh 8080 127.0.0.1 131072 4
```

> [!IMPORTANT]
> **安全提示**：所有生产脚本默认仅绑定 `127.0.0.1`（同时允许 `localhost` 与 `::1`）。如需对外暴露（例如 `HOST=0.0.0.0`），必须预先设置 `LLAMA_API_KEY` 环境变量，否则脚本将拒绝启动。`.env.example` 中与单/双卡拓扑及模型路径相关的场景覆盖项默认保持注释，以便各生产脚本自动选择安全配置。

---

## 路径与环境变量映射（脱敏说明）

为便于开源，原实验机的个人路径与主机名已替换。本地或远程使用时按下表配置（复制 `.env.example` 为 `.env`，`set -a; source .env; set +a` 后运行）：

| 原实验机值 | 本仓库中的写法 | 本地 / 远程配置方式 |
| :--- | :--- | :--- |
| `/home/<user>/Models/Inkling-2-Mini/*.gguf` | `${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/…`（Python 默认 `~/Models/…`） | 设 `INKLING2_MODEL_DIR` 为**父目录**（不含 `Inkling-2-Mini`）；Linux 区分大小写 |
| `/home/<user>/Packages/llama.cpp-inkling2-amd/build-*` | `${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-*` | 脚本自动推导 `REPO_ROOT`；已有外部编译产物时设 `LLAMA_SERVER_BIN` |
| 主线 `llama.cpp` 对比构建 | `$HOME/Packages/llama.cpp/build-{hip,vulkan}` | 仅 Phase 2 对比脚本使用，按需调整 |
| `/home/<user>/Scripts/*.sh` | `scripts/production/*.sh` | 直接使用仓库脚本 |
| 主机代号 `NewFrontier` / `homews` | `Dual-AMD-Lab` / `lab-host` | 文档中视为同一台双卡实验机 |
| SSH 别名 / `NEWFRONTIER_HOST` | `lab-host` / `LAB_REMOTE_HOST` | 设为你的 SSH 别名（仅同步脚本使用） |
| 文档与日志中的 `/home/<user>` | `/home/user` | 仅为占位，非真实路径 |

> 详细说明见 [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md)。远程机器只需保持相同的仓库布局并提供各自的 `.env`；脚本通过自身位置推导 `REPO_ROOT`，无需修改代码。

---

## 优化演进总览

完整因果分析与原始数据映射请查阅 **[docs/OPTIMIZATION_INSIGHTS.md](docs/OPTIMIZATION_INSIGHTS.md)**：

| 阶段 | 核心工作 | 关键成果 | 详细报告 |
| :--- | :--- | :--- | :--- |
| **Phase 0–2** | 环境构建、`gfx906` 源码移植、`lbf16` 无损转换 | MI50 64k/128k 稳定运行（`tg 30.6 / 26.8 t/s`） | [阶段一](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md) · [阶段二](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md) |
| **Phase 3–4** | 范式 IV 循环一致性切分、原生 `Q8_0` 混合 KV | `Q8_0` 64k `tg 70.3 t/s`，解锁 256k 长文本 | [阶段三](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md) · [阶段四](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段四_异构双卡Q8长文本深度优化实测报告_2026-11-24.md) |
| **Phase 5 & 5 Plus** | `slot-save`、`DFlash2` 双卡零拷贝、`Opt-1A/1B/1C+/2B` | `K8V4` KV 落地，128k/256k 全档位达标 | [Phase P0](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段五_PhaseP0实测与配置优化报告_2026-11-24.md) · [阶段五 Plus](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md) |
| **Phase 6 & 6 Plus** | `NativeFP4-Q8` 合成、16K KLD 审计、温控与 Stream-K 空块守卫 | 230k 高熵摘要 `60.22 t/s`（较 `Q8_0` `+70.1%`） | [阶段六](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六_异构双卡审计复核与内核框架深度优化实测报告_2026-11-27.md) · [阶段六 Plus](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Plus_第一梯队无损混合权重与温控内核闭环实测报告_2026-11-28.md) |
| **Phase 6.2–6.4** | `probabilistic` 拒绝采样、AVX2 Softmax、64k 单卡零跳、Split-K `Opt-2A` | 64k 合成 **`tg 149.7 t/s`**，128k `t=1` **`93.7 t/s`** | [Phase 6.2](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.2_投机接受率跃升与解码吞吐深度优化实测报告_2026-11-29.md) · [Phase 6.3](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.3_交互态采样向量化与单卡零跳全栈调优实测报告_2026-11-29.md) · [Phase 6.4](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.4_RDNA3寄存器级Split-K_GQA3_Opt2A解码核实测报告_2026-11-29.md) |
| **Phase 6.5–6.6** | HIP DPP (`warp_reduce`/`fwht`)、三路 RMSNorm 融合、在线 2D RLS、异步锁页 Ckpt、`SWA Q8_0`、`MOE_F16=16`、`-np 2/4` 统一合批 | 64k Needle **`134.0 t/s`**、256k `t=1` **`101.0 t/s`**、纯 `Q8_0` 256k **`+43.8%`**、**`-np 4` `115.15 t/s` (`+40.0%`)** 全拓扑 `≤ 18.93 GiB` | [Phase 6.5 & 6.6 实测报告](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_HIP_DPP_SWA_Q8与多槽位并发全栈实测报告_2026-11-30.md) · [终版门禁复验报告](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md) · [64k/128k/256k × np 矩阵实测](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_64k_128k_256k_并发矩阵实测报告_2026-11-30.md) |

---

## 附录 A、推荐生产部署模式速查

> **生产稳定性分级**：所有 `scripts/production/*.sh` 脚本默认采用**已闭环的 Phase 6.4 稳定基线**（默认 `INKLING2_ENABLE_P65_P66=0`），避免尚未完成终版门禁闭环的 Phase 6.5/6.6 实验开关（`INKLING2_DFLASH2_RLS`、`INKLING2_NGRAM_COMPETE`、`INKLING2_SERVER_CKPT_EQUAL/PINNED`、`GGML_CUDA_INK2_FWHT_DPP`、`GGML_CUDA_INK2_FUSE_V2` 及单用户 `INKLING2_SWA_KV_Q8`）进入默认生产路径；当 `NP >= 2` 时自动启用双卡安全分层、`-ub 512`、`--ctx-checkpoints 1`、`INKLING2_NP_SYNC_DRAFT=1` 与 `INKLING2_SWA_KV_Q8=1` 显存护栏。如需启用完整 Phase 6.5/6.6 性能栈，请显式传入 `INKLING2_ENABLE_P65_P66=1`。支持 `SLOT_SAVE_PATH=/path/to/slots` 与 `ENABLE_METRICS=1`。

| 场景定位 | 推荐脚本 | 推荐参数与并发模式 | 显存占用与实测性能（含 `INKLING2_ENABLE_P65_P66=1` 实测值） |
| :--- | :--- | :--- | :--- |
| **全能旗舰主力 64k / 128k / 256k 🏆**<br>`NativeFP4-Q8` 单用户（`NP=1`） | [inkling2-dual-fp4q8-64k.sh](scripts/production/inkling2-dual-fp4q8-64k.sh)<br>[inkling2-dual-fp4q8-128k.sh](scripts/production/inkling2-dual-fp4q8-128k.sh)<br>[inkling2-dual-fp4q8-256k.sh](scripts/production/inkling2-dual-fp4q8-256k.sh) | 默认 Phase 6.4 稳定基线（`K8V4` + `F16 SWA` + 隔离 `dflash2_ngram`）；设 `INKLING2_ENABLE_P65_P66=1` 开启 `SWA Q8_0` / `FWHT DPP` / `FUSE_V2` / `2D RLS`；64k 默认单卡 7900XT / 128k `0-21,23` / 256k `0-19,23`（`-ub 1024`） | 64k 单卡：`t=0` Needle **`134.02`** / 增量 `pp 1,511.7`（`+9.2%`），`t=1` 代码 **`95.83 t/s`**（7900XT **`18.79 GiB`**，MI50 `0.01 GiB / 20W`；`F16 SWA` 为 `18.91 GiB`）<br>128k：`t=0` Needle **`127.74`** / 摘要 `31.65 ms/step`，`t=1` **`58.9–112.9 t/s`**（7900XT **`18.65 GiB`**，MI50 `59–65°C`）<br>256k：`t=1` Needle **`101.01 t/s`**，`t=0` 延迟 `-1.93~2.42 ms/step`（7900XT **`18.19 GiB`**，MI50 `76–78°C`） |
| **多槽位并发 64k / 128k (`-np 2 / 4`) ⚡**<br>`NativeFP4-Q8` 统一合批 | 同上，追加第 4 参数 `2` 或 `4`（或 `NP=2/4`） | 自动切换双卡安全分层（64k `-np 2`: `0-21,23`，`-np 4`: `0-20,23`；128k `-np 2/4`: `0-19,23`）+ `-ub 512` + `--ctx-checkpoints 1` + `SWA_KV_Q8=1` + `NP_SYNC_DRAFT=1` + `MOE_F16=16` | 64k `-np 2`：**`79.45 t/s`**（`18.93 GiB` ✅）；64k `-np 4`：**`115.15 t/s` (`+40.0%`)**（`18.02 GiB` ✅）<br>128k `-np 2`：**`85.32 t/s` (`+17.7%`)**（`18.86 GiB` ✅）；128k `-np 4`：**`106.85 t/s` (`+32.6%`)**（`18.74 GiB` ✅，MI50 `46–63°C`） |
| **全精度高保真 64k / 128k / 256k ⭐**<br>异构双卡纯 `Q8_0` + `dflash2_ngram` | [inkling2-dual-q8-64k.sh](scripts/production/inkling2-dual-q8-64k.sh)<br>[inkling2-dual-q8-128k.sh](scripts/production/inkling2-dual-q8-128k.sh)<br>[inkling2-dual-q8-256k.sh](scripts/production/inkling2-dual-q8-256k.sh) | `lbf16-Q8_0` + `dflash2_ngram` + `Opt-1A=1` + `K8V4`（`NP>=2` 自动 `SWA Q8_0`）；64k/128k `6-17,23`（`-ub 1024`），256k `6-17`（`-ub 512`） | 128k：`t=0` Needle **`75.75`** / 摘要 `48.30` / 代码 `63.91`，`t=1` Needle **`79.83 t/s`**（7900XT `18.01 GiB`，MI50 真实代码库 `85–87°C`）<br>256k：`t=0` Needle **`76.93` (`+43.8%`)** / 代码 `59.49`（MI50 `88.0°C`），`t=1` **`45.7–75.9 t/s`**（7900XT `18.25 GiB`，连续背靠背预填充 MI50 蓄热至 **`92.0°C ⚠️`**，需主动风道） |
| **显存裕量优先 64k / 128k / 256k 🚀**<br>异构双卡 `UD-Q4_K_M` + `dflash2_ngram` | [inkling2-dual-q4-64k.sh](scripts/production/inkling2-dual-q4-64k.sh)<br>[inkling2-dual-q4-128k.sh](scripts/production/inkling2-dual-q4-128k.sh)<br>[inkling2-dual-q4-256k.sh](scripts/production/inkling2-dual-q4-256k.sh) | `lbf16-UD-Q4_K_M` + `dflash2_ngram` + `FAST_DEV=0-19,23` + `K8V4`（`NP>=2` 自动 `-ub 512` 与 `SWA Q8_0`） | 128k：真实代码库 `pp 1,591 / 代码 80.1 t/s`（7900XT `16.41 GiB`）<br>256k：真实 230k `pp 1,212 / 代码 66.2 t/s`（7900XT `18.04 GiB`，3/3 Needle 命中） |
| **单卡超长上下文**<br>MI50 32GB `64k / 128k` | [inkling2-mi50-q4km-64k.sh](scripts/production/inkling2-mi50-q4km-64k.sh)<br>[inkling2-mi50-q4km-128k.sh](scripts/production/inkling2-mi50-q4km-128k.sh) | `lbf16-UD-Q4_K_M`，`HIP_VISIBLE_DEVICES=0`，`GQA3_MAX_Q=32`，`-ub 1024 -np 1 --ctx-checkpoints 2` | 64k `18.38 GiB`（`pp 386 / tg 30.6`）<br>128k `21.15 GiB`（`pp 307~332 / tg 26.8`） |
| **单卡纯极速**<br>RX 7900 XT `32k` | 见[阶段一报告第五节](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md#五方案-a-标准生产启动命令已验证) | `lbf16-UD-Q4_K_M`，`HIP_VISIBLE_DEVICES=1`，`F16 KV Far-Mode`，`-c 32768 -ub 512 -np 1` | 7900XT `16.29~17.02 GiB`<br>无投机 `pp 1,864~2,482` / `tg 58~72.8 tok/s` |

---

## 附录 B、通用避坑红线（各阶段实测沉淀）

1. **严禁对非投机主模型开启 `--backend-sampling`**：Inkling-2-Mini 存在 `201,024` 填充词表掩码，RX 7900 XT 与 MI50 上均已实证开启后会产生越界/感叹号坍缩；主模型一律使用 CPU 采样（`ade9e9c` 已同步上游 `build_logits` 裁剪未填充词表 `200,058`，但生产仍保持 CPU 采样）。
2. **混合 KV 精度选型与 KLD 口径**：全局层统一推荐 **`INKLING2_GLOBAL_KV_Q8=k8v4`**（40 SWA 默认 F16，16K Decode `-b 8` `Mean KLD=0.007136` / `Same-Top1=97.34%`；Prefill `-b 2048` 口径为 `0.00551`）；多槽位并发或启用 `INKLING2_ENABLE_P65_P66=1` 时可叠加 **`INKLING2_SWA_KV_Q8=1`**（16K Decode `-b 8` `Mean KLD=0.007006` / `Same-Top1=97.44%`）；不建议在 256k `Q8_0` 上使用纯 `q4_0`（`Mean KLD=0.008821`）。
3. **务必开启 `Opt-1A`、`DFlash2` 微批限额与 `-np >= 2` 显存护栏**：`Q8_0` 双卡模式始终启用 `INKLING2_GLOBAL_ATTN_FAST_DEV=1`；`DFlash2` 务必附带 `--spec-draft-n-ubatch 64`（立省 `711 MiB`）；`-np 2/4` 并发场景必须使用 `-ub 512`、双卡安全分层并**避免启用 `-kvu`**（混合循环记忆下 `-kvu` 会令并发预填充暴跌 `~10×`，应使用默认的 `INKLING2_NP_SYNC_DRAFT=1` 跨槽位统一合批）。
4. **设备编号与 DRM 卡序**：HIP 中 `ROCm0 = MI50`、`ROCm1 = 7900 XT`，Vulkan 顺序相反；监控脚本按 PCI BDF（MI50 `0c:00.0` / 7900 XT `0f:00.0`）自适应探测。
5. **非回环绑定安全守卫**：所有生产脚本默认绑定 `127.0.0.1`（放行 `localhost` / `::1`）；如需跨机暴露（如 `0.0.0.0`），必须预先在环境中导出 `LLAMA_API_KEY`。
6. **投机解码的逐字一致性需先预热、并区分“跨路径”与“同路径”**：无投机参考（`Q=1`）与投机验证（`Q≥2`）走不同数值路径，近分平局处会分叉（语义等价，前 64 字符一致；基线同样复现）。另外**每个进程的首次推理**与后续推理数值不同（实测 `[704,692,692]`），预热后进程内/跨进程逐字一致；所有确定性门禁必须先预热（`ID_WARMUP=1`），不得用未预热的单次运行作回归判据。
7. **ROCm clang 18 需锁定 GCC 13 C++ 头文件**：若系统同时存在 GCC 14 运行库但未安装 `libstdc++-14-dev`，HIP 编译会因 `cmath: file not found` 失败；configure 时追加 `-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"`。

---

## 附录 C、后续可选演进方向（路线 B，均非阻塞）

1. **128k 单卡零跳边界探索**：评估 `DFlash2` `Q4_K` 轻量化（省 `~250 MiB`）+ `blk.22` 原生 `NVFP4`/`Q6_K`（严守 16K `KLD < 0.008`）是否可释放 `~0.8 GiB` 使 128k 单用户也实现单卡 7900 XT 全驻留；
2. **盘活 64k 空闲的 MI50 32GB**：利用 64k 单卡零跳模式下完全空闲的 MI50 32GB（`0.01 GiB / 20W`）承载多模态视觉编码器（`mmproj-F16.gguf`）或本地 Embedding/RAG 向量检索服务；
3. **512k 超长上下文按需探索**：在 `NativeFP4-Q8` + `SWA Q8_0` + `K8V4` + `Opt-1B` 栈上按需验证 512k 双卡分层与 3 深度 Needle 命中。

---

> 注：`artifacts/` 与 `docs/` 中的日志与报告已做路径/主机名脱敏（如 `/home/user`、`Dual-AMD-Lab`），指标数据未改动。

## 许可证

本项目基于 [MIT License](LICENSE) 开源；`src/llama.cpp-inkling2-amd/` 保留其上游 MIT 许可证与版权声明。
