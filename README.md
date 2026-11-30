# inferbit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**`inferbit`** 是一个围绕 **Inkling-2-Mini**（26.4B MoE 循环 Transformer，中间 12 层循环 3 次等效 48 层）在**异构 AMD 双卡**（Instinct MI50 32GB `gfx906` + Radeon RX 7900 XT 20GB `gfx1100`）上开展全栈推理优化的开源工程与实验档案库。

本项目完整保留了从 **Phase 0 环境基线** 到 **Phase 6.4 寄存器级内核调优** 的全部源码修改、过程实验数据（`artifacts/`）、自动化基准脚本（`scripts/benchmarks/`）、生产启动脚本（`scripts/production/`）以及详尽的技术分析报告（`docs/`），用于**追踪、复现与进一步挖掘异构 GPU 长上下文推理与投机采样的优化洞见**。

---

## 核心成果亮点

- **异构双卡循环一致性调度（范式 IV）**：提出 `INKLING2_FAST_DEV_LAYERS` 调度策略，打破循环 Transformer 在 PCIe 4.0 x8 下的跨卡通信墙。
- **无损混合权重 `NativeFP4-Q8` + `K8V4` KV**：前 20 层专家采用原生 `NVFP4`，尾部 `blk.20..23` 及非专家层保留 `Q8_0/BF16`；16K `K8V4` Mean KLD 仅 **`0.00551`**（Same-Top1 **`97.92%`**）。
- **交互态投机采样与 SIMD 加速**：`O(V+|q|)` 无损 `probabilistic` 拒绝采样 + AVX2+FMA Softmax（`4.92×`）+ 每槽位隔离 `ngram-mod(12)` + 上下文感知 `DFlash2`。
- **全档位长上下文实测成绩（Phase 6.3 `4c82aa6`）**：
  - **64k 纯单卡（7900 XT 零 PCIe 跳）**：合成 **`pp 2,255 / tg 149.7 t/s`**，真实代码库 `t=0` `65.5–132.3 t/s` / `t=1` `60.7–125.5 t/s`（MI50 静默 `22W`）。
  - **128k 异构双卡（`0-21,23`）**：真实代码库 **`pp 1,781`**，`t=0` `61.8–108.8 t/s`，`t=1` 交互态 `54.9–93.7 t/s`。
  - **256k 异构双卡（`0-19,23`）**：真实 230k 代码库 **`pp 1,232`**，`t=0` Needle `92.2 t/s` / 摘要 `59.3 t/s`，`t=1` Needle `88.6 t/s` / 代码 `68.0 t/s`。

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
│   └── ...                                    # Phase 1 ~ Phase 6.4 详细方案与实测报告
├── scripts/
│   ├── build_native_fp4_q8_gguf.py            # NativeFP4-Q8 无损混合权重合成工具
│   ├── convert_loop_gates_bf16.py             # Loop Gate F32→BF16 无损转换工具
│   ├── inkling2_download_models.sh            # ModelScope 模型批量下载脚本
│   ├── production/                            # 64k / 128k / 256k 生产级一键启动脚本
│   ├── benchmarks/                            # Phase 2 ~ Phase 6 自动化压测与审计脚本
│   └── legacy/                                # 早期补丁原型与显存监控归档脚本
├── artifacts/                                 # Phase 2 ~ Phase 6 原始日志、VRAM 采样、KLD 与 JSON 数据
├── tests/                                     # Python 单元测试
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
# 64k 单卡极速零跳（默认 127.0.0.1:8080）
bash scripts/production/inkling2-dual-fp4q8-64k.sh

# 128k / 256k 异构双卡主力
bash scripts/production/inkling2-dual-fp4q8-128k.sh
bash scripts/production/inkling2-dual-fp4q8-256k.sh
```

> [!IMPORTANT]
> **安全提示**：所有生产脚本默认仅绑定 `127.0.0.1`。如需对外暴露（例如 `HOST=0.0.0.0`），必须预先设置 `LLAMA_API_KEY` 环境变量，否则脚本将拒绝启动。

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

---

## 附录 A、推荐生产部署模式速查（Phase 6.3 最新升级版）

> 主力 `NativeFP4-Q8` 三档默认开启 `DRAFTER=dflash2_ngram`（已通过 `INKLING2_NGRAM_ISOLATE=1` 实现每槽位独立隔离与请求边界重置，多租户同样安全）+ `--spec-draft-sampling probabilistic`（AVX2+FMA 向量化 Softmax）+ `INKLING2_DFLASH2_CTX_AWARE=1` + `GGML_CUDA_INK2_MOE_MMVQ_SITU=1`；其中 64k 档默认 `INKLING2_64K_SINGLE_GPU=1` 纯单卡 RX 7900 XT 零 PCIe 跳运行（MI50 静默 `22W`）。支持 `SLOT_SAVE_PATH=/path/to/slots` 启用磁盘 KV 快照落盘。

| 场景定位 | 推荐脚本 | 原实验机部署路径（已脱敏） | 模型与核心参数 | 显存占用与实测性能（Phase 6.3 `4c82aa6`） |
| :--- | :--- | :--- | :--- | :--- |
| **全能旗舰主力 64k / 128k / 256k 🏆**<br>`NativeFP4-Q8` + 隔离 `dflash2_ngram` | [inkling2-dual-fp4q8-64k.sh](scripts/production/inkling2-dual-fp4q8-64k.sh)<br>[inkling2-dual-fp4q8-128k.sh](scripts/production/inkling2-dual-fp4q8-128k.sh)<br>[inkling2-dual-fp4q8-256k.sh](scripts/production/inkling2-dual-fp4q8-256k.sh) | `./scripts/production/inkling2-dual-fp4q8-{64,128,256}k.sh` | `lbf16-NativeFP4-Q8`（`16.37 GiB`）+ 隔离 `ngram-mod(12)+DFlash2` + `probabilistic` + `MOE_MMVQ_SITU=1` + `K8V4` KV；64k 默认单卡 7900XT / 128k `0-21,23` / 256k `0-19,23`（全三档 `-ub 1024`） | 64k 单卡：合成 **`pp 2,255 / tg 149.7 t/s`**，真实代码库 `t=0` **`65.5–132.3`** / `t=1` **`60.7–125.5 t/s`**（7900XT `18.84–18.90 GiB`，MI50 **`0.01 GiB / 22W`**）<br>128k：真实代码库 **`pp 1,781`**，`t=0` **`61.8–108.8`** / `t=1` 交互态 **`54.9–93.7 t/s`**（7900XT **`18.77 GiB`**，MI50 `56–62°C`）<br>256k：真实 230k **`pp 1,232`**，`t=0` Needle **`92.2`** / 摘要 **`59.3`**，`t=1` Needle **`88.6`** / 代码 **`68.0 t/s`**（7900XT `18.31 GiB`，MI50 `73–76°C`） |
| **速度基线 64k / 128k / 256k 🚀**<br>异构双卡 `UD-Q4_K_M` + `DFlash2` | [inkling2-dual-q4-64k.sh](scripts/production/inkling2-dual-q4-64k.sh)<br>[inkling2-dual-q4-128k.sh](scripts/production/inkling2-dual-q4-128k.sh)<br>[inkling2-dual-q4-256k.sh](scripts/production/inkling2-dual-q4-256k.sh) | `./scripts/production/inkling2-dual-q4-{64,128,256}k.sh` | `lbf16-UD-Q4_K_M` + `DFlash2 (n=7, dub=64)`，`FAST_DEV=0-19,23`（全三档 `-ub 1024`），64k `Q8_0` KV / 128k & 256k `K8V4` KV | 128k：合成 `pp 1,591`，真实代码库 **`pp 1,591 / 代码生成 80.1 t/s`**（7900XT **`16.41 GiB`**）<br>256k：合成 **`pp 1,211 / tg 72.7`**，真实 230k **`pp 1,212 / 代码生成 66.2 t/s`**（7900XT **`18.04 GiB`**，3/3 Needle 命中） |
| **日常 64k 极速高精**<br>异构双卡 `Q8_0` + `DFlash2` | [inkling2-dual-q8-64k.sh](scripts/production/inkling2-dual-q8-64k.sh) | `./scripts/production/inkling2-dual-q8-64k.sh` | `lbf16-Q8_0` + `DFlash2 (n=7, dub=64)`，`FAST_DEV=6-17,23` + **`Opt-1A=1`** + `Q8_0` KV + **`-ub 1024`** | MI50 `~14.2 GiB` / 7900XT `~17.3 GiB`<br>64k 全量 WMMA 验证 + SWA 尾部裁剪加速 |
| **长文档/代码库 128k 主力 ⭐**<br>异构双卡 `Q8_0` + `DFlash2` | [inkling2-dual-q8-128k.sh](scripts/production/inkling2-dual-q8-128k.sh) | `./scripts/production/inkling2-dual-q8-128k.sh` | `lbf16-Q8_0` + `DFlash2 (n=7, dub=64)`，`FAST_DEV=6-17,23` + **`Opt-1A=1`** + **`K8V4`** KV（16K `KLD=0.00570`）+ **`-ub 1024`** | MI50 `14.26 GiB`（`80°C`）/ **7900XT `17.96 GiB`**<br>合成 **`pp 1,215.2 / tg 70.08 t/s`**；真实代码库 **`pp 1,200 / tg 43.3–56.8 t/s`**（3/3 Needle 命中） |
| **超长上下文 256k 旗舰 ⭐**<br>异构双卡 `Q8_0` + `DFlash2` | [inkling2-dual-q8-256k.sh](scripts/production/inkling2-dual-q8-256k.sh) | `./scripts/production/inkling2-dual-q8-256k.sh` | `lbf16-Q8_0` + `DFlash2 (n=7, dub=64)`，`FAST_DEV=6-17` + **`Opt-1A=1`** + **`K8V4`** KV + `-ub 512`（Stream-K 满载） | MI50 `14.25 GiB`（`87°C`）/ **7900XT `18.21 GiB`**<br>合成 **`pp 838.0 / tg 52.85 t/s`**；真实 230k **`pp 826 / tg 35.4–53.5 t/s`**（3/3 Needle 命中） |
| **单卡超长上下文**<br>MI50 32GB `64k / 128k` | [inkling2-mi50-q4km-64k.sh](scripts/production/inkling2-mi50-q4km-64k.sh)<br>[inkling2-mi50-q4km-128k.sh](scripts/production/inkling2-mi50-q4km-128k.sh) | `./scripts/production/inkling2-mi50-q4km-{64,128}k.sh` | `lbf16-UD-Q4_K_M`，`HIP_VISIBLE_DEVICES=0`，`GQA3_MAX_Q=32`，`-ub 1024 -np 1 --ctx-checkpoints 2` | 64k `18.38 GiB`（`pp 386 / tg 30.6`）<br>128k `21.15 GiB`（`pp 307~332 / tg 26.8`） |
| **单卡纯极速**<br>RX 7900 XT `32k` | 见[阶段一报告第五节](docs/Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md#五方案-a-标准生产启动命令已验证) | 按需部署 | `lbf16-UD-Q4_K_M`，`HIP_VISIBLE_DEVICES=1`，`F16 KV Far-Mode`，`-c 32768 -ub 512 -np 1` | 7900XT `16.29~17.02 GiB`<br>无投机 `pp 1,864~2,482` / `tg 58~72.8 tok/s` |

---

## 附录 B、通用避坑红线（各阶段实测沉淀）

1. **严禁对非投机主模型开启 `--backend-sampling`**：Inkling-2-Mini 存在 `201,024` 填充词表掩码，RX 7900 XT 与 MI50 上均已实证开启后会产生越界/感叹号坍缩；主模型一律使用 CPU 采样（`ade9e9c` 已同步上游 `build_logits` 裁剪未填充词表 `200,058`，但生产仍保持 CPU 采样）。
2. **全局 KV 精度选型**：64k 推荐 `INKLING2_GLOBAL_KV_Q8=1`（原生 `Q8_0`，`Mean KLD=0.004924`、`Same-Top1=97.18%`）；128k/256k 推荐 **`INKLING2_GLOBAL_KV_Q8=k8v4`**（40 SWA F16 + 8 全局 `K=Q8_0/V=Q4_0` 复用内置 `fwht.cu` Hadamard 旋转，`Mean KLD=0.006553`、`Mean PPL=4.0074 (+0.007%)`、`Same-Top1=96.97%`）；不建议在 256k `Q8_0` 上使用纯 `q4_0`（`Mean KLD=0.008821`，存在长尾大海捞针漏检风险）。
3. **务必开启 `Opt-1A` 与 `DFlash2` 微批限额**：`Q8_0` 双卡模式下始终启用 `INKLING2_GLOBAL_ATTN_FAST_DEV=1`（省 `1.26 GiB` 计算缓冲并降 MI50 结温 `22°C`）；使用 `DFlash2` 时务必附带 `--spec-draft-n-ubatch 64`（立省 `711 MiB` 7900 XT 计算显存，零质量损失）。
4. **设备编号与 DRM 卡序**：HIP 中 `ROCm0 = MI50`、`ROCm1 = 7900 XT`，Vulkan 顺序相反；监控脚本按 PCI BDF（MI50 `0c:00.0` / 7900 XT `0f:00.0`）自适应探测。
5. **非回环绑定安全守卫**：所有生产脚本默认绑定 `127.0.0.1`；如需跨机暴露（如 `0.0.0.0`），必须预先在环境中导出 `LLAMA_API_KEY`。

---

## 附录 C、后续可选演进方向（均非阻塞）

1. **定制 RDNA3 寄存器级 Split-K `GQA=3` `K8V4` 解码核（独立 `Opt-2A` 内核重写）**：Phase 6.3 7 组微基准证实 `fattn-mma-f16` 模板调参已达局部最优（`256k K8V4 n_q=8 = 1,984 us`），若需进一步压缩 256k 注意力耗时，需全新编写无 WMMA 列填充的专用 Split-K 寄存器核（目标单步再省 `~6–7 ms`）；
2. **128k 单卡零跳边界探索**：评估 `DFlash2` `Q4_K` 轻量化（省 `~250 MiB`）+ `blk.22` 原生 `NVFP4`/`Q6_K`（严守 16K `KLD < 0.008`）是否可释放 `~0.8 GiB` 使 128k 也实现单卡 7900 XT 全驻留；
3. **盘活 64k 空闲的 MI50 32GB 与并发多槽位压测**：利用 64k 单卡模式下完全空闲的 MI50 32GB（`0.01 GiB / 22W`）承载多模态视觉编码器（`mmproj-F16.gguf`）或 RAG 向量检索服务，并依托 Phase 6.3 隔离 `ngram-mod` 推进 `-np 2/4` 并发与 `slot-save` 压测；
4. **512k 超长上下文按需探索**：在 `NativeFP4-Q8` + `K8V4` + `Opt-1B` 栈上按需验证 512k 双卡分层与 3 深度 Needle 命中。

---

> 注：`artifacts/` 与 `docs/` 中的日志与报告已做路径/主机名脱敏（如 `/home/user`、`Dual-AMD-Lab`），指标数据未改动。

## 许可证

本项目基于 [MIT License](LICENSE) 开源；`src/llama.cpp-inkling2-amd/` 保留其上游 MIT 许可证与版权声明。
