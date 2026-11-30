# Dual-AMD-Lab 主机 Inkling-2-Mini 部署与四方案对比优化实施计划

> 文档版本：v2.2（2026-11-27 同步阶段五 Phase P0 与阶段五 Plus 全阶段验收成果；初版 v1.0 于 2026-11-22 制定）
> 目标主机：`Dual-AMD-Lab`（hostname: `lab-host`，SSH 别名 Dual-AMD-Lab）
> 目标模型：[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（26.4B MoE 循环 Transformer，3.4B 激活，Apache-2.0）
> 当前总览：参见工作区根目录 [README.md](../README.md)

### 当前执行进度速览（截至 2026-11-27）

| 阶段 | 状态 | 实测结论摘要 | 对应报告 |
| :--- | :---: | :--- | :--- |
| 阶段 0：环境、引擎编译与模型下载 | ✅ 已完成 | 全部 6 个权重（+ 2 个无损 `lbf16` 转换版 + 阶段五 Plus 新增 `dflash2-Inkling-2-Mini-{F16,Q8_0}.gguf`）校验就位；主线 HIP/Vulkan 及定制 `llama.cpp-inkling2-amd`（`build-hip-dual` @ `ade9e9c`）编译通过 | [阶段一报告](Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md)、[编译指南](llama.cpp-build-guide.md) |
| 阶段 1：方案 A（7900 XT 单卡） | ✅ 已完成 | `inkling2-amd` + F16 KV Far-Mode：`pp 2,135~2,482` / `tg 72.76 tok/s`，32k 实流 VRAM `16.29~17.02 GiB`，**超额达标** | [阶段一报告](Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md) |
| 阶段 2：方案 B（MI50 单卡 + B-Plus 深度冲刺） | ✅ 已完成 | 原 `Q6_K` 基线完成 64k 实流与 Needle 检索（128k OOM）；后续完成 `gfx906` 源码级移植 + `lbf16-UD-Q4_K_M` + 动态 Far-Decode + 原生 `GQA=3`，**解锁 128k 零溢出与 64k/100k Needle 双 HIT**（`pp 593~645 / tg 44.0`，64k 实流 `pp 386 / tg 30.6` @ `18.38 GiB`，128k 实流 `pp 307~332 / tg 26.8` @ `21.15 GiB`） | [阶段二报告](Inkling-2-Mini_Dual-AMD-Lab_阶段二_方案B_MI50高精度长上下文评测报告_2026-11-23.md)、[MI50 复核与深度优化方案](Inkling-2-Mini_MI50_UD-Q4_K_M_中期报告复核与长上下文深度优化方案_2026-11-23.md) |
| 阶段 3：方案 C（异构双卡 Q8_0） | ✅ 已完成 | 首创范式 IV（`INKLING2_FAST_DEV_LAYERS` 循环核快卡整块驻留）+ `ROCm1` 零拷贝 DSpark：`Q8_0` 双卡 `pp2048 1,440~1,515 / tg 55.28`（DSpark `56.5~82.9`），64k 实流 `pp 944.5 / tg 70.32` @ `14.61 / 17.98 GiB`（Needle 命中），128k 实流 `pp 807.4 / tg 39.92` @ `15.14 / 18.81 GiB` *(原 25.63 GiB 经核查为前序残留，已纠偏)*，**远超预期** | [阶段三报告](Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md) |
| 阶段 4：异构双卡 Q8_0 长文本深化（64k/128k/256k） | ✅ 已完成 | `a0ed9fc`（0 警告）新增 DSpark 验证批动态位置 Far-Mode、自适应投机冷却、双卡本地掩码及原生 `Q8_0` 混合 KV：64k `pp 953.6 / tg 77.83`（7900XT `16.95 GiB`）、128k+DSpark `pp 748.1 / tg 60.50`（`18.00 GiB`）、256k 解锁 `235k pp 495.3 / tg 28.82`（`18.72 GiB`），三档大海捞针 100% 命中 | [阶段四报告](Inkling-2-Mini_Dual-AMD-Lab_阶段四_异构双卡Q8长文本深度优化实测报告_2026-11-24.md) |
| 阶段 5：Phase P0（Q4/Q8 零改码红利与 `slot-save`） | ✅ 已完成 | 零改码打通 `UD-Q4_K_M` 64k/128k/256k（`pp 1,755 / 1,425 / 670`、`tg 101.2 / 77.9 / 51.5 t/s`）与 `Q8_0` 64k（`pp 1,056 / tg 78.3`）；验证 128k `slot-save` 恢复 `157.5 s → 1.5~2.0 s` 与 `Q4 vs Q8` `KLD=0.00634` | [阶段五优化方案](Inkling-2-Mini_Dual-AMD-Lab_阶段五_异构双卡Q8与Q4长文本深度优化方案_2026-11-24.md)、[Phase P0 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五_PhaseP0实测与配置优化报告_2026-11-24.md) |
| 阶段 5 Plus：上游 v1.1.0 移植 × DFlash2 × 内核深度优化 ⭐ | ✅ 已完成 | `ade9e9c` 落地 `DFlash2`、`Opt-1B` 隐式掩码、`Opt-1C+` RDNA3 算子、`Opt-2B` `K8V4` KV（`KLD=0.006553`）、`Opt-1A` 全局注意力解耦、AMD `MMVQ n=8` 与 `--spec-draft-n-ubatch 64`：<br>- `Q8_0` 256k+DFlash2：`pp 657.1 / tg 46.78 t/s`（`+32.7% / +62.3%`），7900XT 仅 **`18.17 GiB`**，MI50 结温 **`80.0°C`**；128k `pp 884.4 / tg 62.98`；64k `pp 1,053.3 / tg 60.90`<br>- `UD-Q4_K_M` 256k+DFlash2：`pp 806.5 / tg 62.29 t/s`（`+20.4% / +21.1%`），64k/128k `pp 1,789 / 1,477`，6/6 档位 Needle 命中且 `≤ 19.0 GiB` | [阶段五 Plus 实施计划](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化升级实施计划_2026-11-27.md)、**[阶段五 Plus 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段五Plus_上游v1.1.0移植与DFlash2深度优化实测报告_2026-11-27.md)** |
| 原方案 D（7900 XT 单卡 + 投机，可选） | ⏳ 按需执行 | 按需完成纯单卡 7900 XT 正式评测与生产脚本固化 | 沿用 `build-hip-dual` |

---

## 一、Dual-AMD-Lab 主机硬件配置实测清单

| 项目 | 实测配置 |
| :--- | :--- |
| 操作系统 | Ubuntu 24.04.5 LTS，内核 6.8.0-147-generic x86_64 |
| CPU | AMD Ryzen 7 5700X（8C/16T，Zen 3，单 NUMA） |
| 系统内存 | 31 GiB DDR4（可用约 21 GiB），Swap 63 GiB |
| 磁盘 | LVM 根分区 936G，可用 532 GiB |
| GPU 0（ROCm0 / Vulkan1） | **AMD Instinct MI50 32GB**（Vega 20 / `gfx906`，60 CU，HBM2 1024 GB/s，显存 32,752 MiB） |
| GPU 1（ROCm1 / Vulkan0） | **Radeon RX 7900 XT 20GB**（Navi 31 RDNA3 / `gfx1100`，84 CU，GDDR6 ~800 GB/s，显存 20,464 MiB） |
| 双卡互联 | PCIe 4.0 x8 P2P 单向约 14.3 GB/s，无高速桥接 |
| ROCm | 6.3.3（/opt/rocm-6.3.3），amdgpu-dkms 驱动在位 |
| Vulkan | Mesa RADV 25.2.8，Vulkan 1.4，llvmpipe CPU 回退可用 |
| llama.cpp | <packages>/llama.cpp（master），已含 #32704（inkling2_loop 循环槽位缩放修复），本地已编译 build-hip（gfx906;gfx1100）与 build-vulkan |
| Python 环境 | miniconda3（base + envs/rocm_7900xt），modelscope CLI 1.37.0 已安装于 /home/user/miniconda3/bin/modelscope |
| 后台占用进程 | sd-server（MiniMax-H3-Image，约 15.8G@7900XT + 部分MI50）、ComfyUI main.py（约 17.6G@MI50）——测试前必须停止 |

### Inkling-2-Mini 架构要点（影响显存与速度的关键）
- 24 层解码器，中间 12 层（6~17）**循环执行 3 次**（权重共享），等效 48 层深度，等效激活约 5.4B。
- MoE：128 个路由专家，每 token 激活 8 个；专家权重占 94%。
- **混合注意力：24 层中仅 4 层全局注意力，其余 20 层为 1024 窗口滑动注意力（SWA）** → KV Cache 极小（32k 上下文 F16 KV ≈ 680 MiB，q8_0 ≈ 360 MiB）。
- 原生多模态（ViT 视觉塔，mmproj 单独文件）；上下文窗口最高 1M token。
- 官方权重为 NVFP4+MXFP8 混合精度（NVIDIA 专属格式），在 AMD 上应使用社区 GGUF 量化。
- 官方附带 MTP/DSpark 投机草稿头（`mtp.safetensors`，社区已转出 `dspark-Inkling-2-Mini-Q8_0.gguf`，0.37 GB）。

---

## 二、四方案定义与性能目标（SLO）

基准环境：4k~16k 上下文深度，greedy 或官方推荐采样（temp 1.0, top-p 1.0, top-k 0, min-p 0）。

| 方案 | 硬件与后端 | 模型量化 | 目标最大 Prefill (pp) | 目标最大 Generation (tg) | 显存红线 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **A**：7900 XT 单卡极限性能 | RX 7900 XT (20,464 MiB)，HIP + Vulkan 对照 | `UD-IQ4_XS` (14.65G) / `UD-Q4_K_M` (15.47G) | 基线 750~900 tok/s<br>冲刺 **1,700~2,100 tok/s** | 基线 40~45 tok/s<br>冲刺 **62~72 tok/s** | ≤ 18.5 GiB（零溢出） |
| **B**：MI50 32G 大显存高精度/长上下文 | MI50 (32,752 MiB)，HIP + Vulkan 对照 | `Q6_K` (23.0G)，64k~128k 上下文 | **380~580 tok/s** | **26~35 tok/s** | ≤ 29.5 GiB（全 HBM2 驻留） |
| **C**：异构双卡 Q8 极限探索 | MI50 + 7900 XT (52G)，HIP vs Vulkan × layer vs row/tensor split | `Q8_0` (25.91G) | Layer 450~680 tok/s<br>Row 150~300 tok/s | Layer 24~33 tok/s<br>Row 10~18 tok/s | 双卡按显存配比切分 |
| **D**：方案 A + DSpark 投机极速 | RX 7900 XT，HIP（DSpark + RDNA3 优化算子） | `UD-IQ4_XS`/`UD-Q4_K_M` + `dspark-Q8_0` (0.37G) | 基线 800~950 tok/s<br>冲刺 **1,800~2,200 tok/s** | 基线 55~68 tok/s<br>冲刺 **80~95 tok/s** | ≤ 19.0 GiB（-ub 512，q8_0 KV） |

### 依据说明
- 冲刺档参考同代 Navi 31 实测：7900 XTX 上 Makdok/llama.cpp-inkling2-amd（RDNA3 FP16 WMMA 加速 NVFP4 专家、3-head FA Tile、BF16 门控融合、GPU 端投机调度）实测 pp 2100~2600 tok/s、tg 78~103 tok/s；HF 讨论帖 #27 的 LexiEngine（Rust+Vulkan）在 7900 XTX 上 pp 2148~2245 tok/s、tg 81.7 tok/s（带草稿头）。7900 XT 规模为 XTX 的 83~85%（84/96 CU、800/960 GB/s），按比例折算得冲刺区间。
- 方案 B 受限于 Vega20 缺乏矩阵核与 kernel launch 延迟；方案 C 受限于 PCIe 14.3 GB/s 与跨代波前（Wave64 vs Wave32）木桶效应。

---

## 三、RX 7900 XT (20,464 MiB) 显存防溢出精算（方案 A / D）

**前提：必须先停止 sd-server 与 ComfyUI，释放全部显存。**

| 分项 | 方案 D（IQ4_XS + DSpark） | 方案 D（Q4_K_M 满血 + DSpark） |
| :--- | :--- | :--- |
| 主模型权重 | 14,990 MiB（UD-IQ4_XS） | 15,840 MiB（UD-Q4_K_M） |
| DSpark 草稿头 | 380 MiB | 380 MiB |
| 32k KV Cache | 360 MiB（`-ctk q8_0 -ctv q8_0`） | 360 MiB（`-ctk q8_0 -ctv q8_0`） |
| Compute Scratch | 850 MiB（锁定 `-ub 512`，比 1024 省约 900 MiB） | 850 MiB |
| ROCm/Vulkan 上下文 | 450 MiB | 450 MiB |
| **总峰值** | **≈ 17,030 MiB（83%）**，余量 3.4 GiB | **≈ 17,880 MiB（87%）**，余量 2.5 GiB |

关键控制项：`-ub 512`、`-ctk q8_0 -ctv q8_0`、测试期间不挂 mmproj（多模态验证时再挂 Q8_0 版 0.35G）。
稳健档余量足以直开 64k~128k 上下文；满血档建议先 32k 稳跑再逐步加深。

---

## 四、模型权重下载清单（全部走国内 ModelScope，主机直连）

统一存放：`Dual-AMD-Lab:/path/to/models/Inkling-2-Mini/`

### 仓库 1：unsloth/Inkling-2-Mini-GGUF —— 方案 A / D + 投机头 + 视觉
链接：<https://modelscope.cn/models/unsloth/Inkling-2-Mini-GGUF>
| 文件 | 大小 | 用途 |
| :--- | :--- | :--- |
| `Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file` | 14.65 GB | 方案 A/D 稳健主力（Top-1 ≈ 95.8%，下载后重命名为 `.gguf`） |
| `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file` | 15.47 GB | 方案 A/D 满血 4-bit（Top-1 ≈ 97.9%，下载后重命名为 `.gguf`） |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 0.37 GB | 方案 D 专用 DSpark 投机草稿头 |
| `mmproj-F16.gguf` | 0.60 GB | 官方视觉投影器（多模态验证用） |

### 仓库 2：bartowski/thinkingmachines_Inkling-2-Mini-GGUF —— 方案 B 高精度
链接：<https://modelscope.cn/models/bartowski/thinkingmachines_Inkling-2-Mini-GGUF>
| 文件 | 大小 | 用途 |
| :--- | :--- | :--- |
| `thinkingmachines_Inkling-2-Mini-Q6_K.gguf` | 23.00 GB | 方案 B：MI50 32GB 单卡高精度主力 |
| `mmproj-thinkingmachines_Inkling-2-Mini-Q8_0.gguf`（可选） | 0.32 GB | MI50 上多模态验证备用 |

### 仓库 3：ggml-org/Inkling-2-Mini-GGUF —— 方案 C 双卡 Q8
链接：<https://modelscope.cn/models/ggml-org/Inkling-2-Mini-GGUF>
| 文件 | 大小 | 用途 |
| :--- | :--- | :--- |
| `Inkling-2-Mini-Q8_0.gguf` | 25.91 GB | 方案 C：异构双卡 Q8 对比主力 |

### 主机直连下载命令示例
```bash
# 在 Dual-AMD-Lab 上直接执行（无需代理，国内直连）
MODELSCOPE=/home/user/miniconda3/bin/modelscope
DEST=/path/to/models/Inkling-2-Mini
mkdir -p $DEST

# 仓库 1：方案 A/D 主力 + DSpark + mmproj
$MODELSCOPE download --model unsloth/Inkling-2-Mini-GGUF \
  --include "Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file" \
             "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file" \
             "dspark-Inkling-2-Mini-Q8_0.gguf" \
             "mmproj-F16.gguf" \
  --local_dir $DEST/unsloth

# Mainline_Support 文件需重命名为 .gguf
mv $DEST/unsloth/Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file  $DEST/Inkling-2-Mini-UD-IQ4_XS.gguf
mv $DEST/unsloth/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file $DEST/Inkling-2-Mini-UD-Q4_K_M.gguf
mv $DEST/unsloth/dspark-Inkling-2-Mini-Q8_0.gguf $DEST/
mv $DEST/unsloth/mmproj-F16.gguf $DEST/

# 仓库 2：方案 B Q6_K
$MODELSCOPE download --model bartowski/thinkingmachines_Inkling-2-Mini-GGUF \
  --include "thinkingmachines_Inkling-2-Mini-Q6_K.gguf" \
  --local_dir $DEST/bartowski
mv $DEST/bartowski/thinkingmachines_Inkling-2-Mini-Q6_K.gguf $DEST/

# 仓库 3：方案 C Q8_0
$MODELSCOPE download --model ggml-org/Inkling-2-Mini-GGUF \
  --include "Inkling-2-Mini-Q8_0.gguf" \
  --local_dir $DEST/ggml-org
mv $DEST/ggml-org/Inkling-2-Mini-Q8_0.gguf $DEST/
```

> 备注：ModelScope 上暂未发现 AtomicChat 的 AD 系列量化与 Makdok 的 h6-lbf16 文件；方案 A/D 以 unsloth Mainline_Support（已适配主线 #32694 布局）为准。若后续需要 Makdok 满血定制文件，走第五节的中转链路。

---

## 五、国外依赖/工具中转策略（WhiteNight → Dual-AMD-Lab）

网络实测结论：
- 本机 `WhiteNight`（/home/user/sandbox 所在机器）直连 GitHub / HuggingFace 畅通，磁盘 817G 可用；
- 主机 `Dual-AMD-Lab` 访问 modelscope.cn 正常（HTTP 302 → 200），访问国外源受限；
- 本机 → 主机 SSH 通畅。

中转流程（以 RDNA3/双卡优化引擎为例，本地镜像已统一收纳于 `inkling-2-mini-deployment/src/`）：
```bash
# 1) 在本机 WhiteNight 上克隆海外仓库
cd /home/user/sandbox/inkling-2-mini-deployment/src
git clone --branch inkling2-amd https://github.com/Makdok/llama.cpp-inkling2-amd.git

# 2) 内网高速传输到 Dual-AMD-Lab
rsync -avzP /home/user/sandbox/inkling-2-mini-deployment/src/llama.cpp-inkling2-amd Dual-AMD-Lab:/home/user/Packages/

# 3) 若需要 HuggingFace 独占文件（如 AtomicChat AD 量化、Makdok h6-lbf16）：
cd /home/user/Download
hf download AtomicChat/Inkling-2-Mini-GGUF --include "Inkling-2-Mini-AD-IQ4_XS.gguf" --local-dir ./inkling-hf
hf download Makdok/Inkling-2-Mini-AMD-GGUF --include "Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf" --local-dir ./inkling-hf
rsync -avzP ./inkling-hf/ Dual-AMD-Lab:/path/to/models/Inkling-2-Mini/extra/
```

> 所有海外包（git 仓库、pip wheel、预编译二进制）一律先落本机 `/home/user/Download`，校验后再 rsync 到主机，主机全程不接触国外网络。

---

## 六、推理引擎构建（三套后端）

### 1. 主线 HIP（ROCm 6.3.3）+ DSpark 支持
- 目录：`<packages>/llama.cpp/build-hip`（已存在，含 #32704）
- 如需 DSpark 草稿支持，切换/合并分支：`git checkout -b inkling2-dspark origin/pwilkin/inkling2-dspark`（核心提交 `0a9105de4 llama : implement Inkling2 DSpark block drafting`）
- 编译：
```bash
cmake -B build-hip -G Ninja \
  -DGGML_HIP=ON -DAMDGPU_TARGETS="gfx906;gfx1100" \
  -DGGML_CUDA_FA=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build-hip -j16 llama-server llama-cli llama-bench
```

### 2. 主线 Vulkan（Mesa RADV 25.2.8）
- 目录：`<packages>/llama.cpp/build-vulkan`（已存在）
```bash
cmake -B build-vulkan -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
ninja -C build-vulkan -j16 llama-server llama-cli llama-bench
```
- 设备序号注意：Vulkan0 = RX 7900 XT，Vulkan1 = MI50（与 HIP 相反！）通过 `GGML_VK_VISIBLE_DEVICES` 控制。

### 3. RDNA3 专用优化引擎（llama.cpp-inkling2-amd）
- 来源：`https://github.com/Makdok/llama.cpp-inkling2-amd`（`inkling2-amd` 分支），经本机中转至 `<workspace>/src/llama.cpp-inkling2-amd`
- 加速原理（对标并接近讨论帖 #27 LexiEngine）：
  - RDNA3 (`gfx1100-gfx1103`) 专属 GPU 路径：FP16 WMMA 矩阵核加速 NVFP4 专家批点积；
  - GQA 3:1（24Q/8KV）定制 3-head FlashAttention Tile；
  - 144 个循环门控张量 F32→BF16 无损减半读取 + 算子融合（SITU 激活）；
  - DSpark 投机草稿 token 的 GPU 端选择与批量上传，消除 CPU 同步气泡；
  - 配套权重 `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf`（16.44G，需 HF 中转）。
- 编译：
```bash
cmake -B build-hip-gfx1100 -G Ninja \
  -DGGML_HIP=ON -DAMDGPU_TARGETS="gfx1100" \
  -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release
ninja -C build-hip-gfx1100 -j16 llama-server llama-cli llama-bench
```
- 参考性能（7900 XTX 实测）：pp 829→2103+ tok/s，tg 42→78 tok/s；带 DSpark 后 tg 94~103 tok/s。

---

## 七、四方案执行流水线

### 阶段 0：环境与显存清理
1. 温和停止后台进程：`sd-server`（PID 15551）与 ComfyUI `main.py`（PID 18416），确认可随时重启不影响用户其它业务；
2. 校验显存归零：读取 `/sys/class/drm/card*/device/mem_info_vram_used`；
3. `llama-cli --list-devices` 确认 ROCm0 (MI50 32,752 MiB) 与 ROCm1 (7900 XT 20,464 MiB) 全空闲。

### 阶段 1：方案 A —— RX 7900 XT 单卡
- 设备指定：`HIP_VISIBLE_DEVICES=1`（HIP）或 `GGML_VK_VISIBLE_DEVICES=0`（Vulkan）。
- 测试矩阵：
  1. 主线 HIP + `UD-IQ4_XS`；
  2. 主线 Vulkan + `UD-IQ4_XS`；
  3. inkling2-amd 引擎 + `UD-IQ4_XS` / `UD-Q4_K_M`（+ 可选中转的 h6-lbf16）。
- 代表命令：
```bash
HIP_VISIBLE_DEVICES=1 ./build-hip/bin/llama-server \
  -m /path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-IQ4_XS.gguf \
  -ngl 99 -fa 1 -c 32768 -b 2048 -ub 512 \
  -ctk q8_0 -ctv q8_0 --jinja --backend-sampling \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 0.0.0.0 --port 8080
```
- 记录 2k / 16k / 32k 上下文的 pp、tg、TTFT、VRAM 峰值。

### 阶段 2：方案 B —— MI50 32GB 单卡高精度长上下文
- 设备指定：`HIP_VISIBLE_DEVICES=0`（HIP）或 `GGML_VK_VISIBLE_DEVICES=1`（Vulkan）。
- 模型：`thinkingmachines_Inkling-2-Mini-Q6_K.gguf`（23.0G），上下文 65,536 起，视余量尝试 128k。
```bash
HIP_VISIBLE_DEVICES=0 ./build-hip/bin/llama-server \
  -m /path/to/models/Inkling-2-Mini/thinkingmachines_Inkling-2-Mini-Q6_K.gguf \
  -ngl 99 -fa 1 -c 65536 -b 2048 -ub 1024 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --host 0.0.0.0 --port 8081
```
- 对比 HIP vs Vulkan 在 HBM2 1TB/s 带宽下的表现；记录长文本 needle 检索正确率。

### 阶段 3：方案 C —— 异构双卡 Q8_0 全面对比
- 模型：`Inkling-2-Mini-Q8_0.gguf`（25.91G，跨双卡 52G 部署）。
- 2×2 正交矩阵（HIP 设备序：0=MI50, 1=7900XT；Vulkan 设备序相反）：
  1. HIP + Layer Split：`-sm layer -ts 32,20`
  2. HIP + Row/Tensor Split：`-sm row -ts 32,20`
  3. Vulkan + Layer Split：`-sm layer -ts 20,32`
  4. Vulkan + Row/Tensor Split：`-sm row -ts 20,32`
```bash
# HIP Layer Split 示例
./build-hip/bin/llama-server \
  -m /path/to/models/Inkling-2-Mini/Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -fa 1 -c 32768 -sm layer -ts 32,20 --jinja
```
- 观察点：PCIe 14.3 GB/s 瓶颈、跨代波前同步（Wave64 vs Wave32）、两卡显存均衡、是否触发 HIP 跨架构内核异常（异常时记录并转 Vulkan 结论）。
- 预期：Layer Split 可用但不超过单卡 MI50；Row/Tensor Split 大概率被 PCIe 拖垮，作为负样本记录。

### 阶段 4：方案 D —— 7900 XT + DSpark 投机极速冲刺
- 独占 7900 XT，挂载 `dspark-Inkling-2-Mini-Q8_0.gguf`（0.37G）。
```bash
HIP_VISIBLE_DEVICES=1 ./build-hip/bin/llama-server \
  -m /path/to/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -md /path/to/models/Inkling-2-Mini/dspark-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -ngld 99 -fa 1 -c 32768 -np 1 -b 2048 -ub 512 \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 512 \
  -ctk q8_0 -ctv q8_0 --backend-sampling --jinja \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":"high"}' \
  --host 0.0.0.0 --port 8082
```
- 变体：同参数换 inkling2-amd 引擎复测（若主线分支 DSpark 不兼容则以其自带 DSpark 管线为准）。
- 记录：短/中/长提示下的 pp、tg、平均每步接受 token 数（目标 2.5+）、VRAM 峰值（红线 19.0 GiB）。

---

## 八、统一评测指标与工具

- 基准工具：`llama-bench`（-p 512/4096/16384 -n 128/256 交叉）+ `llama-server` 实流压测；
- 每组记录：Prefill (pp tok/s)、Generation (tg tok/s)、TTFT (ms)、VRAM 峰值（`/sys/class/drm/card*/device/mem_info_vram_used` 采样 + nvtop 截图）、投机接受率（方案 D）；
- 所有测试单次运行、无并发业务，测试后恢复用户原有 sd-server/ComfyUI 服务；
- 采样遵循官方推荐：temp 1.0，top-p 1.0，top-k 0，min-p 0；`reasoning_effort` 通过 `chat_template_kwargs` 调节。

---

## 九、验收标准与交付物（2026-11-24 进度核验）

1. [x] 全部权重经 ModelScope 国内直连下载完成且大小校验通过（清单见第四节；另已离线生成 `lbf16-UD-Q4_K_M` 与 `lbf16-Q8_0` 两个 100% 无损 BF16 循环门控版本）；
2. [x] 三套引擎（主线 HIP / 主线 Vulkan / `llama.cpp-inkling2-amd` 含 `gfx1100`、`gfx906` 及双架构融合 `build-hip-dual`）编译通过，算子自检与融合数值验证全通过；
3. [x] 核心方案与长上下文实机数据采集与对比报告：**方案 A（阶段 1）✅、方案 B & B-Plus（阶段 2）✅、方案 C（阶段 3）✅、异构双卡 Q8 长文本 64k/128k/256k 深化（阶段 4）✅ 均已完成**；原方案 D（纯 7900 XT 单卡 + DSpark）⏳ 按需可选；
4. [ ] 方案 D 在 RX 7900 XT 20,464 MiB 显存内稳定运行（VRAM ≤ 19.0 GiB 零溢出），tg 达到 80~95+ tok/s 冲刺区间（⏳ 按需实测；注：阶段 3 双卡 `2-23` + `ROCm1` DSpark 已实测 `74.15~122.88 tok/s`）；
5. [x] 交付一键启动脚本（本地镜像位于 [scripts/production/](../scripts/production/)）：
   - [x] 长文本高精度模式（MI50 单卡）：`inkling2-mi50-q4km-64k.sh`、`inkling2-mi50-q4km-128k.sh`（及早期 `inkling2-mi50-q6k-64k.sh`）
   - [x] 异构双卡 `Q8_0` + DSpark 全档位主力模式：`inkling2-dual-q8-64k.sh`、`inkling2-dual-q8-128k.sh`（混合 Q8 KV, `18.00 GiB`）、`inkling2-dual-q8-256k.sh`（混合 Q8 KV, `18.72 GiB`）
   - [ ] 日常单卡极速模式（原方案 D）：⏳ 按需固化
6. [ ] 测试全部收官后按需恢复 `sd-server` 与 `ComfyUI` 原状（注：阶段 1~4 每轮测试结束后均已确认双卡显存归零、无残留推理进程）。

> **实测修正说明（已覆盖原计划早期假设）**：
> - **KV 量化演进**：阶段 1~3 早期 `inkling2-amd` 的 Far-Mode 仅支持 `F16/BF16` KV；阶段 4（`a0ed9fc`）补齐原生 `Q8_0` KV 零临时缓冲内核；**阶段 5 Plus（`ade9e9c`）进一步落地原生 `K8V4`（`INKLING2_GLOBAL_KV_Q8=k8v4`，`Mean KLD=0.006553`）、`Opt-1A` 全局注意力解耦、`Opt-1B` 隐式因果掩码、`DFlash2`（`--spec-draft-n-ubatch 64`）与 AMD `MMVQ n=8`**，全线解锁 64k/128k/256k 双卡投机生产部署（`Q8_0 256k` 仅 `18.17 GiB`、`46.78 t/s`）；非投机主模型仍**严禁开启 `--backend-sampling`**。
> - **异构双卡突破**：原计划预期方案 C 速度不会超过单卡 MI50；阶段 3~4 范式 IV（`INKLING2_FAST_DEV_LAYERS`）+ `ROCm1` 零拷贝 DSpark + 混合 `Q8_0` KV 彻底突破 PCIe 木桶效应，双卡 `Q8_0` 实测较单卡 MI50 提速 **`2.1× ~ 2.5×`**。

---

## 十、风险与注意事项（避坑清单）

1. **权重布局不兼容**：旧 PR #32695 布局的 GGUF 不能与新引擎混用（#32704 修复前二、三轮循环会丢失 NVFP4 缩放产生乱码，ppl 飙到 ~130）。务必使用 `Mainline_Support` 目录文件并重命名为 `.gguf`。
2. **设备序号陷阱**：HIP 下 0=MI50、1=7900XT；Vulkan 下 0=7900XT、1=MI50。切换后端时必须同步改 `HIP_VISIBLE_DEVICES` / `GGML_VK_VISIBLE_DEVICES`。
3. **异构双卡 HIP 风险**：gfx906（Wave64）+ gfx1100（Wave32）跨架构 tensor split 易触发底层内核异常；先 layer 后 row，异常即记录并回退 Vulkan。
4. **显存溢出即性能悬崖**：7900 XT 上任何超过 ~20.3G 的配置都会 Silent Spill 到系统内存（PCIe 14 GB/s），tg 会从 80 掉到 20 以下。始终留 ≥1.5 GiB 净空。
5. **后台业务干扰**：sd-server / ComfyUI 常驻占用两卡显存，必须在测试窗口内停止，测试后恢复。
6. **循环层死循环保护**：Inkling-2-Mini 复杂调试任务可能陷入重复推理，业务层设 `max_tokens`（如 4096）兜底。
7. **DSpark 适配**：主线 dspark 分支（pwilkin/inkling2-dspark，0a9105de4）尚未并入 master；若合并构建失败，改用 Unsloth 预编译版（b12588-mix-c0c3de8，经本机中转）或 inkling2-amd 自带 DSpark 管线。
8. **长上下文兜底**：MI50 上 64k F16 KV 约 1.4G，128k 约 2.8G，均在 32G 内；但注意 -ub 1024 的 scratch 增长，必要时降 -ub 512。
9. **多模态**：mmproj 与 DSpark 同时挂载时注意额外 ~1G 显存；推理主线测试建议纯文本，多模态单独验证轮次进行。

---

## 附录 A：ModelScope 下载源汇总

| 方案 | ModelScope 仓库 | 关键文件 |
| :--- | :--- | :--- |
| A / D | https://modelscope.cn/models/unsloth/Inkling-2-Mini-GGUF | Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file (14.65G)<br>Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file (15.47G)<br>dspark-Inkling-2-Mini-Q8_0.gguf (0.37G)<br>mmproj-F16.gguf (0.60G) |
| B | https://modelscope.cn/models/bartowski/thinkingmachines_Inkling-2-Mini-GGUF | thinkingmachines_Inkling-2-Mini-Q6_K.gguf (23.00G)<br>mmproj-...-Q8_0.gguf (0.32G，可选) |
| C | https://modelscope.cn/models/ggml-org/Inkling-2-Mini-GGUF | Inkling-2-Mini-Q8_0.gguf (25.91G) |

## 附录 B：海外中转源汇总（经 WhiteNight:/home/user/Download）

| 内容 | 来源 | 用途 |
| :--- | :--- | :--- |
| llama.cpp-inkling2-amd（inkling2-amd 分支） | https://github.com/Makdok/llama.cpp-inkling2-amd | RDNA3 专用优化引擎 |
| Inkling-2-Mini-h6-lbf16-UD-Q4_K_M.gguf (16.44G) | https://huggingface.co/Makdok/Inkling-2-Mini-AMD-GGUF | 配合优化引擎的满血定制权重（可选） |
| Unsloth llama.cpp 预编译（如需） | https://github.com/unslothai/llama.cpp/releases | DSpark 备用引擎（主线合并失败时） |
| AtomicChat AD 系列量化（如需） | https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF | 备选 4-bit/6-bit 量化对照 |
