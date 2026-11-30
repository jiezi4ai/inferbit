# llama.cpp 编译与使用指南（Dual-AMD-Lab 主机 · MI50 + 7900 XT）

> - 文档更新日期：2026-11-28（同步阶段六 Plus `49be92a` 0 警告双架构构建、Stream-K 空块早退守卫、`NativeFP4-Q8` 混合权重与双卡功耗甜点状态）
> - 主线源码位置：`<packages>/llama.cpp`（commit `e300919cc`，version 1.0.0-dev），产出 `build-hip` 与 `build-vulkan`
> - **Inkling-2-Mini 定制引擎位置**：`<workspace>/src/llama.cpp-inkling2-amd`（本地 Git 源仓库 [src/llama.cpp-inkling2-amd](../src/llama.cpp-inkling2-amd)，分支 `inkling2-amd`，最新提交 **`49be92a`**），已验证产出 `build-hip-gfx1100`、`build-hip-mi50` 及**推荐统一的异构双卡双架构构建 `build-hip-dual`（`gfx906;gfx1100`，0 编译警告，双卡 `FLASH_ATTN_EXT_BANDED` `130/130` + `MUL_MAT_ID` `1380/1380` 算子自检全通过）**
> - 本指南所有命令与排障步骤均在本机实际执行验证通过

---

## 1. 环境速查

| 项目 | 内容 |
| :--- | :--- |
| 主机 | Dual-AMD-Lab（hostname `lab-host`，SSH 别名 `Dual-AMD-Lab`） |
| 系统 | Ubuntu 24.04.5 LTS，内核 6.8.0-147-generic |
| CPU | AMD Ryzen 7 5700X（8C16T） |
| 内存 | 32 GB（另有 64 GB swap） |
| GPU 0 | AMD Instinct MI50 32GB（`gfx906`，BDF `0c:00.0`，HBM2） |
| GPU 1 | AMD Radeon RX 7900 XT 20GB（`gfx1100`，BDF `0f:00.0`，GDDR6） |
| ROCm | 6.3.3（`/opt/rocm` → `/opt/rocm-6.3.3`），amdgpu DKMS 驱动 6.10.5 |
| Vulkan 驱动 | Mesa RADV 25.2.8（两张卡均为 Vulkan 1.4.318 设备） |
| Vulkan SDK | LunarG 1.4.357.1：`/home/user/vulkan/1.4.357.1/x86_64` |
| 编译工具 | cmake 4.3（`/usr/local/bin/cmake`）、ninja、gcc/g++ 13.3.0 |
| HIP 编译器 | `/opt/rocm/lib/llvm/bin/clang++`（LLVM 18） |

---

## 2. 后端选型：HIP 还是 Vulkan？

| 维度 | HIP（build-hip） | Vulkan（build-vulkan） |
| :--- | :--- | :--- |
| 性能 | **最高**：gfx906 用 MFMA、gfx1100 用 WMMA 硬件矩阵单元，另有 hipBLAS 加速 | 较低（通常为 HIP 的 60%~90%，视算子而定） |
| 双卡同进程 | ✅ 支持按显存比例分层 | ✅ 支持 |
| 与 ROCm 耦合 | 强（绑定 /opt/rocm 版本与 GPU target） | **完全解耦**（只依赖 Mesa RADV） |
| 适用场景 | 日常主力推理 | 未来 ROCm 升级后的兜底、ROCm 故障对照、跨架构保险通道 |
| MI50 前景 | 依赖 ROCm 6.3.x（gfx906 在 ROCm≥7 官方已移除，**勿整机升级**） | RADV 持续支持 Vega20，无退役风险 |

**结论**：日常用 HIP 版；Vulkan 版作为独立于 ROCm 生命周期的保险通道保留。

---

## 3. 编译 HIP 后端（推荐主用）

### 3.1 前置条件

- ROCm 6.3.3 已安装且 `rocminfo` 可见两张卡（`gfx906` / `gfx1100`）；
- 用户属于 `video`、`render` 组（user 已配置）；
- **宿主 C/C++ 编译器必须用系统 gcc/g++**（`cc` / `c++`），不要把 ROCm 自带 clang++ 用作 `CMAKE_CXX_COMPILER`（原因见 FAQ-1）。

### 3.2 配置与构建

```bash
cd <packages>/llama.cpp

cmake -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13' \
  -DAMDGPU_TARGETS='gfx906;gfx1100' \
  -DGPU_TARGETS='gfx906;gfx1100' \
  -DGGML_HIP_GRAPHS=ON

cmake --build build-hip -j 12
```

本机实测（8 核 5700X，`-j 12`）：586 个目标约 13 分钟编译完成。

### 3.3 关键参数说明

| 参数 | 说明 |
| :--- | :--- |
| `CMAKE_HIP_COMPILER` | HIP 语言专用编译器，指向 ROCm 的 clang++（LLVM 18）。CMake 会自动为每个 `.cu` 源文件按 `GPU_TARGETS` 生成各架构机器码 |
| `CMAKE_HIP_FLAGS='--gcc-install-dir=...'` | 告知 ROCm clang 使用系统 gcc 13 工具链链接宿主侧代码。**缺此条可能报 `unable to find library -lstdc++`，也可能在 clang 自动选中 GCC 14 而系统未装 `libstdc++-14-dev` 时报 `cmath: file not found`**（2026-11-30 复验实测） |
| `AMDGPU_TARGETS` / `GPU_TARGETS` | 两个变量都写、值用分号分隔。漏写任一可能导致只编译单架构 fatbin，另一张卡运行时报错或走 JIT |
| `GGML_HIP_GRAPHS=ON` | 启用 HIP Graph 捕获，消除逐 kernel 启动开销（默认即 ON，显式写出便于阅读） |
| 编译产物 | `build-hip/bin/`：`llama-cli`、`llama-server`、`llama-bench`、`test-backend-ops` 等全套工具；`libggml-hip.so` 双架构 fatbin（gfx906 + gfx1100 各一份 kernel） |

> 配置成功的标志输出：`-- HIP and hipBLAS found`、`FlashAttention K-V type combinations: f16-f16;q4_0-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3`、`-- Including HIP backend`。
> 编译期出现的 `loop not unrolled` 警告无害（见 FAQ-4）。

---

## 4. 编译 Vulkan 后端

### 4.1 前置条件

- 本机有三套 Vulkan 头文件，**只有 LunarG SDK 是完整的**：
  - ✅ `/home/user/vulkan/1.4.357.1/x86_64/include`（1.4.357，含 `vk_video/av1std` 等全部头文件）
  - ❌ `/usr/include`（1.3.275，系统包，缺新视频扩展头）
  - ❌ `/usr/local/include/vulkan`（1.4.350 残缺安装，无 `vk_video` 目录，**且编译器默认优先搜索它**，是构建失败的头号元凶）
- SDK 的 `libvulkan.so` **不在 `lib/` 根目录**，而在 `lib/VulkanLoader/lib/` 子目录；
- `CMAKE_PREFIX_PATH` 指向 SDK 可让 CMake 找到其新版 `glslc`，从而解锁 `GL_NV_cooperative_matrix2`、`GL_EXT_bfloat16` 等加速扩展的编译期探测。

### 4.2 配置与构建

```bash
cd <packages>/llama.cpp

cmake -B build-vulkan -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DCMAKE_PREFIX_PATH=/home/user/vulkan/1.4.357.1/x86_64 \
  -DVulkan_INCLUDE_DIR=/home/user/vulkan/1.4.357.1/x86_64/include \
  -DVulkan_LIBRARY=/home/user/vulkan/1.4.357.1/x86_64/lib/VulkanLoader/lib/libvulkan.so

cmake --build build-vulkan -j 12
```

本机实测：773 个目标约 12 分钟编译完成。

### 4.3 关键说明

- 配置成功的标志输出：`Found Vulkan: ... (found version "1.4.357") found components: glslc glslangValidator`，以及 `GL_KHR_cooperative_matrix supported by glslc`、`GL_NV_cooperative_matrix2 supported by glslc` 等多条扩展探测通过；
- 构建过程先编译 `vulkan-shaders-gen` 工具，再批量生成约 160 组 SPIR-V 计算着色器并嵌入 C++ 源码，属正常流程；期间的 `Expected depfile does not exist` 警告无害；
- `libggml-vulkan.so` 通过 RPATH 链接到 SDK loader（`libvulkan.so.1 → VulkanLoader/lib`），运行时经系统 ICD（`/usr/share/vulkan/icd.d`）发现 RADV 驱动驱动两张卡。**注意：`/home/user/vulkan/1.4.357.1` 目录不可移动/删除**，否则 Vulkan 版二进制无法运行。

---

## 5. 编译后验证（标准三步）

### 5.1 设备枚举

```bash
<packages>/llama.cpp/build-hip/bin/llama-cli --list-devices
# 期望输出：
#   ROCm0: AMD Instinct MI50/MI60 (32752 MiB, ...)
#   ROCm1: Radeon RX 7900 XT (20464 MiB, ...)

<packages>/llama.cpp/build-vulkan/bin/llama-cli --list-devices
# 期望输出：
#   Vulkan0: Radeon RX 7900 XT (RADV NAVI31) (20464 MiB, ...)
#   Vulkan1: AMD Instinct MI50/MI60 (RADV VEGA20) (32752 MiB, ...)
```

> ⚠️ **两个后端的设备编号不同**：HIP 版 MI50 在前，Vulkan 版 7900 XT 在前。务必先 `--list-devices` 确认再用编号。输出中的 free 值为实时可用显存（sd-server 等常驻服务占用时会相应减少）。

### 5.2 算子正确性（无需模型文件）

```bash
# HIP 后端：双卡各跑一遍（本机基线：各 2724/2724 通过）
build-hip/bin/test-backend-ops -b ROCm0 -o MUL_MAT
build-hip/bin/test-backend-ops -b ROCm1 -o MUL_MAT

# Vulkan 后端：双卡各跑一遍（本机基线：各 2636/2636 通过）
build-vulkan/bin/test-backend-ops -b Vulkan0 -o MUL_MAT
build-vulkan/bin/test-backend-ops -b Vulkan1 -o MUL_MAT
```

> HIP 与 Vulkan 的测试数量差异（2724 vs 2636）是因为 Vulkan 后端尚不支持 FP8 等少量类型组合，属正常现象。

### 5.3 链接检查

```bash
ldd build-hip/bin/libggml-hip.so | grep -iE 'hip|hsa'
#   期望全部指向 /opt/rocm-6.3.3/lib（libamdhip64.so.6、libhipblas.so.2、libhipblaslt.so.0）

ldd build-vulkan/bin/libggml-vulkan.so | grep vulkan
#   期望 libvulkan.so.1 => /home/user/vulkan/1.4.357.1/x86_64/lib/VulkanLoader/lib/libvulkan.so.1
```

---

## 6. 日常使用

### 6.1 设备编号映射表

| 物理卡 | PCI BDF | HIP 编号 | Vulkan 编号 |
| :--- | :--- | :--- | :--- |
| MI50 32GB | `0c:00.0` | `ROCm0` | `Vulkan1` |
| RX 7900 XT 20GB | `0f:00.0` | `ROCm1` | `Vulkan0` |

### 6.2 常用启动示例

```bash
# ── 单卡全量 offload（7900 XT，HIP 版）──
build-hip/bin/llama-cli -m /path/to/model.gguf -ngl 99 -fa -t 8

# ── 双卡按显存比例分层（32G : 20G）──
build-hip/bin/llama-cli -m /path/to/model.gguf -ngl 99 -ts 32,20 -fa

# ── 环境变量隔离到单卡 ──
HIP_VISIBLE_DEVICES=1 build-hip/bin/llama-cli -m model.gguf -ngl 99   # 只见 7900 XT
ROCR_VISIBLE_DEVICES=0 build-hip/bin/llama-cli -m model.gguf -ngl 99 # 只见 MI50
GGML_VK_VISIBLE_DEVICES=0 build-vulkan/bin/llama-cli -m model.gguf -ngl 99  # Vulkan 版只用 7900 XT

# ── 服务化（OpenAI 兼容 API）──
build-hip/bin/llama-server --host 0.0.0.0 --port 8080 \
  -m /path/to/model.gguf -ngl 99 -ts 32,20 -fa

# ── 双后端性能对比 ──
build-hip/bin/llama-bench     -m /path/to/model.gguf -ngl 99
build-vulkan/bin/llama-bench  -m /path/to/model.gguf -ngl 99
```

常用 flag 速记：`-ngl 99`（全部层进 GPU）、`-fa`（FlashAttention）、`-ts 32,20`（双卡切分层比例）、`-sm layer|row`（切分模式）、`--device ROCm1`（指定主设备）。
> llama.cpp 版本迭代较快，个别 flag 名称可能微调，以 `llama-cli --help` 实际输出为准。

### 6.3 与常驻服务共存的显存预算

sd-server 常驻占用后（以 2026-11-22 观测为准）：MI50 约 15 GB 空闲、7900 XT 约 4~5 GB 空闲。跑大模型前先 `--list-devices` 看 free 值；显存不足时可临时停掉 sd-server 或用 `-ngl` 控制 offload 层数。

---

## 7. 更新与重编译

```bash
cd <packages>/llama.cpp && git pull

# 增量编译（日常更新，几分钟即可）
cmake --build build-hip -j 12
cmake --build build-vulkan -j 12

# 若 CMake 报缓存失效 / 上游改了构建结构：重新执行 §3.2 / §4.2 的 cmake 配置命令再 build
# 若更换 ROCm 版本或修改 GPU_TARGETS：必须删目录全量重建
rm -rf build-hip && cmake -B build-hip ...   # 再执行完整配置+构建
```

建议安装 `ccache`（`sudo apt install ccache`）加速重复编译；装好后无需改命令，CMake 自动探测。

---

## 8. 注意事项

1. **宿主编译器选择**：ROCm 的 clang++ 只能当 HIP 编译器（`CMAKE_HIP_COMPILER`），不能当宿主 C/C++ 编译器（FAQ-1）。
2. **双 target 必须写全**：`gfx906;gfx1100` 缺一不可，且 `AMDGPU_TARGETS` 与 `GPU_TARGETS` 两个变量都要设置。
3. **不要升级系统 ROCm**：gfx906 在 ROCm 7+ 已被官方移除，本机 HIP 栈以 6.3.3 为长期基准；想尝鲜请用容器或在 Vulkan 版验证。
4. **SDK 目录不可移动**：Vulkan 版二进制 RPATH 指向 `/home/user/vulkan/1.4.357.1`。
5. **编译资源**：32 GB 内存的主机上 `-j 12` 已接近上限（尤其与 sd-server 同时运行时，峰值可用内存一度低于 1 GB）；必要时降至 `-j 8`。
6. **一次只跑一个全量构建**：两个 build 目录同时 `-j 12` 会令 16 线程 CPU 严重过载（本机实测 load 一度达 24）。
7. **运行方式**：直接用绝对路径运行各 `bin/` 下二进制即可（自带 RPATH），无需 source 任何环境；也可将 `build-hip/bin` 加入 PATH。

---

## 9. 常见问题（FAQ）

### FAQ-1：`ld.lld: error: unable to find library -lstdc++`

- **场景**：把 `/opt/rocm/lib/llvm/bin/clang++` 设为 `CMAKE_CXX_COMPILER` 后，CMake 编译器自检失败。
- **原因**：ROCm 自带 clang 默认搜索路径不含系统 gcc 工具链的 `libstdc++`，作为宿主编译器无法链接普通 C++ 程序。
- **解决**：宿主 C/C++ 用系统 `cc`/`c++`；HIP 编译器通过 `-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++` 与 `-DCMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13'` 单独指定（即 §3.2 的标准命令）。

### FAQ-2：`fatal error: vk_video/vulkan_video_codec_av1std.h: No such file or directory`

- **场景**：Vulkan 后端编译 `ggml-vulkan.cpp` 等文件时报错。
- **原因**：编译器默认优先搜索 `/usr/local/include`，而该目录是一套**残缺**的 Vulkan 1.4.350 头（无 `vk_video/` 子目录）；系统 `/usr/include` 的 1.3.275 也缺该头。
- **解决**：按 §4.2 显式指定 LunarG SDK 的完整头文件与库路径，勿依赖系统默认搜索。

### FAQ-3：`ninja: error: '...libvulkan.so' ... missing and no known rule to make it`

- **场景**：CMake 配置显示成功（探测到版本号），但 ninja 构建一开始就报库文件缺失。
- **原因**：LunarG SDK 的 `libvulkan.so` 实际位于 `lib/VulkanLoader/lib/`，`lib/` 根目录下并没有；CMake 的版本探测来自头文件/组件描述，被"骗过"。
- **解决**：`-DVulkan_LIBRARY=/home/user/vulkan/1.4.357.1/x86_64/lib/VulkanLoader/lib/libvulkan.so`。

### FAQ-4：编译时大量 `loop not unrolled ... [-Wpass-failed=transform-warning]` 警告

- **来源**：`lightning-indexer.cu` 等 kernel 中 `#pragma unroll` 在部分架构上无法完全展开。
- **影响**：无。纯优化器提示，产物功能与正确性不受影响（已通过 test-backend-ops 全量验证）。

### FAQ-5：构建期 `UI: HF download failed` / `SSL connect error` 警告

- **原因**：构建时尝试联网下载内嵌 WebUI 资源失败（本机网络对 HF 的 TLS 异常）。
- **影响**：仅 `llama-server` 无内嵌网页 UI，API 与推理功能完全正常。
- **可选解决**：手动从 llama.cpp release 下载 `dist.tar.gz` 解压到 `ui/apps/chat/dist` 后重编；或无视之。

### FAQ-6：`Warning: ccache not found`

- **影响**：无，仅提示。
- **可选**：`sudo apt install ccache` 后重新配置构建，增量重编提速明显。

### FAQ-7：`CMake Warning: Expected depfile does not exist ... .comp.cpp.d`

- **场景**：Vulkan 着色器生成阶段（`flash_attn_cm2.comp`、`mul_mmq.comp` 等）。
- **影响**：无，属生成器与 ninja 的 depfile 时序差异，不影响产物。

### FAQ-8：设备编号与预期不符 / 选错卡

- **原因**：HIP 与 Vulkan 两后端枚举顺序不同（§6.1）。
- **解决**：启动前 `--list-devices`；或用 `--device ROCm1` / 环境变量（`HIP_VISIBLE_DEVICES`、`ROCR_VISIBLE_DEVICES`、`GGML_VK_VISIBLE_DEVICES`）锁定。

### FAQ-9：如何快速验证某张卡"算得对不对"？

- `test-backend-ops -b <设备> -o MUL_MAT`（与 CPU 后端逐一比对结果）。本机基线见 §5.2；若未来驱动/ROCm 更新后数字大幅下降或出现 FAIL，即为回归信号。

### FAQ-10：未来 ROCm 10 / 换新卡后这套构建怎么办？

- HIP 构建与 `/opt/rocm` 版本强绑定：更换 ROCm 或 GPU 后 `rm -rf build-hip` 按新 target 重新配置编译；
- MI50 若失去新版 ROCm 支持，Vulkan 版（RADV 驱动）仍可继续双卡推理，这是保留 Vulkan 构建的核心价值；
- 亦可用容器（如 ROCm 10 镜像挂载单卡 `/dev/dri`）承载新栈，宿主机保持 6.3.3 不动。

---

## 10. 附录：本机关键路径速查

```
主线源码       <packages>/llama.cpp
  ├ HIP 构建   <packages>/llama.cpp/build-hip      （bin/llama-cli, llama-server, llama-bench, test-backend-ops …）
  └ Vulkan     <packages>/llama.cpp/build-vulkan   （同上全套）
定制源码       <workspace>/src/llama.cpp-inkling2-amd   （分支 inkling2-amd @ ade9e9c，含阶段五 Plus：DFlash2 / Opt-1A / Opt-1B / Opt-1C+ / K8V4 & Q4_0 KV / AMD MMVQ n=8）
  ├ 双卡融合   …/build-hip-dual     （推荐统一入口：gfx906;gfx1100，0 警告，双卡 FLASH_ATTN_EXT_BANDED 121/121 & MUL_MAT_ID 1187/1187 通过）
  ├ 7900XT 专  …/build-hip-gfx1100  （阶段 1 方案 A 单架构构建，须配 HIP_VISIBLE_DEVICES=1）
  └ MI50 专用  …/build-hip-mi50     （阶段 2-Plus MI50 单架构构建，须配 HIP_VISIBLE_DEVICES=0）
生产脚本       ./scripts/production/inkling2-*.sh             （与工作区 scripts/production/ 同步，默认 DRAFTER=dflash2 & --spec-draft-n-ubatch 64）
ROCm 6.3.3     /opt/rocm → /opt/rocm-6.3.3
HIP 编译器      /opt/rocm/lib/llvm/bin/clang++
Vulkan SDK     /home/user/vulkan/1.4.357.1/x86_64
  ├ include    …/x86_64/include            （完整头文件，含 vk_video）
  └ loader     …/x86_64/lib/VulkanLoader/lib/libvulkan.so
模型目录       /path/to/models/Inkling-2-Mini -> /path/to/models/VLM/Inkling-2-Mini
同类构建参考    /home/user/Packages/stable-diffusion.cpp/build-rocm （同套 HIP 编译配置思路）
GPU 监控       /opt/rocm/bin/rocm-smi ；vulkaninfo --summary
```
