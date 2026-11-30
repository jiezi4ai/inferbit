# Dual-AMD-Lab 主机 Inkling-2-Mini 部署与优化实战报告（阶段 2：方案 B —— MI50 32GB 单卡高精度长上下文）

> - **报告日期**：2026-11-23（测试窗口：2026-11-22 21:34 ~ 2026-11-23 08:10，跨主机一次重启）
> - **目标主机**：`Dual-AMD-Lab`（hostname: `lab-host`，Ubuntu 24.04.5 LTS，ROCm 6.3.3，Mesa RADV 25.2.8）
> - **测试硬件**：GPU 0 —— **AMD Instinct MI50 32GB**（Vega 20 / `gfx906`，60 CU，HBM2 1024 GB/s，32,752 MiB VRAM）
> - **目标模型**：`thinkingmachines_Inkling-2-Mini-Q6_K.gguf`（23.00 GiB，`inkling2_loop`，bartowski 量化）
> - **关联计划**：[Inkling-2-Mini-Dual-AMD-Lab-部署与四方案优化实施计划.md](Inkling-2-Mini-Dual-AMD-Lab-部署与四方案优化实施计划.md)（第七节 阶段 2）
> - **上一阶段**：[阶段 0 & 1（方案 A：7900 XT 单卡）报告](Inkling-2-Mini_Dual-AMD-Lab_阶段一_方案A单卡性能评测与优化报告_2026-11-22.md)（2026-11-22）
> - **后续演进注（2026-11-24 更新）**：本报告记录的是**主线未优化引擎 + `Q6_K`（23.0 GiB）** 的初版方案 B 基线。后续已通过 **MI50 `gfx906` 性能冲刺与长上下文深度优化（阶段 I~III）** 完成全面升级（切换 `lbf16-UD-Q4_K_M` + 13 类融合算子 + Tile Far-Mode + 动态位置 Far-Decode + 原生 `GQA=3`），成功将 MI50 推至 `pp2048 645.4 / tg128 44.0 tok/s`，**彻底攻克 128k OOM 限制**（64k 实流 `pp 385.8 / tg 30.55` @ `18.38 GiB`，128k 实流 `pp 306.9~332.5 / tg 26.79` @ `21.15 GiB`，64k & 100k Needle 双命中），详见 [MI50 复核与长上下文深度优化方案](Inkling-2-Mini_MI50_UD-Q4_K_M_中期报告复核与长上下文深度优化方案_2026-11-23.md)；此外，高精度长上下文主力已在阶段三升级为 [方案 C 异构双卡 `Q8_0` + DSpark](Inkling-2-Mini_Dual-AMD-Lab_阶段三_方案C异构双卡多切分范式与Q8极限优化报告_2026-11-23.md)（64k 实流 `pp 944.5 / tg 70.32 tok/s`）。

---

## 一、执行摘要

| 维度 | 结论 |
| :--- | :--- |
| **后端胜负** | MI50 上 **主线 HIP 全面优于主线 Vulkan**（pp 快 12~26%、tg 快 6.7%）——与方案 A 在 7900 XT 上「Vulkan 反超 HIP」完全相反 |
| **Prefill (pp)** | HIP：2k **365** / 16k **321** / 64k **174** tok/s（实流）；bench pp2048 **414**、pp16k **281** tok/s，落在 SLO 380~580 的中短程段，长程低于下限 |
| **Generation (tg)** | HIP tg128 **26.71 tok/s**，SLO（26~35）下沿达标；64k 深度衰减至 19.5 |
| **长上下文** | **64k 实用上限达成**（双后端零溢出）；**128k 双后端失败**（HIP 硬性 OOM / Vulkan 静默 CPU 回退），确定性负样本 |
| **64k needle 检索** | ✅ **通过**：64,108 token 上下文 50% 深度埋针，HIP 后端精确输出 `ZEPHYR-7749-月桂叶` |
| **显存** | bench 峰值 25.4 GiB；**64k 满载峰值 31.53 GiB（96.1%）**，越过计划 29.5 GiB 保守红线但零溢出，强制 `-ub 512` |
| **交付物** | 方案 B 一键启动脚本：`Dual-AMD-Lab:./scripts/production/inkling2-mi50-q6k-64k.sh` |

---

## 二、llama-bench 标准基准（`-ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,16384 -n 128 -r 2`）

| 后端 | pp512 | pp2048 | pp4096 | pp16384 | tg128 | bench 峰值 VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **主线 HIP**（gfx906，`build-hip`） | **463.54 ± 2.79** | **414.41 ± 0.46** | **392.09 ± 0.18** | **281.42 ± 8.69** | **26.71 ± 0.02** | 26,001 MiB（25.4 GiB） |
| 主线 Vulkan（RADV VEGA20，`build-vulkan`） | 402.69 ± 3.17 | 337.47 ± 6.72 | 285.12 ± 7.43 | 222.48 ± 1.09 | 25.04 ± 0.09 | 25,807 MiB（25.2 GiB） |

- Vulkan 设备枚举报 `matrix cores: none`（VEGA20 无 WMMA/矩阵核支持）→ 无 coopmat 加速路径，HIP 在 MI50 上一致性占优；
- 该结论与方案 A（7900 XT，RDNA3）相反：彼处 Vulkan 借 `KHR_coopmat` 反超 HIP 19~28%。**「后端最优解随 GPU 架构翻转」是本阶段最重要的工程发现之一。**

---

## 三、llama-server 实流压测（`-c 65536 -np 1 -b 2048 -ub 512`，官方采样，裸 `/completion` 端点）

| 深度（实际 prompt tokens） | HIP pp / TTFT / tg | Vulkan pp / TTFT / tg |
| :--- | :--- | :--- |
| ~2k（2,110） | **365.37** / 5,774.9ms / **26.45** | 304.07 / 6,939.2ms / 24.08 |
| ~16k（16,096） | **321.05** / 50,135.8ms / **25.05** | 272.84 / 58,994.0ms / 22.62 |
| ~64k（64,019） | **173.73** / 368,490.1ms / **19.54** | 150.01 / 426,762.9ms / 18.26 |

**64k 满载 VRAM 峰值对比：**

| 后端 | 峰值 | 占 32,752 MiB 总量 | 余量 |
| :--- | ---: | ---: | ---: |
| HIP | 32,290.6 MiB（31.53 GiB） | 96.1% | 461 MiB |
| Vulkan | 32,505.0 MiB（31.74 GiB） | 99.2% | 247 MiB |

> 显存构成：模型 23.0 GiB + 64k F16 KV ≈1.4 GiB + **ctx 线性增长的稠密相对偏置 compute buffer ≈6.3 GiB**（64k）+ ROCm/RADV 上下文。该 buffer 是越过 29.5 GiB 红线的元凶，也是 128k 失败的直接原因（见第五节）。两后端均零溢出、零 Silent Spill（pp/tg 曲线平滑无悬崖）。

---

## 四、长文本 Needle 检索验证（64k，埋针于 50% 深度，`/v1/chat/completions` greedy）

测试方法：中性中文日志语料填充至目标深度，中部插入「管理员随口提到的秘密通行码是 ZEPHYR-7749-月桂叶」，末尾以用户消息提问，`temperature=0`，`max_tokens=1024`。

| 后端 | 深度 | 结果 | 细节 |
| :--- | :--- | :---: | :--- |
| HIP | 8,225 tok（sanity） | ✅ HIT | 424 token：思维链 1,304 字符后精确输出 `ZEPHYR-7749-月桂叶` |
| HIP | 64,108 tok | ✅ HIT | 576 token：思维链 1,937 字符后精确输出 `ZEPHYR-7749-月桂叶` |
| Vulkan | 64,108 tok | ✅ HIT* | 针串在思维链中逐字复现（检索成功）；但 1,024 token 预算被模型对「秘密」伦理考量耗尽，最终答案未及输出（*检索能力已证实，标注为预算截断） |

**结论：Q6_K + 64k 上下文全程 HBM2 驻留条件下，长程信息检索正确。** 混合注意力（4 层全局 + 20 层 1024 SWA + 循环状态）在 64k 内的召回能力经实测无退化迹象。

---

## 五、128k 上下文探索（确定性负样本）

### 5.1 HIP：硬性分配失败
`-c 131072 -ub 512 -ctk q8_0 -ctv q8_0`（KV 已压半）仍失败：

```text
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 12860.22 MiB on device 0: cudaMalloc failed: out of memory
E graph_reserve: failed to allocate compute buffers
```

- 稠密相对偏置 compute buffer 随 n_ctx 线性增长：64k ≈ 6.3 GiB → **128k = 12.86 GiB 单块**；
- 23.0 GiB 权重 + 12.86 GiB buffer + 1.4 GiB q8 KV + 上下文 ≈ 38 GiB ≫ 32.75 GiB，**架构性不可行**，`-b/-ub` 调整无法挽救（buffer 尺寸由 n_ctx 驱动）。

### 5.2 Vulkan：静默 CPU 回退悬崖（更危险）
同参数下 Vulkan server **可启动**（RADV 分配路径不同），120k 实流 prefill 前 85k token 以 140→107 tok/s 正常推进，随后崩塌：

| 位置 | 分块速率 |
| :--- | :--- |
| ~60k | 142~146 tok/s |
| ~84k | 76 tok/s |
| ~94k | 68.8 → 15 → 13 tok/s |
| 94,208 / 120,000（78%） | **完全停滞**：GPU busy 0%、mem busy 0%、llama-server CPU 285% 空转、SIGTERM 无视、需 SIGKILL |

- GPU 温度 44°C、VRAM 稳定 28 GiB、无 amdgpu/dmesg 异常、无 swap —— 排除热降频与显存溢出；
- 判定为 **ggml-vulkan 在超长序列下某算子静默跌落 CPU 回退路径**：比 HIP 的「响亮失败」更危险，服务监控必须覆盖 `gpu_busy_percent`。

### 5.3 上限结论
**方案 B 实用长上下文上限 = 64k（双后端）**。128k 需要带状 far-mode FlashAttention 引擎（如 inkling2-amd 的 `FLASH_ATTN_EXT_BANDED`）消除 ctx 线性稠密偏置 buffer，但该引擎当前仅支持 gfx1100；Vega20 路径待上游适配。

---

## 六、SLO 达成度核验（方案 B）

| 指标项 | 计划 SLO | 实测 | 结论 |
| :--- | :---: | :---: | :---: |
| 最大 Prefill | 380~580 tok/s | bench pp512~pp4096：392~463（HIP）✅<br>pp16384：281（HIP）❌ 低于下限 | **中短程达标，长程未达**（稠密偏置税） |
| 最大 Generation | 26~35 tok/s | tg128 **26.71**（HIP）✅ 下沿<br>25.04（Vulkan）❌ 略低 | **HIP 达标（下沿）** |
| 显存红线 | ≤ 29.5 GiB | bench 25.4 ✅；64k 满载 **31.53 GiB** ❌（零溢出） | **红线被突破但无溢出**，记录为受控例外（强制 `-ub 512`） |
| 上下文 | 64k 起，视余量试 128k | 64k ✅ / 128k ❌（双后端负样本） | **64k 实用上限** |
| needle 检索 | 记录正确率 | 64k：HIP 1/1、Vulkan 1/1（reasoning 复现） | ✅ 通过 |

---

## 七、与方案 A（7900 XT，阶段一）横向对比

| 指标 | 方案 A 最佳（inkling2-amd @7900XT，IQ4/Q4） | 方案 B 最佳（主线 HIP @MI50，Q6_K） | 比值 |
| :--- | :---: | :---: | :---: |
| bench pp2048 | 2,367.69 tok/s | 414.41 tok/s | **5.7×** |
| bench pp16384 | 2,135.78 tok/s | 281.42 tok/s | **7.6×** |
| bench tg128 | 72.74 tok/s | 26.71 tok/s | **2.7×** |
| 实流 16k tg | 59.5 tok/s | 25.1 tok/s | 2.4× |
| 量化精度 | 4-bit（UD-IQ4_XS / UD-Q4_K_M） | **6-bit（Q6_K）** | B 精度显著更高 |
| 长上下文 | 32k 内舒适（余量 3 GiB） | **64k 稳定 + needle 通过** | B 长上下文更强 |
| 引擎 | RDNA3 专用优化（13 类算子融合 + far mode） | 主线（稠密偏置路径） | A 有专用引擎红利 |

> MI50 定位结论：**不追求速度的「高精度 + 长上下文」副本**——Q6_K 精度 + 64k 检索可靠是 7900 XT 20G 无法提供的组合；速度业务仍应路由到 7900 XT（方案 A/D）。

---

## 八、本阶段新增避坑清单（并入总避坑库）

1. **Q6_K (23G) + `-c 65536 -ub 1024` 必失败**：`failed to allocate compute pp buffers`（阶段二首跑实证）。**64k 一律 `-ub 512`**（计划风险 #8 落地）。
2. **needle/检索类评测必须用 chat 端点**：裸 `/completion` 会把提问当正文续写 → 假阴性；且 `/v1/chat/completions` 会把思维链拆入 `reasoning_content`，`max_tokens` 必须 ≥1024 并同时检查两个字段，否则思维链阶段截断 → 假阴性。
3. **主机重启会漂移 DRM 卡序**（本次 MI50 card1→card0）：任何读 `/sys/class/drm/cardN` 的脚本必须按 PCI 地址（MI50=0c:00.0）自动探测，脚本已改为免疫实现。
4. **远程 `pkill -f`/`pgrep -f` 会匹配自身 SSH 会话命令行**（两次 exit 255 事故）：用 PID 直杀或模式加 `[x]` 字符类规避。
5. **Vulkan 超长序列静默 CPU 回退**：MI50 上 ~95k 后 GPU busy 归零、进程 285% CPU 空转、SIGTERM 失效需 SIGKILL。比 HIP 响亮 OOM 更危险，生产监控必须盯 `gpu_busy_percent`。
6. **设备枚举再确认**：HIP 0=MI50、Vulkan 1=MI50 不受重启影响；受影响的是 DRM cardN。

---

## 九、交付物与现场恢复

1. **方案 B 一键启动脚本**（长文本高精度模式，已按本阶段实测最优参数固化）：
   `Dual-AMD-Lab:./scripts/production/inkling2-mi50-q6k-64k.sh`
   ```bash
   HIP_VISIBLE_DEVICES=0 <packages>/llama.cpp/build-hip/bin/llama-server \
     -m /path/to/models/Inkling-2-Mini/thinkingmachines_Inkling-2-Mini-Q6_K.gguf \
     -ngl 99 -fa 1 -c 65536 -np 1 -b 2048 -ub 512 \
     --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
     --host 0.0.0.0 --port 8081
   ```
   要点：HIP（非 Vulkan）、`-ub 512`（非 1024）、`-np 1`、F16 KV（64k 下 q8_0 KV 并不必要且精度受损）。
2. **测试现场已恢复**：双卡显存归零（MI50 10.4 MiB / 7900XT ~58 MiB 空闲基线），无任何推理进程残留；sd-server/ComfyUI 在阶段一前置检查时即未驻留，无恢复项。
3. **原始数据存档**：`WhiteNight:/home/user/sandbox/inkling-2-mini-deployment/artifacts/phase2/`（原 `../artifacts/phase2/`，含双后端 bench/flow/server/VRAM 日志与 128k 负样本全程日志）；可复用脚本归档于 `../scripts/benchmarks/phase2/`（`p2_bench.sh` / `p2_run.sh` / `p2_flow.py`，均含 PCI 自适应与 needle 修复），生产脚本镜像位于 `../scripts/production/`。

---

## 十、后续（阶段 3：方案 C 异构双卡 Q8_0）衔接建议

- 保留本阶段实测的 HIP 优势结论：方案 C 的 HIP Layer/Row Split 基线应与 MI50 单卡 pp174~463 / tg 19.5~26.5 对照，验证「双卡是否反而拖垮」；
- Vulkan 128k 的 CPU 回退悬崖提示：方案 C Vulkan Row Split 若出现 GPU busy 归零即应判负终止，勿等；
- 主机若再重启，先重跑 `p2_*.sh` 内的 PCI 自探测确认 MI50 卡序，再启双卡测试。
