# Inkling-2-Mini（Dual-AMD-Lab）64k / 128k / 256k × `-np 1/2/4` 并发矩阵实测报告

> **日期**：2026-11-30  
> **引擎**：`inferbit` @ `e88d4ba`（矩阵脚本 `86956eb`）  
> **硬件**：`ROCm0` AMD Instinct MI50 32GB（`gfx906`）+ `ROCm1` AMD Radeon RX 7900 XT 20GB（`gfx1100`）  
> **功耗墙**：MI50 `195 W`（`cap_max 225 W`）、7900XT `270 W`（`cap_max 290 W`）  
> **原始数据**：[artifacts/phase7/gate_main/matrix](../artifacts/phase7/gate_main/matrix/)  
> **关联报告**：[Phase 6.5 & 6.6 实测报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_HIP_DPP_SWA_Q8与多槽位并发全栈实测报告_2026-11-30.md) · [终版门禁复验与投机确定性归因报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md)

---

## 一、结论速览

| 上下文 | 并发 | **最高 tg** | 形态 | 7900XT 显存 | 7900XT 功率 med/max | GPU busy（均值/p95） |
| :--- | :---: | ---: | :--- | ---: | ---: | :--- |
| **64k** | `np=1` | **`132.47 t/s`** | 单卡 7900XT 零跳 | `18.79 GiB` | `250 / 336 W` | `75 / 100%` |
| 64k | `np=1` | `128.55 t/s` | 双卡 `0-21,23` | `17.83 GiB` | `250 / 378 W` | `89 / 100%` |
| 64k | `np=2` | `94.15 t/s`（聚合，`49.77`/流） | 双卡 `0-21,23` | `18.95 GiB` | `242 / 300 W` | `62 / 100%` |
| 64k | `np=4` | **`111.97 t/s`**（聚合，`30.18`/流） | 双卡 `0-20,23` | `19.00 GiB` ⚠️ | `223 / 340 W` | `69 / 100%` |
| **128k** | `np=1` | **`121.59 t/s`** | 双卡 `0-21,23` | `18.65 GiB` | `261 / 352 W` | `89 / 100%` |
| 128k | `np=2` | `81.11 t/s`（`41.13`/流） | 双卡 `0-19,23` | `18.88 GiB` | `157 / 304 W` | `61 / 100%` |
| 128k | `np=4` | **`104.51 t/s`**（`27.58`/流） | 双卡 `0-19,23` | `18.80 GiB` | `234 / 334 W` | `71 / 100%` |
| **256k** | `np=1` | **`101.01 t/s`** | 双卡 `0-19,23` | `18.19 GiB` | `267 / 421 W`* | `89 / 100%` |
| 256k | `np=2/4` | **不可行（OOM）** | 上下文初始化失败 | — | — | — |

\* `421 W` 为 1 Hz 遥测捕捉的加载/预填充瞬时值；5 Hz 独立采样下 7900XT `p95 ≈ 293 W`、峰值 `332 W`。

**选型建议**
- **单用户 64k**：优先**单卡 7900XT**（`132.47 t/s`），双卡因 PCIe 往返反而慢约 `3%`，且 MI50 可完全空闲（`0.01 GiB / 20 W`）。
- **单用户 128k / 256k**：必须双卡（`0-21,23` / `0-19,23`），分别可达 `121.59` / `101.01 t/s`。
- **多用户吞吐**：64k 选 `-np 4`（`111.97` 聚合，`30.18`/流），128k 选 `-np 4`（`104.51`，`27.58`/流）；`-np 2` 的聚合更低但单流更快（`49.77` / `41.13`）。
- **256k 不支持多槽位**：`np=2` 即在 `graph_reserve` 申请 `5.43 GiB` 计算缓冲于 ROCm1 失败，`np=4` 必然更差。

---

## 二、环境与模型版本

| 项 | 值 |
| :--- | :--- |
| 引擎提交 | `inferbit` @ `e88d4ba`（本次矩阵脚本提交 `86956eb`） |
| 构建 | HIP，`-DGGML_HIP=ON -DAMDGPU_TARGETS="gfx906;gfx1100" -DCMAKE_BUILD_TYPE=Release`，`-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"` |
| 软件栈 | ROCm `6.3.3`（HIP `6.3.42134`）、AMD clang `18.0.0git`、CMake `4.3.2`、16 线程 |
| 主模型 | `Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf`，`17.57 GB`（17573137376 B），sha256 `68e32e18a70875f254ae9ad9e33d58bdb48ee449d9ea5ac7a2c4fb5a50f80a84` |
| 草稿模型 | `dflash2-Inkling-2-Mini-Q8_0.gguf`，`537.7 MB`（537694560 B），sha256 `1885b796cc93dbdedcc127da88e59a53bff5ecadbb8e937923066d3cc4be7357` |
| 设备 | `ROCm0` MI50（32752 MiB）/ `ROCm1` 7900XT（20464 MiB） |

---

## 三、测量口径

1. **单用户（`np=1`）**：真实代码库 3 任务套件（`multi_needle_3depth` / `high_entropy_summary` / `code_generation`），`temp=0, top_k=1, seed=42`；`tg` 取服务端 `timings.predicted_per_second`。表中“最高 tg”取 **Needle（长上下文）** 项，另两项见第四节。
2. **并发（`np=2/4`）**：每组包含
   - **混合阶段**：每槽约 `5.3k` token 并发预填充 + 256 token 解码；
   - **纯并发解码阶段**：所有槽位同时各生成 256 token（短提示），聚合吞吐 = 总 token ÷ 最慢槽位墙钟。
3. **功耗/显存/利用率**：
   - 服务端内建 1 Hz 遥测（`*_telemetry.log`）：显存、结温、功耗；
   - 外部 5 Hz 采样（`sample_power.sh`）：功耗、`sclk`、`gpu_busy_percent`、显存（`pw_*.csv`）。1 Hz 的 `power1_average` 会与短时尖峰混叠，**以 5 Hz 值判断实时功耗**。
   - 采样节点：MI50 `power1_input`、7900XT `power1_average`（两卡节点不同，脚本启动时打印）。
4. **功耗墙**：`power1_cap` 已由管理员设为 `195 W / 270 W`（普通用户只读，未能做 270 vs 290 A/B）。

---

## 四、单用户（`np=1`）三任务明细

### 4.1 64k · 单卡 7900XT（`HIP_VISIBLE_DEVICES=1`）

| 任务 | `pp` | `tg` | ms/step | mean_len | accept | Needle 命中 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| multi_needle_3depth | 2193.6 | **132.47** | 41.0 | 5.45 | 66.4% | 3/3 |
| high_entropy_summary | 1417.4 | 66.65 | 28.98 | 1.94 | 32.5% | — |
| code_generation | 983.9 | 95.72 | 36.0 | 3.46 | 46.2% | — |

峰值：7900XT `18.79 GiB / 336 W / 78 °C`，MI50 `0.01 GiB / 20 W / 40 °C`。

### 4.2 64k · 双卡（`0-21,23`）

| 任务 | `pp` | `tg` | ms/step | mean_len | accept | Needle 命中 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| multi_needle_3depth | 2094.3 | **128.55** | 42.25 | 5.45 | 66.4% | 3/3 |
| high_entropy_summary | 1364.0 | 65.03 | 29.93 | 1.95 | 31.5% | — |
| code_generation | 958.5 | 86.49 | 33.89 | 2.94 | 43.2% | — |

### 4.3 128k · 双卡（`0-21,23`）

| 任务 | `pp` | `tg` | ms/step | mean_len | accept | Needle 命中 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| multi_needle_3depth | 1739.9 | **121.59** | 44.07 | 5.38 | 63.7% | 3/3 |
| high_entropy_summary | 1066.0 | 64.07 | 32.36 | 2.08 | 34.5% | — |
| code_generation | 783.5 | 91.93 | 37.48 | 3.46 | 51.3% | — |

### 4.4 256k · 双卡（`0-19,23`）

| 任务 | `pp` | `tg` | ms/step | mean_len | accept | Needle 命中 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| multi_needle_3depth | 1204.5 | **101.01** | 51.86 | 5.26 | 64.2% | 3/3 |
| high_entropy_summary | 682.0 | 59.80 | 40.23 | 2.42 | 38.9% | — |
| code_generation | 563.1 | 74.64 | 44.37 | 3.32 | 46.3% | — |

---

## 五、多槽位并发明细（`np=2/4`，p66 全栈）

| 拓扑 | `np` | 纯并发聚合 | 单流均值 | 单流范围 | 混合聚合 | 混合单流均值 | 混合单流范围 | accept |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64k `0-21,23` | 2 | `94.15` | `49.77` | `46.9–52.6` | `64.33` | `34.61` | `32.0–37.2` | 33.9% |
| 64k `0-20,23` | 4 | **`111.97`** | `30.18` | `27.9–31.4` | `61.84` | `20.57` | `15.4–25.1` | 31.1% |
| 128k `0-19,23` | 2 | `81.11` | `41.13` | `40.4–41.9` | `59.68` | `32.34` | `29.7–35.0` | 28.8% |
| 128k `0-19,23` | 4 | **`104.51`** | `27.58` | `26.0–30.3` | `58.66` | `19.50` | `14.6–24.4` | 28.8% |

> `np=4` 的聚合高于 `np=2`，但单流速度下降约 `25–40%`；槽位间差异随 `np` 增大（128k `np=4` 纯解码 `26.0–30.3`，混合阶段 `14.6–24.4`），主要来自合批等待与草稿长度差异。

---

## 六、运行中资源指标

| 场景 | MI50 显存 | 7900XT 显存 | MI50 功率 med/max | 7900XT 功率 med/max | MI50 结温 | 7900XT 结温 | busy 均值/p95（MI50 · 7900XT） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 64k `np1` 单卡 | `0.01 GiB` | `18.79 GiB` | `20 / 20 W` | `250 / 336 W` | `40 °C` | `78 °C` | `0/0%` · **`75/100%`** |
| 64k `np1` 双卡 | `2.34` | `17.83` | `49 / 205 W` | `250 / 378 W` | `52 °C` | `74 °C` | `59/100%` · `89/100%` |
| 64k `np2` | `1.93` | `18.95` | `39 / 70 W` | `242 / 300 W` | `54 °C` | `75 °C` | `45/100%` · `62/100%` |
| 64k `np4` | `3.10` | `19.00` ⚠️ | `50 / 205 W` | `223 / 340 W` | `62 °C` | `78 °C` | `44/100%` · `69/100%` |
| 128k `np1` | `2.34` | `18.65` | `47 / 208 W` | `261 / 352 W` | `55 °C` | `79 °C` | `59/100%` · `89/100%` |
| 128k `np2` | `4.30` | `18.88` | `25 / 142 W` | `157 / 304 W` | `63 °C` | `74 °C` | `43/100%` · `61/100%` |
| 128k `np4` | `4.29` | `18.80` | `49 / 211 W` | `234 / 334 W` | `68 °C` | `79 °C` | `48/100%` · `71/100%` |
| 256k `np1` | `5.00` | `18.19` | `51 / 212 W` | `267 / 421 W`* | `74 °C` | `81 °C` | `59/100%` · `89/100%` |

\* 见第一节脚注：1 Hz 瞬时值；5 Hz 下 `p95 ≈ 293 W`、峰值 `332 W`。

**观察**
1. **显存**：`np=1/2` 全部 `≤ 18.95 GiB`；`64k np4` 本次达到 `19.00 GiB`（临界越线，历史同配置 `18.08–18.48 GiB`），`128k np4` 为 `18.80 GiB`。若要求严格余量，`np=4` 建议保留 `-ub 512` 并实时监控。
2. **利用率**：解码阶段两卡 busy 的 `p95` 均为 `100%`，但整轮均值仅 `44–89%`，说明模型加载、请求间隔、槽位等待/同步占比明显；`np` 越高单卡平均利用率越低。
3. **温度**：MI50 峰值 `74 °C`、7900XT 峰值 `81 °C`，均低于 `88 °C` 红线。
4. **功率**：7900XT 在 `np=1` 与 `np=4` 下 `p95` 分别为 `293 W` 与 `291–293 W`，基本贴住 `270 W` 墙；`np=2` 因为槽位等待更多，中位功耗明显更低（`157–242 W`）。

---

## 七、256k 多槽位不可行性

`np=2`、`ctx=262144`、`ub=512`、`fast=0-19,23` 的启动日志：

```
W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 5432.91 MiB on device 1: cudaMalloc failed: out of memory
E ggml_gallocr_reserve_n_impl: failed to allocate ROCm1 buffer of size 5696820608
E graph_reserve: failed to allocate compute buffers
W sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3861.26 MiB on device 1: cudaMalloc failed: out of memory
E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
```

结论：256k 下 `np≥2` 的 KV + 计算缓冲超出 7900XT 20 GiB，**当前版本不支持**；如需 256k 多槽位，需要进一步压缩 KV（例如更激进的 SWA 量化）、降低 `-ub` 或改用 32GB 卡承载主模型。

---

## 八、复现方式

```bash
# 64k 单卡 / 双卡 np1 / 128k / 256k np1（t=0）
ART_DIR=artifacts/phase7/gate_main/matrix bash scripts/benchmarks/phase7/p66_verify_and_bench.sh e2e_64k_single
ART_DIR=artifacts/phase7/gate_main/matrix bash scripts/benchmarks/phase7/p66_verify_and_bench.sh e2e_np1

# np2 / np4 单点
NP_TAG=mx_64k_np2 NP_N=2 NP_CTX=65536  NP_UB=512 NP_FAST=0-21,23 NP_P66=1 \
  ART_DIR=artifacts/phase7/gate_main/matrix bash scripts/benchmarks/phase7/p66_verify_and_bench.sh np_one
NP_TAG=mx_128k_np4 NP_N=4 NP_CTX=131072 NP_UB=512 NP_FAST=0-19,23 NP_P66=1 \
  ART_DIR=artifacts/phase7/gate_main/matrix bash scripts/benchmarks/phase7/p66_verify_and_bench.sh np_one

# 5 Hz 资源采样（功耗/频率/busy/显存）
bash artifacts/phase7/gate_main/sample_power.sh /tmp/pw.csv 420
```

数据文件：

- `matrix/mx_*_results.log`、`matrix/mx_*_telemetry.log`、`matrix/mx_*_server.log`（`np=1`）
- `matrix/np_*_results.json`、`matrix/np_*_telemetry*.log`（`np=2/4`）
- `matrix/pw_*.csv`（5 Hz：`mi50_w, x7900_w, *_sclk, *_temp_j, *_busy, *_vram_b`）
- `matrix_*.log`（运行编排与失败原因）

---

## 九、注意事项

1. 表内为 **`t=0` 贪婪**口径（最大速度）；`t=1` 交互态因拒绝采样额外开销，同配置通常低 `3–15%`。
2. 并发聚合吞吐存在 `±5–10%` 运行间波动，主要驱动因素是**草稿接受率**（如 64k `np4` 本次 `31.1%`，此前复跑 `30.9%` 对应 `114.3 t/s`，`28.6%` 对应 `103.7 t/s`）；对比时请同时看 `accept`。
3. 1 Hz `power1_average` 会低估短时尖峰、也可能因滚动平均产生高于实际的 `p95`；**功耗结论以 5 Hz 采样为准**。
4. 64k `np4` 的 `19.00 GiB` 处于红线边界，是否长期运行建议结合实际室温与机箱风道评估。
