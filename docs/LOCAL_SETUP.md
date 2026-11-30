# 本地与远程使用说明（脱敏路径映射）

本仓库为开源已对个人路径与主机名脱敏。本文说明如何把脱敏后的写法映射到你自己的机器，避免文档理解或脚本运行出错。

## 1. 快速配置

```bash
cp .env.example .env          # .env 已被 .gitignore 忽略
chmod 600 .env
# 按本机修改 .env 后加载
set -a; source .env; set +a
```

最小必改项：

```bash
INKLING2_MODEL_DIR=$HOME/Models        # 模型「父目录」，不含 Inkling-2-Mini 子目录
LLAMA_SERVER_BIN=/path/to/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server   # 可选，默认使用仓库内构建
LAB_REMOTE_HOST=<你的 SSH 别名>         # 仅同步脚本使用
```

## 2. 路径与标识映射

| 原实验机值 | 本仓库写法 | 配置方式 |
| :--- | :--- | :--- |
| `/home/<user>/Models/Inkling-2-Mini/*.gguf` | `${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/…`；Python 默认 `~/Models/Inkling-2-Mini/…` | 设置 `INKLING2_MODEL_DIR`（父目录）；Linux 区分大小写 |
| `/home/<user>/Packages/llama.cpp-inkling2-amd/build-*` | `${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-*` | `REPO_ROOT` 由脚本位置自动推导；外部构建用 `LLAMA_SERVER_BIN` 覆盖 |
| 主线 `llama.cpp` 对比构建 | `$HOME/Packages/llama.cpp/build-{hip,vulkan}` | 仅 Phase 2 对比脚本使用 |
| `/home/<user>/Scripts/*.sh` | `scripts/production/*.sh` | 直接用仓库脚本 |
| `NewFrontier` / `homews` | `Dual-AMD-Lab` / `lab-host` | 文档中视为同一台双卡实验机 |
| SSH 别名 / `NEWFRONTIER_HOST` | `lab-host` / `LAB_REMOTE_HOST` | 设为你的 SSH 别名 |
| 文档与日志中的 `/home/<user>` | `/home/user` | 仅为占位，不是真实路径 |

## 3. 模型文件布局

默认期望：

```text
$INKLING2_MODEL_DIR/Inkling-2-Mini/
├── Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf
├── Inkling-2-Mini-lbf16-Q8_0.gguf
├── Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf
└── dflash2-Inkling-2-Mini-Q8_0.gguf
```

Python 工具 `scripts/build_native_fp4_q8_gguf.py` 的路径可用 `INKLING2_BASE_GGUF`、`INKLING2_DONOR_GGUF`、`INKLING2_OUTPUT_GGUF` 或命令行参数覆盖。

## 4. 本地运行

```bash
bash scripts/production/inkling2-dual-fp4q8-64k.sh        # 64k 单卡（HIP_VISIBLE_DEVICES=1）
bash scripts/production/inkling2-dual-fp4q8-128k.sh       # 128k 双卡
```

- 单卡 64k 模式只用 RX 7900 XT，`.env` 中保持 `HIP_VISIBLE_DEVICES=1`；双卡模式需 `INKLING2_64K_SINGLE_GPU=0` 且 `HIP_VISIBLE_DEVICES=0,1`。
- 默认绑定 `127.0.0.1`；绑定其他地址必须设置 `LLAMA_API_KEY`，否则脚本拒绝启动。
- 脚本可从任意工作目录启动。

## 5. 远程机器使用

1. 在远程机器上克隆本仓库，保持相同目录布局。
2. 在远程创建各自的 `.env`（模型目录、二进制路径可与本地不同）。
3. 需要把源码与脚本同步到远程时：`bash scripts/benchmarks/phase4/p4_sync_to_lab.sh <ssh别名>`（或设 `LAB_REMOTE_HOST`）。

## 6. 阅读文档与日志的注意点

- 文档和日志里的 `Dual-AMD-Lab` 即原 `NewFrontier`；`/home/user/...` 为占位路径。
- 报告文件名中的 `NewFrontier` 已改为 `Dual-AMD-Lab`，旧链接需同步更新。
- 日志路径被改写过，做字节级或哈希比对时不能与未脱敏原始日志直接对照；指标数值未改动。

## 7. 常见错误排查

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| 找不到 `*.gguf` | 目录大小写不符（`Models` vs `models`）或把 `INKLING2_MODEL_DIR` 设成了含 `Inkling-2-Mini` 的子目录 | 设为父目录 |
| 路径出现 `Inkling-2-Mini/Inkling-2-Mini` | 同上 | 同上 |
| 找不到 `llama-server` | 尚未编译或编译目录不同 | 按 `docs/llama.cpp-build-guide.md` 编译，或设 `LLAMA_SERVER_BIN` |
| 单卡模式占用了 MI50 | `.env` 中 `HIP_VISIBLE_DEVICES` 为 `0,1` | 单卡设为 `1` |
| 同步脚本连不上 | 未设置 SSH 别名 | 设置 `LAB_REMOTE_HOST` |
