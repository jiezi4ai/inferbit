# 历史归档脚本 (`scripts/legacy/`)

本目录保留了优化初期（Phase 1 ~ Phase 2）用于源码探针、早期补丁注入与显存采样的辅助脚本，供回溯早期调试思路使用。日常生产部署请使用 [scripts/production/](../production/) 中的最新脚本。

| 脚本 | 用途说明 |
| :--- | :--- |
| `patch_inkling2_amd.py` / `patch_inkling2_cpp.py` / `patch_inkling2_fused.py` / `patch_tensors_enum.py` | 早期针对 `llama.cpp` 的原型补丁脚本（后续已直接合入 `src/llama.cpp-inkling2-amd`） |
| `bench_server.py` | 早期 `llama-server` 简单压测辅助脚本 |
| `vram_monitor.sh` / `vram_monitor_7900xt.sh` | 双卡与 RX 7900 XT 显存采样监控脚本 |
| `run_server_hip.sh` / `run_server_inkling2_amd.sh` / `run_server_vulkan.sh` | 早期 HIP / Vulkan 对比启动脚本 |
