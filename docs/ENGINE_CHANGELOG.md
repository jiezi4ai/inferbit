# 定制推理引擎提交历史 (`llama.cpp-inkling2-amd`)

本文件记录 `src/llama.cpp-inkling2-amd`（分支 `inkling2-amd`）基于上游 Unsloth `llama.cpp`（`b12568-mix-8eebad4`）所做的全部源码级优化提交，便于在开源仓库中按提交粒度追踪每一次架构与内核演进。

## 提交演进序列（由新到旧）

### 本项目定制优化提交（`3d6f749` 起）

- *(reasoning-budget & effort fix, 2026-12-01)* fix(reasoning): 合入两处 CPU 侧精确补丁缓解 Inkling-2-Mini 思考过长与循环截断问题 *(（1）`common/reasoning-budget.cpp`：修复 [llama.cpp #32836](https://github.com/ggml-org/llama.cpp/issues/32836)，将 `REASONING_BUDGET_DONE` 检测到新思考开始标签时的逻辑由“重置 `ctx->remaining = ctx->budget`”改为单轮累计剩余预算，耗尽后直接进入 `REASONING_BUDGET_FORCING` 强制闭合，同步更新 `tests/test-reasoning-budget.cpp` Test 6 并新增 `#32836` 回归测试；（2）`tools/server/server-common.cpp`：修复 [llama.cpp #32753](https://github.com/ggml-org/llama.cpp/issues/32753)，当模板支持 `supports_reasoning_effort` 且请求传入 `"reasoning_effort": "none"` 时保留 `"none"` 透传给 Jinja 模板而非擦除回退；增量重编 `build-hip-dual` 内 `llama-server` 与测试目标，CTest `5/5` 全通过)*
- *(reverification, 2026-11-30)* test(gate): add P65/P66 bisect (`identity`, `identity_one`), determinism probes (`ref_repeat`, `cand_repeat`) and checkpoint split (`ttft_split`, `ttft_on`) subcommands to `p65_verify_and_bench.sh`; re-run all Phase 7 gates on `e88d4ba` and archive the results *(结论：核函数/并发/Checkpoint 通过；`gate_p65_identity` 失败经二分与预热复测证实为 `Q=1` 解码核与 `Q≥2` 验证核的跨路径数值差异，`P65/P66=0` 基线同样失败，非 6.5/6.6 回归；未预热时的“同配置漂移”已定位为每进程首次推理效应，预热后逐字一致；详见 [终版门禁复验与投机确定性归因报告](Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_终版门禁复验与投机确定性归因报告_2026-11-30.md))*
- *(audit-hardening, 2026-11-30)* fix(engine): guard `ink2_moe_mmvq_situ_kernel` row bounds (`mmvq.cu`), sync speculative controller state on multi-slot draft truncation (`common_speculative_truncate_last_draft`), finalize pending async checkpoints before reuse lookup (`server-context.cpp`), harden `INKLING2_FAST_DEV_LAYERS` parser (`llama-model.cpp`), and add `LLM_ARCH_INKLING2` guard + unified KV log (`llama-kv-cache-iswa.cpp`)
- `00c5665` (2026-11-30, 仓库 `eb4df88`) perf(phase6.6): add fwht DPP, 3-way RMSNorm fusion, SWA Q8_0, WMMA16, and np draft sync *(门禁状态（终版复验）：ISA `fwht gfx1100 dpp=540/swz=360/bperm=0`、launch `1620→1564`、双卡 ops `6/6`、NMSE 全算子正常、16K KLD `0.005522`(F16 SWA)/`0.005902`(SWA Q8_0) PASS；仓库内旧版 `verify_p66_nmse.log`/`trace_fv2_*.log` 已由 `e88d4ba` 终版二进制重新生成并归档；生产脚本仍默认 `INKLING2_ENABLE_P65_P66=0`)*
- `14b49db` (2026-11-30, 仓库 `1422551`) perf(inkling2): Phase 6.5 HIP DPP, ON_DEVICE fix, RLS discrete tiers, async pinned ckpt, and ngram compete *(门禁状态（终版复验）：16K KLD / ctest `4/4` / test-backend-ops PASS；`gate_p65_identity` 失败已二分定位为投机验证路径运行间非确定性（基线 `P65/P66=0` 同样失败），`ttft_*_on` 的 `rewind_exact_match` 复跑 `4/4` 通过，非 PINNED×EQUAL 交互缺陷；生产默认仍通过 `INKLING2_ENABLE_P65_P66=0` 隔离)*
- `1748383` (2026-11-29) perf(hip): add RDNA3 register-level Split-K GQA=3 K8V4/K8V8 FA decode kernel (Opt-2A)
- `4c82aa6` (2026-11-29) perf(inkling2): Phase 6.3 AVX2+FMA softmax, lazy sampler clone, ctx-aware DFlash2, and per-slot ngram-mod isolation
- `01b70db` (2026-11-29) perf(inkling2): Phase 6.2 O(V+|q|) rejection sampling, survival-MLE adaptive DFlash2, ngram-mod SWA guard, lm_head pre-slice, and fused MMVQ SITU MoE
- `49be92a` (2026-11-28) perf(cuda): skip truncated empty K/V tiles in Stream-K flash attention
- `64ed096` (2026-11-27) perf(inkling2): add DFlash2 SWA tail-only prefill, adaptive backoff, and RDNA3 WMMA q_pos + single-read Q4/Q8 FA kernels
- `ade9e9c` (2026-11-27) feat(inkling2): add Opt-1A global attention decoupling and AMD sparse MoE MMVQ n=8
- `56a6b0e` (2026-11-27) feat(inkling2): port upstream v1.1.0/DFlash2 + Opt-1B implicit mask + Opt-1C+ occupancy + Opt-2B Q4_0/K8V4 KV
- `a0ed9fc` (2026-11-24) perf(hip): use register-only vectorized loads and packed fp16 dequant in Q8_0 tile loader
- `9c8045b` (2026-11-24) fix(hip): use compile-time constant trip count in Q8_0 tile loader
- `4faccd0` (2026-11-24) feat(inkling2): add Phase A-C dual-GPU long-ctx optimizations and native Q8_0 KV
- `b3fde9b` (2026-11-23) fix(model): map physical block id via loop_visit() in create_tensor for looped models
- `9913b84` (2026-11-23) fix(meta): allow null src[5] in FLASH_ATTN_EXT_BANDED mirrored split state
- `7c5cd66` (2026-11-23) feat(inkling2): enable dual-GPU sm-tensor, loop-coherent fast-dev split, and gfx1100 dyn-pos far-decode
- `723ec0e` (2026-11-23) fix(hip): harden gfx906 far-pos and GQA=3 fattn-tile guards
- `3d6f749` (2026-11-23) feat(hip): add gfx906 dynamic-pos far decode and native GQA=3 fattn-tile

### 上游 AMD 分支基线提交（`Makdok/llama.cpp-inkling2-amd`, `8a99999` ~ `b9a7f70`）

- `b9a7f70` (2026-11-21) docs : Inkling 2 Mini on AMD GPUs (README section, build and check scripts)
- `dd75334` (2026-11-21) tests, llama-bench : Inkling 2 cases, batched generation, diagnostics
- `ff9ed05` (2026-11-21) ggml-backend : staged input uploads on ROCm, no GPU wait before a CPU split
- `df6e93e` (2026-11-21) speculative : cheaper DSpark drafting for Inkling 2
- `d0f2067` (2026-11-21) ggml-cuda : fused kernels for the small-op patterns of Inkling 2
- `998109d` (2026-11-21) llama : Inkling 2 attention through the far banded op, device-built masks
- `b9afb73` (2026-11-21) ggml : far mode of FLASH_ATTN_EXT_BANDED on the HIP WMMA flash-attention kernel
- `f9f3436` (2026-11-20) model : banded flash attention for the Inkling 2 relative bias
- `f3ca3de` (2026-11-20) model : chunk the Inkling 2 relative-bias attention over query rows
- `8a99999` (2026-11-20) Import the Unsloth llama.cpp release b12568-mix-8eebad4 (source archive)
