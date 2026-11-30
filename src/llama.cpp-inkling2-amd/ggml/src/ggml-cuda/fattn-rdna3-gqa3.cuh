#pragma once

#include "common.cuh"

// RDNA3 (gfx1100) register-level Split-K GQA=3 K8V4 / K8V8 decode kernel (Opt-2A).
// Runtime switches:
//   GGML_CUDA_INK2_FA_GQA3_REG         = 0 disables (fallback to WMMA/tile), 1 enables (default).
//   GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q   = max Q->ne[1] routed to this kernel (default 8).
//   GGML_CUDA_INK2_FA_GQA3_REG_MIN_KV  = min n_kv routed to this kernel (default 256).
//   GGML_CUDA_INK2_FA_GQA3_REG_FP16_Q  = 1 uses FP16 Q x K v_dot2_f32_f16 instead of Q8_1 dp4a (default 0).
//   GGML_CUDA_INK2_FA_GQA3_REG_SPLIT_K = >0 overrides Split-K parallel_blocks count (default 0 = auto).
bool ggml_cuda_flash_attn_ext_rdna3_gqa3_supported(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_rdna3_gqa3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
