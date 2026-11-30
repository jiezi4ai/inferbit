#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-rdna3-gqa3.cuh"
#include "inkling2-fused.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE) && defined(RDNA3)

namespace {

constexpr int   RDNA3_GQA3_D    = 128;
constexpr int   RDNA3_GQA3_GQA  = 3;
constexpr int   RDNA3_GQA3_BK   = 32; // Matches Wave32 for 1-token-per-lane register softmax.
constexpr int   RDNA3_K_Q8_ROW  = (RDNA3_GQA3_D / QK8_0) * sizeof(block_q8_0); // 4 * 34 = 136 bytes.
constexpr int   RDNA3_K_Q8_DW   = RDNA3_K_Q8_ROW / sizeof(uint32_t);           // 34 dwords.
constexpr int   RDNA3_V_Q4_ROW  = (RDNA3_GQA3_D / QK4_0) * sizeof(block_q4_0); // 4 * 18 = 72 bytes.
constexpr int   RDNA3_V_Q4_DW   = RDNA3_V_Q4_ROW / sizeof(uint32_t);           // 18 dwords.
constexpr float RDNA3_LOG2E     = 1.4426950408889634074f;
constexpr float RDNA3_LN2       = 0.6931471805599453094f;

struct __align__(16) rdna3_h2x4 {
    half2 v0, v1, v2, v3;
};

static __device__ __forceinline__ uint32_t rdna3_h2_to_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

static __device__ __forceinline__ half2 rdna3_u32_to_h2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(half2));
    return h;
}

// Branchless zero-convergence-loop RDNA3 Wave32 XOR shuffles via DPP (1, 2) and ds_swizzle (4, 8, 16).
template <int OFFSET>
static __device__ __forceinline__ int rdna3_shfl_xor_i32(const int val) {
    static_assert(OFFSET == 1 || OFFSET == 2 || OFFSET == 4 || OFFSET == 8 || OFFSET == 16, "bad OFFSET");
    if constexpr (OFFSET == 1) {
        return __builtin_amdgcn_mov_dpp(val, 0xb1, 0xf, 0xf, true); // quad_perm:[1,0,3,2]
    } else if constexpr (OFFSET == 2) {
        return __builtin_amdgcn_mov_dpp(val, 0x4e, 0xf, 0xf, true); // quad_perm:[2,3,0,1]
    } else {
        return __builtin_amdgcn_ds_swizzle(val, (OFFSET << 10) | 0x1f);
    }
}

template <int OFFSET>
static __device__ __forceinline__ float rdna3_shfl_xor_f32(const float val) {
    return __int_as_float(rdna3_shfl_xor_i32<OFFSET>(__float_as_int(val)));
}

// Non-volatile RDNA3 v_dot2_f32_f16 allowing LLVM to emit v_dual_dot2acc_f32_f16 overlapped with ds_load_b128.
static __device__ __forceinline__ float rdna3_dot2_f32_f16(const half2 a, const half2 b, const float acc) {
    typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
    f16x2_t va, vb;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

// Pack (e.x, o.x) -> pair0 and (e.y, o.y) -> pair1 using single-cycle v_perm_b32.
static __device__ __forceinline__ void rdna3_pair_h2(
        const half2 e, const half2 o, half2 & pair0, half2 & pair1) {
    const uint32_t be = rdna3_h2_to_u32(e);
    const uint32_t bo = rdna3_h2_to_u32(o);
    pair0 = rdna3_u32_to_h2(__builtin_amdgcn_perm(bo, be, 0x05040100u));
    pair1 = rdna3_u32_to_h2(__builtin_amdgcn_perm(bo, be, 0x07060302u));
}

template <ggml_type type_V>
constexpr int rdna3_v_row_bytes() {
    return type_V == GGML_TYPE_Q4_0 ? RDNA3_V_Q4_ROW : RDNA3_K_Q8_ROW;
}

template <ggml_type type_V>
constexpr int rdna3_v_row_dw() {
    return rdna3_v_row_bytes<type_V>() / int(sizeof(uint32_t));
}

template <int N>
struct rdna3_u2_pack {
    uint2 v[N];
};

// Unified 64-bit (uint2) register prefetch for both contiguous (nb1 == ROW_BYTES) and
// head-interleaved KV caches (e.g. llama-server [tok, head, dim] with nb1 = n_head_kv * ROW_BYTES).
// Both Q8_0 (136 B = 17 x 8 B) and Q4_0 (72 B = 9 x 8 B) rows are exact multiples of 8 bytes.
template <int NTHREADS, int ROW_BYTES>
static __device__ __forceinline__ rdna3_u2_pack<((RDNA3_GQA3_BK * (ROW_BYTES / 8)) + NTHREADS - 1) / NTHREADS>
rdna3_prefetch_raw_u2(
        const char * __restrict__ base, const int nb1, const int k0, const int ne11,
        const bool fast_8, const int tid) {
    constexpr int row_u2   = ROW_BYTES / 8;
    constexpr int total_u2 = RDNA3_GQA3_BK * row_u2;
    constexpr int n_iter   = (total_u2 + NTHREADS - 1) / NTHREADS;
    rdna3_u2_pack<n_iter> out;
    if (fast_8 && k0 + RDNA3_GQA3_BK <= ne11) {
        const char * tile_ptr = base + int64_t(k0) * nb1;
        const uint32_t nb1_u  = uint32_t(nb1);
#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * NTHREADS + tid;
            if (c < total_u2) {
                const uint32_t r = uint32_t(c / row_u2);
                const uint32_t u = uint32_t(c - int(r) * row_u2);
                const uint32_t off = r * nb1_u + (u << 3);
                out.v[it] = *reinterpret_cast<const uint2 *>(tile_ptr + off);
            }
        }
    }
    return out;
}

template <int NTHREADS, int ROW_BYTES>
static __device__ __forceinline__ void rdna3_commit_raw_to_lds(
        const char * __restrict__ base, const int nb1, const int k0, const int ne11,
        const bool fast_8,
        const rdna3_u2_pack<((RDNA3_GQA3_BK * (ROW_BYTES / 8)) + NTHREADS - 1) / NTHREADS> & reg_buf,
        uint32_t * __restrict__ lds_raw, const int tid) {
    constexpr int row_dw   = ROW_BYTES / int(sizeof(uint32_t));
    constexpr int row_u2   = ROW_BYTES / 8;
    constexpr int total_u2 = RDNA3_GQA3_BK * row_u2;
    constexpr int n_iter   = (total_u2 + NTHREADS - 1) / NTHREADS;
    if (fast_8 && k0 + RDNA3_GQA3_BK <= ne11) {
        uint2 * dst_u2 = reinterpret_cast<uint2 *>(lds_raw);
#pragma unroll
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * NTHREADS + tid;
            if (c < total_u2) {
                dst_u2[c] = reg_buf.v[it];
            }
        }
        return;
    }
    const int n_valid = max(0, min(RDNA3_GQA3_BK, ne11 - k0));
    const char * tile_ptr = base + int64_t(k0) * nb1;
    constexpr int total_dw = RDNA3_GQA3_BK * row_dw;
    for (int c = tid; c < total_dw; c += NTHREADS) {
        const int r  = c / row_dw;
        const int dw = c % row_dw;
        uint32_t val = 0u;
        if (r < n_valid) {
            const char * row_ptr = tile_ptr + int64_t(r) * nb1;
            if ((reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u) {
                val = reinterpret_cast<const uint32_t *>(row_ptr)[dw];
            } else {
                memcpy(&val, row_ptr + dw * 4, sizeof(uint32_t));
            }
        }
        lds_raw[c] = val;
    }
}

// Cooperative LDS -> LDS unpack of raw V (Q4_0 or Q8_0) into pre-paired half2 lds_V_f16[16][128].
template <int NTHREADS, ggml_type type_V>
static __device__ __forceinline__ void rdna3_unpack_v_raw_lds_to_f16(
        const uint32_t * __restrict__ lds_V_raw,
        half2 (* __restrict__ lds_V_f16)[RDNA3_GQA3_D],
        const int tid) {
    constexpr int total_tasks = (RDNA3_GQA3_BK / 2) * 16; // 256
    const uint16_t * lds_V_u16 = reinterpret_cast<const uint16_t *>(lds_V_raw);
    if constexpr (type_V == GGML_TYPE_Q4_0) {
#pragma unroll
        for (int c0 = 0; c0 < total_tasks; c0 += NTHREADS) {
            const int c = c0 + tid;
            if (c >= total_tasks) {
                break;
            }
            const int kp   = c >> 4;
            const int q    = c & 15;
            const int ib   = q >> 2;
            const int sub4 = q & 3;

            const int blk_off = ib * int(sizeof(block_q4_0));
            const int qs_rel  = blk_off + int(sizeof(half)) + sub4 * 4;
            const int row_e   = (2 * kp + 0) * RDNA3_V_Q4_ROW;
            const int row_o   = (2 * kp + 1) * RDNA3_V_Q4_ROW;

            const uint32_t sh = uint32_t(qs_rel & 3);
            const int dw_e = (row_e + qs_rel) >> 2;
            const int dw_o = (row_o + qs_rel) >> 2;

            const uint32_t ue = __builtin_amdgcn_alignbyte(lds_V_raw[dw_e + 1], lds_V_raw[dw_e], sh);
            const uint32_t uo = __builtin_amdgcn_alignbyte(lds_V_raw[dw_o + 1], lds_V_raw[dw_o], sh);

            half de, do_;
            const uint16_t de_b = lds_V_u16[(row_e + blk_off) >> 1];
            const uint16_t do_b = lds_V_u16[(row_o + blk_off) >> 1];
            memcpy(&de,  &de_b, sizeof(half));
            memcpy(&do_, &do_b, sizeof(half));

            half2 lo_e01, lo_e23, hi_e01, hi_e23;
            half2 lo_o01, lo_o23, hi_o01, hi_o23;
            fattn_unpack_q4_u32_to_h2(ue, __half2half2(de),  lo_e01, lo_e23, hi_e01, hi_e23);
            fattn_unpack_q4_u32_to_h2(uo, __half2half2(do_), lo_o01, lo_o23, hi_o01, hi_o23);

            rdna3_h2x4 lo_pair, hi_pair;
            rdna3_pair_h2(lo_e01, lo_o01, lo_pair.v0, lo_pair.v1);
            rdna3_pair_h2(lo_e23, lo_o23, lo_pair.v2, lo_pair.v3);
            rdna3_pair_h2(hi_e01, hi_o01, hi_pair.v0, hi_pair.v1);
            rdna3_pair_h2(hi_e23, hi_o23, hi_pair.v2, hi_pair.v3);

            const int d_lo = ib * QK4_0 + sub4 * 4;
            const int d_hi = d_lo + 16;
            *reinterpret_cast<rdna3_h2x4 *>(&lds_V_f16[kp][d_lo]) = lo_pair;
            *reinterpret_cast<rdna3_h2x4 *>(&lds_V_f16[kp][d_hi]) = hi_pair;
        }
    } else {
        static_assert(type_V == GGML_TYPE_Q8_0, "rdna3_unpack_v_raw_lds_to_f16 supports Q4_0 and Q8_0 only");
#pragma unroll
        for (int c0 = 0; c0 < total_tasks; c0 += NTHREADS) {
            const int c = c0 + tid;
            if (c >= total_tasks) {
                break;
            }
            const int kp  = c >> 4;
            const int ch  = c & 15;
            const int ib  = ch >> 2;
            const int sub = ch & 3;

            const int blk_off = ib * int(sizeof(block_q8_0));
            const int qs_rel  = blk_off + int(sizeof(half)) + sub * 8;
            const int row_e   = (2 * kp + 0) * RDNA3_K_Q8_ROW;
            const int row_o   = (2 * kp + 1) * RDNA3_K_Q8_ROW;

            const uint32_t sh = uint32_t(qs_rel & 3);
            const int dw_e = (row_e + qs_rel) >> 2;
            const int dw_o = (row_o + qs_rel) >> 2;

            const uint32_t we0 = lds_V_raw[dw_e + 0];
            const uint32_t we1 = lds_V_raw[dw_e + 1];
            const uint32_t we2 = lds_V_raw[dw_e + 2];
            const uint32_t wo0 = lds_V_raw[dw_o + 0];
            const uint32_t wo1 = lds_V_raw[dw_o + 1];
            const uint32_t wo2 = lds_V_raw[dw_o + 2];

            const uint32_t ue0 = __builtin_amdgcn_alignbyte(we1, we0, sh);
            const uint32_t ue1 = __builtin_amdgcn_alignbyte(we2, we1, sh);
            const uint32_t uo0 = __builtin_amdgcn_alignbyte(wo1, wo0, sh);
            const uint32_t uo1 = __builtin_amdgcn_alignbyte(wo2, wo1, sh);

            half de, do_;
            const uint16_t de_b = lds_V_u16[(row_e + blk_off) >> 1];
            const uint16_t do_b = lds_V_u16[(row_o + blk_off) >> 1];
            memcpy(&de,  &de_b, sizeof(half));
            memcpy(&do_, &do_b, sizeof(half));

            half2 he0, he1, he2, he3;
            half2 ho0, ho1, ho2, ho3;
            const half2 de_h2 = __half2half2(de);
            const half2 do_h2 = __half2half2(do_);
            fattn_unpack_q8_u32_to_h2(ue0, de_h2, he0, he1);
            fattn_unpack_q8_u32_to_h2(ue1, de_h2, he2, he3);
            fattn_unpack_q8_u32_to_h2(uo0, do_h2, ho0, ho1);
            fattn_unpack_q8_u32_to_h2(uo1, do_h2, ho2, ho3);

            rdna3_h2x4 p0, p1;
            rdna3_pair_h2(he0, ho0, p0.v0, p0.v1);
            rdna3_pair_h2(he1, ho1, p0.v2, p0.v3);
            rdna3_pair_h2(he2, ho2, p1.v0, p1.v1);
            rdna3_pair_h2(he3, ho3, p1.v2, p1.v3);

            const int d_base = ib * QK8_0 + sub * 8;
            *reinterpret_cast<rdna3_h2x4 *>(&lds_V_f16[kp][d_base + 0]) = p0;
            *reinterpret_cast<rdna3_h2x4 *>(&lds_V_f16[kp][d_base + 4]) = p1;
        }
    }
}

template <ggml_type type_V>
struct rdna3_gqa3_lds_storage {
    alignas(16) uint32_t lds_K_raw[RDNA3_GQA3_BK * RDNA3_K_Q8_DW + 4];
    alignas(16) uint32_t lds_V_raw[RDNA3_GQA3_BK * rdna3_v_row_dw<type_V>() + 4];
    alignas(16) half2    lds_V_f16[RDNA3_GQA3_BK / 2][RDNA3_GQA3_D];
};

static __device__ __forceinline__ int32_t rdna3_pack_q8_4(const float4 v, const float inv_d) {
    const int i0 = max(-127, min(127, __float2int_rn(v.x * inv_d)));
    const int i1 = max(-127, min(127, __float2int_rn(v.y * inv_d)));
    const int i2 = max(-127, min(127, __float2int_rn(v.z * inv_d)));
    const int i3 = max(-127, min(127, __float2int_rn(v.w * inv_d)));
    return int32_t(uint32_t(uint8_t(int8_t(i0)))
                 | (uint32_t(uint8_t(int8_t(i1))) << 8)
                 | (uint32_t(uint8_t(int8_t(i2))) << 16)
                 | (uint32_t(uint8_t(int8_t(i3))) << 24));
}

} // namespace

#endif // defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE) && defined(RDNA3)

template <int NQ, int NWARPS, ggml_type type_V, bool USE_Q8_1_QK>
__launch_bounds__(NWARPS * 32, NWARPS == 3 ? 6 : 3)
static __global__ void flash_attn_ext_rdna3_gqa3(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33) {
#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE) && defined(RDNA3)
    static_assert(NQ == 1 || NQ == 2 || NQ == 4 || NQ == 8, "bad NQ");
    static_assert((NQ <= 4 && NWARPS == 3) || (NQ == 8 && NWARPS == 6), "bad NWARPS");
    constexpr int NTHREADS       = NWARPS * 32;
    constexpr int NWARPS_PER_GQA = NWARPS / RDNA3_GQA3_GQA;
    constexpr int Q_PER_WARP     = NQ / NWARPS_PER_GQA;
    constexpr int V_ROW_BYTES    = rdna3_v_row_bytes<type_V>();
    constexpr int K_PREF_N       = ((RDNA3_GQA3_BK * (RDNA3_K_Q8_ROW / 8)) + NTHREADS - 1) / NTHREADS;
    constexpr int V_PREF_N       = ((RDNA3_GQA3_BK * (V_ROW_BYTES    / 8)) + NTHREADS - 1) / NTHREADS;

    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    GGML_UNUSED_VARS(n_head_log2, logit_softcap, ne00, ne03, ne10, ne13, ne31);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    __builtin_assume(lane < 32);
    __builtin_assume(warp < NWARPS);

    const int jt       = blockIdx.x;
    const int split_id = blockIdx.y;
    const int n_splits = gridDim.y;
    const int sequence = blockIdx.z / ne12;
    const int z_KV     = blockIdx.z - sequence * ne12;

    const int gqa_idx  = warp / NWARPS_PER_GQA;
    const int q_half   = warp % NWARPS_PER_GQA;
    const int head     = z_KV * RDNA3_GQA3_GQA + gqa_idx;
    const int q_tile0  = jt * NQ;
    const int q_base   = q_tile0 + q_half * Q_PER_WARP;
    const int n_q      = int(ne01.z);

    // Banded / far-mode ABI decoding.
    const bool banded_bias    = max_bias < 0.0f;
    const int  rel_extent_abs = banded_bias ? int(-max_bias) : 0;
    const int  rel_extent     = (banded_bias && m1 > 1.5f) ? -(rel_extent_abs | ((int(m1) - 2) << 12)) : rel_extent_abs;
    const bool has_q_pos      = banded_bias && m0 < 0.0f;
    const int * GGML_CUDA_RESTRICT q_pos = has_q_pos ? KV_rows_ptr : nullptr;

    const float * GGML_CUDA_RESTRICT sinks_f = (sinks && !banded_bias) ? reinterpret_cast<const float *>(sinks) : nullptr;
    const float * GGML_CUDA_RESTRICT rel_f   = banded_bias
        ? (reinterpret_cast<const float *>(sinks) + int64_t(sequence) * n_q * ne02 * rel_extent_abs)
        : nullptr;

    const int rel_E        = rel_extent < 0 ? ((-rel_extent) & 0xFFF) : rel_extent;
    const int kv_pad       = rel_extent < 0 ? (((-rel_extent) >> 12) & 0xFF) : 0;
    const int kv_rot       = rel_extent < 0 ? ((-rel_extent) >> 20) : 0;
    const int q_off_static = ne11 - kv_pad - n_q;

    const char * K_head = K + nb13 * sequence + nb12 * z_KV;
    const char * V_head = V + nb23 * sequence + nb22 * z_KV;
    const half * mask_h = mask
        ? reinterpret_cast<const half *>(mask + nb33 * (sequence % ne33) + nb32 * (head % ne32))
        : nullptr;
    const int stride_mask = nb31 / int(sizeof(half));

    const bool k_fast_8 = ((nb11 & 7) == 0) && (nb11 > 0) && (nb11 < (1 << 26)) && ((reinterpret_cast<uintptr_t>(K_head) & 7u) == 0u);
    const bool v_fast_8 = ((nb21 & 7) == 0) && (nb21 > 0) && (nb21 < (1 << 26)) && ((reinterpret_cast<uintptr_t>(V_head) & 7u) == 0u);

    // Pre-scale logits by log2(e) so online softmax uses 1-cycle hardware v_exp_f32 (exp2f).
    const float scale_log2 = scale * RDNA3_LOG2E;

    // v5 Q*K lane decomposition:
    //   USE_Q8_1_QK == true : 4 lanes/token x 8 tokens/step x 4 steps = 32 tokens!
    //                         Each lane owns 1 FULL block_q8_0 (32 dims = 8 int32s).
    //                         Reduction across 4 blocks uses ONLY 2 zero-wait DPP adds (xor 1, xor 2) -> ZERO ds_swizzle in Q*K!
    //   USE_Q8_1_QK == false: 8 lanes/token x 4 tokens/step x 8 steps = 32 tokens (16 dims = 8 half2/lane).
    const int g_tok   = USE_Q8_1_QK ? (lane >> 2) : (lane >> 3);
    const int g_lane  = USE_Q8_1_QK ? (lane & 3)  : (lane & 7);
    const int ib_q    = USE_Q8_1_QK ? g_lane      : (g_lane >> 1);
    const int hblk_q  = USE_Q8_1_QK ? 0           : (g_lane & 1);
    const int d_q_off = ib_q * 32 + hblk_q * 16;

    int32_t Q_i32[Q_PER_WARP][USE_Q8_1_QK ? 8 : 1];
    float   Q_d  [Q_PER_WARP];
    half2   Q_h2 [Q_PER_WARP][USE_Q8_1_QK ? 1 : 8];

    int   q_pos_val[Q_PER_WARP];
    float rel_far_val[Q_PER_WARP]; // Already scaled by log2(e).

#pragma unroll
    for (int q = 0; q < Q_PER_WARP; ++q) {
        const int q_idx = q_base + q;
        if (q_idx < n_q) {
            const float * Q_row = reinterpret_cast<const float *>(Q + nb03 * sequence + nb02 * head + nb01 * q_idx) + d_q_off;
            if constexpr (USE_Q8_1_QK) {
                float4 fv[8];
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    fv[i] = *reinterpret_cast<const float4 *>(Q_row + i * 4);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv[i].x), fabsf(fv[i].y)), fmaxf(fabsf(fv[i].z), fabsf(fv[i].w))));
                }
                const float d_q   = amax / 127.0f;
                const float inv_d = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    Q_i32[q][i] = rdna3_pack_q8_4(fv[i], inv_d);
                }
                Q_d[q] = d_q * scale_log2;
            } else {
                const float4 f0 = *reinterpret_cast<const float4 *>(Q_row +  0);
                const float4 f1 = *reinterpret_cast<const float4 *>(Q_row +  4);
                const float4 f2 = *reinterpret_cast<const float4 *>(Q_row +  8);
                const float4 f3 = *reinterpret_cast<const float4 *>(Q_row + 12);
                Q_h2[q][0] = __floats2half2_rn(f0.x * scale_log2, f0.y * scale_log2);
                Q_h2[q][1] = __floats2half2_rn(f0.z * scale_log2, f0.w * scale_log2);
                Q_h2[q][2] = __floats2half2_rn(f1.x * scale_log2, f1.y * scale_log2);
                Q_h2[q][3] = __floats2half2_rn(f1.z * scale_log2, f1.w * scale_log2);
                Q_h2[q][4] = __floats2half2_rn(f2.x * scale_log2, f2.y * scale_log2);
                Q_h2[q][5] = __floats2half2_rn(f2.z * scale_log2, f2.w * scale_log2);
                Q_h2[q][6] = __floats2half2_rn(f3.x * scale_log2, f3.y * scale_log2);
                Q_h2[q][7] = __floats2half2_rn(f3.z * scale_log2, f3.w * scale_log2);
                Q_d[q]     = 0.0f;
            }
            q_pos_val[q]   = q_pos ? q_pos[q_idx] : (q_idx + q_off_static);
            rel_far_val[q] = (rel_f && rel_extent < 0)
                ? (rel_f[(int64_t(q_idx) * ne02 + head) * rel_E + (rel_E - 1)] * RDNA3_LOG2E)
                : 0.0f;
        } else {
            if constexpr (USE_Q8_1_QK) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    Q_i32[q][i] = 0;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    Q_h2[q][i] = make_half2(0.0f, 0.0f);
                }
            }
            Q_d[q]         = 0.0f;
            q_pos_val[q]   = 0;
            rel_far_val[q] = 0.0f;
        }
    }

    int q_pos_min = q_pos_val[0];
#pragma unroll
    for (int q = 1; q < Q_PER_WARP; ++q) {
        if (q_base + q < n_q) {
            q_pos_min = min(q_pos_min, q_pos_val[q]);
        }
    }

    const int total_tiles = (ne11 + RDNA3_GQA3_BK - 1) / RDNA3_GQA3_BK;
    int active_tiles = total_tiles;
    if (KV_max) {
        const int kv_lim = KV_max[sequence * gridDim.x + jt];
        active_tiles = min(total_tiles, (kv_lim + RDNA3_GQA3_BK - 1) / RDNA3_GQA3_BK);
    } else if (!mask && rel_extent < 0 && kv_rot == 0) {
        const int q_end = min(q_tile0 + NQ, n_q);
        int q_tile_max = -1;
        if (q_pos) {
            for (int q = q_tile0; q < q_end; ++q) {
                q_tile_max = max(q_tile_max, q_pos[q]);
            }
        } else if (q_tile0 < q_end) {
            q_tile_max = (q_end - 1) + q_off_static;
        }
        active_tiles = q_tile_max < 0 ? 0 : min(total_tiles, (q_tile_max + RDNA3_GQA3_BK) / RDNA3_GQA3_BK);
    }

    const int tile_start = int((int64_t(split_id)     * active_tiles) / n_splits);
    const int tile_end   = int((int64_t(split_id + 1) * active_tiles) / n_splits);

    float O[Q_PER_WARP][4];
    float row_max[Q_PER_WARP]; // Stored in log2 space during main loop.
    float row_sum[Q_PER_WARP];
#pragma unroll
    for (int q = 0; q < Q_PER_WARP; ++q) {
        O[q][0] = 0.0f; O[q][1] = 0.0f; O[q][2] = 0.0f; O[q][3] = 0.0f;
        row_max[q] = -FLT_MAX / 2.0f;
        row_sum[q] = 0.0f;
    }

    __shared__ rdna3_gqa3_lds_storage<type_V> lds;

    // Token index owned by this lane after Q*K bijection:
    //   USE_Q8_1_QK: tok = g_lane * 8 + g_tok  (partner tok^1 is at lane ^ 4)
    //   FP16 Q     : tok = g_lane * 4 + g_tok  (partner tok^1 is at lane ^ 8)
    const int lane_tok     = USE_Q8_1_QK ? (g_lane * 8 + g_tok) : (g_lane * 4 + g_tok);
    const int k_blk_off    = ib_q * int(sizeof(block_q8_0));
    const int k_qs_rel_off = k_blk_off + int(sizeof(half)) + hblk_q * 16;

    // Prologue: load first tile raw K & V into LDS (100% coalesced 64-bit uint2 loads, strided & contiguous).
    rdna3_u2_pack<K_PREF_N> pref_k;
    rdna3_u2_pack<V_PREF_N> pref_v;
    if (tile_start < tile_end) {
        const int k0 = tile_start * RDNA3_GQA3_BK;
        pref_k = rdna3_prefetch_raw_u2<NTHREADS, RDNA3_K_Q8_ROW>(K_head, nb11, k0, ne11, k_fast_8, tid);
        pref_v = rdna3_prefetch_raw_u2<NTHREADS, V_ROW_BYTES>   (V_head, nb21, k0, ne11, v_fast_8, tid);
        rdna3_commit_raw_to_lds<NTHREADS, RDNA3_K_Q8_ROW>(K_head, nb11, k0, ne11, k_fast_8, pref_k, lds.lds_K_raw, tid);
        rdna3_commit_raw_to_lds<NTHREADS, V_ROW_BYTES>   (V_head, nb21, k0, ne11, v_fast_8, pref_v, lds.lds_V_raw, tid);
        __syncthreads();
    }

    // Software-pipelined main loop (Option P2): 2 barriers/tile, 100% GDDR6 fetch overlap!
    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int k0        = tile * RDNA3_GQA3_BK;
        const bool has_next = (tile + 1 < tile_end);

        // (1) Issue non-blocking 64-bit global prefetch for tile + 1 into VGPRs.
        if (has_next) {
            const int k_next = k0 + RDNA3_GQA3_BK;
            pref_k = rdna3_prefetch_raw_u2<NTHREADS, RDNA3_K_Q8_ROW>(K_head, nb11, k_next, ne11, k_fast_8, tid);
            pref_v = rdna3_prefetch_raw_u2<NTHREADS, V_ROW_BYTES>   (V_head, nb21, k_next, ne11, v_fast_8, tid);
        }

        // (2) Cooperative LDS->LDS unpack of V(tile) into pre-paired lds_V_f16.
        rdna3_unpack_v_raw_lds_to_f16<NTHREADS, type_V>(lds.lds_V_raw, lds.lds_V_f16, tid);

        // (3) Register-level Q*K (from lds_K_raw).
        float S_reg[Q_PER_WARP];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            S_reg[q] = -INFINITY;
        }

        const uint16_t * lds_K_u16 = reinterpret_cast<const uint16_t *>(lds.lds_K_raw);
        if constexpr (USE_Q8_1_QK) {
            // 4 steps x 8 tokens/step = 32 tokens. ZERO ds_swizzle, ZERO lgkmcnt wait in reduction!
            const uint32_t sh = uint32_t(k_qs_rel_off & 3);
            constexpr int qk_unroll = (Q_PER_WARP >= 4) ? 1 : 4;
#pragma unroll qk_unroll
            for (int t = 0; t < 4; ++t) {
                const int tok = 8 * t + g_tok;
                const int row_bytes = tok * RDNA3_K_Q8_ROW;
                const int dw_base   = (row_bytes + k_qs_rel_off) >> 2;

                const uint32_t w0 = lds.lds_K_raw[dw_base + 0];
                const uint32_t w1 = lds.lds_K_raw[dw_base + 1];
                const uint32_t w2 = lds.lds_K_raw[dw_base + 2];
                const uint32_t w3 = lds.lds_K_raw[dw_base + 3];
                const uint32_t w4 = lds.lds_K_raw[dw_base + 4];
                const uint32_t w5 = lds.lds_K_raw[dw_base + 5];
                const uint32_t w6 = lds.lds_K_raw[dw_base + 6];
                const uint32_t w7 = lds.lds_K_raw[dw_base + 7];
                const uint32_t w8 = lds.lds_K_raw[dw_base + 8];

                const int32_t k0_i = int32_t(__builtin_amdgcn_alignbyte(w1, w0, sh));
                const int32_t k1_i = int32_t(__builtin_amdgcn_alignbyte(w2, w1, sh));
                const int32_t k2_i = int32_t(__builtin_amdgcn_alignbyte(w3, w2, sh));
                const int32_t k3_i = int32_t(__builtin_amdgcn_alignbyte(w4, w3, sh));
                const int32_t k4_i = int32_t(__builtin_amdgcn_alignbyte(w5, w4, sh));
                const int32_t k5_i = int32_t(__builtin_amdgcn_alignbyte(w6, w5, sh));
                const int32_t k6_i = int32_t(__builtin_amdgcn_alignbyte(w7, w6, sh));
                const int32_t k7_i = int32_t(__builtin_amdgcn_alignbyte(w8, w7, sh));

                const uint16_t d_bits = lds_K_u16[(row_bytes + k_blk_off) >> 1];
                half d_h;
                memcpy(&d_h, &d_bits, sizeof(half));
                const float d_k = __half2float(d_h);

                const bool take = (g_lane == t);
#pragma unroll
                for (int q = 0; q < Q_PER_WARP; ++q) {
                    int32_t sumi = 0;
                    sumi = ggml_cuda_dp4a(k0_i, Q_i32[q][0], sumi);
                    sumi = ggml_cuda_dp4a(k1_i, Q_i32[q][1], sumi);
                    sumi = ggml_cuda_dp4a(k2_i, Q_i32[q][2], sumi);
                    sumi = ggml_cuda_dp4a(k3_i, Q_i32[q][3], sumi);
                    sumi = ggml_cuda_dp4a(k4_i, Q_i32[q][4], sumi);
                    sumi = ggml_cuda_dp4a(k5_i, Q_i32[q][5], sumi);
                    sumi = ggml_cuda_dp4a(k6_i, Q_i32[q][6], sumi);
                    sumi = ggml_cuda_dp4a(k7_i, Q_i32[q][7], sumi);
                    float dot = float(sumi) * (d_k * Q_d[q]);
                    // 4 blocks (ib=0..3) sit in lanes [4*g_tok .. 4*g_tok+3] -> pure 1-cycle DPP quad reductions!
                    dot += rdna3_shfl_xor_f32<1>(dot);
                    dot += rdna3_shfl_xor_f32<2>(dot);
                    S_reg[q] = take ? dot : S_reg[q];
                }
            }
        } else {
            const uint32_t sh = uint32_t(k_qs_rel_off & 3);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int tok = 4 * t + g_tok;
                const int row_bytes = tok * RDNA3_K_Q8_ROW;
                const int dw_base   = (row_bytes + k_qs_rel_off) >> 2;

                const uint32_t w0 = lds.lds_K_raw[dw_base + 0];
                const uint32_t w1 = lds.lds_K_raw[dw_base + 1];
                const uint32_t w2 = lds.lds_K_raw[dw_base + 2];
                const uint32_t w3 = lds.lds_K_raw[dw_base + 3];
                const uint32_t w4 = lds.lds_K_raw[dw_base + 4];

                const uint32_t k0_u = __builtin_amdgcn_alignbyte(w1, w0, sh);
                const uint32_t k1_u = __builtin_amdgcn_alignbyte(w2, w1, sh);
                const uint32_t k2_u = __builtin_amdgcn_alignbyte(w3, w2, sh);
                const uint32_t k3_u = __builtin_amdgcn_alignbyte(w4, w3, sh);

                const uint16_t d_bits = lds_K_u16[(row_bytes + k_blk_off) >> 1];
                half d_h;
                memcpy(&d_h, &d_bits, sizeof(half));
                const half2 d_h2 = __half2half2(d_h);
                half2 h0, h1, h2, h3, h4, h5, h6, h7;
                fattn_unpack_q8_u32_to_h2(k0_u, d_h2, h0, h1);
                fattn_unpack_q8_u32_to_h2(k1_u, d_h2, h2, h3);
                fattn_unpack_q8_u32_to_h2(k2_u, d_h2, h4, h5);
                fattn_unpack_q8_u32_to_h2(k3_u, d_h2, h6, h7);

                float dot_q[Q_PER_WARP];
#pragma unroll
                for (int q = 0; q < Q_PER_WARP; ++q) {
                    float dot = 0.0f;
                    dot = rdna3_dot2_f32_f16(h0, Q_h2[q][0], dot);
                    dot = rdna3_dot2_f32_f16(h1, Q_h2[q][1], dot);
                    dot = rdna3_dot2_f32_f16(h2, Q_h2[q][2], dot);
                    dot = rdna3_dot2_f32_f16(h3, Q_h2[q][3], dot);
                    dot = rdna3_dot2_f32_f16(h4, Q_h2[q][4], dot);
                    dot = rdna3_dot2_f32_f16(h5, Q_h2[q][5], dot);
                    dot = rdna3_dot2_f32_f16(h6, Q_h2[q][6], dot);
                    dot = rdna3_dot2_f32_f16(h7, Q_h2[q][7], dot);
                    dot += rdna3_shfl_xor_f32<1>(dot);
                    dot += rdna3_shfl_xor_f32<2>(dot);
                    dot_q[q] = dot;
                }
                float swz_q[Q_PER_WARP];
#pragma unroll
                for (int q = 0; q < Q_PER_WARP; ++q) {
                    swz_q[q] = rdna3_shfl_xor_f32<4>(dot_q[q]);
                }
                const bool take = (g_lane == t);
#pragma unroll
                for (int q = 0; q < Q_PER_WARP; ++q) {
                    S_reg[q] = take ? (dot_q[q] + swz_q[q]) : S_reg[q];
                }
            }
        }

        // (4) Bias, mask, and batched 32-token hardware exp2f online softmax.
        const int kv_idx     = k0 + lane_tok;
        const int k_last     = k0 + RDNA3_GQA3_BK - 1;
        const bool one_side  = (kv_rot == 0) || (k0 >= kv_rot) || (k_last < kv_rot);
        const int k_last_log = k_last - kv_rot + (k_last < kv_rot ? ne11 : 0);
        const bool far_fast  = (rel_f != nullptr) && (rel_extent < 0) && (mask_h == nullptr)
                               && (k_last < ne11) && one_side && (q_pos_min - k_last_log >= rel_E - 1);

        if (far_fast) {
#pragma unroll
            for (int q = 0; q < Q_PER_WARP; ++q) {
                S_reg[q] += rel_far_val[q];
            }
        } else {
            const int kv_log = kv_idx - kv_rot + (kv_idx < kv_rot ? ne11 : 0);
#pragma unroll
            for (int q = 0; q < Q_PER_WARP; ++q) {
                const int q_idx = q_base + q;
                if (kv_idx >= ne11 || q_idx >= n_q) {
                    S_reg[q] = -INFINITY;
                } else {
                    if (rel_f) {
                        const int dist = q_pos_val[q] - kv_log;
                        if (dist >= 0 && (rel_extent < 0 || dist < rel_E)) {
                            const int d_clamped = dist < rel_E ? dist : (rel_E - 1);
                            S_reg[q] += rel_f[(int64_t(q_idx) * ne02 + head) * rel_E + d_clamped] * RDNA3_LOG2E;
                        } else if (!mask_h && rel_extent < 0) {
                            S_reg[q] = -INFINITY;
                        }
                    }
                    if (mask_h) {
                        S_reg[q] += __half2float(mask_h[int64_t(q_idx) * stride_mask + kv_idx]) * RDNA3_LOG2E;
                    }
                }
            }
        }

        // Batched max reduction across all Q_PER_WARP queries.
        float m_tile[Q_PER_WARP];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            float m = S_reg[q];
            m = fmaxf(m, rdna3_shfl_xor_f32<1>(m));
            m = fmaxf(m, rdna3_shfl_xor_f32<2>(m));
            m_tile[q] = m;
        }
        float tmp_s[Q_PER_WARP];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<4>(m_tile[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) m_tile[q] = fmaxf(m_tile[q], tmp_s[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<8>(m_tile[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) m_tile[q] = fmaxf(m_tile[q], tmp_s[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<16>(m_tile[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) m_tile[q] = fmaxf(m_tile[q], tmp_s[q]);

        float p_val[Q_PER_WARP];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            if (__builtin_amdgcn_readfirstlane(int(m_tile[q] <= -FLT_MAX / 4.0f))) {
                p_val[q] = 0.0f;
            } else {
                // Warp-uniform scalar branch: >99% of long-context tiles do not raise row_max[q],
                // skipping exp2f(row_max - m_new), row_sum rescale, and 4x O rescale per query.
                if (__builtin_amdgcn_readfirstlane(int(m_tile[q] > row_max[q]))) {
                    const float sc = (row_max[q] > -FLT_MAX / 4.0f) ? exp2f(row_max[q] - m_tile[q]) : 0.0f;
                    row_max[q] = m_tile[q];
                    row_sum[q] *= sc;
                    O[q][0] *= sc;
                    O[q][1] *= sc;
                    O[q][2] *= sc;
                    O[q][3] *= sc;
                }
                p_val[q] = exp2f(S_reg[q] - row_max[q]);
            }
        }

        // Batched partner fetch (xor 4 for USE_Q8_1_QK, xor 8 for FP16_Q) + batched sum reduction.
        constexpr int PARTNER_XOR = USE_Q8_1_QK ? 4 : 8;
        constexpr int OTHER_XOR   = USE_Q8_1_QK ? 8 : 4;
        uint32_t P_pair_u32[Q_PER_WARP];
        float p_sum[Q_PER_WARP];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<PARTNER_XOR>(p_val[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            P_pair_u32[q] = rdna3_h2_to_u32(__floats2half2_rn(p_val[q], tmp_s[q]));
            float s = p_val[q] + tmp_s[q]; // Already merged PARTNER_XOR!
            s += rdna3_shfl_xor_f32<1>(s);
            s += rdna3_shfl_xor_f32<2>(s);
            p_sum[q] = s;
        }
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<OTHER_XOR>(p_sum[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) p_sum[q] += tmp_s[q];
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) tmp_s[q] = rdna3_shfl_xor_f32<16>(p_sum[q]);
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            row_sum[q] += p_sum[q] + tmp_s[q];
        }

        // Barrier A: lds_V_f16 is ready for P*V, and lds_K_raw + lds_V_raw are free to receive tile + 1!
        __syncthreads();

        // (5) Commit prefetched tile + 1 raw K & V into LDS.
        if (has_next) {
            const int k_next = k0 + RDNA3_GQA3_BK;
            rdna3_commit_raw_to_lds<NTHREADS, RDNA3_K_Q8_ROW>(K_head, nb11, k_next, ne11, k_fast_8, pref_k, lds.lds_K_raw, tid);
            rdna3_commit_raw_to_lds<NTHREADS, V_ROW_BYTES>   (V_head, nb21, k_next, ne11, v_fast_8, pref_v, lds.lds_V_raw, tid);
        }

        // (6) P*V via 16 pre-paired half2 token pairs + dual-issue v_dual_dot2acc_f32_f16 -> full FP32 O[q][4].
        constexpr int pv_unroll = (Q_PER_WARP >= 4) ? 4 : 16;
#pragma unroll pv_unroll
        for (int kp = 0; kp < 16; ++kp) {
            const rdna3_h2x4 v4 = *reinterpret_cast<const rdna3_h2x4 *>(&lds.lds_V_f16[kp][lane * 4]);
            const int lane_e = USE_Q8_1_QK
                ? (((2 * kp) & 7) * 4 + ((2 * kp) >> 3))
                : (((2 * kp) & 3) * 8 + ((2 * kp) >> 2));
#pragma unroll
            for (int q = 0; q < Q_PER_WARP; ++q) {
                const uint32_t p_bits = uint32_t(__builtin_amdgcn_readlane(int(P_pair_u32[q]), lane_e));
                const half2 p01 = rdna3_u32_to_h2(p_bits);
                O[q][0] = rdna3_dot2_f32_f16(v4.v0, p01, O[q][0]);
                O[q][1] = rdna3_dot2_f32_f16(v4.v1, p01, O[q][1]);
                O[q][2] = rdna3_dot2_f32_f16(v4.v2, p01, O[q][2]);
                O[q][3] = rdna3_dot2_f32_f16(v4.v3, p01, O[q][3]);
            }
        }

        // Barrier B: P*V finished reading lds_V_f16, and tile + 1 raw K & V commits are visible in LDS.
        if (has_next) {
            __syncthreads();
        }
    }

    // Epilogue: Attention sink (blockIdx.y == 0 only, in log2 space) and output store.
    if ((sinks_f || rel_extent < 0) && split_id == 0) {
        const float sink_log2 = (sinks_f ? sinks_f[head] : 0.0f) * RDNA3_LOG2E;
#pragma unroll
        for (int q = 0; q < Q_PER_WARP; ++q) {
            const float m_new     = fmaxf(row_max[q], sink_log2);
            const float scale_old = (row_max[q] > -FLT_MAX / 4.0f) ? exp2f(row_max[q] - m_new) : 0.0f;
            row_max[q] = m_new;
            row_sum[q] = row_sum[q] * scale_old + exp2f(sink_log2 - m_new);
            O[q][0] *= scale_old;
            O[q][1] *= scale_old;
            O[q][2] *= scale_old;
            O[q][3] *= scale_old;
        }
    }

#pragma unroll
    for (int q = 0; q < Q_PER_WARP; ++q) {
        const int q_idx = q_base + q;
        if (q_idx >= n_q) {
            continue;
        }
        const int64_t row_linear = (int64_t(sequence) * n_q + q_idx) * ne02 + head;
        if (n_splits == 1) {
            float * dst_row = dst + row_linear * RDNA3_GQA3_D + lane * 4;
            float4 out4 = make_float4(
                fattn_normalize(O[q][0], row_sum[q]),
                fattn_normalize(O[q][1], row_sum[q]),
                fattn_normalize(O[q][2], row_sum[q]),
                fattn_normalize(O[q][3], row_sum[q]));
            *reinterpret_cast<float4 *>(dst_row) = out4;
        } else {
            float * dst_part = dst + (row_linear * n_splits + split_id) * RDNA3_GQA3_D + lane * 4;
            *reinterpret_cast<float4 *>(dst_part) = make_float4(O[q][0], O[q][1], O[q][2], O[q][3]);
            if (lane == 0) {
                const float max_ln = (row_max[q] > -FLT_MAX / 4.0f) ? (row_max[q] * RDNA3_LN2) : (-FLT_MAX / 2.0f);
                dst_meta[row_linear * n_splits + split_id] = make_float2(max_ln, row_sum[q]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE) && defined(RDNA3)
}

bool ggml_cuda_flash_attn_ext_rdna3_gqa3_supported(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)
    static const bool enabled = []() {
        const char * e = getenv("GGML_CUDA_INK2_FA_GQA3_REG");
        return !(e && atoi(e) == 0);
    }();
    if (!enabled) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc) || !ggml_cuda_ink2_arch_ok(device)) {
        return false;
    }

    if (dst->op != GGML_OP_FLASH_ATTN_EXT && dst->op != GGML_OP_FLASH_ATTN_EXT_BANDED) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V) {
        return false;
    }

    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128) {
        return false;
    }

    if (K->type != GGML_TYPE_Q8_0 || (V->type != GGML_TYPE_Q4_0 && V->type != GGML_TYPE_Q8_0)) {
        return false;
    }

    if (dst->src[5] != nullptr || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] != 3) {
        return false;
    }

    if ((Q->nb[1] % 16) != 0 || (Q->nb[2] % 16) != 0 || (Q->nb[3] % 16) != 0) {
        return false;
    }

    static const int max_q = []() {
        const char * e = getenv("GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q");
        return e ? atoi(e) : 16;
    }();
    static const int min_kv = []() {
        const char * e = getenv("GGML_CUDA_INK2_FA_GQA3_REG_MIN_KV");
        return e ? atoi(e) : FATTN_KQ_STRIDE;
    }();
    if (Q->ne[1] < 1 || Q->ne[1] > max_q || K->ne[1] < min_kv || K->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }

    if (mask && mask->ne[2] != 1) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (dst->op == GGML_OP_FLASH_ATTN_EXT_BANDED) {
        const ggml_tensor * rel   = dst->src[6];
        const ggml_tensor * q_pos = dst->src[4];
        if (!rel || rel->type != GGML_TYPE_F32 || !ggml_is_contiguous(rel) ||
                rel->ne[3] != Q->ne[3] || rel->ne[0] > (1 << 20)) {
            return false;
        }
        const bool is_far = ((const float *) dst->op_params)[6] != 0.0f;
        if (q_pos) {
            if (!is_far || q_pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(q_pos) || q_pos->ne[0] < Q->ne[1]) {
                return false;
            }
        }
        if (!mask && !is_far) {
            return false;
        }
    }

    return true;
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif // defined(GGML_USE_HIP) && defined(FLASH_ATTN_AVAILABLE)
}

template <int NQ, int NWARPS, ggml_type type_V, bool USE_Q8_1_QK>
static void ggml_cuda_flash_attn_ext_rdna3_gqa3_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    fattn_kernel_t kernel = flash_attn_ext_rdna3_gqa3<NQ, NWARPS, type_V, USE_Q8_1_QK>;
    static const int split_k_env = []() {
        const char * e = getenv("GGML_CUDA_INK2_FA_GQA3_REG_SPLIT_K");
        return e ? atoi(e) : 0;
    }();
    int split_k = split_k_env;
    if (split_k == 0) {
        const int id  = ggml_cuda_get_device();
        const int nsm = ggml_cuda_info().devices[id].nsm;
        const int n_q_tiles   = int((dst->src[0]->ne[1] + NQ - 1) / NQ);
        const int n_tiles_dst = int(n_q_tiles * dst->src[1]->ne[2] * dst->src[0]->ne[3]);
        const int n_kv_tiles  = int((dst->src[1]->ne[1] + 31) / 32);
        if (n_tiles_dst > 0 && n_kv_tiles >= 64) {
            const int target_blocks = nsm * 4;
            split_k = std::max(1, std::min(n_kv_tiles / 8, (target_blocks + n_tiles_dst - 1) / n_tiles_dst));
        }
    }
    launch_fattn<128, NQ, 3>(
        ctx, dst, kernel, NWARPS, /*nbytes_shared=*/0, /*nbatch_fa=*/32,
        /*need_f16_K=*/false, /*need_f16_V=*/false, /*stream_k=*/false, /*use_sparse=*/false,
        /*warp_size=*/32, /*async_kv_preload=*/false, /*live_blocks=*/false,
        /*parallel_blocks_override=*/split_k);
}

template <ggml_type type_V, bool USE_Q8_1_QK>
static void ggml_cuda_flash_attn_ext_rdna3_gqa3_dispatch_nq(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_q = dst->src[0]->ne[1];
    if (n_q == 1) {
        ggml_cuda_flash_attn_ext_rdna3_gqa3_launch<1, 3, type_V, USE_Q8_1_QK>(ctx, dst);
    } else if (n_q <= 2) {
        ggml_cuda_flash_attn_ext_rdna3_gqa3_launch<2, 3, type_V, USE_Q8_1_QK>(ctx, dst);
    } else if (n_q <= 4) {
        ggml_cuda_flash_attn_ext_rdna3_gqa3_launch<4, 3, type_V, USE_Q8_1_QK>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_rdna3_gqa3_launch<8, 6, type_V, USE_Q8_1_QK>(ctx, dst);
    }
}

void ggml_cuda_flash_attn_ext_rdna3_gqa3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * V = dst->src[2];
    static const bool use_fp16_q = []() {
        const char * e = getenv("GGML_CUDA_INK2_FA_GQA3_REG_FP16_Q");
        return e && atoi(e) != 0;
    }();

    if (V->type == GGML_TYPE_Q4_0) {
        if (use_fp16_q) {
            ggml_cuda_flash_attn_ext_rdna3_gqa3_dispatch_nq<GGML_TYPE_Q4_0, false>(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_rdna3_gqa3_dispatch_nq<GGML_TYPE_Q4_0, true>(ctx, dst);
        }
    } else {
        GGML_ASSERT(V->type == GGML_TYPE_Q8_0);
        if (use_fp16_q) {
            ggml_cuda_flash_attn_ext_rdna3_gqa3_dispatch_nq<GGML_TYPE_Q8_0, false>(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_rdna3_gqa3_dispatch_nq<GGML_TYPE_Q8_0, true>(ctx, dst);
        }
    }
}
