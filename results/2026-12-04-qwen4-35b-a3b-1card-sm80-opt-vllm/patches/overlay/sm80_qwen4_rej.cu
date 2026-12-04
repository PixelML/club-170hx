#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint32_t r8_murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}
__device__ __forceinline__ uint32_t r8_murmur3_mix(uint32_t h, uint32_t k) {
    k *= 0xcc9e2d51u;
    k = r8_murmur3_rotl32(k, 15);
    k *= 0x1b873593u;
    h ^= k;
    h = r8_murmur3_rotl32(h, 13);
    return h * 5u + 0xe6546b64u;
}
__device__ __forceinline__ uint32_t r8_murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

// // Round-8 Zero-Spill End-to-End Speculative RejectionSampler (SM80)
// ============================================================================

__device__ __forceinline__ int64_t r8_ld_idx(const void* ptr, int64_t idx, int is_i64) {
    return is_i64
        ? static_cast<const int64_t*>(ptr)[idx]
        : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ int64_t r8_draft_row(int64_t req_state_idx, const void* row_map_ptr, int row_map_is_i64) {
    if (row_map_ptr == nullptr) return req_state_idx;
    if (req_state_idx < 0) return -1;
    return r8_ld_idx(row_map_ptr, req_state_idx, row_map_is_i64);
}

// Bit-exact 10-round Philox-4x32 matching Triton tl_rand32(..., includes_zero=False)
__device__ __forceinline__ float r8_tl_rand32_no_zero(int64_t seed, int64_t offset) {
    uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(offset));
    uint32_t c1 = static_cast<uint32_t>(static_cast<uint64_t>(offset) >> 32);
    uint32_t c2 = 0u, c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(static_cast<uint64_t>(seed));
    uint32_t k1 = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        uint32_t lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        uint32_t lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    int32_t x = static_cast<int32_t>(c0);
    x = (x >> 31) ^ x;
    const float scale = __int_as_float(0x2FFFFFFF);
    return fmaxf(__fmul_rn(__int2float_rn(x), scale), scale);
}

// Bit-exact Murmur3 + degree-8 _log1p_neg_stable Gumbel noise matching vllm gumbel.py
__device__ __forceinline__ float r8_gumbel_py_exact_noise(int64_t seed, int64_t pos, uint32_t key) {
    uint32_t h = 0u;
    h = r8_murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFULL));
    h = r8_murmur3_mix(h, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFULL));
    h = r8_murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFULL));
    h = r8_murmur3_mix(h, key);
    uint32_t random32 = r8_murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(random32 >> 16);
    int32_t lo16 = static_cast<int32_t>(random32 & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f
            + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    float log1p_neg;
    if (u < 0.25f) {
        float poly = 1.0f / 8.0f;
        poly = 1.0f / 7.0f + u * poly;
        poly = 1.0f / 6.0f + u * poly;
        poly = 1.0f / 5.0f + u * poly;
        poly = 1.0f / 4.0f + u * poly;
        poly = 1.0f / 3.0f + u * poly;
        poly = 1.0f / 2.0f + u * poly;
        poly = 1.0f + u * poly;
        log1p_neg = -u * poly;
    } else {
        log1p_neg = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
    }
    return -logf(-log1p_neg);
}

__device__ __forceinline__ float r8_warp_lse32(float m, float s) {
    float gmax = m;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
    }
    float term = (gmax > -INFINITY) ? (s * expf(m - gmax)) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        term += __shfl_xor_sync(0xffffffffu, term, off);
    }
    return (gmax > -INFINITY) ? (gmax + logf(term)) : -INFINITY;
}

__device__ __forceinline__ float r8_cta256_max(float v, float* s_buf, int tid, int warp, int lane) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) s_buf[warp] = v;
    __syncthreads();
    float wv = (tid < 8) ? s_buf[tid] : -INFINITY;
    if (warp == 0) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, off));
        }
        if (tid == 0) s_buf[0] = wv;
    }
    __syncthreads();
    return s_buf[0];
}

__device__ __forceinline__ float r8_cta256_sum(float v, float* s_buf, int tid, int warp, int lane) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_buf[warp] = v;
    __syncthreads();
    float wv = (tid < 8) ? s_buf[tid] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_xor_sync(0xffffffffu, wv, off);
        }
    }
    return wv;
}

__device__ __forceinline__ bool r8_better_val_id(float va, int32_t ida, float vb, int32_t idb) {
    if (vb != vb) {
        return (va == va) ? true : (idb < ida);
    }
    if (va != va) return false;
    return (vb > va) || (vb == va && idb < ida);
}

template <bool T_BF16, bool D_BF16, bool HAS_DRAFT>
__global__ void __launch_bounds__(256, 4) r8_rej_gather_and_local_stats_kernel(
    int64_t* __restrict__ ws_t_argmax,
    float* __restrict__ ws_t_max,
    float* __restrict__ ws_t_sumexp,
    float* __restrict__ ws_d_max,
    float* __restrict__ ws_d_sumexp,
    int32_t* __restrict__ ws_draft_sampled,
    int64_t* __restrict__ ws_pos,
    const void* __restrict__ target_logits,
    const int64_t target_stride,
    const void* __restrict__ draft_logits,
    const int64_t draft_s0,
    const int64_t draft_s1,
    const void* __restrict__ row_map,
    const void* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const void* __restrict__ input_ids,
    const int64_t* __restrict__ positions,
    const void* __restrict__ logits_indices,
    const int32_t* __restrict__ prefill_len,
    const int32_t vocab_size,
    const int32_t num_logits,
    const int32_t vocab_num_blocks,
    const int32_t do_gather,
    const int32_t exp_idx_is_i64,
    const int32_t row_map_is_i64,
    const int32_t input_ids_is_i64,
    const int32_t logits_idx_is_i64)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];

    const int64_t logit_idx = static_cast<int64_t>(blockIdx.x);
    const int32_t block_idx = static_cast<int32_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t draft_step_idx = expanded_local_pos[logit_idx];
    const int64_t req_state_idx = r8_ld_idx(expanded_idx_mapping, logit_idx, exp_idx_is_i64);

    if (do_gather != 0 && block_idx == 0 && tid == 0) {
        int64_t tok_idx = r8_ld_idx(logits_indices, logit_idx, logits_idx_is_i64);
        int64_t tok_id = r8_ld_idx(input_ids, tok_idx, input_ids_is_i64);
        int64_t p = positions[tok_idx];
        int32_t pf_len = (req_state_idx >= 0) ? prefill_len[req_state_idx] : 0;
        bool is_ph = (draft_step_idx > 0) && ((p - static_cast<int64_t>(draft_step_idx)) < static_cast<int64_t>(pf_len));
        ws_draft_sampled[logit_idx] = is_ph ? -1 : static_cast<int32_t>(tok_id);
        ws_pos[logit_idx] = p;
    }

    const int32_t next_lpos = (logit_idx + 1 < num_logits) ? expanded_local_pos[logit_idx + 1] : 0;
    if (next_lpos == 0) return;

    const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
    const int32_t base_col = block_idx * 8192;
    const int64_t out_off = logit_idx * vocab_num_blocks + block_idx;

    if (temp == 0.0f) {
        float best_val = -INFINITY;
        int32_t best_id = base_col + tid;
        const int64_t row_off = logit_idx * target_stride;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int32_t col = base_col + (k << 8) + tid;
            if (col < vocab_size) {
                float v = T_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[row_off + col])
                    : static_cast<const float*>(target_logits)[row_off + col];
                if (r8_better_val_id(best_val, best_id, v, col)) {
                    best_val = v;
                    best_id = col;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_val, off);
            int32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
            if (r8_better_val_id(best_val, best_id, ov, oid)) {
                best_val = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (tid < 8) {
            float v = s_val[tid];
            int32_t id = s_id[tid];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffu, v, off);
                int32_t oid = __shfl_down_sync(0xffu, id, off);
                if (r8_better_val_id(v, id, ov, oid)) {
                    v = ov;
                    id = oid;
                }
            }
            if (tid == 0) {
                ws_t_argmax[out_off] = static_cast<int64_t>(id);
                ws_t_max[out_off] = v;
            }
        }
        return;
    }

    {
        float tv[32];
        float tmax = -INFINITY;
        const int64_t row_off = logit_idx * target_stride;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int32_t col = base_col + (k << 8) + tid;
            float v = -INFINITY;
            if (col < vocab_size) {
                float raw = T_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[row_off + col])
                    : static_cast<const float*>(target_logits)[row_off + col];
                v = raw / temp;
            }
            tv[k] = v;
            tmax = fmaxf(tmax, v);
        }
        float blk_tmax = r8_cta256_max(tmax, s_val, tid, warp, lane);
        float tsum = 0.0f;
        if (blk_tmax > -INFINITY) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (tv[k] > -INFINITY) {
                    tsum += expf(tv[k] - blk_tmax);
                }
            }
        }
        float blk_tsum = r8_cta256_sum(tsum, s_val, tid, warp, lane);
        if (tid == 0) {
            ws_t_max[out_off] = blk_tmax;
            ws_t_sumexp[out_off] = (blk_tmax > -INFINITY) ? blk_tsum : 0.0f;
        }
    }

    if constexpr (HAS_DRAFT) {
        __syncthreads();
        float dv[32];
        float dmax = -INFINITY;
        int64_t crow = r8_draft_row(req_state_idx, row_map, row_map_is_i64);
        if (crow < 0) crow = 0;
        const int64_t drow_off = crow * draft_s0 + static_cast<int64_t>(draft_step_idx) * draft_s1;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int32_t col = base_col + (k << 8) + tid;
            float v = -INFINITY;
            if (col < vocab_size) {
                float raw = D_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(draft_logits)[drow_off + col])
                    : static_cast<const float*>(draft_logits)[drow_off + col];
                if (raw > -INFINITY) v = raw / temp;
            }
            dv[k] = v;
            dmax = fmaxf(dmax, v);
        }
        float blk_dmax = r8_cta256_max(dmax, s_val, tid, warp, lane);
        float dsum = 0.0f;
        if (blk_dmax > -INFINITY) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (dv[k] > -INFINITY) {
                    dsum += expf(dv[k] - blk_dmax);
                }
            }
        }
        float blk_dsum = r8_cta256_sum(dsum, s_val, tid, warp, lane);
        if (tid == 0) {
            ws_d_max[out_off] = blk_dmax;
            ws_d_sumexp[out_off] = (blk_dmax > -INFINITY) ? blk_dsum : 0.0f;
        }
    }
}

template <bool T_BF16, bool D_BF16, bool HAS_DRAFT>
__global__ void __launch_bounds__(32) r8_rej_cum_log_p_kernel(
    float* __restrict__ ws_cum_log_p,
    const void* __restrict__ target_logits,
    const int64_t target_stride,
    const float* __restrict__ ws_t_max,
    const float* __restrict__ ws_t_sumexp,
    const void* __restrict__ draft_sampled_ptr,
    const void* __restrict__ draft_logits,
    const int64_t draft_s0,
    const int64_t draft_s1,
    const void* __restrict__ row_map,
    const float* __restrict__ ws_d_max,
    const float* __restrict__ ws_d_sumexp,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    const float* __restrict__ temp_ptr,
    const int32_t vocab_num_blocks,
    const int32_t idx_map_is_i64,
    const int32_t row_map_is_i64,
    const int32_t draft_sampled_is_i64)
{
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int lane = threadIdx.x;
    const int64_t req_state_idx = r8_ld_idx(idx_mapping, req_idx, idx_map_is_i64);
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t num_draft = end_idx - start_idx - 1;
    const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
    if (temp == 0.0f) return;

    int64_t crow = 0;
    if constexpr (HAS_DRAFT) {
        crow = r8_draft_row(req_state_idx, row_map, row_map_is_i64);
        if (crow < 0) crow = 0;
    }

    float log_p = 0.0f;
    for (int64_t step = 0; step < num_draft; ++step) {
        int64_t logit_idx = start_idx + step;
        int64_t dtok = r8_ld_idx(draft_sampled_ptr, logit_idx + 1, draft_sampled_is_i64);
        if (dtok >= 0) {
            float tm = (lane < vocab_num_blocks) ? ws_t_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
            float ts = (lane < vocab_num_blocks) ? ws_t_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
            float t_lse = r8_warp_lse32(tm, ts);
            float t_val = T_BF16
                ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[logit_idx * target_stride + dtok])
                : static_cast<const float*>(target_logits)[logit_idx * target_stride + dtok];
            float t_lp = (t_val / temp) - t_lse;
            float d_lp = 0.0f;
            if constexpr (HAS_DRAFT) {
                float dm = (lane < vocab_num_blocks) ? ws_d_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
                float ds = (lane < vocab_num_blocks) ? ws_d_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
                float d_lse = r8_warp_lse32(dm, ds);
                float d_val = D_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(draft_logits)[crow * draft_s0 + step * draft_s1 + dtok])
                    : static_cast<const float*>(draft_logits)[crow * draft_s0 + step * draft_s1 + dtok];
                d_lp = (d_val / temp) - d_lse;
            }
            log_p = fminf(log_p + (t_lp - d_lp), 0.0f);
        }
        if (lane == 0) ws_cum_log_p[logit_idx] = log_p;
    }
}

template <bool T_BF16, bool D_BF16>
__global__ void __launch_bounds__(256, 4) r8_rej_local_res_mass_kernel(
    float* __restrict__ ws_res_mass,
    const float* __restrict__ ws_cum_log_p,
    const void* __restrict__ target_logits,
    const int64_t target_stride,
    const float* __restrict__ ws_t_max,
    const float* __restrict__ ws_t_sumexp,
    const void* __restrict__ draft_logits,
    const int64_t draft_s0,
    const int64_t draft_s1,
    const void* __restrict__ row_map,
    const float* __restrict__ ws_d_max,
    const float* __restrict__ ws_d_sumexp,
    const void* __restrict__ draft_sampled_ptr,
    const void* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const int32_t vocab_size,
    const int32_t num_logits,
    const int32_t vocab_num_blocks,
    const int32_t exp_idx_is_i64,
    const int32_t row_map_is_i64,
    const int32_t draft_sampled_is_i64)
{
    __shared__ float s_buf[8];
    __shared__ float s_tlse, s_dlse;

    const int64_t logit_idx = static_cast<int64_t>(blockIdx.x);
    const int32_t block_idx = static_cast<int32_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t draft_step_idx = expanded_local_pos[logit_idx];
    const int32_t next_lpos = (logit_idx + 1 < num_logits) ? expanded_local_pos[logit_idx + 1] : 0;
    if (draft_step_idx == 0 || next_lpos == 0) return;
    if (r8_ld_idx(draft_sampled_ptr, logit_idx + 1, draft_sampled_is_i64) < 0) return;

    const int64_t req_state_idx = r8_ld_idx(expanded_idx_mapping, logit_idx, exp_idx_is_i64);
    const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
    if (temp == 0.0f) return;

    if (warp == 0) {
        float tm = (lane < vocab_num_blocks) ? ws_t_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
        float ts = (lane < vocab_num_blocks) ? ws_t_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
        float tlse = r8_warp_lse32(tm, ts);
        float dm = (lane < vocab_num_blocks) ? ws_d_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
        float ds = (lane < vocab_num_blocks) ? ws_d_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
        float dlse = r8_warp_lse32(dm, ds);
        if (lane == 0) {
            s_tlse = tlse;
            s_dlse = dlse;
        }
    }
    __syncthreads();

    const float tlse = s_tlse;
    const float dlse = s_dlse;
    const float p = expf(ws_cum_log_p[logit_idx - 1]);
    int64_t crow = r8_draft_row(req_state_idx, row_map, row_map_is_i64);
    if (crow < 0) crow = 0;
    const int64_t trow_off = logit_idx * target_stride;
    const int64_t drow_off = crow * draft_s0 + static_cast<int64_t>(draft_step_idx) * draft_s1;
    const int32_t base_col = block_idx * 8192;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        int32_t col = base_col + (k << 8) + tid;
        if (col < vocab_size) {
            float traw = T_BF16
                ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[trow_off + col])
                : static_cast<const float*>(target_logits)[trow_off + col];
            float draw = D_BF16
                ? __bfloat162float(static_cast<const __nv_bfloat16*>(draft_logits)[drow_off + col])
                : static_cast<const float*>(draft_logits)[drow_off + col];
            float mb = (traw > -INFINITY) ? expf((traw / temp) - tlse) : 0.0f;
            float ms = (draw > -INFINITY) ? expf((draw / temp) - dlse) : 0.0f;
            acc += fmaxf(p * mb - ms, 0.0f);
        }
    }
    float total = r8_cta256_sum(acc, s_buf, tid, warp, lane);
    if (tid == 0) {
        ws_res_mass[logit_idx * vocab_num_blocks + block_idx] = total;
    }
}

template <bool T_BF16, bool D_BF16, bool HAS_DRAFT, bool USE_BLOCK_VERIF>
__global__ void __launch_bounds__(32) r8_rej_verify_kernel(
    int64_t* __restrict__ out_sampled,
    const int64_t sampled_stride,
    int32_t* __restrict__ out_num_sampled,
    int32_t* __restrict__ out_num_rejected,
    int32_t* __restrict__ ws_rejected_step,
    float* __restrict__ ws_t_rej_lse,
    float* __restrict__ ws_d_rej_lse,
    const void* __restrict__ target_logits,
    const int64_t target_stride,
    const int64_t* __restrict__ ws_t_argmax,
    const float* __restrict__ ws_t_max,
    const float* __restrict__ ws_t_sumexp,
    const void* __restrict__ draft_sampled_ptr,
    const void* __restrict__ draft_logits,
    const int64_t draft_s0,
    const int64_t draft_s1,
    const void* __restrict__ row_map,
    const float* __restrict__ ws_d_max,
    const float* __restrict__ ws_d_sumexp,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seeds_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ ws_cum_log_p,
    const float* __restrict__ ws_res_mass,
    const int32_t* __restrict__ seq_lens_ptr,
    const int32_t* __restrict__ prefill_len_ptr,
    const int32_t vocab_num_blocks,
    const int32_t do_gather,
    const int32_t idx_map_is_i64,
    const int32_t row_map_is_i64,
    const int32_t draft_sampled_is_i64)
{
    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int lane = threadIdx.x;
    const int64_t req_state_idx = r8_ld_idx(idx_mapping, req_idx, idx_map_is_i64);
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t num_draft_tokens = end_idx - start_idx - 1;
    const int64_t seed = (req_state_idx >= 0) ? seeds_ptr[req_state_idx] : 0LL;
    const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
    const bool is_greedy = (temp == 0.0f);

    int64_t crow = 0;
    if constexpr (HAS_DRAFT) {
        crow = r8_draft_row(req_state_idx, row_map, row_map_is_i64);
        if (crow < 0) crow = 0;
    }

    int64_t accepted_length = 0;
    float target_lse = 0.0f;
    float draft_lse = 0.0f;
    bool verifying = true;

    for (int64_t i = 0; i < num_draft_tokens; ++i) {
        const int64_t logit_idx = start_idx + i;
        const int64_t raw_draft = r8_ld_idx(draft_sampled_ptr, logit_idx + 1, draft_sampled_is_i64);
        const bool is_valid_draft = (raw_draft >= 0);
        const int64_t draft_tok = is_valid_draft ? raw_draft : 0;
        if (!is_greedy) {
            verifying = verifying && is_valid_draft;
        }
        if (verifying) {
            int64_t target_argmax = 0;
            bool accepted = false;
            const int64_t p = pos_ptr[logit_idx];
            const int64_t step_seed = USE_BLOCK_VERIF ? (seed ^ (i << 32)) : seed;
            const float u = r8_tl_rand32_no_zero(step_seed, p);

            if (is_greedy) {
                float mv = -INFINITY;
                int32_t mb = (lane < vocab_num_blocks) ? lane : 0x7fffffff;
                if (lane < vocab_num_blocks) {
                    float raw_mv = ws_t_max[logit_idx * vocab_num_blocks + lane];
                    mv = (raw_mv != raw_mv) ? -INFINITY : raw_mv;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float omv = __shfl_xor_sync(0xffffffffu, mv, off);
                    int32_t omb = __shfl_xor_sync(0xffffffffu, mb, off);
                    if (omv > mv || (omv == mv && omb < mb)) {
                        mv = omv;
                        mb = omb;
                    }
                }
                target_argmax = ws_t_argmax[logit_idx * vocab_num_blocks + mb];
                accepted = (target_argmax == draft_tok) && is_valid_draft;
            } else if constexpr (USE_BLOCK_VERIF) {
                float prefix_joint_ratio = expf(ws_cum_log_p[logit_idx]);
                int64_t next_draft = (i < num_draft_tokens - 1)
                    ? r8_ld_idx(draft_sampled_ptr, logit_idx + 2, draft_sampled_is_i64)
                    : -1;
                float h;
                if (next_draft >= 0) {
                    float res_mass;
                    if constexpr (HAS_DRAFT) {
                        float part = (lane < vocab_num_blocks) ? ws_res_mass[(logit_idx + 1) * vocab_num_blocks + lane] : 0.0f;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            part += __shfl_xor_sync(0xffffffffu, part, off);
                        }
                        res_mass = part;
                    } else {
                        float tm = (lane < vocab_num_blocks) ? ws_t_max[(logit_idx + 1) * vocab_num_blocks + lane] : -INFINITY;
                        float ts = (lane < vocab_num_blocks) ? ws_t_sumexp[(logit_idx + 1) * vocab_num_blocks + lane] : 0.0f;
                        float tlse_next = r8_warp_lse32(tm, ts);
                        float t_val = T_BF16
                            ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[(logit_idx + 1) * target_stride + next_draft])
                            : static_cast<const float*>(target_logits)[(logit_idx + 1) * target_stride + next_draft];
                        float mb = expf((t_val / temp) - tlse_next);
                        res_mass = prefix_joint_ratio * (1.0f - mb);
                    }
                    float denom = res_mass + 1.0f - prefix_joint_ratio;
                    h = (denom > 0.0f) ? (res_mass / denom) : 1.0f;
                } else {
                    h = prefix_joint_ratio;
                }
                if (u <= h) accepted_length = i + 1;
                if (lane == 0) out_sampled[req_idx * sampled_stride + i] = draft_tok;
            } else {
                float tm = (lane < vocab_num_blocks) ? ws_t_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
                float ts = (lane < vocab_num_blocks) ? ws_t_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
                float step_tlse = r8_warp_lse32(tm, ts);
                float t_logit = -INFINITY;
                if (is_valid_draft) {
                    float traw = T_BF16
                        ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[logit_idx * target_stride + draft_tok])
                        : static_cast<const float*>(target_logits)[logit_idx * target_stride + draft_tok];
                    t_logit = traw / temp;
                }
                float t_lp = t_logit - step_tlse;
                float d_lp = 0.0f;
                float step_dlse = 0.0f;
                if constexpr (HAS_DRAFT) {
                    float dm = (lane < vocab_num_blocks) ? ws_d_max[logit_idx * vocab_num_blocks + lane] : -INFINITY;
                    float ds = (lane < vocab_num_blocks) ? ws_d_sumexp[logit_idx * vocab_num_blocks + lane] : 0.0f;
                    step_dlse = r8_warp_lse32(dm, ds);
                    float d_logit = -INFINITY;
                    if (is_valid_draft) {
                        float draw = D_BF16
                            ? __bfloat162float(static_cast<const __nv_bfloat16*>(draft_logits)[crow * draft_s0 + i * draft_s1 + draft_tok])
                            : static_cast<const float*>(draft_logits)[crow * draft_s0 + i * draft_s1 + draft_tok];
                        d_logit = draw / temp;
                    }
                    d_lp = d_logit - step_dlse;
                }
                target_lse = step_tlse;
                draft_lse = step_dlse;
                accepted = (t_lp > (logf(u) + d_lp));
            }

            if (!USE_BLOCK_VERIF || is_greedy) {
                verifying = accepted;
                if (accepted) accepted_length += 1;
                if (lane == 0) {
                    out_sampled[req_idx * sampled_stride + i] = (is_greedy && !accepted) ? target_argmax : draft_tok;
                }
            }
        }
    }

    if constexpr (USE_BLOCK_VERIF) {
        if (!is_greedy && accepted_length < num_draft_tokens) {
            int64_t rej_idx = start_idx + accepted_length;
            float tm = (lane < vocab_num_blocks) ? ws_t_max[rej_idx * vocab_num_blocks + lane] : -INFINITY;
            float ts = (lane < vocab_num_blocks) ? ws_t_sumexp[rej_idx * vocab_num_blocks + lane] : 0.0f;
            target_lse = r8_warp_lse32(tm, ts);
            if constexpr (HAS_DRAFT) {
                float dm = (lane < vocab_num_blocks) ? ws_d_max[rej_idx * vocab_num_blocks + lane] : -INFINITY;
                float ds = (lane < vocab_num_blocks) ? ws_d_sumexp[rej_idx * vocab_num_blocks + lane] : 0.0f;
                draft_lse = r8_warp_lse32(dm, ds);
            }
        }
    }

    if (lane == 0) {
        ws_rejected_step[req_idx] = static_cast<int32_t>(accepted_length);
        ws_t_rej_lse[req_idx] = target_lse;
        ws_d_rej_lse[req_idx] = draft_lse;
        int32_t ns_raw = static_cast<int32_t>(accepted_length + 1);
        if (do_gather != 0) {
            int32_t pf_len = (req_state_idx >= 0) ? prefill_len_ptr[req_state_idx] : 0;
            bool is_chunked = (seq_lens_ptr[req_idx] < pf_len);
            int32_t ns = is_chunked ? 0 : ns_raw;
            int32_t nr = is_chunked ? 0 : (static_cast<int32_t>(end_idx - start_idx) - ns);
            out_num_sampled[req_idx] = ns;
            out_num_rejected[req_idx] = nr;
        } else {
            out_num_sampled[req_idx] = ns_raw;
        }
    }
}

template <bool T_BF16, bool D_BF16, bool HAS_DRAFT, bool USE_BLOCK_VERIF>
__global__ void __launch_bounds__(256, 4) r8_rej_resample_and_insert_kernel(
    int64_t* __restrict__ out_sampled,
    const int64_t sampled_stride,
    int64_t* __restrict__ ws_r_argmax,
    float* __restrict__ ws_r_max,
    int32_t* __restrict__ ws_r_cnt,
    const void* __restrict__ target_logits,
    const int64_t target_stride,
    const float* __restrict__ ws_t_rej_lse,
    const void* __restrict__ draft_logits,
    const int64_t draft_s0,
    const int64_t draft_s1,
    const void* __restrict__ row_map,
    const float* __restrict__ ws_d_rej_lse,
    const int32_t* __restrict__ ws_rejected_step,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ expanded_idx_mapping,
    const void* __restrict__ draft_sampled_ptr,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seeds_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ ws_cum_log_p,
    const int32_t vocab_size,
    const int32_t resample_num_blocks,
    const int32_t exp_idx_is_i64,
    const int32_t row_map_is_i64,
    const int32_t draft_sampled_is_i64)
{
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ int s_is_last;

    const int32_t req_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t block_idx = static_cast<int32_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t resample_idx = ws_rejected_step[req_idx];
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t resample_token_idx = start_idx + resample_idx;
    const int64_t req_state_idx = r8_ld_idx(expanded_idx_mapping, resample_token_idx, exp_idx_is_i64);
    const bool is_valid_req = (req_state_idx >= 0);

    const float temp = is_valid_req ? temp_ptr[req_state_idx] : 0.0f;
    const bool is_bonus = (resample_token_idx == end_idx - 1);
    if (temp == 0.0f && !is_bonus) return;

    const int64_t rejected_draft_tok = (!is_bonus)
        ? r8_ld_idx(draft_sampled_ptr, resample_token_idx + 1, draft_sampled_is_i64)
        : 0;
    const bool is_valid_rejected_draft = (rejected_draft_tok >= 0);

    const int64_t seed = is_valid_req ? seeds_ptr[req_state_idx] : 0LL;
    const int64_t p = pos_ptr[resample_token_idx];
    const float t_lse = ws_t_rej_lse[req_idx];
    const float d_lse = ws_d_rej_lse[req_idx];
    float log_p_tau = 0.0f;
    if constexpr (USE_BLOCK_VERIF) {
        if (resample_idx > 0) {
            log_p_tau = ws_cum_log_p[resample_token_idx - 1];
        }
    }
    int64_t crow = 0;
    if constexpr (HAS_DRAFT) {
        crow = r8_draft_row(req_state_idx, row_map, row_map_is_i64);
        if (crow < 0) crow = 0;
    }

    const int32_t base_col = block_idx * 1024;
    const int64_t trow_off = resample_token_idx * target_stride;
    const int64_t drow_off = crow * draft_s0 + resample_idx * draft_s1;

    float best_val = -INFINITY;
    int32_t best_id = base_col + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int32_t col = base_col + (k << 8) + tid;
        if (col < vocab_size) {
            float t_val = T_BF16
                ? __bfloat162float(static_cast<const __nv_bfloat16*>(target_logits)[trow_off + col])
                : static_cast<const float*>(target_logits)[trow_off + col];
            if (temp != 0.0f) t_val = t_val / temp;

            float res_logit;
            if (is_bonus || !is_valid_rejected_draft) {
                res_logit = t_val;
            } else if constexpr (HAS_DRAFT) {
                float d_val = D_BF16
                    ? __bfloat162float(static_cast<const __nv_bfloat16*>(draft_logits)[drow_off + col])
                    : static_cast<const float*>(draft_logits)[drow_off + col];
                float t_lp = (t_val - t_lse) + log_p_tau;
                if (d_val > -INFINITY) {
                    float d_lp = (d_val / temp) - d_lse;
                    float ratio = expf(d_lp - t_lp);
                    res_logit = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : -INFINITY;
                } else {
                    res_logit = t_lp;
                }
            } else {
                res_logit = (static_cast<int64_t>(col) != rejected_draft_tok) ? t_val : -INFINITY;
            }

            float score = (temp != 0.0f)
                ? (res_logit + r8_gumbel_py_exact_noise(seed, p, static_cast<uint32_t>(col)))
                : res_logit;
            if (r8_better_val_id(best_val, best_id, score, col)) {
                best_val = score;
                best_id = col;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_val, off);
        int32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
        if (r8_better_val_id(best_val, best_id, ov, oid)) {
            best_val = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (tid < 8) {
        float v = s_val[tid];
        int32_t id = s_id[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffu, v, off);
            int32_t oid = __shfl_down_sync(0xffu, id, off);
            if (r8_better_val_id(v, id, ov, oid)) {
                v = ov;
                id = oid;
            }
        }
        if (tid == 0) {
            ws_r_max[req_idx * resample_num_blocks + block_idx] = v;
            ws_r_argmax[req_idx * resample_num_blocks + block_idx] = static_cast<int64_t>(id);
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int prev = atomicAdd(&ws_r_cnt[req_idx], 1);
        int target = static_cast<int>(gridDim.y) - 1;
        s_is_last = (prev == target) ? 1 : 0;
        if (prev == target) atomicExch(&ws_r_cnt[req_idx], 0);
    }
    __syncthreads();
    if (!s_is_last) return;

    float mv = -INFINITY;
    int32_t mb = (tid < resample_num_blocks) ? tid : 0x7fffffff;
    if (tid < resample_num_blocks) {
        float raw_mv = ws_r_max[req_idx * resample_num_blocks + tid];
        mv = (raw_mv != raw_mv) ? -INFINITY : raw_mv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float omv = __shfl_down_sync(0xffffffffu, mv, off);
        int32_t omb = __shfl_down_sync(0xffffffffu, mb, off);
        if (omv > mv || (omv == mv && omb < mb)) {
            mv = omv;
            mb = omb;
        }
    }
    if (lane == 0) {
        s_val[warp] = mv;
        s_id[warp] = mb;
    }
    __syncthreads();
    if (tid < 8) {
        float v = s_val[tid];
        int32_t b = s_id[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffu, v, off);
            int32_t ob = __shfl_down_sync(0xffu, b, off);
            if (ov > v || (ov == v && ob < b)) {
                v = ov;
                b = ob;
            }
        }
        if (tid == 0) {
            out_sampled[req_idx * sampled_stride + resample_idx] =
                ws_r_argmax[req_idx * resample_num_blocks + b];
        }
    }
}

template <bool T_BF16, bool D_BF16, bool HAS_DRAFT, bool USE_BLOCK_VERIF>
static void dispatch_r8_rej_pipeline(
    int64_t* out_sampled,
    int64_t sampled_stride,
    int32_t* out_num_sampled,
    int32_t* out_num_rejected,
    int64_t* ws_t_argmax,
    float* ws_t_max,
    float* ws_t_sumexp,
    float* ws_d_max,
    float* ws_d_sumexp,
    float* ws_cum_log_p,
    float* ws_res_mass,
    int32_t* ws_rejected_step,
    float* ws_t_rej_lse,
    float* ws_d_rej_lse,
    int64_t* ws_r_argmax,
    float* ws_r_max,
    int32_t* ws_r_cnt,
    int32_t* ws_draft_sampled,
    int64_t* ws_pos,
    const void* target_logits,
    int64_t target_stride,
    const void* draft_logits,
    int64_t draft_s0,
    int64_t draft_s1,
    const void* row_map,
    const void* draft_sampled_in,
    const int64_t* pos_in,
    const int32_t* cu_num_logits,
    const void* idx_mapping,
    const void* expanded_idx_mapping,
    const int32_t* expanded_local_pos,
    const float* temp_ptr,
    const int64_t* seeds_ptr,
    const void* input_ids,
    const int64_t* positions,
    const void* logits_indices,
    const int32_t* prefill_len,
    const int32_t* seq_lens,
    int32_t num_reqs,
    int32_t num_logits,
    int32_t vocab_size,
    int32_t vocab_num_blocks,
    int32_t resample_num_blocks,
    int32_t do_gather,
    int32_t idx_map_is_i64,
    int32_t exp_idx_is_i64,
    int32_t row_map_is_i64,
    int32_t input_ids_is_i64,
    int32_t logits_idx_is_i64,
    int32_t draft_sampled_is_i64,
    cudaStream_t stream)
{
    dim3 stats_grid(static_cast<unsigned int>(num_logits), static_cast<unsigned int>(vocab_num_blocks));
    r8_rej_gather_and_local_stats_kernel<T_BF16, D_BF16, HAS_DRAFT><<<stats_grid, 256, 0, stream>>>(
        ws_t_argmax, ws_t_max, ws_t_sumexp, ws_d_max, ws_d_sumexp,
        ws_draft_sampled, ws_pos,
        target_logits, target_stride,
        draft_logits, draft_s0, draft_s1, row_map,
        expanded_idx_mapping, expanded_local_pos, temp_ptr,
        input_ids, positions, logits_indices, prefill_len,
        vocab_size, num_logits, vocab_num_blocks,
        do_gather, exp_idx_is_i64, row_map_is_i64, input_ids_is_i64, logits_idx_is_i64);

    const void* eff_draft_sampled = (do_gather != 0) ? static_cast<const void*>(ws_draft_sampled) : draft_sampled_in;
    const int64_t* eff_pos = (do_gather != 0) ? ws_pos : pos_in;
    const int32_t eff_ds_i64 = (do_gather != 0) ? 0 : draft_sampled_is_i64;

    if constexpr (USE_BLOCK_VERIF) {
        r8_rej_cum_log_p_kernel<T_BF16, D_BF16, HAS_DRAFT><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
            ws_cum_log_p, target_logits, target_stride, ws_t_max, ws_t_sumexp,
            eff_draft_sampled, draft_logits, draft_s0, draft_s1, row_map, ws_d_max, ws_d_sumexp,
            cu_num_logits, idx_mapping, temp_ptr, vocab_num_blocks,
            idx_map_is_i64, row_map_is_i64, eff_ds_i64);
        if constexpr (HAS_DRAFT) {
            r8_rej_local_res_mass_kernel<T_BF16, D_BF16><<<stats_grid, 256, 0, stream>>>(
                ws_res_mass, ws_cum_log_p, target_logits, target_stride, ws_t_max, ws_t_sumexp,
                draft_logits, draft_s0, draft_s1, row_map, ws_d_max, ws_d_sumexp,
                eff_draft_sampled, expanded_idx_mapping, expanded_local_pos, temp_ptr,
                vocab_size, num_logits, vocab_num_blocks,
                exp_idx_is_i64, row_map_is_i64, eff_ds_i64);
        }
    }

    r8_rej_verify_kernel<T_BF16, D_BF16, HAS_DRAFT, USE_BLOCK_VERIF><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
        out_sampled, sampled_stride, out_num_sampled, out_num_rejected,
        ws_rejected_step, ws_t_rej_lse, ws_d_rej_lse,
        target_logits, target_stride, ws_t_argmax, ws_t_max, ws_t_sumexp,
        eff_draft_sampled, draft_logits, draft_s0, draft_s1, row_map, ws_d_max, ws_d_sumexp,
        cu_num_logits, idx_mapping, temp_ptr, seeds_ptr, eff_pos,
        ws_cum_log_p, ws_res_mass, seq_lens, prefill_len,
        vocab_num_blocks, do_gather, idx_map_is_i64, row_map_is_i64, eff_ds_i64);

    dim3 res_grid(static_cast<unsigned int>(num_reqs), static_cast<unsigned int>(resample_num_blocks));
    r8_rej_resample_and_insert_kernel<T_BF16, D_BF16, HAS_DRAFT, USE_BLOCK_VERIF><<<res_grid, 256, 0, stream>>>(
        out_sampled, sampled_stride, ws_r_argmax, ws_r_max, ws_r_cnt,
        target_logits, target_stride, ws_t_rej_lse,
        draft_logits, draft_s0, draft_s1, row_map, ws_d_rej_lse,
        ws_rejected_step, cu_num_logits, expanded_idx_mapping,
        eff_draft_sampled, temp_ptr, seeds_ptr, eff_pos, ws_cum_log_p,
        vocab_size, resample_num_blocks,
        exp_idx_is_i64, row_map_is_i64, eff_ds_i64);
}

extern "C" void launch_sm80_rejection_sampler_r8(
    void* out_sampled,
    int64_t sampled_stride,
    void* out_num_sampled,
    void* out_num_rejected,
    void* ws_t_argmax,
    void* ws_t_max,
    void* ws_t_sumexp,
    void* ws_d_max,
    void* ws_d_sumexp,
    void* ws_cum_log_p,
    void* ws_res_mass,
    void* ws_rejected_step,
    void* ws_t_rej_lse,
    void* ws_d_rej_lse,
    void* ws_r_argmax,
    void* ws_r_max,
    void* ws_r_cnt,
    void* ws_draft_sampled,
    void* ws_pos,
    const void* target_logits,
    int64_t target_stride,
    const void* draft_logits,
    int64_t draft_s0,
    int64_t draft_s1,
    const void* row_map,
    const void* draft_sampled_in,
    const void* pos_in,
    const void* cu_num_logits,
    const void* idx_mapping,
    const void* expanded_idx_mapping,
    const void* expanded_local_pos,
    const void* temp_ptr,
    const void* seeds_ptr,
    const void* input_ids,
    const void* positions,
    const void* logits_indices,
    const void* prefill_len,
    const void* seq_lens,
    int32_t num_reqs,
    int32_t num_logits,
    int32_t vocab_size,
    int32_t vocab_num_blocks,
    int32_t resample_num_blocks,
    int32_t target_is_bf16,
    int32_t draft_is_bf16,
    int32_t has_draft,
    int32_t use_block_verif,
    int32_t do_gather,
    int32_t idx_map_is_i64,
    int32_t exp_idx_is_i64,
    int32_t row_map_is_i64,
    int32_t input_ids_is_i64,
    int32_t logits_idx_is_i64,
    int32_t draft_sampled_is_i64,
    void* stream_ptr)
{
    if (num_reqs <= 0 || num_logits <= 0 || vocab_size <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    int mode = ((target_is_bf16 ? 1 : 0) << 3)
             | ((draft_is_bf16 ? 1 : 0) << 2)
             | ((has_draft ? 1 : 0) << 1)
             | (use_block_verif ? 1 : 0);

    #define R8_REJ_CASE(M_BITS, TB, DB, HD, BV) \
        case M_BITS: \
            dispatch_r8_rej_pipeline<TB, DB, HD, BV>( \
                static_cast<int64_t*>(out_sampled), sampled_stride, \
                static_cast<int32_t*>(out_num_sampled), static_cast<int32_t*>(out_num_rejected), \
                static_cast<int64_t*>(ws_t_argmax), static_cast<float*>(ws_t_max), static_cast<float*>(ws_t_sumexp), \
                static_cast<float*>(ws_d_max), static_cast<float*>(ws_d_sumexp), \
                static_cast<float*>(ws_cum_log_p), static_cast<float*>(ws_res_mass), \
                static_cast<int32_t*>(ws_rejected_step), static_cast<float*>(ws_t_rej_lse), static_cast<float*>(ws_d_rej_lse), \
                static_cast<int64_t*>(ws_r_argmax), static_cast<float*>(ws_r_max), static_cast<int32_t*>(ws_r_cnt), \
                static_cast<int32_t*>(ws_draft_sampled), static_cast<int64_t*>(ws_pos), \
                target_logits, target_stride, draft_logits, draft_s0, draft_s1, row_map, \
                draft_sampled_in, static_cast<const int64_t*>(pos_in), \
                static_cast<const int32_t*>(cu_num_logits), idx_mapping, expanded_idx_mapping, \
                static_cast<const int32_t*>(expanded_local_pos), \
                static_cast<const float*>(temp_ptr), static_cast<const int64_t*>(seeds_ptr), \
                input_ids, static_cast<const int64_t*>(positions), logits_indices, \
                static_cast<const int32_t*>(prefill_len), static_cast<const int32_t*>(seq_lens), \
                num_reqs, num_logits, vocab_size, vocab_num_blocks, resample_num_blocks, \
                do_gather, idx_map_is_i64, exp_idx_is_i64, row_map_is_i64, \
                input_ids_is_i64, logits_idx_is_i64, draft_sampled_is_i64, stream); \
            break;

    switch (mode) {
        R8_REJ_CASE( 0, false, false, false, false)
        R8_REJ_CASE( 1, false, false, false, true)
        R8_REJ_CASE( 2, false, false, true,  false)
        R8_REJ_CASE( 3, false, false, true,  true)
        R8_REJ_CASE( 4, false, true,  false, false)
        R8_REJ_CASE( 5, false, true,  false, true)
        R8_REJ_CASE( 6, false, true,  true,  false)
        R8_REJ_CASE( 7, false, true,  true,  true)
        R8_REJ_CASE( 8, true,  false, false, false)
        R8_REJ_CASE( 9, true,  false, false, true)
        R8_REJ_CASE(10, true,  false, true,  false)
        R8_REJ_CASE(11, true,  false, true,  true)
        R8_REJ_CASE(12, true,  true,  false, false)
        R8_REJ_CASE(13, true,  true,  false, true)
        R8_REJ_CASE(14, true,  true,  true,  false)
        R8_REJ_CASE(15, true,  true,  true,  true)
    }
    #undef R8_REJ_CASE
}
