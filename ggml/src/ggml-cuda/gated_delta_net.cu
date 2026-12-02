#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = __ldg(beta_t);

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = __ldg(k_t + i);
            q_reg[r] = __ldg(q_t + i);
        }

        if constexpr (!KDA) {
            const float g_val = expf(__ldg(g_t));

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (__ldg(v_t + col) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            float g_reg[rows_per_lane];
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                g_reg[r] = expf(__ldg(g_t + i));
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (__ldg(v_t + col) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <int n_vec, int lanes_per_col>
static __device__ __forceinline__ void p104_gdn_f4_step(
        float4 (&s_shard)[n_vec],
        const float4 (&k_reg)[n_vec],
        const float4 (&q_reg)[n_vec],
        const float g_val,
        const float beta_val,
        const float v_col,
        const float scale,
        const int lane_in_col,
        const int col,
        float * __restrict__ attn_data) {
    float kv_shard = 0.f;
#pragma unroll
    for (int c = 0; c < n_vec; ++c) {
        kv_shard += s_shard[c].x * k_reg[c].x + s_shard[c].y * k_reg[c].y
                  + s_shard[c].z * k_reg[c].z + s_shard[c].w * k_reg[c].w;
    }
    const float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);
    const float delta  = (v_col - g_val * kv_col) * beta_val;

    float attn_partial = 0.f;
#pragma unroll
    for (int c = 0; c < n_vec; ++c) {
        s_shard[c].x = g_val * s_shard[c].x + k_reg[c].x * delta;
        s_shard[c].y = g_val * s_shard[c].y + k_reg[c].y * delta;
        s_shard[c].z = g_val * s_shard[c].z + k_reg[c].z * delta;
        s_shard[c].w = g_val * s_shard[c].w + k_reg[c].w * delta;
        attn_partial += s_shard[c].x * q_reg[c].x + s_shard[c].y * q_reg[c].y
                      + s_shard[c].z * q_reg[c].z + s_shard[c].w * q_reg[c].w;
    }
    const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);
    if (lane_in_col == 0) {
        attn_data[col] = attn_col * scale;
    }
}

template <bool ro_state>
__global__ void __launch_bounds__(128, 4)
gated_delta_net_pascal_f4_n1(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state,
        int64_t       H,
        int64_t       sq1,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale) {
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int n_vec         = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col         = (blockIdx.z * blockDim.y + warp) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_head    = q + iq3 * sq3 + iq1 * sq1;
    const float * k_head    = k + iq3 * sq3 + iq1 * sq1;
    const float * v_head    = v + sequence * sv3 + h_idx * sv1;
    const float * g_head    = g + sequence * sb3 + h_idx * sb1;
    const float * b_head    = beta + sequence * sb3 + h_idx * sb1;

    const int64_t s_base    = (sequence * H + h_idx) * S_v * S_v;
    const float * s_in      = curr_state + s_base + col * S_v;
    float *       s_out     = state + s_base + col * S_v;
    float *       attn_data = dst + (sequence * H + h_idx) * S_v;

    float4 s_shard[n_vec];
    float4 k_reg[n_vec];
    float4 q_reg[n_vec];
#pragma unroll
    for (int c = 0; c < n_vec; ++c) {
        const int d4 = c * lanes_per_col + lane_in_col;
        const float4 * sp = reinterpret_cast<const float4 *>(s_in) + d4;
        if constexpr (ro_state) {
            s_shard[c] = __ldg(sp);
        } else {
            s_shard[c] = *sp;
        }
        k_reg[c] = __ldg(reinterpret_cast<const float4 *>(k_head) + d4);
        q_reg[c] = __ldg(reinterpret_cast<const float4 *>(q_head) + d4);
    }

    const float g_val    = expf(__ldg(g_head));
    const float beta_val = __ldg(b_head);
    const float v_col    = __ldg(v_head + col);

    p104_gdn_f4_step<n_vec, lanes_per_col>(
        s_shard, k_reg, q_reg, g_val, beta_val, v_col, scale, lane_in_col, col, attn_data);

#pragma unroll
    for (int c = 0; c < n_vec; ++c) {
        const int d4 = c * lanes_per_col + lane_in_col;
        *(reinterpret_cast<float4 *>(s_out) + d4) = s_shard[c];
    }
}

template <bool keep_rs_t>
__global__ void __launch_bounds__(128, 4)
gated_delta_net_pascal_f4(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       n_seqs,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        int64_t       state_slot_stride,
        int           K) {
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int n_vec         = 4; // 4 * float4 = 16 floats/lane
    constexpr int T_TILE        = 8;

    __shared__ float4 q_s[T_TILE][32];
    __shared__ float4 k_s[T_TILE][32];
    __shared__ float  g_s[T_TILE];
    __shared__ float  b_s[T_TILE];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int n_thr       = 32 * blockDim.y;
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col         = (blockIdx.z * blockDim.y + warp) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const float * q_head    = q + iq3 * sq3 + iq1 * sq1;
    const float * k_head    = k + iq3 * sq3 + iq1 * sq1;
    const float * v_head    = v + sequence * sv3 + h_idx * sv1;
    const float * g_head    = g + sequence * sb3 + h_idx * sb1;
    const float * b_head    = beta + sequence * sb3 + h_idx * sb1;

    const int64_t s_base    = (sequence * H + h_idx) * S_v * S_v;
    const float * s_in      = curr_state + s_base + col * S_v;
    float *       s_out     = state + s_base;
    float *       attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    float4 s_shard[n_vec];
#pragma unroll
    for (int c = 0; c < n_vec; ++c) {
        s_shard[c] = *reinterpret_cast<const float4 *>(s_in + (c * lanes_per_col + lane_in_col) * 4);
    }

    for (int64_t t0 = 0; t0 < n_tokens; t0 += T_TILE) {
        const int n_valid = (n_tokens - t0 < T_TILE) ? (int) (n_tokens - t0) : T_TILE;
        for (int idx = tid; idx < n_valid * 32; idx += n_thr) {
            const int tt = idx >> 5;
            const int d4 = idx & 31;
            q_s[tt][d4] = __ldg(reinterpret_cast<const float4 *>(q_head + (t0 + tt) * sq2) + d4);
            k_s[tt][d4] = __ldg(reinterpret_cast<const float4 *>(k_head + (t0 + tt) * sq2) + d4);
        }
        if (tid < n_valid) {
            g_s[tid] = expf(__ldg(g_head + (t0 + tid) * sb2));
            b_s[tid] = __ldg(b_head + (t0 + tid) * sb2);
        }
        __syncthreads();

        for (int u = 0; u < n_valid; ++u) {
            const float g_val    = g_s[u];
            const float beta_val = b_s[u];

            float4 k_reg[n_vec];
            float4 q_reg[n_vec];
#pragma unroll
            for (int c = 0; c < n_vec; ++c) {
                const int d4 = c * lanes_per_col + lane_in_col;
                k_reg[c] = k_s[u][d4];
                q_reg[c] = q_s[u][d4];
            }
            const float v_col = __ldg(v_head + (t0 + u) * sv2 + col);
            p104_gdn_f4_step<n_vec, lanes_per_col>(
                s_shard, k_reg, q_reg, g_val, beta_val, v_col, scale, lane_in_col, col, attn_data);
            attn_data += S_v * H;

            if constexpr (keep_rs_t) {
                const int target_slot = (int) (n_tokens - 1 - (t0 + u));
                if (target_slot >= 0 && target_slot < K) {
                    float * slot_state = s_out + target_slot * state_slot_stride + col * S_v;
#pragma unroll
                    for (int c = 0; c < n_vec; ++c) {
                        *reinterpret_cast<float4 *>(slot_state + (c * lanes_per_col + lane_in_col) * 4) = s_shard[c];
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!keep_rs_t) {
        float * final_state = s_out + col * S_v;
#pragma unroll
        for (int c = 0; c < n_vec; ++c) {
            *reinterpret_cast<float4 *>(final_state + (c * lanes_per_col + lane_in_col) * 4) = s_shard[c];
        }
    }
    GGML_UNUSED_VARS(n_seqs, sq1, sq3, sv3, sb1, sb3);
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    }
    const auto & dev_info = ggml_cuda_info().devices[ctx.device];
    if (dev_info.warp_size == 32 && S_v == 128 && !kda && n_tokens >= 1 &&
            (sq1 & 3) == 0 && (sq2 & 3) == 0 && (sq3 & 3) == 0 && (state_slot_stride & 3) == 0 &&
            ((((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) s_d | (uintptr_t) state_d)) & 15) == 0) {
        int num_warps = 4;
        while (num_warps > 1 && H * n_seqs * (128 / (4 * num_warps)) < dev_info.nsm) {
            num_warps /= 2;
        }
        dim3 grid_dims(H, n_seqs, 128 / (4 * num_warps));
        dim3 block_dims(32, num_warps, 1);
        const uint3 neqk1_magic = init_fastdiv_values(neqk1);
        const uint3 rq3_magic   = init_fastdiv_values(rq3);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
        if (n_tokens == 1) {
            if (s_d != state_d) {
                ggml_cuda_kernel_launch(gated_delta_net_pascal_f4_n1<true>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_pascal_f4_n1<false>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    sq1, sq3, sv1, sv3, sb1, sb3, neqk1_magic, rq3_magic, scale);
            }
        } else if (keep_rs) {
            ggml_cuda_kernel_launch(gated_delta_net_pascal_f4<true>, lp,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
        } else {
            ggml_cuda_kernel_launch(gated_delta_net_pascal_f4<false>, lp,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);
        }
        return;
    }
    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
