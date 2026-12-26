from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor
from einops import einsum, rearrange, repeat

from torch_einops_utils.shape import shape, exists, default

from x_transformers.attend.flash_utils import (
    COG_MODE_NONE,
    COG_MODE_PER_HEAD,
    CogSignedSpec,
    FusableMLPSpec,
    PreparedCogSigned,
    PreparedPosEmb,
    build_mlp_meta_tensor,
    ceil_div,
    check_flash_shapes,
    compute_sink_grad,
    detach_optional,
    dummy_buffers,
    eval_jvp_via_vjp,
    eval_vjp,
    needs_higher_order,
    normalize_attn_bias,
    normalize_flash_mask,
    normalize_sink,
    pack_mlp_rest,
    prepare_cog_signed,
    prepare_pos_emb,
    project_qk_layer1,
    raw_kernel_context,
    restore_grad,
    round_up_multiple,
    split_cog_sign_mag,
    unwrap_optional_primal,
    unwrap_primal,
    validate_flash_qkv,
    zero_output_with_grad,
)

# fused learned distance kernels (metal / mps)

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

def is_mps_learned_distance_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def assert_mps_learned_distance_available():
    assert is_mps_learned_distance_available(), 'MPS with torch.mps.compile_shader is required for MPS learned distance'

def msl_bool(flag: bool) -> str:
    return 'true' if flag else 'false'

def ensure_aligned(tensor: Tensor) -> Tensor:
    tensor = tensor.contiguous()
    if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
        return tensor
    return tensor if (tensor.data_ptr() % 16) == 0 else tensor.clone()

def can_use_mps_learned_distance(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    spec: FusableMLPSpec | None,
    *,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    dropout: float = 0.,
    training: bool = False,
    talking_heads: bool = False,
    cog_signed: CogSignedSpec = False,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    pos_emb_prefix_kv: int = 0,
) -> bool:
    if not exists(spec) or not is_mps_learned_distance_available():
        return False

    if (training and dropout > 0.) or talking_heads:
        return False

    if any(t.device.type != 'mps' for t in (q, k, v)) or q.dtype not in DTYPE_TO_MSL or not (k.dtype == q.dtype == v.dtype):
        return False

    if spec.w1.device.type != 'mps':
        return False

    dims = check_flash_shapes(
        q, k, v,
        max_dim = 256,
        talking_heads = False,
        mask = mask,
        attn_bias = attn_bias,
        allow_bias = True,
        cog_signed = cog_signed,
        rel_proj_pos_bias = rel_proj_pos_bias,
        pos_emb_prefix_kv = pos_emb_prefix_kv,
    )
    if not exists(dims):
        return False

    _, heads, _, dim_qk, _ = dims
    if dim_qk != spec.dim_in:
        return False

    if spec.per_head and spec.w1.shape[0] != heads:
        return False

    return True

# metal prelude

MSL_COMMON_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()          threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC()       simdgroup_barrier(mem_flags::mem_threadgroup)
#define DEEP_SYNC()     threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_DEV_SYNC()   threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)

constant float LOG2E_F = 1.4426950408889634f;

// apple silicon 8x8 simdgroup_matrix lane layout: four 4x4 quadrants, 2 contiguous columns per lane
inline uint2 sg_lane_coord(uint lane) {
    uint quad_row = (lane / 16u) * 4u;
    uint quad_col = ((lane / 8u) % 2u) * 4u;
    uint sub_row  = (lane % 8u) / 2u;
    uint sub_col  = (lane % 2u) * 2u;
    return uint2(quad_row + sub_row, quad_col + sub_col);
}

inline float sg_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}

inline float sg_row_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}

inline void atomic_add_f32(device float* addr, float val) {
    atomic_fetch_add_explicit((device atomic<float>*)addr, val, memory_order_relaxed);
}

inline float stable_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = exp(x);
        return e / (1.0f + e);
    }
}

inline float stable_softplus(float x) {
    return (x > 20.0f) ? x : (max(x, 0.0f) + log(1.0f + exp(-fabs(x))));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error 1.5e-7 in fp32)
inline float erf_approx(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float res = 1.0f - poly * exp(-ax * ax);
    return copysign(res, x);
}

inline float act_fwd_rt(float z, uint act_id) {
    switch (act_id) {
        case 0u: { // silu
            float s = stable_sigmoid(z);
            return z * s;
        }
        case 1u: { // gelu (exact erf)
            return 0.5f * z * (1.0f + erf_approx(z * 0.7071067811865475f));
        }
        case 2u: { // gelu_tanh
            float inner = 0.7978845608028654f * (z + 0.044715f * z * z * z);
            return 0.5f * z * (1.0f + tanh(inner));
        }
        case 3u: // relu
            return max(z, 0.0f);
        case 4u: { // relu_squared
            float r = max(z, 0.0f);
            return r * r;
        }
        case 5u: // tanh
            return tanh(z);
        case 6u: // sigmoid
            return stable_sigmoid(z);
        case 7u: // softplus
            return stable_softplus(z);
        case 8u: // leaky_relu (0.01)
            return (z > 0.0f) ? z : (0.01f * z);
        case 9u: { // mish
            float sp = stable_softplus(z);
            return z * tanh(sp);
        }
        case 10u: // abs
            return fabs(z);
        case 11u: // square
            return z * z;
        default:
            return z;
    }
}

inline void act_fwd_bwd_rt(float z, uint act_id, thread float& a, thread float& da) {
    switch (act_id) {
        case 0u: { // silu
            float s = stable_sigmoid(z);
            a = z * s;
            da = s * (1.0f + z * (1.0f - s));
            return;
        }
        case 1u: { // gelu
            float cdf = 0.5f * (1.0f + erf_approx(z * 0.7071067811865475f));
            float pdf = 0.3989422804014327f * exp(-0.5f * z * z);
            a = z * cdf;
            da = cdf + z * pdf;
            return;
        }
        case 2u: { // gelu_tanh
            float z2 = z * z;
            float inner = 0.7978845608028654f * (z + 0.044715f * z * z2);
            float t = tanh(inner);
            float dt = (1.0f - t * t) * 0.7978845608028654f * (1.0f + 0.134145f * z2);
            a = 0.5f * z * (1.0f + t);
            da = 0.5f * (1.0f + t) + 0.5f * z * dt;
            return;
        }
        case 3u: { // relu
            bool pos = z > 0.0f;
            a = pos ? z : 0.0f;
            da = pos ? 1.0f : 0.0f;
            return;
        }
        case 4u: { // relu_squared
            float r = max(z, 0.0f);
            a = r * r;
            da = 2.0f * r;
            return;
        }
        case 5u: { // tanh
            float t = tanh(z);
            a = t;
            da = 1.0f - t * t;
            return;
        }
        case 6u: { // sigmoid
            float s = stable_sigmoid(z);
            a = s;
            da = s * (1.0f - s);
            return;
        }
        case 7u: { // softplus
            a = stable_softplus(z);
            da = stable_sigmoid(z);
            return;
        }
        case 8u: { // leaky_relu
            bool pos = z > 0.0f;
            a = pos ? z : (0.01f * z);
            da = pos ? 1.0f : 0.01f;
            return;
        }
        case 9u: { // mish
            float sp = stable_softplus(z);
            float t = tanh(sp);
            float s = stable_sigmoid(z);
            a = z * t;
            da = t + z * s * (1.0f - t * t);
            return;
        }
        case 10u: { // abs
            a = fabs(z);
            da = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
            return;
        }
        case 11u: { // square
            a = z * z;
            da = 2.0f * z;
            return;
        }
        default: {
            a = z;
            da = 1.0f;
            return;
        }
    }
}

inline float act_bwd_rt(float z, uint act_id) {
    float a, da;
    act_fwd_bwd_rt(z, act_id, a, da);
    return da;
}

// 8-pair simdgroup deep MLP helpers (hardware 8x8 simdgroup_matrix GEMMs, 768 B staging SRAM per sg)

struct DeepSGStage {
    float a[64];
    float w[64];
    float c[64];
};

// Forward: Z_out[8, H_out] = A_in[8, H_in] @ W[H_in, H_out] + b[H_out], A_out = act(Z_out)
inline void sg_deep_linear_act_fwd(
    device float* A_in,
    device const float* W_mat,
    device const float* b_vec,
    device float* Z_out,
    device float* A_out,
    threadgroup DeepSGStage& stg,
    uint H_in, uint H_out, uint max_H, uint act_id, bool save_z,
    uint lane
) {
    for (uint co = 0; co < H_out; co += 8u) {
        for (uint k = 0; k < 2u; ++k) {
            uint idx = lane + k * 32u;
            uint col = idx & 7u;
            stg.c[idx] = (co + col < H_out) ? b_vec[co + col] : 0.0f;
        }
        DEEP_SYNC();
        simdgroup_matrix<float, 8, 8> acc;
        simdgroup_load(acc, stg.c, 8);

        for (uint ci = 0; ci < H_in; ci += 8u) {
            for (uint k = 0; k < 2u; ++k) {
                uint idx = lane + k * 32u;
                uint r = idx >> 3u, c = idx & 7u;
                stg.a[idx] = (ci + c < H_in) ? A_in[r * max_H + (ci + c)] : 0.0f;
                stg.w[idx] = (ci + r < H_in && co + c < H_out) ? W_mat[(ulong)(ci + r) * H_out + (co + c)] : 0.0f;
            }
            DEEP_SYNC();
            simdgroup_matrix<float, 8, 8> a_frag, w_frag;
            simdgroup_load(a_frag, stg.a, 8);
            simdgroup_load(w_frag, stg.w, 8);
            simdgroup_multiply_accumulate(acc, a_frag, w_frag, acc);
            DEEP_SYNC();
        }

        simdgroup_store(acc, stg.c, 8);
        DEEP_SYNC();
        for (uint k = 0; k < 2u; ++k) {
            uint idx = lane + k * 32u;
            uint r = idx >> 3u, c = idx & 7u;
            if (co + c < H_out) {
                float zv = stg.c[idx];
                if (save_z) Z_out[r * max_H + (co + c)] = zv;
                A_out[r * max_H + (co + c)] = act_fwd_rt(zv, act_id);
            }
        }
        SG_DEV_SYNC();
    }
}

// Backward dW: dW[H_in, H_out] += A_prev[8, H_in]^T @ dZ[8, H_out]
inline void sg_deep_accum_dw(
    device float* A_prev,
    device float* dZ,
    device float* dW_mat,
    threadgroup DeepSGStage& stg,
    uint H_in, uint H_out, uint max_H,
    uint lane
) {
    for (uint ci = 0; ci < H_in; ci += 8u) {
        for (uint co = 0; co < H_out; co += 8u) {
            for (uint k = 0; k < 2u; ++k) {
                uint idx = lane + k * 32u;
                uint r = idx >> 3u, c = idx & 7u;
                // stg.a holds A_prev^T tile: row r -> channel ci+r, col c -> pair c
                stg.a[idx] = (ci + r < H_in) ? A_prev[c * max_H + (ci + r)] : 0.0f;
                // stg.w holds dZ tile: row r -> pair r, col c -> channel co+c
                stg.w[idx] = (co + c < H_out) ? dZ[r * max_H + (co + c)] : 0.0f;
            }
            DEEP_SYNC();
            simdgroup_matrix<float, 8, 8> a_frag, w_frag;
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_load(a_frag, stg.a, 8);
            simdgroup_load(w_frag, stg.w, 8);
            simdgroup_multiply_accumulate(acc, a_frag, w_frag, acc);
            simdgroup_store(acc, stg.c, 8);
            DEEP_SYNC();

            for (uint k = 0; k < 2u; ++k) {
                uint idx = lane + k * 32u;
                uint r = idx >> 3u, c = idx & 7u;
                if (ci + r < H_in && co + c < H_out) {
                    dW_mat[(ulong)(ci + r) * H_out + (co + c)] += stg.c[idx];
                }
            }
            DEEP_SYNC();
        }
    }
}

// Backward dA: dA_prev[8, H_in] = dZ[8, H_out] @ W[H_in, H_out]^T
inline void sg_deep_backprop_da(
    device float* dZ,
    device const float* W_mat,
    device float* dA_prev,
    threadgroup DeepSGStage& stg,
    uint H_in, uint H_out, uint max_H,
    uint lane
) {
    for (uint ci = 0; ci < H_in; ci += 8u) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint co = 0; co < H_out; co += 8u) {
            for (uint k = 0; k < 2u; ++k) {
                uint idx = lane + k * 32u;
                uint r = idx >> 3u, c = idx & 7u;
                stg.a[idx] = (co + c < H_out) ? dZ[r * max_H + (co + c)] : 0.0f;
                // W^T tile: row r -> co+r, col c -> ci+c  => W[(ci+c)*H_out + (co+r)]
                stg.w[idx] = (co + r < H_out && ci + c < H_in) ? W_mat[(ulong)(ci + c) * H_out + (co + r)] : 0.0f;
            }
            DEEP_SYNC();
            simdgroup_matrix<float, 8, 8> a_frag, w_frag;
            simdgroup_load(a_frag, stg.a, 8);
            simdgroup_load(w_frag, stg.w, 8);
            simdgroup_multiply_accumulate(acc, a_frag, w_frag, acc);
            DEEP_SYNC();
        }
        simdgroup_store(acc, stg.c, 8);
        DEEP_SYNC();
        for (uint k = 0; k < 2u; ++k) {
            uint idx = lane + k * 32u;
            uint r = idx >> 3u, c = idx & 7u;
            if (ci + c < H_in) {
                dA_prev[r * max_H + (ci + c)] = stg.c[idx];
            }
        }
        SG_DEV_SYNC();
    }
}
"""

# pairwise distance (metal / mps)

def build_mps_pairwise_source(dtype: torch.dtype, act0_fixed: int | None) -> str:
    msl_type, _ = DTYPE_TO_MSL[dtype]
    if exists(act0_fixed):
        act_fwd_call = f'act_fwd_rt(z, {act0_fixed}u)'
        act_fb_call  = f'act_fwd_bwd_rt(z, {act0_fixed}u, a, da)'
    else:
        act_fwd_call = 'act_fwd_rt(z, act0)'
        act_fb_call  = 'act_fwd_bwd_rt(z, act0, a, da)'

    return f"""{MSL_COMMON_HEADER}
typedef {msl_type} T;

inline uint map_h(uint head_q, uint H_k, uint H_q, bool gqa_mod) {{
    if (H_k == H_q) return head_q;
    uint g = H_q / H_k;
    return gqa_mod ? (head_q % H_k) : (head_q / g);
}}

inline uint map_kv_to_q_rt(uint head_k, uint g_idx, uint H_k, uint group_size, bool gqa_mod) {{
    return gqa_mod ? (g_idx * H_k + head_k) : (head_k * group_size + g_idx);
}}

// ---- depth == 2 pairwise forward ----
kernel void pairwise_mlp2_fwd(
    device const T*     Q_proj [[buffer(0)]],
    device const T*     K_proj [[buffer(1)]],
    device const float* W2     [[buffer(2)]],
    device const float* B2     [[buffer(3)]],
    device float*       Out    [[buffer(4)]],
    constant ulong4&    dims   [[buffer(5)]],  // M, N, H_q, H_k
    constant ulong4&    cfg    [[buffer(6)]],  // H1, act0, per_head, gqa_mod
    constant float4&    fcfg   [[buffer(7)]],  // sign
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]
) {{
    const uint M = (uint)dims.x, N = (uint)dims.y, H_q = (uint)dims.z, H_k = (uint)dims.w;
    const uint H1 = (uint)cfg.x;
    const uint act0 = (uint)cfg.y; (void)act0;
    const bool per_head = (cfg.z != 0ul), gqa_mod = (cfg.w != 0ul);
    const float sign_scale = fcfg.x;

    const uint q_start = tg.x * 32u;
    const uint k_start = tg.y * 16u;
    const uint bh = tg.z;
    const uint b = bh / H_q, head_q = bh - b * H_q;
    const uint head_k = map_h(head_q, H_k, H_q, gqa_mod);
    const uint head_mlp = per_head ? head_q : 0u;

    device const T* Q_ptr = Q_proj + (ulong)bh * M * H1;
    device const T* K_ptr = K_proj + (ulong)(b * H_k + head_k) * N * H1;
    device const float* W_ptr = W2 + (ulong)head_mlp * H1;
    const float b2 = B2[head_mlp];

    threadgroup float smem_q[32 * 16];
    threadgroup float smem_k[16 * 16];
    threadgroup float smem_w[16];

    const uint2 coord = sg_lane_coord(lane);
    const uint q_local = sg * 8u + coord.x;
    const uint q_row = q_start + q_local;
    const uint k0 = coord.y, k1 = coord.y + 1u, k2 = coord.y + 8u, k3 = coord.y + 9u;

    float s0 = b2, s1 = b2, s2 = b2, s3 = b2;

    for (uint c_base = 0; c_base < H1; c_base += 16u) {{
        // 128 threads load 32x16 = 512 elements (4 per thread)
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            uint r = idx >> 4u, c = idx & 15u;
            uint gr = q_start + r, gc = c_base + c;
            smem_q[idx] = (gr < M && gc < H1) ? float(Q_ptr[(ulong)gr * H1 + gc]) : 0.0f;
        }}
        // 128 threads load 16x16 = 256 elements (2 per thread)
        for (uint idx = tid; idx < 256u; idx += 128u) {{
            uint r = idx >> 4u, c = idx & 15u;
            uint gr = k_start + r, gc = c_base + c;
            smem_k[idx] = (gr < N && gc < H1) ? float(K_ptr[(ulong)gr * H1 + gc]) : 0.0f;
        }}
        if (tid < 16u) {{
            uint gc = c_base + tid;
            smem_w[tid] = (gc < H1) ? W_ptr[gc] : 0.0f;
        }}
        SYNC();

        const uint c_lim = min(16u, H1 - c_base);
        for (uint c = 0; c < c_lim; ++c) {{
            float qv = smem_q[q_local * 16u + c];
            float wv = smem_w[c];
            float z;
            z = qv - smem_k[k0 * 16u + c]; s0 = fma(wv, {act_fwd_call}, s0);
            z = qv - smem_k[k1 * 16u + c]; s1 = fma(wv, {act_fwd_call}, s1);
            z = qv - smem_k[k2 * 16u + c]; s2 = fma(wv, {act_fwd_call}, s2);
            z = qv - smem_k[k3 * 16u + c]; s3 = fma(wv, {act_fwd_call}, s3);
        }}
        SYNC();
    }}

    if (q_row < M) {{
        device float* out_row = Out + ((ulong)bh * M + q_row) * N;
        if (k_start + k0 < N) out_row[k_start + k0] = s0 * sign_scale;
        if (k_start + k1 < N) out_row[k_start + k1] = s1 * sign_scale;
        if (k_start + k2 < N) out_row[k_start + k2] = s2 * sign_scale;
        if (k_start + k3 < N) out_row[k_start + k3] = s3 * sign_scale;
    }}
}}

// ---- depth == 2 pairwise backward: dQ_proj + dW2 partials ----
// 128 threads = 16 q_rows x 8 channels, loops over k in tiles of 32
kernel void pairwise_mlp2_bwd_dq_dw(
    device const float* GradOut [[buffer(0)]],
    device const T*     Q_proj  [[buffer(1)]],
    device const T*     K_proj  [[buffer(2)]],
    device const float* W2      [[buffer(3)]],
    device float*       dQ_proj [[buffer(4)]],
    device float*       dW_part [[buffer(5)]],
    constant ulong4&    dims    [[buffer(6)]],  // M, N, H_q, H_k
    constant ulong4&    cfg     [[buffer(7)]],  // H1, act0, per_head, gqa_mod
    constant ulong4&    cfg2    [[buffer(8)]],  // num_q_tiles, need_dq, need_dw, 0
    constant float4&    fcfg    [[buffer(9)]],  // sign
    uint3 tg                    [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]]
) {{
    const uint M = (uint)dims.x, N = (uint)dims.y, H_q = (uint)dims.z, H_k = (uint)dims.w;
    const uint H1 = (uint)cfg.x;
    const uint act0 = (uint)cfg.y; (void)act0;
    const bool per_head = (cfg.z != 0ul), gqa_mod = (cfg.w != 0ul);
    const uint num_q_tiles = (uint)cfg2.x;
    const bool need_dq = (cfg2.y != 0ul), need_dw = (cfg2.z != 0ul);
    const float sign_scale = fcfg.x;

    const uint pid_m = tg.x, pid_c = tg.y, bh = tg.z;
    const uint b = bh / H_q, head_q = bh - b * H_q;
    const uint head_k = map_h(head_q, H_k, H_q, gqa_mod);
    const uint head_mlp = per_head ? head_q : 0u;

    const uint q_start = pid_m * 16u;
    const uint c_start = pid_c * 8u;
    const uint ql = tid >> 3u, cl = tid & 7u;
    const uint q_row = q_start + ql, gc = c_start + cl;

    device const T* Q_ptr = Q_proj + (ulong)bh * M * H1;
    device const T* K_ptr = K_proj + (ulong)(b * H_k + head_k) * N * H1;
    device const float* G_ptr = GradOut + (ulong)bh * M * N;

    const bool active = (q_row < M) && (gc < H1);
    const float qv = active ? float(Q_ptr[(ulong)q_row * H1 + gc]) : 0.0f;
    const float wv = (gc < H1) ? W2[(ulong)head_mlp * H1 + gc] : 0.0f;

    threadgroup float smem_k[32 * 8];
    threadgroup float smem_ds[16 * 32];
    threadgroup float smem_dw[16 * 8];

    float dq_acc = 0.0f, dw_acc = 0.0f;

    for (uint k_start = 0; k_start < N; k_start += 32u) {{
        for (uint idx = tid; idx < 256u; idx += 128u) {{
            uint kr = idx >> 3u, kc = idx & 7u;
            uint gk = k_start + kr, gch = c_start + kc;
            smem_k[idx] = (gk < N && gch < H1) ? float(K_ptr[(ulong)gk * H1 + gch]) : 0.0f;
        }}
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            uint qr = idx >> 5u, kr = idx & 31u;
            uint gq = q_start + qr, gk = k_start + kr;
            smem_ds[idx] = (gq < M && gk < N) ? (G_ptr[(ulong)gq * N + gk] * sign_scale) : 0.0f;
        }}
        SYNC();

        if (active) {{
            const uint k_lim = min(32u, N - k_start);
            for (uint kl = 0; kl < k_lim; ++kl) {{
                float ds = smem_ds[ql * 32u + kl];
                float z = qv - smem_k[kl * 8u + cl];
                float a, da;
                {act_fb_call};
                if (need_dq) dq_acc = fma(ds * wv, da, dq_acc);
                if (need_dw) dw_acc = fma(ds, a, dw_acc);
            }}
        }}
        SYNC();
    }}

    if (need_dq && active) {{
        dQ_proj[((ulong)bh * M + q_row) * H1 + gc] = dq_acc;
    }}
    if (need_dw) {{
        smem_dw[tid] = dw_acc;
        SYNC();
        if (tid < 8u && (c_start + tid) < H1) {{
            float total = 0.0f;
            for (uint r = 0; r < 16u; ++r) total += smem_dw[r * 8u + tid];
            dW_part[((ulong)bh * num_q_tiles + pid_m) * H1 + (c_start + tid)] = total;
        }}
    }}
}}

// ---- depth == 2 pairwise backward: dK_proj ----
kernel void pairwise_mlp2_bwd_dk(
    device const float* GradOut [[buffer(0)]],
    device const T*     Q_proj  [[buffer(1)]],
    device const T*     K_proj  [[buffer(2)]],
    device const float* W2      [[buffer(3)]],
    device float*       dK_proj [[buffer(4)]],
    constant ulong4&    dims    [[buffer(5)]],  // M, N, H_q, H_k
    constant ulong4&    cfg     [[buffer(6)]],  // H1, act0, per_head, gqa_mod
    constant float4&    fcfg    [[buffer(7)]],  // sign
    uint3 tg                    [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]]
) {{
    const uint M = (uint)dims.x, N = (uint)dims.y, H_q = (uint)dims.z, H_k = (uint)dims.w;
    const uint H1 = (uint)cfg.x;
    const uint act0 = (uint)cfg.y; (void)act0;
    const bool per_head = (cfg.z != 0ul), gqa_mod = (cfg.w != 0ul);
    const float sign_scale = fcfg.x;

    const uint pid_n = tg.x, pid_c = tg.y, bhk = tg.z;
    const uint b = bhk / H_k, head_k = bhk - b * H_k;
    const uint group_size = H_q / H_k;

    const uint k_start = pid_n * 16u;
    const uint c_start = pid_c * 8u;
    const uint kl = tid >> 3u, cl = tid & 7u;
    const uint k_row = k_start + kl, gc = c_start + cl;

    device const T* K_ptr = K_proj + (ulong)bhk * N * H1;
    const bool active = (k_row < N) && (gc < H1);
    const float kv = active ? float(K_ptr[(ulong)k_row * H1 + gc]) : 0.0f;

    threadgroup float smem_q[32 * 8];
    threadgroup float smem_ds[32 * 16];

    float dk_acc = 0.0f;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q_rt(head_k, g, H_k, group_size, gqa_mod);
        const uint head_mlp = per_head ? head_q : 0u;
        const float wv = (gc < H1) ? W2[(ulong)head_mlp * H1 + gc] : 0.0f;

        device const T* Q_ptr = Q_proj + (ulong)(b * H_q + head_q) * M * H1;
        device const float* G_ptr = GradOut + (ulong)(b * H_q + head_q) * M * N;

        for (uint q_start = 0; q_start < M; q_start += 32u) {{
            for (uint idx = tid; idx < 256u; idx += 128u) {{
                uint qr = idx >> 3u, qc = idx & 7u;
                uint gq = q_start + qr, gch = c_start + qc;
                smem_q[idx] = (gq < M && gch < H1) ? float(Q_ptr[(ulong)gq * H1 + gch]) : 0.0f;
            }}
            for (uint idx = tid; idx < 512u; idx += 128u) {{
                uint qr = idx >> 4u, kr = idx & 15u;
                uint gq = q_start + qr, gk = k_start + kr;
                smem_ds[idx] = (gq < M && gk < N) ? (G_ptr[(ulong)gq * N + gk] * sign_scale) : 0.0f;
            }}
            SYNC();

            if (active) {{
                const uint q_lim = min(32u, M - q_start);
                for (uint ql = 0; ql < q_lim; ++ql) {{
                    float ds = smem_ds[ql * 16u + kl];
                    float z = smem_q[ql * 8u + cl] - kv;
                    float a, da;
                    {act_fb_call};
                    dk_acc = fma(-ds * wv, da, dk_acc);
                }}
            }}
            SYNC();
        }}
    }}

    if (active) {{
        dK_proj[((ulong)bhk * N + k_row) * H1 + gc] = dk_acc;
    }}
}}

// ---- depth >= 3 pairwise forward (persistent slots, 8 pairs per simdgroup, hardware 8x8 MMA) ----
kernel void pairwise_mlp_deep_fwd(
    device const T*     Q_proj     [[buffer(0)]],
    device const T*     K_proj     [[buffer(1)]],
    device const float* W_flat     [[buffer(2)]],
    device const float* B_flat     [[buffer(3)]],
    device const int*   layer_meta [[buffer(4)]],  // [depth, 5]: (in, out, w_off, b_off, act_id)
    device float*       Out        [[buffer(5)]],
    device float*       scratch    [[buffer(6)]],  // [num_slots_total, 2, 8, max_H]
    constant ulong4&    dims       [[buffer(7)]],  // M, N, H_q, H_k
    constant ulong4&    dims2      [[buffer(8)]],  // H1, depth, max_H, total_w
    constant ulong4&    cfg        [[buffer(9)]],  // total_b, num_slots, per_head, gqa_mod
    constant float4&    fcfg       [[buffer(10)]], // sign
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {{
    const uint M = (uint)dims.x, N = (uint)dims.y, H_q = (uint)dims.z, H_k = (uint)dims.w;
    const uint H1 = (uint)dims2.x, depth = (uint)dims2.y, max_H = (uint)dims2.z, total_w = (uint)dims2.w;
    const uint total_b = (uint)cfg.x, num_slots = (uint)cfg.y;
    const bool per_head = (cfg.z != 0ul), gqa_mod = (cfg.w != 0ul);
    const float sign_scale = fcfg.x;

    const uint slot = tg.x, bh = tg.z;
    const uint b = bh / H_q, head_q = bh - b * H_q;
    const uint head_k = map_h(head_q, H_k, H_q, gqa_mod);
    const uint head_mlp = per_head ? head_q : 0u;

    const uint sg_slot = bh * num_slots + slot;
    device float* buf0 = scratch + (ulong)sg_slot * 2ul * 8ul * max_H;
    device float* buf1 = buf0 + 8ul * max_H;

    device const T* Q_ptr = Q_proj + (ulong)bh * M * H1;
    device const T* K_ptr = K_proj + (ulong)(b * H_k + head_k) * N * H1;
    device const float* W_head = W_flat + (ulong)head_mlp * total_w;
    device const float* B_head = B_flat + (ulong)head_mlp * total_b;
    device float* Out_head = Out + (ulong)bh * M * N;

    const uint act0 = (uint)layer_meta[4];
    const uint num_k_tiles = (N + 7u) / 8u;
    const ulong total_tiles = (ulong)M * num_k_tiles;
    const ulong stride_tiles = (ulong)num_slots;

    threadgroup DeepSGStage stg;

    for (ulong tile = (ulong)slot; tile < total_tiles; tile += stride_tiles) {{
        const uint q_row = (uint)(tile / num_k_tiles);
        const uint k_start = (uint)(tile - (ulong)q_row * num_k_tiles) * 8u;

        // Layer 1: a1[r, c] = act0(Q[q_row, c] - K[k_start + r, c])
        for (uint c = lane; c < H1; c += 32u) {{
            float qv = float(Q_ptr[(ulong)q_row * H1 + c]);
            for (uint r = 0; r < 8u; ++r) {{
                uint gk = k_start + r;
                float kv = (gk < N) ? float(K_ptr[(ulong)gk * H1 + c]) : 0.0f;
                buf0[r * max_H + c] = act_fwd_rt(qv - kv, act0);
            }}
        }}
        SG_DEV_SYNC();

        device float* cur = buf0;
        device float* nxt = buf1;

        // Hidden layers l = 1 .. depth - 2 (0-indexed into layer_meta)
        for (uint l = 1u; l < depth - 1u; ++l) {{
            uint h_in   = (uint)layer_meta[l * 5u + 0u];
            uint h_out  = (uint)layer_meta[l * 5u + 1u];
            uint w_off  = (uint)layer_meta[l * 5u + 2u];
            uint b_off  = (uint)layer_meta[l * 5u + 3u];
            uint act_id = (uint)layer_meta[l * 5u + 4u];
            sg_deep_linear_act_fwd(cur, W_head + w_off, B_head + b_off, nxt, nxt, stg, h_in, h_out, max_H, act_id, false, lane);
            device float* tmp = cur; cur = nxt; nxt = tmp;
        }}

        // Final layer l = depth - 1: scalar output
        const uint lf = depth - 1u;
        const uint h_last = (uint)layer_meta[lf * 5u + 0u];
        const uint w_off_f = (uint)layer_meta[lf * 5u + 2u];
        const uint b_off_f = (uint)layer_meta[lf * 5u + 3u];
        device const float* w_last = W_head + w_off_f;
        const float b_last = B_head[b_off_f];

        for (uint r = 0; r < 8u; ++r) {{
            uint gk = k_start + r;
            if (gk >= N) continue;
            float acc = 0.0f;
            for (uint c = lane; c < h_last; c += 32u) {{
                acc = fma(cur[r * max_H + c], w_last[c], acc);
            }}
            acc = simd_sum(acc);
            if (lane == 0u) {{
                Out_head[(ulong)q_row * N + gk] = (acc + b_last) * sign_scale;
            }}
        }}
        SG_SYNC();
    }}
}}

// ---- depth >= 3 pairwise backward (single pass: dQ race-free, dW/dB atomic-free partials, dK atomic) ----
kernel void pairwise_mlp_deep_bwd(
    device const float* GradOut    [[buffer(0)]],
    device const T*     Q_proj     [[buffer(1)]],
    device const T*     K_proj     [[buffer(2)]],
    device const float* W_flat     [[buffer(3)]],
    device const float* B_flat     [[buffer(4)]],
    device const int*   layer_meta [[buffer(5)]],
    device float*       dQ_proj    [[buffer(6)]],
    device float*       dK_proj    [[buffer(7)]],
    device float*       dW_part    [[buffer(8)]],   // [B*H, num_sg_slots, total_w]
    device float*       dB_part    [[buffer(9)]],   // [B*H, num_sg_slots, total_b]
    device float*       scratch    [[buffer(10)]],  // [B*H*num_sg_slots, 2*(depth-1)+3, 8, max_H]
    constant ulong4&    dims       [[buffer(11)]],  // M, N, H_q, H_k
    constant ulong4&    dims2      [[buffer(12)]],  // H1, depth, max_H, total_w
    constant ulong4&    cfg        [[buffer(13)]],  // total_b, num_slots, per_head, gqa_mod
    constant ulong4&    grad_flags [[buffer(14)]],  // need_dq, need_dk, need_dw, need_db
    constant float4&    fcfg       [[buffer(15)]],  // sign
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {{
    const uint M = (uint)dims.x, N = (uint)dims.y, H_q = (uint)dims.z, H_k = (uint)dims.w;
    const uint H1 = (uint)dims2.x, depth = (uint)dims2.y, max_H = (uint)dims2.z, total_w = (uint)dims2.w;
    const uint total_b = (uint)cfg.x, num_slots = (uint)cfg.y;
    const bool per_head = (cfg.z != 0ul), gqa_mod = (cfg.w != 0ul);
    const bool need_dq = (grad_flags.x != 0ul), need_dk = (grad_flags.y != 0ul);
    const bool need_dw = (grad_flags.z != 0ul), need_db = (grad_flags.w != 0ul);
    const float sign_scale = fcfg.x;

    const uint slot = tg.x, bh = tg.z;
    const uint b = bh / H_q, head_q = bh - b * H_q;
    const uint head_k = map_h(head_q, H_k, H_q, gqa_mod);
    const uint head_mlp = per_head ? head_q : 0u;
    const uint num_sg_slots = num_slots;
    const uint local_sg_slot = slot;
    const ulong global_sg_slot = (ulong)bh * num_sg_slots + local_sg_slot;

    const uint num_hidden = depth - 1u;
    const ulong plane = 8ul * max_H;
    const ulong planes_per_sg = 2ul * num_hidden + 3ul;
    device float* sg_base = scratch + global_sg_slot * planes_per_sg * plane;
    // layout: z[0..num_hidden-1], a[0..num_hidden-1], da0, da1, dz
    device float* z_base  = sg_base;
    device float* a_base  = sg_base + (ulong)num_hidden * plane;
    device float* da0_buf = sg_base + (ulong)(2u * num_hidden) * plane;
    device float* da1_buf = da0_buf + plane;
    device float* dz_buf  = da1_buf + plane;

    device const T* Q_ptr = Q_proj + (ulong)bh * M * H1;
    device const T* K_ptr = K_proj + (ulong)(b * H_k + head_k) * N * H1;
    device const float* W_head = W_flat + (ulong)head_mlp * total_w;
    device const float* B_head = B_flat + (ulong)head_mlp * total_b;
    device const float* G_head = GradOut + (ulong)bh * M * N;

    device float* dQ_head = dQ_proj + (ulong)bh * M * H1;
    device float* dK_head = dK_proj + (ulong)(b * H_k + head_k) * N * H1;
    device float* dW_slot = dW_part + global_sg_slot * total_w;
    device float* dB_slot = dB_part + global_sg_slot * total_b;

    const uint act0 = (uint)layer_meta[4];
    threadgroup DeepSGStage stg;

    // Each slot owns exclusive q_rows (strided by num_sg_slots) -> dQ is race-free!
    for (uint q_row = local_sg_slot; q_row < M; q_row += num_sg_slots) {{
        for (uint k_start = 0; k_start < N; k_start += 8u) {{
            float ds8[8];
            float ds_abs = 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                uint gk = k_start + r;
                float g = (gk < N) ? (G_head[(ulong)q_row * N + gk] * sign_scale) : 0.0f;
                ds8[r] = g;
                ds_abs += fabs(g);
            }}
            if (ds_abs == 0.0f) continue;

            // Forward pass saving z[0..num_hidden-1] and a[0..num_hidden-1]
            device float* z0 = z_base;
            device float* a0 = a_base;
            for (uint c = lane; c < H1; c += 32u) {{
                float qv = float(Q_ptr[(ulong)q_row * H1 + c]);
                for (uint r = 0; r < 8u; ++r) {{
                    uint gk = k_start + r;
                    float kv = (gk < N) ? float(K_ptr[(ulong)gk * H1 + c]) : 0.0f;
                    float zv = qv - kv;
                    z0[r * max_H + c] = zv;
                    a0[r * max_H + c] = act_fwd_rt(zv, act0);
                }}
            }}
            SG_DEV_SYNC();

            for (uint l = 1u; l < num_hidden; ++l) {{
                uint h_in   = (uint)layer_meta[l * 5u + 0u];
                uint h_out  = (uint)layer_meta[l * 5u + 1u];
                uint w_off  = (uint)layer_meta[l * 5u + 2u];
                uint b_off  = (uint)layer_meta[l * 5u + 3u];
                uint act_id = (uint)layer_meta[l * 5u + 4u];
                sg_deep_linear_act_fwd(
                    a_base + (ulong)(l - 1u) * plane,
                    W_head + w_off, B_head + b_off,
                    z_base + (ulong)l * plane,
                    a_base + (ulong)l * plane,
                    stg, h_in, h_out, max_H, act_id, true, lane
                );
            }}

            // Backward final layer lf = num_hidden
            const uint lf = num_hidden;
            const uint h_last  = (uint)layer_meta[lf * 5u + 0u];
            const uint w_off_f = (uint)layer_meta[lf * 5u + 2u];
            const uint b_off_f = (uint)layer_meta[lf * 5u + 3u];
            device const float* w_last = W_head + w_off_f;
            device float* a_last = a_base + (ulong)(num_hidden - 1u) * plane;

            if (need_db && lane == 0u) {{
                float s_b = 0.0f;
                for (uint r = 0; r < 8u; ++r) s_b += ds8[r];
                dB_slot[b_off_f] += s_b;
            }}
            for (uint c = lane; c < h_last; c += 32u) {{
                float wv = w_last[c];
                float dw_c = 0.0f;
                for (uint r = 0; r < 8u; ++r) {{
                    float g = ds8[r];
                    if (need_dw) dw_c = fma(g, a_last[r * max_H + c], dw_c);
                    da0_buf[r * max_H + c] = g * wv;
                }}
                if (need_dw) dW_slot[w_off_f + c] += dw_c;
            }}
            SG_DEV_SYNC();

            device float* da_cur = da0_buf;
            device float* da_nxt = da1_buf;

            // Backward hidden layers l = num_hidden - 1 down to 1
            for (int l = (int)num_hidden - 1; l >= 1; --l) {{
                uint h_in   = (uint)layer_meta[l * 5 + 0];
                uint h_out  = (uint)layer_meta[l * 5 + 1];
                uint w_off  = (uint)layer_meta[l * 5 + 2];
                uint b_off  = (uint)layer_meta[l * 5 + 3];
                uint act_id = (uint)layer_meta[l * 5 + 4];
                device float* z_l = z_base + (ulong)l * plane;
                device float* a_prev = a_base + (ulong)(l - 1) * plane;

                for (uint c = lane; c < h_out; c += 32u) {{
                    float db_c = 0.0f;
                    for (uint r = 0; r < 8u; ++r) {{
                        float dz = da_cur[r * max_H + c] * act_bwd_rt(z_l[r * max_H + c], act_id);
                        dz_buf[r * max_H + c] = dz;
                        db_c += dz;
                    }}
                    if (need_db) dB_slot[b_off + c] += db_c;
                }}
                SG_DEV_SYNC();

                if (need_dw) {{
                    sg_deep_accum_dw(a_prev, dz_buf, dW_slot + w_off, stg, h_in, h_out, max_H, lane);
                }}
                sg_deep_backprop_da(dz_buf, W_head + w_off, da_nxt, stg, h_in, h_out, max_H, lane);
                device float* tmp = da_cur; da_cur = da_nxt; da_nxt = tmp;
            }}

            // Backward layer 1 -> dQ_proj and dK_proj
            for (uint c = lane; c < H1; c += 32u) {{
                float dq_c = 0.0f;
                for (uint r = 0; r < 8u; ++r) {{
                    uint gk = k_start + r;
                    if (gk >= N) continue;
                    float dz0 = da_cur[r * max_H + c] * act_bwd_rt(z0[r * max_H + c], act0);
                    dq_c += dz0;
                    if (need_dk && dz0 != 0.0f) {{
                        atomic_add_f32(dK_head + (ulong)gk * H1 + c, -dz0);
                    }}
                }}
                if (need_dq) dQ_head[(ulong)q_row * H1 + c] += dq_c;
            }}
            SG_SYNC();
        }}
    }}
}}
"""

@lru_cache(maxsize = 64)
def compile_mps_pairwise_lib(dtype: torch.dtype, act0_fixed: int | None):
    return torch.mps.compile_shader(build_mps_pairwise_source(dtype, act0_fixed))

# MPS-local differentiable chunked/tiled helpers for JVP and higher-order AD

def _mps_ld_expand_heads(t: Tensor, heads: int, gqa_mod_layout: bool) -> Tensor:
    kv_heads = t.shape[1]
    if kv_heads == heads:
        return t
    pattern = 'b hkv n d -> b (g hkv) n d' if gqa_mod_layout else 'b hkv n d -> b (hkv g) n d'
    return repeat(t, pattern, g = heads // kv_heads)

def _mps_ld_eval_tile(
    qc: Tensor,
    kc: Tensor,
    w_flat: Tensor,
    b_flat: Tensor,
    spec: FusableMLPSpec,
    rest_layout: tuple[tuple[int, int, int, int, int], ...]
) -> Tensor:
    from x_transformers.attend.learned_distance_mlp import ACTIVATION_ID_TO_FN

    h_mlp = w_flat.shape[0]
    wf = w_flat.float()
    bf = b_flat.float()
    h = ACTIVATION_ID_TO_FN[spec.act_ids[0]](qc.unsqueeze(-2) - kc.unsqueeze(-3))

    for in_dim, out_dim, w_off, b_off, act_id in rest_layout:
        w_slice = wf[:, w_off : w_off + in_dim * out_dim].reshape(h_mlp, in_dim, out_dim)
        b_slice = bf[:, b_off : b_off + out_dim].reshape(h_mlp, out_dim)
        if spec.per_head:
            h = einsum(h, w_slice, 'b h i j m, h m o -> b h i j o') + b_slice.view(1, h_mlp, 1, 1, out_dim)
        else:
            h = torch.matmul(h, w_slice[0]) + b_slice[0]
        if act_id >= 0:
            h = ACTIVATION_ID_TO_FN[act_id](h)

    return h.squeeze(-1)

def _mps_ld_pairwise_chunked(
    q_proj: Tensor,
    k_proj: Tensor,
    w_flat: Tensor,
    b_flat: Tensor,
    spec: FusableMLPSpec,
    rest_layout: tuple[tuple[int, int, int, int, int], ...],
    gqa_mod_layout: bool,
    q_bucket: int = 32
) -> Tensor:
    batch, heads, m, _ = shape(q_proj, 'b h m c')
    n = k_proj.shape[-2]
    if m == 0 or n == 0:
        return zero_output_with_grad((batch, heads, m, n), torch.float32, q_proj.device, q_proj, k_proj, w_flat, b_flat)

    sign_scale = -1.0 if spec.negate else 1.0
    qf = q_proj.float()
    kf = _mps_ld_expand_heads(k_proj.float(), heads, gqa_mod_layout)

    chunks = []
    for q_start in range(0, m, q_bucket):
        q_end = min(m, q_start + q_bucket)
        chunk = _mps_ld_eval_tile(qf[:, :, q_start:q_end], kf, w_flat, b_flat, spec, rest_layout)
        chunks.append(chunk * sign_scale if spec.negate else chunk)

    return torch.cat(chunks, dim = -2) if len(chunks) > 1 else chunks[0]

def _mps_ld_tile_mask(
    q_start: int, q_end: int, k_start: int, k_end: int,
    q_len: int, k_len: int, causal: bool, window_size: int,
    mask_u8: Tensor | None, is_full_mask: bool, device: torch.device
) -> Tensor | None:
    causal_offset = k_len - q_len
    qi = torch.arange(q_start, q_end, device = device).unsqueeze(1)
    kj = torch.arange(k_start, k_end, device = device).unsqueeze(0)

    valid = None
    if causal:
        valid = kj <= (qi + causal_offset)
    if window_size > 0:
        w = kj >= (qi + causal_offset - window_size + 1)
        valid = w if not exists(valid) else (valid & w)
    if exists(valid):
        valid = valid.unsqueeze(0).unsqueeze(0)

    if exists(mask_u8):
        if is_full_mask:
            q_sl = slice(q_start, q_end) if mask_u8.shape[2] > 1 else slice(None)
            m_tile = mask_u8[:, :, q_sl, k_start:k_end] != 0
        else:
            m_tile = rearrange(mask_u8[:, k_start:k_end] != 0, 'b j -> b 1 1 j')
        valid = m_tile if not exists(valid) else (valid & m_tile)

    return valid

def _mps_ld_flash_tiled(
    q_proj: Tensor,
    k_proj: Tensor,
    v: Tensor,
    w_flat: Tensor,
    b_flat: Tensor,
    sink_logits: Tensor | None,
    attn_bias: Tensor | None,
    rel_w: Tensor | None,
    rel_bank: Tensor | None,
    mask_u8: Tensor | None,
    is_full_mask: bool,
    causal: bool,
    eff_scale: float,
    softclamp_value: float,
    window_size: int,
    gqa_mod_layout: bool,
    pos: PreparedPosEmb,
    spec: FusableMLPSpec,
    rest_layout: tuple[tuple[int, int, int, int, int], ...],
    cog_mode: int,
    cog_mask_bool: Tensor | None,
    q_bucket: int = 32,
    k_bucket: int = 32
) -> Tensor:
    out_dtype = q_proj.dtype
    batch, heads, q_len, _ = shape(q_proj, 'b h n c')
    k_len = k_proj.shape[-2]
    dim_v = v.shape[-1]
    device = q_proj.device
    causal_offset = k_len - q_len

    qf = q_proj.float()
    kf = _mps_ld_expand_heads(k_proj.float(), heads, gqa_mod_layout)
    vf = _mps_ld_expand_heads(v.float(), heads, gqa_mod_layout)

    bias_4d = None
    if exists(attn_bias):
        bf = attn_bias.float()
        if bf.ndim == 2:
            bias_4d = rearrange(bf, 'i j -> 1 1 i j')
        elif bf.ndim == 3:
            bias_4d = rearrange(bf, 'h i j -> 1 h i j')
        else:
            bias_4d = bf

    has_cog = cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None

    has_sink = exists(sink_logits)
    if has_sink:
        sf = sink_logits.float()
        s4 = rearrange(sf, 'h -> 1 h 1 1') if sf.ndim == 1 else rearrange(sf, 'b h i -> b h i 1')
        sink_eff = split_cog_sign_mag(s4, cog_mask_4d)[1] if has_cog else s4

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        qc = qf[:, :, q_start:q_end]
        ql = q_end - q_start

        if has_sink:
            s_slice = sink_eff[:, :, q_start:q_end] if sink_eff.shape[2] > 1 else sink_eff.expand(batch, heads, ql, 1)
            with raw_kernel_context():
                m_val = unwrap_primal(s_slice).clone()
            l_val = torch.exp(s_slice - m_val)
        else:
            m_val = qf.new_full((batch, heads, ql, 1), float('-inf'))
            l_val = torch.zeros((batch, heads, ql, 1), device = device, dtype = torch.float32)

        acc = torch.zeros((batch, heads, ql, dim_v), device = device, dtype = torch.float32)

        k_lo = max(0, q_start + causal_offset - window_size + 1) if window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if causal else k_len

        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            kc = kf[:, :, k_start:k_end]
            vc = vf[:, :, k_start:k_end]

            sim = _mps_ld_eval_tile(qc, kc, w_flat, b_flat, spec, rest_layout) * eff_scale

            if exists(bias_4d):
                q_sl = slice(q_start, q_end) if bias_4d.shape[2] > 1 else slice(None)
                sim = sim + bias_4d[:, :, q_sl, k_start:k_end]

            if pos.has_rel_proj and exists(rel_w) and exists(rel_bank):
                qi = torch.arange(q_start, q_end, device = device).unsqueeze(1)
                kj = torch.arange(k_start, k_end, device = device).unsqueeze(0)
                dist = qi + causal_offset - kj
                r_valid = (kj >= pos.prefix_kv) & (dist >= 0) & (dist < pos.rel_max_dist)
                curves = einsum(rel_w[:, :, q_start:q_end].float(), rel_bank.float(), 'b h i r, r d -> b h i d')
                idx = repeat(dist.clamp(0, pos.rel_max_dist - 1), 'i j -> b h i j', b = batch, h = heads)
                sim = sim + curves.gather(-1, idx).masked_fill(~r_valid, 0.0)

            if softclamp_value > 0.:
                sim = torch.tanh(sim / softclamp_value) * softclamp_value

            if has_cog:
                sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d)
            else:
                sim_sign, sim_mag = None, sim

            valid = _mps_ld_tile_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            if exists(valid):
                sim_mag = sim_mag.masked_fill(~valid, float('-inf'))

            with raw_kernel_context():
                tile_max = unwrap_primal(sim_mag).amax(dim = -1, keepdim = True)
                new_m = torch.maximum(m_val, tile_max)
                new_m_safe = torch.where(torch.isneginf(new_m), 0.0, new_m)
                alpha = torch.where(torch.isneginf(m_val), 0.0, torch.exp(m_val - new_m_safe))

            p = torch.exp(sim_mag - new_m_safe)
            if exists(valid):
                p = p.masked_fill(~valid, 0.0)

            l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)
            p_eff = (p * sim_sign) if has_cog else p
            acc = acc * alpha + einsum(p_eff, vc, 'b h i j, b h j d -> b h i d')
            m_val = new_m

        l_safe = torch.where(l_val == 0.0, 1.0, l_val)
        out_chunks.append((acc / l_safe).to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

class MPSLearnedDistancePairwise(torch.autograd.Function):
    @staticmethod
    def forward(
        q_proj: Tensor,
        k_proj: Tensor,
        w_flat: Tensor,
        b_flat: Tensor,
        spec: FusableMLPSpec,
        rest_layout: tuple[tuple[int, int, int, int, int], ...],
        gqa_mod_layout: bool
    ):
        with raw_kernel_context():
            q_raw = ensure_aligned(unwrap_primal(q_proj))
            k_raw = ensure_aligned(unwrap_primal(k_proj))
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()

            batch, heads, m, h1 = shape(q_raw, 'b h m c')
            _, k_heads, n, _ = shape(k_raw, 'b hk n c', b = batch, c = h1)
            out = torch.empty((batch, heads, m, n), device = q_raw.device, dtype = torch.float32)

            sign_scale = -1.0 if spec.negate else 1.0
            meta_tensor = None

            if m > 0 and n > 0:
                if spec.depth == 2:
                    lib = compile_mps_pairwise_lib(q_raw.dtype, spec.act_ids[0])
                    lib.pairwise_mlp2_fwd(
                        q_raw, k_raw, w_raw, b_raw, out,
                        (m, n, heads, k_heads),
                        (h1, spec.act_ids[0], int(spec.per_head), int(gqa_mod_layout)),
                        (sign_scale, 0.0, 0.0, 0.0),
                        threads = (ceil_div(m, 32) * 128, ceil_div(n, 16), batch * heads),
                        group_size = (128, 1, 1)
                    )
                else:
                    lib = compile_mps_pairwise_lib(q_raw.dtype, None)
                    meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                    max_h = max(spec.hidden_dims)
                    total_w = w_raw.shape[-1]
                    total_b = b_raw.shape[-1]
                    num_tiles = m * ceil_div(n, 8)
                    max_slots = max(1, min(num_tiles, (8 * 1024 * 1024) // max(1, batch * heads * 2 * 8 * max_h * 4)))
                    num_slots = max(1, min(num_tiles, max_slots, 64))
                    scratch = torch.empty((batch * heads * num_slots, 2, 8, max_h), device = q_raw.device, dtype = torch.float32)

                    lib.pairwise_mlp_deep_fwd(
                        q_raw, k_raw, w_raw, b_raw, meta_tensor, out, scratch,
                        (m, n, heads, k_heads),
                        (h1, spec.depth, max_h, total_w),
                        (total_b, num_slots, int(spec.per_head), int(gqa_mod_layout)),
                        (sign_scale, 0.0, 0.0, 0.0),
                        threads = (num_slots * 32, 1, batch * heads),
                        group_size = (32, 1, 1)
                    )

            return out, detach_optional(meta_tensor)

    @staticmethod
    def setup_context(ctx, inputs, output):
        q_proj, k_proj, w_flat, b_flat, spec, rest_layout, gqa_mod_layout = inputs
        out, meta_tensor = output
        if exists(meta_tensor):
            ctx.mark_non_differentiable(meta_tensor)
        saved = (q_proj, k_proj, w_flat, b_flat, meta_tensor, out)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = (spec, rest_layout, gqa_mod_layout)

    @staticmethod
    def jvp(ctx, tq, tk, tw, tb, *_):
        q_proj, k_proj, w_flat, b_flat, _, out = ctx.saved_for_forward
        spec, rest_layout, gqa_mod_layout = ctx.meta

        def fn(q_i, k_i, w_i, b_i):
            return _mps_ld_pairwise_chunked(q_i, k_i, w_i, b_i, spec, rest_layout, gqa_mod_layout)

        t_out = eval_jvp_via_vjp(fn, (q_proj, k_proj, w_flat, b_flat), (tq, tk, tw, tb), out)
        return t_out, None

    @staticmethod
    def backward(ctx, grad_out: Tensor, _):
        q_proj, k_proj, w_flat, b_flat, meta_tensor, _ = ctx.saved_tensors
        spec, rest_layout, gqa_mod_layout = ctx.meta
        need_dq, need_dk, need_dw, need_db = ctx.needs_input_grad[:4]

        if needs_higher_order(q_proj, k_proj, w_flat, b_flat, grad_out):
            def fn(q_i, k_i, w_i, b_i):
                return _mps_ld_pairwise_chunked(q_i, k_i, w_i, b_i, spec, rest_layout, gqa_mod_layout)

            dq, dk, dw, db = eval_vjp(
                fn,
                (q_proj, k_proj, w_flat, b_flat),
                grad_out.float(),
                (need_dq, need_dk, need_dw, need_db)
            )
            return dq, dk, dw, db, None, None, None

        with raw_kernel_context():
            q_raw = ensure_aligned(unwrap_primal(q_proj))
            k_raw = ensure_aligned(unwrap_primal(k_proj))
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()
            grad_out_f32 = unwrap_primal(grad_out).float().contiguous()

            batch, heads, m, h1 = shape(q_raw, 'b h m c')
            _, k_heads, n, _ = shape(k_raw, 'b hk n c')
            sign_scale = -1.0 if spec.negate else 1.0

            if m == 0 or n == 0:
                dq = torch.zeros_like(q_raw) if need_dq else None
                dk = torch.zeros_like(k_raw) if need_dk else None
                dw = torch.zeros_like(w_raw) if need_dw else None
                db = torch.zeros_like(b_raw) if need_db else None
                return dq, dk, dw, db, None, None, None

            dq = dk = dw = db = None

            if spec.depth == 2:
                lib = compile_mps_pairwise_lib(q_raw.dtype, spec.act_ids[0])
                if need_dq or need_dw:
                    num_q_tiles = ceil_div(m, 16)
                    dq_f32 = torch.empty((batch, heads, m, h1), device = q_raw.device, dtype = torch.float32) if need_dq else q_raw.new_empty(1, dtype = torch.float32)
                    dw_part = torch.empty((batch, heads, num_q_tiles, h1), device = q_raw.device, dtype = torch.float32) if need_dw else q_raw.new_empty(1, dtype = torch.float32)

                    lib.pairwise_mlp2_bwd_dq_dw(
                        grad_out_f32, q_raw, k_raw, w_raw, dq_f32, dw_part,
                        (m, n, heads, k_heads),
                        (h1, spec.act_ids[0], int(spec.per_head), int(gqa_mod_layout)),
                        (num_q_tiles, int(need_dq), int(need_dw), 0),
                        (sign_scale, 0.0, 0.0, 0.0),
                        threads = (num_q_tiles * 128, ceil_div(h1, 8), batch * heads),
                        group_size = (128, 1, 1)
                    )
                    if need_dq:
                        dq = dq_f32.to(q_raw.dtype)
                    if need_dw:
                        dw = dw_part.sum(dim = (0, 2)) if spec.per_head else dw_part.sum(dim = (0, 1, 2), keepdim = False).unsqueeze(0)

                if need_db:
                    db_raw = (grad_out_f32 * sign_scale).sum(dim = (0, 2, 3)) if spec.per_head else (grad_out_f32 * sign_scale).sum().reshape(1)
                    db = db_raw.reshape_as(b_raw)

                if need_dk:
                    dk_f32 = torch.empty((batch, k_heads, n, h1), device = k_raw.device, dtype = torch.float32)
                    lib.pairwise_mlp2_bwd_dk(
                        grad_out_f32, q_raw, k_raw, w_raw, dk_f32,
                        (m, n, heads, k_heads),
                        (h1, spec.act_ids[0], int(spec.per_head), int(gqa_mod_layout)),
                        (sign_scale, 0.0, 0.0, 0.0),
                        threads = (ceil_div(n, 16) * 128, ceil_div(h1, 8), batch * k_heads),
                        group_size = (128, 1, 1)
                    )
                    dk = dk_f32.to(k_raw.dtype)
            else:
                lib = compile_mps_pairwise_lib(q_raw.dtype, None)
                if not exists(meta_tensor):
                    meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                max_h = max(spec.hidden_dims)
                total_w = w_raw.shape[-1]
                total_b = b_raw.shape[-1]
                planes_per_sg = 2 * (spec.depth - 1) + 3

                bytes_per_sg = (planes_per_sg * 8 * max_h + (total_w if need_dw else 0) + (total_b if need_db else 0)) * 4
                max_slots_mem = max(1, (32 * 1024 * 1024) // max(1, batch * heads * bytes_per_sg))
                num_slots = max(1, min(m, max_slots_mem, 32))
                num_sg_slots = num_slots

                dq_f32 = torch.zeros((batch, heads, m, h1), device = q_raw.device, dtype = torch.float32) if need_dq else q_raw.new_empty(1, dtype = torch.float32)
                dk_f32 = torch.zeros((batch, k_heads, n, h1), device = k_raw.device, dtype = torch.float32) if need_dk else k_raw.new_empty(1, dtype = torch.float32)
                dw_part = torch.zeros((batch, heads, num_sg_slots, total_w), device = q_raw.device, dtype = torch.float32) if need_dw else q_raw.new_empty(1, dtype = torch.float32)
                db_part = torch.zeros((batch, heads, num_sg_slots, total_b), device = q_raw.device, dtype = torch.float32) if need_db else q_raw.new_empty(1, dtype = torch.float32)
                scratch = torch.empty((batch * heads * num_sg_slots, planes_per_sg, 8, max_h), device = q_raw.device, dtype = torch.float32)

                lib.pairwise_mlp_deep_bwd(
                    grad_out_f32, q_raw, k_raw, w_raw, b_raw, meta_tensor,
                    dq_f32, dk_f32, dw_part, db_part, scratch,
                    (m, n, heads, k_heads),
                    (h1, spec.depth, max_h, total_w),
                    (total_b, num_slots, int(spec.per_head), int(gqa_mod_layout)),
                    (int(need_dq), int(need_dk), int(need_dw), int(need_db)),
                    (sign_scale, 0.0, 0.0, 0.0),
                    threads = (num_slots * 32, 1, batch * heads),
                    group_size = (32, 1, 1)
                )

                if need_dq:
                    dq = dq_f32.to(q_raw.dtype)
                if need_dk:
                    dk = dk_f32.to(k_raw.dtype)
                if need_dw:
                    dw = dw_part.sum(dim = (0, 2)) if spec.per_head else dw_part.sum(dim = (0, 1, 2)).unsqueeze(0)
                if need_db:
                    db = db_part.sum(dim = (0, 2)) if spec.per_head else db_part.sum(dim = (0, 1, 2)).unsqueeze(0)

            return dq, dk, dw, db, None, None, None

def mps_learned_distance_pairwise(
    q: Tensor,
    k: Tensor,
    spec: FusableMLPSpec,
    *,
    gqa_mod_layout: bool = True
) -> Tensor:
    assert_mps_learned_distance_available()
    orig_dtype = torch.promote_types(q.dtype, k.dtype)
    q_proj, k_proj = project_qk_layer1(q, k, spec, gqa_mod_layout = gqa_mod_layout)
    w_flat, b_flat, rest_layout = pack_mlp_rest(spec, q.device)
    out = MPSLearnedDistancePairwise.apply(q_proj, k_proj, w_flat, b_flat, spec, rest_layout, gqa_mod_layout)[0]
    return out.to(orig_dtype)

# flash attention (metal / mps)

@dataclass(frozen = True)
class MPSMLPFlashSpec:
    dtype: torch.dtype
    dim_v: int
    depth_is_2: bool
    act0: int | None
    causal: bool
    has_window: bool
    has_key_mask: bool
    has_full_mask: bool
    has_bias: bool
    has_softclamp: bool
    has_sink: bool
    sink_per_query: bool
    gqa_mod_layout: bool
    per_head: bool
    has_rel_proj: bool = False
    rel_r: int = 0
    cog_mode: int = COG_MODE_NONE

@dataclass(frozen = True)
class MPSMLPFlashKernels:
    lib: object
    nsg: int
    threads: int
    block_outer: int
    block_inner: int

def select_mps_mlp_flash_tiles(dim_v_pad: int, elem_bytes: int, depth_is_2: bool) -> tuple[int, int]:
    # Choose (NSG, BI) so threadgroup SRAM stays <= 16 KB
    # For depth >= 3, use NSG = 1 (32 threads) so threadgroup_barrier(mem_device) is single-simdgroup and zero-divergence
    if not depth_is_2:
        if dim_v_pad <= 128 or elem_bytes == 2:
            return (1, 16)
        return (1, 8)
    if dim_v_pad <= 128:
        return (4, 16)
    if elem_bytes == 2:
        return (4, 16)
    return (2, 8)

def build_mps_mlp_flash_source(spec: MPSMLPFlashSpec, nsg: int, bi: int) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    bank_pad = 8 if elem_bytes == 2 else 4
    v_stride = dim_v_pad + bank_pad
    dk_v = dim_v_pad // 8
    tg_size = nsg * 32
    bo = nsg * 8
    bt = bi // 8
    ss = bi + 4

    act_fwd_call = f'act_fwd_rt(z, {spec.act0}u)' if exists(spec.act0) else 'act_fwd_rt(z, act0)'
    act_fb_call  = f'act_fwd_bwd_rt(z, {spec.act0}u, a, da)' if exists(spec.act0) else 'act_fwd_bwd_rt(z, act0, a, da)'

    return f"""{MSL_COMMON_HEADER}
typedef {msl_type} T;

constant constexpr uint D_V = {spec.dim_v}, D_V_PAD = {dim_v_pad}, D_V_STRIDE = {v_stride}, DK_V = {dk_v};
constant constexpr uint NSG = {nsg}, TG = {tg_size}, BO = {bo}, BI = {bi}, BT = {bt}, SS = {ss};
constant constexpr bool DEPTH_IS_2     = {msl_bool(spec.depth_is_2)};
constant constexpr bool HAS_CAUSAL     = {msl_bool(spec.causal)};
constant constexpr bool HAS_WINDOW     = {msl_bool(spec.has_window)};
constant constexpr bool HAS_KEY_MASK   = {msl_bool(spec.has_key_mask)};
constant constexpr bool HAS_FULL_MASK  = {msl_bool(spec.has_full_mask)};
constant constexpr bool HAS_BIAS       = {msl_bool(spec.has_bias)};
constant constexpr bool HAS_SOFTCLAMP  = {msl_bool(spec.has_softclamp)};
constant constexpr bool HAS_SINK       = {msl_bool(spec.has_sink)};
constant constexpr bool SINK_PER_QUERY = {msl_bool(spec.sink_per_query)};
constant constexpr bool GQA_MOD_LAYOUT = {msl_bool(spec.gqa_mod_layout)};
constant constexpr bool PER_HEAD       = {msl_bool(spec.per_head)};
constant constexpr bool HAS_REL_PROJ   = {msl_bool(spec.has_rel_proj)};
constant constexpr uint REL_R          = {spec.rel_r};
constant constexpr uint COG_MODE       = {spec.cog_mode};

inline uint map_q_to_kv(uint head_q, uint H_kv, uint group_size) {{
    return GQA_MOD_LAYOUT ? (head_q % H_kv) : (head_q / group_size);
}}

inline uint map_kv_to_q(uint head_kv, uint group_idx, uint H_kv, uint group_size) {{
    return GQA_MOD_LAYOUT ? (group_idx * H_kv + head_kv) : (head_kv * group_size + group_idx);
}}

inline void zero_acc_v(thread simdgroup_matrix<float, 8, 8> acc[DK_V]) {{
    #pragma unroll
    for (uint i = 0; i < DK_V; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}}

inline void load_v_tile(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
    for (uint idx = tid; idx < BI * D_V_PAD; idx += TG) {{
        uint r = idx / D_V_PAD, c = idx - r * D_V_PAD, gr = base_row + r;
        dst[r * D_V_STRIDE + c] = (gr < max_rows && c < D_V) ? src[(ulong)gr * D_V + c] : T(0.0f);
    }}
}}

inline void load_sg_v_frags(
    device const T* src, threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[DK_V],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;
    for (uint off = 0; off < BO; off += BI) {{
        load_v_tile(src, smem, base_row + off, max_rows, tid);
        SYNC();
        if (sg_row >= off && sg_row < off + BI) {{
            uint lr = sg_row - off;
            #pragma unroll
            for (uint dk = 0; dk < DK_V; ++dk)
                simdgroup_load(frags[dk], smem + lr * D_V_STRIDE + dk * 8u, D_V_STRIDE);
        }}
        SYNC();
    }}
}}

inline void mma_nn_v_acc(
    threadgroup T* p_smem,
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> acc[DK_V]
) {{
    SG_SYNC();
    #pragma unroll
    for (uint t = 0; t < BT; ++t) {{
        simdgroup_matrix<T, 8, 8> p_frag;
        simdgroup_load(p_frag, p_smem + t * 8u, SS);
        #pragma unroll
        for (uint dk = 0; dk < DK_V; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_V_STRIDE + dk * 8u, D_V_STRIDE);
            simdgroup_multiply_accumulate(acc[dk], p_frag, b_frag, acc[dk]);
        }}
    }}
    SG_SYNC();
}}

inline void mma_nt_v(
    thread const simdgroup_matrix<T, 8, 8> a[DK_V],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[BT]
) {{
    #pragma unroll
    for (uint t = 0; t < BT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < DK_V; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * D_V_STRIDE + dk * 8u, D_V_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a[dk], b_frag, acc);
        }}
        out[t] = acc;
    }}
}}

inline void rescale_acc_v(
    thread simdgroup_matrix<float, 8, 8> acc[DK_V],
    threadgroup float* diag64, uint2 coord, uint lane, float alpha
) {{
    diag64[lane] = 0.0f;
    diag64[lane + 32u] = 0.0f;
    SG_SYNC();
    if (coord.y == 0u) diag64[coord.x * 9u] = alpha;
    SG_SYNC();
    simdgroup_matrix<float, 8, 8> diag_mat;
    simdgroup_load(diag_mat, diag64, 8);
    #pragma unroll
    for (uint i = 0; i < DK_V; ++i) {{
        simdgroup_matrix<float, 8, 8> rescaled;
        simdgroup_multiply(rescaled, diag_mat, acc[i]);
        acc[i] = rescaled;
    }}
    SG_SYNC();
}}

inline void store_sg_v(
    thread const simdgroup_matrix<float, 8, 8> acc[DK_V],
    device T* dst, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;
    device T* row_dst = dst + (ulong)global_row * D_V;
    #pragma unroll
    for (uint dk = 0; dk < DK_V; ++dk) {{
        uint col = dk * 8u + coord.y;
        if (col < D_V)      row_dst[col]      = T(acc[dk].thread_elements()[0] * post_scale);
        if (col + 1u < D_V) row_dst[col + 1u] = T(acc[dk].thread_elements()[1] * post_scale);
    }}
}}

inline void load_key_mask_tile(device const uchar* mask_ptr, threadgroup uchar* smem_mask, int start, uint N_k, uint tid) {{
    if (!HAS_KEY_MASK || tid >= BI) return;
    uint gk = (uint)start + tid;
    smem_mask[tid] = (gk < N_k) ? mask_ptr[gk] : 0;
}}

inline bool qk_in_bounds(int gq, int gk, int causal_offset, uint win) {{
    return (!HAS_CAUSAL || gk <= gq + causal_offset) && (!HAS_WINDOW || gk >= gq + causal_offset - (int)win + 1);
}}

inline bool qk_full_valid(
    uint q_row, int gk, uint c, uint N_q, uint N_k, int causal_offset, uint win,
    threadgroup const uchar* smem_mask, device const uchar* full_mask, ulong full_mask_row
) {{
    if (q_row >= N_q || gk < 0 || gk >= (int)N_k) return false;
    if (!qk_in_bounds((int)q_row, gk, causal_offset, win)) return false;
    if (HAS_KEY_MASK && smem_mask[c] == 0) return false;
    if (HAS_FULL_MASK && full_mask[full_mask_row + (uint)gk] == 0) return false;
    return true;
}}

inline bool kq_full_valid(
    bool k_valid, int gq, uint k_row, uint N_q, int causal_offset, uint win,
    device const uchar* full_mask, uint b, uint head_q, uint mask_sb, uint mask_sh, uint mask_sq
) {{
    if (!k_valid || gq < 0 || gq >= (int)N_q) return false;
    if (!qk_in_bounds(gq, (int)k_row, causal_offset, win)) return false;
    if (HAS_FULL_MASK && full_mask[(ulong)b * mask_sb + (ulong)head_q * mask_sh + (ulong)gq * mask_sq + k_row] == 0) return false;
    return true;
}}

inline int2 k_loop_bounds(uint q_start, uint N_q, uint N_k, int causal_offset, uint win) {{
    int lo = HAS_WINDOW ? (max(0, (int)q_start + causal_offset - (int)win + 1) / (int)BI) * (int)BI : 0;
    int hi = HAS_CAUSAL ? min((int)N_k, (int)min(q_start + BO, N_q) - 1 + causal_offset + 1) : (int)N_k;
    return int2(lo, hi);
}}

inline int2 q_loop_bounds(uint k_start, uint N_q, uint N_k, int causal_offset, uint win) {{
    int lo = HAS_CAUSAL ? (max(0, (int)k_start - causal_offset) / (int)BI) * (int)BI : 0;
    int hi = HAS_WINDOW ? min((int)N_q, (int)min(k_start + BO, N_k) - 1 - causal_offset + (int)win) : (int)N_q;
    return int2(lo, hi);
}}

inline float eval_rel_proj(
    device const float* rel_w,
    device const float* rel_bank,
    ulong q_row_idx,
    int gq, int gk,
    int causal_offset, uint rel_max_dist, uint prefix_kv
) {{
    if (!HAS_REL_PROJ) return 0.0f;
    if (gk < (int)prefix_kv) return 0.0f;
    int dist = gq + causal_offset - gk;
    if (dist < 0 || dist >= (int)rel_max_dist) return 0.0f;
    device const float* w_row = rel_w + q_row_idx * REL_R;
    float acc = 0.0f;
    for (uint r = 0; r < REL_R; ++r)
        acc = fma(w_row[r], rel_bank[(ulong)r * rel_max_dist + (uint)dist], acc);
    return acc;
}}

inline void accum_rel_proj_grads(
    thread const float ds_vals[BT * 2],
    device const float* rel_w,
    device const float* rel_bank,
    device float* d_rel_w,
    device float* d_rel_bank,
    ulong q_off, uint q_start, uint sg, uint q_row, int k_start,
    uint N_q, uint N_k, int causal_offset, uint rel_max_dist, uint prefix_kv,
    uint2 coord, bool do_rel_w, bool do_rel_bank
) {{
    if (!HAS_REL_PROJ || !(do_rel_w || do_rel_bank)) return;

    const int sg_q0 = (int)(q_start + sg * 8u);
    const int d_min = sg_q0 + causal_offset - (k_start + (int)BI - 1);
    const int d_max = sg_q0 + 7 + causal_offset - max(k_start, (int)prefix_kv);
    if (k_start + (int)BI <= (int)prefix_kv || d_max < 0 || d_min >= (int)rel_max_dist) return;

    for (uint r = 0; r < REL_R; ++r) {{
        float dw_acc = 0.0f;
        const float w_qr = (do_rel_bank && q_row < N_q) ? rel_w[(q_off + q_row) * REL_R + r] : 0.0f;

        #pragma unroll
        for (uint t = 0; t < BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                int gk = k_start + (int)(t * 8u + coord.y + e);
                int dist = (int)q_row + causal_offset - gk;
                if (q_row >= N_q || gk < (int)prefix_kv || gk >= (int)N_k || dist < 0 || dist >= (int)rel_max_dist) continue;

                float dsv = ds_vals[t * 2u + e];
                ulong bank_idx = (ulong)r * rel_max_dist + (uint)dist;
                if (do_rel_w) dw_acc = fma(dsv, rel_bank[bank_idx], dw_acc);
                if (do_rel_bank && dsv != 0.0f) atomic_add_f32(d_rel_bank + bank_idx, dsv * w_qr);
            }}
        }}

        if (!do_rel_w) continue;

        dw_acc = sg_row_sum(dw_acc);
        if (coord.y == 0u && q_row < N_q)
            d_rel_w[(q_off + q_row) * REL_R + r] += dw_acc;
    }}
}}

inline float cog_sign_f(float x) {{
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}}

inline bool is_head_cog(uint h, device const uchar* cog_mask) {{
    return (COG_MODE == 1u) || ((COG_MODE == 2u) && (cog_mask[h] != 0));
}}

inline float cog_mag(float sc, bool is_cog) {{
    return is_cog ? fabs(sc) : sc;
}}

inline float cog_ds(float p_sec2, float dp, float delta, bool is_cog) {{
    return is_cog ? fma(fabs(p_sec2), dp, -p_sec2 * delta) : (p_sec2 * (dp - delta));
}}

inline float score_to_log2(float raw, float eff_scale, float softclamp, float inv_softclamp, float bias_val) {{
    float s = raw * eff_scale + ((HAS_BIAS || HAS_REL_PROJ) ? bias_val : 0.0f);
    if (HAS_SOFTCLAMP) s = softclamp * tanh(s * inv_softclamp);
    return s * LOG2E_F;
}}

inline float prob_and_sec2(
    float raw, float lse, float eff_scale, float softclamp, float inv_softclamp,
    float bias_val, thread float& sec2, bool is_cog = false
) {{
    float s = raw * eff_scale + ((HAS_BIAS || HAS_REL_PROJ) ? bias_val : 0.0f);
    if (HAS_SOFTCLAMP) {{
        float t = tanh(s * inv_softclamp);
        sec2 = 1.0f - t * t;
        s = softclamp * t;
    }} else {{
        sec2 = 1.0f;
    }}
    if (!is_cog) return fast::exp2(fma(s, LOG2E_F, -lse));
    return cog_sign_f(s) * fast::exp2(fma(fabs(s), LOG2E_F, -lse));
}}

// ---- preprocess delta[b, h, q] = sum_d dO[q, d] * O[q, d] ----
kernel void mlp_flash_bwd_delta(
    device const T* O     [[buffer(0)]],
    device const T* dO    [[buffer(1)]],
    device float*   Delta [[buffer(2)]],
    constant ulong4& dims [[buffer(3)]],  // N_q, H_q, 0, 0
    uint3 tg              [[threadgroup_position_in_grid]],
    uint  lane            [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, H_q = (uint)dims.y;
    const uint row = tg.x, head = tg.y, b = tg.z;
    if (row >= N_q) return;
    const ulong off = ((ulong)(b * H_q + head) * N_q + row);
    device const T* o_row = O + off * D_V;
    device const T* do_row = dO + off * D_V;
    float acc = 0.0f;
    for (uint d = lane; d < D_V; d += 32u)
        acc = fma(float(o_row[d]), float(do_row[d]), acc);
    acc = simd_sum(acc);
    if (lane == 0u) Delta[off] = acc;
}}

// ---- helper: deep MLP forward for 8 pairs (row_is_q ? (q_fixed, k_start..+7) : (q_start..+7, k_fixed)) ----
inline void sg_mlp_deep_score8(
    device const T* Q_ptr, device const T* K_ptr,
    device const float* W_head, device const float* B_head,
    device const int* layer_meta,
    device float* buf0, device float* buf1,
    threadgroup DeepSGStage& stg,
    threadgroup float* score_row_dst,
    uint fixed_idx, uint var_start, uint N_q, uint N_k,
    uint H1, uint depth, uint max_H, uint act0, bool row_is_q,
    uint lane
) {{
    for (uint c = lane; c < H1; c += 32u) {{
        if (row_is_q) {{
            float qv = (fixed_idx < N_q) ? float(Q_ptr[(ulong)fixed_idx * H1 + c]) : 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                uint gk = var_start + r;
                float kv = (gk < N_k) ? float(K_ptr[(ulong)gk * H1 + c]) : 0.0f;
                buf0[r * max_H + c] = act_fwd_rt(qv - kv, act0);
            }}
        }} else {{
            float kv = (fixed_idx < N_k) ? float(K_ptr[(ulong)fixed_idx * H1 + c]) : 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                uint gq = var_start + r;
                float qv = (gq < N_q) ? float(Q_ptr[(ulong)gq * H1 + c]) : 0.0f;
                buf0[r * max_H + c] = act_fwd_rt(qv - kv, act0);
            }}
        }}
    }}
    SG_DEV_SYNC();

    device float* cur = buf0;
    device float* nxt = buf1;
    for (uint l = 1u; l < depth - 1u; ++l) {{
        uint h_in   = (uint)layer_meta[l * 5u + 0u];
        uint h_out  = (uint)layer_meta[l * 5u + 1u];
        uint w_off  = (uint)layer_meta[l * 5u + 2u];
        uint b_off  = (uint)layer_meta[l * 5u + 3u];
        uint act_id = (uint)layer_meta[l * 5u + 4u];
        sg_deep_linear_act_fwd(cur, W_head + w_off, B_head + b_off, nxt, nxt, stg, h_in, h_out, max_H, act_id, false, lane);
        device float* tmp = cur; cur = nxt; nxt = tmp;
    }}

    const uint lf = depth - 1u;
    const uint h_last  = (uint)layer_meta[lf * 5u + 0u];
    const uint w_off_f = (uint)layer_meta[lf * 5u + 2u];
    const uint b_off_f = (uint)layer_meta[lf * 5u + 3u];
    device const float* w_last = W_head + w_off_f;
    const float b_last = B_head[b_off_f];

    for (uint r = 0; r < 8u; ++r) {{
        float acc = 0.0f;
        for (uint c = lane; c < h_last; c += 32u)
            acc = fma(cur[r * max_H + c], w_last[c], acc);
        acc = simd_sum(acc);
        if (lane == 0u) score_row_dst[r] = acc + b_last;
    }}
    SG_SYNC();
}}

// ---- helper: deep MLP backward for 8 pairs ----
inline void sg_mlp_deep_bwd8(
    device const T* Q_ptr, device const T* K_ptr,
    device const float* W_head, device const float* B_head,
    device const int* layer_meta,
    device float* z_base, device float* a_base,
    device float* da0_buf, device float* da1_buf, device float* dz_buf,
    device float* dX_fixed,  // dQ[q_row] if row_is_q else dK[k_row]
    device float* dW_slot, device float* dB_slot,
    threadgroup DeepSGStage& stg,
    threadgroup const float* draw8,
    uint fixed_idx, uint var_start, uint N_q, uint N_k,
    uint H1, uint depth, uint max_H, uint act0, bool row_is_q,
    bool need_dx, bool need_dw, bool need_db,
    uint lane
) {{
    float ds8[8];
    float ds_abs = 0.0f;
    for (uint r = 0; r < 8u; ++r) {{
        ds8[r] = draw8[r];
        ds_abs += fabs(ds8[r]);
    }}
    if (ds_abs == 0.0f) return;

    const uint num_hidden = depth - 1u;
    const ulong plane = 8ul * max_H;
    device float* z0 = z_base;
    device float* a0 = a_base;

    for (uint c = lane; c < H1; c += 32u) {{
        if (row_is_q) {{
            float qv = (fixed_idx < N_q) ? float(Q_ptr[(ulong)fixed_idx * H1 + c]) : 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                uint gk = var_start + r;
                float kv = (gk < N_k) ? float(K_ptr[(ulong)gk * H1 + c]) : 0.0f;
                float zv = qv - kv;
                z0[r * max_H + c] = zv;
                a0[r * max_H + c] = act_fwd_rt(zv, act0);
            }}
        }} else {{
            float kv = (fixed_idx < N_k) ? float(K_ptr[(ulong)fixed_idx * H1 + c]) : 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                uint gq = var_start + r;
                float qv = (gq < N_q) ? float(Q_ptr[(ulong)gq * H1 + c]) : 0.0f;
                float zv = qv - kv;
                z0[r * max_H + c] = zv;
                a0[r * max_H + c] = act_fwd_rt(zv, act0);
            }}
        }}
    }}
    SG_DEV_SYNC();

    for (uint l = 1u; l < num_hidden; ++l) {{
        uint h_in   = (uint)layer_meta[l * 5u + 0u];
        uint h_out  = (uint)layer_meta[l * 5u + 1u];
        uint w_off  = (uint)layer_meta[l * 5u + 2u];
        uint b_off  = (uint)layer_meta[l * 5u + 3u];
        uint act_id = (uint)layer_meta[l * 5u + 4u];
        sg_deep_linear_act_fwd(
            a_base + (ulong)(l - 1u) * plane,
            W_head + w_off, B_head + b_off,
            z_base + (ulong)l * plane,
            a_base + (ulong)l * plane,
            stg, h_in, h_out, max_H, act_id, true, lane
        );
    }}

    const uint lf = num_hidden;
    const uint h_last  = (uint)layer_meta[lf * 5u + 0u];
    const uint w_off_f = (uint)layer_meta[lf * 5u + 2u];
    const uint b_off_f = (uint)layer_meta[lf * 5u + 3u];
    device const float* w_last = W_head + w_off_f;
    device float* a_last = a_base + (ulong)(num_hidden - 1u) * plane;

    if (need_db && lane == 0u) {{
        float sb = 0.0f;
        for (uint r = 0; r < 8u; ++r) sb += ds8[r];
        dB_slot[b_off_f] += sb;
    }}
    for (uint c = lane; c < h_last; c += 32u) {{
        float wv = w_last[c];
        float dw_c = 0.0f;
        for (uint r = 0; r < 8u; ++r) {{
            float g = ds8[r];
            if (need_dw) dw_c = fma(g, a_last[r * max_H + c], dw_c);
            da0_buf[r * max_H + c] = g * wv;
        }}
        if (need_dw) dW_slot[w_off_f + c] += dw_c;
    }}
    SG_DEV_SYNC();

    device float* da_cur = da0_buf;
    device float* da_nxt = da1_buf;

    for (int l = (int)num_hidden - 1; l >= 1; --l) {{
        uint h_in   = (uint)layer_meta[l * 5 + 0];
        uint h_out  = (uint)layer_meta[l * 5 + 1];
        uint w_off  = (uint)layer_meta[l * 5 + 2];
        uint b_off  = (uint)layer_meta[l * 5 + 3];
        uint act_id = (uint)layer_meta[l * 5 + 4];
        device float* z_l = z_base + (ulong)l * plane;
        device float* a_prev = a_base + (ulong)(l - 1) * plane;

        for (uint c = lane; c < h_out; c += 32u) {{
            float db_c = 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                float dz = da_cur[r * max_H + c] * act_bwd_rt(z_l[r * max_H + c], act_id);
                dz_buf[r * max_H + c] = dz;
                db_c += dz;
            }}
            if (need_db) dB_slot[b_off + c] += db_c;
        }}
        SG_DEV_SYNC();

        if (need_dw) {{
            sg_deep_accum_dw(a_prev, dz_buf, dW_slot + w_off, stg, h_in, h_out, max_H, lane);
        }}
        sg_deep_backprop_da(dz_buf, W_head + w_off, da_nxt, stg, h_in, h_out, max_H, lane);
        device float* tmp = da_cur; da_cur = da_nxt; da_nxt = tmp;
    }}

    if (need_dx && fixed_idx < (row_is_q ? N_q : N_k)) {{
        const float dx_sign = row_is_q ? 1.0f : -1.0f;
        for (uint c = lane; c < H1; c += 32u) {{
            float acc = 0.0f;
            for (uint r = 0; r < 8u; ++r) {{
                acc += da_cur[r * max_H + c] * act_bwd_rt(z0[r * max_H + c], act0);
            }}
            dX_fixed[(ulong)fixed_idx * H1 + c] += dx_sign * acc;
        }}
    }}
    SG_SYNC();
}}

// ---- FLASH ATTENTION FORWARD ----
kernel void mlp_flash_fwd(
    device const T*     Q_proj     [[buffer(0)]],
    device const T*     K_proj     [[buffer(1)]],
    device const T*     V          [[buffer(2)]],
    device const float* W_flat     [[buffer(3)]],
    device const float* B_flat     [[buffer(4)]],
    device const int*   layer_meta [[buffer(5)]],
    device const uchar* key_mask   [[buffer(6)]],
    device const float* attn_bias  [[buffer(7)]],
    device const float* sink       [[buffer(8)]],
    device T*           O          [[buffer(9)]],
    device float*       L          [[buffer(10)]],
    device float*       scratch    [[buffer(11)]],
    constant ulong4&    dims       [[buffer(12)]], // N_q, N_k, H_q, H_kv
    constant ulong4&    dims2      [[buffer(13)]], // H_k, H1, depth, max_H
    constant ulong4&    dims3      [[buffer(14)]], // total_w, total_b, num_slots, act0
    constant ulong4&    mask_cfg   [[buffer(15)]], // window_size, mask_sb, mask_sh, mask_sq
    constant ulong4&    bias_cfg   [[buffer(16)]], // bias_sb, bias_sh, bias_sq, 0
    constant float4&    f_cfg      [[buffer(17)]], // eff_scale, softclamp, inv_softclamp, 0
    device const float* rel_w      [[buffer(18)]],
    device const float* rel_bank   [[buffer(19)]],
    constant ulong4&    rel_cfg    [[buffer(20)]], // rel_max_dist, prefix_kv, 0, 0
    device const uchar* cog_mask   [[buffer(21)]],
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint H_k = (uint)dims2.x, H1 = (uint)dims2.y, depth = (uint)dims2.z, max_H = (uint)dims2.w;
    const uint total_w = (uint)dims3.x, total_b = (uint)dims3.y, num_slots = (uint)dims3.z, act0 = (uint)dims3.w; (void)act0;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint bias_sb = (uint)bias_cfg.x, bias_sh = (uint)bias_cfg.y, bias_sq = (uint)bias_cfg.z;
    const uint rel_max_dist = (uint)rel_cfg.x, prefix_kv = (uint)rel_cfg.y;
    const float eff_scale = f_cfg.x, softclamp = f_cfg.y, inv_softclamp = f_cfg.z;

    const uint slot = tg.x, head_q = tg.y, batch_idx = tg.z;
    const bool head_cog = is_head_cog(head_q, cog_mask);
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const uint head_k = (H_k == H_q) ? head_q : head_kv;
    const uint head_mlp = PER_HEAD ? head_q : 0u;
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong k_off = (ulong)(batch_idx * H_k + head_k) * N_k;
    const ulong v_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q_proj + q_off * H1;
    device const T* K_ptr = K_proj + k_off * H1;
    device const T* V_ptr = V + v_off * D_V;
    device const float* W_head = W_flat + (ulong)head_mlp * total_w;
    device const float* B_head = B_flat + (ulong)head_mlp * total_b;
    device T* O_ptr = O + q_off * D_V;
    device float* L_ptr = L + q_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_v[BI * D_V_STRIDE];
    threadgroup float smem_k[DEPTH_IS_2 ? (BI * 16) : 1];
    threadgroup float smem_w[DEPTH_IS_2 ? 16 : 1];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? BI : 1];
    threadgroup union {{ T probs[8 * SS]; float diag[64]; float scores[8 * BI]; }} sg_scratch[NSG];
    threadgroup DeepSGStage deep_stg[DEPTH_IS_2 ? 1 : NSG];

    const uint2 coord = sg_lane_coord(lane);
    const uint num_q_tiles = (N_q + BO - 1u) / BO;
    const int causal_offset = (int)N_k - (int)N_q;
    const float b2_val = DEPTH_IS_2 ? B_head[0] : 0.0f;

    const ulong sg_global = ((ulong)(batch_idx * H_q + head_q) * num_slots + slot) * NSG + sg;
    device float* buf0 = DEPTH_IS_2 ? nullptr : (scratch + sg_global * 2ul * 8ul * max_H);
    device float* buf1 = DEPTH_IS_2 ? nullptr : (buf0 + 8ul * max_H);

    for (uint q_tile = slot; q_tile < num_q_tiles; q_tile += num_slots) {{
        const uint q_start = (HAS_CAUSAL ? (num_q_tiles - 1u - q_tile) : q_tile) * BO;
        const uint q_row = q_start + sg * 8u + coord.x;
        const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
        const ulong bias_row_off = HAS_BIAS ? ((ulong)batch_idx * bias_sb + (ulong)head_q * bias_sh + (ulong)min(q_row, N_q - 1u) * bias_sq) : 0;

        simdgroup_matrix<float, 8, 8> o_frag[DK_V];
        zero_acc_v(o_frag);

        float run_max = -INFINITY, run_sum = 0.0f;
        if (HAS_SINK && q_row < N_q) {{
            float sink_val = SINK_PER_QUERY ? sink[q_off + q_row] : sink[head_q];
            run_max = cog_mag(sink_val, head_cog) * LOG2E_F;
            run_sum = 1.0f;
        }}

        const int2 kb = k_loop_bounds(q_start, N_q, N_k, causal_offset, window_size);
        threadgroup T* p_row = sg_scratch[sg].probs + coord.x * SS + coord.y;

        for (int k_start = kb.x; k_start < kb.y; k_start += BI) {{
            load_v_tile(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, tid);
            SYNC();

            float raw_vals[BT * 2];
            if (DEPTH_IS_2) {{
                #pragma unroll
                for (uint i = 0; i < BT * 2u; ++i) raw_vals[i] = b2_val;

                for (uint c_base = 0; c_base < H1; c_base += 16u) {{
                    for (uint idx = tid; idx < BI * 16u; idx += TG) {{
                        uint kr = idx >> 4u, kc = idx & 15u;
                        uint gk = (uint)k_start + kr, gc = c_base + kc;
                        smem_k[idx] = (gk < N_k && gc < H1) ? float(K_ptr[(ulong)gk * H1 + gc]) : 0.0f;
                    }}
                    if (tid < 16u) {{
                        uint gc = c_base + tid;
                        smem_w[tid] = (gc < H1) ? W_head[gc] : 0.0f;
                    }}
                    SYNC();

                    if (q_row < N_q) {{
                        const uint c_lim = min(16u, H1 - c_base);
                        device const T* q_row_ptr = Q_ptr + (ulong)q_row * H1 + c_base;
                        for (uint c = 0; c < c_lim; ++c) {{
                            float qv = float(q_row_ptr[c]);
                            float wv = smem_w[c];
                            #pragma unroll
                            for (uint t = 0; t < BT; ++t) {{
                                #pragma unroll
                                for (uint e = 0; e < 2u; ++e) {{
                                    uint kl = t * 8u + coord.y + e;
                                    float z = qv - smem_k[kl * 16u + c];
                                    raw_vals[t * 2u + e] = fma(wv, {act_fwd_call}, raw_vals[t * 2u + e]);
                                }}
                            }}
                        }}
                    }}
                    SYNC();
                }}
            }} else {{
                // Deep MLP: compute 8xBI raw scores into sg_scratch[sg].scores
                for (uint rl = 0; rl < 8u; ++rl) {{
                    uint gq = q_start + sg * 8u + rl;
                    for (uint t = 0; t < BT; ++t) {{
                        sg_mlp_deep_score8(
                            Q_ptr, K_ptr, W_head, B_head, layer_meta,
                            buf0, buf1, deep_stg[sg],
                            sg_scratch[sg].scores + rl * BI + t * 8u,
                            gq, (uint)k_start + t * 8u, N_q, N_k,
                            H1, depth, max_H, act0, true, lane
                        );
                    }}
                }}
                #pragma unroll
                for (uint t = 0; t < BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        raw_vals[t * 2u + e] = sg_scratch[sg].scores[coord.x * BI + t * 8u + coord.y + e];
                    }}
                }}
                SG_SYNC();
            }}

            float local_max = -INFINITY;
            float tile_scores[BT * 2];
            #pragma unroll
            for (uint t = 0; t < BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint kl = t * 8u + coord.y + e;
                    int gk = k_start + (int)kl;
                    if (!qk_full_valid(q_row, gk, kl, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row)) {{
                        tile_scores[t * 2u + e] = -INFINITY;
                        continue;
                    }}
                    float bv = (HAS_BIAS ? attn_bias[bias_row_off + (uint)gk] : 0.0f)
                             + eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv);
                    float sc = score_to_log2(raw_vals[t * 2u + e], eff_scale, softclamp, inv_softclamp, bv);
                    tile_scores[t * 2u + e] = sc;
                    local_max = max(local_max, cog_mag(sc, head_cog));
                }}
            }}

            const float tile_max = sg_row_max(local_max);
            const float cand_max = max(run_max, tile_max);
            const bool need_rescale = simd_any(run_max != -INFINITY && (cand_max - run_max) > 8.0f);

            if (need_rescale) {{
                float alpha = (run_max == -INFINITY || cand_max == run_max) ? 1.0f : fast::exp2(run_max - cand_max);
                rescale_acc_v(o_frag, sg_scratch[sg].diag, coord, lane, alpha);
                run_sum *= alpha;
                run_max = cand_max;
            }} else if (run_max == -INFINITY && tile_max > -INFINITY) {{
                run_max = tile_max;
            }}

            float local_sum = 0.0f;
            #pragma unroll
            for (uint t = 0; t < BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    float sc = tile_scores[t * 2u + e];
                    float prob = (sc > -INFINITY) ? fast::exp2(cog_mag(sc, head_cog) - run_max) : 0.0f;
                    p_row[t * 8u + e] = T(head_cog ? (cog_sign_f(sc) * prob) : prob);
                    local_sum += prob;
                }}
            }}
            run_sum += sg_row_sum(local_sum);

            mma_nn_v_acc(sg_scratch[sg].probs, smem_v, o_frag);
            SYNC();
        }}

        if (coord.y == 0u && q_row < N_q)
            L_ptr[q_row] = (run_sum > 0.0f) ? (run_max + log2(run_sum)) : INFINITY;

        const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
        store_sg_v(o_frag, O_ptr, q_start + sg * 8u, N_q, coord, inv_sum);
        SYNC();
    }}
}}

// ---- FLASH ATTENTION BACKWARD: dQ_proj + dW_partials + dB_partials + dBias ----
kernel void mlp_flash_bwd_dq(
    device const T*     Q_proj     [[buffer(0)]],
    device const T*     K_proj     [[buffer(1)]],
    device const T*     V          [[buffer(2)]],
    device const T*     dO         [[buffer(3)]],
    device const float* L          [[buffer(4)]],
    device const float* Delta      [[buffer(5)]],
    device const float* W_flat     [[buffer(6)]],
    device const float* B_flat     [[buffer(7)]],
    device const int*   layer_meta [[buffer(8)]],
    device const uchar* key_mask   [[buffer(9)]],
    device const float* attn_bias  [[buffer(10)]],
    device float*       dQ_proj    [[buffer(11)]],
    device float*       dW_part    [[buffer(12)]],
    device float*       dB_part    [[buffer(13)]],
    device float*       dBias      [[buffer(14)]],
    device float*       scratch    [[buffer(15)]],
    constant ulong4&    dims       [[buffer(16)]], // N_q, N_k, H_q, H_kv
    constant ulong4&    dims2      [[buffer(17)]], // H_k, H1, depth, max_H
    constant ulong4&    dims3      [[buffer(18)]], // total_w, total_b, num_slots, act0
    constant ulong4&    mask_cfg   [[buffer(19)]], // window_size, mask_sb, mask_sh, mask_sq
    constant ulong4&    bias_cfg   [[buffer(20)]], // bias_sb, bias_sh, bias_sq, flags (bit0=dq, bit1=dw, bit2=db, bit3=dbias, bit4=bias_bcast, bit5=drel_w, bit6=drel_bank)
    constant float4&    f_cfg      [[buffer(21)]], // eff_scale, softclamp, inv_softclamp, 0
    device const float* rel_w      [[buffer(22)]],
    device const float* rel_bank   [[buffer(23)]],
    device float*       d_rel_w    [[buffer(24)]],
    device float*       d_rel_bank [[buffer(25)]],
    constant ulong4&    rel_cfg    [[buffer(26)]], // rel_max_dist, prefix_kv, 0, 0
    device const uchar* cog_mask   [[buffer(27)]],
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint H_k = (uint)dims2.x, H1 = (uint)dims2.y, depth = (uint)dims2.z, max_H = (uint)dims2.w;
    const uint total_w = (uint)dims3.x, total_b = (uint)dims3.y, num_slots = (uint)dims3.z, act0 = (uint)dims3.w; (void)act0;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint bias_sb = (uint)bias_cfg.x, bias_sh = (uint)bias_cfg.y, bias_sq = (uint)bias_cfg.z;
    const uint rel_max_dist = (uint)rel_cfg.x, prefix_kv = (uint)rel_cfg.y;
    const uint flags = (uint)bias_cfg.w;
    const bool need_dq = (flags & 1u) != 0u;
    const bool need_dw = (flags & 2u) != 0u;
    const bool need_db = (flags & 4u) != 0u;
    const bool need_dbias = (flags & 8u) != 0u;
    const bool bias_bcast = (flags & 16u) != 0u;
    const bool need_drel_w = (flags & 32u) != 0u;
    const bool need_drel_bank = (flags & 64u) != 0u;
    const float eff_scale = f_cfg.x, softclamp = f_cfg.y, inv_softclamp = f_cfg.z;

    const uint slot = tg.x, head_q = tg.y, batch_idx = tg.z;
    const bool head_cog = is_head_cog(head_q, cog_mask);
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const uint head_k = (H_k == H_q) ? head_q : head_kv;
    const uint head_mlp = PER_HEAD ? head_q : 0u;
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong k_off = (ulong)(batch_idx * H_k + head_k) * N_k;
    const ulong v_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q_proj + q_off * H1;
    device const T* K_ptr = K_proj + k_off * H1;
    device const T* V_ptr = V + v_off * D_V;
    device const T* dO_ptr = dO + q_off * D_V;
    device const float* L_ptr = L + q_off;
    device const float* D_ptr = Delta + q_off;
    device const float* W_head = W_flat + (ulong)head_mlp * total_w;
    device const float* B_head = B_flat + (ulong)head_mlp * total_b;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    const ulong sg_global = ((ulong)(batch_idx * H_q + head_q) * num_slots + slot) * NSG + sg;
    device float* dQ_head = dQ_proj + q_off * H1;
    device float* dW_slot = dW_part + sg_global * total_w;
    device float* dB_slot = dB_part + sg_global * total_b;

    alignas(16) threadgroup T smem_v[BI * D_V_STRIDE];
    threadgroup float smem_k[DEPTH_IS_2 ? (BI * 16) : 1];
    threadgroup float smem_w[DEPTH_IS_2 ? 16 : 1];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? BI : 1];
    threadgroup float sg_scores[NSG * 8 * BI];
    threadgroup DeepSGStage deep_stg[DEPTH_IS_2 ? 1 : NSG];

    const uint2 coord = sg_lane_coord(lane);
    const uint num_q_tiles = (N_q + BO - 1u) / BO;
    const int causal_offset = (int)N_k - (int)N_q;
    const float b2_val = DEPTH_IS_2 ? B_head[0] : 0.0f;

    const uint num_hidden = depth - 1u;
    const ulong plane = 8ul * max_H;
    const ulong planes_per_sg = 2ul * num_hidden + 3ul;
    device float* sg_base = DEPTH_IS_2 ? nullptr : (scratch + sg_global * planes_per_sg * plane);
    device float* z_base  = sg_base;
    device float* a_base  = sg_base + (ulong)num_hidden * plane;
    device float* da0_buf = sg_base + (ulong)(2u * num_hidden) * plane;
    device float* da1_buf = da0_buf + plane;
    device float* dz_buf  = da1_buf + plane;

    float db2_acc = 0.0f;

    for (uint q_tile = slot; q_tile < num_q_tiles; q_tile += num_slots) {{
        const uint q_start = (HAS_CAUSAL ? (num_q_tiles - 1u - q_tile) : q_tile) * BO;
        const uint q_row = q_start + sg * 8u + coord.x;
        const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
        const ulong bias_row_off = HAS_BIAS ? ((ulong)batch_idx * bias_sb + (ulong)head_q * bias_sh + (ulong)min(q_row, N_q - 1u) * bias_sq) : 0;

        simdgroup_matrix<T, 8, 8> do_frag[DK_V];
        load_sg_v_frags(dO_ptr, smem_v, do_frag, q_start, N_q, sg, tid);

        const float lse_q = (q_row < N_q) ? L_ptr[q_row] : INFINITY;
        const float delta_q = (q_row < N_q) ? D_ptr[q_row] : 0.0f;
        const int2 kb = k_loop_bounds(q_start, N_q, N_k, causal_offset, window_size);

        for (int k_start = kb.x; k_start < kb.y; k_start += BI) {{
            load_v_tile(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> dp_frag[BT];
            mma_nt_v(do_frag, smem_v, dp_frag);

            float raw_vals[BT * 2];
            if (DEPTH_IS_2) {{
                #pragma unroll
                for (uint i = 0; i < BT * 2u; ++i) raw_vals[i] = b2_val;

                for (uint c_base = 0; c_base < H1; c_base += 16u) {{
                    for (uint idx = tid; idx < BI * 16u; idx += TG) {{
                        uint kr = idx >> 4u, kc = idx & 15u;
                        uint gk = (uint)k_start + kr, gc = c_base + kc;
                        smem_k[idx] = (gk < N_k && gc < H1) ? float(K_ptr[(ulong)gk * H1 + gc]) : 0.0f;
                    }}
                    if (tid < 16u) {{
                        uint gc = c_base + tid;
                        smem_w[tid] = (gc < H1) ? W_head[gc] : 0.0f;
                    }}
                    SYNC();

                    if (q_row < N_q) {{
                        const uint c_lim = min(16u, H1 - c_base);
                        device const T* q_row_ptr = Q_ptr + (ulong)q_row * H1 + c_base;
                        for (uint c = 0; c < c_lim; ++c) {{
                            float qv = float(q_row_ptr[c]);
                            float wv = smem_w[c];
                            #pragma unroll
                            for (uint t = 0; t < BT; ++t) {{
                                #pragma unroll
                                for (uint e = 0; e < 2u; ++e) {{
                                    uint kl = t * 8u + coord.y + e;
                                    float z = qv - smem_k[kl * 16u + c];
                                    raw_vals[t * 2u + e] = fma(wv, {act_fwd_call}, raw_vals[t * 2u + e]);
                                }}
                            }}
                        }}
                    }}
                    SYNC();
                }}
            }} else {{
                for (uint rl = 0; rl < 8u; ++rl) {{
                    uint gq = q_start + sg * 8u + rl;
                    for (uint t = 0; t < BT; ++t) {{
                        sg_mlp_deep_score8(
                            Q_ptr, K_ptr, W_head, B_head, layer_meta,
                            z_base, a_base, deep_stg[sg],
                            sg_scores + (sg * 8u + rl) * BI + t * 8u,
                            gq, (uint)k_start + t * 8u, N_q, N_k,
                            H1, depth, max_H, act0, true, lane
                        );
                    }}
                }}
                #pragma unroll
                for (uint t = 0; t < BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        raw_vals[t * 2u + e] = sg_scores[(sg * 8u + coord.x) * BI + t * 8u + coord.y + e];
                    }}
                }}
                SG_SYNC();
            }}

            float draw_vals[BT * 2];
            float ds_pre_vals[BT * 2];
            #pragma unroll
            for (uint t = 0; t < BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint kl = t * 8u + coord.y + e;
                    int gk = k_start + (int)kl;
                    if (!qk_full_valid(q_row, gk, kl, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row) || lse_q == INFINITY) {{
                        draw_vals[t * 2u + e] = 0.0f;
                        ds_pre_vals[t * 2u + e] = 0.0f;
                        continue;
                    }}
                    float bv = (HAS_BIAS ? attn_bias[bias_row_off + (uint)gk] : 0.0f)
                             + eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv);
                    float sec2 = 1.0f;
                    float p = prob_and_sec2(raw_vals[t * 2u + e], lse_q, eff_scale, softclamp, inv_softclamp, bv, sec2, head_cog);
                    float ds_pre = cog_ds(p * sec2, dp_frag[t].thread_elements()[e], delta_q, head_cog);
                    ds_pre_vals[t * 2u + e] = ds_pre;
                    if (HAS_BIAS && need_dbias) {{
                        if (bias_bcast) atomic_add_f32(dBias + bias_row_off + (uint)gk, ds_pre);
                        else dBias[bias_row_off + (uint)gk] = ds_pre;
                    }}
                    float dr = ds_pre * eff_scale;
                    draw_vals[t * 2u + e] = dr;
                    if (DEPTH_IS_2 && need_db) db2_acc += dr;
                }}
            }}

            accum_rel_proj_grads(
                ds_pre_vals, rel_w, rel_bank, d_rel_w, d_rel_bank,
                q_off, q_start, sg, q_row, k_start, N_q, N_k,
                causal_offset, rel_max_dist, prefix_kv, coord, need_drel_w, need_drel_bank
            );

            if (DEPTH_IS_2) {{
                if (need_dq || need_dw) {{
                    for (uint c_base = 0; c_base < H1; c_base += 16u) {{
                        for (uint idx = tid; idx < BI * 16u; idx += TG) {{
                            uint kr = idx >> 4u, kc = idx & 15u;
                            uint gk = (uint)k_start + kr, gc = c_base + kc;
                            smem_k[idx] = (gk < N_k && gc < H1) ? float(K_ptr[(ulong)gk * H1 + gc]) : 0.0f;
                        }}
                        if (tid < 16u) {{
                            uint gc = c_base + tid;
                            smem_w[tid] = (gc < H1) ? W_head[gc] : 0.0f;
                        }}
                        SYNC();

                        const uint c_lim = min(16u, H1 - c_base);
                        for (uint c = 0; c < c_lim; ++c) {{
                            float qv = (q_row < N_q) ? float(Q_ptr[(ulong)q_row * H1 + c_base + c]) : 0.0f;
                            float wv = smem_w[c];
                            float dq_c = 0.0f, dw_c = 0.0f;
                            #pragma unroll
                            for (uint t = 0; t < BT; ++t) {{
                                #pragma unroll
                                for (uint e = 0; e < 2u; ++e) {{
                                    float dr = draw_vals[t * 2u + e];
                                    if (dr == 0.0f) continue;
                                    uint kl = t * 8u + coord.y + e;
                                    float z = qv - smem_k[kl * 16u + c];
                                    float a, da;
                                    {act_fb_call};
                                    if (need_dq) dq_c = fma(dr * wv, da, dq_c);
                                    if (need_dw) dw_c = fma(dr, a, dw_c);
                                }}
                            }}
                            if (need_dq) {{
                                dq_c = sg_row_sum(dq_c);
                                if (coord.y == 0u && q_row < N_q)
                                    dQ_head[(ulong)q_row * H1 + c_base + c] += dq_c;
                            }}
                            if (need_dw) {{
                                dw_c = simd_sum(dw_c);
                                if (lane == 0u)
                                    dW_slot[c_base + c] += dw_c;
                            }}
                        }}
                        SYNC();
                    }}
                }}
            }} else {{
                if (need_dq || need_dw || need_db) {{
                    #pragma unroll
                    for (uint t = 0; t < BT; ++t) {{
                        #pragma unroll
                        for (uint e = 0; e < 2u; ++e) {{
                            sg_scores[(sg * 8u + coord.x) * BI + t * 8u + coord.y + e] = draw_vals[t * 2u + e];
                        }}
                    }}
                    SG_SYNC();
                    for (uint rl = 0; rl < 8u; ++rl) {{
                        uint gq = q_start + sg * 8u + rl;
                        for (uint t = 0; t < BT; ++t) {{
                            sg_mlp_deep_bwd8(
                                Q_ptr, K_ptr, W_head, B_head, layer_meta,
                                z_base, a_base, da0_buf, da1_buf, dz_buf,
                                dQ_head, dW_slot, dB_slot, deep_stg[sg],
                                sg_scores + (sg * 8u + rl) * BI + t * 8u,
                                gq, (uint)k_start + t * 8u, N_q, N_k,
                                H1, depth, max_H, act0, true,
                                need_dq, need_dw, need_db, lane
                            );
                        }}
                    }}
                }}
            }}
            SYNC();
        }}
        SYNC();
    }}

    if (DEPTH_IS_2 && need_db) {{
        float db_tot = simd_sum(db2_acc);
        if (lane == 0u) dB_slot[0] += db_tot;
    }}
}}

// ---- FLASH ATTENTION BACKWARD: dK_proj + dV ----
kernel void mlp_flash_bwd_dkv(
    device const T*     Q_proj     [[buffer(0)]],
    device const T*     K_proj     [[buffer(1)]],
    device const T*     V          [[buffer(2)]],
    device const T*     dO         [[buffer(3)]],
    device const float* L          [[buffer(4)]],
    device const float* Delta      [[buffer(5)]],
    device const float* W_flat     [[buffer(6)]],
    device const float* B_flat     [[buffer(7)]],
    device const int*   layer_meta [[buffer(8)]],
    device const uchar* key_mask   [[buffer(9)]],
    device const float* attn_bias  [[buffer(10)]],
    device float*       dK_proj    [[buffer(11)]],
    device T*           dV         [[buffer(12)]],
    device float*       scratch    [[buffer(13)]],
    constant ulong4&    dims       [[buffer(14)]], // N_q, N_k, H_q, H_kv
    constant ulong4&    dims2      [[buffer(15)]], // H_k, H1, depth, max_H
    constant ulong4&    dims3      [[buffer(16)]], // total_w, total_b, num_slots, act0
    constant ulong4&    mask_cfg   [[buffer(17)]], // window_size, mask_sb, mask_sh, mask_sq
    constant ulong4&    bias_cfg   [[buffer(18)]], // bias_sb, bias_sh, bias_sq, flags (bit0=dk, bit1=dv)
    constant float4&    f_cfg      [[buffer(19)]], // eff_scale, softclamp, inv_softclamp, 0
    device const float* rel_w      [[buffer(20)]],
    device const float* rel_bank   [[buffer(21)]],
    constant ulong4&    rel_cfg    [[buffer(22)]], // rel_max_dist, prefix_kv, 0, 0
    device const uchar* cog_mask   [[buffer(23)]],
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint H_k = (uint)dims2.x, H1 = (uint)dims2.y, depth = (uint)dims2.z, max_H = (uint)dims2.w;
    const uint total_w = (uint)dims3.x, total_b = (uint)dims3.y, num_slots = (uint)dims3.z, act0 = (uint)dims3.w; (void)act0;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint bias_sb = (uint)bias_cfg.x, bias_sh = (uint)bias_cfg.y, bias_sq = (uint)bias_cfg.z;
    const uint rel_max_dist = (uint)rel_cfg.x, prefix_kv = (uint)rel_cfg.y;
    const uint flags = (uint)bias_cfg.w;
    const bool need_dk = (flags & 1u) != 0u;
    const bool need_dv = (flags & 2u) != 0u;
    const float eff_scale = f_cfg.x, softclamp = f_cfg.y, inv_softclamp = f_cfg.z;

    const uint slot = tg.x, head_kv = tg.y, batch_idx = tg.z;
    const uint group_size = H_q / H_kv;
    const ulong v_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const T* V_ptr = V + v_off * D_V;
    device T* dV_ptr = dV + v_off * D_V;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_do[BI * D_V_STRIDE];
    threadgroup float smem_q[DEPTH_IS_2 ? (BI * 16) : 1];
    threadgroup float smem_w[DEPTH_IS_2 ? 16 : 1];
    threadgroup float smem_lse[BI];
    threadgroup float smem_delta[BI];
    threadgroup union {{ T probs[8 * SS]; float scores[8 * BI]; }} sg_scratch[NSG];
    threadgroup DeepSGStage deep_stg[DEPTH_IS_2 ? 1 : NSG];

    const uint2 coord = sg_lane_coord(lane);
    const uint num_k_tiles = (N_k + BO - 1u) / BO;
    const int causal_offset = (int)N_k - (int)N_q;

    const uint num_hidden = depth - 1u;
    const ulong plane = 8ul * max_H;
    const ulong planes_per_sg = 2ul * num_hidden + 3ul;
    const ulong sg_global = ((ulong)(batch_idx * H_kv + head_kv) * num_slots + slot) * NSG + sg;
    device float* sg_base = DEPTH_IS_2 ? nullptr : (scratch + sg_global * planes_per_sg * plane);
    device float* z_base  = sg_base;
    device float* a_base  = sg_base + (ulong)num_hidden * plane;
    device float* da0_buf = sg_base + (ulong)(2u * num_hidden) * plane;
    device float* da1_buf = da0_buf + plane;
    device float* dz_buf  = da1_buf + plane;

    for (uint k_tile = slot; k_tile < num_k_tiles; k_tile += num_slots) {{
        const uint k_start = k_tile * BO;
        const uint k_row = k_start + sg * 8u + coord.x;
        const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);

        simdgroup_matrix<T, 8, 8> v_frag[DK_V];
        load_sg_v_frags(V_ptr, smem_do, v_frag, k_start, N_k, sg, tid);

        simdgroup_matrix<float, 8, 8> dv_frag[DK_V];
        zero_acc_v(dv_frag);

        const int2 qb = q_loop_bounds(k_start, N_q, N_k, causal_offset, window_size);
        threadgroup T* p_row = sg_scratch[sg].probs + coord.x * SS + coord.y;

        for (uint g = 0; g < group_size; ++g) {{
            const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
            const bool head_cog = is_head_cog(head_q, cog_mask);
            const uint head_k = (H_k == H_q) ? head_q : head_kv;
            const uint head_mlp = PER_HEAD ? head_q : 0u;
            const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
            const ulong k_off = (ulong)(batch_idx * H_k + head_k) * N_k;

            device const T* Q_ptr = Q_proj + q_off * H1;
            device const T* K_ptr = K_proj + k_off * H1;
            device const T* dO_ptr = dO + q_off * D_V;
            device const float* L_ptr = L + q_off;
            device const float* D_ptr = Delta + q_off;
            device const float* W_head = W_flat + (ulong)head_mlp * total_w;
            device const float* B_head = B_flat + (ulong)head_mlp * total_b;
            device float* dK_head = dK_proj + k_off * H1;
            const float b2_val = DEPTH_IS_2 ? B_head[0] : 0.0f;

            for (int q_start = qb.x; q_start < qb.y; q_start += BI) {{
                load_v_tile(dO_ptr, smem_do, (uint)q_start, N_q, tid);
                if (tid < BI) {{
                    uint gq = (uint)q_start + tid;
                    smem_lse[tid]   = (gq < N_q) ? L_ptr[gq] : INFINITY;
                    smem_delta[tid] = (gq < N_q) ? D_ptr[gq] : 0.0f;
                }}
                SYNC();

                simdgroup_matrix<float, 8, 8> dpt_frag[BT];
                mma_nt_v(v_frag, smem_do, dpt_frag);

                float raw_vals[BT * 2];
                if (DEPTH_IS_2) {{
                    #pragma unroll
                    for (uint i = 0; i < BT * 2u; ++i) raw_vals[i] = b2_val;

                    for (uint c_base = 0; c_base < H1; c_base += 16u) {{
                        for (uint idx = tid; idx < BI * 16u; idx += TG) {{
                            uint qr = idx >> 4u, qc = idx & 15u;
                            uint gq = (uint)q_start + qr, gc = c_base + qc;
                            smem_q[idx] = (gq < N_q && gc < H1) ? float(Q_ptr[(ulong)gq * H1 + gc]) : 0.0f;
                        }}
                        if (tid < 16u) {{
                            uint gc = c_base + tid;
                            smem_w[tid] = (gc < H1) ? W_head[gc] : 0.0f;
                        }}
                        SYNC();

                        if (k_row < N_k) {{
                            const uint c_lim = min(16u, H1 - c_base);
                            device const T* k_row_ptr = K_ptr + (ulong)k_row * H1 + c_base;
                            for (uint c = 0; c < c_lim; ++c) {{
                                float kv = float(k_row_ptr[c]);
                                float wv = smem_w[c];
                                #pragma unroll
                                for (uint t = 0; t < BT; ++t) {{
                                    #pragma unroll
                                    for (uint e = 0; e < 2u; ++e) {{
                                        uint ql = t * 8u + coord.y + e;
                                        float z = smem_q[ql * 16u + c] - kv;
                                        raw_vals[t * 2u + e] = fma(wv, {act_fwd_call}, raw_vals[t * 2u + e]);
                                    }}
                                }}
                            }}
                        }}
                        SYNC();
                    }}
                }} else {{
                    for (uint rl = 0; rl < 8u; ++rl) {{
                        uint gk = k_start + sg * 8u + rl;
                        for (uint t = 0; t < BT; ++t) {{
                            sg_mlp_deep_score8(
                                Q_ptr, K_ptr, W_head, B_head, layer_meta,
                                z_base, a_base, deep_stg[sg],
                                sg_scratch[sg].scores + rl * BI + t * 8u,
                                gk, (uint)q_start + t * 8u, N_q, N_k,
                                H1, depth, max_H, act0, false, lane
                            );
                        }}
                    }}
                    #pragma unroll
                    for (uint t = 0; t < BT; ++t) {{
                        #pragma unroll
                        for (uint e = 0; e < 2u; ++e) {{
                            raw_vals[t * 2u + e] = sg_scratch[sg].scores[coord.x * BI + t * 8u + coord.y + e];
                        }}
                    }}
                    SG_SYNC();
                }}

                float draw_vals[BT * 2];
                #pragma unroll
                for (uint t = 0; t < BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint ql = t * 8u + coord.y + e;
                        int gq = q_start + (int)ql;
                        float lse_v = smem_lse[ql];
                        if (!kq_full_valid(k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq) || lse_v == INFINITY) {{
                            p_row[t * 8u + e] = T(0.0f);
                            draw_vals[t * 2u + e] = 0.0f;
                            continue;
                        }}
                        float bv = (HAS_BIAS ? attn_bias[(ulong)batch_idx * bias_sb + (ulong)head_q * bias_sh + (ulong)gq * bias_sq + k_row] : 0.0f)
                                 + eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv);
                        float sec2 = 1.0f;
                        float p = prob_and_sec2(raw_vals[t * 2u + e], lse_v, eff_scale, softclamp, inv_softclamp, bv, sec2, head_cog);
                        p_row[t * 8u + e] = T(p);
                        draw_vals[t * 2u + e] = cog_ds(p * sec2, dpt_frag[t].thread_elements()[e], smem_delta[ql], head_cog) * eff_scale;
                    }}
                }}

                if (need_dv) {{
                    mma_nn_v_acc(sg_scratch[sg].probs, smem_do, dv_frag);
                }}

                if (need_dk) {{
                    if (DEPTH_IS_2) {{
                        for (uint c_base = 0; c_base < H1; c_base += 16u) {{
                            for (uint idx = tid; idx < BI * 16u; idx += TG) {{
                                uint qr = idx >> 4u, qc = idx & 15u;
                                uint gq = (uint)q_start + qr, gc = c_base + qc;
                                smem_q[idx] = (gq < N_q && gc < H1) ? float(Q_ptr[(ulong)gq * H1 + gc]) : 0.0f;
                            }}
                            if (tid < 16u) {{
                                uint gc = c_base + tid;
                                smem_w[tid] = (gc < H1) ? W_head[gc] : 0.0f;
                            }}
                            SYNC();

                            const uint c_lim = min(16u, H1 - c_base);
                            for (uint c = 0; c < c_lim; ++c) {{
                                float kv = (k_row < N_k) ? float(K_ptr[(ulong)k_row * H1 + c_base + c]) : 0.0f;
                                float wv = smem_w[c];
                                float dk_c = 0.0f;
                                #pragma unroll
                                for (uint t = 0; t < BT; ++t) {{
                                    #pragma unroll
                                    for (uint e = 0; e < 2u; ++e) {{
                                        float dr = draw_vals[t * 2u + e];
                                        if (dr == 0.0f) continue;
                                        uint ql = t * 8u + coord.y + e;
                                        float z = smem_q[ql * 16u + c] - kv;
                                        float a, da;
                                        {act_fb_call};
                                        dk_c = fma(-dr * wv, da, dk_c);
                                    }}
                                }}
                                dk_c = sg_row_sum(dk_c);
                                if (coord.y == 0u && k_row < N_k)
                                    dK_head[(ulong)k_row * H1 + c_base + c] += dk_c;
                            }}
                            SYNC();
                        }}
                    }} else {{
                        #pragma unroll
                        for (uint t = 0; t < BT; ++t) {{
                            #pragma unroll
                            for (uint e = 0; e < 2u; ++e) {{
                                sg_scratch[sg].scores[coord.x * BI + t * 8u + coord.y + e] = draw_vals[t * 2u + e];
                            }}
                        }}
                        SG_SYNC();
                        for (uint rl = 0; rl < 8u; ++rl) {{
                            uint gk = k_start + sg * 8u + rl;
                            for (uint t = 0; t < BT; ++t) {{
                                sg_mlp_deep_bwd8(
                                    Q_ptr, K_ptr, W_head, B_head, layer_meta,
                                    z_base, a_base, da0_buf, da1_buf, dz_buf,
                                    dK_head, nullptr, nullptr, deep_stg[sg],
                                    sg_scratch[sg].scores + rl * BI + t * 8u,
                                    gk, (uint)q_start + t * 8u, N_q, N_k,
                                    H1, depth, max_H, act0, false,
                                    true, false, false, lane
                                );
                            }}
                        }}
                    }}
                }}
                SYNC();
            }}
        }}

        if (need_dv) {{
            store_sg_v(dv_frag, dV_ptr, k_start + sg * 8u, N_k, coord, 1.0f);
        }}
        SYNC();
    }}
}}
"""

@lru_cache(maxsize = 128)
def compile_mps_mlp_flash_kernels(spec: MPSMLPFlashSpec) -> MPSMLPFlashKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    nsg, bi = select_mps_mlp_flash_tiles(dim_v_pad, elem_bytes, spec.depth_is_2)
    lib = torch.mps.compile_shader(build_mps_mlp_flash_source(spec, nsg, bi))
    return MPSMLPFlashKernels(lib = lib, nsg = nsg, threads = nsg * 32, block_outer = nsg * 8, block_inner = bi)

def _make_mps_mlp_flash_spec(
    dtype: torch.dtype, dim_v: int, spec: FusableMLPSpec,
    causal: bool, window_size: int, mask_u8: Tensor | None, is_full_mask: bool,
    has_bias: bool, softclamp_value: float, has_sink: bool, sink_per_query: bool,
    gqa_mod_layout: bool, pos: PreparedPosEmb, cog: PreparedCogSigned
) -> MPSMLPFlashSpec:
    return MPSMLPFlashSpec(
        dtype = dtype, dim_v = dim_v,
        depth_is_2 = (spec.depth == 2),
        act0 = spec.act_ids[0] if spec.depth == 2 else None,
        causal = causal, has_window = window_size > 0,
        has_key_mask = exists(mask_u8) and not is_full_mask,
        has_full_mask = exists(mask_u8) and is_full_mask,
        has_bias = has_bias, has_softclamp = softclamp_value > 0.,
        has_sink = has_sink, sink_per_query = sink_per_query,
        gqa_mod_layout = gqa_mod_layout, per_head = spec.per_head,
        has_rel_proj = pos.has_rel_proj, rel_r = pos.rel_r, cog_mode = cog.cog_mode
    )

class MPSLearnedDistanceFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        q_proj: Tensor,
        k_proj: Tensor,
        v: Tensor,
        w_flat: Tensor,
        b_flat: Tensor,
        sink_logits: Tensor | None,
        attn_bias: Tensor | None,
        rel_w: Tensor | None,
        rel_bank: Tensor | None,
        mask_u8: Tensor | None,
        is_full_mask: bool,
        mask_strides: tuple[int, int, int],
        bias_strides: tuple[int, int, int],
        bias_is_broadcast: bool,
        bias_meta: tuple[torch.Size, torch.dtype] | None,
        pos: PreparedPosEmb,
        spec: FusableMLPSpec,
        rest_layout: tuple[tuple[int, int, int, int, int], ...],
        causal: bool,
        scale: float,
        softclamp_value: float,
        window_size: int,
        gqa_mod_layout: bool,
        cog: PreparedCogSigned
    ):
        with raw_kernel_context():
            q_raw = ensure_aligned(unwrap_primal(q_proj))
            k_raw = ensure_aligned(unwrap_primal(k_proj))
            v_raw = ensure_aligned(unwrap_primal(v))
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()
            mask_raw = unwrap_optional_primal(mask_u8)
            sink_raw = unwrap_optional_primal(sink_logits)
            bias_in = unwrap_optional_primal(attn_bias)

            batch, heads, q_len, h1 = shape(q_raw, 'b h n c')
            _, k_heads, k_len, _ = shape(k_raw, 'b hk nk c')
            _, kv_heads, _, dim_v = shape(v_raw, 'b hkv nk dv')

            bias_f32 = normalize_attn_bias(bias_in, batch, heads, q_len, k_len, q_raw.device)[0] if exists(bias_in) else None
            sink_f32, sink_per_query = normalize_sink(sink_raw, batch, heads, q_len, q_raw.device)
            eff_scale = (-float(scale)) if spec.negate else float(scale)
            inv_softclamp = (1.0 / softclamp_value) if softclamp_value > 0. else 0.0
            rel_w_f32 = ensure_aligned(unwrap_primal(rel_w).float()) if (pos.has_rel_proj and exists(rel_w)) else pos.tensors[4]
            rel_bank_f32 = ensure_aligned(unwrap_primal(rel_bank).float()) if (pos.has_rel_proj and exists(rel_bank)) else pos.tensors[5]

            flash_spec = _make_mps_mlp_flash_spec(
                q_raw.dtype, dim_v, spec, causal, window_size, mask_raw, is_full_mask,
                exists(bias_f32), softclamp_value, exists(sink_f32), sink_per_query,
                gqa_mod_layout, pos, cog
            )
            kernels = compile_mps_mlp_flash_kernels(flash_spec)

            out = torch.empty((batch, heads, q_len, dim_v), device = q_raw.device, dtype = q_raw.dtype)
            lse = torch.empty((batch, heads, q_len), device = q_raw.device, dtype = torch.float32)
            dummy_u8, dummy_f32 = dummy_buffers(q_raw.device)
            dummy_i32 = torch.empty(1, dtype = torch.int32, device = q_raw.device)

            num_q_tiles = ceil_div(q_len, kernels.block_outer)
            max_h = max(spec.hidden_dims)
            total_w = w_raw.shape[-1]
            total_b = b_raw.shape[-1]

            meta_tensor = None
            if spec.depth == 2:
                num_slots = num_q_tiles
                scratch = dummy_f32
            else:
                meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                max_slots_mem = max(1, (16 * 1024 * 1024) // max(1, batch * heads * kernels.nsg * 2 * 8 * max_h * 4))
                num_slots = max(1, min(num_q_tiles, max_slots_mem, 32))
                scratch = torch.empty((batch * heads * num_slots * kernels.nsg, 2, 8, max_h), device = q_raw.device, dtype = torch.float32)

            kernels.lib.mlp_flash_fwd(
                q_raw, k_raw, v_raw, w_raw, b_raw,
                default(meta_tensor, dummy_i32),
                default(mask_raw, dummy_u8),
                default(bias_f32, dummy_f32),
                default(sink_f32, dummy_f32),
                out, lse, scratch,
                (q_len, k_len, heads, kv_heads),
                (k_heads, h1, spec.depth, max_h),
                (total_w, total_b, num_slots, spec.act_ids[0]),
                (int(window_size), *mask_strides),
                (*bias_strides, 0),
                (eff_scale, float(softclamp_value), inv_softclamp, 0.0),
                default(rel_w_f32, dummy_f32),
                default(rel_bank_f32, dummy_f32),
                (pos.rel_max_dist, pos.prefix_kv, 0, 0),
                default(cog.mask_u8, dummy_u8),
                threads = (num_slots * kernels.threads, heads, batch),
                group_size = (kernels.threads, 1, 1)
            )

            return (
                out, lse.detach(), detach_optional(meta_tensor), detach_optional(sink_f32),
                detach_optional(bias_f32), detach_optional(rel_w_f32), detach_optional(rel_bank_f32)
            )

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            mask_u8, is_full_mask, mask_strides, bias_strides, bias_is_broadcast, bias_meta,
            pos, spec, rest_layout, causal, scale, softclamp_value, window_size, gqa_mod_layout, cog
        ) = inputs
        out, lse, meta_tensor, sink_f32, bias_f32, rel_w_f32, rel_bank_f32 = output
        ctx.mark_non_differentiable(*filter(exists, (lse, meta_tensor, sink_f32, bias_f32, rel_w_f32, rel_bank_f32)))

        dim_v = v.shape[-1]
        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        eff_scale = (-float(scale)) if spec.negate else float(scale)
        flash_spec = _make_mps_mlp_flash_spec(
            q_proj.dtype, dim_v, spec, causal, window_size, mask_u8, is_full_mask,
            exists(attn_bias), softclamp_value, exists(sink_logits), sink_per_query,
            gqa_mod_layout, pos, cog
        )
        saved = (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            meta_tensor, out, lse, mask_u8, bias_f32, sink_f32, rel_w_f32, rel_bank_f32, cog.mask_u8
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = (
            flash_spec, spec, rest_layout, eff_scale, float(softclamp_value), int(window_size),
            mask_strides, bias_strides, bias_is_broadcast, bias_meta,
            sink_logits.dtype if exists(sink_logits) else None, sink_per_query, pos, cog.mask_bool,
            is_full_mask, causal, gqa_mod_layout
        )

    @staticmethod
    def jvp(ctx, tq, tk, tv, tw, tb, tsink, tbias, trw, trb, *_):
        (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            _, out, _, mask_u8, _, _, _, _, _
        ) = ctx.saved_for_forward
        (
            flash_spec, spec, rest_layout, eff_scale, softclamp_value, window_size,
            _, _, _, _, _, _, pos, cog_mask_bool, is_full_mask, causal, gqa_mod_layout
        ) = ctx.meta

        def tiled_fn(q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i):
            return _mps_ld_flash_tiled(
                q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i,
                mask_u8, is_full_mask, causal, eff_scale, softclamp_value, window_size,
                gqa_mod_layout, pos, spec, rest_layout, flash_spec.cog_mode, cog_mask_bool
            )

        t_out = eval_jvp_via_vjp(
            tiled_fn,
            (q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank),
            (tq, tk, tv, tw, tb, tsink, tbias, trw, trb),
            out
        )
        return (t_out,) + (None,) * 6

    @staticmethod
    def backward(ctx, grad_out: Tensor, *_):
        (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            meta_tensor, out, lse, mask_u8, bias_f32, sink_f32, rel_w_f32, rel_bank_f32, cog_u8
        ) = ctx.saved_tensors
        (
            flash_spec, spec, rest_layout, eff_scale, softclamp_value, window_size,
            mask_strides, bias_strides, bias_is_broadcast, bias_meta, sink_dtype, sink_per_query,
            pos, cog_mask_bool, is_full_mask, causal, gqa_mod_layout
        ) = ctx.meta

        need_dq, need_dk, need_dv, need_dw, need_db, need_sink, need_dbias, need_drel_w, need_drel_bank = ctx.needs_input_grad[:9]
        need_drel_w = bool(pos.has_rel_proj and need_drel_w)
        need_drel_bank = bool(pos.has_rel_proj and need_drel_bank)

        if needs_higher_order(q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank, grad_out):
            def tiled_fn(q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i):
                return _mps_ld_flash_tiled(
                    q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i,
                    mask_u8, is_full_mask, causal, eff_scale, softclamp_value, window_size,
                    gqa_mod_layout, pos, spec, rest_layout, flash_spec.cog_mode, cog_mask_bool
                )

            grads = eval_vjp(
                tiled_fn,
                (q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank),
                grad_out.to(q_proj.dtype),
                (need_dq, need_dk, need_dv, need_dw, need_db, need_sink, need_dbias, need_drel_w, need_drel_bank)
            )
            return (*grads,) + (None,) * 15

        with raw_kernel_context():
            q_raw = ensure_aligned(unwrap_primal(q_proj))
            k_raw = ensure_aligned(unwrap_primal(k_proj))
            v_raw = ensure_aligned(unwrap_primal(v))
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()
            out_raw = ensure_aligned(unwrap_primal(out))
            grad_out_raw = ensure_aligned(unwrap_primal(grad_out).to(q_raw.dtype))

            batch, heads, q_len, h1 = shape(q_raw, 'b h n c')
            _, k_heads, k_len, _ = shape(k_raw, 'b hk nk c')
            _, kv_heads, _, dim_v = shape(v_raw, 'b hkv nk dv')

            kernels = compile_mps_mlp_flash_kernels(flash_spec)
            dummy_u8, dummy_f32 = dummy_buffers(q_raw.device)
            dummy_i32 = torch.empty(1, dtype = torch.int32, device = q_raw.device)
            inv_softclamp = (1.0 / softclamp_value) if softclamp_value > 0. else 0.0

            delta_vec = torch.empty((batch, heads, q_len), device = q_raw.device, dtype = torch.float32)
            kernels.lib.mlp_flash_bwd_delta(
                out_raw, grad_out_raw, delta_vec, (q_len, heads, 0, 0),
                threads = (q_len * 32, heads, batch),
                group_size = (32, 1, 1)
            )

            max_h = max(spec.hidden_dims)
            total_w = w_raw.shape[-1]
            total_b = b_raw.shape[-1]
            planes_per_sg = 2 * (spec.depth - 1) + 3

            dq = dk = dv = dw = db = grad_sink = grad_bias = grad_rel_w = grad_rel_bank = None

            if need_dq or need_dw or need_db or need_dbias or need_drel_w or need_drel_bank:
                num_q_tiles = ceil_div(q_len, kernels.block_outer)
                per_sg_bytes = (
                    (0 if spec.depth == 2 else planes_per_sg * 8 * max_h)
                    + (total_w if need_dw else 0)
                    + (total_b if need_db else 0)
                ) * 4
                if per_sg_bytes > 0:
                    max_slots_mem = max(1, (32 * 1024 * 1024) // max(1, batch * heads * kernels.nsg * per_sg_bytes))
                    num_slots = max(1, min(num_q_tiles, max_slots_mem, 16 if spec.depth > 2 else 32))
                else:
                    num_slots = num_q_tiles

                num_sg_slots = num_slots * kernels.nsg
                dq_f32 = torch.zeros((batch, heads, q_len, h1), device = q_raw.device, dtype = torch.float32) if need_dq else dummy_f32
                dw_part = torch.zeros((batch, heads, num_sg_slots, total_w), device = q_raw.device, dtype = torch.float32) if need_dw else dummy_f32
                db_part = torch.zeros((batch, heads, num_sg_slots, total_b), device = q_raw.device, dtype = torch.float32) if need_db else dummy_f32
                dbias_f32 = torch.zeros_like(bias_f32) if (exists(bias_f32) and need_dbias) else dummy_f32
                d_rel_w_f32 = torch.zeros((batch, heads, q_len, pos.rel_r), device = q_raw.device, dtype = torch.float32) if need_drel_w else dummy_f32
                d_rel_bank_f32 = torch.zeros((pos.rel_r, pos.rel_max_dist), device = q_raw.device, dtype = torch.float32) if need_drel_bank else dummy_f32
                scratch = (
                    dummy_f32 if spec.depth == 2 else
                    torch.empty((batch * heads * num_sg_slots, planes_per_sg, 8, max_h), device = q_raw.device, dtype = torch.float32)
                )

                flags = (
                    int(need_dq)
                    | (int(need_dw) << 1)
                    | (int(need_db) << 2)
                    | (int(need_dbias) << 3)
                    | (int(bias_is_broadcast) << 4)
                    | (int(need_drel_w) << 5)
                    | (int(need_drel_bank) << 6)
                )
                kernels.lib.mlp_flash_bwd_dq(
                    q_raw, k_raw, v_raw, grad_out_raw, lse, delta_vec, w_raw, b_raw,
                    default(meta_tensor, dummy_i32),
                    default(mask_u8, dummy_u8),
                    default(bias_f32, dummy_f32),
                    dq_f32, dw_part, db_part, dbias_f32, scratch,
                    (q_len, k_len, heads, kv_heads),
                    (k_heads, h1, spec.depth, max_h),
                    (total_w, total_b, num_slots, spec.act_ids[0]),
                    (window_size, *mask_strides),
                    (*bias_strides, flags),
                    (eff_scale, softclamp_value, inv_softclamp, 0.0),
                    default(rel_w_f32, dummy_f32),
                    default(rel_bank_f32, dummy_f32),
                    d_rel_w_f32, d_rel_bank_f32,
                    (pos.rel_max_dist, pos.prefix_kv, 0, 0),
                    default(cog_u8, dummy_u8),
                    threads = (num_slots * kernels.threads, heads, batch),
                    group_size = (kernels.threads, 1, 1)
                )

                if need_dq:
                    dq = dq_f32.to(q_raw.dtype)
                if need_dw:
                    dw = dw_part.sum(dim = (0, 2)) if spec.per_head else dw_part.sum(dim = (0, 1, 2)).unsqueeze(0)
                if need_db:
                    db = db_part.sum(dim = (0, 2)) if spec.per_head else db_part.sum(dim = (0, 1, 2)).unsqueeze(0)
                if exists(bias_f32) and need_dbias:
                    grad_bias = restore_grad(dbias_f32, bias_meta)
                if need_drel_w:
                    grad_rel_w = restore_grad(d_rel_w_f32, pos.rel_w_meta)
                if need_drel_bank:
                    grad_rel_bank = restore_grad(d_rel_bank_f32, pos.rel_bank_meta)

            if need_dk or need_dv:
                num_k_tiles = ceil_div(k_len, kernels.block_outer)
                if spec.depth == 2:
                    num_slots_k = num_k_tiles
                    scratch_k = dummy_f32
                else:
                    max_slots_k = max(1, (32 * 1024 * 1024) // max(1, batch * kv_heads * kernels.nsg * planes_per_sg * 8 * max_h * 4))
                    num_slots_k = max(1, min(num_k_tiles, max_slots_k, 16))
                    scratch_k = torch.empty((batch * kv_heads * num_slots_k * kernels.nsg, planes_per_sg, 8, max_h), device = q_raw.device, dtype = torch.float32)

                dk_f32 = torch.zeros((batch, k_heads, k_len, h1), device = k_raw.device, dtype = torch.float32) if need_dk else dummy_f32
                dv_out = torch.empty_like(v_raw) if need_dv else v_raw.new_empty(1)

                k_flags = int(need_dk) | (int(need_dv) << 1)
                kernels.lib.mlp_flash_bwd_dkv(
                    q_raw, k_raw, v_raw, grad_out_raw, lse, delta_vec, w_raw, b_raw,
                    default(meta_tensor, dummy_i32),
                    default(mask_u8, dummy_u8),
                    default(bias_f32, dummy_f32),
                    dk_f32, dv_out, scratch_k,
                    (q_len, k_len, heads, kv_heads),
                    (k_heads, h1, spec.depth, max_h),
                    (total_w, total_b, num_slots_k, spec.act_ids[0]),
                    (window_size, *mask_strides),
                    (*bias_strides, k_flags),
                    (eff_scale, softclamp_value, inv_softclamp, 0.0),
                    default(rel_w_f32, dummy_f32),
                    default(rel_bank_f32, dummy_f32),
                    (pos.rel_max_dist, pos.prefix_kv, 0, 0),
                    default(cog_u8, dummy_u8),
                    threads = (num_slots_k * kernels.threads, kv_heads, batch),
                    group_size = (kernels.threads, 1, 1)
                )
                if need_dk:
                    dk = dk_f32.to(k_raw.dtype)
                if need_dv:
                    dv = dv_out

            if exists(sink_f32) and need_sink:
                grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, sink_per_query, sink_dtype, flash_spec.cog_mode, cog_mask_bool)

            return (dq, dk, dv, dw, db, grad_sink, grad_bias, grad_rel_w, grad_rel_bank) + (None,) * 15

def mps_learned_distance_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mlp: FusableMLPSpec | object,
    *,
    causal: bool = False,
    scale: float | None = None,
    key_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    window_size: int | None = None,
    cog_signed: CogSignedSpec = False,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    pos_emb_prefix_kv: int = 0,
    gqa_mod_layout: bool = False,
) -> Tensor:
    assert_mps_learned_distance_available()
    assert all(t.device.type == 'mps' and t.dtype == q.dtype for t in (q, k, v))
    assert q.dtype in DTYPE_TO_MSL

    from x_transformers.attend.learned_distance_mlp import extract_fusable_mlp
    spec = extract_fusable_mlp(mlp)
    assert exists(spec), 'mlp must be a fusable LearnedDistanceMLP or nn.Sequential of Linear + supported activations'

    k, v, batch, heads, kv_heads, q_len, k_len, dim_qk, dim_v = validate_flash_qkv(q, k, v, max_dim = 256)
    attn_scale = float(default(scale, 1.0))
    softclamp = float(default(softclamp_value, 0.0))
    window = int(default(window_size, 0))
    assert softclamp >= 0. and window >= 0

    rel_w, rel_bank = rel_proj_pos_bias if exists(rel_proj_pos_bias) else (None, None)

    q_proj, k_proj = project_qk_layer1(q, k, spec, gqa_mod_layout = gqa_mod_layout)
    w_flat, b_flat, rest_layout = pack_mlp_rest(spec, q.device)

    mask_u8, is_full_mask, mask_strides, _ = normalize_flash_mask(
        key_mask, attn_mask, batch, heads, q_len, k_len, q.device, causal = causal, window_size = window
    )
    with raw_kernel_context():
        _, bias_strides, bias_is_broadcast, bias_meta = normalize_attn_bias(
            unwrap_optional_primal(attn_bias), batch, heads, q_len, k_len, q.device
        )

    if q_len == 0 or k_len == 0:
        return zero_output_with_grad((batch, heads, q_len, dim_v), q.dtype, q.device, q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank)

    pos = prepare_pos_emb(
        None, None, None, rel_proj_pos_bias,
        batch, heads, q_len, k_len, dim_qk, round_up_multiple(dim_qk, 8), pos_emb_prefix_kv, q.device,
        finalize = ensure_aligned
    )
    cog = prepare_cog_signed(cog_signed, heads, q.device, finalize = ensure_aligned)

    return MPSLearnedDistanceFlashAttention.apply(
        q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
        mask_u8, is_full_mask, mask_strides, bias_strides, bias_is_broadcast, bias_meta, pos,
        spec, rest_layout, causal, attn_scale, softclamp, window, gqa_mod_layout, cog
    )[0]
