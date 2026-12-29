from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor
import torch.nn.functional as F
import einx
from einops import rearrange, reduce, repeat, einsum
from torch_einops_utils.shape import shape, size, exists, default, divisible_by

from x_transformers.attend.flash_utils import (
    ANTIPODAL_EPS,
    COG_MODE_NONE,
    COG_MODE_PER_HEAD,
    LOG2E,
    PreparedPosEmb,
    PreparedScoreMode,
    SCORE_MODE_ANTIPODAL_EUCLIDEAN,
    SCORE_MODE_DOT,
    SCORE_MODE_EUCLIDEAN,
    SCORE_MODE_MINKOWSKI,
    SCORE_MODE_MINKOWSKI_GEOD,
    ceil_div,
    compute_sink_hvp,
    compute_sink_mu,
    dummy_buffers,
    expand_kv_heads_gqa,
    pos_emb_buffers,
    prepare_tiled_qk_pos,
    raw_kernel_context,
    restore_grad,
    round_up_multiple,
    split_cog_sign_mag,
    unwrap_optional_primal,
    unwrap_primal,
)

# MPS-only JVP and second-order (double-backward / HVP) Metal kernels for Flash Attention and LUCID.
# Kept completely separate from Triton kernels.

@dataclass(frozen = True)
class FlashADKernels:
    lib: object
    nsg: int
    threads: int
    block_outer: int
    block_inner: int

@dataclass(frozen = True)
class LucidADKernels:
    lib: object
    block_t: int
    solve_threads: int
    bwd_dk_block: int
    bwd_dk_threads: int

def can_use_mps_flash_ad_kernel(spec) -> bool:
    return (
        spec.score_mode in (SCORE_MODE_DOT, SCORE_MODE_EUCLIDEAN)
        and not spec.has_pope
        and not spec.has_dual_rotary
        and not spec.has_dual_pope
        and not spec.has_pos_cutoff
    )

def select_flash_ad_tile(dim_qk_pad: int, dim_v_pad: int) -> tuple[int, int]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    if dim_max <= 128:
        return 4, 16
    return 2, 8

def build_flash_ad_metal_source(spec, dim_qk_pad: int, dim_v_pad: int, nsg: int, bi: int) -> str:
    from x_transformers.attend.mps_flash import build_flash_common_msl, msl_bool

    extra_defs = '\n'.join((
        f'constant constexpr uint AD_NSG = {nsg}, AD_TG = {nsg * 32}, AD_BO = {nsg * 8}, AD_BI = {bi}, AD_BT = {bi // 8}, AD_SS = {bi + 4};',
    ))

    return f"""{build_flash_common_msl(spec, dim_qk_pad, dim_v_pad, extra_defs)}

inline float eval_t_rel_proj(
    device const float* rel_w, device const float* rel_bank,
    device const float* t_rel_w, device const float* t_rel_bank,
    ulong q_row_idx, int gq, int gk,
    int causal_offset, uint rel_max_dist, uint prefix_kv,
    bool has_tw, bool has_tbank
) {{
    if (!HAS_REL_PROJ || !(has_tw || has_tbank)) return 0.0f;
    if (gk < (int)prefix_kv) return 0.0f;
    int dist = gq + causal_offset - gk;
    if (dist < 0 || dist >= (int)rel_max_dist) return 0.0f;
    float acc = 0.0f;
    if (has_tw) {{
        device const float* tw_row = t_rel_w + q_row_idx * REL_R;
        for (uint r = 0; r < REL_R; ++r)
            acc = fma(tw_row[r], rel_bank[(ulong)r * rel_max_dist + (uint)dist], acc);
    }}
    if (has_tbank) {{
        device const float* w_row = rel_w + q_row_idx * REL_R;
        for (uint r = 0; r < REL_R; ++r)
            acc = fma(w_row[r], t_rel_bank[(ulong)r * rel_max_dist + (uint)dist], acc);
    }}
    return acc;
}}

template <uint BT, uint BI>
inline void accum_rel_proj_hvp(
    thread const float du_vals[BT * 2],
    thread const float gu_vals[BT * 2],
    device const float* rel_w, device const float* rel_bank,
    device const float* t_rel_w, device const float* t_rel_bank,
    device float* g_rel_w, device float* g_rel_bank,
    ulong q_off, uint q_start, uint sg, uint q_row, int k_start,
    uint N_q, uint N_k, int causal_offset, uint rel_max_dist, uint prefix_kv,
    uint2 coord, bool do_rel_w, bool do_rel_bank, bool has_tw, bool has_tbank
) {{
    if (!HAS_REL_PROJ || !(do_rel_w || do_rel_bank)) return;

    const int sg_q0 = (int)(q_start + sg * 8u);
    const int d_min = sg_q0 + causal_offset - (k_start + (int)BI - 1);
    const int d_max = sg_q0 + 7 + causal_offset - max(k_start, (int)prefix_kv);
    if (k_start + (int)BI <= (int)prefix_kv || d_max < 0 || d_min >= (int)rel_max_dist) return;

    for (uint r = 0; r < REL_R; ++r) {{
        float gw_acc = 0.0f;
        const float w_qr = (do_rel_bank && q_row < N_q) ? rel_w[(q_off + q_row) * REL_R + r] : 0.0f;
        const float tw_qr = (do_rel_bank && has_tw && q_row < N_q) ? t_rel_w[(q_off + q_row) * REL_R + r] : 0.0f;

        #pragma unroll
        for (uint t = 0; t < BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                int gk = k_start + (int)(t * 8u + coord.y + e);
                int dist = (int)q_row + causal_offset - gk;
                if (q_row >= N_q || gk < (int)prefix_kv || gk >= (int)N_k || dist < 0 || dist >= (int)rel_max_dist) continue;

                float du = du_vals[t * 2u + e];
                float gu = gu_vals[t * 2u + e];
                ulong bank_idx = (ulong)r * rel_max_dist + (uint)dist;
                if (do_rel_w) {{
                    gw_acc = fma(gu, rel_bank[bank_idx], gw_acc);
                    if (has_tbank) gw_acc = fma(du, t_rel_bank[bank_idx], gw_acc);
                }}
                if (do_rel_bank) {{
                    float contrib = fma(gu, w_qr, has_tw ? (du * tw_qr) : 0.0f);
                    if (contrib != 0.0f) atomic_add_f32(g_rel_bank + bank_idx, contrib);
                }}
            }}
        }}

        if (!do_rel_w) continue;
        gw_acc = sg_row_sum(gw_acc);
        if (coord.y == 0u && q_row < N_q)
            g_rel_w[(q_off + q_row) * REL_R + r] += gw_acc;
    }}
}}

inline void store_sg_tile_qk_bwd2(
    thread const simdgroup_matrix<float, 8, 8> acc[DK_QK],
    device const T* src, device const T* t_src, device T* dst,
    device const float* cos_ptr, device const float* sin_ptr,
    uint row_base, uint max_rows, uint2 coord,
    float post_scale, float coef_gu, float coef_du, bool has_tsrc
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device const T* row_src = src + (ulong)global_row * D_QK;
    device const T* row_tsrc = t_src + (ulong)global_row * D_QK;
    device T* row_dst = dst + (ulong)global_row * D_QK;

    if (HAS_ROTARY) {{
        constexpr uint HALF_PAD = D_QK_PAD / 2u;
        device const float* c_row = cos_ptr + (ulong)global_row * HALF_PAD;
        device const float* s_row = sin_ptr + (ulong)global_row * HALF_PAD;

        #pragma unroll
        for (uint dk = 0; dk < DK_QK; ++dk) {{
            uint col = dk * 8u + coord.y;
            uint m = col >> 1;
            float g0 = acc[dk].thread_elements()[0];
            float g1 = acc[dk].thread_elements()[1];
            float cv = c_row[m];
            float sv = s_row[m];
            float r0 = g0 * cv + g1 * sv;
            float r1 = g1 * cv - g0 * sv;

            if (SCORE_MODE == 1u) {{
                float ssq = fma(cv, cv, sv * sv);
                float c_g = coef_gu * ssq;
                float c_d = coef_du * ssq;
                if (col < D_QK) {{
                    r0 = fma(-c_g, float(row_src[col]), r0);
                    if (has_tsrc) r0 = fma(-c_d, float(row_tsrc[col]), r0);
                }}
                if (col + 1u < D_QK) {{
                    r1 = fma(-c_g, float(row_src[col + 1u]), r1);
                    if (has_tsrc) r1 = fma(-c_d, float(row_tsrc[col + 1u]), r1);
                }}
            }}

            if (col < D_QK)      row_dst[col]      = T(r0 * post_scale);
            if (col + 1u < D_QK) row_dst[col + 1u] = T(r1 * post_scale);
        }}
        return;
    }}

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        uint col = dk * 8u + coord.y;
        float a0 = acc[dk].thread_elements()[0];
        float a1 = acc[dk].thread_elements()[1];
        if (SCORE_MODE == 1u) {{
            if (col < D_QK) {{
                a0 = fma(-coef_gu, float(row_src[col]), a0);
                if (has_tsrc) a0 = fma(-coef_du, float(row_tsrc[col]), a0);
            }}
            if (col + 1u < D_QK) {{
                a1 = fma(-coef_gu, float(row_src[col + 1u]), a1);
                if (has_tsrc) a1 = fma(-coef_du, float(row_tsrc[col + 1u]), a1);
            }}
        }}
        if (col < D_QK)      row_dst[col]      = T(a0 * post_scale);
        if (col + 1u < D_QK) row_dst[col + 1u] = T(a1 * post_scale);
    }}
}}

inline void eval_score_and_tangent(
    float dot, float t_dot,
    float a_sq, float b_sq, float a_ta, float b_tb,
    float bias, float t_bias,
    float lse_i, float scale, float softclamp, float inv_softclamp,
    bool head_cog,
    thread float& p_mag, thread float& p_signed, thread float& sgn,
    thread float& t_u, thread float& t_s_eff,
    thread float& sec2, thread float& d2
) {{
    float raw   = (SCORE_MODE == 1u) ? fma(2.0f, dot, -(a_sq + b_sq)) : dot;
    float t_raw = (SCORE_MODE == 1u) ? (2.0f * (t_dot - a_ta - b_tb)) : t_dot;

    float u = fma(raw, scale, HAS_REL_PROJ ? bias : 0.0f);
    t_u     = fma(t_raw, scale, HAS_REL_PROJ ? t_bias : 0.0f);

    float s, t_s;
    if (HAS_SOFTCLAMP) {{
        float th = tanh(u * inv_softclamp);
        sec2 = 1.0f - th * th;
        d2 = (-2.0f * inv_softclamp) * th * sec2;
        s = softclamp * th;
        t_s = sec2 * t_u;
    }} else {{
        sec2 = 1.0f;
        d2 = 0.0f;
        s = u;
        t_s = t_u;
    }}

    if (head_cog) {{
        sgn = cog_sign_f(s);
        p_mag = fast::exp2(fma(fabs(s), LOG2E_F, -lse_i));
        p_signed = sgn * p_mag;
        t_s_eff = sgn * t_s;
    }} else {{
        sgn = 1.0f;
        p_mag = fast::exp2(fma(s, LOG2E_F, -lse_i));
        p_signed = p_mag;
        t_s_eff = t_s;
    }}
}}

// fused single-pass O(N)-memory JVP kernel (computes tO and mu from saved O and LSE)

kernel void flash_jvp(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* O [[buffer(3)]], device const float* L [[buffer(4)]],
    device const T* tQ [[buffer(5)]], device const T* tK [[buffer(6)]], device const T* tV [[buffer(7)]],
    device T* tO [[buffer(8)]], device float* Mu_out [[buffer(9)]],
    device const uchar* key_mask [[buffer(10)]], device const float* sink_mu [[buffer(11)]],
    device const float* pos_q0 [[buffer(12)]], device const float* pos_q1 [[buffer(13)]],
    device const float* pos_k0 [[buffer(14)]], device const float* pos_k1 [[buffer(15)]],
    device const float* rel_w [[buffer(16)]], device const float* rel_bank [[buffer(17)]],
    device const float* t_rel_w [[buffer(18)]], device const float* t_rel_bank [[buffer(19)]],
    device const float2* Q_stats [[buffer(20)]], device const float2* K_stats [[buffer(21)]],
    device const uchar* cog_mask [[buffer(22)]],
    constant ulong4& dims [[buffer(23)]], constant ulong4& mask_cfg [[buffer(24)]],
    constant ulong4& aux_cfg [[buffer(25)]], constant float4& f_cfg [[buffer(26)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, t_flags = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    const bool has_tq    = (t_flags & 1u) != 0u;
    const bool has_tk    = (t_flags & 2u) != 0u;
    const bool has_tv    = (t_flags & 4u) != 0u;
    const bool has_tsink = (t_flags & 8u) != 0u;
    const bool has_tw    = HAS_REL_PROJ && ((t_flags & 16u) != 0u);
    const bool has_tbank = HAS_REL_PROJ && ((t_flags & 32u) != 0u);

    const uint q_start = lpt_q_block(tg.x, N_q, AD_BO) * AD_BO;
    if (q_start >= N_q) return;

    const uint head_q = tg.y, batch_idx = tg.z;
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q + q_off * D_QK;
    device const T* tQ_ptr = tQ + q_off * D_QK;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* tK_ptr = tK + kv_off * D_QK;
    device const T* V_ptr = V + kv_off * D_V;
    device const T* tV_ptr = tV + kv_off * D_V;
    device const T* O_ptr = O + q_off * D_V;
    device T* tO_ptr = tO + q_off * D_V;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k);

    alignas(16) threadgroup T smem_tile[AD_BI * D_MAX_STRIDE];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? AD_BI : 1];
    threadgroup float2 smem_k_stats[(SCORE_MODE == 1u) ? AD_BI : 1];
    threadgroup T smem_p1[AD_NSG * 8 * AD_SS];
    threadgroup T smem_p2[AD_NSG * 8 * AD_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK], tq_frag[DK_QK];
    if (HAS_ROTARY)
        load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(Q_ptr, q_pos0, q_pos1, smem_tile, q_frag, q_start, N_q, sg, tid);
    else
        load_sg_frags<AD_BO, AD_BI, AD_TG, false>(Q_ptr, smem_tile, q_frag, q_start, N_q, sg, tid);

    if (has_tq) {{
        if (HAS_ROTARY)
            load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(tQ_ptr, q_pos0, q_pos1, smem_tile, tq_frag, q_start, N_q, sg, tid);
        else
            load_sg_frags<AD_BO, AD_BI, AD_TG, false>(tQ_ptr, smem_tile, tq_frag, q_start, N_q, sg, tid);
    }}

    simdgroup_matrix<float, 8, 8> to_acc[DK_V];
    zero_acc<DK_V>(to_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    const float lse_i = (q_row < N_q) ? L[q_off + q_row] : INFINITY;
    const float2 q_st = (SCORE_MODE == 1u && q_row < N_q) ? Q_stats[q_off + q_row] : float2(0.0f);
    const bool head_cog = is_head_cog(head_q, cog_mask);
    float mu_local = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, AD_BO, AD_BI, N_q, N_k, causal_offset, window_size);
    threadgroup T* p1_sg = smem_p1 + sg * 8u * AD_SS;
    threadgroup T* p2_sg = smem_p2 + sg * 8u * AD_SS;
    threadgroup T* p1_row = p1_sg + coord.x * AD_SS + coord.y;
    threadgroup T* p2_row = p2_sg + coord.x * AD_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += AD_BI) {{
        if (HAS_ROTARY)
            load_tile_rotary<AD_BI, AD_TG>(K_ptr, k_pos0, k_pos1, smem_tile, (uint)k_start, N_k, tid);
        else
            load_tile<AD_BI, AD_TG, false>(K_ptr, smem_tile, (uint)k_start, N_k, tid);
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, AD_BI, tid);
        if (SCORE_MODE == 1u && tid < AD_BI) {{
            uint gk = (uint)k_start + tid;
            smem_k_stats[tid] = (gk < N_k) ? K_stats[kv_off + gk] : float2(0.0f);
        }}
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[AD_BT], ts_frag[AD_BT];
        mma_nt<AD_BT, false, false>(q_frag, smem_tile, s_frag);
        if (has_tq) {{
            mma_nt<AD_BT, false, false>(tq_frag, smem_tile, ts_frag);
        }} else {{
            zero_acc<AD_BT>(ts_frag);
        }}

        if (has_tk) {{
            SYNC();
            if (HAS_ROTARY)
                load_tile_rotary<AD_BI, AD_TG>(tK_ptr, k_pos0, k_pos1, smem_tile, (uint)k_start, N_k, tid);
            else
                load_tile<AD_BI, AD_TG, false>(tK_ptr, smem_tile, (uint)k_start, N_k, tid);
            SYNC();
            mma_nt<AD_BT, false, true>(q_frag, smem_tile, ts_frag);
        }}

        const bool interior = tile_interior((int)q_start, AD_BO, k_start, AD_BI, N_q, N_k, causal_offset, window_size);

        #pragma unroll
        for (uint t = 0; t < AD_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e;
                int gk = k_start + (int)c;
                if (!qk_full_valid(interior, q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row)) {{
                    p1_row[t * 8u + e] = T(0.0f);
                    p2_row[t * 8u + e] = T(0.0f);
                    continue;
                }}
                float2 k_st = (SCORE_MODE == 1u) ? smem_k_stats[c] : float2(0.0f);
                float bias = eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv);
                float t_bias = eval_t_rel_proj(rel_w, rel_bank, t_rel_w, t_rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv, has_tw, has_tbank);

                float p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2;
                eval_score_and_tangent(
                    s_frag[t].thread_elements()[e], ts_frag[t].thread_elements()[e],
                    q_st.x, k_st.x, q_st.y, k_st.y,
                    bias, t_bias, lse_i, scale, softclamp, inv_softclamp, head_cog,
                    p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2
                );
                mu_local = fma(p_mag, t_s_eff, mu_local);
                p1_row[t * 8u + e] = T(p_signed * t_s_eff);
                p2_row[t * 8u + e] = T(p_signed);
            }}
        }}

        SYNC();
        load_tile<AD_BI, AD_TG, true>(V_ptr, smem_tile, (uint)k_start, N_k, tid);
        SYNC();
        mma_nn_acc<AD_BT, AD_SS, true>(p1_sg, smem_tile, to_acc);

        if (has_tv) {{
            SYNC();
            load_tile<AD_BI, AD_TG, true>(tV_ptr, smem_tile, (uint)k_start, N_k, tid);
            SYNC();
            mma_nn_acc<AD_BT, AD_SS, true>(p2_sg, smem_tile, to_acc);
        }}
        SYNC();
    }}

    float mu_i = sg_row_sum(mu_local);
    if (HAS_SINK && has_tsink && q_row < N_q)
        mu_i += sink_mu[q_off + q_row];

    if (coord.y == 0u && q_row < N_q)
        Mu_out[q_off + q_row] = mu_i;

    if (q_row < N_q) {{
        device const T* o_row = O_ptr + (ulong)q_row * D_V;
        device T* to_row = tO_ptr + (ulong)q_row * D_V;
        #pragma unroll
        for (uint dk = 0; dk < DK_V; ++dk) {{
            uint col = dk * 8u + coord.y;
            float v0 = to_acc[dk].thread_elements()[0];
            float v1 = to_acc[dk].thread_elements()[1];
            if (col < D_V)      to_row[col]      = T(fma(-mu_i, float(o_row[col]), v0));
            if (col + 1u < D_V) to_row[col + 1u] = T(fma(-mu_i, float(o_row[col + 1u]), v1));
        }}
    }}
}}

// fused O(N)-memory double-backward (HVP) dQ + g_rel_w + g_rel_bank kernel

kernel void flash_bwd2_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]],
    device const T* tQ [[buffer(4)]], device const T* tK [[buffer(5)]], device const T* tV [[buffer(6)]],
    device const float4* row_stats [[buffer(7)]],
    device T* gQ [[buffer(8)]], device const uchar* key_mask [[buffer(9)]],
    device const float* pos_q0 [[buffer(10)]], device const float* pos_q1 [[buffer(11)]],
    device const float* pos_k0 [[buffer(12)]], device const float* pos_k1 [[buffer(13)]],
    device const float* rel_w [[buffer(14)]], device const float* rel_bank [[buffer(15)]],
    device const float* t_rel_w [[buffer(16)]], device const float* t_rel_bank [[buffer(17)]],
    device float* g_rel_w [[buffer(18)]], device float* g_rel_bank [[buffer(19)]],
    device const float2* Q_stats [[buffer(20)]], device const float2* K_stats [[buffer(21)]],
    device const uchar* cog_mask [[buffer(22)]],
    constant ulong4& dims [[buffer(23)]], constant ulong4& mask_cfg [[buffer(24)]],
    constant ulong4& aux_cfg [[buffer(25)]], constant float4& f_cfg [[buffer(26)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, flags = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    const bool has_tq      = (flags & 1u) != 0u;
    const bool has_tk      = (flags & 2u) != 0u;
    const bool has_tv      = (flags & 4u) != 0u;
    const bool has_tw      = HAS_REL_PROJ && ((flags & 8u) != 0u);
    const bool has_tbank   = HAS_REL_PROJ && ((flags & 16u) != 0u);
    const bool do_gq       = (flags & 32u) != 0u;
    const bool do_rel_w    = HAS_REL_PROJ && ((flags & 64u) != 0u);
    const bool do_rel_bank = HAS_REL_PROJ && ((flags & 128u) != 0u);

    const uint q_start = lpt_q_block(tg.x, N_q, AD_BO) * AD_BO;
    if (q_start >= N_q) return;

    const uint head_q = tg.y, batch_idx = tg.z;
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q + q_off * D_QK;
    device const T* tQ_ptr = tQ + q_off * D_QK;
    device const T* dO_ptr = dO + q_off * D_V;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* tK_ptr = tK + kv_off * D_QK;
    device const T* V_ptr = V + kv_off * D_V;
    device const T* tV_ptr = tV + kv_off * D_V;
    device T* gQ_ptr = gQ + q_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k);

    alignas(16) threadgroup T smem_tile[AD_BI * D_MAX_STRIDE];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? AD_BI : 1];
    threadgroup float2 smem_k_stats[(SCORE_MODE == 1u) ? AD_BI : 1];
    threadgroup T smem_p1[AD_NSG * 8 * AD_SS];
    threadgroup T smem_p2[AD_NSG * 8 * AD_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK], tq_frag[DK_QK], do_frag[DK_V];
    if (HAS_ROTARY)
        load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(Q_ptr, q_pos0, q_pos1, smem_tile, q_frag, q_start, N_q, sg, tid);
    else
        load_sg_frags<AD_BO, AD_BI, AD_TG, false>(Q_ptr, smem_tile, q_frag, q_start, N_q, sg, tid);
    if (has_tq) {{
        if (HAS_ROTARY)
            load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(tQ_ptr, q_pos0, q_pos1, smem_tile, tq_frag, q_start, N_q, sg, tid);
        else
            load_sg_frags<AD_BO, AD_BI, AD_TG, false>(tQ_ptr, smem_tile, tq_frag, q_start, N_q, sg, tid);
    }}
    load_sg_frags<AD_BO, AD_BI, AD_TG, true>(dO_ptr, smem_tile, do_frag, q_start, N_q, sg, tid);

    simdgroup_matrix<float, 8, 8> gq_acc[DK_QK];
    zero_acc<DK_QK>(gq_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    const float4 st = (q_row < N_q) ? row_stats[q_off + q_row] : float4(INFINITY, 0.0f, 0.0f, 0.0f);
    const float lse_i = st.x, delta_i = st.y, mu_i = st.z, tau_i = st.w;
    const float2 q_st = (SCORE_MODE == 1u && q_row < N_q) ? Q_stats[q_off + q_row] : float2(0.0f);
    const bool head_cog = is_head_cog(head_q, cog_mask);
    float row_coef_gu = 0.0f, row_coef_du = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, AD_BO, AD_BI, N_q, N_k, causal_offset, window_size);
    threadgroup T* p1_sg = smem_p1 + sg * 8u * AD_SS;
    threadgroup T* p2_sg = smem_p2 + sg * 8u * AD_SS;
    threadgroup T* p1_row = p1_sg + coord.x * AD_SS + coord.y;
    threadgroup T* p2_row = p2_sg + coord.x * AD_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += AD_BI) {{
        load_tile<AD_BI, AD_TG, true>(V_ptr, smem_tile, (uint)k_start, N_k, tid);
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, AD_BI, tid);
        if (SCORE_MODE == 1u && tid < AD_BI) {{
            uint gk = (uint)k_start + tid;
            smem_k_stats[tid] = (gk < N_k) ? K_stats[kv_off + gk] : float2(0.0f);
        }}
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[AD_BT], tdp_frag[AD_BT], s_frag[AD_BT], ts_frag[AD_BT];
        mma_nt<AD_BT, true, false>(do_frag, smem_tile, dp_frag);
        if (has_tv) {{
            SYNC();
            load_tile<AD_BI, AD_TG, true>(tV_ptr, smem_tile, (uint)k_start, N_k, tid);
            SYNC();
            mma_nt<AD_BT, true, false>(do_frag, smem_tile, tdp_frag);
        }} else {{
            zero_acc<AD_BT>(tdp_frag);
        }}

        SYNC();
        if (HAS_ROTARY)
            load_tile_rotary<AD_BI, AD_TG>(K_ptr, k_pos0, k_pos1, smem_tile, (uint)k_start, N_k, tid);
        else
            load_tile<AD_BI, AD_TG, false>(K_ptr, smem_tile, (uint)k_start, N_k, tid);
        SYNC();

        mma_nt<AD_BT, false, false>(q_frag, smem_tile, s_frag);
        if (has_tq) {{
            mma_nt<AD_BT, false, false>(tq_frag, smem_tile, ts_frag);
        }} else {{
            zero_acc<AD_BT>(ts_frag);
        }}

        if (has_tk) {{
            SYNC();
            if (HAS_ROTARY)
                load_tile_rotary<AD_BI, AD_TG>(tK_ptr, k_pos0, k_pos1, smem_tile, (uint)k_start, N_k, tid);
            else
                load_tile<AD_BI, AD_TG, false>(tK_ptr, smem_tile, (uint)k_start, N_k, tid);
            SYNC();
            mma_nt<AD_BT, false, true>(q_frag, smem_tile, ts_frag);
        }}

        const bool interior = tile_interior((int)q_start, AD_BO, k_start, AD_BI, N_q, N_k, causal_offset, window_size);
        float du_vals[AD_BT * 2], gu_vals[AD_BT * 2];

        #pragma unroll
        for (uint t = 0; t < AD_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e;
                int gk = k_start + (int)c;
                if (!qk_full_valid(interior, q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row)) {{
                    p1_row[t * 8u + e] = T(0.0f);
                    p2_row[t * 8u + e] = T(0.0f);
                    du_vals[t * 2u + e] = 0.0f;
                    gu_vals[t * 2u + e] = 0.0f;
                    continue;
                }}
                float2 k_st = (SCORE_MODE == 1u) ? smem_k_stats[c] : float2(0.0f);
                float bias = eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv);
                float t_bias = eval_t_rel_proj(rel_w, rel_bank, t_rel_w, t_rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv, has_tw, has_tbank);

                float p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2;
                eval_score_and_tangent(
                    s_frag[t].thread_elements()[e], ts_frag[t].thread_elements()[e],
                    q_st.x, k_st.x, q_st.y, k_st.y,
                    bias, t_bias, lse_i, scale, softclamp, inv_softclamp, head_cog,
                    p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2
                );
                float dp = dp_frag[t].thread_elements()[e];
                float tdp = tdp_frag[t].thread_elements()[e];
                float t_p_mag = p_mag * (t_s_eff - mu_i);

                float ds, t_ds;
                if (head_cog) {{
                    float sgn_sq = sgn * sgn;
                    float term = fma(sgn_sq, dp, -sgn * delta_i);
                    ds = p_mag * term;
                    t_ds = fma(t_p_mag, term, p_mag * fma(sgn_sq, tdp, -sgn * tau_i));
                }} else {{
                    float term = dp - delta_i;
                    ds = p_mag * term;
                    t_ds = fma(t_p_mag, term, p_mag * (tdp - tau_i));
                }}

                float du = ds * sec2;
                float gu = fma(t_ds, sec2, ds * d2 * t_u);

                du_vals[t * 2u + e] = du;
                gu_vals[t * 2u + e] = gu;
                p1_row[t * 8u + e] = T(gu);
                p2_row[t * 8u + e] = T(du);

                if (SCORE_MODE == 1u) {{
                    row_coef_du += du;
                    row_coef_gu += gu;
                }}
            }}
        }}

        accum_rel_proj_hvp<AD_BT, AD_BI>(
            du_vals, gu_vals, rel_w, rel_bank, t_rel_w, t_rel_bank, g_rel_w, g_rel_bank,
            q_off, q_start, sg, q_row, k_start, N_q, N_k, causal_offset, rel_max_dist, prefix_kv,
            coord, do_rel_w, do_rel_bank, has_tw, has_tbank
        );

        if (do_gq) {{
            if (has_tk) {{
                // tK is currently resident in smem_tile
                mma_nn_acc<AD_BT, AD_SS, false>(p2_sg, smem_tile, gq_acc);
                SYNC();
                if (HAS_ROTARY)
                    load_tile_rotary<AD_BI, AD_TG>(K_ptr, k_pos0, k_pos1, smem_tile, (uint)k_start, N_k, tid);
                else
                    load_tile<AD_BI, AD_TG, false>(K_ptr, smem_tile, (uint)k_start, N_k, tid);
                SYNC();
            }}
            mma_nn_acc<AD_BT, AD_SS, false>(p1_sg, smem_tile, gq_acc);
        }}
        SYNC();
    }}

    if (do_gq) {{
        const float post_scale = (SCORE_MODE == 1u) ? (2.0f * scale) : scale;
        const float coef_gu = (SCORE_MODE == 1u) ? sg_row_sum(row_coef_gu) : 0.0f;
        const float coef_du = (SCORE_MODE == 1u) ? sg_row_sum(row_coef_du) : 0.0f;
        store_sg_tile_qk_bwd2(
            gq_acc, Q_ptr, tQ_ptr, gQ_ptr, q_pos0, q_pos1,
            q_start + sg * 8u, N_q, coord, post_scale, coef_gu, coef_du, has_tq
        );
    }}
}}

// fused O(N)-memory double-backward (HVP) dV kernel: gV = sum_i t(P_signed)_ij * dO_i

kernel void flash_bwd2_dv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* dO [[buffer(2)]],
    device const T* tQ [[buffer(3)]], device const T* tK [[buffer(4)]],
    device const float4* row_stats [[buffer(5)]],
    device T* gV [[buffer(6)]], device const uchar* key_mask [[buffer(7)]],
    device const float* pos_q0 [[buffer(8)]], device const float* pos_q1 [[buffer(9)]],
    device const float* pos_k0 [[buffer(10)]], device const float* pos_k1 [[buffer(11)]],
    device const float* rel_w [[buffer(12)]], device const float* rel_bank [[buffer(13)]],
    device const float* t_rel_w [[buffer(14)]], device const float* t_rel_bank [[buffer(15)]],
    device const float2* Q_stats [[buffer(16)]], device const float2* K_stats [[buffer(17)]],
    device const uchar* cog_mask [[buffer(18)]],
    constant ulong4& dims [[buffer(19)]], constant ulong4& mask_cfg [[buffer(20)]],
    constant ulong4& aux_cfg [[buffer(21)]], constant float4& f_cfg [[buffer(22)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, flags = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    const bool has_tq    = (flags & 1u) != 0u;
    const bool has_tk    = (flags & 2u) != 0u;
    const bool has_tw    = HAS_REL_PROJ && ((flags & 8u) != 0u);
    const bool has_tbank = HAS_REL_PROJ && ((flags & 16u) != 0u);

    const uint k_start = tg.x * AD_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* tK_ptr = tK + kv_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = batch_pos_ptr(pos_q1, Q_POS_BATCHED, batch_idx, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k);

    alignas(16) threadgroup T smem_tile[AD_BI * D_MAX_STRIDE];
    threadgroup float4 smem_st[AD_BI];
    threadgroup float2 smem_q_stats[(SCORE_MODE == 1u) ? AD_BI : 1];
    threadgroup T smem_p[AD_NSG * 8 * AD_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], tk_frag[DK_QK];
    if (HAS_ROTARY)
        load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(K_ptr, k_pos0, k_pos1, smem_tile, k_frag, k_start, N_k, sg, tid);
    else
        load_sg_frags<AD_BO, AD_BI, AD_TG, false>(K_ptr, smem_tile, k_frag, k_start, N_k, sg, tid);
    if (has_tk) {{
        if (HAS_ROTARY)
            load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(tK_ptr, k_pos0, k_pos1, smem_tile, tk_frag, k_start, N_k, sg, tid);
        else
            load_sg_frags<AD_BO, AD_BI, AD_TG, false>(tK_ptr, smem_tile, tk_frag, k_start, N_k, sg, tid);
    }}

    simdgroup_matrix<float, 8, 8> gv_acc[DK_V];
    zero_acc<DK_V>(gv_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const float2 k_st = (SCORE_MODE == 1u && k_row < N_k) ? K_stats[kv_off + k_row] : float2(0.0f);

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, AD_BO, AD_BI, N_q, N_k, causal_offset, window_size);
    threadgroup T* p_sg = smem_p + sg * 8u * AD_SS;
    threadgroup T* p_row = p_sg + coord.x * AD_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* tQ_ptr = tQ + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;
        const bool head_cog = is_head_cog(head_q, cog_mask);

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += AD_BI) {{
            if (tid < AD_BI) {{
                uint gq = (uint)q_start + tid;
                smem_st[tid] = (gq < N_q) ? row_stats[q_off + gq] : float4(INFINITY, 0.0f, 0.0f, 0.0f);
                if (SCORE_MODE == 1u)
                    smem_q_stats[tid] = (gq < N_q) ? Q_stats[q_off + gq] : float2(0.0f);
            }}
            if (HAS_ROTARY)
                load_tile_rotary<AD_BI, AD_TG>(Q_ptr, q_pos0, q_pos1, smem_tile, (uint)q_start, N_q, tid);
            else
                load_tile<AD_BI, AD_TG, false>(Q_ptr, smem_tile, (uint)q_start, N_q, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[AD_BT], ts_frag[AD_BT];
            mma_nt<AD_BT, false, false>(k_frag, smem_tile, s_frag);
            if (has_tk) {{
                mma_nt<AD_BT, false, false>(tk_frag, smem_tile, ts_frag);
            }} else {{
                zero_acc<AD_BT>(ts_frag);
            }}

            if (has_tq) {{
                SYNC();
                if (HAS_ROTARY)
                    load_tile_rotary<AD_BI, AD_TG>(tQ_ptr, q_pos0, q_pos1, smem_tile, (uint)q_start, N_q, tid);
                else
                    load_tile<AD_BI, AD_TG, false>(tQ_ptr, smem_tile, (uint)q_start, N_q, tid);
                SYNC();
                mma_nt<AD_BT, false, true>(k_frag, smem_tile, ts_frag);
            }}

            const bool interior = tile_interior(q_start, AD_BI, (int)k_start, AD_BO, N_q, N_k, causal_offset, window_size);

            #pragma unroll
            for (uint t = 0; t < AD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    if (!kq_full_valid(interior, k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq)) {{
                        p_row[t * 8u + e] = T(0.0f);
                        continue;
                    }}
                    float4 st = smem_st[c];
                    float2 q_st = (SCORE_MODE == 1u) ? smem_q_stats[c] : float2(0.0f);
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv);
                    float t_bias = eval_t_rel_proj(rel_w, rel_bank, t_rel_w, t_rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv, has_tw, has_tbank);

                    float p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2;
                    eval_score_and_tangent(
                        s_frag[t].thread_elements()[e], ts_frag[t].thread_elements()[e],
                        q_st.x, k_st.x, q_st.y, k_st.y,
                        bias, t_bias, st.x, scale, softclamp, inv_softclamp, head_cog,
                        p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2
                    );
                    float t_p_signed = p_signed * (t_s_eff - st.z);
                    p_row[t * 8u + e] = T(t_p_signed);
                }}
            }}

            SYNC();
            load_tile<AD_BI, AD_TG, true>(dO_ptr, smem_tile, (uint)q_start, N_q, tid);
            SYNC();
            mma_nn_acc<AD_BT, AD_SS, true>(p_sg, smem_tile, gv_acc);
            SYNC();
        }}
    }}

    store_sg_tile<true>(gv_acc, gV + kv_off * D_V, k_start + sg * 8u, N_k, coord, 1.0f);
}}

// fused O(N)-memory double-backward (HVP) dK kernel

kernel void flash_bwd2_dk(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]],
    device const T* tQ [[buffer(4)]], device const T* tK [[buffer(5)]], device const T* tV [[buffer(6)]],
    device const float4* row_stats [[buffer(7)]],
    device T* gK [[buffer(8)]], device const uchar* key_mask [[buffer(9)]],
    device const float* pos_q0 [[buffer(10)]], device const float* pos_q1 [[buffer(11)]],
    device const float* pos_k0 [[buffer(12)]], device const float* pos_k1 [[buffer(13)]],
    device const float* rel_w [[buffer(14)]], device const float* rel_bank [[buffer(15)]],
    device const float* t_rel_w [[buffer(16)]], device const float* t_rel_bank [[buffer(17)]],
    device const float2* Q_stats [[buffer(18)]], device const float2* K_stats [[buffer(19)]],
    device const uchar* cog_mask [[buffer(20)]],
    constant ulong4& dims [[buffer(21)]], constant ulong4& mask_cfg [[buffer(22)]],
    constant ulong4& aux_cfg [[buffer(23)]], constant float4& f_cfg [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x, mask_sb = (uint)mask_cfg.y, mask_sh = (uint)mask_cfg.z, mask_sq = (uint)mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, flags = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    const bool has_tq    = (flags & 1u) != 0u;
    const bool has_tk    = (flags & 2u) != 0u;
    const bool has_tv    = (flags & 4u) != 0u;
    const bool has_tw    = HAS_REL_PROJ && ((flags & 8u) != 0u);
    const bool has_tbank = HAS_REL_PROJ && ((flags & 16u) != 0u);

    const uint k_start = tg.x * AD_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* tK_ptr = tK + kv_off * D_QK;
    device const T* V_ptr = V + kv_off * D_V;
    device const T* tV_ptr = tV + kv_off * D_V;
    device T* gK_ptr = gK + kv_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = batch_pos_ptr(pos_q1, Q_POS_BATCHED, batch_idx, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k);

    alignas(16) threadgroup T smem_tile[AD_BI * D_MAX_STRIDE];
    threadgroup float4 smem_st[AD_BI];
    threadgroup float2 smem_q_stats[(SCORE_MODE == 1u) ? AD_BI : 1];
    threadgroup T smem_p1[AD_NSG * 8 * AD_SS];
    threadgroup T smem_p2[AD_NSG * 8 * AD_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], tk_frag[DK_QK], v_frag[DK_V], tv_frag[DK_V];
    if (HAS_ROTARY)
        load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(K_ptr, k_pos0, k_pos1, smem_tile, k_frag, k_start, N_k, sg, tid);
    else
        load_sg_frags<AD_BO, AD_BI, AD_TG, false>(K_ptr, smem_tile, k_frag, k_start, N_k, sg, tid);
    if (has_tk) {{
        if (HAS_ROTARY)
            load_sg_frags_rotary<AD_BO, AD_BI, AD_TG>(tK_ptr, k_pos0, k_pos1, smem_tile, tk_frag, k_start, N_k, sg, tid);
        else
            load_sg_frags<AD_BO, AD_BI, AD_TG, false>(tK_ptr, smem_tile, tk_frag, k_start, N_k, sg, tid);
    }}
    load_sg_frags<AD_BO, AD_BI, AD_TG, true>(V_ptr, smem_tile, v_frag, k_start, N_k, sg, tid);
    if (has_tv)
        load_sg_frags<AD_BO, AD_BI, AD_TG, true>(tV_ptr, smem_tile, tv_frag, k_start, N_k, sg, tid);

    simdgroup_matrix<float, 8, 8> gk_acc[DK_QK];
    zero_acc<DK_QK>(gk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const float2 k_st = (SCORE_MODE == 1u && k_row < N_k) ? K_stats[kv_off + k_row] : float2(0.0f);
    float col_coef_gu = 0.0f, col_coef_du = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, AD_BO, AD_BI, N_q, N_k, causal_offset, window_size);
    threadgroup T* p1_sg = smem_p1 + sg * 8u * AD_SS;
    threadgroup T* p2_sg = smem_p2 + sg * 8u * AD_SS;
    threadgroup T* p1_row = p1_sg + coord.x * AD_SS + coord.y;
    threadgroup T* p2_row = p2_sg + coord.x * AD_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* tQ_ptr = tQ + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;
        const bool head_cog = is_head_cog(head_q, cog_mask);

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += AD_BI) {{
            if (tid < AD_BI) {{
                uint gq = (uint)q_start + tid;
                smem_st[tid] = (gq < N_q) ? row_stats[q_off + gq] : float4(INFINITY, 0.0f, 0.0f, 0.0f);
                if (SCORE_MODE == 1u)
                    smem_q_stats[tid] = (gq < N_q) ? Q_stats[q_off + gq] : float2(0.0f);
            }}
            load_tile<AD_BI, AD_TG, true>(dO_ptr, smem_tile, (uint)q_start, N_q, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> dp_frag[AD_BT], tdp_frag[AD_BT], s_frag[AD_BT], ts_frag[AD_BT];
            mma_nt<AD_BT, true, false>(v_frag, smem_tile, dp_frag);
            if (has_tv) {{
                mma_nt<AD_BT, true, false>(tv_frag, smem_tile, tdp_frag);
            }} else {{
                zero_acc<AD_BT>(tdp_frag);
            }}

            SYNC();
            if (HAS_ROTARY)
                load_tile_rotary<AD_BI, AD_TG>(Q_ptr, q_pos0, q_pos1, smem_tile, (uint)q_start, N_q, tid);
            else
                load_tile<AD_BI, AD_TG, false>(Q_ptr, smem_tile, (uint)q_start, N_q, tid);
            SYNC();

            mma_nt<AD_BT, false, false>(k_frag, smem_tile, s_frag);
            if (has_tk) {{
                mma_nt<AD_BT, false, false>(tk_frag, smem_tile, ts_frag);
            }} else {{
                zero_acc<AD_BT>(ts_frag);
            }}

            if (has_tq) {{
                SYNC();
                if (HAS_ROTARY)
                    load_tile_rotary<AD_BI, AD_TG>(tQ_ptr, q_pos0, q_pos1, smem_tile, (uint)q_start, N_q, tid);
                else
                    load_tile<AD_BI, AD_TG, false>(tQ_ptr, smem_tile, (uint)q_start, N_q, tid);
                SYNC();
                mma_nt<AD_BT, false, true>(k_frag, smem_tile, ts_frag);
            }}

            const bool interior = tile_interior(q_start, AD_BI, (int)k_start, AD_BO, N_q, N_k, causal_offset, window_size);

            #pragma unroll
            for (uint t = 0; t < AD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    if (!kq_full_valid(interior, k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq)) {{
                        p1_row[t * 8u + e] = T(0.0f);
                        p2_row[t * 8u + e] = T(0.0f);
                        continue;
                    }}
                    float4 st = smem_st[c];
                    float2 q_st = (SCORE_MODE == 1u) ? smem_q_stats[c] : float2(0.0f);
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv);
                    float t_bias = eval_t_rel_proj(rel_w, rel_bank, t_rel_w, t_rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv, has_tw, has_tbank);

                    float p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2;
                    eval_score_and_tangent(
                        s_frag[t].thread_elements()[e], ts_frag[t].thread_elements()[e],
                        q_st.x, k_st.x, q_st.y, k_st.y,
                        bias, t_bias, st.x, scale, softclamp, inv_softclamp, head_cog,
                        p_mag, p_signed, sgn, t_u, t_s_eff, sec2, d2
                    );
                    float dp = dp_frag[t].thread_elements()[e];
                    float tdp = tdp_frag[t].thread_elements()[e];
                    float t_p_mag = p_mag * (t_s_eff - st.z);

                    float ds, t_ds;
                    if (head_cog) {{
                        float sgn_sq = sgn * sgn;
                        float term = fma(sgn_sq, dp, -sgn * st.y);
                        ds = p_mag * term;
                        t_ds = fma(t_p_mag, term, p_mag * fma(sgn_sq, tdp, -sgn * st.w));
                    }} else {{
                        float term = dp - st.y;
                        ds = p_mag * term;
                        t_ds = fma(t_p_mag, term, p_mag * (tdp - st.w));
                    }}

                    float du = ds * sec2;
                    float gu = fma(t_ds, sec2, ds * d2 * t_u);

                    p1_row[t * 8u + e] = T(gu);
                    p2_row[t * 8u + e] = T(du);

                    if (SCORE_MODE == 1u) {{
                        col_coef_du += du;
                        col_coef_gu += gu;
                    }}
                }}
            }}

            if (has_tq) {{
                // tQ is currently resident in smem_tile
                mma_nn_acc<AD_BT, AD_SS, false>(p2_sg, smem_tile, gk_acc);
                SYNC();
                if (HAS_ROTARY)
                    load_tile_rotary<AD_BI, AD_TG>(Q_ptr, q_pos0, q_pos1, smem_tile, (uint)q_start, N_q, tid);
                else
                    load_tile<AD_BI, AD_TG, false>(Q_ptr, smem_tile, (uint)q_start, N_q, tid);
                SYNC();
            }}
            mma_nn_acc<AD_BT, AD_SS, false>(p1_sg, smem_tile, gk_acc);
            SYNC();
        }}
    }}

    const float post_scale = (SCORE_MODE == 1u) ? (2.0f * scale) : scale;
    const float coef_gu = (SCORE_MODE == 1u) ? sg_row_sum(col_coef_gu) : 0.0f;
    const float coef_du = (SCORE_MODE == 1u) ? sg_row_sum(col_coef_du) : 0.0f;
    store_sg_tile_qk_bwd2(
        gk_acc, K_ptr, tK_ptr, gK_ptr, k_pos0, k_pos1,
        k_start + sg * 8u, N_k, coord, post_scale, coef_gu, coef_du, has_tk
    );
}}
"""

@lru_cache(maxsize = 128)
def compile_flash_ad_kernels(spec) -> FlashADKernels:
    dim_qk_pad = round_up_multiple(spec.dim_qk, 8)
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    nsg, bi = select_flash_ad_tile(dim_qk_pad, dim_v_pad)
    lib = torch.mps.compile_shader(build_flash_ad_metal_source(spec, dim_qk_pad, dim_v_pad, nsg, bi))
    return FlashADKernels(lib = lib, nsg = nsg, threads = nsg * 32, block_outer = nsg * 8, block_inner = bi)

def _compute_row_dot_stats(
    x: Tensor,
    tx: Tensor | None,
    x_sq: Tensor | None,
    cos: Tensor | None,
    sin: Tensor | None,
    score_mode: int
) -> Tensor:
    if score_mode != SCORE_MODE_EUCLIDEAN:
        return x.new_empty(1, dtype = torch.float32)

    if exists(tx):
        if exists(cos):
            scale_sq = (cos * cos + sin * sin).repeat_interleave(2, dim = -1)[..., :x.shape[-1]]
            x_tx = (x.float() * tx.float() * scale_sq.unsqueeze(1)).sum(dim = -1)
        else:
            x_tx = (x.float() * tx.float()).sum(dim = -1)
    else:
        x_tx = torch.zeros_like(x_sq)

    return torch.stack((x_sq, x_tx), dim = -1).contiguous()

def _prep_mps_flash_ad_inputs(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor,
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_sink: Tensor | None, t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    mask_u8: Tensor | None, sink_f32: Tensor | None, q_sq: Tensor | None, k_sq: Tensor | None,
    cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...], spec
):
    from x_transformers.attend.mps_flash import ensure_aligned

    q, k, v, out, lse = (unwrap_primal(t) for t in (q, k, v, out, lse))
    t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank = (unwrap_optional_primal(t) for t in (t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank))
    mask_u8, sink_f32, q_sq, k_sq, cog_u8 = (unwrap_optional_primal(t) for t in (mask_u8, sink_f32, q_sq, k_sq, cog_u8))
    pos_tensors = tuple(unwrap_optional_primal(t) for t in pos_tensors)
    q, k, v, out = (ensure_aligned(t) for t in (q, k, v, out))

    dummy_u8, dummy_f32 = dummy_buffers(q.device)
    dummy_t = q.new_empty(1)

    has_tq, has_tk, has_tv = exists(t_q), exists(t_k), exists(t_v)
    has_tw = spec.has_rel_proj and exists(t_rel_w)
    has_tbank = spec.has_rel_proj and exists(t_rel_bank)

    tq_buf = ensure_aligned(t_q.to(q.dtype)) if has_tq else dummy_t
    tk_buf = ensure_aligned(t_k.to(k.dtype)) if has_tk else dummy_t
    tv_buf = ensure_aligned(t_v.to(v.dtype)) if has_tv else dummy_t
    tw_buf = ensure_aligned(t_rel_w.float()) if has_tw else dummy_f32
    tbank_buf = ensure_aligned(t_rel_bank.float()) if has_tbank else dummy_f32

    q_stats = _compute_row_dot_stats(q, tq_buf if has_tq else None, q_sq, pos_tensors[0] if spec.has_rotary else None, pos_tensors[1] if spec.has_rotary else None, spec.score_mode)
    k_stats = _compute_row_dot_stats(k, tk_buf if has_tk else None, k_sq, pos_tensors[2] if spec.has_rotary else None, pos_tensors[3] if spec.has_rotary else None, spec.score_mode)

    return (
        q, k, v, out, lse, t_sink, sink_f32,
        tq_buf, tk_buf, tv_buf, tw_buf, tbank_buf,
        q_stats, k_stats,
        default(mask_u8, dummy_u8), default(cog_u8, dummy_u8), pos_emb_buffers(pos_tensors, dummy_f32),
        dummy_f32, dummy_t,
        (has_tq, has_tk, has_tv, has_tw, has_tbank)
    )

def launch_mps_flash_jvp(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor,
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_sink: Tensor | None, t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    mask_u8: Tensor | None, sink_f32: Tensor | None, q_sq: Tensor | None, k_sq: Tensor | None,
    cog_u8: Tensor | None, cog_mask_bool: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    spec, scale: float, softclamp_value: float, window_size: int, mask_strides: tuple[int, int, int],
    pos: PreparedPosEmb
) -> tuple[Tensor, Tensor]:
    from x_transformers.attend.mps_flash import ensure_aligned

    with raw_kernel_context():
        (
            q, k, v, out, lse, t_sink, sink_f32,
            tq_buf, tk_buf, tv_buf, tw_buf, tbank_buf,
            q_stats, k_stats, mask_buf, cog_buf, pos_bufs,
            dummy_f32, _, (has_tq, has_tk, has_tv, has_tw, has_tbank)
        ) = _prep_mps_flash_ad_inputs(
            q, k, v, out, lse, t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            mask_u8, sink_f32, q_sq, k_sq, cog_u8, pos_tensors, spec
        )
        batch, heads, q_len, _ = shape(q, 'b h n d')
        _, kv_heads, k_len, _ = shape(v, 'b hkv n d')

        kernels = compile_flash_ad_kernels(spec)
        has_tsink = exists(sink_f32) and exists(t_sink)
        sink_mu = compute_sink_mu(sink_f32, t_sink, lse, spec.sink_per_query, spec.cog_mode, cog_mask_bool) if has_tsink else None
        sink_mu_buf = ensure_aligned(sink_mu) if exists(sink_mu) else dummy_f32

        t_out = torch.empty_like(out)
        mu_out = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        t_flags = (
            int(has_tq) | (int(has_tk) << 1) | (int(has_tv) << 2)
            | (int(has_tsink) << 3) | (int(has_tw) << 4) | (int(has_tbank) << 5)
        )

        kernels.lib.flash_jvp(
            q, k, v, out, lse,
            tq_buf, tk_buf, tv_buf, t_out, mu_out,
            mask_buf, sink_mu_buf, *pos_bufs, tw_buf, tbank_buf,
            q_stats, k_stats, cog_buf,
            (q_len, k_len, heads, kv_heads),
            (int(window_size), *mask_strides),
            (int(pos.rel_max_dist), int(pos.prefix_kv), t_flags, 0),
            (float(scale), float(softclamp_value), 0.0, 0.0),
            threads = (ceil_div(q_len, kernels.block_outer) * kernels.threads, heads, batch),
            group_size = (kernels.threads, 1, 1)
        )
        return t_out, mu_out

def launch_mps_flash_hvp(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor, grad_out: Tensor,
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_sink: Tensor | None, t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    t_out: Tensor, mu_vec: Tensor,
    mask_u8: Tensor | None, sink_f32: Tensor | None, sink_dtype: torch.dtype | None,
    q_sq: Tensor | None, k_sq: Tensor | None,
    cog_u8: Tensor | None, cog_mask_bool: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    spec, scale: float, softclamp_value: float, window_size: int, mask_strides: tuple[int, int, int],
    pos: PreparedPosEmb,
    need_q: bool, need_k: bool, need_v: bool, need_sink: bool, need_rel_w: bool, need_rel_bank: bool
):
    from x_transformers.attend.mps_flash import ensure_aligned

    with raw_kernel_context():
        (
            q, k, v, out, lse, t_sink, sink_f32,
            tq_buf, tk_buf, tv_buf, tw_buf, tbank_buf,
            q_stats, k_stats, mask_buf, cog_buf, pos_bufs,
            dummy_f32, dummy_t, (has_tq, has_tk, has_tv, has_tw, has_tbank)
        ) = _prep_mps_flash_ad_inputs(
            q, k, v, out, lse, t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            mask_u8, sink_f32, q_sq, k_sq, cog_u8, pos_tensors, spec
        )
        grad_out = ensure_aligned(unwrap_primal(grad_out).to(q.dtype))
        t_out, mu_vec = unwrap_primal(t_out), unwrap_primal(mu_vec)
        batch, heads, q_len, _ = shape(q, 'b h n d')
        _, kv_heads, k_len, _ = shape(v, 'b hkv n d')

        kernels = compile_flash_ad_kernels(spec)
        delta_vec = (out.float() * grad_out.float()).sum(dim = -1)
        tau_vec = (t_out.float() * grad_out.float()).sum(dim = -1)
        row_stats = torch.stack((lse, delta_vec, mu_vec, tau_vec), dim = -1).contiguous()

        dims_cfg = (q_len, k_len, heads, kv_heads)
        mask_cfg = (int(window_size), *mask_strides)
        f_cfg = (float(scale), float(softclamp_value), 0.0, 0.0)
        base_flags = int(has_tq) | (int(has_tk) << 1) | (int(has_tv) << 2) | (int(has_tw) << 3) | (int(has_tbank) << 4)

        grad_q = grad_k = grad_v = grad_sink = grad_rel_w = grad_rel_bank = None
        do_rel_w = spec.has_rel_proj and need_rel_w
        do_rel_bank = spec.has_rel_proj and need_rel_bank

        if need_q or do_rel_w or do_rel_bank:
            dq_flags = base_flags | (int(need_q) << 5) | (int(do_rel_w) << 6) | (int(do_rel_bank) << 7)
            gq_buf = torch.empty_like(q) if need_q else dummy_t
            g_rel_w_buf = torch.zeros((batch, heads, q_len, spec.rel_r), dtype = torch.float32, device = q.device) if do_rel_w else dummy_f32
            g_rel_bank_buf = torch.zeros((spec.rel_r, pos.rel_max_dist), dtype = torch.float32, device = q.device) if do_rel_bank else dummy_f32

            kernels.lib.flash_bwd2_dq(
                q, k, v, grad_out, tq_buf, tk_buf, tv_buf, row_stats, gq_buf, mask_buf,
                *pos_bufs, tw_buf, tbank_buf, g_rel_w_buf, g_rel_bank_buf,
                q_stats, k_stats, cog_buf,
                dims_cfg, mask_cfg, (int(pos.rel_max_dist), int(pos.prefix_kv), dq_flags, 0), f_cfg,
                threads = (ceil_div(q_len, kernels.block_outer) * kernels.threads, heads, batch),
                group_size = (kernels.threads, 1, 1)
            )
            grad_q = gq_buf if need_q else None
            grad_rel_w = restore_grad(g_rel_w_buf, pos.rel_w_meta) if do_rel_w else None
            grad_rel_bank = restore_grad(g_rel_bank_buf, pos.rel_bank_meta) if do_rel_bank else None

        kv_launch = dict(
            threads = (ceil_div(k_len, kernels.block_outer) * kernels.threads, kv_heads, batch),
            group_size = (kernels.threads, 1, 1)
        )
        kv_aux = (int(pos.rel_max_dist), int(pos.prefix_kv), base_flags, 0)

        if need_v:
            grad_v = torch.empty_like(v)
            kernels.lib.flash_bwd2_dv(
                q, k, grad_out, tq_buf, tk_buf, row_stats, grad_v, mask_buf,
                *pos_bufs, tw_buf, tbank_buf, q_stats, k_stats, cog_buf,
                dims_cfg, mask_cfg, kv_aux, f_cfg, **kv_launch
            )

        if need_k:
            grad_k = torch.empty_like(k)
            kernels.lib.flash_bwd2_dk(
                q, k, v, grad_out, tq_buf, tk_buf, tv_buf, row_stats, grad_k, mask_buf,
                *pos_bufs, tw_buf, tbank_buf, q_stats, k_stats, cog_buf,
                dims_cfg, mask_cfg, kv_aux, f_cfg, **kv_launch
            )

        if exists(sink_f32) and need_sink:
            grad_sink = compute_sink_hvp(
                sink_f32, t_sink, lse, mu_vec, delta_vec, tau_vec,
                spec.sink_per_query, sink_dtype, spec.cog_mode, cog_mask_bool
            )

        return grad_q, grad_k, grad_v, grad_sink, grad_rel_w, grad_rel_bank

# O(N)-memory tiled differentiable PyTorch fallback for exotic Flash modes (PoPE, Minkowski, Antipodal)
# and for Talking Heads on MPS.

def _eval_tiled_raw_score(
    q_c: Tensor, k_c: Tensor,
    score_mode: int, curv_val: Tensor | float
) -> Tensor:
    dot = einsum(q_c, k_c, 'b h i d, b h j d -> b h i j')
    if score_mode == SCORE_MODE_DOT:
        return dot

    q_sq = reduce(q_c.square(), 'b h i d -> b h i 1', 'sum')
    k_sq = reduce(k_c.square(), 'b h j d -> b h 1 j', 'sum')

    if score_mode == SCORE_MODE_EUCLIDEAN:
        return 2.0 * dot - q_sq - k_sq

    if score_mode == SCORE_MODE_ANTIPODAL_EUCLIDEAN:
        sum_sq = q_sq + k_sq
        two_dot = 2.0 * dot
        dp = ((sum_sq + two_dot).clamp(min = 0.0) + ANTIPODAL_EPS).sqrt()
        dm = ((sum_sq - two_dot).clamp(min = 0.0) + ANTIPODAL_EPS).sqrt()
        return dp - dm

    from x_transformers.spaces import lorentz_sq_to_geodesic, minkowski_hyp_term

    if torch.is_tensor(curv_val):
        c = rearrange(curv_val.float(), '... -> (...)')
        c = rearrange(c, 'h -> 1 h 1 1') if c.numel() > 1 else rearrange(c, '1 -> 1 1 1 1')
    else:
        c = float(curv_val)

    hyp = minkowski_hyp_term(q_sq, k_sq, c)
    if score_mode == SCORE_MODE_MINKOWSKI:
        return dot - hyp

    sm = (2.0 * (hyp - dot)).clamp(min = 0.0) + ANTIPODAL_EPS
    gm = lorentz_sq_to_geodesic(sm, c)
    if score_mode == SCORE_MODE_MINKOWSKI_GEOD:
        return -gm

    sp = (2.0 * (hyp + dot)).clamp(min = 0.0) + ANTIPODAL_EPS
    return lorentz_sq_to_geodesic(sp, c) - gm

def _tile_valid_mask(
    q_start: int, q_end: int, k_start: int, k_end: int,
    q_len: int, k_len: int, causal: bool, window_size: int,
    mask_u8: Tensor | None, is_full_mask: bool, device: torch.device
) -> Tensor | None:
    causal_offset = k_len - q_len
    qi = torch.arange(q_start, q_end, device = device)
    kj = torch.arange(k_start, k_end, device = device)
    dist = einx.subtract('i, j -> 1 1 i j', qi + causal_offset, kj)

    valid = None
    if causal:
        valid = dist >= 0
    if window_size > 0:
        w = dist < window_size
        valid = w if not exists(valid) else (valid & w)

    if exists(mask_u8):
        if is_full_mask:
            q_sl = slice(q_start, q_end) if mask_u8.shape[2] > 1 else slice(None)
            m_tile = mask_u8[:, :, q_sl, k_start:k_end] != 0
        else:
            m_tile = rearrange(mask_u8[:, k_start:k_end] != 0, 'b j -> b 1 1 j')
        valid = m_tile if not exists(valid) else (valid & m_tile)

    return valid

def _mps_online_softmax_init(
    sink_eff: Tensor | None, batch: int, heads: int, q_start: int, q_end: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    ql = q_end - q_start
    if exists(sink_eff):
        s_slice = sink_eff[:, :, q_start:q_end] if sink_eff.shape[2] > 1 else sink_eff.expand(batch, heads, ql, 1)
        with raw_kernel_context():
            m_val = unwrap_primal(s_slice).clone()
        return m_val, torch.exp(s_slice - m_val)
    return (
        torch.full((batch, heads, ql, 1), float('-inf'), device = device, dtype = torch.float32),
        torch.zeros((batch, heads, ql, 1), device = device, dtype = torch.float32)
    )

def _mps_online_softmax_step(
    sim_mag: Tensor, valid: Tensor | None, m_val: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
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
    return p, alpha, new_m

def mps_flash_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    sink_logits: Tensor | None, polar_bias: Tensor | None, polar_inter_bias: Tensor | None,
    rel_w: Tensor | None, rel_bank: Tensor | None, curv_in: Tensor | None,
    mask_u8: Tensor | None, is_full_mask: bool,
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool,
    pos: PreparedPosEmb, pos_tensors: tuple[Tensor | None, ...],
    score: PreparedScoreMode, cog_mode: int, cog_mask_bool: Tensor | None,
    q_bucket: int = 64, k_bucket: int = 64
) -> Tensor:
    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    tiled = prepare_tiled_qk_pos(q, k, polar_bias, polar_inter_bias, pos, pos_tensors, heads, gqa_mod_layout)
    v_f = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)

    curv_val = curv_in if exists(curv_in) else score.curv_scalar
    has_cog = cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None

    sink_eff = None
    if exists(sink_logits):
        sf = sink_logits.float()
        s4 = rearrange(sf, 'h -> 1 h 1 1') if sf.ndim == 1 else rearrange(sf, 'b h i -> b h i 1')
        sink_eff = split_cog_sign_mag(s4, cog_mask_4d)[1] if has_cog else s4

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        qc = tiled.q_f[:, :, q_start:q_end] if not tiled.is_dual else None
        m_val, l_val = _mps_online_softmax_init(sink_eff, batch, heads, q_start, q_end, device)
        acc = torch.zeros((batch, heads, q_end - q_start, dim_v), device = device, dtype = torch.float32)

        k_lo = max(0, q_start + causal_offset - window_size + 1) if window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if causal else k_len

        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            if tiled.is_dual:
                sim_intra = _eval_tiled_raw_score(tiled.q_intra[:, :, q_start:q_end], tiled.k_intra[:, :, k_start:k_end], score.score_mode, curv_val)
                sim_inter = _eval_tiled_raw_score(tiled.q_inter[:, :, q_start:q_end], tiled.k_inter[:, :, k_start:k_end], score.score_mode, curv_val)
                q_spans, k_spans = tiled.q_span_ids[:, q_start:q_end], tiled.k_span_ids[:, k_start:k_end]
                same_span = einx.equal('b i, b j -> b 1 i j', q_spans, k_spans) & rearrange(q_spans >= 0, 'b i -> b 1 i 1')
                sim = torch.where(same_span, sim_intra, sim_inter) * scale
            else:
                sim = _eval_tiled_raw_score(qc, tiled.k_f[:, :, k_start:k_end], score.score_mode, curv_val) * scale

            if pos.has_qk_pos_cutoff or (pos.has_rel_proj and exists(rel_w) and exists(rel_bank)):
                q_idx = torch.arange(q_start, q_end, device = device)
                k_idx = torch.arange(k_start, k_end, device = device)
                rel_dist = einx.subtract('i, j -> i j', q_idx + causal_offset, k_idx)

            if pos.has_qk_pos_cutoff:
                in_pos_window = rearrange(rel_dist <= pos.pos_max_past, 'i j -> 1 1 i j')
                sim_tail = _eval_tiled_raw_score(tiled.q_tail[:, :, q_start:q_end], tiled.k_tail[:, :, k_start:k_end], score.score_mode, curv_val) * scale
                sim = torch.where(in_pos_window, sim, sim_tail)

            if pos.has_rel_proj and exists(rel_w) and exists(rel_bank):
                rel_valid = (rearrange(k_idx, 'j -> 1 j') >= pos.prefix_kv) & (rel_dist >= 0) & (rel_dist < pos.rel_max_dist)
                if pos.has_pos_cutoff:
                    rel_valid = rel_valid & (rel_dist <= pos.pos_max_past)
                curves = einsum(rel_w[:, :, q_start:q_end].float(), rel_bank.float(), 'b h i r, r d -> b h i d')
                dist_idx = repeat(rel_dist.clamp(0, pos.rel_max_dist - 1), 'i j -> b h i j', b = batch, h = heads)
                sim = sim + curves.gather(-1, dist_idx).masked_fill(rearrange(~rel_valid, 'i j -> 1 1 i j'), 0.0)

            if softclamp_value > 0.:
                sim = torch.tanh(sim / softclamp_value) * softclamp_value

            sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
            valid = _tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            p, alpha, m_val = _mps_online_softmax_step(sim_mag, valid, m_val)

            l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)
            p_eff = (p * sim_sign) if has_cog else p
            acc = acc * alpha + einsum(p_eff, v_f[:, :, k_start:k_end], 'b h i j, b h j d -> b h i d')

        out_chunks.append((acc / torch.where(l_val == 0.0, 1.0, l_val)).to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

def mps_talking_heads_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    sink_logits: Tensor | None,
    pre_w: Tensor | None, post_w: Tensor | None, ps_w: Tensor | None, curv_in: Tensor | None,
    mask_u8: Tensor | None, is_full_mask: bool,
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool,
    score: PreparedScoreMode, cog_mode: int, cog_mask_bool: Tensor | None,
    q_bucket: int = 32, k_bucket: int = 64
) -> Tensor:
    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    q_f = q.float()
    k_f = expand_kv_heads_gqa(k.float(), heads, gqa_mod_layout)
    v_f = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)

    curv_val = curv_in if exists(curv_in) else score.curv_scalar
    has_cog = cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None

    def norm_w(w: Tensor | None) -> Tensor | None:
        return (rearrange(w, 'h1 h2 1 1 -> h1 h2') if w.ndim == 4 else w).float() if exists(w) else None

    pre_m, post_m, ps_m = norm_w(pre_w), norm_w(post_w), norm_w(ps_w)

    sink_eff = None
    if exists(sink_logits):
        sf = sink_logits.float()
        s4 = rearrange(sf, 'h -> 1 h 1 1') if sf.ndim == 1 else rearrange(sf, 'b h i -> b h i 1')
        sink_eff = split_cog_sign_mag(s4, cog_mask_4d)[1] if has_cog else s4

    def score_tile(qc: Tensor, kc: Tensor):
        raw_sim = _eval_tiled_raw_score(qc, kc, score.score_mode, curv_val) * scale
        ps_scale = einsum(raw_sim, ps_m, 'b h i j, o h -> b o i j') if exists(ps_m) else None
        sim = einsum(raw_sim, pre_m, 'b h i j, o h -> b o i j') if exists(pre_m) else raw_sim
        if softclamp_value > 0.:
            sim = torch.tanh(sim / softclamp_value) * softclamp_value
        sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
        return sim_mag, sim_sign, ps_scale

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        qc = q_f[:, :, q_start:q_end]
        k_lo = max(0, q_start + causal_offset - window_size + 1) if window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if causal else k_len

        # pass 1: exact logsumexp per query row
        m_val, l_val = _mps_online_softmax_init(sink_eff, batch, heads, q_start, q_end, device)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            sim_mag, _, _ = score_tile(qc, k_f[:, :, k_start:k_end])
            valid = _tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            p, alpha, m_val = _mps_online_softmax_step(sim_mag, valid, m_val)
            l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)

        empty = l_val == 0.0
        lse = m_val + torch.where(empty, 0.0, torch.where(empty, 1.0, l_val).log())
        lse_safe = torch.where(torch.isneginf(lse), 0.0, lse)

        # pass 2: post-softmax head mixing + V accumulation
        acc = torch.zeros((batch, heads, q_end - q_start, dim_v), device = device, dtype = torch.float32)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            sim_mag, sim_sign, ps_scale = score_tile(qc, k_f[:, :, k_start:k_end])
            valid = _tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            if exists(valid):
                sim_mag = sim_mag.masked_fill(~valid, float('-inf'))
            p = torch.exp(sim_mag - lse_safe)
            if exists(valid):
                p = p.masked_fill(~valid, 0.0)
            if has_cog:
                p = p * sim_sign
            if exists(post_m):
                p = einsum(p, post_m, 'b h i j, o h -> b o i j')
            if exists(ps_scale):
                p = p * ps_scale
            acc = acc + einsum(p, v_f[:, :, k_start:k_end], 'b h i j, b h j d -> b h i d')

        out_chunks.append(acc.to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

# native fused Metal JVP + double-backward (HVP) kernels for MPSLucidPrecondition

def build_lucid_ad_metal_source(spec, block_t: int, solve_threads: int, bwd_dk_block: int, bwd_dk_threads: int) -> str:
    from x_transformers.attend.mps_flash import DTYPE_TO_MSL, MSL_PRELUDE, msl_bool

    msl_type, _ = DTYPE_TO_MSL[spec.dtype]
    dk_stride = spec.dim_k_pad + 4
    dv_stride = spec.dim_v_pad + 4
    d_max_stride = max(dk_stride, dv_stride)

    return f"""{MSL_PRELUDE}
typedef {msl_type} T;

constant constexpr uint BT = {block_t}, NTH = {solve_threads};
constant constexpr uint BT_DK = {bwd_dk_block}, NTH_DK = {bwd_dk_threads};
constant constexpr uint DK_PAD = {spec.dim_k_pad}, DK_STRIDE = {dk_stride}, DK_BLK = {spec.dim_k_pad // 8};
constant constexpr uint DV_PAD = {spec.dim_v_pad}, DV_STRIDE = {dv_stride}, DV_BLK = {spec.dim_v_pad // 8};
constant constexpr uint D_MAX_STRIDE = {d_max_stride};
constant constexpr bool HAS_BETA = {msl_bool(spec.has_beta)}, HAS_KEY_MASK = {msl_bool(spec.has_key_mask)};

template <uint ROWS, uint TG, bool MASKED, uint DPAD, uint DSTRIDE, typename SrcT>
inline void load_f32_tile(
    device const SrcT* src, device const uchar* key_mask, threadgroup float* dst,
    int base_row, int chunk_end, int D, uint tid
) {{
    for (uint idx = tid; idx < ROWS * DPAD; idx += TG) {{
        uint r = idx / DPAD, d = idx - r * DPAD;
        int gr = base_row + (int)r;
        bool valid = (gr < chunk_end && (int)d < D) && (!MASKED || !HAS_KEY_MASK || key_mask[gr] != 0);
        dst[r * DSTRIDE + d] = valid ? float(src[long(gr) * D + d]) : 0.0f;
    }}
}}

template <uint ROWS, typename BetaT>
inline void load_beta_and_mask(
    device const BetaT* beta_head, device const uchar* mask_ptr,
    threadgroup float* beta_smem, threadgroup uchar* mask_smem,
    int base_row, int chunk_end, uint tid, bool load_beta
) {{
    if (tid < ROWS) {{
        int g = base_row + (int)tid;
        if (load_beta) beta_smem[tid] = (HAS_BETA && g < chunk_end) ? float(beta_head[g]) : 1.0f;
        if (HAS_KEY_MASK) mask_smem[tid] = (g < chunk_end) ? mask_ptr[g] : 0;
    }}
}}

template <uint DBLK, uint DSTRIDE>
inline void load_sg_f32(thread simdgroup_float8x8 dst[DBLK], threadgroup float* src, uint sg) {{
    #pragma unroll
    for (uint db = 0; db < DBLK; ++db) simdgroup_load(dst[db], src + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
}}

template <uint DBLK, uint DSTRIDE>
inline void store_sg_f32(thread const simdgroup_float8x8 src[DBLK], threadgroup float* dst, uint sg) {{
    #pragma unroll
    for (uint db = 0; db < DBLK; ++db) simdgroup_store(src[db], dst + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
}}

template <uint ROWS, uint DBLK, uint DSTRIDE>
inline void mma_f32_nt(threadgroup float* a, threadgroup float* b, threadgroup float* out, uint sg) {{
    for (uint jb = 0; jb < ROWS; jb += 8u) {{
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint db = 0; db < DBLK; ++db) {{
            simdgroup_float8x8 a_frag, b_frag;
            simdgroup_load(a_frag, a + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
            simdgroup_load(b_frag, b + jb * DSTRIDE + db * 8u, DSTRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);
        }}
        simdgroup_store(acc, out + (sg * 8u) * ROWS + jb, ROWS);
    }}
}}

template <uint ROWS, uint DBLK, uint DSTRIDE>
inline void mma_f32_nn_acc(threadgroup float* weights, threadgroup float* b, thread simdgroup_float8x8 acc[DBLK], uint sg) {{
    for (uint jb = 0; jb < ROWS; jb += 8u) {{
        simdgroup_float8x8 w_frag;
        simdgroup_load(w_frag, weights + (sg * 8u) * ROWS + jb, ROWS);
        #pragma unroll
        for (uint db = 0; db < DBLK; ++db) {{
            simdgroup_float8x8 b_frag;
            simdgroup_load(b_frag, b + jb * DSTRIDE + db * 8u, DSTRIDE);
            simdgroup_multiply_accumulate(acc[db], w_frag, b_frag, acc[db]);
        }}
    }}
}}

// fp32 triangular solver without re-multiplying RHS by beta (solves L X = RHS or L^T X = RHS)

struct LucidSolveF32Smem {{
    float k_row[BT * DK_STRIDE], scratch[BT * D_MAX_STRIDE], rhs[BT * DV_STRIDE], weights[BT * BT], beta[BT];
    uchar mask_i[HAS_KEY_MASK ? BT : 1], mask_j[HAS_KEY_MASK ? BT : 1];
}};

template <bool UPPER>
inline void lucid_tril_solve_f32_impl(
    device const float* K_rn, device const float* RHS, device const T* Beta, device const uchar* key_mask, device float* Out_f32,
    uint N, uint D_K, uint D_V, uint H_kv, uint chunk_len, float scale_log2, float diag_shift_log2,
    uint3 tg, uint tid, uint sg, threadgroup LucidSolveF32Smem& smem
) {{
    const int chunk_start = int(tg.x * chunk_len);
    const int chunk_end = min((int)N, chunk_start + (int)chunk_len);
    if (chunk_start >= (int)N) return;

    const ulong head_off = (ulong)(tg.z * H_kv + tg.y) * N;
    device const float* k_head = K_rn + head_off * D_K;
    device const float* rhs_head = RHS + head_off * D_V;
    device const T* beta_head = Beta + head_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)tg.z * N : 0);
    device float* out_head = Out_f32 + head_off * D_V;

    const int num_blocks = (chunk_end - chunk_start + (int)BT - 1) / (int)BT;

    for (int step = 0; step < num_blocks; ++step) {{
        const int block_i = UPPER ? (num_blocks - 1 - step) : step;
        const int row_start = chunk_start + block_i * (int)BT;

        load_f32_tile<BT, NTH, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.k_row, row_start, chunk_end, (int)D_K, tid);
        load_f32_tile<BT, NTH, true, DV_PAD, DV_STRIDE>(rhs_head, mask_ptr, smem.rhs, row_start, chunk_end, (int)D_V, tid);
        load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_i, row_start, chunk_end, tid, !UPPER);
        SYNC();

        simdgroup_float8x8 rhs_acc[DV_BLK];
        load_sg_f32<DV_BLK, DV_STRIDE>(rhs_acc, smem.rhs, sg);

        const int j_lo = UPPER ? (block_i + 1) : 0;
        const int j_hi = UPPER ? num_blocks : block_i;

        for (int block_j = j_lo; block_j < j_hi; ++block_j) {{
            const int col_start = chunk_start + block_j * (int)BT;
            load_f32_tile<BT, NTH, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.scratch, col_start, chunk_end, (int)D_K, tid);
            load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_j, col_start, chunk_end, tid, UPPER);
            SYNC();

            mma_f32_nt<BT, DK_BLK, DK_STRIDE>(smem.k_row, smem.scratch, smem.weights, sg);
            SYNC();

            for (uint idx = tid; idx < BT * BT; idx += NTH) {{
                uint r = idx / BT, c = idx - r * BT;
                bool valid = (row_start + (int)r < chunk_end) && (col_start + (int)c < chunk_end)
                    && (!HAS_KEY_MASK || (smem.mask_i[r] != 0 && smem.mask_j[c] != 0));
                smem.weights[idx] = valid ? (-smem.beta[UPPER ? c : r] * fast::exp2(fma(smem.weights[idx], scale_log2, -diag_shift_log2))) : 0.0f;
            }}

            load_f32_tile<BT, NTH, false, DV_PAD, DV_STRIDE>(out_head, mask_ptr, smem.scratch, col_start, chunk_end, (int)D_V, tid);
            SYNC();
            mma_f32_nn_acc<BT, DV_BLK, DV_STRIDE>(smem.weights, smem.scratch, rhs_acc, sg);
            SYNC();
        }}

        store_sg_f32<DV_BLK, DV_STRIDE>(rhs_acc, smem.rhs, sg);
        if (UPPER) load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_i, row_start, chunk_end, tid, true);
        mma_f32_nt<BT, DK_BLK, DK_STRIDE>(smem.k_row, smem.k_row, smem.weights, sg);
        SYNC();

        for (uint idx = tid; idx < BT * BT; idx += NTH) {{
            uint r = idx / BT, c = idx - r * BT;
            bool valid = (UPPER ? (c > r) : (r > c)) && (row_start + (int)r < chunk_end) && (row_start + (int)c < chunk_end)
                && (!HAS_KEY_MASK || (smem.mask_i[r] != 0 && smem.mask_i[c] != 0));
            smem.weights[idx] = valid ? (smem.beta[UPPER ? c : r] * fast::exp2(fma(smem.weights[idx], scale_log2, -diag_shift_log2))) : 0.0f;
        }}
        SYNC();

        const int valid_rows = min((int)BT, chunk_end - row_start);

        for (int s = 1; s < valid_rows; ++s) {{
            int r = UPPER ? (valid_rows - 1 - s) : s;
            int c_lo = UPPER ? (r + 1) : 0;
            int c_hi = UPPER ? valid_rows : r;

            for (uint d = tid; d < D_V; d += NTH) {{
                float acc = smem.rhs[r * DV_STRIDE + d];
                for (int c = c_lo; c < c_hi; ++c) acc -= smem.weights[r * BT + c] * smem.rhs[c * DV_STRIDE + d];
                smem.rhs[r * DV_STRIDE + d] = acc;
            }}
            SYNC();
        }}

        for (uint idx = tid; idx < BT * DV_PAD; idx += NTH) {{
            uint r = idx / DV_PAD, d = idx - r * DV_PAD;
            int gr = row_start + (int)r;
            if (gr < chunk_end && d < D_V) out_head[long(gr) * D_V + d] = smem.rhs[r * DV_STRIDE + d];
        }}
        SYNC();
    }}
}}

kernel void lucid_tril_solve_f32_fwd(
    device const float* K_rn [[buffer(0)]], device const float* RHS [[buffer(1)]], device const T* Beta [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device float* Out_f32 [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& D_K [[buffer(6)]], constant uint& D_V [[buffer(7)]], constant uint& H_kv [[buffer(8)]],
    constant uint& chunk_len [[buffer(9)]], constant float& scale_log2 [[buffer(10)]], constant float& diag_shift_log2 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidSolveF32Smem smem;
    lucid_tril_solve_f32_impl<false>(K_rn, RHS, Beta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale_log2, diag_shift_log2, tg, tid, sg, smem);
}}

kernel void lucid_tril_solve_f32_bwd(
    device const float* K_rn [[buffer(0)]], device const float* RHS [[buffer(1)]], device const T* Beta [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device float* Out_f32 [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& D_K [[buffer(6)]], constant uint& D_V [[buffer(7)]], constant uint& H_kv [[buffer(8)]],
    constant uint& chunk_len [[buffer(9)]], constant float& scale_log2 [[buffer(10)]], constant float& diag_shift_log2 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidSolveF32Smem smem;
    lucid_tril_solve_f32_impl<true>(K_rn, RHS, Beta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale_log2, diag_shift_log2, tg, tid, sg, smem);
}}

// compute -(t_L) @ X (UPPER=false) or -(t_L)^T @ X (UPPER=true) in O(N) memory, parallel across all row blocks

struct LucidTlMulSmem {{
    float smem_k[BT_DK * DK_STRIDE];
    float smem_tk[BT_DK * DK_STRIDE];
    float smem_col[BT_DK * D_MAX_STRIDE];
    float smem_s[BT_DK * BT_DK];
    float smem_ts[BT_DK * BT_DK];
    float beta_row[BT_DK];
    float tbeta_row[BT_DK];
    float beta_col[BT_DK];
    float tbeta_col[BT_DK];
    uchar mask_i[HAS_KEY_MASK ? BT_DK : 1];
    uchar mask_j[HAS_KEY_MASK ? BT_DK : 1];
}};

template <bool UPPER>
inline void lucid_tl_mul_impl(
    device const float* K_rn, device const float* tK_rn,
    device const float* X_f32, device const T* Beta, device const float* tBeta,
    device const uchar* key_mask, device float* Out_f32,
    uint N, uint D_K, uint D_V, uint H_kv, uint chunk_len,
    float scale, float scale_log2, float diag_shift_log2, uint flags,
    uint3 tg, uint tid, uint sg, threadgroup LucidTlMulSmem& smem
) {{
    const bool has_tk = (flags & 1u) != 0u;
    const bool has_tb = HAS_BETA && ((flags & 2u) != 0u);

    const uint blocks_per_chunk = (chunk_len + BT_DK - 1u) / BT_DK;
    const uint chunk_id = tg.x / blocks_per_chunk;
    const int chunk_start = int(chunk_id * chunk_len);
    const int chunk_end = min((int)N, chunk_start + (int)chunk_len);
    const int row_start = chunk_start + int((tg.x - chunk_id * blocks_per_chunk) * BT_DK);
    if (row_start >= chunk_end) return;

    const ulong head_off = (ulong)(tg.z * H_kv + tg.y) * N;
    device const float* k_head = K_rn + head_off * D_K;
    device const float* tk_head = tK_rn + head_off * D_K;
    device const float* x_head = X_f32 + head_off * D_V;
    device const T* beta_head = Beta + head_off;
    device const float* tbeta_head = tBeta + head_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)tg.z * N : 0);
    device float* out_head = Out_f32 + head_off * D_V;

    load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.smem_k, row_start, chunk_end, (int)D_K, tid);
    if (has_tk)
        load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(tk_head, mask_ptr, smem.smem_tk, row_start, chunk_end, (int)D_K, tid);
    load_beta_and_mask<BT_DK>(beta_head, mask_ptr, smem.beta_row, smem.mask_i, row_start, chunk_end, tid, !UPPER);
    if (!UPPER && tid < BT_DK) {{
        int g = row_start + (int)tid;
        smem.tbeta_row[tid] = (has_tb && g < chunk_end) ? tbeta_head[g] : 0.0f;
    }}
    SYNC();

    simdgroup_float8x8 acc[DV_BLK];
    #pragma unroll
    for (uint db = 0; db < DV_BLK; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int j_lo = UPPER ? row_start : chunk_start;
    const int j_hi = UPPER ? chunk_end : (row_start + 1);

    for (int col_start = j_lo; col_start < j_hi; col_start += BT_DK) {{
        load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.smem_col, col_start, chunk_end, (int)D_K, tid);
        load_beta_and_mask<BT_DK>(beta_head, mask_ptr, smem.beta_col, smem.mask_j, col_start, chunk_end, tid, UPPER);
        if (UPPER && tid < BT_DK) {{
            int g = col_start + (int)tid;
            smem.tbeta_col[tid] = (has_tb && g < chunk_end) ? tbeta_head[g] : 0.0f;
        }}
        SYNC();

        mma_f32_nt<BT_DK, DK_BLK, DK_STRIDE>(smem.smem_k, smem.smem_col, smem.smem_s, sg);
        if (has_tk)
            mma_f32_nt<BT_DK, DK_BLK, DK_STRIDE>(smem.smem_tk, smem.smem_col, smem.smem_ts, sg);
        SYNC();

        if (has_tk) {{
            load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(tk_head, mask_ptr, smem.smem_col, col_start, chunk_end, (int)D_K, tid);
            SYNC();
            for (uint jb = 0; jb < BT_DK; jb += 8u) {{
                simdgroup_float8x8 a_acc;
                simdgroup_load(a_acc, smem.smem_ts + (sg * 8u) * BT_DK + jb, BT_DK);
                #pragma unroll
                for (uint db = 0; db < DK_BLK; ++db) {{
                    simdgroup_float8x8 a_frag, b_frag;
                    simdgroup_load(a_frag, smem.smem_k + (sg * 8u) * DK_STRIDE + db * 8u, DK_STRIDE);
                    simdgroup_load(b_frag, smem.smem_col + jb * DK_STRIDE + db * 8u, DK_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a_acc, a_frag, b_frag, a_acc);
                }}
                simdgroup_store(a_acc, smem.smem_ts + (sg * 8u) * BT_DK + jb, BT_DK);
            }}
            SYNC();
        }}

        for (uint idx = tid; idx < BT_DK * BT_DK; idx += NTH_DK) {{
            uint r = idx / BT_DK, c = idx - r * BT_DK;
            int gi = row_start + (int)r, gj = col_start + (int)c;
            bool valid = (gi < chunk_end && gj < chunk_end && (UPPER ? (gj > gi) : (gi > gj)))
                && (!HAS_KEY_MASK || (smem.mask_i[r] != 0 && smem.mask_j[c] != 0));
            if (!valid) {{
                smem.smem_s[idx] = 0.0f;
                continue;
            }}
            float kern = fast::exp2(fma(smem.smem_s[idx], scale_log2, -diag_shift_log2));
            float b_val = UPPER ? smem.beta_col[c] : smem.beta_row[r];
            float tb_val = has_tb ? (UPPER ? smem.tbeta_col[c] : smem.tbeta_row[r]) : 0.0f;
            float tk_term = has_tk ? (b_val * scale * smem.smem_ts[idx]) : 0.0f;
            smem.smem_s[idx] = -(tb_val + tk_term) * kern;
        }}

        load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(x_head, mask_ptr, smem.smem_col, col_start, chunk_end, (int)D_V, tid);
        SYNC();
        mma_f32_nn_acc<BT_DK, DV_BLK, DV_STRIDE>(smem.smem_s, smem.smem_col, acc, sg);
        SYNC();
    }}

    store_sg_f32<DV_BLK, DV_STRIDE>(acc, smem.smem_col, sg);
    SYNC();

    for (uint idx = tid; idx < BT_DK * DV_PAD; idx += NTH_DK) {{
        uint r = idx / DV_PAD, d = idx - r * DV_PAD;
        int gr = row_start + (int)r;
        if (gr < chunk_end && d < D_V)
            out_head[long(gr) * D_V + d] += smem.smem_col[r * DV_STRIDE + d];
    }}
}}

kernel void lucid_jvp_rhs(
    device const float* K_rn [[buffer(0)]], device const float* tK_rn [[buffer(1)]],
    device const float* Y_f32 [[buffer(2)]], device const T* Beta [[buffer(3)]], device const float* tBeta [[buffer(4)]],
    device const uchar* key_mask [[buffer(5)]], device float* Out_f32 [[buffer(6)]],
    constant uint& N [[buffer(7)]], constant uint& D_K [[buffer(8)]], constant uint& D_V [[buffer(9)]], constant uint& H_kv [[buffer(10)]],
    constant uint& chunk_len [[buffer(11)]], constant float& scale [[buffer(12)]],
    constant float& scale_log2 [[buffer(13)]], constant float& diag_shift_log2 [[buffer(14)]], constant uint& flags [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidTlMulSmem smem;
    lucid_tl_mul_impl<false>(K_rn, tK_rn, Y_f32, Beta, tBeta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale, scale_log2, diag_shift_log2, flags, tg, tid, sg, smem);
}}

kernel void lucid_bwd2_rhs(
    device const float* K_rn [[buffer(0)]], device const float* tK_rn [[buffer(1)]],
    device const float* U_f32 [[buffer(2)]], device const T* Beta [[buffer(3)]], device const float* tBeta [[buffer(4)]],
    device const uchar* key_mask [[buffer(5)]], device float* Out_f32 [[buffer(6)]],
    constant uint& N [[buffer(7)]], constant uint& D_K [[buffer(8)]], constant uint& D_V [[buffer(9)]], constant uint& H_kv [[buffer(10)]],
    constant uint& chunk_len [[buffer(11)]], constant float& scale [[buffer(12)]],
    constant float& scale_log2 [[buffer(13)]], constant float& diag_shift_log2 [[buffer(14)]], constant uint& flags [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidTlMulSmem smem;
    lucid_tl_mul_impl<true>(K_rn, tK_rn, U_f32, Beta, tBeta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale, scale_log2, diag_shift_log2, flags, tg, tid, sg, smem);
}}

// second-order dK + dBeta_offdiag with fused 2nd-order RMSNorm VJP

kernel void lucid_bwd2_dk(
    device const float* K_rn [[buffer(0)]], device const float* inv_rms [[buffer(1)]],
    device const float* Y_f32 [[buffer(2)]], device const float* U_f32 [[buffer(3)]],
    device const float* tK_rn [[buffer(4)]], device const float* alpha_k [[buffer(5)]],
    device const float* tY_f32 [[buffer(6)]], device const float* tU_f32 [[buffer(7)]],
    device const T* Beta [[buffer(8)]], device const float* tBeta [[buffer(9)]],
    device const uchar* key_mask [[buffer(10)]],
    device T* gK_out [[buffer(11)]], device float* gBeta_out [[buffer(12)]],
    constant ulong4& dims [[buffer(13)]], constant ulong4& cfg [[buffer(14)]], constant float4& f_cfg [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N = (uint)dims.x, D_K = (uint)dims.y, D_V = (uint)dims.z, H_kv = (uint)dims.w;
    const uint chunk_len = (uint)cfg.x, flags = (uint)cfg.y;
    const float scale = f_cfg.x, scale_log2 = f_cfg.y, diag_shift_log2 = f_cfg.z;

    const bool has_tk = (flags & 1u) != 0u;
    const bool has_tb = HAS_BETA && ((flags & 2u) != 0u);
    const bool do_gk  = (flags & 4u) != 0u;
    const bool do_gb  = HAS_BETA && ((flags & 8u) != 0u);

    const uint blocks_per_chunk = (chunk_len + BT_DK - 1u) / BT_DK;
    const uint chunk_id = tg.x / blocks_per_chunk;
    const int chunk_start = int(chunk_id * chunk_len);
    const int chunk_end = min((int)N, chunk_start + (int)chunk_len);
    const int row_start = chunk_start + int((tg.x - chunk_id * blocks_per_chunk) * BT_DK);
    if (row_start >= chunk_end) return;

    const ulong head_off = (ulong)(tg.z * H_kv + tg.y) * N;
    device const float* k_head = K_rn + head_off * D_K;
    device const float* tk_head = tK_rn + head_off * D_K;
    device const float* inv_rms_head = inv_rms + head_off;
    device const float* alpha_head = alpha_k + head_off;
    device const float* y_head = Y_f32 + head_off * D_V;
    device const float* ty_head = tY_f32 + head_off * D_V;
    device const float* u_head = U_f32 + head_off * D_V;
    device const float* tu_head = tU_f32 + head_off * D_V;
    device const T* beta_head = Beta + head_off;
    device const float* tbeta_head = tBeta + head_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)tg.z * N : 0);
    device T* gk_head = gK_out + head_off * D_K;
    device float* gbeta_head = gBeta_out + head_off;

    threadgroup float smem_k[BT_DK * DK_STRIDE], smem_row[BT_DK * D_MAX_STRIDE], smem_col[BT_DK * D_MAX_STRIDE];
    threadgroup float smem_m[BT_DK * BT_DK], smem_tm[BT_DK * BT_DK], smem_s[BT_DK * BT_DK], smem_ts[BT_DK * BT_DK];
    threadgroup float beta_i[BT_DK], tbeta_i[BT_DK], beta_j[BT_DK], tbeta_j[BT_DK], smem_dbeta[BT_DK];
    threadgroup uchar mask_i[HAS_KEY_MASK ? BT_DK : 1], mask_j[HAS_KEY_MASK ? BT_DK : 1];

    load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem_k, row_start, chunk_end, (int)D_K, tid);
    load_beta_and_mask<BT_DK>(beta_head, mask_ptr, beta_i, mask_i, row_start, chunk_end, tid, true);
    if (tid < BT_DK) {{
        int g = row_start + (int)tid;
        tbeta_i[tid] = (has_tb && g < chunk_end) ? tbeta_head[g] : 0.0f;
        smem_dbeta[tid] = 0.0f;
    }}
    SYNC();

    simdgroup_float8x8 u_acc[DK_BLK], tu_acc[DK_BLK];
    #pragma unroll
    for (uint db = 0; db < DK_BLK; ++db) {{
        u_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        tu_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}

    for (int phase = 0; phase < 2; ++phase) {{
        const bool upper = (phase == 1);
        const int j_lo = upper ? row_start : chunk_start;
        const int j_hi = upper ? chunk_end : (row_start + 1);

        for (int col_start = j_lo; col_start < j_hi; col_start += BT_DK) {{
            // M = -U_row @ Y_col^T (lower) or -Y_row @ U_col^T (upper)
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? y_head : u_head, mask_ptr, smem_row, row_start, chunk_end, (int)D_V, tid);
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? u_head : y_head, mask_ptr, smem_col, col_start, chunk_end, (int)D_V, tid);
            load_beta_and_mask<BT_DK>(beta_head, mask_ptr, beta_j, mask_j, col_start, chunk_end, tid, upper);
            if (upper && tid < BT_DK) {{
                int g = col_start + (int)tid;
                tbeta_j[tid] = (has_tb && g < chunk_end) ? tbeta_head[g] : 0.0f;
            }}
            SYNC();
            mma_f32_nt<BT_DK, DV_BLK, DV_STRIDE>(smem_row, smem_col, smem_m, sg);
            SYNC();

            // tM part 1: -t_row @ col^T
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? ty_head : tu_head, mask_ptr, smem_row, row_start, chunk_end, (int)D_V, tid);
            SYNC();
            mma_f32_nt<BT_DK, DV_BLK, DV_STRIDE>(smem_row, smem_col, smem_tm, sg);
            SYNC();

            // tM part 2: -row @ t_col^T
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? y_head : u_head, mask_ptr, smem_row, row_start, chunk_end, (int)D_V, tid);
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? tu_head : ty_head, mask_ptr, smem_col, col_start, chunk_end, (int)D_V, tid);
            SYNC();
            for (uint jb = 0; jb < BT_DK; jb += 8u) {{
                simdgroup_float8x8 a_acc;
                simdgroup_load(a_acc, smem_tm + (sg * 8u) * BT_DK + jb, BT_DK);
                #pragma unroll
                for (uint db = 0; db < DV_BLK; ++db) {{
                    simdgroup_float8x8 a_frag, b_frag;
                    simdgroup_load(a_frag, smem_row + (sg * 8u) * DV_STRIDE + db * 8u, DV_STRIDE);
                    simdgroup_load(b_frag, smem_col + jb * DV_STRIDE + db * 8u, DV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a_acc, a_frag, b_frag, a_acc);
                }}
                simdgroup_store(a_acc, smem_tm + (sg * 8u) * BT_DK + jb, BT_DK);
            }}
            SYNC();

            // K_row @ K_col^T and tangent tK_row @ K_col^T + K_row @ tK_col^T
            load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem_col, col_start, chunk_end, (int)D_K, tid);
            SYNC();
            mma_f32_nt<BT_DK, DK_BLK, DK_STRIDE>(smem_k, smem_col, smem_s, sg);
            if (has_tk) {{
                load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(tk_head, mask_ptr, smem_row, row_start, chunk_end, (int)D_K, tid);
                SYNC();
                mma_f32_nt<BT_DK, DK_BLK, DK_STRIDE>(smem_row, smem_col, smem_ts, sg);
                SYNC();
                load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(tk_head, mask_ptr, smem_row, col_start, chunk_end, (int)D_K, tid);
                SYNC();
                for (uint jb = 0; jb < BT_DK; jb += 8u) {{
                    simdgroup_float8x8 a_acc;
                    simdgroup_load(a_acc, smem_ts + (sg * 8u) * BT_DK + jb, BT_DK);
                    #pragma unroll
                    for (uint db = 0; db < DK_BLK; ++db) {{
                        simdgroup_float8x8 a_frag, b_frag;
                        simdgroup_load(a_frag, smem_k + (sg * 8u) * DK_STRIDE + db * 8u, DK_STRIDE);
                        simdgroup_load(b_frag, smem_row + jb * DK_STRIDE + db * 8u, DK_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(a_acc, a_frag, b_frag, a_acc);
                    }}
                    simdgroup_store(a_acc, smem_ts + (sg * 8u) * BT_DK + jb, BT_DK);
                }}
            }}
            SYNC();

            // Compute E, tE, W1 = beta*E, W2 = tbeta*E + beta*tE
            for (uint idx = tid; idx < BT_DK * BT_DK; idx += NTH_DK) {{
                uint r = idx / BT_DK, c = idx - r * BT_DK;
                int gi = row_start + (int)r, gj = col_start + (int)c;
                bool valid = (gi < chunk_end && gj < chunk_end && (upper ? (gj > gi) : (gi > gj)))
                    && (!HAS_KEY_MASK || (mask_i[r] != 0 && mask_j[c] != 0));
                if (!valid) {{
                    smem_m[idx] = 0.0f;
                    smem_tm[idx] = 0.0f;
                    smem_s[idx] = 0.0f;
                    continue;
                }}
                float kern = fast::exp2(fma(smem_s[idx], scale_log2, -diag_shift_log2));
                float m_val = -smem_m[idx];
                float tm_val = -smem_tm[idx];
                float e_val = m_val * kern;
                float te_val = fma(m_val, has_tk ? (scale * smem_ts[idx]) : 0.0f, tm_val) * kern;

                float b_val = upper ? beta_j[c] : beta_i[r];
                float tb_val = has_tb ? (upper ? tbeta_j[c] : tbeta_i[r]) : 0.0f;

                smem_s[idx] = te_val;                      // for dBeta2
                smem_m[idx] = b_val * e_val;               // W1
                smem_tm[idx] = fma(b_val, te_val, tb_val * e_val); // W2
            }}
            SYNC();

            if (!upper && do_gb && tid < BT_DK) {{
                float row_sum = 0.0f;
                for (uint c = 0; c < BT_DK; ++c) row_sum += smem_s[tid * BT_DK + c];
                smem_dbeta[tid] += row_sum;
            }}

            if (do_gk) {{
                // smem_col still holds K_col; smem_row holds tK_col when has_tk
                mma_f32_nn_acc<BT_DK, DK_BLK, DK_STRIDE>(smem_m, smem_col, u_acc, sg);
                mma_f32_nn_acc<BT_DK, DK_BLK, DK_STRIDE>(smem_tm, smem_col, tu_acc, sg);
                if (has_tk)
                    mma_f32_nn_acc<BT_DK, DK_BLK, DK_STRIDE>(smem_m, smem_row, tu_acc, sg);
            }}
            SYNC();
        }}
    }}

    if (do_gk) {{
        store_sg_f32<DK_BLK, DK_STRIDE>(u_acc, smem_row, sg);
        store_sg_f32<DK_BLK, DK_STRIDE>(tu_acc, smem_col, sg);
        SYNC();

        const int valid_rows = min((int)BT_DK, chunk_end - row_start);
        for (int r = (int)sg; r < valid_rows; r += (NTH_DK / 32)) {{
            const int gr = row_start + r;
            const float r_inv = inv_rms_head[gr];
            const float a_val = has_tk ? alpha_head[gr] : 0.0f;
            device const float* tk_row = tk_head + long(gr) * D_K;

            float dot_uk = 0.0f, dot_tuk = 0.0f, dot_utk = 0.0f;
            for (uint d = lane; d < D_K; d += 32u) {{
                float u_d = smem_row[r * DK_STRIDE + d] * scale;
                float tu_d = smem_col[r * DK_STRIDE + d] * scale;
                float kn_d = smem_k[r * DK_STRIDE + d];
                dot_uk = fma(u_d, kn_d, dot_uk);
                dot_tuk = fma(tu_d, kn_d, dot_tuk);
                if (has_tk) dot_utk = fma(u_d, tk_row[d], dot_utk);
            }}
            const float c_val = simd_sum(dot_uk) / float(D_K);
            const float tc_val = (simd_sum(dot_tuk) + simd_sum(dot_utk)) / float(D_K);

            for (uint d = lane; d < D_K; d += 32u) {{
                float u_d = smem_row[r * DK_STRIDE + d] * scale;
                float tu_d = smem_col[r * DK_STRIDE + d] * scale;
                float kn_d = smem_k[r * DK_STRIDE + d];
                float tkn_d = has_tk ? tk_row[d] : 0.0f;
                float gk_1st = r_inv * fma(-c_val, kn_d, u_d);
                float gk_2nd = fma(-a_val, gk_1st, r_inv * (tu_d - fma(tc_val, kn_d, c_val * tkn_d)));
                gk_head[long(gr) * D_K + d] = T(gk_2nd);
            }}
        }}
    }}

    if (do_gb && (int)tid < min((int)BT_DK, chunk_end - row_start))
        gbeta_head[row_start + (int)tid] = smem_dbeta[tid];
}}
"""

@lru_cache(maxsize = 64)
def compile_lucid_ad_kernels(spec) -> LucidADKernels:
    assert divisible_by(spec.dim_k_pad, 8) and 8 <= spec.dim_k_pad <= 128
    assert divisible_by(spec.dim_v_pad, 8) and 8 <= spec.dim_v_pad <= 128

    block_t = 32 if max(spec.dim_k_pad, spec.dim_v_pad) <= 64 else 16
    solve_threads = (block_t // 8) * 32
    bwd_dk_block = 32 if max(spec.dim_k_pad, spec.dim_v_pad) <= 32 else 16
    bwd_dk_threads = (bwd_dk_block // 8) * 32

    lib = torch.mps.compile_shader(build_lucid_ad_metal_source(spec, block_t, solve_threads, bwd_dk_block, bwd_dk_threads))
    return LucidADKernels(
        lib = lib,
        block_t = block_t,
        solve_threads = solve_threads,
        bwd_dk_block = bwd_dk_block,
        bwd_dk_threads = bwd_dk_threads
    )

def _rmsnorm_jvp(k_norm: Tensor, inv_rms: Tensor, t_k: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    if not exists(t_k):
        return None, None
    dim_k = k_norm.shape[-1]
    tk_f = t_k.float()
    alpha = (inv_rms / float(dim_k)) * (tk_f * k_norm).sum(dim = -1)
    t_k_norm = (inv_rms.unsqueeze(-1) * tk_f - alpha.unsqueeze(-1) * k_norm).contiguous()
    return t_k_norm, alpha.contiguous()

def launch_mps_lucid_jvp(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    t_k: Tensor | None, t_v: Tensor | None, t_beta: Tensor | None,
    spec, scale: float, chunk_len: int
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, beta_buf = (unwrap_primal(t) for t in (k_norm, inv_rms, precond_f32, beta_buf))
        v_saved, key_mask_u8, t_k, t_v, t_beta = (unwrap_optional_primal(t) for t in (v_saved, key_mask_u8, t_k, t_v, t_beta))
        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = size(precond_f32, 'b hkv n [dv]')
        device = k_norm.device

        kernels = compile_lucid_ad_kernels(spec)
        dummy_u8, dummy_f32 = dummy_buffers(device)
        mask_buf = default(key_mask_u8, dummy_u8)
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E

        t_k_norm, alpha_k = _rmsnorm_jvp(k_norm, inv_rms, t_k)
        has_tk = exists(t_k_norm)
        has_tb = spec.has_beta and exists(t_beta)
        tb_f32 = t_beta.float().contiguous() if has_tb else dummy_f32

        rhs = torch.zeros((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        if exists(t_v):
            tv_f32 = t_v.float()
            rhs = rhs + (tv_f32 * rearrange(beta_buf.float(), 'b h n -> b h n 1') if spec.has_beta else tv_f32)
        if has_tb and exists(v_saved):
            rhs = rhs + v_saved.float() * rearrange(tb_f32, 'b h n -> b h n 1')
        rhs = rhs.contiguous()

        if has_tk or has_tb:
            flags = int(has_tk) | (int(has_tb) << 1)
            num_blocks = ceil_div(seq_len, chunk_len) * ceil_div(chunk_len, kernels.bwd_dk_block)
            kernels.lib.lucid_jvp_rhs(
                k_norm, default(t_k_norm, dummy_f32), precond_f32, beta_buf, tb_f32, mask_buf, rhs,
                seq_len, dim_k, dim_v, kv_heads, chunk_len, scale, scale_log2, diag_shift_log2, flags,
                threads = (num_blocks * kernels.bwd_dk_threads, kv_heads, batch),
                group_size = (kernels.bwd_dk_threads, 1, 1)
            )

        t_y = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        kernels.lib.lucid_tril_solve_f32_fwd(
            k_norm, rhs, beta_buf, mask_buf, t_y,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            threads = (ceil_div(seq_len, chunk_len) * kernels.solve_threads, kv_heads, batch),
            group_size = (kernels.solve_threads, 1, 1)
        )
        return t_y, t_k_norm, alpha_k

def launch_mps_lucid_hvp(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor, grad_v_tilde_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    t_k: Tensor | None, t_v: Tensor | None, t_beta: Tensor | None,
    t_y: Tensor, t_k_norm: Tensor | None, alpha_k: Tensor | None,
    spec, scale: float, chunk_len: int, v_dtype: torch.dtype, beta_dtype: torch.dtype,
    need_k: bool, need_v: bool, need_beta: bool
):
    from x_transformers.attend.mps_flash import cast_tensor

    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, t_y = (
            unwrap_primal(t) for t in (k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, t_y)
        )
        v_saved, key_mask_u8, t_k, t_v, t_beta, t_k_norm, alpha_k = (
            unwrap_optional_primal(t) for t in (v_saved, key_mask_u8, t_k, t_v, t_beta, t_k_norm, alpha_k)
        )
        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = size(precond_f32, 'b hkv n [dv]')
        device = k_norm.device

        kernels = compile_lucid_ad_kernels(spec)
        dummy_u8, dummy_f32 = dummy_buffers(device)
        mask_buf = default(key_mask_u8, dummy_u8)
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E

        has_tk = exists(t_k_norm)
        has_tb = spec.has_beta and exists(t_beta)
        tb_f32 = t_beta.float().contiguous() if has_tb else dummy_f32

        w_rhs = torch.zeros((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        if has_tk or has_tb:
            flags = int(has_tk) | (int(has_tb) << 1)
            num_blocks = ceil_div(seq_len, chunk_len) * ceil_div(chunk_len, kernels.bwd_dk_block)
            kernels.lib.lucid_bwd2_rhs(
                k_norm, default(t_k_norm, dummy_f32), grad_v_tilde_f32, beta_buf, tb_f32, mask_buf, w_rhs,
                seq_len, dim_k, dim_v, kv_heads, chunk_len, scale, scale_log2, diag_shift_log2, flags,
                threads = (num_blocks * kernels.bwd_dk_threads, kv_heads, batch),
                group_size = (kernels.bwd_dk_threads, 1, 1)
            )

        t_u = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        kernels.lib.lucid_tril_solve_f32_bwd(
            k_norm, w_rhs, beta_buf, mask_buf, t_u,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            threads = (ceil_div(seq_len, chunk_len) * kernels.solve_threads, kv_heads, batch),
            group_size = (kernels.solve_threads, 1, 1)
        )

        grad_v_out = None
        if need_v:
            gv = t_u * rearrange(beta_buf.float(), 'b h n -> b h n 1') if spec.has_beta else t_u
            if has_tb:
                gv = gv + grad_v_tilde_f32 * rearrange(tb_f32, 'b h n -> b h n 1')
            grad_v_out = cast_tensor(gv, dtype = v_dtype)

        do_gb = spec.has_beta and need_beta
        if not (need_k or do_gb):
            return None, grad_v_out, None

        gk_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = device) if need_k else k_norm.new_empty(1, dtype = v_dtype)
        gb_buf = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = device) if do_gb else dummy_f32
        dk_flags = int(has_tk) | (int(has_tb) << 1) | (int(need_k) << 2) | (int(do_gb) << 3)
        num_blocks = ceil_div(seq_len, chunk_len) * ceil_div(chunk_len, kernels.bwd_dk_block)

        kernels.lib.lucid_bwd2_dk(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
            default(t_k_norm, dummy_f32), default(alpha_k, dummy_f32), t_y, t_u,
            beta_buf, tb_f32, mask_buf, gk_buf, gb_buf,
            (seq_len, dim_k, dim_v, kv_heads),
            (chunk_len, dk_flags, 0, 0),
            (scale, scale_log2, diag_shift_log2, 0.0),
            threads = (num_blocks * kernels.bwd_dk_threads, kv_heads, batch),
            group_size = (kernels.bwd_dk_threads, 1, 1)
        )

        grad_beta_out = None
        if do_gb:
            gb_f32 = gb_buf + (t_u * v_saved.float()).sum(dim = -1)
            if exists(t_v):
                gb_f32 = gb_f32 + (grad_v_tilde_f32 * t_v.float()).sum(dim = -1)
            grad_beta_out = gb_f32.to(beta_dtype)

        return (gk_buf if need_k else None), grad_v_out, grad_beta_out
