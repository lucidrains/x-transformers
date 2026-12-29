from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F

import einx
from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import cast_tensor
from torch_einops_utils.shape import shape, size, exists, default

from x_transformers.attend.flash_utils import (
    ANTIPODAL_EPS,
    COG_MODE_NONE,
    COG_MODE_PER_HEAD,
    LOG2E,
    SCORE_MODE_ANTIPODAL_EUCLIDEAN,
    SCORE_MODE_DOT,
    SCORE_MODE_EUCLIDEAN,
    SCORE_MODE_MINKOWSKI,
    SCORE_MODE_MINKOWSKI_GEOD,
    PreparedPosEmb,
    ceil_div,
    compute_sink_hvp,
    compute_sink_mu,
    dummy_buffers,
    expand_kv_heads_gqa,
    next_pow2_ge16,
    normalize_attn_bias,
    pos_emb_buffers,
    prepare_tiled_qk_pos,
    raw_kernel_context,
    restore_grad,
    split_cog_sign_mag,
    unwrap_optional_primal,
    unwrap_primal,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# Triton-only companion module for O(N)-memory JVP and double backward (HVP)
# Kept completely separate from MPS Metal shaders.

def can_use_triton_flash_ad_kernel(config) -> bool:
    return (
        HAS_TRITON
        and (config.score.score_mode in (SCORE_MODE_DOT, SCORE_MODE_EUCLIDEAN))
        and (not config.pos.has_pope)
        and (not config.pos.has_dual_rotary)
        and (not config.pos.has_dual_pope)
        and (not config.pos.has_pos_cutoff)
    )

if HAS_TRITON:
    from x_transformers.attend.triton_flash import (
        LOG2E_C,
        RNG_HEAD_STRIDE,
        _apply_rope,
        _cog_head_flag_1d,
        _cog_sign_and_mag,
        _dropout_keep,
        _eval_qk_valid,
        _eval_rel_proj_bias,
        _k_bounds,
        _load_rel_proj_tile,
        _load_rotary_cs,
        _load_tile,
        _lpt_q_block,
        _lucid_tril_solve_kernel,
        _lucid_valid,
        _map_kv_to_q,
        _map_q_to_kv,
        _q_bounds,
        _rel_proj_overlaps,
        _store_dbias,
        _store_tile,
        _strided_offset,
        _tanh,
        select_flash_tiles,
    )

    # helpers

    @triton.jit
    def _load_t_rel_proj_tile(
        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr, w_head_base,
        q_pos, k_pos, in_bounds, overlap,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        ROWS: tl.constexpr, COLS: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_T_REL_W: tl.constexpr, HAS_T_REL_BANK: tl.constexpr,
    ):
        if HAS_REL_PROJ and (HAS_T_REL_W or HAS_T_REL_BANK):
            acc = tl.zeros([ROWS, COLS], dtype = tl.float32)
            if overlap:
                rel_dist = (q_pos + causal_offset) - k_pos
                d_ok = in_bounds & (k_pos >= prefix_kv) & (rel_dist >= 0) & (rel_dist < rel_max_dist)
                q_in = q_pos < N_q
                n_q_i64 = tl.full((), 1, dtype = tl.int64) * N_q
                max_dist_i64 = tl.full((), 1, dtype = tl.int64) * rel_max_dist
                for r in range(REL_R):
                    r_w = w_head_base + r * n_q_i64 + q_pos
                    r_b = r * max_dist_i64 + rel_dist
                    if HAS_T_REL_W:
                        tw_r = tl.load(tRelW_ptr + r_w, mask = q_in, other = 0.0)
                        b_r = tl.load(RelBank_ptr + r_b, mask = d_ok, other = 0.0)
                        acc = acc + tw_r * b_r
                    if HAS_T_REL_BANK:
                        w_r = tl.load(RelW_ptr + r_w, mask = q_in, other = 0.0)
                        tb_r = tl.load(tRelBank_ptr + r_b, mask = d_ok, other = 0.0)
                        acc = acc + w_r * tb_r
        else:
            acc = 0.0
        return acc

    @triton.jit
    def _bwd2_rel_proj_tile(
        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr,
        gRelW_ptr, gRelBank_ptr,
        du, gu, w_head_base, offs_m, m_valid, offs_n, valid,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        REL_R: tl.constexpr,
        DO_REL_W: tl.constexpr, DO_REL_BANK: tl.constexpr,
        HAS_T_REL_W: tl.constexpr, HAS_T_REL_BANK: tl.constexpr,
    ):
        rel_dist = (offs_m[:, None] + causal_offset) - offs_n[None, :]
        d_ok = valid & (offs_n[None, :] >= prefix_kv) & (rel_dist >= 0) & (rel_dist < rel_max_dist)
        n_q_i64 = tl.full((), 1, dtype = tl.int64) * N_q
        max_dist_i64 = tl.full((), 1, dtype = tl.int64) * rel_max_dist
        for r in range(REL_R):
            r_off_w = w_head_base + r * n_q_i64
            r_off_b = r * max_dist_i64
            if DO_REL_W:
                b_r = tl.load(RelBank_ptr + r_off_b + rel_dist, mask = d_ok, other = 0.0)
                acc_w = gu * b_r
                if HAS_T_REL_BANK:
                    tb_r = tl.load(tRelBank_ptr + r_off_b + rel_dist, mask = d_ok, other = 0.0)
                    acc_w = acc_w + du * tb_r
                gw_tile = tl.sum(tl.where(d_ok, acc_w, 0.0), axis = 1)
                gw_ptrs = gRelW_ptr + r_off_w + offs_m
                tl.store(gw_ptrs, tl.load(gw_ptrs, mask = m_valid, other = 0.0) + gw_tile, mask = m_valid)
            if DO_REL_BANK:
                w_r = tl.load(RelW_ptr + r_off_w + offs_m, mask = m_valid, other = 0.0)
                acc_b = gu * w_r[:, None]
                if HAS_T_REL_W:
                    tw_r = tl.load(tRelW_ptr + r_off_w + offs_m, mask = m_valid, other = 0.0)
                    acc_b = acc_b + du * tw_r[:, None]
                tl.atomic_add(gRelBank_ptr + r_off_b + rel_dist, acc_b, mask = d_ok)

    @triton.jit
    def _eval_score_and_tangent_tile(
        dot, t_dot, q_sq, k_sq, q_tq, k_tk,
        scale, softclamp, inv_softclamp,
        Bias_ptr, tBias_ptr, batch_idx, head, q_pos, k_pos, in_bounds,
        bias_sb, bias_sh, bias_sq,
        rel_b, t_rel_b,
        lse_bcast, valid, head_cog_2d,
        SCORE_MODE: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_T_BIAS: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, HAS_T_REL: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, COG_MODE: tl.constexpr,
    ):
        if SCORE_MODE == 1:
            u = (2.0 * dot - q_sq[:, None] - k_sq[None, :]) * scale
            t_u = (2.0 * (t_dot - q_tq[:, None] - k_tk[None, :])) * scale
        else:
            u = dot * scale
            t_u = t_dot * scale

        if HAS_BIAS:
            b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
            u = u + tl.load(Bias_ptr + b_offs, mask = in_bounds, other = 0.0)
            if HAS_T_BIAS:
                t_u = t_u + tl.load(tBias_ptr + b_offs, mask = in_bounds, other = 0.0)

        if HAS_REL_PROJ:
            u = u + rel_b
            if HAS_T_REL:
                t_u = t_u + t_rel_b

        if HAS_SOFTCLAMP:
            th = _tanh(u * inv_softclamp)
            s = softclamp * th
            sec2 = 1.0 - th * th
            d2 = (-2.0 * inv_softclamp) * th * sec2
        else:
            s = u
            sec2 = 1.0
            d2 = 0.0

        s_log2 = s * LOG2E_C
        cog_sign, s_mag_log2 = _cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE)
        p_mag = tl.where(valid, tl.exp2(s_mag_log2 - lse_bcast), 0.0)
        p_signed = p_mag * cog_sign if COG_MODE != 0 else p_mag
        t_s = t_u * sec2
        t_s_eff = (cog_sign * t_s) if COG_MODE != 0 else t_s
        return p_mag, p_signed, t_u, t_s_eff, sec2, d2

    # 1. Fused O(N)-memory Flash Attention JVP kernel

    @triton.jit
    def _flash_jvp_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
        tQ_ptr, tK_ptr, tV_ptr,
        tO_ptr, Mu_ptr, SinkMu_ptr,
        Mask_ptr, Bias_ptr, tBias_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr,
        CogMask_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_T_BIAS: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_SINK_MU: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        HAS_TQ: tl.constexpr, HAS_TK: tl.constexpr, HAS_TV: tl.constexpr,
        HAS_T_REL_W: tl.constexpr, HAS_T_REL_BANK: tl.constexpr,
    ):
        q_block = _lpt_q_block(tl.program_id(0), N_q, BLOCK_M, HAS_CAUSAL)
        head_q = tl.program_id(1)
        batch_idx = tl.program_id(2)
        q_start = q_block * BLOCK_M
        if q_start >= N_q:
            return

        group_size = H_q // H_kv
        head_kv = _map_q_to_kv(head_q, H_kv, group_size, GQA_MOD_LAYOUT)
        q_base = (batch_idx * H_q + head_q).to(tl.int64) * N_q
        kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
        w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        o_tile = _load_tile(O_ptr, q_base, offs_m, m_valid, offs_dv, D_V).to(tl.float32)
        lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))

        if HAS_TQ:
            tq = _load_tile(tQ_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        if HAS_ROTARY:
            q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
            q_f32 = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
            q = q_f32.to(q.dtype)
            if HAS_TQ:
                tq_f32 = _apply_rope(tq, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
                tq = tq_f32.to(q.dtype)
        else:
            q_f32 = q.to(tl.float32) if SCORE_MODE == 1 else 0.0
            tq_f32 = tq.to(tl.float32) if (SCORE_MODE == 1 and HAS_TQ) else 0.0

        q_sq = tl.sum(q_f32 * q_f32, axis = 1) if SCORE_MODE == 1 else 0.0
        q_tq = tl.sum(q_f32 * tq_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TQ) else tl.zeros([BLOCK_M], dtype = tl.float32)

        head_cog_1d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)
        head_cog_2d = head_cog_1d[:, None]

        if HAS_SINK_MU:
            mu_acc = tl.load(SinkMu_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
        else:
            mu_acc = tl.zeros([BLOCK_M], dtype = tl.float32)
        to_acc = tl.zeros([BLOCK_M, D_V_PAD], dtype = tl.float32)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BLOCK_M, BLOCK_N, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        HAS_T_REL: tl.constexpr = HAS_T_REL_W or HAS_T_REL_BANK

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k
            in_bounds = m_valid[:, None] & n_valid[None, :]

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)
            if HAS_TK:
                tk = _load_tile(tK_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            if HAS_ROTARY:
                k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
                k_f32 = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                k = k_f32.to(k.dtype)
                if HAS_TK:
                    tk_f32 = _apply_rope(tk, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                    tk = tk_f32.to(k.dtype)
            else:
                k_f32 = k.to(tl.float32) if SCORE_MODE == 1 else 0.0
                tk_f32 = tk.to(tl.float32) if (SCORE_MODE == 1 and HAS_TK) else 0.0

            k_sq = tl.sum(k_f32 * k_f32, axis = 1) if SCORE_MODE == 1 else 0.0
            k_tk = tl.sum(k_f32 * tk_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TK) else tl.zeros([BLOCK_N], dtype = tl.float32)

            dot = tl.dot(q, tl.trans(k), input_precision = 'ieee')
            t_dot = tl.zeros([BLOCK_M, BLOCK_N], dtype = tl.float32)
            if HAS_TQ:
                t_dot = t_dot + tl.dot(tq, tl.trans(k), input_precision = 'ieee')
            if HAS_TK:
                t_dot = t_dot + tl.dot(q, tl.trans(tk), input_precision = 'ieee')

            rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
            rel_b = _load_rel_proj_tile(
                RelW_ptr, RelBank_ptr, w_head_base, offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R
            )
            t_rel_b = _load_t_rel_proj_tile(
                RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr, w_head_base,
                offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N,
                HAS_REL_PROJ, REL_R, HAS_T_REL_W, HAS_T_REL_BANK
            )

            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK
            )

            p_mag, p_signed, _, t_s_eff, _, _ = _eval_score_and_tangent_tile(
                dot, t_dot, q_sq, k_sq, q_tq, k_tk,
                scale, softclamp, inv_softclamp,
                Bias_ptr, tBias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq, rel_b, t_rel_b,
                lse[:, None], valid, head_cog_2d,
                SCORE_MODE, HAS_BIAS, HAS_T_BIAS, HAS_REL_PROJ, HAS_T_REL, HAS_SOFTCLAMP, COG_MODE
            )

            mu_acc = mu_acc + tl.sum(p_mag * t_s_eff, axis = 1)

            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                p_drop = tl.where(keep, p_signed * inv_keep_prob, 0.0)
            else:
                p_drop = p_signed

            to_acc = to_acc + tl.dot((p_drop * t_s_eff).to(v.dtype), v, input_precision = 'ieee')
            if HAS_TV:
                tv = _load_tile(tV_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)
                to_acc = to_acc + tl.dot(p_drop.to(tv.dtype), tv, input_precision = 'ieee')

        to_acc = to_acc - mu_acc[:, None] * o_tile
        tl.store(Mu_ptr + q_base + offs_m, mu_acc, mask = m_valid)
        _store_tile(tO_ptr, q_base, offs_m, m_valid, offs_dv, to_acc.to(tO_ptr.dtype.element_ty), D_V)

    # 2. Fused O(N)-memory Flash Attention HVP dQ + dBias + dRelProj kernel

    @triton.jit
    def _flash_bwd2_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr,
        tQ_ptr, tK_ptr, tV_ptr,
        L_ptr, D_ptr, Mu_ptr, Tau_ptr,
        gQ_ptr, gBias_ptr, gRelW_ptr, gRelBank_ptr,
        Mask_ptr, Bias_ptr, tBias_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr,
        CogMask_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_T_BIAS: tl.constexpr,
        HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        HAS_TQ: tl.constexpr, HAS_TK: tl.constexpr, HAS_TV: tl.constexpr,
        HAS_T_REL_W: tl.constexpr, HAS_T_REL_BANK: tl.constexpr,
        DO_GQ: tl.constexpr, DO_REL_W: tl.constexpr, DO_REL_BANK: tl.constexpr,
    ):
        q_block = _lpt_q_block(tl.program_id(0), N_q, BLOCK_M, HAS_CAUSAL)
        head_q = tl.program_id(1)
        batch_idx = tl.program_id(2)
        q_start = q_block * BLOCK_M
        if q_start >= N_q:
            return

        group_size = H_q // H_kv
        head_kv = _map_q_to_kv(head_q, H_kv, group_size, GQA_MOD_LAYOUT)
        q_base = (batch_idx * H_q + head_q).to(tl.int64) * N_q
        kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
        w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
        lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
        delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
        mu = tl.load(Mu_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
        tau = tl.load(Tau_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

        if HAS_TQ:
            tq = _load_tile(tQ_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        if HAS_ROTARY:
            q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
            q_f32 = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
            q = q_f32.to(q.dtype)
            if HAS_TQ:
                tq_f32 = _apply_rope(tq, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
                tq = tq_f32.to(q.dtype)
        else:
            q_f32 = q.to(tl.float32) if SCORE_MODE == 1 else 0.0
            tq_f32 = tq.to(tl.float32) if (SCORE_MODE == 1 and HAS_TQ) else 0.0

        q_sq = tl.sum(q_f32 * q_f32, axis = 1) if SCORE_MODE == 1 else 0.0
        q_tq = tl.sum(q_f32 * tq_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TQ) else tl.zeros([BLOCK_M], dtype = tl.float32)

        gq_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
        row_du_sum = tl.zeros([BLOCK_M], dtype = tl.float32)
        row_gu_sum = tl.zeros([BLOCK_M], dtype = tl.float32)

        head_cog_1d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)
        head_cog_2d = head_cog_1d[:, None]
        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BLOCK_M, BLOCK_N, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        HAS_T_REL: tl.constexpr = HAS_T_REL_W or HAS_T_REL_BANK

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k
            in_bounds = m_valid[:, None] & n_valid[None, :]

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)
            if HAS_TK:
                tk = _load_tile(tK_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            if HAS_ROTARY:
                k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
                k_f32 = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                k = k_f32.to(k.dtype)
                if HAS_TK:
                    tk_f32 = _apply_rope(tk, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                    tk = tk_f32.to(k.dtype)
            else:
                k_f32 = k.to(tl.float32) if SCORE_MODE == 1 else 0.0
                tk_f32 = tk.to(tl.float32) if (SCORE_MODE == 1 and HAS_TK) else 0.0

            k_sq = tl.sum(k_f32 * k_f32, axis = 1) if SCORE_MODE == 1 else 0.0
            k_tk = tl.sum(k_f32 * tk_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TK) else tl.zeros([BLOCK_N], dtype = tl.float32)

            dot = tl.dot(q, tl.trans(k), input_precision = 'ieee')
            t_dot = tl.zeros([BLOCK_M, BLOCK_N], dtype = tl.float32)
            if HAS_TQ:
                t_dot = t_dot + tl.dot(tq, tl.trans(k), input_precision = 'ieee')
            if HAS_TK:
                t_dot = t_dot + tl.dot(q, tl.trans(tk), input_precision = 'ieee')

            dp = tl.dot(do, tl.trans(v), input_precision = 'ieee')
            if HAS_TV:
                tv = _load_tile(tV_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)
                tdp = tl.dot(do, tl.trans(tv), input_precision = 'ieee')
            else:
                tdp = tl.zeros([BLOCK_M, BLOCK_N], dtype = tl.float32)

            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                dp = tl.where(keep, dp * inv_keep_prob, 0.0)
                if HAS_TV:
                    tdp = tl.where(keep, tdp * inv_keep_prob, 0.0)

            rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
            rel_b = _load_rel_proj_tile(
                RelW_ptr, RelBank_ptr, w_head_base, offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R
            )
            t_rel_b = _load_t_rel_proj_tile(
                RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr, w_head_base,
                offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N,
                HAS_REL_PROJ, REL_R, HAS_T_REL_W, HAS_T_REL_BANK
            )

            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK
            )

            p_mag, p_signed, t_u, t_s_eff, sec2, d2 = _eval_score_and_tangent_tile(
                dot, t_dot, q_sq, k_sq, q_tq, k_tk,
                scale, softclamp, inv_softclamp,
                Bias_ptr, tBias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq, rel_b, t_rel_b,
                lse[:, None], valid, head_cog_2d,
                SCORE_MODE, HAS_BIAS, HAS_T_BIAS, HAS_REL_PROJ, HAS_T_REL, HAS_SOFTCLAMP, COG_MODE
            )

            p_abs = tl.abs(p_signed) if COG_MODE != 0 else p_mag
            ds = tl.where(valid, p_abs * dp - p_signed * delta[:, None], 0.0)
            tds = tl.where(valid, (t_s_eff - mu[:, None]) * ds + (p_abs * tdp - p_signed * tau[:, None]), 0.0)

            du = ds * sec2
            gu = tds * sec2 + ds * d2 * t_u

            if HAS_BIAS_GRAD:
                _store_dbias(
                    gBias_ptr, gu, batch_idx, head_q, offs_m[:, None], offs_n[None, :],
                    valid, in_bounds, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST
                )

            if HAS_REL_PROJ and (DO_REL_W or DO_REL_BANK):
                if rel_overlap:
                    _bwd2_rel_proj_tile(
                        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr,
                        gRelW_ptr, gRelBank_ptr,
                        du, gu, w_head_base, offs_m, m_valid, offs_n, valid,
                        N_q, causal_offset, prefix_kv, rel_max_dist,
                        REL_R, DO_REL_W, DO_REL_BANK, HAS_T_REL_W, HAS_T_REL_BANK
                    )

            if DO_GQ:
                gq_acc = gq_acc + tl.dot(gu.to(k.dtype), k, input_precision = 'ieee')
                if HAS_TK:
                    gq_acc = gq_acc + tl.dot(du.to(tk.dtype), tk, input_precision = 'ieee')
                if SCORE_MODE == 1:
                    row_gu_sum = row_gu_sum + tl.sum(gu, axis = 1)
                    if HAS_TQ:
                        row_du_sum = row_du_sum + tl.sum(du, axis = 1)

        if not DO_GQ:
            return

        if SCORE_MODE == 1:
            gq_base = gq_acc - row_gu_sum[:, None] * q_f32
            if HAS_TQ:
                gq_base = gq_base - row_du_sum[:, None] * tq_f32
            gq_out = gq_base * (2.0 * scale)
        else:
            gq_out = gq_acc * scale

        if HAS_ROTARY:
            gq_out = _apply_rope(gq_out, q_cos, q_sin, BLOCK_M, D_QK_PAD, True)

        _store_tile(gQ_ptr, q_base, offs_m, m_valid, offs_dk, gq_out.to(gQ_ptr.dtype.element_ty), D_QK)

    # 3. Fused O(N)-memory Flash Attention HVP dK + dV kernel (KV-parallel, zero atomics)

    @triton.jit
    def _flash_bwd2_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr,
        tQ_ptr, tK_ptr, tV_ptr,
        L_ptr, D_ptr, Mu_ptr, Tau_ptr,
        gK_ptr, gV_ptr,
        Mask_ptr, Bias_ptr, tBias_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr,
        CogMask_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_T_BIAS: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        SCORE_MODE: tl.constexpr,
        HAS_TQ: tl.constexpr, HAS_TK: tl.constexpr, HAS_TV: tl.constexpr,
        HAS_T_REL_W: tl.constexpr, HAS_T_REL_BANK: tl.constexpr,
        DO_GK: tl.constexpr, DO_GV: tl.constexpr,
    ):
        k_start = tl.program_id(0) * BLOCK_N
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)
        if k_start >= N_k:
            return

        group_size = H_q // H_kv
        kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k

        offs_n = k_start + tl.arange(0, BLOCK_N)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        n_valid = offs_n < N_k

        k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
        v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V) if DO_GK else 0.0
        if HAS_TK:
            tk = _load_tile(tK_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
        if DO_GK and HAS_TV:
            tv = _load_tile(tV_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

        if HAS_ROTARY:
            k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
            k_f32 = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
            k = k_f32.to(k.dtype)
            if HAS_TK:
                tk_f32 = _apply_rope(tk, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                tk = tk_f32.to(k.dtype)
        else:
            k_f32 = k.to(tl.float32) if SCORE_MODE == 1 else 0.0
            tk_f32 = tk.to(tl.float32) if (SCORE_MODE == 1 and HAS_TK) else 0.0

        k_sq = tl.sum(k_f32 * k_f32, axis = 1) if SCORE_MODE == 1 else 0.0
        k_tk = tl.sum(k_f32 * tk_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TK) else tl.zeros([BLOCK_N], dtype = tl.float32)

        gk_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
        gv_acc = tl.zeros([BLOCK_N, D_V_PAD], dtype = tl.float32)
        col_gu_sum = tl.zeros([BLOCK_N], dtype = tl.float32)
        col_du_sum = tl.zeros([BLOCK_N], dtype = tl.float32)

        causal_offset = N_k - N_q
        q_lo, q_hi = _q_bounds(k_start, BLOCK_N, BLOCK_M, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        HAS_T_REL: tl.constexpr = HAS_T_REL_W or HAS_T_REL_BANK

        for g in range(group_size):
            head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
            q_base = (batch_idx * H_q + head_q).to(tl.int64) * N_q
            w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q
            head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
            head_cog_1d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)
            head_cog_2d = head_cog_1d[None, :]

            for q_start in range(q_lo, q_hi, BLOCK_M):
                offs_m = q_start + tl.arange(0, BLOCK_M)
                m_valid = offs_m < N_q
                in_bounds = n_valid[:, None] & m_valid[None, :]

                q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
                do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
                lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
                delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
                mu = tl.load(Mu_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
                tau = tl.load(Tau_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

                if HAS_TQ:
                    tq = _load_tile(tQ_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
                if HAS_ROTARY:
                    q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
                    q_f32 = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
                    q = q_f32.to(q.dtype)
                    if HAS_TQ:
                        tq_f32 = _apply_rope(tq, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
                        tq = tq_f32.to(q.dtype)
                else:
                    q_f32 = q.to(tl.float32) if SCORE_MODE == 1 else 0.0
                    tq_f32 = tq.to(tl.float32) if (SCORE_MODE == 1 and HAS_TQ) else 0.0

                q_sq = tl.sum(q_f32 * q_f32, axis = 1) if SCORE_MODE == 1 else 0.0
                q_tq = tl.sum(q_f32 * tq_f32, axis = 1) if (SCORE_MODE == 1 and HAS_TQ) else tl.zeros([BLOCK_M], dtype = tl.float32)

                # Transposed shapes: [BLOCK_N, BLOCK_M]
                dot_t = tl.dot(k, tl.trans(q), input_precision = 'ieee')
                t_dot_t = tl.zeros([BLOCK_N, BLOCK_M], dtype = tl.float32)
                if HAS_TK:
                    t_dot_t = t_dot_t + tl.dot(tk, tl.trans(q), input_precision = 'ieee')
                if HAS_TQ:
                    t_dot_t = t_dot_t + tl.dot(k, tl.trans(tq), input_precision = 'ieee')

                rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
                rel_b_t = _load_rel_proj_tile(
                    RelW_ptr, RelBank_ptr, w_head_base, offs_m[None, :], offs_n[:, None], in_bounds, rel_overlap,
                    N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_N, BLOCK_M, HAS_REL_PROJ, REL_R
                )
                t_rel_b_t = _load_t_rel_proj_tile(
                    RelW_ptr, RelBank_ptr, tRelW_ptr, tRelBank_ptr, w_head_base,
                    offs_m[None, :], offs_n[:, None], in_bounds, rel_overlap,
                    N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_N, BLOCK_M,
                    HAS_REL_PROJ, REL_R, HAS_T_REL_W, HAS_T_REL_BANK
                )

                valid = _eval_qk_valid(
                    in_bounds, offs_m[None, :], offs_n[:, None], causal_offset, window_size,
                    Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK
                )

                p_mag, p_signed, t_u, t_s_eff, sec2, d2 = _eval_score_and_tangent_tile(
                    dot_t, t_dot_t, k_sq, q_sq, k_tk, q_tq,
                    scale, softclamp, inv_softclamp,
                    Bias_ptr, tBias_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds,
                    bias_sb, bias_sh, bias_sq, rel_b_t, t_rel_b_t,
                    lse[None, :], valid, head_cog_2d,
                    SCORE_MODE, HAS_BIAS, HAS_T_BIAS, HAS_REL_PROJ, HAS_T_REL, HAS_SOFTCLAMP, COG_MODE
                )

                if HAS_DROPOUT:
                    keep = _dropout_keep(head_seed, offs_m[None, :], offs_n[:, None], N_k, dropout_p)

                if DO_GV:
                    tp_signed = p_signed * (t_s_eff - mu[None, :])
                    if HAS_DROPOUT:
                        tp_signed = tl.where(keep, tp_signed * inv_keep_prob, 0.0)
                    gv_acc = gv_acc + tl.dot(tp_signed.to(do.dtype), do, input_precision = 'ieee')

                if DO_GK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision = 'ieee')
                    if HAS_TV:
                        tdp_t = tl.dot(tv, tl.trans(do), input_precision = 'ieee')
                    else:
                        tdp_t = tl.zeros([BLOCK_N, BLOCK_M], dtype = tl.float32)

                    if HAS_DROPOUT:
                        dp_t = tl.where(keep, dp_t * inv_keep_prob, 0.0)
                        if HAS_TV:
                            tdp_t = tl.where(keep, tdp_t * inv_keep_prob, 0.0)

                    p_abs = tl.abs(p_signed) if COG_MODE != 0 else p_mag
                    ds_t = tl.where(valid, p_abs * dp_t - p_signed * delta[None, :], 0.0)
                    tds_t = tl.where(valid, (t_s_eff - mu[None, :]) * ds_t + (p_abs * tdp_t - p_signed * tau[None, :]), 0.0)

                    du_t = ds_t * sec2
                    gu_t = tds_t * sec2 + ds_t * d2 * t_u

                    gk_acc = gk_acc + tl.dot(gu_t.to(q.dtype), q, input_precision = 'ieee')
                    if HAS_TQ:
                        gk_acc = gk_acc + tl.dot(du_t.to(tq.dtype), tq, input_precision = 'ieee')
                    if SCORE_MODE == 1:
                        col_gu_sum = col_gu_sum + tl.sum(gu_t, axis = 1)
                        if HAS_TK:
                            col_du_sum = col_du_sum + tl.sum(du_t, axis = 1)

        if DO_GV:
            _store_tile(gV_ptr, kv_base, offs_n, n_valid, offs_dv, gv_acc.to(gV_ptr.dtype.element_ty), D_V)

        if not DO_GK:
            return

        if SCORE_MODE == 1:
            gk_base = gk_acc - col_gu_sum[:, None] * k_f32
            if HAS_TK:
                gk_base = gk_base - col_du_sum[:, None] * tk_f32
            gk_out = gk_base * (2.0 * scale)
        else:
            gk_out = gk_acc * scale

        if HAS_ROTARY:
            gk_out = _apply_rope(gk_out, k_cos, k_sin, BLOCK_N, D_QK_PAD, True)

        _store_tile(gK_ptr, kv_base, offs_n, n_valid, offs_dk, gk_out.to(gK_ptr.dtype.element_ty), D_QK)

    # 4. Exact Philox dropout tile mask kernel (for exotic / talking-heads tiled fallback)

    @triton.jit
    def _dropout_mask_tile_kernel(
        Out_ptr,
        q_start, k_start, q_tile, k_tile, N_k, H_q,
        dropout_p, inv_keep_prob, rng_seed,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        head_q = tl.program_id(0)
        batch_idx = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        in_b = (offs_m[:, None] < q_tile) & (offs_n[None, :] < k_tile)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        keep = _dropout_keep(head_seed, (q_start + offs_m)[:, None], (k_start + offs_n)[None, :], N_k, dropout_p)
        val = tl.where(keep, inv_keep_prob, 0.0)
        base = ((batch_idx * H_q + head_q).to(tl.int64) * q_tile + offs_m[:, None]) * k_tile + offs_n[None, :]
        tl.store(Out_ptr + base, val, mask = in_b)

    # 5. Native O(N)-memory Triton LUCID AD kernels

    @triton.jit
    def _lucid_tl_mul_kernel(
        K_rn_ptr, tK_rn_ptr, X_f32_ptr, Beta_ptr, tBeta_ptr, Mask_ptr, Out_f32_ptr,
        N, H_kv, chunk_len, blocks_per_chunk,
        scale, scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr,
        BT: tl.constexpr,
        UPPER: tl.constexpr, HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        HAS_TK: tl.constexpr, HAS_TB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        chunk_id = pid // blocks_per_chunk
        block_i = pid - chunk_id * blocks_per_chunk
        chunk_start = chunk_id * chunk_len
        chunk_end = tl.minimum(N, chunk_start + chunk_len)
        row_start = chunk_start + block_i * BT
        if row_start >= chunk_end:
            return

        head_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N
        mask_base = batch_idx.to(tl.int64) * N
        offs_t = tl.arange(0, BT)
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)

        offs_r = row_start + offs_t
        r_in = offs_r < chunk_end
        r_valid = _lucid_valid(Mask_ptr, mask_base, offs_r, r_in, HAS_KEY_MASK)

        k_i = _load_tile(K_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)
        if HAS_TK:
            tk_i = _load_tile(tK_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)
        if HAS_BETA and (not UPPER):
            beta_i = tl.load(Beta_ptr + head_off + offs_r, mask = r_in, other = 1.0).to(tl.float32)
            if HAS_TB:
                tbeta_i = tl.load(tBeta_ptr + head_off + offs_r, mask = r_in, other = 0.0).to(tl.float32)

        acc = _load_tile(Out_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)

        j_lo = row_start if UPPER else chunk_start
        j_hi = chunk_end if UPPER else (row_start + BT)
        num_j = tl.cdiv(j_hi - j_lo, BT)

        for bj in range(num_j):
            col_start = j_lo + bj * BT
            offs_c = col_start + offs_t
            c_in = offs_c < chunk_end
            c_valid = _lucid_valid(Mask_ptr, mask_base, offs_c, c_in, HAS_KEY_MASK)

            k_j = _load_tile(K_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
            x_j = _load_tile(X_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)

            s = tl.dot(k_i, tl.trans(k_j), input_precision = 'ieee')
            kern = tl.exp2(s * scale_log2 - diag_shift_log2)

            if HAS_TK:
                tk_j = _load_tile(tK_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
                ts = tl.dot(tk_i, tl.trans(k_j), input_precision = 'ieee') + tl.dot(k_i, tl.trans(tk_j), input_precision = 'ieee')
            else:
                ts = 0.0

            if HAS_BETA:
                if UPPER:
                    b_val = tl.load(Beta_ptr + head_off + offs_c, mask = c_in, other = 1.0).to(tl.float32)[None, :]
                    tb_val = tl.load(tBeta_ptr + head_off + offs_c, mask = c_in, other = 0.0).to(tl.float32)[None, :] if HAS_TB else 0.0
                else:
                    b_val = beta_i[:, None]
                    tb_val = tbeta_i[:, None] if HAS_TB else 0.0
            else:
                b_val = 1.0
                tb_val = 0.0

            tri_ok = (offs_c[None, :] > offs_r[:, None]) if UPPER else (offs_r[:, None] > offs_c[None, :])
            valid = r_valid[:, None] & c_valid[None, :] & tri_ok
            w = tl.where(valid, -(tb_val + (b_val * scale * ts if HAS_TK else 0.0)) * kern, 0.0)
            acc = acc + tl.dot(w, x_j, input_precision = 'ieee')

        _store_tile(Out_f32_ptr, head_off, offs_r, r_in, offs_dv, acc, D_V)

    @triton.jit
    def _lucid_bwd2_dk_kernel(
        K_rn_ptr, InvRms_ptr, Y_f32_ptr, U_f32_ptr,
        tK_rn_ptr, Alpha_ptr, tY_f32_ptr, tU_f32_ptr,
        Beta_ptr, tBeta_ptr, Mask_ptr,
        gK_out_ptr, gBeta_out_ptr,
        N, H_kv, chunk_len, blocks_per_chunk,
        scale, scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr,
        BT: tl.constexpr,
        HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        HAS_TK: tl.constexpr, HAS_TB: tl.constexpr,
        DO_GK: tl.constexpr, DO_GB: tl.constexpr,
    ):
        pid = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        chunk_id = pid // blocks_per_chunk
        block_i = pid - chunk_id * blocks_per_chunk
        chunk_start = chunk_id * chunk_len
        chunk_end = tl.minimum(N, chunk_start + chunk_len)
        row_start = chunk_start + block_i * BT
        if row_start >= chunk_end:
            return

        head_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N
        mask_base = batch_idx.to(tl.int64) * N
        offs_t = tl.arange(0, BT)
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)

        offs_r = row_start + offs_t
        r_in = offs_r < chunk_end
        r_valid = _lucid_valid(Mask_ptr, mask_base, offs_r, r_in, HAS_KEY_MASK)

        k_i = _load_tile(K_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)
        y_i = _load_tile(Y_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
        u_i = _load_tile(U_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
        ty_i = _load_tile(tY_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
        tu_i = _load_tile(tU_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
        if HAS_TK:
            tk_i = _load_tile(tK_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)

        if HAS_BETA:
            beta_i = tl.load(Beta_ptr + head_off + offs_r, mask = r_in, other = 1.0).to(tl.float32)
            tbeta_i = tl.load(tBeta_ptr + head_off + offs_r, mask = r_in, other = 0.0).to(tl.float32) if HAS_TB else tl.zeros([BT], dtype = tl.float32)
        else:
            beta_i = tl.full([BT], 1.0, dtype = tl.float32)
            tbeta_i = tl.zeros([BT], dtype = tl.float32)

        u_acc = tl.zeros([BT, DK_PAD], dtype = tl.float32)
        tu_acc = tl.zeros([BT, DK_PAD], dtype = tl.float32)
        gb_acc = tl.zeros([BT], dtype = tl.float32)

        # Phase 0: lower triangle (j < i)
        num_lo = tl.cdiv((row_start + BT) - chunk_start, BT)
        for bj in range(num_lo):
            col_start = chunk_start + bj * BT
            offs_c = col_start + offs_t
            c_in = offs_c < chunk_end
            c_valid = _lucid_valid(Mask_ptr, mask_base, offs_c, c_in, HAS_KEY_MASK)

            k_j = _load_tile(K_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
            y_j = _load_tile(Y_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)
            ty_j = _load_tile(tY_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)

            m_val = -tl.dot(u_i, tl.trans(y_j), input_precision = 'ieee')
            tm_val = -(tl.dot(tu_i, tl.trans(y_j), input_precision = 'ieee') + tl.dot(u_i, tl.trans(ty_j), input_precision = 'ieee'))
            s = tl.dot(k_i, tl.trans(k_j), input_precision = 'ieee')
            kern = tl.exp2(s * scale_log2 - diag_shift_log2)

            if HAS_TK:
                tk_j = _load_tile(tK_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
                ts = tl.dot(tk_i, tl.trans(k_j), input_precision = 'ieee') + tl.dot(k_i, tl.trans(tk_j), input_precision = 'ieee')
            else:
                ts = 0.0

            valid = r_valid[:, None] & c_valid[None, :] & (offs_r[:, None] > offs_c[None, :])
            e_val = tl.where(valid, m_val * kern, 0.0)
            te_val = tl.where(valid, (tm_val + (m_val * scale * ts if HAS_TK else 0.0)) * kern, 0.0)

            if DO_GB:
                gb_acc = gb_acc + tl.sum(te_val, axis = 1)
            if DO_GK:
                w1 = beta_i[:, None] * e_val
                w2 = beta_i[:, None] * te_val + (tbeta_i[:, None] * e_val if HAS_TB else 0.0)
                u_acc = u_acc + tl.dot(w1, k_j, input_precision = 'ieee')
                tu_acc = tu_acc + tl.dot(w2, k_j, input_precision = 'ieee')
                if HAS_TK:
                    tu_acc = tu_acc + tl.dot(w1, tk_j, input_precision = 'ieee')

        # Phase 1: upper triangle (j > i), only needed for gK
        if DO_GK:
            num_hi = tl.cdiv(chunk_end - row_start, BT)
            for bj in range(num_hi):
                col_start = row_start + bj * BT
                offs_c = col_start + offs_t
                c_in = offs_c < chunk_end
                c_valid = _lucid_valid(Mask_ptr, mask_base, offs_c, c_in, HAS_KEY_MASK)

                k_j = _load_tile(K_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
                u_j = _load_tile(U_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)
                tu_j = _load_tile(tU_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)

                m_val = -tl.dot(y_i, tl.trans(u_j), input_precision = 'ieee')
                tm_val = -(tl.dot(ty_i, tl.trans(u_j), input_precision = 'ieee') + tl.dot(y_i, tl.trans(tu_j), input_precision = 'ieee'))
                s = tl.dot(k_i, tl.trans(k_j), input_precision = 'ieee')
                kern = tl.exp2(s * scale_log2 - diag_shift_log2)

                if HAS_TK:
                    tk_j = _load_tile(tK_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
                    ts = tl.dot(tk_i, tl.trans(k_j), input_precision = 'ieee') + tl.dot(k_i, tl.trans(tk_j), input_precision = 'ieee')
                else:
                    ts = 0.0

                if HAS_BETA:
                    b_j = tl.load(Beta_ptr + head_off + offs_c, mask = c_in, other = 1.0).to(tl.float32)[None, :]
                    tb_j = tl.load(tBeta_ptr + head_off + offs_c, mask = c_in, other = 0.0).to(tl.float32)[None, :] if HAS_TB else 0.0
                else:
                    b_j = 1.0
                    tb_j = 0.0

                valid = r_valid[:, None] & c_valid[None, :] & (offs_c[None, :] > offs_r[:, None])
                e_val = tl.where(valid, m_val * kern, 0.0)
                te_val = tl.where(valid, (tm_val + (m_val * scale * ts if HAS_TK else 0.0)) * kern, 0.0)

                w1 = b_j * e_val
                w2 = b_j * te_val + (tb_j * e_val if HAS_TB else 0.0)
                u_acc = u_acc + tl.dot(w1, k_j, input_precision = 'ieee')
                tu_acc = tu_acc + tl.dot(w2, k_j, input_precision = 'ieee')
                if HAS_TK:
                    tu_acc = tu_acc + tl.dot(w1, tk_j, input_precision = 'ieee')

            # Fused 2nd-order RMSNorm VJP
            inv_rms = tl.load(InvRms_ptr + head_off + offs_r, mask = r_in, other = 0.0)
            u_sc = u_acc * scale
            tu_sc = tu_acc * scale
            d_mask = offs_dk[None, :] < D_K
            u_sc = tl.where(d_mask, u_sc, 0.0)
            tu_sc = tl.where(d_mask, tu_sc, 0.0)

            c_val = tl.sum(u_sc * k_i, axis = 1) / D_K
            if HAS_TK:
                alpha = tl.load(Alpha_ptr + head_off + offs_r, mask = r_in, other = 0.0)
                tc_val = (tl.sum(tu_sc * k_i, axis = 1) + tl.sum(u_sc * tk_i, axis = 1)) / D_K
                gk_1st = inv_rms[:, None] * (u_sc - c_val[:, None] * k_i)
                gk_2nd = -alpha[:, None] * gk_1st + inv_rms[:, None] * (tu_sc - tc_val[:, None] * k_i - c_val[:, None] * tk_i)
            else:
                tc_val = tl.sum(tu_sc * k_i, axis = 1) / D_K
                gk_2nd = inv_rms[:, None] * (tu_sc - tc_val[:, None] * k_i)

            _store_tile(gK_out_ptr, head_off, offs_r, r_in, offs_dk, gk_2nd.to(gK_out_ptr.dtype.element_ty), D_K)

        if DO_GB:
            tl.store(gBeta_out_ptr + head_off + offs_r, gb_acc, mask = r_in)

# Host launchers for native Triton Flash AD & LUCID AD

def _prep_tangent_rel_w(t_rel_w: Tensor | None) -> Tensor | None:
    if not exists(t_rel_w):
        return None
    return rearrange(unwrap_primal(t_rel_w).float(), 'b h n r -> b h r n').contiguous()

def _prep_tangent_bias(
    t_bias: Tensor | None, batch: int, heads: int, q_len: int, k_len: int, device: torch.device
) -> Tensor | None:
    if not exists(t_bias):
        return None
    return normalize_attn_bias(unwrap_primal(t_bias), batch, heads, q_len, k_len, device)[0]

class _TritonFlashADCtx(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    bias_f32: Tensor | None
    sink_f32: Tensor | None
    tsink_raw: Tensor | None
    pos_tensors: tuple[Tensor | None, ...]
    batch: int
    heads: int
    kv_heads: int
    q_len: int
    k_len: int
    dim_v: int
    block_m: int
    block_n: int
    dummy_f32: Tensor
    tangent_ptrs: tuple[Tensor, Tensor, Tensor]
    aux_ptrs: tuple[Tensor, ...]
    dims_rt: tuple
    shared_kw: dict

def _prep_triton_flash_ad_inputs(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_f32: Tensor | None,
    cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_bias: Tensor | None, t_sink: Tensor | None,
    t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    config, rng_seed: int
) -> _TritonFlashADCtx:
    q, k, v = (unwrap_primal(t).contiguous() for t in (q, k, v))
    mask_u8, bias_f32, sink_f32, cog_u8 = (unwrap_optional_primal(t) for t in (mask_u8, bias_f32, sink_f32, cog_u8))
    pos_tensors = tuple(unwrap_optional_primal(t) for t in pos_tensors)

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
    device = q.device
    dummy_u8, dummy_f32 = dummy_buffers(device)

    tq_raw = unwrap_primal(t_q).contiguous().to(q.dtype) if exists(t_q) else None
    tk_raw = unwrap_primal(t_k).contiguous().to(k.dtype) if exists(t_k) else None
    tv_raw = unwrap_primal(t_v).contiguous().to(v.dtype) if exists(t_v) else None
    tbias_f32 = _prep_tangent_bias(t_bias, batch, heads, q_len, k_len, device) if exists(bias_f32) else None
    tsink_raw = unwrap_optional_primal(t_sink)
    trw_f32 = _prep_tangent_rel_w(t_rel_w) if config.pos.has_rel_proj else None
    trb_f32 = unwrap_primal(t_rel_bank).float().contiguous() if (config.pos.has_rel_proj and exists(t_rel_bank)) else None

    dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
    block_m, block_n, num_warps, num_stages = select_flash_tiles(dim_qk_pad, dim_v_pad, q.dtype, False)
    block_m, block_n = min(block_m, 32), min(block_n, 32)
    ad_stages = 1 if max(dim_qk_pad, dim_v_pad) > 128 else num_stages
    pos_ptrs = pos_emb_buffers(pos_tensors, dummy_f32)

    tangent_ptrs = (default(tq_raw, dummy_f32), default(tk_raw, dummy_f32), default(tv_raw, dummy_f32))
    aux_ptrs = (
        default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(tbias_f32, dummy_f32),
        *pos_ptrs[:6], default(trw_f32, dummy_f32), default(trb_f32, dummy_f32),
        default(cog_u8, dummy_u8),
    )
    dims_rt = (q_len, k_len, heads, kv_heads, *config.runtime_args(rng_seed), *config.pos_runtime_args())
    shared_kw = dict(
        D_QK = dim_qk, D_V = dim_v, D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
        BLOCK_M = block_m, BLOCK_N = block_n,
        HAS_T_BIAS = exists(tbias_f32),
        HAS_ROTARY = config.pos.has_rotary,
        HAS_REL_PROJ = config.pos.has_rel_proj,
        REL_R = max(1, config.pos.rel_r),
        SCORE_MODE = config.score.score_mode,
        HAS_TQ = exists(tq_raw), HAS_TK = exists(tk_raw), HAS_TV = exists(tv_raw),
        HAS_T_REL_W = exists(trw_f32), HAS_T_REL_BANK = exists(trb_f32),
        **config.kernel_flags(exists(mask_u8), exists(bias_f32)),
        num_warps = num_warps, num_stages = ad_stages
    )
    return _TritonFlashADCtx(
        q, k, v, bias_f32, sink_f32, tsink_raw, pos_tensors,
        batch, heads, kv_heads, q_len, k_len, dim_v, block_m, block_n,
        dummy_f32, tangent_ptrs, aux_ptrs, dims_rt, shared_kw
    )

def launch_triton_flash_jvp(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_f32: Tensor | None,
    cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_bias: Tensor | None, t_sink: Tensor | None,
    t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    config, rng_seed: int, sink_per_query: bool
) -> tuple[Tensor, Tensor]:
    with raw_kernel_context():
        out, lse = unwrap_primal(out).contiguous(), unwrap_primal(lse).contiguous()
        p = _prep_triton_flash_ad_inputs(
            q, k, v, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors,
            t_q, t_k, t_v, t_bias, t_sink, t_rel_w, t_rel_bank, config, rng_seed
        )

        sink_mu = compute_sink_mu(
            p.sink_f32, p.tsink_raw, lse, sink_per_query, config.cog.cog_mode, config.cog.mask_bool
        ) if (exists(p.sink_f32) and exists(p.tsink_raw)) else None
        if exists(sink_mu):
            sink_mu = sink_mu.contiguous()

        t_out = torch.empty((p.batch, p.heads, p.q_len, p.dim_v), dtype = p.q.dtype, device = p.q.device)
        mu_vec = torch.empty((p.batch, p.heads, p.q_len), dtype = torch.float32, device = p.q.device)

        _flash_jvp_kernel[(ceil_div(p.q_len, p.block_m), p.heads, p.batch)](
            p.q, p.k, p.v, out, lse, *p.tangent_ptrs,
            t_out, mu_vec, default(sink_mu, p.dummy_f32),
            *p.aux_ptrs, *p.dims_rt,
            HAS_SINK_MU = exists(sink_mu),
            **p.shared_kw
        )
        return t_out, mu_vec

def launch_triton_flash_hvp(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor, grad_out: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_f32: Tensor | None,
    cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    t_q: Tensor | None, t_k: Tensor | None, t_v: Tensor | None,
    t_bias: Tensor | None, t_sink: Tensor | None,
    t_rel_w: Tensor | None, t_rel_bank: Tensor | None,
    t_out: Tensor, mu_vec: Tensor,
    config, rng_seed: int, sink_per_query: bool, sink_dtype: torch.dtype | None,
    need_flags: tuple[bool, bool, bool, bool, bool, bool, bool]
) -> tuple[Tensor | None, ...]:
    with raw_kernel_context():
        out, lse, grad_out, t_out, mu_vec = (
            unwrap_primal(t).contiguous() for t in (out, lse, grad_out, t_out, mu_vec)
        )
        p = _prep_triton_flash_ad_inputs(
            q, k, v, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors,
            t_q, t_k, t_v, t_bias, t_sink, t_rel_w, t_rel_bank, config, rng_seed
        )
        grad_out = grad_out.to(p.q.dtype)

        delta_vec = (out.float() * grad_out.float()).sum(dim = -1).contiguous()
        tau_vec = (t_out.float() * grad_out.float()).sum(dim = -1).contiguous()

        need_q, need_k, need_v, need_bias_in, need_sink_in, need_rw_in, need_rb_in = need_flags
        need_bias = exists(p.bias_f32) and need_bias_in
        need_sink = exists(p.sink_f32) and need_sink_in
        need_rw = config.pos.has_rel_proj and need_rw_in
        need_rb = config.pos.has_rel_proj and need_rb_in

        grad_q = grad_k = grad_v = grad_bias = grad_sink = grad_rel_w = grad_rel_bank = None

        if need_q or need_bias or need_rw or need_rb:
            gq_buf = torch.empty_like(p.q) if need_q else p.dummy_f32
            gbias_f32 = torch.zeros_like(p.bias_f32) if need_bias else p.dummy_f32
            grw_f32 = torch.zeros_like(p.pos_tensors[4]) if need_rw else p.dummy_f32
            grb_f32 = torch.zeros_like(p.pos_tensors[5]) if need_rb else p.dummy_f32

            _flash_bwd2_dq_kernel[(ceil_div(p.q_len, p.block_m), p.heads, p.batch)](
                p.q, p.k, p.v, grad_out, *p.tangent_ptrs,
                lse, delta_vec, mu_vec, tau_vec,
                gq_buf, gbias_f32, grw_f32, grb_f32,
                *p.aux_ptrs, *p.dims_rt,
                HAS_BIAS_GRAD = need_bias, BIAS_IS_BROADCAST = config.bias_is_broadcast,
                DO_GQ = need_q, DO_REL_W = need_rw, DO_REL_BANK = need_rb,
                **p.shared_kw
            )

            grad_q = gq_buf if need_q else None
            grad_bias = restore_grad(gbias_f32, config.bias_meta) if need_bias else None
            grad_rel_w = restore_grad(rearrange(grw_f32, 'b h r n -> b h n r'), config.pos.rel_w_meta) if need_rw else None
            grad_rel_bank = restore_grad(grb_f32, config.pos.rel_bank_meta) if need_rb else None

        if need_k or need_v:
            gk_buf = torch.empty_like(p.k) if need_k else p.dummy_f32
            gv_buf = torch.empty_like(p.v) if need_v else p.dummy_f32

            _flash_bwd2_dkv_kernel[(ceil_div(p.k_len, p.block_n), p.kv_heads, p.batch)](
                p.q, p.k, p.v, grad_out, *p.tangent_ptrs,
                lse, delta_vec, mu_vec, tau_vec,
                gk_buf, gv_buf,
                *p.aux_ptrs, *p.dims_rt,
                DO_GK = need_k, DO_GV = need_v,
                **p.shared_kw
            )

            grad_k = gk_buf if need_k else None
            grad_v = gv_buf if need_v else None

        if need_sink:
            grad_sink = compute_sink_hvp(
                p.sink_f32, p.tsink_raw, lse, mu_vec, delta_vec, tau_vec,
                sink_per_query, sink_dtype, config.cog.cog_mode, config.cog.mask_bool
            )

        return grad_q, grad_k, grad_v, grad_bias, grad_sink, grad_rel_w, grad_rel_bank

# Host launchers for native Triton LUCID AD

def _triton_rmsnorm_jvp(k_norm: Tensor, inv_rms: Tensor, t_k: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    if not exists(t_k):
        return None, None
    tk_f32 = t_k.float()
    alpha_k = (inv_rms / float(k_norm.shape[-1])) * (tk_f32 * k_norm).sum(dim = -1)
    t_k_norm = rearrange(inv_rms, 'b h n -> b h n 1') * tk_f32 - rearrange(alpha_k, 'b h n -> b h n 1') * k_norm
    return t_k_norm.contiguous(), alpha_k.contiguous()

def launch_triton_lucid_jvp(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    t_k: Tensor | None, t_v: Tensor | None, t_beta: Tensor | None,
    has_beta: bool, scale: float, chunk_len: int
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, beta_buf = (unwrap_primal(t).contiguous() for t in (k_norm, inv_rms, precond_f32, beta_buf))
        v_saved, key_mask_u8 = unwrap_optional_primal(v_saved), unwrap_optional_primal(key_mask_u8)
        t_k, t_v, t_beta = (unwrap_optional_primal(t) for t in (t_k, t_v, t_beta))

        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = precond_f32.shape[-1]
        device = k_norm.device
        dummy_u8, dummy_f32 = dummy_buffers(device)
        mask_buf, has_key_mask = default(key_mask_u8, dummy_u8), exists(key_mask_u8)
        bt = 16
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E
        lucid_kw = dict(
            D_K = dim_k, D_V = dim_v, DK_PAD = next_pow2_ge16(dim_k), DV_PAD = next_pow2_ge16(dim_v), BT = bt,
            UPPER = False, HAS_BETA = has_beta, HAS_KEY_MASK = has_key_mask, num_warps = 4, num_stages = 1
        )

        # 1. RMSNorm JVP: t_k_norm = r * t_k - alpha * k_norm, alpha = (r / D) * <t_k, k_norm>
        t_k_norm, alpha_k = _triton_rmsnorm_jvp(k_norm, inv_rms, t_k)
        t_beta_f32 = t_beta.float().contiguous() if (has_beta and exists(t_beta)) else None

        # 2. Build RHS: t_R = beta * t_v + t_beta * v (masked)
        rhs = torch.zeros((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        if exists(t_v):
            tv_f32 = t_v.float()
            rhs = rhs + (tv_f32 * rearrange(beta_buf, 'b h n -> b h n 1') if has_beta else tv_f32)
        if exists(t_beta_f32):
            rhs = rhs + rearrange(t_beta_f32, 'b h n -> b h n 1') * v_saved.float()
        if has_key_mask:
            rhs = rhs * rearrange(key_mask_u8.float(), 'b n -> b 1 n 1')
        rhs = rhs.contiguous()

        # 3. Subtract (t_L) @ Y
        if exists(t_k_norm) or exists(t_beta_f32):
            blocks_per_chunk = ceil_div(chunk_len, bt)
            _lucid_tl_mul_kernel[(ceil_div(seq_len, chunk_len) * blocks_per_chunk, kv_heads, batch)](
                k_norm, default(t_k_norm, dummy_f32), precond_f32, beta_buf, default(t_beta_f32, dummy_f32), mask_buf, rhs,
                seq_len, kv_heads, chunk_len, blocks_per_chunk, scale, scale_log2, diag_shift_log2,
                HAS_TK = exists(t_k_norm), HAS_TB = exists(t_beta_f32), **lucid_kw
            )

        # 4. Solve L @ t_Y = rhs (SCALE_RHS = False)
        t_y = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        _lucid_tril_solve_kernel[(ceil_div(seq_len, chunk_len), kv_heads, batch)](
            k_norm, rhs, beta_buf, mask_buf, t_y,
            seq_len, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            SCALE_RHS = False, **lucid_kw
        )
        return t_y, t_k_norm, alpha_k

def launch_triton_lucid_hvp(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor, grad_v_tilde_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    t_k: Tensor | None, t_v: Tensor | None, t_beta: Tensor | None,
    t_y_f32: Tensor, t_k_norm: Tensor | None, alpha_k: Tensor | None,
    has_beta: bool, scale: float, chunk_len: int,
    v_dtype: torch.dtype, beta_dtype: torch.dtype,
    need_k: bool, need_v: bool, need_beta: bool
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, t_y_f32 = (
            unwrap_primal(t).contiguous() for t in (k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, t_y_f32)
        )
        v_saved, key_mask_u8 = unwrap_optional_primal(v_saved), unwrap_optional_primal(key_mask_u8)
        t_k, t_v, t_beta = (unwrap_optional_primal(t) for t in (t_k, t_v, t_beta))
        t_k_norm, alpha_k = unwrap_optional_primal(t_k_norm), unwrap_optional_primal(alpha_k)

        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = precond_f32.shape[-1]
        device = k_norm.device
        dummy_u8, dummy_f32 = dummy_buffers(device)
        mask_buf, has_key_mask = default(key_mask_u8, dummy_u8), exists(key_mask_u8)
        bt = 16
        blocks_per_chunk = ceil_div(chunk_len, bt)
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E
        t_beta_f32 = t_beta.float().contiguous() if (has_beta and exists(t_beta)) else None
        lucid_kw = dict(
            D_K = dim_k, D_V = dim_v, DK_PAD = next_pow2_ge16(dim_k), DV_PAD = next_pow2_ge16(dim_v), BT = bt,
            HAS_BETA = has_beta, HAS_KEY_MASK = has_key_mask, num_warps = 4, num_stages = 1
        )

        # 1. Solve L^T @ t_U = -(t_L)^T @ U
        t_u = torch.zeros((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = device)
        if exists(t_k_norm) or exists(t_beta_f32):
            rhs_u = torch.zeros_like(t_u)
            _lucid_tl_mul_kernel[(ceil_div(seq_len, chunk_len) * blocks_per_chunk, kv_heads, batch)](
                k_norm, default(t_k_norm, dummy_f32), grad_v_tilde_f32, beta_buf, default(t_beta_f32, dummy_f32), mask_buf, rhs_u,
                seq_len, kv_heads, chunk_len, blocks_per_chunk, scale, scale_log2, diag_shift_log2,
                UPPER = True, HAS_TK = exists(t_k_norm), HAS_TB = exists(t_beta_f32), **lucid_kw
            )
            _lucid_tril_solve_kernel[(ceil_div(seq_len, chunk_len), kv_heads, batch)](
                k_norm, rhs_u, beta_buf, mask_buf, t_u,
                seq_len, kv_heads, chunk_len, scale_log2, diag_shift_log2,
                UPPER = True, SCALE_RHS = False, **lucid_kw
            )

        # 2. g_V = beta * t_U + t_beta * U
        grad_v = None
        if need_v:
            gv_f32 = (t_u * rearrange(beta_buf, 'b h n -> b h n 1')) if has_beta else t_u
            if exists(t_beta_f32):
                gv_f32 = gv_f32 + rearrange(t_beta_f32, 'b h n -> b h n 1') * grad_v_tilde_f32
            grad_v = cast_tensor(gv_f32, dtype = v_dtype)

        do_beta = has_beta and need_beta
        if not (need_k or do_beta):
            return None, grad_v, None

        # 3. 2nd-order g_K + g_Beta_offdiag
        gk_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = device) if need_k else dummy_f32
        gb_buf = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = device) if do_beta else dummy_f32

        _lucid_bwd2_dk_kernel[(ceil_div(seq_len, chunk_len) * blocks_per_chunk, kv_heads, batch)](
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
            default(t_k_norm, dummy_f32), default(alpha_k, dummy_f32), t_y_f32, t_u,
            beta_buf, default(t_beta_f32, dummy_f32), mask_buf,
            gk_buf, gb_buf,
            seq_len, kv_heads, chunk_len, blocks_per_chunk, scale, scale_log2, diag_shift_log2,
            HAS_TK = exists(t_k_norm), HAS_TB = exists(t_beta_f32),
            DO_GK = need_k, DO_GB = do_beta, **lucid_kw
        )

        grad_beta = None
        if do_beta:
            gb_total = gb_buf + (t_u * v_saved.float()).sum(dim = -1)
            if exists(t_v):
                gb_total = gb_total + (grad_v_tilde_f32 * t_v.float()).sum(dim = -1)
            grad_beta = gb_total.to(beta_dtype)

        return (gk_buf if need_k else None), grad_v, grad_beta

# Triton-local O(N)-memory tiled differentiable PyTorch helpers for exotic modes (PoPE/Minkowski/Antipodal)
# and Talking Heads (with exact Philox dropout mask matching Triton forward!)

def _triton_dropout_tile(
    batch: int, heads: int, q_start: int, q_end: int, k_start: int, k_end: int,
    k_len: int, dropout_p: float, rng_seed: int, device: torch.device
) -> Tensor:
    q_tile = q_end - q_start
    k_tile = k_end - k_start
    inv_keep = 1.0 / (1.0 - dropout_p)
    with raw_kernel_context():
        out = torch.empty((batch, heads, q_tile, k_tile), dtype = torch.float32, device = device)
        bm = next_pow2_ge16(q_tile)
        bn = next_pow2_ge16(k_tile)
        _dropout_mask_tile_kernel[(heads, batch)](
            out, q_start, k_start, q_tile, k_tile, k_len, heads,
            float(dropout_p), float(inv_keep), int(rng_seed),
            BLOCK_M = bm, BLOCK_N = bn, num_warps = 4
        )
        return out

def _triton_eval_raw_score(q_c: Tensor, k_c: Tensor, score_mode: int, curv_val: Tensor | float) -> Tensor:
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

def _triton_bias_4d(attn_bias: Tensor | None) -> Tensor | None:
    if not exists(attn_bias):
        return None
    bf = attn_bias.float()
    if bf.ndim == 2:
        return rearrange(bf, 'i j -> 1 1 i j')
    if bf.ndim == 3:
        return rearrange(bf, 'h i j -> 1 h i j')
    return bf

def _triton_tile_mask(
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

def _triton_prep_sink_eff(sink_logits: Tensor | None, has_cog: bool, cog_mask_4d: Tensor | None) -> Tensor | None:
    if not exists(sink_logits):
        return None
    sf = sink_logits.float()
    s4 = rearrange(sf, 'h -> 1 h 1 1') if sf.ndim == 1 else rearrange(sf, 'b h i -> b h i 1')
    return split_cog_sign_mag(s4, cog_mask_4d)[1] if has_cog else s4

def _triton_online_softmax_init(
    sink_eff: Tensor | None, q_start: int, q_end: int, batch: int, heads: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    ql = q_end - q_start
    if exists(sink_eff):
        s_slice = sink_eff[:, :, q_start:q_end] if sink_eff.shape[2] > 1 else sink_eff.expand(batch, heads, ql, 1)
        with raw_kernel_context():
            m_val = unwrap_primal(s_slice).clone()
        return m_val, torch.exp(s_slice - m_val)
    m_val = torch.full((batch, heads, ql, 1), float('-inf'), device = device, dtype = torch.float32)
    l_val = torch.zeros((batch, heads, ql, 1), device = device, dtype = torch.float32)
    return m_val, l_val

def _triton_online_softmax_step(
    sim_mag: Tensor, valid: Tensor | None, m_val: Tensor, l_val: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
    return new_m, l_val * alpha + p.sum(dim = -1, keepdim = True), p, alpha

def triton_flash_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    attn_bias: Tensor | None, sink_logits: Tensor | None, pope_bias: Tensor | None, pope_inter_bias: Tensor | None,
    rel_w: Tensor | None, rel_bank: Tensor | None, curv_in: Tensor | None,
    mask_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    config, rng_seed: int,
    q_bucket: int = 64, k_bucket: int = 64
) -> Tensor:
    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    tiled = prepare_tiled_qk_pos(q, k, pope_bias, pope_inter_bias, config.pos, pos_tensors, heads, config.gqa_mod_layout)
    v_f = expand_kv_heads_gqa(v.float(), heads, config.gqa_mod_layout)
    bias_4d = _triton_bias_4d(attn_bias)

    curv_val = curv_in if exists(curv_in) else config.score.curv_scalar
    has_cog = config.cog.cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(config.cog.mask_bool, 'h -> 1 h 1 1') if config.cog.cog_mode == COG_MODE_PER_HEAD else None
    sink_eff = _triton_prep_sink_eff(sink_logits, has_cog, cog_mask_4d)

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        qc = tiled.q_f[:, :, q_start:q_end] if not tiled.is_dual else None
        ql = q_end - q_start
        m_val, l_val = _triton_online_softmax_init(sink_eff, q_start, q_end, batch, heads, device)
        acc = torch.zeros((batch, heads, ql, dim_v), device = device, dtype = torch.float32)

        k_lo = max(0, q_start + causal_offset - config.window_size + 1) if config.window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if config.causal else k_len

        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            vc = v_f[:, :, k_start:k_end]

            if tiled.is_dual:
                sim_intra = _triton_eval_raw_score(tiled.q_intra[:, :, q_start:q_end], tiled.k_intra[:, :, k_start:k_end], config.score.score_mode, curv_val)
                sim_inter = _triton_eval_raw_score(tiled.q_inter[:, :, q_start:q_end], tiled.k_inter[:, :, k_start:k_end], config.score.score_mode, curv_val)
                q_spans, k_spans = tiled.q_span_ids[:, q_start:q_end], tiled.k_span_ids[:, k_start:k_end]
                same_span = einx.equal('b i, b j -> b 1 i j', q_spans, k_spans) & rearrange(q_spans >= 0, 'b i -> b 1 i 1')
                sim = torch.where(same_span, sim_intra, sim_inter) * config.scale
            else:
                sim = _triton_eval_raw_score(qc, tiled.k_f[:, :, k_start:k_end], config.score.score_mode, curv_val) * config.scale

            if config.pos.has_qk_pos_cutoff or (config.pos.has_rel_proj and exists(rel_w) and exists(rel_bank)):
                q_idx = torch.arange(q_start, q_end, device = device)
                k_idx = torch.arange(k_start, k_end, device = device)
                rel_dist = einx.subtract('i, j -> i j', q_idx + causal_offset, k_idx)

            if config.pos.has_qk_pos_cutoff:
                in_pos_window = rearrange(rel_dist <= config.pos.pos_max_past, 'i j -> 1 1 i j')
                sim_tail = _triton_eval_raw_score(tiled.q_tail[:, :, q_start:q_end], tiled.k_tail[:, :, k_start:k_end], config.score.score_mode, curv_val) * config.scale
                sim = torch.where(in_pos_window, sim, sim_tail)

            if exists(bias_4d):
                q_sl = slice(q_start, q_end) if size(bias_4d, 'b h [i] j') > 1 else slice(None)
                sim = sim + bias_4d[:, :, q_sl, k_start:k_end]

            if config.pos.has_rel_proj and exists(rel_w) and exists(rel_bank):
                rel_valid = (rearrange(k_idx, 'j -> 1 j') >= config.pos.prefix_kv) & (rel_dist >= 0) & (rel_dist < config.pos.rel_max_dist)
                if config.pos.has_pos_cutoff:
                    rel_valid = rel_valid & (rel_dist <= config.pos.pos_max_past)
                curves = einsum(rel_w[:, :, q_start:q_end].float(), rel_bank.float(), 'b h i r, r d -> b h i d')
                dist_idx = repeat(rel_dist.clamp(0, config.pos.rel_max_dist - 1), 'i j -> b h i j', b = batch, h = heads)
                sim = sim + curves.gather(-1, dist_idx).masked_fill(rearrange(~rel_valid, 'i j -> 1 1 i j'), 0.0)

            if config.softclamp_value > 0.:
                sim = torch.tanh(sim / config.softclamp_value) * config.softclamp_value

            sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
            valid = _triton_tile_mask(q_start, q_end, k_start, k_end, q_len, k_len, config.causal, config.window_size, mask_u8, config.is_full_mask, device)
            m_val, l_val, p, alpha = _triton_online_softmax_step(sim_mag, valid, m_val, l_val)

            p_eff = (p * sim_sign) if has_cog else p
            if config.dropout_p > 0.:
                p_eff = p_eff * _triton_dropout_tile(batch, heads, q_start, q_end, k_start, k_end, k_len, config.dropout_p, rng_seed, device)
            acc = acc * alpha + einsum(p_eff, vc, 'b h i j, b h j d -> b h i d')

        l_safe = torch.where(l_val == 0.0, 1.0, l_val)
        out_chunks.append((acc / l_safe).to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

def triton_talking_heads_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    attn_bias: Tensor | None, sink_logits: Tensor | None,
    pre_w: Tensor | None, post_w: Tensor | None, ps_w: Tensor | None, curv_in: Tensor | None,
    mask_u8: Tensor | None, config, rng_seed: int,
    q_bucket: int = 32, k_bucket: int = 64
) -> Tensor:
    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    q_f = q.float()
    k_f = expand_kv_heads_gqa(k.float(), heads, config.gqa_mod_layout)
    v_f = expand_kv_heads_gqa(v.float(), heads, config.gqa_mod_layout)
    bias_4d = _triton_bias_4d(attn_bias)

    curv_val = curv_in if exists(curv_in) else config.score.curv_scalar
    has_cog = config.cog.cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(config.cog.mask_bool, 'h -> 1 h 1 1') if config.cog.cog_mode == COG_MODE_PER_HEAD else None
    sink_eff = _triton_prep_sink_eff(sink_logits, has_cog, cog_mask_4d)

    def norm_w(w: Tensor | None) -> Tensor | None:
        if not exists(w):
            return None
        return (rearrange(w, 'h1 h2 1 1 -> h1 h2') if w.ndim == 4 else w).float()

    pre_m, post_m, ps_m = norm_w(pre_w), norm_w(post_w), norm_w(ps_w)

    def score_tile(qc: Tensor, kc: Tensor, q_start: int, q_end: int, k_start: int, k_end: int):
        raw_sim = _triton_eval_raw_score(qc, kc, config.score.score_mode, curv_val) * config.scale
        ps_scale = einsum(raw_sim, ps_m, 'b h i j, o h -> b o i j') if exists(ps_m) else None
        sim = einsum(raw_sim, pre_m, 'b h i j, o h -> b o i j') if exists(pre_m) else raw_sim
        if exists(bias_4d):
            q_sl = slice(q_start, q_end) if bias_4d.shape[2] > 1 else slice(None)
            sim = sim + bias_4d[:, :, q_sl, k_start:k_end]
        if config.softclamp_value > 0.:
            sim = torch.tanh(sim / config.softclamp_value) * config.softclamp_value
        sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
        return sim_mag, sim_sign, ps_scale

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        qc, ql = q_f[:, :, q_start:q_end], q_end - q_start
        k_lo = max(0, q_start + causal_offset - config.window_size + 1) if config.window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if config.causal else k_len

        # Pass 1: exact LSE
        m_val, l_val = _triton_online_softmax_init(sink_eff, q_start, q_end, batch, heads, device)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            sim_mag, _, _ = score_tile(qc, k_f[:, :, k_start:k_end], q_start, q_end, k_start, k_end)
            valid = _triton_tile_mask(q_start, q_end, k_start, k_end, q_len, k_len, config.causal, config.window_size, mask_u8, config.is_full_mask, device)
            m_val, l_val, _, _ = _triton_online_softmax_step(sim_mag, valid, m_val, l_val)

        empty = l_val == 0.0
        lse = m_val + torch.where(empty, 0.0, torch.where(empty, 1.0, l_val).log())
        lse_safe = torch.where(torch.isneginf(lse), 0.0, lse)

        # Pass 2: post-softmax head mixing + dropout + V accumulation
        acc = torch.zeros((batch, heads, ql, dim_v), device = device, dtype = torch.float32)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            sim_mag, sim_sign, ps_scale = score_tile(qc, k_f[:, :, k_start:k_end], q_start, q_end, k_start, k_end)
            valid = _triton_tile_mask(q_start, q_end, k_start, k_end, q_len, k_len, config.causal, config.window_size, mask_u8, config.is_full_mask, device)
            if exists(valid):
                sim_mag = sim_mag.masked_fill(~valid, float('-inf'))

            p = torch.exp(sim_mag - lse_safe)
            if exists(valid):
                p = p.masked_fill(~valid, 0.0)
            if has_cog:
                p = p * sim_sign
            if config.dropout_p > 0.:
                p = p * _triton_dropout_tile(batch, heads, q_start, q_end, k_start, k_end, k_len, config.dropout_p, rng_seed, device)
            if exists(post_m):
                p = einsum(p, post_m, 'b h i j, o h -> b o i j')
            if exists(ps_scale):
                p = p * ps_scale
            acc = acc + einsum(p, v_f[:, :, k_start:k_end], 'b h i j, b h j d -> b h i d')

        out_chunks.append(acc.to(out_dtype))

    return torch.cat(out_chunks, dim = -2)
