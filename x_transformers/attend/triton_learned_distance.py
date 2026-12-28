from __future__ import annotations

import os

import torch
from torch import Tensor

from einops import einsum, rearrange, repeat
from torch_einops_utils.shape import shape, exists, default

from x_transformers.attend.flash_utils import (
    COG_MODE_NONE,
    COG_MODE_PER_HEAD,
    CogSignedSpec,
    FusableMLPSpec,
    LOG2E,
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
    next_pow2_ge16,
    normalize_attn_bias,
    normalize_flash_mask,
    normalize_sink,
    pack_mlp_rest,
    prepare_cog_signed,
    prepare_pos_emb,
    project_qk_layer1,
    raw_kernel_context,
    restore_grad,
    split_cog_sign_mag,
    unwrap_optional_primal,
    unwrap_primal,
    validate_flash_qkv,
    zero_output_with_grad,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# fused learned distance kernels (triton)

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

def is_triton_interpret() -> bool:
    return os.environ.get('TRITON_INTERPRET') == '1'

def is_triton_learned_distance_available() -> bool:
    if not HAS_TRITON:
        return False
    has_gpu = torch.cuda.is_available() or (hasattr(torch, 'xpu') and torch.xpu.is_available())
    return has_gpu or is_triton_interpret()

def assert_triton_learned_distance_available():
    assert HAS_TRITON, 'triton is required for triton learned distance'
    assert is_triton_learned_distance_available(), 'CUDA / ROCm / XPU (or TRITON_INTERPRET=1) is required for triton learned distance'

def is_valid_triton_device(device: torch.device) -> bool:
    return device.type in ('cuda', 'xpu') or (device.type == 'cpu' and is_triton_interpret())

def is_supported_triton_dtype(dtype: torch.dtype, device: torch.device) -> bool:
    if dtype not in SUPPORTED_DTYPES:
        return False
    if device.type == 'cuda' and not is_triton_interpret():
        major, _ = torch.cuda.get_device_capability(device)
        if major < 7 or (dtype == torch.bfloat16 and major < 8):
            return False
    return True

def sample_rng_seed(dropout_p: float) -> int:
    return int(torch.randint(0, 2**31 - 1, (1,)).item()) if dropout_p > 0. else 0

def can_use_triton_learned_distance(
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
    if not exists(spec) or not is_triton_learned_distance_available():
        return False

    if talking_heads or not (0. <= dropout < 1.):
        return False

    if not is_valid_triton_device(q.device):
        return False

    if not (k.device == q.device == v.device and spec.w1.device == q.device):
        return False

    if not (is_supported_triton_dtype(q.dtype, q.device) and k.dtype == q.dtype == v.dtype):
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

# triton kernels

if HAS_TRITON:

    LOG2E_C = tl.constexpr(LOG2E)
    TWO_LOG2E_C = tl.constexpr(2.0 * LOG2E)
    RNG_HEAD_STRIDE = tl.constexpr(1000003)

    # activations

    @triton.jit
    def _triton_tanh(x):
        e = tl.exp2(-tl.abs(x) * TWO_LOG2E_C)
        pos = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0.0, pos, -pos)

    @triton.jit
    def _triton_sigmoid(x):
        # overflow-free sigmoid
        pos = 1.0 / (1.0 + tl.exp(-tl.where(x >= 0.0, x, 0.0)))
        ex = tl.exp(tl.where(x < 0.0, x, 0.0))
        neg = ex / (1.0 + ex)
        return tl.where(x >= 0.0, pos, neg)

    @triton.jit
    def _triton_softplus(x):
        ax = tl.abs(x)
        return tl.where(x > 20.0, x, tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax)))

    @triton.jit
    def _triton_erf(x):
        # Abramowitz & Stegun 7.1.26 (max error 1.5e-7 in fp32, portable across CUDA/ROCm/XPU/interpret)
        ax = tl.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        res = 1.0 - poly * tl.exp(-ax * ax)
        return tl.where(x >= 0.0, res, -res)

    @triton.jit
    def _act_fwd(z, act_id):
        if act_id == 0:  # silu
            out = z * _triton_sigmoid(z)
        elif act_id == 1:  # gelu (exact erf)
            out = 0.5 * z * (1.0 + _triton_erf(z * 0.7071067811865475))
        elif act_id == 2:  # gelu_tanh
            inner = 0.7978845608028654 * (z + 0.044715 * z * z * z)
            out = 0.5 * z * (1.0 + _triton_tanh(inner))
        elif act_id == 3:  # relu
            out = tl.maximum(z, 0.0)
        elif act_id == 4:  # relu_squared
            r = tl.maximum(z, 0.0)
            out = r * r
        elif act_id == 5:  # tanh
            out = _triton_tanh(z)
        elif act_id == 6:  # sigmoid
            out = _triton_sigmoid(z)
        elif act_id == 7:  # softplus
            out = _triton_softplus(z)
        elif act_id == 8:  # leaky_relu
            out = tl.where(z > 0.0, z, 0.01 * z)
        elif act_id == 9:  # mish
            out = z * _triton_tanh(_triton_softplus(z))
        elif act_id == 10:  # abs
            out = tl.abs(z)
        elif act_id == 11:  # square
            out = z * z
        else:
            out = z
        return out

    @triton.jit
    def _act_fwd_bwd(z, act_id):
        if act_id == 0:  # silu
            s = _triton_sigmoid(z)
            out = z * s
            da = s * (1.0 + z * (1.0 - s))
        elif act_id == 1:  # gelu
            cdf = 0.5 * (1.0 + _triton_erf(z * 0.7071067811865475))
            pdf = 0.3989422804014327 * tl.exp(-0.5 * z * z)
            out = z * cdf
            da = cdf + z * pdf
        elif act_id == 2:  # gelu_tanh
            z2 = z * z
            inner = 0.7978845608028654 * (z + 0.044715 * z * z2)
            t = _triton_tanh(inner)
            dt = (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * z2)
            out = 0.5 * z * (1.0 + t)
            da = 0.5 * (1.0 + t) + 0.5 * z * dt
        elif act_id == 3:  # relu
            pos = z > 0.0
            out = tl.where(pos, z, 0.0)
            da = tl.where(pos, 1.0, 0.0)
        elif act_id == 4:  # relu_squared
            r = tl.maximum(z, 0.0)
            out = r * r
            da = 2.0 * r
        elif act_id == 5:  # tanh
            t = _triton_tanh(z)
            out = t
            da = 1.0 - t * t
        elif act_id == 6:  # sigmoid
            s = _triton_sigmoid(z)
            out = s
            da = s * (1.0 - s)
        elif act_id == 7:  # softplus
            out = _triton_softplus(z)
            da = _triton_sigmoid(z)
        elif act_id == 8:  # leaky_relu
            pos = z > 0.0
            out = tl.where(pos, z, 0.01 * z)
            da = tl.where(pos, 1.0, 0.01)
        elif act_id == 9:  # mish
            sp = _triton_softplus(z)
            t = _triton_tanh(sp)
            s = _triton_sigmoid(z)
            out = z * t
            da = t + z * s * (1.0 - t * t)
        elif act_id == 10:  # abs
            out = tl.abs(z)
            da = tl.where(z > 0.0, 1.0, tl.where(z < 0.0, -1.0, 0.0))
        elif act_id == 11:  # square
            out = z * z
            da = 2.0 * z
        else:
            out = z
            da = z * 0.0 + 1.0
        return out, da

    @triton.jit
    def _act_bwd(z, act_id):
        _, da = _act_fwd_bwd(z, act_id)
        return da

    # depth == 2 register-split helpers

    @triton.jit
    def _split8_2d(x, BLOCK_R: tl.constexpr):
        # (BLOCK_R, 8) -> 8 tensors of shape (BLOCK_R,) in exact order 0..7
        e, o = tl.split(tl.reshape(x, (BLOCK_R, 4, 2)))
        e0, e2 = tl.split(tl.reshape(e, (BLOCK_R, 2, 2)))
        o1, o3 = tl.split(tl.reshape(o, (BLOCK_R, 2, 2)))
        x0, x4 = tl.split(e0)
        x2, x6 = tl.split(e2)
        x1, x5 = tl.split(o1)
        x3, x7 = tl.split(o3)
        return x0, x1, x2, x3, x4, x5, x6, x7

    @triton.jit
    def _join8_2d(x0, x1, x2, x3, x4, x5, x6, x7, BLOCK_R: tl.constexpr):
        # inverse of _split8_2d: 8 tensors of (BLOCK_R,) -> (BLOCK_R, 8)
        e0 = tl.join(x0, x4)
        e2 = tl.join(x2, x6)
        o1 = tl.join(x1, x5)
        o3 = tl.join(x3, x7)
        e = tl.reshape(tl.join(e0, e2), (BLOCK_R, 4))
        o = tl.reshape(tl.join(o1, o3), (BLOCK_R, 4))
        return tl.reshape(tl.join(e, o), (BLOCK_R, 8))

    @triton.jit
    def _split8_1d(w):
        # (8,) -> 8 scalars in exact order 0..7
        e, o = tl.split(tl.reshape(w, (4, 2)))
        e0, e2 = tl.split(tl.reshape(e, (2, 2)))
        o1, o3 = tl.split(tl.reshape(o, (2, 2)))
        w0, w4 = tl.split(e0)
        w2, w6 = tl.split(e2)
        w1, w5 = tl.split(o1)
        w3, w7 = tl.split(o3)
        return w0, w1, w2, w3, w4, w5, w6, w7

    @triton.jit
    def _join8_1d(w0, w1, w2, w3, w4, w5, w6, w7):
        e0 = tl.join(w0, w4)
        e2 = tl.join(w2, w6)
        o1 = tl.join(w1, w5)
        o3 = tl.join(w3, w7)
        e = tl.reshape(tl.join(e0, e2), (4,))
        o = tl.reshape(tl.join(o1, o3), (4,))
        return tl.reshape(tl.join(e, o), (8,))

    @triton.jit
    def _mlp2_score_tile(
        Q_ptr, K_ptr, W_ptr, b2_val,
        offs_m, m_valid, offs_n, n_valid, H1,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ACT0: tl.constexpr
    ):
        acc = tl.full([BLOCK_M, BLOCK_N], b2_val, dtype = tl.float32)
        offs_8 = tl.arange(0, 8)
        for c_base in range(0, H1, 8):
            c_idx = c_base + offs_8
            c_valid = c_idx < H1
            q_tile = tl.load(
                Q_ptr + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :],
                mask = m_valid[:, None] & c_valid[None, :], other = 0.0
            ).to(tl.float32)
            k_tile = tl.load(
                K_ptr + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :],
                mask = n_valid[:, None] & c_valid[None, :], other = 0.0
            ).to(tl.float32)
            w_vec = tl.load(W_ptr + c_idx, mask = c_valid, other = 0.0).to(tl.float32)

            q0, q1, q2, q3, q4, q5, q6, q7 = _split8_2d(q_tile, BLOCK_M)
            k0, k1, k2, k3, k4, k5, k6, k7 = _split8_2d(k_tile, BLOCK_N)
            w0, w1, w2, w3, w4, w5, w6, w7 = _split8_1d(w_vec)

            acc += w0 * _act_fwd(q0[:, None] - k0[None, :], ACT0)
            acc += w1 * _act_fwd(q1[:, None] - k1[None, :], ACT0)
            acc += w2 * _act_fwd(q2[:, None] - k2[None, :], ACT0)
            acc += w3 * _act_fwd(q3[:, None] - k3[None, :], ACT0)
            acc += w4 * _act_fwd(q4[:, None] - k4[None, :], ACT0)
            acc += w5 * _act_fwd(q5[:, None] - k5[None, :], ACT0)
            acc += w6 * _act_fwd(q6[:, None] - k6[None, :], ACT0)
            acc += w7 * _act_fwd(q7[:, None] - k7[None, :], ACT0)
        return acc

    @triton.jit
    def _mlp2_bwd_chunk8_dq_dw(
        ds, q_tile, k_tile, w_vec,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ACT0: tl.constexpr,
        NEED_DQ: tl.constexpr, NEED_DW: tl.constexpr
    ):
        q0, q1, q2, q3, q4, q5, q6, q7 = _split8_2d(q_tile, BLOCK_M)
        k0, k1, k2, k3, k4, k5, k6, k7 = _split8_2d(k_tile, BLOCK_N)
        w0, w1, w2, w3, w4, w5, w6, w7 = _split8_1d(w_vec)

        a0, da0 = _act_fwd_bwd(q0[:, None] - k0[None, :], ACT0)
        a1, da1 = _act_fwd_bwd(q1[:, None] - k1[None, :], ACT0)
        a2, da2 = _act_fwd_bwd(q2[:, None] - k2[None, :], ACT0)
        a3, da3 = _act_fwd_bwd(q3[:, None] - k3[None, :], ACT0)
        a4, da4 = _act_fwd_bwd(q4[:, None] - k4[None, :], ACT0)
        a5, da5 = _act_fwd_bwd(q5[:, None] - k5[None, :], ACT0)
        a6, da6 = _act_fwd_bwd(q6[:, None] - k6[None, :], ACT0)
        a7, da7 = _act_fwd_bwd(q7[:, None] - k7[None, :], ACT0)

        if NEED_DQ:
            dq0 = tl.sum(ds * (w0 * da0), axis = 1)
            dq1 = tl.sum(ds * (w1 * da1), axis = 1)
            dq2 = tl.sum(ds * (w2 * da2), axis = 1)
            dq3 = tl.sum(ds * (w3 * da3), axis = 1)
            dq4 = tl.sum(ds * (w4 * da4), axis = 1)
            dq5 = tl.sum(ds * (w5 * da5), axis = 1)
            dq6 = tl.sum(ds * (w6 * da6), axis = 1)
            dq7 = tl.sum(ds * (w7 * da7), axis = 1)
            dq_tile = _join8_2d(dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7, BLOCK_M)
        else:
            dq_tile = tl.zeros([BLOCK_M, 8], dtype = tl.float32)

        if NEED_DW:
            dw0 = tl.sum(ds * a0)
            dw1 = tl.sum(ds * a1)
            dw2 = tl.sum(ds * a2)
            dw3 = tl.sum(ds * a3)
            dw4 = tl.sum(ds * a4)
            dw5 = tl.sum(ds * a5)
            dw6 = tl.sum(ds * a6)
            dw7 = tl.sum(ds * a7)
            dw_vec = _join8_1d(dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7)
        else:
            dw_vec = tl.zeros([8], dtype = tl.float32)

        return dq_tile, dw_vec

    @triton.jit
    def _mlp2_bwd_chunk8_dk(
        ds_t, q_tile, k_tile, w_vec,
        BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, ACT0: tl.constexpr
    ):
        # ds_t has shape (BLOCK_N, BLOCK_M) corresponding to k (axis 0) x q (axis 1)
        k0, k1, k2, k3, k4, k5, k6, k7 = _split8_2d(k_tile, BLOCK_N)
        q0, q1, q2, q3, q4, q5, q6, q7 = _split8_2d(q_tile, BLOCK_M)
        w0, w1, w2, w3, w4, w5, w6, w7 = _split8_1d(w_vec)

        _, da0 = _act_fwd_bwd(q0[None, :] - k0[:, None], ACT0)
        _, da1 = _act_fwd_bwd(q1[None, :] - k1[:, None], ACT0)
        _, da2 = _act_fwd_bwd(q2[None, :] - k2[:, None], ACT0)
        _, da3 = _act_fwd_bwd(q3[None, :] - k3[:, None], ACT0)
        _, da4 = _act_fwd_bwd(q4[None, :] - k4[:, None], ACT0)
        _, da5 = _act_fwd_bwd(q5[None, :] - k5[:, None], ACT0)
        _, da6 = _act_fwd_bwd(q6[None, :] - k6[:, None], ACT0)
        _, da7 = _act_fwd_bwd(q7[None, :] - k7[:, None], ACT0)

        dk0 = -tl.sum(ds_t * (w0 * da0), axis = 1)
        dk1 = -tl.sum(ds_t * (w1 * da1), axis = 1)
        dk2 = -tl.sum(ds_t * (w2 * da2), axis = 1)
        dk3 = -tl.sum(ds_t * (w3 * da3), axis = 1)
        dk4 = -tl.sum(ds_t * (w4 * da4), axis = 1)
        dk5 = -tl.sum(ds_t * (w5 * da5), axis = 1)
        dk6 = -tl.sum(ds_t * (w6 * da6), axis = 1)
        dk7 = -tl.sum(ds_t * (w7 * da7), axis = 1)
        return _join8_2d(dk0, dk1, dk2, dk3, dk4, dk5, dk6, dk7, BLOCK_N)

    # depth >= 3 tensor core helpers

    @triton.jit
    def _deep_mlp_fwd_p64(
        Q_ptr, K_ptr, W_head, B_head, meta_ptr, buf_base,
        q_idx, q_ok, k_idx, k_ok, H1, depth, max_H, act0,
        P: tl.constexpr, BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        offs_p = tl.arange(0, P)
        offs_h = tl.arange(0, BLOCK_H)
        plane = P * max_H

        # Layer 1 -> buf_base + 0
        for c in range(0, H1, BLOCK_H):
            ch = c + offs_h
            c_ok = ch < H1
            qv = tl.load(Q_ptr + q_idx[:, None].to(tl.int64) * H1 + ch[None, :], mask = q_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
            kv = tl.load(K_ptr + k_idx[:, None].to(tl.int64) * H1 + ch[None, :], mask = k_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
            a0 = _act_fwd(qv - kv, act0)
            tl.store(buf_base + offs_p[:, None].to(tl.int64) * max_H + ch[None, :], a0, mask = c_ok[None, :])
        tl.debug_barrier()

        # Hidden layers l = 1 .. depth - 2
        for l in range(1, depth - 1):
            m_off = l * 5
            h_in   = tl.load(meta_ptr + m_off + 0)
            h_out  = tl.load(meta_ptr + m_off + 1)
            w_off  = tl.load(meta_ptr + m_off + 2).to(tl.int64)
            b_off  = tl.load(meta_ptr + m_off + 3).to(tl.int64)
            act_id = tl.load(meta_ptr + m_off + 4)

            cur_off = ((l - 1) & 1).to(tl.int64) * plane
            nxt_off = (l & 1).to(tl.int64) * plane

            for co in range(0, h_out, BLOCK_H):
                coh = co + offs_h
                co_ok = coh < h_out
                b_vec = tl.load(B_head + b_off + coh, mask = co_ok, other = 0.0)
                acc = tl.broadcast_to(b_vec[None, :], (P, BLOCK_H))
                for ci in range(0, h_in, BLOCK_H):
                    cih = ci + offs_h
                    ci_ok = cih < h_in
                    a_tile = tl.load(buf_base + cur_off + offs_p[:, None].to(tl.int64) * max_H + cih[None, :], mask = ci_ok[None, :], other = 0.0)
                    w_tile = tl.load(
                        W_head + w_off + cih[:, None].to(tl.int64) * h_out + coh[None, :],
                        mask = ci_ok[:, None] & co_ok[None, :], other = 0.0
                    )
                    acc += tl.dot(a_tile, w_tile, input_precision = DOT_PREC)
                a_out = _act_fwd(acc, act_id)
                tl.store(buf_base + nxt_off + offs_p[:, None].to(tl.int64) * max_H + coh[None, :], a_out, mask = co_ok[None, :])
            tl.debug_barrier()

        # Final layer lf = depth - 1
        lf_off = (depth - 1) * 5
        h_last = tl.load(meta_ptr + lf_off + 0)
        w_off_f = tl.load(meta_ptr + lf_off + 2).to(tl.int64)
        b_off_f = tl.load(meta_ptr + lf_off + 3).to(tl.int64)
        last_off = ((depth - 2) & 1).to(tl.int64) * plane
        b_last = tl.load(B_head + b_off_f)

        s = tl.full([P], b_last, dtype = tl.float32)
        for ci in range(0, h_last, BLOCK_H):
            cih = ci + offs_h
            ci_ok = cih < h_last
            a_last = tl.load(buf_base + last_off + offs_p[:, None].to(tl.int64) * max_H + cih[None, :], mask = ci_ok[None, :], other = 0.0)
            w_last = tl.load(W_head + w_off_f + cih, mask = ci_ok, other = 0.0)
            s += tl.sum(a_last * w_last[None, :], axis = 1)
        return s

    @triton.jit
    def _deep_mlp_bwd_p64(
        ds_flat,
        Q_ptr, K_ptr, W_head, B_head, meta_ptr,
        dQ_head, dK_head, dW_slot, dB_slot,
        sg_base,
        q_idx, q_ok, k_idx, k_ok,
        q_rows, q_rows_ok, k_rows, k_rows_ok,
        H1, depth, max_H, act0,
        P: tl.constexpr, BM_SUB: tl.constexpr, BN_SUB: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr,
        NEED_DQ: tl.constexpr, NEED_DK: tl.constexpr, DK_ATOMIC: tl.constexpr,
        NEED_DW: tl.constexpr, NEED_DB: tl.constexpr
    ):
        if tl.max(tl.abs(ds_flat)) != 0.0:
            offs_p = tl.arange(0, P)
            offs_h = tl.arange(0, BLOCK_H)
            num_hidden = depth - 1
            plane = (P * max_H).to(tl.int64)

            z_base  = sg_base
            a_base  = sg_base + num_hidden.to(tl.int64) * plane
            da_base = sg_base + (2 * num_hidden).to(tl.int64) * plane
            dz_buf  = da_base + 2 * plane

            # Forward pass saving z[0..num_hidden-1] and a[0..num_hidden-1]
            for c in range(0, H1, BLOCK_H):
                ch = c + offs_h
                c_ok = ch < H1
                qv = tl.load(Q_ptr + q_idx[:, None].to(tl.int64) * H1 + ch[None, :], mask = q_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                kv = tl.load(K_ptr + k_idx[:, None].to(tl.int64) * H1 + ch[None, :], mask = k_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                z0 = qv - kv
                a0 = _act_fwd(z0, act0)
                p_offs = offs_p[:, None].to(tl.int64) * max_H + ch[None, :]
                tl.store(z_base + p_offs, z0, mask = c_ok[None, :])
                tl.store(a_base + p_offs, a0, mask = c_ok[None, :])
            tl.debug_barrier()

            for l in range(1, num_hidden):
                m_off = l * 5
                h_in   = tl.load(meta_ptr + m_off + 0)
                h_out  = tl.load(meta_ptr + m_off + 1)
                w_off  = tl.load(meta_ptr + m_off + 2).to(tl.int64)
                b_off  = tl.load(meta_ptr + m_off + 3).to(tl.int64)
                act_id = tl.load(meta_ptr + m_off + 4)

                a_prev_ptr = a_base + (l - 1).to(tl.int64) * plane
                z_cur_ptr  = z_base + l.to(tl.int64) * plane
                a_cur_ptr  = a_base + l.to(tl.int64) * plane

                for co in range(0, h_out, BLOCK_H):
                    coh = co + offs_h
                    co_ok = coh < h_out
                    b_vec = tl.load(B_head + b_off + coh, mask = co_ok, other = 0.0)
                    acc = tl.broadcast_to(b_vec[None, :], (P, BLOCK_H))
                    for ci in range(0, h_in, BLOCK_H):
                        cih = ci + offs_h
                        ci_ok = cih < h_in
                        a_tile = tl.load(a_prev_ptr + offs_p[:, None].to(tl.int64) * max_H + cih[None, :], mask = ci_ok[None, :], other = 0.0)
                        w_tile = tl.load(
                            W_head + w_off + cih[:, None].to(tl.int64) * h_out + coh[None, :],
                            mask = ci_ok[:, None] & co_ok[None, :], other = 0.0
                        )
                        acc += tl.dot(a_tile, w_tile, input_precision = DOT_PREC)
                    p_offs = offs_p[:, None].to(tl.int64) * max_H + coh[None, :]
                    tl.store(z_cur_ptr + p_offs, acc, mask = co_ok[None, :])
                    tl.store(a_cur_ptr + p_offs, _act_fwd(acc, act_id), mask = co_ok[None, :])
                tl.debug_barrier()

            # Backward final layer lf = num_hidden
            lf_off = num_hidden * 5
            h_last  = tl.load(meta_ptr + lf_off + 0)
            w_off_f = tl.load(meta_ptr + lf_off + 2).to(tl.int64)
            b_off_f = tl.load(meta_ptr + lf_off + 3).to(tl.int64)
            a_last_ptr = a_base + (num_hidden - 1).to(tl.int64) * plane

            if NEED_DB:
                old_b = tl.load(dB_slot + b_off_f)
                tl.store(dB_slot + b_off_f, old_b + tl.sum(ds_flat))

            for ci in range(0, h_last, BLOCK_H):
                cih = ci + offs_h
                ci_ok = cih < h_last
                p_offs = offs_p[:, None].to(tl.int64) * max_H + cih[None, :]
                a_last = tl.load(a_last_ptr + p_offs, mask = ci_ok[None, :], other = 0.0)
                w_last = tl.load(W_head + w_off_f + cih, mask = ci_ok, other = 0.0)
                if NEED_DW:
                    dw_old = tl.load(dW_slot + w_off_f + cih, mask = ci_ok, other = 0.0)
                    tl.store(dW_slot + w_off_f + cih, dw_old + tl.sum(ds_flat[:, None] * a_last, axis = 0), mask = ci_ok)
                tl.store(da_base + p_offs, ds_flat[:, None] * w_last[None, :], mask = ci_ok[None, :])
            tl.debug_barrier()

            # Backward hidden layers l = num_hidden - 1 down to 1
            for step in range(0, num_hidden - 1):
                l = num_hidden - 1 - step
                m_off = l * 5
                h_in   = tl.load(meta_ptr + m_off + 0)
                h_out  = tl.load(meta_ptr + m_off + 1)
                w_off  = tl.load(meta_ptr + m_off + 2).to(tl.int64)
                b_off  = tl.load(meta_ptr + m_off + 3).to(tl.int64)
                act_id = tl.load(meta_ptr + m_off + 4)

                da_cur_ptr = da_base + (step & 1).to(tl.int64) * plane
                da_nxt_ptr = da_base + ((step ^ 1) & 1).to(tl.int64) * plane
                z_l_ptr    = z_base + l.to(tl.int64) * plane
                a_prev_ptr = a_base + (l - 1).to(tl.int64) * plane

                for co in range(0, h_out, BLOCK_H):
                    coh = co + offs_h
                    co_ok = coh < h_out
                    p_offs = offs_p[:, None].to(tl.int64) * max_H + coh[None, :]
                    da = tl.load(da_cur_ptr + p_offs, mask = co_ok[None, :], other = 0.0)
                    zl = tl.load(z_l_ptr + p_offs, mask = co_ok[None, :], other = 0.0)
                    dz = da * _act_bwd(zl, act_id)
                    tl.store(dz_buf + p_offs, dz, mask = co_ok[None, :])
                    if NEED_DB:
                        db_old = tl.load(dB_slot + b_off + coh, mask = co_ok, other = 0.0)
                        tl.store(dB_slot + b_off + coh, db_old + tl.sum(dz, axis = 0), mask = co_ok)
                tl.debug_barrier()

                if NEED_DW:
                    for ci in range(0, h_in, BLOCK_H):
                        cih = ci + offs_h
                        ci_ok = cih < h_in
                        a_prev = tl.load(a_prev_ptr + offs_p[:, None].to(tl.int64) * max_H + cih[None, :], mask = ci_ok[None, :], other = 0.0)
                        for co in range(0, h_out, BLOCK_H):
                            coh = co + offs_h
                            co_ok = coh < h_out
                            dz = tl.load(dz_buf + offs_p[:, None].to(tl.int64) * max_H + coh[None, :], mask = co_ok[None, :], other = 0.0)
                            dw_add = tl.dot(tl.trans(a_prev), dz, input_precision = DOT_PREC)
                            w_offs = w_off + cih[:, None].to(tl.int64) * h_out + coh[None, :]
                            w_mask = ci_ok[:, None] & co_ok[None, :]
                            dw_old = tl.load(dW_slot + w_offs, mask = w_mask, other = 0.0)
                            tl.store(dW_slot + w_offs, dw_old + dw_add, mask = w_mask)

                for ci in range(0, h_in, BLOCK_H):
                    cih = ci + offs_h
                    ci_ok = cih < h_in
                    da_acc = tl.zeros([P, BLOCK_H], dtype = tl.float32)
                    for co in range(0, h_out, BLOCK_H):
                        coh = co + offs_h
                        co_ok = coh < h_out
                        dz = tl.load(dz_buf + offs_p[:, None].to(tl.int64) * max_H + coh[None, :], mask = co_ok[None, :], other = 0.0)
                        w_tile = tl.load(
                            W_head + w_off + cih[:, None].to(tl.int64) * h_out + coh[None, :],
                            mask = ci_ok[:, None] & co_ok[None, :], other = 0.0
                        )
                        da_acc += tl.dot(dz, tl.trans(w_tile), input_precision = DOT_PREC)
                    tl.store(da_nxt_ptr + offs_p[:, None].to(tl.int64) * max_H + cih[None, :], da_acc, mask = ci_ok[None, :])
                tl.debug_barrier()

            # Backward layer 1 -> dQ_head and/or dK_head
            final_da_ptr = da_base + ((num_hidden - 1) & 1).to(tl.int64) * plane
            for ci in range(0, H1, BLOCK_H):
                cih = ci + offs_h
                ci_ok = cih < H1
                p_offs = offs_p[:, None].to(tl.int64) * max_H + cih[None, :]
                da0 = tl.load(final_da_ptr + p_offs, mask = ci_ok[None, :], other = 0.0)
                z0 = tl.load(z_base + p_offs, mask = ci_ok[None, :], other = 0.0)
                dz0 = da0 * _act_bwd(z0, act0)
                dz0_3d = tl.reshape(dz0, (BM_SUB, BN_SUB, BLOCK_H))

                if NEED_DQ:
                    dq_add = tl.sum(dz0_3d, axis = 1)
                    q_offs = q_rows[:, None].to(tl.int64) * H1 + cih[None, :]
                    q_mask = q_rows_ok[:, None] & ci_ok[None, :]
                    dq_old = tl.load(dQ_head + q_offs, mask = q_mask, other = 0.0)
                    tl.store(dQ_head + q_offs, dq_old + dq_add, mask = q_mask)

                if NEED_DK:
                    dk_add = -tl.sum(dz0_3d, axis = 0)
                    k_offs = k_rows[:, None].to(tl.int64) * H1 + cih[None, :]
                    k_mask = k_rows_ok[:, None] & ci_ok[None, :]
                    if DK_ATOMIC:
                        tl.atomic_add(dK_head + k_offs, dk_add, mask = k_mask)
                    else:
                        dk_old = tl.load(dK_head + k_offs, mask = k_mask, other = 0.0)
                        tl.store(dK_head + k_offs, dk_old + dk_add, mask = k_mask)
            tl.debug_barrier()

    # pairwise distance kernels

    @triton.jit
    def _triton_pairwise_mlp2_fwd_kernel(
        Q_ptr, K_ptr, W2_ptr, B2_ptr, Out_ptr,
        M, N, H_q, H_k, H1, sign_scale,
        ACT0: tl.constexpr, PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H_q
        head_q = bh - b * H_q
        group_size = H_q // H_k
        head_k = head_q if H_k == H_q else ((head_q % H_k) if GQA_MOD else (head_q // group_size))
        head_mlp = head_q if PER_HEAD else 0

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_valid = offs_m < M
        n_valid = offs_n < N

        q_base = Q_ptr + bh.to(tl.int64) * M * H1
        k_base = K_ptr + (b * H_k + head_k).to(tl.int64) * N * H1
        w_base = W2_ptr + head_mlp.to(tl.int64) * H1
        b2 = tl.load(B2_ptr + head_mlp)

        s = _mlp2_score_tile(q_base, k_base, w_base, b2, offs_m, m_valid, offs_n, n_valid, H1, BLOCK_M, BLOCK_N, ACT0)
        out_offs = bh.to(tl.int64) * M * N + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
        tl.store(Out_ptr + out_offs, s * sign_scale, mask = m_valid[:, None] & n_valid[None, :])

    @triton.jit
    def _triton_pairwise_mlp2_bwd_dq_dw_kernel(
        G_ptr, Q_ptr, K_ptr, W2_ptr, dQ_ptr, dW_part_ptr,
        M, N, H_q, H_k, H1, num_q_tiles, sign_scale,
        ACT0: tl.constexpr, PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        NEED_DQ: tl.constexpr, NEED_DW: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_c = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H_q
        head_q = bh - b * H_q
        group_size = H_q // H_k
        head_k = head_q if H_k == H_q else ((head_q % H_k) if GQA_MOD else (head_q // group_size))
        head_mlp = head_q if PER_HEAD else 0

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M
        c_idx = pid_c * 8 + tl.arange(0, 8)
        c_valid = c_idx < H1

        q_base = Q_ptr + bh.to(tl.int64) * M * H1
        k_base = K_ptr + (b * H_k + head_k).to(tl.int64) * N * H1
        g_base = G_ptr + bh.to(tl.int64) * M * N

        q_tile = tl.load(q_base + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = m_valid[:, None] & c_valid[None, :], other = 0.0).to(tl.float32)
        w_vec = tl.load(W2_ptr + head_mlp.to(tl.int64) * H1 + c_idx, mask = c_valid, other = 0.0).to(tl.float32)

        dq_acc = tl.zeros([BLOCK_M, 8], dtype = tl.float32)
        dw_acc = tl.zeros([8], dtype = tl.float32)

        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N
            ds = tl.load(
                g_base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
                mask = m_valid[:, None] & n_valid[None, :], other = 0.0
            ).to(tl.float32) * sign_scale
            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :],
                mask = n_valid[:, None] & c_valid[None, :], other = 0.0
            ).to(tl.float32)
            dq_step, dw_step = _mlp2_bwd_chunk8_dq_dw(ds, q_tile, k_tile, w_vec, BLOCK_M, BLOCK_N, ACT0, NEED_DQ, NEED_DW)
            if NEED_DQ:
                dq_acc += dq_step
            if NEED_DW:
                dw_acc += dw_step

        if NEED_DQ:
            tl.store(
                dQ_ptr + bh.to(tl.int64) * M * H1 + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :],
                dq_acc, mask = m_valid[:, None] & c_valid[None, :]
            )
        if NEED_DW:
            tl.store(
                dW_part_ptr + (bh.to(tl.int64) * num_q_tiles + pid_m) * H1 + c_idx,
                dw_acc, mask = c_valid
            )

    @triton.jit
    def _triton_pairwise_mlp2_bwd_dk_kernel(
        G_ptr, Q_ptr, K_ptr, W2_ptr, dK_ptr,
        M, N, H_q, H_k, H1, sign_scale,
        ACT0: tl.constexpr, PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        bhk = tl.program_id(2)
        b = bhk // H_k
        head_k = bhk - b * H_k
        group_size = H_q // H_k

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_valid = offs_n < N
        c_idx = pid_c * 8 + tl.arange(0, 8)
        c_valid = c_idx < H1

        k_base = K_ptr + bhk.to(tl.int64) * N * H1
        k_tile = tl.load(k_base + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = n_valid[:, None] & c_valid[None, :], other = 0.0).to(tl.float32)

        dk_acc = tl.zeros([BLOCK_N, 8], dtype = tl.float32)

        for g in range(0, group_size):
            head_q = (g * H_k + head_k) if GQA_MOD else (head_k * group_size + g)
            head_mlp = head_q if PER_HEAD else 0
            w_vec = tl.load(W2_ptr + head_mlp.to(tl.int64) * H1 + c_idx, mask = c_valid, other = 0.0).to(tl.float32)

            bh = b * H_q + head_q
            q_base = Q_ptr + bh.to(tl.int64) * M * H1
            g_base = G_ptr + bh.to(tl.int64) * M * N

            for m_start in range(0, M, BLOCK_M):
                offs_m = m_start + tl.arange(0, BLOCK_M)
                m_valid = offs_m < M
                ds_t = tl.load(
                    g_base + offs_m[None, :].to(tl.int64) * N + offs_n[:, None],
                    mask = n_valid[:, None] & m_valid[None, :], other = 0.0
                ).to(tl.float32) * sign_scale
                q_tile = tl.load(
                    q_base + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :],
                    mask = m_valid[:, None] & c_valid[None, :], other = 0.0
                ).to(tl.float32)
                dk_acc += _mlp2_bwd_chunk8_dk(ds_t, q_tile, k_tile, w_vec, BLOCK_N, BLOCK_M, ACT0)

        tl.store(
            dK_ptr + bhk.to(tl.int64) * N * H1 + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :],
            dk_acc, mask = n_valid[:, None] & c_valid[None, :]
        )

    @triton.jit
    def _triton_pairwise_deep_fwd_kernel(
        Q_ptr, K_ptr, W_flat, B_flat, meta_ptr, Out_ptr, scratch_ptr,
        M, N, H_q, H_k, H1, depth, max_H, total_w, total_b, num_slots, sign_scale,
        PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        slot = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H_q
        head_q = bh - b * H_q
        group_size = H_q // H_k
        head_k = head_q if H_k == H_q else ((head_q % H_k) if GQA_MOD else (head_q // group_size))
        head_mlp = head_q if PER_HEAD else 0

        q_base = Q_ptr + bh.to(tl.int64) * M * H1
        k_base = K_ptr + (b * H_k + head_k).to(tl.int64) * N * H1
        w_head = W_flat + head_mlp.to(tl.int64) * total_w
        b_head = B_flat + head_mlp.to(tl.int64) * total_b
        out_base = Out_ptr + bh.to(tl.int64) * M * N

        act0 = tl.load(meta_ptr + 4)
        global_slot = bh.to(tl.int64) * num_slots + slot
        buf_base = scratch_ptr + global_slot * 2 * 64 * max_H

        tiles_m = tl.cdiv(M, 4)
        tiles_n = tl.cdiv(N, 16)
        total_tiles = tiles_m * tiles_n
        offs_p = tl.arange(0, 64)
        m_local = offs_p // 16
        n_local = offs_p % 16

        for tile in range(slot, total_tiles, num_slots):
            tm = tile // tiles_n
            tn = tile - tm * tiles_n
            q_idx = tm * 4 + m_local
            k_idx = tn * 16 + n_local
            q_ok = q_idx < M
            k_ok = k_idx < N

            s = _deep_mlp_fwd_p64(
                q_base, k_base, w_head, b_head, meta_ptr, buf_base,
                q_idx, q_ok, k_idx, k_ok, H1, depth, max_H, act0,
                64, BLOCK_H, DOT_PREC
            )
            tl.store(out_base + q_idx.to(tl.int64) * N + k_idx, s * sign_scale, mask = q_ok & k_ok)

    @triton.jit
    def _triton_pairwise_deep_bwd_kernel(
        G_ptr, Q_ptr, K_ptr, W_flat, B_flat, meta_ptr,
        dQ_ptr, dK_ptr, dW_part, dB_part, scratch_ptr,
        M, N, H_q, H_k, H1, depth, max_H, total_w, total_b, num_slots, sign_scale,
        PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        NEED_DQ: tl.constexpr, NEED_DK: tl.constexpr, NEED_DW: tl.constexpr, NEED_DB: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        slot = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H_q
        head_q = bh - b * H_q
        group_size = H_q // H_k
        head_k = head_q if H_k == H_q else ((head_q % H_k) if GQA_MOD else (head_q // group_size))
        head_mlp = head_q if PER_HEAD else 0

        q_base = Q_ptr + bh.to(tl.int64) * M * H1
        k_base = K_ptr + (b * H_k + head_k).to(tl.int64) * N * H1
        g_base = G_ptr + bh.to(tl.int64) * M * N
        w_head = W_flat + head_mlp.to(tl.int64) * total_w
        b_head = B_flat + head_mlp.to(tl.int64) * total_b

        dq_head = dQ_ptr + bh.to(tl.int64) * M * H1
        dk_head = dK_ptr + (b * H_k + head_k).to(tl.int64) * N * H1

        global_slot = bh.to(tl.int64) * num_slots + slot
        dw_slot = dW_part + global_slot * total_w
        db_slot = dB_part + global_slot * total_b
        planes_per_slot = (2 * (depth - 1) + 3).to(tl.int64)
        sg_base = scratch_ptr + global_slot * planes_per_slot * 64 * max_H

        act0 = tl.load(meta_ptr + 4)
        tiles_m = tl.cdiv(M, 4)
        offs_p = tl.arange(0, 64)
        m_local = offs_p // 16
        n_local = offs_p % 16

        # Each slot owns exclusive m-tiles (strided by num_slots) -> dQ is race-free!
        for tm in range(slot, tiles_m, num_slots):
            q_rows = tm * 4 + tl.arange(0, 4)
            q_rows_ok = q_rows < M
            q_idx = tm * 4 + m_local
            q_ok = q_idx < M

            for n_start in range(0, N, 16):
                k_rows = n_start + tl.arange(0, 16)
                k_rows_ok = k_rows < N
                k_idx = n_start + n_local
                k_ok = k_idx < N

                ds_flat = tl.load(g_base + q_idx.to(tl.int64) * N + k_idx, mask = q_ok & k_ok, other = 0.0).to(tl.float32) * sign_scale
                _deep_mlp_bwd_p64(
                    ds_flat, q_base, k_base, w_head, b_head, meta_ptr,
                    dq_head, dk_head, dw_slot, db_slot, sg_base,
                    q_idx, q_ok, k_idx, k_ok,
                    q_rows, q_rows_ok, k_rows, k_rows_ok,
                    H1, depth, max_H, act0,
                    64, 4, 16, BLOCK_H, DOT_PREC,
                    NEED_DQ, NEED_DK, True, NEED_DW, NEED_DB
                )

    # flash attention kernels

    @triton.jit
    def _triton_mlp_flash_bwd_delta_kernel(
        O_ptr, dO_ptr, Delta_ptr,
        N_q, D_V: tl.constexpr, DV_PAD: tl.constexpr, BLOCK_M: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, DV_PAD)
        m_ok = offs_m < N_q
        mask = m_ok[:, None] & (offs_d[None, :] < D_V)
        base = bh.to(tl.int64) * N_q * D_V + offs_m[:, None].to(tl.int64) * D_V + offs_d[None, :]
        o = tl.load(O_ptr + base, mask = mask, other = 0.0).to(tl.float32)
        do = tl.load(dO_ptr + base, mask = mask, other = 0.0).to(tl.float32)
        delta = tl.sum(o * do, axis = 1)
        tl.store(Delta_ptr + bh.to(tl.int64) * N_q + offs_m, delta, mask = m_ok)

    # inkling relative projection bias helpers

    @triton.jit
    def _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HAS_REL_PROJ: tl.constexpr):
        if HAS_REL_PROJ:
            d_min = q_start + causal_offset - (k_start + BLOCK_N - 1)
            d_max = q_start + BLOCK_M - 1 + causal_offset - k_start
            overlap = (d_max >= 0) & (d_min < rel_max_dist) & (k_start + BLOCK_N > prefix_kv)
        else:
            overlap = False
        return overlap

    @triton.jit
    def _eval_rel_proj_bias(
        RelW_ptr, RelBank_ptr, w_head_base,
        q_pos, k_pos, in_bounds,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        REL_R: tl.constexpr,
    ):
        rel_dist = (q_pos + causal_offset) - k_pos
        d_ok = in_bounds & (k_pos >= prefix_kv) & (rel_dist >= 0) & (rel_dist < rel_max_dist)
        q_in = q_pos < N_q
        n_q_i64 = tl.full((), 1, dtype = tl.int64) * N_q
        max_dist_i64 = tl.full((), 1, dtype = tl.int64) * rel_max_dist
        acc = tl.zeros(rel_dist.shape, dtype = tl.float32)
        for r in range(REL_R):
            w_r = tl.load(RelW_ptr + w_head_base + r * n_q_i64 + q_pos, mask = q_in, other = 0.0)
            b_r = tl.load(RelBank_ptr + r * max_dist_i64 + rel_dist, mask = d_ok, other = 0.0)
            acc = acc + w_r * b_r
        return acc

    @triton.jit
    def _load_rel_proj_tile(
        RelW_ptr, RelBank_ptr, w_head_base,
        q_pos, k_pos, in_bounds, overlap,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        ROWS: tl.constexpr, COLS: tl.constexpr, HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
    ):
        if HAS_REL_PROJ:
            rel_b = tl.zeros([ROWS, COLS], dtype = tl.float32)
            if overlap:
                rel_b = _eval_rel_proj_bias(
                    RelW_ptr, RelBank_ptr, w_head_base,
                    q_pos, k_pos, in_bounds,
                    N_q, causal_offset, prefix_kv, rel_max_dist, REL_R
                )
        else:
            rel_b = 0.0
        return rel_b

    @triton.jit
    def _bwd_rel_proj_tile(
        RelW_ptr, RelBank_ptr, dRelW_ptr, dRelBank_ptr,
        ds, w_head_base, offs_m, m_valid, offs_n, valid,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        REL_R: tl.constexpr, DO_REL_W: tl.constexpr, DO_REL_BANK: tl.constexpr,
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
                dw_tile = tl.sum(tl.where(d_ok, ds * b_r, 0.0), axis = 1)
                dw_ptrs = dRelW_ptr + r_off_w + offs_m
                tl.store(dw_ptrs, tl.load(dw_ptrs, mask = m_valid, other = 0.0) + dw_tile, mask = m_valid)
            if DO_REL_BANK:
                w_r = tl.load(RelW_ptr + r_off_w + offs_m, mask = m_valid, other = 0.0)
                tl.atomic_add(dRelBank_ptr + r_off_b + rel_dist, ds * w_r[:, None], mask = d_ok)

    @triton.jit
    def _apply_mask_bias_clamp_fwd(
        raw, rel_b, q_pos, k_pos, q_ok, k_ok,
        batch_idx, head_q, N_q, N_k, causal_offset, window_size,
        eff_scale, softclamp, inv_softclamp,
        Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_REL_PROJ: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr
    ):
        s = raw * eff_scale
        if HAS_BIAS:
            b_offs = batch_idx.to(tl.int64) * bias_sb + head_q.to(tl.int64) * bias_sh + q_pos[:, None].to(tl.int64) * bias_sq + k_pos[None, :].to(tl.int64)
            s = s + tl.load(Bias_ptr + b_offs, mask = q_ok[:, None] & k_ok[None, :], other = 0.0)
        if HAS_REL_PROJ:
            s = s + rel_b
        if HAS_SOFTCLAMP:
            s = softclamp * _triton_tanh(s * inv_softclamp)
        s_log2 = s * LOG2E_C

        valid = q_ok[:, None] & k_ok[None, :]
        if HAS_CAUSAL:
            valid = valid & (k_pos[None, :] <= q_pos[:, None] + causal_offset)
        if HAS_WINDOW:
            valid = valid & (k_pos[None, :] >= q_pos[:, None] + causal_offset - window_size + 1)
        if HAS_KEY_MASK:
            km = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + k_pos, mask = k_ok, other = 0) != 0
            valid = valid & km[None, :]
        if HAS_FULL_MASK:
            m_offs = batch_idx.to(tl.int64) * mask_sb + head_q.to(tl.int64) * mask_sh + q_pos[:, None].to(tl.int64) * mask_sq + k_pos[None, :].to(tl.int64)
            fm = tl.load(Mask_ptr + m_offs, mask = q_ok[:, None] & k_ok[None, :], other = 0) != 0
            valid = valid & fm

        return s_log2, valid

    @triton.jit
    def _mlp_cog_head_flag_1d(CogMask_ptr, head, COG_MODE: tl.constexpr):
        if COG_MODE == 2:
            return tl.zeros([1], dtype = tl.int1) | (tl.load(CogMask_ptr + head) != 0)
        else:
            return tl.zeros([1], dtype = tl.int1)

    @triton.jit
    def _mlp_cog_mag(x, head_cog_mask, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return x
        elif COG_MODE == 1:
            return tl.abs(x)
        else:
            return tl.where(head_cog_mask, tl.abs(x), x)

    @triton.jit
    def _mlp_cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return 1.0, s_log2
        else:
            raw_sign = tl.where(s_log2 > 0.0, 1.0, tl.where(s_log2 < 0.0, -1.0, 0.0))
            if COG_MODE == 1:
                return raw_sign, tl.abs(s_log2)
            else:
                return tl.where(head_cog_2d, raw_sign, 1.0), tl.where(head_cog_2d, tl.abs(s_log2), s_log2)

    @triton.jit
    def _mlp_cog_ds(prob, dp, delta, sec2, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return prob * (dp - delta) * sec2
        else:
            return (tl.abs(prob) * dp - prob * delta) * sec2

    @triton.jit
    def _triton_mlp_flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, W_flat, B_flat, meta_ptr,
        Mask_ptr, Bias_ptr, Sink_ptr, RelW_ptr, RelBank_ptr, CogMask_ptr,
        O_ptr, L_ptr, scratch_ptr,
        N_q, N_k, H_q, H_kv, H_k, H1, depth, max_H, total_w, total_b, num_slots,
        eff_scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
        rel_max_dist, prefix_kv,
        dropout_p, inv_keep_prob, rng_seed,
        D_V: tl.constexpr, DV_PAD: tl.constexpr,
        DEPTH_IS_2: tl.constexpr, ACT0: tl.constexpr,
        PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_SINK: tl.constexpr, SINK_PER_QUERY: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, COG_MODE: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        slot = tl.program_id(0)
        head_q = tl.program_id(1)
        batch_idx = tl.program_id(2)

        group_size = H_q // H_kv
        head_kv = (head_q % H_kv) if GQA_MOD else (head_q // group_size)
        head_k = head_q if H_k == H_q else head_kv
        head_mlp = head_q if PER_HEAD else 0

        q_off = (batch_idx * H_q + head_q).to(tl.int64) * N_q
        k_off = (batch_idx * H_k + head_k).to(tl.int64) * N_k
        v_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
        rel_w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q

        q_base = Q_ptr + q_off * H1
        k_base = K_ptr + k_off * H1
        v_base = V_ptr + v_off * D_V
        o_base = O_ptr + q_off * D_V
        l_base = L_ptr + q_off
        w_head = W_flat + head_mlp.to(tl.int64) * total_w
        b_head = B_flat + head_mlp.to(tl.int64) * total_b

        b2_val = tl.load(b_head) if DEPTH_IS_2 else 0.0
        act0_rt = ACT0 if DEPTH_IS_2 else tl.load(meta_ptr + 4)
        slot_stride = 256 + 2 * 64 * max_H
        score_buf = scratch_ptr + ((batch_idx * H_q + head_q).to(tl.int64) * num_slots + slot) * slot_stride
        buf_base = score_buf + 256

        num_q_tiles = tl.cdiv(N_q, BLOCK_M)
        causal_offset = N_k - N_q
        offs_dv = tl.arange(0, DV_PAD)
        dv_ok = offs_dv < D_V
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        head_cog_1d = _mlp_cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)
        head_cog_2d = head_cog_1d[:, None]

        for q_tile in range(slot, num_q_tiles, num_slots):
            q_block = (num_q_tiles - 1 - q_tile) if HAS_CAUSAL else q_tile
            q_start = q_block * BLOCK_M
            offs_m = q_start + tl.arange(0, BLOCK_M)
            m_ok = offs_m < N_q

            if HAS_SINK:
                if SINK_PER_QUERY:
                    sink_val = tl.load(Sink_ptr + q_off + offs_m, mask = m_ok, other = 0.0)
                else:
                    sink_val = tl.full([BLOCK_M], tl.load(Sink_ptr + head_q), dtype = tl.float32)
                sink_eff = _mlp_cog_mag(sink_val, head_cog_1d, COG_MODE)
                m_i = tl.where(m_ok, sink_eff * LOG2E_C, -float('inf'))
                l_i = tl.where(m_ok, 1.0, 0.0)
            else:
                m_i = tl.full([BLOCK_M], -float('inf'), dtype = tl.float32)
                l_i = tl.zeros([BLOCK_M], dtype = tl.float32)

            acc_o = tl.zeros([BLOCK_M, DV_PAD], dtype = tl.float32)

            q_end = tl.minimum(q_start + BLOCK_M, N_q)
            k_lo = (tl.maximum(0, q_start + causal_offset - window_size + 1) // BLOCK_N) * BLOCK_N if HAS_WINDOW else 0
            k_hi = tl.minimum(N_k, q_end + causal_offset) if HAS_CAUSAL else N_k

            for k_start in range(k_lo, k_hi, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                n_ok = offs_n < N_k

                if DEPTH_IS_2:
                    raw = _mlp2_score_tile(q_base, k_base, w_head, b2_val, offs_m, m_ok, offs_n, n_ok, H1, BLOCK_M, BLOCK_N, ACT0)
                else:
                    offs_p = tl.arange(0, 64)
                    m_sub = offs_p // 16
                    k_idx = k_start + (offs_p % 16)
                    k_idx_ok = k_idx < N_k
                    for sub in range(0, 4):
                        q_idx = q_start + sub * 4 + m_sub
                        s_sub = _deep_mlp_fwd_p64(q_base, k_base, w_head, b_head, meta_ptr, buf_base, q_idx, q_idx < N_q, k_idx, k_idx_ok, H1, depth, max_H, act0_rt, 64, BLOCK_H, DOT_PREC)
                        tl.store(score_buf + sub * 64 + offs_p, s_sub)
                    tl.debug_barrier()
                    offs_16 = tl.arange(0, 16)
                    raw = tl.load(score_buf + offs_16[:, None] * 16 + offs_16[None, :])
                    tl.debug_barrier()

                rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
                rel_b = _load_rel_proj_tile(
                    RelW_ptr, RelBank_ptr, rel_w_head_base,
                    offs_m[:, None], offs_n[None, :], m_ok[:, None] & n_ok[None, :], rel_overlap,
                    N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R
                )

                s_log2, valid = _apply_mask_bias_clamp_fwd(
                    raw, rel_b, offs_m, offs_n, m_ok, n_ok,
                    batch_idx, head_q, N_q, N_k, causal_offset, window_size,
                    eff_scale, softclamp, inv_softclamp,
                    Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_REL_PROJ, HAS_SOFTCLAMP
                )

                cog_sign, s_mag = _mlp_cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE)
                s_masked = tl.where(valid, s_mag, -float('inf'))
                tile_max = tl.max(s_masked, axis = 1)
                m_new = tl.maximum(m_i, tile_max)
                alpha = tl.where((m_i > -float('inf')) & (m_new > m_i), tl.exp2(m_i - m_new), 1.0)
                acc_o = acc_o * alpha[:, None]
                l_i = l_i * alpha
                m_i = m_new

                p = tl.where(valid, tl.exp2(s_mag - m_i[:, None]), 0.0)
                l_i = l_i + tl.sum(p, axis = 1)
                p_signed = p * cog_sign if COG_MODE != 0 else p

                if HAS_DROPOUT:
                    keep = tl.rand(head_seed, (offs_m[:, None] * N_k + offs_n[None, :]).to(tl.int32)) > dropout_p
                    p_drop = tl.where(keep, p_signed * inv_keep_prob, 0.0)
                else:
                    p_drop = p_signed

                v_tile = tl.load(
                    v_base + offs_n[:, None].to(tl.int64) * D_V + offs_dv[None, :],
                    mask = n_ok[:, None] & dv_ok[None, :], other = 0.0
                )
                acc_o += tl.dot(p_drop.to(v_tile.dtype), v_tile, input_precision = DOT_PREC)

            lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.where(l_i > 0.0, l_i, 1.0)), float('inf'))
            inv_l = tl.where(l_i > 0.0, 1.0 / tl.where(l_i > 0.0, l_i, 1.0), 0.0)
            tl.store(l_base + offs_m, lse, mask = m_ok)
            tl.store(
                o_base + offs_m[:, None].to(tl.int64) * D_V + offs_dv[None, :],
                (acc_o * inv_l[:, None]).to(O_ptr.dtype.element_ty),
                mask = m_ok[:, None] & dv_ok[None, :]
            )

    @triton.jit
    def _triton_mlp_flash_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, Delta_ptr, W_flat, B_flat, meta_ptr,
        Mask_ptr, Bias_ptr, RelW_ptr, RelBank_ptr, CogMask_ptr,
        dQ_ptr, dW_part, dB_part, dBias_ptr, dRelW_ptr, dRelBank_ptr, scratch_ptr,
        N_q, N_k, H_q, H_kv, H_k, H1, depth, max_H, total_w, total_b, num_slots,
        eff_scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
        rel_max_dist, prefix_kv,
        dropout_p, inv_keep_prob, rng_seed,
        D_V: tl.constexpr, DV_PAD: tl.constexpr,
        DEPTH_IS_2: tl.constexpr, ACT0: tl.constexpr,
        PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, COG_MODE: tl.constexpr,
        NEED_DQ: tl.constexpr, NEED_DW: tl.constexpr, NEED_DB: tl.constexpr,
        NEED_DBIAS: tl.constexpr, BIAS_BCAST: tl.constexpr,
        NEED_DREL_W: tl.constexpr, NEED_DREL_BANK: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        slot = tl.program_id(0)
        head_q = tl.program_id(1)
        batch_idx = tl.program_id(2)

        group_size = H_q // H_kv
        head_kv = (head_q % H_kv) if GQA_MOD else (head_q // group_size)
        head_k = head_q if H_k == H_q else head_kv
        head_mlp = head_q if PER_HEAD else 0

        q_off = (batch_idx * H_q + head_q).to(tl.int64) * N_q
        k_off = (batch_idx * H_k + head_k).to(tl.int64) * N_k
        v_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
        rel_w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q

        q_base = Q_ptr + q_off * H1
        k_base = K_ptr + k_off * H1
        v_base = V_ptr + v_off * D_V
        do_base = dO_ptr + q_off * D_V
        l_base = L_ptr + q_off
        delta_base = Delta_ptr + q_off
        w_head = W_flat + head_mlp.to(tl.int64) * total_w
        b_head = B_flat + head_mlp.to(tl.int64) * total_b

        dq_head = dQ_ptr + q_off * H1
        global_slot = (batch_idx * H_q + head_q).to(tl.int64) * num_slots + slot
        dw_slot = dW_part + global_slot * total_w
        db_slot = dB_part + global_slot * total_b

        b2_val = tl.load(b_head) if DEPTH_IS_2 else 0.0
        act0_rt = ACT0 if DEPTH_IS_2 else tl.load(meta_ptr + 4)
        planes_per_slot = (2 * (depth - 1) + 3).to(tl.int64)
        slot_stride = 256 + planes_per_slot * 64 * max_H
        score_buf = scratch_ptr + global_slot * slot_stride
        sg_base = score_buf + 256

        num_q_tiles = tl.cdiv(N_q, BLOCK_M)
        causal_offset = N_k - N_q
        offs_dv = tl.arange(0, DV_PAD)
        dv_ok = offs_dv < D_V
        offs_8 = tl.arange(0, 8)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        head_cog_2d = _mlp_cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)[:, None]

        db2_acc = 0.0

        for q_tile in range(slot, num_q_tiles, num_slots):
            q_block = (num_q_tiles - 1 - q_tile) if HAS_CAUSAL else q_tile
            q_start = q_block * BLOCK_M
            offs_m = q_start + tl.arange(0, BLOCK_M)
            m_ok = offs_m < N_q

            do_tile = tl.load(do_base + offs_m[:, None].to(tl.int64) * D_V + offs_dv[None, :], mask = m_ok[:, None] & dv_ok[None, :], other = 0.0)
            lse_m = tl.load(l_base + offs_m, mask = m_ok, other = float('inf'))
            delta_m = tl.load(delta_base + offs_m, mask = m_ok, other = 0.0)

            q_end = tl.minimum(q_start + BLOCK_M, N_q)
            k_lo = (tl.maximum(0, q_start + causal_offset - window_size + 1) // BLOCK_N) * BLOCK_N if HAS_WINDOW else 0
            k_hi = tl.minimum(N_k, q_end + causal_offset) if HAS_CAUSAL else N_k

            for k_start in range(k_lo, k_hi, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                n_ok = offs_n < N_k

                if DEPTH_IS_2:
                    raw = _mlp2_score_tile(q_base, k_base, w_head, b2_val, offs_m, m_ok, offs_n, n_ok, H1, BLOCK_M, BLOCK_N, ACT0)
                else:
                    offs_p = tl.arange(0, 64)
                    m_sub = offs_p // 16
                    k_idx = k_start + (offs_p % 16)
                    k_idx_ok = k_idx < N_k
                    for sub in range(0, 4):
                        q_idx = q_start + sub * 4 + m_sub
                        s_sub = _deep_mlp_fwd_p64(q_base, k_base, w_head, b_head, meta_ptr, sg_base, q_idx, q_idx < N_q, k_idx, k_idx_ok, H1, depth, max_H, act0_rt, 64, BLOCK_H, DOT_PREC)
                        tl.store(score_buf + sub * 64 + offs_p, s_sub)
                    tl.debug_barrier()
                    offs_16 = tl.arange(0, 16)
                    raw = tl.load(score_buf + offs_16[:, None] * 16 + offs_16[None, :])
                    tl.debug_barrier()

                s_pre = raw * eff_scale
                if HAS_BIAS:
                    b_offs = batch_idx.to(tl.int64) * bias_sb + head_q.to(tl.int64) * bias_sh + offs_m[:, None].to(tl.int64) * bias_sq + offs_n[None, :].to(tl.int64)
                    s_pre = s_pre + tl.load(Bias_ptr + b_offs, mask = m_ok[:, None] & n_ok[None, :], other = 0.0)
                rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
                if HAS_REL_PROJ:
                    rel_b = _load_rel_proj_tile(
                        RelW_ptr, RelBank_ptr, rel_w_head_base,
                        offs_m[:, None], offs_n[None, :], m_ok[:, None] & n_ok[None, :], rel_overlap,
                        N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R
                    )
                    s_pre = s_pre + rel_b

                if HAS_SOFTCLAMP:
                    t_c = _triton_tanh(s_pre * inv_softclamp)
                    sec2 = 1.0 - t_c * t_c
                    s_log2 = (softclamp * t_c) * LOG2E_C
                else:
                    sec2 = 1.0
                    s_log2 = s_pre * LOG2E_C

                valid = m_ok[:, None] & n_ok[None, :] & (lse_m[:, None] < float('inf'))
                if HAS_CAUSAL:
                    valid = valid & (offs_n[None, :] <= offs_m[:, None] + causal_offset)
                if HAS_WINDOW:
                    valid = valid & (offs_n[None, :] >= offs_m[:, None] + causal_offset - window_size + 1)
                if HAS_KEY_MASK:
                    km = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + offs_n, mask = n_ok, other = 0) != 0
                    valid = valid & km[None, :]
                if HAS_FULL_MASK:
                    m_offs = batch_idx.to(tl.int64) * mask_sb + head_q.to(tl.int64) * mask_sh + offs_m[:, None].to(tl.int64) * mask_sq + offs_n[None, :].to(tl.int64)
                    fm = tl.load(Mask_ptr + m_offs, mask = m_ok[:, None] & n_ok[None, :], other = 0) != 0
                    valid = valid & fm

                cog_sign, s_mag = _mlp_cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE)
                p = tl.where(valid, tl.exp2(s_mag - lse_m[:, None]), 0.0)
                if COG_MODE != 0:
                    p = p * cog_sign

                v_tile = tl.load(v_base + offs_n[:, None].to(tl.int64) * D_V + offs_dv[None, :], mask = n_ok[:, None] & dv_ok[None, :], other = 0.0)
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision = DOT_PREC)

                if HAS_DROPOUT:
                    keep = tl.rand(head_seed, (offs_m[:, None] * N_k + offs_n[None, :]).to(tl.int32)) > dropout_p
                    dp_eff = tl.where(keep, dp * inv_keep_prob, 0.0)
                else:
                    dp_eff = dp

                ds_pre = tl.where(valid, _mlp_cog_ds(p, dp_eff, delta_m[:, None], sec2, COG_MODE), 0.0)

                if HAS_BIAS and NEED_DBIAS:
                    b_offs = batch_idx.to(tl.int64) * bias_sb + head_q.to(tl.int64) * bias_sh + offs_m[:, None].to(tl.int64) * bias_sq + offs_n[None, :].to(tl.int64)
                    if BIAS_BCAST:
                        tl.atomic_add(dBias_ptr + b_offs, ds_pre, mask = m_ok[:, None] & n_ok[None, :])
                    else:
                        tl.store(dBias_ptr + b_offs, ds_pre, mask = m_ok[:, None] & n_ok[None, :])

                if HAS_REL_PROJ and (NEED_DREL_W or NEED_DREL_BANK):
                    if rel_overlap:
                        _bwd_rel_proj_tile(
                            RelW_ptr, RelBank_ptr, dRelW_ptr, dRelBank_ptr,
                            ds_pre, rel_w_head_base, offs_m, m_ok, offs_n, valid,
                            N_q, causal_offset, prefix_kv, rel_max_dist,
                            REL_R, NEED_DREL_W, NEED_DREL_BANK
                        )

                draw = ds_pre * eff_scale

                if DEPTH_IS_2:
                    if NEED_DB:
                        db2_acc += tl.sum(draw)
                    if NEED_DQ or NEED_DW:
                        for c_base in range(0, H1, 8):
                            c_idx = c_base + offs_8
                            c_ok = c_idx < H1
                            q_c = tl.load(q_base + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = m_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                            k_c = tl.load(k_base + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = n_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                            w_c = tl.load(w_head + c_idx, mask = c_ok, other = 0.0).to(tl.float32)
                            dq_add, dw_add = _mlp2_bwd_chunk8_dq_dw(draw, q_c, k_c, w_c, BLOCK_M, BLOCK_N, ACT0, NEED_DQ, NEED_DW)
                            if NEED_DQ:
                                dq_offs = offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :]
                                dq_old = tl.load(dq_head + dq_offs, mask = m_ok[:, None] & c_ok[None, :], other = 0.0)
                                tl.store(dq_head + dq_offs, dq_old + dq_add, mask = m_ok[:, None] & c_ok[None, :])
                            if NEED_DW:
                                dw_old = tl.load(dw_slot + c_idx, mask = c_ok, other = 0.0)
                                tl.store(dw_slot + c_idx, dw_old + dw_add, mask = c_ok)
                else:
                    if NEED_DQ or NEED_DW or NEED_DB:
                        offs_16 = tl.arange(0, 16)
                        tl.store(score_buf + offs_16[:, None] * 16 + offs_16[None, :], draw)
                        tl.debug_barrier()
                        offs_p = tl.arange(0, 64)
                        m_sub = offs_p // 16
                        k_idx = k_start + (offs_p % 16)
                        k_idx_ok = k_idx < N_k
                        k_rows = k_start + offs_16
                        k_rows_ok = k_rows < N_k
                        rows_4 = tl.arange(0, 4)
                        for sub in range(0, 4):
                            d_sub = tl.load(score_buf + sub * 64 + offs_p)
                            q_idx = q_start + sub * 4 + m_sub
                            q_rows = q_start + sub * 4 + rows_4
                            _deep_mlp_bwd_p64(
                                d_sub, q_base, k_base, w_head, b_head, meta_ptr,
                                dq_head, k_base, dw_slot, db_slot, sg_base,
                                q_idx, q_idx < N_q, k_idx, k_idx_ok,
                                q_rows, q_rows < N_q, k_rows, k_rows_ok,
                                H1, depth, max_H, act0_rt, 64, 4, 16, BLOCK_H, DOT_PREC,
                                NEED_DQ, False, False, NEED_DW, NEED_DB
                            )
                        tl.debug_barrier()

        if DEPTH_IS_2 and NEED_DB:
            old_b = tl.load(db_slot)
            tl.store(db_slot, old_b + db2_acc)

    @triton.jit
    def _triton_mlp_flash_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, Delta_ptr, W_flat, B_flat, meta_ptr,
        Mask_ptr, Bias_ptr, RelW_ptr, RelBank_ptr, CogMask_ptr,
        dK_ptr, dV_ptr, scratch_ptr,
        N_q, N_k, H_q, H_kv, H_k, H1, depth, max_H, total_w, total_b, num_slots,
        eff_scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
        rel_max_dist, prefix_kv,
        dropout_p, inv_keep_prob, rng_seed,
        D_V: tl.constexpr, DV_PAD: tl.constexpr,
        DEPTH_IS_2: tl.constexpr, ACT0: tl.constexpr,
        PER_HEAD: tl.constexpr, GQA_MOD: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, COG_MODE: tl.constexpr,
        NEED_DK: tl.constexpr, NEED_DV: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr, DOT_PREC: tl.constexpr
    ):
        slot = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        group_size = H_q // H_kv
        v_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
        v_base = V_ptr + v_off * D_V
        dv_base = dV_ptr + v_off * D_V

        act0_rt = ACT0 if DEPTH_IS_2 else tl.load(meta_ptr + 4)
        planes_per_slot = (2 * (depth - 1) + 3).to(tl.int64)
        global_slot = (batch_idx * H_kv + head_kv).to(tl.int64) * num_slots + slot
        slot_stride = 256 + planes_per_slot * 64 * max_H
        score_buf = scratch_ptr + global_slot * slot_stride
        sg_base = score_buf + 256

        num_k_tiles = tl.cdiv(N_k, BLOCK_N)
        causal_offset = N_k - N_q
        offs_dv = tl.arange(0, DV_PAD)
        dv_ok = offs_dv < D_V
        offs_8 = tl.arange(0, 8)

        for k_tile in range(slot, num_k_tiles, num_slots):
            k_start = k_tile * BLOCK_N
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_ok = offs_n < N_k

            if HAS_KEY_MASK:
                km = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + offs_n, mask = n_ok, other = 0) != 0
                n_valid = n_ok & km
            else:
                n_valid = n_ok

            v_tile = tl.load(v_base + offs_n[:, None].to(tl.int64) * D_V + offs_dv[None, :], mask = n_ok[:, None] & dv_ok[None, :], other = 0.0)
            dv_acc = tl.zeros([BLOCK_N, DV_PAD], dtype = tl.float32)

            k_end = tl.minimum(k_start + BLOCK_N, N_k)
            q_lo = (tl.maximum(0, k_start - causal_offset) // BLOCK_M) * BLOCK_M if HAS_CAUSAL else 0
            q_hi = tl.minimum(N_q, k_end - 1 - causal_offset + window_size) if HAS_WINDOW else N_q

            for g in range(0, group_size):
                head_q = (g * H_kv + head_kv) if GQA_MOD else (head_kv * group_size + g)
                head_cog_2d = _mlp_cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)[:, None]
                head_k = head_q if H_k == H_q else head_kv
                head_mlp = head_q if PER_HEAD else 0

                q_off = (batch_idx * H_q + head_q).to(tl.int64) * N_q
                k_off = (batch_idx * H_k + head_k).to(tl.int64) * N_k
                rel_w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q
                q_base = Q_ptr + q_off * H1
                k_base = K_ptr + k_off * H1
                do_base = dO_ptr + q_off * D_V
                l_base = L_ptr + q_off
                delta_base = Delta_ptr + q_off
                w_head = W_flat + head_mlp.to(tl.int64) * total_w
                b_head = B_flat + head_mlp.to(tl.int64) * total_b
                dk_head = dK_ptr + k_off * H1
                b2_val = tl.load(b_head) if DEPTH_IS_2 else 0.0
                head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE

                for q_start in range(q_lo, q_hi, BLOCK_M):
                    offs_m = q_start + tl.arange(0, BLOCK_M)
                    m_ok = offs_m < N_q

                    do_tile = tl.load(do_base + offs_m[:, None].to(tl.int64) * D_V + offs_dv[None, :], mask = m_ok[:, None] & dv_ok[None, :], other = 0.0)
                    lse_m = tl.load(l_base + offs_m, mask = m_ok, other = float('inf'))
                    delta_m = tl.load(delta_base + offs_m, mask = m_ok, other = 0.0)

                    if DEPTH_IS_2:
                        raw = _mlp2_score_tile(q_base, k_base, w_head, b2_val, offs_m, m_ok, offs_n, n_ok, H1, BLOCK_M, BLOCK_N, ACT0)
                    else:
                        offs_p = tl.arange(0, 64)
                        m_sub = offs_p // 16
                        k_idx = k_start + (offs_p % 16)
                        k_idx_ok = k_idx < N_k
                        for sub in range(0, 4):
                            q_idx = q_start + sub * 4 + m_sub
                            s_sub = _deep_mlp_fwd_p64(q_base, k_base, w_head, b_head, meta_ptr, sg_base, q_idx, q_idx < N_q, k_idx, k_idx_ok, H1, depth, max_H, act0_rt, 64, BLOCK_H, DOT_PREC)
                            tl.store(score_buf + sub * 64 + offs_p, s_sub)
                        tl.debug_barrier()
                        offs_16 = tl.arange(0, 16)
                        raw = tl.load(score_buf + offs_16[:, None] * 16 + offs_16[None, :])
                        tl.debug_barrier()

                    s_pre = raw * eff_scale
                    if HAS_BIAS:
                        b_offs = batch_idx.to(tl.int64) * bias_sb + head_q.to(tl.int64) * bias_sh + offs_m[:, None].to(tl.int64) * bias_sq + offs_n[None, :].to(tl.int64)
                        s_pre = s_pre + tl.load(Bias_ptr + b_offs, mask = m_ok[:, None] & n_ok[None, :], other = 0.0)
                    if HAS_REL_PROJ:
                        rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ)
                        rel_b = _load_rel_proj_tile(
                            RelW_ptr, RelBank_ptr, rel_w_head_base,
                            offs_m[:, None], offs_n[None, :], m_ok[:, None] & n_ok[None, :], rel_overlap,
                            N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R
                        )
                        s_pre = s_pre + rel_b

                    if HAS_SOFTCLAMP:
                        t_c = _triton_tanh(s_pre * inv_softclamp)
                        sec2 = 1.0 - t_c * t_c
                        s_log2 = (softclamp * t_c) * LOG2E_C
                    else:
                        sec2 = 1.0
                        s_log2 = s_pre * LOG2E_C

                    valid = m_ok[:, None] & n_valid[None, :] & (lse_m[:, None] < float('inf'))
                    if HAS_CAUSAL:
                        valid = valid & (offs_n[None, :] <= offs_m[:, None] + causal_offset)
                    if HAS_WINDOW:
                        valid = valid & (offs_n[None, :] >= offs_m[:, None] + causal_offset - window_size + 1)
                    if HAS_FULL_MASK:
                        m_offs = batch_idx.to(tl.int64) * mask_sb + head_q.to(tl.int64) * mask_sh + offs_m[:, None].to(tl.int64) * mask_sq + offs_n[None, :].to(tl.int64)
                        fm = tl.load(Mask_ptr + m_offs, mask = m_ok[:, None] & n_ok[None, :], other = 0) != 0
                        valid = valid & fm

                    cog_sign, s_mag = _mlp_cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE)
                    p = tl.where(valid, tl.exp2(s_mag - lse_m[:, None]), 0.0)
                    if COG_MODE != 0:
                        p = p * cog_sign

                    if HAS_DROPOUT:
                        keep = tl.rand(head_seed, (offs_m[:, None] * N_k + offs_n[None, :]).to(tl.int32)) > dropout_p
                        p_drop = tl.where(keep, p * inv_keep_prob, 0.0)
                    else:
                        p_drop = p

                    if NEED_DV:
                        dv_acc += tl.dot(tl.trans(p_drop.to(do_tile.dtype)), do_tile, input_precision = DOT_PREC)

                    if NEED_DK:
                        dp = tl.dot(do_tile, tl.trans(v_tile), input_precision = DOT_PREC)
                        if HAS_DROPOUT:
                            dp_eff = tl.where(keep, dp * inv_keep_prob, 0.0)
                        else:
                            dp_eff = dp
                        draw = tl.where(valid, _mlp_cog_ds(p, dp_eff, delta_m[:, None], sec2, COG_MODE) * eff_scale, 0.0)

                        if DEPTH_IS_2:
                            draw_t = tl.trans(draw)
                            for c_base in range(0, H1, 8):
                                c_idx = c_base + offs_8
                                c_ok = c_idx < H1
                                q_c = tl.load(q_base + offs_m[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = m_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                                k_c = tl.load(k_base + offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :], mask = n_ok[:, None] & c_ok[None, :], other = 0.0).to(tl.float32)
                                w_c = tl.load(w_head + c_idx, mask = c_ok, other = 0.0).to(tl.float32)
                                dk_add = _mlp2_bwd_chunk8_dk(draw_t, q_c, k_c, w_c, BLOCK_N, BLOCK_M, ACT0)
                                dk_offs = offs_n[:, None].to(tl.int64) * H1 + c_idx[None, :]
                                dk_old = tl.load(dk_head + dk_offs, mask = n_ok[:, None] & c_ok[None, :], other = 0.0)
                                tl.store(dk_head + dk_offs, dk_old + dk_add, mask = n_ok[:, None] & c_ok[None, :])
                        else:
                            offs_16 = tl.arange(0, 16)
                            tl.store(score_buf + offs_16[:, None] * 16 + offs_16[None, :], draw)
                            tl.debug_barrier()
                            offs_p = tl.arange(0, 64)
                            m_sub = offs_p // 16
                            k_idx = k_start + (offs_p % 16)
                            k_idx_ok = k_idx < N_k
                            k_rows = k_start + offs_16
                            k_rows_ok = k_rows < N_k
                            rows_4 = tl.arange(0, 4)
                            for sub in range(0, 4):
                                d_sub = tl.load(score_buf + sub * 64 + offs_p)
                                q_idx = q_start + sub * 4 + m_sub
                                q_rows = q_start + sub * 4 + rows_4
                                _deep_mlp_bwd_p64(
                                    d_sub, q_base, k_base, w_head, b_head, meta_ptr,
                                    q_base, dk_head, w_head, b_head, sg_base,
                                    q_idx, q_idx < N_q, k_idx, k_idx_ok,
                                    q_rows, q_rows < N_q, k_rows, k_rows_ok,
                                    H1, depth, max_H, act0_rt, 64, 4, 16, BLOCK_H, DOT_PREC,
                                    False, True, False, False, False
                                )
                            tl.debug_barrier()

            if NEED_DV:
                tl.store(
                    dv_base + offs_n[:, None].to(tl.int64) * D_V + offs_dv[None, :],
                    dv_acc.to(dV_ptr.dtype.element_ty),
                    mask = n_ok[:, None] & dv_ok[None, :]
                )

# autograd wrappers & public entrypoints

DOT_PREC = 'ieee'

if HAS_TRITON:
    @triton.jit
    def _triton_ld_dropout_mask_kernel(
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
        keep = tl.rand(head_seed, ((q_start + offs_m)[:, None] * N_k + (k_start + offs_n)[None, :]).to(tl.int32)) > dropout_p
        val = tl.where(keep, inv_keep_prob, 0.0)
        base = ((batch_idx * H_q + head_q).to(tl.int64) * q_tile + offs_m[:, None]) * k_tile + offs_n[None, :]
        tl.store(Out_ptr + base, val, mask = in_b)

def _pick_deep_block_h(max_h: int) -> int:
    return 16 if max_h <= 16 else 32

# Triton-local differentiable chunked/tiled helpers for JVP and higher-order AD

def _triton_ld_expand_heads(t: Tensor, heads: int, gqa_mod_layout: bool) -> Tensor:
    kv_heads = t.shape[1]
    if kv_heads == heads:
        return t
    pattern = 'b hkv n d -> b (g hkv) n d' if gqa_mod_layout else 'b hkv n d -> b (hkv g) n d'
    return repeat(t, pattern, g = heads // kv_heads)

def _triton_ld_eval_tile(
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

def _triton_ld_pairwise_chunked(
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
    kf = _triton_ld_expand_heads(k_proj.float(), heads, gqa_mod_layout)

    chunks = []
    for q_start in range(0, m, q_bucket):
        q_end = min(m, q_start + q_bucket)
        chunk = _triton_ld_eval_tile(qf[:, :, q_start:q_end], kf, w_flat, b_flat, spec, rest_layout)
        chunks.append(chunk * sign_scale if spec.negate else chunk)

    return torch.cat(chunks, dim = -2) if len(chunks) > 1 else chunks[0]

def _triton_ld_tile_mask(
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

def _triton_ld_dropout_tile(
    batch: int, heads: int, q_start: int, q_end: int, k_start: int, k_end: int,
    k_len: int, dropout_p: float, rng_seed: int, device: torch.device
) -> Tensor:
    q_tile = q_end - q_start
    k_tile = k_end - k_start
    inv_keep = 1.0 / (1.0 - dropout_p)
    with raw_kernel_context():
        out = torch.empty((batch, heads, q_tile, k_tile), dtype = torch.float32, device = device)
        _triton_ld_dropout_mask_kernel[(heads, batch)](
            out, q_start, k_start, q_tile, k_tile, k_len, heads,
            float(dropout_p), float(inv_keep), int(rng_seed),
            BLOCK_M = next_pow2_ge16(q_tile), BLOCK_N = next_pow2_ge16(k_tile), num_warps = 4
        )
        return out

def _triton_ld_flash_tiled(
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
    dropout_p: float,
    rng_seed: int,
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
    kf = _triton_ld_expand_heads(k_proj.float(), heads, gqa_mod_layout)
    vf = _triton_ld_expand_heads(v.float(), heads, gqa_mod_layout)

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

            sim = _triton_ld_eval_tile(qc, kc, w_flat, b_flat, spec, rest_layout) * eff_scale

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

            valid = _triton_ld_tile_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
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
            if dropout_p > 0.:
                p_eff = p_eff * _triton_ld_dropout_tile(batch, heads, q_start, q_end, k_start, k_end, k_len, dropout_p, rng_seed, device)
            acc = acc * alpha + einsum(p_eff, vc, 'b h i j, b h j d -> b h i d')
            m_val = new_m

        l_safe = torch.where(l_val == 0.0, 1.0, l_val)
        out_chunks.append((acc / l_safe).to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

class TritonLearnedDistancePairwise(torch.autograd.Function):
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
            q_raw = unwrap_primal(q_proj).contiguous()
            k_raw = unwrap_primal(k_proj).contiguous()
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()

            batch, heads, m, h1 = shape(q_raw, 'b h m c')
            _, k_heads, n, _ = shape(k_raw, 'b hk n c', b = batch, c = h1)
            out = torch.empty((batch, heads, m, n), device = q_raw.device, dtype = torch.float32)

            sign_scale = -1.0 if spec.negate else 1.0
            meta_tensor = None

            if m > 0 and n > 0:
                if spec.depth == 2:
                    block_m, block_n = 32, 32
                    grid = (ceil_div(m, block_m), ceil_div(n, block_n), batch * heads)
                    _triton_pairwise_mlp2_fwd_kernel[grid](
                        q_raw, k_raw, w_raw, b_raw, out,
                        m, n, heads, k_heads, h1, sign_scale,
                        ACT0 = spec.act_ids[0], PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                        BLOCK_M = block_m, BLOCK_N = block_n, num_warps = 4
                    )
                else:
                    meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                    max_h = max(spec.hidden_dims)
                    total_w, total_b = w_raw.shape[-1], b_raw.shape[-1]
                    total_tiles = ceil_div(m, 4) * ceil_div(n, 16)
                    max_slots = max(1, (16 * 1024 * 1024) // max(1, batch * heads * 2 * 64 * max_h * 4))
                    num_slots = max(1, min(total_tiles, max_slots, 64))
                    scratch = torch.empty((batch * heads * num_slots, 2, 64, max_h), device = q_raw.device, dtype = torch.float32)

                    _triton_pairwise_deep_fwd_kernel[(num_slots, batch * heads)](
                        q_raw, k_raw, w_raw, b_raw, meta_tensor, out, scratch,
                        m, n, heads, k_heads, h1, spec.depth, max_h, total_w, total_b, num_slots, sign_scale,
                        PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                        BLOCK_H = _pick_deep_block_h(max_h), DOT_PREC = DOT_PREC,
                        num_warps = 4, num_stages = 1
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
            return _triton_ld_pairwise_chunked(q_i, k_i, w_i, b_i, spec, rest_layout, gqa_mod_layout)

        t_out = eval_jvp_via_vjp(fn, (q_proj, k_proj, w_flat, b_flat), (tq, tk, tw, tb), out)
        return t_out, None

    @staticmethod
    def backward(ctx, grad_out: Tensor, _):
        q_proj, k_proj, w_flat, b_flat, meta_tensor, _ = ctx.saved_tensors
        spec, rest_layout, gqa_mod_layout = ctx.meta
        need_dq, need_dk, need_dw, need_db = ctx.needs_input_grad[:4]

        if needs_higher_order(q_proj, k_proj, w_flat, b_flat, grad_out):
            def fn(q_i, k_i, w_i, b_i):
                return _triton_ld_pairwise_chunked(q_i, k_i, w_i, b_i, spec, rest_layout, gqa_mod_layout)

            dq, dk, dw, db = eval_vjp(
                fn,
                (q_proj, k_proj, w_flat, b_flat),
                grad_out.float(),
                (need_dq, need_dk, need_dw, need_db)
            )
            return dq, dk, dw, db, None, None, None

        with raw_kernel_context():
            q_raw = unwrap_primal(q_proj).contiguous()
            k_raw = unwrap_primal(k_proj).contiguous()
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

            _, dummy_f32 = dummy_buffers(q_raw.device)
            dq = dk = dw = db = None

            if spec.depth == 2:
                block_m, block_n = 32, 32
                if need_dq or need_dw:
                    num_q_tiles = ceil_div(m, block_m)
                    dq_f32 = torch.empty((batch, heads, m, h1), device = q_raw.device, dtype = torch.float32) if need_dq else dummy_f32
                    dw_part = torch.empty((batch, heads, num_q_tiles, h1), device = q_raw.device, dtype = torch.float32) if need_dw else dummy_f32
                    _triton_pairwise_mlp2_bwd_dq_dw_kernel[(num_q_tiles, ceil_div(h1, 8), batch * heads)](
                        grad_out_f32, q_raw, k_raw, w_raw, dq_f32, dw_part,
                        m, n, heads, k_heads, h1, num_q_tiles, sign_scale,
                        ACT0 = spec.act_ids[0], PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                        NEED_DQ = need_dq, NEED_DW = need_dw,
                        BLOCK_M = block_m, BLOCK_N = block_n, num_warps = 4
                    )
                    if need_dq:
                        dq = dq_f32.to(q_raw.dtype)
                    if need_dw:
                        dw = dw_part.sum(dim = (0, 2)) if spec.per_head else dw_part.sum(dim = (0, 1, 2)).unsqueeze(0)

                if need_db:
                    db_raw = (grad_out_f32 * sign_scale).sum(dim = (0, 2, 3)) if spec.per_head else (grad_out_f32 * sign_scale).sum().reshape(1)
                    db = db_raw.reshape_as(b_raw)

                if need_dk:
                    dk_f32 = torch.empty((batch, k_heads, n, h1), device = k_raw.device, dtype = torch.float32)
                    _triton_pairwise_mlp2_bwd_dk_kernel[(ceil_div(n, block_n), ceil_div(h1, 8), batch * k_heads)](
                        grad_out_f32, q_raw, k_raw, w_raw, dk_f32,
                        m, n, heads, k_heads, h1, sign_scale,
                        ACT0 = spec.act_ids[0], PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                        BLOCK_M = block_m, BLOCK_N = block_n, num_warps = 4
                    )
                    dk = dk_f32.to(k_raw.dtype)
            else:
                if not exists(meta_tensor):
                    meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                max_h = max(spec.hidden_dims)
                total_w, total_b = w_raw.shape[-1], b_raw.shape[-1]
                planes_per_slot = 2 * (spec.depth - 1) + 3
                bytes_per_slot = (planes_per_slot * 64 * max_h + (total_w if need_dw else 0) + (total_b if need_db else 0)) * 4
                max_slots = max(1, (32 * 1024 * 1024) // max(1, batch * heads * bytes_per_slot))
                num_slots = max(1, min(ceil_div(m, 4), max_slots, 32))

                dq_f32 = torch.zeros((batch, heads, m, h1), device = q_raw.device, dtype = torch.float32) if need_dq else dummy_f32
                dk_f32 = torch.zeros((batch, k_heads, n, h1), device = k_raw.device, dtype = torch.float32) if need_dk else dummy_f32
                dw_part = torch.zeros((batch, heads, num_slots, total_w), device = q_raw.device, dtype = torch.float32) if need_dw else dummy_f32
                db_part = torch.zeros((batch, heads, num_slots, total_b), device = q_raw.device, dtype = torch.float32) if need_db else dummy_f32
                scratch = torch.empty((batch * heads * num_slots, planes_per_slot, 64, max_h), device = q_raw.device, dtype = torch.float32)

                _triton_pairwise_deep_bwd_kernel[(num_slots, batch * heads)](
                    grad_out_f32, q_raw, k_raw, w_raw, b_raw, meta_tensor,
                    dq_f32, dk_f32, dw_part, db_part, scratch,
                    m, n, heads, k_heads, h1, spec.depth, max_h, total_w, total_b, num_slots, sign_scale,
                    PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                    NEED_DQ = need_dq, NEED_DK = need_dk, NEED_DW = need_dw, NEED_DB = need_db,
                    BLOCK_H = _pick_deep_block_h(max_h), DOT_PREC = DOT_PREC,
                    num_warps = 4, num_stages = 1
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

def triton_learned_distance_pairwise(
    q: Tensor,
    k: Tensor,
    spec: FusableMLPSpec,
    *,
    gqa_mod_layout: bool = True
) -> Tensor:
    assert_triton_learned_distance_available()
    orig_dtype = torch.promote_types(q.dtype, k.dtype)
    q_proj, k_proj = project_qk_layer1(q, k, spec, gqa_mod_layout = gqa_mod_layout)
    w_flat, b_flat, rest_layout = pack_mlp_rest(spec, q.device)
    out = TritonLearnedDistancePairwise.apply(q_proj, k_proj, w_flat, b_flat, spec, rest_layout, gqa_mod_layout)[0]
    return out.to(orig_dtype)

class TritonLearnedDistanceFlashAttention(torch.autograd.Function):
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
        dropout_p: float,
        rng_seed: int,
        softclamp_value: float,
        window_size: int,
        gqa_mod_layout: bool,
        cog: PreparedCogSigned
    ):
        with raw_kernel_context():
            q_raw = unwrap_primal(q_proj).contiguous()
            k_raw = unwrap_primal(k_proj).contiguous()
            v_raw = unwrap_primal(v).contiguous()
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
            inv_keep_prob = (1.0 / (1.0 - dropout_p)) if dropout_p > 0. else 1.0
            rel_w_f32 = rearrange(unwrap_primal(rel_w), 'b h n r -> b h r n').float().contiguous() if (pos.has_rel_proj and exists(rel_w)) else pos.tensors[4]
            rel_bank_f32 = unwrap_primal(rel_bank).float().contiguous() if (pos.has_rel_proj and exists(rel_bank)) else pos.tensors[5]

            out = torch.empty((batch, heads, q_len, dim_v), device = q_raw.device, dtype = q_raw.dtype)
            lse = torch.empty((batch, heads, q_len), device = q_raw.device, dtype = torch.float32)
            dummy_u8, dummy_f32 = dummy_buffers(q_raw.device)
            dummy_i32 = torch.empty(1, dtype = torch.int32, device = q_raw.device)

            depth_is_2 = (spec.depth == 2)
            block_m, block_n = (32, 32) if depth_is_2 else (16, 16)
            dv_pad = next_pow2_ge16(dim_v)
            max_h = max(spec.hidden_dims)
            total_w, total_b = w_raw.shape[-1], b_raw.shape[-1]
            num_q_tiles = ceil_div(q_len, block_m)
            stages = 2 if depth_is_2 else 1

            meta_tensor = None
            if depth_is_2:
                num_slots = num_q_tiles
                scratch = dummy_f32
            else:
                meta_tensor = build_mlp_meta_tensor(spec.act_ids[0], rest_layout, q_raw.device)
                slot_elems = 256 + 2 * 64 * max_h
                max_slots = max(1, (16 * 1024 * 1024) // max(1, batch * heads * slot_elems * 4))
                num_slots = max(1, min(num_q_tiles, max_slots, 32))
                scratch = torch.empty((batch * heads * num_slots * slot_elems,), device = q_raw.device, dtype = torch.float32)

            _triton_mlp_flash_fwd_kernel[(num_slots, heads, batch)](
                q_raw, k_raw, v_raw, w_raw, b_raw, default(meta_tensor, dummy_i32),
                default(mask_raw, dummy_u8), default(bias_f32, dummy_f32), default(sink_f32, dummy_f32),
                default(rel_w_f32, dummy_f32), default(rel_bank_f32, dummy_f32), default(cog.mask_u8, dummy_u8),
                out, lse, scratch,
                q_len, k_len, heads, kv_heads, k_heads, h1, spec.depth, max_h, total_w, total_b, num_slots,
                eff_scale, float(softclamp_value), inv_softclamp, int(window_size),
                *mask_strides, *bias_strides,
                pos.rel_max_dist, pos.prefix_kv,
                float(dropout_p), inv_keep_prob, rng_seed,
                D_V = dim_v, DV_PAD = dv_pad,
                DEPTH_IS_2 = depth_is_2, ACT0 = spec.act_ids[0] if depth_is_2 else 0,
                PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                HAS_CAUSAL = causal, HAS_WINDOW = window_size > 0,
                HAS_KEY_MASK = exists(mask_raw) and not is_full_mask,
                HAS_FULL_MASK = exists(mask_raw) and is_full_mask,
                HAS_BIAS = exists(bias_f32), HAS_SOFTCLAMP = softclamp_value > 0.,
                HAS_SINK = exists(sink_f32), SINK_PER_QUERY = sink_per_query,
                HAS_REL_PROJ = pos.has_rel_proj, REL_R = max(1, pos.rel_r),
                HAS_DROPOUT = dropout_p > 0., COG_MODE = cog.cog_mode,
                BLOCK_M = block_m, BLOCK_N = block_n,
                BLOCK_H = _pick_deep_block_h(max_h), DOT_PREC = DOT_PREC,
                num_warps = 4, num_stages = stages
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
            pos, spec, rest_layout, causal, scale, dropout_p, rng_seed, softclamp_value, window_size, gqa_mod_layout, cog
        ) = inputs
        out, lse, meta_tensor, sink_f32, bias_f32, rel_w_f32, rel_bank_f32 = output
        ctx.mark_non_differentiable(*filter(exists, (lse, meta_tensor, sink_f32, bias_f32, rel_w_f32, rel_bank_f32)))

        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        eff_scale = (-float(scale)) if spec.negate else float(scale)
        inv_keep_prob = (1.0 / (1.0 - dropout_p)) if dropout_p > 0. else 1.0
        saved = (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            meta_tensor, out, lse, mask_u8, bias_f32, sink_f32, rel_w_f32, rel_bank_f32, cog.mask_u8
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = (
            spec, rest_layout, causal, eff_scale, float(dropout_p), inv_keep_prob, rng_seed,
            float(softclamp_value), int(window_size), gqa_mod_layout,
            is_full_mask, mask_strides, bias_strides, bias_is_broadcast, bias_meta,
            sink_logits.dtype if exists(sink_logits) else None, sink_per_query, pos, cog
        )

    @staticmethod
    def jvp(ctx, tq, tk, tv, tw, tb, tsink, tbias, trw, trb, *_):
        (
            q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
            _, out, _, mask_u8, _, _, _, _, _
        ) = ctx.saved_for_forward
        (
            spec, rest_layout, causal, eff_scale, dropout_p, _, rng_seed,
            softclamp_value, window_size, gqa_mod_layout,
            is_full_mask, _, _, _, _, _, _, pos, cog
        ) = ctx.meta

        def tiled_fn(q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i):
            return _triton_ld_flash_tiled(
                q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i,
                mask_u8, is_full_mask, causal, eff_scale, dropout_p, rng_seed, softclamp_value, window_size,
                gqa_mod_layout, pos, spec, rest_layout, cog.cog_mode, cog.mask_bool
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
            spec, rest_layout, causal, eff_scale, dropout_p, inv_keep_prob, rng_seed,
            softclamp_value, window_size, gqa_mod_layout,
            is_full_mask, mask_strides, bias_strides, bias_is_broadcast, bias_meta,
            sink_dtype, sink_per_query, pos, cog
        ) = ctx.meta

        need_dq, need_dk, need_dv, need_dw, need_db, need_sink, need_dbias, need_drel_w, need_drel_bank = ctx.needs_input_grad[:9]
        need_drel_w = bool(pos.has_rel_proj and need_drel_w)
        need_drel_bank = bool(pos.has_rel_proj and need_drel_bank)

        if needs_higher_order(q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank, grad_out):
            def tiled_fn(q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i):
                return _triton_ld_flash_tiled(
                    q_i, k_i, v_i, w_i, b_i, s_i, ab_i, rw_i, rb_i,
                    mask_u8, is_full_mask, causal, eff_scale, dropout_p, rng_seed, softclamp_value, window_size,
                    gqa_mod_layout, pos, spec, rest_layout, cog.cog_mode, cog.mask_bool
                )

            grads = eval_vjp(
                tiled_fn,
                (q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank),
                grad_out.to(q_proj.dtype),
                (need_dq, need_dk, need_dv, need_dw, need_db, need_sink, need_dbias, need_drel_w, need_drel_bank)
            )
            return (*grads,) + (None,) * 17

        with raw_kernel_context():
            q_raw = unwrap_primal(q_proj).contiguous()
            k_raw = unwrap_primal(k_proj).contiguous()
            v_raw = unwrap_primal(v).contiguous()
            w_raw = unwrap_primal(w_flat).float().contiguous()
            b_raw = unwrap_primal(b_flat).float().contiguous()
            out_raw = unwrap_primal(out).contiguous()
            grad_out_raw = unwrap_primal(grad_out).to(q_raw.dtype).contiguous()

            batch, heads, q_len, h1 = shape(q_raw, 'b h n c')
            _, k_heads, k_len, _ = shape(k_raw, 'b hk nk c')
            _, kv_heads, _, dim_v = shape(v_raw, 'b hkv nk dv')

            dummy_u8, dummy_f32 = dummy_buffers(q_raw.device)
            dummy_i32 = torch.empty(1, dtype = torch.int32, device = q_raw.device)
            inv_softclamp = (1.0 / softclamp_value) if softclamp_value > 0. else 0.0
            dv_pad = next_pow2_ge16(dim_v)
            depth_is_2 = (spec.depth == 2)
            block_m, block_n = (32, 32) if depth_is_2 else (16, 16)
            max_h = max(spec.hidden_dims)
            total_w, total_b = w_raw.shape[-1], b_raw.shape[-1]
            planes_per_slot = 2 * (spec.depth - 1) + 3
            block_h = _pick_deep_block_h(max_h)
            stages = 2 if depth_is_2 else 1

            delta_vec = torch.empty((batch, heads, q_len), device = q_raw.device, dtype = torch.float32)
            _triton_mlp_flash_bwd_delta_kernel[(ceil_div(q_len, 32), batch * heads)](
                out_raw, grad_out_raw, delta_vec, q_len, D_V = dim_v, DV_PAD = dv_pad, BLOCK_M = 32, num_warps = 4
            )

            dq = dk = dv = dw = db = grad_sink = grad_bias = grad_rel_w = grad_rel_bank = None

            if need_dq or need_dw or need_db or need_dbias or need_drel_w or need_drel_bank:
                num_q_tiles = ceil_div(q_len, block_m)
                slot_elems_bwd = 256 + planes_per_slot * 64 * max_h
                bytes_per_slot = (
                    (0 if depth_is_2 else slot_elems_bwd)
                    + (total_w if need_dw else 0)
                    + (total_b if need_db else 0)
                ) * 4
                if bytes_per_slot > 0:
                    max_slots = max(1, (32 * 1024 * 1024) // max(1, batch * heads * bytes_per_slot))
                    num_slots = max(1, min(num_q_tiles, max_slots, 32))
                else:
                    num_slots = num_q_tiles

                dq_f32 = torch.zeros((batch, heads, q_len, h1), device = q_raw.device, dtype = torch.float32) if need_dq else dummy_f32
                dw_part = torch.zeros((batch, heads, num_slots, total_w), device = q_raw.device, dtype = torch.float32) if need_dw else dummy_f32
                db_part = torch.zeros((batch, heads, num_slots, total_b), device = q_raw.device, dtype = torch.float32) if need_db else dummy_f32
                dbias_f32 = torch.zeros_like(bias_f32) if (exists(bias_f32) and need_dbias) else dummy_f32
                d_rel_w_f32 = torch.zeros((batch, heads, pos.rel_r, q_len), device = q_raw.device, dtype = torch.float32) if need_drel_w else dummy_f32
                d_rel_bank_f32 = torch.zeros((pos.rel_r, pos.rel_max_dist), device = q_raw.device, dtype = torch.float32) if need_drel_bank else dummy_f32
                scratch = (
                    dummy_f32 if depth_is_2 else
                    torch.empty((batch * heads * num_slots * slot_elems_bwd,), device = q_raw.device, dtype = torch.float32)
                )

                _triton_mlp_flash_bwd_dq_kernel[(num_slots, heads, batch)](
                    q_raw, k_raw, v_raw, grad_out_raw, lse, delta_vec, w_raw, b_raw, default(meta_tensor, dummy_i32),
                    default(mask_u8, dummy_u8), default(bias_f32, dummy_f32),
                    default(rel_w_f32, dummy_f32), default(rel_bank_f32, dummy_f32), default(cog_u8, dummy_u8),
                    dq_f32, dw_part, db_part, dbias_f32, d_rel_w_f32, d_rel_bank_f32, scratch,
                    q_len, k_len, heads, kv_heads, k_heads, h1, spec.depth, max_h, total_w, total_b, num_slots,
                    eff_scale, softclamp_value, inv_softclamp, window_size,
                    *mask_strides, *bias_strides,
                    pos.rel_max_dist, pos.prefix_kv,
                    dropout_p, inv_keep_prob, rng_seed,
                    D_V = dim_v, DV_PAD = dv_pad,
                    DEPTH_IS_2 = depth_is_2, ACT0 = spec.act_ids[0] if depth_is_2 else 0,
                    PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                    HAS_CAUSAL = causal, HAS_WINDOW = window_size > 0,
                    HAS_KEY_MASK = exists(mask_u8) and not is_full_mask,
                    HAS_FULL_MASK = exists(mask_u8) and is_full_mask,
                    HAS_BIAS = exists(bias_f32), HAS_SOFTCLAMP = softclamp_value > 0.,
                    HAS_REL_PROJ = pos.has_rel_proj, REL_R = max(1, pos.rel_r),
                    HAS_DROPOUT = dropout_p > 0., COG_MODE = cog.cog_mode,
                    NEED_DQ = need_dq, NEED_DW = need_dw, NEED_DB = need_db,
                    NEED_DBIAS = bool(exists(bias_f32) and need_dbias), BIAS_BCAST = bias_is_broadcast,
                    NEED_DREL_W = need_drel_w, NEED_DREL_BANK = need_drel_bank,
                    BLOCK_M = block_m, BLOCK_N = block_n,
                    BLOCK_H = block_h, DOT_PREC = DOT_PREC,
                    num_warps = 4, num_stages = stages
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
                    grad_rel_w = restore_grad(rearrange(d_rel_w_f32, 'b h r n -> b h n r'), pos.rel_w_meta)
                if need_drel_bank:
                    grad_rel_bank = restore_grad(d_rel_bank_f32, pos.rel_bank_meta)

            if need_dk or need_dv:
                num_k_tiles = ceil_div(k_len, block_n)
                if depth_is_2:
                    num_slots_k = num_k_tiles
                    scratch_k = dummy_f32
                else:
                    slot_elems_k = 256 + planes_per_slot * 64 * max_h
                    max_slots_k = max(1, (32 * 1024 * 1024) // max(1, batch * kv_heads * slot_elems_k * 4))
                    num_slots_k = max(1, min(num_k_tiles, max_slots_k, 32))
                    scratch_k = torch.empty((batch * kv_heads * num_slots_k * slot_elems_k,), device = q_raw.device, dtype = torch.float32)

                dk_f32 = torch.zeros((batch, k_heads, k_len, h1), device = k_raw.device, dtype = torch.float32) if need_dk else dummy_f32
                dv_out = torch.empty_like(v_raw) if need_dv else v_raw.new_empty(1)

                _triton_mlp_flash_bwd_dkv_kernel[(num_slots_k, kv_heads, batch)](
                    q_raw, k_raw, v_raw, grad_out_raw, lse, delta_vec, w_raw, b_raw, default(meta_tensor, dummy_i32),
                    default(mask_u8, dummy_u8), default(bias_f32, dummy_f32),
                    default(rel_w_f32, dummy_f32), default(rel_bank_f32, dummy_f32), default(cog_u8, dummy_u8),
                    dk_f32, dv_out, scratch_k,
                    q_len, k_len, heads, kv_heads, k_heads, h1, spec.depth, max_h, total_w, total_b, num_slots_k,
                    eff_scale, softclamp_value, inv_softclamp, window_size,
                    *mask_strides, *bias_strides,
                    pos.rel_max_dist, pos.prefix_kv,
                    dropout_p, inv_keep_prob, rng_seed,
                    D_V = dim_v, DV_PAD = dv_pad,
                    DEPTH_IS_2 = depth_is_2, ACT0 = spec.act_ids[0] if depth_is_2 else 0,
                    PER_HEAD = spec.per_head, GQA_MOD = gqa_mod_layout,
                    HAS_CAUSAL = causal, HAS_WINDOW = window_size > 0,
                    HAS_KEY_MASK = exists(mask_u8) and not is_full_mask,
                    HAS_FULL_MASK = exists(mask_u8) and is_full_mask,
                    HAS_BIAS = exists(bias_f32), HAS_SOFTCLAMP = softclamp_value > 0.,
                    HAS_REL_PROJ = pos.has_rel_proj, REL_R = max(1, pos.rel_r),
                    HAS_DROPOUT = dropout_p > 0., COG_MODE = cog.cog_mode,
                    NEED_DK = need_dk, NEED_DV = need_dv,
                    BLOCK_M = block_m, BLOCK_N = block_n,
                    BLOCK_H = block_h, DOT_PREC = DOT_PREC,
                    num_warps = 4, num_stages = stages
                )
                if need_dk:
                    dk = dk_f32.to(k_raw.dtype)
                if need_dv:
                    dv = dv_out

            if exists(sink_f32) and need_sink:
                grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, sink_per_query, sink_dtype, cog.cog_mode, cog.mask_bool)

            return (dq, dk, dv, dw, db, grad_sink, grad_bias, grad_rel_w, grad_rel_bank) + (None,) * 17

def triton_learned_distance_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mlp: FusableMLPSpec | object,
    *,
    causal: bool = False,
    scale: float | None = None,
    dropout_p: float = 0.,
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
    assert_triton_learned_distance_available()
    assert is_valid_triton_device(q.device)
    assert all(t.device == q.device and t.dtype == q.dtype for t in (q, k, v))
    assert is_supported_triton_dtype(q.dtype, q.device)
    assert 0. <= dropout_p < 1.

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
        batch, heads, q_len, k_len, dim_qk, dim_qk, pos_emb_prefix_kv, q.device,
        transpose_rel_w = True
    )
    cog = prepare_cog_signed(cog_signed, heads, q.device)

    return TritonLearnedDistanceFlashAttention.apply(
        q_proj, k_proj, v, w_flat, b_flat, sink_logits, attn_bias, rel_w, rel_bank,
        mask_u8, is_full_mask, mask_strides, bias_strides, bias_is_broadcast, bias_meta, pos,
        spec, rest_layout, causal, attn_scale, float(dropout_p), sample_rng_seed(float(dropout_p)),
        softclamp, window, gqa_mod_layout, cog
    )[0]
