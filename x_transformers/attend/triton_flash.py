from __future__ import annotations

import os
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from einops import rearrange
from torch_einops_utils import cast_tensor
from torch_einops_utils.shape import shape, size, exists, default

from x_transformers.attend.flash_utils import (
    CogSignedSpec,
    DualPolarPosEmb,
    DualRotaryPosEmb,
    LOG2E,
    PreparedCogSigned,
    PreparedPosEmb,
    PreparedScoreMode,
    DIST_MODE_EUCLIDEAN_SQ,
    DIST_MODE_EUCLIDEAN,
    DIST_MODE_MINKOWSKI_SIM,
    DIST_MODE_MINKOWSKI_SQ,
    DIST_MODE_MINKOWSKI_GEOD,
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_MINKOWSKI,
    default_score_scale,
    is_minkowski_score_mode,
    add_optional,
    apply_pos_emb_fallback,
    assert_valid_pos_cutoff,
    ceil_div,
    check_flash_shapes,
    check_lucid_shapes,
    compute_sink_grad,
    detach_optional,
    dummy_buffers,
    dummy_i32_buffer,
    eval_jvp_via_vjp,
    eval_vjp,
    needs_autograd,
    needs_higher_order,
    next_pow2_ge16,
    normalize_attn_bias,
    normalize_flash_mask,
    normalize_pope_bias,
    normalize_sink,
    normalize_talking_heads,
    pos_emb_buffers,
    prepare_cog_signed,
    prepare_lucid_decode,
    prepare_pos_emb,
    prepare_score_mode,
    raw_kernel_context,
    restore_curv_grad,
    restore_grad,
    tensor_meta,
    unpack_dual_polar_biases,
    unpack_polar_pair,
    unwrap_optional_primal,
    unwrap_primal,
    validate_flash_qkv,
    zero_output_with_grad
)
from x_transformers.attend.grad_mask import (
    GM_NONE,
    GradMask,
    GradMaskInput,
    all_valid_grad_masks,
    has_any_grad_mask,
    pack_grad_masks,
    resolve_grad_masks
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# triton flash attention, talking heads, and lucid

# constants

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# configs

@dataclass(frozen = True)
class FlashConfig:
    is_full_mask: bool
    mask_strides: tuple[int, int, int]
    bias_strides: tuple[int, int, int]
    bias_is_broadcast: bool
    bias_meta: tuple[torch.Size, torch.dtype] | None
    causal: bool
    scale: float
    dropout_p: float
    softclamp_value: float
    window_size: int
    gqa_mod_layout: bool
    pos: PreparedPosEmb = PreparedPosEmb()
    score: PreparedScoreMode = PreparedScoreMode()
    cog: PreparedCogSigned = PreparedCogSigned()
    grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None] = (None, None, None, None)

    @property
    def inv_softclamp(self) -> float:
        return (1.0 / self.softclamp_value) if self.softclamp_value > 0. else 0.0

    @property
    def inv_keep_prob(self) -> float:
        return (1.0 / (1.0 - self.dropout_p)) if self.dropout_p > 0. else 1.0

    def runtime_args(self, rng_seed: int, include_dropout: bool = True) -> tuple:
        base = (
            self.scale, self.softclamp_value, self.inv_softclamp, self.window_size,
            *self.mask_strides, *self.bias_strides
        )
        return (*base, self.dropout_p, self.inv_keep_prob, rng_seed) if include_dropout else base

    def pos_runtime_args(self) -> tuple:
        p = self.pos
        return (p.pos_q_sb, p.pos_k_sb, p.rel_max_dist, p.prefix_kv, max(0, p.pos_max_past))

    def span_runtime_args(self) -> tuple:
        p = self.pos
        return (p.span_q_sb, p.span_k_sb, p.bias_id_q_sb)

    def score_kernel_flags(self) -> dict:
        s = self.score
        return dict(
            SCORE_MODE = s.score_mode,
            CURV_IS_TENSOR = s.curv_is_tensor,
            CURV_PER_HEAD = s.curv_per_head
        )

    def pos_kernel_flags(self) -> dict:
        p = self.pos
        return dict(
            HAS_ROTARY = p.has_rotary,
            HAS_DUAL_ROTARY = p.has_dual_rotary,
            HAS_POPE = p.has_pope,
            HAS_DUAL_POPE = p.has_dual_pope,
            HAS_POPE_BIAS = p.has_pope_bias,
            HAS_POPE_INTER_BIAS = p.has_pope_inter_bias,
            POPE_INTRA_BIAS_MODE = p.pope_intra_bias_mode,
            NUM_INTRA_BIASES = p.num_intra_biases,
            HAS_REL_PROJ = p.has_rel_proj,
            REL_R = max(1, p.rel_r),
            HAS_POS_CUTOFF = p.has_pos_cutoff,
            HAS_QK_POS_CUTOFF = p.has_qk_pos_cutoff
        )

    def kernel_flags(self, has_mask: bool, has_bias: bool, include_dropout: bool = True) -> dict:
        flags = dict(
            HAS_CAUSAL = self.causal,
            HAS_WINDOW = self.window_size > 0,
            HAS_KEY_MASK = has_mask and not self.is_full_mask,
            HAS_FULL_MASK = has_mask and self.is_full_mask,
            HAS_BIAS = has_bias,
            HAS_SOFTCLAMP = self.softclamp_value > 0.,
            GQA_MOD_LAYOUT = self.gqa_mod_layout,
            COG_MODE = self.cog.cog_mode
        )

        if include_dropout:
            flags['HAS_DROPOUT'] = self.dropout_p > 0.

        return flags

@dataclass(frozen = True)
class SavedFlashMeta:
    config: FlashConfig
    rng_seed: int
    sink_per_query: bool
    sink_dtype: torch.dtype | None
    pre_meta: tuple[torch.Size, torch.dtype] | None = None
    post_meta: tuple[torch.Size, torch.dtype] | None = None
    ps_meta: tuple[torch.Size, torch.dtype] | None = None

# helpers & capability checks

def is_triton_interpret() -> bool:
    return os.environ.get('TRITON_INTERPRET') == '1'

def is_triton_flash_available() -> bool:
    if not HAS_TRITON:
        return False

    has_gpu = torch.cuda.is_available() or (hasattr(torch, 'xpu') and torch.xpu.is_available())
    return has_gpu or is_triton_interpret()

def assert_triton_flash_available():
    assert HAS_TRITON, 'triton is required for triton flash attention'
    assert is_triton_flash_available(), 'CUDA / ROCm / XPU (or TRITON_INTERPRET=1) is required for triton flash attention'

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

def reduce_talking_heads_grad(partials: Tensor, heads: int, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    return restore_grad(partials[:, :heads, :heads].sum(dim = 0), meta)

def can_use_triton_flash(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    dropout: float = 0.,
    training: bool = False,
    talking_heads: bool = False,
    l2_distance: bool = False,
    l2_distance_antipodal: bool = False,
    minkowski_curvature: float | Tensor | None = None,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False,
    cog_signed: CogSignedSpec = False,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    rel_proj_pos_bias = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0,
    causal: bool | None = None,
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None
) -> bool:
    if exists(rel_pos_emb_max_past) and causal is False:
        return False

    if not is_triton_flash_available() or not is_valid_triton_device(q.device) or not (0. <= dropout < 1.):
        return False

    if not (k.device == q.device == v.device and is_supported_triton_dtype(q.dtype, q.device) and k.dtype == q.dtype == v.dtype):
        return False

    dims = check_flash_shapes(
        q, k, v,
        max_dim = 256,
        max_talking_heads = 64,
        talking_heads = talking_heads,
        mask = mask,
        attn_bias = attn_bias,
        allow_bias = True,
        allow_rel_proj_talking = True,
        l2_distance = l2_distance,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_curvature = minkowski_curvature,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal,
        cog_signed = cog_signed,
        rotary_pos_emb = rotary_pos_emb,
        context_rotary_pos_emb = context_rotary_pos_emb,
        polar_pos_emb = polar_pos_emb,
        rel_proj_pos_bias = rel_proj_pos_bias,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb,
        rel_pos_emb_max_past = rel_pos_emb_max_past,
        pos_emb_prefix_kv = pos_emb_prefix_kv
    )
    if not exists(dims):
        return False
    batch, heads, q_len, _, _ = dims
    k_len = k.shape[-2]
    return all_valid_grad_masks((grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias), batch, heads, q_len, k_len, q.device)

def can_use_triton_lucid(k: Tensor, v: Tensor) -> bool:
    return (
        is_triton_flash_available()
        and is_valid_triton_device(k.device)
        and v.device == k.device
        and is_supported_triton_dtype(k.dtype, k.device)
        and k.dtype == v.dtype
        and check_lucid_shapes(k, v, max_dim = 256)
    )

# triton kernels

if HAS_TRITON:

    LOG2E_C = tl.constexpr(LOG2E)
    TWO_LOG2E_C = tl.constexpr(2.0 * LOG2E)
    RNG_HEAD_STRIDE = tl.constexpr(1000003)

    # primitives

    @triton.jit
    def _tanh(x):
        e = tl.exp2(-tl.abs(x) * TWO_LOG2E_C)
        pos = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0.0, pos, -pos)

    @triton.jit
    def _load_tile(ptr, row_base, offs_r, r_valid, offs_d, D: tl.constexpr):
        offs = (row_base + offs_r[:, None]) * D + offs_d[None, :]
        mask = r_valid[:, None] & (offs_d[None, :] < D)
        return tl.load(ptr + offs, mask = mask, other = 0.0)

    @triton.jit
    def _store_tile(ptr, row_base, offs_r, r_valid, offs_d, val, D: tl.constexpr):
        offs = (row_base + offs_r[:, None]) * D + offs_d[None, :]
        mask = r_valid[:, None] & (offs_d[None, :] < D)
        tl.store(ptr + offs, val, mask = mask)

    @triton.jit
    def _map_q_to_kv(head_q, H_kv, group_size, GQA_MOD_LAYOUT: tl.constexpr):
        return (head_q % H_kv) if GQA_MOD_LAYOUT else (head_q // group_size)

    @triton.jit
    def _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT: tl.constexpr):
        return (g * H_kv + head_kv) if GQA_MOD_LAYOUT else (head_kv * group_size + g)

    @triton.jit
    def _lpt_q_block(pid_m, N_q, BLOCK_M: tl.constexpr, HAS_CAUSAL: tl.constexpr):
        return (tl.cdiv(N_q, BLOCK_M) - 1 - pid_m) if HAS_CAUSAL else pid_m

    @triton.jit
    def _k_bounds(q_start, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, N_q, N_k, window_size, HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr):
        causal_offset = N_k - N_q
        q_end = tl.minimum(q_start + BLOCK_M, N_q)
        k_lo = (tl.maximum(0, q_start + causal_offset - window_size + 1) // BLOCK_N) * BLOCK_N if HAS_WINDOW else 0
        k_hi = tl.minimum(N_k, q_end + causal_offset) if HAS_CAUSAL else N_k
        return k_lo, k_hi

    @triton.jit
    def _q_bounds(k_start, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, N_q, N_k, window_size, HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr):
        causal_offset = N_k - N_q
        k_end = tl.minimum(k_start + BLOCK_N, N_k)
        q_lo = (tl.maximum(0, k_start - causal_offset) // BLOCK_M) * BLOCK_M if HAS_CAUSAL else 0
        q_hi = tl.minimum(N_q, k_end - 1 - causal_offset + window_size) if HAS_WINDOW else N_q
        return q_lo, q_hi

    @triton.jit
    def _strided_offset(batch_idx, head, q_pos, k_pos, sb, sh, sq):
        return (
            batch_idx.to(tl.int64) * sb
            + head.to(tl.int64) * sh
            + q_pos.to(tl.int64) * sq
            + k_pos.to(tl.int64)
        )

    @triton.jit
    def _dropout_keep(head_seed, q_pos, k_pos, N_k, dropout_p):
        return tl.rand(head_seed, (q_pos * N_k + k_pos).to(tl.int32)) > dropout_p

    @triton.jit
    def _softplus(x):
        return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.where(x > 20.0, 0.0, x))))

    @triton.jit
    def _load_rotary_cs(Cos_ptr, Sin_ptr, batch_idx, offs_r, r_valid, cs_sb, D_HALF: tl.constexpr):
        offs_h = tl.arange(0, D_HALF)
        offs = batch_idx.to(tl.int64) * cs_sb + offs_r[:, None].to(tl.int64) * D_HALF + offs_h[None, :]
        c = tl.load(Cos_ptr + offs, mask = r_valid[:, None], other = 1.0)
        s = tl.load(Sin_ptr + offs, mask = r_valid[:, None], other = 0.0)
        return c, s

    @triton.jit
    def _load_dual_rotary_cs(Cos_ptr, Sin_ptr, batch_idx, offs_r, r_valid, cs_sb, seq_len, LANE: tl.constexpr, D_HALF: tl.constexpr):
        offs_h = tl.arange(0, D_HALF)
        lane_off = (tl.full((), 1, dtype = tl.int64) * seq_len * D_HALF) if LANE == 1 else 0
        offs = batch_idx.to(tl.int64) * cs_sb + lane_off + offs_r[:, None].to(tl.int64) * D_HALF + offs_h[None, :]
        c = tl.load(Cos_ptr + offs, mask = r_valid[:, None], other = 1.0)
        s = tl.load(Sin_ptr + offs, mask = r_valid[:, None], other = 0.0)
        return c, s

    @triton.jit
    def _load_tail_rotary_cs(Cos_ptr, Sin_ptr, batch_idx, cs_sb, seq_len, IS_DUAL: tl.constexpr, D_HALF: tl.constexpr):
        offs_h = tl.arange(0, D_HALF)
        row_off = (2 if IS_DUAL else 1) * tl.full((), 1, dtype = tl.int64) * seq_len * D_HALF
        offs = batch_idx.to(tl.int64) * cs_sb + row_off + offs_h
        c = tl.load(Cos_ptr + offs)
        s = tl.load(Sin_ptr + offs)
        return c, s

    @triton.jit
    def _load_tail_pope_theta(
        Freqs_ptr, Bias_ptr, batch_idx, head_q, offs_dk,
        freq_sb, seq_len, IS_DUAL: tl.constexpr, D_QK: tl.constexpr, SUB_BIAS: tl.constexpr,
    ):
        d_valid = offs_dk < D_QK
        row_off = (2 if IS_DUAL else 1) * tl.full((), 1, dtype = tl.int64) * seq_len * D_QK
        f_offs = batch_idx.to(tl.int64) * freq_sb + row_off + offs_dk
        theta = tl.load(Freqs_ptr + f_offs, mask = d_valid, other = 0.0)
        if SUB_BIAS:
            b = tl.load(Bias_ptr + head_q.to(tl.int64) * D_QK + offs_dk, mask = d_valid, other = 0.0)
            theta = theta - b
        return theta

    @triton.jit
    def _load_span_ids(Span_ptr, batch_idx, offs_r, r_valid, span_sb):
        offs = batch_idx.to(tl.int64) * span_sb + offs_r.to(tl.int64)
        return tl.load(Span_ptr + offs, mask = r_valid, other = -1)

    @triton.jit
    def _apply_rope(x, c, s, BLOCK_R: tl.constexpr, D_PAD: tl.constexpr, INVERSE: tl.constexpr):
        x0, x1 = tl.split(tl.reshape(x.to(tl.float32), (BLOCK_R, D_PAD // 2, 2)))
        if INVERSE:
            y0 = x0 * c + x1 * s
            y1 = x1 * c - x0 * s
        else:
            y0 = x0 * c - x1 * s
            y1 = x1 * c + x0 * s
        return tl.reshape(tl.join(y0, y1), (BLOCK_R, D_PAD))

    @triton.jit
    def _load_pope_theta(
        Freqs_ptr, Bias_ptr, batch_idx, head_q, offs_r, r_valid, offs_dk,
        freq_sb, D_QK: tl.constexpr, SUB_BIAS: tl.constexpr,
    ):
        d_valid = offs_dk < D_QK
        f_offs = batch_idx.to(tl.int64) * freq_sb + offs_r[:, None].to(tl.int64) * D_QK + offs_dk[None, :]
        theta = tl.load(Freqs_ptr + f_offs, mask = r_valid[:, None] & d_valid[None, :], other = 0.0)
        if SUB_BIAS:
            b = tl.load(Bias_ptr + head_q.to(tl.int64) * D_QK + offs_dk, mask = d_valid, other = 0.0)
            theta = theta - b[None, :]
        return theta

    @triton.jit
    def _load_dual_pope_theta(
        Freqs_ptr, Bias_ptr, BiasId_ptr, batch_idx, head_q, H_q, offs_r, r_valid, offs_dk,
        freq_sb, bias_id_sb, seq_len, LANE: tl.constexpr, D_QK: tl.constexpr,
        BIAS_MODE: tl.constexpr,
    ):
        d_valid = offs_dk < D_QK
        lane_off = (tl.full((), 1, dtype = tl.int64) * seq_len * D_QK) if LANE == 1 else 0
        f_offs = batch_idx.to(tl.int64) * freq_sb + lane_off + offs_r[:, None].to(tl.int64) * D_QK + offs_dk[None, :]
        theta = tl.load(Freqs_ptr + f_offs, mask = r_valid[:, None] & d_valid[None, :], other = 0.0)
        if BIAS_MODE == 1:
            b = tl.load(Bias_ptr + head_q.to(tl.int64) * D_QK + offs_dk, mask = d_valid, other = 0.0)
            theta = theta - b[None, :]
        elif BIAS_MODE == 2:
            bid = tl.load(BiasId_ptr + batch_idx.to(tl.int64) * bias_id_sb + offs_r.to(tl.int64), mask = r_valid, other = -1)
            b_valid = (bid[:, None] >= 0) & d_valid[None, :]
            safe_bid = tl.maximum(bid, 0).to(tl.int64)
            b = tl.load(Bias_ptr + (safe_bid[:, None] * H_q + head_q.to(tl.int64)) * D_QK + offs_dk[None, :], mask = b_valid, other = 0.0)
            theta = theta - b
        return theta

    @triton.jit
    def _pope_mu_only(x_raw, r_valid, offs_dk, D_QK: tl.constexpr):
        valid_mask = r_valid[:, None] & (offs_dk[None, :] < D_QK)
        return tl.where(valid_mask, _softplus(x_raw.to(tl.float32)), 0.0)

    @triton.jit
    def _pope_from_mu(mu, theta, out_dtype: tl.constexpr):
        return (mu * tl.cos(theta)).to(out_dtype), (mu * tl.sin(theta)).to(out_dtype)

    @triton.jit
    def _pope_cs_full(x_raw, theta, r_valid, offs_dk, D_QK: tl.constexpr, out_dtype: tl.constexpr):
        valid_mask = r_valid[:, None] & (offs_dk[None, :] < D_QK)
        mu = tl.where(valid_mask, _softplus(x_raw.to(tl.float32)), 0.0)
        cos_t = tl.cos(theta)
        sin_t = tl.sin(theta)
        return mu, cos_t, sin_t, (mu * cos_t).to(out_dtype), (mu * sin_t).to(out_dtype)

    @triton.jit
    def _pope_mu_cs(x_raw, theta, r_valid, offs_dk, D_QK: tl.constexpr, out_dtype: tl.constexpr):
        mu, _, _, c, s = _pope_cs_full(x_raw, theta, r_valid, offs_dk, D_QK, out_dtype)
        return mu, c, s

    @triton.jit
    def _eval_rel_proj_bias(
        RelW_ptr, RelBank_ptr, w_head_base,
        q_pos, k_pos, in_bounds,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        REL_R: tl.constexpr,
        pos_max_past = 0, HAS_POS_CUTOFF: tl.constexpr = False,
    ):
        rel_dist = (q_pos + causal_offset) - k_pos
        eff_max_dist = tl.minimum(rel_max_dist, pos_max_past + 1) if HAS_POS_CUTOFF else rel_max_dist
        d_ok = in_bounds & (k_pos >= prefix_kv) & (rel_dist >= 0) & (rel_dist < eff_max_dist)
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
    def _bwd_rel_proj_tile(
        RelW_ptr, RelBank_ptr, dRelW_ptr, dRelBank_ptr,
        ds, w_head_base, offs_m, m_valid, offs_n, valid,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        REL_R: tl.constexpr, DO_REL_W: tl.constexpr, DO_REL_BANK: tl.constexpr,
        pos_max_past = 0, HAS_POS_CUTOFF: tl.constexpr = False,
    ):
        rel_dist = (offs_m[:, None] + causal_offset) - offs_n[None, :]
        eff_max_dist = tl.minimum(rel_max_dist, pos_max_past + 1) if HAS_POS_CUTOFF else rel_max_dist
        d_ok = valid & (offs_n[None, :] >= prefix_kv) & (rel_dist >= 0) & (rel_dist < eff_max_dist)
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
    def _pope_qk_dot(a_c, a_s, b_c, b_s):
        return tl.dot(a_c, tl.trans(b_c), input_precision = 'ieee') + tl.dot(a_s, tl.trans(b_s), input_precision = 'ieee')

    @triton.jit
    def _triton_asinh_nonneg(z):
        return tl.log(z + tl.sqrt(z * z + 1.0))

    @triton.jit
    def _triton_asinh_over_x(z):
        near_zero = z < 1e-3
        safe_z = tl.where(near_zero, 1.0, z)
        z2 = z * z
        return tl.where(near_zero, 1.0 - z2 * (1.0 / 6.0) + (z2 * z2) * (3.0 / 40.0), _triton_asinh_nonneg(safe_z) / safe_z)

    @triton.jit
    def _triton_geod_dd_dc(lorentz_dist, z, c, inv_sqrt_1pz2):
        # d(d_H)/dc at fixed d_L, using 4-term Taylor series for z < 0.1 to avoid 0/0 cancellation
        near_zero = z < 0.1
        safe_c = tl.where(near_zero, 1.0, c)
        safe_z = tl.where(near_zero, 1.0, z)
        z2 = z * z
        poly = 1.0 - z2 * (0.9 - z2 * (0.80357143 - z2 * 0.72916667))
        taylor = -(lorentz_dist * lorentz_dist * lorentz_dist) * (1.0 / 24.0) * poly
        exact = (lorentz_dist / (2.0 * safe_c)) * (inv_sqrt_1pz2 - _triton_asinh_nonneg(safe_z) / safe_z)
        return tl.where(near_zero, taylor, exact)

    @triton.jit
    def _get_curv(
        Curv_ptr, head_q, curv_scalar,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        if SCORE_MODE == 2 or SCORE_MODE >= 4:
            if CURV_IS_TENSOR:
                return tl.load(Curv_ptr + (head_q if CURV_PER_HEAD else 0))
            return curv_scalar
        return 0.0

    @triton.jit
    def _eval_raw_score(dot, a_sq, u_a, b_sq, u_b, curv, SCORE_MODE: tl.constexpr):
        if SCORE_MODE == 1:
            return 2.0 * dot - a_sq[:, None] - b_sq[None, :]
        if SCORE_MODE == 2:
            num = a_sq[:, None] + b_sq[None, :] + (curv * a_sq[:, None]) * b_sq[None, :]
            den = 1.0 + u_a[:, None] * u_b[None, :]
            return dot - num / den
        if SCORE_MODE == 3:
            sum_sq = a_sq[:, None] + b_sq[None, :]
            two_dot = 2.0 * dot
            d_plus = tl.sqrt(tl.maximum(sum_sq + two_dot, 0.0) + 1e-6)
            d_minus = tl.sqrt(tl.maximum(sum_sq - two_dot, 0.0) + 1e-6)
            return d_plus - d_minus
        if SCORE_MODE >= 4:
            num = a_sq[:, None] + b_sq[None, :] + (curv * a_sq[:, None]) * b_sq[None, :]
            den = 1.0 + u_a[:, None] * u_b[None, :]
            two_hyp = 2.0 * (num / den)
            two_dot = 2.0 * dot
            d_minus = tl.sqrt(tl.maximum(two_hyp - two_dot, 0.0) + 1e-6)
            half_sc = 0.5 * tl.sqrt(curv)
            g_minus = d_minus * _triton_asinh_over_x(half_sc * d_minus)
            if SCORE_MODE == 5:
                return -g_minus
            d_plus = tl.sqrt(tl.maximum(two_hyp + two_dot, 0.0) + 1e-6)
            return d_plus * _triton_asinh_over_x(half_sc * d_plus) - g_minus
        return dot

    @triton.jit
    def _antipodal_bwd_weights(dot, a_sq, b_sq):
        sum_sq = a_sq[:, None] + b_sq[None, :]
        two_dot = 2.0 * dot
        sp = sum_sq + two_dot
        sm = sum_sq - two_dot
        gp = tl.where(sp > 0.0, 1.0 / tl.sqrt(tl.maximum(sp, 0.0) + 1e-6), 0.0)
        gm = tl.where(sm > 0.0, 1.0 / tl.sqrt(tl.maximum(sm, 0.0) + 1e-6), 0.0)
        return gp + gm, gm - gp

    @triton.jit
    def _minkowski_dc_factor(a_sq, u_a, b_sq, u_b):
        diff = a_sq[:, None] * u_b[None, :] - b_sq[None, :] * u_a[:, None]
        prod = u_a[:, None] * u_b[None, :]
        p1 = prod + 1.0
        return (diff * diff) / (2.0 * prod * p1 * p1)

    @triton.jit
    def _minkowski_geod_bwd_weights(dot, a_sq, u_a, b_sq, u_b, curv, IS_ANTIPODAL: tl.constexpr, DO_DCURV: tl.constexpr):
        num = a_sq[:, None] + b_sq[None, :] + (curv * a_sq[:, None]) * b_sq[None, :]
        den = 1.0 + u_a[:, None] * u_b[None, :]
        two_hyp = 2.0 * (num / den)
        two_dot = 2.0 * dot
        sm = two_hyp - two_dot
        dm = tl.sqrt(tl.maximum(sm, 0.0) + 1e-6)
        half_sc = 0.5 * tl.sqrt(curv)
        zm = half_sc * dm
        inv_rm = 1.0 / tl.sqrt(1.0 + zm * zm)
        gm = tl.where(sm > 0.0, inv_rm / dm, 0.0)

        if IS_ANTIPODAL:
            sp = two_hyp + two_dot
            dp = tl.sqrt(tl.maximum(sp, 0.0) + 1e-6)
            zp = half_sc * dp
            inv_rp = 1.0 / tl.sqrt(1.0 + zp * zp)
            gp = tl.where(sp > 0.0, inv_rp / dp, 0.0)
            aw_dot = gp + gm
            aw_self = gm - gp
            if DO_DCURV:
                aw_dc = aw_self * _minkowski_dc_factor(a_sq, u_a, b_sq, u_b) + _triton_geod_dd_dc(dp, zp, curv, inv_rp) - _triton_geod_dd_dc(dm, zm, curv, inv_rm)
            else:
                aw_dc = 0.0
        else:
            aw_dot = gm
            aw_self = gm
            if DO_DCURV:
                aw_dc = gm * _minkowski_dc_factor(a_sq, u_a, b_sq, u_b) - _triton_geod_dd_dc(dm, zm, curv, inv_rm)
            else:
                aw_dc = 0.0
        return aw_dot, aw_self, aw_dc

    @triton.jit
    def _rel_proj_overlaps(
        q_start, k_start, causal_offset, prefix_kv, rel_max_dist,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HAS_REL_PROJ: tl.constexpr,
        pos_max_past = 0, HAS_POS_CUTOFF: tl.constexpr = False,
    ):
        if HAS_REL_PROJ:
            d_min = q_start + causal_offset - (k_start + BLOCK_N - 1)
            d_max = q_start + BLOCK_M - 1 + causal_offset - k_start
            eff_max_dist = tl.minimum(rel_max_dist, pos_max_past + 1) if HAS_POS_CUTOFF else rel_max_dist
            overlap = (d_max >= 0) & (d_min < eff_max_dist) & (k_start + BLOCK_N > prefix_kv)
        else:
            overlap = False
        return overlap

    @triton.jit
    def _load_rel_proj_tile(
        RelW_ptr, RelBank_ptr, w_head_base,
        q_pos, k_pos, in_bounds, overlap,
        N_q, causal_offset, prefix_kv, rel_max_dist,
        ROWS: tl.constexpr, COLS: tl.constexpr, HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        pos_max_past = 0, HAS_POS_CUTOFF: tl.constexpr = False,
    ):
        if HAS_REL_PROJ:
            rel_b = tl.zeros([ROWS, COLS], dtype = tl.float32)
            if overlap:
                rel_b = _eval_rel_proj_bias(
                    RelW_ptr, RelBank_ptr, w_head_base,
                    q_pos, k_pos, in_bounds,
                    N_q, causal_offset, prefix_kv, rel_max_dist, REL_R,
                    pos_max_past, HAS_POS_CUTOFF
                )
        else:
            rel_b = 0.0
        return rel_b

    @triton.jit
    def _score_transform(
        scores, scale, softclamp, inv_softclamp,
        Bias_ptr, batch_idx, head, q_pos, k_pos, in_bounds,
        bias_sb, bias_sh, bias_sq,
        rel_b,
        APPLY_SCALE: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_REL_PROJ: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
    ):
        s = scores * scale if APPLY_SCALE else scores
        if HAS_BIAS:
            b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
            s = s + tl.load(Bias_ptr + b_offs, mask = in_bounds, other = 0.0)
        if HAS_REL_PROJ:
            s = s + rel_b

        if HAS_SOFTCLAMP:
            t = _tanh(s * inv_softclamp)
            s_log2 = (softclamp * t) * LOG2E_C
            sec2 = 1.0 - t * t
        else:
            s_log2 = s * LOG2E_C if (HAS_BIAS or HAS_REL_PROJ) else scores * (scale * LOG2E_C if APPLY_SCALE else LOG2E_C)
            sec2 = 1.0

        return s_log2, sec2

    @triton.jit
    def _cog_head_flag_1d(CogMask_ptr, head, COG_MODE: tl.constexpr):
        if COG_MODE == 2:
            return tl.zeros([1], dtype = tl.int1) | (tl.load(CogMask_ptr + head) != 0)
        else:
            return tl.zeros([1], dtype = tl.int1)

    @triton.jit
    def _cog_head_flags_1d(CogMask_ptr, offs_h, h_valid, COG_MODE: tl.constexpr):
        if COG_MODE == 2:
            return tl.load(CogMask_ptr + offs_h, mask = h_valid, other = 0) != 0
        else:
            return h_valid

    @triton.jit
    def _cog_mag(x, head_cog_mask, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return x
        elif COG_MODE == 1:
            return tl.abs(x)
        else:
            return tl.where(head_cog_mask, tl.abs(x), x)

    @triton.jit
    def _cog_sign_and_mag(s_log2, head_cog_mask, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return 1.0, s_log2
        else:
            raw_sign = tl.where(s_log2 > 0.0, 1.0, tl.where(s_log2 < 0.0, -1.0, 0.0))
            if COG_MODE == 1:
                return raw_sign, tl.abs(s_log2)
            else:
                return tl.where(head_cog_mask, raw_sign, 1.0), tl.where(head_cog_mask, tl.abs(s_log2), s_log2)

    @triton.jit
    def _cog_ds(prob, dp, delta, sec2, COG_MODE: tl.constexpr):
        if COG_MODE == 0:
            return prob * (dp - delta) * sec2
        else:
            return (tl.abs(prob) * dp - prob * delta) * sec2

    @triton.jit
    def _eval_qk_valid(
        in_bounds, q_pos, k_pos, causal_offset, window_size,
        Mask_ptr, batch_idx, head, N_k, mask_sb, mask_sh, mask_sq,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
    ):
        valid = in_bounds
        if HAS_CAUSAL:
            valid = valid & (k_pos <= q_pos + causal_offset)
        if HAS_WINDOW:
            valid = valid & (k_pos >= q_pos + causal_offset - window_size + 1)
        if HAS_KEY_MASK:
            km = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + k_pos, mask = k_pos < N_k, other = 0) != 0
            valid = valid & km
        if HAS_FULL_MASK:
            fm_offs = _strided_offset(batch_idx, head, q_pos, k_pos, mask_sb, mask_sh, mask_sq)
            fm = tl.load(Mask_ptr + fm_offs, mask = in_bounds, other = 0) != 0
            valid = valid & fm
        return valid

    @triton.jit
    def _load_full_mask_f32(
        Mask_ptr, batch_idx, head, q_pos, k_pos, in_bounds,
        mask_sb, mask_sh, mask_sq,
    ):
        # Load 2D mask as u8->f32 so SM120 TritonGPUReduceDataDuplication never converts an i1 tile into dot_op
        fm_offs = _strided_offset(batch_idx, head, q_pos, k_pos, mask_sb, mask_sh, mask_sq)
        return tl.minimum(tl.load(Mask_ptr + fm_offs, mask = in_bounds, other = 0), 1).to(tl.float32)

    @triton.jit
    def _store_dbias(
        dBias_ptr, ds, batch_idx, head, q_pos, k_pos, valid, in_bounds,
        bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST: tl.constexpr,
    ):
        b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
        if BIAS_IS_BROADCAST:
            tl.atomic_add(dBias_ptr + b_offs, ds, mask = valid)
        else:
            tl.store(dBias_ptr + b_offs, ds, mask = in_bounds)

    @triton.jit
    def _online_softmax_alpha(run_max, scores, valid, axis: tl.constexpr):
        tile_max = tl.max(tl.where(valid, scores, -float('inf')), axis = axis)
        new_max = tl.maximum(run_max, tile_max)
        safe_new = tl.where(new_max == -float('inf'), 0.0, new_max)
        alpha = tl.where((run_max == -float('inf')) | (new_max == run_max), 1.0, tl.exp2(run_max - safe_new))
        return new_max, safe_new, alpha

    # composable 2-buffer GradMask bytecode evaluator (compiled out when MODE == 0)

    @triton.jit
    def _gm_u62(GM_ibuf_ptr, idx):
        lo = tl.load(GM_ibuf_ptr + idx).to(tl.int64)
        hi = tl.load(GM_ibuf_ptr + idx + 1).to(tl.int64)
        return lo | (hi << 31)

    @triton.jit
    def _gm_track_load_f(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, tid, batch_idx, head, q_pos, k_pos, in_bounds):
        t_off = meta_base + tid * 10
        base = _gm_u62(GM_ibuf_ptr, t_off)
        sb = _gm_u62(GM_ibuf_ptr, t_off + 2)
        sh = _gm_u62(GM_ibuf_ptr, t_off + 4)
        sq = _gm_u62(GM_ibuf_ptr, t_off + 6)
        sk = _gm_u62(GM_ibuf_ptr, t_off + 8)
        offs = (
            base
            + batch_idx.to(tl.int64) * sb
            + head.to(tl.int64) * sh
            + q_pos.to(tl.int64) * sq
            + k_pos.to(tl.int64) * sk
            + tl.zeros(in_bounds.shape, dtype = tl.int64)
        )
        return tl.load(GM_fbuf_ptr + offs, mask = in_bounds, other = 0.0)

    @triton.jit
    def _gm_track_load_seg(GM_ibuf_ptr, meta_base, tid, batch_idx, pos, seq_len):
        t_off = meta_base + tid * 10
        base = _gm_u62(GM_ibuf_ptr, t_off)
        sb = _gm_u62(GM_ibuf_ptr, t_off + 2)
        sp = _gm_u62(GM_ibuf_ptr, t_off + 6) + _gm_u62(GM_ibuf_ptr, t_off + 8)
        offs = base + batch_idx.to(tl.int64) * sb + pos.to(tl.int64) * sp
        return tl.load(GM_ibuf_ptr + offs, mask = pos < seq_len, other = -1)

    @triton.jit
    def _gm_eval_seg_rule(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, q_tid, k_tid, r_tid, batch_idx, q_pos, k_pos, N_q, N_k):
        qs = _gm_track_load_seg(GM_ibuf_ptr, meta_base, q_tid, batch_idx, q_pos, N_q)
        ks = _gm_track_load_seg(GM_ibuf_ptr, meta_base, k_tid, batch_idx, k_pos, N_k)
        rt = meta_base + r_tid * 10
        r_base = _gm_u62(GM_ibuf_ptr, rt)
        r_s = _gm_u62(GM_ibuf_ptr, rt + 6)
        ok = (qs >= 0) & (qs < r_s) & (ks >= 0) & (ks < r_s)
        r_idx = r_base + tl.where(ok, qs.to(tl.int64) * r_s + ks.to(tl.int64), 0)
        return tl.load(GM_fbuf_ptr + r_idx, mask = ok, other = 0.0)

    @triton.jit
    def _eval_grad_mask(
        GM_ibuf_ptr, GM_fbuf_ptr,
        batch_idx, head, q_pos, k_pos, in_bounds, N_q, N_k, causal_offset,
        SLOT: tl.constexpr, MODE: tl.constexpr
    ):
        if MODE == 0:
            return 1.0
        else:
            meta_base = tl.load(GM_ibuf_ptr + 16)
            slot_a = tl.load(GM_ibuf_ptr + SLOT * 4 + 1)
            if MODE == 3:
                return _gm_track_load_f(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, slot_a, batch_idx, head, q_pos, k_pos, in_bounds)
            else:
                op_count = tl.load(GM_ibuf_ptr + SLOT * 4 + 2)
                bstack = tl.zeros(in_bounds.shape, dtype = tl.int32)
                zeros_f = tl.zeros(in_bounds.shape, dtype = tl.float32)
                f0 = tl.zeros(in_bounds.shape, dtype = tl.float32)
                f1 = tl.zeros(in_bounds.shape, dtype = tl.float32)
                f2 = tl.zeros(in_bounds.shape, dtype = tl.float32)
                f3 = tl.zeros(in_bounds.shape, dtype = tl.float32)

                for ip in range(op_count):
                    p = slot_a + ip * 4
                    op = tl.load(GM_ibuf_ptr + p)
                    a0 = tl.load(GM_ibuf_ptr + p + 1)
                    a1 = tl.load(GM_ibuf_ptr + p + 2)
                    a2 = tl.load(GM_ibuf_ptr + p + 3)

                    if op == 0:
                        bstack = (bstack << 1) | 1
                    elif op == 1:
                        bstack = bstack << 1
                    elif op == 2:
                        bstack = (bstack << 1) | ((q_pos >= a0) & (q_pos < a1)).to(tl.int32)
                    elif op == 3:
                        bstack = (bstack << 1) | ((k_pos >= a0) & (k_pos < a1)).to(tl.int32)
                    elif op == 4:
                        dist = q_pos + a2 * causal_offset - k_pos
                        bstack = (bstack << 1) | ((dist >= a0) & (dist <= a1)).to(tl.int32)
                    elif op == 5:
                        bstack = (bstack << 1) | ((head >= a0) & (head < a1)).to(tl.int32)
                    elif op == 6:
                        bstack = (bstack << 1) | ((batch_idx >= a0) & (batch_idx < a1)).to(tl.int32)
                    elif op == 7:
                        v = _gm_track_load_f(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, a0, batch_idx, head, q_pos, k_pos, in_bounds)
                        bstack = (bstack << 1) | (v != 0.0).to(tl.int32)
                    elif op == 8:
                        qs = _gm_track_load_seg(GM_ibuf_ptr, meta_base, a0, batch_idx, q_pos, N_q)
                        ks = _gm_track_load_seg(GM_ibuf_ptr, meta_base, a1, batch_idx, k_pos, N_k)
                        c0 = (qs >= 0) & (qs == ks)
                        c1 = qs != ks
                        c2 = (qs >= 0) & (ks >= 0) & (ks <= qs)
                        c3 = (qs >= 0) & (ks >= 0) & (ks < qs)
                        cm = tl.where(a2 == 0, c0, tl.where(a2 == 1, c1, tl.where(a2 == 2, c2, c3)))
                        bstack = (bstack << 1) | cm.to(tl.int32)
                    elif op == 9:
                        rv = _gm_eval_seg_rule(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, a0, a1, a2, batch_idx, q_pos, k_pos, N_q, N_k)
                        bstack = (bstack << 1) | (rv != 0.0).to(tl.int32)
                    elif op == 10:
                        bstack = bstack ^ 1
                    elif op == 11:
                        bstack = ((bstack >> 1) & (-2)) | (bstack & (bstack >> 1) & 1)
                    elif op == 12:
                        bstack = ((bstack >> 1) & (-2)) | ((bstack | (bstack >> 1)) & 1)
                    elif op == 13:
                        bstack = ((bstack >> 1) & (-2)) | ((bstack ^ (bstack >> 1)) & 1)

                    if MODE == 2:
                        if op == 14:
                            f3 = f2; f2 = f1; f1 = f0
                            f0 = zeros_f + tl.load(GM_fbuf_ptr + a0)
                        elif op == 15:
                            c = tl.load(GM_fbuf_ptr + a0)
                            bit = (bstack & 1) != 0
                            bstack = bstack >> 1
                            f3 = f2; f2 = f1; f1 = f0
                            f0 = tl.where(bit, c, 0.0) + zeros_f
                        elif op == 16:
                            f3 = f2; f2 = f1; f1 = f0
                            f0 = _gm_track_load_f(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, a0, batch_idx, head, q_pos, k_pos, in_bounds)
                        elif op == 17:
                            f3 = f2; f2 = f1; f1 = f0
                            f0 = _gm_eval_seg_rule(GM_ibuf_ptr, GM_fbuf_ptr, meta_base, a0, a1, a2, batch_idx, q_pos, k_pos, N_q, N_k) + zeros_f
                        elif op == 18:
                            f0 = f1 + f0; f1 = f2; f2 = f3
                        elif op == 19:
                            f0 = f1 - f0; f1 = f2; f2 = f3
                        elif op == 20:
                            f0 = f1 * f0; f1 = f2; f2 = f3
                        elif op == 21:
                            f0 = -f0
                        elif op == 22:
                            bit = (bstack & 1) != 0
                            bstack = bstack >> 1
                            f0 = tl.where(bit, f1, f0); f1 = f2; f2 = f3
                        elif op == 23:
                            f0 = tl.maximum(f0, tl.load(GM_fbuf_ptr + a0))
                        elif op == 24:
                            f0 = tl.minimum(f0, tl.load(GM_fbuf_ptr + a0))

                if MODE == 1:
                    f_idx = tl.load(GM_ibuf_ptr + SLOT * 4 + 3)
                    wt = tl.load(GM_fbuf_ptr + f_idx)
                    wf = tl.load(GM_fbuf_ptr + f_idx + 1)
                    return tl.where((bstack & 1) != 0, wt, wf) + zeros_f
                else:
                    return f0

    # flash attention

    @triton.jit
    def _flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
        Mask_ptr, Bias_ptr, Sink_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, Curv_ptr, CogMask_ptr,
        QSpan_ptr, KSpan_ptr, QBiasId_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv, pos_max_past, span_q_sb, span_k_sb, bias_id_q_sb, curv_scalar,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_SINK: tl.constexpr, SINK_PER_QUERY: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_DUAL_ROTARY: tl.constexpr, HAS_POPE: tl.constexpr, HAS_DUAL_POPE: tl.constexpr,
        HAS_POPE_BIAS: tl.constexpr, HAS_POPE_INTER_BIAS: tl.constexpr, POPE_INTRA_BIAS_MODE: tl.constexpr, NUM_INTRA_BIASES: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_POS_CUTOFF: tl.constexpr, HAS_QK_POS_CUTOFF: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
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
        q_tail = q
        q_sq = 0.0
        if HAS_POPE:
            theta_q = _load_pope_theta(PosQ0_ptr, PosQ1_ptr, batch_idx, head_q, offs_m, m_valid, offs_dk, pos_q_sb, D_QK, HAS_POPE_BIAS)
            mu_q, q_c, q_s = _pope_mu_cs(q, theta_q, m_valid, offs_dk, D_QK, q.dtype)
            if HAS_QK_POS_CUTOFF:
                tail_theta = _load_tail_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, False, D_QK, HAS_POPE_BIAS)
                q_tail = (mu_q * tl.cos(tail_theta)[None, :]).to(q.dtype)
            if SCORE_MODE != 0:
                q_sq = tl.sum(mu_q * mu_q, axis = 1)
        elif HAS_DUAL_POPE:
            mu_q = _pope_mu_only(q, m_valid, offs_dk, D_QK)
            if HAS_QK_POS_CUTOFF:
                tail_theta = _load_tail_pope_theta(PosK0_ptr, PosK1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, True, D_QK, HAS_POPE_INTER_BIAS)
                q_tail = (mu_q * tl.cos(tail_theta)[None, :]).to(q.dtype)
            theta_qi = _load_dual_pope_theta(PosQ0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 0, D_QK, POPE_INTRA_BIAS_MODE)
            theta_qe = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
            q_ic, q_is = _pope_from_mu(mu_q, theta_qi, q.dtype)
            q_ec, q_es = _pope_from_mu(mu_q, theta_qe, q.dtype)
            q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
            q_min = tl.min(q_span, axis = 0)
            q_max = tl.max(q_span, axis = 0)
            if SCORE_MODE != 0:
                q_sq = tl.sum(mu_q * mu_q, axis = 1)
        elif HAS_DUAL_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, True, D_QK_PAD // 2)
                q_tail = _apply_rope(q, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, False).to(q.dtype)
            qi_cos, qi_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 0, D_QK_PAD // 2)
            qe_cos, qe_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
            q_intra = _apply_rope(q, qi_cos, qi_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
            q_inter = _apply_rope(q, qe_cos, qe_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
            q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
            q_min = tl.min(q_span, axis = 0)
            q_max = tl.max(q_span, axis = 0)
            if SCORE_MODE != 0:
                q_f32 = q.to(tl.float32)
                q_sq = tl.sum(q_f32 * q_f32, axis = 1)
        elif HAS_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, False, D_QK_PAD // 2)
                q_tail = _apply_rope(q, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, False).to(q.dtype)
            q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
            q_rot = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
            if SCORE_MODE != 0:
                q_sq = tl.sum(q_rot * q_rot, axis = 1)
            q = q_rot.to(q.dtype)
        else:
            if SCORE_MODE != 0:
                q_f32 = q.to(tl.float32)
                q_sq = tl.sum(q_f32 * q_f32, axis = 1)

        curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
        u_q = tl.sqrt(1.0 + curv * q_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0

        acc = tl.zeros([BLOCK_M, D_V_PAD], dtype = tl.float32)
        head_cog_1d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)
        head_cog_2d = head_cog_1d[:, None]

        if HAS_SINK:
            if SINK_PER_QUERY:
                sink_val = tl.load(Sink_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
            else:
                sink_val = tl.full([BLOCK_M], tl.load(Sink_ptr + head_q), dtype = tl.float32)
            sink_eff = _cog_mag(sink_val, head_cog_1d, COG_MODE)
            sink_ok = m_valid & (sink_eff > -float('inf'))
            run_max = tl.where(sink_ok, sink_eff * LOG2E_C, -float('inf'))
            run_sum = tl.where(sink_ok, 1.0, 0.0)
        else:
            run_max = tl.full([BLOCK_M], -float('inf'), dtype = tl.float32)
            run_sum = tl.zeros([BLOCK_M], dtype = tl.float32)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BLOCK_M, BLOCK_N, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k
            in_bounds = m_valid[:, None] & n_valid[None, :]

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

            if HAS_QK_POS_CUTOFF:
                cutoff_max_dist = (q_start + BLOCK_M - 1) + causal_offset - k_start
                cutoff_min_dist = q_start + causal_offset - (k_start + BLOCK_N - 1)
                cutoff_pure_tail = cutoff_min_dist > pos_max_past
                cutoff_pure_pos = cutoff_max_dist <= pos_max_past
            else:
                cutoff_pure_tail = False
                cutoff_pure_pos = True

            k_sq = tl.zeros([BLOCK_N], dtype = tl.float32) if SCORE_MODE != 0 else 0.0
            if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                if HAS_POPE or HAS_DUAL_POPE:
                    mu_k = _pope_mu_only(k, n_valid, offs_dk, D_QK)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(mu_k * mu_k, axis = 1)
                    qk = tl.dot(q_tail, tl.trans(mu_k.to(k.dtype)), input_precision = 'ieee')
                else:
                    if SCORE_MODE != 0:
                        k_f32 = k.to(tl.float32)
                        k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                    qk = tl.dot(q_tail, tl.trans(k), input_precision = 'ieee')
            else:
                if HAS_POPE:
                    theta_k = _load_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_q, offs_n, n_valid, offs_dk, pos_k_sb, D_QK, False)
                    mu_k, k_c, k_s = _pope_mu_cs(k, theta_k, n_valid, offs_dk, D_QK, k.dtype)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(mu_k * mu_k, axis = 1)
                    qk = _pope_qk_dot(q_c, q_s, k_c, k_s)
                elif HAS_DUAL_POPE:
                    mu_k = _pope_mu_only(k, n_valid, offs_dk, D_QK)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(mu_k * mu_k, axis = 1)
                    k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
                    k_min = tl.min(k_span, axis = 0)
                    k_max = tl.max(k_span, axis = 0)
                    pure_intra = (q_min >= 0) & (q_min == q_max) & (k_min == q_min) & (k_max == q_min)
                    pure_inter = (q_max < 0) | (k_max < 0) | (q_max < k_min) | (k_max < q_min)
                    if pure_intra:
                        theta_ki = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
                        k_ic, k_is = _pope_from_mu(mu_k, theta_ki, k.dtype)
                        qk = _pope_qk_dot(q_ic, q_is, k_ic, k_is)
                    elif pure_inter:
                        theta_ke = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
                        k_ec, k_es = _pope_from_mu(mu_k, theta_ke, k.dtype)
                        qk = _pope_qk_dot(q_ec, q_es, k_ec, k_es)
                    else:
                        theta_ki = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
                        theta_ke = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
                        k_ic, k_is = _pope_from_mu(mu_k, theta_ki, k.dtype)
                        k_ec, k_es = _pope_from_mu(mu_k, theta_ke, k.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        qk = tl.where(same_span, _pope_qk_dot(q_ic, q_is, k_ic, k_is), _pope_qk_dot(q_ec, q_es, k_ec, k_es))
                elif HAS_DUAL_ROTARY:
                    if SCORE_MODE != 0:
                        k_f32 = k.to(tl.float32)
                        k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                    k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
                    k_min = tl.min(k_span, axis = 0)
                    k_max = tl.max(k_span, axis = 0)
                    pure_intra = (q_min >= 0) & (q_min == q_max) & (k_min == q_min) & (k_max == q_min)
                    pure_inter = (q_max < 0) | (k_max < 0) | (q_max < k_min) | (k_max < q_min)
                    if pure_intra:
                        ki_cos, ki_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
                        k_intra = _apply_rope(k, ki_cos, ki_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        qk = tl.dot(q_intra, tl.trans(k_intra), input_precision = 'ieee')
                    elif pure_inter:
                        ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
                        k_inter = _apply_rope(k, ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        qk = tl.dot(q_inter, tl.trans(k_inter), input_precision = 'ieee')
                    else:
                        ki_cos, ki_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
                        ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
                        k_intra = _apply_rope(k, ki_cos, ki_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        k_inter = _apply_rope(k, ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        qk = tl.where(
                            same_span,
                            tl.dot(q_intra, tl.trans(k_intra), input_precision = 'ieee'),
                            tl.dot(q_inter, tl.trans(k_inter), input_precision = 'ieee')
                        )
                elif HAS_ROTARY:
                    k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
                    k_rot = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(k_rot * k_rot, axis = 1)
                    k_pos = k_rot.to(k.dtype)
                    qk = tl.dot(q, tl.trans(k_pos), input_precision = 'ieee')
                else:
                    if SCORE_MODE != 0:
                        k_f32 = k.to(tl.float32)
                        k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                    qk = tl.dot(q, tl.trans(k), input_precision = 'ieee')

                if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                    in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                    k_tail = mu_k.to(k.dtype) if (HAS_POPE or HAS_DUAL_POPE) else k
                    qk = tl.where(in_pos, qk, tl.dot(q_tail, tl.trans(k_tail), input_precision = 'ieee'))

            u_k = tl.sqrt(1.0 + curv * k_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
            qk = _eval_raw_score(qk, q_sq, u_q, k_sq, u_k, curv, SCORE_MODE)

            rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, pos_max_past, HAS_POS_CUTOFF)
            rel_b = _load_rel_proj_tile(
                RelW_ptr, RelBank_ptr, w_head_base, offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R, pos_max_past, HAS_POS_CUTOFF
            )

            qk_log2, _ = _score_transform(
                qk, scale, softclamp, inv_softclamp,
                Bias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq, rel_b,
                True, HAS_BIAS, HAS_REL_PROJ, HAS_SOFTCLAMP
            )
            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, False
            )

            cog_sign, qk_mag = _cog_sign_and_mag(qk_log2, head_cog_2d, COG_MODE)
            qk_masked = tl.where(valid, qk_mag, -float('inf'))
            if HAS_FULL_MASK:
                qk_masked = qk_masked + tl.log2(_load_full_mask_f32(
                    Mask_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds, mask_sb, mask_sh, mask_sq
                ))
            tile_max = tl.max(qk_masked, axis = 1)
            new_max = tl.maximum(run_max, tile_max)
            safe_new = tl.where(new_max == -float('inf'), 0.0, new_max)
            alpha = tl.where((run_max == -float('inf')) | (new_max == run_max), 1.0, tl.exp2(run_max - safe_new))
            p = tl.exp2(qk_masked - safe_new[:, None])
            run_sum = run_sum * alpha + tl.sum(p, axis = 1)
            acc = acc * alpha[:, None]
            run_max = new_max
            p_signed = p * cog_sign if COG_MODE != 0 else p

            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                p_v = tl.where(keep, p_signed * inv_keep_prob, 0.0)
            else:
                p_v = p_signed

            acc = acc + tl.dot(p_v.to(v.dtype), v, input_precision = 'ieee')

        safe_sum = tl.where(run_sum > 0.0, run_sum, 1.0)
        lse = tl.where(run_sum > 0.0, run_max + tl.log2(safe_sum), float('inf'))
        inv_sum = tl.where(run_sum > 0.0, 1.0 / safe_sum, 0.0)

        tl.store(L_ptr + q_base + offs_m, lse, mask = m_valid)
        _store_tile(O_ptr, q_base, offs_m, m_valid, offs_dv, (acc * inv_sum[:, None]).to(O_ptr.dtype.element_ty), D_V)

    @triton.jit
    def _flash_bwd_delta_kernel(
        O_ptr, dO_ptr, D_out_ptr,
        N_q, H_q,
        D_V: tl.constexpr, D_V_PAD: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        q_start = tl.program_id(0) * BLOCK_M
        q_base = (tl.program_id(2) * H_q + tl.program_id(1)).to(tl.int64) * N_q
        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        o = _load_tile(O_ptr, q_base, offs_m, m_valid, offs_dv, D_V).to(tl.float32)
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V).to(tl.float32)
        tl.store(D_out_ptr + q_base + offs_m, tl.sum(o * do, axis = 1), mask = m_valid)

    @triton.jit
    def _flash_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dQ_ptr, dBias_ptr, dPopeBias_partials_ptr, dRelW_ptr, dRelBank_ptr, dCurv_partials_ptr,
        Mask_ptr, Bias_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, Curv_ptr, CogMask_ptr,
        QSpan_ptr, KSpan_ptr, QBiasId_ptr,
        GM_ibuf_ptr, GM_fbuf_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv, pos_max_past, span_q_sb, span_k_sb, bias_id_q_sb, curv_scalar,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        DO_DQ: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_DUAL_ROTARY: tl.constexpr, HAS_POPE: tl.constexpr, HAS_DUAL_POPE: tl.constexpr,
        HAS_POPE_BIAS: tl.constexpr, HAS_POPE_INTER_BIAS: tl.constexpr, POPE_INTRA_BIAS_MODE: tl.constexpr, NUM_INTRA_BIASES: tl.constexpr,
        DO_POPE_BIAS: tl.constexpr, DO_POPE_INTER_BIAS: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr, DO_REL_W: tl.constexpr, DO_REL_BANK: tl.constexpr,
        HAS_POS_CUTOFF: tl.constexpr, HAS_QK_POS_CUTOFF: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr, DO_DCURV: tl.constexpr,
        GM_Q_MODE: tl.constexpr, GM_BIAS_MODE: tl.constexpr,
    ):
        num_q_blocks = tl.cdiv(N_q, BLOCK_M)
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
        q_tail = q
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
        lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
        delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

        dq_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
        if HAS_QK_POS_CUTOFF:
            dq_tail_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
        q_sq = 0.0
        if HAS_POPE:
            theta_q = _load_pope_theta(PosQ0_ptr, PosQ1_ptr, batch_idx, head_q, offs_m, m_valid, offs_dk, pos_q_sb, D_QK, HAS_POPE_BIAS)
            mu_q, cos_q, sin_q, q_c, q_s = _pope_cs_full(q, theta_q, m_valid, offs_dk, D_QK, q.dtype)
            if HAS_QK_POS_CUTOFF:
                tail_theta = _load_tail_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, False, D_QK, HAS_POPE_BIAS)
                cos_tail, sin_tail = tl.cos(tail_theta), tl.sin(tail_theta)
                q_tail = (mu_q * cos_tail[None, :]).to(q.dtype)
            dqs_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                q_sq = tl.sum(mu_q * mu_q, axis = 1)
        elif HAS_DUAL_POPE:
            mu_q_init = _pope_mu_only(q, m_valid, offs_dk, D_QK)
            if HAS_QK_POS_CUTOFF:
                tail_theta = _load_tail_pope_theta(PosK0_ptr, PosK1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, True, D_QK, HAS_POPE_INTER_BIAS)
                q_tail = (mu_q_init * tl.cos(tail_theta)[None, :]).to(q.dtype)
            theta_qi_init = _load_dual_pope_theta(PosQ0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 0, D_QK, POPE_INTRA_BIAS_MODE)
            theta_qe_init = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
            q_ic, q_is = _pope_from_mu(mu_q_init, theta_qi_init, q.dtype)
            q_ec, q_es = _pope_from_mu(mu_q_init, theta_qe_init, q.dtype)
            q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
            q_min = tl.min(q_span, axis = 0)
            q_max = tl.max(q_span, axis = 0)
            dqs_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
            dq_e_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
            dqs_e_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                q_sq = tl.sum(mu_q_init * mu_q_init, axis = 1)
        elif HAS_DUAL_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, True, D_QK_PAD // 2)
                q_tail = _apply_rope(q, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, False).to(q.dtype)
            qi_cos, qi_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 0, D_QK_PAD // 2)
            q_intra = _apply_rope(q, qi_cos, qi_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
            qe_cos, qe_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
            q_inter = _apply_rope(q, qe_cos, qe_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
            q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
            q_min = tl.min(q_span, axis = 0)
            q_max = tl.max(q_span, axis = 0)
            dq_e_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                q_f32 = q.to(tl.float32)
                q_sq = tl.sum(q_f32 * q_f32, axis = 1)
        elif HAS_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, False, D_QK_PAD // 2)
                q_tail = _apply_rope(q, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, False).to(q.dtype)
            q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
            q_rot = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
            if SCORE_MODE != 0:
                q_sq = tl.sum(q_rot * q_rot, axis = 1)
            q = q_rot.to(q.dtype)
        else:
            if SCORE_MODE != 0:
                q_f32 = q.to(tl.float32)
                q_sq = tl.sum(q_f32 * q_f32, axis = 1)

        curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
        u_q = tl.sqrt(1.0 + curv * q_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
        row_coef = tl.zeros([BLOCK_M], dtype = tl.float32) if SCORE_MODE != 0 else 0.0
        dcurv_acc = tl.zeros((), dtype = tl.float32)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BLOCK_M, BLOCK_N, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE
        head_cog_2d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)[:, None]

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k
            in_bounds = m_valid[:, None] & n_valid[None, :]

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

            if HAS_QK_POS_CUTOFF:
                cutoff_max_dist = (q_start + BLOCK_M - 1) + causal_offset - k_start
                cutoff_min_dist = q_start + causal_offset - (k_start + BLOCK_N - 1)
                cutoff_pure_tail = cutoff_min_dist > pos_max_past
                cutoff_pure_pos = cutoff_max_dist <= pos_max_past
            else:
                cutoff_pure_tail = False
                cutoff_pure_pos = True

            k_sq = tl.zeros([BLOCK_N], dtype = tl.float32) if SCORE_MODE != 0 else 0.0
            if HAS_POPE:
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    mu_k = _pope_mu_only(k, n_valid, offs_dk, D_QK)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(mu_k * mu_k, axis = 1)
                    k_tail = mu_k.to(k.dtype)
                    k_c = k_tail
                    k_s = k_tail
                    qk = tl.dot(q_tail, tl.trans(k_tail), input_precision = 'ieee')
                else:
                    theta_k = _load_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_q, offs_n, n_valid, offs_dk, pos_k_sb, D_QK, False)
                    mu_k, k_c, k_s = _pope_mu_cs(k, theta_k, n_valid, offs_dk, D_QK, k.dtype)
                    k_tail = mu_k.to(k.dtype) if HAS_QK_POS_CUTOFF else k
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(mu_k * mu_k, axis = 1)
                    qk = _pope_qk_dot(q_c, q_s, k_c, k_s)
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        qk = tl.where(in_pos, qk, tl.dot(q_tail, tl.trans(k_tail), input_precision = 'ieee'))
            elif HAS_DUAL_POPE:
                mu_k = _pope_mu_only(k, n_valid, offs_dk, D_QK)
                k_tail = mu_k.to(k.dtype) if HAS_QK_POS_CUTOFF else k
                if SCORE_MODE != 0:
                    k_sq = tl.sum(mu_k * mu_k, axis = 1)
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    k_lane_c = k_tail
                    k_lane_s = k_tail
                    k_span = tl.zeros([BLOCK_N], dtype = tl.int32)
                    pure_intra = (q_min != q_min)
                    pure_inter = (q_min != q_min)
                    qk = tl.dot(q_tail, tl.trans(k_tail), input_precision = 'ieee')
                else:
                    k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
                    k_min = tl.min(k_span, axis = 0)
                    k_max = tl.max(k_span, axis = 0)
                    pure_intra = (q_min >= 0) & (q_min == q_max) & (k_min == q_min) & (k_max == q_min)
                    pure_inter = (q_max < 0) | (k_max < 0) | (q_max < k_min) | (k_max < q_min)
                    if pure_intra:
                        theta_ki = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
                        k_lane_c, k_lane_s = _pope_from_mu(mu_k, theta_ki, k.dtype)
                        qk = _pope_qk_dot(q_ic, q_is, k_lane_c, k_lane_s)
                    elif pure_inter:
                        theta_ke = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
                        k_lane_c, k_lane_s = _pope_from_mu(mu_k, theta_ke, k.dtype)
                        qk = _pope_qk_dot(q_ec, q_es, k_lane_c, k_lane_s)
                    else:
                        theta_ki = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
                        theta_ke = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
                        k_lane_c, k_lane_s = _pope_from_mu(mu_k, theta_ki, k.dtype)
                        k_other_c, k_other_s = _pope_from_mu(mu_k, theta_ke, k.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        qk = tl.where(same_span, _pope_qk_dot(q_ic, q_is, k_lane_c, k_lane_s), _pope_qk_dot(q_ec, q_es, k_other_c, k_other_s))
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        qk = tl.where(in_pos, qk, tl.dot(q_tail, tl.trans(k_tail), input_precision = 'ieee'))
            elif HAS_DUAL_ROTARY:
                if SCORE_MODE != 0:
                    k_f32 = k.to(tl.float32)
                    k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    k_lane = k
                    k_span = tl.zeros([BLOCK_N], dtype = tl.int32)
                    pure_intra = (q_min != q_min)
                    pure_inter = (q_min != q_min)
                    qk = tl.dot(q_tail, tl.trans(k), input_precision = 'ieee')
                else:
                    k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
                    k_min = tl.min(k_span, axis = 0)
                    k_max = tl.max(k_span, axis = 0)
                    pure_intra = (q_min >= 0) & (q_min == q_max) & (k_min == q_min) & (k_max == q_min)
                    pure_inter = (q_max < 0) | (k_max < 0) | (q_max < k_min) | (k_max < q_min)
                    if pure_intra:
                        ki_cos, ki_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
                        k_lane = _apply_rope(k, ki_cos, ki_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        qk = tl.dot(q_intra, tl.trans(k_lane), input_precision = 'ieee')
                    elif pure_inter:
                        ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
                        k_lane = _apply_rope(k, ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        qk = tl.dot(q_inter, tl.trans(k_lane), input_precision = 'ieee')
                    else:
                        ki_cos, ki_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
                        ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
                        k_lane = _apply_rope(k, ki_cos, ki_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        k_other = _apply_rope(k, ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        qk = tl.where(
                            same_span,
                            tl.dot(q_intra, tl.trans(k_lane), input_precision = 'ieee'),
                            tl.dot(q_inter, tl.trans(k_other), input_precision = 'ieee')
                        )
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        qk = tl.where(in_pos, qk, tl.dot(q_tail, tl.trans(k), input_precision = 'ieee'))
            elif HAS_ROTARY:
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    if SCORE_MODE != 0:
                        k_f32 = k.to(tl.float32)
                        k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                    k_pos = k
                    qk = tl.dot(q_tail, tl.trans(k), input_precision = 'ieee')
                else:
                    k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
                    k_rot = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
                    if SCORE_MODE != 0:
                        k_sq = tl.sum(k_rot * k_rot, axis = 1)
                    k_pos = k_rot.to(k.dtype)
                    qk = tl.dot(q, tl.trans(k_pos), input_precision = 'ieee')
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        qk = tl.where(in_pos, qk, tl.dot(q_tail, tl.trans(k), input_precision = 'ieee'))
            else:
                if SCORE_MODE != 0:
                    k_f32 = k.to(tl.float32)
                    k_sq = tl.sum(k_f32 * k_f32, axis = 1)
                qk = tl.dot(q, tl.trans(k), input_precision = 'ieee')

            u_k = tl.sqrt(1.0 + curv * k_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
            dot_qk = qk
            qk = _eval_raw_score(dot_qk, q_sq, u_q, k_sq, u_k, curv, SCORE_MODE)

            dp = tl.dot(do, tl.trans(v), input_precision = 'ieee')

            rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, pos_max_past, HAS_POS_CUTOFF)
            rel_b = _load_rel_proj_tile(
                RelW_ptr, RelBank_ptr, w_head_base, offs_m[:, None], offs_n[None, :], in_bounds, rel_overlap,
                N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, REL_R, pos_max_past, HAS_POS_CUTOFF
            )

            qk_log2, sec2 = _score_transform(
                qk, scale, softclamp, inv_softclamp,
                Bias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq, rel_b,
                True, HAS_BIAS, HAS_REL_PROJ, HAS_SOFTCLAMP
            )
            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, False
            )

            cog_sign, qk_mag = _cog_sign_and_mag(qk_log2, head_cog_2d, COG_MODE)
            if HAS_FULL_MASK:
                fm_f32 = _load_full_mask_f32(
                    Mask_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds, mask_sb, mask_sh, mask_sq
                )
                qk_mag = qk_mag + tl.log2(fm_f32)
            prob = tl.where(valid, tl.exp2(qk_mag - lse[:, None]), 0.0)
            if COG_MODE != 0:
                prob = prob * cog_sign
            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                dp = tl.where(keep, dp * inv_keep_prob, 0.0)

            ds = tl.where(valid, _cog_ds(prob, dp, delta[:, None], sec2, COG_MODE), 0.0)
            if HAS_FULL_MASK:
                ds = ds * fm_f32

            mq = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds, N_q, N_k, causal_offset, 0, GM_Q_MODE)
            mb = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds, N_q, N_k, causal_offset, 3, GM_BIAS_MODE)
            ds_q = ds * mq
            ds_b = ds * mb

            ds_dot = ds_q
            if SCORE_MODE == 3:
                aw_dot, aw_self = _antipodal_bwd_weights(dot_qk, q_sq, k_sq)
                ds_dot = ds_q * aw_dot
                row_coef = row_coef + tl.sum(ds_q * aw_self, axis = 1)
            elif SCORE_MODE >= 4:
                aw_dot, aw_self, aw_dc = _minkowski_geod_bwd_weights(dot_qk, q_sq, u_q, k_sq, u_k, curv, SCORE_MODE == 4, DO_DCURV)
                ds_dot = ds_q * aw_dot
                row_coef = row_coef + tl.sum(ds_q * aw_self * u_k[None, :], axis = 1)
                if DO_DCURV:
                    dcurv_acc = dcurv_acc + tl.sum(tl.sum(ds_b * aw_dc, axis = 1), axis = 0)
            elif SCORE_MODE == 1:
                row_coef = row_coef + tl.sum(ds_q, axis = 1)
            elif SCORE_MODE == 2:
                row_coef = row_coef + tl.sum(ds_q * u_k[None, :], axis = 1)
                if DO_DCURV:
                    dcurv_acc = dcurv_acc + tl.sum(tl.sum(ds_b * _minkowski_dc_factor(q_sq, u_q, k_sq, u_k), axis = 1), axis = 0)

            if HAS_BIAS_GRAD:
                _store_dbias(
                    dBias_ptr, ds_b, batch_idx, head_q, offs_m[:, None], offs_n[None, :],
                    valid, in_bounds, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST
                )

            if HAS_REL_PROJ and (DO_REL_W or DO_REL_BANK) and rel_overlap:
                _bwd_rel_proj_tile(
                    RelW_ptr, RelBank_ptr, dRelW_ptr, dRelBank_ptr,
                    ds_b, w_head_base, offs_m, m_valid, offs_n, valid,
                    N_q, causal_offset, prefix_kv, rel_max_dist,
                    REL_R, DO_REL_W, DO_REL_BANK, pos_max_past, HAS_POS_CUTOFF
                )

            if HAS_POPE and (DO_DQ or DO_POPE_BIAS):
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    dq_tail_acc = dq_tail_acc + tl.dot(ds_dot.to(k_tail.dtype), k_tail, input_precision = 'ieee')
                else:
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        ds_pos = tl.where(in_pos, ds_dot, 0.0)
                        dq_tail_acc = dq_tail_acc + tl.dot(tl.where(in_pos, 0.0, ds_dot).to(k_tail.dtype), k_tail, input_precision = 'ieee')
                    else:
                        ds_pos = ds_dot
                    ds_cast = ds_pos.to(k_c.dtype)
                    dq_acc = dq_acc + tl.dot(ds_cast, k_c, input_precision = 'ieee')
                    dqs_acc = dqs_acc + tl.dot(ds_cast, k_s, input_precision = 'ieee')
            elif HAS_DUAL_POPE and (DO_DQ or DO_POPE_BIAS or DO_POPE_INTER_BIAS):
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    if DO_DQ or DO_POPE_INTER_BIAS:
                        dq_tail_acc = dq_tail_acc + tl.dot(ds_dot.to(k_tail.dtype), k_tail, input_precision = 'ieee')
                else:
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        ds_pos = tl.where(in_pos, ds_dot, 0.0)
                        if DO_DQ or DO_POPE_INTER_BIAS:
                            dq_tail_acc = dq_tail_acc + tl.dot(tl.where(in_pos, 0.0, ds_dot).to(k_tail.dtype), k_tail, input_precision = 'ieee')
                    else:
                        ds_pos = ds_dot
                    if pure_intra:
                        ds_cast = ds_pos.to(k_lane_c.dtype)
                        dq_acc = dq_acc + tl.dot(ds_cast, k_lane_c, input_precision = 'ieee')
                        dqs_acc = dqs_acc + tl.dot(ds_cast, k_lane_s, input_precision = 'ieee')
                    elif pure_inter:
                        ds_cast = ds_pos.to(k_lane_c.dtype)
                        dq_e_acc = dq_e_acc + tl.dot(ds_cast, k_lane_c, input_precision = 'ieee')
                        dqs_e_acc = dqs_e_acc + tl.dot(ds_cast, k_lane_s, input_precision = 'ieee')
                    else:
                        mu_k2 = _pope_mu_only(_load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK), n_valid, offs_dk, D_QK)
                        theta_ke2 = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
                        k_ec2, k_es2 = _pope_from_mu(mu_k2, theta_ke2, k_lane_c.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        ds_intra = tl.where(same_span, ds_pos, 0.0).to(k_lane_c.dtype)
                        ds_inter = tl.where(same_span, 0.0, ds_pos).to(k_ec2.dtype)
                        dq_acc = dq_acc + tl.dot(ds_intra, k_lane_c, input_precision = 'ieee')
                        dqs_acc = dqs_acc + tl.dot(ds_intra, k_lane_s, input_precision = 'ieee')
                        dq_e_acc = dq_e_acc + tl.dot(ds_inter, k_ec2, input_precision = 'ieee')
                        dqs_e_acc = dqs_e_acc + tl.dot(ds_inter, k_es2, input_precision = 'ieee')
            elif HAS_DUAL_ROTARY and DO_DQ:
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    dq_tail_acc = dq_tail_acc + tl.dot(ds_dot.to(k.dtype), k, input_precision = 'ieee')
                else:
                    if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                        in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                        ds_pos = tl.where(in_pos, ds_dot, 0.0)
                        dq_tail_acc = dq_tail_acc + tl.dot(tl.where(in_pos, 0.0, ds_dot).to(k.dtype), k, input_precision = 'ieee')
                    else:
                        ds_pos = ds_dot
                    if pure_intra:
                        dq_acc = dq_acc + tl.dot(ds_pos.to(k_lane.dtype), k_lane, input_precision = 'ieee')
                    elif pure_inter:
                        dq_e_acc = dq_e_acc + tl.dot(ds_pos.to(k_lane.dtype), k_lane, input_precision = 'ieee')
                    else:
                        ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
                        k_inter = _apply_rope(_load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK), ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k_lane.dtype)
                        same_span = (q_span[:, None] >= 0) & (q_span[:, None] == k_span[None, :])
                        ds_intra = tl.where(same_span, ds_pos, 0.0).to(k_lane.dtype)
                        ds_inter = tl.where(same_span, 0.0, ds_pos).to(k_inter.dtype)
                        dq_acc = dq_acc + tl.dot(ds_intra, k_lane, input_precision = 'ieee')
                        dq_e_acc = dq_e_acc + tl.dot(ds_inter, k_inter, input_precision = 'ieee')
            elif HAS_ROTARY and DO_DQ:
                if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                    dq_tail_acc = dq_tail_acc + tl.dot(ds_dot.to(k.dtype), k, input_precision = 'ieee')
                elif HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                    in_pos = (offs_m[:, None] + causal_offset - offs_n[None, :]) <= pos_max_past
                    dq_acc = dq_acc + tl.dot(tl.where(in_pos, ds_dot, 0.0).to(k_pos.dtype), k_pos, input_precision = 'ieee')
                    dq_tail_acc = dq_tail_acc + tl.dot(tl.where(in_pos, 0.0, ds_dot).to(k.dtype), k, input_precision = 'ieee')
                else:
                    dq_acc = dq_acc + tl.dot(ds_dot.to(k_pos.dtype), k_pos, input_precision = 'ieee')
            elif DO_DQ:
                dq_acc = dq_acc + tl.dot(ds_dot.to(k.dtype), k, input_precision = 'ieee')

        if DO_DCURV:
            cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
            tl.store(dCurv_partials_ptr + cta_id * H_q + head_q, dcurv_acc * scale)

        post_scale = (2.0 * scale) if SCORE_MODE == 1 else scale
        if SCORE_MODE == 2 or SCORE_MODE >= 4:
            row_coef = row_coef / u_q

        if HAS_POPE:
            if DO_DQ:
                dq_proj = dq_acc * cos_q + dqs_acc * sin_q
                if HAS_QK_POS_CUTOFF:
                    dq_proj = dq_proj + dq_tail_acc * cos_tail[None, :]
                if SCORE_MODE != 0:
                    dq_proj = dq_proj - row_coef[:, None] * mu_q
                dq_out = tl.sigmoid(q.to(tl.float32)) * dq_proj * post_scale
                _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, dq_out.to(dQ_ptr.dtype.element_ty), D_QK)
            if DO_POPE_BIAS:
                db_rows = mu_q * (dq_acc * sin_q - dqs_acc * cos_q)
                if HAS_QK_POS_CUTOFF:
                    db_rows = db_rows + mu_q * dq_tail_acc * sin_tail[None, :]
                db_tile = tl.sum(tl.where(m_valid[:, None], db_rows * post_scale, 0.0), axis = 0)
                cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
                tl.store(dPopeBias_partials_ptr + (cta_id * H_q + head_q) * D_QK + offs_dk, db_tile, mask = offs_dk < D_QK)
            return

        if HAS_DUAL_POPE:
            if DO_DQ or DO_POPE_BIAS or DO_POPE_INTER_BIAS:
                q_orig = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
                mu_q_out = _pope_mu_only(q_orig, m_valid, offs_dk, D_QK)
                theta_qi_out = _load_dual_pope_theta(PosQ0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 0, D_QK, POPE_INTRA_BIAS_MODE)
                theta_qe_out = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
                cos_qi, sin_qi = tl.cos(theta_qi_out), tl.sin(theta_qi_out)
                cos_qe, sin_qe = tl.cos(theta_qe_out), tl.sin(theta_qe_out)
                if HAS_QK_POS_CUTOFF:
                    tail_theta_out = _load_tail_pope_theta(PosK0_ptr, PosK1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, True, D_QK, HAS_POPE_INTER_BIAS)
                    cos_tail_out, sin_tail_out = tl.cos(tail_theta_out), tl.sin(tail_theta_out)
                if DO_DQ:
                    dq_proj = (dq_acc * cos_qi + dqs_acc * sin_qi) + (dq_e_acc * cos_qe + dqs_e_acc * sin_qe)
                    if HAS_QK_POS_CUTOFF:
                        dq_proj = dq_proj + dq_tail_acc * cos_tail_out[None, :]
                    if SCORE_MODE != 0:
                        dq_proj = dq_proj - row_coef[:, None] * mu_q_out
                    dq_out = tl.sigmoid(q_orig.to(tl.float32)) * dq_proj * post_scale
                    _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, dq_out.to(dQ_ptr.dtype.element_ty), D_QK)
                num_bias_slots: tl.constexpr = NUM_INTRA_BIASES + (1 if HAS_POPE_INTER_BIAS else 0)
                cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
                if DO_POPE_BIAS:
                    db_i_rows = tl.where(m_valid[:, None], mu_q_out * (dq_acc * sin_qi - dqs_acc * cos_qi) * post_scale, 0.0)
                    if POPE_INTRA_BIAS_MODE == 1:
                        tl.store(dPopeBias_partials_ptr + ((cta_id * num_bias_slots + 0) * H_q + head_q) * D_QK + offs_dk, tl.sum(db_i_rows, axis = 0), mask = offs_dk < D_QK)
                    elif POPE_INTRA_BIAS_MODE == 2:
                        q_bid_out = tl.load(QBiasId_ptr + batch_idx.to(tl.int64) * bias_id_q_sb + offs_m.to(tl.int64), mask = m_valid, other = -1)
                        for m_idx in range(NUM_INTRA_BIASES):
                            db_m = tl.sum(tl.where(q_bid_out[:, None] == m_idx, db_i_rows, 0.0), axis = 0)
                            tl.store(dPopeBias_partials_ptr + ((cta_id * num_bias_slots + m_idx) * H_q + head_q) * D_QK + offs_dk, db_m, mask = offs_dk < D_QK)
                if DO_POPE_INTER_BIAS:
                    db_e_rows = mu_q_out * (dq_e_acc * sin_qe - dqs_e_acc * cos_qe)
                    if HAS_QK_POS_CUTOFF:
                        db_e_rows = db_e_rows + mu_q_out * dq_tail_acc * sin_tail_out[None, :]
                    db_e_tile = tl.sum(tl.where(m_valid[:, None], db_e_rows * post_scale, 0.0), axis = 0)
                    tl.store(dPopeBias_partials_ptr + ((cta_id * num_bias_slots + NUM_INTRA_BIASES) * H_q + head_q) * D_QK + offs_dk, db_e_tile, mask = offs_dk < D_QK)
            return

        if not DO_DQ:
            return

        if HAS_DUAL_ROTARY:
            qi_c_out, qi_s_out = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 0, D_QK_PAD // 2)
            qe_c_out, qe_s_out = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
            dq_rot = _apply_rope(dq_acc, qi_c_out, qi_s_out, BLOCK_M, D_QK_PAD, True) + _apply_rope(dq_e_acc, qe_c_out, qe_s_out, BLOCK_M, D_QK_PAD, True)
            if HAS_QK_POS_CUTOFF:
                dq_rot = dq_rot + _apply_rope(dq_tail_acc, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, True)
            if SCORE_MODE != 0:
                q_orig = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK).to(tl.float32)
                dq_base = dq_rot - row_coef[:, None] * q_orig
            else:
                dq_base = dq_rot
            dq_out = dq_base * post_scale
            _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, dq_out.to(dQ_ptr.dtype.element_ty), D_QK)
            return

        dq_base = (dq_acc - row_coef[:, None] * q.to(tl.float32)) if SCORE_MODE != 0 else dq_acc
        dq_out = dq_base * post_scale
        if HAS_ROTARY:
            dq_out = _apply_rope(dq_out, q_cos, q_sin, BLOCK_M, D_QK_PAD, True)
            if HAS_QK_POS_CUTOFF:
                dq_out = dq_out + _apply_rope(dq_tail_acc, tail_c[None, :], tail_s[None, :], BLOCK_M, D_QK_PAD, True) * post_scale
        _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, dq_out.to(dQ_ptr.dtype.element_ty), D_QK)

    @triton.jit
    def _flash_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dK_ptr, dV_ptr,
        Mask_ptr, Bias_ptr,
        PosQ0_ptr, PosQ1_ptr, PosK0_ptr, PosK1_ptr,
        RelW_ptr, RelBank_ptr, Curv_ptr, CogMask_ptr,
        QSpan_ptr, KSpan_ptr, QBiasId_ptr,
        GM_ibuf_ptr, GM_fbuf_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        pos_q_sb, pos_k_sb, rel_max_dist, prefix_kv, pos_max_past, span_q_sb, span_k_sb, bias_id_q_sb, curv_scalar,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        HAS_ROTARY: tl.constexpr, HAS_DUAL_ROTARY: tl.constexpr, HAS_POPE: tl.constexpr, HAS_DUAL_POPE: tl.constexpr,
        HAS_POPE_BIAS: tl.constexpr, HAS_POPE_INTER_BIAS: tl.constexpr, POPE_INTRA_BIAS_MODE: tl.constexpr, NUM_INTRA_BIASES: tl.constexpr,
        HAS_REL_PROJ: tl.constexpr, REL_R: tl.constexpr,
        HAS_POS_CUTOFF: tl.constexpr, HAS_QK_POS_CUTOFF: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
        GM_K_MODE: tl.constexpr, GM_V_MODE: tl.constexpr,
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

        if HAS_KEY_MASK:
            km = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + offs_n, mask = n_valid, other = 0) != 0
            k_valid = n_valid & km
        else:
            k_valid = n_valid

        k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
        k_tail = k
        v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

        dk_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
        if HAS_QK_POS_CUTOFF:
            dk_tail_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
        dv_acc = tl.zeros([BLOCK_N, D_V_PAD], dtype = tl.float32)

        k_sq = 0.0
        if HAS_POPE:
            theta_k = _load_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_kv, offs_n, n_valid, offs_dk, pos_k_sb, D_QK, False)
            mu_k, cos_k, sin_k, k_c, k_s = _pope_cs_full(k, theta_k, n_valid, offs_dk, D_QK, k.dtype)
            if HAS_QK_POS_CUTOFF:
                k_tail = mu_k.to(k.dtype)
            dks_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                k_sq = tl.sum(mu_k * mu_k, axis = 1)
        elif HAS_DUAL_POPE:
            mu_k_init = _pope_mu_only(k, n_valid, offs_dk, D_QK)
            if HAS_QK_POS_CUTOFF:
                k_tail = mu_k_init.to(k.dtype)
            theta_ki_init = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_kv, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
            theta_ke_init = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_kv, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
            k_ic, k_is = _pope_from_mu(mu_k_init, theta_ki_init, k.dtype)
            k_ec, k_es = _pope_from_mu(mu_k_init, theta_ke_init, k.dtype)
            k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
            k_min = tl.min(k_span, axis = 0)
            k_max = tl.max(k_span, axis = 0)
            dks_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
            dk_e_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
            dks_e_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                k_sq = tl.sum(mu_k_init * mu_k_init, axis = 1)
        elif HAS_DUAL_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, True, D_QK_PAD // 2)
                k_tail = _apply_rope(k, tail_c[None, :], tail_s[None, :], BLOCK_N, D_QK_PAD, True).to(k.dtype)
            ki_cos, ki_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
            k_intra = _apply_rope(k, ki_cos, ki_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
            ke_cos, ke_sin = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
            k_inter = _apply_rope(k, ke_cos, ke_sin, BLOCK_N, D_QK_PAD, False).to(k.dtype)
            k_span = _load_span_ids(KSpan_ptr, batch_idx, offs_n, n_valid, span_k_sb)
            k_min = tl.min(k_span, axis = 0)
            k_max = tl.max(k_span, axis = 0)
            dk_e_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
            if SCORE_MODE != 0:
                k_f32 = k.to(tl.float32)
                k_sq = tl.sum(k_f32 * k_f32, axis = 1)
        elif HAS_ROTARY:
            if HAS_QK_POS_CUTOFF:
                tail_c, tail_s = _load_tail_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, pos_k_sb, N_k, False, D_QK_PAD // 2)
                k_tail = _apply_rope(k, tail_c[None, :], tail_s[None, :], BLOCK_N, D_QK_PAD, True).to(k.dtype)
            k_cos, k_sin = _load_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, D_QK_PAD // 2)
            k_rot = _apply_rope(k, k_cos, k_sin, BLOCK_N, D_QK_PAD, False)
            if SCORE_MODE != 0:
                k_sq = tl.sum(k_rot * k_rot, axis = 1)
            k = k_rot.to(k.dtype)
        else:
            if SCORE_MODE != 0:
                k_f32 = k.to(tl.float32)
                k_sq = tl.sum(k_f32 * k_f32, axis = 1)

        col_coef_total = tl.zeros([BLOCK_N], dtype = tl.float32) if (SCORE_MODE != 0 and DO_DK) else 0.0

        causal_offset = N_k - N_q
        q_lo, q_hi = _q_bounds(k_start, BLOCK_N, BLOCK_M, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)

        for g in range(group_size):
            head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
            q_base = (batch_idx * H_q + head_q).to(tl.int64) * N_q
            w_head_base = (batch_idx * H_q + head_q).to(tl.int64) * REL_R * N_q
            head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE

            curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
            u_k = tl.sqrt(1.0 + curv * k_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
            head_cog_2d = _cog_head_flag_1d(CogMask_ptr, head_q, COG_MODE)[:, None]
            col_coef_g = tl.zeros([BLOCK_N], dtype = tl.float32) if (SCORE_MODE != 0 and DO_DK) else 0.0
            if HAS_QK_POS_CUTOFF and HAS_POPE:
                cos_tail = tl.cos(_load_tail_pope_theta(PosK0_ptr, PosQ1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, False, D_QK, HAS_POPE_BIAS))
            elif HAS_QK_POS_CUTOFF and HAS_DUAL_POPE:
                cos_tail = tl.cos(_load_tail_pope_theta(PosK0_ptr, PosK1_ptr, batch_idx, head_q, offs_dk, pos_k_sb, N_k, True, D_QK, HAS_POPE_INTER_BIAS))

            for q_start in range(q_lo, q_hi, BLOCK_M):
                offs_m = q_start + tl.arange(0, BLOCK_M)
                m_valid = offs_m < N_q
                in_bounds = n_valid[:, None] & m_valid[None, :]

                q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
                do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
                lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
                delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

                if HAS_QK_POS_CUTOFF:
                    cutoff_max_dist = (q_start + BLOCK_M - 1) + causal_offset - k_start
                    cutoff_min_dist = q_start + causal_offset - (k_start + BLOCK_N - 1)
                    cutoff_pure_tail = cutoff_min_dist > pos_max_past
                    cutoff_pure_pos = cutoff_max_dist <= pos_max_past
                else:
                    cutoff_pure_tail = False
                    cutoff_pure_pos = True

                q_sq = tl.zeros([BLOCK_M], dtype = tl.float32) if SCORE_MODE != 0 else 0.0
                if HAS_POPE:
                    if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                        mu_q = _pope_mu_only(q, m_valid, offs_dk, D_QK)
                        if SCORE_MODE != 0:
                            q_sq = tl.sum(mu_q * mu_q, axis = 1)
                        q_tail = (mu_q * cos_tail[None, :]).to(q.dtype)
                        q_c = q_tail
                        q_s = q_tail
                        s_t = tl.dot(k_tail, tl.trans(q_tail), input_precision = 'ieee')
                    else:
                        theta_q = _load_pope_theta(PosQ0_ptr, PosQ1_ptr, batch_idx, head_q, offs_m, m_valid, offs_dk, pos_q_sb, D_QK, HAS_POPE_BIAS)
                        mu_q, q_c, q_s = _pope_mu_cs(q, theta_q, m_valid, offs_dk, D_QK, q.dtype)
                        q_tail = (mu_q * cos_tail[None, :]).to(q.dtype) if HAS_QK_POS_CUTOFF else q
                        if SCORE_MODE != 0:
                            q_sq = tl.sum(mu_q * mu_q, axis = 1)
                        s_t = _pope_qk_dot(k_c, k_s, q_c, q_s)
                        if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                            in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                            s_t = tl.where(in_pos_t, s_t, tl.dot(k_tail, tl.trans(q_tail), input_precision = 'ieee'))
                elif HAS_DUAL_POPE:
                    mu_q = _pope_mu_only(q, m_valid, offs_dk, D_QK)
                    q_tail = (mu_q * cos_tail[None, :]).to(q.dtype) if HAS_QK_POS_CUTOFF else q
                    if SCORE_MODE != 0:
                        q_sq = tl.sum(mu_q * mu_q, axis = 1)
                    if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                        q_lane_c = q_tail
                        q_lane_s = q_tail
                        q_span = tl.zeros([BLOCK_M], dtype = tl.int32)
                        pure_intra = (k_min != k_min)
                        pure_inter = (k_min != k_min)
                        s_t = tl.dot(k_tail, tl.trans(q_tail), input_precision = 'ieee')
                    else:
                        q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
                        q_min = tl.min(q_span, axis = 0)
                        q_max = tl.max(q_span, axis = 0)
                        pure_intra = (k_min >= 0) & (k_min == k_max) & (q_min == k_min) & (q_max == k_min)
                        pure_inter = (k_max < 0) | (q_max < 0) | (k_max < q_min) | (q_max < k_min)
                        if pure_intra:
                            theta_qi = _load_dual_pope_theta(PosQ0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 0, D_QK, POPE_INTRA_BIAS_MODE)
                            q_lane_c, q_lane_s = _pope_from_mu(mu_q, theta_qi, q.dtype)
                            s_t = _pope_qk_dot(k_ic, k_is, q_lane_c, q_lane_s)
                        elif pure_inter:
                            theta_qe = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
                            q_lane_c, q_lane_s = _pope_from_mu(mu_q, theta_qe, q.dtype)
                            s_t = _pope_qk_dot(k_ec, k_es, q_lane_c, q_lane_s)
                        else:
                            theta_qi = _load_dual_pope_theta(PosQ0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 0, D_QK, POPE_INTRA_BIAS_MODE)
                            theta_qe = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
                            q_lane_c, q_lane_s = _pope_from_mu(mu_q, theta_qi, q.dtype)
                            q_other_c, q_other_s = _pope_from_mu(mu_q, theta_qe, q.dtype)
                            same_span_t = (k_span[:, None] >= 0) & (k_span[:, None] == q_span[None, :])
                            s_t = tl.where(same_span_t, _pope_qk_dot(k_ic, k_is, q_lane_c, q_lane_s), _pope_qk_dot(k_ec, k_es, q_other_c, q_other_s))
                        if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                            in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                            s_t = tl.where(in_pos_t, s_t, tl.dot(k_tail, tl.trans(q_tail), input_precision = 'ieee'))
                elif HAS_DUAL_ROTARY:
                    if SCORE_MODE != 0:
                        q_f32 = q.to(tl.float32)
                        q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                    if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                        q_lane = q
                        q_span = tl.zeros([BLOCK_M], dtype = tl.int32)
                        pure_intra = (k_min != k_min)
                        pure_inter = (k_min != k_min)
                        s_t = tl.dot(k_tail, tl.trans(q), input_precision = 'ieee')
                    else:
                        q_span = _load_span_ids(QSpan_ptr, batch_idx, offs_m, m_valid, span_q_sb)
                        q_min = tl.min(q_span, axis = 0)
                        q_max = tl.max(q_span, axis = 0)
                        pure_intra = (k_min >= 0) & (k_min == k_max) & (q_min == k_min) & (q_max == k_min)
                        pure_inter = (k_max < 0) | (q_max < 0) | (k_max < q_min) | (q_max < k_min)
                        if pure_intra:
                            qi_cos, qi_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 0, D_QK_PAD // 2)
                            q_lane = _apply_rope(q, qi_cos, qi_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
                            s_t = tl.dot(k_intra, tl.trans(q_lane), input_precision = 'ieee')
                        elif pure_inter:
                            qe_cos, qe_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
                            q_lane = _apply_rope(q, qe_cos, qe_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
                            s_t = tl.dot(k_inter, tl.trans(q_lane), input_precision = 'ieee')
                        else:
                            qi_cos, qi_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 0, D_QK_PAD // 2)
                            qe_cos, qe_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
                            q_lane = _apply_rope(q, qi_cos, qi_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
                            q_other = _apply_rope(q, qe_cos, qe_sin, BLOCK_M, D_QK_PAD, False).to(q.dtype)
                            same_span_t = (k_span[:, None] >= 0) & (k_span[:, None] == q_span[None, :])
                            s_t = tl.where(
                                same_span_t,
                                tl.dot(k_intra, tl.trans(q_lane), input_precision = 'ieee'),
                                tl.dot(k_inter, tl.trans(q_other), input_precision = 'ieee')
                            )
                        if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                            in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                            s_t = tl.where(in_pos_t, s_t, tl.dot(k_tail, tl.trans(q), input_precision = 'ieee'))
                elif HAS_ROTARY:
                    if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                        if SCORE_MODE != 0:
                            q_f32 = q.to(tl.float32)
                            q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                        q_pos = q
                        s_t = tl.dot(k_tail, tl.trans(q), input_precision = 'ieee')
                    else:
                        q_cos, q_sin = _load_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, D_QK_PAD // 2)
                        q_rot = _apply_rope(q, q_cos, q_sin, BLOCK_M, D_QK_PAD, False)
                        if SCORE_MODE != 0:
                            q_sq = tl.sum(q_rot * q_rot, axis = 1)
                        q_pos = q_rot.to(q.dtype)
                        s_t = tl.dot(k, tl.trans(q_pos), input_precision = 'ieee')
                        if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                            in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                            s_t = tl.where(in_pos_t, s_t, tl.dot(k_tail, tl.trans(q), input_precision = 'ieee'))
                else:
                    if SCORE_MODE != 0:
                        q_f32 = q.to(tl.float32)
                        q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                    s_t = tl.dot(k, tl.trans(q), input_precision = 'ieee')

                u_q = tl.sqrt(1.0 + curv * q_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
                dot_t = s_t
                s_t = _eval_raw_score(dot_t, k_sq, u_k, q_sq, u_q, curv, SCORE_MODE)

                rel_overlap = _rel_proj_overlaps(q_start, k_start, causal_offset, prefix_kv, rel_max_dist, BLOCK_M, BLOCK_N, HAS_REL_PROJ, pos_max_past, HAS_POS_CUTOFF)
                rel_b = _load_rel_proj_tile(
                    RelW_ptr, RelBank_ptr, w_head_base, offs_m[None, :], offs_n[:, None], in_bounds, rel_overlap,
                    N_q, causal_offset, prefix_kv, rel_max_dist, BLOCK_N, BLOCK_M, HAS_REL_PROJ, REL_R, pos_max_past, HAS_POS_CUTOFF
                )

                s_log2, sec2 = _score_transform(
                    s_t, scale, softclamp, inv_softclamp,
                    Bias_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds,
                    bias_sb, bias_sh, bias_sq, rel_b,
                    True, HAS_BIAS, HAS_REL_PROJ, HAS_SOFTCLAMP
                )
                valid = _eval_qk_valid(
                    k_valid[:, None] & m_valid[None, :], offs_m[None, :], offs_n[:, None], causal_offset, window_size,
                    Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                    HAS_CAUSAL, HAS_WINDOW, False, False
                )

                cog_sign, s_mag = _cog_sign_and_mag(s_log2, head_cog_2d, COG_MODE)
                if HAS_FULL_MASK:
                    fm_f32 = _load_full_mask_f32(
                        Mask_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds, mask_sb, mask_sh, mask_sq
                    )
                    s_mag = s_mag + tl.log2(fm_f32)
                prob = tl.where(valid, tl.exp2(s_mag - lse[None, :]), 0.0)
                if COG_MODE != 0:
                    prob = prob * cog_sign
                if HAS_DROPOUT:
                    keep = _dropout_keep(head_seed, offs_m[None, :], offs_n[:, None], N_k, dropout_p)
                    p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
                else:
                    p_drop = prob

                if DO_DV:
                    mv = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds, N_q, N_k, causal_offset, 2, GM_V_MODE)
                    dv_acc = dv_acc + tl.dot((p_drop * mv).to(do.dtype), do, input_precision = 'ieee')

                if DO_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision = 'ieee')
                    if HAS_DROPOUT:
                        dp_t = tl.where(keep, dp_t * inv_keep_prob, 0.0)
                    ds_t = tl.where(valid, _cog_ds(prob, dp_t, delta[None, :], sec2, COG_MODE), 0.0)
                    if HAS_FULL_MASK:
                        ds_t = ds_t * fm_f32
                    mk = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds, N_q, N_k, causal_offset, 1, GM_K_MODE)
                    ds_t = ds_t * mk
                    ds_t_dot = ds_t
                    if SCORE_MODE == 3:
                        aw_dot, aw_self = _antipodal_bwd_weights(dot_t, k_sq, q_sq)
                        ds_t_dot = ds_t * aw_dot
                        col_coef_g = col_coef_g + tl.sum(ds_t * aw_self, axis = 1)
                    elif SCORE_MODE >= 4:
                        aw_dot, aw_self, _ = _minkowski_geod_bwd_weights(dot_t, k_sq, u_k, q_sq, u_q, curv, SCORE_MODE == 4, False)
                        ds_t_dot = ds_t * aw_dot
                        col_coef_g = col_coef_g + tl.sum(ds_t * aw_self * u_q[None, :], axis = 1)
                    elif SCORE_MODE == 1:
                        col_coef_g = col_coef_g + tl.sum(ds_t, axis = 1)
                    elif SCORE_MODE == 2:
                        col_coef_g = col_coef_g + tl.sum(ds_t * u_q[None, :], axis = 1)
                    if HAS_POPE:
                        if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                            dk_tail_acc = dk_tail_acc + tl.dot(ds_t_dot.to(q_tail.dtype), q_tail, input_precision = 'ieee')
                        else:
                            if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                                in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                                ds_t_pos = tl.where(in_pos_t, ds_t_dot, 0.0)
                                dk_tail_acc = dk_tail_acc + tl.dot(tl.where(in_pos_t, 0.0, ds_t_dot).to(q_tail.dtype), q_tail, input_precision = 'ieee')
                            else:
                                ds_t_pos = ds_t_dot
                            ds_t_cast = ds_t_pos.to(q_c.dtype)
                            dk_acc = dk_acc + tl.dot(ds_t_cast, q_c, input_precision = 'ieee')
                            dks_acc = dks_acc + tl.dot(ds_t_cast, q_s, input_precision = 'ieee')
                    elif HAS_DUAL_POPE:
                        if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                            dk_tail_acc = dk_tail_acc + tl.dot(ds_t_dot.to(q_tail.dtype), q_tail, input_precision = 'ieee')
                        else:
                            if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                                in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                                ds_t_pos = tl.where(in_pos_t, ds_t_dot, 0.0)
                                dk_tail_acc = dk_tail_acc + tl.dot(tl.where(in_pos_t, 0.0, ds_t_dot).to(q_tail.dtype), q_tail, input_precision = 'ieee')
                            else:
                                ds_t_pos = ds_t_dot
                            if pure_intra:
                                ds_t_cast = ds_t_pos.to(q_lane_c.dtype)
                                dk_acc = dk_acc + tl.dot(ds_t_cast, q_lane_c, input_precision = 'ieee')
                                dks_acc = dks_acc + tl.dot(ds_t_cast, q_lane_s, input_precision = 'ieee')
                            elif pure_inter:
                                ds_t_cast = ds_t_pos.to(q_lane_c.dtype)
                                dk_e_acc = dk_e_acc + tl.dot(ds_t_cast, q_lane_c, input_precision = 'ieee')
                                dks_e_acc = dks_e_acc + tl.dot(ds_t_cast, q_lane_s, input_precision = 'ieee')
                            else:
                                mu_q2 = _pope_mu_only(_load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK), m_valid, offs_dk, D_QK)
                                theta_qe2 = _load_dual_pope_theta(PosQ0_ptr, PosK1_ptr, QBiasId_ptr, batch_idx, head_q, H_q, offs_m, m_valid, offs_dk, pos_q_sb, bias_id_q_sb, N_q, 1, D_QK, 1 if HAS_POPE_INTER_BIAS else 0)
                                q_ec2, q_es2 = _pope_from_mu(mu_q2, theta_qe2, q_lane_c.dtype)
                                same_span_t = (k_span[:, None] >= 0) & (k_span[:, None] == q_span[None, :])
                                ds_t_intra = tl.where(same_span_t, ds_t_pos, 0.0).to(q_lane_c.dtype)
                                ds_t_inter = tl.where(same_span_t, 0.0, ds_t_pos).to(q_ec2.dtype)
                                dk_acc = dk_acc + tl.dot(ds_t_intra, q_lane_c, input_precision = 'ieee')
                                dks_acc = dks_acc + tl.dot(ds_t_intra, q_lane_s, input_precision = 'ieee')
                                dk_e_acc = dk_e_acc + tl.dot(ds_t_inter, q_ec2, input_precision = 'ieee')
                                dks_e_acc = dks_e_acc + tl.dot(ds_t_inter, q_es2, input_precision = 'ieee')
                    elif HAS_DUAL_ROTARY:
                        if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                            dk_tail_acc = dk_tail_acc + tl.dot(ds_t_dot.to(q.dtype), q, input_precision = 'ieee')
                        else:
                            if HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                                in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                                ds_t_pos = tl.where(in_pos_t, ds_t_dot, 0.0)
                                dk_tail_acc = dk_tail_acc + tl.dot(tl.where(in_pos_t, 0.0, ds_t_dot).to(q.dtype), q, input_precision = 'ieee')
                            else:
                                ds_t_pos = ds_t_dot
                            if pure_intra:
                                dk_acc = dk_acc + tl.dot(ds_t_pos.to(q_lane.dtype), q_lane, input_precision = 'ieee')
                            elif pure_inter:
                                dk_e_acc = dk_e_acc + tl.dot(ds_t_pos.to(q_lane.dtype), q_lane, input_precision = 'ieee')
                            else:
                                qe_cos, qe_sin = _load_dual_rotary_cs(PosQ0_ptr, PosQ1_ptr, batch_idx, offs_m, m_valid, pos_q_sb, N_q, 1, D_QK_PAD // 2)
                                q_inter = _apply_rope(_load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK), qe_cos, qe_sin, BLOCK_M, D_QK_PAD, False).to(q_lane.dtype)
                                same_span_t = (k_span[:, None] >= 0) & (k_span[:, None] == q_span[None, :])
                                ds_t_intra = tl.where(same_span_t, ds_t_pos, 0.0).to(q_lane.dtype)
                                ds_t_inter = tl.where(same_span_t, 0.0, ds_t_pos).to(q_inter.dtype)
                                dk_acc = dk_acc + tl.dot(ds_t_intra, q_lane, input_precision = 'ieee')
                                dk_e_acc = dk_e_acc + tl.dot(ds_t_inter, q_inter, input_precision = 'ieee')
                    elif HAS_ROTARY:
                        if HAS_QK_POS_CUTOFF and cutoff_pure_tail:
                            dk_tail_acc = dk_tail_acc + tl.dot(ds_t_dot.to(q.dtype), q, input_precision = 'ieee')
                        elif HAS_QK_POS_CUTOFF and (not cutoff_pure_pos):
                            in_pos_t = (offs_m[None, :] + causal_offset - offs_n[:, None]) <= pos_max_past
                            dk_acc = dk_acc + tl.dot(tl.where(in_pos_t, ds_t_dot, 0.0).to(q_pos.dtype), q_pos, input_precision = 'ieee')
                            dk_tail_acc = dk_tail_acc + tl.dot(tl.where(in_pos_t, 0.0, ds_t_dot).to(q.dtype), q, input_precision = 'ieee')
                        else:
                            dk_acc = dk_acc + tl.dot(ds_t_dot.to(q_pos.dtype), q_pos, input_precision = 'ieee')
                    else:
                        dk_acc = dk_acc + tl.dot(ds_t_dot.to(q.dtype), q, input_precision = 'ieee')

            if DO_DK:
                if SCORE_MODE == 1 or SCORE_MODE == 3:
                    col_coef_total = col_coef_total + col_coef_g
                elif SCORE_MODE == 2 or SCORE_MODE >= 4:
                    col_coef_total = col_coef_total + col_coef_g / u_k

        if DO_DV:
            _store_tile(dV_ptr, kv_base, offs_n, n_valid, offs_dv, dv_acc.to(dV_ptr.dtype.element_ty), D_V)

        if not DO_DK:
            return

        post_scale = (2.0 * scale) if SCORE_MODE == 1 else scale
        if HAS_POPE:
            dk_proj = dk_acc * cos_k + dks_acc * sin_k
            if HAS_QK_POS_CUTOFF:
                dk_proj = dk_proj + dk_tail_acc
            if SCORE_MODE != 0:
                dk_proj = dk_proj - col_coef_total[:, None] * mu_k
            dk_out = tl.sigmoid(k.to(tl.float32)) * dk_proj * post_scale
        elif HAS_DUAL_POPE:
            k_orig = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            theta_ki_out = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_kv, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 0, D_QK, 0)
            theta_ke_out = _load_dual_pope_theta(PosK0_ptr, PosQ1_ptr, QBiasId_ptr, batch_idx, head_kv, H_q, offs_n, n_valid, offs_dk, pos_k_sb, bias_id_q_sb, N_k, 1, D_QK, 0)
            dk_proj = (dk_acc * tl.cos(theta_ki_out) + dks_acc * tl.sin(theta_ki_out)) + (dk_e_acc * tl.cos(theta_ke_out) + dks_e_acc * tl.sin(theta_ke_out))
            if HAS_QK_POS_CUTOFF:
                dk_proj = dk_proj + dk_tail_acc
            if SCORE_MODE != 0:
                mu_k_out = _pope_mu_only(k_orig, n_valid, offs_dk, D_QK)
                dk_proj = dk_proj - col_coef_total[:, None] * mu_k_out
            dk_out = tl.sigmoid(k_orig.to(tl.float32)) * dk_proj * post_scale
        elif HAS_DUAL_ROTARY:
            ki_c_out, ki_s_out = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 0, D_QK_PAD // 2)
            ke_c_out, ke_s_out = _load_dual_rotary_cs(PosK0_ptr, PosK1_ptr, batch_idx, offs_n, n_valid, pos_k_sb, N_k, 1, D_QK_PAD // 2)
            dk_rot = _apply_rope(dk_acc, ki_c_out, ki_s_out, BLOCK_N, D_QK_PAD, True) + _apply_rope(dk_e_acc, ke_c_out, ke_s_out, BLOCK_N, D_QK_PAD, True)
            if HAS_QK_POS_CUTOFF:
                dk_rot = dk_rot + _apply_rope(dk_tail_acc, tail_c[None, :], tail_s[None, :], BLOCK_N, D_QK_PAD, False)
            if SCORE_MODE != 0:
                k_orig = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK).to(tl.float32)
                dk_base = dk_rot - col_coef_total[:, None] * k_orig
            else:
                dk_base = dk_rot
            dk_out = dk_base * post_scale
        else:
            dk_base = (dk_acc - col_coef_total[:, None] * k.to(tl.float32)) if SCORE_MODE != 0 else dk_acc
            dk_out = dk_base * post_scale
            if HAS_ROTARY:
                dk_out = _apply_rope(dk_out, k_cos, k_sin, BLOCK_N, D_QK_PAD, True)
                if HAS_QK_POS_CUTOFF:
                    dk_out = dk_out + _apply_rope(dk_tail_acc, tail_c[None, :], tail_s[None, :], BLOCK_N, D_QK_PAD, False) * post_scale

        _store_tile(dK_ptr, kv_base, offs_n, n_valid, offs_dk, dk_out.to(dK_ptr.dtype.element_ty), D_QK)

    # talking heads helpers

    @triton.jit
    def _load_talking_w(W_ptr, offs_h, H_PAD: tl.constexpr, HAS_W: tl.constexpr):
        if HAS_W:
            return tl.load(W_ptr + offs_h[:, None] * H_PAD + offs_h[None, :])
        return tl.zeros([H_PAD, H_PAD], dtype = tl.float32)

    @triton.jit
    def _load_scratch(ptr, offs_h, h_valid, offs_e, ELEMS: tl.constexpr):
        return tl.load(ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)

    @triton.jit
    def _store_scratch(ptr, offs_h, h_valid, offs_e, val, ELEMS: tl.constexpr):
        tl.store(ptr + offs_h[:, None] * ELEMS + offs_e[None, :], val, mask = h_valid[:, None])

    @triton.jit
    def _store_talking_partial(ptr, cta_id, offs_h, val, H_PAD: tl.constexpr):
        tl.store(ptr + cta_id * (H_PAD * H_PAD) + offs_h[:, None] * H_PAD + offs_h[None, :], val)

    @triton.jit
    def _talking_fill_scores(
        A_ptr, B_ptr, Out_cta_ptr, Curv_ptr,
        batch_idx, offs_a, offs_b, a_valid, b_valid,
        N_a, N_b, H_kv, scale, curv_scalar,
        H_Q: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr,
        A_IS_Q: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        group_size = H_Q // H_kv
        offs_d = tl.arange(0, D_PAD)
        offs_bo = tl.arange(0, BO)
        offs_bi = tl.arange(0, BI)

        for head_kv in range(H_kv):
            kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * (N_b if A_IS_Q else N_a)
            if A_IS_Q:
                b_tile = _load_tile(B_ptr, kv_base, offs_b, b_valid, offs_d, D)
                b_sq = tl.sum(b_tile.to(tl.float32) * b_tile.to(tl.float32), axis = 1) if SCORE_MODE != 0 else 0.0
            else:
                a_tile = _load_tile(A_ptr, kv_base, offs_a, a_valid, offs_d, D)
                a_sq = tl.sum(a_tile.to(tl.float32) * a_tile.to(tl.float32), axis = 1) if SCORE_MODE != 0 else 0.0

            for g in range(group_size):
                head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
                q_base = (batch_idx * H_Q + head_q).to(tl.int64) * (N_a if A_IS_Q else N_b)
                if A_IS_Q:
                    a_tile = _load_tile(A_ptr, q_base, offs_a, a_valid, offs_d, D)
                    a_sq = tl.sum(a_tile.to(tl.float32) * a_tile.to(tl.float32), axis = 1) if SCORE_MODE != 0 else 0.0
                else:
                    b_tile = _load_tile(B_ptr, q_base, offs_b, b_valid, offs_d, D)
                    b_sq = tl.sum(b_tile.to(tl.float32) * b_tile.to(tl.float32), axis = 1) if SCORE_MODE != 0 else 0.0

                dot = tl.dot(a_tile, tl.trans(b_tile), input_precision = 'ieee')
                curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
                u_a = tl.sqrt(1.0 + curv * a_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
                u_b = tl.sqrt(1.0 + curv * b_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
                raw = _eval_raw_score(dot, a_sq, u_a, b_sq, u_b, curv, SCORE_MODE)
                tile = raw * scale
                tl.store(Out_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :], tile)

    @triton.jit
    def _talking_accum_q(
        KV_ptr, W_cta_ptr, W_curv_cta_ptr, Out_f32_ptr,
        Q_ptr, Curv_ptr, dCurv_partials_ptr,
        batch_idx, cta_id, offs_m, offs_n, m_valid, n_valid,
        N_q, N_k, H_kv, curv_scalar,
        H_Q: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
        DO_OUT: tl.constexpr, DO_DCURV: tl.constexpr,
    ):
        group_size = H_Q // H_kv
        offs_d = tl.arange(0, D_PAD)
        offs_bo = tl.arange(0, BO)
        offs_bi = tl.arange(0, BI)

        for head_kv in range(H_kv):
            kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
            kv_tile = _load_tile(KV_ptr, kv_base, offs_n, n_valid, offs_d, D)
            k_sq = tl.sum(kv_tile.to(tl.float32) * kv_tile.to(tl.float32), axis = 1) if SCORE_MODE != 0 else 0.0

            for g in range(group_size):
                head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
                q_base = (batch_idx * H_Q + head_q).to(tl.int64) * N_q
                w_h = tl.load(W_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :])

                if SCORE_MODE != 0:
                    q_tile = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_d, D)
                    q_f32 = q_tile.to(tl.float32)
                    q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                    curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
                    u_q = tl.sqrt(1.0 + curv * q_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0
                    u_k = tl.sqrt(1.0 + curv * k_sq) if (SCORE_MODE == 2 or SCORE_MODE >= 4) else 1.0

                if (SCORE_MODE >= 4) and (DO_OUT or DO_DCURV):
                    dot_qk = tl.dot(q_tile, tl.trans(kv_tile), input_precision = 'ieee')
                    aw_dot4, aw_self4, aw_dc4 = _minkowski_geod_bwd_weights(dot_qk, q_sq, u_q, k_sq, u_k, curv, SCORE_MODE == 4, DO_DCURV)

                if DO_OUT:
                    o_cur = _load_tile(Out_f32_ptr, q_base, offs_m, m_valid, offs_d, D)
                    w_dot = w_h
                    if SCORE_MODE == 3:
                        dot_qk = tl.dot(q_tile, tl.trans(kv_tile), input_precision = 'ieee')
                        aw_dot, aw_self = _antipodal_bwd_weights(dot_qk, q_sq, k_sq)
                        w_dot = w_h * aw_dot
                    elif SCORE_MODE >= 4:
                        w_dot = w_h * aw_dot4
                    dot_wk = tl.dot(w_dot.to(kv_tile.dtype), kv_tile, input_precision = 'ieee')
                    if SCORE_MODE == 1:
                        row_coef = tl.sum(w_h, axis = 1)
                        o_next = o_cur + 2.0 * (dot_wk - row_coef[:, None] * q_f32)
                    elif SCORE_MODE == 2:
                        row_coef = tl.sum(w_h * u_k[None, :], axis = 1) / u_q
                        o_next = o_cur + dot_wk - row_coef[:, None] * q_f32
                    elif SCORE_MODE == 3:
                        row_coef = tl.sum(w_h * aw_self, axis = 1)
                        o_next = o_cur + dot_wk - row_coef[:, None] * q_f32
                    elif SCORE_MODE >= 4:
                        row_coef = tl.sum(w_h * aw_self4 * u_k[None, :], axis = 1) / u_q
                        o_next = o_cur + dot_wk - row_coef[:, None] * q_f32
                    else:
                        o_next = o_cur + dot_wk
                    _store_tile(Out_f32_ptr, q_base, offs_m, m_valid, offs_d, o_next, D)

                if DO_DCURV:
                    w_curv = tl.load(W_curv_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :])
                    dc_factor = aw_dc4 if (SCORE_MODE >= 4) else _minkowski_dc_factor(q_sq, u_q, k_sq, u_k)
                    dc_tile = tl.sum(tl.sum(w_curv * dc_factor, axis = 1), axis = 0)
                    dc_ptr = dCurv_partials_ptr + cta_id * H_Q + head_q
                    tl.store(dc_ptr, tl.load(dc_ptr) + dc_tile)

    @triton.jit
    def _talking_accum_kv(
        Q_ptr, K_ptr, dO_ptr, S_cta_ptr, dP_cta_ptr, dK_f32_ptr, dV_f32_ptr, Curv_ptr,
        batch_idx, offs_k, offs_q, k_valid, q_valid,
        N_q, N_k, H_kv, curv_scalar,
        H_Q: tl.constexpr, D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        group_size = H_Q // H_kv
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        offs_bo = tl.arange(0, BO)
        offs_bi = tl.arange(0, BI)

        for head_kv in range(H_kv):
            kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k

            if DO_DK:
                dk_cur = _load_tile(dK_f32_ptr, kv_base, offs_k, k_valid, offs_dk, D_QK)
                if SCORE_MODE != 0:
                    k_tile = _load_tile(K_ptr, kv_base, offs_k, k_valid, offs_dk, D_QK)
                    k_f32 = k_tile.to(tl.float32)
                    k_sq = tl.sum(k_f32 * k_f32, axis = 1)
            if DO_DV:
                dv_cur = _load_tile(dV_f32_ptr, kv_base, offs_k, k_valid, offs_dv, D_V)

            for g in range(group_size):
                head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
                q_base = (batch_idx * H_Q + head_q).to(tl.int64) * N_q

                if DO_DV:
                    do_tile = _load_tile(dO_ptr, q_base, offs_q, q_valid, offs_dv, D_V)
                    a_h = tl.load(dP_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :])
                    dv_cur = dv_cur + tl.dot(a_h.to(do_tile.dtype), do_tile, input_precision = 'ieee')
                if DO_DK:
                    q_tile = _load_tile(Q_ptr, q_base, offs_q, q_valid, offs_dk, D_QK)
                    ds_h = tl.load(S_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :])
                    ds_dot = ds_h
                    if SCORE_MODE == 3:
                        q_f32 = q_tile.to(tl.float32)
                        q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                        dot_kq = tl.dot(k_tile, tl.trans(q_tile), input_precision = 'ieee')
                        aw_dot, aw_self = _antipodal_bwd_weights(dot_kq, k_sq, q_sq)
                        ds_dot = ds_h * aw_dot
                    elif SCORE_MODE >= 4:
                        q_f32 = q_tile.to(tl.float32)
                        q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                        curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
                        u_k = tl.sqrt(1.0 + curv * k_sq)
                        u_q = tl.sqrt(1.0 + curv * q_sq)
                        dot_kq = tl.dot(k_tile, tl.trans(q_tile), input_precision = 'ieee')
                        aw_dot, aw_self, _ = _minkowski_geod_bwd_weights(dot_kq, k_sq, u_k, q_sq, u_q, curv, SCORE_MODE == 4, False)
                        ds_dot = ds_h * aw_dot
                    dot_dsq = tl.dot(ds_dot.to(q_tile.dtype), q_tile, input_precision = 'ieee')
                    if SCORE_MODE == 1:
                        col_coef = tl.sum(ds_h, axis = 1)
                        dk_cur = dk_cur + 2.0 * (dot_dsq - col_coef[:, None] * k_f32)
                    elif SCORE_MODE == 2:
                        q_f32 = q_tile.to(tl.float32)
                        q_sq = tl.sum(q_f32 * q_f32, axis = 1)
                        curv = _get_curv(Curv_ptr, head_q, curv_scalar, SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD)
                        u_k = tl.sqrt(1.0 + curv * k_sq)
                        u_q = tl.sqrt(1.0 + curv * q_sq)
                        col_coef = tl.sum(ds_h * u_q[None, :], axis = 1) / u_k
                        dk_cur = dk_cur + dot_dsq - col_coef[:, None] * k_f32
                    elif SCORE_MODE == 3:
                        col_coef = tl.sum(ds_h * aw_self, axis = 1)
                        dk_cur = dk_cur + dot_dsq - col_coef[:, None] * k_f32
                    elif SCORE_MODE >= 4:
                        col_coef = tl.sum(ds_h * aw_self * u_q[None, :], axis = 1) / u_k
                        dk_cur = dk_cur + dot_dsq - col_coef[:, None] * k_f32
                    else:
                        dk_cur = dk_cur + dot_dsq

            if DO_DK:
                _store_tile(dK_f32_ptr, kv_base, offs_k, k_valid, offs_dk, dk_cur, D_QK)
            if DO_DV:
                _store_tile(dV_f32_ptr, kv_base, offs_k, k_valid, offs_dv, dv_cur, D_V)

    @triton.jit
    def _talking_eval_logits(
        s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
        N_q, N_k, causal_offset, window_size,
        softclamp, inv_softclamp,
        Mask_ptr, Bias_ptr,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_PRE: tl.constexpr,
    ):
        if HAS_PRE:
            s_mix = tl.dot(w_pre, s_raw, input_precision = 'ieee')
        else:
            s_mix = s_raw

        in_qk = (gq_e < N_q) & (gk_e < N_k)
        base_valid = in_qk
        if HAS_CAUSAL:
            base_valid = base_valid & (gk_e <= gq_e + causal_offset)
        if HAS_WINDOW:
            base_valid = base_valid & (gk_e >= gq_e + causal_offset - window_size + 1)
        if HAS_KEY_MASK:
            km_e = tl.load(Mask_ptr + batch_idx.to(tl.int64) * N_k + gk_e, mask = gk_e < N_k, other = 0) != 0
            base_valid = base_valid & km_e

        in_hqk = h_valid[:, None] & in_qk[None, :]
        s_log2, sec2 = _score_transform(
            s_mix, 1.0, softclamp, inv_softclamp,
            Bias_ptr, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], in_hqk,
            bias_sb, bias_sh, bias_sq, 0.0,
            False, HAS_BIAS, False, HAS_SOFTCLAMP
        )

        valid = h_valid[:, None] & base_valid[None, :]
        if HAS_FULL_MASK:
            fm_offs = _strided_offset(batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], mask_sb, mask_sh, mask_sq)
            valid = valid & (tl.load(Mask_ptr + fm_offs, mask = in_hqk, other = 0) != 0)

        return s_log2, sec2, base_valid, valid

    @triton.jit
    def _talking_eval_probs(
        s_raw, w_pre, L_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
        batch_idx, offs_h, h_valid, gq_e, gk_e,
        N_q, N_k, causal_offset, window_size,
        softclamp, inv_softclamp,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        H_Q: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_PRE: tl.constexpr,
        COG_MODE: tl.constexpr,
    ):
        s_log2, sec2, base_valid, valid = _talking_eval_logits(
            s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
            N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
            Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
            HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
        )
        head_cog = _cog_head_flags_1d(CogMask_ptr, offs_h, h_valid, COG_MODE)
        cog_sign, s_mag = _cog_sign_and_mag(s_log2, head_cog[:, None], COG_MODE)
        stat_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + gq_e[None, :]
        stat_mask = h_valid[:, None] & (gq_e[None, :] < N_q)
        lse = tl.load(L_ptr + stat_offs, mask = stat_mask, other = float('inf'))
        prob = tl.where(valid, tl.exp2(s_mag - lse), 0.0)
        if COG_MODE != 0:
            prob = prob * cog_sign
        h_base_valid = h_valid[:, None] & base_valid[None, :]
        return prob, sec2, h_base_valid, valid, stat_offs, stat_mask

    @triton.jit
    def _talking_post_fwd(
        s_raw, prob, h_base_valid,
        w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
        dropout_p, inv_keep_prob,
        HAS_DROPOUT: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
    ):
        if HAS_DROPOUT:
            keep = _dropout_keep(head_seeds, gq_e[None, :], gk_e[None, :], N_k, dropout_p)
            p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
        else:
            keep = True
            p_drop = prob

        if HAS_POST:
            a_tilde = tl.dot(w_post, p_drop, input_precision = 'ieee')
        else:
            a_tilde = p_drop

        if HAS_PRE_SCALE_POST:
            gate = tl.dot(w_ps, s_raw, input_precision = 'ieee')
            a_hat = tl.where(h_base_valid, a_tilde * gate, 0.0)
        else:
            gate = 1.0
            a_hat = tl.where(h_base_valid, a_tilde, 0.0)

        return keep, p_drop, a_tilde, gate, a_hat

    @triton.jit
    def _talking_post_bwd(
        s_raw, prob, da_hat, h_base_valid,
        w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
        dropout_p, inv_keep_prob,
        HAS_DROPOUT: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
    ):
        da_hat = tl.where(h_base_valid, da_hat, 0.0)
        keep, p_drop, a_tilde, gate, a_hat = _talking_post_fwd(
            s_raw, prob, h_base_valid,
            w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
            dropout_p, inv_keep_prob,
            HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
        )

        if HAS_PRE_SCALE_POST:
            da_tilde = tl.where(h_base_valid, da_hat * gate, 0.0)
            dg = tl.where(h_base_valid, da_hat * a_tilde, 0.0)
        else:
            da_tilde = da_hat
            dg = 0.0

        if HAS_POST:
            dp_drop = tl.dot(tl.trans(w_post), da_tilde, input_precision = 'ieee')
        else:
            dp_drop = da_tilde

        if HAS_DROPOUT:
            da = tl.where(keep, dp_drop * inv_keep_prob, 0.0)
        else:
            da = dp_drop

        return p_drop, a_hat, da_tilde, dg, da

    @triton.jit
    def _talking_bwd_grad_tile(
        s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
        w_pre, w_post, w_ps,
        batch_idx, offs_h, h_valid, offs_e, gq_e, gk_e,
        N_q, N_k, causal_offset, window_size,
        softclamp, inv_softclamp,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        head_seeds, dropout_p, inv_keep_prob,
        H_Q: tl.constexpr, H_PAD: tl.constexpr, ELEMS: tl.constexpr, TILE_E: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        COG_MODE: tl.constexpr,
    ):
        s_raw = _load_scratch(s_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
        da_hat = _load_scratch(dp_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
        prob, sec2, h_base_valid, valid, stat_offs, stat_mask = _talking_eval_probs(
            s_raw, w_pre, L_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
            batch_idx, offs_h, h_valid, gq_e, gk_e,
            N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
            mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
            H_Q, HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE,
            COG_MODE
        )
        delta = tl.load(D_ptr + stat_offs, mask = stat_mask, other = 0.0)

        _, a_hat, _, dg, da = _talking_post_bwd(
            s_raw, prob, da_hat, h_base_valid,
            w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
            dropout_p, inv_keep_prob,
            HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
        )

        d_st = tl.where(valid, _cog_ds(prob, da, delta, sec2, COG_MODE), 0.0)
        if HAS_PRE_SCALE_POST:
            ds_ps = tl.dot(tl.trans(w_ps), dg, input_precision = 'ieee')
        else:
            ds_ps = tl.zeros([H_PAD, TILE_E], dtype = tl.float32)

        if HAS_PRE:
            ds_total = ds_ps + tl.dot(tl.trans(w_pre), d_st, input_precision = 'ieee')
        else:
            ds_total = ds_ps + d_st

        return s_raw, a_hat, d_st, ds_total, h_base_valid, valid

    # talking heads flash attention

    @triton.jit
    def _talking_fwd_lse_kernel(
        Q_ptr, K_ptr, L_ptr, S_buf_ptr,
        W_pre_ptr, Mask_ptr, Bias_ptr, Sink_ptr, Curv_ptr, CogMask_ptr,
        RunMax_buf_ptr, RunSum_buf_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq, curv_scalar,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_QK_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_SINK: tl.constexpr, SINK_PER_QUERY: tl.constexpr,
        HAS_PRE: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        num_q_blocks = tl.cdiv(N_q, BO)
        q_block = _lpt_q_block(tl.program_id(0), N_q, BO, HAS_CAUSAL)
        batch_idx = tl.program_id(1)
        q_start = q_block * BO
        if q_start >= N_q:
            return

        ELEMS: tl.constexpr = BO * BI
        TILE_E: tl.constexpr = R_CHUNK * BI
        NUM_R_BLKS: tl.constexpr = BO // R_CHUNK

        cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
        s_cta_ptr = S_buf_ptr + cta_id * H_PAD * ELEMS
        rm_cta = RunMax_buf_ptr + cta_id * H_PAD * BO
        rs_cta = RunSum_buf_ptr + cta_id * H_PAD * BO

        offs_m = q_start + tl.arange(0, BO)
        offs_h = tl.arange(0, H_PAD)
        h_valid = offs_h < H_Q
        m_valid = offs_m < N_q
        w_pre = _load_talking_w(W_pre_ptr, offs_h, H_PAD, HAS_PRE)
        head_cog = _cog_head_flags_1d(CogMask_ptr, offs_h, h_valid, COG_MODE)

        if HAS_SINK:
            if SINK_PER_QUERY:
                sink_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + offs_m[None, :]
                sink_v = tl.load(Sink_ptr + sink_offs, mask = h_valid[:, None] & m_valid[None, :], other = 0.0)
            else:
                sink_v = tl.load(Sink_ptr + offs_h, mask = h_valid, other = 0.0)[:, None]
            sink_eff = _cog_mag(sink_v, head_cog[:, None], COG_MODE)
            sink_ok = h_valid[:, None] & m_valid[None, :] & (sink_eff > -float('inf'))
            init_max = tl.where(sink_ok, sink_eff * LOG2E_C, -float('inf'))
            init_sum = tl.where(sink_ok, 1.0, 0.0)
        else:
            init_max = tl.full([H_PAD, BO], -float('inf'), dtype = tl.float32)
            init_sum = tl.zeros([H_PAD, BO], dtype = tl.float32)

        if NUM_R_BLKS == 1:
            run_max, run_sum = init_max, init_sum
        else:
            offs_bo = tl.arange(0, BO)
            tl.store(rm_cta + offs_h[:, None] * BO + offs_bo[None, :], init_max)
            tl.store(rs_cta + offs_h[:, None] * BO + offs_bo[None, :], init_sum)
            tl.debug_barrier()

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)

        for k_start in range(k_lo, k_hi, BI):
            offs_n = k_start + tl.arange(0, BI)
            _talking_fill_scores(
                Q_ptr, K_ptr, s_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, offs_n < N_k,
                N_q, N_k, H_kv, scale, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            tl.debug_barrier()  # sync [BO, BI] scratch stores before [H_PAD, TILE_E] loads

            for r_blk in range(NUM_R_BLKS):
                r_off = r_blk * R_CHUNK
                offs_r = r_off + tl.arange(0, R_CHUNK)
                offs_e = r_off * BI + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = _load_scratch(s_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
                s_log2, _, _, valid = _talking_eval_logits(
                    s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
                )

                s_mag = _cog_mag(s_log2, head_cog[:, None], COG_MODE)
                val_3d = tl.reshape(tl.where(valid, s_mag, -float('inf')), (H_PAD, R_CHUNK, BI))
                valid_3d = tl.reshape(valid, (H_PAD, R_CHUNK, BI))

                if NUM_R_BLKS == 1:
                    old_max, old_sum = run_max, run_sum
                else:
                    old_max = tl.load(rm_cta + offs_h[:, None] * BO + offs_r[None, :])
                    old_sum = tl.load(rs_cta + offs_h[:, None] * BO + offs_r[None, :])

                new_max, safe_new, alpha = _online_softmax_alpha(old_max, val_3d, valid_3d, axis = 2)
                new_sum = old_sum * alpha + tl.sum(tl.where(valid_3d, tl.exp2(val_3d - safe_new[:, :, None]), 0.0), axis = 2)

                if NUM_R_BLKS == 1:
                    run_max, run_sum = new_max, new_sum
                else:
                    tl.store(rm_cta + offs_h[:, None] * BO + offs_r[None, :], new_max)
                    tl.store(rs_cta + offs_h[:, None] * BO + offs_r[None, :], new_sum)

            tl.debug_barrier()  # ensure scratch reads / stat writes complete before next tile or final read

        if NUM_R_BLKS == 1:
            fin_max, fin_sum = run_max, run_sum
        else:
            offs_bo = tl.arange(0, BO)
            fin_max = tl.load(rm_cta + offs_h[:, None] * BO + offs_bo[None, :])
            fin_sum = tl.load(rs_cta + offs_h[:, None] * BO + offs_bo[None, :])

        safe_sum = tl.where(fin_sum > 0.0, fin_sum, 1.0)
        lse = tl.where(fin_sum > 0.0, fin_max + tl.log2(safe_sum), float('inf'))
        l_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + offs_m[None, :]
        tl.store(L_ptr + l_offs, lse, mask = h_valid[:, None] & m_valid[None, :])

    @triton.jit
    def _talking_fwd_out_kernel(
        Q_ptr, K_ptr, V_ptr, L_ptr, O_f32_ptr, S_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr, Mask_ptr, Bias_ptr, Curv_ptr, CogMask_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed, curv_scalar,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        num_q_blocks = tl.cdiv(N_q, BO)
        q_block = _lpt_q_block(tl.program_id(0), N_q, BO, HAS_CAUSAL)
        batch_idx = tl.program_id(1)
        q_start = q_block * BO
        if q_start >= N_q:
            return

        ELEMS: tl.constexpr = BO * BI
        TILE_E: tl.constexpr = R_CHUNK * BI
        NUM_R_BLKS: tl.constexpr = BO // R_CHUNK

        cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
        s_cta_ptr = S_buf_ptr + cta_id * H_PAD * ELEMS

        offs_m = q_start + tl.arange(0, BO)
        offs_h = tl.arange(0, H_PAD)
        h_valid = offs_h < H_Q
        m_valid = offs_m < N_q

        w_pre = _load_talking_w(W_pre_ptr, offs_h, H_PAD, HAS_PRE)
        w_post = _load_talking_w(W_post_ptr, offs_h, H_PAD, HAS_POST)
        w_ps = _load_talking_w(W_ps_ptr, offs_h, H_PAD, HAS_PRE_SCALE_POST)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seeds = rng_seed + (batch_idx * H_Q + offs_h[:, None]) * RNG_HEAD_STRIDE

        for k_start in range(k_lo, k_hi, BI):
            offs_n = k_start + tl.arange(0, BI)
            n_valid = offs_n < N_k

            _talking_fill_scores(
                Q_ptr, K_ptr, s_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            tl.debug_barrier()

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = _load_scratch(s_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
                prob, _, h_base_valid, _, _, _ = _talking_eval_probs(
                    s_raw, w_pre, L_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
                    batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    H_Q, HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE,
                    COG_MODE
                )
                _, _, _, _, a_hat = _talking_post_fwd(
                    s_raw, prob, h_base_valid,
                    w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
                    dropout_p, inv_keep_prob,
                    HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
                )
                _store_scratch(s_cta_ptr, offs_h, h_valid, offs_e, a_hat, ELEMS)

            tl.debug_barrier()
            _talking_accum_q(
                V_ptr, s_cta_ptr, s_cta_ptr, O_f32_ptr, Q_ptr, Curv_ptr, Curv_ptr,
                batch_idx, cta_id, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, 0.0, H_Q, D_V, D_V_PAD, BO, BI, GQA_MOD_LAYOUT,
                0, False, False, True, False
            )
            tl.debug_barrier()

    @triton.jit
    def _talking_bwd_delta_dw_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        dW_post_partials_ptr, dW_ps_partials_ptr,
        Mask_ptr, Bias_ptr, Curv_ptr, CogMask_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed, curv_scalar,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        DO_DW_POST: tl.constexpr, DO_DW_PS: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
    ):
        num_q_blocks = tl.cdiv(N_q, BO)
        q_block = _lpt_q_block(tl.program_id(0), N_q, BO, HAS_CAUSAL)
        batch_idx = tl.program_id(1)
        q_start = q_block * BO
        if q_start >= N_q:
            return

        ELEMS: tl.constexpr = BO * BI
        TILE_E: tl.constexpr = R_CHUNK * BI
        NUM_R_BLKS: tl.constexpr = BO // R_CHUNK

        cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
        s_cta_ptr = S_buf_ptr + cta_id * H_PAD * ELEMS
        dp_cta_ptr = dP_buf_ptr + cta_id * H_PAD * ELEMS

        offs_m = q_start + tl.arange(0, BO)
        offs_h = tl.arange(0, H_PAD)
        h_valid = offs_h < H_Q
        m_valid = offs_m < N_q

        w_pre = _load_talking_w(W_pre_ptr, offs_h, H_PAD, HAS_PRE)
        w_post = _load_talking_w(W_post_ptr, offs_h, H_PAD, HAS_POST)
        w_ps = _load_talking_w(W_ps_ptr, offs_h, H_PAD, HAS_PRE_SCALE_POST)
        dw_post_acc = tl.zeros([H_PAD, H_PAD], dtype = tl.float32)
        dw_ps_acc = tl.zeros([H_PAD, H_PAD], dtype = tl.float32)
        if NUM_R_BLKS == 1:
            delta_acc = tl.zeros([H_PAD, BO], dtype = tl.float32)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seeds = rng_seed + (batch_idx * H_Q + offs_h[:, None]) * RNG_HEAD_STRIDE

        for k_start in range(k_lo, k_hi, BI):
            offs_n = k_start + tl.arange(0, BI)
            n_valid = offs_n < N_k

            _talking_fill_scores(
                Q_ptr, K_ptr, s_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            _talking_fill_scores(
                dO_ptr, V_ptr, dp_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, 1.0, 0.0, H_Q, D_V, D_V_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                0, False, False
            )
            tl.debug_barrier()

            for r_blk in range(NUM_R_BLKS):
                r_off = r_blk * R_CHUNK
                offs_r = r_off + tl.arange(0, R_CHUNK)
                offs_e = r_off * BI + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = _load_scratch(s_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
                da_hat = _load_scratch(dp_cta_ptr, offs_h, h_valid, offs_e, ELEMS)
                prob, _, h_base_valid, _, _, _ = _talking_eval_probs(
                    s_raw, w_pre, L_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
                    batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    H_Q, HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE,
                    COG_MODE
                )

                p_drop, _, da_tilde, dg, da = _talking_post_bwd(
                    s_raw, prob, da_hat, h_base_valid,
                    w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
                    dropout_p, inv_keep_prob,
                    HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
                )

                if DO_DW_PS:
                    dw_ps_acc = dw_ps_acc + tl.dot(dg, tl.trans(s_raw), input_precision = 'ieee')
                if DO_DW_POST:
                    dw_post_acc = dw_post_acc + tl.dot(da_tilde, tl.trans(p_drop), input_precision = 'ieee')

                contrib = tl.sum(tl.reshape(prob * da, (H_PAD, R_CHUNK, BI)), axis = 2)
                if NUM_R_BLKS == 1:
                    delta_acc = delta_acc + contrib
                else:
                    d_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + (q_start + offs_r[None, :])
                    d_mask = h_valid[:, None] & ((q_start + offs_r[None, :]) < N_q)
                    tl.store(D_ptr + d_offs, tl.load(D_ptr + d_offs, mask = d_mask, other = 0.0) + contrib, mask = d_mask)

            tl.debug_barrier()

        if NUM_R_BLKS == 1:
            d_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + offs_m[None, :]
            tl.store(D_ptr + d_offs, delta_acc, mask = h_valid[:, None] & m_valid[None, :])
        if DO_DW_POST:
            _store_talking_partial(dW_post_partials_ptr, cta_id, offs_h, dw_post_acc, H_PAD)
        if DO_DW_PS:
            _store_talking_partial(dW_ps_partials_ptr, cta_id, offs_h, dw_ps_acc, H_PAD)

    @triton.jit
    def _talking_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dQ_f32_ptr, dBias_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        dW_pre_partials_ptr, dCurv_partials_ptr,
        Mask_ptr, Bias_ptr, Curv_ptr, CogMask_ptr,
        GM_ibuf_ptr, GM_fbuf_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed, curv_scalar,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        DO_DQ: tl.constexpr, DO_DW_PRE: tl.constexpr, DO_DCURV: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
        GM_Q_MODE: tl.constexpr, GM_BIAS_MODE: tl.constexpr,
    ):
        num_q_blocks = tl.cdiv(N_q, BO)
        q_block = _lpt_q_block(tl.program_id(0), N_q, BO, HAS_CAUSAL)
        batch_idx = tl.program_id(1)
        q_start = q_block * BO
        if q_start >= N_q:
            return

        ELEMS: tl.constexpr = BO * BI
        TILE_E: tl.constexpr = R_CHUNK * BI
        NUM_R_BLKS: tl.constexpr = BO // R_CHUNK

        cta_id = (batch_idx * num_q_blocks + q_block).to(tl.int64)
        s_cta_ptr = S_buf_ptr + cta_id * H_PAD * ELEMS
        dp_cta_ptr = dP_buf_ptr + cta_id * H_PAD * ELEMS

        offs_m = q_start + tl.arange(0, BO)
        offs_h = tl.arange(0, H_PAD)
        h_valid = offs_h < H_Q
        m_valid = offs_m < N_q

        w_pre = _load_talking_w(W_pre_ptr, offs_h, H_PAD, HAS_PRE)
        w_post = _load_talking_w(W_post_ptr, offs_h, H_PAD, HAS_POST)
        w_ps = _load_talking_w(W_ps_ptr, offs_h, H_PAD, HAS_PRE_SCALE_POST)
        dw_pre_acc = tl.zeros([H_PAD, H_PAD], dtype = tl.float32)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seeds = rng_seed + (batch_idx * H_Q + offs_h[:, None]) * RNG_HEAD_STRIDE

        for k_start in range(k_lo, k_hi, BI):
            offs_n = k_start + tl.arange(0, BI)
            n_valid = offs_n < N_k

            _talking_fill_scores(
                Q_ptr, K_ptr, s_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            _talking_fill_scores(
                dO_ptr, V_ptr, dp_cta_ptr, Curv_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, 1.0, 0.0, H_Q, D_V, D_V_PAD, BO, BI, True, GQA_MOD_LAYOUT,
                0, False, False
            )
            tl.debug_barrier()

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw, _, d_st, ds_total, h_base_valid, valid = _talking_bwd_grad_tile(
                    s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
                    w_pre, w_post, w_ps,
                    batch_idx, offs_h, h_valid, offs_e, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    head_seeds, dropout_p, inv_keep_prob,
                    H_Q, H_PAD, ELEMS, TILE_E,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK,
                    HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, HAS_PRE, HAS_POST, HAS_PRE_SCALE_POST,
                    COG_MODE
                )

                in_hqk = h_valid[:, None] & (gq_e[None, :] < N_q) & (gk_e[None, :] < N_k)
                if HAS_BIAS_GRAD or DO_DCURV:
                    mb = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], in_hqk, N_q, N_k, causal_offset, 3, GM_BIAS_MODE)
                if HAS_BIAS_GRAD:
                    _store_dbias(
                        dBias_ptr, d_st * mb, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :],
                        valid, in_hqk, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST
                    )

                if DO_DW_PRE:
                    dw_pre_acc = dw_pre_acc + tl.dot(d_st, tl.trans(s_raw), input_precision = 'ieee')

                if DO_DQ:
                    mq = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], in_hqk, N_q, N_k, causal_offset, 0, GM_Q_MODE)
                    _store_scratch(s_cta_ptr, offs_h, h_valid, offs_e, tl.where(h_base_valid, ds_total * scale * mq, 0.0), ELEMS)
                if DO_DCURV:
                    _store_scratch(dp_cta_ptr, offs_h, h_valid, offs_e, tl.where(h_base_valid, ds_total * scale * mb, 0.0), ELEMS)

            tl.debug_barrier()
            if DO_DQ or DO_DCURV:
                _talking_accum_q(
                    K_ptr, s_cta_ptr, dp_cta_ptr, dQ_f32_ptr, Q_ptr, Curv_ptr, dCurv_partials_ptr,
                    batch_idx, cta_id, offs_m, offs_n, m_valid, n_valid,
                    N_q, N_k, H_kv, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, GQA_MOD_LAYOUT,
                    SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD, DO_DQ, DO_DCURV
                )
                tl.debug_barrier()

        if DO_DW_PRE:
            _store_talking_partial(dW_pre_partials_ptr, cta_id, offs_h, dw_pre_acc, H_PAD)

    @triton.jit
    def _talking_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dK_f32_ptr, dV_f32_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        Mask_ptr, Bias_ptr, Curv_ptr, CogMask_ptr,
        GM_ibuf_ptr, GM_fbuf_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed, curv_scalar,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr, COG_MODE: tl.constexpr,
        SCORE_MODE: tl.constexpr, CURV_IS_TENSOR: tl.constexpr, CURV_PER_HEAD: tl.constexpr,
        GM_K_MODE: tl.constexpr, GM_V_MODE: tl.constexpr,
    ):
        num_k_blocks = tl.cdiv(N_k, BO)
        k_block = tl.program_id(0)
        batch_idx = tl.program_id(1)
        k_start = k_block * BO
        if k_start >= N_k:
            return

        ELEMS: tl.constexpr = BO * BI
        TILE_E: tl.constexpr = R_CHUNK * BI
        NUM_R_BLKS: tl.constexpr = BO // R_CHUNK

        cta_id = (batch_idx * num_k_blocks + k_block).to(tl.int64)
        s_cta_ptr = S_buf_ptr + cta_id * H_PAD * ELEMS
        dp_cta_ptr = dP_buf_ptr + cta_id * H_PAD * ELEMS

        offs_k = k_start + tl.arange(0, BO)
        offs_h = tl.arange(0, H_PAD)
        h_valid = offs_h < H_Q
        k_valid_row = offs_k < N_k

        w_pre = _load_talking_w(W_pre_ptr, offs_h, H_PAD, HAS_PRE)
        w_post = _load_talking_w(W_post_ptr, offs_h, H_PAD, HAS_POST)
        w_ps = _load_talking_w(W_ps_ptr, offs_h, H_PAD, HAS_PRE_SCALE_POST)

        causal_offset = N_k - N_q
        q_lo, q_hi = _q_bounds(k_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seeds = rng_seed + (batch_idx * H_Q + offs_h[:, None]) * RNG_HEAD_STRIDE

        for q_start in range(q_lo, q_hi, BI):
            offs_q = q_start + tl.arange(0, BI)
            q_valid = offs_q < N_q

            _talking_fill_scores(
                K_ptr, Q_ptr, s_cta_ptr, Curv_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_k, N_q, H_kv, scale, curv_scalar, H_Q, D_QK, D_QK_PAD, BO, BI, False, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            _talking_fill_scores(
                V_ptr, dO_ptr, dp_cta_ptr, Curv_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_k, N_q, H_kv, 1.0, 0.0, H_Q, D_V, D_V_PAD, BO, BI, False, GQA_MOD_LAYOUT,
                0, False, False
            )
            tl.debug_barrier()

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gk_e = k_start + (offs_e // BI)
                gq_e = q_start + (offs_e % BI)

                _, a_hat, _, ds_total, h_base_valid, _ = _talking_bwd_grad_tile(
                    s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr, CogMask_ptr,
                    w_pre, w_post, w_ps,
                    batch_idx, offs_h, h_valid, offs_e, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    head_seeds, dropout_p, inv_keep_prob,
                    H_Q, H_PAD, ELEMS, TILE_E,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK,
                    HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, HAS_PRE, HAS_POST, HAS_PRE_SCALE_POST,
                    COG_MODE
                )

                in_hqk = h_valid[:, None] & (gq_e[None, :] < N_q) & (gk_e[None, :] < N_k)
                if DO_DV:
                    mv = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], in_hqk, N_q, N_k, causal_offset, 2, GM_V_MODE)
                    _store_scratch(dp_cta_ptr, offs_h, h_valid, offs_e, a_hat * mv, ELEMS)
                if DO_DK:
                    mk = _eval_grad_mask(GM_ibuf_ptr, GM_fbuf_ptr, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], in_hqk, N_q, N_k, causal_offset, 1, GM_K_MODE)
                    _store_scratch(s_cta_ptr, offs_h, h_valid, offs_e, tl.where(h_base_valid, ds_total * scale * mk, 0.0), ELEMS)

            tl.debug_barrier()
            _talking_accum_kv(
                Q_ptr, K_ptr, dO_ptr, s_cta_ptr, dp_cta_ptr, dK_f32_ptr, dV_f32_ptr, Curv_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_q, N_k, H_kv, curv_scalar, H_Q, D_QK, D_V, D_QK_PAD, D_V_PAD, BO, BI,
                DO_DK, DO_DV, GQA_MOD_LAYOUT,
                SCORE_MODE, CURV_IS_TENSOR, CURV_PER_HEAD
            )
            tl.debug_barrier()

    # lucid preconditioner

    @triton.jit
    def _lucid_valid(Mask_ptr, mask_base, offs, in_bounds, HAS_KEY_MASK: tl.constexpr):
        if HAS_KEY_MASK:
            return in_bounds & (tl.load(Mask_ptr + mask_base + offs, mask = in_bounds, other = 0) != 0)
        return in_bounds

    @triton.jit
    def _lucid_rmsnorm_k_kernel(
        K_ptr, K_rn_ptr, InvRms_ptr,
        N, H_kv, eps,
        D_K: tl.constexpr, DK_PAD: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row_start = tl.program_id(0) * BLOCK_N
        head_off = (tl.program_id(2) * H_kv + tl.program_id(1)).to(tl.int64) * N
        offs_n = row_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, DK_PAD)
        n_valid = offs_n < N

        k = _load_tile(K_ptr, head_off, offs_n, n_valid, offs_d, D_K).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis = 1) / D_K + eps)

        tl.store(InvRms_ptr + head_off + offs_n, inv_rms, mask = n_valid)
        _store_tile(K_rn_ptr, head_off, offs_n, n_valid, offs_d, k * inv_rms[:, None], D_K)

    @triton.jit
    def _lucid_tril_solve_kernel(
        K_rn_ptr, RHS_ptr, Beta_ptr, Mask_ptr, Out_f32_ptr,
        N, H_kv, chunk_len,
        scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr,
        BT: tl.constexpr,
        UPPER: tl.constexpr, HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        SCALE_RHS: tl.constexpr = True,
    ):
        chunk_id = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        chunk_start = chunk_id * chunk_len
        chunk_end = tl.minimum(N, chunk_start + chunk_len)
        if chunk_start >= N:
            return

        head_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N
        mask_base = batch_idx.to(tl.int64) * N
        offs_t = tl.arange(0, BT)
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)
        num_blocks = tl.cdiv(chunk_end - chunk_start, BT)

        for step in range(num_blocks):
            block_i = (num_blocks - 1 - step) if UPPER else step
            offs_r = chunk_start + block_i * BT + offs_t
            r_in = offs_r < chunk_end
            r_valid = _lucid_valid(Mask_ptr, mask_base, offs_r, r_in, HAS_KEY_MASK)

            k_i = _load_tile(K_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)
            rhs = _load_tile(RHS_ptr, head_off, offs_r, r_valid, offs_dv, D_V).to(tl.float32)

            if HAS_BETA:
                beta_i = tl.load(Beta_ptr + head_off + offs_r, mask = r_in, other = 1.0).to(tl.float32)
                if (not UPPER) and SCALE_RHS:
                    rhs = rhs * beta_i[:, None]
            else:
                beta_i = tl.full([BT], 1.0, dtype = tl.float32)

            # off-diagonal blocks

            j_lo = (block_i + 1) if UPPER else 0
            j_hi = num_blocks if UPPER else block_i

            for block_j in range(j_lo, j_hi):
                offs_c = chunk_start + block_j * BT + offs_t
                c_in = offs_c < chunk_end
                c_valid = _lucid_valid(Mask_ptr, mask_base, offs_c, c_in, HAS_KEY_MASK)

                k_j = _load_tile(K_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)
                y_j = _load_tile(Out_f32_ptr, head_off, offs_c, c_in, offs_dv, D_V)

                w = tl.exp2(tl.dot(k_i, tl.trans(k_j), input_precision = 'ieee') * scale_log2 - diag_shift_log2)
                if HAS_BETA:
                    if UPPER:
                        beta_c = tl.load(Beta_ptr + head_off + offs_c, mask = c_in, other = 1.0).to(tl.float32)
                        w = w * beta_c[None, :]
                    else:
                        w = w * beta_i[:, None]

                w = tl.where(r_valid[:, None] & c_valid[None, :], w, 0.0)
                rhs = rhs - tl.dot(w, y_j, input_precision = 'ieee')

            # diagonal unitriangular solve

            tri_mask = (offs_t[None, :] > offs_t[:, None]) if UPPER else (offs_t[:, None] > offs_t[None, :])
            w_ii = tl.exp2(tl.dot(k_i, tl.trans(k_i), input_precision = 'ieee') * scale_log2 - diag_shift_log2)
            if HAS_BETA:
                w_ii = w_ii * (beta_i[None, :] if UPPER else beta_i[:, None])
            w_ii = tl.where(tri_mask & r_valid[:, None] & r_valid[None, :], w_ii, 0.0)

            y_cur = rhs
            for s in tl.static_range(1, BT):
                is_r = offs_t == ((BT - 1 - s) if UPPER else s)
                w_r = tl.sum(tl.where(is_r[:, None], w_ii, 0.0), axis = 0)
                sub = tl.sum(w_r[:, None] * y_cur, axis = 0)
                y_cur = tl.where(is_r[:, None], y_cur - sub[None, :], y_cur)

            _store_tile(Out_f32_ptr, head_off, offs_r, r_in, offs_dv, y_cur, D_V)
            tl.debug_barrier()

    @triton.jit
    def _lucid_bwd_dk_sweep(
        K_rn_ptr, ColV_ptr, Beta_ptr, Mask_ptr,
        row_v, k_i, beta_i, offs_r, r_valid,
        head_off, mask_base, col_lo, col_hi, chunk_end,
        scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr, BT: tl.constexpr,
        UPPER: tl.constexpr, HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        DO_DK: tl.constexpr, DO_DBETA: tl.constexpr,
    ):
        offs_t = tl.arange(0, BT)
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)
        dk_acc = tl.zeros([BT, DK_PAD], dtype = tl.float32)
        dbeta_acc = tl.zeros([BT], dtype = tl.float32)

        for col_start in range(col_lo, col_hi, BT):
            offs_c = col_start + offs_t
            c_in = offs_c < chunk_end
            c_valid = _lucid_valid(Mask_ptr, mask_base, offs_c, c_in, HAS_KEY_MASK)

            col_v = _load_tile(ColV_ptr, head_off, offs_c, c_in, offs_dv, D_V)
            k_j = _load_tile(K_rn_ptr, head_off, offs_c, c_in, offs_dk, D_K)

            grad_mat = -tl.dot(row_v, tl.trans(col_v), input_precision = 'ieee')
            kk = tl.dot(k_i, tl.trans(k_j), input_precision = 'ieee')
            tri = (offs_c[None, :] > offs_r[:, None]) if UPPER else (offs_r[:, None] > offs_c[None, :])
            dp_exp = tl.where(tri & r_valid[:, None] & c_valid[None, :], grad_mat * tl.exp2(kk * scale_log2 - diag_shift_log2), 0.0)

            if DO_DBETA and not UPPER:
                dbeta_acc = dbeta_acc + tl.sum(dp_exp, axis = 1)

            if DO_DK:
                if HAS_BETA:
                    if UPPER:
                        beta_c = tl.load(Beta_ptr + head_off + offs_c, mask = c_in, other = 1.0).to(tl.float32)
                        w = dp_exp * beta_c[None, :]
                    else:
                        w = dp_exp * beta_i[:, None]
                else:
                    w = dp_exp

                dk_acc = dk_acc + tl.dot(w, k_j, input_precision = 'ieee')

        return dk_acc, dbeta_acc

    @triton.jit
    def _lucid_bwd_dk_kernel(
        K_rn_ptr, InvRms_ptr, Y_f32_ptr, dV_tilde_f32_ptr, Beta_ptr, Mask_ptr,
        dK_out_ptr, dBeta_out_ptr,
        N, H_kv, chunk_len, blocks_per_chunk,
        scale, scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr, BT: tl.constexpr,
        HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
        DO_DK: tl.constexpr, DO_DBETA: tl.constexpr,
    ):
        pid_x = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        chunk_id = pid_x // blocks_per_chunk
        chunk_start = chunk_id * chunk_len
        chunk_end = tl.minimum(N, chunk_start + chunk_len)
        row_start = chunk_start + (pid_x - chunk_id * blocks_per_chunk) * BT
        if row_start >= chunk_end:
            return

        head_off = (batch_idx * H_kv + head_kv).to(tl.int64) * N
        mask_base = batch_idx.to(tl.int64) * N
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)
        offs_r = row_start + tl.arange(0, BT)
        r_in = offs_r < chunk_end
        r_valid = _lucid_valid(Mask_ptr, mask_base, offs_r, r_in, HAS_KEY_MASK)

        k_i = _load_tile(K_rn_ptr, head_off, offs_r, r_in, offs_dk, D_K)
        dv_i = _load_tile(dV_tilde_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)

        if HAS_BETA:
            beta_i = tl.load(Beta_ptr + head_off + offs_r, mask = r_in, other = 1.0).to(tl.float32)
        else:
            beta_i = tl.full([BT], 1.0, dtype = tl.float32)

        dk_lo, dbeta_acc = _lucid_bwd_dk_sweep(
            K_rn_ptr, Y_f32_ptr, Beta_ptr, Mask_ptr,
            dv_i, k_i, beta_i, offs_r, r_valid,
            head_off, mask_base, chunk_start, row_start + 1, chunk_end,
            scale_log2, diag_shift_log2, D_K, D_V, DK_PAD, DV_PAD, BT,
            False, HAS_BETA, HAS_KEY_MASK, DO_DK, DO_DBETA
        )

        if DO_DK:
            inv_rms_i = tl.load(InvRms_ptr + head_off + offs_r, mask = r_in, other = 0.0)
            y_i = _load_tile(Y_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
            dk_hi, _ = _lucid_bwd_dk_sweep(
                K_rn_ptr, dV_tilde_f32_ptr, Beta_ptr, Mask_ptr,
                y_i, k_i, beta_i, offs_r, r_valid,
                head_off, mask_base, row_start, chunk_end, chunk_end,
                scale_log2, diag_shift_log2, D_K, D_V, DK_PAD, DV_PAD, BT,
                True, HAS_BETA, HAS_KEY_MASK, True, False
            )

            # rmsnorm vjp

            g_rn = (dk_lo + dk_hi) * scale
            dot_uk = tl.sum(g_rn * k_i, axis = 1) / D_K
            dk_out = inv_rms_i[:, None] * (g_rn - dot_uk[:, None] * k_i)
            _store_tile(dK_out_ptr, head_off, offs_r, r_in, offs_dk, dk_out.to(dK_out_ptr.dtype.element_ty), D_K)

        if DO_DBETA:
            tl.store(dBeta_out_ptr + head_off + offs_r, dbeta_acc, mask = r_in)

    # lucid split-k decode

    @triton.jit
    def _lucid_decode_split_kernel(
        Q_new_ptr, K_new_ptr, K_past_ptr, Y_past_ptr,
        Precond_partials_ptr, Out_partials_ptr, Max_partials_ptr, Sum_partials_ptr,
        L_past, chunk_start, H_q, H_kv, num_splits,
        attn_scale_log2, precond_scale_log2, diag_shift_log2, eps,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        head_kv = tl.program_id(1)
        batch_idx = tl.program_id(2)

        kv_head_idx = (batch_idx * H_kv + head_kv).to(tl.int64)
        group_size = H_q // H_kv
        split_len = tl.cdiv(L_past, num_splits)
        t_start = split_id * split_len
        t_end = tl.minimum(L_past, t_start + split_len)

        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)
        dk_mask = offs_dk < D_K
        dv_mask = offs_dv < D_V

        k_new = tl.load(K_new_ptr + kv_head_idx * D_K + offs_dk, mask = dk_mask, other = 0.0).to(tl.float32)
        k_new_norm = k_new * tl.rsqrt(tl.sum(k_new * k_new) / D_K + eps)

        kv_past_row = kv_head_idx * L_past
        offs_bt = tl.arange(0, BLOCK_T)
        precond_acc = tl.zeros([DV_PAD], dtype = tl.float32)

        for g in range(group_size):
            head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
            q_head_idx = (batch_idx * H_q + head_q).to(tl.int64)
            q_vec = tl.load(Q_new_ptr + q_head_idx * D_K + offs_dk, mask = dk_mask, other = 0.0).to(tl.float32)

            run_max = -float('inf')
            run_sum = 0.0
            out_acc = tl.zeros([DV_PAD], dtype = tl.float32)

            for t_blk in range(t_start, t_end, BLOCK_T):
                offs_t = t_blk + offs_bt
                t_valid = offs_t < t_end

                k_tile = _load_tile(K_past_ptr, kv_past_row, offs_t, t_valid, offs_dk, D_K).to(tl.float32)
                y_tile = _load_tile(Y_past_ptr, kv_past_row, offs_t, t_valid, offs_dv, D_V).to(tl.float32)

                if g == 0:
                    in_chunk = t_valid & (offs_t >= chunk_start)
                    k_inv_rms = tl.rsqrt(tl.sum(k_tile * k_tile, axis = 1) / D_K + eps)
                    dot_kk = tl.sum(k_tile * k_new_norm[None, :], axis = 1) * k_inv_rms
                    p_kk = tl.where(in_chunk, tl.exp2(dot_kk * precond_scale_log2 - diag_shift_log2), 0.0)
                    precond_acc = precond_acc + tl.sum(p_kk[:, None] * y_tile, axis = 0)

                dot_qk = tl.sum(k_tile * q_vec[None, :], axis = 1) * attn_scale_log2
                new_max, safe_new, alpha = _online_softmax_alpha(run_max, dot_qk, t_valid, axis = 0)
                w = tl.where(t_valid, tl.exp2(dot_qk - safe_new), 0.0)
                run_sum = run_sum * alpha + tl.sum(w, axis = 0)
                out_acc = out_acc * alpha + tl.sum(w[:, None] * y_tile, axis = 0)
                run_max = new_max

            sp_off = q_head_idx * num_splits + split_id
            tl.store(Max_partials_ptr + sp_off, run_max)
            tl.store(Sum_partials_ptr + sp_off, run_sum)
            tl.store(Out_partials_ptr + sp_off * D_V + offs_dv, out_acc, mask = dv_mask)

        tl.store(Precond_partials_ptr + (kv_head_idx * num_splits + split_id) * D_V + offs_dv, precond_acc, mask = dv_mask)

    @triton.jit
    def _lucid_decode_reduce_kernel(
        Q_new_ptr, K_new_ptr, V_new_ptr, Beta_new_ptr,
        Precond_partials_ptr, Out_partials_ptr, Max_partials_ptr, Sum_partials_ptr,
        O_out_ptr, Y_new_out_ptr,
        H_q, H_kv, num_splits, attn_scale_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr,
        HAS_BETA: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
    ):
        head_kv = tl.program_id(0)
        batch_idx = tl.program_id(1)

        kv_head_idx = (batch_idx * H_kv + head_kv).to(tl.int64)
        group_size = H_q // H_kv
        offs_dk = tl.arange(0, DK_PAD)
        offs_dv = tl.arange(0, DV_PAD)
        dk_mask = offs_dk < D_K
        dv_mask = offs_dv < D_V

        k_new = tl.load(K_new_ptr + kv_head_idx * D_K + offs_dk, mask = dk_mask, other = 0.0).to(tl.float32)
        v_new = tl.load(V_new_ptr + kv_head_idx * D_V + offs_dv, mask = dv_mask, other = 0.0).to(tl.float32)

        if HAS_BETA:
            beta_val = tl.load(Beta_new_ptr + kv_head_idx).to(tl.float32)
        else:
            beta_val = 1.0

        precond_sum = tl.zeros([DV_PAD], dtype = tl.float32)
        for sp in range(num_splits):
            sp_ptr = Precond_partials_ptr + (kv_head_idx * num_splits + sp) * D_V + offs_dv
            precond_sum = precond_sum + tl.load(sp_ptr, mask = dv_mask, other = 0.0)

        y_new = beta_val * (v_new - precond_sum)
        tl.store(Y_new_out_ptr + kv_head_idx * D_V + offs_dv, y_new.to(Y_new_out_ptr.dtype.element_ty), mask = dv_mask)

        for g in range(group_size):
            head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
            q_head_idx = (batch_idx * H_q + head_q).to(tl.int64)
            q_new = tl.load(Q_new_ptr + q_head_idx * D_K + offs_dk, mask = dk_mask, other = 0.0).to(tl.float32)

            score_new = tl.sum(q_new * k_new) * attn_scale_log2
            merged_max = score_new
            for sp in range(num_splits):
                merged_max = tl.maximum(merged_max, tl.load(Max_partials_ptr + q_head_idx * num_splits + sp))

            w_new = tl.exp2(score_new - merged_max)
            merged_sum = w_new
            o_acc = w_new * y_new

            for sp in range(num_splits):
                sp_off = q_head_idx * num_splits + sp
                m_sp = tl.load(Max_partials_ptr + sp_off)
                w_sp = tl.where(m_sp == -float('inf'), 0.0, tl.exp2(m_sp - merged_max))
                merged_sum = merged_sum + w_sp * tl.load(Sum_partials_ptr + sp_off)
                o_acc = o_acc + w_sp * tl.load(Out_partials_ptr + sp_off * D_V + offs_dv, mask = dv_mask, other = 0.0)

            safe_sum = tl.where(merged_sum > 0.0, merged_sum, 1.0)
            inv_sum = tl.where(merged_sum > 0.0, 1.0 / safe_sum, 0.0)
            tl.store(O_out_ptr + q_head_idx * D_V + offs_dv, (o_acc * inv_sum).to(O_out_ptr.dtype.element_ty), mask = dv_mask)

# tile selection

def select_flash_tiles(dim_qk_pad: int, dim_v_pad: int, dtype: torch.dtype, has_pope: bool = False) -> tuple[int, int, int, int]:
    dim_max = max(dim_qk_pad * 2 if has_pope else dim_qk_pad, dim_v_pad)
    if dim_max <= 64 and dtype != torch.float32:
        return 64, 64, 4, 2
    if dim_max <= 128:
        return (64, 32, 4, 2) if dtype != torch.float32 else (32, 32, 4, 2)
    if dim_max <= 256:
        return (32, 32, 4, 2) if dtype != torch.float32 else (16, 16, 4, 1)
    return 16, 16, 4, 1

def select_talking_tiles(heads: int) -> tuple[int, int, int, int]:
    h_pad = next_pow2_ge16(heads)
    r_chunk = 16 if h_pad <= 16 else (8 if h_pad <= 32 else 2)
    return h_pad, 16, 16, r_chunk

def talking_kernel_kwargs(
    heads: int, h_pad: int, dim_qk: int, dim_v: int,
    bo: int, bi: int, r_chunk: int,
    has_pre: bool, has_post: bool, has_ps: bool,
    config: FlashConfig, has_mask: bool, has_bias: bool
) -> dict:
    return dict(
        H_Q = heads, H_PAD = h_pad,
        D_QK = dim_qk, D_V = dim_v,
        D_QK_PAD = next_pow2_ge16(dim_qk), D_V_PAD = next_pow2_ge16(dim_v),
        BO = bo, BI = bi, R_CHUNK = r_chunk,
        HAS_PRE = has_pre, HAS_POST = has_post, HAS_PRE_SCALE_POST = has_ps,
        **config.kernel_flags(has_mask, has_bias),
        **config.score_kernel_flags(),
        num_warps = 4, num_stages = 1
    )

# flash autograd & launchers

def launch_flash_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_logits: Tensor | None,
    config: FlashConfig, rng_seed: int
):
    with raw_kernel_context():
        q, k, v = (unwrap_primal(t).contiguous() for t in (q, k, v))
        mask_u8, bias_f32, sink_logits = (unwrap_optional_primal(t) for t in (mask_u8, bias_f32, sink_logits))
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)
        dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
        double_qk_tiles = config.pos.has_pope or config.pos.has_dual_pope or config.pos.has_dual_rotary or (
            config.pos.has_qk_pos_cutoff and (config.pos.has_rel_proj or dim_qk_pad >= 128)
        )
        block_m, block_n, num_warps, num_stages = select_flash_tiles(dim_qk_pad, dim_v_pad, q.dtype, double_qk_tiles)
        if config.pos.has_qk_pos_cutoff and config.pos.has_rel_proj:
            num_stages = 1

        out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)
        lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        dummy_i32 = dummy_i32_buffer(q.device)
        q_span_buf = default(unwrap_optional_primal(config.pos.span_tensors[0]), dummy_i32)
        k_span_buf = default(unwrap_optional_primal(config.pos.span_tensors[1]), dummy_i32)
        q_bias_buf = default(unwrap_optional_primal(config.pos.bias_id_tensor), dummy_i32)

        _flash_fwd_kernel[(ceil_div(q_len, block_m), heads, batch)](
            q, k, v, out, lse,
            default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(sink_f32, dummy_f32),
            *pos_emb_buffers(config.pos.tensors, dummy_f32), default(config.score.curv_f32, dummy_f32), default(config.cog.mask_u8, dummy_u8),
            q_span_buf, k_span_buf, q_bias_buf,
            q_len, k_len, heads, kv_heads, *config.runtime_args(rng_seed), *config.pos_runtime_args(), *config.span_runtime_args(), float(config.score.curv_scalar),
            D_QK = dim_qk, D_V = dim_v, D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
            BLOCK_M = block_m, BLOCK_N = block_n,
            HAS_SINK = exists(sink_f32), SINK_PER_QUERY = sink_per_query,
            **config.kernel_flags(exists(mask_u8), exists(bias_f32)),
            **config.pos_kernel_flags(),
            **config.score_kernel_flags(),
            num_warps = num_warps, num_stages = num_stages
        )

        return q, k, v, out, lse, sink_f32, sink_per_query

def _sync_triton_flash_inputs(
    attn_bias: Tensor | None,
    pope_bias: Tensor | None,
    pope_inter_bias: Tensor | None,
    rel_w: Tensor | None,
    rel_bank: Tensor | None,
    curv_in: Tensor | None,
    bias_f32: Tensor | None,
    config: FlashConfig,
    batch: int, heads: int, q_len: int, k_len: int, dim_qk: int, device: torch.device
) -> tuple[Tensor | None, tuple[Tensor | None, ...], Tensor | None]:
    with raw_kernel_context():
        synced_bias = normalize_attn_bias(unwrap_primal(attn_bias), batch, heads, q_len, k_len, device)[0] if exists(attn_bias) else bias_f32
        pos = config.pos
        pos_list = list(pos.tensors)
        if pos.has_dual_pope:
            if pos.pope_intra_bias_mode > 0 and exists(pope_bias):
                b_f32, _ = normalize_pope_bias(pope_bias, heads, dim_qk, device, multi = (pos.pope_intra_bias_mode == 2))
                pos_list[1] = b_f32.contiguous()
            if pos.has_pope_inter_bias and exists(pope_inter_bias):
                b_f32, _ = normalize_pope_bias(pope_inter_bias, heads, dim_qk, device, multi = False)
                pos_list[3] = b_f32.contiguous()
        elif pos.has_pope_bias and exists(pope_bias):
            b_raw = unwrap_primal(pope_bias)
            pos_list[1] = (rearrange(b_raw, 'h 1 d -> h d') if b_raw.ndim == 3 else b_raw).float().contiguous()
        if pos.has_rel_proj:
            if exists(rel_w):
                pos_list[4] = rearrange(unwrap_primal(rel_w), 'b h n r -> b h r n').float().contiguous()
            if exists(rel_bank):
                pos_list[5] = unwrap_primal(rel_bank).float().contiguous()
        score = config.score
        synced_curv = unwrap_primal(curv_in).float().reshape(-1).contiguous() if (
            is_minkowski_score_mode(score.score_mode) and score.curv_is_tensor and exists(curv_in)
        ) else score.curv_f32
        return synced_bias, tuple(pos_list), synced_curv

def _run_triton_flash_bwd(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor, grad_out: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_f32: Tensor | None,
    curv_f32: Tensor | None, cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    meta: SavedFlashMeta,
    need_flags: tuple[bool, bool, bool, bool, bool, bool, bool, bool, bool, bool]
) -> tuple[Tensor | None, ...]:
    with raw_kernel_context():
        q, k, v, out, lse, grad_out = (unwrap_primal(t).contiguous() for t in (q, k, v, out, lse, grad_out))
        grad_out = grad_out.to(q.dtype)
        mask_u8, bias_f32, sink_f32, curv_f32, cog_u8 = (
            unwrap_optional_primal(t) for t in (mask_u8, bias_f32, sink_f32, curv_f32, cog_u8)
        )
        pos_tensors = tuple(unwrap_optional_primal(t) for t in pos_tensors)

        config = meta.config
        pos = config.pos
        score = config.score
        rel_w_f32, rel_bank_f32 = pos_tensors[4], pos_tensors[5]

        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
        double_qk_tiles = pos.has_pope or pos.has_dual_rotary or pos.has_dual_pope or pos.has_qk_pos_cutoff
        block_m, block_n, num_warps, num_stages = select_flash_tiles(dim_qk_pad, dim_v_pad, q.dtype, double_qk_tiles)
        block_m, block_n = min(block_m, 32), min(block_n, 32)
        if pos.has_dual_pope and (dim_qk_pad > 64 or q.dtype == torch.float32 or pos.has_qk_pos_cutoff):
            block_m, block_n = min(block_m, 16), min(block_n, 16)
        bwd_stages = 1 if (pos.has_dual_pope or max(dim_qk_pad * 2 if double_qk_tiles else dim_qk_pad, dim_v_pad) > 128) else num_stages

        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        dummy_i32 = dummy_i32_buffer(q.device)
        gm_q, gm_k, gm_v, gm_bias = config.grad_masks
        packed_gm = pack_grad_masks(gm_q, gm_k, gm_v, gm_bias, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
        gm_ibuf, gm_fbuf = packed_gm.ibuf, packed_gm.fbuf
        gm_q_mode, gm_k_mode, gm_v_mode, gm_bias_mode = packed_gm.modes
        mask_buf, bias_buf, curv_buf, cog_buf = default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(curv_f32, dummy_f32), default(cog_u8, dummy_u8)
        pos_ptrs = pos_emb_buffers(pos_tensors, dummy_f32)
        q_span_buf = default(unwrap_optional_primal(pos.span_tensors[0]), dummy_i32)
        k_span_buf = default(unwrap_optional_primal(pos.span_tensors[1]), dummy_i32)
        q_bias_buf = default(unwrap_optional_primal(pos.bias_id_tensor), dummy_i32)

        delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        _flash_bwd_delta_kernel[(ceil_div(q_len, 32), heads, batch)](
            out, grad_out, delta_vec, q_len, heads,
            D_V = dim_v, D_V_PAD = dim_v_pad, BLOCK_M = 32, num_warps = 4
        )

        need_q, need_k, need_v, need_bias_in, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in = need_flags
        need_bias = exists(bias_f32) and need_bias_in
        need_sink = exists(sink_f32) and need_sink_in
        need_pope_bias = (pos.pope_intra_bias_mode > 0 if pos.has_dual_pope else pos.has_pope_bias) and need_pope_in
        need_pope_inter_bias = pos.has_dual_pope and pos.has_pope_inter_bias and need_pope_inter_in
        need_rel_w = pos.has_rel_proj and need_rw_in
        need_rel_bank = pos.has_rel_proj and need_rb_in
        need_curv = is_minkowski_score_mode(score.score_mode) and score.curv_is_tensor and need_curv_in

        runtime = (*config.runtime_args(meta.rng_seed), *config.pos_runtime_args(), *config.span_runtime_args(), float(score.curv_scalar))
        shared_kw = dict(
            D_QK = dim_qk, D_V = dim_v, D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
            BLOCK_M = block_m, BLOCK_N = block_n,
            **config.kernel_flags(exists(mask_u8), exists(bias_f32)),
            **config.pos_kernel_flags(),
            **config.score_kernel_flags(),
            num_warps = num_warps, num_stages = bwd_stages
        )
        grad_q = grad_k = grad_v = grad_bias = grad_sink = grad_pope_bias = grad_pope_inter_bias = grad_rel_w = grad_rel_bank = grad_curv = None

        split_pope_bias = (need_pope_bias or need_pope_inter_bias) and (gm_q != gm_bias)
        main_pope = need_pope_bias and not split_pope_bias
        main_pope_inter = need_pope_inter_bias and not split_pope_bias
        num_q_blocks = ceil_div(q_len, block_m)

        def alloc_pope_partials():
            if pos.has_dual_pope:
                slots = pos.num_intra_biases + int(pos.has_pope_inter_bias)
                return torch.empty((batch * num_q_blocks, slots, heads, dim_qk), dtype = torch.float32, device = q.device)
            return torch.empty((batch * num_q_blocks, heads, dim_qk), dtype = torch.float32, device = q.device)

        def restore_pope_grads(partials: Tensor, do_intra: bool, do_inter: bool):
            nonlocal grad_pope_bias, grad_pope_inter_bias
            if do_intra:
                raw_pb = partials[:, :pos.num_intra_biases].sum(dim = 0) if pos.has_dual_pope else partials.sum(dim = 0)
                grad_pope_bias = restore_grad(raw_pb, pos.pope_bias_meta)
            if do_inter:
                grad_pope_inter_bias = restore_grad(partials[:, pos.num_intra_biases].sum(dim = 0), pos.pope_inter_bias_meta)

        if need_q or need_bias or main_pope or main_pope_inter or need_rel_w or need_rel_bank or need_curv:
            grad_q_buf = torch.empty_like(q) if need_q else dummy_f32
            grad_bias_f32 = torch.zeros_like(bias_f32) if need_bias else dummy_f32
            pope_partials = alloc_pope_partials() if (main_pope or main_pope_inter) else dummy_f32
            grad_rel_w_f32 = torch.zeros_like(rel_w_f32) if need_rel_w else dummy_f32
            grad_rel_bank_f32 = torch.zeros_like(rel_bank_f32) if need_rel_bank else dummy_f32
            curv_partials = torch.zeros((batch * num_q_blocks, heads), dtype = torch.float32, device = q.device) if need_curv else dummy_f32

            _flash_bwd_dq_kernel[(num_q_blocks, heads, batch)](
                q, k, v, grad_out, lse, delta_vec,
                grad_q_buf, grad_bias_f32, pope_partials, grad_rel_w_f32, grad_rel_bank_f32, curv_partials,
                mask_buf, bias_buf, *pos_ptrs, curv_buf, cog_buf, q_span_buf, k_span_buf, q_bias_buf,
                gm_ibuf, gm_fbuf,
                q_len, k_len, heads, kv_heads, *runtime,
                HAS_BIAS_GRAD = need_bias, BIAS_IS_BROADCAST = config.bias_is_broadcast, DO_DQ = need_q,
                DO_POPE_BIAS = main_pope, DO_POPE_INTER_BIAS = main_pope_inter,
                DO_REL_W = need_rel_w, DO_REL_BANK = need_rel_bank,
                DO_DCURV = need_curv,
                GM_Q_MODE = gm_q_mode, GM_BIAS_MODE = gm_bias_mode,
                **shared_kw
            )

            grad_q = grad_q_buf if need_q else None
            grad_bias = restore_grad(grad_bias_f32, config.bias_meta) if need_bias else None
            restore_pope_grads(pope_partials, main_pope, main_pope_inter)
            grad_rel_w = restore_grad(rearrange(grad_rel_w_f32, 'b h r n -> b h n r'), pos.rel_w_meta) if need_rel_w else None
            grad_rel_bank = restore_grad(grad_rel_bank_f32, pos.rel_bank_meta) if need_rel_bank else None
            grad_curv = restore_curv_grad(curv_partials, score.curv_per_head, score.curv_meta) if need_curv else None

        if split_pope_bias:
            pope_packed = pack_grad_masks(gm_bias, None, None, None, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
            pope_partials = alloc_pope_partials()
            _flash_bwd_dq_kernel[(num_q_blocks, heads, batch)](
                q, k, v, grad_out, lse, delta_vec,
                dummy_f32, dummy_f32, pope_partials, dummy_f32, dummy_f32, dummy_f32,
                mask_buf, bias_buf, *pos_ptrs, curv_buf, cog_buf, q_span_buf, k_span_buf, q_bias_buf,
                pope_packed.ibuf, pope_packed.fbuf,
                q_len, k_len, heads, kv_heads, *runtime,
                HAS_BIAS_GRAD = False, BIAS_IS_BROADCAST = config.bias_is_broadcast, DO_DQ = False,
                DO_POPE_BIAS = need_pope_bias, DO_POPE_INTER_BIAS = need_pope_inter_bias,
                DO_REL_W = False, DO_REL_BANK = False,
                DO_DCURV = False,
                GM_Q_MODE = pope_packed.modes[0], GM_BIAS_MODE = GM_NONE,
                **shared_kw
            )
            restore_pope_grads(pope_partials, need_pope_bias, need_pope_inter_bias)

        if need_k or need_v:
            dk_buf = torch.empty_like(k) if need_k else dummy_f32
            dv_buf = torch.empty_like(v) if need_v else dummy_f32

            _flash_bwd_dkv_kernel[(ceil_div(k_len, block_n), kv_heads, batch)](
                q, k, v, grad_out, lse, delta_vec, dk_buf, dv_buf, mask_buf, bias_buf, *pos_ptrs, curv_buf, cog_buf, q_span_buf, k_span_buf, q_bias_buf,
                gm_ibuf, gm_fbuf,
                q_len, k_len, heads, kv_heads, *runtime,
                DO_DK = need_k, DO_DV = need_v,
                GM_K_MODE = gm_k_mode, GM_V_MODE = gm_v_mode,
                **shared_kw
            )

            grad_k = dk_buf if need_k else None
            grad_v = dv_buf if need_v else None

        if need_sink:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, meta.sink_per_query, meta.sink_dtype, config.cog.cog_mode, config.cog.mask_bool)

        return grad_q, grad_k, grad_v, grad_bias, grad_sink, grad_pope_bias, grad_pope_inter_bias, grad_rel_w, grad_rel_bank, grad_curv

class TritonFlashAttentionJVP(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, attn_bias, sink_logits, rel_w, rel_bank,
        t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
        out, lse, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors, meta: SavedFlashMeta
    ):
        from x_transformers.attend.triton_flash_ad import launch_triton_flash_jvp

        t_out, mu_vec = launch_triton_flash_jvp(
            q, k, v, out, lse, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors,
            t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
            meta.config, meta.rng_seed, meta.sink_per_query
        )
        return t_out, mu_vec.detach()

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors, meta
        ) = inputs
        t_out, mu_vec = output
        ctx.mark_non_differentiable(mu_vec)
        ctx.save_for_backward(
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, t_out, mu_vec, *pos_tensors
        )
        ctx.meta = meta

    @staticmethod
    def backward(ctx, grad_t_out, _):
        from x_transformers.attend.triton_flash_ad import launch_triton_flash_hvp

        (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, t_out, mu_vec, *pos_tensors
        ) = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        need_p = ctx.needs_input_grad[:7]
        need_t = ctx.needs_input_grad[7:14]

        h_grads = launch_triton_flash_hvp(
            q, k, v, out, lse, grad_t_out, mask_u8, bias_f32, sink_f32, cog_u8, tuple(pos_tensors),
            t_q, t_k, t_v, t_bias, t_sink, t_rw, t_rb,
            t_out, mu_vec, meta.config, meta.rng_seed, meta.sink_per_query, meta.sink_dtype,
            need_p
        )
        v_flags = (
            need_t[0] and exists(t_q),
            need_t[1] and exists(t_k),
            need_t[2] and exists(t_v),
            need_t[3] and exists(t_bias),
            need_t[4] and exists(t_sink),
            False,
            False,
            need_t[5] and exists(t_rw),
            need_t[6] and exists(t_rb),
            False
        )
        if any(v_flags):
            vq, vk, vv, vbias, vsink, _, _, vrw, vrb, _ = _run_triton_flash_bwd(
                q, k, v, out, lse, grad_t_out, mask_u8, bias_f32, sink_f32, None, cog_u8, tuple(pos_tensors),
                meta, v_flags
            )
        else:
            vq = vk = vv = vbias = vsink = vrw = vrb = None
        return (*h_grads, vq, vk, vv, vbias, vsink, vrw, vrb, None, None, None, None, None, None, None, None)

class TritonFlashAttentionBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
        out, lse, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors, meta: SavedFlashMeta, need_flags
    ):
        need_q, need_k, need_v, need_bias, need_sink, need_rw, need_rb = need_flags
        gq, gk, gv, gbias, gsink, _, _, grw, grb, _ = _run_triton_flash_bwd(
            q, k, v, out, lse, grad_out, mask_u8, bias_f32, sink_f32, None, cog_u8, pos_tensors,
            meta, (need_q, need_k, need_v, need_bias, need_sink, False, False, need_rw, need_rb, False)
        )
        return gq, gk, gv, gbias, gsink, grw, grb

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, pos_tensors, meta, need_flags
        ) = inputs
        saved = (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, *pos_tensors
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = meta
        ctx.need_flags = need_flags

    @staticmethod
    def backward(ctx, ddq, ddk, ddv, ddbias, ddsink, ddrw, ddrb):
        from x_transformers.attend.triton_flash_ad import launch_triton_flash_hvp, launch_triton_flash_jvp

        (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, *pos_tensors
        ) = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        need_p = ctx.needs_input_grad[:7]
        need_g = ctx.needs_input_grad[7]

        t_out, mu_vec = launch_triton_flash_jvp(
            q, k, v, out, lse, mask_u8, bias_f32, sink_f32, cog_u8, tuple(pos_tensors),
            ddq, ddk, ddv, ddbias, ddsink, ddrw, ddrb,
            meta.config, meta.rng_seed, meta.sink_per_query
        )
        h_grads = launch_triton_flash_hvp(
            q, k, v, out, lse, grad_out, mask_u8, bias_f32, sink_f32, cog_u8, tuple(pos_tensors),
            ddq, ddk, ddv, ddbias, ddsink, ddrw, ddrb,
            t_out, mu_vec, meta.config, meta.rng_seed, meta.sink_per_query, meta.sink_dtype,
            need_p
        )
        grad_g = t_out.to(grad_out.dtype) if need_g else None
        return (*h_grads, grad_g, None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, tq, tk, tv, tbias, tsink, trw, trb, tg, *_):
        from x_transformers.attend.triton_flash_ad import launch_triton_flash_hvp, launch_triton_flash_jvp

        (
            q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
            out, lse, mask_u8, bias_f32, sink_f32, cog_u8, *pos_tensors
        ) = ctx.saved_for_forward
        meta: SavedFlashMeta = ctx.meta
        need_flags = ctx.need_flags

        h_grads = [None] * 7
        if any(exists(t) for t in (tq, tk, tv, tbias, tsink, trw, trb)):
            t_out, mu_vec = launch_triton_flash_jvp(
                q, k, v, out, lse, mask_u8, bias_f32, sink_f32, cog_u8, tuple(pos_tensors),
                tq, tk, tv, tbias, tsink, trw, trb,
                meta.config, meta.rng_seed, meta.sink_per_query
            )
            h_grads = list(launch_triton_flash_hvp(
                q, k, v, out, lse, grad_out, mask_u8, bias_f32, sink_f32, cog_u8, tuple(pos_tensors),
                tq, tk, tv, tbias, tsink, trw, trb,
                t_out, mu_vec, meta.config, meta.rng_seed, meta.sink_per_query, meta.sink_dtype,
                need_flags
            ))

        if exists(tg):
            need_q, need_k, need_v, need_bias, need_sink, need_rw, need_rb = need_flags
            vq, vk, vv, vbias, vsink, _, _, vrw, vrb, _ = _run_triton_flash_bwd(
                q, k, v, out, lse, tg, mask_u8, bias_f32, sink_f32, None, cog_u8, tuple(pos_tensors),
                meta, (need_q, need_k, need_v, need_bias, need_sink, False, False, need_rw, need_rb, False)
            )
            h_grads = [add_optional(h, v) for h, v in zip(h_grads, (vq, vk, vv, vbias, vsink, vrw, vrb))]

        return tuple(h_grads)

class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in,
        mask_u8, bias_f32, config: FlashConfig, rng_seed: int
    ):
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        k_len = k.shape[-2]
        synced_bias, pos_t, synced_curv = _sync_triton_flash_inputs(
            attn_bias, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, bias_f32, config,
            batch, heads, q_len, k_len, dim_qk, q.device
        )
        cfg_run = replace(
            config,
            pos = replace(config.pos, tensors = pos_t),
            score = replace(config.score, curv_f32 = synced_curv)
        )
        _, _, _, out, lse, sink_f32, _ = launch_flash_forward(
            q, k, v, mask_u8, synced_bias, sink_logits, cfg_run, rng_seed
        )
        return out, lse.detach(), detach_optional(synced_bias), detach_optional(sink_f32)

    @staticmethod
    def setup_context(ctx, inputs, output):
        q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, mask_u8, bias_f32, config, rng_seed = inputs
        out, lse, synced_bias, sink_f32 = output
        ctx.mark_non_differentiable(*filter(exists, (lse, synced_bias, sink_f32)))

        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        saved = (
            q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, synced_bias, sink_f32, config.score.curv_f32, config.cog.mask_u8, *config.pos.tensors
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = SavedFlashMeta(
            config = config,
            rng_seed = rng_seed,
            sink_per_query = sink_per_query,
            sink_dtype = sink_logits.dtype if exists(sink_logits) else None
        )

    @staticmethod
    def jvp(ctx, tq, tk, tv, tbias, tsink, tpope, tpope_inter, trw, trb, tcurv, *_):
        from x_transformers.attend.triton_flash_ad import (
            can_use_triton_flash_ad_kernel,
            launch_triton_flash_jvp,
            triton_flash_tiled_forward,
        )

        (
            q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, bias_f32, sink_f32, curv_f32, cog_u8, *pos_tensors
        ) = ctx.saved_for_forward
        meta: SavedFlashMeta = ctx.meta
        config = meta.config
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        k_len = k.shape[-2]

        if can_use_triton_flash_ad_kernel(config):
            synced_bias, pos_t, _ = _sync_triton_flash_inputs(
                attn_bias, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, bias_f32, config,
                batch, heads, q_len, k_len, dim_qk, q.device
            )
            if not needs_higher_order(q, k, v, attn_bias, sink_logits, rel_w, rel_bank, tq, tk, tv, tbias, tsink, trw, trb):
                t_out, _ = launch_triton_flash_jvp(
                    q, k, v, out, lse, mask_u8, synced_bias, sink_f32, cog_u8, pos_t,
                    tq, tk, tv, tbias, tsink, trw, trb,
                    config, meta.rng_seed, meta.sink_per_query
                )
                return t_out, None, None, None

            t_out = TritonFlashAttentionJVP.apply(
                q, k, v, attn_bias, sink_logits, rel_w, rel_bank,
                tq, tk, tv, tbias, tsink, trw, trb,
                out, lse, mask_u8, synced_bias, sink_f32, cog_u8, pos_t, meta
            )[0]
            return t_out, None, None, None

        def tiled_fn(q_i, k_i, v_i, ab_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i):
            return triton_flash_tiled_forward(
                q_i, k_i, v_i, ab_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i,
                mask_u8, tuple(pos_tensors), config, meta.rng_seed
            )

        t_out = eval_jvp_via_vjp(
            tiled_fn,
            (q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in),
            (tq, tk, tv, tbias, tsink, tpope, tpope_inter, trw, trb, tcurv),
            out
        )
        return t_out, None, None, None

    @staticmethod
    def backward(ctx, grad_out, *_):
        from x_transformers.attend.triton_flash_ad import (
            can_use_triton_flash_ad_kernel,
            triton_flash_tiled_forward,
        )

        (
            q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, bias_f32, sink_f32, curv_f32, cog_u8, *pos_tensors
        ) = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        config = meta.config
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        k_len = k.shape[-2]

        need_q, need_k, need_v, need_bias_in, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in = ctx.needs_input_grad[:10]

        if not needs_higher_order(q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, grad_out):
            synced_bias, pos_t, synced_curv = _sync_triton_flash_inputs(
                attn_bias, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, bias_f32, config,
                batch, heads, q_len, k_len, dim_qk, q.device
            )
            grads = _run_triton_flash_bwd(
                q, k, v, out, lse, grad_out, mask_u8, synced_bias, sink_f32, synced_curv, cog_u8, pos_t,
                meta, (need_q, need_k, need_v, need_bias_in, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in)
            )
            return (*grads, None, None, None, None)

        if can_use_triton_flash_ad_kernel(config):
            synced_bias, pos_t, _ = _sync_triton_flash_inputs(
                attn_bias, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in, bias_f32, config,
                batch, heads, q_len, k_len, dim_qk, q.device
            )
            need_flags = (need_q, need_k, need_v, need_bias_in, need_sink_in, need_rw_in, need_rb_in)
            gq, gk, gv, gbias, gsink, grw, grb = TritonFlashAttentionBwd.apply(
                q, k, v, attn_bias, sink_logits, rel_w, rel_bank, grad_out,
                out, lse, mask_u8, synced_bias, sink_f32, cog_u8, pos_t, meta, need_flags
            )
            return gq, gk, gv, gbias, gsink, None, None, grw, grb, None, None, None, None, None

        def tiled_fn(q_i, k_i, v_i, ab_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i):
            return triton_flash_tiled_forward(
                q_i, k_i, v_i, ab_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i,
                mask_u8, tuple(pos_tensors), config, meta.rng_seed
            )

        grads = eval_vjp(
            tiled_fn,
            (q, k, v, attn_bias, sink_logits, pope_bias, pope_inter_bias, rel_w, rel_bank, curv_in),
            grad_out.to(q.dtype),
            (need_q, need_k, need_v, need_bias_in, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in)
        )
        return (*grads, None, None, None, None)

# talking heads autograd & launchers

def launch_talking_heads_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_logits: Tensor | None,
    pre_talking_heads: Tensor | None, post_talking_heads: Tensor | None, pre_scale_post_talking_heads: Tensor | None,
    config: FlashConfig, rng_seed: int
):
    with raw_kernel_context():
        q, k, v = (unwrap_primal(t).contiguous() for t in (q, k, v))
        mask_u8, bias_f32, sink_logits = (unwrap_optional_primal(t) for t in (mask_u8, bias_f32, sink_logits))
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads = (
            unwrap_optional_primal(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)
        )
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
        assert 1 <= heads <= 64, f'triton_flash_attention with talking heads supports heads <= 64, got {heads}'

        h_pad, bo, bi, r_chunk = select_talking_tiles(heads)
        sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)
        pre_w, post_w, ps_w = (
            normalize_talking_heads(w, heads, q.device, pad_to = h_pad)
            for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)
        )

        num_q_blocks = ceil_div(q_len, bo)
        lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        out_f32 = torch.zeros((batch, heads, q_len, dim_v), dtype = torch.float32, device = q.device)
        s_buf = torch.empty((batch * num_q_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)
        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        curv_buf = default(config.score.curv_f32, dummy_f32)
        cog_buf = default(config.cog.mask_u8, dummy_u8)
        curv_scalar = float(config.score.curv_scalar)

        need_stat_buf = (bo // r_chunk) > 1
        run_max_buf = torch.empty((batch * num_q_blocks, h_pad, bo), dtype = torch.float32, device = q.device) if need_stat_buf else dummy_f32
        run_sum_buf = torch.empty((batch * num_q_blocks, h_pad, bo), dtype = torch.float32, device = q.device) if need_stat_buf else dummy_f32
        grid = (num_q_blocks, batch)

        _talking_fwd_lse_kernel[grid](
            q, k, lse, s_buf,
            default(pre_w, dummy_f32), default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(sink_f32, dummy_f32), curv_buf, cog_buf,
            run_max_buf, run_sum_buf,
            q_len, k_len, kv_heads, *config.runtime_args(rng_seed, include_dropout = False), curv_scalar,
            H_Q = heads, H_PAD = h_pad, D_QK = dim_qk, D_QK_PAD = next_pow2_ge16(dim_qk),
            BO = bo, BI = bi, R_CHUNK = r_chunk,
            HAS_SINK = exists(sink_f32), SINK_PER_QUERY = sink_per_query, HAS_PRE = exists(pre_w),
            **config.kernel_flags(exists(mask_u8), exists(bias_f32), include_dropout = False),
            **config.score_kernel_flags(),
            num_warps = 4, num_stages = 1
        )

        _talking_fwd_out_kernel[grid](
            q, k, v, lse, out_f32, s_buf,
            default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32),
            default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), curv_buf, cog_buf,
            q_len, k_len, kv_heads, *config.runtime_args(rng_seed), curv_scalar,
            **talking_kernel_kwargs(heads, h_pad, dim_qk, dim_v, bo, bi, r_chunk, exists(pre_w), exists(post_w), exists(ps_w), config, exists(mask_u8), exists(bias_f32))
        )

        return q, k, v, cast_tensor(out_f32, dtype = q.dtype), lse, sink_f32, sink_per_query, pre_w, post_w, ps_w

class TritonTalkingHeadsFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v,
        attn_bias, sink_logits,
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
        mask_u8, bias_f32, config: FlashConfig, rng_seed: int
    ):
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        k_len = k.shape[-2]
        synced_bias, _, synced_curv = _sync_triton_flash_inputs(
            attn_bias, None, None, None, None, curv_in, bias_f32, config,
            batch, heads, q_len, k_len, dim_qk, q.device
        )
        cfg_run = replace(config, score = replace(config.score, curv_f32 = synced_curv))
        _, _, _, out, lse, sink_f32, _, pre_w, post_w, ps_w = launch_talking_heads_forward(
            q, k, v, mask_u8, synced_bias, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            cfg_run, rng_seed
        )
        return (
            out, lse.detach(), detach_optional(synced_bias), detach_optional(sink_f32),
            detach_optional(pre_w), detach_optional(post_w), detach_optional(ps_w)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, attn_bias, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
            mask_u8, bias_f32, config, rng_seed
        ) = inputs
        out, lse, synced_bias, sink_f32, pre_w, post_w, ps_w = output
        ctx.mark_non_differentiable(*filter(exists, (lse, synced_bias, sink_f32, pre_w, post_w, ps_w)))

        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        saved = (
            q, k, v, attn_bias, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
            out, lse, mask_u8, synced_bias, sink_f32, pre_w, post_w, ps_w, config.score.curv_f32, config.cog.mask_u8
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = SavedFlashMeta(
            config = config,
            rng_seed = rng_seed,
            sink_per_query = sink_per_query,
            sink_dtype = sink_logits.dtype if exists(sink_logits) else None,
            pre_meta = tensor_meta(pre_talking_heads),
            post_meta = tensor_meta(post_talking_heads),
            ps_meta = tensor_meta(pre_scale_post_talking_heads)
        )

    @staticmethod
    def jvp(ctx, tq, tk, tv, tbias, tsink, tpre, tpost, tps, tcurv, *_):
        from x_transformers.attend.triton_flash_ad import triton_talking_heads_tiled_forward

        (
            q, k, v, attn_bias, sink_logits, pre_in, post_in, ps_in, curv_in,
            out, _, mask_u8, _, _, _, _, _, _, _
        ) = ctx.saved_for_forward
        meta: SavedFlashMeta = ctx.meta

        def tiled_fn(q_i, k_i, v_i, ab_i, s_i, pre_i, post_i, ps_i, c_i):
            return triton_talking_heads_tiled_forward(
                q_i, k_i, v_i, ab_i, s_i, pre_i, post_i, ps_i, c_i,
                mask_u8, meta.config, meta.rng_seed
            )

        t_out = eval_jvp_via_vjp(
            tiled_fn,
            (q, k, v, attn_bias, sink_logits, pre_in, post_in, ps_in, curv_in),
            (tq, tk, tv, tbias, tsink, tpre, tpost, tps, tcurv),
            out
        )
        return (t_out,) + (None,) * 6

    @staticmethod
    def backward(ctx, grad_out, *_):
        from x_transformers.attend.triton_flash_ad import triton_talking_heads_tiled_forward

        (
            q, k, v, attn_bias, sink_logits, pre_in, post_in, ps_in, curv_in,
            out, lse, mask_u8, bias_f32, sink_f32, pre_w, post_w, ps_w, curv_f32, cog_u8
        ) = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        config = meta.config
        score = config.score

        need_q, need_k, need_v, need_bias_in, need_sink_in, need_pre_in, need_post_in, need_ps_in, need_curv_in = ctx.needs_input_grad[:9]

        if needs_higher_order(q, k, v, attn_bias, sink_logits, pre_in, post_in, ps_in, curv_in, grad_out):
            def tiled_fn(q_i, k_i, v_i, ab_i, s_i, pre_i, post_i, ps_i, c_i):
                return triton_talking_heads_tiled_forward(
                    q_i, k_i, v_i, ab_i, s_i, pre_i, post_i, ps_i, c_i,
                    mask_u8, config, meta.rng_seed
                )

            grads = eval_vjp(
                tiled_fn,
                (q, k, v, attn_bias, sink_logits, pre_in, post_in, ps_in, curv_in),
                grad_out.to(q.dtype),
                (need_q, need_k, need_v, need_bias_in, need_sink_in, need_pre_in, need_post_in, need_ps_in, need_curv_in)
            )
            return (*grads, None, None, None, None)

        with raw_kernel_context():
            q, k, v, out = (unwrap_primal(t).contiguous() for t in (q, k, v, out))
            grad_out = unwrap_primal(grad_out).contiguous().to(q.dtype)
            batch, heads, q_len, dim_qk = shape(q, 'b h n d')
            _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

            synced_bias, _, synced_curv = _sync_triton_flash_inputs(
                attn_bias, None, None, None, None, curv_in, bias_f32, config,
                batch, heads, q_len, k_len, dim_qk, q.device
            )
            h_pad, bo, bi, r_chunk = select_talking_tiles(heads)
            num_q_blocks, num_k_blocks = ceil_div(q_len, bo), ceil_div(k_len, bo)

            dummy_u8, dummy_f32 = dummy_buffers(q.device)
            dummy_i32 = dummy_i32_buffer(q.device)
            packed_gm = pack_grad_masks(*config.grad_masks, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
            gm_ibuf, gm_fbuf = packed_gm.ibuf, packed_gm.fbuf
            gm_q_mode, gm_k_mode, gm_v_mode, gm_bias_mode = packed_gm.modes
            mask_buf, bias_buf, curv_buf, cog_buf = default(mask_u8, dummy_u8), default(synced_bias, dummy_f32), default(synced_curv, dummy_f32), default(cog_u8, dummy_u8)
            weights = (default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32))
            has_pre, has_post, has_ps = exists(pre_w), exists(post_w), exists(ps_w)

            runtime = (*config.runtime_args(meta.rng_seed), float(score.curv_scalar))
            shared_kw = talking_kernel_kwargs(
                heads, h_pad, dim_qk, dim_v, bo, bi, r_chunk,
                has_pre, has_post, has_ps, config, exists(mask_u8), exists(synced_bias)
            )

            need_bias = exists(synced_bias) and need_bias_in
            need_sink = exists(sink_f32) and need_sink_in
            need_pre, need_post, need_ps = has_pre and need_pre_in, has_post and need_post_in, has_ps and need_ps_in
            need_curv = is_minkowski_score_mode(score.score_mode) and score.curv_is_tensor and need_curv_in

            grad_q = grad_k = grad_v = grad_bias = grad_sink = grad_pre = grad_post = grad_ps = grad_curv = None

            max_blocks = max(num_q_blocks, num_k_blocks)
            s_buf = torch.empty((batch * max_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)
            dp_buf = torch.empty((batch * max_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)

            if has_post or has_ps:
                delta_vec = torch.zeros((batch, heads, q_len), dtype = torch.float32, device = q.device)
                post_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if need_post else dummy_f32
                ps_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if need_ps else dummy_f32

                _talking_bwd_delta_dw_kernel[(num_q_blocks, batch)](
                    q, k, v, grad_out, lse, delta_vec, s_buf, dp_buf, *weights, post_partials, ps_partials, mask_buf, bias_buf, curv_buf, cog_buf,
                    q_len, k_len, kv_heads, *runtime,
                    DO_DW_POST = need_post, DO_DW_PS = need_ps, **shared_kw
                )

                grad_post = reduce_talking_heads_grad(post_partials, heads, meta.post_meta) if need_post else None
                grad_ps = reduce_talking_heads_grad(ps_partials, heads, meta.ps_meta) if need_ps else None
            else:
                delta_vec = (out.float() * grad_out.float()).sum(dim = -1).contiguous()

            if need_q or need_pre or need_bias or need_curv:
                dq_f32 = torch.zeros((batch, heads, q_len, dim_qk), dtype = torch.float32, device = q.device) if need_q else dummy_f32
                pre_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if need_pre else dummy_f32
                grad_bias_f32 = torch.zeros_like(synced_bias) if need_bias else dummy_f32
                curv_partials = torch.zeros((batch * num_q_blocks, heads), dtype = torch.float32, device = q.device) if need_curv else dummy_f32

                _talking_bwd_dq_kernel[(num_q_blocks, batch)](
                    q, k, v, grad_out, lse, delta_vec, dq_f32, grad_bias_f32, s_buf, dp_buf, *weights, pre_partials, curv_partials,
                    mask_buf, bias_buf, curv_buf, cog_buf, gm_ibuf, gm_fbuf,
                    q_len, k_len, kv_heads, *runtime,
                    HAS_BIAS_GRAD = need_bias, BIAS_IS_BROADCAST = config.bias_is_broadcast,
                    DO_DQ = need_q, DO_DW_PRE = need_pre, DO_DCURV = need_curv,
                    GM_Q_MODE = gm_q_mode, GM_BIAS_MODE = gm_bias_mode, **shared_kw
                )

                grad_q = cast_tensor(dq_f32, dtype = q.dtype) if need_q else None
                grad_pre = reduce_talking_heads_grad(pre_partials, heads, meta.pre_meta) if need_pre else None
                grad_bias = restore_grad(grad_bias_f32, config.bias_meta) if need_bias else None
                grad_curv = restore_curv_grad(curv_partials, score.curv_per_head, score.curv_meta) if need_curv else None

            if need_k or need_v:
                dk_f32 = torch.zeros((batch, kv_heads, k_len, dim_qk), dtype = torch.float32, device = q.device) if need_k else dummy_f32
                dv_f32 = torch.zeros((batch, kv_heads, k_len, dim_v), dtype = torch.float32, device = q.device) if need_v else dummy_f32

                _talking_bwd_dkv_kernel[(num_k_blocks, batch)](
                    q, k, v, grad_out, lse, delta_vec, dk_f32, dv_f32, s_buf, dp_buf, *weights, mask_buf, bias_buf, curv_buf, cog_buf, gm_ibuf, gm_fbuf,
                    q_len, k_len, kv_heads, *runtime,
                    DO_DK = need_k, DO_DV = need_v,
                    GM_K_MODE = gm_k_mode, GM_V_MODE = gm_v_mode, **shared_kw
                )

                grad_k = cast_tensor(dk_f32, dtype = k.dtype) if need_k else None
                grad_v = cast_tensor(dv_f32, dtype = v.dtype) if need_v else None

            if need_sink:
                grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, meta.sink_per_query, meta.sink_dtype, config.cog.cog_mode, config.cog.mask_bool)

            return grad_q, grad_k, grad_v, grad_bias, grad_sink, grad_pre, grad_post, grad_ps, grad_curv, None, None, None, None

def build_flash_config(
    key_mask: Tensor | None,
    attn_mask: Tensor | None,
    attn_bias: Tensor | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device,
    *,
    causal: bool,
    scale: float,
    dropout_p: float,
    softclamp_value: float,
    window_size: int,
    gqa_mod_layout: bool,
    pos: PreparedPosEmb = PreparedPosEmb(),
    score: PreparedScoreMode = PreparedScoreMode(),
    cog: PreparedCogSigned = PreparedCogSigned(),
    grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None] = (None, None, None, None)
) -> tuple[FlashConfig, Tensor | None, Tensor | None, Tensor | None]:
    mask_u8, is_full_mask, mask_strides, row_alive = normalize_flash_mask(
        key_mask, attn_mask, batch, heads, q_len, k_len, device, causal = causal, window_size = window_size
    )
    with raw_kernel_context():
        bias_f32, bias_strides, bias_is_broadcast, bias_meta = normalize_attn_bias(
            unwrap_optional_primal(attn_bias), batch, heads, q_len, k_len, device
        )
    config = FlashConfig(
        is_full_mask = is_full_mask,
        mask_strides = mask_strides,
        bias_strides = bias_strides,
        bias_is_broadcast = bias_is_broadcast,
        bias_meta = bias_meta,
        causal = causal,
        scale = scale,
        dropout_p = dropout_p,
        softclamp_value = softclamp_value,
        window_size = window_size,
        gqa_mod_layout = gqa_mod_layout,
        pos = pos,
        score = score,
        cog = cog,
        grad_masks = grad_masks
    )
    return config, mask_u8, bias_f32, row_alive

def triton_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    scale: float | None = None,
    dropout_p: float = 0.,
    key_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    window_size: int | None = None,
    gqa_mod_layout: bool = False,
    pre_talking_heads: Tensor | None = None,
    post_talking_heads: Tensor | None = None,
    pre_scale_post_talking_heads: Tensor | None = None,
    l2_distance: bool = False,
    l2_distance_antipodal: bool = False,
    minkowski_curvature: float | Tensor | None = None,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False,
    cog_signed: CogSignedSpec = False,
    rotary_pos_emb: Tensor | tuple[Tensor, Tensor | float | None] | None = None,
    context_rotary_pos_emb: Tensor | tuple[Tensor, Tensor | float | None] | None = None,
    polar_pos_emb: Tensor | tuple[Tensor, Tensor | None] | None = None,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0,
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None
) -> Tensor:
    assert_triton_flash_available()
    assert is_valid_triton_device(q.device) and k.device == q.device == v.device, (
        f'triton_flash_attention expects matching CUDA/XPU (or CPU with TRITON_INTERPRET=1) tensors, got {(q.device, k.device, v.device)}'
    )
    assert is_supported_triton_dtype(q.dtype, q.device) and k.dtype == q.dtype == v.dtype, f'unsupported or mismatched dtypes {(q.dtype, k.dtype, v.dtype)}'
    assert 0. <= dropout_p < 1., f'dropout_p must be in [0, 1), got {dropout_p}'
    assert int(exists(rotary_pos_emb)) + int(exists(polar_pos_emb)) + int(exists(dual_rotary_pos_emb)) + int(exists(dual_polar_pos_emb)) <= 1, (
        'cannot fuse more than one of rotary_pos_emb, polar_pos_emb, dual_rotary_pos_emb, and dual_polar_pos_emb'
    )

    k, v, batch, heads, _, q_len, k_len, dim_qk, dim_v = validate_flash_qkv(q, k, v, max_dim = 256)

    score = prepare_score_mode(
        l2_distance, minkowski_curvature, heads, q.device,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal
    )
    has_talking = any(exists(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads))
    assert_valid_pos_cutoff(
        rel_pos_emb_max_past,
        causal = causal,
        talking_heads = has_talking,
        score_mode = score.score_mode,
        rotary_pos_emb = rotary_pos_emb,
        context_rotary_pos_emb = context_rotary_pos_emb,
        polar_pos_emb = polar_pos_emb,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb
    )
    cog = prepare_cog_signed(cog_signed, heads, q.device)
    curv_in = minkowski_curvature if torch.is_tensor(minkowski_curvature) else None

    if exists(dual_polar_pos_emb):
        pope_bias_in, pope_inter_bias_in = unpack_dual_polar_biases(dual_polar_pos_emb)
    else:
        _, pope_bias_in = unpack_polar_pair(polar_pos_emb)
        pope_inter_bias_in = None
    rel_w_in, rel_bank_in = rel_proj_pos_bias if exists(rel_proj_pos_bias) else (None, None)

    grad_masks = resolve_grad_masks(grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias)
    if has_any_grad_mask(*grad_masks):
        assert all_valid_grad_masks(grad_masks, batch, heads, q_len, k_len, q.device), (
            f'invalid grad_mask for shape {(batch, heads, q_len, k_len)} on {q.device}'
        )

    if batch == 0 or q_len == 0 or k_len == 0:
        return zero_output_with_grad(
            (batch, heads, q_len, dim_v), q.dtype, q.device,
            q, k, v, attn_bias, sink_logits, pope_bias_in, pope_inter_bias_in, rel_w_in, rel_bank_in, curv_in,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads
        )

    attn_scale = float(default(scale, default_score_scale(
        dim_qk,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal
    )))
    softclamp = float(default(softclamp_value, 0.))
    window = int(default(window_size, 0))
    assert window >= 0, f'window_size must be non-negative, got {window}'

    config_kwargs = dict(
        causal = causal,
        scale = attn_scale,
        dropout_p = float(dropout_p),
        softclamp_value = softclamp,
        window_size = window,
        gqa_mod_layout = gqa_mod_layout,
        score = score,
        cog = cog,
        grad_masks = grad_masks
    )

    if has_talking:
        assert not exists(dual_rotary_pos_emb) and not exists(dual_polar_pos_emb), 'dual positional embeddings are not supported with talking heads'
        q, k, attn_bias = apply_pos_emb_fallback(
            q, k, attn_bias, rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias, pos_emb_prefix_kv
        )
        assert q.shape[-1] <= 256, f'talking heads with polar_pos_emb requires dim_qk <= 128, got {dim_qk}'

        config, mask_u8, bias_f32, row_alive = build_flash_config(
            key_mask, attn_mask, attn_bias, batch, heads, q_len, k_len, q.device, **config_kwargs
        )

        if not needs_autograd(q, k, v, attn_bias, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in):
            out = launch_talking_heads_forward(
                q, k, v, mask_u8, bias_f32, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
                config, sample_rng_seed(config.dropout_p)
            )[3]
        else:
            out = TritonTalkingHeadsFlashAttention.apply(
                q, k, v, attn_bias, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
                mask_u8, bias_f32, config, sample_rng_seed(config.dropout_p)
            )[0]

        if exists(row_alive) and (exists(post_talking_heads) or exists(pre_scale_post_talking_heads)):
            out = out * row_alive

        return out

    pos = prepare_pos_emb(
        rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias,
        batch, heads, q_len, k_len, dim_qk, next_pow2_ge16(dim_qk), pos_emb_prefix_kv, q.device,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb,
        rel_pos_emb_max_past = rel_pos_emb_max_past,
        transpose_rel_w = True
    )
    config, mask_u8, bias_f32, _ = build_flash_config(
        key_mask, attn_mask, attn_bias, batch, heads, q_len, k_len, q.device,
        pos = pos, **config_kwargs
    )

    if not needs_autograd(q, k, v, attn_bias, sink_logits, pope_bias_in, pope_inter_bias_in, rel_w_in, rel_bank_in, curv_in):
        return launch_flash_forward(
            q, k, v, mask_u8, bias_f32, sink_logits, config, sample_rng_seed(config.dropout_p)
        )[3]

    return TritonFlashAttention.apply(
        q, k, v, attn_bias, sink_logits, pope_bias_in, pope_inter_bias_in, rel_w_in, rel_bank_in, curv_in,
        mask_u8, bias_f32, config, sample_rng_seed(config.dropout_p)
    )[0]

# lucid autograd & launchers

def launch_lucid_precond_forward(
    k: Tensor, v: Tensor, beta: Tensor | None, key_mask: Tensor | None,
    scale: float, chunk_size: int | None, eps: float
):
    with raw_kernel_context():
        k, v = unwrap_primal(k).contiguous(), unwrap_primal(v).contiguous()
        beta = unwrap_optional_primal(beta)
        key_mask = unwrap_optional_primal(key_mask)
        batch, kv_heads, seq_len, dim_k = shape(k, 'b hkv n d')
        dim_v = size(v, 'b hkv n [dv]', b = batch, hkv = kv_heads, n = seq_len)
        has_beta = exists(beta)

        if has_beta:
            assert beta.device == k.device
            shape(beta, 'b hkv n', b = batch, hkv = kv_heads, n = seq_len)

        dummy_u8, dummy_f32 = dummy_buffers(k.device)
        beta_buf = beta.float().contiguous() if has_beta else dummy_f32
        key_mask_u8 = normalize_flash_mask(key_mask, None, batch, 1, 1, seq_len, k.device)[0]

        chunk_len = seq_len if (not exists(chunk_size) or chunk_size >= seq_len) else int(chunk_size)
        assert chunk_len > 0

        dk_pad, dv_pad = next_pow2_ge16(dim_k), next_pow2_ge16(dim_v)
        k_norm = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = torch.float32, device = k.device)
        inv_rms = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = k.device)
        precond_f32 = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = k.device)

        _lucid_rmsnorm_k_kernel[(ceil_div(seq_len, 32), kv_heads, batch)](
            k, k_norm, inv_rms, seq_len, kv_heads, float(eps),
            D_K = dim_k, DK_PAD = dk_pad, BLOCK_N = 32, num_warps = 4
        )

        _lucid_tril_solve_kernel[(ceil_div(seq_len, chunk_len), kv_heads, batch)](
            k_norm, v, beta_buf, default(key_mask_u8, dummy_u8), precond_f32,
            seq_len, kv_heads, chunk_len,
            float(scale) * LOG2E, (float(dim_k) * float(scale)) * LOG2E,
            D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad, BT = 16,
            UPPER = False, HAS_BETA = has_beta, HAS_KEY_MASK = exists(key_mask_u8),
            num_warps = 4, num_stages = 1
        )

        return k_norm, inv_rms, precond_f32, v, beta_buf, key_mask_u8, chunk_len

def _run_triton_lucid_bwd(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    grad_precond: Tensor, has_beta: bool, scale: float, chunk_len: int,
    v_dtype: torch.dtype, beta_dtype: torch.dtype,
    need_k: bool, need_v: bool, need_beta: bool
):
    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, beta_buf, grad_precond = (
            unwrap_primal(t).contiguous() for t in (k_norm, inv_rms, precond_f32, beta_buf, grad_precond)
        )
        v_saved, key_mask_u8 = unwrap_optional_primal(v_saved), unwrap_optional_primal(key_mask_u8)
        grad_precond = grad_precond.to(v_dtype)
        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = size(precond_f32, 'b hkv n [dv]')

        dk_pad, dv_pad, bt = next_pow2_ge16(dim_k), next_pow2_ge16(dim_v), 16
        dummy_u8, dummy_f32 = dummy_buffers(precond_f32.device)
        mask_buf = default(key_mask_u8, dummy_u8)
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E

        grad_v_tilde_f32 = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = precond_f32.device)
        _lucid_tril_solve_kernel[(ceil_div(seq_len, chunk_len), kv_heads, batch)](
            k_norm, grad_precond, beta_buf, mask_buf, grad_v_tilde_f32,
            seq_len, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad, BT = bt,
            UPPER = True, HAS_BETA = has_beta, HAS_KEY_MASK = exists(key_mask_u8),
            num_warps = 4, num_stages = 1
        )

        do_beta = has_beta and need_beta
        grad_v_out = (
            cast_tensor(grad_v_tilde_f32 * rearrange(beta_buf, 'b h n -> b h n 1') if has_beta else grad_v_tilde_f32, dtype = v_dtype)
            if need_v else None
        )

        if not (need_k or do_beta):
            return None, grad_v_out, None, grad_v_tilde_f32

        grad_k_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = precond_f32.device) if need_k else dummy_f32
        grad_beta_buf = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = precond_f32.device) if do_beta else dummy_f32
        blocks_per_chunk = ceil_div(chunk_len, bt)

        _lucid_bwd_dk_kernel[(ceil_div(seq_len, chunk_len) * blocks_per_chunk, kv_heads, batch)](
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, mask_buf,
            grad_k_buf, grad_beta_buf,
            seq_len, kv_heads, chunk_len, blocks_per_chunk,
            scale, scale_log2, diag_shift_log2,
            D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad, BT = bt,
            HAS_BETA = has_beta, HAS_KEY_MASK = exists(key_mask_u8),
            DO_DK = need_k, DO_DBETA = do_beta,
            num_warps = 4, num_stages = 1
        )

        grad_beta_out = (grad_beta_buf + (grad_v_tilde_f32 * v_saved.float()).sum(dim = -1)).to(beta_dtype) if do_beta else None
        return (grad_k_buf if need_k else None), grad_v_out, grad_beta_out, grad_v_tilde_f32

class TritonLucidPreconditionJVP(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, meta):
        from x_transformers.attend.triton_flash_ad import launch_triton_lucid_jvp

        scale, chunk_len, has_beta, v_dtype, beta_dtype = meta
        t_y, t_k_norm, alpha_k = launch_triton_lucid_jvp(
            k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
            t_k, t_v, t_beta, has_beta, scale, chunk_len
        )
        return cast_tensor(t_y, dtype = v_dtype), t_y.detach(), detach_optional(t_k_norm), detach_optional(alpha_k)

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, meta = inputs
        _, t_y_f32, t_k_norm, alpha_k = output
        ctx.mark_non_differentiable(*filter(exists, (t_y_f32, t_k_norm, alpha_k)))
        ctx.save_for_backward(k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, t_y_f32, t_k_norm, alpha_k)
        ctx.meta = meta

    @staticmethod
    def backward(ctx, grad_t_y, *_):
        from x_transformers.attend.triton_flash_ad import launch_triton_lucid_hvp

        k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, t_y_f32, t_k_norm, alpha_k = ctx.saved_tensors
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta
        need_k, need_v, need_beta, need_tk, need_tv, need_tb = ctx.needs_input_grad[:6]

        v_k, v_v, v_beta, grad_v_tilde_f32 = _run_triton_lucid_bwd(
            k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
            grad_t_y, has_beta, scale, chunk_len, v_dtype, beta_dtype,
            need_tk and exists(t_k), need_tv and exists(t_v), need_tb and exists(t_beta)
        )
        if need_k or need_v or need_beta:
            h_k, h_v, h_beta = launch_triton_lucid_hvp(
                k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
                v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                t_k, t_v, t_beta, t_y_f32, t_k_norm, alpha_k,
                has_beta, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )
        else:
            h_k = h_v = h_beta = None
        return h_k, h_v, h_beta, v_k, v_v, v_beta, None, None, None, None, None, None

class TritonLucidPreconditionBwd(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, meta, need_flags):
        scale, chunk_len, has_beta, v_dtype, beta_dtype = meta
        need_k, need_v, need_beta = need_flags
        gk, gv, gb, grad_v_tilde_f32 = _run_triton_lucid_bwd(
            k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
            grad_precond, has_beta, scale, chunk_len, v_dtype, beta_dtype,
            need_k, need_v, need_beta
        )
        return gk, gv, gb, grad_v_tilde_f32.detach()

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, meta, need_flags = inputs
        _, _, _, grad_v_tilde_f32 = output
        ctx.mark_non_differentiable(grad_v_tilde_f32)
        saved = (k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = meta
        ctx.need_flags = need_flags

    @staticmethod
    def backward(ctx, ddk, ddv, ddb, _):
        from x_transformers.attend.triton_flash_ad import launch_triton_lucid_hvp, launch_triton_lucid_jvp

        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32 = ctx.saved_tensors
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta
        need_k, need_v, need_beta, need_g = ctx.needs_input_grad[:4]

        t_y, t_k_norm, alpha_k = launch_triton_lucid_jvp(
            k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
            ddk, ddv, ddb, has_beta, scale, chunk_len
        )
        h_k, h_v, h_beta = launch_triton_lucid_hvp(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
            v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
            ddk, ddv, ddb, t_y, t_k_norm, alpha_k,
            has_beta, scale, chunk_len, v_dtype, beta_dtype,
            need_k, need_v, need_beta
        )
        grad_g = cast_tensor(t_y, dtype = grad_precond.dtype) if need_g else None
        return h_k, h_v, h_beta, grad_g, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, tk, tv, tb, tg, *_):
        from x_transformers.attend.triton_flash_ad import launch_triton_lucid_hvp, launch_triton_lucid_jvp

        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32 = ctx.saved_for_forward
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta
        need_k, need_v, need_beta = ctx.need_flags

        h_k = h_v = h_beta = None
        if exists(tk) or exists(tv) or exists(tb):
            t_y, t_k_norm, alpha_k = launch_triton_lucid_jvp(
                k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                tk, tv, tb, has_beta, scale, chunk_len
            )
            h_k, h_v, h_beta = launch_triton_lucid_hvp(
                k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
                v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                tk, tv, tb, t_y, t_k_norm, alpha_k,
                has_beta, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )

        if exists(tg):
            v_grads = _run_triton_lucid_bwd(
                k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                tg, has_beta, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )[:3]
            h_k, h_v, h_beta = (add_optional(h, v) for h, v in zip((h_k, h_v, h_beta), v_grads))

        return h_k, h_v, h_beta, None

class TritonLucidPrecondition(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, key_mask, scale, chunk_size, eps):
        k_norm, inv_rms, precond_f32, _, beta_buf, key_mask_u8, _ = launch_lucid_precond_forward(
            k, v, beta, key_mask, scale, chunk_size, eps
        )
        return (
            cast_tensor(precond_f32, dtype = v.dtype),
            k_norm.detach(), inv_rms.detach(), precond_f32.detach(), beta_buf.detach(), detach_optional(key_mask_u8)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, key_mask, scale, chunk_size, eps = inputs
        _, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = output
        ctx.mark_non_differentiable(*filter(exists, (k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8)))

        seq_len = k.shape[-2]
        chunk_len = seq_len if (not exists(chunk_size) or chunk_size >= seq_len) else int(chunk_size)
        has_beta = exists(beta)
        saved = (k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.meta = (float(scale), chunk_len, has_beta, v.dtype, beta.dtype if has_beta else k.dtype)

    @staticmethod
    def jvp(ctx, t_k, t_v, t_beta, *_):
        from x_transformers.attend.triton_flash_ad import launch_triton_lucid_jvp

        k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = ctx.saved_for_forward
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta

        if not needs_higher_order(k, v, beta, t_k, t_v, t_beta):
            t_y, _, _ = launch_triton_lucid_jvp(
                k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                t_k, t_v, t_beta, has_beta, scale, chunk_len
            )
            return cast_tensor(t_y, dtype = v_dtype), None, None, None, None, None

        t_out = TritonLucidPreconditionJVP.apply(
            k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, ctx.meta
        )[0]
        return t_out, None, None, None, None, None

    @staticmethod
    def backward(ctx, grad_precond, *_):
        k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = ctx.saved_tensors
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta
        need_k, need_v, need_beta = ctx.needs_input_grad[:3]

        if not needs_higher_order(k, v, beta, grad_precond):
            gk, gv, gb, _ = _run_triton_lucid_bwd(
                k_norm, inv_rms, precond_f32, v.contiguous() if has_beta else None, beta_buf, key_mask_u8,
                grad_precond, has_beta, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )
            return gk, gv, gb, None, None, None, None

        gk, gv, gb, _ = TritonLucidPreconditionBwd.apply(
            k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8,
            ctx.meta, (need_k, need_v, need_beta)
        )
        return gk, gv, gb, None, None, None, None

def triton_lucid_precondition(
    k: Tensor,
    v: Tensor,
    beta: Tensor | None = None,
    scale: float | None = None,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    eps: float = 1e-6
) -> Tensor:
    assert_triton_flash_available()
    assert can_use_triton_lucid(k, v), 'triton_lucid_precondition expects matching 4D tensors with dim_k, dim_v <= 256'

    batch, _, seq_len, dim_k = shape(k, 'b h n d')
    if batch == 0 or seq_len == 0:
        return zero_output_with_grad(tuple(v.shape), v.dtype, v.device, k, v, beta)

    scale = float(default(scale, dim_k ** -0.5))
    if not needs_autograd(k, v, beta):
        return cast_tensor(launch_lucid_precond_forward(k, v, beta, key_mask, scale, chunk_size, eps)[2], dtype = v.dtype)

    return TritonLucidPrecondition.apply(k, v, beta, key_mask, scale, chunk_size, float(eps))[0]

def triton_lucid_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor | None = None,
    scale: float | None = None,
    precond_scale: float | None = None,
    dropout_p: float = 0.,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    window_size: int | None = None,
    gqa_mod_layout: bool = False,
    pre_talking_heads: Tensor | None = None,
    post_talking_heads: Tensor | None = None,
    pre_scale_post_talking_heads: Tensor | None = None,
    eps: float = 1e-6,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    pos_emb_prefix_kv: int = 0
) -> Tensor:
    precond_values = triton_lucid_precondition(
        k, v,
        beta = beta,
        scale = default(precond_scale, size(k, 'b h n [d]') ** -0.5),
        chunk_size = chunk_size,
        key_mask = key_mask,
        eps = eps
    )

    return triton_flash_attention(
        q, k, precond_values,
        causal = True,
        scale = default(scale, size(q, 'b h n [d]') ** -0.5),
        dropout_p = dropout_p,
        key_mask = key_mask,
        attn_mask = attn_mask,
        attn_bias = attn_bias,
        softclamp_value = softclamp_value,
        sink_logits = sink_logits,
        window_size = window_size,
        gqa_mod_layout = gqa_mod_layout,
        pre_talking_heads = pre_talking_heads,
        post_talking_heads = post_talking_heads,
        pre_scale_post_talking_heads = pre_scale_post_talking_heads,
        rel_proj_pos_bias = rel_proj_pos_bias,
        pos_emb_prefix_kv = pos_emb_prefix_kv
    )

# lucid decode

@torch.no_grad()
def triton_lucid_decode(
    q_new: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    k_past: Tensor,
    y_past: Tensor,
    beta_new: Tensor | None = None,
    scale: float | None = None,
    precond_scale: float | None = None,
    chunk_size: int | None = None,
    gqa_mod_layout: bool = False,
    eps: float = 1e-6,
    num_splits: int | None = None,
    cache_pos: int | None = None
) -> tuple[Tensor, Tensor]:
    assert_triton_flash_available()
    assert is_valid_triton_device(q_new.device)
    assert all(t.device == q_new.device and t.dtype == q_new.dtype for t in (q_new, k_new, v_new, k_past, y_past))
    assert q_new.dtype in SUPPORTED_DTYPES

    plan, empty_out = prepare_lucid_decode(
        q_new, k_new, v_new, k_past, y_past, beta_new,
        scale = scale, precond_scale = precond_scale, chunk_size = chunk_size,
        cache_pos = cache_pos, gqa_mod_layout = gqa_mod_layout, num_splits = num_splits,
        max_dim = 256
    )
    if exists(empty_out):
        return empty_out

    beta_buf = beta_new.float().contiguous() if plan.has_beta else dummy_buffers(plan.q_new.device)[1]
    dk_pad, dv_pad = next_pow2_ge16(plan.dim_k), next_pow2_ge16(plan.dim_v)

    _lucid_decode_split_kernel[(plan.splits, plan.kv_heads, plan.batch)](
        plan.q_new, plan.k_new, plan.k_past, plan.y_past,
        plan.precond_partials, plan.out_partials, plan.max_partials, plan.sum_partials,
        plan.past_len, plan.chunk_start, plan.heads, plan.kv_heads, plan.splits,
        plan.attn_scale_log2, plan.precond_scale * LOG2E, (float(plan.dim_k) * plan.precond_scale) * LOG2E, float(eps),
        D_K = plan.dim_k, D_V = plan.dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad,
        BLOCK_T = 32, GQA_MOD_LAYOUT = gqa_mod_layout, num_warps = 4
    )

    _lucid_decode_reduce_kernel[(plan.kv_heads, plan.batch)](
        plan.q_new, plan.k_new, plan.v_new, beta_buf,
        plan.precond_partials, plan.out_partials, plan.max_partials, plan.sum_partials,
        plan.out, plan.y_new_out, plan.heads, plan.kv_heads, plan.splits, plan.attn_scale_log2,
        D_K = plan.dim_k, D_V = plan.dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad,
        HAS_BETA = plan.has_beta, GQA_MOD_LAYOUT = gqa_mod_layout, num_warps = 4
    )

    return plan.out, plan.y_new_out

# fused pairwise distances (euclidean & minkowski)

if HAS_TRITON:
    _DIST_EUCLIDEAN_SQ        = tl.constexpr(DIST_MODE_EUCLIDEAN_SQ)
    _DIST_EUCLIDEAN           = tl.constexpr(DIST_MODE_EUCLIDEAN)
    _DIST_MINKOWSKI_SIM       = tl.constexpr(DIST_MODE_MINKOWSKI_SIM)
    _DIST_MINKOWSKI_SQ        = tl.constexpr(DIST_MODE_MINKOWSKI_SQ)
    _DIST_MINKOWSKI_GEOD      = tl.constexpr(DIST_MODE_MINKOWSKI_GEOD)
    _DIST_ANTIPODAL_EUCLIDEAN = tl.constexpr(DIST_MODE_ANTIPODAL_EUCLIDEAN)
    _DIST_ANTIPODAL_MINKOWSKI = tl.constexpr(DIST_MODE_ANTIPODAL_MINKOWSKI)

    @triton.jit
    def _triton_minkowski_hyp(x_sq, y_sq, u_x, u_y, c):
        # cancellation-free form of (x_0 * y_0 - 1/c)
        return (x_sq + y_sq + c * x_sq * y_sq) / (1.0 + u_x * u_y)

    @triton.jit
    def _triton_minkowski_dh_dc(x_sq, y_sq, u_x, u_y):
        # d(hyp)/dc = -((||x||^2 - ||y||^2)^2) / (2 u_x u_y (u_x + u_y)^2)
        diff = x_sq - y_sq
        sum_u = u_x + u_y
        return -(diff * diff) / (2.0 * u_x * u_y * sum_u * sum_u)

    @triton.jit
    def _triton_distance_fwd_kernel(
        dot_ptr, x_sq_ptr, y_sq_ptr, u_x_ptr, u_y_ptr, curv_ptr, out_ptr,
        M, N, eps,
        MODE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        mn_offs = pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
        dot = tl.load(dot_ptr + mn_offs, mask = mask, other = 0.0)
        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]

        if MODE == _DIST_EUCLIDEAN_SQ:
            out = tl.maximum(x_sq + y_sq - 2.0 * dot, 0.0)
        elif MODE == _DIST_EUCLIDEAN:
            out = tl.sqrt(tl.maximum(x_sq + y_sq - 2.0 * dot, 0.0) + eps)
        elif MODE == _DIST_ANTIPODAL_EUCLIDEAN:
            sum_sq = x_sq + y_sq
            two_dot = 2.0 * dot
            d_plus = tl.sqrt(tl.maximum(sum_sq + two_dot, 0.0) + eps)
            d_minus = tl.sqrt(tl.maximum(sum_sq - two_dot, 0.0) + eps)
            out = d_plus - d_minus
        else:
            c = tl.load(curv_ptr + pid_b)
            u_x = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
            u_y = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]
            hyp = _triton_minkowski_hyp(x_sq, y_sq, u_x, u_y, c)

            if MODE == _DIST_MINKOWSKI_SIM:
                out = dot - hyp
            elif MODE == _DIST_MINKOWSKI_SQ:
                out = tl.maximum(2.0 * (hyp - dot), 0.0)
            elif MODE == _DIST_ANTIPODAL_MINKOWSKI:
                two_hyp = 2.0 * hyp
                two_dot = 2.0 * dot
                dp = tl.sqrt(tl.maximum(two_hyp + two_dot, 0.0) + eps)
                dm = tl.sqrt(tl.maximum(two_hyp - two_dot, 0.0) + eps)
                half_sc = 0.5 * tl.sqrt(c)
                out = dp * _triton_asinh_over_x(half_sc * dp) - dm * _triton_asinh_over_x(half_sc * dm)
            else:
                lorentz_dist = tl.sqrt(tl.maximum(2.0 * (hyp - dot), 0.0) + eps)
                z = 0.5 * tl.sqrt(c) * lorentz_dist
                out = lorentz_dist * _triton_asinh_over_x(z)

        tl.store(out_ptr + mn_offs, out, mask = mask)

    @triton.jit
    def _triton_distance_bwd_kernel(
        grad_out_ptr, dot_ptr, x_sq_ptr, y_sq_ptr, u_x_ptr, u_y_ptr, curv_ptr, grad_dot_ptr, grad_sq_ptr, dc_partials_ptr,
        M, N, num_tiles_n, eps,
        MODE: tl.constexpr,
        NEED_GRAD_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        mn_offs = pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
        grad_out = tl.load(grad_out_ptr + mn_offs, mask = mask, other = 0.0)
        dot = tl.load(dot_ptr + mn_offs, mask = mask, other = 0.0)
        x_sq = tl.load(x_sq_ptr + pid_b * M + offs_m, mask = mask_m, other = 0.0)[:, None]
        y_sq = tl.load(y_sq_ptr + pid_b * N + offs_n, mask = mask_n, other = 0.0)[None, :]

        if MODE == _DIST_ANTIPODAL_EUCLIDEAN:
            sum_sq = x_sq + y_sq
            two_dot = 2.0 * dot
            sp = sum_sq + two_dot
            sm = sum_sq - two_dot
            gp = tl.where(sp > 0.0, 1.0 / tl.sqrt(tl.maximum(sp, 0.0) + eps), 0.0)
            gm = tl.where(sm > 0.0, 1.0 / tl.sqrt(tl.maximum(sm, 0.0) + eps), 0.0)
            tl.store(grad_dot_ptr + mn_offs, grad_out * (gp + gm), mask = mask)
            tl.store(grad_sq_ptr + mn_offs, 0.5 * grad_out * (gp - gm), mask = mask)
            return

        # grad_neg_dot = -dL/d(x . y)
        if MODE == _DIST_EUCLIDEAN_SQ:
            dist_sq = x_sq + y_sq - 2.0 * dot
            grad_neg_dot = tl.where(dist_sq > 0.0, 2.0 * grad_out, 0.0)
        elif MODE == _DIST_EUCLIDEAN:
            dist_sq = x_sq + y_sq - 2.0 * dot
            dist = tl.sqrt(tl.maximum(dist_sq, 0.0) + eps)
            grad_neg_dot = tl.where(dist_sq > 0.0, grad_out / dist, 0.0)
        else:
            c = tl.load(curv_ptr + pid_b)
            u_x = tl.load(u_x_ptr + pid_b * M + offs_m, mask = mask_m, other = 1.0)[:, None]
            u_y = tl.load(u_y_ptr + pid_b * N + offs_n, mask = mask_n, other = 1.0)[None, :]
            hyp = _triton_minkowski_hyp(x_sq, y_sq, u_x, u_y, c)

            if MODE == _DIST_ANTIPODAL_MINKOWSKI:
                two_hyp = 2.0 * hyp
                two_dot = 2.0 * dot
                sp = two_hyp + two_dot
                sm = two_hyp - two_dot
                dp = tl.sqrt(tl.maximum(sp, 0.0) + eps)
                dm = tl.sqrt(tl.maximum(sm, 0.0) + eps)
                half_sc = 0.5 * tl.sqrt(c)
                zp = half_sc * dp
                zm = half_sc * dm
                inv_rp = 1.0 / tl.sqrt(1.0 + zp * zp)
                inv_rm = 1.0 / tl.sqrt(1.0 + zm * zm)
                gp = tl.where(sp > 0.0, inv_rp / dp, 0.0)
                gm = tl.where(sm > 0.0, inv_rm / dm, 0.0)
                g_hyp = grad_out * (gp - gm)
                tl.store(grad_dot_ptr + mn_offs, grad_out * (gp + gm), mask = mask)
                tl.store(grad_sq_ptr + mn_offs, g_hyp, mask = mask)
                if NEED_GRAD_C:
                    grad_c_tile = g_hyp * _triton_minkowski_dh_dc(x_sq, y_sq, u_x, u_y) + grad_out * (_triton_geod_dd_dc(dp, zp, c, inv_rp) - _triton_geod_dd_dc(dm, zm, c, inv_rm))
                    grad_c_tile = tl.where(mask, grad_c_tile, 0.0)
                    tile_idx = pid_b * tl.num_programs(0) * num_tiles_n + pid_m * num_tiles_n + pid_n
                    tl.store(dc_partials_ptr + tile_idx, tl.sum(grad_c_tile))
                return

            if MODE == _DIST_MINKOWSKI_SIM:
                grad_neg_dot = -grad_out
            else:
                dist_sq = 2.0 * (hyp - dot)
                if MODE == _DIST_MINKOWSKI_SQ:
                    grad_neg_dot = tl.where(dist_sq > 0.0, 2.0 * grad_out, 0.0)
                else:
                    lorentz_dist = tl.sqrt(tl.maximum(dist_sq, 0.0) + eps)
                    z = 0.5 * tl.sqrt(c) * lorentz_dist
                    inv_sqrt_1pz2 = 1.0 / tl.sqrt(1.0 + z * z)
                    grad_neg_dot = tl.where(dist_sq > 0.0, grad_out * inv_sqrt_1pz2 / lorentz_dist, 0.0)

            if NEED_GRAD_C:
                grad_c_tile = grad_neg_dot * _triton_minkowski_dh_dc(x_sq, y_sq, u_x, u_y)

                if MODE == _DIST_MINKOWSKI_GEOD:
                    grad_c_tile = grad_c_tile + grad_out * _triton_geod_dd_dc(lorentz_dist, z, c, inv_sqrt_1pz2)

                grad_c_tile = tl.where(mask, grad_c_tile, 0.0)
                tile_idx = pid_b * tl.num_programs(0) * num_tiles_n + pid_m * num_tiles_n + pid_n
                tl.store(dc_partials_ptr + tile_idx, tl.sum(grad_c_tile))

        tl.store(grad_dot_ptr + mn_offs, -grad_neg_dot, mask = mask)

def triton_distance_fwd(
    dot: Tensor,
    x_sq: Tensor,
    y_sq: Tensor,
    u_x: Tensor,
    u_y: Tensor,
    curv: Tensor,
    mode: int,
    eps: float
) -> Tensor:
    with raw_kernel_context():
        dot, x_sq, y_sq, u_x, u_y, curv = (unwrap_primal(t).contiguous() for t in (dot, x_sq, y_sq, u_x, u_y, curv))
        batch, m, n = shape(dot, 'b m n')
        out = torch.empty_like(dot)
        if batch == 0 or m == 0 or n == 0:
            return out
        block_m, block_n = 32, 64
        grid = (ceil_div(m, block_m), ceil_div(n, block_n), batch)

        _triton_distance_fwd_kernel[grid](
            dot, x_sq, y_sq, u_x, u_y, curv, out,
            m, n, float(eps),
            MODE = mode, BLOCK_M = block_m, BLOCK_N = block_n
        )

        return out

def triton_distance_bwd(
    grad_out: Tensor,
    dot: Tensor,
    x_sq: Tensor,
    y_sq: Tensor,
    u_x: Tensor,
    u_y: Tensor,
    curv: Tensor,
    mode: int,
    eps: float,
    need_grad_c: bool
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    with raw_kernel_context():
        grad_out, dot, x_sq, y_sq, u_x, u_y, curv = (
            unwrap_primal(t).contiguous() for t in (grad_out, dot, x_sq, y_sq, u_x, u_y, curv)
        )
        batch, m, n = shape(dot, 'b m n')
        grad_dot = torch.empty_like(dot)
        is_antipodal = mode in (DIST_MODE_ANTIPODAL_EUCLIDEAN, DIST_MODE_ANTIPODAL_MINKOWSKI)
        grad_sq = torch.empty_like(dot) if is_antipodal else dot.new_empty(1)
        if batch == 0 or m == 0 or n == 0:
            grad_c = torch.zeros((batch,), device = dot.device, dtype = torch.float32) if need_grad_c else None
            return grad_dot, (grad_sq if is_antipodal else None), grad_c
        block_m, block_n = 32, 64
        tiles_m, tiles_n = ceil_div(m, block_m), ceil_div(n, block_n)
        dc_partials = torch.empty((batch, tiles_m * tiles_n), device = dot.device, dtype = torch.float32) if need_grad_c else dot.new_empty(1)

        _triton_distance_bwd_kernel[(tiles_m, tiles_n, batch)](
            grad_out, dot, x_sq, y_sq, u_x, u_y, curv, grad_dot, grad_sq, dc_partials,
            m, n, tiles_n, float(eps),
            MODE = mode, NEED_GRAD_C = need_grad_c, BLOCK_M = block_m, BLOCK_N = block_n
        )

        grad_c = dc_partials.sum(dim = -1) if need_grad_c else None
        return grad_dot, (grad_sq if is_antipodal else None), grad_c
