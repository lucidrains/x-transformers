from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch import Tensor

from einops import rearrange, repeat
from torch_einops_utils.shape import shape, size, is_shape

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
LOG2E = 1.4426950408889634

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

    def kernel_flags(self, has_mask: bool, has_bias: bool, include_dropout: bool = True) -> dict:
        flags = dict(
            HAS_CAUSAL = self.causal,
            HAS_WINDOW = self.window_size > 0,
            HAS_KEY_MASK = has_mask and not self.is_full_mask,
            HAS_FULL_MASK = has_mask and self.is_full_mask,
            HAS_BIAS = has_bias,
            HAS_SOFTCLAMP = self.softclamp_value > 0.,
            GQA_MOD_LAYOUT = self.gqa_mod_layout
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

# helpers

def exists(val):
    return val is not None

def default(val, fallback):
    return val if exists(val) else fallback

def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def next_pow2_ge16(val: int) -> int:
    return max(16, 1 << (val - 1).bit_length())

def cast_dtype(tensor: Tensor, dtype: torch.dtype) -> Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)

def tensor_meta(tensor: Tensor | None) -> tuple[torch.Size, torch.dtype] | None:
    return (tensor.shape, tensor.dtype) if exists(tensor) else None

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

def needs_autograd(*tensors) -> bool:
    return torch.is_grad_enabled() and any(exists(t) and t.requires_grad for t in tensors)

def sample_rng_seed(dropout_p: float) -> int:
    return int(torch.randint(0, 2**31 - 1, (1,)).item()) if dropout_p > 0. else 0

def dummy_buffers(device: torch.device) -> tuple[Tensor, Tensor]:
    return (
        torch.empty(1, dtype = torch.uint8, device = device),
        torch.empty(1, dtype = torch.float32, device = device)
    )

def broadcast_strides_4d(tensor: Tensor) -> tuple[int, int, int]:
    b, h, q, k = shape(tensor, 'b h q k')
    return (h * q * k if b > 1 else 0), (q * k if h > 1 else 0), (k if q > 1 else 0)

def compute_sink_grad(
    sink_f32: Tensor,
    lse: Tensor,
    delta_vec: Tensor,
    heads: int,
    sink_per_query: bool,
    sink_dtype: torch.dtype
) -> Tensor:
    sink_view = sink_f32 if sink_per_query else sink_f32.view(1, heads, 1)
    grad_sink = -torch.exp2(sink_view * LOG2E - lse) * delta_vec
    return (grad_sink if sink_per_query else grad_sink.sum(dim = (0, 2))).to(sink_dtype)

def restore_grad(grad_f32: Tensor, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    target_shape, dtype = meta
    return grad_f32.to(dtype).reshape(target_shape)

def reduce_talking_heads_grad(partials: Tensor, heads: int, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    return restore_grad(partials[:, :heads, :heads].sum(dim = 0), meta)

# normalization

def to_4d_bool_mask(
    mask: Tensor,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device,
    is_key_mask: bool = False
) -> Tensor:
    assert mask.device == device and mask.dtype == torch.bool, f'mask must be bool on {device}, got {mask.dtype} on {mask.device}'

    if mask.ndim == 2:
        if is_key_mask:
            assert mask.shape[0] in (1, batch) and mask.shape[1] == k_len, f'invalid key_mask shape {tuple(mask.shape)}'
            return rearrange(mask, 'b j -> b 1 1 j')

        shape(mask, 'i j', i = q_len, j = k_len)
        return rearrange(mask, 'i j -> 1 1 i j')

    if mask.ndim == 3:
        m0 = size(mask, '[m0] i j', i = q_len, j = k_len)
        if m0 == 1:
            return rearrange(mask, '1 i j -> 1 1 i j')

        assert not (m0 == batch == heads), (
            f'ambiguous 3D mask shape {tuple(mask.shape)} when batch == heads == {batch}; '
            'pass a 4D mask of shape (b, 1, i, j) or (1, h, i, j)'
        )
        if m0 == batch:
            return rearrange(mask, 'b i j -> b 1 i j')

        assert m0 == heads, f'invalid 3D mask shape {tuple(mask.shape)} for batch={batch}, heads={heads}'
        return rearrange(mask, 'h i j -> 1 h i j')

    mb, mh, mq, _ = shape(mask, 'mb mh mq mk', mk = k_len)
    assert mb in (1, batch) and mh in (1, heads) and mq in (1, q_len), f'invalid 4D mask shape {tuple(mask.shape)}'
    return mask

def normalize_flash_mask(
    key_mask: Tensor | None,
    attn_mask: Tensor | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device,
    causal: bool = False,
    window_size: int = 0
) -> tuple[Tensor | None, bool, tuple[int, int, int], Tensor | None]:
    if not exists(key_mask) and not exists(attn_mask):
        return None, False, (0, 0, 0), None

    m4 = to_4d_bool_mask(key_mask, batch, heads, q_len, k_len, device, is_key_mask = True) if exists(key_mask) else None
    if exists(attn_mask):
        am4 = to_4d_bool_mask(attn_mask, batch, heads, q_len, k_len, device)
        m4 = (m4 & am4) if exists(m4) else am4

    mb, mh, mq, _ = shape(m4, 'mb mh mq mk')

    if mh == 1 and mq == 1:
        km = rearrange(m4, 'b 1 1 j -> b j')
        if mb == 1 and batch > 1:
            km = repeat(km, '1 j -> b j', b = batch)
        return km.to(torch.uint8).contiguous(), False, (0, 0, 0), None

    row_alive = None
    if mh > 1:
        eff = m4
        if causal or window_size > 0:
            q_pos = torch.arange(q_len, device = device)[:, None]
            k_pos = torch.arange(k_len, device = device)[None, :]
            offset = k_len - q_len
            if causal:
                eff = eff & (k_pos <= q_pos + offset)
            if window_size > 0:
                eff = eff & (k_pos >= q_pos + offset - window_size + 1)
        row_alive = eff.any(dim = -1, keepdim = True)

    return m4.to(torch.uint8).contiguous(), True, broadcast_strides_4d(m4), row_alive

def normalize_attn_bias(
    attn_bias: Tensor | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device
) -> tuple[Tensor | None, tuple[int, int, int], bool, tuple[torch.Size, torch.dtype] | None]:
    if not exists(attn_bias):
        return None, (0, 0, 0), False, None

    assert attn_bias.device == device and attn_bias.is_floating_point(), (
        f'attn_bias must be floating point on {device}, got {attn_bias.dtype} on {attn_bias.device}'
    )

    if attn_bias.ndim == 2:
        shape(attn_bias, 'i j', i = q_len, j = k_len)
        b4 = rearrange(attn_bias, 'i j -> 1 1 i j')
    elif attn_bias.ndim == 3:
        bh = size(attn_bias, '[bh] i j', i = q_len, j = k_len)
        assert bh in (1, heads), f'invalid 3D attn_bias shape {tuple(attn_bias.shape)} for heads={heads}'
        b4 = rearrange(attn_bias, 'h i j -> 1 h i j')
    else:
        bb, bh, bq, _ = shape(attn_bias, 'bb bh bq bk', bk = k_len)
        assert bb in (1, batch) and bh in (1, heads) and bq in (1, q_len), f'invalid 4D attn_bias shape {tuple(attn_bias.shape)}'
        b4 = attn_bias

    bb, bh, bq, _ = shape(b4, 'bb bh bq bk')
    is_broadcast = (bb < batch) or (bh < heads) or (bq < q_len)
    return b4.float().contiguous(), broadcast_strides_4d(b4), is_broadcast, tensor_meta(attn_bias)

def normalize_sink(sink_logits: Tensor | None, batch: int, heads: int, query_len: int, device: torch.device) -> tuple[Tensor | None, bool]:
    if not exists(sink_logits):
        return None, False

    assert sink_logits.device == device, f'sink_logits must be on {device}, got {sink_logits.device}'

    if is_shape(sink_logits, 'h', h = heads):
        return sink_logits.float().contiguous(), False

    shape(sink_logits, 'b h i', b = batch, h = heads, i = query_len)
    return sink_logits.float().contiguous(), True

def normalize_talking_heads(weight: Tensor | None, heads: int, h_pad: int, device: torch.device) -> Tensor | None:
    if not exists(weight):
        return None

    assert weight.device == device, f'talking heads weight must be on {device}, got {weight.device}'

    if is_shape(weight, 'h1 h2 1 1', h1 = heads, h2 = heads):
        weight = rearrange(weight, 'h1 h2 1 1 -> h1 h2')

    shape(weight, 'h1 h2', h1 = heads, h2 = heads)
    w = weight.float().contiguous()

    if h_pad == heads:
        return w

    padded = torch.zeros((h_pad, h_pad), dtype = torch.float32, device = device)
    padded[:heads, :heads] = w
    return padded

# capability checks

def is_valid_mask_shape(mask: Tensor, batch: int, heads: int, q_len: int, key_len: int) -> bool:
    if is_shape(mask, 'b j', b = batch, j = key_len) or is_shape(mask, '1 j', j = key_len):
        return True
    if is_shape(mask, 'mb mh mq mk', mk = key_len):
        mb, mh, mq, _ = shape(mask, 'mb mh mq mk')
        return mb in (1, batch) and mh in (1, heads) and mq in (1, q_len)
    return False

def is_valid_bias_shape(bias: Tensor, batch: int, heads: int, q_len: int, key_len: int) -> bool:
    if is_shape(bias, 'i j', i = q_len, j = key_len):
        return True
    if is_shape(bias, 'h i j', i = q_len, j = key_len):
        return size(bias, '[h] i j') in (1, heads)
    if is_shape(bias, 'bb bh bq bk', bk = key_len):
        bb, bh, bq, _ = shape(bias, 'bb bh bq bk')
        return bb in (1, batch) and bh in (1, heads) and bq in (1, q_len)
    return False

def can_use_triton_flash(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    dropout: float = 0.,
    training: bool = False,
    talking_heads: bool = False
) -> bool:
    if not is_triton_flash_available() or not is_valid_triton_device(q.device):
        return False

    if not (k.device == q.device == v.device and q.dtype in SUPPORTED_DTYPES and k.dtype == q.dtype == v.dtype):
        return False

    if not is_shape(q, 'b h n d'):
        return False

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')

    if is_shape(k, 'b nk d'):
        k, v = tuple(rearrange(t, 'b nk d -> b 1 nk d') for t in (k, v))

    if not is_shape(k, 'b hkv nk d', b = batch, d = dim_qk):
        return False

    _, kv_heads, key_len, _ = shape(k, 'b hkv nk d')

    if not divisible_by(heads, kv_heads) or not is_shape(v, 'b hkv nk dv', b = batch, hkv = kv_heads, nk = key_len):
        return False

    dim_v = size(v, 'b hkv nk [dv]')
    if not (1 <= dim_qk <= 256 and 1 <= dim_v <= 256) or (talking_heads and not (1 <= heads <= 64)):
        return False

    if exists(mask) and (mask.device != q.device or mask.dtype != torch.bool or not is_valid_mask_shape(mask, batch, heads, q_len, key_len)):
        return False

    if exists(attn_bias) and (attn_bias.device != q.device or not attn_bias.is_floating_point() or not is_valid_bias_shape(attn_bias, batch, heads, q_len, key_len)):
        return False

    return True

def can_use_triton_lucid(k: Tensor, v: Tensor) -> bool:
    if not is_triton_flash_available() or not is_valid_triton_device(k.device) or v.device != k.device:
        return False

    if k.dtype != v.dtype or k.dtype not in SUPPORTED_DTYPES or not is_shape(k, 'b h n d'):
        return False

    batch, heads, seq_len, dim_k = shape(k, 'b h n d')
    if not is_shape(v, 'b h n dv', b = batch, h = heads, n = seq_len):
        return False

    return 1 <= dim_k <= 256 and 1 <= size(v, 'b h n [dv]') <= 256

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
    def _score_transform(
        scores, scale, softclamp, inv_softclamp,
        Bias_ptr, batch_idx, head, q_pos, k_pos, in_bounds,
        bias_sb, bias_sh, bias_sq,
        APPLY_SCALE: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
    ):
        sec2 = 1.0
        if HAS_BIAS or HAS_SOFTCLAMP:
            s = scores * scale if APPLY_SCALE else scores
            if HAS_BIAS:
                b_offs = _strided_offset(batch_idx, head, q_pos, k_pos, bias_sb, bias_sh, bias_sq)
                s = s + tl.load(Bias_ptr + b_offs, mask = in_bounds, other = 0.0)
            if HAS_SOFTCLAMP:
                t = _tanh(s * inv_softclamp)
                sec2 = 1.0 - t * t
                s_log2 = (softclamp * t) * LOG2E_C
            else:
                s_log2 = s * LOG2E_C
        else:
            s_log2 = scores * (scale * LOG2E_C if APPLY_SCALE else LOG2E_C)
        return s_log2, sec2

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

    # flash attention

    @triton.jit
    def _flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
        Mask_ptr, Bias_ptr, Sink_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_SINK: tl.constexpr, SINK_PER_QUERY: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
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

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        acc = tl.zeros([BLOCK_M, D_V_PAD], dtype = tl.float32)

        if HAS_SINK:
            if SINK_PER_QUERY:
                sink_val = tl.load(Sink_ptr + q_base + offs_m, mask = m_valid, other = 0.0)
            else:
                sink_val = tl.full([BLOCK_M], tl.load(Sink_ptr + head_q), dtype = tl.float32)
            run_max = tl.where(m_valid, sink_val * LOG2E_C, -float('inf'))
            run_sum = tl.where(m_valid, 1.0, 0.0)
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

            qk = tl.dot(q, tl.trans(k), input_precision = 'ieee')
            qk_log2, _ = _score_transform(
                qk, scale, softclamp, inv_softclamp,
                Bias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq,
                True, HAS_BIAS, HAS_SOFTCLAMP
            )
            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK
            )

            new_max, safe_new, alpha = _online_softmax_alpha(run_max, qk_log2, valid, axis = 1)
            p = tl.where(valid, tl.exp2(qk_log2 - safe_new[:, None]), 0.0)
            run_sum = run_sum * alpha + tl.sum(p, axis = 1)
            acc = acc * alpha[:, None]
            run_max = new_max

            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                p_v = tl.where(keep, p * inv_keep_prob, 0.0)
            else:
                p_v = p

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
        dQ_ptr, dBias_ptr,
        Mask_ptr, Bias_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        DO_DQ: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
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

        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_dk = tl.arange(0, D_QK_PAD)
        offs_dv = tl.arange(0, D_V_PAD)
        m_valid = offs_m < N_q

        q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
        do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
        lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
        delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

        dq_acc = tl.zeros([BLOCK_M, D_QK_PAD], dtype = tl.float32)
        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BLOCK_M, BLOCK_N, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)
        head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < N_k
            in_bounds = m_valid[:, None] & n_valid[None, :]

            k = _load_tile(K_ptr, kv_base, offs_n, n_valid, offs_dk, D_QK)
            v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

            qk = tl.dot(q, tl.trans(k), input_precision = 'ieee')
            dp = tl.dot(do, tl.trans(v), input_precision = 'ieee')

            qk_log2, sec2 = _score_transform(
                qk, scale, softclamp, inv_softclamp,
                Bias_ptr, batch_idx, head_q, offs_m[:, None], offs_n[None, :], in_bounds,
                bias_sb, bias_sh, bias_sq,
                True, HAS_BIAS, HAS_SOFTCLAMP
            )
            valid = _eval_qk_valid(
                in_bounds, offs_m[:, None], offs_n[None, :], causal_offset, window_size,
                Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK
            )

            prob = tl.where(valid, tl.exp2(qk_log2 - lse[:, None]), 0.0)
            if HAS_DROPOUT:
                keep = _dropout_keep(head_seed, offs_m[:, None], offs_n[None, :], N_k, dropout_p)
                dp = tl.where(keep, dp * inv_keep_prob, 0.0)

            ds = tl.where(valid, prob * (dp - delta[:, None]) * sec2, 0.0)

            if HAS_BIAS_GRAD:
                _store_dbias(
                    dBias_ptr, ds, batch_idx, head_q, offs_m[:, None], offs_n[None, :],
                    valid, in_bounds, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST
                )

            if DO_DQ:
                dq_acc = dq_acc + tl.dot(ds.to(k.dtype), k, input_precision = 'ieee')

        if DO_DQ:
            _store_tile(dQ_ptr, q_base, offs_m, m_valid, offs_dk, (dq_acc * scale).to(dQ_ptr.dtype.element_ty), D_QK)

    @triton.jit
    def _flash_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dK_ptr, dV_ptr,
        Mask_ptr, Bias_ptr,
        N_q, N_k, H_q, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr,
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
        v = _load_tile(V_ptr, kv_base, offs_n, n_valid, offs_dv, D_V)

        dk_acc = tl.zeros([BLOCK_N, D_QK_PAD], dtype = tl.float32)
        dv_acc = tl.zeros([BLOCK_N, D_V_PAD], dtype = tl.float32)

        causal_offset = N_k - N_q
        q_lo, q_hi = _q_bounds(k_start, BLOCK_N, BLOCK_M, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)

        for g in range(group_size):
            head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
            q_base = (batch_idx * H_q + head_q).to(tl.int64) * N_q
            head_seed = rng_seed + (batch_idx * H_q + head_q) * RNG_HEAD_STRIDE

            for q_start in range(q_lo, q_hi, BLOCK_M):
                offs_m = q_start + tl.arange(0, BLOCK_M)
                m_valid = offs_m < N_q
                in_bounds = n_valid[:, None] & m_valid[None, :]

                q = _load_tile(Q_ptr, q_base, offs_m, m_valid, offs_dk, D_QK)
                do = _load_tile(dO_ptr, q_base, offs_m, m_valid, offs_dv, D_V)
                lse = tl.load(L_ptr + q_base + offs_m, mask = m_valid, other = float('inf'))
                delta = tl.load(D_ptr + q_base + offs_m, mask = m_valid, other = 0.0)

                s_t = tl.dot(k, tl.trans(q), input_precision = 'ieee')
                s_log2, sec2 = _score_transform(
                    s_t, scale, softclamp, inv_softclamp,
                    Bias_ptr, batch_idx, head_q, offs_m[None, :], offs_n[:, None], in_bounds,
                    bias_sb, bias_sh, bias_sq,
                    True, HAS_BIAS, HAS_SOFTCLAMP
                )
                valid = _eval_qk_valid(
                    k_valid[:, None] & m_valid[None, :], offs_m[None, :], offs_n[:, None], causal_offset, window_size,
                    Mask_ptr, batch_idx, head_q, N_k, mask_sb, mask_sh, mask_sq,
                    HAS_CAUSAL, HAS_WINDOW, False, HAS_FULL_MASK
                )

                prob = tl.where(valid, tl.exp2(s_log2 - lse[None, :]), 0.0)
                if HAS_DROPOUT:
                    keep = _dropout_keep(head_seed, offs_m[None, :], offs_n[:, None], N_k, dropout_p)
                    p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
                else:
                    p_drop = prob

                if DO_DV:
                    dv_acc = dv_acc + tl.dot(p_drop.to(do.dtype), do, input_precision = 'ieee')

                if DO_DK:
                    dp_t = tl.dot(v, tl.trans(do), input_precision = 'ieee')
                    if HAS_DROPOUT:
                        dp_t = tl.where(keep, dp_t * inv_keep_prob, 0.0)
                    ds_t = tl.where(valid, prob * (dp_t - delta[None, :]) * sec2, 0.0)
                    dk_acc = dk_acc + tl.dot(ds_t.to(q.dtype), q, input_precision = 'ieee')

        if DO_DV:
            _store_tile(dV_ptr, kv_base, offs_n, n_valid, offs_dv, dv_acc.to(dV_ptr.dtype.element_ty), D_V)
        if DO_DK:
            _store_tile(dK_ptr, kv_base, offs_n, n_valid, offs_dk, (dk_acc * scale).to(dK_ptr.dtype.element_ty), D_QK)

    # talking heads helpers

    @triton.jit
    def _load_talking_w(W_ptr, offs_h, H_PAD: tl.constexpr, HAS_W: tl.constexpr):
        if HAS_W:
            return tl.load(W_ptr + offs_h[:, None] * H_PAD + offs_h[None, :])
        return tl.zeros([H_PAD, H_PAD], dtype = tl.float32)

    @triton.jit
    def _talking_fill_scores(
        A_ptr, B_ptr, Out_cta_ptr,
        batch_idx, offs_a, offs_b, a_valid, b_valid,
        N_a, N_b, H_kv, scale,
        H_Q: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr,
        A_IS_Q: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
    ):
        group_size = H_Q // H_kv
        offs_d = tl.arange(0, D_PAD)
        offs_bo = tl.arange(0, BO)
        offs_bi = tl.arange(0, BI)

        for head_kv in range(H_kv):
            kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * (N_b if A_IS_Q else N_a)
            if A_IS_Q:
                b_tile = _load_tile(B_ptr, kv_base, offs_b, b_valid, offs_d, D)
            else:
                a_tile = _load_tile(A_ptr, kv_base, offs_a, a_valid, offs_d, D)

            for g in range(group_size):
                head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
                q_base = (batch_idx * H_Q + head_q).to(tl.int64) * (N_a if A_IS_Q else N_b)
                if A_IS_Q:
                    a_tile = _load_tile(A_ptr, q_base, offs_a, a_valid, offs_d, D)
                else:
                    b_tile = _load_tile(B_ptr, q_base, offs_b, b_valid, offs_d, D)

                tile = tl.dot(a_tile, tl.trans(b_tile), input_precision = 'ieee') * scale
                tl.store(Out_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :], tile)

    @triton.jit
    def _talking_accum_q(
        KV_ptr, W_cta_ptr, Out_f32_ptr,
        batch_idx, offs_m, offs_n, m_valid, n_valid,
        N_q, N_k, H_kv,
        H_Q: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
    ):
        group_size = H_Q // H_kv
        offs_d = tl.arange(0, D_PAD)
        offs_bo = tl.arange(0, BO)
        offs_bi = tl.arange(0, BI)

        for head_kv in range(H_kv):
            kv_base = (batch_idx * H_kv + head_kv).to(tl.int64) * N_k
            kv_tile = _load_tile(KV_ptr, kv_base, offs_n, n_valid, offs_d, D)

            for g in range(group_size):
                head_q = _map_kv_to_q(head_kv, g, H_kv, group_size, GQA_MOD_LAYOUT)
                q_base = (batch_idx * H_Q + head_q).to(tl.int64) * N_q
                w_h = tl.load(W_cta_ptr + head_q * (BO * BI) + offs_bo[:, None] * BI + offs_bi[None, :])
                o_cur = _load_tile(Out_f32_ptr, q_base, offs_m, m_valid, offs_d, D)
                o_next = o_cur + tl.dot(w_h.to(kv_tile.dtype), kv_tile, input_precision = 'ieee')
                _store_tile(Out_f32_ptr, q_base, offs_m, m_valid, offs_d, o_next, D)

    @triton.jit
    def _talking_accum_kv(
        Q_ptr, dO_ptr, S_cta_ptr, dP_cta_ptr, dK_f32_ptr, dV_f32_ptr,
        batch_idx, offs_k, offs_q, k_valid, q_valid,
        N_q, N_k, H_kv,
        H_Q: tl.constexpr, D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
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
                    dk_cur = dk_cur + tl.dot(ds_h.to(q_tile.dtype), q_tile, input_precision = 'ieee')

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
            bias_sb, bias_sh, bias_sq,
            False, HAS_BIAS, HAS_SOFTCLAMP
        )

        valid = h_valid[:, None] & base_valid[None, :]
        if HAS_FULL_MASK:
            fm_offs = _strided_offset(batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :], mask_sb, mask_sh, mask_sq)
            valid = valid & (tl.load(Mask_ptr + fm_offs, mask = in_hqk, other = 0) != 0)

        return s_log2, sec2, base_valid, valid

    @triton.jit
    def _talking_post_bwd(
        s_raw, prob, da_hat, h_base_valid,
        w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
        dropout_p, inv_keep_prob,
        HAS_DROPOUT: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
    ):
        da_hat = tl.where(h_base_valid, da_hat, 0.0)

        if HAS_DROPOUT:
            keep = _dropout_keep(head_seeds, gq_e[None, :], gk_e[None, :], N_k, dropout_p)
            p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
        else:
            p_drop = prob

        if HAS_POST:
            a_tilde = tl.dot(w_post, p_drop, input_precision = 'ieee')
        else:
            a_tilde = p_drop

        if HAS_PRE_SCALE_POST:
            gate = tl.dot(w_ps, s_raw, input_precision = 'ieee')
            a_hat = tl.where(h_base_valid, a_tilde * gate, 0.0)
            da_tilde = tl.where(h_base_valid, da_hat * gate, 0.0)
            dg = tl.where(h_base_valid, da_hat * a_tilde, 0.0)
        else:
            a_hat = tl.where(h_base_valid, a_tilde, 0.0)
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
        s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr,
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
    ):
        s_raw = tl.load(s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
        da_hat = tl.load(dp_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
        s_log2, sec2, base_valid, valid = _talking_eval_logits(
            s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
            N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
            Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
            HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
        )

        stat_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + gq_e[None, :]
        stat_mask = h_valid[:, None] & (gq_e[None, :] < N_q)
        lse = tl.load(L_ptr + stat_offs, mask = stat_mask, other = float('inf'))
        delta = tl.load(D_ptr + stat_offs, mask = stat_mask, other = 0.0)
        prob = tl.where(valid, tl.exp2(s_log2 - lse), 0.0)
        h_base_valid = h_valid[:, None] & base_valid[None, :]

        _, a_hat, _, dg, da = _talking_post_bwd(
            s_raw, prob, da_hat, h_base_valid,
            w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
            dropout_p, inv_keep_prob,
            HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
        )

        d_st = tl.where(valid, prob * (da - delta) * sec2, 0.0)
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
        W_pre_ptr, Mask_ptr, Bias_ptr, Sink_ptr,
        RunMax_buf_ptr, RunSum_buf_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_QK_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr,
        HAS_SINK: tl.constexpr, SINK_PER_QUERY: tl.constexpr,
        HAS_PRE: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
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

        if HAS_SINK:
            if SINK_PER_QUERY:
                sink_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + offs_m[None, :]
                sink_v = tl.load(Sink_ptr + sink_offs, mask = h_valid[:, None] & m_valid[None, :], other = 0.0)
            else:
                sink_v = tl.load(Sink_ptr + offs_h, mask = h_valid, other = 0.0)[:, None]
            init_max = tl.where(h_valid[:, None] & m_valid[None, :], sink_v * LOG2E_C, -float('inf'))
            init_sum = tl.where(h_valid[:, None] & m_valid[None, :], 1.0, 0.0)
        else:
            init_max = tl.full([H_PAD, BO], -float('inf'), dtype = tl.float32)
            init_sum = tl.zeros([H_PAD, BO], dtype = tl.float32)

        if NUM_R_BLKS == 1:
            run_max, run_sum = init_max, init_sum
        else:
            offs_bo = tl.arange(0, BO)
            tl.store(rm_cta + offs_h[:, None] * BO + offs_bo[None, :], init_max)
            tl.store(rs_cta + offs_h[:, None] * BO + offs_bo[None, :], init_sum)

        causal_offset = N_k - N_q
        k_lo, k_hi = _k_bounds(q_start, BO, BI, N_q, N_k, window_size, HAS_CAUSAL, HAS_WINDOW)

        for k_start in range(k_lo, k_hi, BI):
            offs_n = k_start + tl.arange(0, BI)
            _talking_fill_scores(
                Q_ptr, K_ptr, s_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, offs_n < N_k,
                N_q, N_k, H_kv, scale, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )

            for r_blk in range(NUM_R_BLKS):
                r_off = r_blk * R_CHUNK
                offs_r = r_off + tl.arange(0, R_CHUNK)
                offs_e = r_off * BI + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = tl.load(s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
                s_log2, _, _, valid = _talking_eval_logits(
                    s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
                )

                val_3d = tl.reshape(tl.where(valid, s_log2, -float('inf')), (H_PAD, R_CHUNK, BI))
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
        W_pre_ptr, W_post_ptr, W_ps_ptr, Mask_ptr, Bias_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr,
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
                Q_ptr, K_ptr, s_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = tl.load(s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
                s_log2, _, base_valid, valid = _talking_eval_logits(
                    s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
                )

                lse_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + gq_e[None, :]
                lse = tl.load(L_ptr + lse_offs, mask = h_valid[:, None] & (gq_e[None, :] < N_q), other = float('inf'))
                prob = tl.where(valid, tl.exp2(s_log2 - lse), 0.0)

                if HAS_DROPOUT:
                    keep = _dropout_keep(head_seeds, gq_e[None, :], gk_e[None, :], N_k, dropout_p)
                    p_drop = tl.where(keep, prob * inv_keep_prob, 0.0)
                else:
                    p_drop = prob

                if HAS_POST:
                    a_tilde = tl.dot(w_post, p_drop, input_precision = 'ieee')
                else:
                    a_tilde = p_drop

                if HAS_PRE_SCALE_POST:
                    a_hat = a_tilde * tl.dot(w_ps, s_raw, input_precision = 'ieee')
                else:
                    a_hat = a_tilde

                a_hat = tl.where(h_valid[:, None] & base_valid[None, :], a_hat, 0.0)
                tl.store(s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], a_hat, mask = h_valid[:, None])

            _talking_accum_q(
                V_ptr, s_cta_ptr, O_f32_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, H_Q, D_V, D_V_PAD, BO, BI, GQA_MOD_LAYOUT
            )

    @triton.jit
    def _talking_bwd_delta_dw_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        dW_post_partials_ptr, dW_ps_partials_ptr,
        Mask_ptr, Bias_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr,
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
                Q_ptr, K_ptr, s_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )
            _talking_fill_scores(
                dO_ptr, V_ptr, dp_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, 1.0, H_Q, D_V, D_V_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )

            for r_blk in range(NUM_R_BLKS):
                r_off = r_blk * R_CHUNK
                offs_r = r_off + tl.arange(0, R_CHUNK)
                offs_e = r_off * BI + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw = tl.load(s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
                da_hat = tl.load(dp_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], mask = h_valid[:, None], other = 0.0)
                s_log2, _, base_valid, valid = _talking_eval_logits(
                    s_raw, w_pre, batch_idx, offs_h, h_valid, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    Mask_ptr, Bias_ptr, mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK, HAS_BIAS, HAS_SOFTCLAMP, HAS_PRE
                )

                lse_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + gq_e[None, :]
                lse = tl.load(L_ptr + lse_offs, mask = h_valid[:, None] & (gq_e[None, :] < N_q), other = float('inf'))
                prob = tl.where(valid, tl.exp2(s_log2 - lse), 0.0)

                p_drop, _, da_tilde, dg, da = _talking_post_bwd(
                    s_raw, prob, da_hat, h_valid[:, None] & base_valid[None, :],
                    w_post, w_ps, head_seeds, gq_e, gk_e, N_k,
                    dropout_p, inv_keep_prob,
                    HAS_DROPOUT, HAS_POST, HAS_PRE_SCALE_POST
                )

                if HAS_PRE_SCALE_POST:
                    dw_ps_acc = dw_ps_acc + tl.dot(dg, tl.trans(s_raw), input_precision = 'ieee')
                if HAS_POST:
                    dw_post_acc = dw_post_acc + tl.dot(da_tilde, tl.trans(p_drop), input_precision = 'ieee')

                contrib = tl.sum(tl.reshape(prob * da, (H_PAD, R_CHUNK, BI)), axis = 2)
                if NUM_R_BLKS == 1:
                    delta_acc = delta_acc + contrib
                else:
                    d_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + (q_start + offs_r[None, :])
                    d_mask = h_valid[:, None] & ((q_start + offs_r[None, :]) < N_q)
                    tl.store(D_ptr + d_offs, tl.load(D_ptr + d_offs, mask = d_mask, other = 0.0) + contrib, mask = d_mask)

        if NUM_R_BLKS == 1:
            d_offs = (batch_idx * H_Q + offs_h[:, None]).to(tl.int64) * N_q + offs_m[None, :]
            tl.store(D_ptr + d_offs, delta_acc, mask = h_valid[:, None] & m_valid[None, :])
        if HAS_POST:
            tl.store(dW_post_partials_ptr + cta_id * H_PAD * H_PAD + offs_h[:, None] * H_PAD + offs_h[None, :], dw_post_acc)
        if HAS_PRE_SCALE_POST:
            tl.store(dW_ps_partials_ptr + cta_id * H_PAD * H_PAD + offs_h[:, None] * H_PAD + offs_h[None, :], dw_ps_acc)

    @triton.jit
    def _talking_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dQ_f32_ptr, dBias_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        dW_pre_partials_ptr,
        Mask_ptr, Bias_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_BIAS_GRAD: tl.constexpr, BIAS_IS_BROADCAST: tl.constexpr,
        HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        DO_DQ: tl.constexpr, GQA_MOD_LAYOUT: tl.constexpr,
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
                Q_ptr, K_ptr, s_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, scale, H_Q, D_QK, D_QK_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )
            _talking_fill_scores(
                dO_ptr, V_ptr, dp_cta_ptr,
                batch_idx, offs_m, offs_n, m_valid, n_valid,
                N_q, N_k, H_kv, 1.0, H_Q, D_V, D_V_PAD, BO, BI, True, GQA_MOD_LAYOUT
            )

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gq_e = q_start + (offs_e // BI)
                gk_e = k_start + (offs_e % BI)

                s_raw, _, d_st, ds_total, h_base_valid, valid = _talking_bwd_grad_tile(
                    s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr,
                    w_pre, w_post, w_ps,
                    batch_idx, offs_h, h_valid, offs_e, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    head_seeds, dropout_p, inv_keep_prob,
                    H_Q, H_PAD, ELEMS, TILE_E,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK,
                    HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, HAS_PRE, HAS_POST, HAS_PRE_SCALE_POST
                )

                if HAS_BIAS_GRAD:
                    in_hqk = h_valid[:, None] & (gq_e[None, :] < N_q) & (gk_e[None, :] < N_k)
                    _store_dbias(
                        dBias_ptr, d_st, batch_idx, offs_h[:, None], gq_e[None, :], gk_e[None, :],
                        valid, in_hqk, bias_sb, bias_sh, bias_sq, BIAS_IS_BROADCAST
                    )

                if HAS_PRE:
                    dw_pre_acc = dw_pre_acc + tl.dot(d_st, tl.trans(s_raw), input_precision = 'ieee')

                if DO_DQ:
                    tl.store(
                        s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :],
                        tl.where(h_base_valid, ds_total * scale, 0.0),
                        mask = h_valid[:, None]
                    )

            if DO_DQ:
                _talking_accum_q(
                    K_ptr, s_cta_ptr, dQ_f32_ptr,
                    batch_idx, offs_m, offs_n, m_valid, n_valid,
                    N_q, N_k, H_kv, H_Q, D_QK, D_QK_PAD, BO, BI, GQA_MOD_LAYOUT
                )

        if HAS_PRE:
            tl.store(dW_pre_partials_ptr + cta_id * H_PAD * H_PAD + offs_h[:, None] * H_PAD + offs_h[None, :], dw_pre_acc)

    @triton.jit
    def _talking_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
        dK_f32_ptr, dV_f32_ptr,
        S_buf_ptr, dP_buf_ptr,
        W_pre_ptr, W_post_ptr, W_ps_ptr,
        Mask_ptr, Bias_ptr,
        N_q, N_k, H_kv,
        scale, softclamp, inv_softclamp, window_size,
        mask_sb, mask_sh, mask_sq,
        bias_sb, bias_sh, bias_sq,
        dropout_p, inv_keep_prob, rng_seed,
        H_Q: tl.constexpr, H_PAD: tl.constexpr,
        D_QK: tl.constexpr, D_V: tl.constexpr,
        D_QK_PAD: tl.constexpr, D_V_PAD: tl.constexpr,
        BO: tl.constexpr, BI: tl.constexpr, R_CHUNK: tl.constexpr,
        HAS_CAUSAL: tl.constexpr, HAS_WINDOW: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr, HAS_FULL_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_SOFTCLAMP: tl.constexpr, HAS_DROPOUT: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_PRE_SCALE_POST: tl.constexpr,
        DO_DK: tl.constexpr, DO_DV: tl.constexpr,
        GQA_MOD_LAYOUT: tl.constexpr,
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
                K_ptr, Q_ptr, s_cta_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_k, N_q, H_kv, scale, H_Q, D_QK, D_QK_PAD, BO, BI, False, GQA_MOD_LAYOUT
            )
            _talking_fill_scores(
                V_ptr, dO_ptr, dp_cta_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_k, N_q, H_kv, 1.0, H_Q, D_V, D_V_PAD, BO, BI, False, GQA_MOD_LAYOUT
            )

            for r_blk in range(NUM_R_BLKS):
                offs_e = r_blk * TILE_E + tl.arange(0, TILE_E)
                gk_e = k_start + (offs_e // BI)
                gq_e = q_start + (offs_e % BI)

                _, a_hat, _, ds_total, h_base_valid, _ = _talking_bwd_grad_tile(
                    s_cta_ptr, dp_cta_ptr, L_ptr, D_ptr, Mask_ptr, Bias_ptr,
                    w_pre, w_post, w_ps,
                    batch_idx, offs_h, h_valid, offs_e, gq_e, gk_e,
                    N_q, N_k, causal_offset, window_size, softclamp, inv_softclamp,
                    mask_sb, mask_sh, mask_sq, bias_sb, bias_sh, bias_sq,
                    head_seeds, dropout_p, inv_keep_prob,
                    H_Q, H_PAD, ELEMS, TILE_E,
                    HAS_CAUSAL, HAS_WINDOW, HAS_KEY_MASK, HAS_FULL_MASK,
                    HAS_BIAS, HAS_SOFTCLAMP, HAS_DROPOUT, HAS_PRE, HAS_POST, HAS_PRE_SCALE_POST
                )

                if DO_DV:
                    tl.store(dp_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :], a_hat, mask = h_valid[:, None])
                if DO_DK:
                    tl.store(
                        s_cta_ptr + offs_h[:, None] * ELEMS + offs_e[None, :],
                        tl.where(h_base_valid, ds_total * scale, 0.0),
                        mask = h_valid[:, None]
                    )

            _talking_accum_kv(
                Q_ptr, dO_ptr, s_cta_ptr, dp_cta_ptr, dK_f32_ptr, dV_f32_ptr,
                batch_idx, offs_k, offs_q, k_valid_row, q_valid,
                N_q, N_k, H_kv, H_Q, D_QK, D_V, D_QK_PAD, D_V_PAD, BO, BI,
                DO_DK, DO_DV, GQA_MOD_LAYOUT
            )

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
                if not UPPER:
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

    @triton.jit
    def _lucid_bwd_dk_sweep(
        K_rn_ptr, ColV_ptr, Beta_ptr, Mask_ptr,
        row_v, k_i, beta_i, offs_r, r_valid,
        head_off, mask_base, col_lo, col_hi, chunk_end,
        scale_log2, diag_shift_log2,
        D_K: tl.constexpr, D_V: tl.constexpr,
        DK_PAD: tl.constexpr, DV_PAD: tl.constexpr, BT: tl.constexpr,
        UPPER: tl.constexpr, HAS_BETA: tl.constexpr, HAS_KEY_MASK: tl.constexpr,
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

            if HAS_BETA:
                if UPPER:
                    beta_c = tl.load(Beta_ptr + head_off + offs_c, mask = c_in, other = 1.0).to(tl.float32)
                    w = dp_exp * beta_c[None, :]
                else:
                    dbeta_acc = dbeta_acc + tl.sum(dp_exp, axis = 1)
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
        inv_rms_i = tl.load(InvRms_ptr + head_off + offs_r, mask = r_in, other = 0.0)
        dv_i = _load_tile(dV_tilde_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)
        y_i = _load_tile(Y_f32_ptr, head_off, offs_r, r_in, offs_dv, D_V)

        if HAS_BETA:
            beta_i = tl.load(Beta_ptr + head_off + offs_r, mask = r_in, other = 1.0).to(tl.float32)
        else:
            beta_i = tl.full([BT], 1.0, dtype = tl.float32)

        dk_lo, dbeta_acc = _lucid_bwd_dk_sweep(
            K_rn_ptr, Y_f32_ptr, Beta_ptr, Mask_ptr,
            dv_i, k_i, beta_i, offs_r, r_valid,
            head_off, mask_base, chunk_start, row_start + 1, chunk_end,
            scale_log2, diag_shift_log2, D_K, D_V, DK_PAD, DV_PAD, BT,
            False, HAS_BETA, HAS_KEY_MASK
        )
        dk_hi, _ = _lucid_bwd_dk_sweep(
            K_rn_ptr, dV_tilde_f32_ptr, Beta_ptr, Mask_ptr,
            y_i, k_i, beta_i, offs_r, r_valid,
            head_off, mask_base, row_start, chunk_end, chunk_end,
            scale_log2, diag_shift_log2, D_K, D_V, DK_PAD, DV_PAD, BT,
            True, HAS_BETA, HAS_KEY_MASK
        )

        # rmsnorm vjp

        g_rn = (dk_lo + dk_hi) * scale
        dot_uk = tl.sum(g_rn * k_i, axis = 1) / D_K
        dk_out = inv_rms_i[:, None] * (g_rn - dot_uk[:, None] * k_i)

        _store_tile(dK_out_ptr, head_off, offs_r, r_in, offs_dk, dk_out.to(dK_out_ptr.dtype.element_ty), D_K)
        if HAS_BETA:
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

def select_flash_tiles(dim_qk_pad: int, dim_v_pad: int, dtype: torch.dtype) -> tuple[int, int, int, int]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    if dim_max <= 64 and dtype != torch.float32:
        return 64, 64, 4, 2
    if dim_max <= 128:
        return (64, 32, 4, 2) if dtype != torch.float32 else (32, 32, 4, 2)
    return (32, 32, 4, 2) if dtype != torch.float32 else (16, 16, 4, 1)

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
        num_warps = 4, num_stages = 1
    )

# flash autograd & launchers

def launch_flash_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_logits: Tensor | None,
    config: FlashConfig, rng_seed: int
):
    q, k, v = (t.contiguous() for t in (q, k, v))
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

    sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)
    dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
    block_m, block_n, num_warps, num_stages = select_flash_tiles(dim_qk_pad, dim_v_pad, q.dtype)

    out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)
    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
    dummy_u8, dummy_f32 = dummy_buffers(q.device)

    _flash_fwd_kernel[(ceil_div(q_len, block_m), heads, batch)](
        q, k, v, out, lse,
        default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(sink_f32, dummy_f32),
        q_len, k_len, heads, kv_heads, *config.runtime_args(rng_seed),
        D_QK = dim_qk, D_V = dim_v, D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
        BLOCK_M = block_m, BLOCK_N = block_n,
        HAS_SINK = exists(sink_f32), SINK_PER_QUERY = sink_per_query,
        **config.kernel_flags(exists(mask_u8), exists(bias_f32)),
        num_warps = num_warps, num_stages = num_stages
    )

    return q, k, v, out, lse, sink_f32, sink_per_query

class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, attn_bias, sink_logits, mask_u8, bias_f32, config: FlashConfig):
        rng_seed = sample_rng_seed(config.dropout_p)
        q, k, v, out, lse, sink_f32, sink_per_query = launch_flash_forward(
            q, k, v, mask_u8, bias_f32, sink_logits, config, rng_seed
        )

        ctx.save_for_backward(q, k, v, out, lse, mask_u8, bias_f32, sink_f32)
        ctx.meta = SavedFlashMeta(
            config = config,
            rng_seed = rng_seed,
            sink_per_query = sink_per_query,
            sink_dtype = sink_logits.dtype if exists(sink_logits) else None
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, mask_u8, bias_f32, sink_f32 = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        config = meta.config

        grad_out = grad_out.contiguous().to(q.dtype)
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        dim_qk_pad, dim_v_pad = next_pow2_ge16(dim_qk), next_pow2_ge16(dim_v)
        block_m, block_n, num_warps, num_stages = select_flash_tiles(dim_qk_pad, dim_v_pad, q.dtype)
        block_m, block_n = min(block_m, 32), min(block_n, 32)
        bwd_stages = 1 if max(dim_qk_pad, dim_v_pad) > 128 else num_stages

        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        mask_buf, bias_buf = default(mask_u8, dummy_u8), default(bias_f32, dummy_f32)

        delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        _flash_bwd_delta_kernel[(ceil_div(q_len, 32), heads, batch)](
            out, grad_out, delta_vec, q_len, heads,
            D_V = dim_v, D_V_PAD = dim_v_pad, BLOCK_M = 32, num_warps = 4
        )

        need_q, need_k, need_v, need_bias_in, need_sink_in = ctx.needs_input_grad[:5]
        need_bias = exists(bias_f32) and need_bias_in
        need_sink = exists(sink_f32) and need_sink_in

        runtime = config.runtime_args(meta.rng_seed)
        shared_kw = dict(
            D_QK = dim_qk, D_V = dim_v, D_QK_PAD = dim_qk_pad, D_V_PAD = dim_v_pad,
            BLOCK_M = block_m, BLOCK_N = block_n,
            **config.kernel_flags(exists(mask_u8), exists(bias_f32)),
            num_warps = num_warps, num_stages = bwd_stages
        )
        grad_q = grad_k = grad_v = grad_bias = grad_sink = None

        if need_q or need_bias:
            grad_q_buf = torch.empty_like(q) if need_q else dummy_f32
            grad_bias_f32 = torch.zeros_like(bias_f32) if need_bias else dummy_f32

            _flash_bwd_dq_kernel[(ceil_div(q_len, block_m), heads, batch)](
                q, k, v, grad_out, lse, delta_vec, grad_q_buf, grad_bias_f32, mask_buf, bias_buf,
                q_len, k_len, heads, kv_heads, *runtime,
                HAS_BIAS_GRAD = need_bias, BIAS_IS_BROADCAST = config.bias_is_broadcast, DO_DQ = need_q,
                **shared_kw
            )

            grad_q = grad_q_buf if need_q else None
            grad_bias = restore_grad(grad_bias_f32, config.bias_meta) if need_bias else None

        if need_k or need_v:
            dk_buf = torch.empty_like(k) if need_k else dummy_f32
            dv_buf = torch.empty_like(v) if need_v else dummy_f32

            _flash_bwd_dkv_kernel[(ceil_div(k_len, block_n), kv_heads, batch)](
                q, k, v, grad_out, lse, delta_vec, dk_buf, dv_buf, mask_buf, bias_buf,
                q_len, k_len, heads, kv_heads, *runtime,
                DO_DK = need_k, DO_DV = need_v,
                **shared_kw
            )

            grad_k = dk_buf if need_k else None
            grad_v = dv_buf if need_v else None

        if need_sink:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, heads, meta.sink_per_query, meta.sink_dtype)

        return grad_q, grad_k, grad_v, grad_bias, grad_sink, None, None, None

# talking heads autograd & launchers

def launch_talking_heads_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, bias_f32: Tensor | None, sink_logits: Tensor | None,
    pre_talking_heads: Tensor | None, post_talking_heads: Tensor | None, pre_scale_post_talking_heads: Tensor | None,
    config: FlashConfig, rng_seed: int
):
    q, k, v = (t.contiguous() for t in (q, k, v))
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
    assert 1 <= heads <= 64, f'triton_flash_attention with talking heads supports heads <= 64, got {heads}'

    h_pad, bo, bi, r_chunk = select_talking_tiles(heads)
    sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)
    pre_w, post_w, ps_w = (
        normalize_talking_heads(w, heads, h_pad, q.device)
        for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)
    )

    num_q_blocks = ceil_div(q_len, bo)
    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
    out_f32 = torch.zeros((batch, heads, q_len, dim_v), dtype = torch.float32, device = q.device)
    s_buf = torch.empty((batch * num_q_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)
    dummy_u8, dummy_f32 = dummy_buffers(q.device)

    need_stat_buf = (bo // r_chunk) > 1
    run_max_buf = torch.empty((batch * num_q_blocks, h_pad, bo), dtype = torch.float32, device = q.device) if need_stat_buf else dummy_f32
    run_sum_buf = torch.empty((batch * num_q_blocks, h_pad, bo), dtype = torch.float32, device = q.device) if need_stat_buf else dummy_f32
    grid = (num_q_blocks, batch)

    _talking_fwd_lse_kernel[grid](
        q, k, lse, s_buf,
        default(pre_w, dummy_f32), default(mask_u8, dummy_u8), default(bias_f32, dummy_f32), default(sink_f32, dummy_f32),
        run_max_buf, run_sum_buf,
        q_len, k_len, kv_heads, *config.runtime_args(rng_seed, include_dropout = False),
        H_Q = heads, H_PAD = h_pad, D_QK = dim_qk, D_QK_PAD = next_pow2_ge16(dim_qk),
        BO = bo, BI = bi, R_CHUNK = r_chunk,
        HAS_SINK = exists(sink_f32), SINK_PER_QUERY = sink_per_query, HAS_PRE = exists(pre_w),
        **config.kernel_flags(exists(mask_u8), exists(bias_f32), include_dropout = False),
        num_warps = 4, num_stages = 1
    )

    _talking_fwd_out_kernel[grid](
        q, k, v, lse, out_f32, s_buf,
        default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32),
        default(mask_u8, dummy_u8), default(bias_f32, dummy_f32),
        q_len, k_len, kv_heads, *config.runtime_args(rng_seed),
        **talking_kernel_kwargs(heads, h_pad, dim_qk, dim_v, bo, bi, r_chunk, exists(pre_w), exists(post_w), exists(ps_w), config, exists(mask_u8), exists(bias_f32))
    )

    return q, k, v, cast_dtype(out_f32, q.dtype), lse, sink_f32, sink_per_query, pre_w, post_w, ps_w

class TritonTalkingHeadsFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v,
        attn_bias, sink_logits,
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
        mask_u8, bias_f32, config: FlashConfig
    ):
        rng_seed = sample_rng_seed(config.dropout_p)
        q, k, v, out, lse, sink_f32, sink_per_query, pre_w, post_w, ps_w = launch_talking_heads_forward(
            q, k, v, mask_u8, bias_f32, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            config, rng_seed
        )

        ctx.save_for_backward(q, k, v, out, lse, mask_u8, bias_f32, sink_f32, pre_w, post_w, ps_w)
        ctx.meta = SavedFlashMeta(
            config = config,
            rng_seed = rng_seed,
            sink_per_query = sink_per_query,
            sink_dtype = sink_logits.dtype if exists(sink_logits) else None,
            pre_meta = tensor_meta(pre_talking_heads),
            post_meta = tensor_meta(post_talking_heads),
            ps_meta = tensor_meta(pre_scale_post_talking_heads)
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, mask_u8, bias_f32, sink_f32, pre_w, post_w, ps_w = ctx.saved_tensors
        meta: SavedFlashMeta = ctx.meta
        config = meta.config

        grad_out = grad_out.contiguous().to(q.dtype)
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        h_pad, bo, bi, r_chunk = select_talking_tiles(heads)
        num_q_blocks, num_k_blocks = ceil_div(q_len, bo), ceil_div(k_len, bo)

        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        mask_buf, bias_buf = default(mask_u8, dummy_u8), default(bias_f32, dummy_f32)
        weights = (default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32))
        has_pre, has_post, has_ps = exists(pre_w), exists(post_w), exists(ps_w)

        runtime = config.runtime_args(meta.rng_seed)
        shared_kw = talking_kernel_kwargs(
            heads, h_pad, dim_qk, dim_v, bo, bi, r_chunk,
            has_pre, has_post, has_ps, config, exists(mask_u8), exists(bias_f32)
        )

        need_q, need_k, need_v, need_bias_in, need_sink_in, need_pre_in, need_post_in, need_ps_in = ctx.needs_input_grad[:8]
        need_bias = exists(bias_f32) and need_bias_in
        need_sink = exists(sink_f32) and need_sink_in
        need_pre, need_post, need_ps = has_pre and need_pre_in, has_post and need_post_in, has_ps and need_ps_in

        grad_q = grad_k = grad_v = grad_bias = grad_sink = grad_pre = grad_post = grad_ps = None

        max_blocks = max(num_q_blocks, num_k_blocks)
        s_buf = torch.empty((batch * max_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)
        dp_buf = torch.empty((batch * max_blocks, h_pad, bo * bi), dtype = torch.float32, device = q.device)

        if has_post or has_ps:
            delta_vec = torch.zeros((batch, heads, q_len), dtype = torch.float32, device = q.device)
            post_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if has_post else dummy_f32
            ps_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if has_ps else dummy_f32

            _talking_bwd_delta_dw_kernel[(num_q_blocks, batch)](
                q, k, v, grad_out, lse, delta_vec, s_buf, dp_buf, *weights, post_partials, ps_partials, mask_buf, bias_buf,
                q_len, k_len, kv_heads, *runtime, **shared_kw
            )

            grad_post = reduce_talking_heads_grad(post_partials, heads, meta.post_meta) if need_post else None
            grad_ps = reduce_talking_heads_grad(ps_partials, heads, meta.ps_meta) if need_ps else None
        else:
            delta_vec = (out.float() * grad_out.float()).sum(dim = -1).contiguous()

        if need_q or need_pre or need_bias:
            dq_f32 = torch.zeros((batch, heads, q_len, dim_qk), dtype = torch.float32, device = q.device) if need_q else dummy_f32
            pre_partials = torch.empty((batch * num_q_blocks, h_pad, h_pad), dtype = torch.float32, device = q.device) if has_pre else dummy_f32
            grad_bias_f32 = torch.zeros_like(bias_f32) if need_bias else dummy_f32

            _talking_bwd_dq_kernel[(num_q_blocks, batch)](
                q, k, v, grad_out, lse, delta_vec, dq_f32, grad_bias_f32, s_buf, dp_buf, *weights, pre_partials, mask_buf, bias_buf,
                q_len, k_len, kv_heads, *runtime,
                HAS_BIAS_GRAD = need_bias, BIAS_IS_BROADCAST = config.bias_is_broadcast, DO_DQ = need_q, **shared_kw
            )

            grad_q = cast_dtype(dq_f32, q.dtype) if need_q else None
            grad_pre = reduce_talking_heads_grad(pre_partials, heads, meta.pre_meta) if need_pre else None
            grad_bias = restore_grad(grad_bias_f32, config.bias_meta) if need_bias else None

        if need_k or need_v:
            dk_f32 = torch.zeros((batch, kv_heads, k_len, dim_qk), dtype = torch.float32, device = q.device) if need_k else dummy_f32
            dv_f32 = torch.zeros((batch, kv_heads, k_len, dim_v), dtype = torch.float32, device = q.device) if need_v else dummy_f32

            _talking_bwd_dkv_kernel[(num_k_blocks, batch)](
                q, k, v, grad_out, lse, delta_vec, dk_f32, dv_f32, s_buf, dp_buf, *weights, mask_buf, bias_buf,
                q_len, k_len, kv_heads, *runtime,
                DO_DK = need_k, DO_DV = need_v, **shared_kw
            )

            grad_k = cast_dtype(dk_f32, k.dtype) if need_k else None
            grad_v = cast_dtype(dv_f32, v.dtype) if need_v else None

        if need_sink:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, heads, meta.sink_per_query, meta.sink_dtype)

        return grad_q, grad_k, grad_v, grad_bias, grad_sink, grad_pre, grad_post, grad_ps, None, None, None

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
    pre_scale_post_talking_heads: Tensor | None = None
) -> Tensor:
    assert_triton_flash_available()
    assert is_valid_triton_device(q.device) and k.device == q.device == v.device, (
        f'triton_flash_attention expects matching CUDA/XPU (or CPU with TRITON_INTERPRET=1) tensors, got {(q.device, k.device, v.device)}'
    )
    assert q.dtype in SUPPORTED_DTYPES and k.dtype == q.dtype == v.dtype, f'unsupported or mismatched dtypes {(q.dtype, k.dtype, v.dtype)}'
    assert 0. <= dropout_p < 1., f'dropout_p must be in [0, 1), got {dropout_p}'

    if is_shape(k, 'b n d'):
        k, v = tuple(rearrange(t, 'b n d -> b 1 n d') for t in (k, v))

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, _ = shape(k, 'b hkv n d', b = batch, d = dim_qk)
    dim_v = size(v, 'b hkv n [d]', b = batch, hkv = kv_heads, n = k_len)

    shape(q, 'b (g hkv) n d', hkv = kv_heads)
    assert 1 <= dim_qk <= 256 and 1 <= dim_v <= 256

    if q_len == 0 or k_len == 0:
        return torch.zeros((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)

    window = int(default(window_size, 0))
    mask_u8, is_full_mask, mask_strides, row_alive = normalize_flash_mask(
        key_mask, attn_mask, batch, heads, q_len, k_len, q.device, causal = causal, window_size = window
    )
    bias_f32, bias_strides, bias_is_broadcast, bias_meta = normalize_attn_bias(
        attn_bias, batch, heads, q_len, k_len, q.device
    )

    config = FlashConfig(
        is_full_mask = is_full_mask,
        mask_strides = mask_strides,
        bias_strides = bias_strides,
        bias_is_broadcast = bias_is_broadcast,
        bias_meta = bias_meta,
        causal = causal,
        scale = float(default(scale, dim_qk ** -0.5)),
        dropout_p = float(dropout_p),
        softclamp_value = float(default(softclamp_value, 0.)),
        window_size = window,
        gqa_mod_layout = gqa_mod_layout
    )

    if any(exists(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)):
        if not needs_autograd(q, k, v, attn_bias, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads):
            out = launch_talking_heads_forward(
                q, k, v, mask_u8, bias_f32, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
                config, sample_rng_seed(config.dropout_p)
            )[3]
        else:
            out = TritonTalkingHeadsFlashAttention.apply(
                q, k, v, attn_bias, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
                mask_u8, bias_f32, config
            )

        if exists(row_alive) and (exists(post_talking_heads) or exists(pre_scale_post_talking_heads)):
            out = out * row_alive

        return out

    if not needs_autograd(q, k, v, attn_bias, sink_logits):
        return launch_flash_forward(
            q, k, v, mask_u8, bias_f32, sink_logits, config, sample_rng_seed(config.dropout_p)
        )[3]

    return TritonFlashAttention.apply(q, k, v, attn_bias, sink_logits, mask_u8, bias_f32, config)

# lucid autograd & launchers

def launch_lucid_precond_forward(
    k: Tensor, v: Tensor, beta: Tensor | None, key_mask: Tensor | None,
    scale: float, chunk_size: int | None, eps: float
):
    k, v = k.contiguous(), v.contiguous()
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

class TritonLucidPrecondition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, beta, key_mask, scale, chunk_size, eps):
        k_norm, inv_rms, precond_f32, v_contig, beta_buf, key_mask_u8, chunk_len = launch_lucid_precond_forward(
            k, v, beta, key_mask, scale, chunk_size, eps
        )
        has_beta = exists(beta)
        ctx.save_for_backward(k_norm, inv_rms, precond_f32, v_contig if has_beta else None, beta_buf, key_mask_u8)
        ctx.meta = (float(scale), chunk_len, has_beta, v.dtype, beta.dtype if has_beta else k.dtype)
        return cast_dtype(precond_f32, v.dtype)

    @staticmethod
    def backward(ctx, grad_precond):
        k_norm, inv_rms, precond_f32, v_saved, beta_buf, key_mask_u8 = ctx.saved_tensors
        scale, chunk_len, has_beta, v_dtype, beta_dtype = ctx.meta

        grad_precond = grad_precond.contiguous().to(v_dtype)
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

        need_k, need_v, need_beta_in = ctx.needs_input_grad[:3]
        need_beta = has_beta and need_beta_in
        grad_v_out = (
            cast_dtype(grad_v_tilde_f32 * rearrange(beta_buf, 'b h n -> b h n 1') if has_beta else grad_v_tilde_f32, v_dtype)
            if need_v else None
        )

        if not (need_k or need_beta):
            return None, grad_v_out, None, None, None, None, None

        grad_k_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = precond_f32.device)
        grad_beta_buf = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = precond_f32.device) if has_beta else dummy_f32
        blocks_per_chunk = ceil_div(chunk_len, bt)

        _lucid_bwd_dk_kernel[(ceil_div(seq_len, chunk_len) * blocks_per_chunk, kv_heads, batch)](
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, mask_buf,
            grad_k_buf, grad_beta_buf,
            seq_len, kv_heads, chunk_len, blocks_per_chunk,
            scale, scale_log2, diag_shift_log2,
            D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad, BT = bt,
            HAS_BETA = has_beta, HAS_KEY_MASK = exists(key_mask_u8),
            num_warps = 4, num_stages = 1
        )

        grad_beta_out = (grad_beta_buf + (grad_v_tilde_f32 * v_saved.float()).sum(dim = -1)).to(beta_dtype) if need_beta else None
        return (grad_k_buf if need_k else None), grad_v_out, grad_beta_out, None, None, None, None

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

    _, _, seq_len, dim_k = shape(k, 'b h n d')
    if seq_len == 0:
        return torch.zeros_like(v)

    scale = float(default(scale, dim_k ** -0.5))
    if not needs_autograd(k, v, beta):
        return cast_dtype(launch_lucid_precond_forward(k, v, beta, key_mask, scale, chunk_size, eps)[2], v.dtype)

    return TritonLucidPrecondition.apply(k, v, beta, key_mask, scale, chunk_size, float(eps))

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
    eps: float = 1e-6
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
        pre_scale_post_talking_heads = pre_scale_post_talking_heads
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
    num_splits: int | None = None
) -> tuple[Tensor, Tensor]:
    assert_triton_flash_available()
    assert is_valid_triton_device(q_new.device)
    assert all(t.device == q_new.device and t.dtype == q_new.dtype for t in (q_new, k_new, v_new, k_past, y_past))
    assert q_new.dtype in SUPPORTED_DTYPES

    q_new, k_new, v_new, k_past, y_past = (t.contiguous() for t in (q_new, k_new, v_new, k_past, y_past))
    batch, heads, _, dim_k = shape(q_new, 'b h 1 d')
    _, kv_heads, past_len, _ = shape(k_past, 'b hkv l d', b = batch, d = dim_k)
    dim_v = size(v_new, 'b hkv 1 [dv]', b = batch, hkv = kv_heads)

    shape(q_new, 'b (g hkv) 1 d', hkv = kv_heads)
    shape(k_new, 'b hkv 1 d', b = batch, hkv = kv_heads, d = dim_k)
    shape(y_past, 'b hkv l dv', b = batch, hkv = kv_heads, l = past_len, dv = dim_v)
    assert 1 <= dim_k <= 256 and 1 <= dim_v <= 256

    has_beta = exists(beta_new)
    if has_beta:
        assert beta_new.device == q_new.device
        assert is_shape(beta_new, 'b hkv 1', b = batch, hkv = kv_heads) or is_shape(beta_new, 'b hkv', b = batch, hkv = kv_heads)

    if past_len == 0:
        y0 = (v_new.float() * beta_new.float().reshape(batch, kv_heads, 1, 1)).to(v_new.dtype) if has_beta else v_new.clone()
        pattern = 'b hkv 1 d -> b (r hkv) 1 d' if gqa_mod_layout else 'b hkv 1 d -> b (hkv r) 1 d'
        return repeat(y0, pattern, r = heads // kv_heads), y0

    assert not exists(chunk_size) or chunk_size > 0
    chunk_start = (past_len // chunk_size) * chunk_size if exists(chunk_size) else 0

    attn_scale_log2 = float(default(scale, dim_k ** -0.5)) * LOG2E
    pscale = float(default(precond_scale, dim_k ** -0.5))
    device = q_new.device
    beta_buf = beta_new.float().contiguous() if has_beta else dummy_buffers(device)[1]
    num_splits = default(num_splits, max(1, min(ceil_div(past_len, 64), ceil_div(32, max(1, batch * kv_heads)), 32)))
    dk_pad, dv_pad = next_pow2_ge16(dim_k), next_pow2_ge16(dim_v)

    precond_partials = torch.empty((batch * kv_heads, num_splits, dim_v), dtype = torch.float32, device = device)
    out_partials = torch.empty((batch * heads, num_splits, dim_v), dtype = torch.float32, device = device)
    max_partials = torch.empty((batch * heads, num_splits), dtype = torch.float32, device = device)
    sum_partials = torch.empty((batch * heads, num_splits), dtype = torch.float32, device = device)
    out = torch.empty((batch, heads, 1, dim_v), dtype = q_new.dtype, device = device)
    y_new_out = torch.empty_like(v_new)

    _lucid_decode_split_kernel[(num_splits, kv_heads, batch)](
        q_new, k_new, k_past, y_past,
        precond_partials, out_partials, max_partials, sum_partials,
        past_len, chunk_start, heads, kv_heads, num_splits,
        attn_scale_log2, pscale * LOG2E, (float(dim_k) * pscale) * LOG2E, float(eps),
        D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad,
        BLOCK_T = 32, GQA_MOD_LAYOUT = gqa_mod_layout, num_warps = 4
    )

    _lucid_decode_reduce_kernel[(kv_heads, batch)](
        q_new, k_new, v_new, beta_buf,
        precond_partials, out_partials, max_partials, sum_partials,
        out, y_new_out, heads, kv_heads, num_splits, attn_scale_log2,
        D_K = dim_k, D_V = dim_v, DK_PAD = dk_pad, DV_PAD = dv_pad,
        HAS_BETA = has_beta, GQA_MOD_LAYOUT = gqa_mod_layout, num_warps = 4
    )

    return out, y_new_out
