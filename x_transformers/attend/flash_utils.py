from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

from einops import rearrange, repeat, einsum
from torch_einops_utils import (
    and_masks,
    pad_left_at_dim,
    pad_right_at_dim_to,
    slice_left_at_dim,
    slice_right_at_dim
)
from torch_einops_utils.shape import shape, size, is_shape, exists, default, divisible_by

# constants

LOG2E = 1.4426950408889634

SCORE_MODE_DOT = 0
SCORE_MODE_EUCLIDEAN = 1
SCORE_MODE_MINKOWSKI = 2
SCORE_MODE_ANTIPODAL_EUCLIDEAN = 3
SCORE_MODE_ANTIPODAL_MINKOWSKI = 4
SCORE_MODE_MINKOWSKI_GEOD = 5

COG_MODE_NONE = 0
COG_MODE_ALL = 1
COG_MODE_PER_HEAD = 2

CogSignedSpec = bool | int | Sequence[bool] | Sequence[int] | set[int] | frozenset[int] | Tensor | None

DIST_MODE_EUCLIDEAN_SQ = 0
DIST_MODE_EUCLIDEAN = 1
DIST_MODE_MINKOWSKI_SIM = 2
DIST_MODE_MINKOWSKI_SQ = 3
DIST_MODE_MINKOWSKI_GEOD = 4
DIST_MODE_ANTIPODAL_EUCLIDEAN = 5
DIST_MODE_ANTIPODAL_MINKOWSKI = 6

ANTIPODAL_EPS = 1e-6

MLP_ACT_SILU = 0
MLP_ACT_GELU = 1
MLP_ACT_GELU_TANH = 2
MLP_ACT_RELU = 3
MLP_ACT_RELU_SQUARED = 4
MLP_ACT_TANH = 5
MLP_ACT_SIGMOID = 6
MLP_ACT_SOFTPLUS = 7
MLP_ACT_LEAKY_RELU = 8
MLP_ACT_MISH = 9
MLP_ACT_ABS = 10
MLP_ACT_SQUARE = 11

POS_EMB_KEYS = (
    'rotary_pos_emb',
    'context_rotary_pos_emb',
    'polar_pos_emb',
    'rel_proj_pos_bias',
    'pos_emb_prefix_kv'
)

# bundles

@dataclass(frozen = True)
class PreparedPosEmb:
    tensors: tuple[Tensor | None, ...] = (None, None, None, None, None, None)
    has_rotary: bool = False
    has_pope: bool = False
    has_pope_bias: bool = False
    has_rel_proj: bool = False
    q_pos_batched: bool = False
    k_pos_batched: bool = False
    pos_q_sb: int = 0
    pos_k_sb: int = 0
    rel_r: int = 0
    rel_max_dist: int = 0
    prefix_kv: int = 0
    pope_bias_meta: tuple[torch.Size, torch.dtype] | None = None
    rel_w_meta: tuple[torch.Size, torch.dtype] | None = None
    rel_bank_meta: tuple[torch.Size, torch.dtype] | None = None

@dataclass(frozen = True)
class PreparedScoreMode:
    score_mode: int = SCORE_MODE_DOT
    curv_scalar: float = 0.0
    curv_f32: Tensor | None = None
    curv_per_head: bool = False
    curv_meta: tuple[torch.Size, torch.dtype] | None = None

    @property
    def curv_is_tensor(self) -> bool:
        return exists(self.curv_f32)

@dataclass(frozen = True)
class PreparedCogSigned:
    cog_mode: int = COG_MODE_NONE
    mask_u8: Tensor | None = None
    mask_bool: Tensor | None = None

@dataclass(frozen = True)
class FusableMLPSpec:
    w1: Tensor
    b1: Tensor | None
    rest_weights: tuple[Tensor, ...]
    rest_biases: tuple[Tensor | None, ...]
    hidden_dims: tuple[int, ...]
    act_ids: tuple[int, ...]
    per_head: bool
    negate: bool = False

    @property
    def depth(self) -> int:
        return len(self.hidden_dims) + 1

    @property
    def dim_in(self) -> int:
        return self.w1.shape[-1]

def project_qk_layer1(
    q: Tensor,
    k: Tensor,
    spec: FusableMLPSpec,
    gqa_mod_layout: bool = True
) -> tuple[Tensor, Tensor]:
    if is_shape(k, 'b n d'):
        k = rearrange(k, 'b n d -> b 1 n d')

    batch, heads, _, dim = shape(q, 'b h n d')
    _, kv_heads, _, _ = shape(k, 'b hkv nk d', b = batch, d = dim)
    assert dim == spec.dim_in, f'learned distance MLP expects dim {spec.dim_in}, got {dim}'

    w1 = spec.w1.to(dtype = q.dtype)
    b1 = spec.b1.to(dtype = q.dtype) if exists(spec.b1) else None

    if not spec.per_head:
        w1_2d = w1[0] if w1.ndim == 3 else w1
        b1_1d = (b1[0] if b1.ndim == 2 else b1) if exists(b1) else None
        if has_forward_ad(q, k, w1_2d, b1_1d):
            w1_t = w1_2d.mT
            q_proj = torch.matmul(q, w1_t) + (b1_1d if exists(b1_1d) else 0.)
            k_proj = torch.matmul(k, w1_t)
        else:
            q_proj = F.linear(q, w1_2d, b1_1d)
            k_proj = F.linear(k, w1_2d, None)
        return q_proj, k_proj

    assert w1.shape[0] == heads, f'per-head MLP expects {w1.shape[0]} heads, got {heads}'
    q_proj = einsum(q, w1, 'b h i d, h m d -> b h i m')
    if exists(b1):
        q_proj = q_proj + rearrange(b1, 'h m -> 1 h 1 m')

    if kv_heads < heads:
        groups = heads // kv_heads
        pattern = 'b hkv j d -> b (g hkv) j d' if gqa_mod_layout else 'b hkv j d -> b (hkv g) j d'
        k_exp = repeat(k, pattern, g = groups)
    else:
        k_exp = k

    k_proj = einsum(k_exp, w1, 'b h j d, h m d -> b h j m')
    return q_proj, k_proj

def pack_mlp_rest(
    spec: FusableMLPSpec,
    device: torch.device
) -> tuple[Tensor, Tensor, tuple[tuple[int, int, int, int, int], ...]]:
    h_mlp = spec.w1.shape[0] if spec.per_head else 1
    w_chunks, b_chunks, layout = [], [], []
    w_off = b_off = 0
    num_rest = len(spec.rest_weights)

    for idx, (w, b) in enumerate(zip(spec.rest_weights, spec.rest_biases)):
        in_dim = spec.hidden_dims[idx]
        out_dim = spec.hidden_dims[idx + 1] if idx < num_rest - 1 else 1
        act_id = spec.act_ids[idx + 1] if idx < num_rest - 1 else -1

        w_f32 = rearrange(w.float(), 'o i -> 1 o i') if (not spec.per_head and w.ndim == 2) else w.float()
        w_chunks.append(w_f32.mT.reshape(h_mlp, in_dim * out_dim))

        if exists(b):
            b_f32 = rearrange(b.float(), 'o -> 1 o') if (not spec.per_head and b.ndim == 1) else b.float()
            b_chunks.append(b_f32.reshape(h_mlp, out_dim))
        else:
            b_chunks.append(torch.zeros((h_mlp, out_dim), device = device, dtype = torch.float32))

        layout.append((in_dim, out_dim, w_off, b_off, act_id))
        w_off += in_dim * out_dim
        b_off += out_dim

    return torch.cat(w_chunks, dim = -1), torch.cat(b_chunks, dim = -1), tuple(layout)

def build_mlp_meta_tensor(
    act0: int,
    rest_layout: tuple[tuple[int, int, int, int, int], ...],
    device: torch.device
) -> Tensor:
    rows = [(0, rest_layout[0][0], 0, 0, act0), *rest_layout]
    return torch.tensor(rows, dtype = torch.int32, device = device).contiguous()

@dataclass(frozen = True)
class LucidDecodePlan:
    q_new: Tensor
    k_new: Tensor
    v_new: Tensor
    k_past: Tensor
    y_past: Tensor
    batch: int
    heads: int
    kv_heads: int
    past_len: int
    dim_k: int
    dim_v: int
    has_beta: bool
    chunk_start: int
    attn_scale_log2: float
    precond_scale: float
    splits: int
    precond_partials: Tensor
    out_partials: Tensor
    max_partials: Tensor
    sum_partials: Tensor
    out: Tensor
    y_new_out: Tensor

# math & tensor helpers

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def round_up_multiple(val: int, mult: int) -> int:
    return ((val + mult - 1) // mult) * mult

def next_pow2_ge16(val: int) -> int:
    return max(16, 1 << (val - 1).bit_length())

def to_contiguous(t: Tensor) -> Tensor:
    return t.contiguous()

def tensor_meta(tensor: Tensor | None) -> tuple[torch.Size, torch.dtype] | None:
    return (tensor.shape, tensor.dtype) if exists(tensor) else None

def pos_emb_buffers(pos_tensors: tuple[Tensor | None, ...], dummy_f32: Tensor) -> tuple[Tensor, ...]:
    return tuple(default(t, dummy_f32) for t in pos_tensors)

def add_optional(a: Tensor | None, b: Tensor | None) -> Tensor | None:
    if not exists(a):
        return b
    return a + b if exists(b) else a

def detach_optional(t: Tensor | None) -> Tensor | None:
    return t.detach() if exists(t) else None

def has_forward_ad(*tensors) -> bool:
    return any(
        exists(t) and torch.is_tensor(t) and (
            exists(torch.autograd.forward_ad.unpack_dual(t).tangent)
            or torch._C._functorch.is_functorch_wrapped_tensor(t)
        )
        for t in tensors
    )

def needs_autograd(*tensors) -> bool:
    return has_forward_ad(*tensors) or (
        torch.is_grad_enabled() and any(exists(t) and torch.is_tensor(t) and t.requires_grad for t in tensors)
    )

def needs_higher_order(*tensors) -> bool:
    return torch.is_grad_enabled() or has_forward_ad(*tensors)

def unwrap_primal(t: Tensor) -> Tensor:
    primal, _ = torch.autograd.forward_ad.unpack_dual(t.detach())
    while torch._C._functorch.is_functorch_wrapped_tensor(primal):
        primal = torch._C._functorch.get_unwrapped(primal)
    return primal

def unwrap_optional_primal(t: Tensor | None) -> Tensor | None:
    return unwrap_primal(t) if exists(t) else None

@contextmanager
def raw_kernel_context():
    with torch.no_grad(), torch._C._DisableFuncTorch():
        yield

def _splice_active(fn: Callable, primals: tuple[Tensor | None, ...], active_idx: list[int]) -> Callable:
    def wrapped(*args):
        full = list(primals)
        for idx, val in zip(active_idx, args):
            # clone avoids functorch ADInterpreters level assert when saving raw vjp leaves under jvp
            full[idx] = val.clone()
        return fn(*full)
    return wrapped

def eval_vjp(
    fn: Callable,
    primals: tuple[Tensor | None, ...],
    grad_out: Tensor,
    needs_grad: tuple[bool, ...]
) -> tuple[Tensor | None, ...]:
    active_idx = [i for i, (p, need) in enumerate(zip(primals, needs_grad)) if need and exists(p)]
    if not active_idx:
        return (None,) * len(primals)

    _, vjp_fn = torch.func.vjp(_splice_active(fn, primals, active_idx), *(primals[i] for i in active_idx))
    out: list[Tensor | None] = [None] * len(primals)
    for idx, g in zip(active_idx, vjp_fn(grad_out)):
        out[idx] = g
    return tuple(out)

def eval_jvp_via_vjp(
    fn: Callable,
    primals: tuple[Tensor | None, ...],
    tangents: tuple[Tensor | None, ...],
    out_like: Tensor
) -> Tensor:
    active_idx = [i for i, (p, t) in enumerate(zip(primals, tangents)) if exists(p) and exists(t)]
    if not active_idx:
        return torch.zeros_like(out_like)

    wrapped = _splice_active(fn, primals, active_idx)
    active_primals = tuple(primals[i] for i in active_idx)
    active_tangents = tuple(tangents[i] for i in active_idx)

    def vjp_dot(g):
        _, vjp_fn = torch.func.vjp(wrapped, *active_primals)
        terms = [(gr * t).sum() for gr, t in zip(vjp_fn(g), active_tangents) if exists(gr)]
        return sum(terms) if terms else (g.sum() * 0.)

    g_zero = torch.zeros_like(out_like)
    _, vjp_g = torch.func.vjp(vjp_dot, g_zero)
    return vjp_g(torch.ones((), device = g_zero.device, dtype = g_zero.dtype))[0]

@lru_cache(maxsize = 16)
def _cached_dummy_buffers(device_type: str, device_index: int | None) -> tuple[Tensor, Tensor]:
    device = torch.device(device_type) if not exists(device_index) else torch.device(device_type, device_index)
    return torch.empty(1, dtype = torch.uint8, device = device), torch.empty(1, dtype = torch.float32, device = device)

def dummy_buffers(device: torch.device) -> tuple[Tensor, Tensor]:
    idx = torch.cuda.current_device() if (not exists(device.index) and device.type == 'cuda') else device.index
    return _cached_dummy_buffers(device.type, idx)

def zero_output_with_grad(out_shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, *tensors) -> Tensor:
    out = torch.zeros(out_shape, dtype = dtype, device = device)
    if not needs_autograd(*tensors):
        return out

    active = [t for t in tensors if exists(t) and torch.is_tensor(t) and (t.requires_grad or has_forward_ad(t))]
    if not active:
        return out
    zero = sum(t.sum().to(dtype) * 0. for t in active)
    return out + zero

def broadcast_strides_4d(tensor: Tensor) -> tuple[int, int, int]:
    b, h, q, k = shape(tensor, 'b h q k')
    return (h * q * k if b > 1 else 0), (q * k if h > 1 else 0), (k if q > 1 else 0)

def restore_grad(grad_f32: Tensor, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    target_shape, dtype = meta
    return grad_f32.to(dtype).reshape(target_shape)

def restore_curv_grad(partials_f32: Tensor, curv_per_head: bool, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    grad = partials_f32.sum(dim = 0)
    if not curv_per_head:
        grad = grad.sum()
    return restore_grad(grad, meta)

def _sink_prob_and_sign(
    sink_f32: Tensor,
    lse: Tensor,
    sink_per_query: bool,
    cog_mode: int,
    cog_mask_bool: Tensor | None
) -> tuple[Tensor, Tensor | float]:
    sink_view = sink_f32 if sink_per_query else rearrange(sink_f32, 'h -> 1 h 1')
    if cog_mode == COG_MODE_NONE:
        return torch.exp2(sink_view * LOG2E - lse), 1.0

    mask_view = rearrange(cog_mask_bool, 'h -> 1 h 1') if cog_mode == COG_MODE_PER_HEAD else None
    sink_sign, sink_eff = split_cog_sign_mag(sink_view, mask_view)
    return torch.exp2(sink_eff * LOG2E - lse), sink_sign

def compute_sink_grad(
    sink_f32: Tensor,
    lse: Tensor,
    delta_vec: Tensor,
    sink_per_query: bool,
    sink_dtype: torch.dtype,
    cog_mode: int = COG_MODE_NONE,
    cog_mask_bool: Tensor | None = None
) -> Tensor:
    p_sink, sink_sign = _sink_prob_and_sign(sink_f32, lse, sink_per_query, cog_mode, cog_mask_bool)
    grad_sink = -sink_sign * p_sink * delta_vec
    return (grad_sink if sink_per_query else grad_sink.sum(dim = (0, 2))).to(sink_dtype)

def compute_sink_mu(
    sink_f32: Tensor | None,
    t_sink: Tensor | None,
    lse: Tensor,
    sink_per_query: bool,
    cog_mode: int = COG_MODE_NONE,
    cog_mask_bool: Tensor | None = None
) -> Tensor | None:
    if not exists(sink_f32) or not exists(t_sink):
        return None

    p_sink, sink_sign = _sink_prob_and_sign(sink_f32, lse, sink_per_query, cog_mode, cog_mask_bool)
    t_view = t_sink.float() if sink_per_query else rearrange(t_sink.float(), 'h -> 1 h 1')
    return p_sink * sink_sign * t_view

def compute_sink_hvp(
    sink_f32: Tensor,
    t_sink: Tensor | None,
    lse: Tensor,
    mu: Tensor,
    delta_vec: Tensor,
    tau_vec: Tensor,
    sink_per_query: bool,
    sink_dtype: torch.dtype,
    cog_mode: int = COG_MODE_NONE,
    cog_mask_bool: Tensor | None = None
) -> Tensor:
    p_sink, sink_sign = _sink_prob_and_sign(sink_f32, lse, sink_per_query, cog_mode, cog_mask_bool)
    t_eff = (sink_sign * (t_sink.float() if sink_per_query else rearrange(t_sink.float(), 'h -> 1 h 1'))) if exists(t_sink) else 0.0
    grad_sink = -sink_sign * p_sink * ((t_eff - mu) * delta_vec + tau_vec)
    return (grad_sink if sink_per_query else grad_sink.sum(dim = (0, 2))).to(sink_dtype)

# cog signed attention

def split_cog_sign_mag(tensor: Tensor, cog_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    if not exists(cog_mask):
        return tensor.sign(), tensor.abs()
    return torch.where(cog_mask, tensor.sign(), tensor.new_ones(())), torch.where(cog_mask, tensor.abs(), tensor)

def _is_head_index(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)

def _resolve_cog_indices(indices, heads: int | None) -> tuple[bool, Tensor | None]:
    if len(indices) == 0:
        return False, None

    assert exists(heads), 'heads must be specified when cog_signed is head indices'
    seen = set()
    for idx in indices:
        assert _is_head_index(idx), f'cog_signed index must be int, got {type(idx)}'
        assert 0 <= idx < heads, f'cog_signed head index {idx} out of range for heads = {heads}'
        assert idx not in seen, 'duplicate indices in cog_signed; pass booleans like [True, False, ...] for a per-head mask'
        seen.add(idx)

    if len(seen) == heads:
        return True, None

    mask = torch.zeros(heads, dtype = torch.bool)
    mask[sorted(seen)] = True
    return True, mask

def has_cog_signed(cog_signed: CogSignedSpec) -> bool:
    if not exists(cog_signed) or isinstance(cog_signed, bool):
        return bool(cog_signed)
    if isinstance(cog_signed, int):
        return cog_signed != 0
    if torch.is_tensor(cog_signed):
        return cog_signed.numel() > 0 and (bool(cog_signed.any().item()) if cog_signed.device.type == 'cpu' else True)
    if isinstance(cog_signed, (set, frozenset)):
        return len(cog_signed) > 0
    if isinstance(cog_signed, Sequence) and not isinstance(cog_signed, (str, bytes)):
        return len(cog_signed) > 0 and (any(cog_signed) if all(isinstance(x, bool) for x in cog_signed) else True)
    return True

def resolve_cog_signed_spec(cog_signed: CogSignedSpec, heads: int | None = None) -> tuple[bool, Tensor | None]:
    if not exists(cog_signed) or cog_signed is False:
        return False, None

    if cog_signed is True:
        return True, None

    if _is_head_index(cog_signed):
        assert cog_signed >= 0, f'cog_signed head count must be non-negative, got {cog_signed}'
        if cog_signed == 0:
            return False, None
        assert exists(heads), 'heads must be specified when cog_signed is an integer head count'
        assert cog_signed <= heads, f'cog_signed head count {cog_signed} exceeds heads {heads}'
        if cog_signed == heads:
            return True, None
        mask = torch.zeros(heads, dtype = torch.bool)
        mask[:cog_signed] = True
        return True, mask

    if torch.is_tensor(cog_signed):
        assert cog_signed.dtype == torch.bool and cog_signed.ndim == 1, (
            f'cog_signed tensor must be a 1D bool mask, got shape {tuple(cog_signed.shape)} and dtype {cog_signed.dtype}'
        )
        if exists(heads):
            assert cog_signed.shape[0] == heads, f'cog_signed mask length {cog_signed.shape[0]} != heads {heads}'
        if cog_signed.numel() == 0:
            return False, None
        if cog_signed.device.type == 'cpu':
            if not bool(cog_signed.any().item()):
                return False, None
            if bool(cog_signed.all().item()):
                return True, None
        return True, cog_signed

    if isinstance(cog_signed, (set, frozenset)):
        return _resolve_cog_indices(cog_signed, heads)

    if isinstance(cog_signed, Sequence) and not isinstance(cog_signed, (str, bytes)):
        if len(cog_signed) == 0:
            return False, None
        if all(isinstance(x, bool) for x in cog_signed):
            if exists(heads):
                assert len(cog_signed) == heads, f'cog_signed bool mask length {len(cog_signed)} != heads {heads}'
            if not any(cog_signed):
                return False, None
            if all(cog_signed):
                return True, None
            return True, torch.tensor(list(cog_signed), dtype = torch.bool)
        return _resolve_cog_indices(cog_signed, heads)

    raise AssertionError(
        'cog_signed must be a bool, int (first k heads), Sequence[bool] (per-head mask), '
        'Sequence[int] / set[int] (head indices), or 1D bool Tensor'
    )

def prepare_cog_signed(
    cog_signed: CogSignedSpec,
    heads: int,
    device: torch.device,
    *,
    finalize: Callable[[Tensor], Tensor] | None = None
) -> PreparedCogSigned:
    enabled, mask_bool = resolve_cog_signed_spec(cog_signed, heads = heads)
    if not enabled:
        return PreparedCogSigned()
    if not exists(mask_bool):
        return PreparedCogSigned(cog_mode = COG_MODE_ALL)

    with raw_kernel_context():
        mask_bool = unwrap_primal(mask_bool).to(device)
        fin = finalize if exists(finalize) else to_contiguous
        mask_u8 = fin(mask_bool.to(torch.uint8))
    return PreparedCogSigned(cog_mode = COG_MODE_PER_HEAD, mask_u8 = mask_u8, mask_bool = mask_bool)

def is_valid_cog_signed(cog_signed: CogSignedSpec, heads: int, device: torch.device) -> bool:
    try:
        enabled, mask_bool = resolve_cog_signed_spec(cog_signed, heads = heads)
    except AssertionError:
        return False
    if not enabled or not exists(mask_bool):
        return True
    return mask_bool.device in (device, torch.device('cpu'))

# mask, bias, sink, and talking heads normalization

def to_4d_bool_mask(mask: Tensor, batch: int, heads: int, q_len: int, k_len: int, device: torch.device, is_key_mask: bool = False) -> Tensor:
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

def compute_row_alive(m4: Tensor, q_len: int, k_len: int, causal: bool, window_size: int) -> Tensor:
    if not causal and window_size == 0:
        return m4.any(dim = -1, keepdim = True)

    q_pos = rearrange(torch.arange(q_len, device = m4.device), 'i -> i 1')
    k_pos = rearrange(torch.arange(k_len, device = m4.device), 'j -> 1 j')
    offset = k_len - q_len

    eff = and_masks((
        m4,
        (k_pos <= q_pos + offset) if causal else None,
        (k_pos >= q_pos + offset - window_size + 1) if window_size > 0 else None
    ))
    return eff.any(dim = -1, keepdim = True)

def normalize_flash_mask(
    key_mask: Tensor | None,
    attn_mask: Tensor | None,
    batch: int, heads: int, q_len: int, k_len: int,
    device: torch.device,
    causal: bool = False,
    window_size: int = 0
) -> tuple[Tensor | None, bool, tuple[int, int, int], Tensor | None]:
    with raw_kernel_context():
        key_mask = unwrap_optional_primal(key_mask)
        attn_mask = unwrap_optional_primal(attn_mask)
        key_m4 = to_4d_bool_mask(key_mask, batch, heads, q_len, k_len, device, is_key_mask = True) if exists(key_mask) else None
        attn_m4 = to_4d_bool_mask(attn_mask, batch, heads, q_len, k_len, device) if exists(attn_mask) else None
        m4 = and_masks((key_m4, attn_m4))

        if not exists(m4):
            return None, False, (0, 0, 0), None

        mb, mh, mq, _ = shape(m4, 'mb mh mq mk')

        if mh == 1 and mq == 1:
            km = rearrange(m4, 'b 1 1 j -> b j')
            if mb == 1 and batch > 1:
                km = repeat(km, '1 j -> b j', b = batch)
            return km.to(torch.uint8).contiguous(), False, (0, 0, 0), None

        row_alive = compute_row_alive(m4, q_len, k_len, causal, window_size) if mh > 1 else None
        return m4.to(torch.uint8).contiguous(), True, broadcast_strides_4d(m4), row_alive

def normalize_attn_bias(
    attn_bias: Tensor | None,
    batch: int, heads: int, q_len: int, k_len: int,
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

def normalize_talking_heads(weight: Tensor | None, heads: int, device: torch.device, pad_to: int | None = None) -> Tensor | None:
    if not exists(weight):
        return None

    assert weight.device == device, f'talking heads weight must be on {device}, got {weight.device}'

    if is_shape(weight, 'h1 h2 1 1', h1 = heads, h2 = heads):
        weight = rearrange(weight, 'h1 h2 1 1 -> h1 h2')

    shape(weight, 'h1 h2', h1 = heads, h2 = heads)
    w = weight.float().contiguous()

    if exists(pad_to) and pad_to > heads:
        w = pad_right_at_dim_to(pad_right_at_dim_to(w, pad_to, dim = -1), pad_to, dim = -2)

    return w

def is_valid_minkowski_curvature(curvature: float | Tensor | None, heads: int, device: torch.device) -> bool:
    if not exists(curvature):
        return True

    if torch.is_tensor(curvature):
        if curvature.device != device or not curvature.is_floating_point():
            return False
        if curvature.ndim == 0:
            return True
        return curvature.ndim == 1 and curvature.shape[0] in (1, heads)

    return isinstance(curvature, (int, float)) and not isinstance(curvature, bool) and float(curvature) >= 0.

def is_minkowski_score_mode(score_mode: int) -> bool:
    return score_mode in (SCORE_MODE_MINKOWSKI, SCORE_MODE_ANTIPODAL_MINKOWSKI, SCORE_MODE_MINKOWSKI_GEOD)

def default_score_scale(
    dim: int,
    *,
    l2_distance_antipodal: bool = False,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False
) -> float:
    if l2_distance_antipodal or minkowski_antipodal:
        return 2. ** -0.5

    if minkowski_geodesic:
        return 2. ** 0.5

    return dim ** -0.5

def prepare_score_mode(
    l2_distance: bool,
    minkowski_curvature: float | Tensor | None,
    heads: int,
    device: torch.device,
    *,
    l2_distance_antipodal: bool = False,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False,
    finalize: Callable[[Tensor], Tensor] | None = None
) -> PreparedScoreMode:
    has_l2 = l2_distance or l2_distance_antipodal
    assert not (has_l2 and exists(minkowski_curvature)), 'l2_distance and minkowski_curvature are mutually exclusive'
    assert not ((minkowski_geodesic or minkowski_antipodal) and not exists(minkowski_curvature)), 'minkowski_geodesic and minkowski_antipodal require minkowski_curvature'

    if l2_distance_antipodal:
        return PreparedScoreMode(score_mode = SCORE_MODE_ANTIPODAL_EUCLIDEAN)

    if l2_distance:
        return PreparedScoreMode(score_mode = SCORE_MODE_EUCLIDEAN)

    if not exists(minkowski_curvature):
        return PreparedScoreMode(score_mode = SCORE_MODE_DOT)

    if minkowski_antipodal:
        score_mode = SCORE_MODE_ANTIPODAL_MINKOWSKI
    elif minkowski_geodesic:
        score_mode = SCORE_MODE_MINKOWSKI_GEOD
    else:
        score_mode = SCORE_MODE_MINKOWSKI

    if torch.is_tensor(minkowski_curvature):
        assert minkowski_curvature.device == device and minkowski_curvature.is_floating_point(), (
            f'minkowski_curvature must be floating point on {device}, got {minkowski_curvature.dtype} on {minkowski_curvature.device}'
        )
        assert minkowski_curvature.ndim == 0 or (minkowski_curvature.ndim == 1 and minkowski_curvature.shape[0] in (1, heads)), (
            f'invalid minkowski_curvature shape {tuple(minkowski_curvature.shape)} for heads={heads}'
        )
        fin = finalize if exists(finalize) else to_contiguous
        per_head = minkowski_curvature.ndim == 1 and minkowski_curvature.shape[0] == heads and heads > 1
        curv_meta = tensor_meta(minkowski_curvature)
        with raw_kernel_context():
            curv_f32 = fin(unwrap_primal(minkowski_curvature).float().reshape(-1))
        return PreparedScoreMode(
            score_mode = score_mode,
            curv_scalar = 0.0,
            curv_f32 = curv_f32,
            curv_per_head = per_head,
            curv_meta = curv_meta
        )

    assert isinstance(minkowski_curvature, (int, float)) and not isinstance(minkowski_curvature, bool), (
        f'invalid minkowski_curvature type {type(minkowski_curvature)}'
    )
    c_val = float(minkowski_curvature)
    assert c_val >= 0., f'minkowski_curvature must be non-negative, got {c_val}'
    return PreparedScoreMode(score_mode = score_mode, curv_scalar = c_val)

# positional embeddings (rotary, pope, inkling rel-proj)

def unpack_rotary_pair(emb: Tensor | tuple[Tensor, Tensor | float | None]) -> tuple[Tensor, Tensor | float]:
    if isinstance(emb, tuple):
        return emb[0], default(emb[1], 1.)
    return emb, 1.

def unpack_polar_pair(polar_pos_emb) -> tuple[Tensor | None, Tensor | None]:
    if not exists(polar_pos_emb):
        return None, None
    return polar_pos_emb if isinstance(polar_pos_emb, tuple) else (polar_pos_emb, None)

def normalize_freqs_3d(freqs: Tensor, batch: int, device: torch.device) -> Tensor:
    assert freqs.device == device and freqs.is_floating_point(), (
        f'pos emb freqs must be float on {device}, got {freqs.dtype} on {freqs.device}'
    )

    if is_shape(freqs, 'n d'):
        return rearrange(freqs, 'n d -> 1 n d')

    if is_shape(freqs, 'b 1 n d'):
        freqs = rearrange(freqs, 'b 1 n d -> b n d')

    assert is_shape(freqs, 'b n d') and size(freqs, '[b] n d') in (1, batch), (
        f'invalid freqs shape {tuple(freqs.shape)} for batch={batch}'
    )
    return freqs

def build_rotary_cos_sin(
    emb, batch: int, seq_len: int, dim_qk: int, dim_qk_pad: int, device: torch.device,
    invert_scale: bool = False, prefix_pad: int = 0, finalize: Callable[[Tensor], Tensor] | None = None
) -> tuple[Tensor, Tensor, int, bool]:
    freqs, scale = unpack_rotary_pair(emb)
    assert not freqs.requires_grad, 'rotary freqs must not require grad'
    if torch.is_tensor(scale):
        assert not scale.requires_grad, 'rotary xpos scale must not require grad'

    with raw_kernel_context():
        freqs = normalize_freqs_3d(unwrap_primal(freqs), batch, device)

        _, freqs_len, rot_dim = shape(freqs, 'b n d')
        assert divisible_by(rot_dim, 2) and rot_dim <= dim_qk, f'invalid rotary dim {rot_dim} for dim_qk={dim_qk}'
        assert seq_len == 0 or freqs_len >= seq_len, f'rotary freqs len {freqs_len} < seq_len {seq_len}'

        half_freqs = slice_right_at_dim(freqs, seq_len, dim = -2)[..., ::2].float()

        if torch.is_tensor(scale):
            scale = slice_right_at_dim(normalize_freqs_3d(unwrap_primal(scale), batch, device), seq_len, dim = -2)[..., ::2].float()
            scale = scale.reciprocal() if invert_scale else scale
        else:
            scale = (float(scale) ** -1.) if invert_scale else float(scale)

        cos = pad_right_at_dim_to(half_freqs.cos() * scale, dim_qk_pad // 2, value = 1.)
        sin = pad_right_at_dim_to(half_freqs.sin() * scale, dim_qk_pad // 2, value = 0.)

        if prefix_pad > 0:
            cos = pad_left_at_dim(cos, prefix_pad, dim = -2, value = 1.)
            sin = pad_left_at_dim(sin, prefix_pad, dim = -2, value = 0.)

        fin = finalize if exists(finalize) else to_contiguous
        is_batched = size(cos, '[b] n m') > 1
        stride_b = (seq_len + prefix_pad) * (dim_qk_pad // 2) if is_batched else 0
        return fin(cos), fin(sin), stride_b, is_batched

def prepare_pos_emb(
    rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias,
    batch: int, heads: int, q_len: int, k_len: int, dim_qk: int, dim_qk_pad: int,
    prefix_kv: int, device: torch.device,
    *,
    finalize: Callable[[Tensor], Tensor] | None = None,
    transpose_rel_w: bool = False
) -> PreparedPosEmb:
    fin = finalize if exists(finalize) else to_contiguous
    polar_freqs, polar_bias = unpack_polar_pair(polar_pos_emb)
    rel_w, rel_bank = rel_proj_pos_bias if exists(rel_proj_pos_bias) else (None, None)

    pos_q0 = pos_q1 = pos_k0 = pos_k1 = rel_w_f32 = rel_bank_f32 = None
    pope_bias_meta = rel_w_meta = rel_bank_meta = None
    q_batched = k_batched = False
    pos_q_sb = pos_k_sb = num_basis = max_dist = 0

    has_rotary, has_pope, has_rel_proj = exists(rotary_pos_emb), exists(polar_freqs), exists(rel_w)

    if has_rotary or has_pope:
        assert 0 <= prefix_kv <= k_len, f'invalid pos_emb_prefix_kv={prefix_kv} for k_len={k_len}'

    if has_rotary:
        pos_q0, pos_q1, pos_q_sb, q_batched = build_rotary_cos_sin(
            rotary_pos_emb, batch, q_len, dim_qk, dim_qk_pad, device, finalize = fin
        )
        pos_k0, pos_k1, pos_k_sb, k_batched = build_rotary_cos_sin(
            default(context_rotary_pos_emb, rotary_pos_emb), batch, k_len - prefix_kv, dim_qk, dim_qk_pad, device,
            invert_scale = True, prefix_pad = prefix_kv, finalize = fin
        )
    elif has_pope:
        assert not polar_freqs.requires_grad, 'polar freqs must not require grad'
        with raw_kernel_context():
            freqs = normalize_freqs_3d(unwrap_primal(polar_freqs), batch, device)

            freqs_batch, freqs_len, freqs_dim = shape(freqs, 'b n d')
            seq_k = k_len - prefix_kv
            assert freqs_dim == dim_qk, f'polar freqs dim {freqs_dim} != dim_qk {dim_qk}'
            assert freqs_len >= q_len and (seq_k == 0 or freqs_len >= seq_k), f'polar freqs len {freqs_len} too short'

            pos_q0 = fin(slice_right_at_dim(freqs, q_len, dim = -2).float())
            k_freqs = slice_right_at_dim(freqs, seq_k, dim = -2).float()
            pos_k0 = fin(pad_left_at_dim(k_freqs, prefix_kv, dim = -2, value = 0.) if prefix_kv > 0 else k_freqs)

            q_batched = k_batched = freqs_batch > 1
            pos_q_sb = q_len * dim_qk if q_batched else 0
            pos_k_sb = k_len * dim_qk if k_batched else 0

        if exists(polar_bias):
            assert polar_bias.device == device and polar_bias.is_floating_point(), f'polar bias must be float on {device}'
            pope_bias_meta = tensor_meta(polar_bias)
            with raw_kernel_context():
                bias_raw = unwrap_primal(polar_bias)
                bias_2d = rearrange(bias_raw, 'h 1 d -> h d') if is_shape(bias_raw, 'h 1 d') else bias_raw
                shape(bias_2d, 'h d', h = heads, d = dim_qk)
                pos_q1 = fin(bias_2d.float())

    if has_rel_proj:
        assert rel_w.device == device and rel_bank.device == device, f'rel_proj_pos_bias must be on {device}'
        assert rel_w.is_floating_point() and rel_bank.is_floating_point(), 'rel_proj_pos_bias must be floating point'

        _, _, _, num_basis = shape(rel_w, 'b h n r', b = batch, h = heads, n = q_len)
        _, max_dist = shape(rel_bank, 'r d', r = num_basis)
        assert num_basis >= 1 and max_dist >= 1

        rel_w_meta, rel_bank_meta = tensor_meta(rel_w), tensor_meta(rel_bank)
        with raw_kernel_context():
            rw_raw = unwrap_primal(rel_w)
            rel_w_f32 = fin((rearrange(rw_raw, 'b h n r -> b h r n') if transpose_rel_w else rw_raw).float())
            rel_bank_f32 = fin(unwrap_primal(rel_bank).float())

    return PreparedPosEmb(
        tensors = (pos_q0, pos_q1, pos_k0, pos_k1, rel_w_f32, rel_bank_f32),
        has_rotary = has_rotary,
        has_pope = has_pope,
        has_pope_bias = has_pope and exists(pos_q1),
        has_rel_proj = has_rel_proj,
        q_pos_batched = q_batched,
        k_pos_batched = k_batched,
        pos_q_sb = pos_q_sb,
        pos_k_sb = pos_k_sb,
        rel_r = num_basis,
        rel_max_dist = max_dist,
        prefix_kv = int(prefix_kv),
        pope_bias_meta = pope_bias_meta,
        rel_w_meta = rel_w_meta,
        rel_bank_meta = rel_bank_meta
    )

def rotate_qk_tensor(tensor: Tensor, cos: Tensor, sin: Tensor, dim_qk: int, dim_qk_pad: int) -> Tensor:
    x0, x1 = rearrange(pad_right_at_dim_to(tensor.float(), dim_qk_pad), 'b h n (m r) -> r b h n m', r = 2)
    cos, sin = rearrange(cos, 'b n m -> b 1 n m'), rearrange(sin, 'b n m -> b 1 n m')
    rotated = torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim = -1)
    return slice_left_at_dim(rearrange(rotated, 'b h n m r -> b h n (m r)'), dim_qk).to(tensor.dtype)

def materialize_rel_proj_bias(rel_proj_pos_bias: tuple[Tensor, Tensor], q_len: int, k_len: int, prefix_kv: int) -> Tensor:
    weights, bank = rel_proj_pos_bias
    batch, heads, _, _ = shape(weights, 'b h n r')
    max_dist = size(bank, 'r [d]')

    pos_q = rearrange(torch.arange(q_len, device = weights.device) + (k_len - q_len), 'i -> i 1')
    pos_k = rearrange(torch.arange(k_len, device = weights.device), 'j -> 1 j')
    rel_dist = pos_q - pos_k

    valid = (pos_k >= prefix_kv) & (rel_dist >= 0) & (rel_dist < max_dist)
    curves = einsum(weights.float(), bank.float(), 'b h n r, r d -> b h n d')
    idx = repeat(rel_dist.clamp(0, max_dist - 1), 'i j -> b h i j', b = batch, h = heads)
    return curves.gather(-1, idx).masked_fill(~valid, 0.)

def apply_pos_emb_fallback(
    q: Tensor, k: Tensor, attn_bias: Tensor | None,
    rotary_pos_emb = None, context_rotary_pos_emb = None, polar_pos_emb = None,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None, prefix_kv: int = 0
) -> tuple[Tensor, Tensor, Tensor | None]:
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    k_len = size(k, 'b hkv [n] d')

    if exists(rotary_pos_emb):
        dim_pad = round_up_multiple(dim_qk, 2)
        pos = prepare_pos_emb(rotary_pos_emb, context_rotary_pos_emb, None, None, batch, heads, q_len, k_len, dim_qk, dim_pad, prefix_kv, q.device)
        q_cos, q_sin, k_cos, k_sin = pos.tensors[:4]
        q = rotate_qk_tensor(q, q_cos, q_sin, dim_qk, dim_pad)
        k = rotate_qk_tensor(k, k_cos, k_sin, dim_qk, dim_pad)
    elif exists(polar_pos_emb):
        _, bias = unpack_polar_pair(polar_pos_emb)
        pos = prepare_pos_emb(None, None, polar_pos_emb, None, batch, heads, q_len, k_len, dim_qk, dim_qk, prefix_kv, q.device)
        theta_q = rearrange(pos.tensors[0], 'b n d -> b 1 n d')
        theta_k = rearrange(pos.tensors[2], 'b n d -> b 1 n d')

        if exists(bias):
            bias_view = rearrange(bias, 'h d -> 1 h 1 d') if is_shape(bias, 'h d') else rearrange(bias, 'h 1 d -> 1 h 1 d')
            theta_q = theta_q - bias_view.float()

        mu_q, mu_k = F.softplus(q.float()), F.softplus(k.float())
        q = torch.cat((mu_q * theta_q.cos(), mu_q * theta_q.sin()), dim = -1).to(q.dtype)
        k = torch.cat((mu_k * theta_k.cos(), mu_k * theta_k.sin()), dim = -1).to(k.dtype)

    if exists(rel_proj_pos_bias):
        rel_bias = materialize_rel_proj_bias(rel_proj_pos_bias, q_len, k_len, prefix_kv)
        attn_bias = rel_bias if not exists(attn_bias) else (attn_bias.float() + rel_bias)

    return q, k, attn_bias

# shared capability checks & input validation

def is_valid_mask_shape(mask: Tensor, batch: int, heads: int, q_len: int, key_len: int) -> bool:
    if is_shape(mask, 'b j', b = batch, j = key_len) or is_shape(mask, '1 j', j = key_len):
        return True
    if not is_shape(mask, 'mb mh mq mk', mk = key_len):
        return False

    mb, mh, mq, _ = shape(mask, 'mb mh mq mk')
    return mb in (1, batch) and mh in (1, heads) and mq in (1, q_len)

def is_valid_bias_shape(bias: Tensor, batch: int, heads: int, q_len: int, key_len: int) -> bool:
    if is_shape(bias, 'i j', i = q_len, j = key_len):
        return True
    if is_shape(bias, 'h i j', i = q_len, j = key_len):
        return size(bias, '[h] i j') in (1, heads)
    if not is_shape(bias, 'bb bh bq bk', bk = key_len):
        return False

    bb, bh, bq, _ = shape(bias, 'bb bh bq bk')
    return bb in (1, batch) and bh in (1, heads) and bq in (1, q_len)

def is_valid_freq_tensor(tensor: Tensor, batch: int, device: torch.device) -> bool:
    if tensor.device != device or not tensor.is_floating_point() or tensor.requires_grad:
        return False
    if is_shape(tensor, 'n d'):
        return True
    if is_shape(tensor, 'fb n d'):
        return size(tensor, '[fb] n d') in (1, batch)
    return is_shape(tensor, 'fb 1 n d') and size(tensor, '[fb] 1 n d') in (1, batch)

def is_valid_pos_emb(
    batch: int, heads: int, q_len: int, key_len: int, dim_qk: int, device: torch.device,
    *,
    talking_heads: bool = False,
    allow_rel_proj_talking: bool = True,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    rel_proj_pos_bias = None,
    pos_emb_prefix_kv: int = 0
) -> bool:
    if (exists(rotary_pos_emb) and exists(polar_pos_emb)) or not (0 <= pos_emb_prefix_kv <= key_len):
        return False

    if exists(rotary_pos_emb):
        for emb, seq_len in ((rotary_pos_emb, q_len), (default(context_rotary_pos_emb, rotary_pos_emb), key_len - pos_emb_prefix_kv)):
            freqs, scale = unpack_rotary_pair(emb)
            if not is_valid_freq_tensor(freqs, batch, device) or (torch.is_tensor(scale) and not is_valid_freq_tensor(scale, batch, device)):
                return False

            freqs_len, rot_dim = shape(freqs, '... [n] [d]')
            if not divisible_by(rot_dim, 2) or rot_dim > dim_qk or (seq_len > 0 and freqs_len < seq_len):
                return False

    if exists(polar_pos_emb):
        if talking_heads and dim_qk * 2 > 256:
            return False

        freqs, bias = unpack_polar_pair(polar_pos_emb)
        if not is_valid_freq_tensor(freqs, batch, device):
            return False

        freqs_len, freqs_dim = shape(freqs, '... [n] [d]')
        if freqs_dim != dim_qk or freqs_len < max(q_len, key_len - pos_emb_prefix_kv):
            return False

        if exists(bias):
            valid_shape = is_shape(bias, 'h d', h = heads, d = dim_qk) or is_shape(bias, 'h 1 d', h = heads, d = dim_qk)
            if bias.device != device or not bias.is_floating_point() or not valid_shape:
                return False

    if exists(rel_proj_pos_bias):
        if (talking_heads and not allow_rel_proj_talking) or not (isinstance(rel_proj_pos_bias, tuple) and len(rel_proj_pos_bias) == 2):
            return False

        weights, bank = rel_proj_pos_bias
        if weights.device != device or bank.device != device or not (weights.is_floating_point() and bank.is_floating_point()):
            return False
        if not is_shape(weights, 'b h n r', b = batch, h = heads, n = q_len) or not is_shape(bank, 'r d', r = size(weights, 'b h n [r]')):
            return False

    return True

def check_flash_shapes(
    q: Tensor, k: Tensor, v: Tensor,
    *,
    max_dim: int = 256,
    max_talking_heads: int | None = None,
    talking_heads: bool = False,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    allow_bias: bool = False,
    allow_rel_proj_talking: bool = True,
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
    pos_emb_prefix_kv: int = 0
) -> tuple[int, int, int, int, int] | None:
    if (l2_distance or l2_distance_antipodal) and exists(minkowski_curvature):
        return None
    if (minkowski_geodesic or minkowski_antipodal) and not exists(minkowski_curvature):
        return None

    if not is_shape(q, 'b h n d'):
        return None

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')

    if not is_valid_minkowski_curvature(minkowski_curvature, heads, q.device):
        return None

    if not is_valid_cog_signed(cog_signed, heads, q.device):
        return None

    if is_shape(k, 'b nk d'):
        k, v = tuple(rearrange(t, 'b nk d -> b 1 nk d') for t in (k, v))

    if not is_shape(k, 'b hkv nk d', b = batch, d = dim_qk):
        return None

    _, kv_heads, key_len, _ = shape(k, 'b hkv nk d')

    if not divisible_by(heads, kv_heads) or not is_shape(v, 'b hkv nk dv', b = batch, hkv = kv_heads, nk = key_len):
        return None

    dim_v = size(v, 'b hkv nk [dv]')
    if not (1 <= dim_qk <= max_dim and 1 <= dim_v <= max_dim):
        return None

    if talking_heads and exists(max_talking_heads) and not (1 <= heads <= max_talking_heads):
        return None

    if not is_valid_pos_emb(
        batch, heads, q_len, key_len, dim_qk, q.device,
        talking_heads = talking_heads, allow_rel_proj_talking = allow_rel_proj_talking,
        rotary_pos_emb = rotary_pos_emb, context_rotary_pos_emb = context_rotary_pos_emb,
        polar_pos_emb = polar_pos_emb, rel_proj_pos_bias = rel_proj_pos_bias, pos_emb_prefix_kv = pos_emb_prefix_kv
    ):
        return None

    if exists(mask) and (mask.device != q.device or mask.dtype != torch.bool or not is_valid_mask_shape(mask, batch, heads, q_len, key_len)):
        return None

    if exists(attn_bias) and (not allow_bias or attn_bias.device != q.device or not attn_bias.is_floating_point() or not is_valid_bias_shape(attn_bias, batch, heads, q_len, key_len)):
        return None

    return batch, heads, q_len, dim_qk, dim_v

def check_lucid_shapes(k: Tensor, v: Tensor, max_dim: int) -> bool:
    if not is_shape(k, 'b h n d'):
        return False

    batch, heads, seq_len, dim_k = shape(k, 'b h n d')
    if not is_shape(v, 'b h n dv', b = batch, h = heads, n = seq_len):
        return False

    return 1 <= dim_k <= max_dim and 1 <= size(v, 'b h n [dv]') <= max_dim

def validate_flash_qkv(q: Tensor, k: Tensor, v: Tensor, max_dim: int = 256) -> tuple[Tensor, Tensor, int, int, int, int, int, int, int]:
    if is_shape(k, 'b n d'):
        k, v = tuple(rearrange(t, 'b n d -> b 1 n d') for t in (k, v))

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, _ = shape(k, 'b hkv n d', b = batch, d = dim_qk)
    dim_v = size(v, 'b hkv n [d]', b = batch, hkv = kv_heads, n = k_len)

    shape(q, 'b (g hkv) n d', hkv = kv_heads)
    assert 1 <= dim_qk <= max_dim and 1 <= dim_v <= max_dim
    return k, v, batch, heads, kv_heads, q_len, k_len, dim_qk, dim_v

def prepare_lucid_decode(
    q_new: Tensor, k_new: Tensor, v_new: Tensor, k_past: Tensor, y_past: Tensor, beta_new: Tensor | None,
    *,
    scale: float | None, precond_scale: float | None, chunk_size: int | None, cache_pos: int | None,
    gqa_mod_layout: bool, num_splits: int | None, max_dim: int,
    max_gqa: int | None = None, require_same_dim: bool = False
) -> tuple[LucidDecodePlan | None, tuple[Tensor, Tensor] | None]:
    q_new, k_new, v_new, k_past, y_past = (t.contiguous() for t in (q_new, k_new, v_new, k_past, y_past))
    batch, heads, _, dim_k = shape(q_new, 'b h 1 d')
    _, kv_heads, past_len, _ = shape(k_past, 'b hkv l d', b = batch, d = dim_k)
    dim_v = size(v_new, 'b hkv 1 [dv]', b = batch, hkv = kv_heads)

    shape(q_new, 'b (g hkv) 1 d', hkv = kv_heads)
    shape(k_new, 'b hkv 1 d', b = batch, hkv = kv_heads, d = dim_k)
    shape(y_past, 'b hkv l dv', b = batch, hkv = kv_heads, l = past_len, dv = dim_v)

    assert 1 <= dim_k <= max_dim and 1 <= dim_v <= max_dim
    if require_same_dim:
        assert dim_v == dim_k, f'expected dim_v == dim_k, got {dim_v} != {dim_k}'

    gqa_ratio = heads // kv_heads
    if exists(max_gqa):
        assert gqa_ratio <= max_gqa, f'gqa_ratio {gqa_ratio} > {max_gqa}'

    has_beta = exists(beta_new)
    if has_beta:
        assert beta_new.device == q_new.device
        assert is_shape(beta_new, 'b hkv 1', b = batch, hkv = kv_heads) or is_shape(beta_new, 'b hkv', b = batch, hkv = kv_heads)

    if past_len == 0:
        y0 = (v_new.float() * beta_new.float().reshape(batch, kv_heads, 1, 1)).to(v_new.dtype) if has_beta else v_new.clone()
        pattern = 'b hkv 1 d -> b (r hkv) 1 d' if gqa_mod_layout else 'b hkv 1 d -> b (hkv r) 1 d'
        return None, (repeat(y0, pattern, r = gqa_ratio), y0)

    assert not exists(chunk_size) or chunk_size > 0
    pos = default(cache_pos, past_len)
    chunk_start = max(0, past_len - (pos % chunk_size)) if exists(chunk_size) else 0
    splits = default(num_splits, max(1, min(ceil_div(past_len, 64), ceil_div(32, max(1, batch * kv_heads)), 32)))
    assert splits > 0, f'num_splits must be positive, got {splits}'

    device = q_new.device
    plan = LucidDecodePlan(
        q_new = q_new, k_new = k_new, v_new = v_new, k_past = k_past, y_past = y_past,
        batch = batch, heads = heads, kv_heads = kv_heads, past_len = past_len, dim_k = dim_k, dim_v = dim_v,
        has_beta = has_beta,
        chunk_start = chunk_start,
        attn_scale_log2 = float(default(scale, dim_k ** -0.5)) * LOG2E,
        precond_scale = float(default(precond_scale, dim_k ** -0.5)),
        splits = splits,
        precond_partials = torch.empty((batch * kv_heads, splits, dim_v), dtype = torch.float32, device = device),
        out_partials = torch.empty((batch * heads, splits, dim_v), dtype = torch.float32, device = device),
        max_partials = torch.empty((batch * heads, splits), dtype = torch.float32, device = device),
        sum_partials = torch.empty((batch * heads, splits), dtype = torch.float32, device = device),
        out = torch.empty((batch, heads, 1, dim_v), dtype = q_new.dtype, device = device),
        y_new_out = torch.empty_like(v_new)
    )
    return plan, None
