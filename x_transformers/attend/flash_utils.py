from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

import einx
from einops import rearrange, reduce, repeat, einsum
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
    'dual_rotary_pos_emb',
    'dual_polar_pos_emb',
    'rel_pos_emb_max_past',
    'pos_emb_prefix_kv'
)

# bundles

@dataclass(frozen = True)
class DualRotaryPosEmb:
    """Two-lane fused rotary positional embedding: intra-modality (same span) + inter-modality (cross span)."""
    q_intra: Tensor | tuple[Tensor, Tensor | float | None]
    k_intra: Tensor | tuple[Tensor, Tensor | float | None]
    q_inter: Tensor | tuple[Tensor, Tensor | float | None]
    k_inter: Tensor | tuple[Tensor, Tensor | float | None]
    q_span_ids: Tensor
    k_span_ids: Tensor

@dataclass(frozen = True)
class DualPolarPosEmb:
    """Two-lane fused polar positional embedding (PoPE): intra-modality (same span) + inter-modality (cross span)."""
    q_intra: Tensor | tuple[Tensor, Tensor | None]
    k_intra: Tensor | tuple[Tensor, Tensor | None]
    q_inter: Tensor | tuple[Tensor, Tensor | None]
    k_inter: Tensor | tuple[Tensor, Tensor | None]
    q_span_ids: Tensor
    k_span_ids: Tensor
    q_intra_bias_ids: Tensor | None = None

@dataclass(frozen = True)
class PreparedPosEmb:
    tensors: tuple[Tensor | None, ...] = (None, None, None, None, None, None)
    span_tensors: tuple[Tensor | None, Tensor | None] = (None, None)
    bias_id_tensor: Tensor | None = None
    has_rotary: bool = False
    has_dual_rotary: bool = False
    has_pope: bool = False
    has_dual_pope: bool = False
    has_pope_bias: bool = False
    has_pope_inter_bias: bool = False
    pope_intra_bias_mode: int = 0
    num_intra_biases: int = 0
    has_rel_proj: bool = False
    q_pos_batched: bool = False
    k_pos_batched: bool = False
    q_span_batched: bool = False
    k_span_batched: bool = False
    q_bias_batched: bool = False
    pos_q_sb: int = 0
    pos_k_sb: int = 0
    span_q_sb: int = 0
    span_k_sb: int = 0
    bias_id_q_sb: int = 0
    rel_r: int = 0
    rel_max_dist: int = 0
    prefix_kv: int = 0
    pos_max_past: int = -1
    has_pos_cutoff: bool = False
    pope_bias_meta: tuple[torch.Size, torch.dtype] | None = None
    pope_inter_bias_meta: tuple[torch.Size, torch.dtype] | None = None
    rel_w_meta: tuple[torch.Size, torch.dtype] | None = None
    rel_bank_meta: tuple[torch.Size, torch.dtype] | None = None

    @property
    def has_qk_pos_cutoff(self) -> bool:
        return self.has_pos_cutoff and (self.has_rotary or self.has_dual_rotary or self.has_pope or self.has_dual_pope)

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
    out_val, vjp_g = torch.func.vjp(vjp_dot, g_zero)
    return vjp_g(torch.ones_like(out_val))[0]

@lru_cache(maxsize = 16)
def _cached_dummy_buffers(device_type: str, device_index: int | None) -> tuple[Tensor, Tensor]:
    device = torch.device(device_type) if not exists(device_index) else torch.device(device_type, device_index)
    return torch.empty(1, dtype = torch.uint8, device = device), torch.empty(1, dtype = torch.float32, device = device)

def dummy_buffers(device: torch.device) -> tuple[Tensor, Tensor]:
    idx = torch.cuda.current_device() if (not exists(device.index) and device.type == 'cuda') else device.index
    return _cached_dummy_buffers(device.type, idx)

@lru_cache(maxsize = 16)
def _cached_dummy_i32(device_type: str, device_index: int | None) -> Tensor:
    device = torch.device(device_type) if not exists(device_index) else torch.device(device_type, device_index)
    return torch.full((1,), -1, dtype = torch.int32, device = device)

def dummy_i32_buffer(device: torch.device) -> Tensor:
    idx = torch.cuda.current_device() if (not exists(device.index) and device.type == 'cuda') else device.index
    return _cached_dummy_i32(device.type, idx)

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

def unpack_dual_polar_biases(dual_polar_pos_emb: DualPolarPosEmb | None) -> tuple[Tensor | None, Tensor | None]:
    if not exists(dual_polar_pos_emb):
        return None, None
    _, intra_bias = unpack_polar_pair(dual_polar_pos_emb.q_intra)
    _, inter_bias = unpack_polar_pair(dual_polar_pos_emb.q_inter)
    return intra_bias, inter_bias

def normalize_pope_bias(bias: Tensor, heads: int, dim_qk: int, device: torch.device, multi: bool = False) -> tuple[Tensor, int]:
    assert bias.device == device and bias.is_floating_point(), f'polar bias must be float on {device}'
    raw_bias = unwrap_primal(bias)

    if multi:
        if is_shape(raw_bias, 'm h 1 d', h = heads, d = dim_qk):
            multi_bias = rearrange(raw_bias, 'm h 1 d -> m h d')
        else:
            multi_bias = raw_bias

        num_modalities, _, _ = shape(multi_bias, 'm h d', h = heads, d = dim_qk)
        assert num_modalities >= 1, f'invalid multi polar bias shape {tuple(raw_bias.shape)}'
        return multi_bias.float(), int(num_modalities)

    bias_2d = rearrange(raw_bias, 'h 1 d -> h d') if is_shape(raw_bias, 'h 1 d') else raw_bias
    shape(bias_2d, 'h d', h = heads, d = dim_qk)
    return bias_2d.float(), 1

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

def normalize_span_ids_2d(
    span_ids: Tensor,
    batch: int,
    seq_len: int,
    device: torch.device,
    prefix_pad: int = 0,
    finalize: Callable[[Tensor], Tensor] | None = None
) -> tuple[Tensor, int, bool]:
    assert span_ids.device == device and not span_ids.is_floating_point() and span_ids.dtype != torch.bool, (
        f'span_ids must be an integer tensor on {device}, got {span_ids.dtype} on {span_ids.device}'
    )

    with raw_kernel_context():
        span_ids_i32 = unwrap_primal(span_ids).to(dtype = torch.int32)

        if is_shape(span_ids_i32, 'n'):
            span_ids_i32 = rearrange(span_ids_i32, 'n -> 1 n')

        span_batch, span_len = shape(span_ids_i32, 'b n')
        assert span_batch in (1, batch) and span_len >= seq_len, (
            f'invalid span_ids shape {tuple(span_ids_i32.shape)} for batch={batch}, seq_len={seq_len}'
        )

        span_ids_i32 = slice_right_at_dim(span_ids_i32, seq_len, dim = -1)
        if prefix_pad > 0:
            span_ids_i32 = pad_left_at_dim(span_ids_i32, prefix_pad, dim = -1, value = -1)

        finalize_fn = finalize if exists(finalize) else to_contiguous
        is_batched = span_batch > 1
        batch_stride = (seq_len + prefix_pad) if is_batched else 0
        return finalize_fn(span_ids_i32), batch_stride, is_batched

def prepare_pope_freqs(freqs: Tensor, batch: int, seq_len: int, dim_qk: int, device: torch.device, prefix_pad: int = 0) -> Tensor:
    assert not freqs.requires_grad, 'polar freqs must not require grad'
    freqs_3d = normalize_freqs_3d(unwrap_primal(freqs), batch, device)
    _, freqs_len, freqs_dim = shape(freqs_3d, 'b n d')
    assert freqs_dim == dim_qk, f'polar freqs dim {freqs_dim} != dim_qk {dim_qk}'
    assert seq_len == 0 or freqs_len >= seq_len, f'polar freqs len {freqs_len} < seq_len {seq_len}'

    freqs_slice = slice_right_at_dim(freqs_3d, seq_len, dim = -2).float()
    return pad_left_at_dim(freqs_slice, prefix_pad, dim = -2, value = 0.) if prefix_pad > 0 else freqs_slice

def extract_tail_phase(freqs: Tensor, max_past: int) -> Tensor:
    seq_len = size(freqs, 'b [n] d')
    if max_past <= 0 or seq_len <= 1:
        return torch.zeros_like(freqs[:, :1, :])
    if max_past < seq_len:
        return freqs[:, max_past:max_past + 1, :] - freqs[:, :1, :]
    return (freqs[:, 1:2, :] - freqs[:, :1, :]) * float(max_past)

def build_rotary_tail_cos_sin(
    emb, batch: int, dim_qk_pad: int, max_past: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    freqs, _ = unpack_rotary_pair(emb)
    with raw_kernel_context():
        half_freqs = normalize_freqs_3d(unwrap_primal(freqs), batch, device)[..., ::2].float()
        tail_phase = extract_tail_phase(half_freqs, max_past)
        return (
            pad_right_at_dim_to(tail_phase.cos(), dim_qk_pad // 2, value = 1.),
            pad_right_at_dim_to(tail_phase.sin(), dim_qk_pad // 2, value = 0.),
        )

def is_valid_rel_pos_emb_max_past(val) -> bool:
    return val is None or (isinstance(val, int) and not isinstance(val, bool) and val >= 0)

def rotary_has_non_unit_scale(emb) -> bool:
    if not exists(emb):
        return False
    _, scale = unpack_rotary_pair(emb)
    return exists(scale) and (torch.is_tensor(scale) or float(scale) != 1.0)

def any_rotary_non_unit_scale(rotary_pos_emb = None, context_rotary_pos_emb = None, dual_rotary_pos_emb = None) -> bool:
    if rotary_has_non_unit_scale(rotary_pos_emb) or rotary_has_non_unit_scale(context_rotary_pos_emb):
        return True
    if not exists(dual_rotary_pos_emb):
        return False
    return any(rotary_has_non_unit_scale(lane) for lane in (
        dual_rotary_pos_emb.q_intra, dual_rotary_pos_emb.k_intra,
        dual_rotary_pos_emb.q_inter, dual_rotary_pos_emb.k_inter,
    ))

def assert_valid_pos_cutoff(
    rel_pos_emb_max_past: int | None,
    *,
    causal: bool,
    talking_heads: bool = False,
    score_mode: int = SCORE_MODE_DOT,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    dual_rotary_pos_emb = None,
    dual_polar_pos_emb = None
):
    if exists(rel_pos_emb_max_past):
        assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
            f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
        )
        assert causal, 'rel_pos_emb_max_past requires causal = True'
        assert not talking_heads, 'rel_pos_emb_max_past is not supported with talking heads'
        if score_mode != SCORE_MODE_DOT:
            assert not any_rotary_non_unit_scale(rotary_pos_emb, context_rotary_pos_emb, dual_rotary_pos_emb), (
                'rel_pos_emb_max_past with non-unit rotary scale requires standard dot-product attention'
            )
    if score_mode != SCORE_MODE_DOT and exists(dual_rotary_pos_emb):
        assert not any_rotary_non_unit_scale(dual_rotary_pos_emb = dual_rotary_pos_emb), (
            'dual_rotary_pos_emb with non-unit rotary scale requires standard dot-product attention'
        )

def match_batch(tensor: Tensor, batch: int) -> Tensor:
    return tensor if size(tensor, '[b] ...') == batch else repeat(tensor, '1 ... -> b ...', b = batch)

def pack_dual_lanes(intra: Tensor, inter: Tensor, tail: Tensor | None = None) -> tuple[Tensor, int, bool]:
    packed_batch = max(size(intra, '[b] n d'), size(inter, '[b] n d'))
    intra_matched = match_batch(intra, packed_batch)
    inter_matched = match_batch(inter, packed_batch)

    if exists(tail):
        packed = torch.cat((intra_matched, inter_matched, match_batch(tail, packed_batch)), dim = 1)
    else:
        packed = rearrange([intra_matched, inter_matched], 'l b n d -> b l n d')

    batch_stride = (packed.numel() // packed_batch) if packed_batch > 1 else 0
    return packed, batch_stride, packed_batch > 1

def prepare_pos_emb(
    rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias,
    batch: int, heads: int, q_len: int, k_len: int, dim_qk: int, dim_qk_pad: int,
    prefix_kv: int, device: torch.device,
    *,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    finalize: Callable[[Tensor], Tensor] | None = None,
    transpose_rel_w: bool = False
) -> PreparedPosEmb:
    assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
        f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
    )
    finalize_fn = finalize if exists(finalize) else to_contiguous
    polar_freqs, polar_bias = unpack_polar_pair(polar_pos_emb)
    rel_weights, rel_bank = rel_proj_pos_bias if exists(rel_proj_pos_bias) else (None, None)

    pos_q0 = pos_q1 = pos_k0 = pos_k1 = rel_weights_float = rel_bank_float = None
    q_span_i32 = k_span_i32 = q_bias_i32 = None
    pope_bias_meta = pope_inter_bias_meta = rel_w_meta = rel_bank_meta = None
    q_batched = k_batched = q_span_batched = k_span_batched = q_bias_batched = False
    pos_q_sb = pos_k_sb = span_q_sb = span_k_sb = bias_id_q_sb = num_basis = max_dist = 0
    pope_intra_bias_mode = num_intra_biases = 0
    has_pope_inter_bias = False

    has_rotary, has_dual_rotary, has_pope, has_dual_pope, has_rel_proj = (
        exists(rotary_pos_emb), exists(dual_rotary_pos_emb), exists(polar_freqs), exists(dual_polar_pos_emb), exists(rel_weights)
    )
    any_pos = has_rotary or has_dual_rotary or has_pope or has_dual_pope or has_rel_proj
    has_pos_cutoff = exists(rel_pos_emb_max_past) and any_pos and (rel_pos_emb_max_past < k_len - 1)
    pos_max_past = int(rel_pos_emb_max_past) if has_pos_cutoff else -1
    has_qk_cutoff = has_pos_cutoff and (has_rotary or has_dual_rotary or has_pope or has_dual_pope)

    assert int(has_rotary) + int(has_dual_rotary) + int(has_pope) + int(has_dual_pope) <= 1, (
        'rotary_pos_emb, dual_rotary_pos_emb, polar_pos_emb, and dual_polar_pos_emb are mutually exclusive'
    )

    if has_rotary or has_dual_rotary or has_pope or has_dual_pope:
        assert 0 <= prefix_kv <= k_len, f'invalid pos_emb_prefix_kv={prefix_kv} for k_len={k_len}'

    seq_k = k_len - prefix_kv

    if has_dual_rotary:
        q_intra_cos, q_intra_sin, _, _ = build_rotary_cos_sin(dual_rotary_pos_emb.q_intra, batch, q_len, dim_qk, dim_qk_pad, device)
        q_inter_cos, q_inter_sin, _, _ = build_rotary_cos_sin(dual_rotary_pos_emb.q_inter, batch, q_len, dim_qk, dim_qk_pad, device)
        pos_q0, pos_q_sb, q_batched = pack_dual_lanes(q_intra_cos, q_inter_cos)
        pos_q1, _, _ = pack_dual_lanes(q_intra_sin, q_inter_sin)
        pos_q0, pos_q1 = finalize_fn(pos_q0), finalize_fn(pos_q1)

        k_intra_cos, k_intra_sin, _, _ = build_rotary_cos_sin(dual_rotary_pos_emb.k_intra, batch, seq_k, dim_qk, dim_qk_pad, device, invert_scale = True, prefix_pad = prefix_kv)
        k_inter_cos, k_inter_sin, _, _ = build_rotary_cos_sin(dual_rotary_pos_emb.k_inter, batch, seq_k, dim_qk, dim_qk_pad, device, invert_scale = True, prefix_pad = prefix_kv)
        tail_cos, tail_sin = build_rotary_tail_cos_sin(dual_rotary_pos_emb.k_inter, batch, dim_qk_pad, pos_max_past, device) if has_qk_cutoff else (None, None)
        pos_k0, pos_k_sb, k_batched = pack_dual_lanes(k_intra_cos, k_inter_cos, tail_cos)
        pos_k1, _, _ = pack_dual_lanes(k_intra_sin, k_inter_sin, tail_sin)
        pos_k0, pos_k1 = finalize_fn(pos_k0), finalize_fn(pos_k1)

        q_span_i32, span_q_sb, q_span_batched = normalize_span_ids_2d(dual_rotary_pos_emb.q_span_ids, batch, q_len, device, prefix_pad = 0, finalize = finalize_fn)
        k_span_i32, span_k_sb, k_span_batched = normalize_span_ids_2d(dual_rotary_pos_emb.k_span_ids, batch, seq_k, device, prefix_pad = prefix_kv, finalize = finalize_fn)
    elif has_dual_pope:
        q_intra_raw, intra_bias = unpack_polar_pair(dual_polar_pos_emb.q_intra)
        k_intra_raw, _ = unpack_polar_pair(dual_polar_pos_emb.k_intra)
        q_inter_raw, inter_bias = unpack_polar_pair(dual_polar_pos_emb.q_inter)
        k_inter_raw, _ = unpack_polar_pair(dual_polar_pos_emb.k_inter)

        with raw_kernel_context():
            q_intra_freqs = prepare_pope_freqs(q_intra_raw, batch, q_len, dim_qk, device)
            q_inter_freqs = prepare_pope_freqs(q_inter_raw, batch, q_len, dim_qk, device)
            pos_q0, pos_q_sb, q_batched = pack_dual_lanes(q_intra_freqs, q_inter_freqs)
            pos_q0 = finalize_fn(pos_q0)

            k_intra_freqs = prepare_pope_freqs(k_intra_raw, batch, seq_k, dim_qk, device, prefix_pad = prefix_kv)
            k_inter_freqs = prepare_pope_freqs(k_inter_raw, batch, seq_k, dim_qk, device, prefix_pad = prefix_kv)
            tail_phase = extract_tail_phase(normalize_freqs_3d(unwrap_primal(k_inter_raw), batch, device).float(), pos_max_past) if has_qk_cutoff else None
            pos_k0, pos_k_sb, k_batched = pack_dual_lanes(k_intra_freqs, k_inter_freqs, tail_phase)
            pos_k0 = finalize_fn(pos_k0)

        if exists(intra_bias):
            multi_intra = exists(dual_polar_pos_emb.q_intra_bias_ids)
            pope_bias_meta = tensor_meta(intra_bias)
            with raw_kernel_context():
                bias_float, num_intra_biases = normalize_pope_bias(intra_bias, heads, dim_qk, device, multi = multi_intra)
                pos_q1 = finalize_fn(bias_float)
            pope_intra_bias_mode = 2 if multi_intra else 1
            if multi_intra:
                q_bias_i32, bias_id_q_sb, q_bias_batched = normalize_span_ids_2d(
                    dual_polar_pos_emb.q_intra_bias_ids, batch, q_len, device, prefix_pad = 0, finalize = finalize_fn
                )

        if exists(inter_bias):
            pope_inter_bias_meta = tensor_meta(inter_bias)
            with raw_kernel_context():
                bias_float, _ = normalize_pope_bias(inter_bias, heads, dim_qk, device, multi = False)
                pos_k1 = finalize_fn(bias_float)
            has_pope_inter_bias = True

        q_span_i32, span_q_sb, q_span_batched = normalize_span_ids_2d(dual_polar_pos_emb.q_span_ids, batch, q_len, device, prefix_pad = 0, finalize = finalize_fn)
        k_span_i32, span_k_sb, k_span_batched = normalize_span_ids_2d(dual_polar_pos_emb.k_span_ids, batch, seq_k, device, prefix_pad = prefix_kv, finalize = finalize_fn)
    elif has_rotary:
        pos_q0, pos_q1, pos_q_sb, q_batched = build_rotary_cos_sin(rotary_pos_emb, batch, q_len, dim_qk, dim_qk_pad, device, finalize = finalize_fn)
        k_rotary_emb = default(context_rotary_pos_emb, rotary_pos_emb)
        k_cos, k_sin, pos_k_sb, k_batched = build_rotary_cos_sin(
            k_rotary_emb, batch, seq_k, dim_qk, dim_qk_pad, device,
            invert_scale = True, prefix_pad = prefix_kv, finalize = None if has_qk_cutoff else finalize_fn
        )
        if has_qk_cutoff:
            tail_cos, tail_sin = build_rotary_tail_cos_sin(k_rotary_emb, batch, dim_qk_pad, pos_max_past, device)
            k_batch = size(k_cos, '[b] n m')
            pos_k0 = finalize_fn(torch.cat((k_cos, match_batch(tail_cos, k_batch)), dim = -2))
            pos_k1 = finalize_fn(torch.cat((k_sin, match_batch(tail_sin, k_batch)), dim = -2))
            pos_k_sb = (k_len + 1) * (dim_qk_pad // 2) if k_batched else 0
        else:
            pos_k0, pos_k1 = k_cos, k_sin
    elif has_pope:
        assert not polar_freqs.requires_grad, 'polar freqs must not require grad'
        with raw_kernel_context():
            freqs = normalize_freqs_3d(unwrap_primal(polar_freqs), batch, device)
            freqs_batch, freqs_len, freqs_dim = shape(freqs, 'b n d')
            assert freqs_dim == dim_qk, f'polar freqs dim {freqs_dim} != dim_qk {dim_qk}'
            assert freqs_len >= q_len and (seq_k == 0 or freqs_len >= seq_k), f'polar freqs len {freqs_len} too short'

            pos_q0 = finalize_fn(slice_right_at_dim(freqs, q_len, dim = -2).float())
            k_freqs = slice_right_at_dim(freqs, seq_k, dim = -2).float()
            k_padded = pad_left_at_dim(k_freqs, prefix_kv, dim = -2, value = 0.) if prefix_kv > 0 else k_freqs
            if has_qk_cutoff:
                tail_phase = extract_tail_phase(freqs.float(), pos_max_past)
                pos_k0 = finalize_fn(torch.cat((k_padded, tail_phase), dim = -2))
                k_rows = k_len + 1
            else:
                pos_k0 = finalize_fn(k_padded)
                k_rows = k_len

            q_batched = k_batched = freqs_batch > 1
            pos_q_sb = q_len * dim_qk if q_batched else 0
            pos_k_sb = k_rows * dim_qk if k_batched else 0

        if exists(polar_bias):
            pope_bias_meta = tensor_meta(polar_bias)
            with raw_kernel_context():
                bias_float, _ = normalize_pope_bias(polar_bias, heads, dim_qk, device, multi = False)
                pos_q1 = finalize_fn(bias_float)
            pope_intra_bias_mode = 1
            num_intra_biases = 1

    if has_rel_proj:
        assert rel_weights.device == device and rel_bank.device == device, f'rel_proj_pos_bias must be on {device}'
        assert rel_weights.is_floating_point() and rel_bank.is_floating_point(), 'rel_proj_pos_bias must be floating point'

        _, _, _, num_basis = shape(rel_weights, 'b h n r', b = batch, h = heads, n = q_len)
        _, max_dist = shape(rel_bank, 'r d', r = num_basis)
        assert num_basis >= 1 and max_dist >= 1

        rel_w_meta, rel_bank_meta = tensor_meta(rel_weights), tensor_meta(rel_bank)
        with raw_kernel_context():
            rel_weights_raw = unwrap_primal(rel_weights)
            rel_weights_float = finalize_fn((rearrange(rel_weights_raw, 'b h n r -> b h r n') if transpose_rel_w else rel_weights_raw).float())
            rel_bank_float = finalize_fn(unwrap_primal(rel_bank).float())

    return PreparedPosEmb(
        tensors = (pos_q0, pos_q1, pos_k0, pos_k1, rel_weights_float, rel_bank_float),
        span_tensors = (q_span_i32, k_span_i32),
        bias_id_tensor = q_bias_i32,
        has_rotary = has_rotary,
        has_dual_rotary = has_dual_rotary,
        has_pope = has_pope,
        has_dual_pope = has_dual_pope,
        has_pope_bias = (has_pope and exists(pos_q1)) or (has_dual_pope and (pope_intra_bias_mode > 0 or has_pope_inter_bias)),
        has_pope_inter_bias = has_pope_inter_bias,
        pope_intra_bias_mode = pope_intra_bias_mode,
        num_intra_biases = num_intra_biases,
        has_rel_proj = has_rel_proj,
        q_pos_batched = q_batched,
        k_pos_batched = k_batched,
        q_span_batched = q_span_batched,
        k_span_batched = k_span_batched,
        q_bias_batched = q_bias_batched,
        pos_q_sb = pos_q_sb,
        pos_k_sb = pos_k_sb,
        span_q_sb = span_q_sb,
        span_k_sb = span_k_sb,
        bias_id_q_sb = bias_id_q_sb,
        rel_r = num_basis,
        rel_max_dist = max_dist,
        prefix_kv = int(prefix_kv),
        pos_max_past = pos_max_past,
        has_pos_cutoff = has_pos_cutoff,
        pope_bias_meta = pope_bias_meta,
        pope_inter_bias_meta = pope_inter_bias_meta,
        rel_w_meta = rel_w_meta,
        rel_bank_meta = rel_bank_meta
    )

def rotate_qk_tensor(tensor: Tensor, cos: Tensor, sin: Tensor, dim_qk: int, dim_qk_pad: int) -> Tensor:
    x0, x1 = rearrange(pad_right_at_dim_to(tensor.float(), dim_qk_pad), 'b h n (m r) -> r b h n m', r = 2)
    cos, sin = rearrange(cos, 'b n m -> b 1 n m'), rearrange(sin, 'b n m -> b 1 n m')
    rotated = torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim = -1)
    return slice_left_at_dim(rearrange(rotated, 'b h n m r -> b h n (m r)'), dim_qk).to(tensor.dtype)

@dataclass(frozen = True)
class TiledPosQK:
    q_f: Tensor | None = None
    k_f: Tensor | None = None
    q_intra: Tensor | None = None
    q_inter: Tensor | None = None
    k_intra: Tensor | None = None
    k_inter: Tensor | None = None
    q_span_ids: Tensor | None = None
    k_span_ids: Tensor | None = None
    q_tail: Tensor | None = None
    k_tail: Tensor | None = None

    @property
    def is_dual(self) -> bool:
        return exists(self.q_intra)

def expand_kv_heads_gqa(tensor: Tensor, heads: int, gqa_mod_layout: bool) -> Tensor:
    kv_heads = size(tensor, 'b [hkv] n d')
    if kv_heads == heads:
        return tensor
    pattern = 'b hkv n d -> b (g hkv) n d' if gqa_mod_layout else 'b hkv n d -> b (hkv g) n d'
    return repeat(tensor, pattern, g = heads // kv_heads)

def pope_bias_to_4d(bias: Tensor) -> Tensor:
    return rearrange(bias, 'h d -> 1 h 1 d') if is_shape(bias, 'h d') else rearrange(bias, 'h 1 d -> 1 h 1 d')

def subtract_pope_bias(theta: Tensor, bias: Tensor | None, bias_ids: Tensor | None = None) -> Tensor:
    if not exists(bias):
        return theta
    if exists(bias_ids):
        per_modality_bias = rearrange(bias.float(), 'm h 1 d -> m h d') if is_shape(bias, 'm h 1 d') else bias.float()
        token_bias = rearrange(per_modality_bias[bias_ids.clamp(min = 0).long()], 'b n h d -> b h n d')
        return theta - token_bias.masked_fill(rearrange(bias_ids < 0, 'b n -> b 1 n 1'), 0.0)
    return theta - pope_bias_to_4d(bias).float()

def prepare_tiled_qk_pos(
    q: Tensor, k: Tensor,
    polar_bias: Tensor | None, polar_inter_bias: Tensor | None,
    pos: PreparedPosEmb, pos_tensors: tuple[Tensor | None, ...],
    heads: int, gqa_mod_layout: bool
) -> TiledPosQK:
    k_len = size(k, 'b hkv [n] d')
    dim_qk = size(q, 'b h n [d]')
    q_raw = q.float()
    k_raw = expand_kv_heads_gqa(k.float(), heads, gqa_mod_layout)

    q_f = k_f = q_intra = q_inter = k_intra = k_inter = q_span_ids = k_span_ids = None

    if pos.has_dual_rotary:
        q_cos, q_sin, k_cos, k_sin = pos_tensors[:4]
        dim_pad = size(q_cos, '... [m]') * 2

        q_intra = rotate_qk_tensor(q_raw, q_cos[:, 0], q_sin[:, 0], dim_qk, dim_pad)
        q_inter = rotate_qk_tensor(q_raw, q_cos[:, 1], q_sin[:, 1], dim_qk, dim_pad)

        k_intra_cos, k_inter_cos = (k_cos[:, :k_len], k_cos[:, k_len : 2 * k_len]) if pos.has_qk_pos_cutoff else (k_cos[:, 0], k_cos[:, 1])
        k_intra_sin, k_inter_sin = (k_sin[:, :k_len], k_sin[:, k_len : 2 * k_len]) if pos.has_qk_pos_cutoff else (k_sin[:, 0], k_sin[:, 1])
        k_intra = rotate_qk_tensor(k_raw, k_intra_cos, k_intra_sin, dim_qk, dim_pad)
        k_inter = rotate_qk_tensor(k_raw, k_inter_cos, k_inter_sin, dim_qk, dim_pad)
        q_span_ids, k_span_ids = pos.span_tensors
    elif pos.has_dual_pope:
        q_freqs, k_freqs = pos_tensors[0], pos_tensors[2]
        intra_bias_ids = pos.bias_id_tensor if pos.pope_intra_bias_mode == 2 else None
        theta_q_intra = subtract_pope_bias(rearrange(q_freqs[:, 0], 'b n d -> b 1 n d'), polar_bias, intra_bias_ids)
        theta_q_inter = subtract_pope_bias(rearrange(q_freqs[:, 1], 'b n d -> b 1 n d'), polar_inter_bias)

        k_intra_freqs, k_inter_freqs = (k_freqs[:, :k_len], k_freqs[:, k_len : 2 * k_len]) if pos.has_qk_pos_cutoff else (k_freqs[:, 0], k_freqs[:, 1])
        theta_k_intra = rearrange(k_intra_freqs, 'b n d -> b 1 n d')
        theta_k_inter = rearrange(k_inter_freqs, 'b n d -> b 1 n d')

        q_mag, k_mag = F.softplus(q_raw), F.softplus(k_raw)
        q_intra = torch.cat((q_mag * theta_q_intra.cos(), q_mag * theta_q_intra.sin()), dim = -1)
        q_inter = torch.cat((q_mag * theta_q_inter.cos(), q_mag * theta_q_inter.sin()), dim = -1)
        k_intra = torch.cat((k_mag * theta_k_intra.cos(), k_mag * theta_k_intra.sin()), dim = -1)
        k_inter = torch.cat((k_mag * theta_k_inter.cos(), k_mag * theta_k_inter.sin()), dim = -1)
        q_span_ids, k_span_ids = pos.span_tensors
    elif pos.has_rotary:
        dim_pad = size(pos_tensors[0], 'b n [m]') * 2
        q_f = rotate_qk_tensor(q_raw, pos_tensors[0], pos_tensors[1], dim_qk, dim_pad)
        k_f = rotate_qk_tensor(k_raw, pos_tensors[2][:, :k_len], pos_tensors[3][:, :k_len], dim_qk, dim_pad)
    elif pos.has_pope:
        theta_q = subtract_pope_bias(rearrange(pos_tensors[0], 'b n d -> b 1 n d'), polar_bias)
        theta_k = rearrange(pos_tensors[2][:, :k_len], 'b n d -> b 1 n d')
        q_mag, k_mag = F.softplus(q_raw), F.softplus(k_raw)
        q_f = torch.cat((q_mag * theta_q.cos(), q_mag * theta_q.sin()), dim = -1)
        k_f = torch.cat((k_mag * theta_k.cos(), k_mag * theta_k.sin()), dim = -1)
    else:
        q_f, k_f = q_raw, k_raw

    q_tail = k_tail = None
    if pos.has_qk_pos_cutoff:
        if pos.has_pope or pos.has_dual_pope:
            tail_bias = polar_bias if pos.has_pope else polar_inter_bias
            tail_phase = subtract_pope_bias(rearrange(pos_tensors[2][:, -1:], 'b 1 d -> b 1 1 d'), tail_bias)
            q_mag, k_mag = F.softplus(q_raw), F.softplus(k_raw)
            q_tail = torch.cat((q_mag * tail_phase.cos(), q_mag * tail_phase.sin()), dim = -1)
            k_tail = torch.cat((k_mag, torch.zeros_like(k_mag)), dim = -1)
        else:
            dim_pad = size(pos_tensors[0], '... [m]') * 2
            q_tail = rotate_qk_tensor(q_raw, pos_tensors[2][:, -1:], pos_tensors[3][:, -1:], dim_qk, dim_pad)
            k_tail = k_raw

    return TiledPosQK(
        q_f = q_f, k_f = k_f,
        q_intra = q_intra, q_inter = q_inter,
        k_intra = k_intra, k_inter = k_inter,
        q_span_ids = q_span_ids, k_span_ids = k_span_ids,
        q_tail = q_tail, k_tail = k_tail
    )

def materialize_rel_proj_bias(
    rel_proj_pos_bias: tuple[Tensor, Tensor], q_len: int, k_len: int, prefix_kv: int,
    *, max_past: int | None = None
) -> Tensor:
    weights, bank = rel_proj_pos_bias
    batch, heads, _, _ = shape(weights, 'b h n r')
    max_dist = size(bank, 'r [d]')

    pos_q = torch.arange(q_len, device = weights.device) + (k_len - q_len)
    pos_k = torch.arange(k_len, device = weights.device)
    rel_dist = einx.subtract('i, j -> i j', pos_q, pos_k)

    valid = (rearrange(pos_k, 'j -> 1 j') >= prefix_kv) & (rel_dist >= 0) & (rel_dist < max_dist)
    if exists(max_past):
        valid = valid & (rel_dist <= max_past)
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
    if mask.ndim == 2:
        if mask.shape[1] != key_len:
            return False
        return mask.shape[0] in (1, batch, q_len)
    if mask.ndim == 3:
        if mask.shape[1] != q_len or mask.shape[2] != key_len:
            return False
        m0 = mask.shape[0]
        if m0 == 1:
            return True
        if m0 == batch == heads:
            return False
        return m0 in (batch, heads)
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

def is_valid_span_ids_tensor(tensor: Tensor, batch: int, seq_len: int, device: torch.device) -> bool:
    if not torch.is_tensor(tensor) or tensor.device != device or tensor.is_floating_point() or tensor.dtype == torch.bool:
        return False
    if is_shape(tensor, 'n'):
        return size(tensor, '[n]') >= seq_len
    return is_shape(tensor, 'b n') and size(tensor, '[b] n') in (1, batch) and size(tensor, 'b [n]') >= seq_len

def is_valid_pope_bias(bias: Tensor, heads: int, dim_qk: int, device: torch.device, multi: bool = False) -> bool:
    if not torch.is_tensor(bias) or bias.device != device or not bias.is_floating_point():
        return False
    if multi:
        if is_shape(bias, 'm h 1 d', h = heads, d = dim_qk):
            return size(bias, '[m] h 1 d') >= 1
        return is_shape(bias, 'm h d', h = heads, d = dim_qk) and size(bias, '[m] h d') >= 1
    return is_shape(bias, 'h d', h = heads, d = dim_qk) or is_shape(bias, 'h 1 d', h = heads, d = dim_qk)

def is_valid_rotary_entry(emb, batch: int, seq_len: int, dim_qk: int, device: torch.device) -> bool:
    freqs, scale = unpack_rotary_pair(emb)
    if not is_valid_freq_tensor(freqs, batch, device):
        return False
    freqs_len, rot_dim = shape(freqs, '... [n] [d]')
    if not (divisible_by(rot_dim, 2) and rot_dim <= dim_qk and (seq_len == 0 or freqs_len >= seq_len)):
        return False
    if torch.is_tensor(scale):
        if not is_valid_freq_tensor(scale, batch, device):
            return False
        scale_len, scale_dim = shape(scale, '... [n] [d]')
        return scale_dim == rot_dim and (seq_len == 0 or scale_len >= seq_len)
    return True

def is_valid_pope_freqs(freqs, batch: int, seq_len: int, dim_qk: int, device: torch.device) -> bool:
    if not exists(freqs) or not is_valid_freq_tensor(freqs, batch, device):
        return False
    freqs_len, freqs_dim = shape(freqs, '... [n] [d]')
    return freqs_dim == dim_qk and (seq_len == 0 or freqs_len >= seq_len)

def is_valid_pos_emb(
    batch: int, heads: int, q_len: int, key_len: int, dim_qk: int, device: torch.device,
    *,
    talking_heads: bool = False,
    allow_rel_proj_talking: bool = True,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    rel_proj_pos_bias = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0
) -> bool:
    if not is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past) or (exists(rel_pos_emb_max_past) and talking_heads):
        return False

    if (int(exists(rotary_pos_emb)) + int(exists(polar_pos_emb)) + int(exists(dual_rotary_pos_emb)) + int(exists(dual_polar_pos_emb)) > 1) or not (0 <= pos_emb_prefix_kv <= key_len):
        return False

    seq_k = key_len - pos_emb_prefix_kv

    if exists(dual_rotary_pos_emb):
        if talking_heads or not isinstance(dual_rotary_pos_emb, DualRotaryPosEmb):
            return False
        lane_entries = (
            (dual_rotary_pos_emb.q_intra, q_len), (dual_rotary_pos_emb.q_inter, q_len),
            (dual_rotary_pos_emb.k_intra, seq_k), (dual_rotary_pos_emb.k_inter, seq_k),
        )
        if not all(is_valid_rotary_entry(lane, batch, lane_len, dim_qk, device) for lane, lane_len in lane_entries):
            return False
        if not (is_valid_span_ids_tensor(dual_rotary_pos_emb.q_span_ids, batch, q_len, device) and is_valid_span_ids_tensor(dual_rotary_pos_emb.k_span_ids, batch, seq_k, device)):
            return False

    if exists(dual_polar_pos_emb):
        if talking_heads or not isinstance(dual_polar_pos_emb, DualPolarPosEmb):
            return False
        q_intra_freqs, intra_bias = unpack_polar_pair(dual_polar_pos_emb.q_intra)
        k_intra_freqs, _ = unpack_polar_pair(dual_polar_pos_emb.k_intra)
        q_inter_freqs, inter_bias = unpack_polar_pair(dual_polar_pos_emb.q_inter)
        k_inter_freqs, _ = unpack_polar_pair(dual_polar_pos_emb.k_inter)
        lane_freqs = ((q_intra_freqs, q_len), (q_inter_freqs, q_len), (k_intra_freqs, seq_k), (k_inter_freqs, seq_k))
        if not all(is_valid_pope_freqs(freqs, batch, lane_len, dim_qk, device) for freqs, lane_len in lane_freqs):
            return False
        multi_intra = exists(dual_polar_pos_emb.q_intra_bias_ids)
        if multi_intra and not is_valid_span_ids_tensor(dual_polar_pos_emb.q_intra_bias_ids, batch, q_len, device):
            return False
        if exists(intra_bias) and not is_valid_pope_bias(intra_bias, heads, dim_qk, device, multi = multi_intra):
            return False
        if exists(inter_bias) and not is_valid_pope_bias(inter_bias, heads, dim_qk, device, multi = False):
            return False
        if not (is_valid_span_ids_tensor(dual_polar_pos_emb.q_span_ids, batch, q_len, device) and is_valid_span_ids_tensor(dual_polar_pos_emb.k_span_ids, batch, seq_k, device)):
            return False

    if exists(rotary_pos_emb):
        k_rotary = default(context_rotary_pos_emb, rotary_pos_emb)
        if not (is_valid_rotary_entry(rotary_pos_emb, batch, q_len, dim_qk, device) and is_valid_rotary_entry(k_rotary, batch, seq_k, dim_qk, device)):
            return False

    if exists(polar_pos_emb):
        if talking_heads and dim_qk * 2 > 256:
            return False
        freqs, bias = unpack_polar_pair(polar_pos_emb)
        if not is_valid_pope_freqs(freqs, batch, max(q_len, seq_k), dim_qk, device):
            return False
        if exists(bias) and not is_valid_pope_bias(bias, heads, dim_qk, device):
            return False

    if exists(rel_proj_pos_bias):
        if (talking_heads and not allow_rel_proj_talking) or not (isinstance(rel_proj_pos_bias, tuple) and len(rel_proj_pos_bias) == 2):
            return False
        weights, bank = rel_proj_pos_bias
        if weights.device != device or bank.device != device or not (weights.is_floating_point() and bank.is_floating_point()):
            return False
        if not is_shape(weights, 'b h n r', b = batch, h = heads, n = q_len) or not is_shape(bank, 'r d', r = size(weights, 'b h n [r]')):
            return False
        if size(weights, 'b h n [r]') < 1 or size(bank, 'r [d]') < 1:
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
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0
) -> tuple[int, int, int, int, int] | None:
    if (l2_distance or l2_distance_antipodal) and exists(minkowski_curvature):
        return None
    if (minkowski_geodesic or minkowski_antipodal) and not exists(minkowski_curvature):
        return None
    non_dot = l2_distance or l2_distance_antipodal or exists(minkowski_curvature)
    if non_dot and exists(dual_rotary_pos_emb) and any_rotary_non_unit_scale(dual_rotary_pos_emb = dual_rotary_pos_emb):
        return None
    if exists(rel_pos_emb_max_past) and non_dot:
        if any_rotary_non_unit_scale(rotary_pos_emb, context_rotary_pos_emb, dual_rotary_pos_emb):
            return None

    if not is_shape(q, 'b h n d'):
        return None

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    if heads < 1:
        return None

    if not is_valid_minkowski_curvature(minkowski_curvature, heads, q.device):
        return None

    if not is_valid_cog_signed(cog_signed, heads, q.device):
        return None

    if is_shape(k, 'b nk d'):
        k, v = tuple(rearrange(t, 'b nk d -> b 1 nk d') for t in (k, v))

    if not is_shape(k, 'b hkv nk d', b = batch, d = dim_qk):
        return None

    _, kv_heads, key_len, _ = shape(k, 'b hkv nk d')

    if kv_heads < 1 or not divisible_by(heads, kv_heads) or not is_shape(v, 'b hkv nk dv', b = batch, hkv = kv_heads, nk = key_len):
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
        polar_pos_emb = polar_pos_emb, rel_proj_pos_bias = rel_proj_pos_bias,
        dual_rotary_pos_emb = dual_rotary_pos_emb, dual_polar_pos_emb = dual_polar_pos_emb,
        rel_pos_emb_max_past = rel_pos_emb_max_past,
        pos_emb_prefix_kv = pos_emb_prefix_kv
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

# cpu cutoff inference attention (unrotated kv cache + recent/tail split)

def apply_rotary_3d(tensor: Tensor, freqs_3d: Tensor, dim_qk: int, scale = 1., invert_scale: bool = False, prefix_pad: int = 0) -> Tensor:
    dim_qk_pad = round_up_multiple(dim_qk, 2)
    half_freqs = freqs_3d[..., ::2].float()

    if torch.is_tensor(scale):
        freq_scale = scale[..., ::2].float()
        freq_scale = freq_scale.reciprocal() if invert_scale else freq_scale
    else:
        freq_scale = (float(scale) ** -1.) if invert_scale else float(scale)

    cos = pad_right_at_dim_to(half_freqs.cos() * freq_scale, dim_qk_pad // 2, value = 1.)
    sin = pad_right_at_dim_to(half_freqs.sin() * freq_scale, dim_qk_pad // 2, value = 0.)

    if prefix_pad > 0:
        cos = pad_left_at_dim(cos, prefix_pad, dim = -2, value = 1.)
        sin = pad_left_at_dim(sin, prefix_pad, dim = -2, value = 0.)

    return rotate_qk_tensor(tensor, cos, sin, dim_qk, dim_qk_pad)

def pope_dot_product(q_mag: Tensor, theta_q: Tensor, k_mag: Tensor, theta_k: Tensor) -> Tensor:
    return (
        einsum(q_mag * theta_q.cos(), k_mag * theta_k.cos(), 'b h i d, b h j d -> b h i j')
        + einsum(q_mag * theta_q.sin(), k_mag * theta_k.sin(), 'b h i d, b h j d -> b h i j')
    )

def can_use_cpu_cutoff_inference(
    q: Tensor, k: Tensor, v: Tensor,
    *,
    training: bool = False,
    dropout: float = 0.,
    rel_pos_emb_max_past: int | None = None,
    talking_heads: bool = False,
    l2_distance: bool = False,
    l2_distance_antipodal: bool = False,
    minkowski_curvature = None,
    cog_signed = False,
    learned_distance_mlp = None,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    dual_rotary_pos_emb = None,
    **kwargs
) -> bool:
    if q.device.type != 'cpu' or k.device.type != 'cpu' or v.device.type != 'cpu':
        return False
    if training and (torch.is_grad_enabled() or dropout > 0.):
        return False
    if not exists(rel_pos_emb_max_past) or not is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past):
        return False
    if talking_heads or l2_distance_antipodal or exists(minkowski_curvature) or has_cog_signed(cog_signed) or exists(learned_distance_mlp):
        return False
    if l2_distance and any_rotary_non_unit_scale(rotary_pos_emb, context_rotary_pos_emb, dual_rotary_pos_emb):
        return False
    return True

def cpu_cutoff_inference_attention(
    q: Tensor, k: Tensor, v: Tensor,
    *,
    causal: bool = True,
    scale: float | None = None,
    key_mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    gqa_mod_layout: bool = True,
    l2_distance: bool = False,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    pos_emb_prefix_kv: int = 0,
    rel_pos_emb_max_past: int | None = None,
    **_unused
) -> Tensor:
    if is_shape(k, 'b n d'):
        k, v = rearrange(k, 'b n d -> b 1 n d'), rearrange(v, 'b n d -> b 1 n d')

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, _ = shape(k, 'b hkv n d', b = batch, d = dim_qk)
    dim_v = size(v, 'b hkv n [dv]', b = batch, hkv = kv_heads, n = k_len)
    device, out_dtype = q.device, q.dtype

    if q_len == 0 or k_len == 0:
        return torch.zeros((batch, heads, q_len, dim_v), device = device, dtype = out_dtype)

    assert causal and exists(rel_pos_emb_max_past) and is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past)
    cutoff = int(rel_pos_emb_max_past)
    prefix_kv = int(pos_emb_prefix_kv)
    seq_k = k_len - prefix_kv
    causal_offset = k_len - q_len
    score_scale = float(default(scale, dim_qk ** -0.5))

    # split keys at tail_end: keys < tail_end are strictly past cutoff for every query
    # and stay unrotated; keys >= tail_end hold at most q_len + cutoff recent entries

    tail_end = max(0, causal_offset - cutoff)
    has_past_tail = tail_end > 0
    has_recent_tail_overlap = (q_len > 1) and ((q_len - 1 + causal_offset - tail_end) > cutoff)
    needs_tail_scores = has_past_tail or has_recent_tail_overlap
    recent_prefix = max(0, prefix_kv - tail_end)
    recent_k_start = max(0, tail_end - prefix_kv)

    q_float = q.float()
    k_float = expand_kv_heads_gqa(k.float(), heads, gqa_mod_layout)
    v_float = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)
    k_recent = k_float[:, :, tail_end:]

    is_pope = exists(polar_pos_emb) or exists(dual_polar_pos_emb)
    q_base, k_base = (F.softplus(q_float), F.softplus(k_float)) if is_pope else (q_float, k_float)
    q_tail = dot_recent = None

    def rotate_slice(tensor: Tensor, emb, target_len: int, *, start: int = 0, invert_scale: bool = False, prefix_pad: int = 0) -> tuple[Tensor, Tensor]:
        raw_freqs, raw_scale = unpack_rotary_pair(emb)
        full_freqs = normalize_freqs_3d(raw_freqs, batch, device)
        freqs_slice = slice_right_at_dim(full_freqs, target_len, dim = -2)[:, start:]
        scale_slice = slice_right_at_dim(normalize_freqs_3d(raw_scale, batch, device), target_len, dim = -2)[:, start:] if torch.is_tensor(raw_scale) else raw_scale
        return apply_rotary_3d(tensor, freqs_slice, dim_qk, scale = scale_slice, invert_scale = invert_scale, prefix_pad = prefix_pad), full_freqs

    def recent_key_pope_theta(full_freqs: Tensor) -> Tensor:
        freqs_slice = slice_right_at_dim(full_freqs, seq_k, dim = -2)[:, recent_k_start:]
        return rearrange(pad_left_at_dim(freqs_slice, recent_prefix, dim = -2, value = 0.), 'b n d -> b 1 n d')

    def same_span_recent(q_span_ids_raw: Tensor, k_span_ids_raw: Tensor) -> Tensor:
        q_spans = normalize_span_ids_2d(q_span_ids_raw, batch, q_len, device)[0]
        k_spans = normalize_span_ids_2d(k_span_ids_raw, batch, seq_k, device, prefix_pad = prefix_kv)[0][:, tail_end:]
        span_batch = max(size(q_spans, '[b] i'), size(k_spans, '[b] j'))
        q_spans, k_spans = match_batch(q_spans, span_batch), match_batch(k_spans, span_batch)
        return einx.equal('b i, b j -> b 1 i j', q_spans, k_spans) & rearrange(q_spans >= 0, 'b i -> b 1 i 1')

    if exists(rotary_pos_emb):
        q_rotated, _ = rotate_slice(q_float, rotary_pos_emb, q_len)
        k_rotated_recent, full_k_freqs = rotate_slice(
            k_recent, default(context_rotary_pos_emb, rotary_pos_emb), seq_k,
            start = recent_k_start, invert_scale = True, prefix_pad = recent_prefix,
        )
        dot_recent = einsum(q_rotated, k_rotated_recent, 'b h i d, b h j d -> b h i j')
        if needs_tail_scores:
            q_tail = apply_rotary_3d(q_float, extract_tail_phase(full_k_freqs, cutoff), dim_qk)

    elif exists(polar_pos_emb):
        polar_freqs, polar_bias = unpack_polar_pair(polar_pos_emb)
        full_freqs = normalize_freqs_3d(polar_freqs, batch, device).float()
        theta_q = subtract_pope_bias(rearrange(slice_right_at_dim(full_freqs, q_len, dim = -2), 'b n d -> b 1 n d'), polar_bias)
        dot_recent = pope_dot_product(q_base, theta_q, k_base[:, :, tail_end:], recent_key_pope_theta(full_freqs))
        if needs_tail_scores:
            tail_phase = subtract_pope_bias(rearrange(extract_tail_phase(full_freqs, cutoff), 'b 1 d -> b 1 1 d'), polar_bias)
            q_tail = q_base * tail_phase.cos()

    elif exists(dual_rotary_pos_emb):
        dual_rotary = dual_rotary_pos_emb
        q_intra, _ = rotate_slice(q_float, dual_rotary.q_intra, q_len)
        q_inter, _ = rotate_slice(q_float, dual_rotary.q_inter, q_len)
        k_intra_recent, _ = rotate_slice(k_recent, dual_rotary.k_intra, seq_k, start = recent_k_start, invert_scale = True, prefix_pad = recent_prefix)
        k_inter_recent, inter_k_freqs_full = rotate_slice(k_recent, dual_rotary.k_inter, seq_k, start = recent_k_start, invert_scale = True, prefix_pad = recent_prefix)
        dot_recent = torch.where(
            same_span_recent(dual_rotary.q_span_ids, dual_rotary.k_span_ids),
            einsum(q_intra, k_intra_recent, 'b h i d, b h j d -> b h i j'),
            einsum(q_inter, k_inter_recent, 'b h i d, b h j d -> b h i j'),
        )
        if needs_tail_scores:
            q_tail = apply_rotary_3d(q_float, extract_tail_phase(inter_k_freqs_full, cutoff), dim_qk)

    elif exists(dual_polar_pos_emb):
        dual_polar = dual_polar_pos_emb
        q_intra_raw, intra_bias = unpack_polar_pair(dual_polar.q_intra)
        q_inter_raw, inter_bias = unpack_polar_pair(dual_polar.q_inter)
        k_intra_raw, _ = unpack_polar_pair(dual_polar.k_intra)
        k_inter_raw, _ = unpack_polar_pair(dual_polar.k_inter)

        k_intra_full = normalize_freqs_3d(k_intra_raw, batch, device).float()
        k_inter_full = normalize_freqs_3d(k_inter_raw, batch, device).float()
        intra_bias_ids = normalize_span_ids_2d(dual_polar.q_intra_bias_ids, batch, q_len, device)[0] if exists(dual_polar.q_intra_bias_ids) else None

        q_intra_freqs = slice_right_at_dim(normalize_freqs_3d(q_intra_raw, batch, device).float(), q_len, dim = -2)
        q_inter_freqs = slice_right_at_dim(normalize_freqs_3d(q_inter_raw, batch, device).float(), q_len, dim = -2)
        theta_q_intra = subtract_pope_bias(rearrange(q_intra_freqs, 'b n d -> b 1 n d'), intra_bias, intra_bias_ids)
        theta_q_inter = subtract_pope_bias(rearrange(q_inter_freqs, 'b n d -> b 1 n d'), inter_bias)

        k_mag_recent = k_base[:, :, tail_end:]
        dot_recent = torch.where(
            same_span_recent(dual_polar.q_span_ids, dual_polar.k_span_ids),
            pope_dot_product(q_base, theta_q_intra, k_mag_recent, recent_key_pope_theta(k_intra_full)),
            pope_dot_product(q_base, theta_q_inter, k_mag_recent, recent_key_pope_theta(k_inter_full)),
        )
        if needs_tail_scores:
            tail_phase = subtract_pope_bias(rearrange(extract_tail_phase(k_inter_full, cutoff), 'b 1 d -> b 1 1 d'), inter_bias)
            q_tail = q_base * tail_phase.cos()

    else:
        dot = einsum(q_float, k_float, 'b h i d, b h j d -> b h i j')

    rel_dist = einx.subtract('i, j -> i j', torch.arange(q_len, device = device) + causal_offset, torch.arange(k_len, device = device))

    if exists(dot_recent):
        if has_recent_tail_overlap:
            in_window_recent = rearrange(rel_dist[:, tail_end:] <= cutoff, 'i j -> 1 1 i j')
            dot_recent = torch.where(in_window_recent, dot_recent, einsum(q_tail, k_base[:, :, tail_end:], 'b h i d, b h j d -> b h i j'))
        if has_past_tail:
            dot_past = einsum(q_tail, k_base[:, :, :tail_end], 'b h i d, b h j d -> b h i j')
            dot = torch.cat((dot_past, dot_recent), dim = -1)
        else:
            dot = dot_recent

    if l2_distance:
        q_norm_sq = reduce(q_base.square(), 'b h i d -> b h i 1', 'sum')
        k_norm_sq = reduce(k_base.square(), 'b h j d -> b h 1 j', 'sum')
        sim = (2.0 * dot - q_norm_sq - k_norm_sq) * score_scale
    else:
        sim = dot * score_scale

    if exists(attn_bias):
        sim = sim + normalize_attn_bias(attn_bias, batch, heads, q_len, k_len, device)[0]

    if exists(rel_proj_pos_bias):
        sim = sim + materialize_rel_proj_bias(rel_proj_pos_bias, q_len, k_len, prefix_kv, max_past = cutoff)

    if exists(softclamp_value) and softclamp_value > 0.:
        sim = torch.tanh(sim / softclamp_value) * softclamp_value

    valid_mask = rearrange(rel_dist >= 0, 'i j -> 1 1 i j')
    if exists(key_mask):
        valid_mask = valid_mask & to_4d_bool_mask(key_mask.bool(), batch, heads, q_len, k_len, device, is_key_mask = True)
    sim = sim.masked_fill(~valid_mask, float('-inf'))

    if exists(sink_logits):
        sink_col = repeat(sink_logits.float(), 'h -> b h q 1', b = batch, q = q_len) if is_shape(sink_logits, 'h') else rearrange(sink_logits.float(), 'b h q -> b h q 1')
        attn_weights = torch.cat((sim, sink_col), dim = -1).softmax(dim = -1)[..., :-1]
    else:
        attn_weights = torch.nan_to_num(sim.softmax(dim = -1), nan = 0.0)

    return einsum(attn_weights, v_float, 'b h i j, b h j d -> b h i d').to(out_dtype)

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

# shared O(N)-memory differentiable tiled fallbacks (used by MPS & Triton AD / JVP / 2nd-order)

def rmsnorm_jvp(k_norm: Tensor, inv_rms: Tensor, t_k: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    if not exists(t_k):
        return None, None
    tk_f = t_k.float()
    alpha = (inv_rms / float(k_norm.shape[-1])) * (tk_f * k_norm).sum(dim = -1)
    t_k_norm = rearrange(inv_rms, 'b h n -> b h n 1') * tk_f - rearrange(alpha, 'b h n -> b h n 1') * k_norm
    return t_k_norm.contiguous(), alpha.contiguous()

def bias_to_4d(attn_bias: Tensor | None) -> Tensor | None:
    if not exists(attn_bias):
        return None
    bf = attn_bias.float()
    if bf.ndim == 2:
        return rearrange(bf, 'i j -> 1 1 i j')
    if bf.ndim == 3:
        return rearrange(bf, 'h i j -> 1 h i j')
    return bf

def prep_sink_eff(sink_logits: Tensor | None, has_cog: bool, cog_mask_4d: Tensor | None) -> Tensor | None:
    if not exists(sink_logits):
        return None
    sf = sink_logits.float()
    s4 = rearrange(sf, 'h -> 1 h 1 1') if sf.ndim == 1 else rearrange(sf, 'b h i -> b h i 1')
    return split_cog_sign_mag(s4, cog_mask_4d)[1] if has_cog else s4

def tile_valid_mask(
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

def online_softmax_init(
    sink_eff: Tensor | None, batch: int, heads: int, q_start: int, q_end: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    ql = q_end - q_start
    if exists(sink_eff):
        s_slice = sink_eff[:, :, q_start:q_end] if sink_eff.shape[2] > 1 else sink_eff.expand(batch, heads, ql, 1)
        with raw_kernel_context():
            m_val = unwrap_primal(s_slice).clone()
            is_neg_inf = torch.isneginf(m_val)
            m_safe = torch.where(is_neg_inf, 0.0, m_val)
        l_val = torch.where(is_neg_inf, 0.0, torch.exp(s_slice - m_safe))
        return m_val, l_val
    return (
        torch.full((batch, heads, ql, 1), float('-inf'), device = device, dtype = torch.float32),
        torch.zeros((batch, heads, ql, 1), device = device, dtype = torch.float32)
    )

def online_softmax_step(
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

def eval_tiled_raw_score(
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

def flash_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    *,
    attn_bias: Tensor | None = None,
    sink_logits: Tensor | None = None,
    polar_bias: Tensor | None = None,
    polar_inter_bias: Tensor | None = None,
    rel_w: Tensor | None = None,
    rel_bank: Tensor | None = None,
    curv_in: Tensor | None = None,
    mask_u8: Tensor | None = None,
    is_full_mask: bool = False,
    causal: bool = False,
    scale: float = 1.0,
    softclamp_value: float = 0.0,
    window_size: int = 0,
    gqa_mod_layout: bool = True,
    pos: PreparedPosEmb,
    pos_tensors: tuple[Tensor | None, ...],
    score: PreparedScoreMode,
    cog_mode: int,
    cog_mask_bool: Tensor | None,
    dropout_tile_fn: Callable[[int, int, int, int], Tensor] | None = None,
    grad_masks: tuple = (None, None, None, None),
    q_bucket: int = 64,
    k_bucket: int = 64
) -> Tensor:
    from x_transformers.attend.grad_mask import (
        has_any_grad_mask, materialize_grad_masks,
        modulate_v_out, scale_grad, slice_grad_mask_4d
    )

    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    has_gm = has_any_grad_mask(*grad_masks)
    gm_q_4d = gm_k_4d = gm_v_4d = gm_b_4d = None
    if has_gm:
        gm_q_4d, gm_k_4d, gm_v_4d, gm_b_4d = materialize_grad_masks(grad_masks, batch, heads, q_len, k_len, device, torch.float32)

    has_pope_bias_ad = (exists(polar_bias) and polar_bias.requires_grad) or (exists(polar_inter_bias) and polar_inter_bias.requires_grad)
    split_pope_ad = has_gm and has_pope_bias_ad and (gm_q_4d is not gm_b_4d)
    tiled = prepare_tiled_qk_pos(q, k, polar_bias, polar_inter_bias, pos, pos_tensors, heads, gqa_mod_layout)
    tiled_det_pb = prepare_tiled_qk_pos(q, k, detach_optional(polar_bias), detach_optional(polar_inter_bias), pos, pos_tensors, heads, gqa_mod_layout) if split_pope_ad else None
    tiled_pb_only = prepare_tiled_qk_pos(q.detach(), k.detach(), polar_bias, polar_inter_bias, pos, pos_tensors, heads, gqa_mod_layout) if split_pope_ad else None
    v_f = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)
    bias_4d = bias_to_4d(attn_bias)

    curv_val = curv_in if exists(curv_in) else score.curv_scalar
    has_cog = cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None
    sink_eff = prep_sink_eff(sink_logits, has_cog, cog_mask_4d)

    out_chunks = []
    for q_start in range(0, q_len, q_bucket):
        q_end = min(q_len, q_start + q_bucket)
        m_val, l_val = online_softmax_init(sink_eff, batch, heads, q_start, q_end, device)
        acc = torch.zeros((batch, heads, q_end - q_start, dim_v), device = device, dtype = torch.float32)

        k_lo = max(0, q_start + causal_offset - window_size + 1) if window_size > 0 else 0
        k_hi = min(k_len, q_end - 1 + causal_offset + 1) if causal else k_len

        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            mq_t = slice_grad_mask_4d(gm_q_4d, q_start, q_end, k_start, k_end) if has_gm else None
            mk_t = slice_grad_mask_4d(gm_k_4d, q_start, q_end, k_start, k_end) if has_gm else None
            mv_t = slice_grad_mask_4d(gm_v_4d, q_start, q_end, k_start, k_end) if has_gm else None
            mb_t = slice_grad_mask_4d(gm_b_4d, q_start, q_end, k_start, k_end) if has_gm else None

            def _tile_sim(src_tiled, q_det: bool, k_det: bool, curv_v):
                if src_tiled.is_dual:
                    qi_c = src_tiled.q_intra[:, :, q_start:q_end]
                    qe_c = src_tiled.q_inter[:, :, q_start:q_end]
                    ki_c = src_tiled.k_intra[:, :, k_start:k_end]
                    ke_c = src_tiled.k_inter[:, :, k_start:k_end]
                    if q_det:
                        qi_c, qe_c = qi_c.detach(), qe_c.detach()
                    if k_det:
                        ki_c, ke_c = ki_c.detach(), ke_c.detach()
                    sim_intra = eval_tiled_raw_score(qi_c, ki_c, score.score_mode, curv_v)
                    sim_inter = eval_tiled_raw_score(qe_c, ke_c, score.score_mode, curv_v)
                    q_spans, k_spans = src_tiled.q_span_ids[:, q_start:q_end], src_tiled.k_span_ids[:, k_start:k_end]
                    span_b = max(size(q_spans, '[b] i'), size(k_spans, '[b] j'))
                    q_spans, k_spans = match_batch(q_spans, span_b), match_batch(k_spans, span_b)
                    same_span = einx.equal('b i, b j -> b 1 i j', q_spans, k_spans) & rearrange(q_spans >= 0, 'b i -> b 1 i 1')
                    s_out = torch.where(same_span, sim_intra, sim_inter) * scale
                else:
                    q_c = src_tiled.q_f[:, :, q_start:q_end]
                    k_c = src_tiled.k_f[:, :, k_start:k_end]
                    if q_det:
                        q_c = q_c.detach()
                    if k_det:
                        k_c = k_c.detach()
                    s_out = eval_tiled_raw_score(q_c, k_c, score.score_mode, curv_v) * scale
                if pos.has_qk_pos_cutoff:
                    q_idx_l = torch.arange(q_start, q_end, device = device)
                    k_idx_l = torch.arange(k_start, k_end, device = device)
                    rel_d_l = einx.subtract('i, j -> i j', q_idx_l + causal_offset, k_idx_l)
                    in_pos_w = rearrange(rel_d_l <= pos.pos_max_past, 'i j -> 1 1 i j')
                    qt_c = src_tiled.q_tail[:, :, q_start:q_end]
                    kt_c = src_tiled.k_tail[:, :, k_start:k_end]
                    if q_det:
                        qt_c = qt_c.detach()
                    if k_det:
                        kt_c = kt_c.detach()
                    s_tail = eval_tiled_raw_score(qt_c, kt_c, score.score_mode, curv_v) * scale
                    s_out = torch.where(in_pos_w, s_out, s_tail)
                return s_out

            if not has_gm:
                sim = _tile_sim(tiled, False, False, curv_val)
            elif (mq_t is mk_t) and (not (torch.is_tensor(curv_val) and curv_val.requires_grad) or mq_t is mb_t) and not split_pope_ad:
                sim = scale_grad(_tile_sim(tiled, False, False, curv_val), mq_t)
            else:
                curv_d = curv_val.detach() if torch.is_tensor(curv_val) else curv_val
                sim = _tile_sim(tiled, True, True, curv_d)
                branches = [
                    (_tile_sim(default(tiled_det_pb, tiled), False, True, curv_d), mq_t),
                    (_tile_sim(tiled, True, False, curv_d), mk_t),
                ]
                if split_pope_ad:
                    branches.append((_tile_sim(tiled_pb_only, False, True, curv_d), mb_t))
                if torch.is_tensor(curv_val) and curv_val.requires_grad:
                    branches.append((_tile_sim(tiled, True, True, curv_val), mb_t))
                for s_br, m_br in branches:
                    sim = sim + (scale_grad(s_br, m_br) - s_br.detach())

            if exists(bias_4d):
                q_sl = slice(q_start, q_end) if bias_4d.shape[2] > 1 else slice(None)
                sim = sim + scale_grad(bias_4d[:, :, q_sl, k_start:k_end], mb_t)

            if pos.has_rel_proj and exists(rel_w) and exists(rel_bank):
                q_idx = torch.arange(q_start, q_end, device = device)
                k_idx = torch.arange(k_start, k_end, device = device)
                rel_dist = einx.subtract('i, j -> i j', q_idx + causal_offset, k_idx)
                rel_valid = (rearrange(k_idx, 'j -> 1 j') >= pos.prefix_kv) & (rel_dist >= 0) & (rel_dist < pos.rel_max_dist)
                if pos.has_pos_cutoff:
                    rel_valid = rel_valid & (rel_dist <= pos.pos_max_past)
                curves = einsum(rel_w[:, :, q_start:q_end].float(), rel_bank.float(), 'b h i r, r d -> b h i d')
                dist_idx = repeat(rel_dist.clamp(0, pos.rel_max_dist - 1), 'i j -> b h i j', b = batch, h = heads)
                rel_b = curves.gather(-1, dist_idx).masked_fill(rearrange(~rel_valid, 'i j -> 1 1 i j'), 0.0)
                sim = sim + scale_grad(rel_b, mb_t)

            if softclamp_value > 0.:
                sim = torch.tanh(sim / softclamp_value) * softclamp_value

            sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
            valid = tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            p, alpha, m_val = online_softmax_step(sim_mag, valid, m_val)

            l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)
            p_eff = (p * sim_sign) if has_cog else p
            if exists(dropout_tile_fn):
                p_eff = p_eff * dropout_tile_fn(q_start, q_end, k_start, k_end)
            acc = acc * alpha + modulate_v_out(p_eff, v_f[:, :, k_start:k_end], mv_t, 'bhij,bhjd->bhid')

        out_chunks.append((acc / torch.where(l_val == 0.0, 1.0, l_val)).to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

def talking_heads_tiled_forward(
    q: Tensor, k: Tensor, v: Tensor,
    *,
    attn_bias: Tensor | None = None,
    sink_logits: Tensor | None = None,
    pre_w: Tensor | None = None,
    post_w: Tensor | None = None,
    ps_w: Tensor | None = None,
    curv_in: Tensor | None = None,
    mask_u8: Tensor | None = None,
    is_full_mask: bool = False,
    causal: bool = False,
    scale: float = 1.0,
    softclamp_value: float = 0.0,
    window_size: int = 0,
    gqa_mod_layout: bool = True,
    score: PreparedScoreMode,
    cog_mode: int,
    cog_mask_bool: Tensor | None,
    dropout_tile_fn: Callable[[int, int, int, int], Tensor] | None = None,
    grad_masks: tuple = (None, None, None, None),
    q_bucket: int = 32,
    k_bucket: int = 64
) -> Tensor:
    from x_transformers.attend.grad_mask import (
        has_any_grad_mask, materialize_grad_masks, modulate_sim_grad,
        modulate_v_out, scale_grad, slice_grad_mask_4d
    )

    out_dtype = q.dtype
    batch, heads, q_len, _ = shape(q, 'b h n d')
    k_len, dim_v, device = k.shape[-2], v.shape[-1], q.device
    causal_offset = k_len - q_len

    has_gm = has_any_grad_mask(*grad_masks)
    gm_q_4d = gm_k_4d = gm_v_4d = gm_b_4d = None
    if has_gm:
        gm_q_4d, gm_k_4d, gm_v_4d, gm_b_4d = materialize_grad_masks(grad_masks, batch, heads, q_len, k_len, device, torch.float32)

    q_f = q.float()
    k_f = expand_kv_heads_gqa(k.float(), heads, gqa_mod_layout)
    v_f = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)
    bias_4d = bias_to_4d(attn_bias)

    curv_val = curv_in if exists(curv_in) else score.curv_scalar
    has_cog = cog_mode != COG_MODE_NONE
    cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None
    sink_eff = prep_sink_eff(sink_logits, has_cog, cog_mask_4d)

    def norm_w(w: Tensor | None) -> Tensor | None:
        return (rearrange(w, 'h1 h2 1 1 -> h1 h2') if w.ndim == 4 else w).float() if exists(w) else None

    pre_m, post_m, ps_m = norm_w(pre_w), norm_w(post_w), norm_w(ps_w)

    def score_tile(qc: Tensor, kc: Tensor, q_start: int, q_end: int, k_start: int, k_end: int):
        mq_t = slice_grad_mask_4d(gm_q_4d, q_start, q_end, k_start, k_end) if has_gm else None
        mk_t = slice_grad_mask_4d(gm_k_4d, q_start, q_end, k_start, k_end) if has_gm else None
        mb_t = slice_grad_mask_4d(gm_b_4d, q_start, q_end, k_start, k_end) if has_gm else None
        raw_sim = modulate_sim_grad(
            lambda qi, ki, ps: eval_tiled_raw_score(qi, ki, score.score_mode, ps[0]) * scale,
            qc, kc, params = (curv_val,), m_q = mq_t, m_k = mk_t, m_bias = mb_t
        )
        ps_scale = einsum(raw_sim, ps_m, 'b h i j, o h -> b o i j') if exists(ps_m) else None
        sim = einsum(raw_sim, pre_m, 'b h i j, o h -> b o i j') if exists(pre_m) else raw_sim
        if exists(bias_4d):
            q_sl = slice(q_start, q_end) if bias_4d.shape[2] > 1 else slice(None)
            sim = sim + scale_grad(bias_4d[:, :, q_sl, k_start:k_end], mb_t)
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

        m_val, l_val = online_softmax_init(sink_eff, batch, heads, q_start, q_end, device)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            sim_mag, _, _ = score_tile(qc, k_f[:, :, k_start:k_end], q_start, q_end, k_start, k_end)
            valid = tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            p, alpha, m_val = online_softmax_step(sim_mag, valid, m_val)
            l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)

        empty = l_val == 0.0
        lse = m_val + torch.where(empty, 0.0, torch.where(empty, 1.0, l_val).log())
        lse_safe = torch.where(torch.isneginf(lse), 0.0, lse)

        acc = torch.zeros((batch, heads, q_end - q_start, dim_v), device = device, dtype = torch.float32)
        for k_start in range(k_lo, k_hi, k_bucket):
            k_end = min(k_hi, k_start + k_bucket)
            mv_t = slice_grad_mask_4d(gm_v_4d, q_start, q_end, k_start, k_end) if has_gm else None
            sim_mag, sim_sign, ps_scale = score_tile(qc, k_f[:, :, k_start:k_end], q_start, q_end, k_start, k_end)
            valid = tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
            if exists(valid):
                sim_mag = sim_mag.masked_fill(~valid, float('-inf'))
            p = torch.exp(sim_mag - lse_safe)
            if exists(valid):
                p = p.masked_fill(~valid, 0.0)
            if has_cog:
                p = p * sim_sign
            if exists(dropout_tile_fn):
                p = p * dropout_tile_fn(q_start, q_end, k_start, k_end)
            if exists(post_m):
                p = einsum(p, post_m, 'b h i j, o h -> b o i j')
            if exists(ps_scale):
                p = p * ps_scale
            acc = acc + modulate_v_out(p, v_f[:, :, k_start:k_end], mv_t, 'bhij,bhjd->bhid')

        out_chunks.append(acc.to(out_dtype))

    return torch.cat(out_chunks, dim = -2)

def ld_eval_tile(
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

def ld_pairwise_chunked(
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

    with torch.amp.autocast(device_type = q_proj.device.type, enabled = False):
        sign_scale = -1.0 if spec.negate else 1.0
        qf = q_proj.float()
        kf = expand_kv_heads_gqa(k_proj.float(), heads, gqa_mod_layout)

        chunks = []
        for q_start in range(0, m, q_bucket):
            q_end = min(m, q_start + q_bucket)
            chunk = ld_eval_tile(qf[:, :, q_start:q_end], kf, w_flat, b_flat, spec, rest_layout)
            chunks.append(chunk * sign_scale if spec.negate else chunk)

        return torch.cat(chunks, dim = -2) if len(chunks) > 1 else chunks[0]

def ld_flash_tiled(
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
    dropout_tile_fn: Callable[[int, int, int, int], Tensor] | None = None,
    q_bucket: int = 32,
    k_bucket: int = 32
) -> Tensor:
    out_dtype = q_proj.dtype
    batch, heads, q_len, _ = shape(q_proj, 'b h n c')
    k_len = k_proj.shape[-2]
    dim_v = v.shape[-1]
    device = q_proj.device
    causal_offset = k_len - q_len

    with torch.amp.autocast(device_type = device.type, enabled = False):
        qf = q_proj.float()
        kf = expand_kv_heads_gqa(k_proj.float(), heads, gqa_mod_layout)
        vf = expand_kv_heads_gqa(v.float(), heads, gqa_mod_layout)
        bias_4d = bias_to_4d(attn_bias)

        has_cog = cog_mode != COG_MODE_NONE
        cog_mask_4d = rearrange(cog_mask_bool, 'h -> 1 h 1 1') if cog_mode == COG_MODE_PER_HEAD else None
        sink_eff = prep_sink_eff(sink_logits, has_cog, cog_mask_4d)

        out_chunks = []
        for q_start in range(0, q_len, q_bucket):
            q_end = min(q_len, q_start + q_bucket)
            qc = qf[:, :, q_start:q_end]
            m_val, l_val = online_softmax_init(sink_eff, batch, heads, q_start, q_end, device)
            acc = torch.zeros((batch, heads, q_end - q_start, dim_v), device = device, dtype = torch.float32)

            k_lo = max(0, q_start + causal_offset - window_size + 1) if window_size > 0 else 0
            k_hi = min(k_len, q_end - 1 + causal_offset + 1) if causal else k_len

            for k_start in range(k_lo, k_hi, k_bucket):
                k_end = min(k_hi, k_start + k_bucket)
                sim = ld_eval_tile(qc, kf[:, :, k_start:k_end], w_flat, b_flat, spec, rest_layout) * eff_scale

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

                sim_sign, sim_mag = split_cog_sign_mag(sim, cog_mask_4d) if has_cog else (None, sim)
                valid = tile_valid_mask(q_start, q_end, k_start, k_end, q_len, k_len, causal, window_size, mask_u8, is_full_mask, device)
                p, alpha, m_val = online_softmax_step(sim_mag, valid, m_val)

                l_val = l_val * alpha + p.sum(dim = -1, keepdim = True)
                p_eff = (p * sim_sign) if has_cog else p
                if exists(dropout_tile_fn):
                    p_eff = p_eff * dropout_tile_fn(q_start, q_end, k_start, k_end)
                acc = acc * alpha + einsum(p_eff, vf[:, :, k_start:k_end], 'b h i j, b h j d -> b h i d')

            out_chunks.append((acc / torch.where(l_val == 0.0, 1.0, l_val)).to(out_dtype))

        return torch.cat(out_chunks, dim = -2)
