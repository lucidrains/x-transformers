from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_einops_utils.shape import exists, default

# shared constants across Python, Metal (MPS), and Triton kernels

GM_NONE       = 0
GM_BOOL_PROG  = 1
GM_FLOAT_PROG = 2
GM_DENSE      = 3

# boolean push ops (push 0/1 onto 32-deep uint32 bstack)

GM_OP_TRUE        = 0
GM_OP_FALSE       = 1
GM_OP_ROW_RANGE   = 2   # (lo, hi, 0)           -> lo <= q < hi
GM_OP_COL_RANGE   = 3   # (lo, hi, 0)           -> lo <= k < hi
GM_OP_BAND        = 4   # (lo, hi, aligned)     -> lo <= (q + (causal_off if aligned else 0) - k) <= hi
GM_OP_HEAD_RANGE  = 5   # (lo, hi, 0)           -> lo <= h < hi
GM_OP_BATCH_RANGE = 6   # (lo, hi, 0)           -> lo <= b < hi
GM_OP_TRACK_MASK  = 7   # (track_id, 0, 0)      -> gm_fbuf[track(b, h, q, k)] != 0
GM_OP_SEG_CMP     = 8   # (q_tid, k_tid, cmp)   -> 0: == & >=0, 1: !=, 2: >=0 & k<=q, 3: >=0 & k<q
GM_OP_SEG_RULE    = 9   # (q_tid, k_tid, r_tid) -> rule[qs, ks] != 0

# boolean combinators (pure bitwise ops on bstack)

GM_OP_NOT = 10
GM_OP_AND = 11
GM_OP_OR  = 12
GM_OP_XOR = 13

# float stack ops (GM_FLOAT_PROG only, 4-deep shift stack f0..f3)

GM_OP_PUSH_CONST = 14   # (f_idx, 0, 0)
GM_OP_PUSH_BOOL  = 15   # (f_idx, 0, 0)         -> pop b; push (b ? fbuf[f_idx] : 0)
GM_OP_PUSH_TRACK = 16   # (track_id, 0, 0)      -> push gm_fbuf[track(b, h, q, k)]
GM_OP_PUSH_SEG_W = 17   # (q_tid, k_tid, r_tid)
GM_OP_ADD_F      = 18
GM_OP_SUB_F      = 19
GM_OP_MUL_F      = 20
GM_OP_NEG_F      = 21
GM_OP_WHERE_F    = 22   # pop b; f0 = b ? f1 : f0
GM_OP_MAX_C      = 23   # (f_idx, 0, 0)         -> f0 = max(f0, fbuf[f_idx])
GM_OP_MIN_C      = 24   # (f_idx, 0, 0)         -> f0 = min(f0, fbuf[f_idx])

GM_SEG_EQ = 0
GM_SEG_NE = 1
GM_SEG_LE = 2
GM_SEG_LT = 3

GM_INT_INF = 1 << 30
GM_MAX_BOOL_DEPTH = 30
GM_MAX_FLOAT_DEPTH = 4
GM_HEADER_INTS = 20     # 4 slots * 4 ints + [meta_base, 0, 0, 0]
GM_TRACK_INTS = 10      # 5 x 62-bit non-negative ints encoded as (lo31, hi31) pairs

GRAD_MASK_KEYS = ('grad_mask', 'grad_mask_q', 'grad_mask_k', 'grad_mask_v', 'grad_mask_bias')

_AXIS_RANGE_OP = {
    'row':   GM_OP_ROW_RANGE,
    'col':   GM_OP_COL_RANGE,
    'head':  GM_OP_HEAD_RANGE,
    'batch': GM_OP_BATCH_RANGE,
}

_BOOL_BIN_OP = {'and': GM_OP_AND, 'or': GM_OP_OR, 'xor': GM_OP_XOR}
_BOOL_BIN_FN = {'and': operator.and_, 'or': operator.or_, 'xor': operator.xor}
_FLOAT_BIN_FN = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul}

_UNSET = object()

# helpers

def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)

def _axis_len(axis: str, batch: int, heads: int, q_len: int, k_len: int) -> int:
    if axis == 'row':
        return q_len
    if axis == 'col':
        return k_len
    return heads if axis == 'head' else batch

def _encode_u62(val: int) -> tuple[int, int]:
    assert 0 <= val < (1 << 62), f'grad_mask offset/stride out of range: {val}'
    return val & 0x7FFFFFFF, val >> 31

def _resolve_range(start: int | None, end: int | None, length: int) -> tuple[int, int]:
    lo, hi, _ = slice(start, end).indices(length)
    return lo, max(lo, hi)

def _resolve_single_index(idx: int, length: int) -> tuple[int, int]:
    pos = idx + length if idx < 0 else idx
    return (pos, pos + 1) if 0 <= pos < length else (0, 0)

def _is_broadcastable(shape_in: tuple[int, ...], target: tuple[int, ...]) -> bool:
    if not (0 < len(shape_in) <= len(target)):
        return False
    padded = (1,) * (len(target) - len(shape_in)) + shape_in
    return all(a in (1, b) for a, b in zip(padded, target))

def _broadcast_strides(tensor: Tensor, target: tuple[int, ...]) -> tuple[Tensor, tuple[int, ...]]:
    t = tensor.contiguous()
    pad = len(target) - t.ndim
    padded_shape = (1,) * pad + tuple(t.shape)
    padded_strides = (0,) * pad + tuple(t.stride())
    return t, tuple(s if d > 1 else 0 for d, s in zip(padded_shape, padded_strides))

def _coerce_axis_mask(arg, end, axis: str) -> GradMask:
    if end is not _UNSET:
        assert arg is None or _is_int(arg), f'{axis} start must be int or None'
        assert end is None or _is_int(end), f'{axis} end must be int or None'
        return GradMask(f'{axis}_range', True, args = (arg, end))

    if isinstance(arg, slice):
        assert arg.step in (None, 1), f'{axis} slice step must be 1 or None, got {arg.step}'
        return GradMask(f'{axis}_range', True, args = (arg.start, arg.stop))

    if _is_int(arg):
        return GradMask(f'{axis}_index', True, args = (arg,))

    if isinstance(arg, Tensor):
        if arg.dtype == torch.bool:
            return GradMask(f'{axis}_tensor', True, tensors = (arg,))
        if arg.is_floating_point():
            return GradMask(f'{axis}_tensor', False, tensors = (arg,))
        assert not arg.is_complex(), f'{axis} tensor cannot be complex'
        return GradMask(f'{axis}_indices', True, tensors = (arg,))

    if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
        vals = list(arg)
        if not vals:
            return GradMask.block_all()
        if all(isinstance(v, bool) for v in vals):
            return GradMask(f'{axis}_tensor', True, tensors = (torch.tensor(vals, dtype = torch.bool),))
        if all(_is_int(v) for v in vals):
            return GradMask(f'{axis}_indices', True, args = (tuple(vals),))
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            return GradMask(f'{axis}_tensor', False, tensors = (torch.tensor(vals, dtype = torch.float32),))

    raise TypeError(f'unsupported {axis} specification: {type(arg)}')

def coerce_grad_mask(val: GradMaskInput) -> GradMask | None:
    if not exists(val):
        return None
    if isinstance(val, GradMask):
        return val
    if isinstance(val, bool):
        return GradMask.allow() if val else GradMask.block_all()
    if isinstance(val, (int, float)):
        return GradMask.const(float(val))
    if isinstance(val, Tensor):
        return GradMask.dense(val)
    raise TypeError(f'expected GradMask, Tensor, float, bool, or None, got {type(val)}')

# composable GradMask AST

@dataclass(frozen = True)
class GradMask:
    """
    Composable O(1)/O(N)-memory attention gradient mask algebra.

    Supports arbitrary boolean logic (~, &, |, ^), continuous modulation
    (+, -, *, unary -, where, clamp), row/col/head/batch ranges & 1D tensors,
    relative diagonal bands/windows, segment rules, and dense tensor fallback.
    """
    op: str
    is_bool: bool
    children: tuple[GradMask, ...] = ()
    args: tuple = ()
    tensors: tuple[Tensor, ...] = ()
    has_dense: bool = False

    # leaf constructors

    @classmethod
    def allow(cls) -> GradMask:
        return cls('const_bool', True, args = (True,))

    @classmethod
    def block_all(cls) -> GradMask:
        return cls('const_bool', True, args = (False,))

    @classmethod
    def const(cls, value: float | bool) -> GradMask:
        if isinstance(value, bool):
            return cls.allow() if value else cls.block_all()
        return cls('const_float', False, args = (float(value),))

    @classmethod
    def rows(cls, start_or_mask, end = _UNSET) -> GradMask:
        return _coerce_axis_mask(start_or_mask, end, 'row')

    @classmethod
    def cols(cls, start_or_mask, end = _UNSET) -> GradMask:
        return _coerce_axis_mask(start_or_mask, end, 'col')

    @classmethod
    def heads(cls, start_or_mask, end = _UNSET) -> GradMask:
        return _coerce_axis_mask(start_or_mask, end, 'head')

    @classmethod
    def batches(cls, start_or_mask, end = _UNSET) -> GradMask:
        return _coerce_axis_mask(start_or_mask, end, 'batch')

    @classmethod
    def block(cls, row_start, row_end, col_start, col_end) -> GradMask:
        return cls.rows(row_start, row_end) & cls.cols(col_start, col_end)

    @classmethod
    def band(cls, lo: int | None = None, hi: int | None = None, *, causal_aligned: bool = True) -> GradMask:
        return cls('band', True, args = (
            -GM_INT_INF if not exists(lo) else int(lo),
            GM_INT_INF if not exists(hi) else int(hi),
            bool(causal_aligned)
        ))

    @classmethod
    def causal(cls, *, causal_aligned: bool = True) -> GradMask:
        return cls.band(0, None, causal_aligned = causal_aligned)

    @classmethod
    def strict_causal(cls, *, causal_aligned: bool = True) -> GradMask:
        return cls.band(1, None, causal_aligned = causal_aligned)

    @classmethod
    def diag(cls, offset: int = 0, *, causal_aligned: bool = True) -> GradMask:
        return cls.band(offset, offset, causal_aligned = causal_aligned)

    @classmethod
    def window(cls, size: int, *, causal_aligned: bool = True) -> GradMask:
        assert size >= 0, f'window size must be non-negative, got {size}'
        return cls.block_all() if size == 0 else cls.band(0, size - 1, causal_aligned = causal_aligned)

    @classmethod
    def past(cls, distance: int, *, causal_aligned: bool = True) -> GradMask:
        return cls.band(distance, None, causal_aligned = causal_aligned)

    @classmethod
    def future(cls, *, causal_aligned: bool = True) -> GradMask:
        return cls.band(None, -1, causal_aligned = causal_aligned)

    @classmethod
    def same_segment(cls, q_seg: Tensor, k_seg: Tensor | None = None) -> GradMask:
        return cls('seg_cmp', True, args = (GM_SEG_EQ,), tensors = (q_seg, default(k_seg, q_seg)))

    @classmethod
    def cross_segment(cls, q_seg: Tensor, k_seg: Tensor | None = None) -> GradMask:
        return cls('seg_cmp', True, args = (GM_SEG_NE,), tensors = (q_seg, default(k_seg, q_seg)))

    @classmethod
    def segment_le(cls, q_seg: Tensor, k_seg: Tensor | None = None) -> GradMask:
        return cls('seg_cmp', True, args = (GM_SEG_LE,), tensors = (q_seg, default(k_seg, q_seg)))

    @classmethod
    def segment_lt(cls, q_seg: Tensor, k_seg: Tensor | None = None) -> GradMask:
        return cls('seg_cmp', True, args = (GM_SEG_LT,), tensors = (q_seg, default(k_seg, q_seg)))

    @classmethod
    def segment_rule(cls, q_seg: Tensor, k_seg: Tensor | None, rule_matrix: Tensor) -> GradMask:
        rule = torch.as_tensor(rule_matrix)
        assert rule.ndim == 2 and rule.shape[0] == rule.shape[1] and rule.shape[0] >= 1, (
            f'rule_matrix must be square 2D with S >= 1, got {tuple(rule.shape)}'
        )
        is_bool = rule.dtype == torch.bool
        assert is_bool or rule.is_floating_point(), f'rule_matrix must be bool or float, got {rule.dtype}'
        return cls('seg_rule', is_bool, tensors = (q_seg, default(k_seg, q_seg), rule))

    @classmethod
    def dense(cls, tensor: Tensor) -> GradMask:
        assert isinstance(tensor, Tensor), f'dense expects a Tensor, got {type(tensor)}'
        assert tensor.dtype == torch.bool or tensor.is_floating_point(), (
            f'dense grad_mask must be bool or floating point, got {tensor.dtype}'
        )
        return cls('dense', tensor.dtype == torch.bool, tensors = (tensor,), has_dense = True)

    # high-level presets

    @classmethod
    def allow_only(cls, rows_or_region, cols = None) -> GradMask:
        if not exists(cols):
            region = coerce_grad_mask(rows_or_region)
            assert exists(region) and region.is_bool, 'region must be a boolean GradMask'
            return region
        r = rows_or_region if isinstance(rows_or_region, GradMask) else cls.rows(rows_or_region)
        c = cols if isinstance(cols, GradMask) else cls.cols(cols)
        return r & c

    @classmethod
    def stop(cls, rows_or_region, cols = None) -> GradMask:
        return ~cls.allow_only(rows_or_region, cols)

    @classmethod
    def insulate(cls, start: int, end: int | None = None, *, q_offset: int = 0) -> GradMask:
        # generalizes Pi-Zero knowledge insulation: block gradients into cols[start:end] from queries outside [start:end]
        r_start = max(0, start - q_offset) if start >= 0 else start
        r_end = (max(0, end - q_offset) if end >= 0 else end) if exists(end) else None
        return cls.rows(r_start, r_end) | ~cls.cols(start, end)

    @classmethod
    def damp(cls, region: GradMask, factor: float) -> GradMask:
        return cls.where(region, float(factor), 1.0)

    @classmethod
    def reversal(cls, region: GradMask, scale: float = 1.0) -> GradMask:
        return cls.where(region, -float(scale), 1.0)

    @classmethod
    def where(cls, cond: GradMaskInput, on_true: GradMaskInput, on_false: GradMaskInput) -> GradMask:
        c, t, f = coerce_grad_mask(cond), coerce_grad_mask(on_true), coerce_grad_mask(on_false)
        assert exists(c) and c.is_bool, 'where condition must be a boolean GradMask'
        assert exists(t) and exists(f), 'where branches cannot be None'
        if t.is_bool and f.is_bool:
            return (c & t) | (~c & f)
        return cls('where', False, children = (c, t, f), has_dense = c.has_dense or t.has_dense or f.has_dense)

    # operators

    def _bin_bool(self, op: str, other: GradMaskInput, reverse: bool = False) -> GradMask:
        o = coerce_grad_mask(other)
        if not exists(o):
            if reverse:
                return NotImplemented
            raise AssertionError(f'cannot combine GradMask with None using `{op}`')
        assert self.is_bool and o.is_bool, f'`{op}` requires boolean GradMasks'
        children = (o, self) if reverse else (self, o)
        return GradMask(op, True, children = children, has_dense = self.has_dense or o.has_dense)

    def _bin_float(self, op: str, other: GradMaskInput, reverse: bool = False) -> GradMask:
        o = coerce_grad_mask(other)
        if not exists(o):
            if reverse:
                return NotImplemented
            raise AssertionError(f'cannot combine GradMask with None using `{op}`')
        children = (o, self) if reverse else (self, o)
        return GradMask(op, False, children = children, has_dense = self.has_dense or o.has_dense)

    def __invert__(self) -> GradMask:
        assert self.is_bool, '`~` requires a boolean GradMask; use `1.0 - mask` or `-mask` for weighted masks'
        if self.op == 'not':
            return self.children[0]
        if self.op == 'const_bool':
            return GradMask.const(not self.args[0])
        return GradMask('not', True, children = (self,), has_dense = self.has_dense)

    def __and__(self, other: GradMaskInput) -> GradMask:
        o = coerce_grad_mask(other)
        assert exists(o), 'cannot intersect GradMask with None'
        if self.is_bool and o.is_bool:
            return GradMask('and', True, children = (self, o), has_dense = self.has_dense or o.has_dense)
        if self.is_bool:
            return GradMask.where(self, o, 0.0)
        if o.is_bool:
            return GradMask.where(o, self, 0.0)
        raise TypeError('`&` requires at least one boolean GradMask; use `*` to multiply weighted masks')

    def __rand__(self, other: GradMaskInput) -> GradMask:
        o = coerce_grad_mask(other)
        return NotImplemented if not exists(o) else o.__and__(self)

    def __or__(self, other: GradMaskInput) -> GradMask:   return self._bin_bool('or', other)
    def __ror__(self, other: GradMaskInput) -> GradMask:  return self._bin_bool('or', other, reverse = True)
    def __xor__(self, other: GradMaskInput) -> GradMask:  return self._bin_bool('xor', other)
    def __rxor__(self, other: GradMaskInput) -> GradMask: return self._bin_bool('xor', other, reverse = True)
    def __add__(self, other: GradMaskInput) -> GradMask:  return self._bin_float('add', other)
    def __radd__(self, other: GradMaskInput) -> GradMask: return self._bin_float('add', other, reverse = True)
    def __sub__(self, other: GradMaskInput) -> GradMask:  return self._bin_float('sub', other)
    def __rsub__(self, other: GradMaskInput) -> GradMask: return self._bin_float('sub', other, reverse = True)
    def __mul__(self, other: GradMaskInput) -> GradMask:  return self._bin_float('mul', other)
    def __rmul__(self, other: GradMaskInput) -> GradMask: return self._bin_float('mul', other, reverse = True)

    def __neg__(self) -> GradMask:
        return GradMask('neg', False, children = (self,), has_dense = self.has_dense)

    def without(self, other: GradMaskInput) -> GradMask:
        o = coerce_grad_mask(other)
        assert exists(o) and o.is_bool, '`without` requires a boolean GradMask'
        return self & ~o

    def scale(self, factor: float) -> GradMask:
        return self * float(factor)

    def clamp(self, min_val: float | None = None, max_val: float | None = None) -> GradMask:
        out = self
        if exists(min_val):
            out = GradMask('max_c', False, children = (out,), args = (float(min_val),), has_dense = out.has_dense)
        if exists(max_val):
            out = GradMask('min_c', False, children = (out,), args = (float(max_val),), has_dense = out.has_dense)
        return out

    def select(self, on_true: GradMaskInput, on_false: GradMaskInput) -> GradMask:
        return GradMask.where(self, on_true, on_false)

    def pad_cols(self, left: int, value: float | bool = 1.0) -> GradMask:
        if left <= 0:
            return self
        return GradMask('pad_cols', self.is_bool and isinstance(value, bool), children = (self,), args = (int(left), value), has_dense = self.has_dense)

    def materialize(
        self,
        q_len: int,
        k_len: int,
        batch: int = 1,
        heads: int = 1,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        expand: bool = True
    ) -> Tensor:
        dev = torch.device(device) if exists(device) else _infer_device(self)
        out = _eval_node_torch(self, batch, heads, q_len, k_len, dev)
        if expand:
            out = out.expand(batch, heads, q_len, k_len)
        return out.to(dtype) if exists(dtype) else out

GradMaskInput = GradMask | Tensor | float | int | bool | None

# public dispatch & eager-AD helpers

def resolve_grad_masks(
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None
) -> tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None]:
    base = coerce_grad_mask(grad_mask)
    return tuple(default(coerce_grad_mask(m), base) for m in (grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias))

def has_any_grad_mask(*masks) -> bool:
    return any(exists(m) for m in masks)

def pad_grad_masks_cols(
    masks: tuple[GradMask | None, ...],
    left: int,
    value: float | bool = 1.0
) -> tuple[GradMask | None, ...]:
    if left <= 0:
        return masks
    return tuple(m.pad_cols(left, value) if exists(m) else None for m in masks)

def _tensor_needs_ad(t) -> bool:
    if not torch.is_tensor(t):
        return False
    if t.requires_grad or torch._C._functorch.is_functorch_wrapped_tensor(t):
        return True
    _, tang = torch.autograd.forward_ad.unpack_dual(t)
    return exists(tang)

def _branch_delta(x: Tensor, mask: Tensor | None) -> Tensor:
    dx = x - x.detach()
    return mask.to(x.dtype) * dx if exists(mask) else dx

def scale_grad(x: Tensor, mask: Tensor | None) -> Tensor:
    return (x.detach() + _branch_delta(x, mask)) if exists(mask) else x

def modulate_sim_grad(
    score_fn,
    q: Tensor,
    k: Tensor,
    *,
    params: tuple = (),
    has_param_ad: bool | None = None,
    m_q: Tensor | None = None,
    m_k: Tensor | None = None,
    m_bias: Tensor | None = None
) -> Tensor:
    if not (exists(m_q) or exists(m_k) or exists(m_bias)):
        return score_fn(q, k, params)

    param_ad = default(has_param_ad, any(_tensor_needs_ad(p) for p in params))
    if (m_q is m_k) and (not param_ad or m_q is m_bias):
        return scale_grad(score_fn(q, k, params), m_q)

    q_d, k_d = q.detach(), k.detach()
    p_d = tuple(p.detach() if torch.is_tensor(p) else p for p in params)

    sim = score_fn(q_d, k_d, p_d)
    if _tensor_needs_ad(q):
        sim = sim + _branch_delta(score_fn(q, k_d, p_d), m_q)
    if _tensor_needs_ad(k):
        sim = sim + _branch_delta(score_fn(q_d, k, p_d), m_k)
    if param_ad:
        sim = sim + _branch_delta(score_fn(q_d, k_d, params), m_bias)
    return sim

def modulate_v_out(attn: Tensor, v: Tensor, m_v: Tensor | None, einsum_eq: str) -> Tensor:
    if not exists(m_v):
        return torch.einsum(einsum_eq, attn, v)
    v_d = v.detach()
    return torch.einsum(einsum_eq, attn, v_d) + torch.einsum(einsum_eq, attn * m_v.to(attn.dtype), v - v_d)

def slice_grad_mask_4d(mask: Tensor | None, q_start: int, q_end: int, k_start: int, k_end: int) -> Tensor | None:
    if not exists(mask):
        return None
    q_sl = slice(q_start, q_end) if mask.shape[2] > 1 else slice(None)
    k_sl = slice(k_start, k_end) if mask.shape[3] > 1 else slice(None)
    return mask[:, :, q_sl, k_sl]

def materialize_grad_masks(
    grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None],
    batch: int, heads: int, q_len: int, k_len: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    cache: dict[int, Tensor] = {}
    out = []
    for m in grad_masks:
        if not exists(m):
            out.append(None)
            continue
        key = id(m)
        if key not in cache:
            cache[key] = m.materialize(q_len, k_len, batch, heads, device = device, dtype = dtype, expand = False)
        out.append(cache[key])
    return tuple(out)

# PyTorch reference materializer (minimal broadcast shape)

def _infer_device(node: GradMask) -> torch.device:
    for t in node.tensors:
        return t.device
    for ch in node.children:
        d = _infer_device(ch)
        if d.type != 'cpu':
            return d
    return torch.device('cpu')

def _is_valid_seq_axis_shape(shape_in: tuple[int, ...], batch: int, heads: int, seq_len: int) -> bool:
    if len(shape_in) == 1:
        return shape_in[0] in (1, seq_len)
    if len(shape_in) == 2:
        return shape_in[0] in (1, batch) and shape_in[1] in (1, seq_len)
    if len(shape_in) == 3:
        return shape_in[0] in (1, batch) and shape_in[1] in (1, heads) and shape_in[2] in (1, seq_len)
    return False

def _axis_tensor_4d(t: Tensor, axis: str, batch: int, heads: int, q_len: int, k_len: int, device: torch.device) -> Tensor:
    t = t.to(device)
    if axis in ('row', 'col'):
        seq_len = q_len if axis == 'row' else k_len
        assert _is_valid_seq_axis_shape(tuple(t.shape), batch, heads, seq_len), f'invalid {axis} grad_mask shape {tuple(t.shape)}'
        b_d, h_d, s_d = (1, 1, t.shape[0]) if t.ndim == 1 else ((t.shape[0], 1, t.shape[1]) if t.ndim == 2 else t.shape)
        return t.reshape(b_d, h_d, s_d, 1) if axis == 'row' else t.reshape(b_d, h_d, 1, s_d)
    if axis == 'head':
        assert t.ndim == 1 and t.shape[0] in (1, heads), f'invalid head grad_mask shape {tuple(t.shape)}'
        return t.reshape(1, t.shape[0], 1, 1)
    assert t.ndim == 1 and t.shape[0] in (1, batch), f'invalid batch grad_mask shape {tuple(t.shape)}'
    return t.reshape(t.shape[0], 1, 1, 1)

def _indices_to_bool_1d(node: GradMask, length: int, device: torch.device) -> Tensor:
    mask = torch.zeros(length, dtype = torch.bool, device = device)
    idx = (
        node.tensors[0].to(device = device, dtype = torch.long).reshape(-1)
        if node.tensors else torch.tensor(node.args[0], dtype = torch.long, device = device)
    )
    if idx.numel() > 0:
        idx = torch.where(idx < 0, idx + length, idx)
        valid = (idx >= 0) & (idx < length)
        if valid.any():
            mask[idx[valid]] = True
    return mask

def _seg_tensor_2d(seg: Tensor, batch: int, seq_len: int, device: torch.device) -> Tensor:
    s = seg.to(device = device, dtype = torch.long)
    if s.ndim == 1:
        assert s.shape[0] == seq_len, f'segment id length {s.shape[0]} != {seq_len}'
        return s.reshape(1, seq_len)
    assert s.ndim == 2 and s.shape[0] in (1, batch) and s.shape[1] == seq_len, f'invalid segment id shape {tuple(s.shape)}'
    return s

def _eval_node_torch(node: GradMask, batch: int, heads: int, q_len: int, k_len: int, device: torch.device) -> Tensor:
    op = node.op
    eval_ch = lambda ch: _eval_node_torch(ch, batch, heads, q_len, k_len, device)

    if op == 'const_bool':
        return torch.full((1, 1, 1, 1), bool(node.args[0]), dtype = torch.bool, device = device)
    if op == 'const_float':
        return torch.full((1, 1, 1, 1), float(node.args[0]), dtype = torch.float32, device = device)

    if op.endswith(('_range', '_index')):
        axis = op[:-6]
        length = _axis_len(axis, batch, heads, q_len, k_len)
        lo, hi = _resolve_range(*node.args, length) if op.endswith('_range') else _resolve_single_index(node.args[0], length)
        idx = torch.arange(length, device = device)
        return _axis_tensor_4d((idx >= lo) & (idx < hi), axis, batch, heads, q_len, k_len, device)

    if op.endswith('_indices'):
        axis = op[:-8]
        length = _axis_len(axis, batch, heads, q_len, k_len)
        return _axis_tensor_4d(_indices_to_bool_1d(node, length, device), axis, batch, heads, q_len, k_len, device)

    if op.endswith('_tensor'):
        return _axis_tensor_4d(node.tensors[0], op[:-7], batch, heads, q_len, k_len, device)

    if op == 'band':
        lo, hi, aligned = node.args
        offset = (k_len - q_len) if aligned else 0
        dist = torch.arange(q_len, device = device).reshape(1, 1, q_len, 1) + offset - torch.arange(k_len, device = device).reshape(1, 1, 1, k_len)
        return (dist >= lo) & (dist <= hi)

    if op == 'seg_cmp':
        cmp_mode = node.args[0]
        qs = _seg_tensor_2d(node.tensors[0], batch, q_len, device).reshape(-1, 1, q_len, 1)
        ks = _seg_tensor_2d(node.tensors[1], batch, k_len, device).reshape(-1, 1, 1, k_len)
        if cmp_mode == GM_SEG_EQ:
            return (qs >= 0) & (qs == ks)
        if cmp_mode == GM_SEG_NE:
            return qs != ks
        return (qs >= 0) & (ks >= 0) & (ks <= qs if cmp_mode == GM_SEG_LE else ks < qs)

    if op == 'seg_rule':
        qs = _seg_tensor_2d(node.tensors[0], batch, q_len, device).reshape(-1, 1, q_len, 1)
        ks = _seg_tensor_2d(node.tensors[1], batch, k_len, device).reshape(-1, 1, 1, k_len)
        rule = node.tensors[2].to(device)
        s = rule.shape[0]
        in_b = (qs >= 0) & (qs < s) & (ks >= 0) & (ks < s)
        out = rule[qs.clamp(0, s - 1), ks.clamp(0, s - 1)]
        return torch.where(in_b, out, False if rule.dtype == torch.bool else 0.0)

    if op == 'dense':
        t = node.tensors[0].to(device)
        assert _is_broadcastable(tuple(t.shape), (batch, heads, q_len, k_len)), (
            f'dense grad_mask shape {tuple(t.shape)} not broadcastable to {(batch, heads, q_len, k_len)}'
        )
        return t.reshape(*((1,) * (4 - t.ndim)), *t.shape)

    if op == 'pad_cols':
        left, pad_val = node.args
        inner_k = max(0, k_len - left)
        inner = _eval_node_torch(node.children[0], batch, heads, q_len, inner_k, device)
        out_dtype = torch.float32 if (not isinstance(pad_val, bool) or inner.is_floating_point()) else torch.bool
        inner = inner.to(out_dtype).expand(*inner.shape[:-1], inner_k)
        pad_t = torch.full((*inner.shape[:-1], min(left, k_len)), pad_val, dtype = out_dtype, device = device)
        return torch.cat((pad_t, inner), dim = -1) if inner_k > 0 else pad_t

    if op == 'not':
        return ~eval_ch(node.children[0])
    if op in _BOOL_BIN_FN:
        return _BOOL_BIN_FN[op](eval_ch(node.children[0]), eval_ch(node.children[1]))
    if op == 'neg':
        return -eval_ch(node.children[0]).float()
    if op in _FLOAT_BIN_FN:
        return _FLOAT_BIN_FN[op](eval_ch(node.children[0]).float(), eval_ch(node.children[1]).float())
    if op == 'where':
        return torch.where(eval_ch(node.children[0]), eval_ch(node.children[1]).float(), eval_ch(node.children[2]).float())
    if op == 'max_c':
        return eval_ch(node.children[0]).float().clamp(min = float(node.args[0]))
    if op == 'min_c':
        return eval_ch(node.children[0]).float().clamp(max = float(node.args[0]))

    raise AssertionError(f'unknown GradMask op: {op}')

# validation

def is_valid_grad_mask(
    grad_mask: GradMaskInput,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device
) -> bool:
    if not exists(grad_mask):
        return True
    try:
        node = coerce_grad_mask(grad_mask)
    except (TypeError, AssertionError):
        return False
    return _validate_node(node, batch, heads, q_len, k_len, device)

def all_valid_grad_masks(
    masks,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device
) -> bool:
    return all(is_valid_grad_mask(m, batch, heads, q_len, k_len, device) for m in masks)

def _validate_node(node: GradMask, batch: int, heads: int, q_len: int, k_len: int, device: torch.device) -> bool:
    op = node.op
    ok_devs = (device, torch.device('cpu'))
    if op == 'pad_cols':
        left = node.args[0]
        return left >= 0 and _validate_node(node.children[0], batch, heads, q_len, max(0, k_len - left), device)
    if op == 'dense':
        t = node.tensors[0]
        return t.device in ok_devs and (t.dtype == torch.bool or t.is_floating_point()) and _is_broadcastable(tuple(t.shape), (batch, heads, q_len, k_len))
    if op.endswith('_indices'):
        if not node.tensors:
            return True
        t = node.tensors[0]
        return t.device in ok_devs and not t.is_floating_point() and t.dtype != torch.bool and not t.is_complex()
    if op.endswith('_tensor'):
        axis = op[:-7]
        t = node.tensors[0]
        if t.device not in ok_devs or not (t.dtype == torch.bool or t.is_floating_point()):
            return False
        if axis in ('row', 'col'):
            return _is_valid_seq_axis_shape(tuple(t.shape), batch, heads, q_len if axis == 'row' else k_len)
        return t.ndim == 1 and t.shape[0] in (1, heads if axis == 'head' else batch)
    if op in ('seg_cmp', 'seg_rule'):
        for s, seq_len in ((node.tensors[0], q_len), (node.tensors[1], k_len)):
            if s.device not in ok_devs or s.is_floating_point() or s.dtype == torch.bool or s.is_complex():
                return False
            if not ((s.ndim == 1 and s.shape[0] == seq_len) or (s.ndim == 2 and s.shape[0] in (1, batch) and s.shape[1] == seq_len)):
                return False
        if op == 'seg_rule':
            r = node.tensors[2]
            if r.device not in ok_devs or r.ndim != 2 or r.shape[0] != r.shape[1] or r.shape[0] < 1 or not (r.dtype == torch.bool or r.is_floating_point()):
                return False
        return True
    return all(_validate_node(ch, batch, heads, q_len, k_len, device) for ch in node.children)

# affine-boolean recognizer -> collapses common modulations to 1-register GM_BOOL_PROG

def _try_affine_bool(node: GradMask) -> tuple[GradMask, float, float] | None:
    if node.has_dense:
        return None
    if node.is_bool:
        return node, 1.0, 0.0
    op = node.op
    if op == 'const_float':
        c = float(node.args[0])
        return GradMask.allow(), c, c
    if op in ('neg', 'max_c', 'min_c'):
        inner = _try_affine_bool(node.children[0])
        if not exists(inner):
            return None
        b, wt, wf = inner
        if op == 'neg':
            return b, -wt, -wf
        c = float(node.args[0])
        fn = max if op == 'max_c' else min
        return b, fn(wt, c), fn(wf, c)
    if op == 'where':
        cond, t_br, f_br = node.children
        ta, fa = _try_affine_bool(t_br), _try_affine_bool(f_br)
        if exists(ta) and exists(fa) and ta[1] == ta[2] and fa[1] == fa[2]:
            return cond, ta[1], fa[1]
        return None
    if op in _FLOAT_BIN_FN:
        a, b = _try_affine_bool(node.children[0]), _try_affine_bool(node.children[1])
        if not (exists(a) and exists(b)):
            return None
        fn = _FLOAT_BIN_FN[op]
        if a[1] == a[2]:
            return b[0], fn(a[1], b[1]), fn(a[1], b[2])
        if b[1] == b[2]:
            return a[0], fn(a[1], b[1]), fn(a[2], b[1])
    return None

def _is_pure_structural(node: GradMask | None) -> bool:
    if not exists(node):
        return True
    return not node.tensors and all(_is_pure_structural(ch) for ch in node.children)

def _pad_last_dim(t: Tensor, shift: int, inner_k: int) -> Tensor:
    if t.shape[-1] == 1 and inner_k != 1:
        t = t.expand(*t.shape[:-1], inner_k)
    return F.pad(t, (shift, 0), value = False if t.dtype == torch.bool else 0.0)

def _lower_pad_cols(node: GradMask, k_len: int) -> GradMask:
    if node.op != 'pad_cols':
        if not node.children:
            return node
        new_ch = tuple(_lower_pad_cols(ch, k_len) for ch in node.children)
        return node if new_ch == node.children else GradMask(node.op, node.is_bool, children = new_ch, args = node.args, tensors = node.tensors, has_dense = node.has_dense)

    left, pad_val = node.args
    inner = _shift_cols(_lower_pad_cols(node.children[0], max(0, k_len - left)), left, k_len)
    return GradMask.where(GradMask.cols(0, min(left, k_len)), pad_val, inner)

def _shift_cols(node: GradMask, shift: int, k_len: int) -> GradMask:
    inner_k = max(0, k_len - shift)
    op = node.op
    if op == 'col_range':
        lo, hi = _resolve_range(*node.args, inner_k)
        return GradMask.cols(lo + shift, hi + shift)
    if op == 'col_index':
        lo, hi = _resolve_single_index(node.args[0], inner_k)
        return GradMask.cols(lo + shift, hi + shift)
    if op == 'col_indices':
        return GradMask.cols(F.pad(_indices_to_bool_1d(node, inner_k, _infer_device(node)), (shift, 0), value = False))
    if op == 'col_tensor':
        return GradMask.cols(_pad_last_dim(node.tensors[0], shift, inner_k))
    if op == 'dense':
        return GradMask.dense(_pad_last_dim(node.tensors[0], shift, inner_k))
    if op == 'band':
        lo, hi, aligned = node.args
        # shifted k' = k + shift -> q + off_new - k' = q + (k_len - q_len) - (k + shift) = q + (inner_k - q_len) - k
        if aligned:
            return node
        return GradMask.band(lo if lo <= -GM_INT_INF else lo - shift, hi if hi >= GM_INT_INF else hi - shift, causal_aligned = False)
    if op in ('seg_cmp', 'seg_rule'):
        return GradMask(op, node.is_bool, args = node.args, tensors = (node.tensors[0], F.pad(node.tensors[1], (shift, 0), value = -1), *node.tensors[2:]))
    if not node.children:
        return node
    return GradMask(op, node.is_bool, children = tuple(_shift_cols(ch, shift, k_len) for ch in node.children), args = node.args, tensors = node.tensors, has_dense = node.has_dense)

# 2-buffer bytecode compiler (gm_ibuf: int32, gm_fbuf: float32)

@dataclass(frozen = True)
class PackedGradMasks:
    modes: tuple[int, int, int, int]    # (q, k, v, bias) in {GM_NONE, GM_BOOL_PROG, GM_FLOAT_PROG, GM_DENSE}
    ibuf: Tensor                        # int32 on target device
    fbuf: Tensor                        # float32 on target device

    @property
    def has_any(self) -> bool:
        return any(m != GM_NONE for m in self.modes)

class _ProgramBuilder:
    def __init__(self, batch: int, heads: int, q_len: int, k_len: int, device: torch.device):
        self.batch, self.heads, self.q_len, self.k_len = batch, heads, q_len, k_len
        self.target = (batch, heads, q_len, k_len)
        self.device = device

        self.ops: list[int] = []
        self.tracks: list[tuple[bool, int, tuple[int, int, int, int]]] = []  # (is_int, offset, (sb, sh, sq, sk))
        self.f_header: list[float] = [0.0] * 8  # reserved [w_true, w_false] x 4 slots
        self.f_chunks: list[Tensor] = []
        self.f_scalars: list[float] = []
        self.f_len: int = 8
        self.i_seg_chunks: list[Tensor] = []
        self.i_seg_len: int = 0

    def _flush_f_scalars(self):
        if self.f_scalars:
            self.f_chunks.append(torch.tensor(self.f_scalars, dtype = torch.float32, device = self.device))
            self.f_scalars = []

    def add_f_const(self, val: float) -> int:
        idx = self.f_len
        self.f_scalars.append(float(val))
        self.f_len += 1
        return idx

    def add_f_track(self, tensor: Tensor, target_shape: tuple[int, int, int, int], *, override_sq: int | None = None) -> int:
        self._flush_f_scalars()
        t_f32, strides = _broadcast_strides(tensor.to(device = self.device, dtype = torch.float32), target_shape)
        if exists(override_sq):
            strides = (strides[0], strides[1], override_sq, strides[3])
        flat = t_f32.reshape(-1)
        off = self.f_len
        self.f_chunks.append(flat)
        self.f_len += flat.numel()
        self.tracks.append((False, off, strides))
        return len(self.tracks) - 1

    def add_seg_track(self, seg: Tensor, is_query: bool) -> int:
        s = _seg_tensor_2d(seg, self.batch, self.q_len if is_query else self.k_len, self.device).to(torch.int32).contiguous()
        sb = s.stride(0) if s.shape[0] > 1 else 0
        flat = s.reshape(-1)
        off = self.i_seg_len
        self.i_seg_chunks.append(flat)
        self.i_seg_len += flat.numel()
        self.tracks.append((True, off, (sb, 0, int(is_query), int(not is_query))))
        return len(self.tracks) - 1

    def add_seg_rule_tracks(self, node: GradMask) -> tuple[int, int, int]:
        q_tid = self.add_seg_track(node.tensors[0], True)
        k_tid = self.add_seg_track(node.tensors[1], False)
        rule = node.tensors[2]
        s = rule.shape[0]
        r_tid = self.add_f_track(rule.reshape(1, 1, s, s), (1, 1, s, s), override_sq = s)
        return q_tid, k_tid, r_tid

    def emit(self, opcode: int, a0: int = 0, a1: int = 0, a2: int = 0):
        self.ops.extend((opcode, a0, a1, a2))

    def emit_bool(self, node: GradMask, depth: int = 0) -> int:
        assert depth < GM_MAX_BOOL_DEPTH, f'GradMask boolean stack depth exceeds {GM_MAX_BOOL_DEPTH}'
        op = node.op
        if op == 'const_bool':
            self.emit(GM_OP_TRUE if node.args[0] else GM_OP_FALSE)
            return depth + 1
        if op.endswith(('_range', '_index')):
            axis = op[:-6]
            length = _axis_len(axis, *self.target)
            lo, hi = _resolve_range(*node.args, length) if op.endswith('_range') else _resolve_single_index(node.args[0], length)
            self.emit(_AXIS_RANGE_OP[axis], lo, hi)
            return depth + 1
        if op.endswith(('_indices', '_tensor')):
            is_idx = op.endswith('_indices')
            axis = op[:-8] if is_idx else op[:-7]
            raw = _indices_to_bool_1d(node, _axis_len(axis, *self.target), self.device) if is_idx else node.tensors[0]
            t4 = _axis_tensor_4d(raw, axis, *self.target, self.device)
            self.emit(GM_OP_TRACK_MASK, self.add_f_track(t4, self.target))
            return depth + 1
        if op == 'band':
            lo, hi, aligned = node.args
            self.emit(GM_OP_BAND, lo, hi, int(aligned))
            return depth + 1
        if op == 'seg_cmp':
            self.emit(GM_OP_SEG_CMP, self.add_seg_track(node.tensors[0], True), self.add_seg_track(node.tensors[1], False), node.args[0])
            return depth + 1
        if op == 'seg_rule':
            self.emit(GM_OP_SEG_RULE, *self.add_seg_rule_tracks(node))
            return depth + 1
        if op == 'not':
            d = self.emit_bool(node.children[0], depth)
            self.emit(GM_OP_NOT)
            return d
        if op in _BOOL_BIN_OP:
            c0, c1 = self._bool_cost(node.children[0]), self._bool_cost(node.children[1])
            first, second = (node.children[1], node.children[0]) if c1 > c0 else node.children
            d1 = self.emit_bool(first, depth)
            d2 = self.emit_bool(second, depth + 1)
            self.emit(_BOOL_BIN_OP[op])
            return max(d1, d2)
        raise AssertionError(f'non-boolean node in emit_bool: {op}')

    def _bool_cost(self, node: GradMask) -> int:
        if node.op == 'not':
            return self._bool_cost(node.children[0])
        if node.op in _BOOL_BIN_OP:
            c0, c1 = self._bool_cost(node.children[0]), self._bool_cost(node.children[1])
            return (c0 + 1) if c0 == c1 else max(c0, c1)
        return 1

    def _float_cost(self, node: GradMask) -> int:
        if node.is_bool or node.op in ('const_float', 'row_tensor', 'col_tensor', 'head_tensor', 'batch_tensor', 'seg_rule'):
            return 1
        if node.op in ('neg', 'max_c', 'min_c'):
            return self._float_cost(node.children[0])
        if node.op in ('where', 'add', 'mul'):
            ch = node.children[1:] if node.op == 'where' else node.children
            c0, c1 = self._float_cost(ch[0]), self._float_cost(ch[1])
            return (c0 + 1) if c0 == c1 else max(c0, c1)
        if node.op == 'sub':
            return max(self._float_cost(node.children[0]), self._float_cost(node.children[1]) + 1)
        return GM_MAX_FLOAT_DEPTH + 1

    def emit_float(self, node: GradMask):
        if node.is_bool:
            self.emit_bool(node)
            self.emit(GM_OP_PUSH_BOOL, self.add_f_const(1.0))
            return
        op = node.op
        if op == 'const_float':
            self.emit(GM_OP_PUSH_CONST, self.add_f_const(node.args[0]))
            return
        if op.endswith('_tensor'):
            t4 = _axis_tensor_4d(node.tensors[0], op[:-7], *self.target, self.device)
            self.emit(GM_OP_PUSH_TRACK, self.add_f_track(t4, self.target))
            return
        if op == 'seg_rule':
            self.emit(GM_OP_PUSH_SEG_W, *self.add_seg_rule_tracks(node))
            return
        if op == 'neg':
            self.emit_float(node.children[0])
            self.emit(GM_OP_NEG_F)
            return
        if op in ('max_c', 'min_c'):
            self.emit_float(node.children[0])
            self.emit(GM_OP_MAX_C if op == 'max_c' else GM_OP_MIN_C, self.add_f_const(node.args[0]))
            return
        if op == 'where':
            cond, t_br, f_br = node.children
            if self._float_cost(f_br) > self._float_cost(t_br):
                self.emit_float(f_br)
                self.emit_float(t_br)
                self.emit_bool(~cond)
            else:
                self.emit_float(t_br)
                self.emit_float(f_br)
                self.emit_bool(cond)
            self.emit(GM_OP_WHERE_F)
            return
        if op in ('add', 'mul'):
            c0, c1 = self._float_cost(node.children[0]), self._float_cost(node.children[1])
            first, second = (node.children[1], node.children[0]) if c1 > c0 else node.children
            if op == 'mul' and (
                (first.op == 'const_float' and second.is_bool)
                or (second.op == 'const_float' and first.is_bool)
            ):
                c_node, b_node = (first, second) if first.op == 'const_float' else (second, first)
                self.emit_bool(b_node)
                self.emit(GM_OP_PUSH_BOOL, self.add_f_const(c_node.args[0]))
                return
            self.emit_float(first)
            self.emit_float(second)
            self.emit(GM_OP_ADD_F if op == 'add' else GM_OP_MUL_F)
            return
        if op == 'sub':
            self.emit_float(node.children[0])
            self.emit_float(node.children[1])
            self.emit(GM_OP_SUB_F)
            return
        raise AssertionError(f'unsupported float op in emit_float: {op}')

    def compile_slot(self, slot: int, node: GradMask | None) -> tuple[int, int, int, int]:
        if not exists(node):
            return GM_NONE, 0, 0, slot * 2

        node = _lower_pad_cols(node, self.k_len)

        # fast path: affine function of a single boolean expression -> 1-register GM_BOOL_PROG
        affine = _try_affine_bool(node)
        if exists(affine):
            bool_node, w_true, w_false = affine
            is_identity = (
                (w_true == 1.0 and w_false == 1.0)
                or (bool_node.op == 'const_bool' and (w_true if bool_node.args[0] else w_false) == 1.0)
            )
            if is_identity:
                return GM_NONE, 0, 0, slot * 2
            self.f_header[slot * 2 : slot * 2 + 2] = (w_true, w_false)
            op_start = GM_HEADER_INTS + len(self.ops)
            self.emit_bool(bool_node)
            op_count = (GM_HEADER_INTS + len(self.ops) - op_start) // 4
            return GM_BOOL_PROG, op_start, op_count, slot * 2

        # general float program (strictly O(1)/O(N)) if no dense leaf & fits 4-slot register stack
        if not node.has_dense and self._float_cost(node) <= GM_MAX_FLOAT_DEPTH:
            op_start = GM_HEADER_INTS + len(self.ops)
            self.emit_float(node)
            op_count = (GM_HEADER_INTS + len(self.ops) - op_start) // 4
            return GM_FLOAT_PROG, op_start, op_count, slot * 2

        # dense fallback (preserves minimal broadcast strides)
        dense_t = _eval_node_torch(node, *self.target, self.device)
        return GM_DENSE, self.add_f_track(dense_t, self.target), 0, slot * 2

    def finalize(self, slot_headers: list[tuple[int, int, int, int]]) -> PackedGradMasks:
        modes = tuple(h[0] for h in slot_headers)
        meta_base = GM_HEADER_INTS + len(self.ops)
        seg_base = meta_base + len(self.tracks) * GM_TRACK_INTS

        header = [x for h in slot_headers for x in h] + [meta_base, 0, 0, 0]
        meta = [
            v
            for is_int, off, strides in self.tracks
            for val in ((seg_base + off) if is_int else off, *strides)
            for v in _encode_u62(val)
        ]

        i_prefix = torch.tensor(header + self.ops + meta, dtype = torch.int32, device = self.device)
        ibuf = torch.cat((i_prefix, *self.i_seg_chunks)) if self.i_seg_chunks else i_prefix

        self._flush_f_scalars()
        f_head = torch.tensor(self.f_header, dtype = torch.float32, device = self.device)
        fbuf = torch.cat((f_head, *self.f_chunks)) if self.f_chunks else f_head

        return PackedGradMasks(modes = modes, ibuf = ibuf.contiguous(), fbuf = fbuf.contiguous())

def _build_packed(
    masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None],
    batch: int, heads: int, q_len: int, k_len: int, device: torch.device
) -> PackedGradMasks:
    builder = _ProgramBuilder(batch, heads, q_len, k_len, device)
    return builder.finalize([builder.compile_slot(i, m) for i, m in enumerate(masks)])

@lru_cache(maxsize = 256)
def _pack_structural_cached(
    gm_q: GradMask | None,
    gm_k: GradMask | None,
    gm_v: GradMask | None,
    gm_bias: GradMask | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device_type: str,
    device_index: int | None
) -> PackedGradMasks:
    device = torch.device(device_type) if not exists(device_index) else torch.device(device_type, device_index)
    return _build_packed((gm_q, gm_k, gm_v, gm_bias), batch, heads, q_len, k_len, device)

def pack_grad_masks(
    gm_q: GradMask | None,
    gm_k: GradMask | None,
    gm_v: GradMask | None,
    gm_bias: GradMask | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    device: torch.device,
    *,
    dummy_i32: Tensor | None = None,
    dummy_f32: Tensor | None = None
) -> PackedGradMasks:
    masks = (gm_q, gm_k, gm_v, gm_bias)
    if not has_any_grad_mask(*masks):
        return PackedGradMasks(
            modes = (GM_NONE, GM_NONE, GM_NONE, GM_NONE),
            ibuf = dummy_i32 if exists(dummy_i32) else torch.zeros(1, dtype = torch.int32, device = device),
            fbuf = dummy_f32 if exists(dummy_f32) else torch.zeros(1, dtype = torch.float32, device = device)
        )

    if all(_is_pure_structural(m) for m in masks):
        dev_idx = torch.cuda.current_device() if (not exists(device.index) and device.type == 'cuda') else device.index
        return _pack_structural_cached(*masks, batch, heads, q_len, k_len, device.type, dev_idx)

    return _build_packed(masks, batch, heads, q_len, k_len, device)
