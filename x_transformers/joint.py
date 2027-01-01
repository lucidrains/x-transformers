from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import chain
from typing import Literal, Sequence

import torch
from torch import Tensor, cat, einsum, is_tensor
from torch.nn import Module, ModuleList
from torch.nn.attention.flex_attention import BlockMask

import einx
from einops import pack, rearrange, reduce, repeat

from torch_einops_utils import and_masks, pad_at_dim, pad_left_at_dim, slice_right_at_dim
from torch_einops_utils.shape import divisible_by, exists, is_shape, shape, size

from x_transformers.attend import DualPolarPosEmb, DualRotaryPosEmb, Intermediates
from x_transformers.attend.flash_utils import unpack_polar_pair, unpack_rotary_pair
from x_transformers.x_transformers import (
    Attention,
    AttentionProjectionState,
    DataDependentAlibi,
    FeedForward,
    PerRowDataDependentAlibi,
    PolarEmbedding,
    RotaryEmbedding,
)

# helpers

def default(val, d):
    return val if exists(val) else d

def is_int_like(val) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    return is_tensor(val) and val.ndim == 0 and not val.is_floating_point() and val.dtype != torch.bool

def to_int(val) -> int:
    return int(val.item()) if is_tensor(val) else int(val)

def is_seq(val) -> bool:
    return isinstance(val, (tuple, list))

def expand_kv_heads(tensor: Tensor, target_kv_heads: int) -> Tensor:
    kv_heads = size(tensor, 'b [hkv] ...')
    if kv_heads == target_kv_heads:
        return tensor
    return repeat(tensor, 'b hkv ... -> b (r hkv) ...', r = target_kv_heads // kv_heads)

def reduce_kv_heads(tensor: Tensor, target_kv_heads: int) -> Tensor:
    kv_heads = size(tensor, 'b [hkv] ...')
    if kv_heads == target_kv_heads:
        return tensor
    return reduce(tensor, 'b (r hkv) ... -> b hkv ...', 'mean', hkv = target_kv_heads)

def cat_batch_broadcast(first: Tensor, second: Tensor, dim: int) -> Tensor:
    batch = max(size(first, '[b] ...'), size(second, '[b] ...'))
    first = repeat(first, '1 ... -> b ...', b = batch) if size(first, '[b] ...') != batch else first
    second = repeat(second, '1 ... -> b ...', b = batch) if size(second, '[b] ...') != batch else second
    return cat((first, second), dim = dim)

def pad_rotary_left(rotary_emb, pad_len: int):
    if pad_len <= 0:
        return rotary_emb
    freqs, scale = unpack_rotary_pair(rotary_emb)
    freqs = pad_left_at_dim(freqs, pad_len, dim = -2, value = 0.)
    scale = pad_left_at_dim(scale, pad_len, dim = -2, value = 1.) if is_tensor(scale) else scale
    return (freqs, scale)

def pad_polar_left(polar_emb, pad_len: int):
    if pad_len <= 0:
        return polar_emb
    freqs, bias = unpack_polar_pair(polar_emb)
    freqs = pad_left_at_dim(freqs, pad_len, dim = -2, value = 0.)
    return (freqs, bias)

def inspect_input_seq(x):
    if is_seq(x):
        assert len(x) > 0, 'input tuple cannot be empty'
        batch = size(x[0], '... [b] n d')
        device = x[0].device
        tuple_lens = tuple(size(tensor, '... b [n] d') for tensor in x)
        assert all(size(tensor, '... [b] n d') == batch for tensor in x), 'all tensors in input tuple must share batch size'
        return True, batch, sum(tuple_lens), device, tuple_lens

    batch, seq_len = shape(x, '... [b] [n] d')
    return False, batch, seq_len, x.device, None

# modality routing

@dataclass(frozen = True)
class DualPosCache:
    k_span_ids: Tensor                  # (b_or_1, total_k) int32
    k_intra_freqs: Tensor               # (b_or_1, total_k, pos_dim) float32
    k_inter_freqs: Tensor               # (b_or_1, total_k, pos_dim) float32
    next_span_id: Tensor                # (b_or_1,) int64
    next_inter_pos: Tensor              # (b_or_1,) int64
    last_span_id: Tensor                # (b_or_1,) int64
    last_span_modality: Tensor          # (b_or_1,) int64
    last_span_len: Tensor               # (b_or_1,) int64

@dataclass
class ModalityRouting:
    mode: str                                            # 'single' | 'spans' | 'ragged'
    batch: int
    seq_len: int
    single_modality: int | None = None
    single_shape: tuple[int, ...] | None = None
    span_lens: tuple[int, ...] | None = None
    span_types: tuple[int, ...] | None = None
    span_shapes: tuple[tuple[int, ...], ...] | None = None
    total_len: int | None = None
    token_types: Tensor | None = None                    # (b, n)
    span_ids: Tensor | None = None                       # (b, n)
    valid_mask: Tensor | None = None                     # (b, n) bool
    lens_2d: Tensor | None = None                        # (b, s)
    shapes_3d: Tensor | None = None                      # (b, s, max_d)

def parse_python_lens(modality_lens) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    span_lens, span_shapes = [], []

    for entry in modality_lens:
        if is_int_like(entry):
            span_len = to_int(entry)
            assert span_len >= 0, f'modality_lens entries must be non-negative, got {span_len}'
            span_lens.append(span_len)
            span_shapes.append((span_len,))
        elif is_seq(entry):
            assert len(entry) >= 1, 'grid shape tuple in modality_lens cannot be empty'
            grid_shape = tuple(to_int(extent) for extent in entry)
            assert all(extent >= 0 for extent in grid_shape), f'grid shape entries must be non-negative, got {grid_shape}'
            span_lens.append(math.prod(grid_shape))
            span_shapes.append(grid_shape)
        else:
            raise AssertionError(f'unsupported modality_lens entry: {type(entry)}')

    return tuple(span_lens), tuple(span_shapes)

def resolve_python_span_types(modality_types, span_lens: tuple[int, ...], num_modalities: int) -> tuple[int, ...]:
    num_spans = len(span_lens)

    if not exists(modality_types):
        assert num_spans == num_modalities, f'modality_types required when num spans ({num_spans}) != num modalities ({num_modalities})'
        return tuple(range(num_spans))

    if is_int_like(modality_types):
        modality = to_int(modality_types)
        assert -1 <= modality < num_modalities, f'modality type {modality} out of range [-1, {num_modalities - 1}]'
        return (modality,) * num_spans

    assert is_seq(modality_types) and len(modality_types) == num_spans, (
        f'modality_types length must match num spans ({num_spans})'
    )
    span_types = tuple(to_int(modality) for modality in modality_types)

    for span_len, modality in zip(span_lens, span_types):
        assert span_len == 0 or -1 <= modality < num_modalities, f'modality type {modality} out of range [-1, {num_modalities - 1}]'

    return span_types

def resolve_types_2d(modality_types, batch: int, num_spans: int, num_modalities: int, device: torch.device) -> Tensor:
    if not exists(modality_types):
        assert num_spans == num_modalities, f'modality_types required when num spans ({num_spans}) != num modalities ({num_modalities})'
        return repeat(torch.arange(num_spans, dtype = torch.long, device = device), 's -> b s', b = batch)

    if is_int_like(modality_types):
        return torch.full((batch, num_spans), to_int(modality_types), dtype = torch.long, device = device)

    if is_seq(modality_types):
        assert len(modality_types) == num_spans, f'modality_types length ({len(modality_types)}) != num spans ({num_spans})'
        return repeat(torch.tensor(modality_types, dtype = torch.long, device = device), 's -> b s', b = batch)

    assert is_tensor(modality_types), f'unsupported modality_types: {type(modality_types)}'
    types_tensor = modality_types.to(device = device, dtype = torch.long)

    if is_shape(types_tensor, 's'):
        shape(types_tensor, 's', s = num_spans)
        return repeat(types_tensor, 's -> b s', b = batch)

    if is_shape(types_tensor, '1 s', s = num_spans):
        return repeat(types_tensor, '1 s -> b s', b = batch)

    shape(types_tensor, 'b s', b = batch, s = num_spans)
    return types_tensor

def normalize_shapes_3d(modality_shapes: Tensor, batch: int, num_spans: int | None, device: torch.device) -> Tensor:
    assert is_tensor(modality_shapes) and not modality_shapes.is_floating_point() and modality_shapes.dtype != torch.bool, (
        'modality_shapes must be an integer tensor'
    )
    shapes_tensor = modality_shapes.to(device = device, dtype = torch.long)
    assert (shapes_tensor >= 0).all()

    if is_shape(shapes_tensor, 's d'):
        shapes_tensor = repeat(shapes_tensor, 's d -> b s d', b = batch)
    elif is_shape(shapes_tensor, '1 s d'):
        shapes_tensor = repeat(shapes_tensor, '1 s d -> b s d', b = batch)

    _, shape_spans, max_axes = shape(shapes_tensor, 'b s d', b = batch)
    assert max_axes >= 1
    assert not exists(num_spans) or shape_spans == num_spans, f'modality_shapes num_spans ({shape_spans}) != ({num_spans})'
    return shapes_tensor

def shapes_to_lens_2d(shapes_3d: Tensor, types_2d: Tensor, pos_dims: tuple[int, ...] | None) -> Tensor:
    if not exists(pos_dims):
        return shapes_3d.prod(dim = -1)

    max_axes = size(shapes_3d, 'b s [d]')
    lens_2d = shapes_3d[..., 0].clone()

    for modality, num_axes in enumerate(pos_dims):
        modality_mask = types_2d == modality
        if not modality_mask.any():
            continue
        assert num_axes <= max_axes, f'modality {modality} needs {num_axes} axes, got {max_axes}'
        modality_lens = shapes_3d[..., 0] if num_axes == 0 else shapes_3d[..., :num_axes].prod(dim = -1)
        lens_2d = torch.where(modality_mask, modality_lens, lens_2d)

    return lens_2d

def span_valid_mask(batch: int, seq_len: int, span_lens: tuple[int, ...], span_types: tuple[int, ...], device: torch.device) -> Tensor | None:
    if sum(span_lens) == seq_len and not any(span_len > 0 and modality < 0 for span_len, modality in zip(span_lens, span_types)):
        return None

    valid_1d = torch.zeros(seq_len, dtype = torch.bool, device = device)
    offset = 0
    for span_len, modality in zip(span_lens, span_types):
        if span_len > 0 and modality >= 0:
            valid_1d[offset:offset + span_len] = True
        offset += span_len

    return repeat(valid_1d, 'n -> b n', b = batch)

def contiguous_run_span_ids(token_types: Tensor) -> Tensor:
    if size(token_types, 'b [n]') == 0:
        return token_types.clone()
    run_changes = token_types[:, 1:] != token_types[:, :-1]
    span_ids = pad_left_at_dim(run_changes.long().cumsum(dim = -1), 1, value = 0)
    return span_ids.masked_fill(token_types < 0, -1)

def lens_types_to_token_map(lens_2d: Tensor, types_2d: Tensor, seq_len: int, num_modalities: int) -> tuple[Tensor, Tensor]:
    batch, num_spans = shape(lens_2d, 'b s')
    shape(types_2d, 'b s', b = batch, s = num_spans)
    assert not lens_2d.is_floating_point() and lens_2d.dtype != torch.bool
    assert not types_2d.is_floating_point() and types_2d.dtype != torch.bool

    device = lens_2d.device
    lens_2d, types_2d = lens_2d.long(), types_2d.long()

    assert (lens_2d >= 0).all(), 'modality_lens must be non-negative'
    assert (lens_2d.sum(dim = -1) <= seq_len).all(), f'sum of modality_lens exceeds sequence length ({seq_len})'

    active_spans = lens_2d > 0
    if active_spans.any():
        active_types = types_2d[active_spans]
        assert ((active_types >= -1) & (active_types < num_modalities)).all(), f'modality_types must be in [-1, {num_modalities - 1}]'

    if num_spans == 0 or seq_len == 0:
        empty = torch.full((batch, seq_len), -1, dtype = torch.long, device = device)
        return empty, empty

    span_ends = lens_2d.cumsum(dim = -1).contiguous()
    positions = repeat(torch.arange(seq_len, device = device, dtype = torch.long), 'n -> b n', b = batch).contiguous()
    span_idx = torch.searchsorted(span_ends, positions, right = True)
    in_bounds = span_idx < num_spans
    safe_idx = span_idx.clamp(max = num_spans - 1)

    token_types = types_2d.gather(1, safe_idx).masked_fill(~in_bounds, -1)
    span_ids = span_idx.masked_fill(~in_bounds | (token_types < 0), -1)
    return token_types, span_ids

def resolve_modality_routing(
    *,
    batch: int,
    seq_len: int,
    num_modalities: int,
    device: torch.device,
    modality_lens = None,
    modality_types = None,
    modality_shapes: Tensor | None = None,
    tuple_lens: tuple[int, ...] | None = None,
    mixed_causal: bool = False,
    modality_causal: tuple[bool, ...] = (),
    need_span_ids: bool = False,
    modality_pos_dims: tuple[int, ...] | None = None,
) -> ModalityRouting:
    # 1. tuple input -> always spans mode

    if exists(tuple_lens):
        span_shapes, shapes_3d = None, None
        if exists(modality_lens):
            assert is_seq(modality_lens), 'modality_lens cannot be a tensor when x is a tuple of tensors'
            parsed_lens, span_shapes = parse_python_lens(modality_lens)
            assert parsed_lens == tuple_lens, f'modality_lens {parsed_lens} != tuple lengths {tuple_lens}'

        span_types = resolve_python_span_types(modality_types, tuple_lens, num_modalities)
        if exists(modality_shapes):
            shapes_3d = normalize_shapes_3d(modality_shapes, batch, len(tuple_lens), device)
            types_2d = repeat(torch.tensor(span_types, dtype = torch.long, device = device), 's -> b s', b = batch)
            expected_lens = repeat(torch.tensor(tuple_lens, dtype = torch.long, device = device), 's -> b s', b = batch)
            assert torch.equal(shapes_to_lens_2d(shapes_3d, types_2d, modality_pos_dims), expected_lens), (
                'modality_shapes products do not match tuple lengths'
            )

        return ModalityRouting(
            mode = 'spans', batch = batch, seq_len = seq_len,
            span_lens = tuple_lens, span_types = span_types,
            span_shapes = default(span_shapes, tuple((span_len,) for span_len in tuple_lens)),
            total_len = sum(tuple_lens),
            valid_mask = span_valid_mask(batch, seq_len, tuple_lens, span_types, device),
            shapes_3d = shapes_3d,
        )

    # 2. neither lens nor shapes nor types -> single-modality default

    if not exists(modality_lens) and not exists(modality_types) and not exists(modality_shapes):
        assert num_modalities == 1, f'must provide modality_lens and/or modality_types for {num_modalities} modalities'
        return ModalityRouting(mode = 'single', batch = batch, seq_len = seq_len, single_modality = 0, single_shape = (seq_len,))

    # 3. modality_shapes without modality_lens -> derive lens_2d

    if not exists(modality_lens) and exists(modality_shapes):
        shapes_3d = normalize_shapes_3d(modality_shapes, batch, None, device)
        num_spans = size(shapes_3d, 'b [s] d')
        types_2d = resolve_types_2d(modality_types, batch, num_spans, num_modalities, device)
        lens_2d = shapes_to_lens_2d(shapes_3d, types_2d, modality_pos_dims)
        token_types, span_ids = lens_types_to_token_map(lens_2d, types_2d, seq_len, num_modalities)
        return ModalityRouting(
            mode = 'ragged', batch = batch, seq_len = seq_len,
            token_types = token_types, span_ids = span_ids,
            valid_mask = (token_types >= 0) if (token_types < 0).any() else None,
            lens_2d = lens_2d, shapes_3d = shapes_3d,
        )

    # 4. modality_types only -> single int, python run-length spans, or per-token tensor

    if not exists(modality_lens):
        if is_int_like(modality_types):
            modality = to_int(modality_types)
            assert 0 <= modality < num_modalities, f'modality type {modality} out of range [0, {num_modalities - 1}]'
            return ModalityRouting(mode = 'single', batch = batch, seq_len = seq_len, single_modality = modality, single_shape = (seq_len,))

        if is_seq(modality_types):
            assert len(modality_types) == seq_len, f'modality_types length ({len(modality_types)}) != seq_len ({seq_len})'
            run_lens, run_types = [], []
            for raw_modality in modality_types:
                modality = to_int(raw_modality)
                assert -1 <= modality < num_modalities, f'modality type {modality} out of range [-1, {num_modalities - 1}]'
                if run_types and run_types[-1] == modality:
                    run_lens[-1] += 1
                else:
                    run_lens.append(1)
                    run_types.append(modality)

            if len(run_types) == 1 and run_types[0] >= 0:
                return ModalityRouting(mode = 'single', batch = batch, seq_len = seq_len, single_modality = run_types[0], single_shape = (seq_len,))

            span_lens, span_types = tuple(run_lens), tuple(run_types)
            return ModalityRouting(
                mode = 'spans', batch = batch, seq_len = seq_len,
                span_lens = span_lens, span_types = span_types,
                span_shapes = tuple((span_len,) for span_len in span_lens),
                total_len = seq_len, valid_mask = span_valid_mask(batch, seq_len, span_lens, span_types, device),
            )

        assert is_tensor(modality_types) and not modality_types.is_floating_point() and modality_types.dtype != torch.bool
        types_tensor = modality_types.to(device = device, dtype = torch.long)

        if is_shape(types_tensor, 'n'):
            len_1d = size(types_tensor, '[n]')
            if len_1d == seq_len:
                types_tensor = repeat(types_tensor, 'n -> b n', b = batch)
            elif seq_len == 1 and len_1d == batch:
                types_tensor = rearrange(types_tensor, 'b -> b 1')
            else:
                raise AssertionError(f'1D modality_types length {len_1d} != seq_len ({seq_len})')
        else:
            types_batch, types_seq_len = shape(types_tensor, 'b n')
            assert types_batch in (1, batch) and types_seq_len in (1, seq_len), (
                f'modality_types shape {tuple(types_tensor.shape)} incompatible with ({batch}, {seq_len})'
            )
            if types_batch == 1:
                types_tensor = repeat(types_tensor, '1 n -> b n', b = batch)
            if types_seq_len == 1:
                types_tensor = repeat(types_tensor, 'b 1 -> b n', n = seq_len)

        assert ((types_tensor >= -1) & (types_tensor < num_modalities)).all(), f'modality_types must be in [-1, {num_modalities - 1}]'
        return ModalityRouting(
            mode = 'ragged', batch = batch, seq_len = seq_len,
            token_types = types_tensor,
            span_ids = contiguous_run_span_ids(types_tensor) if (mixed_causal or need_span_ids) else None,
            valid_mask = (types_tensor >= 0) if (types_tensor < 0).any() else None,
        )

    # 5. modality_lens provided -> fast python spans path or vectorized tensor ragged path

    lens_is_py = is_seq(modality_lens)
    types_is_py = not exists(modality_types) or is_int_like(modality_types) or is_seq(modality_types)

    if lens_is_py and types_is_py and not exists(modality_shapes):
        span_lens, span_shapes = parse_python_lens(modality_lens)
        total_len = sum(span_lens)
        assert total_len <= seq_len, f'sum of modality_lens ({total_len}) exceeds seq_len ({seq_len})'
        span_types = resolve_python_span_types(modality_types, span_lens, num_modalities)

        non_empty = [(span_len, modality, grid_shape) for span_len, modality, grid_shape in zip(span_lens, span_types, span_shapes) if span_len > 0]
        if (
            total_len == seq_len
            and len(non_empty) >= 1
            and all(modality == non_empty[0][1] and modality >= 0 for _, modality, _ in non_empty)
            and (len(non_empty) == 1 or (not need_span_ids and (not mixed_causal or modality_causal[non_empty[0][1]])))
        ):
            return ModalityRouting(
                mode = 'single', batch = batch, seq_len = seq_len,
                single_modality = non_empty[0][1],
                single_shape = non_empty[0][2] if len(non_empty) == 1 else (seq_len,),
            )

        return ModalityRouting(
            mode = 'spans', batch = batch, seq_len = seq_len,
            span_lens = span_lens, span_types = span_types, span_shapes = span_shapes,
            total_len = total_len, valid_mask = span_valid_mask(batch, seq_len, span_lens, span_types, device),
        )

    parsed_shapes = None
    if lens_is_py:
        parsed_lens, parsed_shapes = parse_python_lens(modality_lens)
        lens_tensor = torch.tensor(parsed_lens, dtype = torch.long, device = device)
    else:
        assert is_tensor(modality_lens), f'unsupported modality_lens: {type(modality_lens)}'
        lens_tensor = modality_lens.to(device = device, dtype = torch.long)

    if is_shape(lens_tensor, 's'):
        lens_2d = repeat(lens_tensor, 's -> b s', b = batch)
    elif is_shape(lens_tensor, '1 s'):
        lens_2d = repeat(lens_tensor, '1 s -> b s', b = batch)
    else:
        shape(lens_tensor, 'b s', b = batch)
        lens_2d = lens_tensor

    num_spans = size(lens_2d, 'b [s]')
    types_2d = resolve_types_2d(modality_types, batch, num_spans, num_modalities, device)

    shapes_3d = None
    if exists(modality_shapes):
        shapes_3d = normalize_shapes_3d(modality_shapes, batch, num_spans, device)
        active_spans = (lens_2d > 0) & (types_2d >= 0)
        if active_spans.any():
            assert torch.equal(shapes_to_lens_2d(shapes_3d, types_2d, modality_pos_dims)[active_spans], lens_2d[active_spans]), (
                'modality_shapes products do not match modality_lens on active spans'
            )
    elif exists(parsed_shapes) and any(len(grid_shape) > 1 for grid_shape in parsed_shapes):
        max_axes = max(len(grid_shape) for grid_shape in parsed_shapes)
        padded_rows = [list(grid_shape) + [1] * (max_axes - len(grid_shape)) for grid_shape in parsed_shapes]
        shapes_3d = repeat(torch.tensor(padded_rows, dtype = torch.long, device = device), 's d -> b s d', b = batch)

    token_types, span_ids = lens_types_to_token_map(lens_2d, types_2d, seq_len, num_modalities)
    return ModalityRouting(
        mode = 'ragged', batch = batch, seq_len = seq_len,
        token_types = token_types, span_ids = span_ids,
        valid_mask = (token_types >= 0) if (token_types < 0).any() else None,
        lens_2d = lens_2d, shapes_3d = shapes_3d,
    )

# span / ragged tensor slicing, gathering, scattering, reassembly

def slice_spans(tensor, span_lens: tuple[int, ...], total_len: int, seq_dim: int = -2, batch: int | None = None) -> list:
    if not exists(tensor):
        return [None] * len(span_lens)
    if is_seq(tensor):
        assert len(tensor) == len(span_lens), f'tuple length ({len(tensor)}) != num spans ({len(span_lens)})'
        return list(tensor)

    cur_len = size(tensor, '... [n] d') if seq_dim == -2 else size(tensor, '... [n]')
    if cur_len == 1 and total_len != 1:
        pattern = '... 1 d -> ... n d' if seq_dim == -2 else '... 1 -> ... n'
        tensor = repeat(tensor, pattern, n = total_len)

    if exists(batch) and seq_dim == -2 and is_shape(tensor, '... 1 n d') and batch > 1:
        tensor = repeat(tensor, '... 1 n d -> ... b n d', b = batch)

    return list(tensor.narrow(seq_dim, 0, total_len).split(span_lens, dim = seq_dim))

def cat_spans(items: list, dim: int = -2):
    if all(not exists(item) for item in items):
        return None
    assert all(exists(item) for item in items), 'cannot mix None and Tensor across spans of the same modality'
    return items[0] if len(items) == 1 else cat(items, dim = dim)

def slice_scale_offset(pair, span_lens: tuple[int, ...], total_len: int, batch: int) -> list:
    if not exists(pair):
        return [None] * len(span_lens)
    scale, offset = pair
    scale_spans = slice_spans(scale, span_lens, total_len, batch = batch) if is_tensor(scale) else [scale] * len(span_lens)
    offset_spans = slice_spans(offset, span_lens, total_len, batch = batch) if is_tensor(offset) else [offset] * len(span_lens)
    return list(zip(scale_spans, offset_spans))

def cat_scale_offset(pairs: list):
    if all(not exists(pair) for pair in pairs):
        return None
    if len(pairs) == 1:
        return pairs[0]
    scales, offsets = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    return (
        cat(scales, dim = -2) if is_tensor(scales[0]) else scales[0],
        cat(offsets, dim = -2) if is_tensor(offsets[0]) else offsets[0],
    )

def gather_tokens(tensor: Tensor | None, flat_indices: Tensor, batch: int, seq_len: int) -> Tensor | None:
    if not exists(tensor):
        return None
    tensor_batch, tensor_seq_len = shape(tensor, '... [b] [n] d')
    assert tensor_batch in (1, batch) and tensor_seq_len in (1, seq_len), (
        f'cannot broadcast {tuple(tensor.shape)} to ({batch}, {seq_len})'
    )
    if tensor_batch != batch:
        tensor = repeat(tensor, '... 1 n d -> ... b n d', b = batch)
    if tensor_seq_len != seq_len:
        tensor = repeat(tensor, '... b 1 d -> ... b n d', n = seq_len)
    flat_tokens = rearrange(tensor, '... b n d -> ... (b n) d')
    return rearrange(flat_tokens.index_select(-2, flat_indices), '... t d -> ... 1 t d')

def gather_heads(tensor: Tensor | None, flat_indices: Tensor) -> Tensor | None:
    if not exists(tensor):
        return None
    flat_heads = rearrange(tensor, 'b h n d -> (b n) h d')
    return rearrange(flat_heads.index_select(0, flat_indices), 't h d -> 1 h t d')

def gather_scale_offset(pair, flat_indices: Tensor, batch: int, seq_len: int):
    if not exists(pair):
        return None
    scale, offset = pair
    return (
        gather_tokens(scale, flat_indices, batch, seq_len) if is_tensor(scale) else scale,
        gather_tokens(offset, flat_indices, batch, seq_len) if is_tensor(offset) else offset,
    )

def scatter_flat(buffer: Tensor | None, flat_indices: Tensor, values: Tensor, total_tokens: int, seq_dim: int = 1) -> Tensor:
    # values has batch = 1 at dim 0; move token dim to 0 so index_add scatters along flat tokens
    assert seq_dim in (1, 2)
    flat_values = rearrange(values, '1 h n ... -> n h ...') if seq_dim == 2 else rearrange(values, '1 n ... -> n ...')
    if not exists(buffer):
        buffer = flat_values.new_zeros((total_tokens, *flat_values.shape[1:]))
    return buffer.index_add(0, flat_indices, flat_values)

def normalize_tuple_mask(mask, span_lens: tuple[int, ...], batch: int, device: torch.device) -> Tensor | None:
    if not exists(mask) or not is_seq(mask):
        return mask
    assert len(mask) == len(span_lens), f'mask tuple length ({len(mask)}) != input tuple length ({len(span_lens)})'
    if all(not exists(span_mask) for span_mask in mask):
        return None
    filled_masks = [
        span_mask if exists(span_mask) else torch.ones((batch, span_len), dtype = torch.bool, device = device)
        for span_mask, span_len in zip(mask, span_lens)
    ]
    return cat(filled_masks, dim = -1)

def reassemble_token_spans(
    span_outs: list[Tensor | None],
    span_lens: tuple[int, ...],
    span_types: tuple[int, ...],
    total_len: int,
    seq_len: int,
    batch: int,
    x,
    is_tuple_x: bool,
    ref_out: Tensor | None,
    modules: ModuleList,
):
    if is_tuple_x:
        return tuple(
            span_out if exists(span_out) else orig.new_zeros((
                batch, span_len,
                getattr(modules[modality], 'dim_out', size(orig, '... [d]')) if modality >= 0 else size(orig, '... [d]')
            ))
            for span_len, modality, span_out, orig in zip(span_lens, span_types, span_outs, x)
        )

    active_dims = {size(span_out, '... [d]') for span_out in span_outs if exists(span_out)}
    assert len(active_dims) <= 1, f'all active modalities must share dim_out for single-tensor x, got {active_dims}'

    if not exists(ref_out):
        dim_out = next((getattr(mod, 'dim_out', None) for mod in modules if exists(getattr(mod, 'dim_out', None))), size(x, '... [d]'))
        return x.new_zeros((batch, seq_len, dim_out))

    dim_out = next(iter(active_dims))
    filled = [
        span_out if exists(span_out) else ref_out.new_zeros((batch, span_len, dim_out))
        for span_len, span_out in zip(span_lens, span_outs)
        if span_len > 0
    ]
    out = cat(filled, dim = -2)
    return pad_at_dim(out, (0, seq_len - total_len), dim = -2, value = 0.) if total_len < seq_len else out

def unravel_grid_coords(local_idx: Tensor, extents: Tensor, centered: bool) -> Tensor:
    num_axes = size(extents, 't [a]')
    remainder, coords = local_idx, []

    for axis in range(num_axes - 1, -1, -1):
        extent = extents[:, axis]
        coords.append(remainder % extent)
        remainder = remainder // extent

    grid_coords = torch.stack(coords[::-1], dim = -1).float()
    return grid_coords - (extents.float() - 1.0) * 0.5 if centered else grid_coords

# compatibility checks for JointAttention

def assert_compatible_attend(ref: Module, other: Module):
    assert type(ref) is type(other), f'all Attention modules must share attend class ({type(ref).__name__} vs {type(other).__name__})'

    ref_scale, other_scale = getattr(ref, 'scale', None), getattr(other, 'scale', None)
    if exists(ref_scale) and exists(other_scale):
        assert math.isclose(float(ref_scale), float(other_scale), rel_tol = 1e-6, abs_tol = 1e-8), (
            f'incompatible attention scales ({ref_scale} vs {other_scale})'
        )

    ref_attend, other_attend = getattr(ref, 'attend', ref), getattr(other, 'attend', other)
    for attr in (
        'flash', 'flash_pack_seq', 'l2_distance', 'l2_distance_antipodal', 'inverted_attention',
        'selective', 'cog_signed', 'add_zero_kv', 'head_learned_sink', 'softclamp_logits', 'logit_softclamp_value',
        'rel_pos_emb_max_past',
    ):
        assert getattr(ref_attend, attr, None) == getattr(other_attend, attr, None), f'incompatible attend `{attr}` across Attention modules'

    for attr in ('pre_softmax_talking_heads', 'post_softmax_talking_heads', 'pre_scale_post_talking_heads', 'cope'):
        assert exists(getattr(ref_attend, attr, None)) == exists(getattr(other_attend, attr, None)), f'incompatible attend `{attr}` across Attention modules'

# Joint Attention & Joint FeedForward for multimodal transformers
#
# MMDiT (Stable Diffusion 3):
#   Esser, Kulal, Blattmann, Entezari, Müller, Saini, Levi, Lorenz, Sauer, Boesel,
#   Podell, Dockhorn, English, Lacey, Goodwin, Marek, Rombach (2024)
#   "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"
#   https://arxiv.org/abs/2403.03206
#
# Mixture-of-Transformers (MoT):
#   Liang, Yu, Luo, Iyer, Dong, Zhou, Ghosh, Lewis, Yih, Zettlemoyer, Lin (2024)
#   "Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models"
#   https://arxiv.org/abs/2411.04996

# JointAttention

class JointAttention(Module):
    def __init__(
        self,
        *attns: Attention,
        attend: Module | None = None,
        modality_pos_dims: Sequence[int] | None = None,
        pos_emb_type: Literal['rotary', 'polar'] | None = None,
        inter_pos_mode: Literal['collapsed', 'span', 'token'] = 'collapsed',
        rotary_emb_dim: int | None = None,
        rotary_base: float = 10000.,
        rotary_interleaved: bool = True,
        intra_rotary_centered: bool = False,
        intra_rotary_embs: Sequence[RotaryEmbedding | None] | None = None,
        inter_rotary_emb: RotaryEmbedding | None = None,
        polar_base: float = 10000.,
        polar_interleaved: bool = True,
        polar_bias_uniform_init: bool = False,
        intra_polar_embs: Sequence[PolarEmbedding | None] | None = None,
        inter_polar_emb: PolarEmbedding | None = None,
    ):
        super().__init__()
        assert len(attns) >= 1 and all(isinstance(attn, Attention) for attn in attns), 'JointAttention requires one or more Attention instances'
        assert inter_pos_mode in ('collapsed', 'span', 'token'), f'invalid inter_pos_mode {inter_pos_mode!r}'

        first = attns[0]
        heads, dim_head, value_dim_head, rotate_num_heads = first.heads, first.dim_head, first.value_dim_head, first.rotate_num_heads

        for idx, attn in enumerate(attns[1:], start = 1):
            for attr in ('heads', 'dim_head', 'value_dim_head', 'rotate_num_heads', 'laser', 'qkvo_rope', 'is_lucid', 'use_learned_distance', 'max_attend_past', 'rel_pos_emb_max_past'):
                assert getattr(attn, attr) == getattr(first, attr), f'attns[{idx}].{attr} must match attns[0].{attr}'
            if first.laser:
                assert attn.laser_softclamp_value == first.laser_softclamp_value
            for attr in ('to_lucid_beta', 'to_sink', 'rel_proj_pos_bias'):
                assert exists(getattr(attn, attr)) == exists(getattr(first, attr)), f'all Attention modules must agree on `{attr}`'
            assert type(attn.data_dependent_alibi) is type(first.data_dependent_alibi), 'all Attention modules must agree on `data_dependent_alibi`'
            if isinstance(first.data_dependent_alibi, DataDependentAlibi):
                assert attn.data_dependent_alibi.causal == first.data_dependent_alibi.causal
            if exists(first.rel_proj_pos_bias):
                assert attn.rel_proj_pos_bias.max_dist == first.rel_proj_pos_bias.max_dist
            if not exists(attend):
                assert_compatible_attend(first.attend, attn.attend)

        self.attns = ModuleList(attns)
        self.num_modalities = len(attns)

        # share one attend module so learnable attend params are deduplicated cleanly

        shared_attend = default(attend, first.attend)
        self.attend = shared_attend
        for attn in self.attns:
            attn.attend = shared_attend

        self.heads = heads
        self.dim_head = dim_head
        self.value_dim_head = value_dim_head
        self.kv_heads = math.lcm(*(attn.kv_heads for attn in attns))
        self.rotate_num_heads = rotate_num_heads
        self.dim = first.dim if len({attn.dim for attn in attns}) == 1 else None
        self.dim_out = first.dim_out if len({attn.dim_out for attn in attns}) == 1 else None
        self.res_heads = first.res_heads if len({attn.res_heads for attn in attns}) == 1 else None

        self.modality_causal = tuple(attn.causal for attn in attns)
        self.all_causal = all(self.modality_causal)
        self.any_causal = any(self.modality_causal)
        self.mixed_causal = self.any_causal and not self.all_causal
        self.causal = self.any_causal

        first_param = next(first.parameters(), None)
        init_device = first_param.device if exists(first_param) else None
        self.register_buffer('_modality_causal_mask', torch.tensor(self.modality_causal, dtype = torch.bool, device = init_device), persistent = False)

        self.is_lucid = first.is_lucid
        self.has_lucid_beta = exists(first.to_lucid_beta)
        self.has_input_sink = exists(first.to_sink)
        self.has_dda = exists(first.data_dependent_alibi)
        self.is_per_row_dda = isinstance(first.data_dependent_alibi, PerRowDataDependentAlibi)
        self.has_rel_proj = exists(first.rel_proj_pos_bias)
        self.rel_pos_emb_max_past = first.rel_pos_emb_max_past
        assert not (exists(self.rel_pos_emb_max_past) and self.has_rel_proj), (
            'JointAttention with rel_pos_emb_max_past does not support unfused multi-modality rel_proj_pos_bias'
        )
        self.num_mem_kv = sum(attn.num_mem_kv for attn in attns)
        self.can_cache_kv = all(attn.can_cache_kv for attn in attns)

        sink_gains = tuple(attn.sink_gain for attn in attns)
        self._hetero_sink_gain = len(set(sink_gains)) > 1
        self._uniform_sink_gain = None if self._hetero_sink_gain else sink_gains[0]

        # two-lane intra/inter fused relative positional embeddings (RoPE or PoPE)

        self.inter_pos_mode = inter_pos_mode
        self.intra_rotary_centered = intra_rotary_centered

        has_rot_args = exists(intra_rotary_embs) or exists(inter_rotary_emb)
        has_pol_args = exists(intra_polar_embs) or exists(inter_polar_emb)
        assert not (has_rot_args and has_pol_args), 'cannot mix rotary and polar embedding modules in JointAttention'

        if exists(pos_emb_type):
            assert pos_emb_type in ('rotary', 'polar'), f'invalid pos_emb_type {pos_emb_type!r}'
            assert not (pos_emb_type == 'rotary' and has_pol_args), 'pos_emb_type="rotary" conflicts with polar embedding args'
            assert not (pos_emb_type == 'polar' and has_rot_args), 'pos_emb_type="polar" conflicts with rotary embedding args'
            resolved_type = pos_emb_type
        elif has_pol_args:
            resolved_type = 'polar'
        else:
            resolved_type = 'rotary'

        self.has_dual_pos = exists(modality_pos_dims) or has_rot_args or has_pol_args or exists(pos_emb_type)
        self.pos_emb_type = resolved_type if self.has_dual_pos else None
        self.has_dual_rotary = self.has_dual_pos and resolved_type == 'rotary'
        self.has_dual_polar = self.has_dual_pos and resolved_type == 'polar'

        if self.has_dual_pos:
            self._init_dual_pos(
                shared_attend, first, init_device, resolved_type,
                modality_pos_dims,
                rotary_emb_dim, rotary_base, rotary_interleaved, intra_rotary_embs, inter_rotary_emb,
                polar_base, polar_interleaved, polar_bias_uniform_init, intra_polar_embs, inter_polar_emb,
            )
        else:
            self.modality_pos_dims = self.intra_rotary_embs = self.inter_rotary_emb = self.rotary_emb_dim = None
            self.intra_polar_embs = self.inter_polar_emb = self.pos_emb_dim = None
            self._num_intra_polar_biases = 0
            self.register_buffer('_modality_pos_dims_t', None, persistent = False)
            self.register_buffer('_modality_bias_slot', None, persistent = False)

    @property
    def _intra_pos_embs(self):
        return self.intra_rotary_embs if self.has_dual_rotary else self.intra_polar_embs

    @property
    def _inter_pos_emb(self):
        return self.inter_rotary_emb if self.has_dual_rotary else self.inter_polar_emb

    def _init_dual_pos(
        self,
        shared_attend, first, init_device, pos_emb_type: str,
        modality_pos_dims,
        rotary_emb_dim, rotary_base, rotary_interleaved, intra_rotary_embs, inter_rotary_emb,
        polar_base, polar_interleaved, polar_bias_uniform_init, intra_polar_embs, inter_polar_emb,
    ):
        inner_attend = getattr(shared_attend, 'attend', shared_attend)
        assert getattr(inner_attend, 'flash', False), 'two-lane intra/inter modality relative positions require flash = True on the Attention modules'
        assert not getattr(inner_attend, 'has_talking_heads', False), 'two-lane intra/inter modality relative positions are not supported with talking heads'
        assert not (self.is_lucid or first.qkvo_rope or self.rotate_num_heads != self.heads or first.use_learned_distance), (
            'two-lane intra/inter modality relative positions are not supported with lucid, qkvo_rope, partial_rotate_heads, or learned_distance'
        )

        is_rotary = pos_emb_type == 'rotary'
        custom_intra = intra_rotary_embs if is_rotary else intra_polar_embs
        custom_inter = inter_rotary_emb if is_rotary else inter_polar_emb

        if not is_rotary:
            assert not getattr(inner_attend, 'add_zero_kv', False), 'add_zero_kv is not compatible with fused dual polar positional embeddings'

        def validate_pos_emb(emb, label: str):
            if is_rotary:
                assert isinstance(emb, RotaryEmbedding) and emb.rot_dim <= self.dim_head and divisible_by(emb.rot_dim, 2), f'invalid {label}'
            else:
                assert isinstance(emb, PolarEmbedding) and emb.dim == self.dim_head and emb.heads == self.heads, (
                    f'invalid {label} (expected dim={self.dim_head}, heads={self.heads})'
                )

        if exists(custom_intra):
            assert len(custom_intra) == self.num_modalities
            for idx, emb in enumerate(custom_intra):
                if exists(emb):
                    validate_pos_emb(emb, f'intra_{pos_emb_type}_embs[{idx}]')
            inferred_dims = tuple(emb.num_axes if exists(emb) else 0 for emb in custom_intra)
            pos_dims = tuple(int(dim) for dim in modality_pos_dims) if exists(modality_pos_dims) else inferred_dims
            assert pos_dims == inferred_dims, f'modality_pos_dims {pos_dims} != intra_{pos_emb_type}_embs axes {inferred_dims}'
            intra_list = ModuleList(list(custom_intra))
        else:
            pos_dims = tuple(int(dim) for dim in modality_pos_dims) if exists(modality_pos_dims) else (1,) * self.num_modalities
            assert len(pos_dims) == self.num_modalities and all(dim >= 0 for dim in pos_dims)
            if is_rotary:
                rot_dim = default(rotary_emb_dim, self.dim_head)
                assert 0 < rot_dim <= self.dim_head and divisible_by(rot_dim, 2)
                intra_list = ModuleList([
                    RotaryEmbedding(rot_dim, num_axes = num_axes, base = rotary_base, interleaved = rotary_interleaved).to(init_device) if num_axes > 0 else None
                    for num_axes in pos_dims
                ])
            else:
                intra_list = ModuleList([
                    PolarEmbedding(self.dim_head, self.heads, bias_uniform_init = polar_bias_uniform_init, base = polar_base, num_axes = num_axes, interleaved = polar_interleaved).to(init_device) if num_axes > 0 else None
                    for num_axes in pos_dims
                ])

        if exists(custom_inter):
            validate_pos_emb(custom_inter, f'inter_{pos_emb_type}_emb')
            assert custom_inter.num_axes == 1
            inter_emb = custom_inter
        elif is_rotary:
            inter_dim = default(rotary_emb_dim, max((emb.rot_dim for emb in intra_list if exists(emb)), default = self.dim_head))
            assert 0 < inter_dim <= self.dim_head and divisible_by(inter_dim, 2)
            inter_emb = RotaryEmbedding(inter_dim, num_axes = 1, base = rotary_base).to(init_device)
        else:
            inter_emb = PolarEmbedding(self.dim_head, self.heads, bias_uniform_init = polar_bias_uniform_init, base = polar_base, num_axes = 1).to(init_device)

        if is_rotary:
            self.intra_rotary_embs, self.inter_rotary_emb = intra_list, inter_emb
            self.intra_polar_embs = self.inter_polar_emb = None
            self.rotary_emb_dim = self.pos_emb_dim = max([inter_emb.rot_dim] + [emb.rot_dim for emb in intra_list if exists(emb)])
            self._num_intra_polar_biases, bias_slots = 0, None
        else:
            self.intra_polar_embs, self.inter_polar_emb = intra_list, inter_emb
            self.intra_rotary_embs = self.inter_rotary_emb = self.rotary_emb_dim = None
            self.pos_emb_dim = self.dim_head
            slots, next_slot = [], 0
            for emb in intra_list:
                slots.append(next_slot if exists(emb) else -1)
                next_slot += int(exists(emb))
            self._num_intra_polar_biases = next_slot
            bias_slots = torch.tensor(slots, dtype = torch.int32, device = init_device)

        self.modality_pos_dims = pos_dims
        self.register_buffer('_modality_pos_dims_t', torch.tensor(pos_dims, dtype = torch.long, device = init_device), persistent = False)
        self.register_buffer('_modality_bias_slot', bias_slots, persistent = False)

    @torch.no_grad()
    def qk_clip_(self, pre_softmax_attn: Tensor | Intermediates, tau = 100):
        for attn in self.attns:
            attn.qk_clip_(pre_softmax_attn, tau = tau)

    def muon_parameters(self):
        return chain(*(attn.muon_parameters() for attn in self.attns))

    def _collect_mem_kv(self, batch: int) -> tuple[Tensor, Tensor] | None:
        if self.num_mem_kv == 0:
            return None
        mem_pairs = [pair for attn in self.attns if exists(pair := attn.get_mem_kv(batch, applied_polar = False))]
        mem_ks = [expand_kv_heads(mem_k, self.kv_heads) for mem_k, _ in mem_pairs]
        mem_vs = [expand_kv_heads(mem_v, self.kv_heads) for _, mem_v in mem_pairs]
        return cat(mem_ks, dim = -2), cat(mem_vs, dim = -2)

    def _build_hybrid_causal_mask(self, routing: ModalityRouting, device: torch.device) -> tuple[bool, Tensor | None]:
        seq_len = routing.seq_len
        if routing.mode == 'single':
            return self.modality_causal[routing.single_modality], None

        if routing.mode == 'spans':
            active = [(span_len, modality) for span_len, modality in zip(routing.span_lens, routing.span_types) if span_len > 0 and modality >= 0]
            if not active:
                return False, None
            if all(self.modality_causal[modality] for _, modality in active):
                return True, None
            if len(active) == 1 and not self.modality_causal[active[0][1]] and routing.total_len == seq_len:
                return False, None

            span_ids = torch.full((1, seq_len), -1, dtype = torch.long, device = device)
            is_causal = torch.ones((1, seq_len), dtype = torch.bool, device = device)
            offset = 0
            for span_id, (span_len, modality) in enumerate(zip(routing.span_lens, routing.span_types)):
                if span_len > 0 and modality >= 0:
                    span_ids[0, offset:offset + span_len] = span_id
                    is_causal[0, offset:offset + span_len] = self.modality_causal[modality]
                offset += span_len
        else:
            span_ids, token_types = routing.span_ids, routing.token_types
            is_causal = self._modality_causal_mask.to(device)[token_types.clamp(min = 0)] | (token_types < 0)

        causal_allow = torch.ones((seq_len, seq_len), device = device, dtype = torch.bool).tril()
        same_span = einx.equal('b i, b j -> b i j', span_ids, span_ids) & rearrange(span_ids >= 0, 'b i -> b i 1')
        allow = einx.logical_or('i j, b i j -> b i j', causal_allow, same_span & rearrange(~is_causal, 'b i -> b i 1'))
        return False, rearrange(~allow, 'b i j -> b 1 i j')

    def _compute_dda_pos_bias(self, dda_gates):
        if not exists(dda_gates):
            return None
        dda = self.attns[0].data_dependent_alibi
        return dda.gates_to_bias(*dda_gates) if self.is_per_row_dda else dda.gates_to_bias(dda_gates)

    def _extract_aux(self, attn: Attention, state: AttentionProjectionState, project_q: bool, project_kv: bool) -> dict:
        aux = {}
        if project_q and self.has_input_sink:
            aux['sink'] = rearrange(attn.to_sink(state.x), 'b n h -> b h n')
        if project_kv and self.has_lucid_beta:
            beta_in = state.k_input[0] if is_shape(state.k_input, 'g b n d') else state.k_input
            aux['beta'] = expand_kv_heads(rearrange(2. * attn.to_lucid_beta(beta_in).sigmoid(), 'b n h -> b h n'), self.kv_heads)
        if project_q and self.has_dda:
            gates = attn.data_dependent_alibi.project_gates(state.x)
            if self.is_per_row_dda:
                aux['dda_a'], aux['dda_b'] = gates
            else:
                aux['dda_a'] = gates
        if project_q and self.has_rel_proj:
            rel_proj_weights = attn.rel_proj_pos_bias.to_distance_weights(attn.reduce_q_res_heads(state.q_input))
            aux['rel_proj'] = einsum('b h n d, d r -> b h n r', rel_proj_weights, attn.rel_proj_pos_bias.distance_bank)
        return aux

    # two-lane intra/inter positional builders (shared across RoPE & PoPE)

    def _pad_pos_dim(self, freqs: Tensor) -> Tensor:
        if is_shape(freqs, 'b 1 n d'):
            freqs = rearrange(freqs, 'b 1 n d -> b n d')
        cur_dim = size(freqs, '... [d]')
        return freqs if cur_dim == self.pos_emb_dim else pad_at_dim(freqs, (0, self.pos_emb_dim - cur_dim), dim = -1, value = 0.)

    def _eval_pos_emb(self, emb: RotaryEmbedding | PolarEmbedding, coords: Tensor, device: torch.device) -> Tensor:
        freqs, _ = emb(coords.to(emb.inv_freq.device))
        return self._pad_pos_dim(freqs.to(device = device, dtype = torch.float32))

    def _eval_intra_grid(self, modality: int, grid_shape: tuple[int, ...], device: torch.device, local_offset: int = 0) -> Tensor:
        pos_dim = self.modality_pos_dims[modality]
        if pos_dim == 0:
            return torch.zeros((1, math.prod(grid_shape), self.pos_emb_dim), dtype = torch.float32, device = device)

        emb = self._intra_pos_embs[modality]
        if pos_dim == 1:
            assert len(grid_shape) == 1, f'modality {modality} has modality_pos_dims=1, got grid shape {grid_shape}'
            coords = torch.arange(grid_shape[0], device = emb.inv_freq.device, dtype = torch.float32) + float(local_offset)
            if self.intra_rotary_centered and local_offset == 0 and not self.modality_causal[modality] and grid_shape[0] > 0:
                coords = coords - (grid_shape[0] - 1) * 0.5
            return self._eval_pos_emb(emb, coords, device)

        assert len(grid_shape) == pos_dim, (
            f'modality {modality} has modality_pos_dims={pos_dim}, got grid shape {grid_shape}; pass N-D tuple in modality_lens or modality_shapes'
        )
        assert local_offset == 0, 'cannot incrementally continue a multi-axis span'
        freqs, _ = emb.forward_from_grid_shape(grid_shape, centered = self.intra_rotary_centered)
        return self._pad_pos_dim(freqs.to(device = device, dtype = torch.float32))

    def _routing_to_span_ids(self, routing: ModalityRouting, device: torch.device, offset_id: int = 0) -> Tensor:
        seq_len = routing.seq_len
        if routing.mode == 'single':
            return torch.full((1, seq_len), offset_id, dtype = torch.int32, device = device)

        if routing.mode == 'spans':
            span_ids = torch.full((1, seq_len), -1, dtype = torch.int32, device = device)
            offset, next_id = 0, offset_id
            for span_len, modality in zip(routing.span_lens, routing.span_types):
                if span_len > 0 and modality >= 0:
                    span_ids[0, offset:offset + span_len] = next_id
                    next_id += 1
                offset += span_len
            return span_ids

        raw_span_ids = routing.span_ids
        return torch.where(raw_span_ids >= 0, raw_span_ids + offset_id, -1).to(torch.int32)

    def _intra_polar_bias_and_ids(self, routing: ModalityRouting, device: torch.device) -> tuple[Tensor | None, Tensor | None]:
        if self._num_intra_polar_biases == 0:
            return None, None
        active_biases = [emb.clamped_bias.to(device) for emb in self.intra_polar_embs if exists(emb)]
        if self.num_modalities == 1:
            return active_biases[0], None

        stacked_biases = torch.stack(active_biases, dim = 0)
        bias_slots = self._modality_bias_slot.to(device)
        seq_len = routing.seq_len

        if routing.mode == 'single':
            return stacked_biases, torch.full((1, seq_len), int(bias_slots[routing.single_modality].item()), dtype = torch.int32, device = device)

        if routing.mode == 'spans':
            bias_ids = torch.full((1, seq_len), -1, dtype = torch.int32, device = device)
            offset = 0
            for span_len, modality in zip(routing.span_lens, routing.span_types):
                if span_len > 0 and modality >= 0:
                    bias_ids[0, offset:offset + span_len] = bias_slots[modality]
                offset += span_len
            return stacked_biases, bias_ids

        token_types = routing.token_types
        return stacked_biases, bias_slots[token_types.clamp(min = 0)].masked_fill(token_types < 0, -1)

    @torch.no_grad()
    def _compute_dual_pos(
        self,
        routing: ModalityRouting,
        device: torch.device,
        *,
        cache_state: DualPosCache | None = None,
        span_id_offset: int = 0,
        inter_pos_offset: int = 0,
        compute_intra: bool = True,
        compute_inter: bool = True,
    ) -> tuple[Tensor | None, Tensor | None, Tensor, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        batch, seq_len = routing.batch, routing.seq_len

        if seq_len == 0:
            empty_freqs = torch.zeros((1, 0, self.pos_emb_dim), dtype = torch.float32, device = device)
            empty_spans = torch.zeros((1, 0), dtype = torch.int32, device = device)
            meta = (
                cache_state.next_span_id, cache_state.next_inter_pos,
                cache_state.last_span_id, cache_state.last_span_modality, cache_state.last_span_len,
            ) if exists(cache_state) else tuple(
                torch.tensor([val], dtype = torch.long, device = device) for val in (span_id_offset, inter_pos_offset, -1, -1, 0)
            )
            return (empty_freqs if compute_intra else None), (empty_freqs if compute_inter else None), empty_spans, meta

        # uniform fast path: batch dim = 1

        is_batched_cache = exists(cache_state) and size(cache_state.next_span_id, '[b]') > 1
        if routing.mode in ('single', 'spans') and not exists(routing.shapes_3d) and not is_batched_cache:
            span_lens = (seq_len,) if routing.mode == 'single' else routing.span_lens
            span_types = (routing.single_modality,) if routing.mode == 'single' else routing.span_types
            span_shapes = (default(routing.single_shape, (seq_len,)),) if routing.mode == 'single' else routing.span_shapes

            next_span_id = int(cache_state.next_span_id.item()) if exists(cache_state) else span_id_offset
            next_inter_pos = int(cache_state.next_inter_pos.item()) if exists(cache_state) else inter_pos_offset
            last_span_id = int(cache_state.last_span_id.item()) if exists(cache_state) else -1
            last_modality = int(cache_state.last_span_modality.item()) if exists(cache_state) else -1
            last_span_len = int(cache_state.last_span_len.item()) if exists(cache_state) else 0

            span_ids = torch.full((1, seq_len), -1, dtype = torch.int32, device = device)
            intra_freqs = torch.zeros((1, seq_len, self.pos_emb_dim), dtype = torch.float32, device = device) if compute_intra else None
            inter_pos = torch.zeros((1, seq_len), dtype = torch.float32, device = device) if compute_inter else None

            offset, is_first_active = 0, True
            for span_len, modality, grid_shape in zip(span_lens, span_types, span_shapes):
                if span_len == 0:
                    continue
                if modality < 0:
                    offset += span_len
                    continue

                continues_prev = (
                    is_first_active and exists(cache_state) and last_span_id >= 0
                    and last_modality == modality and self.modality_causal[modality] and self.modality_pos_dims[modality] <= 1
                )
                if continues_prev:
                    span_id, local_offset, last_span_len = last_span_id, last_span_len, last_span_len + span_len
                else:
                    span_id, local_offset = next_span_id, 0
                    next_span_id += 1
                    last_span_id, last_modality, last_span_len = span_id, modality, span_len

                is_first_active = False
                span_ids[0, offset:offset + span_len] = span_id

                if compute_intra:
                    intra_freqs[:, offset:offset + span_len] = self._eval_intra_grid(modality, grid_shape, device, local_offset)

                if compute_inter:
                    advances_per_token = self.modality_causal[modality] if self.inter_pos_mode == 'collapsed' else (self.inter_pos_mode == 'token')
                    if advances_per_token:
                        inter_pos[0, offset:offset + span_len] = torch.arange(span_len, device = device, dtype = torch.float32) + float(next_inter_pos)
                        next_inter_pos += span_len
                    elif continues_prev:
                        inter_pos[0, offset:offset + span_len] = float(next_inter_pos - 1)
                    else:
                        inter_pos[0, offset:offset + span_len] = float(next_inter_pos)
                        next_inter_pos += 1

                offset += span_len

            inter_freqs = self._eval_pos_emb(self._inter_pos_emb, inter_pos, device) if compute_inter else None
            meta = tuple(torch.tensor([val], dtype = torch.long, device = device) for val in (next_span_id, next_inter_pos, last_span_id, last_modality, last_span_len))
            return intra_freqs, inter_freqs, span_ids, meta

        # vectorized per-batch ragged path

        if routing.mode == 'single':
            token_types = torch.full((batch, seq_len), routing.single_modality, dtype = torch.long, device = device)
            raw_span_ids = torch.zeros((batch, seq_len), dtype = torch.long, device = device)
            lens_2d = torch.full((batch, 1), seq_len, dtype = torch.long, device = device)
            shapes_3d = repeat(torch.tensor(default(routing.single_shape, (seq_len,)), dtype = torch.long, device = device), 'd -> b 1 d', b = batch)
        elif routing.mode == 'spans':
            lens_2d = repeat(torch.tensor(routing.span_lens, dtype = torch.long, device = device), 's -> b s', b = batch)
            types_2d = repeat(torch.tensor(routing.span_types, dtype = torch.long, device = device), 's -> b s', b = batch)
            token_types, raw_span_ids = lens_types_to_token_map(lens_2d, types_2d, seq_len, self.num_modalities)
            if exists(routing.shapes_3d):
                shapes_3d = routing.shapes_3d
            else:
                max_axes = max((len(grid_shape) for grid_shape in routing.span_shapes), default = 1)
                padded_rows = [list(grid_shape) + [1] * (max_axes - len(grid_shape)) for grid_shape in routing.span_shapes]
                shapes_3d = repeat(torch.tensor(padded_rows, dtype = torch.long, device = device), 's d -> b s d', b = batch)
        else:
            token_types, raw_span_ids, lens_2d, shapes_3d = routing.token_types, routing.span_ids, routing.lens_2d, routing.shapes_3d

        valid = token_types >= 0
        positions = repeat(torch.arange(seq_len, device = device, dtype = torch.long), 'n -> b n', b = batch)
        is_new_span = valid.clone()
        if seq_len > 1:
            is_new_span[:, 1:] = valid[:, 1:] & (raw_span_ids[:, 1:] != raw_span_ids[:, :-1])

        local_span_num = is_new_span.long().cumsum(dim = -1) - 1
        num_active_spans = is_new_span.long().sum(dim = -1)
        local_idx = (positions - torch.where(is_new_span, positions, -1).cummax(dim = -1).values).clamp(min = 0)

        if exists(cache_state):
            def match_batch_1d(tensor: Tensor) -> Tensor:
                tensor = tensor.to(device)
                return repeat(tensor, '1 -> b', b = batch) if size(tensor, '[b]') == 1 else tensor

            base_span_id = match_batch_1d(cache_state.next_span_id)
            base_inter_pos = match_batch_1d(cache_state.next_inter_pos)
            prev_span_id = match_batch_1d(cache_state.last_span_id)
            prev_modality = match_batch_1d(cache_state.last_span_modality)
            prev_span_len = match_batch_1d(cache_state.last_span_len)
        else:
            base_span_id = torch.full((batch,), span_id_offset, dtype = torch.long, device = device)
            base_inter_pos = torch.full((batch,), inter_pos_offset, dtype = torch.long, device = device)
            prev_span_id = torch.full((batch,), -1, dtype = torch.long, device = device)
            prev_modality = torch.full((batch,), -1, dtype = torch.long, device = device)
            prev_span_len = torch.zeros((batch,), dtype = torch.long, device = device)

        has_valid = valid.any(dim = -1)
        if exists(cache_state):
            first_idx = torch.where(valid, positions, seq_len).amin(dim = -1).clamp(max = seq_len - 1)
            first_modality = torch.where(has_valid, einx.get_at('b [n], b -> b', token_types, first_idx), -1)
            safe_first_modality = first_modality.clamp(min = 0)
            continues_prev = (
                (prev_span_id >= 0)
                & (first_modality >= 0)
                & (first_modality == prev_modality)
                & self._modality_causal_mask.to(device)[safe_first_modality]
                & (self._modality_pos_dims_t.to(device)[safe_first_modality] <= 1)
            )
            in_first_span = valid & (local_span_num == 0) & rearrange(continues_prev, 'b -> b 1')
            span_ids_long = torch.where(in_first_span, rearrange(prev_span_id, 'b -> b 1'), einx.add('b, b n -> b n', base_span_id - continues_prev.long(), local_span_num))
            local_idx = torch.where(in_first_span, einx.add('b n, b -> b n', local_idx, prev_span_len), local_idx)
            next_span_id = base_span_id + (num_active_spans - continues_prev.long()).clamp(min = 0)
        else:
            in_first_span = torch.zeros_like(valid)
            span_ids_long = einx.add('b, b n -> b n', base_span_id, local_span_num)
            next_span_id = base_span_id + num_active_spans

        span_ids = span_ids_long.masked_fill(~valid, -1).to(torch.int32)

        if self.inter_pos_mode == 'collapsed':
            token_advances = self._modality_causal_mask.to(device)[token_types.clamp(min = 0)]
        else:
            token_advances = torch.full((batch, seq_len), self.inter_pos_mode == 'token', dtype = torch.bool, device = device)

        step = valid & ((is_new_span & ~in_first_span) | token_advances)
        inter_pos = einx.add('b n, b -> b n', step.long().cumsum(dim = -1) - 1, base_inter_pos).masked_fill(~valid, 0)
        next_inter_pos = base_inter_pos + step.long().sum(dim = -1)
        inter_freqs = self._eval_pos_emb(self._inter_pos_emb, inter_pos.float(), device) if compute_inter else None

        intra_freqs = None
        if compute_intra:
            intra_flat = torch.zeros((batch * seq_len, self.pos_emb_dim), dtype = torch.float32, device = device)
            flat_types, flat_local, flat_raw_spans = (rearrange(tensor, 'b n -> (b n)') for tensor in (token_types, local_idx, raw_span_ids))

            for modality, num_axes in enumerate(self.modality_pos_dims):
                if num_axes == 0:
                    continue
                flat_indices = (flat_types == modality).nonzero(as_tuple = True)[0]
                if flat_indices.numel() == 0:
                    continue
                emb = self._intra_pos_embs[modality]
                if num_axes == 1:
                    coords = flat_local.index_select(0, flat_indices).float()
                    if self.intra_rotary_centered and not self.modality_causal[modality] and exists(lens_2d):
                        coords = coords - (lens_2d[flat_indices // seq_len, flat_raw_spans.index_select(0, flat_indices)].float() - 1.0) * 0.5
                else:
                    assert exists(shapes_3d) and size(shapes_3d, 'b s [d]') >= num_axes, f'modality {modality} needs modality_shapes with >= {num_axes} axes'
                    extents = shapes_3d[flat_indices // seq_len, flat_raw_spans.index_select(0, flat_indices), :num_axes]
                    coords = unravel_grid_coords(flat_local.index_select(0, flat_indices), extents, self.intra_rotary_centered)
                intra_flat.index_copy_(0, flat_indices, self._eval_pos_emb(emb, coords, device)[0])

            intra_freqs = rearrange(intra_flat, '(b n) d -> b n d', b = batch)

        last_idx = torch.where(valid, positions, -1).amax(dim = -1).clamp(min = 0)
        last_span_id = torch.where(has_valid, einx.get_at('b [n], b -> b', span_ids_long, last_idx), prev_span_id)
        last_modality = torch.where(has_valid, einx.get_at('b [n], b -> b', token_types, last_idx), prev_modality)
        last_span_len = torch.where(has_valid, einx.get_at('b [n], b -> b', local_idx, last_idx) + 1, prev_span_len)
        return intra_freqs, inter_freqs, span_ids, (next_span_id, next_inter_pos, last_span_id, last_modality, last_span_len)

    def _resolve_dual_pos(
        self,
        routing: ModalityRouting,
        device: torch.device,
        *,
        ctx_routing: ModalityRouting | None = None,
        cache: Intermediates | None = None,
        mem_len: int = 0,
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        intra_rotary_pos_emb = None,
        inter_rotary_pos_emb = None,
        context_intra_rotary_pos_emb = None,
        context_inter_rotary_pos_emb = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        intra_polar_pos_emb = None,
        inter_polar_pos_emb = None,
        context_intra_polar_pos_emb = None,
        context_inter_polar_pos_emb = None,
        intra_bias_ids: Tensor | None = None,
        span_ids: Tensor | None = None,
        context_span_ids: Tensor | None = None,
        rotary_pos_emb = None,
        context_rotary_pos_emb = None,
        polar_pos_emb = None,
    ) -> tuple[DualRotaryPosEmb | None, DualPolarPosEmb | None, DualPosCache | None]:
        has_rot_lanes = any(map(exists, (intra_rotary_pos_emb, inter_rotary_pos_emb, context_intra_rotary_pos_emb, context_inter_rotary_pos_emb)))
        has_pol_lanes = any(map(exists, (intra_polar_pos_emb, inter_polar_pos_emb, context_intra_polar_pos_emb, context_inter_polar_pos_emb)))
        has_rot = exists(dual_rotary_pos_emb) or has_rot_lanes
        has_pol = exists(dual_polar_pos_emb) or has_pol_lanes

        assert not (has_rot and has_pol), 'cannot pass both dual rotary and dual polar positional embeddings'
        if not (self.has_dual_pos or has_rot or has_pol):
            return None, None, None

        assert not any(map(exists, (rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb))), (
            'cannot combine two-lane relative positions with rotary_pos_emb, context_rotary_pos_emb, or polar_pos_emb'
        )

        if exists(dual_rotary_pos_emb):
            assert not has_rot_lanes, 'pass either dual_rotary_pos_emb or intra/inter_rotary_pos_emb, not both'
            return dual_rotary_pos_emb, None, None
        if exists(dual_polar_pos_emb):
            assert not has_pol_lanes, 'pass either dual_polar_pos_emb or intra/inter_polar_pos_emb, not both'
            return None, dual_polar_pos_emb, None

        use_polar = has_pol or (self.has_dual_polar and not has_rot)
        assert not (use_polar and self.has_dual_rotary), 'JointAttention was initialized for rotary, not polar'
        assert not ((not use_polar) and self.has_dual_polar), 'JointAttention was initialized for polar, not rotary'

        q_intra_override = intra_polar_pos_emb if use_polar else intra_rotary_pos_emb
        q_inter_override = inter_polar_pos_emb if use_polar else inter_rotary_pos_emb
        k_intra_override = context_intra_polar_pos_emb if use_polar else context_intra_rotary_pos_emb
        k_inter_override = context_inter_polar_pos_emb if use_polar else context_inter_rotary_pos_emb
        has_context = exists(ctx_routing)

        if not self.has_dual_pos:
            kind = 'polar' if use_polar else 'rotary'
            assert exists(q_intra_override) and exists(q_inter_override), (
                f'when modality_pos_dims is not set, pass both intra_{kind}_pos_emb and inter_{kind}_pos_emb'
            )
            q_intra, q_inter = q_intra_override, q_inter_override
            q_span = span_ids.to(device = device, dtype = torch.int32) if exists(span_ids) else self._routing_to_span_ids(routing, device)

            if has_context:
                k_intra = default(k_intra_override, q_intra)
                k_inter = default(k_inter_override, q_inter)
                max_q_span = int(q_span.max().item()) if q_span.numel() > 0 else -1
                k_span = context_span_ids.to(device = device, dtype = torch.int32) if exists(context_span_ids) else self._routing_to_span_ids(ctx_routing, device, max(0, max_q_span + 1))
            else:
                k_intra, k_inter, k_span = q_intra, q_inter, q_span

            q_bias_ids = intra_bias_ids.to(device = device, dtype = torch.int32) if exists(intra_bias_ids) else None
            next_cache = None
        else:
            cache_state: DualPosCache | None = None
            if not has_context and exists(cache):
                cache_state = cache.dual_pos_cache
                assert exists(cache_state), 'cache passed to JointAttention with modality_pos_dims is missing dual_pos_cache'

            auto_q_intra, auto_q_inter, auto_q_span, q_meta = self._compute_dual_pos(
                routing, device, cache_state = cache_state,
                compute_intra = not exists(q_intra_override),
                compute_inter = not exists(q_inter_override),
            )
            if use_polar:
                auto_intra_bias, auto_bias_ids = self._intra_polar_bias_and_ids(routing, device) if not exists(q_intra_override) else (None, None)
                auto_inter_bias = self.inter_polar_emb.clamped_bias.to(device) if not exists(q_inter_override) else None
                q_intra = default(q_intra_override, (auto_q_intra, auto_intra_bias))
                q_inter = default(q_inter_override, (auto_q_inter, auto_inter_bias))
                q_bias_ids = intra_bias_ids.to(device = device, dtype = torch.int32) if exists(intra_bias_ids) else auto_bias_ids
            else:
                q_intra = default(q_intra_override, (auto_q_intra, 1.))
                q_inter = default(q_inter_override, (auto_q_inter, 1.))
                q_bias_ids = None

            q_span = span_ids.to(device = device, dtype = torch.int32) if exists(span_ids) else auto_q_span
            next_cache = None

            if has_context:
                next_span_offset = int(q_meta[0].max().item()) if q_meta[0].numel() > 0 else 0
                auto_k_intra, auto_k_inter, auto_k_span, _ = self._compute_dual_pos(
                    ctx_routing, device, span_id_offset = next_span_offset, inter_pos_offset = 0,
                    compute_intra = not exists(k_intra_override),
                    compute_inter = not exists(k_inter_override),
                )
                k_intra = default(k_intra_override, auto_k_intra if use_polar else (auto_k_intra, 1.))
                k_inter = default(k_inter_override, auto_k_inter if use_polar else (auto_k_inter, 1.))
                k_span = context_span_ids.to(device = device, dtype = torch.int32) if exists(context_span_ids) else auto_k_span
            else:
                q_intra_freqs = unpack_polar_pair(q_intra)[0] if use_polar else unpack_rotary_pair(q_intra)[0]
                q_inter_freqs = unpack_polar_pair(q_inter)[0] if use_polar else unpack_rotary_pair(q_inter)[0]
                if is_shape(q_intra_freqs, 'b 1 n d'):
                    q_intra_freqs = rearrange(q_intra_freqs, 'b 1 n d -> b n d')
                if is_shape(q_inter_freqs, 'b 1 n d'):
                    q_inter_freqs = rearrange(q_inter_freqs, 'b 1 n d -> b n d')

                if exists(cache_state):
                    k_span = cat_batch_broadcast(cache_state.k_span_ids.to(device), q_span, dim = -1)
                    k_intra_freqs = cat_batch_broadcast(cache_state.k_intra_freqs.to(device), q_intra_freqs, dim = -2)
                    k_inter_freqs = cat_batch_broadcast(cache_state.k_inter_freqs.to(device), q_inter_freqs, dim = -2)
                    k_intra = k_intra_freqs if use_polar else (k_intra_freqs, 1.)
                    k_inter = k_inter_freqs if use_polar else (k_inter_freqs, 1.)
                else:
                    k_span, k_intra_freqs, k_inter_freqs = q_span, q_intra_freqs, q_inter_freqs
                    k_intra = k_intra_freqs if use_polar else q_intra
                    k_inter = k_inter_freqs if use_polar else q_inter

                if not any(map(exists, (q_intra_override, q_inter_override, span_ids))):
                    next_cache = DualPosCache(
                        k_span.detach(), k_intra_freqs.detach(), k_inter_freqs.detach(),
                        *(meta_tensor.detach() for meta_tensor in q_meta),
                    )

                if exists(self.rel_pos_emb_max_past) and size(k_inter_freqs, '... [n] d') == 1:
                    prev_inter_freqs = self._eval_pos_emb(self._inter_pos_emb, torch.tensor([-1.], device = device), device)
                    k_inter_with_prev = cat_batch_broadcast(prev_inter_freqs, k_inter_freqs, dim = -2)
                    k_inter = k_inter_with_prev if use_polar else (k_inter_with_prev, 1.)

        if mem_len > 0:
            pad_fn = pad_polar_left if use_polar else pad_rotary_left
            k_intra = pad_fn(k_intra, mem_len)
            k_inter = pad_fn(k_inter, mem_len)
            k_span = pad_left_at_dim(k_span, mem_len, dim = -1, value = -1)

        if use_polar:
            return None, DualPolarPosEmb(q_intra, k_intra, q_inter, k_inter, q_span, k_span, q_intra_bias_ids = q_bias_ids), next_cache
        return DualRotaryPosEmb(q_intra, k_intra, q_inter, k_inter, q_span, k_span), None, next_cache

    # per-modality Q/K/V projection & output projection

    def _project_sequence(
        self,
        x,
        routing: ModalityRouting,
        *,
        is_tuple_x: bool = False,
        project_q: bool,
        project_kv: bool,
        is_context: bool = False,
        kv_input_residual = None,
        value_residual = None,
        q_delta = None,
        k_delta = None,
        v_delta = None,
        cond_scale_offset = None,
        compute_aux: bool = False,
    ):
        batch = routing.batch

        if routing.mode == 'single':
            modality = routing.single_modality
            attn = self.attns[modality]
            expected_dim = attn.dim_kv if (is_context and not project_q) else attn.dim
            assert size(x, '... [d]') == expected_dim, f'modality {modality} expected dim {expected_dim}, got {size(x, "... [d]")}'

            value_res = reduce_kv_heads(value_residual, attn.kv_heads) if (project_kv and exists(value_residual)) else value_residual
            q, k, v, state = attn.project_qkv(
                x, context = x if (is_context and not project_q) else None,
                kv_input_residual = kv_input_residual if project_kv else None,
                value_residual = value_res if project_kv else None,
                q_delta = q_delta if project_q else None,
                k_delta = k_delta if project_kv else None,
                v_delta = v_delta if project_kv else None,
                cond_scale_offset = cond_scale_offset,
                use_mla_cache = False, project_q = project_q, project_kv = project_kv,
            )
            if project_kv:
                k, v = expand_kv_heads(k, self.kv_heads), expand_kv_heads(v, self.kv_heads)
                orig_values = expand_kv_heads(state.orig_values, self.kv_heads)
            else:
                orig_values = None

            aux = {}
            if compute_aux:
                extracted = self._extract_aux(attn, state, project_q, project_kv)
                if 'sink' in extracted: aux['sink_logits'] = extracted['sink']
                if 'beta' in extracted: aux['lucid_beta'] = extracted['beta']
                if 'dda_a' in extracted: aux['dda_gates'] = (extracted['dda_a'], extracted['dda_b']) if self.is_per_row_dda else extracted['dda_a']
                if 'rel_proj' in extracted: aux['rel_proj_curves'] = extracted['rel_proj']
                if project_q and self._hetero_sink_gain and exists(attn.sink_gain):
                    aux['sink_gain'] = attn.sink_gain
            return q, k, v, orig_values, [(modality, state)], aux

        if routing.mode == 'spans':
            return self._project_spans(
                list(x) if is_tuple_x else slice_spans(x, routing.span_lens, routing.total_len, batch = batch),
                routing,
                project_q = project_q, project_kv = project_kv, is_context = is_context,
                kv_input_residual = kv_input_residual, value_residual = value_residual,
                q_delta = q_delta, k_delta = k_delta, v_delta = v_delta,
                cond_scale_offset = cond_scale_offset, compute_aux = compute_aux,
            )

        return self._project_ragged(
            x, routing,
            project_q = project_q, project_kv = project_kv, is_context = is_context,
            kv_input_residual = kv_input_residual, value_residual = value_residual,
            q_delta = q_delta, k_delta = k_delta, v_delta = v_delta,
            cond_scale_offset = cond_scale_offset, compute_aux = compute_aux,
        )

    def _project_spans(
        self, x_spans: list[Tensor], routing: ModalityRouting, *,
        project_q: bool, project_kv: bool, is_context: bool,
        kv_input_residual, value_residual, q_delta, k_delta, v_delta, cond_scale_offset, compute_aux: bool,
    ):
        batch, seq_len, span_lens, span_types, total_len = routing.batch, routing.seq_len, routing.span_lens, routing.span_types, routing.total_len
        num_spans = len(span_lens)

        kv_res_spans = slice_spans(kv_input_residual, span_lens, total_len, batch = batch) if project_kv else [None] * num_spans
        value_res_spans = slice_spans(value_residual, span_lens, total_len, batch = batch) if project_kv else [None] * num_spans
        q_delta_spans = slice_spans(q_delta, span_lens, total_len, batch = batch) if project_q else [None] * num_spans
        k_delta_spans = slice_spans(k_delta, span_lens, total_len, batch = batch) if project_kv else [None] * num_spans
        v_delta_spans = slice_spans(v_delta, span_lens, total_len, batch = batch) if project_kv else [None] * num_spans
        cond_spans = list(zip(*(slice_scale_offset(pair, span_lens, total_len, batch) for pair in cond_scale_offset))) if exists(cond_scale_offset) else [None] * num_spans

        # keep spans separate for modalities with sequence-mixing hybrid modules

        groups, modality_span_indices = [], {}
        for span_idx, (span_len, modality) in enumerate(zip(span_lens, span_types)):
            if span_len == 0 or modality < 0:
                continue
            if exists(self.attns[modality].hybrid_module):
                groups.append((modality, [span_idx]))
            else:
                modality_span_indices.setdefault(modality, []).append(span_idx)
        groups.extend(modality_span_indices.items())

        slots = {key: [None] * num_spans for key in ('q', 'k', 'v', 'orig_v', 'sink', 'beta', 'dda_a', 'dda_b', 'rel_proj')}
        records = []

        for modality, span_indices in groups:
            attn = self.attns[modality]
            group_lens = [span_lens[idx] for idx in span_indices]
            group_x = cat_spans([x_spans[idx] for idx in span_indices])
            expected_dim = attn.dim_kv if (is_context and not project_q) else attn.dim
            assert size(group_x, '... [d]') == expected_dim, f'modality {modality} expected dim {expected_dim}, got {size(group_x, "... [d]")}'

            group_value_res = cat_spans([value_res_spans[idx] for idx in span_indices])
            if exists(group_value_res):
                group_value_res = reduce_kv_heads(group_value_res, attn.kv_heads)

            group_cond = tuple(cat_scale_offset([cond_spans[idx][slot] for idx in span_indices]) for slot in range(3)) if exists(cond_scale_offset) else None
            group_q, group_k, group_v, group_state = attn.project_qkv(
                group_x, context = group_x if (is_context and not project_q) else None,
                kv_input_residual = cat_spans([kv_res_spans[idx] for idx in span_indices]),
                value_residual = group_value_res,
                q_delta = cat_spans([q_delta_spans[idx] for idx in span_indices]),
                k_delta = cat_spans([k_delta_spans[idx] for idx in span_indices]),
                v_delta = cat_spans([v_delta_spans[idx] for idx in span_indices]),
                cond_scale_offset = group_cond,
                use_mla_cache = False, project_q = project_q, project_kv = project_kv,
            )

            def scatter_span(key: str, tensor: Tensor, dim: int = -2):
                for span_idx, part in zip(span_indices, tensor.split(group_lens, dim = dim)):
                    slots[key][span_idx] = part

            if project_q:
                scatter_span('q', group_q)
            if project_kv:
                scatter_span('k', expand_kv_heads(group_k, self.kv_heads))
                scatter_span('v', expand_kv_heads(group_v, self.kv_heads))
                scatter_span('orig_v', expand_kv_heads(group_state.orig_values, self.kv_heads))
            if compute_aux:
                for key, value in self._extract_aux(attn, group_state, project_q, project_kv).items():
                    scatter_span(key, value, dim = -1 if is_shape(value, 'b h n') else -2)

            records.append((modality, span_indices, group_lens, group_state))

        def assemble(key: str, seq_dim: int = -2) -> Tensor | None:
            parts = slots[key]
            ref = next((part for part in parts if exists(part)), None)
            if not exists(ref):
                return None
            ref_heads = size(ref, 'b [h] ...')
            tail_shape = (size(ref, 'b h n [d]'),) if seq_dim == -2 else ()
            filled = [
                part if exists(part) else ref.new_zeros((batch, ref_heads, span_len, *tail_shape))
                for span_len, part in zip(span_lens, parts)
                if span_len > 0
            ]
            out = cat(filled, dim = seq_dim)
            return pad_at_dim(out, (0, seq_len - total_len), dim = seq_dim, value = 0.) if total_len < seq_len else out

        q, k, v, orig_values = assemble('q'), assemble('k'), assemble('v'), assemble('orig_v')
        aux = {}
        if compute_aux:
            if exists(sink_logits := assemble('sink', -1)): aux['sink_logits'] = sink_logits
            if exists(lucid_beta := assemble('beta', -1)): aux['lucid_beta'] = lucid_beta
            if exists(dda_a := assemble('dda_a', -2 if self.is_per_row_dda else -1)):
                aux['dda_gates'] = (dda_a, assemble('dda_b', -2)) if self.is_per_row_dda else dda_a
            if exists(rel_proj := assemble('rel_proj', -2)): aux['rel_proj_curves'] = rel_proj
            if project_q and self._hetero_sink_gain and exists(q):
                gain = torch.ones(seq_len, dtype = q.dtype, device = q.device)
                offset = 0
                for span_len, modality in zip(span_lens, span_types):
                    if span_len > 0 and modality >= 0 and exists(self.attns[modality].sink_gain):
                        gain[offset:offset + span_len] = self.attns[modality].sink_gain
                    offset += span_len
                aux['sink_gain'] = rearrange(gain, 'n -> 1 1 n 1')

        return q, k, v, orig_values, records, aux

    def _project_ragged(
        self, x: Tensor, routing: ModalityRouting, *,
        project_q: bool, project_kv: bool, is_context: bool,
        kv_input_residual, value_residual, q_delta, k_delta, v_delta, cond_scale_offset, compute_aux: bool,
    ):
        batch, seq_len = routing.batch, routing.seq_len
        total_tokens = batch * seq_len
        flat_types = rearrange(routing.token_types, 'b n -> (b n)')
        buffers: dict[str, Tensor | None] = {}
        records = []

        for modality, attn in enumerate(self.attns):
            flat_indices = (flat_types == modality).nonzero(as_tuple = True)[0]
            if flat_indices.numel() == 0:
                continue

            assert not exists(attn.hybrid_module), 'hybrid_module is not supported with ragged per-batch routing'
            expected_dim = attn.dim_kv if (is_context and not project_q) else attn.dim
            assert size(x, '... [d]') == expected_dim, f'modality {modality} expected dim {expected_dim}, got {size(x, "... [d]")}'

            modality_x = gather_tokens(x, flat_indices, batch, seq_len)
            modality_value_res = gather_heads(value_residual, flat_indices) if project_kv else None
            if exists(modality_value_res):
                modality_value_res = reduce_kv_heads(modality_value_res, attn.kv_heads)
            modality_cond = tuple(gather_scale_offset(pair, flat_indices, batch, seq_len) for pair in cond_scale_offset) if exists(cond_scale_offset) else None

            modality_q, modality_k, modality_v, modality_state = attn.project_qkv(
                modality_x, context = modality_x if (is_context and not project_q) else None,
                kv_input_residual = gather_tokens(kv_input_residual, flat_indices, batch, seq_len) if project_kv else None,
                value_residual = modality_value_res,
                q_delta = gather_tokens(q_delta, flat_indices, batch, seq_len) if project_q else None,
                k_delta = gather_tokens(k_delta, flat_indices, batch, seq_len) if project_kv else None,
                v_delta = gather_tokens(v_delta, flat_indices, batch, seq_len) if project_kv else None,
                cond_scale_offset = modality_cond,
                use_mla_cache = False, project_q = project_q, project_kv = project_kv,
            )

            if project_q:
                buffers['q'] = scatter_flat(buffers.get('q'), flat_indices, modality_q, total_tokens, seq_dim = 2)
            if project_kv:
                buffers['k'] = scatter_flat(buffers.get('k'), flat_indices, expand_kv_heads(modality_k, self.kv_heads), total_tokens, seq_dim = 2)
                buffers['v'] = scatter_flat(buffers.get('v'), flat_indices, expand_kv_heads(modality_v, self.kv_heads), total_tokens, seq_dim = 2)
                buffers['orig_v'] = scatter_flat(buffers.get('orig_v'), flat_indices, expand_kv_heads(modality_state.orig_values, self.kv_heads), total_tokens, seq_dim = 2)
            if compute_aux:
                for key, value in self._extract_aux(attn, modality_state, project_q, project_kv).items():
                    buffers[key] = scatter_flat(buffers.get(key), flat_indices, value, total_tokens, seq_dim = 2)

            records.append((modality, flat_indices, modality_state))

        def unflatten(key: str) -> Tensor | None:
            buf = buffers.get(key)
            if not exists(buf):
                return None
            return rearrange(buf, '(b n) h d -> b h n d', b = batch) if is_shape(buf, 't h d') else rearrange(buf, '(b n) h -> b h n', b = batch)

        q, k, v, orig_values = unflatten('q'), unflatten('k'), unflatten('v'), unflatten('orig_v')
        aux = {}
        if compute_aux:
            if exists(sink_logits := unflatten('sink')): aux['sink_logits'] = sink_logits
            if exists(lucid_beta := unflatten('beta')): aux['lucid_beta'] = lucid_beta
            if exists(dda_a := unflatten('dda_a')): aux['dda_gates'] = (dda_a, unflatten('dda_b')) if self.is_per_row_dda else dda_a
            if exists(rel_proj := unflatten('rel_proj')): aux['rel_proj_curves'] = rel_proj
            if project_q and self._hetero_sink_gain and exists(q):
                gains = torch.tensor([default(attn.sink_gain, 1.) for attn in self.attns], dtype = q.dtype, device = q.device)
                token_gains = gains[routing.token_types.clamp(min = 0)].masked_fill(routing.token_types < 0, 1.)
                aux['sink_gain'] = rearrange(token_gains, 'b n -> b 1 n 1')

        return q, k, v, orig_values, records, aux

    def _project_outputs(
        self, out: Tensor, routing: ModalityRouting, q_records, x, is_tuple_x: bool,
        effective_mask, o_delta, cache, effective_causal: bool, intermediates,
    ):
        batch, seq_len = routing.batch, routing.seq_len

        if routing.mode == 'single':
            modality, state = q_records[0]
            return self.attns[modality].project_out(out, state, mask = effective_mask, o_delta = o_delta, cache = cache, causal = effective_causal, intermediates = intermediates)

        if routing.mode == 'spans':
            span_lens, span_types, total_len = routing.span_lens, routing.span_types, routing.total_len
            out_spans = list(out.narrow(-2, 0, total_len).split(span_lens, dim = -2))
            o_delta_spans = slice_spans(o_delta, span_lens, total_len, batch = batch)
            mask_spans = slice_spans(effective_mask, span_lens, total_len, seq_dim = -1) if exists(effective_mask) else [None] * len(span_lens)

            span_outs: list[Tensor | None] = [None] * len(span_lens)
            ref_out = None
            for modality, span_indices, group_lens, group_state in q_records:
                group_out = self.attns[modality].project_out(
                    cat_spans([out_spans[idx] for idx in span_indices]), group_state,
                    mask = cat_spans([mask_spans[idx] for idx in span_indices], dim = -1) if exists(effective_mask) else None,
                    o_delta = cat_spans([o_delta_spans[idx] for idx in span_indices]),
                    cache = cache if len(q_records) == 1 else None,
                    causal = effective_causal,
                    intermediates = intermediates if len(q_records) == 1 else None,
                )
                ref_out = default(ref_out, group_out)
                for span_idx, span_out in zip(span_indices, group_out.split(group_lens, dim = -2)):
                    span_outs[span_idx] = span_out

            return reassemble_token_spans(span_outs, span_lens, span_types, total_len, seq_len, batch, x, is_tuple_x, ref_out, self.attns)

        # ragged mode

        active_dims = {self.attns[modality].dim_out for modality, _, _ in q_records}
        assert len(active_dims) <= 1, f'all active modalities must share dim_out for single-tensor x, got {active_dims}'

        total_tokens = batch * seq_len
        out_buffer = None
        for modality, flat_indices, modality_state in q_records:
            modality_mask = rearrange(rearrange(effective_mask, 'b n -> (b n)').index_select(0, flat_indices), 't -> 1 t') if exists(effective_mask) else None
            modality_out = self.attns[modality].project_out(
                gather_heads(out, flat_indices), modality_state,
                mask = modality_mask,
                o_delta = gather_tokens(o_delta, flat_indices, batch, seq_len),
                cache = None, causal = effective_causal, intermediates = None,
            )
            out_buffer = scatter_flat(out_buffer, flat_indices, modality_out, total_tokens, seq_dim = 1)

        final_out = rearrange(out_buffer, '(b n) d -> b n d', b = batch)
        if exists(effective_mask):
            mask_slice = slice_right_at_dim(effective_mask, size(final_out, 'b [n] d'), dim = -1)
            final_out = einx.where('b n, b n d, -> b n d', mask_slice, final_out, 0.)
        return final_out

    def forward(
        self,
        x,
        context = None,
        mask = None,
        context_mask = None,
        attn_mask = None,
        rel_pos = None,
        attn_bias = None,
        rotary_pos_emb = None,
        context_rotary_pos_emb = None,
        polar_pos_emb = None,
        pos = None,
        prev_attn = None,
        mem = None,
        mem_mask = None,
        return_intermediates = False,
        cache: Intermediates | None = None,
        value_residual = None,
        additional_key_values: tuple[Tensor, Tensor] | None = None,
        additional_key_value_mask = None,
        kv_input_residual = None,
        q_delta = None,
        k_delta = None,
        v_delta = None,
        o_delta = None,
        attn_delta = None,
        cond_scale_offset = None,
        flash_pack_seq_kwargs = None,
        causal = None,
        cache_pos: int | None = None,
        modality_lens: Sequence[int | Sequence[int]] | Tensor | None = None,
        modality_types: int | Sequence[int] | Tensor | None = None,
        modality_shapes: Tensor | None = None,
        context_modality_lens: Sequence[int | Sequence[int]] | Tensor | None = None,
        context_modality_types: int | Sequence[int] | Tensor | None = None,
        context_modality_shapes: Tensor | None = None,
        mem_modality_lens: Sequence[int | Sequence[int]] | Tensor | None = None,
        mem_modality_types: int | Sequence[int] | Tensor | None = None,
        intra_rotary_pos_emb = None,
        inter_rotary_pos_emb = None,
        context_intra_rotary_pos_emb = None,
        context_inter_rotary_pos_emb = None,
        intra_polar_pos_emb = None,
        inter_polar_pos_emb = None,
        context_intra_polar_pos_emb = None,
        context_inter_polar_pos_emb = None,
        intra_bias_ids: Tensor | None = None,
        span_ids: Tensor | None = None,
        context_span_ids: Tensor | None = None,
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        grad_mask = None,
        grad_mask_q = None,
        grad_mask_k = None,
        grad_mask_v = None,
        grad_mask_bias = None,
    ):
        is_tuple_x, batch, seq_len, device, tuple_lens = inspect_input_seq(x)
        has_context = exists(context)
        need_dual = self.has_dual_pos or any(map(exists, (
            dual_rotary_pos_emb, intra_rotary_pos_emb, inter_rotary_pos_emb,
            context_intra_rotary_pos_emb, context_inter_rotary_pos_emb,
            dual_polar_pos_emb, intra_polar_pos_emb, inter_polar_pos_emb,
            context_intra_polar_pos_emb, context_inter_polar_pos_emb,
        )))

        routing = resolve_modality_routing(
            batch = batch, seq_len = seq_len, num_modalities = self.num_modalities, device = device,
            modality_lens = modality_lens, modality_types = modality_types,
            modality_shapes = modality_shapes, tuple_lens = tuple_lens,
            mixed_causal = self.mixed_causal, modality_causal = self.modality_causal,
            need_span_ids = need_dual, modality_pos_dims = self.modality_pos_dims,
        )

        mask_tensor = normalize_tuple_mask(mask, tuple_lens, batch, device) if is_tuple_x else mask
        effective_mask = and_masks((mask_tensor, routing.valid_mask))

        extra_masks = None
        if exists(causal):
            effective_causal = causal
        elif self.mixed_causal and not has_context:
            effective_causal, hybrid_blocked = self._build_hybrid_causal_mask(routing, device)
            if exists(hybrid_blocked):
                assert not isinstance(attn_mask, BlockMask), 'BlockMask cannot be combined with automatic mixed-causality masking; pass causal = False'
                extra_masks = [hybrid_blocked]
        else:
            effective_causal = self.all_causal

        joint_mem_kv = self._collect_mem_kv(batch)
        attend_common = dict(
            mask = effective_mask, attn_mask = attn_mask, rel_pos = rel_pos, attn_bias = attn_bias,
            rotary_pos_emb = rotary_pos_emb, context_rotary_pos_emb = context_rotary_pos_emb,
            polar_pos_emb = polar_pos_emb, pos = pos, prev_attn = prev_attn, mem_mask = mem_mask,
            return_intermediates = return_intermediates, cache = cache,
            additional_key_values = additional_key_values, additional_key_value_mask = additional_key_value_mask,
            attn_delta = attn_delta, flash_pack_seq_kwargs = flash_pack_seq_kwargs,
            causal = effective_causal, cache_pos = cache_pos, use_mla_cache = False,
            mem_kv = joint_mem_kv, extra_masks = extra_masks,
            grad_mask = grad_mask, grad_mask_q = grad_mask_q, grad_mask_k = grad_mask_k,
            grad_mask_v = grad_mask_v, grad_mask_bias = grad_mask_bias,
        )
        dual_pos_kwargs = dict(
            dual_rotary_pos_emb = dual_rotary_pos_emb,
            intra_rotary_pos_emb = intra_rotary_pos_emb, inter_rotary_pos_emb = inter_rotary_pos_emb,
            context_intra_rotary_pos_emb = context_intra_rotary_pos_emb, context_inter_rotary_pos_emb = context_inter_rotary_pos_emb,
            dual_polar_pos_emb = dual_polar_pos_emb,
            intra_polar_pos_emb = intra_polar_pos_emb, inter_polar_pos_emb = inter_polar_pos_emb,
            context_intra_polar_pos_emb = context_intra_polar_pos_emb, context_inter_polar_pos_emb = context_inter_polar_pos_emb,
            intra_bias_ids = intra_bias_ids, span_ids = span_ids, context_span_ids = context_span_ids,
            rotary_pos_emb = rotary_pos_emb, context_rotary_pos_emb = context_rotary_pos_emb, polar_pos_emb = polar_pos_emb,
        )

        # fast path: single modality self-attention (zero split / scatter)

        if routing.mode == 'single' and not has_context and not exists(mem_modality_lens) and not exists(mem_modality_types):
            modality = routing.single_modality
            attn = self.attns[modality]
            assert size(x, '... [d]') == attn.dim, f'modality {modality} expected dim {attn.dim}, got {size(x, "... [d]")}'
            value_res = reduce_kv_heads(value_residual, attn.kv_heads) if exists(value_residual) else value_residual

            q, k, v, state = attn.project_qkv(
                x, mem = mem, kv_input_residual = kv_input_residual, value_residual = value_res,
                q_delta = q_delta, k_delta = k_delta, v_delta = v_delta,
                cond_scale_offset = cond_scale_offset, cache = cache,
                return_intermediates = return_intermediates, use_mla_cache = False,
            )
            k, v = expand_kv_heads(k, self.kv_heads), expand_kv_heads(v, self.kv_heads)
            orig_values = expand_kv_heads(state.orig_values, self.kv_heads)
            lucid_beta = self._extract_aux(attn, state, False, True).get('beta')

            mem_len = size(mem, '... [n] d') if exists(mem) else 0
            resolved_dual_rot, resolved_dual_pol, next_dual_cache = self._resolve_dual_pos(
                routing, device, cache = cache, mem_len = mem_len, **dual_pos_kwargs,
            )

            out, intermediates, cached_kv = attn._attend_qkv(
                q, k, v, b = batch, n = seq_len, x = state.x, q_input = state.q_input, k_input = state.k_input,
                orig_values = orig_values, mem = mem, mem_packed_shape = state.mem_packed_shape,
                cached_kv = state.cached_kv, has_context = False, context_mask = context_mask,
                dual_rotary_pos_emb = resolved_dual_rot, dual_polar_pos_emb = resolved_dual_pol,
                lucid_beta = lucid_beta,
                skip_self_lucid_beta = self.has_lucid_beta, **attend_common,
            )
            out = attn.project_out(out, state, mask = effective_mask, o_delta = o_delta, cache = cache, causal = effective_causal, intermediates = intermediates)
            if not return_intermediates:
                return out
            intermediates.cached_kv = cached_kv
            intermediates.dual_pos_cache = next_dual_cache
            return out, intermediates

        def default_secondary_types(sec_types, sec_lens, sec_shapes, is_tuple_sec: bool, name: str):
            if any(map(exists, (sec_lens, sec_types, sec_shapes))) or is_tuple_sec:
                return sec_types
            if routing.mode == 'single':
                return routing.single_modality
            assert self.num_modalities == 1, f'must provide {name}_modality_lens and/or {name}_modality_types for multi-modality {name}'
            return 0

        # stage 1: per-modality Q/K/V projections

        if not has_context:
            q, k, v, orig_values, q_records, aux = self._project_sequence(
                x, routing, is_tuple_x = is_tuple_x, project_q = True, project_kv = True,
                kv_input_residual = kv_input_residual, value_residual = value_residual,
                q_delta = q_delta, k_delta = k_delta, v_delta = v_delta,
                cond_scale_offset = cond_scale_offset, compute_aux = True,
            )
            effective_context_mask, ctx_routing = context_mask, None
        else:
            q, _, _, _, q_records, aux = self._project_sequence(
                x, routing, is_tuple_x = is_tuple_x, project_q = True, project_kv = False,
                q_delta = q_delta, cond_scale_offset = cond_scale_offset, compute_aux = True,
            )
            is_tuple_ctx, _, ctx_seq_len, _, ctx_tuple_lens = inspect_input_seq(context)
            ctx_types = default_secondary_types(context_modality_types, context_modality_lens, context_modality_shapes, is_tuple_ctx, 'context')
            ctx_routing = resolve_modality_routing(
                batch = batch, seq_len = ctx_seq_len, num_modalities = self.num_modalities, device = device,
                modality_lens = context_modality_lens, modality_types = ctx_types,
                modality_shapes = context_modality_shapes, tuple_lens = ctx_tuple_lens,
                need_span_ids = need_dual, modality_pos_dims = self.modality_pos_dims,
            )
            ctx_mask_tensor = normalize_tuple_mask(context_mask, ctx_tuple_lens, batch, device) if is_tuple_ctx else context_mask
            effective_context_mask = and_masks((ctx_mask_tensor, ctx_routing.valid_mask))

            _, k, v, orig_values, _, kv_aux = self._project_sequence(
                context, ctx_routing, is_tuple_x = is_tuple_ctx, project_q = False, project_kv = True, is_context = True,
                kv_input_residual = kv_input_residual, value_residual = value_residual,
                k_delta = k_delta, v_delta = v_delta, cond_scale_offset = cond_scale_offset, compute_aux = True,
            )
            aux.update(kv_aux)

        # degenerate all-empty / all-unassigned sequence

        if not exists(q) or not exists(k):
            out = (
                tuple(
                    tensor.new_zeros((batch, size(tensor, '... [n] d'), self.attns[modality].dim_out if modality >= 0 else size(tensor, '... [d]')))
                    for tensor, modality in zip(x, routing.span_types)
                )
                if is_tuple_x else x.new_zeros((batch, seq_len, default(self.dim_out, size(x, '... [d]'))))
            )
            return (out, Intermediates()) if return_intermediates else out

        # optional XL memory `mem`

        mem_packed_shape = mem_for_attend = None
        if exists(mem):
            is_tuple_mem, _, mem_seq_len, _, mem_tuple_lens = inspect_input_seq(mem)
            mem_types = default_secondary_types(mem_modality_types, mem_modality_lens, None, is_tuple_mem, 'mem')
            mem_routing = resolve_modality_routing(
                batch = batch, seq_len = mem_seq_len, num_modalities = self.num_modalities, device = device,
                modality_lens = mem_modality_lens, modality_types = mem_types, tuple_lens = mem_tuple_lens,
            )
            _, mem_k, mem_v, _, _, _ = self._project_sequence(mem, mem_routing, is_tuple_x = is_tuple_mem, project_q = False, project_kv = True)
            k, mem_packed_shape = pack([mem_k, k], 'b h * d')
            v, _ = pack([mem_v, v], 'b h * d')
            mem_for_attend = mem_k[:, 0]

        # stage 2: single shared joint attention

        mem_len = size(mem_for_attend, 'b [n] d') if exists(mem_for_attend) else 0
        resolved_dual_rot, resolved_dual_pol, next_dual_cache = self._resolve_dual_pos(
            routing, device, ctx_routing = ctx_routing, cache = cache, mem_len = mem_len, **dual_pos_kwargs,
        )

        out, intermediates, cached_kv = self.attns[0]._attend_qkv(
            q, k, v, b = batch, n = seq_len, orig_values = orig_values,
            mem = mem_for_attend, mem_packed_shape = mem_packed_shape,
            has_context = has_context, context_mask = effective_context_mask,
            dual_rotary_pos_emb = resolved_dual_rot,
            dual_polar_pos_emb = resolved_dual_pol,
            sink_logits = aux.get('sink_logits'),
            sink_gain = aux.get('sink_gain', self._uniform_sink_gain),
            lucid_beta = aux.get('lucid_beta'),
            pos_bias_override = self._compute_dda_pos_bias(aux.get('dda_gates')),
            rel_proj_curves = aux.get('rel_proj_curves'),
            skip_self_rel_proj = True, skip_self_dda = True, skip_self_sink = True, skip_self_lucid_beta = True,
            **attend_common,
        )

        # stage 3: per-modality output projections

        final_out = self._project_outputs(
            out, routing, q_records, x, is_tuple_x,
            effective_mask, o_delta, cache, effective_causal, intermediates,
        )
        if not return_intermediates:
            return final_out
        intermediates.cached_kv = cached_kv
        intermediates.dual_pos_cache = next_dual_cache
        return final_out, intermediates

# JointFeedForward

class JointFeedForward(Module):
    def __init__(self, *ffs: Module):
        super().__init__()
        assert len(ffs) >= 1 and all(isinstance(ff, Module) for ff in ffs), 'JointFeedForward requires one or more nn.Module instances'

        self.ffs = ModuleList(ffs)
        self.num_modalities = len(ffs)

        dims = [getattr(ff, 'dim', None) for ff in ffs]
        dim_outs = [getattr(ff, 'dim_out', None) for ff in ffs]
        self.dim = dims[0] if all(exists(dim) for dim in dims) and len(set(dims)) == 1 else None
        self.dim_out = dim_outs[0] if all(exists(dim) for dim in dim_outs) and len(set(dim_outs)) == 1 else None

    def muon_parameters(self):
        return chain(*(ff.muon_parameters() for ff in self.ffs if hasattr(ff, 'muon_parameters')))

    def _call_ff(self, modality: int, x: Tensor, deep_embed = None, cond_scale_offset = None, mask = None) -> Tensor:
        ff = self.ffs[modality]
        if isinstance(ff, FeedForward):
            return ff(x, deep_embed = deep_embed, cond_scale_offset = cond_scale_offset, mask = mask)
        assert not exists(deep_embed) and not exists(cond_scale_offset), (
            f'custom module {type(ff).__name__} does not accept deep_embed or cond_scale_offset'
        )
        return ff(x)

    def forward(
        self,
        x,
        deep_embed = None,
        cond_scale_offset = None,
        mask = None,
        modality_lens: Sequence[int | Sequence[int]] | Tensor | None = None,
        modality_types: int | Sequence[int] | Tensor | None = None,
        modality_shapes: Tensor | None = None,
    ):
        is_tuple_x, batch, seq_len, device, tuple_lens = inspect_input_seq(x)
        routing = resolve_modality_routing(
            batch = batch, seq_len = seq_len, num_modalities = self.num_modalities, device = device,
            modality_lens = modality_lens, modality_types = modality_types,
            modality_shapes = modality_shapes, tuple_lens = tuple_lens,
        )

        mask_tensor = normalize_tuple_mask(mask, tuple_lens, batch, device) if is_tuple_x else mask
        effective_mask = and_masks((mask_tensor, routing.valid_mask))

        # fast path 1: single modality

        if routing.mode == 'single':
            return self._call_ff(routing.single_modality, x, deep_embed, cond_scale_offset, effective_mask)

        # fast path 2: uniform spans or tuple x

        if routing.mode == 'spans':
            span_lens, span_types, total_len = routing.span_lens, routing.span_types, routing.total_len
            x_spans = list(x) if is_tuple_x else slice_spans(x, span_lens, total_len, batch = batch)
            deep_embed_spans = slice_spans(deep_embed, span_lens, total_len, batch = batch)
            cond_spans = slice_scale_offset(cond_scale_offset, span_lens, total_len, batch)
            mask_spans = slice_spans(effective_mask, span_lens, total_len, seq_dim = -1) if exists(effective_mask) else [None] * len(span_lens)

            modality_span_indices: dict[int, list[int]] = {}
            for span_idx, (span_len, modality) in enumerate(zip(span_lens, span_types)):
                if span_len > 0 and modality >= 0:
                    modality_span_indices.setdefault(modality, []).append(span_idx)

            span_outs: list[Tensor | None] = [None] * len(span_lens)
            ref_out = None
            for modality, span_indices in modality_span_indices.items():
                group_lens = [span_lens[idx] for idx in span_indices]
                group_out = self._call_ff(
                    modality,
                    cat_spans([x_spans[idx] for idx in span_indices]),
                    deep_embed = cat_spans([deep_embed_spans[idx] for idx in span_indices]),
                    cond_scale_offset = cat_scale_offset([cond_spans[idx] for idx in span_indices]),
                    mask = cat_spans([mask_spans[idx] for idx in span_indices], dim = -1) if exists(effective_mask) else None,
                )
                ref_out = default(ref_out, group_out)
                for span_idx, span_out in zip(span_indices, group_out.split(group_lens, dim = -2)):
                    span_outs[span_idx] = span_out

            return reassemble_token_spans(span_outs, span_lens, span_types, total_len, seq_len, batch, x, is_tuple_x, ref_out, self.ffs)

        # path 3: ragged per-batch routing

        flat_types = rearrange(routing.token_types, 'b n -> (b n)')
        total_tokens = batch * seq_len
        out_buffer = None
        active_dims: set[int] = set()

        for modality in range(self.num_modalities):
            flat_indices = (flat_types == modality).nonzero(as_tuple = True)[0]
            if flat_indices.numel() == 0:
                continue
            modality_mask = rearrange(rearrange(effective_mask, 'b n -> (b n)').index_select(0, flat_indices), 't -> 1 t') if exists(effective_mask) else None
            modality_out = self._call_ff(
                modality,
                gather_tokens(x, flat_indices, batch, seq_len),
                deep_embed = gather_tokens(deep_embed, flat_indices, batch, seq_len),
                cond_scale_offset = gather_scale_offset(cond_scale_offset, flat_indices, batch, seq_len),
                mask = modality_mask,
            )
            active_dims.add(size(modality_out, '... [d]'))
            assert len(active_dims) == 1, f'all active modalities must share dim_out for single-tensor x, got {active_dims}'
            out_buffer = scatter_flat(out_buffer, flat_indices, modality_out, total_tokens, seq_dim = 1)

        if not exists(out_buffer):
            return x.new_zeros((batch, seq_len, default(self.dim_out, size(x, '... [d]'))))

        return rearrange(out_buffer, '(b n) d -> b n d', b = batch)

# functional constructors

def joint_attention(*attns: Attention, **kwargs) -> JointAttention:
    return JointAttention(*attns, **kwargs)

def joint_feedforward(*ffs: Module) -> JointFeedForward:
    return JointFeedForward(*ffs)
