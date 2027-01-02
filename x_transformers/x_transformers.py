from __future__ import annotations
from typing import Callable, Literal

import math
from copy import copy, deepcopy
from random import random, randrange
from functools import partial, wraps
from itertools import chain
from collections import namedtuple
from contextlib import nullcontext
from dataclasses import dataclass, replace
from packaging import version

import torch
from torch.amp import autocast
import torch.nn.functional as F
from torch import nn, einsum, tensor, Tensor, cat, stack, arange, is_tensor
from torch.utils._pytree import tree_flatten, tree_unflatten, tree_map
from torch.nn import Module, ModuleList, ModuleDict
from torch.nn.attention.flex_attention import BlockMask

from loguru import logger

from x_transformers.attend.flash_utils import DualPolarPosEmb, DualRotaryPosEmb, has_cog_signed, is_valid_rel_pos_emb_max_past, unpack_rotary_pair, unpack_polar_pair
from x_transformers.attend.grad_mask import GradMaskInput, has_any_grad_mask, pad_grad_masks_cols, resolve_grad_masks
from x_transformers.attend import (
    Attend,
    Intermediates,
    HyperbolicAttend,
    LearnedDistanceAttend,
    LucidAttend,
    LucidPreconditioner,
    pack_one,
    unpack_one,
    log_prob_from_hard_attend,
    default_device
)
from x_transformers.causal_seq_cond import apply_scale_offset, SeqCondRouter
from x_transformers.feedforward import (
    FusedBackend,
    has_module_hooks,
    resolve_fused_config,
    should_try_fused_feedforward,
    try_fused_ff_forward,
    try_fused_proj_act,
)
from x_transformers.spaces import (
    TokenEmbedding,
    TiedLinear,
    MetricLinear,
    EuclideanLinear,
    MinkowskiLinear,
    EMBED_SPACE_KWARGS,
    LOGIT_SPACE_KWARGS,
    resolve_spaces,
    build_token_embedding,
    build_logits_head
)

import einx
from einops.layers.torch import Rearrange, Reduce
from einops import rearrange, repeat, reduce, pack, unpack

from torch_einops_utils import (
    masked_mean,
    pad_at_dim,
    pad_left_at_dim,
    pad_or_truncate_at_dim,
    parallel_component,
    safe_cat,
    slice_left_at_dim,
    slice_right_at_dim,
    tree_flatten_with_inverse,
    tree_map_tensor
)

from torch_einops_utils.shape import is_shape, shape, size

from torch_einops_utils.nn import Sequential, Lambda, Identity

# einstein notation

# b - batch
# n - sequence
# d - feature dimension
# h - attention heads
# i, j - sequence (source, target)

# constants

DEFAULT_DIM_HEAD = 64
DEFAULT_ATTN_RESIDUAL_LORA_RANK = 64

@dataclass
class LayerIntermediates:
    hiddens:                list[Tensor] | None = None   # all hiddens, before the final norm (in pre-norm architecture)
    last_hidden:            Tensor | None = None         # very last hidden after all attention layers, after the final norm
    attn_intermediates:     list[Intermediates] | None = None
    layer_hiddens:          list[Tensor] | None = None
    attn_z_loss:            Tensor | None = None
    mems:                   Tensor | None = None
    last_layer_hiddens:     Tensor | None = None
    initial_embeds:         Tensor | None = None
    attn_pooled_tokens:     Tensor | None = None
    memory_tokens:          Tensor | None = None
    logit_entropies:        Tensor | None = None
    logits:                 Tensor | None = None
    exit_logits:            list[Tensor] | None = None
    all_pred_logits:        list[Tensor] | None = None
    exit_indices:           Tensor | None = None
    looped_prompt_kv_cache: tuple[Tensor, Tensor] | None = None
    block_hiddens:          list[Tensor] | None = None
    seq_cond_caches:        list | None = None
    cache_length:           int = 0

    def __copy__(self):
        out = replace(self)

        if exists(self.attn_intermediates):
            out.attn_intermediates = [copy(inter) for inter in self.attn_intermediates]

        if exists(self.block_hiddens):
            out.block_hiddens = copy(self.block_hiddens)

        if exists(self.seq_cond_caches):
            out.seq_cond_caches = copy(self.seq_cond_caches)

        return out

from x_transformers.autoregressive_wrapper import AutoregressiveWrapper

LinearNoBias = partial(nn.Linear, bias = False)

# helpers

def exists(val):
    return val is not None

def first_param_dtype(module: Module):
    param = next(module.parameters(), None)
    return param.dtype if exists(param) else None

def call_logits_head(head, x, **kwargs):
    needs_fp64 = (
        isinstance(head, Module) and
        not isinstance(head, MetricLinear) and
        first_param_dtype(head) == torch.float64
    )

    if needs_fp64:
        with autocast(x.device.type, enabled = False):
            return head(x.double(), **kwargs).to(x.dtype)

    return head(x, **kwargs)

def disable_autocast(fn):
    @wraps(fn)
    def inner(*args, **kwargs):
        tensor_arg = next(arg for arg in (*args, *kwargs.values()) if is_tensor(arg))

        with autocast(tensor_arg.device.type, enabled = False):
            return fn(*args, **kwargs)

    return inner

def default(*args):
    for arg in args:
        if exists(arg):
            return arg() if callable(arg) else arg
    return None

def identity(t, *args, **kwargs):
    return t

def first(it, default = None):
    return it[0] if len(it) > 0 else default

def is_empty(x):
    return len(x) == 0

def cast_tuple(val, depth = 1):
    return val if isinstance(val, tuple) else (val,) * depth

def divisible_by(num, den):
    return (num % den) == 0

def detach_all(obj):
    return tree_map(lambda t: t.detach() if is_tensor(t) and t.requires_grad else t, obj)

def maybe(fn = None):
    if not exists(fn):
        fn = identity

    @wraps(fn)
    def inner(x, *args, **kwargs):
        if not exists(x):
            return x
        return fn(x, *args, **kwargs)
    return inner

def at_most_one_of(*bools):
    return sum(map(int, bools)) <= 1

class always():
    def __init__(self, val):
        self.val = val
    def __call__(self, *args, **kwargs):
        return self.val

class not_equals():
    def __init__(self, val):
        self.val = val
    def __call__(self, x, *args, **kwargs):
        return x != self.val

class equals():
    def __init__(self, val):
        self.val = val
    def __call__(self, x, *args, **kwargs):
        return x == self.val

# layer schedules

def layer_schedule(start, end, depth, schedule = 'cosine'):
    assert callable(schedule) or schedule in ('linear', 'cosine'), 'schedule must be a callable or one of linear or cosine'
    assert depth > 1, 'depth must be greater than 1 for tapering'

    if schedule == 'linear':
        schedule = lambda start, end, t: start + (end - start) * t
    elif schedule == 'cosine':
        schedule = lambda start, end, t: start + (end - start) * 0.5 * (1 - math.cos(math.pi * t))

    return tuple(schedule(start, end, l / (depth - 1)) for l in range(depth))

# variable-width transformer - https://arxiv.org/abs/2606.18246
# x-shaped widths, parameter matched to a constant-width baseline of `dim`

def variable_width_schedule(
    dim,
    depth,
    bottleneck_layer_ratio = 0.75,
    bottleneck_width_ratio = 0.3,
    expansion_factor = 4,
    num_mlp_projections = 3,
    round_to = 32
):
    assert depth >= 3, 'variable width schedules need at least 3 blocks'
    assert 0. < bottleneck_layer_ratio < 1.
    assert 0. < bottleneck_width_ratio < 1.
    assert round_to >= 1

    bottleneck_ind = round(bottleneck_layer_ratio * (depth - 1))
    bottleneck_ind = min(max(bottleneck_ind, 1), depth - 2)

    # block parameter count ~ num_projections * d_l^2, plus unused endpoint projections

    num_projections = 4 + num_mlp_projections * expansion_factor
    endpoint_correction = 3 + expansion_factor

    def factors(alpha):
        right_ratio = alpha ** (-bottleneck_ind / (depth - 1 - bottleneck_ind))

        return tuple(
            alpha ** l if l <= bottleneck_ind else alpha ** bottleneck_ind * right_ratio ** (l - bottleneck_ind)
            for l in range(depth)
        )

    def parameter_matched_endpoint(factors):
        sum_sq = sum(f * f for f in factors)
        uncorrected = dim * math.sqrt(depth / sum_sq)

        if uncorrected <= dim:
            return uncorrected

        # appendix a quadratic, corrected for unused qkv / mlp endpoint projections

        a = num_projections * sum_sq - endpoint_correction
        b = endpoint_correction * dim
        c = -depth * num_projections * dim * dim
        return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)

    target = bottleneck_width_ratio * dim

    # solve the early-layer shrink rate

    lo, hi = 1e-6, 1.

    for _ in range(100):
        alpha = math.sqrt(lo * hi)
        fs = factors(alpha)
        bottleneck = parameter_matched_endpoint(fs) * fs[bottleneck_ind]

        if bottleneck < target:
            lo = alpha
        else:
            hi = alpha

    alpha = math.sqrt(lo * hi)
    factors = factors(alpha)
    endpoint = parameter_matched_endpoint(factors)

    return tuple(max(round_to, round(endpoint * f / round_to) * round_to) for f in factors)

# recurrent depth related

LayerRange = int | tuple[int, int]
RepeatBlockSpec = tuple[LayerRange, int]
RepeatBlocks = tuple[RepeatBlockSpec, ...] | RepeatBlockSpec

def resolve_repeat_blocks_to_layer_execute_order(
    repeat_blocks: RepeatBlocks,
    num_blocks: int,
    len_default_block: int
) -> tuple[int, ...]:

    if (
        isinstance(repeat_blocks, tuple) and
        len(repeat_blocks) == 2 and
        isinstance(repeat_blocks[1], int)
    ):
        repeat_blocks = (repeat_blocks,)

    repeat_blocks_dict = dict()
    for start_end, repeats in repeat_blocks:
        start, end = cast_tuple(start_end, 2)
        assert start <= end
        repeat_blocks_dict[start] = (end, repeats)

    blocks_execute_order = []
    curr_block = 0

    while curr_block < num_blocks:
        if curr_block not in repeat_blocks_dict:
            blocks_execute_order.append(curr_block)
            curr_block += 1
            continue

        end, repeats = repeat_blocks_dict[curr_block]
        assert end < num_blocks, f'repeat group ends at block {end} which is >= number of blocks {num_blocks}'

        blocks_execute_order.extend([*range(curr_block, end + 1)] * repeats)
        curr_block = end + 1

    return tuple(
        layer_ind
        for block_ind in blocks_execute_order
        for layer_ind in range(block_ind * len_default_block, (block_ind + 1) * len_default_block)
    )

# tensor helpers

def log(t, eps = 1e-20):
    return t.clamp(min = eps).log()

def max_neg_value(tensor):
    return -torch.finfo(tensor.dtype).max

def l2norm(t, groups = 1):
    t = rearrange(t, '... (g d) -> ... g d', g = groups)
    t = F.normalize(t, p = 2, dim = -1)
    return rearrange(t, '... g d -> ... (g d)')

def softclamp(t, value):
    return (t / value).tanh() * value

def or_reduce(masks):
    head, *body = masks
    for rest in body:
        head = head | rest
    return head

@disable_autocast
def orthog_project(x, y, gate = 1.):
    dtype = x.dtype
    precision = torch.float32 if x.device.type == 'mps' else torch.float64

    x, y = x.to(precision), y.to(precision)
    orthog = x - parallel_component(x, y) * gate

    return orthog.to(dtype)

# cache helpers

def get_cached_kvs(
    cache: LayerIntermediates
) -> list[tuple[Tensor, Tensor]]:

    cached_kvs = []

    for attn_intermediate in cache.attn_intermediates:
        cached_kvs.append(attn_intermediate.cached_kv)

    return cached_kvs

# entropy

def calc_entropy(
    t: Tensor,
    is_prob = False
):
    prob = t.softmax(dim = -1) if not is_prob else t
    return -(prob * log(prob)).sum(dim = -1)

# auxiliary loss helpers

def calc_z_loss(
    pre_softmax_attns: list[Tensor],
    mask = None,
    weight = 1.
):
    # the same loss applied to the mixture of experts router logits in https://arxiv.org/abs/2202.08906
    # in the paper, in a tiny footnote, they mention using it on attention logits with stabilizing effects
    # also used in PaLM as one of the measures

    lse = 0.

    for attn in pre_softmax_attns:
        lse = lse + attn.logsumexp(dim = -1)

    loss = torch.square(lse)
    loss = reduce(loss, 'b h n -> b n', 'sum')

    if not exists(mask):
        return loss.mean() * weight

    loss = loss[mask].sum() / mask.sum().clamp(min = 1e-5)
    return loss * weight

# init helpers

def init_zero_(layer, bias = 0.):
    nn.init.constant_(layer.weight, 0.)
    if exists(layer.bias):
        nn.init.constant_(layer.bias, bias)
    return layer

def init_depth_scaled_(projection, layer_depth):
    # depth scaling of the residual branch output projection, as in the olmo 'mitchell' init
    # std = 1 / sqrt(2 * fan_in * layer_depth)

    nn.init.normal_(projection.weight, std = (2 * projection.in_features * layer_depth) ** -0.5)

# keyword argument helpers

def pick_and_pop(keys, d, strict = True):
    keys = [key for key in keys if strict or key in d]
    values = tuple(d.pop(key) for key in keys)
    return dict(zip(keys, values))

def group_dict_by_key(cond, d):
    return_val = [dict(),dict()]
    for key in d.keys():
        match = bool(cond(key))
        ind = int(not match)
        return_val[ind][key] = d[key]
    return tuple(return_val)

def string_begins_with(prefix, str):
    return str.startswith(prefix)

def group_by_key_prefix(prefix, d):
    return group_dict_by_key(partial(string_begins_with, prefix), d)

def groupby_prefix_and_trim(prefix, d):
    kwargs_with_prefix, kwargs = group_dict_by_key(partial(string_begins_with, prefix), d)
    prefix_len = len(prefix)
    kwargs_without_prefix = {key[prefix_len:]: value for key, value in kwargs_with_prefix.items()}
    return kwargs_without_prefix, kwargs

# structured dropout, more effective than traditional attention dropouts

def dropout_seq(seq, mask, dropout):
    b, n, *_, device = *seq.shape, seq.device
    logits = torch.randn(b, n, device = device)

    if exists(mask):
        mask_value = max_neg_value(logits)
        logits = logits.masked_fill(~mask, mask_value)

    keep_prob = 1. - dropout
    num_keep = max(1,  int(keep_prob * n))
    keep_indices = logits.topk(num_keep, dim = 1).indices

    batch_indices = arange(b, device = device)
    batch_indices = rearrange(batch_indices, 'b -> b 1')

    seq = seq[batch_indices, keep_indices]

    if exists(mask):
        seq_counts = mask.sum(dim = -1)
        seq_keep_counts = torch.ceil(seq_counts * keep_prob).int()
        keep_mask = arange(num_keep, device = device) < rearrange(seq_keep_counts, 'b -> b 1')

        mask = mask[batch_indices, keep_indices] & keep_mask

    return seq, mask

# activations

class ReluSquared(Module):
    def forward(self, x):
        return F.relu(x) ** 2

class SoLU(Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = LayerNorm(dim)

    def forward(self, x):
        activated = x.softmax(dim = -1) * x
        return self.norm(activated)

# soft clamped gelu / swish, as in the situ-glu of kimi k3 - https://arxiv.org/abs/2607.24653

def softclamp_gelu(t, value):
    return softclamp(t, value) * torch.special.ndtr(t)  # ndtr - the nonlinearity of gelu

def softclamp_silu(t, value):
    return softclamp(t, value) * t.sigmoid()

# positional embeddings

class AbsolutePositionalEmbedding(Module):
    def __init__(self, dim, max_seq_len, l2norm_embed = False):
        super().__init__()
        self.scale = dim ** -0.5 if not l2norm_embed else 1.
        self.max_seq_len = max_seq_len
        self.l2norm_embed = l2norm_embed
        self.emb = nn.Embedding(max_seq_len, dim)

    def forward(
        self,
        x,
        pos = None,
        seq_start_pos = None,
        offset = 0
    ):
        seq_len, device = x.shape[1], x.device
        assert seq_len <= self.max_seq_len, f'you are passing in a sequence length of {seq_len} but your absolute positional embedding has a max sequence length of {self.max_seq_len}'

        if not exists(pos):
            pos = arange(seq_len, device = device) + offset

        if exists(seq_start_pos):
            pos = (pos - seq_start_pos[..., None]).clamp(min = 0)

        pos_emb = self.emb(pos)
        pos_emb = pos_emb * self.scale
        return l2norm(pos_emb) if self.l2norm_embed else pos_emb

class ScaledSinusoidalEmbedding(Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        assert divisible_by(dim, 2)
        self.scale = nn.Parameter(torch.ones(1) * dim ** -0.5)

        half_dim = dim // 2
        freq_seq = arange(half_dim).float() / half_dim
        inv_freq = theta ** -freq_seq
        self.register_buffer('inv_freq', inv_freq, persistent = False)

    def forward(
        self,
        x,
        pos = None,
        seq_start_pos = None,
        offset = 0
    ):
        seq_len, device = x.shape[1], x.device

        if not exists(pos):
            pos = arange(seq_len, device = device) + offset

        if exists(seq_start_pos):
            pos = pos - seq_start_pos[..., None]

        emb = einsum('i, j -> i j', pos, self.inv_freq)
        emb = cat((emb.sin(), emb.cos()), dim = -1)
        return emb * self.scale

class RelativePositionBias(Module):
    def __init__(self, scale, causal = False, num_buckets = 32, max_distance = 128, heads = 8):
        super().__init__()
        self.scale = scale
        self.causal = causal
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.relative_attention_bias = nn.Embedding(num_buckets, heads)

    @staticmethod
    def _relative_position_bucket(relative_position, causal = True, num_buckets = 32, max_distance = 128):
        ret = 0
        n = -relative_position
        if not causal:
            num_buckets //= 2
            ret += (n < 0).long() * num_buckets
            n = torch.abs(n)
        else:
            n = torch.max(n, torch.zeros_like(n))

        max_exact = num_buckets // 2
        is_small = n < max_exact

        val_if_large = max_exact + (
            torch.log(n.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))

        ret += torch.where(is_small, n, val_if_large)
        return ret

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, i, j):
        device = self.device
        q_pos = arange(j - i, j, dtype = torch.long, device = device)
        k_pos = arange(j, dtype = torch.long, device = device)
        rel_pos = einx.subtract('j, i -> i j', k_pos, q_pos)
        rp_bucket = self._relative_position_bucket(rel_pos, causal = self.causal, num_buckets = self.num_buckets, max_distance = self.max_distance)
        values = self.relative_attention_bias(rp_bucket)
        bias = rearrange(values, 'i j h -> h i j')
        return bias * self.scale

class CoPE(Module):
    """
    Appendix B of https://arxiv.org/abs/2405.18719
    """
    def __init__ (
        self,
        dim,
        heads,
        max_pos,
        soft_onehot = False,
        talking_heads = False,
        soft_onehot_temp = 5e-2
    ):
        super () . __init__ ()
        self.max_pos = max_pos
        self.pos_emb = nn.Parameter(torch.zeros(max_pos, dim))

        self.talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if talking_heads else None
        self.soft_onehot = soft_onehot
        self.soft_onehot_temp = soft_onehot_temp

        if not soft_onehot:
            return

        self.register_buffer('positions', arange(max_pos))

    def forward(self, query, attn_logits):

        if exists(self.talking_heads):
            i, j = attn_logits.shape[-2:]
            causal_mask = attn_logits.new_ones(i, j).triu_(j - i + 1).bool()

            attn_logits = self.talking_heads(attn_logits)

            attn_logits = attn_logits.masked_fill(causal_mask, -torch.finfo(attn_logits.dtype).max)

        # compute positions

        gates = attn_logits.sigmoid()

        pos = gates.flip(-1).cumsum(dim = -1).flip(-1)
        pos = pos.clamp(max = self.max_pos - 1)

        logits_int = einsum('b h n d, p d -> b h n p', query, self.pos_emb)

        if self.soft_onehot:
            diff_pos = einx.subtract('i, j -> i j', pos, self.positions).abs()
            soft_onehot_pos = F.softmax(-diff_pos / self.soft_onehot_temp, dim = -1)
            cope_pos_emb = einsum('b h i j p, b h i p -> b h i j', soft_onehot_pos, logits_int)
        else:
            # interpolate from integer positions
            pos_ceil = pos.ceil().long()
            pos_floor = pos.floor().long()
            logits_ceil = logits_int.gather(-1, pos_ceil)
            logits_floor = logits_int.gather(-1, pos_floor)

            w = pos - pos_floor
            cope_pos_emb = logits_ceil * w + logits_floor * (1 - w)

        return cope_pos_emb

class DynamicPositionBias(Module):
    def __init__(self, dim, *, heads, depth, log_distance = False, norm = False):
        super().__init__()
        assert depth >= 1, 'depth for dynamic position bias MLP must be greater or equal to 1'
        self.log_distance = log_distance

        self.mlp = ModuleList([])

        self.mlp.append(Sequential(
            nn.Linear(1, dim),
            LayerNorm(dim) if norm else None,
            nn.SiLU()
        ))

        for _ in range(depth - 1):
            self.mlp.append(Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim) if norm else None,
                nn.SiLU()
            ))

        self.mlp.append(nn.Linear(dim, heads))

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, i, j):
        n, device = j, self.device

        # get the (n x n) matrix of distances
        seq_arange = arange(j - i, j, device = device)
        context_arange = arange(j, device = device)
        indices = einx.subtract('i, j -> i j', seq_arange, context_arange)
        indices += (j - 1)

        # input to continuous positions MLP
        pos = arange(-j + 1, j, device = device).float()
        pos = rearrange(pos, '... -> ... 1')

        if self.log_distance:
            pos = torch.sign(pos) * torch.log(pos.abs() + 1)  # log of distance is sign(rel_pos) * log(abs(rel_pos) + 1)

        for layer in self.mlp:
            pos = layer(pos)

        # get position biases
        bias = pos[indices]
        bias = rearrange(bias, 'i j h -> h i j')
        return bias

class AlibiPositionalBias(Module):
    def __init__(
        self,
        heads,
        total_heads = None,
        slopes: list[int] | None = None,
        **kwargs
    ):
        super().__init__()
        self.heads = heads
        self.total_heads = default(total_heads, heads)

        slopes = Tensor(default(slopes, self._get_slopes(heads)))
        slopes = rearrange(slopes, 'h -> h 1 1')

        self.register_buffer('slopes', slopes, persistent = False)
        self.register_buffer('bias', None, persistent = False)

    @property
    def device(self):
        return next(self.buffers()).device

    @staticmethod
    def _get_slopes(heads):
        def get_slopes_power_of_2(n):
            start = (2**(-2**-(math.log2(n)-3)))
            ratio = start
            return [start*ratio**i for i in range(n)]

        if math.log2(heads).is_integer():
            return get_slopes_power_of_2(heads)

        closest_power_of_2 = 2 ** math.floor(math.log2(heads))
        return get_slopes_power_of_2(closest_power_of_2) + get_slopes_power_of_2(2 * closest_power_of_2)[0::2][:heads-closest_power_of_2]

    def forward_custom_pos(
        self,
        pos_i: Tensor,
        pos_j: Tensor | None = None
    ):
        h, device = self.total_heads, self.device

        pos_j = default(pos_j, pos_i)
        bias = -einx.subtract('... j, ... i -> ... i j', pos_j, pos_i).abs()

        if bias.ndim == 3:
            bias = rearrange(bias, 'b i j -> b 1 i j')

        bias = bias * self.slopes
        num_heads_unalibied = h - bias.shape[-3]
        bias = pad_at_dim(bias, (0, num_heads_unalibied), dim = -3)

        return bias

    def forward(self, i, j):
        h, device = self.total_heads, self.device

        if exists(self.bias) and self.bias.shape[-1] >= j and self.bias.shape[-2] >= i:
            return self.bias[..., -i:, -j:]

        seq_arange = arange(j - i, j, device = device)
        context_arange = arange(j, device = device)
        bias = -einx.subtract('j, i -> 1 i j', context_arange, seq_arange).abs()

        bias = bias * self.slopes
        num_heads_unalibied = h - bias.shape[-3]
        bias = pad_at_dim(bias, (0, num_heads_unalibied), dim = -3)

        self.register_buffer('bias', bias, persistent = False)
        return self.bias

class DataDependentAlibi(Module):
    """ https://openreview.net/forum?id=q2Lnyegkr8 """

    def __init__(
        self,
        dim,
        heads,
        causal = True,
        bias_init = 5.,
        post_log_scale = 1.,
    ):
        super().__init__()

        self.causal = causal

        linear = nn.Linear(dim, heads * (1 if causal else 2))

        self.to_forget_gates = nn.Sequential(
            linear,
            Rearrange('b n h -> b h n'),
            nn.LogSigmoid()
        )

        nn.init.constant_(linear.bias, bias_init)
        self.post_log_scale = post_log_scale

    def project_gates(self, x):
        return self.to_forget_gates(x) * self.post_log_scale

    def gates_to_bias(self, forget_gates):
        bidirectional = not self.causal

        forget_gates = forget_gates.cumsum(dim = -1)

        if bidirectional:
            forget_gates, forget_gates_reversed = forget_gates.chunk(2, dim = 1)

        forget_gates = einx.subtract('b h i, b h j -> b h i j', forget_gates, forget_gates)

        if bidirectional:
            forget_gates_reversed = einx.subtract('b h j, b h i -> b h i j', forget_gates_reversed, forget_gates_reversed)
            forget_gates = forget_gates.tril() + forget_gates_reversed.triu()

        return forget_gates

    def forward(self, x):
        return self.gates_to_bias(self.project_gates(x))

class PerRowDataDependentAlibi(Module):
    """ same as data dependent alibi from forgetting transformer, but the forgetting gates are also derived by a queries and keys with a small head dimension """

    def __init__(
        self,
        dim,
        heads,
        causal = True,
        dim_head = 8,
        post_log_scale = 1.
    ):
        super().__init__()
        assert causal, 'bidirectional not supported yet'

        self.scale = dim_head ** -0.5

        linear = nn.Linear(dim, heads * dim_head * 2, bias = False)

        self.to_forget_gates = nn.Sequential(
            linear,
            Rearrange('b n (qk h d) -> qk b h n d', qk = 2, d = dim_head)
        )

        self.post_log_scale = post_log_scale

    def project_gates(self, x):
        return self.to_forget_gates(x)

    def gates_to_bias(self, q, k):
        forget_gates = einsum('... i d, ... j d -> ... i j', q, k) * self.scale

        forget_gates = F.logsigmoid(forget_gates) * self.post_log_scale

        # mask out upper triangle + diagonal

        n = size(q, '... [n] d')
        causal_mask = torch.ones((n, n), dtype = torch.bool, device = q.device).triu()

        forget_gates = forget_gates.masked_fill(causal_mask, 0.)

        # reverse cumsum

        forget_gates = forget_gates.flip(dims = (-1,))
        forget_gates = forget_gates.cumsum(dim = -1)
        forget_gates = forget_gates.flip(dims = (-1,))

        return forget_gates

    def forward(self, x):
        q, k = self.project_gates(x)
        return self.gates_to_bias(q, k)

class RelativeProjPositionalBias(Module):
    """
    relative position bias via learned distance basis projection (Inkling model from Thinking Machines, no paper yet)
    """

    def __init__(
        self,
        dim,
        heads,
        num_distance_basis = 16,
        max_dist = 1024
    ):
        super().__init__()
        self.heads = heads
        self.num_distance_basis = num_distance_basis
        self.max_dist = max_dist

        self.to_distance_weights = nn.Sequential(
            nn.Linear(dim, heads * num_distance_basis),
            Rearrange('b n (h d) -> b h n d', h = heads)
        )

        self.distance_bank = nn.Parameter(torch.randn(num_distance_basis, max_dist) * 0.02)

    def curves_to_bias(self, curves, seq_len_k = None):
        b, h, n, _ = shape(curves, 'b h n d')
        device = curves.device
        seq_len_k = default(seq_len_k, n)

        pos_q = torch.arange(n, device = device) + (seq_len_k - n)
        pos_k = torch.arange(seq_len_k, device = device)

        rel_dist = einx.subtract('i, j -> i j', pos_q, pos_k)

        valid_mask = (rel_dist >= 0) & (rel_dist < self.max_dist)
        clamped_dist = rel_dist.clamp(0, self.max_dist - 1)

        bias = curves.gather(-1, repeat(clamped_dist, 'i j -> b h i j', b = b, h = h))
        return bias.masked_fill(~valid_mask, 0.)

    def forward(self, x, seq_len_k = None, weights = None):
        if not exists(weights):
            weights = self.to_distance_weights(x)

        curves = einsum('b h n d, d r -> b h n r', weights, self.distance_bank)
        return self.curves_to_bias(curves, seq_len_k = seq_len_k)

def interleave_axis_freqs(per_axis_inv_freqs: list[Tensor], interleaved: bool) -> tuple[Tensor, Tensor]:
    axis_lengths = tuple(size(freqs, '[f]') for freqs in per_axis_inv_freqs)

    if interleaved:
        axis_freq_pairs = [
            (axis_idx, per_axis_inv_freqs[axis_idx][freq_idx])
            for freq_idx in range(max(axis_lengths))
            for axis_idx, num_freqs in enumerate(axis_lengths)
            if freq_idx < num_freqs
        ]
    else:
        axis_freq_pairs = [
            (axis_idx, per_axis_inv_freqs[axis_idx][freq_idx])
            for axis_idx, num_freqs in enumerate(axis_lengths)
            for freq_idx in range(num_freqs)
        ]

    axis_ids, freqs = zip(*axis_freq_pairs)
    return stack(freqs), torch.tensor(axis_ids, dtype = torch.long)

def build_grid_coords(grid_shape: tuple[int, ...], centered: bool, device: torch.device) -> Tensor:
    axis_coords = [
        arange(axis_len, device = device).float() - ((axis_len - 1) * 0.5 if centered and axis_len > 0 else 0.)
        for axis_len in grid_shape
    ]
    if len(axis_coords) == 1:
        return axis_coords[0]
    return rearrange(stack(torch.meshgrid(*axis_coords, indexing = 'ij'), dim = -1), '... a -> (...) a')

class RotaryEmbedding(Module):
    def __init__(
        self,
        dim,
        use_xpos = False,
        scale_base = 512,
        interpolation_factor = 1.,
        base = 10000,
        base_rescale_factor = 1.,
        num_axes = 1,
        axis_dims: tuple[int, ...] | None = None,
        interleaved = True,
    ):
        super().__init__()
        assert interpolation_factor >= 1.
        self.interpolation_factor = interpolation_factor
        self.dim = dim
        self.interleaved = interleaved

        if exists(axis_dims):
            axis_dims = tuple(int(d) for d in axis_dims)
            num_axes = len(axis_dims)
            assert num_axes >= 1
            assert all(d > 0 and divisible_by(d, 2) for d in axis_dims), 'each axis_dim must be positive and even'
            assert sum(axis_dims) <= dim, f'sum(axis_dims) ({sum(axis_dims)}) exceeds rotary dim ({dim})'
        else:
            assert num_axes >= 1
            if num_axes == 1:
                axis_dims = (dim,)
            else:
                num_pairs = dim // 2
                assert num_pairs >= num_axes, f'rotary dim ({dim}) too small for num_axes ({num_axes})'
                base_pairs, remainder = divmod(num_pairs, num_axes)
                axis_dims = tuple(2 * (base_pairs + int(axis_idx < remainder)) for axis_idx in range(num_axes))

        self.num_axes = num_axes
        self.axis_dims = axis_dims
        self.rot_dim = sum(axis_dims)

        # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
        # has some connection to NTK literature
        # https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/

        if num_axes == 1:
            axis_base = base * (base_rescale_factor ** (dim / (dim - 2))) if dim > 2 else base
            self.register_buffer('inv_freq', 1. / (axis_base ** (arange(0, dim, 2).float() / dim)))
            self.register_buffer('freq_axis_ids', None, persistent = False)
        else:
            assert not use_xpos, 'use_xpos is only supported for 1D RotaryEmbedding (num_axes = 1)'
            per_axis_inv_freqs = [
                1. / ((base * (base_rescale_factor ** (axis_dim / (axis_dim - 2))) if axis_dim > 2 else base) ** (arange(0, axis_dim, 2).float() / axis_dim))
                for axis_dim in axis_dims
            ]
            inv_freq, axis_ids = interleave_axis_freqs(per_axis_inv_freqs, interleaved)
            self.register_buffer('inv_freq', inv_freq)
            self.register_buffer('freq_axis_ids', axis_ids, persistent = False)

        if not use_xpos:
            self.register_buffer('scale', None)
            return

        scale = (arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)

        self.scale_base = scale_base
        self.register_buffer('scale', scale)

    def forward_from_seq_len(self, seq_len):
        assert self.num_axes == 1, f'forward_from_seq_len requires num_axes == 1, got {self.num_axes}'
        device = self.inv_freq.device

        t = arange(seq_len, device = device)
        return self.forward(t)

    def forward_from_grid_shape(self, grid_shape: tuple[int, ...], centered: bool = False):
        assert len(grid_shape) == self.num_axes, f'expected {self.num_axes} grid axes, got {len(grid_shape)}'
        return self.forward(build_grid_coords(grid_shape, centered, self.inv_freq.device))

    @disable_autocast
    def forward(self, t, offset = 0):
        if self.num_axes > 1:
            if is_shape(t, 'n a'):
                t = rearrange(t, 'n a -> 1 n a')
            assert is_shape(t, 'b n a', a = self.num_axes), (
                f'multi-axis RotaryEmbedding (num_axes={self.num_axes}) expects coords of shape (n, {self.num_axes}) or (b, n, {self.num_axes}), got {tuple(t.shape)}'
            )
            coords_per_freq = t[..., self.freq_axis_ids].type_as(self.inv_freq)
            freqs = (coords_per_freq * self.inv_freq) / self.interpolation_factor
            freqs = repeat(freqs, '... d -> ... (d r)', r = 2)
            return freqs, 1.

        if is_shape(t, 'n'):
            t = rearrange(t, 'n -> 1 n')

        freqs = torch.einsum('b i , j -> b i j', t.type_as(self.inv_freq), self.inv_freq) / self.interpolation_factor
        freqs = stack((freqs, freqs), dim = -1)
        freqs = rearrange(freqs, '... d r -> ... (d r)')

        if not exists(self.scale):
            return freqs, 1.

        mid_pos = (t.min() + t.max() + 1) // 2 if t.numel() > 0 else 0
        power = (t - mid_pos) / self.scale_base
        scale = self.scale ** rearrange(power, '... n -> ... n 1')
        scale = stack((scale, scale), dim = -1)
        scale = rearrange(scale, '... d r -> ... (d r)')

        return freqs, scale

def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

@disable_autocast
def apply_rotary_pos_emb(t, freqs, scale = 1, inverse = False):
    rot_dim, seq_len, orig_dtype = freqs.shape[-1], t.shape[-2], t.dtype

    freqs = freqs[..., -seq_len:, :]
    scale = scale[..., -seq_len:, :] if is_tensor(scale) else scale

    if t.ndim == 4:
        if freqs.ndim == 3:
            freqs = rearrange(freqs, 'b n d -> b 1 n d')

        if is_tensor(scale) and scale.ndim == 3:
            scale = rearrange(scale, 'b n d -> b 1 n d')

    # partial rotary embeddings, Wang et al. GPT-J
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]

    cos, sin = freqs.cos() * scale, freqs.sin() * scale
    sin = -sin if inverse else sin

    t = (t * cos) + (rotate_half(t) * sin)
    out = cat((t, t_unrotated), dim = -1)

    return out.type(orig_dtype)

def apply_rotary_pos_emb_inverse(t, freqs, rotate_num_heads = None):
    if not exists(rotate_num_heads) or rotate_num_heads == size(t, 'b [h] n d'):
        return apply_rotary_pos_emb(t, freqs, inverse = True)

    t_rest, t_rot = t[:, :-rotate_num_heads], t[:, -rotate_num_heads:]
    return cat((t_rest, apply_rotary_pos_emb(t_rot, freqs, inverse = True)), dim = 1)

def apply_rotary_to_qk(q, k, rotary_pos_emb, context_rotary_pos_emb = None, prefix_kv = 0):
    q_freqs, q_xpos_scale = unpack_rotary_pair(rotary_pos_emb)
    q = apply_rotary_pos_emb(q, q_freqs, q_xpos_scale)

    kv_freqs, k_xpos_scale = unpack_rotary_pair(default(context_rotary_pos_emb, rotary_pos_emb))
    k_scale = (k_xpos_scale ** -1.) if is_tensor(k_xpos_scale) or k_xpos_scale != 1. else 1.

    if prefix_kv == 0:
        return q, apply_rotary_pos_emb(k, kv_freqs, k_scale)

    k_prefix = slice_left_at_dim(k, prefix_kv, dim = -2)
    k_seq = slice_right_at_dim(k, size(k, '... [n] d') - prefix_kv, dim = -2)
    k = cat((k_prefix, apply_rotary_pos_emb(k_seq, kv_freqs, k_scale)), dim = -2)
    return q, k

class PolarEmbedding(Module):
    """ https://arxiv.org/abs/2509.10534 """

    def __init__(
        self,
        dim,
        heads,
        bias_uniform_init = False,
        base = 10000,
        num_axes = 1,
        axis_dims: tuple[int, ...] | None = None,
        interleaved = True,
    ):
        super().__init__()
        if exists(axis_dims):
            axis_dims = tuple(axis_dims)
            num_axes = len(axis_dims)
            assert num_axes >= 1 and all(d > 0 for d in axis_dims), 'each axis_dim must be positive'
            assert sum(axis_dims) == dim, f'sum(axis_dims) ({sum(axis_dims)}) must equal polar dim ({dim})'
        else:
            assert num_axes >= 1
            if num_axes == 1:
                axis_dims = (dim,)
            else:
                assert dim >= num_axes, f'polar dim ({dim}) too small for num_axes ({num_axes})'
                base_dim, remainder = divmod(dim, num_axes)
                axis_dims = tuple(base_dim + int(axis_idx < remainder) for axis_idx in range(num_axes))

        self.dim = dim
        self.heads = heads
        self.num_axes = num_axes
        self.axis_dims = axis_dims
        self.interleaved = interleaved

        if num_axes == 1:
            self.register_buffer('inv_freq', 1. / (base ** (arange(0, dim).float() / dim)))
            self.register_buffer('freq_axis_ids', None, persistent = False)
        else:
            per_axis_inv_freqs = [1. / (base ** (arange(0, axis_dim).float() / axis_dim)) for axis_dim in axis_dims]
            inv_freq, axis_ids = interleave_axis_freqs(per_axis_inv_freqs, interleaved)
            self.register_buffer('inv_freq', inv_freq)
            self.register_buffer('freq_axis_ids', axis_ids, persistent = False)

        self.learned_bias = nn.Parameter(torch.zeros(heads, 1, dim))

        if bias_uniform_init:
            nn.init.uniform_(self.learned_bias, -2. * math.pi, 0.)

    @property
    def clamped_bias(self):
        return self.learned_bias.clamp(-2. * math.pi, 0.)

    def forward_from_seq_len(self, seq_len):
        assert self.num_axes == 1, f'forward_from_seq_len requires num_axes == 1, got {self.num_axes}'
        return self.forward(arange(seq_len, device = self.inv_freq.device))

    def forward_from_grid_shape(self, grid_shape: tuple[int, ...], centered: bool = False):
        assert len(grid_shape) == self.num_axes, f'expected {self.num_axes} grid axes, got {len(grid_shape)}'
        return self.forward(build_grid_coords(grid_shape, centered, self.inv_freq.device))

    @disable_autocast
    def forward(self, t, offset = 0):
        if self.num_axes > 1:
            if is_shape(t, 'n a'):
                t = rearrange(t, 'n a -> 1 n a')
            assert is_shape(t, 'b n a', a = self.num_axes), (
                f'multi-axis PolarEmbedding (num_axes={self.num_axes}) expects coords of shape (n, {self.num_axes}) or (b, n, {self.num_axes}), got {tuple(t.shape)}'
            )
            coords_per_freq = t[..., self.freq_axis_ids].type_as(self.inv_freq)
            freqs = rearrange(coords_per_freq * self.inv_freq, 'b n d -> b 1 n d')
            return freqs, self.clamped_bias

        if is_shape(t, 'n'):
            t = rearrange(t, 'n -> 1 n')

        freqs = torch.einsum('b i , j -> b i j', t.type_as(self.inv_freq), self.inv_freq)
        freqs = rearrange(freqs, 'b n d -> b 1 n d')

        return freqs, self.clamped_bias

@disable_autocast
def apply_polar_pos_emb(t, freqs = None, bias = None):
    seq_len, orig_dtype = t.shape[-2], t.dtype

    t = F.softplus(t.float())

    if not exists(freqs) and not exists(bias):
        return pad_at_dim(t, (0, t.shape[-1])).type(orig_dtype)

    freqs = freqs[..., -seq_len:, :] if exists(freqs) else 0.

    if is_tensor(freqs) and t.ndim == 4 and freqs.ndim == 3:
        freqs = rearrange(freqs, 'b n d -> b 1 n d')

    if exists(bias):
        bias = rearrange(bias, 'h d -> h 1 d') if bias.ndim == 2 else bias
        freqs = freqs + bias

    out = cat((t * freqs.cos(), t * freqs.sin()), dim = -1)

    return out.type(orig_dtype)

def apply_polar_to_qk(q, k, polar_pos_emb, prefix_kv = 0):
    freqs, bias = unpack_polar_pair(polar_pos_emb)
    q = apply_polar_pos_emb(q, freqs, -bias if exists(bias) else None) # -bias on q for gqa and phase-0 mem_k

    if prefix_kv == 0:
        return q, apply_polar_pos_emb(k, freqs)

    k_prefix = slice_left_at_dim(k, prefix_kv, dim = -2)
    k_seq = slice_right_at_dim(k, size(k, '... [n] d') - prefix_kv, dim = -2)
    k = cat((apply_polar_pos_emb(k_prefix), apply_polar_pos_emb(k_seq, freqs)), dim = -2)
    return q, k

# lora

class LoRALinear(Module):
    """ low-rank linear projection with optional activation in the middle (silu for the HyGA gates), or a bias-less linear when no rank is given """

    def __new__(cls, dim_in, dim_out = None, dim = None, activation = None):
        dim_out = default(dim_out, dim_in)

        if not exists(dim):
            linear = LinearNoBias(dim_in, dim_out)
            init_zero_(linear)
            return linear

        return super().__new__(cls)

    def __init__(
        self,
        dim_in,
        dim_out = None,
        dim = None,
        activation = None
    ):
        super().__init__()
        dim_out = default(dim_out, dim_in)
        assert dim < dim_in or dim < dim_out, f'rank ({dim}) must be less than either input ({dim_in}) or output ({dim_out}) dimension'
        self.down = LinearNoBias(dim_in, dim)
        self.up = LinearNoBias(dim, dim_out)
        init_zero_(self.up)
        self.maybe_activation = activation if exists(activation) else identity

    def forward(self, x):
        return self.up(self.maybe_activation(self.down(x)))

# grouped linear

class GroupedLinear(Module):
    """
    x: (..., groups * dim_in) -> (..., groups * dim_out)
    or with group_dim set (e.g. 0): (groups, ..., dim_in) -> (..., groups * dim_out)

    each group is projected by its own weight.
    """

    def __init__(
        self,
        dim,
        dim_out = None,
        groups = 1,
        bias = True,
        group_dim = None,
        device = None,
        dtype = None
    ):
        super().__init__()
        dim_out = default(dim_out, dim)

        assert groups >= 1, 'groups must be at least 1'
        assert divisible_by(dim, groups), f'dim ({dim}) must be divisible by groups ({groups})'
        assert divisible_by(dim_out, groups), f'dim_out ({dim_out}) must be divisible by groups ({groups})'

        self.in_features = dim
        self.out_features = dim_out
        self.groups = groups
        self.group_dim = group_dim
        self.dim_in_per_group = dim // groups
        self.dim_out_per_group = dim_out // groups

        # one weight matrix per group

        self.weight = nn.Parameter(torch.empty(groups, self.dim_out_per_group, self.dim_in_per_group, device = device, dtype = dtype))
        self.bias = nn.Parameter(torch.empty(dim_out, device = device, dtype = dtype)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        bound = self.dim_in_per_group ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)

        if exists(self.bias):
            nn.init.uniform_(self.bias, -bound, bound)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, groups={self.groups}, bias={exists(self.bias)}'

    def forward(self, x):
        if exists(self.group_dim):
            x = x.movedim(self.group_dim, -2)
        else:
            x = rearrange(x, '... (g i) -> ... g i', g = self.groups)

        shape(x, '... g i', g = self.groups, i = self.dim_in_per_group)

        out = einsum('... g i, g o i -> ... g o', x, self.weight)
        out = rearrange(out, '... g o -> ... (g o)')

        if exists(self.bias):
            out = out + self.bias

        return out

def maybe_grouped_linear(dim_in, dim_out, groups = 1, bias = True, group_dim = None):
    if groups > 1:
        return GroupedLinear(dim_in * groups, dim_out, groups = groups, bias = bias, group_dim = group_dim)

    return nn.Linear(dim_in, dim_out, bias = bias)

# helper modules

class Scale(Module):
    def __init__(self, scale, fn: Module | None = None):
        super().__init__()
        self.scale = scale
        self.fn = fn if exists(fn) else nn.Identity()

    def forward(self, *args, **kwargs):
        out = self.fn(*args, **kwargs)

        if not exists(self.scale) or self.scale == 1.:
            return out

        tensors, inverse = tree_flatten_with_inverse(out)
        first, *rest = tensors

        return inverse([first * self.scale, *rest])

# norms

class LayerNorm(Module):
    def __init__(
        self,
        dim,
        unit_offset = False
    ):
        """
        bias-less layernorm has been shown to be more stable. most newer models have moved towards rmsnorm, also bias-less
        """
        super().__init__()
        self.unit_offset = unit_offset

        self.ln = nn.LayerNorm(dim, elementwise_affine = False)
        self.gamma = nn.Parameter(torch.ones(dim))
        nn.init.constant_(self.gamma, 1. - float(unit_offset))

    def forward(self, x):
        normed = self.ln(x)
        gamma = self.gamma + float(self.unit_offset)
        return normed * gamma

class AdaptiveLayerNorm(Module):
    def __init__(
        self,
        dim,
        dim_condition = None
    ):
        super().__init__()
        dim_condition = default(dim_condition, dim)

        self.ln = nn.LayerNorm(dim, elementwise_affine = False)
        self.to_gamma = LinearNoBias(dim_condition, dim)
        nn.init.zeros_(self.to_gamma.weight)

    def forward(self, x, *, condition):
        if condition.ndim == 2:
            condition = rearrange(condition, 'b d -> b 1 d')

        normed = self.ln(x)
        gamma = self.to_gamma(condition)
        return normed * (gamma + 1.)

class ScaleNorm(Module):
    def __init__(
        self,
        dim,
        unit_offset = False
    ):
        super().__init__()
        self.unit_offset = unit_offset
        self.scale = dim ** 0.5

        self.g = nn.Parameter(torch.zeros(1))
        nn.init.constant_(self.g, 1. - float(unit_offset))

    def forward(self, x):
        gamma = self.g + float(self.unit_offset)
        return F.normalize(x, dim = -1) * self.scale * gamma

class RMSNorm(Module):
    def __init__(
        self,
        dim,
        unit_offset = False
    ):
        super().__init__()
        self.unit_offset = unit_offset
        self.scale = dim ** 0.5

        self.g = nn.Parameter(torch.zeros(dim))
        nn.init.constant_(self.g, 1. - float(unit_offset))

    def forward(self, x):
        gamma = self.g + float(self.unit_offset)
        return F.normalize(x, dim = -1) * self.scale * gamma

class AdaptiveRMSNorm(Module):
    def __init__(
        self,
        dim,
        dim_condition = None
    ):
        super().__init__()
        self.scale = dim ** 0.5
        dim_condition = default(dim_condition, dim)

        self.to_gamma = LinearNoBias(dim_condition, dim)
        nn.init.zeros_(self.to_gamma.weight)

    def forward(self, x, *, condition):
        if condition.ndim == 2:
            condition = rearrange(condition, 'b d -> b 1 d')

        normed = F.normalize(x, dim = -1)
        gamma = self.to_gamma(condition)
        return normed * self.scale * (gamma + 1.)

class SimpleRMSNorm(Module):
    def __init__(
        self,
        dim,
        **kwargs
    ):
        super().__init__()
        self.scale = dim ** 0.5

    def forward(self, x):
        return F.normalize(x, dim = -1) * self.scale

class MultiheadRMSNorm(Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.rmsnorm = SimpleRMSNorm(dim)
        self.gamma = nn.Parameter(torch.zeros(heads, 1, dim))

    def forward(self, x):
        return self.rmsnorm(x) * (self.gamma + 1.)

class DynamicTanh(Module):
    """ https://arxiv.org/abs/2503.10622 """
    def __init__(
        self,
        dim,
        init_alpha = 1.,
        gamma = 1.,
        beta = 0.,
        unit_offset = False
    ):
        super().__init__()
        self.pre_tanh_scale = nn.Parameter(tensor(init_alpha))

        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

        self.pre_tanh_scale_offset = init_alpha if unit_offset else 0.
        self.gamma_offset = float(unit_offset)

        nn.init.constant_(self.pre_tanh_scale, 0 if unit_offset else init_alpha)
        nn.init.constant_(self.gamma, 1. - float(unit_offset))

    def forward(self, x):
        pre_tanh_scale = self.pre_tanh_scale + self.pre_tanh_scale_offset
        gamma = self.gamma + self.gamma_offset
        return (x * pre_tanh_scale).tanh() * gamma + self.beta

class Derf(Module):
    """ https://arxiv.org/abs/2512.10938 """
    def __init__(
        self,
        dim,
        init_alpha = 0.5,
        init_bias = 0.,
        unit_offset = False
    ):
        super().__init__()
        scale_offset = 1. if unit_offset else 0.

        self.alpha = nn.Parameter(tensor(init_alpha) - scale_offset)
        self.s = nn.Parameter(tensor(init_bias))

        self.gamma = nn.Parameter(torch.ones(dim) - scale_offset)
        self.beta = nn.Parameter(torch.zeros(dim))

        self.scale_offset = scale_offset

    def forward(self, x):
        x = x * (self.alpha + self.scale_offset) + self.s
        activated = torch.erf(x)
        return activated * (self.gamma + self.scale_offset) + self.beta

# residual and residual gates

class Residual(Module):
    def __init__(self, dim, scale_residual = False, scale_residual_constant = 1., **kwargs):
        super().__init__()
        self.residual_scale = nn.Parameter(torch.ones(dim)) if scale_residual else None
        self.scale_residual_constant = scale_residual_constant

    def prepare(self, residual):
        return residual, residual, dict()

    def forward(self, x, residual, **kwargs):
        if exists(self.residual_scale):
            residual = residual * self.residual_scale

        if self.scale_residual_constant != 1:
            residual = residual * self.scale_residual_constant

        return x + residual

class GRUGating(Module):
    def __init__(self, dim, scale_residual = False, **kwargs):
        super().__init__()
        self.gru = nn.GRUCell(dim, dim)
        self.residual_scale = nn.Parameter(torch.ones(dim)) if scale_residual else None

    def prepare(self, residual):
        return residual, residual, dict()

    def forward(self, x, residual, **kwargs):
        if exists(self.residual_scale):
            residual = residual * self.residual_scale

        gated_output = self.gru(
            rearrange(x, 'b n d -> (b n) d'),
            rearrange(residual, 'b n d -> (b n) d')
        )

        return gated_output.reshape_as(x)

class OrthogonalResidualUpdate(Module):
    # Oh et al. https://arxiv.org/abs/2505.11881

    def __init__(
        self,
        dim,
        scale_residual = False,
        **kwargs
    ):
        super().__init__()
        self.residual_scale = nn.Parameter(torch.ones(dim)) if scale_residual else None

    def prepare(self, residual):
        return residual, residual, dict()

    def forward(self, x, residual, **kwargs):
        if exists(self.residual_scale):
            residual = residual * self.residual_scale

        orthogonal = orthog_project(x, residual)

        return residual + orthogonal

class MVSplitResidualUpdate(Module):
    # Pengqi Lu https://arxiv.org/abs/2605.06169

    def __init__(
        self,
        dim,
        init_alpha = 0.,
        init_beta = 0.03,
        learned = False,
        causal = False,
        **kwargs
    ):
        super().__init__()
        self.learned = learned
        self.causal = causal

        if learned:
            self.to_alpha = nn.Linear(dim, dim)
            self.to_beta = nn.Linear(dim, dim)

            nn.init.zeros_(self.to_alpha.weight)
            nn.init.constant_(self.to_alpha.bias, init_alpha)

            nn.init.zeros_(self.to_beta.weight)
            nn.init.constant_(self.to_beta.bias, init_beta)
        else:
            self.alpha = nn.Parameter(torch.ones(dim) * init_alpha)
            self.beta = nn.Parameter(torch.ones(dim) * init_beta)

    def prepare(self, residual):
        return residual, residual, dict()

    def seq_mean(self, t, mask = None):
        if not self.causal:
            return masked_mean(t, mask = mask, dim = -2, keepdim = True)

        # causal prefix mean - each token only averages over itself and the past

        mask = default(mask, lambda: torch.ones(t.shape[:-1], device = t.device, dtype = torch.bool))
        mask = rearrange(mask, 'b n -> b n 1')

        return (t * mask).cumsum(dim = -2) / mask.cumsum(dim = -2).clamp(min = 1)

    def forward(self, x, residual, mask = None, **kwargs):
        mean_x = self.seq_mean(x, mask = mask)
        mean_residual = self.seq_mean(residual, mask = mask)

        alpha = self.to_alpha(mean_x) if self.learned else self.alpha
        beta = self.to_beta(mean_x) if self.learned else self.beta

        centered_x = x - mean_x

        return residual + centered_x * beta + (mean_x - mean_residual) * alpha

# attention residual

class AttentionResidual(Module):
    """
    Attention over all preceding hiddens, with the query conditioned on the latest hidden
    through a low-rank residual, so that the pooling stays sensitive to the current state.

    When `heads > 1`, each head attends independently over depth, producing per-head mixes
    routed into downstream grouped linear projections.

    https://arxiv.org/abs/2601.21582
    https://arxiv.org/abs/2603.15031
    https://arxiv.org/abs/2607.27230
    """

    def __init__(
        self,
        dim,
        num_views = 1,
        heads = 1,
        lora_rank = DEFAULT_ATTN_RESIDUAL_LORA_RANK,
        lora_activation = None,
        **kwargs
    ):
        super().__init__()
        self.scale = dim ** -0.5

        assert heads >= 1, 'heads must be at least 1'
        self.heads = heads
        self.multiple_heads = heads > 1

        self.num_views = num_views
        self.multiple_views = num_views > 1

        lora_rank = default(lora_rank, DEFAULT_ATTN_RESIDUAL_LORA_RANK)
        assert lora_rank < dim, f'lora_rank ({lora_rank}) must be less than dim ({dim})'

        self.to_keys = nn.RMSNorm(dim)

        self.to_query = nn.Sequential(
            nn.RMSNorm(dim),
            LoRALinear(dim, dim_out = dim * num_views * heads, dim = lora_rank, activation = lora_activation),
            Rearrange('... (v h d) -> v h ... d', v = num_views, h = heads)
        )

        self.norm = nn.RMSNorm(dim)

    def forward(
        self,
        past_deltas: list[Tensor] | Tensor | None = None,
        *args,
        hiddens: list[Tensor] | Tensor | None = None
    ):
        if exists(hiddens):
            past_deltas = hiddens
        elif len(args) > 0:
            past_deltas = args[0]

        if not is_tensor(past_deltas):
            stacked = torch.stack(list(past_deltas), dim = 0)
        else:
            stacked = past_deltas

        latest = stacked[-1]

        query = rearrange(latest, '... d -> 1 1 ... d')
        query = self.norm(query + self.to_query(latest))
        keys = self.to_keys(stacked)

        logits = einsum('v h b ... d, l b ... d -> v h l b ...', query, keys) * self.scale
        weights = logits.softmax(dim = 2)

        out = einsum('v h l b ..., l b ... d -> v h b ... d', weights, stacked)

        if not self.multiple_heads:
            out = rearrange(out, 'v 1 ... -> v ...')

        if not self.multiple_views:
            out = rearrange(out, '1 ... -> ...')

        return out

# hyper connections

def sinkhorn(t, iters = 20):
    dtype = t.dtype
    t = t.float()

    t = t.softmax(dim = -2)

    for _ in range(iters):
        t = F.normalize(t, p = 1, dim = -1)
        t = F.normalize(t, p = 1, dim = -2)

    return t.to(dtype)

class HyperConnection(Module):
    def __init__(
        self,
        dim,
        *,
        layer_index,
        num_residual_streams,
        num_input_views = 1,
        sinkhorn_iters = 5,
        **kwargs
    ):
        """
        https://arxiv.org/abs/2409.19606
        Appendix J - Algorithm 2, Dynamic only

        https://arxiv.org/abs/2512.24880
        "Manifold constrained" mixing matrices
        """
        super().__init__()

        self.norm = nn.LayerNorm(dim, bias = False)

        self.num_residual_streams = num_residual_streams
        self.layer_index = layer_index

        self.static_beta = nn.Parameter(torch.ones(num_residual_streams))

        init_alpha0 = torch.zeros((num_residual_streams, num_input_views))
        init_alpha0[layer_index % num_residual_streams, :] = 1.

        self.static_alpha = nn.Parameter(cat([init_alpha0, torch.eye(num_residual_streams)], dim = 1))

        self.dynamic_alpha_fn = nn.Parameter(torch.zeros(dim, num_residual_streams + num_input_views))
        self.dynamic_alpha_scale = nn.Parameter(torch.ones(()) * 1e-2)

        self.num_input_views = num_input_views

        self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim))
        self.dynamic_beta_scale = nn.Parameter(torch.ones(()) * 1e-2)

        self.sinkhorn_iters = sinkhorn_iters

    def prepare(self, residuals):
        views = self.num_input_views
        streams = self.num_residual_streams

        residuals = rearrange(residuals, '(b s) n d -> b n s d', s = self.num_residual_streams)

        normed = self.norm(residuals)

        wc_weight = normed @ self.dynamic_alpha_fn
        dynamic_alpha = wc_weight * self.dynamic_alpha_scale
        alpha = dynamic_alpha + self.static_alpha

        alpha_input, alpha_residual = alpha[..., :views], alpha[..., views:]

        alpha_input = alpha_input.sigmoid() # constraint Hpre

        # the sinkhorn knopps constraint for the residual mixing

        alpha_residual = rearrange(alpha_residual, '... (s1 s2) -> ... s1 s2', s2 = streams)
        alpha_residual = sinkhorn(alpha_residual, self.sinkhorn_iters)
        alpha_residual = rearrange(alpha_residual, '... s1 s2 -> ... (s1 s2)')

        alpha = cat((alpha_input, alpha_residual), dim = -1)

        dc_weight = (normed @ self.dynamic_beta_fn).sigmoid() * 2
        dynamic_beta = dc_weight * self.dynamic_beta_scale
        beta = dynamic_beta + self.static_beta

        beta = beta.sigmoid() * 2 # constraint Hpost

        # width connection

        mix_h = einsum('... s t, ... s d -> ... t d', alpha, residuals)

        if views == 1:
            branch_input, residuals = mix_h[..., 0, :], mix_h[..., 1:, :]
        else:
            branch_input, residuals = mix_h[..., :views, :], mix_h[..., views:, :]
            branch_input = rearrange(branch_input, '... v d -> v ... d')

        return branch_input, residuals, dict(beta = beta)

    def forward(self, x, residuals, *, beta, **kwargs):
        residuals = einsum('b n d, b n s -> b n s d', x, beta) + residuals
        return rearrange(residuals, 'b n s d -> (b s) n d')

# gated multi residual

class GatedMultiResidual(Module):
    def __init__(
        self,
        dim,
        *,
        layer_index,
        num_residual_streams,
        num_input_views = 1,
        read_gate_rank = None,
        **kwargs
    ):
        """
        https://qwen.ai/blog?id=qwen3.8-flash-next

        Gated residual - elementwise low rank read gate over the residual streams, per stream scalar write gate
        """
        super().__init__()

        self.num_residual_streams = num_residual_streams
        self.num_input_views = num_input_views

        assert exists(read_gate_rank), 'read_gate_rank must be provided for the gated multi residual'

        # normalization and per stream elementwise gain

        self.read_norm = nn.RMSNorm(dim, elementwise_affine = False)
        self.read_gain = nn.Parameter(torch.ones(num_residual_streams, dim))

        # static read gate - identity anchored on the layer's own stream

        static_read_logit = torch.zeros(num_input_views, num_residual_streams, dim)
        static_read_logit[:, layer_index % num_residual_streams] = 1.

        self.static_read_logit = nn.Parameter(static_read_logit)

        # static write gate - identity at init (sigmoid of zero times two is one)

        self.static_write_logit = nn.Parameter(torch.zeros(num_residual_streams))

        # shared low rank bottleneck for the read and write gates, zero initialized so both start at their static values

        self.to_bottleneck = LinearNoBias(dim * num_residual_streams, read_gate_rank)
        self.to_read_gate = LinearNoBias(read_gate_rank, dim * num_residual_streams * num_input_views)
        self.to_write_gate = LinearNoBias(read_gate_rank, num_residual_streams)

        init_zero_(self.to_read_gate)
        init_zero_(self.to_write_gate)

        self.dynamic_gate_scale = nn.Parameter(torch.ones(()) * 1e-2)

    def prepare(self, residuals):
        streams = self.num_residual_streams
        views = self.num_input_views

        residuals = rearrange(residuals, '(b s) n d -> b n s d', s = streams)

        normed = self.read_norm(residuals) * self.read_gain
        flat = rearrange(normed, 'b n s d -> b n (s d)') / streams

        # shared low rank bottleneck for the read and write gates

        dynamic = F.silu(self.to_bottleneck(flat)) * self.dynamic_gate_scale

        # read gate - elementwise, static + dynamic

        read_gate = self.to_read_gate(dynamic) + rearrange(self.static_read_logit, 'v s d -> 1 1 (v s d)')
        read_gate = rearrange(read_gate.sigmoid(), 'b n (v s d) -> v b n s d', v = views, s = streams)

        branch_input = reduce(read_gate * normed, 'v b n s d -> v b n d', 'sum') / streams
        branch_input = branch_input[0] if views == 1 else branch_input

        # write gate - per stream scalar, static + dynamic

        beta = (self.to_write_gate(dynamic) + self.static_write_logit).sigmoid() * 2

        return branch_input, residuals, dict(beta = beta)

    def forward(self, x, residuals, *, beta, **kwargs):
        residuals = einsum('b n d, b n s -> b n s d', x, beta) + residuals
        return rearrange(residuals, 'b n s d -> (b s) n d')

# LIMe - layer integrated memory (dynamic version)

class DynamicLIMe(Module):
    def __init__(
        self,
        dim,
        num_layers,
        num_views = 1,
        norm = True,
        use_softmax = True
    ):
        super().__init__()
        self.num_layers = num_layers
        self.multiple_views = num_views > 1

        self.to_weights = Sequential(
            RMSNorm(dim) if norm else None,
            nn.Linear(dim, num_views * num_layers),
            Rearrange('... (views layers) -> views ... layers', views = num_views),
            nn.Softmax(dim = -1) if use_softmax else nn.ReLU()
        )

    def forward(
        self,
        x,
        hiddens
    ):

        if not is_tensor(hiddens):
            hiddens = stack(hiddens)

        assert hiddens.shape[0] == self.num_layers, f'expected hiddens to have {self.num_layers} layers but received {tuple(hiddens.shape)} instead (first dimension must be layers)'

        weights = self.to_weights(x)

        out = einsum('l b n d, v b n l -> v b n d', hiddens, weights)

        if self.multiple_views:
            return out

        return rearrange(out, '1 ... -> ...')

# token shifting

def shift(t, amount, mask = None):
    if amount == 0:
        return t

    amount = min(amount, t.shape[1])

    if exists(mask):
        t = t.masked_fill(~mask[..., None], 0.)

    return pad_at_dim(t, (amount, -amount), dim = - 2, value = 0.)

class ShiftTokens(Module):
    def __init__(self, shifts, fn):
        super().__init__()
        self.fn = fn
        self.shifts = tuple(shifts)

    def forward(self, x, **kwargs):
        mask = kwargs.get('mask', None)
        shifts = self.shifts
        segments = len(shifts)
        feats_per_shift = x.shape[-1] // segments
        splitted = x.split(feats_per_shift, dim = -1)
        segments_to_shift, rest = splitted[:segments], splitted[segments:]
        segments_to_shift = [shift(*args, mask = mask) for args in zip(segments_to_shift, shifts)]
        x = cat((*segments_to_shift, *rest), dim = -1)
        return self.fn(x, **kwargs)

class FoldAxially(Module):
    def __init__(
        self,
        axial_dim,
        fn: Module
    ):
        super().__init__()
        self.fn = fn
        self.axial_dim = axial_dim # will fold the sequence as rearrange("b (n axial_dim) ... -> (b axial_dim) n ...")

    def forward(
        self,
        x,
        *args,
        **kwargs
    ):
        if self.axial_dim == 1:
            return self.fn(x, *args, **kwargs)

        seq_len, axial_dim = x.shape[1], self.axial_dim

        next_multiple = math.ceil(seq_len / axial_dim) * axial_dim
        x = pad_at_dim(x, (0, next_multiple - seq_len), dim = 1)

        x = rearrange(x, 'b (n axial_dim) ... -> (b axial_dim) n ...', axial_dim = axial_dim)

        out = self.fn(x, *args, **kwargs)

        (out, *rest_out), tree_spec = tree_flatten(out)

        out = rearrange(out, '(b axial_dim) n ... -> b (n axial_dim) ...', axial_dim = axial_dim)

        out = out[:, :seq_len]
        out = tree_unflatten((out, *rest_out), tree_spec)

        return out

# post branch operator

class LayerScale(Module):
    def __init__(
        self,
        fn: Module,
        dim,
        init_value = 0.,
        unit_offset = False
    ):
        super().__init__()
        self.unit_offset = unit_offset

        self.fn = fn
        self.gamma = nn.Parameter(torch.zeros(dim))
        nn.init.constant_(self.gamma, init_value - float(unit_offset))

    def forward(self, x, **kwargs):
        out = self.fn(x, **kwargs)

        gamma = self.gamma + float(self.unit_offset)

        if isinstance(out, Tensor):
            return out * gamma

        out, *rest = out
        return out * gamma, *rest

class AdaptiveLayerScale(Module):
    def __init__(
        self,
        fn: Module,
        dim,
        dim_condition = None,
        init_bias_value = -2.
    ):
        super().__init__()
        self.fn = fn

        dim_condition = default(dim_condition, dim)
        self.to_gamma = nn.Linear(dim_condition, dim)

        nn.init.zeros_(self.to_gamma.weight)
        nn.init.constant_(self.to_gamma.bias, init_bias_value)

    def forward(self, x, *, condition, **kwargs):
        if condition.ndim == 2:
            condition = rearrange(condition, 'b d -> b 1 d')

        out = self.fn(x, **kwargs)
        gamma = self.to_gamma(condition).sigmoid()

        if isinstance(out, Tensor):
            return out * gamma

        out, *rest = out
        return out * gamma, *rest

# skip connection combining

class ConcatCombine(Module):
    def __init__(self, dim, prev_layer_ind):
        super().__init__()
        self.prev_layer_ind = prev_layer_ind
        self.combine = LinearNoBias(dim * 2, dim)

    def forward(self, x, prev_layers: list[Tensor]):
        skip = prev_layers[self.prev_layer_ind]
        concatted_skip = cat((skip, x), dim = -1)
        return self.combine(concatted_skip)

# feedforward

class GLU(Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        activation: Callable,
        mult_bias = False,
        softclamp = False,
        gate_softclamp_value = 4.,
        up_softclamp_value = 25.,
        bias = True,
        fused: bool | FusedBackend = True,
    ):
        super().__init__()

        self.fused_backend, self.fused_act_id = resolve_fused_config(fused, activation, ReluSquared)

        # forward the gate soft clamping to the specialized gelu / swish

        if softclamp:
            assert isinstance(activation, (nn.GELU, nn.SiLU)), 'soft clamping of the glu gate is only supported for the gelu and swish activations'

            softclamped = softclamp_gelu if isinstance(activation, nn.GELU) else softclamp_silu
            activation = partial(softclamped, value = gate_softclamp_value)

        self.act = activation
        self.gate_softclamp_value = gate_softclamp_value if softclamp else None
        self.up_softclamp_value = up_softclamp_value if softclamp else None
        self.proj = nn.Linear(dim_in, dim_out * 2, bias = bias)
        self.mult_bias = nn.Parameter(torch.ones(dim_out)) if mult_bias else 1.

    def forward(
        self,
        x,
        scale_offset = None,
        dropout_p: float = 0.
    ):
        eff_dropout_p = dropout_p if (self.training and dropout_p > 0.) else 0.

        if should_try_fused_feedforward(x, self.fused_backend, self.fused_act_id):
            out, proj = try_fused_proj_act(
                self.proj, x,
                scale_offset = scale_offset,
                glu = True,
                mult_bias = self.mult_bias if is_tensor(self.mult_bias) else None,
                act_id = self.fused_act_id,
                up_softclamp = float(default(self.up_softclamp_value, 0.)),
                gate_softclamp = float(default(self.gate_softclamp_value, 0.)),
                dropout_p = eff_dropout_p,
                backend = self.fused_backend,
            )
            if exists(out):
                return out
        else:
            proj = self.proj(x)
            if exists(scale_offset):
                proj = apply_scale_offset(proj, *scale_offset)

        up, gate = proj.chunk(2, dim = -1)

        if exists(self.up_softclamp_value):
            up = softclamp(up, self.up_softclamp_value)

        out = up * self.act(gate) * self.mult_bias
        return F.dropout(out, p = eff_dropout_p, training = True) if eff_dropout_p > 0. else out

class LinearAct(nn.Sequential):
    def __init__(
        self,
        dim_in,
        dim_out,
        activation: Callable,
        bias = True,
        softclamp_value = None,
        fused: bool | FusedBackend = True,
    ):
        mods = [nn.Linear(dim_in, dim_out, bias = bias)]

        if exists(softclamp_value):
            mods.append(Lambda(partial(softclamp, value = softclamp_value)))

        mods.append(activation)
        super().__init__(*mods)

        self.softclamp_value = softclamp_value
        self.fused_backend, self.fused_act_id = resolve_fused_config(fused, activation, ReluSquared)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return nn.Sequential(*list(self.children())[idx])
        return super().__getitem__(idx)

    def forward(
        self,
        x,
        scale_offset = None,
        dropout_p: float = 0.
    ):
        eff_dropout_p = dropout_p if (self.training and dropout_p > 0.) else 0.
        linear, *acts = self.children()

        if (
            should_try_fused_feedforward(x, self.fused_backend, self.fused_act_id)
            and not any(has_module_hooks(m) for m in acts)
        ):
            out, proj = try_fused_proj_act(
                linear, x,
                scale_offset = scale_offset,
                glu = False,
                act_id = self.fused_act_id,
                softclamp_value = float(default(self.softclamp_value, 0.)),
                dropout_p = eff_dropout_p,
                backend = self.fused_backend,
            )
            if exists(out):
                return out
        else:
            proj = linear(x)
            if exists(scale_offset):
                proj = apply_scale_offset(proj, *scale_offset)

        for act in acts:
            proj = act(proj)

        return F.dropout(proj, p = eff_dropout_p, training = True) if eff_dropout_p > 0. else proj

class FeedForward(Module):
    def __init__(
        self,
        dim,
        dim_out = None,
        mult = 4,
        glu = False,
        glu_mult_bias = False,
        swish = False,
        relu_squared = False,
        solu = False,
        custom_activation = None,
        post_act_ln = False,
        dropout = 0.,
        sublayer_dropout = 0.,
        no_bias = False,
        zero_init_output = False,
        output_proj_depth = None,
        softclamp_value = None,
        glu_softclamp = False,            # soft clamps the linear factor of the glu branches, as in situ-glu
        glu_gate_softclamp_value = 4.,    # b_g
        glu_up_softclamp_value = 25.,     # b_u
        fused: bool | FusedBackend = True,
    ):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        self.dim = dim
        self.dim_out = dim_out

        assert at_most_one_of(relu_squared, solu)

        if exists(custom_activation):
            activation = deepcopy(custom_activation)
        elif relu_squared:
            activation = ReluSquared()
        elif solu:
            activation = SoLU(inner_dim)
        elif swish:
            activation = nn.SiLU()
        else:
            activation = nn.GELU()

        if glu:
            proj_in = GLU(
                dim,
                inner_dim,
                activation,
                mult_bias = glu_mult_bias,
                softclamp = glu_softclamp,
                gate_softclamp_value = glu_gate_softclamp_value,
                up_softclamp_value = glu_up_softclamp_value,
                fused = fused,
            )
        else:
            proj_in = LinearAct(
                dim,
                inner_dim,
                activation,
                bias = not no_bias,
                softclamp_value = softclamp_value,
                fused = fused,
            )

        proj_out = nn.Linear(inner_dim, dim_out, bias = not no_bias)

        self.ff = Sequential(
            proj_in,
            LayerNorm(inner_dim) if post_act_ln else None,
            nn.Dropout(dropout),
            proj_out,
            nn.Dropout(sublayer_dropout) if sublayer_dropout > 0. else None
        )

        # init last linear layer to 0

        if zero_init_output:
            init_zero_(proj_out)
        elif exists(output_proj_depth):
            init_depth_scaled_(proj_out, output_proj_depth)

    def muon_parameters(self):
        weights = []

        for m in self.modules():
            if not isinstance(m, nn.Linear):
                continue

            weights.append(m.weight)

        return weights

    def forward(
        self,
        x,
        deep_embed = None,
        cond_scale_offset = None,
        mask = None # only used by token shifting, so padding is not shifted into the sequence
    ):
        out = try_fused_ff_forward(
            self.ff, x,
            training = self.training,
            cond_scale_offset = cond_scale_offset,
        )

        if not exists(out):
            if exists(cond_scale_offset):
                proj_in, rest_ff = self.ff[0], self.ff[1:]
                out = rest_ff(proj_in(x, scale_offset = cond_scale_offset))
            else:
                out = self.ff(x)

        if exists(deep_embed):
            out = out * deep_embed

        return out

# attention. it is all we need

@dataclass
class AttentionProjectionState:
    x: Tensor | None = None
    orig_q_input: Tensor | None = None
    q_input: Tensor | None = None
    k_input: Tensor | None = None
    orig_values: Tensor | None = None
    self_values: Tensor | None = None
    mem_packed_shape: list | None = None
    cached_kv: tuple | None = None

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head = DEFAULT_DIM_HEAD,
        dim_context = None,
        heads = 8,
        causal = False,
        flash = False,
        flash_fn: Callable | None = None,
        pre_talking_heads = False,
        post_talking_heads = False,
        pre_scale_post_talking_heads = False,
        head_scale = False,
        sparse_topk = None,
        sparse_topk_straight_through = False,
        num_mem_kv = 0,
        dropout = 0.,
        sublayer_dropout = 0.,
        on_attn = False,
        gate_value_heads = False,
        swiglu_values = False,
        gate_values = False,
        gate_values_rank = None,            # bottleneck dim for low-rank input gate (x); None = bias-less linear
        gate_values_headwise = False,       # per-head input gate (x); one gate logit per head, broadcasting over the head dimension
        output_gate = False,                # hybrid gated attention - https://arxiv.org/abs/2608.11805v1
        output_gate_rank = None,            # bottleneck dim for low-rank output gate (h); None = bias-less linear
        output_gate_headwise = False,       # per-head output gate (h); one gate logit per head, broadcasting over the head dimension
        low_rank_silu_gates = True,         # siLU activation in the middle of the low-rank x and h gates, as in HyGA
        zero_init_output = False,
        output_proj_depth = None,
        hard = False,
        max_attend_past = None,
        rel_pos_emb_max_past: int | None = None,
        qk_norm = False,
        qk_norm_groups = 1,
        qk_norm_scale = 10,
        qk_norm_dim_scale = False,
        qk_rmsnorm = False,
        k_rmsnorm = False,
        value_rmsnorm = False,      # used in alphagenome and bytedance's GR3 for further stability
        silu_values = False,        # https://arxiv.org/abs/2611.02145
        value_activation: Callable | Module | None = None,
        l2_distance = False,
        l2_distance_antipodal = False,
        hyperbolic = False,                         # https://arxiv.org/abs/2610.20009 (Minkowski / Lorentz hyperboloid)
        hyperbolic_geodesic = False,                # geodesic distance -d_H(q, k; c) on H^d_c
        hyperbolic_antipodal = False,               # antipodal geodesic d_H(q, k^-) - d_H(q, k) on H^d_c
        hyperbolic_curvature = None,
        hyperbolic_learned_curvature = False,
        learned_distance = False,                   # learned MLP(q - k) subtraction attention (Zhao, Jia & Koltun, CVPR 2020 - https://arxiv.org/abs/2004.13621)
        learned_distance_expansion = 2.,
        learned_distance_depth = 2,
        learned_distance_hidden_dim = None,
        learned_distance_hidden_dims = None,
        learned_distance_activation = 'silu',
        learned_distance_bias = True,
        learned_distance_final_bias = False,
        learned_distance_per_head = True,
        learned_distance_negate = False,
        learned_distance_mlp: Module | None = None,
        lucid = False,                              # https://arxiv.org/abs/2602.10410
        lucid_beta = False,                         # DeltaNet-style per-token per-kv-head beta in (0, 2)
        lucid_chunk_size: int | None = None,        # optional block-diagonal chunk size for O(N C d) preconditioning
        lucid_eps = 1e-6,
        lucid_kernel_fn: Callable | None = None,    # swap key-key similarity kernel in LUCID preconditioner
        lucid_key_norm_fn: Callable | None = None,  # swap key normalization in LUCID preconditioner
        value_preconditioner: Callable | Module | None = None, # custom (k, v) -> y value preconditioner
        sigmoid = False,
        gumbel_softmax = False,
        gumbel_softmax_temp = 1.,
        gumbel_softmax_hard = True,
        selective = False,
        cog_signed = False,
        custom_attn_fn: Callable | None = None,
        custom_attend: Module | None = None,
        hybrid_module: Module | None = None,
        hybrid_mask_kwarg: str | None = None,
        hybrid_fold_axial_dim: int | None = None,
        hybrid_learned_mix = False,
        one_kv_head = False,
        kv_heads = None,
        value_dim_head = None,
        dim_out = None,
        add_zero_kv = False,         # same as add_zero_attn in pytorch
        head_learned_sink = False,   # gpt-oss style learned per-head sink
        # scaled sink attention - https://openreview.net/forum?id=a5yCiLOjGB
        head_learned_sink_input_dependent = False,   # per-token sink logit from hidden state
        head_learned_sink_add_gain = False,          # add back the gain on surviving attention
        head_learned_sink_reference_mass = 0.2,      # surviving mass at which gain = 1
        rotate_num_heads = None,
        qkvo_rope = False,           # rotate values forward, then inverse rotate output (RoPER)
        data_dependent_alibi = False,
        data_dependent_alibi_per_row = False,
        data_dependent_alibi_per_row_dim_head = 8,
        data_dependent_alibi_kwargs: dict = dict(),
        use_rel_proj_pos_bias = False,
        rel_proj_num_distance_basis = 16,
        rel_proj_max_dist = 1024,
        use_cope = False,
        cope_max_pos = 16,
        cope_soft_onehot_pos = False,
        cope_talking_heads = False,
        softclamp_logits = False,
        logit_softclamp_value = 50.,
        learned_value_residual_mix = False,
        orthog_projected_values = False,              # https://openreview.net/forum?id=Ard2QzPAUK
        orthog_projected_values_per_head = False,
        orthog_projected_values_learned_gate = False, # https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html
        laser = False,                                # https://arxiv.org/abs/2411.03493v1
        laser_softclamp_value = 15.,
        qkv_receive_diff_residuals = False,
        res_heads = 1,
        kv_res_heads = None,
        project_out = None,
        use_latent_q = False,
        dim_latent_q = None,
        use_latent_kv = False,
        dim_latent_kv = None,
        latent_rope_subheads = None,
        onnxable = False,
        inverted_attention = False,
        attend_sdp_kwargs: dict = dict(
            enable_flash = True,
            enable_math = True,
            enable_mem_efficient = True
        ),
        flash_pack_seq = False,
    ):
        super().__init__()
        dim_kv = default(dim_context, dim)

        self.dim = dim
        self.dim_context = dim_context
        self.dim_kv = dim_kv
        self.dim_head = dim_head

        # scaled sink attention variants

        assert not (head_learned_sink_input_dependent and not head_learned_sink)
        assert not (head_learned_sink_add_gain and not head_learned_sink)
        assert not (head_learned_sink_input_dependent and flash and flash_pack_seq and not exists(flash_fn)), 'head_learned_sink_input_dependent is not compatible with flash_pack_seq'
        assert not (head_learned_sink_input_dependent and inverted_attention)
        assert not (head_learned_sink_input_dependent and (sigmoid or hard or exists(sparse_topk) or gumbel_softmax or exists(custom_attn_fn)))

        self.sink_gain = None
        if head_learned_sink_add_gain:
            assert 0. < head_learned_sink_reference_mass <= 1.
            self.sink_gain = 1. / head_learned_sink_reference_mass

        self.to_sink = init_zero_(LinearNoBias(dim, heads)) if head_learned_sink_input_dependent else None

        self.scale = (2. ** -0.5) if l2_distance_antipodal else (dim_head ** -0.5)

        self.heads = heads
        self.causal = causal
        self.max_attend_past = max_attend_past
        self.rel_pos_emb_max_past = rel_pos_emb_max_past

        if exists(rel_pos_emb_max_past):
            assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
                f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
            )
            assert causal, 'rel_pos_emb_max_past requires causal = True'
            assert flash or exists(flash_fn), 'rel_pos_emb_max_past requires flash = True (fused MPS or Triton backend)'
            assert not any((
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
                qkvo_rope, lucid, exists(value_preconditioner), learned_distance, exists(learned_distance_mlp),
                flash_pack_seq, exists(custom_attn_fn), sigmoid, hard, exists(sparse_topk), gumbel_softmax,
                selective, inverted_attention, use_cope
            )), 'rel_pos_emb_max_past is only compatible with fused MPS/Triton flash attention'
            assert not exists(rotate_num_heads) or rotate_num_heads == heads, 'rel_pos_emb_max_past is not supported with partial_rotate_heads'

        assert not (exists(kv_heads) and one_kv_head), 'either attn_one_kv_head is set to True (in which case kv_heads is set to 1), or attn_kv_heads is set, but not both'

        value_dim_head = default(value_dim_head, dim_head)
        kv_heads = default(kv_heads, heads)

        self.value_dim_head = value_dim_head

        kv_heads = 1 if one_kv_head else kv_heads
        assert divisible_by(heads, kv_heads)

        self.kv_heads = kv_heads
        self.groups = heads // kv_heads

        q_dim = dim_head * heads
        k_dim = dim_head * kv_heads
        v_dim = value_dim_head * kv_heads
        out_dim = value_dim_head * heads

        # determine input dimensions to qkv based on whether intermediate latent q and kv are being used
        # for eventually supporting multi-latent attention (MLA)

        self.to_latent_q = None
        self.to_latent_kv = None
        self.to_rotateable_k = None # for their "decoupled rope", subheads of keys that comes directly from base sequence (does not go through latents)

        dim_q_input = dim
        dim_kv_input = dim_kv

        if use_latent_q:
            assert exists(dim_latent_q)
            self.to_latent_q = LinearNoBias(dim, dim_latent_q)
            dim_q_input = dim_latent_q

        if use_latent_kv:
            assert exists(dim_latent_kv)
            self.to_latent_kv = LinearNoBias(dim, dim_latent_kv)
            dim_kv_input = dim_latent_kv

        assert res_heads >= 1 and divisible_by(heads, res_heads), f'heads ({heads}) must be divisible by res_heads ({res_heads})'
        kv_res_heads = default(kv_res_heads, 1 if exists(dim_context) else math.gcd(kv_heads, res_heads))
        assert kv_res_heads >= 1 and divisible_by(kv_heads, kv_res_heads) and divisible_by(res_heads, kv_res_heads), f'kv_res_heads ({kv_res_heads}) must divide both kv_heads ({kv_heads}) and res_heads ({res_heads})'

        self.res_heads = res_heads
        self.kv_res_heads = kv_res_heads
        self.has_res_heads = res_heads > 1

        self.reduce_q_res_heads = Reduce('g b n d -> b n d', 'mean') if self.has_res_heads else Identity()

        self.reduce_kv_res_heads = Identity()
        if kv_res_heads < res_heads:
            self.reduce_kv_res_heads = Reduce('g b n d -> b n d', 'mean') if kv_res_heads == 1 else Reduce('(g r) b n d -> g b n d', 'mean', g = kv_res_heads)

        if exists(latent_rope_subheads):
            assert not self.has_res_heads, 'latent_rope_subheads is not compatible with multi-head attention residuals'
            assert not exists(rotate_num_heads), '`rotate_num_heads` cannot be set when multi-latent attention is being used'
            rotate_num_heads = latent_rope_subheads

            k_dim = dim_head * (kv_heads - latent_rope_subheads)

            self.to_rotateable_k = LinearNoBias(dim, dim_head * latent_rope_subheads)
            self.split_rotateable_k_heads = Rearrange('b n (h d) -> b h n d', h = latent_rope_subheads)

        self.use_latent_q = use_latent_q
        self.use_latent_kv = use_latent_kv

        # query key projection

        self.to_q = maybe_grouped_linear(dim_q_input, q_dim, groups = res_heads, bias = False, group_dim = 0)
        self.to_k = maybe_grouped_linear(dim_kv_input, k_dim, groups = kv_res_heads, bias = False, group_dim = 0)
        self.to_v = maybe_grouped_linear(dim_kv_input, v_dim, groups = kv_res_heads, bias = False, group_dim = 0)

        # split and merge of attention heads

        self.split_q_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.split_k_heads = Rearrange('b n (h d) -> b h n d', d = dim_head)
        self.split_v_heads = Rearrange('b n (h d) -> b h n d', d = value_dim_head)

        self.merge_heads = Rearrange('b h n d -> b n (h d)')
        self.to_head_space = Rearrange('b n h -> b h n 1')

        # whether qkv receives different residual stream combinations from hyper connections or lime

        self.qkv_receive_diff_residuals = qkv_receive_diff_residuals

        # enhancing gradients to attention through exponentiated values

        self.laser = laser
        self.laser_softclamp_value = laser_softclamp_value

        # hybrid gated attention (HyGA) - https://arxiv.org/abs/2608.11805v1
        # x gate (input gate) and h gate (output gate) fused additively into the shared gate logits
        # each gate projects to one logit per head (b n h) when headwise, or per dimension (b n (h d)) otherwise

        self.gate_values_headwise = gate_values_headwise
        self.output_gate_headwise = output_gate_headwise

        assert not (gate_values_headwise and exists(gate_values_rank)), 'gate_values_rank cannot be set when gate_values_headwise is enabled - the headwise gate projects to heads directly'
        assert not (output_gate_headwise and exists(output_gate_rank)), 'output_gate_rank cannot be set when output_gate_headwise is enabled - the headwise gate projects to heads directly'

        self.to_v_gate_activation = F.silu if swiglu_values else F.sigmoid

        gate_activation = F.silu if low_rank_silu_gates else None

        v_gate_dim = heads if gate_values_headwise else out_dim

        self.to_v_gate = None
        if gate_values:
            if not exists(gate_values_rank):
                self.to_v_gate = init_zero_(maybe_grouped_linear(dim, v_gate_dim, groups = res_heads, bias = False, group_dim = 0))
            else:
                self.to_v_gate = LoRALinear(dim, v_gate_dim, dim = gate_values_rank, activation = gate_activation)
                if self.has_res_heads:
                    self.to_v_gate = Sequential(self.reduce_q_res_heads, self.to_v_gate)
        self.to_output_gate = LoRALinear(out_dim, heads if output_gate_headwise else out_dim, dim = output_gate_rank, activation = gate_activation) if output_gate else None

        self.to_v_gate_head_space = self.to_head_space if gate_values_headwise else self.split_q_heads
        self.to_output_gate_head_space = self.to_head_space if output_gate_headwise else self.split_q_heads

        # add per head gating of the output values, from 'Attend to nothing' paper

        self.to_v_head_gate = init_zero_(maybe_grouped_linear(dim, heads, groups = res_heads, group_dim = 0), bias = 10.) if gate_value_heads else None

        # cosine sim attention

        self.qk_norm = qk_norm
        self.qk_norm_groups = qk_norm_groups

        # whether to use the rmsnorm (equivalent to cosine sim attention when scale is equal to 1) - https://arxiv.org/abs/2302.05442

        self.qk_norm_dim_scale = qk_norm_dim_scale

        self.qk_norm_q_scale = self.qk_norm_k_scale = 1

        if qk_norm and qk_norm_dim_scale:
            init_scale = dim_head ** 0.25
            self.qk_norm_q_scale = nn.Parameter(torch.ones(heads, 1, dim_head) * init_scale)
            self.qk_norm_k_scale = nn.Parameter(torch.ones(kv_heads, 1, dim_head) * init_scale)
            qk_norm_scale = self.scale

        self.qk_norm_scale = qk_norm_scale

        assert (not qk_norm) or divisible_by(dim_head, qk_norm_groups), 'dimension per attention head must be divisible by the qk norm groups'
        assert not (qk_norm and (dim_head // qk_norm_groups) <= 2), 'the group dimension may be too small (2 was too small in my tests, but 4 still works, surprisingly)'

        # qk rmsnorm

        assert not (qk_rmsnorm and k_rmsnorm), 'qk_rmsnorm and k_rmsnorm cannot both be set to True'

        self.q_rmsnorm = MultiheadRMSNorm(dim_head, heads = heads) if qk_rmsnorm else None
        self.k_rmsnorm = MultiheadRMSNorm(dim_head, heads = kv_heads) if (qk_rmsnorm or k_rmsnorm) else None

        # value rmsnorm - values have their own head dimension and the key / value heads

        self.value_rmsnorm = MultiheadRMSNorm(value_dim_head, heads = kv_heads) if value_rmsnorm else None

        assert not (silu_values and exists(value_activation))
        value_activation = nn.SiLU() if silu_values else value_activation
        self.value_activation = deepcopy(value_activation) if isinstance(value_activation, Module) else value_activation

        # contextual positional encoding
        # https://arxiv.org/html/2405.18719v2

        cope = None

        if use_cope:
            assert causal, 'CoPE was designed for causal attention'
            assert not flash, 'CoPE is not flash attention compatible'

            cope = CoPE(
                dim = dim_head,
                heads = heads,
                max_pos = cope_max_pos,
                talking_heads = cope_talking_heads,
                soft_onehot = cope_soft_onehot_pos
            )

        # data dependent alibi
        # https://openreview.net/forum?id=q2Lnyegkr8

        self.data_dependent_alibi = None

        if data_dependent_alibi:

            dda_klass = DataDependentAlibi if not data_dependent_alibi_per_row else PerRowDataDependentAlibi
            dda_kwargs = dict(dim = dim, heads = heads, causal = causal)

            if data_dependent_alibi_per_row:
                dda_kwargs.update(dim_head = data_dependent_alibi_per_row_dim_head)

            self.data_dependent_alibi = dda_klass(**dda_kwargs, **data_dependent_alibi_kwargs)

        # relative projection positional bias (Inkling)

        self.rel_proj_pos_bias = None

        if use_rel_proj_pos_bias:
            self.rel_proj_pos_bias = RelativeProjPositionalBias(
                dim = dim_q_input,
                heads = heads,
                num_distance_basis = rel_proj_num_distance_basis,
                max_dist = rel_proj_max_dist
            )

        # attend class - includes core attention algorithm + talking heads

        use_value_precond = any((lucid, lucid_beta, exists(value_preconditioner), exists(lucid_kernel_fn), exists(lucid_key_norm_fn)))
        self.is_lucid = False
        self.to_lucid_beta = None

        use_hyperbolic = hyperbolic or hyperbolic_geodesic or hyperbolic_antipodal or hyperbolic_learned_curvature
        use_learned_distance = learned_distance or exists(learned_distance_mlp)
        self.use_learned_distance = use_learned_distance

        common_attend_kwargs = dict(
            heads = heads,
            causal = causal,
            rel_pos_emb_max_past = rel_pos_emb_max_past,
            dropout = dropout,
            qk_norm = qk_norm,
            flash = flash,
            flash_fn = flash_fn,
            pre_talking_heads = pre_talking_heads,
            post_talking_heads = post_talking_heads,
            pre_scale_post_talking_heads = pre_scale_post_talking_heads,
            softclamp_logits = softclamp_logits,
            logit_softclamp_value = logit_softclamp_value,
            head_learned_sink = head_learned_sink and not head_learned_sink_input_dependent,
            add_zero_kv = add_zero_kv,
            sigmoid = sigmoid,
            hard = hard,
            sparse_topk = sparse_topk,
            sparse_topk_straight_through = sparse_topk_straight_through,
            gumbel_softmax = gumbel_softmax,
            gumbel_softmax_temp = gumbel_softmax_temp,
            gumbel_softmax_hard = gumbel_softmax_hard,
            selective = selective,
            cog_signed = cog_signed,
            custom_attn_fn = custom_attn_fn,
            cope = cope,
            onnxable = onnxable,
            inverted_attention = inverted_attention,
            sdp_kwargs = attend_sdp_kwargs,
        )

        if exists(custom_attend):
            self.attend = deepcopy(custom_attend)
        elif use_hyperbolic:
            assert not (l2_distance or l2_distance_antipodal)
            assert not use_learned_distance, 'cannot combine hyperbolic and learned_distance attention'
            assert not use_value_precond, 'cannot combine value preconditioning and hyperbolic attention'
            assert not flash_pack_seq, 'hyperbolic attention is not compatible with flash_pack_seq'
            self.attend = HyperbolicAttend(
                dim_head = dim_head,
                geodesic = hyperbolic_geodesic,
                antipodal = hyperbolic_antipodal,
                curvature = hyperbolic_curvature,
                learned_curvature = hyperbolic_learned_curvature,
                scale = qk_norm_scale if qk_norm else (None if (hyperbolic_geodesic or hyperbolic_antipodal) else self.scale),
                **common_attend_kwargs
            )
        elif use_learned_distance:
            assert not (l2_distance or l2_distance_antipodal), 'cannot combine l2_distance and learned_distance attention'
            assert not use_value_precond, 'cannot combine value preconditioning and learned_distance attention'
            assert not flash_pack_seq, 'learned_distance attention is not compatible with flash_pack_seq'
            assert not any((data_dependent_alibi, data_dependent_alibi_per_row, use_cope, qkvo_rope)), 'learned_distance attention is only compatible with relative projection positional bias (`use_rel_proj_pos_bias = True`)'
            self.attend = LearnedDistanceAttend(
                dim_head = dim_head,
                expansion = learned_distance_expansion,
                depth = learned_distance_depth,
                hidden_dim = learned_distance_hidden_dim,
                hidden_dims = learned_distance_hidden_dims,
                activation = learned_distance_activation,
                bias = learned_distance_bias,
                final_bias = learned_distance_final_bias,
                per_head = learned_distance_per_head,
                negate = learned_distance_negate,
                mlp = deepcopy(learned_distance_mlp) if exists(learned_distance_mlp) else None,
                scale = qk_norm_scale if qk_norm else 1.,
                **common_attend_kwargs
            )
        elif use_value_precond:
            self.is_lucid = True
            assert not self.use_latent_kv, 'value preconditioning is not compatible with multi-latent attention'
            assert not (l2_distance or l2_distance_antipodal), 'cannot combine value preconditioning and l2_distance'
            assert not qkvo_rope, 'value preconditioning is not compatible with qkvo_rope'
            assert not any((
                exists(custom_attn_fn), hard, sigmoid, gumbel_softmax,
                selective, has_cog_signed(cog_signed), add_zero_kv, head_learned_sink,
                head_learned_sink_input_dependent, use_cope, softclamp_logits, inverted_attention,
                laser
            )), 'unsupported attend modifier combined with value preconditioning'

            if lucid_beta:
                self.to_lucid_beta = init_zero_(nn.Linear(dim_kv_input, kv_heads))

            maybe_copy = lambda m: deepcopy(m) if isinstance(m, Module) else m

            if exists(value_preconditioner):
                preconditioner = maybe_copy(value_preconditioner)
            else:
                assert causal, 'lucid attention currently requires causal = True'
                preconditioner = LucidPreconditioner(
                    chunk_size = lucid_chunk_size,
                    eps = lucid_eps,
                    kernel_fn = maybe_copy(lucid_kernel_fn),
                    key_norm_fn = maybe_copy(lucid_key_norm_fn)
                )

            self.attend = LucidAttend(
                heads = heads,
                causal = causal,
                scale = qk_norm_scale if qk_norm else self.scale,
                dropout = dropout,
                flash = flash,
                flash_fn = flash_fn,
                pre_talking_heads = pre_talking_heads,
                post_talking_heads = post_talking_heads,
                pre_scale_post_talking_heads = pre_scale_post_talking_heads,
                preconditioner = preconditioner
            )
        else:
            self.attend = Attend(
                scale = qk_norm_scale if qk_norm else self.scale,
                l2_distance = l2_distance,
                l2_distance_antipodal = l2_distance_antipodal,
                flash_pack_seq = flash_pack_seq,
                **common_attend_kwargs
            )

        # head scaling

        self.head_scale = head_scale
        if head_scale:
            self.head_scale_params = nn.Parameter(torch.ones(1, heads, 1, 1))

        # explicit topk sparse attention

        self.sparse_topk = sparse_topk

        # add memory key / values

        self.num_mem_kv = num_mem_kv
        if num_mem_kv > 0:
            self.mem_k = nn.Parameter(torch.randn(kv_heads, num_mem_kv, dim_head))
            self.mem_v = nn.Parameter(torch.randn(kv_heads, num_mem_kv, dim_head))

        # maybe learned value residual mixer per token

        self.to_value_residual_mix = nn.Sequential(
            nn.Linear(dim, kv_heads),
            nn.Sigmoid(),
            Rearrange('b n h -> b h n 1')
        ) if learned_value_residual_mix else always(0.5)

        # attention on attention

        self.attn_on_attn = on_attn

        # return orthogonal projected weighted values on original values
        # "belief attention" - iclr 2026

        self.orthog_projected_values = orthog_projected_values
        self.orthog_projected_values_per_head = orthog_projected_values_per_head

        num_orthog_projs = int(orthog_projected_values) + int(orthog_projected_values_per_head)
        self.has_orthog_proj = num_orthog_projs > 0

        self.orthog_gate_splits = (int(orthog_projected_values), heads * int(orthog_projected_values_per_head))

        self.to_orthog_proj_gates = nn.Sequential(
            init_zero_(nn.Linear(dim, sum(self.orthog_gate_splits))),
            nn.Tanh()
        ) if (self.has_orthog_proj and orthog_projected_values_learned_gate) else None

        out_dim *= max(1, num_orthog_projs)

        # hybrid module, in same vein as hymba https://www.arxiv.org/abs/2411.13676

        hybrid_mix = None
        hybrid_norms = None
        hybrid_module = maybe(deepcopy)(hybrid_module)

        if exists(hybrid_module) and exists(hybrid_fold_axial_dim):
            hybrid_module = FoldAxially(axial_dim = hybrid_fold_axial_dim, fn = hybrid_module)
            hybrid_mix = LinearNoBias(dim, heads) if hybrid_learned_mix else None

            hybrid_norms = ModuleList([
                MultiheadRMSNorm(dim_head, heads = heads),
                MultiheadRMSNorm(dim_head, heads = heads)
            ])

        self.hybrid_module = hybrid_module
        self.hybrid_norms = hybrid_norms
        self.hybrid_mix = hybrid_mix
        self.hybrid_mask_kwarg = hybrid_mask_kwarg # for bidirectional, can forward `mask` into the hybrid module and let it handle variable lengths

        # output dimension by default same as input, but can be overridden

        dim_out = default(dim_out, dim)
        self.dim_out = dim_out

        need_project_out = default(project_out, heads > 1 or dim != dim_out or out_dim != dim_out or on_attn)

        if need_project_out:
            self.to_out = nn.Sequential(LinearNoBias(out_dim, dim_out * 2), nn.GLU()) if on_attn else LinearNoBias(out_dim, dim_out)
        else:
            self.to_out = nn.Identity()

        # sublayer dropout

        self.sublayer_dropout = nn.Dropout(sublayer_dropout) if sublayer_dropout > 0. else None

        # the number of attention heads to rotate, for decoupled rope in multi-latent attention

        rotate_num_heads = default(rotate_num_heads, heads)

        assert 0 < rotate_num_heads <= heads
        is_partial_rotate_heads = rotate_num_heads < heads
        assert not (is_partial_rotate_heads and kv_heads < heads), 'grouped query attention not compatible with partial rotate heads (decoupled rope for multi-latent attention), yet'

        self.rotate_num_heads = rotate_num_heads

        self.qkvo_rope = qkvo_rope

        # whether parent can kv cache

        self.can_cache_kv = not selective and not data_dependent_alibi

        # init output projection 0

        if zero_init_output:
            init_zero_(self.to_out)
        elif exists(output_proj_depth):
            init_depth_scaled_(self.to_out, output_proj_depth)

    @torch.no_grad()
    def qk_clip_(
        self,
        pre_softmax_attn: Tensor | Intermediates,
        tau = 100 # this hyperparameter controls how large the attention logits can be
    ):
        """ proposed by the Moonshot AI team as a solution for Muon training instability """

        if not is_tensor(pre_softmax_attn):
            pre_softmax_attn = pre_softmax_attn.pre_softmax_attn

        attn_logit_maxes = reduce(pre_softmax_attn, 'b h i j -> h', 'max')

        q_scale = (tau / attn_logit_maxes.clamp(min = 1e-6)).clamp(max = 1.).sqrt()
        k_scale = reduce(q_scale, '(r kvh) -> kvh', 'min', kvh = self.kv_heads)

        self.to_q.weight.view(self.heads, -1).mul_(rearrange(q_scale, 'h -> h 1'))

        if exists(self.to_rotateable_k):
            k_scale, rot_k_scale = k_scale[:-self.rotate_num_heads], k_scale[-self.rotate_num_heads:]
            self.to_rotateable_k.weight.view(self.rotate_num_heads, -1).mul_(rearrange(rot_k_scale, 'h -> h 1'))

        if self.to_k is not self.to_q:
            self.to_k.weight.view(k_scale.numel(), -1).mul_(rearrange(k_scale, 'h -> h 1'))

    def muon_parameters(self):
        return chain(self.to_v.parameters(), self.to_out.parameters())

    def resolve_pos_emb(
        self,
        q, k, v,
        *,
        q_input,
        seq_len_k,
        num_prefix_kv,
        mask,
        attn_bias,
        rotary_pos_emb,
        context_rotary_pos_emb,
        polar_pos_emb,
        can_try_fuse,
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        skip_rel_proj = False,
        grad_mask_kwargs: dict | None = None
    ):
        rel_proj_x = self.reduce_q_res_heads(q_input) if (not skip_rel_proj and exists(self.rel_proj_pos_bias) and exists(q_input)) else None
        rel_proj_weights = self.rel_proj_pos_bias.to_distance_weights(rel_proj_x) if exists(rel_proj_x) else None
        rel_proj_pos_bias = (rel_proj_weights, self.rel_proj_pos_bias.distance_bank) if exists(rel_proj_weights) else None

        if not any(exists(t) for t in (rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias, dual_rotary_pos_emb, dual_polar_pos_emb)):
            return q, k, attn_bias, dict()

        pos_emb_kwargs = dict(
            rotary_pos_emb = rotary_pos_emb,
            context_rotary_pos_emb = context_rotary_pos_emb if exists(rotary_pos_emb) else None,
            polar_pos_emb = polar_pos_emb,
            rel_proj_pos_bias = rel_proj_pos_bias,
            dual_rotary_pos_emb = dual_rotary_pos_emb,
            dual_polar_pos_emb = dual_polar_pos_emb,
            rel_pos_emb_max_past = self.rel_pos_emb_max_past,
            pos_emb_prefix_kv = num_prefix_kv
        )

        if can_try_fuse and hasattr(self.attend, 'can_fuse_pos_emb') and self.attend.can_fuse_pos_emb(q, k, v, mask = mask, attn_bias = attn_bias, **(grad_mask_kwargs or {}), **pos_emb_kwargs):
            return q, k, attn_bias, pos_emb_kwargs

        fused_required = (
            'dual_polar_pos_emb' if exists(dual_polar_pos_emb) else
            'dual_rotary_pos_emb' if exists(dual_rotary_pos_emb) else
            'rel_pos_emb_max_past' if exists(self.rel_pos_emb_max_past) else
            None
        )
        if exists(fused_required):
            is_flash = getattr(self.attend, 'flash', False)
            talking = getattr(self.attend, 'has_talking_heads', False)
            add_zero_kv = getattr(self.attend, 'add_zero_kv', False)
            raise RuntimeError(
                f'{fused_required} requires a fused MPS or Triton flash attention backend; '
                f'refusing unfused fallback (flash={is_flash}, can_try_fuse={can_try_fuse}, device={q.device}, dtype={q.dtype}, '
                f'talking_heads={talking}, add_zero_kv={add_zero_kv}, attn_bias={exists(attn_bias)})'
            )

        if exists(rotary_pos_emb):
            q, k = apply_rotary_to_qk(q, k, rotary_pos_emb, context_rotary_pos_emb, prefix_kv = num_prefix_kv)

        if exists(polar_pos_emb):
            q, k = apply_polar_to_qk(q, k, polar_pos_emb, prefix_kv = num_prefix_kv)

        if exists(rel_proj_weights):
            rel_proj_bias = self.rel_proj_pos_bias(rel_proj_x, seq_len_k = seq_len_k, weights = rel_proj_weights)
            rel_proj_bias = pad_left_at_dim(rel_proj_bias, num_prefix_kv)
            attn_bias = rel_proj_bias if not exists(attn_bias) else (attn_bias + rel_proj_bias)

        return q, k, attn_bias, dict()

    def get_mem_kv(
        self,
        batch: int,
        applied_polar: bool = False
    ):
        if self.num_mem_kv == 0:
            return None

        mem_k, mem_v = tuple(repeat(t, 'h n d -> b h n d', b = batch) for t in (self.mem_k, self.mem_v))

        if self.qk_norm:
            qk_l2norm = partial(l2norm, groups = self.qk_norm_groups)
            mem_k = qk_l2norm(mem_k) * self.qk_norm_k_scale

        if applied_polar:
            mem_k = apply_polar_pos_emb(mem_k) # position 0

        return mem_k, mem_v

    def project_qkv(
        self,
        x,
        context = None,
        mem = None,
        kv_input_residual = None,
        value_residual = None,
        q_delta = None,
        k_delta = None,
        v_delta = None,
        cond_scale_offset = None,
        cache: Intermediates | None = None,
        return_intermediates = False,
        use_mla_cache = None,
        project_q = True,
        project_kv = True,
    ):
        has_context, qkv_receive_diff_residuals, is_multi_latent_attn = exists(context), self.qkv_receive_diff_residuals, self.use_latent_kv
        use_mla_cache = default(use_mla_cache, is_multi_latent_attn)

        # an interesting possibility with hyper connections
        # having queries, keys, values be routed from different layers

        assert not (qkv_receive_diff_residuals and (has_context or not project_q or not project_kv)), 'qkv receiving different sequences can only be used for self attention'
        assert not (self.has_orthog_proj and (has_context or not project_q or not project_kv)), 'orthogonal projected values can only be used for self attention'

        if qkv_receive_diff_residuals:
            assert x.shape[0] == 3
            q_input, k_input, v_input = x
        elif project_q and project_kv:
            kv_input = default(context, x)
            q_input, k_input, v_input = x, kv_input, kv_input
        elif project_q:
            q_input, k_input, v_input = x, None, None
        else:
            kv_input = default(context, x)
            q_input, k_input, v_input = None, kv_input, kv_input

        # multi-head attention residual input handling

        kv_has_res_heads = not has_context and self.kv_res_heads > 1
        orig_q_input = q_input
        x = self.reduce_q_res_heads(q_input) if exists(q_input) else None

        if exists(q_input):
            if self.has_res_heads:
                shape(q_input, 'g b n d', g = self.res_heads)
            else:
                shape(q_input, 'b n d')

        if exists(k_input) and self.has_res_heads:
            if has_context or not project_q:
                if self.kv_res_heads > 1 and is_shape(k_input, 'b n d'):
                    k_input = v_input = repeat(k_input, 'b n d -> g b n d', g = self.kv_res_heads)
                elif self.kv_res_heads > 1:
                    k_input, v_input = map(self.reduce_kv_res_heads, (k_input, v_input))
            else:
                k_input, v_input = map(self.reduce_kv_res_heads, (k_input, v_input))

        # done for free transformer

        if exists(kv_input_residual) and exists(k_input):
            k_input = k_input + kv_input_residual
            v_input = v_input + kv_input_residual

        mem_packed_shape = None
        if exists(mem) and exists(k_input):
            kv_mem = repeat(mem, 'b m d -> g b m d', g = self.kv_res_heads) if kv_has_res_heads else mem
            mem_pack_pattern = 'g b * d' if kv_has_res_heads else 'b * d'
            k_input, mem_packed_shape = pack([kv_mem, k_input], mem_pack_pattern)
            v_input, _ = pack([kv_mem, v_input], mem_pack_pattern)

        # multi-latent attention logic
        # https://arxiv.org/abs/2405.04434 - Deepseek-AI team

        k_sub_heads = None # the rotateable subheads of keys derived from base sequence
        cached_kv = None

        if project_q and self.use_latent_q:
            q_input = self.to_latent_q(q_input)

        if project_kv and is_multi_latent_attn:
            assert not qkv_receive_diff_residuals
            needs_k_sub_heads = exists(self.to_rotateable_k)

            latent_kv_input = self.to_latent_kv(k_input)

            if needs_k_sub_heads:
                rotateable_k = self.to_rotateable_k(k_input)
                k_sub_heads = self.split_rotateable_k_heads(rotateable_k)

            if use_mla_cache and exists(cache):
                cached_latent_kv, maybe_cached_k_sub_heads = cache.cached_kv
                latent_kv_input = cat((cached_latent_kv, latent_kv_input), dim = -2)

                if exists(maybe_cached_k_sub_heads):
                    k_sub_heads = cat((maybe_cached_k_sub_heads, k_sub_heads), dim = -2)

            if use_mla_cache and return_intermediates:
                cached_kv = (latent_kv_input, k_sub_heads)

            k_input = v_input = latent_kv_input

        # query, key, value projection

        q = self.to_q(q_input) if project_q else None

        if project_kv:
            k = q if (project_q and self.to_k is self.to_q and q_input is k_input) else self.to_k(k_input)
            v = self.to_v(v_input)
        else:
            k = v = None

        if exists(cond_scale_offset):
            assert not is_multi_latent_attn, 'sequence conditioning is not compatible with multi-latent attention'
            q_so, k_so, v_so = cond_scale_offset
            if project_q and exists(q_so):
                q = apply_scale_offset(q, *q_so)
            if project_kv and exists(k_so):
                k = apply_scale_offset(k, *k_so)
            if project_kv and exists(v_so):
                v = apply_scale_offset(v, *v_so)

        # allow for modulation, https://arxiv.org/abs/2605.12357

        if project_q and exists(q_delta):
            q = q + q_delta

        if project_kv and exists(k_delta):
            k = k + k_delta

        if project_kv and exists(v_delta):
            v = v + v_delta

        same_qk = project_q and project_kv and (q is k)

        if project_q:
            q = self.split_q_heads(q)

        if project_kv:
            k = q if same_qk else self.split_k_heads(k)
            v = self.split_v_heads(v)

            # take care of decoupled rope from multi-latent attention

            if exists(k_sub_heads):
                k = cat((k, k_sub_heads), dim = 1)

        # if previous values passed in for residual, either invoke resformer

        orig_values = v

        # https://arxiv.org/abs/2410.17897v1

        if project_kv and exists(value_residual):
            vr_x = default(x, k_input[0] if is_shape(k_input, 'g b n d') else k_input)
            value_residual_mix = self.to_value_residual_mix(vr_x)
            v = value_residual.lerp(v, value_residual_mix)

        # qk normalization

        if self.qk_norm:
            qk_l2norm = partial(l2norm, groups = self.qk_norm_groups)
            if project_q:
                q = qk_l2norm(q) * self.qk_norm_q_scale
            if project_kv:
                k = qk_l2norm(k) * self.qk_norm_k_scale

        # maybe qk rmsnorm

        if project_q:
            q = maybe(self.q_rmsnorm)(q)

        if project_kv:
            k = maybe(self.k_rmsnorm)(k)

            # maybe value rmsnorm

            v = maybe(self.value_rmsnorm)(v)
            v = maybe(self.value_activation)(v)

        # capture self values for orthogonal projection
        # slice to current sequence length in case XL memories or cached MLA latents were prepended

        n = size(x, 'b [n] d') if exists(x) else None
        self_values = slice_right_at_dim(v, n, dim = -2) if (project_kv and self.has_orthog_proj) else None

        state = AttentionProjectionState(
            x = x,
            orig_q_input = orig_q_input,
            q_input = q_input,
            k_input = k_input,
            orig_values = orig_values,
            self_values = self_values,
            mem_packed_shape = mem_packed_shape,
            cached_kv = cached_kv
        )

        return q, k, v, state

    def _attend_qkv(
        self,
        q, k, v,
        *,
        b, n,
        x = None,
        q_input = None,
        k_input = None,
        orig_values = None,
        mem = None,
        mem_packed_shape = None,
        cached_kv = None,
        has_context = False,
        mask = None,
        context_mask = None,
        attn_mask = None,
        rel_pos = None,
        attn_bias = None,
        rotary_pos_emb = None,
        context_rotary_pos_emb = None,
        polar_pos_emb = None,
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        pos = None,
        prev_attn = None,
        mem_mask = None,
        return_intermediates = False,
        cache: Intermediates | None = None,
        additional_key_values: tuple[Tensor, Tensor] | None = None,
        additional_key_value_mask = None,
        attn_delta = None,
        flash_pack_seq_kwargs = None,
        causal = None,
        cache_pos: int | None = None,
        use_mla_cache = None,
        mem_kv: tuple[Tensor, Tensor] | None = None,
        extra_masks: list[Tensor] | None = None,
        sink_logits: Tensor | None = None,
        sink_gain: float | Tensor | None = None,
        lucid_beta: Tensor | None = None,
        pos_bias_override: Tensor | None = None,
        rel_proj_curves: Tensor | None = None,
        skip_self_rel_proj = False,
        skip_self_dda = False,
        skip_self_sink = False,
        skip_self_lucid_beta = False,
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
    ):
        h, kv_h, device = self.heads, size(k, 'b [h] n d'), q.device
        causal = default(causal, self.causal)
        is_multi_latent_attn = default(use_mla_cache, self.use_latent_kv)

        rotate_num_heads = self.rotate_num_heads
        partial_rotate_heads = rotate_num_heads < h

        assert not (self.qkvo_rope and not has_context and not exists(rotary_pos_emb)), 'qkvo_rope requires rotary_pos_emb'
        assert not (self.use_learned_distance and any(map(exists, (rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, dual_rotary_pos_emb, dual_polar_pos_emb, rel_pos)))), 'learned_distance attention is only compatible with relative projection positional bias (`use_rel_proj_pos_bias = True`)'
        assert int(exists(rotary_pos_emb)) + int(exists(polar_pos_emb)) + int(exists(dual_rotary_pos_emb)) + int(exists(dual_polar_pos_emb)) <= 1, 'rotary_pos_emb, polar_pos_emb, dual_rotary_pos_emb, and dual_polar_pos_emb are mutually exclusive'
        assert not (exists(dual_rotary_pos_emb) and exists(context_rotary_pos_emb)), 'dual_rotary_pos_emb cannot be combined with context_rotary_pos_emb'
        assert not (exists(dual_polar_pos_emb) and exists(context_rotary_pos_emb)), 'dual_polar_pos_emb cannot be combined with context_rotary_pos_emb'
        assert not ((exists(dual_rotary_pos_emb) or exists(dual_polar_pos_emb)) and (self.is_lucid or self.qkvo_rope or partial_rotate_heads)), 'dual positional embeddings are not supported with lucid, qkvo_rope, or partial_rotate_heads'
        assert not (exists(self.rel_pos_emb_max_past) and not causal), 'rel_pos_emb_max_past requires causal = True'
        assert not (exists(self.rel_pos_emb_max_past) and exists(additional_key_values) and exists(polar_pos_emb)), 'rel_pos_emb_max_past with polar_pos_emb is not supported with additional_key_values'

        num_mem_kv = size(mem_kv[0], 'b h [n] d') if exists(mem_kv) else self.num_mem_kv

        # take care of caching

        lucid_cached_k = lucid_cached_y = None

        if self.is_lucid:
            cached_kv = None
            if exists(cache):
                assert not exists(mem) and num_mem_kv == 0 and not exists(additional_key_values), 'lucid cached decoding does not support mem, num_mem_kv, or additional_key_values'
                lucid_cached_k, lucid_cached_y = cache.cached_kv
        elif not is_multi_latent_attn:
            if exists(cache):
                ck, cv = cache.cached_kv

                if exists(mem):
                    mk, k = unpack(k, mem_packed_shape, 'b h * d')
                    mv, v = unpack(v, mem_packed_shape, 'b h * d')

                k = cat((ck, k), dim = -2)
                v = cat((cv, v), dim = -2)

                if exists(mem):
                    k = cat((mk, k), dim = -2)
                    v = cat((mv, v), dim = -2)

            if return_intermediates:
                mem_len = mem.shape[-2] if exists(mem) else 0
                cached_kv = (k[..., mem_len:, :], v[..., mem_len:, :])

        # apply rotary / polar early when required before preconditioning, v-rotation, or external kv

        ctx_rotary = context_rotary_pos_emb if has_context else None
        applied_rotary = False
        applied_polar = False

        if exists(rotary_pos_emb) and (self.is_lucid or self.qkvo_rope or partial_rotate_heads):
            q_freqs, _ = unpack_rotary_pair(rotary_pos_emb)

            if partial_rotate_heads:
                q_rest, q = q[:, :-rotate_num_heads], q[:, -rotate_num_heads:]
                k_rest, k = k[:, :-rotate_num_heads], k[:, -rotate_num_heads:]

                if self.qkvo_rope:
                    v_rest, v = v[:, :-rotate_num_heads], v[:, -rotate_num_heads:]

            q, k = apply_rotary_to_qk(q, k, rotary_pos_emb, ctx_rotary)

            if self.qkvo_rope:
                kv_freqs = unpack_rotary_pair(ctx_rotary)[0] if exists(ctx_rotary) else q_freqs
                assert v.shape[-1] >= kv_freqs.shape[-1], 'qkvo rope requires value head dim >= rotary dim'
                v = apply_rotary_pos_emb(v, kv_freqs)

            if partial_rotate_heads:
                q = cat((q_rest, q), dim = 1)
                k = cat((k_rest, k), dim = 1)

                if self.qkvo_rope:
                    v = cat((v_rest, v), dim = 1)

            applied_rotary = True

        if exists(polar_pos_emb) and (self.is_lucid or exists(additional_key_values)):
            q, k = apply_polar_to_qk(q, k, polar_pos_emb)
            applied_polar = True

        input_mask = context_mask

        if not exists(input_mask) and not has_context:
            input_mask = mask

            if (exists(input_mask) or exists(mem_mask)) and exists(mem):
                seq_len, mem_len = n, mem.shape[-2]

                if not exists(mem_mask):
                    input_mask = pad_at_dim(input_mask, (mem_len, 0), dim = -1, value = True)
                elif not exists(input_mask):
                    input_mask = pad_at_dim(mem_mask, (0, seq_len), dim = -1, value = True)
                else:
                    input_mask = cat((mem_mask, input_mask), dim = -1)

        # i, j determined for relative positional bias, excluding prefix key / values

        lucid_past_len = size(lucid_cached_k, 'b h [n] d') if exists(lucid_cached_k) else 0
        i, j = size(q, 'b h [i] d'), size(k, 'b h [j] d') + lucid_past_len

        # maybe append memory key / values

        if exists(mem_kv):
            mem_k, mem_v = mem_kv

            if applied_polar:
                mem_k = apply_polar_pos_emb(mem_k)

            k = cat((mem_k, k), dim = -2)
            v = cat((mem_v, v), dim = -2)

            if exists(input_mask):
                input_mask = pad_at_dim(input_mask, (size(mem_k, 'b h [n] d'), 0), dim = -1, value = True)
        elif self.num_mem_kv > 0:
            mem_k, mem_v = self.get_mem_kv(b, applied_polar = applied_polar)

            k = cat((mem_k, k), dim = -2)
            v = cat((mem_v, v), dim = -2)

            if exists(input_mask):
                input_mask = pad_at_dim(input_mask, (self.num_mem_kv, 0), dim = -1, value = True)

        # maybe append additional key / values

        if exists(additional_key_values):
            seq_len = k.shape[-2]

            added_k, added_v = additional_key_values
            added_kv_heads, added_kv_len = added_k.shape[1], added_k.shape[-2]

            # take care of expanding to query heads if mismatch between key / value heads with the ones coming from vlm

            if added_kv_heads != kv_h:
                assert divisible_by(h, added_kv_heads)
                k, v, added_k, added_v = tuple(repeat(t, 'b h ... -> b (r h) ...', r = h // t.shape[1]) for t in (k, v, added_k, added_v))

            k = cat((added_k, k), dim = -2)
            v = cat((added_v, v), dim = -2)

            if (exists(input_mask) or exists(additional_key_value_mask)):

                if not exists(additional_key_value_mask):
                    input_mask = pad_at_dim(input_mask, (added_kv_len, 0), dim = -1, value = True)
                elif not exists(input_mask):
                    input_mask = pad_at_dim(additional_key_value_mask, (0, seq_len), dim = -1, value = True)
                else:
                    input_mask = cat((additional_key_value_mask, input_mask), dim = -1)

        # number of key / values prepended to the sequence

        num_prefix_kv = size(k, 'b h [j] d') + lucid_past_len - j

        # determine masking

        mask_value = max_neg_value(q)
        masks = []
        final_attn_mask = None

        if exists(input_mask):
            input_mask = rearrange(input_mask, 'b j -> b 1 1 j')
            masks.append(~input_mask)

        if isinstance(attn_mask, BlockMask):
            assert len(masks) == 0 and not exists(self.max_attend_past) and not exists(extra_masks), 'BlockMask cannot be combined with dense masks'
            final_attn_mask = attn_mask
        elif exists(attn_mask):
            assert 2 <= attn_mask.ndim <= 4, 'attention mask must have greater than 2 dimensions but less than or equal to 4'
            if attn_mask.ndim == 2:
                attn_mask = rearrange(attn_mask, 'i j -> 1 1 i j')
            elif attn_mask.ndim == 3:
                attn_mask = rearrange(attn_mask, 'h i j -> 1 h i j')
            masks.append(~attn_mask)

        if exists(self.max_attend_past):
            range_q = arange(j - i, j, device = device)
            range_k = arange(j, device = device)
            dist = einx.subtract('i, j -> 1 1 i j', range_q, range_k)
            max_attend_past_mask = dist > self.max_attend_past
            max_attend_past_mask = pad_at_dim(max_attend_past_mask, (num_prefix_kv, 0), value = False, dim = -1)
            masks.append(max_attend_past_mask)

        if exists(extra_masks):
            total_k = num_prefix_kv + j
            for extra_mask in extra_masks:
                extra_k = size(extra_mask, '... [j]')
                if extra_k < total_k:
                    extra_mask = pad_at_dim(extra_mask, (total_k - extra_k, 0), value = False, dim = -1)
                masks.append(extra_mask)

        if len(masks) > 0:
            final_attn_mask = ~or_reduce(masks)

        # prepare relative positional biases, if needed

        pos_bias = None

        if exists(rel_pos):
            assert not exists(attn_bias)

            if exists(pos):
                assert isinstance(rel_pos, AlibiPositionalBias), 'only alibi allowed for custom positions at the moment'
                # allow for custom positions to be passed in
                pos_bias = rel_pos.forward_custom_pos(pos)
            else:
                pos_bias = rel_pos(i, j)

        # prepare data dependent alibi from forgetting transformers paper, if needed

        if exists(pos_bias_override):
            assert not exists(pos_bias)
            pos_bias = pos_bias_override
        elif not skip_self_dda and exists(self.data_dependent_alibi):
            assert not exists(pos_bias)
            pos_bias = self.data_dependent_alibi(x)

        if exists(pos_bias):
            pos_bias = pad_left_at_dim(pos_bias, num_prefix_kv)
            attn_bias = pos_bias if not exists(attn_bias) else (attn_bias + pos_bias)

        if exists(rel_proj_curves):
            rel_proj_bias = self.rel_proj_pos_bias.curves_to_bias(rel_proj_curves, seq_len_k = j)
            rel_proj_bias = pad_left_at_dim(rel_proj_bias, num_prefix_kv)
            attn_bias = rel_proj_bias if not exists(attn_bias) else (attn_bias + rel_proj_bias)

        is_qkvo = self.qkvo_rope and exists(rotary_pos_emb)
        num_unrotated_kv = num_prefix_kv if is_qkvo else 0
        split_qkvo_values = num_unrotated_kv > 0

        can_try_fuse = (
            num_unrotated_kv == 0
            and not exists(attn_delta)
            and not exists(prev_attn)
            and not (exists(lucid_cached_k) and exists(final_attn_mask))
        )

        gm_q, gm_k, gm_v, gm_bias = resolve_grad_masks(grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias)
        if has_any_grad_mask(gm_q, gm_k, gm_v, gm_bias) and num_prefix_kv > 0:
            gm_q, gm_k, gm_v, gm_bias = pad_grad_masks_cols((gm_q, gm_k, gm_v, gm_bias), num_prefix_kv, 1.0)
        grad_mask_kwargs = (
            dict(grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_bias)
            if has_any_grad_mask(gm_q, gm_k, gm_v, gm_bias) else dict()
        )

        q, k, attn_bias, attend_kwargs = self.resolve_pos_emb(
            q, k, v,
            q_input = q_input,
            seq_len_k = j,
            num_prefix_kv = num_prefix_kv,
            mask = final_attn_mask,
            attn_bias = attn_bias,
            rotary_pos_emb = None if applied_rotary else rotary_pos_emb,
            context_rotary_pos_emb = ctx_rotary,
            polar_pos_emb = None if applied_polar else polar_pos_emb,
            dual_rotary_pos_emb = dual_rotary_pos_emb,
            dual_polar_pos_emb = dual_polar_pos_emb,
            can_try_fuse = can_try_fuse,
            skip_rel_proj = skip_self_rel_proj or exists(rel_proj_curves),
            grad_mask_kwargs = grad_mask_kwargs
        )
        attend_kwargs.update(grad_mask_kwargs)

        # laser

        if self.laser:
            v = softclamp(v, self.laser_softclamp_value)
            v = v.exp()

        # scaled sink attention

        if not exists(sink_logits) and not skip_self_sink and exists(self.to_sink):
            sink_logits = rearrange(self.to_sink(x), 'b n h -> b h n')

        # attention is all we need

        if self.is_lucid:
            if not exists(lucid_beta) and not skip_self_lucid_beta and exists(self.to_lucid_beta):
                beta_input = k_input[0] if k_input.ndim == 4 else k_input
                lucid_beta = rearrange(2. * self.to_lucid_beta(beta_input).sigmoid(), 'b n h -> b h n')

            if exists(lucid_beta) and num_prefix_kv > 0:
                lucid_beta = pad_left_at_dim(lucid_beta, num_prefix_kv, value = 1.)

            attend_kwargs.update(
                beta = lucid_beta,
                cached_kv = (lucid_cached_k, lucid_cached_y) if exists(lucid_cached_k) else None,
                cache_pos = cache_pos,
                key_mask = rearrange(input_mask, 'b 1 1 j -> b j') if exists(input_mask) else None
            )

        if isinstance(self.attend, (HyperbolicAttend, LearnedDistanceAttend)):
            attend_kwargs['return_intermediates'] = True

        out = self.attend(
            q, k, v,
            mask = final_attn_mask,
            attn_bias = attn_bias,
            prev_attn = prev_attn,
            attn_delta = attn_delta,
            row_mask = mask,
            sink_logits = sink_logits,
            flash_pack_seq_kwargs = flash_pack_seq_kwargs,
            causal = causal,
            num_unrotated_kv = num_unrotated_kv,
            **attend_kwargs
        )

        out, intermediates = (out, Intermediates()) if is_tensor(out) else out

        if self.is_lucid and return_intermediates:
            if exists(lucid_cached_k):
                cached_kv = (cat((lucid_cached_k, k), dim = -2), cat((lucid_cached_y, intermediates.values), dim = -2))
            else:
                offset = num_prefix_kv + (size(mem, '... [n] d') if exists(mem) else 0)
                cached_kv = (k[..., offset:, :], intermediates.values[..., offset:, :])

        # inverse-rotate only values that were rotated forward

        if split_qkvo_values:
            content = apply_rotary_pos_emb_inverse(out, q_freqs, rotate_num_heads)
            out = intermediates.value_prefix_out + content

        # scaled sink gain

        effective_sink_gain = default(sink_gain, self.sink_gain)
        if exists(effective_sink_gain):
            out = out * effective_sink_gain

        # laser

        if self.laser:
            out = log(out)

        if is_qkvo and not split_qkvo_values:
            out = apply_rotary_pos_emb_inverse(out, q_freqs, rotate_num_heads)

        # store the values for resformer

        intermediates.values = orig_values

        return out, intermediates, cached_kv

    def project_out(
        self,
        out,
        state: AttentionProjectionState,
        *,
        mask = None,
        o_delta = None,
        cache: Intermediates | None = None,
        causal = False,
        intermediates: Intermediates | None = None,
    ):
        h = self.heads
        x = state.x
        orig_q_input = state.orig_q_input
        self_values = state.self_values

        # normformer scaling of heads

        if self.head_scale:
            out = out * self.head_scale_params

        # per head gating, from https://arxiv.org/abs/2306.12929

        if exists(self.to_v_head_gate):
            head_gate = self.to_head_space(self.to_v_head_gate(orig_q_input))
            out = out * head_gate.sigmoid()

        # if exists hybrid module, must do a normalization

         # hybrid module

        if exists(self.hybrid_module):

            # hybrid input

            hybrid_forward_kwargs = dict()

            if not causal and exists(self.hybrid_mask_kwarg):
                hybrid_forward_kwargs = {self.hybrid_mask_kwarg: mask}

            # handle maybe hybrid cache

            hybrid_forward_args = ()

            if exists(cache) and exists(cache.hybrid_hidden):
                hybrid_hiddens = cache.hybrid_hidden
                hybrid_forward_args = (hybrid_hiddens,)

            # hybrid forward

            hybrid_outputs = self.hybrid_module(x, *hybrid_forward_args, **hybrid_forward_kwargs)

            # handle hybrid out

            (hybrid_out, *rest_hybrid_outs), _ = tree_flatten(hybrid_outputs)

            # handle variable hybrid output and multi rmsnorm before summing to main attention output (also normed)

            if hybrid_out.ndim == 3:
                hybrid_out = rearrange(hybrid_out, 'b n (h d) -> b h n d', h = h)

            if len(rest_hybrid_outs) > 0 and exists(intermediates):
                hybrid_hidden = first(rest_hybrid_outs)
                intermediates.hybrid_hidden = hybrid_hidden

            out_norm, hybrid_out_norm = self.hybrid_norms

            out = out_norm(out)
            hybrid_out = hybrid_out_norm(hybrid_out)

            if exists(self.hybrid_mix):
                mix = self.to_head_space(self.hybrid_mix(x))
                out = out.lerp(hybrid_out, mix.sigmoid())
            else:
                out = 0.5 * (out + hybrid_out)

        # merge heads

        out = self.merge_heads(out)

        # maybe modulate output

        if exists(o_delta):
            out = out + o_delta

        # hybrid gated attention (HyGA) - https://arxiv.org/abs/2608.11805v1
        # x gate (input gate) and h gate (output gate) fused additively
        # each gate can be per-head (b n h) or per-dimension (b n (h d)); both are normalized to the
        # head space, where a per-head gate (b h n 1) broadcasts over the head dimension of the other

        if exists(self.to_v_gate) or exists(self.to_output_gate):
            gate_logits = 0.

            if exists(self.to_v_gate):
                gate_logits = gate_logits + self.to_v_gate_head_space(self.to_v_gate(orig_q_input))

            if exists(self.to_output_gate):
                gate_logits = gate_logits + self.to_output_gate_head_space(self.to_output_gate(out))

            out = self.split_q_heads(out) * self.to_v_gate_activation(gate_logits)

            out = self.merge_heads(out)

        # maybe orthogonal projected weighted values - "belief" attention

        if self.has_orthog_proj:
            orthog_projected = []
            v_per_head = repeat(self_values, 'b kvh n d -> b (g kvh) n d', g = h // self_values.shape[1])

            gate = head_gate = 1.

            if exists(self.to_orthog_proj_gates):
                gate, head_gate = self.to_orthog_proj_gates(x).split(self.orthog_gate_splits, dim = -1)
                head_gate = self.to_head_space(head_gate)

            if self.orthog_projected_values:
                v_merged = self.merge_heads(v_per_head)
                projected = orthog_project(out, v_merged, gate)
                orthog_projected.append(projected)

            if self.orthog_projected_values_per_head:
                out_per_head = self.split_q_heads(out)
                projected = orthog_project(out_per_head, v_per_head, head_gate)
                projected = self.merge_heads(projected)
                orthog_projected.append(projected)

            out = cat(orthog_projected, dim = -1)

        # combine the heads

        out = self.to_out(out)

        # maybe sublayer dropout

        out = maybe(self.sublayer_dropout)(out)

        if exists(mask):
            seq_len = size(out, 'b n d -> n')
            mask = slice_right_at_dim(mask, seq_len, dim = -1)
            out = einx.where('b n, b n d, -> b n d', mask, out, 0.)

        return out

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
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        pos = None, # for custom alibi positions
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
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
    ):
        b, n = shape(x, '... [b] [n] d')
        has_context = exists(context)
        causal = default(causal, self.causal)

        q, k, v, state = self.project_qkv(
            x,
            context = context,
            mem = mem,
            kv_input_residual = kv_input_residual,
            value_residual = value_residual,
            q_delta = q_delta,
            k_delta = k_delta,
            v_delta = v_delta,
            cond_scale_offset = cond_scale_offset,
            cache = cache,
            return_intermediates = return_intermediates,
        )

        out, intermediates, cached_kv = self._attend_qkv(
            q, k, v,
            b = b,
            n = n,
            x = state.x,
            q_input = state.q_input,
            k_input = state.k_input,
            orig_values = state.orig_values,
            mem = mem,
            mem_packed_shape = state.mem_packed_shape,
            cached_kv = state.cached_kv,
            has_context = has_context,
            mask = mask,
            context_mask = context_mask,
            attn_mask = attn_mask,
            rel_pos = rel_pos,
            attn_bias = attn_bias,
            rotary_pos_emb = rotary_pos_emb,
            context_rotary_pos_emb = context_rotary_pos_emb,
            polar_pos_emb = polar_pos_emb,
            dual_rotary_pos_emb = dual_rotary_pos_emb,
            dual_polar_pos_emb = dual_polar_pos_emb,
            pos = pos,
            prev_attn = prev_attn,
            mem_mask = mem_mask,
            return_intermediates = return_intermediates,
            cache = cache,
            additional_key_values = additional_key_values,
            additional_key_value_mask = additional_key_value_mask,
            attn_delta = attn_delta,
            flash_pack_seq_kwargs = flash_pack_seq_kwargs,
            causal = causal,
            cache_pos = cache_pos,
            grad_mask = grad_mask,
            grad_mask_q = grad_mask_q,
            grad_mask_k = grad_mask_k,
            grad_mask_v = grad_mask_v,
            grad_mask_bias = grad_mask_bias,
        )

        out = self.project_out(
            out,
            state,
            mask = mask,
            o_delta = o_delta,
            cache = cache,
            causal = causal,
            intermediates = intermediates,
        )

        if not return_intermediates:
            return out

        intermediates.cached_kv = cached_kv

        return out, intermediates

class AttentionLayers(Module):
    def __init__(
        self,
        dim,
        depth = None,
        heads = 8,
        causal = False,
        variable_width = None,
        cross_attend = False,
        only_cross = False,
        only_attn = False, # Ndubuaku et al., https://arxiv.org/abs/2607.18363
        use_scalenorm = False,
        use_rmsnorm = False,
        use_dynamic_tanh = False,
        use_derf = False,
        dynamic_tanh_init_alpha = 1.,
        use_simple_rmsnorm = False,
        use_adaptive_layernorm = False,
        use_adaptive_rmsnorm = False,
        use_adaptive_layerscale = False, # paired with use_adaptive_layernorm for ada-ln-zero from DiT paper
        norm_add_unit_offset = True,
        dim_condition = None,
        adaptive_condition_mlp = False,
        adaptive_condition_mlp_expansion = 4,
        alibi_pos_bias = False,
        alibi_num_heads = None,
        rel_pos_bias = False,
        rel_pos_num_buckets = 32,
        rel_pos_max_distance = 128,
        dynamic_pos_bias = False,
        dynamic_pos_bias_log_distance = False,
        dynamic_pos_bias_mlp_depth = 2,
        dynamic_pos_bias_norm = False,
        rotary_pos_emb = False,
        rotary_emb_dim = None,
        rotary_xpos = False,
        rotary_interpolation_factor = 1.,
        rotary_xpos_scale_base = 512,
        rotary_base_rescale_factor = 1.,
        rotate_num_heads = None,
        qkvo_rope = False,           # rotate values forward, then inverse rotate output (RoPER)
        polar_pos_emb = False,
        polar_bias_uniform_init = False,
        weight_tie_layers = False,
        custom_layers: tuple[str, ...] | None = None,
        layers_execute_order: tuple[int, ...] | None = None,
        sandwich_coef = None,
        par_ratio = None,
        residual_attn = False,
        cross_residual_attn = False,
        macaron = False,
        pre_norm = True,
        pre_norm_has_final_norm = True,
        final_norm: Module | Callable[[int], Module] | None = None,
        pre_and_post_norm = False,
        attn_aggregated_residuals = False, # https://www.youtube.com/watch?v=iw1VF8HOCrk
        attn_aggregated_residual_heads = 1, # https://arxiv.org/abs/2607.27230
        attn_aggregated_residual_kwargs: dict = dict(),
        gate_residual = False,
        orthog_residual = False,
        mv_split_residual = False,
        gated_multi_residual = False,
        scale_residual = False,
        scale_residual_constant = 1.,
        depth_scale_residual = False,
        shift_tokens = 0,
        sandwich_norm = False,
        softclamp_output = False,
        softclamp_output_value = 30.,
        zero_init_branch_output = False,
        layer_dropout = 0.,
        cross_attn_tokens_dropout = 0.,
        disable_abs_pos_emb = None,
        use_layerscale = False,
        layerscale_init_value = 0.,
        unet_skips = False,
        integrate_layers = False,
        layer_integrate_use_softmax = True,
        num_residual_streams = 1,
        qkv_receive_diff_residuals = False,
        reinject_input = False,              # seen first in DEQ paper https://arxiv.org/abs/1909.01377, but later used in a number of papers trying to achieve depthwise generalization https://arxiv.org/abs/2410.03020v1
        learned_reinject_input_gate = False,
        add_value_residual = False,          # resformer from Zhou et al - https://arxiv.org/abs/2410.17897v1 - further corroboration by https://arxiv.org/abs/2412.15113 (faster emergence of ICL) - looks like this setting may becoming a necessity for every transformer soon
        learned_value_residual_mix = True,   # seeing big improvements when the value residual mix value is learned per token - credit goes to @faresobeid for taking the first step with learned scalar mix, then @Blinkdl for taking it a step further with data dependent. here we will use per token learned
        rel_pos_kwargs: dict = dict(),
        residual_fn_kwargs: dict = dict(),
        hyper_conn_sinkhorn_iters = 5,
        seq_cond: Module | tuple[Module | None, Module | None] | None = None,
        seq_cond_every = 1,
        seq_cond_scale_groups = 4,
        verbose = True,
        **kwargs
    ):
        super().__init__()
        rotary_pos_emb = rotary_pos_emb or rotary_xpos

        ff_kwargs, kwargs = groupby_prefix_and_trim('ff_', kwargs)
        attn_kwargs, kwargs = groupby_prefix_and_trim('attn_', kwargs)
        cross_attn_kwargs, kwargs = groupby_prefix_and_trim('cross_attn_', kwargs)

        attn_seq_cond = attn_kwargs.pop('seq_cond', None)
        ff_seq_cond = ff_kwargs.pop('seq_cond', None)
        attn_seq_cond_every = attn_kwargs.pop('seq_cond_every', None)
        ff_seq_cond_every = ff_kwargs.pop('seq_cond_every', None)
        attn_seq_cond_scale_groups = attn_kwargs.pop('seq_cond_scale_groups', None)
        ff_seq_cond_scale_groups = ff_kwargs.pop('seq_cond_scale_groups', None)

        dim_head = attn_kwargs.get('dim_head', DEFAULT_DIM_HEAD)
        data_dependent_alibi = attn_kwargs.get('data_dependent_alibi', False)
        flash_pack_seq = attn_kwargs.get('flash_pack_seq', False)
        assert len(kwargs) == 0, f'unrecognized kwargs passed in {kwargs.keys()}'

        # multi-head attention residuals (Luo et al., https://arxiv.org/abs/2607.27230)

        assert not (integrate_layers and attn_aggregated_residuals), 'integrate_layers and attn_aggregated_residuals are mutually exclusive'

        attn_aggregated_residual_kwargs = dict(attn_aggregated_residual_kwargs)
        attn_aggregated_residual_heads = default(attn_aggregated_residual_kwargs.pop('heads', None), attn_aggregated_residual_heads)

        if attn_aggregated_residuals:
            attn_kwargs.setdefault('res_heads', attn_aggregated_residual_heads)
            cross_attn_kwargs.setdefault('res_heads', attn_aggregated_residual_heads)
        else:
            all_res_heads = (attn_aggregated_residual_heads, *cast_tuple(attn_kwargs.get('res_heads', 1)), *cast_tuple(cross_attn_kwargs.get('res_heads', 1)))
            assert all(h == 1 for h in all_res_heads), 'multi-head attention residuals require `attn_aggregated_residuals = True`'

        self.dim = dim
        self.causal = causal
        self.layers = ModuleList([])
        self.has_rel_pos_emb_max_past = False

        self.attn_heads = heads
        self.attn_dim_head = dim_head

        # routing related
        # 1. greater than one residual stream, proposed in Hyper-Connections paper https://arxiv.org/abs/2409.19606
        # 2. integrating more than one past layer, from LIMe paper https://arxiv.org/abs/2502.09245

        qkv_receive_diff_residuals |= integrate_layers # qkv always receives different views if integrating layers

        # hyper connections

        assert num_residual_streams > 0
        has_hyper_connections = num_residual_streams > 1 and not gated_multi_residual

        self.num_residual_streams = num_residual_streams

        assert not (has_hyper_connections and (gate_residual or orthog_residual or mv_split_residual))

        hyper_conn_produce_diff_views = qkv_receive_diff_residuals and not integrate_layers

        # LIMe

        self.layer_integrators = ModuleList([])

        assert not (qkv_receive_diff_residuals and not (hyper_conn_produce_diff_views or integrate_layers))

        # positions related

        use_rel_proj_pos_bias = attn_kwargs.get('use_rel_proj_pos_bias', False)
        self.disable_abs_pos_emb = default(disable_abs_pos_emb, (rel_pos_bias or rotary_pos_emb or polar_pos_emb or use_rel_proj_pos_bias))

        has_learned_distance = any(
            any(cast_tuple(kw.get(key, False)))
            for kw in (attn_kwargs, cross_attn_kwargs)
            for key in ('learned_distance', 'learned_distance_mlp')
        )
        assert not (has_learned_distance and any((rotary_pos_emb, polar_pos_emb, rel_pos_bias, dynamic_pos_bias, alibi_pos_bias, data_dependent_alibi))), 'learned_distance attention is only compatible with relative projection positional bias (`attn_use_rel_proj_pos_bias = True`)'

        rotary_emb_dim = default(rotary_emb_dim, dim_head // 2)

        assert rotary_emb_dim <= dim_head, f'rotary emb dim {rotary_emb_dim} must be less than or equal to attention head dimension {dim_head}'

        if verbose and rotary_pos_emb and rotary_emb_dim < 32:
            logger.warning('when training language model, rotary embedding dimension should be at least 32')

        assert at_most_one_of(rotary_pos_emb, polar_pos_emb), f'either rotary positional embedding or polar positional embedding can be turned on'
        assert not (rotary_xpos and not causal), 'rotary xpos is not compatible with bidirectional attention'
        assert not flash_pack_seq or rotary_pos_emb, 'block masking only tested for rotary positional embeddings'

        # self and cross attention, per-layer kwargs override

        if qkvo_rope:
            attn_kwargs = {'qkvo_rope': True, **attn_kwargs}
            cross_attn_kwargs = {'qkvo_rope': True, **cross_attn_kwargs}

        self.qkvo_rope = attn_kwargs.get('qkvo_rope', False) or cross_attn_kwargs.get('qkvo_rope', False)
        assert not self.qkvo_rope or rotary_pos_emb, 'qkvo_rope requires rotary_pos_emb'

        self.rotary_pos_emb = RotaryEmbedding(rotary_emb_dim, use_xpos = rotary_xpos, scale_base = rotary_xpos_scale_base, interpolation_factor = rotary_interpolation_factor, base_rescale_factor = rotary_base_rescale_factor) if rotary_pos_emb else None

        # polar positional embedding (PoPE) - https://arxiv.org/abs/2509.10534

        self.polar_pos_emb = PolarEmbedding(dim_head, heads, polar_bias_uniform_init) if polar_pos_emb else None

        assert at_most_one_of(alibi_pos_bias, rel_pos_bias, data_dependent_alibi), 'you can only choose one of Alibi positional bias, data dependent Alibi (forgetting transformers), dynamic tanh, or T5 relative positional bias'
        assert rel_pos_num_buckets <= rel_pos_max_distance, 'number of relative position buckets must be less than the relative position max distance'

        # relative positional bias

        flash_attn = attn_kwargs.get('flash', False) or exists(attn_kwargs.get('flash_fn', None))
        assert at_most_one_of(rel_pos_bias, dynamic_pos_bias, alibi_pos_bias), 'you can only choose up to one of t5, alibi, or dynamic positional bias'

        self.rel_pos = None

        if rel_pos_bias:
            assert not flash_attn, 'flash attention not compatible with t5 relative positional bias'
            self.rel_pos = RelativePositionBias(scale = dim_head ** 0.5, causal = causal, heads = heads, num_buckets = rel_pos_num_buckets, max_distance = rel_pos_max_distance, **rel_pos_kwargs)
        elif dynamic_pos_bias:
            assert not flash_attn, 'flash attention not compatible with dynamic positional bias'
            self.rel_pos = DynamicPositionBias(dim = dim // 4, heads = heads, log_distance = dynamic_pos_bias_log_distance, depth = dynamic_pos_bias_mlp_depth, norm = dynamic_pos_bias_norm, **rel_pos_kwargs)
        elif alibi_pos_bias:
            alibi_num_heads = default(alibi_num_heads, heads)
            assert alibi_num_heads <= heads, 'number of ALiBi heads must be less than the total number of heads'
            self.rel_pos = AlibiPositionalBias(heads = alibi_num_heads, total_heads = heads, **rel_pos_kwargs)

        assert not ((not pre_norm or gated_multi_residual) and sandwich_norm), 'sandwich norm cannot be used when not using prenorm'

        # pre norm and sandwich norm

        self.pre_norm = pre_norm
        self.sandwich_norm = sandwich_norm

        # pre + post norm - keel paper and the recent looped lm (recurrent depth)

        self.pre_and_post_norm = pre_and_post_norm

        if self.pre_and_post_norm:
            self.pre_norm = True
            pre_norm_has_final_norm = False

        assert at_most_one_of(has_hyper_connections, gated_multi_residual), 'hyper connections and gated multi residual are mutually exclusive'

        if gated_multi_residual:
            # the elementwise read gate normalizes, so the block pre-norm is dropped
            pre_norm = False

        assert at_most_one_of(gate_residual, attn_aggregated_residuals, orthog_residual, mv_split_residual, gated_multi_residual), 'gate_residual, attn_aggregated_residuals, orthog_residual, mv_split_residual, and gated_multi_residual are mutually exclusive'

        self.residual_attn = residual_attn
        self.cross_residual_attn = cross_residual_attn
        assert not (flash_attn and (residual_attn or cross_residual_attn)), 'flash attention is not compatible with residual attention'

        self.cross_attend = cross_attend

        # determine norm

        assert at_most_one_of(use_scalenorm, use_rmsnorm, use_dynamic_tanh, use_derf, use_simple_rmsnorm, use_adaptive_layernorm, use_adaptive_rmsnorm), 'you can only use either scalenorm, rmsnorm, adaptive layernorm, adaptive rmsnorm, or simple rmsnorm'

        norm_need_condition = False
        dim_condition = default(dim_condition, dim)
        dim_condition_mult = 1

        if adaptive_condition_mlp:
            dim_condition_mult = adaptive_condition_mlp_expansion

        if use_scalenorm:
            norm_class = ScaleNorm
        elif use_rmsnorm:
            norm_class = RMSNorm
        elif use_simple_rmsnorm:
            norm_class = SimpleRMSNorm
        elif use_dynamic_tanh:
            assert pre_norm, 'dynamic tanh norm only tested for pre-norm'
            norm_class = partial(DynamicTanh, init_alpha = dynamic_tanh_init_alpha)
        elif use_derf:
            norm_class = Derf
        elif use_adaptive_layernorm:
            norm_need_condition = True
            norm_class = partial(AdaptiveLayerNorm, dim_condition = dim_condition * dim_condition_mult)
        elif use_adaptive_rmsnorm:
            norm_need_condition = True
            norm_class = partial(AdaptiveRMSNorm, dim_condition = dim_condition * dim_condition_mult)
        else:
            norm_class = LayerNorm

        def norm_fn_for_dim(layer_dim):
            fn = partial(norm_class, layer_dim)

            if not norm_need_condition and norm_add_unit_offset:
                # researcher Ohad Rubin shares in a blog post by adding an offset to gammas, they can be subjected to weight decay safely
                fn = partial(fn, unit_offset = True)

            return fn

        norm_fn = norm_fn_for_dim(dim)

        self.norm_need_condition = norm_need_condition
        self.dim_condition = dim_condition

        # determine default block layer type order

        if cross_attend and not only_cross:
            default_block = ('a', 'c', 'f')
        elif cross_attend and only_cross:
            default_block = ('c', 'f')
        else:
            default_block = ('a', 'f')

        if macaron:
            default_block = ('f',) + default_block

        if only_attn:
            default_block = tuple(filter(not_equals('f'), default_block))

        # determine post branch wrapper

        assert at_most_one_of(use_layerscale, use_adaptive_layerscale)

        post_branch_fn = None
        post_branch_fn_needs_condition = False

        if use_layerscale:
            post_branch_fn = partial(LayerScale, dim = dim, init_value = layerscale_init_value)
        elif use_adaptive_layerscale:
            post_branch_fn = partial(AdaptiveLayerScale, dim = dim, dim_condition = dim_condition * dim_condition_mult)
            post_branch_fn_needs_condition = True

        self.post_branch_fn_needs_condition = post_branch_fn_needs_condition

        if exists(post_branch_fn) and not post_branch_fn_needs_condition and norm_add_unit_offset:
            post_branch_fn = partial(post_branch_fn, unit_offset = True)

        # setup mlp for conditioning

        self.need_condition = norm_need_condition or post_branch_fn_needs_condition

        self.adaptive_mlp = Identity()

        if self.need_condition and adaptive_condition_mlp:
            self.adaptive_mlp = nn.Sequential(
                LinearNoBias(dim_condition, dim_condition * dim_condition_mult),
                nn.SiLU()
            )

        # zero init

        if zero_init_branch_output:
            attn_kwargs = {**attn_kwargs, 'zero_init_output':  True}
            ff_kwargs = {**ff_kwargs, 'zero_init_output':  True}

        # setup weight tying, which is a special case of `layer_execute_order`

        assert not (exists(layers_execute_order) and exists(custom_layers) and exists(depth)), 'depth should not be passed in if using custom layers and custom layer execution order'

        assert not (weight_tie_layers and any([*map(exists, (custom_layers, par_ratio, sandwich_coef))]))

        assert not (only_attn and (exists(layers_execute_order) or unet_skips)), '`only_attn` is not compatible with an explicit `layers_execute_order` or `unet_skips`'
        assert not (only_attn and exists(custom_layers) and 'f' in custom_layers), '`only_attn` is not compatible with feedforward layers in `custom_layers`'

        if weight_tie_layers:
            assert exists(depth), 'depth must be passed in with `weight_tie_layers` = True'
            assert not exists(layers_execute_order)
            layers_execute_order = tuple(range(len(default_block))) * depth
            depth = 1

        # calculate layer block order

        len_default_block = 1

        if exists(custom_layers):
            layer_types = custom_layers
        elif exists(par_ratio):
            par_depth = depth * len(default_block)
            assert 1 < par_ratio <= par_depth, 'par ratio out of range'
            default_block = tuple(filter(not_equals('f'), default_block))
            par_attn  = par_depth // par_ratio
            depth_cut = par_depth * 2 // 3  # 2 / 3 attention layer cutoff suggested by PAR paper
            par_width = (depth_cut + depth_cut // par_attn) // par_attn
            assert len(default_block) <= par_width, 'default block is too large for par_ratio'
            par_block = default_block + ('f',) * (par_width - len(default_block))
            par_head = par_block * par_attn
            layer_types = par_head + ('f',) * (par_depth - len(par_head))
        elif exists(sandwich_coef):
            assert sandwich_coef > 0 and sandwich_coef <= depth, 'sandwich coefficient should be less than the depth'
            layer_types = ('a',) * sandwich_coef + default_block * (depth - sandwich_coef) + ('f',) * sandwich_coef
        else:
            assert exists(depth), '`depth` must be passed in for `Decoder` or `Encoder`'
            layer_types = default_block * depth
            len_default_block = len(default_block)

        # filter out any feedforward layers from `par_ratio` or `sandwich_coef` (default block already filtered above)

        if only_attn:
            layer_types = tuple(filter(not_equals('f'), layer_types))

        self.has_custom_layer_types = exists(custom_layers) or exists(par_ratio) or exists(sandwich_coef)
        self.len_default_block = len_default_block

        self.layer_types = layer_types
        self.layers_execute_order = default(layers_execute_order, tuple(range(len(layer_types))))

        # variable width - each block reads from / writes to a prefix of a shared residual stream
        # https://arxiv.org/abs/2606.18246

        self.has_variable_width = exists(variable_width) and variable_width is not False
        num_blocks = len(layer_types) // len_default_block

        if not self.has_variable_width:
            self.layer_dims = (dim,) * len(layer_types)
            self.residual_dim = dim
        else:
            assert not weight_tie_layers, 'variable width cannot be used with `weight_tie_layers`'
            assert not unet_skips, 'variable width cannot be used with `unet_skips`'
            assert not integrate_layers, 'variable width cannot be used with `integrate_layers`'
            assert not attn_aggregated_residuals, 'variable width cannot be used with `attn_aggregated_residuals`'
            assert not add_value_residual, 'variable width cannot be used with `add_value_residual`'
            assert not residual_attn, 'variable width cannot be used with `residual_attn`'
            assert not cross_residual_attn, 'variable width cannot be used with `cross_residual_attn`'
            assert not qkv_receive_diff_residuals, 'variable width cannot be used with `qkv_receive_diff_residuals`'
            assert not sandwich_coef, 'variable width cannot be used with `sandwich_coef`'
            assert not exists(attn_kwargs.get('dim_out')), 'variable width cannot be used with `attn_dim_out`'
            assert not exists(cross_attn_kwargs.get('dim_out')), 'variable width cannot be used with `cross_attn_dim_out`'
            assert not exists(ff_kwargs.get('dim_out')), 'variable width cannot be used with `ff_dim_out`'

            if isinstance(variable_width, (tuple, list)):
                config = dict()
                widths = variable_width
            else:
                assert variable_width is True or isinstance(variable_width, dict), 'variable_width must be a bool, dict, or tuple of block widths'
                config = variable_width if isinstance(variable_width, dict) else dict()
                widths = config.get('widths')

            if not exists(widths):
                ff_mult = ff_kwargs.get('mult', 4)
                ff_glu = ff_kwargs.get('glu', False)

                assert not isinstance(ff_mult, (tuple, list)), 'variable width cannot be used with a schedule of ff multipliers'
                assert not isinstance(ff_glu, (tuple, list)), 'variable width cannot be used with a schedule of ff glu settings'

                widths = variable_width_schedule(
                    dim = dim,
                    depth = num_blocks,
                    bottleneck_layer_ratio = config.get('bottleneck_layer_ratio', 0.75),
                    bottleneck_width_ratio = config.get('bottleneck_width_ratio', 0.3),
                    expansion_factor = ff_mult,
                    num_mlp_projections = 3 if ff_glu else 2,
                    round_to = default(config.get('round_to'), dim_head)
                )

            widths = tuple(widths)

            assert len(widths) == num_blocks, f'expected {num_blocks} block widths but received {len(widths)}'
            assert all(w > 0 and divisible_by(w, dim_head) for w in widths), f'all widths must be divisible by the attention head dimension {dim_head}'

            self.layer_dims = tuple(w for w in widths for _ in range(len_default_block))
            self.residual_dim = max(dim, *widths)

        self.stream_emb = nn.Parameter(torch.zeros(num_residual_streams, self.residual_dim)) if num_residual_streams > 1 else None

        assert all([i < len(self.layer_types) for i in self.layers_execute_order])

        self.num_attn_layers = len(list(filter(equals('a'), layer_types)))
        self.num_cross_attn_layers = len(list(filter(equals('c'), layer_types)))
        self.num_ff_layers = len(list(filter(equals('f'), layer_types)))

        # set the depth

        depth = default(depth, len(self.layers_execute_order))
        self.depth = depth

        # depth scaling for residuals (Yang et al. / Noci et al.)
        # boolean `depth_scale_residual` scales the residual branch output projections at init (as in the olmo 'mitchell' init)
        # while a float value scales the branch output at runtime

        depth_scale_branch_output = isinstance(depth_scale_residual, bool) and depth_scale_residual and not attn_aggregated_residuals

        residual_scale = None

        if attn_aggregated_residuals:
            residual_scale = 1.
        elif isinstance(depth_scale_residual, (int, float)) and not isinstance(depth_scale_residual, bool):
            residual_scale = float(depth_scale_residual)
        elif isinstance(scale_residual, (int, float)) and not isinstance(scale_residual, bool):
            residual_scale = float(scale_residual)

        self.depth_scale_residual = depth_scale_branch_output
        self.residual_scale = residual_scale

        maybe_scale_output = maybe(partial(Scale, residual_scale)) if (exists(residual_scale) and residual_scale != 1.) else identity

        # stochastic depth

        self.layer_dropouts = cast_tuple(layer_dropout, len(layer_types))

        # structured dropout for cross attending

        self.cross_attn_tokens_dropout = cross_attn_tokens_dropout

        # calculate token shifting

        shift_tokens = cast_tuple(shift_tokens, len(layer_types))

        # optional soft clamping just before the final norm
        # used in gemma 2

        self.softclamp_output = softclamp_output
        self.softclamp_output_value = softclamp_output_value

        # whether it has post norm

        # final norm kept, always for gated multi residual

        keep_final_norm = (pre_norm and pre_norm_has_final_norm) or gated_multi_residual

        if exists(final_norm):
            self.final_norm = final_norm if isinstance(final_norm, Module) else final_norm(dim)
        else:
            self.final_norm = norm_fn() if keep_final_norm else Identity()

        self.final_norm_need_condition = norm_need_condition and isinstance(self.final_norm, (AdaptiveLayerNorm, AdaptiveRMSNorm))

        # whether unet or not

        self.unet_skips = unet_skips
        num_skips = num_blocks // 2

        assert not (unet_skips and num_skips == 0), 'must have depth of at least 2 for unet skip connections'

        skip_indices = [i * len_default_block for i in range(num_skips)]

        self.skip_combines = ModuleList([])

        # whether there is reinjection of input at every layer

        self.reinject_input = reinject_input
        self.reinject_input_proj = nn.Linear(self.residual_dim, self.residual_dim, bias = False) if reinject_input else None
        self.learned_reinject_input_gate = nn.Linear(self.residual_dim, 1, bias = False) if learned_reinject_input_gate else None

        # add the value from the first self attention block to all latter projected self attention values as a residual

        self.add_value_residual = add_value_residual

        is_first_self_attn = True
        learned_value_residual_mix &= add_value_residual

        attn_kwargs.pop('inverted_attention', None)

        # inverted attention
        # https://openreview.net/forum?id=WgQZNoQ5AB

        cross_attn_inverted_attentions = cast_tuple(cross_attn_kwargs.pop('inverted_attention', False), self.num_cross_attn_layers)

        if causal and any(cross_attn_inverted_attentions):
            logger.warning('causal attention is not compatible with inverted cross attention')

        cross_attn_inverted_attention_iter = iter(cross_attn_inverted_attentions)

        # prepare kwargs iterators
        # deferred until here so explicitly popped kwargs are removed

        def create_layer_kwargs_iter(kwargs, length):
            return iter([{k: (v[i] if isinstance(v, tuple) and len(v) == length else v) for k, v in kwargs.items()} for i in range(length)])

        attn_kwargs_for_cross = {k: v for k, v in attn_kwargs.items() if not k.startswith('orthog_projected_values') and not (isinstance(v, tuple) and len(v) == self.num_attn_layers)}
        cross_attn_kwargs_merged = {**attn_kwargs_for_cross, **cross_attn_kwargs}

        attn_kwargs_iter = create_layer_kwargs_iter(attn_kwargs, self.num_attn_layers)
        cross_attn_kwargs_iter = create_layer_kwargs_iter(cross_attn_kwargs_merged, self.num_cross_attn_layers)
        ff_kwargs_iter = create_layer_kwargs_iter(ff_kwargs, self.num_ff_layers)

        # iterate and construct layers

        for ind, (layer_type, layer_shift_tokens) in enumerate(zip(self.layer_types, shift_tokens)):

            # `ind` is the index of each module - attention, feedforward, cross attention
            # but `block_ind` refers to the typical enumeration of a transformer block (attn + ff + [optional] cross attn)

            block_begin = divisible_by(ind, len_default_block)
            block_ind = ind // len_default_block

            # per-block width

            layer_dim = self.layer_dims[ind]
            layer_heads = heads if not self.has_variable_width else layer_dim // dim_head

            # depth of the current residual branch, for the depth scaled output projection init

            output_proj_depth = (block_ind + 1) if depth_scale_branch_output else None

            # attention, cross attention, feedforward

            layer_qkv_receives_diff_view = layer_type == 'a' and qkv_receive_diff_residuals and not (is_first_self_attn and integrate_layers)

            if layer_type == 'a':
                self_attn_learned_value_residual = learned_value_residual_mix and not is_first_self_attn

                layer = Attention(layer_dim, heads = layer_heads, causal = causal, qkv_receive_diff_residuals = layer_qkv_receives_diff_view, learned_value_residual_mix = self_attn_learned_value_residual, rotate_num_heads = rotate_num_heads, output_proj_depth = output_proj_depth, **next(attn_kwargs_iter))
                self.has_rel_pos_emb_max_past |= exists(layer.rel_pos_emb_max_past)
                is_first_self_attn = False

            elif layer_type == 'c':
                layer_cross_attn_kwargs = next(cross_attn_kwargs_iter)

                if self.has_variable_width:
                    # cross attention reads the base-width context unless explicitly overridden
                    layer_cross_attn_kwargs = dict(dim_context = self.dim, **layer_cross_attn_kwargs)

                layer = Attention(layer_dim, heads = layer_heads, inverted_attention = next(cross_attn_inverted_attention_iter), output_proj_depth = output_proj_depth, **dict(layer_cross_attn_kwargs, kv_res_heads = 1))

            elif layer_type == 'f':
                layer = FeedForward(layer_dim, output_proj_depth = output_proj_depth, **next(ff_kwargs_iter))
                layer = layer if not macaron else Scale(0.5, layer)

            else:
                raise Exception(f'invalid layer type {layer_type}')

            layer_res_heads = layer.res_heads if isinstance(layer, Attention) else 1

            if layer_shift_tokens > 0:
                shift_range_upper = layer_shift_tokens + 1
                shift_range_lower = -layer_shift_tokens if not causal else 0
                layer = ShiftTokens(range(shift_range_lower, shift_range_upper), layer)

            if exists(post_branch_fn):
                layer = partial(post_branch_fn, dim = layer_dim)(layer)

            layer = maybe_scale_output(layer)

            layer_integrate = None

            if integrate_layers:
                num_layer_hiddens = ind + 1
                layer_integrate_num_view = 3 if layer_qkv_receives_diff_view else 1

                layer_integrate = DynamicLIMe(layer_dim, num_layer_hiddens, num_views = layer_integrate_num_view, use_softmax = layer_integrate_use_softmax)

            elif attn_aggregated_residuals:
                layer_integrate_num_view = 3 if layer_qkv_receives_diff_view else 1
                layer_integrate = AttentionResidual(
                    layer_dim,
                    num_views = layer_integrate_num_view,
                    heads = layer_res_heads,
                    **attn_aggregated_residual_kwargs
                )

            if gated_multi_residual:
                residual_fn = partial(GatedMultiResidual, num_residual_streams = num_residual_streams)

                if layer_type == 'a' and hyper_conn_produce_diff_views:
                    residual_fn = partial(residual_fn, num_input_views = 3)

            elif has_hyper_connections:
                residual_fn = partial(HyperConnection, num_residual_streams = num_residual_streams, sinkhorn_iters = hyper_conn_sinkhorn_iters)

                if layer_type == 'a' and hyper_conn_produce_diff_views:
                    residual_fn = partial(residual_fn, num_input_views = 3)

            elif gate_residual:
                residual_fn = GRUGating
            elif orthog_residual:
                residual_fn = OrthogonalResidualUpdate
            elif mv_split_residual:
                residual_fn = partial(MVSplitResidualUpdate, causal = causal)
            else:
                residual_fn = Residual

            residual = residual_fn(layer_dim, layer_index = ind, scale_residual = scale_residual, scale_residual_constant = scale_residual_constant, **residual_fn_kwargs)

            # handle unet skip connection

            skip_combine = None
            is_latter_half = block_begin and block_ind >= (num_blocks / 2)

            if self.unet_skips and is_latter_half:
                skip_combine = ConcatCombine(dim, skip_indices.pop())

            # all normalizations of the layer

            layer_norm_fn = norm_fn_for_dim(layer_dim)

            pre_branch_norm = layer_norm_fn() if pre_norm else None
            post_branch_norm = layer_norm_fn() if sandwich_norm else None
            post_main_norm = layer_norm_fn() if (not pre_norm or self.pre_and_post_norm) else None

            norms = ModuleList([
                pre_branch_norm,
                post_branch_norm,
                post_main_norm
            ])

            self.skip_combines.append(skip_combine)

            self.layer_integrators.append(layer_integrate)

            self.layers.append(ModuleList([
                norms,
                layer,
                residual
            ]))

        # optional causal sequence conditioners (`x_transformers/causal_seq_cond.py`)

        has_seq_cond = any(map(exists, (seq_cond, attn_seq_cond, ff_seq_cond)))
        assert not (has_seq_cond and not causal), 'sequence conditioners are only supported for causal `Decoder` layers'

        self.seq_cond_router = SeqCondRouter(
            layers = self.layers,
            layer_types = self.layer_types,
            layer_dims = self.layer_dims,
            len_default_block = len_default_block,
            seq_cond = seq_cond,
            attn_seq_cond = attn_seq_cond,
            ff_seq_cond = ff_seq_cond,
            every = seq_cond_every,
            attn_every = attn_seq_cond_every,
            ff_every = ff_seq_cond_every,
            scale_groups = seq_cond_scale_groups,
            attn_scale_groups = attn_seq_cond_scale_groups,
            ff_scale_groups = ff_seq_cond_scale_groups
        ) if has_seq_cond else None

        # determine whether can cache kv

        self.can_cache_kv = all([module.can_cache_kv for module in self.modules() if isinstance(module, Attention)])

        # causal mv split residual needs the prefix mean, which is not part of the kv cache

        self.can_cache_kv &= not (mv_split_residual and causal)

    def attn_qk_clip_(
        self,
        intermediates: LayerIntermediates,
        tau = 100.
    ):
        # pairs up the attention intermediates with each attention module and does qk clip proposed by kimi team

        attn_layers = [layer for (_, layer, _), layer_type in zip(self.layers, self.layer_types) if layer_type in ('a', 'c')]
        attn_intermeds = intermediates.attn_intermediates

        assert len(attn_layers) == len(attn_intermeds)

        for attn_layer, attn_inter in zip(attn_layers, attn_intermeds):
            attn_layer.qk_clip_(attn_inter, tau = tau)

    def muon_parameters(self):
        params = []

        for m in self.modules():
            if not isinstance(m, (Attention, FeedForward)):
                continue

            params.extend(list(m.muon_parameters()))

        return params

    def forward(
        self,
        x,
        context = None,
        mask = None,
        context_mask = None,
        attn_mask = None,
        self_attn_kv_mask = None,
        mems = None,
        mem_masks = None,
        seq_start_pos: Tensor | None = None,
        seq_pos_offset = None,
        cache: LayerIntermediates | None = None,
        input_not_include_cache = False,
        cache_age = 1,
        return_hiddens = False,
        return_gumbel_log_probs = False,
        rotary_pos_emb = None,
        polar_pos_emb = None,
        pos = None,
        context_pos = None,
        attn_bias = None,
        deep_embeds_and_ids: tuple[nn.Parameter, Tensor] | None = None,
        self_attn_additional_kv: (
            LayerIntermediates |
            list[tuple[Tensor, Tensor]]
            | None
        ) = None,
        additional_kv_mask = None,
        detach_additional_kv = False,
        route_additional_kv_to_top = True,
        condition = None,
        in_attn_cond = None, # https://arxiv.org/abs/2105.04090
        layers_execute_order: tuple[int, ...] | None = None,
        repeat_blocks: RepeatBlocks | None = None,
        self_attn_kv_residuals: Tensor | None = None,
        cross_attn_kv_residuals: Tensor | None = None,
        flash_pack_seq_kwargs = None,
        flash_pack_seq_context_kwargs = None,
        causal = None,
        transform_block_inputs: dict[int, Callable] | Callable | None = None,
        cross_attn_mask = None,
        cross_attn_attn_mask = None,
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
        cross_attn_grad_mask = None,
        cross_attn_grad_mask_q = None,
        cross_attn_grad_mask_k = None,
        cross_attn_grad_mask_v = None,
        cross_attn_grad_mask_bias = None
    ):
        assert not (self.cross_attend ^ exists(context)), 'context must be passed in if cross_attend is set to True'
        assert not (exists(condition) ^ self.need_condition), 'condition needs to be passed in if using adaptive layernorm or vice versa'
        assert not (exists(flash_pack_seq_kwargs) and (exists(attn_mask) or exists(mask))), 'attn_mask or mask cannot be used with flash block masking'
        assert not (exists(flash_pack_seq_context_kwargs) and (exists(context_mask))), 'context_mask cannot be used with flash block masking'
        assert not (self.training and self.cross_attn_tokens_dropout > 0. and exists(context_pos)), 'context_pos cannot be used with cross_attn_tokens_dropout'

        # variable width - pad input to the global residual stream width

        if self.has_variable_width:
            x = pad_or_truncate_at_dim(x, self.residual_dim)

            if exists(mems):
                mems = [pad_or_truncate_at_dim(mem, self.residual_dim) for mem in mems]

        # expand per cross attention layer values - broadcast if not a tuple / list
        # keyed by layer index so reordering and layer dropout cannot misalign them

        def expand_cross_attn_values(values, name = 'values'):
            values = tuple(values) if isinstance(values, (list, tuple)) else (values,) * self.num_cross_attn_layers
            assert len(values) == self.num_cross_attn_layers, f'expected {self.num_cross_attn_layers} cross attention {name}, received {len(values)}'

            return dict(zip((ind for ind, layer_type in enumerate(self.layer_types) if layer_type == 'c'), values))

        contexts = expand_cross_attn_values(context, 'contexts') if exists(context) else None
        context_masks = expand_cross_attn_values(context_mask, 'context masks') if exists(context_mask) else None

        if exists(contexts) and (self.cross_residual_attn or self.add_value_residual):
            context_lens = {size(t, 'b n d -> n') for t in contexts.values()}
            assert len(context_lens) == 1, 'cross attention contexts must have the same length when using cross residual attention or value residual'

        cross_attn_masks = expand_cross_attn_values(cross_attn_mask, 'masks')
        cross_attn_attn_masks = expand_cross_attn_values(cross_attn_attn_mask, 'attn masks')
        cross_attn_grad_masks = expand_cross_attn_values(cross_attn_grad_mask, 'grad masks')
        cross_attn_grad_masks_q = expand_cross_attn_values(cross_attn_grad_mask_q, 'grad masks q')
        cross_attn_grad_masks_k = expand_cross_attn_values(cross_attn_grad_mask_k, 'grad masks k')
        cross_attn_grad_masks_v = expand_cross_attn_values(cross_attn_grad_mask_v, 'grad masks v')
        cross_attn_grad_masks_bias = expand_cross_attn_values(cross_attn_grad_mask_bias, 'grad masks bias')
        flash_pack_seq_context_kwargs_by_layer = expand_cross_attn_values(flash_pack_seq_context_kwargs, 'flash pack seq context kwargs') if exists(flash_pack_seq_context_kwargs) else None

        return_hiddens |= return_gumbel_log_probs

        # handle seq pos offset if not passed in from wrapper
        # default to 0, but if cache is detected, set appropriate for the relative positional embeddings

        if not exists(seq_pos_offset):
            seq_pos_offset = cache.cache_length if exists(cache) else 0

        # handle condition

        if exists(condition):
            assert condition.shape[-1] == self.dim_condition, f'expected condition dimension of {self.dim_condition} but received {condition.shape[-1]}'

            assert condition.ndim in {2, 3}

            if condition.ndim == 2:
                condition = rearrange(condition, 'b d -> b 1 d')

            condition = self.adaptive_mlp(condition)

        # setup maybe layernorm kwarg

        norm_kwargs = dict()

        if self.norm_need_condition:
            norm_kwargs.update(condition = condition)

        # maybe post branch fn conditioning (DiT paper's ada-ln-zero)

        block_forward_kwargs = dict()

        if self.post_branch_fn_needs_condition:
            block_forward_kwargs.update(condition = condition)

        # initialize accums

        hiddens = []
        layer_hiddens = []
        intermediates = []

        prev_attn = None
        prev_cross_attn = None

        mems = mems.copy() if exists(mems) else [None] * self.num_attn_layers
        mem_masks = mem_masks.copy() if exists(mem_masks) else [None] * self.num_attn_layers

        # keep positions monotonic even when a sliding-window kv cache was truncated

        pos_start = 0
        if exists(cache):
            pos_start = max(0, cache.cache_length - (x.shape[1] + seq_pos_offset - cache_age))

        # handle left padded sequences

        if exists(seq_start_pos):
            seq_arange = arange(pos_start, pos_start + x.shape[-2] + seq_pos_offset, device = x.device, dtype = torch.long)
            left_pad_mask = seq_arange >= seq_start_pos[..., None]

            if exists(self_attn_kv_mask):
                self_attn_kv_mask = self_attn_kv_mask & left_pad_mask
            else:
                self_attn_kv_mask = left_pad_mask

        # rotary or polar positions

        needs_rotary = exists(self.rotary_pos_emb) and not exists(rotary_pos_emb)
        needs_polar = exists(self.polar_pos_emb) and not exists(polar_pos_emb)

        seq_pos = pos

        if (needs_rotary or needs_polar) and not exists(seq_pos):
            maybe_mem = first(mems, None) # todo - handle edge case where different layers get different memory lengths. don't think this will ever come up but who knows
            mem_len = maybe_mem.shape[1] if exists(maybe_mem) else 0

            seq_end = pos_start + size(x, 'b [n] d') + seq_pos_offset
            seq_start = min(pos_start - mem_len, seq_end - 2) if self.has_rel_pos_emb_max_past else (pos_start - mem_len)
            seq_pos = arange(seq_start, seq_end, device = x.device)

            if exists(seq_start_pos):
                seq_pos = seq_pos - seq_start_pos[..., None]

        # rotary positions

        cross_attn_rotary_pos_embs = dict()

        if exists(self.rotary_pos_emb):
            if needs_rotary:
                rotary_pos_emb = self.rotary_pos_emb(seq_pos)

            # allow for rotary positions for context if provided

            if exists(context_pos):
                assert self.cross_attend

                context_positions = expand_cross_attn_values(context_pos, 'context positions')

                cross_attn_rotary_pos_embs = {
                    ind: dict(
                        rotary_pos_emb = rotary_pos_emb,
                        context_rotary_pos_emb = self.rotary_pos_emb(layer_context_pos)
                    )
                    for ind, layer_context_pos in context_positions.items()
                }

        # polar positions

        if needs_polar:
            polar_pos_emb = self.polar_pos_emb(seq_pos)

        # assume cached key / values

        prev_cache_length = 0

        attn_cache = []

        if exists(cache):
            assert self.causal and not exists(attn_mask)

            prev_cache_length = cache.cache_length

            if exists(contexts):
                contexts = {ind: t[:, :0] for ind, t in contexts.items()}

            if cache_age > 0:
                x = x[:, -cache_age:] # for spec decoding, may be greater than 1

                if exists(deep_embeds_and_ids):
                    deep_embeds, token_ids = deep_embeds_and_ids
                    token_ids = token_ids[:, -cache_age:]
                    deep_embeds_and_ids = (deep_embeds, token_ids)

            attn_cache = cache.attn_intermediates

        next_cache_length = x.shape[1]

        iter_attn_cache = iter(attn_cache)

        # handle deep embeds if needed

        deep_embeds = []

        if exists(deep_embeds_and_ids):
            deep_embeds, token_ids = deep_embeds_and_ids
            has_token = token_ids >= 0 # positions without a token (cls, memory, prepended embeds) have an id of -1 and are not scaled
            deep_embeds_across_depth = einx.where('b n, b n l d, -> b n l d', has_token, deep_embeds[token_ids.clamp(min = 0)], 1.)
            deep_embeds = rearrange(deep_embeds_across_depth, 'b n l d -> l b n d')

        deep_embeds_iter = iter(deep_embeds)

        # setup multistreams if needed

        streams = self.num_residual_streams
        is_multistream = streams > 1

        if is_multistream:
            x = einx.add('b n d, s d -> (b s) n d', x, self.stream_emb)

        # get layers to be executed

        layer_variables = (
            self.layer_types,
            self.skip_combines,
            self.layers,
            self.layer_dropouts,
            self.layer_integrators,
            self.layer_dims
        )

        # able to override the layers execution order on forward, for trying to depth extrapolate

        if exists(repeat_blocks):
            assert not exists(layers_execute_order), 'cannot pass both `repeat_blocks` and `layers_execute_order`'
            assert not self.has_custom_layer_types, 'repeat_blocks is only supported for standard block layer typing'

            num_blocks = len(self.layer_types) // self.len_default_block
            layers_execute_order = resolve_repeat_blocks_to_layer_execute_order(repeat_blocks, num_blocks, self.len_default_block)

        layers_execute_order = default(layers_execute_order, self.layers_execute_order)
        layer_variables = tuple(tuple(layer_variable[i] for i in layers_execute_order) for layer_variable in layer_variables)

        # additional self attn key / values - say coming from vlm

        if exists(self_attn_additional_kv) and route_additional_kv_to_top:

            if isinstance(self_attn_additional_kv, LayerIntermediates):
                self_attn_additional_kv = get_cached_kvs(self_attn_additional_kv)

            if detach_additional_kv:
                self_attn_additional_kv = detach_all(self_attn_additional_kv)

            num_self_attns = sum([layer_type == 'a' for layer_type in first(layer_variables)])

            self_attn_additional_kv = self_attn_additional_kv[-num_self_attns:]
            self_attn_additional_kv = [None] * (num_self_attns - len(self_attn_additional_kv)) + self_attn_additional_kv

        iter_self_attn_kv = iter(default(self_attn_additional_kv, ()))

        # derived input for reinjection if needed

        inp_inject = None

        if self.reinject_input:
            assert not exists(in_attn_cond)
            inp_inject = self.reinject_input_proj(x)

        elif exists(in_attn_cond):
            # handle in-attention conditioning, which serves the same purpose of having the network learn the residual
            inp_inject = in_attn_cond if in_attn_cond.ndim == 3 else rearrange(in_attn_cond, 'b d -> b 1 d')

        if exists(inp_inject) and exists(self.learned_reinject_input_gate):
            inp_inject_gate = self.learned_reinject_input_gate(x).sigmoid()
            inp_inject = inp_inject * inp_inject_gate

        # store all hiddens for skips

        skip_hiddens = []

        # for residuals to key value inputs for self and cross attention

        self_attn_kv_residuals_iter = iter((None,))
        cross_attn_kv_residuals_iter = iter((None,))

        if exists(self_attn_kv_residuals):
            if self_attn_kv_residuals.ndim == 3:
                self_attn_kv_residuals = rearrange(self_attn_kv_residuals, '... ->  1 ...')

            self_attn_kv_residuals_iter = iter(self_attn_kv_residuals)

        if exists(cross_attn_kv_residuals):
            if cross_attn_kv_residuals.ndim == 3:
                cross_attn_kv_residuals = rearrange(cross_attn_kv_residuals, '... ->  1 ...')

            cross_attn_kv_residuals_iter = iter(cross_attn_kv_residuals)

        # for value residuals

        first_self_attn_inter = None
        first_cross_attn_inter = None

        # sequence conditioner state

        step_seq_cond, next_seq_cond_caches = self.seq_cond_router.init_forward(cache) if exists(self.seq_cond_router) else (None, None)

        # go through the attention and feedforward layers

        block_hiddens = []

        for ind, (layer_type, skip_combine, (norm, block, residual_fn), layer_dropout, layer_integrator, layer_dim) in enumerate(zip(*layer_variables)):
            is_last = ind == (len(layers_execute_order) - 1)

            block_begin = divisible_by(ind, self.len_default_block)
            block_ind = ind // self.len_default_block
            block_depth = block_ind + 1
            block_end = divisible_by(ind + 1, self.len_default_block) or is_last

            # maybe transform block inputs (for depths > 1)

            if block_begin and block_depth > 1 and exists(transform_block_inputs):
                if isinstance(transform_block_inputs, dict) and block_depth in transform_block_inputs:
                    x = transform_block_inputs[block_depth](x)
                elif callable(transform_block_inputs):
                    x = transform_block_inputs(block_depth, x)

            # handle skip connections

            skip_hiddens.append(x)

            if exists(skip_combine):
                x = skip_combine(x, skip_hiddens)

            # maybe create and route causal sequence conditioner scale / offset

            layer_cond_scale_offset = None
            if exists(step_seq_cond):
                cond_inp = reduce(x[..., :layer_dim], '(b s) n d -> b n d', 'mean', s = streams) if is_multistream else x[..., :layer_dim]
                layer_cond_scale_offset = step_seq_cond(layers_execute_order[ind], cond_inp)

            # layer dropout

            if self.training and layer_dropout > 0. and random() < layer_dropout:
                continue

            if layer_type == 'a':
                if return_hiddens:
                    hiddens.append(x)

                layer_mem = mems.pop(0) if mems else None
                layer_mem_mask = mem_masks.pop(0) if mem_masks else None

            # each block reads / writes the first `layer_dim` coordinates
            # the rest of the residual stream bypasses the block

            x_slice = x[..., :layer_dim]
            x_slice, inner_residual, residual_kwargs = residual_fn.prepare(x_slice)

            layer_hiddens.append(x if self.has_variable_width else x_slice)

            if exists(layer_integrator):
                x_slice = layer_integrator(x_slice, layer_hiddens)

            pre_norm, post_branch_norm, post_main_norm = norm

            if self.need_condition:
                pre_norm = maybe(partial)(pre_norm, **norm_kwargs)
                post_branch_norm = maybe(partial)(post_branch_norm, **norm_kwargs)
                post_main_norm = maybe(partial)(post_main_norm, **norm_kwargs)

            if exists(inp_inject):
                x_slice = x_slice + pad_or_truncate_at_dim(inp_inject, layer_dim)

            if exists(pre_norm):
                x_slice = pre_norm(x_slice)

                if layer_type == 'a' and exists(layer_mem):
                    layer_mem = pre_norm(pad_or_truncate_at_dim(layer_mem, layer_dim))

            block = partial(block, **block_forward_kwargs)

            # handle maybe value residuals

            maybe_self_attn_value_residual = None
            maybe_cross_attn_value_residual = None

            if self.add_value_residual:
                if exists(first_self_attn_inter):
                    maybe_self_attn_value_residual = first_self_attn_inter.values

                if exists(first_cross_attn_inter):
                    maybe_cross_attn_value_residual = first_cross_attn_inter.values

            # forward depending on layer type

            if layer_type == 'a':
                out, inter = block(x_slice, mask = mask, context_mask = self_attn_kv_mask, attn_mask = attn_mask, rel_pos = self.rel_pos, pos = pos, rotary_pos_emb = rotary_pos_emb, polar_pos_emb = polar_pos_emb, additional_key_values = next(iter_self_attn_kv, None), additional_key_value_mask = additional_kv_mask, prev_attn = prev_attn, cache = next(iter_attn_cache, None), cache_pos = prev_cache_length if exists(cache) else None, mem = layer_mem, mem_mask = layer_mem_mask, attn_bias = attn_bias, kv_input_residual = next(self_attn_kv_residuals_iter, None), value_residual = maybe_self_attn_value_residual, cond_scale_offset = layer_cond_scale_offset, flash_pack_seq_kwargs = flash_pack_seq_kwargs, return_intermediates = True, causal = causal, grad_mask = grad_mask, grad_mask_q = grad_mask_q, grad_mask_k = grad_mask_k, grad_mask_v = grad_mask_v, grad_mask_bias = grad_mask_bias)
            elif layer_type == 'c':
                layer_ind = layers_execute_order[ind]

                layer_context = contexts[layer_ind] if exists(contexts) else None
                layer_context_mask = context_masks[layer_ind] if exists(context_masks) else None

                if self.training and self.cross_attn_tokens_dropout > 0.:
                    layer_context, layer_context_mask = dropout_seq(layer_context, layer_context_mask, self.cross_attn_tokens_dropout)

                layer_mask = cross_attn_masks[layer_ind]
                layer_attn_mask = cross_attn_attn_masks[layer_ind]
                layer_flash_pack_seq_kwargs = flash_pack_seq_context_kwargs_by_layer[layer_ind] if exists(flash_pack_seq_context_kwargs_by_layer) else None

                # combine with network-wide padding masks

                if exists(mask):
                    layer_mask = mask if not exists(layer_mask) else mask & layer_mask

                out, inter = block(x_slice, context = layer_context, mask = layer_mask, context_mask = layer_context_mask, attn_mask = layer_attn_mask, prev_attn = prev_cross_attn, cache = next(iter_attn_cache, None), kv_input_residual = next(cross_attn_kv_residuals_iter, None), value_residual = maybe_cross_attn_value_residual, **cross_attn_rotary_pos_embs.get(layer_ind, dict()), flash_pack_seq_kwargs = layer_flash_pack_seq_kwargs, return_intermediates = True, grad_mask = cross_attn_grad_masks[layer_ind], grad_mask_q = cross_attn_grad_masks_q[layer_ind], grad_mask_k = cross_attn_grad_masks_k[layer_ind], grad_mask_v = cross_attn_grad_masks_v[layer_ind], grad_mask_bias = cross_attn_grad_masks_bias[layer_ind])
            elif layer_type == 'f':
                deep_embed = next(deep_embeds_iter, None)
                deep_embed = pad_or_truncate_at_dim(deep_embed, layer_dim) if exists(deep_embed) else None
                out = block(x_slice, mask = mask, deep_embed = deep_embed, cond_scale_offset = layer_cond_scale_offset)

            # store first self or cross attention intermediate for value residual

            if not exists(first_self_attn_inter) and layer_type == 'a':
                first_self_attn_inter = inter

            if not exists(first_cross_attn_inter) and layer_type == 'c':
                first_cross_attn_inter = inter

            if exists(post_branch_norm):
                out = post_branch_norm(out)

            x_slice = residual_fn(out, inner_residual, layer_hiddens = layer_hiddens, mask = mask, **residual_kwargs)

            if layer_type in ('a', 'c') and return_hiddens:
                inter.layer_type = layer_type
                intermediates.append(inter)

            if layer_type == 'a' and self.residual_attn:
                prev_attn = inter.pre_softmax_attn
            elif layer_type == 'c' and self.cross_residual_attn:
                prev_cross_attn = inter.pre_softmax_attn

            if exists(post_main_norm):
                x_slice = post_main_norm(x_slice)

            # carry inactive coordinates forward through the residual stream

            x = cat((x_slice, x[..., layer_dim:]), dim = -1) if layer_dim < self.residual_dim else x_slice

            if block_end:
                block_hiddens.append(x)

        if return_hiddens:
            layer_hiddens.append(x)

        if self.softclamp_output:
            x = softclamp(x, self.softclamp_output_value)

        final_norm = self.final_norm

        if self.final_norm_need_condition:
            final_norm = maybe(partial)(final_norm, **norm_kwargs)

        # take care of multistreams if needed, use sum for now

        if is_multistream:
            x = reduce(x, '(b s) n d -> b n d', 'sum', s = streams)

        # match the embedding width expected by the wrapper

        if self.has_variable_width:
            x = x[..., :self.dim]

        x = final_norm(x)

        if not return_hiddens:
            return x

        if len(block_hiddens) > 0:
            block_hiddens[-1] = x

        if return_gumbel_log_probs:
            for intermeds in intermediates:
                if (
                    not exists(intermeds) or
                    intermeds.layer_type not in ('a', 'c')
                ):
                    continue

                intermeds.log_probs = log_prob_from_hard_attend(intermeds)

        intermediates = LayerIntermediates(
            hiddens = hiddens,
            last_hidden = x,
            attn_intermediates = intermediates,
            layer_hiddens = layer_hiddens,
            block_hiddens = block_hiddens,
            seq_cond_caches = next_seq_cond_caches,
            cache_length = next_cache_length + prev_cache_length
        )

        return x, intermediates

class Encoder(AttentionLayers):
    def __init__(self, **kwargs):
        assert 'causal' not in kwargs, 'cannot set causality on encoder'
        super().__init__(causal = False, **kwargs)

class Decoder(AttentionLayers):
    def __init__(self, **kwargs):
        assert 'causal' not in kwargs, 'cannot set causality on decoder'
        super().__init__(causal = True, **kwargs)

class PrefixDecoder(AttentionLayers):
    def __init__(self, **kwargs):
        assert 'causal' not in kwargs, 'cannot set causality on decoder'
        super().__init__(causal = False, **kwargs)

    def forward(
        self,
        x,
        *args,
        attn_mask = None,
        prefix_attn_len = None,
        **kwargs
    ):
        b, n, device = x.shape[0], x.shape[1], x.device
        causal_mask = torch.ones((n, n), device = device, dtype = torch.bool).triu(1)

        forwarded_mask = ~causal_mask

        if exists(prefix_attn_len):
            if isinstance(prefix_attn_len, int):
                prefix_attn_len = torch.full((b,), prefix_attn_len, device = device)

            prefix_mask = arange(n, device = device) < rearrange(prefix_attn_len, 'b -> b 1 1 1')
            forwarded_mask = forwarded_mask | prefix_mask

        if exists(attn_mask):
            forwarded_mask = forwarded_mask & attn_mask

        return super().forward(x, *args, attn_mask = forwarded_mask, **kwargs)

class CrossAttender(AttentionLayers):
    def __init__(self, **kwargs):
        super().__init__(cross_attend = True, only_cross = True, **kwargs)

class AttentionPool(Module):
    def __init__(
        self,
        dim,
        num_pooled_tokens = 1,
        dim_context = None,
        add_residual = False,
        depth = 1,
        heads = 8,
        dim_head = 64,
        use_transformer_blocks = None,
        squeeze_output = None,
        attn_kwargs: dict = dict()
    ):
        super().__init__()
        dim_context = default(dim_context, dim)

        squeeze_output = default(squeeze_output, False)
        assert not (squeeze_output and num_pooled_tokens > 1)

        use_transformer_blocks = default(use_transformer_blocks, depth > 1)
        assert use_transformer_blocks or depth == 1

        self.has_learned_queries = num_pooled_tokens > 0
        self.queries = nn.Parameter(torch.randn(num_pooled_tokens, dim) * 1e-2) if self.has_learned_queries else None

        if use_transformer_blocks:
            assert not add_residual, 'residual already in effect when doing a full cross attention based transformer for pooling'
            attn_kwargs = {f'attn_{k}': v for k, v in attn_kwargs.items()}

            self.pooler = CrossAttender(dim = dim, cross_attn_dim_context = dim_context, depth = depth, heads = heads, attn_dim_head = dim_head, )
        else:
            self.pooler = Attention(dim = dim, dim_context = dim_context, heads = heads, dim_head = dim_head, **attn_kwargs)

        self.add_residual = add_residual
        self.squeeze_output = squeeze_output

    def forward(self, context, mask = None, queries = None, **kwargs):
        batch = context.shape[0]

        if not exists(queries):
            assert self.has_learned_queries, 'queries must be passed in if num_pooled_tokens was set to 0 at initialization'
            queries = repeat(self.queries, 'n d -> b n d', b = batch)

        pooled = self.pooler(queries, context, context_mask = mask, **kwargs)

        if self.add_residual:
            pooled = pooled + queries

        if self.squeeze_output:
            pooled = rearrange(pooled, 'b 1 d -> b d')

        return pooled

class ViTransformerWrapper(Module):
    def __init__(
        self,
        *,
        image_size: int | tuple[int, int],
        patch_size: int | tuple[int, int],
        attn_layers: Encoder,
        channels = 3,
        num_classes = None,
        post_emb_norm = False,
        num_register_tokens = 0,
        emb_dropout = 0.
    ):
        super().__init__()
        image_height, image_width = cast_tuple(image_size, 2)
        patch_height, patch_width = cast_tuple(patch_size, 2)

        assert divisible_by(image_height, patch_height) and divisible_by(image_width, patch_width), 'image dimensions must be divisible by the patch size'

        dim = attn_layers.dim
        num_patches_h = image_height // patch_height
        num_patches_w = image_width // patch_width
        num_patches = num_patches_h * num_patches_w
        patch_dim = channels * patch_height * patch_width

        self.channels = channels
        self.image_size = (image_height, image_width)
        self.patch_size = (patch_height, patch_width)
        self.patch_grid = (num_patches_h, num_patches_w)

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))

        has_register_tokens = num_register_tokens > 0
        self.has_register_tokens = has_register_tokens

        if has_register_tokens:
            self.register_tokens = nn.Parameter(torch.randn(num_register_tokens, dim))

        self.patch_to_embedding = nn.Sequential(
            LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            LayerNorm(dim)
        )

        self.post_emb_norm = LayerNorm(dim) if post_emb_norm else Identity()
        self.dropout = nn.Dropout(emb_dropout)

        self.attn_layers = attn_layers

        self.mlp_head = nn.Linear(dim, num_classes) if exists(num_classes) else Identity()

    def forward(
        self,
        img,
        return_embeddings = False,
        return_logits_and_embeddings = False
    ):
        b, _, height, width = shape(img, 'b c h w', c = self.channels)
        max_height, max_width = self.image_size
        p1, p2 = self.patch_size

        assert height <= max_height and width <= max_width, f'input dimensions {height} x {width} exceed the configured image size {max_height} x {max_width}'
        assert divisible_by(height, p1) and divisible_by(width, p2), f'input dimensions {height} x {width} must be divisible by the patch size {p1} x {p2}'

        x = rearrange(img, 'b c (h p1) (w p2) -> b h w (p1 p2 c)', p1 = p1, p2 = p2)
        x = self.patch_to_embedding(x)

        _, h, w, _ = x.shape

        max_h, max_w = self.patch_grid
        pos_emb = rearrange(self.pos_embedding, '1 (h w) d -> 1 h w d', h = max_h, w = max_w)
        x = x + pos_emb[:, :h, :w]

        x = rearrange(x, 'b h w d -> b (h w) d')

        x = self.post_emb_norm(x)
        x = self.dropout(x)

        if self.has_register_tokens:
            r = repeat(self.register_tokens, 'n d -> b n d', b = b)
            x, ps = pack((x, r), 'b * d')

        embed = self.attn_layers(x)

        if self.has_register_tokens:
            embed, _ = unpack(embed, ps, 'b * d')

        assert at_most_one_of(return_embeddings, return_logits_and_embeddings)

        if not exists(self.mlp_head) or return_embeddings:
            return embed

        pooled = embed.mean(dim = -2)
        logits = self.mlp_head(pooled)

        if not return_logits_and_embeddings:
            return logits

        return logits, embed

class TransformerBlock(AttentionLayers):
    def __init__(
        self,
        dim,
        *,
        depth = 1,
        pre_norm_has_final_norm = False,
        **kwargs
    ):
        super().__init__(
            dim,
            depth = depth,
            pre_norm_has_final_norm = pre_norm_has_final_norm,
            **kwargs
        )

class TransformerWrapper(Module):
    def __init__(
        self,
        *,
        num_tokens,
        max_seq_len,
        attn_layers: AttentionLayers,
        embed_num_tokens: dict[str, int] = dict(),
        emb_dim = None,
        max_mem_len = 0,
        shift_mem_down = 0,
        emb_dropout = 0.,
        post_emb_norm = False,
        num_memory_tokens = None,
        memory_tokens_interspersed_every = None,
        tie_embedding = False,
        tie_embedding_scale: float | None = None,
        logits_dim = None,
        return_only_embed = False,
        num_output_heads = 1,
        use_abs_pos_emb = True,
        scaled_sinu_pos_emb = False,
        l2norm_embed = False,
        recycling = False,            # from Jumper et al. - Alphafold2
        train_max_recycle_steps = 4,  # saw a benefit for language modeling up to 3 recycling steps, so let's default this to 4
        looped = False,               # the looped LM from Zhu et al. https://arxiv.org/abs/2510.25741
        max_looped_steps = 4,         # they faced instability past 4 steps, but could generalize to 5-8 apparently at inference time
        emb_frac_gradient = 1.,       # GLM-130B and Cogview successfully used this, set at 0.1
        attn_z_loss_weight = 1e-4,
        average_pool_embed = False,
        use_cls_token = False,
        num_cls_tokens = 1,
        attn_pool = False,
        num_pooled_tokens = 1,
        attn_pool_depth = 1,
        dim_pooled_tokens = None,
        squeeze_out_last_dim = False,
        embed_space: str | None = None,
        hyperspherical_embed = False,
        euclidean_embed = False,
        minkowski_embed = False,
        embed_kwargs: dict = dict(),
        token_emb: Module | None = None,
        mixture_of_softmax = False,
        mixture_of_softmax_k = 4,
        sigsoftmax_logits = False,
        logit_space: str | None = None,
        hyperspherical_logits = False,
        euclidean_logits = False,
        minkowski_logits = False,
        logits_head_kwargs: dict = dict(),
        ff_deep_embed = False,
        to_logits: Module | None = None,
        add_continuous_pred_head = False,
        input_not_include_cache = False
    ):
        super().__init__()

        dim = attn_layers.dim
        depth = attn_layers.depth

        emb_dim = default(emb_dim, dim)
        self.emb_dim = emb_dim
        self.num_tokens = num_tokens
        self.num_cls_tokens = num_cls_tokens

        self.max_seq_len = max_seq_len
        self.max_mem_len = max_mem_len
        self.shift_mem_down = shift_mem_down

        self.l2norm_embed = l2norm_embed

        # embedding and logit space resolution

        embed_space, logit_space, embed_kwargs, logits_head_kwargs = resolve_spaces(
            embed_space = embed_space,
            logit_space = logit_space,
            hyperspherical_embed = hyperspherical_embed,
            euclidean_embed = euclidean_embed,
            minkowski_embed = minkowski_embed,
            token_emb = token_emb,
            hyperspherical_logits = hyperspherical_logits,
            euclidean_logits = euclidean_logits,
            minkowski_logits = minkowski_logits,
            to_logits = to_logits,
            tie_embedding = tie_embedding,
            embed_kwargs = embed_kwargs,
            logits_head_kwargs = logits_head_kwargs
        )

        assert not (tie_embedding and emb_dim != dim), f'emb_dim ({emb_dim}) must equal dim ({dim}) when tie_embedding is True'

        self.token_emb = build_token_embedding(
            embed_space,
            emb_dim,
            num_tokens,
            l2norm_embed = l2norm_embed,
            token_emb = token_emb,
            embed_kwargs = embed_kwargs
        )
        self.embed_space = embed_space
        self.logit_space = logit_space
        self.tie_embedding = tie_embedding

        no_abs_pos_emb = max_seq_len == 0 or not (use_abs_pos_emb and not attn_layers.disable_abs_pos_emb)

        if no_abs_pos_emb:
            self.pos_emb = always(0)
        elif scaled_sinu_pos_emb:
            self.pos_emb = ScaledSinusoidalEmbedding(emb_dim)
        else:
            self.pos_emb = AbsolutePositionalEmbedding(emb_dim, max_seq_len, l2norm_embed = l2norm_embed)

        # additional embeddings - say type embedding from BERT

        self.embeds = None

        if len(embed_num_tokens) > 0:
            self.embeds = ModuleDict({f'{name}_embed': nn.Embedding(num_tokens, emb_dim) for name, num_tokens in embed_num_tokens.items()})

        # deep embed

        # credit goes to Braden Koszarsky for first devising value embeddings in nanogpt-speedrun project
        # then Bo Peng for coming up with this alternate design in feedforward for RWKV 8
        # improvements were clearest to me (on my toy setup) with multiplying on output of feedforward, will try with attention at future date

        self.ff_deep_embed = None
        if ff_deep_embed:
            self.ff_deep_embed = nn.Parameter(torch.ones(num_tokens, depth, dim))

        # fraction of the gradient that should go to the embedding, https://arxiv.org/abs/2105.13290

        self.emb_frac_gradient = emb_frac_gradient

        self.post_emb_norm = LayerNorm(emb_dim) if post_emb_norm else Identity()
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.project_emb = nn.Linear(emb_dim, dim) if emb_dim != dim else Identity()
        self.attn_layers = attn_layers

        self.init_()

        assert num_output_heads > 0

        assert at_most_one_of(average_pool_embed, use_cls_token)

        # either recycling or looped

        assert at_most_one_of(recycling, looped)

        # maybe recycling recurrent depth - à la alphafold2

        self.recycling = recycling
        self.recycled_proj = LinearNoBias(dim, dim) if recycling else None

        self.train_max_recycle_steps = train_max_recycle_steps

        # maybe looped lm recurrent depth

        assert not (looped and not attn_layers.pre_and_post_norm), '`pre_and_post_norm` should be turned on for looped lm'

        self.looped = looped
        self.exit_gate = LinearNoBias(dim, 1) if looped else None

        self.train_max_looped_steps = max_looped_steps

        # either cls token or attn pool, but not both

        assert not (use_cls_token and attn_pool)

        # classic cls token from the bert days

        self.cls_token = None

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(num_cls_tokens, dim))
            nn.init.normal_(self.cls_token, std = 0.02)

        # attn pool

        self.attn_pool = None

        if attn_pool:
            self.attn_pool = AttentionPool(dim = default(dim_pooled_tokens, dim), dim_context = dim, num_pooled_tokens = num_pooled_tokens, depth = attn_pool_depth, heads = self.attn_layers.attn_heads, dim_head = self.attn_layers.attn_dim_head)

        # whether to average pool the embed (`global average pool`)

        self.average_pool_embed = average_pool_embed

        # output type

        self.output_is_log_prob = mixture_of_softmax

        self.to_mixture = None
        self.combine_mixture = None

        if mixture_of_softmax:
            assert num_output_heads == 1

            self.to_mixture = Sequential(
                LinearNoBias(dim, dim * mixture_of_softmax_k),
                Rearrange('... (k d) -> ... k d', k = mixture_of_softmax_k)
            )

            self.combine_mixture = LinearNoBias(dim, mixture_of_softmax_k)

        # sig softmax

        self.sigsoftmax_logits = sigsoftmax_logits

        # output head, usually to logits of num_tokens

        logits_dim = default(logits_dim, num_tokens)

        self.has_multiple_heads = num_output_heads > 1
        self.tie_embedding_scale = default(tie_embedding_scale, dim ** -0.5) if (tie_embedding and logit_space == 'linear') else tie_embedding_scale

        self.to_logits = build_logits_head(
            logit_space,
            dim,
            logits_dim,
            num_tokens = num_tokens,
            token_emb = self.token_emb,
            to_logits = to_logits,
            tie_embedding = tie_embedding,
            tie_embedding_scale = tie_embedding_scale,
            num_output_heads = num_output_heads,
            return_only_embed = return_only_embed,
            logits_head_kwargs = logits_head_kwargs
        )

        # add a head that predicts the embedding of the next step

        self.add_continuous_pred_head = add_continuous_pred_head

        if add_continuous_pred_head:

            self.to_next_embed_pred = nn.Sequential(
                LinearNoBias(dim, dim),
                nn.SiLU(),
                LinearNoBias(dim, dim)
            )

        # memory tokens (like [cls]) from Memory Transformers paper

        num_memory_tokens = default(num_memory_tokens, 0)
        self.num_memory_tokens = num_memory_tokens

        if num_memory_tokens > 0:
            self.memory_tokens = nn.Parameter(torch.randn(num_memory_tokens, dim))

        self.memory_tokens_interspersed_every = memory_tokens_interspersed_every

        # squeeze out last dimension if possible

        self.squeeze_out_last_dim = squeeze_out_last_dim

        # whether can do cached kv decoding

        self.can_cache_kv = self.num_memory_tokens == 0 and not recycling and self.attn_layers.can_cache_kv
        self.can_cache_kv_outside_max_seq_len = no_abs_pos_emb

        # when cache is received, whether the input also includes the past to be excised off

        self.input_not_include_cache = input_not_include_cache

    def init_(self):
        if hasattr(self.token_emb, 'init_'):
            self.token_emb.init_()

        if self.l2norm_embed:
            if not isinstance(self.pos_emb, always):
                nn.init.normal_(self.pos_emb.emb.weight, std = 1e-5)

    def attn_qk_clip_(
        self,
        intermediates: LayerIntermediates,
        tau = 100.
    ):
        self.attn_layers.attn_qk_clip_(intermediates, tau = tau)

    def muon_parameters(self):
        return self.attn_layers.muon_parameters()

    def forward(
        self,
        x,
        return_embeddings = False,
        return_logits_and_embeddings = False,
        return_intermediates = False,
        return_embeddings_and_intermediates = False,
        return_logit_entropies = False,
        return_next_embed_pred = False,
        mask = None,
        return_mems = False,
        return_attn = False,
        mems = None,
        mem_masks = None,
        detach_mems = True,
        recycle_steps = None,
        looped_steps = None,
        max_looped_steps = None,
        looped_pred_all_logits = None,
        looped_inference = False,
        looped_exit_prob_threshold = 0.9,
        pos = None,
        prepend_embeds = None,
        prepend_mask = None,
        excise_prepend_embeds = False,
        embed_ids: dict[str, Tensor] = dict(),
        sum_embeds = None,
        transform_token_embeds = None,
        transform_block_inputs: dict[int, Callable] | Callable | None = None,
        return_attn_z_loss = False,
        attn_z_loss_weight = 1e-4,
        seq_start_pos = None,
        cache: LayerIntermediates | None = None,
        input_not_include_cache = None,
        token_emb_kwargs = dict(),
        to_logits_kwargs = dict(),
        **kwargs,
    ):

        input_not_include_cache = default(input_not_include_cache, self.input_not_include_cache)

        # if sequence is None, auto create an empty one if `prepend_embeds` was supplied

        if not exists(x):
            assert exists(prepend_embeds)
            x = prepend_embeds.new_empty((prepend_embeds.shape[0], 0), dtype = torch.long)

        # shapes and variables

        b, n, device, token_ids, num_mems, has_memory_tokens, emb_frac_gradient, orig_mask = x.shape[0], x.shape[1], x.device, x, self.num_memory_tokens, self.num_memory_tokens > 0, self.emb_frac_gradient, mask

        return_hiddens = return_mems | return_attn | return_intermediates | return_attn_z_loss | return_embeddings_and_intermediates
        return_embeddings = return_embeddings | (not exists(self.to_logits)) | return_embeddings_and_intermediates

        # take care of position embedding offsets in the presence of cache and sequence is less than cache length (not full sequence)

        seq_pos_offset = 0

        if exists(cache) and input_not_include_cache:
            seq_pos_offset = cache.cache_length

        # absolute positional embedding

        external_pos_emb = exists(pos) and pos.dtype != torch.long
        pos_emb = self.pos_emb(x, pos = pos, seq_start_pos = seq_start_pos, offset = seq_pos_offset) if not external_pos_emb else pos

        # token embeddings, with optional transform callable (e.g. latent fusion in FullBandwidth)

        token_embeds = self.token_emb(x, **token_emb_kwargs)

        # match trunk dtype for float64 embeddings

        if token_embeds.dtype == torch.float64:
            trunk_dtype = first_param_dtype(self.attn_layers)
            if exists(trunk_dtype) and trunk_dtype != torch.float64:
                token_embeds = token_embeds.to(trunk_dtype)

        if exists(transform_token_embeds):
            token_embeds = transform_token_embeds(token_embeds)
        elif exists(transform_block_inputs):
            if isinstance(transform_block_inputs, dict) and 1 in transform_block_inputs:
                token_embeds = transform_block_inputs[1](token_embeds)
            elif callable(transform_block_inputs):
                token_embeds = transform_block_inputs(1, token_embeds)

        x = token_embeds + pos_emb

        # add additional embeddings

        assert not (exists(self.embeds) ^ (len(embed_ids) > 0)), '`embed_num_tokens` must be defined on `TransformerWrapper`'

        if exists(self.embeds):
            assert len(embed_ids) == len(self.embeds)

            for name, embed_id in embed_ids.items():
                embed_key = f'{name}_embed'

                assert embed_key in self.embeds
                embed = self.embeds[embed_key](embed_id)

                x = x + embed

        # for summing embeddings passed externally - needs this for self-conditioning in non-autoregressive training

        if exists(sum_embeds):
            x = x + sum_embeds

        # post embedding norm, purportedly leads to greater stabilization

        x = self.post_emb_norm(x)

        # whether to append embeds, as in PaLI, for image embeddings

        if exists(prepend_embeds):
            prepend_seq, prepend_dim = prepend_embeds.shape[1:]
            assert prepend_dim == x.shape[-1], 'prepended embeddings need to have same dimensions as text model dimensions'

            x = cat((prepend_embeds, x), dim = -2)

            if exists(prepend_mask) or exists(mask):
                mask = default(mask, lambda: torch.ones((b, n), device = device, dtype = torch.bool))
                prepend_mask = default(prepend_mask, lambda: torch.ones((b, prepend_seq), device = device, dtype = torch.bool))

                mask = cat((prepend_mask, mask), dim = -1)

        # whether to reduce the gradient going to the embedding, from cogview paper, corroborated by GLM-130B model

        if emb_frac_gradient < 1:
            assert emb_frac_gradient > 0
            x = x * emb_frac_gradient + x.detach() * (1 - emb_frac_gradient)

        # init embed

        init_embed = x

        # embedding dropout

        x = self.emb_dropout(x)

        x = self.project_emb(x)

        # maybe deep embeds

        deep_embed_ids = None

        if exists(self.ff_deep_embed):
            deep_embed_ids = token_ids

            if exists(prepend_embeds):
                deep_embed_ids = F.pad(deep_embed_ids, (prepend_seq, 0), value = -1)

        # maybe cls token

        if exists(self.cls_token):
            cls_tokens = repeat(self.cls_token, '... -> b ...', b = b)
            x, cls_packed_shape = pack([cls_tokens, x], 'b * d')

            if exists(mask):
                mask = F.pad(mask, (self.num_cls_tokens, 0), value = True)

            if exists(deep_embed_ids):
                deep_embed_ids = F.pad(deep_embed_ids, (self.num_cls_tokens, 0), value = -1)

        # maybe memory / register tokens

        if has_memory_tokens:
            mem_seq = x.shape[-2]
            mem_every = self.memory_tokens_interspersed_every

            if exists(mem_every):
                assert mem_every > 0
                assert isinstance(self.attn_layers, Decoder), 'only for decoder'
                next_seq_len = math.ceil(n / mem_every) * mem_every

                x = pad_at_dim(x, (0, next_seq_len - n), dim = -2, value = 0.)
                x = rearrange(x, 'b (n m) d -> (b n) m d', m = mem_every)

            mem = repeat(self.memory_tokens, 'n d -> b n d', b = x.shape[0])
            x, mem_packed_shape = pack((mem, x), 'b * d')

            # auto-handle masking after appending memory tokens
            if not exists(mem_every) and exists(mask):
                mask = pad_at_dim(mask, (num_mems, 0), dim = -1, value = True)

            if exists(deep_embed_ids):
                if exists(mem_every):
                    deep_embed_ids = F.pad(deep_embed_ids, (0, next_seq_len - n), value = -1)
                    deep_embed_ids = rearrange(deep_embed_ids, 'b (n m) -> (b n) m', m = mem_every)

                deep_embed_ids = F.pad(deep_embed_ids, (num_mems, 0), value = -1)
                deep_embed_ids = rearrange(deep_embed_ids, '(b n) m -> b (n m)', b = b)

            if exists(mem_every):
                x = rearrange(x, '(b n) m d -> b (n m) d', b = b)

        deep_embed_and_ids = (self.ff_deep_embed, deep_embed_ids) if exists(deep_embed_ids) else None

        # handle maybe shifting of memories

        if self.shift_mem_down and exists(mems):
            mems_l, mems_r = mems[:self.shift_mem_down], mems[self.shift_mem_down:]
            mems = [*mems_r, *mems_l]

        # attn layers kwargs

        kwargs = dict(
            **kwargs,
            pos = pos,
            seq_pos_offset = seq_pos_offset,
            seq_start_pos = seq_start_pos,
            input_not_include_cache = input_not_include_cache
        )

        # the attention layers forward

        def _attn_layers_forward(inp, cache = None, **kwargs):
            return self.attn_layers(inp, mask = mask, mems = mems, mem_masks = mem_masks, cache = cache, deep_embeds_and_ids = deep_embed_and_ids, return_hiddens = True, transform_block_inputs = transform_block_inputs, **kwargs)

        # maybe recycling

        if not (self.recycling or self.looped):

            # regular

            attended, intermediates = _attn_layers_forward(x, cache = cache, **kwargs)

        elif self.looped:

            # looped

            is_fixed_looped_steps = exists(looped_steps)

            max_looped_steps = default(looped_steps, max_looped_steps, self.train_max_looped_steps)

            looped_pred_all_logits = default(looped_pred_all_logits, self.training)

            # for looped inference

            cum_exit_prob = 0.
            cum_continue_logprob = 0.

            # when doing looped inference, detect prompt and handle the kv cache in a special manner

            looped_num_tokens = (n - cache.cache_length) if exists(cache) else n
            assert not (looped_inference and exists(cache) and looped_num_tokens > 1), 'when doing looped inference, you must decode one token at a time'

            looped_inference_and_is_prompt = looped_inference and not exists(cache) and looped_num_tokens > 1

            assert not (looped_inference and b > 1), 'looped inference does not support batch sizes greater than 1'

            # looped training

            all_pred_logits = []
            exit_logits = []

            # all intermediates gathered for special prompt recurrent kv cache handling

            all_intermediates = []
            # loop

            for i in range(max_looped_steps):
                is_first = i == 0
                is_last = i == (max_looped_steps - 1)

                # modify the cache if recurrent prompt kv cache present

                if exists(cache) and exists(cache.looped_prompt_kv_cache):
                    loop_prompt_kvs = cache.looped_prompt_kv_cache[i]
                    prompt_kv_len = loop_prompt_kvs[0][0].shape[-2]

                    if is_first:
                        cache = copy(cache)

                    for attn_intermediate, prompt_kv in zip(cache.attn_intermediates, loop_prompt_kvs):
                        kv_cache = attn_intermediate.cached_kv
                        attn_intermediate.cached_kv = tuple(cat((p_kv, kv[..., prompt_kv_len:, :]), dim = -2) for p_kv, kv in zip(prompt_kv, kv_cache))

                # attend

                attended, intermediates = _attn_layers_forward(x, cache = cache, **kwargs)

                # store all intermediates for constructing special prompt kv cache

                all_intermediates.append(intermediates)

                # whether to calculate exit logits

                determine_early_exit = looped_inference and not looped_inference_and_is_prompt and not is_fixed_looped_steps and not is_last

                if not looped_inference or determine_early_exit:
                    layer_exit_logits = self.exit_gate(attended)
                    exit_logits.append(layer_exit_logits)

                # whether to pred all logits

                should_early_exit = False
                should_pred_logits = looped_pred_all_logits

                if determine_early_exit:
                    exit_logprob = F.logsigmoid(layer_exit_logits)
                    continue_logprob = F.logsigmoid(-layer_exit_logits)

                    step_exit_prob = (cum_continue_logprob + exit_logprob).exp()
                    cum_exit_prob += step_exit_prob

                    should_early_exit = cum_exit_prob >= looped_exit_prob_threshold

                    # update for next iteration

                    cum_continue_logprob += continue_logprob

                # predict the logit for this recurrent step

                if should_pred_logits:
                    layer_pred_logits = call_logits_head(self.to_logits, attended)
                    all_pred_logits.append(layer_pred_logits)

                x = attended

                # maybe early exit

                if looped_inference and should_early_exit:
                    break

            # store for training exit logits

            intermediates.exit_logits = exit_logits
            intermediates.all_pred_logits = all_pred_logits

            # keep track of the exit indices

            prev_exit_indices = cache.exit_indices if exists(cache) else None

            exit_indices = tensor([[i]], device = device) # the last index from for loop above
            intermediates.exit_indices = safe_cat((prev_exit_indices, exit_indices), dim = -1)

            # specially handle prompt kv cache as in paper

            if looped_inference_and_is_prompt:
                intermediates.looped_prompt_kv_cache = tuple([attn_inter.cached_kv for attn_inter in inter.attn_intermediates] for inter in all_intermediates)
            elif exists(cache):
                intermediates.looped_prompt_kv_cache = cache.looped_prompt_kv_cache

        elif self.recycling:

            # recycling

            recycle_steps = default(recycle_steps, (randrange(self.train_max_recycle_steps) + 1) if self.training else None)
            assert exists(recycle_steps) and recycle_steps > 0, '`recycle_steps` must be provided on forward if recycling is turned on and not training'

            for i in range(recycle_steps):
                first_step = i == 0
                last_step = i == (recycle_steps - 1)

                context = nullcontext if last_step else torch.no_grad

                with context():
                    maybe_recycled = self.recycled_proj(attended.detach()) if not first_step else 0.

                    attended, intermediates = _attn_layers_forward(x + maybe_recycled, cache = cache, **kwargs)

        x = attended

        # handle memories post-attention

        if has_memory_tokens:
            if exists(mem_every):
                x = rearrange(x, 'b (n m) d -> (b n) m d', m = (mem_every + num_mems))

            mem, x = unpack(x, mem_packed_shape, 'b * d')

            intermediates.memory_tokens = mem

            if exists(mem_every):
                x = rearrange(x, '(b n) m d -> b (n m) d', b = b)

            x = x[:, :mem_seq]

        # store last layer hiddens, for access in case of cls token or attention pooling

        intermediates.last_layer_hiddens = x

        # store initial embed

        intermediates.initial_embeds = init_embed

        # global average pool

        if self.average_pool_embed:
            x = masked_mean(x, mask = orig_mask, dim = 1)

        # cls token(s)

        if exists(self.cls_token):
            x, last_layer_hiddens = unpack(x, cls_packed_shape, 'b * d')

            intermediates.last_layer_hiddens = last_layer_hiddens

            if x.shape[1] == 1:
                x = rearrange(x, 'b 1 d -> b d')  # Remove sequence dimension if num_cls_tokens=1 to keep previous behavior

        # attention pool

        is_encoder = not self.attn_layers.causal
        return_pooled_tokens = exists(self.attn_pool) and is_encoder

        if (
            exists(self.attn_pool) and
            (return_intermediates or is_encoder) # in a new paper, they use attention pooling on decoder - so we'll default to returning pooled tokens if encoder, but for decoder, they must set `return_intermediates`
        ):

            attn_pooled_tokens = self.attn_pool(x, mask = mask)

            intermediates.attn_pooled_tokens = attn_pooled_tokens

        # handle expansion to mixture if needed (for mixture of softmax)

        combine_mixture = None

        if exists(self.to_mixture):
            combine_mixture = self.combine_mixture(x).softmax(dim = -1)
            x = self.to_mixture(x)

        # projecting to logits

        if not return_embeddings:
            if self.has_multiple_heads:
                logits = tuple(call_logits_head(fn, x, **to_logits_kwargs) for fn in self.to_logits)
            else:
                logits = call_logits_head(self.to_logits, x, **to_logits_kwargs)

        # maybe sig softmax

        if self.sigsoftmax_logits:
            logits = logits + logits.sigmoid().log()

        # handle maybe combine mixture

        if exists(combine_mixture):
            with autocast(logits.device.type, enabled = False):
                prob = logits.softmax(dim = -1)
                mos = einsum('... k d, ... k -> ... d', prob, combine_mixture)
                logits = log(mos)

        # maybe squeeze out last dimension of logits

        if self.squeeze_out_last_dim:
            logits = tuple((rearrange(t, '... 1 -> ...') if t.shape[-1] == 1 else t) for t in cast_tuple(logits))

            if not self.has_multiple_heads:
                logits = first(logits)

        # maybe excise prepended embeddings

        if exists(prepend_embeds) and excise_prepend_embeds and not exists(cache):
            prepend_len = prepend_embeds.shape[1]
            if exists(logits):
                logits = logits[:, prepend_len:]
            if exists(x):
                x = x[:, prepend_len:]

        # different returns

        if return_logits_and_embeddings:
            out = (logits, x)
        elif return_embeddings_and_intermediates:
            out = (x, intermediates)
        elif return_embeddings:
            out = x
        elif return_pooled_tokens:
            intermediates.logits = logits
            out = attn_pooled_tokens
        else:
            out = logits

        # maybe next embed pred

        if return_next_embed_pred:
            assert self.add_continuous_pred_head
            next_embed_out = self.to_next_embed_pred(x)

            out = (out, (next_embed_out, init_embed))

        # logit entropies

        if return_logit_entropies:
            intermediates.logit_entropies = calc_entropy(logits)
            return_intermediates = True

        # aux loss

        if return_attn_z_loss:
            pre_softmax_attns = [t.pre_softmax_attn for t in  intermediates.attn_intermediates]
            intermediates.attn_z_loss = calc_z_loss(pre_softmax_attns, weight = attn_z_loss_weight)
            return_intermediates = True

        if return_mems:
            hiddens = intermediates.hiddens
            new_mems = [cat(pair, dim = -2) for pair in zip(mems, hiddens)] if exists(mems) else hiddens

            new_mems = [slice_right_at_dim(t, self.max_mem_len, dim = -2) for t in new_mems]

            if detach_mems:
                new_mems = tree_map_tensor(lambda t: t.detach(), new_mems)

            if not return_intermediates:
                return out, new_mems

            intermediates.mems = new_mems

        if return_intermediates:
            return out, intermediates

        if return_attn:
            attn_maps = [t.post_softmax_attn for t in intermediates.attn_intermediates]
            return out, attn_maps

        return out

class XTransformer(Module):
    def __init__(
        self,
        *,
        dim,
        tie_token_emb = False,
        ignore_index = -100,
        pad_value = 0,
        cross_attn_tokens_dropout = 0.,
        **kwargs
    ):
        super().__init__()
        enc_kwargs, kwargs = groupby_prefix_and_trim('enc_', kwargs)
        dec_kwargs, kwargs = groupby_prefix_and_trim('dec_', kwargs)

        assert 'dim' not in enc_kwargs and 'dim' not in dec_kwargs, 'dimension of either encoder or decoder must be set with `dim` keyword'
        enc_transformer_kwargs = pick_and_pop(['num_tokens', 'max_seq_len'], enc_kwargs)
        enc_transformer_kwargs['emb_dropout'] = enc_kwargs.pop('emb_dropout', 0)
        enc_transformer_kwargs['num_memory_tokens'] = enc_kwargs.pop('num_memory_tokens', None)
        enc_transformer_kwargs['scaled_sinu_pos_emb'] = enc_kwargs.pop('scaled_sinu_pos_emb', False)
        enc_transformer_kwargs['use_abs_pos_emb'] = enc_kwargs.pop('use_abs_pos_emb', True)
        enc_transformer_kwargs.update(pick_and_pop(EMBED_SPACE_KWARGS, enc_kwargs, strict = False))

        dec_transformer_kwargs = pick_and_pop(['num_tokens', 'max_seq_len'], dec_kwargs)
        dec_transformer_kwargs['emb_dropout'] = dec_kwargs.pop('emb_dropout', 0)
        dec_transformer_kwargs['scaled_sinu_pos_emb'] = dec_kwargs.pop('scaled_sinu_pos_emb', False)
        dec_transformer_kwargs['use_abs_pos_emb'] = dec_kwargs.pop('use_abs_pos_emb', True)
        dec_transformer_kwargs.update(pick_and_pop(EMBED_SPACE_KWARGS + LOGIT_SPACE_KWARGS, dec_kwargs, strict = False))

        self.cross_attn_tokens_dropout = cross_attn_tokens_dropout  # how many tokens from the encoder to dropout when cross attending from decoder - seen in a couple papers, including Perceiver AR - this will also be very effective regularization when cross attending to very long memories

        self.encoder = TransformerWrapper(
            **enc_transformer_kwargs,
            return_only_embed = True,
            attn_layers = Encoder(dim = dim, **enc_kwargs)
        )

        self.decoder = TransformerWrapper(
            **dec_transformer_kwargs,
            attn_layers = Decoder(dim = dim, cross_attend = True, **dec_kwargs)
        )

        if tie_token_emb:
            assert self.encoder.embed_space == self.decoder.embed_space, f'cannot tie encoder and decoder token embeddings across different spaces: encoder={self.encoder.embed_space!r} vs decoder={self.decoder.embed_space!r}'
            self.decoder.token_emb = self.encoder.token_emb

            if self.decoder.tie_embedding:
                if isinstance(self.decoder.to_logits, (MetricLinear, TiedLinear)):
                    self.decoder.to_logits.tie_to(self.decoder.token_emb)
                else:
                    self.decoder.to_logits = self.decoder.token_emb.to_tied_logits(dim, self.decoder.num_tokens, scale = self.decoder.tie_embedding_scale)

        self.decoder = AutoregressiveWrapper(self.decoder, ignore_index=ignore_index, pad_value=pad_value)

    @torch.no_grad()
    def generate(self, seq_in, seq_out_start, seq_len, mask = None, attn_mask = None, **kwargs):
        encodings = self.encoder(seq_in, mask = mask, attn_mask = attn_mask, return_embeddings = True)
        return self.decoder.generate(seq_out_start, seq_len, context = encodings, context_mask = mask, **kwargs)

    def forward(self, src, tgt, mask = None, attn_mask = None, src_prepend_embeds = None):

        enc = self.encoder(src, mask = mask, attn_mask = attn_mask, prepend_embeds = src_prepend_embeds, return_embeddings = True)

        if exists(src_prepend_embeds) and exists(mask):
            mask = pad_at_dim(mask, (src_prepend_embeds.shape[-2], 0), dim = -1, value = True)

        if self.training and self.cross_attn_tokens_dropout > 0:
            enc, mask = dropout_seq(enc, mask, self.cross_attn_tokens_dropout)

        out = self.decoder(tgt, context = enc, context_mask = mask)
        return out
