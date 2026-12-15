from __future__ import annotations

import math
from functools import partial, lru_cache, wraps
from typing import Tuple, Callable, Literal

import torch
from torch.nn import Module, Parameter
from torch import cat, nn, einsum, Tensor
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask, BlockMask

from collections import namedtuple
from packaging import version
from dataclasses import dataclass

from einops import rearrange, repeat, pack, unpack
from torch_einops_utils.shape import shape

# constants

@dataclass
class Intermediates:
    qk_similarities:    Tensor | None = None
    pre_softmax_attn:   Tensor | None = None
    post_softmax_attn:  Tensor | None = None
    values:             Tensor | None = None
    cached_kv:          tuple[Tensor, Tensor] | None = None
    layer_type:         str | None = None
    hybrid_hidden:      Tensor | None = None
    log_probs:          Tensor | None = None
    value_prefix_out:   Tensor | None = None

    def to_tuple(self):
        return (self.qk_similarities, self.pre_softmax_attn, self.post_softmax_attn)

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def default_device(device = None):
    if exists(device):
        return torch.device(device)

    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')

    if torch.cuda.is_available():
        return torch.device('cuda')

    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')

    return torch.device('cpu')

def at_most_one_of(*bools):
    return sum([*map(int, bools)]) <= 1

def compact(arr):
    return [*filter(exists, arr)]

def l1norm(t, dim = -1, eps = 1e-8):
    return F.normalize(t, p = 1, dim = dim, eps = eps)

def softclamp(t: Tensor, value: float):
    return (t / value).tanh() * value

if hasattr(torch.jit, 'script'): # removed in pytorch 2.16
    softclamp = torch.jit.script(softclamp)

def pack_one(t, pattern):
    return pack([t], pattern)

def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]

def once(fn):
    called = False
    @wraps(fn)
    def inner(x):
        nonlocal called
        if called:
            return
        called = True
        return fn(x)
    return inner

print_once = once(print)

@lru_cache(maxsize = 1)
def get_compiled_flex_attention():
    return torch.compile(flex_attention)

@lru_cache(maxsize = 32)
def get_causal_block_mask(q_len: int, k_len: int, device: str):
    offset = k_len - q_len
    return create_block_mask(lambda b, h, q, k: (q + offset) >= k, None, None, q_len, k_len, device = device)

# gumbel softmax attention related

def log_prob_from_hard_attend(intermeds: Intermediates):
    log_probs = intermeds.pre_softmax_attn.log_softmax(dim = -1)

    one_hot = intermeds.post_softmax_attn.argmax(dim = -1, keepdim = True)
    log_prob = log_probs.gather(-1, one_hot)
    return rearrange(log_prob, 'b h i 1 -> b h i')

# selective attention
# https://arxiv.org/abs/2410.02703 - section 3.3
# it is a technique to allow each token to prevent itself from being attended to by future tokens
# if sim_head_gate not supplied, will use the first head of the attention logits (sim in this framework)

def selective_attn(
    sim,
    sim_head_gate = None,
    no_mask_sos = True
):
    i, j, device = *sim.shape[-2:], sim.device
    sim_head_gate = default(sim_head_gate, sim[:, 0])

    gate = F.relu(sim_head_gate) # only positive

    if no_mask_sos:
        gate = gate.clone()
        gate[..., -i] = 0.

    eye = torch.eye(i, device = device)

    if j > i:
        eye = F.pad(eye, (j - i, 0), value = 1.)

    gate = (1. - eye) * gate
    gate = F.pad(gate, (0, 0, 1, -1), value = 0.) # only allow for masking the future
    gate = gate.cumsum(dim = -2)

    return sim - rearrange(gate, 'b i j -> b 1 i j')

# alternative distance functions

def qk_l2_dist_squared(q, k):
    if k.ndim == 3:
        k = repeat(k, 'b j d -> b h j d', h = q.shape[1])

    q, packed_shape = pack_one(q, '* i d')
    k, _ = pack_one(k, '* j d')

    l2_dist_squared = torch.cdist(q, k) ** 2
    return unpack_one(l2_dist_squared, packed_shape, '* i j')

# hyperbolic attention - https://arxiv.org/abs/2610.20009, https://arxiv.org/abs/1805.09786

def hyperboloid_time(t, inv_c, keepdim = False):
    return (t.float().pow(2).sum(dim = -1, keepdim = keepdim) + inv_c).sqrt()

def qk_hyperboloid(q, k, inv_c):
    q0, k0 = tuple(hyperboloid_time(t, inv_c, keepdim = True).to(t.dtype) for t in (q, k))
    return cat((-q0, q), dim = -1), cat((k0, k), dim = -1)

def expmap_0(u, c, max_norm = 15., eps = 1e-6):
    dtype, u = u.dtype, u.float()
    sqrt_c = math.sqrt(c)
    norm = (u.square().sum(dim = -1, keepdim = True) + eps * eps).sqrt()
    z = (sqrt_c * norm).clamp(max = max_norm)
    return cat((z.cosh() / sqrt_c, u * (z.sinh() / (sqrt_c * norm))), dim = -1).to(dtype)

def hyperboloid_geodesic_prep(t, c, eps = 1e-6):
    t = t.float()
    r = (t.square().sum(dim = -1) + eps * eps).sqrt()
    return t / r[..., None], 0.5 * (math.sqrt(c) * r).asinh(), math.sqrt(0.5 * c) * r

def hyperboloid_geodesic_dist(q, k, c, eps = 1e-6):
    if k.ndim == 3:
        k = rearrange(k, 'b j d -> b 1 j d')

    q_u, q_rad, sr_q = hyperboloid_geodesic_prep(q, c, eps = eps)
    k_u, k_rad, sr_k = hyperboloid_geodesic_prep(k, c, eps = eps)

    p = (q_rad[..., None] - k_rad[..., None, :]).sinh()
    one_minus_cos = (1. - q_u @ k_u.transpose(-1, -2)).clamp(min = 0.)
    s = (p.square() + (sr_q[..., None] * sr_k[..., None, :]) * one_minus_cos + eps * eps).sqrt()
    return ((2. / math.sqrt(c)) * s.asinh()).to(q.dtype)

def hyperbolic_score_mod(q, k, inv_c, scale):
    q0, k0 = hyperboloid_time(q, inv_c) * scale, hyperboloid_time(k, inv_c)
    return lambda score, b, h, qi, ki: score - (q0[b, h, qi] * k0[b, h, ki]).to(score.dtype)

def hyperbolic_geodesic_score_mod(q, k, c, scale, eps = 1e-6):
    q_u, q_rad, sr_q = hyperboloid_geodesic_prep(q, c, eps = eps)
    k_u, k_rad, sr_k = hyperboloid_geodesic_prep(k, c, eps = eps)

    is_head_scale = torch.is_tensor(scale)
    neg_scale = (scale.float().reshape(-1) if is_head_scale else float(scale)) * (-2. / math.sqrt(c))
    eps_sq = eps * eps

    def score_mod(score, b, h, qi, ki):
        p = torch.sinh(q_rad[b, h, qi] - k_rad[b, h, ki])
        one_minus_cos = torch.clamp(1. - score.float(), min = 0.)
        s = torch.sqrt(p * p + sr_q[b, h, qi] * sr_k[b, h, ki] * one_minus_cos + eps_sq)
        coeff = neg_scale[h] if is_head_scale else neg_scale
        return (coeff * torch.asinh(s)).to(score.dtype)

    return q_u.to(q.dtype), k_u.to(k.dtype), score_mod

class HyperbolicQK(Module):
    def __init__(self, heads, kv_heads, dim_head, curvature = 0.5, eps = 1e-6):
        super().__init__()
        self.curvature = curvature
        self.eps = eps
        bound = math.sqrt(3. / (dim_head + 1))

        self.q_weight = Parameter(torch.empty(heads, dim_head + 1, dim_head).uniform_(-bound, bound))
        self.q_bias = Parameter(torch.zeros(1, heads, 1, dim_head))
        self.k_weight = Parameter(torch.empty(kv_heads, dim_head + 1, dim_head).uniform_(-bound, bound))
        self.k_bias = Parameter(torch.zeros(1, kv_heads, 1, dim_head))

    def forward(self, q, k):
        q_hyp = expmap_0(q, self.curvature, eps = self.eps)
        k_hyp = q_hyp if q is k else expmap_0(k, self.curvature, eps = self.eps)

        q = einsum('b h n i, h i o -> b h n o', q_hyp, self.q_weight) + self.q_bias
        k = einsum('b h n i, h i o -> b h n o', k_hyp, self.k_weight) + self.k_bias
        return q, k

# one-hot straight through softmax

def one_hot_straight_through(logits, temperature = 1., dim = -1):
    one_hot_indices = logits.argmax(dim = dim, keepdim = True)
    one_hot = torch.zeros_like(logits).scatter(dim, one_hot_indices, 1.)

    soft_attn = (logits / temperature).softmax(dim = dim)
    return one_hot + soft_attn - soft_attn.detach()

# sparse topk attention - only keep topk attn logits for softmax
# optional straight through with masked out logits by setting `attn_sparse_topk_straight_through = True`

def sparse_topk_attn(
    logits,
    sparse_topk,
    temperature = 1.,
    straight_through = False,
    dim = -1
):
    orig_logits = logits

    mask_value = -torch.finfo(logits.dtype).max
    top_values, _ = logits.topk(sparse_topk, dim = dim)

    # build a mask dynamically across the specific dim
    sparse_topk_mask = (logits >= top_values.select(dim, -1).unsqueeze(dim)) & (logits > mask_value)

    logits = logits.masked_fill(~sparse_topk_mask, mask_value)
    topk_attn = logits.softmax(dim = dim)

    if not straight_through:
        return topk_attn

    soft_attn = (orig_logits / temperature).softmax(dim = dim)
    return topk_attn.detach() + soft_attn - soft_attn.detach()

# functions for creating causal mask
# need a special one for onnx cpu (no support for .triu)

def create_causal_mask(i, j, device):
    return torch.ones((i, j), device = device, dtype = torch.bool).triu(j - i + 1)

def onnx_create_causal_mask(i, j, device):
    r = torch.arange(i, device = device)
    causal_mask = rearrange(r, 'i -> i 1') < rearrange(r, 'j -> 1 j')
    causal_mask = F.pad(causal_mask, (j - i, 0), value = False)
    return causal_mask

# main class

class Attend(Module):
    def __init__(
        self,
        *,
        dropout = 0.,
        causal = False,
        heads = None,
        kv_heads = None,
        dim_head = None,
        pre_talking_heads = False,
        post_talking_heads = False,
        pre_scale_post_talking_heads = False,
        sparse_topk = None,
        sparse_topk_straight_through = False, # https://arxiv.org/abs/2505.22074
        scale = None,
        qk_norm = False,
        l2_distance = False,
        hyperbolic = False,
        hyperbolic_type: Literal['minkowski', 'geodesic', 'dot'] | None = None,
        hyperbolic_curvature = None,
        sigmoid = False,
        gumbel_softmax = False,
        gumbel_softmax_temp = 1.,
        gumbel_softmax_hard = True,
        cog_signed = False,
        custom_attn_fn: Callable | None = None,
        flash = False,
        softclamp_logits = False,
        logit_softclamp_value = 50.,
        add_zero_kv = False,
        head_learned_sink = False,
        selective = False,
        hard = False,
        cope = None,
        onnxable = False,
        inverted_attention = False,
        sdp_kwargs: dict = dict(
            enable_flash = True,
            enable_math = True,
            enable_mem_efficient = True
        ),
        flash_pack_seq = False,          # efficient flash attention packed sequence masking for variable length sequences.
    ):
        super().__init__()
        self.scale = scale

        # causal related

        self.causal = causal
        self.create_causal_mask = onnx_create_causal_mask if onnxable else create_causal_mask

        # attention type

        is_sparse_topk_attn = exists(sparse_topk)

        assert not (flash and sigmoid), 'sigmoid attention not available for flash'
        assert not (flash and hard), 'hard attention not available for flash'
        assert not (flash and is_sparse_topk_attn), 'topk attention not available for flash'
        assert not (flash and inverted_attention), 'flash attention not compatible with inverted attention'

        assert at_most_one_of(sigmoid, hard, l2_distance, gumbel_softmax, is_sparse_topk_attn)

        self.inverted_attention = inverted_attention
        attn_dim = -2 if inverted_attention else -1

        if exists(custom_attn_fn):
            self.attn_fn = custom_attn_fn
        elif sigmoid:
            self.attn_fn = F.sigmoid
        elif hard:
            self.attn_fn = partial(one_hot_straight_through, dim = attn_dim)
        elif is_sparse_topk_attn:
            self.attn_fn = partial(sparse_topk_attn, sparse_topk = sparse_topk, straight_through = sparse_topk_straight_through, dim = attn_dim)
        elif gumbel_softmax:
            self.attn_fn = partial(F.gumbel_softmax, dim = attn_dim, tau = gumbel_softmax_temp, hard = gumbel_softmax_hard)
        else:
            softmax_fn = partial(F.softmax, dim = attn_dim)
            self.attn_fn = partial(softmax_fn, dtype = torch.float32) if not qk_norm else softmax_fn

        # dropouts

        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)

        # talking heads

        assert not (flash and (pre_talking_heads or post_talking_heads or pre_scale_post_talking_heads)), 'talking heads not compatible with flash attention'

        self.pre_softmax_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if pre_talking_heads else None
        self.post_softmax_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if post_talking_heads else None
        self.pre_scale_post_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if pre_scale_post_talking_heads else None

        if exists(self.pre_softmax_talking_heads):
            nn.init.dirac_(self.pre_softmax_talking_heads.weight)

        if exists(self.post_softmax_talking_heads):
            nn.init.dirac_(self.post_softmax_talking_heads.weight)

        if exists(self.pre_scale_post_talking_heads):
            # an improvisation where heads are combined pre-softmax attention, then used to scale post-softmax attention
            nn.init.dirac_(self.pre_scale_post_talking_heads.weight)

        # selective attention

        assert not (flash and selective), 'selective attention cannot work on flash attention'
        assert not (selective and not causal), 'selective attention is designed for autoregressive'
        self.selective = selective

        # cog attention - negative weights for expressiveness
        # https://openreview.net/forum?id=ezRrwwbxd0

        assert not (flash and cog_signed), 'cog attention not available for flash'
        self.cog_signed = cog_signed

        # l2 distance / hyperbolic

        self.l2_distance = l2_distance

        hyperbolic = hyperbolic or exists(hyperbolic_type)
        hyperbolic_type = default(hyperbolic_type, 'minkowski') if hyperbolic else None
        hyperbolic_curvature = default(hyperbolic_curvature, 1. if hyperbolic_type == 'minkowski' else 0.5)

        assert not (l2_distance and hyperbolic)
        assert not hyperbolic or hyperbolic_type in ('minkowski', 'geodesic', 'dot'), f'invalid hyperbolic_type: {hyperbolic_type}'
        assert not hyperbolic or hyperbolic_curvature > 0.

        self.hyperbolic_type = hyperbolic_type
        self.hyperbolic_curvature = hyperbolic_curvature if hyperbolic else None
        self.hyperbolic_inv_c = 1. / hyperbolic_curvature if hyperbolic else None

        use_hyperbolic_qk = hyperbolic_type in ('geodesic', 'dot')
        self.share_qk_proj = use_hyperbolic_qk
        self.hyperbolic_qk = HyperbolicQK(heads, default(kv_heads, heads), dim_head, curvature = hyperbolic_curvature) if (use_hyperbolic_qk and exists(heads) and exists(dim_head)) else None

        self.hyperbolic_log_scale = None
        if use_hyperbolic_qk and exists(heads):
            init_scale = 2. if (hyperbolic_type == 'geodesic' and not qk_norm) else default(scale, 1.)
            self.hyperbolic_log_scale = Parameter(torch.full((1, heads, 1, 1), math.log(init_scale)))

        # add a key / value token composed of zeros
        # in case this helps controlling outliers, proposed by https://www.evanmiller.org/attention-is-off-by-one.html

        self.add_zero_kv = add_zero_kv

        # learned sink concatted pre-softmax, working solution from gpt-oss

        assert not (head_learned_sink and flash), f'not supported for flash attention yet'

        self.head_learned_sink = head_learned_sink
        self.head_attn_sink = Parameter(torch.zeros(heads)) if head_learned_sink else None

        # soft clamp attention logit value

        if softclamp_logits:
            assert not flash, 'flash attention not compatible with logit softclamp value yet'
            assert logit_softclamp_value > 0.

        self.softclamp_logits = softclamp_logits
        self.logit_softclamp_value = logit_softclamp_value

        # contextual positional encoding

        self.cope = cope

        # flash attention

        self.flash = flash
        self.flash_pack_seq = flash_pack_seq

        torch_version = version.parse(torch.__version__)
        assert not (flash and torch_version < version.parse('2.0.0')), 'in order to use flash attention, you must be using pytorch 2.0 or above'

        if self.flash:
            if self.flash_pack_seq:
                try:
                    from flash_attn import flash_attn_varlen_func
                    self.flash_attn_varlen_func = flash_attn_varlen_func
                except ImportError:
                    raise ImportError("block masking with Flash Attention requires the flash-attn package. Please install it with `pip install flash-attn`.")

            # torch 2.3 uses new backend and context manager
            if torch_version >= version.parse('2.3'):
                from torch.nn.attention import SDPBackend

                str_to_backend = dict(
                    enable_flash = SDPBackend.FLASH_ATTENTION,
                    enable_mem_efficient = SDPBackend.EFFICIENT_ATTENTION,
                    enable_math = SDPBackend.MATH,
                    enable_cudnn = SDPBackend.CUDNN_ATTENTION
                )

                sdpa_backends = [str_to_backend[enable_str] for enable_str, enable in sdp_kwargs.items() if enable]

                self.sdp_context_manager = partial(torch.nn.attention.sdpa_kernel, sdpa_backends)
            else:
                self.sdp_context_manager = partial(torch.backends.cuda.sdp_kernel, **sdp_kwargs)

    def transform_qk(self, q, k):
        if not exists(self.hyperbolic_qk):
            return q, k
        return self.hyperbolic_qk(q, k)

    def get_scale(self, dim_head, dtype = None):
        if not exists(self.hyperbolic_log_scale):
            return default(self.scale, dim_head ** -0.5)

        scale = self.hyperbolic_log_scale.exp()
        return scale.to(dtype) if exists(dtype) else scale

    def flash_attn(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        flash_pack_seq_kwargs = None,
        causal = None,
    ):
        batch, heads, q_len, dim_head, k_len, device = *q.shape, k.shape[-2], q.device

        if k.ndim == 3:
            k = repeat(k, 'b ... -> b h ...', h = q.shape[1])

        if v.ndim == 3:
            v = repeat(v, 'b ... -> b h ...', h = q.shape[1])

        # handle maybe l2 distance or hyperbolic

        if self.l2_distance:
            k_norm_sq = k.norm(dim = -1, keepdim = True) ** 2
            k = F.pad(k, (0, 1), value = -1.)
            k = cat((k, k_norm_sq), dim = -1)

            q_norm_sq = q.norm(dim = -1, keepdim = True) ** 2
            q = cat((2 * q, q_norm_sq), dim = -1)
            q = F.pad(q, (0, 1), value = -1.)
        elif self.hyperbolic_type == 'minkowski':
            q, k = qk_hyperboloid(q, k, self.hyperbolic_inv_c)

        if exists(self.scale) or exists(self.hyperbolic_log_scale) or self.hyperbolic_type == 'minkowski':
            scale = self.get_scale(dim_head, q.dtype)
            q = q * (scale / (q.shape[-1] ** -0.5))

        causal = default(causal, self.causal)

        # in the case of kv caching with one token (q_len == 1), just turn off causal masking
        # in speculative decoding, this may go up to 5-6, so right aligned causal mask will be needed there

        if q_len == 1 and causal:
            causal = False

        # expand key padding mask

        if exists(mask):
            assert mask.ndim == 4
            mask = mask.expand(batch, heads, q_len, k_len)

        # handle kv cache - this should be bypassable in updated flash attention 2

        if k_len > q_len and causal:
            causal_mask = self.create_causal_mask(q_len, k_len, device = device)
            if not exists(mask):
                mask = ~causal_mask
            else:
                mask = mask & ~causal_mask
            causal = False

        # manually handle causal mask, if another mask was given

        if exists(mask) and causal:
            causal_mask = self.create_causal_mask(q_len, k_len, device = device)
            mask = mask & ~causal_mask
            causal = False

        # protect against an entire row being masked out

        row_is_entirely_masked = None

        if exists(mask):
            row_is_entirely_masked = ~mask.any(dim = -1)

        # handle alibi positional bias
        # convert from bool to float

        if exists(attn_bias):
            attn_bias = attn_bias.expand(batch, heads, -1, -1)

            # if mask given, the mask would already contain the causal mask from above logic
            # otherwise, if no mask given but still causal, mask out alibi positional bias to a large negative number

            mask_value = -torch.finfo(q.dtype).max

            if exists(mask):
                attn_bias = attn_bias.masked_fill(~mask, mask_value // 2)
            elif causal:
                causal_mask = self.create_causal_mask(q_len, k_len, device = device)
                attn_bias = attn_bias.masked_fill(causal_mask, mask_value // 2)
                causal = False

            # scaled_dot_product_attention handles attn_mask either as bool or additive bias
            # make it an additive bias here

            mask = attn_bias

        # pytorch 2.0 flash attn: q, k, v, mask, dropout, causal, softmax_scale

        if self.flash_pack_seq:
            assert exists(flash_pack_seq_kwargs), 'flash_pack_seq_kwargs must be provided'
            assert not exists(mask), 'mask cannot be passed for block masking'
            assert q.shape[0] == k.shape[0] == v.shape[0] == 1, 'batch size must be 1 for sequence packing'
            assert device.type == 'cuda', 'flash-attn packed sequence masking is only available on CUDA devices'

            major, minor = torch.cuda.get_device_capability(device)
            assert major >= 8, f"block masking with Flash Attention requires SM80+ (Ampere or newer) GPUs, but your GPU has SM{major}{minor}."

            dropout_p = self.dropout if self.training else 0.

            q, k, v = tuple(rearrange(t, '1 h n d -> n h d') for t in (q, k, v))

            out = self.flash_attn_varlen_func(
                q, k, v,
                causal = causal,
                dropout_p = dropout_p,
                **flash_pack_seq_kwargs
            )

            out = rearrange(out, 'n h d -> 1 h n d')
        else:
            with self.sdp_context_manager():
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask = mask,
                    dropout_p = self.dropout if self.training else 0.,
                    is_causal = causal
                )

        # for a row that is entirely masked out, should zero out the output of that row token

        if exists(row_is_entirely_masked):
            out = out.masked_fill(row_is_entirely_masked[..., None], 0.)

        return out, Intermediates()

    def forward(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        prev_attn = None,
        attn_delta = None,
        row_mask = None,
        sink_logits = None,
        flash_pack_seq_kwargs = None,
        causal = None,
        num_unrotated_kv = 0,
    ):
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        n, heads, kv_heads, device = q.shape[-2], q.shape[1], k.shape[1], q.device

        scale = self.get_scale(q.shape[-1], q.dtype)

        causal = default(causal, self.causal)

        # handle key padding mask

        is_block_mask = isinstance(mask, BlockMask)

        if exists(mask) and not is_block_mask and mask.ndim == 2:
            mask = rearrange(mask, 'b j -> b 1 1 j')

        # handle kv cached decoding

        if n == 1 and causal:
            causal = False

        # handle grouped multi-query attention

        grouped_kv = 1 < kv_heads < heads and not (
            self.flash or is_block_mask or self.l2_distance or exists(self.hyperbolic_type) or num_unrotated_kv > 0
        )

        if kv_heads == 1:
            k, v = tuple(rearrange(t, 'b 1 n d -> b n d') for t in (k, v))
        elif kv_heads < heads and not grouped_kv:
            k, v = tuple(repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kv_heads) for t in (k, v))

        # handle flex attention BlockMask (and cuda/xpu flash hyperbolic via score_mod)

        use_flex_hyperbolic = (
            self.hyperbolic_type in ('minkowski', 'geodesic')
            and self.flash
            and device.type in ('cuda', 'xpu')
            and q.shape[-1] >= 16 and v.shape[-1] >= 16
            and not any((exists(mask), exists(attn_bias), exists(prev_attn), exists(attn_delta), self.add_zero_kv, self.flash_pack_seq, num_unrotated_kv > 0, self.training and self.dropout > 0.))
        )

        if is_block_mask or use_flex_hyperbolic:
            if is_block_mask:
                assert not causal, 'causal masking should be encoded inside the BlockMask'
                assert not exists(attn_bias) and not exists(prev_attn) and not self.add_zero_kv
                assert not exists(attn_delta) and num_unrotated_kv == 0
            elif causal:
                mask = get_causal_block_mask(n, k.shape[-2], str(device))

            if k.ndim == 3:
                k, v = tuple(repeat(t, 'b ... -> b h ...', h = heads) for t in (k, v))

            score_mod = None
            flex_scale = scale

            if self.hyperbolic_type == 'geodesic':
                q, k, score_mod = hyperbolic_geodesic_score_mod(q, k, self.hyperbolic_curvature, scale)
                flex_scale = 1.
            elif self.hyperbolic_type == 'minkowski':
                score_mod = hyperbolic_score_mod(q, k, self.hyperbolic_inv_c, scale)
            elif torch.is_tensor(scale):
                q = q * scale
                flex_scale = 1.

            flex_attn_fn = flex_attention
            if device.type in ('cuda', 'xpu') and not torch.compiler.is_compiling():
                flex_attn_fn = get_compiled_flex_attention()

            return flex_attn_fn(q, k, v, score_mod = score_mod, block_mask = mask, scale = flex_scale), Intermediates()

        # handle zero kv, as means for allowing network to attend to nothing

        if self.add_zero_kv:
            k, v = tuple(F.pad(t, (0, 0, 1, 0), value = 0.) for t in (k, v))

            if exists(mask):
                mask = F.pad(mask, (1, 0), value = True)

            if exists(attn_bias):
                attn_bias = F.pad(attn_bias, (1, 0), value = 0.)

        if self.flash and self.hyperbolic_type != 'geodesic' and not exists(attn_delta) and num_unrotated_kv == 0:
            assert not exists(prev_attn), 'residual attention not compatible with flash attention'
            return self.flash_attn(q, k, v, mask = mask, attn_bias = attn_bias, flash_pack_seq_kwargs = flash_pack_seq_kwargs)

        kv_einsum_eq = 'b j d' if k.ndim == 3 else 'b h j d'

        if grouped_kv:
            grouped_q = rearrange(q, 'b (r h) i d -> b r h i d', h = kv_heads)
            sim = einsum('b r h i d, b h j d -> b r h i j', grouped_q, k)
            sim = rearrange(sim, 'b r h i j -> b (r h) i j')
        elif self.hyperbolic_type == 'geodesic':
            sim = -hyperboloid_geodesic_dist(q, k, self.hyperbolic_curvature)
        elif self.hyperbolic_type == 'minkowski':
            q_hyp, k_hyp = qk_hyperboloid(q, k, self.hyperbolic_inv_c)
            sim = einsum(f'b h i d, {kv_einsum_eq} -> b h i j', q_hyp, k_hyp) + self.hyperbolic_inv_c
        elif not self.l2_distance:
            sim = einsum(f'b h i d, {kv_einsum_eq} -> b h i j', q, k)
        else:
            sim = -qk_l2_dist_squared(q, k)

        sim = sim * scale

        if exists(prev_attn):
            sim = sim + prev_attn

        qk_similarities = sim.clone()

        if exists(self.pre_scale_post_talking_heads):
            pre_to_post_scale = self.pre_scale_post_talking_heads(sim)

        if exists(self.pre_softmax_talking_heads):
            sim = sim + self.pre_softmax_talking_heads(sim)

        if exists(attn_bias):
            sim = sim + attn_bias

        if self.softclamp_logits:
            sim = softclamp(sim, self.logit_softclamp_value)

        # pre-masking - handle cog by storing sign

        if self.cog_signed:
            sim_sign = sim.sign()
            sim = sim.abs()

        # masking

        i, j, dtype = *sim.shape[-2:], sim.dtype

        mask_value = -torch.finfo(sim.dtype).max

        attn_mask = mask
        if self.inverted_attention:
            attn_mask = rearrange(row_mask, 'b i -> b 1 i 1') if exists(row_mask) else None

        if exists(attn_mask):
            sim = sim.masked_fill(~attn_mask, mask_value)

        if causal:
            causal_mask = self.create_causal_mask(i, j, device = device)
            sim = sim.masked_fill(causal_mask, mask_value)

        row_is_entirely_masked = None

        if exists(mask):
            row_is_entirely_masked = ~mask.any(dim = -1)

        if exists(self.cope):
            sim = sim + self.cope(q, sim)

        if self.selective:
            sim = selective_attn(sim)

        has_sink = self.head_learned_sink or exists(sink_logits)

        if has_sink:
            # add learned or input-dependent attention sink
            if exists(sink_logits):
                attn_sink = rearrange(sink_logits, 'b h i -> b h i 1')
            else:
                b, _, i, _ = shape(sim, 'b h i j')
                attn_sink = repeat(self.head_attn_sink, 'h -> b h i 1', b = b, i = i)

            if self.cog_signed:
                attn_sink, attn_sink_sign = attn_sink.abs(), attn_sink.sign()
                sim_sign = cat((attn_sink_sign, sim_sign), dim = -1)

            sim = cat((attn_sink, sim), dim = -1)

        pre_softmax_attn = sim

        attn = self.attn_fn(sim)

        if self.inverted_attention:
            if exists(mask):
                attn = attn.masked_fill(~mask, 0.)

            attn = l1norm(attn)

        attn = attn.type(dtype)

        # https://openreview.net/forum?id=uomCTwGflg

        if exists(attn_delta):
            attn = attn + attn_delta

        # add back the sign

        if self.cog_signed:
            attn = attn * sim_sign

        post_softmax_attn = attn

        if has_sink:
            # remove attention sink
            attn = attn[..., 1:]

        attn = self.attn_dropout(attn)

        if exists(self.post_softmax_talking_heads):
            attn = self.post_softmax_talking_heads(attn)

        if exists(self.pre_scale_post_talking_heads):
            attn = attn * pre_to_post_scale

        value_prefix_out = None

        if num_unrotated_kv > 0:
            prefix = num_unrotated_kv + int(self.add_zero_kv)
            attn_prefix, attn_content = attn[..., :prefix], attn[..., prefix:]
            v_prefix, v_content = v[..., :prefix, :], v[..., prefix:, :]
            value_prefix_out = einsum(f'b h i j, {kv_einsum_eq} -> b h i d', attn_prefix, v_prefix)
            out = einsum(f'b h i j, {kv_einsum_eq} -> b h i d', attn_content, v_content)
        elif grouped_kv:
            grouped_attn = rearrange(attn, 'b (r h) i j -> b r h i j', h = kv_heads)
            out = einsum('b r h i j, b h j d -> b r h i d', grouped_attn, v)
            out = rearrange(out, 'b r h i d -> b (r h) i d')
        else:
            out = einsum(f'b h i j, {kv_einsum_eq} -> b h i d', attn, v)

        if exists(row_is_entirely_masked):
            out = out.masked_fill(row_is_entirely_masked[..., None], 0.)

            if exists(value_prefix_out):
                value_prefix_out = value_prefix_out.masked_fill(row_is_entirely_masked[..., None], 0.)

        intermediates = Intermediates(
            qk_similarities = qk_similarities,
            pre_softmax_attn = pre_softmax_attn,
            post_softmax_attn = post_softmax_attn,
            value_prefix_out = value_prefix_out
        )

        return out, intermediates
