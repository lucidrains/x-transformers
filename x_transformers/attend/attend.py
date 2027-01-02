from __future__ import annotations

from functools import partial, lru_cache, wraps
import inspect
from typing import Tuple, Callable

import torch
from torch.nn import Module, Parameter
from torch import cat, nn, einsum, Tensor
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, BlockMask

from collections import namedtuple
from packaging import version
from dataclasses import dataclass, replace

from einops import rearrange, repeat, pack, unpack
from torch_einops_utils import and_masks, maybe, pad_left_at_dim, pad_right_at_dim
from torch_einops_utils.shape import shape, size, is_shape

from x_transformers.attend.flash_utils import (
    CogSignedSpec,
    DualPolarPosEmb,
    DualRotaryPosEmb,
    POS_EMB_KEYS,
    can_use_cpu_cutoff_inference,
    cpu_cutoff_inference_attention,
    default_score_scale,
    has_cog_signed,
    has_forward_ad,
    is_valid_rel_pos_emb_max_past,
    needs_autograd,
    resolve_cog_signed_spec,
    split_cog_sign_mag
)
from x_transformers.attend.grad_mask import (
    GRAD_MASK_KEYS,
    GradMaskInput,
    has_any_grad_mask,
    materialize_grad_masks,
    modulate_sim_grad,
    modulate_v_out,
    pad_grad_masks_cols,
    resolve_grad_masks,
    scale_grad,
    slice_grad_mask_4d
)
from x_transformers.attend.mps_flash import (
    assert_mps_flash_available,
    can_use_mps_flash,
    is_mps_flash_available,
    mps_flash_attention,
    mps_lucid_attention
)
from x_transformers.attend.triton_flash import (
    assert_triton_flash_available,
    can_use_triton_flash,
    is_triton_flash_available,
    triton_flash_attention,
    triton_lucid_attention
)
from x_transformers.attend.mps_learned_distance import (
    assert_mps_learned_distance_available,
    can_use_mps_learned_distance,
    mps_learned_distance_flash_attention
)
from x_transformers.attend.triton_learned_distance import (
    assert_triton_learned_distance_available,
    can_use_triton_learned_distance,
    triton_learned_distance_flash_attention
)
from x_transformers.attend.learned_distance_mlp import (
    extract_fusable_mlp,
    learned_distance_pairwise,
    torch_naive_pairwise
)
from x_transformers.spaces import (
    qk_l2_dist_squared,
    qk_antipodal_euclidean_sim,
    qk_minkowski_sim,
    qk_minkowski_geodesic_sim,
    qk_antipodal_minkowski_sim,
    augment_l2_distance_qk
)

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
    dual_pos_cache:     object | None = None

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
    return pad_left_at_dim(causal_mask, j - i, value = False)

# pluggable flash attention adapters (Tri Dao FA2 / FA3 / FA4, Triton, MPS, custom backends)

def inspect_fn_params(fn):
    target = fn.forward if isinstance(fn, Module) else fn
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return {}, True

    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return params, has_var_kw

def pick_param(params, has_var_kw, *names):
    for name in names:
        if name in params:
            return name
    return names[0] if has_var_kw else None

def expand_kv(k, v, heads):
    if is_shape(k, 'b n d'):
        return tuple(repeat(t, 'b n d -> b h n d', h = heads) for t in (k, v))

    kv_heads = size(k, 'b [h] n d')
    if kv_heads < heads:
        return tuple(repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kv_heads) for t in (k, v))

    return k, v

def assert_flash_fn_available(fn):
    assert fn not in (mps_lucid_attention, triton_lucid_attention), 'do not pass mps_lucid_attention / triton_lucid_attention as flash_fn; use lucid = True with flash = True (or flash_fn = mps_flash_attention / triton_flash_attention)'

    if fn is mps_flash_attention:
        assert_mps_flash_available()
        return

    if fn is mps_learned_distance_flash_attention:
        assert_mps_learned_distance_available()
        return

    if fn is triton_flash_attention:
        assert_triton_flash_available()
        return

    if fn is triton_learned_distance_flash_attention:
        assert_triton_learned_distance_available()
        return

    module_names = tuple((getattr(obj, '__module__', '') or '') for obj in (fn, type(fn)))

    if any(name.startswith(('flash_attn', 'flashinfer', 'sageattention')) for name in module_names):
        assert torch.cuda.is_available(), 'CUDA is required for CUDA flash attention backends'

    if any(name.startswith('triton') for name in module_names):
        assert_triton_flash_available()

def import_tri_dao_flash_attn():
    for module_name in ('flash_attn.cute', 'flash_attn_interface', 'flash_attn'):
        try:
            return getattr(__import__(module_name, fromlist = ['flash_attn_func']), 'flash_attn_func')
        except (ImportError, AttributeError):
            continue

    raise AssertionError('could not import flash_attn_func from flash_attn.cute (FA4), flash_attn_interface (FA3), or flash_attn (FA2)')

def tri_dao_flash_attn(fn: Callable | None = None, require_cuda: bool | None = None):
    """ adapts Tri Dao's flash_attn_func (FA2 / FA3 / FA4) from (b, n, h, d) to x-transformers' (b, h, n, d) """
    require_cuda = default(require_cuda, not exists(fn) or (getattr(fn, '__module__', '') or '').startswith('flash_attn'))

    if require_cuda:
        assert torch.cuda.is_available(), 'CUDA is required for Tri Dao flash attention'

    if not exists(fn):
        fn = import_tri_dao_flash_attn()
    params, has_var_kw = inspect_fn_params(fn)

    def accepts(name):
        return name in params or has_var_kw

    def wrapped(
        q, k, v,
        *,
        causal = False,
        scale = None,
        dropout_p = 0.,
        softclamp_value = None,
        window_size = None
    ):
        if require_cuda:
            assert q.is_cuda and k.is_cuda and v.is_cuda, f'Tri Dao flash attention expects CUDA tensors, got {q.device}'

        q, k, v = tuple(rearrange(t, 'b h n d -> b n h d') for t in (q, k, v))
        kwargs = dict(causal = causal)

        if exists(scale) and accepts('softmax_scale'):
            kwargs['softmax_scale'] = scale

        assert accepts('dropout_p') or dropout_p == 0., 'supplied Tri Dao flash_attn_func does not support dropout_p > 0'
        if accepts('dropout_p'):
            kwargs['dropout_p'] = dropout_p

        if exists(softclamp_value) and softclamp_value > 0.:
            assert accepts('softcap'), 'supplied Tri Dao flash_attn_func does not support softcap'
            kwargs['softcap'] = softclamp_value

        if exists(window_size):
            assert accepts('window_size'), 'supplied Tri Dao flash_attn_func does not support window_size'
            kwargs['window_size'] = (window_size - 1, 0) if isinstance(window_size, int) else window_size

        out = fn(q, k, v, **kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return rearrange(out, 'b n h d -> b h n d')

    return wrapped

def required_fused_feature(pos_emb_kwargs: dict) -> str | None:
    for key in ('dual_polar_pos_emb', 'dual_rotary_pos_emb', 'rel_pos_emb_max_past'):
        if exists(pos_emb_kwargs.get(key)):
            return key
    return None

def has_pos_emb(pos_emb_kwargs: dict) -> bool:
    return any(exists(pos_emb_kwargs.get(k)) for k in ('rotary_pos_emb', 'polar_pos_emb', 'rel_proj_pos_bias', 'dual_rotary_pos_emb', 'dual_polar_pos_emb'))

def has_qk_pos_emb(pos_emb_kwargs: dict) -> bool:
    return any(exists(pos_emb_kwargs.get(k)) for k in ('rotary_pos_emb', 'context_rotary_pos_emb', 'polar_pos_emb', 'dual_rotary_pos_emb', 'dual_polar_pos_emb'))

def call_flash_fn(
    fn, params, has_var_kw,
    q, k, v,
    *,
    heads,
    causal = False,
    scale = None,
    dropout_p = 0.,
    mask = None,
    attn_bias = None,
    softclamp_value = None,
    sink_logits = None,
    pre_talking_heads = None,
    post_talking_heads = None,
    pre_scale_post_talking_heads = None,
    l2_distance = False,
    l2_distance_antipodal = False,
    minkowski_curvature = None,
    minkowski_geodesic = False,
    minkowski_antipodal = False,
    cog_signed: CogSignedSpec = False,
    learned_distance_mlp = None,
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None,
    **pos_emb_kwargs
):
    supports_gqa_mod = 'gqa_mod_layout' in params

    if not supports_gqa_mod:
        k, v = expand_kv(k, v, heads)

    orig_dim = size(q, 'b h n [d]')
    default_scale = 1.0 if exists(learned_distance_mlp) else default_score_scale(
        orig_dim,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal
    )
    attn_scale = default(scale, default_scale)
    kwargs = dict()

    if l2_distance_antipodal:
        antipodal_key = pick_param(params, has_var_kw, 'l2_distance_antipodal')
        assert exists(antipodal_key), 'custom flash_fn does not accept l2_distance_antipodal'
        kwargs[antipodal_key] = True
    elif l2_distance:
        l2_key = pick_param(params, has_var_kw, 'l2_distance')
        if exists(l2_key):
            kwargs[l2_key] = True
        else:
            q, k = augment_l2_distance_qk(q, k)

    causal_key = pick_param(params, has_var_kw, 'causal', 'is_causal')
    assert exists(causal_key) or not causal, 'custom flash_fn does not accept causal or is_causal'
    if exists(causal_key):
        kwargs[causal_key] = causal

    scale_key = pick_param(params, has_var_kw, 'scale', 'softmax_scale', 'sm_scale')
    if exists(scale_key):
        kwargs[scale_key] = attn_scale
    elif exists(scale) or size(q, 'b h n [d]') != orig_dim:
        q = q * (attn_scale / (size(q, 'b h n [d]') ** -0.5))

    dropout_key = pick_param(params, has_var_kw, 'dropout_p', 'dropout')
    assert exists(dropout_key) or dropout_p == 0., 'custom flash_fn does not accept dropout'
    if exists(dropout_key):
        kwargs[dropout_key] = dropout_p

    if supports_gqa_mod:
        kwargs['gqa_mod_layout'] = True

    prefix_kv = pos_emb_kwargs.get('pos_emb_prefix_kv', 0)
    gm_vals = (grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias)
    optional_args = (
        (mask,                         'mask',                         ('key_mask', 'mask', 'attn_mask')),
        (attn_bias,                    'attn_bias',                    ('attn_bias',)),
        (softclamp_value,              'softclamp',                    ('softclamp_value', 'softcap')),
        (sink_logits,                  'sink_logits',                  ('sink_logits',)),
        (pre_talking_heads,            'pre_talking_heads',            ('pre_talking_heads',)),
        (post_talking_heads,           'post_talking_heads',           ('post_talking_heads',)),
        (pre_scale_post_talking_heads, 'pre_scale_post_talking_heads', ('pre_scale_post_talking_heads',)),
        (minkowski_curvature,          'minkowski_curvature',          ('minkowski_curvature',)),
        (True if minkowski_geodesic else None,  'minkowski_geodesic',  ('minkowski_geodesic',)),
        (True if minkowski_antipodal else None, 'minkowski_antipodal', ('minkowski_antipodal',)),
        (cog_signed if has_cog_signed(cog_signed) else None, 'cog_signed', ('cog_signed',)),
        (learned_distance_mlp,         'learned_distance_mlp',         ('mlp', 'learned_distance_mlp')),
        *((val, k, (k,)) for k, val in zip(GRAD_MASK_KEYS, gm_vals)),
        *((pos_emb_kwargs.get(k), k, (k,)) for k in POS_EMB_KEYS[:-1]),
        (prefix_kv if prefix_kv > 0 else None, 'pos_emb_prefix_kv', ('pos_emb_prefix_kv',))
    )

    for value, label, names in optional_args:
        if not exists(value):
            continue

        param_key = pick_param(params, has_var_kw, *names)
        assert exists(param_key), f'custom flash_fn does not accept {label}'
        kwargs[param_key] = value

    out = fn(q, k, v, **kwargs)

    if not isinstance(out, tuple):
        return out, Intermediates()

    intermediates = out[1] if len(out) > 1 and isinstance(out[1], Intermediates) else Intermediates()
    return out[0], intermediates

# main class

class Attend(Module):
    def __init__(
        self,
        *,
        dropout = 0.,
        causal = False,
        rel_pos_emb_max_past: int | None = None,
        heads = None,
        pre_talking_heads = False,
        post_talking_heads = False,
        pre_scale_post_talking_heads = False,
        sparse_topk = None,
        sparse_topk_straight_through = False, # https://arxiv.org/abs/2505.22074
        scale = None,
        qk_norm = False,
        l2_distance = False,
        l2_distance_antipodal = False,
        sigmoid = False,
        gumbel_softmax = False,
        gumbel_softmax_temp = 1.,
        gumbel_softmax_hard = True,
        cog_signed = False,
        custom_attn_fn: Callable | None = None,
        flash = False,
        flash_fn: Callable | None = None,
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

        flash = flash or exists(flash_fn)

        if exists(flash_fn):
            assert_flash_fn_available(flash_fn)

        self.flash_fn = flash_fn
        self.flash_fn_params, self.flash_fn_has_var_kw = inspect_fn_params(flash_fn) if exists(flash_fn) else ({}, False)

        # causal related

        self.causal = causal
        self.create_causal_mask = onnx_create_causal_mask if onnxable else create_causal_mask

        assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
            f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
        )
        if exists(rel_pos_emb_max_past):
            assert causal, 'rel_pos_emb_max_past requires causal = True'
            assert flash, 'rel_pos_emb_max_past requires flash = True (fused MPS or Triton backend)'
            assert not flash_pack_seq, 'rel_pos_emb_max_past is not compatible with flash_pack_seq'
        self.rel_pos_emb_max_past = rel_pos_emb_max_past

        # attention type

        is_sparse_topk_attn = exists(sparse_topk)

        assert not (flash and sigmoid), 'sigmoid attention not available for flash'
        assert not (flash and hard), 'hard attention not available for flash'
        assert not (flash and is_sparse_topk_attn), 'topk attention not available for flash'
        assert not (flash and inverted_attention), 'flash attention not compatible with inverted attention'

        assert at_most_one_of(sigmoid, hard, l2_distance or l2_distance_antipodal, gumbel_softmax, is_sparse_topk_attn)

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

        auto_fused_flash = not exists(self.flash_fn) and not flash_pack_seq
        supports_flash_opt = lambda *names: auto_fused_flash or exists(pick_param(self.flash_fn_params, self.flash_fn_has_var_kw, *names))

        self.has_talking_heads = pre_talking_heads or post_talking_heads or pre_scale_post_talking_heads
        assert not (flash and self.has_talking_heads and not supports_flash_opt('pre_talking_heads')), 'talking heads not supported for this flash attention backend'
        assert not (exists(rel_pos_emb_max_past) and self.has_talking_heads), 'rel_pos_emb_max_past is not supported with talking heads'

        self.pre_softmax_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if pre_talking_heads else None
        self.post_softmax_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if post_talking_heads else None
        self.pre_scale_post_talking_heads = nn.Conv2d(heads, heads, 1, bias = False) if pre_scale_post_talking_heads else None

        for conv in compact((self.pre_softmax_talking_heads, self.post_softmax_talking_heads, self.pre_scale_post_talking_heads)):
            nn.init.dirac_(conv.weight)

        # selective attention

        assert not (flash and selective), 'selective attention cannot work on flash attention'
        assert not (selective and not causal), 'selective attention is designed for autoregressive'
        self.selective = selective

        # cog attention - negative weights for expressiveness (all heads or designated subset)
        # https://openreview.net/forum?id=ezRrwwbxd0

        cog_enabled, cog_mask = resolve_cog_signed_spec(cog_signed, heads = heads)
        assert not (flash and cog_enabled and not supports_flash_opt('cog_signed')), 'cog attention not supported for this flash attention backend'
        self.cog_signed = cog_enabled
        self.register_buffer('cog_signed_head_mask', cog_mask.detach().clone() if exists(cog_mask) else None, persistent = False)

        # l2 distance attention

        self.l2_distance_antipodal = l2_distance_antipodal
        self.l2_distance = l2_distance and not l2_distance_antipodal

        # add a key / value token composed of zeros
        # in case this helps controlling outliers, proposed by https://www.evanmiller.org/attention-is-off-by-one.html

        self.add_zero_kv = add_zero_kv

        # learned sink concatted pre-softmax, working solution from gpt-oss

        assert not (head_learned_sink and flash and not supports_flash_opt('sink_logits')), 'head_learned_sink not supported for this flash attention backend'

        self.head_learned_sink = head_learned_sink
        self.head_attn_sink = Parameter(torch.zeros(heads)) if head_learned_sink else None

        # soft clamp attention logit value

        if softclamp_logits:
            assert not (flash and not supports_flash_opt('softclamp_value', 'softcap')), 'logit softclamp not supported for this flash attention backend'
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
                assert torch.cuda.is_available(), 'CUDA is required for flash_pack_seq'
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

    def get_talking_heads_weights(self):
        conv_weight = maybe(lambda conv: rearrange(conv.weight, 'h1 h2 1 1 -> h1 h2'))

        pre_w = conv_weight(self.pre_softmax_talking_heads)
        post_w = conv_weight(self.post_softmax_talking_heads)
        pre_scale_post_w = conv_weight(self.pre_scale_post_talking_heads)

        if exists(pre_w):
            pre_w = pre_w + torch.eye(size(pre_w, '[h] _'), device = pre_w.device, dtype = pre_w.dtype)

        return pre_w, post_w, pre_scale_post_w

    def get_cog_signed(self, heads: int, device: torch.device):
        if not self.cog_signed:
            return False

        if not exists(self.cog_signed_head_mask):
            return True

        assert self.cog_signed_head_mask.shape[0] == heads, f'cog_signed mask length {self.cog_signed_head_mask.shape[0]} != heads {heads}'
        return self.cog_signed_head_mask.to(device)

    def mlp_flash_check_kwargs(self, mask, attn_bias, pos_emb_kwargs: dict, cog_signed: CogSignedSpec = False) -> dict:
        return dict(
            mask = mask,
            attn_bias = attn_bias,
            dropout = self.dropout,
            training = self.training,
            talking_heads = self.has_talking_heads,
            cog_signed = cog_signed,
            rel_proj_pos_bias = pos_emb_kwargs.get('rel_proj_pos_bias'),
            pos_emb_prefix_kv = pos_emb_kwargs.get('pos_emb_prefix_kv', 0),
        )

    def auto_flash_backend(
        self,
        q, k, v,
        *,
        mask = None,
        attn_bias = None,
        minkowski_curvature = None,
        minkowski_geodesic = False,
        minkowski_antipodal = False,
        learned_distance_mlp = None,
        pos_emb_kwargs = None,
        grad_mask_kwargs = None,
        prefer_mps = True,
        allow_triton = True
    ) -> str | None:
        if exists(self.flash_fn) or self.flash_pack_seq:
            return None

        cog_signed = self.get_cog_signed(q.shape[1], q.device)
        gm_kw = grad_mask_kwargs or {}

        if exists(learned_distance_mlp):
            if has_any_grad_mask(*gm_kw.values()):
                return None
            pe = pos_emb_kwargs or {}
            if has_qk_pos_emb(pe):
                return None

            spec = extract_fusable_mlp(learned_distance_mlp)
            mlp_check = self.mlp_flash_check_kwargs(mask, attn_bias, pe, cog_signed = cog_signed)

            if prefer_mps and can_use_mps_learned_distance(q, k, v, spec, **mlp_check):
                return 'mps'

            if allow_triton and can_use_triton_learned_distance(q, k, v, spec, **mlp_check):
                return 'triton'

            return None

        check_kwargs = dict(
            mask = mask,
            attn_bias = attn_bias,
            dropout = self.dropout,
            training = self.training,
            talking_heads = self.has_talking_heads,
            l2_distance = self.l2_distance,
            l2_distance_antipodal = self.l2_distance_antipodal,
            minkowski_curvature = minkowski_curvature,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
            cog_signed = cog_signed,
            **(pos_emb_kwargs or {}),
            **gm_kw
        )

        if prefer_mps and can_use_mps_flash(q, k, v, **check_kwargs):
            return 'mps'

        if allow_triton and can_use_triton_flash(q, k, v, **check_kwargs):
            return 'triton'

        if can_use_cpu_cutoff_inference(q, k, v, **check_kwargs):
            return 'cpu_cutoff'

        return None

    def can_fuse_pos_emb(
        self,
        q, k, v,
        *,
        mask = None,
        attn_bias = None,
        minkowski_curvature = None,
        minkowski_geodesic = False,
        minkowski_antipodal = False,
        learned_distance_mlp = None,
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
        **pos_emb_kwargs
    ) -> bool:
        if not self.flash or self.flash_pack_seq or isinstance(mask, BlockMask):
            return False

        gm_kw = dict(
            grad_mask = grad_mask,
            grad_mask_q = grad_mask_q,
            grad_mask_k = grad_mask_k,
            grad_mask_v = grad_mask_v,
            grad_mask_bias = grad_mask_bias
        )

        rel_pos_emb_max_past = default(pos_emb_kwargs.get('rel_pos_emb_max_past'), self.rel_pos_emb_max_past)
        if exists(rel_pos_emb_max_past):
            if exists(learned_distance_mlp):
                return False
            pos_emb_kwargs = {**pos_emb_kwargs, 'rel_pos_emb_max_past': rel_pos_emb_max_past}

        if exists(learned_distance_mlp) and (has_qk_pos_emb(pos_emb_kwargs) or has_any_grad_mask(*gm_kw.values())):
            return False

        if self.add_zero_kv and (exists(pos_emb_kwargs.get('polar_pos_emb')) or exists(pos_emb_kwargs.get('dual_polar_pos_emb'))):
            return False

        if not exists(self.flash_fn):
            return exists(self.auto_flash_backend(
                q, k, v,
                mask = mask,
                attn_bias = attn_bias,
                minkowski_curvature = minkowski_curvature,
                minkowski_geodesic = minkowski_geodesic,
                minkowski_antipodal = minkowski_antipodal,
                learned_distance_mlp = learned_distance_mlp,
                pos_emb_kwargs = pos_emb_kwargs,
                grad_mask_kwargs = gm_kw
            ))

        cog_signed = self.get_cog_signed(q.shape[1], q.device)

        if exists(learned_distance_mlp):
            spec = extract_fusable_mlp(learned_distance_mlp)
            mlp_check = self.mlp_flash_check_kwargs(mask, attn_bias, pos_emb_kwargs, cog_signed = cog_signed)
            if self.flash_fn is mps_learned_distance_flash_attention:
                return can_use_mps_learned_distance(q, k, v, spec, **mlp_check)
            if self.flash_fn is triton_learned_distance_flash_attention:
                return can_use_triton_learned_distance(q, k, v, spec, **mlp_check)

        check_kwargs = dict(
            mask = mask, attn_bias = attn_bias, dropout = self.dropout,
            training = self.training, talking_heads = self.has_talking_heads,
            l2_distance = self.l2_distance, l2_distance_antipodal = self.l2_distance_antipodal,
            minkowski_curvature = minkowski_curvature,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
            cog_signed = cog_signed,
            **pos_emb_kwargs,
            **gm_kw
        )

        if self.flash_fn is mps_flash_attention:
            return can_use_mps_flash(q, k, v, **check_kwargs)

        if self.flash_fn is triton_flash_attention:
            return can_use_triton_flash(q, k, v, **check_kwargs)

        if self.flash_fn is F.scaled_dot_product_attention:
            return False

        needed = [
            name for name, val in pos_emb_kwargs.items()
            if exists(val) and (name != 'pos_emb_prefix_kv' or val > 0 or self.add_zero_kv)
        ]
        needed.extend(name for name, val in gm_kw.items() if exists(val))
        if self.l2_distance:
            needed.append('l2_distance')
        if self.l2_distance_antipodal:
            needed.append('l2_distance_antipodal')
        if exists(minkowski_curvature):
            needed.append('minkowski_curvature')
        if minkowski_geodesic:
            needed.append('minkowski_geodesic')
        if minkowski_antipodal:
            needed.append('minkowski_antipodal')
        if self.cog_signed:
            needed.append('cog_signed')
        return all(exists(pick_param(self.flash_fn_params, self.flash_fn_has_var_kw, name)) for name in needed)

    def flash_attn(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        sink_logits = None,
        flash_pack_seq_kwargs = None,
        causal = None,
        minkowski_curvature = None,
        minkowski_geodesic = False,
        minkowski_antipodal = False,
        learned_distance_mlp = None,
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
        **pos_emb_kwargs
    ):
        batch, heads, q_len, _, k_len, device = *q.shape, k.shape[-2], q.device

        causal = default(causal, self.causal)
        rel_pos_emb_max_past = default(pos_emb_kwargs.get('rel_pos_emb_max_past'), self.rel_pos_emb_max_past)
        if exists(rel_pos_emb_max_past):
            assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
                f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
            )
            assert causal, 'rel_pos_emb_max_past requires causal = True'
            pos_emb_kwargs = {**pos_emb_kwargs, 'rel_pos_emb_max_past': rel_pos_emb_max_past}

        # in the case of kv caching with one token (q_len == 1), just turn off causal masking
        # in speculative decoding, this may go up to 5-6, so right aligned causal mask will be needed there

        if q_len == 1 and causal and not exists(rel_pos_emb_max_past):
            causal = False

        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads = self.get_talking_heads_weights()
        resolved_sink = default(sink_logits, self.head_attn_sink)
        softclamp = self.logit_softclamp_value if self.softclamp_logits else None
        cog_signed = self.get_cog_signed(heads, device)
        gm_kw = dict(
            grad_mask = grad_mask,
            grad_mask_q = grad_mask_q,
            grad_mask_k = grad_mask_k,
            grad_mask_v = grad_mask_v,
            grad_mask_bias = grad_mask_bias
        )
        has_gm = has_any_grad_mask(*gm_kw.values())

        # custom pluggable flash attention backend

        if exists(self.flash_fn) and self.flash_fn is not F.scaled_dot_product_attention:
            return call_flash_fn(
                self.flash_fn, self.flash_fn_params, self.flash_fn_has_var_kw,
                q, k, v,
                heads = heads,
                causal = causal,
                scale = self.scale,
                dropout_p = self.dropout if self.training else 0.,
                mask = mask,
                attn_bias = attn_bias,
                softclamp_value = softclamp,
                sink_logits = resolved_sink,
                pre_talking_heads = pre_talking_heads,
                post_talking_heads = post_talking_heads,
                pre_scale_post_talking_heads = pre_scale_post_talking_heads,
                l2_distance = self.l2_distance,
                l2_distance_antipodal = self.l2_distance_antipodal,
                minkowski_curvature = minkowski_curvature,
                minkowski_geodesic = minkowski_geodesic,
                minkowski_antipodal = minkowski_antipodal,
                cog_signed = cog_signed,
                learned_distance_mlp = learned_distance_mlp,
                **gm_kw,
                **pos_emb_kwargs
            )

        # auto-dispatched fused mps / triton flash

        ad_tensors = (
            q, k, v, attn_bias, resolved_sink, minkowski_curvature,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads
        )
        has_fwd_ad = has_forward_ad(*ad_tensors)
        needs_ad = needs_autograd(*ad_tensors)
        has_fused_only = (
            self.has_talking_heads
            or self.softclamp_logits
            or exists(resolved_sink)
            or has_pos_emb(pos_emb_kwargs)
            or exists(rel_pos_emb_max_past)
            or exists(minkowski_curvature)
            or self.l2_distance_antipodal
            or self.cog_signed
            or exists(learned_distance_mlp)
            or has_gm
        )

        backend = self.auto_flash_backend(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            minkowski_curvature = minkowski_curvature,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
            learned_distance_mlp = learned_distance_mlp,
            pos_emb_kwargs = pos_emb_kwargs,
            grad_mask_kwargs = gm_kw,
            prefer_mps = needs_ad or exists(mask) or q_len > 1 or has_fused_only or self.l2_distance or q.shape[-1] != v.shape[-1],
            allow_triton = has_fused_only or self.l2_distance or exists(mask) or has_fwd_ad
        )

        if exists(backend):
            if exists(learned_distance_mlp):
                mlp_kwargs = dict(
                    causal = causal,
                    scale = default(self.scale, 1.0),
                    key_mask = mask,
                    attn_bias = attn_bias,
                    softclamp_value = softclamp,
                    sink_logits = resolved_sink,
                    cog_signed = cog_signed,
                    rel_proj_pos_bias = pos_emb_kwargs.get('rel_proj_pos_bias'),
                    pos_emb_prefix_kv = pos_emb_kwargs.get('pos_emb_prefix_kv', 0),
                    gqa_mod_layout = True,
                )
                if backend == 'mps':
                    return mps_learned_distance_flash_attention(q, k, v, learned_distance_mlp, **mlp_kwargs), Intermediates()

                return triton_learned_distance_flash_attention(
                    q, k, v, learned_distance_mlp,
                    dropout_p = self.dropout if self.training else 0.,
                    **mlp_kwargs
                ), Intermediates()
            fused_kwargs = dict(
                causal = causal,
                scale = self.scale,
                key_mask = mask,
                softclamp_value = softclamp,
                sink_logits = resolved_sink,
                gqa_mod_layout = True,
                pre_talking_heads = pre_talking_heads,
                post_talking_heads = post_talking_heads,
                pre_scale_post_talking_heads = pre_scale_post_talking_heads,
                l2_distance = self.l2_distance,
                l2_distance_antipodal = self.l2_distance_antipodal,
                minkowski_curvature = minkowski_curvature,
                minkowski_geodesic = minkowski_geodesic,
                minkowski_antipodal = minkowski_antipodal,
                cog_signed = cog_signed,
                **gm_kw,
                **pos_emb_kwargs
            )

            if backend == 'mps':
                return mps_flash_attention(q, k, v, **fused_kwargs), Intermediates()

            if backend == 'cpu_cutoff':
                return cpu_cutoff_inference_attention(q, k, v, attn_bias = attn_bias, **fused_kwargs), Intermediates()

            out = triton_flash_attention(
                q, k, v,
                dropout_p = self.dropout if self.training else 0.,
                attn_bias = attn_bias,
                **fused_kwargs
            )
            return out, Intermediates()

        if exists(fused_required := required_fused_feature(pos_emb_kwargs)):
            raise RuntimeError(
                f'{fused_required} requires a fused MPS or Triton flash attention backend '
                f'(got device={device}, dtype={q.dtype}, talking_heads={self.has_talking_heads}, attn_bias={exists(attn_bias)}, dropout={self.dropout if self.training else 0.})'
            )

        assert not has_fused_only, 'talking heads, softclamp, sink logits, cog_signed, antipodal l2, minkowski hyperbolic, and fused positional embeddings with flash = True require MPS/Triton flash attention or a compatible flash_fn'

        k, v = expand_kv(k, v, heads)

        if self.l2_distance:
            orig_scale = default(self.scale, q.shape[-1] ** -0.5)
            q, k = augment_l2_distance_qk(q, k)
            q = q * (orig_scale / (q.shape[-1] ** -0.5))
        elif exists(self.scale):
            default_scale = q.shape[-1] ** -0.5
            q = q * (self.scale / default_scale)

        # expand key padding mask

        if exists(mask):
            assert mask.ndim == 4
            mask = mask.expand(batch, heads, q_len, k_len)

        # handle kv cache - this should be bypassable in updated flash attention 2

        if k_len > q_len and causal:
            causal_mask = self.create_causal_mask(q_len, k_len, device = device)
            mask = and_masks((mask, ~causal_mask))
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
            if has_fwd_ad and device.type == 'mps':
                # MPS SDPA does not support forward-mode AD; use math attention fallback
                sim = einsum('b h i d, b h j d -> b h i j', q, k) * (q.shape[-1] ** -0.5)
                if exists(mask):
                    if mask.dtype == torch.bool:
                        sim = sim.masked_fill(~mask, -torch.finfo(sim.dtype).max)
                    else:
                        sim = sim + mask
                elif causal:
                    causal_mask = self.create_causal_mask(q.shape[-2], k.shape[-2], device = device)
                    sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)
                attn = F.softmax(sim, dim = -1, dtype = torch.float32).to(q.dtype)
                if self.training and self.dropout > 0.:
                    attn = F.dropout(attn, p = self.dropout, training = True)
                out = einsum('b h i j, b h j d -> b h i d', attn, v)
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
        rotary_pos_emb = None,
        context_rotary_pos_emb = None,
        polar_pos_emb = None,
        rel_proj_pos_bias = None,
        dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
        dual_polar_pos_emb: DualPolarPosEmb | None = None,
        rel_pos_emb_max_past: int | None = None,
        pos_emb_prefix_kv = 0,
        minkowski_curvature = None,
        minkowski_geodesic = False,
        minkowski_antipodal = False,
        learned_distance_mlp = None,
        grad_mask: GradMaskInput = None,
        grad_mask_q: GradMaskInput = None,
        grad_mask_k: GradMaskInput = None,
        grad_mask_v: GradMaskInput = None,
        grad_mask_bias: GradMaskInput = None,
    ):
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        assert not ((self.l2_distance or self.l2_distance_antipodal) and exists(minkowski_curvature)), 'l2_distance and minkowski_curvature are mutually exclusive'
        assert not ((minkowski_geodesic or minkowski_antipodal) and not exists(minkowski_curvature)), 'minkowski_geodesic and minkowski_antipodal require minkowski_curvature'
        assert not (exists(learned_distance_mlp) and (self.l2_distance or self.l2_distance_antipodal or exists(minkowski_curvature))), 'learned_distance_mlp is mutually exclusive with l2_distance and minkowski_curvature'
        assert not (exists(learned_distance_mlp) and any(map(exists, (rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, dual_rotary_pos_emb, dual_polar_pos_emb)))), 'learned_distance_mlp is only compatible with rel_proj_pos_bias, not rotary or polar positional embeddings'

        n, heads, kv_heads, device = q.shape[-2], q.shape[1], k.shape[1], q.device

        scale = default(self.scale, 1.0 if exists(learned_distance_mlp) else default_score_scale(
            q.shape[-1],
            l2_distance_antipodal = self.l2_distance_antipodal,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal
        ))

        causal = default(causal, self.causal)
        rel_pos_emb_max_past = default(rel_pos_emb_max_past, self.rel_pos_emb_max_past)

        if exists(rel_pos_emb_max_past):
            assert is_valid_rel_pos_emb_max_past(rel_pos_emb_max_past), (
                f'rel_pos_emb_max_past must be None or a non-negative int, got {rel_pos_emb_max_past!r}'
            )
            assert causal, 'rel_pos_emb_max_past requires causal = True'
            assert not exists(learned_distance_mlp), 'rel_pos_emb_max_past is not supported with learned_distance_mlp'

        # handle key padding mask

        is_block_mask = isinstance(mask, BlockMask)

        if exists(mask) and not is_block_mask and mask.ndim == 2:
            mask = rearrange(mask, 'b j -> b 1 1 j')

        # handle kv cached decoding

        if n == 1 and causal and not exists(rel_pos_emb_max_past):
            causal = False

        resolved_sink = default(sink_logits, self.head_attn_sink)
        gm_q, gm_k, gm_v, gm_bias = resolve_grad_masks(grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias)
        has_gm = has_any_grad_mask(gm_q, gm_k, gm_v, gm_bias)
        gm_kw = dict(grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_bias)

        pos_emb_kwargs = dict(
            rotary_pos_emb = rotary_pos_emb,
            context_rotary_pos_emb = context_rotary_pos_emb,
            polar_pos_emb = polar_pos_emb,
            rel_proj_pos_bias = rel_proj_pos_bias,
            dual_rotary_pos_emb = dual_rotary_pos_emb,
            dual_polar_pos_emb = dual_polar_pos_emb,
            rel_pos_emb_max_past = rel_pos_emb_max_past,
            pos_emb_prefix_kv = pos_emb_prefix_kv
        )
        has_fused_pos_emb = has_pos_emb(pos_emb_kwargs)
        has_fused_only = (
            self.has_talking_heads
            or self.softclamp_logits
            or exists(resolved_sink)
            or has_fused_pos_emb
            or exists(rel_pos_emb_max_past)
            or exists(minkowski_curvature)
            or self.l2_distance_antipodal
            or self.cog_signed
            or exists(learned_distance_mlp)
            or has_gm
        )
        use_flash = self.flash and not exists(attn_delta) and num_unrotated_kv == 0

        auto_backend = self.auto_flash_backend(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            minkowski_curvature = minkowski_curvature,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal,
            learned_distance_mlp = learned_distance_mlp,
            pos_emb_kwargs = pos_emb_kwargs,
            grad_mask_kwargs = gm_kw,
            allow_triton = has_fused_only or self.l2_distance or exists(mask) or has_forward_ad(q, k, v, attn_bias, resolved_sink, minkowski_curvature)
        )

        fused_required = required_fused_feature(pos_emb_kwargs)
        if exists(fused_required):
            if not self.flash:
                raise RuntimeError(f'{fused_required} requires flash = True with a fused MPS or Triton backend')
            if exists(dual_polar_pos_emb) and self.add_zero_kv:
                raise RuntimeError('add_zero_kv is not compatible with fused dual_polar_pos_emb')
            if not use_flash or is_block_mask or exists(prev_attn):
                raise RuntimeError(f'{fused_required} requires fused flash attention and cannot be combined with attn_delta, qkvo_rope prefix, prev_attn, or BlockMask')
            if self.flash_fn is F.scaled_dot_product_attention or (not exists(self.flash_fn) and not exists(auto_backend)):
                raise RuntimeError(
                    f'{fused_required} requires a fused MPS or Triton flash attention backend '
                    f'(got device={device}, dtype={q.dtype}, talking_heads={self.has_talking_heads}, attn_bias={exists(attn_bias)}, dropout={self.dropout if self.training else 0.})'
                )

        if use_flash and has_fused_only and not exists(self.flash_fn) and not exists(auto_backend):
            use_flash = False

        # keep kv heads compact when the flash backend supports modulo GQA natively

        native_gqa = (
            use_flash
            and not is_block_mask
            and (exists(auto_backend) or 'gqa_mod_layout' in self.flash_fn_params)
        )

        grouped_kv = 1 < kv_heads < heads and not (
            self.flash or is_block_mask or has_gm or exists(learned_distance_mlp)
            or self.l2_distance or self.l2_distance_antipodal
            or exists(minkowski_curvature) or num_unrotated_kv > 0
        )

        if kv_heads == 1:
            k, v = tuple(rearrange(t, 'b 1 n d -> b n d') for t in (k, v))
        elif kv_heads < heads and not (native_gqa or grouped_kv):
            k, v = tuple(repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kv_heads) for t in (k, v))

        # handle flex attention BlockMask

        if is_block_mask:
            assert not causal, 'causal masking should be encoded inside the BlockMask'
            assert not exists(attn_bias) and not exists(prev_attn) and not self.add_zero_kv and not has_fused_pos_emb and not has_gm
            assert not exists(attn_delta) and num_unrotated_kv == 0 and not exists(minkowski_curvature) and not self.l2_distance and not self.l2_distance_antipodal and not self.cog_signed and not exists(learned_distance_mlp)

            if k.ndim == 3:
                k, v = tuple(repeat(t, 'b ... -> b h ...', h = heads) for t in (k, v))

            flex_attn_fn = flex_attention
            if q.device.type in ('cuda', 'xpu') and not torch.compiler.is_compiling():
                flex_attn_fn = get_compiled_flex_attention()

            return flex_attn_fn(q, k, v, block_mask = mask, scale = scale), Intermediates()

        # handle zero kv, as means for allowing network to attend to nothing

        if self.add_zero_kv:
            assert not exists(polar_pos_emb) and not exists(dual_polar_pos_emb), 'add_zero_kv is not compatible with fused polar_pos_emb or dual_polar_pos_emb'
            k, v = tuple(pad_left_at_dim(t, 1, dim = -2, value = 0.) for t in (k, v))
            pos_emb_kwargs['pos_emb_prefix_kv'] = pos_emb_prefix_kv + 1

            mask = maybe(pad_left_at_dim)(mask, 1, value = True)
            attn_bias = maybe(pad_left_at_dim)(attn_bias, 1, value = 0.)
            if has_gm:
                gm_q, gm_k, gm_v, gm_bias = pad_grad_masks_cols((gm_q, gm_k, gm_v, gm_bias), 1, 1.0)
                gm_kw = dict(grad_mask_q = gm_q, grad_mask_k = gm_k, grad_mask_v = gm_v, grad_mask_bias = gm_bias)

        if use_flash:
            assert not exists(prev_attn), 'residual attention not compatible with flash attention'
            return self.flash_attn(
                q, k, v,
                mask = mask,
                attn_bias = attn_bias,
                sink_logits = sink_logits,
                flash_pack_seq_kwargs = flash_pack_seq_kwargs,
                causal = causal,
                minkowski_curvature = minkowski_curvature,
                minkowski_geodesic = minkowski_geodesic,
                minkowski_antipodal = minkowski_antipodal,
                learned_distance_mlp = learned_distance_mlp,
                **gm_kw,
                **pos_emb_kwargs
            )

        assert not has_fused_pos_emb, 'fused positional embeddings require flash = True with MPS/Triton flash attention or a compatible flash_fn'

        kv_einsum_eq = 'b j d' if k.ndim == 3 else 'b h j d'
        m_q = m_k = m_v = m_bias = None
        if has_gm:
            m_q, m_k, m_v, m_bias = materialize_grad_masks(
                (gm_q, gm_k, gm_v, gm_bias), q.shape[0], heads, q.shape[-2], k.shape[-2], device, torch.float32
            )

        if grouped_kv:
            grouped_q = rearrange(q, 'b (r h) i d -> b r h i d', h = kv_heads)
            sim = einsum('b r h i d, b h j d -> b r h i j', grouped_q, k)
            sim = rearrange(sim, 'b r h i j -> b (r h) i j') * scale
        elif exists(learned_distance_mlp) and not has_gm:
            sim = learned_distance_pairwise(q, k, learned_distance_mlp) * scale
        else:
            if exists(learned_distance_mlp):
                ld_spec = extract_fusable_mlp(learned_distance_mlp)
                if exists(ld_spec):
                    n_rest = len(ld_spec.rest_weights)
                    sim_params = (ld_spec.w1, ld_spec.b1, *ld_spec.rest_weights, *ld_spec.rest_biases)
                    def _raw_sim(qi, ki, ps):
                        spec_i = replace(ld_spec, w1 = ps[0], b1 = ps[1], rest_weights = ps[2 : 2 + n_rest], rest_biases = ps[2 + n_rest:])
                        return learned_distance_pairwise(qi, ki, spec_i) * scale
                else:
                    ld_named = tuple(learned_distance_mlp.named_parameters())
                    ld_names = tuple(n for n, _ in ld_named)
                    ld_bufs = dict(learned_distance_mlp.named_buffers())
                    sim_params = tuple(p for _, p in ld_named)
                    def _raw_sim(qi, ki, ps):
                        state = {**ld_bufs, **dict(zip(ld_names, ps))}
                        return torch_naive_pairwise(qi, ki, lambda diff: torch.func.functional_call(learned_distance_mlp, state, (diff,))) * scale
            else:
                sim_params = (minkowski_curvature,) if exists(minkowski_curvature) else ()
                def _raw_sim(qi, ki, ps):
                    if exists(minkowski_curvature):
                        c = ps[0]
                        if minkowski_antipodal:
                            s = qk_antipodal_minkowski_sim(qi, ki, c)
                        elif minkowski_geodesic:
                            s = qk_minkowski_geodesic_sim(qi, ki, c)
                        else:
                            s = qk_minkowski_sim(qi, ki, c)
                    elif self.l2_distance_antipodal:
                        s = qk_antipodal_euclidean_sim(qi, ki)
                    elif self.l2_distance:
                        s = -qk_l2_dist_squared(qi, ki)
                    else:
                        s = einsum(f'b h i d, {kv_einsum_eq} -> b h i j', qi, ki)
                    return s * scale

            sim = modulate_sim_grad(_raw_sim, q, k, params = sim_params, m_q = m_q, m_k = m_k, m_bias = m_bias) if has_gm else _raw_sim(q, k, sim_params)

        if exists(prev_attn):
            sim = sim + prev_attn

        qk_similarities = sim.clone()

        if exists(self.pre_scale_post_talking_heads):
            pre_to_post_scale = self.pre_scale_post_talking_heads(sim)

        if exists(self.pre_softmax_talking_heads):
            sim = sim + self.pre_softmax_talking_heads(sim)

        if exists(attn_bias):
            sim = sim + scale_grad(attn_bias, m_bias)

        if self.softclamp_logits:
            sim = softclamp(sim, self.logit_softclamp_value)

        # pre-masking - handle cog by storing sign

        cog_mask_4d = None
        if self.cog_signed:
            cog_mask = self.get_cog_signed(heads, device)
            if torch.is_tensor(cog_mask):
                cog_mask_4d = rearrange(cog_mask, 'h -> 1 h 1 1')
            sim_sign, sim = split_cog_sign_mag(sim, cog_mask_4d)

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
            sim = sim + scale_grad(self.cope(q, sim), m_bias)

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
                attn_sink_sign, attn_sink = split_cog_sign_mag(attn_sink, cog_mask_4d)
                sim_sign = cat((attn_sink_sign.type(dtype), sim_sign), dim = -1)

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
        v_eq = 'bhij,bjd->bhid' if k.ndim == 3 else 'bhij,bhjd->bhid'

        if num_unrotated_kv > 0:
            prefix = num_unrotated_kv + int(self.add_zero_kv)
            mv_prefix = slice_grad_mask_4d(m_v, 0, q.shape[-2], 0, prefix)
            mv_content = slice_grad_mask_4d(m_v, 0, q.shape[-2], prefix, k.shape[-2])
            value_prefix_out = modulate_v_out(attn[..., :prefix], v[..., :prefix, :], mv_prefix, v_eq)
            out = modulate_v_out(attn[..., prefix:], v[..., prefix:, :], mv_content, v_eq)
        elif grouped_kv:
            grouped_attn = rearrange(attn, 'b (r h) i j -> b r h i j', h = kv_heads)
            out = einsum('b r h i j, b h j d -> b r h i d', grouped_attn, v)
            out = rearrange(out, 'b r h i d -> b (r h) i d')
        else:
            out = modulate_v_out(attn, v, m_v, v_eq)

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
