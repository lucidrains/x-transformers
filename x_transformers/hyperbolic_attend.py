from __future__ import annotations

import math
from typing import Callable, Literal

import torch
from torch import nn, cat
from torch.nn import Module, Parameter
import torch.nn.functional as F

import einx
from einops import rearrange, repeat, einsum

from x_transformers.attend import Attend, exists, default, create_causal_mask

# helpers

def safe_norm(t, dim = -1, keepdim = False, eps = 1e-6):
    return (t.square().sum(dim = dim, keepdim = keepdim) + eps ** 2).sqrt()

def inv_softplus(x: float) -> float:
    assert x > 0., f'initial curvature must be positive for softplus, got {x}'
    return x + math.log(-math.expm1(-x)) if x < 20. else float(x)

# hyperbolic geometry primitives
# https://arxiv.org/abs/2610.20009, https://arxiv.org/abs/1805.09786

def expmap_0(u, c, max_norm = 15., eps = 1e-6):
    dtype, sqrt_c = u.dtype, math.sqrt(c)
    u = u.float()

    norm = safe_norm(u, keepdim = True, eps = eps)
    z = (sqrt_c * norm).clamp(max = max_norm)

    time = z.cosh() / sqrt_c
    space = (u / norm) * (z.sinh() / sqrt_c)
    return cat((time, space), dim = -1).to(dtype)

def qk_hyperboloid(q, k, inv_c):
    q0, k0 = ((t.float().square().sum(dim = -1, keepdim = True) + inv_c).sqrt().to(t.dtype) for t in (q, k))
    return cat((-q0, q), dim = -1), cat((k0, k), dim = -1)

def hyperboloid_geodesic_dist(q, k, c, eps = 1e-6):
    dtype, sqrt_c = q.dtype, math.sqrt(c)
    q, k = q.float(), k.float()

    q_norm = safe_norm(q, eps = eps)
    k_norm = safe_norm(k, eps = eps)

    q_unit = q / rearrange(q_norm, '... -> ... 1')
    k_unit = k / rearrange(k_norm, '... -> ... 1')

    q_rad = 0.5 * (sqrt_c * q_norm).asinh()
    k_rad = 0.5 * (sqrt_c * k_norm).asinh()

    radial = einx.subtract('b h i, b h j -> b h i j', q_rad, k_rad).sinh()
    cos = einsum(q_unit, k_unit, 'b h i d, b h j d -> b h i j')
    one_minus_cos = (1. - cos).clamp(min = 0.)

    norm_prod = einx.multiply('b h i, b h j -> b h i j', q_norm, k_norm)
    chord = (radial.square() + 0.5 * c * norm_prod * one_minus_cos + eps ** 2).sqrt()

    return ((2. / sqrt_c) * chord.asinh()).to(dtype)

# main class

class HyperbolicAttend(Module):
    def __init__(
        self,
        heads = None,
        dim_head = None,
        kv_heads = None,
        mode: Literal['geodesic', 'minkowski'] = 'geodesic',
        curvature = None,
        learned_curvature = False,
        scale = None,
        qk_norm = False,
        causal = False,
        dropout = 0.,
        eps = 1e-6,
        flash = False,
        flash_fn: Callable | None = None,
        pre_talking_heads = False,
        post_talking_heads = False,
        pre_scale_post_talking_heads = False,
        softclamp_logits = False,
        logit_softclamp_value = 50.,
        head_learned_sink = False,
        add_zero_kv = False,
    ):
        super().__init__()
        assert mode in ('geodesic', 'minkowski')

        is_geodesic = mode == 'geodesic'
        flash = flash or exists(flash_fn)

        assert not (is_geodesic and learned_curvature), 'learned per-head curvature is only supported for minkowski mode'
        assert not (is_geodesic and flash), 'flash attention is only supported for minkowski mode'

        curvature = default(curvature, 0.5 if is_geodesic else 1.)
        assert curvature > 0. if is_geodesic else curvature >= 0.

        self.mode = mode
        self.curvature = curvature
        self.learned_curvature = learned_curvature
        self.eps = eps
        self.causal = causal
        self.scale = scale
        self.dropout = nn.Dropout(dropout)

        self.share_qk_proj = is_geodesic
        self.log_scale = None
        self.raw_curvature = None
        self.attend = None

        if is_geodesic:
            assert exists(heads) and exists(dim_head)
            kv_heads = default(kv_heads, heads)
            bound = math.sqrt(3. / (dim_head + 1))

            self.q_weight = Parameter(torch.empty(heads, dim_head + 1, dim_head).uniform_(-bound, bound))
            self.q_bias = Parameter(torch.zeros(heads, 1, dim_head))
            self.k_weight = Parameter(torch.empty(kv_heads, dim_head + 1, dim_head).uniform_(-bound, bound))
            self.k_bias = Parameter(torch.zeros(kv_heads, 1, dim_head))

            init_scale = default(scale, 2.)
            self.log_scale = Parameter(torch.full((1, heads, 1, 1), math.log(init_scale)))
        else:
            if learned_curvature:
                assert exists(heads), 'heads must be specified when learned_curvature is enabled'
                self.raw_curvature = Parameter(torch.full((heads,), inv_softplus(float(curvature))))

            self.attend = Attend(
                heads = heads,
                causal = causal,
                dropout = dropout,
                scale = scale,
                qk_norm = qk_norm,
                flash = flash,
                flash_fn = flash_fn,
                pre_talking_heads = pre_talking_heads,
                post_talking_heads = post_talking_heads,
                pre_scale_post_talking_heads = pre_scale_post_talking_heads,
                softclamp_logits = softclamp_logits,
                logit_softclamp_value = logit_softclamp_value,
                head_learned_sink = head_learned_sink,
                add_zero_kv = add_zero_kv,
            )

    def get_curvature(self):
        if exists(self.raw_curvature):
            return F.softplus(self.raw_curvature)
        return self.curvature

    def can_fuse_pos_emb(
        self,
        q, k, v,
        *,
        mask = None,
        attn_bias = None,
        **pos_emb_kwargs
    ) -> bool:
        if self.mode != 'minkowski':
            return False

        return self.attend.can_fuse_pos_emb(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            minkowski_curvature = self.get_curvature(),
            **pos_emb_kwargs
        )

    def transform_qk(self, q, k):
        if self.mode != 'geodesic':
            return q, k

        q_hyp = expmap_0(q, self.curvature, eps = self.eps)
        k_hyp = q_hyp if q is k else expmap_0(k, self.curvature, eps = self.eps)

        q = einsum(q_hyp, self.q_weight, 'b h n i, h i o -> b h n o') + self.q_bias
        k = einsum(k_hyp, self.k_weight, 'b h n i, h i o -> b h n o') + self.k_bias
        return q, k

    def forward(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        causal = None,
        **kwargs
    ):
        if self.mode == 'minkowski':
            out, _ = self.attend(
                q, k, v,
                mask = mask,
                attn_bias = attn_bias,
                causal = causal,
                minkowski_curvature = self.get_curvature(),
                **kwargs
            )
            return out

        n, heads, kv_heads, device, dtype = q.shape[-2], q.shape[1], k.shape[1], q.device, q.dtype
        causal = default(causal, self.causal) and n > 1

        if kv_heads < heads:
            k, v = tuple(repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kv_heads) for t in (k, v))

        scale = self.log_scale.exp().to(dtype) if exists(self.log_scale) else default(self.scale, q.shape[-1] ** -0.5)

        sim = -hyperboloid_geodesic_dist(q, k, self.curvature, eps = self.eps) * scale

        if exists(attn_bias):
            sim = sim + attn_bias

        mask_value = -torch.finfo(sim.dtype).max

        if exists(mask):
            if mask.ndim == 2:
                mask = rearrange(mask, 'b j -> b 1 1 j')
            sim = sim.masked_fill(~mask, mask_value)

        if causal:
            i, j = sim.shape[-2:]
            causal_mask = create_causal_mask(i, j, device = device)
            sim = sim.masked_fill(causal_mask, mask_value)

        attn = F.softmax(sim, dim = -1, dtype = torch.float32).type(dtype)
        attn = self.dropout(attn)

        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        if exists(mask):
            row_is_entirely_masked = ~mask.any(dim = -1, keepdim = True)
            out = out.masked_fill(row_is_entirely_masked, 0.)

        return out
