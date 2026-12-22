from __future__ import annotations

import math
from typing import Callable

import torch
from torch.nn import Module, Parameter
import torch.nn.functional as F

from x_transformers.attend import Attend, exists, default
from x_transformers.spaces import inv_softplus

# main class

class HyperbolicAttend(Module):
    def __init__(
        self,
        heads = None,
        dim_head = None,
        antipodal = False,
        curvature = None,
        learned_curvature = False,
        scale = None,
        qk_norm = False,
        causal = False,
        dropout = 0.,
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
        curvature = default(curvature, 0.25 if antipodal else 1.)
        assert curvature >= 0.

        self.antipodal = antipodal
        self.curvature = curvature
        self.learned_curvature = learned_curvature

        self.raw_curvature = None
        if learned_curvature:
            assert exists(heads), 'heads must be specified when learned_curvature is enabled'
            assert curvature > 0., 'initial curvature must be positive when learned_curvature is enabled'
            self.raw_curvature = Parameter(torch.full((heads,), inv_softplus(float(curvature))))

        attend_scale = scale
        if antipodal and not exists(attend_scale) and exists(dim_head) and not qk_norm:
            # exact unit-variance logit scale for d_H(q, k^-; c) - d_H(q, k; c) at ||q||^2 ~ ||k||^2 ~ dim_head
            attend_scale = math.sqrt((1. + 0.5 * float(curvature) * dim_head) / 2.)

        self.attend = Attend(
            heads = heads,
            causal = causal,
            dropout = dropout,
            scale = attend_scale,
            qk_norm = qk_norm,
            flash = flash or exists(flash_fn),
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
        return F.softplus(self.raw_curvature) if exists(self.raw_curvature) else self.curvature

    def can_fuse_pos_emb(
        self,
        q, k, v,
        *,
        mask = None,
        attn_bias = None,
        **pos_emb_kwargs
    ) -> bool:
        return self.attend.can_fuse_pos_emb(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            minkowski_curvature = self.get_curvature(),
            minkowski_antipodal = self.antipodal,
            **pos_emb_kwargs
        )

    def forward(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        causal = None,
        **kwargs
    ):
        out, _ = self.attend(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            causal = causal,
            minkowski_curvature = self.get_curvature(),
            minkowski_antipodal = self.antipodal,
            **kwargs
        )
        return out
