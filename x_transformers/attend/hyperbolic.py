from __future__ import annotations

import math
from typing import Callable

import torch
from torch.nn import Module, Parameter
import torch.nn.functional as F

from x_transformers.attend.attend import Attend, exists, default
from x_transformers.spaces import inv_softplus

# main class

class HyperbolicAttend(Module):
    def __init__(
        self,
        heads = None,
        dim_head = None,
        geodesic = False,
        antipodal = False,
        curvature = None,
        learned_curvature = False,
        scale = None,
        qk_norm = False,
        causal = False,
        dropout = 0.,
        flash = False,
        flash_fn: Callable | None = None,
        **attend_kwargs
    ):
        super().__init__()
        is_geodesic = geodesic or antipodal
        curvature = default(curvature, 0.25 if is_geodesic else 1.)
        if torch.is_tensor(curvature):
            assert bool((curvature >= 0.).all().item()), 'curvature must be non-negative'
            curv_init_val = float(curvature.float().mean().item())
        else:
            assert curvature >= 0., 'curvature must be non-negative'
            curv_init_val = float(curvature)

        self.geodesic = geodesic and not antipodal
        self.antipodal = antipodal
        self.curvature = curvature
        self.learned_curvature = learned_curvature

        self.raw_curvature = None
        if learned_curvature:
            assert exists(heads), 'heads must be specified when learned_curvature is enabled'
            assert curv_init_val > 0., 'initial curvature must be positive when learned_curvature is enabled'
            self.raw_curvature = Parameter(torch.full((heads,), inv_softplus(curv_init_val)))

        attend_scale = scale
        if is_geodesic and not exists(attend_scale) and exists(dim_head) and not qk_norm:
            # exact unit-variance logit scale at ||q||^2 ~ ||k||^2 ~ dim_head
            base = 1. + 0.5 * curv_init_val * dim_head
            attend_scale = math.sqrt(base / 2.) if antipodal else math.sqrt(2. * base)

        self.attend = Attend(
            heads = heads,
            causal = causal,
            dropout = dropout,
            scale = attend_scale,
            qk_norm = qk_norm,
            flash = flash or exists(flash_fn),
            flash_fn = flash_fn,
            **attend_kwargs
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
            minkowski_geodesic = self.geodesic,
            minkowski_antipodal = self.antipodal,
            **pos_emb_kwargs
        )

    def forward(
        self,
        q, k, v,
        mask = None,
        attn_bias = None,
        causal = None,
        return_intermediates = False,
        **kwargs
    ):
        out, intermediates = self.attend(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            causal = causal,
            minkowski_curvature = self.get_curvature(),
            minkowski_geodesic = self.geodesic,
            minkowski_antipodal = self.antipodal,
            **kwargs
        )
        return (out, intermediates) if return_intermediates else out
