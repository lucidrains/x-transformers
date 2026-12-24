from __future__ import annotations

from typing import Callable, Sequence

from torch.nn import Module

from x_transformers.attend.attend import Attend, exists, default
from x_transformers.attend.learned_distance_mlp import LearnedDistanceMLP, extract_fusable_mlp
from x_transformers.attend.mps_flash import mps_flash_attention
from x_transformers.attend.mps_learned_distance import mps_learned_distance_flash_attention
from x_transformers.attend.triton_flash import triton_flash_attention
from x_transformers.attend.triton_learned_distance import triton_learned_distance_flash_attention

# learned subtraction attention - Zhao, Jia & Koltun (CVPR 2020)
# https://arxiv.org/abs/2004.13621

class LearnedDistanceAttend(Module):
    def __init__(
        self,
        heads: int | None = None,
        dim_head: int | None = None,
        expansion: float = 2.,
        depth: int = 2,
        hidden_dim: int | None = None,
        hidden_dims: int | Sequence[int] | None = None,
        activation: str | Callable | Module | Sequence[str | Callable | Module] = 'silu',
        bias: bool = True,
        final_bias: bool = False,
        per_head: bool = True,
        negate: bool = False,
        mlp: Module | None = None,
        scale: float | None = None,
        flash: bool = False,
        flash_fn: Callable | None = None,
        **attend_kwargs
    ):
        super().__init__()

        if isinstance(mlp, LearnedDistanceMLP):
            self.distance_mlp = mlp
        else:
            if not exists(dim_head) and exists(mlp):
                spec = extract_fusable_mlp(mlp)
                dim_head = spec.dim_in if exists(spec) else None

            assert exists(dim_head), 'dim_head must be specified for LearnedDistanceAttend'

            self.distance_mlp = LearnedDistanceMLP(
                dim = dim_head,
                heads = heads,
                expansion = expansion,
                depth = depth,
                hidden_dim = hidden_dim,
                hidden_dims = hidden_dims,
                activation = activation,
                bias = bias,
                final_bias = final_bias,
                per_head = per_head,
                negate = negate,
                mlp = mlp
            )

        if 'sdp_kwargs' in attend_kwargs and not exists(attend_kwargs['sdp_kwargs']):
            attend_kwargs.pop('sdp_kwargs')

        flash_fn = {
            mps_flash_attention: mps_learned_distance_flash_attention,
            triton_flash_attention: triton_learned_distance_flash_attention
        }.get(flash_fn, flash_fn)

        self.attend = Attend(
            heads = heads,
            scale = default(scale, 1.),
            flash = flash or exists(flash_fn),
            flash_fn = flash_fn,
            **attend_kwargs
        )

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
            learned_distance_mlp = self.distance_mlp,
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
            learned_distance_mlp = self.distance_mlp,
            **kwargs
        )
        return (out, intermediates) if return_intermediates else out
