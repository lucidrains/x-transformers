from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from torch_einops_utils.shape import exists

from x_transformers.causal_seq_cond import apply_scale_offset
from x_transformers.feedforward.ff_utils import (
    FF_ACT_GELU,
    FF_ACT_GELU_TANH,
    FF_ACT_RELU,
    FF_ACT_RELU_SQUARED,
    FF_ACT_SIGMOID,
    FF_ACT_SILU,
    FusedBackend,
    has_module_hooks,
    is_fusable_cond_scale_offset,
    normalize_fused_backend,
    resolve_ff_act_id,
    run_feedforward,
)
from x_transformers.feedforward.mps_feedforward import (
    assert_mps_feedforward_available,
    can_use_mps_feedforward,
    is_mps_feedforward_available,
    mps_feedforward,
    mps_feedforward_act,
)
from x_transformers.feedforward.triton_feedforward import (
    HAS_TRITON,
    assert_triton_feedforward_available,
    can_use_triton_feedforward,
    is_triton_feedforward_available,
    is_triton_interpret,
    triton_feedforward,
    triton_feedforward_act,
)

# backend dispatch

def resolve_fused_config(
    fused: bool | FusedBackend,
    activation,
    relu_squared_cls = None
) -> tuple[FusedBackend, int | None]:
    backend = normalize_fused_backend(fused)

    if backend == 'mps':
        assert_mps_feedforward_available()
    elif backend == 'triton':
        assert_triton_feedforward_available()

    act_id = resolve_ff_act_id(activation, relu_squared_cls)
    assert not (backend in ('mps', 'triton') and not exists(act_id)), (
        f'fused={backend!r} does not support {type(activation).__name__}'
    )
    return backend, act_id

def should_try_fused_feedforward(x: Tensor, backend: FusedBackend, act_id: int | None) -> bool:
    if backend == 'torch' or not exists(act_id):
        return False
    if backend in ('mps', 'triton'):
        return True
    if x.device.type == 'mps':
        return is_mps_feedforward_available()
    return (x.device.type in ('cuda', 'xpu') or is_triton_interpret()) and is_triton_feedforward_available()

def fused_feedforward_act(
    x: Tensor,
    bias: Tensor | None = None,
    *,
    seed: int | None = None,
    backend: bool | FusedBackend = 'auto',
    **kwargs,
) -> Tensor | None:
    chosen = normalize_fused_backend(backend)
    if chosen == 'torch':
        return None
    if chosen == 'mps' or (chosen == 'auto' and can_use_mps_feedforward(x, bias = bias, **kwargs)):
        return mps_feedforward_act(x, bias, seed = seed, **kwargs)
    if chosen == 'triton' or (chosen == 'auto' and can_use_triton_feedforward(x, bias = bias, **kwargs)):
        return triton_feedforward_act(x, bias, seed = seed, **kwargs)
    return None

def fused_feedforward(
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
    *,
    deep_embed: Tensor | None = None,
    backend: bool | FusedBackend = 'auto',
    **kwargs,
) -> Tensor | None:
    return run_feedforward(fused_feedforward_act, x, w_in, w_out, b_in, b_out, deep_embed = deep_embed, backend = backend, **kwargs)

# module helpers

def try_fused_proj_act(
    linear: nn.Linear,
    x: Tensor,
    *,
    scale_offset = None,
    **fused_kwargs
) -> tuple[Tensor | None, Tensor]:
    if type(linear) is nn.Linear and not has_module_hooks(linear):
        proj, bias = F.linear(x, linear.weight), linear.bias
    else:
        proj, bias = linear(x), None

    scale, offset = scale_offset if exists(scale_offset) else (None, None)

    if exists(scale_offset) and not is_fusable_cond_scale_offset(proj, scale, offset):
        if exists(bias):
            proj, bias = proj + bias.to(proj.dtype), None

        proj = apply_scale_offset(proj, scale, offset)
        scale = offset = None

    out = fused_feedforward_act(proj, bias = bias, scale = scale, offset = offset, **fused_kwargs)
    if exists(out):
        return out, proj

    if exists(bias):
        proj = proj + bias.to(proj.dtype)
    if exists(offset):
        proj = apply_scale_offset(proj, scale, offset)

    return None, proj

def try_fused_ff_forward(
    ff: nn.Sequential,
    x: Tensor,
    *,
    training: bool,
    cond_scale_offset = None,
) -> Tensor | None:
    proj_in = ff[0]
    drop_mod = ff[1] if (len(ff) > 1 and isinstance(ff[1], nn.Dropout)) else None

    if not (
        exists(drop_mod)
        and training
        and 0. < drop_mod.p < 1.
        and should_try_fused_feedforward(x, proj_in.fused_backend, proj_in.fused_act_id)
        and not has_module_hooks(proj_in)
        and not has_module_hooks(drop_mod)
    ):
        return None

    hidden = proj_in(x, scale_offset = cond_scale_offset, dropout_p = drop_mod.p)
    return ff[2:](hidden)
