from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial, wraps
from typing import Callable, Literal, get_args

import torch
from torch import nn, tensor, Tensor, cat, is_tensor
from torch.amp import autocast
from torch.nn import Module, ModuleList, Parameter
import torch.nn.functional as F

from einops import rearrange, repeat, reduce, einsum
from torch_einops_utils import pad_right_at_dim, pack_with_inverse, tree_map_tensor_to_device
from torch_einops_utils.shape import exists, default, is_shape, size

from x_transformers.attend.flash_utils import (
    ANTIPODAL_EPS,
    DIST_MODE_EUCLIDEAN_SQ,
    DIST_MODE_EUCLIDEAN,
    DIST_MODE_MINKOWSKI_SIM,
    DIST_MODE_MINKOWSKI_SQ,
    DIST_MODE_MINKOWSKI_GEOD,
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_MINKOWSKI,
    eval_jvp_via_vjp,
    eval_vjp,
    needs_higher_order
)
from x_transformers.attend.mps_flash import (
    is_mps_flash_available,
    mps_distance_fwd,
    mps_distance_bwd
)
from x_transformers.attend.triton_flash import (
    is_triton_flash_available,
    is_valid_triton_device,
    triton_distance_fwd,
    triton_distance_bwd
)

# constants

LinearNoBias = partial(nn.Linear, bias = False)

DistanceBackend = Literal['auto', 'mps', 'triton', 'torch', 'cpu']
VALID_BACKENDS = get_args(DistanceBackend)

MINKOWSKI_DIST_MODES = {
    DIST_MODE_MINKOWSKI_SIM,
    DIST_MODE_MINKOWSKI_SQ,
    DIST_MODE_MINKOWSKI_GEOD,
    DIST_MODE_ANTIPODAL_MINKOWSKI
}

ANTIPODAL_DIST_MODES = {
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_MINKOWSKI
}

FUSED_KERNELS = dict(
    mps = (mps_distance_fwd, mps_distance_bwd),
    triton = (triton_distance_fwd, triton_distance_bwd)
)

EMBED_SPACE_KWARGS = (
    'embed_space',
    'hyperspherical_embed',
    'euclidean_embed',
    'minkowski_embed',
    'embed_kwargs',
    'token_emb'
)

LOGIT_SPACE_KWARGS = (
    'logit_space',
    'hyperspherical_logits',
    'euclidean_logits',
    'minkowski_logits',
    'logits_head_kwargs',
    'to_logits',
    'tie_embedding',
    'tie_embedding_scale'
)

_DISTANCE_BACKEND: DistanceBackend = 'auto'

# helpers

def l2norm(t):
    return F.normalize(t, p = 2, dim = -1)

def compute_dtype(*tensors) -> torch.dtype:
    has_fp64 = any(is_tensor(t) and t.dtype == torch.float64 for t in tensors)
    return torch.float64 if has_fp64 else torch.float32

def disable_autocast(fn):
    @wraps(fn)
    def inner(*args, **kwargs):
        tensor_arg = next((arg for arg in (*args, *kwargs.values()) if is_tensor(arg)), None)

        if not exists(tensor_arg):
            return fn(*args, **kwargs)

        with autocast(tensor_arg.device.type, enabled = False):
            return fn(*args, **kwargs)

    return inner

def inv_softplus(x: float) -> float:
    assert x > 0., f'initial curvature must be positive for softplus, got {x}'
    return x + math.log(-math.expm1(-x)) if x < 20. else float(x)

# distance backend

def validate_backend(backend: str) -> DistanceBackend:
    assert backend in VALID_BACKENDS, f'invalid distance backend {backend!r}; choose from {VALID_BACKENDS}'
    return backend

def get_distance_backend() -> DistanceBackend:
    if _DISTANCE_BACKEND != 'auto':
        return _DISTANCE_BACKEND

    env_backend = os.environ.get('X_TRANSFORMERS_DISTANCE_BACKEND', 'auto').lower()
    return validate_backend(env_backend)

def set_distance_backend(backend: DistanceBackend):
    global _DISTANCE_BACKEND
    _DISTANCE_BACKEND = validate_backend(backend)

@contextmanager
def use_distance_backend(backend: DistanceBackend):
    prev = _DISTANCE_BACKEND
    set_distance_backend(backend)
    try:
        yield
    finally:
        set_distance_backend(prev)

def can_use_mps(device: torch.device) -> bool:
    return device.type == 'mps' and is_mps_flash_available()

def can_use_triton(device: torch.device) -> bool:
    return is_triton_flash_available() and is_valid_triton_device(device)

def resolve_distance_backend(device: torch.device, backend: DistanceBackend | None = None) -> str:
    chosen = validate_backend(default(backend, get_distance_backend))

    if chosen in ('torch', 'cpu'):
        return chosen

    if chosen == 'mps':
        assert can_use_mps(device), 'mps distance backend requires an MPS tensor and torch.mps.compile_shader'
        return 'mps'

    if chosen == 'triton':
        assert can_use_triton(device), 'triton distance backend requires Triton on CUDA/XPU (or TRITON_INTERPRET=1)'
        return 'triton'

    if can_use_mps(device):
        return 'mps'

    if can_use_triton(device):
        return 'triton'

    return 'torch'

# hyperbolic math

# Taylor-guarded ratios avoiding 0/0 as c -> 0

def taylor_near_zero(u):
    return u < (1e-4 if u.dtype == torch.float64 else 1e-2)

def asinh_over_sqrt(u):
    near_zero = taylor_near_zero(u)
    sqrt_u = u.masked_fill(near_zero, 1.).sqrt()
    taylor = 1. - u * (1. / 6. - u * (3. / 40. - u * (5. / 112. - u * (35. / 1152.))))
    return torch.where(near_zero, taylor, sqrt_u.asinh() / sqrt_u)

def sinh_over_sqrt(u):
    near_zero = taylor_near_zero(u)
    sqrt_u = u.masked_fill(near_zero, 1.).sqrt()
    taylor = 1. + u * (1. / 6. + u * (1. / 120. + u * (1. / 5040. + u * (1. / 362880.))))
    return torch.where(near_zero, taylor, sqrt_u.sinh() / sqrt_u)

def asinh_over_x(x):
    return asinh_over_sqrt(x.square())

def sinh_over_x(x):
    return sinh_over_sqrt(x.square())

# hyperboloid H^d_c origin expmap & logmap (spatial coords)

@disable_autocast
def expmap_0_spatial(tangent, curvature, max_norm = 15., cap_margin = 10., eps = 1e-6):
    orig_dtype = tangent.dtype
    dtype = compute_dtype(tangent, curvature)

    t = tangent.to(dtype)
    c = curvature.to(dtype) if is_tensor(curvature) else float(curvature)

    radius_sq = c * (reduce(t.square(), '... d -> ... 1', 'sum') + eps ** 2)
    over_max = radius_sq > (max_norm ** 2)

    safe_r = radius_sq.masked_fill(~over_max, 1.).sqrt()
    excess = (safe_r - max_norm).clamp(min = 0.)
    capped = (max_norm + cap_margin * (excess / cap_margin).tanh()).masked_fill(~over_max, 1.)

    scale = torch.where(over_max, capped.sinh() / safe_r, sinh_over_sqrt(radius_sq))
    return (scale * t).to(orig_dtype)

@disable_autocast
def logmap_0_spatial(spatial, curvature, eps = 1e-6):
    orig_dtype = spatial.dtype
    dtype = compute_dtype(spatial, curvature)

    s = spatial.to(dtype)
    c = curvature.to(dtype) if is_tensor(curvature) else float(curvature)

    radius_sq = c * (reduce(s.square(), '... d -> ... 1', 'sum') + eps ** 2)
    return (asinh_over_sqrt(radius_sq) * s).to(orig_dtype)

# cancellation-free x_0 * y_0 - 1/c, d_L^2 = 2 * (hyp - x . y)

def minkowski_hyp_term(x_sq, y_sq, curvature):
    u_x = (1. + curvature * x_sq).sqrt()
    u_y = (1. + curvature * y_sq).sqrt()
    return (x_sq + y_sq + curvature * x_sq * y_sq) / (1. + u_x * u_y)

# H^d_c geodesic distance from squared Lorentz chord

def lorentz_sq_to_geodesic(lorentz_sq, curvature):
    return lorentz_sq.sqrt() * asinh_over_sqrt(0.25 * curvature * lorentz_sq)

# pairwise distances

def batched_mm(a: Tensor, b: Tensor) -> Tensor:
    if is_shape(a, '1 _ _'):
        return rearrange(torch.mm(a[0], b[0]), 'm n -> 1 m n')

    return torch.bmm(a, b)

class FusedPairwiseDistance(torch.autograd.Function):
    @staticmethod
    @disable_autocast
    def forward(x: Tensor, y: Tensor, curv: Tensor | None, mode: int, eps: float, backend: str):
        orig_dtype = torch.promote_types(x.dtype, y.dtype)

        x_f32 = x.float().contiguous()
        y_f32 = y.float().contiguous()

        dot = batched_mm(x_f32, y_f32.mT).contiguous()
        x_sq = reduce(x_f32.square(), 'b m d -> b m', 'sum').contiguous()
        y_sq = reduce(y_f32.square(), 'b n d -> b n', 'sum').contiguous()

        if mode in MINKOWSKI_DIST_MODES:
            curv_f32 = curv.float().contiguous()
            curv_col = rearrange(curv_f32, 'b -> b 1')
            u_x = (1. + curv_col * x_sq).sqrt().contiguous()
            u_y = (1. + curv_col * y_sq).sqrt().contiguous()
        else:
            curv_f32 = u_x = u_y = x_sq.new_empty(1)

        fwd_fn, _ = FUSED_KERNELS[backend]
        out = fwd_fn(dot, x_sq, y_sq, u_x, u_y, curv_f32, mode, eps)
        return out.to(orig_dtype), dot, x_sq, y_sq, u_x, u_y

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, y, curv, mode, eps, backend = inputs
        out, dot, x_sq, y_sq, u_x, u_y = output
        ctx.mark_non_differentiable(dot, x_sq, y_sq, u_x, u_y)
        ctx.mode = mode
        ctx.eps = eps
        ctx.backend = backend
        ctx.dtypes = (x.dtype, y.dtype, curv.dtype if exists(curv) else torch.float32)
        ctx.save_for_backward(x, y, curv, dot, x_sq, y_sq, u_x, u_y)
        ctx.save_for_forward(x, y, curv, out)

    @staticmethod
    @disable_autocast
    def jvp(ctx, t_x: Tensor | None, t_y: Tensor | None, t_curv: Tensor | None, *_):
        x, y, curv, out = ctx.saved_for_forward
        mode, eps = ctx.mode, ctx.eps
        out_t = eval_jvp_via_vjp(
            lambda a, b, c: torch_pairwise_distance(a, b, c, mode, eps),
            (x, y, curv),
            (t_x, t_y, t_curv),
            out
        )
        return (out_t,) + (None,) * 5

    @staticmethod
    @disable_autocast
    def backward(ctx, grad_out: Tensor, *_):
        x_in, y_in, curv_in, dot, x_sq, y_sq, u_x, u_y = ctx.saved_tensors
        x_dtype, y_dtype, curv_dtype = ctx.dtypes
        need_grad_x, need_grad_y, need_grad_curv = ctx.needs_input_grad[:3]

        is_minkowski = ctx.mode in MINKOWSKI_DIST_MODES
        need_grad_c = is_minkowski and need_grad_curv

        if needs_higher_order(x_in, y_in, curv_in, grad_out):
            grads = eval_vjp(
                lambda a, b, c: torch_pairwise_distance(a, b, c, ctx.mode, ctx.eps),
                (x_in, y_in, curv_in),
                grad_out,
                (need_grad_x, need_grad_y, need_grad_c)
            )
            return tuple(g.to(dt) if exists(g) else None for g, dt in zip(grads, ctx.dtypes)) + (None, None, None)

        x = x_in.float().contiguous()
        y = y_in.float().contiguous()
        curv = curv_in.float().contiguous() if is_minkowski else x_sq.new_empty(1)
        is_antipodal = ctx.mode in ANTIPODAL_DIST_MODES

        _, bwd_fn = FUSED_KERNELS[ctx.backend]
        grad_dot, grad_sq, grad_c = bwd_fn(
            grad_out.float().contiguous(), dot, x_sq, y_sq, u_x, u_y, curv,
            ctx.mode, ctx.eps, need_grad_c
        )

        # d(hyp)/d(||x||^2) = u_y / (2 u_x)

        grad_x = grad_y = None

        if need_grad_x or need_grad_y:
            if is_minkowski:
                g_hyp = grad_sq if is_antipodal else -grad_dot
                grad_x_sq = einsum(g_hyp, u_y, 'b m n, b n -> b m') / (2. * u_x)
                grad_y_sq = einsum(g_hyp, u_x, 'b m n, b m -> b n') / (2. * u_y)
            else:
                g_sq = grad_sq if is_antipodal else (-0.5 * grad_dot)
                grad_x_sq = reduce(g_sq, 'b m n -> b m', 'sum')
                grad_y_sq = reduce(g_sq, 'b m n -> b n', 'sum')

            if need_grad_x:
                grad_x = (batched_mm(grad_dot, y) + rearrange(2. * grad_x_sq, 'b m -> b m 1') * x).to(x_dtype)

            if need_grad_y:
                grad_y = (batched_mm(grad_dot.mT, x) + rearrange(2. * grad_y_sq, 'b n -> b n 1') * y).to(y_dtype)

        if exists(grad_c):
            grad_c = grad_c.to(curv_dtype)

        return grad_x, grad_y, grad_c, None, None, None

@disable_autocast
def torch_pairwise_distance(x: Tensor, y: Tensor, curv: Tensor | None, mode: int, eps: float) -> Tensor:
    orig_dtype = torch.promote_types(x.dtype, y.dtype)
    dtype = compute_dtype(x, y, curv)

    x, y = x.to(dtype), y.to(dtype)

    dot = batched_mm(x, y.mT)
    x_sq = reduce(x.square(), 'b m d -> b m 1', 'sum')
    y_sq = reduce(y.square(), 'b n d -> b 1 n', 'sum')

    # euclidean

    if mode in (DIST_MODE_EUCLIDEAN_SQ, DIST_MODE_EUCLIDEAN):
        dist_sq = (x_sq + y_sq - 2. * dot).clamp(min = 0.)
        out = dist_sq if mode == DIST_MODE_EUCLIDEAN_SQ else (dist_sq + eps).sqrt()
        return out.to(orig_dtype)

    if mode == DIST_MODE_ANTIPODAL_EUCLIDEAN:
        sum_sq = x_sq + y_sq
        two_dot = 2. * dot
        d_plus = ((sum_sq + two_dot).clamp(min = 0.) + eps).sqrt()
        d_minus = ((sum_sq - two_dot).clamp(min = 0.) + eps).sqrt()
        return (d_plus - d_minus).to(orig_dtype)

    # minkowski

    c = rearrange(curv.to(dtype), 'b -> b 1 1')
    hyp = minkowski_hyp_term(x_sq, y_sq, c)

    if mode == DIST_MODE_MINKOWSKI_SIM:
        out = dot - hyp
    elif mode == DIST_MODE_ANTIPODAL_MINKOWSKI:
        sp = (2. * (hyp + dot)).clamp(min = 0.) + eps
        sm = (2. * (hyp - dot)).clamp(min = 0.) + eps
        out = lorentz_sq_to_geodesic(sp, c) - lorentz_sq_to_geodesic(sm, c)
    else:
        dist_sq = (2. * (hyp - dot)).clamp(min = 0.)
        out = dist_sq if mode == DIST_MODE_MINKOWSKI_SQ else lorentz_sq_to_geodesic(dist_sq + eps, c)

    return out.to(orig_dtype)

def broadcast_curvature(
    curvature,
    prefix: tuple[int, ...],
    batch: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> Tensor | None:
    if not exists(curvature):
        return None

    if not is_tensor(curvature):
        return torch.full((batch,), float(curvature), device = device, dtype = dtype)

    if curvature.numel() == 1:
        return repeat(curvature.reshape(()), '-> b', b = batch)

    if len(prefix) >= 2 and is_shape(curvature, 'h', h = prefix[-1]):
        return repeat(curvature, 'h -> (b h)', b = math.prod(prefix[:-1]))

    assert curvature.numel() == batch, f'curvature numel ({curvature.numel()}) must match batch ({batch})'
    return curvature.reshape(batch)

def prepare_pairwise_inputs(x: Tensor, y: Tensor, curvature = None, *, dtype: torch.dtype = torch.float32):
    if is_shape(y, 'n d'):
        x_flat, unpack_out = pack_with_inverse(x, '* d')
        x_3d = rearrange(x_flat, 'm d -> 1 m d')
        y_3d = rearrange(y, 'n d -> 1 n d')
        curv = broadcast_curvature(curvature, (), 1, x.device, dtype = dtype)
        return x_3d, y_3d, curv, lambda out: unpack_out(rearrange(out, '1 m n -> m n'), '* n')

    prefix = x.shape[:-2]
    x_3d, unpack_out = pack_with_inverse(x, '* m d')
    y_3d, _ = pack_with_inverse(y.expand(*prefix, *y.shape[-2:]), '* n d')
    curv = broadcast_curvature(curvature, prefix, size(x_3d, '[b] m d'), x.device, dtype = dtype)
    return x_3d, y_3d, curv, lambda out: unpack_out(out, '* m n')

def run_pairwise(
    x: Tensor,
    y: Tensor,
    curvature,
    mode: int,
    eps: float,
    backend: DistanceBackend | None
) -> Tensor:
    backend = resolve_distance_backend(x.device, backend)
    orig_device = x.device

    if backend == 'cpu':
        x, y, curvature = tree_map_tensor_to_device((x, y, curvature), 'cpu')

    dtype = compute_dtype(x, y, curvature)
    x_3d, y_3d, curv, unpack_out = prepare_pairwise_inputs(x, y, curvature, dtype = dtype)

    can_fuse = (
        backend in FUSED_KERNELS and
        dtype == torch.float32 and
        x_3d.numel() > 0 and
        y_3d.numel() > 0
    )

    if can_fuse:
        out = FusedPairwiseDistance.apply(x_3d, y_3d, curv, mode, eps, backend)[0]
    else:
        out = torch_pairwise_distance(x_3d, y_3d, curv, mode, eps)

    out = unpack_out(out)
    return out.to(orig_device) if backend == 'cpu' else out

def euclidean_dist(x: Tensor, y: Tensor, *, squared: bool = False, eps: float = 1e-8, backend: DistanceBackend | None = None) -> Tensor:
    return run_pairwise(x, y, None, DIST_MODE_EUCLIDEAN_SQ if squared else DIST_MODE_EUCLIDEAN, eps, backend)

def antipodal_euclidean_sim(x: Tensor, y: Tensor, *, eps: float = ANTIPODAL_EPS, backend: DistanceBackend | None = None) -> Tensor:
    return run_pairwise(x, y, None, DIST_MODE_ANTIPODAL_EUCLIDEAN, eps, backend)

def minkowski_dist(x: Tensor, y: Tensor, curvature = 1., *, squared: bool = False, eps: float = 1e-8, backend: DistanceBackend | None = None) -> Tensor:
    return run_pairwise(x, y, curvature, DIST_MODE_MINKOWSKI_SQ if squared else DIST_MODE_MINKOWSKI_GEOD, eps, backend)

def minkowski_sim(x: Tensor, y: Tensor, curvature = 1., *, backend: DistanceBackend | None = None) -> Tensor:
    return run_pairwise(x, y, curvature, DIST_MODE_MINKOWSKI_SIM, 0., backend)

def antipodal_minkowski_sim(x: Tensor, y: Tensor, curvature = 1., *, eps: float = ANTIPODAL_EPS, backend: DistanceBackend | None = None) -> Tensor:
    return run_pairwise(x, y, curvature, DIST_MODE_ANTIPODAL_MINKOWSKI, eps, backend)

# attention distance helpers

def ensure_kv_heads(k):
    return rearrange(k, 'b j d -> b 1 j d') if is_shape(k, 'b j d') else k

@disable_autocast
def qk_dot_and_norms(q, k):
    dtype = compute_dtype(q, k)
    q, k = q.to(dtype), k.to(dtype)

    is_mqa = is_shape(k, 'b j d')
    kv_eq = 'b j d' if is_mqa else 'b h j d'
    k_sq_out = 'b 1 1 j' if is_mqa else 'b h 1 j'

    dot = einsum(q, k, f'b h i d, {kv_eq} -> b h i j')
    q_sq = reduce(q.square(), 'b h i d -> b h i 1', 'sum')
    k_sq = reduce(k.square(), f'{kv_eq} -> {k_sq_out}', 'sum')
    return dot, q_sq, k_sq

def qk_l2_dist_squared(q, k, *, backend: DistanceBackend | None = None):
    return euclidean_dist(q, ensure_kv_heads(k), squared = True, backend = backend)

def qk_antipodal_euclidean_sim(q, k, *, eps: float = ANTIPODAL_EPS, backend: DistanceBackend | None = None):
    return antipodal_euclidean_sim(q, ensure_kv_heads(k), eps = eps, backend = backend)

def qk_minkowski_sim(q, k, curvature, *, backend: DistanceBackend | None = None):
    return minkowski_sim(q, ensure_kv_heads(k), curvature, backend = backend)

def qk_minkowski_geodesic_sim(q, k, curvature, *, eps: float = ANTIPODAL_EPS, backend: DistanceBackend | None = None):
    return -minkowski_dist(q, ensure_kv_heads(k), curvature, squared = False, eps = eps, backend = backend)

def qk_antipodal_minkowski_sim(q, k, curvature, *, eps: float = ANTIPODAL_EPS, backend: DistanceBackend | None = None):
    return antipodal_minkowski_sim(q, ensure_kv_heads(k), curvature, eps = eps, backend = backend)

@disable_autocast
def augment_l2_distance_qk(q, k):
    k_norm_sq = reduce(k.to(compute_dtype(k)).square(), '... d -> ... 1', 'sum').to(k.dtype)
    k = pad_right_at_dim(k, 1, value = -1.)
    k = cat((k, k_norm_sq), dim = -1)

    q_norm_sq = reduce(q.to(compute_dtype(q)).square(), '... d -> ... 1', 'sum').to(q.dtype)
    q = cat((2. * q, q_norm_sq), dim = -1)
    q = pad_right_at_dim(q, 1, value = -1.)
    return q, k

# logit heads

def register_curvature_(module, curvature, learned_curvature = False, curvature_eps = 1e-6):
    assert curvature > curvature_eps, f'curvature ({curvature}) must exceed curvature_eps ({curvature_eps})'
    module.curvature_eps = curvature_eps
    raw_curvature = tensor(inv_softplus(float(curvature) - curvature_eps))

    if learned_curvature:
        module.raw_curvature = Parameter(raw_curvature)
    else:
        module.register_buffer('raw_curvature', raw_curvature)

class TiedLinear(Module):
    def __init__(self, weight_fn: Callable[[], Tensor], scale: float):
        super().__init__()
        self.weight_fn = weight_fn
        self.scale = scale

    def tie_to(self, token_emb: TokenEmbedding):
        self.weight_fn = token_emb.embedding_weight

    def forward(self, hidden):
        weight = self.weight_fn()

        if compute_dtype(hidden, weight) == torch.float64:
            with autocast(hidden.device.type, enabled = False):
                return (F.linear(hidden.double(), weight.double()) * self.scale).to(hidden.dtype)

        return F.linear(hidden, weight) * self.scale

class MetricLinear(Module):
    space = 'custom'

    def __init__(
        self,
        dim,
        dim_out,
        *,
        bias = False,
        learnable_scale = True,
        init_scale = None,
        weight_fn: Callable[[], Tensor] | None = None
    ):
        super().__init__()
        self.weight_fn = weight_fn
        self.weight = Parameter(torch.randn(dim_out, dim) * (dim ** -0.5)) if not exists(weight_fn) else None
        self.bias = Parameter(torch.zeros(dim_out)) if bias else None

        init_scale = float(default(init_scale, math.sqrt(dim)))
        self.scale = Parameter(tensor(init_scale)) if learnable_scale else None
        self.init_scale = init_scale

    def resolved_weight(self):
        return default(self.weight, self.weight_fn)

    def tie_to(self, token_emb: TokenEmbedding):
        self.weight = None
        self.weight_fn = token_emb.embedding_weight

    def score(self, hidden, weight):
        raise NotImplementedError

    @disable_autocast
    def forward(self, hidden, weight = None):
        orig_dtype = hidden.dtype
        weight = default(weight, self.resolved_weight)
        dtype = compute_dtype(hidden, weight, self.scale, self.bias)

        scale = self.scale.to(dtype) if exists(self.scale) else self.init_scale
        logits = scale * self.score(hidden.to(dtype), weight.to(dtype))

        if exists(self.bias):
            logits = logits + self.bias.to(dtype)

        return logits.to(orig_dtype)

class HypersphericalLinear(MetricLinear):
    space = 'hyperspherical'

    def resolved_weight(self):
        return l2norm(super().resolved_weight())

    def score(self, hidden, weight):
        return F.linear(l2norm(hidden), l2norm(weight))

class EuclideanLinear(MetricLinear):
    space = 'euclidean'

    def __init__(
        self,
        dim,
        dim_out,
        *,
        squared = False,
        antipodal = False,
        init_scale = None,
        input_scale = None,
        eps = None,
        distance_backend: DistanceBackend | None = None,
        **kwargs
    ):
        assert not (squared and antipodal), 'cannot combine squared and antipodal'
        default_scale = math.sqrt(dim / 2.) if antipodal else ((0.5 if squared else 1.) * math.sqrt(dim))
        super().__init__(dim, dim_out, init_scale = default(init_scale, default_scale), **kwargs)

        self.squared = squared
        self.antipodal = antipodal
        self.eps = default(eps, ANTIPODAL_EPS if antipodal else 1e-8)
        self.input_scale = default(input_scale, dim ** -0.5)
        self.distance_backend = distance_backend

    def score(self, hidden, weight):
        scaled = hidden * self.input_scale

        if self.antipodal:
            return antipodal_euclidean_sim(scaled, weight, eps = self.eps, backend = self.distance_backend)

        return -euclidean_dist(scaled, weight, squared = self.squared, eps = self.eps, backend = self.distance_backend)

class MinkowskiLinear(EuclideanLinear):
    space = 'minkowski'

    def __init__(
        self,
        dim,
        dim_out,
        *,
        curvature = 1.,
        learned_curvature = False,
        curvature_eps = 1e-6,
        curvature_fn: Callable[[], Tensor] | None = None,
        antipodal = False,
        init_scale = None,
        **kwargs
    ):
        if antipodal and not exists(init_scale):
            c_init = float(curvature_fn().detach().item()) if exists(curvature_fn) else float(curvature)
            init_scale = math.sqrt((1. + 0.5 * c_init) * dim / 2.)

        super().__init__(dim, dim_out, antipodal = antipodal, init_scale = init_scale, **kwargs)
        self.curvature_fn = curvature_fn

        if exists(curvature_fn):
            self.curvature_eps = curvature_eps
            self.raw_curvature = None
        else:
            register_curvature_(self, curvature, learned_curvature, curvature_eps)

    def tie_to(self, token_emb: MinkowskiEmbedding):
        super().tie_to(token_emb)
        self.raw_curvature = None
        self.curvature_fn = token_emb.get_curvature

    @property
    def curvature(self):
        if exists(self.curvature_fn):
            return self.curvature_fn()

        return F.softplus(self.raw_curvature) + self.curvature_eps

    def score(self, hidden, weight):
        scaled = hidden * self.input_scale

        if self.antipodal:
            return antipodal_minkowski_sim(scaled, weight, self.curvature, eps = self.eps, backend = self.distance_backend)

        return -minkowski_dist(scaled, weight, self.curvature, squared = self.squared, eps = self.eps, backend = self.distance_backend)

# token embeddings

class TokenEmbedding(Module):
    space = 'linear'
    tied_logits_cls: type[Module] | None = None

    def __init__(self, dim, num_tokens, l2norm_embed = False, init_std = None):
        super().__init__()
        self.dim = dim
        self.l2norm_embed = l2norm_embed
        self.init_std = init_std
        self.emb = nn.Embedding(num_tokens, dim)

    def embedding_weight(self):
        return l2norm(self.emb.weight) if self.l2norm_embed else self.emb.weight

    def to_tied_logits(self, dim, logits_dim, *, scale = None, **kwargs):
        if not exists(self.tied_logits_cls):
            return TiedLinear(self.embedding_weight, default(scale, dim ** -0.5))

        if exists(scale):
            kwargs.setdefault('init_scale', scale)

        return self.tied_logits_cls(dim, logits_dim, weight_fn = self.embedding_weight, **kwargs)

    def forward(self, token_ids):
        embeds = self.emb(token_ids.long())
        return l2norm(embeds) if self.l2norm_embed else embeds

    def init_(self):
        if exists(self.init_std):
            nn.init.normal_(self.emb.weight, std = self.init_std)
        elif self.l2norm_embed:
            nn.init.normal_(self.emb.weight, std = 1e-5)
        else:
            nn.init.kaiming_normal_(self.emb.weight)

class HypersphericalEmbedding(TokenEmbedding):
    space = 'hyperspherical'
    tied_logits_cls = HypersphericalLinear

    def __init__(self, dim, num_tokens, *, init_std = None):
        super().__init__(dim, num_tokens, l2norm_embed = True, init_std = default(init_std, dim ** -0.5))
        self.init_()

class EuclideanEmbedding(TokenEmbedding):
    space = 'euclidean'
    tied_logits_cls = EuclideanLinear

    def __init__(self, dim, num_tokens, *, l2norm_embed = False, init_std = None):
        super().__init__(dim, num_tokens, l2norm_embed = l2norm_embed, init_std = default(init_std, dim ** -0.5))
        self.init_()

class MinkowskiEmbedding(TokenEmbedding):
    space = 'minkowski'
    tied_logits_cls = MinkowskiLinear

    def __init__(
        self,
        dim,
        num_tokens,
        *,
        curvature = 1.,
        learned_curvature = False,
        curvature_eps = 1e-6,
        mode: Literal['spatial', 'expmap', 'logmap'] = 'spatial',
        init_std = None,
        max_norm = 15.,
        eps = 1e-6
    ):
        assert mode in ('spatial', 'expmap', 'logmap'), f'invalid minkowski embedding mode {mode!r}'
        super().__init__(dim, num_tokens, init_std = default(init_std, dim ** -0.5))

        self.mode = mode
        self.max_norm = max_norm
        self.eps = eps

        register_curvature_(self, curvature, learned_curvature, curvature_eps)
        self.init_()

    @property
    def curvature(self):
        return F.softplus(self.raw_curvature) + self.curvature_eps

    def get_curvature(self):
        return self.curvature

    def to_hyperboloid_spatial(self, coords):
        if self.mode == 'expmap':
            return expmap_0_spatial(coords, self.curvature, max_norm = self.max_norm, eps = self.eps)

        return coords

    def embedding_weight(self):
        return self.to_hyperboloid_spatial(self.emb.weight)

    def to_tied_logits(self, dim, logits_dim, *, scale = None, **kwargs):
        return super().to_tied_logits(dim, logits_dim, scale = scale, curvature_fn = self.get_curvature, **kwargs)

    def forward(self, token_ids):
        coords = self.emb(token_ids.long())

        if self.mode == 'logmap':
            return logmap_0_spatial(coords, self.curvature, eps = self.eps)

        return self.to_hyperboloid_spatial(coords)

# space registry & builders

@dataclass(frozen = True)
class EmbeddingSpace:
    name: str
    embed_cls: type[Module]
    logits_cls: type[Module]
    shared_tied_kwargs: tuple[str, ...] = ()
    supports_l2norm_embed: bool = False

SPACES: dict[str, EmbeddingSpace] = {}

def register_space(
    name: str,
    embed_cls: type[Module],
    logits_cls: type[Module],
    *,
    shared_tied_kwargs: tuple[str, ...] = (),
    supports_l2norm_embed: bool = False
) -> EmbeddingSpace:
    SPACES[name] = EmbeddingSpace(name, embed_cls, logits_cls, shared_tied_kwargs, supports_l2norm_embed)
    return SPACES[name]

register_space('linear',         TokenEmbedding,          LinearNoBias,         supports_l2norm_embed = True)
register_space('hyperspherical', HypersphericalEmbedding, HypersphericalLinear)
register_space('euclidean',      EuclideanEmbedding,      EuclideanLinear,      supports_l2norm_embed = True)
register_space('minkowski',      MinkowskiEmbedding,      MinkowskiLinear,      shared_tied_kwargs = ('curvature', 'learned_curvature', 'curvature_eps'))

def pick_space(explicit_name, custom_module, **flags):
    active = [name for name, enabled in flags.items() if enabled]
    num_specified = len(active) + int(exists(explicit_name)) + int(exists(custom_module))
    assert num_specified <= 1, 'specify at most one space name, flag, or custom module'

    if exists(custom_module):
        return custom_module.space if isinstance(custom_module, (TokenEmbedding, MetricLinear)) else 'custom'

    if exists(explicit_name):
        assert explicit_name in SPACES, f'unknown space {explicit_name!r}; available: {tuple(SPACES.keys())}'
        return explicit_name

    return active[0] if active else None

def resolve_spaces(
    *,
    embed_space = None,
    logit_space = None,
    hyperspherical_embed = False,
    euclidean_embed = False,
    minkowski_embed = False,
    token_emb = None,
    hyperspherical_logits = False,
    euclidean_logits = False,
    minkowski_logits = False,
    to_logits = None,
    tie_embedding = False,
    embed_kwargs = dict(),
    logits_head_kwargs = dict()
):
    resolved_embed = pick_space(
        embed_space,
        token_emb,
        hyperspherical = hyperspherical_embed,
        euclidean = euclidean_embed,
        minkowski = minkowski_embed
    )

    resolved_logit = pick_space(
        logit_space,
        to_logits,
        hyperspherical = hyperspherical_logits,
        euclidean = euclidean_logits,
        minkowski = minkowski_logits
    )

    if tie_embedding:
        assert not exists(to_logits), 'cannot pass custom `to_logits` when `tie_embedding` is True'
        assert not exists(token_emb) or isinstance(token_emb, TokenEmbedding), 'tied `token_emb` must subclass `TokenEmbedding`'

        if exists(resolved_embed) and exists(resolved_logit):
            assert resolved_embed == resolved_logit, f'cannot tie embeddings across different spaces: {resolved_embed!r} vs {resolved_logit!r}'
        else:
            resolved_embed = resolved_logit = default(resolved_embed, resolved_logit)

    resolved_embed = default(resolved_embed, 'linear')
    resolved_logit = default(resolved_logit, 'linear')

    embed_kwargs = dict(embed_kwargs)
    logits_head_kwargs = dict(logits_head_kwargs)
    space_spec = SPACES.get(resolved_embed)

    if tie_embedding and exists(space_spec):
        for key in space_spec.shared_tied_kwargs:
            if key not in logits_head_kwargs:
                continue

            val = logits_head_kwargs.pop(key)
            assert not exists(token_emb), f'cannot override `{key}` in `logits_head_kwargs` when tying to a custom `{type(token_emb).__name__}`'

            if key in embed_kwargs:
                assert embed_kwargs[key] == val, f'conflicting `{key}` between `embed_kwargs` and `logits_head_kwargs`'
            else:
                embed_kwargs[key] = val

    return resolved_embed, resolved_logit, embed_kwargs, logits_head_kwargs

def build_token_embedding(space_name, dim, num_tokens, *, l2norm_embed = False, token_emb = None, embed_kwargs = dict()):
    if exists(token_emb):
        return token_emb

    assert not (space_name == 'minkowski' and l2norm_embed), 'cannot combine minkowski embedding and `l2norm_embed`'

    space_spec = SPACES[space_name]
    kwargs = dict(l2norm_embed = l2norm_embed, **embed_kwargs) if space_spec.supports_l2norm_embed else embed_kwargs
    return space_spec.embed_cls(dim, num_tokens, **kwargs)

def build_logits_head(
    space_name,
    dim,
    logits_dim,
    *,
    num_tokens,
    token_emb = None,
    to_logits = None,
    tie_embedding = False,
    tie_embedding_scale = None,
    num_output_heads = 1,
    return_only_embed = False,
    logits_head_kwargs = dict()
):
    if return_only_embed:
        return None

    if tie_embedding:
        assert num_output_heads == 1, 'cannot combine `tie_embedding` and `num_output_heads > 1`'
        assert logits_dim == num_tokens, f'`logits_dim` ({logits_dim}) must equal `num_tokens` ({num_tokens}) when `tie_embedding` is True'
        return token_emb.to_tied_logits(dim, logits_dim, scale = tie_embedding_scale, **logits_head_kwargs)

    if exists(to_logits):
        assert num_output_heads == 1, 'cannot pass custom `to_logits` when `num_output_heads > 1`'
        return to_logits

    head_cls = partial(SPACES[space_name].logits_cls, **logits_head_kwargs)

    if num_output_heads > 1:
        return ModuleList([head_cls(dim, logits_dim) for _ in range(num_output_heads)])

    return head_cls(dim, logits_dim)
