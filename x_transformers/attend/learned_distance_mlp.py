from __future__ import annotations

import math
from dataclasses import replace
from functools import partial
from typing import Callable, Sequence

import torch
from torch import nn, Tensor, cat, stack
from torch.nn import Module, ModuleList, Parameter
import torch.nn.functional as F

from einops import rearrange, einsum
from torch_einops_utils import tree_map_tensor_to_device
from torch_einops_utils.shape import shape, size, is_shape, exists, default

from x_transformers.attend.flash_utils import (
    FusableMLPSpec,
    MLP_ACT_SILU,
    MLP_ACT_GELU,
    MLP_ACT_GELU_TANH,
    MLP_ACT_RELU,
    MLP_ACT_RELU_SQUARED,
    MLP_ACT_TANH,
    MLP_ACT_SIGMOID,
    MLP_ACT_SOFTPLUS,
    MLP_ACT_LEAKY_RELU,
    MLP_ACT_MISH,
    MLP_ACT_ABS,
    MLP_ACT_SQUARE,
    expand_kv_heads_gqa,
    has_forward_ad,
    project_qk_layer1,
    zero_output_with_grad,
)
from x_transformers.attend.mps_learned_distance import mps_learned_distance_pairwise
from x_transformers.attend.triton_flash import is_supported_triton_dtype
from x_transformers.attend.triton_learned_distance import triton_learned_distance_pairwise
from x_transformers.spaces import (
    DistanceBackend,
    compute_dtype,
    disable_autocast,
    resolve_distance_backend,
)

# learned subtraction attention - Zhao, Jia & Koltun (CVPR 2020)
# https://arxiv.org/abs/2004.13621

# constants

relu_squared = lambda x: F.relu(x).square()
gelu_tanh    = partial(F.gelu, approximate = 'tanh')
leaky_relu   = partial(F.leaky_relu, negative_slope = 0.01)

ACTIVATIONS = {
    'silu':         (MLP_ACT_SILU,         F.silu),
    'swish':        (MLP_ACT_SILU,         F.silu),
    'gelu':         (MLP_ACT_GELU,         F.gelu),
    'gelu_tanh':    (MLP_ACT_GELU_TANH,    gelu_tanh),
    'relu':         (MLP_ACT_RELU,         F.relu),
    'relu_squared': (MLP_ACT_RELU_SQUARED, relu_squared),
    'squared_relu': (MLP_ACT_RELU_SQUARED, relu_squared),
    'relu2':        (MLP_ACT_RELU_SQUARED, relu_squared),
    'tanh':         (MLP_ACT_TANH,         torch.tanh),
    'sigmoid':      (MLP_ACT_SIGMOID,      torch.sigmoid),
    'softplus':     (MLP_ACT_SOFTPLUS,     F.softplus),
    'leaky_relu':   (MLP_ACT_LEAKY_RELU,   leaky_relu),
    'mish':         (MLP_ACT_MISH,         F.mish),
    'abs':          (MLP_ACT_ABS,          torch.abs),
    'square':       (MLP_ACT_SQUARE,       torch.square),
}

ACTIVATION_NAME_TO_ID = {name: aid for name, (aid, _) in ACTIVATIONS.items()}
ACTIVATION_ID_TO_FN   = {aid: fn for aid, fn in ACTIVATIONS.values()}

MODULE_TO_ACT_ID = {
    nn.SiLU:    MLP_ACT_SILU,
    nn.ReLU:    MLP_ACT_RELU,
    nn.Tanh:    MLP_ACT_TANH,
    nn.Sigmoid: MLP_ACT_SIGMOID,
    nn.Mish:    MLP_ACT_MISH,
}

CALLABLE_TO_ACT_ID = {
    F.silu:        MLP_ACT_SILU,
    F.gelu:        MLP_ACT_GELU,
    gelu_tanh:     MLP_ACT_GELU_TANH,
    F.relu:        MLP_ACT_RELU,
    torch.relu:    MLP_ACT_RELU,
    relu_squared:  MLP_ACT_RELU_SQUARED,
    torch.tanh:    MLP_ACT_TANH,
    F.tanh:        MLP_ACT_TANH,
    torch.sigmoid: MLP_ACT_SIGMOID,
    F.sigmoid:     MLP_ACT_SIGMOID,
    F.softplus:    MLP_ACT_SOFTPLUS,
    F.leaky_relu:  MLP_ACT_LEAKY_RELU,
    leaky_relu:    MLP_ACT_LEAKY_RELU,
    F.mish:        MLP_ACT_MISH,
    torch.abs:     MLP_ACT_ABS,
    torch.square:  MLP_ACT_SQUARE,
}

FUSED_PAIRWISE = dict(
    mps = mps_learned_distance_pairwise,
    triton = triton_learned_distance_pairwise
)

# helpers

def expand_kv(k: Tensor, heads: int, gqa_mod_layout: bool) -> Tensor:
    if is_shape(k, 'b j d'):
        k = rearrange(k, 'b j d -> b 1 j d')
    return expand_kv_heads_gqa(k, heads, gqa_mod_layout)

def pairwise_chunk_size(
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    width: int,
    *,
    max_chunk: int = 64,
    bytes_per_elem: int = 4,
    budget_bytes: int = 32 * 1024 * 1024
) -> int:
    row_bytes = max(1, batch * heads * k_len * width * bytes_per_elem)
    return min(q_len, max(1, min(max_chunk, budget_bytes // row_bytes)))

def apply_mlp_linear(h: Tensor, weight: Tensor, bias: Tensor | None, *, per_head: bool) -> Tensor:
    if not per_head:
        w = weight[0] if weight.ndim == 3 else weight
        b = (bias[0] if bias.ndim == 2 else bias) if exists(bias) else None
        if has_forward_ad(h, w, b):
            out = torch.matmul(h, w.mT)
            return out + b if exists(b) else out
        return F.linear(h, w, b)

    out = einsum(h, weight, 'b h i j m, h o m -> b h i j o')
    if exists(bias):
        out = out + rearrange(bias, 'h o -> 1 h 1 1 o')
    return out

def get_activation_id(module: Module) -> int | None:
    if isinstance(module, Activation):
        return module.act_id
    if isinstance(module, nn.GELU):
        return MLP_ACT_GELU_TANH if module.approximate == 'tanh' else MLP_ACT_GELU
    if isinstance(module, nn.Softplus):
        return MLP_ACT_SOFTPLUS if (module.beta == 1 and module.threshold == 20) else None
    if isinstance(module, nn.LeakyReLU):
        return MLP_ACT_LEAKY_RELU if math.isclose(module.negative_slope, 0.01) else None
    if type(module).__name__ == 'ReluSquared':
        return MLP_ACT_RELU_SQUARED
    return MODULE_TO_ACT_ID.get(type(module))

def to_activation_module(act: str | Callable | Module) -> Module:
    if isinstance(act, str):
        key = act.lower().strip()
        assert key in ACTIVATIONS, f'unknown activation {act!r}; choose from {tuple(ACTIVATIONS)}'
        act_id, fn = ACTIVATIONS[key]
        return Activation(fn, act_id)

    if isinstance(act, type) and issubclass(act, Module):
        return act()

    if isinstance(act, Module):
        return act

    assert callable(act), f'activation must be a string, nn.Module, or callable, got {type(act)}'
    return Activation(act, CALLABLE_TO_ACT_ID.get(act))

def resolve_hidden_dims(
    dim: int,
    *,
    expansion: float,
    depth: int,
    hidden_dim: int | None,
    hidden_dims: int | Sequence[int] | None
) -> tuple[int, ...]:
    if exists(hidden_dims) and not isinstance(hidden_dims, int):
        dims = tuple(int(h) for h in hidden_dims)
        assert len(dims) >= 1 and all(h >= 1 for h in dims), 'hidden_dims must be positive integers'
        return dims

    assert depth >= 2, f'depth must be >= 2, got {depth}'
    assert expansion > 0., f'expansion must be > 0, got {expansion}'

    width = default(hidden_dims, default(hidden_dim, max(1, round(dim * expansion))))
    assert width >= 1, f'hidden_dim must be >= 1, got {width}'
    return (int(width),) * (depth - 1)

def layer_init_std(idx: int, num_hidden: int, dim_in: int) -> float:
    if idx == 0:
        return (2. * dim_in) ** -0.5
    if idx == num_hidden:
        return dim_in ** -0.5
    return (2. / dim_in) ** 0.5

# modules

class Activation(Module):
    def __init__(self, fn: Callable[[Tensor], Tensor], act_id: int | None = None):
        super().__init__()
        self.fn = fn
        self.act_id = act_id

    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x)

class PerHead(Module):
    def __init__(self, mlps: ModuleList):
        super().__init__()
        self.mlps = mlps

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[1] == len(self.mlps), f'expected {len(self.mlps)} heads, got {x.shape[1]}'
        return stack([fn(x[:, h]) for h, fn in enumerate(self.mlps)], dim = 1)

class HeadLinear(Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        heads: int | None = None,
        per_head: bool = False,
        bias: bool = True,
        init_std: float | None = None
    ):
        super().__init__()
        self.in_features = dim_in
        self.out_features = dim_out
        self.per_head = bool(per_head and exists(heads) and heads > 1)

        prefix = (heads,) if self.per_head else ()
        self.weight = Parameter(torch.empty(*prefix, dim_out, dim_in))
        self.bias = Parameter(torch.zeros(*prefix, dim_out)) if bias else None

        nn.init.normal_(self.weight, std = default(init_std, dim_in ** -0.5))

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight.to(x.dtype)
        b = self.bias.to(x.dtype) if exists(self.bias) else None

        if not self.per_head:
            if has_forward_ad(x, w, b):
                out = torch.matmul(x, w.mT)
                return out + b if exists(b) else out
            return F.linear(x, w, b)

        out = einsum(x, w, 'b h ... i, h o i -> b h ... o')
        if exists(b):
            pad = (1,) * (out.ndim - 3)
            out = out + b.reshape(1, b.shape[0], *pad, b.shape[1])

        return out

def build_distance_mlp(
    dim: int,
    *,
    heads: int | None,
    expansion: float,
    depth: int,
    hidden_dim: int | None,
    hidden_dims: int | Sequence[int] | None,
    activation: str | Callable | Module | Sequence[str | Callable | Module],
    bias: bool,
    final_bias: bool,
    per_head: bool
) -> nn.Sequential:
    hidden = resolve_hidden_dims(
        dim,
        expansion = expansion,
        depth = depth,
        hidden_dim = hidden_dim,
        hidden_dims = hidden_dims
    )

    num_hidden = len(hidden)
    act_specs = tuple(activation) if isinstance(activation, (list, tuple)) else (activation,) * num_hidden
    assert len(act_specs) == num_hidden, f'expected {num_hidden} activations, got {len(act_specs)}'

    dims = (dim, *hidden, 1)
    modules: list[Module] = []

    for idx, (dim_in, dim_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = idx == num_hidden
        modules.append(HeadLinear(
            dim_in,
            dim_out,
            heads = heads,
            per_head = per_head,
            bias = final_bias if is_last else bias,
            init_std = layer_init_std(idx, num_hidden, dim_in)
        ))

        if not is_last:
            modules.append(to_activation_module(act_specs[idx]))

    return nn.Sequential(*modules)

# fusable extraction

def extract_sequential(seq: nn.Sequential) -> tuple[list[nn.Linear | HeadLinear], list[int], bool] | None:
    children = list(seq.children())
    if len(children) < 3 or len(children) % 2 == 0:
        return None

    linears = children[0::2]
    act_ids = [get_activation_id(m) for m in children[1::2]]

    if not all(type(l) in (nn.Linear, HeadLinear) for l in linears):
        return None

    per_heads = {getattr(l, 'per_head', False) for l in linears}
    head_counts = {l.weight.shape[0] for l in linears if getattr(l, 'per_head', False)}
    dims_match = all(a.out_features == b.in_features for a, b in zip(linears[:-1], linears[1:]))
    valid = len(per_heads) == 1 and len(head_counts) <= 1 and dims_match and linears[-1].out_features == 1 and all(exists(a) for a in act_ids)

    return (linears, act_ids, per_heads.pop()) if valid else None

def extract_per_head_sequential(modules: ModuleList) -> FusableMLPSpec | None:
    if len(modules) == 0 or not all(isinstance(m, nn.Sequential) for m in modules):
        return None

    extracted = [extract_sequential(m) for m in modules]
    if any(not exists(e) for e in extracted):
        return None

    ref_linears, ref_acts, ref_per_head = extracted[0]
    if ref_per_head:
        return None

    def signature(linears):
        return [(l.in_features, l.out_features, exists(l.bias)) for l in linears]

    ref_sig = signature(ref_linears)
    if any(per_head or signature(lins) != ref_sig or acts != ref_acts for lins, acts, per_head in extracted[1:]):
        return None

    depth = len(ref_linears)
    weights = [stack([e[0][i].weight for e in extracted]) for i in range(depth)]
    biases = [
        stack([e[0][i].bias for e in extracted]) if exists(ref_linears[i].bias) else None
        for i in range(depth)
    ]

    return FusableMLPSpec(
        w1 = weights[0],
        b1 = biases[0],
        rest_weights = tuple(weights[1:]),
        rest_biases = tuple(biases[1:]),
        hidden_dims = tuple(l.out_features for l in ref_linears[:-1]),
        act_ids = tuple(ref_acts),
        per_head = True
    )

def extract_fusable_mlp(mlp: Module | FusableMLPSpec | None) -> FusableMLPSpec | None:
    if not exists(mlp) or isinstance(mlp, FusableMLPSpec):
        return mlp

    if isinstance(mlp, LearnedDistanceMLP):
        return mlp.to_fusable_spec()

    if isinstance(mlp, nn.Sequential):
        extracted = extract_sequential(mlp)
        if not exists(extracted):
            return None

        linears, act_ids, per_head = extracted
        return FusableMLPSpec(
            w1 = linears[0].weight,
            b1 = linears[0].bias,
            rest_weights = tuple(l.weight for l in linears[1:]),
            rest_biases = tuple(l.bias for l in linears[1:]),
            hidden_dims = tuple(l.out_features for l in linears[:-1]),
            act_ids = tuple(act_ids),
            per_head = per_head
        )

    if isinstance(mlp, PerHead):
        return extract_per_head_sequential(mlp.mlps)

    if isinstance(mlp, ModuleList):
        return extract_per_head_sequential(mlp)

    return None

# main class

class LearnedDistanceMLP(Module):
    def __init__(
        self,
        dim: int,
        *,
        heads: int | None = None,
        expansion: float = 2.,
        depth: int = 2,
        hidden_dim: int | None = None,
        hidden_dims: int | Sequence[int] | None = None,
        activation: str | Callable | Module | Sequence[str | Callable | Module] = 'silu',
        bias: bool = True,
        final_bias: bool = False,
        per_head: bool = True,
        negate: bool = False,
        mlp: Module | None = None
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.negate = negate

        if exists(mlp):
            self.net = PerHead(mlp) if isinstance(mlp, ModuleList) else mlp
            spec = extract_fusable_mlp(self.net)
            self.per_head = spec.per_head if exists(spec) else isinstance(mlp, ModuleList)
        else:
            self.per_head = bool(per_head and exists(heads) and heads > 1)
            self.net = build_distance_mlp(
                dim,
                heads = heads,
                expansion = expansion,
                depth = depth,
                hidden_dim = hidden_dim,
                hidden_dims = hidden_dims,
                activation = activation,
                bias = bias,
                final_bias = final_bias,
                per_head = self.per_head
            )

    @property
    def is_fusable(self) -> bool:
        return exists(self.to_fusable_spec())

    def to_fusable_spec(self) -> FusableMLPSpec | None:
        spec = extract_fusable_mlp(self.net)
        if not exists(spec):
            return None
        return replace(spec, negate = self.negate ^ spec.negate)

    def forward_diff(self, diff: Tensor) -> Tensor:
        out = self.net(diff)
        if out.shape[-1] == 1:
            out = rearrange(out, '... 1 -> ...')
        return -out if self.negate else out

    def forward(
        self,
        q: Tensor,
        k: Tensor | None = None,
        *,
        gqa_mod_layout: bool = True,
        backend: DistanceBackend | None = None
    ) -> Tensor:
        if not exists(k):
            return self.forward_diff(q)

        return learned_distance_pairwise(
            q, k, self,
            gqa_mod_layout = gqa_mod_layout,
            backend = backend
        )

# pairwise evaluation

@disable_autocast
def torch_fusable_pairwise(
    q: Tensor,
    k: Tensor,
    spec: FusableMLPSpec,
    *,
    gqa_mod_layout: bool = True,
    chunk_size: int = 64
) -> Tensor:
    orig_dtype = torch.promote_types(q.dtype, k.dtype)
    dtype = compute_dtype(q, k, spec.w1, *spec.rest_weights)

    q_proj, k_proj = project_qk_layer1(q.to(dtype), k.to(dtype), spec, gqa_mod_layout = gqa_mod_layout)
    batch, heads, q_len, _ = shape(q_proj, 'b h i c')
    k_len = size(k_proj, 'b hk [j] c')

    if q_len == 0 or k_len == 0:
        out = zero_output_with_grad(
            (batch, heads, q_len, k_len), dtype, q.device,
            q_proj, k_proj, *spec.rest_weights, *spec.rest_biases
        )
        return out.to(orig_dtype)

    k_proj = expand_kv(k_proj, heads, gqa_mod_layout)
    k_proj = rearrange(k_proj, 'b h j m -> b h 1 j m')

    act_fns = [ACTIVATION_ID_TO_FN[aid] for aid in spec.act_ids]
    layers = [
        (w.to(dtype), b.to(dtype) if exists(b) else None)
        for w, b in zip(spec.rest_weights, spec.rest_biases)
    ]
    *hidden_layers, (w_out, b_out) = layers

    step = pairwise_chunk_size(
        batch, heads, q_len, k_len, max(spec.hidden_dims),
        max_chunk = chunk_size,
        bytes_per_elem = 8 if dtype == torch.float64 else 4
    )

    chunks = []
    for start in range(0, q_len, step):
        q_chunk = rearrange(q_proj[:, :, start:start + step], 'b h i m -> b h i 1 m')
        h = act_fns[0](q_chunk - k_proj)

        for (w, b), act in zip(hidden_layers, act_fns[1:]):
            h = act(apply_mlp_linear(h, w, b, per_head = spec.per_head))

        chunk = apply_mlp_linear(h, w_out, b_out, per_head = spec.per_head)
        chunks.append(rearrange(chunk, 'b h i j 1 -> b h i j'))

    out = cat(chunks, dim = -2) if len(chunks) > 1 else chunks[0]
    out = -out if spec.negate else out
    return out.to(orig_dtype)

@disable_autocast
def torch_naive_pairwise(
    q: Tensor,
    k: Tensor,
    mlp: Module | Callable,
    *,
    gqa_mod_layout: bool = True,
    chunk_size: int = 64
) -> Tensor:
    batch, heads, q_len, dim = shape(q, 'b h i d')
    k = expand_kv(k, heads, gqa_mod_layout)
    k_len = size(k, 'b h [j] d')

    if q_len == 0 or k_len == 0:
        params = tuple(mlp.parameters()) if isinstance(mlp, Module) else ()
        return zero_output_with_grad(
            (batch, heads, q_len, k_len), q.dtype, q.device,
            q, k, *params
        )

    fn = PerHead(mlp) if isinstance(mlp, ModuleList) else mlp
    k_view = rearrange(k, 'b h j d -> b h 1 j d')
    step = pairwise_chunk_size(batch, heads, q_len, k_len, dim, max_chunk = chunk_size)

    chunks = []
    for start in range(0, q_len, step):
        diff = rearrange(q[:, :, start:start + step], 'b h i d -> b h i 1 d') - k_view
        out = fn(diff)
        if out.ndim == 5 and out.shape[-1] == 1:
            out = rearrange(out, 'b h i j 1 -> b h i j')
        chunks.append(out)

    return cat(chunks, dim = -2) if len(chunks) > 1 else chunks[0]

def can_fuse_pairwise(q: Tensor, k: Tensor, spec: FusableMLPSpec | None, backend: str) -> bool:
    if not exists(spec) or backend not in FUSED_PAIRWISE:
        return False

    spec_tensors = (spec.w1, *(t for t in (spec.b1, *spec.rest_weights, *spec.rest_biases) if exists(t)))
    if any(t.device != q.device for t in (k, *spec_tensors)):
        return False

    if backend == 'triton' and not is_supported_triton_dtype(q.dtype, q.device):
        return False

    return (
        compute_dtype(q, k, *spec_tensors) == torch.float32 and
        q.dtype == k.dtype and
        q.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )

def learned_distance_pairwise(
    q: Tensor,
    k: Tensor,
    mlp: Module | FusableMLPSpec,
    *,
    gqa_mod_layout: bool = True,
    backend: DistanceBackend | None = None
) -> Tensor:
    chosen = resolve_distance_backend(q.device, backend)
    orig_device = q.device

    if chosen == 'cpu':
        q, k = tree_map_tensor_to_device((q, k), 'cpu')

    squeeze_head = is_shape(q, 'b i d') and is_shape(k, 'b j d')
    if squeeze_head:
        q = rearrange(q, 'b i d -> b 1 i d')
        k = rearrange(k, 'b j d -> b 1 j d')
    elif is_shape(k, 'b j d'):
        k = rearrange(k, 'b j d -> b 1 j d')

    spec = extract_fusable_mlp(mlp)

    if can_fuse_pairwise(q, k, spec, chosen):
        out = FUSED_PAIRWISE[chosen](q, k, spec, gqa_mod_layout = gqa_mod_layout)
    elif exists(spec):
        if chosen == 'cpu':
            spec = tree_map_tensor_to_device(spec, 'cpu')
        out = torch_fusable_pairwise(q, k, spec, gqa_mod_layout = gqa_mod_layout)
    else:
        assert isinstance(mlp, Module), f'expected Module or FusableMLPSpec, got {type(mlp)}'
        if chosen == 'cpu':
            state_cpu = {
                **{name: p.to('cpu') for name, p in mlp.named_parameters()},
                **{name: b.to('cpu') for name, b in mlp.named_buffers()}
            }
            mlp_fn = lambda diff: torch.func.functional_call(mlp, state_cpu, (diff,))
            out = torch_naive_pairwise(q, k, mlp_fn, gqa_mod_layout = gqa_mod_layout)
        else:
            out = torch_naive_pairwise(q, k, mlp, gqa_mod_layout = gqa_mod_layout)

    if squeeze_head:
        out = rearrange(out, 'b 1 i j -> b i j')

    return out.to(orig_device) if chosen == 'cpu' else out
