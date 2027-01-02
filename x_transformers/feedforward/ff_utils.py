from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, get_args

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from torch_einops_utils.shape import exists, default, divisible_by

# constants

FF_ACT_SILU = 0
FF_ACT_GELU = 1
FF_ACT_GELU_TANH = 2
FF_ACT_RELU_SQUARED = 3
FF_ACT_RELU = 4
FF_ACT_SIGMOID = 5

FF_ALL_ACTS = (FF_ACT_SILU, FF_ACT_GELU, FF_ACT_GELU_TANH, FF_ACT_RELU_SQUARED, FF_ACT_RELU, FF_ACT_SIGMOID)
FF_GLU_SOFTCLAMP_ACTS = (FF_ACT_SILU, FF_ACT_GELU, FF_ACT_GELU_TANH)
FF_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

FusedBackend = Literal['auto', 'mps', 'triton', 'torch']
VALID_FUSED_BACKENDS = get_args(FusedBackend)

@dataclass(frozen = True)
class FFActMeta:
    lead: tuple[int, ...]
    m_tok: int
    d_in: int
    d_inner: int
    seq_len: int
    cond_len: int
    mem_len: int
    glu: bool
    act_id: int
    has_bias: bool
    has_cond: bool
    has_scale: bool
    has_mult: bool
    b_u: float
    b_g: float
    dropout_p: float
    seed: int

    @classmethod
    def from_inputs(
        cls,
        x: Tensor,
        bias: Tensor | None,
        scale: Tensor | None,
        offset: Tensor | None,
        mult_bias: Tensor | None,
        glu: bool,
        act_id: int,
        up_softclamp: float,
        gate_softclamp: float,
        softclamp_value: float,
        dropout_p: float,
        seed: int,
    ) -> FFActMeta:
        lead, d_in = x.shape[:-1], x.shape[-1]
        has_cond = exists(offset)
        seq_len = lead[-1] if has_cond else 1
        cond_len = offset.shape[-2] if has_cond else 0
        return cls(
            lead = lead,
            m_tok = math.prod(lead) if lead else 1,
            d_in = d_in,
            d_inner = (d_in // 2) if glu else d_in,
            seq_len = seq_len,
            cond_len = cond_len,
            mem_len = (seq_len - cond_len) if has_cond else 0,
            glu = glu,
            act_id = act_id,
            has_bias = exists(bias),
            has_cond = has_cond,
            has_scale = has_cond and exists(scale),
            has_mult = glu and exists(mult_bias),
            b_u = up_softclamp if glu else 0.0,
            b_g = gate_softclamp if glu else softclamp_value,
            dropout_p = dropout_p,
            seed = seed,
        )

    @property
    def scalar_cfg(self) -> tuple[float, float, float, float, float, float]:
        b_u, b_g, dp = self.b_u, self.b_g, self.dropout_p
        return (
            float(b_u), (1.0 / b_u) if b_u > 0.0 else 0.0,
            float(b_g), (1.0 / b_g) if b_g > 0.0 else 0.0,
            float(dp),  (1.0 / (1.0 - dp)) if dp > 0.0 else 1.0,
        )

# helpers

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def dummy_buffer(device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.empty((1,), device = device, dtype = dtype)

def normalize_fused_backend(fused: bool | str) -> FusedBackend:
    if isinstance(fused, bool):
        return 'auto' if fused else 'torch'

    assert isinstance(fused, str) and fused in VALID_FUSED_BACKENDS, (
        f'invalid fused backend {fused!r}; choose from bool or {VALID_FUSED_BACKENDS}'
    )
    return fused

def resolve_ff_act_id(activation: Callable | None, relu_squared_cls: type | None = None) -> int | None:
    if not exists(activation):
        return None
    if isinstance(activation, nn.SiLU):
        return FF_ACT_SILU
    if isinstance(activation, nn.GELU):
        return FF_ACT_GELU_TANH if getattr(activation, 'approximate', 'none') == 'tanh' else FF_ACT_GELU
    if (exists(relu_squared_cls) and isinstance(activation, relu_squared_cls)) or type(activation).__name__ == 'ReluSquared':
        return FF_ACT_RELU_SQUARED
    if isinstance(activation, nn.ReLU):
        return FF_ACT_RELU
    if isinstance(activation, nn.Sigmoid):
        return FF_ACT_SIGMOID
    return None

def has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
        or getattr(mod, '_full_backward_pre_hooks', None)
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )

def sample_dropout_seed(dropout_p: float, seed: int | None = None) -> int:
    if dropout_p <= 0.:
        return 0
    if exists(seed):
        return int(seed) & 0x7FFFFFFF
    return int(torch.randint(0, 2**31 - 1, (1,)).item())

def pick_chunk_m(m_tok: int, d_inner: int, need_reduce: bool) -> tuple[int, int]:
    if m_tok <= 0:
        return 1, 0

    if not need_reduce:
        chunk_m = 1 if m_tok <= 64 else 4
        return chunk_m, ceil_div(m_tok, chunk_m)

    target_chunks = max(1, min(64, ceil_div(65536, max(1, d_inner))))
    chunk_m = max(1, ceil_div(m_tok, target_chunks))
    return chunk_m, ceil_div(m_tok, chunk_m)

def is_fusable_cond_scale_offset(x: Tensor, scale: Tensor | None, offset: Tensor | None) -> bool:
    if not exists(offset):
        return not exists(scale)

    if x.ndim < 2 or offset.ndim != x.ndim:
        return False

    if offset.shape[:-2] != x.shape[:-2] or offset.shape[-1] != x.shape[-1]:
        return False

    return 0 < offset.shape[-2] <= x.shape[-2] and (not exists(scale) or scale.shape == offset.shape)

def check_ff_act_common(
    x: Tensor,
    *,
    glu: bool = True,
    bias: Tensor | None = None,
    scale: Tensor | None = None,
    offset: Tensor | None = None,
    mult_bias: Tensor | None = None,
    act_id: int = FF_ACT_SILU,
    up_softclamp: float = 0.0,
    gate_softclamp: float = 0.0,
    softclamp_value: float = 0.0,
    dropout_p: float = 0.0,
) -> bool:
    compiler = getattr(torch, 'compiler', None)
    if exists(compiler) and compiler.is_compiling():
        return False

    is_ft = torch._C._functorch.is_functorch_wrapped_tensor
    unpack_dual = torch.autograd.forward_ad.unpack_dual
    if any(is_ft(t) or exists(unpack_dual(t)[1]) for t in (x, bias, scale, offset, mult_bias) if exists(t)):
        return False

    if x.ndim < 1 or x.shape[-1] <= 0 or (glu and not divisible_by(x.shape[-1], 2)):
        return False

    if act_id not in FF_ALL_ACTS:
        return False

    if min(up_softclamp, gate_softclamp, softclamp_value) < 0.0 or not (0.0 <= dropout_p < 1.0):
        return False

    if glu and gate_softclamp > 0.0 and act_id not in FF_GLU_SOFTCLAMP_ACTS:
        return False

    if not glu and (exists(mult_bias) or up_softclamp > 0.0 or gate_softclamp > 0.0):
        return False

    d_in = x.shape[-1]
    d_inner = (d_in // 2) if glu else d_in
    dev = x.device

    def valid(t: Tensor | None, shape: tuple[int, ...]) -> bool:
        return not exists(t) or (
            t.device == dev
            and t.dtype in FF_SUPPORTED_DTYPES
            and t.shape == shape
        )

    if not (valid(bias, (d_in,)) and valid(mult_bias, (d_inner,))):
        return False

    if not is_fusable_cond_scale_offset(x, scale, offset):
        return False

    if exists(offset) and not (valid(offset, offset.shape) and valid(scale, offset.shape)):
        return False

    return True

# reference forward & higher-order backward (for create_graph=True)

_TORCH_ACTS = {
    FF_ACT_SILU:         F.silu,
    FF_ACT_GELU:         lambda g: F.gelu(g, approximate = 'none'),
    FF_ACT_GELU_TANH:    lambda g: F.gelu(g, approximate = 'tanh'),
    FF_ACT_RELU_SQUARED: lambda g: F.relu(g).square(),
    FF_ACT_RELU:         F.relu,
    FF_ACT_SIGMOID:      torch.sigmoid,
}

def _softclamp_f32(t: Tensor, value: float) -> Tensor:
    return torch.tanh(t / value) * value

def ff_act_torch_fwd(
    x: Tensor,
    bias: Tensor | None = None,
    scale: Tensor | None = None,
    offset: Tensor | None = None,
    mult_bias: Tensor | None = None,
    *,
    glu: bool = True,
    act_id: int = FF_ACT_SILU,
    up_softclamp: float = 0.0,
    gate_softclamp: float = 0.0,
    softclamp_value: float = 0.0,
    dropout_mask: Tensor | None = None,
    dropout_p: float = 0.0,
) -> Tensor:
    orig_dtype = x.dtype
    proj = x.float()

    if exists(bias):
        proj = proj + bias.float()

    if exists(offset):
        n, seq_len = offset.shape[-2], proj.shape[-2]
        tail = proj[..., -n:, :]

        if exists(scale):
            tail = tail * (1.0 + scale.float()) + offset.float()
        else:
            tail = tail + offset.float()

        if seq_len > n:
            proj = torch.cat((proj[..., :-n, :], tail), dim = -2)
        else:
            proj = tail

    if glu:
        up, gate = proj.chunk(2, dim = -1)

        if up_softclamp > 0.0:
            up = _softclamp_f32(up, up_softclamp)

        if gate_softclamp > 0.0:
            gate_nl = torch.sigmoid(gate) if act_id == FF_ACT_SILU else torch.special.ndtr(gate)
            act_gate = _softclamp_f32(gate, gate_softclamp) * gate_nl
        else:
            act_gate = _TORCH_ACTS[act_id](gate)

        out = up * act_gate * (mult_bias.float() if exists(mult_bias) else 1.0)
    else:
        g = _softclamp_f32(proj, softclamp_value) if softclamp_value > 0.0 else proj
        out = _TORCH_ACTS[act_id](g)

    if exists(dropout_mask):
        out = out * dropout_mask.float() * (1.0 / (1.0 - dropout_p))

    return out.to(orig_dtype)

def _higher_order_bwd(
    grad_out: Tensor,
    raw: tuple[Tensor | None, ...],
    meta: FFActMeta,
    needs: tuple[bool, ...],
    mask: Tensor | None,
) -> tuple[Tensor | None, ...]:
    active = [i for i, need in enumerate(needs) if need]

    with torch.enable_grad():
        ev = list(raw)
        targets = []

        for i in active:
            t = raw[i] if raw[i].requires_grad else raw[i].detach().requires_grad_(True)
            ev[i] = t
            targets.append(t)

        y = ff_act_torch_fwd(
            *ev,
            glu = meta.glu,
            act_id = meta.act_id,
            up_softclamp = meta.b_u,
            gate_softclamp = meta.b_g if meta.glu else 0.0,
            softclamp_value = 0.0 if meta.glu else meta.b_g,
            dropout_mask = mask,
            dropout_p = meta.dropout_p,
        )
        grads = torch.autograd.grad(y, targets, grad_outputs = grad_out.to(y.dtype), create_graph = True, allow_unused = True)

    out_grads: list[Tensor | None] = [None] * 5
    for idx, g in zip(active, grads):
        if exists(g):
            out_grads[idx] = g.to(raw[idx].dtype)
    return tuple(out_grads)

# shared autograd plumbing

def _prep_buffers(
    x: Tensor,
    bias: Tensor | None,
    scale: Tensor | None,
    offset: Tensor | None,
    mult_bias: Tensor | None,
    meta: FFActMeta,
):
    dummy_f32 = dummy_buffer(x.device, torch.float32)
    bufs = (
        x.reshape(meta.m_tok, meta.d_in).contiguous(),
        bias.float().contiguous() if meta.has_bias else dummy_f32,
        scale.reshape(-1, meta.d_in).float().contiguous() if meta.has_scale else dummy_f32,
        offset.reshape(-1, meta.d_in).float().contiguous() if meta.has_cond else dummy_f32,
        mult_bias.float().contiguous() if meta.has_mult else dummy_f32,
    )
    return bufs, dummy_f32

def alloc_bwd_outputs(
    device: torch.device,
    dtype: torch.dtype,
    meta: FFActMeta,
    num_chunks: int,
    needs: tuple[bool, ...],
    dummy_t: Tensor,
    dummy_f32: Tensor,
):
    need_dx, need_dbias, need_dscale, need_doffset, need_dmult = needs
    cond_rows = (meta.m_tok // meta.seq_len) * meta.cond_len if meta.has_cond else 0
    return (
        torch.empty((meta.m_tok, meta.d_in), device = device, dtype = dtype) if need_dx else dummy_t,
        torch.empty((num_chunks, meta.d_in), device = device, dtype = torch.float32) if need_dbias else dummy_f32,
        torch.empty((cond_rows, meta.d_in), device = device, dtype = torch.float32) if need_dscale else dummy_f32,
        torch.empty((cond_rows, meta.d_in), device = device, dtype = torch.float32) if need_doffset else dummy_f32,
        torch.empty((num_chunks, meta.d_inner), device = device, dtype = torch.float32) if need_dmult else dummy_f32,
    )

def make_ff_act_autograd_fn(launch_fwd: Callable, launch_bwd: Callable, dropout_mask_fn: Callable):
    class _FFActFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, bias, scale, offset, mult_bias, glu, act_id, up_softclamp, gate_softclamp, softclamp_value, dropout_p, seed):
            meta = FFActMeta.from_inputs(
                x, bias, scale, offset, mult_bias,
                glu, act_id, up_softclamp, gate_softclamp, softclamp_value, dropout_p, seed,
            )
            out = torch.empty((meta.m_tok, meta.d_inner), device = x.device, dtype = x.dtype)

            if meta.m_tok > 0:
                bufs, _ = _prep_buffers(x, bias, scale, offset, mult_bias, meta)
                launch_fwd(bufs, out, meta)

            ctx.save_for_backward(x, bias, scale, offset, mult_bias)
            ctx.meta = meta
            return out.view(*meta.lead, meta.d_inner)

        @staticmethod
        def backward(ctx, grad_out: Tensor):
            raw = ctx.saved_tensors
            x, bias, scale, offset, mult_bias = raw
            meta: FFActMeta = ctx.meta
            present = (True, meta.has_bias, meta.has_scale, meta.has_cond, meta.has_mult)
            needs = tuple(p and n for p, n in zip(present, ctx.needs_input_grad[:5]))
            need_dx, need_dbias, need_dscale, need_doffset, need_dmult = needs
            none_tail = (None,) * 7

            if not any(needs):
                return (None,) * 12

            if meta.m_tok == 0:
                dx = torch.empty_like(x) if need_dx else None
                rest = tuple(torch.zeros_like(t) if n else None for t, n in zip(raw[1:], needs[1:]))
                return dx, *rest, *none_tail

            if torch.is_grad_enabled():
                mask = dropout_mask_fn(meta, x.device) if meta.dropout_p > 0.0 else None
                return (*_higher_order_bwd(grad_out, raw, meta, needs, mask), *none_tail)

            dy_2d = grad_out.reshape(meta.m_tok, meta.d_inner).to(x.dtype).contiguous()
            bufs, dummy_f32 = _prep_buffers(x, bias, scale, offset, mult_bias, meta)
            dummy_t = dummy_buffer(x.device, x.dtype)

            dx_2d, db_part, dscale_f32, doffset_f32, dmult_part, num_chunks = launch_bwd(
                dy_2d, bufs, dummy_t, dummy_f32, meta, needs
            )

            def reduce_chunks(part: Tensor) -> Tensor:
                return part[0] if num_chunks == 1 else part.sum(dim = 0)

            return (
                dx_2d.view(*meta.lead, meta.d_in) if need_dx else None,
                reduce_chunks(db_part).to(bias.dtype) if need_dbias else None,
                dscale_f32.view(scale.shape).to(scale.dtype) if need_dscale else None,
                doffset_f32.view(offset.shape).to(offset.dtype) if need_doffset else None,
                reduce_chunks(dmult_part).to(mult_bias.dtype) if need_dmult else None,
                *none_tail,
            )

    return _FFActFn

def run_feedforward(
    act_fn: Callable,
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
    *,
    deep_embed: Tensor | None = None,
    **kwargs,
) -> Tensor | None:
    act = act_fn(F.linear(x, w_in), b_in, **kwargs)
    if not exists(act):
        return None

    out = F.linear(act, w_out, b_out)
    return out * deep_embed if exists(deep_embed) else out
