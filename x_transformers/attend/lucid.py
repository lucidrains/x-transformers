from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, cat
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, einsum
from torch_einops_utils import safe_cat
from torch_einops_utils.shape import shape, size, is_shape

from x_transformers.attend.attend import Attend, Intermediates, exists, default, inspect_fn_params
from x_transformers.attend.mps_flash import (
    can_use_mps_lucid,
    mps_flash_attention,
    mps_lucid_decode,
    mps_lucid_precondition
)
from x_transformers.attend.triton_flash import (
    can_use_triton_lucid,
    triton_flash_attention,
    triton_lucid_decode,
    triton_lucid_precondition
)

# LUCID: Attention with Preconditioned Representations
# https://arxiv.org/abs/2602.10410

# helpers

def rms_norm(t: Tensor, eps = 1e-6) -> Tensor:
    return F.rms_norm(t.float(), (size(t, '... [d]'),), eps = eps)

def lucid_kernel(q_keys: Tensor, k_keys: Tensor, scale: float) -> Tensor:
    sim = einsum(q_keys, k_keys, '... i d, ... j d -> ... i j')
    return (sim * scale - size(q_keys, '... [d]') * scale).exp()

def gate_by_beta(kernel: Tensor, beta: Tensor | None, upper = False) -> Tensor:
    if not exists(beta):
        return kernel

    pattern = 'b h n -> b h 1 n' if upper else 'b h n -> b h n 1'
    return kernel * rearrange(beta.float(), pattern)

def to_4d_mask(mask: Tensor | None) -> Tensor | None:
    if exists(mask) and is_shape(mask, 'b j'):
        return rearrange(mask, 'b j -> b 1 1 j')
    return mask

def extract_key_mask(mask: Tensor | None, key_len: int) -> Tensor | None:
    if not exists(mask) or mask.dtype != torch.bool:
        return None

    if is_shape(mask, 'b n', n = key_len):
        return mask

    if is_shape(mask, 'b 1 1 n', n = key_len):
        return rearrange(mask, 'b 1 1 j -> b j')

    if mask.ndim == 4 and mask.shape[1] == 1 and mask.shape[-1] == key_len:
        return mask[:, 0].any(dim = -2)

    return None

def call_preconditioner(
    fn: Callable,
    params: dict,
    has_var_kw: bool,
    keys: Tensor,
    values: Tensor,
    *,
    beta: Tensor | None = None,
    key_mask: Tensor | None = None
) -> Tensor:
    kwargs = dict()

    if has_var_kw or 'beta' in params:
        kwargs['beta'] = beta
    else:
        assert not exists(beta), 'supplied value_preconditioner does not accept beta'

    if has_var_kw or 'key_mask' in params:
        kwargs['key_mask'] = key_mask

    return fn(keys, values, **kwargs)

# blocked triangular solver (bounded memory fallback for long cpu / cuda sequences)

class ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:
        return grad.contiguous()

def solve_triangular(a: Tensor, b: Tensor, *, upper: bool) -> Tensor:
    # mps solve_triangular misreads non-contiguous inputs and grads
    out = torch.linalg.solve_triangular(a.contiguous(), b.contiguous(), upper = upper, unitriangular = True)
    return ContiguousGrad.apply(out) if (out.device.type == 'mps' and out.requires_grad) else out

def block_tril_solve(
    norm_keys: Tensor,
    rhs_all: Tensor,
    beta: Tensor | None,
    scale: float,
    block_size: int,
    upper = False
) -> Tensor:
    seq_len = size(norm_keys, 'b h [n] d')
    starts = range(0, seq_len, block_size)
    out = torch.empty_like(rhs_all)

    for row_start in (reversed(starts) if upper else starts):
        row_end = min(seq_len, row_start + block_size)
        row_keys = norm_keys[..., row_start:row_end, :]
        rhs = rhs_all[..., row_start:row_end, :].clone()

        col_starts = range(row_start + block_size, seq_len, block_size) if upper else range(0, row_start, block_size)

        for col_start in col_starts:
            col_end = min(seq_len, col_start + block_size)
            beta_slice = (beta[..., col_start:col_end] if upper else beta[..., row_start:row_end]) if exists(beta) else None

            weights = gate_by_beta(lucid_kernel(row_keys, norm_keys[..., col_start:col_end, :], scale), beta_slice, upper = upper)
            rhs.sub_(einsum(weights, out[..., col_start:col_end, :], 'b h i j, b h j d -> b h i d'))

        diag_kernel = lucid_kernel(row_keys, row_keys, scale)
        diag_kernel = diag_kernel.triu(1) if upper else diag_kernel.tril(-1)
        diag_beta = beta[..., row_start:row_end] if exists(beta) else None

        diag = torch.eye(row_end - row_start, device = norm_keys.device) + gate_by_beta(diag_kernel, diag_beta, upper = upper)
        out[..., row_start:row_end, :] = solve_triangular(diag, rhs, upper = upper)

    return out

class BlockLucidTrilSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, norm_keys, values, beta, scale, block_size):
        keys_f32 = norm_keys.float()
        values_f32 = values.float()
        beta_f32 = beta.float() if exists(beta) else None

        rhs_f32 = values_f32 * rearrange(beta_f32, 'b h n -> b h n 1') if exists(beta_f32) else values_f32
        precond = block_tril_solve(keys_f32, rhs_f32, beta_f32, scale, block_size, upper = False)

        ctx.save_for_backward(keys_f32, precond, beta_f32, values_f32 if exists(beta_f32) else None)
        ctx.meta = (scale, block_size, norm_keys.dtype, values.dtype, beta.dtype if exists(beta) else None)
        return precond.to(values.dtype)

    @staticmethod
    def backward(ctx, grad_precond):
        keys_f32, precond, beta_f32, values_f32 = ctx.saved_tensors
        scale, block_size, keys_dtype, values_dtype, beta_dtype = ctx.meta
        has_beta = exists(beta_f32)

        grad_v_tilde = block_tril_solve(keys_f32, grad_precond.float(), beta_f32, scale, block_size, upper = True)
        if ctx.needs_input_grad[1]:
            grad_v_f32 = grad_v_tilde * rearrange(beta_f32, 'b h n -> b h n 1') if has_beta else grad_v_tilde
            grad_v_out = grad_v_f32.to(values_dtype)
        else:
            grad_v_out = None

        need_k = ctx.needs_input_grad[0]
        need_beta = has_beta and ctx.needs_input_grad[2]

        if not (need_k or need_beta):
            return None, grad_v_out, None, None, None

        seq_len = size(keys_f32, 'b h [n] d')
        grad_k = torch.zeros_like(keys_f32) if need_k else None
        grad_beta = (grad_v_tilde * values_f32).sum(dim = -1) if need_beta else None

        for row_start in range(0, seq_len, block_size):
            row_end = min(seq_len, row_start + block_size)
            row_keys = keys_f32[..., row_start:row_end, :]
            row_grad_v = grad_v_tilde[..., row_start:row_end, :]
            row_beta = beta_f32[..., row_start:row_end] if has_beta else None

            for col_start in range(0, row_start + 1, block_size):
                col_end = min(seq_len, col_start + block_size)
                col_keys = keys_f32[..., col_start:col_end, :]

                grad_mat = -einsum(row_grad_v, precond[..., col_start:col_end, :], 'b h i d, b h j d -> b h i j')
                if col_start == row_start:
                    grad_mat = grad_mat.tril(-1)

                grad_exp = grad_mat * lucid_kernel(row_keys, col_keys, scale)

                if need_beta:
                    grad_beta[..., row_start:row_end] += grad_exp.sum(dim = -1)

                if not need_k:
                    continue

                weighted = gate_by_beta(grad_exp, row_beta)
                grad_k[..., row_start:row_end, :] += einsum(weighted, col_keys, 'b h i j, b h j d -> b h i d')
                grad_k[..., col_start:col_end, :] += einsum(weighted, row_keys, 'b h i j, b h i d -> b h j d')

        return (
            (grad_k * scale).to(keys_dtype) if need_k else None,
            grad_v_out,
            grad_beta.to(beta_dtype) if need_beta else None,
            None,
            None
        )

# preconditioning functions

def lucid_precondition_torch(
    keys: Tensor,
    values: Tensor,
    beta: Tensor | None = None,
    scale: float = 1.,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    eps: float = 1e-6,
    block_threshold: int = 4096,
    kernel_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
    key_norm_fn: Callable[[Tensor], Tensor] | None = None
) -> Tensor:
    seq_len = size(keys, 'b h [n] d')

    if exists(chunk_size) and chunk_size < seq_len:
        chunks = [
            lucid_precondition_torch(
                keys[..., i : i + chunk_size, :],
                values[..., i : i + chunk_size, :],
                beta = beta[..., i : i + chunk_size] if exists(beta) else None,
                scale = scale,
                key_mask = key_mask[:, i : i + chunk_size] if exists(key_mask) else None,
                eps = eps,
                block_threshold = block_threshold,
                kernel_fn = kernel_fn,
                key_norm_fn = key_norm_fn
            )
            for i in range(0, seq_len, chunk_size)
        ]
        return cat(chunks, dim = -2)

    norm_keys = key_norm_fn(keys).float() if exists(key_norm_fn) else rms_norm(keys, eps = eps)

    if not exists(kernel_fn) and seq_len > block_threshold and not exists(key_mask):
        return BlockLucidTrilSolve.apply(norm_keys, values, beta, scale, 1024)

    k_fn = default(kernel_fn, lucid_kernel)
    off_diag = gate_by_beta(k_fn(norm_keys, norm_keys, scale).float().tril(-1), beta)

    if exists(key_mask):
        row_mask = rearrange(key_mask.float(), 'b i -> b 1 i 1')
        col_mask = rearrange(key_mask.float(), 'b j -> b 1 1 j')
        off_diag = off_diag * row_mask * col_mask

    precond_mat = torch.eye(seq_len, device = keys.device) + off_diag
    rhs = values.float() * rearrange(beta.float(), 'b h n -> b h n 1') if exists(beta) else values.float()
    precond = solve_triangular(precond_mat, rhs, upper = False)

    if exists(key_mask):
        precond = precond * row_mask

    return precond.to(values.dtype)

def lucid_precondition(
    keys: Tensor,
    values: Tensor,
    beta: Tensor | None = None,
    scale: float | None = None,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    eps: float = 1e-6,
    block_threshold: int = 4096,
    kernel_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
    key_norm_fn: Callable[[Tensor], Tensor] | None = None,
    use_mps_fused: bool = True,
    use_triton_fused: bool = True
) -> Tensor:
    scale = default(scale, size(keys, 'b h n [d]') ** -0.5)
    is_default = not exists(kernel_fn) and not exists(key_norm_fn)
    fused_kwargs = dict(beta = beta, scale = scale, chunk_size = chunk_size, key_mask = key_mask, eps = eps)

    if use_mps_fused and is_default and can_use_mps_lucid(keys, values):
        return mps_lucid_precondition(keys, values, **fused_kwargs)

    if use_triton_fused and is_default and can_use_triton_lucid(keys, values):
        return triton_lucid_precondition(keys, values, **fused_kwargs)

    return lucid_precondition_torch(
        keys, values,
        **fused_kwargs,
        block_threshold = block_threshold,
        kernel_fn = kernel_fn,
        key_norm_fn = key_norm_fn
    )

# standalone pluggable preconditioner (swap kernel_fn or key_norm_fn directly)

class LucidPreconditioner(Module):
    causal_only = True

    def __init__(
        self,
        chunk_size: int | None = None,
        eps: float = 1e-6,
        scale: float | None = None,
        kernel_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
        key_norm_fn: Callable[[Tensor], Tensor] | None = None,
        block_threshold: int = 4096,
        use_mps_fused: bool = True,
        use_triton_fused: bool = True
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.eps = eps
        self.scale = scale
        self.kernel_fn = kernel_fn
        self.key_norm_fn = key_norm_fn
        self.block_threshold = block_threshold
        self.use_mps_fused = use_mps_fused
        self.use_triton_fused = use_triton_fused

    @property
    def is_default(self) -> bool:
        return not exists(self.kernel_fn) and not exists(self.key_norm_fn)

    def normalize_keys(self, keys: Tensor) -> Tensor:
        return self.key_norm_fn(keys).float() if exists(self.key_norm_fn) else rms_norm(keys, eps = self.eps)

    def forward(
        self,
        keys: Tensor,
        values: Tensor,
        *,
        beta: Tensor | None = None,
        key_mask: Tensor | None = None
    ) -> Tensor:
        return lucid_precondition(
            keys, values,
            beta = beta,
            scale = self.scale,
            chunk_size = self.chunk_size,
            key_mask = key_mask,
            eps = self.eps,
            block_threshold = self.block_threshold,
            kernel_fn = self.kernel_fn,
            key_norm_fn = self.key_norm_fn,
            use_mps_fused = self.use_mps_fused,
            use_triton_fused = self.use_triton_fused
        )

    def try_fused_decode(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        k_past: Tensor,
        y_past: Tensor,
        *,
        beta_new: Tensor | None = None,
        attn_scale: float | None = None,
        cache_pos: int | None = None
    ) -> tuple[Tensor, Tensor] | None:
        if not self.is_default or q_new.dtype != k_new.dtype:
            return None

        if not is_shape(k_new, 'b hkv 1 d'):
            return None

        _, kv_heads, _, head_dim = shape(k_new, 'b hkv 1 d')

        if not is_shape(q_new, 'b (g hkv) 1 d', hkv = kv_heads, d = head_dim):
            return None

        decode_kwargs = dict(
            beta_new = beta_new,
            scale = attn_scale,
            precond_scale = self.scale,
            chunk_size = self.chunk_size,
            cache_pos = cache_pos,
            gqa_mod_layout = True,
            eps = self.eps
        )

        if self.use_mps_fused and can_use_mps_lucid(k_new, v_new):
            if size(v_new, 'b hkv 1 [dv]') == head_dim and (size(q_new, 'b [h] 1 d') // kv_heads) <= 16:
                return mps_lucid_decode(q_new, k_new, v_new, k_past, y_past, **decode_kwargs)

        if self.use_triton_fused and can_use_triton_lucid(k_new, v_new):
            return triton_lucid_decode(q_new, k_new, v_new, k_past, y_past, **decode_kwargs)

        return None

    def decode_step(
        self,
        k_new: Tensor,
        v_new: Tensor,
        k_past: Tensor,
        y_past: Tensor,
        *,
        beta_new: Tensor | None = None,
        key_mask: Tensor | None = None,
        cache_pos: int | None = None
    ) -> Tensor:
        new_len, head_dim = shape(k_new, 'b hkv [n] [d]')
        past_len = size(k_past, 'b hkv [n] d')
        pos_base = default(cache_pos, past_len)
        scale = default(self.scale, head_dim ** -0.5)
        k_fn = default(self.kernel_fn, lucid_kernel)

        parts = []
        offset = 0

        while offset < new_len:
            pos = pos_base + offset
            in_chunk = (pos % self.chunk_size) if exists(self.chunk_size) else pos
            step_end = min(new_len, offset + (self.chunk_size - in_chunk)) if exists(self.chunk_size) else new_len

            step_keys = k_new[..., offset:step_end, :]
            step_values = v_new[..., offset:step_end, :]
            step_beta = beta_new[..., offset:step_end] if exists(beta_new) else None
            step_mask = key_mask[:, past_len + offset : past_len + step_end] if exists(key_mask) else None

            rhs = step_values

            if offset == 0 and in_chunk > 0 and past_len > 0:
                past_start = max(0, past_len - in_chunk)
                past_keys = k_past[..., past_start:past_len, :]
                past_y = y_past[..., past_start:past_len, :]

                cross = k_fn(self.normalize_keys(step_keys), self.normalize_keys(past_keys), scale).float()

                if exists(key_mask):
                    cross = cross * rearrange(key_mask[:, past_start:past_len].float(), 'b j -> b 1 1 j')

                rhs = (step_values.float() - einsum(cross, past_y.float(), 'b h i j, b h j d -> b h i d')).to(step_values.dtype)

            if size(step_keys, 'b h [n] d') == 1:
                if exists(step_beta):
                    rhs = (rhs.float() * rearrange(step_beta.float(), 'b h n -> b h n 1')).to(step_values.dtype)
                step_y = rhs.masked_fill(~rearrange(step_mask, 'b i -> b 1 i 1'), 0.) if exists(step_mask) else rhs
            else:
                step_y = self(step_keys, rhs, beta = step_beta, key_mask = step_mask)

            parts.append(step_y)
            offset = step_end

        return safe_cat(parts, dim = -2)

# thin preconditioned-attention wrapper (works with LucidPreconditioner or any custom preconditioner)

class LucidAttend(Module):
    def __init__(
        self,
        causal: bool = True,
        scale: float | None = None,
        chunk_size: int | None = None,
        eps: float = 1e-6,
        preconditioner: Callable | Module | None = None,
        kernel_fn: Callable[[Tensor, Tensor, float], Tensor] | None = None,
        key_norm_fn: Callable[[Tensor], Tensor] | None = None,
        attend: Attend | None = None,
        flash: bool = True,
        **attend_kwargs
    ):
        super().__init__()
        self.causal = causal
        self.scale = scale

        if exists(preconditioner):
            assert not exists(kernel_fn) and not exists(key_norm_fn), 'pass kernel_fn / key_norm_fn to LucidPreconditioner directly when supplying a custom preconditioner'
            self.preconditioner = preconditioner
        else:
            self.preconditioner = LucidPreconditioner(
                chunk_size = chunk_size,
                eps = eps,
                kernel_fn = kernel_fn,
                key_norm_fn = key_norm_fn
            )

        if getattr(self.preconditioner, 'causal_only', False):
            assert causal, 'causal preconditioner requires causal = True'

        self.precond_params = inspect_fn_params(self.preconditioner)
        self.caches_preconditioned = hasattr(self.preconditioner, 'decode_step')

        self.attend = attend if exists(attend) else Attend(
            causal = causal,
            scale = scale,
            flash = flash,
            **attend_kwargs
        )

    def can_fuse_pos_emb(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        mask: Tensor | None = None,
        attn_bias: Tensor | None = None,
        **pos_emb_kwargs
    ) -> bool:
        if exists(pos_emb_kwargs.get('rotary_pos_emb')) or exists(pos_emb_kwargs.get('polar_pos_emb')):
            return False

        return self.attend.can_fuse_pos_emb(
            q, k, v,
            mask = mask,
            attn_bias = attn_bias,
            rel_proj_pos_bias = pos_emb_kwargs.get('rel_proj_pos_bias'),
            pos_emb_prefix_kv = pos_emb_kwargs.get('pos_emb_prefix_kv', 0)
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Tensor | None = None,
        attn_bias: Tensor | None = None,
        beta: Tensor | None = None,
        cached_kv: tuple[Tensor, Tensor] | None = None,
        causal: bool | None = None,
        key_mask: Tensor | None = None,
        cache_pos: int | None = None,
        **attend_kwargs
    ) -> tuple[Tensor, Intermediates]:
        mask = to_4d_mask(mask)

        if exists(cached_kv):
            out, cached_val, inter = self.decode(
                q, k, v, *cached_kv,
                mask = mask,
                attn_bias = attn_bias,
                beta_new = beta,
                cache_pos = cache_pos,
                key_mask = key_mask,
                return_intermediates = True,
                **attend_kwargs
            )
            inter.values = cached_val
            return out, inter

        is_causal = default(causal, self.causal)
        if getattr(self.preconditioner, 'causal_only', False):
            assert is_causal, 'causal preconditioner requires causal = True'

        resolved_key_mask = key_mask if exists(key_mask) else extract_key_mask(mask, size(k, 'b h [n] d'))
        precond = call_preconditioner(self.preconditioner, *self.precond_params, k, v, beta = beta, key_mask = resolved_key_mask)

        out, inter = self.attend(q, k, precond, mask = mask, attn_bias = attn_bias, causal = is_causal, **attend_kwargs)
        inter.values = precond if self.caches_preconditioned else v
        return out, inter

    def decode(
        self,
        q_new: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        k_past: Tensor,
        cached_v_past: Tensor,
        mask: Tensor | None = None,
        attn_bias: Tensor | None = None,
        beta_new: Tensor | None = None,
        key_mask: Tensor | None = None,
        cache_pos: int | None = None,
        return_intermediates: bool = False,
        **attend_kwargs
    ):
        mask = to_4d_mask(mask)
        attn_scale = default(self.attend.scale, default(self.scale, size(q_new, 'b h n [d]') ** -0.5))
        new_len = size(k_new, 'b hkv [n] d')
        past_len = size(k_past, 'b hkv [n] d')

        no_extra = (
            not any(exists(attend_kwargs.get(k)) for k in ('sink_logits', 'prev_attn', 'attn_delta', 'rel_proj_pos_bias', 'flash_pack_seq_kwargs'))
            and attend_kwargs.get('num_unrotated_kv', 0) == 0
        )

        can_fuse = (
            self.attend.flash
            and self.attend.flash_fn in (None, mps_flash_attention, triton_flash_attention)
            and not self.attend.has_talking_heads
            and not self.attend.add_zero_kv
            and not self.attend.head_learned_sink
            and not self.attend.softclamp_logits
            and not (self.training and self.attend.dropout > 0.)
            and not exists(mask)
            and not exists(key_mask)
            and not exists(attn_bias)
            and no_extra
        )

        if can_fuse and hasattr(self.preconditioner, 'try_fused_decode'):
            fused = self.preconditioner.try_fused_decode(
                q_new, k_new, v_new, k_past, cached_v_past,
                beta_new = beta_new,
                attn_scale = attn_scale,
                cache_pos = cache_pos
            )
            if exists(fused):
                out, cached_val = fused
                return (out, cached_val, Intermediates()) if return_intermediates else (out, cached_val)

        full_key_mask = key_mask if exists(key_mask) else extract_key_mask(mask, past_len + new_len)
        all_keys = cat((k_past, k_new), dim = -2)

        if self.caches_preconditioned:
            y_new = self.preconditioner.decode_step(k_new, v_new, k_past, cached_v_past, beta_new = beta_new, key_mask = full_key_mask, cache_pos = cache_pos)
            all_precond = cat((cached_v_past, y_new), dim = -2)
            cached_val = y_new
        else:
            assert not exists(beta_new), 'custom value_preconditioner without decode_step does not support cached beta decoding'
            all_values = cat((cached_v_past, v_new), dim = -2)
            all_precond = call_preconditioner(self.preconditioner, *self.precond_params, all_keys, all_values, key_mask = full_key_mask)
            cached_val = v_new

        out, inter = self.attend(
            q_new, all_keys, all_precond,
            mask = mask,
            attn_bias = attn_bias,
            causal = new_len > 1,
            **attend_kwargs
        )
        return (out, cached_val, inter) if return_intermediates else (out, cached_val)
