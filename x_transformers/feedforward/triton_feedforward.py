from __future__ import annotations

import os

import torch
from torch import Tensor

from x_transformers.feedforward.ff_utils import (
    FF_ACT_SILU,
    FF_SUPPORTED_DTYPES,
    FFActMeta,
    alloc_bwd_outputs,
    ceil_div,
    check_ff_act_common,
    make_ff_act_autograd_fn,
    pick_chunk_m,
    run_feedforward,
    sample_dropout_seed,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# availability

def is_triton_interpret() -> bool:
    return os.environ.get('TRITON_INTERPRET') == '1'

def is_triton_feedforward_available() -> bool:
    return HAS_TRITON and (
        torch.cuda.is_available()
        or (hasattr(torch, 'xpu') and torch.xpu.is_available())
        or is_triton_interpret()
    )

def assert_triton_feedforward_available():
    assert HAS_TRITON, 'triton is required for Triton fused feedforward'
    assert is_triton_feedforward_available(), 'CUDA / ROCm / XPU (or TRITON_INTERPRET=1) is required for Triton fused feedforward'

def is_valid_triton_device(device: torch.device) -> bool:
    return device.type in ('cuda', 'xpu') or (device.type == 'cpu' and is_triton_interpret())

def is_supported_triton_dtype(dtype: torch.dtype, device: torch.device) -> bool:
    if dtype not in FF_SUPPORTED_DTYPES:
        return False
    if device.type == 'cuda' and not is_triton_interpret():
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 7 and (dtype != torch.bfloat16 or major >= 8)
    return True

def can_use_triton_feedforward(x: Tensor, **kwargs) -> bool:
    return (
        is_triton_feedforward_available()
        and is_valid_triton_device(x.device)
        and is_supported_triton_dtype(x.dtype, x.device)
        and check_ff_act_common(x, **kwargs)
    )

# triton kernels

if HAS_TRITON:

    _TWO_LOG2E      = tl.constexpr(2.8853900817779268)
    _INV_SQRT2      = tl.constexpr(0.7071067811865475)
    _INV_SQRT2PI    = tl.constexpr(0.3989422804014327)
    _SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)

    @triton.jit
    def _triton_sigmoid(x):
        pos = 1.0 / (1.0 + tl.exp(-tl.where(x >= 0.0, x, 0.0)))
        ex = tl.exp(tl.where(x < 0.0, x, 0.0))
        return tl.where(x >= 0.0, pos, ex / (1.0 + ex))

    @triton.jit
    def _triton_tanh(x):
        ax = tl.abs(x)
        e = tl.exp2(-tl.minimum(ax, 20.0) * _TWO_LOG2E)
        pos = tl.where(ax >= 20.0, 1.0, (1.0 - e) / (1.0 + e))
        return tl.where(x >= 0.0, pos, -pos)

    @triton.jit
    def _triton_erf(x):
        ax = tl.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        res = 1.0 - poly * tl.exp(-ax * ax)
        return tl.where(x >= 0.0, res, -res)

    @triton.jit
    def _norm_cdf(g):
        return 0.5 * (1.0 + _triton_erf(g * _INV_SQRT2))

    @triton.jit
    def _norm_pdf(g):
        large = tl.abs(g) > 20.0
        sg = tl.where(large, 0.0, g)
        return tl.where(large, 0.0, _INV_SQRT2PI * tl.exp(-0.5 * sg * sg))

    @triton.jit
    def _softclamp_fwd(x, b, inv_b):
        return _triton_tanh(x * inv_b) * b

    @triton.jit
    def _softclamp_fwd_bwd(x, b, inv_b):
        t = _triton_tanh(x * inv_b)
        return t * b, 1.0 - t * t

    @triton.jit
    def _cond_index(offs_m, mask_m, mask_d, seq_len, cond_len, mem_len, stride):
        b = offs_m // seq_len
        s = offs_m - b * seq_len
        in_cond = (mask_m & (s >= mem_len))[:, None] & mask_d[None, :]
        crow = (b.to(tl.int64) * cond_len + tl.maximum(s - mem_len, 0).to(tl.int64))[:, None] * stride
        return crow, in_cond

    @triton.jit
    def _load_film(x, offset_ptr, scale_ptr, crow, col, in_cond, HAS_SCALE: tl.constexpr):
        off = tl.load(offset_ptr + crow + col, mask = in_cond, other = 0.0).to(tl.float32)
        if HAS_SCALE:
            sc = 1.0 + tl.load(scale_ptr + crow + col, mask = in_cond, other = 0.0).to(tl.float32)
            out = tl.where(in_cond, x * sc + off, x)
        else:
            sc = 1.0
            out = tl.where(in_cond, x + off, x)
        return out, sc

    @triton.jit
    def _bwd_film(
        d, x0, sc,
        doffset_ptr, dscale_ptr, crow, col, in_cond,
        HAS_SCALE: tl.constexpr,
        NEED_DOFFSET: tl.constexpr,
        NEED_DSCALE: tl.constexpr,
    ):
        if NEED_DOFFSET:
            tl.store(doffset_ptr + crow + col, d, mask = in_cond)
        if HAS_SCALE:
            if NEED_DSCALE:
                tl.store(dscale_ptr + crow + col, d * x0, mask = in_cond)
            d0 = tl.where(in_cond, d * sc, d)
        else:
            d0 = d
        return d0

    @triton.jit
    def _act_fwd(g, ACT_ID: tl.constexpr):
        if ACT_ID == 0:
            a = g * _triton_sigmoid(g)
        elif ACT_ID == 1:
            a = g * _norm_cdf(g)
        elif ACT_ID == 2:
            large = tl.abs(g) > 20.0
            sg = tl.where(large, 0.0, g)
            sign = tl.where(g >= 0.0, 1.0, -1.0)
            t = tl.where(large, sign, _triton_tanh(_SQRT_2_OVER_PI * (sg + 0.044715 * sg * sg * sg)))
            a = 0.5 * g * (1.0 + t)
        elif ACT_ID == 3:
            r = tl.maximum(g, 0.0)
            a = r * r
        elif ACT_ID == 4:
            a = tl.maximum(g, 0.0)
        else:
            a = _triton_sigmoid(g)
        return a

    @triton.jit
    def _act_fwd_bwd(g, ACT_ID: tl.constexpr):
        if ACT_ID == 0:
            sig = _triton_sigmoid(g)
            a = g * sig
            da = sig * (1.0 + g * (1.0 - sig))
        elif ACT_ID == 1:
            cdf = _norm_cdf(g)
            sg = tl.where(tl.abs(g) > 20.0, 0.0, g)
            a = g * cdf
            da = cdf + sg * _norm_pdf(g)
        elif ACT_ID == 2:
            large = tl.abs(g) > 20.0
            sg = tl.where(large, 0.0, g)
            g2 = sg * sg
            sign = tl.where(g >= 0.0, 1.0, -1.0)
            t = tl.where(large, sign, _triton_tanh(_SQRT_2_OVER_PI * (sg + 0.044715 * sg * g2)))
            dt = tl.where(large, 0.0, (1.0 - t * t) * _SQRT_2_OVER_PI * (1.0 + 0.134145 * g2))
            a = 0.5 * g * (1.0 + t)
            da = 0.5 * (1.0 + t) + 0.5 * sg * dt
        elif ACT_ID == 3:
            r = tl.maximum(g, 0.0)
            a = r * r
            da = 2.0 * r
        elif ACT_ID == 4:
            pos = g > 0.0
            a = tl.where(pos, g, 0.0)
            da = tl.where(pos, 1.0, 0.0)
        else:
            sig = _triton_sigmoid(g)
            a = sig
            da = sig * (1.0 - sig)
        return a, da

    @triton.jit
    def _glu_gate_fwd(g, ACT_ID: tl.constexpr, HAS_GATE_CLAMP: tl.constexpr, b_g, inv_b_g):
        if HAS_GATE_CLAMP:
            gs = _softclamp_fwd(g, b_g, inv_b_g)
            if ACT_ID == 0:
                a = gs * _triton_sigmoid(g)
            else:
                a = gs * _norm_cdf(g)
        else:
            a = _act_fwd(g, ACT_ID)
        return a

    @triton.jit
    def _glu_gate_fwd_bwd(g, ACT_ID: tl.constexpr, HAS_GATE_CLAMP: tl.constexpr, b_g, inv_b_g):
        if HAS_GATE_CLAMP:
            gs, dgs = _softclamp_fwd_bwd(g, b_g, inv_b_g)
            if ACT_ID == 0:
                sig = _triton_sigmoid(g)
                a = gs * sig
                da = dgs * sig + gs * sig * (1.0 - sig)
            else:
                cdf = _norm_cdf(g)
                a = gs * cdf
                da = dgs * cdf + gs * _norm_pdf(g)
        else:
            a, da = _act_fwd_bwd(g, ACT_ID)
        return a, da

    @triton.jit(do_not_specialize = ('M', 'chunk_m', 'seq_len', 'cond_len', 'mem_len', 'seed'))
    def _ff_act_fwd_kernel(
        x_ptr, bias_ptr, scale_ptr, offset_ptr, mult_bias_ptr, out_ptr,
        M, D, chunk_m, seq_len, cond_len, mem_len,
        b_u, inv_b_u, b_g, inv_b_g, dropout_p, inv_keep, seed,
        IS_GLU: tl.constexpr, ACT_ID: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_COND: tl.constexpr, HAS_SCALE: tl.constexpr,
        HAS_MULT_BIAS: tl.constexpr, HAS_UP_CLAMP: tl.constexpr, HAS_GATE_CLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        d64 = offs_d.to(tl.int64)[None, :]

        if IS_GLU:
            stride, g_col, g_col_1d = 2 * D, D + d64, D + offs_d
        else:
            stride, g_col, g_col_1d = D, d64, offs_d

        if HAS_BIAS:
            if IS_GLU:
                bv = tl.load(bias_ptr + offs_d, mask = mask_d, other = 0.0).to(tl.float32)[None, :]
            bg = tl.load(bias_ptr + g_col_1d, mask = mask_d, other = 0.0).to(tl.float32)[None, :]
        if IS_GLU and HAS_MULT_BIAS:
            mb = tl.load(mult_bias_ptr + offs_d, mask = mask_d, other = 1.0).to(tl.float32)[None, :]

        m_start = pid_m * chunk_m
        m_end = tl.minimum(m_start + chunk_m, M)

        for m_off in range(0, chunk_m, BLOCK_M):
            offs_m = m_start + m_off + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_end
            mask = mask_m[:, None] & mask_d[None, :]
            m64 = offs_m.to(tl.int64)[:, None]
            row = m64 * stride

            if IS_GLU:
                v = tl.load(x_ptr + row + d64, mask = mask, other = 0.0).to(tl.float32)
            g = tl.load(x_ptr + row + g_col, mask = mask, other = 0.0).to(tl.float32)

            if HAS_BIAS:
                if IS_GLU:
                    v = v + bv
                g = g + bg

            if HAS_COND:
                crow, in_cond = _cond_index(offs_m, mask_m, mask_d, seq_len, cond_len, mem_len, stride)
                if IS_GLU:
                    v, _ = _load_film(v, offset_ptr, scale_ptr, crow, d64, in_cond, HAS_SCALE)
                g, _ = _load_film(g, offset_ptr, scale_ptr, crow, g_col, in_cond, HAS_SCALE)

            if IS_GLU:
                if HAS_UP_CLAMP:
                    u = _softclamp_fwd(v, b_u, inv_b_u)
                else:
                    u = v
                y = u * _glu_gate_fwd(g, ACT_ID, HAS_GATE_CLAMP, b_g, inv_b_g)
                if HAS_MULT_BIAS:
                    y = y * mb
            else:
                if HAS_GATE_CLAMP:
                    g = _softclamp_fwd(g, b_g, inv_b_g)
                y = _act_fwd(g, ACT_ID)

            if HAS_DROPOUT:
                keep = tl.rand(seed, (m64 * D + d64).to(tl.int32)) >= dropout_p
                y = tl.where(keep, y * inv_keep, 0.0)

            tl.store(out_ptr + m64 * D + d64, y.to(out_ptr.dtype.element_ty), mask = mask)

    @triton.jit(do_not_specialize = ('M', 'chunk_m', 'seq_len', 'cond_len', 'mem_len', 'seed'))
    def _ff_act_bwd_kernel(
        dy_ptr, x_ptr, bias_ptr, scale_ptr, offset_ptr, mult_bias_ptr,
        dx_ptr, db_part_ptr, dscale_ptr, doffset_ptr, dmult_part_ptr,
        M, D, chunk_m, seq_len, cond_len, mem_len,
        b_u, inv_b_u, b_g, inv_b_g, dropout_p, inv_keep, seed,
        IS_GLU: tl.constexpr, ACT_ID: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_COND: tl.constexpr, HAS_SCALE: tl.constexpr,
        HAS_MULT_BIAS: tl.constexpr, HAS_UP_CLAMP: tl.constexpr, HAS_GATE_CLAMP: tl.constexpr,
        HAS_DROPOUT: tl.constexpr, NEED_DX: tl.constexpr, NEED_DBIAS: tl.constexpr,
        NEED_DSCALE: tl.constexpr, NEED_DOFFSET: tl.constexpr, NEED_DMULT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        d64 = offs_d.to(tl.int64)[None, :]

        if IS_GLU:
            stride, g_col, g_col_1d = 2 * D, D + d64, D + offs_d
        else:
            stride, g_col, g_col_1d = D, d64, offs_d

        if HAS_BIAS:
            if IS_GLU:
                bv = tl.load(bias_ptr + offs_d, mask = mask_d, other = 0.0).to(tl.float32)[None, :]
            bg = tl.load(bias_ptr + g_col_1d, mask = mask_d, other = 0.0).to(tl.float32)[None, :]
        if IS_GLU and HAS_MULT_BIAS:
            mb = tl.load(mult_bias_ptr + offs_d, mask = mask_d, other = 1.0).to(tl.float32)[None, :]
        if NEED_DBIAS:
            if IS_GLU:
                acc_db_v = tl.zeros([BLOCK_D], dtype = tl.float32)
            acc_db_g = tl.zeros([BLOCK_D], dtype = tl.float32)
        if IS_GLU and NEED_DMULT:
            acc_dmult = tl.zeros([BLOCK_D], dtype = tl.float32)

        m_start = pid_m * chunk_m
        m_end = tl.minimum(m_start + chunk_m, M)

        for m_off in range(0, chunk_m, BLOCK_M):
            offs_m = m_start + m_off + tl.arange(0, BLOCK_M)
            mask_m = offs_m < m_end
            mask = mask_m[:, None] & mask_d[None, :]
            m64 = offs_m.to(tl.int64)[:, None]
            row = m64 * stride

            dy = tl.load(dy_ptr + m64 * D + d64, mask = mask, other = 0.0).to(tl.float32)
            if HAS_DROPOUT:
                keep = tl.rand(seed, (m64 * D + d64).to(tl.int32)) >= dropout_p
                dy = tl.where(keep, dy * inv_keep, 0.0)

            if IS_GLU:
                v0 = tl.load(x_ptr + row + d64, mask = mask, other = 0.0).to(tl.float32)
            g0 = tl.load(x_ptr + row + g_col, mask = mask, other = 0.0).to(tl.float32)

            if HAS_BIAS:
                if IS_GLU:
                    v0 = v0 + bv
                g0 = g0 + bg

            if HAS_COND:
                crow, in_cond = _cond_index(offs_m, mask_m, mask_d, seq_len, cond_len, mem_len, stride)
                if IS_GLU:
                    v, sc_v = _load_film(v0, offset_ptr, scale_ptr, crow, d64, in_cond, HAS_SCALE)
                g, sc_g = _load_film(g0, offset_ptr, scale_ptr, crow, g_col, in_cond, HAS_SCALE)
            else:
                if IS_GLU:
                    v = v0
                g = g0

            if IS_GLU:
                if HAS_UP_CLAMP:
                    u, du_dv = _softclamp_fwd_bwd(v, b_u, inv_b_u)
                else:
                    u, du_dv = v, 1.0
                a, da_dg = _glu_gate_fwd_bwd(g, ACT_ID, HAS_GATE_CLAMP, b_g, inv_b_g)
                if NEED_DMULT:
                    acc_dmult += tl.sum(tl.where(mask, dy * (u * a), 0.0), axis = 0)
                if HAS_MULT_BIAS:
                    dy_ua = dy * mb
                else:
                    dy_ua = dy
                dv = dy_ua * a * du_dv
                dg = dy_ua * u * da_dg
            else:
                if HAS_GATE_CLAMP:
                    g_in, dg_in = _softclamp_fwd_bwd(g, b_g, inv_b_g)
                else:
                    g_in, dg_in = g, 1.0
                _, da_dg_in = _act_fwd_bwd(g_in, ACT_ID)
                dg = dy * da_dg_in * dg_in

            if HAS_COND:
                if IS_GLU:
                    dv0 = _bwd_film(
                        dv, v0, sc_v, doffset_ptr, dscale_ptr, crow, d64, in_cond,
                        HAS_SCALE, NEED_DOFFSET, NEED_DSCALE,
                    )
                dg0 = _bwd_film(
                    dg, g0, sc_g, doffset_ptr, dscale_ptr, crow, g_col, in_cond,
                    HAS_SCALE, NEED_DOFFSET, NEED_DSCALE,
                )
            else:
                if IS_GLU:
                    dv0 = dv
                dg0 = dg

            if NEED_DX:
                if IS_GLU:
                    tl.store(dx_ptr + row + d64, dv0.to(dx_ptr.dtype.element_ty), mask = mask)
                tl.store(dx_ptr + row + g_col, dg0.to(dx_ptr.dtype.element_ty), mask = mask)

            if NEED_DBIAS:
                if IS_GLU:
                    acc_db_v += tl.sum(tl.where(mask, dv0, 0.0), axis = 0)
                acc_db_g += tl.sum(tl.where(mask, dg0, 0.0), axis = 0)

        d64_1d = offs_d.to(tl.int64)
        if NEED_DBIAS:
            part_row = pid_m.to(tl.int64) * stride
            if IS_GLU:
                tl.store(db_part_ptr + part_row + d64_1d, acc_db_v, mask = mask_d)
            tl.store(db_part_ptr + part_row + g_col_1d.to(tl.int64), acc_db_g, mask = mask_d)
        if IS_GLU and NEED_DMULT:
            tl.store(dmult_part_ptr + pid_m.to(tl.int64) * D + d64_1d, acc_dmult, mask = mask_d)

    @triton.jit(do_not_specialize = ('M', 'seed'))
    def _ff_dropout_mask_kernel(mask_ptr, M, D, dropout_p, seed, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
        offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (offs_m[:, None] < M) & (offs_d[None, :] < D)
        pos = offs_m.to(tl.int64)[:, None] * D + offs_d.to(tl.int64)[None, :]
        tl.store(mask_ptr + pos, (tl.rand(seed, pos.to(tl.int32)) >= dropout_p).to(tl.uint8), mask = mask)

    def _tile(d_inner: int) -> tuple[int, int]:
        block_d = min(1024, max(32, triton.next_power_of_2(d_inner)))
        block_m = 1 if block_d >= 512 else min(8, max(1, 512 // block_d))
        return block_m, block_d

    def _grid_cfg(meta: FFActMeta, need_reduce: bool) -> tuple[int, int, int, int]:
        block_m, block_d = _tile(meta.d_inner)
        chunk_m, _ = pick_chunk_m(meta.m_tok, meta.d_inner, need_reduce = need_reduce)
        chunk_m = ceil_div(chunk_m, block_m) * block_m
        return block_m, block_d, chunk_m, ceil_div(meta.m_tok, chunk_m)

    def _kernel_meta(meta: FFActMeta, block_m: int, block_d: int) -> dict:
        return dict(
            IS_GLU = meta.glu,
            ACT_ID = meta.act_id,
            HAS_BIAS = meta.has_bias,
            HAS_COND = meta.has_cond,
            HAS_SCALE = meta.has_scale,
            HAS_MULT_BIAS = meta.has_mult,
            HAS_UP_CLAMP = meta.b_u > 0.0,
            HAS_GATE_CLAMP = meta.b_g > 0.0,
            HAS_DROPOUT = meta.dropout_p > 0.0,
            BLOCK_M = block_m,
            BLOCK_D = block_d,
        )

    # launchers & autograd

    def _launch_fwd(bufs, out: Tensor, meta: FFActMeta):
        block_m, block_d, chunk_m, num_chunks = _grid_cfg(meta, need_reduce = False)
        grid = (num_chunks, ceil_div(meta.d_inner, block_d))

        _ff_act_fwd_kernel[grid](
            *bufs, out,
            meta.m_tok, meta.d_inner, chunk_m, meta.seq_len, meta.cond_len, meta.mem_len,
            *meta.scalar_cfg, meta.seed,
            **_kernel_meta(meta, block_m, block_d),
        )

    def _launch_bwd(dy_2d: Tensor, bufs, dummy_t: Tensor, dummy_f32: Tensor, meta: FFActMeta, needs):
        need_dx, need_dbias, need_dscale, need_doffset, need_dmult = needs
        block_m, block_d, chunk_m, num_chunks = _grid_cfg(meta, need_reduce = need_dbias or need_dmult)
        outs = alloc_bwd_outputs(dy_2d.device, dy_2d.dtype, meta, num_chunks, needs, dummy_t, dummy_f32)
        grid = (num_chunks, ceil_div(meta.d_inner, block_d))

        _ff_act_bwd_kernel[grid](
            dy_2d, *bufs, *outs,
            meta.m_tok, meta.d_inner, chunk_m, meta.seq_len, meta.cond_len, meta.mem_len,
            *meta.scalar_cfg, meta.seed,
            **_kernel_meta(meta, block_m, block_d),
            NEED_DX = need_dx,
            NEED_DBIAS = need_dbias,
            NEED_DSCALE = need_dscale,
            NEED_DOFFSET = need_doffset,
            NEED_DMULT = need_dmult,
        )
        return *outs, num_chunks

    def _dropout_mask(meta: FFActMeta, device: torch.device) -> Tensor:
        mask = torch.empty((meta.m_tok, meta.d_inner), device = device, dtype = torch.uint8)
        if meta.m_tok > 0:
            bm, bd = _tile(meta.d_inner)
            _ff_dropout_mask_kernel[(ceil_div(meta.m_tok, bm), ceil_div(meta.d_inner, bd))](
                mask, meta.m_tok, meta.d_inner, float(meta.dropout_p), meta.seed, BLOCK_M = bm, BLOCK_D = bd,
            )
        return mask.bool().view(*meta.lead, meta.d_inner)

    _TritonFeedForwardActFn = make_ff_act_autograd_fn(_launch_fwd, _launch_bwd, _dropout_mask)

# entry points

def triton_feedforward_act(
    x: Tensor,
    bias: Tensor | None = None,
    *,
    glu: bool = True,
    scale: Tensor | None = None,
    offset: Tensor | None = None,
    mult_bias: Tensor | None = None,
    act_id: int = FF_ACT_SILU,
    up_softclamp: float = 0.0,
    gate_softclamp: float = 0.0,
    softclamp_value: float = 0.0,
    dropout_p: float = 0.0,
    seed: int | None = None,
) -> Tensor:
    assert_triton_feedforward_available()
    assert can_use_triton_feedforward(
        x, glu = glu, bias = bias, scale = scale, offset = offset, mult_bias = mult_bias,
        act_id = act_id, up_softclamp = up_softclamp, gate_softclamp = gate_softclamp,
        softclamp_value = softclamp_value, dropout_p = dropout_p,
    ), f'triton_feedforward unsupported inputs (device={x.device}, dtype={x.dtype}, shape={tuple(x.shape)}, glu={glu}, act_id={act_id})'

    return _TritonFeedForwardActFn.apply(
        x, bias, scale, offset, mult_bias, glu, act_id,
        float(up_softclamp), float(gate_softclamp), float(softclamp_value),
        float(dropout_p), sample_dropout_seed(dropout_p, seed),
    )

def triton_feedforward(
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
    *,
    deep_embed: Tensor | None = None,
    **kwargs,
) -> Tensor:
    return run_feedforward(triton_feedforward_act, x, w_in, w_out, b_in, b_out, deep_embed = deep_embed, **kwargs)
