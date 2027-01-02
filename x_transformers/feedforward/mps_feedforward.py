from __future__ import annotations

import threading
from functools import lru_cache

import torch
from torch import Tensor

from torch_einops_utils.shape import exists

from x_transformers.feedforward.ff_utils import (
    FF_ACT_SILU,
    FFActMeta,
    alloc_bwd_outputs,
    check_ff_act_common,
    make_ff_act_autograd_fn,
    pick_chunk_m,
    run_feedforward,
    sample_dropout_seed,
)

# constants

DTYPE_TO_MSL = {
    torch.float32:  'float',
    torch.float16:  'half',
    torch.bfloat16: 'bfloat',
}

_FLAG_NAMES = (
    'is_glu', 'has_bias', 'has_cond', 'has_scale', 'has_mult_bias',
    'has_up_clamp', 'has_gate_clamp', 'has_dropout',
    'need_dx', 'need_dbias', 'need_dscale', 'need_doffset', 'need_dmult',
)

_COMPILE_LOCK = threading.Lock()
_BF16_OK: bool | None = None

# availability

def is_mps_feedforward_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def assert_mps_feedforward_available():
    assert is_mps_feedforward_available(), 'MPS with torch.mps.compile_shader is required for MPS fused feedforward'

def _mps_dtype_supported(dtype: torch.dtype) -> bool:
    global _BF16_OK

    if dtype not in DTYPE_TO_MSL or not is_mps_feedforward_available():
        return False

    if dtype != torch.bfloat16:
        return True

    if not exists(_BF16_OK):
        with _COMPILE_LOCK:
            if not exists(_BF16_OK):
                try:
                    torch.mps.compile_shader(
                        '#include <metal_stdlib>\nusing namespace metal;\n'
                        'kernel void _bf16_probe(device bfloat* p [[buffer(0)]]) { p[0] = (bfloat)0.0f; }\n'
                    )
                    _BF16_OK = True
                except Exception:
                    _BF16_OK = False

    return bool(_BF16_OK)

def can_use_mps_feedforward(x: Tensor, **kwargs) -> bool:
    return x.device.type == 'mps' and _mps_dtype_supported(x.dtype) and check_ff_act_common(x, **kwargs)

# metal kernels

def _build_metal_source(msl_type: str) -> str:
    flag_defs = '\n'.join(f'constant uint F_{name.upper()} = {1 << (i + 4)}u;' for i, name in enumerate(_FLAG_NAMES))
    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {msl_type};
{flag_defs}

constant float INV_SQRT2      = 0.7071067811865475f;
constant float INV_SQRT2PI    = 0.3989422804014327f;
constant float SQRT_2_OVER_PI = 0.7978845608028654f;

static inline bool has_flag(uint flags, uint bit) {{
    return (flags & bit) != 0u;
}}

static inline float stable_sigmoid(float g) {{
    if (g >= 0.0f) return 1.0f / (1.0f + exp(-g));
    float eg = exp(g);
    return eg / (1.0f + eg);
}}

static inline float stable_tanh(float x) {{
    float ax = fabs(x);
    if (ax >= 20.0f) return copysign(1.0f, x);
    float e = exp(-2.0f * ax);
    return copysign((1.0f - e) / (1.0f + e), x);
}}

static inline float softclamp_fwd(float x, float b, float inv_b) {{
    return stable_tanh(x * inv_b) * b;
}}

static inline void softclamp_fwd_bwd(float x, float b, float inv_b, thread float& y, thread float& dy) {{
    float t = stable_tanh(x * inv_b);
    y = t * b;
    dy = 1.0f - t * t;
}}

static inline float erf_approx(float x) {{
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return copysign(1.0f - poly * exp(-ax * ax), x);
}}

static inline float norm_cdf(float g) {{
    return 0.5f * (1.0f + erf_approx(g * INV_SQRT2));
}}

static inline float norm_pdf(float g) {{
    return (fabs(g) > 20.0f) ? 0.0f : (INV_SQRT2PI * exp(-0.5f * g * g));
}}

static inline float philox_u01(uint seed, ulong idx) {{
    uint c0 = (uint)(idx & 0xFFFFFFFFul), c1 = (uint)(idx >> 32), k = seed;
    for (int r = 0; r < 10; r++) {{
        uint lo = c0 * 0xD256D193u, hi = mulhi(c0, 0xD256D193u);
        c0 = hi ^ k ^ c1;
        c1 = lo;
        k += 0x9E3779B9u;
    }}
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}}

static inline float act_fwd(float g, uint act_id) {{
    switch (act_id) {{
        case 0u: return g * stable_sigmoid(g);
        case 1u: return g * norm_cdf(g);
        case 2u: {{
            if (fabs(g) > 20.0f) return 0.5f * g * (1.0f + copysign(1.0f, g));
            return 0.5f * g * (1.0f + stable_tanh(SQRT_2_OVER_PI * (g + 0.044715f * g * g * g)));
        }}
        case 3u: {{ float r = max(g, 0.0f); return r * r; }}
        case 4u: return max(g, 0.0f);
        case 5u: return stable_sigmoid(g);
        default: return g;
    }}
}}

static inline void act_fwd_bwd(float g, uint act_id, thread float& a, thread float& da) {{
    switch (act_id) {{
        case 0u: {{
            float sig = stable_sigmoid(g);
            a = g * sig;
            da = sig * (1.0f + g * (1.0f - sig));
            return;
        }}
        case 1u: {{
            float cdf = norm_cdf(g);
            a = g * cdf;
            da = cdf + ((fabs(g) > 20.0f) ? 0.0f : (g * norm_pdf(g)));
            return;
        }}
        case 2u: {{
            if (fabs(g) > 20.0f) {{
                float t = copysign(1.0f, g);
                a = 0.5f * g * (1.0f + t);
                da = 0.5f * (1.0f + t);
                return;
            }}
            float g2 = g * g;
            float t = stable_tanh(SQRT_2_OVER_PI * (g + 0.044715f * g * g2));
            float dt = (1.0f - t * t) * SQRT_2_OVER_PI * (1.0f + 0.134145f * g2);
            a = 0.5f * g * (1.0f + t);
            da = 0.5f * (1.0f + t) + 0.5f * g * dt;
            return;
        }}
        case 3u: {{
            float r = max(g, 0.0f);
            a = r * r;
            da = 2.0f * r;
            return;
        }}
        case 4u: {{
            bool pos = g > 0.0f;
            a = pos ? g : 0.0f;
            da = pos ? 1.0f : 0.0f;
            return;
        }}
        case 5u: {{
            float sig = stable_sigmoid(g);
            a = sig;
            da = sig * (1.0f - sig);
            return;
        }}
        default: {{
            a = g;
            da = 1.0f;
            return;
        }}
    }}
}}

static inline float glu_gate_fwd(float g, uint act_id, bool clamped, float b_g, float inv_b_g) {{
    if (!clamped) return act_fwd(g, act_id);
    float gs = softclamp_fwd(g, b_g, inv_b_g);
    float nl = (act_id == 0u) ? stable_sigmoid(g) : norm_cdf(g);
    return gs * nl;
}}

static inline void glu_gate_fwd_bwd(float g, uint act_id, bool clamped, float b_g, float inv_b_g, thread float& a, thread float& da) {{
    if (!clamped) {{ act_fwd_bwd(g, act_id, a, da); return; }}
    float gs, dgs;
    softclamp_fwd_bwd(g, b_g, inv_b_g, gs, dgs);
    if (act_id == 0u) {{
        float sig = stable_sigmoid(g);
        a = gs * sig;
        da = dgs * sig + gs * sig * (1.0f - sig);
        return;
    }}
    float cdf = norm_cdf(g);
    a = gs * cdf;
    da = dgs * cdf + gs * norm_pdf(g);
}}

kernel void ff_act_fwd(
    device const T* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* offset [[buffer(3)]],
    device const float* mult_bias [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant ulong4& dims0 [[buffer(6)]],
    constant ulong4& dims1 [[buffer(7)]],
    constant float4& f_cfg [[buffer(8)]],
    constant float4& d_cfg [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, chunk = (ulong)gid.y;
    const ulong M = dims0.x, D = dims0.y, chunk_m = dims0.z, seq_len = dims0.w;
    const ulong m_start = chunk * chunk_m;
    if (d >= D || m_start >= M) return;
    const ulong m_end = min(m_start + chunk_m, M);

    const ulong cond_len = dims1.x, mem_len = dims1.y;
    const uint flags = (uint)dims1.z, seed = (uint)dims1.w, act_id = flags & 0xFu;
    const float b_u = f_cfg.x, inv_b_u = f_cfg.y, b_g = f_cfg.z, inv_b_g = f_cfg.w;
    const float dropout_p = d_cfg.x, inv_keep = d_cfg.y;

    const bool is_glu         = has_flag(flags, F_IS_GLU);
    const bool has_bias       = has_flag(flags, F_HAS_BIAS);
    const bool has_cond       = has_flag(flags, F_HAS_COND);
    const bool has_scale      = has_flag(flags, F_HAS_SCALE);
    const bool has_up_clamp   = has_flag(flags, F_HAS_UP_CLAMP);
    const bool has_gate_clamp = has_flag(flags, F_HAS_GATE_CLAMP);
    const bool has_dropout    = has_flag(flags, F_HAS_DROPOUT);

    const ulong stride = is_glu ? (2ul * D) : D;
    const ulong g_col = is_glu ? (D + d) : d;
    const float bv = (is_glu && has_bias) ? bias[d] : 0.0f;
    const float bg = has_bias ? bias[g_col] : 0.0f;
    const float mb = (is_glu && has_flag(flags, F_HAS_MULT_BIAS)) ? mult_bias[d] : 1.0f;

    for (ulong m = m_start; m < m_end; m++) {{
        const ulong row = m * stride;
        float v = is_glu ? ((float)x[row + d] + bv) : 1.0f;
        float g = (float)x[row + g_col] + bg;

        if (has_cond) {{
            const ulong b = m / seq_len, s = m - b * seq_len;
            if (s >= mem_len) {{
                const ulong crow = (b * cond_len + (s - mem_len)) * stride;
                if (has_scale) {{
                    if (is_glu) v *= (1.0f + scale[crow + d]);
                    g *= (1.0f + scale[crow + g_col]);
                }}
                if (is_glu) v += offset[crow + d];
                g += offset[crow + g_col];
            }}
        }}

        float y;
        if (is_glu) {{
            const float u = has_up_clamp ? softclamp_fwd(v, b_u, inv_b_u) : v;
            y = u * glu_gate_fwd(g, act_id, has_gate_clamp, b_g, inv_b_g) * mb;
        }} else {{
            if (has_gate_clamp) g = softclamp_fwd(g, b_g, inv_b_g);
            y = act_fwd(g, act_id);
        }}

        if (has_dropout) y = (philox_u01(seed, m * D + d) >= dropout_p) ? (y * inv_keep) : 0.0f;
        out[m * D + d] = (T)y;
    }}
}}

kernel void ff_act_bwd(
    device const T* dy [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device const float* offset [[buffer(4)]],
    device const float* mult_bias [[buffer(5)]],
    device T* dx [[buffer(6)]],
    device float* db_part [[buffer(7)]],
    device float* dscale [[buffer(8)]],
    device float* doffset [[buffer(9)]],
    device float* dmult_part [[buffer(10)]],
    constant ulong4& dims0 [[buffer(11)]],
    constant ulong4& dims1 [[buffer(12)]],
    constant float4& f_cfg [[buffer(13)]],
    constant float4& d_cfg [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, chunk = (ulong)gid.y;
    const ulong M = dims0.x, D = dims0.y, chunk_m = dims0.z, seq_len = dims0.w;
    const ulong m_start = chunk * chunk_m;
    if (d >= D || m_start >= M) return;
    const ulong m_end = min(m_start + chunk_m, M);

    const ulong cond_len = dims1.x, mem_len = dims1.y;
    const uint flags = (uint)dims1.z, seed = (uint)dims1.w, act_id = flags & 0xFu;
    const float b_u = f_cfg.x, inv_b_u = f_cfg.y, b_g = f_cfg.z, inv_b_g = f_cfg.w;
    const float dropout_p = d_cfg.x, inv_keep = d_cfg.y;

    const bool is_glu         = has_flag(flags, F_IS_GLU);
    const bool has_bias       = has_flag(flags, F_HAS_BIAS);
    const bool has_cond       = has_flag(flags, F_HAS_COND);
    const bool has_scale      = has_flag(flags, F_HAS_SCALE);
    const bool has_up_clamp   = has_flag(flags, F_HAS_UP_CLAMP);
    const bool has_gate_clamp = has_flag(flags, F_HAS_GATE_CLAMP);
    const bool has_dropout    = has_flag(flags, F_HAS_DROPOUT);
    const bool need_dx        = has_flag(flags, F_NEED_DX);
    const bool need_dbias     = has_flag(flags, F_NEED_DBIAS);
    const bool need_dscale    = has_flag(flags, F_NEED_DSCALE);
    const bool need_doffset   = has_flag(flags, F_NEED_DOFFSET);
    const bool need_dmult     = has_flag(flags, F_NEED_DMULT);

    const ulong stride = is_glu ? (2ul * D) : D;
    const ulong g_col = is_glu ? (D + d) : d;
    const float bv = (is_glu && has_bias) ? bias[d] : 0.0f;
    const float bg = has_bias ? bias[g_col] : 0.0f;
    const float mb = (is_glu && has_flag(flags, F_HAS_MULT_BIAS)) ? mult_bias[d] : 1.0f;

    float acc_db_v = 0.0f, acc_db_g = 0.0f, acc_dmult = 0.0f;

    for (ulong m = m_start; m < m_end; m++) {{
        const ulong row = m * stride;
        const float v0 = is_glu ? ((float)x[row + d] + bv) : 0.0f;
        const float g0 = (float)x[row + g_col] + bg;

        float v = v0, g = g0, sc_v = 1.0f, sc_g = 1.0f;
        ulong crow = 0ul;
        bool in_cond = false;

        if (has_cond) {{
            const ulong b = m / seq_len, s = m - b * seq_len;
            if (s >= mem_len) {{
                in_cond = true;
                crow = (b * cond_len + (s - mem_len)) * stride;
                if (has_scale) {{
                    if (is_glu) sc_v = 1.0f + scale[crow + d];
                    sc_g = 1.0f + scale[crow + g_col];
                }}
                if (is_glu) v = v0 * sc_v + offset[crow + d];
                g = g0 * sc_g + offset[crow + g_col];
            }}
        }}

        float dy_val = (float)dy[m * D + d];
        if (has_dropout) dy_val = (philox_u01(seed, m * D + d) >= dropout_p) ? (dy_val * inv_keep) : 0.0f;

        float dv = 0.0f, dg = 0.0f;
        if (is_glu) {{
            float u = v, du_dv = 1.0f;
            if (has_up_clamp) softclamp_fwd_bwd(v, b_u, inv_b_u, u, du_dv);
            float a, da_dg;
            glu_gate_fwd_bwd(g, act_id, has_gate_clamp, b_g, inv_b_g, a, da_dg);
            if (need_dmult) acc_dmult += dy_val * (u * a);
            const float dy_ua = dy_val * mb;
            dv = dy_ua * a * du_dv;
            dg = dy_ua * u * da_dg;
        }} else {{
            float g_in = g, dg_in = 1.0f;
            if (has_gate_clamp) softclamp_fwd_bwd(g, b_g, inv_b_g, g_in, dg_in);
            float a, da;
            act_fwd_bwd(g_in, act_id, a, da);
            dg = dy_val * da * dg_in;
        }}

        float dv0 = dv, dg0 = dg;
        if (in_cond) {{
            if (need_doffset) {{
                if (is_glu) doffset[crow + d] = dv;
                doffset[crow + g_col] = dg;
            }}
            if (has_scale) {{
                if (need_dscale) {{
                    if (is_glu) dscale[crow + d] = dv * v0;
                    dscale[crow + g_col] = dg * g0;
                }}
                if (is_glu) dv0 = dv * sc_v;
                dg0 = dg * sc_g;
            }}
        }}

        if (need_dx) {{
            if (is_glu) dx[row + d] = (T)dv0;
            dx[row + g_col] = (T)dg0;
        }}
        if (need_dbias) {{
            if (is_glu) acc_db_v += dv0;
            acc_db_g += dg0;
        }}
    }}

    if (need_dbias) {{
        if (is_glu) db_part[chunk * stride + d] = acc_db_v;
        db_part[chunk * stride + g_col] = acc_db_g;
    }}
    if (need_dmult) dmult_part[chunk * D + d] = acc_dmult;
}}

kernel void ff_dropout_mask(
    device uchar* mask_out [[buffer(0)]],
    constant ulong4& dims [[buffer(1)]],
    constant float4& cfg [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {{
    const ulong d = (ulong)gid.x, m = (ulong)gid.y;
    const ulong M = dims.x, D = dims.y;
    const uint seed = (uint)dims.z;
    const float dropout_p = cfg.x;
    if (d >= D || m >= M) return;
    mask_out[m * D + d] = (philox_u01(seed, m * D + d) >= dropout_p) ? (uchar)1 : (uchar)0;
}}
"""

@lru_cache(maxsize = 4)
def _compile_lib(dtype: torch.dtype):
    with _COMPILE_LOCK:
        return torch.mps.compile_shader(_build_metal_source(DTYPE_TO_MSL[dtype]))

def _group_size(nx: int, ny: int) -> tuple[int, int, int]:
    gx = min(256, max(1, nx))
    return (gx, min(max(1, 256 // gx), max(1, ny)), 1)

def _pack_flags(meta: FFActMeta, needs = (False,) * 5) -> int:
    bits = (
        meta.glu, meta.has_bias, meta.has_cond, meta.has_scale, meta.has_mult,
        meta.b_u > 0.0, meta.b_g > 0.0, meta.dropout_p > 0.0, *needs,
    )
    return (meta.act_id & 0xF) | sum((1 << (i + 4)) for i, on in enumerate(bits) if on)

def _metal_args(meta: FFActMeta, chunk_m: int, needs = (False,) * 5) -> tuple:
    b_u, inv_b_u, b_g, inv_b_g, dp, inv_keep = meta.scalar_cfg
    return (
        (meta.m_tok, meta.d_inner, chunk_m, meta.seq_len),
        (meta.cond_len, meta.mem_len, _pack_flags(meta, needs), meta.seed),
        (b_u, inv_b_u, b_g, inv_b_g),
        (dp, inv_keep, 0.0, 0.0),
    )

# launchers & autograd

def _launch_fwd(bufs, out: Tensor, meta: FFActMeta):
    chunk_m, num_chunks = pick_chunk_m(meta.m_tok, meta.d_inner, need_reduce = False)
    _compile_lib(out.dtype).ff_act_fwd(
        *bufs, out, *_metal_args(meta, chunk_m),
        threads = (meta.d_inner, num_chunks, 1),
        group_size = _group_size(meta.d_inner, num_chunks),
    )

def _launch_bwd(dy_2d: Tensor, bufs, dummy_t: Tensor, dummy_f32: Tensor, meta: FFActMeta, needs):
    _, need_dbias, _, _, need_dmult = needs
    chunk_m, num_chunks = pick_chunk_m(meta.m_tok, meta.d_inner, need_reduce = need_dbias or need_dmult)
    outs = alloc_bwd_outputs(dy_2d.device, dy_2d.dtype, meta, num_chunks, needs, dummy_t, dummy_f32)
    _compile_lib(dy_2d.dtype).ff_act_bwd(
        dy_2d, *bufs, *outs, *_metal_args(meta, chunk_m, needs),
        threads = (meta.d_inner, num_chunks, 1),
        group_size = _group_size(meta.d_inner, num_chunks),
    )
    return *outs, num_chunks

def _dropout_mask(meta: FFActMeta, device: torch.device) -> Tensor:
    mask = torch.empty((meta.m_tok, meta.d_inner), device = device, dtype = torch.uint8)
    if meta.m_tok > 0:
        _compile_lib(torch.float32).ff_dropout_mask(
            mask,
            (meta.m_tok, meta.d_inner, meta.seed, 0),
            (float(meta.dropout_p), 0.0, 0.0, 0.0),
            threads = (meta.d_inner, meta.m_tok, 1),
            group_size = _group_size(meta.d_inner, meta.m_tok),
        )
    return mask.bool().view(*meta.lead, meta.d_inner)

_MPSFeedForwardActFn = make_ff_act_autograd_fn(_launch_fwd, _launch_bwd, _dropout_mask)

# entry points

def mps_feedforward_act(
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
    assert_mps_feedforward_available()
    assert can_use_mps_feedforward(
        x, glu = glu, bias = bias, scale = scale, offset = offset, mult_bias = mult_bias,
        act_id = act_id, up_softclamp = up_softclamp, gate_softclamp = gate_softclamp,
        softclamp_value = softclamp_value, dropout_p = dropout_p,
    ), f'mps_feedforward unsupported inputs (device={x.device}, dtype={x.dtype}, shape={tuple(x.shape)}, glu={glu}, act_id={act_id})'

    return _MPSFeedForwardActFn.apply(
        x, bias, scale, offset, mult_bias, glu, act_id,
        float(up_softclamp), float(gate_softclamp), float(softclamp_value),
        float(dropout_p), sample_dropout_seed(dropout_p, seed),
    )

def mps_feedforward(
    x: Tensor,
    w_in: Tensor,
    w_out: Tensor,
    b_in: Tensor | None = None,
    b_out: Tensor | None = None,
    *,
    deep_embed: Tensor | None = None,
    **kwargs,
) -> Tensor:
    return run_feedforward(mps_feedforward_act, x, w_in, w_out, b_in, b_out, deep_embed = deep_embed, **kwargs)
