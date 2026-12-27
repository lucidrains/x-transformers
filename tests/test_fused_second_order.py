import pytest
param = pytest.mark.parametrize

import torch
from torch.autograd import forward_ad as fwAD

from x_transformers import Decoder, TransformerWrapper
from x_transformers.attend.flash_utils import (
    apply_pos_emb_fallback,
    default_score_scale,
    materialize_rel_proj_bias,
    resolve_cog_signed_spec,
    split_cog_sign_mag,
)
from x_transformers.attend.learned_distance_mlp import LearnedDistanceMLP, torch_fusable_pairwise
from x_transformers.attend.lucid import lucid_precondition_torch
from x_transformers.attend.mps_flash import (
    is_mps_flash_available,
    mps_flash_attention,
    mps_lucid_precondition,
)
from x_transformers.attend.mps_learned_distance import (
    is_mps_learned_distance_available,
    mps_learned_distance_flash_attention,
)
from x_transformers.attend.triton_flash import (
    is_triton_flash_available,
    is_triton_interpret,
    triton_flash_attention,
    triton_lucid_precondition,
)
from x_transformers.attend.triton_learned_distance import (
    is_triton_learned_distance_available,
    triton_learned_distance_flash_attention,
)
from x_transformers.spaces import (
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_MINKOWSKI,
    DIST_MODE_EUCLIDEAN,
    DIST_MODE_EUCLIDEAN_SQ,
    DIST_MODE_MINKOWSKI_GEOD,
    DIST_MODE_MINKOWSKI_SIM,
    DIST_MODE_MINKOWSKI_SQ,
    FusedPairwiseDistance,
    torch_pairwise_distance,
)

# Available backends on this host

BACKENDS = []
if is_mps_flash_available():
    BACKENDS.append(('mps', torch.device('mps')))
if is_triton_flash_available():
    triton_dev = torch.device('cuda') if torch.cuda.is_available() else (
        torch.device('xpu') if (hasattr(torch, 'xpu') and torch.xpu.is_available()) else torch.device('cpu')
    )
    BACKENDS.append(('triton', triton_dev))

BACKEND_IDS = [b for b, _ in BACKENDS]

# Core parity assertion:
# Enforces parity between 1st-order fast backward (non-second-order path),
# create_graph=True 1st-order backward, double backward (rev-over-rev),
# torch.func.jvp (detached params, as in self-play-pretrain-zero-data),
# forward_ad.dual_level(), jvp(vjp) HVP, grad(jvp) HVP, and pure-PyTorch reference.

def _assert_close(a, b, *, atol, rtol, label):
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), f'non-finite in {label}'
    assert torch.allclose(a.float(), b.float(), atol = atol, rtol = rtol), (
        f'{label} mismatch: max diff {(a - b).abs().max().item()}'
    )

def assert_ad_parity(fn_fused, fn_ref, primals, *, atol = 2e-3, rtol = 2e-3, check_ref = True):
    tangents = tuple(torch.randn_like(p) * 0.25 for p in primals)
    y_probe = fn_ref(*primals) if check_ref else fn_fused(*primals)
    g_out = torch.randn_like(y_probe) * 0.4
    v_dirs = tuple(torch.randn_like(p) * 0.25 for p in primals)
    ps_det = tuple(p.detach().clone() for p in primals)

    def run_bwd1(fn, create_graph = False):
        ps = tuple(p.detach().clone().requires_grad_(True) for p in primals)
        y = fn(*ps)
        return y, torch.autograd.grad(y, ps, g_out, create_graph = create_graph)

    def run_double_bwd(fn):
        ps = tuple(p.detach().clone().requires_grad_(True) for p in primals)
        go = g_out.detach().clone().requires_grad_(True)
        g1 = torch.autograd.grad(fn(*ps), ps, go, create_graph = True)
        return torch.autograd.grad(sum((g * v).sum() for g, v in zip(g1, v_dirs)), (*ps, go))

    def run_fwad(fn):
        with fwAD.dual_level():
            duals = tuple(fwAD.make_dual(p.detach().clone(), t.detach().clone()) for p, t in zip(primals, tangents))
            return fwAD.unpack_dual(fn(*duals))

    def run_hvp_fr(fn, dirs):
        return torch.func.jvp(lambda *args: torch.func.vjp(fn, *args)[1](g_out), ps_det, dirs)[1]

    def run_hvp_rf(fn, dirs):
        return torch.func.grad(
            lambda *args: (torch.func.jvp(fn, args, dirs)[1] * g_out).sum(),
            argnums = tuple(range(len(primals)))
        )(*ps_det)

    # 1. Fast 1st-order path (non-second-order) vs create_graph=True
    y_fast, g_fast = run_bwd1(fn_fused, create_graph = False)
    y_cg, g_cg = run_bwd1(fn_fused, create_graph = True)
    _assert_close(y_fast, y_cg, atol = atol, rtol = rtol, label = 'fwd fast vs create_graph')
    for i, (gf, gc) in enumerate(zip(g_fast, g_cg)):
        _assert_close(gf, gc, atol = atol, rtol = rtol, label = f'bwd1 fast vs create_graph[{i}]')

    # 2. Higher-order modes: double backward, torch.func.jvp (detached), fwAD, jvp(vjp), grad(jvp)
    h_fused = run_double_bwd(fn_fused)
    y_jf, ty_jf = torch.func.jvp(fn_fused, ps_det, tangents)
    pf, tf = run_fwad(fn_fused)

    if not check_ref:
        _assert_close(pf, y_jf, atol = atol, rtol = rtol, label = 'fwAD primal vs torch.func.jvp')
        _assert_close(tf, ty_jf, atol = atol, rtol = rtol, label = 'fwAD tangent vs torch.func.jvp')
        hvp_fr, hvp_rf = run_hvp_fr(fn_fused, v_dirs), run_hvp_rf(fn_fused, v_dirs)
        for i, (hr, hf, hrf) in enumerate(zip(h_fused[:-1], hvp_fr, hvp_rf)):
            _assert_close(hr, hf, atol = atol * 2, rtol = rtol * 2, label = f'double_bwd vs jvp(vjp)[{i}]')
            _assert_close(hr, hrf, atol = atol * 2, rtol = rtol * 2, label = f'double_bwd vs grad(jvp)[{i}]')
        return

    # 3. Parity against pure-PyTorch reference across all modes
    y_ref, g_ref = run_bwd1(fn_ref, create_graph = True)
    _assert_close(y_fast, y_ref, atol = atol, rtol = rtol, label = 'fwd')
    for i, (gf, gr) in enumerate(zip(g_fast, g_ref)):
        _assert_close(gf, gr, atol = atol, rtol = rtol, label = f'bwd1[{i}]')

    for i, (hc, hr) in enumerate(zip(h_fused, run_double_bwd(fn_ref))):
        _assert_close(hc, hr, atol = atol * 2, rtol = rtol * 2, label = f'double_bwd[{i}]')

    y_jr, ty_jr = torch.func.jvp(fn_ref, ps_det, tangents)
    _assert_close(y_jf, y_jr, atol = atol, rtol = rtol, label = 'torch.func.jvp primal')
    _assert_close(ty_jf, ty_jr, atol = atol, rtol = rtol, label = 'torch.func.jvp tangent')

    pr, tr = run_fwad(fn_ref)
    _assert_close(pf, pr, atol = atol, rtol = rtol, label = 'fwAD primal')
    _assert_close(tf, tr, atol = atol, rtol = rtol, label = 'fwAD tangent')

    for i, (hf, hr) in enumerate(zip(run_hvp_fr(fn_fused, tangents), run_hvp_fr(fn_ref, tangents))):
        _assert_close(hf, hr, atol = atol * 2, rtol = rtol * 2, label = f'jvp(vjp)[{i}]')

    for i, (a, b) in enumerate(zip(run_hvp_rf(fn_fused, tangents), run_hvp_rf(fn_ref, tangents))):
        _assert_close(a, b, atol = atol * 2, rtol = rtol * 2, label = f'grad(jvp)[{i}]')

# Pure-PyTorch references

def _expand_4d_bias(bias):
    if bias is None:
        return None
    b = bias.float()
    return b[None, None] if b.ndim == 2 else (b[None] if b.ndim == 3 else b)

def _expand_kv_heads(t, heads, gqa_mod_layout):
    kv_heads = t.shape[1]
    if kv_heads == heads:
        return t
    g = heads // kv_heads
    return t.repeat(1, g, 1, 1) if gqa_mod_layout else t.repeat_interleave(g, dim = 1)

def _ref_attend_from_sim(
    sim, v32, *,
    causal = False, key_mask = None, attn_mask = None, softclamp_value = None,
    sink_logits = None, window_size = None, cog_signed = False,
    post_talking_heads = None, ps_scale = None
):
    b, h, nq, nk = sim.shape
    device = sim.device

    if softclamp_value is not None and softclamp_value > 0:
        sim = torch.tanh(sim / softclamp_value) * softclamp_value

    m = torch.ones((b, h, nq, nk), dtype = torch.bool, device = device)
    if causal or (window_size is not None and window_size > 0):
        i = torch.arange(nq, device = device)[:, None]
        j = torch.arange(nk, device = device)[None, :]
        if causal:
            m = m & (j <= i + (nk - nq))
        if window_size is not None and window_size > 0:
            m = m & (j >= i + (nk - nq) - window_size + 1)
    if key_mask is not None:
        m = m & key_mask[:, None, None, :]
    if attn_mask is not None:
        am = attn_mask
        if am.ndim == 2:
            am = am[None, None]
        elif am.ndim == 3:
            am = am[:, None] if am.shape[0] == b else am[None, :]
        m = m & am

    enabled_cog, cog_mask = resolve_cog_signed_spec(cog_signed, heads = h)
    cog_m4 = cog_mask.to(device).view(1, h, 1, 1) if (enabled_cog and cog_mask is not None) else None
    sign, mag = split_cog_sign_mag(sim, cog_m4) if enabled_cog else (None, sim)
    mag = mag.masked_fill(~m, float('-inf'))

    if sink_logits is not None:
        sk = sink_logits.float()
        sk = sk.view(1, h, 1, 1).expand(b, h, nq, 1) if sk.ndim == 1 else sk.unsqueeze(-1)
        sk_mag = split_cog_sign_mag(sk, cog_m4)[1] if enabled_cog else sk
        p = torch.softmax(torch.cat((mag, sk_mag), dim = -1), dim = -1)[..., :-1]
    else:
        row_has = m.any(dim = -1, keepdim = True)
        p = torch.softmax(mag.masked_fill(~row_has, 0.0), dim = -1) * row_has

    if enabled_cog:
        p = p * sign.masked_fill(~m, 0.0)
    if post_talking_heads is not None:
        p = torch.einsum('uv,bvij->buij', post_talking_heads.float().reshape(h, h), p)
    if ps_scale is not None:
        p = p * ps_scale

    return torch.einsum('bhij,bhjd->bhid', p, v32)

def ref_flash_attention(
    q, k, v, *,
    causal = False, scale = None, key_mask = None, attn_mask = None, attn_bias = None,
    softclamp_value = None, sink_logits = None, window_size = None,
    gqa_mod_layout = False, pre_talking_heads = None, post_talking_heads = None,
    pre_scale_post_talking_heads = None, l2_distance = False,
    l2_distance_antipodal = False, minkowski_curvature = None,
    minkowski_geodesic = False, minkowski_antipodal = False,
    cog_signed = False, rotary_pos_emb = None, polar_pos_emb = None,
    rel_proj_pos_bias = None, pos_emb_prefix_kv = 0
):
    b, h, nq, d = q.shape
    nk = k.shape[2]
    q32, k32, v32 = q.float(), k.float(), v.float()
    bias = _expand_4d_bias(attn_bias)

    q32, k32, bias = apply_pos_emb_fallback(
        q32, k32, bias, rotary_pos_emb, None, polar_pos_emb, rel_proj_pos_bias, pos_emb_prefix_kv
    )
    k32 = _expand_kv_heads(k32, h, gqa_mod_layout)
    v32 = _expand_kv_heads(v32, h, gqa_mod_layout)

    if scale is None:
        scale = default_score_scale(
            d,
            l2_distance_antipodal = l2_distance_antipodal,
            minkowski_geodesic = minkowski_geodesic,
            minkowski_antipodal = minkowski_antipodal
        )

    qf, kf = q32.reshape(b * h, nq, -1), k32.reshape(b * h, nk, -1)
    if l2_distance:
        raw_sim = -torch_pairwise_distance(qf, kf, None, DIST_MODE_EUCLIDEAN_SQ, 1e-6).view(b, h, nq, nk) * scale
    elif l2_distance_antipodal:
        raw_sim = torch_pairwise_distance(qf, kf, None, DIST_MODE_ANTIPODAL_EUCLIDEAN, 1e-6).view(b, h, nq, nk) * scale
    elif minkowski_curvature is not None:
        mode = DIST_MODE_ANTIPODAL_MINKOWSKI if minkowski_antipodal else (DIST_MODE_MINKOWSKI_GEOD if minkowski_geodesic else DIST_MODE_MINKOWSKI_SIM)
        if torch.is_tensor(minkowski_curvature):
            c = minkowski_curvature.float()
            curv = c.view(1, h).expand(b, h).reshape(b * h) if c.ndim == 1 and c.shape[0] == h else c.reshape(1).expand(b * h)
        else:
            curv = torch.full((b * h,), float(minkowski_curvature), device = q.device, dtype = torch.float32)
        dmat = torch_pairwise_distance(qf, kf, curv, mode, 1e-6).view(b, h, nq, nk)
        raw_sim = (-dmat if mode == DIST_MODE_MINKOWSKI_GEOD else dmat) * scale
    else:
        raw_sim = torch.einsum('bhid,bhjd->bhij', q32, k32) * scale

    ps_scale = torch.einsum('uv,bvij->buij', pre_scale_post_talking_heads.float().reshape(h, h), raw_sim) if pre_scale_post_talking_heads is not None else None
    sim = torch.einsum('uv,bvij->buij', pre_talking_heads.float().reshape(h, h), raw_sim) if pre_talking_heads is not None else raw_sim
    if bias is not None:
        sim = sim + bias

    return _ref_attend_from_sim(
        sim, v32, causal = causal, key_mask = key_mask, attn_mask = attn_mask,
        softclamp_value = softclamp_value, sink_logits = sink_logits, window_size = window_size,
        cog_signed = cog_signed, post_talking_heads = post_talking_heads, ps_scale = ps_scale
    ).to(q.dtype)

def ref_ld_flash_attention(
    q, k, v, mlp, *,
    causal = False, scale = 1.0, key_mask = None, attn_mask = None, attn_bias = None,
    softclamp_value = None, sink_logits = None, window_size = None, cog_signed = False,
    rel_proj_pos_bias = None, pos_emb_prefix_kv = 0, gqa_mod_layout = False
):
    _, h, nq, _ = q.shape
    nk = k.shape[2]
    sim = torch_fusable_pairwise(q.float(), k.float(), mlp.to_fusable_spec(), gqa_mod_layout = gqa_mod_layout) * scale
    bias = _expand_4d_bias(attn_bias)
    if bias is not None:
        sim = sim + bias
    if rel_proj_pos_bias is not None:
        sim = sim + materialize_rel_proj_bias(rel_proj_pos_bias, nq, nk, pos_emb_prefix_kv)

    v32 = _expand_kv_heads(v.float(), h, gqa_mod_layout)
    return _ref_attend_from_sim(
        sim, v32, causal = causal, key_mask = key_mask, attn_mask = attn_mask,
        softclamp_value = softclamp_value, sink_logits = sink_logits, window_size = window_size,
        cog_signed = cog_signed
    ).to(q.dtype)

def call_flash(backend, *args, **kwargs):
    return mps_flash_attention(*args, **kwargs) if backend == 'mps' else triton_flash_attention(*args, **kwargs)

def call_lucid(backend, *args, **kwargs):
    return mps_lucid_precondition(*args, **kwargs) if backend == 'mps' else triton_lucid_precondition(*args, **kwargs)

def call_ld_flash(backend, *args, **kwargs):
    return mps_learned_distance_flash_attention(*args, **kwargs) if backend == 'mps' else triton_learned_distance_flash_attention(*args, **kwargs)

# 1. Flash Attention (dot, L2, RoPE, RelProj, softclamp, sink, cog, masks, PoPE, Minkowski, fp16/bf16)

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_flash_dot_causal_gqa_ad_parity(backend_dev, dtype):
    backend, device = backend_dev
    if backend == 'triton' and dtype == torch.bfloat16 and device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip('bf16 requires Ampere+')
    torch.manual_seed(0)
    tol = {torch.float32: 2e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}[dtype]
    q = (torch.randn(2, 4, 24, 32, device = device) * 0.4).to(dtype)
    k = (torch.randn(2, 2, 24, 32, device = device) * 0.4).to(dtype)
    v = (torch.randn(2, 2, 24, 24, device = device) * 0.4).to(dtype)
    assert_ad_parity(
        lambda q, k, v: call_flash(backend, q, k, v, causal = True),
        lambda q, k, v: ref_flash_attention(q, k, v, causal = True),
        (q, k, v),
        atol = tol, rtol = tol
    )

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
def test_flash_features_ad_parity(backend_dev):
    backend, device = backend_dev
    torch.manual_seed(1)

    # softclamp + per-query sink + per-head cog + key_mask + window (+ 2D attn_bias on triton)
    q = torch.randn(2, 4, 20, 32, device = device) * 0.4
    k = torch.randn(2, 4, 20, 32, device = device) * 0.4
    v = torch.randn(2, 4, 20, 32, device = device) * 0.4
    sink = torch.randn(2, 4, 20, device = device) * 0.3
    km = torch.ones(2, 20, dtype = torch.bool, device = device)
    km[0, -3:] = False
    cog = [True, False, True, False]

    if backend == 'triton':
        bias2d = torch.randn(20, 20, device = device) * 0.2
        assert_ad_parity(
            lambda q, k, v, s, b: call_flash(backend, q, k, v, causal = True, window_size = 8, key_mask = km, attn_bias = b, softclamp_value = 10.0, sink_logits = s, cog_signed = cog),
            lambda q, k, v, s, b: ref_flash_attention(q, k, v, causal = True, window_size = 8, key_mask = km, attn_bias = b, softclamp_value = 10.0, sink_logits = s, cog_signed = cog),
            (q, k, v, sink, bias2d)
        )
    else:
        assert_ad_parity(
            lambda q, k, v, s: call_flash(backend, q, k, v, causal = True, window_size = 8, key_mask = km, softclamp_value = 10.0, sink_logits = s, cog_signed = cog),
            lambda q, k, v, s: ref_flash_attention(q, k, v, causal = True, window_size = 8, key_mask = km, softclamp_value = 10.0, sink_logits = s, cog_signed = cog),
            (q, k, v, sink)
        )

    # L2 + xpos RoPE + full_mask
    q2 = torch.randn(2, 4, 18, 32, device = device) * 0.4
    k2 = torch.randn(2, 4, 22, 32, device = device) * 0.4
    v2 = torch.randn(2, 4, 22, 32, device = device) * 0.4
    freqs = torch.randn(2, 22, 32, device = device) * 0.5
    xpos = torch.rand(2, 22, 32, device = device) * 0.4 + 0.8
    fm = torch.rand(2, 4, 18, 22, device = device) > 0.2
    fm[..., 0] = True
    assert_ad_parity(
        lambda q, k, v: call_flash(backend, q, k, v, l2_distance = True, attn_mask = fm, rotary_pos_emb = (freqs, xpos)),
        lambda q, k, v: ref_flash_attention(q, k, v, l2_distance = True, attn_mask = fm, rotary_pos_emb = (freqs, xpos)),
        (q2, k2, v2)
    )

    # RelProj + prefix_kv + 1D sink
    q3 = torch.randn(2, 4, 16, 32, device = device) * 0.4
    k3 = torch.randn(2, 4, 20, 32, device = device) * 0.4
    v3 = torch.randn(2, 4, 20, 32, device = device) * 0.4
    rw = torch.randn(2, 4, 16, 4, device = device) * 0.3
    rb = torch.randn(4, 16, device = device) * 0.3
    s1 = torch.randn(4, device = device) * 0.3
    assert_ad_parity(
        lambda q, k, v, rw, rb, s: call_flash(backend, q, k, v, causal = True, sink_logits = s, rel_proj_pos_bias = (rw, rb), pos_emb_prefix_kv = 4),
        lambda q, k, v, rw, rb, s: ref_flash_attention(q, k, v, causal = True, sink_logits = s, rel_proj_pos_bias = (rw, rb), pos_emb_prefix_kv = 4),
        (q3, k3, v3, rw, rb, s1)
    )

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
def test_flash_exotic_modes_and_talking_heads_ad_parity(backend_dev):
    backend, device = backend_dev
    torch.manual_seed(2)

    # PoPE + Minkowski + curvature tensor
    q = torch.randn(2, 4, 14, 16, device = device) * 0.3
    k = torch.randn(2, 4, 14, 16, device = device) * 0.3
    v = torch.randn(2, 4, 14, 16, device = device) * 0.3
    pf = torch.randn(14, 16, device = device) * 0.5
    pb = torch.randn(4, 16, device = device) * 0.2
    curv = torch.rand(4, device = device) * 0.5 + 0.5
    assert_ad_parity(
        lambda q, k, v, pb, c: call_flash(backend, q, k, v, causal = True, polar_pos_emb = (pf, pb), minkowski_curvature = c),
        lambda q, k, v, pb, c: ref_flash_attention(q, k, v, causal = True, polar_pos_emb = (pf, pb), minkowski_curvature = c),
        (q, k, v, pb, curv)
    )

    # Minkowski geodesic & Antipodal L2
    assert_ad_parity(
        lambda q, k, v, c: call_flash(backend, q, k, v, minkowski_curvature = c, minkowski_geodesic = True),
        lambda q, k, v, c: ref_flash_attention(q, k, v, minkowski_curvature = c, minkowski_geodesic = True),
        (q, k, v, curv)
    )
    assert_ad_parity(
        lambda q, k, v: call_flash(backend, q, k, v, l2_distance_antipodal = True),
        lambda q, k, v: ref_flash_attention(q, k, v, l2_distance_antipodal = True),
        (q, k, v)
    )

    # Talking heads (pre + post + ps + sink + softclamp + cog)
    pre = torch.randn(4, 4, device = device) * 0.25 + torch.eye(4, device = device) * 0.5
    post = torch.randn(4, 4, device = device) * 0.25 + torch.eye(4, device = device) * 0.5
    ps = torch.randn(4, 4, device = device) * 0.25 + torch.eye(4, device = device) * 0.5
    s1 = torch.randn(4, device = device) * 0.3
    assert_ad_parity(
        lambda q, k, v, pre, post, ps, s: call_flash(
            backend, q, k, v, causal = True, softclamp_value = 8.0, sink_logits = s, cog_signed = True,
            pre_talking_heads = pre, post_talking_heads = post, pre_scale_post_talking_heads = ps
        ),
        lambda q, k, v, pre, post, ps, s: ref_flash_attention(
            q, k, v, causal = True, softclamp_value = 8.0, sink_logits = s, cog_signed = True,
            pre_talking_heads = pre, post_talking_heads = post, pre_scale_post_talking_heads = ps
        ),
        (q, k, v, pre, post, ps, s1)
    )

@pytest.mark.skipif(not is_triton_flash_available(), reason = 'Triton not available')
def test_triton_flash_dropout_ad_consistency():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    torch.manual_seed(11)
    q = torch.randn(2, 4, 20, 32, device = device) * 0.4
    k = torch.randn(2, 2, 20, 32, device = device) * 0.4
    v = torch.randn(2, 2, 20, 32, device = device) * 0.4

    # Fix rng_seed inside the test by seeding torch before each call so dropout masks match across AD modes
    def run_seeded(q, k, v):
        torch.manual_seed(1234)
        return triton_flash_attention(q, k, v, causal = True, dropout_p = 0.2)

    assert_ad_parity(run_seeded, run_seeded, (q, k, v), check_ref = False)

# 2. LUCID preconditioner (fused MPS/Triton + blocked PyTorch solver)

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_lucid_precondition_ad_parity(backend_dev, dtype):
    backend, device = backend_dev
    if backend == 'triton' and dtype == torch.bfloat16 and device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip('bf16 requires Ampere+')
    torch.manual_seed(3)
    tol = {torch.float32: 2e-3, torch.float16: 2e-2, torch.bfloat16: 5e-2}[dtype]
    sc = 32 ** -0.5

    k = (torch.randn(2, 2, 24, 32, device = device) * 0.4).to(dtype)
    v = (torch.randn(2, 2, 24, 24, device = device) * 0.4).to(dtype)
    assert_ad_parity(
        lambda k, v: call_lucid(backend, k, v, scale = sc),
        lambda k, v: lucid_precondition_torch(k, v, scale = sc),
        (k, v),
        atol = tol, rtol = tol
    )

    if dtype == torch.float32:
        k2 = torch.randn(2, 2, 40, 32, device = device) * 0.4
        v2 = torch.randn(2, 2, 40, 32, device = device) * 0.4
        beta = torch.rand(2, 2, 40, device = device) * 0.8 + 0.5
        km = torch.ones(2, 40, dtype = torch.bool, device = device)
        km[0, -4:] = False
        km[1, 15:18] = False
        assert_ad_parity(
            lambda k, v, b: call_lucid(backend, k, v, beta = b, scale = sc, key_mask = km, chunk_size = 16),
            lambda k, v, b: lucid_precondition_torch(k, v, beta = b, scale = sc, key_mask = km, chunk_size = 16),
            (k2, v2, beta)
        )

def test_block_lucid_tril_solve_ad_parity():
    device = BACKENDS[0][1] if BACKENDS else torch.device('cpu')
    torch.manual_seed(4)
    k = torch.randn(2, 2, 24, 16, device = device) * 0.4
    v = torch.randn(2, 2, 24, 16, device = device) * 0.4
    beta = torch.rand(2, 2, 24, device = device) * 0.7 + 0.5
    sc = 16 ** -0.5

    assert_ad_parity(
        lambda k, v: lucid_precondition_torch(k, v, scale = sc, block_threshold = 8),
        lambda k, v: lucid_precondition_torch(k, v, scale = sc, block_threshold = 1024),
        (k, v)
    )
    assert_ad_parity(
        lambda k, v, b: lucid_precondition_torch(k, v, beta = b, scale = sc, block_threshold = 8),
        lambda k, v, b: lucid_precondition_torch(k, v, beta = b, scale = sc, block_threshold = 1024),
        (k, v, beta)
    )

# 3. Fused Pairwise Distance (all 7 modes)

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
@param('mode', (
    DIST_MODE_EUCLIDEAN_SQ,
    DIST_MODE_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_MINKOWSKI_SIM,
    DIST_MODE_MINKOWSKI_SQ,
    DIST_MODE_MINKOWSKI_GEOD,
    DIST_MODE_ANTIPODAL_MINKOWSKI,
))
def test_fused_pairwise_distance_ad_parity(backend_dev, mode):
    backend, device = backend_dev
    torch.manual_seed(5)
    x = torch.randn(4, 12, 16, device = device) * 0.4
    y = torch.randn(4, 14, 16, device = device) * 0.4
    eps = 1e-6

    if mode in (DIST_MODE_EUCLIDEAN_SQ, DIST_MODE_EUCLIDEAN, DIST_MODE_ANTIPODAL_EUCLIDEAN):
        assert_ad_parity(
            lambda x, y: FusedPairwiseDistance.apply(x, y, None, mode, eps, backend)[0],
            lambda x, y: torch_pairwise_distance(x, y, None, mode, eps),
            (x, y)
        )
    else:
        curv = torch.rand(4, device = device) * 0.5 + 0.5
        assert_ad_parity(
            lambda x, y, c: FusedPairwiseDistance.apply(x, y, c, mode, eps, backend)[0],
            lambda x, y, c: torch_pairwise_distance(x, y, c, mode, eps),
            (x, y, curv)
        )

# 4. Learned Distance Pairwise & Flash Attention (depth=2 & depth=3)

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
def test_learned_distance_ad_parity(backend_dev):
    backend, device = backend_dev
    if backend == 'mps' and not is_mps_learned_distance_available():
        pytest.skip('MPS learned distance unavailable')
    if backend == 'triton' and not is_triton_learned_distance_available():
        pytest.skip('Triton learned distance unavailable')
    torch.manual_seed(6)

    mlp2 = LearnedDistanceMLP(dim = 16, hidden_dims = (24,), activation = 'silu', negate = True).to(device)
    mlp3 = LearnedDistanceMLP(dim = 16, hidden_dims = (16, 12), activation = 'mish', heads = 4, per_head = True).to(device)

    q = torch.randn(2, 4, 14, 16, device = device) * 0.4
    k = torch.randn(2, 2, 16, 16, device = device) * 0.4
    v = torch.randn(2, 2, 16, 20, device = device) * 0.4

    for mlp in (mlp2, mlp3):
        names = [n for n, _ in mlp.named_parameters()]
        params = tuple(p.detach().clone() for p in mlp.parameters())
        assert_ad_parity(
            lambda q, k, *ps, m = mlp, ns = names: torch.func.functional_call(m, dict(zip(ns, ps)), (q, k), kwargs = dict(backend = backend)),
            lambda q, k, *ps, m = mlp, ns = names: torch.func.functional_call(m, dict(zip(ns, ps)), (q, k), kwargs = dict(backend = 'torch')),
            (q, k, *params)
        )

    bias2d = torch.randn(14, 16, device = device) * 0.2
    sink = torch.randn(4, device = device) * 0.2
    rw = torch.randn(2, 4, 14, 4, device = device) * 0.2
    rb = torch.randn(4, 16, device = device) * 0.2
    km = torch.ones(2, 16, dtype = torch.bool, device = device)
    km[0, -2:] = False

    class Wrap(torch.nn.Module):
        def __init__(self, m, fused):
            super().__init__()
            self.m = m
            self.fused = fused

        def forward(self, q, k, v, ab, s, rw, rb):
            kw = dict(
                causal = True, scale = 0.5, key_mask = km, attn_bias = ab,
                softclamp_value = 8.0, sink_logits = s, window_size = 8,
                cog_signed = [True, False, True, False], rel_proj_pos_bias = (rw, rb), pos_emb_prefix_kv = 2
            )
            return call_ld_flash(backend, q, k, v, self.m, **kw) if self.fused else ref_ld_flash_attention(q, k, v, self.m, **kw)

    for mlp in (mlp2, mlp3):
        names = [f'm.{n}' for n, _ in mlp.named_parameters()]
        params = tuple(p.detach().clone() for p in mlp.parameters())
        wf, wr = Wrap(mlp, True), Wrap(mlp, False)
        assert_ad_parity(
            lambda q, k, v, ab, s, rw, rb, *ps, w = wf, ns = names: torch.func.functional_call(w, dict(zip(ns, ps)), (q, k, v, ab, s, rw, rb)),
            lambda q, k, v, ab, s, rw, rb, *ps, w = wr, ns = names: torch.func.functional_call(w, dict(zip(ns, ps)), (q, k, v, ab, s, rw, rb)),
            (q, k, v, bias2d, sink, rw, rb, *params)
        )

# 5. End-to-end TransformerWrapper JVP (self-play-pretrain-zero-data pattern) & double backward

@param('backend_dev', BACKENDS, ids = BACKEND_IDS)
def test_e2e_transformer_jvp_and_double_backward(backend_dev):
    backend, device = backend_dev
    if backend == 'triton' and is_triton_interpret():
        pytest.skip('skip slow e2e under TRITON_INTERPRET')
    torch.manual_seed(9)

    def build_model(flash: bool):
        torch.manual_seed(9)
        return TransformerWrapper(
            num_tokens = 64,
            max_seq_len = 32,
            attn_layers = Decoder(
                dim = 64,
                depth = 2,
                heads = 4,
                rotary_pos_emb = True,
                attn_flash = flash,
            )
        ).to(device)

    model_fused = build_model(True)
    model_ref = build_model(False)
    tokens = torch.randint(0, 64, (2, 16), device = device)

    # 1) self-play-pretrain-zero-data pattern: detached params + torch.func.jvp(functional_call)
    params_f = {k: v.detach() for k, v in model_fused.named_parameters()}
    params_r = {k: v.detach() for k, v in model_ref.named_parameters()}
    tangents = {k: torch.randn_like(v) * 0.05 for k, v in params_f.items()}

    out_f, tout_f = torch.func.jvp(lambda p: torch.func.functional_call(model_fused, p, (tokens,)), (params_f,), (tangents,))
    out_r, tout_r = torch.func.jvp(lambda p: torch.func.functional_call(model_ref, p, (tokens,)), (params_r,), (tangents,))
    assert torch.allclose(out_f, out_r, atol = 2e-3, rtol = 2e-3)
    assert torch.allclose(tout_f, tout_r, atol = 2e-3, rtol = 2e-3)

    # 2) Double backward (create_graph=True -> backward) on full Decoder
    g_out = torch.randn_like(out_f) * 0.2
    pf_list = list(model_fused.parameters())
    pr_list = list(model_ref.parameters())
    v_dirs = [torch.randn_like(p) * 0.05 for p in pf_list]

    g1_f = torch.autograd.grad(model_fused(tokens), pf_list, g_out, create_graph = True)
    g1_r = torch.autograd.grad(model_ref(tokens), pr_list, g_out, create_graph = True)
    h_f = torch.autograd.grad(sum((g * v).sum() for g, v in zip(g1_f, v_dirs)), pf_list)
    h_r = torch.autograd.grad(sum((g * v).sum() for g, v in zip(g1_r, v_dirs)), pr_list)

    for hf, hr in zip(h_f, h_r):
        assert torch.allclose(hf, hr, atol = 5e-3, rtol = 5e-3)
