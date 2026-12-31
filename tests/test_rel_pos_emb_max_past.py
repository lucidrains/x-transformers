from __future__ import annotations

import copy
import einx
import pytest
import torch
import torch.nn.functional as F
from einops import einsum, rearrange, reduce, repeat

from x_transformers.attend import Attend, DualPolarPosEmb, DualRotaryPosEmb
from x_transformers.attend.mps_flash import is_mps_flash_available, mps_flash_attention
from x_transformers.attend.triton_flash import is_triton_flash_available, triton_flash_attention
from x_transformers.autoregressive_wrapper import AutoregressiveWrapper
from x_transformers.joint import JointAttention, joint_attention
from x_transformers.x_transformers import (
    Attention,
    Decoder,
    PolarEmbedding,
    RotaryEmbedding,
    TransformerWrapper,
    apply_polar_to_qk,
    apply_rotary_to_qk,
)

# helpers

def _available_backends() -> list[tuple[str, str]]:
    backends = []
    if is_mps_flash_available():
        backends.append(('mps', 'mps'))
    if is_triton_flash_available() and torch.cuda.is_available():
        backends.append(('cuda', 'cuda'))
    return backends

BACKENDS = _available_backends()

def _flash_fn(backend: str):
    return mps_flash_attention if backend == 'mps' else triton_flash_attention

def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 2e-4, 2e-4
    if dtype == torch.float16:
        return 1.5e-2, 1.5e-2
    return 3.5e-2, 3.5e-2

def _expand_kv_mod(t: torch.Tensor, heads: int) -> torch.Tensor:
    kvh = t.shape[1]
    return t if kvh == heads else repeat(t, 'b kvh n d -> b (r kvh) n d', r = heads // kvh)

def _ref_cutoff_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cutoff: int,
    scale: float | None = None,
    rotary_pos_emb = None,
    polar_pos_emb = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_proj_pos_bias: tuple[torch.Tensor, torch.Tensor] | None = None,
    prefix_kv: int = 0,
    l2_distance: bool = False,
    softclamp_value: float | None = None,
    sink_logits: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    attn_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    b, h, q_len, d = q.shape
    k_len = k.shape[-2]
    device = q.device
    scale = (d ** -0.5) if scale is None else scale
    causal_offset = k_len - q_len

    k_raw = _expand_kv_mod(k.float(), h)
    v_f = _expand_kv_mod(v.float(), h)
    q_raw = q.float()

    qi = torch.arange(q_len, device = device)
    kj = torch.arange(k_len, device = device)
    dist = einx.subtract('i, j -> i j', qi + causal_offset, kj)
    in_pos = rearrange(dist <= cutoff, 'i j -> 1 1 i j')

    def _tail_phase(freqs_in, seq_k_len):
        f3 = freqs_in.float()
        if f3.ndim == 2:
            f3 = rearrange(f3, 'n d -> 1 n d')
        elif f3.ndim == 4:
            f3 = rearrange(f3, 'b 1 n d -> b n d')
        f3 = f3[:, -seq_k_len:]
        if cutoff <= 0 or seq_k_len <= 1:
            return torch.zeros_like(f3[:, :1, :])
        if cutoff < seq_k_len:
            return f3[:, cutoff:cutoff + 1, :] - f3[:, :1, :]
        return (f3[:, 1:2, :] - f3[:, :1, :]) * float(cutoff)

    def _rot_tail(x, phi_w):
        rd = phi_w.shape[-1]
        x_rot, x_pass = x[..., :rd], x[..., rd:]
        x0, x1 = rearrange(x_rot, 'b h n (m r) -> r b h n m', r = 2)
        rx = rearrange(torch.stack((-x1, x0), dim = -1), 'b h n m r -> b h n (m r)')
        ph = rearrange(phi_w, 'b 1 d -> b 1 1 d')
        return torch.cat((x_rot * ph.cos() + rx * ph.sin(), x_pass), dim = -1)

    def _bias_4d(bias):
        return rearrange(bias.float(), 'h 1 d -> 1 h 1 d') if bias.ndim == 3 else rearrange(bias.float(), 'h d -> 1 h 1 d')

    seq_k = k_len - prefix_kv
    is_pope = (polar_pos_emb is not None) or (dual_polar_pos_emb is not None)
    q_base = F.softplus(q_raw) if is_pope else q_raw
    k_base = F.softplus(k_raw) if is_pope else k_raw

    if rotary_pos_emb is not None:
        q_pos, k_pos = apply_rotary_to_qk(q_raw, k_raw, rotary_pos_emb, prefix_kv = prefix_kv)
        dot_pos = einsum(q_pos, k_pos, 'b h i d, b h j d -> b h i j')
        rf = rotary_pos_emb[0] if isinstance(rotary_pos_emb, tuple) else rotary_pos_emb
        phi_w = _tail_phase(rf, seq_k)
        dot_tail = einsum(_rot_tail(q_raw, phi_w), k_raw, 'b h i d, b h j d -> b h i j')
        dot = torch.where(in_pos, dot_pos, dot_tail)
    elif polar_pos_emb is not None:
        q_pos, k_pos = apply_polar_to_qk(q_raw, k_raw, polar_pos_emb, prefix_kv = prefix_kv)
        dot_pos = einsum(q_pos, k_pos, 'b h i d, b h j d -> b h i j')
        pf, pb = polar_pos_emb if isinstance(polar_pos_emb, tuple) else (polar_pos_emb, None)
        phi_w = rearrange(_tail_phase(pf, seq_k), 'b 1 d -> b 1 1 d')
        if pb is not None:
            phi_w = phi_w - _bias_4d(pb)
        dot_tail = einsum(q_base * phi_w.cos(), k_base, 'b h i d, b h j d -> b h i j')
        dot = torch.where(in_pos, dot_pos, dot_tail)
    elif dual_rotary_pos_emb is not None:
        dr = dual_rotary_pos_emb
        qi_rot, ki_rot = apply_rotary_to_qk(q_raw, k_raw, dr.q_intra, dr.k_intra, prefix_kv = prefix_kv)
        qe_rot, ke_rot = apply_rotary_to_qk(q_raw, k_raw, dr.q_inter, dr.k_inter, prefix_kv = prefix_kv)
        ks = F.pad(dr.k_span_ids, (prefix_kv, 0), value = -1) if prefix_kv > 0 else dr.k_span_ids
        same_sp = einx.equal('b i, b j -> b 1 i j', dr.q_span_ids, ks) & rearrange(dr.q_span_ids >= 0, 'b i -> b 1 i 1')
        dot_pos = torch.where(
            same_sp,
            einsum(qi_rot, ki_rot, 'b h i d, b h j d -> b h i j'),
            einsum(qe_rot, ke_rot, 'b h i d, b h j d -> b h i j'),
        )
        ke_f = dr.k_inter[0] if isinstance(dr.k_inter, tuple) else dr.k_inter
        phi_w = _tail_phase(ke_f, seq_k)
        dot_tail = einsum(_rot_tail(q_raw, phi_w), k_raw, 'b h i d, b h j d -> b h i j')
        dot = torch.where(in_pos, dot_pos, dot_tail)
    elif dual_polar_pos_emb is not None:
        dp = dual_polar_pos_emb
        fi_q, bi = dp.q_intra if isinstance(dp.q_intra, tuple) else (dp.q_intra, None)
        fe_q, be = dp.q_inter if isinstance(dp.q_inter, tuple) else (dp.q_inter, None)
        fi_k = dp.k_intra[0] if isinstance(dp.k_intra, tuple) else dp.k_intra
        fe_k = dp.k_inter[0] if isinstance(dp.k_inter, tuple) else dp.k_inter
        phi_w = rearrange(_tail_phase(fe_k, seq_k), 'b 1 d -> b 1 1 d')
        if be is not None:
            phi_w = phi_w - _bias_4d(be)
        if fi_q.ndim == 3:
            fi_q, fe_q = rearrange(fi_q, 'b n d -> b 1 n d'), rearrange(fe_q, 'b n d -> b 1 n d')
        if fi_k.ndim == 3:
            fi_k, fe_k = rearrange(fi_k, 'b n d -> b 1 n d'), rearrange(fe_k, 'b n d -> b 1 n d')
        if prefix_kv > 0:
            fi_k = F.pad(fi_k, (0, 0, prefix_kv, 0), value = 0.0)
            fe_k = F.pad(fe_k, (0, 0, prefix_kv, 0), value = 0.0)
        ti_q = fi_q.float()
        if bi is not None:
            if dp.q_intra_bias_ids is not None:
                bid = dp.q_intra_bias_ids
                b_m = rearrange(bi.float(), 'm h 1 d -> m h d') if bi.ndim == 4 else bi.float()
                b_tok = rearrange(b_m[bid.clamp(min = 0).long()], 'b n h d -> b h n d')
                b_tok = b_tok.masked_fill(rearrange(bid < 0, 'b n -> b 1 n 1'), 0.0)
                ti_q = ti_q - b_tok
            else:
                ti_q = ti_q - _bias_4d(bi)
        te_q = fe_q.float()
        if be is not None:
            te_q = te_q - _bias_4d(be)
        mu_q, mu_k = F.softplus(q_raw), F.softplus(k_raw)
        qi_p = torch.cat((mu_q * ti_q.cos(), mu_q * ti_q.sin()), dim = -1)
        qe_p = torch.cat((mu_q * te_q.cos(), mu_q * te_q.sin()), dim = -1)
        ki_p = torch.cat((mu_k * fi_k.float().cos(), mu_k * fi_k.float().sin()), dim = -1)
        ke_p = torch.cat((mu_k * fe_k.float().cos(), mu_k * fe_k.float().sin()), dim = -1)
        ks = F.pad(dp.k_span_ids, (prefix_kv, 0), value = -1) if prefix_kv > 0 else dp.k_span_ids
        same_sp = einx.equal('b i, b j -> b 1 i j', dp.q_span_ids, ks) & rearrange(dp.q_span_ids >= 0, 'b i -> b 1 i 1')
        dot_pos = torch.where(
            same_sp,
            einsum(qi_p, ki_p, 'b h i d, b h j d -> b h i j'),
            einsum(qe_p, ke_p, 'b h i d, b h j d -> b h i j'),
        )
        dot_tail = einsum(mu_q * phi_w.cos(), mu_k, 'b h i d, b h j d -> b h i j')
        dot = torch.where(in_pos, dot_pos, dot_tail)
    else:
        dot = einsum(q_raw, k_raw, 'b h i d, b h j d -> b h i j')

    if l2_distance:
        q_sq = reduce(q_base.square(), 'b h i d -> b h i 1', 'sum')
        k_sq = reduce(k_base.square(), 'b h j d -> b h 1 j', 'sum')
        sim = (2.0 * dot - q_sq - k_sq) * scale
    else:
        sim = dot * scale

    if attn_bias is not None:
        sim = sim + attn_bias.float()

    if rel_proj_pos_bias is not None:
        rw, rb = rel_proj_pos_bias
        max_d = rb.shape[-1]
        r_ok = (rearrange(kj, 'j -> 1 j') >= prefix_kv) & (dist >= 0) & (dist < max_d) & (dist <= cutoff)
        curves = einsum(rw.float(), rb.float(), 'b h i r, r d -> b h i d')
        idx = repeat(dist.clamp(0, max_d - 1), 'i j -> b h i j', b = b, h = h)
        sim = sim + curves.gather(-1, idx).masked_fill(rearrange(~r_ok, 'i j -> 1 1 i j'), 0.0)

    if softclamp_value is not None and softclamp_value > 0:
        sim = torch.tanh(sim / softclamp_value) * softclamp_value

    valid = rearrange(dist >= 0, 'i j -> 1 1 i j')
    if attn_mask is not None:
        valid = valid & attn_mask
    sim = sim.masked_fill(~valid, float('-inf'))

    if sink_logits is not None:
        s = repeat(sink_logits.float(), 'h -> b h q 1', b = b, q = q_len) if sink_logits.ndim == 1 else rearrange(sink_logits.float(), 'b h q -> b h q 1')
        all_logits = torch.cat((sim, s), dim = -1)
        p = all_logits.softmax(dim = -1)[..., :-1]
    else:
        p = sim.softmax(dim = -1)
        p = torch.nan_to_num(p, nan = 0.0)

    return einsum(p, v_f, 'b h i j, b h j d -> b h i d').to(q.dtype)

# 1. Validation & fused-only enforcement

def test_rel_pos_emb_max_past_validation_and_fused_only():
    # Invalid values
    for bad in (-1, -5, True, False, 1.5, '8'):
        with pytest.raises(AssertionError):
            Attend(causal = True, flash = True, rel_pos_emb_max_past = bad)
        with pytest.raises(AssertionError):
            Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = bad)

    # Requires causal = True
    with pytest.raises(AssertionError, match = 'causal'):
        Attend(causal = False, flash = True, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError, match = 'causal'):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = False, flash = True, rel_pos_emb_max_past = 8)

    # Requires flash = True
    with pytest.raises(AssertionError, match = 'flash'):
        Attend(causal = True, flash = False, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError, match = 'flash'):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = False, rel_pos_emb_max_past = 8)

    # Incompatible modifiers
    with pytest.raises(AssertionError):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, pre_talking_heads = True, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, qkvo_rope = True, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, rotate_num_heads = 1, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, lucid = True, rel_pos_emb_max_past = 8)
    with pytest.raises(AssertionError):
        Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, learned_distance = True, rel_pos_emb_max_past = 8)

    # CPU must refuse unfused fallback
    attn = Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = 8)
    rope = RotaryEmbedding(16)
    x = torch.randn(1, 16, 32)
    freqs = rope.forward_from_seq_len(16)
    with pytest.raises(RuntimeError, match = 'fused'):
        attn(x, rotary_pos_emb = freqs)
    with pytest.raises(RuntimeError, match = 'fused'):
        attn(x)

    # Dynamic causal = False override rejected
    with pytest.raises(AssertionError, match = 'causal'):
        attn(x, rotary_pos_emb = freqs, causal = False)

    # JointAttention rejects mismatched rel_pos_emb_max_past
    a0 = Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = 8)
    a1 = Attention(dim = 32, heads = 2, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = 16)
    with pytest.raises(AssertionError, match = 'rel_pos_emb_max_past'):
        JointAttention(a0, a1, modality_pos_dims = (1, 1))

# 2. Direct kernel parity (RoPE, PoPE, DualRoPE, DualPoPE, rel_proj_pos_bias)

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('l2_distance', [False, True])
def test_kernel_rope_and_rel_proj_cutoff_parity(backend, device, dtype, l2_distance):
    torch.manual_seed(42)
    b, h, kvh, n, d, w = 2, 4, 2, 71, 64, 17
    fn = _flash_fn(backend)

    rope = RotaryEmbedding(32).to(device)  # partial rot_dim < dim_head
    freqs, _ = rope.forward_from_seq_len(n)

    q = torch.randn(b, h, n, d, device = device, dtype = dtype, requires_grad = True)
    k = torch.randn(b, kvh, n, d, device = device, dtype = dtype, requires_grad = True)
    v = torch.randn(b, kvh, n, d, device = device, dtype = dtype, requires_grad = True)
    rw = torch.randn(b, h, n, 4, device = device, dtype = torch.float32, requires_grad = True)
    rb = torch.randn(4, 32, device = device, dtype = torch.float32, requires_grad = True)
    sink = torch.randn(h, device = device, dtype = torch.float32, requires_grad = True)
    go = torch.randn_like(q)

    out = fn(
        q, k, v,
        causal = True,
        gqa_mod_layout = True,
        l2_distance = l2_distance,
        softclamp_value = 30.0,
        sink_logits = sink,
        rotary_pos_emb = freqs,
        rel_proj_pos_bias = (rw, rb),
        rel_pos_emb_max_past = w,
    )
    gq, gk, gv, grw, grb, gsink = torch.autograd.grad(out, (q, k, v, rw, rb, sink), go)

    q2, k2, v2, rw2, rb2, sink2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rw, rb, sink)]
    ref = _ref_cutoff_attention(
        q2, k2, v2,
        cutoff = w,
        l2_distance = l2_distance,
        softclamp_value = 30.0,
        sink_logits = sink2,
        rotary_pos_emb = freqs,
        rel_proj_pos_bias = (rw2, rb2),
    )
    gq2, gk2, gv2, grw2, grb2, gsink2 = torch.autograd.grad(ref, (q2, k2, v2, rw2, rb2, sink2), go)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol = atol, rtol = rtol)
    torch.testing.assert_close(gq, gq2, atol = atol * 1.5, rtol = rtol)
    torch.testing.assert_close(gk, gk2, atol = atol * 1.5, rtol = rtol)
    torch.testing.assert_close(gv, gv2, atol = atol * 1.5, rtol = rtol)
    torch.testing.assert_close(grw, grw2, atol = atol * 2.5, rtol = rtol)
    torch.testing.assert_close(grb, grb2, atol = atol * 3.0, rtol = rtol)
    torch.testing.assert_close(gsink, gsink2, atol = atol * 2.0, rtol = rtol)

    # rel_proj bank entries strictly beyond cutoff must receive identically zero gradient
    assert (grb[:, w + 1:] == 0).all()

@pytest.mark.parametrize('backend,device', BACKENDS)
def test_kernel_rel_proj_only_cutoff(backend, device):
    torch.manual_seed(7)
    b, h, n, d, w = 2, 4, 65, 32, 13
    fn = _flash_fn(backend)

    q = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    k = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    v = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    rw = torch.randn(b, h, n, 4, device = device, dtype = torch.float32, requires_grad = True)
    rb = torch.randn(4, 40, device = device, dtype = torch.float32, requires_grad = True)
    go = torch.randn_like(q)

    out = fn(q, k, v, causal = True, rel_proj_pos_bias = (rw, rb), rel_pos_emb_max_past = w)
    gq, gk, gv, grw, grb = torch.autograd.grad(out, (q, k, v, rw, rb), go)

    q2, k2, v2, rw2, rb2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rw, rb)]
    ref = _ref_cutoff_attention(q2, k2, v2, cutoff = w, rel_proj_pos_bias = (rw2, rb2))
    gq2, gk2, gv2, grw2, grb2 = torch.autograd.grad(ref, (q2, k2, v2, rw2, rb2), go)

    torch.testing.assert_close(out, ref, atol = 2e-4, rtol = 2e-4)
    torch.testing.assert_close(gq, gq2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(gk, gk2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(gv, gv2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(grw, grw2, atol = 5e-4, rtol = 5e-4)
    torch.testing.assert_close(grb, grb2, atol = 5e-4, rtol = 5e-4)
    assert (grb[:, w + 1:] == 0).all()

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('dtype,use_bias', [
    (torch.float32, True),
    (torch.float16, True),
    (torch.bfloat16, True),
    (torch.bfloat16, False),
])
def test_kernel_pope_cutoff_parity(backend, device, dtype, use_bias):
    torch.manual_seed(11)
    b, h, kvh, n, d, w = 2, 4, 2, 73, 64, 19
    prefix_kv = 3
    fn = _flash_fn(backend)

    pope = PolarEmbedding(d, h, bias_uniform_init = True).to(device)
    freqs, bias_init = pope.forward_from_seq_len(n)
    pb = bias_init.detach().clone().requires_grad_(True) if use_bias else None

    q = torch.randn(b, h, n, d, device = device, dtype = dtype, requires_grad = True)
    k = torch.randn(b, kvh, n + prefix_kv, d, device = device, dtype = dtype, requires_grad = True)
    v = torch.randn(b, kvh, n + prefix_kv, d, device = device, dtype = dtype, requires_grad = True)
    go = torch.randn_like(q)

    polar_arg = (freqs, pb) if use_bias else freqs
    out = fn(
        q, k, v,
        causal = True,
        gqa_mod_layout = True,
        polar_pos_emb = polar_arg,
        pos_emb_prefix_kv = prefix_kv,
        rel_pos_emb_max_past = w,
    )
    inputs = (q, k, v, pb) if use_bias else (q, k, v)
    grads = torch.autograd.grad(out, inputs, go)

    q2, k2, v2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    pb2 = pb.detach().clone().requires_grad_(True) if use_bias else None
    ref = _ref_cutoff_attention(
        q2, k2, v2,
        cutoff = w,
        polar_pos_emb = (freqs, pb2) if use_bias else freqs,
        prefix_kv = prefix_kv,
    )
    inputs2 = (q2, k2, v2, pb2) if use_bias else (q2, k2, v2)
    grads2 = torch.autograd.grad(ref, inputs2, go)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol = atol, rtol = rtol)
    for g1, g2 in zip(grads, grads2):
        torch.testing.assert_close(g1, g2, atol = atol * 2.0, rtol = rtol)

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('mode,dim,dtype', [
    ('rotary',      32,  torch.float32),
    ('rotary',      64,  torch.float16),
    ('rotary',      128, torch.bfloat16),
    ('polar',       32,  torch.float16),
    ('polar',       64,  torch.float32),
    ('polar',       128, torch.bfloat16),
    ('dual_rotary', 32,  torch.bfloat16),
    ('dual_rotary', 64,  torch.float16),
    ('dual_rotary', 128, torch.float32),
    ('dual_polar',  32,  torch.float32),
    ('dual_polar',  64,  torch.float16),
    ('dual_polar',  128, torch.bfloat16),
])
def test_kernel_matrix_with_full_mask(backend, device, mode, dim, dtype):
    torch.manual_seed(101)
    b, h, n, w = 1, 2, 53, 15
    fn = _flash_fn(backend)

    q = torch.randn(b, h, n, dim, device = device, dtype = dtype, requires_grad = True)
    k = torch.randn(b, h, n, dim, device = device, dtype = dtype, requires_grad = True)
    v = torch.randn(b, h, n, dim, device = device, dtype = dtype, requires_grad = True)
    go = torch.randn_like(q)

    # Full 4D mask (exercises SM120 _load_full_mask_f32 + mixed span + mixed cutoff)
    full_mask = torch.ones((b, h, n, n), device = device, dtype = torch.bool)
    full_mask[..., 5] = False
    full_mask[..., 22] = False

    span = torch.tensor([[0] * 17 + [1] * 19 + [2] * 17], device = device, dtype = torch.int32)
    kw = dict(causal = True, attn_mask = full_mask, rel_pos_emb_max_past = w)
    ref_kw = dict(cutoff = w, attn_mask = full_mask)
    extra_in = []
    extra_in2 = []

    if mode == 'rotary':
        f = torch.randn(b, n, dim // 2, device = device).repeat_interleave(2, dim = -1) * 0.4
        kw['rotary_pos_emb'] = f
        ref_kw['rotary_pos_emb'] = f
    elif mode == 'polar':
        f = torch.randn(b, n, dim, device = device) * 0.4
        pb = (torch.randn(h, dim, device = device) * 0.25).requires_grad_(True)
        pb2 = pb.detach().clone().requires_grad_(True)
        kw['polar_pos_emb'] = (f, pb)
        ref_kw['polar_pos_emb'] = (f, pb2)
        extra_in.append(pb)
        extra_in2.append(pb2)
    elif mode == 'dual_rotary':
        fi = torch.randn(b, n, dim // 2, device = device).repeat_interleave(2, dim = -1) * 0.4
        fe = torch.randn(b, n, dim // 2, device = device).repeat_interleave(2, dim = -1) * 0.4
        dr = DualRotaryPosEmb(fi, fi, fe, fe, span, span)
        kw['dual_rotary_pos_emb'] = dr
        ref_kw['dual_rotary_pos_emb'] = dr
    else:
        fi = torch.randn(b, n, dim, device = device) * 0.4
        fe = torch.randn(b, n, dim, device = device) * 0.4
        bi = (torch.randn(2, h, dim, device = device) * 0.25).requires_grad_(True)
        be = (torch.randn(h, dim, device = device) * 0.25).requires_grad_(True)
        bi2, be2 = bi.detach().clone().requires_grad_(True), be.detach().clone().requires_grad_(True)
        bid = (span % 2).to(torch.int32)
        kw['dual_polar_pos_emb'] = DualPolarPosEmb((fi, bi), fi, (fe, be), fe, span, span, q_intra_bias_ids = bid)
        ref_kw['dual_polar_pos_emb'] = DualPolarPosEmb((fi, bi2), fi, (fe, be2), fe, span, span, q_intra_bias_ids = bid)
        extra_in.extend([bi, be])
        extra_in2.extend([bi2, be2])

    out = fn(q, k, v, **kw)
    grads = torch.autograd.grad(out, (q, k, v, *extra_in), go)

    q2, k2, v2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    ref = _ref_cutoff_attention(q2, k2, v2, **ref_kw)
    grads2 = torch.autograd.grad(ref, (q2, k2, v2, *extra_in2), go)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol = atol, rtol = rtol)
    for g1, g2 in zip(grads, grads2):
        torch.testing.assert_close(g1, g2, atol = atol * 2.0, rtol = rtol)

# 3. Boundary conditions & exact past-cutoff positional invariance

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('pos_kind', ['rotary', 'polar'])
def test_cutoff_boundaries_and_invariance(backend, device, pos_kind):
    torch.manual_seed(23)
    b, h, n, d = 1, 2, 40, 32
    fn = _flash_fn(backend)

    q = torch.randn(b, h, n, d, device = device, dtype = torch.float32)
    k = torch.randn(b, h, n, d, device = device, dtype = torch.float32)
    v = torch.randn(b, h, n, d, device = device, dtype = torch.float32)

    if pos_kind == 'rotary':
        emb = RotaryEmbedding(d).to(device)
        freqs, _ = emb.forward_from_seq_len(n)
        kw = dict(rotary_pos_emb = freqs)
    else:
        emb = PolarEmbedding(d, h, bias_uniform_init = True).to(device)
        freqs, pb = emb.forward_from_seq_len(n)
        kw = dict(polar_pos_emb = (freqs, pb))

    # (a) cutoff >= k_len - 1 is bit-for-bit identical to cutoff = None
    out_none = fn(q, k, v, causal = True, **kw)
    out_large = fn(q, k, v, causal = True, rel_pos_emb_max_past = n - 1, **kw)
    out_huge = fn(q, k, v, causal = True, rel_pos_emb_max_past = 10_000, **kw)
    assert torch.equal(out_none, out_large)
    assert torch.equal(out_none, out_huge)

    # (b) cutoff == 0 keeps pos emb ONLY on diagonal (i == j)
    out_zero = fn(q, k, v, causal = True, rel_pos_emb_max_past = 0, **kw)
    ref_zero = _ref_cutoff_attention(q, k, v, cutoff = 0, **kw)
    torch.testing.assert_close(out_zero, ref_zero, atol = 2e-4, rtol = 2e-4)

    # (c) Exact single-token invariance past cutoff:
    # For query at i = n - 1 and cutoff = W, key at j = (n - 1) - (W + 1) is strictly past cutoff.
    # Perturbing ONLY k's frequencies at j <= n - 2 - W must produce ZERO change in out[:, :, -1].
    # Perturbing k's frequency at j = n - 1 - W (exactly at cutoff) MUST change out[:, :, -1].
    w = 12
    # Perturb key positions strictly past cutoff (excluding j = 0 and j = w which define the clamped tail phase phi_w = freqs[w] - freqs[0])
    q_last = q[:, :, -1:].contiguous()
    freqs_base = freqs.clone()
    freqs_past_perturbed = freqs.clone()
    for j in range(1, n - 1 - w):
        if j != w:
            freqs_past_perturbed[..., j, :] += 1.2345

    freqs_edge_perturbed = freqs.clone()
    freqs_edge_perturbed[..., n - 1 - w, :] += 1.2345   # exact key at dist == w

    if pos_kind == 'rotary':
        out_base = fn(q_last, k, v, causal = True, rotary_pos_emb = freqs_base[..., -1:, :], context_rotary_pos_emb = freqs_base, rel_pos_emb_max_past = w)
        out_past = fn(q_last, k, v, causal = True, rotary_pos_emb = freqs_base[..., -1:, :], context_rotary_pos_emb = freqs_past_perturbed, rel_pos_emb_max_past = w)
        out_edge = fn(q_last, k, v, causal = True, rotary_pos_emb = freqs_base[..., -1:, :], context_rotary_pos_emb = freqs_edge_perturbed, rel_pos_emb_max_past = w)
    else:
        f_past = freqs.clone()
        f_past[..., 1, :] += 1.2345  # dist = n - 2 > w and not j = 0 or j = w
        out_base = fn(q, k, v, causal = True, polar_pos_emb = (freqs, pb), rel_pos_emb_max_past = w)[:, :, -1:]
        out_past = fn(q, k, v, causal = True, polar_pos_emb = (f_past, pb), rel_pos_emb_max_past = w)[:, :, -1:]
        f_edge = freqs.clone()
        f_edge[..., n - 1 - w, :] += 1.2345
        out_edge = fn(q, k, v, causal = True, polar_pos_emb = (f_edge, pb), rel_pos_emb_max_past = w)[:, :, -1:]

    assert torch.equal(out_base, out_past), 'keys strictly past rel_pos_emb_max_past leaked positional info!'
    assert (out_base - out_edge).abs().max() > 1e-4, 'key at exact distance == rel_pos_emb_max_past should still use pos emb!'

    # Exact shift-invariance: shifting all positions by +100 gives identical clamped-phase output
    if pos_kind == 'rotary':
        freqs_shifted, _ = RotaryEmbedding(d).to(device)(torch.arange(n, device = device, dtype = torch.float32) + 100.0)
        out_full_base = fn(q, k, v, causal = True, rotary_pos_emb = freqs, rel_pos_emb_max_past = w)
        out_full_shift = fn(q, k, v, causal = True, rotary_pos_emb = freqs_shifted, rel_pos_emb_max_past = w)
    else:
        freqs_shifted, _ = PolarEmbedding(d, h).to(device)(torch.arange(n, device = device, dtype = torch.float32) + 100.0)
        out_full_base = fn(q, k, v, causal = True, polar_pos_emb = (freqs, pb), rel_pos_emb_max_past = w)
        out_full_shift = fn(q, k, v, causal = True, polar_pos_emb = (freqs_shifted, pb), rel_pos_emb_max_past = w)
    torch.testing.assert_close(out_full_base, out_full_shift, atol = 2e-5, rtol = 2e-5)

# 4. End-to-end Attention, Decoder, JointAttention, and KV-cache streaming decode

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('pos_kind', ['rotary', 'polar'])
def test_attention_and_kv_cache_decode_parity(backend, device, pos_kind):
    torch.manual_seed(31)
    b, n, dim, heads, dim_head, w = 2, 36, 64, 4, 16, 10

    attn = Attention(
        dim = dim,
        heads = heads,
        dim_head = dim_head,
        causal = True,
        flash = True,
        rel_pos_emb_max_past = w,
    ).to(device).eval()

    x = torch.randn(b, n, dim, device = device)

    if pos_kind == 'rotary':
        rope = RotaryEmbedding(dim_head).to(device)
        full_pos = rope.forward_from_seq_len(n)
        pos_kw_full = dict(rotary_pos_emb = full_pos)
    else:
        pope = PolarEmbedding(dim_head, heads, bias_uniform_init = True).to(device)
        full_pos = pope.forward_from_seq_len(n)
        pos_kw_full = dict(polar_pos_emb = full_pos)

    with torch.no_grad():
        out_full, _ = attn(x, return_intermediates = True, **pos_kw_full)

        # Prefill first 15 tokens (> w), then decode remaining tokens 1-by-1 with KV cache
        prefill_len = 15
        if pos_kind == 'rotary':
            pf = (full_pos[0][..., :prefill_len, :], full_pos[1])
            out_p, cache = attn(x[:, :prefill_len], return_intermediates = True, rotary_pos_emb = pf)
        else:
            pf = (full_pos[0][..., :prefill_len, :], full_pos[1])
            out_p, cache = attn(x[:, :prefill_len], return_intermediates = True, polar_pos_emb = pf)

        outs = [out_p]
        for t in range(prefill_len, n):
            if pos_kind == 'rotary':
                step_pos = (full_pos[0][..., :t + 1, :], full_pos[1])
                ot, cache = attn(x[:, t:t + 1], cache = cache, return_intermediates = True, rotary_pos_emb = step_pos)
            else:
                step_pos = (full_pos[0][..., :t + 1, :], full_pos[1])
                ot, cache = attn(x[:, t:t + 1], cache = cache, return_intermediates = True, polar_pos_emb = step_pos)
            outs.append(ot)

        out_stream = torch.cat(outs, dim = 1)
        torch.testing.assert_close(out_stream, out_full, atol = 2e-4, rtol = 2e-4)

@pytest.mark.parametrize('backend,device', BACKENDS)
def test_decoder_attn_rel_pos_emb_max_past_routing(backend, device):
    torch.manual_seed(55)
    b, n, dim, w = 2, 32, 64, 8
    dec = Decoder(
        dim = dim,
        depth = 2,
        heads = 4,
        rotary_pos_emb = True,
        attn_flash = True,
        attn_rel_pos_emb_max_past = w,
    ).to(device).eval()

    x = torch.randn(b, n, dim, device = device)
    with torch.no_grad():
        out_full, _ = dec(x, return_hiddens = True)
        prefill = 12
        o0, mem = dec(x[:, :prefill], return_hiddens = True)
        chunks = [o0]
        for t in range(prefill, n):
            ot, mem = dec(x[:, t:t + 1], cache = mem, return_hiddens = True)
            chunks.append(ot)
        out_stream = torch.cat(chunks, dim = 1)
    torch.testing.assert_close(out_stream, out_full, atol = 5e-4, rtol = 5e-4)

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('pos_emb_type', ['rotary', 'polar'])
def test_joint_attention_cutoff_end_to_end_and_cache(backend, device, pos_emb_type):
    torch.manual_seed(77)
    b, dim, heads, dim_head, w = 2, 64, 4, 16, 9

    a0 = Attention(dim = dim, heads = heads, dim_head = dim_head, causal = True, flash = True, rel_pos_emb_max_past = w)
    a1 = Attention(dim = dim, heads = heads, dim_head = dim_head, causal = True, flash = True, rel_pos_emb_max_past = w)
    joint = JointAttention(
        a0, a1,
        modality_pos_dims = (1, 1),
        pos_emb_type = pos_emb_type,
        polar_bias_uniform_init = True,
    ).to(device)

    x = torch.randn(b, 28, dim, device = device, requires_grad = True)
    span_lens = (10, 8, 10)
    span_types = (0, 1, 0)

    # Forward + backward works cleanly
    out = joint(x, modality_lens = span_lens, modality_types = span_types)
    out.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    if pos_emb_type == 'polar':
        for emb in joint.intra_polar_embs:
            assert emb.learned_bias.grad is not None and torch.isfinite(emb.learned_bias.grad).all()
        assert joint.inter_polar_emb.learned_bias.grad is not None and torch.isfinite(joint.inter_polar_emb.learned_bias.grad).all()

    # Streaming KV cache parity across spans past cutoff
    joint.eval()
    with torch.no_grad():
        x_eval = x.detach()
        out_full, _ = joint(x_eval, modality_lens = span_lens, modality_types = span_types, return_intermediates = True)
        o0, cache = joint(x_eval[:, :18], modality_lens = (10, 8), modality_types = (0, 1), return_intermediates = True)
        chunks = [o0]
        for t in range(18, 28):
            ot, cache = joint(x_eval[:, t:t + 1], modality_lens = (1,), modality_types = (0,), cache = cache, return_intermediates = True)
            chunks.append(ot)
        out_stream = torch.cat(chunks, dim = 1)
    torch.testing.assert_close(out_stream, out_full, atol = 5e-4, rtol = 5e-4)

# 5. Double backward (higher-order AD fallback)

@pytest.mark.parametrize('backend,device', BACKENDS)
@pytest.mark.parametrize('mode', ['rotary', 'polar', 'dual_polar', 'rel_proj'])
def test_cutoff_double_backward(backend, device, mode):
    torch.manual_seed(91)
    b, h, n, d, w = 1, 2, 24, 32, 7
    fn = _flash_fn(backend)

    q = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    k = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    v = torch.randn(b, h, n, d, device = device, dtype = torch.float32, requires_grad = True)
    go = torch.randn_like(q)
    w_q = torch.randn_like(q)

    kw = dict(causal = True, rel_pos_emb_max_past = w)
    ref_kw = dict(cutoff = w)
    if mode == 'rotary':
        f, _ = RotaryEmbedding(d).to(device).forward_from_seq_len(n)
        kw['rotary_pos_emb'] = f
        ref_kw['rotary_pos_emb'] = f
    elif mode == 'polar':
        f, pb = PolarEmbedding(d, h, bias_uniform_init = True).to(device).forward_from_seq_len(n)
        kw['polar_pos_emb'] = (f, pb.detach())
        ref_kw['polar_pos_emb'] = (f, pb.detach())
    elif mode == 'dual_polar':
        span = torch.tensor([[0] * 12 + [1] * 12], device = device, dtype = torch.int32)
        fi = torch.randn(b, n, d, device = device) * 0.4
        fe = torch.randn(b, n, d, device = device) * 0.4
        dp = DualPolarPosEmb(fi, fi, fe, fe, span, span)
        kw['dual_polar_pos_emb'] = dp
        ref_kw['dual_polar_pos_emb'] = dp
    else:
        rw = torch.randn(b, h, n, 4, device = device, dtype = torch.float32)
        rb = torch.randn(4, 20, device = device, dtype = torch.float32)
        kw['rel_proj_pos_bias'] = (rw, rb)
        ref_kw['rel_proj_pos_bias'] = (rw, rb)

    out = fn(q, k, v, **kw)
    gq, = torch.autograd.grad(out, (q,), go, create_graph = True)
    hq, hk, hv = torch.autograd.grad((gq * w_q).sum(), (q, k, v))

    q2, k2, v2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    ref = _ref_cutoff_attention(q2, k2, v2, **ref_kw)
    gq2, = torch.autograd.grad(ref, (q2,), go, create_graph = True)
    hq2, hk2, hv2 = torch.autograd.grad((gq2 * w_q).sum(), (q2, k2, v2))

    torch.testing.assert_close(hq, hq2, atol = 5e-4, rtol = 5e-4)
    torch.testing.assert_close(hk, hk2, atol = 5e-4, rtol = 5e-4)
    torch.testing.assert_close(hv, hv2, atol = 5e-4, rtol = 5e-4)

# 6. CUDA-only attn_bias + cutoff and MPS attn_bias rejection

@pytest.mark.parametrize('backend,device', BACKENDS)
def test_cutoff_with_attn_bias_backend_rules(backend, device):
    torch.manual_seed(13)
    b, h, n, d, w = 1, 2, 33, 32, 9
    attn = Attention(dim = h * d, heads = h, dim_head = d, causal = True, flash = True, rel_pos_emb_max_past = w).to(device)
    rope = RotaryEmbedding(d).to(device)
    freqs = rope.forward_from_seq_len(n)
    x = torch.randn(b, n, h * d, device = device)
    bias = torch.randn(b, h, n, n, device = device) * 0.2

    if backend == 'mps':
        with pytest.raises(RuntimeError, match = 'fused'):
            attn(x, attn_bias = bias, rotary_pos_emb = freqs)
    else:
        q = torch.randn(b, h, n, d, device = device, dtype = torch.float16, requires_grad = True)
        k = torch.randn(b, h, n, d, device = device, dtype = torch.float16, requires_grad = True)
        v = torch.randn(b, h, n, d, device = device, dtype = torch.float16, requires_grad = True)
        b_in = bias.clone().requires_grad_(True)
        go = torch.randn_like(q)
        out = triton_flash_attention(q, k, v, causal = True, attn_bias = b_in, rotary_pos_emb = freqs[0], rel_pos_emb_max_past = w)
        gq, gk, gv, gb = torch.autograd.grad(out, (q, k, v, b_in), go)

        q2, k2, v2, b2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, b_in)]
        ref = _ref_cutoff_attention(q2, k2, v2, cutoff = w, attn_bias = b2, rotary_pos_emb = freqs[0])
        gq2, gk2, gv2, gb2 = torch.autograd.grad(ref, (q2, k2, v2, b2), go)
        torch.testing.assert_close(out, ref, atol = 1.5e-2, rtol = 1.5e-2)
        torch.testing.assert_close(gq, gq2, atol = 2e-2, rtol = 2e-2)
        torch.testing.assert_close(gk, gk2, atol = 2e-2, rtol = 2e-2)
        torch.testing.assert_close(gv, gv2, atol = 2e-2, rtol = 2e-2)
        torch.testing.assert_close(gb, gb2, atol = 2e-2, rtol = 2e-2)

# 7. PoPE + l2_distance parity with softplus cutoff tail

@pytest.mark.parametrize('backend,device', BACKENDS)
def test_cutoff_pope_l2_distance_parity(backend, device):
    torch.manual_seed(17)
    b, h, n, d, w = 2, 4, 67, 32, 17
    fn = _flash_fn(backend)
    q = torch.randn(b, h, n, d, device = device, requires_grad = True)
    k = torch.randn(b, h, n, d, device = device, requires_grad = True)
    v = torch.randn(b, h, n, d, device = device, requires_grad = True)
    f, pb_raw = PolarEmbedding(d, h).to(device).forward_from_seq_len(n)
    pb = pb_raw.detach().clone().requires_grad_(True)
    go = torch.randn_like(q)

    out = fn(q, k, v, causal = True, l2_distance = True, polar_pos_emb = (f, pb), rel_pos_emb_max_past = w)
    gq, gk, gv, gpb = torch.autograd.grad(out, (q, k, v, pb), go)

    q2, k2, v2, pb2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, pb)]
    ref = _ref_cutoff_attention(q2, k2, v2, cutoff = w, l2_distance = True, polar_pos_emb = (f, pb2))
    gq2, gk2, gv2, gpb2 = torch.autograd.grad(ref, (q2, k2, v2, pb2), go)

    torch.testing.assert_close(out, ref, atol = 2e-4, rtol = 2e-4)
    torch.testing.assert_close(gq, gq2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(gk, gk2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(gv, gv2, atol = 3e-4, rtol = 3e-4)
    torch.testing.assert_close(gpb, gpb2, atol = 5e-4, rtol = 5e-4)

    # Also verify Attention end-to-end accepts PoPE + l2_distance + rel_pos_emb_max_past (regression for check_flash_shapes)
    attn = Attention(dim = h * d, heads = h, dim_head = d, causal = True, flash = True, l2_distance = True, rel_pos_emb_max_past = w).to(device)
    x = torch.randn(b, n, h * d, device = device, requires_grad = True)
    y = attn(x, polar_pos_emb = (f, pb))
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

# 8. KV-cached & CPU inference parity

@pytest.mark.parametrize('name,dec_kwargs', [
    ('rope', dict(rotary_pos_emb = True)),
    ('rope_mem_gt_w', dict(rotary_pos_emb = True, attn_num_mem_kv = 12)),
    ('rope_gqa', dict(rotary_pos_emb = True, attn_kv_heads = 2)),
    ('rope_mqa', dict(rotary_pos_emb = True, attn_kv_heads = 1)),
    ('rope_zero_kv', dict(rotary_pos_emb = True, attn_add_zero_kv = True)),
    ('rope_softclamp_sink', dict(rotary_pos_emb = True, attn_softclamp_logits = True, attn_head_learned_sink = True)),
    ('rope_input_sink', dict(rotary_pos_emb = True, attn_head_learned_sink = True, attn_head_learned_sink_input_dependent = True)),
    ('pope', dict(polar_pos_emb = True)),
    ('pope_mem_gt_w', dict(polar_pos_emb = True, attn_num_mem_kv = 12)),
    ('pope_l2', dict(polar_pos_emb = True, attn_l2_distance = True)),
    ('rel_proj', dict(attn_use_rel_proj_pos_bias = True)),
    ('rope_rel_proj', dict(rotary_pos_emb = True, attn_use_rel_proj_pos_bias = True)),
])
def test_cutoff_kv_cache_and_cpu_inference_parity(name, dec_kwargs):
    torch.manual_seed(123)
    model_cpu = TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 64,
        use_abs_pos_emb = False,
        attn_layers = Decoder(
            dim = 64, depth = 2, heads = 4, attn_dim_head = 16,
            attn_flash = True, attn_rel_pos_emb_max_past = 8,
            **dec_kwargs
        )
    ).eval()

    x_cpu = torch.randint(0, 32, (2, 24))

    with torch.no_grad():
        cpu_full = model_cpu(x_cpu)

        # CPU prefill + 1-by-1 decode
        prefill, cache = model_cpu(x_cpu[:, :10], return_intermediates = True)
        parts = [prefill]
        for t in range(10, 24):
            lg, cache = model_cpu(x_cpu[:, :t + 1], cache = cache, return_intermediates = True)
            parts.append(lg)
        cpu_prefill = torch.cat(parts, dim = 1)

        # CPU 1-by-1 from t=0 (exercises seq_k=1 with mem_kv > W)
        cache0 = None
        parts = []
        for t in range(24):
            lg, cache0 = model_cpu(x_cpu[:, :t + 1], cache = cache0, return_intermediates = True)
            parts.append(lg)
        cpu_1by1 = torch.cat(parts, dim = 1)

        # CPU speculative 4-token steps
        cache_s = None
        parts = []
        for t in range(0, 24, 4):
            lg, cache_s = model_cpu(x_cpu[:, :t + 4], cache = cache_s, cache_age = 4, return_intermediates = True)
            parts.append(lg)
        cpu_spec4 = torch.cat(parts, dim = 1)

    torch.testing.assert_close(cpu_prefill, cpu_full, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(cpu_1by1, cpu_full, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(cpu_spec4, cpu_full, atol = 1e-4, rtol = 1e-4)

    for _, device in BACKENDS:
        model_dev = copy.deepcopy(model_cpu).to(device).eval()
        x_dev = x_cpu.to(device)
        with torch.no_grad():
            dev_full = model_dev(x_dev).cpu()
            cache_d = None
            parts = []
            for t in range(24):
                lg, cache_d = model_dev(x_dev[:, :t + 1], cache = cache_d, return_intermediates = True)
                parts.append(lg)
            dev_1by1 = torch.cat(parts, dim = 1).cpu()
        torch.testing.assert_close(dev_full, cpu_full, atol = 2e-4, rtol = 2e-4)
        torch.testing.assert_close(dev_1by1, dev_full, atol = 2e-4, rtol = 2e-4)

@pytest.mark.parametrize('pos_kw', [dict(rotary_pos_emb = True), dict(polar_pos_emb = True)])
def test_cutoff_autoregressive_generate_cpu_and_backend_parity(pos_kw):
    torch.manual_seed(7)
    net_cpu = AutoregressiveWrapper(TransformerWrapper(
        num_tokens = 32,
        max_seq_len = 16,
        use_abs_pos_emb = False,
        attn_layers = Decoder(
            dim = 64, depth = 2, heads = 4, attn_dim_head = 16,
            attn_flash = True, attn_rel_pos_emb_max_past = 6,
            **pos_kw
        )
    )).eval()

    prompt_cpu = torch.randint(0, 32, (2, 10))

    # CPU eval without no_grad context also works; CPU train with grad still refuses
    out_eval = net_cpu.net(prompt_cpu)
    assert torch.isfinite(out_eval).all()
    net_cpu.net.train()
    with pytest.raises(RuntimeError, match = 'fused'):
        net_cpu.net(prompt_cpu)
    net_cpu.net.eval()

    for restrict in (False, True):
        gen_cpu = net_cpu.generate(prompt_cpu, seq_len = 14, temperature = 0., restrict_to_max_seq_len = restrict)
        assert gen_cpu.shape == (2, 14)
        for _, device in BACKENDS:
            net_dev = copy.deepcopy(net_cpu).to(device).eval()
            gen_dev = net_dev.generate(prompt_cpu.to(device), seq_len = 14, temperature = 0., restrict_to_max_seq_len = restrict).cpu()
            assert torch.equal(gen_dev, gen_cpu)

@pytest.mark.parametrize('pos_type', ['rotary', 'polar'])
@pytest.mark.parametrize('inter_mode', ['token', 'collapsed', 'span'])
def test_cutoff_joint_attention_kv_cache_and_cpu_inference_parity(pos_type, inter_mode):
    torch.manual_seed(11)
    ja_cpu = joint_attention(
        Attention(dim = 64, heads = 4, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = 6, num_mem_kv = 8),
        Attention(dim = 64, heads = 4, dim_head = 16, causal = True, flash = True, rel_pos_emb_max_past = 6, num_mem_kv = 8),
        modality_pos_dims = (1, 1),
        pos_emb_type = pos_type,
        inter_pos_mode = inter_mode,
    ).eval()

    x_cpu = torch.randn(2, 20, 64)

    with torch.no_grad():
        cpu_full = ja_cpu(x_cpu, modality_lens = (8, 6, 6), modality_types = (0, 1, 0))
        y1, c = ja_cpu(x_cpu[:, :14], modality_lens = (8, 6), modality_types = (0, 1), return_intermediates = True)
        ys = [y1]
        for t in range(14, 20):
            yt, c = ja_cpu(x_cpu[:, t:t + 1], modality_types = 0, cache = c, return_intermediates = True)
            ys.append(yt)
        cpu_cached = torch.cat(ys, dim = 1)

    torch.testing.assert_close(cpu_cached, cpu_full, atol = 1e-4, rtol = 1e-4)

    for _, device in BACKENDS:
        ja_dev = copy.deepcopy(ja_cpu).to(device).eval()
        x_dev = x_cpu.to(device)
        with torch.no_grad():
            dev_full = ja_dev(x_dev, modality_lens = (8, 6, 6), modality_types = (0, 1, 0)).cpu()
            y1, c = ja_dev(x_dev[:, :14], modality_lens = (8, 6), modality_types = (0, 1), return_intermediates = True)
            ys = [y1]
            for t in range(14, 20):
                yt, c = ja_dev(x_dev[:, t:t + 1], modality_types = 0, cache = c, return_intermediates = True)
                ys.append(yt)
            dev_cached = torch.cat(ys, dim = 1).cpu()
        torch.testing.assert_close(dev_full, cpu_full, atol = 2e-4, rtol = 2e-4)
        torch.testing.assert_close(dev_cached, dev_full, atol = 2e-4, rtol = 2e-4)
